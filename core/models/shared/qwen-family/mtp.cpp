// Submit a Qwen MTP pass and collect the selected rows.
#include <algorithm>
#include <stdexcept>

#include "ggml.h"
#include "models/shared/qwen-family/card.h"
#include "models/shared/decode_exchange.h"

namespace engine::qwen_family {

using namespace detail;

// rows[0, nkeep) run the whole layer; src_rows: row r's hidden input, the 4-bit field r.
std::vector<std::vector<Candidate>> Runtime::run_mtp(const StepIn *rows, uint32_t n, uint32_t nkeep, bool chain,
                                                   uint64_t src_rows) {
  if (!mtp_shape_) throw std::runtime_error("the draft layer is not loaded");
  uint32_t W = 1, Wr = nkeep ? 1 : 0;
  while (W < n) W *= 2;
  while (Wr < nkeep) Wr *= 2;
  if (chain || Wr == W) nkeep = n, Wr = W;  // the rest's rows would be padded to all of them
  mplan_->nrows = n;
  mplan_->step++;
  mplan_->window = 0;
  mplan_->pad = (uint32_t)src_rows;
  mplan_->pad2[0] = (uint32_t)(src_rows >> 32);
  const GgufTensor &te = token_embedding_;
  auto to_float = ggml_get_type_traits((ggml_type)te.type)->to_float;
  const uint32_t E = mtp_shape_->target.embd;  // a local: the plan's writes below may alias a member
  for (uint32_t r = 0; r < n; r++) {
    mplan_->rows[r] = {rows[r].slot, rows[r].pos, (uint32_t)rows[r].token, STEP_ROW_LOGITS};
    to_float(te.data + (uint64_t)rows[r].token * te.row_bytes(), membed_ + (size_t)r * E, E);
    // The draft layer's rows may sit on an image's tokens at the end of a prompt chunk: it only drafts, so they turn
    // by the offset before the image. The slot's earliest row sets it.
    bool first = true;
    for (uint32_t q = 0; q < n; q++)
      first = first && (q == r || rows[q].slot != rows[r].slot || rows[q].pos > rows[r].pos);
    if (first) set_rope(rows[r].slot, rows[r].pos, false);
  }
  if (Wr < W) {
    *mrest_ = *mplan_;
    mrest_->nrows = nkeep;
  }
  const uint32_t lg = ngroups() - 1, C = last_width();
  for (uint32_t i = 0; i < mevents_->size(); i++) ZE_CHECK(zeEventHostReset((*mevents_)[i]));
  std::vector<ze::List *> lists;
  for (uint32_t c = 0; c < C; c++) {
    Card &card = group_card(lg, c);
    lists.push_back(chain ? card.mtp->chains.at(W).get() : card.mtp->lists.at(W * 16 + Wr).get());
  }
  for (uint32_t c = C; c-- > 0;) lists[c]->execute();
  for (uint32_t c = 0; c < C; c++) lists[c]->synchronize();
  std::vector<std::vector<Candidate>> out(Wr ? nkeep : 0);
  for (uint32_t r = 0; r < out.size(); r++) {
    auto &o = out[r];
    for (uint32_t c = 0; c < C; c++) {
      size_t base = ((size_t)c * STEP_MAX_ROWS + r) * opt_.candidates;
      for (uint32_t i = 0; i < mtop_n_[c * STEP_MAX_ROWS + r]; i++) o.push_back({(int32_t)mtop_idx_[base + i], mtop_val_[base + i]});
    }
    std::sort(o.begin(), o.end(), [](const Candidate &a, const Candidate &b) {
      return a.logit != b.logit ? a.logit > b.logit : a.token < b.token;
    });
    if (o.size() > opt_.candidates) o.resize(opt_.candidates);
  }
  return out;
}

// The catch-up's rows reordered, keep's first: row r of the pass reads card.R row from[order[r]] (order[r] without from).
std::vector<std::vector<Candidate>> Runtime::catchup(const StepIn *rows, uint32_t n, const std::vector<uint32_t> &keep,
                                                   const uint32_t *from) {
  std::vector<uint32_t> order(keep);
  std::vector<bool> kept(n, false);
  for (uint32_t r : keep) {
    if (r >= n || kept[r]) throw std::runtime_error("a catch-up keeps each of its rows at most once");
    kept[r] = true;
  }
  for (uint32_t r = 0; r < n; r++)
    if (!kept[r]) order.push_back(r);
  std::vector<StepIn> ro(n);
  uint64_t src = 0;
  for (uint32_t r = 0; r < n; r++) {
    ro[r] = rows[order[r]];
    const uint32_t f = from ? from[order[r]] : order[r];
    if (f >= STEP_MAX_ROWS) throw std::runtime_error("a catch-up row reads a row past the last step");
    src |= q_mtp_pack_row(r, f);
  }
  auto out = run_mtp(ro.data(), n, (uint32_t)keep.size(), false, src);
  out.resize(keep.size());
  return out;
}

std::vector<std::vector<Candidate>> Runtime::mtp_catchup(const StepIn *rows, uint32_t n, const std::vector<uint32_t> &keep,
                                                       const uint32_t *from) {
  // The main model's final residuals of the last step's rows are the hidden inputs: card.R row r (or from[r]).
  if (n == 0 || n > STEP_MAX_ROWS) throw std::runtime_error("a catch-up takes 1 to STEP_MAX_ROWS rows");
  return catchup(rows, n, keep, from);
}

std::vector<std::vector<Candidate>> Runtime::mtp_target_rows(RowSource source, const StepIn *rows, uint32_t n,
                                                          const std::vector<uint32_t> &keep, const uint32_t *from) {
  if (!n || n > STEP_MAX_ROWS) throw std::invalid_argument("invalid MTP catch-up width");
  if (source == RowSource::decode) {
    for (uint32_t r = 0; r < n; r++) {
      if (from[r] >= plan_->nrows || plan_->rows[from[r]].slot != rows[r].slot ||
          plan_->rows[from[r]].pos != rows[r].pos)
        throw std::invalid_argument("MTP row does not match the last decode pass");
    }
    return mtp_catchup(rows, n, keep, from);
  }
  shared::check_mtp_prompt_rows(pplan_, rows, n, from);
  const size_t H = shape_.hc_dim();
  for (uint32_t r = 0; r < n;) {
    uint32_t end = r + 1;
    while (end < n && from[end] == from[end - 1] + 1) end++;
    for (auto &card : cards_)
      if (card->mtp) card->up->copy(card->R + r * H, card->pc->R + from[r] * H, (end - r) * H * sizeof(float));
    r = end;
  }
  for (auto &card : cards_)
    if (card->mtp) card->up->synchronize();
  return catchup(rows, n, keep, nullptr);
}

std::vector<Candidate> Runtime::mtp_draft(uint32_t slot, uint32_t pos, int32_t token, uint32_t src_row) {
  StepIn r{slot, pos, token, kNoToken, kNoToken};
  return std::move(run_mtp(&r, 1, 1, true, src_row)[0]);
}

std::vector<std::vector<Candidate>> Runtime::mtp_drafts(const StepIn *rows, uint32_t n, const uint32_t *src_rows) {
  if (n == 0 || n > STEP_MAX_ROWS) throw std::runtime_error("a draft pass takes 1 to STEP_MAX_ROWS rows");
  uint64_t src = 0;
  for (uint32_t r = 0; r < n; r++) {
    if (src_rows[r] >= STEP_MAX_ROWS) throw std::runtime_error("a draft's source row is past the last pass");
    for (uint32_t q = 0; q < r; q++)
      if (rows[q].slot == rows[r].slot) throw std::runtime_error("a draft pass takes one row a sequence");
    src |= q_mtp_pack_row(r, src_rows[r]);
  }
  return run_mtp(rows, n, n, true, src);
}

void Runtime::mtp_start(uint32_t slot, uint32_t first) {
  if (!mtp_shape_) return;
  for (auto &card : cards_) {
    if (!card->mtp) continue;
    auto &m = *card->mtp;
    if (m.first_host.at(slot) == first) continue;
    card->up->copy(m.first + slot, &first, 4);
    card->up->synchronize();
    m.first_host[slot] = first;
  }
}

}  // namespace engine::qwen_family
