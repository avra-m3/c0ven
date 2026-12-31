#include "experts.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <numeric>
#include <stdexcept>

#include "activation.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "multirow.h"
#include "mxfp4.h"
#include "quant.h"

namespace engine {

namespace {
constexpr uint32_t kRowsPerTask = 64;

bool legacy_mxfp4(const ExpertShape &s) {
  if (s.gate_type != QT_MXFP4 && s.down_type != QT_MXFP4) return false;
  if (s.gate_type != QT_MXFP4 || s.down_type != QT_MXFP4 || !s.n_embd || !s.n_ff ||
      s.n_embd % 32 || s.n_ff % 32 || s.swiglu_limit != 0)
    throw std::invalid_argument("invalid MXFP4 expert shape");
  return true;
}

// silu(g) * u, with g and u clamped first when limit is above 0 (ExpertShape::swiglu_limit).
inline float swiglu_one(float g, float u, float limit) {
  if (limit > 0.0f) {
    g = std::min(g, limit);
    u = std::clamp(u, -limit, limit);
  }
  return g / (1.0f + std::exp(-g)) * u;
}
// compute_many's tasks: kRowsH rows of gate and of up with their h, and kRowsDown rows of down. A task keeps its
// floats on its own thread, so no cache line of them moves between workers. h is quantised kRowsH rows at a time, or
// a whole block of the down's dot-product type when that is longer (h_rows), up to kMaxRowsH: QK_K, q8_K's 256.
constexpr uint32_t kRowsH = 32, kRowsDown = 32, kMaxRowsH = 256;

// Row r of a down with unequal parts (ExpertWeights::down_blocks), its blocks together again in this thread's buffer.
const uint8_t *joined_row(const ExpertWeights &ew, uint32_t r, uint32_t E, size_t block) {
  thread_local std::vector<uint8_t> row;
  const size_t first = ew.down_blocks[0] * block, second = ew.down_blocks[1] * block;
  row.resize(first + second);
  std::memcpy(row.data(), ew.down + r * first, first);
  std::memcpy(row.data() + first, ew.down + E * first + r * second, second);
  return row.data();
}

constexpr uint32_t kRowsTogether = 16;
struct RowProduct {
  const ggml_type_traits_cpu *type;
  DotRows rows;

  void operator()(uint32_t width, const uint8_t *row, const void *const *inputs, uint32_t count, float *out) const {
    if (rows)
      rows((int)width, row, inputs, (int)count, out);
    else
      for (uint32_t i = 0; i < count; ++i) type->vec_dot((int)width, out + i, 0, row, 0, inputs[i], 0, 1);
  }
};

// Decode a tile for all jobs of an expert. Equal parts add in storage order. Unequal parts
// use one dot on the reassembled row, so the position of the split cannot affect rounding.
void down_tile(RowProduct dot, const ExpertWeights &ew, uint32_t r0, uint32_t r1,
               uint32_t E, uint32_t F, size_t row_size, size_t block, const uint8_t *hq, size_t hq_bytes,
               std::span<const uint32_t> jobs, float *out, uint32_t stride) {
  const bool joined = ew.down_blocks[0] != 0;
  const uint32_t parts = joined ? 1 : ew.down_parts, width = F / parts;
  const size_t row_bytes = row_size / parts;
  const size_t h_bytes = hq_bytes / parts;
  for (size_t j0 = 0; j0 < jobs.size(); j0 += kRowsTogether) {
    const auto count = (uint32_t)std::min<size_t>(kRowsTogether, jobs.size() - j0);
    const void *inputs[kRowsTogether];
    float *outputs[kRowsTogether];
    for (uint32_t i = 0; i < count; ++i) outputs[i] = out + (size_t)jobs[j0 + i] * stride;
    for (uint32_t p = 0; p < parts; ++p) {
      for (uint32_t i = 0; i < count; ++i) inputs[i] = hq + jobs[j0 + i] * hq_bytes + p * h_bytes;
      for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t *row = joined ? joined_row(ew, r, E, block) : ew.down + ew.down_index(r, p, E) * row_bytes;
        float v[kRowsTogether];
        dot(width, row, inputs, count, v);
        for (uint32_t i = 0; i < count; ++i) {
          auto &y = outputs[i][r - r0];
          y = p == 0 ? v[i] : y + v[i];
        }
      }
    }
  }
}
}

ExpertProduct ExpertProduct::swiglu(const ExpertShape &s) {
  return {s.n_embd, s.n_ff, s.n_embd, ExpertActivation::swiglu, s.swiglu_limit,
          ExpertPlanes::gate_up_down, s.gate_type, s.down_type, ExpertOutput::weighted_sum};
}

ExpertProduct ExpertProduct::relu2(uint32_t width, uint32_t hidden, ExpertOutput output) {
  return {width, hidden, width, ExpertActivation::softcapped_relu2, 16.f,
          ExpertPlanes::codes_and_scales, QT_MXFP4, QT_MXFP4, output};
}

CpuProduct::CpuProduct(ExpertProduct s) : spec_(s) {
  const auto E = s.inputs, F = s.hidden;
  if (!E || E > INT_MAX || !F || F > INT_MAX || E != s.outputs)
    throw std::invalid_argument("invalid expert projection widths");
  if (s.activation == ExpertActivation::softcapped_relu2) {
    if (s.planes != ExpertPlanes::codes_and_scales || s.gate_type != QT_MXFP4 || s.down_type != QT_MXFP4 ||
        s.limit != 16.f || E % 32 || F % 32 ||
        (s.output != ExpertOutput::rank_scatter && s.output != ExpertOutput::weighted_sum))
      throw std::invalid_argument("unsupported squared ReLU product");
    bytes_ = ExpertBytes::mxfp4(E, F);
    gate_row_ = E / 2;
    down_row_ = F / 2;
    down_block_ = 16;
    down_blocks_ = F / 32;
    x_bytes_ = size_t(E / 32) * 36;
    h_bytes_ = size_t(F / 32) * 36;
    h_block_ = h_rows_ = kRowsH;
    h_block_bytes_ = 36;
    return;
  }
  if (s.activation != ExpertActivation::swiglu || s.planes != ExpertPlanes::gate_up_down ||
      s.output != ExpertOutput::weighted_sum || s.limit < 0 || !std::isfinite(s.limit))
    throw std::invalid_argument("unsupported gated expert product");
  auto traits = [](uint32_t type, uint32_t width) {
    if (type >= GGML_TYPE_COUNT || !quant_block_bytes(type) || width % quant_block_values(type))
      throw std::invalid_argument("unsupported expert encoding or partial weight block");
    const auto *t = ggml_get_type_traits_cpu(ggml_type(type));
    if (!t->vec_dot || width % ggml_blck_size(t->vec_dot_type) ||
        !ggml_get_type_traits_cpu(t->vec_dot_type)->from_float)
      throw std::invalid_argument("unsupported expert CPU dot product");
    return t;
  };
  gate_ = traits(s.gate_type, E);
  down_ = traits(s.down_type, F);
  gate_rows_ = dot_rows_for(s.gate_type);
  down_rows_ = dot_rows_for(s.down_type);
  xq_ = ggml_get_type_traits_cpu(gate_->vec_dot_type);
  hq_ = ggml_get_type_traits_cpu(down_->vec_dot_type);
  gate_row_ = ggml_row_size(ggml_type(s.gate_type), E);
  down_row_ = ggml_row_size(ggml_type(s.down_type), F);
  down_block_ = ggml_type_size(ggml_type(s.down_type));
  down_blocks_ = F / quant_block_values(s.down_type);
  bytes_ = {gate_row_ * F, gate_row_ * F, down_row_ * E, 0, 0};
  x_bytes_ = ggml_row_size(gate_->vec_dot_type, E);
  h_bytes_ = ggml_row_size(down_->vec_dot_type, F);
  h_block_ = uint32_t(ggml_blck_size(down_->vec_dot_type));
  h_block_bytes_ = ggml_type_size(down_->vec_dot_type);
  const uint32_t rows = std::lcm(kRowsH, h_block_);
  h_rows_ = rows <= kMaxRowsH && F % rows == 0 ? rows : 0;
}

void CpuProduct::validate(const ExpertWeights &w) const {
  if (!w.gate || !w.down) throw std::invalid_argument("missing expert matrix");
  const uint32_t first = w.down_blocks[0], second = w.down_blocks[1];
  if (spec_.planes == ExpertPlanes::codes_and_scales) {
    if (w.up || !w.gate_scales || !w.down_scales || w.down_parts != 1 || first || second || w.row_major_down)
      throw std::invalid_argument("invalid expert code or scale planes");
    return;
  }
  if (!w.up || w.gate_scales || w.down_scales || (w.down_parts != 1 && w.down_parts != 2))
    throw std::invalid_argument("invalid gated expert planes");
  if (first || second) {
    if (!first || !second || first + second != down_blocks_ || w.down_parts != 2 || w.row_major_down)
      throw std::invalid_argument("invalid joined expert row");
  } else if (w.down_parts == 2 && (down_blocks_ % 2 || spec_.hidden / h_block_ % 2)) {
    throw std::invalid_argument("partial block in split expert row");
  }
}

CpuExperts::CpuExperts(Pool &pool) : pool_(pool) { ggml_cpu_init(); }

uint32_t CpuExperts::h_rows(const ExpertShape &s) {
  return legacy_mxfp4(s) ? kRowsH : CpuProduct(ExpertProduct::swiglu(s)).h_rows_;
}

void CpuExperts::compute(const ExpertShape &s, const std::vector<ExpertWeights> &experts, const std::vector<float> &w,
                         const float *x, float *y) {
  const uint32_t E = s.n_embd, F = s.n_ff, n = (uint32_t)experts.size();
  if (experts.size() != w.size() || !y || (n && !x)) throw std::invalid_argument("invalid expert inputs");
  if (legacy_mxfp4(s)) {
    std::vector<Job> jobs;
    for (uint32_t i = 0; i < n; ++i) jobs.push_back({experts[i], 0, w.at(i)});
    compute_many(s, jobs, 1, x, E, y, E);
    return;
  }
  for (uint32_t i = 0; i < E; i++) y[i] = 0.0f;
  if (n == 0) return;
  const CpuProduct product(ExpertProduct::swiglu(s));
  for (const auto &ew : experts) product.validate(ew);
  const auto *gt = product.gate_, *dt = product.down_, *gq = product.xq_, *dq = product.hq_;
  const size_t grow = product.gate_row_, xq_bytes = product.x_bytes_, hq_bytes = product.h_bytes_;

  xq_.resize(xq_bytes);
  gq->from_float(x, xq_.data(), E);
  g_.resize((size_t)n * F);
  u_.resize((size_t)n * F);
  // Gate and up: tasks of kRowsPerTask rows of one matrix of one expert.
  const uint32_t ft = (F + kRowsPerTask - 1) / kRowsPerTask;
  pool_.run((uint64_t)n * 2 * ft, [&](uint64_t task) {
    uint32_t e = (uint32_t)(task / (2 * ft)), which = (uint32_t)(task / ft % 2), t = (uint32_t)(task % ft);
    const uint8_t *m = which ? experts[e].up : experts[e].gate;
    float *out = (which ? u_.data() : g_.data()) + (size_t)e * F;
    for (uint32_t r = t * kRowsPerTask; r < std::min(F, (t + 1) * kRowsPerTask); r++)
      gt->vec_dot((int)E, out + r, 0, m + r * grow, 0, xq_.data(), 0, 1);
  });
  hq_.resize((size_t)n * hq_bytes);
  std::vector<float> h(F);
  for (uint32_t e = 0; e < n; e++) {
    for (uint32_t r = 0; r < F; r++) h[r] = swiglu_one(g_[(size_t)e * F + r], u_[(size_t)e * F + r], s.swiglu_limit);
    dq->from_float(h.data(), hq_.data() + e * hq_bytes, F);
  }
  out_.resize((size_t)n * E);
  const uint32_t et = (E + kRowsPerTask - 1) / kRowsPerTask;
  pool_.run((uint64_t)n * et, [&](uint64_t task) {
    uint32_t e = (uint32_t)(task / et), t = (uint32_t)(task % et);
    const uint32_t r0 = t * kRowsPerTask;
    down_tile({dt, nullptr}, experts[e], r0, std::min(E, r0 + kRowsPerTask), E, F, product.down_row_,
              product.down_block_, hq_.data(), hq_bytes, {&e, 1}, out_.data() + r0, E);
  });
  for (uint32_t e = 0; e < n; e++)
    for (uint32_t i = 0; i < E; i++) y[i] += w[e] * out_[(size_t)e * E + i];
}

uint32_t CpuExperts::compute_many(const ExpertShape &s, const std::vector<Job> &jobs, uint32_t ntok, const float *x,
                                  uint64_t x_stride, float *y, uint64_t y_stride, std::span<const size_t> scatter) {
  const auto output = scatter.empty() ? ExpertOutput::weighted_sum : ExpertOutput::rank_scatter;
  const auto spec = legacy_mxfp4(s) ? ExpertProduct::relu2(s.n_embd, s.n_ff, output) : ExpertProduct::swiglu(s);
  return compute_many(CpuProduct(spec), jobs, ntok, x, x_stride, y, y_stride, scatter);
}

uint32_t CpuExperts::compute_many(const CpuProduct &product, const std::vector<Job> &jobs, uint32_t ntok,
                                  const float *x, uint64_t x_stride, float *y, uint64_t y_stride,
                                  std::span<const size_t> scatter, bool reuse_x) {
  const auto &s = product.spec();
  const uint32_t E = s.inputs, F = s.hidden, n = uint32_t(jobs.size());
  const bool ranked = s.output == ExpertOutput::rank_scatter;
  if (jobs.size() != n || scatter.size() != (ranked ? n : 0) ||
      (n && (!ntok || !x || x_stride < E)) || ((n || (!ranked && ntok)) && (!y || y_stride < E)))
    throw std::invalid_argument("invalid expert input or output rows");
  if (n == 0) {
    if (!ranked)
      for (uint32_t t = 0; t < ntok; t++) std::fill_n(y + t * y_stride, E, 0.f);
    return 0;
  }
  const bool mx = s.planes == ExpertPlanes::codes_and_scales;
  const auto *gq = product.xq_, *dq = product.hq_;
  const size_t grow = product.gate_row_, xq_bytes = product.x_bytes_, hq_bytes = product.h_bytes_;
  if (!reuse_x || xqm_.size() != (size_t)ntok * xq_bytes) {
    xqm_.resize((size_t)ntok * xq_bytes);
    for (uint32_t t = 0; t < ntok; t++) {
      auto *dst = xqm_.data() + t * xq_bytes;
      if (mx) mxfp4_quantize(x + t * x_stride, dst, E);
      else gq->from_float(x + t * x_stride, dst, E);
    }
  }
  // The distinct experts, each with its jobs.
  std::vector<const uint8_t *> distinct;
  std::vector<std::vector<uint32_t>> of;
  for (uint32_t j = 0; j < n; j++) {
    const auto &ew = jobs[j].expert;
    if (jobs[j].tok >= ntok) throw std::invalid_argument("invalid expert input token");
    size_t d = 0;
    while (d < distinct.size() && distinct[d] != ew.gate) d++;
    if (d == distinct.size()) {
      product.validate(ew);
      distinct.push_back(ew.gate);
      of.emplace_back();
    } else if (ew != jobs[of[d].front()].expert) {
      throw std::invalid_argument("inconsistent planes for a repeated expert");
    }
    of[d].push_back(j);
  }
  const uint32_t nd = (uint32_t)distinct.size();
  hq_.resize((size_t)n * hq_bytes);
  // The types' dots of one weight row against several activations, where the type allows.
  const RowProduct gate_dot{product.gate_, product.gate_rows_};
  const RowProduct down_dot{product.down_, product.down_rows_};
  auto packed_rows = [&](uint32_t d, uint32_t r0, uint32_t r1, bool down, float *out) {
    const auto &js = of[d];
    const auto &ew = jobs[js.front()].expert;
    const auto *codes = down ? ew.down : ew.gate;
    const auto *scales = down ? ew.down_scales : ew.gate_scales;
    const uint32_t k = down ? F : E;
    for (size_t first = 0; first < js.size(); first += kRowsTogether) {
      const auto count = uint32_t(std::min<size_t>(js.size() - first, kRowsTogether));
      const void *a[kRowsTogether];
      for (uint32_t i = 0; i < count; ++i) {
        auto j = js[first + i];
        a[i] = down ? hq_.data() + j * hq_bytes : xqm_.data() + jobs[j].tok * xq_bytes;
      }
      for (size_t r = r0; r < r1; ++r) {
        float v[kRowsTogether];
        mxfp4_dot(k, codes + r * (k / 2), scales + r * (k / 32), a, count, v);
        for (uint32_t i = 0; i < count; ++i) {
          if (down && ranked)
            y[scatter[js[first + i]] * y_stride + r] = v[i];
          else
            out[(down ? js[first + i] * kRowsDown : (first + i) * kRowsH) + r - r0] = v[i];
        }
      }
    }
  };
  // Rows [r0, r1) of matrix m against every job of expert d, into out, a job's rows kRowsH apart.
  auto dots = [&](uint32_t d, const uint8_t *m, uint32_t r0, uint32_t r1, float *out) {
    const std::vector<uint32_t> &js = of[d];
    for (size_t j0 = 0; j0 < js.size(); j0 += kRowsTogether) {
      const auto count = (uint32_t)std::min<size_t>(kRowsTogether, js.size() - j0);
      const void *inputs[kRowsTogether];
      for (uint32_t i = 0; i < count; i++) inputs[i] = xqm_.data() + jobs[js[j0 + i]].tok * xq_bytes;
      for (uint32_t r = r0; r < r1; ++r) {
        float v[kRowsTogether];
        gate_dot(E, m + r * grow, inputs, count, v);
        for (uint32_t i = 0; i < count; ++i) out[(j0 + i) * kRowsH + (r - r0)] = v[i];
      }
    }
  };
  // h = silu(gate) * up, quantised to the down's dot-product type in place: blocks of that type never straddle hr
  // rows (a multiple of its block size), so they come out as quantising the whole row would make them. With hr past
  // kRowsH, or none, h waits in hf_ for the rest of its block or of its row.
  const uint32_t hblk = product.h_block_, hr = product.h_rows_;
  const size_t hblk_bytes = product.h_block_bytes_;
  const uint32_t ft = (F + kRowsH - 1) / kRowsH;
  const bool in_place = hr == kRowsH;
  if (!in_place) hf_.resize((size_t)n * F);
  const uint32_t ht = hr > kRowsH ? F / hr : 0, per_h = hr / kRowsH;
  std::vector<std::atomic<uint32_t>> pending((size_t)nd * (ht + 1));
  // One task: kRowsH rows of expert d's gate and up, for all its jobs, and their h. The last of the tasks over a block
  // to finish quantises it.
  auto gate_up = [&](uint64_t task) {
    const uint32_t d = (uint32_t)(task / ft), r0 = (uint32_t)(task % ft) * kRowsH, r1 = std::min(F, r0 + kRowsH);
    const std::vector<uint32_t> &js = of[d];
    const ExpertWeights &ew = jobs[js[0]].expert;
    const size_t R = js.size();
    thread_local std::vector<float> gu;
    if (gu.size() < 2 * R * kRowsH) gu.resize(2 * R * kRowsH);
    float *g = gu.data(), *u = g + R * kRowsH;
    if (mx) packed_rows(d, r0, r1, false, g);
    else {
      dots(d, ew.gate, r0, r1, g);
      dots(d, ew.up, r0, r1, u);
    }
    for (size_t i = 0; i < R; i++) {
      float h[kRowsH];
      if (s.activation == ExpertActivation::softcapped_relu2) {
        for (uint32_t r = 0; r < kRowsH; ++r) h[r] = softcapped_relu2(g[i * kRowsH + r]);
        mxfp4_quantize(h, hq_.data() + js[i] * hq_bytes + (r0 / hblk) * hblk_bytes, kRowsH);
        continue;
      }
      for (uint32_t r = 0; r < r1 - r0; r++) h[r] = swiglu_one(g[i * kRowsH + r], u[i * kRowsH + r], s.limit);
      if (in_place)
        dq->from_float(h, hq_.data() + js[i] * hq_bytes + (size_t)(r0 / hblk) * hblk_bytes, r1 - r0);
      else
        std::copy(h, h + (r1 - r0), hf_.data() + (size_t)js[i] * F + r0);
    }
    if (ht == 0) return;
    const uint32_t b = r0 / hr;
    if (pending[(size_t)d * ht + b].fetch_add(1, std::memory_order_acq_rel) != per_h - 1) return;
    for (uint32_t j : js)
      dq->from_float(hf_.data() + (size_t)j * F + (size_t)b * hr, hq_.data() + j * hq_bytes + (size_t)(b * hr / hblk) * hblk_bytes, hr);
  };
  // Sum a tile in job order across all experts. A scatter tile belongs to just one expert.
  const uint32_t et = (E + kRowsDown - 1) / kRowsDown;
  const uint32_t per_tile = ranked ? 1 : nd;
  const uint64_t ndown = (uint64_t)(nd / per_tile) * et;
  auto *ready = pending.data() + (size_t)nd * ht;
  auto down = [&](uint64_t t) {
    const uint32_t r0 = uint32_t(t % et) * kRowsDown, r1 = std::min(E, r0 + kRowsDown);
    const uint32_t first = uint32_t(t / et) * per_tile;
    thread_local std::vector<float> outv;
    if (!ranked && outv.size() < (size_t)n * kRowsDown) outv.resize((size_t)n * kRowsDown);
    float *out = outv.data();
    for (uint32_t d = first; d < first + per_tile; d++) {
      while (hr && ready[d].load(std::memory_order_acquire) < ft) _mm_pause();
      if (mx)
        packed_rows(d, r0, r1, true, out);
      else
        down_tile(down_dot, jobs[of[d][0]].expert, r0, r1, E, F, product.down_row_, product.down_block_,
                  hq_.data(), hq_bytes, of[d], out, kRowsDown);
    }
    if (ranked) return;
    for (uint32_t tk = 0; tk < ntok; tk++)
      for (uint32_t r = r0; r < r1; r++) y[tk * y_stride + r] = 0.0f;
    for (uint32_t j = 0; j < n; j++) {
      float *yt = y + jobs[j].tok * y_stride;
      for (uint32_t r = r0; r < r1; r++) yt[r] += jobs[j].w * out[(size_t)j * kRowsDown + (r - r0)];
    }
  };
  const uint64_t ngu = (uint64_t)nd * ft;
  if (hr != 0) {
    // The pool hands out tasks in order. By the first down task every gate task has a worker.
    // Each expert can be read once all its tasks have published their quantised blocks.
    pool_.run(ngu + ndown, [&](uint64_t task) {
      if (task < ngu) {
        gate_up(task);
        ready[task / ft].fetch_add(1, std::memory_order_release);
        return;
      }
      down(task - ngu);
    });
    return nd;
  }
  // n_ff no multiple of h's rows: h whole, after every row's gate and up.
  pool_.run(ngu, gate_up);
  pool_.run(n, [&](uint64_t j) { dq->from_float(hf_.data() + j * F, hq_.data() + j * hq_bytes, F); });
  pool_.run(ndown, down);
  return nd;
}

}  // namespace engine
