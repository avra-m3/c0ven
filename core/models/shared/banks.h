// Routed expert geometry at open. Only target banks enter the flat placement and routing tables.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace engine::shared {

struct ExpertBank {
  uint32_t id, layer;  // stable identity and checkpoint layer, independent of execution order
  uint32_t experts, used;
  uint32_t inputs, hidden, outputs;  // elements
};

struct BankRange {
  uint32_t offset, count;

  template <class T>
  std::span<T> row(std::span<T> table) const {
    if (offset > table.size() || count > table.size() - offset)
      throw std::out_of_range("short expert bank table");
    return table.subspan(offset, count);
  }
};

// cuts[i] ends the block range after i banks. Zero inside the schedule forbids a group cut there.
class BankLayout {
 public:
  BankLayout(std::vector<ExpertBank> target, std::vector<uint32_t> cuts, std::vector<ExpertBank> draft = {})
      : target_(std::move(target)), cuts_(std::move(cuts)), draft_(std::move(draft)) {
    if (target_.empty() || cuts_.size() != target_.size() + 1 || cuts_.front() || !cuts_.back())
      throw std::invalid_argument("incomplete target bank boundaries");
    std::unordered_set<uint32_t> ids;
    auto add = [&](const ExpertBank &b, uint32_t offset) {
      if (!ids.insert(b.id).second) throw std::invalid_argument("duplicate expert bank ID");
      if (!b.used || b.used > b.experts || !b.inputs || !b.hidden || !b.outputs)
        throw std::invalid_argument("invalid routed product shape");
      if (b.experts > UINT32_MAX - offset) throw std::invalid_argument("expert bank offset overflow");
      return offset + b.experts;
    };
    size_t start = 0;
    offsets_.reserve(cuts_.size());
    offsets_.push_back(0);
    for (size_t i = 0; i < target_.size(); ++i) {
      offsets_.push_back(add(target_[i], offsets_.back()));
      if (const auto cut = cuts_[i + 1]) {
        for (size_t j = start; j <= i; ++j)
          if (target_[j].layer < cuts_[start] || target_[j].layer >= cut)
            throw std::invalid_argument("group cut separates a bank from its checkpoint layer");
        start = i + 1;
      }
    }
    uint32_t offset = 0;
    for (const auto &b : draft_) offset = add(b, offset);
  }

  std::span<const ExpertBank> target() const { return target_; }
  std::span<const ExpertBank> draft() const { return draft_; }
  std::span<const uint32_t> offsets() const { return offsets_; }
  uint32_t experts() const { return offsets_.back(); }
  BankRange range(size_t i) const { return {offsets_.at(i), target_.at(i).experts}; }

  std::pair<uint32_t, uint32_t> blocks(size_t first, size_t end) const {
    if (first >= end || end > target_.size() || (first && !cuts_[first]) || !cuts_[end])
      throw std::invalid_argument("illegal expert bank group cut");
    return {cuts_[first], cuts_[end]};
  }

  void require_layer_keys() const {
    std::unordered_set<uint32_t> layers;
    for (const auto &b : target_)
      if (!layers.insert(b.layer).second) throw std::invalid_argument("ambiguous layer-keyed routing profile");
  }

 private:
  std::vector<ExpertBank> target_;
  std::vector<uint32_t> cuts_;
  std::vector<ExpertBank> draft_;
  std::vector<uint32_t> offsets_;
};

// Non-owning row index for a checked layout, or the rectangular tables of direct callers.
class BankRows {
 public:
  BankRows(const BankLayout &layout) : offsets_(layout.offsets()), size_(uint32_t(layout.target().size())) {}
  BankRows(BankLayout &&) = delete;
  BankRows(size_t size, uint32_t width) : size_(uint32_t(size)), width_(width) {
    if (size && (!width || size > UINT32_MAX / width)) throw std::invalid_argument("invalid uniform bank layout");
  }

  uint32_t size() const { return size_; }
  uint32_t experts() const { return width_ ? size_ * width_ : (offsets_.empty() ? 0 : offsets_.back()); }
  BankRange range(uint32_t i) const {
    if (i >= size_) throw std::out_of_range("invalid expert bank");
    if (width_) return {i * width_, width_};
    return {offsets_[i], offsets_[i + 1] - offsets_[i]};
  }

 private:
  std::span<const uint32_t> offsets_;
  uint32_t size_, width_ = 0;
};

}  // namespace engine::shared
