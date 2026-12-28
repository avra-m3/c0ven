// Aggregate timestamps only after the list has finished. A launch can straddle the card's counter wrap.
#pragma once

#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include "api/model.h"
#include "ze/ze.h"

namespace engine::shared {

struct KernelTrace {
  std::map<std::string, TraceRow> by_name;

  void add(const std::string &name, const uint64_t *pair, const ze::Card &card) {
    auto &row = by_name[name];
    row.kernel = name;
    ++row.launches;
    row.ms += 1e3 * ((pair[1] - pair[0]) & card.timestamp_mask) / card.timer_hz;
  }

  std::vector<TraceRow> rows() const {
    std::vector<TraceRow> result;
    for (const auto &[_, row] : by_name) result.push_back(row);
    std::ranges::stable_sort(result, std::greater{}, &TraceRow::ms);
    return result;
  }
};

inline std::vector<TraceRow> trace_rows(const ze::List &list, const uint64_t *ts, const ze::Card &card) {
  KernelTrace trace;
  for (size_t i = 0; i < list.trace_names().size(); ++i) trace.add(list.trace_names()[i], ts + i, card);
  return trace.rows();
}

}  // namespace engine::shared
