// A decode product writes its rank's rows. The next kernel reads all ranks in order.
#pragma once

#include <cstddef>
#include <cstdint>

#include "ze/ze.h"

namespace engine::shared {

template <class T>
struct DecodeExchange {
  T *rows;  // rank zero's rows, followed by the other ranks'
  T *output;
  T *destination;  // null when the producer writes the final location
  ze_event_handle_t ready;

  ze_event_handle_t signal() const { return destination ? nullptr : ready; }

  void publish(ze::List &list, size_t elements) const {
    if (destination) list.copy(destination, output, elements * sizeof(T), ready);
  }
};

struct DecodeGroup {
  uint32_t rank, width;

  // A lone producer and consumer reuse one scratch row set, even beside a wider group.
  // A pair writes directly to the host or copies the live rows there after the product.
  template <class T>
  DecodeExchange<T> staged(T *local, T *host, size_t offset, size_t stride, ze_event_handle_t ready,
                           bool copy = false) const {
    if (width == 1) return {local, local, nullptr, nullptr};
    T *rows = host + offset, *mine = rows + rank * stride;
    return {rows, copy ? local : mine, copy ? mine : nullptr, ready};
  }

  // Peer buffers alternate between the two products so the other reader can finish.
  DecodeExchange<float> peer(float *local, float *other, uint32_t product, size_t stride,
                             ze_event_handle_t ready) const {
    float *rows = local + product * width * stride;
    return {rows, rows + rank * stride, other + (product * width + rank) * stride, ready};
  }
};

}  // namespace engine::shared
