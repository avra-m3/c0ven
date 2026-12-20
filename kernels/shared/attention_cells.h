// Dense causal cell list: positions 0 .. n-1 in order.
#ifndef KERNELS_SHARED_ATTENTION_CELLS_H
#define KERNELS_SHARED_ATTENTION_CELLS_H

static inline void causal_cells(uint n, uint lid, uint stride, __global uint *cells, __global uint *count) {
  for (uint i = lid; i < n; i += stride) cells[i] = i;
  if (lid == 0) *count = n;
}

#endif
