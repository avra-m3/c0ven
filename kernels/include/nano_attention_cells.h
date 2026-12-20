// The dense case of index selection. Positions remain logical until the attention cache read.
static inline void causal_cells(uint n, __global uint *cells, __global uint *count) {
  for (uint i = get_local_id(0); i < n; i += get_local_size(0)) cells[i] = i;
  if (!get_local_id(0)) *count = n;
}
