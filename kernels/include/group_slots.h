// One work-group of 128. Number groups by their first resident assignment and preserve rank order.
// Each expert occurs at most once per row. Narrow products can split a group at a smaller limit.
static inline void group_slots(__global const int *slots, uint n, uint limit, __global MoeGroup *groups,
                               __global uint *ngroups, __local int *sl, __local uint *head_of, __local uint *scan) {
  const uint a = get_local_id(0);
  sl[a] = a < n ? slots[a] : -1;
  barrier(CLK_LOCAL_MEM_FENCE);
  int s = sl[a];
  uint leader = a, rank = 0;
  if (s >= 0)
    for (uint b = 0; b < a; b++)
      if (sl[b] == s) {
        if (leader == a) leader = b;
        rank++;
        if (limit < MOE_GROUP_MAX && rank == limit) {
          rank = 0;
          leader = a;
        }
      }
  bool head = s >= 0 && leader == a;
  scan[a] = head ? 1 : 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint off = 1; off < 128; off <<= 1) {
    uint v = a >= off ? scan[a - off] : 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    scan[a] += v;
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (head) head_of[a] = scan[a] - 1;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (s >= 0) {
    uint g = head_of[leader];
    groups[g].asg[rank] = a;
    if (head) {
      uint cnt = 0;
      for (uint b = a; b < n; b++) cnt += sl[b] == s;
      groups[g].slot = s;
      groups[g].n = limit < MOE_GROUP_MAX ? min(cnt, limit) : cnt;
    }
  }
  if (a == 127) *ngroups = scan[127];
}
