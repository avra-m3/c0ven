// Included once per split-K entry in matvec.cl. KS_WIDTH zero uses the live token count.
// matvec with K split over the work-group's ks sub-groups (ks <= 8): a slice of few rows has too few sub-groups
// otherwise to keep the card busy. A work-group takes RPS rows; its sub-group s takes units lane + LANES (s + ks i) of
// each. The sub-groups' sums meet in local memory and sub-group 0 adds them in order of s. Groups ceil(rows / RPS),
// 16 ks.
REQD_SG __kernel void KS_ENTRY(__global const uchar *W, uint rows, uint bpr, __global const uchar *act, uint K,
                               uint act_stride, __global const uint *ntok_p, __global float *y, uint y_stride,
                               __global const uchar *grids, uint ks) {
#if KS_WIDTH
  __local float part[KS_WIDTH][8][SG_SIZE];
#else
  __local float part[MAXT][8][SG_SIZE];
#endif
  LOAD_GRID(grids)
#if KS_WIDTH
  if (!*ntok_p) return;
  const uint s = sg_id(), ntok = KS_WIDTH;
#else
  const uint s = sg_id(), ntok = *ntok_p;
#endif
  uint r = get_group_id(0) * RPS + sg_lane() / LANES;
  bool valid = r < rows;
  if (!valid) r = rows - 1;
  float acc[MAXT];
  row_dot(W, (ulong)rows * bpr, r, bpr, act, K, act_stride, ntok, KS_WIDTH, sg_lane() % LANES + LANES * s,
          LANES * ks, acc GRID_ARG);
  for (uint t = 0; t < ntok; t++) part[t][s][sg_lane()] = acc[t];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (s != 0) return;
  for (uint t = 0; t < ntok; t++) {
    float v = 0.0f;
    for (uint j = 0; j < ks; j++) v += part[t][j][sg_lane()];
    if (valid && sg_lane() % LANES == 0) y[t * y_stride + r] = v;
  }
}
