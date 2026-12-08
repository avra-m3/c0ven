// Paged Qwen4 index keys and bounds for the 16 logical blocks of a super-block.
#ifndef QWEN4_INDEX_H
#define QWEN4_INDEX_H

typedef struct {
  char v[Q_IDX_D];
  float scale;
} IndexKey;

typedef struct {
  char lo[Q_IDX_D], hi[Q_IDX_D];
  float scale;
} IndexEnvelope;

static inline void index_store(__global IndexKey *key, uint d, float x) {
  float a = work_group_reduce_max(fabs(x));
  key->v[d] = a > 0 ? convert_char_sat_rte((x / a) * 127.0f) : 0;
  if (!d) key->scale = a / 127.0f;
}

static inline ulong index_group(uint slot, uint npp, uint g) {
  return (ulong)slot * ((npp + IDX_GROUP - 1) / IDX_GROUP) + g;
}

// Only a complete group has bounds. Follow the slot table: adjacent logical blocks need not share physical pages.
static inline void index_envelope(__global const IndexKey *keys, __global const uint *pt, uint npp, uint slot,
                                  uint g, uint end, __global IndexEnvelope *env, __global uint *valid, uint c, uint C) {
  if (g * (IDX_GROUP / C) < IDX_SEED) return;
  uint d = get_local_id(0);
  ulong at = index_group(slot, npp, g);
  if (end / Q_IDX_BLOCK < (g + 1) * IDX_GROUP) {
    if (!d) valid[at] = 0;
    return;
  }
  char lo = 127, hi = -127;
  float scale = 0;
  for (uint b = g * IDX_GROUP + c; b < (g + 1) * IDX_GROUP; b += C) {
    uint p = kv_page(pt, npp, slot, b * Q_IDX_BLOCK) / C;
    lo = min(lo, keys[p].v[d]);
    hi = max(hi, keys[p].v[d]);
    if (!d) scale = fmax(scale, keys[p].scale);
  }
  env[at].lo[d] = lo;
  env[at].hi[d] = hi;
  if (!d) {
    env[at].scale = scale;
    valid[at] = 1;
  }
}

#endif
