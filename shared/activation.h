// Nano uses the same softcap before squared ReLU in dense, shared and routed FFNs.
#pragma once

#ifndef __OPENCL_C_VERSION__
#include <cmath>
#endif

static inline float softcapped_relu2(float x) {
#ifndef __OPENCL_C_VERSION__
  using std::tanh;
#endif
  const float z = 16.f * tanh(x / 16.f);
  return z < 0.f ? 0.f : z * z;
}
