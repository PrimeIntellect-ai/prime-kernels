#pragma once
// FlashInfer 0.7.3 cute-dsl `mxfp8_quantize` (bf16 input) for one 32-element block:
// e8m0 = ue8m0_round_up(amax * fp32(1/448)), values = cvt.rn.satfinite.e4m3(clamp(x * 2^(127 - e8m0), +-448)).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace hopper_nvfp4 {

__device__ __forceinline__ uint32_t float_to_ue8m0_round_up(float value) {
  uint32_t const bits = __float_as_uint(value);
  uint32_t const exp_biased = (bits >> 23) & 0xFFu;
  uint32_t const mantissa = bits & 0x7FFFFFu;
  uint32_t bump = mantissa != 0 ? 1u : 0u;
  if (exp_biased == 0 && mantissa <= 0x400000u) bump = 0;
  uint32_t const result = min(exp_biased + bump, 254u);
  return value <= 0.0f ? 0u : result;
}

__device__ __forceinline__ float ue8m0_to_inv_scale(uint32_t e) {
  int const new_exp = max(254 - static_cast<int>(e), 0);
  return e == 0 ? 0.0f : __uint_as_float(static_cast<uint32_t>(new_exp) << 23);
}

__device__ __forceinline__ float fmax_ptx(float a, float b) {
  float d;
  asm("max.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

__device__ __forceinline__ float fmin_ptx(float a, float b) {
  float d;
  asm("min.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

// E8M0 scale and the encode multiplier of a 32-element block.
__device__ __forceinline__ void mxfp8_block_scale(const __nv_bfloat162 (&v)[16], uint32_t& e, float& inv_scale) {
  float amax = 0.0f;
#pragma unroll
  for (int t = 0; t < 4; t++) {
    __nv_bfloat162 const m01 = __hmax2(__habs2(v[4 * t]), __habs2(v[4 * t + 1]));
    __nv_bfloat162 const m23 = __hmax2(__habs2(v[4 * t + 2]), __habs2(v[4 * t + 3]));
    __nv_bfloat162 const m = __hmax2(m01, m23);
    float const local = fmax_ptx(__bfloat162float(m.x), __bfloat162float(m.y));
    amax = t == 0 ? local : fmaxf(amax, local);
  }
  e = float_to_ue8m0_round_up(__fmul_rn(amax, 1.0f / 448.0f));
  inv_scale = ue8m0_to_inv_scale(e);
}

__device__ __forceinline__ __nv_fp8x2_e4m3 mxfp8_quantize_pair(__nv_bfloat162 v, float inv_scale) {
  float2 const f = __bfloat1622float2(v);
  float const a = fmax_ptx(fmin_ptx(__fmul_rn(f.x, inv_scale), 448.0f), -448.0f);
  float const b = fmax_ptx(fmin_ptx(__fmul_rn(f.y, inv_scale), 448.0f), -448.0f);
  return __nv_fp8x2_e4m3(make_float2(a, b));
}

}  // namespace hopper_nvfp4
