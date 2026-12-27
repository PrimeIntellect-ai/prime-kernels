#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace hopper_nvfp4 {

// Software replacement for sm100's `cvt.rn.satfinite.e2m1x2.f32` (one value): round to nearest even on the
// E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}, saturate to +-6, keep the sign (so -0 and negatives that round to
// zero give code 0x8), NaN gives 0x7 (as measured on B200). Ties: 0.25->0, 0.75->1, 1.25->1, 1.75->2, 2.5->2,
// 3.5->4, 5->4.
__device__ __forceinline__ uint32_t e2m1_rn_satfinite(float x) {
  if (x != x) return 0x7u;
  uint32_t const sign = (__float_as_uint(x) >> 28) & 0x8u;
  float const a = fabsf(x);
  uint32_t const mag = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
  return sign | mag;
}

// Packs two values into one byte like `cvt.rn.satfinite.e2m1x2.f32 d, hi, lo`: `lo` (the even element) in the
// low nibble.
__device__ __forceinline__ uint32_t cvt_e2m1x2(float lo, float hi) {
  return e2m1_rn_satfinite(lo) | (e2m1_rn_satfinite(hi) << 4);
}

// FP32 ops with flush-to-zero of subnormal inputs and results, as code compiled with -use_fast_math runs them.
__device__ __forceinline__ float div_rn_ftz(float a, float b) {
  float d;
  asm("div.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

__device__ __forceinline__ float mul_rn_ftz(float a, float b) {
  float d;
  asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

__device__ __forceinline__ float add_rn_ftz(float a, float b) {
  float d;
  asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

__device__ __forceinline__ float sub_rn_ftz(float a, float b) {
  float d;
  asm("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

__device__ __forceinline__ float abs_ftz(float a) {
  float d;
  asm("abs.ftz.f32 %0, %1;" : "=f"(d) : "f"(a));
  return d;
}

__device__ __forceinline__ float max_ftz(float a, float b) {
  float d;
  asm("max.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

__device__ __forceinline__ float min_ftz(float a, float b) {
  float d;
  asm("min.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

__device__ __forceinline__ float flush(float a) { return mul_rn_ftz(a, 1.0f); }

__device__ __forceinline__ float rcp_approx_ftz(float a) {
  float b;
  asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(b) : "f"(a));
  return b;
}

// Nibbles at bits 12-15 and 28-31 -> fp16x2 (e2m1 * 2^-14, sign kept); other bits are ignored.
__device__ __forceinline__ uint32_t e2m1x2_to_f16x2(uint32_t q) { return (q & 0x80008000u) | ((q >> 3) & 0x0E000E00u); }

// E4M3 scale byte (non-negative) -> fp16x2 of sf * 2^7 in both halves.
__device__ __forceinline__ __half2 scale_f16x2(uint32_t byte) {
  uint32_t const bits = (byte << 7) | (byte << 23);  // sf * 2^-8 (exact, incl. subnormals)
  __half2 const s = *reinterpret_cast<const __half2*>(&bits);
  return __hmul2(s, __half2(__ushort_as_half(0x7800), __ushort_as_half(0x7800)));  // * 2^15
}

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ __half2 u2h(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }

}  // namespace hopper_nvfp4
