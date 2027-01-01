#pragma once
// Numerics shared by the MXFP4 quantizers and GEMMs (spec: E8M0 ceil scales, RNE, canonical +0, finite inputs).

#include <cuda_bf16.h>
#include <cstdint>

namespace hopper_mxfp4 {

// Biased E8M0 exponent e of the smallest power of two s with amax / s <= 1.5 * 2^kMaxExp (E2M1: 6, kMaxExp 2;
// E4M3: 1.75 * 2^8 = 448 uses kMaxMantissa 0x600000, kMaxExp 8), floor e = 1. Exact on the FP32 bits of amax: the
// integer carry is the exponent ceiling.
template <uint32_t kMaxMantissa, uint32_t kMaxExp>
__device__ __forceinline__ uint32_t e8m0_ceil(float amax) {
  uint32_t const bits = __float_as_uint(amax) & 0x7FFFFFFFu;
  uint32_t const r = (bits + 0x7FFFFFu - kMaxMantissa) >> 23;
  return max(r, 1u + kMaxExp) - kMaxExp;
}
// MXFP4 weights use vLLM's rule (downcast_to_mxfp, the OCP MX shared exponent with amax rounded to one mantissa bit):
// 2^(floor(log2(amax rounded)) - 2), biased E8M0 clamped to [0, 254]. Elements above 6 saturate. An amax that rounds
// past the FP32 range (>= 1.75 * 2^127) becomes inf in vLLM and clamps to 254.
__device__ __forceinline__ uint32_t e8m0_mxfp4(float amax) {
  int32_t const r = static_cast<int32_t>(((__float_as_uint(amax) & 0x7FFFFFFFu) + 0x200000u) >> 23);
  return r >= 255 ? 254u : static_cast<uint32_t>(max(r - 2, 0));
}
__device__ __forceinline__ uint32_t e8m0_ceil_e4m3(float amax) { return e8m0_ceil<0x600000u, 8>(amax); }

// 2^(127 - e), the exact inverse scale; e = 254 gives the subnormal 2^-127.
__device__ __forceinline__ float e8m0_inv(uint32_t e) {
  return __uint_as_float(e <= 253u ? (254u - e) << 23 : 0x00400000u);
}

// max |x| over 8 BF16 values (4 bf16x2 words), exact.
__device__ __forceinline__ float amax8(const uint32_t (&w)[4]) {
  uint32_t m = 0;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    uint32_t a;
    asm("abs.bf16x2 %0, %1;" : "=r"(a) : "r"(w[i]));
    asm("max.bf16x2 %0, %1, %2;" : "=r"(m) : "r"(m), "r"(a));
  }
  uint32_t const hi = m & 0xFFFF0000u, lo = m << 16;  // both halves as FP32 bits
  return fmaxf(__uint_as_float(hi), __uint_as_float(lo));
}

// Magnitude code of |v| rounded to nearest, ties to even, on {0, 0.5, 1, 1.5, 2, 3, 4, 6}; above 6 saturates to 6.
__device__ __forceinline__ uint32_t e2m1_mag(float a) {
  return (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
}

// E2M1 code with canonical +0: the sign only on a non-zero magnitude.
__device__ __forceinline__ uint32_t e2m1_code(float v) {
  uint32_t const mag = e2m1_mag(fabsf(v));
  uint32_t const sign = (__float_as_uint(v) >> 28) & 0x8u;
  return mag | (mag ? sign : 0u);
}

// Two FP32 values -> two E4M3 bytes (lo in the low byte), RNE, saturating; -0 bytes cleared to +0.
__device__ __forceinline__ uint32_t e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  uint32_t v = r;
  // A byte equal to 0x80 (-0) becomes 0x00: clear bit 7 where the low 7 bits are zero.
  uint32_t const low7 = v & 0x7F7Fu;
  uint32_t const nz = ((low7 + 0x7F7Fu) & 0x8080u);  // bit 7 of each byte set iff its low 7 bits are non-zero
  return v & (0x7F7Fu | nz);
}

}  // namespace hopper_mxfp4
