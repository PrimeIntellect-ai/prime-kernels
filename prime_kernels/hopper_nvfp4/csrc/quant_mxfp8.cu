// MXFP8 quantizer for sm90, bit-identical to FlashInfer 0.7.3's cute-dsl `mxfp8_quantize` (bf16 input), which
// vLLM 0.34 runs for its online MXFP8 linears on Blackwell (quantization/quantization_cute_dsl_utils.py):
// e8m0 = ue8m0_round_up(amax * fp32(1/448)), values = cvt.rn.satfinite.e4m3(clamp(x * 2^(127 - e8m0), +-448)).
// `dequantize` writes e4m3 * 2^(e8m0 - 127) as BF16 instead (exact), the operand a BF16 MMA consumes.

#include <ATen/cuda/CUDAContext.h>
#include <torch/all.h>

#include "nvfp4_common.cuh"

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

// One thread per 32-element block.
template <bool DEQUANT>
__global__ void quantize_mxfp8_kernel(const __nv_bfloat162* __restrict__ x, int64_t num_blocks, uint8_t* __restrict__ q,
                                      uint8_t* __restrict__ scales, __nv_bfloat162* __restrict__ deq) {
  int64_t const block = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (block >= num_blocks) return;
  __nv_bfloat162 v[16];
  const uint4* src = reinterpret_cast<const uint4*>(x + block * 16);
#pragma unroll
  for (int i = 0; i < 4; i++) *reinterpret_cast<uint4*>(&v[4 * i]) = src[i];

  float amax = 0.0f;
#pragma unroll
  for (int t = 0; t < 4; t++) {
    __nv_bfloat162 const m01 = __hmax2(__habs2(v[4 * t]), __habs2(v[4 * t + 1]));
    __nv_bfloat162 const m23 = __hmax2(__habs2(v[4 * t + 2]), __habs2(v[4 * t + 3]));
    __nv_bfloat162 const m = __hmax2(m01, m23);
    float const local = fmax_ptx(__bfloat162float(m.x), __bfloat162float(m.y));
    amax = t == 0 ? local : fmaxf(amax, local);
  }
  float const normalized_max = __fmul_rn(amax, 1.0f / 448.0f);
  uint32_t const e = float_to_ue8m0_round_up(normalized_max);
  float const inv_scale = ue8m0_to_inv_scale(e);

  if constexpr (!DEQUANT) scales[block] = static_cast<uint8_t>(e);
  float const descale = __uint_as_float(e << 23);  // 2^(e - 127); e == 0 -> 0 (the values are 0 then)
  uint32_t out[8];
#pragma unroll
  for (int i = 0; i < 16; i++) {
    float2 const f = __bfloat1622float2(v[i]);
    float const a = fmax_ptx(fmin_ptx(__fmul_rn(f.x, inv_scale), 448.0f), -448.0f);
    float const b = fmax_ptx(fmin_ptx(__fmul_rn(f.y, inv_scale), 448.0f), -448.0f);
    __nv_fp8x2_e4m3 const pair(make_float2(a, b));
    if constexpr (DEQUANT) {
      float2 const back = static_cast<float2>(pair);
      deq[block * 16 + i] = __floats2bfloat162_rn(__fmul_rn(back.x, descale), __fmul_rn(back.y, descale));
    } else {
      uint32_t const bits = reinterpret_cast<const uint16_t&>(pair);
      if (i % 2 == 0) out[i / 2] = bits;
      else out[i / 2] |= bits << 16;
    }
  }
  if constexpr (!DEQUANT) {
    uint4* dst = reinterpret_cast<uint4*>(q + block * 32);
    dst[0] = make_uint4(out[0], out[1], out[2], out[3]);
    dst[1] = make_uint4(out[4], out[5], out[6], out[7]);
  }
}

}  // namespace hopper_nvfp4

// x: [..., K] bf16 -> e4m3 values (as uint8, same shape) and E8M0 scales [..., K/32] (uint8).
std::tuple<torch::Tensor, torch::Tensor> quantize_mxfp8(const torch::Tensor& x) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous());
  int64_t const K = x.size(-1);
  TORCH_CHECK(K % 32 == 0);
  auto q = torch::empty(x.sizes(), x.options().dtype(torch::kUInt8));
  auto scale_shape = x.sizes().vec();
  scale_shape.back() = K / 32;
  auto scales = torch::empty(scale_shape, x.options().dtype(torch::kUInt8));
  int64_t const num_blocks = x.numel() / 32;
  if (num_blocks == 0) return {q, scales};
  hopper_nvfp4::quantize_mxfp8_kernel<false><<<(num_blocks + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat162*>(x.data_ptr()), num_blocks, q.data_ptr<uint8_t>(),
      scales.data_ptr<uint8_t>(), nullptr);
  return {q, scales};
}

// x: [..., K] bf16 -> the MXFP8 quantize-dequantize of x in bf16 (exact), written to `out`.
void dequantize_mxfp8(const torch::Tensor& x, torch::Tensor& out) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous());
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.is_contiguous() && out.numel() == x.numel());
  TORCH_CHECK(x.size(-1) % 32 == 0);
  int64_t const num_blocks = x.numel() / 32;
  if (num_blocks == 0) return;
  hopper_nvfp4::quantize_mxfp8_kernel<true><<<(num_blocks + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat162*>(x.data_ptr()), num_blocks, nullptr, nullptr,
      reinterpret_cast<__nv_bfloat162*>(out.data_ptr()));
}
