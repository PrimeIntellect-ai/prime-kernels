// NVFP4 weight quantizer for sm90, bit-identical to vLLM's `scaled_fp4_quant` (csrc/quantization/fp4,
// `cvt_warp_fp16_to_fp4`, NVFP4 path, v0.34.0) as called by the online MoE weight quantization: per 16-block
// sf = e4m3(global * (amax * rcp(6))), values x * rcp(sf * rcp(global)) rounded to E2M1. Only the sm100 e2m1
// conversion instruction is replaced (nvfp4_common.cuh).

#include <ATen/cuda/CUDAContext.h>
#include <torch/all.h>

#include "nvfp4_common.cuh"

namespace hopper_nvfp4 {

__global__ void quantize_weight_kernel(const __nv_bfloat162* __restrict__ w, const float* __restrict__ global_scale,
                                       uint2* __restrict__ packed, uint8_t* __restrict__ sf_out,
                                       int64_t num_blocks, int64_t blocks_per_expert) {
  int64_t const block = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (block >= num_blocks) return;

  __nv_bfloat162 v[8];
  const uint4* src = reinterpret_cast<const uint4*>(w + block * 8);
  *reinterpret_cast<uint4*>(&v[0]) = src[0];
  *reinterpret_cast<uint4*>(&v[4]) = src[1];

  __nv_bfloat162 local_max = __habs2(v[0]);
#pragma unroll
  for (int i = 1; i < 8; i++) local_max = __hmax2(local_max, __habs2(v[i]));
  float const vec_max = __bfloat162float(__hmax(local_max.x, local_max.y));

  float const sf_scale = global_scale[block / blocks_per_expert];
  float sf_value = sf_scale * (vec_max * rcp_approx_ftz(6.0f));
  __nv_fp8_e4m3 const sf8 = __nv_fp8_e4m3(sf_value);
  sf_out[block] = reinterpret_cast<const uint8_t&>(sf8);
  sf_value = float(sf8);
  float const out_scale = sf_value != 0.0f ? rcp_approx_ftz(sf_value * rcp_approx_ftz(sf_scale)) : 0.0f;

  uint32_t lo = 0, hi = 0;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 const f = __bfloat1622float2(v[i]);
    lo |= cvt_e2m1x2(f.x * out_scale, f.y * out_scale) << (8 * i);
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 const f = __bfloat1622float2(v[4 + i]);
    hi |= cvt_e2m1x2(f.x * out_scale, f.y * out_scale) << (8 * i);
  }
  packed[block] = make_uint2(lo, hi);
}

}  // namespace hopper_nvfp4

// w: [E, N, K] bf16, global_scale: [E] fp32 encode scale (448 * 6 / amax). Returns packed [E, N, K/2] uint8 (low
// nibble = even element) and row-major block scales [E, N, K/16] (E4M3 bits as uint8).
std::tuple<torch::Tensor, torch::Tensor> quantize_weight_nvfp4(const torch::Tensor& w,
                                                               const torch::Tensor& global_scale) {
  TORCH_CHECK(w.is_cuda() && w.scalar_type() == torch::kBFloat16 && w.dim() == 3 && w.is_contiguous());
  TORCH_CHECK(global_scale.scalar_type() == torch::kFloat32 && global_scale.numel() == w.size(0));
  int64_t const E = w.size(0), N = w.size(1), K = w.size(2);
  TORCH_CHECK(K % 16 == 0);
  auto opts = w.options().dtype(torch::kUInt8);
  auto packed = torch::empty({E, N, K / 2}, opts);
  auto sf = torch::empty({E, N, K / 16}, opts);
  int64_t const num_blocks = E * N * K / 16;
  if (num_blocks == 0) return {packed, sf};
  int const threads = 256;
  int64_t const grid = (num_blocks + threads - 1) / threads;
  hopper_nvfp4::quantize_weight_kernel<<<grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat162*>(w.data_ptr()), global_scale.contiguous().data_ptr<float>(),
      reinterpret_cast<uint2*>(packed.data_ptr()), sf.data_ptr<uint8_t>(), num_blocks, N * K / 16);
  return {packed, sf};
}
