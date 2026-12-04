// Per-token NVFP4 activation quantizer for sm90, bit-identical to FlashInfer 0.7.3's
// `nvfp4QuantAndPerTokenScaleKernel` with 4over6 (NVFP44Over6Config defaults: E4M3 max 448, MAE, exact error) and
// FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH=1 (tensorrt_llm/kernels/quantization.cuh and quantization_utils.cuh
// `cvt_warp_fp16_to_fp4`, one thread per 16-block). FlashInfer JIT-compiles it with -use_fast_math, so every FP32
// op flushes subnormals: the same op sequence runs here with explicit .ftz PTX. Only the sm100 E2M1 conversion
// instructions are replaced.

#include <ATen/cuda/CUDAContext.h>
#include <cfloat>
#include <torch/all.h>

#include "nvfp4_common.cuh"

namespace hopper_nvfp4 {

__device__ __forceinline__ float e2m1_code_to_float(uint32_t code) {
  float const mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  float const v = mag[code & 7];
  return (code & 8) ? -v : v;
}

// One 16-element block with the row's encode scale `sf_scale` (448 * 6 / row amax) and `row_amax`.
__device__ __forceinline__ uint64_t quantize_block_4over6(const __nv_bfloat162 (&v)[8], float sf_scale,
                                                          float row_amax, uint8_t* sf_out) {
  __nv_bfloat162 local_max = __habs2(v[0]);
#pragma unroll
  for (int i = 1; i < 8; i++) local_max = __hmax2(local_max, __habs2(v[i]));
  // TRT-LLM's binary cuda_max(bf16, bf16) is `a > b ? a : b` (unlike __hmax for NaN)
  float const vec_max = __bfloat162float(local_max.x > local_max.y ? local_max.x : local_max.y);
  if (flush(vec_max) == 0.0f) {
    *sf_out = 0;
    return 0;
  }

  float const sf_high6 = mul_rn_ftz(div_rn_ftz(vec_max, 6.0f), sf_scale);
  float const sf_high4 = mul_rn_ftz(sf_high6, 1.5f);
  __nv_fp8_e4m3 const tmp4 = __nv_fp8_e4m3(sf_high4);
  __nv_fp8_e4m3 const tmp6 = __nv_fp8_e4m3(sf_high6);
  float const sf4 = float(tmp4);
  float const sf6 = float(tmp6);
  float const global_decode = div_rn_ftz(1.0f, sf_scale);
  float const out_scale4 = min_ftz(div_rn_ftz(1.0f, mul_rn_ftz(sf4, global_decode)), FLT_MAX);
  float const out_scale6 = min_ftz(div_rn_ftz(1.0f, mul_rn_ftz(sf6, global_decode)), FLT_MAX);
  constexpr float kErrorDenom = 6.0f * 448.0f;

  uint64_t bits4 = 0, bits6 = 0;
  float error4 = 0.0f, error6 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    float2 const f = __bfloat1622float2(v[i]);
    uint32_t const byte4 = cvt_e2m1x2(mul_rn_ftz(f.x, out_scale4), mul_rn_ftz(f.y, out_scale4));
    uint32_t const byte6 = cvt_e2m1x2(mul_rn_ftz(f.x, out_scale6), mul_rn_ftz(f.y, out_scale6));
    bits4 |= static_cast<uint64_t>(byte4) << (8 * i);
    bits6 |= static_cast<uint64_t>(byte6) << (8 * i);
    float const q4[2] = {e2m1_code_to_float(byte4 & 0xF), e2m1_code_to_float(byte4 >> 4)};
    float const q6[2] = {e2m1_code_to_float(byte6 & 0xF), e2m1_code_to_float(byte6 >> 4)};
    float const x[2] = {f.x, f.y};
#pragma unroll
    for (int j = 0; j < 2; j++) {
      float const deq4 = row_amax > 0.0f ? div_rn_ftz(mul_rn_ftz(mul_rn_ftz(q4[j], sf4), row_amax), kErrorDenom)
                                         : mul_rn_ftz(mul_rn_ftz(q4[j], sf4), global_decode);
      error4 = add_rn_ftz(error4, abs_ftz(sub_rn_ftz(deq4, x[j])));
      float const deq6 = row_amax > 0.0f ? div_rn_ftz(mul_rn_ftz(mul_rn_ftz(q6[j], sf6), row_amax), kErrorDenom)
                                         : mul_rn_ftz(mul_rn_ftz(q6[j], sf6), global_decode);
      error6 = add_rn_ftz(error6, abs_ftz(sub_rn_ftz(deq6, x[j])));
    }
  }
  if (error4 < error6) {
    *sf_out = reinterpret_cast<const uint8_t&>(tmp4);
    return bits4;
  }
  *sf_out = reinterpret_cast<const uint8_t&>(tmp6);
  return bits6;
}

// TPR threads per row (a multiple of 32), 128 / TPR rows per CTA.
template <int TPR>
__global__ void __launch_bounds__(128)
    quantize_act_kernel(const __nv_bfloat162* __restrict__ x, int64_t num_rows, int64_t num_blocks_per_row,
                        float global_scale_inv, uint64_t* __restrict__ packed, uint8_t* __restrict__ sf_out,
                        float* __restrict__ token_scale) {
  constexpr int kRowsPerCta = 128 / TPR;
  constexpr int kWarpsPerRow = TPR / 32;
  int const local_row = threadIdx.x / TPR, lt = threadIdx.x % TPR;
  int64_t const row = static_cast<int64_t>(blockIdx.x) * kRowsPerCta + local_row;
  bool const active = row < num_rows;
  const uint4* src = reinterpret_cast<const uint4*>(x + row * num_blocks_per_row * 8);

  float local_amax = 0.0f;
  for (int64_t b = lt; active && b < num_blocks_per_row; b += TPR) {
    __nv_bfloat162 v[8];
    *reinterpret_cast<uint4*>(&v[0]) = src[2 * b];
    *reinterpret_cast<uint4*>(&v[4]) = src[2 * b + 1];
    __nv_bfloat162 m = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
    for (int i = 0; i < 8; i++) m = __hmax2(m, __habs2(v[i]));
    local_amax = max_ftz(local_amax, __bfloat162float(__hmax(m.x, m.y)));
  }
  // max is exact and order-independent (NaN-dropping like the reference)
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1)
    local_amax = max_ftz(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, mask));
  float row_amax = local_amax;
  if constexpr (kWarpsPerRow > 1) {
    __shared__ float warp_amax[4];
    if (threadIdx.x % 32 == 0) warp_amax[threadIdx.x / 32] = local_amax;
    __syncthreads();
    row_amax = warp_amax[local_row * kWarpsPerRow];
#pragma unroll
    for (int w = 1; w < kWarpsPerRow; w++) row_amax = max_ftz(row_amax, warp_amax[local_row * kWarpsPerRow + w]);
  }
  if (!active) return;

  float encode = 0.0f;
  if (row_amax != 0.0f) {
    float const global_scale = div_rn_ftz(1.0f, global_scale_inv);
    encode = min_ftz(div_rn_ftz(global_scale, row_amax), FLT_MAX);
    if (encode == 0.0f) encode = 1.0f;
  }
  if (lt == 0) token_scale[row] = encode != 0.0f ? div_rn_ftz(1.0f, encode) : 0.0f;

  for (int64_t b = lt; b < num_blocks_per_row; b += TPR) {
    __nv_bfloat162 v[8];
    *reinterpret_cast<uint4*>(&v[0]) = src[2 * b];
    *reinterpret_cast<uint4*>(&v[4]) = src[2 * b + 1];
    int64_t const out = row * num_blocks_per_row + b;
    packed[out] = quantize_block_4over6(v, encode, row_amax, sf_out + out);
  }
}

}  // namespace hopper_nvfp4

// x: [M, K] bf16. Returns packed [M, K/2] uint8 (low nibble = even element), row-major block scales [M, K/16]
// (E4M3 bits as uint8) and per-token decode scales [M] fp32.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> quantize_act_nvfp4(const torch::Tensor& x,
                                                                           double global_scale_inv) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.is_contiguous());
  int64_t const M = x.size(0), K = x.size(1);
  TORCH_CHECK(K % 16 == 0);
  auto opts = x.options().dtype(torch::kUInt8);
  auto packed = torch::empty({M, K / 2}, opts);
  auto sf = torch::empty({M, K / 16}, opts);
  auto token_scale = torch::empty({M}, x.options().dtype(torch::kFloat32));
  if (M == 0) return {packed, sf, token_scale};
  auto stream = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto kernel, int rows_per_cta) {
    kernel<<<(M + rows_per_cta - 1) / rows_per_cta, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat162*>(x.data_ptr()), M, K / 16, static_cast<float>(global_scale_inv),
        reinterpret_cast<uint64_t*>(packed.data_ptr()), sf.data_ptr<uint8_t>(), token_scale.data_ptr<float>());
  };
  int64_t const blocks_per_row = K / 16;
  if (blocks_per_row <= 32) {
    launch(hopper_nvfp4::quantize_act_kernel<32>, 4);
  } else if (blocks_per_row <= 64) {
    launch(hopper_nvfp4::quantize_act_kernel<64>, 2);
  } else {
    launch(hopper_nvfp4::quantize_act_kernel<128>, 1);
  }
  return {packed, sf, token_scale};
}
