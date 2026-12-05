// MXFP8 quantizer for sm90, bit-identical to FlashInfer 0.7.3's cute-dsl `mxfp8_quantize` (bf16 input), which
// vLLM 0.34 runs for its online MXFP8 linears on Blackwell (quantization/quantization_cute_dsl_utils.py):
// e8m0 = ue8m0_round_up(amax * fp32(1/448)), values = cvt.rn.satfinite.e4m3(clamp(x * 2^(127 - e8m0), +-448)).
// `dequantize` writes e4m3 * 2^(e8m0 - 127) as BF16 instead (exact), the operand a BF16 MMA consumes.

#include <ATen/cuda/CUDAContext.h>
#include <torch/all.h>

#include "mxfp8_common.cuh"

namespace hopper_nvfp4 {

// One thread per 32-element block.
template <bool DEQUANT>
__global__ void quantize_mxfp8_kernel(const __nv_bfloat162* __restrict__ x, int64_t num_blocks, uint8_t* __restrict__ q,
                                      uint8_t* __restrict__ scales, __nv_bfloat162* __restrict__ deq) {
  asm volatile("griddepcontrol.launch_dependents;");  // lets a PDL-launched consumer (mxfp8_linear) start its prologue
  int64_t const block = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (block >= num_blocks) return;
  __nv_bfloat162 v[16];
  const uint4* src = reinterpret_cast<const uint4*>(x + block * 16);
#pragma unroll
  for (int i = 0; i < 4; i++) *reinterpret_cast<uint4*>(&v[4 * i]) = src[i];

  uint32_t e;
  float inv_scale;
  mxfp8_block_scale(v, e, inv_scale);

  if constexpr (!DEQUANT) scales[block] = static_cast<uint8_t>(e);
  float const descale = __uint_as_float(e << 23);  // 2^(e - 127); e == 0 -> 0 (the values are 0 then)
  uint32_t out[8];
#pragma unroll
  for (int i = 0; i < 16; i++) {
    __nv_fp8x2_e4m3 const pair = mxfp8_quantize_pair(v[i], inv_scale);
    if constexpr (DEQUANT) {
      float2 const back = static_cast<float2>(pair);
      v[i] = __floats2bfloat162_rn(__fmul_rn(back.x, descale), __fmul_rn(back.y, descale));
    } else {
      uint32_t const bits = reinterpret_cast<const uint16_t&>(pair);
      if (i % 2 == 0) out[i / 2] = bits;
      else out[i / 2] |= bits << 16;
    }
  }
  if constexpr (DEQUANT) {
    uint4* dst = reinterpret_cast<uint4*>(deq + block * 16);
#pragma unroll
    for (int i = 0; i < 4; i++) dst[i] = *reinterpret_cast<const uint4*>(&v[4 * i]);
  } else {
    uint4* dst = reinterpret_cast<uint4*>(q + block * 32);
    dst[0] = make_uint4(out[0], out[1], out[2], out[3]);
    dst[1] = make_uint4(out[4], out[5], out[6], out[7]);
  }
}

// Small CTAs: decode-sized inputs (a few thousand blocks) spread over more SMs.
constexpr int kQuantThreads = 64;

void launch_quantize_mxfp8(const __nv_bfloat16* x, int64_t num_blocks, uint8_t* q, uint8_t* scales,
                           cudaStream_t stream) {
  quantize_mxfp8_kernel<false><<<(num_blocks + kQuantThreads - 1) / kQuantThreads, kQuantThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat162*>(x), num_blocks, q, scales, nullptr);
}

}  // namespace hopper_nvfp4

// x: [..., K] bf16 -> e4m3 values (as uint8, same shape) and E8M0 scales [..., K/32] (uint8).
std::tuple<torch::Tensor, torch::Tensor> quantize_mxfp8(const torch::Tensor& x) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous());
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "quantize_mxfp8: x must be 16-byte aligned");
  int64_t const K = x.size(-1);
  TORCH_CHECK(K % 32 == 0);
  auto q = torch::empty(x.sizes(), x.options().dtype(torch::kUInt8));
  auto scale_shape = x.sizes().vec();
  scale_shape.back() = K / 32;
  auto scales = torch::empty(scale_shape, x.options().dtype(torch::kUInt8));
  int64_t const num_blocks = x.numel() / 32;
  if (num_blocks == 0) return {q, scales};
  hopper_nvfp4::launch_quantize_mxfp8(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), num_blocks,
                                      q.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(), at::cuda::getCurrentCUDAStream());
  return {q, scales};
}

// x: [..., K] bf16 -> the MXFP8 quantize-dequantize of x in bf16 (exact), written to `out`.
void dequantize_mxfp8(const torch::Tensor& x, torch::Tensor& out) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous());
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.is_contiguous() && out.numel() == x.numel());
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "dequantize_mxfp8: x must be 16-byte aligned");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "dequantize_mxfp8: out must be 16-byte aligned");
  TORCH_CHECK(x.size(-1) % 32 == 0);
  int64_t const num_blocks = x.numel() / 32;
  if (num_blocks == 0) return;
  int const threads = hopper_nvfp4::kQuantThreads;
  hopper_nvfp4::quantize_mxfp8_kernel<true><<<(num_blocks + threads - 1) / threads, threads, 0,
                                               at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat162*>(x.data_ptr()), num_blocks, nullptr, nullptr,
      reinterpret_cast<__nv_bfloat162*>(out.data_ptr()));
}
