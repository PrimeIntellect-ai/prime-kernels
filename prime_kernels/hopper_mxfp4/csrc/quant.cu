// MXFP4 weight and FP8-E8M0 activation quantizers for sm90. Weights: vLLM's MXFP4 scale rule and E2M1 rounding
// (identical decoded values to vLLM's `mxfp4_quantize`); activations: the smallest power-of-two scale that holds the
// block max in E4M3. Round to nearest even, every zero stored as +0.
//
// Each thread quantizes 8 consecutive elements (one 16-byte load); the threads of one scale block reduce their amax
// with shuffles, so loads and stores stay coalesced.

#include <ATen/cuda/CUDAContext.h>
#include <torch/all.h>

#include "mxfp4_common.cuh"

namespace hopper_mxfp4 {

template <int kLanes>  // threads per scale block
__device__ __forceinline__ float block_amax(float a) {
#pragma unroll
  for (int d = 1; d < kLanes; d *= 2) a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, d));
  return a;
}

__global__ void quantize_mxfp4_kernel(const uint4* __restrict__ x, int64_t n8, uint32_t* __restrict__ codes,
                                      uint8_t* __restrict__ scales) {
  int64_t const i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool const live = i < n8;
  uint4 const v = live ? x[i] : make_uint4(0, 0, 0, 0);
  uint32_t const w[4] = {v.x, v.y, v.z, v.w};
  float const amax = block_amax<4>(amax8(w));
  uint32_t const e = e8m0_mxfp4(amax);
  float const inv = e8m0_inv(e);
  uint32_t out = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float const lo = __uint_as_float(w[j] << 16) * inv, hi = __uint_as_float(w[j] & 0xFFFF0000u) * inv;
    out |= (e2m1_code(lo) | (e2m1_code(hi) << 4)) << (8 * j);
  }
  if (!live) return;
  codes[i] = out;
  if ((threadIdx.x & 3) == 0) scales[i / 4] = static_cast<uint8_t>(e);
}

template <int kBlock>
__global__ void quantize_fp8_e8m0_kernel(const uint4* __restrict__ x, int64_t n8, uint2* __restrict__ q,
                                         uint8_t* __restrict__ scales) {
  constexpr int kLanes = kBlock / 8;
  int64_t const i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool const live = i < n8;
  uint4 const v = live ? x[i] : make_uint4(0, 0, 0, 0);
  uint32_t const w[4] = {v.x, v.y, v.z, v.w};
  float const amax = block_amax<kLanes>(amax8(w));
  uint32_t const e = e8m0_ceil_e4m3(amax);
  float const inv = e8m0_inv(e);
  uint32_t b[4];
#pragma unroll
  for (int j = 0; j < 4; j++)
    b[j] = e4m3x2(__uint_as_float(w[j] << 16) * inv, __uint_as_float(w[j] & 0xFFFF0000u) * inv);
  if (!live) return;
  q[i] = make_uint2(b[0] | (b[1] << 16), b[2] | (b[3] << 16));
  if ((threadIdx.x & (kLanes - 1)) == 0) scales[i / kLanes] = static_cast<uint8_t>(e);
}

constexpr int kThreads = 256;

std::tuple<torch::Tensor, torch::Tensor> quantize_mxfp4(const torch::Tensor& x) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(), "x: contiguous CUDA bf16");
  int64_t const k = x.size(-1);
  TORCH_CHECK(k % 32 == 0, "the last dim must be a multiple of 32");
  auto sizes = x.sizes().vec();
  sizes.back() = k / 2;
  auto codes = torch::empty(sizes, x.options().dtype(at::kByte));
  sizes.back() = k / 32;
  auto scales = torch::empty(sizes, x.options().dtype(at::kByte));
  int64_t const n8 = x.numel() / 8;
  if (n8 > 0)
    quantize_mxfp4_kernel<<<(n8 + kThreads - 1) / kThreads, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint4*>(x.data_ptr()), n8, reinterpret_cast<uint32_t*>(codes.data_ptr()),
        scales.data_ptr<uint8_t>());
  return {codes, scales};
}

std::tuple<torch::Tensor, torch::Tensor> quantize_fp8_e8m0(const torch::Tensor& x, int64_t block) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(), "x: contiguous CUDA bf16");
  TORCH_CHECK(block == 32 || block == 128, "block must be 32 or 128");
  int64_t const k = x.size(-1);
  TORCH_CHECK(k % block == 0, "the last dim must be a multiple of the block");
  auto q = torch::empty(x.sizes(), x.options().dtype(at::kFloat8_e4m3fn));
  auto sizes = x.sizes().vec();
  sizes.back() = k / block;
  auto scales = torch::empty(sizes, x.options().dtype(at::kByte));
  int64_t const n8 = x.numel() / 8;
  if (n8 == 0) return {q, scales};
  auto stream = at::cuda::getCurrentCUDAStream();
  auto const* src = reinterpret_cast<const uint4*>(x.data_ptr());
  auto* dst = reinterpret_cast<uint2*>(q.data_ptr());
  int const grid = (n8 + kThreads - 1) / kThreads;
  if (block == 32)
    quantize_fp8_e8m0_kernel<32><<<grid, kThreads, 0, stream>>>(src, n8, dst, scales.data_ptr<uint8_t>());
  else
    quantize_fp8_e8m0_kernel<128><<<grid, kThreads, 0, stream>>>(src, n8, dst, scales.data_ptr<uint8_t>());
  return {q, scales};
}

}  // namespace hopper_mxfp4
