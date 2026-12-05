// Routing and top-k finalize of FlashInfer 0.7.3's trtllm-gen fused MoE as vLLM 0.34 runs it for Qwen3.5/3.6
// (RoutingMethodType::RenormalizeNaive, executed as top-k on the raw logits then softmax over the k survivors),
// bit-identical. The module is JIT-compiled with -use_fast_math, so expf / division / mul-add become
// ex2.approx.ftz / div.approx.ftz / fma.rn.ftz; the same PTX is issued here.

#include <ATen/cuda/CUDAContext.h>
#include <torch/all.h>

#include "nvfp4_common.cuh"

namespace hopper_nvfp4 {

__device__ __forceinline__ float ex2_approx_ftz(float a) {
  float d;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(d) : "f"(a));
  return d;
}

__device__ __forceinline__ float div_approx_ftz(float a, float b) {
  float d;
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

__device__ __forceinline__ float fma_rn_ftz(float a, float b, float c) {
  float d;
  asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}

// TRT-LLM's TopKRedType key: cub radix order of the value bits above 65535 - index (ties -> lower index). BF16
// logits give 32-bit keys, FP32 logits 64-bit keys; the top-k and the softmax then run on the logit's own type.
template <typename T>
struct RouteKey;

template <>
struct RouteKey<__nv_bfloat16> {
  using Key = uint32_t;
  __device__ __forceinline__ static Key make(__nv_bfloat16 value, int expert) {
    uint32_t const bits = __bfloat16_as_ushort(value);
    uint32_t const ordered = (bits & 0x8000u) ? (~bits & 0xFFFFu) : (bits | 0x8000u);
    return (ordered << 16) | (65535u - static_cast<uint32_t>(expert));
  }
  __device__ __forceinline__ static float score(Key key) {
    uint32_t const ordered = key >> 16;
    uint32_t const bits = (ordered & 0x8000u) ? (ordered & 0x7FFFu) : (~ordered & 0xFFFFu);
    return __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(bits)));
  }
  __device__ __forceinline__ static Key warp_max(Key key) { return __reduce_max_sync(0xFFFFFFFFu, key); }
};

template <>
struct RouteKey<float> {
  using Key = uint64_t;
  __device__ __forceinline__ static Key make(float value, int expert) {
    uint32_t const bits = __float_as_uint(value);
    uint32_t const ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return (static_cast<uint64_t>(ordered) << 32) | (65535u - static_cast<uint32_t>(expert));
  }
  __device__ __forceinline__ static float score(Key key) {
    uint32_t const ordered = static_cast<uint32_t>(key >> 32);
    return __uint_as_float((ordered & 0x80000000u) ? (ordered & 0x7FFFFFFFu) : ~ordered);
  }
  __device__ __forceinline__ static Key warp_max(Key key) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      Key const other = __shfl_xor_sync(0xFFFFFFFFu, key, mask);
      key = other > key ? other : key;
    }
    return key;
  }
};

// One warp per token. Slot k of the output is the k-th largest logit.
template <typename T, int TOP_K, int PER_LANE>
__global__ void route_kernel(const T* __restrict__ logits, int64_t num_tokens, int num_experts,
                             int32_t* __restrict__ topk_ids, __nv_bfloat16* __restrict__ topk_weights) {
  using Key = typename RouteKey<T>::Key;
  int64_t const token = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  int const lane = threadIdx.x % 32;
  if (token >= num_tokens) return;
  const T* row = logits + token * num_experts;

  Key keys[PER_LANE];
#pragma unroll
  for (int i = 0; i < PER_LANE; i++) {
    int const e = lane + 32 * i;
    keys[i] = e < num_experts ? RouteKey<T>::make(row[e], e) : Key{0};
  }
  Key mine = 0;
#pragma unroll
  for (int k = 0; k < TOP_K; k++) {
    Key best = keys[0];
#pragma unroll
    for (int i = 1; i < PER_LANE; i++) best = keys[i] > best ? keys[i] : best;
    best = RouteKey<T>::warp_max(best);
#pragma unroll
    for (int i = 0; i < PER_LANE; i++) keys[i] = keys[i] == best ? Key{0} : keys[i];
    if (lane == k) mine = best;
  }

  float const score = RouteKey<T>::score(mine);
  float const max_score = __shfl_sync(0xFFFFFFFFu, score, 0);
  // expf(x) under fast math: ex2.approx.ftz(x * log2(e))
  float e = lane < TOP_K ? ex2_approx_ftz(mul_rn_ftz(sub_rn_ftz(score, max_score), 1.44269502162933349609f)) : 0.0f;
  float sum = e;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sum = add_rn_ftz(sum, __shfl_xor_sync(0xFFFFFFFFu, sum, mask));
  if (lane < TOP_K) {
    topk_ids[token * TOP_K + lane] = 65535 - static_cast<int32_t>(mine & 0xFFFFu);
    topk_weights[token * TOP_K + lane] = __float2bfloat16_rn(div_approx_ftz(e, sum));
  }
}

// out[t] = bf16(sum_k w[t, k] * y[t * TOP_K + k]) in FP32 with FMA. K_SPLIT > 1 is the small-batch finalize:
// slot groups {g, g + K_SPLIT, ...} are summed separately, then added in group order.
template <int TOP_K, int K_SPLIT>
__global__ void finalize_kernel(const uint4* __restrict__ y, const __nv_bfloat16* __restrict__ w, uint4* __restrict__ out,
                                int64_t num_tokens, int64_t num_vecs) {
  int64_t const idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_tokens * num_vecs) return;
  int64_t const token = idx / num_vecs;
  int64_t const vec = idx % num_vecs;

  float acc[8];
#pragma unroll
  for (int g = 0; g < K_SPLIT; g++) {
    float part[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = g; k < TOP_K; k += K_SPLIT) {
      float const scale = __bfloat162float(w[token * TOP_K + k]);
      uint4 const v = y[(token * TOP_K + k) * num_vecs + vec];
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float2 const f = __bfloat1622float2(h[i]);
        part[2 * i] = fma_rn_ftz(scale, f.x, part[2 * i]);
        part[2 * i + 1] = fma_rn_ftz(scale, f.y, part[2 * i + 1]);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = g == 0 ? part[i] : add_rn_ftz(acc[i], part[i]);
  }
  uint4 res;
  __nv_bfloat162* r = reinterpret_cast<__nv_bfloat162*>(&res);
#pragma unroll
  for (int i = 0; i < 4; i++) r[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
  out[idx] = res;
}

}  // namespace hopper_nvfp4

// logits [T, E] bf16 or fp32 -> topk_ids [T, top_k] int32, topk_weights [T, top_k] bf16.
std::tuple<torch::Tensor, torch::Tensor> route_renormalize(const torch::Tensor& logits, int64_t top_k) {
  bool const fp32 = logits.scalar_type() == torch::kFloat32;
  TORCH_CHECK(logits.is_cuda() && (fp32 || logits.scalar_type() == torch::kBFloat16) && logits.dim() == 2 &&
              logits.is_contiguous());
  TORCH_CHECK(top_k == 8, "only top_k = 8 is instantiated");
  int64_t const T = logits.size(0), E = logits.size(1);
  TORCH_CHECK(E <= 256 && E >= top_k);
  auto ids = torch::empty({T, top_k}, logits.options().dtype(torch::kInt32));
  auto weights = torch::empty({T, top_k}, logits.options().dtype(torch::kBFloat16));
  if (T == 0) return {ids, weights};
  int const threads = 256;
  int64_t const blocks = (T * 32 + threads - 1) / threads;
  auto const stream = at::cuda::getCurrentCUDAStream();
  auto* const out = reinterpret_cast<__nv_bfloat16*>(weights.data_ptr());
  if (fp32) {
    hopper_nvfp4::route_kernel<float, 8, 8><<<blocks, threads, 0, stream>>>(
        logits.data_ptr<float>(), T, static_cast<int>(E), ids.data_ptr<int32_t>(), out);
  } else {
    hopper_nvfp4::route_kernel<__nv_bfloat16, 8, 8><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()), T, static_cast<int>(E), ids.data_ptr<int32_t>(),
        out);
  }
  return {ids, weights};
}

// y [T * top_k, N] bf16 (row t * top_k + k), topk_weights [T, top_k] bf16 -> out [T, N] bf16.
void moe_finalize(const torch::Tensor& y, const torch::Tensor& topk_weights, torch::Tensor& out) {
  TORCH_CHECK(y.scalar_type() == torch::kBFloat16 && topk_weights.scalar_type() == torch::kBFloat16 &&
              out.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(y.is_contiguous() && topk_weights.is_contiguous() && out.is_contiguous());
  TORCH_CHECK(reinterpret_cast<uintptr_t>(y.data_ptr()) % 16 == 0, "moe_finalize: y must be 16-byte aligned");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "moe_finalize: out must be 16-byte aligned");
  int64_t const T = topk_weights.size(0), top_k = topk_weights.size(1), N = out.size(-1);
  TORCH_CHECK(top_k == 8, "only top_k = 8 is instantiated");
  TORCH_CHECK(N % 8 == 0 && y.numel() == T * top_k * N && out.numel() == T * N);
  if (T == 0) return;
  // FlashInfer's dispatch: the small-batch kernel (k split in 2 for top_k = 8) when its plain grid of
  // ceil(N / 256) x min(T, 8192) blocks is under 1184 (148 SMs x 8 blocks).
  bool const small_batch = ((N + 255) / 256) * std::min<int64_t>(T, 8192) < 1184;
  int64_t const num_vecs = N / 8;
  int const threads = 256;
  int64_t const blocks = (T * num_vecs + threads - 1) / threads;
  auto stream = at::cuda::getCurrentCUDAStream();
  auto const* yp = reinterpret_cast<const uint4*>(y.data_ptr());
  auto const* wp = reinterpret_cast<const __nv_bfloat16*>(topk_weights.data_ptr());
  auto* op = reinterpret_cast<uint4*>(out.data_ptr());
  if (small_batch) {
    hopper_nvfp4::finalize_kernel<8, 2><<<blocks, threads, 0, stream>>>(yp, wp, op, T, num_vecs);
  } else {
    hopper_nvfp4::finalize_kernel<8, 1><<<blocks, threads, 0, stream>>>(yp, wp, op, T, num_vecs);
  }
}
