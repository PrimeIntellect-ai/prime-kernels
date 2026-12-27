// Per-token NVFP4 activation quantizer for sm90, bit-identical to FlashInfer 0.7.3's
// `nvfp4QuantAndPerTokenScaleKernel` with 4over6 (NVFP44Over6Config defaults: E4M3 max 448, MAE, exact error) and
// FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH=1 (tensorrt_llm/kernels/quantization.cuh and quantization_utils.cuh
// `cvt_warp_fp16_to_fp4`, one thread per 16-block, as here). FlashInfer JIT-compiles it with -use_fast_math, so every
// FP32 op flushes subnormals: the same op sequence runs here with explicit .ftz PTX. Only the sm100 E2M1 conversion
// instructions are replaced.

#include <ATen/cuda/CUDAContext.h>
#include <cfloat>
#include <torch/all.h>

#include "nvfp4_common.cuh"

namespace hopper_nvfp4 {

// E2M1 code -> float, exact: magnitude by bit placement into FP16 (e2m1 * 2^-14), then * 2^14.
__device__ __forceinline__ float e2m1_code_to_float(uint32_t code) {
  float const v = __half2float(__ushort_as_half(static_cast<unsigned short>((code & 7) << 9))) * 16384.0f;
  return (code & 8) ? -v : v;
}

// The dequantized E2M1 value of `code` given the dequantized magnitudes `base` of 1 and `base15` of 1.5: magnitudes
// 2^(e - 1) * (m ? 1.5 : 1) for exponent bits e > 0, 0.5 * m for e = 0. Exact while every value stays normal.
__device__ __forceinline__ float e2m1_dequant_scaled(uint32_t code, float base, float base15) {
  uint32_t const e = (code >> 1) & 3, m = code & 1;
  float const magnitude = (e | m) ? mul_rn_ftz(e && m ? base15 : base, __uint_as_float((126u + e) << 23)) : 0.0f;
  return (code & 8) ? -magnitude : magnitude;
}

// The 16 / LPB elements `v` (pairs 0..kPairs-1 of this lane, lane `sub` of the LPB lanes owning one 16-element block)
// with the row's encode scale `sf_scale` (448 * 6 / row amax) and `row_amax`, in the reference's op order: vecMax over
// the block, both 4/6 candidates, and |error| sums run sequentially over elements 0..15 (each lane continues the running
// sums of the previous one). Returns this lane's packed bytes (element 2i in the low nibble of byte i) and, on every
// lane, the block scale byte.
template <int LPB>
__device__ __forceinline__ uint64_t quantize_block_4over6(const __nv_bfloat162 (&v)[8 / LPB], int sub, float sf_scale,
                                                          float row_amax, uint8_t& sf_byte) {
  constexpr int kPairs = 8 / LPB;
  __nv_bfloat162 local_max = __habs2(v[0]);
#pragma unroll
  for (int i = 1; i < kPairs; i++) local_max = __hmax2(local_max, __habs2(v[i]));
#pragma unroll
  for (int o = 1; o < LPB; o <<= 1) {
    uint32_t const other = __shfl_xor_sync(0xFFFFFFFFu, reinterpret_cast<const uint32_t&>(local_max), o);
    local_max = __hmax2(local_max, reinterpret_cast<const __nv_bfloat162&>(other));
  }
  // TRT-LLM's binary cuda_max(bf16, bf16) is `a > b ? a : b` (unlike __hmax for NaN)
  float const vec_max = __bfloat162float(local_max.x > local_max.y ? local_max.x : local_max.y);
  bool const zero_block = flush(vec_max) == 0.0f;  // uniform over the block's lanes; no exit before the shuffles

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
  // q * sf * row_amax is exact (at most 2 + 4 + 8 significant bits) and scaling by a power of two commutes with the
  // division's rounding, so while every value stays normal the dequantized values need two divisions per candidate
  // (q = 1 and 1.5) instead of one per element. Blocks with values outside [2^-100, 2^100] divide per element.
  auto in_range = [&](float sf) {
    return sf == 0.0f || (mul_rn_ftz(mul_rn_ftz(0.5f, sf), row_amax) >= 0x1p-100f &&
                          mul_rn_ftz(mul_rn_ftz(6.0f, sf), row_amax) <= 0x1p100f);
  };
  bool const scaled = row_amax > 0.0f && in_range(sf4) && in_range(sf6);
  float base4 = 0.0f, base4_15 = 0.0f, base6 = 0.0f, base6_15 = 0.0f;
  if (scaled) {
    base4 = div_rn_ftz(mul_rn_ftz(sf4, row_amax), kErrorDenom);
    base4_15 = div_rn_ftz(mul_rn_ftz(mul_rn_ftz(1.5f, sf4), row_amax), kErrorDenom);
    base6 = div_rn_ftz(mul_rn_ftz(sf6, row_amax), kErrorDenom);
    base6_15 = div_rn_ftz(mul_rn_ftz(mul_rn_ftz(1.5f, sf6), row_amax), kErrorDenom);
  }

  uint64_t packed4 = 0, packed6 = 0;
  float err4[2 * kPairs], err6[2 * kPairs];
#pragma unroll
  for (int i = 0; i < kPairs; i++) {
    float2 const f = __bfloat1622float2(v[i]);
    uint32_t const byte4 = cvt_e2m1x2(mul_rn_ftz(f.x, out_scale4), mul_rn_ftz(f.y, out_scale4));
    uint32_t const byte6 = cvt_e2m1x2(mul_rn_ftz(f.x, out_scale6), mul_rn_ftz(f.y, out_scale6));
    packed4 |= static_cast<uint64_t>(byte4) << (8 * i);
    packed6 |= static_cast<uint64_t>(byte6) << (8 * i);
    float const x[2] = {f.x, f.y};
#pragma unroll
    for (int j = 0; j < 2; j++) {
      float deq4, deq6;
      if (scaled) {
        deq4 = e2m1_dequant_scaled(byte4 >> (4 * j), base4, base4_15);
        deq6 = e2m1_dequant_scaled(byte6 >> (4 * j), base6, base6_15);
      } else {
        float const q4 = e2m1_code_to_float(byte4 >> (4 * j)), q6 = e2m1_code_to_float(byte6 >> (4 * j));
        deq4 = row_amax > 0.0f ? div_rn_ftz(mul_rn_ftz(mul_rn_ftz(q4, sf4), row_amax), kErrorDenom)
                               : mul_rn_ftz(mul_rn_ftz(q4, sf4), global_decode);
        deq6 = row_amax > 0.0f ? div_rn_ftz(mul_rn_ftz(mul_rn_ftz(q6, sf6), row_amax), kErrorDenom)
                               : mul_rn_ftz(mul_rn_ftz(q6, sf6), global_decode);
      }
      err4[2 * i + j] = abs_ftz(sub_rn_ftz(deq4, x[j]));
      err6[2 * i + j] = abs_ftz(sub_rn_ftz(deq6, x[j]));
    }
  }
  float error4 = 0.0f, error6 = 0.0f;
#pragma unroll
  for (int step = 0; step < LPB; step++) {
    if (sub == step) {
#pragma unroll
      for (int e = 0; e < 2 * kPairs; e++) {
        error4 = add_rn_ftz(error4, err4[e]);
        error6 = add_rn_ftz(error6, err6[e]);
      }
    }
    if constexpr (LPB > 1) {
      error4 = __shfl_sync(0xFFFFFFFFu, error4, step, LPB);
      error6 = __shfl_sync(0xFFFFFFFFu, error6, step, LPB);
    }
  }
  if (zero_block) {
    sf_byte = 0;
    return 0;
  }
  bool const pick4 = error4 < error6;
  sf_byte = pick4 ? reinterpret_cast<const uint8_t&>(tmp4) : reinterpret_cast<const uint8_t&>(tmp6);
  return pick4 ? packed4 : packed6;
}

// LPB lanes per 16-element block (1: most work per thread, for throughput; 8: for latency at small M). A row's
// K / 16 * LPB threads span ceil(that / 256) CTAs of 256 threads, or one CTA holds 256 / that rows; every CTA reduces its
// rows' amax over the whole row first.
// F16: write the quantized values dequantized exactly into FP16 (e2m1 * sf * 2^-7, as dequant_act) instead of the
// packed codes and block scales.
template <int LPB, bool F16>
__global__ void __launch_bounds__(256)
    quantize_act_kernel(const __nv_bfloat162* __restrict__ x, int64_t num_rows, int num_blocks_per_row,
                        int threads_per_row, float global_scale_inv, uint8_t* __restrict__ packed,
                        uint8_t* __restrict__ sf_out, __half* __restrict__ values, float* __restrict__ token_scale) {
  constexpr int kPairs = 8 / LPB;
  int const cta_threads = min(threads_per_row, 256), rows_per_cta = 256 / cta_threads;
  int const ctas_per_row = threads_per_row / cta_threads;
  int const local_row = threadIdx.x / cta_threads, lt = threadIdx.x % cta_threads;
  int const part = blockIdx.x % ctas_per_row;
  int64_t const row = static_cast<int64_t>(blockIdx.x / ctas_per_row) * rows_per_cta + local_row;
  bool const active = row < num_rows;
  int const num_pairs = num_blocks_per_row * 8;
  const __nv_bfloat162* row_x = x + row * num_pairs;

  float local_amax = 0.0f;
  for (int p = lt; active && p < num_pairs; p += cta_threads) {
    __nv_bfloat162 const a = __habs2(row_x[p]);
    local_amax = max_ftz(local_amax, __bfloat162float(__hmax(a.x, a.y)));
  }
  // max is exact and order-independent (NaN-dropping like the reference)
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1)
    local_amax = max_ftz(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, mask));
  __shared__ float warp_amax[8];
  if (threadIdx.x % 32 == 0) warp_amax[threadIdx.x / 32] = local_amax;
  __syncthreads();
  int const warps_per_row = cta_threads / 32;
  float row_amax = warp_amax[local_row * warps_per_row];
  for (int w = 1; w < warps_per_row; w++) row_amax = max_ftz(row_amax, warp_amax[local_row * warps_per_row + w]);
  if (!active) return;  // whole warps: rows are warp-aligned

  float encode = 0.0f;
  if (row_amax != 0.0f) {
    float const global_scale = div_rn_ftz(1.0f, global_scale_inv);
    encode = min_ftz(div_rn_ftz(global_scale, row_amax), FLT_MAX);
    if (encode == 0.0f) encode = 1.0f;
  }
  if (lt == 0 && part == 0) token_scale[row] = encode != 0.0f ? div_rn_ftz(1.0f, encode) : 0.0f;

  // a warp past the row end idles through the shuffles
  int const b = (part * cta_threads + lt) / LPB, sub = lt % LPB;
  bool const valid = b < num_blocks_per_row;
  uint32_t w[kPairs] = {};
  if (valid) {
    const __nv_bfloat162* src = row_x + b * 8 + sub * kPairs;
    if constexpr (kPairs == 8) {
      uint4 const lo = reinterpret_cast<const uint4*>(src)[0], hi = reinterpret_cast<const uint4*>(src)[1];
      uint32_t const all[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
      for (int i = 0; i < 8; i++) w[i] = all[i];
    } else {
#pragma unroll
      for (int i = 0; i < kPairs; i++) w[i] = reinterpret_cast<const uint32_t*>(src)[i];
    }
  }
  __nv_bfloat162 v[kPairs];
#pragma unroll
  for (int i = 0; i < kPairs; i++) v[i] = reinterpret_cast<const __nv_bfloat162&>(w[i]);
  uint8_t sf_byte;
  uint64_t const bytes = quantize_block_4over6<LPB>(v, sub, encode, row_amax, sf_byte);
  if (valid && F16) {
    __half2 const s = scale_f16x2(sf_byte);
    uint32_t h[kPairs];
#pragma unroll
    for (int i = 0; i < kPairs; i++) {
      uint32_t const byte = static_cast<uint32_t>(bytes >> (8 * i)) & 0xFFu;
      h[i] = h2u(__hmul2(u2h(e2m1x2_to_f16x2(((byte & 0xFu) << 12) | ((byte >> 4) << 28))), s));
    }
    __half* dst = values + (row * num_blocks_per_row + b) * 16 + sub * 2 * kPairs;
    if constexpr (kPairs == 8) {
      reinterpret_cast<uint4*>(dst)[0] = make_uint4(h[0], h[1], h[2], h[3]);
      reinterpret_cast<uint4*>(dst)[1] = make_uint4(h[4], h[5], h[6], h[7]);
    } else if constexpr (kPairs == 4) {
      *reinterpret_cast<uint4*>(dst) = make_uint4(h[0], h[1], h[2], h[3]);
    } else if constexpr (kPairs == 2) {
      *reinterpret_cast<uint2*>(dst) = make_uint2(h[0], h[1]);
    } else {
      *reinterpret_cast<uint32_t*>(dst) = h[0];
    }
  } else if (valid) {
    int64_t const out = row * num_blocks_per_row + b;
    uint8_t* dst = packed + out * 8 + sub * kPairs;
    if constexpr (kPairs == 8) {
      *reinterpret_cast<uint2*>(dst) = make_uint2(static_cast<uint32_t>(bytes), static_cast<uint32_t>(bytes >> 32));
    } else if constexpr (kPairs == 4) {
      *reinterpret_cast<uint32_t*>(dst) = static_cast<uint32_t>(bytes);
    } else if constexpr (kPairs == 2) {
      *reinterpret_cast<uint16_t*>(dst) = static_cast<uint16_t>(bytes);
    } else {
      *dst = static_cast<uint8_t>(bytes);
    }
    if (sub == 0) sf_out[out] = sf_byte;
  }
}

}  // namespace hopper_nvfp4

namespace {

template <bool F16>
void launch_quantize_act(const torch::Tensor& x, double global_scale_inv, uint8_t* packed, uint8_t* sf, __half* values,
                         float* token_scale) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.is_contiguous());
  int64_t const M = x.size(0), K = x.size(1);
  TORCH_CHECK(K % 16 == 0);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "quantize_act_nvfp4: x must be 16-byte aligned");
  if (M == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  int const blocks_per_row = static_cast<int>(K / 16);
  auto launch = [&](auto kernel, int lanes_per_block) {
    // threads per row: a power of two >= 32 covering the row's blocks
    int threads_per_row = 32;
    while (threads_per_row < blocks_per_row * lanes_per_block) threads_per_row *= 2;
    int64_t const ctas = threads_per_row >= 256 ? M * (threads_per_row / 256) : (M + 256 / threads_per_row - 1) /
                                                                                     (256 / threads_per_row);
    kernel<<<ctas, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat162*>(x.data_ptr()), M, blocks_per_row,
                                     threads_per_row, static_cast<float>(global_scale_inv), packed, sf, values,
                                     token_scale);
  };
  // few blocks: spread each over 8 lanes for latency; many: one thread per block for throughput
  constexpr int64_t kLatencyBlocks = 32768;  // H200 crossover (24K blocks: 8 lanes 1.6x faster; 64K: 1.2x slower)
  if (M * blocks_per_row <= kLatencyBlocks) {
    launch(hopper_nvfp4::quantize_act_kernel<8, F16>, 8);
  } else {
    launch(hopper_nvfp4::quantize_act_kernel<1, F16>, 1);
  }
}

}  // namespace

// x: [M, K] bf16. Returns packed [M, K/2] uint8 (low nibble = even element), row-major block scales [M, K/16]
// (E4M3 bits as uint8) and per-token decode scales [M] fp32.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> quantize_act_nvfp4(const torch::Tensor& x,
                                                                           double global_scale_inv) {
  int64_t const M = x.size(0), K = x.size(1);
  auto opts = x.options().dtype(torch::kUInt8);
  auto packed = torch::empty({M, K / 2}, opts);
  auto sf = torch::empty({M, K / 16}, opts);
  auto token_scale = torch::empty({M}, x.options().dtype(torch::kFloat32));
  launch_quantize_act<false>(x, global_scale_inv, packed.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), nullptr,
                             token_scale.data_ptr<float>());
  return {packed, sf, token_scale};
}

// quantize_act with the values dequantized exactly into FP16 [M, K] (e2m1 * sf * 2^-7, as dequant_act) and the
// per-token decode scales [M] fp32.
std::tuple<torch::Tensor, torch::Tensor> quantize_act_f16_nvfp4(const torch::Tensor& x, double global_scale_inv) {
  auto values = torch::empty({x.size(0), x.size(1)}, x.options().dtype(torch::kHalf));
  auto token_scale = torch::empty({x.size(0)}, x.options().dtype(torch::kFloat32));
  launch_quantize_act<true>(x, global_scale_inv, nullptr, nullptr, reinterpret_cast<__half*>(values.data_ptr()),
                            token_scale.data_ptr<float>());
  return {values, token_scale};
}
