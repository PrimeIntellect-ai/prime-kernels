// MXFP8 x MXFP8 linear for sm90 at small M (decode): y = mxfp8(x) @ W^T with W stored as E4M3 + E8M0 (one scale per
// 32 inputs). x is quantized once by `quantize_mxfp8` (the FlashInfer cute-dsl quantizer); the GEMM is launched with
// programmatic dependent launch, so its weight prefetch overlaps the quantizer.
//
// Exactness: E4M3 values are exact in FP16, so each m16n8k16 product is exact; the products of one 32-wide MX block
// are summed in FP32 (two MMAs into a zeroed block accumulator), then folded into the running FP32 sum as
// fma(block * 2^(sw - 127), 2^(sx - 127), acc), where both scalings are exact. Only the FP32 summation order differs
// from a GEMM on the dequantized operands.
//
// Weights must be in the `repack_mxfp8_weight` layout: per 16-row tile `rt` and 64-column chunk `kc`, 1 KB of codes
// (the lane's A-fragment codes of k16 steps 0-1 at 16 * lane, of steps 2-3 at 512 + 16 * lane) and 4 bytes per lane
// group g (the E8M0 scales of rows g and g + 8 for the chunk's two MX blocks).

#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <torch/all.h>

#include <numeric>

#include "mxfp8_common.cuh"

namespace hopper_nvfp4 {
namespace mxfp8_linear_impl {

constexpr int kWarps = 16;                  // consumer warps; one more warp issues the weight copies
constexpr int kThreads = (kWarps + 1) * 32;
constexpr int kChunk = 64;                  // K columns per chunk: 1 KB of codes + 32 B of scales per 16-row tile
constexpr int kStageChunks = kWarps;        // a stage holds one chunk per consumer warp
constexpr int kStageBytes = kStageChunks * (1024 + 32);
constexpr int kMaxStages = 8;

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t two_bytes) {
  __half2_raw const h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two_bytes), __NV_E4M3);
  return static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
}

__device__ __forceinline__ float e8m0_to_float(uint32_t e) { return __uint_as_float(e << 23); }

__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}

__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT;\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}

__device__ __forceinline__ void bulk_copy(uint32_t dst, const void* src, int bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}

__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, %0;" ::"n"(kWarps * 32) : "memory"); }

// One CTA per SM loops over groups of 16-feature tiles (swap-AB: weights are the A operand). A producer warp streams
// the weights in stages of kStageChunks consecutive (tile, chunk) pairs through a smem ring with bulk copies; consumer
// warp w takes chunk w of each stage, so a group's K is split over `split` warps per tile, and the per-warp FP32
// partials are added in fixed warp order. The CTA's BM = 8 * NT input rows sit in smem as raw E4M3 values (FP16,
// permuted so a lane's B fragments of one 32-wide block are one 16-byte load) plus the block scales as floats.
template <int NT>
__global__ void __launch_bounds__(kThreads, 1)
    mxfp8_linear_kernel(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                        const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
                        __nv_bfloat16* __restrict__ out, int M, int K, int N, int split, int num_stages) {
  constexpr int BM = 8 * NT;
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ __align__(8) uint64_t full_bar[kMaxStages], empty_bar[kMaxStages];
  int const stride = K + 32;  // halves per activation row: 16-byte loads of rows g and g + 1 hit disjoint banks
  int const num_chunks = K / kChunk, blocks_per_row = K / 32;
  unsigned char* ring = smem;  // [num_stages][kStageChunks KB of codes, then kStageChunks * 32 B of scales]
  __half* act = reinterpret_cast<__half*>(smem + num_stages * kStageBytes);  // [BM][K + 32]
  float* partials = reinterpret_cast<float*>(act + BM * stride);              // [2][kWarps][NT * 4][32 lanes]
  float* act_scale = partials + 2 * kWarps * NT * 4 * 32;  // [K / 32][4 (t)][NT][2]: rows nt*8 + 2t, nt*8 + 2t + 1

  int const tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  int const tiles_per_group = kWarps / split;
  int const stages_per_group = tiles_per_group * num_chunks / kStageChunks;
  int const num_groups = N / 16 / tiles_per_group;
  int const rounds = (num_groups - static_cast<int>(blockIdx.y) + gridDim.y - 1) / gridDim.y;
  int const row0 = blockIdx.x * BM;

  if (tid == 0) {
    for (int i = 0; i < num_stages; i++) {
      mbar_init(smem_u32(&full_bar[i]), 1);
      mbar_init(smem_u32(&empty_bar[i]), kWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp == kWarps) {  // producer: weights do not depend on the previous kernel, so start before griddepcontrol.wait
    if (lane == 0) {
      int slot = 0, q = 0;
      uint32_t phase = 0;  // of empty_bar[slot]'s previous completion
      for (int r = 0; r < rounds; r++) {
        int64_t const group = blockIdx.y + static_cast<int64_t>(r) * gridDim.y;
        for (int s = 0; s < stages_per_group; s++, q++) {
          if (q >= num_stages) mbar_wait(smem_u32(&empty_bar[slot]), phase);
          int64_t const chunk0 = group * tiles_per_group * num_chunks + s * kStageChunks;  // flat (tile, chunk) index
          uint32_t const dst = smem_u32(ring + slot * kStageBytes), bar = smem_u32(&full_bar[slot]);
          mbar_expect_tx(bar, kStageBytes);
          bulk_copy(dst, w_codes + chunk0 * 1024, kStageChunks * 1024, bar);
          bulk_copy(dst + kStageChunks * 1024, w_scales + chunk0 * 32, kStageChunks * 32, bar);
          if (++slot == num_stages) slot = 0, phase ^= (q >= num_stages);  // no wait before the first reuse
        }
      }
    }
    return;
  }

  // x prologue: expand the CTA's rows to FP16 in the permuted layout (all of a thread's loads in flight at once)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  {
    constexpr int kItems = 4;  // BM * K / 32 <= kItems * 512 (checked on the host)
    uint4 q[kItems][2];
    uint32_t e[kItems];
#pragma unroll
    for (int i = 0; i < kItems; i++) {
      int const u = tid + i * kWarps * 32, r = u / blocks_per_row, blk = u % blocks_per_row;
      q[i][0] = q[i][1] = make_uint4(0, 0, 0, 0);
      e[i] = 0;
      if (r < BM && row0 + r < M) {
        const uint4* src = reinterpret_cast<const uint4*>(xq + static_cast<int64_t>(row0 + r) * K + blk * 32);
        q[i][0] = src[0];
        q[i][1] = src[1];
        e[i] = xs[static_cast<int64_t>(row0 + r) * blocks_per_row + blk];
      }
    }
#pragma unroll
    for (int i = 0; i < kItems; i++) {
      int const u = tid + i * kWarps * 32, r = u / blocks_per_row, blk = u % blocks_per_row;
      if (r < BM) {
        const uint32_t* w = reinterpret_cast<const uint32_t*>(q[i]);
        uint32_t vals[16];  // FP16 pairs (2j, 2j + 1)
#pragma unroll
        for (int j = 0; j < 8; j++) {
          vals[2 * j] = e4m3x2_to_f16x2(w[j] & 0xFFFF);
          vals[2 * j + 1] = e4m3x2_to_f16x2(w[j] >> 16);
        }
        // 16-byte segment t holds the B-fragment pairs (t, t + 4) of k16 step 0 and (8 + t, 12 + t) of step 1
        uint4* dst = reinterpret_cast<uint4*>(act + r * stride + blk * 32);
#pragma unroll
        for (int t2 = 0; t2 < 4; t2++) dst[t2] = make_uint4(vals[t2], vals[t2 + 4], vals[t2 + 8], vals[t2 + 12]);
        act_scale[blk * BM + (r % 8) / 2 * 2 * NT + r / 8 * 2 + r % 2] = e8m0_to_float(e[i]);
      }
    }
  }
  consumer_sync();

  int const g = lane / 4, t = lane % 4;
  const uint4* xrow[NT];
#pragma unroll
  for (int nt = 0; nt < NT; nt++) xrow[nt] = reinterpret_cast<const uint4*>(act + (nt * 8 + g) * stride) + t;
  const float* xsc = act_scale + t * 2 * NT;
  // this warp's K chunk in stage s of a group: s * kStageChunks + warp (one tile per group) or warp % num_chunks
  int const c0 = tiles_per_group == 1 ? warp : warp % num_chunks, c_step = tiles_per_group == 1 ? kStageChunks : 0;
  int slot = 0;
  uint32_t phase = 0;
  for (int r = 0; r < rounds; r++) {
    float acc[NT][4] = {};
    for (int s = 0; s < stages_per_group; s++) {
      mbar_wait(smem_u32(&full_bar[slot]), phase);
      const unsigned char* st = ring + slot * kStageBytes;
      uint4 const codes[2] = {*reinterpret_cast<const uint4*>(st + warp * 1024 + lane * 16),
                              *reinterpret_cast<const uint4*>(st + warp * 1024 + 512 + lane * 16)};
      uint32_t const scales = *reinterpret_cast<const uint32_t*>(st + kStageChunks * 1024 + warp * 32 + g * 4);
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_u32(&empty_bar[slot]));
      if (++slot == num_stages) slot = 0, phase ^= 1;
      int const c = c0 + s * c_step;
#pragma unroll
      for (int half = 0; half < 2; half++) {  // one 32-wide MX block
        int const blk = 2 * c + half;
        uint4 b[NT];
#pragma unroll
        for (int nt = 0; nt < NT; nt++) b[nt] = xrow[nt][blk * 4];
        float xsv[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          float2 const v = reinterpret_cast<const float2*>(xsc + blk * BM)[nt];
          xsv[nt][0] = v.x, xsv[nt][1] = v.y;
        }
        float blk_acc[NT][4] = {};
        uint32_t const words[4] = {half ? codes[1].x : codes[0].x, half ? codes[1].y : codes[0].y,
                                   half ? codes[1].z : codes[0].z, half ? codes[1].w : codes[0].w};
#pragma unroll
        for (int j = 0; j < 2; j++) {
          uint32_t const lo = words[2 * j], hi = words[2 * j + 1];
          uint32_t const a[4] = {e4m3x2_to_f16x2(lo & 0xFFFF), e4m3x2_to_f16x2(lo >> 16), e4m3x2_to_f16x2(hi & 0xFFFF),
                                 e4m3x2_to_f16x2(hi >> 16)};
#pragma unroll
          for (int nt = 0; nt < NT; nt++) mma_f16(blk_acc[nt], a, j ? b[nt].z : b[nt].x, j ? b[nt].w : b[nt].y);
        }
        float const ws_lo = e8m0_to_float((scales >> (16 * half)) & 0xFF);      // row g
        float const ws_hi = e8m0_to_float((scales >> (16 * half + 8)) & 0xFF);  // row g + 8
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          acc[nt][0] = __fmaf_rn(__fmul_rn(blk_acc[nt][0], ws_lo), xsv[nt][0], acc[nt][0]);
          acc[nt][1] = __fmaf_rn(__fmul_rn(blk_acc[nt][1], ws_lo), xsv[nt][1], acc[nt][1]);
          acc[nt][2] = __fmaf_rn(__fmul_rn(blk_acc[nt][2], ws_hi), xsv[nt][0], acc[nt][2]);
          acc[nt][3] = __fmaf_rn(__fmul_rn(blk_acc[nt][3], ws_hi), xsv[nt][1], acc[nt][3]);
        }
      }
    }
    // group done: publish partials (double-buffered, one barrier per group), add them in warp order
    float* partial = partials + (r & 1) * kWarps * NT * 4 * 32;
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int e = 0; e < 4; e++) partial[(warp * NT * 4 + nt * 4 + e) * 32 + lane] = acc[nt][e];
    consumer_sync();
    int const group = blockIdx.y + r * gridDim.y;
    for (int o = tid; o < tiles_per_group * 16 * BM; o += kWarps * 32) {
      int const f = o % 16, tw = o / 16 % tiles_per_group, m = o / 16 / tiles_per_group;
      if (row0 + m < M) {
        // C fragment of feature f, token m: lane (f % 8) * 4 + (m % 8) / 2, element (f / 8) * 2 + m % 2
        const float* p = partial + ((tw * split * NT + m / 8) * 4 + (f / 8) * 2 + m % 2) * 32 + (f % 8) * 4 + (m % 8) / 2;
        float parts[kWarps];
#pragma unroll
        for (int s2 = 0; s2 < kWarps; s2++) parts[s2] = s2 < split ? p[s2 * NT * 4 * 32] : 0.0f;
        float v = parts[0];
#pragma unroll
        for (int s2 = 1; s2 < kWarps; s2++)
          if (s2 < split) v = __fadd_rn(v, parts[s2]);
        out[static_cast<int64_t>(row0 + m) * N + (group * tiles_per_group + tw) * 16 + f] = __float2bfloat16_rn(v);
      }
    }
  }
}

// E4M3 [N, K] + E8M0 [N, K/32] -> the kernel layout (see the file comment). One thread per (tile, chunk, lane).
__global__ void repack_kernel(const uint8_t* __restrict__ q, const uint8_t* __restrict__ s, uint8_t* __restrict__ codes,
                              uint8_t* __restrict__ scales, int N, int K) {
  int64_t const idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int const num_chunks = K / kChunk;
  if (idx >= static_cast<int64_t>(N / 16) * num_chunks * 32) return;
  int const lane = idx % 32;
  int const kc = (idx / 32) % num_chunks;
  int64_t const rt = idx / 32 / num_chunks;
  int const g = lane / 4, t = lane % 4;
  int64_t const r0 = rt * 16 + g, r1 = r0 + 8;
  uint8_t* dst = codes + (idx - lane) * 32 + lane * 16;  // steps 0-1 at 16 * lane, steps 2-3 at 512 + 16 * lane
#pragma unroll
  for (int j = 0; j < 4; j++) {
    int const k = kc * kChunk + 16 * j + 2 * t;
    uint8_t const b[8] = {q[r0 * K + k], q[r0 * K + k + 1], q[r1 * K + k], q[r1 * K + k + 1],
                          q[r0 * K + k + 8], q[r0 * K + k + 9], q[r1 * K + k + 8], q[r1 * K + k + 9]};
#pragma unroll
    for (int i = 0; i < 8; i++) dst[j / 2 * 512 + j % 2 * 8 + i] = b[i];
  }
  if (t == 0) {
    uint8_t* sd = scales + ((idx / 32) * 8 + g) * 4;
    sd[0] = s[r0 * (K / 32) + 2 * kc];
    sd[1] = s[r1 * (K / 32) + 2 * kc];
    sd[2] = s[r0 * (K / 32) + 2 * kc + 1];
    sd[3] = s[r1 * (K / 32) + 2 * kc + 1];
  }
}

}  // namespace mxfp8_linear_impl
}  // namespace hopper_nvfp4

namespace ml = hopper_nvfp4::mxfp8_linear_impl;

std::tuple<torch::Tensor, torch::Tensor> repack_mxfp8_weight(const torch::Tensor& q, const torch::Tensor& s) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 2 && q.is_contiguous() && s.is_contiguous());
  int64_t const N = q.size(0), K = q.size(1);
  TORCH_CHECK(N % 16 == 0 && K % ml::kChunk == 0 && s.numel() == N * K / 32);
  auto codes = torch::empty({N / 16, K / ml::kChunk, 32, 32}, q.options());
  auto scales = torch::empty({N / 16, K / ml::kChunk, 8, 4}, q.options());
  int64_t const n = (N / 16) * (K / ml::kChunk) * 32;
  ml::repack_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(),
      static_cast<int>(N), static_cast<int>(K));
  return {codes, scales};
}

namespace hopper_nvfp4 {
void launch_quantize_mxfp8(const __nv_bfloat16* x, int64_t num_blocks, uint8_t* q, uint8_t* scales,
                           cudaStream_t stream);
}

template <int NT>
static void launch_mxfp8_linear(const torch::Tensor& x, const torch::Tensor& codes, const torch::Tensor& scales,
                                torch::Tensor& out) {
  int const M = x.size(0), K = x.size(1), N = out.size(1);
  int const num_chunks = K / ml::kChunk;
  TORCH_CHECK(num_chunks % ml::kWarps == 0 || ml::kWarps % num_chunks == 0,
              "mxfp8_linear: K / 64 must divide or be a multiple of ", ml::kWarps);
  int const split = std::min(num_chunks, ml::kWarps);  // warps per tile
  int const tiles_per_group = ml::kWarps / split;
  TORCH_CHECK((N / 16) % tiles_per_group == 0, "mxfp8_linear: N must be a multiple of ", 16 * tiles_per_group);
  TORCH_CHECK(8 * NT * K / 32 <= 4 * ml::kWarps * 32, "mxfp8_linear: block_m ", 8 * NT, " too large for K ", K);
  size_t const fixed = 8 * NT * (K + 32) * sizeof(__half) + 2 * ml::kWarps * NT * 4 * 32 * sizeof(float) +
                       K / 32 * 8 * NT * sizeof(float);
  auto const* props = at::cuda::getCurrentDeviceProperties();
  size_t const avail = props->sharedMemPerBlockOptin - 1024;  // static barriers
  int const num_stages = avail > fixed ? std::min<int>(ml::kMaxStages, (avail - fixed) / ml::kStageBytes) : 0;
  TORCH_CHECK(num_stages >= 2, "mxfp8_linear: block_m ", 8 * NT, " too large for K ", K);
  size_t const smem = fixed + num_stages * ml::kStageBytes;
  auto kernel = ml::mxfp8_linear_kernel<NT>;
  TORCH_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess);

  cudaStream_t const stream = at::cuda::getCurrentCUDAStream();
  auto xq = torch::empty({M, K}, x.options().dtype(torch::kUInt8));
  auto xs = torch::empty({M, K / 32}, x.options().dtype(torch::kUInt8));
  hopper_nvfp4::launch_quantize_mxfp8(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                      static_cast<int64_t>(M) * K / 32, xq.data_ptr<uint8_t>(), xs.data_ptr<uint8_t>(),
                                      stream);

  int const row_blocks = (M + 8 * NT - 1) / (8 * NT);
  int const num_groups = N / 16 / tiles_per_group;
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(row_blocks, std::min(num_groups, std::max(1, props->multiProcessorCount / row_blocks)));
  config.blockDim = dim3(ml::kThreads);
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attr;
  config.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&config, kernel, xq.data_ptr<uint8_t>(), xs.data_ptr<uint8_t>(),
                                 codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(),
                                 reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, K, N, split,
                                 num_stages) == cudaSuccess);
}

// out[M, N] = mxfp8(x[M, K]) @ W^T for W from repack_mxfp8_weight; block_m = 8 * NT rows per CTA.
void mxfp8_linear(const torch::Tensor& x, const torch::Tensor& codes, const torch::Tensor& scales, torch::Tensor& out,
                  int64_t block_m) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.is_contiguous());
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.is_contiguous() && out.size(0) == x.size(0));
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "mxfp8_linear: x must be 16-byte aligned");
  TORCH_CHECK(codes.size(0) * 16 == out.size(1) && codes.size(1) * ml::kChunk == x.size(1));
  if (x.size(0) == 0) return;
  if (block_m == 8) return launch_mxfp8_linear<1>(x, codes, scales, out);
  if (block_m == 16) return launch_mxfp8_linear<2>(x, codes, scales, out);
  if (block_m == 24) return launch_mxfp8_linear<3>(x, codes, scales, out);
  if (block_m == 32) return launch_mxfp8_linear<4>(x, codes, scales, out);
  TORCH_CHECK(false, "mxfp8_linear: unsupported block_m ", block_m);
}
