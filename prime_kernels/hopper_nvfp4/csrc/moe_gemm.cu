// Grouped NVFP4 x NVFP4 expert GEMM for sm90. Weights are the MMA A operand (16 output features per m16n8k16 tile),
// tokens the B operand (8 per tile), so each expert's weights stream through registers once per block of 8 * NT rows.
//
// Exactness: both operands are dequantized to FP16 exactly. The E2M1 code becomes e2m1 * 2^-14 by bit placement
// (subnormal for 0.5). Weights are multiplied by their E4M3 scale converted with cvt (e2m1 * sf * 2^-14: at most 6
// significant bits on the 2^-24 grid); activations by sf * 2^7 from bit placement and an exact power-of-two multiply
// (e2m1 * sf * 2^-7). Products are exact in the FP32 accumulator, which the epilogue scales back by 2^21 (exact) before
// the per-token and per-expert scales, SwiGLU and one BF16 rounding, as in the reference epilogue.
//
// Weights must be in the `repack_weight` layout: per expert, 16-row tile `rt` and 64-column chunk `kc`, one uint4 per
// lane (4 k16 steps, one 32-bit word each = the lane's 8 A-fragment codes, bit-placed for `dequant_a`) and one uint2
// per lane group (the E4M3 scales of rows g and g + 8 for the 4 steps).

#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <torch/all.h>

#include "nvfp4_common.cuh"

namespace hopper_nvfp4 {

constexpr int kGemmWarps = 4;
constexpr int kTileN = kGemmWarps * 16;     // output features per CTA
constexpr int kChunk = 64;                  // K per weight load (repack layout)
constexpr int kDepth = 4;                   // weight chunks in flight per lane
constexpr int kStageK = kChunk * kDepth;    // K per activation stage
constexpr int kActStride = kStageK + 8;     // halves per smem activation row (+8: conflict-free B fragments)
constexpr float kAccScale = 2097152.0f;     // weights carry 2^-14, activations 2^-7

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

// 16 canonical packed E2M1 codes (element 2i in the low nibble of byte i) -> 8 fp16x2 of e2m1 * sf * 2^-7.
__device__ __forceinline__ void dequant_block16(uint2 codes, __half2 s, uint32_t (&out)[8]) {
  uint32_t const w[2] = {codes.x, codes.y};
#pragma unroll
  for (int h = 0; h < 2; h++) {
    uint32_t const q = w[h];
    __half2 const p04 = __hmul2(u2h(e2m1x2_to_f16x2(q << 12)), s);
    __half2 const p15 = __hmul2(u2h(e2m1x2_to_f16x2(q << 8)), s);
    __half2 const p26 = __hmul2(u2h(e2m1x2_to_f16x2(q << 4)), s);
    __half2 const p37 = __hmul2(u2h(e2m1x2_to_f16x2(q)), s);
    out[4 * h + 0] = h2u(__lows2half2(p04, p15));
    out[4 * h + 1] = h2u(__lows2half2(p26, p37));
    out[4 * h + 2] = h2u(__highs2half2(p04, p15));
    out[4 * h + 3] = h2u(__highs2half2(p26, p37));
  }
}

// Two E4M3 bytes (low byte -> low half) -> fp16x2, exact.
__device__ __forceinline__ __half2 e4m3x2_to_f16x2(uint32_t bytes) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<uint16_t>(bytes)));
  return u2h(r);
}

// A fragment of k16 step j from a lane's repacked word and the scales of rows g / g + 8. Each fragment register is
// the word shifted so its two codes' signs land on bits 15 / 31 and magnitudes on bits 9-11 / 25-27 (e2m1 * 2^-14);
// repack_weight places them so registers 0 and 1 need one mask, 2 and 3 a separate sign and magnitude shift.
__device__ __forceinline__ void dequant_a(uint32_t q, uint2 scales, int j, uint32_t (&a)[4]) {
  constexpr uint32_t kSign = 0x80008000u, kMag = 0x0E000E00u;
  uint32_t const sbytes = j < 2 ? scales.x : scales.y;
  __half2 const s = e4m3x2_to_f16x2(sbytes >> (16 * (j % 2)));
  __half2 const s_lo = __low2half2(s), s_hi = __high2half2(s);
  a[0] = h2u(__hmul2(u2h(q & (kSign | kMag)), s_lo));
  a[1] = h2u(__hmul2(u2h((q << 3) & (kSign | kMag)), s_hi));
  a[2] = h2u(__hmul2(u2h(((q << 1) & kSign) | ((q << 6) & kMag)), s_lo));
  a[3] = h2u(__hmul2(u2h(((q << 2) & kSign) | ((q << 9) & kMag)), s_hi));
}

__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 ld_stream(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 ld_stream(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

// One 64-wide weight chunk against the staged activations; gate and up share each B fragment.
template <int NT, bool GATED>
__device__ __forceinline__ void mma_chunk(float (&acc)[NT][4], float (&acc_up)[NT][4], uint4 codes, uint2 scales,
                                          uint4 codes_up, uint2 scales_up, const __half* act, int stride, int k0,
                                          int lane) {
  int const g = lane / 4, t = lane % 4;
  uint32_t const words[4] = {codes.x, codes.y, codes.z, codes.w};
  uint32_t const words_up[4] = {codes_up.x, codes_up.y, codes_up.z, codes_up.w};
#pragma unroll
  for (int j = 0; j < 4; j++) {
    uint32_t a[4], au[4];
    dequant_a(words[j], scales, j, a);
    if constexpr (GATED) dequant_a(words_up[j], scales_up, j, au);
    int const k = k0 + 16 * j + 2 * t;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const __half* row = act + (nt * 8 + g) * stride + k;
      uint32_t const b0 = *reinterpret_cast<const uint32_t*>(row);
      uint32_t const b1 = *reinterpret_cast<const uint32_t*>(row + 8);
      mma_f16(acc[nt], a, b0, b1);
      if constexpr (GATED) mma_f16(acc_up[nt], au, b0, b1);
    }
  }
}

// Swap-AB grouped GEMM: each warp owns one 16-feature weight tile and a second one (the up tile when GATED, the tile
// n_out / 2 features further when PAIRED) and streams them over K
// through a kDepth-deep register ring; the CTA's BM activation rows are staged kStageK at a time into double-buffered
// smem as exact FP16 (e2m1 * sf * 2^-7), the next stage loaded into registers while the current one is consumed.
template <int NT, bool GATED, bool A_PER_TOKEN, bool PAIRED>
__global__ void __launch_bounds__(kGemmWarps * 32, NT == 1 ? 5 : 1)
    moe_gemm_kernel(const uint8_t* __restrict__ a_packed, const uint8_t* __restrict__ a_sf,
                    const float* __restrict__ a_scale, const uint4* __restrict__ w_codes,
                    const uint2* __restrict__ w_scales, const float* __restrict__ w_scale2,
                    __nv_bfloat16* __restrict__ out, const int32_t* __restrict__ sorted_ids,
                    const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ num_post_padded,
                    int num_valid, int top_k, int K, int n_out, int w_rows) {
  constexpr int BM = 8 * NT;
  constexpr int kThreads = kGemmWarps * 32;
  int const block = blockIdx.x;
  if (block * BM >= *num_post_padded) return;
  int const expert = expert_ids[block];
  if (expert < 0) return;

  extern __shared__ __align__(16) unsigned char smem[];
  __half* act = reinterpret_cast<__half*>(smem);  // [2][BM][kActStride]
  __shared__ int rows[BM];
  __shared__ float row_scale[BM];

  int const tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  int const num_chunks = K / kChunk;
  int const blocks_per_row = K / 16;

  // weight stream first: its latency overlaps the row setup and the first activation stage
  int const tiles_per_expert = w_rows / 16;
  constexpr bool kTwo = GATED || PAIRED;
  int const rt = blockIdx.y * kGemmWarps + warp;  // 16-row tile of this warp (gate tile when GATED)
  const uint4* gc = w_codes + (static_cast<int64_t>(expert) * tiles_per_expert + rt) * num_chunks * 32 + lane;
  const uint2* gs = w_scales + (static_cast<int64_t>(expert) * tiles_per_expert + rt) * num_chunks * 8 + lane / 4;
  int64_t const up_off = static_cast<int64_t>(n_out / (GATED ? 16 : 32)) * num_chunks;  // second tile
  uint4 cbuf[kDepth], ubuf[kDepth];
  uint2 sbuf[kDepth], vbuf[kDepth];
#pragma unroll
  for (int i = 0; i < kDepth; i++) {
    if (i < num_chunks) {
      cbuf[i] = ld_stream(gc + i * 32);
      sbuf[i] = ld_stream(gs + i * 8);
      if constexpr (kTwo) {
        ubuf[i] = ld_stream(gc + (up_off + i) * 32);
        vbuf[i] = ld_stream(gs + (up_off + i) * 8);
      }
    }
  }

  float const w_s2 = w_scale2[expert];
  if (tid < BM) {
    int const sid = sorted_ids[block * BM + tid];
    int const arow = sid < num_valid ? (A_PER_TOKEN ? sid / top_k : sid) : -1;
    rows[tid] = sid < num_valid ? sid : -1;
    row_scale[tid] = arow >= 0 ? __fmul_rn(a_scale[arow], w_s2) : 0.0f;
  }

  // Activations: whole K resident in smem for small BM (no syncs in the main loop), else kStageK-wide stages in
  // double-buffered smem with the next stage prefetched into registers. Units are 16-element blocks.
  constexpr bool kResident = NT <= 2;
  constexpr int kBlocksPerStage = kStageK / 16;
  constexpr int kUnits = BM * kBlocksPerStage;
  constexpr int kUnitsPerThread = (kUnits + kThreads - 1) / kThreads;
  int const stride = kResident ? K + 8 : kActStride;
  int const num_stages = kResident ? 1 : (num_chunks + kDepth - 1) / kDepth;
  auto store_unit = [&](uint2 codes, uint32_t sf, int buf, int r, int kb) {
    uint32_t v[8];
    dequant_block16(codes, scale_f16x2(sf), v);
    uint4* dst = reinterpret_cast<uint4*>(act + (buf * BM + r) * stride + kb * 16);
    dst[0] = make_uint4(v[0], v[1], v[2], v[3]);
    dst[1] = make_uint4(v[4], v[5], v[6], v[7]);
  };

  int arow[kUnitsPerThread];
  uint2 acodes[kUnitsPerThread];
  uint32_t asf[kUnitsPerThread];
  auto load_stage = [&](int stage) {
#pragma unroll
    for (int j = 0; j < kUnitsPerThread; j++) {
      int const kb = stage * kBlocksPerStage + (tid + j * kThreads) % kBlocksPerStage;
      acodes[j] = make_uint2(0, 0);
      asf[j] = 0;
      if (arow[j] >= 0 && kb < blocks_per_row) {
        int64_t const r = arow[j];
        acodes[j] = *reinterpret_cast<const uint2*>(a_packed + r * (K / 2) + kb * 8);
        asf[j] = a_sf[r * blocks_per_row + kb];
      }
    }
  };
  auto store_stage = [&](int buf) {
#pragma unroll
    for (int j = 0; j < kUnitsPerThread; j++) {
      int const u = tid + j * kThreads;
      if (u < kUnits) store_unit(acodes[j], asf[j], buf, u / kBlocksPerStage, u % kBlocksPerStage);
    }
  };

  if constexpr (kResident) {
    __shared__ int arows[BM];
    if (tid < BM) {
      int const sid = sorted_ids[block * BM + tid];
      arows[tid] = sid < num_valid ? (A_PER_TOKEN ? sid / top_k : sid) : -1;
    }
    __syncthreads();
    constexpr int kBatch = 8;
    for (int base = tid; base < BM * blocks_per_row; base += kBatch * kThreads) {
      uint2 codes[kBatch];
      uint32_t sf[kBatch];
#pragma unroll
      for (int j = 0; j < kBatch; j++) {
        int const i = base + j * kThreads;
        codes[j] = make_uint2(0, 0);
        sf[j] = 0;
        if (i < BM * blocks_per_row) {
          int64_t const r = arows[i / blocks_per_row];
          int const kb = i % blocks_per_row;
          if (r >= 0) {
            codes[j] = *reinterpret_cast<const uint2*>(a_packed + r * (K / 2) + kb * 8);
            sf[j] = a_sf[r * blocks_per_row + kb];
          }
        }
      }
#pragma unroll
      for (int j = 0; j < kBatch; j++) {
        int const i = base + j * kThreads;
        if (i < BM * blocks_per_row) store_unit(codes[j], sf[j], 0, i / blocks_per_row, i % blocks_per_row);
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < kUnitsPerThread; j++) {
      int const u = tid + j * kThreads;
      arow[j] = -1;
      if (u < kUnits) {
        int const sid = sorted_ids[block * BM + u / kBlocksPerStage];
        if (sid < num_valid) arow[j] = A_PER_TOKEN ? sid / top_k : sid;
      }
    }
    load_stage(0);
    store_stage(0);
  }
  __syncthreads();

  float acc[NT][4] = {};
  float acc_up[NT][4] = {};
  for (int stage = 0; stage < num_stages; stage++) {
    if (!kResident && stage + 1 < num_stages) load_stage(stage + 1);
    const __half* cur = act + (stage & 1) * BM * stride;
    int const k_off = kResident ? 0 : stage * kStageK;
    int const c_end = kResident ? num_chunks : min(num_chunks, (stage + 1) * kDepth);
    for (int c0 = k_off / kChunk; c0 < c_end; c0 += kDepth) {
#pragma unroll
      for (int i = 0; i < kDepth; i++) {
        int const c = c0 + i;
        if (c < c_end) {
          // consume the slot, then refill it: the load can target the same registers (no copies)
          mma_chunk<NT, kTwo>(acc, acc_up, cbuf[i], sbuf[i], ubuf[i], vbuf[i], cur, stride, (c - c0) * kChunk +
                               (c0 * kChunk - k_off), lane);
          if (c + kDepth < num_chunks) {
            cbuf[i] = ld_stream(gc + (c + kDepth) * 32);
            sbuf[i] = ld_stream(gs + (c + kDepth) * 8);
            if constexpr (kTwo) {
              ubuf[i] = ld_stream(gc + (up_off + c + kDepth) * 32);
              vbuf[i] = ld_stream(gs + (up_off + c + kDepth) * 8);
            }
          }
        }
      }
    }
    if (!kResident) {
      if (stage + 1 < num_stages) store_stage((stage + 1) & 1);
      __syncthreads();
    }
  }
  if (kResident) __syncthreads();  // act smem is reused for the output tile

  // epilogue: fragment (feature g / g + 8, tokens 2t, 2t + 1) -> smem [BM][kOut * kTileN] bf16 -> coalesced rows
  constexpr int kOut = PAIRED && !GATED ? 2 : 1;
  __nv_bfloat16* tile = reinterpret_cast<__nv_bfloat16*>(smem);
  int const g = lane / 4, t = lane % 4;
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
#pragma unroll
    for (int e = 0; e < 4; e++) {
      int const token = nt * 8 + 2 * t + (e & 1);
      int const feature = warp * 16 + g + (e >> 1) * 8;
      float const s = row_scale[token];
      float v = __fmul_rn(__fmul_rn(acc[nt][e], kAccScale), s);
      if constexpr (GATED) {
        float const up = __fmul_rn(__fmul_rn(acc_up[nt][e], kAccScale), s);
        v = __fmul_rn(__fdiv_rn(v, __fadd_rn(1.0f, expf(-v))), up);
      } else if constexpr (PAIRED) {
        tile[token * kOut * kTileN + kTileN + feature] =
            __float2bfloat16_rn(__fmul_rn(__fmul_rn(acc_up[nt][e], kAccScale), s));
      }
      tile[token * kOut * kTileN + feature] = __float2bfloat16_rn(v);
    }
  }
  __syncthreads();
  constexpr int kVecsPerTile = kTileN / 8;
  for (int i = tid; i < BM * kOut * kVecsPerTile; i += kThreads) {
    int const r = i / (kOut * kVecsPerTile), h = i / kVecsPerTile % kOut, v = i % kVecsPerTile;
    int const row = rows[r];
    if (row >= 0) {
      reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * n_out + h * (n_out / 2) + blockIdx.y * kTileN)[v] =
          reinterpret_cast<const uint4*>(tile + (r * kOut + h) * kTileN)[v];
    }
  }
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }

__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

__device__ __forceinline__ void wgmma_m64n64(float (&d)[32], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}

// ---- Large-T path: FP16 activations (dequant_act), 2 warpgroups x 64 features, BN tokens per CTA ----
// Activations stream through a 4-slot cp.async ring of 64-wide K chunks in 128B-swizzled K-major smem (row r's 16-byte
// chunk c at c ^ (r % 8)); weights stream per lane as in the other kernels.
constexpr int kV2Slots = 4;

__device__ __forceinline__ uint64_t wgmma_desc_sw128(const void* p) {
  uint32_t const addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  return static_cast<uint64_t>((addr >> 4) & 0x3FFF) | (static_cast<uint64_t>(1) << 16) |
         (static_cast<uint64_t>(1024 >> 4) << 32) | (static_cast<uint64_t>(1) << 62);
}

__device__ __forceinline__ void cp_async16(void* smem_ptr, const void* gmem_ptr, bool valid) {
  uint32_t const dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(gmem_ptr), "r"(valid ? 16 : 0)
               : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

template <int N>
__device__ __forceinline__ void fence_operand_n(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(d[i])::"memory");
}

__device__ __forceinline__ void wgmma_wait1(uint32_t (&a)[4]) {
  asm volatile("wgmma.wait_group.sync.aligned 1;\n" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])::"memory");
}
__device__ __forceinline__ void wgmma_wait0(uint32_t (&a)[4], uint32_t (&b)[4]) {
  asm volatile("wgmma.wait_group.sync.aligned 0;\n"
               : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]), "+r"(b[0]), "+r"(b[1]), "+r"(b[2]), "+r"(b[3])::"memory");
}

__device__ __forceinline__ void wgmma_m64n128(float (&d)[64], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}

template <int BN>
__device__ __forceinline__ void wgmma_bn(float (&d)[BN / 2], const uint32_t (&a)[4], uint64_t desc) {
  if constexpr (BN == 64) wgmma_m64n64(d, a, desc);
  else wgmma_m64n128(d, a, desc);
}

// One CTA = BN tokens x (GATED ? 64 gate + 64 up features -> 64 outputs : 128 outputs); warpgroup 1 owns the up
// rows (GATED) or output features 64-127.
template <int BN, bool GATED, bool A_PER_TOKEN>
__global__ void __launch_bounds__(256)
    moe_gemm_f16a_kernel(const __half* __restrict__ act, const float* __restrict__ a_scale,
                         const uint4* __restrict__ w_codes, const uint2* __restrict__ w_scales,
                         const float* __restrict__ w_scale2, __nv_bfloat16* __restrict__ out,
                         const int32_t* __restrict__ sorted_ids, const int32_t* __restrict__ expert_ids,
                         const int32_t* __restrict__ num_post_padded, int num_valid, int top_k, int K, int n_out,
                         int w_rows) {
  constexpr int kOut = GATED ? 64 : 128;
  constexpr int kSlotBytes = BN * 128;
  constexpr int kRowsPerPass = 256 / 8;
  constexpr int kPasses = BN / kRowsPerPass;
  int const block = blockIdx.x;
  if (block * BN >= *num_post_padded) return;
  int const expert = expert_ids[block];
  if (expert < 0) return;

  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024 - static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) % 1024) % 1024);
  __shared__ int rows[BN];
  __shared__ float row_scale[BN];
  int const tid = threadIdx.x, wg = tid / 128, warp = (tid % 128) / 32, lane = tid % 32;
  int const num_chunks = K / kChunk;

  int const tiles_per_expert = w_rows / 16;
  int64_t const rt = GATED ? blockIdx.y * 4 + warp + wg * (n_out / 16) : blockIdx.y * 8 + wg * 4 + warp;
  const uint4* gc = w_codes + (static_cast<int64_t>(expert) * tiles_per_expert + rt) * num_chunks * 32 + lane;
  const uint2* gs = w_scales + (static_cast<int64_t>(expert) * tiles_per_expert + rt) * num_chunks * 8 + lane / 4;
  uint4 cbuf[kDepth];
  uint2 sbuf[kDepth];
#pragma unroll
  for (int i = 0; i < kDepth; i++) {
    if (i < num_chunks) {
      cbuf[i] = ld_stream(gc + i * 32);
      sbuf[i] = ld_stream(gs + i * 8);
    }
  }

  float const w_s2 = w_scale2[expert];
  if (tid < BN) {
    int const sid = sorted_ids[block * BN + tid];
    int const arow = sid < num_valid ? (A_PER_TOKEN ? sid / top_k : sid) : -1;
    rows[tid] = sid < num_valid ? sid : -1;
    row_scale[tid] = arow >= 0 ? __fmul_rn(a_scale[arow], w_s2) : 0.0f;
  }
  // this thread copies 16-byte chunk `cc` of rows tid / 8 + 32 * p
  int const cc = tid % 8;
  const __half* src[kPasses];
#pragma unroll
  for (int p = 0; p < kPasses; p++) {
    int const r = tid / 8 + kRowsPerPass * p;
    int const sid = sorted_ids[block * BN + r];
    int64_t const arow = sid < num_valid ? (A_PER_TOKEN ? sid / top_k : sid) : -1;
    src[p] = arow >= 0 ? act + arow * K + cc * 8 : nullptr;
  }
  auto load_chunk = [&](int c) {
    unsigned char* slot = smem + (c % kV2Slots) * kSlotBytes;
#pragma unroll
    for (int p = 0; p < kPasses; p++) {
      int const r = tid / 8 + kRowsPerPass * p;
      bool const valid = src[p] != nullptr && c < num_chunks;
      cp_async16(slot + r * 128 + ((cc ^ (r % 8)) * 16), valid ? src[p] + c * kChunk : act, valid);
    }
  };
  load_chunk(0);
  cp_async_commit();
  load_chunk(1);
  cp_async_commit();

  float acc[BN / 2];
#pragma unroll
  for (int i = 0; i < BN / 2; i++) acc[i] = 0.0f;
  uint32_t A[2][4];
  for (int c0 = 0; c0 < num_chunks; c0 += kDepth) {
#pragma unroll
    for (int i = 0; i < kDepth; i++) {
      int const c = c0 + i;
      if (c < num_chunks) {
        cp_async_wait<1>();
        fence_async_smem();
        __syncthreads();  // chunk c visible; every group reading chunk c - 2's slot has retired
        load_chunk(c + 2);
        cp_async_commit();
        uint4 const codes = cbuf[i];
        uint2 const scales = sbuf[i];
        if (c + kDepth < num_chunks) {
          cbuf[i] = ld_stream(gc + (c + kDepth) * 32);
          sbuf[i] = ld_stream(gs + (c + kDepth) * 8);
        }
        uint32_t const words[4] = {codes.x, codes.y, codes.z, codes.w};
        const unsigned char* slot = smem + (c % kV2Slots) * kSlotBytes;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          dequant_a(words[j], scales, j, A[j % 2]);
          wgmma_fence();
          wgmma_bn<BN>(acc, A[j % 2], wgmma_desc_sw128(slot + j * 32));
          wgmma_commit();
          wgmma_wait1(A[(j + 1) % 2]);
        }
      }
    }
  }
  wgmma_wait0(A[0], A[1]);
  fence_operand_n<BN / 2>(acc);
  cp_async_wait<0>();
  __syncthreads();

  // epilogue: accumulator fragment (feature g / g + 8 of this warp, tokens 8 nt + 2t, + 1)
  int const g = lane / 4, t = lane % 4;
  float* up_tile = reinterpret_cast<float*>(smem);                                    // [BN][64] fp32 (GATED)
  __nv_bfloat16* tile = reinterpret_cast<__nv_bfloat16*>(smem + BN * 64 * sizeof(float));  // [BN][kOut]
  if constexpr (GATED) {
    if (wg == 1) {
#pragma unroll
      for (int nt = 0; nt < BN / 8; nt++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          int const token = nt * 8 + 2 * t + (e & 1);
          up_tile[token * 64 + warp * 16 + g + (e >> 1) * 8] = __fmul_rn(__fmul_rn(acc[nt * 4 + e], kAccScale), row_scale[token]);
        }
    }
    __syncthreads();
    if (wg == 0) {
#pragma unroll
      for (int nt = 0; nt < BN / 8; nt++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          int const token = nt * 8 + 2 * t + (e & 1);
          int const feature = warp * 16 + g + (e >> 1) * 8;
          float const v = __fmul_rn(__fmul_rn(acc[nt * 4 + e], kAccScale), row_scale[token]);
          float const up = up_tile[token * 64 + feature];
          tile[token * kOut + feature] = __float2bfloat16_rn(__fmul_rn(__fdiv_rn(v, __fadd_rn(1.0f, expf(-v))), up));
        }
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < BN / 8; nt++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        int const token = nt * 8 + 2 * t + (e & 1);
        int const feature = wg * 64 + warp * 16 + g + (e >> 1) * 8;
        tile[token * kOut + feature] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(acc[nt * 4 + e], kAccScale), row_scale[token]));
      }
  }
  __syncthreads();
  constexpr int kVecsPerRow = kOut / 8;
  for (int i = tid; i < BN * kVecsPerRow; i += 256) {
    int const rr = i / kVecsPerRow, v = i % kVecsPerRow;
    int const row = rows[rr];
    if (row >= 0) {
      reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * n_out + blockIdx.y * kOut)[v] =
          reinterpret_cast<const uint4*>(tile + rr * kOut)[v];
    }
  }
}

// NVFP4 activations -> FP16 e2m1 * sf * 2^-7 (exact), the operand format of moe_gemm_f16a_kernel.
__global__ void dequant_act_kernel(const uint8_t* __restrict__ packed, const uint8_t* __restrict__ sf,
                                   __half* __restrict__ out, int64_t num_blocks) {
  int64_t const i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= num_blocks) return;
  uint32_t v[8];
  dequant_block16(reinterpret_cast<const uint2*>(packed)[i], scale_f16x2(sf[i]), v);
  reinterpret_cast<uint4*>(out)[2 * i] = make_uint4(v[0], v[1], v[2], v[3]);
  reinterpret_cast<uint4*>(out)[2 * i + 1] = make_uint4(v[4], v[5], v[6], v[7]);
}

// Canonical packed [E, N, K/2] + scales [E, N, K/16] -> the kernel layout (see the file comment).
__global__ void repack_weight_kernel(const uint8_t* __restrict__ packed, const uint8_t* __restrict__ sf,
                                     uint32_t* __restrict__ codes, uint8_t* __restrict__ scales, int64_t E, int N,
                                     int K) {
  int64_t const idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int const num_chunks = K / kChunk, tiles = N / 16;
  if (idx >= E * tiles * num_chunks * 32) return;
  int const lane = idx % 32;
  int const kc = (idx / 32) % num_chunks;
  int const rt = (idx / 32 / num_chunks) % tiles;
  int64_t const e = idx / 32 / num_chunks / tiles;
  int const g = lane / 4, t = lane % 4;
  int64_t const r0 = e * N + rt * 16 + g, r1 = r0 + 8;
  auto nib = [&](int64_t r, int k) -> uint32_t { return (packed[r * (K / 2) + k / 2] >> ((k & 1) * 4)) & 0xF; };
  // sign bit and 3-bit magnitude of a code, at the bits dequant_a shifts onto 15 / 9-11 or 31 / 25-27
  auto place = [](uint32_t v, int sign_bit, int mag_bit) { return ((v >> 3) << sign_bit) | ((v & 7u) << mag_bit); };
#pragma unroll
  for (int j = 0; j < 4; j++) {
    int const kb = kc * kChunk + 16 * j;
    int const k = kb + 2 * t;
    uint32_t const word = place(nib(r0, k), 15, 9) | place(nib(r0, k + 1), 31, 25) |          // a[0]: as is
                          place(nib(r1, k), 12, 6) | place(nib(r1, k + 1), 28, 22) |          // a[1]: << 3
                          place(nib(r0, k + 8), 14, 3) | place(nib(r0, k + 9), 30, 19) |      // a[2]: << 1, << 6
                          place(nib(r1, k + 8), 13, 0) | place(nib(r1, k + 9), 29, 16);       // a[3]: << 2, << 9
    codes[idx * 4 + j] = word;
    if (t == 0) {
      int64_t const sidx = ((idx / 32) * 8 + g) * 8 + 2 * j;
      scales[sidx] = sf[r0 * (K / 16) + kb / 16];
      scales[sidx + 1] = sf[r1 * (K / 16) + kb / 16];
    }
  }
}

}  // namespace hopper_nvfp4

std::tuple<torch::Tensor, torch::Tensor> repack_weight_nvfp4(const torch::Tensor& packed, const torch::Tensor& sf) {
  TORCH_CHECK(packed.is_cuda() && packed.dim() == 3 && packed.is_contiguous() && sf.is_contiguous());
  int64_t const E = packed.size(0), N = packed.size(1), K = packed.size(2) * 2;
  TORCH_CHECK(N % 16 == 0 && K % hopper_nvfp4::kChunk == 0 && sf.size(2) * 16 == K);
  auto codes = torch::empty({E, N / 16, K / hopper_nvfp4::kChunk, 32, 16}, packed.options());
  auto scales = torch::empty({E, N / 16, K / hopper_nvfp4::kChunk, 8, 8}, packed.options());
  int64_t const threads_total = E * (N / 16) * (K / hopper_nvfp4::kChunk) * 32;
  if (threads_total == 0) return {codes, scales};
  hopper_nvfp4::repack_weight_kernel<<<(threads_total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      packed.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), reinterpret_cast<uint32_t*>(codes.data_ptr()),
      scales.data_ptr<uint8_t>(), E, static_cast<int>(N), static_cast<int>(K));
  return {codes, scales};
}

template <int NT, bool GATED, bool A_PER_TOKEN, bool PAIRED>
static void launch_moe_gemm(const torch::Tensor& a_packed, const torch::Tensor& a_sf, const torch::Tensor& a_scale,
                            const torch::Tensor& w_codes, const torch::Tensor& w_scales,
                            const torch::Tensor& w_scale2, torch::Tensor& out, const torch::Tensor& sorted_ids,
                            const torch::Tensor& expert_ids, const torch::Tensor& num_post_padded, int64_t top_k) {
  int const K = a_packed.size(1) * 2;
  int const n_out = out.size(1);
  int const w_rows = w_codes.size(1) * 16;
  size_t const act_bytes = NT <= 2 ? 8 * NT * (K + 8) * sizeof(__half) : 2 * 8 * NT * hopper_nvfp4::kActStride * sizeof(__half);
  size_t const smem = std::max<size_t>(act_bytes, 8 * NT * 2 * hopper_nvfp4::kTileN * sizeof(__nv_bfloat16));
  TORCH_CHECK(!PAIRED || GATED || n_out % (2 * hopper_nvfp4::kTileN) == 0);
  auto kernel = hopper_nvfp4::moe_gemm_kernel<NT, GATED, A_PER_TOKEN, PAIRED>;
  TORCH_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess);
  dim3 grid(expert_ids.size(0), n_out / hopper_nvfp4::kTileN / (PAIRED && !GATED ? 2 : 1));
  kernel<<<grid, hopper_nvfp4::kGemmWarps * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      a_packed.data_ptr<uint8_t>(), a_sf.data_ptr<uint8_t>(), a_scale.data_ptr<float>(),
      reinterpret_cast<const uint4*>(w_codes.data_ptr()), reinterpret_cast<const uint2*>(w_scales.data_ptr()),
      w_scale2.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), sorted_ids.data_ptr<int32_t>(),
      expert_ids.data_ptr<int32_t>(), num_post_padded.data_ptr<int32_t>(), static_cast<int>(out.size(0)),
      static_cast<int>(top_k), K, n_out, w_rows);
}

// One grouped expert GEMM (see nvfp4_moe_gemm in moe_triton.py for the operand conventions); weights from
// repack_weight, block_m = 8 * NT rows per expert block (moe_align_block_size block size).
void moe_gemm_nvfp4(const torch::Tensor& a_packed, const torch::Tensor& a_sf, const torch::Tensor& a_scale,
                    const torch::Tensor& w_codes, const torch::Tensor& w_scales, const torch::Tensor& w_scale2,
                    torch::Tensor& out, const torch::Tensor& sorted_ids, const torch::Tensor& expert_ids,
                    const torch::Tensor& num_post_padded, int64_t top_k, bool a_per_token, bool gated,
                    int64_t block_m) {
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.is_contiguous() && out.size(1) % hopper_nvfp4::kTileN == 0);
  TORCH_CHECK(a_packed.size(1) * 2 == w_codes.size(2) * hopper_nvfp4::kChunk);
  TORCH_CHECK(w_codes.size(1) * 16 == (gated ? 2 : 1) * out.size(1));
#define PRIME_MOE_GEMM_CASE(NT)                                                                                 \
  if (block_m == 8 * NT) {                                                                                     \
    if (gated && a_per_token)                                                                                  \
      return launch_moe_gemm<NT, true, true, false>(a_packed, a_sf, a_scale, w_codes, w_scales, w_scale2, out, \
                                                    sorted_ids, expert_ids, num_post_padded, top_k);           \
    if (!gated && !a_per_token)                                                                                \
      return launch_moe_gemm<NT, false, false, NT == 1>(a_packed, a_sf, a_scale, w_codes, w_scales, w_scale2,  \
                                                        out, sorted_ids, expert_ids, num_post_padded, top_k);  \
  }
  PRIME_MOE_GEMM_CASE(1)
  PRIME_MOE_GEMM_CASE(2)
  PRIME_MOE_GEMM_CASE(4)
#undef PRIME_MOE_GEMM_CASE
  TORCH_CHECK(false, "unsupported moe_gemm config: block_m ", block_m, " gated ", gated, " a_per_token ", a_per_token);
}

torch::Tensor dequant_act_nvfp4(const torch::Tensor& packed, const torch::Tensor& sf) {
  TORCH_CHECK(packed.is_cuda() && packed.dim() == 2 && packed.is_contiguous() && sf.is_contiguous());
  int64_t const M = packed.size(0), K = packed.size(1) * 2;
  TORCH_CHECK(sf.numel() == M * K / 16);
  auto out = torch::empty({M, K}, packed.options().dtype(torch::kHalf));
  int64_t const n = M * K / 16;
  if (n == 0) return out;
  hopper_nvfp4::dequant_act_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      packed.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), reinterpret_cast<__half*>(out.data_ptr()), n);
  return out;
}

template <int BN, bool GATED, bool A_PER_TOKEN>
static void launch_moe_gemm_f16a(const torch::Tensor& act, const torch::Tensor& a_scale, const torch::Tensor& w_codes,
                                 const torch::Tensor& w_scales, const torch::Tensor& w_scale2, torch::Tensor& out,
                                 const torch::Tensor& sorted_ids, const torch::Tensor& expert_ids,
                                 const torch::Tensor& num_post_padded, int64_t top_k) {
  int const K = act.size(1);
  int const n_out = out.size(1);
  constexpr int kOut = GATED ? 64 : 128;
  TORCH_CHECK(n_out % kOut == 0, "moe_gemm_f16a: n_out % ", kOut);
  size_t const smem = 1024 + std::max<size_t>(hopper_nvfp4::kV2Slots * BN * 128,
                                              BN * 64 * sizeof(float) + BN * kOut * sizeof(__nv_bfloat16));
  auto kernel = hopper_nvfp4::moe_gemm_f16a_kernel<BN, GATED, A_PER_TOKEN>;
  TORCH_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess);
  dim3 grid(expert_ids.size(0), n_out / kOut);
  kernel<<<grid, 256, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(act.data_ptr()), a_scale.data_ptr<float>(),
      reinterpret_cast<const uint4*>(w_codes.data_ptr()), reinterpret_cast<const uint2*>(w_scales.data_ptr()),
      w_scale2.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), sorted_ids.data_ptr<int32_t>(),
      expert_ids.data_ptr<int32_t>(), num_post_padded.data_ptr<int32_t>(), static_cast<int>(out.size(0)),
      static_cast<int>(top_k), K, n_out, static_cast<int>(w_codes.size(1) * 16));
}

// Large-T expert GEMM on FP16 activations from dequant_act (block_m 64 or 128).
void moe_gemm_f16a_nvfp4(const torch::Tensor& act, const torch::Tensor& a_scale, const torch::Tensor& w_codes,
                         const torch::Tensor& w_scales, const torch::Tensor& w_scale2, torch::Tensor& out,
                         const torch::Tensor& sorted_ids, const torch::Tensor& expert_ids,
                         const torch::Tensor& num_post_padded, int64_t top_k, bool a_per_token, bool gated,
                         int64_t block_m) {
  TORCH_CHECK(act.scalar_type() == torch::kHalf && act.is_contiguous() && out.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(act.size(1) == w_codes.size(2) * hopper_nvfp4::kChunk);
  TORCH_CHECK(w_codes.size(1) * 16 == (gated ? 2 : 1) * out.size(1));
#define PRIME_MOE_GEMM_F16A_CASE(BN)                                                                         \
  if (block_m == BN) {                                                                                     \
    if (gated && a_per_token)                                                                              \
      return launch_moe_gemm_f16a<BN, true, true>(act, a_scale, w_codes, w_scales, w_scale2, out, sorted_ids, \
                                                  expert_ids, num_post_padded, top_k);                     \
    if (!gated && !a_per_token)                                                                            \
      return launch_moe_gemm_f16a<BN, false, false>(act, a_scale, w_codes, w_scales, w_scale2, out,          \
                                                    sorted_ids, expert_ids, num_post_padded, top_k);         \
  }
  PRIME_MOE_GEMM_F16A_CASE(64)
  PRIME_MOE_GEMM_F16A_CASE(128)
#undef PRIME_MOE_GEMM_F16A_CASE
  TORCH_CHECK(false, "unsupported moe_gemm_f16a config: block_m ", block_m, " gated ", gated, " a_per_token ",
              a_per_token);
}
