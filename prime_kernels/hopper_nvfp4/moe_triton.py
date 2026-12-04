"""NVFP4 x NVFP4 grouped expert GEMMs for Hopper in Triton.

Both operands are dequantized on chip to BF16, which is exact (E2M1 x E4M3 has at most 6 significant bits), and
multiplied on BF16 tensor cores with FP32 accumulation. The epilogue matches prime-rl's trainer NVFP4 epilogue: the
per-row (token) and per-expert FP32 decode scales multiply first, the FP32 result is scaled by their product, SwiGLU
(``x / (1 + exp(-x)) * up`` in IEEE FP32) runs on the scaled FP32 gate/up, then one BF16 rounding.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _dequant(packed, sf, ROWS: tl.constexpr, BLOCK_K: tl.constexpr):
    """``packed`` [ROWS, BLOCK_K // 2] uint8 (low nibble = even element), ``sf`` [ROWS, BLOCK_K // 16] E4M3 bits ->
    [ROWS, BLOCK_K] BF16 values ``e2m1 * sf``."""
    codes = tl.join(packed & 0xF, packed >> 4).to(tl.int32)  # [ROWS, BLOCK_K // 2, 2]
    # E2M1 bits placed in FP16's exponent/mantissa: the FP16 value is e2m1 * 2^-14 (mag 1 is the subnormal 0.5)
    half = (((codes & 7) << 9) | ((codes & 8) << 12)).to(tl.int16).to(tl.float16, bitcast=True)
    vals = tl.reshape(half.to(tl.float32), (ROWS, BLOCK_K // 16, 16))
    scale = sf.to(tl.float8e4nv, bitcast=True).to(tl.float32) * 16384.0
    return tl.reshape(vals * scale[:, :, None], (ROWS, BLOCK_K)).to(tl.bfloat16)


@triton.jit
def _nvfp4_moe_gemm_kernel(
    a_ptr,
    a_sf_ptr,
    a_scale_ptr,
    b_ptr,
    b_sf_ptr,
    b_scale_ptr,
    c_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    num_valid_tokens,
    N,
    K: tl.constexpr,
    stride_am,
    stride_asm,
    stride_be,
    stride_bn,
    stride_bse,
    stride_bsn,
    stride_cm,
    TOP_K: tl.constexpr,
    A_PER_TOKEN: tl.constexpr,
    GATED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m * BLOCK_M >= tl.load(num_tokens_post_padded_ptr):
        return
    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if expert < 0:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = tl.load(sorted_token_ids_ptr + offs_m).to(tl.int64)
    row_mask = rows < num_valid_tokens
    a_rows = rows // TOP_K if A_PER_TOKEN else rows

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    offs_kb = tl.arange(0, BLOCK_K // 2)
    offs_ks = tl.arange(0, BLOCK_K // 16)

    a_ptrs = a_ptr + a_rows[:, None] * stride_am + offs_kb[None, :]
    a_sf_ptrs = a_sf_ptr + a_rows[:, None] * stride_asm + offs_ks[None, :]
    b_base = b_ptr + expert * stride_be
    b_sf_base = b_sf_ptr + expert * stride_bse
    g_ptrs = b_base + offs_n[:, None] * stride_bn + offs_kb[None, :]
    g_sf_ptrs = b_sf_base + offs_n[:, None] * stride_bsn + offs_ks[None, :]
    if GATED:
        u_ptrs = g_ptrs + N * stride_bn
        u_sf_ptrs = g_sf_ptrs + N * stride_bsn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if GATED:
        acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K // BLOCK_K):
        a = _dequant(
            tl.load(a_ptrs, mask=row_mask[:, None], other=0),
            tl.load(a_sf_ptrs, mask=row_mask[:, None], other=0),
            BLOCK_M,
            BLOCK_K,
        )
        g = _dequant(
            tl.load(g_ptrs, mask=n_mask[:, None], other=0),
            tl.load(g_sf_ptrs, mask=n_mask[:, None], other=0),
            BLOCK_N,
            BLOCK_K,
        )
        acc = tl.dot(a, tl.trans(g), acc=acc)
        if GATED:
            u = _dequant(
                tl.load(u_ptrs, mask=n_mask[:, None], other=0),
                tl.load(u_sf_ptrs, mask=n_mask[:, None], other=0),
                BLOCK_N,
                BLOCK_K,
            )
            acc_up = tl.dot(a, tl.trans(u), acc=acc_up)
            u_ptrs += BLOCK_K // 2
            u_sf_ptrs += BLOCK_K // 16
        a_ptrs += BLOCK_K // 2
        a_sf_ptrs += BLOCK_K // 16
        g_ptrs += BLOCK_K // 2
        g_sf_ptrs += BLOCK_K // 16

    scale = tl.load(a_scale_ptr + a_rows, mask=row_mask, other=0.0) * tl.load(b_scale_ptr + expert)
    out = acc * scale[:, None]
    if GATED:
        up = acc_up * scale[:, None]
        out = tl.math.div_rn(out, 1.0 + libdevice.exp(-out)) * up
    c_ptrs = c_ptr + rows[:, None] * stride_cm + offs_n[None, :]
    tl.store(c_ptrs, out.to(tl.bfloat16), mask=row_mask[:, None] & n_mask[None, :])


def nvfp4_moe_gemm(
    a: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    a_per_token: bool,
    gated: bool,
    block_m: int,
    block_n: int = 64,
    block_k: int = 128,
    num_warps: int = 4,
    num_stages: int = 3,
) -> torch.Tensor:
    """One grouped expert GEMM on NVFP4 operands.

    ``a`` = (packed [rows, K // 2] uint8, block scales [rows, K // 16] uint8, decode scales [rows] fp32), where rows
    are tokens (``a_per_token``, GEMM1: row = sorted id // top_k) or (token, slot) pairs (GEMM2: row = sorted id).
    ``b`` = (packed [E, N_b, K // 2], block scales [E, N_b, K // 16], decode scales [E]); with ``gated`` the first
    half of N_b is gate and the second up. ``out`` [num_tokens * top_k, N] BF16, N = N_b // 2 if gated else N_b.
    ``sorted_token_ids`` / ``expert_ids`` / ``num_tokens_post_padded`` as from vLLM's ``moe_align_block_size`` with
    ``block_m``.
    """
    a_packed, a_sf, a_scale = a
    b_packed, b_sf, b_scale = b
    K = a_packed.shape[1] * 2
    n_b = b_packed.shape[1]
    N = n_b // 2 if gated else n_b
    assert K % block_k == 0 and b_packed.shape[2] * 2 == K
    grid = (expert_ids.shape[0], triton.cdiv(N, block_n))
    _nvfp4_moe_gemm_kernel[grid](
        a_packed,
        a_sf,
        a_scale,
        b_packed,
        b_sf,
        b_scale,
        out,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        out.shape[0],
        N,
        K,
        a_packed.stride(0),
        a_sf.stride(0),
        b_packed.stride(0),
        b_packed.stride(1),
        b_sf.stride(0),
        b_sf.stride(1),
        out.stride(0),
        TOP_K=top_k,
        A_PER_TOKEN=a_per_token,
        GATED=gated,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
