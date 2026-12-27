from __future__ import annotations

import torch

from . import _C  # noqa: F401  # registers the hopper_nvfp4 ops
from .moe_triton import nvfp4_moe_gemm

__all__ = [
    "moe_finalize",
    "moe_gemm",
    "mxfp8_linear",
    "mxfp8_fake_quant",
    "nvfp4_moe_gemm",
    "quantize_act",
    "quantize_mxfp8",
    "quantize_weight",
    "repack_mxfp8_weight",
    "repack_weight",
    "route",
]

# FlashInfer's per-token recipe: per-token decode scale = row amax / (448 * 6)
PER_TOKEN_GLOBAL_SCALE_INV = 1.0 / (448.0 * 6.0)


def quantize_weight(w: torch.Tensor, global_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """vLLM's ``scaled_fp4_quant`` per expert: ``w`` [E, N, K] BF16 and the FP32 encode scales [E] (448 * 6 / amax)
    -> packed E2M1 [E, N, K // 2] and E4M3 block scales [E, N, K // 16], both uint8."""
    return torch.ops.hopper_nvfp4.quantize_weight(w, global_scale)


def quantize_act(
    x: torch.Tensor, global_scale_inv: float = PER_TOKEN_GLOBAL_SCALE_INV
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FlashInfer's per-token NVFP4 quantizer with 4/6 scaling and IEEE division: ``x`` [M, K] BF16 -> packed E2M1
    [M, K // 2], E4M3 block scales [M, K // 16] (uint8) and FP32 per-token decode scales [M]."""
    return torch.ops.hopper_nvfp4.quantize_act(x, global_scale_inv)


def quantize_act_f16(
    x: torch.Tensor, global_scale_inv: float = PER_TOKEN_GLOBAL_SCALE_INV
) -> tuple[torch.Tensor, torch.Tensor]:
    """``quantize_act`` with the quantized values dequantized exactly into FP16 (``e2m1 * sf * 2^-7``, as
    ``dequant_act`` gives them): ``x`` [M, K] BF16 -> FP16 [M, K] and FP32 per-token decode scales [M]."""
    return torch.ops.hopper_nvfp4.quantize_act_f16(x, global_scale_inv)


def dequant_act(packed: torch.Tensor, block_scales: torch.Tensor) -> torch.Tensor:
    """Packed E2M1 [M, K // 2] and E4M3 block scales [M, K // 16] (uint8) -> FP16 [M, K] of ``e2m1 * sf * 2^-7``
    (exact)."""
    return torch.ops.hopper_nvfp4.dequant_act(packed, block_scales)


def quantize_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FlashInfer's MXFP8 quantizer (cute-dsl, as vLLM's online MXFP8 linears run it): ``x`` [..., K] BF16 -> E4M3
    values (uint8 bits, same shape) and E8M0 scales [..., K // 32] (uint8)."""
    return torch.ops.hopper_nvfp4.quantize_mxfp8(x)


def mxfp8_fake_quant(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """MXFP8 quantize-dequantize of BF16 ``x`` back to BF16, exactly the values an MXFP8 GEMM multiplies."""
    out = torch.empty_like(x) if out is None else out
    torch.ops.hopper_nvfp4.dequantize_mxfp8(x, out)
    return out


def route(logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """trtllm-gen ``RenormalizeNaive`` routing: top-k of the BF16 or FP32 logits in their own type (ties -> lower
    expert), softmax over them.
    Returns expert ids [T, top_k] int32 (descending logit order) and BF16 weights [T, top_k]."""
    return torch.ops.hopper_nvfp4.route(logits, top_k)


def moe_finalize(y: torch.Tensor, topk_weights: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """trtllm-gen finalize: ``out[t] = bf16(sum_k w[t, k] * y[t * top_k + k])`` in FP32, with its slot order."""
    torch.ops.hopper_nvfp4.moe_finalize(y, topk_weights, out)
    return out


def repack_weight(packed: torch.Tensor, block_scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonical NVFP4 expert weights (``quantize_weight`` output) -> the ``moe_gemm`` layout (codes
    [E, N // 16, K // 64, 32, 16] and scales [E, N // 16, K // 64, 8, 8], uint8)."""
    return torch.ops.hopper_nvfp4.repack_weight(packed, block_scales)


def moe_gemm(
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
) -> torch.Tensor:
    """CUDA version of ``nvfp4_moe_gemm`` with ``b`` = (repacked codes, repacked scales, per-expert decode scales).
    block_m 8 / 16 / 32 stream the NVFP4 activations through ``mma.sync``; 64 / 128 dequantize them to FP16 once and
    run WGMMA. GEMM1 (``gated``) needs ``a_per_token``, GEMM2 not."""
    routing = (out, sorted_token_ids, expert_ids, num_tokens_post_padded, top_k, a_per_token, gated, block_m)
    if block_m >= 64:
        act = torch.ops.hopper_nvfp4.dequant_act(a[0], a[1])
        torch.ops.hopper_nvfp4.moe_gemm_f16a(act, a[2], *b, *routing)
    else:
        torch.ops.hopper_nvfp4.moe_gemm(*a, *b, *routing)
    return out


def repack_mxfp8_weight(q: torch.Tensor, scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``quantize_mxfp8`` output of a [N, K] weight -> the ``mxfp8_linear`` layout (codes [N // 16, K // 64, 32, 32] and
    scales [N // 16, K // 64, 8, 4], uint8; one 1 KB + 32 B chunk per 16 rows x 64 columns)."""
    return torch.ops.hopper_nvfp4.repack_mxfp8_weight(q, scales)


def mxfp8_linear(x: torch.Tensor, w: tuple[torch.Tensor, torch.Tensor], out: torch.Tensor, block_m: int) -> torch.Tensor:
    """``out = mxfp8(x) @ W^T`` for ``w`` from ``repack_mxfp8_weight``: ``x`` is quantized by ``quantize_mxfp8``, the GEMM
    (launched with programmatic dependent launch) multiplies the exact E4M3 values with FP32 accumulation, block_m
    (8 / 16 / 24 / 32) rows per CTA. Meant for decode-sized ``x``."""
    torch.ops.hopper_nvfp4.mxfp8_linear(x, *w, out, block_m)
    return out


@torch.library.register_fake("hopper_nvfp4::repack_weight")
def _repack_weight_fake(packed, sf):
    E, N, K2 = packed.shape
    K = K2 * 2
    return packed.new_empty(E, N // 16, K // 64, 32, 16), packed.new_empty(E, N // 16, K // 64, 8, 8)


@torch.library.register_fake("hopper_nvfp4::moe_gemm")
def _moe_gemm_fake(*args):
    return None


@torch.library.register_fake("hopper_nvfp4::moe_gemm_f16a")
def _moe_gemm_f16a_fake(*args):
    return None


@torch.library.register_fake("hopper_nvfp4::repack_mxfp8_weight")
def _repack_mxfp8_weight_fake(q, s):
    N, K = q.shape
    return q.new_empty(N // 16, K // 64, 32, 32), q.new_empty(N // 16, K // 64, 8, 4)


@torch.library.register_fake("hopper_nvfp4::mxfp8_linear")
def _mxfp8_linear_fake(*args):
    return None


@torch.library.register_fake("hopper_nvfp4::dequant_act")
def _dequant_act_fake(packed, sf):
    return packed.new_empty(packed.shape[0], packed.shape[1] * 2, dtype=torch.float16)


@torch.library.register_fake("hopper_nvfp4::route")
def _route_fake(logits, top_k):
    T = logits.shape[0]
    return logits.new_empty(T, top_k, dtype=torch.int32), logits.new_empty(T, top_k)


@torch.library.register_fake("hopper_nvfp4::moe_finalize")
def _moe_finalize_fake(y, topk_weights, out):
    return None


@torch.library.register_fake("hopper_nvfp4::quantize_mxfp8")
def _quantize_mxfp8_fake(x):
    return x.new_empty(x.shape, dtype=torch.uint8), x.new_empty(*x.shape[:-1], x.shape[-1] // 32, dtype=torch.uint8)


@torch.library.register_fake("hopper_nvfp4::quantize_weight")
def _quantize_weight_fake(w, global_scale):
    E, N, K = w.shape
    return w.new_empty(E, N, K // 2, dtype=torch.uint8), w.new_empty(E, N, K // 16, dtype=torch.uint8)


@torch.library.register_fake("hopper_nvfp4::quantize_act_f16")
def _quantize_act_f16_fake(x, global_scale_inv):
    return x.new_empty(x.shape, dtype=torch.float16), x.new_empty(x.shape[0], dtype=torch.float32)


@torch.library.register_fake("hopper_nvfp4::quantize_act")
def _quantize_act_fake(x, global_scale_inv):
    M, K = x.shape
    return (
        x.new_empty(M, K // 2, dtype=torch.uint8),
        x.new_empty(M, K // 16, dtype=torch.uint8),
        x.new_empty(M, dtype=torch.float32),
    )
