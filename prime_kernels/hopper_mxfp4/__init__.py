import torch

from . import _C  # noqa: F401

__all__ = ["quantize_fp8_e8m0", "quantize_mxfp4"]


def quantize_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 [..., K] -> packed E2M1 codes [..., K / 2] (element 2j in the low nibble) and E8M0 scales [..., K / 32]."""
    return torch.ops.hopper_mxfp4.quantize_mxfp4(x)


def quantize_fp8_e8m0(x: torch.Tensor, block: int) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 [..., K] -> E4M3 [..., K] and E8M0 scales [..., K / block], block 32 or 128."""
    return torch.ops.hopper_mxfp4.quantize_fp8_e8m0(x, block)
