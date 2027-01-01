import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
    pytest.skip("hopper_mxfp4 is built for sm90", allow_module_level=True)

from prime_kernels.hopper_mxfp4 import quantize_fp8_e8m0, quantize_mxfp4

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


def e8m0_ceil(amax: torch.Tensor, max_mantissa: int, max_exp: int) -> torch.Tensor:
    """Smallest power of two s with amax / s <= the format's max, from the FP32 bits of amax (floor e = 1)."""
    bits = amax.float().view(torch.int32).long() & 0x7FFFFFFF
    return (torch.clamp((bits + 0x7FFFFF - max_mantissa) >> 23, min=1 + max_exp) - max_exp).to(torch.uint8)


def reference_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    blocks = x.double().reshape(*x.shape[:-1], -1, 32)
    e = e8m0_ceil(blocks.abs().amax(-1), 0x400000, 2)
    v = blocks * torch.pow(2.0, 127.0 - e.double()).unsqueeze(-1)
    d = (v.abs().unsqueeze(-1) - E2M1).abs()
    tie = d == d.min(-1, keepdim=True).values
    codes = torch.arange(8)
    mag = torch.where(tie & (codes % 2 == 0), codes, 99).min(-1).values
    mag = torch.where(mag < 99, mag, torch.where(tie, codes, 99).min(-1).values)
    code = mag | (((v < 0) & (mag > 0)).long() << 3)  # zeros are +0
    code = code.reshape(*x.shape[:-1], -1, 2)
    return (code[..., 0] | (code[..., 1] << 4)).to(torch.uint8), e


def reference_fp8_e8m0(x: torch.Tensor, block: int) -> tuple[torch.Tensor, torch.Tensor]:
    blocks = x.float().reshape(*x.shape[:-1], -1, block)
    e = e8m0_ceil(blocks.abs().amax(-1), 0x600000, 8)
    q = (blocks.double() * torch.pow(2.0, 127.0 - e.double()).unsqueeze(-1)).float().to(torch.float8_e4m3fn)
    q = q.view(torch.uint8)
    return torch.where(q == 0x80, 0, q).reshape(x.shape), e


def inputs() -> list[torch.Tensor]:
    torch.manual_seed(0)
    v = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    v = v[torch.isfinite(v.float())]
    every = torch.zeros(v.numel() // 4 * 4, 128, dtype=torch.bfloat16)
    every[:, 0] = v[: every.shape[0]]
    special = torch.zeros(8, 128, dtype=torch.bfloat16)
    special[0] = -0.0
    special[1, 0], special[1, 1] = -1e-3, 6.0
    special[2] = -1e-30
    special[3, 0] = 6.03125
    special[4] = 3.0e38
    special[5] = -(2.0**-133)
    special[6] = torch.linspace(-7, 7, 128)
    return [every, (torch.randn(4096, 2048) * 0.02).bfloat16(), (torch.randn(257, 512) * 30).bfloat16(), special]


@pytest.mark.parametrize("i", range(4))
def test_mxfp4_matches_reference(i):
    x = inputs()[i]
    codes, scales = quantize_mxfp4(x.cuda())
    expected_codes, expected_scales = reference_mxfp4(x)
    assert torch.equal(scales.cpu(), expected_scales)
    assert torch.equal(codes.cpu(), expected_codes)
    assert not ((codes & 0xF) == 0x8).any() and not ((codes >> 4) == 0x8).any()


@pytest.mark.parametrize("block", [32, 128])
@pytest.mark.parametrize("i", range(4))
def test_fp8_e8m0_matches_reference(i, block):
    x = inputs()[i]
    q, scales = quantize_fp8_e8m0(x.cuda(), block)
    expected_q, expected_scales = reference_fp8_e8m0(x, block)
    assert torch.equal(scales.cpu(), expected_scales)
    assert torch.equal(q.view(torch.uint8).cpu(), expected_q)
