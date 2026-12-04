"""The sm90 quantizers against outputs captured on a B200 (FlashInfer 0.7.3 nvfp4_quantize per-token 4/6 with
FLASHINFER_NVFP4_4OVER6=1 and FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH=1, vLLM 0.34 _quantize_moe_weight_to_nvfp4,
vLLM mxfp8_e4m3_quantize). Inputs come from seeded CPU generators; the B200 outputs are pinned by sha256."""

import hashlib

import pytest
import torch

import prime_kernels

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and prime_kernels.is_available("hopper_nvfp4")), reason="needs hopper_nvfp4"
)

B200_SHA256 = {
    "act_2048": {"packed": "bf6a1ac929dfd663", "block_scales": "3ac257e379b293a5", "token_scales": "c87e740d1e227b95"},
    "act_512": {"packed": "33826ee5130b6d88", "block_scales": "353c2c52ce285cfb", "token_scales": "4a16118cd978afcc"},
    "act_nan_inf": {
        "packed": "ec66c368dfb71568",
        "block_scales": "24adc9432c1335d1",
        "token_scales": "dea7d63c69cf3742",
    },
    "weight_w2_synthetic": {
        "packed": "732fed7d9d1eed51",
        "block_scales": "013d8a828b8eb927",
        "decode_scale": "2ac3bb3c70651f23",
    },
    "mxfp8_act": {"values": "d85cfb4ea6f75540", "scales_e8m0": "ce3662acb22079e1"},
}


def activation_rows(m: int, k: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    rows = [torch.randn(k, generator=g) * s for s in torch.logspace(-6, 4, 120)]
    rows += [torch.randn(k, generator=g) ** 3 for _ in range(40)]
    for _ in range(30):
        r = torch.randn(k, generator=g)
        r[torch.rand(k, generator=g) < 0.3] = 0.0
        r[::7] = -0.0
        rows.append(r)
    rows += [torch.zeros(k), torch.full((k,), -0.0)]
    for _ in range(30):
        r = torch.randn(k, generator=g) * 1e-2
        r[torch.randint(0, k, (1,), generator=g)] = 1e3
        rows.append(r)
    base = torch.tensor([6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 0.5])
    rows += [base.repeat(k // 16) * 2.0**j for j in range(-8, 9)]
    for _ in range(m - len(rows)):
        rows.append(torch.randn(k, generator=g))
    return torch.stack(rows[:m]).bfloat16()


def nan_inf_rows() -> torch.Tensor:
    x = torch.randn(4, 512, generator=torch.Generator().manual_seed(2))
    x[0, 3], x[1, 17], x[2, 40], x[3, :] = float("nan"), float("inf"), float("-inf"), float("nan")
    return x.bfloat16()


def synthetic_weight() -> torch.Tensor:
    w = torch.randn(1, 2048, 512, generator=torch.Generator().manual_seed(3)) * 0.02
    w[0, :, ::5] = 0.0
    w[0, ::3, ::11] = -0.0
    w[0, 7, 100], w[0, 300, 3] = 5.0, -7.5
    return w.bfloat16()


def sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


@pytest.mark.parametrize(
    "name,x",
    [
        ("act_2048", lambda: activation_rows(300, 2048, 0)),
        ("act_512", lambda: activation_rows(300, 512, 1)),
        ("act_nan_inf", nan_inf_rows),
    ],
)
def test_quantize_act_matches_b200(name, x):
    hn = prime_kernels.load("hopper_nvfp4")
    packed, block_scales, token_scales = hn.quantize_act(x().cuda())
    got = {"packed": sha256(packed), "block_scales": sha256(block_scales), "token_scales": sha256(token_scales)}
    assert got == B200_SHA256[name]


def test_quantize_weight_matches_b200():
    hn = prime_kernels.load("hopper_nvfp4")
    w = synthetic_weight().cuda()
    # vLLM's per-expert global scale
    amax = w.flatten(1).abs().amax(dim=-1).float().clamp_min(1e-8)
    global_scale = (6.0 * 448.0) / amax
    packed, block_scales = hn.quantize_weight(w, global_scale)
    decode_scale = (1.0 / global_scale).float()
    got = {"packed": sha256(packed), "block_scales": sha256(block_scales), "decode_scale": sha256(decode_scale)}
    assert got == B200_SHA256["weight_w2_synthetic"]


def test_quantize_mxfp8_matches_b200():
    hn = prime_kernels.load("hopper_nvfp4")
    values, scales = hn.quantize_mxfp8(activation_rows(300, 2048, 4).cuda())
    assert {"values": sha256(values), "scales_e8m0": sha256(scales)} == B200_SHA256["mxfp8_act"]
