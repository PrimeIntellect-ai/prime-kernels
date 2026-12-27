import prime_kernels
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and prime_kernels.is_available("hopper_nvfp4")), reason="needs hopper_nvfp4"
)


@pytest.mark.parametrize("shape", [(3, 2048), (64, 512), (8192, 2048), (4096, 64)], ids=str)
def test_quantize_act_f16_is_quantize_act_then_dequant_act(shape):
    kernels = prime_kernels.load("hopper_nvfp4")
    generator = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(shape, device="cuda", generator=generator) * torch.exp(
        3 * torch.randn(shape, device="cuda", generator=generator)
    )
    x = x.bfloat16()
    x[1] = 0
    packed, block_scales, token_scales = kernels.quantize_act(x)
    values, f16_token_scales = kernels.quantize_act_f16(x)
    assert torch.equal(values.view(torch.int16), kernels.dequant_act(packed, block_scales).view(torch.int16))
    assert torch.equal(f16_token_scales.view(torch.int32), token_scales.view(torch.int32))
