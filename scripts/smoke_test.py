#!/usr/bin/env python3
"""GPU smoke tests run against a just-built kernel wheel in CI.

Each check does real device work (not just an import) so a wheel built for the wrong
arch, or one that links against the wrong torch ABI, fails here instead of silently
shipping. Not a correctness suite — that lives in each kernel's own repo (or
prime-rl's tests/unit/train/models/test_fused_moe.py for flash_moe); this only
guards the thing cross-compilation can't verify on its own: does the compiled
extension actually load and run on this GPU.

Usage: python smoke_test.py <prime-kernels|deep-ep|deep-select|torchao|flash-attn>
"""

import sys

import torch

assert torch.cuda.is_available(), "smoke tests require a GPU"

CAP = torch.cuda.get_device_capability()
CAP_STR = f"sm_{CAP[0]}{CAP[1]}"
print(f"Device: {torch.cuda.get_device_name()} ({CAP_STR}), torch {torch.__version__}")


def smoke_prime_kernels():
    import prime_kernels

    status = prime_kernels.status()
    print("prime_kernels.status():", status)
    if CAP < (10, 0):
        print(f"flash_moe is Blackwell-only (sm_100a); skipping on {CAP_STR}")
        return
    assert status.get("flash_moe") == "available", status
    flash_moe = prime_kernels.load("flash_moe")
    print("flash_moe loaded:", flash_moe)

    if CAP not in ((10, 0), (10, 3)):
        print(f"nvfp4_moe is built for sm_100a/sm_103a; skipping on {CAP_STR}")
        return
    assert status.get("nvfp4_moe") == "available", status
    nvfp4_moe = prime_kernels.load("nvfp4_moe")
    # Two experts, 32 tokens each: one grouped NVFP4 forward and its BF16 backward
    x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(2, 128, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    offsets = torch.tensor([32, 64], device="cuda", dtype=torch.int32)
    out = nvfp4_moe.grouped_gemm(x, weight, offs=offsets, four_over_six=True)
    out.float().sum().backward()
    torch.cuda.synchronize()
    reference = torch.cat([x[:32] @ weight[0], x[32:] @ weight[1]]).float()
    error = (out.float() - reference).norm() / reference.norm()
    assert out.shape == (64, 256) and torch.isfinite(out).all() and error < 0.25, error
    print(f"nvfp4_moe grouped GEMM ran (relative error {error:.3f} vs BF16)")


def smoke_deep_select():
    import deep_select

    print("deep_select", deep_select.__file__)
    if CAP not in ((9, 0), (10, 0), (10, 3)):
        print(f"deep_select is built for sm_90a/sm_100a/sm_103a; skipping on {CAP_STR}")
        return
    x = torch.randn(64, 32768, device="cuda")
    _, idx = deep_select.topk(x, 2048, indices_type=torch.int64, return_value=False)
    ref = torch.topk(x, 2048, dim=-1).indices
    assert torch.equal(idx.sort(dim=-1).values, ref.sort(dim=-1).values), "deep_select picks differ from torch.topk"


def smoke_deep_ep():
    import deep_ep

    print("deep_ep", deep_ep.__file__)
    # Real dispatch/combine needs a multi-GPU NVSHMEM group; out of scope for a
    # single-process smoke test. Import + extension load is what cross-compilation
    # can get wrong (wrong arch, wrong torch ABI), so that's what this checks.


def smoke_torchao():
    import torchao  # noqa: F401
    from torchao.prototype.mx_formats.mx_tensor import MXTensor

    print("torchao", torchao.__version__)
    if CAP < (10, 0):
        print(f"MXFP8 is Blackwell-only (sm_100a); skipping on {CAP_STR}")
        return
    x = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
    mx = MXTensor.to_mx(x, elem_dtype=torch.float8_e4m3fn, block_size=32)
    print("MXTensor.to_mx OK:", mx.qdata.shape, mx.qdata.dtype)


def smoke_flash_attn():
    import torch.nn.functional as F
    from flash_attn import __version__, flash_attn_varlen_func

    print("flash_attn", __version__)
    seq_lens = [37, 128, 300]
    num_heads, head_dim = 4, 128
    cu_seqlens = torch.tensor([0, *torch.tensor(seq_lens).cumsum(0).tolist()], device="cuda", dtype=torch.int32)
    q, k, v = (
        torch.randn(sum(seq_lens), num_heads, head_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(3)
    )
    out = flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max(seq_lens), max(seq_lens), causal=True)
    out.float().sum().backward()
    for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
        q_seq, k_seq, v_seq = (t[start:end].detach().float().transpose(0, 1) for t in (q, k, v))
        ref = F.scaled_dot_product_attention(q_seq, k_seq, v_seq, is_causal=True).transpose(0, 1)
        err = (out[start:end].float() - ref).abs().max().item()
        assert err < 2e-2, f"flash_attn output differs from SDPA by {err} on tokens [{start}, {end})"
    assert all(torch.isfinite(t.grad).all() for t in (q, k, v)), "flash_attn backward produced non-finite gradients"


CHECKS = {
    "prime-kernels": smoke_prime_kernels,
    "deep-ep": smoke_deep_ep,
    "deep-select": smoke_deep_select,
    "torchao": smoke_torchao,
    "flash-attn": smoke_flash_attn,
}


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in CHECKS:
        print(f"Usage: {sys.argv[0]} <{'|'.join(CHECKS)}>", file=sys.stderr)
        sys.exit(1)
    CHECKS[sys.argv[1]]()
    print("OK")


if __name__ == "__main__":
    main()
