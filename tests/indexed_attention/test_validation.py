import pytest
import torch

from prime_kernels.indexed_attention import indexed_attention, unsupported_shape_reason

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def make_inputs(batch, query_tokens, kv_tokens, num_query_heads, num_kv_heads, head_dim, selected):
    query = torch.zeros(batch, query_tokens, num_query_heads, head_dim, dtype=torch.bfloat16, device="cuda")
    key = torch.zeros(batch, kv_tokens, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda")
    value = torch.zeros_like(key)
    indices = torch.zeros(batch, query_tokens, selected, dtype=torch.int32, device="cuda")
    return query, key, value, indices


def test_empty_batch_is_rejected():
    inputs = make_inputs(0, 4, 8, 4, 1, 64, 4)
    assert unsupported_shape_reason(*inputs) is not None
    with pytest.raises(ValueError):
        indexed_attention(*inputs)


def test_zero_query_heads_is_rejected():
    inputs = make_inputs(1, 4, 8, 0, 1, 64, 4)
    assert unsupported_shape_reason(*inputs) is not None
    with pytest.raises(ValueError):
        indexed_attention(*inputs)
