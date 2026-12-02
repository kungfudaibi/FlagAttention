# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import math

import pytest
import torch

from flag_attn.testing import backend as test_backend
from flag_attn import sage_attention
from flag_attn.sage_attention import per_block_int8


pytestmark = pytest.mark.skipif(not test_backend.supports_operator("sage_attention"), reason=test_backend.skip_reason("sage_attention"))

def _expand_scale(scale, block_size, length):
    return scale.repeat_interleave(block_size, dim=-1)[..., :length, None]


def _headwise_matmul(left, right):
    return torch.stack(
        [
            torch.stack([left[batch, head] @ right[batch, head] for head in range(left.shape[1])])
            for batch in range(left.shape[0])
        ]
    )


def _reference(q, k, v, q_scale, k_scale, tensor_layout, attn_mask=None):
    if tensor_layout == "NHD":
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

    q = q.float() * _expand_scale(q_scale, 128, q.shape[-2])
    k = k.float() * _expand_scale(k_scale, 64, k.shape[-2])

    num_groups = q.shape[1] // k.shape[1]
    k = torch.repeat_interleave(k, num_groups, dim=1)
    v = torch.repeat_interleave(v, num_groups, dim=1)

    logits_log2 = _headwise_matmul(q, k.transpose(-1, -2))
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            logits_log2 = logits_log2.masked_fill(~attn_mask, float("-inf"))
        else:
            logits_log2 = logits_log2 + attn_mask

    probabilities = torch.softmax(logits_log2 * math.log(2.0), dim=-1)
    output = _headwise_matmul(probabilities, v.float())
    lse = torch.logsumexp(logits_log2 * math.log(2.0), dim=-1) / math.log(2.0)

    if tensor_layout == "NHD":
        output = output.transpose(1, 2)
    return output, lse


@pytest.mark.sage_attention
@pytest.mark.parametrize("tensor_layout", ["HND", "NHD"])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_forward_matches_dequantized_reference(tensor_layout, num_kv_heads):
    torch.manual_seed(2026)
    batch_size, num_query_heads, seq_len, head_dim = 1, 2, 128, 64
    q = torch.randn(batch_size, num_query_heads, seq_len, head_dim, device=test_backend.device, dtype=torch.float16)
    k = torch.randn(batch_size, num_kv_heads, seq_len, head_dim, device=test_backend.device, dtype=torch.float16)
    v = torch.randn(batch_size, num_kv_heads, seq_len, head_dim, device=test_backend.device, dtype=torch.float16)

    if tensor_layout == "NHD":
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()

    q_int8, q_scale, k_int8, k_scale = per_block_int8(q, k, tensor_layout=tensor_layout)
    actual, actual_lse = sage_attention(
        q_int8,
        k_int8,
        v,
        q_scale,
        k_scale,
        tensor_layout=tensor_layout,
        return_lse=True,
    )
    expected, expected_lse = _reference(
        q_int8,
        k_int8,
        v,
        q_scale,
        k_scale,
        tensor_layout,
    )

    torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(actual_lse, expected_lse, atol=2e-2, rtol=2e-2)


@pytest.mark.sage_attention
def test_forward_rejects_non_positive_maxnreg():
    q = torch.zeros((1, 1, 128, 64), device=test_backend.device, dtype=torch.int8)
    k = torch.zeros_like(q)
    v = torch.zeros(q.shape, device=test_backend.device, dtype=torch.float16)
    q_scale = torch.ones((1, 1, 1), device=test_backend.device)
    k_scale = torch.ones((1, 1, 2), device=test_backend.device)

    with pytest.raises(ValueError, match="maxnreg must be positive"):
        sage_attention(q, k, v, q_scale, k_scale, maxnreg=0)


@pytest.mark.sage_attention
@pytest.mark.parametrize("mask_kind", ["bool", "additive"])
@pytest.mark.parametrize("kv_len", [70, 257])
def test_forward_supports_masks_and_partial_blocks(mask_kind, kv_len):
    torch.manual_seed(7)
    q = torch.randn((1, 1, 129, 128), device=test_backend.device, dtype=torch.float16)
    k = torch.randn((1, 1, kv_len, 128), device=test_backend.device, dtype=torch.float16)
    v = torch.randn_like(k)

    if mask_kind == "bool":
        attn_mask = torch.ones((1, 1, 129, kv_len), device=test_backend.device, dtype=torch.bool)
        attn_mask[..., ::3] = False
    else:
        attn_mask = torch.zeros((1, 1, 129, kv_len), device=test_backend.device, dtype=torch.float32)
        attn_mask[..., ::3] = -2.0

    q_int8, q_scale, k_int8, k_scale = per_block_int8(q, k)
    actual, actual_lse = sage_attention(
        q_int8,
        k_int8,
        v,
        q_scale,
        k_scale,
        attn_mask=attn_mask,
        return_lse=True,
        maxnreg=168,
    )
    expected, expected_lse = _reference(
        q_int8,
        k_int8,
        v,
        q_scale,
        k_scale,
        "HND",
        attn_mask,
    )

    torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(actual_lse, expected_lse, atol=2e-2, rtol=2e-2)


@pytest.mark.sage_attention
@pytest.mark.skipif(
    not (test_backend.runtime.device.vendor_name == "iluvatar" and test_backend.is_available()
         and test_backend.get_device_name() == "Iluvatar BI-V150 OAM"),
    reason="BI-V150 additive-mask online normalization regression",
)
@pytest.mark.parametrize("prefix_bias,last_bias", [(float("-inf"), 0.0), (-2e6, -1.95e6)])
def test_additive_mask_only_last_partial_tile_contributes(prefix_bias, last_bias):
    # The only contributing key is the first lane in the trailing partial K64 tile.
    q = torch.ones((1, 1, 1, 128), dtype=torch.float16, device=test_backend.device)
    k = torch.ones((1, 1, 65, 128), dtype=q.dtype, device=q.device)
    v = torch.zeros_like(k)
    v[..., -1, :] = 3.0
    mask = torch.full((1, 1, 1, 65), prefix_bias, dtype=torch.float32, device=q.device)
    mask[..., -1] = last_bias
    q8, qs, k8, ks = per_block_int8(q, k)
    out, lse = sage_attention(q8, k8, v, qs, ks, attn_mask=mask, return_lse=True)
    # All other probabilities vanish. Build the one remaining logit in log2 units.
    q_last = q8.float() * qs[..., :1, None]
    k_last = k8[..., -1:, :].float() * ks[..., -1:, None]
    expected_lse = (q_last * k_last).sum(dim=-1) + last_bias
    torch.testing.assert_close(out, v[..., -1:, :], rtol=0, atol=0.002)
    atol = 0.25 if last_bias < -1e6 else 2e-5
    torch.testing.assert_close(lse, expected_lse, rtol=0, atol=atol)


@pytest.mark.sage_attention
@pytest.mark.skipif(
    not (test_backend.runtime.device.vendor_name == "iluvatar" and test_backend.is_available()
         and test_backend.get_device_name() == "Iluvatar BI-V150 OAM"),
    reason="BI-V150 additive-mask online normalization regression",
)
@pytest.mark.parametrize("kv_len", [1, 2, 31, 63])
def test_short_additive_mask_ignores_padding_for_rows_with_keys(kv_len):
    q = torch.ones((1, 1, 2, 128), dtype=torch.float16, device=test_backend.device)
    k = torch.ones((1, 1, kv_len, 128), dtype=q.dtype, device=q.device)
    v = torch.zeros_like(k)
    v[..., -1, :] = 3.0
    mask = torch.full((1, 1, 2, kv_len), -2e6, dtype=torch.float32, device=q.device)
    mask[..., 0, -1] = -1.95e6
    mask[..., 1, :] = float("-inf")
    q8, qs, k8, ks = per_block_int8(q, k)
    out, lse = sage_attention(q8, k8, v, qs, ks, attn_mask=mask, return_lse=True)
    q0 = q8[..., 0, :].float() * qs[..., :1]
    last = k8[..., -1, :].float() * ks[..., -1:]
    expected_lse = (q0 * last).sum(dim=-1) - 1.95e6
    torch.testing.assert_close(out[..., 0, :], v[..., -1, :], rtol=0, atol=0.002)
    torch.testing.assert_close(lse[..., 0], expected_lse, rtol=0, atol=0.25)
    # Preserve the device's legacy result for a fully masked row in a partial K64 tile.
    assert torch.count_nonzero(out[..., 1, :]).item() == 0
    expected_empty_lse = torch.full_like(lse[..., 1], -1e6 + math.log2(64 - kv_len))
    torch.testing.assert_close(lse[..., 1], expected_empty_lse, rtol=0, atol=0)


@pytest.mark.sage_attention
@pytest.mark.skipif(
    not (test_backend.runtime.device.vendor_name == "iluvatar" and test_backend.is_available()
         and test_backend.get_device_name() == "Iluvatar BI-V150 OAM"),
    reason="BI-V150 additive-mask online normalization regression",
)
@pytest.mark.parametrize("kv_len", [16, 32])
def test_short_additive_preserves_nonfinite_scale_with_full_compute_tile(kv_len):
    q = torch.ones((1, 1, 7, 128), dtype=torch.int8, device=test_backend.device)
    k = torch.ones((1, 1, kv_len, 128), dtype=q.dtype, device=q.device)
    v = torch.ones_like(k, dtype=torch.float16)
    q_scale = torch.full((1, 1, 1), -float("inf"), device=q.device, dtype=torch.float32)
    k_scale = torch.ones_like(q_scale)
    mask = torch.zeros((1, 1, 7, kv_len), device=q.device, dtype=torch.float32)
    out, lse = sage_attention(q, k, v, q_scale, k_scale, attn_mask=mask, return_lse=True)
    # The historical K64 path evaluates a padded zero dot times the nonfinite scale.
    assert torch.isnan(out).all()
    assert torch.isnan(lse).all()


@pytest.mark.sage_attention
@pytest.mark.skipif(
    not (test_backend.runtime.device.vendor_name == "iluvatar" and test_backend.is_available()
         and test_backend.get_device_name() == "Iluvatar BI-V150 OAM"),
    reason="Exercises the BI-V150 Q256 matrix-load path",
)
@pytest.mark.parametrize(("operand", "length"), [("k", 513), ("v", 513), ("q", 1024)])
def test_q256_accepts_contiguous_storage_offset(operand, length):
    torch.manual_seed(2026)
    shape = (4, 32, length, 128)
    q = torch.randint(-16, 17, shape, dtype=torch.int8, device=test_backend.device)
    k = torch.randint_like(q, -16, 17)
    v = torch.randn(shape, dtype=torch.float16, device=test_backend.device)
    qs = torch.full((4, 32, (length + 127) // 128), 0.03, device=q.device)
    ks = torch.full((4, 32, (length + 63) // 64), 0.02, device=q.device)
    expected, _ = sage_attention(q, k, v, qs, ks, output_dtype=torch.bfloat16)

    original = {"q": q, "k": k, "v": v}[operand]
    storage = torch.empty(original.numel() + 1, device=q.device, dtype=original.dtype)
    shifted = storage[1:].view_as(original)
    shifted.copy_(original)
    assert shifted.is_contiguous() and shifted.data_ptr() % 64
    assert torch.equal(original, shifted)
    actual, _ = sage_attention(
        shifted if operand == "q" else q, shifted if operand == "k" else k, shifted if operand == "v" else v,
        qs, ks, output_dtype=torch.bfloat16,
    )
    assert torch.equal(actual, expected)


@pytest.mark.sage_attention
@pytest.mark.skipif(
    not (test_backend.runtime.device.vendor_name == "iluvatar" and test_backend.is_available()
         and test_backend.get_device_name() == "Iluvatar BI-V150 OAM"),
    reason="BI-V150 SAGE mask broadcast regression",
)
@pytest.mark.parametrize("mask_prefix", [(1, 2), (2, 1), (1, 1)])
@pytest.mark.parametrize("mask_kind", ["bool", "additive"])
def test_forward_broadcasts_attention_mask(mask_prefix, mask_kind):
    torch.manual_seed(20261203)
    q = torch.randn(2, 2, 64, 64, device=test_backend.device, dtype=torch.float16)
    k = torch.randn(2, 1, 128, 64, device=test_backend.device, dtype=torch.float16)
    v = torch.randn_like(k)
    q8, qs, k8, ks = per_block_int8(q, k)
    mask = torch.randn(*mask_prefix, 64, 128, device=q.device)
    if mask_kind == "bool":
        mask = mask > 0
        mask[..., 0] = True

    actual, lse = sage_attention(q8, k8, v, qs, ks, attn_mask=mask, return_lse=True)
    expanded = mask.expand(2, 2, 64, 128)
    explicit, explicit_lse = sage_attention(q8, k8, v, qs, ks, attn_mask=expanded, return_lse=True)
    expected, expected_lse = _reference(q8, k8, v, qs, ks, "HND", expanded)
    torch.testing.assert_close(actual, explicit, rtol=0, atol=0)
    torch.testing.assert_close(lse, explicit_lse, rtol=0, atol=0)
    torch.testing.assert_close(actual.float(), expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(lse, expected_lse, rtol=2e-2, atol=2e-2)
