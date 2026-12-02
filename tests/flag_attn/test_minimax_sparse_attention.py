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

"""Cross-backend correctness tests for the MiniMax M3 paged MSA kernels."""

from __future__ import annotations


import importlib
from dataclasses import dataclass
from typing import Sequence

import pytest
import torch
import triton.knobs

from flag_attn.testing import backend as test_backend
from flag_attn import minimax_m3_sparse_attn
from flag_attn.minimax_sparse_attention import (
    SPARSE_BLOCK_SIZE,
    minimax_m3_index_decode,
    minimax_m3_index_score,
    minimax_m3_index_topk,
)
from flag_attn.minimax_sparse_attention import minimax_m3_sparse_attn_decode

triton.knobs.autotuning.adjust_block_size = False
BLOCK = SPARSE_BLOCK_SIZE
HEAD_DIM = 128
FP8_DTYPE = getattr(torch, "float8_e4m3fn", None)
BF16_SCORE_ATOL = 2e-2
BF16_SCORE_RTOL = 2e-2
FP8_SCORE_ATOL = 2e-1
FP8_SCORE_RTOL = 1.5e-1
BF16_ATOL = 2e-2
BF16_RTOL = 2e-2
FP8_ATOL = 6e-2
FP8_RTOL = 8e-2


pytestmark = pytest.mark.skipif(
    not (test_backend.supports_operator("minimax_m3_sparse_attn") or test_backend.supports_operator("minimax_m3_sparse_attn_decode")), reason="requires an available accelerator"
)


@pytest.mark.minimax_m3_sparse_attn
def test_public_exports_use_active_backend() -> None:
    from flag_attn import runtime

    try:
        backend = importlib.import_module(f"flag_attn.runtime.backend._{runtime.device.vendor_name}")
    except ModuleNotFoundError as exc:
        if exc.name != f"flag_attn.runtime.backend._{runtime.device.vendor_name}":
            raise
        backend = None
    if backend is not None and "minimax_m3_sparse_attn_decode" in vars(backend).get("_OPERATOR_EXPORTS", {}):
        assert minimax_m3_sparse_attn_decode is backend.minimax_m3_sparse_attn_decode
    else:
        from flag_attn.minimax_sparse_attention.sparse_attn import minimax_m3_sparse_attn_decode as generic_decode

        assert minimax_m3_sparse_attn_decode is generic_decode


@dataclass
class MSAData:
    q: torch.Tensor
    idx_q: torch.Tensor
    kv_cache: torch.Tensor
    index_kv_cache: torch.Tensor
    block_table: torch.Tensor
    cu_q: torch.Tensor
    seq_lens: torch.Tensor
    prefix_lens: torch.Tensor
    query_lens: tuple[int, ...]
    max_seq_len: int
    sm_scale: float
    k_scale: torch.Tensor | None
    v_scale: torch.Tensor | None


def _encode_fp8(value: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    if FP8_DTYPE is None:
        pytest.skip("PyTorch does not provide float8_e4m3fn")
    try:
        return (value / scale).to(FP8_DTYPE)
    except NotImplementedError:
        pytest.skip("the active backend does not support FP8 conversion")


def _storage(
    shape: tuple[int, ...],
    device: torch.device,
    use_fp8: bool,
    scale: float = 1.0,
) -> torch.Tensor:
    value = torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.5
    return _encode_fp8(value, scale) if use_fp8 else value


def make_data(
    seq_lens: Sequence[int],
    num_kv_heads: int,
    group_size: int,
    *,
    decode: bool,
    decode_qlen: int = 1,
    prefix_lens: Sequence[int] | None = None,
    mode: str = "bf16",
    seed: int = 42,
) -> MSAData:
    if mode not in {"bf16", "fp8_index", "fp8_kv", "fp8_full"}:
        raise ValueError(f"unsupported mode: {mode}")
    if mode != "bf16" and not test_backend.supports_msa_fp8():
        pytest.skip("FP8 tests require accelerator FP8 support")
    if not seq_lens or any(length <= 0 for length in seq_lens):
        raise ValueError("seq_lens must contain positive lengths")
    if num_kv_heads <= 0 or group_size <= 0:
        raise ValueError("head counts must be positive")
    if decode and decode_qlen > min(seq_lens):
        raise ValueError("decode_qlen must not exceed the shortest sequence")

    torch.manual_seed(seed)
    device = torch.device(test_backend.device)
    batch = len(seq_lens)
    max_seq_len = max(seq_lens)
    if decode:
        query_lens = (decode_qlen,) * batch
        prefix_values = (0,) * batch
    else:
        prefix_values = tuple(prefix_lens) if prefix_lens is not None else (0,) * batch
        if len(prefix_values) != batch:
            raise ValueError("prefix_lens and seq_lens must have equal lengths")
        if any(
            prefix < 0 or prefix >= seq for prefix, seq in zip(prefix_values, seq_lens)
        ):
            raise ValueError("each prefix length must be in [0, seq_len)")
        query_lens = tuple(seq - prefix for seq, prefix in zip(seq_lens, prefix_values))

    if num_kv_heads * group_size <= 0:
        raise ValueError("invalid number of query heads")
    total_q = sum(query_lens)
    num_heads = num_kv_heads * group_size
    index_fp8 = mode in {"fp8_index", "fp8_full"}
    kv_fp8 = mode in {"fp8_kv", "fp8_full"}
    kv_scale_value = 0.5

    q = (
        torch.randn((total_q, num_heads, HEAD_DIM), device=device, dtype=torch.bfloat16)
        * 0.5
    )
    idx_q = _storage((total_q, num_kv_heads, HEAD_DIM), device, index_fp8)

    blocks_per_request = [(seq + BLOCK - 1) // BLOCK for seq in seq_lens]
    total_blocks = sum(blocks_per_request)
    max_blocks = max(blocks_per_request)
    logical_kv = torch.empty(
        (total_blocks, num_kv_heads, BLOCK, 2 * HEAD_DIM),
        device=device,
        dtype=torch.float8_e4m3fn if kv_fp8 else torch.bfloat16,
    )
    logical_k = _storage(
        (total_blocks * BLOCK, num_kv_heads, HEAD_DIM),
        device,
        kv_fp8,
        kv_scale_value,
    )
    logical_v = _storage(
        (total_blocks * BLOCK, num_kv_heads, HEAD_DIM),
        device,
        kv_fp8,
        kv_scale_value,
    )
    logical_k = logical_k.reshape(total_blocks, BLOCK, num_kv_heads, HEAD_DIM).permute(
        0, 2, 1, 3
    )
    logical_v = logical_v.reshape(total_blocks, BLOCK, num_kv_heads, HEAD_DIM).permute(
        0, 2, 1, 3
    )
    logical_kv[..., :HEAD_DIM] = logical_k
    logical_kv[..., HEAD_DIM:] = logical_v

    logical_index_k = _storage(
        (total_blocks * BLOCK, HEAD_DIM), device, index_fp8
    ).reshape(total_blocks, BLOCK, HEAD_DIM)
    physical_pages = torch.randperm(total_blocks, device=device)
    block_table = torch.zeros((batch, max_blocks), device=device, dtype=torch.int32)
    offset = 0
    for request, num_blocks in enumerate(blocks_per_request):
        block_table[request, :num_blocks] = physical_pages[offset : offset + num_blocks]
        offset += num_blocks

    kv_cache = torch.empty_like(logical_kv)
    index_kv_cache = torch.empty_like(logical_index_k)
    for cache, logical in ((kv_cache, logical_kv), (index_kv_cache, logical_index_k)):
        if cache.dtype != FP8_DTYPE:
            cache[physical_pages] = logical
            continue
        try:
            cache[physical_pages] = logical
        except NotImplementedError:
            # FP8 occupies one byte; use the same permutation on its bit pattern.
            try:
                cache.view(torch.uint8)[physical_pages] = logical.view(torch.uint8)
            except NotImplementedError:
                pytest.skip("the active backend cannot scatter FP8 cache pages")

    cu_q = torch.tensor(
        [0, *torch.tensor(query_lens).cumsum(0).tolist()],
        device=device,
        dtype=torch.int32,
    )
    seq_lens_tensor = torch.tensor(seq_lens, device=device, dtype=torch.int32)
    prefix_lens_tensor = torch.tensor(prefix_values, device=device, dtype=torch.int32)
    if kv_fp8:
        k_scale = torch.tensor([kv_scale_value], device=device, dtype=torch.float32)
        v_scale = torch.tensor([kv_scale_value], device=device, dtype=torch.float32)
    else:
        k_scale = v_scale = None
    return MSAData(
        q=q,
        idx_q=idx_q,
        kv_cache=kv_cache,
        index_kv_cache=index_kv_cache,
        block_table=block_table,
        cu_q=cu_q,
        seq_lens=seq_lens_tensor,
        prefix_lens=prefix_lens_tensor,
        query_lens=tuple(query_lens),
        max_seq_len=max_seq_len,
        sm_scale=HEAD_DIM**-0.5,
        k_scale=k_scale,
        v_scale=v_scale,
    )


def _ref_index_score(data: MSAData) -> torch.Tensor:
    batch = len(data.query_lens)
    num_idx_heads = data.idx_q.shape[1]
    max_blocks = (data.max_seq_len + BLOCK - 1) // BLOCK
    scores = torch.full(
        (num_idx_heads, data.q.shape[0], max_blocks),
        float("-inf"),
        device=data.q.device,
        dtype=torch.float32,
    )
    for request in range(batch):
        q_start = int(data.cu_q[request].item())
        q_end = int(data.cu_q[request + 1].item())
        seq_len = int(data.seq_lens[request].item())
        prefix_len = int(data.prefix_lens[request].item())
        query_len = q_end - q_start
        for block in range((seq_len + BLOCK - 1) // BLOCK):
            page = int(data.block_table[request, block].item())
            valid_tokens = min(BLOCK, seq_len - block * BLOCK)
            keys = data.index_kv_cache[page, :valid_tokens].float()
            queries = data.idx_q[q_start:q_end].float()
            qk = torch.einsum("qhd,kd->qhk", queries, keys)
            key_positions = torch.arange(
                block * BLOCK,
                block * BLOCK + valid_tokens,
                device=data.q.device,
            )
            query_positions = torch.arange(query_len, device=data.q.device) + prefix_len
            causal = key_positions[None, :] <= query_positions[:, None]
            qk = qk.masked_fill(~causal[:, None, :], float("-inf"))
            scores[:, q_start:q_end, block] = qk.amax(dim=-1).transpose(0, 1)
    return scores


def _ref_topk(
    scores: torch.Tensor,
    data: MSAData,
    topk: int,
    init_blocks: int,
    local_blocks: int,
) -> torch.Tensor:
    num_idx_heads, total_q, _ = scores.shape
    result = torch.full(
        (num_idx_heads, total_q, topk),
        -1,
        device=scores.device,
        dtype=torch.int32,
    )
    for request, query_len in enumerate(data.query_lens):
        q_start = int(data.cu_q[request].item())
        prefix_len = int(data.prefix_lens[request].item())
        for query_index in range(query_len):
            query_pos = prefix_len + query_index
            valid_blocks = (query_pos + BLOCK) // BLOCK
            num_selected = min(topk, valid_blocks)
            if num_selected == 0:
                continue
            current = scores[:, q_start + query_index, :valid_blocks].clone()
            local_start = max(0, valid_blocks - local_blocks)
            current[:, local_start:valid_blocks] = 1e29
            init_end = min(init_blocks, valid_blocks)
            if init_end:
                current[:, :init_end] = torch.where(
                    current[:, :init_end] < 1e29,
                    torch.full_like(current[:, :init_end], 1e30),
                    current[:, :init_end],
                )
            result[:, q_start + query_index, :num_selected] = current.topk(
                num_selected, dim=-1
            ).indices.to(torch.int32)
    return result


def _dequantized_kv(
    data: MSAData, page: int, kv_head: int, valid_tokens: int
) -> tuple[torch.Tensor, torch.Tensor]:
    head_dim = data.q.shape[-1]
    keys = data.kv_cache[page, kv_head, :valid_tokens, :head_dim].float()
    values = data.kv_cache[page, kv_head, :valid_tokens, head_dim:].float()
    if data.k_scale is not None:
        keys = keys * data.k_scale.item()
        values = values * data.v_scale.item()
    return keys, values


def _ref_sparse_attn(data: MSAData, topk_idx: torch.Tensor) -> torch.Tensor:
    output = torch.zeros_like(data.q)
    num_kv_heads = data.kv_cache.shape[1]
    group_size = data.q.shape[1] // num_kv_heads
    for request, query_len in enumerate(data.query_lens):
        q_start = int(data.cu_q[request].item())
        seq_len = int(data.seq_lens[request].item())
        prefix_len = int(data.prefix_lens[request].item())
        for query_index in range(query_len):
            query_id = q_start + query_index
            max_k = min(prefix_len + query_index + 1, seq_len)
            for kv_head in range(num_kv_heads):
                selected = topk_idx[kv_head, query_id]
                keys_parts = []
                values_parts = []
                for block_value in selected[selected >= 0]:
                    block = int(block_value.item())
                    block_start = block * BLOCK
                    valid_tokens = min(BLOCK, max_k - block_start)
                    if valid_tokens <= 0:
                        continue
                    page = int(data.block_table[request, block].item())
                    keys, values = _dequantized_kv(data, page, kv_head, valid_tokens)
                    keys_parts.append(keys)
                    values_parts.append(values)
                if not keys_parts:
                    continue
                keys = torch.cat(keys_parts, dim=0)
                values = torch.cat(values_parts, dim=0)
                head_start = kv_head * group_size
                head_end = head_start + group_size
                query = data.q[query_id, head_start:head_end].float()
                logits = (query @ keys.transpose(0, 1)) * data.sm_scale
                weights = torch.softmax(logits, dim=-1)
                output[query_id, head_start:head_end] = (weights @ values).to(
                    output.dtype
                )
    return output


def _ref_decode_index(
    data: MSAData, topk: int, init_blocks: int, local_blocks: int, decode_qlen: int
) -> torch.Tensor:
    num_requests = len(data.query_lens)
    num_idx_heads = data.idx_q.shape[1]
    max_blocks = (data.max_seq_len + BLOCK - 1) // BLOCK
    scores = torch.full(
        (num_idx_heads, data.q.shape[0], max_blocks),
        float("-inf"),
        device=data.q.device,
        dtype=torch.float32,
    )
    for request in range(num_requests):
        seq_len = int(data.seq_lens[request].item())
        for query_index in range(decode_qlen):
            query_id = request * decode_qlen + query_index
            query_pos = seq_len - decode_qlen + query_index
            kv_len = query_pos + 1
            valid_blocks = (kv_len + BLOCK - 1) // BLOCK
            query = data.idx_q[query_id].float()
            for block in range(valid_blocks):
                page = int(data.block_table[request, block].item())
                valid_tokens = min(BLOCK, kv_len - block * BLOCK)
                keys = data.index_kv_cache[page, :valid_tokens].float()
                scores[:, query_id, block] = torch.einsum(
                    "hd,kd->hk", query, keys
                ).amax(dim=-1)
            init_end = min(init_blocks, valid_blocks)
            scores[:, query_id, :init_end] = 1e30
            local_start = max(0, valid_blocks - local_blocks)
            scores[:, query_id, local_start:valid_blocks] = 1e29

    result = torch.full(
        (num_idx_heads, data.q.shape[0], topk),
        -1,
        device=data.q.device,
        dtype=torch.int32,
    )
    for request in range(num_requests):
        seq_len = int(data.seq_lens[request].item())
        for query_index in range(decode_qlen):
            query_id = request * decode_qlen + query_index
            query_pos = seq_len - decode_qlen + query_index
            valid_blocks = (query_pos + BLOCK) // BLOCK
            num_selected = min(topk, valid_blocks)
            result[:, query_id, :num_selected] = (
                scores[:, query_id, :valid_blocks]
                .topk(num_selected, dim=-1)
                .indices.to(torch.int32)
            )
    return result


def _ref_decode_attn(
    data: MSAData, topk_idx: torch.Tensor, decode_qlen: int
) -> torch.Tensor:
    output = torch.zeros_like(data.q)
    num_requests = len(data.query_lens)
    num_kv_heads = data.kv_cache.shape[1]
    group_size = data.q.shape[1] // num_kv_heads
    for request in range(num_requests):
        seq_len = int(data.seq_lens[request].item())
        for query_index in range(decode_qlen):
            query_id = request * decode_qlen + query_index
            max_k = seq_len - decode_qlen + query_index + 1
            for kv_head in range(num_kv_heads):
                keys_parts = []
                values_parts = []
                for block_value in topk_idx[kv_head, query_id]:
                    if block_value < 0:
                        continue
                    block = int(block_value.item())
                    block_start = block * BLOCK
                    valid_tokens = min(BLOCK, max_k - block_start)
                    if valid_tokens <= 0:
                        continue
                    page = int(data.block_table[request, block].item())
                    keys, values = _dequantized_kv(data, page, kv_head, valid_tokens)
                    keys_parts.append(keys)
                    values_parts.append(values)
                if not keys_parts:
                    continue
                keys = torch.cat(keys_parts, dim=0)
                values = torch.cat(values_parts, dim=0)
                head_start = kv_head * group_size
                head_end = head_start + group_size
                query = data.q[query_id, head_start:head_end].float()
                logits = (query @ keys.transpose(0, 1)) * data.sm_scale
                weights = torch.softmax(logits, dim=-1)
                output[query_id, head_start:head_end] = (weights @ values).to(
                    output.dtype
                )
    return output


def _assert_score_match(
    actual: torch.Tensor, expected: torch.Tensor, data: MSAData, decode: bool
) -> None:
    atol = FP8_SCORE_ATOL if data.idx_q.dtype == FP8_DTYPE else BF16_SCORE_ATOL
    rtol = FP8_SCORE_RTOL if data.idx_q.dtype == FP8_DTYPE else BF16_SCORE_RTOL
    for request, query_len in enumerate(data.query_lens):
        q_start = int(data.cu_q[request].item())
        for query_index in range(query_len):
            if decode:
                query_pos = int(data.seq_lens[request].item()) - query_len + query_index
            else:
                query_pos = int(data.prefix_lens[request].item()) + query_index
            valid_blocks = (query_pos + BLOCK) // BLOCK
            torch.testing.assert_close(
                actual[:, q_start + query_index, :valid_blocks],
                expected[:, q_start + query_index, :valid_blocks],
                atol=atol,
                rtol=rtol,
                equal_nan=True,
            )


def _assert_topk_match(
    actual: torch.Tensor, expected: torch.Tensor, data: MSAData, topk: int, decode: bool
) -> None:
    for request, query_len in enumerate(data.query_lens):
        q_start = int(data.cu_q[request].item())
        for query_index in range(query_len):
            query_id = q_start + query_index
            if decode:
                query_pos = int(data.seq_lens[request].item()) - query_len + query_index
            else:
                query_pos = int(data.prefix_lens[request].item()) + query_index
            valid_blocks = (query_pos + BLOCK) // BLOCK
            selected = min(topk, valid_blocks)
            actual_set = actual[:, query_id, :selected].sort(dim=-1).values
            expected_set = expected[:, query_id, :selected].sort(dim=-1).values
            if not torch.equal(actual_set, expected_set):
                raise AssertionError(
                    f"top-k set mismatch at request={request}, query={query_index}"
                )
            if selected < topk and not torch.all(actual[:, query_id, selected:] == -1):
                raise AssertionError(
                    f"top-k padding mismatch at request={request}, query={query_index}"
                )


def _assert_attention_match(
    actual: torch.Tensor, expected: torch.Tensor, data: MSAData
) -> None:
    if not torch.isfinite(actual.float()).all():
        raise AssertionError("MSA output contains NaN or Inf")
    fp8 = data.k_scale is not None
    atol = FP8_ATOL if fp8 else BF16_ATOL
    rtol = FP8_RTOL if fp8 else BF16_RTOL
    diff = (actual.float() - expected.float()).abs()
    cosine = torch.nn.functional.cosine_similarity(
        actual.float().reshape(-1), expected.float().reshape(-1), dim=0
    ).item()
    try:
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    except AssertionError as exc:
        raise AssertionError(
            f"attention mismatch: cosine={cosine:.6f}, "
            f"max_diff={diff.max().item():.6e}"
        ) from exc


def _run_prefill(case: tuple, mode: str) -> None:
    seq_lens, prefixes, num_kv_heads, group_size, topk, init_blocks, local_blocks = case
    data = make_data(
        seq_lens,
        num_kv_heads,
        group_size,
        decode=False,
        prefix_lens=prefixes,
        mode=mode,
    )
    scores = minimax_m3_index_score(
        data.idx_q,
        data.index_kv_cache,
        data.block_table,
        data.cu_q,
        data.seq_lens,
        data.prefix_lens,
        max(data.query_lens),
        data.max_seq_len,
        num_kv_heads,
    )
    topk_idx = minimax_m3_index_topk(
        scores,
        data.cu_q,
        data.prefix_lens,
        max(data.query_lens),
        topk,
        init_blocks,
        local_blocks,
    )
    output = torch.empty_like(data.q)
    sparse_kwargs = {}
    if data.k_scale is not None:
        sparse_kwargs = {"k_scale": data.k_scale, "v_scale": data.v_scale}
    minimax_m3_sparse_attn(
        data.q,
        data.kv_cache,
        topk_idx,
        data.block_table,
        data.cu_q,
        data.seq_lens,
        data.prefix_lens,
        max(data.query_lens),
        num_kv_heads,
        data.sm_scale,
        output,
        **sparse_kwargs,
    )
    test_backend.device_fn.synchronize()

    ref_scores = _ref_index_score(data)
    ref_topk = _ref_topk(ref_scores, data, topk, init_blocks, local_blocks)
    ref_output = _ref_sparse_attn(data, ref_topk)
    _assert_score_match(scores, ref_scores, data, decode=False)
    _assert_topk_match(topk_idx, ref_topk, data, topk, decode=False)
    _assert_attention_match(output, ref_output, data)


def _run_decode(case: tuple, mode: str) -> None:
    seq_lens, num_kv_heads, group_size, topk, init_blocks, local_blocks, decode_qlen = (
        case
    )
    data = make_data(
        seq_lens,
        num_kv_heads,
        group_size,
        decode=True,
        decode_qlen=decode_qlen,
        mode=mode,
    )
    topk_idx = minimax_m3_index_decode(
        data.idx_q,
        data.index_kv_cache,
        data.block_table,
        data.seq_lens,
        data.max_seq_len,
        topk,
        init_blocks,
        local_blocks,
        num_kv_heads,
        decode_qlen,
        decode_qlen,
    )
    output = torch.empty_like(data.q)
    sparse_kwargs = {}
    if data.k_scale is not None:
        sparse_kwargs = {"k_scale": data.k_scale, "v_scale": data.v_scale}
    minimax_m3_sparse_attn(
        data.q,
        data.kv_cache,
        topk_idx,
        data.block_table,
        data.seq_lens,
        num_kv_heads,
        data.sm_scale,
        output,
        decode_qlen,
        stage="decode",
        **sparse_kwargs,
    )
    test_backend.device_fn.synchronize()

    ref_topk = _ref_decode_index(data, topk, init_blocks, local_blocks, decode_qlen)
    ref_output = _ref_decode_attn(data, ref_topk, decode_qlen)
    _assert_topk_match(topk_idx, ref_topk, data, topk, decode=True)
    _assert_attention_match(output, ref_output, data)


PREFILL_CASES = [
    # Boundary and padding: valid_blocks=2, topk=4.
    ((129,), (0,), 1, 16, 4, 1, 2),
    # Selection: 1024 tokens -> 8 blocks, topk=4.
    ((1024,), (0,), 2, 8, 4, 1, 2),
    # Ragged/prefix selection: late queries see 32/16/9 blocks, topk=8.
    ((4096, 2048, 1025), (0, 256, 128), 4, 4, 8, 1, 2),
    # The same ragged selection with eight query heads per KV head.
    ((4096, 2048, 1025), (0, 256, 128), 4, 8, 8, 1, 2),
]

DECODE_CASES = [
    # Boundary and selection: 512 tokens -> 4 blocks, topk=3.
    ((512,), 1, 16, 3, 1, 2, 1),
    # Ragged selection: late queries see 16/8/5 blocks, topk=4.
    ((2048, 1024, 513), 2, 8, 4, 1, 2, 4),
    # Long GQA case with both selection and a short padding request.
    ((8192, 2048, 1025, 129), 4, 4, 8, 2, 3, 8),
]

DECODE_SELECTION_CASES = [
    ((4097,), 1, 1, 8, 1, 2, 1),
    ((1025,) * 16, 4, 1, 4, 1, 2, 1),
]

DECODE_K16_CASES = [
    ((2048, 1025), 2, 8, 16, 1, 2, 4),
    ((4100,), 1, 1, 16, 0, 0, 4),
]


@pytest.mark.parametrize(
    "case", PREFILL_CASES, ids=("boundary", "selection", "long_ragged", "long_ragged_gqa8")
)
@pytest.mark.minimax_m3_sparse_attn
@pytest.mark.skipif(not test_backend.supports_operator("minimax_m3_sparse_attn"), reason=test_backend.skip_reason("minimax_m3_sparse_attn"))
def test_prefill_bf16(case: tuple) -> None:
    _run_prefill(case, "bf16")


@pytest.mark.parametrize(
    "case", DECODE_CASES, ids=("boundary", "selection", "long_gqa")
)
@pytest.mark.minimax_m3_sparse_attn
@pytest.mark.skipif(not test_backend.supports_operator("minimax_m3_sparse_attn_decode"), reason=test_backend.skip_reason("minimax_m3_sparse_attn_decode"))
def test_decode_bf16(case: tuple) -> None:
    _run_decode(case, "bf16")


@pytest.mark.parametrize(
    "case", DECODE_SELECTION_CASES, ids=("split_k", "single_chunk")
)
@pytest.mark.minimax_m3_sparse_attn
@pytest.mark.skipif(not test_backend.supports_operator("minimax_m3_sparse_attn_decode"), reason=test_backend.skip_reason("minimax_m3_sparse_attn_decode"))
def test_decode_topk_selection_bf16(case: tuple) -> None:
    """Cover N > K for both multi-chunk and single-chunk selection."""
    _run_decode(case, "bf16")


@pytest.mark.parametrize(
    "case", DECODE_K16_CASES, ids=("identity_ragged", "spec_causal")
)
@pytest.mark.minimax_m3_sparse_attn
@pytest.mark.skipif(not test_backend.supports_operator("minimax_m3_sparse_attn_decode"), reason=test_backend.skip_reason("minimax_m3_sparse_attn_decode"))
def test_decode_topk_k16_bf16(case: tuple) -> None:
    """Cover the configured K=16 Identity and causal selection paths."""
    _run_decode(case, "bf16")


@pytest.mark.minimax_m3_sparse_attn
@pytest.mark.skipif(not test_backend.supports_operator("minimax_m3_sparse_attn_decode"), reason=test_backend.skip_reason("minimax_m3_sparse_attn_decode"))
def test_decode_topk_identity_out_and_score_out_bf16() -> None:
    """Identity must preserve out aliasing and populate an explicit score buffer."""
    seq_lens = (2048, 1025)
    num_kv_heads = 2
    topk = 16
    decode_qlen = 4
    data = make_data(
        seq_lens,
        num_kv_heads,
        8,
        decode=True,
        decode_qlen=decode_qlen,
        mode="bf16",
    )
    total_q = data.q.shape[0]
    max_blocks = (data.max_seq_len + BLOCK - 1) // BLOCK
    out = torch.full(
        (num_kv_heads, total_q + 1, topk),
        -2,
        device=test_backend.device,
        dtype=torch.int32,
    )
    score_out = torch.full(
        (num_kv_heads, total_q, max_blocks),
        float("nan"),
        device=test_backend.device,
        dtype=torch.float32,
    )

    actual = minimax_m3_index_decode(
        data.idx_q,
        data.index_kv_cache,
        data.block_table,
        data.seq_lens,
        data.max_seq_len,
        topk,
        1,
        2,
        num_kv_heads,
        decode_qlen,
        decode_qlen,
        out=out,
        score_out=score_out,
    )
    test_backend.device_fn.synchronize()

    expected = _ref_decode_index(data, topk, 1, 2, decode_qlen)
    _assert_topk_match(actual, expected, data, topk, decode=True)
    assert actual.data_ptr() == out.data_ptr()
    assert torch.all(out[:, total_q] == -2)
    for request, seq_len in enumerate(seq_lens):
        for query_index in range(decode_qlen):
            query_id = request * decode_qlen + query_index
            kv_len = seq_len - decode_qlen + query_index + 1
            valid_blocks = (kv_len + BLOCK - 1) // BLOCK
            assert torch.all(torch.isfinite(score_out[:, query_id, :valid_blocks]))


if test_backend.supports_msa_fp8():
    @pytest.mark.parametrize("mode", ("fp8_index", "fp8_kv", "fp8_full"))
    @pytest.mark.parametrize("case", PREFILL_CASES[:2], ids=("boundary", "selection"))
    @pytest.mark.minimax_m3_sparse_attn
    @pytest.mark.skipif(not test_backend.supports_operator("minimax_m3_sparse_attn"), reason=test_backend.skip_reason("minimax_m3_sparse_attn"))
    def test_prefill_fp8(mode: str, case: tuple) -> None:
        _run_prefill(case, mode)


    @pytest.mark.parametrize("mode", ("fp8_index", "fp8_kv", "fp8_full"))
    @pytest.mark.parametrize("case", DECODE_CASES[:2], ids=("boundary", "selection"))
    @pytest.mark.minimax_m3_sparse_attn
    @pytest.mark.skipif(not test_backend.supports_operator("minimax_m3_sparse_attn_decode"), reason=test_backend.skip_reason("minimax_m3_sparse_attn_decode"))
    def test_decode_fp8(mode: str, case: tuple) -> None:
        _run_decode(case, mode)



def _non_pow2_prefill_inputs(head_dim: int, group_size: int, num_kv_heads: int):
    """Minimal packed-KV prefill inputs at an arbitrary head_dim.

    ``make_data`` is pinned to the module-level ``HEAD_DIM``, so this builds the
    tensors directly to reach head dimensions that are not a power of two.
    """
    device = test_backend.device
    query_lens = (17, 13)
    context = 4 * BLOCK
    total_q = sum(query_lens)
    batch = len(query_lens)
    pages_per_req = context // BLOCK
    total_pages = pages_per_req * batch
    topk = pages_per_req

    generator = torch.Generator(device="cpu" if device == "gcu" else device).manual_seed(1234)
    q = torch.randn(
        (total_q, num_kv_heads * group_size, head_dim),
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    kv_cache = (
        torch.randn(
            (total_pages, num_kv_heads, BLOCK, 2 * head_dim),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        * 0.3
    ).to(torch.bfloat16)
    block_table = (
        torch.randperm(total_pages, generator=generator, device=device)
        .to(torch.int32)
        .view(batch, pages_per_req)
    )
    cu_q = torch.tensor(
        [0, query_lens[0], total_q], device=device, dtype=torch.int32
    )
    seq_lens = torch.full((batch,), context, device=device, dtype=torch.int32)
    prefix_lens = seq_lens - torch.tensor(
        query_lens, device=device, dtype=torch.int32
    )
    # Every request selects all of its pages, so the loop, the causal diagonal
    # and the tail mask are all exercised.
    topk_idx = (
        torch.arange(topk, device=device, dtype=torch.int32)
        .view(1, 1, topk)
        .expand(num_kv_heads, total_q, topk)
        .contiguous()
    )
    return (
        q,
        kv_cache,
        topk_idx,
        block_table,
        cu_q,
        seq_lens,
        prefix_lens,
        max(query_lens),
        num_kv_heads,
        head_dim**-0.5,
    )


# Exercise non-power-of-two head dimensions against the same independent
# PyTorch attention reference used by the regular prefill cases.
@pytest.mark.parametrize("head_dim", (96, 100, 128))
@pytest.mark.parametrize("group_size", (8, 16))
@pytest.mark.minimax_m3_sparse_attn
@pytest.mark.skipif(not test_backend.supports_operator("minimax_m3_sparse_attn"), reason=test_backend.skip_reason("minimax_m3_sparse_attn"))
def test_prefill_bf16_non_pow2_head_dim(head_dim: int, group_size: int) -> None:
    args = _non_pow2_prefill_inputs(head_dim, group_size, num_kv_heads=1)
    actual = torch.empty_like(args[0])
    minimax_m3_sparse_attn(*args, output=actual)
    test_backend.device_fn.synchronize()

    q, kv_cache, topk_idx, block_table, cu_q, seq_lens, prefix_lens, _, _, scale = args
    query_lens = tuple((cu_q[1:] - cu_q[:-1]).tolist())
    data = MSAData(
        q=q,
        idx_q=q,
        kv_cache=kv_cache,
        index_kv_cache=kv_cache,
        block_table=block_table,
        cu_q=cu_q,
        seq_lens=seq_lens,
        prefix_lens=prefix_lens,
        query_lens=query_lens,
        max_seq_len=int(seq_lens.max().item()),
        sm_scale=scale,
        k_scale=None,
        v_scale=None,
    )
    expected = _ref_sparse_attn(data, topk_idx)
    _assert_attention_match(actual, expected, data)


@pytest.mark.minimax_m3_sparse_attn
@pytest.mark.skipif(test_backend.device != "gcu", reason="C200 paired prefill")
@pytest.mark.parametrize(
    ("q_len", "capacity", "seq_len"),
    [(1024, 16384, 16321), (1024, 16384, 2049), (1024, 65536, 65501),
     (4096, 16384, 16351), (8192, 16384, 16383)],
)
def test_c200_paired_prefill_partial_pages(monkeypatch, q_len, capacity, seq_len):
    from triton.backends.enflame.compiler import GCUOptions

    from flag_attn.runtime.backend._enflame.msa import paired_direct
    from flag_attn.runtime.backend._enflame.utils import has_c200_topology

    if "paired_sparse_prefill" not in GCUOptions.__dataclass_fields__:
        pytest.skip("FlagTree paired sparse prefill option unavailable")
    if not has_c200_topology(torch.device(test_backend.device)):
        pytest.skip("requires C200 topology")

    data = make_data((capacity,), 1, 8, decode=False, prefix_lens=(capacity - q_len,))
    data.seq_lens.fill_(seq_len)
    data.prefix_lens.fill_(seq_len - q_len)
    monkeypatch.setenv("FLAG_ATTN_MSA_PACKED_K", "1")
    monkeypatch.setenv("FLAG_ATTN_MSA_PRELOAD_PAGE_META", "1")
    monkeypatch.setenv("FLAG_ATTN_MSA_SCORE_PAGE_MAJOR", "1")
    scores = minimax_m3_index_score(data.idx_q, data.index_kv_cache, data.block_table,
                                    data.cu_q, data.seq_lens, data.prefix_lens, q_len, capacity, 1)
    kv_cache, block_table = data.kv_cache, data.block_table
    if capacity == 65536:
        # Physical IDs can exceed 511 even when all logical IDs fit in nine bits.
        block_table = block_table + kv_cache.shape[0]
        kv_cache = torch.cat((torch.zeros_like(kv_cache), kv_cache))
    kernel = paired_direct._c200_paired_prefill_direct
    launches = []

    class RecordGrid:
        def __getitem__(self, grid):
            launches.append(grid)
            return kernel[grid]

    monkeypatch.setattr(paired_direct, "_c200_paired_prefill_direct", RecordGrid())
    outputs = []
    selections = []
    for enabled in ("0", "1"):
        monkeypatch.setenv("FLAG_ATTN_MSA_PAIRED_DIRECT", enabled)
        topk = minimax_m3_index_topk(scores, data.cu_q, data.prefix_lens, q_len, 16, 1, 2)
        if seq_len == 2049:
            # Callers may supply a strided TopK view with padding between slots.
            padded = topk.new_empty((1, q_len, 32))
            padded[:, :, ::2].copy_(topk)
            topk = padded[:, :, ::2]
        out = torch.full_like(data.q, float("nan"))
        minimax_m3_sparse_attn(data.q, kv_cache, topk, block_table,
                               data.cu_q, data.seq_lens, data.prefix_lens, q_len, 1,
                               data.sm_scale, out)
        outputs.append(out)
        selections.append(topk)
    assert launches == [(528 if q_len == 1024 else q_len // 2, 1, 1)]
    assert torch.equal(selections[0], selections[1])
    assert torch.isfinite(outputs[1]).all()
    assert torch.equal(outputs[0].view(torch.int16), outputs[1].view(torch.int16))


@pytest.mark.minimax_m3_sparse_attn
@pytest.mark.skipif(test_backend.device != "gcu", reason="C200 page-major prefill TopK")
@pytest.mark.parametrize(
    ("q_len", "pages", "start"),
    [(512, 32, 0), (1024, 32, 0), (4096, 32, 0), (1024, 128, 0), (1024, 512, 0), (1024, 512, 3)],
)
def test_c200_topk_masks_loaded_future_pages(monkeypatch, q_len, pages, start):
    from flag_attn.runtime.backend._enflame.utils import has_c200_topology

    device = torch.device(test_backend.device)
    if not has_c200_topology(device):
        pytest.skip("requires C200 topology")
    prefix_len = min(13 * BLOCK, pages * BLOCK - q_len)
    page = torch.arange(pages)[:, None]
    visible = page <= (prefix_len + torch.arange(q_len)[None, :]) // BLOCK
    scores = torch.where(visible, (page % 4).float(), float("inf"))
    scores[3::7].masked_fill_(visible[3::7], float("nan"))
    scores = scores.to(device).T.unsqueeze(0)
    cu_q = torch.tensor([start, q_len], dtype=torch.int32, device=device)
    prefix = torch.tensor([prefix_len], dtype=torch.int32, device=device)
    expected = torch.full((1, q_len, 16), -7, dtype=torch.int32, device=device)
    actual = expected.clone()
    monkeypatch.setenv("FLAG_ATTN_MSA_PAIRED_DIRECT", "0")
    minimax_m3_index_topk(scores, cu_q, prefix, q_len, 16, 1, 2, out=expected)
    monkeypatch.setenv("FLAG_ATTN_MSA_PAIRED_DIRECT", "1")
    minimax_m3_index_topk(scores, cu_q, prefix, q_len, 16, 1, 2, out=actual)
    assert torch.equal(actual, expected)
    assert (actual.cpu()[0, start:] <= (prefix_len + torch.arange(q_len - start)[:, None]) // BLOCK).all()


@pytest.mark.minimax_m3_sparse_attn
@pytest.mark.skipif(test_backend.device != "gcu", reason="C200 prefill TopK output layout")
def test_c200_prefill_topk_strided_output(monkeypatch):
    from flag_attn.runtime.backend._enflame.utils import has_c200_topology

    device = torch.device(test_backend.device)
    if not has_c200_topology(device):
        pytest.skip("requires C200 topology")
    q_len, pages, topk = 1024, 128, 16
    scores = torch.randn((pages, q_len), generator=torch.Generator().manual_seed(17)).to(device).T.unsqueeze(0)
    cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    prefix = torch.tensor([0], dtype=torch.int32, device=device)
    monkeypatch.setenv("FLAG_ATTN_MSA_PAIRED_DIRECT", "0")
    expected = minimax_m3_index_topk(scores, cu_q, prefix, q_len, topk, 1, 2)

    monkeypatch.setenv("FLAG_ATTN_MSA_PAIRED_DIRECT", "1")
    allocated = minimax_m3_index_topk(scores, cu_q, prefix, q_len, topk, 1, 2)
    assert torch.equal(allocated, expected)
    backing = torch.full((1, q_len + 2, 37), -99, dtype=torch.int32, device=device)
    view = backing[:, 1:-1, 2:34:2]
    result = minimax_m3_index_topk(scores, cu_q, prefix, q_len, topk, 1, 2, out=view)
    assert result.data_ptr() == view.data_ptr()
    expected_backing = torch.full_like(backing, -99)
    expected_backing[:, 1:-1, 2:34:2] = expected
    assert torch.equal(backing, expected_backing)


@pytest.mark.minimax_m3_sparse_attn
@pytest.mark.skipif(test_backend.device != "gcu", reason="C200 128-page prefill TopK")
def test_c200_topk_retains_exact_score_order(monkeypatch):
    from flag_attn.runtime.backend._enflame.utils import has_c200_topology

    device = torch.device(test_backend.device)
    if not has_c200_topology(device):
        pytest.skip("requires C200 topology")
    q_len, pages, topk = 1024, 128, 16
    rows = torch.arange(q_len)[:, None]
    ids = torch.arange(pages)[None, :]
    high_count = 15 + ((rows // 16) % 3)
    high = torch.where(ids % 2 == 0, 4.0, torch.nextafter(torch.tensor(4.0), torch.tensor(5.0)))
    scores = torch.where(ids < high_count, high, -4.0)
    scores[64:80, 0:4] = torch.tensor([float("inf"), 1.0e30, 1.0e29, float("nan")])
    scores[80:96, 3] = torch.nextafter(torch.tensor(1.0e29), torch.tensor(float("inf")))
    # Each row has at least 16 visible pages; keep invisible pages below all valid scores.
    prefix_len = pages * BLOCK - q_len
    valid = ids <= (prefix_len + rows) // BLOCK
    reference = torch.argsort(scores.nan_to_num(nan=-float("inf"), posinf=float("inf")).masked_fill(~valid, -float("inf")),
                              dim=1, descending=True, stable=True)[:, :topk].int()
    page_major = scores.T.contiguous().to(device).T.unsqueeze(0)
    cu = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    prefix = torch.tensor([prefix_len], dtype=torch.int32, device=device)
    monkeypatch.setenv("FLAG_ATTN_MSA_PAIRED_DIRECT", "1")
    actual = minimax_m3_index_topk(page_major, cu, prefix, q_len, topk, 0, 0)
    assert torch.equal(actual.cpu()[0], reference)


@pytest.mark.minimax_m3_sparse_attn
@pytest.mark.skipif(test_backend.device != "gcu", reason="C200 shared-prefix prefill")
def test_c200_batch_prefix_stops_at_first_mismatch(monkeypatch):
    from flag_attn.runtime.backend._enflame.utils import has_c200_topology

    if not has_c200_topology(torch.device(test_backend.device)):
        pytest.skip("requires C200 topology")
    sparse = importlib.import_module("flag_attn.runtime.backend._enflame.msa.sparse_attn")
    data = make_data((16384,), 1, 8, decode=False, prefix_lens=(15360,))
    ids = torch.arange(16, dtype=torch.int32).repeat(1, 1024, 1)
    counts = torch.arange(64) % 5
    # All slots after the first mismatch agree again.
    for group, count in enumerate(counts.tolist()):
        if count < 4:
            ids[0, group * 16 + 15, count] = 16
    ids = ids.to(data.q.device)
    kernel = sparse._gqa_sparse_common_prefix
    observed = []

    class RecordCounts:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                result = kernel[grid](*args, **kwargs)
                observed.append((kwargs["CHECK_FOUR_SLOTS"], args[10].cpu().flatten()))
                return result
            return launch

    monkeypatch.setattr(sparse, "_gqa_sparse_common_prefix", RecordCounts())
    outputs = []
    for enabled in ("0", "1"):
        monkeypatch.setenv("FLAG_ATTN_MSA_PAIRED_DIRECT", enabled)
        out = torch.full_like(data.q, float("nan"))
        minimax_m3_sparse_attn(data.q, data.kv_cache, ids, data.block_table, data.cu_q,
                               data.seq_lens, data.prefix_lens, 1024, 1, data.sm_scale, out)
        outputs.append(out)
    assert [flag for flag, _ in observed] == [False, True]
    assert all(torch.equal(result, counts) for _, result in observed)
    assert torch.isfinite(outputs[1]).all()
    assert torch.equal(outputs[0], outputs[1])


@pytest.mark.minimax_m3_sparse_attn
@pytest.mark.skipif(test_backend.device != "gcu", reason="C200 32-page grouped prefill")
@pytest.mark.parametrize("q_len", [128, 512, 1024, 4096])
def test_c200_grouped_page_mask_high_bit(monkeypatch, q_len):
    from flag_attn.runtime.backend._enflame.utils import has_c200_topology

    device = torch.device(test_backend.device)
    if not has_c200_topology(device):
        pytest.skip("requires C200 topology")
    data = make_data((4096,), 1, 8, decode=False, prefix_lens=(4096 - q_len,))
    data.q.zero_()
    data.kv_cache.zero_()
    data.kv_cache[data.block_table[0, 31].item(), :, :, HEAD_DIM:].fill_(1)
    ids = torch.full((1, q_len, 16), -1, dtype=torch.int32, device=device)
    ids[0, -3, :2] = 31
    ids[0, -2, 0] = 0
    ids[0, -1, :3] = torch.tensor([31, 0, 31], dtype=torch.int32, device=device)
    monkeypatch.setenv("FLAG_ATTN_MSA_PAIRED_DIRECT", "1")
    out = torch.full_like(data.q, float("nan"))
    minimax_m3_sparse_attn(data.q, data.kv_cache, ids, data.block_table, data.cu_q,
                           data.seq_lens, data.prefix_lens, q_len, 1, data.sm_scale, out)
    expected = torch.zeros_like(out)
    expected[-3].fill_(1)
    expected[-1].fill_(0.5)
    assert torch.equal(out, expected)


@pytest.mark.minimax_m3_sparse_attn
@pytest.mark.skipif(test_backend.device != "gcu", reason="C200 page-parallel scoring")
@pytest.mark.parametrize(
    ("q_len", "capacity", "row_tile", "page_groups"),
    [(128, 4096, 64, 8), (512, 4096, 64, 2), (1024, 16384, 128, 4),
     (4096, 16384, 256, 4), (8192, 16384, 512, 8)],
)
def test_c200_prefill_score_tiles(monkeypatch, q_len, capacity, row_tile, page_groups):
    from flag_attn.runtime.backend._enflame.msa import index_topk
    from flag_attn.runtime.backend._enflame.utils import has_c200_topology

    if not has_c200_topology(torch.device(test_backend.device)):
        pytest.skip("requires C200 topology")
    seq_len = capacity - 41
    data = make_data((seq_len,), 1, 8, decode=False, prefix_lens=(seq_len - q_len,))
    kernel = index_topk._index_block_score_kernel
    grids = []

    class RecordGrid:
        def __getitem__(self, grid):
            grids.append(grid)
            return kernel[grid]

    monkeypatch.setattr(index_topk, "_index_block_score_kernel", RecordGrid())
    monkeypatch.setenv("FLAG_ATTN_MSA_SCORE_PAGE_MAJOR", "1")
    scores = []
    for enabled in ("0", "1"):
        monkeypatch.setenv("FLAG_ATTN_MSA_PAIRED_DIRECT", enabled)
        scores.append(minimax_m3_index_score(
            data.idx_q, data.index_kv_cache, data.block_table, data.cu_q,
            data.seq_lens, data.prefix_lens, q_len, capacity, 1,
        )[0].cpu())
    base_grid = (q_len // 64, 1, 4) if q_len == 1024 else (q_len // 64, 1)
    assert grids == [base_grid, (q_len // row_tile, 1, page_groups)]
    visible = torch.arange(capacity // BLOCK)[None, :] <= (seq_len - q_len + torch.arange(q_len)[:, None]) // BLOCK
    assert torch.equal(scores[0][visible], scores[1][visible])


@pytest.mark.minimax_m3_sparse_attn
@pytest.mark.skipif(test_backend.device != "gcu", reason="C200 grouped prefill causal boundary")
@pytest.mark.parametrize("q_len", [128, 512])
def test_c200_grouped_page_crosses_first_query(monkeypatch, q_len):
    from flag_attn.runtime.backend._enflame.utils import has_c200_topology

    if not has_c200_topology(torch.device(test_backend.device)):
        pytest.skip("requires C200 topology")
    seq_len = 4055
    prefix = seq_len - q_len
    crossing_page = prefix // BLOCK + 1
    data = make_data((seq_len,), 1, 8, decode=False, prefix_lens=(prefix,))
    data.q.zero_()
    data.kv_cache.zero_()
    # This page becomes visible partway through a query group. Its values
    # are one, so the output equals its share of all selected visible tokens.
    data.kv_cache[data.block_table[0, crossing_page].item(), :, :, HEAD_DIM:].fill_(1)
    ids = torch.full((1, q_len, 16), -1, dtype=torch.int32)
    ids[0, ::2, 0] = 0
    ids[0, 1::3, 1] = crossing_page
    ids[0, 1::3, 2] = crossing_page
    rows = torch.arange(q_len)
    ones = (prefix + rows + 1 - crossing_page * BLOCK).clamp(0, BLOCK) * (rows % 3 == 1)
    count = ones + BLOCK * (rows % 2 == 0)
    expected = (ones / count.clamp_min(1)).to(torch.bfloat16)
    monkeypatch.setenv("FLAG_ATTN_MSA_PAIRED_DIRECT", "1")
    out = torch.full_like(data.q, float("nan"))
    minimax_m3_sparse_attn(data.q, data.kv_cache, ids.to(data.q.device), data.block_table,
                           data.cu_q, data.seq_lens, data.prefix_lens, q_len, 1, data.sm_scale, out)
    torch.testing.assert_close(out.cpu(), expected[:, None, None].expand_as(out), rtol=0, atol=1.0 / 256)
    # Other queries in the same group select a page with non-finite K.
    # Its logits must have zero weight on rows that did not select it.
    data.kv_cache[data.block_table[0, 26].item(), :, :, :HEAD_DIM].fill_(float("nan"))
    ids[0, ::4, 3] = 26
    minimax_m3_sparse_attn(data.q, data.kv_cache, ids.to(data.q.device), data.block_table,
                           data.cu_q, data.seq_lens, data.prefix_lens, q_len, 1, data.sm_scale, out)
    finite_rows = rows % 4 != 0
    torch.testing.assert_close(out.cpu()[finite_rows], expected[finite_rows, None, None].expand(
        -1, out.shape[1], out.shape[2]), rtol=0, atol=1.0 / 256)


@pytest.mark.minimax_m3_sparse_attn
@pytest.mark.skipif(test_backend.device != "gcu", reason="C200 page maximum scaling")
@pytest.mark.parametrize("scale", [-0.125, 0.0, 0.125])
def test_c200_grouped_page_max_scale(monkeypatch, scale):
    from flag_attn.runtime.backend._enflame.utils import has_c200_topology

    if not has_c200_topology(torch.device(test_backend.device)):
        pytest.skip("requires C200 topology")
    data = make_data((4096,), 1, 8, decode=False, prefix_lens=(3968,))
    ids = torch.full((1, 128, 16), -1, device=data.q.device, dtype=torch.int32)
    ids[:, :, 0] = 0
    monkeypatch.setenv("FLAG_ATTN_MSA_PAIRED_DIRECT", "1")
    out = torch.full_like(data.q, float("nan"))
    minimax_m3_sparse_attn(data.q, data.kv_cache, ids, data.block_table, data.cu_q,
                           data.seq_lens, data.prefix_lens, 128, 1, scale, out)
    page = data.kv_cache[data.block_table[0, 0].item(), 0].cpu().double()
    keys, values = page.split(HEAD_DIM, dim=-1)
    logits = (data.q.cpu().double() @ keys.T) * scale
    expected = logits.softmax(dim=-1) @ values
    error = (out.cpu().double() - expected).norm() / expected.norm()
    assert error.item() < 0.005


@pytest.mark.minimax_m3_sparse_attn
@pytest.mark.skipif(test_backend.device != "gcu", reason="C200 ragged paired prefill")
@pytest.mark.parametrize(("start", "end"), [(1, 1024), (4, 127), (3, 3)])
def test_c200_paired_prefill_respects_cu_range(monkeypatch, start, end):
    from triton.backends.enflame.compiler import GCUOptions
    from flag_attn.runtime.backend._enflame.utils import has_c200_topology

    if (
        not has_c200_topology(torch.device(test_backend.device))
        or "paired_sparse_prefill" not in GCUOptions.__dataclass_fields__
    ):
        pytest.skip("requires paired C200 compiler")
    cap, q_len = 16384, 1024
    data = make_data((cap,), 1, 8, decode=False, prefix_lens=(cap - q_len,))
    cu = torch.tensor([start, end], device=data.q.device, dtype=torch.int32)
    data.prefix_lens.fill_(cap - (end - start))
    ids = torch.arange(16, dtype=torch.int32, device=data.q.device).expand(1, q_len, 16).contiguous()
    monkeypatch.setenv("FLAG_ATTN_MSA_PACKED_K", "1")
    monkeypatch.setenv("FLAG_ATTN_MSA_PRELOAD_PAGE_META", "1")
    outputs = []
    for enabled in ("0", "1"):
        monkeypatch.setenv("FLAG_ATTN_MSA_PAIRED_DIRECT", enabled)
        out = torch.full_like(data.q, -7)
        minimax_m3_sparse_attn(data.q, data.kv_cache, ids, data.block_table, cu, data.seq_lens,
                               data.prefix_lens, q_len, 1, data.sm_scale, out)
        assert (out[:start] == -7).all() and (out[end:] == -7).all()
        outputs.append(out[start:end])
    torch.testing.assert_close(outputs[0], outputs[1], rtol=BF16_RTOL, atol=BF16_ATOL)
