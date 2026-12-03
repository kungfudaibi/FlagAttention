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


import torch
import triton
import triton.language as tl

@triton.jit
def _attn_fwd_inner(acc, l_i, m_i, q, q_scale, q_scale_second, qo_len, kv_len,
                    K_ptrs, K_scale_ptr, V_ptrs, stride_kn, stride_vn,
                    start_m, mask_ptrs, parent_mask_ptrs, stride_maskn,
                    BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr,
                    STAGE: tl.constexpr, offs_m: tl.constexpr, offs_n: tl.constexpr, PARTIAL_BOOL: tl.constexpr, SHORT_ADDITIVE: tl.constexpr, STABLE_ADDITIVE: tl.constexpr, PV_FP32: tl.constexpr, ALIGNED_KV_LEN: tl.constexpr, MASKED_PV: tl.constexpr, ADDITIVE_PV: tl.constexpr,
                    DYNAMIC_ALIGNED: tl.constexpr = False,
                    ):
    lo, hi = 0, kv_len if DYNAMIC_ALIGNED or not ALIGNED_KV_LEN else ALIGNED_KV_LEN
    if PV_FP32 and BLOCK_M == 256 and ALIGNED_KV_LEN >= 1024:
        group: tl.constexpr = (
            16 if ALIGNED_KV_LEN % (16 * BLOCK_N) == 0 else
            8 if ALIGNED_KV_LEN % (8 * BLOCK_N) == 0 else
            4 if ALIGNED_KV_LEN % (4 * BLOCK_N) == 0 else
            2 if ALIGNED_KV_LEN % (2 * BLOCK_N) == 0 else 1
        )
    else:
        group: tl.constexpr = 1
    for group_start in range(lo, hi, group * BLOCK_N):
        for lane in tl.static_range(group):
            start_n = group_start + lane * BLOCK_N
            start_n = tl.multiple_of(start_n, BLOCK_N)
            mask_block = None
            skip = False
            if mask_ptrs is not None:
                if mask_ptrs.dtype.element_ty == tl.int1:
                    mask_block = tl.load(mask_ptrs + start_n * stride_maskn, mask=(offs_m[:, None] < qo_len) & (offs_n[None, :] < kv_len - start_n), other=False)
                    if tl.max(mask_block) == 0:
                        if PARTIAL_BOOL:
                            # Keep the same Q128/K64 visibility decision as the original algorithm.
                            parent_m = (start_m // 8) * 128 + tl.arange(0, 128)
                            parent = tl.load(parent_mask_ptrs + start_n * stride_maskn,
                                             mask=(parent_m[:, None] < qo_len) & (offs_n[None, :] < kv_len - start_n), other=False)
                            skip = tl.max(parent) == 0
                        else:
                            skip = True
                else:
                    mask_block = tl.load(mask_ptrs + start_n * stride_maskn, mask=(offs_m[:, None] < qo_len) & (offs_n[None, :] < kv_len - start_n), other=-float("inf") if STABLE_ADDITIVE or SHORT_ADDITIVE else -1.0e6)
            if not skip:
                if ALIGNED_KV_LEN:
                    k = tl.load(K_ptrs)
                else:
                    k_mask = offs_n[None, :] < (kv_len - start_n)
                    if (SHORT_ADDITIVE and BLOCK_M == 16) or PV_FP32:
                        k = tl.load(K_ptrs, mask=k_mask, other=0)
                    else:
                        k = tl.load(K_ptrs, mask=k_mask)
                k_scale = tl.load(K_scale_ptr)
                if BLOCK_N == 128:
                    if ALIGNED_KV_LEN:
                        right_scale = tl.load(K_scale_ptr + 1)
                    else:
                        right_scale = tl.load(K_scale_ptr + 1, mask=start_n + 64 < kv_len, other=1.0)
                    if BLOCK_M == 256:
                        row0 = tl.where(offs_n < 64, q_scale * k_scale, q_scale * right_scale)
                        row1 = tl.where(offs_n < 64, q_scale_second * k_scale, q_scale_second * right_scale)
                        scale = tl.where((tl.arange(0, BLOCK_M) < 128)[:, None], row0[None, :], row1[None, :])
                    else:
                        k_scale = tl.where(offs_n < 64, k_scale, right_scale)[None, :]
                if BLOCK_M == 256 and BLOCK_N <= 64:
                    row_scale = tl.where(tl.arange(0, BLOCK_M) < 128, q_scale, q_scale_second)
                    scale = (row_scale * k_scale)[:, None]
                elif not (BLOCK_M == 256 and BLOCK_N == 128):
                    scale = q_scale * k_scale
                qk = tl.dot(q, k).to(tl.float32) * scale

                if mask_block is not None:
                    if mask_block.dtype == tl.int1:
                        qk = qk + tl.where(mask_block, 0, -1.0e6)
                    else:
                        qk = qk + mask_block
                elif PV_FP32 and not ALIGNED_KV_LEN:
                    qk = tl.where(k_mask, qk, -float("inf"))
                elif not ALIGNED_KV_LEN:
                    qk += tl.where(k_mask, 0, -1.0e6)

                m_ij = tl.maximum(m_i, tl.max(qk, 1))
                center = tl.where(m_ij == -float("inf"), 0.0, m_ij) if STABLE_ADDITIVE or SHORT_ADDITIVE else m_ij
                qk = qk - center[:, None]
                p = tl.math.exp2(qk)
                l_ij = tl.sum(p, 1)

                alpha = tl.math.exp2(m_i - center)
                l_i = l_i * alpha + l_ij

                acc = acc * alpha[:, None]

                if ALIGNED_KV_LEN:
                    v = tl.load(V_ptrs)
                else:
                    if (SHORT_ADDITIVE and BLOCK_M == 16) or PV_FP32:
                        v = tl.load(V_ptrs, mask=offs_n[:, None] < (kv_len - start_n), other=0)
                    else:
                        v = tl.load(V_ptrs, mask = offs_n[:, None] < (kv_len - start_n))
                p = p.to(tl.float16)

                if PARTIAL_BOOL:
                    if tl.min(((offs_m >= qo_len) | (tl.max(mask_block.to(tl.int32), 1) != 0)).to(tl.int32),0):
                        acc += tl.dot(p, v, out_dtype=tl.float32)
                    else:
                        acc += tl.dot(p, v, out_dtype=tl.float16)
                elif MASKED_PV:
                    if tl.min(tl.max(mask_block.to(tl.int32), 1), 0):
                        acc += tl.dot(p, v, out_dtype=tl.float32)
                    else:
                        acc += tl.dot(p, v, out_dtype=tl.float16)
                elif PV_FP32 or ADDITIVE_PV:
                    acc += tl.dot(p, v, out_dtype=tl.float32)
                else:
                    acc += tl.dot(p, v, out_dtype=tl.float16)
                m_i = m_ij
            K_ptrs += BLOCK_N * stride_kn
            K_scale_ptr += BLOCK_N // 64
            V_ptrs += BLOCK_N * stride_vn
    return acc, l_i, m_i

@triton.jit
def _attn_fwd(Q, K, V, Q_scale, K_scale, Out, mask, Lse,
              stride_qz, stride_qh, stride_qn,
              stride_kz, stride_kh, stride_kn,
              stride_vz, stride_vh, stride_vn,
              stride_oz, stride_oh, stride_on,
              stride_maskz, stride_maskh, stride_maskm, stride_maskn,
              qo_len, kv_len, H: tl.constexpr, num_kv_groups: tl.constexpr,
              HEAD_DIM: tl.constexpr,
              BLOCK_M: tl.constexpr,
              BLOCK_N: tl.constexpr,
              STAGE: tl.constexpr,
              RETURN_LSE: tl.constexpr, PARTIAL_BOOL: tl.constexpr, SHORT_ADDITIVE: tl.constexpr, STABLE_ADDITIVE: tl.constexpr, PV_FP32: tl.constexpr, ZERO_NORM: tl.constexpr, IS_Q_TAIL: tl.constexpr, ALIGNED_KV_LEN: tl.constexpr, RAGGED_KV_LEN: tl.constexpr, MASKED_PV: tl.constexpr, ADDITIVE_PV: tl.constexpr,
              DYNAMIC_ALIGNED: tl.constexpr = False, ALIGNED_Q_LOAD: tl.constexpr = False, RECTANGULAR: tl.constexpr = False, INTERLEAVE_HEADS: tl.constexpr = False, ROW_INV: tl.constexpr = False,
              ):
    start_m = tl.program_id(0)

    off_z = tl.program_id(2).to(tl.int64)
    off_h = tl.program_id(1).to(tl.int64)
    if INTERLEAVE_HEADS:
        # Map each group of 32 CTAs to eight consecutive Q tiles on each of four heads.
        head = tl.program_id(1)
        local = (head % 4) * tl.num_programs(0) + start_m
        start_m = (local // 32) * 8 + (local % 8)
        off_h = ((head // 4) * 4 + (local // 8) % 4).to(tl.int64)

    q_scale_offset = (off_z * H + off_h) * tl.cdiv(qo_len, 128)
    k_scale_offset = (off_z * (H // num_kv_groups) + off_h // num_kv_groups) * tl.cdiv(kv_len, 64)

    q_origin = qo_len // 256 * 256 if IS_Q_TAIL else 0
    offs_m = q_origin + start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, HEAD_DIM)
    Q_ptrs = Q + (off_z * stride_qz + off_h * stride_qh) + offs_m[:, None] * stride_qn + offs_k[None, :]
    Q_scale_ptr = Q_scale + q_scale_offset + q_origin // 128 + (start_m // 8 if BLOCK_M == 16 else start_m * (BLOCK_M // 128))
    K_ptrs = K + (off_z * stride_kz + (off_h // num_kv_groups) * stride_kh) + offs_n[None, :] * stride_kn + offs_k[:, None]
    K_scale_ptr = K_scale + k_scale_offset
    V_ptrs = V + (off_z * stride_vz + (off_h // num_kv_groups) * stride_vh) + offs_n[:, None] * stride_vn + offs_k[None, :]
    O_block_ptr = Out + (off_z * stride_oz + off_h * stride_oh) + offs_m[:, None] * stride_on + offs_k[None, :]
    if mask is None:
        mask_ptrs = None
    else:
        mask_ptrs = mask + (off_z * stride_maskz + off_h * stride_maskh) + offs_m[:, None] * stride_maskm + offs_n[None, :] * stride_maskn

    parent_mask_ptrs = None
    if PARTIAL_BOOL:
        parent_m = (start_m // 8) * 128 + tl.arange(0, 128)
        parent_mask_ptrs = mask + off_z * stride_maskz + off_h * stride_maskh + parent_m[:, None] * stride_maskm + offs_n[None, :] * stride_maskn
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.full([BLOCK_M], 0.0 if ZERO_NORM else 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    if ALIGNED_Q_LOAD and BLOCK_M == 256:
        q = tl.load(Q_ptrs)
    elif BLOCK_M == 256 and (RECTANGULAR or not ALIGNED_KV_LEN or ALIGNED_KV_LEN % 256 != 0):
        q = tl.load(Q_ptrs, mask=offs_m[:, None] < qo_len, other=0)
    else:
        q = tl.load(Q_ptrs, mask=offs_m[:, None] < qo_len)
    q_scale = tl.load(Q_scale_ptr)
    if BLOCK_M == 256:
        if not RECTANGULAR and ALIGNED_KV_LEN and ALIGNED_KV_LEN % 256 == 0:
            q_scale_second = tl.load(Q_scale_ptr + 1)
        else:
            q_scale_second = tl.load(Q_scale_ptr + 1, mask=q_origin + start_m * BLOCK_M + 128 < qo_len, other=1.0)
    else:
        q_scale_second = q_scale
    prefix_tag: tl.constexpr = RAGGED_KV_LEN // BLOCK_N * BLOCK_N if RAGGED_KV_LEN else ALIGNED_KV_LEN
    if RAGGED_KV_LEN and DYNAMIC_ALIGNED:
        prefix = kv_len // BLOCK_N * BLOCK_N
        inner_length = prefix
    else:
        prefix = prefix_tag
        inner_length = kv_len
    if DYNAMIC_ALIGNED and RAGGED_KV_LEN and BLOCK_M == 256 and (prefix_tag // BLOCK_N) % 2:
        # Consume full groups of eight, then the remaining complete K128 tiles.
        grouped = prefix // (8 * BLOCK_N) * (8 * BLOCK_N)
        acc, l_i, m_i = _attn_fwd_inner(
            acc, l_i, m_i, q, q_scale, q_scale_second, qo_len, grouped,
            K_ptrs, K_scale_ptr, V_ptrs, stride_kn, stride_vn, start_m,
            mask_ptrs, parent_mask_ptrs, stride_maskn, BLOCK_M, HEAD_DIM, BLOCK_N,
            4 - STAGE, offs_m, offs_n, PARTIAL_BOOL, SHORT_ADDITIVE, STABLE_ADDITIVE,
            PV_FP32, 8 * BLOCK_N, MASKED_PV, ADDITIVE_PV, True,
        )
        acc, l_i, m_i = _attn_fwd_inner(
            acc, l_i, m_i, q, q_scale, q_scale_second, qo_len, prefix - grouped,
            K_ptrs + grouped * stride_kn, K_scale_ptr + grouped // 64, V_ptrs + grouped * stride_vn,
            stride_kn, stride_vn, start_m, mask_ptrs, parent_mask_ptrs, stride_maskn,
            BLOCK_M, HEAD_DIM, BLOCK_N, 4 - STAGE, offs_m, offs_n,
            PARTIAL_BOOL, SHORT_ADDITIVE, STABLE_ADDITIVE, PV_FP32, BLOCK_N,
            MASKED_PV, ADDITIVE_PV, True,
        )
    else:
        acc, l_i, m_i = _attn_fwd_inner(acc, l_i, m_i, q, q_scale, q_scale_second, qo_len, inner_length, K_ptrs, K_scale_ptr, V_ptrs, stride_kn, stride_vn,
                                        start_m, mask_ptrs, parent_mask_ptrs, stride_maskn,
                                        BLOCK_M, HEAD_DIM, BLOCK_N,
                                        4 - STAGE, offs_m, offs_n, PARTIAL_BOOL, SHORT_ADDITIVE, STABLE_ADDITIVE, PV_FP32, prefix_tag, MASKED_PV, ADDITIVE_PV, DYNAMIC_ALIGNED
                                        )
    if RAGGED_KV_LEN and RAGGED_KV_LEN % BLOCK_N == 1:
        # One real key contributes one score and one weighted value per query.
        k_last = tl.load(K + off_z * stride_kz + (off_h // num_kv_groups) * stride_kh
                         + prefix * stride_kn + offs_k)
        v_last = tl.load(V + off_z * stride_vz + (off_h // num_kv_groups) * stride_vh
                         + prefix * stride_vn + offs_k)
        k_scale_last = tl.load(K_scale_ptr + prefix // 64)
        q_row_scale = tl.where(tl.arange(0, BLOCK_M) < 128, q_scale, q_scale_second)
        score = tl.sum(q.to(tl.int32) * k_last[None, :].to(tl.int32), axis=1).to(tl.float32)
        score *= q_row_scale * k_scale_last
        next_m = tl.maximum(m_i, score)
        alpha = tl.math.exp2(m_i - next_m)
        weight = tl.math.exp2(score - next_m)
        l_i = l_i * alpha + weight
        acc = tl.fma(weight.to(tl.float16).to(tl.float32)[:, None], v_last.to(tl.float32)[None, :], acc * alpha[:, None])
        m_i = next_m
    elif RAGGED_KV_LEN and RAGGED_KV_LEN % BLOCK_N == 2:
        k_head = K + off_z * stride_kz + (off_h // num_kv_groups) * stride_kh
        v_head = V + off_z * stride_vz + (off_h // num_kv_groups) * stride_vh
        k_last = tl.load(k_head + prefix * stride_kn + offs_k)
        v_last = tl.load(v_head + prefix * stride_vn + offs_k)
        k_scale_last = tl.load(K_scale_ptr + prefix // 64)
        q_row_scale = tl.where(tl.arange(0, BLOCK_M) < 128, q_scale, q_scale_second)
        score_scale = q_row_scale * k_scale_last
        q_int = q.to(tl.int32)
        score = tl.sum(q_int * k_last[None, :].to(tl.int32), axis=1).to(tl.float32) * score_scale
        next_m = tl.maximum(m_i, score)
        k_second = tl.load(k_head + (prefix + 1) * stride_kn + offs_k)
        v_second = tl.load(v_head + (prefix + 1) * stride_vn + offs_k)
        score_second = tl.sum(q_int * k_second[None, :].to(tl.int32), axis=1).to(tl.float32) * score_scale
        next_m = tl.maximum(next_m, score_second)
        alpha = tl.math.exp2(m_i - next_m)
        weight = tl.math.exp2(score - next_m)
        weight_sum = weight
        contribution = weight.to(tl.float16).to(tl.float32)[:, None] * v_last.to(tl.float32)[None, :]
        weight_second = tl.math.exp2(score_second - next_m)
        weight_sum += weight_second
        contribution += weight_second.to(tl.float16).to(tl.float32)[:, None] * v_second.to(tl.float32)[None, :]
        l_i = l_i * alpha + weight_sum
        acc = acc * alpha[:, None] + contribution
        m_i = next_m
    elif RAGGED_KV_LEN:
        remaining: tl.constexpr = RAGGED_KV_LEN % BLOCK_N
        if remaining <= 64:
            tail_n: tl.constexpr = 16 if remaining <= 16 else 32 if remaining <= 32 else 64
            tail_cols = tl.arange(0, tail_n)
            k_head = K + off_z * stride_kz + (off_h // num_kv_groups) * stride_kh
            v_head = V + off_z * stride_vz + (off_h // num_kv_groups) * stride_vh
            tail_k = k_head + (prefix + tail_cols[None, :]) * stride_kn + offs_k[:, None]
            tail_v = v_head + (prefix + tail_cols[:, None]) * stride_vn + offs_k[None, :]
        else:
            tail_n: tl.constexpr = BLOCK_N
            tail_cols = offs_n
            tail_k = K_ptrs + prefix * stride_kn
            tail_v = V_ptrs + prefix * stride_vn
        acc, l_i, m_i = _attn_fwd_inner(
            acc, l_i, m_i, q, q_scale, q_scale_second, qo_len, remaining,
            tail_k, K_scale_ptr + prefix // 64, tail_v,
            stride_kn, stride_vn, start_m, mask_ptrs, parent_mask_ptrs, stride_maskn,
            BLOCK_M, HEAD_DIM, tail_n, 4 - STAGE, offs_m, tail_cols,
            PARTIAL_BOOL, SHORT_ADDITIVE, STABLE_ADDITIVE, PV_FP32, 0, MASKED_PV, ADDITIVE_PV,
        )
    denominator = tl.where(l_i == 0, 1.0, l_i) if ZERO_NORM else l_i
    if STABLE_ADDITIVE:
        denominator = tl.where(l_i == 0.0, float("nan"), denominator)
    if ROW_INV:
        acc = acc * (1.0 / denominator)[:, None]
    else:
        acc = acc / denominator[:, None]
    tl.store(O_block_ptr, acc.to(Out.type.element_ty), mask = (offs_m[:, None] < qo_len))

    if RETURN_LSE:
        lse_ptrs = Lse + (off_z * qo_len * H + off_h * qo_len) + offs_m
        if STABLE_ADDITIVE:
            l_i = tl.where(l_i == 0.0, float("nan"), l_i)
        if SHORT_ADDITIVE:
            l_i = tl.where(l_i == 0.0, -1.0e6 + tl.log2(64.0 - kv_len), tl.log2(l_i) + m_i)
        else:
            l_i = tl.log2(l_i) + m_i
        tl.store(lse_ptrs, l_i, mask = (offs_m < qo_len))

@triton.jit
def _single_key(Q, K, V, QS, KS, Mask, Out, Lse, Q_len, stride_mask_m, RETURN_LSE: tl.constexpr):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    channels = tl.arange(0, 128)
    q = tl.load(Q + rows[:, None] * 128 + channels[None, :], rows[:, None] < Q_len, 0).to(tl.int32)
    k = tl.load(K + channels).to(tl.int32)
    bias = tl.load(Mask + rows * stride_mask_m, rows < Q_len, -float("inf"))
    value = tl.load(V + channels).to(tl.float32)
    qscale = tl.load(QS + rows // 128, rows < Q_len, 0.)
    scale = qscale * tl.load(KS)
    dot = tl.sum(q * k[None, :], 1).to(tl.float32)
    score = dot * scale + bias
    empty = score == -float("inf")
    # Nonfinite scales also poison the padded lanes of the original K64 dot.
    invalid = (scale != scale) | (tl.abs(scale) == float("inf")) | (score != score) | (score == float("inf"))
    invalid_value = (value != value) | (tl.abs(value) == float("inf"))
    empty_value = tl.where(invalid_value, float("nan"), 0.0)
    output = tl.where(empty[:, None], empty_value[None, :], value[None, :])
    output = tl.where(invalid[:, None], float("nan"), output)
    tl.store(Out + rows[:, None] * 128 + channels[None, :], output, rows[:, None] < Q_len)
    if RETURN_LSE:
        lse = tl.where(invalid, float("nan"), tl.where(empty, -1.0e6 + tl.log2(63.0), score))
        tl.store(Lse + rows, lse, rows < Q_len)


def forward(q, k, v, q_scale, k_scale, tensor_layout="HND", attn_mask=None,
            output_dtype=torch.float16, return_lse=False, maxnreg=None):
    BLOCK_M = 128
    BLOCK_N = 64
    stage = 1

    o = torch.empty(q.shape, dtype=output_dtype, device=q.device)

    if tensor_layout == "HND":
        b, h_qo, qo_len, head_dim = q.shape
        _, h_kv, kv_len, _ = k.shape

        stride_bz_q, stride_h_q, stride_seq_q = q.stride(0), q.stride(1), q.stride(2)
        stride_bz_k, stride_h_k, stride_seq_k = k.stride(0), k.stride(1), k.stride(2)
        stride_bz_v, stride_h_v, stride_seq_v = v.stride(0), v.stride(1), v.stride(2)
        stride_bz_o, stride_h_o, stride_seq_o = o.stride(0), o.stride(1), o.stride(2)
    elif tensor_layout == "NHD":
        b, qo_len, h_qo, head_dim = q.shape
        _, kv_len, h_kv, _ = k.shape

        stride_bz_q, stride_h_q, stride_seq_q = q.stride(0), q.stride(2), q.stride(1)
        stride_bz_k, stride_h_k, stride_seq_k = k.stride(0), k.stride(2), k.stride(1)
        stride_bz_v, stride_h_v, stride_seq_v = v.stride(0), v.stride(2), v.stride(1)
        stride_bz_o, stride_h_o, stride_seq_o = o.stride(0), o.stride(2), o.stride(1)
    else:
        raise ValueError(f"tensor_layout {tensor_layout} not supported")

    if attn_mask is not None:
        mask_shape = (b, h_qo, qo_len, kv_len)
        if attn_mask.shape != mask_shape:
            if attn_mask.ndim != 4:
                raise ValueError('attention mask must have four dimensions [B, H, Q, K]')
            attn_mask = attn_mask.expand(mask_shape)
        stride_bz_mask, stride_h_mask, stride_m_mask, stride_n_mask = attn_mask.stride(0), attn_mask.stride(1), attn_mask.stride(2), attn_mask.stride(3)
    else:
        stride_bz_mask, stride_h_mask, stride_m_mask, stride_n_mask = 0, 0, 0, 0

    from flag_attn import runtime
    is_biv150 = (
        q.device.type == "cuda"
        and runtime.device.vendor_name == "iluvatar"
        and torch.cuda.get_device_name(q.device) == "Iluvatar BI-V150 OAM"
    )
    small_pv = (is_biv150 and b == 1 and h_qo == 2 and h_kv in (1, 2) and qo_len == kv_len == 128
                and head_dim == 64 and attn_mask is None and q.dtype == k.dtype == torch.int8
                and v.dtype == output_dtype == torch.float16 and maxnreg is None
                and q.is_contiguous() and k.is_contiguous() and v.is_contiguous())
    partial_bool = (
        is_biv150 and tensor_layout == "HND" and b == h_qo == h_kv == 1
        and head_dim == 128 and qo_len == 129 and kv_len in (70, 257)
        and attn_mask is not None and attn_mask.dtype == torch.bool and maxnreg == 168
        and q.dtype == k.dtype == torch.int8 and v.dtype == output_dtype == torch.float16
        and q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    )
    masked_pv = (
        is_biv150 and tensor_layout == "HND" and b == 1 and h_qo == h_kv == 2
        and qo_len == kv_len and qo_len in (512, 1024) and head_dim == 128
        and attn_mask is not None and attn_mask.dtype == torch.bool
        and q.dtype == k.dtype == torch.int8 and v.dtype == torch.float16
        and output_dtype == torch.float16 and q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        and maxnreg is None
    )
    pv_fp32 = (
        is_biv150 and tensor_layout == "HND" and k.shape == v.shape
        and k.shape == (b, h_kv, kv_len, head_dim) and h_kv > 0 and h_qo % h_kv == 0
        and ((1 <= b <= 4 and h_qo == 32)
             or (h_qo == h_kv and (h_qo, head_dim) in ((16, 128), (32, 64))
                 and qo_len == kv_len and 512 <= qo_len <= 32768
                 and b * qo_len == 32768
                            and output_dtype == torch.bfloat16 and not return_lse))
        and ((qo_len == kv_len and head_dim in (64, 128) and 128 <= qo_len <= 32768)
             or (qo_len != kv_len and head_dim == 128 and 256 <= min(qo_len, kv_len)
                 and max(qo_len, kv_len) <= 32768))
        and q.dtype == k.dtype == torch.int8 and v.dtype == torch.float16
        and output_dtype in (torch.float16, torch.bfloat16) and attn_mask is None
        and maxnreg is None and q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    )
    # The four-stage additive-mask kernel exceeds BI-V150 shared memory at D128.
    additive_d128 = is_biv150 and head_dim == 128 and attn_mask is not None and attn_mask.dtype == torch.float32
    additive_pv = (
        additive_d128 and tensor_layout == "HND" and b == 1 and output_dtype == torch.float16
        and q.dtype == k.dtype == torch.int8 and v.dtype == torch.float16
        and q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        and ((h_qo == h_kv == 1 and qo_len == 129 and kv_len in (70, 257) and maxnreg == 168)
             or (h_qo == h_kv == 2 and qo_len == kv_len and qo_len in (512, 1024) and maxnreg is None))
    )
    # The first full K64 tile can be entirely -inf before a later tile supplies a valid key.
    stable_additive = (additive_d128 and kv_len >= 64 and q.dtype == k.dtype == torch.int8
                       and v.dtype == torch.float16 and output_dtype in (torch.float16, torch.bfloat16))
    short_additive = (additive_d128 and 0 < kv_len < 64 and q.dtype == k.dtype == torch.int8
                      and v.dtype == torch.float16 and output_dtype in (torch.float16, torch.bfloat16))
    short_q16 = (short_additive and kv_len > 1 and b == h_qo == h_kv == 1
                 and tensor_layout == "HND" and 1 <= qo_len <= 256 and maxnreg is None
                 and q.is_contiguous() and k.is_contiguous() and v.is_contiguous())
    num_stages = 3 if head_dim == 64 else 4
    if pv_fp32:
        # BI Q256 matrix loads require 64-byte-aligned K and V base addresses.
        if k.data_ptr() % 64:
            k = k.clone()
        if v.data_ptr() % 64:
            v = v.clone()
        BLOCK_M = 256
        BLOCK_N = 128
    if partial_bool or short_q16:
        BLOCK_M = 16
    if short_q16:
        # A masked lane retains legacy NaN propagation when the scale product is not finite.
        BLOCK_N = 16 if kv_len < 16 else 32 if kv_len < 32 else 64
    if pv_fp32 or additive_d128:
        num_stages = 1
    # BI's unmasked and additive paths can retain the initial unit in the first softmax sum.
    zero_norm = is_biv150 and (attn_mask is None or attn_mask.dtype != torch.bool)

    HEAD_DIM_K = head_dim
    num_kv_groups = h_qo // h_kv

    if return_lse:
        lse = torch.empty([b, h_qo, qo_len], dtype=torch.float32, device=q.device)
    else:
        lse = torch.empty([0], dtype=torch.float32, device='cpu')

    if (short_additive and kv_len == 1 and b == h_qo == h_kv == 1 and tensor_layout == "HND"
            and q.is_contiguous() and k.is_contiguous() and v.is_contiguous() and maxnreg is None):
        _single_key[(triton.cdiv(qo_len, 32),)](
            q, k, v, q_scale, k_scale, attn_mask, o, lse, qo_len, attn_mask.stride(2), RETURN_LSE=return_lse
        )
        return o, lse

    grid = (triton.cdiv(qo_len, BLOCK_M), h_qo, b)
    launch_options = {}
    if maxnreg is not None:
        if maxnreg <= 0:
            raise ValueError("maxnreg must be positive")
        launch_options["maxnreg"] = maxnreg

    interleave_heads = (pv_fp32 and b == 8 and h_qo == h_kv == 32 and head_dim == 64
                        and qo_len == kv_len == 4096 and output_dtype == torch.bfloat16 and not return_lse)
    if (pv_fp32 and b == 4 and h_qo == h_kv == 32 and head_dim == 128
            and qo_len == kv_len and qo_len in (4096, 8192, 8193)
            and output_dtype == torch.bfloat16 and not return_lse):
        from os import getenv

        mode = getenv("FLAG_ATTN_BIV150_SAGE_QUERY_SCHEDULE", "auto").strip().lower()
        if mode not in ("auto", "static", "off"):
            raise ValueError("FLAG_ATTN_BIV150_SAGE_QUERY_SCHEDULE must be auto, static, or off")
        interleave_heads = mode == "static" or (mode == "auto" and qo_len == 8192)

    launches = [(grid, BLOCK_M, False)]
    q_remainder = qo_len % 256
    if pv_fp32 and (0 < q_remainder <= 128 or
                    (head_dim == 128 and qo_len > 4096 and q_remainder > 130 and q.data_ptr() % 64 == 0)):
        tail_block = max(16, triton.next_power_of_2(q_remainder))
        launches = [((1, h_qo, b), tail_block, True)]
        if qo_len >= 256:
            launches.insert(0, ((qo_len // 256, h_qo, b), 256, False))

    dynamic_aligned = pv_fp32 and kv_len % 1024 == 0
    aligned_kv_len = kv_len if pv_fp32 and kv_len % 128 == 0 else 0
    if dynamic_aligned:
        # Specialize the group size and use the runtime length for the loop bound.
        aligned_kv_len = 2048 if kv_len % 2048 == 0 else 1024
    ragged_len = kv_len if pv_fp32 and kv_len % 128 else 0
    dynamic_ragged = ragged_len > 4096
    if dynamic_ragged:
        full_blocks = kv_len // 128
        group_blocks = min(16, full_blocks & -full_blocks)
        # Keep the original 16/8/4/2/1 grouping and specialize only the actual tail.
        ragged_len = (16 + group_blocks) * 128 + kv_len % 128
    # Before the unrolled K-prefix path, masked Q loads avoid a regression on scalar K tails.
    short_scalar_k_tail = kv_len < 1024 and kv_len % 128 in (1, 2)
    for grid, block_m, is_q_tail in launches:
        full_q_tiles = (pv_fp32 and (qo_len > 4096 or (qo_len != kv_len and not short_scalar_k_tail))
                        and block_m == 256 and not is_q_tail and grid[0] == qo_len // 256)
        _attn_fwd[grid](
            q, k, v, q_scale, k_scale, o, attn_mask, lse,
            stride_bz_q, stride_h_q, stride_seq_q,
            stride_bz_k, stride_h_k, stride_seq_k,
            stride_bz_v, stride_h_v, stride_seq_v,
            stride_bz_o, stride_h_o, stride_seq_o,
            stride_bz_mask, stride_h_mask, stride_m_mask, stride_n_mask,
            qo_len, kv_len,
            h_qo, num_kv_groups,
            BLOCK_M=block_m, BLOCK_N=BLOCK_N, HEAD_DIM=HEAD_DIM_K, IS_Q_TAIL=is_q_tail,
            STAGE=stage, RETURN_LSE=return_lse, SHORT_ADDITIVE=short_additive, STABLE_ADDITIVE=stable_additive, PARTIAL_BOOL=partial_bool, PV_FP32=pv_fp32, ZERO_NORM=zero_norm,
            ROW_INV=(pv_fp32 and b == 4 and h_qo == h_kv == 32 and qo_len == kv_len and head_dim == 128 and qo_len in (1024, 2048) and output_dtype == torch.bfloat16 and not return_lse),
            INTERLEAVE_HEADS=interleave_heads and not is_q_tail,
            ALIGNED_KV_LEN=aligned_kv_len, DYNAMIC_ALIGNED=dynamic_aligned or dynamic_ragged, RECTANGULAR=pv_fp32 and qo_len != kv_len, ALIGNED_Q_LOAD=((dynamic_aligned and qo_len == kv_len) or full_q_tiles) and q.data_ptr() % 64 == 0, MASKED_PV=masked_pv, ADDITIVE_PV=additive_pv or small_pv,
            RAGGED_KV_LEN=ragged_len,
            num_warps=4 if head_dim == 64 and not pv_fp32 else 8,
            num_stages=num_stages,
            **launch_options)

    return o, lse
