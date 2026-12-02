# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl


@triton.jit
def _pair_load(packed, cache, page, head, nh, KB: tl.constexpr, KH: tl.constexpr, KN: tl.constexpr, KD: tl.constexpr, V_OFFSET: tl.constexpr):
    kp = tl.make_block_ptr(packed + (page * nh + head) * 16384, (128, 128), (128, 1), (0, 0), (128, 128), (1, 0))
    vp = tl.make_block_ptr(cache + page * KB + head * KH + V_OFFSET * KD, (128, 128), (KN, KD), (0, 0), (128, 128), (1, 0))
    return (
        tl.load(kp, boundary_check=(0, 1), padding_option="zero"),
        tl.load(vp, boundary_check=(0, 1), padding_option="zero"),
    )


@triton.jit
def _pair_load_k(packed, page, head, nh):
    kp = tl.make_block_ptr(packed + (page * nh + head) * 16384, (128, 128), (128, 1), (0, 0), (128, 128), (1, 0))
    return tl.load(kp, boundary_check=(0, 1), padding_option="zero")


@triton.jit
def _pair_load_v(cache, page, head, KB: tl.constexpr, KH: tl.constexpr, KN: tl.constexpr, KD: tl.constexpr, V_OFFSET: tl.constexpr):
    vp = tl.make_block_ptr(cache + page * KB + head * KH + V_OFFSET * KD, (128, 128), (KN, KD), (0, 0), (128, 128), (1, 0))
    return tl.load(vp, boundary_check=(0, 1), padding_option="zero")


@triton.jit
def _pair_step(q, k, v, blk, pos, seq, scale: tl.constexpr, m, l, a):
    dots = tl.dot(q, k)
    start = blk * 128
    offs = start + tl.arange(0, 128)
    last_visible = tl.minimum(pos, seq - 1)
    qk = dots * scale
    if start + 127 > last_visible:
        qk += tl.where(offs[None, :] <= last_visible, 0.0, float("-inf"))
    maximum = tl.maximum(m, tl.max(qk, axis=1))
    p = tl.exp2(qk - maximum[:, None])
    alpha = tl.exp2(m - maximum)
    a = a * alpha[:, None]
    l = l * alpha[:, None] + p
    a += tl.dot(p.to(v.dtype), v)
    return maximum, l, a


@triton.jit
def _pair_store(out, l, a, SH: tl.constexpr, SD: tl.constexpr):
    denom = tl.sum(l, axis=1)
    acc = a * tl.where(denom > 0, 1.0 / denom, 0.0)[:, None]
    ptr = tl.make_block_ptr(out, (8, 128), (SH, SD), (0, 0), (8, 128), (1, 0))
    tl.store(ptr, acc.to(out.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def _pair_page_info(blocks, pages, select, PACKED: tl.constexpr, MAX_REDUCE: tl.constexpr):
    if MAX_REDUCE:
        # Only one lane contains the selected packed word. The final lookahead is unused.
        block = tl.max(tl.where(select, blocks, -2147483648), 0)
    else:
        block = tl.sum(tl.where(select, blocks, 0), 0)
    if PACKED:
        return block & 511, block >> 9
    return block, tl.sum(tl.where(select, pages, 0), 0)


@triton.jit(do_not_specialize_on_alignment=["seq_lens", "prefix_lens"])
def _c200_paired_prefill_direct(
    q_ptr,  # [total_q, num_heads, head_dim]
    kv_cache_ptr,  # main cache: [num_blocks, num_kv_heads, 128, 2*head_dim]
    k_scale_ptr,
    v_scale_ptr,
    t_ptr,  # topk_idx: [num_kv_heads, total_q, topk]
    o_ptr,  # [total_q, num_heads, head_dim]
    block_table_ptr,  # [num_reqs, max_blocks]
    cu_seqlens_q,
    cu_seqblocks_q,
    seq_lens,
    prefix_lens,
    num_kv_heads,
    gqa_group_size: tl.constexpr,
    head_dim: tl.constexpr,
    max_topk: tl.constexpr,
    num_q_loop: tl.constexpr,
    sm_scale: tl.constexpr,
    stride_qn: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kv_blk: tl.constexpr,
    stride_kv_h: tl.constexpr,
    stride_kv_pos: tl.constexpr,
    stride_kv_d: tl.constexpr,
    stride_ks_h: tl.constexpr,
    stride_ks_t: tl.constexpr,
    stride_vs_h: tl.constexpr,
    stride_vs_t: tl.constexpr,
    stride_th: tl.constexpr,
    stride_tn: tl.constexpr,
    stride_tk: tl.constexpr,
    stride_on: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_od: tl.constexpr,
    stride_bt_b: tl.constexpr,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,  # == SPARSE_BLOCK_SIZE (128)
    BLOCK_SIZE_D: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_QH: tl.constexpr,
    USE_FP8: tl.constexpr,  # fp8 KV cache: dequantize K/V to q.dtype on load
    KV_SCALE_MODE: tl.constexpr,  # 0: none, 1: scalar, 2: [kv_head, token]
    partial_ptr=0,
    maximum_ptr=0,
    denom_ptr=0,
    count_ptr=0,
    GROUP_Q: tl.constexpr = 1,
    NUM_GROUPS: tl.constexpr = 1,
    STRIDE_PN: tl.constexpr = 0,
    STRIDE_PH: tl.constexpr = 0,
    STRIDE_PD: tl.constexpr = 0,
    STRIDE_SN: tl.constexpr = 0,
    USE_SHARED_PREFIX: tl.constexpr = False,
    packed_k_ptr=0,
    USE_PACKED_K: tl.constexpr = False,
    EARLY_V_DMA: tl.constexpr = False,
    PRELOAD_PAGE_META: tl.constexpr = False,
    BALANCE_TAIL: tl.constexpr = False,
    PACK_PAGE_IDS: tl.constexpr = False,
    PREMAPPED_IDS: tl.constexpr = False,
    LINEAR_PAIRS: tl.constexpr = False,
    MAX_REDUCE_PAGE_IDS: tl.constexpr = False,
    V_OFFSET: tl.constexpr = 128,
):
    # Each program advances two queries, with a runtime residual page count per query.
    launch_id = tl.program_id(0)
    if LINEAR_PAIRS:
        pair = 2 * launch_id
    else:
        extra = launch_id >= 512
        odd = (launch_id & 1) != 0
        if not ((launch_id < 496) | odd):
            return
        pair = 2 * tl.where(extra, launch_id - 17, launch_id)
    head = tl.program_id(1)
    req = tl.program_id(2)
    begin = tl.load(cu_seqlens_q + req)
    length = tl.load(cu_seqlens_q + req + 1) - begin
    if pair >= length:
        return
    prefix = tl.load(prefix_lens + req)
    seq = tl.load(seq_lens + req)
    scale = sm_scale * 1.4426950409
    off_h = tl.arange(0, 8)
    off_d = tl.arange(0, 128)
    off_page = tl.arange(0, 16)
    ix0 = pair
    ix1 = tl.minimum(pair + 1, length - 1)
    q0p = tl.make_block_ptr(
        q_ptr + (begin + ix0) * stride_qn + head * 8 * stride_qh,
        (8, 128),
        (stride_qh, stride_qd),
        (0, 0),
        (8, 128),
        (1, 0),
    )
    q1p = tl.make_block_ptr(
        q_ptr + (begin + ix1) * stride_qn + head * 8 * stride_qh,
        (8, 128),
        (stride_qh, stride_qd),
        (0, 0),
        (8, 128),
        (1, 0),
    )
    q0 = tl.load(q0p, boundary_check=(0, 1), padding_option="zero")
    q1 = tl.load(q1p, boundary_check=(0, 1), padding_option="zero")
    state0 = (begin + ix0) * STRIDE_SN + head * 8 + off_h
    state1 = (begin + ix1) * STRIDE_SN + head * 8 + off_h
    m0 = tl.load(maximum_ptr + state0)
    m1 = tl.load(maximum_ptr + state1)
    l0 = tl.where(off_d[None, :] == 0, tl.load(denom_ptr + state0)[:, None], 0.0)
    l1 = tl.where(off_d[None, :] == 0, tl.load(denom_ptr + state1)[:, None], 0.0)
    p0 = tl.make_block_ptr(
        partial_ptr + (begin + ix0) * STRIDE_PN + head * 8 * STRIDE_PH,
        (8, 128),
        (STRIDE_PH, STRIDE_PD),
        (0, 0),
        (8, 128),
        (1, 0),
    )
    p1 = tl.make_block_ptr(
        partial_ptr + (begin + ix1) * STRIDE_PN + head * 8 * STRIDE_PH,
        (8, 128),
        (STRIDE_PH, STRIDE_PD),
        (0, 0),
        (8, 128),
        (1, 0),
    )
    a0 = tl.load(p0, boundary_check=(0, 1), padding_option="zero")
    a1 = tl.load(p1, boundary_check=(0, 1), padding_option="zero")
    tab = block_table_ptr + req * stride_bt_b
    ids0 = t_ptr + head * stride_th + (begin + ix0) * stride_tn
    ids1 = t_ptr + head * stride_th + (begin + ix1) * stride_tn
    # Query groups contain 16 rows, so each aligned pair shares the same prefix count.
    shared = tl.load(count_ptr + pair // GROUP_Q)
    n0 = tl.minimum(16, (prefix + ix0 + 128) // 128) - shared
    # The second query can see one extra page when the pair crosses a page boundary.
    n1 = tl.minimum(16, (prefix + ix1 + 128) // 128) - shared
    if PREMAPPED_IDS:
        tl.static_assert(PACK_PAGE_IDS)
        block0 = tl.load(ids0 + off_page * stride_tk)
        block1 = tl.load(ids1 + off_page * stride_tk)
        page0, page1 = block0, block1  # Unused in packed selection.
        first_slot = shared
    else:
        first_slot = 0
        block0 = tl.load(ids0 + (shared + off_page) * stride_tk, mask=off_page < n0, other=0)
        block1 = tl.load(ids1 + (shared + off_page) * stride_tk, mask=off_page < n1, other=0)
        page0 = tl.load(tab + block0, mask=off_page < n0, other=0)
        page1 = tl.load(tab + block1, mask=off_page < n1, other=0)

        if PACK_PAGE_IDS:
            # The low nine bits hold one of at most 512 logical pages.
            block0 = block0 | (page0 << 9)
            block1 = block1 | (page1 << 9)
    select = off_page == first_slot
    b0, g0 = _pair_page_info(block0, page0, select, PACK_PAGE_IDS, MAX_REDUCE_PAGE_IDS)
    b1, g1 = _pair_page_info(block1, page1, select, PACK_PAGE_IDS, MAX_REDUCE_PAGE_IDS)
    for j in range(n1):
        k0, v0 = _pair_load(
            packed_k_ptr, kv_cache_ptr, g0, head, num_kv_heads, stride_kv_blk, stride_kv_h, stride_kv_pos, stride_kv_d, V_OFFSET
        )
        k1 = _pair_load_k(packed_k_ptr, g1, head, num_kv_heads)
        m0, l0, a0 = _pair_step(q0, k0, v0, b0, tl.where(j < n0, prefix + ix0, -1), seq, scale, m0, l0, a0)
        v1 = _pair_load_v(kv_cache_ptr, g1, head, stride_kv_blk, stride_kv_h, stride_kv_pos, stride_kv_d, V_OFFSET)
        select = off_page == first_slot + j + 1
        next_b0, next_g0 = _pair_page_info(block0, page0, select, PACK_PAGE_IDS, MAX_REDUCE_PAGE_IDS)
        next_b1, next_g1 = _pair_page_info(block1, page1, select, PACK_PAGE_IDS, MAX_REDUCE_PAGE_IDS)
        m1, l1, a1 = _pair_step(q1, k1, v1, b1, prefix + ix1, seq, scale, m1, l1, a1)
        b0, b1, g0, g1 = next_b0, next_b1, next_g0, next_g1
    _pair_store(o_ptr + (begin + ix0) * stride_on + head * 8 * stride_oh, l0, a0, stride_oh, stride_od)
    if pair + 1 < length:
        _pair_store(o_ptr + (begin + ix1) * stride_on + head * 8 * stride_oh, l1, a1, stride_oh, stride_od)
