
import triton
import triton.language as tl

@triton.jit
def _pair_load(packed, cache, page, head, nh, KB:tl.constexpr, KH:tl.constexpr, KN:tl.constexpr, KD:tl.constexpr):
    kp = tl.make_block_ptr(packed + (page*nh+head)*16384,
                           (128,128),(128,1),(0,0),(128,128),(1,0))
    vp = tl.make_block_ptr(cache + page*KB + head*KH + 128*KD,
                           (128,128),(KN,KD),(0,0),(128,128),(1,0))
    return (tl.load(kp,boundary_check=(0,1),padding_option="zero"),
            tl.load(vp,boundary_check=(0,1),padding_option="zero"))

@triton.jit
def _pair_load_k(packed, page, head, nh):
    kp = tl.make_block_ptr(packed + (page*nh+head)*16384,
                           (128,128),(128,1),(0,0),(128,128),(1,0))
    return tl.load(kp,boundary_check=(0,1),padding_option="zero")

@triton.jit
def _pair_load_v(cache, page, head, KB:tl.constexpr, KH:tl.constexpr, KN:tl.constexpr, KD:tl.constexpr):
    vp = tl.make_block_ptr(cache + page*KB + head*KH + 128*KD,
                           (128,128),(KN,KD),(0,0),(128,128),(1,0))
    return tl.load(vp,boundary_check=(0,1),padding_option="zero")

@triton.jit
def _pair_step(q,k,v,blk,pos,seq,scale:tl.constexpr,m,l,a):
    dots = tl.dot(q,k)
    start = blk*128
    offs = start + tl.arange(0,128)
    qk = tl.zeros((8,128),tl.float32)
    if start + 128 > pos:
        qk += tl.where(pos >= offs[None,:],0.0,float("-inf"))
    qk += dots * scale
    if start + 128 > seq:
        qk += tl.where(offs[None,:] < seq,0.0,float("-inf"))
    maximum = tl.maximum(m,tl.max(qk,axis=1))
    p = tl.exp2(qk - maximum[:,None])
    alpha = tl.exp2(m-maximum)
    a = a * alpha[:,None]
    l = l * alpha[:,None] + p
    a += tl.dot(p.to(v.dtype),v)
    return maximum,l,a

@triton.jit
def _pair_store(out,l,a,SH:tl.constexpr,SD:tl.constexpr):
    denom = tl.sum(l,axis=1)
    acc = a * tl.where(denom > 0,1.0/denom,0.0)[:,None]
    ptr = tl.make_block_ptr(out,(8,128),(SH,SD),(0,0),(8,128),(1,0))
    tl.store(ptr,acc.to(out.dtype.element_ty),boundary_check=(0,1))

@triton.jit(do_not_specialize_on_alignment=["seq_lens", "prefix_lens"])
def _paired_direct(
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
    MAX_STATE_COLUMN: tl.constexpr = False,
):

    # Specialization for one request, 13 residual pages, D128 and GQA8.
    pair = 2 * tl.program_id(0)
    head = tl.program_id(1)
    req = tl.program_id(2)
    begin = tl.load(cu_seqlens_q + req)
    prefix = tl.load(prefix_lens + req)
    seq = tl.load(seq_lens + req)
    scale = sm_scale * 1.4426950409
    off_h = tl.arange(0, 8)
    off_d = tl.arange(0, 128)
    off_page = tl.arange(0, 16)
    ix0 = pair
    ix1 = pair + 1
    q0p = tl.make_block_ptr(q_ptr + (begin + ix0)*stride_qn + head*8*stride_qh,
                            (8,128), (stride_qh,stride_qd), (0,0), (8,128), (1,0))
    q1p = tl.make_block_ptr(q_ptr + (begin + ix1)*stride_qn + head*8*stride_qh,
                            (8,128), (stride_qh,stride_qd), (0,0), (8,128), (1,0))
    q0 = tl.load(q0p, boundary_check=(0,1), padding_option="zero")
    q1 = tl.load(q1p, boundary_check=(0,1), padding_option="zero")
    state0 = (begin+ix0)*STRIDE_SN + head*8 + off_h
    state1 = (begin+ix1)*STRIDE_SN + head*8 + off_h
    m0 = tl.load(maximum_ptr + state0)
    m1 = tl.load(maximum_ptr + state1)
    l0 = tl.where(off_d[None,:] == 0, tl.load(denom_ptr + state0)[:,None], 0.0)
    l1 = tl.where(off_d[None,:] == 0, tl.load(denom_ptr + state1)[:,None], 0.0)
    p0 = tl.make_block_ptr(partial_ptr + (begin+ix0)*STRIDE_PN + head*8*STRIDE_PH,
                           (8,128), (STRIDE_PH,STRIDE_PD), (0,0), (8,128), (1,0))
    p1 = tl.make_block_ptr(partial_ptr + (begin+ix1)*STRIDE_PN + head*8*STRIDE_PH,
                           (8,128), (STRIDE_PH,STRIDE_PD), (0,0), (8,128), (1,0))
    a0 = tl.load(p0, boundary_check=(0,1), padding_option="zero")
    a1 = tl.load(p1, boundary_check=(0,1), padding_option="zero")
    tab = block_table_ptr + req*stride_bt_b
    ids0 = t_ptr + head*stride_th + (begin+ix0)*stride_tn
    ids1 = t_ptr + head*stride_th + (begin+ix1)*stride_tn
    block0 = tl.load(ids0 + (3+off_page)*stride_tk, mask=off_page < 13, other=0)
    block1 = tl.load(ids1 + (3+off_page)*stride_tk, mask=off_page < 13, other=0)
    page0 = tl.load(tab + block0, mask=off_page < 13, other=0)
    page1 = tl.load(tab + block1, mask=off_page < 13, other=0)

    for j in range(13):
        select = off_page == j
        b0 = tl.sum(tl.where(select,block0,0),0)
        b1 = tl.sum(tl.where(select,block1,0),0)
        g0 = tl.sum(tl.where(select,page0,0),0)
        g1 = tl.sum(tl.where(select,page1,0),0)
        k0,v0 = _pair_load(packed_k_ptr,kv_cache_ptr,g0,head,num_kv_heads,
                           stride_kv_blk,stride_kv_h,stride_kv_pos,stride_kv_d)
        if MAX_STATE_COLUMN == 2 or MAX_STATE_COLUMN == 3:
            k1 = _pair_load_k(packed_k_ptr,g1,head,num_kv_heads)
        if MAX_STATE_COLUMN == 1:
            k1,v1 = _pair_load(packed_k_ptr,kv_cache_ptr,g1,head,num_kv_heads,
                               stride_kv_blk,stride_kv_h,stride_kv_pos,stride_kv_d)
        m0,l0,a0 = _pair_step(q0,k0,v0,b0,prefix+ix0,seq,scale,m0,l0,a0)
        if MAX_STATE_COLUMN == 2 or MAX_STATE_COLUMN == 3:
            v1 = _pair_load_v(kv_cache_ptr,g1,head,stride_kv_blk,stride_kv_h,stride_kv_pos,stride_kv_d)
        if MAX_STATE_COLUMN == 0:
            k1,v1 = _pair_load(packed_k_ptr,kv_cache_ptr,g1,head,num_kv_heads,
                               stride_kv_blk,stride_kv_h,stride_kv_pos,stride_kv_d)
        m1,l1,a1 = _pair_step(q1,k1,v1,b1,prefix+ix1,seq,scale,m1,l1,a1)
    _pair_store(o_ptr + (begin+ix0)*stride_on + head*8*stride_oh,l0,a0,stride_oh,stride_od)
    _pair_store(o_ptr + (begin+ix1)*stride_on + head*8*stride_oh,l1,a1,stride_oh,stride_od)
@triton.jit(do_not_specialize_on_alignment=["seq_lens", "prefix_lens"])
def _single_direct(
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
    MAX_STATE_COLUMN: tl.constexpr = False,
):

    # Specialization for one request, 13 residual pages, D128 and GQA8.
    pair = tl.program_id(0)
    head = tl.program_id(1)
    req = tl.program_id(2)
    begin = tl.load(cu_seqlens_q + req)
    prefix = tl.load(prefix_lens + req)
    seq = tl.load(seq_lens + req)
    scale = sm_scale * 1.4426950409
    off_h = tl.arange(0, 8)
    off_d = tl.arange(0, 128)
    off_page = tl.arange(0, 16)
    ix0 = pair
    q0p = tl.make_block_ptr(q_ptr + (begin + ix0)*stride_qn + head*8*stride_qh,
                            (8,128), (stride_qh,stride_qd), (0,0), (8,128), (1,0))
    q0 = tl.load(q0p, boundary_check=(0,1), padding_option="zero")
    state0 = (begin+ix0)*STRIDE_SN + head*8 + off_h
    m0 = tl.load(maximum_ptr + state0)
    l0 = tl.where(off_d[None,:] == 0, tl.load(denom_ptr + state0)[:,None], 0.0)
    p0 = tl.make_block_ptr(partial_ptr + (begin+ix0)*STRIDE_PN + head*8*STRIDE_PH,
                           (8,128), (STRIDE_PH,STRIDE_PD), (0,0), (8,128), (1,0))
    a0 = tl.load(p0, boundary_check=(0,1), padding_option="zero")
    tab = block_table_ptr + req*stride_bt_b
    ids0 = t_ptr + head*stride_th + (begin+ix0)*stride_tn
    block0 = tl.load(ids0 + (3+off_page)*stride_tk, mask=off_page < 13, other=0)
    page0 = tl.load(tab + block0, mask=off_page < 13, other=0)

    for j in range(13):
        select = off_page == j
        b0 = tl.sum(tl.where(select,block0,0),0)
        g0 = tl.sum(tl.where(select,page0,0),0)
        k0,v0 = _pair_load(packed_k_ptr,kv_cache_ptr,g0,head,num_kv_heads,
                           stride_kv_blk,stride_kv_h,stride_kv_pos,stride_kv_d)
        m0,l0,a0 = _pair_step(q0,k0,v0,b0,prefix+ix0,seq,scale,m0,l0,a0)
    _pair_store(o_ptr + (begin+ix0)*stride_on + head*8*stride_oh,l0,a0,stride_oh,stride_od)


@triton.jit(do_not_specialize_on_alignment=["seq_lens", "prefix_lens"])
def _ahead_alpha_vector_direct(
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
    MAX_STATE_COLUMN: tl.constexpr = False,
):

    # Specialization for one request, 13 residual pages, D128 and GQA8.
    pair = 2 * tl.program_id(0)
    head = tl.program_id(1)
    req = tl.program_id(2)
    begin = tl.load(cu_seqlens_q + req)
    prefix = tl.load(prefix_lens + req)
    seq = tl.load(seq_lens + req)
    scale = sm_scale * 1.4426950409
    off_h = tl.arange(0, 8)
    off_d = tl.arange(0, 128)
    off_page = tl.arange(0, 16)
    ix0 = pair
    ix1 = pair + 1
    q0p = tl.make_block_ptr(q_ptr + (begin + ix0)*stride_qn + head*8*stride_qh,
                            (8,128), (stride_qh,stride_qd), (0,0), (8,128), (1,0))
    q1p = tl.make_block_ptr(q_ptr + (begin + ix1)*stride_qn + head*8*stride_qh,
                            (8,128), (stride_qh,stride_qd), (0,0), (8,128), (1,0))
    q0 = tl.load(q0p, boundary_check=(0,1), padding_option="zero")
    q1 = tl.load(q1p, boundary_check=(0,1), padding_option="zero")
    state0 = (begin+ix0)*STRIDE_SN + head*8 + off_h
    state1 = (begin+ix1)*STRIDE_SN + head*8 + off_h
    m0 = tl.load(maximum_ptr + state0)
    m1 = tl.load(maximum_ptr + state1)
    l0 = tl.where(off_d[None,:] == 0, tl.load(denom_ptr + state0)[:,None], 0.0)
    l1 = tl.where(off_d[None,:] == 0, tl.load(denom_ptr + state1)[:,None], 0.0)
    p0 = tl.make_block_ptr(partial_ptr + (begin+ix0)*STRIDE_PN + head*8*STRIDE_PH,
                           (8,128), (STRIDE_PH,STRIDE_PD), (0,0), (8,128), (1,0))
    p1 = tl.make_block_ptr(partial_ptr + (begin+ix1)*STRIDE_PN + head*8*STRIDE_PH,
                           (8,128), (STRIDE_PH,STRIDE_PD), (0,0), (8,128), (1,0))
    a0 = tl.load(p0, boundary_check=(0,1), padding_option="zero")
    a1 = tl.load(p1, boundary_check=(0,1), padding_option="zero")
    tab = block_table_ptr + req*stride_bt_b
    ids0 = t_ptr + head*stride_th + (begin+ix0)*stride_tn
    ids1 = t_ptr + head*stride_th + (begin+ix1)*stride_tn
    block0 = tl.load(ids0 + (3+off_page)*stride_tk, mask=off_page < 13, other=0)
    block1 = tl.load(ids1 + (3+off_page)*stride_tk, mask=off_page < 13, other=0)
    page0 = tl.load(tab + block0, mask=off_page < 13, other=0)
    page1 = tl.load(tab + block1, mask=off_page < 13, other=0)

    select = off_page == 0
    b0 = tl.sum(tl.where(select,block0,0),0)
    b1 = tl.sum(tl.where(select,block1,0),0)
    g0 = tl.sum(tl.where(select,page0,0),0)
    g1 = tl.sum(tl.where(select,page1,0),0)
    for j in range(13):
        k0,v0 = _pair_load(packed_k_ptr,kv_cache_ptr,g0,head,num_kv_heads,
                           stride_kv_blk,stride_kv_h,stride_kv_pos,stride_kv_d)
        if MAX_STATE_COLUMN == 2 or MAX_STATE_COLUMN == 3:
            k1 = _pair_load_k(packed_k_ptr,g1,head,num_kv_heads)
        if MAX_STATE_COLUMN == 1:
            k1,v1 = _pair_load(packed_k_ptr,kv_cache_ptr,g1,head,num_kv_heads,
                               stride_kv_blk,stride_kv_h,stride_kv_pos,stride_kv_d)
        m0,l0,a0 = _pair_step(q0,k0,v0,b0,prefix+ix0,seq,scale,m0,l0,a0)
        if MAX_STATE_COLUMN == 2 or MAX_STATE_COLUMN == 3:
            v1 = _pair_load_v(kv_cache_ptr,g1,head,stride_kv_blk,stride_kv_h,stride_kv_pos,stride_kv_d)
        if MAX_STATE_COLUMN == 0:
            k1,v1 = _pair_load(packed_k_ptr,kv_cache_ptr,g1,head,num_kv_heads,
                               stride_kv_blk,stride_kv_h,stride_kv_pos,stride_kv_d)
        select = off_page == j+1
        next_b0 = tl.sum(tl.where(select,block0,0),0)
        next_b1 = tl.sum(tl.where(select,block1,0),0)
        next_g0 = tl.sum(tl.where(select,page0,0),0)
        next_g1 = tl.sum(tl.where(select,page1,0),0)
        m1,l1,a1 = _pair_step(q1,k1,v1,b1,prefix+ix1,seq,scale,m1,l1,a1)
        b0,b1,g0,g1 = next_b0,next_b1,next_g0,next_g1
    _pair_store(o_ptr + (begin+ix0)*stride_on + head*8*stride_oh,l0,a0,stride_oh,stride_od)
    _pair_store(o_ptr + (begin+ix1)*stride_on + head*8*stride_oh,l1,a1,stride_oh,stride_od)


@triton.jit(do_not_specialize_on_alignment=["seq_lens", "prefix_lens"])
def _ahead_alpha_akllir_direct(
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
    MAX_STATE_COLUMN: tl.constexpr = False,
):

    # Specialization for one request, 13 residual pages, D128 and GQA8.
    pair = 2 * tl.program_id(0)
    head = tl.program_id(1)
    req = tl.program_id(2)
    begin = tl.load(cu_seqlens_q + req)
    prefix = tl.load(prefix_lens + req)
    seq = tl.load(seq_lens + req)
    scale = sm_scale * 1.4426950409
    off_h = tl.arange(0, 8)
    off_d = tl.arange(0, 128)
    off_page = tl.arange(0, 16)
    ix0 = pair
    ix1 = pair + 1
    q0p = tl.make_block_ptr(q_ptr + (begin + ix0)*stride_qn + head*8*stride_qh,
                            (8,128), (stride_qh,stride_qd), (0,0), (8,128), (1,0))
    q1p = tl.make_block_ptr(q_ptr + (begin + ix1)*stride_qn + head*8*stride_qh,
                            (8,128), (stride_qh,stride_qd), (0,0), (8,128), (1,0))
    q0 = tl.load(q0p, boundary_check=(0,1), padding_option="zero")
    q1 = tl.load(q1p, boundary_check=(0,1), padding_option="zero")
    state0 = (begin+ix0)*STRIDE_SN + head*8 + off_h
    state1 = (begin+ix1)*STRIDE_SN + head*8 + off_h
    m0 = tl.load(maximum_ptr + state0)
    m1 = tl.load(maximum_ptr + state1)
    l0 = tl.where(off_d[None,:] == 0, tl.load(denom_ptr + state0)[:,None], 0.0)
    l1 = tl.where(off_d[None,:] == 0, tl.load(denom_ptr + state1)[:,None], 0.0)
    p0 = tl.make_block_ptr(partial_ptr + (begin+ix0)*STRIDE_PN + head*8*STRIDE_PH,
                           (8,128), (STRIDE_PH,STRIDE_PD), (0,0), (8,128), (1,0))
    p1 = tl.make_block_ptr(partial_ptr + (begin+ix1)*STRIDE_PN + head*8*STRIDE_PH,
                           (8,128), (STRIDE_PH,STRIDE_PD), (0,0), (8,128), (1,0))
    a0 = tl.load(p0, boundary_check=(0,1), padding_option="zero")
    a1 = tl.load(p1, boundary_check=(0,1), padding_option="zero")
    tab = block_table_ptr + req*stride_bt_b
    ids0 = t_ptr + head*stride_th + (begin+ix0)*stride_tn
    ids1 = t_ptr + head*stride_th + (begin+ix1)*stride_tn
    block0 = tl.load(ids0 + (3+off_page)*stride_tk, mask=off_page < 13, other=0)
    block1 = tl.load(ids1 + (3+off_page)*stride_tk, mask=off_page < 13, other=0)
    page0 = tl.load(tab + block0, mask=off_page < 13, other=0)
    page1 = tl.load(tab + block1, mask=off_page < 13, other=0)

    select = off_page == 0
    b0 = tl.sum(tl.where(select,block0,0),0)
    b1 = tl.sum(tl.where(select,block1,0),0)
    g0 = tl.sum(tl.where(select,page0,0),0)
    g1 = tl.sum(tl.where(select,page1,0),0)
    for j in range(13):
        k0,v0 = _pair_load(packed_k_ptr,kv_cache_ptr,g0,head,num_kv_heads,
                           stride_kv_blk,stride_kv_h,stride_kv_pos,stride_kv_d)
        if MAX_STATE_COLUMN == 2 or MAX_STATE_COLUMN == 3:
            k1 = _pair_load_k(packed_k_ptr,g1,head,num_kv_heads)
        if MAX_STATE_COLUMN == 1:
            k1,v1 = _pair_load(packed_k_ptr,kv_cache_ptr,g1,head,num_kv_heads,
                               stride_kv_blk,stride_kv_h,stride_kv_pos,stride_kv_d)
        m0,l0,a0 = _pair_step(q0,k0,v0,b0,prefix+ix0,seq,scale,m0,l0,a0)
        if MAX_STATE_COLUMN == 2 or MAX_STATE_COLUMN == 3:
            v1 = _pair_load_v(kv_cache_ptr,g1,head,stride_kv_blk,stride_kv_h,stride_kv_pos,stride_kv_d)
        if MAX_STATE_COLUMN == 0:
            k1,v1 = _pair_load(packed_k_ptr,kv_cache_ptr,g1,head,num_kv_heads,
                               stride_kv_blk,stride_kv_h,stride_kv_pos,stride_kv_d)
        select = off_page == j+1
        next_b0 = tl.sum(tl.where(select,block0,0),0)
        next_b1 = tl.sum(tl.where(select,block1,0),0)
        next_g0 = tl.sum(tl.where(select,page0,0),0)
        next_g1 = tl.sum(tl.where(select,page1,0),0)
        m1,l1,a1 = _pair_step(q1,k1,v1,b1,prefix+ix1,seq,scale,m1,l1,a1)
        b0,b1,g0,g1 = next_b0,next_b1,next_g0,next_g1
    _pair_store(o_ptr + (begin+ix0)*stride_on + head*8*stride_oh,l0,a0,stride_oh,stride_od)
    _pair_store(o_ptr + (begin+ix1)*stride_on + head*8*stride_oh,l1,a1,stride_oh,stride_od)


@triton.jit(do_not_specialize_on_alignment=["seq_lens", "prefix_lens"])
def _ahead_alpha_akgcu_direct(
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
    MAX_STATE_COLUMN: tl.constexpr = False,
):

    # Specialization for one request, 13 residual pages, D128 and GQA8.
    pair = 2 * tl.program_id(0)
    head = tl.program_id(1)
    req = tl.program_id(2)
    begin = tl.load(cu_seqlens_q + req)
    prefix = tl.load(prefix_lens + req)
    seq = tl.load(seq_lens + req)
    scale = sm_scale * 1.4426950409
    off_h = tl.arange(0, 8)
    off_d = tl.arange(0, 128)
    off_page = tl.arange(0, 16)
    ix0 = pair
    ix1 = pair + 1
    q0p = tl.make_block_ptr(q_ptr + (begin + ix0)*stride_qn + head*8*stride_qh,
                            (8,128), (stride_qh,stride_qd), (0,0), (8,128), (1,0))
    q1p = tl.make_block_ptr(q_ptr + (begin + ix1)*stride_qn + head*8*stride_qh,
                            (8,128), (stride_qh,stride_qd), (0,0), (8,128), (1,0))
    q0 = tl.load(q0p, boundary_check=(0,1), padding_option="zero")
    q1 = tl.load(q1p, boundary_check=(0,1), padding_option="zero")
    state0 = (begin+ix0)*STRIDE_SN + head*8 + off_h
    state1 = (begin+ix1)*STRIDE_SN + head*8 + off_h
    m0 = tl.load(maximum_ptr + state0)
    m1 = tl.load(maximum_ptr + state1)
    l0 = tl.where(off_d[None,:] == 0, tl.load(denom_ptr + state0)[:,None], 0.0)
    l1 = tl.where(off_d[None,:] == 0, tl.load(denom_ptr + state1)[:,None], 0.0)
    p0 = tl.make_block_ptr(partial_ptr + (begin+ix0)*STRIDE_PN + head*8*STRIDE_PH,
                           (8,128), (STRIDE_PH,STRIDE_PD), (0,0), (8,128), (1,0))
    p1 = tl.make_block_ptr(partial_ptr + (begin+ix1)*STRIDE_PN + head*8*STRIDE_PH,
                           (8,128), (STRIDE_PH,STRIDE_PD), (0,0), (8,128), (1,0))
    a0 = tl.load(p0, boundary_check=(0,1), padding_option="zero")
    a1 = tl.load(p1, boundary_check=(0,1), padding_option="zero")
    tab = block_table_ptr + req*stride_bt_b
    ids0 = t_ptr + head*stride_th + (begin+ix0)*stride_tn
    ids1 = t_ptr + head*stride_th + (begin+ix1)*stride_tn
    block0 = tl.load(ids0 + (3+off_page)*stride_tk, mask=off_page < 13, other=0)
    block1 = tl.load(ids1 + (3+off_page)*stride_tk, mask=off_page < 13, other=0)
    page0 = tl.load(tab + block0, mask=off_page < 13, other=0)
    page1 = tl.load(tab + block1, mask=off_page < 13, other=0)

    select = off_page == 0
    b0 = tl.sum(tl.where(select,block0,0),0)
    b1 = tl.sum(tl.where(select,block1,0),0)
    g0 = tl.sum(tl.where(select,page0,0),0)
    g1 = tl.sum(tl.where(select,page1,0),0)
    for j in range(13):
        k0,v0 = _pair_load(packed_k_ptr,kv_cache_ptr,g0,head,num_kv_heads,
                           stride_kv_blk,stride_kv_h,stride_kv_pos,stride_kv_d)
        if MAX_STATE_COLUMN == 2 or MAX_STATE_COLUMN == 3:
            k1 = _pair_load_k(packed_k_ptr,g1,head,num_kv_heads)
        if MAX_STATE_COLUMN == 1:
            k1,v1 = _pair_load(packed_k_ptr,kv_cache_ptr,g1,head,num_kv_heads,
                               stride_kv_blk,stride_kv_h,stride_kv_pos,stride_kv_d)
        m0,l0,a0 = _pair_step(q0,k0,v0,b0,prefix+ix0,seq,scale,m0,l0,a0)
        if MAX_STATE_COLUMN == 2 or MAX_STATE_COLUMN == 3:
            v1 = _pair_load_v(kv_cache_ptr,g1,head,stride_kv_blk,stride_kv_h,stride_kv_pos,stride_kv_d)
        if MAX_STATE_COLUMN == 0:
            k1,v1 = _pair_load(packed_k_ptr,kv_cache_ptr,g1,head,num_kv_heads,
                               stride_kv_blk,stride_kv_h,stride_kv_pos,stride_kv_d)
        select = off_page == j+1
        next_b0 = tl.sum(tl.where(select,block0,0),0)
        next_b1 = tl.sum(tl.where(select,block1,0),0)
        next_g0 = tl.sum(tl.where(select,page0,0),0)
        next_g1 = tl.sum(tl.where(select,page1,0),0)
        m1,l1,a1 = _pair_step(q1,k1,v1,b1,prefix+ix1,seq,scale,m1,l1,a1)
        b0,b1,g0,g1 = next_b0,next_b1,next_g0,next_g1
    _pair_store(o_ptr + (begin+ix0)*stride_on + head*8*stride_oh,l0,a0,stride_oh,stride_od)
    _pair_store(o_ptr + (begin+ix1)*stride_on + head*8*stride_oh,l1,a1,stride_oh,stride_od)
