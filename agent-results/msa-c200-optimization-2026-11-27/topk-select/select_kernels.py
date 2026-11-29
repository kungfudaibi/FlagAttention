import triton
import triton.language as tl


@triton.jit
def _prefer(value_a, page_a, value_b, page_b):
    return (value_a > value_b) | ((value_a == value_b) & (page_a < page_b))


@triton.jit
def _argmax_pair(value_a, page_a, value_b, page_b):
    prefer_a = _prefer(value_a, page_a, value_b, page_b)
    return tl.where(prefer_a, value_a, value_b), tl.where(prefer_a, page_a, page_b)


@triton.jit
def _partner(bits, DISTANCE: tl.constexpr):
    rows: tl.constexpr = bits.shape[0]
    cols: tl.constexpr = bits.shape[1]
    shape: tl.constexpr = (rows, cols // (2 * DISTANCE), 2, DISTANCE)
    grouped = tl.reshape(bits, shape)
    return tl.reshape(grouped ^ tl.xor_sum(grouped, 2, True), (rows, cols))


@triton.jit
def _exchange(values, pages, slots, GROUP: tl.constexpr, DISTANCE: tl.constexpr):
    partner_values = _partner(values.to(tl.int32, bitcast=True), DISTANCE).to(tl.float32, bitcast=True)
    partner_pages = _partner(pages, DISTANCE)
    want_high = ((slots & DISTANCE) == 0) == ((slots & GROUP) == 0)
    swap = _prefer(partner_values, partner_pages, values, pages) == want_high[None, :]
    return tl.where(swap, partner_values, values), tl.where(swap, partner_pages, pages)


@triton.jit
def _discard_worse_pairs(values, pages, K: tl.constexpr):
    rows: tl.constexpr = values.shape[0]
    cols: tl.constexpr = values.shape[1]
    shape: tl.constexpr = (rows, cols // (2 * K), 2, K)
    value, page = tl.reduce((tl.reshape(values, shape), tl.reshape(pages, shape)), 2, _argmax_pair)
    return tl.reshape(value, (rows, cols // 2)), tl.reshape(page, (rows, cols // 2))


@triton.jit
def _exchange_halves(values, pages, GROUP: tl.constexpr, DISTANCE: tl.constexpr):
    rows: tl.constexpr = values.shape[0]
    cols: tl.constexpr = values.shape[1]
    groups: tl.constexpr = cols // (2 * DISTANCE)
    shape: tl.constexpr = (rows, groups, 2, DISTANCE)
    value_a, value_b = tl.split(tl.permute(tl.reshape(values, shape), (0, 1, 3, 2)))
    page_a, page_b = tl.split(tl.permute(tl.reshape(pages, shape), (0, 1, 3, 2)))
    want_high = ((tl.arange(0, groups) * (2 * DISTANCE)) & GROUP) == 0
    swap = _prefer(value_b, page_b, value_a, page_a) == want_high[None, :, None]
    out_values = tl.join(tl.where(swap, value_b, value_a), tl.where(swap, value_a, value_b))
    out_pages = tl.join(tl.where(swap, page_b, page_a), tl.where(swap, page_a, page_b))
    return tl.reshape(tl.permute(out_values, (0, 1, 3, 2)), (rows, cols)), tl.reshape(tl.permute(out_pages, (0, 1, 3, 2)), (rows, cols))


@triton.jit
def _prefill_topk_pair_selection(
    score_ptr,
    output_ptr,
    cu_seqlens_q,
    prefix_lens,
    init_blocks,
    local_blocks,
    max_blocks,
    stride_sh,
    stride_sn,
    stride_sk,
    stride_oh,
    stride_on,
    stride_ok,
    TOPK: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    SPARSE_BLOCK: tl.constexpr,
    BLOCK_SIZE_Q: tl.constexpr,
    MODE: tl.constexpr,
):
    tl.static_assert(BLOCK_SIZE_N == 128)
    request_id, head_id = tl.program_id(1), tl.program_id(2)
    query_ids = tl.program_id(0) * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q)
    q_start = tl.load(cu_seqlens_q + request_id)
    q_end = tl.load(cu_seqlens_q + request_id + 1)
    q_valid = query_ids < q_end - q_start
    prefix_len = tl.load(prefix_lens + request_id)
    valid_blocks = tl.minimum(tl.maximum((prefix_len + query_ids + SPARSE_BLOCK) // SPARSE_BLOCK, 0), max_blocks)
    real_selected = tl.minimum(valid_blocks, TOPK)
    slots = tl.arange(0, BLOCK_SIZE_N)
    available = q_valid[:, None] & (slots[None, :] < valid_blocks[:, None])
    values = tl.load(
        score_ptr + head_id * stride_sh + (q_start + query_ids[:, None]) * stride_sn + slots[None, :] * stride_sk,
        mask=available,
        other=float("-inf"),
    )
    values = tl.where(values == values, values, float("-inf"))
    local_start = tl.maximum(valid_blocks - local_blocks, 0)
    is_local = available & (slots[None, :] >= local_start[:, None])
    values = tl.where(is_local, 1.0e29, values)
    is_init = available & (slots[None, :] < init_blocks) & (values < 1.0e29)
    values = tl.where(is_init, 1.0e30, values)
    pages = tl.where(available, slots[None, :], slots[None, :] + BLOCK_SIZE_N)
    out_row = output_ptr + head_id * stride_oh + (q_start + query_ids) * stride_on

    if MODE != 0:
        for stage in tl.static_range(1, 5 if MODE >= 2 else 8):
            for step in tl.static_range(stage - 1, -1, -1):
                if MODE == 3:
                    values, pages = _exchange_halves(values, pages, 1 << stage, 1 << step)
                else:
                    values, pages = _exchange(values, pages, slots, 1 << stage, 1 << step)
        if MODE >= 2:
            tl.static_assert(TOPK == 16)
            for level in tl.static_range(1, 4):
                values, pages = _discard_worse_pairs(values, pages, TOPK)
                compact_slots = tl.arange(0, BLOCK_SIZE_N >> level)
                for step in tl.static_range(3, -1, -1):
                    if MODE == 3:
                        values, pages = _exchange_halves(values, pages, TOPK, 1 << step)
                    else:
                        values, pages = _exchange(values, pages, compact_slots, TOPK, 1 << step)
            out_slots = tl.arange(0, TOPK)
        else:
            out_slots = slots
        tl.store(
            out_row[:, None] + out_slots[None, :] * stride_ok,
            tl.where(out_slots[None, :] < real_selected[:, None], pages, -1),
            mask=q_valid[:, None] & (out_slots[None, :] < TOPK),
        )
    else:
        for slot in tl.static_range(TOPK):
            _, selected = tl.reduce((values, pages), 1, _argmax_pair)
            tl.store(out_row + slot * stride_ok, tl.where(slot < real_selected, selected, -1), mask=q_valid)
            removed = pages == selected[:, None]
            pages = tl.where(removed, slots[None, :] + BLOCK_SIZE_N, pages)
            values = tl.where(removed, float("-inf"), values)
