"""FP32 reference for B=1, KVH=1 BF16 prefill with real selected pages."""
import torch


def reference(data, selected_pages):
    q = data.q.detach().cpu().float()
    cache = data.kv_cache.detach().cpu().float()
    ids = selected_pages.detach().cpu().long()
    table = data.block_table.detach().cpu().long()
    assert table.shape[0] == cache.shape[1] == ids.shape[0] == 1
    assert cache.shape[-1] == 2 * q.shape[-1]
    prefix = int(data.prefix_lens.cpu()[0])
    length = int(data.seq_lens.cpu()[0])
    page_tokens = cache.shape[2]
    offsets = torch.arange(page_tokens)
    result = torch.empty_like(q)
    for start in range(0, len(q), 8):
        stop = min(start + 8, len(q))
        logical = ids[0, start:stop]
        positions = logical[..., None] * page_tokens + offsets
        valid = (logical[..., None] >= 0) & (positions < length)
        valid &= positions <= (prefix + torch.arange(start, stop))[:, None, None]
        rows = cache[table[0, logical.clamp_min(0)], 0].flatten(1, 2)
        k, v = rows.split(q.shape[-1], dim=-1)
        logits = torch.bmm(q[start:stop], k.transpose(1, 2)) * data.sm_scale
        logits.masked_fill_(~valid.flatten(1)[:, None, :], float("-inf"))
        prob = torch.softmax(logits, dim=-1).nan_to_num()
        result[start:stop] = torch.bmm(prob, v)
    return result
