import importlib.util
import inspect
import json
import os
import re
import statistics
import sys
from pathlib import Path

from public_check import WORKLOAD, b, make_case, mode, torch, triton
from flag_attn.runtime.backend._enflame.msa.sparse_attn import _gqa_sparse_fwd_direct

HERE = Path(__file__).parent
BODY = """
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
"""
HELPERS = """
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

"""
original_src = inspect.getsource(_gqa_sparse_fwd_direct.fn)
header = original_src[:original_src.index("    sm_scale_log2e")].replace("_gqa_sparse_fwd_direct", "_paired_direct")
source_path = HERE / "paired_kernel.py"

# Matched single-query control uses the same 13-page specialization and helpers.
single = BODY.replace("pair = 2 * tl.program_id(0)", "pair = tl.program_id(0)")
single = re.sub(r"^    q1p =.*\n[ ]+\(8,128\).*\n", "", single, flags=re.M)
single = re.sub(r"^    (?:ix1|q1|state1|m1|l1|a1|block1|page1|ids1) = .*\n", "", single, flags=re.M)
single = re.sub(r"^    p1 =.*\n[ ]+\(8,128\).*\n", "", single, flags=re.M)
single = re.sub(r"^        (?:b1|g1) = .*\n", "", single, flags=re.M)
single = re.sub(r"^        if MAX_STATE_COLUMN.*\n(?:[ ]{12,}.*\n)+", "", single, flags=re.M)
single = re.sub(r"^        m1,l1,a1 = .*\n|^    _pair_store.*ix1.*\n", "", single, flags=re.M)
assert not any(s in single for s in ("ix1","g1,","block1","q1p","MAX_STATE_COLUMN"))

loop="    for j in range(13):\n"
before, rest=BODY.split(loop)
select=rest.split("        k0,v0 = _pair_load(",1)[0]
prologue="\n".join(line[4:] for line in select.replace("off_page == j","off_page == 0").splitlines())+"\n"
next_meta=select.replace("off_page == j","off_page == j+1")
for n in ("b0","b1","g0","g1"):
    next_meta=next_meta.replace(f"        {n} =",f"        next_{n} =")
b_step="        m1,l1,a1 = _pair_step(q1,k1,v1,b1,prefix+ix1,seq,scale,m1,l1,a1)\n"
turn=rest[len(select):].replace(b_step,next_meta+b_step+"        b0,b1,g0,g1 = next_b0,next_b1,next_g0,next_g1\n")
AHEAD=before+prologue+loop+turn

ahead_names=("ahead_alpha_vector","ahead_alpha_akllir","ahead_alpha_pvector","ahead_alpha_akp")
source_path.write_text(HELPERS+header+BODY+header.replace("_paired_direct","_single_direct")+single+"".join("\n\n"+header.replace("_paired_direct","_"+n+"_direct")+AHEAD for n in ahead_names))


spec = importlib.util.spec_from_file_location("msa_paired",source_path)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

ORIG = triton.runtime.jit.JITFunction.run
NAMES = ("baseline", "single_fixed", "paired_serial", "paired_k", "paired_interleaved")
variant = "baseline"
capture = True
measure = False
check_seed_prefix = False
events = []
counts = None
first_shape = True

def dispatch(jit, *args, **kwargs):
    global counts
    name = jit.__name__
    if (capture or check_seed_prefix) and name == "_gqa_sparse_common_prefix":
        counts = args[10]
    if name != "_gqa_sparse_fwd_direct":
        return ORIG(jit,*args,**kwargs)
    if variant != "baseline":
        assert kwargs["grid"] == (1024,1,1)
        assert kwargs["USE_PACKED_K"] and kwargs["PRELOAD_PAGE_META"] and kwargs["USE_SHARED_PREFIX"]
        if capture or check_seed_prefix:
            assert counts is not None
            assert tuple(counts.shape) == (1,1,64)
            assert bool((counts.cpu() == 3).all())
        if variant in ahead_names:
            kwargs["grid"] = (512,1,1)
            kwargs["MAX_STATE_COLUMN"] = 3
            jit = getattr(mod,"_"+variant+"_direct")
        elif variant == "single_fixed":
            jit = mod._single_direct
        else:
            kwargs["grid"] = (512,1,1)
            kwargs["MAX_STATE_COLUMN"] = {"paired_serial":0,"paired_interleaved":1,"paired_k":2,"inplace":3}[variant]
            jit = mod._paired_direct
    if measure:
        start, end = (torch.gcu.Event(enable_timing=True) for _ in range(2))
        start.record()
    result = ORIG(jit,*args,**kwargs)
    if measure:
        end.record()
        events.append((start,end))
    if capture:
        print("COMPILED", variant, kwargs["grid"], result.metadata, flush=True)
        for key in ("gcuir","llir","fatbin"):
            value = result.asm[key]
            p = HERE/f"{variant}.{key}"
            if isinstance(value,bytes): p.write_bytes(value)
            else: p.write_text(value)
    return result

os.environ["FLAG_ATTN_MSA_SCORE_PAGE_MAJOR"] = "1"
os.environ["FLAG_ATTN_MSA_PRELOAD_PAGE_META"] = "1"

from triton.backends.enflame import compiler as enflame_compiler
make_gcuir = enflame_compiler.make_gcuir

def rewrite_state(mod, metadata, options):
    generated = make_gcuir(mod, metadata, options)
    if (metadata["name"],variant) != ("_paired_direct","inplace") and not (variant in ahead_names and metadata["name"] == "_"+variant+"_direct"):
        return generated
    ir=generated
    (HERE/f"{variant}-before.gcuir").write_text(ir)

    state_yield = next(m for m in re.finditer(r'(?m)^        "scf.yield"\(([^)]*)\) : \(([^)]*)\)',ir)
                       if m[2].count("memref<8xf32>")==2 and m[2].count("memref<8x128xf32>")==4)
    loop_args = next(m for m in re.finditer(r'(?m)^      \^bb0\(([^)]*)\):',ir)
                      if m[1].count("memref<8xf32>")==2 and m[1].count("memref<8x128xf32>")==4)
    positions=[i for i,kind in enumerate(state_yield[2].split(", ")) if kind=="memref<8xf32>"]
    destinations=[state_yield[1].split(", ")[i] for i in positions]
    args=loop_args[1].split(", ")[1:]
    sources=[args[i].split(": ")[0] for i in positions]
    assert all(args[i].endswith(": memref<8xf32>") for i in positions)
    for dst,arg in zip(destinations,sources):
        copy=re.search(r'(?m)^        "memref.dma_start"\((%\d+), %\d+, '+re.escape(dst)+r', [^\n]*memref<8xf32>[^\n]*\n        "memref.dma_wait"\([^\n]*\n',ir)
        assert copy and len(re.findall(re.escape(dst)+r'\b',ir))==3
        tmp=copy[1]
        loads=list(re.finditer(r'(?m)^        (%\d+) = "vector.load"\('+re.escape(arg)+r', [^\n]+\n',ir))
        assert len(loads)==2
        earlier,previous = loads
        assert earlier.end()<ir.index(f', {tmp},',earlier.end())<previous.start()
        used=re.findall(re.escape(previous[1])+r'\b',ir)
        assert len(used)==2
        ir=ir.replace(previous[0],"",1)
        ir=re.sub(re.escape(previous[1])+r'\b',earlier[1],ir)
        ir=ir.replace(copy[0],"",1)
        for buf in (tmp,dst):
            alloc=re.search(r'(?m)^      '+re.escape(buf)+r' = "memref.alloc"\(\)[^\n]*\n',ir)
            assert alloc
            ir=ir.replace(alloc[0],"",1)
            ir=re.sub(re.escape(buf)+r'\b',arg,ir)
        print("INPLACE_PATCH",arg,tmp,dst,"preserve_alpha_old",earlier[1],flush=True)
    (HERE/f"{variant}-after.gcuir").write_text(ir)
    return ir

from logits_pass import forward_logits
def targeted_lower(mod,metadata,options):
    generated=rewrite_state(mod,metadata,options)
    if variant in ahead_names and metadata["name"]=="_"+variant+"_direct":
        new=forward_logits(generated,"early")
        from max_broadcast_pass import eliminate_max_broadcast
        new=eliminate_max_broadcast(new,"vector")
        if variant.startswith("ahead_alpha"):
            from alpha_pass import eliminate_alpha_broadcast
            new=eliminate_alpha_broadcast(new,"vector")
        if variant in ("ahead_alpha_pvector","ahead_alpha_akp"):
            from p_pass import forward_probability
            new=forward_probability(new)
        (HERE/f"{variant}-forward.gcuir").write_text(new)
        return new
    return generated
enflame_compiler.make_gcuir = targeted_lower

from ak_llir_pass import pipeline_a_k
from ak_after_p_pass import pipeline_a_k_after_p
original_llir = enflame_compiler.make_llir
def targeted_llir(mod,metadata,options):
    ir=original_llir(mod,metadata,options)
    if variant=="ahead_alpha_akllir" and metadata["name"]=="_ahead_alpha_akllir_direct":
        return pipeline_a_k(str(ir))
    if variant=="ahead_alpha_akp" and metadata["name"]=="_ahead_alpha_akp_direct":
        return pipeline_a_k_after_p(str(ir))
    return ir
enflame_compiler.make_llir=targeted_llir


data, chain = make_case(WORKLOAD)

assert WORKLOAD == (1, 1024, 16384, 1, 8)
best_direct = {"akp": "ahead_alpha_akp", "ak": "ahead_alpha_akllir"}[sys.argv[1]]
winner = 16
row_tile = 8

stage_events = {}
verify_tensors = {}
record_stages = False
record_verify = False
stock_score, stock_topk = b.minimax_m3_index_score, b.minimax_m3_index_topk

def timed_stage(name, fn, *args, **kwargs):
    if record_stages:
        start, end = (torch.gcu.Event(enable_timing=True) for _ in range(2))
        start.record()
    result = fn(*args, **kwargs)
    if record_stages:
        end.record()
        stage_events[name] = (start, end)
    if record_verify:
        verify_tensors[name] = result
    return result

def score_stage(*args, **kwargs):
    return timed_stage("score", stock_score, *args, **kwargs)

def topk_stage(*args, **kwargs):
    return timed_stage("topk", stock_topk, *args, **kwargs)

def run_index(jit, *args, **kwargs):
    if jit.__name__ == "_prefill_topk_rows_enflame":
        assert kwargs["TOPK"] == 16 and kwargs["BLOCK_SIZE_N"] == 128
        assert kwargs["BLOCK_SIZE_Q"] == 8 and kwargs["grid"] == (128, 1, 1)
        assert args[0].shape == (1, 1024, 128)
        kwargs["BLOCK_SIZE_Q"] = row_tile
        kwargs["grid"] = (triton.cdiv(1024, row_tile), 1, 1)
        result = ORIG(jit, *args, **kwargs)
        if capture:
            print("TOPK_COMPILED", row_tile, kwargs["grid"], args[0].stride(), result.metadata, flush=True)
            for key in ("gcuir", "llir", "fatbin"):
                value = result.asm[key]
                path = HERE / f"topk_q{row_tile}.{key}"
                if isinstance(value, bytes):
                    path.write_bytes(value)
                else:
                    path.write_text(value)
        return result
    return dispatch(jit, *args, **kwargs)

def timed_chain(out, stages):
    global record_stages, measure
    record_stages = stages
    measure = stages
    if not stages:
        start, end = (torch.gcu.Event(enable_timing=True) for _ in range(2))
        start.record()
    chain(out)
    if not stages:
        end.record()
        end.synchronize()
        return {"chain": start.elapsed_time(end)}
    direct_start, direct_end = events.pop()
    direct_end.synchronize()
    assert set(stage_events) == {"score", "topk"}
    result = {name: a.elapsed_time(z) for name, (a,z) in stage_events.items()}
    result["direct"] = direct_start.elapsed_time(direct_end)
    stage_events.clear()
    return result

def snapshot(case, output):
    score = verify_tensors["score"].cpu()
    prefix = int(case.prefix_lens.cpu()[0])
    query_ids = torch.arange(1024)
    page_ids = torch.arange(128)
    visible = page_ids[None, :] < ((prefix + query_ids + 128) // 128)[:, None]
    return {
        "score_visible": score[0, visible],
        "topk": verify_tensors["topk"].cpu(),
        "output": output.cpu(),
    }

def compare(refs, got):
    mismatched = {}
    for name, value in got.items():
        before = refs[name].contiguous().view(torch.uint8)
        after = value.contiguous().view(torch.uint8)
        mismatched[name] = int((before != after).sum().item())
    return mismatched


labels = ("q8_base", "q8_best_direct", "q16_best_direct")
arms = {
    "q8_base": (8, "ahead_alpha_vector"),
    "q8_best_direct": (8, best_direct),
    "q16_best_direct": (16, best_direct),
}
samples = {label: {} for label in labels}

def run_arm(label, out, timings=None):
    global row_tile, variant
    row_tile, variant = arms[label]
    if timings is None:
        return chain(out)
    return timed_chain(out, timings)

def verify_arms(case):
    refs = None
    for label in labels:
        output = torch.empty_like(case.q)
        run_arm(label, output)
        torch.gcu.synchronize()
        got = snapshot(case, output)
        if refs is None:
            refs = got
        mismatched = compare(refs, got)
        finite = torch.isfinite(got["output"]).all().item()
        print("VERIFY_BITWISE", label, arms[label], "mismatched_bytes", mismatched,
              "finite", finite, flush=True)
        assert not any(mismatched.values()) and finite

outputs = {label: torch.empty_like(data.q) for label in labels}
triton.runtime.jit.JITFunction.run = run_index
b.minimax_m3_index_score, b.minimax_m3_index_topk = score_stage, topk_stage
try:
    with mode("packed"):
        record_verify = True
        verify_arms(data)
        capture = False
        record_verify = False
        for label in labels:
            for _ in range(3):
                run_arm(label, outputs[label])
        torch.gcu.synchronize()
        for stages in (False, True):
            for i in range(40):
                rotation = (i // 2) % len(labels)
                order = labels[rotation:] + labels[:rotation]
                if i % 2:
                    order = order[::-1]
                for label in order:
                    result = run_arm(label, outputs[label], stages)
                    for stage, ms in result.items():
                        samples[label].setdefault(stage, []).append(ms)
        bench_args = b.MSABenchmarkArgs

        def seeded_args():
            args = bench_args()
            args.seed = seed
            return args

        record_stages = measure = False
        record_verify = True
        check_seed_prefix = True
        try:
            b.MSABenchmarkArgs = seeded_args
            for seed in (17, 73, 127):
                print("SEED_CHECK", seed, flush=True)
                seed_data, chain = make_case(WORKLOAD)
                verify_arms(seed_data)
        finally:
            b.MSABenchmarkArgs = bench_args
            check_seed_prefix = False
finally:
    triton.runtime.jit.JITFunction.run = ORIG
    b.minimax_m3_index_score, b.minimax_m3_index_topk = stock_score, stock_topk

print("SAMPLES", json.dumps(samples), flush=True)
print("MEDIANS", json.dumps({label:{name:statistics.median(ms) for name,ms in values.items()}
                            for label,values in samples.items()}), flush=True)
for earlier, later in (("q8_base", "q8_best_direct"), ("q8_base", "q16_best_direct"),
                       ("q8_best_direct", "q16_best_direct")):
    for name in samples[earlier]:
        delta = [b-a for a,b in zip(samples[earlier][name], samples[later][name])]
        print("PAIRED", earlier, later, name, statistics.median(delta), sum(x < 0 for x in delta), len(delta), flush=True)
