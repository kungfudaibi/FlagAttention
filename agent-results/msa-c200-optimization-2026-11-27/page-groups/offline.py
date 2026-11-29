"""Compile all Direct arms without opening a device context."""
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

available = sorted(os.sched_getaffinity(0) - set(range(160, 192)))
os.sched_setaffinity(0, set(available[:2]))

here = Path(__file__).parent
s = (here / "ab.py").read_text()
snapshot = Path("/tmp/msa-maintainable-stage-check/paired_kernel.py").read_text()
i = snapshot.rindex("@triton.jit", 0, snapshot.index("def _paired_direct"))
j = snapshot.index("    # Specialization", i)
header = snapshot[i:j].rstrip()+"\n"
first = s[s.index("HERE = Path"):s.index("from group_bench import")]
first = re.sub(r"original_src = [^\n]+\nheader = [^\n]+\n", lambda m: f"header = {header!r}\n", first)
exec(first, globals())
second = s[s.index("from triton.backends.enflame import compiler"):s.index('if __name__ == "__main__"')]
exec(second, globals())

ref = next(Path("/tmp/msa-parallel-k-llir/cache").glob("*/_ahead_alpha_vector_direct.ttir"))
line = next(l for l in ref.read_text().splitlines() if "tt.func public" in l)
base_ptrs = {n:(ty,bits) for n,ty,bits in re.findall(r"%(\w+): !tt.ptr<(\w+)>(?: \{tt.divisibility = (\d+) : i32\})?",line)}
assert len(base_ptrs) == 16
heads, dim, sequence, pages, topk = 8, 128, 1024, 128, 16
constants = dict(
    num_kv_heads=1,gqa_group_size=heads,head_dim=dim,max_topk=topk,num_q_loop=1,sm_scale=dim**-0.5,
    stride_qn=heads*dim,stride_qh=dim,stride_qd=1,
    stride_kv_blk=pages*2*dim,stride_kv_h=pages*2*dim,stride_kv_pos=2*dim,stride_kv_d=1,
    stride_ks_h=0,stride_ks_t=0,stride_vs_h=0,stride_vs_t=0,
    stride_th=sequence*topk,stride_tn=topk,stride_tk=1,
    stride_on=heads*dim,stride_oh=dim,stride_od=1,stride_bt_b=pages,
    BLOCK_SIZE_Q=1,BLOCK_SIZE_K=pages,BLOCK_SIZE_D=dim,BLOCK_SIZE_H=heads,BLOCK_SIZE_QH=heads,
    USE_FP8=False,KV_SCALE_MODE=0,GROUP_Q=16,NUM_GROUPS=64,STRIDE_PN=heads*dim,
    STRIDE_PH=dim,STRIDE_PD=1,STRIDE_SN=heads,USE_SHARED_PREFIX=True,USE_PACKED_K=True,
    EARLY_V_DMA=True,PRELOAD_PAGE_META=True,MAX_STATE_COLUMN=3,
)
target = GPUTarget(**json.loads(ref.with_suffix(".json").read_text())["target"])


def compile_arm(name, fn, pointers, specialize):
    signature = {n:'*'+{'f32':'fp32'}.get(pointers[n][0],pointers[n][0]) if n in pointers else 'constexpr' for n in fn.arg_names}
    attrs = {(i,):[['tt.divisibility',int(pointers[n][1])]] for i,n in enumerate(fn.arg_names) if n in pointers and pointers[n][1]}
    assert set(signature) - set(pointers) == set(specialize)
    output = triton.compile(ASTSource(fn, signature, specialize, attrs), target=target, options=dict(num_warps=1,num_stages=1))
    for ext in ("ttir","gcuir","llir","fatbin"):
        data = output.asm[ext]
        path = here / f"offline-{name}.{ext}"
        if isinstance(data,bytes):
            path.write_bytes(data)
        else:
            path.write_text(str(data))
    print("OFFLINE_OK", name, flush=True)


for variant, (group_count, _) in variants.items():
    pointers = base_ptrs | ({n:("f32","16") for n in ("a_out","m_out","l_out")} if group_count else {})
    compile_arm(variant, getattr(mod, "_"+variant+"_direct"), pointers, constants)
    if group_count:
        compile_arm(f"merge{group_count}", mod._merge_page_groups,
                    {"out":("bf16","16"),"a":("f32","16"),"m":("f32","16"),"l":("f32","16")},
                    {"GROUPS":group_count})
