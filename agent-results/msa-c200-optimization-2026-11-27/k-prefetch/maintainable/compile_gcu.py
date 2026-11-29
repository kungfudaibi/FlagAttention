import importlib.util
import inspect
import json
import os
import re
import sys
from pathlib import Path
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

here=Path(__file__).parent
s=(here/'ab.py').read_text()
snapshot=Path('/tmp/msa-parallel-k-llir/paired_kernel.py').read_text()
i=snapshot.rindex('@triton.jit',0,snapshot.index('def _paired_direct'))
j=snapshot.index('    # Specialization',i)
header=snapshot[i:j].rstrip()+'\n'
first=s[s.index('HERE = Path'):s.index('ORIG = triton.runtime.jit.JITFunction.run')]
first=re.sub(r'original_src = [^\n]+\nheader = [^\n]+\n',lambda m:f'header = {header!r}\n',first)
exec(first,globals())
second=s[s.index('from triton.backends.enflame import compiler'):s.index('data, chain = make_case')]
exec(second,globals())
base_cache=Path('/tmp/msa-parallel-k-llir/cache')
ref=next(base_cache.glob('*/_ahead_alpha_vector_direct.ttir'))
line=next(l for l in ref.read_text().splitlines() if 'tt.func public' in l)
pointers={name:(ty,bits) for name,ty,bits in re.findall(r'%(\w+): !tt.ptr<(\w+)>(?: \{tt.divisibility = (\d+) : i32\})?',line)}
assert len(pointers)==16
heads=8
dim=128
sequence=1024
pages=128
topk=16
constants=dict(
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
meta=json.loads(ref.with_suffix('.json').read_text())
target=GPUTarget(**meta['target'])


from gcu_prefetch import schedule_packed_k
previous = enflame_compiler.make_gcuir
def scheduled(*args):
    result = previous(*args)
    return schedule_packed_k(str(result))
enflame_compiler.make_gcuir = scheduled
for variant, stages in [('ahead_alpha_vector', 1)]:
    try:
        fn=getattr(mod,'_'+variant+'_direct')
        signature={n:'*'+{'f32':'fp32'}.get(pointers[n][0],pointers[n][0]) if n in pointers else 'constexpr' for n in fn.arg_names}
        attrs={(i,):[['tt.divisibility',int(pointers[n][1])]] for i,n in enumerate(fn.arg_names) if n in pointers and pointers[n][1]}
        assert set(signature)-set(pointers)==set(constants)
        result=triton.compile(ASTSource(fn,signature,constants,attrs),target=target,options=dict(num_warps=1,num_stages=stages))
        for ext in ('gcuir','llir','fatbin'):
            data=result.asm[ext]
            path=here/f'scheduled.{ext}'
            if isinstance(data,bytes): path.write_bytes(data)
            else: path.write_text(str(data))
        print('OK',variant,stages,flush=True)
    except Exception as exc:
        raise
