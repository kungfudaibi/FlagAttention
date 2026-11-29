"""Build the C200 split-page A/B from the archived maintainable comparator."""
import ast
import re
import shutil
from pathlib import Path


HERE = Path(__file__).parent
BASE = Path("/tmp/msa-maintainable-stage-check")

for filename in ("public_check.py", "logits_pass.py", "max_broadcast_pass.py", "alpha_pass.py"):
    shutil.copyfile(BASE / filename, HERE / filename)

source = (BASE / "board_topk16.py").read_text()
begin, end = source.index("ahead_names="), source.index("\n\n\nspec =")
source = source[:begin] + """
from group_impl import make_variants

variants = make_variants(AHEAD)
ahead_names = tuple(variants)
source_path.write_text(
    HELPERS
    + header
    + BODY
    + header.replace("_paired_direct", "_single_direct")
    + single
    + "".join(
        "\\n\\n"
        + (header if group_count == 0 else header.replace("):\\n", "    a_out=None,\\n    m_out=None,\\n    l_out=None,\\n):\\n"))
        .replace("_paired_direct", "_" + name + "_direct")
        + body
        for name, (group_count, body) in variants.items()
    )
    + MERGE_SOURCE
)
""".strip() + source[end:]
source = source.replace(
    "from group_impl import make_variants", "from group_impl import MERGE_SOURCE, make_variants"
)
begin, end = source.index("ORIG = triton.runtime"), source.index('os.environ["FLAG_ATTN_MSA_SCORE_PAGE_MAJOR"]')
source = source[:begin] + """
from group_bench import run_benchmark

ORIG = triton.runtime.jit.JITFunction.run
variant = "ahead_alpha_akgcu"
capture = True
check = True
details = False
counts = None
ids = None
workspace = {}
records = []

def dispatch(jit, *args, **kwargs):
    global counts, ids
    name = jit.__name__
    if name == "_prefill_topk_rows_enflame":
        assert kwargs["TOPK"] == 16 and kwargs["BLOCK_SIZE_Q"] == 8
        assert kwargs["grid"] == (128, 1, 1)
        kwargs["BLOCK_SIZE_Q"] = 16
        kwargs["grid"] = (64, 1, 1)
        return ORIG(jit, *args, **kwargs)
    if check and name == "_gqa_sparse_common_prefix":
        counts = args[10]
    if name != "_gqa_sparse_fwd_direct":
        return ORIG(jit, *args, **kwargs)
    assert kwargs["grid"] == (1024, 1, 1)
    assert kwargs["USE_PACKED_K"] and kwargs["PRELOAD_PAGE_META"] and kwargs["USE_SHARED_PREFIX"]
    if check:
        assert counts is not None and tuple(counts.shape) == (1, 1, 64)
        assert bool((counts.cpu() == 3).all()), counts.cpu()
        ids = args[4].cpu().clone()
    group_count, _ = variants[variant]
    kwargs["grid"] = (512, 1, max(1, group_count))
    kwargs["MAX_STATE_COLUMN"] = 3
    compiled = getattr(mod, "_" + variant + "_direct")
    if group_count:
        a, m, l = workspace[group_count]
        kwargs.update(a_out=a, m_out=m, l_out=l)
    if details:
        start, group_done, all_done = [torch.gcu.Event(enable_timing=True) for _ in range(3)]
        start.record()
    result = ORIG(compiled, *args, **kwargs)
    if details:
        group_done.record()
    if group_count:
        merged = ORIG(mod._merge_page_groups, args[5], a, m, l, GROUPS=group_count,
                      grid=(1024,), num_warps=1, num_stages=1, warmup=False)
    if details:
        all_done.record()
        records.append((start, group_done, all_done))
    if capture:
        print("COMPILED", variant, kwargs["grid"], result.metadata, flush=True)
        for label, kernel in ((variant, result), *((f"merge{group_count}", merged),) if group_count else ()):
            for key in ("gcuir", "llir", "fatbin"):
                value = kernel.asm[key]
                path = HERE / f"{label}.{key}"
                if isinstance(value, bytes):
                    path.write_bytes(value)
                else:
                    path.write_text(str(value))
    return result

""" + source[end:]
source = source.replace(
    'if variant == "ahead_alpha_akgcu":\n            from gcu_prefetch import schedule_packed_k\n            new = schedule_packed_k(new)',
    'from gcu_prefetch_groups import schedule_packed_k\n'
    '        new = schedule_packed_k(new, dynamic_range=variant=="ahead_alpha_groups2")',
)
source = source.replace(
    "        assert copy and len(re.findall(re.escape(dst)+r'\\b',ir))==3",
    """        assert copy
        if variants[variant][0]:
            # Final maximum is exported. Both superseded buffers are freed
            # by the original output path. The retained initial buffer has
            # its own deallocation after the output DMA waits.
            for buffer in (copy[1], dst):
                dealloc = re.compile(
                    r'(?m)^      "memref.dealloc"\\(' + re.escape(buffer) +
                    r'\\) : \\(memref<8xf32>\\) -> \\(\\)\\n'
                )
                ir, removed = dealloc.subn("", ir)
                assert removed == 1, (variant, buffer, removed)
        assert len(re.findall(re.escape(dst)+r'\\b',ir))==3""",
)
source = source[:source.index("from ak_llir_pass import pipeline_a_k")]
source += 'if __name__ == "__main__":\n    run_benchmark(globals())\n'
source = source.replace('for label, kernel in ((variant, result), *((f"merge{group_count}", merged),) if group_count else ()):',
                        'kernels = [(variant, result)]\n        if group_count:\n            kernels.append((f"merge{group_count}", merged))\n        for label, kernel in kernels:')
ast.parse(source)
(HERE / "ab.py").write_text(source)

prefetch = (BASE / "gcu_prefetch.py").read_text()
prefetch = prefetch.replace("def schedule_packed_k(ir):", "def schedule_packed_k(ir, dynamic_range=False):")
prefetch = prefetch.replace(
    "    assert integer_constant(lines[definitions[end]]) > 0",
    """    if dynamic_range:
        bound = operation(lines[definitions[end]], "arith.select")
        if bound is None:
            raise ValueError(f"Expected a positive group-length select: {lines[definitions[end]]}")
        assert sorted(integer_constant(lines[definitions[value]]) for value in bound[1:]) == [6, 7]
    else:
        assert integer_constant(lines[definitions[end]]) > 0""",
)
ast.parse(prefetch)
(HERE / "gcu_prefetch_groups.py").write_text(prefetch)
