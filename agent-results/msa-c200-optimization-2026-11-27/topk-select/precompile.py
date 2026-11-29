"""Compile the TopK candidates for S60 without creating a device context."""

import argparse
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from select_kernels import _prefill_topk_pair_selection


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", type=int, choices=(2, 3))
    cli.add_argument("tile", type=int, choices=(4, 8))
    args = cli.parse_args()
    fn = _prefill_topk_pair_selection
    pointers = {"score_ptr": "*fp32", "output_ptr": "*i32", "cu_seqlens_q": "*i32", "prefix_lens": "*i32"}
    constants = {"init_blocks": 1, "stride_sn": 1, "stride_ok": 1, "TOPK": 16,
                 "BLOCK_SIZE_N": 128, "SPARSE_BLOCK": 128, "BLOCK_SIZE_Q": args.tile, "MODE": args.mode}
    divisible = {*pointers, "max_blocks", "stride_sh", "stride_sk", "stride_oh", "stride_on"}
    signatures = {name: "constexpr" if name in constants else pointers.get(name, "i32") for name in fn.arg_names}
    attrs = {(i,): [["tt.divisibility", 16]] for i, name in enumerate(fn.arg_names) if name in divisible}
    target = GPUTarget("gcu", "dtu-enflame-tops--gcu300", 12)
    source = ASTSource(fn, signatures, constants, attrs)
    result = triton.compile(source, target=target, options={"num_warps": 1, "num_stages": 1})
    out = Path(__file__).parent
    for kind in ("gcuir", "llir", "fatbin"):
        artifact = result.asm[kind]
        path = out / f"offline-{args.mode}-{args.tile}.{kind}"
        if isinstance(artifact, bytes):
            path.write_bytes(artifact)
        else:
            path.write_text(artifact)
    print("COMPILED", args.mode, args.tile, result.metadata, flush=True)


if __name__ == "__main__":
    main()
