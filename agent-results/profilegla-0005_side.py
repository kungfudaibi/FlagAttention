#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PROFILEGLA-0005 side driver: one tree, one closure, one fresh process.

The formal check (``profilegla-0005_check.py``) cannot import two ``flag_attn``
trees in one interpreter, so every timed column of the cross-SHA comparison is
produced here, in its own process, with

    PYTHONPATH=<tree>/src:<tree>:/opt/flagtree

The driver refuses to run unless

* ``flag_attn`` really was imported from ``--tree``,
* that checkout's HEAD is ``--expect-sha``,
* ``_enflame/FLA/gla/epilogue.py`` exists iff ``--fused 1`` (its presence is the
  only difference between ``090b87f`` and ``2280708`` under ``src/``),
* the process is bound to GCU 4 / PCI ``63:00.0``.

The closure is the production caller spelling:

    o, ht = chunk_gla(..., initial_state=h0, output_final_state=True)
    ((o * do).sum() + (ht * dht).sum()).backward()

With ``--fused 0`` that is literally the eager expression; with ``--fused 1``
the same two reductions go through ``epilogue.dot_sum`` (the Triton kernel).
No other switch is set, and any stray ``FLAGGEMS_ENFLAME_GLA_*`` variable is a
hard error.

Modes
  ``--selfcheck``   tree identity only.
  ``--numeric``     one full step; loss, input digest, per-tensor digests.
  ``--samples N``   one round of ``N`` device-event samples (warmup 2), same
                    numeric payload, on one ``SIDE_RUN`` line.
  ``--entry``       that tree's own ``benchmark/test_chunk_gla_benchmark.py``
                    with ``do_bench(warmup=10, rep=20, median)``.

Every line is ``TAG {json}`` so the parent parses without guessing.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HOST_DEVICE_INDEX = 4
EXPECTED_PCI = "63:00.0"
GLA_PREFIX = "FLAGGEMS_ENFLAME_GLA_"
SWITCH = "FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE"
FIXED = dict(B=2, T=2048, H=16, K=512, V=512, dtype="bf16")
TENSORS = ("o", "ht", "dq", "dk", "dv", "dg", "dh0")


def device_pci():
    out = subprocess.run(["efsmi", "-q", "-d", "PCIE", "--json-format"],
                         capture_output=True, text=True, timeout=60,
                         check=False).stdout
    data = json.loads(out)
    for item in data.get("devices", []):
        if item.get("id") != HOST_DEVICE_INDEX and \
                item.get("index") != HOST_DEVICE_INDEX:
            continue
        info = item.get("PCIe Info") or item
        if "Bus" in info:
            return (f"{info.get('Domain', '0000')}:{info['Bus']}:"
                    f"{info['Dev']}.{info['Func']}")
        return str(info.get("pci_bus") or info.get("bus_id") or "")
    return ""


def bind():
    import torch
    import torch_gcu  # noqa: F401

    torch.gcu.set_device(HOST_DEVICE_INDEX)
    if torch.gcu.current_device() != HOST_DEVICE_INDEX:
        raise SystemExit("SIDE_FAIL: current device is not GCU 4")
    if torch.gcu.current_stream(HOST_DEVICE_INDEX).device.index != HOST_DEVICE_INDEX:
        raise SystemExit("SIDE_FAIL: stream is not on GCU 4")
    pci = device_pci()
    if EXPECTED_PCI not in pci:
        raise SystemExit(f"SIDE_FAIL: GCU 4 PCI {pci!r} lacks {EXPECTED_PCI}")
    return {"device": HOST_DEVICE_INDEX, "pci": pci}


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_identity(tree, expect_sha, fused):
    import flag_attn
    from flag_attn.runtime.backend._enflame.FLA import chunk_h
    cg = importlib.import_module(
        "flag_attn.runtime.backend._enflame.FLA.gla.chunk_gla")

    pkg = Path(flag_attn.__file__).resolve()
    if not str(pkg).startswith(tree + os.sep):
        raise SystemExit(f"SIDE_FAIL: flag_attn imported from {pkg}, not {tree}")
    epi = Path(tree) / "src/flag_attn/runtime/backend/_enflame/FLA/gla/epilogue.py"
    sha = subprocess.run(["git", "-C", tree, "rev-parse", "HEAD"],
                         capture_output=True, text=True, check=False).stdout.strip()

    def git(*args):
        return subprocess.run(["git", "-C", tree, *args], capture_output=True,
                              text=True, check=False)

    ancestor = git("merge-base", "--is-ancestor", expect_sha, "HEAD").returncode == 0
    diff = git("diff", "--stat", expect_sha, "HEAD", "--",
               "src", "tests", "benchmark").stdout.strip()
    if sha != expect_sha and not (ancestor and not diff):
        raise SystemExit(f"SIDE_FAIL: HEAD {sha} is not {expect_sha} with "
                         f"identical src/tests/benchmark: {diff}")
    if fused and not epi.exists():
        raise SystemExit(f"SIDE_FAIL: fused side needs {epi}, which is absent")
    if not fused and sha == "090b87f9856d851963fa9177494a27f36c3d465c" \
            and epi.exists():
        raise SystemExit(f"SIDE_FAIL: baseline tree unexpectedly has {epi}")
    if fused:
        flag = bool(_epi().FUSED_EPILOGUE_ENABLED)
        if not flag:
            raise SystemExit(f"SIDE_FAIL: {SWITCH}=1 but the module flag "
                             f"FUSED_EPILOGUE_ENABLED is False")
    else:
        import flag_attn as _fa
        if hasattr(_fa, "runtime"):
            try:
                if bool(_epi().FUSED_EPILOGUE_ENABLED):
                    raise SystemExit("SIDE_FAIL: switch on for an eager column")
            except ModuleNotFoundError:
                pass
    flag = None
    if epi.exists():
        flag = bool(_epi().FUSED_EPILOGUE_ENABLED)
    return {"sha": sha, "head": sha, "code_sha": expect_sha,
            "head_equals_code_sha": sha == expect_sha,
            "tree": tree, "fused": bool(fused),
            "flag_attn": str(pkg), "epilogue_present": epi.exists(),
            "switch_flag": flag,
            "chunk_gla_sha256": _sha256_file(cg.__file__),
            "chunk_h_sha256": _sha256_file(chunk_h.__file__),
            "utils_sha256": _sha256_file(Path(cg.__file__).parents[1] / "utils.py")}


def fixed_inputs(dtype="bf16", B=2, T=2048, H=16, K=512, V=512, seed=42):
    import torch
    import torch.nn.functional as F

    dev = torch.device(f"gcu:{HOST_DEVICE_INDEX}")
    dt = torch.bfloat16 if dtype == "bf16" else torch.float16
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
    k = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
    v = torch.rand(B, T, H, V, dtype=torch.float64, generator=gen)
    gl = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
    g = F.logsigmoid(gl)
    do = torch.randn(B, T, H, V, dtype=torch.float64, generator=gen)
    h0 = torch.rand(B, H, K, V, dtype=torch.float64, generator=gen)
    dht = torch.randn(B, H, K, V, dtype=torch.float64, generator=gen)
    return dict(q=q.to(dt).to(dev).requires_grad_(),
                k=k.to(dt).to(dev).requires_grad_(),
                v=v.to(dt).to(dev).requires_grad_(),
                g=g.to(dt).to(dev).requires_grad_(),
                h0=h0.to(torch.float32).to(dev).requires_grad_(),
                do=do.to(dt).to(dev), dht=dht.to(torch.float32).to(dev),
                scale=K ** -0.5)


def _digest(tensor):
    import torch
    x = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(tuple(x.shape)).encode())
    h.update(str(x.dtype).encode())
    h.update(x.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def fingerprint(t):
    h = hashlib.sha256()
    for name in ("q", "k", "v", "g", "h0", "do", "dht"):
        h.update(name.encode())
        h.update(_digest(t[name]).encode())
    return h.hexdigest()


def _epi():
    return importlib.import_module(
        "flag_attn.runtime.backend._enflame.FLA.gla.epilogue")


def run_step(t, fused, capture=False):
    from flag_attn import chunk_gla

    for x in (t["q"], t["k"], t["v"], t["g"], t["h0"]):
        x.grad = None
    o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"], scale=t["scale"],
                      initial_state=t["h0"], output_final_state=True,
                      cu_seqlens=None)
    if fused:
        epi = _epi()
        loss = epi.dot_sum(o, t["do"]) + epi.dot_sum(ht, t["dht"])
    else:
        loss = (o * t["do"]).sum() + (ht * t["dht"]).sum()
    scalar = float(loss.detach())
    loss.backward()
    if not capture:
        return scalar
    out = {"o": o.detach().clone(), "ht": ht.detach().clone()}
    for name, tensor in (("dq", t["q"]), ("dk", t["k"]), ("dv", t["v"]),
                         ("dg", t["g"]), ("dh0", t["h0"])):
        out[name] = tensor.grad.detach().clone()
    return scalar, out


def samples(fn, n, warmup=2):
    import torch
    for _ in range(warmup):
        fn()
    torch.gcu.synchronize()
    out = []
    for _ in range(n):
        e0 = torch.gcu.Event(enable_timing=True)
        e1 = torch.gcu.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        out.append(round(e0.elapsed_time(e1), 4))
    return out


def entry_bench(tree):
    """That tree's own public benchmark, original protocol."""
    import torch
    sys.path.insert(0, str(Path(tree) / "benchmark"))
    import test_chunk_gla_benchmark as B

    q, k, v, g, kwargs = B._build_inputs(2, 2048, 16, 512, torch.bfloat16)
    fwd = B._bench_ms(lambda: B.flag_attn_chunk_gla(q, k, v, g, **kwargs), 10, 20)
    q, k, v, g_logit, kwargs = B._build_inputs(2, 2048, 16, 512,
                                               torch.bfloat16,
                                               requires_grad=True)
    fb = B._bench_fwd_bwd_ms(B.flag_attn_chunk_gla, q, k, v, g_logit, kwargs,
                             10, 20)
    return {"entry": "benchmark/test_chunk_gla_benchmark.py",
            "protocol": "do_bench(warmup=10, rep=20, median)",
            "fwd_only_ms": round(fwd, 4), "fwd_bwd_ms": round(fb, 4),
            "initial_state": None, "output_final_state": False,
            "loss": "out.sum()"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--expect-sha", required=True)
    ap.add_argument("--fused", type=int, choices=(0, 1), default=0)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--numeric", action="store_true")
    ap.add_argument("--entry", action="store_true")
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    stray = {k: v for k, v in os.environ.items()
             if k.startswith(GLA_PREFIX) and k != SWITCH}
    if stray:
        raise SystemExit(f"SIDE_FAIL: stray GLA switches: {stray}")
    if args.fused:
        # The switch is read from the environment when epilogue.py is imported,
        # so it must be set before the first flag_attn import, not patched in
        # afterwards.  This is the production wiring being exercised.
        os.environ[SWITCH] = "1"
    elif os.environ.get(SWITCH, "0") == "1":
        raise SystemExit(f"SIDE_FAIL: {SWITCH}=1 in the environment but "
                         f"--fused 0 was requested")
    tree = str(Path(args.tree).resolve())
    info = bind()
    ident = tree_identity(tree, args.expect_sha, args.fused)
    base = {"kind": "SIDE_TREE", "fixed": FIXED, **info, **ident,
            "python": sys.version.split()[0],
            "closure": "chunk_gla + pair + backward"}
    print("SIDE_TREE " + json.dumps(base), flush=True)
    if args.selfcheck:
        print("SIDE_TREE_OK", flush=True)
        return 0

    import torch
    base["torch"] = torch.__version__
    if args.entry:
        payload = entry_bench(tree)
        torch.gcu.synchronize()
        print("SIDE_ENTRY " + json.dumps(payload), flush=True)
        return 0

    t = fixed_inputs(FIXED["dtype"])
    fp = fingerprint(t)
    if args.numeric:
        from triton.runtime.jit import JITFunction
        counts, inner = {}, JITFunction.run
        live = {"on": False}

        def counting(self, *a, **kw):
            if live["on"]:
                counts[self.fn.__name__] = counts.get(self.fn.__name__, 0) + 1
            return inner(self, *a, **kw)

        JITFunction.run = counting
        try:
            live["on"] = True
            scalar, tensors = run_step(t, args.fused, capture=True)
            torch.gcu.synchronize()
            live["on"] = False
        finally:
            JITFunction.run = inner
        if args.fused and counts.get("_dot_reduce_kernel", 0) < 1:
            raise SystemExit("SIDE_FAIL: fused column never launched "
                             "_dot_reduce_kernel: " + json.dumps(counts))
        if not args.fused and "_dot_reduce_kernel" in counts:
            raise SystemExit("SIDE_FAIL: eager column launched "
                             "_dot_reduce_kernel: " + json.dumps(counts))
        payload = {"tag": args.tag, "fingerprint": fp, "loss": scalar,
                   "digests": {k: _digest(tensors[k]) for k in TENSORS},
                   "dtypes": {k: str(tensors[k].dtype) for k in TENSORS},
                   "shapes": {k: list(tensors[k].shape) for k in TENSORS},
                   "kernel_calls": sum(counts.values()),
                   "dot_reduce_calls": counts.get("_dot_reduce_kernel", 0),
                   "kernels": dict(sorted(counts.items()))}
        print("SIDE_NUMERIC " + json.dumps(payload), flush=True)
        print("SIDE_NUMERIC_OK", flush=True)
        return 0

    scalar = run_step(t, args.fused)
    torch.gcu.synchronize()
    n = max(args.samples, 1)
    ms = samples(lambda: run_step(t, args.fused), n)
    payload = {"tag": args.tag, "samples": ms,
               "median": round(statistics.median(ms), 4),
               "fingerprint": fp, "loss": scalar}
    print("SIDE_RUN " + json.dumps(payload), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
