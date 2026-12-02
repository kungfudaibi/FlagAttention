#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PROFILEGLA-0006 side driver: one tree, one closure, one fresh process.

Every timed column of this round is produced here, in its own interpreter,
because two ``flag_attn`` trees cannot be imported into one process:

    PYTHONPATH=<tree>/src:<tree>:/opt/flagtree

The driver refuses to run unless ``flag_attn`` really came from ``--tree``,
that checkout's HEAD is ``--expect-sha`` (or a descendant with a byte-identical
``src/tests/benchmark``), and the process is bound to GCU 4 / PCI ``63:00.0``.

Modes
  ``--selfcheck``   tree identity only.
  ``--numeric``     augmented closure, one step: loss, input digest, digests.
  ``--samples N``   augmented closure ``chunk_gla + (o*do).sum() +
                    (ht*dht).sum() + backward``, one round of N device-event
                    samples (warmup 2).
  ``--entry N``     that tree's own ``benchmark/test_chunk_gla_benchmark.py``:
                    the public ``do_bench(warmup=10, rep=20, median)`` numbers
                    *and* N device-event samples of the very same official
                    closure (zero grads -> logsigmoid -> chunk_gla ->
                    out.sum().backward()).  ``do_bench`` spends its 10/20 as
                    millisecond budgets, so it records exactly one sample; the
                    event samples add resolution without changing the closure.
  ``--phases``      official closure decomposed into device-event phases plus a
                    per-launch census with grid / warps / stages / constexpr.

Every payload line is ``TAG {json}`` so the parent parses without guessing.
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
    if not fused and expect_sha == "090b87f9856d851963fa9177494a27f36c3d465c" \
            and epi.exists():
        raise SystemExit(f"SIDE_FAIL: baseline tree unexpectedly has {epi}")
    if fused:
        if not bool(_epi().FUSED_EPILOGUE_ENABLED):
            raise SystemExit(f"SIDE_FAIL: {SWITCH}=1 but the module flag "
                             f"FUSED_EPILOGUE_ENABLED is False")
    elif epi.exists() and bool(_epi().FUSED_EPILOGUE_ENABLED):
        raise SystemExit("SIDE_FAIL: switch on for an eager column")
    flag = bool(_epi().FUSED_EPILOGUE_ENABLED) if epi.exists() else None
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


def _bench_module(tree):
    if str(Path(tree) / "benchmark") not in sys.path:
        sys.path.insert(0, str(Path(tree) / "benchmark"))
    return importlib.import_module("test_chunk_gla_benchmark")


def _official_state(B, dtype, requires_grad=True):
    import torch
    q, k, v, gl, kwargs = B._build_inputs(2, 2048, 16, 512, dtype,
                                          requires_grad=requires_grad)
    return q, k, v, gl, kwargs


def entry_bench(tree, n):
    """That tree's public benchmark, plus comparable event samples."""
    import torch
    import torch.nn.functional as F

    B = _bench_module(tree)
    q, k, v, g, kwargs = B._build_inputs(2, 2048, 16, 512, torch.bfloat16)
    fwd = B._bench_ms(lambda: B.flag_attn_chunk_gla(q, k, v, g, **kwargs), 10, 20)
    del q, k, v, g
    q, k, v, gl, kwargs = _official_state(B, torch.bfloat16)
    fb = B._bench_fwd_bwd_ms(B.flag_attn_chunk_gla, q, k, v, gl, kwargs, 10, 20)

    params = (q, k, v, gl)

    def closure():
        # byte-for-byte the closure inside _bench_fwd_bwd_ms
        for p in params:
            if p.grad is not None:
                p.grad.zero_()
        gg = F.logsigmoid(gl)
        out = B.flag_attn_chunk_gla(q, k, v, gg, **kwargs)
        if isinstance(out, tuple):
            out = out[0]
        out.sum().backward()

    closure()
    torch.gcu.synchronize()
    ms = samples(closure, n)
    # grad_o that chunk_gla's backward actually receives from out.sum()
    seen = {}

    class Grab(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, go):
            seen.update(stride=list(go.stride()),
                        contiguous=bool(go.is_contiguous()),
                        storage_bytes=go.untyped_storage().nbytes(),
                        dtype=str(go.dtype), numel=go.numel())
            return go

    o = Grab.apply(B.flag_attn_chunk_gla(q, k, v, F.logsigmoid(gl), **kwargs)[0])
    o.sum().backward()
    torch.gcu.synchronize()
    return {"entry": "benchmark/test_chunk_gla_benchmark.py",
            "protocol": "do_bench(warmup=10, rep=20, median)",
            "fwd_only_ms": round(fwd, 4), "fwd_bwd_ms": round(fb, 4),
            "official_samples_ms": ms,
            "official_median_ms": round(statistics.median(ms), 4),
            "initial_state": None, "output_final_state": False,
            "loss": "out.sum()", "grad_o": seen,
            "n_yielded_by_do_bench": 1}


def _constexpr(jit, args, kwargs):
    """Compile-time scalars of the launch; tensors are reduced to their dtype."""
    out = {}
    for param, val in zip(getattr(jit, "params", []), args):
        name = getattr(param, "name", None)
        if name is None:
            continue
        if isinstance(val, (bool, int, float, str)) or val is None:
            out[name] = val
        elif hasattr(val, "dtype"):
            out[name] = f"tensor:{val.dtype}"
    for name, val in kwargs.items():
        if name in ("num_warps", "num_stages", "grid", "warmup"):
            continue
        if isinstance(val, (bool, int, float, str)) or val is None:
            out.setdefault(name, val)
    keep = {k: v for k, v in out.items()
            if isinstance(v, (bool, int, float, str)) or v is None}
    return keep


def phases(tree, B):
    """Official closure by device events, plus per-launch census + geometry."""
    import torch
    import torch.nn.functional as F
    from triton.runtime.jit import JITFunction

    q, k, v, gl, kwargs = _official_state(B, torch.bfloat16)
    params = (q, k, v, gl)
    rec = {}
    bwd_bracket = {"ms": None}

    def zero():
        for p in params:
            if p.grad is not None:
                p.grad.zero_()

    def logsig():
        return F.logsigmoid(gl)

    def fwd():
        g = F.logsigmoid(gl).detach()
        return B.flag_attn_chunk_gla(q.detach(), k.detach(), v.detach(), g,
                                     **kwargs)

    def full():
        zero()
        g = logsig()
        out = B.flag_attn_chunk_gla(q, k, v, g, **kwargs)
        if isinstance(out, tuple):
            out = out[0]
        loss = out.sum()
        loss.backward()

    for _ in range(2):
        full()
    torch.gcu.synchronize()

    def ev(fn, n=5):
        return samples(fn, n)

    rec["zero4"] = ev(zero)
    rec["logsigmoid"] = ev(logsig)
    rec["fwd"] = ev(fwd)
    g = F.logsigmoid(gl).detach()
    o = B.flag_attn_chunk_gla(q.detach(), k.detach(), v.detach(), g, **kwargs)
    if isinstance(o, tuple):
        o = o[0]
    rec["sum"] = ev(lambda: o.sum())

    def bwd_accumulate():
        zero()
        gg = F.logsigmoid(gl)
        oo = B.flag_attn_chunk_gla(q, k, v, gg, **kwargs)
        if isinstance(oo, tuple):
            oo = oo[0]
        e0 = torch.gcu.Event(enable_timing=True)
        e1 = torch.gcu.Event(enable_timing=True)
        e0.record(); oo.sum().backward(); e1.record(); e1.synchronize()
        bwd_bracket["ms"] = round(e0.elapsed_time(e1), 4)

    def bwd_fresh():
        for p in params:
            p.grad = None
        gg = F.logsigmoid(gl)
        oo = B.flag_attn_chunk_gla(q, k, v, gg, **kwargs)
        if isinstance(oo, tuple):
            oo = oo[0]
        e0 = torch.gcu.Event(enable_timing=True)
        e1 = torch.gcu.Event(enable_timing=True)
        e0.record(); oo.sum().backward(); e1.record(); e1.synchronize()
        bwd_bracket["ms"] = round(e0.elapsed_time(e1), 4)

    def gather(fn, n=5):
        fn(); fn()
        torch.gcu.synchronize()
        out, inside = [], []
        for _ in range(n):
            fn()
            out.append(bwd_bracket["ms"])
        torch.gcu.synchronize()
        return out

    rec["backward_accumulate"] = gather(bwd_accumulate)
    rec["backward_fresh"] = gather(bwd_fresh)
    rec["closure_accumulate"] = ev(full)
    rec["grads_present_after_full"] = all(p.grad is not None for p in params)

    def closure_fresh():
        for p in params:
            p.grad = None
        gg = F.logsigmoid(gl)
        oo = B.flag_attn_chunk_gla(q, k, v, gg, **kwargs)
        if isinstance(oo, tuple):
            oo = oo[0]
        oo.sum().backward()

    rec["closure_fresh"] = ev(closure_fresh)

    # per-launch census with the same official closure
    inner = JITFunction.run
    launches = []

    def patched(self, *a, **kw):
        nw = kw.get("num_warps")
        ns = kw.get("num_stages")
        grid = kw.get("grid")
        e0 = torch.gcu.Event(enable_timing=True)
        e1 = torch.gcu.Event(enable_timing=True)
        e0.record()
        try:
            return inner(self, *a, **kw)
        finally:
            e1.record()
            launches.append({"name": self.fn.__name__,
                             "grid": list(grid) if isinstance(grid, tuple) else str(grid),
                             "num_warps": nw, "num_stages": ns,
                             "constexpr": _constexpr(self, a, kw),
                             "a": e0, "b": e1})

    JITFunction.run = patched
    try:
        full()
        torch.gcu.synchronize()
        launches.clear()
        full()
        torch.gcu.synchronize()
        for row in launches:
            row["ms"] = round(row["a"].elapsed_time(row["b"]), 4)
            row.pop("a"); row.pop("b")
    finally:
        JITFunction.run = inner
    agg = {}
    for row in launches:
        key = (row["name"], str(row["grid"]), row["num_warps"], row["num_stages"])
        cur = agg.setdefault(key, {"kernel": row["name"], "grid": row["grid"],
                                   "num_warps": row["num_warps"],
                                   "num_stages": row["num_stages"],
                                   "constexpr": row["constexpr"],
                                   "n": 0, "samples": []})
        cur["n"] += 1
        cur["samples"].append(row["ms"])
    table = sorted(agg.values(), key=lambda r: -sum(r["samples"]))
    for row in table:
        row["total_ms"] = round(sum(row["samples"]), 4)
        row["median_ms"] = round(statistics.median(row["samples"]), 4)
    rec["dispatch"] = table
    rec["dispatch_total_ms"] = round(sum(r["total_ms"] for r in table), 4)
    rec["dispatch_launches"] = len(launches)

    # Idealised control: keep the whole official closure (autograd, eager
    # pointwise, .grad accumulation, out.sum()) but skip every GLA kernel.
    # Whatever this still costs is the *caller-side floor*; no kernel-side
    # optimisation can go below it, so it bounds the reachable gain.
    calls = {"n": 0}

    def skip(self, *a, **kw):
        calls["n"] += 1
        return None

    JITFunction.run = skip
    try:
        try:
            full()
            torch.gcu.synchronize()
            rec["noop_closure"] = samples(full, 5)
            rec["noop_ok"] = True
        except Exception as exc:  # garbage inputs, shape-driven control flow
            rec["noop_closure"] = None
            rec["noop_ok"] = False
            rec["noop_error"] = f"{exc.__class__.__name__}: {exc}"
    finally:
        JITFunction.run = inner
    rec["noop_launches_skipped"] = calls["n"]
    rec["grad_o"] = None
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--expect-sha", required=True)
    ap.add_argument("--fused", type=int, choices=(0, 1), default=0)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--numeric", action="store_true")
    ap.add_argument("--entry", type=int, default=0)
    ap.add_argument("--phases", action="store_true")
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    stray = {k: v for k, v in os.environ.items()
             if k.startswith(GLA_PREFIX) and k != SWITCH}
    if stray:
        raise SystemExit(f"SIDE_FAIL: stray GLA switches: {stray}")
    if args.fused:
        # The switch is read from the environment when epilogue.py is imported,
        # so it must be set before the first flag_attn import.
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
        B = _bench_module(tree)
        payload = entry_bench(tree, args.entry)
        torch.gcu.synchronize()
        print("SIDE_ENTRY " + json.dumps(payload), flush=True)
        return 0
    if args.phases:
        B = _bench_module(tree)
        payload = phases(tree, B)
        torch.gcu.synchronize()
        print("SIDE_PHASES " + json.dumps(payload), flush=True)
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
