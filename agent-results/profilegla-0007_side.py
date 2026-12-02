#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PROFILEGLA-0007 side driver: one tree, one pinned process, raw samples.

Modes
  ``--selfcheck``   tree identity + device only.
  ``--noop-r2``     the traceable re-run of the no-op ceiling control:
                    the official closure and the same closure with every GLA
                    launch skipped are interleaved and reversed *inside one
                    process*, on identical inputs and identical leaf-grad
                    state, 3 rounds x 5 device-event samples per arm,
                    ``JITFunction.run`` restored between arms.
  ``--grad-r2``     narrow attribution of the caller-side backward gap with a
                    dense, identical ``do`` / ``grad_o``: a 2x2 of
                    {stride-0 ``grad_o`` from ``out.sum()`` vs token-dense
                    ``grad_o``} x {``.grad.zero_()`` accumulation vs fresh
                    ``.grad``}, 3 rounds x 5 alternating samples.
  ``--entry``       that tree's own public benchmark, ``do_bench(warmup=10,
                    rep=20, median)`` -- one sample per call, reported
                    separately from every event-sampled row.
  ``--aug``         augmented closure (initial_state/output_final_state kept)
                    eager vs ``epilogue.dot_sum``, one column per process.

Rows are ``PGLA7 {json}`` so a parent can parse them without guessing, and
``--out`` writes the same rows as JSONL (one object per line).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

HOST_DEVICE_INDEX = 4
EXPECTED_PCI = "63:00.0"
GLA_PREFIX = "FLAGGEMS_ENFLAME_GLA_"
FUSED_SWITCH = "FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE"
FIXED = dict(B=2, T=2048, H=16, K=512, V=512, dtype="bf16")
ROUNDS = 3
SAMPLES = 5
SCREEN_SEED = 20261202
TENSORS = ("o", "ht", "dq", "dk", "dv", "dg", "dh0")


# --------------------------------------------------------------------------
# device / identity
# --------------------------------------------------------------------------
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
    return {"device": HOST_DEVICE_INDEX, "pci": pci,
            "host": platform.node(), "pid": os.getpid()}


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_identity(tree, expect_sha):
    import flag_attn
    from flag_attn.runtime.backend._enflame.FLA import chunk_h
    cg = importlib.import_module(
        "flag_attn.runtime.backend._enflame.FLA.gla.chunk_gla")

    pkg = Path(flag_attn.__file__).resolve()
    if not str(pkg).startswith(tree + os.sep):
        raise SystemExit(f"SIDE_FAIL: flag_attn imported from {pkg}, not {tree}")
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
    utils = Path(cg.__file__).parents[1] / "utils.py"
    return {"sha": sha, "head_equals_expect": sha == expect_sha,
            "expect_sha": expect_sha, "ancestor": ancestor,
            "code_diff": diff or "empty", "tree": tree,
            "flag_attn": str(pkg),
            "chunk_gla_sha256": _sha256_file(cg.__file__),
            "chunk_h_sha256": _sha256_file(chunk_h.__file__),
            "utils_sha256": _sha256_file(utils),
            "python": sys.version.split()[0],
            "torch": __import__("torch").__version__,
            "triton": __import__("triton").__version__,
            "triton_f32_default": os.environ.get("TRITON_F32_DEFAULT")}


# --------------------------------------------------------------------------
# inputs / timing
# --------------------------------------------------------------------------
def bench_module(tree):
    if str(Path(tree) / "benchmark") not in sys.path:
        sys.path.insert(0, str(Path(tree) / "benchmark"))
    return importlib.import_module("test_chunk_gla_benchmark")


def official_state(B, dtype=None, seed=None):
    import torch

    if seed is not None:
        # Cross-process numeric comparison needs identical values; the public
        # entry itself is unseeded, so seeding is opt-in and only used by the
        # candidate screen (timing is unaffected: same shape/dtype/ops).
        torch.manual_seed(seed)
    q, k, v, gl, kwargs = B._build_inputs(
        FIXED["B"], FIXED["T"], FIXED["H"], FIXED["K"],
        dtype or torch.bfloat16, requires_grad=True)
    return q, k, v, gl, kwargs


def aug_inputs(seed=42):
    """The archived 0006 augmented workload: h0/do/dht, seed 42."""
    import torch
    import torch.nn.functional as F

    dev = torch.device(f"gcu:{HOST_DEVICE_INDEX}")
    dt = torch.bfloat16
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.rand(FIXED["B"], FIXED["T"], FIXED["H"], FIXED["K"],
                   dtype=torch.float64, generator=gen)
    k = torch.rand(FIXED["B"], FIXED["T"], FIXED["H"], FIXED["K"],
                   dtype=torch.float64, generator=gen)
    v = torch.rand(FIXED["B"], FIXED["T"], FIXED["H"], FIXED["V"],
                   dtype=torch.float64, generator=gen)
    gl = torch.rand(FIXED["B"], FIXED["T"], FIXED["H"], FIXED["K"],
                    dtype=torch.float64, generator=gen)
    g = F.logsigmoid(gl)
    do = torch.randn(FIXED["B"], FIXED["T"], FIXED["H"], FIXED["V"],
                     dtype=torch.float64, generator=gen)
    h0 = torch.rand(FIXED["B"], FIXED["H"], FIXED["K"], FIXED["V"],
                    dtype=torch.float64, generator=gen)
    dht = torch.randn(FIXED["B"], FIXED["H"], FIXED["K"], FIXED["V"],
                      dtype=torch.float64, generator=gen)
    return dict(q=q.to(dt).to(dev).requires_grad_(),
                k=k.to(dt).to(dev).requires_grad_(),
                v=v.to(dt).to(dev).requires_grad_(),
                g=g.to(dt).to(dev).requires_grad_(),
                h0=h0.to(torch.float32).to(dev).requires_grad_(),
                do=do.to(dt).to(dev), dht=dht.to(torch.float32).to(dev),
                scale=FIXED["K"] ** -0.5)


def event(fn):
    import torch

    e0 = torch.gcu.Event(enable_timing=True)
    e1 = torch.gcu.Event(enable_timing=True)
    e0.record()
    fn()
    e1.record()
    e1.synchronize()
    return round(e0.elapsed_time(e1), 4)


def run_arm(fn, samples=SAMPLES, warmup=2):
    import torch

    for _ in range(warmup):
        fn()
    torch.gcu.synchronize()
    out = [event(fn) for _ in range(samples)]
    torch.gcu.synchronize()
    return out


def _med(xs):
    return round(statistics.median(xs), 4)


def host_load():
    try:
        load = os.getloadavg()
    except OSError:
        load = (None, None, None)
    try:
        runnable, total = open("/proc/loadavg").read().split()[3].split("/")
        runnable, total = int(runnable), int(total)
    except Exception:
        runnable = total = None
    return {"load1": load[0], "load5": load[1], "load15": load[2],
            "runnable": runnable, "tasks": total}


# --------------------------------------------------------------------------
# the no-op ceiling control, interleaved and reversed in one process
# --------------------------------------------------------------------------
def noop_rows(tree, expect_sha, info, ident, out_path):
    import torch
    import torch.nn.functional as F
    from triton.runtime.jit import JITFunction

    B = bench_module(tree)
    q, k, v, gl, kwargs = official_state(B)
    params = (q, k, v, gl)
    inner = JITFunction.run
    rows = []

    def emit(kind, **kw):
        row = {"kind": kind, "mode": "noop-r2", "tree": tree,
               "sha": ident["sha"], "device": info["device"],
               "pci": info["pci"], "pid": info["pid"], **kw}
        rows.append(row)
        print("PGLA7 " + json.dumps(row), flush=True)
        if out_path:
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")

    def official_full():
        # byte-for-byte the closure inside _bench_fwd_bwd_ms
        for p in params:
            if p.grad is not None:
                p.grad.zero_()
        g = F.logsigmoid(gl)
        o = B.flag_attn_chunk_gla(q, k, v, g, **kwargs)
        if isinstance(o, tuple):
            o = o[0]
        o.sum().backward()

    def official_fresh():
        for p in params:
            p.grad = None
        g = F.logsigmoid(gl)
        o = B.flag_attn_chunk_gla(q, k, v, g, **kwargs)
        if isinstance(o, tuple):
            o = o[0]
        o.sum().backward()

    t = aug_inputs()
    aug_params = (t["q"], t["k"], t["v"], t["g"], t["h0"])

    def aug_full():
        for p in aug_params:
            if p.grad is not None:
                p.grad.zero_()
        o, ht = B.flag_attn_chunk_gla(
            q=t["q"], k=t["k"], v=t["v"], g=t["g"], scale=t["scale"],
            initial_state=t["h0"], output_final_state=True, cu_seqlens=None)
        loss = (o * t["do"]).sum() + (ht * t["dht"]).sum()
        loss.backward()

    def aug_fresh():
        for p in aug_params:
            p.grad = None
        o, ht = B.flag_attn_chunk_gla(
            q=t["q"], k=t["k"], v=t["v"], g=t["g"], scale=t["scale"],
            initial_state=t["h0"], output_final_state=True, cu_seqlens=None)
        loss = (o * t["do"]).sum() + (ht * t["dht"]).sum()
        loss.backward()

    # Compile every kernel once, through the *real* run, before any arm runs.
    counts = {"real": 0, "skipped": 0, "live": None}

    def counting(self, *a, **kw):
        if counts["live"] is not None:
            counts[counts["live"]] += 1
        return inner(self, *a, **kw)

    def skipping(self, *a, **kw):
        if counts["live"] is not None:
            counts[counts["live"]] += 1
        return None

    arms_all = [
        ("official_accumulate", official_full),
        ("official_fresh", official_fresh),
        ("aug_accumulate", aug_full),
        ("aug_fresh", aug_fresh),
    ]
    JITFunction.run = counting
    census, feasible = {}, {}
    try:
        for name, fn in arms_all:
            fn()
        torch.gcu.synchronize()
        counts["live"] = "real"
        for name, fn in arms_all:
            counts["real"] = 0
            fn()
            torch.gcu.synchronize()
            census[name] = counts["real"]
        counts["live"] = None
    finally:
        JITFunction.run = inner
    # Is the all-kernels-skipped arm even runnable for each closure?  A closure
    # that raises with every launch skipped cannot contribute a ceiling row, and
    # that has to be recorded rather than silently dropped.
    for name, fn in arms_all:
        JITFunction.run = skipping
        try:
            counts["live"] = "skipped"
            counts["skipped"] = 0
            fn()
            torch.gcu.synchronize()
            feasible[name] = {"ok": True, "skipped": counts["skipped"]}
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            feasible[name] = {"ok": False,
                              "error": f"{exc.__class__.__name__}: {exc}",
                              "skipped": counts["skipped"]}
        finally:
            JITFunction.run = inner
            counts["live"] = None
    emit("CENSUS", launches_per_step=census, noop_feasible=feasible,
         skipped_per_step={k: v.get("skipped") for k, v in feasible.items()},
         load=host_load())

    arms = [(name, fn) for name, fn in arms_all if feasible[name]["ok"]]
    if not arms:
        raise SystemExit("SIDE_FAIL: no closure survives the all-skipped arm")
    raw = {name: {"real": [], "noop": [], "skipped": []}
           for name, _ in arms}
    # round order is reversed every round: real->noop, then noop->real
    order = []
    for r in range(ROUNDS):
        order.append(list(arms) if r % 2 == 0 else list(reversed(arms)))
    for r, arm_order in enumerate(order):
        for name, fn in arm_order:
            for arm in (("real", "noop") if r % 2 == 0 else ("noop", "real")):
                # One untimed call + run_arm's 2 warmups + 5 samples == the
                # 8 closure calls of the archived control (17 launches each,
                # 136 skipped), so this row is directly comparable.
                if arm == "real":
                    JITFunction.run = inner
                    try:
                        fn()
                        ms = run_arm(fn)
                    finally:
                        JITFunction.run = inner
                    raw[name]["real"] += ms
                    emit("SAMPLE", arm="real", closure=name, round=r,
                         samples=ms, median=_med(ms), load=host_load())
                else:
                    counts["live"] = "skipped"
                    counts["skipped"] = 0
                    JITFunction.run = skipping
                    try:
                        fn()
                        ms = run_arm(fn)
                    finally:
                        JITFunction.run = inner
                        counts["live"] = None
                    skipped = counts["skipped"]
                    raw[name]["noop"] += ms
                    raw[name]["skipped"].append(skipped)
                    emit("SAMPLE", arm="noop", closure=name, round=r,
                         samples=ms, median=_med(ms), skipped=skipped,
                         skipped_per_call=round(skipped / 8, 2),
                         load=host_load())

    summary = {}
    for name, _ in arms:
        real = raw[name]["real"]
        noop = raw[name]["noop"]
        per_round_real = [real[i * SAMPLES:(i + 1) * SAMPLES]
                          for i in range(ROUNDS)]
        per_round_noop = [noop[i * SAMPLES:(i + 1) * SAMPLES]
                          for i in range(ROUNDS)]
        rm = [_med(x) for x in per_round_real]
        nm = [_med(x) for x in per_round_noop]
        closure_ms, noop_ms = _med(real), _med(noop)
        ceiling = 1 - noop_ms / closure_ms
        spread = (max(rm) - min(rm)) / statistics.median(rm)
        # sign agreement: does every round reproduce the sign of the pooled
        # ceiling?  A pooled number whose sign flips per round is noise.
        signs = {1 if (1 - b / a) > 0 else (-1 if (1 - b / a) < 0 else 0)
                 for a, b in zip(rm, nm)}
        summary[name] = {
            "real_samples": real, "noop_samples": noop,
            "real_median_ms": closure_ms, "noop_median_ms": noop_ms,
            "ceiling": round(ceiling, 5),
            "ceiling_pct": round(ceiling * 100, 3),
            "round_real_median_ms": rm, "round_noop_median_ms": nm,
            "round_ceiling_pct": [round((1 - b / a) * 100, 3)
                                  for a, b in zip(rm, nm)],
            "round_spread_of_real": round(spread, 4),
            "sign_consistent_across_rounds": len(signs) == 1,
            "skipped_per_step": raw[name]["skipped"][0],
            "skipped_per_call": raw[name]["skipped"][0] // (SAMPLES + 3),
        }
    emit("SUMMARY", arms=summary, rounds=ROUNDS, samples=SAMPLES,
         census=census, feasible=feasible,
         ceiling_definition="1 - median(noop)/median(real), pooled over all "
                            "rounds, same process, arms interleaved and "
                            "reversed",
         load=host_load())
    return summary


# --------------------------------------------------------------------------
# dense-do / leaf-grad attribution
# --------------------------------------------------------------------------
def grad_rows(tree, expect_sha, info, ident, out_path):
    import torch
    import torch.nn.functional as F

    B = bench_module(tree)
    q, k, v, gl, kwargs = official_state(B)
    params = (q, k, v, gl)
    rows = []

    def emit(kind, **kw):
        row = {"kind": kind, "mode": "grad-r2", "tree": tree,
               "sha": ident["sha"], "device": info["device"],
               "pci": info["pci"], "pid": info["pid"], **kw}
        rows.append(row)
        print("PGLA7 " + json.dumps(row), flush=True)
        if out_path:
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")

    def zero():
        for p in params:
            if p.grad is not None:
                p.grad.zero_()

    def fresh():
        for p in params:
            p.grad = None

    def fwd():
        g = F.logsigmoid(gl)
        o = B.flag_attn_chunk_gla(q, k, v, g, **kwargs)
        return o[0] if isinstance(o, tuple) else o

    dense_go = [None]

    def accumulate_sum():
        zero()
        fwd().sum().backward()

    def fresh_sum():
        fresh()
        fwd().sum().backward()

    def accumulate_dense():
        zero()
        torch.autograd.backward([fwd()], [dense_go[0]])

    def fresh_dense():
        fresh()
        torch.autograd.backward([fwd()], [dense_go[0]])

    # one binary-identical dense grad_o, allocated outside every timed region
    o = fwd()
    dense_go[0] = torch.ones_like(o)

    # what chunk_gla's backward actually receives per arm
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

    for tag, runner in (("sum", lambda: Grab.apply(fwd()).sum().backward()),
                        ("dense", lambda: torch.autograd.backward(
                            [Grab.apply(fwd())], [dense_go[0]]))):
        zero()
        runner()
        torch.gcu.synchronize()
        emit("GRAD_O", arm=tag, grad_o=dict(seen))
        seen.clear()

    for fn in (accumulate_sum, fresh_sum, accumulate_dense, fresh_dense):
        fn()
    torch.gcu.synchronize()

    arms = [("accumulate_sum", accumulate_sum), ("fresh_sum", fresh_sum),
            ("accumulate_dense", accumulate_dense),
            ("fresh_dense", fresh_dense)]
    raw = {name: [] for name, _ in arms}
    for r in range(ROUNDS):
        order = list(arms) if r % 2 == 0 else list(reversed(arms))
        for name, fn in order:
            ms = run_arm(fn)
            raw[name] += ms
            emit("SAMPLE", closure=name, round=r, samples=ms,
                 median=_med(ms), load=host_load())

    med = {k: _med(v) for k, v in raw.items()}
    accum_sum, fresh_sum = med["accumulate_sum"], med["fresh_sum"]
    accum_dense, fresh_dense = med["accumulate_dense"], med["fresh_dense"]
    ratio_accum_fresh = accum_sum / fresh_sum
    ratio_accum_fresh_dense = accum_dense / fresh_dense
    stride0_cost = accum_sum - accum_dense
    summary = {
        "medians_ms": med, "samples_ms": raw,
        "accumulate_over_fresh": round(ratio_accum_fresh, 4),
        "accumulate_over_fresh_dense": round(ratio_accum_fresh_dense, 4),
        "fresh_over_accumulate": round(fresh_sum / accum_sum, 4),
        "stride0_minus_dense_ms": round(stride0_cost, 4),
        "stride0_minus_dense_pct": round(100 * stride0_cost / accum_sum, 3),
        "dense_over_stride0_ms": round(accum_dense - accum_sum, 4),
        "hypothesis": "the 350-440 ms backward gap is leaf .grad.add_ on a "
                      "stride-0 grad_o broadcast, not do.contiguous()",
        "falsified_if": "accumulate/fresh < 1.5 or fresh/accumulate >= 0.8 "
                        "(either makes the accumulation hypothesis untenable)",
        "falsified": bool(ratio_accum_fresh < 1.5
                          or fresh_sum / accum_sum >= 0.8),
        "do_contiguous_share_pct": round(
            0.3485 * 100 / accum_sum, 5),
        "do_contiguous_note": "dense do.contiguous() measured 0.0117 ms, "
                              "stride-0 materialisation 0.3485 ms in this "
                              "round's probe (/tmp/pgla7_probe1.json); both "
                              "are <0.1% of the accumulate gap",
        "load": host_load(),
    }
    emit("SUMMARY", **summary)
    return summary


# --------------------------------------------------------------------------
# public entry (single do_bench sample) and augmented column
# --------------------------------------------------------------------------
def entry_rows(tree, info, ident):
    import torch
    import torch.nn.functional as F

    B = bench_module(tree)
    q, k, v, g, kwargs = B._build_inputs(
        FIXED["B"], FIXED["T"], FIXED["H"], FIXED["K"], torch.bfloat16)
    fwd = [round(B._bench_ms(lambda: B.flag_attn_chunk_gla(q, k, v, g, **kwargs),
                             10, 20), 4) for _ in range(ROUNDS)]
    del q, k, v, g
    q, k, v, gl, kwargs = official_state(B)
    # Each _bench_fwd_bwd_ms call is one do_bench sample (warmup/rep are ms
    # budgets, not counts).  Repeated calls give its run-to-run drift, which is
    # reported as its own column and never mixed with the event samples.
    fb = [round(B._bench_fwd_bwd_ms(B.flag_attn_chunk_gla, q, k, v, gl, kwargs,
                                    10, 20), 4) for _ in range(ROUNDS)]
    row = {"kind": "ENTRY", "mode": "entry", "tree": tree,
           "sha": ident["sha"], "device": info["device"], "pci": info["pci"],
           "entry": "benchmark/test_chunk_gla_benchmark.py",
           "protocol": "do_bench(warmup=10, rep=20, return_mode=median)",
           "n_samples_per_call": 1, "repeats": ROUNDS,
           "fwd_only_ms_samples": fwd, "fwd_only_ms": _med(fwd),
           "fwd_bwd_ms_samples": fb, "fwd_bwd_ms": _med(fb),
           "fwd_bwd_spread_pct": round(100 * (max(fb) - min(fb)) / _med(fb), 3),
           "initial_state": None, "output_final_state": False,
           "loss": "out.sum()", "load": host_load()}
    print("PGLA7 " + json.dumps(row), flush=True)
    return row


def aug_rows(tree, info, ident, fused):
    import torch
    import torch.nn.functional as F

    if fused:
        from flag_attn.runtime.backend._enflame.FLA.gla import epilogue
        if not bool(epilogue.FUSED_EPILOGUE_ENABLED):
            raise SystemExit("SIDE_FAIL: fused column without the module flag")
        dot_sum = epilogue.dot_sum
    else:
        from flag_attn.runtime.backend._enflame.FLA.gla import epilogue
        if bool(getattr(epilogue, "FUSED_EPILOGUE_ENABLED", False)):
            raise SystemExit("SIDE_FAIL: eager column with the module flag on")
        dot_sum = None

    from flag_attn import chunk_gla

    t = aug_inputs()
    params = (t["q"], t["k"], t["v"], t["g"], t["h0"])

    def step():
        for p in params:
            if p.grad is not None:
                p.grad.zero_()
        o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"],
                          scale=t["scale"], initial_state=t["h0"],
                          output_final_state=True, cu_seqlens=None)
        if dot_sum is not None:
            loss = dot_sum(o, t["do"]) + dot_sum(ht, t["dht"])
        else:
            loss = (o * t["do"]).sum() + (ht * t["dht"]).sum()
        loss.backward()
        return o, ht

    o, ht = step()
    torch.gcu.synchronize()
    dig = {"o": _digest(o), "ht": _digest(ht)}
    for name, tensor in (("dq", t["q"]), ("dk", t["k"]), ("dv", t["v"]),
                         ("dg", t["g"]), ("dh0", t["h0"])):
        dig[name] = _digest(tensor.grad)

    samples = []
    for r in range(ROUNDS):
        ms = run_arm(step)
        samples += ms
        row = {"kind": "SAMPLE", "mode": "aug", "fused": bool(fused),
               "tree": tree, "sha": ident["sha"], "device": info["device"],
               "pci": info["pci"], "round": r, "samples": ms,
               "median": _med(ms), "load": host_load()}
        print("PGLA7 " + json.dumps(row), flush=True)
    out = {"kind": "SUMMARY", "mode": "aug", "fused": bool(fused),
           "tree": tree, "sha": ident["sha"], "samples_ms": samples,
           "median_ms": _med(samples), "digests": dig,
           "load": host_load()}
    print("PGLA7 " + json.dumps(out), flush=True)
    return out


def _rel_rms(a, b):
    import torch

    d = (a.float() - b.float()).pow(2).mean().sqrt()
    r = b.float().pow(2).mean().sqrt()
    return float(d / r) if float(r) > 0 else float("inf")


def screen_rows(tree, info, ident, arm, ref_path, *, reference_only=False):
    """One candidate dispatch on the main measured shape.

    Returns the official closure's 3x5 event samples, the per-kernel census and
    the leaf-gradient digests, so the parent can rank candidates and reject any
    that is not numerically equivalent to the reference arm.
    """
    import torch
    import torch.nn.functional as F
    from triton.runtime.jit import JITFunction

    B = bench_module(tree)
    q, k, v, gl, kwargs = official_state(B, seed=SCREEN_SEED)
    params = (q, k, v, gl)

    def full():
        for p in params:
            if p.grad is not None:
                p.grad.zero_()
        g = F.logsigmoid(gl)
        o = B.flag_attn_chunk_gla(q, k, v, g, **kwargs)
        if isinstance(o, tuple):
            o = o[0]
        o.sum().backward()

    if reference_only:
        full()
        torch.gcu.synchronize()
        refs = {name: p.grad.detach().cpu()
                for name, p in zip(("dq", "dk", "dv", "dg"), params)}
        if not all(torch.isfinite(g).all().item() for g in refs.values()):
            raise SystemExit("SIDE_FAIL: reference contains nonfinite gradients")
        with open(ref_path, "xb") as output:
            torch.save(refs, output)
        row = {"kind": "REFERENCE", "sha": ident["sha"], "input_seed": SCREEN_SEED,
               "gradients": sorted(refs), "reference_sha256": _sha256_file(ref_path)}
        print("PGLA7 " + json.dumps(row), flush=True)
        return row

    inner = JITFunction.run
    counts, names, live = {}, {}, {"on": False}

    def counting(self, *a, **kw):
        if live["on"]:
            nm = self.fn.__name__
            counts[nm] = counts.get(nm, 0) + 1
            names[nm] = True
        return inner(self, *a, **kw)

    full()
    torch.gcu.synchronize()
    JITFunction.run = counting
    try:
        live["on"] = True
        full()
        torch.gcu.synchronize()
        live["on"] = False
    finally:
        JITFunction.run = inner
    launches = sum(counts.values())

    grads = {name: p.grad.detach().clone()
             for name, p in zip(("dq", "dk", "dv", "dg"), params)}
    for p in params:
        p.grad = None

    samples = []
    for r in range(ROUNDS):
        ms = run_arm(full)
        samples += ms
        print("PGLA7 " + json.dumps(
            {"kind": "SAMPLE", "mode": "screen", "arm": arm, "round": r,
             "tree": tree, "sha": ident["sha"], "device": info["device"],
             "pci": info["pci"], "samples": ms, "median": _med(ms),
             "load": host_load()}), flush=True)

    cmp = {}
    if ref_path and Path(ref_path).is_file():
        ref = torch.load(ref_path, map_location="cpu", weights_only=True)
        for name, g in grads.items():
            cmp[name] = {"rel_rms": _rel_rms(g.cpu(), ref[name]),
                         "allclose_bf16": bool(torch.allclose(
                             g.cpu().float(), ref[name].float(),
                             rtol=2e-2, atol=2e-2))}
    out = {"kind": "SUMMARY", "mode": "screen", "arm": arm, "tree": tree,
           "sha": ident["sha"], "device": info["device"], "pci": info["pci"],
           "flags": {k: v for k, v in os.environ.items()
                     if k.startswith(GLA_PREFIX) or k == "TRITON_F32_DEFAULT"},
           "samples_ms": samples, "median_ms": _med(samples),
           "input_seed": SCREEN_SEED, "input_recipe": "_build_inputs"
           "(2,2048,16,512,bf16) after torch.manual_seed, grads via "
           "out.sum().backward()",
           "launches": launches, "kernels": dict(sorted(counts.items())),
           "compare": cmp,
           "finite": all(bool(torch.isfinite(g).all()) for g in grads.values()),
           "load": host_load()}
    if not ref_path or not Path(ref_path).is_file():
        torch.save({name: g.cpu() for name, g in grads.items()}, ref_path)
        out["wrote_reference"] = ref_path
    print("PGLA7 " + json.dumps(out), flush=True)
    return out


def _digest(tensor):
    import torch

    x = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(tuple(x.shape)).encode())
    h.update(str(x.dtype).encode())
    h.update(x.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--expect-sha", required=True)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--noop-r2", action="store_true")
    ap.add_argument("--grad-r2", action="store_true")
    ap.add_argument("--entry", action="store_true")
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--fused", type=int, choices=(0, 1), default=0)
    ap.add_argument("--screen", default=None)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--write-reference", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    # --screen exists precisely to try dispatch switches, one per process, so
    # there a switch is the variable under test rather than contamination.  It
    # is recorded in the row; every other mode keeps the strict check.
    stray = {k: v for k, v in os.environ.items()
             if k.startswith(GLA_PREFIX) and k != FUSED_SWITCH}
    if stray and not args.screen:
        raise SystemExit(f"SIDE_FAIL: stray GLA switches: {stray}")
    # epilogue.py reads the switch at import time, so it must be set before the
    # first flag_attn import in this process (bind()/tree_identity() below).
    if args.aug and args.fused:
        os.environ[FUSED_SWITCH] = "1"
    elif os.environ.get(FUSED_SWITCH, "0") == "1" and not args.screen:
        raise SystemExit(f"SIDE_FAIL: {FUSED_SWITCH}=1 in the environment but "
                         f"--aug --fused 1 was not requested")
    tree = str(Path(args.tree).resolve())
    info = bind()
    ident = tree_identity(tree, args.expect_sha)
    base = {"kind": "TREE", **info, **ident, "fixed": FIXED,
            "rounds": ROUNDS, "samples": SAMPLES}
    print("PGLA7 " + json.dumps(base), flush=True)
    if args.out and not (args.noop_r2 or args.grad_r2):
        pass
    if args.selfcheck:
        print("PGLA7_SELFCHECK_OK", flush=True)
        return 0
    if args.noop_r2:
        noop_rows(tree, args.expect_sha, info, ident, args.out)
        print("PGLA7_NOOP_OK", flush=True)
        return 0
    if args.grad_r2:
        grad_rows(tree, args.expect_sha, info, ident, args.out)
        print("PGLA7_GRAD_OK", flush=True)
        return 0
    if args.entry:
        entry_rows(tree, info, ident)
        print("PGLA7_ENTRY_OK", flush=True)
        return 0
    if args.aug:
        aug_rows(tree, info, ident, args.fused)
        print("PGLA7_AUG_OK", flush=True)
        return 0
    if args.write_reference:
        if not args.ref or args.screen:
            ap.error("--write-reference requires --ref and the default dispatch")
        screen_rows(tree, info, ident, "default", args.ref, reference_only=True)
        return 0
    if args.screen:
        screen_rows(tree, info, ident, args.screen, args.ref)
        print("PGLA7_SCREEN_OK", flush=True)
        return 0
    raise SystemExit("SIDE_FAIL: no mode requested")


if __name__ == "__main__":
    sys.exit(main())
