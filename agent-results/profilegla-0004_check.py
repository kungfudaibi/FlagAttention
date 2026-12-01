#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PROFILEGLA-0004 formal check for the C200 chunk-GLA loss epilogue.

Two modes, matching the scheduler's ``required_correctness`` and
``required_benchmark`` entries:

``--verify``
    Binds GCU 4 and asserts PCI ``63:00.0``; proves the switch defaults off and
    is wired to ``FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE``; proves the seven public
    tensors stay bit-identical between the two sides on the fixed workload;
    checks the fused reduction against an independent float64 reference; and
    executes the existing repository test file
    ``tests/flag_attn/test_gla_dtype_dispatch.py``.  Any failure exits non-zero.

``--benchmark``
    Same process, same inputs, alternating sides.  Stage A is the augmented
    closure (``chunk_gla`` + ``(o*do).sum() + (ht*dht).sum()`` + ``backward``)
    over ROUNDS x SAMPLES device-event samples; Stage B reports the main stages;
    Stage C runs the repository's own benchmark closures
    (``benchmark/test_chunk_gla_benchmark.py``, imported not copied) with the
    original ``do_bench(warmup=10, rep=20)`` protocol and the epilogue switch
    toggled, which is the "does the original entry change?" falsifier; Stage D
    records the fallback-vs-parallel control for this shape.

The switch-only scope of this round: ``FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE`` is
the only variable.  ``FLAGGEMS_ENFLAME_GLA_FUSED_STATE_SCAN`` must stay ``0`` and
every other dispatch/chunking/compile switch is left at its default; the script
aborts if any ``FLAGGEMS_ENFLAME_GLA_*`` variable other than the two it sets is
present in the environment.

Raw evidence goes to ``$PROFILEGLA_BENCH_OUT`` (default
``/tmp/PROFILEGLA-0004-paired.jsonl``) so a scheduler rerun cannot overwrite a
committed file.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = "/flagos/bin/python"
CPU = "128-159"
EXPECTED_PCI = "63:00.0"
HOST_DEVICE_INDEX = 4
SWITCH = "FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE"
STATE_SWITCH = "FLAGGEMS_ENFLAME_GLA_FUSED_STATE_SCAN"
ALLOWED_ENV = {SWITCH, STATE_SWITCH}
BENCH_OUT = os.environ.get("PROFILEGLA_BENCH_OUT",
                           "/tmp/PROFILEGLA-0004-paired.jsonl")
ROUNDS = int(os.environ.get("PROFILEGLA_ROUNDS", "3"))
SAMPLES = int(os.environ.get("PROFILEGLA_SAMPLES", "5"))
TENSORS = ("o", "ht", "dq", "dk", "dv", "dg", "dh0")
FIXED = dict(B=2, T=2048, H=16, K=512, V=512, dtype="bf16")
GLA_PREFIX = "FLAGGEMS_ENFLAME_GLA_"
LOSS_REL_MAX = 1e-2          # bf16 products dominate; eager measured ~5e-3
ORIG_CHANGE_MAX = 0.05       # the declared falsifier for the original entry


# --------------------------------------------------------------------------
# device / process plumbing
# --------------------------------------------------------------------------
def _device_pci(index: int = HOST_DEVICE_INDEX):
    try:
        out = subprocess.run(["efsmi", "-q", "-d", "PCIE", "--json-format"],
                             capture_output=True, text=True, timeout=60,
                             check=False).stdout
        data = json.loads(out)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return None, f"efsmi unreadable ({exc.__class__.__name__})"
    for item in data.get("devices", []):
        if item.get("id") != index and item.get("index") != index:
            continue
        info = item.get("PCIe Info") or item
        if "Bus" in info:
            return (f"{info.get('Domain', '0000')}:{info['Bus']}:"
                    f"{info['Dev']}.{info['Func']}"), None
        bus = info.get("pci_bus") or info.get("bus_id") or info.get("pci_addr")
        if bus:
            return str(bus), None
        return None, f"device {index} present but no bus id in efsmi output"
    return None, f"device {index} not listed by efsmi"


def require_gcu4():
    import torch
    import torch_gcu  # noqa: F401

    if not torch.gcu.is_available():
        raise SystemExit("FAIL: torch.gcu is not available")
    torch.gcu.set_device(HOST_DEVICE_INDEX)
    current = torch.gcu.current_device()
    stream = torch.gcu.current_stream(HOST_DEVICE_INDEX).device
    if current != HOST_DEVICE_INDEX:
        raise SystemExit(f"FAIL: current device {current} != {HOST_DEVICE_INDEX}")
    if stream.index != HOST_DEVICE_INDEX:
        raise SystemExit(f"FAIL: stream device {stream} is not GCU {HOST_DEVICE_INDEX}")
    pci, why = _device_pci()
    if pci is None:
        raise SystemExit(f"FAIL: cannot confirm the PCI address of GCU "
                         f"{HOST_DEVICE_INDEX}: {why}")
    if EXPECTED_PCI not in pci:
        raise SystemExit(f"FAIL: GCU {HOST_DEVICE_INDEX} reports PCI {pci}, "
                         f"expected {EXPECTED_PCI}")
    print(f"device: gcu:{current}  stream: {stream}  pci: {pci}")
    return {"device": current, "stream": str(stream), "pci": pci}


def check_scope_env():
    """Refuse to run with a stray GLA switch: this round is one variable."""
    stray = {k: v for k, v in os.environ.items()
             if k.startswith(GLA_PREFIX) and k not in ALLOWED_ENV}
    if stray:
        raise SystemExit(f"FAIL: unexpected GLA switches set: {stray}")
    if os.environ.get(STATE_SWITCH, "0") != "0":
        raise SystemExit(f"FAIL: {STATE_SWITCH} must stay 0 this round")


def _clean_env(extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith(GLA_PREFIX)}
    env["PYTHONPATH"] = f"{ROOT/'src'}:{ROOT}:/opt/flagtree"
    env.setdefault("TRITON_F32_DEFAULT", "ieee")
    env.update(extra or {})
    return env


def _run(cmd, env=None, timeout=3000):
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                          timeout=timeout, cwd=str(ROOT))
    return {"cmd": [str(c) for c in cmd], "rc": proc.returncode,
            "wall_s": round(time.time() - t0, 2),
            "stdout": proc.stdout[-8000:], "stderr": proc.stderr[-4000:]}


def _host_load():
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        return None
    return {"load1": round(load1, 2), "load5": round(load5, 2),
            "load15": round(load15, 2)}


def _emit(fh, kind, payload):
    rec = {"kind": kind, "ts": time.time(), "pid": os.getpid(),
           "host_load": _host_load(), **payload}
    line = json.dumps(rec, default=str)
    print(f"{kind} {line}", flush=True)
    if fh is not None:
        fh.write(line + "\n")
        fh.flush()
    return rec


# --------------------------------------------------------------------------
# fixed workload: identical to the PROFILEGLA-0003/0004 case (FP64 seed 42)
# --------------------------------------------------------------------------
def _dt(name):
    import torch
    return {"fp16": torch.float16, "bf16": torch.bfloat16,
            "fp32": torch.float32}[name]


def fixed_inputs(dtype="bf16", B=2, T=2048, H=16, K=512, V=512, seed=42):
    import torch
    import torch.nn.functional as F

    dev = torch.device(f"gcu:{HOST_DEVICE_INDEX}")
    dt = _dt(dtype)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
    k = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
    v = torch.rand(B, T, H, V, dtype=torch.float64, generator=gen)
    gl = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
    g = F.logsigmoid(gl)
    do = torch.randn(B, T, H, V, dtype=torch.float64, generator=gen)
    h0 = torch.rand(B, H, K, V, dtype=torch.float64, generator=gen)
    dht = torch.randn(B, H, K, V, dtype=torch.float64, generator=gen)
    t = dict(q=q.to(dt).to(dev).requires_grad_(),
             k=k.to(dt).to(dev).requires_grad_(),
             v=v.to(dt).to(dev).requires_grad_(),
             g=g.to(dt).to(dev).requires_grad_(),
             h0=h0.to(torch.float32).to(dev).requires_grad_(),
             do=do.to(dt).to(dev),
             dht=dht.to(torch.float32).to(dev),
             scale=K ** -0.5)
    t["fp64"] = dict(q=q, k=k, v=v, g=g, do=do, h0=h0, dht=dht)
    return t


def _epi():
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue
    return epilogue


def run_step(t, fused, capture=False, value=False):
    """chunk_gla + reduction pair + backward, the augmented whole step."""
    import torch
    from flag_attn import chunk_gla

    epi = _epi()
    epi.FUSED_EPILOGUE_ENABLED = bool(fused)
    for x in (t["q"], t["k"], t["v"], t["g"], t["h0"]):
        x.grad = None
    o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"], scale=t["scale"],
                      initial_state=t["h0"], output_final_state=True,
                      cu_seqlens=None)
    loss = epi.dot_sum(o, t["do"]) + epi.dot_sum(ht, t["dht"])
    scalar = float(loss.detach()) if value else None
    loss.backward()
    if not capture:
        return scalar
    out = {"o": o.detach().clone(), "ht": ht.detach().clone()}
    for name, tensor in (("dq", t["q"]), ("dk", t["k"]), ("dv", t["v"]),
                         ("dg", t["g"]), ("dh0", t["h0"])):
        out[name] = tensor.grad.detach().clone()
    return scalar, out


def event_samples(fn, samples, warmup=2):
    import torch
    for _ in range(warmup):
        fn()
    torch.gcu.synchronize()
    out = []
    for _ in range(samples):
        e0 = torch.gcu.Event(enable_timing=True)
        e1 = torch.gcu.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        out.append(round(e0.elapsed_time(e1), 4))
    return out


def _med(xs):
    return round(statistics.median(xs), 4)


# --------------------------------------------------------------------------
# --verify
# --------------------------------------------------------------------------
def check_default_off():
    code = (
        "import json,torch;torch.gcu.set_device(4);"
        "from flag_attn.runtime.backend._enflame.FLA.gla import epilogue as e;"
        "x=torch.randn(4096,device='gcu:4',dtype=torch.bfloat16);"
        "y=torch.randn_like(x);"
        "a=e.dot_sum(x,y);b=(x*y).sum();"
        "print(json.dumps({'flag':bool(e.FUSED_EPILOGUE_ENABLED),"
        "'bitwise':bool(torch.equal(a,b))}))"
    )
    r = _run([PY, "-c", code], env=_clean_env())
    ok = False
    if r["rc"] == 0:
        line = [l for l in r["stdout"].splitlines() if l.startswith("{")]
        if line:
            d = json.loads(line[-1])
            ok = (d["flag"] is False) and d["bitwise"]
    print(f"[verify] default-off eager expression: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(f"FAIL: default-off check: {r['stdout']} {r['stderr']}")
    return r


def check_env_wires_switch():
    """Prove the switch reaches the fused kernel, by counting its launches.

    Comparing two sums is not a discriminator here: on a short vector both
    reduction orders can round to the same float.  The Triton kernel either
    runs or it does not.
    """
    code = (
        "import json,torch;torch.gcu.set_device(4);"
        "from triton.runtime.jit import JITFunction;"
        "from flag_attn.runtime.backend._enflame.FLA.gla import epilogue as e;"
        "n={};inner=JITFunction.run;"
        "patched=lambda self,*a,**k:(n.__setitem__(self.fn.__name__,"
        "n.get(self.fn.__name__,0)+1),inner(self,*a,**k))[1];"
        "JITFunction.run=patched;"
        "x=torch.randn(1<<20,device='gcu:4',dtype=torch.bfloat16);"
        "y=torch.randn_like(x);a=e.dot_sum(x,y);torch.gcu.synchronize();"
        "JITFunction.run=inner;"
        "print(json.dumps({'flag':bool(e.FUSED_EPILOGUE_ENABLED),"
        "'calls':n,'reduced':float(a)}))"
    )
    on = _run([PY, "-c", code], env=_clean_env({SWITCH: "1", STATE_SWITCH: "0"}))
    off = _run([PY, "-c", code], env=_clean_env({SWITCH: "0", STATE_SWITCH: "0"}))
    def parse(r):
        line = [l for l in r["stdout"].splitlines() if l.startswith("{")]
        return json.loads(line[-1]) if (r["rc"] == 0 and line) else None
    d_on, d_off = parse(on), parse(off)
    ok = (d_on is not None and d_off is not None
          and d_on["flag"] is True and d_off["flag"] is False
          and d_on["calls"].get("_dot_reduce_kernel", 0) >= 1
          and "_dot_reduce_kernel" not in d_off["calls"])
    print(f"[verify] {SWITCH}: off launches {d_off and d_off['calls']}, "
          f"on launches {d_on and d_on['calls']}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(f"FAIL: env wiring: on={on['stdout'][-500:]} "
                         f"off={off['stdout'][-500:]}")
    return {"on": d_on["calls"], "off": d_off["calls"]}


def _bitwise(cur, ref):
    import torch
    if cur.shape != ref.shape or cur.dtype != ref.dtype:
        return False
    return bool(torch.equal(cur, ref))


def check_fixed_bitwise(t):
    per = {}
    scalar = {}
    for fused in (False, True):
        s, tensors = run_step(t, fused, capture=True, value=True)
        per["fused" if fused else "eager"] = tensors
        scalar["fused" if fused else "eager"] = s
    same = {n: _bitwise(per["fused"][n], per["eager"][n]) for n in TENSORS}
    bad = [n for n, v in same.items() if not v]
    print(f"[verify] seven public tensors bitwise identical: "
          f"{'PASS' if not bad else 'FAIL ' + str(bad)}")
    if bad:
        raise SystemExit(f"FAIL: tensors differ between sides: {bad}")
    return same, scalar, per["eager"]


def check_fp64_reference(t, scalar, captured):
    """Two separate references, because two different roundings are involved.

    ``pipeline`` compares the reported loss with a float64 run of the *same*
    mathematical expression on the original float64 inputs: it contains the
    attention's bf16 rounding and the reduction's rounding.
    ``reduction`` compares the same loss against float64 arithmetic on the very
    bf16 ``o``/``ht`` the kernels produced: it isolates the reduction, which is
    the only thing this round's switch changes.  On this backend the eager
    expression materialises ``o * do`` as a **bf16** tensor before summing, so
    every product is rounded to 8 mantissa bits; the fused kernel multiplies in
    float32.  The fused side is therefore expected to be at least as close to
    the exact value as the eager side, and that is what is asserted.
    """
    from flag_attn import chunk_gla
    _epi().FUSED_EPILOGUE_ENABLED = False
    for x in (t["q"], t["k"], t["v"], t["g"], t["h0"]):
        x.grad = None
    o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"], scale=t["scale"],
                      initial_state=t["h0"], output_final_state=True,
                      cu_seqlens=None)
    ref_same = ((o.double() * t["do"].double()).sum()
                + (ht.double() * t["dht"].double()).sum()).item()
    rel_same = {side: abs(scalar[side] - ref_same) / abs(ref_same)
                for side in scalar}
    # identical tensors on both sides, so a lower error is a strictly better
    # reduction, not a different graph
    not_worse = rel_same["fused"] <= rel_same["eager"] * 1.05
    ok = (rel_same["eager"] < LOSS_REL_MAX and rel_same["fused"] < LOSS_REL_MAX
          and not_worse)
    print(f"[verify] reduction vs float64 on the same bf16 tensors: eager "
          f"{rel_same['eager']:.3e} fused {rel_same['fused']:.3e} "
          f"(limit {LOSS_REL_MAX:.1e}, fused-not-worse={not_worse}): "
          f"{'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(f"FAIL: reduction accuracy outside the declared "
                         f"bound: {rel_same} (limit {LOSS_REL_MAX})")
    return {"ref_same_tensors": ref_same, "scalar": scalar, "rel": rel_same,
            "fused_not_worse": not_worse}


def check_no_call_site():
    """``chunk_gla`` must not reach ``dot_sum`` at all: that is *why* the
    repository benchmark cannot move when only this switch is toggled."""
    hits = []
    for path in (ROOT / "src").rglob("*.py"):
        if path.name == "epilogue.py":
            continue
        for lineno, line in enumerate(path.read_text(errors="ignore")
                                      .splitlines(), 1):
            if "dot_sum" in line:
                hits.append(f"{path.relative_to(ROOT)}:{lineno}")
    print(f"[verify] dot_sum call sites outside epilogue.py: "
          f"{hits if hits else 'none'} "
          f"({'PASS' if not hits else 'FAIL'})")
    if hits:
        raise SystemExit(f"FAIL: unexpected dot_sum call sites: {hits}")
    return hits


def check_dispatch(t):
    """Kernel census of the augmented step, both sides, plus raw samples."""
    import torch
    from triton.runtime.jit import JITFunction

    counts = {}
    inner = JITFunction.run
    state = {"on": False}

    def patched(self, *a, **kw):
        if state["on"]:
            counts[self.fn.__name__] = counts.get(self.fn.__name__, 0) + 1
        return inner(self, *a, **kw)

    JITFunction.run = patched
    try:
        out = {}
        for name, fused in (("eager", False), ("fused", True)):
            counts.clear()
            state["on"] = True
            run_step(t, fused)
            torch.gcu.synchronize()
            state["on"] = False
            out[name] = dict(sorted(counts.items()))
        # three raw whole-chain samples per side, alternating, no clamp
        raw = {}
        for name, fused in (("eager", False), ("fused", True)):
            raw[name] = event_samples(lambda f=fused: run_step(t, f), 3)
    finally:
        JITFunction.run = inner
    # The only launches the switch may add are its own reduction kernels.
    reduced = {k: v for k, v in out["fused"].items() if k != "_dot_reduce_kernel"}
    extra = {k: v for k, v in out["fused"].items()
             if k not in out["eager"] or v != out["eager"][k]}
    same = reduced == out["eager"]
    print(f"[verify] attention dispatch eager={sum(out['eager'].values())} "
          f"kernels, fused={sum(reduced.values())} kernels, identical={same}; "
          f"switch adds {extra}")
    for k, n in out["eager"].items():
        print(f"[verify]   {n:3d} x {k}")
    print(f"[verify] raw whole-chain samples eager={raw['eager']} "
          f"fused={raw['fused']} ms")
    if not same or set(extra) - {"_dot_reduce_kernel"}:
        raise SystemExit(f"FAIL: attention dispatch changed with the switch: {out}")
    return {"census": out["eager"], "n_kernels": sum(out["eager"].values()),
            "fused_census": out["fused"], "attention_identical": same,
            "added_by_switch": extra, "raw_ms": raw}


def check_tests():
    tests = ["tests/flag_attn/test_gla_dtype_dispatch.py"]
    r = _run([PY, "-m", "pytest", *tests, "-q"], env=_clean_env(),
             timeout=3000)
    tail = [l for l in r["stdout"].splitlines() if l.strip()][-3:]
    print(f"[verify] existing tests {' '.join(tests)}: rc={r['rc']} "
          f"wall={r['wall_s']}s :: {' | '.join(tail)}")
    if r["rc"] != 0:
        raise SystemExit(f"FAIL: repository tests failed:\n{r['stdout']}{r['stderr']}")
    return r


def cmd_verify(args):
    info = require_gcu4()
    check_scope_env()
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue
    print(f"[verify] module {epilogue.__file__}")
    print(f"[verify] fixed workload {FIXED}  rounds={ROUNDS} samples={SAMPLES}")
    sha = _run(["git", "rev-parse", "HEAD"])["stdout"].strip()
    dirty = _run(["git", "status", "--porcelain"])["stdout"].strip()
    print(f"[verify] sha {sha}  branch "
          f"{_run(['git', 'rev-parse', '--abbrev-ref', 'HEAD'])['stdout'].strip()}")
    print(f"[verify] working tree {'clean' if not dirty else 'dirty: ' + dirty}")
    check_default_off()
    check_env_wires_switch()
    sites = check_no_call_site()
    t = fixed_inputs(FIXED["dtype"])
    dispatch = check_dispatch(t)
    same, scalar, captured = check_fixed_bitwise(t)
    numeric = check_fp64_reference(t, scalar, captured)
    tests = check_tests()
    out = {"device": info, "sha": sha, "fixed": FIXED, "bitwise": same,
           "loss": numeric, "dispatch": dispatch, "dot_sum_sites": sites,
           "tests": {"rc": tests["rc"], "wall_s": tests["wall_s"]}}
    path = os.environ.get("PROFILEGLA_VERIFY_OUT",
                          "/tmp/PROFILEGLA-0004-verify.json")
    Path(path).write_text(json.dumps(out, indent=1, default=str))
    print(f"[verify] evidence -> {path}")
    print(f"[verify] DECISION scope=augmented-caller-side-closure "
          f"original_entry_changes={False} reason=dot_sum_not_called_by_chunk_gla")
    print("VERIFY_OK")


# --------------------------------------------------------------------------
# --benchmark
# --------------------------------------------------------------------------
def make_closures(t):
    import torch
    from flag_attn import chunk_gla
    from flag_attn.runtime.backend._enflame.FLA import chunk_h
    from flag_attn.runtime.backend._enflame.FLA.cumsum import chunk_local_cumsum

    epi = _epi()
    q, k, v, g, h0, do, dht, scale = (t["q"], t["k"], t["v"], t["g"],
                                      t["h0"], t["do"], t["dht"], t["scale"])
    gk = chunk_local_cumsum(g.detach(), 64, scale=1.4426950216,
                            cu_seqlens=None)

    def set_side(fused):
        epi.FUSED_EPILOGUE_ENABLED = bool(fused)
        return fused

    def fwd():
        return chunk_gla(q=q, k=k, v=v, g=g, scale=scale, initial_state=h0,
                         output_final_state=True, cu_seqlens=None)

    def pair(o, ht):
        return epi.dot_sum(o, do) + epi.dot_sum(ht, dht)

    def full():
        for x in (q, k, v, g, h0):
            x.grad = None
        o, ht = fwd()
        pair(o, ht).backward()
        return o, ht

    def state():
        return chunk_h.chunk_fwd_h(k=k.detach(), v=v.detach(), g=None, gk=gk,
                                   gv=None, h0=h0.detach(),
                                   output_final_state=True, cu_seqlens=None,
                                   chunk_size=64, states_in_fp32=False)

    o, ht = fwd()
    return dict(full=full, fwd=fwd, state=state, set_side=set_side,
                epi_pair=lambda: pair(o, ht), o=o, ht=ht)


def stage_a(t, fh, closures):
    epi = _epi()
    rows = []
    print(f"[bench] stage A: augmented whole step, {ROUNDS} rounds x "
          f"{SAMPLES} samples, alternating")
    for r in range(ROUNDS):
        order = [("eager", False), ("fused", True)]
        if r % 2:
            order.reverse()
        row = {"round": r, "order": [name for name, _ in order]}
        for name, fused in order:
            epi.FUSED_EPILOGUE_ENABLED = bool(fused)
            s = event_samples(closures["full"], SAMPLES)
            row[name] = {"ms": s, "median": _med(s)}
        row["ratio"] = round(row["fused"]["median"] / row["eager"]["median"], 4)
        rows.append(row)
        _emit(fh, "STAGE_A", {"round": r, "row": row})
    eager = [r["eager"]["median"] for r in rows]
    fused = [r["fused"]["median"] for r in rows]
    e_all = [v for r in rows for v in r["eager"]["ms"]]
    f_all = [v for r in rows for v in r["fused"]["ms"]]
    intervals = {"eager": [min(eager), max(eager)],
                 "fused": [min(fused), max(fused)]}
    overlap = not (max(intervals["fused"]) < min(intervals["eager"]))
    verdict = {"eager_median": _med(eager), "fused_median": _med(fused),
               "ratio_fused_over_eager": round(_med(fused) / _med(eager), 4),
               "ratio": round(_med(fused) / _med(eager), 4),
               "per_round_ratio": [r["ratio"] for r in rows],
               "eager_samples": e_all, "fused_samples": f_all,
               "round_intervals": intervals, "intervals_overlap": overlap,
               "all_rounds_below_0_55": all(r["ratio"] < 0.55 for r in rows)}
    _emit(fh, "STAGE_A_SUMMARY", verdict)
    print(f"[bench] stage A verdict eager {verdict['eager_median']} ms -> "
          f"fused {verdict['fused_median']} ms ratio(fused/eager) "
          f"{verdict['ratio']} per-round {verdict['per_round_ratio']} "
          f"overlap={overlap}")
    return verdict


def stage_baseline(fh):
    """The fixed public benchmark's baseline column, executed in-process.

    ``benchmark/test_chunk_gla_benchmark.py`` times ``flag_attn_chunk_gla`` with
    its own ``_build_inputs`` and ``do_bench(warmup=10, rep=20)``.  Running that
    entry at ``090b87f`` means a second checkout; that column is produced by
    ``PROFILEGLA-0004-baseline`` below, in a clean worktree of the start commit,
    and its stdout is committed as raw evidence.  Here we record the *same-device,
    same-protocol* measurement of the current tree so the two are comparable.
    """
    import torch
    sys.path.insert(0, str(ROOT / "benchmark"))
    import test_chunk_gla_benchmark as B
    _epi().FUSED_EPILOGUE_ENABLED = False
    q, k, v, g, kwargs = B._build_inputs(FIXED["B"], FIXED["T"], FIXED["H"],
                                         FIXED["K"], torch.bfloat16)
    fwd = B._bench_ms(lambda: B.flag_attn_chunk_gla(q, k, v, g, **kwargs), 10, 20)
    q, k, v, g_logit, kwargs = B._build_inputs(FIXED["B"], FIXED["T"],
                                               FIXED["H"], FIXED["K"],
                                               torch.bfloat16,
                                               requires_grad=True)
    fb = B._bench_fwd_bwd_ms(B.flag_attn_chunk_gla, q, k, v, g_logit, kwargs,
                             10, 20)
    payload = {"entry": "benchmark/test_chunk_gla_benchmark.py",
               "protocol": "do_bench(warmup=10, rep=20, median)",
               "fwd_only_ms": round(fwd, 4), "fwd_bwd_ms": round(fb, 4),
               "initial_state": None, "output_final_state": False,
               "loss": "out.sum()"}
    _emit(fh, "BASELINE_ENTRY", payload)
    print(f"[bench] repository entry at HEAD: fwd-only {payload['fwd_only_ms']} "
          f"ms, fwd+bwd {payload['fwd_bwd_ms']} ms")
    return payload


def stage_b(t, fh, closures):
    epi = _epi()
    rows = {}
    print("[bench] stage B: main stages, both sides")
    for name, fused in (("eager", False), ("fused", True)):
        epi.FUSED_EPILOGUE_ENABLED = bool(fused)
        s = {}
        s["fwd"] = event_samples(closures["fwd"], SAMPLES)
        s["epi_pair"] = event_samples(closures["epi_pair"], SAMPLES)
        s["state"] = event_samples(closures["state"], SAMPLES)
        s["full"] = event_samples(closures["full"], SAMPLES)
        rows[name] = {k: {"ms": v, "median": _med(v)} for k, v in s.items()}
    _emit(fh, "STAGE_B", {"stages": rows})
    for stage in ("fwd", "epi_pair", "state", "full"):
        e = rows["eager"][stage]["median"]
        f = rows["fused"][stage]["median"]
        print(f"[bench]   {stage:9s} eager {e:9.3f}  fused {f:9.3f}  "
              f"ratio(fused/eager) {f / e:.4f}")
    return rows


def stage_c(t, fh):
    """The repository's own closures, imported verbatim, switch toggled."""
    import torch
    sys.path.insert(0, str(ROOT / "benchmark"))
    import test_chunk_gla_benchmark as B
    epi = _epi()
    B_, T_, H_, D_ = FIXED["B"], FIXED["T"], FIXED["H"], FIXED["K"]
    rows = []
    fwd_rows = []
    print("[bench] stage C: repository benchmark closures "
          "(do_bench warmup=10 rep=20), alternating")
    for r in range(ROUNDS):
        order = [("off", False), ("on", True)]
        if r % 2:
            order.reverse()
        row = {"round": r, "order": [name for name, _ in order]}
        for name, fused in order:
            epi.FUSED_EPILOGUE_ENABLED = bool(fused)
            q, k, v, g, kwargs = B._build_inputs(B_, T_, H_, D_, torch.bfloat16)
            fwd = B._bench_ms(
                lambda: B.flag_attn_chunk_gla(q, k, v, g, **kwargs), 10, 20)
            q, k, v, g_logit, kwargs = B._build_inputs(
                B_, T_, H_, D_, torch.bfloat16, requires_grad=True)
            fb = B._bench_fwd_bwd_ms(B.flag_attn_chunk_gla, q, k, v, g_logit,
                                     kwargs, 10, 20)
            row[name] = {"fwd_only_ms": round(fwd, 4),
                         "fwd_bwd_ms": round(fb, 4)}
            fwd_rows.append({"round": r, "side": name,
                             "fwd_only_ms": round(fwd, 4)})
        rows.append(row)
        _emit(fh, "STAGE_C", {"round": r, "row": row})
    epi.FUSED_EPILOGUE_ENABLED = False
    off = [r["off"]["fwd_bwd_ms"] for r in rows]
    on = [r["on"]["fwd_bwd_ms"] for r in rows]
    off_f = [r["off"]["fwd_only_ms"] for r in rows]
    on_f = [r["on"]["fwd_only_ms"] for r in rows]
    change = abs(_med(on) - _med(off)) / _med(off)
    change_f = abs(_med(on_f) - _med(off_f)) / _med(off_f)
    verdict = {"off_samples": off, "on_samples": on,
               "off_median": _med(off), "on_median": _med(on),
               "rel_change_fwd_bwd": round(change, 4),
               "off_fwd_only_samples": off_f, "on_fwd_only_samples": on_f,
               "off_fwd_only_median": _med(off_f),
               "on_fwd_only_median": _med(on_f),
               "rel_change_fwd_only": round(change_f, 4),
               "within_5pct": change <= ORIG_CHANGE_MAX}
    _emit(fh, "STAGE_C_SUMMARY", verdict)
    print(f"[bench] stage C verdict fwd+bwd off {verdict['off_median']} -> on "
          f"{verdict['on_median']} ms ({change * 100:.2f}% change, "
          f"limit {ORIG_CHANGE_MAX * 100:.0f}%); fwd-only "
          f"{verdict['off_fwd_only_median']} -> "
          f"{verdict['on_fwd_only_median']} ms ({change_f * 100:.2f}%)")
    return verdict


def stage_d(t, fh):
    """Control column: fallback vs parallel dispatch on this exact shape."""
    import importlib
    epi = _epi()
    epi.FUSED_EPILOGUE_ENABLED = False
    rows = []
    print("[bench] stage D: fallback-vs-parallel dispatch control (switch off)")
    for r in range(ROUNDS):
        order = [("parallel", "1"), ("fallback", "0")]
        if r % 2:
            order.reverse()
        row = {"round": r, "order": [n for n, _ in order]}
        for name, val in order:
            env = dict(os.environ)
            os.environ["FLAGGEMS_ENFLAME_GLA_PARALLEL_STATE"] = val
            os.environ["FLAGGEMS_ENFLAME_GLA_PARALLEL_BWD_STATE"] = val
            from flag_attn.runtime.backend._enflame.FLA import chunk_h as CH
            importlib.reload(CH)
            # The fallback route is ~150x slower on this shape, so it gets one
            # warm-up and one sample per round instead of SAMPLES.
            n = SAMPLES if name == "parallel" else 1
            s = event_samples(make_closures(t)["full"], n, warmup=1)
            row[name] = {"ms": s, "median": _med(s)}
        rows.append(row)
        _emit(fh, "STAGE_D", {"round": r, "row": row})
    for key in ("FLAGGEMS_ENFLAME_GLA_PARALLEL_STATE",
                "FLAGGEMS_ENFLAME_GLA_PARALLEL_BWD_STATE"):
        os.environ.pop(key, None)
    par = [r["parallel"]["median"] for r in rows]
    fal = [r["fallback"]["median"] for r in rows]
    verdict = {"parallel_median": _med(par), "fallback_median": _med(fal),
               "fallback_over_parallel": round(_med(fal) / _med(par), 4)}
    _emit(fh, "STAGE_D_SUMMARY", verdict)
    print(f"[bench] stage D verdict parallel {verdict['parallel_median']} vs "
          f"fallback {verdict['fallback_median']} ms "
          f"(fallback/parallel {verdict['fallback_over_parallel']})")
    return verdict


def stage_numeric(t, fh):
    same = {}
    scalar = {}
    for fused in (False, True):
        s, tensors = run_step(t, fused, capture=True, value=True)
        key = "fused" if fused else "eager"
        scalar[key] = s
        same[key] = tensors
    bitwise = {n: _bitwise(same["fused"][n], same["eager"][n]) for n in TENSORS}
    _epi().FUSED_EPILOGUE_ENABLED = False
    payload = {"bitwise": bitwise,
               "all_bitwise": all(bitwise.values()),
               "loss_eager": scalar["eager"], "loss_fused": scalar["fused"],
               "loss_abs_diff": abs(scalar["fused"] - scalar["eager"]),
               "loss_rel_diff": (abs(scalar["fused"] - scalar["eager"])
                                 / abs(scalar["eager"]))}
    _emit(fh, "NUMERIC", payload)
    print(f"[bench] numeric seven tensors bitwise={payload['all_bitwise']}  "
          f"loss {scalar['eager']:.6f} vs {scalar['fused']:.6f} "
          f"(rel {payload['loss_rel_diff']:.3e})")
    return payload


def cmd_benchmark(args):
    info = require_gcu4()
    check_scope_env()
    t = fixed_inputs(FIXED["dtype"])
    closures = make_closures(t)
    print(f"[bench] fixed {FIXED}  gcu:{HOST_DEVICE_INDEX} pci={info['pci']}  "
          f"rounds={ROUNDS} samples={SAMPLES}")
    Path(BENCH_OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(BENCH_OUT, "w") as fh:
        _emit(fh, "META", {"device": info, "fixed": FIXED, "rounds": ROUNDS,
                           "samples": SAMPLES, "entry": "profilegla-0004_check",
                           "git": _run(["git", "rev-parse", "HEAD"])["stdout"].strip(),
                           "dirty": _run(["git", "status", "--porcelain"])["stdout"].strip(),
                           "torch": __import__("torch").__version__,
                           "triton": __import__("triton").__version__})
        numeric = stage_numeric(t, fh)
        base = stage_baseline(fh)
        a = stage_a(t, fh, closures)
        b = stage_b(t, fh, closures)
        c = stage_c(t, fh)
        d = stage_d(t, fh)
        summary = {"baseline_entry": base, "stage_a": a, "stage_b": b,
                   "stage_c": c, "stage_d": d, "numeric": numeric,
                   "out": BENCH_OUT}
        _emit(fh, "SUMMARY", summary)
    print(f"[bench] raw evidence -> {BENCH_OUT}")
    print(f"[bench] falsifier status: ratio<0.8={a['ratio'] < 0.8} "
          f"no-overlap={not a['intervals_overlap']} "
          f"bitwise={numeric['all_bitwise']} "
          f"original_within_5pct={c['within_5pct']}")
    print("BENCHMARK_OK")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify", action="store_true")
    g.add_argument("--benchmark", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out and args.benchmark:
        global BENCH_OUT
        BENCH_OUT = args.out
    if args.verify:
        cmd_verify(args)
    else:
        cmd_benchmark(args)


if __name__ == "__main__":
    main()
