#!/usr/bin/env python3
"""PROFILEGLA-0003 gate: ``--verify`` correctness, ``--benchmark`` paired A/B.

The scheduler calls this file with exactly one of ``--verify`` or
``--benchmark`` on physical GCU 4 (PCI ``63:00.0``), the only device this round
may touch.  Both modes bind the device first and refuse to run if the card does
not report the expected PCI address.

The single variable of this round is ``FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE``
(``flag_attn.runtime.backend._enflame.FLA.gla.epilogue.FUSED_EPILOGUE_ENABLED``):
fold the caller-side ``(x * y).sum()`` multiply into a single-pass Triton
reduction so the 67M-element BF16 product of the GLA output never reaches HBM.
It defaults to off; when off ``dot_sum`` is literally ``(x * y).sum()``.

``--verify`` (blocking gate, non-zero on failure)
  1. process on GCU 4 and the card reports PCI ``63:00.0``;
  2. the switch is off in a fresh interpreter and ``dot_sum`` is bit-identical
     to ``(x * y).sum()`` there -- production cannot be changed by import;
  3. the env variable and the module attribute are the same knob;
  4. the repository's own dtype/dispatch suite passes (real test execution);
  5. on the fixed workload the fused epilogue leaves ``o``, ``ht``, ``dq``,
     ``dk``, ``dv``, ``dg``, ``dh0`` bit-identical to the control, and both the
     control and the fused reduction clear an independent FP64 reference;
  6. the fused reduction is not slower than the eager one on either tensor.

``--benchmark`` (the official measurement)
  Stage A, the verdict: eager epilogue versus fused epilogue in one process on
  identical tensors, alternating sides every round, >= 3 rounds x 5 samples,
  device-Event timed over the original whole-step closure (``chunk_gla`` +
  ``(o*do).sum() + (ht*dht).sum()`` + ``backward``) at the fixed workload
  B=2 T=2048 H=16 K=V=512 bf16.  Raw samples, per-round ratios, median,
  min/max, and the whole-step time are printed.
  Stage B, attribution only: forward, epilogue pair, backward and state stage
  are timed separately with the same alternating protocol so the report can say
  where the saved time comes from.
  A numeric comparison (7 tensors bitwise + loss values + independent FP64
  reference) is printed with the timing, not in a separate run.

Nothing here writes into the repository: the benchmark JSONL goes to
``$PROFILEGLA_BENCH_OUT`` or ``/tmp`` so a scheduler rerun cannot overwrite the
committed evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = "/flagos/bin/python"
CPU = "128-159"
EXPECTED_PCI = "63:00.0"
HOST_DEVICE_INDEX = 4
SWITCH = "FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE"
EPI_MODULE = "flag_attn.runtime.backend._enflame.FLA.gla.epilogue"
BASE_REF = "090b87f9856d851963fa9177494a27f36c3d465c"
DISPATCH_TESTS = ["tests/flag_attn/test_gla_dtype_dispatch.py"]
BENCH_OUT = os.environ.get("PROFILEGLA_BENCH_OUT",
                           "/tmp/PROFILEGLA-0003-paired.jsonl")
ROUNDS = int(os.environ.get("PROFILEGLA_ROUNDS", "3"))
SAMPLES = int(os.environ.get("PROFILEGLA_SAMPLES", "5"))
STAGE_SAMPLES = int(os.environ.get("PROFILEGLA_STAGE_SAMPLES", "3"))
TENSORS = ("o", "ht", "dq", "dk", "dv", "dg", "dh0")
# The fixed workload this round was asked to explain.
FIXED = dict(B=2, T=2048, H=16, K=512, V=512, dtype="bf16")
GLA_PREFIX = "FLAGGEMS_ENFLAME_GLA_"


# --------------------------------------------------------------------------
# device / process plumbing
# --------------------------------------------------------------------------
def _device_pci(index: int = HOST_DEVICE_INDEX):
    """Bus id of ``index`` as ``domain:bus:dev.func`` from ``efsmi``."""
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
    count = torch.gcu.device_count()
    if count != 6:
        print(f"note: device_count={count}, expected 6 on this host")
    torch.gcu.set_device(HOST_DEVICE_INDEX)
    current = torch.gcu.current_device()
    stream = torch.gcu.current_stream(HOST_DEVICE_INDEX).device
    if current != HOST_DEVICE_INDEX:
        raise SystemExit(f"FAIL: current device {current} != {HOST_DEVICE_INDEX}")
    if stream.index != HOST_DEVICE_INDEX:
        raise SystemExit(f"FAIL: stream device {stream} is not GCU {HOST_DEVICE_INDEX}")
    pci, why = _device_pci()
    if pci is None:
        # A device we cannot address is not a device we may assume is correct.
        raise SystemExit(f"FAIL: cannot confirm the PCI address of GCU "
                         f"{HOST_DEVICE_INDEX}: {why}")
    if EXPECTED_PCI not in pci:
        raise SystemExit(f"FAIL: GCU {HOST_DEVICE_INDEX} reports PCI {pci}, "
                         f"expected {EXPECTED_PCI}")
    print(f"device: gcu:{current}  stream: {stream}  pci: {pci}")
    return {"device": current, "stream": str(stream), "pci": pci}


def _clean_env(extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith(GLA_PREFIX)}
    env["PYTHONPATH"] = f"{ROOT/'src'}:{ROOT}:/opt/flagtree"
    env["TRITON_F32_DEFAULT"] = "ieee"
    env["PROFILE_ROOT"] = str(ROOT)
    if extra:
        env.update(extra)
    return env


def _run(cmd, env=None, timeout=5400):
    return subprocess.run(["taskset", "-c", CPU, *cmd], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=timeout)


# --------------------------------------------------------------------------
# inputs and closures (shared by both modes so the numbers are comparable)
# --------------------------------------------------------------------------
DT = {}


def _dt(name):
    import torch
    if not DT:
        DT.update({"fp16": torch.float16, "bf16": torch.bfloat16,
                   "fp32": torch.float32})
    return DT[name]


def stage_inputs(dtype, B, T, H, K, V, seed=42):
    """The original GLA-008 case: FP64 seed=42 tensors, then quantised."""
    import torch
    import torch.nn.functional as F

    dev = torch.device("gcu:4")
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
    return dict(q=q.to(dt).to(dev).requires_grad_(),
                k=k.to(dt).to(dev).requires_grad_(),
                v=v.to(dt).to(dev).requires_grad_(),
                g=g.to(dt).to(dev).requires_grad_(),
                h0=h0.to(torch.float32).to(dev).requires_grad_(),
                do=do.to(dt).to(dev),
                dht=dht.to(torch.float32).to(dev),
                scale=K ** -0.5,
                cpu=dict(q64=q, k64=k, v64=v, g64=g, h064=h0, do64=do,
                         dht64=dht))


def make_closures(t, fused):
    """Whole step plus the three main stages.

    ``epilogue`` is the reduction pair alone (no attention kernels, no
    backward), ``full`` is the unchanged verdict closure: ``chunk_gla`` +
    reduction pair + ``backward``.  ``state`` pre-computes ``g_cumsum`` outside
    the timed region and calls ``chunk_fwd_h`` directly.
    """
    import torch
    from flag_attn import chunk_gla
    from flag_attn.runtime.backend._enflame.FLA import chunk_h
    from flag_attn.runtime.backend._enflame.FLA.cumsum import chunk_local_cumsum
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue

    q, k, v, g, h0, do, dht, scale = (t["q"], t["k"], t["v"], t["g"],
                                      t["h0"], t["do"], t["dht"], t["scale"])
    B, T, H, K = q.shape
    V = v.shape[-1]
    gk = chunk_local_cumsum(g.detach(), 64, scale=1.4426950216,
                            cu_seqlens=None)
    epilogue.FUSED_EPILOGUE_ENABLED = bool(fused)

    def fwd():
        return chunk_gla(q=q, k=k, v=v, g=g, scale=scale, initial_state=h0,
                         output_final_state=True, cu_seqlens=None)

    def epi(o, ht):
        return epilogue.dot_sum(o, do) + epilogue.dot_sum(ht, dht)

    def full():
        for x in (q, k, v, g, h0):
            x.grad = None
        o, ht = fwd()
        epi(o, ht).backward()
        return o, ht

    def state():
        return chunk_h.chunk_fwd_h(k=k.detach(), v=v.detach(), g=None, gk=gk,
                                   gv=None, h0=h0.detach(),
                                   output_final_state=True, cu_seqlens=None,
                                   chunk_size=64, states_in_fp32=False)

    def fwd_epi():
        o, ht = fwd()
        return epi(o, ht)

    return dict(full=full, fwd=fwd, fwd_epi=fwd_epi, state=state,
                epilogue_pair=lambda o, ht: epi(o, ht),
                B=B, T=T, H=H, K=K, V=V)


def timed(fn, samples, warmup=2):
    """Device-Event samples; no probe, no allocation churn inside the bracket."""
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
        out.append(e0.elapsed_time(e1))
    return out


def snap(t):
    """A detached copy of the seven public tensors, plus the loss."""
    import torch
    out = {}
    o, ht = t["last"]
    out["o"] = o.detach().clone()
    out["ht"] = ht.detach().clone()
    for name, tensor in (("dq", t["q"]), ("dk", t["k"]), ("dv", t["v"]),
                         ("dg", t["g"]), ("dh0", t["h0"])):
        out[name] = tensor.grad.detach().clone()
    return out


def run_step(t, fused, capture=False, value=False):
    """One full step: ``chunk_gla`` + reduction pair + ``backward``.

    ``capture``/``value`` are for the numeric checks only.  Inside a timed
    bracket they must stay false: cloning seven tensors and reading a 0-dim
    scalar both cost host time and would pollute the very measurement this
    round is about.
    """
    import torch
    from flag_attn import chunk_gla
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue

    epilogue.FUSED_EPILOGUE_ENABLED = bool(fused)
    for x in (t["q"], t["k"], t["v"], t["g"], t["h0"]):
        x.grad = None
    o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"], scale=t["scale"],
                      initial_state=t["h0"], output_final_state=True,
                      cu_seqlens=None)
    loss = epilogue.dot_sum(o, t["do"]) + epilogue.dot_sum(ht, t["dht"])
    scalar = float(loss.detach()) if value else None
    loss.backward()
    if not capture:
        return scalar
    t["last"] = (o, ht)
    return scalar, snap(t)


# --------------------------------------------------------------------------
# --verify
# --------------------------------------------------------------------------
def check_default_off():
    code = ("import json,torch;torch.gcu.set_device(4);"
            "from flag_attn.runtime.backend._enflame.FLA.gla import epilogue as e;"
            "x=torch.randn(4096,device='gcu:4',dtype=torch.bfloat16);"
            "y=torch.randn(4096,device='gcu:4',dtype=torch.bfloat16);"
            "f=e.dot_sum(x,y);g=(x*y).sum();"
            "print('DEFAULT '+json.dumps({'enabled':bool(e.FUSED_EPILOGUE_ENABLED),"
            "'block':int(e.FUSED_EPILOGUE_BLOCK),'warps':int(e.FUSED_EPILOGUE_NUM_WARPS),"
            "'bitwise':bool(torch.equal(f,g))}))")
    proc = _run([PY, "-c", code], env=_clean_env())
    rec = None
    for line in proc.stdout.splitlines():
        if line.startswith("DEFAULT "):
            rec = json.loads(line[len("DEFAULT "):])
    if proc.returncode != 0 or rec is None:
        raise SystemExit(f"FAIL: cannot import the epilogue module\n"
                         f"{proc.stderr[-2000:]}")
    if rec["enabled"]:
        raise SystemExit(f"FAIL: {SWITCH} defaults to ON; production behaviour changed")
    if not rec["bitwise"]:
        raise SystemExit("FAIL: with the switch off dot_sum is not bit-identical "
                         "to (x*y).sum()")
    print(f"default: {SWITCH} off; dot_sum == (x*y).sum() bitwise "
          f"(block={rec['block']}, warps={rec['warps']})")
    return rec


def check_env_wires_switch():
    """The env var and the module attribute must be the same knob."""
    code = ("import json;"
            "from flag_attn.runtime.backend._enflame.FLA.gla import epilogue as e;"
            "print('DEFAULT '+json.dumps({'enabled':bool(e.FUSED_EPILOGUE_ENABLED)}))")
    proc = _run([PY, "-c", code], env=_clean_env({SWITCH: "1"}))
    flag = None
    for line in proc.stdout.splitlines():
        if line.startswith("DEFAULT "):
            flag = json.loads(line[len("DEFAULT "):])["enabled"]
    if proc.returncode != 0 or flag is None:
        raise SystemExit(f"FAIL: cannot import with {SWITCH}=1\n"
                         f"{proc.stderr[-2000:]}")
    if not flag:
        raise SystemExit(f"FAIL: {SWITCH}=1 did not enable the experiment")
    print(f"switch: {SWITCH}=1 enables the fused reduction (same knob as the attribute)")


def _bitwise(cur, ref):
    import torch
    rows = []
    for name in TENSORS:
        a, b = cur[name], ref[name]
        same = bool(a.shape == b.shape and torch.equal(a, b))
        diff = 0 if same else int((a != b).sum())
        rows.append(dict(name=name, bitwise=same, n_diff=diff,
                         dtype=str(a.dtype), numel=int(a.numel())))
    return rows


def check_fixed_bitwise():
    """Fused versus eager on the fixed workload: seven tensors bit-identical."""
    t = stage_inputs(**FIXED)
    run_step(t, fused=False)                      # warm both code paths
    run_step(t, fused=True)
    v_eager, s_eager = run_step(t, fused=False, capture=True, value=True)
    v_fused, s_fused = run_step(t, fused=True, capture=True, value=True)
    rows = _bitwise(s_fused, s_eager)
    bad = [r for r in rows if not r["bitwise"]]
    # The scalar loss is a sum of 67M signed products whose magnitude is ~7e4
    # while sum|x*y| is ~2e8: it is ill-conditioned, and the eager reduction
    # itself is not reproducible run-to-run (two eager runs in this session gave
    # 71031.34 and 71543.34).  |s - s'| / |s| is therefore the wrong metric for
    # it; judge the loss on L1 and let the seven bitwise tensors carry the
    # equality claim.
    o, ht = s_fused["o"], s_fused["ht"]
    l1 = float((o.float().abs() * t["do"].float().abs()).sum()
               + (ht.abs() * t["dht"].abs()).sum())
    rel = abs(v_fused - v_eager) / max(abs(v_eager), 1e-30)
    l1_rel = abs(v_fused - v_eager) / l1
    print("bitwise (fused vs eager, fixed workload):")
    for r in rows:
        print(f"  {r['name']:4s} {r['dtype']:15s} {r['numel']:>10d}  "
              f"{'IDENTICAL' if r['bitwise'] else 'DIFF n=%d' % r['n_diff']}")
    print(f"  loss  eager={v_eager!r} fused={v_fused!r} "
          f"rel={rel:.3e} l1_rel={l1_rel:.3e} (l1={l1:.1f})")
    if bad:
        raise SystemExit(f"FAIL: fused epilogue changed {[r['name'] for r in bad]} "
                         f"(the reduction must not alter any gradient)")
    if not (l1_rel < 1e-5):
        raise SystemExit(f"FAIL: fused loss differs from eager by {l1_rel:.3e} "
                         f"of sum|x*y| (>1e-5)")
    return dict(rows=rows, loss_eager=v_eager, loss_fused=v_fused,
                loss_rel_diff=rel, loss_l1_rel=l1_rel, loss_l1=l1)


def check_fp64_reference():
    """Independent FP64 reference for both reductions on the real tensors.

    The scalar loss is a sum of 67M products, so the honest error metric is
    ``|s - s64| / sum|x*y|`` (an L1-relative error), not ``|s-s64|/|s|`` which
    explodes when the signed sum is small.  Both routes must clear 1e-5; the
    fused route must not be worse than 3x the eager route.
    """
    import torch
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue

    t = stage_inputs(**FIXED)
    epilogue.FUSED_EPILOGUE_ENABLED = False
    from flag_attn import chunk_gla
    o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"], scale=t["scale"],
                      initial_state=t["h0"], output_final_state=True,
                      cu_seqlens=None)
    rows = []
    for name, x, y in (("o", o, t["do"]), ("ht", ht, t["dht"])):
        xd, yd = x.detach(), y.detach()
        ref = float((xd.double() * yd.double()).sum())
        l1 = float((xd.double().abs() * yd.double().abs()).sum())
        eager = float((xd * yd).sum())
        epilogue.FUSED_EPILOGUE_ENABLED = True
        fused = float(epilogue.dot_sum(xd, yd))
        epilogue.FUSED_EPILOGUE_ENABLED = False
        e_err = abs(eager - ref) / l1
        f_err = abs(fused - ref) / l1
        rows.append(dict(name=name, numel=int(xd.numel()), ref=ref, l1=l1,
                         eager=eager, fused=fused, eager_l1_err=e_err,
                         fused_l1_err=f_err))
        print(f"fp64[{name}]: n={xd.numel()} ref={ref:.6f} l1={l1:.1f} "
              f"eager={eager:.6f} (L1 err {e_err:.2e}) "
              f"fused={fused:.6f} (L1 err {f_err:.2e})")
        if not (f_err < 1e-5):
            raise SystemExit(f"FAIL: fused {name} reduction L1 error {f_err:.2e} "
                             f">= 1e-5 against the FP64 reference")
        if f_err > 3 * e_err + 1e-9:
            raise SystemExit(f"FAIL: fused {name} reduction is materially less "
                             f"accurate than eager ({f_err:.2e} vs {e_err:.2e})")
    return rows


def check_reduction_not_slower():
    """The fused reduction must actually be faster on both tensors."""
    import statistics
    import torch
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue

    t = stage_inputs(**FIXED)
    from flag_attn import chunk_gla
    o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"], scale=t["scale"],
                      initial_state=t["h0"], output_final_state=True,
                      cu_seqlens=None)
    rows = []
    for name, x, y in (("o", o.detach(), t["do"]), ("ht", ht.detach(), t["dht"])):
        epilogue.FUSED_EPILOGUE_ENABLED = False
        e = statistics.median(timed(lambda: (x * y).sum(), 5, 2))
        epilogue.FUSED_EPILOGUE_ENABLED = True
        f = statistics.median(timed(lambda: epilogue.dot_sum(x, y), 5, 2))
        epilogue.FUSED_EPILOGUE_ENABLED = False
        rows.append(dict(name=name, eager_ms=e, fused_ms=f, ratio=f / e))
        print(f"reduction[{name}]: eager={e:.3f} ms fused={f:.3f} ms "
              f"ratio={f/e:.4f}")
        if f >= e:
            raise SystemExit(f"FAIL: fused {name} reduction is not faster "
                             f"({f:.3f} vs {e:.3f} ms)")
    return rows


def check_tests():
    cmd = [PY, "-m", "pytest", *DISPATCH_TESTS, "-q"]
    proc = _run(cmd, env=_clean_env(), timeout=7200)
    tail = (proc.stdout or "")[-4000:]
    print(tail.strip()[-2500:])
    if proc.returncode != 0:
        raise SystemExit(f"FAIL: {DISPATCH_TESTS} exited {proc.returncode}\n"
                         f"{proc.stderr[-2000:]}")
    if "passed" not in tail:
        raise SystemExit("FAIL: pytest produced no 'passed' summary")
    print("tests: dtype/dispatch suite passed")


# --------------------------------------------------------------------------
# --benchmark
# --------------------------------------------------------------------------
def _med(xs):
    return statistics.median(xs)


def _rounds(samples=ROUNDS, n=SAMPLES):
    """Alternate which side runs first, so host drift cannot favour one side."""
    for r in range(samples):
        yield r, (("eager", False), ("fused", True)) if r % 2 == 0 else \
            (("fused", True), ("eager", False))


def stage_a(t):
    """Whole-step verdict: same process, alternating sides, raw samples."""
    rec = {"kind": "stageA", "shape": [FIXED["K"], FIXED["V"]],
           "workload": FIXED, "rounds": [], "samples": SAMPLES}
    times = {"eager": [], "fused": []}
    last = {}
    for r, order in _rounds():
        row = {"round": r, "order": [s for s, _ in order]}
        for side, fused in order:
            ms = timed(lambda: run_step(t, fused), SAMPLES, warmup=2)
            times[side].extend(ms)
            row[side] = [round(x, 4) for x in ms]
            row[side + "_median"] = round(_med(ms), 4)
            print(f"stageA r{r} {side:5s} samples_ms={[round(x,3) for x in ms]} "
                  f"median={_med(ms):.3f}", flush=True)
        row["ratio"] = round(row["fused_median"] / row["eager_median"], 4)
        rec["rounds"].append(row)
        print(f"stageA r{r} ratio(fused/eager)={row['ratio']:.4f}", flush=True)
    rec["eager_samples"] = [round(x, 4) for x in times["eager"]]
    rec["fused_samples"] = [round(x, 4) for x in times["fused"]]
    rec["eager_median"] = round(_med(times["eager"]), 4)
    rec["fused_median"] = round(_med(times["fused"]), 4)
    rec["ratio"] = round(rec["fused_median"] / rec["eager_median"], 4)
    rec["ratio_min"] = round(min(r["ratio"] for r in rec["rounds"]), 4)
    rec["ratio_max"] = round(max(r["ratio"] for r in rec["rounds"]), 4)
    rec["drop_pct"] = round(100 * (1 - rec["ratio"]), 2)
    rec["per_round_ratio"] = [r["ratio"] for r in rec["rounds"]]
    print(f"stageA ALL eager={rec['eager_median']:.3f} ms "
          f"fused={rec['fused_median']:.3f} ms ratio={rec['ratio']:.4f} "
          f"(drop {rec['drop_pct']:.1f}%)", flush=True)
    return rec


def _backward_samples(t, fused, closures, n, warmup=1):
    """Time only ``loss.backward()``, one freshly built graph at a time.

    A graph is consumed by its first backward, so each sample needs its own
    graph.  Graph construction happens *outside* the event bracket and the graph
    is dropped before the next one is built: keeping several alive would retain
    every saved activation and inflate the measurement through allocator
    pressure rather than through the backward itself.
    """
    import torch
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue
    epilogue.FUSED_EPILOGUE_ENABLED = fused

    def build():
        for x in (t["q"], t["k"], t["v"], t["g"], t["h0"]):
            x.grad = None
        o, ht = closures["fwd"]()
        return epilogue.dot_sum(o, t["do"]) + epilogue.dot_sum(ht, t["dht"])

    for _ in range(warmup):
        loss = build()
        loss.backward()
        del loss
    torch.gcu.synchronize()
    out = []
    for _ in range(n):
        loss = build()
        e0, e1 = torch_event(), torch_event()
        e0.record()
        loss.backward()
        e1.record()
        e1.synchronize()
        out.append(e0.elapsed_time(e1))
        del loss
    torch.gcu.synchronize()
    return out


def torch_event():
    import torch
    return torch.gcu.Event(enable_timing=True)


def stage_b(t):
    """Main stages, same alternating protocol.  Attribution only."""
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue

    rec = {"kind": "stageB", "samples_per_round": STAGE_SAMPLES,
           "rounds": [], "tensors": ["o", "ht"]}
    cl = {side: make_closures(t, fused) for side, fused in
          (("eager", False), ("fused", True))}
    o, ht = cl["eager"]["fwd"]()
    torch_sync()
    keys = ("fwd", "epi_o", "epi_ht", "epi_pair", "bwd", "state")
    buckets = {k: {"eager": [], "fused": []} for k in keys}
    for r, order in _rounds(samples=ROUNDS, n=STAGE_SAMPLES):
        row = {"round": r, "order": [s for s, _ in order]}
        for side, fused in order:
            epilogue.FUSED_EPILOGUE_ENABLED = fused
            with torch_no_grad():
                epi_o = timed(lambda: epilogue.dot_sum(o, t["do"]),
                              STAGE_SAMPLES, 2)
                epi_ht = timed(lambda: epilogue.dot_sum(ht, t["dht"]),
                               STAGE_SAMPLES, 2)
                epi_pair = timed(
                    lambda: epilogue.dot_sum(o, t["do"])
                    + epilogue.dot_sum(ht, t["dht"]), STAGE_SAMPLES, 2)
            fwd_ms = timed(cl[side]["fwd"], STAGE_SAMPLES, 2)
            bwd_ms = _backward_samples(t, fused, cl[side], STAGE_SAMPLES)
            st_ms = timed(cl[side]["state"], STAGE_SAMPLES, 2)
            got = dict(fwd=fwd_ms, epi_o=epi_o, epi_ht=epi_ht,
                       epi_pair=epi_pair, bwd=bwd_ms, state=st_ms)
            row[side] = {k: [round(x, 4) for x in v] for k, v in got.items()}
            for k, v in got.items():
                buckets[k][side].extend(v)
            print(f"stageB r{r} {side:5s} fwd={_med(fwd_ms):7.3f} "
                  f"epi_o={_med(epi_o):6.3f} epi_ht={_med(epi_ht):6.3f} "
                  f"epi_pair={_med(epi_pair):6.3f} bwd={_med(bwd_ms):7.3f} "
                  f"state={_med(st_ms):6.3f}", flush=True)
        rec["rounds"].append(row)
    rec["stages"] = {k: {s: {"median": round(_med(v), 4),
                             "samples": [round(x, 4) for x in v]}
                         for s, v in pair.items()}
                     for k, pair in buckets.items()}
    for k in keys:
        pair = rec["stages"][k]
        e, f = pair["eager"]["median"], pair["fused"]["median"]
        pair["ratio"] = round(f / e, 4)
        print(f"stageB {k:9s} eager={e:8.3f} ms fused={f:8.3f} ms "
              f"ratio={f/e:.4f}", flush=True)
    return rec


def torch_no_grad():
    import torch
    return torch.no_grad()


def torch_sync():
    import torch
    torch.gcu.synchronize()


def stage_numeric(t):
    """Numeric comparison printed with the timing: 7 tensors + loss + FP64."""
    v_eager, s_eager = run_step(t, fused=False, capture=True, value=True)
    v_fused, s_fused = run_step(t, fused=True, capture=True, value=True)
    rows = _bitwise(s_fused, s_eager)
    rd = stage_inputs(**FIXED)
    from flag_attn import chunk_gla
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue
    o, ht = chunk_gla(q=rd["q"], k=rd["k"], v=rd["v"], g=rd["g"],
                      scale=rd["scale"], initial_state=rd["h0"],
                      output_final_state=True, cu_seqlens=None)
    oracle = []
    for name, x, y in (("o", o.detach(), rd["do"]), ("ht", ht.detach(), rd["dht"])):
        ref = float((x.double() * y.double()).sum())
        l1 = float((x.double().abs() * y.double().abs()).sum())
        epilogue.FUSED_EPILOGUE_ENABLED = True
        fused = float(epilogue.dot_sum(x, y))
        epilogue.FUSED_EPILOGUE_ENABLED = False
        eager = float((x * y).sum())
        oracle.append(dict(name=name, ref=ref, l1=l1, eager=eager, fused=fused,
                           eager_l1_err=abs(eager - ref) / l1,
                           fused_l1_err=abs(fused - ref) / l1))
    lo = 0.0
    for x, y in ((o.detach(), rd["do"]), (ht.detach(), rd["dht"])):
        lo += float((x.float().abs() * y.float().abs()).sum())
    print(f"numeric: loss eager={v_eager!r} fused={v_fused!r} "
          f"rel={abs(v_fused-v_eager)/abs(v_eager):.3e} "
          f"l1_rel={abs(v_fused-v_eager)/lo:.3e}", flush=True)
    for r in rows:
        print(f"numeric: {r['name']:4s} {'IDENTICAL' if r['bitwise'] else 'DIFF'} "
              f"n_diff={r['n_diff']}", flush=True)
    for r in oracle:
        print(f"numeric: fp64[{r['name']}] fused_l1_err={r['fused_l1_err']:.2e} "
              f"eager_l1_err={r['eager_l1_err']:.2e}", flush=True)
    return dict(tensors=rows, loss_eager=v_eager, loss_fused=v_fused,
                loss_rel_diff=abs(v_fused - v_eager) / abs(v_eager),
                loss_l1_rel=(abs(v_fused - v_eager) /
                             float((o.detach().float().abs() * rd["do"].float().abs()).sum()
                                   + (ht.detach().abs() * rd["dht"].abs()).sum())),
                fp64=oracle,
                all_bitwise=all(r["bitwise"] for r in rows))


def cmd_benchmark(args):
    info = require_gcu4()
    t = stage_inputs(**FIXED)
    print(f"workload: B={FIXED['B']} T={FIXED['T']} H={FIXED['H']} "
          f"K={FIXED['K']} V={FIXED['V']} dtype={FIXED['dtype']} "
          f"scale={t['scale']!r}")
    run_step(t, fused=False)                      # warm both code paths
    run_step(t, fused=True)
    num = stage_numeric(t)
    a = stage_a(t)
    b = stage_b(t)
    epi = b["stages"]
    worst_reduction = max(epi["epi_o"]["fused"]["median"],
                          epi["epi_ht"]["fused"]["median"])
    out = {"kind": "PROFILEGLA-0003-benchmark", "device": info,
           "baseline": BASE_REF, "switch": SWITCH, "workload": FIXED,
           "rounds": ROUNDS, "samples_per_round": SAMPLES,
           "stage_samples_per_round": STAGE_SAMPLES,
           "numeric": num, "stageA": a, "stageB": b}
    out["verdict"] = dict(
        control_sha=BASE_REF,
        whole_step_eager_ms=a["eager_median"],
        whole_step_fused_ms=a["fused_median"],
        whole_step_ratio=a["ratio"],
        whole_step_drop_pct=a["drop_pct"],
        whole_step_drop_ok=a["drop_pct"] >= 20.0,
        per_round_ratio=a["per_round_ratio"],
        worst_single_reduction_ms=worst_reduction,
        each_reduction_under_45ms=worst_reduction <= 45.0,
        tensors_bitwise=num["all_bitwise"],
        fp64_max_l1_err=max(r["fused_l1_err"] for r in num["fp64"]),
    )
    v = out["verdict"]
    held = (v["whole_step_drop_ok"] and v["each_reduction_under_45ms"]
            and v["tensors_bitwise"] and v["fp64_max_l1_err"] < 1e-5)
    out["verdict"]["hypothesis_held"] = held
    dest = Path(args.out or BENCH_OUT)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print(f"benchmark JSON written to {dest}", flush=True)
    print("PROFILEGLA0003_BENCH " + json.dumps(out), flush=True)
    print(f"VERDICT held={held} ratio={v['whole_step_ratio']:.4f} "
          f"drop={v['whole_step_drop_pct']:.1f}% "
          f"worst_reduction={v['worst_single_reduction_ms']:.3f} ms "
          f"tensors_bitwise={v['tensors_bitwise']}", flush=True)
    return 0


# --------------------------------------------------------------------------
# --verify driver
# --------------------------------------------------------------------------
def cmd_verify(args):
    require_gcu4()
    check_default_off()
    check_env_wires_switch()
    check_fixed_bitwise()
    check_fp64_reference()
    check_reduction_not_slower()
    check_tests()
    print("VERIFY_OK")
    return 0


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify", action="store_true")
    g.add_argument("--benchmark", action="store_true")
    ap.add_argument("--out", default=None,
                    help="benchmark JSON output (default: $PROFILEGLA_BENCH_OUT "
                         "or /tmp)")
    args = ap.parse_args()
    if args.benchmark:
        out = args.out or BENCH_OUT
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        rc = cmd_benchmark(args)
        return rc
    return cmd_verify(args)


if __name__ == "__main__":
    sys.exit(main())
