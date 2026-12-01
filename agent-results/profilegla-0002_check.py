#!/usr/bin/env python3
"""PROFILEGLA-0002 gate: ``--verify`` correctness, ``--benchmark`` paired A/B.

The scheduler calls this file with exactly one of ``--verify`` or ``--benchmark``
on physical GCU 4 (PCI ``63:00.0``), the only device this round may touch.  Both
modes bind the device first and refuse to run if the card does not report the
expected PCI address.

The single variable of this round is ``FLAGGEMS_ENFLAME_GLA_FUSED_STATE_SCAN``
(``chunk_h.FUSED_STATE_SCAN_ENABLED``): fold the per-chunk local-state GEMM into
the running state scan so the FP32 ``local_state`` tensor is never written and
re-read.  It defaults to off, and when off the production two-kernel path is
byte-for-byte the code it was before this round.

``--verify`` (blocking gate, non-zero on failure)
  1. process on GCU 4 and the card reports PCI ``63:00.0``;
  2. the switch is off in a fresh interpreter *and* the module attribute is
     False after import, i.e. production dispatch is unchanged by default;
  3. the repository's own dispatch/correctness suite
     ``tests/flag_attn/test_gla_dtype_dispatch.py`` passes -- that is the
     existing target test for this dispatch surface (``test_chunk_gla.py`` is
     the scheduler's separate ``correctness.original_matrix`` command);
  4. the env variable and the module attribute are the same knob: a subprocess
     with ``FLAGGEMS_ENFLAME_GLA_FUSED_STATE_SCAN=1`` must report True;
  5. enabling the switch must leave ``o``, ``ht``, ``h`` and all five gradients
     bit-identical to the control on the fixed workload *and* clear an
     independent FP64 CPU recurrence (a step-by-step reference, not the old
     fallback kernel).

``--benchmark`` (the official measurement)
  Stage A, the verdict: control versus fused on identical tensors in one
  process, alternating sides every round, >= 3 rounds, device-Event timed over
  the original whole-step closure (``chunk_gla`` + ``(o*do).sum() +
  (ht*dht).sum()`` + ``backward``) at the fixed overlay workload
  B=2 T=2048 H=16 K=V=512 bf16.  Raw samples, per-round ratios, whole-step,
  forward-only, backward and state-stage times, and a bitwise numerical
  comparison are printed.
  Stage B, scope only: the 12-cell GLA-008 matrix (4 shapes x 3 dtypes) is
  measured the same way so the report can state where the fused path is even
  reached.  Cells whose dtype/shape route to the fallback state kernel cannot be
  affected by the switch and therefore act as an extra placebo.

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
SWITCH = "FLAGGEMS_ENFLAME_GLA_FUSED_STATE_SCAN"
BASE_REF = "689f449baa4c786318150f3e70b712ae8b86d80a"
DISPATCH_TESTS = ["tests/flag_attn/test_gla_dtype_dispatch.py"]
BENCH_OUT = os.environ.get("PROFILEGLA_BENCH_OUT",
                           "/tmp/PROFILEGLA-0002-paired.jsonl")
ROUNDS = int(os.environ.get("PROFILEGLA_ROUNDS", "3"))
SAMPLES = int(os.environ.get("PROFILEGLA_STAGE_SAMPLES", "5"))
MATRIX_SHAPES = [(32, 64), (64, 64), (96, 128), (256, 64)]
MATRIX_DTYPES = ["fp16", "bf16", "fp32"]
# The fixed workload this round was asked to explain.
FIXED = dict(B=2, T=2048, H=16, K=512, V=512, dtype="bf16")
# Oracle case: same K/V, shorter T so the FP64 Python recurrence stays cheap.
ORACLE = dict(B=2, T=256, H=2, K=512, V=512, dtype="bf16")
THRESH = {"fp16": dict(rel=6e-3, abs_floor=1e-2),
          "bf16": dict(rel=3e-2, abs_floor=2e-2),
          "fp32": dict(rel=3e-5, abs_floor=1e-5)}
GLA_PREFIX = "FLAGGEMS_ENFLAME_GLA_"


# --------------------------------------------------------------------------
# device / process plumbing
# --------------------------------------------------------------------------
def _device_pci(index: int = HOST_DEVICE_INDEX):
    """Bus id of ``index`` as ``domain:bus:dev.func`` from ``efsmi``.

    ``efsmi -q -d PCIE --json-format`` nests the address under ``PCIe Info`` with
    the fields split (``Domain``/``Bus``/``Dev``/``Func``); a missing field must
    never be silently treated as a pass.
    """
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


def _run(cmd, env=None, timeout=3600):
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


def make_closures(t):
    """Whole step, forward only, backward only, state stage.

    ``state`` pre-computes ``g_cumsum`` outside the timed region and calls
    ``chunk_fwd_h`` directly, so it isolates the state stage from the attention
    kernels.  It is attribution evidence, never part of the verdict.
    """
    import torch
    from flag_attn import chunk_gla
    from flag_attn.runtime.backend._enflame.FLA import chunk_h
    from flag_attn.runtime.backend._enflame.FLA.cumsum import chunk_local_cumsum

    q, k, v, g, h0, do, dht, scale = (t["q"], t["k"], t["v"], t["g"],
                                      t["h0"], t["do"], t["dht"], t["scale"])
    B, T, H, K = q.shape
    V = v.shape[-1]
    gk = chunk_local_cumsum(g.detach(), 64, scale=1.4426950216,
                            cu_seqlens=None)

    def fwd():
        return chunk_gla(q=q, k=k, v=v, g=g, scale=scale, initial_state=h0,
                         output_final_state=True, cu_seqlens=None)

    def full():
        for x in (q, k, v, g, h0):
            x.grad = None
        o, ht = fwd()
        (o * do).sum().add((ht * dht).sum()).backward()
        return o, ht

    def state():
        return chunk_h.chunk_fwd_h(k=k.detach(), v=v.detach(), g=None, gk=gk,
                                   gv=None, h0=h0.detach(),
                                   output_final_state=True, cu_seqlens=None,
                                   chunk_size=64, states_in_fp32=False)

    return dict(full=full, fwd=fwd, state=state, B=B, T=T, H=H, K=K, V=V)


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


# --------------------------------------------------------------------------
# --verify
# --------------------------------------------------------------------------
def check_default_off():
    code = ("import importlib,json;"
            "m=importlib.import_module('flag_attn.runtime.backend._enflame.FLA.chunk_h');"
            "print('DEFAULT ' + json.dumps({'fused': bool(m.FUSED_STATE_SCAN_ENABLED),"
            "'max_chunks': int(m.FUSED_STATE_SCAN_MAX_CHUNKS)}))")
    proc = _run([PY, "-c", code], env=_clean_env())
    rec = None
    for line in proc.stdout.splitlines():
        if line.startswith("DEFAULT "):
            rec = json.loads(line[len("DEFAULT "):])
    if proc.returncode != 0 or rec is None:
        raise SystemExit(f"FAIL: cannot import the dispatch module\n{proc.stderr[-2000:]}")
    if rec["fused"]:
        raise SystemExit(f"FAIL: {SWITCH} defaults to ON; production behaviour changed")
    print(f"default: {SWITCH} off (production two-kernel route unchanged, "
          f"chunk guard={rec['max_chunks']})")


def check_env_wires_switch():
    """The env var and the module attribute must be the same knob."""
    code = ("import importlib,json;"
            "m=importlib.import_module('flag_attn.runtime.backend._enflame.FLA.chunk_h');"
            "print('DEFAULT ' + json.dumps({'fused': bool(m.FUSED_STATE_SCAN_ENABLED)}))")
    proc = _run([PY, "-c", code], env=_clean_env({SWITCH: "1"}))
    flag = None
    for line in proc.stdout.splitlines():
        if line.startswith("DEFAULT "):
            flag = json.loads(line[len("DEFAULT "):])["fused"]
    if proc.returncode != 0 or flag is None:
        raise SystemExit(f"FAIL: cannot import with {SWITCH}=1\n{proc.stderr[-2000:]}")
    if not flag:
        raise SystemExit(f"FAIL: {SWITCH}=1 did not enable the experiment")
    print(f"switch: {SWITCH}=1 enables the fused path (same knob as the attribute)")


def _oracle(cpu, B, T, H, K, V):
    """Independent FP64 CPU recurrence, one timestep at a time."""
    import torch
    q = cpu["q64"].clone().requires_grad_()
    k = cpu["k64"].clone().requires_grad_()
    v = cpu["v64"].clone().requires_grad_()
    g = cpu["g64"].clone().requires_grad_()
    h0 = cpu["h064"].clone().requires_grad_()
    state = h0
    outs = []
    with torch.enable_grad():
        for i in range(T):
            state = state * g[:, i].exp().unsqueeze(-1)
            state = state + k[:, i].unsqueeze(-1) * v[:, i].unsqueeze(-2)
            outs.append(torch.einsum("bhk,bhkv->bhv",
                                     q[:, i] * (K ** -0.5), state))
        o = torch.stack(outs, dim=1)
        loss = (o * cpu["do64"]).sum() + (state * cpu["dht64"]).sum()
        loss.backward()
    return dict(o=o.detach(), ht=state.detach(), dq=q.grad, dk=k.grad,
                dv=v.grad, dg=g.grad, dh0=h0.grad)


def _grade(cur, ref, dtype):
    """rel_rms against an FP64 reference, with an absolute floor per dtype."""
    import torch
    thr = THRESH[dtype]
    rows = []
    for name in ("o", "ht", "dq", "dk", "dv", "dg", "dh0"):
        a = cur[name].float()
        b = ref[name].float()
        shared_nan = bool(torch.equal(torch.isnan(a), torch.isnan(b)))
        d = torch.nan_to_num((a - b).abs(), nan=0.0)
        rel = float(d.pow(2).mean().sqrt()
                    / (torch.nan_to_num(b, nan=0.0).pow(2).mean().sqrt() + 1e-30))
        mx = float(d.max())
        ok = shared_nan and (rel < thr["rel"] or mx < thr["abs_floor"])
        rows.append(dict(name=name, ok=ok, rel_rms=rel, max_abs=mx,
                         nan_shared=shared_nan))
    return rows


def check_numerics():
    """Fused must be bit-identical to control and clear the FP64 oracle."""
    import importlib
    import torch
    from flag_attn import chunk_gla

    mod = importlib.import_module(
        "flag_attn.runtime.backend._enflame.FLA.chunk_h")
    if mod.FUSED_STATE_SCAN_ENABLED:
        raise SystemExit("FAIL: fused path is on before the comparison starts")
    ok = True

    # (a) fixed workload, full sequence: bitwise against the control.
    fx = FIXED
    t = stage_inputs(fx["dtype"], fx["B"], fx["T"], fx["H"], fx["K"], fx["V"])
    def one(fused):
        mod.FUSED_STATE_SCAN_ENABLED = fused
        for x in (t["q"], t["k"], t["v"], t["g"], t["h0"]):
            x.grad = None
        o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"],
                          scale=t["scale"], initial_state=t["h0"],
                          output_final_state=True, cu_seqlens=None)
        (o * t["do"]).sum().add((ht * t["dht"]).sum()).backward()
        torch.gcu.synchronize()
        return dict(o=o.detach().float().cpu(), ht=ht.detach().float().cpu(),
                    dq=t["q"].grad.float().cpu(), dk=t["k"].grad.float().cpu(),
                    dv=t["v"].grad.float().cpu(), dg=t["g"].grad.float().cpu(),
                    dh0=t["h0"].grad.float().cpu())

    ctl = one(False)
    exp = one(True)
    mod.FUSED_STATE_SCAN_ENABLED = False
    for name in ctl:
        if not torch.equal(ctl[name], exp[name]):
            d = (ctl[name] - exp[name]).abs().max().item()
            print(f"  FAIL {fx['B']}x{fx['T']}x{fx['H']}x{fx['K']}x{fx['V']} "
                  f"{fx['dtype']} {name}: not bitwise, max_abs={d:.3e}")
            ok = False
    print(f"fixed workload {fx['B']}x{fx['T']}x{fx['H']}x{fx['K']}x{fx['V']} "
          f"{fx['dtype']}: bitwise identical to control on o/ht/dq/dk/dv/dg/dh0")
    del t, ctl, exp
    torch.gcu.empty_cache()

    # (b) shorter sequence: absolute correctness against an FP64 recurrence.
    oc = ORACLE
    t = stage_inputs(oc["dtype"], oc["B"], oc["T"], oc["H"], oc["K"], oc["V"])
    mod.FUSED_STATE_SCAN_ENABLED = True
    for x in (t["q"], t["k"], t["v"], t["g"], t["h0"]):
        x.grad = None
    o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"], scale=t["scale"],
                      initial_state=t["h0"], output_final_state=True,
                      cu_seqlens=None)
    (o * t["do"]).sum().add((ht * t["dht"]).sum()).backward()
    torch.gcu.synchronize()
    cur = dict(o=o.detach().float().cpu(), ht=ht.detach().float().cpu(),
               dq=t["q"].grad.float().cpu(), dk=t["k"].grad.float().cpu(),
               dv=t["v"].grad.float().cpu(), dg=t["g"].grad.float().cpu(),
               dh0=t["h0"].grad.float().cpu())
    mod.FUSED_STATE_SCAN_ENABLED = False
    ref = _oracle(t["cpu"], oc["B"], oc["T"], oc["H"], oc["K"], oc["V"])
    rows = _grade(cur, ref, oc["dtype"])
    bad = [r for r in rows if not r["ok"]]
    print(f"oracle {oc['B']}x{oc['T']}x{oc['H']}x{oc['K']}x{oc['V']} "
          f"{oc['dtype']}: {len(rows) - len(bad)}/{len(rows)} tensors pass "
          f"({THRESH[oc['dtype']]['rel']:.0e} rel or "
          f"{THRESH[oc['dtype']]['abs_floor']:.0e} abs)")
    for r in rows:
        print(f"   {r['name']:>4} rel_rms={r['rel_rms']:.3e} "
              f"max_abs={r['max_abs']:.3e} shared_nan={r['nan_shared']} "
              f"{'ok' if r['ok'] else 'FAIL'}")
    if bad:
        ok = False
    if not ok:
        raise SystemExit("FAIL: numerical gate")
    print("numeric: fused is bit-identical to control and clears the FP64 oracle")


def check_tests():
    proc = _run([PY, "-m", "pytest", *DISPATCH_TESTS, "-q"], env=_clean_env(),
                timeout=3600)
    tail = "\n".join(proc.stdout.splitlines()[-12:])
    print(tail)
    if proc.returncode != 0:
        raise SystemExit(f"FAIL: {DISPATCH_TESTS} rc={proc.returncode}\n"
                         f"{proc.stderr[-2000:]}")


def cmd_verify(_args):
    require_gcu4()
    check_default_off()
    check_env_wires_switch()
    check_numerics()
    check_tests()
    print("VERIFY_OK")


# --------------------------------------------------------------------------
# --benchmark
# --------------------------------------------------------------------------
def _pair(t, rounds, samples, sides=("control", "fused"), warmup=2):
    """Alternating control/fused rounds on identical tensors, one process.

    ``chunk_h.FUSED_STATE_SCAN_ENABLED`` is the exact variable the env sets, so
    flipping the attribute in-process is the same switch without paying a new
    interpreter and a new compile per side.
    """
    import importlib
    mod = importlib.import_module(
        "flag_attn.runtime.backend._enflame.FLA.chunk_h")
    c = make_closures(t)
    stages = {name: dict(ms=[]) for name in c if name in ("full", "fwd", "state")}
    rows = []
    for r in range(rounds):
        order = list(sides)
        if r % 2:
            order.reverse()
        row = {"round": r, "samples": {}, "numeric": None}
        snaps = {}
        for side in order:
            mod.FUSED_STATE_SCAN_ENABLED = (side == "fused")
            ms = {}
            for stage in stages:
                ms[stage] = timed(c[stage], samples, warmup)
            row["samples"][side] = ms
            o, ht = c["full"]()
            snaps[side] = _snap(t, o, ht)
        mod.FUSED_STATE_SCAN_ENABLED = False
        row["numeric"] = _compare(snaps["control"], snaps["fused"])
        row["bitwise"] = all(v["bitwise"] for v in row["numeric"].values())
        # Per-round medians live on the row so both stages can aggregate the
        # same way and no caller has to recompute them.
        for side in sides:
            row[f"{side}_median"] = {k: statistics.median(v)
                                     for k, v in row["samples"][side].items()}
        row["ratio_full"] = (row["fused_median"]["full"]
                             / row["control_median"]["full"])
        row["ratio_state"] = (row["fused_median"]["state"]
                              / row["control_median"]["state"])
        rows.append(row)
    return rows


def _snap(t, o, ht):
    """Every tensor the comparison covers, as CPU FP32, NaN patterns included."""
    return {"o": o.detach().float().cpu(), "ht": ht.detach().float().cpu(),
            "dq": t["q"].grad.float().cpu(), "dk": t["k"].grad.float().cpu(),
            "dv": t["v"].grad.float().cpu(), "dg": t["g"].grad.float().cpu(),
            "dh0": t["h0"].grad.float().cpu()}


def _compare(a, b):
    import torch
    out = {}
    for name in a:
        x, y = a[name], b[name]
        out[name] = {"bitwise": bool(torch.equal(x, y)),
                     "equal_nan": bool(torch.equal(torch.isnan(x), torch.isnan(y))),
                     "max_abs": float((x - y).abs().max())}
    return out


def cmd_stage_a():
    t = stage_inputs(FIXED["dtype"], FIXED["B"], FIXED["T"], FIXED["H"],
                     FIXED["K"], FIXED["V"])
    rows = _pair(t, ROUNDS, SAMPLES)
    print(f"\n== stage A  fixed workload B={FIXED['B']} T={FIXED['T']} "
          f"H={FIXED['H']} K=V={FIXED['K']} {FIXED['dtype']}  device=gcu:4")
    print("   protocol: chunk_gla + (o*do).sum() + (ht*dht).sum() + backward, "
          f"device Events, {ROUNDS} rounds x {SAMPLES} samples/side")
    rec = {"kind": "stageA", **{k: FIXED[k] for k in FIXED}, "rounds": ROUNDS,
           "samples_per_round": SAMPLES, "device": 4, "pci": EXPECTED_PCI,
           "raw_rounds": rows}
    for row in rows:
        parts = []
        for side in ("control", "fused"):
            s = row["samples"][side]
            parts.append(f"{side} full {[round(x, 3) for x in s['full']]}")
            parts.append(f"   {side} fwd {[round(x, 3) for x in s['fwd']]} "
                         f"state {[round(x, 3) for x in s['state']]}")
        print("   round %d: %s" % (row["round"], "\n            ".join(parts)))
        print(f"            ratio full={row['ratio_full']:.4f} "
              f"state={row['ratio_state']:.4f} "
              f"bitwise={row['bitwise']} "
              f"worst_max_abs={max(v['max_abs'] for v in row['numeric'].values()):.1e}")
    allc = [x for r in rows for x in r["samples"]["control"]["full"]]
    alle = [x for r in rows for x in r["samples"]["fused"]["full"]]
    sc = [x for r in rows for x in r["samples"]["control"]["state"]]
    se = [x for r in rows for x in r["samples"]["fused"]["state"]]
    rec.update({"control_full_median": statistics.median(allc),
                "fused_full_median": statistics.median(alle),
                "control_state_median": statistics.median(sc),
                "fused_state_median": statistics.median(se),
                "full_ratio": statistics.median(alle) / statistics.median(allc),
                "state_ratio": statistics.median(se) / statistics.median(sc),
                "per_round_full_ratio": [r["ratio_full"] for r in rows],
                "per_round_state_ratio": [r["ratio_state"] for r in rows],
                "bitwise_all": all(r["bitwise"] for r in rows)})
    print(f"   control full={rec['control_full_median']:.3f} ms  "
          f"fused full={rec['fused_full_median']:.3f} ms  "
          f"ratio={rec['full_ratio']:.4f}  "
          f"rounds={[round(x, 4) for x in rec['per_round_full_ratio']]}")
    print(f"   control state={rec['control_state_median']:.3f} ms  "
          f"fused state={rec['fused_state_median']:.3f} ms  "
          f"ratio={rec['state_ratio']:.4f}  "
          f"rounds={[round(x, 4) for x in rec['per_round_state_ratio']]}")
    del t
    return rec


def cmd_stage_b():
    """Scope only: which of the 12 GLA-008 cells even reach the fused path."""
    out = []
    for shape in MATRIX_SHAPES:
        for dtype in MATRIX_DTYPES:
            (K, V) = shape
            t = stage_inputs(dtype, 2, 256, 2, K, V)
            rows = _pair(t, ROUNDS, 3)
            allc = [x for r in rows for x in r["samples"]["control"]["full"]]
            alle = [x for r in rows for x in r["samples"]["fused"]["full"]]
            sc = [x for r in rows for x in r["samples"]["control"]["state"]]
            se = [x for r in rows for x in r["samples"]["fused"]["state"]]
            rec = {"kind": "stageB", "shape": [K, V], "dtype": dtype,
                   "B": 2, "T": 256, "H": 2, "rounds": ROUNDS,
                   "control_full_median": statistics.median(allc),
                   "fused_full_median": statistics.median(alle),
                   "full_ratio": statistics.median(alle) / statistics.median(allc),
                   "state_ratio": statistics.median(se) / statistics.median(sc),
                   "bitwise_all": all(r["bitwise"] for r in rows),
                   "per_round_full_ratio": [r["ratio_full"] for r in rows]}
            print(f"   {K}x{V:>4} {dtype:>4}: control={rec['control_full_median']:8.3f} "
                  f"fused={rec['fused_full_median']:8.3f} "
                  f"full_ratio={rec['full_ratio']:.4f} "
                  f"state_ratio={rec['state_ratio']:.4f} "
                  f"bitwise={rec['bitwise_all']}")
            out.append(rec)
            del t
    return out


def cmd_benchmark(_args):
    info = require_gcu4()
    out_path = Path(BENCH_OUT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    header = {"kind": "header", "commit": BASE_REF, "device": info,
              "switch": SWITCH, "protocol": "whole step: chunk_gla + "
              "(o*do).sum() + (ht*dht).sum() + backward, device Events",
              "rounds": ROUNDS, "samples_per_round": SAMPLES}
    with out_path.open("a") as fh:
        fh.write(json.dumps(header) + "\n")
    a = cmd_stage_a()
    with out_path.open("a") as fh:
        fh.write(json.dumps(a) + "\n")
    print("\n== stage B  12-cell GLA-008 matrix (scope only)")
    b = cmd_stage_b()
    for rec in b:
        with out_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
    print(f"\nraw: {out_path}")
    if not a["bitwise_all"]:
        raise SystemExit("FAIL: fused is not bit-identical to control")
    if a["full_ratio"] >= 1.0:
        print(f"note: fused whole step is not faster "
              f"(ratio {a['full_ratio']:.4f}); reported as a neutral/negative result")
    print("BENCHMARK_OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()
    if args.verify == args.benchmark:
        ap.error("pass exactly one of --verify or --benchmark")
    if args.verify:
        cmd_verify(args)
    else:
        cmd_benchmark(args)


if __name__ == "__main__":
    main()
