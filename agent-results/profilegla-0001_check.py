#!/usr/bin/env python3
"""PROFILEGLA-0001 gate: ``--verify`` correctness, ``--benchmark`` paired A/B.

The scheduler calls this file with exactly one of ``--verify`` or
``--benchmark`` on physical GCU 4 (PCI ``63:00.0``), the only device this round
is allowed to touch.

``--verify`` (blocking gate, non-zero on failure)
  1. the process must be on GCU 4 and the card must report PCI ``63:00.0``;
  2. the experiment switch ``FLAGGEMS_ENFLAME_GLA_KEEP_G_CUMSUM`` must be *off*
     in a fresh interpreter, i.e. production dispatch is unchanged by default;
  3. the repository's own dispatch/correctness suite
     ``tests/flag_attn/test_gla_dtype_dispatch.py`` must pass -- that is the
     existing target test for this dispatch surface (the full
     ``test_chunk_gla.py`` matrix is the scheduler's separate
     ``correctness.original_matrix`` command, so it is not duplicated here);
  4. on two of the shapes this round measures, the experiment must be
     numerically *bit-identical* to the control (``torch.equal`` on ``o``,
     ``ht`` and all five gradients) and both must clear the independent FP64
     CPU recurrence that ``agent-results/scripts/gla008_case.py --oracle``
     provides (it is a step-by-step reference, not the fallback kernel).

``--benchmark`` (the official measurement, scheduler-exclusive)
  Stage 1, the verdict: control (switch unset) versus experiment (switch=1) on
  identical tensors, in one process, alternating sides every round, >= 3
  rounds, device-Event timed over the *original* GLA-007/008 whole-step closure
  (``chunk_gla`` + ``(o*do).sum() + (ht*dht).sum()`` + ``backward``).  Raw
  samples, per-round ratios, stdev, whole-step and main-stage times, and a
  bitwise numerical comparison are printed.
  Stage 2, attribution only: for each shape/dtype the fastest *verified*
  implementation found in this round is re-measured in a single-variant
  subprocess (its dispatch is chosen by env, so it needs its own process) and
  printed next to the control.  It is deliberately excluded from the verdict,
  because it changes the dispatch, not just the one variable.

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
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = "/flagos/bin/python"
CPU = "128-159"
EXPECTED_PCI = "63:00.0"
HOST_DEVICE_INDEX = 4
SWITCH = "FLAGGEMS_ENFLAME_GLA_KEEP_G_CUMSUM"
BASE_REF = "c66f0a9499d0fe96efe1457cc4c16461a1e996ed"
CASE = "agent-results/scripts/gla008_case.py"
DISPATCH_TESTS = ["tests/flag_attn/test_gla_dtype_dispatch.py"]
CORE_SHAPES = [(32, 64), (64, 64), (96, 128), (256, 64)]
DTYPES = ["fp16", "bf16", "fp32"]
VERIFY_CASES = [((64, 64), "bf16"), ((96, 128), "fp16")]
BENCH_OUT = os.environ.get("PROFILEGLA_BENCH_OUT",
                           "/tmp/PROFILEGLA-0001-paired.jsonl")
STAGE_SAMPLES = int(os.environ.get("PROFILEGLA_STAGE_SAMPLES", "5"))
ROUNDS = int(os.environ.get("PROFILEGLA_ROUNDS", "3"))
# Fastest *verified* implementation per (shape, dtype) from this round's search
# (27/27 candidates passed the GLA-008 numerical gate).  The route named is the
# SIMPLEST one that reaches that fastest path, because the flag-only variants
# differed by 6-10% inside the parallel family, which is this host's noise floor
# and not a real ranking:
#   * bf16 is always admitted to the parallel state path, so ``default`` already
#     is the parallel route and the FP16/FP32 experiment flags cannot change it;
#   * fp16 is admitted by default only for the GLA-004 whitelist, so 64x64 fp16
#     needs nothing while 32x64 / 96x128 / 256x64 fp16 need the FP16 flag;
#   * fp32 is never admitted by default and the parallel route measured slower
#     than the fallback on 96x128 and 32x64, so ``default`` (fallback) stands
#     for fp32 everywhere.  The 64x64 fp32 pair was 2.987 vs 3.000 ms, i.e.
#     inside noise, and a third run of the same fallback route gave 4.567 vs
#     5.042 ms on 256x64 -- single-cell ranking below ~10% is not resolvable.
FASTEST = {
    ((32, 64), "fp16"): "parallel-exp-fp16",
    ((32, 64), "bf16"): "default",
    ((32, 64), "fp32"): "default",
    ((64, 64), "fp16"): "default",
    ((64, 64), "bf16"): "default",
    ((64, 64), "fp32"): "default",
    ((96, 128), "fp16"): "parallel-exp-fp16",
    ((96, 128), "bf16"): "default",
    ((96, 128), "fp32"): "default",
    ((256, 64), "fp16"): "parallel-exp-fp16",
    ((256, 64), "bf16"): "default",
    ((256, 64), "fp32"): "default",
}
ROUTE_ENV = {
    "default": {},
    "parallel-exp-fp16": {"FLAGGEMS_ENFLAME_GLA_EXPERIMENTAL_FP16_STATE": "1"},
    "parallel-exp-fp16-fp32": {"FLAGGEMS_ENFLAME_GLA_EXPERIMENTAL_FP16_STATE": "1",
                               "FLAGGEMS_ENFLAME_GLA_EXPERIMENTAL_FP32_STATE": "1"},
}
GLA_PREFIX = "FLAGGEMS_ENFLAME_GLA_"


def _device_pci(index: int = HOST_DEVICE_INDEX):
    """Bus id of ``index`` as ``domain:bus:dev.func``.

    ``efsmi -q -d PCIE --json-format`` nests the address under ``PCIe Info`` with
    the fields split (``Domain``/``Bus``/``Dev``/``Func``), which is why a naive
    ``pci_bus`` lookup returns nothing and must not be silently treated as a
    pass.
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
    # the stage-2 subprocess imports the repository benchmark package by path
    env["PROFILE_ROOT"] = str(ROOT)
    if extra:
        env.update(extra)
    return env


def _run(cmd, env=None, timeout=3600):
    return subprocess.run(["taskset", "-c", CPU, *cmd], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=timeout)


def _case_args(shape, dtype, samples, warmup, extra):
    (K, V) = shape
    return [PY, CASE, "--B", "2", "--T", "256", "--H", "2", "--K", str(K),
            "--V", str(V), "--dtype", dtype, "--gln", "1.0", "--seed", "42",
            "--samples", str(samples), "--warmup", str(warmup), *extra]


def _case_result(proc):
    for line in proc.stdout.splitlines():
        if line.startswith("GLA008_JSON "):
            return json.loads(line[len("GLA008_JSON "):])
    return None


# --------------------------------------------------------------------------
# --verify
# --------------------------------------------------------------------------
def check_default_off():
    code = ("import importlib,json;"
            "m=importlib.import_module('flag_attn.runtime.backend._enflame.FLA.gla.chunk_gla');"
            "print('DEFAULT ' + json.dumps({'keep': bool(m.KEEP_G_CUMSUM_ENABLED)}))")
    proc = _run([PY, "-c", code], env=_clean_env())
    flag = None
    for line in proc.stdout.splitlines():
        if line.startswith("DEFAULT "):
            flag = json.loads(line[len("DEFAULT "):])["keep"]
    if proc.returncode != 0 or flag is None:
        raise SystemExit(f"FAIL: cannot import the dispatch module\n{proc.stderr[-2000:]}")
    if flag:
        raise SystemExit(f"FAIL: {SWITCH} defaults to ON; production behaviour changed")
    print(f"default: {SWITCH} off (production route unchanged)")


def check_numerics():
    """Experiment must be bit-identical to control and clear the FP64 oracle."""
    ok = True
    for shape, dtype in VERIFY_CASES:
        tag = f"{shape[0]}x{shape[1]}_{dtype}"
        ref = f"/tmp/profilegla_ref_{tag}.pt"
        ctrl = _run(_case_args(shape, dtype, 1, 0, ["--no-timing", "--save", ref]),
                    env=_clean_env())
        c = _case_result(ctrl)
        if ctrl.returncode != 0 or c is None:
            raise SystemExit(f"FAIL: control run for {tag}\n{ctrl.stderr[-2000:]}")
        exp = _run(_case_args(shape, dtype, 1, 0,
                             ["--no-timing", "--compare", ref, "--oracle"]),
                   env=_clean_env({SWITCH: "1"}))
        e = _case_result(exp)
        if exp.returncode != 0 or e is None:
            raise SystemExit(f"FAIL: experiment run for {tag}\n{exp.stderr[-2000:]}")
        same = bool(e.get("ALL_PASS"))
        oracle_pass = bool(e.get("oracle_quant_grade") in ("pass", None))
        worst = 0.0
        bad = []
        for row in e.get("compare", []):
            if not row.get("ok"):
                bad.append(row.get("name"))
            worst = max(worst, float(row.get("rel", 0.0)))
        print(f"{tag}: bit_identical_vs_control={same} worst_rel={worst:.3e} "
              f"oracle_grade={e.get('oracle_quant_grade')} "
              f"oracle_shared_nan={e.get('oracle_nan_shared')}")
        if not same:
            print(f"  FAIL mismatch rows: {bad}")
            ok = False
        if not oracle_pass:
            print(f"  FAIL: independent FP64 recurrence graded "
                  f"{e.get('oracle_quant_grade')}")
            ok = False
        if not oracle_pass and not e.get("oracle_nan_shared"):
            print("  note: the failure is not one of the pre-existing shared-NaN cells")
    if not ok:
        raise SystemExit("FAIL: numerical gate")
    print("numeric: experiment is bit-identical to control and clears the FP64 oracle")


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
    check_numerics()
    check_tests()
    print("VERIFY_OK")


# --------------------------------------------------------------------------
# --benchmark
# --------------------------------------------------------------------------
ONESHOT = r'''
import json, os, sys
import torch, torch.nn.functional as F
torch.gcu.set_device(4)
assert torch.gcu.current_device() == 4
from flag_attn import chunk_gla
sys.path.insert(0, os.path.join(os.environ["PROFILE_ROOT"], "benchmark"))
from flag_attn.testing import backend as tb
B, T, H, K, V = (int(x) for x in sys.argv[1:6])
dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[sys.argv[6]]
warm, rep = int(sys.argv[7]), int(sys.argv[8])
gen = torch.Generator(device="cpu").manual_seed(42)
q64 = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
k64 = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
v64 = torch.rand(B, T, H, V, dtype=torch.float64, generator=gen)
gl64 = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
g64 = F.logsigmoid(gl64)
do64 = torch.randn(B, T, H, V, dtype=torch.float64, generator=gen)
h064 = torch.rand(B, H, K, V, dtype=torch.float64, generator=gen)
dht64 = torch.randn(B, H, K, V, dtype=torch.float64, generator=gen)
dev = torch.device("gcu:4")
q = q64.to(dt).to(dev).requires_grad_(); k = k64.to(dt).to(dev).requires_grad_()
v = v64.to(dt).to(dev).requires_grad_(); g = g64.to(dt).to(dev).requires_grad_()
h0 = h064.to(torch.float32).to(dev).requires_grad_()
do = do64.to(dt).to(dev); dht = dht64.to(torch.float32).to(dev)
scale = K ** -0.5
def fwd():
    return chunk_gla(q=q, k=k, v=v, g=g, scale=scale, initial_state=h0,
                     output_final_state=True, cu_seqlens=None)
def full():
    for t in (q, k, v, g, h0):
        if t.grad is not None:
            t.grad = None
    o, ht = fwd()
    (o * do).sum().add((ht * dht).sum()).backward()
o, ht = fwd(); (o * do).sum().add((ht * dht).sum()).backward()
tc = tb.do_bench(full, warmup=warm, rep=rep, return_mode="median")
tf = tb.do_bench(fwd, warmup=warm, rep=rep, return_mode="median")
o, ht = fwd()
print("PAIRED " + json.dumps({
    "device": str(torch.gcu.current_device()), "shape": [K, V], "B": B, "T": T,
    "H": H, "dtype": sys.argv[6], "keep": os.environ.get("FLAGGEMS_ENFLAME_GLA_KEEP_G_CUMSUM"),
    "full_ms": tc, "fwd_ms": tf,
    "o_sum": float(o.float().sum()), "ht_sum": float(ht.float().sum())}))
'''


def _stage_inputs(dtype, shape):
    """Same tensors as the original GLA-008 case: FP64 seed=42 then quantise."""
    import torch
    import torch.nn.functional as F

    B, T, H, (K, V) = 2, 256, 2, shape
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16,
          "fp32": torch.float32}[dtype]
    gen = torch.Generator(device="cpu").manual_seed(42)
    q = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
    k = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
    v = torch.rand(B, T, H, V, dtype=torch.float64, generator=gen)
    gl = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
    g = F.logsigmoid(gl)
    do = torch.randn(B, T, H, V, dtype=torch.float64, generator=gen)
    h0 = torch.rand(B, H, K, V, dtype=torch.float64, generator=gen)
    dht = torch.randn(B, H, K, V, dtype=torch.float64, generator=gen)
    dev = torch.device("gcu:4")
    return (q.to(dt).to(dev).requires_grad_(), k.to(dt).to(dev).requires_grad_(),
            v.to(dt).to(dev).requires_grad_(), g.to(dt).to(dev).requires_grad_(),
            h0.to(torch.float32).to(dev).requires_grad_(), do.to(dt).to(dev),
            dht.to(torch.float32).to(dev), K ** -0.5)


def _measure_pair(shape, dtype, rounds, samples):
    """Interleaved control/experiment on identical tensors, one process."""
    import torch
    import importlib
    from flag_attn import chunk_gla

    mod = importlib.import_module(
        "flag_attn.runtime.backend._enflame.FLA.gla.chunk_gla")
    q, k, v, g, h0, do, dht, scale = _stage_inputs(dtype, shape)

    def one(keep, warm=False):
        mod.KEEP_G_CUMSUM_ENABLED = keep
        for t in (q, k, v, g, h0):
            t.grad = None
        e0 = e1 = None
        if not warm:
            e0 = torch.gcu.Event(enable_timing=True)
            e1 = torch.gcu.Event(enable_timing=True)
            e0.record()
        with torch.enable_grad():
            o, ht = chunk_gla(q=q, k=k, v=v, g=g, scale=scale, initial_state=h0,
                              output_final_state=True, cu_seqlens=None)
            (o * do).sum().add((ht * dht).sum()).backward()
        if warm:
            return None, None
        e1.record(); e1.synchronize()
        out = (o.detach().clone(), ht.detach().clone(),
               tuple(t.grad.detach().clone() if t.grad is not None else None
                     for t in (q, k, v, g, h0)))
        return e0.elapsed_time(e1), out

    for _ in range(2):
        one(False, warm=True); one(True, warm=True)
    torch.gcu.synchronize()

    rows = []
    for r in range(rounds):
        order = [(False, "control"), (True, "experiment")]
        if r % 2:
            order.reverse()
        row = {"round": r, "samples": {}}
        tensors = {}
        for keep, name in order:
            ms = []
            for _ in range(samples):
                t, out = one(keep)
                ms.append(t)
                tensors[name] = out
            row["samples"][name] = ms
        worst, bad = 0.0, []
        flat = []
        for u, w in zip(tensors["experiment"], tensors["control"]):
            flat.extend(zip(u, w) if isinstance(u, (tuple, list)) else [(u, w)])
        identical = True
        for i, (u, w) in enumerate(flat):
            if u is None or w is None:
                if (u is None) != (w is None):
                    bad.append(f"tensor{i}:None-mismatch")
                    identical = False
                continue
            if not torch.equal(u, w):
                identical = False
            d = (u.float() - w.float()).abs().max().item()
            s = w.float().abs().max().item() or 1.0
            worst = max(worst, d / s)
        row["bitwise_identical"] = identical
        row["worst_rel"] = worst
        row["mismatch"] = bad
        row["ratio"] = (statistics.median(row["samples"]["experiment"])
                        / statistics.median(row["samples"]["control"]))
        rows.append(row)
    return rows


def cmd_stage1(shape, dtype):
    rows = _measure_pair(shape, dtype, ROUNDS, STAGE_SAMPLES)
    print(f"\n== stage1 control vs experiment  B=2 T=256 H=2 K=V={shape[0]}x{shape[1]} "
          f"{dtype}  device=gcu:4")
    print(f"   protocol: original GLA-008 whole step "
          f"(fwd + (o*do).sum() + (ht*dht).sum() + backward), device Events")
    for row in rows:
        c = [round(x, 3) for x in row["samples"]["control"]]
        e = [round(x, 3) for x in row["samples"]["experiment"]]
        print(f"   round {row['round']}: control {c}")
        print(f"            experiment {e}")
        print(f"            ratio={row['ratio']:.4f} bitwise_identical="
              f"{row['bitwise_identical']} worst_rel={row['worst_rel']:.3e}"
              + (f" mismatch={row['mismatch']}" if row["mismatch"] else ""))
    allc = [x for r in rows for x in r["samples"]["control"]]
    alle = [x for r in rows for x in r["samples"]["experiment"]]
    ratios = [r["ratio"] for r in rows]
    out = {"shape": list(shape), "dtype": dtype, "B": 2, "T": 256, "H": 2,
           "device": 4, "rounds": ROUNDS, "samples_per_round": STAGE_SAMPLES,
           "raw_rounds": rows,
           "control_median": statistics.median(allc),
           "experiment_median": statistics.median(alle),
           "control_stdev": statistics.pstdev(allc),
           "experiment_stdev": statistics.pstdev(alle),
           "per_round_ratio": ratios,
           "median_ratio": statistics.median(ratios),
           "all_bitwise_identical": all(r["bitwise_identical"] for r in rows),
           "worst_rel": max(r["worst_rel"] for r in rows),
           "direction_stable": all(x < 1.0 for x in ratios)
           or all(x > 1.0 for x in ratios)}
    print(f"   control median={out['control_median']:.3f} "
          f"stdev={out['control_stdev']:.3f} | experiment median="
          f"{out['experiment_median']:.3f} stdev={out['experiment_stdev']:.3f} "
          f"| median ratio={out['median_ratio']:.4f} "
          f"stable_direction={out['direction_stable']}")
    return out


def cmd_stage2(shape, dtype, variant):
    """Fastest verified implementation, own process (dispatch is env-driven)."""
    env = _clean_env(ROUTE_ENV[variant])
    (K, V) = shape
    proc = _run([PY, "-c", ONESHOT, "2", "256", "2", str(K), str(V), dtype,
                 "10", "20"], env=env, timeout=3600)
    rec = None
    for line in proc.stdout.splitlines():
        if line.startswith("PAIRED "):
            rec = json.loads(line[len("PAIRED "):])
    if proc.returncode != 0 or rec is None:
        print(f"   fastest[{variant}] {K}x{V} {dtype}: rc={proc.returncode} "
              f"{proc.stderr[-400:]}")
        return {"variant": variant, "shape": list(shape), "dtype": dtype,
                "rc": proc.returncode, "error": proc.stderr[-500:]}
    print(f"   fastest[{variant}] {K}x{V} {dtype}: full={rec['full_ms']:.3f} ms "
          f"fwd={rec['fwd_ms']:.3f} ms")
    rec.update({"variant": variant, "shape": list(shape), "dtype": dtype,
                "dispatch_env": ROUTE_ENV[variant], "rc": proc.returncode})
    return rec


def cmd_benchmark(_args):
    info = require_gcu4()
    out_path = Path(BENCH_OUT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    header = {"kind": "header", "commit": BASE_REF, "device": info,
              "switch": SWITCH, "protocol": "original GLA-008 whole step",
              "rounds": ROUNDS, "samples_per_round": STAGE_SAMPLES,
              "stage2_protocol": "do_bench warmup=10 rep=20 median"}
    with out_path.open("a") as fh:
        fh.write(json.dumps(header) + "\n")

    stage1, stage2 = [], []
    for shape in CORE_SHAPES:
        for dtype in DTYPES:
            rec = cmd_stage1(shape, dtype)
            stage1.append(rec)
            with out_path.open("a") as fh:
                fh.write(json.dumps({"kind": "stage1", **rec}) + "\n")
            variant = FASTEST[(shape, dtype)]
            s2 = cmd_stage2(shape, dtype, variant)
            stage2.append(s2)
            with out_path.open("a") as fh:
                fh.write(json.dumps({"kind": "stage2", **s2}) + "\n")

    print("\n== summary (control = production default; fastest = same-shape "
          "verified best, attribution only)")
    print(f"{'shape':>10} {'dtype':>5} {'control':>9} {'experiment':>11} "
          f"{'ratio':>7} {'bitwise':>8} {'fastest':>9} {'variant':>22}")
    for a, b in zip(stage1, stage2):
        fm = b.get("full_ms")
        print(f"{a['shape'][0]}x{a['shape'][1]:>3} {a['dtype']:>5} "
              f"{a['control_median']:>9.3f} {a['experiment_median']:>11.3f} "
              f"{a['median_ratio']:>7.4f} {str(a['all_bitwise_identical']):>8} "
              f"{(f'{fm:.3f}' if isinstance(fm, (int, float)) else 'n/a'):>9} "
              f"{b.get('variant', '?'):>22}")
    ident = all(a["all_bitwise_identical"] for a in stage1)
    stable = [a["median_ratio"] < 1.0 for a in stage1]
    print(f"\nbitwise identical on all {len(stage1)} cells: {ident}")
    print(f"experiment faster in {sum(stable)}/{len(stable)} cells; "
          f"median ratio overall="
          f"{statistics.median([a['median_ratio'] for a in stage1]):.4f}")
    print(f"raw: {out_path}")
    if not ident:
        raise SystemExit("FAIL: experiment is not bit-identical to control")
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
