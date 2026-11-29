"""PARALLAX-009: where do the 3000+ seconds of the official suite actually go?

The official target runs the whole original pytest file.  Two facts are already
established from raw evidence:

  * one heavy node takes ~451-482 s cold and 5.6 s warm, so the suite pays a
    cold-compile cost once per (case, dtype) -- there is no warm reuse;
  * the prior 3601 s check died at 13 dots, i.e. inside case 5/6 of 15.

This probe answers the question those two facts leave open: inside a cold node,
how much is Triton compilation, how much is autotune benchmarking, how much is
the FP32 eager reference the test builds first, and how much is the kernel
actually running?  Without that split, "the suite is slow" cannot be attributed
to compute or to compile, and any optimisation is a guess.

It imports the *original, unmodified* test module and reuses its own CASES,
_make_inputs, _clone_for_grad and _reference_parallax, so shapes, seeds,
tolerances and call order are identical to the official target.  The pytest
harness is not involved: this is a supplemental diagnostic, never a substitute
for the formal file run.

Modes
  cold : expects a fresh private TRITON_CACHE_DIR (the caller makes one)
  warm : expects a cache that a previous process already populated

Everything is pinned to GCU 1 (PCI 33:00.0) and CPUs 32-63.
"""
import argparse
import importlib.util
import json
import os
import statistics
import sys
import time

os.sched_setaffinity(0, set(range(32, 64)))

import torch
import torch_gcu  # noqa: F401
import triton

torch.gcu.set_device(1)
assert torch.gcu.current_device() == 1

WS = os.environ["PARALLAX_WS"]
sys.path.insert(0, os.path.join(WS, "src"))
sys.path.insert(0, WS)

# --- load the original test module exactly as pytest would -------------------
spec = importlib.util.spec_from_file_location(
    "p009_official_test", os.path.join(WS, "tests/flag_attn/test_parallax.py"))
T = importlib.util.module_from_spec(spec)
sys.modules["p009_official_test"] = T
spec.loader.exec_module(T)

_orig_run = triton.runtime.jit.JITFunction.run
_orig_bench = triton.runtime.autotuner.Autotuner._bench


class Rec:
    def __init__(self):
        self.reset()

    def reset(self):
        self.bench_depth = 0
        self.bench_calls = 0
        self.bench_s = 0.0
        self.compiles = 0
        self.compile_outside_bench_s = 0.0
        self.run_outside_bench_s = 0.0
        self.launches = {}
        self.cfgs = {}
        self.run_t0 = None

    def as_dict(self):
        return {
            "compiles": self.compiles,
            "compile_outside_bench_s": round(self.compile_outside_bench_s, 3),
            "autotune_bench_calls": self.bench_calls,
            "autotune_bench_s": round(self.bench_s, 3),
            "run_outside_bench_s": round(self.run_outside_bench_s, 3),
            "launches": dict(self.launches),
            "launch_cfgs": {k: [list(c) for c in v] for k, v in self.cfgs.items()},
        }


REC = Rec()


def _post_compile_hook(*args, **kwargs):
    REC.compiles += 1
    # A compile outside an autotune benchmark is charged to the enclosing run.
    if REC.bench_depth == 0 and REC.run_t0 is not None:
        REC.compile_outside_bench_s += time.time() - REC.run_t0


def _bench(self, *args, config=None, **meta):
    REC.bench_depth += 1
    t0 = time.time()
    try:
        return _orig_bench(self, *args, config=config, **meta)
    finally:
        REC.bench_depth -= 1
        REC.bench_calls += 1
        REC.bench_s += time.time() - t0


def _run(self, *args, grid, warmup, **kw):
    name = getattr(self, "__name__", "")
    if warmup:
        return _orig_run(self, *args, grid=grid, warmup=warmup, **kw)
    inside_bench = REC.bench_depth > 0
    if not inside_bench:
        REC.run_t0 = time.time()
    try:
        return _orig_run(self, *args, grid=grid, warmup=warmup, **kw)
    finally:
        if not inside_bench:
            REC.run_outside_bench_s += time.time() - REC.run_t0
            REC.run_t0 = None
        REC.launches[name] = REC.launches.get(name, 0) + 1
        cfg = (kw.get("BS"), kw.get("BT"), kw.get("num_warps"), kw.get("num_stages"))
        REC.cfgs.setdefault(name, [])
        if cfg not in REC.cfgs[name]:
            REC.cfgs[name].append(cfg)


triton.runtime.jit.JITFunction.run = _run
triton.runtime.autotuner.Autotuner._bench = _bench
triton.knobs.runtime.jit_post_compile_hook = _post_compile_hook


def find_case(name):
    for c in T.CASES:
        if c.name == name:
            return c
    raise SystemExit(f"unknown case {name}")


def one(case, dtype):
    """Replay the official test body, timing each of its phases."""
    torch.manual_seed(42)
    os.environ["TRITON_F32_DEFAULT"] = "ieee"
    tol = T.TOLERANCE[dtype]

    t0 = time.time()
    base_inputs = T._make_inputs(case, dtype)
    reference_inputs = T._clone_for_grad(base_inputs)
    actual_inputs = T._clone_for_grad(base_inputs)
    del base_inputs
    grad_output = torch.randn((case.B, case.T, case.HQ, case.D),
                              dtype=dtype, device=T.test_backend.device)
    input_build_s = time.time() - t0

    # ---- phase 1: the FP32 eager reference the test computes first ----------
    t0 = time.time()
    expected = T._run_reference(case, reference_inputs)
    expected_output = expected.detach()
    expected_grads = tuple(g.detach() for g in torch.autograd.grad(
        expected, reference_inputs, grad_outputs=grad_output))
    del expected, reference_inputs
    torch.gcu.synchronize()
    reference_s = time.time() - t0

    # ---- phase 2: the operator under test (cold: compiles + autotunes) ------
    REC.reset()
    t0 = time.time()
    actual = T.parallel_parallax(
        *actual_inputs, scale=case.scale, window_size=case.window_size,
        cu_seqlens=T._make_cu_seqlens(case))
    actual_grads = tuple(g.detach() for g in torch.autograd.grad(
        actual, actual_inputs, grad_outputs=grad_output))
    torch.gcu.synchronize()
    kernel_s = time.time() - t0

    # ---- numeric gate, identical to the official assertion -----------------
    ratios = {}
    ratios["o"] = T._error_ratio(expected_output, actual.detach())
    for nm, e, a in zip(("dq", "dr", "dk", "dv"), expected_grads, actual_grads):
        ratios[nm] = T._error_ratio(e, a)
    passed = all(r < tol for r in ratios.values())

    # ---- phase 3: same call again, warm ------------------------------------
    t0 = time.time()
    actual2 = T.parallel_parallax(
        *actual_inputs, scale=case.scale, window_size=case.window_size,
        cu_seqlens=T._make_cu_seqlens(case))
    g2 = tuple(g.detach() for g in torch.autograd.grad(
        actual2, actual_inputs, grad_outputs=grad_output))
    torch.gcu.synchronize()
    warm_s = time.time() - t0

    # ---- phase 4: steady call time, no autotune left -----------------------
    for _ in range(3):
        a3 = T.parallel_parallax(
            *actual_inputs, scale=case.scale, window_size=case.window_size,
            cu_seqlens=T._make_cu_seqlens(case))
        torch.autograd.grad(a3, actual_inputs, grad_outputs=grad_output)
    torch.gcu.synchronize()
    samples = []
    for _ in range(5):
        torch.gcu.synchronize()
        t0 = time.time()
        a4 = T.parallel_parallax(
            *actual_inputs, scale=case.scale, window_size=case.window_size,
            cu_seqlens=T._make_cu_seqlens(case))
        gg = torch.autograd.grad(a4, actual_inputs, grad_outputs=grad_output)
        torch.gcu.synchronize()
        samples.append((time.time() - t0) * 1e3)

    # device time of the steady call, forward+backward, via events
    e0 = torch.gcu.Event(enable_timing=True)
    e1 = torch.gcu.Event(enable_timing=True)
    e0.record()
    a5 = T.parallel_parallax(
        *actual_inputs, scale=case.scale, window_size=case.window_size,
        cu_seqlens=T._make_cu_seqlens(case))
    torch.autograd.grad(a5, actual_inputs, grad_outputs=grad_output)
    e1.record()
    torch.gcu.synchronize()
    device_ms = e0.elapsed_time(e1)

    return {
        "case": case.name,
        "dtype": str(dtype).removeprefix("torch."),
        "B": case.B, "T": case.T, "H": case.H, "HQ": case.HQ, "D": case.D,
        "window": case.window_size, "seq_lens": list(case.seq_lens or []),
        "input_build_s": round(input_build_s, 3),
        "fp32_reference_s": round(reference_s, 3),
        "operator_first_call_s": round(kernel_s, 3),
        "operator_second_call_s": round(warm_s, 3),
        "steady_wall_ms_median": round(statistics.median(samples), 3),
        "steady_wall_ms_all": [round(x, 3) for x in samples],
        "steady_device_ms": round(device_ms, 3),
        "error_ratios": {k: round(v, 6) for k, v in ratios.items()},
        "tolerance": tol,
        "numeric_pass": passed,
        **REC.as_dict(),
    }


ap = argparse.ArgumentParser()
ap.add_argument("--case", required=True)
ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
ap.add_argument("--mode", default="cold", choices=["cold", "warm"])
a = ap.parse_args()

row = one(find_case(a.case), getattr(torch, a.dtype))
row["mode"] = a.mode
row["triton_cache_dir"] = os.environ.get("TRITON_CACHE_DIR", "(shared default)")
print(json.dumps(row), flush=True)
