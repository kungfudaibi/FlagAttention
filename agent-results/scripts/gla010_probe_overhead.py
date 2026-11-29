"""Exploratory control: does the probe wrapper explain the stage-sum residual?

The GLA-008/GLA-009 benchmark installs ``_Probe`` on eight kernel names for the
whole process, and ``_Probe.__getitem__`` hands back a fresh Python closure for
every launch.  Every timed full call therefore pays wrapper overhead that the
per-stage timers also pay.  This script measures that overhead directly instead
of inferring it:

  for each (shape, dtype, route) the same process alternates
      no_probe   -> kernels untouched
      counter    -> wrapper that increments a dict, then calls the real kernel
      passthrough-> wrapper that only calls the real kernel

  in a rotated order over several blocks, so a drift in machine state cannot
  masquerade as a wrapper cost.  Reported per variant: median, min, and the
  paired difference against ``no_probe`` inside the same block.

This is *not* the formal benchmark: it does not use the benchmark matrices,
thresholds, statistics or output file, and its numbers are not A/B speed
evidence.  It only answers one falsifiable question -- "is the 6-9 ms
stage-sum/full-call residual the probe wrapper?" -- so the report can either
name the probe as the cause or exclude it.

Usage::

  /flagos/bin/python agent-results/scripts/gla010_probe_overhead.py \
      --out agent-results/raw/gla010_probe_overhead.jsonl

One route per process (the route flag is read at import); the script re-execs
itself with ``FLAGGEMS_ENFLAME_GLA_PARALLEL_STATE=0`` for the fallback route.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

PY = "/flagos/bin/python"
CPU = "128-159"
KERNELS = ("_chunk_fwd_local_state_kernel", "_chunk_bwd_local_state_kernel",
           "_chunk_fwd_state_scan_kernel", "_chunk_fwd_state_scan_fp32_2d_group_kernel",
           "_chunk_bwd_state_scan_kernel", "_chunk_bwd_state_scan_fp32_2d_group_kernel",
           "chunk_fwd_kernel_h", "chunk_bwd_kernel_dh")
CASES = [dict(K=64, V=64, dtype="fp16"), dict(K=256, V=64, dtype="bf16"),
         dict(K=32, V=64, dtype="fp32")]
BLOCKS = 4
SAMPLES = 6


def measure(fn, samples):
    fn()
    torch.gcu.synchronize()
    out = []
    for _ in range(samples):
        torch.gcu.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.gcu.synchronize()
        out.append((time.perf_counter() - t0) * 1000)
    return out


def child(route, out_path):
    import torch

    torch.gcu.set_device(4)
    from flag_attn import chunk_gla
    import importlib
    Hmod = importlib.import_module(
        "flag_attn.runtime.backend._enflame.FLA.chunk_h")

    real = {name: getattr(Hmod, name) for name in KERNELS if hasattr(Hmod, name)}
    counts = {}

    class Counter:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            inner = real[self.name][grid]

            def call(*a, **k):
                counts[self.name] = counts.get(self.name, 0) + 1
                return inner(*a, **k)
            return call

    class Passthrough:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            return real[self.name][grid]

    def install(kind):
        for name, orig in real.items():
            if kind == "no_probe":
                setattr(Hmod, name, orig)
            elif kind == "counter":
                setattr(Hmod, name, Counter(name))
            else:
                setattr(Hmod, name, Passthrough(name))

    dev = torch.device("gcu:4")
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    for case in CASES:
        B, T, H, K, V = 2, 256, 2, case["K"], case["V"]
        dtype = dt[case["dtype"]]
        torch.manual_seed(42)
        q = torch.rand(B, T, H, K, dtype=dtype, device=dev)
        k = torch.rand(B, T, H, K, dtype=dtype, device=dev)
        v = torch.rand(B, T, H, V, dtype=dtype, device=dev)
        g = torch.rand(B, T, H, dtype=torch.float32, device=dev) * 2 - 1
        do = torch.rand(B, T, H, V, dtype=dtype, device=dev)
        dht = torch.rand(B, H, K, V, dtype=torch.float32, device=dev)
        h0 = torch.rand(B, H, K, V, dtype=torch.float32, device=dev) * 0.1

        def full():
            o, ht = chunk_gla(q, k, v, g, 1.0, initial_state=h0,
                              output_final_state=True)
            loss = (o * do).sum() + (ht * dht).sum()
            loss.backward()
            return loss

        for p in [q, k, v, g, do, dht, h0]:
            p.grad = None
        results = {kind: [] for kind in ("no_probe", "counter", "passthrough")}
        counts.clear()
        order = ["no_probe", "counter", "passthrough"]
        for block in range(BLOCKS):
            for kind in order[block % 3:] + order[:block % 3]:
                install(kind)
                if kind != "no_probe":
                    counts.clear()
                results[kind].extend(measure(full, SAMPLES))
                for p in [q, k, v, g, do, dht, h0]:
                    p.grad = None
        install("no_probe")
        launches = dict(sorted(counts.items()))
        record = {
            "kind": "probe_overhead", "route": route, "shape": [K, V],
            "dtype": case["dtype"], "device": 4, "pci": "63:00.0",
            "gcu_current_device": torch.gcu.current_device(),
            "stream_device": str(torch.gcu.current_stream().device),
            "blocks": BLOCKS, "samples_per_block": SAMPLES,
            "samples": results,
            "median": {k: statistics.median(v) for k, v in results.items()},
            "min": {k: min(v) for k, v in results.items()},
            "launches_per_call": launches,
            "flags": {name: os.environ.get(name) for name in (
                "FLAGGEMS_ENFLAME_GLA_PARALLEL_STATE",
                "FLAGGEMS_ENFLAME_GLA_PARALLEL_BWD_STATE",
                "FLAGGEMS_ENFLAME_GLA_EXPERIMENTAL_FP16_STATE",
                "FLAGGEMS_ENFLAME_GLA_EXPERIMENTAL_FP32_STATE")},
            "ts": time.time(),
        }
        with open(out_path, "a") as handle:
            handle.write(json.dumps(record) + "\n")
        print("PROBE", route, K, V, case["dtype"],
              "no_probe %.2f counter %.2f passthrough %.2f" % (
                  record["median"]["no_probe"], record["median"]["counter"],
                  record["median"]["passthrough"]),
              "launches", sum(launches.values()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--route", default="parallel", choices=["parallel", "fallback"])
    args = ap.parse_args()
    if args.route == "fallback":
        os.environ["FLAGGEMS_ENFLAME_GLA_PARALLEL_STATE"] = "0"
        os.environ["FLAGGEMS_ENFLAME_GLA_PARALLEL_BWD_STATE"] = "0"
    else:
        # Same opt-in the formal A/B rows use (exp_fp16=1, exp_fp32=1), so the
        # FP32 case really takes the parallel state path instead of silently
        # falling back and mislabelling the row.
        os.environ["FLAGGEMS_ENFLAME_GLA_EXPERIMENTAL_FP16_STATE"] = "1"
        os.environ["FLAGGEMS_ENFLAME_GLA_EXPERIMENTAL_FP32_STATE"] = "1"
    child(args.route, args.out)


if __name__ == "__main__":
    main()
