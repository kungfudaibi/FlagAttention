#!/usr/bin/env python3
"""Recompute PROFILEGLA-0002's headline numbers straight from the raw files.

Every figure quoted in the report can be regenerated here, so a reviewer does
not have to trust the prose.  Prints a compact table and exits non-zero if any
raw file is missing.

    /flagos/bin/python agent-results/profilegla-0002_summarize.py
"""
import json
import statistics as st
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parent / "raw"
FAIL = []


def load(name):
    p = RAW / name
    if not p.exists():
        FAIL.append(name)
        return None
    return p


def _strip(line):
    """Drop a leading ``TOKEN `` tag (MECH / BW / GAP / PASSES ...) or a
    ``GEOM {`` style prefix that the probes write ahead of the JSON body."""
    line = line.strip()
    if line.startswith("{"):
        return line
    i = line.find("{")
    return line[i:] if i >= 0 else line


def jsonl(name):
    p = load(name)
    if p is None:
        return []
    return [json.loads(_strip(l)) for l in p.read_text().splitlines() if l.strip()]


def jfile(name):
    """Return the last line of ``name`` that parses as a JSON object.

    Probe outputs interleave human-readable progress lines (``eager {...}``,
    a Python repr, not JSON) with the tagged payload, so only lines that
    actually decode are considered.
    """
    p = load(name)
    if p is None:
        return None
    for line in reversed(p.read_text().splitlines()):
        if not line.strip():
            continue
        try:
            obj = json.loads(_strip(line))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    FAIL.append(name + " (no JSON line)")
    return None


def head(title):
    print("\n== %s ==" % title)


# --- state stage: four independent sessions -------------------------------
head("state stage (production two-kernel vs fused), median ms / ratio")
mech = [r for r in jsonl("profilegla-0002-mechanism.jsonl") if "control" in r and "fused" in r]
for r in mech:
    print("  mechanism      control=%7.3f fused=%7.3f ratio=%.4f  alloc=%s -> %s"
          % (r["control"]["median"], r["fused"]["median"],
             r["fused"]["median"] / r["control"]["median"],
             r["control"]["stage_alloc_bytes"], r["fused"]["stage_alloc_bytes"]))
ab = jfile("profilegla-0002-fused-scan-ab.json")
if ab:
    print("  cross-process  control=%7.3f fused=%7.3f ratio=%.4f"
          % (ab["control"]["state_med"], ab["fused"]["state_med"],
             ab["fused"]["state_med"] / ab["control"]["state_med"]))
    print("  bitwise (7 tensors):", all(v["bitwise"] for v in ab["compare"].values()))
pp = jfile("profilegla-0002-per-sample-paired.json")
if pp:
    s = pp["state"]
    print("  paired 15      control=%7.3f fused=%7.3f ratio=%.4f faster=%d/%d"
          % (s["control_median"], s["fused_median"], s["median_ratio"],
             s["n_fused_faster"], s["n_pairs"]))
gate = jsonl("profilegla-0002-paired-gate.jsonl")
ga = [r for r in gate if r.get("kind") == "stageA"]
gate2 = [r for r in jsonl("profilegla-0002-benchmark-gate.jsonl") if r.get("kind") == "stageA"]
for tag, gg in (("run1", ga), ("run2", gate2)):
    if gg:
        a = gg[0]
        print("  gate %s   control=%7.3f fused=%7.3f ratio=%.4f rounds=%s"
              % (tag, a["control_state_median"], a["fused_state_median"],
                 a["state_ratio"], [round(x, 4) for x in a["per_round_state_ratio"]]))

# --- mechanism closure ----------------------------------------------------
head("mechanism: removed bytes vs measured saving")
bw = [r for r in jsonl("profilegla-0002-mechanism.jsonl") if "median_GBps" in r]
if mech and bw:
    saved = mech[0]["control"]["median"] - mech[0]["fused"]["median"]
    gbps = bw[0]["median_GBps"]
    expect = 2 * 1024 ** 3 / (gbps * 1e9) * 1e3
    print("  copy bandwidth  %.1f GB/s" % gbps)
    print("  2 GiB / bw     %.3f ms expected vs %.3f ms measured (delta %.1f%%)"
          % (expect, saved, (saved - expect) / expect * 100))

# --- whole step -----------------------------------------------------------
head("whole step (honest negative)")
for tag, gg in (("run1", ga), ("run2", gate2)):
    if gg:
        a = gg[0]
        print("  gate %s   control=%7.3f fused=%7.3f ratio=%.4f rounds=%s"
              % (tag, a["control_full_median"], a["fused_full_median"],
                 a["full_ratio"], [round(x, 4) for x in a["per_round_full_ratio"]]))
if pp:
    f = pp["full"]
    print("  paired 15     control=%7.3f fused=%7.3f ratio=%.4f faster=%d/%d"
          % (f["control_median"], f["fused_median"], f["median_ratio"],
             f["n_fused_faster"], f["n_pairs"]))
    print("  delta quartiles", [round(x, 3) for x in f["delta_quartiles"]])
if ab:
    print("  cross-process control=%7.3f fused=%7.3f ratio=%.4f  (fixed order, biased)"
          % (ab["control"]["full_med"], ab["fused"]["full_med"],
             ab["fused"]["full_med"] / ab["control"]["full_med"]))

# --- placebo / KEEP null --------------------------------------------------
head("KEEP_G_CUMSUM placebo null vs real switch")
for mode in ("null", "real"):
    d = jfile("profilegla-0002-keep-%s.json" % mode)
    if not d:
        continue
    rows = d["rows"]
    fp32 = [r["pooled_ratio"] for r in rows if r["dtype"] == "fp32"]
    print("  %-4s median pooled=%.4f  same-direction=%d/%d  fp32=%s  max_rel_diff=%.1f"
          % (mode, st.median([r["pooled_ratio"] for r in rows]),
             sum(r["rounds_same_direction"] == d["rounds"] for r in rows),
             len(rows), [round(x, 4) for x in fp32],
             max(r["max_rel_diff"] for r in rows)))

# --- scope matrix ---------------------------------------------------------
head("scope: 12-cell state ratio (moves only where the fused path exists)")
c1 = [r for r in gate if r.get("kind") == "stageB"]
c2 = [r for r in jsonl("profilegla-0002-benchmark-gate.jsonl") if r.get("kind") == "stageB"]
by2 = {(tuple(r["shape"]), r["dtype"]): r for r in c2}
for r in c1:
    k = (tuple(r["shape"]), r["dtype"])
    o = by2.get(k)
    print("  %-9s %-4s state=%.4f / %.4f  bitwise=%s/%s"
          % ("%dx%d" % k[0], k[1], r["state_ratio"],
             o["state_ratio"] if o else float("nan"),
             r["bitwise_all"], o["bitwise_all"] if o else "?"))

# --- attribution ----------------------------------------------------------
head("where the step actually goes")
gap = [r for r in jsonl("profilegla-0002-gap-probe.jsonl") if "epilogue_host_ms" in r]
if gap:
    g = gap[0]
    print("  epilogue host ms      ", [round(x, 1) for x in g["epilogue_host_ms"]])
    print("  sync right after      ", [round(x, 3) for x in g["post_epilogue_sync_ms"]],
          "-> device already idle => CPU-bound")
    print("  backward host ms      ", [round(x, 1) for x in g["bwd_host_ms"]])
    print("  backward launch host  ", g["bwd_launch_host_total_ms"], "ms for",
          g["n_launches_in_bwd"], "launches")
loss = [r for r in jsonl("profilegla-0002-loss-epilogue.jsonl") if "mul_then_sum" in r]
if loss:
    for k, v in loss[0].items():
        print("  %-14s median %7.3f" % (k, st.median(v)))

# --- official 216-row block ----------------------------------------------
head("official 216-row A/B (our rows only)")
rows = [r for r in jsonl("profilegla-0002-original-full-call.jsonl") if r.get("phase") == "steady"]
if rows:
    import collections
    c = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        c[(tuple(r["shape"]), r["dtype"], r["gln"])][r["side"]].extend(
            r["timing"]["full_fwd_bwd"]["ms"])
    rat = {k: st.median(v["parallel"]) / st.median(v["fallback"]) for k, v in c.items()}
    print("  rows=%d cells=%d  parallel faster %d/%d  median ratio %.4f"
          % (len(rows), len(c), sum(x < 1 for x in rat.values()), len(rat),
             st.median(rat.values())))
    bad = [r for r in rows if r.get("all_grads_finite") is False]
    print("  non-finite grad rows=%d in %d cells (pre-existing shared NaN)"
          % (len(bad), len({(tuple(r["shape"]), r["dtype"], r["gln"]) for r in bad})))

# --- epilogue: bandwidth band, dtype dependence, prototype ---------------
head("epilogue: why the step is dominated by it")
band = jfile("profilegla-0002-epilogue-bandwidth.jsonl")
if band:
    c = band["cases"]
    print("  copy  %.3f ms (%.0f GB/s)   mul %.3f ms (%.1f GB/s)   ratio %.0fx"
          % (c["copy_bf16_rw"]["median_ms"], c["copy_bf16_rw"]["GBps"],
             c["mul_bf16_rw"]["median_ms"], c["mul_bf16_rw"]["GBps"],
             c["mul_bf16_rw"]["median_ms"] / c["copy_bf16_rw"]["median_ms"]))
watch = jfile("profilegla-0002-pointwise-dtype.jsonl")
if watch:
    for dt in ("fp32", "fp16", "bf16"):
        e = watch["dtype_pointwise"][dt]
        tr = watch["triton"][dt]
        print("  %-4s eager mul %8.3f ms (%5.2f GB/s) -> triton %6.3f ms (%6.2f GB/s) = %.0fx"
              % (dt, e["mul_ms"], e["mul_GBps"], tr["mul_ms"], tr["mul_GBps"],
                 e["mul_ms"] / tr["mul_ms"]))
prot = jfile("profilegla-0002-epilogue-prototype.jsonl")
if prot:
    w = prot["whole_step"]
    print("  bitwise eager vs triton:", prot["bitwise"])
    print("  whole step eager=%7.2f triton=%7.2f delta=%+.2f ms ratio=%.4f"
          % (w["eager"]["median"], w["triton"]["median"],
             w["triton"]["median"] - w["eager"]["median"], w["ratio"]))

if FAIL:
    print("\nMISSING RAW FILES: %s" % ", ".join(FAIL))
    sys.exit(1)
print("\nSUMMARIZE_OK")
