"""GLA-010 evidence audit: re-derive every number in the report from raw rows.

Device-free, read-only.  Input is a ``gla008_ab_full.jsonl``-shaped file (plain
or gzip).  Two modes, chosen by content, never by flag:

  * ``recorded``  -- the bytes are the 304-row block that the GLA-009 formal
                     benchmark appended to the official worktree file (sha256
                     2cdb9824…).  The script then also checks the 608-row
                     chain: block 1 == the blob committed at fa47bb0, block 2 ==
                     the committed gzip, and (with --stdout) every steady row
                     matches one line of the original run's stdout.
  * ``new-run``   -- any other block, e.g. this revision's scheduler
                     ``full_call_ab`` output.  Provenance is reported as
                     UNVERIFIED and the same structural rules are applied
                     (304 rows, 216 steady, route purity, device, samples,
                     NaN confirmations).

Derived from rows only:

  * per-cell fallback/parallel full-call ratios under two estimators (median of
    the 15 pooled samples per side vs ratio of the 15 per-round medians), plus
    per-round ratios, so an estimator choice can never masquerade as a finding;
  * the shared-NaN audit (cells, tensors, baseline confirmation, per-tensor
    failure counts);
  * a falsifiable check of "full-call saving = sum of stage savings", with the
    timer quantization and the fast/slow full-call modes that limit what these
    rows can resolve;
  * host load, cold-start medians, peak-memory pairing for the same block.

Usage::

  # the committed evidence block: provenance checks only apply when --raw is given
  python3 agent-results/scripts/gla010_evidence_audit.py \
      --out agent-results/raw/gla010_audit_summary.json

  # full provenance chain against the read-only official files
  python3 agent-results/scripts/gla010_evidence_audit.py \
      --raw /workspace/agent-workspaces/gla-dtype-finalize-4/agent-results/raw/gla008_ab_full.jsonl \
      --meta /workspace/agent-workspaces/gla-dtype-finalize-4/agent-results/raw/gla008_ab_full.jsonl.meta.jsonl \
      --stdout .git/prior-run-evidence/20261126T084902Z-99354043-stdout.log

  # a later scheduler run, no provenance claim
  python3 agent-results/scripts/gla010_evidence_audit.py \
      --formal .git/prior-run-evidence/current-full-call.jsonl
"""
import argparse
import gzip
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FORMAL = ROOT / "agent-results/raw/gla010_formal_block.jsonl.gz"

# Measured when the evidence was copied out of the read-only official worktree.
EXPECT = {
    "raw_sha256": "613fb8deb3ac7af9117ddaa19dd8c6ebce9a1ebeadd02a9325730d603631ff20",
    "raw_lines": 608,
    "block1_sha256": "ca695c2669d3dd3ec43a82de94247f10726bf1fb88467e90a7fb62e1e1896b67",
    "block1_lines": 304,
    "block2_sha256": "2cdb9824f803b0be7bdf1f4731bdedb545a0a6ebb0151869a81bee6f37ff567d",
    "block2_lines": 304,
    "meta_sha256": "6c8bc802562377248d38852a44167c746b31a8af5f2ad7507a7778c0fd4a06cd",
    "block1_tree": "gla-dtype-dispatch-policy-4",
    "block2_tree": "gla-dtype-finalize-4",
}
SIDES = ("fallback", "parallel")
SIDE_STAGES = ("fwd_h", "bwd_dh_fp32", "whole_fwd")
FAST_MS = 9.0  # split of the two observed full-call clusters, not a physical bound


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read_rows(path):
    blob = Path(path).read_bytes()
    gz = blob[:2] == b"\x1f\x8b"
    data = gzip.decompress(blob) if gz else blob
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    return data, rows, gz


def tree_key(row):
    tree = row.get("tree") or ""
    return tree.rstrip("/").rsplit("/", 1)[-1] if tree else None


def split_recorded(rows):
    """Split the 608-row file at the first row of the newer tree.

    ``ab_preexisting_nan_check`` rows carry no ``tree`` field; they belong to
    whichever block they sit in, so the split is positional/contiguous.
    """
    boundary = next((i for i, row in enumerate(rows)
                     if tree_key(row) == EXPECT["block2_tree"]), 0)
    return rows[:boundary], rows[boundary:]


def cell_key(row):
    return (tuple(row.get("shape") or ()), row.get("dtype"), row.get("gln"))


def medians(rows, stage):
    return [r["timing"][stage]["median"] for r in rows
            if (r.get("timing") or {}).get(stage, {}).get("median") is not None]


def samples(rows, stage):
    out = []
    for row in rows:
        out.extend(((row.get("timing") or {}).get(stage, {}) or {}).get("ms") or [])
    return out


def cells(block):
    steady = [r for r in block if r.get("phase") == "steady"]
    grouped = defaultdict(lambda: defaultdict(list))
    for row in steady:
        grouped[cell_key(row)][row.get("side")].append(row)
    return steady, grouped


def ratio_r15(fb, pa):
    return statistics.median(medians(pa, "full_fwd_bwd")) / statistics.median(
        medians(fb, "full_fwd_bwd"))


def ratio_pooled(fb, pa):
    return statistics.median(samples(pa, "full_fwd_bwd")) / statistics.median(
        samples(fb, "full_fwd_bwd"))


def structural_audit(block):
    """Fail-closed completeness/route/device checks, run on any block."""
    problems = []
    steady = [r for r in block if r.get("phase") == "steady"]
    cold = [r for r in block if r.get("phase") == "cold"]
    checks = [r for r in block if r.get("kind") == "ab_preexisting_nan_check"]
    if len(block) != 304:
        problems.append(f"rows={len(block)} want 304")
    phase_side = Counter((r.get("phase"), r.get("side")) for r in steady + cold)
    want = {("steady", "fallback"): 108, ("steady", "parallel"): 108,
            ("cold", "fallback"): 36, ("cold", "parallel"): 36,
            ("cold", "old_commit_check"): 8}
    for key, count in want.items():
        if phase_side.get(key) != count:
            problems.append(f"{key[0]}/{key[1]}={phase_side.get(key)} want {count}")
    if len(checks) != 8 or not all(c.get("confirmed") for c in checks):
        problems.append(f"preexisting_nan_check rows={len(checks)} "
                        f"confirmed={sum(1 for c in checks if c.get('confirmed'))}")
    trees = {tree_key(r) for r in block} - {None, ".baseline-2ed"}
    if len(trees) != 1:
        problems.append(f"tree values not unique: {sorted(map(str, trees))}")
    if len({r.get("base_sha256") for r in steady}) != 12:
        problems.append("base_sha256 groups != 12")
    parallel = [r for r in steady if r.get("side") == "parallel"]
    fallback = [r for r in steady if r.get("side") == "fallback"]
    for row in steady:
        fwd = (row.get("path_fwd_h") or {}).get("done", {})
        bwd = (row.get("path_bwd_dh") or {}).get("done", {})
        if row.get("rc") != 0 or row.get("exit") != 0:
            problems.append(f"rc/exit {row.get('tag')}")
        if (not row.get("device_ok") or row.get("gcu_current_device") != 4
                or row.get("stream_device") != "gcu:4"):
            problems.append(f"device {row.get('tag')}")
        ms = (row.get("timing") or {}).get("full_fwd_bwd", {}).get("ms") or []
        if len(ms) != 5 or not all(isinstance(x, (int, float)) and x > 0 for x in ms):
            problems.append(f"samples {row.get('tag')}")
        want_par = row.get("side") == "parallel"
        got_par = bool(fwd.get("_chunk_fwd_local_state_kernel")) and bool(
            bwd.get("_chunk_bwd_local_state_kernel"))
        if got_par != want_par:
            problems.append(f"route {row.get('tag')}")
        if want_par and (fwd.get("chunk_fwd_kernel_h") or bwd.get("chunk_bwd_kernel_dh")):
            problems.append(f"parallel row used fallback kernel {row.get('tag')}")
        if not want_par and (fwd.get("_chunk_fwd_local_state_kernel")
                             or bwd.get("_chunk_bwd_local_state_kernel")):
            problems.append(f"fallback row used parallel kernel {row.get('tag')}")
        if want_par:
            if row.get("grade") not in ("pass", "shared_nan"):
                problems.append(f"grade {row.get('tag')}={row.get('grade')}")
            if row.get("nan_mismatch_names"):
                problems.append(f"nan mask {row.get('tag')}")
            if row.get("grade") == "shared_nan" and not row.get(
                    "preexisting_nan_confirmed"):
                problems.append(f"unconfirmed NaN {row.get('tag')}")
    dtype_set = {x["dtype"] for r in parallel for x in (r.get("local_state_autograd") or [])}
    if dtype_set != {"torch.float32"}:
        problems.append(f"local_state dtypes {sorted(dtype_set)}")
    if len({tuple(sorted(((r.get("path_full_autograd") or {}).get("done") or {}).items()))
            for r in parallel}) != 1:
        problems.append("parallel full-autograd route not unique")
    if len({tuple(sorted(((r.get("path_full_autograd") or {}).get("done") or {}).items()))
            for r in fallback}) != 1:
        problems.append("fallback full-autograd route not unique")
    return problems, {"rows": len(block), "steady": len(steady), "cold": len(cold),
                      "preexisting_checks": len(checks),
                      "trees": sorted(map(str, trees))}


def paired_peak(steady):
    fb = {(cell_key(r), r.get("round")): r for r in steady if r.get("side") == "fallback"}
    pa = {(cell_key(r), r.get("round")): r for r in steady if r.get("side") == "parallel"}
    eq = 0
    for key, row in pa.items():
        other = fb.get(key)
        if other is None:
            continue
        if ((row.get("full_call_memory") or {}).get("peak_delta")
                == (other.get("full_call_memory") or {}).get("peak_delta")):
            eq += 1
    return eq, len(pa)


def audit_numeric(block, steady):
    parallel = [r for r in steady if r.get("side") == "parallel"]
    fallback = [r for r in steady if r.get("side") == "fallback"]
    compare = [c for r in parallel for c in (r.get("compare") or [])]
    failed = [c for c in compare if not c.get("ok")]
    nan_rows = [r for r in parallel if r.get("grade") == "shared_nan"]
    pass_rows = [r for r in parallel if r.get("grade") == "pass"]
    nan_cells = sorted({cell_key(r) for r in nan_rows})
    detail = {}
    for cell in nan_cells:
        sel = [r for r in nan_rows if cell_key(r) == cell]
        detail[str(cell)] = {
            "rows": len(sel),
            "nan_names": sorted({n for r in sel for n in (r.get("nan_shared_names") or [])}),
            "failed_compare_names": dict(sorted(Counter(
                c["name"] for r in sel for c in r["compare"] if not c["ok"]).items())),
            "confirmed": sorted({r.get("preexisting_nan_confirmed") for r in sel}, key=str),
            "nan_counts": sorted({c["nan_count_cur"] for r in sel for c in r["compare"]
                                  if not c["ok"]}),
        }
    checks = [r for r in block if r.get("kind") == "ab_preexisting_nan_check"]
    # Strongest available control for "is the NaN dispatch-caused?": the same
    # run's fallback side, same shape/dtype/gate, same commit, same inputs.
    # The .baseline-2ed trees are an older commit that already routes bf16
    # through the parallel path, so they cannot separate the two routes.
    in_run = {}
    for cell in nan_cells:
        per_side = {}
        for side in SIDES:
            sel = [r for r in steady if cell_key(r) == cell and r.get("side") == side]
            bad = sorted({n for r in sel for n, ok in (r.get("grad_finite") or {}).items()
                          if not ok})
            per_side[side] = bad
        in_run[str(cell)] = {
            "fallback_nan": per_side["fallback"],
            "parallel_nan": per_side["parallel"],
            "same_set": per_side["fallback"] == per_side["parallel"],
        }
    return {
        "parallel_rows": len(parallel),
        "fallback_rows": len(fallback),
        "grades": dict(Counter(r.get("grade") for r in parallel)),
        "fallback_has_grade": sum("grade" in r for r in fallback),
        "compare": {"total": len(compare),
                    "ok": sum(1 for c in compare if c.get("ok")),
                    "failed": len(failed),
                    "failed_names": dict(sorted(Counter(c["name"] for c in failed).items()))},
        "pass_rows_compare_ok": sum(1 for r in pass_rows for c in r["compare"] if c["ok"]),
        "pass_rows_compare_total": sum(len(r["compare"]) for r in pass_rows),
        "nan_rows_compare_ok": sum(1 for r in nan_rows for c in r["compare"] if c["ok"]),
        "nan_rows_compare_total": sum(len(r["compare"]) for r in nan_rows),
        "shared_nan_rows": len(nan_rows),
        "shared_nan_cells": len(nan_cells),
        "shared_nan_detail": detail,
        "preexisting_checks": len(checks),
        "preexisting_confirmed": sum(1 for r in checks if r.get("confirmed")),
        "preexisting_tags": sorted(r.get("tag") for r in checks),
        "in_run_fallback_control": in_run,
        "in_run_control_all_same": all(v["same_set"] for v in in_run.values()),
        "nan_mismatch_rows": sum(1 for r in parallel if r.get("nan_mismatch_names")),
        "max_path_rel_usage": max((c["rel_rms"] / r["thresholds"]["path_rel"]
                                   for r in parallel for c in r["compare"]), default=0.0),
        "max_path_rel_usage_by_dtype": {
            dtype: max((c["rel_rms"] / r["thresholds"]["path_rel"]
                        for r in parallel if r["dtype"] == dtype
                        for c in r["compare"]), default=0.0)
            for dtype in ("fp16", "bf16", "fp32")},
        "max_abs_usage": max((c["max_abs"] / c["abs_cap"] for r in parallel
                              for c in r["compare"] if c.get("abs_cap")), default=0.0),
        "peak_delta_equal_pairs": paired_peak(steady)[0],
        "peak_delta_pairs": paired_peak(steady)[1],
        "local_state_dtypes": sorted({x["dtype"] for r in parallel
                                      for x in (r.get("local_state_autograd") or [])}),
    }


def cell_table(block, label):
    steady, grouped = cells(block)
    table = {}
    for cell, sides in sorted(grouped.items()):
        fb, pa = sides.get("fallback", []), sides.get("parallel", [])
        if not fb or not pa:
            continue
        fb_med = [r["timing"]["full_fwd_bwd"]["median"] for r in fb]
        pa_med = [r["timing"]["full_fwd_bwd"]["median"] for r in pa]
        table[cell] = {
            "label": label,
            "fb_median15": statistics.median(fb_med),
            "pa_median15": statistics.median(pa_med),
            "r15": ratio_r15(fb, pa),
            "pooled": ratio_pooled(fb, pa),
            "per_round": [p / f for f, p in zip(fb_med, pa_med)],
        }
    return steady, table


def direction_flips(hist, formal):
    out = []
    for cell in formal:
        if cell not in hist:
            continue
        f, h = formal[cell], hist[cell]
        if (f["r15"] < 1) != (h["r15"] < 1) or (f["pooled"] < 1) != (h["pooled"] < 1):
            out.append({"cell": str(cell), "hist_r15": h["r15"], "formal_r15": f["r15"],
                        "hist_pooled": h["pooled"], "formal_pooled": f["pooled"]})
    return out


def estimator_spread(table):
    """Cells where the two estimators disagree about direction, same rows."""
    out = []
    for cell, v in table.items():
        if (v["r15"] < 1) != (v["pooled"] < 1):
            out.append({"cell": str(cell), "r15": v["r15"], "pooled": v["pooled"]})
    return out


def stage_model(block):
    steady, grouped = cells(block)
    rows = []
    for cell, sides in sorted(grouped.items()):
        fb, pa = sides.get("fallback", []), sides.get("parallel", [])
        if not fb or not pa:
            continue
        sum_fb = sum(statistics.median(medians(fb, s)) for s in SIDE_STAGES)
        sum_pa = sum(statistics.median(medians(pa, s)) for s in SIDE_STAGES)
        full_fb = statistics.median(medians(fb, "full_fwd_bwd"))
        full_pa = statistics.median(medians(pa, "full_fwd_bwd"))
        rows.append({"cell": str(cell), "dtype": cell[1],
                     "stage_sum_fb": sum_fb, "stage_sum_pa": sum_pa,
                     "full_fb": full_fb, "full_pa": full_pa,
                     "stage_delta": sum_fb - sum_pa, "full_delta": full_fb - full_pa,
                     "resid_fb": full_fb - sum_fb, "resid_pa": full_pa - sum_pa})
    xs = [r["stage_delta"] for r in rows]
    ys = [r["full_delta"] for r in rows]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom else 0.0
    intercept = my - slope * mx
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    resid = [y - x for x, y in zip(xs, ys)]
    return {
        "cells": rows,
        "fit": {"slope": slope, "intercept": intercept,
                "r2": 1 - ss_res / ss_tot if ss_tot else 0.0},
        "full_minus_stage_delta": {
            "mean": statistics.mean(resid), "mean_abs": statistics.mean(abs(x) for x in resid),
            "min": min(resid), "max": max(resid)},
        "resid_fb_mean": statistics.mean(r["resid_fb"] for r in rows),
        "resid_pa_mean": statistics.mean(r["resid_pa"] for r in rows),
    }


def modes(steady):
    """Fast/slow full-call clusters and the stage-sum residual inside each."""
    out = {}
    for side in SIDES:
        rows = [r for r in steady if r.get("side") == side]
        per_sample = []
        for row in rows:
            stage = [row["timing"][s]["ms"] for s in SIDE_STAGES]
            full = row["timing"]["full_fwd_bwd"]["ms"]
            for i, value in enumerate(full):
                per_sample.append((value, sum(x[i] for x in stage)))
        fast = [f for f, _ in per_sample if f <= FAST_MS]
        slow = [f for f, _ in per_sample if f > FAST_MS]
        out[side] = {
            "samples": len(per_sample),
            "fast_n": len(fast), "fast_median": statistics.median(fast) if fast else None,
            "slow_n": len(slow), "slow_median": statistics.median(slow) if slow else None,
            "resid_fast": statistics.median([f - s for f, s in per_sample if f <= FAST_MS])
            if fast else None,
            "resid_slow": statistics.median([f - s for f, s in per_sample if f > FAST_MS])
            if slow else None,
            "mixed_rows": sum(1 for r in rows
                              if 0 < sum(1 for x in r["timing"]["full_fwd_bwd"]["ms"]
                                         if x > FAST_MS)
                              < len(r["timing"]["full_fwd_bwd"]["ms"])),
            "rows": len(rows),
        }
    return out


def probe_falsification(block):
    """Rows-only test of "the probe wrapper inflates the timers".

    ``_Probe`` wraps eight kernel names for the whole process, so both the full
    call and the stage timers pay it, and it largely cancels in
    ``full - stage_sum``.  What would *not* cancel is a per-launch cost: the
    parallel full call launches 6 traced kernels, the fallback 3.  If wrapper
    cost drove the residual, the parallel residual would be the larger one.

    The residual is also compared against the launch count and against the
    fast/slow mode, because the slow mode's extra ~7 ms is the part no stage
    timer sees.
    """
    steady, grouped = cells(block)
    launches = {}
    for side in SIDES:
        counts = Counter()
        for row in steady:
            if row.get("side") != side:
                continue
            for name, value in ((row.get("path_full_autograd") or {}).get("done") or {}).items():
                counts[name] = max(counts[name], value)
        launches[side] = {"per_call": sum(counts.values()), "kernels": dict(sorted(counts.items()))}
    residuals = {}
    for side in SIDES:
        vals = []
        for cell, sides in grouped.items():
            rows = sides.get(side, [])
            if not rows:
                continue
            stage = sum(statistics.median(medians(rows, s)) for s in SIDE_STAGES)
            vals.append(statistics.median(medians(rows, "full_fwd_bwd")) - stage)
        residuals[side] = {"mean": statistics.mean(vals), "min": min(vals),
                           "max": max(vals), "cells": len(vals)}
    # Same rows, split by mode: the extra time of the slow mode has to sit
    # somewhere, and it is not in the three stage medians.
    by_mode = {}
    for side in SIDES:
        rows = [r for r in steady if r.get("side") == side]
        fast = [r for r in rows if max(r["timing"]["full_fwd_bwd"]["ms"]) <= FAST_MS]
        slow = [r for r in rows if min(r["timing"]["full_fwd_bwd"]["ms"]) > FAST_MS]
        entry = {"fast_rows": len(fast), "slow_rows": len(slow)}
        for label, sel in (("fast", fast), ("slow", slow)):
            if not sel:
                continue
            entry[f"{label}_full_ms"] = statistics.median(medians(sel, "full_fwd_bwd"))
            entry[f"{label}_stage_ms"] = sum(
                statistics.median(medians(sel, s)) for s in SIDE_STAGES)
            entry[f"{label}_resid_ms"] = (entry[f"{label}_full_ms"]
                                          - entry[f"{label}_stage_ms"])
        if fast and slow:
            entry["slow_minus_fast_full_ms"] = (entry["slow_full_ms"]
                                                - entry["fast_full_ms"])
            entry["slow_minus_fast_stage_ms"] = (entry["slow_stage_ms"]
                                                 - entry["fast_stage_ms"])
        by_mode[side] = entry
    pred = launches["parallel"]["per_call"] - launches["fallback"]["per_call"]
    observed = residuals["parallel"]["mean"] - residuals["fallback"]["mean"]
    return {"launches": launches, "residual": residuals,
            "predicted_pa_minus_fb_if_per_launch": pred,
            "observed_pa_minus_fb": observed,
            "falsified": observed <= 0,
            "by_mode": by_mode}


def estimator_unanimity(block):
    """Three independent estimators, same rows: pooled median, r15, best-case.

    A cell is only called directional when all three agree; the rest are
    reported as ambiguous instead of being assigned a sign.
    """
    _, grouped = cells(block)
    unanimous, ambiguous = [], []
    for cell, sides in sorted(grouped.items()):
        fb, pa = sides.get("fallback", []), sides.get("parallel", [])
        if not fb or not pa:
            continue
        fb_ms = samples(fb, "full_fwd_bwd")
        pa_ms = samples(pa, "full_fwd_bwd")
        pooled = statistics.median(pa_ms) / statistics.median(fb_ms)
        r15 = ratio_r15(fb, pa)
        best = min(pa_ms) / min(fb_ms)
        flags = [pooled < 1, r15 < 1, best < 1]
        item = {"cell": str(cell), "dtype": cell[1], "pooled": pooled,
                "r15": r15, "best_case": best}
        (unanimous if len(set(flags)) == 1 else ambiguous).append(item)
    return {"unanimous": unanimous, "ambiguous": ambiguous}


def drift(steady, bins=6):
    """Slow-share by position in the run, per side, plus fallback/parallel coupling.

    ``pearson`` correlates the paired fallback and parallel medians inside the
    same (cell, round): a shared machine-wide cause would make it positive.
    """
    ordered = sorted(steady, key=lambda r: r.get("ts") or 0)
    if not ordered:
        return {}
    t0 = ordered[0].get("ts") or 0
    out = {"span_minutes": ((ordered[-1].get("ts") or 0) - t0) / 60}
    for side in SIDES:
        rows = [r for r in ordered if r.get("side") == side]
        shares = []
        for index in range(bins):
            chunk = rows[len(rows) * index // bins:len(rows) * (index + 1) // bins]
            if not chunk:
                continue
            hits = sum(1 for r in chunk for x in r["timing"]["full_fwd_bwd"]["ms"]
                       if x > FAST_MS)
            shares.append(hits / (len(chunk) * len(chunk[0]["timing"]["full_fwd_bwd"]["ms"])))
        out[side] = {"slow_share_by_bin": shares,
                     "slow_share_first_last": [shares[0], shares[-1]] if shares else []}
    fb = {(cell_key(r), r.get("round")): r for r in ordered
          if r.get("side") == "fallback"}
    xs, ys = [], []
    for row in ordered:
        if row.get("side") != "parallel":
            continue
        other = fb.get((cell_key(row), row.get("round")))
        if other is None:
            continue
        xs.append(statistics.median(other["timing"]["full_fwd_bwd"]["ms"]))
        ys.append(statistics.median(row["timing"]["full_fwd_bwd"]["ms"]))
    if len(xs) > 2:
        mx, my = statistics.mean(xs), statistics.mean(ys)
        denom = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
        out["pearson_fb_pa"] = (sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
                                if denom else 0.0)
        out["pairs"] = len(xs)
    return out


def quantization(steady):
    ms = [x for r in steady for x in
          ((r.get("timing") or {}).get("full_fwd_bwd", {}) or {}).get("ms") or []]
    cvs = []
    for r in steady:
        vals = ((r.get("timing") or {}).get("full_fwd_bwd", {}) or {}).get("ms") or []
        if len(vals) > 1 and statistics.mean(vals):
            cvs.append(statistics.pstdev(vals) / statistics.mean(vals))
    cvs.sort()

    def frac(tol):
        return sum(1 for x in ms if abs(x - round(x)) <= tol) / len(ms) if ms else 0.0

    stages = {}
    for stage in SIDE_STAGES:
        vals = [x for r in steady for x in r["timing"][stage]["ms"]]
        stages[stage] = {
            "samples": len(vals),
            "integer_fraction": sum(1 for x in vals if abs(x - round(x)) <= 0.12) / len(vals),
            "median": statistics.median(vals)}
    return {"samples": len(ms), "within_0.12ms": frac(0.12), "within_0.25ms": frac(0.25),
            "row_cv_median": statistics.median(cvs) if cvs else 0.0,
            "row_cv_p90": cvs[int(0.9 * (len(cvs) - 1))] if cvs else 0.0,
            "row_cv_max": max(cvs) if cvs else 0.0,
            "stages": stages}


def host_load(steady):
    per_side = {}
    for side in SIDES:
        vals = [r["host_load"] for r in steady
                if r.get("side") == side and r.get("host_load")]
        if not vals:
            continue
        per_side[side] = {
            "load1_median": statistics.median(v["load1"] for v in vals),
            "load1_max": max(v["load1"] for v in vals),
            "runnable_max": max(v["runnable"] for v in vals),
            "cpu_idle_median": statistics.median(v["cpu_idle_pct_128_159"] for v in vals),
            "cpu_idle_min": min(v["cpu_idle_pct_128_159"] for v in vals)}
    return per_side


def cold_summary(block):
    out = {}
    for row in block:
        if row.get("phase") != "cold" or not row.get("cold_full_fwd_bwd_ms"):
            continue
        key = f"{row.get('side')}/{row.get('dtype')}"
        out.setdefault(key, []).append(row["cold_full_fwd_bwd_ms"])
    return {k: {"rows": len(v), "min": min(v), "median": statistics.median(v),
                "max": max(v)} for k, v in sorted(out.items())}


def parse_stdout(path):
    out = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        parts = line.split()
        if len(parts) != 10 or parts[0] != "AB":
            continue
        _, k, v, dtype, gate, _, rnd, side, _, median = parts
        out[(int(k), int(v), dtype, float(gate), int(rnd), side)] = float(median)
    return out


def verify_stdout(steady, parsed):
    matched, mismatched = 0, []
    for row in steady:
        key = (row["shape"][0], row["shape"][1], row["dtype"], row["gln"],
               row["round"], row["side"])
        if key not in parsed:
            continue
        got = row["timing"]["full_fwd_bwd"]["median"]
        if abs(got - parsed[key]) <= 5e-4:
            matched += 1
        else:
            mismatched.append({"key": str(key), "raw": got, "stdout": parsed[key]})
    return {"all": len(parsed), "matched": matched, "expected": len(steady),
            "mismatched": mismatched}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formal", default=str(DEFAULT_FORMAL),
                    help="block to audit: recorded formal block or a new run")
    ap.add_argument("--raw", default=None, help="official 608-row JSONL (optional)")
    ap.add_argument("--meta", default=None, help="official .meta.jsonl (optional)")
    ap.add_argument("--stdout", default=None, help="benchmark stdout (optional)")
    ap.add_argument("--out", default=None, help="write the JSON summary here")
    ap.add_argument("--json-out", dest="json_stream", action="store_true",
                    help="print JSON instead of the markdown summary")
    args = ap.parse_args()
    for flag in ("formal", "raw", "meta", "stdout"):
        path = getattr(args, flag)
        if path and not Path(path).is_file():
            ap.error(f"--{flag} is not a readable file: {path}")

    report = {"schema": 1, "checks": {}, "meta": {}}
    checks = report["checks"]

    blob, rows, gz = read_rows(args.formal)
    recorded = sha(blob) == EXPECT["block2_sha256"] and len(rows) == EXPECT["block2_lines"]
    checks["block_sha256"] = sha(blob)
    checks["block_lines"] = len(rows)
    # A new run is *expected* not to equal the recorded block; that is not a
    # failure, it is the provenance label.  Only report it inside recorded mode.
    checks["block_recorded_sha_match"] = (sha(blob) == EXPECT["block2_sha256"]
                                          if recorded else "N/A (new run)")
    checks["block_recorded_lines_match"] = (len(rows) == EXPECT["block2_lines"]
                                            if recorded else "N/A (new run)")
    checks["provenance"] = "recorded-gla009-formal-block" if recorded else "new-run"
    report["meta"]["formal_input"] = str(args.formal)
    report["meta"]["formal_gzip"] = gz
    report["meta"]["mode"] = "recorded" if recorded else "new-run"

    block = rows
    if args.raw:
        raw_data, raw_rows, _ = read_rows(args.raw)
        raw_lines = [ln for ln in raw_data.splitlines(keepends=True) if ln.strip()]
        b1, b2 = split_recorded(raw_rows)
        checks["raw_sha256"] = sha(raw_data)
        checks["raw_lines"] = len(raw_rows)
        checks["raw_sha_ok"] = checks["raw_sha256"] == EXPECT["raw_sha256"]
        checks["raw_lines_ok"] = len(raw_rows) == EXPECT["raw_lines"]
        checks["block1_sha256"] = sha(b"".join(raw_lines[:EXPECT["block1_lines"]]))
        checks["block1_sha_ok"] = checks["block1_sha256"] == EXPECT["block1_sha256"]
        checks["block1_rows_ok"] = len(b1) == EXPECT["block1_lines"]
        checks["block2_matches_committed"] = (
            checks["block1_sha_ok"]
            and sha(b"".join(raw_lines[EXPECT["block1_lines"]:])) == EXPECT["block2_sha256"]
            and b"".join(raw_lines[EXPECT["block1_lines"]:]) == blob)
        block = b2
    else:
        for key in ("raw_sha256", "raw_sha_ok", "block1_sha256", "block1_sha_ok",
                    "block1_rows_ok", "block2_matches_committed"):
            checks[key] = "SKIPPED"

    if args.meta:
        meta_blob = Path(args.meta).read_bytes()
        entries = [json.loads(ln) for ln in meta_blob.splitlines() if ln.strip()]
        checks["meta_sha256"] = sha(meta_blob)
        checks["meta_sha_ok"] = checks["meta_sha256"] == EXPECT["meta_sha256"]
        checks["meta_entries"] = [
            {"wall_s": m.get("wall_s"), "rc": m.get("rc"), "rounds": m.get("rounds"),
             "samples": m.get("samples"), "smoke": m.get("smoke"), "out": m.get("out")}
            for m in entries]
    else:
        checks["meta_sha_ok"] = "SKIPPED"

    problems, structure = structural_audit(block)
    report["structure"] = structure
    report["structural_problems"] = problems

    steady, table = cell_table(block, "formal")
    hist_table = {}
    if args.raw:
        _, hist_table = cell_table(split_recorded(raw_rows)[0], "historical")
    report["numeric"] = audit_numeric(block, steady)
    report["cells"] = {str(k): v for k, v in table.items()}
    report["historical_cells"] = {str(k): v for k, v in hist_table.items()}
    report["direction_flips"] = direction_flips(hist_table, table)
    report["estimator_spread"] = estimator_spread(table)
    report["stage_model"] = stage_model(block)
    report["estimators"] = estimator_unanimity(block)
    report["probe_test"] = probe_falsification(block)
    report["drift"] = drift(steady)
    report["modes"] = modes(steady)
    report["quantization"] = quantization(steady)
    report["host_load"] = host_load(steady)
    report["cold"] = cold_summary(block)
    report["phase_side"] = {str(k): v for k, v in Counter(
        (r.get("phase"), r.get("side")) for r in block).items()}

    if args.stdout:
        if recorded:
            report["stdout_match"] = verify_stdout(steady, parse_stdout(args.stdout))
        else:
            checks["stdout_match"] = "SKIPPED"

    for dtype in ("fp16", "bf16", "fp32"):
        vals = [v for k, v in table.items() if k[1] == dtype]
        if not vals:
            continue
        report.setdefault("by_dtype", {})[dtype] = {
            "cells": len(vals),
            "r15_min": min(v["r15"] for v in vals), "r15_max": max(v["r15"] for v in vals),
            "slower_r15": sum(1 for v in vals if v["r15"] >= 1),
            "slower_pooled": sum(1 for v in vals if v["pooled"] >= 1),
            "slower_cells_r15": [str(k) for k, v in table.items()
                                 if k[1] == dtype and v["r15"] >= 1],
            "slower_cells_pooled": [str(k) for k, v in table.items()
                                    if k[1] == dtype and v["pooled"] >= 1],
            "rounds_slower": sum(1 for v in vals for x in v["per_round"] if x >= 1),
            "rounds": sum(len(v["per_round"]) for v in vals),
            "round_min": min(x for v in vals for x in v["per_round"]),
            "round_max": max(x for v in vals for x in v["per_round"])}

    failed = [k for k, v in checks.items()
              if v is False or (isinstance(v, dict) and not all(v.values()))]
    failed += [f"structural: {p}" for p in problems]
    report["verdict"] = "OK" if not failed else "MISMATCH"
    report["failed_checks"] = failed

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    if args.json_stream:
        print(json.dumps(report, indent=1, sort_keys=True))
        return 0 if not failed else 1

    print(f"verdict {report['verdict']}  mode={report['meta']['mode']}  failed={failed}")
    print(f"block sha256={checks['block_sha256']} rows={checks['block_lines']} "
          f"recorded_sha_ok={checks['block_recorded_sha_match']}")
    print(f"raw_sha_ok={checks.get('raw_sha_ok')} block1_sha_ok={checks.get('block1_sha_ok')} "
          f"block2_matches_committed={checks.get('block2_matches_committed')} "
          f"meta_sha_ok={checks.get('meta_sha_ok')}")
    if "stdout_match" in report:
        print(f"stdout_match {report['stdout_match']['matched']}/"
              f"{report['stdout_match']['expected']} "
              f"(stdout lines {report['stdout_match']['all']})")
    print("\n| cell | fb ms | pa ms | r15 | pooled | per-round |")
    print("|---|---|---|---|---|---|")
    for key, v in table.items():
        rounds = " ".join(f"{x:.2f}" for x in v["per_round"])
        print(f"| {key[0][0]}x{key[0][1]} {key[1]} g{key[2]} | {v['fb_median15']:.2f} | "
              f"{v['pa_median15']:.2f} | {v['r15']:.3f} | {v['pooled']:.3f} | {rounds} |")
    for dtype, v in report.get("by_dtype", {}).items():
        print(f"{dtype}: r15 {v['r15_min']:.3f}..{v['r15_max']:.3f} "
              f"slower r15 {v['slower_r15']}/{v['cells']} "
              f"pooled {v['slower_pooled']}/{v['cells']} "
              f"rounds {v['rounds_slower']}/{v['rounds']} "
              f"cells={v['slower_cells_r15']}")
    fit = report["stage_model"]["fit"]
    res = report["stage_model"]["full_minus_stage_delta"]
    print(f"stage model: full_delta = {fit['slope']:.3f}*stage_delta "
          f"{fit['intercept']:+.3f} R2={fit['r2']:.3f}; residual mean {res['mean']:.2f} "
          f"mean|.| {res['mean_abs']:.2f} range {res['min']:.2f}..{res['max']:.2f}")
    for side, v in report["modes"].items():
        print(f"modes {side}: fast n={v['fast_n']} median {v['fast_median']:.2f} "
              f"resid {v['resid_fast']:.2f} | slow n={v['slow_n']} "
              f"median {v['slow_median']:.2f} resid {v['resid_slow']:.2f} | "
              f"mixed rows {v['mixed_rows']}/{v['rows']}")
    q = report["quantization"]
    print(f"quantization: {q['samples']} full-call samples, within 0.12ms "
          f"{q['within_0.12ms']:.3f}, 0.25ms {q['within_0.25ms']:.3f}; row CV median "
          f"{q['row_cv_median']:.3f} p90 {q['row_cv_p90']:.3f} max {q['row_cv_max']:.3f}")
    for stage, v in q["stages"].items():
        print(f"  {stage}: n={v['samples']} integer {v['integer_fraction']:.3f} "
              f"median {v['median']:.2f}")
    n = report["numeric"]
    print(f"numeric: parallel {n['parallel_rows']} rows, "
          f"{n['compare']['ok']}/{n['compare']['total']} compare ok; shared_nan "
          f"{n['shared_nan_rows']} rows / {n['shared_nan_cells']} cells; preexisting "
          f"{n['preexisting_confirmed']}/{n['preexisting_checks']}; peak_delta equal "
          f"{n['peak_delta_equal_pairs']}/{n['peak_delta_pairs']}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
