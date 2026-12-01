#!/usr/bin/env python3
"""Emit the PROFILEGLA-0003 report tables straight from the raw evidence.

Every number in ``agent-results/PROFILEGLA-0003.md`` comes from one of

  agent-results/raw/profilegla-0003-benchmark.json   (--benchmark record)
  agent-results/raw/profilegla-0003-probes.jsonl     (geometry / 2x2 / bwd)
  agent-results/raw/gla008_ab_full.committed304.jsonl (earlier official block)
  agent-results/raw/gla008_ab_full.jsonl             (this round's official A/B)

so the report cannot drift from the data.  Run it after the gates:

    /flagos/bin/python agent-results/profilegla-0003_report_tables.py

It prints markdown; nothing is written.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "agent-results/raw"


def jload(path):
    with open(path) as f:
        return json.load(f)


def jlines(path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def f(x, n=3):
    return f"{x:.{n}f}"


def tables():
    bench = jload(RAW / "profilegla-0003-benchmark.json")
    a, b = bench["stageA"], bench["stageB"]
    v = bench["verdict"]

    print("### T1 whole-step verdict (stage A)\n")
    print("| side | samples (ms) | median |")
    print("| --- | --- | --- |")
    for side in ("eager", "fused"):
        print(f"| {side} | {', '.join(f(x,1) for x in a[side + '_samples'])} "
              f"| **{f(a[side + '_median'])}** |")
    print(f"\nratio fused/eager = **{a['ratio']:.4f}** "
          f"(drop {a['drop_pct']:.1f}%), per-round "
          f"{[round(r,4) for r in a['per_round_ratio']]}, "
          f"range {a['ratio_min']:.4f}..{a['ratio_max']:.4f}\n")

    print("### T2 stage attribution (stage B)\n")
    print("| stage | eager ms | fused ms | ratio |")
    print("| --- | --- | --- | --- |")
    for k, row in b["stages"].items():
        print(f"| {k} | {f(row['eager']['median'])} | {f(row['fused']['median'])} "
              f"| {row['ratio']:.4f} |")
    print()

    print("### T3 numeric equality\n")
    print("| tensor | dtype | numel | verdict |")
    print("| --- | --- | --- | --- |")
    for r in bench["numeric"]["tensors"]:
        print(f"| {r['name']} | {r['dtype']} | {r['numel']} | "
              f"{'bitwise identical' if r['bitwise'] else 'DIFF'} |")
    print()
    for r in bench["numeric"]["fp64"]:
        print(f"- fp64[{r['name']}]: ref={r['ref']:.6f} eager L1 err "
              f"{r['eager_l1_err']:.2e}, fused L1 err {r['fused_l1_err']:.2e}")
    print(f"- loss: eager={bench['numeric']['loss_eager']!r} "
          f"fused={bench['numeric']['loss_fused']!r} "
          f"rel={bench['numeric']['loss_rel_diff']:.2e}\n")

    probes = RAW / "profilegla-0003-probes.jsonl"
    if probes.exists():
        rows = jlines(probes)
        geo = [r for r in rows if r.get("kind") == "geometry"]
        if geo:
            print("### T4 reduction geometry\n")
            print("| block | warps | o ms | ht ms | pair ms |")
            print("| --- | --- | --- | --- | --- |")
            for r in sorted(geo, key=lambda r: r.get("block", 0)):
                if "error" in r:
                    print(f"| {r['block']} | {r['warps']} | - | - | {r['error'][:40]} |")
                else:
                    print(f"| {r['block']} | {r['warps']} | {f(r['o_med'])} "
                          f"| {f(r['h_med'])} | {f(r['o_med']+r['h_med'])} |")
            print()
        mat = [r for r in rows if r.get("kind") == "matrix_summary"]
        if mat:
            print("### T5 2x2 switch matrix\n")
            print("| combination | median ms | min | max | vs base |")
            print("| --- | --- | --- | --- | --- |")
            for r in mat:
                print(f"| {r['combo']} | {f(r['median'])} | {f(r['min'])} "
                      f"| {f(r['max'])} | {r['ratio_vs_base']:.4f} |")
            print()
        kw = [r for r in rows if r.get("kind") == "bwd_kernels"]
        if len(kw) == 2:
            same = kw[0]["kernels"] == kw[1]["kernels"]
            print(f"### T6 backward kernel census\n\n"
                  f"eager {kw[0]['n']} launches, fused {kw[1]['n']} launches, "
                  f"identical set: **{same}**\n")

    if probes.exists():
        rows = jlines(probes)
        bp = [r for r in rows if r.get("kind") == "bwdpath_summary"]
        if bp:
            print("### T7 backward attribution\n")
            print("| variant | median ms | min | max | n |")
            print("| --- | --- | --- | --- | --- |")
            for r in bp:
                print(f"| {r['mode']} | {f(r['median'])} | {f(r['min'])} "
                      f"| {f(r['max'])} | {r['n']} |")
            print("\n`plain` = `o.sum()+ht.sum()` on both sides, i.e. the same "
                  "attention graph with no 67M-element reduction.\n")

    for label, path in (("T8 official A/B, this SHA",
                         RAW / "profilegla-0003-ab-official.jsonl"),
                        ("T9 official A/B, previously committed block",
                         RAW / "gla008_ab_full.committed304.jsonl")):
        if not path.exists():
            continue
        steady = [r for r in jlines(path) if r.get("phase") == "steady"]
        if not steady:
            continue
        cells = {}
        rounds = {}
        for r in steady:
            key = (tuple(r["shape"]), r["dtype"], r["gln"])
            ms = r["timing"]["full_fwd_bwd"]["ms"]
            cells.setdefault(key, {}).setdefault(r["side"], []).extend(ms)
            rounds.setdefault(key, {}).setdefault(r["side"], []).append(
                statistics.median(ms))
        pooled, per = [], []
        for key in cells:
            f_, p_ = cells[key]["fallback"], cells[key]["parallel"]
            pooled.append(statistics.median(p_) / statistics.median(f_))
            per.append(statistics.median(
                [b / a for a, b in zip(rounds[key]["fallback"],
                                       rounds[key]["parallel"])]))
        print(f"### {label}\n")
        print(f"{len(steady)} steady rows, {len(cells)} cells; "
              f"faster than fallback: **{sum(1 for x in pooled if x < 1)}"
              f"/{len(pooled)}** pooled (median {statistics.median(pooled):.4f}"
              f", min {min(pooled):.4f}, max {max(pooled):.4f}); "
              f"{sum(1 for x in per if x < 1)}/{len(per)} per-round "
              f"(median {statistics.median(per):.4f})\n")


if __name__ == "__main__":
    tables()
