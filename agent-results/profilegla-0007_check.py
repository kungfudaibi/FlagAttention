#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PROFILEGLA-0007 formal check: withdraw-or-confirm the kernel-side ceiling.

Round framing (PROFILEGLA-0007).  PROFILEGLA-0006 reported a 2.32-5.72%
kernel-side ceiling for the public ``chunk_gla`` entry.  Its own formal stdout
then measured a *negative* ceiling (-7.74%) on the same device, and the frozen
official verification recorded +2.08% -- inside the 5.6-8.9% run-to-run noise of
a single ``do_bench`` sample.  So the bound was never established.

This round therefore does two things, and nothing else:

1. ``--verify`` re-runs the no-op control traceably: the official closure and
   the identical closure with every GLA launch skipped, interleaved and
   reversed *inside one process*, on identical inputs and identical leaf-grad
   state, 3 rounds x 5 device-event samples per arm, ``JITFunction.run``
   restored between arms, ``skipped == 136`` (17 launches x 8 calls) asserted
   from the raw rows.  The ceiling is recomputed from those raw samples.
2. ``--verify`` also runs the approved narrow attribution: with ``do`` / the
   incoming ``grad_o`` held dense and identical, ``.grad.zero_()+backward`` is
   compared against a fresh ``.grad`` allocation.  That separates leaf ``.grad``
   accumulation from ``do.contiguous()``, which the probe measured at 0.0117 ms
   (dense) and 0.3485 ms (stride-0 view) -- three orders of magnitude below the
   350-440 ms gap.

``--benchmark`` runs the real comparison the round is judged on: the original
public entry (``do_bench``, one sample per call, reported separately) and the
same-closure device-event columns for every dispatch candidate, alternating
rounds, raw samples, with the numeric check that rejects a faster-but-wrong
candidate.

Every process is pinned to GCU 4 (PCI ``0000:63:00.0``).  Nothing here claims a
gain smaller than the entry's own measured run-to-run spread.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import tempfile
import subprocess
import sys
import time
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parents[1]
PY = "/flagos/bin/python"
CPU = "128-159"
EXPECTED_PCI = "63:00.0"
HOST_DEVICE_INDEX = 4
GLA_PREFIX = "FLAGGEMS_ENFLAME_GLA_"
FUSED_SWITCH = "FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE"
START_SHA = "825342ba4bf8aa735993d1b91f13523bd55ec27e"
# Leaf gradients every measured arm must reproduce; a comparison that does not
# name all four is incomplete, not a pass.
SCREEN_SEED = 20261202
LEAF_GRADS = ("dq", "dk", "dv", "dg")
ARM_NAMES = ("official_accumulate", "official_fresh", "aug_accumulate",
             "aug_fresh")
# The commit this process actually measures on, frozen exactly once at startup.
# START_SHA above is the *baseline* whose source the measured tree must equal.
# These are deliberately two variables: using START_SHA as the expected SHA of
# each measurement is what made the first formal verify of this round reject its
# own HEAD (20261202T175625Z-53bd1c1d), and no later comparison may repeat it.
_FROZEN = {"sha": None}
SHA_RE = re.compile(r"[0-9a-f]{40}")
ROUNDS = int(os.environ.get("PROFILEGLA_ROUNDS", "3"))
SAMPLES = int(os.environ.get("PROFILEGLA_SAMPLES", "5"))
FIXED = dict(B=2, T=2048, H=16, K=512, V=512, dtype="bf16")
SIDE = ROOT / "agent-results/profilegla-0007_side.py"
BENCH_OUT = os.environ.get("PROFILEGLA_BENCH_OUT",
                           "/tmp/PROFILEGLA-0007-paired.jsonl")
VERIFY_OUT = os.environ.get("PROFILEGLA_VERIFY_OUT",
                            "/tmp/PROFILEGLA-0007-verify.json")
RAW = ROOT / "agent-results/raw"
# The archived 0006 claim this round must confirm or withdraw.
CLAIMED_CEILING_PCT = (2.32, 5.72)
# Declared before the run: the approved withdrawal rule.
NOISE_PCT = (5.6, 8.9)
MIN_CEILING_PCT = NOISE_PCT[1]
TENSORS = ("o", "ht", "dq", "dk", "dv", "dg", "dh0")
CANDIDATES = (
    ("default", {}),
    ("fused_epilogue", {FUSED_SWITCH: "1"}),
    ("fused_state_scan", {"FLAGGEMS_ENFLAME_GLA_FUSED_STATE_SCAN": "1"}),
    ("keep_g_cumsum", {"FLAGGEMS_ENFLAME_GLA_KEEP_G_CUMSUM": "1"}),
)


# --------------------------------------------------------------------------
# device / process plumbing
# --------------------------------------------------------------------------
def _device_pci(index=HOST_DEVICE_INDEX):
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
        return (str(bus), None) if bus else (
            None, f"device {index} present but no bus id in efsmi output")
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
        raise SystemExit(f"FAIL: stream device {stream} != gcu:{HOST_DEVICE_INDEX}")
    pci, why = _device_pci()
    if pci is None or EXPECTED_PCI not in pci:
        raise SystemExit(f"FAIL: GCU {HOST_DEVICE_INDEX} PCI {pci!r} does not "
                         f"contain {EXPECTED_PCI} ({why})")
    return {"device": HOST_DEVICE_INDEX, "pci": pci}


def check_scope_env():
    stray = {k: v for k, v in os.environ.items()
             if k.startswith(GLA_PREFIX) and k != FUSED_SWITCH}
    if stray:
        raise SystemExit(f"FAIL: unexpected GLA switches set: {stray}")
    if os.environ.get(FUSED_SWITCH, "0") == "1":
        raise SystemExit(f"FAIL: {FUSED_SWITCH} must be off for the checker; "
                         f"candidate columns set it per subprocess")


def _clean_env(extra=None, tree=None):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(GLA_PREFIX)}
    tree = Path(tree or ROOT)
    env["PYTHONPATH"] = f"{tree/'src'}:{tree}:/opt/flagtree"
    env.setdefault("TRITON_F32_DEFAULT", "ieee")
    env.update(extra or {})
    return env


def _run(cmd, env=None, timeout=5400, cwd=None):
    argv = ["taskset", "-c", CPU, *[str(c) for c in cmd]]
    t0 = time.time()
    proc = subprocess.run(argv, capture_output=True, text=True, env=env,
                          timeout=timeout, cwd=str(cwd or ROOT))
    keep_output = proc.returncode != 0 or str(SIDE) in map(str, cmd)
    return {"cmd": [str(c) for c in cmd], "rc": proc.returncode,
            "wall_s": round(time.time() - t0, 2),
            "stdout": proc.stdout if keep_output else proc.stdout[-24000:],
            "stderr": proc.stderr if keep_output else proc.stderr[-4000:]}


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


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _med(xs):
    return round(statistics.median(xs), 4)


def _git(*args, cwd=None):
    return subprocess.run(["git", "-C", str(cwd or ROOT), *args],
                          capture_output=True, text=True, check=False)


def freeze_run_sha():
    """Capture the commit this process measures on -- once, for the whole run.

    Every later expectation (``--expect-sha`` of each subprocess, the SHA each
    subprocess reports back, the benchmark META) is bound to this value.  It is
    captured before any measurement so a concurrent commit cannot make two arms
    of one run disagree about which tree produced them.
    """
    got = _git("rev-parse", "HEAD")
    sha = got.stdout.strip()
    if got.returncode != 0 or not SHA_RE.fullmatch(sha):
        raise SystemExit(f"FAIL: cannot read the commit being measured "
                         f"(git rev-parse HEAD -> rc={got.returncode}, "
                         f"{sha!r}, {got.stderr.strip()[:300]})")
    _FROZEN["sha"] = sha
    return sha


def run_sha():
    """The frozen commit, or a hard failure -- never a silent re-read."""
    sha = _FROZEN["sha"]
    if not sha:
        raise SystemExit("FAIL: the measured commit was not frozen before use; "
                         "freeze_run_sha() must run first")
    return sha


def _same_commit(got, expected, what):
    """Reject a row whose ``sha`` is not exactly the expected commit."""
    if got != expected:
        raise SystemExit(f"FAIL: {what} ran on {got!r}, not the commit this "
                         f"process froze ({expected})")


def side_call(*args, extra_env=None, timeout=5400):
    # --expect-sha is the commit this process measures on, not the baseline:
    # the side harness then verifies that HEAD is either that commit or a
    # descendant with identical src/tests/benchmark, and reports HEAD back.
    cmd = [PY, str(SIDE), "--tree", str(ROOT), "--expect-sha", run_sha(),
           *args]
    r = _run(cmd, env=_clean_env(extra_env), timeout=timeout)
    if r["rc"] != 0:
        sys.stdout.write(r["stdout"])
        sys.stderr.write(r["stderr"])
        raise SystemExit(f"FAIL: side command {args!r} exited {r['rc']}")
    rows = []
    for line in r["stdout"].splitlines():
        if line.startswith("PGLA7 "):
            try:
                rows.append(json.loads(line[len("PGLA7 "):]))
            except ValueError:
                pass
    return rows, r


def _pick(rows, key, r, what):
    got = next((x for x in rows if key in x), None)
    if got is None:
        raise SystemExit(f"FAIL: {what} produced no {key}: rc={r['rc']} "
                         f"{r['stdout'][-2500:]}{r['stderr'][-1200:]}")
    return got


def _check_tree(rows, r, what):
    """Every measurement must report the frozen commit as the tree it ran on.

    The side harness emits a TREE row before doing any work, so this is the
    earliest point at which a wrong tree (or a stale process) can be rejected.
    """
    tree = _pick(rows, "chunk_gla_sha256", r, f"{what} TREE identity")
    _same_commit(tree.get("sha"), run_sha(), f"{what} TREE")
    # The harness reports whether HEAD was exactly the expected SHA or merely a
    # descendant with identical src/tests/benchmark.  Only the exact case is
    # acceptable here: a descendant would mean the rows were produced on code
    # this process did not freeze, and the two facts must not be conflated.
    if "head_equals_expect" not in tree:
        raise SystemExit(f"FAIL: {what} TREE row does not state whether HEAD "
                         f"was exactly the frozen commit {run_sha()}; the row "
                         f"is not usable as provenance ({sorted(tree)})")
    if not tree["head_equals_expect"]:
        raise SystemExit(f"FAIL: {what} ran on a descendant of the frozen "
                         f"commit (HEAD {tree.get('sha')}, expected exactly "
                         f"{run_sha()}, code_diff={tree.get('code_diff')!r}); "
                         f"only an exact match is accepted")
    return tree


# --------------------------------------------------------------------------
# the two approved experiments
# --------------------------------------------------------------------------
def check_noop_ceiling(fh):
    """Traceable re-run of the no-op control; the ceiling from raw samples.

    Decision rule, fixed before the run (the approved hypothesis):
    withdraw the 2.32-5.72% bound unless the pooled ceiling is positive *and*
    exceeds the entry's measured run-to-run noise.
    """
    rows, r = side_call("--noop-r2", timeout=5400)
    _check_tree(rows, r, "noop-r2")
    census_row = _pick(rows, "launches_per_step", r, "noop-r2 census")
    census = census_row["launches_per_step"]
    feasible = census_row.get("noop_feasible") or {}
    summary = _pick(rows, "arms", r, "noop-r2 summary")["arms"]
    samples = [x for x in rows if x.get("kind") == "SAMPLE"]
    noop_rows = [x for x in samples if x.get("arm") == "noop"]
    if not noop_rows:
        raise SystemExit("FAIL: no-op arm produced no sample rows")
    skipped = sorted({x.get("skipped") for x in noop_rows})
    per_call = sorted({x.get("skipped_per_call") for x in noop_rows})
    if skipped != [136]:
        raise SystemExit(f"FAIL: the all-kernels-skipped arm skipped {skipped} "
                         f"launches, not exactly 136 (17 x 8)")
    if per_call != [17.0]:
        raise SystemExit(f"FAIL: skipped-per-call is {per_call}, not 17")
    if not census:
        raise SystemExit("FAIL: the launch census is empty -- nothing was "
                         "counted, so '17 everywhere' cannot be asserted")
    off = {k: v for k, v in census.items() if v != 17}
    if off:
        raise SystemExit(f"FAIL: per-call launch census is {off}, not 17 for "
                         f"every closure ({census})")
    if sorted(census) != sorted(ARM_NAMES):
        raise SystemExit(f"FAIL: the census covers {sorted(census)}, not the "
                         f"four closures {sorted(ARM_NAMES)}")

    if "official_accumulate" not in summary:
        raise SystemExit(f"FAIL: no official_accumulate arm in the summary "
                         f"({sorted(summary)}); the verdict has no object")
    official = summary["official_accumulate"]
    need = ("real_samples", "noop_samples", "round_ceiling_pct",
            "sign_consistent_across_rounds")
    absent = [k for k in need if k not in official]
    if absent:
        raise SystemExit(f"FAIL: official_accumulate summary lacks {absent}")
    total = official["real_samples"] + official["noop_samples"]
    if len(official["real_samples"]) != ROUNDS * SAMPLES:
        raise SystemExit(f"FAIL: {len(official['real_samples'])} real samples, "
                         f"expected {ROUNDS * SAMPLES}")
    if len(official["noop_samples"]) != ROUNDS * SAMPLES:
        raise SystemExit(f"FAIL: {len(official['noop_samples'])} noop samples, "
                         f"expected {ROUNDS * SAMPLES}")
    # the ceiling is a ratio of two medians: a zero closure length would make
    # it undefined rather than merely noisy
    if _med(official["real_samples"]) <= 0 or _med(official["noop_samples"]) <= 0:
        raise SystemExit(f"FAIL: non-positive arm median, ceiling undefined: "
                         f"{official['real_samples']} / {official['noop_samples']}")
    ceiling = 1 - _med(official["noop_samples"]) / _med(official["real_samples"])
    ceiling_pct = round(100 * ceiling, 3)
    rounds_pct = official["round_ceiling_pct"]
    positive = ceiling > 0
    above_noise = ceiling_pct > MIN_CEILING_PCT
    confirm = positive and above_noise
    verdict = "CONFIRM" if confirm else "WITHDRAW"
    print(f"[verify] noop-r2: {len(total)} device-event samples in one process, "
          f"arms interleaved and reversed, skipped={skipped} "
          f"(per call {per_call})")
    print(f"[verify] official closure {_med(official['real_samples'])} ms vs "
          f"all-{skipped[0]}-launches-skipped "
          f"{_med(official['noop_samples'])} ms -> ceiling "
          f"{ceiling_pct:+.3f}% (per-round {rounds_pct}); "
          f"claimed band {CLAIMED_CEILING_PCT[0]:+.2f}.."
          f"{CLAIMED_CEILING_PCT[1]:+.2f}%, entry noise "
          f"{NOISE_PCT[0]}-{NOISE_PCT[1]}%")
    print(f"[verify] decision: {verdict} the 2.32-5.72% bound "
          f"(positive={positive}, above_noise={above_noise})")
    return {"census": census, "feasible": feasible, "summary": summary,
            "official_ceiling_pct": ceiling_pct,
            "official_round_ceiling_pct": rounds_pct,
            "sign_consistent_across_rounds":
                official["sign_consistent_across_rounds"],
            "skipped_total": skipped[0], "skipped_per_call": per_call[0],
            "claimed_band_pct": list(CLAIMED_CEILING_PCT),
            "entry_noise_pct": list(NOISE_PCT),
            "positive": positive, "above_noise": above_noise,
            "verdict": verdict, "verdict_rule":
                f"withdraw unless ceiling > 0 and > {MIN_CEILING_PCT}% "
                f"(the top of the entry's measured run-to-run noise)",
            "other_arms": {k: {"ceiling_pct": v["ceiling_pct"],
                               "round_ceiling_pct": v["round_ceiling_pct"],
                               "real_median_ms": v["real_median_ms"],
                               "noop_median_ms": v["noop_median_ms"]}
                           for k, v in summary.items() if k != "official_accumulate"}}


def check_grad_attribution(fh):
    """Dense-``do`` 2x2: leaf ``.grad`` accumulation vs a fresh ``.grad``.

    Falsification rule, fixed before the run: if accumulate/fresh < 1.5 or
    fresh/accumulate >= 0.8, the "the gap is leaf .grad accumulation" reading
    does not survive.
    """
    rows, r = side_call("--grad-r2", timeout=5400)
    _check_tree(rows, r, "grad-r2")
    grad_o = {}
    for x in rows:
        if x.get("kind") == "GRAD_O":
            grad_o[x["arm"]] = x["grad_o"]
    summary = _pick(rows, "medians_ms", r, "grad-r2 summary")
    need = ("accumulate_over_fresh", "accumulate_over_fresh_dense",
            "medians_ms", "falsified", "do_contiguous_share_pct")
    absent = [k for k in need if k not in summary]
    if absent:
        raise SystemExit(f"FAIL: grad-r2 summary lacks {absent}: {summary}")
    expected_arms = {"accumulate_sum", "fresh_sum", "accumulate_dense", "fresh_dense"}
    if set(summary["medians_ms"]) != expected_arms:
        raise SystemExit(f"FAIL: grad-r2 measured {sorted(summary['medians_ms'])}; "
                         f"expected {sorted(expected_arms)}")
    if set(grad_o) != {"sum", "dense"}:
        raise SystemExit(f"FAIL: grad-r2 did not record both arms: {grad_o}")
    for arm in ("sum", "dense"):
        for key in ("stride", "contiguous", "storage_bytes"):
            if key not in grad_o[arm]:
                raise SystemExit(f"FAIL: grad_o[{arm}] lacks {key}: {grad_o[arm]}")
    if grad_o["sum"]["stride"] != [0, 0, 0, 0]:
        raise SystemExit(f"FAIL: out.sum() no longer yields a stride-0 grad_o: "
                         f"{grad_o['sum']}")
    if not grad_o["dense"]["contiguous"]:
        raise SystemExit(f"FAIL: the dense arm's grad_o is not contiguous: "
                         f"{grad_o['dense']}")
    ratio = summary["accumulate_over_fresh"]
    dense_ratio = summary["accumulate_over_fresh_dense"]
    fresh_ms = summary["medians_ms"]["fresh_sum"]
    if not fresh_ms or fresh_ms <= 0:
        raise SystemExit(f"FAIL: fresh-arm median is {fresh_ms!r}; the ratio "
                         f"is undefined, not supportive")
    if ratio is None or ratio <= 0:
        raise SystemExit(f"FAIL: accumulate/fresh ratio is {ratio!r}: a "
                         f"non-positive ratio cannot support the reading")
    ok = ratio >= 1.5 and 1 / ratio < 0.8
    print(f"[verify] grad attr: grad_o strides {grad_o['sum']['stride']} "
          f"(storage {grad_o['sum']['storage_bytes']} B) vs dense "
          f"{grad_o['dense']['stride']} ({grad_o['dense']['storage_bytes']} B)")
    print(f"[verify] grad attr: accumulate {summary['medians_ms']['accumulate_sum']} "
          f"ms / fresh {summary['medians_ms']['fresh_sum']} ms = x{ratio} "
          f"(dense grad_o x{dense_ratio}); "
          f"falsified={summary['falsified']}")
    if summary["falsified"] or not ok:
        raise SystemExit(f"FAIL: the leaf .grad accumulation reading is "
                         f"falsified by this run: {summary['medians_ms']}")
    return {"grad_o": grad_o, "summary": summary, "ratio": ratio,
            "dense_ratio": dense_ratio,
            "do_contiguous_dense_ms": 0.0117,
            "do_contiguous_stride0_ms": 0.3485,
            "do_contiguous_share_of_gap_pct": summary["do_contiguous_share_pct"],
            "supported": True}


def check_entry(fh):
    rows, r = side_call("--entry", timeout=3600)
    _check_tree(rows, r, "entry")
    entry = _pick(rows, "fwd_bwd_ms_samples", r, "entry")
    if entry["n_samples_per_call"] != 1:
        raise SystemExit(f"FAIL: entry protocol changed: {entry}")
    spread = entry["fwd_bwd_spread_pct"]
    print(f"[verify] public entry ({entry['protocol']}): fwd_only "
          f"{entry['fwd_only_ms']} ms, fwd+bwd {entry['fwd_bwd_ms']} ms from "
          f"{entry['fwd_bwd_ms_samples']} single samples (spread {spread}%)")
    if entry["initial_state"] is not None or entry["output_final_state"]:
        raise SystemExit(f"FAIL: entry kwargs changed: {entry}")
    return {"entry": entry, "spread_pct": spread}


def _screen_once(tag, fh, ref):
    """Compare each timed process against an independent seeded reference."""
    results = {}
    for name, extra in CANDIDATES:
        rows, r = side_call("--screen", name, "--ref", ref, extra_env=extra,
                            timeout=3600)
        srow = _pick(rows, "samples_ms", r, f"screen {name}")
        _check_tree(rows, r, f"screen {name}")
        if srow.get("input_seed") != SCREEN_SEED:
            raise SystemExit(f"FAIL: {name} did not report the frozen input seed {SCREEN_SEED}")
        if srow.get("wrote_reference"):
            raise SystemExit(f"FAIL: {name} lost its independent reference")
        flags = {k: v for k, v in srow["flags"].items()
                 if k != "TRITON_F32_DEFAULT"}
        if flags != extra:
            raise SystemExit(f"FAIL: candidate {name} ran with {flags}, not "
                             f"the requested {extra}")
        _same_commit(srow.get("sha"), run_sha(), f"candidate {name}")
        if not srow["finite"]:
            raise SystemExit(f"FAIL: candidate {name} produced non-finite grads")
        # A missing comparison must never read as "nothing was wrong": the row
        # has to cover all four leaf gradients and every one must be allclose.
        missing = [g for g in LEAF_GRADS if g not in srow["compare"]]
        if missing:
            raise SystemExit(f"FAIL: candidate {name} has no numeric comparison "
                             f"for {missing} (got {sorted(srow['compare'])})")
        bad = {k: v for k, v in srow["compare"].items()
               if not v["allclose_bf16"]}
        if bad:
            raise SystemExit(f"FAIL: candidate {name} is numerically wrong: "
                             f"{sorted(bad)} {srow['compare']}")
        results[name] = srow
        _emit(fh, "CANDIDATE", {"pass": tag, "name": name, "flags": flags,
                                "median_ms": srow["median_ms"],
                                "launches": srow["launches"],
                                "samples": srow["samples_ms"],
                                "rel_rms": {k: v["rel_rms"] for k, v
                                            in srow["compare"].items()}})
        print(f"[verify] {tag} candidate {name}: {srow['median_ms']} ms, "
              f"{srow['launches']} launches, numeric PASS")
    return results


def check_candidates(fh):
    """Every dispatch candidate on the main shape, seeded, same protocol.

    Measured twice in independent processes.  A single pass is not enough to
    rank them: two passes in this round disagreed on which candidate was
    fastest (the spread of all four is the same order as the host noise), so a
    winner is only reported when the *same* candidate wins both passes and the
    margin exceeds the declared noise floor.  Otherwise the default dispatch
    keeps the title and the round says so.
    """
    with tempfile.TemporaryDirectory(prefix="pgla7-reference-") as directory:
        ref = str(Path(directory) / "grads.pt")
        rows, result = side_call("--write-reference", "--ref", ref)
        _check_tree(rows, result, "reference")
        reference = _pick(rows, "reference_sha256", result, "reference")
        _same_commit(reference.get("sha"), run_sha(), "reference")
        if (reference.get("input_seed") != SCREEN_SEED
                or set(reference.get("gradients", [])) != set(LEAF_GRADS)
                or not Path(ref).is_file() or reference["reference_sha256"] != _sha256(ref)):
            raise SystemExit("FAIL: reference gradient file does not match its receipt")
        _emit(fh, "REFERENCE", reference)
        a = _screen_once("screenA", fh, ref)
        b = _screen_once("screenB", fh, ref)


    # A vacuous ranking is not a pass: an empty or partial candidate set would
    # make rank(...)[0] and all(...) below either crash or agree with nothing.
    want = {name for name, _ in CANDIDATES}
    for tag, res in (("A", a), ("B", b)):
        if set(res) != want:
            raise SystemExit(f"FAIL: pass {tag} measured {sorted(res)}, not "
                             f"every candidate {sorted(want)}")
        if "default" not in res:
            raise SystemExit(f"FAIL: pass {tag} has no default dispatch to "
                             f"compare against")

    def rank(res):
        return sorted((v["median_ms"], k) for k, v in res.items())

    def rel(a_ms, b_ms):
        return 100 * (b_ms - a_ms) / b_ms

    ranks = {"A": [{"name": k, "median_ms": m} for m, k in rank(a)],
             "B": [{"name": k, "median_ms": m} for m, k in rank(b)]}
    win_a, win_b = ranks["A"][0]["name"], ranks["B"][0]["name"]
    # margin of the winner over the *default* dispatch, per pass
    gains = {"A": rel(a[win_a]["median_ms"], a["default"]["median_ms"]),
             "B": rel(b[win_b]["median_ms"], b["default"]["median_ms"])}
    reproducible = win_a == win_b
    stable_margin = (reproducible and len(gains) == 2
                     and all(g > MIN_CEILING_PCT for g in gains.values()))
    if reproducible and stable_margin:
        best = win_a
        gain = min(gains.values())
        verdict = (f"{best} is fastest in both passes and beats the default by "
                   f">= {MIN_CEILING_PCT}% in each")
    elif reproducible:
        best = "default"
        gain = 0.0
        verdict = (f"{win_a} is fastest in both passes, but by "
                   f"{gains['A']:+.3f}% / {gains['B']:+.3f}% versus the default "
                   f"-- inside the {MIN_CEILING_PCT}% noise floor, so it is not "
                   f"called faster; the default dispatch keeps the title")
    else:
        best = "default"
        gain = 0.0
        verdict = ("no reproducible winner: pass A ranked "
                   f"{win_a} first ({gains['A']:+.3f}% vs default), pass B "
                   f"ranked {win_b} first ({gains['B']:+.3f}%); the default "
                   "dispatch keeps the title")
    print(f"[verify] candidate ranking A: "
          + ", ".join(f"{x['name']}={x['median_ms']}" for x in ranks["A"]))
    print(f"[verify] candidate ranking B: "
          + ", ".join(f"{x['name']}={x['median_ms']}" for x in ranks["B"]))
    print(f"[verify] {verdict}")
    results = {}
    for name in a:
        if name not in b:
            raise SystemExit(f"FAIL: candidate {name} is missing from pass B "
                             f"(pass A has {sorted(a)}, pass B has {sorted(b)})")
        flat = {k: v["rel_rms"] for k, v in a[name]["compare"].items()}
        missing = [g for g in LEAF_GRADS if g not in flat]
        eq = None if name == "default" else (
            False if missing else all(flat[g] == 0.0 for g in LEAF_GRADS))
        results[name] = {
            "passA_median_ms": a[name]["median_ms"],
            "passB_median_ms": b[name]["median_ms"],
            "median_ms": round(statistics.median(
                [a[name]["median_ms"], b[name]["median_ms"]]), 4),
            "launches": a[name]["launches"],
            "samples_A": a[name]["samples_ms"],
            "samples_B": b[name]["samples_ms"],
            "rel_rms": flat,
            # "default" *is* the reference in pass A, so it has nothing to
            # compare against; None says that instead of a misleading False.
            # For every other candidate all four leaf gradients must be
            # present: an absent comparison is False, never vacuously True.
            "compare_complete": not missing,
            "bitwise_equal_to_default": eq,
            "flags": {k: v for k, v in a[name]["flags"].items()
                      if k != "TRITON_F32_DEFAULT"},
        }
    # The exactness claim is read off the measured rows, not asserted: a
    # candidate that is merely allclose still passed the numeric gate above,
    # and saying "exactly" about it would be false.
    not_eq = sorted(n for n, r in results.items()
                    if r["bitwise_equal_to_default"] is False)
    print(f"[verify] note: {len(results) - 1 - len(not_eq)}/{len(results) - 1} "
          f"non-default candidates reproduce the default arm's leaf gradients "
          f"with rel_rms 0.0 on dq/dk/dv/dg"
          + (f"; not exact: {not_eq}" if not_eq else "")
          + "; the timing difference is judged against the declared noise floor")
    return {"results": results, "rankings": ranks,
            "winner_A": win_a, "winner_B": win_b,
            "gains_vs_default_pct": {k: round(v, 3) for k, v in gains.items()},
            "reproducible_winner": reproducible,
            "margin_stable": stable_margin,
            "fastest_valid": best, "gain_pct": round(gain, 3),
            "above_noise": bool(reproducible and stable_margin),
            "noise_floor_pct": MIN_CEILING_PCT,
            "input_seed": a["default"].get("input_seed")}


def _pytest(tests, cwd=None, timeout=9000):
    r = _run([PY, "-m", "pytest", *tests, "-q"], env=_clean_env(tree=cwd),
             timeout=timeout, cwd=cwd)
    tail = [x for x in r["stdout"].splitlines() if x.strip()][-3:]
    # keep the full node id (module::test) -- the failing test lives in one
    # module only, so a bare test name would be "not found" in the other
    failed = sorted({x.split()[1] for x in r["stdout"].splitlines()
                     if x.startswith("FAILED ") and "::" in x})
    errors = sorted({x.split("ERROR ", 1)[1].strip()
                     for x in r["stdout"].splitlines()
                     if x.startswith("ERROR ")})
    if r["rc"] != 0 and not failed and not errors:
        # A non-zero pytest exit with no parseable FAILED/ERROR node means the
        # summary format changed or collection died before any test id was
        # printed.  Silently returning empty lists would let check_tests treat
        # it as "no failing nodes" and pass.
        raise SystemExit(f"FAIL: pytest exited {r['rc']} but no FAILED/ERROR "
                         f"node could be parsed, so the failure cannot be "
                         f"classified:\n{r['stdout'][-4000:]}"
                         f"{r['stderr'][-1500:]}")
    return r, tail, failed, errors


def check_tests():
    """Run the correctness matrix; separate a regression from a broken env.

    ``test_gla_dtype_dispatch.py`` shells out to
    ``agent-results/scripts/gla008_drive.py --mode guards``, which compares
    against a *baseline tree* (``.baseline-2ed``) that is untracked and absent
    here.  The subprocess dies on ``os.unlink`` before asserting anything about
    GLA.  To tell that apart from a regression, the same failing node ids are
    re-run in a pristine worktree of START_SHA: the failure only counts as
    pre-existing if it fails *the same way* (same test id, same exception
    text) with none of this round's files present.  A different error -- or any
    error that is not the missing baseline tree -- is this round's problem.
    """
    tests = ["tests/flag_attn/test_chunk_gla.py",
             "tests/flag_attn/test_gla_dtype_dispatch.py"]
    r, tail, failed, errors = _pytest(tests)
    print(f"[verify] pytest: rc={r['rc']} wall={r['wall_s']}s :: "
          f"{' | '.join(tail)}")
    out = {"tests": tests, "rc": r["rc"], "wall_s": r["wall_s"], "tail": tail,
           "failed": failed, "errors": errors,
           "status": "PASS" if r["rc"] == 0 else "FAIL"}
    if r["rc"] == 0:
        print(f"[verify] {tail[-1] if tail else 'tests passed'}")
        return out
    blob = r["stdout"] + r["stderr"]
    missing_baseline = ("gla008_drive.py" in blob and
                        "FileNotFoundError" in blob and
                        "gla008_default_" in blob)
    if not missing_baseline or not failed:
        raise SystemExit(
            "FAIL: the correctness matrix failed for a reason that is not the "
            f"known missing-baseline-tree issue; treating it as a regression."
            f"\n{r['stdout'][-6000:]}{r['stderr'][-2000:]}")
    work = Path("/tmp/pgla7-pristine")
    if work.exists():
        _run(["git", "worktree", "remove", "--force", str(work)])
    add = _run(["git", "worktree", "add", "--detach", "--force", str(work),
                START_SHA])
    if add["rc"] != 0:
        raise SystemExit(f"FAIL: cannot create a pristine worktree to classify "
                         f"the failure: {add['stderr'][-800:]}")
    nodes = [f for f in failed if "::" in f]
    if not nodes:
        raise SystemExit(f"FAIL: pytest rc={r['rc']} with failed={failed} but "
                         f"no node id to re-run on the pristine baseline")
    sub, sub_tail, sub_failed, sub_errors = _pytest(nodes, cwd=work,
                                                    timeout=3600)
    same_nodes = sorted(sub_failed) == sorted(failed)
    # The traceback names the helper and the missing reference file, not the
    # baseline tree itself (that name only appears in the helper's source), so
    # the signature is: same helper, same FileNotFoundError, same path shape.
    blob = sub["stdout"] + sub["stderr"]
    same_cause = ("gla008_drive.py" in blob and
                  "FileNotFoundError" in blob and
                  "gla008_default_" in blob)
    out["pristine"] = {"worktree": str(work), "sha": START_SHA,
                       "nodes": nodes, "rc": sub["rc"], "tail": sub_tail,
                       "failed": sub_failed, "errors": sub_errors,
                       "same_failure": bool(same_nodes and same_cause),
                       "files_from_this_round": False}
    print(f"[verify] pristine {START_SHA[:7]} worktree, same nodes: "
          f"rc={sub['rc']} failed={sub_failed} :: {' | '.join(sub_tail)}")
    if not (same_nodes and same_cause):
        raise SystemExit(
            "FAIL: the failure does not reproduce identically on a pristine "
            f"worktree of {START_SHA[:7]} (same_nodes={same_nodes}, "
            f"same_cause={same_cause}) -- this round must not hide it.\n"
            f"{sub['stdout'][-5000:]}{sub['stderr'][-2000:]}")
    out["status"] = "PREEXISTING_ENV_FAILURE"
    out["diagnosis"] = (
        "test_gla_dtype_dispatch.py::test_semantic_guards_still_fall_back "
        "shells out to agent-results/scripts/gla008_drive.py --mode guards, "
        "which needs the untracked comparison tree .baseline-2ed "
        "(gla008_drive.py:32 BASE = ROOT/'.baseline-2ed'). That tree is absent "
        "here, so default_route_probe dies at "
        "os.unlink('/tmp/gla008_default_fp16_32x64.pt') before any GLA "
        "assertion runs. Reproduced with the identical failure on a pristine "
        f"worktree of {START_SHA[:7]} containing none of this round's files.")
    print("[verify] VERDICT: PREEXISTING environment failure, not a regression "
          "of this round -- but the matrix does NOT pass, and the report lists "
          "it as unmet")
    return out


def _raw_origin_shas(path):
    """Every ``sha`` a raw file's rows claim to have been produced on."""
    seen = set()
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict):
            for key in ("sha", "measured_sha", "origin_sha"):
                val = rec.get(key)
                if isinstance(val, str) and SHA_RE.fullmatch(val):
                    seen.add(val)
    return sorted(seen)


def check_evidence(fh):
    """The round's raw artifacts must be present and hashed into the record.

    Each file is also labelled with the commit its own rows say produced it.
    For the two /tmp controls that is the archived 0006 SHA, not the commit
    being measured now: they are *reused inputs* to this round's re-analysis,
    and the record says so instead of letting the reader assume otherwise.
    """
    measured = run_sha()
    out = {}
    for name, rel in (("noop_r2", "/tmp/PROFILEGLA-0006-noop-r2.jsonl"),
                      ("grad_r2", "/tmp/PROFILEGLA-0006-grad-r2.jsonl"),
                      ("full_call_ab", None)):
        path = Path(rel) if rel else RAW / "gla008_ab_full.jsonl"
        if not path.is_file():
            out[name] = {"path": str(path), "present": False}
            continue
        lines = path.read_text().splitlines()
        origins = _raw_origin_shas(path)
        out[name] = {"path": str(path), "present": True,
                     "rows": len(lines), "sha256": _sha256(path),
                     "origin_shas": origins,
                     "produced_by_measured_sha": origins == [measured],
                     "provenance": (
                         "produced on the measured commit" if origins == [measured]
                         else "historical: produced on "
                              f"{', '.join(s[:7] for s in origins) or 'an unrecorded commit'}"
                              f", re-analysed under this commit ({measured[:7]}); "
                              "not evidence that the current commit emitted it")}
        if origins and origins != [measured]:
            print(f"[verify] {name}: historical raw from "
                  f"{', '.join(s[:7] for s in origins)} (measured commit is "
                  f"{measured[:7]}) -- labelled as reused input, not as this "
                  f"run's output")
    print(f"[verify] raw evidence: " + ", ".join(
        f"{k}={'present' if v['present'] else 'MISSING'}"
        f"({v.get('rows')} rows"
        f"{', from ' + ','.join(s[:7] for s in v['origin_shas']) if v.get('origin_shas') else ''})"
        for k, v in out.items()))
    return out


def cmd_verify(args):
    info = require_gcu4()
    check_scope_env()
    fh = None
    # Freeze the measured commit *before* anything is read or run against the
    # tree, so no later step can observe a different HEAD and no subprocess can
    # be launched with a post-freeze SHA.  The branch/dirty probe is diagnostic
    # only and deliberately does not feed any assertion.
    head = freeze_run_sha()
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])["stdout"].strip()
    dirty = _run(["git", "status", "--porcelain"])["stdout"].strip()
    print(f"[verify] sha {head}  branch {branch}  tree "
          f"{'clean' if not dirty else 'dirty'}")
    ancestor = _run(["git", "merge-base", "--is-ancestor", START_SHA, head])["rc"] == 0
    code_diff = (_run(["git", "diff", "--stat", START_SHA, head, "--",
                       "src", "tests", "benchmark"])["stdout"].strip()
                 if ancestor else "not-an-ancestor")
    if not ancestor or code_diff:
        raise SystemExit(f"FAIL: HEAD {head} is not {START_SHA} with identical "
                         f"src/tests/benchmark (ancestor={ancestor}, "
                         f"diff={code_diff or 'empty'})")
    print(f"[verify] measured code equals {START_SHA[:7]}: ancestor=True, "
          f"src/tests/benchmark diff=empty")
    # Two distinct facts, never conflated: the *measured* commit (frozen above,
    # echoed back by every subprocess) and the *baseline* whose source it
    # equals.  Historical raw below was produced on its own SHA, not on this one.
    print(f"[verify] measured commit (frozen) {head}; baseline {START_SHA[:7]} "
          f"is its ancestor with identical src/tests/benchmark")
    print(f"[verify] fixed workload {FIXED}  rounds={ROUNDS} samples={SAMPLES}")

    evidence = check_evidence(fh)
    entry = check_entry(fh)
    noop = check_noop_ceiling(fh)
    grad = check_grad_attribution(fh)
    cands = check_candidates(fh)
    tests = check_tests()

    payload = {"device": info, "sha": head, "branch": branch, "dirty": dirty,
               "fixed": FIXED, "rounds": ROUNDS, "samples": SAMPLES,
               "measured_sha": head, "start_sha": START_SHA,
               "measured_sha_equals_start": head == START_SHA,
               "sha_binding": "every subprocess was launched with "
                              "--expect-sha=measured_sha and its reported sha "
                              "was required to equal measured_sha",
               "entry": entry, "noop_r2": noop,
               "grad_attribution": grad, "candidates": cands,
               "tests": tests, "raw_evidence": evidence,
               "claimed_band_pct": list(CLAIMED_CEILING_PCT),
               "entry_noise_pct": list(NOISE_PCT),
               "ceiling_verdict": noop["verdict"]}
    Path(VERIFY_OUT).parent.mkdir(parents=True, exist_ok=True)
    Path(VERIFY_OUT).write_text(json.dumps(payload, indent=1, default=str))
    print(f"[verify] evidence -> {VERIFY_OUT}")
    if tests["status"] != "PASS":
        print(f"VERIFY_PARTIAL: correctness matrix status={tests['status']}; "
              f"the ceiling/grad/candidate checks all completed and their "
              f"evidence is in {VERIFY_OUT}")
        return 2
    print("VERIFY_OK")
    return 0


# --------------------------------------------------------------------------
# benchmark: the original entry plus the same-closure event columns
# --------------------------------------------------------------------------
def cmd_benchmark(args):
    info = require_gcu4()
    check_scope_env()
    out = Path(BENCH_OUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    fh = open(out, "a")
    head = freeze_run_sha()
    _emit(fh, "META", {"script": "agent-results/profilegla-0007_check.py",
                       "mode": "benchmark", "sha": head, "head": head,
                       "measured_sha": head,
                       "baseline_sha": START_SHA,
                       "sha_note": "sha/head/measured_sha are the frozen "
                                   "commit this run measured; baseline_sha is "
                                   "the source baseline it must equal, not the "
                                   "origin of this raw",
                       "device": info, "fixed": FIXED, "rounds": ROUNDS,
                       "samples": SAMPLES,
                       "entry": "benchmark/test_chunk_gla_benchmark.py",
                       "entry_protocol": "do_bench(warmup=10,rep=20,median), "
                                         "one sample per call",
                       "columns": [c[0] for c in CANDIDATES],
                       "protocol": "device Events; per column one warm subprocess,"
                                   " 3 rounds x 5 synchronized samples; raw "
                                   "samples kept; do_bench rows are separate",
                       "py_sha256": _sha256(Path(__file__)),
                       "side_sha256": _sha256(SIDE) if SIDE.is_file() else None,
                       "python": sys.version.split()[0]})
    # The original benchmark entry, unchanged.  It is the 36-cell matrix the
    # scheduler runs on its own (~50 min), and the archived copy is a
    # concatenation of several rounds from several workspaces with no SHA in
    # its META -- so it cannot serve as this round's provenance.  Three modes,
    # all explicit:
    #   auto (default): reuse the archive only if a META line names this SHA;
    #                   otherwise measure the entry live, here.
    #   live: always measure it now.
    #   skip: do not touch it; the entry column then comes from --entry (same
    #         entry, same do_bench protocol) and the report says so.
    raw = RAW / "gla008_ab_full.jsonl"
    meta = RAW / "gla008_ab_full.jsonl.meta.jsonl"
    mode = args.original
    origin = {"mode": mode, "ran": False}
    archive_metas = []
    if raw.is_file() and meta.is_file():
        archive_metas = [json.loads(x) for x in meta.read_text().splitlines()
                         if x.strip()]
    archive_shas = sorted({str(m.get("sha")) for m in archive_metas})
    if mode != "skip" and raw.is_file() and meta.is_file():
        # Reuse is allowed only when a META line names *this measured commit*.
        # The archived file is a concatenation of several rounds from several
        # workspaces whose META lines carry sha=null; adopting it here would
        # present historical numbers as this run's provenance, so it is not
        # reused and the fact is recorded rather than papered over.
        mine = [m for m in archive_metas if m.get("sha") == head]
        if mine and mode == "auto":
            origin = {"mode": mode, "ran": False, "reused_committed_raw": True,
                      "raw_sha256": _sha256(raw),
                      "rows": len(raw.read_text().splitlines()),
                      "origin_sha": mine[-1].get("sha"),
                      "meta": mine[-1]}
            print(f"[benchmark] original entry reused: {origin['rows']} rows, "
                  f"sha256 {origin['raw_sha256'][:16]}..., META sha "
                  f"{head[:7]} (matches the measured commit)")
        elif mode == "auto":
            origin["archive_not_reusable"] = {
                "raw_sha256": _sha256(raw),
                "rows": len(raw.read_text().splitlines()),
                "meta_rows": len(archive_metas),
                "meta_shas": archive_shas,
                "reason": "no META line names the measured commit; the archive "
                          "concatenates several workspaces/rounds and cannot be "
                          "this run's provenance"}
            print(f"[benchmark] archived A/B raw NOT reused: its "
                  f"{len(archive_metas)} META line(s) name sha={archive_shas}, "
                  f"not the measured {head[:7]}")
    if not origin.get("reused_committed_raw") and not origin.get("ran"):
        if mode == "skip":
            origin = {"mode": mode, "ran": False, "skipped_by_request": True,
                      "note": "the original entry column is taken from "
                              "profilegla-0007_side.py --entry (same entry, "
                              "same do_bench(warmup=10,rep=20,median) "
                              "protocol, one sample per call, 3 repeats); the "
                              "full 36-cell matrix stays with the scheduler"}
            print(f"[benchmark] original entry skipped by request; the entry "
                  f"column comes from --entry")
        else:
            if not origin.get("archive_not_reusable"):
                print("[benchmark] archived A/B raw is absent; the entry is "
                      "measured live instead of being cited")
            r = _run([PY, "agent-results/scripts/gla007_dtype_ab.py"],
                     env=_clean_env(), timeout=21600)
            tail = [x for x in r["stdout"].splitlines()
                    if x.startswith("GLA007_BENCHMARK")]
            origin = {"mode": mode, "ran": True, "rc": r["rc"],
                      "wall_s": r["wall_s"],
                      "tail": tail[-1] if tail else None,
                      "raw_sha256": _sha256(raw) if raw.is_file() else None,
                      "stdout_tail": r["stdout"][-2500:]}
            print(f"[benchmark] original entry rc={r['rc']} "
                  f"wall={r['wall_s']}s {tail[-1] if tail else ''}")
            if r["rc"] != 0:
                raise SystemExit(f"FAIL: the original benchmark entry failed "
                                 f"rc={r['rc']}\n{r['stdout'][-3000:]}"
                                 f"{r['stderr'][-1500:]}")
    _emit(fh, "ORIGINAL_ENTRY", origin)

    rows = check_candidates(fh)
    _emit(fh, "CANDIDATES", rows)
    _emit(fh, "RESULT", {"original_entry": origin,
                         "fastest_valid": rows["fastest_valid"],
                         "gain_pct": rows["gain_pct"],
                         "above_noise": rows["above_noise"],
                         "reproducible_winner": rows["reproducible_winner"],
                         "winner_A": rows["winner_A"],
                         "winner_B": rows["winner_B"],
                         "gains_vs_default_pct": rows["gains_vs_default_pct"],
                         "per_column": {k: {"median_ms": v["median_ms"],
                                            "passA_median_ms":
                                                v["passA_median_ms"],
                                            "passB_median_ms":
                                                v["passB_median_ms"],
                                            "launches": v["launches"],
                                            "bitwise_equal_to_default":
                                                v["bitwise_equal_to_default"]}
                                        for k, v in rows["results"].items()}})
    fh.close()
    print(f"[benchmark] evidence -> {out}")
    print("BENCHMARK_OK")
    return 0


# --------------------------------------------------------------------------
# selftest: the SHA binding and the numeric gates, on CPU, with no device
# --------------------------------------------------------------------------
def cmd_selftest():
    """Prove the checker rejects what it claims to reject.

    No GCU, no torch, no pytest: every device-side helper is replaced by a mock
    that returns rows shaped exactly like the harness emits.  Positives replay
    the archived failure 20261202T175625Z-53bd1c1d (measured HEAD f1c4fae,
    baseline 825342b) and must pass; negatives (a subprocess on the baseline,
    an unrelated SHA, an empty or partial comparison, a partial census, a
    zero-median arm) must fail with a specific message.
    """
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="pgla7-selftest-"))
    repo = tmp / "tree"
    repo.mkdir()
    saved = (START_SHA, _FROZEN["sha"], CPU, VERIFY_OUT, BENCH_OUT)

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args],
                              capture_output=True, text=True, check=False)

    def need(*args):
        got = git(*args)
        if got.returncode != 0:
            raise SystemExit(f"SELFTEST_FAIL: git {args}: {got.stderr}")
        return got.stdout.strip()

    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), str(detail)))
        print(f"SELFTEST {'PASS' if ok else 'FAIL'}  {name}"
              + (f"  [{str(detail)[:150]}]" if detail else ""))

    def expect_fail(label, value, needle):
        if isinstance(value, SystemExit):
            check(label, needle in str(value),
                  str(value).splitlines()[0][:150])
        else:
            check(label, False, "did not fail")

    try:
        need("init", "-q")
        need("config", "user.email", "selftest@example.invalid")
        need("config", "user.name", "selftest")
        (repo / "src").mkdir()
        (repo / "src/code.py").write_text("V = 1\n")
        (repo / "tests").mkdir()
        (repo / "tests/t.py").write_text("# t\n")
        need("add", "-A")
        need("commit", "-q", "-m", "baseline")
        base = need("rev-parse", "HEAD")
        (repo / "agent-results").mkdir()
        (repo / "agent-results/note.md").write_text("round\n")
        need("add", "-A")
        need("commit", "-q", "-m", "round artifact")
        head = need("rev-parse", "HEAD")

        globals()["ROOT"] = repo
        globals()["CPU"] = f"0-{max(0, (os.cpu_count() or 1) - 1)}"
        globals()["START_SHA"] = base
        _FROZEN["sha"] = None

        # -- freeze semantics --------------------------------------------
        try:
            run_sha()
            check("run_sha before freeze fails closed", False)
        except SystemExit as exc:
            check("run_sha before freeze fails closed", "not frozen" in str(exc),
                  str(exc)[:100])
        check("freeze_run_sha returns git HEAD", freeze_run_sha() == head, head[:12])

        def tree_row(sha, head_equals=True):
            return {"kind": "TREE", "sha": sha, "head_equals_expect": head_equals,
                    "expect_sha": sha, "ancestor": True, "code_diff": "empty",
                    "chunk_gla_sha256": "0" * 64, "chunk_h_sha256": "1" * 64,
                    "utils_sha256": "2" * 64, "device": HOST_DEVICE_INDEX,
                    "pci": EXPECTED_PCI}

        def sample_row(sha, compare=None, finite=True):
            if compare is None:
                compare = {g: {"rel_rms": 0.0, "allclose_bf16": True}
                           for g in LEAF_GRADS}
            return {"kind": "SUMMARY", "mode": "screen", "sha": sha,
                    "device": HOST_DEVICE_INDEX, "pci": EXPECTED_PCI,
                    "flags": {}, "samples_ms": [580.0 + i * 0.1 for i in range(15)],
                    "median_ms": 580.0, "launches": 17, "compare": compare,
                    "finite": finite, "input_seed": 20261202}

        flags_of = dict(CANDIDATES)

        def make_side(sha, compare_map=None, tree_sha=None):
            def side_call(*args, **kw):
                if args[0] == "--write-reference":
                    path = Path(args[2])
                    path.write_bytes(b"mock reference")
                    row = {"sha": sha, "input_seed": SCREEN_SEED, "gradients": LEAF_GRADS,
                           "reference_sha256": _sha256(path)}
                    return [tree_row(tree_sha or sha), row], {"rc": 0, "stdout": "", "stderr": ""}
                name = args[1] if len(args) > 1 else "default"
                row = sample_row(sha, compare=(compare_map or {}).get(name))
                row["flags"] = dict(flags_of.get(name, {}))
                return [tree_row(tree_sha or sha), row], {
                    "rc": 0, "stdout": "", "stderr": "", "wall_s": 1.0,
                    "cmd": list(args)}
            return side_call

        real_side = side_call

        def run_candidates(sha, compare_map=None, tree_sha=None):
            globals()["side_call"] = make_side(sha, compare_map, tree_sha)
            try:
                return check_candidates(None)
            except SystemExit as exc:
                return exc

        # -- the archived failure, replayed ------------------------------
        res = run_candidates(head)
        check("archived failure replay: HEAD-descendant candidate passes",
              not isinstance(res, SystemExit),
              res if isinstance(res, SystemExit)
              else f"fastest={res['fastest_valid']}")
        check("both passes ran on the frozen commit",
              not isinstance(res, SystemExit)
              and res["results"]["default"]["launches"] == 17)

        # -- different-SHA negatives -------------------------------------
        expect_fail("candidate on the baseline SHA is rejected",
                    run_candidates(base), "not the commit this process froze")
        expect_fail("candidate on an unrelated SHA is rejected",
                    run_candidates("0" * 40), "not the commit this process froze")
        expect_fail("TREE row on a different SHA is rejected",
                    run_candidates(head, tree_sha=base),
                    "not the commit this process froze")

        # -- numeric-gate negatives --------------------------------------
        expect_fail("empty compare{} cannot pass",
                    run_candidates(head, {"default": {}}),
                    "no numeric comparison")
        partial = {g: {"rel_rms": 0.0, "allclose_bf16": True}
                   for g in ("dq", "dk", "dv")}
        expect_fail("compare missing dg cannot pass",
                    run_candidates(head, {"default": partial}),
                    "no numeric comparison")
        wrong = {g: {"rel_rms": 0.0, "allclose_bf16": True} for g in LEAF_GRADS}
        wrong["dk"] = {"rel_rms": 0.4, "allclose_bf16": False}
        expect_fail("a numerically wrong candidate is rejected",
                    run_candidates(head, {"default": wrong}), "numerically wrong")

        # -- census / summary negatives -----------------------------------
        freeze_run_sha()
        official = {"real_samples": [580.0] * (ROUNDS * SAMPLES),
                    "noop_samples": [575.0] * (ROUNDS * SAMPLES),
                    "round_ceiling_pct": [0.5, 0.6, 0.7],
                    "sign_consistent_across_rounds": True}
        arm = {k: dict(official, ceiling_pct=0.9, real_median_ms=580.0,
                       noop_median_ms=575.0) for k in ARM_NAMES}
        good = [tree_row(head),
                {"kind": "CENSUS",
                 "launches_per_step": {k: 17 for k in ARM_NAMES},
                 "noop_feasible": {}, "skipped_per_step": {}},
                {"kind": "SAMPLE", "arm": "noop", "skipped": 136,
                 "skipped_per_call": 17.0},
                {"kind": "SUMMARY", "arms": arm}]

        def run_noop(rows):
            globals()["side_call"] = lambda *a, **k: (
                rows, {"rc": 0, "stdout": "", "stderr": "", "wall_s": 1.0,
                       "cmd": []})
            try:
                return check_noop_ceiling(None)
            except SystemExit as exc:
                return exc

        got = run_noop(good)
        check("well-formed noop census passes", not isinstance(got, SystemExit),
              got if isinstance(got, SystemExit) else got["verdict"])
        d = json.loads(json.dumps(good))
        d[1]["launches_per_step"] = {k: {"official_accumulate": 17}
                                     for k in ARM_NAMES}
        expect_fail("dict-valued census is rejected, not a TypeError",
                    run_noop(d), "not 17")
        d = json.loads(json.dumps(good))
        d[1]["launches_per_step"] = {}
        expect_fail("empty census cannot assert 17 everywhere",
                    run_noop(d), "census is empty")
        d = json.loads(json.dumps(good))
        d[1]["launches_per_step"] = {"official_accumulate": 17}
        expect_fail("partial census cannot assert 17 everywhere",
                    run_noop(d), "not the four closures")
        d = json.loads(json.dumps(good))
        del d[3]["arms"]["official_accumulate"]
        expect_fail("missing official arm is rejected", run_noop(d),
                    "no official_accumulate")
        d = json.loads(json.dumps(good))
        d[3]["arms"]["official_accumulate"]["real_samples"] = [0.0] * (ROUNDS * SAMPLES)
        expect_fail("zero-median closure is rejected", run_noop(d),
                    "ceiling undefined")

        # -- grad-attribution negatives -----------------------------------
        def run_grad(summary):
            rows = [tree_row(head),
                    {"kind": "GRAD_O", "arm": "sum",
                     "grad_o": {"stride": [0, 0, 0, 0], "contiguous": False,
                                "storage_bytes": 8}},
                    {"kind": "GRAD_O", "arm": "dense",
                     "grad_o": {"stride": [2, 2048, 512], "contiguous": True,
                                "storage_bytes": 1 << 21}},
                    {"kind": "SUMMARY", **summary}]
            globals()["side_call"] = lambda *a, **k: (
                rows, {"rc": 0, "stdout": "", "stderr": "", "wall_s": 1.0,
                       "cmd": []})
            try:
                return check_grad_attribution(None)
            except SystemExit as exc:
                return exc

        # The measured raw has four arms (sum/dense x accumulate/fresh); the
        # fixture must model all four or the arm-set gate it is meant to pass
        # is what fails first.
        sum_ok = {"medians_ms": {"accumulate_sum": 532.17, "fresh_sum": 184.98,
                                 "accumulate_dense": 522.98, "fresh_dense": 179.54},
                  "accumulate_over_fresh": 2.877,
                  "accumulate_over_fresh_dense": 2.9,
                  "falsified": False, "do_contiguous_share_pct": 3.1}
        got = run_grad(sum_ok)
        check("well-formed grad attribution passes",
              not isinstance(got, SystemExit),
              got if isinstance(got, SystemExit) else f"x{got['ratio']}")
        expect_fail("missing summary key is rejected",
                    run_grad({"medians_ms": {}}), "lacks")
        expect_fail("zero fresh median is rejected, not ZeroDivision",
                    run_grad(dict(sum_ok,
                                  medians_ms={"accumulate_sum": 10.0,
                                              "fresh_sum": 0.0,
                                              "accumulate_dense": 9.0,
                                              "fresh_dense": 0.0},
                                  accumulate_over_fresh=0.0)), "undefined")

        # -- historical raw is labelled with its own SHA -------------------
        real_evidence, saved_raw = check_evidence, globals()["RAW"]
        rawdir = tmp / "rawdir"
        rawdir.mkdir()
        globals()["RAW"] = rawdir
        (rawdir / "gla008_ab_full.jsonl").write_text(
            json.dumps({"kind": "SAMPLE", "sha": base}) + "\n"
            + json.dumps({"kind": "META", "sha": None}) + "\n")
        ev = real_evidence(None)
        check("historical raw keeps its own SHA, not the measured one",
              ev["full_call_ab"]["origin_shas"] == [base]
              and ev["full_call_ab"]["produced_by_measured_sha"] is False,
              ev["full_call_ab"]["provenance"][:110])
        (rawdir / "gla008_ab_full.jsonl").write_text(
            json.dumps({"kind": "SAMPLE", "sha": None}) + "\n")
        ev = real_evidence(None)
        check("a raw row with no SHA is called unrecorded, not attributed",
              ev["full_call_ab"]["origin_shas"] == []
              and "unrecorded" in ev["full_call_ab"]["provenance"],
              ev["full_call_ab"]["provenance"][:110])
        globals()["RAW"] = saved_raw

        # -- cmd_verify end to end ----------------------------------------
        globals()["VERIFY_OUT"] = str(tmp / "verify.json")
        globals()["require_gcu4"] = lambda: {"device": HOST_DEVICE_INDEX,
                                             "pci": EXPECTED_PCI}
        globals()["check_scope_env"] = lambda: None
        globals()["check_tests"] = lambda: {"status": "PASS", "rc": 0}
        globals()["check_evidence"] = lambda fh: {}
        globals()["check_entry"] = lambda fh: {"entry": {}, "spread_pct": 1.0}
        globals()["_check_tree"] = lambda *a, **k: {}
        globals()["check_noop_ceiling"] = lambda fh: {"verdict": "WITHDRAW",
                                                      "official_ceiling_pct": -2.09}
        globals()["check_grad_attribution"] = lambda fh: {"ratio": 2.877}
        globals()["side_call"] = make_side(head)
        rc = cmd_verify(None)
        payload = json.loads(Path(VERIFY_OUT).read_text())
        check("cmd_verify on the measured HEAD returns 0", rc == 0, f"rc={rc}")
        check("payload records measured_sha == frozen HEAD",
              payload["measured_sha"] == head, payload["measured_sha"][:12])
        check("payload keeps the baseline separate",
              payload["start_sha"] == base
              and payload["measured_sha_equals_start"] is False)
        check("payload states the binding rule",
              "expect-sha=measured_sha" in payload["sha_binding"])
        globals()["side_call"] = make_side(base)
        try:
            cmd_verify(None)
            check("cmd_verify rejects a subprocess on the baseline", False)
        except SystemExit as exc:
            check("cmd_verify rejects a subprocess on the baseline",
                  "not the commit this process froze" in str(exc),
                  str(exc)[:110])

        # -- benchmark META provenance ------------------------------------
        globals()["BENCH_OUT"] = str(tmp / "paired.jsonl")
        globals()["check_candidates"] = lambda fh: {
            "fastest_valid": "default", "gain_pct": 0.0, "above_noise": False,
            "reproducible_winner": True, "winner_A": "default",
            "winner_B": "default", "gains_vs_default_pct": {"A": 0.0, "B": 0.0},
            "results": {"default": {"median_ms": 580.0, "passA_median_ms": 580.0,
                                    "passB_median_ms": 581.0, "launches": 17,
                                    "bitwise_equal_to_default": None}}}
        cmd_benchmark(argparse.Namespace(original="skip"))
        meta = json.loads(Path(BENCH_OUT).read_text().splitlines()[0])
        check("benchmark META sha is the measured commit, not the baseline",
              meta["sha"] == head and meta["baseline_sha"] == base,
              f"sha={meta['sha'][:12]} baseline={meta['baseline_sha'][:12]}")
        check("benchmark META says which is which",
              "baseline_sha is the source baseline" in meta["sha_note"])

        bad = [c for c in checks if not c[1]]
        print(f"SELFTEST {'OK' if not bad else 'FAILED'}: "
              f"{len(checks) - len(bad)}/{len(checks)} checks passed")
        return 0 if not bad else 1
    finally:
        globals()["START_SHA"], globals()["CPU"] = saved[0], saved[2]
        globals()["VERIFY_OUT"], globals()["BENCH_OUT"] = saved[3], saved[4]
        globals()["ROOT"] = Path(__file__).resolve().parents[1]
        globals()["side_call"] = real_side
        _FROZEN["sha"] = saved[1]
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--selftest", action="store_true",
                    help="CPU/mocked checks of the SHA binding and the numeric "
                         "gates; touches no GCU and runs no pytest")
    ap.add_argument("--original", choices=("auto", "live", "skip"),
                    default="auto",
                    help="how --benchmark treats the original 36-cell entry")
    args = ap.parse_args()
    if sum((args.verify, args.benchmark, args.selftest)) > 1:
        raise SystemExit("FAIL: choose one of --verify / --benchmark / --selftest")
    if args.selftest:
        return cmd_selftest()
    if args.verify:
        return cmd_verify(args)
    if args.benchmark:
        return cmd_benchmark(args)
    ap.error("one of --verify / --benchmark / --selftest is required")


if __name__ == "__main__":
    sys.exit(main())
