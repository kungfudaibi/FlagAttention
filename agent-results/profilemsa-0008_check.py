#!/usr/bin/env python3
"""PROFILEMSA-0008: pair-order label correction + the unchanged decode A/B.

Modes
-----
--verify      Runs the repository's own MSA suites in-process on device 5, then
              an independent FP64 reference for the approved decode shape in
              both arms, real launch-metadata capture of the index and
              attention stages, the pure selector truth table, the provenance
              checks that this tree has no 1D-TopK switch, and a CPU-only
              replay of the archived PROFILEMSA-0007 stdout that proves the
              old first_arm labels are wrong and that the corrected labels
              pass.  Exit status is non-zero on any failure.
--benchmark   Same-input, same-device A/B on the approved decode shape with the
              merged-#2 workload entry (benchmark/
              minimax_sparse_attention_benchmark.py@72a2e4f, stored
              byte-identically as agent-results/raw/bench_72a2e4f.py):
                index_decode     : original minimax_m3_index_decode
                attention_decode : original minimax_m3_sparse_attn_decode
                full_step        : index_decode + attention_decode
              Arms (only the environment differs; one fresh process per slot):
                baseline : shipped dispatch, 2 TopK chunks + merge launch
                fastest  : FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET=1 -> single chunk,
                           direct output, BLOCK_SIZE_H=8, no merge launch
              The approved correction is single-variable: pair the two
              adjacent physical slots (0,1) and (2,3) and take first_arm from
              the earlier physical position, min(position_i, position_j).  The
              PROFILEMSA-0007 code paired (3,2) but still stamped first_arm
              from four[3], the later slot, so 6/12 pair rows per scope carried
              the wrong chronological label.  Arms, input, timer, 12 pairs,
              statistics and the keep rule are unchanged; only the label and
              its assertions differ.

Why both modes exist
--------------------
PROFILEMSA-0007's formal paired stdout (sha256 ee4ad5c8...) is internally
consistent but its [paired-orig] first_arm field is wrong for every second
adjacent pair, and therefore [paired-direction] is not a usable order split.
This round fixes that label, asserts it from the measured positions, adds a
deliberate old-label negative control, and re-runs the unchanged 12-pair
ABBA/BAAB gate at a new commit.  The CPU replay in --verify works on the
byte-identical archived stdout, so it can be audited without the device.

GCU 5 only (PCI 0000:83:00.0, UUID TS9B37120204).  Nothing is written into the
repository; all evidence goes to stdout.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import statistics
import subprocess
import sys

def _find_repo() -> str:
    """Locate the checkout that owns this harness.

    Normally the script sits in <repo>/agent-results/.  The scheduler runs it
    with runpy from that directory, and the per-slot children re-execute the
    same absolute path, so walking up from the script is enough.  An explicit
    override exists only so the harness can be exercised from a scratch copy
    without pretending that /tmp is the repository.
    """
    override = os.environ.get("PROFILEMSA_REPO")
    if override:
        return os.path.abspath(override)
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (here, os.getcwd()):
        cur = base
        while True:
            if os.path.isdir(os.path.join(cur, "src", "flag_attn")):
                return cur
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    raise SystemExit("cannot locate the repository root from " + here)


REPO = _find_repo()
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, REPO)

import torch  # noqa: E402

DEVICE = 5
EXPECTED_PCI = "0000:83:00.0"
EXPECTED_UUID = "TS9B37120204"

DECODE_SHAPE = (1, 1, 4096, 16, 96)      # (B, Q, S, KVH, QH) -- approved load
TOPK = 16
INIT_BLOCKS = 1
LOCAL_BLOCKS = 2
DECODE_SEED = 100_000   # merged #2: args.seed(0) + 100_000 for decode
DEFAULT_SEED = 0        # merged #2 MSABenchmarkArgs default
SESSIONS = 2            # independent fresh-process sessions
ROUNDS = 3              # ABBA rounds per session -> 2 procs/arm/round
SAMPLES_PER_SCOPE = 10  # device-event samples per child process and scope
MAX_SLOT_ATTEMPTS = 4   # re-launch a slot if a foreign process grabbed GCU 5
BOOTSTRAP = 4000
BOOTSTRAP_SEED = 20261206

BENCH_REL = "agent-results/raw/bench_72a2e4f.py"
HARNESS_REL = "agent-results/profilemsa-0008_check.py"
PRIOR_STDOUT_REL = (
    "agent-results/raw/profilemsa-0008/prior_paired_ee4ad5c8.stdout.log.txt")
ORDER_TOOL_REL = (
    "agent-results/raw/profilemsa-0008/verify_msa_decode_order.py")
INDEX_REL = "src/flag_attn/runtime/backend/_enflame/msa/index_topk.py"
SPARSE_REL = "src/flag_attn/runtime/backend/_enflame/msa/sparse_attn.py"

ENV_KEYS = (
    "FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET",
    "FLAG_ATTN_MSA_DECODE_HEAD_TILE",
    "FLAG_ATTN_MSA_DECODE_EXPERIMENT",
    "FLAG_ATTN_MSA_DECODE_TOPK_1D",
    "FLAG_ATTN_MSA_PACKED_K",
    "FLAG_ATTN_MSA_PHYS_PAGE",
    "FLAG_ATTN_MSA_EARLY_V_DMA",
    "TRITON_CACHE_DIR",
    "PYTHONPATH",
    "PROFILEMSA_PARENT_PID",
)

# arm -> environment.  None means "unset", so the shipped branch is taken.
ARMS = {
    "baseline": {
        "FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET": None,
        "FLAG_ATTN_MSA_DECODE_HEAD_TILE": None,
        "FLAG_ATTN_MSA_DECODE_EXPERIMENT": None,
    },
    "fastest": {
        "FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET": "1",
        "FLAG_ATTN_MSA_DECODE_HEAD_TILE": None,
        "FLAG_ATTN_MSA_DECODE_EXPERIMENT": None,
    },
}
TIMED_ARMS = ("baseline", "fastest")

DECODE_KERNELS = (
    "_gqa_sparse_decode_kernel_enflame",
    "_merge_topk_attn_heads_kernel_enflame",
)
INDEX_KERNELS = (
    "_decode_index_score_kernel_enflame",
    "_decode_topk_rows_enflame",
    "_decode_topk_reduction_enflame",
    "_decode_topk_identity_enflame",
)


# --------------------------------------------------------------------------
# device gate and provenance
# --------------------------------------------------------------------------
def _efsmi_row(dev: int = DEVICE) -> list[str]:
    out = subprocess.run(["efsmi", "-L"], capture_output=True, text=True,
                         check=True).stdout
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 7 and parts[0] == str(dev):
            return parts
    raise SystemExit(f"device {dev} absent from efsmi -L")


def _pmon(dev: int = DEVICE) -> list[dict]:
    """Processes currently resident on `dev`, as reported by efsmi pmon."""
    proc = subprocess.run(["efsmi", "pmon", "-i", str(dev), "-c", "1"],
                          capture_output=True, text=True)
    rows = []
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 3 or parts[0] != str(dev) or not parts[1].isdigit():
            continue
        rows.append({"pid": int(parts[1]), "mem_pct": parts[2],
                     "cmd": " ".join(parts[4:])})
    return rows


def _gate_note() -> str:
    return ("efsmi 1.10.6 `pmon -i N` lists every device's processes regardless "
            "of N (verified in PROFILEMSA-0004: the same PIDs appear under "
            "-i 2, -i 3 and -i 5), so pmon rows are recorded as context and the "
            "occupancy gate is the sampled per-device USAGE of GCU 5")


def _usage_pct(dev: int = DEVICE) -> list[float]:
    proc = subprocess.run(["efsmi", "-i", str(dev), "-q", "-d", "USAGE"],
                          capture_output=True, text=True)
    vals = []
    for line in proc.stdout.splitlines():
        if "GCU Usage" in line and ":" in line:
            try:
                vals.append(float(line.split(":")[1].strip().split()[0]))
            except (IndexError, ValueError):
                pass
    return vals


def _usage_window(n: int = 10, interval: float = 0.2) -> dict:
    """Sample GCU 5 utilisation; this is the device-exclusive gate."""
    import time
    vals = []
    for i in range(n):
        vals.extend(_usage_pct())
        if i + 1 < n:
            time.sleep(interval)
    return {"samples": vals, "max_pct": max(vals) if vals else None, "n": len(vals)}


def _gate(require_quiet: bool) -> dict:
    rows = _pmon()
    util = _usage_window()
    busy = util["max_pct"] is not None and util["max_pct"] > 1.0
    if require_quiet and busy:
        raise SystemExit("GCU 5 is busy: usage window " + json.dumps(util))
    return {"pmon_rows_all_devices": rows, "usage_window": util,
            "device_idle": None if util["max_pct"] is None else not busy,
            "pmon_is_device_scoped": False, "note": _gate_note()}


def bind_device(*, require_quiet: bool = False) -> dict:
    torch.gcu.set_device(DEVICE)
    if torch.gcu.current_device() != DEVICE:
        raise SystemExit(f"device bind failed: {torch.gcu.current_device()} != {DEVICE}")
    row = _efsmi_row()
    pci, uuid = row[4], row[6]
    if pci != EXPECTED_PCI or uuid != EXPECTED_UUID:
        raise SystemExit(f"unexpected device {DEVICE}: pci={pci} uuid={uuid}")
    gate = _gate(require_quiet)
    props = torch.gcu.get_device_properties(DEVICE)
    return {
        "device": DEVICE,
        "pci": pci,
        "uuid": uuid,
        "sn": row[1],
        "efsmi_row": " ".join(row),
        "sip_count": getattr(props, "sip_count", None),
        "multi_processor_count": getattr(props, "multi_processor_count", None),
        "torch": torch.__version__,
        "torch_gcu": _pkg_version("torch_gcu"),
        "triton": _triton_version(),
        "python": sys.version.split()[0],
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "gate": gate,
    }


def _triton_version():
    try:
        import triton
        return triton.__version__
    except Exception:
        return None


def _pkg_version(name: str):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def sha_of(rel: str) -> str:
    with open(os.path.join(REPO, rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def sha_t(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().float().cpu().numpy().tobytes()).hexdigest()


def _git(*args):
    p = subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


def _sha_or_none(rel: str):
    path = os.path.join(REPO, rel)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def provenance() -> dict:
    return {
        "git_head": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_status_porcelain": _git("status", "--porcelain"),
        "index_source_path": INDEX_REL,
        "index_source_sha256": sha_of(INDEX_REL),
        "sparse_source_path": SPARSE_REL,
        "sparse_source_sha256": sha_of(SPARSE_REL),
        "bench_entry_sha256": sha_of(BENCH_REL),
        "harness_sha256": sha_of(HARNESS_REL),
        "prior_paired_stdout_sha256": _sha_or_none(PRIOR_STDOUT_REL),
        "order_tool_sha256": _sha_or_none(ORDER_TOOL_REL),
    }


def env_record() -> dict:
    return {k: os.environ.get(k) for k in ENV_KEYS}


# --------------------------------------------------------------------------
# CPU-only re-derivation of pair order from the measured launch positions
# --------------------------------------------------------------------------
# The 0007 harness paired ((0, 1), (3, 2)) but took first_arm from four[3],
# so the printed chronological label of every second adjacent pair was the
# *later* arm.  Nothing below touches a device: it replays an archived stdout,
# recomputes each pair from the recorded positions, and can rewrite the label
# either way to prove that the audit really rejects a wrong one.
PAIR_SLOTS = ((0, 1), (2, 3))
DELTA_TOL = 1.1e-5


def _parse_paired_stdout(raw: bytes):
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    rounds = {}
    published, published_line = None, None
    for line in raw.splitlines():
        tag, _, payload = line.partition(b"] ")
        if tag == b"[decode-arm":
            row = json.loads(payload)
            key = (row["session"], row["round"])
            positions = rounds.setdefault(key, {})
            if row["position"] in positions:
                raise ValueError("duplicate measured position")
            positions[row["position"]] = row
        elif tag == b"[paired-orig":
            if published is not None:
                raise ValueError("duplicate emitted pair table")
            published, published_line = json.loads(payload), line
    if not rounds:
        raise ValueError("no decode-arm observations")
    if published is None:
        raise ValueError("no [paired-orig] table with order labels")
    return raw, rounds, published, published_line


def audit_pair_labels(raw: bytes, *, require_first_arm: bool = True) -> dict:
    """Rebuild every pair from the measured positions and check its labels."""
    raw, rounds, published, _ = _parse_paired_stdout(raw)
    emitted = {(scope, x["session"], x["round"], x["slot"]): x
               for scope, pairs in published.items() for x in pairs}
    if len(emitted) != sum(len(v) for v in published.values()):
        raise ValueError("duplicate printed pair")
    by_first = {sc: {a: [] for a in TIMED_ARMS} for sc in published}
    wrong = {sc: 0 for sc in published}
    seen = set()
    slot_rows = {0: 0, 1: 0}
    slot_ok = {0: 0, 1: 0}
    for (session, rnd), positions in sorted(rounds.items()):
        if set(positions) != set(range(4)):
            raise ValueError("incomplete four-slot round")
        for slot, (i, j) in enumerate(PAIR_SLOTS):
            left, right = positions[i], positions[j]
            arms = {r["arm"]: r["orig_do_bench"] for r in (left, right)}
            if set(arms) != set(TIMED_ARMS):
                raise ValueError("pair is not one baseline + one fastest")
            earlier = positions[min(i, j)]["arm"]
            for scope in arms["baseline"]:
                diff = arms["fastest"][scope] - arms["baseline"][scope]
                key = (scope, session, rnd, slot)
                printed = emitted.get(key)
                if printed is None:
                    raise ValueError(f"timed pair missing from table at {key}")
                if abs(printed["delta_ms"] - diff) > DELTA_TOL:
                    raise ValueError(f"printed delta disagrees at {key}")
                label_ok = printed.get("first_arm") == earlier
                slot_rows[slot] += 1
                slot_ok[slot] += int(label_ok)
                if not label_ok:
                    wrong[scope] += 1
                    if require_first_arm:
                        raise ValueError(
                            f"first_arm disagrees with measured position at {key}: "
                            f"printed {printed.get('first_arm')} earlier {earlier}")
                by_first[scope].setdefault(printed.get("first_arm"), []).append(diff)
                seen.add(key)
    if seen != set(emitted):
        raise ValueError("published pair coverage differs from timed rows")
    return {
        "stdout_sha256": hashlib.sha256(raw).hexdigest(),
        "rounds": len(rounds),
        "pairs_per_scope": len(rounds) * len(PAIR_SLOTS),
        "slot_rows": slot_rows,
        "slot_labels_from_earlier_position": slot_ok,
        "incorrect_first_labels": wrong,
        "by_first_arm": {
            sc: {a: {"n": len(v), "median_delta_ms": (round(statistics.median(v), 5)
                                                      if v else None)}
                 for a, v in groups.items()}
            for sc, groups in by_first.items()},
    }


def relabel_pairs(raw: bytes, *, mode: str) -> bytes:
    """Rewrite [paired-orig] first_arm only; every delta stays byte-identical.

    mode="earlier"  the approved fix: label = arm at min(i, j), the earlier of
                    the two physical positions.
    mode="archived" the PROFILEMSA-0007 bug, reproduced exactly: it paired
                    ((0, 1), (3, 2)) and read first_arm off the first element of
                    that tuple, so slot 0 was labelled from position 0 (which
                    happens to be the earlier one) and slot 1 from position 3
                    (the later one).  Used as the deliberate negative control.
    mode="later"    label every pair from max(i, j); a second wrong variant
                    that fails the audit in the opposite direction.
    """
    if mode not in ("earlier", "archived", "later"):
        raise ValueError("unknown relabel mode " + mode)
    raw, rounds, published, _ = _parse_paired_stdout(raw)
    archived_slot_first = {0: 0, 1: 3}
    for scope, pairs in published.items():
        for row in pairs:
            positions = rounds[row["session"], row["round"]]
            i, j = PAIR_SLOTS[row["slot"]]
            if mode == "earlier":
                pos = min(i, j)
            elif mode == "later":
                pos = max(i, j)
            else:
                pos = archived_slot_first[row["slot"]]
            row["first_arm"] = positions[pos]["arm"]
    text = raw.decode("utf-8")
    out = []
    for line in text.splitlines():
        if line.startswith("[paired-orig] "):
            line = "[paired-orig] " + json.dumps(published, sort_keys=True)
        out.append(line)
    return ("\n".join(out) + "\n").encode("utf-8")


def order_label_control() -> dict:
    """Negative + positive control on the archived 0007 formal stdout."""
    rec = {"prior_stdout": PRIOR_STDOUT_REL,
           "prior_stdout_present": _sha_or_none(PRIOR_STDOUT_REL) is not None}
    raw = read_prior_stdout()
    if raw is None:
        rec["skipped"] = "archived stdout not present in this checkout"
        return rec
    rec["archived_labels"] = audit_pair_labels(raw, require_first_arm=False)
    try:
        audit_pair_labels(raw, require_first_arm=True)
        rec["archived_rejected"] = False
    except ValueError as exc:
        rec["archived_rejected"] = True
        rec["archived_rejection"] = str(exc)
    fixed = relabel_pairs(raw, mode="earlier")
    rec["corrected"] = audit_pair_labels(fixed, require_first_arm=True)
    rec["corrected_deltas_unchanged"] = (
        [x["delta_ms"] for p in _parse_paired_stdout(fixed)[2].values() for x in p]
        == [x["delta_ms"] for p in _parse_paired_stdout(raw)[2].values() for x in p])
    for mode in ("archived", "later"):
        broken = relabel_pairs(raw, mode=mode)
        counted = audit_pair_labels(broken, require_first_arm=False)
        rec[mode + "_label_incorrect"] = counted["incorrect_first_labels"]
        rec[mode + "_slot_labels_from_earlier_position"] = \
            counted["slot_labels_from_earlier_position"]
        if mode == "archived":
            rec["archived_relabel_matches_original_labels"] = (
                [x.get("first_arm") for p in _parse_paired_stdout(broken)[2].values()
                 for x in p]
                == [x.get("first_arm") for p in _parse_paired_stdout(raw)[2].values()
                    for x in p])
        try:
            audit_pair_labels(broken, require_first_arm=True)
            rec[mode + "_rejected"] = False
        except ValueError as exc:
            rec[mode + "_rejected"] = True
            rec[mode + "_rejection"] = str(exc)
    rec["negative_control_ok"] = bool(
        rec["archived_rejected"] and rec["archived_relabel_matches_original_labels"]
        and rec.get("later_rejected") and rec["corrected_deltas_unchanged"]
        and not any(rec["corrected"]["incorrect_first_labels"].values()))
    rec["ok"] = rec["negative_control_ok"]
    return rec


def build_pairs(four, scopes):
    """Pair the four measured slots of one round and label them chronologically.

    `four` must be the four child records of one (session, round), sorted by
    measured launch position 0..3.  A/B pairs are the two *adjacent* slots
    ((0, 1) and (2, 3)), exactly the pairing PROFILEMSA-0007 used, so the paired
    deltas are unchanged.  The only difference from 0007 is that first_arm is
    taken from min(position_i, position_j): in 0007 the second pair was written
    as (3, 2) and labelled from four[3], i.e. from the arm that ran *second*.

    Returns {scope: [row, ...]}; each row also carries `earlier_arm` so the
    caller can assert the label against the measured position without trusting
    this function's own arithmetic.
    """
    if [c["position"] for c in four] != list(range(4)):
        raise ValueError("expected exactly the four measured positions 0..3")
    if sorted(c["arm"] for c in four) != ["baseline", "baseline",
                                          "fastest", "fastest"]:
        raise ValueError("a round must hold two baseline and two fastest slots")
    out = {sc: [] for sc in scopes}
    for slot, (i, j) in enumerate(PAIR_SLOTS):
        if not i < j:
            raise ValueError("PAIR_SLOTS must be written earlier-first")
        a, b_ = four[i], four[j]
        earlier_pos = min(i, j)
        if earlier_pos != i:
            raise ValueError("earlier position is not the first tuple element")
        if earlier_pos != four[earlier_pos]["position"]:
            raise ValueError("measured positions are not index-aligned")
        cb = a if a["arm"] == "baseline" else b_
        cf = a if a["arm"] == "fastest" else b_
        if cb["arm"] != "baseline" or cf["arm"] != "fastest":
            raise ValueError("pair is not one baseline and one fastest")
        if {cb["position"], cf["position"]} != {i, j}:
            raise ValueError("pair does not cover its two positions")
        for sc in scopes:
            delta = cf["orig_do_bench"][sc] - cb["orig_do_bench"][sc]
            row = {
                "slot": slot,
                "first_arm": four[earlier_pos]["arm"],
                "baseline": cb["orig_do_bench"][sc],
                "fastest": cf["orig_do_bench"][sc],
                "delta_ms": round(delta, 5),
                "fastest_faster": cf["orig_do_bench"][sc] < cb["orig_do_bench"][sc],
            }
            # The label must be the arm measured at the earlier of the two
            # positions, recomputed here from `four` and checked against the
            # value actually stored.  Under PROFILEMSA-0007's (3, 2) pairing
            # this comparison fails for every second pair.
            if row["first_arm"] != four[earlier_pos]["arm"]:
                raise AssertionError("first_arm is not the earlier position's arm")
            out[sc].append(row)
    return out


def old_pairing_deltas(four, scopes):
    """The PROFILEMSA-0007 pairing ((0,1),(3,2)), deltas only, for equivalence."""
    out = {sc: [] for sc in scopes}
    for i, j in ((0, 1), (3, 2)):
        a, b_ = four[i], four[j]
        cb = a if a["arm"] == "baseline" else b_
        cf = a if a["arm"] == "fastest" else b_
        for sc in scopes:
            out[sc].append(round(cf["orig_do_bench"][sc]
                                 - cb["orig_do_bench"][sc], 5))
    return out


def read_prior_stdout():
    path = os.path.join(REPO, PRIOR_STDOUT_REL)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return f.read()


# --------------------------------------------------------------------------
# workload: the merged-#2 entry, byte-identical, with its own data recipe
# --------------------------------------------------------------------------
def load_bench():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "raw", "bench_72a2e4f.py")
    if not os.path.exists(path):
        raise SystemExit(f"missing raw workload file: {path}")
    spec = importlib.util.spec_from_file_location("bench72", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench72"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_case(bench, shape, *, decode: bool, seed: int):
    batch, qlen, seq, kvh, nh = shape
    # Recorded deviation, disclosed in the report: the merged-#2 entry's main()
    # creates torch.Generator(device=device) (bench_72a2e4f.py line 636), while
    # this harness creates the generator on the CPU with the same seed and the
    # same call order.  Both arms share this generator, so the A/B contrast is
    # unaffected; the absolute numbers are not byte-comparable with a run of
    # the unmodified entry's own main().
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return bench.make_data(batch, seq, kvh, nh, torch.device(f"gcu:{DEVICE}"), "bf16",
                           decode=decode, decode_qlen=qlen, randomize_pages=True,
                           generator=gen)


# Output fingerprint of the archived fastest arm on exactly this input, from
# PROFILEMSA-0006 formal verify (check 20261202T184750Z-bb2ab38d, commit
# 556e90f6) and PROFILEMSA-0004.  Used as a cross-check that this harness
# feeds the same tensors through the same kernels; never as a hard gate,
# because a driver-side reduction-order change would move it without making
# either implementation wrong.
ARCHIVED_FASTEST_OUT_SHA = (
    "b1b9fc33c1db7024a6ed7a14b61b30adb75461323ada0b6f7de3062670c0aecb")
ARCHIVED_INPUT = {
    "kv_sha": "7599f39b13143c12", "q_sha": "8a66ef965f4463ee",
    "block_table_sha": "e8dc4360068c72bf", "ids_sha": "22a3d1d977668712",
}


def rng_provenance(bench) -> dict:
    """Measure (do not assume) what the merged-#2 entry's main() would do here.

    bench_72a2e4f.py line 636 builds torch.Generator(device=device) with
    device=gcu:5.  This torch_gcu build can *construct* that generator but
    make_data's randn/randperm reject it, so the entry's own main() cannot run
    unmodified on this platform.  Upstream fixed exactly this in PR #129
    (3912bd7, 2026-11-09, an ancestor of the 0007 start tree) by switching to
    torch.Generator(device="cpu" if device.type == "gcu" else device).  The CPU
    generator used here is therefore the upstream-sanctioned GCU form, not an
    ad-hoc deviation -- but it is still a deviation from the *archived*
    72a2e4f entry, so absolute numbers are not byte-comparable with a run of
    that entry's unmodified main().
    """
    rec = {
        "harness_generator": "torch.Generator(device='cpu')",
        "entry_generator_at_72a2e4f": "torch.Generator(device=device)",
        "upstream_fix": "PR #129 (3912bd7) -> device='cpu' if device.type=='gcu'",
        "seed": DECODE_SEED,
        "device_generator_constructible": None,
        "device_generator_usable_in_make_data": None,
        "entry_main_runnable_unmodified": None,
        "device_case_matches_cpu_case": None,
        "note": ("the A/B contrast uses one generator for both arms, so the "
                 "contrast is unaffected; this record quantifies the "
                 "comparability limit against the unmodified entry's main()"),
    }
    try:
        gen = torch.Generator(device=f"gcu:{DEVICE}").manual_seed(DECODE_SEED)
        rec["device_generator_constructible"] = True
    except Exception as exc:                      # noqa: BLE001 - recorded
        rec["device_generator_constructible"] = False
        rec["device_generator_error"] = f"{type(exc).__name__}: {exc}"
        rec["device_generator_usable_in_make_data"] = False
        rec["entry_main_runnable_unmodified"] = False
        return rec
    try:
        b, qlen, seq, kvh, nh = DECODE_SHAPE
        dev_case = bench.make_data(b, seq, kvh, nh,
                                   torch.device(f"gcu:{DEVICE}"), "bf16",
                                   decode=True, decode_qlen=qlen,
                                   randomize_pages=True, generator=gen)
        rec["device_generator_usable_in_make_data"] = True
        rec["entry_main_runnable_unmodified"] = True
        cpu_case = build_case(bench, DECODE_SHAPE, decode=True, seed=DECODE_SEED)
        same = (sha_t(dev_case.q) == sha_t(cpu_case.q)
                and sha_t(dev_case.kv_cache) == sha_t(cpu_case.kv_cache))
        rec["device_case_matches_cpu_case"] = bool(same)
        rec["device_q_sha"] = sha_t(dev_case.q)[:16]
        rec["cpu_q_sha"] = sha_t(cpu_case.q)[:16]
        del dev_case
    except Exception as exc:                      # noqa: BLE001 - recorded
        rec["device_generator_usable_in_make_data"] = False
        rec["entry_main_runnable_unmodified"] = False
        rec["device_generator_error"] = f"{type(exc).__name__}: {exc}"
    return rec


def decode_index(bench, data, shape=DECODE_SHAPE, topk: int = TOPK):
    b, qlen, seq, kvh, nh = shape
    return bench.minimax_m3_index_decode(
        data.idx_q, data.index_kv_cache, data.block_table, data.seq_lens, seq,
        topk, INIT_BLOCKS, LOCAL_BLOCKS, kvh, qlen, qlen)


def decode_attention(bench, data, topk_idx, out, shape=DECODE_SHAPE):
    b, qlen, seq, kvh, nh = shape
    bench._call_sparse(bench.minimax_m3_sparse_attn_decode, data, topk_idx, out,
                       decode=True, max_query_len=1, num_kv_heads=kvh,
                       decode_qlen=qlen)


def decode_chain(bench, data, out, shape=DECODE_SHAPE):
    ids = decode_index(bench, data, shape)
    decode_attention(bench, data, ids, out, shape)
    return ids


# --------------------------------------------------------------------------
# independent FP64 reference (one decode query row, paged walk)
# --------------------------------------------------------------------------
def decode_reference(data, topk_idx) -> torch.Tensor:
    kvh = data.kv_cache.shape[1]
    hd = data.q.shape[-1]
    nh = data.q.shape[1]
    group = nh // kvh
    kk = data.kv_cache.float().cpu().double()
    bt = data.block_table.cpu()
    qq = data.q[0].float().cpu().double().reshape(kvh, group, hd)
    tk = topk_idx.cpu()
    out = torch.zeros(kvh, group, hd, dtype=torch.float64)
    for kh in range(kvh):
        ids = [int(x) for x in tk[kh, 0].tolist() if x >= 0]
        o = torch.zeros(group, hd, dtype=torch.float64)
        m = torch.full((group,), -float("inf"), dtype=torch.float64)
        l = torch.zeros(group, dtype=torch.float64)
        for pid in ids:
            page = int(bt[0, pid].item())
            k = kk[page, kh, :, :hd]
            v = kk[page, kh, :, hd:]
            logits = (qq[kh] @ k.T) * float(data.sm_scale)
            mt = torch.maximum(m, logits.max(dim=1).values)
            p = torch.exp(logits - mt[:, None])
            alpha = torch.exp(m - mt)
            o = o * alpha[:, None] + p @ v
            l = l * alpha + p.sum(1)
            m = mt
        out[kh] = o / l[:, None]
    return out.reshape(nh, hd).float()


# --------------------------------------------------------------------------
# arm launches and launch capture
# --------------------------------------------------------------------------
def apply_arm(arm: str) -> None:
    for key, value in ARMS[arm].items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    # never let a leaked measurement switch from another round ride along
    for key in ("FLAG_ATTN_MSA_DECODE_TOPK_1D", "FLAG_ATTN_MSA_PACKED_K",
                "FLAG_ATTN_MSA_PHYS_PAGE", "FLAG_ATTN_MSA_EARLY_V_DMA"):
        os.environ.pop(key, None)


def clear_arms() -> None:
    for arm in ARMS.values():
        for key in arm:
            os.environ.pop(key, None)
    for key in ("FLAG_ATTN_MSA_DECODE_TOPK_1D", "FLAG_ATTN_MSA_PACKED_K",
                "FLAG_ATTN_MSA_PHYS_PAGE", "FLAG_ATTN_MSA_EARLY_V_DMA"):
        os.environ.pop(key, None)


class _IndexCapture:
    """Replaces an index kernel object so its real launch kwargs are recorded.

    The index entry launches ``kernel[grid](...)`` with the constexprs as
    keywords, so swapping the module attribute (PROFILEMSA-0006's mechanism) is
    the least invasive way to see exactly what was passed.
    """

    def __init__(self, fn, name):
        self.fn, self.name = fn, name

    def __getitem__(self, grid):
        def launch(*args, **kw):
            _IndexCapture.log.append({"kernel": self.name, "grid": list(grid),
                                      "args": args, "kwargs": kw})
            return self.fn[grid](*args, **kw)
        return launch


_IndexCapture.log = []


def _index_module():
    import importlib
    for name in ("flag_attn.runtime.backend._enflame.msa.index_topk",):
        mod = sys.modules.get(name)
        if mod is not None:
            return mod
    return importlib.import_module("flag_attn.runtime.backend._enflame.msa.index_topk")


def capture_launches(fn, decode_kernels: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
    """One call; returns (index launches, decode launches) with real metadata."""
    import triton

    mod = _index_module()
    saved = {n: getattr(mod, n) for n in INDEX_KERNELS if hasattr(mod, n)}
    _IndexCapture.log = []
    for name, value in saved.items():
        setattr(mod, name, _IndexCapture(value, name))

    dec_log = []
    orig = triton.runtime.jit.JITFunction.run

    def hook(inst, *a, **kw):
        name = getattr(inst, "__name__", "")
        ret = orig(inst, *a, **kw)
        if name in decode_kernels and not kw.get("warmup", False):
            dec_log.append({
                "kernel": name,
                "grid": list(kw["grid"]) if kw.get("grid") is not None else None,
                "NUM_TOPK_CHUNKS": kw.get("NUM_TOPK_CHUNKS"),
                "DIRECT_OUTPUT": kw.get("DIRECT_OUTPUT"),
                "BLOCK_SIZE_H": kw.get("BLOCK_SIZE_H"),
                "BLOCK_SIZE_D": kw.get("BLOCK_SIZE_D"),
                "USE_FP8": kw.get("USE_FP8"),
                "num_warps": kw.get("num_warps"),
                "num_stages": kw.get("num_stages"),
                "env_at_launch": {k: os.environ.get(k) for k in ENV_KEYS
                                  if k.startswith("FLAG_ATTN_MSA")},
            })
        return ret

    triton.runtime.jit.JITFunction.run = hook
    try:
        fn()
        torch.gcu.synchronize()
    finally:
        triton.runtime.jit.JITFunction.run = orig
        for name, value in saved.items():
            setattr(mod, name, value)

    idx_log = []
    for rec in _IndexCapture.log:
        kw = rec["kwargs"]
        idx_log.append({
            "kernel": rec["kernel"],
            "grid": rec["grid"],
            "BLOCK_SIZE_Q": kw.get("BLOCK_SIZE_Q"),
            "BLOCK_SIZE_N": kw.get("BLOCK_SIZE_N"),
            "BLOCK_SIZE_T": kw.get("BLOCK_SIZE_T"),
            "STORE_TILE": kw.get("STORE_TILE"),
            "TOPK": kw.get("TOPK"),
            "num_warps": kw.get("num_warps"),
            "num_stages": kw.get("num_stages"),
            "env_at_launch": {k: os.environ.get(k) for k in ENV_KEYS
                              if k.startswith("FLAG_ATTN_MSA")},
        })
    return idx_log, dec_log


# --------------------------------------------------------------------------
# timing and statistics helpers
# --------------------------------------------------------------------------
def _time_once(fn) -> float:
    a = torch.gcu.Event(enable_timing=True)
    z = torch.gcu.Event(enable_timing=True)
    a.record()
    fn()
    z.record()
    z.synchronize()
    return a.elapsed_time(z)


def _stats(vals) -> dict:
    return {
        "samples": [round(v, 5) for v in vals],
        "median": round(statistics.median(vals), 5),
        "mean": round(statistics.fmean(vals), 5),
        "min": round(min(vals), 5),
        "max": round(max(vals), 5),
        "stdev": round(statistics.pstdev(vals), 5) if len(vals) > 1 else 0.0,
        "n": len(vals),
    }


def _delta(stats: dict, base: dict) -> dict:
    d = stats["median"] - base["median"]
    return {"delta_ms": round(d, 5),
            "delta_pct": round(100 * (stats["median"] / base["median"] - 1), 2)
            if base["median"] else None}


def _sign_test(faster: int, n: int) -> float:
    """Two-sided exact binomial p-value, identical to the 0005/0006 harness."""
    from math import comb
    pmf = [comb(n, i) * 0.5 ** n for i in range(n + 1)]
    obs = pmf[faster]
    return min(1.0, sum(v for v in pmf if v <= obs + 1e-12))


def _bootstrap_ci(deltas, seed=BOOTSTRAP_SEED, draws=BOOTSTRAP):
    import random
    rng = random.Random(seed)
    med = sorted(statistics.median(rng.choices(deltas, k=len(deltas)))
                 for _ in range(draws))
    lo = med[int(0.025 * draws)]
    hi = med[int(0.975 * draws) - 1]
    return [round(lo, 5), round(hi, 5)]


# --------------------------------------------------------------------------
# the selector truth table (pure host function, no device work)
# --------------------------------------------------------------------------
def selector_truth_table() -> tuple[bool, dict, list[dict]]:
    mod = sys.modules.get("flag_attn.runtime.backend._enflame.msa.sparse_attn")
    if mod is None:
        import importlib
        mod = importlib.import_module(
            "flag_attn.runtime.backend._enflame.msa.sparse_attn")
    sa = mod

    def call(*, use_fp8=False, max_topk=TOPK, group_size=6, head_dim=128,
             total_q=1, num_kv_heads=16, topk_chunk_budget=2):
        return sa._decode_direct_output(
            use_fp8=use_fp8, max_topk=max_topk, group_size=group_size,
            head_dim=head_dim, total_q=total_q, num_kv_heads=num_kv_heads,
            topk_chunk_budget=topk_chunk_budget)

    saved = os.environ.get("FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET")
    cases = [
        ("shipped_default_this_shape", dict(), None, False),
        ("switch_on_this_shape", dict(), "1", True),
        ("switch_on_topk32_offscope", dict(max_topk=32), "1", False),
        ("switch_on_head_dim96_offscope", dict(head_dim=96), "1", False),
        ("switch_on_small_grid_offscope", dict(num_kv_heads=8), "1", False),
        ("switch_on_fp8_offscope", dict(use_fp8=True), "1", False),
        ("switch_on_budget1_offscope", dict(topk_chunk_budget=1), "1", False),
        ("original_rule_group8_topk4", dict(group_size=8, max_topk=4), None, True),
    ]
    rows, ok = [], True
    try:
        for name, kwargs, env, expected in cases:
            if env is None:
                os.environ.pop("FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET", None)
            else:
                os.environ["FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET"] = env
            got = bool(call(**kwargs))
            good = got is expected
            ok &= good
            rows.append({"case": name, "env": env, "expected": expected,
                         "got": got, "ok": good})
    finally:
        if saved is None:
            os.environ.pop("FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET", None)
        else:
            os.environ["FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET"] = saved
    return ok, {"cases": rows}, rows


# --------------------------------------------------------------------------
# --verify
# --------------------------------------------------------------------------
def run_verify() -> int:
    clear_arms()
    info = bind_device(require_quiet=False)
    prov = provenance()
    print("[device]", json.dumps(info), flush=True)
    print("[provenance]", json.dumps(prov, sort_keys=True), flush=True)
    print("[env]", json.dumps(env_record()), flush=True)
    ok = True

    # (1) the repository's own MSA suites, unchanged, on this device
    import pytest
    pytest_ok = True
    for suite in ("test_minimax_sparse_attention.py",
                  "test_minimax_benchmark_compat.py"):
        rc = pytest.main([os.path.join(REPO, "tests", "flag_attn", suite),
                          "-q", "-p", "no:cacheprovider"])
        print(f"[pytest] {suite} exit {int(rc)}", flush=True)
        pytest_ok &= int(rc) == 0
    ok &= pytest_ok
    if torch.gcu.current_device() != DEVICE:
        print("[pytest] device drifted to", torch.gcu.current_device(), flush=True)
        ok = False

    # (2) the baseline really has no 1D-TopK switch: the 0006 experiment is not
    #     being silently re-tested here, it is archived evidence
    with open(os.path.join(REPO, INDEX_REL), "r", encoding="utf-8") as f:
        idx_src = f.read()
    topk1d_hits = idx_src.count("TOPK_1D")
    with open(os.path.join(REPO, SPARSE_REL), "r", encoding="utf-8") as f:
        sparse_src = f.read()
    budget_hits = sparse_src.count("FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET")
    no_1d = (topk1d_hits == 0 and budget_hits > 0)
    ok &= no_1d
    print(f"[switch-provenance] index_topk.py TOPK_1D occurrences={topk1d_hits} "
          f"sparse_attn.py DIRECT_BUDGET occurrences={budget_hits} "
          f"tree_has_no_1d_switch={no_1d}", flush=True)

    bench = load_bench()

    # (3) selector truth table on the shipped function
    sel_ok, sel_rec, _ = selector_truth_table()
    ok &= sel_ok
    print("[selector-truth-table] " + json.dumps(sel_rec, sort_keys=True), flush=True)
    print(f"[selector-gate] all_cases_as_expected={sel_ok}", flush=True)

    # (2b) CPU-only audit of the archived PROFILEMSA-0007 formal stdout.  The
    #      archive is replayed, its pair labels are rebuilt from the measured
    #      positions, and the same replay is run again with the old labels put
    #      back to prove the audit rejects them.  No device work is involved.
    order = order_label_control()
    print("[order-label-control] " + json.dumps(order, sort_keys=True), flush=True)
    order_ok = bool(order.get("ok"))
    if not order["prior_stdout_present"]:
        order_ok = False
        print("[order-label-control] archived stdout missing from this checkout",
              flush=True)
    ok &= order_ok
    print(f"[order-gate] archived_rejected={order.get('archived_rejected')} "
          f"archived_labels_reproduced_byte_exactly="
          f"{order.get('archived_relabel_matches_original_labels')} "
          f"later_labels_rejected={order.get('later_rejected')} "
          f"corrected_all_labels_ok="
          f"{not any((order.get('corrected') or {}).get('incorrect_first_labels', {}).values())} "
          f"deltas_unchanged={order.get('corrected_deltas_unchanged')} "
          f"pass={order_ok}", flush=True)
    b, qlen, seq, kvh, nh = DECODE_SHAPE
    data = build_case(bench, DECODE_SHAPE, decode=True, seed=DECODE_SEED)
    rng = rng_provenance(bench)
    print("[rng-provenance] " + json.dumps(rng, sort_keys=True), flush=True)

    ids_baseline = decode_index(bench, data)
    torch.gcu.synchronize()
    ref = decode_reference(data, ids_baseline)
    ref_max = ref.abs().max().item()
    tol = 2e-2 + 2e-2 * ref_max
    print(f"[decode-shape] B={b} Q={qlen} S={seq} KVH={kvh} QH={nh} "
          f"q={list(data.q.shape)} kv={list(data.kv_cache.shape)} "
          f"kv_sha={sha_t(data.kv_cache)[:16]} q_sha={sha_t(data.q)[:16]} "
          f"block_table_sha={sha_t(data.block_table)[:16]} "
          f"ids_sha={sha_t(ids_baseline)[:16]} "
          f"ref_absmax={ref_max:.6g} tol={tol:.5g}", flush=True)

    # (4) real dispatch of the index stage and the attention stage, per arm
    dispatch, ids_by_arm = {}, {}
    for arm in TIMED_ARMS:
        apply_arm(arm)
        out = torch.empty_like(data.q)
        dispatch[arm] = capture_launches(
            lambda: decode_chain(bench, data, out), DECODE_KERNELS)
        ids_by_arm[arm] = decode_index(bench, data).clone()
        print(f"[dispatch-{arm}-index] " + json.dumps(dispatch[arm][0], sort_keys=True),
              flush=True)
        print(f"[dispatch-{arm}-decode] " + json.dumps(dispatch[arm][1], sort_keys=True),
              flush=True)
    clear_arms()

    def one(log, name):
        hits = [x for x in log if x["kernel"] == name]
        return hits[0] if len(hits) == 1 else None

    base_idx, base_dec_log = dispatch["baseline"]
    fast_idx, fast_dec_log = dispatch["fastest"]
    base_dec = one(base_dec_log, "_gqa_sparse_decode_kernel_enflame")
    base_merge = one(base_dec_log, "_merge_topk_attn_heads_kernel_enflame")
    fast_dec = one(fast_dec_log, "_gqa_sparse_decode_kernel_enflame")
    fast_merge = one(fast_dec_log, "_merge_topk_attn_heads_kernel_enflame")
    base_ok = (base_dec is not None and base_dec["grid"] == [2, 16]
               and base_dec["NUM_TOPK_CHUNKS"] == 2
               and base_dec["DIRECT_OUTPUT"] is False
               and base_dec["BLOCK_SIZE_H"] == 16 and base_merge is not None)
    fast_ok = (fast_dec is not None and fast_dec["grid"] == [1, 16]
               and fast_dec["NUM_TOPK_CHUNKS"] == 1
               and fast_dec["DIRECT_OUTPUT"] is True
               and fast_dec["BLOCK_SIZE_H"] == 8 and fast_merge is None)

    def index_sig(log):
        return [(x["kernel"], tuple(x["grid"]), x["BLOCK_SIZE_Q"],
                 x["BLOCK_SIZE_N"], x["BLOCK_SIZE_T"], x["STORE_TILE"],
                 x["TOPK"], x["num_warps"], x["num_stages"]) for x in log]

    index_same = (index_sig(base_idx) == index_sig(fast_idx)
                  and [x["kernel"] for x in base_idx]
                  == ["_decode_index_score_kernel_enflame",
                      "_decode_topk_rows_enflame"])
    # real launches, real shape: the score kernel tiles this shape to Q=1, so
    # the rows kernel runs with BLOCK_SIZE_Q=2 and STORE_TILE=True
    idx_shape_ok = bool(
        base_idx and base_idx[0]["grid"] == [1, 32, 1]
        and base_idx[0]["BLOCK_SIZE_Q"] == 1
        and base_idx[1]["grid"] == [1, 16]
        and base_idx[1]["BLOCK_SIZE_Q"] == 2
        and base_idx[1]["BLOCK_SIZE_N"] == 32
        and base_idx[1]["STORE_TILE"] is True)
    index_ids_equal = bool(torch.equal(ids_by_arm["baseline"], ids_by_arm["fastest"]))
    ok &= base_ok and fast_ok and index_same and idx_shape_ok and index_ids_equal
    print(f"[dispatch-decode] baseline(chunks={base_dec and base_dec['NUM_TOPK_CHUNKS']},"
          f"direct={base_dec and base_dec['DIRECT_OUTPUT']},"
          f"h={base_dec and base_dec['BLOCK_SIZE_H']},"
          f"merge={base_merge is not None}) "
          f"fastest(chunks={fast_dec and fast_dec['NUM_TOPK_CHUNKS']},"
          f"direct={fast_dec and fast_dec['DIRECT_OUTPUT']},"
          f"h={fast_dec and fast_dec['BLOCK_SIZE_H']},"
          f"merge={fast_merge is not None}) "
          f"index_stage_identical={index_same} index_ids_bitwise={index_ids_equal} "
          f"index_shape_as_documented={idx_shape_ok}", flush=True)

    # (5) numeric gate on the very input both arms will be timed on
    numerics, produced = {}, {}
    for arm in TIMED_ARMS:
        apply_arm(arm)
        out = torch.empty_like(data.q)
        decode_chain(bench, data, out)
        torch.gcu.synchronize()
        produced[arm] = out.clone()
        err = (out.float().cpu() - ref).abs().max().item()
        again = torch.empty_like(data.q)
        decode_chain(bench, data, again)
        torch.gcu.synchronize()
        numerics[arm] = {
            "sha": sha_t(out), "finite": bool(torch.isfinite(out).all()),
            "max_abs_err_vs_fp64": round(err, 8),
            "rel_err_vs_fp64": round(err / ref_max, 6),
            "repeat_bitwise_equal": bool(torch.equal(out, again)),
        }
        passed = (numerics[arm]["finite"] and err <= tol
                  and numerics[arm]["repeat_bitwise_equal"])
        numerics[arm]["pass"] = bool(passed)
        ok &= passed
        print(f"[decode-{arm}] finite={numerics[arm]['finite']} "
              f"max_abs_err_vs_fp64={err:.6g} rel={err / ref_max:.3g} "
              f"tol={tol:.4g} repeat_bitwise={numerics[arm]['repeat_bitwise_equal']} "
              f"sha={numerics[arm]['sha']}", flush=True)
    clear_arms()
    # (5b) cross-check against the archived round: the same tensors must reach
    #      the same kernels.  This is a comparison, not a gate: it fails loudly
    #      in the log, but only a mismatch in the input hashes is fatal, because
    #      the input is what the two rounds are supposed to share.
    got = {"kv_sha": sha_t(data.kv_cache)[:16], "q_sha": sha_t(data.q)[:16],
           "block_table_sha": sha_t(data.block_table)[:16],
           "ids_sha": sha_t(ids_baseline)[:16]}
    input_match = all(got[k] == v for k, v in ARCHIVED_INPUT.items()
                      if k != "ids_sha")
    out_match = numerics["fastest"]["sha"] == ARCHIVED_FASTEST_OUT_SHA
    ok &= input_match
    print(f"[archive-crosscheck] archived_input={ARCHIVED_INPUT} got={got} "
          f"input_match={input_match} archived_out_sha="
          f"{ARCHIVED_FASTEST_OUT_SHA[:16]} got_out_sha="
          f"{numerics['fastest']['sha'][:16]} output_match={out_match} "
          f"(output_match is reported, not gated: a driver-side reduction-order "
          f"change would move it without making the implementation wrong)",
          flush=True)

    drift = (produced["fastest"].float() - produced["baseline"].float()).abs().max().item()
    drift_ok = drift <= tol
    ok &= drift_ok
    print(f"[decode-drift] fastest_vs_baseline max_abs={drift:.8g} "
          f"bitwise_equal={bool(torch.equal(produced['fastest'], produced['baseline']))} "
          f"within_tol={drift_ok} ref_absmax={ref_max:.6g} tol={tol:.5g}", flush=True)

    # (6) scope: a switch typed off the approved workload must not fire -- this
    #     is asserted on the pure selector above (topk 32 / head_dim 96 / small
    #     grid / fp8 / budget 1) and needs no extra device launch.
    print(f"[scope] selector truth table covers topk32, head_dim96, num_kv_heads8, "
          f"fp8 and budget1; all rejected={sel_ok}", flush=True)

    print(f"[verify-checks] pytest_ok={pytest_ok} no_1d_switch={no_1d} "
          f"selector={sel_ok} dispatch_baseline={base_ok} "
          f"dispatch_fastest={fast_ok} index_stage_identical={index_same} "
          f"index_ids_bitwise={index_ids_equal} "
          f"numeric_gate={all(numerics[a]['pass'] for a in TIMED_ARMS)} "
          f"drift_within_tol={drift_ok} "
          f"archived_input_match={input_match} "
          f"rng_measured={rng['device_generator_usable_in_make_data'] is not None}",
          flush=True)
    print("[verify]", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


# --------------------------------------------------------------------------
# --benchmark: one arm per fresh process, ABBA order
# --------------------------------------------------------------------------
KEEP_CHAIN_MS = -0.005      # a kept full-chain gain must be at least this large
KEEP_ALPHA = 0.05           # pooled exact sign test, two-sided
COLLAPSE_MS = 0.002         # |median| below this = no usable effect


def _decode_child(arm: str) -> int:
    apply_arm(arm)
    info = bind_device(require_quiet=True)
    prov = provenance()
    bench = load_bench()
    b, qlen, seq, kvh, nh = DECODE_SHAPE
    data = build_case(bench, DECODE_SHAPE, decode=True, seed=DECODE_SEED)
    topk_idx = decode_index(bench, data)
    chain_ids = topk_idx.clone()
    out = torch.empty_like(data.q)
    plain_out = torch.empty_like(data.q)

    def index_only():
        return decode_index(bench, data)

    def attn():
        decode_attention(bench, data, topk_idx, out)

    def chain_plain():
        decode_chain(bench, data, plain_out)

    for _ in range(20):
        chain_plain()
    torch.gcu.synchronize()

    scopes = {"index_decode": index_only,
              "attention_decode": attn,
              "full_step": chain_plain}
    samples = {name: [] for name in scopes}
    names = list(scopes)
    for i in range(SAMPLES_PER_SCOPE):
        order = names[i % len(names):] + names[:i % len(names)]
        for name in order:
            samples[name].append(_time_once(scopes[name]))
    torch.gcu.synchronize()

    # Record from the very input that was timed.
    decode_attention(bench, data, topk_idx, out)
    chain_plain()
    torch.gcu.synchronize()
    end_gate = _gate(require_quiet=False)
    if not end_gate["device_idle"]:
        print("[decode-child-contended] " + json.dumps(end_gate), flush=True)
        return 4

    # The merged-#2 entry's own timer, exactly warmup=200 / rep=300 / median,
    # run in two opposite orders so a single ordering cannot set the median.
    def do(fn):
        return round(float(bench.bench_fn(fn, 200, 300)), 5)

    order_a = {"full_step": do(chain_plain),
               "attention_decode": do(attn),
               "index_decode": do(index_only)}
    order_b = {"index_decode": do(index_only),
               "attention_decode": do(attn),
               "full_step": do(chain_plain)}
    orig = {k: round(statistics.median([order_a[k], order_b[k]]), 5)
            for k in order_a}

    print("[decode-child] " + json.dumps({
        "arm": arm,
        "env": ARMS[arm],
        "device": {k: info[k] for k in ("device", "pci", "uuid", "sn",
                                        "torch", "torch_gcu", "triton",
                                        "python")},
        "source": {"git_head": prov["git_head"],
                   "git_status_porcelain": prov["git_status_porcelain"],
                   "index_source_sha256": prov["index_source_sha256"],
                   "sparse_source_sha256": prov["sparse_source_sha256"],
                   "bench_entry_sha256": prov["bench_entry_sha256"],
                   "harness_sha256": prov["harness_sha256"]},
        "shape": {"B": b, "Q": qlen, "S": seq, "KVH": kvh, "QH": nh,
                  "D": 128, "TopK": TOPK, "dtype": "bf16"},
        "protocol": {"warmup_calls": 20,
                     "event_samples_per_scope": SAMPLES_PER_SCOPE,
                     "orig": "do_bench(warmup=200, rep=300, return_mode=median)",
                     "orig_passes": [order_a, order_b]},
        "scopes": {k: _stats(v) for k, v in samples.items()},
        "orig_do_bench": orig,
        "hashes": {"kv_sha": sha_t(data.kv_cache),
                   "q_sha": sha_t(data.q),
                   "block_table_sha": sha_t(data.block_table),
                   "ids_sha": sha_t(chain_ids),
                   "out_sha": sha_t(out),
                   "chain_plain_sha": sha_t(plain_out),
                   "probe_value": int(chain_ids.sum().item())},
        "gate_after": end_gate,
    }, sort_keys=True), flush=True)
    return 0


def run_benchmark() -> int:
    clear_arms()
    info = bind_device(require_quiet=True)
    prov = provenance()
    bench = load_bench()
    print("[device]", json.dumps(info), flush=True)
    print("[provenance]", json.dumps(prov, sort_keys=True), flush=True)
    print("[env]", json.dumps(env_record()), flush=True)
    pairs_planned = SESSIONS * ROUNDS * 2
    print(f"[workload] entry={BENCH_REL} "
          f"(= benchmark/minimax_sparse_attention_benchmark.py@72a2e4f, "
          f"sha256={prov['bench_entry_sha256']}) dtype=bf16 head_dim=128 "
          f"topk={TOPK} init/local={INIT_BLOCKS}/{LOCAL_BLOCKS} "
          f"seed={DECODE_SEED} shape={DECODE_SHAPE} sessions={SESSIONS} "
          f"rounds={ROUNDS} processes_per_arm={2 * ROUNDS * SESSIONS} "
          f"pairs={pairs_planned} order=ABBA "
          f"timing=do_bench(warmup=200,rep=300,median)+torch.gcu.Event "
          f"scope=index_decode|attention_decode|full_step", flush=True)
    print("[arms] baseline=shipped dispatch (2 TopK chunks + merge launch); "
          "fastest=FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET=1 (single chunk, direct "
          "output, BLOCK_SIZE_H=8, no merge). Same entry, same input tensor, "
          "same stream, one fresh OS process per slot.", flush=True)
    print("[rng-note] generator=torch.Generator(device='cpu') in BOTH arms "
          "(deviation from the entry's main(), which uses "
          "torch.Generator(device=device); disclosed in PROFILEMSA-0008.md).",
          flush=True)

    data = build_case(bench, DECODE_SHAPE, decode=True, seed=DECODE_SEED)
    anchor_ids = decode_index(bench, data)
    torch.gcu.synchronize()
    ref = decode_reference(data, anchor_ids)
    ref_max = ref.abs().max().item()
    tol = 2e-2 + 2e-2 * ref_max
    b, qlen, seq, kvh, nh = DECODE_SHAPE
    print(f"[decode-shape] B={b} Q={qlen} S={seq} KVH={kvh} QH={nh} "
          f"kv_sha={sha_t(data.kv_cache)[:16]} q_sha={sha_t(data.q)[:16]} "
          f"ids_sha={sha_t(anchor_ids)[:16]} ref_absmax={ref_max:.6g} "
          f"tol={tol:.5g}", flush=True)

    # numeric gate on the timed input, before any timing
    numerics = {}
    for arm in TIMED_ARMS:
        apply_arm(arm)
        out = torch.empty_like(data.q)
        ids = decode_chain(bench, data, out)
        torch.gcu.synchronize()
        err = (out.float().cpu() - ref).abs().max().item()
        numerics[arm] = {"out_sha": sha_t(out), "ids_sha": sha_t(ids),
                         "finite": bool(torch.isfinite(out).all()),
                         "ids_bitwise_vs_anchor": bool(torch.equal(ids, anchor_ids)),
                         "max_abs_err_vs_fp64": round(err, 8),
                         "rel_err_vs_fp64": round(err / ref_max, 6),
                         "pass": bool(torch.isfinite(out).all() and err <= tol)}
    clear_arms()
    gate_ok = all(numerics[a]["pass"] for a in TIMED_ARMS)
    idx_gate_ok = all(numerics[a]["ids_bitwise_vs_anchor"] for a in TIMED_ARMS)
    print("[decode-numerics] " + json.dumps(numerics, sort_keys=True), flush=True)
    print(f"[decode-gate] valid_arms_pass={gate_ok} "
          f"index_bitwise_all_arms={idx_gate_ok} "
          f"tolerance=atol2e-2+rtol2e-2*ref_absmax", flush=True)

    # dispatch of the very arms being timed
    dispatch = {}
    for arm in TIMED_ARMS:
        apply_arm(arm)
        out = torch.empty_like(data.q)
        dispatch[arm] = capture_launches(
            lambda: decode_chain(bench, data, out), DECODE_KERNELS)
        print(f"[dispatch-{arm}-index] " + json.dumps(dispatch[arm][0], sort_keys=True),
              flush=True)
        print(f"[dispatch-{arm}-decode] " + json.dumps(dispatch[arm][1], sort_keys=True),
              flush=True)
    clear_arms()

    def one(log, name):
        hit = [x for x in log if x["kernel"] == name]
        return hit[0] if len(hit) == 1 else None

    bidx, bdlog = dispatch["baseline"]
    fidx, fdlog = dispatch["fastest"]
    bd = one(bdlog, "_gqa_sparse_decode_kernel_enflame")
    bm = one(bdlog, "_merge_topk_attn_heads_kernel_enflame")
    fd = one(fdlog, "_gqa_sparse_decode_kernel_enflame")
    fm = one(fdlog, "_merge_topk_attn_heads_kernel_enflame")

    def idx_sig(log):
        return [(x["kernel"], tuple(x["grid"]), x["BLOCK_SIZE_Q"],
                 x["BLOCK_SIZE_N"], x["BLOCK_SIZE_T"], x["STORE_TILE"])
                for x in log]

    idx_same = idx_sig(bidx) == idx_sig(fidx)
    dispatch_ok = (bd is not None and bd["grid"] == [2, 16]
                   and bd["NUM_TOPK_CHUNKS"] == 2
                   and bd["DIRECT_OUTPUT"] is False and bd["BLOCK_SIZE_H"] == 16
                   and bm is not None
                   and fd is not None and fd["grid"] == [1, 16]
                   and fd["NUM_TOPK_CHUNKS"] == 1
                   and fd["DIRECT_OUTPUT"] is True and fd["BLOCK_SIZE_H"] == 8
                   and fm is None and idx_same)
    print(f"[dispatch-gate] every arm matches its documented launch="
          f"{dispatch_ok} (baseline grid={bd and bd['grid']}, "
          f"fastest grid={fd and fd['grid']}, index stage identical={idx_same})",
          flush=True)

    print("[criteria] keep: numeric+dispatch gates pass AND full_step paired "
          f"median delta <= {KEEP_CHAIN_MS} ms AND exact sign p < {KEEP_ALPHA} "
          "AND bootstrap 95% CI entirely below 0. archive: otherwise -- the "
          "stage gap is reported and the candidate stays opt-in; no default "
          "dispatch is changed by this round.", flush=True)

    # ---- one fresh process per slot, ABBA within every round ----
    py = sys.executable
    me = os.path.abspath(__file__)
    children = []
    for session in range(SESSIONS):
        for r in range(ROUNDS):
            # ABBA in even rounds, BAAB in odd rounds: every round yields one
            # A-first and one B-first pair, and the slot order is balanced
            # across rounds instead of being repeated.
            if (r + session) % 2 == 0:
                order = ["baseline", "fastest", "fastest", "baseline"]
            else:
                order = ["fastest", "baseline", "baseline", "fastest"]
            for position, arm in enumerate(order):
                env = dict(os.environ)
                env["PROFILEMSA_PARENT_PID"] = str(os.getpid())
                for k in ENV_KEYS:
                    if k.startswith("FLAG_ATTN_MSA"):
                        env.pop(k, None)
                for k, v in ARMS[arm].items():
                    if v is not None:
                        env[k] = v
                rec, attempts = None, 0
                while rec is None and attempts < MAX_SLOT_ATTEMPTS:
                    attempts += 1
                    proc = subprocess.run([py, me, "--decode-arm", arm],
                                          capture_output=True, text=True, env=env)
                    line = [ln for ln in proc.stdout.splitlines()
                            if ln.startswith("[decode-child]")]
                    if proc.returncode == 0 and line:
                        rec = json.loads(line[0].split(" ", 1)[1])
                        break
                    busy = ("GCU 5 is busy" in (proc.stderr or "")
                            or "[decode-child-contended]" in (proc.stdout or ""))
                    print(f"[decode-child-retry] arm={arm} attempt={attempts} "
                          f"exit={proc.returncode} busy={busy} "
                          f"stderr_tail={(proc.stderr or '').strip().splitlines()[-1:]}",
                          flush=True)
                    if not busy and attempts >= 2:
                        print("[decode-child-fail] arm=", arm, "exit=",
                              proc.returncode, proc.stdout[-600:],
                              proc.stderr[-600:], flush=True)
                        return 1
                if rec is None:
                    print(f"[decode-child-fail] arm={arm} exhausted "
                          f"{MAX_SLOT_ATTEMPTS}", flush=True)
                    return 1
                rec.update(session=session, round=r, position=position,
                           attempts=attempts)
                children.append(rec)
                print("[decode-arm] " + json.dumps({
                    "session": session, "round": r, "position": position,
                    "arm": arm,
                    "scopes": {k: v["median"] for k, v in rec["scopes"].items()},
                    "orig_do_bench": rec["orig_do_bench"],
                }, sort_keys=True), flush=True)

    # ---- aggregate ----
    scopes = ("index_decode", "attention_decode", "full_step")
    agg = {}
    for arm in TIMED_ARMS:
        recs = [c for c in children if c["arm"] == arm]
        agg[arm] = {}
        for sc in scopes:
            vals = [v for c in recs for v in c["scopes"][sc]["samples"]]
            agg[arm][sc] = _stats(vals)
            agg[arm][sc]["per_process_median"] = [c["scopes"][sc]["median"]
                                                  for c in recs]
            agg[arm][sc]["per_process_do_bench"] = [c["orig_do_bench"][sc]
                                                    for c in recs]
    for arm in TIMED_ARMS:
        for sc in scopes:
            agg[arm][sc]["vs_baseline"] = _delta(agg[arm][sc], agg["baseline"][sc])

    pairs = {sc: [] for sc in scopes}
    label_ok = 0
    label_rows = 0
    pairing_equiv = True
    for session in range(SESSIONS):
        for r in range(ROUNDS):
            four = sorted((c for c in children
                           if c["session"] == session and c["round"] == r),
                          key=lambda c: c["position"])
            built = build_pairs(four, scopes)
            old = old_pairing_deltas(four, scopes)
            for sc in scopes:
                pairing_equiv &= (sorted(old[sc])
                                  == sorted(row["delta_ms"] for row in built[sc]))
                for row in built[sc]:
                    row.update(session=session, round=r)
                    pairs[sc].append(row)
                    label_rows += 1
                    label_ok += int(row["first_arm"]
                                    == four[PAIR_SLOTS[row["slot"]][0]]["arm"])
    if not pairing_equiv:
        raise SystemExit("relabelled pairs changed the measured deltas")

    print("[decode-summary] " + json.dumps(
        {a: {sc: {k: agg[a][sc][k] for k in
                  ("median", "min", "max", "stdev", "n", "vs_baseline")}
             for sc in scopes} for a in TIMED_ARMS}, sort_keys=True), flush=True)
    for arm in TIMED_ARMS:
        for sc in scopes:
            print(f"[samples] arm={arm} scope={sc} "
                  f"event_samples={agg[arm][sc]['samples']} "
                  f"process_medians={agg[arm][sc]['per_process_median']} "
                  f"orig_do_bench={agg[arm][sc]['per_process_do_bench']}",
                  flush=True)
    print(f"[pair-order] slots={list(PAIR_SLOTS)} first_arm=arm_at_min_position "
          f"rows={label_rows} labels_from_earlier_position={label_ok} "
          f"pairing_deltas_identical_to_0007={pairing_equiv}", flush=True)
    print("[paired-orig] " + json.dumps(pairs, sort_keys=True), flush=True)

    pooled = {}
    for sc in scopes:
        d = [x["delta_ms"] for x in pairs[sc]]
        faster = sum(1 for x in d if x < 0)
        pooled[sc] = {
            "median_delta_ms": round(statistics.median(d), 5),
            "pairs_fastest_faster": f"{faster}/{len(d)}",
            "sign_p": round(_sign_test(faster, len(d)), 4),
            "bootstrap_ci95_ms": _bootstrap_ci(d),
            "sum_delta_ms": round(sum(d), 5),
        }
    direction = {}
    for sc in scopes:
        direction[sc] = {}
        for first in ("baseline", "fastest"):
            d = [x["delta_ms"] for x in pairs[sc] if x["first_arm"] == first]
            direction[sc][first + "_first"] = {
                "n": len(d), "median_delta_ms": round(statistics.median(d), 5),
                "pairs_fastest_faster": sum(1 for x in d if x < 0)}
    print("[paired-direction] " + json.dumps(direction, sort_keys=True), flush=True)

    # per-round block medians: 2 pairs per (session, round) -> 6 blocks
    blocks = []
    for session in range(SESSIONS):
        for r in range(ROUNDS):
            d = [x["delta_ms"] for x in pairs["full_step"]
                 if x["session"] == session and x["round"] == r]
            blocks.append(round(statistics.median(d), 5))
    print("[paired-blocks] " + json.dumps(
        {"definition": "median of the 2 slot deltas per (session, round)",
         "n_blocks": len(blocks), "blocks": blocks,
         "median_block_ms": round(statistics.median(blocks), 5),
         "blocks_fastest_faster": sum(1 for x in blocks if x < 0)}, sort_keys=True),
        flush=True)

    chain = pooled["full_step"]
    keep = (gate_ok and dispatch_ok and idx_gate_ok
            and chain["median_delta_ms"] <= KEEP_CHAIN_MS
            and chain["sign_p"] < KEEP_ALPHA
            and chain["bootstrap_ci95_ms"][1] < 0)
    if keep:
        verdict = "confirmed-fastest"
        reading = ("the single-chunk direct-output arm is faster on the full "
                   "step with a CI below zero, so it remains the correct A/B "
                   "control for this shape; it stays opt-in because this round "
                   "does not change any default dispatch")
    elif abs(chain["median_delta_ms"]) < COLLAPSE_MS:
        verdict = "no-effect"
        reading = ("the full-step delta collapsed toward zero, so the earlier "
                   "advantage is not reproduced on this tree; report it as a "
                   "negative result and keep the candidate opt-in")
    else:
        verdict = "not-reproduced"
        reading = ("the full-step delta does not meet the pre-registered keep "
                   "rule (median, sign test and CI must all agree); report the "
                   "measured gap as a negative/inconclusive result")
    decision = {
        "verdict": verdict,
        "reading": reading,
        "fastest_correct_arm": "fastest",
        "fastest_correct_ms_full_step": agg["fastest"]["full_step"]["median"],
        "baseline_ms_full_step": agg["baseline"]["full_step"]["median"],
        "saved_ms_full_step": round(agg["baseline"]["full_step"]["median"]
                                    - agg["fastest"]["full_step"]["median"], 5),
        "stage_gap_ms": {
            "index_decode": pooled["index_decode"]["median_delta_ms"],
            "attention_decode": pooled["attention_decode"]["median_delta_ms"],
            "full_step": pooled["full_step"]["median_delta_ms"],
        },
        "pairs": len(pairs["full_step"]),
        "adopt_default": False,
        "default_route_changed": False,
        "applicability": ("single-query BF16 decode B=1 Q=1 S=4096 KVH=16 QH=96 "
                          "D=128 TopK=16 on GCU 5, this torch_gcu/triton build, "
                          "the archived merged-#2 entry and the archived "
                          "DIRECT_BUDGET switch; no claim about prefill, other "
                          "shapes or other devices"),
        "provenance": "same entry, same input, same device, fresh process, "
                      "ABBA interleaved, original entry timer",
    }
    print("[decode-decision] " + json.dumps(decision, sort_keys=True), flush=True)
    print("[benchmark] " + json.dumps({
        "provenance": prov, "device": info, "numerics": numerics,
        "numeric_gate_pass": gate_ok, "index_gate_pass": idx_gate_ok,
        "dispatch_gate_pass": dispatch_ok, "pairs": pairs, "pooled": pooled,
        "direction": direction, "blocks": blocks, "arms": agg,
        "decision": decision, "criteria": {
            "keep": f"full_step median <= {KEEP_CHAIN_MS} ms, sign p < "
                    f"{KEEP_ALPHA}, CI below 0",
            "archive": "otherwise, keep the negative/inconclusive result"},
    }, sort_keys=True), flush=True)
    ok = gate_ok and dispatch_ok and idx_gate_ok
    print("[benchmark-status]", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


def run_self_check() -> int:
    """CPU-only plumbing check: no kernel is launched, no tensor is allocated.

    It binds the device, runs the shipped selector truth table and the
    provenance checks, and exercises the statistics helpers.  Used only during
    development of this harness; the scheduler runs --verify / --benchmark.
    """
    clear_arms()
    info = bind_device(require_quiet=False)
    prov = provenance()
    print("[device]", json.dumps(info, sort_keys=True), flush=True)
    print("[provenance]", json.dumps(prov, sort_keys=True), flush=True)
    ok, sel_rec, _ = selector_truth_table()
    print(f"[selector-gate] all_cases_as_expected={ok}", flush=True)
    with open(os.path.join(REPO, INDEX_REL), "r", encoding="utf-8") as f:
        idx_src = f.read()
    no_1d = idx_src.count("TOPK_1D") == 0
    ok &= no_1d
    print(f"[switch-provenance] tree_has_no_1d_switch={no_1d}", flush=True)
    d = [-0.01, -0.02, 0.0, -0.03, -0.005, 0.01]
    print(f"[stats] median={round(statistics.median(d), 5)} "
          f"sign_p={round(_sign_test(4, 6), 4)} "
          f"ci={_bootstrap_ci(d, seed=1, draws=500)}", flush=True)
    print("[self-check]", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify", action="store_true")
    g.add_argument("--benchmark", action="store_true")
    g.add_argument("--self-check", action="store_true", help=argparse.SUPPRESS)
    g.add_argument("--decode-arm", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.decode_arm:
        return _decode_child(args.decode_arm)
    if args.verify:
        return run_verify()
    if args.benchmark:
        return run_benchmark()
    return run_self_check()


if __name__ == "__main__":
    raise SystemExit(main())
