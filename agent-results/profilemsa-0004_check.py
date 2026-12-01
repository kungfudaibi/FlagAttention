#!/usr/bin/env python3
"""PROFILEMSA-0004: single-variable decode tile experiment on GCU 5.

Modes
-----
--verify     Runs the repository's own MSA suites in-process on device 5, then
             independent FP64 references for the approved decode shape in every
             decode arm, plus a real launch-metadata probe of each arm.  Exit
             status is non-zero on any failure.
--benchmark  Same-input, same-device, same-protocol A/B on the approved decode
             shape, using the merged-#2 workload entry
             (benchmark/minimax_sparse_attention_benchmark.py@72a2e4f, stored
             byte-identically as agent-results/raw/bench_72a2e4f.py):
               index_decode   : original minimax_m3_index_decode
               attention_decode: original minimax_m3_sparse_attn_decode
               full step      : index_decode + attention_decode
             Arms (only environment differs; one arm per fresh process):
               head         : shipped dispatch, 2 topk chunks + merge launch
               cand_h8      : opt-in single-chunk direct output, BLOCK_SIZE_H=8
               cand_h16     : same, BLOCK_SIZE_H forced to 16 (H1: only constexpr)
               nomerge2     : shipped 2-chunk launch with the merge skipped;
                              timing only -- its output is an unnormalised
                              partial buffer and is never used as a result
             Children are started in ABBA order over >=3 rounds; each child
             prints its 10 raw device-event samples per scope.
             `chunk1_merge` (1 chunk, partial buffer + merge kept) is probed for
             launch metadata and the numeric gate but is not timed.

The experiment hypothesis under test (company review, PROFILEMSA-0004): the
decode direct-output gain comes from removing online-softmax renormalisation,
not from the coupled BLOCK_SIZE_H 16 -> 8 change.  Expected: direct+H16 stays
near 0.194-0.205 ms and well below nomerge2 (~0.2289 ms).  Falsifier: direct+H16
regresses to ~0.229 ms or the direct-vs-nomerge2 gap disappears.

GCU 5 only (PCI 0000:83:00.0, UUID TS9B37120204).  Nothing is written into the
repository; all evidence goes to stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, REPO)

import torch  # noqa: E402

DEVICE = 5
EXPECTED_PCI = "0000:83:00.0"
EXPECTED_UUID = "TS9B37120204"

DECODE_SHAPE = (1, 1, 4096, 16, 96)      # (B, Q, S, KVH, QH) -- approved load
PREFILL_SHAPE = (1, 8192, 8192, 16, 96)  # dispatch-probe only, not timed
TOPK = 16
INIT_BLOCKS = 1
LOCAL_BLOCKS = 2
DECODE_SEED = 100_000   # merged #2: args.seed(0) + 100_000 for decode
PREFILL_SEED = 0        # merged #2: args.seed(0) + shape_index
ROUNDS = 3              # ABBA rounds; 2 processes per arm per round -> 6 minimum
MAX_SLOT_ATTEMPTS = 4   # re-launch a slot if a foreign process grabbed GCU 5
SAMPLES_PER_SCOPE = 10  # per child process, per scope
H1_BAND = (0.194, 0.205)   # pre-registered expectation window, milliseconds
H1_ANCHOR_MS = 0.22894     # official PROFILEMSA-0003 nomerge2 median

ENV_KEYS = (
    "FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET",
    "FLAG_ATTN_MSA_DECODE_HEAD_TILE",
    "FLAG_ATTN_MSA_DECODE_EXPERIMENT",
    "FLAG_ATTN_MSA_PACKED_K",
    "FLAG_ATTN_MSA_PHYS_PAGE",
    "FLAG_ATTN_MSA_EARLY_V_DMA",
    "TRITON_CACHE_DIR",
    "PYTHONPATH",
    "PROFILEMSA_PARENT_PID",
)

SOURCE_REL = "src/flag_attn/runtime/backend/_enflame/msa/sparse_attn.py"

# Recorded at launch time, so a probe shows the environment that produced it.
LAUNCH_ENV_KEYS = (
    "FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET",
    "FLAG_ATTN_MSA_DECODE_HEAD_TILE",
    "FLAG_ATTN_MSA_DECODE_EXPERIMENT",
    "FLAG_ATTN_MSA_EARLY_V_DMA",
)

# arm -> environment.  None means "unset", so the shipped branch is taken.
ARMS = {
    "head": {
        "FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET": None,
        "FLAG_ATTN_MSA_DECODE_HEAD_TILE": None,
        "FLAG_ATTN_MSA_DECODE_EXPERIMENT": None,
    },
    "cand_h8": {
        "FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET": "1",
        "FLAG_ATTN_MSA_DECODE_HEAD_TILE": None,
        "FLAG_ATTN_MSA_DECODE_EXPERIMENT": None,
    },
    "cand_h16": {
        "FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET": "1",
        "FLAG_ATTN_MSA_DECODE_HEAD_TILE": "16",
        "FLAG_ATTN_MSA_DECODE_EXPERIMENT": None,
    },
    "chunk1_merge": {
        "FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET": None,
        "FLAG_ATTN_MSA_DECODE_HEAD_TILE": None,
        "FLAG_ATTN_MSA_DECODE_EXPERIMENT": "chunk1_merge",
    },
    "nomerge2": {
        "FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET": None,
        "FLAG_ATTN_MSA_DECODE_HEAD_TILE": None,
        "FLAG_ATTN_MSA_DECODE_EXPERIMENT": "nomerge2",
    },
}
TIMED_ARMS = ("head", "cand_h8", "cand_h16", "nomerge2")
VALID_ARMS = ("head", "cand_h8", "cand_h16", "chunk1_merge")  # nomerge2 excluded

DECODE_KERNELS = (
    "_gqa_sparse_decode_kernel_enflame",
    "_merge_topk_attn_heads_kernel_enflame",
    "_merge_topk_attn_out_kernel_enflame",
)
PREFILL_KERNELS = (
    "_gqa_sparse_common_prefix",
    "_gqa_sparse_fwd_direct",
    "_gqa_sparse_fwd_grouped8",
)


# --------------------------------------------------------------------------
# device gate and provenance
# --------------------------------------------------------------------------
def _efsmi_row(dev: int = DEVICE) -> list[str]:
    out = subprocess.run(["efsmi", "-L"], capture_output=True, text=True, check=True).stdout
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
        rows.append({"pid": int(parts[1]), "mem_pct": parts[2], "cmd": " ".join(parts[4:])})
    return rows


def _gate_note() -> str:
    return ("efsmi 1.10.6 `pmon -i N` lists every device's processes regardless of "
            "N (verified: the same PIDs appear under -i 2, -i 3 and -i 5), so pmon "
            "rows are recorded as context and the occupancy gate is the sampled "
            "per-device USAGE of GCU 5")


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
        "python": sys.version.split()[0],
        "gate": gate,
    }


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


def provenance() -> dict:
    def git(*args):
        p = subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None
    return {
        "git_head": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_status_porcelain": git("status", "--porcelain"),
        "source_path": SOURCE_REL,
        "source_sha256": sha_of(SOURCE_REL),
        "bench_entry_sha256": sha_of("agent-results/raw/bench_72a2e4f.py"),
    }


def env_record() -> dict:
    return {k: os.environ.get(k) for k in ENV_KEYS}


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
    # Recorded deviation: the installed torch_gcu only accepts a CPU generator,
    # so the workload generator is created on the CPU with the same seed and the
    # same call order as the merged-#2 entry.  Both arms share it.
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return bench.make_data(batch, seq, kvh, nh, torch.device(f"gcu:{DEVICE}"), "bf16",
                           decode=decode, decode_qlen=qlen, randomize_pages=True,
                           generator=gen)


def decode_topk_for(bench, data, shape, topk: int = TOPK) -> torch.Tensor:
    b, qlen, seq, kvh, nh = shape
    return bench.minimax_m3_index_decode(
        data.idx_q, data.index_kv_cache, data.block_table, data.seq_lens, seq,
        topk, INIT_BLOCKS, LOCAL_BLOCKS, kvh, qlen, qlen)


def decode_topk(bench, data) -> torch.Tensor:
    return decode_topk_for(bench, data, DECODE_SHAPE, TOPK)


# --------------------------------------------------------------------------
# arm launches
# --------------------------------------------------------------------------
def apply_arm(arm: str) -> None:
    for key, value in ARMS[arm].items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    # never let a leaked measurement switch from another round ride along
    for key in ("FLAG_ATTN_MSA_PACKED_K", "FLAG_ATTN_MSA_PHYS_PAGE",
                "FLAG_ATTN_MSA_EARLY_V_DMA"):
        os.environ.pop(key, None)


def clear_arms() -> None:
    for arm in ARMS.values():
        for key in arm:
            os.environ.pop(key, None)


def launch_decode(bench, data, topk_idx, out, arm: str, kvh: int, qlen: int) -> None:
    apply_arm(arm)
    bench._call_sparse(bench.minimax_m3_sparse_attn_decode, data, topk_idx, out,
                       decode=True, max_query_len=1, num_kv_heads=kvh,
                       decode_qlen=qlen)


def capture_launches(fn, kernels: tuple[str, ...]) -> list[dict]:
    """One call, recording the real launch metadata of the given kernels."""
    import triton

    log = []
    orig = triton.runtime.jit.JITFunction.run

    def hook(inst, *a, **kw):
        name = getattr(inst, "__name__", "")
        ret = orig(inst, *a, **kw)
        if name in kernels and not kw.get("warmup", False):
            log.append({
                "kernel": name,
                "grid": list(kw["grid"]) if kw.get("grid") is not None else None,
                "NUM_TOPK_CHUNKS": kw.get("NUM_TOPK_CHUNKS"),
                "DIRECT_OUTPUT": kw.get("DIRECT_OUTPUT"),
                "BLOCK_SIZE_H": kw.get("BLOCK_SIZE_H"),
                "BLOCK_SIZE_D": kw.get("BLOCK_SIZE_D"),
                "USE_FP8": kw.get("USE_FP8"),
                "num_warps": kw.get("num_warps"),
                "num_stages": kw.get("num_stages"),
                # read at launch time: the arm environment is restored afterwards
                "env_at_launch": {k: os.environ.get(k) for k in LAUNCH_ENV_KEYS},
            })
        return ret

    triton.runtime.jit.JITFunction.run = hook
    try:
        fn()
        torch.gcu.synchronize()
    finally:
        triton.runtime.jit.JITFunction.run = orig
    return log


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
# timing helpers
# --------------------------------------------------------------------------
def _time_once(fn) -> float:
    a = torch.gcu.Event(enable_timing=True)
    z = torch.gcu.Event(enable_timing=True)
    a.record()
    fn()
    z.record()
    z.synchronize()
    return a.elapsed_time(z)


def _stats(vals: list[float]) -> dict:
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


# --------------------------------------------------------------------------
# --verify
# --------------------------------------------------------------------------
def run_verify() -> int:
    clear_arms()
    # Correctness is unaffected by neighbours, so verification records
    # occupancy instead of failing closed on it; timing paths do fail closed.
    info = bind_device(require_quiet=False)
    occupancy = _pmon()
    prov = provenance()
    print("[device]", json.dumps(info), flush=True)
    print("[device-occupancy] " + json.dumps(occupancy), flush=True)
    print("[env]", json.dumps(env_record()), flush=True)
    print("[provenance]", json.dumps(prov, sort_keys=True), flush=True)
    ok = True

    # (1) the repository's own suites, on this device, unchanged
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

    bench = load_bench()
    b, qlen, seq, kvh, nh = DECODE_SHAPE
    data = build_case(bench, DECODE_SHAPE, decode=True, seed=DECODE_SEED)
    topk_idx = decode_topk(bench, data)
    torch.gcu.synchronize()
    ref = decode_reference(data, topk_idx)
    ref_max = ref.abs().max().item()
    tol = 2e-2 + 2e-2 * ref_max
    print(f"[decode-shape] B={b} Q={qlen} S={seq} KVH={kvh} QH={nh} "
          f"q={list(data.q.shape)} kv={list(data.kv_cache.shape)} "
          f"kv_sha={sha_t(data.kv_cache)[:16]} q_sha={sha_t(data.q)[:16]} "
          f"topk_sha={sha_t(topk_idx)[:16]} ref_absmax={ref_max:.6g} "
          f"tol={tol:.5g}", flush=True)

    # (2) numeric gate for every valid arm + bitwise determinism
    produced, numerics = {}, {}
    arms_ok = True
    for arm in VALID_ARMS:
        out = torch.empty_like(data.q)
        launch_decode(bench, data, topk_idx, out, arm, kvh, qlen)
        torch.gcu.synchronize()
        produced[arm] = out.clone()
        err = (out.float().cpu() - ref).abs().max().item()
        again = torch.empty_like(data.q)
        launch_decode(bench, data, topk_idx, again, arm, kvh, qlen)
        torch.gcu.synchronize()
        bitwise = bool(torch.equal(out, again))
        finite = bool(torch.isfinite(out).all())
        numerics[arm] = {
            "sha": sha_t(out),
            "finite": finite,
            "max_abs_err_vs_fp64": round(err, 8),
            "rel_err_vs_fp64": round(err / ref_max, 6),
            "repeat_bitwise_equal": bitwise,
            "env": ARMS[arm],
        }
        passed = finite and err <= tol and bitwise
        arms_ok &= passed
        print(f"[decode-{arm}] finite={finite} max_abs_err_vs_fp64={err:.6g} "
              f"rel={err / ref_max:.3g} tol={tol:.4g} repeat_bitwise={bitwise} "
              f"sha={sha_t(out)}", flush=True)
    ok &= arms_ok

    drift = {}
    for arm in VALID_ARMS:
        if arm == "head":
            continue
        d = (produced[arm].float() - produced["head"].float()).abs().max().item()
        drift[f"{arm}_vs_head"] = {"max_abs": round(d, 8),
                                   "bitwise_equal": bool(torch.equal(produced[arm],
                                                                    produced["head"]))}
    tile_drift = (produced["cand_h16"].float()
                  - produced["cand_h8"].float()).abs().max().item()
    drift["cand_h16_vs_cand_h8"] = {"max_abs": round(tile_drift, 8),
                                    "bitwise_equal": bool(torch.equal(
                                        produced["cand_h16"], produced["cand_h8"]))}
    drift_ok = all(v["max_abs"] <= tol for v in drift.values())
    ok &= drift_ok
    print("[decode-drift] " + json.dumps(drift, sort_keys=True), flush=True)

    # nomerge2 is measured for attribution only; its output must stay invalid.
    nm = torch.empty_like(data.q)
    launch_decode(bench, data, topk_idx, nm, "nomerge2", kvh, qlen)
    torch.gcu.synchronize()
    nm_err = (nm.float().cpu() - ref).abs().max().item()
    print(f"[decode-nomerge2] finite={bool(torch.isfinite(nm).all())} "
          f"max_abs_err_vs_fp64={nm_err:.6g} rel={nm_err / ref_max:.3g} "
          f"valid_result=False", flush=True)

    # (3) real dispatch metadata: only the intended constexpr may differ
    meta = {}
    for arm in ARMS:
        out = torch.empty_like(data.q)
        log = capture_launches(
            lambda a=arm: launch_decode(bench, data, topk_idx, out, a, kvh, qlen),
            DECODE_KERNELS)
        meta[arm] = log
        print(f"[dispatch-{arm}] " + json.dumps(log, sort_keys=True), flush=True)

    def one(log, name):
        hit = [x for x in log if x["kernel"] == name]
        return hit[0] if hit else None

    head = one(meta["head"], "_gqa_sparse_decode_kernel_enflame")
    merge = one(meta["head"], "_merge_topk_attn_heads_kernel_enflame")
    h8 = one(meta["cand_h8"], "_gqa_sparse_decode_kernel_enflame")
    h16 = one(meta["cand_h16"], "_gqa_sparse_decode_kernel_enflame")
    h8_merge = one(meta["cand_h8"], "_merge_topk_attn_heads_kernel_enflame")
    h16_merge = one(meta["cand_h16"], "_merge_topk_attn_heads_kernel_enflame")
    c1 = one(meta["chunk1_merge"], "_gqa_sparse_decode_kernel_enflame")
    c1_merge = one(meta["chunk1_merge"], "_merge_topk_attn_heads_kernel_enflame")
    nm2 = one(meta["nomerge2"], "_gqa_sparse_decode_kernel_enflame")
    nm2_merge = one(meta["nomerge2"], "_merge_topk_attn_heads_kernel_enflame")

    head_ok = (head is not None and head["NUM_TOPK_CHUNKS"] == 2
               and head["DIRECT_OUTPUT"] is False and head["BLOCK_SIZE_H"] == 16
               and head["grid"] == [2, 16] and merge is not None
               and head["env_at_launch"]["FLAG_ATTN_MSA_DECODE_HEAD_TILE"] is None)
    h8_ok = (h8 is not None and h8["NUM_TOPK_CHUNKS"] == 1
             and h8["DIRECT_OUTPUT"] is True and h8["BLOCK_SIZE_H"] == 8
             and h8["grid"] == [1, 16] and h8_merge is None)
    h16_ok = (h16 is not None and h16["NUM_TOPK_CHUNKS"] == 1
              and h16["DIRECT_OUTPUT"] is True and h16["BLOCK_SIZE_H"] == 16
              and h16["grid"] == [1, 16] and h16_merge is None)
    # the only difference between the two direct arms must be BLOCK_SIZE_H
    single_var = False
    if h8 is not None and h16 is not None:
        keys = ("grid", "NUM_TOPK_CHUNKS", "DIRECT_OUTPUT", "BLOCK_SIZE_D",
                "USE_FP8", "num_warps", "num_stages")
        single_var = (all(h8[k] == h16[k] for k in keys)
                      and h8["BLOCK_SIZE_H"] == 8 and h16["BLOCK_SIZE_H"] == 16)
    c1_ok = (c1 is not None and c1["NUM_TOPK_CHUNKS"] == 1
             and c1["DIRECT_OUTPUT"] is False and c1["BLOCK_SIZE_H"] == 16
             and c1_merge is not None)
    nm2_ok = (nm2 is not None and nm2["NUM_TOPK_CHUNKS"] == 2
              and nm2["DIRECT_OUTPUT"] is False and nm2_merge is None)
    ok &= head_ok and h8_ok and h16_ok and c1_ok and nm2_ok and single_var
    print(f"[dispatch-decode] head(chunks={head and head['NUM_TOPK_CHUNKS']},"
          f"h={head and head['BLOCK_SIZE_H']},merge={merge is not None}) "
          f"h8(chunks={h8 and h8['NUM_TOPK_CHUNKS']},h={h8 and h8['BLOCK_SIZE_H']},"
          f"merge={h8_merge is not None}) "
          f"h16(chunks={h16 and h16['NUM_TOPK_CHUNKS']},h={h16 and h16['BLOCK_SIZE_H']},"
          f"merge={h16_merge is not None}) single_var={single_var} "
          f"chunk1_merge(merge={c1_merge is not None}) "
          f"nomerge2(chunks={nm2 and nm2['NUM_TOPK_CHUNKS']},"
          f"merge={nm2_merge is not None})", flush=True)

    # (4) scope: the switch must not touch the shipped topk<=4 group-8 path.
    # (1,1,4096,16,128) is group_size 8, topk 4, total_q*num_kv_heads = 16, so
    # the *original* rule already selects the direct path with BLOCK_SIZE_H=8.
    # With FLAG_ATTN_MSA_DECODE_HEAD_TILE=16 alone the launch must stay H8,
    # i.e. the override is confined to the extended (topk > 4) direct path.
    clear_arms()
    off_shape = (1, 1, 4096, 16, 128)
    off = build_case(bench, off_shape, decode=True, seed=DECODE_SEED)
    off_tk = decode_topk_for(bench, off, off_shape, 4)
    off_out = torch.empty_like(off.q)
    os.environ["FLAG_ATTN_MSA_DECODE_HEAD_TILE"] = "16"
    try:
        off_log = capture_launches(
            lambda: bench._call_sparse(bench.minimax_m3_sparse_attn_decode, off,
                                       off_tk, off_out, decode=True,
                                       max_query_len=1, num_kv_heads=16,
                                       decode_qlen=1),
            DECODE_KERNELS)
    finally:
        clear_arms()
    off_k = one(off_log, "_gqa_sparse_decode_kernel_enflame")
    off_ok = (off_k is not None and off_k["DIRECT_OUTPUT"] is True
              and off_k["BLOCK_SIZE_H"] == 8 and off_k["NUM_TOPK_CHUNKS"] == 1
              and off_k["env_at_launch"]["FLAG_ATTN_MSA_DECODE_HEAD_TILE"] == "16")
    ok &= off_ok
    print("[dispatch-offscope] " + json.dumps(off_log, sort_keys=True), flush=True)

    # (5) prefill default dispatch is untouched by this round
    pb, pq, ps, pkh, pnh = PREFILL_SHAPE
    pdata = build_case(bench, PREFILL_SHAPE, decode=False, seed=PREFILL_SEED)
    scores = bench.minimax_m3_index_score(
        pdata.idx_q, pdata.index_kv_cache, pdata.block_table, pdata.cu_q,
        pdata.seq_lens, pdata.prefix_lens, ps, ps, pkh)
    ptk = bench.minimax_m3_index_topk(
        scores, pdata.cu_q, pdata.prefix_lens, ps, TOPK, INIT_BLOCKS, LOCAL_BLOCKS)
    pout = torch.empty_like(pdata.q)
    clear_arms()
    pre_log = capture_launches(
        lambda: bench._call_sparse(bench.minimax_m3_sparse_attn, pdata, ptk, pout,
                                   decode=False, max_query_len=ps,
                                   num_kv_heads=pkh, decode_qlen=1),
        PREFILL_KERNELS)
    pd = one(pre_log, "_gqa_sparse_fwd_direct")
    pre_ok = (pd is not None and pd["grid"] == [ps, pkh, 1]
              and pd["BLOCK_SIZE_H"] == 8
              and pd["env_at_launch"]["FLAG_ATTN_MSA_EARLY_V_DMA"] is None)
    ok &= pre_ok
    print("[dispatch-prefill] " + json.dumps(pre_log, sort_keys=True), flush=True)

    print(f"[verify-checks] pytest_ok={pytest_ok} decode_arms={arms_ok} "
          f"decode_drift={drift_ok} dispatch_head={head_ok} dispatch_h8={h8_ok} "
          f"dispatch_h16={h16_ok} single_variable={single_var} "
          f"dispatch_chunk1={c1_ok} dispatch_nomerge2={nm2_ok} "
          f"dispatch_offscope={off_ok} dispatch_prefill={pre_ok}", flush=True)
    print("[verify]", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


# --------------------------------------------------------------------------
# --benchmark: one arm per fresh process, ABBA order
# --------------------------------------------------------------------------
def _decode_child(arm: str) -> int:
    apply_arm(arm)
    info = bind_device(require_quiet=True)
    prov = provenance()
    bench = load_bench()
    b, qlen, seq, kvh, nh = DECODE_SHAPE
    data = build_case(bench, DECODE_SHAPE, decode=True, seed=DECODE_SEED)
    topk_idx = decode_topk(bench, data)
    out = torch.empty_like(data.q)
    torch.gcu.synchronize()

    def index_only():
        decode_topk(bench, data)

    def attn():
        launch_decode(bench, data, topk_idx, out, arm, kvh, qlen)

    def chain():
        tk = decode_topk(bench, data)
        launch_decode(bench, data, tk, out, arm, kvh, qlen)

    scopes = {"index_decode": index_only, "attention_decode": attn,
              "full_step": chain}
    for _ in range(20):
        for fn in scopes.values():
            fn()
    torch.gcu.synchronize()

    samples = {k: [] for k in scopes}
    names = list(scopes)
    for i in range(SAMPLES_PER_SCOPE):
        order = names[i % len(names):] + names[:i % len(names)]
        for name in order:
            t = _time_once(scopes[name])
            samples[name].append(t)
        # keep the output of the last real call for the numeric record
        if i == SAMPLES_PER_SCOPE - 1:
            scopes["full_step"]()
            torch.gcu.synchronize()
    # Fail closed if a foreign process joined GCU 5 while we were timing: the
    # samples would no longer describe an exclusive card.
    end_gate = _gate(require_quiet=False)
    if not end_gate["device_idle"]:
        print("[decode-child-contended] " + json.dumps(end_gate), flush=True)
        return 4

    # The merged-#2 entry's own timing function, for the same three scopes.
    orig = {name: round(float(bench.bench_fn(fn, 200, 300)), 5)
            for name, fn in scopes.items()}
    out_sha = sha_t(out)
    print("[decode-child] " + json.dumps({
        "arm": arm,
        "env": ARMS[arm],
        "device": {k: info[k] for k in ("device", "pci", "uuid")},
        "source_sha256": prov["source_sha256"],
        "git_head": prov["git_head"],
        "git_status_porcelain": prov["git_status_porcelain"],
        "shape": {"B": b, "Q": qlen, "S": seq, "KVH": kvh, "QH": nh},
        "protocol": {"timing": "torch.gcu.Event", "samples_per_scope":
                     SAMPLES_PER_SCOPE, "warmup_calls": 60},
        "scopes": {k: _stats(v) for k, v in samples.items()},
        "kv_sha": sha_t(data.kv_cache)[:16],
        "q_sha": sha_t(data.q)[:16],
        "topk_sha": sha_t(topk_idx)[:16],
        "orig_do_bench": orig,
        "gate_after": end_gate,
        "out_sha": out_sha,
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
    print(f"[workload] entry=agent-results/raw/bench_72a2e4f.py "
          f"(= benchmark/minimax_sparse_attention_benchmark.py@72a2e4f, "
          f"sha256={prov['bench_entry_sha256']}) dtype=bf16 head_dim=128 "
          f"topk={TOPK} init/local={INIT_BLOCKS}/{LOCAL_BLOCKS} "
          f"seed={DECODE_SEED} shape={DECODE_SHAPE} "
          f"rounds={ROUNDS} samples/arm/scope={2 * ROUNDS} timing=torch.gcu.Event "
          f"scope=index_decode|attention_decode|full_step", flush=True)

    results = {"provenance": prov, "device": info}
    b, qlen, seq, kvh, nh = DECODE_SHAPE
    data = build_case(bench, DECODE_SHAPE, decode=True, seed=DECODE_SEED)
    topk_idx = decode_topk(bench, data)
    torch.gcu.synchronize()
    ref = decode_reference(data, topk_idx)
    ref_max = ref.abs().max().item()
    tol = 2e-2 + 2e-2 * ref_max
    print(f"[decode-shape] B={b} Q={qlen} S={seq} KVH={kvh} QH={nh} "
          f"q={list(data.q.shape)} kv={list(data.kv_cache.shape)} "
          f"kv_sha={sha_t(data.kv_cache)[:16]} q_sha={sha_t(data.q)[:16]} "
          f"ref_absmax={ref_max:.6g} tol={tol:.5g}", flush=True)

    # numeric gate on the very input that is timed, before any timing
    numerics = {}
    for arm in VALID_ARMS:
        out = torch.empty_like(data.q)
        launch_decode(bench, data, topk_idx, out, arm, kvh, qlen)
        torch.gcu.synchronize()
        err = (out.float().cpu() - ref).abs().max().item()
        numerics[arm] = {"sha": sha_t(out), "finite": bool(torch.isfinite(out).all()),
                         "max_abs_err_vs_fp64": round(err, 8),
                         "rel_err_vs_fp64": round(err / ref_max, 6),
                         "pass": bool(torch.isfinite(out).all()) and err <= tol}
    nm = torch.empty_like(data.q)
    launch_decode(bench, data, topk_idx, nm, "nomerge2", kvh, qlen)
    torch.gcu.synchronize()
    nm_err = (nm.float().cpu() - ref).abs().max().item()
    numerics["nomerge2"] = {
        "sha": sha_t(nm), "finite": bool(torch.isfinite(nm).all()),
        "max_abs_err_vs_fp64": round(nm_err, 8),
        "rel_err_vs_fp64": round(nm_err / ref_max, 6),
        "pass": False,
        "note": "measurement-only arm: merge skipped, output is an unnormalised "
                "partial buffer and is not a valid result",
    }
    gate_ok = all(numerics[a]["pass"] for a in VALID_ARMS)
    print("[decode-numerics] " + json.dumps(numerics, sort_keys=True), flush=True)
    print(f"[decode-gate] valid_arms_pass={gate_ok} "
          f"tolerance=atol2e-2,rtol2e-2(ref_absmax)", flush=True)
    results["numerics"] = numerics
    results["numeric_gate_pass"] = gate_ok

    # dispatch metadata of the very arms being timed
    dispatch = {}
    for arm in ARMS:
        out = torch.empty_like(data.q)
        dispatch[arm] = capture_launches(
            lambda a=arm: launch_decode(bench, data, topk_idx, out, a, kvh, qlen),
            DECODE_KERNELS)
    results["dispatch"] = dispatch
    probe_ok = True
    for arm in ("head", "cand_h8", "cand_h16", "nomerge2", "chunk1_merge"):
        print(f"[dispatch-{arm}] " + json.dumps(dispatch[arm], sort_keys=True),
              flush=True)
    got = {a: [(x["kernel"], tuple(x["grid"] or []), x["NUM_TOPK_CHUNKS"],
                x["BLOCK_SIZE_H"], x["DIRECT_OUTPUT"]) for x in dispatch[a]]
           for a in ARMS}
    probe_ok &= got["head"] == [
        ("_gqa_sparse_decode_kernel_enflame", (2, 16), 2, 16, False),
        ("_merge_topk_attn_heads_kernel_enflame", (1, 48), 2, 2, None)]
    probe_ok &= got["cand_h8"] == [
        ("_gqa_sparse_decode_kernel_enflame", (1, 16), 1, 8, True)]
    probe_ok &= got["cand_h16"] == [
        ("_gqa_sparse_decode_kernel_enflame", (1, 16), 1, 16, True)]
    probe_ok &= got["nomerge2"] == [
        ("_gqa_sparse_decode_kernel_enflame", (2, 16), 2, 16, False)]
    probe_ok &= got["chunk1_merge"] == [
        ("_gqa_sparse_decode_kernel_enflame", (1, 16), 1, 16, False),
        ("_merge_topk_attn_heads_kernel_enflame", (1, 48), 1, 2, None)]
    print(f"[dispatch-gate] every arm matches its documented launch="
          f"{probe_ok}", flush=True)
    results["dispatch_gate_pass"] = probe_ok

    # ---- fresh process per arm, ABBA order over the rounds ----
    py = sys.executable
    me = os.path.abspath(__file__)
    children = []
    for r in range(ROUNDS):
        order = list(TIMED_ARMS) + list(reversed(TIMED_ARMS))
        if r % 2:
            order = list(reversed(order))
        for arm in order:
            env = dict(os.environ)
            env["PROFILEMSA_PARENT_PID"] = str(os.getpid())
            clear_arm_env = {k: None for k in ENV_KEYS if k.startswith("FLAG_ATTN_MSA")}
            for k in clear_arm_env:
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
                busy = "GCU 5 is busy" in (proc.stderr or "")
                print(f"[decode-child-retry] arm={arm} attempt={attempts} "
                      f"exit={proc.returncode} busy={busy} "
                      f"stderr_tail={(proc.stderr or '').strip().splitlines()[-1:] }",
                      flush=True)
                if not busy and attempts >= 2:
                    print("[decode-child-fail] arm=", arm, "exit=", proc.returncode,
                          proc.stdout[-600:], proc.stderr[-600:], flush=True)
                    return 1
            if rec is None:
                print(f"[decode-child-fail] arm={arm} exhausted "
                      f"{MAX_SLOT_ATTEMPTS} attempts under contention", flush=True)
                return 1
            rec["attempts"] = attempts
            rec["round"] = r
            rec["position"] = len(children) % len(order)
            children.append(rec)
            print("[decode-arm] " + json.dumps({
                "round": r, "position": rec["position"], "arm": arm,
                "scopes": {k: v["median"] for k, v in rec["scopes"].items()},
            }, sort_keys=True), flush=True)

    # ---- aggregate, and keep the per-round picture for the slot check ----
    scopes = ("index_decode", "attention_decode", "full_step")
    agg = {}
    for arm in TIMED_ARMS:
        recs = [(i, c) for i, c in enumerate(children) if c["arm"] == arm]
        agg[arm] = {}
        for sc in scopes:
            vals = [v for _, c in recs for v in c["scopes"][sc]["samples"]]
            agg[arm][sc] = _stats(vals)
            agg[arm][sc]["consumer_processes"] = [i for i, _ in recs]
            agg[arm][sc]["per_process_median"] = [
                c["scopes"][sc]["median"] for _, c in recs]
            agg[arm][sc]["per_process_do_bench"] = [
                c["orig_do_bench"][sc] for _, c in recs]
    base = agg["head"]
    for arm in TIMED_ARMS:
        for sc in scopes:
            agg[arm][sc].update(_delta(agg[arm][sc], base[sc]))
    # position bias: first half vs second half of each ABBA round
    bias = {}
    for arm in TIMED_ARMS:
        halves = {"a": [], "b": []}
        for c in children:
            if c["arm"] != arm:
                continue
            key = "a" if c["position"] < len(TIMED_ARMS) else "b"
            halves[key].extend(c["scopes"]["attention_decode"]["samples"])
        if halves["a"] and halves["b"]:
            ma, mb = statistics.median(halves["a"]), statistics.median(halves["b"])
            bias[arm] = {"first_half_median": round(ma, 5),
                         "second_half_median": round(mb, 5),
                         "slot_bias_pct": round(100 * (mb / ma - 1), 2)}
    results["arms"] = agg
    results["slot_bias_attention_decode"] = bias

    print("[decode-summary] " + json.dumps(
        {a: {sc: {k: agg[a][sc][k] for k in
                  ("median", "min", "max", "stdev", "n", "delta_ms", "delta_pct")}
             for sc in scopes} for a in TIMED_ARMS}, sort_keys=True), flush=True)
    print("[decode-slot-bias] " + json.dumps(bias, sort_keys=True), flush=True)
    for arm in TIMED_ARMS:
        for sc in scopes:
            print(f"[samples] arm={arm} scope={sc} "
                  f"samples={agg[arm][sc]['samples']}", flush=True)

    # ---- H1 verdict, computed from the measured medians ----
    m = {a: agg[a]["attention_decode"]["median"] for a in TIMED_ARMS}
    h8, h16, nm2, head = m["cand_h8"], m["cand_h16"], m["nomerge2"], m["head"]
    tile_cost = h16 - h8
    direct_vs_nomerge = nm2 - h16
    h1 = {
        "shape": {"B": b, "Q": qlen, "S": seq, "KVH": kvh, "QH": nh, "topk": TOPK},
        "medians_ms": {k: round(v, 5) for k, v in m.items()},
        "pre_registered_band_ms": list(H1_BAND),
        "anchor_nomerge2_ms": H1_ANCHOR_MS,
        "tile_cost_h16_minus_h8_ms": round(tile_cost, 5),
        "tile_cost_pct_of_h8": round(100 * (h16 / h8 - 1), 2) if h8 else None,
        "direct_gap_vs_nomerge2_ms": round(direct_vs_nomerge, 5),
        "h16_in_band": bool(H1_BAND[0] <= h16 <= H1_BAND[1]),
        "h16_vs_nomerge2_ratio": round(h16 / nm2, 4) if nm2 else None,
        "criteria": {
            "supported": ("h16 <= 0.215 ms AND (nomerge2 - h16) >= 0.015 ms: "
                          "normalisation, not the tile size, carries the gain"),
            "falsified": ("h16 >= 0.225 ms OR (nomerge2 - h16) <= 0.005 ms: "
                          "tile size / occupancy explains the gain"),
            "otherwise": "inconclusive band: report the distances, no claim",
        },
    }
    if h16 <= 0.215 and direct_vs_nomerge >= 0.015:
        h1["verdict"] = "supported"
        h1["reading"] = ("direct+H16 keeps the direct-output advantage over the "
                         "2-chunk no-merge arm; the H16->H8 coupling is not what "
                         "produces the gain")
    elif h16 >= 0.225 or direct_vs_nomerge <= 0.005:
        h1["verdict"] = "falsified"
        h1["reading"] = ("direct+H16 loses the direct-output advantage, so the "
                         "BLOCK_SIZE_H 16->8 change (occupancy/MMA shape) is part "
                         "of the gain and H1 as stated does not hold")
    else:
        h1["verdict"] = "inconclusive"
        h1["reading"] = ("the measured pair sits between the two pre-registered "
                         "branches; no directional claim is made")
    results["h1"] = h1
    print("[decode-h1] " + json.dumps(h1, sort_keys=True), flush=True)

    # fastest correct arm of this shape, and its distance from the shipped path
    # only arms that were actually timed can be "the fastest correct arm";
    # chunk1_merge passed the numeric gate but was not on the timing grid.
    fastest = min(TIMED_ARMS, key=lambda a: agg[a]["attention_decode"]["median"])
    orig_med = {a: statistics.median(agg[a]["attention_decode"]["per_process_do_bench"])
                for a in TIMED_ARMS}
    decision = {
        "fastest_correct_arm": fastest,
        "timed_valid_arms": [a for a in TIMED_ARMS if a in VALID_ARMS],
        "numeric_gate_only_arms": [a for a in VALID_ARMS if a not in TIMED_ARMS],
        "fastest_correct_ms": agg[fastest]["attention_decode"]["median"],
        "shipped_head_ms": agg["head"]["attention_decode"]["median"],
        "shipped_minus_fastest_ms": round(
            agg["head"]["attention_decode"]["median"]
            - agg[fastest]["attention_decode"]["median"], 5),
        "original_protocol_medians_ms": {k: round(v, 5) for k, v in orig_med.items()},
        "adopt_default": False,
        "adoption_note": ("the candidate stays opt-in: this round tests an "
                          "attribution hypothesis, and a default-dispatch change "
                          "needs the separate single-change review"),
        "evidence_class": ("same entry, same input, same device, fresh process, "
                          "ABBA interleaved; original entry timer reported next "
                          "to the harness timer"),
    }
    results["paired_decision"] = decision
    print("[paired-decision] " + json.dumps(decision, sort_keys=True), flush=True)

    # ---- original-protocol reproduction of the same two stages ----
    # The merged-#2 entry's own do_bench(warmup=200, rep=300, median) is run
    # for the shipped dispatch only, so the "original benchmark" numbers in the
    # report are produced by the original entry and not by this harness.
    def do_bench(fn):
        return float(bench.bench_fn(fn, 200, 300))

    clear_arms()
    out = torch.empty_like(data.q)

    def head_index():
        decode_topk(bench, data)

    def head_attn():
        bench._call_sparse(bench.minimax_m3_sparse_attn_decode, data, topk_idx, out,
                           decode=True, max_query_len=1, num_kv_heads=kvh,
                           decode_qlen=qlen)

    def head_chain():
        head_index()
        head_attn()

    head_attn()
    torch.gcu.synchronize()
    original = {
        "protocol": "triton.testing.do_bench(warmup=200, rep=300, return_mode=median)",
        "entry": "benchmark/minimax_sparse_attention_benchmark.py@72a2e4f",
        "arm": "head (shipped dispatch, no environment switch)",
        "index_decode_ms": round(do_bench(head_index), 5),
        "attention_decode_ms": round(do_bench(head_attn), 5),
        "full_step_ms": round(do_bench(head_chain), 5),
    }
    print("[original-protocol] " + json.dumps(original, sort_keys=True), flush=True)
    results["original_protocol_head"] = original

    print("[benchmark] " + json.dumps(results, sort_keys=True), flush=True)
    ok = gate_ok and probe_ok
    print("[benchmark-status]", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify", action="store_true")
    g.add_argument("--benchmark", action="store_true")
    g.add_argument("--decode-arm", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.decode_arm:
        return _decode_child(args.decode_arm)
    return run_verify() if args.verify else run_benchmark()


if __name__ == "__main__":
    raise SystemExit(main())
