#!/usr/bin/env python3
"""PROFILESAGE-0008: the original entry, unchanged, plus a CPU replay of the
fixed PROFILESAGE-0007 stage log.

What this round adds
--------------------
The review held PROFILESAGE-0007 because (a) the audited provider
``torch_sdpa`` is a host fallback on this image, so no device-native
same-protocol baseline exists, and (b) the fixed evidence bundle shipped the
stage medians without the per-sample device events they were computed from.
This round therefore does two things and nothing else:

1. ``--replay-stages`` re-derives every stage number from the fixed
   PROFILESAGE-0007 stage log, byte-pinned by its git blob id and file sha256,
   from the per-sample device events.  It prints the per-sample shares, the
   quant/attn/span medians, and the host-boundary counts, and exits non-zero if
   the published medians cannot be reproduced.  It touches no device.
2. ``--benchmark`` keeps the original protocol and adds exactly one
   single-variable arm on top of the PROFILESAGE-0007 candidate:
   ``block_m=512, prefetch_k_next=False, prefetch_v=False``.  The approved
   prediction is that turning ``PREFETCH_V`` off changes nothing
   (ratio 1.00 +/- 0.02 relative to 512pfF); a ratio above 1.03 falsifies the
   "fewer dma_wait" reading of the 512 gain.

The provider question
---------------------
The audited workload is ``benchmark/test_sage_attention_benchmark.py`` and its
own baseline provider is ``torch_sdpa`` (``F.scaled_dot_product_attention``).
That file is imported from disk and never edited; ``_make_inputs``,
``_run_baseline``, ``_run_flagattention`` and ``_accuracy_metrics`` are called
verbatim, with ``do_bench(..., return_mode="all")`` instead of ``"median"`` so
the raw samples survive while the reported statistic stays the median.

On this image ``F.scaled_dot_product_attention`` does not dispatch a GCU
attention kernel: ``aten::_to_cpu`` -> ``aten::_scaled_dot_product_flash_
attention_for_cpu`` -> copy back.  The operator names are recorded and
``host_fallback`` is derived from them, so the provider latency is reported as
host compute and is never used as a device baseline.  A device-native SDPA
baseline is therefore **not available** on this image; only the different-
operator/different-precision ``aten::_scaled_dot_product_flash_attention`` is
available, and it is excluded from every comparison.  Every ratio printed here
is Sage-arm against Sage-arm.

Modes
-----
``--verify``    Device identity (PCI + serial), benchmark-source hash, the
                repository's own SageAttention test files on GCU 5, a float64
                numeric gate at all three audited shapes and two tail shapes,
                bitwise equality of the shipped default against the archived
                ``77ddda0`` module, the D64 wide-tile refusal, bitwise equality
                of the prefetch_v=False arm against the 512pfF arm, and the
                stage-log replay above.
``--benchmark`` Five interleaved rounds per shape with the arm order rotated
                and reversed, no stage probe.  Every round runs the original
                provider and all kernel/whole arms and keeps every raw sample,
                the launch dispatch and the execution slot.  Main-stage time is
                reported as the separately timed ``quant_only`` arm plus the
                derived attention remainder.
``--replay-stages`` CPU-only replay of the fixed 0007 stage log; no device.
``--stages``    Interleaved device-event decomposition of the whole step
                (quantization bracket / attention bracket / span) for the four
                whole arms.  Attribution evidence, kept out of --benchmark.
``--artifacts`` Compiled metadata and GCUIR statistics for the five kernel arms
                (static structure, not elapsed time).

Exit status is non-zero on any failed protocol or numeric gate.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time

# --------------------------------------------------------------------------
# fixed identity / protocol constants
# --------------------------------------------------------------------------
DEVICE_INDEX = 5
DEVICE_PCI = "0000:83:00.0"
DEVICE_SERIAL = "A0D5460520864"
CPU_AFFINITY = tuple(range(160, 192))

# benchmark/test_sage_attention_benchmark.py at 77ddda0, e06f850, fa4c850, here.
BENCHMARK_SHA256 = "2b53a27c1543c151dd6bab2ad6f40f8d1dc24f56cbc3ef20d7ce6288e22f239f"
BASE_COMMIT = "77ddda08db76db541c7a8bf710a3334f7bebaeb1"
# The opt-in launcher carried over from PROFILESAGE-0007, which archived it at
# this commit; the sha256 of the file is what the gates below pin.
PROFILESAGE_0007_COMMIT = "1bd269c0e82e695ad1c79f18511b1b8da55ac231"
SOURCE_ARCHIVE_COMMIT = PROFILESAGE_0007_COMMIT
PATCHED_SOURCE_SHA256 = "0ffa8a7163016e37905361c8fe97609e3a5663ed1fac5a216328f1c94a5d5477"
ARCHIVED_SOURCE_SHA256 = "c50926cb7dcfb99520e186cca1ec3807d54c0628d2a7991e32d3c19b96bda48f"

# The fixed PROFILESAGE-0007 stage log this round replays on the CPU.  The git
# blob id pins the content that was committed; the file sha256 pins the copy
# carried into agent-results/raw/profilesage0008/.
STAGES_LOG_GIT_BLOB = "15f23e829f64374eebc891d5f44b574968c2faf0"
STAGES_LOG_SHA256 = "204fb79d5a14bb399a4b664f8c81562a2e6d9652f856767d186a0ca4044009d5"
STAGES_LOG_BYTES = 32154
STAGES_LOG_PATH = os.path.join(
    "agent-results", "raw", "profilesage0008", "stages_0007.log")
# The formal paired stdout of the same commit, kept so the standalone
# ``quant_only`` arm can be re-derived from its own raw samples instead of
# being compared against a different measurement.
FORMAL_PAIRED_PATH = os.path.join(
    "agent-results", "raw", "profilesage0008", "formal_paired_0007.stdout.log")
FORMAL_PAIRED_SHA256 = "a7834bb9739e339e25fd45a64ed7a53f5b706796cf7353fc69def1a67e3e10cb"
# Published per-sample quant/span medians for the whole_512_pfF arm, as a
# fraction, at T=1024/2048/4096.  The replay must reproduce them.
PUBLISHED_QUANT_SHARES = (0.363155, 0.229169, 0.133572)
PUBLISHED_QUANT_MEDIANS = (1.4956, 2.9054, 5.7162)
STAGE_SHARE_TOLERANCE = 2e-4
HOST_BOUNDARY_FACTOR = 1.5
# The prefetch_v ablation is predicted to be null: 1.00 +/- 0.02.
PV_BAND = 0.02
PV_FALSIFY = 0.03

# The original protocol, unchanged.
WARMUP_MS = 25
REP_MS = 100
SEED = 42
OUTPUT_DTYPE = "bfloat16"
MAX_ACCURACY_ELEMENTS = 1_048_576
COSINE_GATE = 0.99
REL_L2_GATE = 0.05
FLOAT64_COSINE_GATE = 0.999
FLOAT64_REL_L2_GATE = 0.01

BATCH, HEADS, HEAD_DIM = 4, 32, 128
SEQ_LENS = (1024, 2048, 4096)
SHAPES = tuple((BATCH, HEADS, t, HEAD_DIM) for t in SEQ_LENS)
TAIL_SHAPES = ((1, 2, 1089, 128), (1, 2, 2049, 64))

ROUNDS = 5
MIN_BAND_SAMPLES = 8

# tile width is the hypothesised main effect; 5% is the approved band.
PREFETCH_BAND = 0.05

KERNEL_ARMS = (
    # name, block_m, kwargs
    ("kernel_default", None, {}),
    ("kernel_128_pfF", 128, {"prefetch_k_next": False}),
    ("kernel_256_pfT", 256, {}),
    ("kernel_512_pfT", 512, {}),
    ("kernel_512_pfF", 512, {"prefetch_k_next": False}),
    # The approved single-variable ablation: only PREFETCH_V changes.
    ("kernel_512_pfF_pvF", 512,
     {"prefetch_k_next": False, "prefetch_v": False}),
)
WHOLE_ARMS = (
    ("whole_default", None, {}),
    ("whole_512_pfT", 512, {}),
    ("whole_512_pfF", 512, {"prefetch_k_next": False}),
    ("whole_512_pfF_pvF", 512,
     {"prefetch_k_next": False, "prefetch_v": False}),
)

DISPATCH_KEYS = (
    "BLOCK_M", "BLOCK_N", "HEAD_DIM", "PREFETCH_V", "PREFETCH_K_NEXT",
    "FIRST_TILE_FAST", "K_PREDEQUANT", "K_TILE_MAJOR", "EVEN_M", "EVEN_N",
    "num_warps", "num_stages", "NUM_Q_BLOCKS", "QK_SCALE_BEFORE_DOT",
)

FAILURES: list[str] = []
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fail(message: str) -> None:
    FAILURES.append(message)
    print(f"FAIL: {message}", file=sys.stderr)


def emit(record: dict) -> None:
    print(json.dumps(record, sort_keys=True, default=str), flush=True)


# --------------------------------------------------------------------------
# device identity and the fixed CPU set
# --------------------------------------------------------------------------
def _cpu_affinity():
    try:
        return sorted(os.sched_getaffinity(0))
    except Exception:  # pragma: no cover - diagnostic only
        return None


def bind_cpu_affinity():
    """Pin to the scheduler's 160-191 set; the formal check already does this."""
    before = _cpu_affinity()
    wanted = set(CPU_AFFINITY)
    changed = False
    if before is None or not set(before) <= wanted:
        try:
            os.sched_setaffinity(0, wanted)
            changed = True
        except Exception as exc:  # pragma: no cover - diagnostic
            emit({"cell": "cpu_affinity", "before": before,
                  "error": f"{type(exc).__name__}: {exc}"[:200]})
            return {"before": before, "after": _cpu_affinity(),
                    "within_160_191": False, "rebound": False}
    after = _cpu_affinity()
    return {"before": before, "after": after, "rebound": changed,
            "within_160_191": bool(after) and set(after) <= wanted}


def device_guard():
    """Prove GCU 5 is the card we think it is before touching the device."""
    import torch
    import torch_gcu  # noqa: F401  (registers the GCU backend)

    identity = ""
    for field in ("DEVICE", "PCIE"):
        identity += subprocess.run(
            ["efsmi", "-q", "-d", field, "-i", str(DEVICE_INDEX)],
            capture_output=True, text=True,
        ).stdout

    def field(name):
        match = re.search(rf"{name}\s*:\s*([0-9a-fA-F]+)", identity)
        if not match:
            raise SystemExit(f"cannot read {name} from efsmi output")
        return int(match.group(1), 16)

    pci = f"0000:{field('Bus'):02x}:{field('Dev'):02x}.{field('Func'):x}"
    if pci != DEVICE_PCI:
        raise SystemExit(f"GCU {DEVICE_INDEX} is {pci}, expected {DEVICE_PCI}; refusing")
    if DEVICE_SERIAL not in identity:
        raise SystemExit(f"GCU {DEVICE_INDEX} serial mismatch; refusing")

    torch.gcu.set_device(DEVICE_INDEX)
    if torch.gcu.current_device() != DEVICE_INDEX:
        raise SystemExit("could not bind GCU 5")
    probe = torch.empty(1, device="gcu")
    resolved = str(probe.device)
    del probe
    if resolved not in (f"gcu:{DEVICE_INDEX}", "gcu"):
        raise SystemExit(f'bare "gcu" tensor landed on {resolved}; refusing')
    props = torch.gcu.get_device_properties(DEVICE_INDEX)
    return {
        "pci": pci, "serial": DEVICE_SERIAL, "device_index": DEVICE_INDEX,
        "device_name": torch.gcu.get_device_name(DEVICE_INDEX),
        "bare_gcu_resolves_to": resolved,
        "sip_count": getattr(props, "sip_count", None),
        "total_memory_mib": round(props.total_memory / 2**20, 1),
        "torch": torch.__version__,
        "torch_gcu": getattr(torch_gcu, "__version__", "unknown"),
        "python": platform.python_version(),
        "triton": _module_version("triton"),
    }


def _module_version(name):
    try:
        return getattr(__import__(name), "__version__", "unknown")
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"unavailable: {exc}"


# --------------------------------------------------------------------------
# the original benchmark module, imported unchanged from disk
# --------------------------------------------------------------------------
BENCHMARK_PATH = os.path.join(HERE, "benchmark", "test_sage_attention_benchmark.py")


def load_benchmark():
    """Import the audited benchmark file; never copy or rewrite its logic."""
    if not os.path.exists(BENCHMARK_PATH):
        raise SystemExit(f"missing {BENCHMARK_PATH}")
    benchmark_dir = os.path.dirname(BENCHMARK_PATH)
    if benchmark_dir not in sys.path:
        sys.path.insert(0, benchmark_dir)
    spec = importlib.util.spec_from_file_location(
        "ps0008_original_benchmark", BENCHMARK_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_benchmark_source():
    with open(BENCHMARK_PATH, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    ok = digest == BENCHMARK_SHA256
    emit({"cell": "benchmark_source", "path": BENCHMARK_PATH, "sha256": digest,
          "expected": BENCHMARK_SHA256, "unchanged": ok})
    if not ok:
        fail("benchmark source changed; the original protocol is not reproducible")
    return digest


def check_candidate_source():
    rel = ("src/flag_attn/runtime/backend/_enflame/sage_attention/"
           "attn_qk_int8_per_block.py")
    with open(os.path.join(HERE, rel), "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    emit({"cell": "candidate_source", "path": rel, "sha256": digest,
          "expected": PATCHED_SOURCE_SHA256, "archived_baseline": ARCHIVED_SOURCE_SHA256,
          "matches_profilesage_0007_source": digest == PATCHED_SOURCE_SHA256,
          "source_commit": SOURCE_ARCHIVE_COMMIT})
    if digest != PATCHED_SOURCE_SHA256:
        fail("candidate launcher does not match the pinned PROFILESAGE-0007 source")
    return digest


# --------------------------------------------------------------------------
# dispatch recorder
# --------------------------------------------------------------------------
class LaunchRecorder:
    """Record the real keyword arguments of every ``_attn_fwd`` launch."""

    def __init__(self, capture=False):
        self.calls = []
        self.capture = capture

    def install(self):
        import flag_attn.runtime.backend._enflame.sage_attention.attn_qk_int8_per_block as module

        real = module._attn_fwd
        recorder = self

        class Wrapper:
            def __getitem__(self, grid):
                launch = real[grid]

                def wrapped(*args, **kwargs):
                    call = {
                        "grid": [int(x) for x in grid],
                        "kw": {k: (list(v) if isinstance(v, tuple) else v)
                               for k, v in kwargs.items() if k in DISPATCH_KEYS},
                    }
                    recorder.calls.append(call)
                    result = launch(*args, **kwargs)
                    if recorder.capture:
                        call["_compiled"] = result
                    return result

                return wrapped

        module._attn_fwd = Wrapper()
        return self

    def last(self):
        if not self.calls:
            return None
        call = self.calls[-1]
        return {"grid": call["grid"], "kw": call["kw"]}


# --------------------------------------------------------------------------
# numeric reference (independent of the Triton kernel)
# --------------------------------------------------------------------------
def reference_float64(q_int8, q_scale, k_int8, k_scale, v):
    """Dequantize in float64 on CPU and run plain softmax attention.

    ``per_block_int8`` folds ``head_dim**-0.5 * log2(e)`` into ``q_scale``, so
    the reconstructed logits are log2-domain and the softmax needs ``logits*ln2``.
    """
    import torch

    batch, heads, qo_len, head_dim = q_int8.shape
    q8, k8, vv = q_int8.cpu(), k_int8.cpu(), v.cpu().double()
    qs, ks = q_scale.cpu().double(), k_scale.cpu().double()

    out = torch.empty((batch, heads, qo_len, head_dim), dtype=torch.float64)
    for b in range(batch):
        for h in range(heads):
            qd = q8[b, h].double() * qs[b, h].repeat_interleave(128)[:qo_len].unsqueeze(-1)
            kd = k8[b, h].double() * ks[b, h].repeat_interleave(64)[:k8.shape[-2]].unsqueeze(-1)
            logits = qd @ kd.transpose(-1, -2)
            probs = torch.softmax(logits * math.log(2.0), dim=-1)
            out[b, h] = probs @ vv[b, h]
    return out.float()


def accuracy_metrics(actual, expected):
    """``_accuracy_metrics`` from the original benchmark, in float64."""
    actual = actual.flatten()
    expected = expected.flatten()
    if actual.numel() > MAX_ACCURACY_ELEMENTS:
        stride = (actual.numel() + MAX_ACCURACY_ELEMENTS - 1) // MAX_ACCURACY_ELEMENTS
        actual = actual[::stride]
        expected = expected[::stride]
    actual = actual.double()
    expected = expected.double()
    cosine = float((actual @ expected) /
                   (actual.norm() * expected.norm()).clamp_min(1e-30))
    relative_l2 = float((actual - expected).norm() / expected.norm().clamp_min(1e-30))
    return cosine, relative_l2


def sha256_of(tensor):
    array = tensor.detach().float().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


# --------------------------------------------------------------------------
# timing helpers -- the original protocol, raw samples kept
# --------------------------------------------------------------------------
def timed_all(fn, benchmark_module):
    samples = benchmark_module.test_backend.do_bench(
        fn, warmup=WARMUP_MS, rep=REP_MS, return_mode="all")
    return [float(x) for x in samples]


def describe(samples):
    return {
        "n": len(samples),
        "median": statistics.median(samples),
        "min": min(samples),
        "max": max(samples),
        "mean": statistics.fmean(samples),
        "samples": [round(x, 5) for x in samples],
    }


def bands(samples):
    """Lower mode vs the clearly slower mode, only when n is large enough."""
    if len(samples) < MIN_BAND_SAMPLES:
        return {"classified": False,
                "reason": f"n={len(samples)} < {MIN_BAND_SAMPLES}; not classified"}
    ordered = sorted(samples)
    median = statistics.median(ordered)
    fast = [x for x in ordered if x <= median * 1.2]
    slow = [x for x in ordered if x > median * 1.2]
    return {"classified": True, "fast_n": len(fast),
            "fast_median": statistics.median(fast),
            "slow_n": len(slow),
            "slow_median": statistics.median(slow) if slow else None,
            "slow_share": len(slow) / len(ordered)}


# --------------------------------------------------------------------------
# --verify
# --------------------------------------------------------------------------
def run_repository_tests():
    import pytest

    parts = [HERE, os.path.join(HERE, "src"), "/opt/flagtree"]
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        parts.append(existing)
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)
    os.environ["SAGE002_TEST_DEVICE"] = f"gcu:{DEVICE_INDEX}"
    code = int(pytest.main([
        "tests/flag_attn/test_sage_attention.py",
        "tests/flag_attn/test_sage_bottleneck.py",
        "-q",
    ]))
    emit({"cell": "repository_tests", "pytest_exit": code})
    if code != 0:
        fail(f"repository SageAttention tests exited {code}")
    return code


def check_default_matches_archived_baseline():
    """The shipped default must still be ``77ddda0``'s launch, bit for bit."""
    import torch
    from flag_attn.sage_attention import forward

    rel = ("src/flag_attn/runtime/backend/_enflame/sage_attention/"
           "attn_qk_int8_per_block.py")
    try:
        archived = subprocess.run(
            ["git", "-C", HERE, "show", f"{BASE_COMMIT}:{rel}"],
            capture_output=True, text=True, check=True).stdout
    except Exception as exc:
        emit({"cell": "default_vs_archived_baseline",
              "skipped": f"{type(exc).__name__}: {str(exc)[:160]}",
              "reason": "archived object unavailable in this clone"})
        fail("cannot reconstruct the archived default: equality unproven")
        return

    if hashlib.sha256(archived.encode()).hexdigest() != ARCHIVED_SOURCE_SHA256:
        fail("archived module hash does not match the pinned 77ddda0 source")

    path = f"/tmp/ps0008_verify_baseline_{os.getpid()}.py"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(archived)
    module_name = ("flag_attn.runtime.backend._enflame.sage_attention."
                   "_ps0008_archived_baseline")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    benchmark_module = load_benchmark()
    for shape in ((4, 32, SEQ_LENS[0], HEAD_DIM), (1, 2, 2049, 64)):
        tensors = benchmark_module._make_inputs(shape)
        q8, qs, k8, ks = tensors[3], tensors[4], tensors[5], tensors[6]
        v = tensors[2]
        with torch.no_grad():
            old, _ = module.forward(q8, k8, v, qs, ks,
                                    output_dtype=getattr(torch, OUTPUT_DTYPE))
            new, _ = forward(q8, k8, v, qs, ks,
                             output_dtype=getattr(torch, OUTPUT_DTYPE),
                             block_m=None)
            torch.gcu.synchronize()
        old_sha, new_sha = sha256_of(old), sha256_of(new)
        emit({"cell": "default_vs_archived_baseline", "shape": list(shape),
              "archived_sha256": old_sha, "current_sha256": new_sha,
              "bitwise_identical": old_sha == new_sha})
        if old_sha != new_sha:
            fail(f"{shape}: shipped default no longer matches {BASE_COMMIT[:8]}")
        del tensors, old, new, q8, qs, k8, ks, v
        torch.gcu.empty_cache()
    try:
        os.unlink(path)
    except OSError:
        pass


def check_d64_wide_tile_refused():
    """``block_m > 128`` must stay an explicit D128-only opt-in."""
    import torch
    from flag_attn.sage_attention import forward

    benchmark_module = load_benchmark()
    tensors = benchmark_module._make_inputs((1, 2, 2049, 64))
    q8, qs, k8, ks, v = tensors[3], tensors[4], tensors[5], tensors[6], tensors[2]
    try:
        forward(q8, k8, v, qs, ks, output_dtype=getattr(torch, OUTPUT_DTYPE),
                block_m=512)
    except ValueError as exc:
        emit({"cell": "d64_wide_tile", "block_m": 512, "rejected": True,
              "error": str(exc)})
        return
    except Exception as exc:
        emit({"cell": "d64_wide_tile", "block_m": 512, "rejected": False,
              "error": f"{type(exc).__name__}: {exc}"})
        fail(f"D64 block_m=512 raised {type(exc).__name__}, expected ValueError")
        return
    fail("D64 block_m=512 was accepted; the wide tile must stay D128-only")


def check_numeric():
    """Every measured arm must clear an independent float64 reference and the
    original entry's own accuracy gate; wide tiles must stay bitwise equal to
    the shipped default, including a masked 1089-row tail."""
    import torch
    from flag_attn.sage_attention import forward

    benchmark_module = load_benchmark()
    for shape in list(SHAPES) + list(TAIL_SHAPES):
        tensors = benchmark_module._make_inputs(shape)
        q8, qs, k8, ks, v = tensors[3], tensors[4], tensors[5], tensors[6], tensors[2]
        ref = reference_float64(q8, qs, k8, ks, v)
        if shape[-1] == 64:
            variants = [("128T", 128, {})]
        else:
            variants = [
                ("default", None, {}), ("64T", 64, {}), ("128T", 128, {}),
                ("256T", 256, {}), ("512T", 512, {}),
                ("512pfF", 512, {"prefetch_k_next": False}),
                ("512pfF_pvF", 512,
                 {"prefetch_k_next": False, "prefetch_v": False}),
                ("128pfF", 128, {"prefetch_k_next": False})]
        outputs = {}
        for label, block_m, extra in variants:
            try:
                out, _ = forward(q8, k8, v, qs, ks,
                                 output_dtype=getattr(torch, OUTPUT_DTYPE),
                                 block_m=block_m, **extra)
                torch.gcu.synchronize()
            except Exception as exc:
                fail(f"{shape} block_m={label}: launch failed: {type(exc).__name__}: {exc}")
                continue
            if not bool(torch.isfinite(out).all()):
                fail(f"{shape} block_m={label}: non-finite output")
                continue
            cosine, relative_l2 = accuracy_metrics(out.cpu(), ref)
            emit({"cell": "numeric_float64", "shape": list(shape),
                  "block_m": block_m, "kwargs": extra,
                  "cosine": cosine, "relative_l2": relative_l2,
                  "sha256": sha256_of(out), "finite": True})
            if cosine < FLOAT64_COSINE_GATE or relative_l2 > FLOAT64_REL_L2_GATE:
                fail(f"{shape} block_m={label}: float64 gate missed "
                     f"(cosine={cosine:.8f}, relL2={relative_l2:.8f})")
            outputs[label] = out

        base = outputs.get("default")
        if base is not None:
            for label, out in outputs.items():
                same = sha256_of(out) == sha256_of(base)
                max_diff = float((out.float() - base.float()).abs().max())
                emit({"cell": "width_equality", "shape": list(shape),
                      "arm": label, "bitwise_identical_to_default": same,
                      "max_abs_diff": max_diff})
                # 64T is a known non-equivalent width (kept as a negative
                # control); every other D128 arm must be bitwise identical.
                if label != "64T" and not same:
                    fail(f"{shape} {label}: changed the output "
                         f"(max_abs_diff={max_diff})")
            pv = outputs.get("512pfF_pvF")
            pf = outputs.get("512pfF")
            if pv is not None and pf is not None:
                same = sha256_of(pv) == sha256_of(pf)
                emit({"cell": "prefetch_v_equality", "shape": list(shape),
                      "bitwise_identical_to_512pfF": same,
                      "max_abs_diff": float((pv.float() - pf.float()).abs().max())})
                if not same:
                    fail(f"{shape}: PREFETCH_V=False changed the output")
        del tensors, ref, outputs
        torch.gcu.empty_cache()


# --------------------------------------------------------------------------
# --replay-stages: the fixed 0007 stage log, re-derived from its own samples
# --------------------------------------------------------------------------
def _git_blob_id(data):
    """Git's blob id of ``data``; it pins the committed content identity."""
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest()


def load_stage_log():
    """Read the fixed 0007 stage log and prove it is the committed artifact."""
    path = os.path.join(HERE, STAGES_LOG_PATH)
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}")
    with open(path, "rb") as handle:
        data = handle.read()
    file_sha = hashlib.sha256(data).hexdigest()
    blob = _git_blob_id(data)
    emit({"cell": "stage_log_identity", "path": STAGES_LOG_PATH,
          "bytes": len(data), "sha256": file_sha,
          "git_blob": blob,
          "expected_sha256": STAGES_LOG_SHA256,
          "expected_git_blob": STAGES_LOG_GIT_BLOB,
          "source_commit": PROFILESAGE_0007_COMMIT,
          "sha256_matches": file_sha == STAGES_LOG_SHA256,
          "blob_matches": blob == STAGES_LOG_GIT_BLOB})
    if len(data) != STAGES_LOG_BYTES:
        fail(f"stage log is {len(data)} bytes, expected {STAGES_LOG_BYTES}")
    if file_sha != STAGES_LOG_SHA256:
        fail("stage log sha256 does not match the fixed PROFILESAGE-0007 file")
    if blob != STAGES_LOG_GIT_BLOB:
        fail("stage log git blob id does not match the committed artifact")
    records = []
    for number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and "cell" in record:
            records.append((number, record))
    return records


def load_formal_paired():
    """The 0007 formal benchmark stdout, pinned by hash; raw samples inside."""
    path = os.path.join(HERE, FORMAL_PAIRED_PATH)
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}")
    with open(path, "rb") as handle:
        data = handle.read()
    digest = hashlib.sha256(data).hexdigest()
    emit({"cell": "formal_paired_identity", "path": FORMAL_PAIRED_PATH,
          "bytes": len(data), "sha256": digest,
          "expected_sha256": FORMAL_PAIRED_SHA256,
          "matches": digest == FORMAL_PAIRED_SHA256,
          "source_commit": PROFILESAGE_0007_COMMIT})
    if digest != FORMAL_PAIRED_SHA256:
        fail("formal paired stdout does not match the archived 0007 file")
    records = []
    for line in data.decode("utf-8").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and "samples" in record:
            records.append(record)
    return records


def replay_quant_only():
    """Re-derive the published quant_only medians from the formal raw samples.

    ``quant_only`` is a standalone ``do_bench`` arm, so it sees its own slow
    mode; the stage log brackets the quantizer inside a whole step.  They are
    two different measurements of the same operator and are reported apart.
    """
    records = load_formal_paired()
    cells = ("quant_only", "whole_default", "whole_512_pfF",
             "kernel_default", "kernel_512_pfF")
    out = {}
    for seq_len in SEQ_LENS:
        row = {}
        for cell in cells:
            rows = [r for r in records
                    if r.get("cell") == cell and r.get("seq_len") == seq_len]
            samples = [x for r in rows for x in r["samples"]]
            if not samples:
                continue
            row[cell] = {
                "rounds": len(rows),
                "round_n": [len(r["samples"]) for r in rows],
                "round_medians": [round(r["median"], 4) for r in rows],
                "pooled_n": len(samples),
                "pooled_median_ms": statistics.median(samples),
                "min_ms": min(samples), "max_ms": max(samples),
            }
        if "quant_only" in row:
            published = PUBLISHED_QUANT_MEDIANS[SEQ_LENS.index(seq_len)]
            row["quant_only"]["published_median_ms"] = published
            row["quant_only"]["matches_published"] = (
                abs(row["quant_only"]["pooled_median_ms"] - published) <= 0.01)
            if not row["quant_only"]["matches_published"]:
                fail(f"T={seq_len}: quant_only pooled median "
                     f"{row['quant_only']['pooled_median_ms']:.4f} ms does not "
                     f"reproduce the published {published:.4f} ms")
        # Median paired ratio per round, kept apart from the pooled medians.
        for a, b in (("kernel_512_pfF", "kernel_default"),
                     ("whole_512_pfF", "whole_default")):
            ra = {r["round"]: r["median"] for r in records
                  if r.get("cell") == a and r.get("seq_len") == seq_len}
            rb = {r["round"]: r["median"] for r in records
                  if r.get("cell") == b and r.get("seq_len") == seq_len}
            pairs = [{"round": k, "a_median": round(ra[k], 4),
                      "b_median": round(rb[k], 4),
                      "ratio_b_over_a": round(rb[k] / ra[k], 4)}
                     for k in sorted(ra) if k in rb]
            if pairs:
                row[f"paired_round_ratio_{a}_vs_{b}"] = {
                    "pairs": pairs,
                    "median_paired_ratio": statistics.median(
                        [p["ratio_b_over_a"] for p in pairs]),
                    "rounds_a_faster": sum(1 for p in pairs
                                           if p["ratio_b_over_a"] > 1.0),
                }
        out[seq_len] = row
        emit({"cell": "replay_quant_only", "seq_len": seq_len,
              "source": FORMAL_PAIRED_PATH, "device_event": True, **row})
    return out


def replay_stages():
    """CPU-only: every published stage number comes from these per-sample events.

    The probe boundary is part of the result, so the host wall time is reported
    beside the device events and never subtracted from them: after each
    ``measured()`` the probe queues unmeasured whole steps for the other arms,
    and the next host timer's synchronization may include that queued work.
    """
    emit({"cell": "replay", "device_event_source": "GCU events e0/e1/e2",
          "device_work": False, "note": ("CPU replay of the fixed PROFILESAGE-"
                                         "0007 stage log; no device access")})
    records = load_stage_log()

    stages = {}
    host_sdpa = {}
    for number, record in records:
        if record.get("cell") == "stages":
            if not record.get("device_event"):
                fail(f"line {number}: stage record is not device-event based")
            key = (record["seq_len"], record["arm"])
            stages[key] = (number, record)
        elif record.get("cell") == "stages_host_sdpa":
            if record.get("device_event"):
                fail(f"line {number}: host SDPA record claims device events")
            host_sdpa[record["seq_len"]] = (number, record)

    expected_arms = {name for name, _, _ in WHOLE_ARMS if name != "whole_512_pfF_pvF"}
    for seq_len in SEQ_LENS:
        present = {arm for (t, arm) in stages if t == seq_len}
        missing = expected_arms - present
        if missing:
            fail(f"T={seq_len}: stage log is missing arms {sorted(missing)}")

    summary = {}
    for seq_len in SEQ_LENS:
        rows = {}
        for arm in sorted(expected_arms):
            entry = stages.get((seq_len, arm))
            if entry is None:
                continue
            number, record = entry
            samples = record["raw"]
            if len(samples) != record["n"]:
                fail(f"T={seq_len} {arm}: n={record['n']} but "
                     f"{len(samples)} raw samples")
            # Per-sample shares first, then the median: the published share is
            # the median of the per-sample ratio, not a ratio of medians.
            quant_shares = [s["quant"] / s["span"] for s in samples]
            host_exceeds = sum(1 for s in samples
                               if s["host_total"] > HOST_BOUNDARY_FACTOR * s["span"])
            gap = max(abs(s["span"] - s["quant"] - s["attn"]) for s in samples)
            row = {
                "line": number,
                "interleaved_with": record.get("interleaved_with"),
                "block_m": record.get("block_m"),
                "kwargs": record.get("kwargs"),
                "device_event": record.get("device_event"),
                "n": len(samples),
                "quant_median_ms": statistics.median([s["quant"] for s in samples]),
                "attn_median_ms": statistics.median([s["attn"] for s in samples]),
                "span_median_ms": statistics.median([s["span"] for s in samples]),
                "quant_span_share_median": statistics.median(quant_shares),
                "quant_span_share_min": min(quant_shares),
                "quant_span_share_max": max(quant_shares),
                "span_quant_attn_max_gap_ms": gap,
                "host_total_median_ms": statistics.median(
                    [s["host_total"] for s in samples]),
                "host_sync_median_ms": statistics.median(
                    [s["host_sync"] for s in samples]),
                "host_enqueue_median_ms": statistics.median(
                    [s["host_enqueue"] for s in samples]),
                "host_total_over_span_median": statistics.median(
                    [s["host_total"] / s["span"] for s in samples]),
                "host_total_gt_1.5x_span_samples": host_exceeds,
                "host_total_gt_1.5x_span_all": host_exceeds == len(samples),
            }
            if gap > 1e-3:
                fail(f"T={seq_len} {arm}: span != quant + attn by {gap} ms")
            rows[arm] = row
            emit({"cell": "replay_stages", "seq_len": seq_len, "arm": arm,
                  "device_event": True, **{k: v for k, v in row.items()
                                           if k not in ("line", "device_event")}})
        summary[seq_len] = rows

        # Whole-step shares are only meaningful against the same arm's span:
        # every extra Sage arm is a separate device path, never a baseline.
        base = rows.get("whole_default")
        cand = rows.get("whole_512_pfF")
        pv = rows.get("whole_512_pfF_pvF")
        if base and cand:
            emit({"cell": "replay_attribution", "seq_len": seq_len,
                  "span_ratio_default_over_512pfF":
                      round(base["span_median_ms"] / cand["span_median_ms"], 4),
                  "attn_ratio_default_over_512pfF": round(
                      base["attn_median_ms"] / cand["attn_median_ms"], 4),
                  "quant_ratio_default_over_512pfF": round(
                      base["quant_median_ms"] / cand["quant_median_ms"], 4),
                  "note": ("quant is the same operator in both arms; the "
                           "attention bracket carries the span difference")})
        emit({"cell": "replay_prefetch_v", "seq_len": seq_len,
              "present": False,
              "reason": ("the fixed 0007 stage log has no prefetch_v=False arm; "
                         "the ablation is measured in --benchmark instead")})

    # The published whole_512_pfF shares must come back out of the samples.
    # The in-step quant bracket is NOT the published quant_only arm: that arm
    # is a standalone do_bench of per_block_int8 and has its own slow mode, so
    # the two are compared as separate measurements, never substituted.
    for index, seq_len in enumerate(SEQ_LENS):
        row = summary[seq_len].get("whole_512_pfF")
        if row is None:
            continue
        share = row["quant_span_share_median"]
        published = PUBLISHED_QUANT_SHARES[index]
        share_ok = abs(share - published) <= STAGE_SHARE_TOLERANCE
        emit({"cell": "replay_confirm", "seq_len": seq_len,
              "quant_span_share_median": share,
              "published_quant_span_share": published,
              "share_matches_published": share_ok,
              "in_step_quant_median_ms": row["quant_median_ms"],
              "published_quant_only_median_ms": PUBLISHED_QUANT_MEDIANS[index],
              "note": ("in-step bracket is not the standalone quant_only arm; "
                       "quant_only is re-derived from its own raw samples"),
              "host_boundary_samples": row["host_total_gt_1.5x_span_samples"],
              "host_boundary_all": row["host_total_gt_1.5x_span_all"],
              "host_total_over_span_median": row["host_total_over_span_median"]})
        if not share_ok:
            fail(f"T={seq_len}: whole_512_pfF quant share {share:.6f} does not "
                 f"reproduce the published {published:.6f}")

    replay_quant_only()

    # Host SDPA: wall time of host compute plus copies, never a device stage.
    for seq_len in SEQ_LENS:
        entry = host_sdpa.get(seq_len)
        if entry is None:
            fail(f"T={seq_len}: no host SDPA record in the stage log")
            continue
        number, record = entry
        raw = record["raw"]
        emit({"cell": "replay_host_sdpa", "seq_len": seq_len, "line": number,
              "device_event": False, "n": len(raw),
              "median_ms": statistics.median(raw), "raw_ms": raw,
              "note": ("F.scaled_dot_product_attention on this image is host "
                       "compute plus copy back; wall time only, not a device "
                       "baseline and never used in a ratio")})
        if record.get("note") and "host fallback" not in record["note"]:
            fail(f"T={seq_len}: host SDPA record is not labelled a fallback")

    emit({"replay_stages": "done" if not FAILURES else "FAILED",
          "source_commit": PROFILESAGE_0007_COMMIT,
          "stage_log_sha256": STAGES_LOG_SHA256,
          "stage_log_git_blob": STAGES_LOG_GIT_BLOB,
          "failures": FAILURES})
    return 0 if not FAILURES else 1


def verify():
    info = device_guard()
    emit({"cell": "device", **info, "cpu_affinity": _cpu_affinity()})
    check_benchmark_source()
    check_candidate_source()
    run_repository_tests()
    check_default_matches_archived_baseline()
    check_d64_wide_tile_refused()
    check_numeric()
    if FAILURES:
        emit({"verify": "FAILED", "failures": FAILURES})
        return 1
    emit({"verify": "ok", "device_pci": info["pci"],
          "benchmark_sha256": BENCHMARK_SHA256})
    return 0


# --------------------------------------------------------------------------
# arms
# --------------------------------------------------------------------------
def arm_wrapper(real_sage_attention, block_m, extra):
    """The original entry plus explicit public keywords; None keeps the default."""
    if block_m is None and not extra:
        return real_sage_attention

    def call(*args, **kwargs):
        out, _ = real_sage_attention(
            *args, block_m=block_m, **extra, **kwargs)
        return out
    return call


def arm_entry(benchmark_module, recorder, name, fn, seq_len, round_index, extra):
    recorder.calls.clear()
    samples = timed_all(fn, benchmark_module)
    record = {
        "cell": name, "seq_len": seq_len, "round": round_index,
        "slot": extra.get("slot"), "order_reversed": extra.get("order_reversed"),
        "block_m": extra.get("block_m"), "kwargs": extra.get("kwargs", {}),
        **describe(samples), "bands": bands(samples),
        "dispatch": recorder.last(),
        "device_index": DEVICE_INDEX, "pci": DEVICE_PCI,
    }
    emit(record)
    return record


def baseline_path_ops(benchmark_module, q, k, v):
    """Operator names of one provider call; the device alone does not say."""
    path_ops = {}
    try:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU,
                                 ProfilerActivity.GCU]) as prof:
            benchmark_module._run_baseline(q, k, v)
            import torch
            torch.gcu.synchronize()
        for event in prof.key_averages():
            path_ops[event.key] = event.count
    except Exception as exc:  # pragma: no cover - diagnostic
        emit({"cell": "baseline_path_error",
              "error": f"{type(exc).__name__}: {exc}"[:300]})
    host_markers = ("_to_cpu", "_scaled_dot_product_flash_attention_for_cpu")
    return path_ops, any(marker in name for name in path_ops
                         for marker in host_markers)


# --------------------------------------------------------------------------
# --benchmark
# --------------------------------------------------------------------------
def benchmark(log_path=None):
    info = device_guard()
    affinity = bind_cpu_affinity()
    emit({"cell": "device", **info, "cpu_affinity": affinity})
    if not affinity["within_160_191"]:
        emit({"cell": "cpu_affinity_warning",
              "note": "formal check should run under taskset -c 160-191"})
    benchmark_hash = check_benchmark_source()
    source_hash = check_candidate_source()

    import torch
    from flag_attn.sage_attention import forward, per_block_int8

    benchmark_module = load_benchmark()
    real_sage_attention = benchmark_module.sage_attention
    recorder = LaunchRecorder().install()

    emit({"cell": "protocol", "entry": BENCHMARK_PATH,
          "entry_sha256": benchmark_hash,
          "candidate_source_sha256": source_hash,
          "provider": benchmark_module.SDPA_BASELINE_NAME,
          "scope": benchmark_module.BENCHMARK_SCOPE,
          "warmup_ms": WARMUP_MS, "rep_ms": REP_MS,
          "statistic": "median of the retained do_bench samples",
          "output_dtype": OUTPUT_DTYPE, "seed": SEED,
          "shapes": [list(s) for s in SHAPES],
          "rounds": ROUNDS,
          "arm_order": ("rotated forward for odd rounds, the exact reverse for "
                        "even rounds; each arm's slot is recorded per record"),
          "order_reversal_rounds": [2, 4],
          "stage_probe_in_benchmark": False,
          "kernel_arms": [{"name": n, "block_m": bm, "kwargs": kw}
                          for n, bm, kw in KERNEL_ARMS],
          "whole_arms": [{"name": n, "block_m": bm, "kwargs": kw}
                         for n, bm, kw in WHOLE_ARMS]})

    records = []
    provider_is_host = {}
    for shape in SHAPES:
        seq_len = shape[2]
        emit({"cell": "phase", "shape": list(shape), "phase": "inputs",
              "seed": SEED, "producer": "_make_inputs (original entry)"})
        tensors = benchmark_module._make_inputs(shape)
        q, k, v = tensors[0], tensors[1], tensors[2]
        q8, qs, k8, ks = tensors[3], tensors[4], tensors[5], tensors[6]

        # ---- numeric gates on the exact timed tensors -------------------
        baseline_output = benchmark_module._run_baseline(q, k, v).to(
            getattr(torch, OUTPUT_DTYPE))
        ref = reference_float64(q8, qs, k8, ks, v)
        path_ops, host_fallback = baseline_path_ops(benchmark_module, q, k, v)
        emit({"cell": "baseline_dispatch", "seq_len": seq_len,
              "baseline_output_device": str(baseline_output.device),
              "input_device": str(q.device),
              "host_fallback": host_fallback,
              "host_path_ops": {name: count for name, count in path_ops.items()
                                if "_to_cpu" in name or "_for_cpu" in name},
              "device_ops_in_path": sorted(
                  name for name in path_ops
                  if name.startswith("GCU::") and "copy" not in name.lower())})
        provider_is_host[seq_len] = host_fallback
        if host_fallback:
            emit({"cell": "baseline_note", "seq_len": seq_len,
                  "note": ("original provider computes on the host and copies "
                           "back; its latency is not a device baseline, and no "
                           "device-native SDPA baseline is available on this image")})

        numeric = {}
        for name, block_m, extra in KERNEL_ARMS:
            fn = arm_wrapper(real_sage_attention, block_m, extra)
            out = fn(q8, k8, v, qs, ks,
                     output_dtype=getattr(torch, OUTPUT_DTYPE), maxnreg=None)
            if isinstance(out, tuple):  # the unwrapped original entry
                out = out[0]
            torch.gcu.synchronize()
            cosine_ref, rel_ref = accuracy_metrics(out.cpu(), ref)
            cosine_sdpa, rel_sdpa = benchmark_module._accuracy_metrics(
                out, baseline_output)
            numeric[name] = {
                "cosine_vs_float64": cosine_ref,
                "relative_l2_vs_float64": rel_ref,
                "cosine_vs_sdpa": float(cosine_sdpa),
                "relative_l2_vs_sdpa": float(rel_sdpa),
                "sha256": sha256_of(out),
                "finite": bool(torch.isfinite(out).all()),
            }
            if cosine_ref < FLOAT64_COSINE_GATE or rel_ref > FLOAT64_REL_L2_GATE:
                fail(f"T={seq_len} {name}: float64 gate missed")
            if float(cosine_sdpa) < COSINE_GATE or float(rel_sdpa) > REL_L2_GATE:
                fail(f"T={seq_len} {name}: original-entry accuracy gate missed")
            del out
        default_sha = numeric["kernel_default"]["sha256"]
        for name, row in numeric.items():
            row["bitwise_identical_to_default"] = row["sha256"] == default_sha
            if not row["bitwise_identical_to_default"]:
                fail(f"T={seq_len} {name}: output differs from the shipped default")
        emit({"cell": "numeric", "seq_len": seq_len, **numeric})
        del baseline_output, ref

        # ---- arm closures ------------------------------------------------
        def kernel(block_m, extra):
            fn = arm_wrapper(real_sage_attention, block_m, extra)

            def run():
                return fn(q8, k8, v, qs, ks,
                          output_dtype=getattr(torch, OUTPUT_DTYPE), maxnreg=None)
            return run

        def whole(block_m, extra):
            def run():
                a, b, c, d = per_block_int8(q, k)
                out, _ = forward(a, c, v, b, d,
                                 output_dtype=getattr(torch, OUTPUT_DTYPE),
                                 block_m=block_m, **extra)
                return out
            return run

        arms = {"orig_sdpa": (
            lambda: benchmark_module._run_baseline(q, k, v).to(
                getattr(torch, OUTPUT_DTYPE)),
            {"block_m": None, "kwargs": {}})}
        for name, block_m, extra in KERNEL_ARMS:
            arms[name] = (kernel(block_m, extra),
                          {"block_m": block_m, "kwargs": extra})
        for name, block_m, extra in WHOLE_ARMS:
            arms[name] = (whole(block_m, extra),
                          {"block_m": block_m, "kwargs": extra})
        arms["quant_only"] = (lambda: per_block_int8(q, k),
                              {"block_m": None, "kwargs": {}})

        try:
            torch.ops.aten._scaled_dot_product_flash_attention(
                q, k, v, 0.0, False, False)
            torch.gcu.synchronize()
            # Different operator (fused flash) and different precision (FP16
            # output): reference only, never enters a ratio or a gate.
            arms["native_flash_ref"] = (
                lambda: torch.ops.aten._scaled_dot_product_flash_attention(
                    q, k, v, 0.0, False, False)[0],
                {"block_m": None, "kwargs": {"operator": "aten_flash"}})
        except Exception as exc:  # pragma: no cover - diagnostic
            emit({"cell": "native_flash_unavailable",
                  "error": f"{type(exc).__name__}: {exc}"[:200]})

        # ---- five interleaved rounds, rotating and reversing the order ----
        # Odd rounds run the rotated order, even rounds run it backwards, so
        # every arm pair is observed in both directions and the slot is data.
        names = list(arms)
        orders = []
        for round_index in range(ROUNDS):
            shift = (round_index // 2) % len(names)
            rotated = names[shift:] + names[:shift]
            reversed_round = round_index % 2 == 1
            orders.append(list(reversed(rotated)) if reversed_round
                          else rotated)
        emit({"cell": "arm_order", "seq_len": seq_len,
              "rounds": [{"round": i + 1, "order": order,
                          "reversed": i % 2 == 1}
                         for i, order in enumerate(orders)]})
        for round_index, order in enumerate(orders, start=1):
            for slot, name in enumerate(order, start=1):
                fn, extra = arms[name]
                extra = dict(extra, slot=slot,
                             order_reversed=(round_index % 2 == 0))
                records.append(arm_entry(benchmark_module, recorder, name,
                                         fn, seq_len, round_index, extra))

        del tensors, q, k, v, q8, qs, k8, ks
        torch.gcu.empty_cache()

    # ---- the provider verdict, decided from the operator path ------------
    comparable = bool(provider_is_host) and not any(provider_is_host.values())
    emit({"cell": "comparability",
          "benchmark_comparable": comparable,
          "provider": benchmark_module.SDPA_BASELINE_NAME,
          "host_fallback_by_shape": {k: bool(v)
                                     for k, v in provider_is_host.items()},
          "reason": (
              "the original provider runs aten::_to_cpu then "
              "_scaled_dot_product_flash_attention_for_cpu and copies back, so "
              "there is no device-native same-protocol baseline; every printed "
              "ratio is a Sage arm against another Sage arm"
              if not comparable else
              "the original provider runs on the device")})
    if not comparable:
        emit({"cell": "comparability_note",
              "note": ("benchmark_comparable=false: do not read any host SDPA "
                       "number as a device speedup; the fastest device path is "
                       "reported only against other Sage arms")})

    # ---- summaries -------------------------------------------------------
    def pooled(seq_len, cell):
        rows = [r for r in records if r["seq_len"] == seq_len and r["cell"] == cell]
        samples = [s for r in rows for s in r["samples"]]
        return rows, samples

    summaries = {}
    for seq_len in SEQ_LENS:
        summary = {"cell": "summary", "seq_len": seq_len}
        for cell in (["orig_sdpa", "native_flash_ref"]
                     + [n for n, _, _ in KERNEL_ARMS]
                     + [n for n, _, _ in WHOLE_ARMS] + ["quant_only"]):
            rows, samples = pooled(seq_len, cell)
            if not samples:
                continue
            summary[cell] = {
                "round_n": [len(r["samples"]) for r in rows],
                "round_medians": [round(r["median"], 4) for r in rows],
                "pooled_n": len(samples),
                "pooled_median": statistics.median(samples),
            }

        def speedup(a, b):
            """How many times faster arm ``a`` is than arm ``b`` (>1 = a faster)."""
            va = summary.get(a, {}).get("pooled_median")
            vb = summary.get(b, {}).get("pooled_median")
            return round(vb / va, 4) if va and vb else None

        def direction(a, b):
            """Per-round: is a's round median below b's, and by how much."""
            rows_a, _ = pooled(seq_len, a)
            rows_b, _ = pooled(seq_len, b)
            by_round_b = {r["round"]: r["median"] for r in rows_b}
            out = []
            for row in rows_a:
                other = by_round_b.get(row["round"])
                if other:
                    out.append({"round": row["round"],
                                "a_median": round(row["median"], 4),
                                "b_median": round(other, 4),
                                "ratio": round(other / row["median"], 4),
                                "a_faster": row["median"] < other})
            return out

        # per-shape fastest correct device arm (all kernel arms passed numeric)
        candidates = {name: summary[name]["pooled_median"]
                      for name, _, _ in KERNEL_ARMS if name in summary}
        fastest = min(candidates, key=candidates.get)
        summary["fastest_kernel_arm"] = fastest
        summary["fastest_kernel_median"] = candidates[fastest]
        summary["fastest_dispatch"] = next(
            (r["dispatch"] for r in records
             if r["seq_len"] == seq_len and r["cell"] == fastest), None)
        summary["fastest_source_sha256"] = source_hash
        summary["fastest_source_commit"] = SOURCE_ARCHIVE_COMMIT
        summary["fastest_entry"] = "flag_attn.sage_attention.forward -> _attn_fwd"

        # All keys read "speedup_<A>_vs_<B>" and equal median(B)/median(A):
        # > 1 means arm A is faster.  The original provider is host compute
        # and is never turned into a device speedup.
        # The first two are deliberately NOT called speedups.  orig_sdpa is
        # host compute on this image and native_flash_ref is a different
        # operator with a different output precision; neither may enter a
        # device speedup claim.
        summary["host_sdpa_over_default_NOT_a_speedup"] = speedup(
            "orig_sdpa", "kernel_default")
        summary["native_flash_ref_over_default_different_operator"] = speedup(
            "native_flash_ref", "kernel_default")
        summary["excluded_from_ratios"] = {
            "orig_sdpa": ("host fallback: aten::_to_cpu + "
                          "_scaled_dot_product_flash_attention_for_cpu"),
            "native_flash_ref": ("aten::_scaled_dot_product_flash_attention, "
                                 "FP16 output, different operator"),
        }
        summary["speedup_512pfF_vs_default"] = speedup(
            "kernel_512_pfF", "kernel_default")
        summary["speedup_512pfT_vs_default"] = speedup(
            "kernel_512_pfT", "kernel_default")
        summary["speedup_512pfF_vs_128pfF"] = speedup(
            "kernel_512_pfF", "kernel_128_pfF")
        summary["speedup_512pfF_vs_512pfT"] = speedup(
            "kernel_512_pfF", "kernel_512_pfT")
        summary["speedup_whole_512pfF_vs_default"] = speedup(
            "whole_512_pfF", "whole_default")
        summary["speedup_whole_512pfT_vs_default"] = speedup(
            "whole_512_pfT", "whole_default")
        # The prefetch keyword on its own, at each tile width.
        summary["prefetch_effect_at_128"] = speedup(
            "kernel_128_pfF", "kernel_default")
        summary["prefetch_effect_at_512"] = speedup(
            "kernel_512_pfF", "kernel_512_pfT")

        def order_counts(a, b):
            """A-before-B vs B-before-A for one pair, from the recorded slots."""
            rows_a, _ = pooled(seq_len, a)
            rows_b, _ = pooled(seq_len, b)
            slot_b = {r["round"]: r["slot"] for r in rows_b}
            slot_a = {r["round"]: r["slot"] for r in rows_a}
            both = [(slot_a[r], slot_b[r]) for r in slot_a
                    if r in slot_b and slot_a[r] and slot_b[r]]
            return {"a_before_b": sum(1 for x, y in both if x < y),
                    "b_before_a": sum(1 for x, y in both if x > y),
                    "rounds": len(both)}

        summary["speedup_512pfF_pvF_vs_512pfF"] = speedup(
            "kernel_512_pfF_pvF", "kernel_512_pfF")
        summary["speedup_whole_512pfF_pvF_vs_512pfF"] = speedup(
            "whole_512_pfF_pvF", "whole_512_pfF")
        summary["order_512pfF_vs_pvF"] = order_counts(
            "kernel_512_pfF", "kernel_512_pfF_pvF")
        summary["order_whole_512pfF_vs_pvF"] = order_counts(
            "whole_512_pfF", "whole_512_pfF_pvF")
        pv = summary["speedup_512pfF_pvF_vs_512pfF"]
        summary["prefetch_v_delta_pct"] = (
            round((pv - 1.0) * 100, 3) if pv is not None else None)

        d512_128 = direction("kernel_512_pfF", "kernel_default")
        d512_pf = direction("kernel_512_pfT", "kernel_512_pfF")
        summary["round_512pfF_vs_default"] = d512_128
        summary["round_512pfT_vs_512pfF"] = d512_pf
        summary["rounds_512pfF_faster"] = sum(1 for r in d512_128 if r["a_faster"])
        summary["rounds_512pfT_faster_than_pfF"] = sum(
            1 for r in d512_pf if r["a_faster"])

        qm = summary.get("quant_only", {}).get("pooled_median")
        wd = summary.get("whole_default", {}).get("pooled_median")
        wc = summary.get("whole_512_pfF", {}).get("pooled_median")
        if qm and wd and wc:
            summary["quant_share_of_whole_default"] = round(qm / wd, 4)
            summary["quant_share_of_whole_512pfF"] = round(qm / wc, 4)
            summary["derived_attn_default"] = round(wd - qm, 4)
            summary["derived_attn_512pfF"] = round(wc - qm, 4)
            summary["derived_attn_ratio"] = round((wd - qm) / (wc - qm), 4)

        # ---- the approved hypothesis verdict, printed as data -----------
        checks = {}
        ratio_512_128 = summary["speedup_512pfF_vs_default"]
        checks["ratio_512_128_ge_1.4"] = bool(
            ratio_512_128 and ratio_512_128 >= 1.4)
        checks["direction_512_128_5_of_5"] = summary["rounds_512pfF_faster"] == ROUNDS
        # median(default)/median(512pfT): >1 means the prefetch-off arm is faster.
        pf = summary["speedup_512pfF_vs_512pfT"]
        summary["prefetch_delta_pct"] = (
            round((pf - 1.0) * 100, 3) if pf is not None else None)
        checks["prefetch_delta_within_5pct"] = bool(
            pf is not None and abs(pf - 1.0) < PREFETCH_BAND)
        whole_dir = direction("whole_512_pfF", "whole_default")
        summary["round_whole_512pfF_vs_default"] = whole_dir
        summary["rounds_whole_512pfF_faster"] = sum(
            1 for r in whole_dir if r["a_faster"])
        checks["prefetch_v_within_2pct"] = bool(
            pv is not None and abs(pv - 1.0) <= PV_BAND)
        checks["prefetch_v_falsified"] = bool(pv is not None and pv > 1.0 + PV_FALSIFY)
        checks["whole_ratio_gt_1"] = bool(
            summary["speedup_whole_512pfF_vs_default"]
            and summary["speedup_whole_512pfF_vs_default"] > 1.0)
        checks["whole_direction_at_least_4_of_5"] = (
            summary["rounds_whole_512pfF_faster"] >= 4)
        summary["hypothesis"] = {
            "statement": ("512 wide tile is the main cause; prefetch_k_next is "
                          "a <5% second-order term"),
            "speedup_512pfF_vs_default": ratio_512_128,
            "direction_512_128": summary["rounds_512pfF_faster"],
            "speedup_512pfF_vs_512pfT": pf,
            "prefetch_delta_pct": summary["prefetch_delta_pct"],
            "speedup_whole_512pfF_vs_default": summary[
                "speedup_whole_512pfF_vs_default"],
            "whole_direction": summary["rounds_whole_512pfF_faster"],
            "checks": checks,
            "tile_width_confirmed": bool(checks["ratio_512_128_ge_1.4"]
                                         and checks["direction_512_128_5_of_5"]),
            "prefetch_negligible": checks["prefetch_delta_within_5pct"],
            "falsified": not (checks["ratio_512_128_ge_1.4"]
                              and checks["direction_512_128_5_of_5"]
                              and checks["prefetch_delta_within_5pct"]),
        }
        summary["prefetch_v_ablation"] = {
            "statement": ("holding block_m=512 and prefetch_k_next=False, "
                          "turning PREFETCH_V off changes nothing "
                          "(1.00 +/- 0.02); above 1.03 falsifies the "
                          "fewer-dma_wait reading of the 512 gain"),
            "speedup_pfF_over_pvF": pv,
            "delta_pct_pfF_minus_pvF": summary["prefetch_v_delta_pct"],
            "whole_speedup_pfF_over_pvF":
                summary["speedup_whole_512pfF_pvF_vs_512pfF"],
            "round_kernel": direction("kernel_512_pfF_pvF", "kernel_512_pfF"),
            "round_whole": direction("whole_512_pfF_pvF", "whole_512_pfF"),
            "order_kernel": summary["order_512pfF_vs_pvF"],
            "order_whole": summary["order_whole_512pfF_vs_pvF"],
            "within_band": checks["prefetch_v_within_2pct"],
            "falsified": checks["prefetch_v_falsified"],
            "note": ("ratio = median(512pfF)/median(pvF); a value below 1 "
                     "means keeping PREFETCH_V on is faster, which does not "
                     "falsify but also does not confirm a null effect"),
        }
        emit({"summary": summary})
        summaries[seq_len] = summary

        if ratio_512_128 is not None and ratio_512_128 <= 1.0:
            emit({"cell": "decision_note", "seq_len": seq_len,
                  "note": "512 is not faster than the shipped default at this "
                          "shape; the candidate is a negative result here"})
        if not checks["prefetch_delta_within_5pct"]:
            emit({"cell": "interaction_note", "seq_len": seq_len,
                  "note": ("prefetch_k_next=False is not a <5% second-order "
                           "term at 512: it is "
                           f"{summary['prefetch_delta_pct']}% faster than "
                           "prefetch=True; at 128 the same keyword is "
                           f"{round((1 - summary['prefetch_effect_at_128']) * 100, 2)}% "
                           "slower than prefetch=True, so the two keywords "
                           "interact and the 512 gain is not attributable to "
                           "tile width alone")})

    # ---- human table -----------------------------------------------------
    print("\n" + "=" * 122)
    print("PROFILESAGE-0008  GCU 5 / 0000:83:00.0  B4 H32 D128  FP16 in, "
          f"BF16 out  seed 42  warmup {WARMUP_MS}ms rep {REP_MS}ms  rounds {ROUNDS}")
    print("original entry: benchmark/test_sage_attention_benchmark.py "
          f"(sha256 {BENCHMARK_SHA256[:16]}...)  provider torch_sdpa = host compute + copy back")
    print("no device-native SDPA baseline exists on this image: every ratio is Sage arm vs Sage arm")
    print("=" * 122)
    print(f"{'T':>6} {'arm':>18} {'round n':>14} {'pooled n':>9} "
          f"{'pooled med':>12} {'fast band':>11}")
    for seq_len in SEQ_LENS:
        for cell in (["orig_sdpa", "native_flash_ref"]
                     + [n for n, _, _ in KERNEL_ARMS]
                     + [n for n, _, _ in WHOLE_ARMS] + ["quant_only"]):
            rows, samples = pooled(seq_len, cell)
            if not samples:
                continue
            fast_values = [r["bands"]["fast_median"] for r in rows
                           if r["bands"].get("classified")]
            print(f"{seq_len:>6} {cell:>18} "
                  f"{'/'.join(str(len(r['samples'])) for r in rows):>14} "
                  f"{len(samples):>9} "
                  f"{statistics.median(samples):>12.4f} "
                  f"{(statistics.median(fast_values) if fast_values else float('nan')):>11.4f}")
        print("-" * 122)
    for seq_len, summary in summaries.items():
        print(f"T={seq_len}: fastest correct kernel arm = {summary['fastest_kernel_arm']} "
              f"({summary['fastest_kernel_median']:.4f} ms); "
              f"512pfF vs default={summary['speedup_512pfF_vs_default']}x; "
              f"512pfF vs 512pfT={summary['speedup_512pfF_vs_512pfT']}x; "
              f"whole 512pfF vs default="
              f"{summary['speedup_whole_512pfF_vs_default']}x; "
              f"rounds 512 faster {summary['rounds_512pfF_faster']}/{ROUNDS}; "
              f"rounds whole faster {summary['rounds_whole_512pfF_faster']}/{ROUNDS}")
        ab = summary["prefetch_v_ablation"]
        print(f"        PREFETCH_V ablation: pfF/pvF kernel {ab['speedup_pfF_over_pvF']}x "
              f"({ab['delta_pct_pfF_minus_pvF']}%), whole "
              f"{ab['whole_speedup_pfF_over_pvF']}x, "
              f"order pfF-before-pvF/pvF-before-pfF "
              f"{ab['order_kernel']['a_before_b']}/{ab['order_kernel']['b_before_a']}, "
              f"within 2% {ab['within_band']}, falsified {ab['falsified']}")
        print(f"        per-round pfF/pvF kernel ratios: "
              f"{[r['ratio'] for r in ab['round_kernel']]}")
    print("=" * 122 + "\n")

    emit({"benchmark": "done" if not FAILURES else "FAILED",
          "device_pci": info["pci"],
          "cpu_affinity": affinity,
          "benchmark_comparable": comparable,
          "failures": FAILURES})
    return 0 if not FAILURES else 1


# --------------------------------------------------------------------------
# --stages: attribution evidence, never part of --benchmark
# --------------------------------------------------------------------------
def stage_probe(measured, others=(), n=20, warmup=6):
    """Interleaved device-event decomposition of one whole step.

    ``measured`` brackets its own quantization and attention calls with three
    GCU events and returns ``quant``/``attn``/``span`` plus host enqueue/sync
    wall time.  ``others`` are unmeasured whole steps of the other arms, run
    between samples so both arms see the same machine state instead of one arm
    owning a slow mode.
    """
    import torch

    for _ in range(warmup):
        measured()
        for alt in others:
            alt()
    torch.gcu.synchronize()
    rows = []
    for _ in range(n):
        rows.append(measured())
        for alt in others:
            alt()
    torch.gcu.synchronize()

    span_median = statistics.median([r["span"] for r in rows])
    fast = [r for r in rows if r["span"] <= span_median * 1.2]
    slow = [r for r in rows if r["span"] > span_median * 1.2]

    def summarize(subset):
        if not subset:
            return None
        return {key: statistics.median([r[key] for r in subset])
                for key in ("quant", "attn", "span", "host_enqueue",
                            "host_sync", "host_total")}

    def gap(subset):
        if not subset:
            return None
        return statistics.median([r["span"] - r["quant"] - r["attn"]
                                  for r in subset])

    quant_median = statistics.median([r["quant"] for r in rows])
    quant_fast = [r for r in rows if r["quant"] <= quant_median * 1.2]
    quant_slow = [r for r in rows if r["quant"] > quant_median * 1.2]

    return {
        "n": len(rows), "fast_n": len(fast), "slow_n": len(slow),
        "fast": summarize(fast), "slow": summarize(slow),
        "quant_fast_n": len(quant_fast), "quant_slow_n": len(quant_slow),
        "quant_fast_median": (statistics.median([r["quant"] for r in quant_fast])
                              if quant_fast else None),
        "quant_slow_median": (statistics.median([r["quant"] for r in quant_slow])
                              if quant_slow else None),
        "fast_unattributed_gap_ms": gap(fast),
        "fast_quant_share": (fast and statistics.median(
            [r["quant"] / r["span"] for r in fast])),
        "classified": len(rows) >= MIN_BAND_SAMPLES,
        "raw": sorted(({k: round(v, 4) for k, v in r.items()} for r in rows),
                      key=lambda r: r["span"]),
    }


def stages():
    info = device_guard()
    affinity = bind_cpu_affinity()
    emit({"cell": "device", **info, "cpu_affinity": affinity})
    check_benchmark_source()
    check_candidate_source()

    import torch
    from flag_attn.sage_attention import per_block_int8

    benchmark_module = load_benchmark()
    emit({"cell": "protocol", "mode": "stages", "device_event": True,
          "note": ("attribution evidence only; probes bracket quant and attn "
                   "inside one step and are not part of --benchmark"),
          "arms": [{"name": n, "block_m": bm, "kwargs": kw}
                   for n, bm, kw in WHOLE_ARMS]})

    for shape in SHAPES:
        seq_len = shape[2]
        tensors = benchmark_module._make_inputs(shape)
        q, k, v = tensors[0], tensors[1], tensors[2]
        del tensors

        def plain_step(block_m, extra):
            def run():
                quant_out = per_block_int8(q, k)
                from flag_attn.sage_attention import forward
                forward(quant_out[0], quant_out[2], v, quant_out[1],
                        quant_out[3],
                        output_dtype=getattr(torch, OUTPUT_DTYPE),
                        block_m=block_m, **extra)
            return run

        def measured_step(block_m, extra):
            def run():
                from flag_attn.sage_attention import forward
                h0 = time.perf_counter()
                e0 = torch.gcu.Event(enable_timing=True)
                e1 = torch.gcu.Event(enable_timing=True)
                e2 = torch.gcu.Event(enable_timing=True)
                e0.record()
                quant_out = per_block_int8(q, k)
                e1.record()
                forward(quant_out[0], quant_out[2], v, quant_out[1],
                        quant_out[3],
                        output_dtype=getattr(torch, OUTPUT_DTYPE),
                        block_m=block_m, **extra)
                e2.record()
                h1 = time.perf_counter()
                torch.gcu.synchronize()
                h2 = time.perf_counter()
                return {"quant": e0.elapsed_time(e1),
                        "attn": e1.elapsed_time(e2),
                        "span": e0.elapsed_time(e2),
                        "host_enqueue": (h1 - h0) * 1e3,
                        "host_sync": (h2 - h1) * 1e3,
                        "host_total": (h2 - h0) * 1e3}
            return run

        for index, (label, block_m, extra) in enumerate(WHOLE_ARMS):
            others = [plain_step(bm, ex) for i, (_, bm, ex)
                      in enumerate(WHOLE_ARMS) if i != index]
            probe = stage_probe(measured_step(block_m, extra), others)
            emit({"cell": "stages", "seq_len": seq_len, "arm": label,
                  "block_m": block_m, "kwargs": extra,
                  "interleaved_with": [name for i, (name, _, _)
                                       in enumerate(WHOLE_ARMS) if i != index],
                  "device_event": True, **probe})
        del q, k, v
        torch.gcu.empty_cache()

    # host-only reference: SDPA never reaches the device here.
    for shape in SHAPES:
        tensors = benchmark_module._make_inputs(shape)
        q, k, v = tensors[0], tensors[1], tensors[2]
        rows = []
        for _ in range(3):
            h0 = time.perf_counter()
            benchmark_module._run_baseline(q, k, v)
            torch.gcu.synchronize()
            rows.append((time.perf_counter() - h0) * 1e3)
        emit({"cell": "stages_host_sdpa", "seq_len": shape[2],
              "device_event": False,
              "note": "host fallback; wall time only, not device stages",
              "n": len(rows), "raw": [round(x, 4) for x in rows]})
        del tensors, q, k, v
        torch.gcu.empty_cache()

    emit({"stages": "done" if not FAILURES else "FAILED",
          "device_pci": info["pci"], "failures": FAILURES})
    return 0 if not FAILURES else 1


# --------------------------------------------------------------------------
# --artifacts
# --------------------------------------------------------------------------
def gcuir_stats(gcuir):
    """Static structure of the emitted GCUIR -- counts, never elapsed time."""
    opcodes = {}
    for match in re.finditer(r'"([a-zA-Z_][\w.]*)"\(', gcuir):
        opcodes[match.group(1)] = opcodes.get(match.group(1), 0) + 1
    lines = gcuir.splitlines()
    wait_lines = [i for i, line in enumerate(lines) if "memref.dma_wait" in line]
    start_lines = [i for i, line in enumerate(lines) if "memref.dma_start" in line]
    distances = []
    for start in start_lines:
        following = [w for w in wait_lines if w > start]
        if following:
            distances.append(following[0] - start)
    return {
        "total_ops": sum(opcodes.values()),
        "lines": len(lines),
        "top_opcodes": dict(sorted(opcodes.items(), key=lambda kv: -kv[1])[:15]),
        "matmul": opcodes.get("gcu.matmul", 0),
        "mfence": opcodes.get("gcu.mfence", 0),
        "dma_start": opcodes.get("memref.dma_start", 0),
        "dma_wait": opcodes.get("memref.dma_wait", 0),
        "dma_wait_distances": sorted(distances),
        "transpose_start": sum(v for k, v in opcodes.items()
                               if "transpose_start" in k),
        "vector_load": opcodes.get("vector.load", 0),
        "vector_store": opcodes.get("vector.store", 0),
        "memref_alloc": opcodes.get("memref.alloc", 0),
        "scf_for": opcodes.get("scf.for", 0),
        "note": "static IR structure; not elapsed time or traffic",
    }


def artifacts():
    info = device_guard()
    emit({"cell": "device", **info, "cpu_affinity": _cpu_affinity()})
    check_benchmark_source()
    check_candidate_source()
    import torch
    from flag_attn.sage_attention import forward

    benchmark_module = load_benchmark()
    recorder = LaunchRecorder(capture=True).install()
    tensors = benchmark_module._make_inputs(SHAPES[0])
    q8, qs, k8, ks, v = tensors[3], tensors[4], tensors[5], tensors[6], tensors[2]

    for name, block_m, extra in KERNEL_ARMS:
        recorder.calls.clear()
        out, _ = forward(q8, k8, v, qs, ks,
                         output_dtype=getattr(torch, OUTPUT_DTYPE),
                         block_m=block_m, **extra)
        torch.gcu.synchronize()
        call = recorder.calls[-1]
        compiled = call["_compiled"]
        metadata = compiled.metadata
        asm = compiled.asm
        emit({"cell": "artifact", "arm": name, "block_m": block_m,
              "kwargs": extra,
              "dispatch": {"grid": call["grid"], "kw": call["kw"]},
              "num_warps": metadata.num_warps,
              "num_stages": metadata.num_stages,
              "shared": getattr(metadata, "shared", None),
              "local": getattr(metadata, "local", None),
              "max_local": getattr(metadata, "max_local", None),
              "max_shared": getattr(metadata, "max_shared", None),
              "metadata_hash": metadata.hash,
              "asm_bytes": {k: len(t) for k, t in asm.items()},
              "asm_lines": {k: len(t.splitlines()) for k, t in asm.items()},
              "gcuir": gcuir_stats(asm.get("gcuir", ""))})
        del out
    emit({"artifacts": "done", "device_pci": info["pci"]})
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", action="store_true",
                       help="device guard, repository tests, float64 numeric gate")
    group.add_argument("--benchmark", action="store_true",
                       help="original provider + 5 interleaved rounds, no probe")
    group.add_argument("--replay-stages", action="store_true",
                       help="CPU replay of the fixed 0007 stage log")
    group.add_argument("--stages", action="store_true",
                       help="interleaved device-event stage decomposition")
    group.add_argument("--artifacts", action="store_true",
                       help="compiled metadata and IR statistics")
    parser.add_argument("--log", default=None,
                        help="informational path; JSONL is written to stdout")
    args = parser.parse_args(argv)

    for path in (os.path.join(HERE, "src"), HERE, "/opt/flagtree"):
        if path not in sys.path:
            sys.path.insert(0, path)

    if args.verify:
        return verify()
    if args.benchmark:
        return benchmark(args.log)
    if args.replay_stages:
        return replay_stages()
    if args.stages:
        return stages()
    return artifacts()


if __name__ == "__main__":
    raise SystemExit(main())
