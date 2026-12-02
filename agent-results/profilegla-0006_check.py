#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PROFILEGLA-0006 formal check: attribution of the C200 GLA whole step.

Round framing (PROFILEGLA-0006).  PROFILEGLA-0005 ended with a measured, fully
opt-in caller-side closure gain (``epilogue.dot_sum``) that the *public*
benchmark cannot reach, because ``benchmark/test_chunk_gla_benchmark.py`` scores
``out.sum()`` with ``initial_state=None`` and ``output_final_state=False``.
This round therefore asks where the official entry's ~520 ms actually goes, and
whether any single change can move it.

Measured answer, reproduced by ``--verify`` on this SHA:

* the attention kernels themselves are ~17 launches / ~70 ms of the 520 ms;
* the remaining ~450 ms is caller-side autograd bookkeeping: ``out.sum()``
  seeds ``grad_o`` with stride ``(0,0,0,0)``, so ``.grad`` accumulation
  materialises broadcast adds at ~3 GB/s instead of elementwise copies at
  ~400 GB/s;
* the epilogue switch of PROFILEGLA-0005 is unreachable from this entry
  (``dot_sum`` has no call site inside ``chunk_gla``), so the original
  benchmark has no reachable gain.

``--verify`` re-establishes that attribution from this SHA and runs the
repository tests.  ``--benchmark`` runs the real baseline/experimental
comparison: same inputs, same device, alternating rounds, raw device-event
samples, numeric comparison and both the full-step and main-stage times.

Every process is pinned to GCU 4 (PCI ``0000:63:00.0``); every timed column runs
in its own interpreter (``profilegla-0006_side.py``) with the tree on
``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

# The scheduler captures stdout; without this every progress line would only
# appear when the buffer flushes, which looks like a hang for a 12-minute check.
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
SWITCH = "FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE"
STATE_SWITCH = "FLAGGEMS_ENFLAME_GLA_FUSED_STATE_SCAN"
ALLOWED_ENV = {SWITCH, STATE_SWITCH}
GLA_PREFIX = "FLAGGEMS_ENFLAME_GLA_"

# The archived tree of PROFILEGLA-0005, and the two commits this round compares:
# 090b87f = pre-epilogue baseline, 2280708 = the caller-side fusion candidate.
BASELINE = Path("/tmp/pgla5-baseline-090b87f")
BASELINE_SHA = "090b87f9856d851963fa9177494a27f36c3d465c"
CANDIDATE_SHA = "22807086146c4838cd1de5f2a112ec0703f18e3e"
START_SHA = "2d1e5477d6de9ac487641264f087d34e15a15701"

SIDE = ROOT / "agent-results/profilegla-0006_side.py"
BENCH_OUT = os.environ.get("PROFILEGLA_BENCH_OUT",
                           "/tmp/PROFILEGLA-0006-paired.jsonl")
VERIFY_OUT = os.environ.get("PROFILEGLA_VERIFY_OUT",
                            "/tmp/PROFILEGLA-0006-verify.json")
ROUNDS = int(os.environ.get("PROFILEGLA_ROUNDS", "3"))
SAMPLES = int(os.environ.get("PROFILEGLA_SAMPLES", "5"))
TENSORS = ("o", "ht", "dq", "dk", "dv", "dg", "dh0")
FIXED = dict(B=2, T=2048, H=16, K=512, V=512, dtype="bf16")
LOSS_REL_MAX = 1e-2
ORIG_CHANGE_MAX = 0.05
COLUMNS = (
    ("B_090b87f_eager", BASELINE_SHA, 0),
    ("C_2280708_eager", CANDIDATE_SHA, 0),
    ("F_2280708_fused", CANDIDATE_SHA, 1),
)

# The official entry's historical band and the two probe artifacts this round
# produced before the formal run (attribution only, never the verdict).
# The public entry is a *single* do_bench sample per call, so it inherits the
# host's drift; PROFILEGLA-0005 measured 503.7-533.2 ms on this device, this
# round's first baseline reads landed at 573.8 ms under load1 ~29.  The band is
# therefore informational: it is reported, never used to reject a round.
ENTRY_BAND = (460.0, 600.0)
ENTRY_BAND_0005 = (469.0, 556.0)
PROBE_RAW = {
    "p6-stageE": "2f9714b9c6422ab3a97407b5d2e4c257ac63bf186b0a29e0f8b7e3d4e6989d1d",
    "p6-stage1": "c8aacc0dd26c68bd952511f32910d44934df329e89dead9964ded5ff95df5002",
    "p6-stage2": "a4c6375b0da59ec5d6028be61a899416169ac489f0330311b2029e577f28cc38",
    "p6-stage3": "ac9c2f63283012d022b84eff8f3759241763a4bbca1dbfdab4e4c691489a8298",
}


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
        if bus:
            return str(bus), None
        return None, f"device {index} present but no bus id in efsmi output"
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
        raise SystemExit(f"FAIL: stream device {stream} is not GCU {HOST_DEVICE_INDEX}")
    pci, why = _device_pci()
    if pci is None:
        raise SystemExit(f"FAIL: cannot confirm the PCI address of GCU "
                         f"{HOST_DEVICE_INDEX}: {why}")
    if EXPECTED_PCI not in pci:
        raise SystemExit(f"FAIL: GCU {HOST_DEVICE_INDEX} reports PCI {pci}, "
                         f"expected {EXPECTED_PCI}")
    print(f"device: gcu:{current}  stream: {stream}  pci: {pci}")
    return {"device": current, "stream": str(stream), "pci": pci}


def check_scope_env():
    stray = {k: v for k, v in os.environ.items()
             if k.startswith(GLA_PREFIX) and k not in ALLOWED_ENV}
    if stray:
        raise SystemExit(f"FAIL: unexpected GLA switches set: {stray}")
    if os.environ.get(STATE_SWITCH, "0") != "0":
        raise SystemExit(f"FAIL: {STATE_SWITCH} must stay 0 this round")


def _clean_env(extra=None, tree=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith(GLA_PREFIX)}
    tree = Path(tree or ROOT)
    env["PYTHONPATH"] = f"{tree/'src'}:{tree}:/opt/flagtree"
    env.setdefault("TRITON_F32_DEFAULT", "ieee")
    env.update(extra or {})
    return env


def _run(cmd, env=None, timeout=3600):
    argv = ["taskset", "-c", CPU, *[str(c) for c in cmd]]
    t0 = time.time()
    proc = subprocess.run(argv, capture_output=True, text=True, env=env,
                          timeout=timeout, cwd=str(ROOT))
    return {"cmd": [str(c) for c in cmd], "rc": proc.returncode,
            "wall_s": round(time.time() - t0, 2),
            "stdout": proc.stdout[-16000:], "stderr": proc.stderr[-4000:]}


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


def _tree_of(sha):
    return BASELINE if sha == BASELINE_SHA else ROOT


def active_columns():
    """The archived 090b87f checkout is optional: if this container lost /tmp,
    the round still compares the candidate eagerly vs fused, and says so."""
    cols = [c for c in COLUMNS if _tree_of(c[1]).is_dir()]
    names = {c[0] for c in cols}
    if not {"C_2280708_eager", "F_2280708_fused"} <= names:
        raise SystemExit(f"FAIL: candidate tree {ROOT} or its columns are "
                         f"missing: {sorted(names)}")
    return cols


def side_call(sha, fused, *args, tag="", timeout=3000):
    tree = _tree_of(sha)
    cmd = [PY, str(SIDE), "--tree", str(tree), "--expect-sha", sha,
           "--fused", str(fused), *args]
    if tag:
        cmd += ["--tag", str(tag)]
    r = _run(cmd, env=_clean_env(tree=tree), timeout=timeout)
    payloads = []
    for line in r["stdout"].splitlines():
        parts = line.split(" ", 1)
        if len(parts) == 2 and parts[0].startswith("SIDE_"):
            try:
                payloads.append(json.loads(parts[1]))
            except ValueError:
                pass
    return payloads, r


def _pick(payloads, key, r, what):
    got = next((p for p in payloads if key in p), None)
    if got is None:
        raise SystemExit(f"FAIL: {what} produced no {key}: rc={r['rc']} "
                         f"{r['stdout'][-2200:]}{r['stderr'][-1000:]}")
    return got


# --------------------------------------------------------------------------
# fixed workload (identical to PROFILEGLA-0003/0004/0005: FP64 seed 42)
# --------------------------------------------------------------------------
def _dt(name):
    import torch
    return {"fp16": torch.float16, "bf16": torch.bfloat16,
            "fp32": torch.float32}[name]


def fixed_inputs(dtype="bf16", B=2, T=2048, H=16, K=512, V=512, seed=42):
    import torch
    import torch.nn.functional as F

    dev = torch.device(f"gcu:{HOST_DEVICE_INDEX}")
    dt = _dt(dtype)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
    k = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
    v = torch.rand(B, T, H, V, dtype=torch.float64, generator=gen)
    gl = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
    g = F.logsigmoid(gl)
    do = torch.randn(B, T, H, V, dtype=torch.float64, generator=gen)
    h0 = torch.rand(B, H, K, V, dtype=torch.float64, generator=gen)
    dht = torch.randn(B, H, K, V, dtype=torch.float64, generator=gen)
    return dict(q=q.to(dt).to(dev).requires_grad_(),
                k=k.to(dt).to(dev).requires_grad_(),
                v=v.to(dt).to(dev).requires_grad_(),
                g=g.to(dt).to(dev).requires_grad_(),
                h0=h0.to(torch.float32).to(dev).requires_grad_(),
                do=do.to(dt).to(dev), dht=dht.to(torch.float32).to(dev),
                scale=K ** -0.5)


def _epi():
    import importlib
    return importlib.import_module(
        "flag_attn.runtime.backend._enflame.FLA.gla.epilogue")


def _digest(tensor):
    import torch
    x = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(tuple(x.shape)).encode())
    h.update(str(x.dtype).encode())
    h.update(x.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def fingerprint(t):
    h = hashlib.sha256()
    for name in ("q", "k", "v", "g", "h0", "do", "dht"):
        h.update(name.encode())
        h.update(_digest(t[name]).encode())
    return h.hexdigest()


def run_step(t, fused, capture=False, value=False):
    """chunk_gla + reduction pair + backward, the augmented whole step."""
    from flag_attn import chunk_gla

    epi = _epi()
    epi.FUSED_EPILOGUE_ENABLED = bool(fused)
    for x in (t["q"], t["k"], t["v"], t["g"], t["h0"]):
        x.grad = None
    o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"], scale=t["scale"],
                      initial_state=t["h0"], output_final_state=True,
                      cu_seqlens=None)
    loss = epi.dot_sum(o, t["do"]) + epi.dot_sum(ht, t["dht"])
    scalar = float(loss.detach()) if value else None
    loss.backward()
    if not capture:
        return scalar
    out = {"o": o.detach().clone(), "ht": ht.detach().clone()}
    for name, tensor in (("dq", t["q"]), ("dk", t["k"]), ("dv", t["v"]),
                         ("dg", t["g"]), ("dh0", t["h0"])):
        out[name] = tensor.grad.detach().clone()
    return scalar, out


def event_samples(fn, samples, warmup=2):
    import torch
    for _ in range(warmup):
        fn()
    torch.gcu.synchronize()
    out = []
    for _ in range(samples):
        e0 = torch.gcu.Event(enable_timing=True)
        e1 = torch.gcu.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        out.append(round(e0.elapsed_time(e1), 4))
    return out


def _med(xs):
    return round(statistics.median(xs), 4)


def _bitwise(cur, ref):
    import torch
    if cur.shape != ref.shape or cur.dtype != ref.dtype:
        return False
    return bool(torch.equal(cur, ref))


# --------------------------------------------------------------------------
# --verify
# --------------------------------------------------------------------------
def check_default_off():
    code = (
        "import json,torch;torch.gcu.set_device(4);"
        "from flag_attn.runtime.backend._enflame.FLA.gla import epilogue as e;"
        "x=torch.randn(4096,device='gcu:4',dtype=torch.bfloat16);"
        "y=torch.randn_like(x);"
        "a=e.dot_sum(x,y);b=(x*y).sum();"
        "print(json.dumps({'flag':bool(e.FUSED_EPILOGUE_ENABLED),"
        "'bitwise':bool(torch.equal(a,b))}))"
    )
    r = _run([PY, "-c", code], env=_clean_env())
    ok = False
    if r["rc"] == 0:
        line = [l for l in r["stdout"].splitlines() if l.startswith("{")]
        if line:
            d = json.loads(line[-1])
            ok = (d["flag"] is False) and d["bitwise"]
    print(f"[verify] default-off eager expression: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(f"FAIL: default-off check: {r['stdout']} {r['stderr']}")
    return {"ok": ok, "wall_s": r["wall_s"]}


def check_env_wires_switch():
    """Prove the switch reaches the fused kernel, by counting its launches."""
    code = (
        "import json,torch;torch.gcu.set_device(4);"
        "from triton.runtime.jit import JITFunction;"
        "from flag_attn.runtime.backend._enflame.FLA.gla import epilogue as e;"
        "n={};inner=JITFunction.run;"
        "patched=lambda self,*a,**k:(n.__setitem__(self.fn.__name__,"
        "n.get(self.fn.__name__,0)+1),inner(self,*a,**k))[1];"
        "JITFunction.run=patched;"
        "x=torch.randn(1<<20,device='gcu:4',dtype=torch.bfloat16);"
        "y=torch.randn_like(x);a=e.dot_sum(x,y);torch.gcu.synchronize();"
        "JITFunction.run=inner;"
        "print(json.dumps({'flag':bool(e.FUSED_EPILOGUE_ENABLED),"
        "'calls':n,'reduced':float(a)}))"
    )
    on = _run([PY, "-c", code], env=_clean_env({SWITCH: "1", STATE_SWITCH: "0"}))
    off = _run([PY, "-c", code], env=_clean_env({SWITCH: "0", STATE_SWITCH: "0"}))

    def parse(r):
        line = [l for l in r["stdout"].splitlines() if l.startswith("{")]
        return json.loads(line[-1]) if (r["rc"] == 0 and line) else None
    d_on, d_off = parse(on), parse(off)
    ok = (d_on is not None and d_off is not None
          and d_on["flag"] is True and d_off["flag"] is False
          and d_on["calls"].get("_dot_reduce_kernel", 0) >= 1
          and "_dot_reduce_kernel" not in d_off["calls"])
    print(f"[verify] {SWITCH}: off launches "
          f"{d_off and d_off['calls']}, on launches "
          f"{d_on and d_on['calls']}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(f"FAIL: env wiring: on={on['stdout'][-600:]} "
                         f"off={off['stdout'][-600:]}")
    return {"on": d_on["calls"], "off": d_off["calls"]}


def check_no_call_site():
    """``chunk_gla`` must not reach ``dot_sum``: that is why the repository
    benchmark cannot move when only this switch is toggled."""
    hits = []
    for path in (ROOT / "src").rglob("*.py"):
        if path.name == "epilogue.py":
            continue
        for lineno, line in enumerate(path.read_text(errors="ignore")
                                      .splitlines(), 1):
            if "dot_sum" in line:
                hits.append(f"{path.relative_to(ROOT)}:{lineno}")
    print(f"[verify] dot_sum call sites outside epilogue.py: "
          f"{hits if hits else 'none'} ({'PASS' if not hits else 'FAIL'})")
    if hits:
        raise SystemExit(f"FAIL: unexpected dot_sum call sites: {hits}")
    return hits


def check_side_trees():
    """Every column must be the tree and HEAD it claims to be."""
    out, seen = {}, {}
    cols = active_columns()
    if len(cols) < len(COLUMNS):
        print(f"[verify] WARNING: {BASELINE} is absent, so the 090b87f column "
              f"is skipped; the round still measures candidate eager vs fused")
    for name, sha, fused in cols:
        payloads, r = side_call(sha, fused, "--selfcheck")
        got = _pick(payloads, "kind", r, f"selfcheck {name}")
        tree = _tree_of(sha)
        has_epi = (sha == CANDIDATE_SHA)
        ok = (r["rc"] == 0 and got.get("code_sha") == sha
              and bool(got.get("fused")) == bool(fused)
              and got.get("epilogue_present") is has_epi
              # The baseline tree has no epilogue.py, so the module flag does
              # not exist there; a missing flag is only acceptable for the
              # eager side of a tree that genuinely lacks the file.
              and (got.get("switch_flag") is bool(fused)
                   or (not fused and not has_epi
                       and got.get("switch_flag") is None))
              and got.get("pci", "").endswith(EXPECTED_PCI)
              and got.get("device") == HOST_DEVICE_INDEX
              and str(tree) in got.get("flag_attn", ""))
        print(f"[verify] side {name}: HEAD={str(got.get('sha'))[:7]} "
              f"code={str(got.get('code_sha'))[:7]} "
              f"fused={got.get('fused')} epilogue={got.get('epilogue_present')} "
              f"tree={Path(str(got.get('tree'))).name} pci={got.get('pci')} "
              f"device={got.get('device')}: {'PASS' if ok else 'FAIL'}")
        if not ok:
            raise SystemExit(f"FAIL: side identity for {name}: rc={r['rc']} "
                             f"{r['stdout'][-1800:]}{r['stderr'][-800:]}")
        out[name] = got
        seen[name] = (got.get("chunk_gla_sha256"), got.get("chunk_h_sha256"),
                      got.get("utils_sha256"))
    mine = (_sha256(ROOT / "src/flag_attn/runtime/backend/_enflame/FLA/gla/chunk_gla.py"),
            _sha256(ROOT / "src/flag_attn/runtime/backend/_enflame/FLA/chunk_h.py"),
            _sha256(ROOT / "src/flag_attn/runtime/backend/_enflame/FLA/utils.py"))
    same = len(set(seen.values())) == 1 and all(v == mine for v in seen.values())
    print(f"[verify] kernel sources identical across all three columns: "
          f"{'PASS' if same else 'FAIL'}")
    if not same:
        raise SystemExit(f"FAIL: kernel sources differ: {seen} vs {mine}")
    return {"columns": out, "columns_used": [c[0] for c in cols],
            "baseline_available": BASELINE.is_dir(),
            "sources": {"candidate": mine, "identical": same}}


def check_three_column_numeric(t):
    """B, C, F must produce bitwise-identical public tensors."""
    fp = fingerprint(t)
    cols = {}
    used = active_columns()
    for name, sha, fused in used:
        payloads, r = side_call(sha, fused, "--numeric", tag=name)
        got = _pick(payloads, "digests", r, f"numeric {name}")
        if got["fingerprint"] != fp:
            raise SystemExit(f"FAIL: {name} consumed different inputs: "
                             f"{got['fingerprint']} != {fp}")
        want = 1 if fused else 0
        if got.get("dot_reduce_calls", 0) < want:
            raise SystemExit(f"FAIL: {name} ran dot_sum but did not launch "
                             f"_dot_reduce_kernel: {json.dumps(got.get('kernels'))}")
        if not fused and got.get("dot_reduce_calls"):
            raise SystemExit(f"FAIL: {name} is an eager column but launched "
                             f"_dot_reduce_kernel")
        cols[name] = got
    per = {n: {k: cols[n]["digests"][k] for k in TENSORS} for n in cols}
    same = {k: len({per[n][k] for n in cols}) == 1 for k in TENSORS}
    bad = [k for k, v in same.items() if not v]
    ref = cols[used[0][0]]["loss"]
    rel = {n: abs(cols[n]["loss"] - ref) / abs(ref) for n in cols}
    ok = not bad and all(v < LOSS_REL_MAX for v in rel.values())
    joined = " ".join(f"{n.split('_')[0]}={cols[n]['loss']:.4f}" for n in cols)
    _ = fp
    print(f"[verify] three columns B/C/F seven tensors bitwise={not bad} "
          f"{bad if bad else ''}  losses {joined}  max_rel="
          f"{max(rel.values()):.3e}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(f"FAIL: columns disagree: {bad} {rel}")
    return {"all_bitwise": not bad, "bitwise": same,
            "losses": {n: cols[n]["loss"] for n in cols},
            "rel_to_baseline": rel, "fingerprint": fp, "digests": per,
            "dot_reduce_calls": {n: cols[n].get("dot_reduce_calls")
                                 for n in cols},
            "kernel_counts": {n: cols[n].get("kernel_calls") for n in cols}}


def check_fp64_reference(t, scalar):
    """Compare both switch sides against float64 arithmetic on the very bf16
    tensors the kernels produced: that isolates the reduction, the only thing
    the switch changes."""
    from flag_attn import chunk_gla
    _epi().FUSED_EPILOGUE_ENABLED = False
    for x in (t["q"], t["k"], t["v"], t["g"], t["h0"]):
        x.grad = None
    o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"], scale=t["scale"],
                      initial_state=t["h0"], output_final_state=True,
                      cu_seqlens=None)
    # The GCU has no float64: ``.double()`` on device silently degrades to
    # float32 (torch warns "GCU not support Double use Float"), which would
    # make a "float64 reference" meaningless.  The reduction is a scalar, so
    # move the very bf16 tensors to the host and accumulate in real float64.
    oc, doc = o.detach().cpu(), t["do"].detach().cpu()
    htc, dhtc = ht.detach().cpu(), t["dht"].detach().cpu()
    ref = ((oc.double() * doc.double()).sum()
           + (htc.double() * dhtc.double()).sum()).item()
    rel = {side: abs(scalar[side] - ref) / abs(ref) for side in scalar}
    not_worse = rel["fused"] <= rel["eager"] * 1.05
    ok = (rel["eager"] < LOSS_REL_MAX and rel["fused"] < LOSS_REL_MAX
          and not_worse)
    print(f"[verify] reduction vs float64 on the same bf16 tensors: eager "
          f"{rel['eager']:.3e} fused {rel['fused']:.3e} (limit "
          f"{LOSS_REL_MAX:.1e}, fused-not-worse={not_worse}): "
          f"{'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(f"FAIL: reduction accuracy outside the declared bound: "
                         f"{rel} (limit {LOSS_REL_MAX})")
    return {"ref_same_tensors": ref, "scalar": scalar, "rel": rel,
            "fused_not_worse": not_worse}


def check_fixed_bitwise(t):
    """In-process switch A/B on the augmented step."""
    per, scalar = {}, {}
    for fused in (False, True):
        s, tensors = run_step(t, fused, capture=True, value=True)
        per["fused" if fused else "eager"] = tensors
        scalar["fused" if fused else "eager"] = s
    same = {n: _bitwise(per["fused"][n], per["eager"][n]) for n in TENSORS}
    _epi().FUSED_EPILOGUE_ENABLED = False
    ok = all(same.values())
    print(f"[verify] in-process seven public tensors bitwise identical: "
          f"{'PASS' if ok else 'FAIL'} {same}")
    if not ok:
        raise SystemExit(f"FAIL: tensors differ between switch sides: {same}")
    return same, scalar


def check_attribution():
    """Re-establish this round's attribution from *this* SHA.

    The official entry spends most of its ~520 ms outside the attention
    kernels.  Two independent facts are asserted here:

    1. ``out.sum()`` hands ``chunk_gla`` a stride-0 ``grad_o`` (a broadcast
       view), so ``.grad`` accumulation materialises full-size adds.
    2. The closure with accumulation is much slower than the same closure with
       fresh ``.grad`` buffers, while the kernel census of both is identical.
       The gap is therefore caller-side, not kernel-side.
    """
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(ROOT / "benchmark"))
    import test_chunk_gla_benchmark as B

    q, k, v, gl, kwargs = B._build_inputs(FIXED["B"], FIXED["T"], FIXED["H"],
                                          FIXED["K"], torch.bfloat16,
                                          requires_grad=True)
    params = (q, k, v, gl)

    def full():
        for p in params:
            if p.grad is not None:
                p.grad.zero_()
        g = F.logsigmoid(gl)
        out = B.flag_attn_chunk_gla(q, k, v, g, **kwargs)
        if isinstance(out, tuple):
            out = out[0]
        out.sum().backward()

    def fresh():
        for p in params:
            p.grad = None
        g = F.logsigmoid(gl)
        out = B.flag_attn_chunk_gla(q, k, v, g, **kwargs)
        if isinstance(out, tuple):
            out = out[0]
        out.sum().backward()

    for _ in range(2):
        full()
    torch.gcu.synchronize()

    seen = {}

    class Grab(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, go):
            seen.update(stride=list(go.stride()),
                        contiguous=bool(go.is_contiguous()),
                        storage_bytes=go.untyped_storage().nbytes(),
                        dtype=str(go.dtype), numel=go.numel())
            return go

    o = Grab.apply(B.flag_attn_chunk_gla(q, k, v, F.logsigmoid(gl), **kwargs)[0])
    o.sum().backward()
    torch.gcu.synchronize()
    zero_stride = seen.get("stride") == [0, 0, 0, 0]

    acc = event_samples(full, 3)
    fresh_ms = event_samples(fresh, 3)
    ratio = _med(fresh_ms) / _med(acc)
    ok = zero_stride and ratio < 0.6
    print(f"[verify] attribution: grad_o stride={seen.get('stride')} "
          f"contiguous={seen.get('contiguous')} storage_bytes="
          f"{seen.get('storage_bytes')}; official closure with .grad "
          f"accumulation {_med(acc)} ms vs fresh .grad {_med(fresh_ms)} ms "
          f"(x{ratio:.4f}, limit 0.6): {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(f"FAIL: attribution does not reproduce from this SHA: "
                         f"stride={seen} acc={acc} fresh={fresh_ms}")
    return {"grad_o": seen, "accumulate_ms": acc, "fresh_ms": fresh_ms,
            "accumulate_median": _med(acc), "fresh_median": _med(fresh_ms),
            "fresh_over_accumulate": round(ratio, 4)}


def _phases_once(store={}):
    """One ``--phases`` process serves both the census and the ceiling."""
    if "p" not in store:
        payloads, r = side_call(CANDIDATE_SHA, 0, "--phases", timeout=3600)
        _pick(payloads, "dispatch", r, "phases")
        store["p"] = next(p for p in payloads if "dispatch_total_ms" in p)
    return store["p"]


def check_kernel_share(phases=None):
    """The attention kernels must be a minority of the official closure."""
    if phases is None:
        phases = _phases_once()
    total = phases["dispatch_total_ms"]
    acc = _med(phases["closure_accumulate"])
    share = total / acc
    ok = share < 0.30 and phases["dispatch_launches"] >= 10
    print(f"[verify] per-launch census of the official closure: "
          f"{phases['dispatch_launches']} launches, {total} ms of "
          f"{acc} ms device-event closure (share {share:.3f} < 0.30): "
          f"{'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(f"FAIL: kernel share unexpected: {total}/{acc} "
                         f"({share}) launches={phases['dispatch_launches']}")
    return {"launches": phases["dispatch_launches"], "kernel_ms": total,
            "closure_ms": acc, "share": round(share, 4),
            "dispatch": phases["dispatch"]}


def check_kernel_ceiling(_ignored=None):
    """The decisive bound of this round: make every GLA kernel a no-op and keep
    the rest of the official closure intact.  What survives is caller-side
    work that no kernel optimisation can remove, so
    ``1 - noop/closure`` is the *ceiling* on any kernel-side gain.
    """
    phases = _phases_once()
    if not phases.get("noop_ok"):
        raise SystemExit("[verify] FAIL: no-op kernel control did not run: "
                         f"{phases.get('noop_error')}")
    acc = _med(phases["closure_accumulate"])
    noop = _med(phases["noop_closure"])
    ceiling = 1 - noop / acc
    ok = ceiling < 0.15
    print(f"[verify] kernel ceiling: official closure {acc} ms, same closure "
          f"with all {phases['noop_launches_skipped']} GLA launches skipped "
          f"{noop} ms -> making every kernel free can save at most "
          f"{ceiling * 100:.2f}% (predicted <15%): {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(f"FAIL: kernel-side ceiling is larger than predicted: "
                         f"{ceiling}")
    return {"reproduced": True, "closure_ms": acc, "noop_ms": noop,
            "ceiling": round(ceiling, 4),
            "launches_skipped": phases["noop_launches_skipped"],
            "noop_samples": phases["noop_closure"],
            "closure_samples": phases["closure_accumulate"]}


def check_tests():
    tests = ["tests/flag_attn/test_chunk_gla.py",
             "tests/flag_attn/test_gla_dtype_dispatch.py"]
    r = _run([PY, "-m", "pytest", *tests, "-q"], env=_clean_env(), timeout=7200)
    tail = [l for l in r["stdout"].splitlines() if l.strip()][-3:]
    print(f"[verify] existing tests {' '.join(tests)}: rc={r['rc']} "
          f"wall={r['wall_s']}s :: {' | '.join(tail)}")
    if r["rc"] != 0:
        raise SystemExit(f"FAIL: repository tests failed:\n"
                         f"{r['stdout']}{r['stderr']}")
    return {"tests": tests, "rc": r["rc"], "wall_s": r["wall_s"],
            "tail": tail}


def ab_state(label):
    raw = ROOT / "agent-results/raw/gla008_ab_full.jsonl"
    meta = ROOT / "agent-results/raw/gla008_ab_full.jsonl.meta.jsonl"
    rows = len(raw.read_text().splitlines()) if raw.is_file() else 0
    metas = len(meta.read_text().splitlines()) if meta.is_file() else 0
    print(f"[verify] {label}: {raw.name} rows={rows} meta={metas}")
    return {"rows": rows, "meta": metas,
            "sha256": _sha256(raw) if raw.is_file() else None}


def cmd_verify(args):
    info = require_gcu4()
    check_scope_env()
    t = fixed_inputs(FIXED["dtype"])
    fp = fingerprint(t)
    print(f"[verify] fixed workload {FIXED}  rounds={ROUNDS} "
          f"samples={SAMPLES}")
    head = _run(["git", "rev-parse", "HEAD"])["stdout"].strip()
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])["stdout"].strip()
    dirty = _run(["git", "status", "--porcelain"])["stdout"].strip()
    print(f"[verify] sha {head}  branch {branch}")
    print(f"[verify] working tree {'clean' if not dirty else 'dirty'}")
    # This script is committed *with* the round's artifacts, so by the time the
    # scheduler runs it HEAD has moved past START_SHA.  Accept an ancestor whose
    # measured code is still byte-identical, and say which case it is, rather
    # than rejecting every run made after the commit.
    ancestor = _run(["git", "merge-base", "--is-ancestor", START_SHA, head])["rc"] == 0
    code_diff = (_run(["git", "diff", "--stat", START_SHA, head, "--",
                       "src", "tests", "benchmark"])["stdout"].strip()
                 if ancestor else "not-an-ancestor")
    if not ancestor or code_diff:
        raise SystemExit(f"FAIL: HEAD {head} is not this round's start {START_SHA} "
                         f"with identical code (ancestor={ancestor}, "
                         f"diff={code_diff or 'empty'})")
    print(f"[verify] measured code equals {START_SHA[:7]}: ancestor=True "
          f"src/tests/benchmark diff=empty")
    diff = _run(["git", "diff", "--stat", CANDIDATE_SHA, head, "--",
                 "src", "tests", "benchmark"])["stdout"].strip()
    print(f"[verify] measured code equals {CANDIDATE_SHA[:7]}: "
          f"src/tests/benchmark diff={'empty' if not diff else diff}")
    if diff:
        raise SystemExit(f"FAIL: measured code drifted from "
                         f"{CANDIDATE_SHA}: {diff}")
    ab_before = ab_state("full_call_ab raw before this round")

    default_off = check_default_off()
    wiring = check_env_wires_switch()
    sites = check_no_call_site()
    trees = check_side_trees()
    numeric = check_three_column_numeric(t)
    bitwise, scalar = check_fixed_bitwise(t)
    fp64 = check_fp64_reference(t, scalar)
    attrib = check_attribution()
    phases = check_kernel_share()
    ceiling = check_kernel_ceiling(phases)
    tests = check_tests()
    payload = {"device": info, "fixed": FIXED, "sha": head, "branch": branch,
               "dirty": dirty, "fingerprint": fp,
               "code_matches_candidate": True, "candidate_sha": CANDIDATE_SHA,
               "default_off": default_off, "wiring": wiring,
               "dot_sum_sites": sites, "trees": trees, "numeric": numeric,
               "bitwise": bitwise, "fp64": fp64, "attribution": attrib,
               "phases": phases, "kernel_ceiling": ceiling,
               "tests": tests, "ab_raw_before": ab_before}
    Path(VERIFY_OUT).parent.mkdir(parents=True, exist_ok=True)
    Path(VERIFY_OUT).write_text(json.dumps(payload, indent=1, default=str))
    print(f"[verify] evidence -> {VERIFY_OUT}")
    print("VERIFY_OK")


# --------------------------------------------------------------------------
# --benchmark
# --------------------------------------------------------------------------
def make_closures(t):
    from flag_attn import chunk_gla
    from flag_attn.runtime.backend._enflame.FLA import chunk_h
    from flag_attn.runtime.backend._enflame.FLA.cumsum import chunk_local_cumsum

    epi = _epi()
    q, k, v, g, h0, do, dht, scale = (t["q"], t["k"], t["v"], t["g"],
                                      t["h0"], t["do"], t["dht"], t["scale"])
    gk = chunk_local_cumsum(g.detach(), 64, scale=1.4426950216,
                            cu_seqlens=None)

    def fwd():
        return chunk_gla(q=q, k=k, v=v, g=g, scale=scale, initial_state=h0,
                         output_final_state=True, cu_seqlens=None)

    def pair(o, ht):
        return epi.dot_sum(o, do) + epi.dot_sum(ht, dht)

    def full():
        for x in (q, k, v, g, h0):
            x.grad = None
        o, ht = fwd()
        pair(o, ht).backward()
        return o, ht

    def state():
        return chunk_h.chunk_fwd_h(k=k.detach(), v=v.detach(), g=None, gk=gk,
                                   gv=None, h0=h0.detach(),
                                   output_final_state=True, cu_seqlens=None,
                                   chunk_size=64, states_in_fp32=False)

    o, ht = fwd()
    return dict(full=full, fwd=fwd, state=state,
                epi_pair=lambda: pair(o, ht), o=o, ht=ht)


def stage_numeric(t, fh):
    same, scalar = {}, {}
    for fused in (False, True):
        s, tensors = run_step(t, fused, capture=True, value=True)
        key = "fused" if fused else "eager"
        scalar[key] = s
        same[key] = tensors
    bitwise = {n: _bitwise(same["fused"][n], same["eager"][n]) for n in TENSORS}
    _epi().FUSED_EPILOGUE_ENABLED = False
    payload = {"bitwise": bitwise, "all_bitwise": all(bitwise.values()),
               "loss_eager": scalar["eager"], "loss_fused": scalar["fused"],
               "loss_abs_diff": abs(scalar["fused"] - scalar["eager"]),
               "loss_rel_diff": (abs(scalar["fused"] - scalar["eager"])
                                 / abs(scalar["eager"]))}
    _emit(fh, "NUMERIC", payload)
    print(f"[bench] numeric seven tensors bitwise={payload['all_bitwise']}  "
          f"loss {scalar['eager']:.6f} vs {scalar['fused']:.6f} "
          f"(rel {payload['loss_rel_diff']:.3e})")
    return payload


def stage_entry(fh):
    """The public benchmark entry, both SHAs, each in its own process.

    ``do_bench(warmup=10, rep=20)`` treats both arguments as *millisecond*
    budgets, so a ~500 ms closure yields exactly one sample per call.  A single
    pair of numbers cannot resolve 5%, so the entry is repeated in alternating
    rounds, and every round also records ``SAMPLES`` device-event samples of the
    identical closure without changing any part of it.
    """
    rows = []
    for r in range(ROUNDS):
        order = [("B_090b87f", BASELINE_SHA), ("C_2280708", CANDIDATE_SHA)]
        if r % 2:
            order.reverse()
        row = {"round": r, "order": [n for n, _ in order]}
        for name, sha in order:
            payloads, run = side_call(sha, 0, "--entry", str(SAMPLES),
                                      timeout=2400)
            got = _pick(payloads, "fwd_bwd_ms", run, f"entry {name}")
            row[name] = got
        row["rel_change"] = round(
            abs(row["C_2280708"]["fwd_bwd_ms"] - row["B_090b87f"]["fwd_bwd_ms"])
            / row["B_090b87f"]["fwd_bwd_ms"], 4)
        row["samples_rel_change"] = round(
            abs(row["C_2280708"]["official_median_ms"]
                - row["B_090b87f"]["official_median_ms"])
            / row["B_090b87f"]["official_median_ms"], 4)
        rows.append(row)
        _emit(fh, "STAGE_E0", {"round": r, "row": row})
    b_fb = [r["B_090b87f"]["fwd_bwd_ms"] for r in rows]
    c_fb = [r["C_2280708"]["fwd_bwd_ms"] for r in rows]
    b_s = [v for r in rows for v in r["B_090b87f"]["official_samples_ms"]]
    c_s = [v for r in rows for v in r["C_2280708"]["official_samples_ms"]]
    b_sm = [r["B_090b87f"]["official_median_ms"] for r in rows]
    c_sm = [r["C_2280708"]["official_median_ms"] for r in rows]
    change = abs(_med(c_fb) - _med(b_fb)) / _med(b_fb)
    change_s = abs(_med(c_sm) - _med(b_sm)) / _med(b_sm)
    inside = all(ENTRY_BAND[0] <= v <= ENTRY_BAND[1] for v in b_fb + c_fb)
    payload = {"baseline": [r["B_090b87f"] for r in rows],
               "candidate": [r["C_2280708"] for r in rows],
               "baseline_fwd_bwd": b_fb, "candidate_fwd_bwd": c_fb,
               "baseline_median": _med(b_fb), "candidate_median": _med(c_fb),
               "rel_change": round(change, 4),
               "per_round_rel_change": [r["rel_change"] for r in rows],
               "baseline_sample_medians": b_sm, "candidate_sample_medians": c_sm,
               "baseline_samples": b_s, "candidate_samples": c_s,
               "samples_rel_change": round(change_s, 4),
               "per_round_samples_rel_change": [r["samples_rel_change"]
                                                for r in rows],
               "within_5pct": change <= ORIG_CHANGE_MAX,
               "samples_within_5pct": change_s <= ORIG_CHANGE_MAX,
               "band": list(ENTRY_BAND),
               "all_within_band": inside,
               "band_0005": list(ENTRY_BAND_0005),
               "all_within_0005_band": all(
                   ENTRY_BAND_0005[0] <= v <= ENTRY_BAND_0005[1]
                   for v in b_fb + c_fb),
               "grad_o": rows[0]["B_090b87f"].get("grad_o"),
               "protocol": ("do_bench(warmup=10, rep=20, median) = 1 sample/run; "
                            f"plus {SAMPLES} device-event samples of the same "
                            "closure per round")}
    _emit(fh, "BASELINE_ENTRY", payload)
    print(f"[bench] original entry fwd+bwd (do_bench, 1 sample): 090b87f "
          f"{_med(b_fb)} ms {b_fb} vs 2280708 {_med(c_fb)} ms {c_fb} "
          f"({change * 100:.2f}% median, per-round "
          f"{payload['per_round_rel_change']}, limit 5%, band "
          f"{list(ENTRY_BAND)} ok={inside})")
    print(f"[bench] original entry, {SAMPLES} event samples of the same closure "
          f"per round: 090b87f {_med(b_sm)} ms {b_sm} vs 2280708 "
          f"{_med(c_sm)} ms {c_sm} ({change_s * 100:.2f}%)")
    return payload


def stage_a(t, fh, closures):
    epi = _epi()
    rows = []
    print(f"[bench] stage A: within-SHA switch A/B at {CANDIDATE_SHA[:7]}, "
          f"{ROUNDS} rounds x {SAMPLES} samples, alternating")
    for r in range(ROUNDS):
        order = [("eager", False), ("fused", True)]
        if r % 2:
            order.reverse()
        row = {"round": r, "order": [name for name, _ in order]}
        for name, fused in order:
            epi.FUSED_EPILOGUE_ENABLED = bool(fused)
            s = event_samples(closures["full"], SAMPLES)
            row[name] = {"ms": s, "median": _med(s)}
        row["ratio"] = round(row["fused"]["median"] / row["eager"]["median"], 4)
        rows.append(row)
        _emit(fh, "STAGE_A", {"round": r, "row": row})
    eager = [r["eager"]["median"] for r in rows]
    fused = [r["fused"]["median"] for r in rows]
    e_all = [v for r in rows for v in r["eager"]["ms"]]
    f_all = [v for r in rows for v in r["fused"]["ms"]]
    intervals = {"eager": [min(eager), max(eager)],
                 "fused": [min(fused), max(fused)]}
    overlap = not (max(intervals["fused"]) < min(intervals["eager"]))
    ratio = round(_med(fused) / _med(eager), 4)
    verdict = {"eager_median": _med(eager), "fused_median": _med(fused),
               "ratio_fused_over_eager": ratio, "ratio": ratio,
               "per_round_ratio": [r["ratio"] for r in rows],
               "eager_samples": e_all, "fused_samples": f_all,
               "round_intervals": intervals, "intervals_overlap": overlap,
               "all_rounds_below_0_55": all(r["ratio"] < 0.55 for r in rows)}
    _emit(fh, "STAGE_A_SUMMARY", verdict)
    print(f"[bench] stage A verdict eager {verdict['eager_median']} ms -> "
          f"fused {verdict['fused_median']} ms ratio(fused/eager) {ratio} "
          f"per-round {verdict['per_round_ratio']} overlap={overlap}")
    return verdict


def stage_b(t, fh, closures):
    epi = _epi()
    rows = {}
    print("[bench] stage B: main stages, both sides")
    for name, fused in (("eager", False), ("fused", True)):
        epi.FUSED_EPILOGUE_ENABLED = bool(fused)
        s = {"fwd": event_samples(closures["fwd"], SAMPLES),
             "epi_pair": event_samples(closures["epi_pair"], SAMPLES),
             "state": event_samples(closures["state"], SAMPLES),
             "full": event_samples(closures["full"], SAMPLES)}
        rows[name] = {k: {"ms": v, "median": _med(v)} for k, v in s.items()}
    _emit(fh, "STAGE_B", {"stages": rows})
    for stage in ("fwd", "epi_pair", "state", "full"):
        e = rows["eager"][stage]["median"]
        f = rows["fused"][stage]["median"]
        print(f"[bench]   {stage:9s} eager {e:9.3f}  fused {f:9.3f}  "
              f"ratio(fused/eager) {f / e:.4f}")
    return rows


def stage_c(t, fh):
    """The repository's own closures, imported verbatim, switch toggled."""
    import torch
    sys.path.insert(0, str(ROOT / "benchmark"))
    import test_chunk_gla_benchmark as B
    epi = _epi()
    rows = []
    print("[bench] stage C: repository benchmark closures "
          "(do_bench warmup=10 rep=20), alternating")
    for r in range(ROUNDS):
        order = [("off", False), ("on", True)]
        if r % 2:
            order.reverse()
        row = {"round": r, "order": [name for name, _ in order]}
        for name, fused in order:
            epi.FUSED_EPILOGUE_ENABLED = bool(fused)
            q, k, v, g, kwargs = B._build_inputs(FIXED["B"], FIXED["T"],
                                                 FIXED["H"], FIXED["K"],
                                                 torch.bfloat16)
            fwd = B._bench_ms(
                lambda: B.flag_attn_chunk_gla(q, k, v, g, **kwargs), 10, 20)
            q, k, v, g_logit, kwargs = B._build_inputs(
                FIXED["B"], FIXED["T"], FIXED["H"], FIXED["K"],
                torch.bfloat16, requires_grad=True)
            fb = B._bench_fwd_bwd_ms(B.flag_attn_chunk_gla, q, k, v, g_logit,
                                     kwargs, 10, 20)
            row[name] = {"fwd_only_ms": round(fwd, 4),
                         "fwd_bwd_ms": round(fb, 4)}
        rows.append(row)
        _emit(fh, "STAGE_C", {"round": r, "row": row})
    epi.FUSED_EPILOGUE_ENABLED = False
    off = [r["off"]["fwd_bwd_ms"] for r in rows]
    on = [r["on"]["fwd_bwd_ms"] for r in rows]
    off_f = [r["off"]["fwd_only_ms"] for r in rows]
    on_f = [r["on"]["fwd_only_ms"] for r in rows]
    change = abs(_med(on) - _med(off)) / _med(off)
    change_f = abs(_med(on_f) - _med(off_f)) / _med(off_f)
    verdict = {"off_samples": off, "on_samples": on,
               "off_median": _med(off), "on_median": _med(on),
               "rel_change_fwd_bwd": round(change, 4),
               "off_fwd_only_samples": off_f, "on_fwd_only_samples": on_f,
               "off_fwd_only_median": _med(off_f),
               "on_fwd_only_median": _med(on_f),
               "rel_change_fwd_only": round(change_f, 4),
               "within_5pct": change <= ORIG_CHANGE_MAX}
    _emit(fh, "STAGE_C_SUMMARY", verdict)
    print(f"[bench] stage C verdict fwd+bwd off {verdict['off_median']} -> on "
          f"{verdict['on_median']} ms ({change * 100:.2f}% change, limit 5%)")
    return verdict


def stage_x(t, fh, fp):
    """Three columns, each in its own fresh process, alternating per round."""
    cols = active_columns()
    names = [c[0] for c in cols]
    rows = []
    print(f"[bench] stage X: {len(cols)}-column paired, {ROUNDS} rounds x "
          f"{SAMPLES} samples, order rotated by round")
    for r in range(ROUNDS):
        order = list(cols)
        if r % 2:
            order.reverse()
        row = {"round": r, "order": [n for n, _, _ in order]}
        for name, sha, fused in order:
            payloads, run = side_call(sha, fused, "--samples", str(SAMPLES),
                                      tag=f"x{r}")
            got = _pick(payloads, "samples", run, f"column {name}")
            if len(got["samples"]) != SAMPLES:
                raise SystemExit(f"FAIL: {name} round {r} gave "
                                 f"{len(got['samples'])} samples, wanted "
                                 f"{SAMPLES}")
            if got["fingerprint"] != fp:
                raise SystemExit(f"FAIL: {name} round {r} used different "
                                 f"inputs: {got['fingerprint']} != {fp}")
            row[name] = {"ms": got["samples"],
                         "median": round(statistics.median(got["samples"]), 4),
                         "wall_s": run["wall_s"],
                         "fingerprint": got["fingerprint"],
                         "loss": got["loss"]}
        c = row["C_2280708_eager"]["median"]
        f = row["F_2280708_fused"]["median"]
        b = row.get("B_090b87f_eager", {}).get("median")
        if b is not None:
            row["ratio_tree"] = round(c / b, 4)
            row["ratio_total"] = round(f / b, 4)
        row["ratio_kernel"] = round(f / c, 4)
        rows.append(row)
        _emit(fh, "STAGE_X", {"round": r, "row": row})
    cols_med = {name: [r[name]["median"] for r in rows] for name in names}
    samples = {name: [v for r in rows for v in r[name]["ms"]] for name in names}
    intervals = {name: [min(cols_med[name]), max(cols_med[name])]
                 for name in names}
    overlap = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_, b_ = intervals[names[i]], intervals[names[j]]
            overlap[f"{names[i]}|{names[j]}"] = not (b_[1] < a_[0]
                                                     or a_[1] < b_[0])
    med = {name: _med(cols_med[name]) for name in names}
    verdict = {
        "medians": med,
        "ratio_kernel_fused_over_eager_same_tree": round(
            med["F_2280708_fused"] / med["C_2280708_eager"], 4),
        "per_round": [{k: r[k] for k in ("round", "ratio_kernel")}
                      for r in rows],
        "samples": samples,
        "round_intervals": intervals,
        "intervals_overlap": overlap,
        "sample_counts": {k: len(v) for k, v in samples.items()},
        "all_rounds_kernel_below_0_6": all(r["ratio_kernel"] < 0.6
                                           for r in rows),
        "columns_used": names,
    }
    if "B_090b87f_eager" in med:
        verdict["ratio_tree_candidate_eager_over_baseline"] = round(
            med["C_2280708_eager"] / med["B_090b87f_eager"], 4)
        verdict["ratio_total_fused_over_baseline"] = round(
            med["F_2280708_fused"] / med["B_090b87f_eager"], 4)
        verdict["per_round"] = [
            {k: r[k] for k in ("round", "ratio_tree", "ratio_kernel",
                               "ratio_total")} for r in rows]
        verdict["baseline_eager_median"] = med["B_090b87f_eager"]
        verdict["baseline_at_or_below_150ms"] = (
            med["B_090b87f_eager"] <= 150)
        verdict["tree_artifact_rejected"] = med["B_090b87f_eager"] > 150
        verdict["eager_columns_within_10pct"] = (
            abs(med["C_2280708_eager"] - med["B_090b87f_eager"])
            / med["B_090b87f_eager"] <= 0.10)
    _emit(fh, "STAGE_X_SUMMARY", verdict)
    shown = " | ".join(f"{n} {med[n]} ms" for n in names)
    print(f"[bench] stage X medians: {shown} (fused/eager same tree "
          f"x{verdict['ratio_kernel_fused_over_eager_same_tree']})")
    print(f"[bench] stage X overlap {overlap}")
    return verdict


def stage_p(t, fh, closures):
    """Pointwise kernel quality at the real tensor size, detached tensors."""
    import torch
    import triton
    import triton.language as tl

    o = closures["o"].detach()
    do = t["do"].detach()
    n = o.numel()
    x = o.reshape(-1)
    y = do.reshape(-1)
    z = torch.empty_like(x)

    @triton.jit
    def _mul(xp, yp, op, n_, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        off = pid * BLOCK + tl.arange(0, BLOCK)
        m = off < n_
        tl.store(op + off,
                 tl.load(xp + off, mask=m) * tl.load(yp + off, mask=m),
                 mask=m)

    grid = (triton.cdiv(n, 65536),)

    def triton_mul():
        _mul[grid](x, y, z, n, BLOCK=65536, num_warps=1)

    _epi().FUSED_EPILOGUE_ENABLED = True
    ops = {
        "eager_mul_out": lambda: torch.mul(x, y, out=z),
        "eager_copy": lambda: z.copy_(x),
        "eager_mul_sum": lambda: (x * y).sum(),
        "triton_mul": triton_mul,
        "fused_dot_sum": lambda: _epi().dot_sum(x, y),
        "fused_pair": closures["epi_pair"],
    }
    rows = {}
    for name, fn in ops.items():
        ms = event_samples(fn, SAMPLES, warmup=2)
        med = _med(ms)
        moved = 3 * n * 2 if name in ("eager_mul_out", "triton_mul") else None
        rows[name] = {"ms": ms, "median": med,
                      "gbps": (round(moved / (med * 1e-3) / 1e9, 2)
                               if moved else None)}
    _epi().FUSED_EPILOGUE_ENABLED = False
    eager = rows["eager_mul_out"]["median"]
    tri = rows["triton_mul"]["median"]
    verdict = {"n_elements": n, "bytes_moved_3n2": 3 * n * 2, "rows": rows,
               "eager_over_triton": round(eager / tri, 2),
               "eager_gbps": rows["eager_mul_out"]["gbps"],
               "triton_gbps": rows["triton_mul"]["gbps"]}
    _emit(fh, "POINTWISE", verdict)
    print(f"[bench] stage P N={n}: eager mul {eager} ms "
          f"({rows['eager_mul_out']['gbps']} GB/s) vs Triton mul {tri} ms "
          f"({rows['triton_mul']['gbps']} GB/s), ratio "
          f"{verdict['eager_over_triton']}x; fused_dot_sum "
          f"{rows['fused_dot_sum']['median']} ms")
    return verdict


def stage_official(t, fh):
    """Official-entry decomposition on the experimental side (attribution)."""
    payloads, r = side_call(CANDIDATE_SHA, 0, "--phases", timeout=3600)
    got = _pick(payloads, "dispatch", r, "official phases")
    phases = next(p for p in payloads if "dispatch_total_ms" in p)
    table = phases.pop("dispatch")
    _emit(fh, "STAGE_OFFICIAL", {**phases, "dispatch": table})
    acc = _med(phases["closure_accumulate"])
    fresh = _med(phases["closure_fresh"])
    print(f"[bench] stage O official closure on {CANDIDATE_SHA[:7]}: "
          f"zero4 {_med(phases['zero4'])}  logsigmoid "
          f"{_med(phases['logsigmoid'])}  fwd {_med(phases['fwd'])}  sum "
          f"{_med(phases['sum'])}  backward(accumulate) "
          f"{_med(phases['backward_accumulate'])}  backward(fresh) "
          f"{_med(phases['backward_fresh'])}  closure(accumulate) {acc}  "
          f"closure(fresh) {fresh} ms; kernels {phases['dispatch_total_ms']} "
          f"ms over {phases['dispatch_launches']} launches "
          f"({phases['dispatch_total_ms'] / acc:.3f} of the closure)")
    phases["dispatch"] = table
    for row in table:
        print(f"[bench]   {row['n']:3d} x {row['kernel']} grid={row['grid']} "
              f"warps={row['num_warps']} stages={row['num_stages']} "
              f"{row['total_ms']} ms")
    return phases


def cmd_benchmark(args):
    info = require_gcu4()
    check_scope_env()
    t = fixed_inputs(FIXED["dtype"])
    closures = make_closures(t)
    ab_before = ab_state("full_call_ab raw before benchmark")
    print(f"[bench] fixed {FIXED}  gcu:{HOST_DEVICE_INDEX} pci={info['pci']}  "
          f"rounds={ROUNDS} samples={SAMPLES}")
    Path(BENCH_OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(BENCH_OUT, "w") as fh:
        _emit(fh, "META", {
            "device": info, "fixed": FIXED, "rounds": ROUNDS,
            "samples": SAMPLES, "entry": "profilegla-0006_check",
            "baseline_sha": BASELINE_SHA, "candidate_sha": CANDIDATE_SHA,
            "baseline_tree": str(BASELINE),
            "columns": [c[0] for c in COLUMNS],
            "closure": "chunk_gla + (o*do).sum() + (ht*dht).sum() + backward",
            "git": _run(["git", "rev-parse", "HEAD"])["stdout"].strip(),
            "dirty": _run(["git", "status", "--porcelain"])["stdout"].strip(),
            "ab_raw_before": ab_before,
            "torch": __import__("torch").__version__,
            "triton": __import__("triton").__version__,
            "fingerprint": fingerprint(t)})
        numeric = stage_numeric(t, fh)
        official = stage_official(t, fh)
        ceiling = ({"reproduced": True,
                    "closure_ms": _med(official["closure_accumulate"]),
                    "noop_ms": _med(official["noop_closure"]),
                    "ceiling": round(1 - _med(official["noop_closure"])
                                     / _med(official["closure_accumulate"]), 4),
                    "launches_skipped": official["noop_launches_skipped"]}
                   if official.get("noop_ok")
                   else {"reproduced": False,
                         "error": official.get("noop_error")})
        entry = stage_entry(fh)
        a = stage_a(t, fh, closures)
        b = stage_b(t, fh, closures)
        c = stage_c(t, fh)
        x = stage_x(t, fh, fingerprint(t))
        p = stage_p(t, fh, closures)
        ab_after = ab_state("full_call_ab raw after benchmark")
        summary = {"numeric": numeric, "official": official, "entry": entry,
                   "kernel_ceiling": ceiling,
                   "stage_a": a, "stage_b": b, "stage_c": c, "stage_x": x,
                   "pointwise": p, "ab_raw_before": ab_before,
                   "ab_raw_after": ab_after, "out": BENCH_OUT}
        _emit(fh, "SUMMARY", summary)
    print(f"[bench] raw evidence -> {BENCH_OUT}")
    # A change smaller than the noise band is *not* a gain: the original entry,
    # its own device-event samples and the repository closure must all stay
    # inside 5%, and the kernel-side ceiling is reported separately.  Calling
    # this ``reachable_gain`` (as an earlier draft did) inverted the verdict.
    unchanged = (entry["within_5pct"] and entry["samples_within_5pct"]
                 and c["within_5pct"])
    summary = {"entry_within_5pct": entry["within_5pct"],
               "entry_samples_within_5pct": entry["samples_within_5pct"],
               "stage_c_within_5pct": c["within_5pct"],
               "original_entry_unchanged": unchanged,
               "kernel_side_ceiling": (ceiling.get("ceiling")
                                       if ceiling.get("reproduced") else None)}
    with open(BENCH_OUT, "a") as fh:
        _emit(fh, "DECISION", summary)
    print(f"[bench] decision: original entry median change "
          f"{entry['rel_change'] * 100:.2f}% (event samples "
          f"{entry['samples_rel_change'] * 100:.2f}%), stage C "
          f"{c['rel_change_fwd_bwd'] * 100:.2f}%, within_5pct="
          f"{entry['within_5pct']}/{entry['samples_within_5pct']}/"
          f"{c['within_5pct']} -> original_entry_unchanged={unchanged}; "
          f"kernel-side ceiling "
          f"{(ceiling.get('ceiling') or 0) * 100:.2f}%; "
          f"augmented closure ratio {a['ratio']} (same tree, same process), "
          f"cross-process fused/eager {x['ratio_kernel_fused_over_eager_same_tree']}")
    print(f"[bench] falsifiers: kernel_ceiling={ceiling['ceiling'] if ceiling.get('reproduced') else 'n/a'} "
          f"entry_in_band={entry['all_within_band']} "
          f"entry_in_0005_band={entry['all_within_0005_band']} "
          f"kernel_share={official['dispatch_total_ms'] / _med(official['closure_accumulate']):.3f} "
          f"within_sha_ratio={a['ratio']} "
          f"tree_artifact_rejected={x.get('tree_artifact_rejected')}")
    print("BENCHMARK_OK")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify", action="store_true")
    g.add_argument("--benchmark", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out and args.benchmark:
        global BENCH_OUT
        BENCH_OUT = args.out
    if args.verify:
        cmd_verify(args)
    else:
        cmd_benchmark(args)


if __name__ == "__main__":
    sys.exit(main())
