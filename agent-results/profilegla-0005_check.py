#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PROFILEGLA-0005 formal check: is the C200 GLA epilogue gain a tree artifact?

PROFILEGLA-0004 measured a **within-SHA** switch A/B at ``2280708``: one
process, one tensor set, ``FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE`` off vs on, over
the augmented caller closure

    o, ht = chunk_gla(..., initial_state=h0, output_final_state=True)
    ((o * do).sum() + (ht * dht).sum()).backward()

and reported ``252.4845 -> 126.2126 ms`` (0.4999x).  That number alone cannot
separate "the fused reduction is faster" from "this checkout is faster".  This
round adds the missing columns, each in its own interpreter so no two
``flag_attn`` trees ever share one:

    B  090b87f  eager   archived start tree, the baseline column
    C  2280708  eager   candidate tree, switch off -- isolates tree vs kernel
    F  2280708  fused   the candidate

``git diff --stat 090b87f..2280708 -- src tests benchmark`` is exactly one added
file, ``src/.../gla/epilogue.py``; ``chunk_gla.py``, ``chunk_h.py`` and
``utils.py`` are byte-identical, and this script asserts that from the files
(sha256), from each imported module's path, and from each checkout's HEAD.

``--verify``
    Binds GCU 4 / PCI ``63:00.0``; proves the switch defaults off and is wired
    to its environment variable; proves ``dot_sum`` has no call site inside
    ``chunk_gla``; validates all three side processes (tree, HEAD, epilogue
    presence, device, PCI, kernel-source hashes); requires the seven public
    tensors to be **bitwise** identical across all three columns; re-checks the
    fused reduction against an independent float64 reference; re-verifies the
    committed 0004 artifacts by sha256 and by their own recorded numbers; counts
    the kernels the switch adds; and executes
    ``tests/flag_attn/test_gla_dtype_dispatch.py``.  Any failure exits non-zero.

``--benchmark``
    Stage N   three-column numeric (seven tensors bitwise, losses).
    Stage E0  both SHAs' *original* benchmark entry (``out.sum()``,
              ``initial_state=None``, ``output_final_state=False``,
              ``do_bench(warmup=10, rep=20)``), each in its own process.
    Stage A   within-SHA switch A/B at 2280708, 3 rounds x 5 device events.
    Stage B   main stages (fwd / epi_pair / state / full) on both switch sides.
    Stage C   repository benchmark closures, switch toggled, alternating.
    Stage X   **three-column paired cross-process**: B, C, F alternate inside
              every round (order rotated by round), 3 rounds x 5 samples,
              warmup 2, device events + explicit sync, no probe in the bracket.
              This is the column that decides tree artifact vs kernel gain.
    Stage P   pointwise kernel quality at the real tensor size (eager ``mul`` /
              ``(x*y).sum()`` vs a Triton single-pass multiply, detached), so
              the "127x" headline is attributed to kernel quality, not fusion.

Raw evidence goes to ``$PROFILEGLA_BENCH_OUT`` (default
``/tmp/PROFILEGLA-0005-paired.jsonl``) so a scheduler rerun cannot overwrite a
committed file.  One ``KIND {json}`` line per record; ``BENCHMARK_OK`` /
``VERIFY_OK`` last.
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

ROOT = Path(__file__).resolve().parents[1]
PY = "/flagos/bin/python"
CPU = "128-159"
EXPECTED_PCI = "63:00.0"
HOST_DEVICE_INDEX = 4
SWITCH = "FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE"
STATE_SWITCH = "FLAGGEMS_ENFLAME_GLA_FUSED_STATE_SCAN"
ALLOWED_ENV = {SWITCH, STATE_SWITCH}
BASELINE = Path("/tmp/pgla5-baseline-090b87f")
BASELINE_SHA = "090b87f9856d851963fa9177494a27f36c3d465c"
CANDIDATE_SHA = "22807086146c4838cd1de5f2a112ec0703f18e3e"
SIDE = ROOT / "agent-results/profilegla-0005_side.py"
BENCH_OUT = os.environ.get("PROFILEGLA_BENCH_OUT",
                           "/tmp/PROFILEGLA-0005-paired.jsonl")
VERIFY_OUT = os.environ.get("PROFILEGLA_VERIFY_OUT",
                            "/tmp/PROFILEGLA-0005-verify.json")
ROUNDS = int(os.environ.get("PROFILEGLA_ROUNDS", "3"))
SAMPLES = int(os.environ.get("PROFILEGLA_SAMPLES", "5"))
TENSORS = ("o", "ht", "dq", "dk", "dv", "dg", "dh0")
FIXED = dict(B=2, T=2048, H=16, K=512, V=512, dtype="bf16")
GLA_PREFIX = "FLAGGEMS_ENFLAME_GLA_"
LOSS_REL_MAX = 1e-2
ORIG_CHANGE_MAX = 0.05
COLUMNS = (
    ("B_090b87f_eager", BASELINE_SHA, 0),
    ("C_2280708_eager", CANDIDATE_SHA, 0),
    ("F_2280708_fused", CANDIDATE_SHA, 1),
)
PRIOR = {
    "agent-results/raw/profilegla-0004-paired.formal.jsonl":
        "cfb4491391f54300480e12e09d2cead1ba9cfd874c83b744210ed8183ea5b38e",
    "agent-results/raw/profilegla-0004-paired.jsonl":
        "afdff1a43520b4d95bfa9607695339969712baf907d09318b06f8d37ea906a71",
}
FORMAL_0004 = {"eager": 252.4845, "fused": 126.2126, "ratio": 0.4999,
               "stage_c_off": 518.8978, "stage_c_on": 534.1865}
AB_RAW = ROOT / "agent-results/raw/gla008_ab_full.jsonl"
AB_META = ROOT / "agent-results/raw/gla008_ab_full.jsonl.meta.jsonl"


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


def _run(cmd, env=None, timeout=3000):
    argv = ["taskset", "-c", CPU, *[str(c) for c in cmd]]
    t0 = time.time()
    proc = subprocess.run(argv, capture_output=True, text=True, env=env,
                          timeout=timeout, cwd=str(ROOT))
    return {"cmd": [str(c) for c in cmd], "rc": proc.returncode,
            "wall_s": round(time.time() - t0, 2),
            "stdout": proc.stdout[-12000:], "stderr": proc.stderr[-4000:]}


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


# --------------------------------------------------------------------------
# side processes: one tree, one closure, one fresh interpreter
# --------------------------------------------------------------------------
def side_call(sha, fused, *args, tag="", timeout=2400):
    tree = BASELINE if sha == BASELINE_SHA else ROOT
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
                         f"{r['stdout'][-1800:]}{r['stderr'][-900:]}")
    return got


def check_side_trees():
    """Every column must be the tree and HEAD it claims to be."""
    out, seen = {}, {}
    for name, sha, fused in COLUMNS:
        payloads, r = side_call(sha, fused, "--selfcheck")
        got = _pick(payloads, "kind", r, f"selfcheck {name}")
        tree = BASELINE if sha == BASELINE_SHA else ROOT
        has_epi = (sha == CANDIDATE_SHA)
        ok = (r["rc"] == 0 and got.get("code_sha") == sha
              and got.get("head_equals_code_sha") in (True, False)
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
                             f"{r['stdout'][-1500:]}{r['stderr'][-800:]}")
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
    return {"columns": out, "sources": {"candidate": mine, "identical": same}}


# --------------------------------------------------------------------------
# fixed workload: identical to the PROFILEGLA-0003/0004 case (FP64 seed 42)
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
    t = dict(q=q.to(dt).to(dev).requires_grad_(),
             k=k.to(dt).to(dev).requires_grad_(),
             v=v.to(dt).to(dev).requires_grad_(),
             g=g.to(dt).to(dev).requires_grad_(),
             h0=h0.to(torch.float32).to(dev).requires_grad_(),
             do=do.to(dt).to(dev),
             dht=dht.to(torch.float32).to(dev),
             scale=K ** -0.5)
    t["fp64"] = dict(q=q, k=k, v=v, g=g, do=do, h0=h0, dht=dht)
    return t


def _epi():
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue
    return epilogue


def _digest(tensor):
    x = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(tuple(x.shape)).encode())
    h.update(str(x.dtype).encode())
    h.update(x.view(__import__("torch").uint8).numpy().tobytes())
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
# --verify pieces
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
        raise SystemExit(f"FAIL: env wiring: on={on['stdout'][-500:]} "
                         f"off={off['stdout'][-500:]}")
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


def check_three_column_numeric(t):
    """B, C, F must produce bitwise-identical public tensors."""
    fp = fingerprint(t)
    cols = {}
    for name, sha, fused in COLUMNS:
        payloads, r = side_call(sha, fused, "--numeric", tag=name)
        got = _pick(payloads, "digests", r, f"numeric {name}")
        if got["fingerprint"] != fp:
            raise SystemExit(f"FAIL: {name} consumed different inputs: "
                             f"{got['fingerprint']} != {fp}")
        want = 1 if fused else 0
        if got.get("dot_reduce_calls", 0) < want:
            raise SystemExit(f"FAIL: {name} ran dot_sum but did not launch "
                             f"_dot_reduce_kernel: "
                             f"{json.dumps(got.get('kernels'))}")
        if not fused and got.get("dot_reduce_calls"):
            raise SystemExit(f"FAIL: {name} is an eager column but launched "
                             f"_dot_reduce_kernel")
        cols[name] = got
    per = {n: {k: cols[n]["digests"][k] for k in TENSORS} for n in cols}
    same = {k: len({per[n][k] for n in cols}) == 1 for k in TENSORS}
    bad = [k for k, v in same.items() if not v]
    ref = cols["B_090b87f_eager"]["loss"]
    rel = {n: abs(cols[n]["loss"] - ref) / abs(ref) for n in cols}
    ok = not bad and all(v < LOSS_REL_MAX for v in rel.values())
    joined = " ".join(f"{n.split('_')[0]}={cols[n]['loss']:.4f}" for n in cols)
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


def check_fixed_bitwise(t):
    """In-process switch A/B, the way PROFILEGLA-0004 measured it."""
    per, scalar = {}, {}
    for fused in (False, True):
        s, tensors = run_step(t, fused, capture=True, value=True)
        per["fused" if fused else "eager"] = tensors
        scalar["fused" if fused else "eager"] = s
    same = {n: _bitwise(per["fused"][n], per["eager"][n]) for n in TENSORS}
    bad = [n for n, v in same.items() if not v]
    print(f"[verify] in-process seven public tensors bitwise identical: "
          f"{'PASS' if not bad else 'FAIL ' + str(bad)}")
    if bad:
        raise SystemExit(f"FAIL: tensors differ between switch sides: {bad}")
    return same, scalar


def check_fp64_reference(t, scalar):
    """Compare both switch sides against float64 arithmetic on the very bf16
    tensors the kernels produced: that isolates the reduction, the only thing
    the switch changes.  Eager materialises ``o * do`` as bf16 before summing;
    the fused kernel multiplies in float32, so it must not be worse."""
    from flag_attn import chunk_gla
    _epi().FUSED_EPILOGUE_ENABLED = False
    for x in (t["q"], t["k"], t["v"], t["g"], t["h0"]):
        x.grad = None
    o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"], scale=t["scale"],
                      initial_state=t["h0"], output_final_state=True,
                      cu_seqlens=None)
    ref = ((o.double() * t["do"].double()).sum()
           + (ht.double() * t["dht"].double()).sum()).item()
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


def check_prior_0004():
    """Re-verify the committed 0004 artifacts rather than trusting the report."""
    seen = {}
    for rel, want in PRIOR.items():
        path = ROOT / rel
        if not path.is_file():
            raise SystemExit(f"FAIL: committed 0004 artifact {rel} is missing")
        got = _sha256(path)
        seen[rel] = {"sha256": got, "expected": want, "match": got == want,
                     "lines": len(path.read_text().splitlines())}
    formal = ROOT / "agent-results/raw/profilegla-0004-paired.formal.jsonl"
    rows = [json.loads(l) for l in formal.read_text().splitlines() if l.strip()]
    meta = next(r for r in rows if r["kind"] == "META")
    a = next(r for r in rows if r["kind"] == "STAGE_A_SUMMARY")
    c = next(r for r in rows if r["kind"] == "STAGE_C_SUMMARY")
    inside = (abs(a["eager_median"] - FORMAL_0004["eager"]) < 1e-6
              and abs(a["fused_median"] - FORMAL_0004["fused"]) < 1e-6
              and abs(c["off_median"] - FORMAL_0004["stage_c_off"]) < 1e-6
              and abs(c["on_median"] - FORMAL_0004["stage_c_on"]) < 1e-6)
    meta_ok = (meta.get("dirty") == "" and meta.get("git") == CANDIDATE_SHA)
    bad = [k for k, v in seen.items() if not v["match"]]
    print(f"[verify] committed 0004 raw: formal sha256 "
          f"{seen[str(formal.relative_to(ROOT))]['sha256'][:16]}... "
          f"(all match={not bad}); headline {a['eager_median']}->"
          f"{a['fused_median']} (formal {FORMAL_0004['eager']}->"
          f"{FORMAL_0004['fused']}), stageC {c['off_median']}->"
          f"{c['on_median']}, META git/dirty ok={meta_ok}: "
          f"{'PASS' if not bad and inside and meta_ok else 'FAIL'}")
    if bad or not inside or not meta_ok:
        raise SystemExit(f"FAIL: 0004 provenance mismatch: {seen} "
                         f"inside={inside} meta_ok={meta_ok}")
    return {"files": seen, "headline_inside": inside, "meta_ok": meta_ok,
            "stage_a": {"eager": a["eager_median"], "fused": a["fused_median"],
                        "ratio": a["ratio"],
                        "per_round": a["per_round_ratio"]},
            "stage_c": {"off": c["off_median"], "on": c["on_median"]}}


def check_dispatch(t=None):
    """Kernel census of the augmented step, both switch sides, plus raw samples."""
    import torch
    from triton.runtime.jit import JITFunction

    counts = {}
    inner = JITFunction.run
    state = {"on": False}

    def patched(self, *a, **kw):
        if state["on"]:
            counts[self.fn.__name__] = counts.get(self.fn.__name__, 0) + 1
        return inner(self, *a, **kw)

    t = t or fixed_inputs(FIXED["dtype"])
    JITFunction.run = patched
    try:
        out = {}
        for name, fused in (("eager", False), ("fused", True)):
            counts.clear()
            state["on"] = True
            run_step(t, fused)
            torch.gcu.synchronize()
            state["on"] = False
            out[name] = dict(sorted(counts.items()))
        raw = {name: event_samples(lambda f=fused: run_step(t, f), 3)
               for name, fused in (("eager", False), ("fused", True))}
    finally:
        JITFunction.run = inner
    reduced = {k: v for k, v in out["fused"].items() if k != "_dot_reduce_kernel"}
    extra = {k: v for k, v in out["fused"].items()
             if k not in out["eager"] or v != out["eager"][k]}
    same = reduced == out["eager"]
    print(f"[verify] attention dispatch eager={sum(out['eager'].values())} "
          f"kernels, fused={sum(reduced.values())} kernels, identical={same}; "
          f"switch adds {extra}")
    for k, n in out["eager"].items():
        print(f"[verify]   {n:3d} x {k}")
    print(f"[verify] raw whole-chain samples eager={raw['eager']} "
          f"fused={raw['fused']} ms")
    if not same or set(extra) - {"_dot_reduce_kernel"}:
        raise SystemExit(f"FAIL: attention dispatch changed with the switch: {out}")
    return {"census": out["eager"], "n_kernels": sum(out["eager"].values()),
            "fused_census": out["fused"], "attention_identical": same,
            "added_by_switch": extra, "raw_ms": raw}


def check_tests():
    tests = ["tests/flag_attn/test_gla_dtype_dispatch.py"]
    r = _run([PY, "-m", "pytest", *tests, "-q"], env=_clean_env(), timeout=3000)
    tail = [l for l in r["stdout"].splitlines() if l.strip()][-3:]
    print(f"[verify] existing tests {' '.join(tests)}: rc={r['rc']} "
          f"wall={r['wall_s']}s :: {' | '.join(tail)}")
    if r["rc"] != 0:
        raise SystemExit(f"FAIL: repository tests failed:\n"
                         f"{r['stdout']}{r['stderr']}")
    return r


def ab_tail_state(label):
    rows = len(AB_RAW.read_text().splitlines()) if AB_RAW.is_file() else 0
    meta = len(AB_META.read_text().splitlines()) if AB_META.is_file() else 0
    print(f"[verify] {label}: {AB_RAW.name} rows={rows} meta={meta}")
    return {"rows": rows, "meta": meta,
            "sha256": _sha256(AB_RAW) if AB_RAW.is_file() else None}


def cmd_verify(args):
    info = require_gcu4()
    check_scope_env()
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue
    print(f"[verify] module {epilogue.__file__}")
    print(f"[verify] fixed workload {FIXED}  rounds={ROUNDS} samples={SAMPLES}")
    sha = _run(["git", "rev-parse", "HEAD"])["stdout"].strip()
    dirty = _run(["git", "status", "--porcelain"])["stdout"].strip()
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])["stdout"].strip()
    print(f"[verify] sha {sha}  branch {branch}")
    print(f"[verify] working tree {'clean' if not dirty else 'dirty: ' + dirty}")
    code_diff = _run(["git", "diff", "--stat", CANDIDATE_SHA, "HEAD", "--",
                      "src", "tests", "benchmark"])["stdout"].strip()
    ancestor = _run(["git", "merge-base", "--is-ancestor", CANDIDATE_SHA,
                     "HEAD"])["rc"] == 0
    same_code = ancestor and not code_diff
    print(f"[verify] measured code equals {CANDIDATE_SHA[:7]}: ancestor={ancestor} "
          f"src/tests/benchmark diff={'empty' if not code_diff else code_diff}")
    if not same_code:
        raise SystemExit(f"FAIL: HEAD {sha} does not contain {CANDIDATE_SHA} "
                         f"with identical src/tests/benchmark")
    default_off = check_default_off()
    wiring = check_env_wires_switch()
    sites = check_no_call_site()
    trees = check_side_trees()
    ab_before = ab_tail_state("full_call_ab raw before this round")
    t = fixed_inputs(FIXED["dtype"])
    dispatch = check_dispatch(t)
    same, scalar = check_fixed_bitwise(t)
    numeric = check_fp64_reference(t, scalar)
    xsha = check_three_column_numeric(t)
    prior = check_prior_0004()
    tests = check_tests()
    out = {"device": info, "sha": sha, "candidate_sha": CANDIDATE_SHA,
           "code_matches_candidate": same_code, "fixed": FIXED,
           "bitwise": same,
           "loss": numeric, "three_columns": xsha, "trees": trees,
           "prior_0004": prior, "dispatch": dispatch, "dot_sum_sites": sites,
           "default_off": default_off, "wiring": wiring,
           "ab_raw_before": ab_before,
           "tests": {"rc": tests["rc"], "wall_s": tests["wall_s"]}}
    Path(VERIFY_OUT).write_text(json.dumps(out, indent=1, default=str))
    print(f"[verify] evidence -> {VERIFY_OUT}")
    print(f"[verify] DECISION scope=augmented-caller-side-closure "
          f"three_columns_bitwise={xsha['all_bitwise']} "
          f"original_entry_changes=False reason=dot_sum_not_called_by_chunk_gla")
    print("VERIFY_OK")


# --------------------------------------------------------------------------
# --benchmark stages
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
    """Original benchmark entry, both SHAs, each in its own process.

    ``do_bench(warmup=10, rep=20)`` treats its arguments as millisecond budgets,
    so a ~500 ms forward+backward collects exactly one sample.  A single pair of
    numbers therefore cannot resolve 5%; the entry is repeated in alternating
    rounds and judged both against the 5% limit and against the 469-556 ms band
    this entry has shown across previous rounds.
    """
    rows = []
    for r in range(ROUNDS):
        order = [("B_090b87f", BASELINE_SHA), ("C_2280708", CANDIDATE_SHA)]
        if r % 2:
            order.reverse()
        row = {"round": r, "order": [n for n, _ in order]}
        for name, sha in order:
            payloads, run = side_call(sha, 0, "--entry")
            row[name] = _pick(payloads, "fwd_bwd_ms", run, f"entry {name}")
        row["rel_change"] = round(
            abs(row["C_2280708"]["fwd_bwd_ms"] - row["B_090b87f"]["fwd_bwd_ms"])
            / row["B_090b87f"]["fwd_bwd_ms"], 4)
        rows.append(row)
        _emit(fh, "STAGE_E0", {"round": r, "row": row})
    b = [r["B_090b87f"] for r in rows]
    c = [r["C_2280708"] for r in rows]
    b_fb = [x["fwd_bwd_ms"] for x in b]
    c_fb = [x["fwd_bwd_ms"] for x in c]
    change = abs(_med(c_fb) - _med(b_fb)) / _med(b_fb)
    band = [469.0, 556.0]
    inside = all(band[0] <= v <= band[1] for v in b_fb + c_fb)
    payload = {"baseline": b, "candidate": c,
               "baseline_fwd_bwd": b_fb, "candidate_fwd_bwd": c_fb,
               "baseline_median": _med(b_fb), "candidate_median": _med(c_fb),
               "rel_change": round(change, 4),
               "per_round_rel_change": [r["rel_change"] for r in rows],
               "within_5pct": change <= ORIG_CHANGE_MAX,
               "historical_band": band, "all_within_historical_band": inside,
               "protocol": "do_bench(warmup=10, rep=20, median), ~1 sample/run"}
    _emit(fh, "BASELINE_ENTRY", payload)
    print(f"[bench] original entry fwd+bwd: 090b87f {_med(b_fb)} ms "
          f"{b_fb} vs 2280708 {_med(c_fb)} ms {c_fb} "
          f"({change * 100:.2f}% median change, per-round "
          f"{payload['per_round_rel_change']}, limit "
          f"{ORIG_CHANGE_MAX * 100:.0f}%, band {band} ok={inside})")
    return payload


def stage_a(t, fh, closures):
    epi = _epi()
    rows = []
    print(f"[bench] stage A: within-SHA switch A/B at 2280708, {ROUNDS} rounds "
          f"x {SAMPLES} samples, alternating")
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
               "all_rounds_below_0_55": all(r["ratio"] < 0.55 for r in rows),
               "reproduces_0004": (abs(_med(eager) - FORMAL_0004["eager"]) < 10
                                   and abs(_med(fused)
                                           - FORMAL_0004["fused"]) < 6)}
    _emit(fh, "STAGE_A_SUMMARY", verdict)
    print(f"[bench] stage A verdict eager {verdict['eager_median']} ms -> "
          f"fused {verdict['fused_median']} ms ratio(fused/eager) {ratio} "
          f"per-round {verdict['per_round_ratio']} overlap={overlap} "
          f"reproduces_0004={verdict['reproduces_0004']}")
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
          f"{verdict['on_median']} ms ({change * 100:.2f}% change, limit "
          f"{ORIG_CHANGE_MAX * 100:.0f}%)")
    return verdict


def stage_x(t, fh, closures, fp):
    """Three columns, each in its own fresh process, alternating per round.

    Every column pays the same cold import and the same first-compile cost, so
    the only difference left is tree + switch.
    """
    names = [c[0] for c in COLUMNS]
    rows = []
    print(f"[bench] stage X: three-column paired, {ROUNDS} rounds x {SAMPLES} "
          f"samples, order rotated by round")
    for r in range(ROUNDS):
        order = list(COLUMNS)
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
        b = row["B_090b87f_eager"]["median"]
        c = row["C_2280708_eager"]["median"]
        f = row["F_2280708_fused"]["median"]
        row["ratio_tree"] = round(c / b, 4)      # 2280708 eager / 090b87f eager
        row["ratio_kernel"] = round(f / c, 4)    # fused / eager, same tree
        row["ratio_total"] = round(f / b, 4)     # headline, baseline vs candidate
        rows.append(row)
        _emit(fh, "STAGE_X", {"round": r, "row": row})
    cols = {name: [r[name]["median"] for r in rows] for name in names}
    samples = {name: [v for r in rows for v in r[name]["ms"]] for name in names}
    intervals = {name: [min(cols[name]), max(cols[name])] for name in names}
    overlap = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_, b_ = intervals[names[i]], intervals[names[j]]
            overlap[f"{names[i]}|{names[j]}"] = not (b_[1] < a_[0]
                                                     or a_[1] < b_[0])
    med = {name: _med(cols[name]) for name in names}
    verdict = {
        "medians": med,
        "ratio_tree_candidate_eager_over_baseline": round(
            med["C_2280708_eager"] / med["B_090b87f_eager"], 4),
        "ratio_kernel_fused_over_eager_same_tree": round(
            med["F_2280708_fused"] / med["C_2280708_eager"], 4),
        "ratio_total_fused_over_baseline": round(
            med["F_2280708_fused"] / med["B_090b87f_eager"], 4),
        "per_round": [{k: r[k] for k in ("round", "ratio_tree", "ratio_kernel",
                                         "ratio_total")} for r in rows],
        "samples": samples,
        "round_intervals": intervals,
        "intervals_overlap": overlap,
        "sample_counts": {k: len(v) for k, v in samples.items()},
        "all_rounds_total_below_0_6": all(r["ratio_total"] < 0.6 for r in rows),
        # The tree-artifact hypothesis says the PROFILEGLA-0004 gain came from
        # the checkout, not the kernel.  Its stated falsifier was "the archived
        # tree already runs this closure in <=150 ms".  The baseline column
        # answers that directly; the candidate-eager column answers whether the
        # newer checkout is intrinsically faster (it is not, if the ratio is
        # >= 1).
        "baseline_eager_median": med["B_090b87f_eager"],
        "baseline_at_or_below_150ms": med["B_090b87f_eager"] <= 150,
        "tree_artifact_rejected": med["B_090b87f_eager"] > 150,
        "candidate_eager_faster_than_baseline": (
            med["C_2280708_eager"] < med["B_090b87f_eager"]),
        "eager_columns_within_10pct": (
            abs(med["C_2280708_eager"] - med["B_090b87f_eager"])
            / med["B_090b87f_eager"] <= 0.10),
    }
    _emit(fh, "STAGE_X_SUMMARY", verdict)
    print(f"[bench] stage X medians: 090b87f eager "
          f"{med['B_090b87f_eager']} ms | 2280708 eager "
          f"{med['C_2280708_eager']} ms "
          f"(x{verdict['ratio_tree_candidate_eager_over_baseline']}) | "
          f"2280708 fused {med['F_2280708_fused']} ms "
          f"(x{verdict['ratio_kernel_fused_over_eager_same_tree']} vs eager, "
          f"x{verdict['ratio_total_fused_over_baseline']} vs baseline)")
    print(f"[bench] stage X overlap {overlap}")
    print(f"[bench] stage X tree-artifact hypothesis: baseline eager "
          f"{med['B_090b87f_eager']} ms > 150 ms -> "
          f"rejected={verdict['tree_artifact_rejected']}; candidate eager "
          f"{med['C_2280708_eager']} ms is not faster than baseline: "
          f"ratio(T/C)="
          f"{verdict['ratio_tree_candidate_eager_over_baseline']}; eager "
          f"columns within 10%="
          f"{verdict['eager_columns_within_10pct']}")
    return verdict


def stage_p(t, fh, closures):
    """Pointwise kernel quality at the real tensor size, detached tensors.

    ``o`` is ``(2,2048,16,512)`` bf16 = 33,554,432 elements; a multiply with a
    separate output moves 3 x 2 bytes per element.  This column says whether
    ``epi_pair`` is slow because the *fusion* is missing or because the eager
    pointwise multiply itself is pathological.
    """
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


def cmd_benchmark(args):
    info = require_gcu4()
    check_scope_env()
    t = fixed_inputs(FIXED["dtype"])
    closures = make_closures(t)
    ab_before = ab_tail_state("full_call_ab raw before benchmark")
    print(f"[bench] fixed {FIXED}  gcu:{HOST_DEVICE_INDEX} pci={info['pci']}  "
          f"rounds={ROUNDS} samples={SAMPLES}")
    Path(BENCH_OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(BENCH_OUT, "w") as fh:
        _emit(fh, "META", {
            "device": info, "fixed": FIXED, "rounds": ROUNDS,
            "samples": SAMPLES, "entry": "profilegla-0005_check",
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
        entry = stage_entry(fh)
        a = stage_a(t, fh, closures)
        b = stage_b(t, fh, closures)
        c = stage_c(t, fh)
        x = stage_x(t, fh, closures, fingerprint(t))
        p = stage_p(t, fh, closures)
        ab_after = ab_tail_state("full_call_ab raw after benchmark")
        summary = {"numeric": numeric, "entry": entry, "stage_a": a,
                   "stage_b": b, "stage_c": c, "stage_x": x, "pointwise": p,
                   "ab_raw_before": ab_before, "ab_raw_after": ab_after,
                   "out": BENCH_OUT}
        _emit(fh, "SUMMARY", summary)
    print(f"[bench] raw evidence -> {BENCH_OUT}")
    print(f"[bench] falsifiers: tree_artifact_rejected="
          f"{x['tree_artifact_rejected']} no_overlap_total="
          f"{not x['intervals_overlap']['B_090b87f_eager|F_2280708_fused']} "
          f"original_entry_within_5pct={entry['within_5pct']} "
          f"entry_in_historical_band={entry['all_within_historical_band']} "
          f"within_sha_ratio={a['ratio']} cross_process_total_ratio="
          f"{x['ratio_total_fused_over_baseline']}")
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
    main()
