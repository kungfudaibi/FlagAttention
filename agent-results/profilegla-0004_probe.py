#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PROFILEGLA-0004 attribution probes (C200 GLA loss epilogue).

These are the diagnostic scripts behind the numbers in
``agent-results/PROFILEGLA-0004.md``.  They are *attribution evidence*, not the
formal check: the formal check is ``profilegla-0004_check.py``.

Each probe binds GCU 4 and asserts PCI ``63:00.0``.  Run them from the
repository root with::

    export PYTHONPATH=$PWD/src:$PWD:/opt/flagtree TRITON_F32_DEFAULT=ieee
    taskset -c 128-159 /flagos/bin/python agent-results/profilegla-0004_probe.py <name>

where ``<name>`` is one of ``dispatch``, ``stage``, ``bandwidth``,
``closure``, ``backward``, ``fallback``, ``entry``, ``scaling``, or ``all``.
Every probe prints one ``NAME {json}`` line per measurement and a final
``PROBE_OK``.
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time

HOST_DEVICE_INDEX = 4
EXPECTED_PCI = "63:00.0"


def bind():
    import torch
    import torch_gcu  # noqa: F401
    torch.gcu.set_device(HOST_DEVICE_INDEX)
    assert torch.gcu.current_device() == HOST_DEVICE_INDEX
    assert torch.gcu.current_stream(HOST_DEVICE_INDEX).device.index == HOST_DEVICE_INDEX
    out = subprocess.run(["efsmi", "-q", "-d", "PCIE", "--json-format"],
                         capture_output=True, text=True, timeout=60).stdout
    pci = None
    for item in json.loads(out).get("devices", []):
        if item.get("id") == HOST_DEVICE_INDEX or item.get("index") == HOST_DEVICE_INDEX:
            info = item.get("PCIe Info") or item
            if "Bus" in info:
                pci = (f"{info.get('Domain', '0000')}:{info['Bus']}:"
                       f"{info['Dev']}.{info['Func']}")
            else:
                pci = str(info.get("pci_bus") or item.get("bus_id")
                          or info.get("pci_addr"))
    assert pci and EXPECTED_PCI in pci, pci
    print(f"DEVICE {json.dumps({'gcu': HOST_DEVICE_INDEX, 'pci': pci})}", flush=True)
    return torch


def emit(name, payload):
    print(f"{name} {json.dumps(payload, default=str)}", flush=True)


def _inputs(torch):
    import torch.nn.functional as F
    B, T, H, K, V = 2, 2048, 16, 512, 512
    dev = torch.device(f"gcu:{HOST_DEVICE_INDEX}")
    gen = torch.Generator(device="cpu").manual_seed(42)
    q = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
    k = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
    v = torch.rand(B, T, H, V, dtype=torch.float64, generator=gen)
    gl = torch.rand(B, T, H, K, dtype=torch.float64, generator=gen)
    g = F.logsigmoid(gl)
    do = torch.randn(B, T, H, V, dtype=torch.float64, generator=gen)
    h0 = torch.rand(B, H, K, V, dtype=torch.float64, generator=gen)
    dht = torch.randn(B, H, K, V, dtype=torch.float64, generator=gen)
    bf = torch.bfloat16
    return dict(q=q.to(bf).to(dev).requires_grad_(),
                k=k.to(bf).to(dev).requires_grad_(),
                v=v.to(bf).to(dev).requires_grad_(),
                g=g.to(bf).to(dev).requires_grad_(),
                h0=h0.to(torch.float32).to(dev).requires_grad_(),
                do=do.to(bf).to(dev), dht=dht.to(torch.float32).to(dev),
                scale=K ** -0.5)


def _timer(torch):
    def samples(fn, n=5, warm=2):
        for _ in range(warm):
            fn()
        torch.gcu.synchronize()
        out = []
        for _ in range(n):
            a = torch.gcu.Event(enable_timing=True)
            b = torch.gcu.Event(enable_timing=True)
            a.record(); fn(); b.record(); b.synchronize()
            out.append(round(a.elapsed_time(b), 4))
        return out
    return samples



def probe_dispatch():
    """Kernel census + per-kernel device-event timeline of one augmented step."""
    import torch
    from triton.runtime.jit import JITFunction
    from flag_attn import chunk_gla
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue
    t = _inputs(torch)
    epilogue.FUSED_EPILOGUE_ENABLED = False
    ev = lambda: torch.gcu.Event(enable_timing=True)
    inner = JITFunction.run
    log = []
    state = {"on": False}

    def patched(self, *a, **kw):
        if not state["on"]:
            return inner(self, *a, **kw)
        e0, e1 = ev(), ev()
        e0.record()
        out = inner(self, *a, **kw)
        e1.record()
        log.append({"kernel": self.fn.__name__, "e0": e0, "e1": e1})
        return out

    JITFunction.run = patched
    try:
        marks = {}
        def mark(name):
            e = ev(); e.record(); marks[name] = e
        for x in (t["q"], t["k"], t["v"], t["g"], t["h0"]):
            x.grad = None
        log.clear(); state["on"] = True
        mark("begin"); mark("fwd_begin")
        o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"],
                          scale=t["scale"], initial_state=t["h0"],
                          output_final_state=True, cu_seqlens=None)
        mark("fwd_end")
        loss = (o * t["do"]).sum() + (ht * t["dht"]).sum()
        mark("loss_end")
        loss.backward()
        mark("bwd_end")
        state["on"] = False
        marks["bwd_end"].synchronize()
    finally:
        JITFunction.run = inner
    ref = marks["begin"]
    ks = [{"kernel": r["kernel"],
           "t0": round(ref.elapsed_time(r["e0"]), 4),
           "t1": round(ref.elapsed_time(r["e1"]), 4),
           "ms": round(r["e0"].elapsed_time(r["e1"]), 4)} for r in log]
    emit("MARKS", {n: round(ref.elapsed_time(e), 4) for n, e in marks.items()})
    emit("KTRACE", {"kernels": ks, "n_kernels": len(ks)})
    census = {}
    for r in ks:
        census[r["kernel"]] = census.get(r["kernel"], 0) + 1
    emit("CENSUS", census)

def probe_stage():
    """Stage decomposition and the fusion-vs-eager-kernel-quality control."""
    import torch
    import triton
    import triton.language as tl
    from flag_attn import chunk_gla
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue
    t = _inputs(torch)
    samples = _timer(torch)
    epi = lambda o, ht: ((o * t["do"]).sum() + (ht * t["dht"]).sum())

    def fwd():
        return chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"],
                         scale=t["scale"], initial_state=t["h0"],
                         output_final_state=True, cu_seqlens=None)
    o, ht = fwd()
    epilogue.FUSED_EPILOGUE_ENABLED = True
    fused = lambda: (epilogue.dot_sum(o, t["do"])
                     + epilogue.dot_sum(ht, t["dht"]))
    rows = {"pair_eager": samples(lambda: epi(o, ht)),
            "pair_fused": samples(fused),
            "fwd": samples(fwd)}
    epilogue.FUSED_EPILOGUE_ENABLED = False
    emit("STAGES", {k: {"ms": v, "median": round(statistics.median(v), 4)}
                    for k, v in rows.items()})

    N = o.numel()
    @triton.jit
    def _mul(x, y, out, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        off = pid * BLOCK + tl.arange(0, BLOCK)
        m = off < n
        tl.store(out + off, tl.load(x + off, mask=m) * tl.load(y + off, mask=m),
                 mask=m)

    x = o.reshape(-1)
    y = t["do"].reshape(-1)
    z = torch.empty_like(x)
    grid = (triton.cdiv(N, 65536),)

    def tri():
        _mul[grid](x, y, z, N, BLOCK=65536, num_warps=1)
    bw = {"eager_mul": samples(lambda: torch.mul(x, y, out=z)),
          "triton_mul": samples(tri),
          "eager_copy": samples(lambda: z.copy_(x))}
    emit("POINTWISE", {k: {"ms": v, "median": round(statistics.median(v), 4),
                           "gbps": round(3 * N * 2 / (statistics.median(v) * 1e-3) / 1e9, 1)}
                       for k, v in bw.items()})

def probe_bandwidth():
    """Eager pointwise throughput vs size, and the alternatives torch offers."""
    import torch
    samples = _timer(torch)
    dev = torch.device(f"gcu:{HOST_DEVICE_INDEX}")
    rows = {}
    for N in (1 << 16, 1 << 18, 1 << 20, 1 << 22, 1 << 24, 1 << 26):
        x = torch.rand(N, dtype=torch.bfloat16, device=dev)
        y = torch.rand_like(x)
        z = torch.empty_like(x)
        mul = statistics.median(samples(lambda: torch.mul(x, y, out=z), 5))
        copy = statistics.median(samples(lambda: z.copy_(x), 5))
        rows[N] = {"mul_ms": round(mul, 4),
                   "mul_gbps": round(3 * N * 2 / (mul * 1e-3) / 1e9, 2),
                   "copy_ms": round(copy, 4),
                   "copy_gbps": round(2 * N * 2 / (copy * 1e-3) / 1e9, 2),
                   "mul_over_copy": round(mul / copy, 2)}
    emit("SCALING", rows)

def probe_closure():
    """Decompose the repository benchmark's own fwd+bwd closure."""
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, os.path.join(os.getcwd(), "benchmark"))
    import test_chunk_gla_benchmark as B
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue
    samples = _timer(torch)
    epilogue.FUSED_EPILOGUE_ENABLED = False
    q, k, v, g_logit, kwargs = B._build_inputs(2, 2048, 16, 512,
                                               torch.bfloat16, requires_grad=True)
    params = [q, k, v, g_logit]

    def fwd():
        g = F.logsigmoid(g_logit)
        out = B.flag_attn_chunk_gla(q, k, v, g, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    def fwd_sum():
        return fwd().sum()

    def fwd_sum_bwd():
        loss = fwd_sum(); loss.backward(); return loss

    def zero_grads():
        for p in params:
            if p.grad is not None:
                p.grad.zero_()

    def full():
        zero_grads(); fwd_sum_bwd()
    fwd_sum_bwd(); torch.gcu.synchronize()
    rows = {"logsigmoid": samples(lambda: F.logsigmoid(g_logit)),
            "zero_grads": samples(zero_grads),
            "fwd": samples(fwd),
            "fwd_plus_sum": samples(fwd_sum),
            "fwd_plus_sum_plus_bwd": samples(fwd_sum_bwd),
            "full": samples(full)}
    emit("CLOSURE", {k: {"ms": v, "median": round(statistics.median(v), 3)}
                     for k, v in rows.items()})
    vals = [round(B._bench_fwd_bwd_ms(B.flag_attn_chunk_gla, q, k, v, g_logit,
                                      kwargs, 10, 20), 3) for _ in range(5)]
    emit("DO_BENCH_10_20", {"vals": vals,
                            "median": round(statistics.median(vals), 3)})

def probe_backward():
    """Backward cost per loss term, both sides."""
    import torch
    from flag_attn import chunk_gla
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue
    t = _inputs(torch)
    ev = lambda: torch.gcu.Event(enable_timing=True)

    def bwd(flag, kind):
        epilogue.FUSED_EPILOGUE_ENABLED = flag
        for x in (t["q"], t["k"], t["v"], t["g"], t["h0"]):
            x.grad = None
        o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"],
                          scale=t["scale"], initial_state=t["h0"],
                          output_final_state=True, cu_seqlens=None)
        if kind == "osum":
            epilogue.FUSED_EPILOGUE_ENABLED = False
            loss = o.sum()
        elif kind == "o":
            loss = epilogue.dot_sum(o, t["do"])
        elif kind == "ht":
            loss = epilogue.dot_sum(ht, t["dht"])
        else:
            loss = (epilogue.dot_sum(o, t["do"])
                    + epilogue.dot_sum(ht, t["dht"]))
        torch.gcu.synchronize()
        a, b = ev(), ev(); a.record(); loss.backward(); b.record(); b.synchronize()
        return round(a.elapsed_time(b), 3)

    rows = {}
    for flag, tag in ((False, "eager"), (True, "fused")):
        for kind in ("osum", "o", "ht", "pair"):
            if kind == "osum" and flag:
                continue
            bwd(flag, kind); torch.gcu.synchronize()
            vals = [bwd(flag, kind) for _ in range(5)]
            rows[f"{tag}_{kind}"] = {"ms": vals,
                                     "median": round(statistics.median(vals), 3)}
    epilogue.FUSED_EPILOGUE_ENABLED = False
    emit("BWD_DECOMP", rows)

def probe_fallback():
    """Fallback (parallel state off) whole-step cost at the fixed shape."""
    import torch
    from flag_attn import chunk_gla
    from flag_attn.runtime.backend._enflame.FLA import chunk_h
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue
    t = _inputs(torch)
    epilogue.FUSED_EPILOGUE_ENABLED = False
    print(f"ROUTE {json.dumps({'PARALLEL_STATE_ENABLED': chunk_h.PARALLEL_STATE_ENABLED, 'env': {k: v for k, v in os.environ.items() if 'PARALLEL' in k}})}",
          flush=True)

    def step():
        for x in (t["q"], t["k"], t["v"], t["g"], t["h0"]):
            x.grad = None
        o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"],
                          scale=t["scale"], initial_state=t["h0"],
                          output_final_state=True, cu_seqlens=None)
        ((o * t["do"]).sum() + (ht * t["dht"]).sum()).backward()
    t0 = time.time(); step(); torch.gcu.synchronize()
    emit("FALLBACK_STEP", {"cold_s": round(time.time() - t0, 1),
                           "ms": _timer(torch)(step, 3)})

def probe_entry():
    """The repository's own benchmark entry at whatever tree this runs in."""
    import torch
    sys.path.insert(0, os.path.join(os.getcwd(), "benchmark"))
    import test_chunk_gla_benchmark as B
    import flag_attn
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    emit("TREE", {"flag_attn": flag_attn.__file__, "sha": sha,
                  "epilogue_module": os.path.exists(
                      "src/flag_attn/runtime/backend/_enflame/FLA/gla/epilogue.py")})
    q, k, v, g, kwargs = B._build_inputs(2, 2048, 16, 512, torch.bfloat16)
    fwd = B._bench_ms(lambda: B.flag_attn_chunk_gla(q, k, v, g, **kwargs), 10, 20)
    q, k, v, gl, kwargs = B._build_inputs(2, 2048, 16, 512, torch.bfloat16,
                                          requires_grad=True)
    fb = B._bench_fwd_bwd_ms(B.flag_attn_chunk_gla, q, k, v, gl, kwargs, 10, 20)
    emit("ENTRY", {"fwd_only_ms": round(fwd, 4), "fwd_bwd_ms": round(fb, 4),
                   "protocol": "do_bench(10,20,median)",
                   "initial_state": None, "output_final_state": False,
                   "loss": "out.sum()"})

PROBES = {
    "dispatch": probe_dispatch,
    "stage": probe_stage,
    "bandwidth": probe_bandwidth,
    "closure": probe_closure,
    "backward": probe_backward,
    "fallback": probe_fallback,
    "entry": probe_entry,
}


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "all"
    bind()
    names = list(PROBES) if name == "all" else [name]
    for n in names:
        if n not in PROBES:
            raise SystemExit(f"unknown probe {n}; choose from {list(PROBES)} or all")
        print(f"--- probe {n}", flush=True)
        PROBES[n]()
    print("PROBE_OK")


if __name__ == "__main__":
    main()
