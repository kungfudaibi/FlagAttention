"""PROFILEGLA-0003 attribution probes (not the verdict; the gate is separate).

Three questions the report must answer with raw numbers, all on GCU 4 at the
fixed workload B=2 T=2048 H=16 K=V=512 bf16:

1. ``geometry``  -- what launch geometry should the fused reduction use?  Sweep
   ``block`` x ``num_warps`` and time each tensor separately, with raw samples.
2. ``matrix``    -- 2x2 over {default dispatch, fused state scan} x {eager
   epilogue, fused epilogue}: which combination is fastest on one SHA, one
   protocol, one set of tensors?  This is the round's "fastest implementation"
   question, asked directly instead of inferred.
3. ``bwd``       -- the fused epilogue is forward-only, so why would the
   backward differ at all?  Count the kernels each side launches.  Equal counts
   mean any timing difference is noise and must not be reported as a saving.

Every probe is outside any timed verdict bracket; nothing here feeds
``profilegla-0003_check.py --benchmark``.  Output is JSONL, one tagged record
per line, so a reader can recompute every table in the report.
"""
import argparse
import json
import statistics
import sys

import torch
import torch.nn.functional as F

DEVICE = 4
torch.gcu.set_device(DEVICE)
assert torch.gcu.current_device() == DEVICE
DEV = torch.device("gcu:4")
B, T, H, K, V = 2, 2048, 16, 512, 512


def ev():
    return torch.gcu.Event(enable_timing=True)


def timed(fn, n, warm=2):
    for _ in range(warm):
        fn()
    torch.gcu.synchronize()
    out = []
    for _ in range(n):
        e0, e1 = ev(), ev()
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        out.append(e0.elapsed_time(e1))
    return out


def inputs():
    """The GLA-008 case: FP64 seed=42 on the host, then quantised on device."""
    gen = torch.Generator(device="cpu").manual_seed(42)

    def rnd(dt, *shape):
        return torch.rand(*shape, dtype=torch.float64, generator=gen).to(dt).to(DEV)

    q = rnd(torch.bfloat16, B, T, H, K).requires_grad_()
    k = rnd(torch.bfloat16, B, T, H, K).requires_grad_()
    v = rnd(torch.bfloat16, B, T, H, V).requires_grad_()
    g = F.logsigmoid(torch.rand(B, T, H, K, dtype=torch.float64,
                                generator=gen)).to(torch.bfloat16).to(DEV)
    g.requires_grad_()
    h0 = torch.rand(B, H, K, V, dtype=torch.float64,
                    generator=gen).to(torch.float32).to(DEV).requires_grad_()
    do = torch.randn(B, T, H, V, dtype=torch.float64,
                     generator=gen).to(torch.bfloat16).to(DEV)
    dht = torch.randn(B, H, K, V, dtype=torch.float64,
                      generator=gen).to(torch.float32).to(DEV)
    return dict(q=q, k=k, v=v, g=g, h0=h0, do=do, dht=dht, scale=K ** -0.5)


def probe_geometry(out, n=9):
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue as E

    t = inputs()
    o = torch.randn(B, T, H, V, device=DEV, dtype=torch.bfloat16)
    E.FUSED_EPILOGUE_ENABLED = False
    eager_o = timed(lambda: (o * t["do"]).sum(), n)
    eager_h = timed(lambda: (t["h0"] * t["dht"]).sum(), n)
    out.write(json.dumps({
        "kind": "eager", "n_o": o.numel(), "n_h": t["h0"].numel(),
        "o_ms": eager_o, "o_med": statistics.median(eager_o),
        "h_ms": eager_h, "h_med": statistics.median(eager_h)}) + "\n")
    E.FUSED_EPILOGUE_ENABLED = True
    rows = []
    for block in (2048, 4096, 8192, 16384, 32768, 65536):
        for warps in (1, 2, 4, 8):
            try:
                to = timed(lambda: E.dot_sum(o, t["do"], block=block,
                                             num_warps=warps), n)
                th = timed(lambda: E.dot_sum(t["h0"], t["dht"], block=block,
                                             num_warps=warps), n)
            except Exception as exc:          # resource limits are results too
                out.write(json.dumps({"kind": "geometry", "block": block,
                                      "warps": warps,
                                      "error": f"{type(exc).__name__}: {exc}"[:200]}) + "\n")
                continue
            rows.append(dict(block=block, warps=warps,
                             o_med=statistics.median(to),
                             h_med=statistics.median(th),
                             pair_med=statistics.median(to) + statistics.median(th)))
            out.write(json.dumps({"kind": "geometry", "block": block,
                                  "warps": warps, "o_ms": to, "h_ms": th,
                                  "o_med": statistics.median(to),
                                  "h_med": statistics.median(th)}) + "\n")
            out.flush()
    best = min(rows, key=lambda r: r["pair_med"])
    out.write(json.dumps({"kind": "geometry_best", **best}) + "\n")
    # Extra block sizes above the default, to show the default is not leaving
    # an obvious 2x on the table.
    for block in (131072,):
        for warps in (1, 2, 4):
            try:
                to = timed(lambda: E.dot_sum(o, t["do"], block=block,
                                             num_warps=warps), n)
                th = timed(lambda: E.dot_sum(t["h0"], t["dht"], block=block,
                                             num_warps=warps), n)
                out.write(json.dumps({"kind": "geometry_extra", "block": block,
                                      "warps": warps, "o_ms": to, "h_ms": th,
                                      "o_med": statistics.median(to),
                                      "h_med": statistics.median(th)}) + "\n")
            except Exception as exc:
                out.write(json.dumps({"kind": "geometry_extra", "block": block,
                                      "warps": warps,
                                      "error": f"{type(exc).__name__}: {exc}"[:160]}) + "\n")
            out.flush()


def probe_matrix(out, rounds=3, n=5):
    """2x2 switch matrix: the round's 'fastest implementation' question."""
    from flag_attn import chunk_gla
    from flag_attn.runtime.backend._enflame.FLA import chunk_h
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue as E

    t = inputs()
    combos = [("base", 0, 0), ("state", 1, 0), ("epi", 0, 1), ("both", 1, 1)]
    raw = {name: [] for name, _, _ in combos}

    def step(fscan, fepi):
        chunk_h.FUSED_STATE_SCAN_ENABLED = fscan
        E.FUSED_EPILOGUE_ENABLED = fepi
        for x in (t["q"], t["k"], t["v"], t["g"], t["h0"]):
            x.grad = None
        o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"],
                          scale=t["scale"], initial_state=t["h0"],
                          output_final_state=True, cu_seqlens=None)
        (E.dot_sum(o, t["do"]) + E.dot_sum(ht, t["dht"])).backward()

    for r in range(rounds):
        order = combos if r % 2 == 0 else list(reversed(combos))
        for name, fs, fe in order:
            ms = timed(lambda: step(bool(fs), bool(fe)), n)
            raw[name].extend(ms)
            out.write(json.dumps({"kind": "matrix", "round": r, "combo": name,
                                  "fused_state_scan": fs, "fused_epilogue": fe,
                                  "ms": ms, "med": statistics.median(ms)}) + "\n")
            out.flush()
    base = statistics.median(raw["base"])
    for name, _, _ in combos:
        out.write(json.dumps({"kind": "matrix_summary", "combo": name,
                              "median": statistics.median(raw[name]),
                              "min": min(raw[name]), "max": max(raw[name]),
                              "n": len(raw[name]),
                              "ratio_vs_base": statistics.median(raw[name]) / base}) + "\n")


def probe_bwd(out):
    """Kernel census: an identical list means the timing gap is noise."""
    from triton.runtime.jit import JITFunction
    from flag_attn import chunk_gla
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue as E

    count = {}
    orig = JITFunction.run

    def patched(self, *a, **kw):
        count[self.fn.__name__] = count.get(self.fn.__name__, 0) + 1
        return orig(self, *a, **kw)

    JITFunction.run = patched
    t = inputs()

    def build(fused):
        E.FUSED_EPILOGUE_ENABLED = fused
        for x in (t["q"], t["k"], t["v"], t["g"], t["h0"]):
            x.grad = None
        o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"],
                          scale=t["scale"], initial_state=t["h0"],
                          output_final_state=True, cu_seqlens=None)
        return E.dot_sum(o, t["do"]) + E.dot_sum(ht, t["dht"])

    for side, fused in (("eager", False), ("fused", True)):
        build(fused)
        torch.gcu.synchronize()
        loss = build(fused)
        torch.gcu.synchronize()
        count.clear()
        loss.backward()
        torch.gcu.synchronize()
        out.write(json.dumps({"kind": "bwd_kernels", "side": side,
                              "kernels": dict(count),
                              "n": sum(count.values())}) + "\n")
        del loss
    JITFunction.run = orig


def probe_bwdpath(out, rounds=3, n=3):
    """Attribute the backward difference to the reduction, not to attention.

    Both epilogue variants place their backward inside ``loss.backward()``, so a
    whole-backward timing cannot say *whose* backward moved.  Two controls:

    * ``plain``  -- replace the reduction with ``o.sum() + ht.sum()`` on both
      sides.  The attention graph is identical, so if ``plain`` matches the two
      epilogue sides' *attention* part, attention backward is untouched.
    * ``flush``  -- run the eager epilogue, then ``empty_cache()`` before
      backward.  If the gap survives a cache flush it is not allocator state.
    """
    from flag_attn import chunk_gla
    from flag_attn.runtime.backend._enflame.FLA.gla import epilogue as E

    t = inputs()

    def build(mode):
        for x in (t["q"], t["k"], t["v"], t["g"], t["h0"]):
            x.grad = None
        o, ht = chunk_gla(q=t["q"], k=t["k"], v=t["v"], g=t["g"],
                          scale=t["scale"], initial_state=t["h0"],
                          output_final_state=True, cu_seqlens=None)
        if mode == "plain":
            return o.sum() + ht.sum()
        E.FUSED_EPILOGUE_ENABLED = (mode == "fused")
        return E.dot_sum(o, t["do"]) + E.dot_sum(ht, t["dht"])

    def once(mode, flush=False):
        loss = build(mode)
        if flush:
            torch.gcu.empty_cache()
        torch.gcu.synchronize()
        e0, e1 = ev(), ev()
        e0.record()
        loss.backward()
        e1.record()
        e1.synchronize()
        ms = e0.elapsed_time(e1)
        del loss
        return ms

    modes = ("plain", "eager", "fused")
    for m in modes:
        once(m)
    torch.gcu.synchronize()
    acc = {m: [] for m in modes}
    acc["eager_flush"] = []
    for r in range(rounds):
        order = modes if r % 2 == 0 else tuple(reversed(modes))
        for m in order:
            ms = [once(m) for _ in range(n)]
            acc[m].extend(ms)
            out.write(json.dumps({"kind": "bwdpath", "round": r, "mode": m,
                                  "ms": ms, "med": statistics.median(ms)}) + "\n")
            out.flush()
        ms = [once("eager", flush=True) for _ in range(n)]
        acc["eager_flush"].extend(ms)
        out.write(json.dumps({"kind": "bwdpath", "round": r,
                              "mode": "eager_flush", "ms": ms,
                              "med": statistics.median(ms)}) + "\n")
        out.flush()
    for m, v in acc.items():
        out.write(json.dumps({"kind": "bwdpath_summary", "mode": m,
                              "median": statistics.median(v), "min": min(v),
                              "max": max(v), "n": len(v)}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="geometry,matrix,bwd,bwdpath",
                    help="comma list of geometry,matrix,bwd,bwdpath")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=9)
    args = ap.parse_args()
    which = {w.strip() for w in args.which.split(",") if w.strip()}
    with open(args.out, "w") as out:
        out.write(json.dumps({"kind": "header", "device": str(torch.gcu.current_device()),
                              "pci_expected": "63:00.0",
                              "workload": [B, T, H, K, V], "dtype": "bf16",
                              "probes": sorted(which)}) + "\n")
        if "geometry" in which:
            probe_geometry(out, n=args.samples)
        if "matrix" in which:
            probe_matrix(out)
        if "bwd" in which:
            probe_bwd(out)
        if "bwdpath" in which:
            probe_bwdpath(out)
    print(f"PROBE_OK {args.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
