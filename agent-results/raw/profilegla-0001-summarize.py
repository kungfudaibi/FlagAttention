import json, statistics, collections
flips=[json.loads(l) for l in open("/tmp/pgla_flips.jsonl") if '"full_ms"' in l]
by=collections.defaultdict(lambda: collections.defaultdict(list))
for r in flips: by[(tuple(r["shape"]),r["dtype"],r["gln"])][r["side"]].append(r["full_ms"])
allr=[]; stable=0
print("fp32 fallback-vs-parallel, 5 fresh-process reps per cell (do_bench w10 r20 median)")
for k in sorted(by):
    f,p=by[k]["fallback"],by[k]["parallel"]; n=min(len(f),len(p))
    rs=[p[i]/f[i] for i in range(n)]; allr+=rs
    st=len({x<1 for x in rs})==1; stable+=st
    print(f"  {k[0][0]}x{k[0][1]} g{k[2]:<5} fb={statistics.median(f):6.3f} pa={statistics.median(p):6.3f} "
          f"r15={' '.join(f'{x:.2f}' for x in rs)} {'stable' if st else 'FLIPS'}")
print(f"\n{len(by)} fp32 cells, {len(allr)} paired reps: direction-stable={stable}, flipping={len(by)-stable}")
print(f"r15 range {min(allr):.3f}..{max(allr):.3f}; |r15-1| median={statistics.median([abs(x-1) for x in allr]):.3f} max={max(abs(x-1) for x in allr):.3f}")
print(f"per-cell improvement detectable? median |r15-1| = {statistics.median([abs(x-1) for x in allr]):.1%}")

cells=json.load(open("/tmp/paired_cells.json"))
allp=[x for c in cells for x in c["rounds"]]
print(f"\nKEEP_G_CUMSUM 12-cell paired (3 rounds, fresh process, cold cache):")
print(f"  overall median ratio {statistics.median(allp):.4f}, range {min(allp):.4f}..{max(allp):.4f}")
print(f"  cells stable-and-faster {sum(1 for c in cells if c['stable'] and c['median_ratio']<1)}/12")
for c in cells:
    print(f"    {c['shape'][0]}x{c['shape'][1]} {c['dtype']:5s} {c['ctrl_med']:6.3f} -> {c['exp_med']:6.3f} "
          f"ratio {c['median_ratio']:.4f} rounds {' '.join(f'{x:.3f}' for x in c['rounds'])}")
