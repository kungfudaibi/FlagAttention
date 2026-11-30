import json,statistics,collections,sys
rows=[json.loads(l) for l in open("/tmp/pgla_flips.jsonl") if '"full_ms"' in l]
print("records",len(rows),"rc!=0",sum(1 for r in rows if r.get("rc")))
by=collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    by[(tuple(r["shape"]),r["dtype"],r["gln"])][r["side"]].append(r["full_ms"])
print(f"{'cell':>28} {'fb med':>8} {'pa med':>8} {'r15':>7} {'per-rep r15':>26} {'signs':>6} {'separation':>10}")
stable=flip=0; recs=[]
for k in sorted(by):
    f=by[k]["fallback"]; p=by[k]["parallel"]
    n=min(len(f),len(p))
    if n<2: continue
    rs=[p[i]/f[i] for i in range(n)]
    signs={x<1 for x in rs}
    st=len(signs)==1
    stable+=st; flip+= (not st)
    # separation: gap between the two sides' medians vs their spread
    sep=(statistics.median(f)-statistics.median(p))/(statistics.pstdev(f+p) or 1e-9)
    recs.append({"shape":list(k[0]),"dtype":k[1],"gln":k[2],"r15s":rs,
                 "median_r15":statistics.median(rs),"stable":st,"separation":sep})
    print(f"{k[0][0]}x{k[0][1]} {k[1]} g{k[2]:<5} {statistics.median(f):>8.3f} {statistics.median(p):>8.3f} "
          f"{statistics.median(rs):>7.3f} {' '.join(f'{x:.2f}' for x in rs):>26} "
          f"{'same' if st else 'FLIP':>6} {sep:>10.2f}")
print(f"\ncells={stable+flip} direction-stable={stable} flipping={flip}")
json.dump(recs,open("/tmp/flip_cells.json","w"),indent=1)
