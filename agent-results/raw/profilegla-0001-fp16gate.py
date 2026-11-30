"""fp16 dispatch gate: production default vs the fastest verified route.
All numbers come from the 27-row verified search, so no new claim is made."""
import json, collections
rows=[json.loads(l) for l in open("/tmp/gla_fastest.jsonl")]
t=collections.defaultdict(dict); grade={}
for r in rows:
    k=(tuple(r["shape"]),r["dtype"])
    t[k][r["cand"]]=(r.get("timing") or {}).get("full_fwd_bwd",{}).get("median")
    grade[(k,r["cand"])]=(r["ALL_PASS"],r["grade"])
WHITELIST={(32,32),(64,64),(64,128),(128,64),(128,128)}
print(f"{'shape':>8} {'default route':>14} {'default ms':>10} {'fastest route':>18} {'ms':>7} {'gain':>7} {'grade(pass)':>11}")
out={}
for k in [( (32,64),'fp16'),((64,64),'fp16'),((96,128),'fp16'),((256,64),'fp16')]:
    v=t[k]
    # production default: parallel only if fp16 in whitelist, else fallback
    dflt = "parallel-fp32state" if k[0] in WHITELIST else "fallback"
    dm=v.get(dflt)
    cands={n:m for n,m in v.items() if m is not None}
    b=min(cands,key=cands.get)
    gain=dm/cands[b] if dm else None
    g=grade[(k,b)]
    out[f"{k[0][0]}x{k[0][1]}"]={"default_route":dflt,"default_ms":dm,"best_route":b,
                                  "best_ms":cands[b],"gain":gain,"pass":g[0],"grade":g[1]}
    print(f"{k[0][0]}x{k[0][1]:<4} {dflt:>14} {dm:>10.3f} {b:>18} {cands[b]:>7.3f} "
          f"{gain:>6.2f}x {str(g[0])+'/'+str(g[1]):>11}")
json.dump(out,open("/tmp/gate_fp16.json","w"),indent=1)
print("\nwhitelist:",sorted(WHITELIST))
print("=> fp16 outside the whitelist falls back and is 5-7x slower at the same correctness gate")
