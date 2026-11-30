"""Score the table on its own comparison metric (平行/回退 ratio) as well as ms."""
import gzip,json,re,statistics,collections,itertools
D="agent-results/raw/"
def load(p,gz=False):
    op=gzip.open if gz else open
    return [json.loads(l) for l in op(p,"rt")]
def key(r):
    m=re.search(r"_ab_(\d+x\d+)_(\w+)_g([\d.]+)_r(\d+)",r["tag"])
    return ((m.group(1),m.group(2),float(m.group(3))),int(m.group(4)),r["side"])
def cells(rows,replace=None):
    t=collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r.get("phase")!="steady": continue
        (shape,dt,gln),rnd,side=key(r)
        if replace and (shape,dt,gln,rnd,side) in replace: continue
        t[(shape,dt,gln)][side].append(r["timing"]["full_fwd_bwd"]["median"])
    return {k:(statistics.median(v["fallback"]),statistics.median(v["parallel"]))
            for k,v in t.items() if v["fallback"] and v["parallel"]}
rep={}
for f in ("gla008_ab_quiet_rep.jsonl","gla008_ab_quiet_rep2.jsonl"):
    for r in load(D+f):
        if r.get("phase")!="steady": continue
        (shape,dt,gln),rnd,side=key(r); rep[(shape,dt,gln,rnd,side)]=r["timing"]["full_fwd_bwd"]["median"]
lines=open("agent-results/GLA-009.md").read().splitlines()
start=next(i for i,l in enumerate(lines) if "回退中位" in l and "并行中位" in l)
tab=collections.defaultdict(list)
for l in lines[start:]:
    if not l.startswith("|"):
        if tab: break
        continue
    if not re.match(r"\|\s*\d+[x×]\d+\s*\|\s*(fp16|bf16|fp32)\s*\|",l): continue
    p=[x.strip().strip("*") for x in l.strip("|").split("|")]
    tab[(p[0].replace("×","x"),p[1])].append((float(p[2]),float(p[3]),float(p[4])))
def ratio_score(cc):
    ds=[]
    for (shape,dt),rows3 in tab.items():
        for i,gln in enumerate((0.1,1.0,10.0)):
            k=(shape,dt,gln)
            if k not in cc: continue
            fb,pa=cc[k]; ds.append(abs(pa/fb-rows3[i][2]))
    return len(ds),statistics.mean(ds),max(ds)
b1=load(D+"gla008_ab_full.jsonl")[:304]
b2=load(D+"gla010_formal_block.jsonl.gz",True)
for name,cc in (("block1 raw",cells(b1)),("block1+quiet_rep",cells(b1,rep)),("block2 formal",cells(b2))):
    n,m,mx=ratio_score(cc)
    print(f"{name:16s} ratio |d| over {n} cells: mean={m:.4f} max={mx:.4f}")
