"""Parse the PROFILEMSA-0004 formal log into per-arm samples and medians.

Reads the [arm] / shape-row / [arm-done] lines written by formal_bench.py, so
every number can be traced to a labelled process and its printed git commit.
"""
import json
import re
import statistics
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "agent-results/raw/formal_benchmark.log.txt"
rows, cur = [], None
for line in open(path, errors="replace"):
    m = re.match(r"^\[arm\] label=(\S+) mode=(\w+) shape=(\S+) .*?env=(\{.*?\}) "
                 r"warmup=(\d+) rep=(\d+) return_mode=(\w+) "
                 r"bench_sha256=([0-9a-f]+) source_sha256=([0-9a-f]+) "
                 r"git_head=(\S+) git_dirty=(\w+)", line)
    if m:
        cur = {"label": m.group(1), "mode": m.group(2), "shape": m.group(3),
               "env": m.group(4), "warmup": int(m.group(5)), "rep": int(m.group(6)),
               "return_mode": m.group(7), "bench_sha256": m.group(8),
               "source_sha256": m.group(9), "git_head": m.group(10),
               "git_dirty": m.group(11) == "True"}
        rows.append(cur)
        continue
    if cur is None or "full" in cur:
        continue
    m = re.match(r"^\s+(\d+x\d+x\d+x\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", line)
    if m and "FlagAttn" not in line:
        cur["shape_row"] = m.group(1)
        cur["full"] = float(m.group(2))
        cur["idx"] = float(m.group(3))
        cur["attn"] = float(m.group(4))

ok = [r for r in rows if "full" in r]
print(f"# {len(ok)} completed arms of {len(rows)} started, from {path}")
if not ok:
    raise SystemExit(1)

heads = {(r["git_head"], r["source_sha256"], r["bench_sha256"], r["git_dirty"]) for r in ok}
for h in heads:
    print(f"[provenance] git_head={h[0]} source_sha256={h[1]} "
          f"bench_sha256={h[2]} git_dirty={h[3]}")

# arm A = shipped dispatch, arm B = opt-in single-chunk direct output
for name, arm in (("A (shipped dispatch)", "A"), ("B (opt-in direct, H8)", "B")):
    sel = [r for r in ok if re.search(rf"-{arm}\d+$", r["label"])]
    if not sel:
        continue
    res = {}
    for key in ("full", "attn", "idx"):
        v = [r[key] for r in sel]
        res[key] = {"n": len(v), "median": round(statistics.median(v), 5),
                    "min": round(min(v), 5), "max": round(max(v), 5),
                    "samples": [round(x, 5) for x in v]}
    print(f"\n## arm {name}  processes={len(sel)}")
    print("   " + json.dumps(res, sort_keys=True))

a = [r["full"] for r in ok if re.search(r"-A\d+$", r["label"])]
b = [r["full"] for r in ok if re.search(r"-B\d+$", r["label"])]
if a and b:
    ma, mb = statistics.median(a), statistics.median(b)
    pairs = list(zip(sorted(a), sorted(b)))
    wins = sum(1 for x, y in pairs if y < x)
    print(f"\n## paired (sorted pairing, {len(pairs)} pairs)")
    print(f"   A median={ma:.5f}  B median={mb:.5f}  "
          f"delta={mb - ma:+.5f} ({100 * (mb / ma - 1):+.2f}%)")
    print(f"   B faster in {wins}/{len(pairs)} pairs")

# per-round medians, to show the ABBA balance held
print("\n## per-round full-step medians")
for rnd in sorted({re.match(r"r(\d+)-", r["label"]).group(1) for r in ok
                   if re.match(r"r(\d+)-", r["label"])}, key=int):
    line = [f"r{rnd}"]
    for arm in ("A", "B"):
        v = [r["full"] for r in ok
             if r["label"].startswith(f"r{rnd}-") and re.search(rf"-{arm}\d+$", r["label"])]
        if v:
            line.append(f"{arm}={statistics.median(v):.5f}")
    print("   " + "  ".join(line))
