"""CPU-only recomputation of every PROFILEMSA-0008 table from a paired stdout.

Reads only the lines the harness prints (`[decode-arm]`, `[paired-orig]`,
`[provenance]`), so it runs on any host with no torch and no device:

  python3 summarize_pairs.py <benchmark.stdout.log>
  python3 summarize_pairs.py <new.stdout> --compare <prior.stdout>
  python3 summarize_pairs.py <old.stdout> --expect-reject
  python3 summarize_pairs.py <old.stdout> --write-relabelled /tmp/fixed.stdout

`--compare` prints the pooled medians / faster counts / bootstrap CIs of both
files side by side and asserts that the *measured* deltas of the two files are
identical when the prior file is the same run with only the order label fixed
(`--expect-identical-deltas`).

Only the standard library is used.
"""
import argparse
import json
import random
import statistics

SCOPES = ("index_decode", "attention_decode", "full_step")
BOOTSTRAP = 4000
SEED = 20261206          # same seed as the harness, so the CIs match its print
SLOT_POSITIONS = ((0, 1), (2, 3))   # corrected: earlier position first


def parse(path):
    arms, published, prov = {}, None, None
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            tag, _, payload = line.partition("] ")
            if tag == "[decode-arm":
                row = json.loads(payload)
                arms[(row["session"], row["round"], row["position"])] = row
            elif tag == "[paired-orig":
                if published is not None:
                    raise SystemExit("duplicate [paired-orig] table")
                published = json.loads(payload)
            elif tag == "[provenance":
                prov = json.loads(payload)
    if not arms:
        raise SystemExit("no [decode-arm] observations")
    if published is None:
        raise SystemExit("no [paired-orig] table with order labels")
    return arms, published, prov


def audit(arms, published, require):
    """Recompute first_arm from the measured positions and compare."""
    wrong = {sc: 0 for sc in SCOPES}
    slot_rows, slot_ok = {0: 0, 1: 0}, {0: 0, 1: 0}
    for scope, rows in published.items():
        for row in rows:
            key = (row["session"], row["round"], row["slot"])
            i, j = SLOT_POSITIONS[row["slot"]]
            earlier = arms[(key[0], key[1], i)]
            slot_rows[row["slot"]] += 1
            slot_ok[row["slot"]] += int(row.get("first_arm") == earlier["arm"])
            if row.get("first_arm") != earlier["arm"]:
                wrong[scope] += 1
                if require:
                    raise SystemExit(
                        "first_arm disagrees with measured position at "
                        f"({scope}, {key[0]}, {key[1]}, {key[2]}): printed "
                        f"{row.get('first_arm')} earlier {earlier['arm']}")
    return wrong, slot_rows, slot_ok


def sign_p(deltas):
    from math import comb
    n = len(deltas)
    k = sum(1 for x in deltas if x < 0)
    k = max(k, n - k)                      # two-sided exact binomial
    return round(min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n), 4)


def boot(deltas):
    rng = random.Random(SEED)
    med = sorted(statistics.median(rng.choices(deltas, k=len(deltas)))
                 for _ in range(BOOTSTRAP))
    return [round(med[int(0.025 * BOOTSTRAP)], 5),
            round(med[int(0.975 * BOOTSTRAP) - 1], 5)]


def relabel(arms, published, path_out, src_path):
    """Rewrite every `[paired-orig]` row's first_arm from the measured position.

    Nothing else is touched: the deltas, the sample lists and the printed
    summary lines stay byte-identical, so the output can be compared line by
    line with the input.
    """
    fixed = {sc: [] for sc in published}
    for scope, rows in published.items():
        for row in rows:
            key = (row["session"], row["round"], row["slot"])
            earlier = arms[(key[0], key[1], SLOT_POSITIONS[key[2]][0])]
            fixed[scope].append(dict(row, first_arm=earlier["arm"]))
    payload = json.dumps(fixed, sort_keys=True)
    out = []
    with open(src_path, "rb") as fh:
        for line in fh:
            if line.startswith(b"[paired-orig] "):
                out.append(b"[paired-orig] " + payload.encode() + b"\n")
            else:
                out.append(line)
    with open(path_out, "wb") as fh:
        fh.writelines(out)
    return len(out)


def event_pairs(arms, published):
    """Event-timer pair deltas: same (session, round), fastest - baseline."""
    out = {sc: [] for sc in SCOPES}
    for scope in SCOPES:
        for row in published[scope]:
            s, r = row["session"], row["round"]
            i, j = SLOT_POSITIONS[row["slot"]]
            a, b = arms[(s, r, i)], arms[(s, r, j)]
            base = a if a["arm"] == "baseline" else b
            fast = a if a["arm"] == "fastest" else b
            out[scope].append(round(fast["scopes"][scope] - base["scopes"][scope], 5))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stdout")
    ap.add_argument("--require-first-arm", action="store_true")
    ap.add_argument("--expect-reject", action="store_true")
    ap.add_argument("--compare", metavar="PRIOR_STDOUT")
    ap.add_argument("--expect-identical-deltas", action="store_true")
    ap.add_argument("--write-relabelled", metavar="OUT",
                    help="rewrite first_arm from the earlier position into OUT "
                         "and exit (all other bytes preserved)")
    args = ap.parse_args()

    arms, published, prov = parse(args.stdout)
    if args.write_relabelled:
        n = relabel(arms, published, args.write_relabelled, args.stdout)
        print(f"wrote {args.write_relabelled} ({n} lines, labels only)")
        return
    try:
        wrong, slot_rows, slot_ok = audit(
            arms, published, require=args.require_first_arm)
    except SystemExit as exc:
        if args.expect_reject:
            print(f"REJECTED as expected: {exc}")
            return
        raise
    if args.expect_reject:
        raise SystemExit("audit accepted the input but --expect-reject was set")

    print(f"# file {args.stdout}")
    if prov:
        print(f"# git_head {prov['git_head']} harness {prov['harness_sha256']}")
        print(f"# git_status_porcelain {prov['git_status_porcelain']!r}")
    print(f"# arms {len(arms)} rounds "
          f"{len({(k[0], k[1]) for k in arms})}")
    print(f"# first_arm mismatches {sum(wrong.values())} / {sum(slot_rows.values())}"
          f"  slot_rows {slot_rows}  slot_ok {slot_ok}")
    if sum(wrong.values()):
        print("# WARNING: labels are not the earlier position's arm; "
              "the strata below are NOT chronological")

    print("\n## do_bench paired deltas (fastest - baseline), all 12 pairs")
    print("| scope | median delta ms | faster | sign_p | bootstrap 95% CI |")
    print("| --- | --- | --- | --- | --- |")
    for sc in SCOPES:
        d = [p["delta_ms"] for p in published[sc]]
        ci = boot(d)
        print(f"| {sc} | {statistics.median(d):+.5f} | "
              f"{sum(1 for x in d if x < 0)}/{len(d)} | {sign_p(d):.4f} | "
              f"[{ci[0]:+.5f}, {ci[1]:+.5f}] |")

    print("\n## strata by first_arm")
    print("# median of the unrounded fastest-baseline fields, grouped by the printed")
    print("# first_arm: this is exactly what the harness's [paired-direction] does,")
    print("# so the stratum medians here match its print digit for digit.")
    print("| scope | first_arm | n | median delta ms | faster |")
    print("| --- | --- | --- | --- | --- |")
    for sc in SCOPES:
        groups = {}
        for p in published[sc]:
            groups.setdefault(p["first_arm"], []).append(
                p["fastest"] - p["baseline"])
        for arm in ("baseline", "fastest"):
            v = groups.get(arm, [])
            if v:
                print(f"| {sc} | {arm} | {len(v)} | {statistics.median(v):+.5f} | "
                      f"{sum(1 for x in v if x < 0)}/{len(v)} |")

    blocks = []
    for (s, r) in sorted({(p["session"], p["round"]) for p in published["full_step"]}):
        two = [p["delta_ms"] for p in published["full_step"]
               if (p["session"], p["round"]) == (s, r)]
        blocks.append(statistics.median(two))
    print("\n## blocks (median of the two slot deltas per session/round)")
    print(", ".join(f"{b:+.5f}" for b in blocks) +
          f"; median {statistics.median(blocks):+.5f}; "
          f"{sum(1 for b in blocks if b < 0)}/{len(blocks)} negative")

    ev = event_pairs(arms, published)
    print("\n## Event-timer paired deltas (median of 10 samples per child)")
    print("| scope | median delta ms | faster | bootstrap 95% CI |")
    print("| --- | --- | --- | --- |")
    for sc in SCOPES:
        d = ev[sc]
        ci = boot(d)
        print(f"| {sc} | {statistics.median(d):+.5f} | "
              f"{sum(1 for x in d if x < 0)}/{len(d)} | "
              f"[{ci[0]:+.5f}, {ci[1]:+.5f}] |")

    positive = [(p["session"], p["round"], p["slot"], p["delta_ms"])
                for p in published["full_step"] if p["delta_ms"] > 0]
    if positive:
        keep = [p["delta_ms"] for p in published["full_step"]
                if (p["session"], p["round"], p["slot"]) not in
                {(x[0], x[1], x[2]) for x in positive}]
        ci = boot(keep)
        print("\n## full_step without the positive pair(s) " +
              ", ".join(f"s{x[0]} r{x[1]} slot{x[2]} {x[3]:+.5f}" for x in positive))
        print(f"n={len(keep)} median {statistics.median(keep):+.5f} "
              f"{sum(1 for x in keep if x < 0)}/{len(keep)} "
              f"sign_p {sign_p(keep):.4f} CI [{ci[0]:+.5f}, {ci[1]:+.5f}]")

    if args.compare:
        _, prior, _ = parse(args.compare)
        print(f"\n## compare vs {args.compare}")
        print("| scope | prior median / faster / CI | this median / faster / CI |")
        print("| --- | --- | --- |")
        same = True
        for sc in SCOPES:
            a = [p["delta_ms"] for p in prior[sc]]
            b = [p["delta_ms"] for p in published[sc]]
            same &= sorted(a) == sorted(b)
            ca, cb = boot(a), boot(b)
            print(f"| {sc} | {statistics.median(a):+.5f} / "
                  f"{sum(1 for x in a if x < 0)}/{len(a)} / "
                  f"[{ca[0]:+.5f}, {ca[1]:+.5f}] | "
                  f"{statistics.median(b):+.5f} / "
                  f"{sum(1 for x in b if x < 0)}/{len(b)} / "
                  f"[{cb[0]:+.5f}, {cb[1]:+.5f}] |")
        print(f"measured deltas identical: {same}")
        if args.expect_identical_deltas and not same:
            raise SystemExit("deltas changed, not a label-only edit")


if __name__ == "__main__":
    main()
