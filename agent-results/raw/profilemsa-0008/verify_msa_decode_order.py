"""Rebuild decode pairs from the measured launch positions and audit printed order labels."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median


def replay(path, base, candidate, *, require_first_arm=False):
    raw = path.read_bytes()
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    rounds = defaultdict(dict)
    published = {}
    for line in raw.splitlines():
        tag, _, payload = line.partition(b"] ")
        if tag == b"[decode-arm":
            row = json.loads(payload)
            positions = rounds[row["session"], row["round"]]
            pos = row["position"]
            if pos in positions:
                raise ValueError("duplicate measured position")
            positions[pos] = row
        elif tag == b"[paired-orig":
            if published:
                raise ValueError("duplicate emitted pair table")
            published = json.loads(payload)
    if not rounds:
        raise ValueError("no decode-arm observations")
    emitted = {(scope, x["session"], x["round"], x["slot"]): x
               for scope, pairs in published.items() for x in pairs}
    if len(emitted) != sum(len(pairs) for pairs in published.values()):
        raise ValueError("duplicate printed pair")
    deltas = defaultdict(lambda: defaultdict(list))
    wrong_labels = defaultdict(int)
    audited = set()
    for (session, rnd), slots in sorted(rounds.items()):
        if set(slots) != set(range(4)):
            raise ValueError("incomplete four-slot round")
        for slot in range(2):
            left, right = slots[2 * slot], slots[2 * slot + 1]
            arms = {r["arm"]: r["orig_do_bench"] for r in (left, right)}
            if arms.keys() != {base, candidate} or arms[base].keys() != arms[candidate].keys():
                raise ValueError("incomparable arms")
            first = left["arm"]
            for scope, ref in arms[base].items():
                diff = arms[candidate][scope] - ref
                deltas[scope][first].append(diff)
                if require_first_arm and not published:
                    raise ValueError("missing paired-orig table with first_arm labels")
                if published:
                    key = (scope, session, rnd, slot)
                    printed = emitted[key]
                    if abs(printed["delta_ms"] - diff) > 1.1e-5:
                        raise ValueError(f"printed delta disagrees at {key}")
                    if require_first_arm and printed.get("first_arm") != first:
                        raise ValueError(f"first_arm disagrees with measured position at {key}")
                    if "first_arm" in printed:
                        wrong_labels[scope] += int(printed["first_arm"] != first)
                    audited.add(key)
    if audited != emitted.keys():
        raise ValueError("published pair coverage differs from timed rows")
    by_scope = {k: {first: dict(n=len(values), median_delta_ms=median(values))
                    for first, values in groups.items()} for k, groups in deltas.items()}
    return dict(stdout_sha256=hashlib.sha256(raw).hexdigest(), base=base, candidate=candidate,
                rounds=len(rounds), pairs_per_scope=2 * len(rounds), by_first_arm=by_scope,
                emitted_pair_table=bool(published), incorrect_first_labels=dict(wrong_labels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stdout", type=Path)
    parser.add_argument("base")
    parser.add_argument("candidate")
    parser.add_argument("--require-first-arm", action="store_true",
                        help="fail on a missing or incorrect chronological order label")
    args = parser.parse_args()
    print(json.dumps(replay(args.stdout, args.base, args.candidate,
                            require_first_arm=args.require_first_arm), indent=2))
