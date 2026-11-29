"""Paired timing and full-input FP32 checks for the split-page experiment."""
import hashlib
import json
import statistics


def quantiles(values):
    values = sorted(values)
    return {
        "p25": values[(len(values) - 1) // 4],
        "p50": statistics.median(values),
        "p75": values[(len(values) - 1) * 3 // 4],
    }


def run_benchmark(ctx):
    torch, triton = ctx["torch"], ctx["triton"]
    b, make_case, mode = ctx["b"], ctx["make_case"], ctx["mode"]
    arms = tuple(ctx["variants"])
    bench_args = b.MSABenchmarkArgs
    torch.set_num_threads(4)
    from msa_fp32 import reference

    def fixture(seed=None, identity=False):
        def seeded_args():
            args = bench_args()
            args.seed = seed
            args.identity_pages = identity
            return args

        b.MSABenchmarkArgs = bench_args if seed is None else seeded_args
        data, run = make_case(ctx["WORKLOAD"])
        saved = {}
        for group in (1, 2):
            a = torch.empty((group, 1024, 8, 128), dtype=torch.float32, device=data.q.device)
            m = torch.empty((group, 1024, 8), dtype=torch.float32, device=data.q.device)
            l = torch.empty_like(m)
            saved[group] = (a, m, l)
        ctx["workspace"] = saved
        outputs = {arm: torch.empty_like(data.q) for arm in arms}
        return data, run, outputs

    def check(seed, identity, data, run, outputs):
        ctx["check"] = True
        ids = None
        values = {}
        for arm in arms:
            ctx["variant"] = arm
            print("CHECK", seed, identity, arm, flush=True)
            run(outputs[arm])
            torch.gcu.synchronize()
            actual_ids = ctx["ids"]
            if ids is None:
                ids = actual_ids
            assert torch.equal(ids, actual_ids), (seed, arm)
            values[arm] = outputs[arm].cpu().contiguous()
        print("TOPK_SHA", seed, identity, hashlib.sha256(bytes(ids.contiguous().view(torch.uint8).flatten().tolist())).hexdigest(), flush=True)
        gold = reference(data, ids)
        ref_norm = gold.square().mean().sqrt().item()
        first = values[arms[0]]
        ref_bits = first.view(torch.int16)
        for arm in arms:
            got = values[arm]
            diff = got.float() - gold
            max_abs = diff.abs().max().item()
            rms = diff.square().mean().sqrt().item()
            relative = rms / max(ref_norm, 1e-8)
            finite = torch.isfinite(got).all().item()
            pair_max_abs = (got.float() - first.float()).abs().max().item()
            bitwise = torch.count_nonzero(got.view(torch.int16) != ref_bits).item()
            print("ORACLE", seed, identity, arm, finite, max_abs, rms, relative, pair_max_abs, bitwise, flush=True)
            assert finite and max_abs < 0.005 and relative < 0.01, (seed, arm, max_abs, relative)
        ctx["check"] = False

    def run_modes(run, outputs, rounds, details):
        names = ("direct", "group_core", "merge") if details else ("chain",)
        results = {arm: {name: [] for name in names} for arm in arms}
        ctx["details"] = details
        for round_no in range(rounds):
            for offset in range(len(arms)):
                arm = arms[(offset + round_no) % len(arms)]
                ctx["variant"] = arm
                if details:
                    run(outputs[arm])
                    begin, group_done, done = ctx["records"].pop()
                    done.synchronize()
                    sample = (begin.elapsed_time(done), begin.elapsed_time(group_done), group_done.elapsed_time(done))
                else:
                    begin, done = [torch.gcu.Event(enable_timing=True) for _ in range(2)]
                    begin.record()
                    run(outputs[arm])
                    done.record()
                    done.synchronize()
                    sample = (begin.elapsed_time(done),)
                for name, duration in zip(names, sample):
                    results[arm][name].append(duration)
        ctx["details"] = False
        print("SAMPLES", json.dumps(results), flush=True)
        print("MEDIANS", json.dumps({a: {n: quantiles(v) for n, v in r.items()} for a, r in results.items()}), flush=True)
        for stage in names:
            for first, second in ((arms[0], arms[1]), (arms[0], arms[2]), (arms[1], arms[2])):
                differences = [b-a for a,b in zip(results[first][stage], results[second][stage])]
                print("PAIRED", stage, first, second, json.dumps(quantiles(differences)), sum(x < 0 for x in differences), flush=True)

    triton.runtime.jit.JITFunction.run = ctx["dispatch"]
    try:
        with mode("packed"):
            data, run, outputs = fixture()
            check("default", False, data, run, outputs)
            ctx["capture"] = False
            for arm in arms:
                ctx["variant"] = arm
                for _ in range(3):
                    run(outputs[arm])
            torch.gcu.synchronize()
            run_modes(run, outputs, 36, details=False)
            run_modes(run, outputs, 36, details=True)
            for seed, identity in ((17, False), (73, False), (127, False), (17, True)):
                data, run, outputs = fixture(seed, identity)
                check(seed, identity, data, run, outputs)
            # Both branches missing and one branch missing each test the merge's masks.
            a, m, l = ctx["workspace"][2]
            a.zero_()
            m.fill_(float("-inf"))
            l.zero_()
            a[0, 1].fill_(3.0)
            m[0, 1].fill_(-5.0)
            l[0, 1].fill_(2.0)
            a[1, 2].fill_(7.0)
            m[1, 2].fill_(8.0)
            l[1, 2].fill_(2.0)
            out = outputs[arms[2]]
            ctx["ORIG"](ctx["mod"]._merge_page_groups, out, a, m, l, GROUPS=2,
                        grid=(1024,), num_warps=1, num_stages=1, warmup=False)
            torch.gcu.synchronize()
            got = out.cpu()
            assert torch.count_nonzero(got[0]).item() == 0 and torch.count_nonzero(got[3:]).item() == 0
            assert (got[1] == 1.5).all() and (got[2] == 3.5).all()
            print("EMPTY_STATE_VERIFY", True, flush=True)
    finally:
        b.MSABenchmarkArgs = bench_args
        triton.runtime.jit.JITFunction.run = ctx["ORIG"]
