from pathlib import Path

from select_kernels import _prefill_topk_pair_selection


direct_harness = Path(__file__).with_name("board_topk16.py")
source, _ = direct_harness.read_text().split("\ndata, chain = make_case(WORKLOAD)\n", 1)
exec(compile(source, __file__, "exec"))

variant = "ahead_alpha_akgcu"
stock_dispatch = dispatch
stock_topk = b.minimax_m3_index_topk
orig = triton.runtime.jit.JITFunction.run
arm = "stock16"
arm_configs = {
    "sort4": (1, 4), "sort8": (1, 8), "pair16": (0, 16),
    "select4": (2, 4), "select8": (2, 8), "split4": (3, 4), "split8": (3, 8),
}
seen = {}
stage_timing = False
verify = False
topk_event = None
topk_result = None


def run_selection(jit, *args, **kwargs):
    if jit.__name__ != "_prefill_topk_rows_enflame":
        return stock_dispatch(jit, *args, **kwargs)
    assert kwargs["TOPK"] == 16 and kwargs["BLOCK_SIZE_N"] == 128
    assert kwargs["BLOCK_SIZE_Q"] == 8 and kwargs["grid"] == (128, 1, 1)
    assert args[0].shape == (1, 1024, 128)
    start, end = (torch.gcu.Event(enable_timing=True) for _ in range(2)) if stage_timing else (None, None)
    if stage_timing:
        start.record()
    if arm == "stock16":
        binary = stock_dispatch(jit, *args, **kwargs)
    else:
        selection_mode, tile = arm_configs[arm]
        kwargs.update(MODE=selection_mode, BLOCK_SIZE_Q=tile, grid=(1024 // tile, 1, 1))
        binary = orig(_prefill_topk_pair_selection, *args, **kwargs)
    if stage_timing:
        end.record()
        seen[arm] = start, end
    if arm not in collected:
        collected.add(arm)
        print("INDEX_COMPILED", arm, binary.metadata, flush=True)
        for kind in ("gcuir", "llir", "fatbin"):
            value = binary.asm[kind]
            artifact = HERE / f"{arm}.{kind}"
            if isinstance(value, bytes):
                artifact.write_bytes(value)
            else:
                artifact.write_text(value)
    return binary


def track_topk(*args, **kwargs):
    global topk_result
    result = stock_topk(*args, **kwargs)
    if verify:
        topk_result = result
    return result


def snapshot(output):
    torch.gcu.synchronize()
    assert topk_result is not None
    return topk_result.cpu(), output.cpu()


def equal_bytes(a, b):
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def edge_cases(arms, device):
    global arm
    ids = torch.arange(128)
    query_rows = torch.arange(1024)
    crafted = ((query_rows[:, None] + ids[None, :]) % 13).to(torch.float32)
    crafted[:, ::11] = float("nan")
    crafted[:, 1::19] = float("-inf")
    crafted[:, 2::29] = float("inf")
    crafted[:, 3::23] = -0.0
    crafted[:, 4::23] = 0.0
    crafted[::4, :] = -float("inf")
    crafted[1::4, :] = 3.0
    crafted[2::4, :] = float("nan")
    crafted[3::4, 4::9] = 2e30
    dev_score = crafted.T.contiguous().unsqueeze(0).to(device).transpose(1, 2)
    qlens = torch.tensor([0, 1024], dtype=torch.int32, device=device)
    hard_cases = ((0, 1, 2), (768, 1, 2), (15360, 1, 2))
    if os.environ.get("MSA_TOPK_EXTENDED") == "1":
        hard_cases += ((0, 0, 0), (0, 3, 5), (768, 8, 4), (15360, 20, 30))
    for prefix, init, local in hard_cases:
        prefix_tensor = torch.tensor([prefix], dtype=torch.int32, device=device)
        limit_local = torch.tensor(1e29, dtype=torch.float32).item()
        limit_init = torch.tensor(1e30, dtype=torch.float32).item()
        host_expected = []
        for q, scores in enumerate(crafted.tolist()):
            visible = (prefix + q + 128) // 128
            normalized = [v if v == v else float("-inf") for v in scores[:visible]]
            for index, score in enumerate(normalized):
                if index >= visible - local:
                    score = limit_local
                if index < init and score < limit_local:
                    score = limit_init
                normalized[index] = score
            ranked = sorted(range(visible), key=lambda index: (-normalized[index], index))[:16]
            host_expected.append(ranked + [-1] * (16 - len(ranked)))
        expected = torch.tensor([host_expected], dtype=torch.int32)
        for arm in arms:
            actual = stock_topk(dev_score, qlens, prefix_tensor, 1024, 16, init, local).cpu()
            equal = equal_bytes(expected, actual)
            print("VERIFY_EDGE", arm, prefix, init, local, equal, flush=True)
            if not equal:
                rows = torch.any(expected != actual, dim=-1).nonzero()
                print("INDEX_EDGE_MISMATCH", arm, rows[:4].tolist(), flush=True)
                failed.add(arm)


def run_timed(call, output, measure_stage):
    global stage_timing
    stage_timing = measure_stage
    if not measure_stage:
        start, end = (torch.gcu.Event(enable_timing=True) for _ in range(2))
        start.record()
    call(output)
    if measure_stage:
        start, end = seen.pop(arm)
        torch.gcu.synchronize()
    else:
        end.record()
        end.synchronize()
    return start.elapsed_time(end)


if __name__ == "__main__":
    requested = tuple(sys.argv[1:]) or ("select4",)
    assert set(requested).issubset(arm_configs)
    arms = ("stock16", *requested)
    collected, failed = set(), set()
    data, chain = make_case(WORKLOAD)
    assert WORKLOAD == (1, 1024, 16384, 1, 8)
    outputs = {name: torch.empty_like(data.q) for name in arms}
    b.minimax_m3_index_topk = track_topk
    triton.runtime.jit.JITFunction.run = run_selection
    try:
        with mode("packed"):
            verify = True
            for arm in arms:
                print("WARMUP", arm, variant, flush=True)
                try:
                    chain(outputs[arm])
                except Exception:
                    if arm == "stock16":
                        raise
                    import traceback
                    print("INDEX_FAILED", arm, flush=True)
                    traceback.print_exc()
                    failed.add(arm)
                    continue
                topk, output = snapshot(outputs[arm])
                if arm == "stock16":
                    expected_topk, expected_output = topk, output
                checks = equal_bytes(expected_topk, topk), equal_bytes(expected_output, output), bool(torch.isfinite(output).all())
                print("VERIFY_BITWISE", arm, checks, flush=True)
                if not all(checks):
                    failed.add(arm)
            capture = False
            arms = tuple(name for name in arms if name not in failed)
            assert len(arms) > 1, "No candidate passed correctness checks"
            bench_args = b.MSABenchmarkArgs
            try:
                def seeded_args():
                    result = bench_args()
                    result.seed = seed
                    return result

                b.MSABenchmarkArgs = seeded_args
                check_seed_prefix = True
                for seed in (17, 73, 127):
                    _, seeded_chain = make_case(WORKLOAD)
                    for arm in arms:
                        seeded_chain(outputs[arm])
                        got_topk, got_output = snapshot(outputs[arm])
                        if arm == "stock16":
                            expected_topk, expected_output = got_topk, got_output
                        checks = equal_bytes(expected_topk, got_topk), equal_bytes(expected_output, got_output), bool(torch.isfinite(got_output).all())
                        print("SEED_VERIFY", seed, arm, checks, flush=True)
                        if not all(checks):
                            failed.add(arm)
            finally:
                b.MSABenchmarkArgs = bench_args
                check_seed_prefix = False
            assert "stock16" not in failed
            arms = tuple(name for name in arms if name not in failed)
            assert len(arms) > 1, "No candidate passed seeded verification"
            verify = False
            for arm in arms:
                for _ in range(4):
                    chain(outputs[arm])
            torch.gcu.synchronize()
            for replicate in range(3):
                samples = {name: {"chain": [], "topk": []} for name in arms}
                for timed_stage in (False, True):
                    for i in range(24):
                        offset = i // 2 % len(arms)
                        order = arms[offset:] + arms[:offset]
                        if i % 2:
                            order = order[::-1]
                        for arm in order:
                            stage = "topk" if timed_stage else "chain"
                            samples[arm][stage].append(run_timed(chain, outputs[arm], timed_stage))
                print("SAMPLES", replicate, json.dumps(samples), flush=True)
                print("MEDIANS", replicate, json.dumps({name: {stage: statistics.median(v) for stage, v in by_stage.items()}
                                                          for name, by_stage in samples.items()}), flush=True)
                for name in arms[1:]:
                    for stage in ("topk", "chain"):
                        paired = [after - before for before, after in zip(samples["stock16"][stage], samples[name][stage])]
                        print("PAIRED", replicate, name, stage, statistics.median(paired), sum(v < 0 for v in paired), len(paired), flush=True)
            stage_timing = False
            edge_cases(arms, data.q.device)
            assert not failed, failed
    finally:
        triton.runtime.jit.JITFunction.run = orig
        b.minimax_m3_index_topk = stock_topk
