"""Which component of the autotune cache key differs from the earlier runs?

PARALLAX-009 established that the official suite spends ~99 % of its cold node
time inside `Autotuner._bench`, and that a warm rerun of the same node costs
5.6 s.  So the suite re-benchmarks every run instead of reusing the tuning
result.  This script decides *why*, instead of guessing:

  * it logs the exact sha256 that `check_disk_cache` computes, and whether the
    directory it maps to exists before this process writes anything;
  * it logs each pre-image component's own hash, so a mismatch can be
    attributed to triton_key / backend / fn.cache_key / env / tuning_key /
    configs individually.

Run it with the *shared* cache so the comparison is against real history.
Nothing is deleted; the script only reads until the autotuner writes.
"""
import hashlib
import json
import os
import sys

os.sched_setaffinity(0, set(range(32, 64)))

import torch
import torch_gcu  # noqa: F401
import triton

torch.gcu.set_device(1)
assert torch.gcu.current_device() == 1

WS = os.environ["PARALLAX_WS"]
sys.path.insert(0, os.path.join(WS, "src"))
sys.path.insert(0, WS)

from triton.compiler.compiler import make_backend
from triton.runtime.cache import get_cache_manager, triton_key
from triton.runtime.driver import driver
from triton.runtime.jit import JITFunction
from triton._C.libtriton import get_cache_invalidating_env_vars

import flag_attn  # noqa: F401
from flag_attn import parallel_parallax

ROWS = []
_orig = triton.runtime.autotuner.Autotuner.check_disk_cache


def _patched(self, tuning_key, configs, bench_fn):
    fn = self.fn
    while not isinstance(fn, JITFunction):
        fn = fn.fn
    env_vars = get_cache_invalidating_env_vars()
    parts = [
        triton_key(),
        make_backend(driver.active.get_current_target()).hash(),
        fn.cache_key,
        str(sorted(env_vars.items())),
        str(tuning_key),
    ] + [str(c) for c in configs]
    digest = hashlib.sha256("-".join(parts).encode("utf-8")).hexdigest()
    cache = get_cache_manager(digest)
    path = cache.get_file(f"{fn.__name__[:150]}.autotune.json")
    row = {
        "kernel": fn.__name__,
        "tuning_key": tuning_key,
        "cache_dir": digest,
        "n_configs": len(configs),
        "hit_before_bench": bool(path),
        "component_sha256": {
            "triton_key": hashlib.sha256(parts[0].encode()).hexdigest()[:16],
            "backend": hashlib.sha256(parts[1].encode()).hexdigest()[:16],
            "fn_cache_key": hashlib.sha256(parts[2].encode()).hexdigest()[:16],
            "env_vars": hashlib.sha256(parts[3].encode()).hexdigest()[:16],
            "tuning_key": hashlib.sha256(parts[4].encode()).hexdigest()[:16],
            "configs": hashlib.sha256("-".join(parts[5:]).encode()).hexdigest()[:16],
        },
        "triton_version": triton.__version__,
        "fn_cache_key_len": len(parts[2]),
    }
    ROWS.append(row)
    print(json.dumps(row), flush=True)
    return _orig(self, tuning_key, configs, bench_fn)


triton.runtime.autotuner.Autotuner.check_disk_cache = _patched

# One real call of the heavy case is enough to trigger every autotuner once.
B, Tt, H, HQ, D, W = 3, 1024, 2, 8, 128, 64
torch.manual_seed(42)
os.environ["TRITON_F32_DEFAULT"] = "ieee"


def mk(shape):
    return torch.randn(shape, dtype=torch.float16, device="gcu:1").requires_grad_(True)


ins = [mk((B, Tt, HQ, D)), mk((B, Tt, HQ, D)), mk((B, Tt, H, D)), mk((B, Tt, H, D))]
out = parallel_parallax(*ins, window_size=W)
torch.autograd.grad(out, ins, torch.randn((B, Tt, HQ, D), dtype=torch.float16, device="gcu:1"))
torch.gcu.synchronize()

print(json.dumps({"summary": {"n_rows": len(ROWS),
                              "hits": sum(r["hit_before_bench"] for r in ROWS),
                              "misses": sum(not r["hit_before_bench"] for r in ROWS)}}))
