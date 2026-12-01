"""PROFILEMSA-0004: merged-#2 original benchmark entry, one arm per process.

Calls benchmark/minimax_sparse_attention_benchmark.py@72a2e4f's own
run_benchmark()/bench_fn() through the archived byte-identical copy
agent-results/raw/bench_72a2e4f.py, so timing stays
triton.testing.do_bench(warmup=200, rep=300, return_mode="median") and the
workload recipe (shapes, dtype, topk, seeds, generator call order) is the
original one.

Every [arm] line prints the arm's full FLAG_ATTN_MSA_* environment, the
benchmark blob sha256, and the git commit that is actually checked out -- so a
reader can prove the bytes that produced the number, which is what the
PROFILEMSA-0003 citation lacked.

Recorded deviation: the installed torch_gcu rejects a non-CPU generator in
torch.randn/torch.randperm ("Expected a 'cpu' device type for generator"), so
torch.Generator(device="cuda"/"gcu") is redirected to CPU.  Seed and generator
call order are untouched; both arms share the redirect.
"""
import argparse
import hashlib
import importlib.util
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# --repo lets this driver measure another checkout's bytes without touching it,
# which is how the PROFILEMSA-0003 provenance rerun proves the 1ebdeda tree.
REPO = os.environ.get("PROFILEMSA_REPO") or os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO + "/src")
sys.path.insert(0, REPO)
import torch  # noqa: E402
import torch_gcu  # noqa: E402

_real_generator = torch.Generator


class _CpuGenerator:
    def __new__(cls, device="cpu", **kw):
        if str(device).startswith(("cuda", "gcu")):
            device = "cpu"
        return _real_generator(device=device, **kw)


torch.Generator = _CpuGenerator
torch.gcu.set_device(5)
if torch.gcu.current_device() != 5:
    raise SystemExit("device bind failed")

BENCH = os.path.join(HERE, "bench_72a2e4f.py")
spec = importlib.util.spec_from_file_location("bench72", BENCH)
b = importlib.util.module_from_spec(spec)
sys.modules["bench72"] = b
spec.loader.exec_module(b)

ENV_KEYS = (
    "FLAG_ATTN_MSA_DECODE_DIRECT_BUDGET",
    "FLAG_ATTN_MSA_DECODE_HEAD_TILE",
    "FLAG_ATTN_MSA_DECODE_EXPERIMENT",
    "FLAG_ATTN_MSA_PACKED_K",
    "FLAG_ATTN_MSA_PHYS_PAGE",
    "FLAG_ATTN_MSA_EARLY_V_DMA",
    "TRITON_CACHE_DIR",
)


def efsmi_row():
    out = subprocess.run(["efsmi", "-L"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 7 and parts[0] == "5":
            return " ".join(parts)
    return "?"


def git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True,
                          text=True).stdout.strip()


def usage(dev=5):
    out = subprocess.run(["efsmi", "-i", str(dev), "-q", "-d", "USAGE"],
                         capture_output=True, text=True).stdout
    return [ln.split(":")[1].strip() for ln in out.splitlines() if "GCU Usage" in ln]


ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=("decode", "prefill"), required=True)
ap.add_argument("--shape", required=True,
                help="the original entry's format: batch,seq_len,num_kv_heads,num_heads")
ap.add_argument("--label", default="arm")
a = ap.parse_args()

env = {k: os.environ.get(k) for k in ENV_KEYS}
print(f"[arm] label={a.label} mode={a.mode} shape={a.shape} "
      f"device=5 pci=0000:83:00.0 uuid=TS9B37120204 env={env} "
      f"warmup={b.DEFAULT_WARMUP} rep={b.DEFAULT_REP} return_mode=median "
      f"bench_sha256={hashlib.sha256(open(BENCH, 'rb').read()).hexdigest()} "
      f"source_sha256={hashlib.sha256(open(os.path.join(REPO, 'src/flag_attn/runtime/backend/_enflame/msa/sparse_attn.py'), 'rb').read()).hexdigest()} "
      f"git_head={git('rev-parse', 'HEAD')} "
      f"git_dirty={bool(git('status', '--porcelain'))}", flush=True)
print(f"[device] efsmi={efsmi_row()} usage={usage()} torch={torch.__version__} "
      f"triton={__import__('triton').__version__} py={sys.version.split()[0]}",
      flush=True)

b.run_benchmark(b.MSABenchmarkArgs(
    dtype="bf16", shape=a.shape, topk=16, init_blocks=1, local_blocks=2,
    per_step=True, no_vllm=True, decode_only=(a.mode == "decode"),
    prefill_only=(a.mode == "prefill"), warmup=b.DEFAULT_WARMUP, rep=b.DEFAULT_REP,
    decode=(a.mode == "decode"),
))
print(f"[arm-done] label={a.label} env={env} usage={usage()}", flush=True)
