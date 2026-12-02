"""Verify the no-op launch counter: how many launches are skipped per call?

The archived 0006 control counted 136 = 17 launches x 8 closure calls (1 untimed
+ 2 warmup + 5 samples).  The r2 driver reported 17, so this probe instruments
every call individually to show where the counter stops.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

TREE = sys.argv[1]
sys.path.insert(0, str(Path(TREE) / "benchmark"))
import torch
import torch_gcu
import torch.nn.functional as F
from triton.runtime.jit import JITFunction

torch.gcu.set_device(4)
assert torch.gcu.current_device() == 4
d = json.loads(subprocess.run(["efsmi", "-q", "-d", "PCIE", "--json-format"],
                              capture_output=True, text=True).stdout)
pci = ""
for it in d["devices"]:
    if it.get("id") == 4:
        i = it["PCIe Info"]
        pci = f'{i["Domain"]}:{i["Bus"]}:{i["Dev"]}:{i["Func"]}'
print("pci", pci, "stream", torch.gcu.current_stream(4).device)

import test_chunk_gla_benchmark as B

q, k, v, gl, kwargs = B._build_inputs(2, 2048, 16, 512, torch.bfloat16,
                                      requires_grad=True)
params = (q, k, v, gl)


def full():
    for p in params:
        if p.grad is not None:
            p.grad.zero_()
    g = F.logsigmoid(gl)
    o = B.flag_attn_chunk_gla(q, k, v, g, **kwargs)
    if isinstance(o, tuple):
        o = o[0]
    o.sum().backward()


inner = JITFunction.run
state = {"live": None, "n": 0, "calls": 0, "per_call": []}


def skipping(self, *a, **kw):
    if state["live"] is not None:
        state["n"] += 1
    return None


def counting(self, *a, **kw):
    if state["live"] is not None:
        state["n"] += 1
    return inner(self, *a, **kw)


# compile through the real path
JITFunction.run = counting
try:
    full()
    torch.gcu.synchronize()
    state["live"] = "real"
    state["n"] = 0
    full()
    torch.gcu.synchronize()
    real_per_call = state["n"]
    state["live"] = None
finally:
    JITFunction.run = inner
print("real launches per call:", real_per_call)

JITFunction.run = skipping
try:
    state["live"] = "skipped"
    for i in range(8):
        state["n"] = 0
        full()
        torch.gcu.synchronize()
        state["per_call"].append(state["n"])
    state["live"] = None
finally:
    JITFunction.run = inner

print("skipped per call:", state["per_call"], "total", sum(state["per_call"]))
print("PROBE_RESULT " + json.dumps({
    "pci": pci, "real_per_call": real_per_call,
    "skipped_per_call": state["per_call"],
    "skipped_total_8_calls": sum(state["per_call"])}))
