# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PROFILEGLA-0003 opt-in single-pass epilogue reduction (Enflame S60).

A chunk-GLA training step ends with the caller-side loss

    loss = (o * do).sum() + (ht * dht).sum()

On this backend the eager pointwise multiply of the 67M-element BF16 ``o`` runs
at ~1.7 GB/s while a plain copy reaches ~387 GB/s, so that expression costs
~103 ms of a ~290 ms step (PROFILEGLA-0002, ``epilogue-bandwidth`` /
``loss-epilogue``).  The multiply materialises a full-size temporary that the
reduction immediately re-reads.  This module folds the multiply into a
single-pass FP32-accumulating Triton reduction, so ``x * y`` never reaches HBM.

Scope and safety
----------------
* **Opt-in.**  ``FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE`` defaults to ``0``; while
  it is unset ``dot_sum`` returns the exact production expression
  ``(x * y).sum()``, so importing this module cannot change a single number.
* **Forward only.**  ``_FusedDotSum.backward`` runs the same eager
  ``grad * y`` / ``grad * x`` multiplies framework autograd would run, so the
  backward cost and its numerics are unchanged.
* **Loss value vs gradients.**  The reduction order differs from the eager
  kernel, so the 0-dim loss value is not bit-identical (it is identical to
  within the reduction's rounding).  The backward pass is seeded with an
  all-ones gradient, so the loss *value* does not enter any gradient: the
  seven public tensors (``o``, ``ht``, ``dq``, ``dk``, ``dv``, ``dg``,
  ``dh0``) stay bit-identical, which is what the gate checks.
* **Fail-safe.**  Unsupported inputs (non-contiguous, mixed dtype, fp64, empty)
  fall back to the eager expression instead of raising, so a caller can adopt
  the helper unconditionally.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

#: Opt-in switch.  ``0`` (default) keeps the production eager expression.
FUSED_EPILOGUE_ENABLED = (
    os.environ.get("FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE", "0") == "1"
)
#: Elements per program and warps per program.  Swept on GCU 4 over
#: ``block in {2048,4096,8192,16384,32768,65536,131072}`` x ``warps in
#: {1,2,4,8}``: the whole reduction pair falls from 16.5 ms (2048/4) to
#: 1.15 ms (65536/1).  ``131072`` is marginally faster but needs
#: ``num_warps>=2`` (a single warp exceeds the 1.5 MiB local-memory limit), so
#: the default keeps the safe point instead of the last 0.05 ms.
FUSED_EPILOGUE_BLOCK = int(
    os.environ.get("FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE_BLOCK", "65536")
)
FUSED_EPILOGUE_NUM_WARPS = int(
    os.environ.get("FLAGGEMS_ENFLAME_GLA_FUSED_EPILOGUE_WARPS", "1")
)
FUSED_EPILOGUE_BLOCKS = (2048, 4096, 8192, 16384, 32768, 65536)
FUSED_EPILOGUE_WARPS = (1, 2, 4, 8)
#: dtypes whose product can be accumulated in FP32 without changing the
#: reduction's meaning.  fp64 is excluded: FP32 accumulation would lose bits.
FUSED_EPILOGUE_DTYPES = frozenset(
    {torch.float16, torch.bfloat16, torch.float32}
)


@triton.jit
def _dot_reduce_kernel(x_ptr, y_ptr, part_ptr, n, BLOCK: tl.constexpr):
    """One program reduces ``BLOCK`` products; ``x * y`` stays in registers."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(part_ptr + pid, tl.sum(x * y))


class _FusedDotSum(torch.autograd.Function):
    """``(x * y).sum()`` with the multiply folded into the reduction."""

    @staticmethod
    def forward(ctx, x, y, block, num_warps):
        n = x.numel()
        grid = triton.cdiv(n, block)
        part = torch.empty(grid, dtype=torch.float32, device=x.device)
        _dot_reduce_kernel[(grid,)](
            x, y, part, n, BLOCK=block, num_warps=num_warps,
        )
        ctx.save_for_backward(x, y)
        # Same dtype the eager ``sum`` would return, so the surrounding
        # expression keeps its dtype and its seed gradient dtype.
        return part.sum().to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        x, y = ctx.saved_tensors
        need_x, need_y = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        # Exactly the eager product rule; ``grad_out`` is the all-ones seed of
        # the reduction, so this reproduces the framework's multiply bit for
        # bit (``1.0 * v`` is the identity on every finite and non-finite v).
        gx = grad_out.to(x.dtype) * y if need_x else None
        gy = grad_out.to(y.dtype) * x if need_y else None
        return gx, gy, None, None


def _supported(x: torch.Tensor, y: torch.Tensor) -> bool:
    return (
        x.shape == y.shape
        and x.dtype == y.dtype
        and x.dtype in FUSED_EPILOGUE_DTYPES
        and x.numel() > 0
        and x.is_contiguous()
        and y.is_contiguous()
        and x.device == y.device
    )


def dot_sum(x: torch.Tensor, y: torch.Tensor, block: int | None = None,
            num_warps: int | None = None) -> torch.Tensor:
    """``(x * y).sum()`` -- fused single pass when the switch is on.

    With ``FUSED_EPILOGUE_ENABLED`` false (the default) this is literally
    ``(x * y).sum()``: same kernels, same order, same bits.  ``block`` and
    ``num_warps`` only exist so the gate can sweep the launch geometry; they
    default to the tuned module constants.
    """
    if not FUSED_EPILOGUE_ENABLED or not _supported(x, y):
        return (x * y).sum()
    return _FusedDotSum.apply(
        x, y,
        int(block or FUSED_EPILOGUE_BLOCK),
        int(num_warps or FUSED_EPILOGUE_NUM_WARPS),
    )


__all__ = [
    "FUSED_EPILOGUE_BLOCK",
    "FUSED_EPILOGUE_BLOCKS",
    "FUSED_EPILOGUE_DTYPES",
    "FUSED_EPILOGUE_ENABLED",
    "FUSED_EPILOGUE_NUM_WARPS",
    "FUSED_EPILOGUE_WARPS",
    "dot_sum",
]
