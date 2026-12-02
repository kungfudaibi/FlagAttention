# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0.

"""Shared sparse-attention helpers for non-FLA Enflame operators."""

import torch

from flag_attn.utils import (
    current_platform,
    has_triton_tle,
    round_up,
)

SPARSE_BLOCK_SIZE = 128
# (query length, logical page capacity) for the measured C200 paired-prefill paths.
C200_PAIRED_PREFILL_SHAPES = frozenset({(1024, 128), (1024, 512), (4096, 128), (8192, 128)})



def has_c200_topology(device: torch.device) -> bool:
    props = torch.gcu.get_device_properties(device)
    return (
        props.major == 3
        and props.minor == 0
        and props.multi_processor_count == 2
        and getattr(props, "sip_count", None) == 24
    )


__all__ = [
    "SPARSE_BLOCK_SIZE",
    "current_platform",
    "has_c200_topology",
    "has_triton_tle",
    "round_up",
]
