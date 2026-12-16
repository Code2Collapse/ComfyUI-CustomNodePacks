"""L9.555: one test for "the GPU ran out of memory" across torch versions.

torch.cuda.OutOfMemoryError is what older torch raises; torch 2.14 (gpu96 comfy-test, 2026-12-16) raises
torch.AcceleratorError("CUDA error: out of memory") - a RuntimeError, not an OutOfMemoryError - when another process
holds the card, so an ``except torch.cuda.OutOfMemoryError`` CPU retry never runs there.
"""
from __future__ import annotations

import torch


def is_gpu_oom(exc: BaseException) -> bool:
    """True for torch.cuda.OutOfMemoryError or any RuntimeError whose message says "out of memory"."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
