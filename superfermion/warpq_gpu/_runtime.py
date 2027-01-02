"""Shared runtime helpers for :mod:`superfermion.warpq_gpu`.

PyTorch is imported lazily inside these helpers so that importing the
subpackage (and its CPU-side encoding/validation code) never requires torch.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = ["import_torch", "require_cuda", "resolve_device", "require_int", "require_real"]


def import_torch() -> Any:
    """Import and return ``torch``, raising a helpful error when missing."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "superfermion.warpq_gpu needs PyTorch with CUDA support (torch>=2.0); "
            "PyTorch is not installed. Install a CUDA build of torch or use a GPU "
            "runtime such as Google Colab."
        ) from exc
    return torch


def require_cuda() -> Any:
    """Return ``torch`` after verifying that a CUDA device is visible."""
    torch = import_torch()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "superfermion.warpq_gpu requires a CUDA device; torch.cuda.is_available() "
            "is False. The WarpQ kernels are CUDA-only single-precision code and do "
            "not run on CPU."
        )
    return torch


def resolve_device(device: Any = None) -> Any:
    """Resolve a CUDA device (defaults to the current CUDA device)."""
    torch = require_cuda()
    if device is None:
        return torch.device("cuda", torch.cuda.current_device())
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"device must be a CUDA device, got {dev}")
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def require_int(value: object, name: str) -> int:
    """Validate that ``value`` is an integer (bools rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    return int(value)


def require_real(value: object, name: str) -> float:
    """Validate that ``value`` is a finite real number (bools rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result!r}")
    return result
