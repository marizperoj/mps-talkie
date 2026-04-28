"""Apple MPS runtime helpers."""

from __future__ import annotations

import torch


MPS_DTYPE = torch.bfloat16


def require_mps() -> torch.device:
    mps = getattr(torch.backends, "mps", None)
    if mps is None or not mps.is_built():
        raise RuntimeError("MPS is required, but this PyTorch build has no MPS backend.")
    if not mps.is_available():
        raise RuntimeError(
            "MPS is required, but torch.backends.mps.is_available() is false."
        )
    return torch.device("mps")


def empty_cache() -> None:
    if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
