"""Device resolution.

DP training via Opacus uses per-sample-gradient hooks that are most reliable on
CPU/CUDA; some ops are unsupported on Apple MPS. When DP is enabled we therefore
prefer CPU unless CUDA is present. Non-DP runs may use MPS for speed.
"""
from __future__ import annotations

import torch


def resolve_device(requested: str = "auto", dp_enabled: bool = False) -> torch.device:
    if requested not in {"auto", "cpu", "mps", "cuda"}:
        raise ValueError(f"Unknown device '{requested}'")

    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        return torch.device("cuda")
    if requested == "mps":
        return torch.device("mps")

    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    if dp_enabled:
        # Avoid MPS for DP-SGD; per-sample gradient ops can be unsupported.
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
