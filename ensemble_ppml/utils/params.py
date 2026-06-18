"""Flatten / unflatten model parameters to and from a single 1-D vector.

Aggregation (plain FedAvg, HE, MPC) all operate on a flat float64 vector, so we
need a stable, order-preserving conversion between a model ``state_dict`` and a
numpy vector.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Tuple

import numpy as np
import torch


def param_template(state_dict: "OrderedDict[str, torch.Tensor]") -> List[Tuple[str, torch.Size]]:
    """Return the (name, shape) layout used to reconstruct a state_dict."""
    return [(name, tensor.shape) for name, tensor in state_dict.items()]


def state_dict_to_vector(state_dict: Dict[str, torch.Tensor]) -> np.ndarray:
    """Concatenate all tensors (in insertion order) into one float64 vector."""
    chunks = [t.detach().cpu().reshape(-1).to(torch.float64).numpy() for t in state_dict.values()]
    if not chunks:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(chunks)


def vector_to_state_dict(
    vector: np.ndarray,
    template: List[Tuple[str, torch.Size]],
) -> "OrderedDict[str, torch.Tensor]":
    """Inverse of :func:`state_dict_to_vector` given a layout template."""
    out: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    offset = 0
    for name, shape in template:
        numel = int(np.prod(shape)) if len(shape) > 0 else 1
        slice_ = vector[offset : offset + numel]
        out[name] = torch.tensor(slice_, dtype=torch.float32).reshape(shape)
        offset += numel
    if offset != vector.size:
        raise ValueError(f"Template covers {offset} values but vector has {vector.size}")
    return out
