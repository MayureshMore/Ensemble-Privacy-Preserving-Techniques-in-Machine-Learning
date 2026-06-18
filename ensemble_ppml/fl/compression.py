"""Communication efficiency for federated learning (paper Section V.A.2, Eq. 2).

Top-k sparsification keeps only the largest-magnitude entries of a client's
update vector (selective update pruning); everything else is zeroed, so only the
surviving (index, value) pairs need to be transmitted. The **compression ratio**

    rho = size(compressed) / size(original)            (paper Eq. 2)

quantifies the bandwidth saving. Sparsified updates still aggregate correctly via
ordinary summation (and via the HE / MPC secure-aggregation paths), so this
composes with the rest of the framework.
"""
from __future__ import annotations

import numpy as np


def top_k_sparsify(vector: np.ndarray, keep_ratio: float) -> np.ndarray:
    """Return a copy of ``vector`` with all but the top ``keep_ratio`` fraction
    of entries (by absolute value) set to zero."""
    vector = np.asarray(vector, dtype=np.float64)
    n = vector.size
    k = max(1, int(round(keep_ratio * n)))
    if k >= n:
        return vector.copy()
    keep_idx = np.argpartition(np.abs(vector), n - k)[n - k:]
    out = np.zeros_like(vector)
    out[keep_idx] = vector[keep_idx]
    return out


def compress(vector: np.ndarray, method: str = "topk", keep_ratio: float = 0.1) -> np.ndarray:
    if method in (None, "none"):
        return np.asarray(vector, dtype=np.float64).copy()
    if method == "topk":
        return top_k_sparsify(vector, keep_ratio)
    raise ValueError(f"Unknown compression method '{method}'")


def compression_ratio(original: np.ndarray, compressed: np.ndarray) -> float:
    """Paper Eq. 2: stored entries of the compressed update / size of the original.

    A sparsified update only needs its nonzero entries transmitted, so its
    effective size is the nonzero count.
    """
    original = np.asarray(original)
    nnz = int(np.count_nonzero(compressed))
    return nnz / max(original.size, 1)
