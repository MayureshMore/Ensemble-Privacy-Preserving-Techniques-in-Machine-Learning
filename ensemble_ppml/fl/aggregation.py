"""Secure aggregation strategies for FedAvg.

All strategies compute the sample-weighted average of client parameter vectors
(paper Eq. 1, ``G_new = sum_i w_i * G_i``); they differ only in *how* that sum is
computed and what the aggregator can observe:

- ``plain``  : ordinary weighted mean in the clear.
- ``he``     : CKKS-encrypted; aggregator sees only ciphertexts.
- ``mpc``    : additive secret sharing across parties.
- ``he_mpc`` : updates are secret-shared (MPC), then per-party totals are
               HE-encrypted and homomorphically combined (the full ensemble).
"""
from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..privacy import he as he_mod
from ..privacy import mpc as mpc_mod


def select_method(cfg: Dict) -> str:
    he_on = cfg["he"]["enabled"]
    mpc_on = cfg["mpc"]["enabled"]
    if he_on and mpc_on:
        return "he_mpc"
    if he_on:
        return "he"
    if mpc_on:
        return "mpc"
    return "plain"


def _normalized_weights(sizes: Sequence[int]) -> List[float]:
    total = float(sum(sizes))
    return [s / total for s in sizes]


def aggregate(
    method: str,
    client_vectors: Sequence[np.ndarray],
    client_sizes: Sequence[int],
    context=None,
    num_parties: int = 3,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, float]:
    """Return (aggregated_vector, overhead_seconds)."""
    weights = _normalized_weights(client_sizes)
    rng = rng or np.random.default_rng()

    if method == "plain":
        start = time.perf_counter()
        result = np.zeros_like(client_vectors[0], dtype=np.float64)
        for vec, w in zip(client_vectors, weights):
            result += w * np.asarray(vec, dtype=np.float64)
        return result, time.perf_counter() - start

    if method == "he":
        if context is None:
            raise ValueError("HE aggregation requires a CKKS context")
        return he_mod.secure_aggregate(context, client_vectors, weights)

    if method == "mpc":
        return mpc_mod.secure_aggregate(client_vectors, weights, num_parties, rng)

    if method == "he_mpc":
        if context is None:
            raise ValueError("HE+MPC aggregation requires a CKKS context")
        start = time.perf_counter()
        party_totals = mpc_mod.party_aggregates(client_vectors, weights, num_parties, rng)
        # Each party total is encrypted and homomorphically summed (weight 1.0).
        result, _ = he_mod.secure_aggregate(context, party_totals, [1.0] * num_parties)
        return result, time.perf_counter() - start

    raise ValueError(f"Unknown aggregation method '{method}'")
