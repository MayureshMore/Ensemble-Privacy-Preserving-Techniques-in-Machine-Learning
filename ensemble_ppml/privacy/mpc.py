"""Multi-party computation via additive secret sharing.

Each contributor splits its (weight-scaled) update into ``num_parties`` additive
shares that sum back to the update but are individually uniform random. Each party
sums the shares it receives across all contributors; summing the party totals
yields the aggregate without any single party ever seeing an individual update.

This is an exact arithmetic scheme (no approximation, unlike CKKS).
"""
from __future__ import annotations

import time
from typing import List, Sequence

import numpy as np


def split_shares(vector: np.ndarray, num_parties: int, rng: np.random.Generator) -> List[np.ndarray]:
    """Split ``vector`` into ``num_parties`` additive shares summing to it."""
    if num_parties < 2:
        raise ValueError("num_parties must be >= 2 for secret sharing")
    vector = np.asarray(vector, dtype=np.float64)
    scale = float(np.abs(vector).max()) + 1.0
    shares = [rng.uniform(-scale, scale, size=vector.shape) for _ in range(num_parties - 1)]
    shares.append(vector - np.sum(shares, axis=0))
    return shares


def reconstruct(shares: Sequence[np.ndarray]) -> np.ndarray:
    return np.sum(shares, axis=0)


def party_aggregates(
    vectors: Sequence[np.ndarray],
    weights: Sequence[float],
    num_parties: int,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """Return per-party aggregated shares (length == num_parties).

    Summing the returned vectors equals ``sum_i weights[i] * vectors[i]``. Useful
    for layering: each party total can then be encrypted (HE) before combination.
    """
    length = len(vectors[0])
    totals = [np.zeros(length, dtype=np.float64) for _ in range(num_parties)]
    for vector, weight in zip(vectors, weights):
        scaled = float(weight) * np.asarray(vector, dtype=np.float64)
        for party_id, share in enumerate(split_shares(scaled, num_parties, rng)):
            totals[party_id] += share
    return totals


def secure_aggregate(
    vectors: Sequence[np.ndarray],
    weights: Sequence[float],
    num_parties: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Return (weighted_sum, elapsed_seconds) via additive secret sharing."""
    if len(vectors) != len(weights):
        raise ValueError("vectors and weights must have equal length")
    if not vectors:
        raise ValueError("need at least one vector to aggregate")

    start = time.perf_counter()
    totals = party_aggregates(vectors, weights, num_parties, rng)
    result = reconstruct(totals)
    elapsed = time.perf_counter() - start
    return result, elapsed
