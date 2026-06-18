"""Homomorphic-encrypted secure aggregation with TenSEAL (CKKS).

The aggregator only ever sees ciphertexts: each contributor encrypts its update,
the server homomorphically computes the weighted sum, and only the final aggregate
is decrypted. CKKS is approximate, so results match plaintext only up to a small
numerical tolerance.

Simulation note: a single context holds the secret key so the same process can
both encrypt and decrypt. In a real deployment the aggregator would hold only the
public/relin keys and a separate key holder would decrypt the aggregate.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import tenseal as ts


@dataclass
class HEContext:
    """Wraps a TenSEAL CKKS context together with its slot capacity.

    TenSEAL's ``Context`` does not expose the poly modulus degree back to Python,
    so we track the slot count (poly_modulus_degree // 2) ourselves for chunking.
    """
    context: ts.Context
    slots: int


def create_context(poly_modulus_degree: int = 8192, scale_bits: int = 40) -> HEContext:
    """Create a CKKS context configured for additions and a single plain multiply."""
    coeff_mod_bit_sizes = [60, scale_bits, scale_bits, 60]
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=poly_modulus_degree,
        coeff_mod_bit_sizes=coeff_mod_bit_sizes,
    )
    context.global_scale = 2 ** scale_bits
    context.generate_galois_keys()
    return HEContext(context=context, slots=poly_modulus_degree // 2)


def _chunk(vector: np.ndarray, slots: int) -> List[np.ndarray]:
    return [vector[i : i + slots] for i in range(0, len(vector), slots)]


@dataclass
class EncryptedVector:
    chunks: List[ts.CKKSVector]
    length: int


def encrypt_vector(he_ctx: HEContext, vector: np.ndarray) -> EncryptedVector:
    enc_chunks = [
        ts.ckks_vector(he_ctx.context, chunk.tolist())
        for chunk in _chunk(vector, he_ctx.slots)
    ]
    return EncryptedVector(chunks=enc_chunks, length=len(vector))


def decrypt_vector(enc: EncryptedVector) -> np.ndarray:
    parts = [np.asarray(chunk.decrypt(), dtype=np.float64) for chunk in enc.chunks]
    flat = np.concatenate(parts) if parts else np.zeros(0)
    return flat[: enc.length]


def secure_aggregate(
    context: ts.Context,
    vectors: Sequence[np.ndarray],
    weights: Sequence[float],
) -> tuple[np.ndarray, float]:
    """Return (weighted_sum, elapsed_seconds) computed homomorphically.

    Each input vector is encrypted, scaled by its plaintext weight, and summed in
    ciphertext space; only the aggregate is decrypted.
    """
    if len(vectors) != len(weights):
        raise ValueError("vectors and weights must have equal length")
    if not vectors:
        raise ValueError("need at least one vector to aggregate")

    length = len(vectors[0])
    for v in vectors:
        if len(v) != length:
            raise ValueError("all vectors must share the same length")

    start = time.perf_counter()
    accumulator: EncryptedVector | None = None
    for vector, weight in zip(vectors, weights):
        enc = encrypt_vector(context, np.asarray(vector, dtype=np.float64))
        scaled = [chunk * float(weight) for chunk in enc.chunks]
        if accumulator is None:
            accumulator = EncryptedVector(chunks=scaled, length=length)
        else:
            accumulator.chunks = [a + b for a, b in zip(accumulator.chunks, scaled)]

    result = decrypt_vector(accumulator)  # type: ignore[arg-type]
    elapsed = time.perf_counter() - start
    return result, elapsed
