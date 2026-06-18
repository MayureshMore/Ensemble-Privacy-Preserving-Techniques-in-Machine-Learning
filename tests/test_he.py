import numpy as np

from ensemble_ppml.privacy import he


def test_encrypt_decrypt_roundtrip():
    ctx = he.create_context(poly_modulus_degree=8192, scale_bits=40)
    vec = np.random.default_rng(0).normal(size=5000)  # > one chunk (4096 slots)
    enc = he.encrypt_vector(ctx, vec)
    back = he.decrypt_vector(enc)
    assert back.shape == vec.shape
    assert np.allclose(back, vec, atol=1e-2)


def test_secure_aggregate_matches_plaintext_weighted_sum():
    ctx = he.create_context(poly_modulus_degree=8192, scale_bits=40)
    rng = np.random.default_rng(1)
    vecs = [rng.normal(size=300) for _ in range(4)]
    weights = [0.4, 0.3, 0.2, 0.1]
    expected = sum(w * v for w, v in zip(weights, vecs))
    result, elapsed = he.secure_aggregate(ctx, vecs, weights)
    # CKKS is approximate -> looser tolerance than exact MPC.
    assert np.allclose(result, expected, atol=1e-2)
    assert elapsed >= 0.0
