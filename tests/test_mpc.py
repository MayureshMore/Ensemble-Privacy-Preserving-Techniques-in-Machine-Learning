import numpy as np

from ensemble_ppml.privacy import mpc


def test_split_shares_reconstructs_exactly():
    rng = np.random.default_rng(0)
    vec = rng.normal(size=257)
    shares = mpc.split_shares(vec, num_parties=4, rng=rng)
    assert len(shares) == 4
    assert np.allclose(mpc.reconstruct(shares), vec, atol=1e-9)


def test_individual_shares_hide_the_value():
    rng = np.random.default_rng(1)
    vec = np.arange(10, dtype=float)
    shares = mpc.split_shares(vec, num_parties=3, rng=rng)
    # No single share should equal the secret.
    assert not any(np.allclose(s, vec) for s in shares)


def test_secure_aggregate_matches_weighted_sum():
    rng = np.random.default_rng(2)
    vecs = [rng.normal(size=100) for _ in range(5)]
    weights = [0.1, 0.2, 0.3, 0.25, 0.15]
    expected = sum(w * v for w, v in zip(weights, vecs))
    result, elapsed = mpc.secure_aggregate(vecs, weights, num_parties=3, rng=rng)
    assert np.allclose(result, expected, atol=1e-9)
    assert elapsed >= 0.0


def test_party_aggregates_sum_to_weighted_sum():
    rng = np.random.default_rng(3)
    vecs = [rng.normal(size=64) for _ in range(4)]
    weights = [0.25, 0.25, 0.25, 0.25]
    totals = mpc.party_aggregates(vecs, weights, num_parties=3, rng=rng)
    assert len(totals) == 3
    expected = sum(w * v for w, v in zip(weights, vecs))
    assert np.allclose(mpc.reconstruct(totals), expected, atol=1e-9)
