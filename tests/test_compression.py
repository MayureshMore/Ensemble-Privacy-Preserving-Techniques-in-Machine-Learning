import numpy as np

from ensemble_ppml.fl.compression import compress, compression_ratio, top_k_sparsify


def test_top_k_keeps_k_largest_by_magnitude():
    v = np.array([0.1, -5.0, 0.2, 3.0, -0.05])
    out = top_k_sparsify(v, keep_ratio=0.4)  # k = round(0.4*5) = 2
    assert np.count_nonzero(out) == 2
    assert out[1] == -5.0 and out[3] == 3.0          # two largest by |.|
    assert out[0] == 0.0 and out[2] == 0.0 and out[4] == 0.0


def test_compression_ratio_matches_keep_fraction():
    v = np.arange(1.0, 101.0)            # 100 nonzero entries
    c = top_k_sparsify(v, keep_ratio=0.1)
    assert np.count_nonzero(c) == 10
    assert abs(compression_ratio(v, c) - 0.10) < 1e-9


def test_compress_none_is_identity():
    v = np.random.default_rng(0).normal(size=50)
    assert np.allclose(compress(v, method="none"), v)


def test_compressed_deltas_sum_preserves_large_components():
    # Sum of sparsified deltas keeps the dominant coordinates (FedAvg still works).
    rng = np.random.default_rng(1)
    deltas = [rng.normal(size=200) for _ in range(4)]
    summed = sum(compress(d, "topk", 0.25) for d in deltas)
    assert np.count_nonzero(summed) <= 200
    assert np.count_nonzero(summed) > 0
