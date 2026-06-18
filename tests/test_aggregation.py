import numpy as np

from ensemble_ppml.fl.aggregation import aggregate, select_method
from ensemble_ppml.privacy import he


def _cfg(he_on, mpc_on):
    return {"he": {"enabled": he_on}, "mpc": {"enabled": mpc_on}}


def test_select_method():
    assert select_method(_cfg(False, False)) == "plain"
    assert select_method(_cfg(True, False)) == "he"
    assert select_method(_cfg(False, True)) == "mpc"
    assert select_method(_cfg(True, True)) == "he_mpc"


def test_all_methods_agree_with_plain_weighted_mean():
    rng = np.random.default_rng(0)
    vecs = [rng.normal(size=200) for _ in range(3)]
    sizes = [100, 200, 300]
    ctx = he.create_context()

    plain, _ = aggregate("plain", vecs, sizes)
    mpc_res, _ = aggregate("mpc", vecs, sizes, num_parties=3, rng=rng)
    he_res, _ = aggregate("he", vecs, sizes, context=ctx)
    he_mpc_res, _ = aggregate("he_mpc", vecs, sizes, context=ctx, num_parties=3, rng=rng)

    # Plain FedAvg should be the exact sample-weighted mean.
    weights = np.array(sizes) / sum(sizes)
    expected = sum(w * v for w, v in zip(weights, vecs))
    assert np.allclose(plain, expected, atol=1e-9)

    assert np.allclose(mpc_res, plain, atol=1e-9)      # MPC is exact
    assert np.allclose(he_res, plain, atol=1e-2)       # HE is approximate
    assert np.allclose(he_mpc_res, plain, atol=1e-2)   # HE+MPC is approximate
