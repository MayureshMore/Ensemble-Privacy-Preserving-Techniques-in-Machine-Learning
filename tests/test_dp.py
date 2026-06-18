import copy

import torch
from torch.utils.data import DataLoader, TensorDataset

from ensemble_ppml.fl.client import Client
from ensemble_ppml.models import build_model
from ensemble_ppml.utils.config import DEFAULTS


def _tiny_loader(n=128, batch=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, 32, 32, generator=g)
    y = torch.randint(0, 10, (n,), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=batch, shuffle=True)


def _dp_cfg(noise):
    cfg = copy.deepcopy(DEFAULTS)
    cfg["dp"]["enabled"] = True
    cfg["dp"]["noise_multiplier"] = noise
    cfg["fl"]["local_epochs"] = 1
    cfg["fl"]["batch_size"] = 32
    return cfg


def _run_round(noise):
    cfg = _dp_cfg(noise)
    client = Client(0, _tiny_loader(), cfg)
    global_state = build_model(cfg["model"]).state_dict()
    res = client.train(global_state, torch.device("cpu"))
    return res, client.epsilon()


def test_dp_training_produces_finite_positive_epsilon():
    res, eps = _run_round(0.8)
    assert res["vector"].size > 0
    assert eps is not None
    assert eps > 0 and eps != float("inf")


def test_higher_noise_gives_smaller_epsilon():
    _, eps_low_noise = _run_round(0.6)
    _, eps_high_noise = _run_round(1.5)
    # More noise -> stronger privacy -> smaller epsilon.
    assert eps_high_noise < eps_low_noise
