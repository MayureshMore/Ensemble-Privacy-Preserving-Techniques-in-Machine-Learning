import copy

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from ensemble_ppml.fl.client import Client
from ensemble_ppml.models import build_model
from ensemble_ppml.privacy.dp import laplace_mechanism, laplace_pdf, laplace_scale
from ensemble_ppml.utils.config import DEFAULTS


def test_laplace_scale():
    assert laplace_scale(2.0, 0.5) == 4.0


def test_laplace_pdf_integrates_to_one():
    xs = np.linspace(-60, 60, 240001)
    integral = np.trapz(laplace_pdf(xs, lam=2.0), xs)
    assert abs(integral - 1.0) < 1e-3


def test_laplace_mechanism_clips_l1_then_adds_tiny_noise():
    rng = np.random.default_rng(0)
    v = np.array([10.0, -10.0, 5.0])          # L1 = 25 -> clipped to 1.0
    out = laplace_mechanism(v, sensitivity=1.0, epsilon=1e6, rng=rng)  # negligible noise
    assert abs(np.abs(out).sum() - 1.0) < 1e-2


def test_client_laplace_path_runs_and_accumulates_epsilon():
    cfg = copy.deepcopy(DEFAULTS)
    cfg["dp"]["enabled"] = True
    cfg["dp"]["mechanism"] = "laplace"
    cfg["dp"]["laplace_epsilon"] = 0.5
    cfg["fl"]["local_epochs"] = 1
    cfg["fl"]["batch_size"] = 32

    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 3, 32, 32, generator=g)
    y = torch.randint(0, 10, (64,), generator=g)
    loader = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True)

    client = Client(0, loader, cfg)
    global_state = build_model(cfg["model"]).state_dict()
    res = client.train(global_state, torch.device("cpu"), round_idx=1)

    assert res["vector"].size > 0
    assert abs(client.epsilon() - 0.5) < 1e-9      # one round of basic composition
