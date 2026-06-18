"""Integration smoke tests for the FL optimization techniques (compression,
asynchronous updates, adaptive DP) wired through the Server."""
import copy

import torch
from torch.utils.data import DataLoader, TensorDataset

from ensemble_ppml.fl.client import Client
from ensemble_ppml.fl.server import Server
from ensemble_ppml.utils.config import DEFAULTS


def _loaders(n_clients=3, n=64, batch=32):
    g = torch.Generator().manual_seed(0)
    loaders = []
    for _ in range(n_clients):
        x = torch.randn(n, 3, 32, 32, generator=g)
        y = torch.randint(0, 10, (n,), generator=g)
        loaders.append(DataLoader(TensorDataset(x, y), batch_size=batch, shuffle=True))
    tx = torch.randn(50, 3, 32, 32, generator=g)
    ty = torch.randint(0, 10, (50,), generator=g)
    return loaders, DataLoader(TensorDataset(tx, ty), batch_size=50)


def _base_cfg():
    cfg = copy.deepcopy(DEFAULTS)
    cfg["fl"]["rounds"] = 2
    cfg["fl"]["local_epochs"] = 1
    cfg["fl"]["batch_size"] = 32
    cfg["data"]["num_clients"] = 3
    return cfg


def _run(cfg):
    loaders, test = _loaders(cfg["data"]["num_clients"])
    clients = [Client(i, ldr, cfg) for i, ldr in enumerate(loaders)]
    return Server(cfg, clients, test, torch.device("cpu")).run()


def test_server_compression_runs_and_reports_low_ratio():
    cfg = _base_cfg()
    cfg["fl"]["compression"] = {"enabled": True, "method": "topk", "keep_ratio": 0.1}
    res = _run(cfg)
    assert len(res["history"]) == 2
    assert res["avg_compression_ratio"] < 0.5      # most of the update was pruned


def test_server_async_runs():
    cfg = _base_cfg()
    cfg["fl"]["async_updates"] = True
    res = _run(cfg)
    assert len(res["history"]) == 2
    assert 0.0 <= res["final_metrics"]["accuracy"] <= 1.0
