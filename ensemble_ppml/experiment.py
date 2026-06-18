"""Run a single experiment configuration end-to-end."""
from __future__ import annotations

from typing import Dict

from .data.datasets import (
    load_dataset,
    make_client_loaders,
    make_test_loader,
    partition_indices,
)
from .fl.client import Client
from .fl.server import Server
from .utils.device import resolve_device
from .utils.logging import get_logger
from .utils.seed import set_seed


def run_experiment(cfg: Dict) -> Dict:
    logger = get_logger()
    set_seed(cfg["seed"])
    device = resolve_device(cfg["device"], dp_enabled=cfg["dp"]["enabled"])
    logger.info("Config '%s' | method=%s | device=%s", cfg["name"],
                "+".join(k for k in ("dp", "he", "mpc") if cfg[k]["enabled"]) or "fl-only",
                device)

    data_cfg = cfg["data"]
    train_set, test_set = load_dataset(data_cfg)

    client_indices = partition_indices(
        train_set,
        num_clients=data_cfg["num_clients"],
        partition=data_cfg["partition"],
        alpha=data_cfg["dirichlet_alpha"],
        seed=cfg["seed"],
        subset_per_client=data_cfg["subset_per_client"],
    )
    client_loaders = make_client_loaders(
        train_set, client_indices, batch_size=cfg["fl"]["batch_size"], generator_seed=cfg["seed"]
    )
    test_loader = make_test_loader(test_set)

    clients = [Client(i, loader, cfg) for i, loader in enumerate(client_loaders)]
    server = Server(cfg, clients, test_loader, device)
    results = server.run()

    fm = results["final_metrics"]
    logger.info(
        "Config '%s' DONE | acc=%.3f f1=%.3f epsilon=%s avg_agg=%.3fs",
        cfg["name"], fm["accuracy"], fm["f1"],
        f"{results['epsilon']:.3f}" if results["epsilon"] is not None else "n/a",
        results["avg_overhead_s"],
    )
    return results
