"""The federated server: orchestrates rounds, secure aggregation, and evaluation.

Beyond plain synchronous FedAvg the server also supports the paper's optimization
techniques (all config-gated, off by default):

* communication-efficient **compression** of client updates (Eq. 2),
* **asynchronous** staleness-weighted updates (Algorithm 3, FedAsync style),
* **privacy-budget** enforcement that drops clients once their measured epsilon
  reaches the budget (Algorithm 4).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from ..eval.metrics import evaluate
from ..models import build_model
from ..privacy import he as he_mod
from ..privacy.budget import within_budget
from ..utils.logging import get_logger
from ..utils.params import param_template, state_dict_to_vector, vector_to_state_dict
from .aggregation import aggregate, select_method
from .client import Client
from .compression import compress, compression_ratio


class Server:
    def __init__(self, cfg: Dict, clients: List[Client], test_loader, device: torch.device):
        self.cfg = cfg
        self.clients = clients
        self.test_loader = test_loader
        self.device = device
        self.logger = get_logger()
        self.rng = np.random.default_rng(cfg["seed"])

        self.global_model = build_model(cfg["model"])
        self.template = param_template(self.global_model.state_dict())
        self.method = select_method(cfg)
        self.num_parties = cfg["mpc"]["num_parties"]

        fl = cfg["fl"]
        self.compression_cfg = fl.get("compression", {"enabled": False})
        self.use_compression = self.compression_cfg.get("enabled", False)
        self.use_async = fl.get("async_updates", False)
        self.epsilon_budget = cfg["dp"].get("epsilon_budget")

        self.context = None
        if self.method in {"he", "he_mpc"}:
            self.context = he_mod.create_context(
                poly_modulus_degree=cfg["he"]["poly_modulus_degree"],
                scale_bits=cfg["he"]["scale_bits"],
            )

    def _select_clients(self, pool: List[Client]) -> List[Client]:
        k = max(1, int(round(self.cfg["fl"]["fraction"] * len(pool))))
        k = min(k, len(pool))
        chosen = self.rng.choice(len(pool), size=k, replace=False)
        return [pool[i] for i in sorted(chosen)]

    def _async_aggregate(self, global_vec, vectors, round_idx):
        """Algorithm 3: FedAsync — mix each update into the global model with a
        staleness-discounted weight, processing clients one at a time."""
        import time
        start = time.perf_counter()
        g = global_vec.copy()
        base_alpha = self.cfg["fl"]["async_alpha"]
        smax = self.cfg["fl"]["async_staleness_max"]
        for vec in vectors:
            staleness = int(self.rng.integers(0, smax + 1))
            alpha = base_alpha / np.sqrt(1.0 + staleness)
            g = (1.0 - alpha) * g + alpha * np.asarray(vec, dtype=np.float64)
        return g, time.perf_counter() - start

    def _aggregate_round(self, global_vec, vectors, sizes, round_idx):
        """Dispatch to the configured aggregation path; returns (vector, overhead, rho)."""
        if self.use_async:
            agg_vector, overhead = self._async_aggregate(global_vec, vectors, round_idx)
            return agg_vector, overhead, 1.0
        if self.use_compression:
            deltas = [np.asarray(v, dtype=np.float64) - global_vec for v in vectors]
            method = self.compression_cfg.get("method", "topk")
            ratio = self.compression_cfg.get("keep_ratio", 0.1)
            compressed = [compress(d, method, ratio) for d in deltas]
            rho = float(np.mean([compression_ratio(d, c) for d, c in zip(deltas, compressed)]))
            agg_delta, overhead = aggregate(
                self.method, compressed, sizes,
                context=self.context, num_parties=self.num_parties, rng=self.rng,
            )
            return global_vec + agg_delta, overhead, rho
        agg_vector, overhead = aggregate(
            self.method, vectors, sizes,
            context=self.context, num_parties=self.num_parties, rng=self.rng,
        )
        return agg_vector, overhead, 1.0

    def run(self) -> Dict:
        rounds = self.cfg["fl"]["rounds"]
        history: List[Dict] = []
        total_overhead, total_rho = 0.0, 0.0
        active = list(self.clients)

        for rnd in range(1, rounds + 1):
            if not active:
                self.logger.info("[%s] privacy budget exhausted for all clients; stopping at round %d",
                                  self.cfg["name"], rnd)
                break

            self.global_model.to("cpu")
            global_state = self.global_model.state_dict()
            global_vec = state_dict_to_vector(global_state)

            selected = self._select_clients(active)
            vectors, sizes, losses = [], [], []
            for client in selected:
                res = client.train(global_state, self.device, round_idx=rnd)
                vectors.append(res["vector"])
                sizes.append(res["num_samples"])
                losses.append(res["train_loss"])

            agg_vector, overhead, rho = self._aggregate_round(global_vec, vectors, sizes, rnd)
            total_overhead += overhead
            total_rho += rho
            self.global_model.load_state_dict(vector_to_state_dict(agg_vector, self.template))

            metrics = evaluate(self.global_model, self.test_loader, self.device)

            # Algorithm 4: drop clients whose measured epsilon reaches the budget.
            dropped = 0
            if self.epsilon_budget is not None and self.cfg["dp"]["enabled"]:
                kept = [c for c in active if within_budget(c.epsilon(), self.epsilon_budget)]
                dropped = len(active) - len(kept)
                active = kept

            entry = {
                "round": rnd,
                "train_loss": float(np.mean(losses)),
                "test_loss": metrics["loss"],
                "test_accuracy": metrics["accuracy"],
                "agg_overhead_s": overhead,
                "compression_ratio": rho,
                "active_clients": len(active),
            }
            history.append(entry)
            self.logger.info(
                "[%s] round %2d/%d | train_loss=%.3f test_loss=%.3f acc=%.3f agg=%.3fs%s%s",
                self.cfg["name"], rnd, rounds, entry["train_loss"], entry["test_loss"],
                entry["test_accuracy"], overhead,
                f" rho={rho:.3f}" if self.use_compression else "",
                f" dropped={dropped}" if dropped else "",
            )

        final_metrics = evaluate(self.global_model, self.test_loader, self.device)
        n = max(len(history), 1)
        return {
            "name": self.cfg["name"],
            "method": self.method,
            "history": history,
            "final_metrics": final_metrics,
            "epsilon": self._epsilon(),
            "total_overhead_s": total_overhead,
            "avg_overhead_s": total_overhead / n,
            "avg_compression_ratio": total_rho / n,
            "config": self.cfg,
        }

    def _epsilon(self):
        if not self.cfg["dp"]["enabled"]:
            return None
        eps_values = [e for e in (c.epsilon() for c in self.clients) if e is not None]
        finite = [e for e in eps_values if np.isfinite(e)]
        return float(max(finite)) if finite else float("inf")
