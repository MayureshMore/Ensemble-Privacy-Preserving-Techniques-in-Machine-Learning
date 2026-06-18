"""A federated client: local training with plain, DP-SGD, or Laplace paths."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..models import build_model
from ..privacy import dp as dp_mod
from ..utils.params import state_dict_to_vector


class Client:
    def __init__(self, client_id: int, loader: DataLoader, cfg: Dict):
        self.client_id = client_id
        self.loader = loader
        self.cfg = cfg
        self.num_samples = len(loader.dataset)
        self.mechanism = cfg["dp"].get("mechanism", "gaussian")
        # Persistent per-client Gaussian (RDP) accountant so epsilon accumulates.
        self.accountant = (
            dp_mod.new_accountant()
            if cfg["dp"]["enabled"] and self.mechanism == "gaussian"
            else None
        )
        # Cumulative epsilon for the Laplace mechanism (basic composition).
        self._laplace_eps = 0.0
        self.rng = np.random.default_rng(cfg["seed"] + client_id)

    def _new_model(self, global_state: Dict[str, torch.Tensor]) -> nn.Module:
        model = build_model(self.cfg["model"])
        model.load_state_dict(global_state)
        return model

    def _make_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        fl = self.cfg["fl"]
        return torch.optim.SGD(model.parameters(), lr=fl["lr"], momentum=fl["momentum"])

    def train(self, global_state, device, round_idx: int = 1) -> Dict:
        if self.cfg["dp"]["enabled"]:
            if self.mechanism == "laplace":
                return self._train_laplace(global_state, device)
            return self._train_dp(global_state, device, round_idx)
        return self._train_plain(global_state, device)

    def _local_train(self, model: nn.Module, device) -> Tuple[np.ndarray, float]:
        """Plain SGD local training; returns (param_vector, avg_loss)."""
        model = model.to(device)
        model.train()
        optimizer = self._make_optimizer(model)
        criterion = nn.CrossEntropyLoss()
        running, steps = 0.0, 0
        for _ in range(self.cfg["fl"]["local_epochs"]):
            for inputs, labels in self.loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                loss = criterion(model(inputs), labels)
                loss.backward()
                optimizer.step()
                running += loss.item()
                steps += 1
        return state_dict_to_vector(model.state_dict()), running / max(steps, 1)

    def _train_plain(self, global_state, device) -> Dict:
        vector, loss = self._local_train(self._new_model(global_state), device)
        return {"vector": vector, "num_samples": self.num_samples, "train_loss": loss}

    def _effective_noise(self, round_idx: int) -> float:
        """Adaptive DP (paper V.B.2): decay the noise multiplier over rounds."""
        dp_cfg = self.cfg["dp"]
        nm = dp_cfg["noise_multiplier"]
        if dp_cfg.get("adaptive"):
            nm = nm * (dp_cfg.get("noise_decay", 1.0) ** (round_idx - 1))
        return nm

    def _train_dp(self, global_state, device, round_idx: int) -> Dict:
        model = dp_mod.validate_and_fix(self._new_model(global_state)).to(device)
        model.train()
        optimizer = self._make_optimizer(model)
        criterion = nn.CrossEntropyLoss()
        dp_cfg = self.cfg["dp"]

        private_model, private_optimizer, private_loader, engine = dp_mod.make_private(
            model=model,
            optimizer=optimizer,
            data_loader=self.loader,
            noise_multiplier=self._effective_noise(round_idx),
            max_grad_norm=dp_cfg["max_grad_norm"],
        )

        running, steps = 0.0, 0
        for _ in range(self.cfg["fl"]["local_epochs"]):
            for inputs, labels in private_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                private_optimizer.zero_grad()
                loss = criterion(private_model(inputs), labels)
                loss.backward()
                private_optimizer.step()
                running += loss.item()
                steps += 1

        dp_mod.accumulate(self.accountant, engine)
        vector = state_dict_to_vector(dp_mod.clean_state_dict(private_model))
        return {"vector": vector, "num_samples": self.num_samples,
                "train_loss": running / max(steps, 1)}

    def _train_laplace(self, global_state, device) -> Dict:
        """Laplace output-perturbation DP (paper Eq. 3): perturb the update delta."""
        local_vector, loss = self._local_train(self._new_model(global_state), device)
        global_vector = state_dict_to_vector(global_state)
        dp_cfg = self.cfg["dp"]
        noisy_delta = dp_mod.laplace_mechanism(
            local_vector - global_vector,
            sensitivity=dp_cfg["laplace_sensitivity"],
            epsilon=dp_cfg["laplace_epsilon"],
            rng=self.rng,
        )
        self._laplace_eps += dp_cfg["laplace_epsilon"]
        return {"vector": global_vector + noisy_delta,
                "num_samples": self.num_samples, "train_loss": loss}

    def epsilon(self) -> Optional[float]:
        if not self.cfg["dp"]["enabled"]:
            return None
        if self.mechanism == "laplace":
            return self._laplace_eps if self._laplace_eps > 0 else float("inf")
        return dp_mod.get_epsilon(self.accountant, self.cfg["dp"]["target_delta"])
