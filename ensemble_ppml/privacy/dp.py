"""Differential privacy via Opacus (DP-SGD).

Each client trains locally with per-sample gradient clipping and Gaussian noise.
Because the global model is reloaded into each client every round, we cannot keep
one long-lived Opacus engine; instead each client owns a persistent
``RDPAccountant`` and we extend it with the per-round accounting history. The final
(ε, δ) for a client is then read from that accumulated accountant — a real,
measured privacy guarantee rather than a hand-set number.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant
from opacus.validators import ModuleValidator


# --------------------------------------------------------------------------- #
# Laplace mechanism (paper Eq. 3)
#
# As an alternative to Gaussian DP-SGD, the paper notes noise may follow a
# Laplace distribution.  These helpers implement the classic epsilon-DP Laplace
# *output-perturbation* mechanism: clip an update to L1 sensitivity, then add
# Laplace(0, sensitivity/epsilon) noise.  Eq. 3 itself is the Laplace pdf,
# f(x|lambda) = (1/2 lambda) exp(-|x|/lambda).
# --------------------------------------------------------------------------- #
def laplace_scale(sensitivity: float, epsilon: float) -> float:
    """Lambda for the Laplace mechanism: lambda = sensitivity / epsilon."""
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")
    return sensitivity / epsilon


def laplace_pdf(x: np.ndarray, lam: float) -> np.ndarray:
    """Paper Eq. 3: f(x|lambda) = 1/(2 lambda) * exp(-|x|/lambda)."""
    x = np.asarray(x, dtype=np.float64)
    return np.exp(-np.abs(x) / lam) / (2.0 * lam)


def laplace_mechanism(
    vector: np.ndarray,
    sensitivity: float,
    epsilon: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return ``vector`` L1-clipped to ``sensitivity`` plus Laplace(0, lambda) noise.

    Clipping bounds the L1 sensitivity so the added Laplace noise provides a clean
    epsilon-DP guarantee for this release.
    """
    vector = np.asarray(vector, dtype=np.float64)
    l1 = float(np.abs(vector).sum())
    if l1 > sensitivity and l1 > 0:
        vector = vector * (sensitivity / l1)
    lam = laplace_scale(sensitivity, epsilon)
    return vector + rng.laplace(0.0, lam, size=vector.shape)


def validate_and_fix(model: nn.Module) -> nn.Module:
    """Ensure the model is DP-compatible (e.g. no BatchNorm)."""
    if ModuleValidator.is_valid(model):
        return model
    return ModuleValidator.fix(model)


def make_private(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    data_loader,
    noise_multiplier: float,
    max_grad_norm: float,
):
    """Wrap a single round of local training with a fresh PrivacyEngine.

    Returns (private_model, private_optimizer, private_loader, engine). The engine's
    accountant records only this round's steps; the caller folds that history into a
    persistent per-client accountant via :func:`accumulate`.
    """
    engine = PrivacyEngine(accountant="rdp")
    private_model, private_optimizer, private_loader = engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=data_loader,
        noise_multiplier=noise_multiplier,
        max_grad_norm=max_grad_norm,
        poisson_sampling=True,
    )
    return private_model, private_optimizer, private_loader, engine


def accumulate(persistent: RDPAccountant, engine: PrivacyEngine) -> None:
    """Fold one round's accounting history into the persistent accountant."""
    persistent.history.extend(engine.accountant.history)


def get_epsilon(accountant: RDPAccountant, delta: float) -> float:
    """Read the cumulative epsilon for the given delta."""
    if not accountant.history:
        return float("inf")
    return float(accountant.get_epsilon(delta=delta))


def clean_state_dict(private_model: nn.Module) -> "dict":
    """Strip Opacus' GradSampleModule wrapping to recover the bare state_dict."""
    inner = getattr(private_model, "_module", private_model)
    return inner.state_dict()


def new_accountant() -> RDPAccountant:
    return RDPAccountant()
