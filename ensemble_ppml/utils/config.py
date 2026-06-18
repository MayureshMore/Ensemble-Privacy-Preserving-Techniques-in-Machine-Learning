"""Configuration loading and merging.

A YAML config is deep-merged over ``DEFAULTS`` so every config file only needs to
specify what it changes. ``apply_overrides`` applies dotted CLI overrides such as
``fl.rounds=5``.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, Iterable

import yaml

DEFAULTS: Dict[str, Any] = {
    "name": "experiment",
    "description": "",
    "seed": 42,
    "data": {
        "dataset": "cifar10",
        "root": "./data",
        "num_clients": 10,
        "partition": "iid",
        "dirichlet_alpha": 0.5,
        "subset_per_client": None,
    },
    "fl": {
        "rounds": 30,
        "fraction": 1.0,
        "local_epochs": 1,
        "batch_size": 64,
        "lr": 0.05,
        "momentum": 0.9,
        # Communication efficiency (paper Eq. 2): top-k update sparsification.
        "compression": {"enabled": False, "method": "topk", "keep_ratio": 0.1},
        # Asynchronous updates (paper Algorithm 3): FedAsync staleness-weighted mixing.
        "async_updates": False,
        "async_alpha": 0.6,
        "async_staleness_max": 4,
    },
    "model": {"name": "cnn", "num_classes": 10},
    "dp": {
        "enabled": False,
        # "gaussian" -> Opacus DP-SGD (rigorous, RDP-accounted);
        # "laplace"  -> Laplace output-perturbation mechanism (paper Eq. 3).
        "mechanism": "gaussian",
        "noise_multiplier": 1.0,
        "max_grad_norm": 1.0,
        "target_delta": 1e-5,
        # Adaptive DP (paper V.B.2): scale noise by noise_decay**(round-1).
        "adaptive": False,
        "noise_decay": 1.0,
        # Privacy budget management (paper Algorithm 4): stop a client once its
        # measured epsilon reaches this budget (null = unbounded).
        "epsilon_budget": None,
        # Laplace mechanism parameters (used when mechanism == "laplace").
        "laplace_sensitivity": 1.0,
        "laplace_epsilon": 1.0,
    },
    "he": {"enabled": False, "poly_modulus_degree": 8192, "scale_bits": 40},
    "mpc": {"enabled": False, "num_parties": 3},
    "device": "auto",
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML config file merged over the defaults."""
    with open(path, "r") as fh:
        user_cfg = yaml.safe_load(fh) or {}
    return _deep_merge(DEFAULTS, user_cfg)


def _coerce(value: str) -> Any:
    """Best-effort string -> python literal coercion for CLI overrides."""
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none"}:
        return None
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    return value


def apply_overrides(cfg: Dict[str, Any], overrides: Iterable[str]) -> Dict[str, Any]:
    """Apply ``a.b.c=value`` style overrides in place and return the config."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override '{item}' is not of the form key.path=value")
        dotted, raw = item.split("=", 1)
        keys = dotted.split(".")
        node = cfg
        for key in keys[:-1]:
            node = node.setdefault(key, {})
            if not isinstance(node, dict):
                raise ValueError(f"Cannot descend into '{dotted}': '{key}' is not a mapping")
        node[keys[-1]] = _coerce(raw)
    return cfg
