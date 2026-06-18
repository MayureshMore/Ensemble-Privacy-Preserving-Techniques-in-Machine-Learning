#!/usr/bin/env python
"""Run all (or a subset of) experiment configs and write tables + figures.

Examples
--------
    python scripts/run_all.py                 # all 5 configs, full schedule
    python scripts/run_all.py --quick         # fast smoke schedule
    python scripts/run_all.py --configs basic_fl fl_dp_low
    python scripts/run_all.py --rounds 10 --num-clients 6
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# Allow running as a plain script (python scripts/run_all.py).
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ensemble_ppml.eval.plots import save_figures
from ensemble_ppml.eval.tables import epsilon_table, metrics_table, save_tables
from ensemble_ppml.experiment import run_experiment
from ensemble_ppml.utils.config import apply_overrides, load_config
from ensemble_ppml.utils.logging import get_logger

ALL_CONFIGS = ["basic_fl", "fl_dp_low", "fl_dp_high", "fl_dp_he", "full_ensemble"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the ensemble PPML experiments.")
    p.add_argument("--configs", nargs="+", default=ALL_CONFIGS,
                   help="config names (without .yaml) under config/")
    p.add_argument("--config-dir", default="config")
    p.add_argument("--output-dir", default="results")
    p.add_argument("--quick", action="store_true",
                   help="fast schedule: few rounds, few clients, small shards")
    p.add_argument("--rounds", type=int, default=None, help="override fl.rounds")
    p.add_argument("--num-clients", type=int, default=None, help="override data.num_clients")
    p.add_argument("--set", nargs="*", default=[], dest="overrides",
                   help="extra dotted overrides, e.g. fl.lr=0.1")
    return p.parse_args()


def build_overrides(args: argparse.Namespace) -> list[str]:
    overrides = list(args.overrides)
    if args.quick:
        overrides += ["fl.rounds=3", "data.num_clients=4",
                      "data.subset_per_client=512", "fl.fraction=1.0"]
    if args.rounds is not None:
        overrides.append(f"fl.rounds={args.rounds}")
    if args.num_clients is not None:
        overrides.append(f"data.num_clients={args.num_clients}")
    return overrides


def main() -> None:
    args = parse_args()
    logger = get_logger()
    overrides = build_overrides(args)

    results = []
    for name in args.configs:
        path = os.path.join(args.config_dir, f"{name}.yaml")
        cfg = apply_overrides(load_config(path), overrides)
        results.append(run_experiment(cfg))

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "results.json"), "w") as fh:
        json.dump([{k: v for k, v in r.items() if k != "config"} for r in results], fh, indent=2)

    table_paths = save_tables(results, args.output_dir)
    figure_paths = save_figures(results, args.output_dir)

    logger.info("\n===== Epsilon table (Table I) =====\n%s",
                epsilon_table(results).to_string(index=False))
    logger.info("\n===== Metrics table (Table II) =====\n%s",
                metrics_table(results).to_string(index=False))
    logger.info("Wrote: %s", ", ".join(list(table_paths.values()) + list(figure_paths.values())))


if __name__ == "__main__":
    main()
