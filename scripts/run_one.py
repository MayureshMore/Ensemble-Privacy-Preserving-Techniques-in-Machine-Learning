#!/usr/bin/env python
"""Run a single experiment config (handy for debugging one technique).

Example:
    python scripts/run_one.py config/fl_dp_he.yaml --set fl.rounds=5
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ensemble_ppml.experiment import run_experiment
from ensemble_ppml.utils.config import apply_overrides, load_config


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("config", help="path to a YAML config")
    p.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = p.parse_args()

    cfg = apply_overrides(load_config(args.config), args.overrides)
    results = run_experiment(cfg)
    printable = {k: v for k, v in results.items() if k not in {"config", "history"}}
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
