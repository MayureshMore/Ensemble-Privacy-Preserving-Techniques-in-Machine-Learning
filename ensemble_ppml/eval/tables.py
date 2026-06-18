"""Build the paper's result tables from a list of experiment results."""
from __future__ import annotations

import os
from typing import Dict, List

import pandas as pd


def _eps_str(epsilon) -> str:
    if epsilon is None:
        return "n/a (no DP)"
    if epsilon == float("inf"):
        return "inf"
    return f"{epsilon:.3f}"


def epsilon_table(results: List[Dict]) -> pd.DataFrame:
    """Table I — measured epsilon and accuracy per configuration."""
    rows = []
    for r in results:
        rows.append({
            "Configuration": r["name"],
            "Epsilon": _eps_str(r["epsilon"]),
            "Accuracy": round(r["final_metrics"]["accuracy"], 4),
            "Description": r["config"].get("description", "").strip().splitlines()[0]
            if r["config"].get("description") else "",
        })
    return pd.DataFrame(rows)


def metrics_table(results: List[Dict]) -> pd.DataFrame:
    """Table II — precision / recall / F1 / accuracy per configuration."""
    rows = []
    for r in results:
        fm = r["final_metrics"]
        rows.append({
            "Configuration": r["name"],
            "Precision": round(fm["precision"], 4),
            "Recall": round(fm["recall"], 4),
            "F1-Score": round(fm["f1"], 4),
            "Accuracy": round(fm["accuracy"], 4),
            "Avg agg overhead (s)": round(r["avg_overhead_s"], 4),
        })
    return pd.DataFrame(rows)


def save_tables(results: List[Dict], out_dir: str) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    eps_path = os.path.join(out_dir, "epsilon_table.csv")
    met_path = os.path.join(out_dir, "metrics_table.csv")
    epsilon_table(results).to_csv(eps_path, index=False)
    metrics_table(results).to_csv(met_path, index=False)
    return {"epsilon_table": eps_path, "metrics_table": met_path}
