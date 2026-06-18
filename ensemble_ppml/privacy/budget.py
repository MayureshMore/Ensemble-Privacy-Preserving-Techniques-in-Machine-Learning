"""Privacy budget management (paper Algorithm 4).

A client spends privacy every round it participates (a "query"). Once its
cumulative *measured* epsilon reaches the configured budget, it is no longer
allowed to participate — further queries are rejected to uphold the privacy
standard. This turns the framework's measured RDP epsilon into an enforced cap,
exactly as Algorithm 4 prescribes (deduct cost per query; reject when depleted).
"""
from __future__ import annotations

import math
from typing import Optional


def within_budget(epsilon: Optional[float], budget: Optional[float]) -> bool:
    """Return True if a client with cumulative ``epsilon`` may still participate.

    - ``budget`` None  -> unbounded (always allowed).
    - ``epsilon`` None -> no DP measured yet (allowed; e.g. before first round).
    - non-finite epsilon -> treated as over budget when a finite budget is set.
    """
    if budget is None:
        return True
    if epsilon is None:
        return True
    if not math.isfinite(epsilon):
        return False
    return epsilon < budget
