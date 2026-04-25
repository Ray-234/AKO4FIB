#!/usr/bin/env python3
from __future__ import annotations

import datetime as dt
from typing import Any


def generate_variant(
    *,
    strategy: str,
    baseline_solution: str,
) -> dict[str, Any]:
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if strategy == "fma_launchbounds":
        return {
            "name_suffix": f"det_{timestamp}_fma_launchbounds",
            "base": baseline_solution,
            "transforms": ["fma_update", "launch_bounds"],
            "hypothesis": "Preserve warp-row mapping and reduce arithmetic/update overhead with launch-bounds guidance.",
        }
    return {
        "name_suffix": f"det_{timestamp}_fallback",
        "base": baseline_solution,
        "transforms": ["fma_update"],
        "hypothesis": "Fallback deterministic conservative transform preserving contract.",
    }
