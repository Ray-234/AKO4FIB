#!/usr/bin/env python3
from __future__ import annotations

import datetime as dt
import re
from typing import Any


def canonical_base_solution(baseline_solution: str) -> str:
    match = re.search(r"(warp4|warp8|warp16)", baseline_solution)
    if match:
        return f"gdn_decode_cuda_{match.group(1)}"
    return "gdn_decode_cuda_warp8"


def generate_variant(
    *,
    strategy: str,
    baseline_solution: str,
) -> dict[str, Any]:
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = canonical_base_solution(baseline_solution)
    if strategy == "fma_launchbounds":
        return {
            "name_suffix": f"det_{timestamp}_fma_launchbounds",
            "base": base,
            "transforms": ["fma_update", "launch_bounds"],
            "hypothesis": "Preserve warp-row mapping and reduce arithmetic/update overhead with launch-bounds guidance.",
        }
    if strategy.startswith("d"):
        return {
            "name_suffix": f"det_{timestamp}_{strategy}",
            "base": base,
            "transforms": [strategy],
            "hypothesis": (
                f"{strategy} is a DocPack strategy and needs a provider-generated complete source_replacement; "
                "this deterministic placeholder is expected to fail fast if used as a fallback."
            ),
        }
    return {
        "name_suffix": f"det_{timestamp}_fallback",
        "base": base,
        "transforms": ["fma_update"],
        "hypothesis": "Fallback deterministic conservative transform preserving contract.",
    }
