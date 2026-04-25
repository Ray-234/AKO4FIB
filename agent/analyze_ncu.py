#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any


METRIC_ALIASES = {
    "dram_throughput_pct": [
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    ],
    "l2_hit_rate": [
        "lts__t_sector_hit_rate.pct",
        "lts__t_sectors_srcunit_tex_hit_rate.pct",
    ],
    "sm_throughput_pct": [
        "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "smsp__throughput.avg.pct_of_peak_sustained_elapsed",
    ],
    "eligible_warps_per_cycle": [
        "smsp__warps_eligible.avg.per_cycle_active",
        "smsp__warps_eligible.avg",
    ],
    "registers_per_thread": [
        "launch__registers_per_thread",
    ],
    "occupancy": [
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        "launch__occupancy_limit_active_warps_pct",
    ],
}


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    text = text.replace(",", "")
    text = text.replace("%", "")
    match = re.search(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", text)
    if not match:
        return None
    return float(match.group(0))


def parse_ncu_csv(path: Path) -> dict[str, float]:
    metrics: dict[str, float] = {}
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    header_idx = 0
    for idx, line in enumerate(lines):
        if "Metric Name" in line or line.startswith("ID,"):
            header_idx = idx
            break
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        for _ in range(header_idx):
            next(f, None)
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        name_key = None
        value_key = None
        for candidate in ["Metric Name", "Name", "metric_name"]:
            if candidate in headers:
                name_key = candidate
                break
        for candidate in ["Metric Value", "Value", "metric_value"]:
            if candidate in headers:
                value_key = candidate
                break
        if not name_key or not value_key:
            raise ValueError(f"unsupported NCU CSV headers: {headers}")
        for row in reader:
            name = str(row.get(name_key, "")).strip()
            value = _to_float(row.get(value_key))
            if name and value is not None:
                metrics[name] = value
    return metrics


def _extract_metrics_from_obj(obj: Any, metrics: dict[str, float]) -> None:
    if isinstance(obj, dict):
        name_candidates = [obj.get("name"), obj.get("metricName"), obj.get("metric_name"), obj.get("Name")]
        value_candidates = [obj.get("value"), obj.get("metricValue"), obj.get("metric_value"), obj.get("Value")]
        for name in name_candidates:
            if isinstance(name, str):
                for value in value_candidates:
                    parsed = _to_float(value)
                    if parsed is not None:
                        metrics[name] = parsed
                        break
        for value in obj.values():
            _extract_metrics_from_obj(value, metrics)
    elif isinstance(obj, list):
        for item in obj:
            _extract_metrics_from_obj(item, metrics)


def parse_ncu_json(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics: dict[str, float] = {}
    _extract_metrics_from_obj(payload, metrics)
    return metrics


def canonicalize_metrics(raw_metrics: dict[str, float]) -> dict[str, float | None]:
    result: dict[str, float | None] = {key: None for key in METRIC_ALIASES}
    for canonical, aliases in METRIC_ALIASES.items():
        for alias in aliases:
            if alias in raw_metrics:
                result[canonical] = raw_metrics[alias]
                break
    return result


def classify_bottleneck(metrics: dict[str, float | None]) -> tuple[str, list[str]]:
    dram = metrics.get("dram_throughput_pct") or 0.0
    sm = metrics.get("sm_throughput_pct") or 0.0
    occupancy = metrics.get("occupancy") or 0.0
    eligible = metrics.get("eligible_warps_per_cycle") or 0.0
    regs = metrics.get("registers_per_thread") or 0.0

    if dram >= 70.0 and sm < 65.0:
        return "memory_bound", [
            "Prioritize traffic reduction, layout, and vectorized/coalesced access.",
            "Inspect L2 hit rate and state residency opportunities.",
        ]
    if regs >= 128 and occupancy < 35.0:
        return "resource_bound", [
            "Reduce register pressure or rebalance tile/work assignment.",
            "Check launch bounds, inlining, and temporary tensor lifetimes.",
        ]
    if sm >= 75.0 and dram < 50.0:
        return "compute_bound", [
            "Focus on instruction mix, tensor core usage, and arithmetic fusion.",
            "Re-check pipe utilization and dependency chains.",
        ]
    if eligible < 2.0 and occupancy < 45.0:
        return "latency_bound", [
            "Consider persistent scheduling, dependency reduction, or smaller control overhead.",
            "Inspect synchronization and issue slot pressure.",
        ]
    return "unknown", [
        "Need more targeted metrics or kernel-specific analysis.",
        "Use contract-preserving small patches before broad rewrites.",
    ]


def analyze_ncu(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".csv":
        raw = parse_ncu_csv(path)
        source_type = "ncu_csv"
    else:
        raw = parse_ncu_json(path)
        source_type = "ncu_json"
    canonical = canonicalize_metrics(raw)
    bottleneck, recommendations = classify_bottleneck(canonical)
    return {
        "source_type": source_type,
        "source_path": str(path.resolve()),
        "raw_metric_count": len(raw),
        "metrics": canonical,
        "bottleneck": bottleneck,
        "recommendations": recommendations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse Nsight Compute metrics into canonical strategy hints.")
    parser.add_argument("--ncu-file", required=True)
    parser.add_argument("--out-json")
    args = parser.parse_args()

    result = analyze_ncu(Path(args.ncu_file).resolve())
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
