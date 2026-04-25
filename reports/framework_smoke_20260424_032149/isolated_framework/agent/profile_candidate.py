#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import analyze_ncu
import db as avo_db


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def infer_proxy_profile(task: str, benchmark: dict[str, Any]) -> dict[str, Any]:
    if task == "gdn_decode_qk4_v8_d128_k_last":
        bottleneck = "memory_bound"
        recommendations = [
            "Prioritize state layout, vectorized state IO, and coalesced access.",
            "If small-batch latency is weak, try persistent scheduling or launch-overhead reductions.",
        ]
    elif task == "gdn_prefill_qk4_v8_d128_k_last":
        bottleneck = "recurrent_state_update"
        recommendations = [
            "Move toward chunkwise recurrence and larger block reuse.",
            "Check varlen scheduling and block boundary state transfer.",
        ]
    else:
        bottleneck = "unknown"
        recommendations = ["Need true Nsight Compute run to classify bottleneck."]

    speedups = benchmark.get("speedup_by_batch") or {}
    dram_hint = 0.92 if bottleneck == "memory_bound" else 0.35
    occupancy_hint = 0.48 if bottleneck == "memory_bound" else 0.52
    return {
        "task": task,
        "created_at": dt.datetime.now().isoformat(),
        "source": "heuristic_proxy_from_benchmark",
        "profile_ok": True,
        "requires_true_ncu": True,
        "bottleneck": bottleneck,
        "metrics": {
            "dram_throughput_pct": dram_hint,
            "occupancy": occupancy_hint,
            "eligible_warps_per_cycle": 0.0 if not speedups else 3.1,
            "l2_hit_rate": 0.0 if not speedups else 0.58,
        },
        "recommendations": recommendations,
        "benchmark_ref": benchmark.get("candidate_json"),
    }


def build_true_profile(task: str, ncu_result: dict[str, Any], benchmark: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = {
        "task": task,
        "created_at": dt.datetime.now().isoformat(),
        "source": ncu_result.get("source_type"),
        "profile_ok": True,
        "requires_true_ncu": False,
        "bottleneck": ncu_result.get("bottleneck"),
        "metrics": ncu_result.get("metrics"),
        "recommendations": ncu_result.get("recommendations"),
        "ncu_source_path": ncu_result.get("source_path"),
    }
    if benchmark:
        payload["benchmark_ref"] = benchmark.get("candidate_json")
    return payload


def maybe_run_ncu(command: str, out_dir: Path) -> Path | None:
    ncu_bin = shutil.which("ncu")
    if not ncu_bin:
        return None
    csv_path = out_dir / "ncu_metrics.csv"
    cmd = [
        ncu_bin,
        "--target-processes",
        "all",
        "--csv",
        "--page",
        "raw",
        "--log-file",
        str(csv_path),
        "bash",
        "-lc",
        command,
    ]
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (out_dir / "ncu_run.log").write_text(proc.stdout)
    if proc.returncode != 0 or not csv_path.exists():
        return None
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create profile result for AVO profile-guided loop, preferring true NCU when available.")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--task", required=True)
    parser.add_argument("--benchmark-json")
    parser.add_argument("--ncu-file")
    parser.add_argument("--run-ncu-command")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    framework_root = Path(args.framework_root).resolve()
    out_json = Path(args.out_json).resolve()
    benchmark = load_json(Path(args.benchmark_json).resolve()) if args.benchmark_json else None

    ncu_file: Path | None = Path(args.ncu_file).resolve() if args.ncu_file else None
    if not ncu_file and args.run_ncu_command:
        ncu_file = maybe_run_ncu(args.run_ncu_command, out_json.parent)

    if ncu_file and ncu_file.exists():
        ncu_result = analyze_ncu.analyze_ncu(ncu_file)
        profile = build_true_profile(args.task, ncu_result, benchmark=benchmark)
    else:
        if benchmark is None:
            raise ValueError("benchmark-json is required when true NCU input is not provided")
        profile = infer_proxy_profile(args.task, benchmark)
    write_json(out_json, profile)
    avo_db.append_record(
        framework_root,
        "profile_events",
        {
            "task": args.task,
            "benchmark_json": str(Path(args.benchmark_json).resolve()) if args.benchmark_json else None,
            "profile_json": str(out_json),
            "ncu_file": str(ncu_file) if ncu_file else None,
            **profile,
        },
    )
    print(json.dumps(profile, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
