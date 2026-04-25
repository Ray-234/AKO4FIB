#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any

import db as avo_db


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def build_score(task: str, benchmark: dict[str, Any], score_type: str) -> dict[str, Any]:
    speedup = benchmark.get("geomean_speedup")
    weighted_score = float(speedup) if speedup is not None else 0.0
    return {
        "task": task,
        "created_at": dt.datetime.now().isoformat(),
        "score_type": score_type,
        "baseline_solution": benchmark.get("baseline_solution"),
        "candidate_solution": benchmark.get("candidate_solution"),
        "candidate_json": benchmark.get("candidate_json"),
        "speedup": speedup,
        "weighted_score": weighted_score,
        "decision": benchmark.get("decision"),
        "reason": benchmark.get("reason"),
        "note": "Proxy score only unless an official scorer is wired in.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute proxy or official score record for AKO4ALL-v2.")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--task", required=True)
    parser.add_argument("--benchmark-json", required=True)
    parser.add_argument("--score-type", default="proxy_4090")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    framework_root = Path(args.framework_root).resolve()
    benchmark = load_json(Path(args.benchmark_json).resolve())
    score = build_score(args.task, benchmark, args.score_type)
    out_json = Path(args.out_json).resolve()
    write_json(out_json, score)
    avo_db.append_record(
        framework_root,
        "score_events",
        {
            "task": args.task,
            "benchmark_json": str(Path(args.benchmark_json).resolve()),
            "score_json": str(out_json),
            **score,
        },
    )
    print(json.dumps(score, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
