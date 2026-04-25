#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any

import db as avo_db
import lineage_store
import variation_worker


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def render_report(payload: dict[str, Any]) -> str:
    lines = [
        "# AKO4ALL-v2 AVO Scheduler Report",
        "",
        "## Summary",
        "",
        f"- task: `{payload['task']}`",
        f"- rounds_requested: `{payload['rounds_requested']}`",
        f"- rounds_completed: `{payload['rounds_completed']}`",
        f"- profile_every: `{payload['profile_every']}`",
        f"- report_dir: `{payload['report_dir']}`",
        f"- benchmark_repeats: `{payload.get('acceptance_policy', {}).get('benchmark_repeats')}`",
        f"- min_accept_speedup: `{payload.get('acceptance_policy', {}).get('min_accept_speedup')}`",
        f"- min_batch_speedup: `{payload.get('acceptance_policy', {}).get('min_batch_speedup')}`",
        "",
        "## Round Results",
        "",
        "| round | commit_made | attempt_count | incumbent_after | session_dir |",
        "| ---: | ---: | ---: | --- | --- |",
    ]
    for round_result in payload.get("rounds", []):
        lines.append(
            f"| {round_result.get('round_index')} | {round_result.get('commit_made')} | "
            f"{round_result.get('attempt_count')} | {round_result.get('incumbent_after')} | "
            f"{round_result.get('session_dir')} |"
        )
    lines.extend(
        [
            "",
            "## Current Lineage",
            "",
            f"- incumbent_commit_id: `{payload.get('lineage_state', {}).get('incumbent_commit_id')}`",
            f"- incumbent_solution_name: `{payload.get('lineage_state', {}).get('incumbent_solution_name')}`",
            f"- commit_count: `{payload.get('lineage_state', {}).get('commit_count')}`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AVO-style multi-round scheduler for AKO4ALL-v2.")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--baseline-solution")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--worker-max-attempts", type=int, default=4)
    parser.add_argument("--profile-every", type=int, default=1)
    parser.add_argument("--batch-sizes", default="1,8,32")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--report-dir")
    parser.add_argument("--generator", default="deterministic")
    parser.add_argument("--fallback-generator", default="deterministic")
    parser.add_argument("--benchmark-timeout", type=int, default=600)
    parser.add_argument("--benchmark-repeats", type=int, default=3)
    parser.add_argument("--min-accept-speedup", type=float, default=1.005)
    parser.add_argument("--min-batch-speedup", type=float, default=0.99)
    parser.add_argument("--run-microbench", action="store_true")
    parser.add_argument("--microbench-iters", type=int, default=20)
    parser.add_argument("--microbench-repeats", type=int, default=2)
    args = parser.parse_args()

    framework_root = Path(args.framework_root).resolve()
    workspace = Path(args.workspace).resolve()
    report_root = Path(args.report_dir).resolve() if args.report_dir else (framework_root / "reports")
    report_dir = report_root / f"avo_scheduler_{args.task}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    report_dir.mkdir(parents=True, exist_ok=True)

    avo_db.ensure_db(framework_root)
    avo_db.append_record(
        framework_root,
        "tasks",
        {
            "task": args.task,
            "event": "scheduler_start",
            "workspace": str(workspace),
            "baseline_solution": args.baseline_solution,
            "rounds_requested": args.rounds,
            "generator": args.generator,
            "fallback_generator": args.fallback_generator,
            "benchmark_repeats": args.benchmark_repeats,
            "min_accept_speedup": args.min_accept_speedup,
            "min_batch_speedup": args.min_batch_speedup,
        },
    )

    round_results: list[dict[str, Any]] = []
    for round_index in range(1, args.rounds + 1):
        result = variation_worker.run_worker_session(
            framework_root=framework_root,
            workspace=workspace,
            task=args.task,
            baseline_solution=args.baseline_solution,
            batch_sizes=args.batch_sizes,
            warmup=args.warmup,
            iters=args.iters,
            max_attempts=args.worker_max_attempts,
            profile_every=args.profile_every,
            session_root=report_dir / "worker_sessions",
            generator=args.generator,
            fallback_generator=args.fallback_generator,
            benchmark_timeout=args.benchmark_timeout,
            benchmark_repeats=args.benchmark_repeats,
            min_accept_speedup=args.min_accept_speedup,
            min_batch_speedup=args.min_batch_speedup,
            run_microbench=args.run_microbench,
            microbench_iters=args.microbench_iters,
            microbench_repeats=args.microbench_repeats,
        )
        round_record = {
            "round_index": round_index,
            "commit_made": result.get("commit_made"),
            "attempt_count": result.get("attempt_count"),
            "incumbent_after": result.get("incumbent_after"),
            "session_dir": result.get("session_dir"),
        }
        round_results.append(round_record)
        avo_db.append_record(
            framework_root,
            "branch_events",
            {
                "task": args.task,
                "round_index": round_index,
                "event": "worker_round_completed",
                **round_record,
            },
        )

    lineage_state = lineage_store.load_state(framework_root, args.task) or {}
    payload = {
        "task": args.task,
        "rounds_requested": args.rounds,
        "rounds_completed": len(round_results),
        "profile_every": args.profile_every,
        "report_dir": str(report_dir),
        "rounds": round_results,
        "lineage_state": lineage_state,
        "acceptance_policy": {
            "benchmark_repeats": args.benchmark_repeats,
            "min_accept_speedup": args.min_accept_speedup,
            "min_batch_speedup": args.min_batch_speedup,
        },
        "db_summary": avo_db.task_summary(framework_root, args.task),
    }
    write_json(report_dir / "scheduler_summary.json", payload)
    write_text(report_dir / "SCHEDULER_REPORT_CN.md", render_report(payload))
    avo_db.append_record(
        framework_root,
        "tasks",
        {
            "task": args.task,
            "event": "scheduler_end",
            "report_dir": str(report_dir),
            "rounds_completed": len(round_results),
            "incumbent_solution_name": lineage_state.get("incumbent_solution_name"),
        },
    )
    print(json.dumps({"report_dir": str(report_dir), "summary_json": str(report_dir / "scheduler_summary.json")}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
