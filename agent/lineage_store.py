#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any

import db as avo_db


def resolve_framework_root(path: str | Path | None = None) -> Path:
    if path is None:
        return Path(__file__).resolve().parents[1]
    return Path(path).resolve()


def lineage_dir(framework_root: Path, task: str) -> Path:
    return framework_root / "tasks" / task / "lineage"


def state_path(framework_root: Path, task: str) -> Path:
    return lineage_dir(framework_root, task) / "lineage_state.json"


def commit_snapshot_path(framework_root: Path, task: str, commit_id: str) -> Path:
    return lineage_dir(framework_root, task) / "commits" / f"{commit_id}.json"


def load_state(framework_root: Path, task: str) -> dict[str, Any] | None:
    path = state_path(framework_root, task)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_state(framework_root: Path, task: str, payload: dict[str, Any]) -> Path:
    path = state_path(framework_root, task)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return path


def init_lineage(
    framework_root: Path,
    task: str,
    *,
    root_solution: str,
    source: str = "strategy_init",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    existing = load_state(framework_root, task)
    if existing:
        return existing
    created_at = dt.datetime.now().isoformat()
    commit_id = "commit_root"
    payload = {
        "task": task,
        "created_at": created_at,
        "updated_at": created_at,
        "incumbent_commit_id": commit_id,
        "incumbent_solution_name": root_solution,
        "incumbent_score": None,
        "commit_count": 1,
        "source": source,
        "metadata": metadata or {},
    }
    write_state(framework_root, task, payload)
    snapshot = {
        "task": task,
        "commit_id": commit_id,
        "parent_commit_id": None,
        "solution_name": root_solution,
        "decision": "root",
        "source": source,
        "summary": "Root incumbent initialized from strategy injection phase.",
        "metrics": {},
        "created_at": created_at,
    }
    path = commit_snapshot_path(framework_root, task, commit_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False))
    avo_db.append_record(framework_root, "lineage_commits", snapshot)
    return payload


def commit_candidate(
    framework_root: Path,
    task: str,
    *,
    solution_name: str,
    candidate_json: str,
    parent_commit_id: str | None,
    benchmark: dict[str, Any],
    worker_id: str,
    strategy: str,
    summary: str,
    report_dir: str | None = None,
    profile_summary: dict[str, Any] | None = None,
    branch_packet: str | None = None,
) -> dict[str, Any]:
    state = load_state(framework_root, task)
    if not state:
        raise RuntimeError(f"lineage not initialized for task {task}")
    created_at = dt.datetime.now().isoformat()
    next_index = int(state.get("commit_count", 1))
    commit_id = f"commit_{next_index:04d}"
    snapshot = {
        "task": task,
        "commit_id": commit_id,
        "parent_commit_id": parent_commit_id,
        "solution_name": solution_name,
        "candidate_json": candidate_json,
        "worker_id": worker_id,
        "strategy": strategy,
        "decision": benchmark.get("decision"),
        "summary": summary,
        "metrics": {
            "compile_ok": benchmark.get("compile_ok"),
            "correctness_ok": benchmark.get("correctness_ok"),
            "geomean_speedup": benchmark.get("geomean_speedup"),
            "max_output_abs": benchmark.get("max_output_abs"),
            "max_state_abs": benchmark.get("max_state_abs"),
            "speedup_by_batch": benchmark.get("speedup_by_batch"),
        },
        "profile_summary": profile_summary or {},
        "report_dir": report_dir,
        "branch_packet": branch_packet,
        "created_at": created_at,
    }
    path = commit_snapshot_path(framework_root, task, commit_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False))
    state.update(
        {
            "updated_at": created_at,
            "incumbent_commit_id": commit_id,
            "incumbent_solution_name": solution_name,
            "incumbent_score": benchmark.get("geomean_speedup"),
            "commit_count": next_index + 1,
        }
    )
    write_state(framework_root, task, state)
    avo_db.append_record(framework_root, "lineage_commits", snapshot)
    return snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage task lineage state for AKO4ALL-v2 AVO runtime.")
    parser.add_argument("--framework-root", default=str(resolve_framework_root()))
    sub = parser.add_subparsers(dest="command", required=True)

    init_parser = sub.add_parser("init")
    init_parser.add_argument("--task", required=True)
    init_parser.add_argument("--root-solution", required=True)

    show_parser = sub.add_parser("show")
    show_parser.add_argument("--task", required=True)

    args = parser.parse_args()
    framework_root = resolve_framework_root(args.framework_root)

    if args.command == "init":
        result = init_lineage(framework_root, args.task, root_solution=args.root_solution)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    if args.command == "show":
        state = load_state(framework_root, args.task)
        print(json.dumps(state or {"task": args.task, "state": None}, indent=2, ensure_ascii=False))
        return

    raise RuntimeError(f"unsupported command {args.command}")


if __name__ == "__main__":
    main()
