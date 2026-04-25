#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import db as avo_db


def resolve_framework_root(path: str | Path | None = None) -> Path:
    if path is None:
        return Path(__file__).resolve().parents[1]
    return Path(path).resolve()


def candidate_dir(framework_root: Path, task: str, candidate_id: str) -> Path:
    return framework_root / "candidates" / task / candidate_id


def register_candidate(
    framework_root: Path,
    task: str,
    *,
    candidate_id: str,
    candidate_json: Path,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    target_dir = candidate_dir(framework_root, task, candidate_id)
    target_dir.mkdir(parents=True, exist_ok=True)
    solution_path = target_dir / "solution.json"
    shutil.copyfile(candidate_json, solution_path)
    metadata_path = target_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    record = {
        "task": task,
        "candidate_id": candidate_id,
        "candidate_json": str(solution_path),
        "metadata_json": str(metadata_path),
        "source_candidate_json": str(candidate_json.resolve()),
        "generator": metadata.get("generator"),
        "strategy": metadata.get("strategy"),
        "baseline_solution": metadata.get("baseline_solution"),
    }
    avo_db.append_record(framework_root, "candidate_artifacts", record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Register candidate artifacts into dedicated candidate store.")
    parser.add_argument("--framework-root", default=str(resolve_framework_root()))
    parser.add_argument("--task", required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--candidate-json", required=True)
    parser.add_argument("--metadata-json")
    args = parser.parse_args()

    framework_root = resolve_framework_root(args.framework_root)
    candidate_json = Path(args.candidate_json).resolve()
    metadata = json.loads(Path(args.metadata_json).read_text(encoding="utf-8")) if args.metadata_json else {}
    result = register_candidate(
        framework_root,
        args.task,
        candidate_id=args.candidate_id,
        candidate_json=candidate_json,
        metadata=metadata,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
