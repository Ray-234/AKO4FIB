#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any


DEFAULT_TABLES = [
    "tasks",
    "lineage_commits",
    "worker_attempts",
    "supervisor_events",
    "profile_events",
    "score_events",
    "branch_events",
    "candidate_artifacts",
]


def resolve_framework_root(path: str | Path | None = None) -> Path:
    if path is None:
        return Path(__file__).resolve().parents[1]
    return Path(path).resolve()


def db_root(framework_root: Path) -> Path:
    return framework_root / "db"


def table_path(framework_root: Path, table: str) -> Path:
    return db_root(framework_root) / f"{table}.jsonl"


def ensure_db(framework_root: Path, tables: list[str] | None = None) -> list[Path]:
    tables = tables or DEFAULT_TABLES
    root = db_root(framework_root)
    root.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for table in tables:
        path = table_path(framework_root, table)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text("")
            created.append(path)
    return created


def _normalize_record(payload: dict[str, Any]) -> dict[str, Any]:
    record = json.loads(json.dumps(payload))
    record.setdefault("created_at", dt.datetime.now().isoformat())
    return record


def append_record(framework_root: Path, table: str, payload: dict[str, Any]) -> Path:
    ensure_db(framework_root, [table])
    path = table_path(framework_root, table)
    record = _normalize_record(payload)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def load_records(framework_root: Path, table: str) -> list[dict[str, Any]]:
    path = table_path(framework_root, table)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            rows.append({"_invalid_jsonl": True, "_lineno": lineno, "_raw": line})
    return rows


def _record_matches(record: dict[str, Any], filters: dict[str, str]) -> bool:
    for key, value in filters.items():
        if str(record.get(key)) != value:
            return False
    return True


def find_records(
    framework_root: Path,
    table: str,
    filters: dict[str, str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    rows = load_records(framework_root, table)
    if filters:
        rows = [row for row in rows if _record_matches(row, filters)]
    if limit is not None:
        rows = rows[:limit]
    return rows


def latest_record(framework_root: Path, table: str, filters: dict[str, str] | None = None) -> dict[str, Any] | None:
    rows = find_records(framework_root, table, filters=filters)
    return rows[-1] if rows else None


def validate_db(framework_root: Path) -> dict[str, Any]:
    ensure_db(framework_root)
    summary: dict[str, Any] = {
        "db_root": str(db_root(framework_root)),
        "tables": {},
        "ok": True,
    }
    for table in DEFAULT_TABLES:
        rows = load_records(framework_root, table)
        invalid = [row for row in rows if row.get("_invalid_jsonl")]
        info = {
            "path": str(table_path(framework_root, table)),
            "rows": len(rows),
            "invalid_rows": len(invalid),
        }
        if invalid:
            summary["ok"] = False
            info["invalid_details"] = invalid[:10]
        summary["tables"][table] = info
    return summary


def task_summary(framework_root: Path, task: str) -> dict[str, Any]:
    ensure_db(framework_root)
    summary: dict[str, Any] = {
        "task": task,
        "tables": {},
    }
    for table in DEFAULT_TABLES:
        rows = [row for row in load_records(framework_root, table) if str(row.get("task")) == task]
        summary["tables"][table] = {
            "rows": len(rows),
            "latest": rows[-1] if rows else None,
        }
    return summary


def parse_kv_filters(items: list[str]) -> dict[str, str]:
    filters: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"invalid filter `{item}`, expected key=value")
        key, value = item.split("=", 1)
        filters[key] = value
    return filters


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage lightweight JSONL DB for AKO4ALL-v2 AVO runtime.")
    parser.add_argument("--framework-root", default=str(resolve_framework_root()))
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init")
    sub.add_parser("validate")

    summary_parser = sub.add_parser("summary")
    summary_parser.add_argument("--task")

    find_parser = sub.add_parser("find")
    find_parser.add_argument("--table", required=True)
    find_parser.add_argument("--filter", action="append", default=[])
    find_parser.add_argument("--limit", type=int)

    args = parser.parse_args()
    framework_root = resolve_framework_root(args.framework_root)

    if args.command == "init":
        created = ensure_db(framework_root)
        print(json.dumps({"db_root": str(db_root(framework_root)), "created": [str(x) for x in created]}, indent=2, ensure_ascii=False))
        return

    if args.command == "validate":
        print(json.dumps(validate_db(framework_root), indent=2, ensure_ascii=False))
        return

    if args.command == "summary":
        if args.task:
            print(json.dumps(task_summary(framework_root, args.task), indent=2, ensure_ascii=False))
        else:
            print(json.dumps(validate_db(framework_root), indent=2, ensure_ascii=False))
        return

    if args.command == "find":
        filters = parse_kv_filters(args.filter)
        rows = find_records(framework_root, args.table, filters=filters or None, limit=args.limit)
        print(json.dumps({"table": args.table, "filters": filters, "rows": rows}, indent=2, ensure_ascii=False))
        return

    raise RuntimeError(f"unsupported command {args.command}")


if __name__ == "__main__":
    main()
