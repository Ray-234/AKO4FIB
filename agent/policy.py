#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DENY_SUBSTRINGS = [
    "secrets.env",
    ".codex/config.toml",
    "/smoke_dataset/definitions/",
]


def resolve_framework_root(path: str | Path | None = None) -> Path:
    if path is None:
        return Path(__file__).resolve().parents[1]
    return Path(path).resolve()


def build_policy(framework_root: Path, workspace: Path, task: str) -> dict[str, Any]:
    return {
        "task": task,
        "framework_root": str(framework_root),
        "workspace": str(workspace),
        "allowed_write_roots": [
            str(framework_root / "db"),
            str(framework_root / "reports"),
            str(framework_root / "tasks" / task),
            str(framework_root / "candidates" / task),
        ],
        "denied_write_prefixes": [
            str(workspace / "smoke_dataset" / "definitions"),
            str(framework_root / "prompts"),
            str(framework_root / "skills"),
        ],
        "denied_substrings": DENY_SUBSTRINGS,
    }


def check_write_path(policy: dict[str, Any], path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    text = str(resolved)
    for denied in policy.get("denied_substrings", []):
        if denied in text:
            return {"allowed": False, "reason": f"matched denied substring `{denied}`", "path": text}
    for denied_prefix in policy.get("denied_write_prefixes", []):
        if text.startswith(str(Path(denied_prefix).resolve())):
            return {"allowed": False, "reason": f"inside denied prefix `{denied_prefix}`", "path": text}
    for root in policy.get("allowed_write_roots", []):
        if text.startswith(str(Path(root).resolve())):
            return {"allowed": True, "reason": f"inside allowed write root `{root}`", "path": text}
    return {"allowed": False, "reason": "not inside any allowed write root", "path": text}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check AVO worker write policy.")
    parser.add_argument("--framework-root", default=str(resolve_framework_root()))
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--check-path")
    args = parser.parse_args()

    framework_root = resolve_framework_root(args.framework_root)
    workspace = Path(args.workspace).resolve()
    policy = build_policy(framework_root, workspace, args.task)
    if args.check_path:
        result = check_write_path(policy, Path(args.check_path))
        print(json.dumps({"policy": policy, "check": result}, indent=2, ensure_ascii=False))
        return
    print(json.dumps(policy, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
