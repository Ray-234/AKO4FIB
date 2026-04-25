#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def detect_stagnation(
    attempts: list[dict[str, Any]],
    *,
    window: int = 4,
    min_improvement: float = 0.002,
) -> dict[str, Any]:
    recent = attempts[-window:]
    if len(recent) < window:
        return {
            "stagnated": False,
            "reason": "insufficient_attempts",
            "window": len(recent),
            "suggested_action": "continue",
        }

    compile_fail_loop = all(not bool(item.get("compile_ok")) for item in recent)
    correctness_fail_loop = all(
        bool(item.get("compile_ok")) and not bool(item.get("correctness_ok")) for item in recent
    )
    gains = [float(item.get("relative_gain") or 0.0) for item in recent]
    no_improve_loop = all(gain <= min_improvement for gain in gains)
    repeated_strategy = len({str(item.get("strategy")) for item in recent}) == 1

    if compile_fail_loop:
        return {
            "stagnated": True,
            "reason": "compile_failure_loop",
            "window": window,
            "suggested_action": "redirect",
        }
    if correctness_fail_loop:
        return {
            "stagnated": True,
            "reason": "correctness_failure_loop",
            "window": window,
            "suggested_action": "redirect",
        }
    if no_improve_loop and repeated_strategy:
        return {
            "stagnated": True,
            "reason": "repeated_no_improvement",
            "window": window,
            "suggested_action": "redirect",
        }
    if no_improve_loop:
        return {
            "stagnated": True,
            "reason": "plateau_no_improvement",
            "window": window,
            "suggested_action": "branch",
        }
    return {
        "stagnated": False,
        "reason": "progress_or_diverse_search",
        "window": window,
        "suggested_action": "continue",
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect stagnation in AVO worker attempt history.")
    parser.add_argument("--attempts-jsonl", required=True)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--min-improvement", type=float, default=0.002)
    args = parser.parse_args()

    attempts = load_jsonl(Path(args.attempts_jsonl))
    result = detect_stagnation(attempts, window=args.window, min_improvement=args.min_improvement)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
