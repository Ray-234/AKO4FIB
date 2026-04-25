#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import strategy_planner
from gdn_decode_candidate_lib import SUPPORTED_STRATEGIES


def strategy_universe(task: str) -> list[str]:
    if task == "gdn_decode_qk4_v8_d128_k_last":
        return sorted(set(SUPPORTED_STRATEGIES) | set(strategy_planner.STRATEGY_LIBRARY))
    if task == "gdn_prefill_qk4_v8_d128_k_last":
        return ["future_chunkwise_prefill"]
    return ["contract_preserving_probe"]


def _strategy_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        strategy = str(row.get("strategy", "")).strip()
        if not strategy:
            continue
        counts[strategy] = counts.get(strategy, 0) + 1
    return counts


def choose_next_strategy(
    *,
    task: str,
    manifest: dict[str, Any],
    history: list[dict[str, Any]],
    worker_attempts: list[dict[str, Any]],
    latest_profile: dict[str, Any] | None = None,
    supervisor_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    universe = strategy_universe(task)
    tried = _strategy_counts(history + worker_attempts)
    profile_bottleneck = (latest_profile or {}).get("bottleneck")
    hinted_ids = [str(x.get("id")) for x in (supervisor_hint or {}).get("new_directions", []) if isinstance(x, dict)]

    scored: list[dict[str, Any]] = []
    for strategy in universe:
        score = 0.0
        reasons: list[str] = []
        score -= float(tried.get(strategy, 0))
        if tried.get(strategy, 0) == 0:
            score += 4.0
            reasons.append("untried strategy bonus")
        if strategy in hinted_ids:
            score += 5.0
            reasons.append("supervisor redirect bonus")
        if profile_bottleneck == "memory_bound" and "launchbounds" in strategy:
            score += 1.5
            reasons.append("memory-bound profile matches launch/occupancy tuning")
        if manifest.get("bottleneck_model", {}).get("primary") == "memory_bound_state_traffic" and "fma" in strategy:
            score += 1.0
            reasons.append("manifest primary bottleneck matches state update simplification")
        scored.append({"strategy": strategy, "score": score, "reasons": reasons})

    scored.sort(key=lambda item: (-item["score"], item["strategy"]))
    best = scored[0]
    return {
        "task": task,
        "selected_strategy": best["strategy"],
        "rationale": best["reasons"],
        "candidates": scored,
        "profile_bottleneck": profile_bottleneck,
    }


def choose_next_strategy_with_docs(
    *,
    framework_root: Path,
    task: str,
    manifest: dict[str, Any],
    history: list[dict[str, Any]],
    worker_attempts: list[dict[str, Any]],
    latest_profile: dict[str, Any] | None = None,
    supervisor_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return strategy_planner.plan_next_strategy(
        framework_root=framework_root,
        task=task,
        manifest=manifest,
        history=history,
        worker_attempts=worker_attempts,
        latest_profile=latest_profile,
        supervisor_hint=supervisor_hint,
    )


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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
    parser = argparse.ArgumentParser(description="Select next strategy for AVO-style kernel evolution.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--manifest-json", required=True)
    parser.add_argument("--history-jsonl")
    parser.add_argument("--worker-attempts-jsonl")
    parser.add_argument("--profile-json")
    parser.add_argument("--supervisor-json")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--use-doc-planner", action="store_true")
    args = parser.parse_args()

    manifest = load_json(Path(args.manifest_json))
    history = load_jsonl(Path(args.history_jsonl)) if args.history_jsonl else []
    attempts = load_jsonl(Path(args.worker_attempts_jsonl)) if args.worker_attempts_jsonl else []
    latest_profile = load_json(Path(args.profile_json)) if args.profile_json else None
    supervisor_hint = load_json(Path(args.supervisor_json)) if args.supervisor_json else None
    if args.use_doc_planner:
        result = choose_next_strategy_with_docs(
            framework_root=Path(args.framework_root).resolve(),
            task=args.task,
            manifest=manifest,
            history=history,
            worker_attempts=attempts,
            latest_profile=latest_profile,
            supervisor_hint=supervisor_hint,
        )
    else:
        result = choose_next_strategy(
            task=args.task,
            manifest=manifest,
            history=history,
            worker_attempts=attempts,
            latest_profile=latest_profile,
            supervisor_hint=supervisor_hint,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
