#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def propose_strategy_redirect(
    *,
    task: str,
    manifest: dict[str, Any],
    stagnation: dict[str, Any],
    latest_profile: dict[str, Any] | None = None,
    attempts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    attempts = attempts or []
    reason = str(stagnation.get("reason", "unknown"))
    bottleneck = str((latest_profile or {}).get("bottleneck") or manifest.get("bottleneck_model", {}).get("primary", "unknown"))
    directions: list[dict[str, Any]] = []

    if reason == "compile_failure_loop":
        directions.extend(
            [
                {"id": "minimal_contract_repair", "goal": "Narrow patch scope and preserve official contract before further tuning."},
                {"id": "reduce_template_surface", "goal": "Remove ambitious code motion and stabilize build path first."},
            ]
        )
    elif reason == "correctness_failure_loop":
        directions.extend(
            [
                {"id": "correctness_triage", "goal": "Revert to last correct state and isolate the smallest correctness-preserving delta."},
                {"id": "dtype_layout_audit", "goal": "Check dtype, layout, destination-passing signature, and state semantic mismatches."},
            ]
        )
    elif bottleneck in {"memory_bound", "memory_bound_state_traffic"}:
        directions.extend(
            [
                {"id": "d05_vectorized_state_rw", "goal": "Revisit state layout, vectorized IO, and coalesced access."},
                {"id": "d03_gva_reuse", "goal": "Reuse q/k loads across value heads if the profile indicates repeated memory traffic."},
                {"id": "d07_persistent_decode_scheduler", "goal": "If small-batch overhead dominates, try persistent or lower-launch-overhead direction."},
            ]
        )
    elif bottleneck in {"recurrent_state_update", "latency_bound"}:
        directions.extend(
            [
                {"id": "chunkwise_prefill", "goal": "Move from token-by-token recurrence toward chunkwise scan or blocked recurrence."},
                {"id": "varlen_scheduler", "goal": "Rebalance packed varlen scheduling and reduce tail inefficiency."},
            ]
        )
    else:
        directions.extend(
            [
                {"id": "doc_refresh", "goal": "Refresh hardware/doc retrieval and search for overlooked contract or memory constraints."},
                {"id": "narrower_patch", "goal": "Try a smaller patch with clearer expected effect and lower correctness risk."},
            ]
        )

    decision = "redirect" if directions else "stop"
    if stagnation.get("suggested_action") == "branch":
        decision = "spawn_branches"

    return {
        "task": task,
        "decision": decision,
        "stagnation_reason": reason,
        "profile_bottleneck": bottleneck,
        "new_directions": directions[:3],
        "recent_attempt_count": len(attempts),
        "rationale": "Supervisor redirect produced from recent failed/plateaued attempts plus latest profile hint.",
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Produce redirect hints for stagnated AVO workers.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--manifest-json", required=True)
    parser.add_argument("--stagnation-json", required=True)
    parser.add_argument("--profile-json")
    parser.add_argument("--attempts-jsonl")
    parser.add_argument("--out-json")
    args = parser.parse_args()

    result = propose_strategy_redirect(
        task=args.task,
        manifest=load_json(Path(args.manifest_json)),
        stagnation=load_json(Path(args.stagnation_json)),
        latest_profile=load_json(Path(args.profile_json)) if args.profile_json else None,
        attempts=load_jsonl(Path(args.attempts_jsonl)) if args.attempts_jsonl else [],
    )
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
