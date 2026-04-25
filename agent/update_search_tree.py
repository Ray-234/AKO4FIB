#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def find_parent_id(nodes: list[dict[str, Any]], parent_solution: str | None) -> str | None:
    if not nodes:
        return None
    if parent_solution:
        for node in reversed(nodes):
            solution_name = node.get("solution_name") or node.get("solution")
            if solution_name == parent_solution:
                return str(node.get("node_id"))
    return str(nodes[-1].get("node_id"))


def summarize_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "compile_ok": metrics.get("compile_ok"),
        "correctness_ok": metrics.get("correctness_ok"),
        "latency_by_batch": metrics.get("latency_by_batch"),
        "speedup_by_batch": metrics.get("speedup_by_batch"),
        "geomean_speedup": metrics.get("geomean_speedup"),
        "max_output_abs": metrics.get("max_output_abs"),
        "max_state_abs": metrics.get("max_state_abs"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Append a candidate result into the AKO4ALL-v2 search tree.")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--task", required=True)
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--candidate-json", required=True)
    parser.add_argument("--metrics-json", required=True)
    parser.add_argument("--branch-packet")
    parser.add_argument("--verify-json")
    parser.add_argument("--disasm-json")
    parser.add_argument("--parent-solution")
    parser.add_argument("--node-id")
    args = parser.parse_args()

    framework_root = Path(args.framework_root).resolve()
    task_dir = framework_root / "tasks" / args.task
    search_dir = task_dir / "search"
    tree_path = search_dir / "tree.json"
    memory_path = search_dir / "experiment_memory.jsonl"

    tree = load_json(tree_path) if tree_path.exists() else {"nodes": [], "frontier": []}
    tree.setdefault("nodes", [])
    tree.setdefault("frontier", [])

    metrics = load_json(Path(args.metrics_json).resolve())
    candidate_payload = load_json(Path(args.candidate_json).resolve())
    branch_packet_path = Path(args.branch_packet).resolve() if args.branch_packet else None
    verify_json_path = Path(args.verify_json).resolve() if args.verify_json else None
    disasm_json_path = Path(args.disasm_json).resolve() if args.disasm_json else None
    branch_packet = load_json(branch_packet_path) if branch_packet_path and branch_packet_path.exists() else {}
    verify_payload = load_json(verify_json_path) if verify_json_path and verify_json_path.exists() else {}
    disasm_payload = load_json(disasm_json_path) if disasm_json_path and disasm_json_path.exists() else {}

    created_at = metrics.get("created_at") or dt.datetime.now().isoformat()
    solution_name = str(candidate_payload["name"])
    parent_solution = args.parent_solution or branch_packet.get("parent_variant")
    parent_id = find_parent_id(tree["nodes"], parent_solution)
    node_id = args.node_id or f"node_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}_{solution_name}"
    decision = str(metrics.get("decision", "reject"))
    reason = str(metrics.get("reason", "no reason recorded"))

    node = {
        "node_id": node_id,
        "parent_id": parent_id,
        "solution_name": solution_name,
        "strategy": args.strategy,
        "candidate_json": str(Path(args.candidate_json).resolve()),
        "metrics": summarize_metrics(metrics),
        "decision": decision,
        "reason": reason,
        "created_at": created_at,
        "branch_packet": str(branch_packet_path) if branch_packet_path else None,
        "verify": verify_payload,
        "disasm": {
            "path": str(disasm_json_path) if disasm_json_path and disasm_json_path.exists() else None,
            "signals": disasm_payload.get("signals"),
            "summary_lines": disasm_payload.get("summary_lines"),
        },
    }
    tree["nodes"].append(node)

    frontier = [item for item in tree.get("frontier", []) if item]
    if decision == "keep":
        frontier.append(node_id)
    elif not frontier and parent_id:
        frontier.append(parent_id)
    tree["frontier"] = frontier
    tree["latest_node_id"] = node_id
    write_json(tree_path, tree)

    memory_entry = {
        "created_at": created_at,
        "task": args.task,
        "node_id": node_id,
        "parent_id": parent_id,
        "parent_solution": parent_solution,
        "solution_name": solution_name,
        "strategy": args.strategy,
        "candidate_json": str(Path(args.candidate_json).resolve()),
        "compile_ok": metrics.get("compile_ok"),
        "correctness_ok": metrics.get("correctness_ok"),
        "geomean_speedup": metrics.get("geomean_speedup"),
        "max_output_abs": metrics.get("max_output_abs"),
        "max_state_abs": metrics.get("max_state_abs"),
        "decision": decision,
        "reason": reason,
        "experience_type": "success" if decision == "keep" else "failure",
        "lesson": (
            f"Strategy `{args.strategy}` kept with geomean {metrics.get('geomean_speedup')}."
            if decision == "keep"
            else f"Strategy `{args.strategy}` rejected: {reason}"
        ),
        "branch_packet": str(branch_packet_path) if branch_packet_path else None,
        "verify_passed": verify_payload.get("passed"),
        "metrics_json": str(Path(args.metrics_json).resolve()),
        "disasm_summary_json": str(disasm_json_path) if disasm_json_path and disasm_json_path.exists() else None,
        "disasm_signals": disasm_payload.get("signals"),
        "disasm_summary_lines": disasm_payload.get("summary_lines"),
    }
    append_jsonl(memory_path, memory_entry)

    result = {
        "tree_path": str(tree_path),
        "experiment_memory_path": str(memory_path),
        "node_id": node_id,
        "decision": decision,
        "reason": reason,
        "total_nodes": len(tree["nodes"]),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
