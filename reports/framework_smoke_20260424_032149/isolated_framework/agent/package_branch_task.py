#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path


def retrieve(framework_root: Path, query: str, top_k: int = 8) -> list[dict]:
    cmd = [
        sys.executable,
        str(framework_root / "agent" / "retrieve_docs.py"),
        "--framework-root",
        str(framework_root),
        "--query",
        query,
        "--top-k",
        str(top_k),
    ]
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    return json.loads(proc.stdout).get("results", [])


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a branch packet for a subagent.")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--task", required=True)
    parser.add_argument("--hypothesis", required=True)
    parser.add_argument("--parent-variant", default="")
    parser.add_argument("--strategy", default="")
    parser.add_argument("--query", default="warp row memory bound coalesced state")
    parser.add_argument("--eval-command", default="")
    args = parser.parse_args()

    framework_root = Path(args.framework_root).resolve()
    task_dir = framework_root / "tasks" / args.task
    manifest = json.loads((task_dir / "init" / "strategy_manifest.json").read_text())
    branch_id = "branch_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    packet_dir = task_dir / "search" / "branch_packets"
    packet_dir.mkdir(parents=True, exist_ok=True)
    doc_snippets = retrieve(framework_root, args.query)

    packet = {
        "branch_id": branch_id,
        "task": args.task,
        "target_gpu": manifest.get("target_gpu"),
        "parent_variant": args.parent_variant or manifest.get("root_solution"),
        "strategy": args.strategy,
        "hypothesis": args.hypothesis,
        "allowed_files": ["solution/kernel.cu", "solution JSON source content"],
        "forbidden_changes": manifest.get("forbidden_strategies", []),
        "skills": manifest.get("required_skills", []),
        "relevant_skills": manifest.get("required_skills", []),
        "doc_snippets": doc_snippets,
        "code_examples": [manifest.get("root_solution")],
        "eval_command": args.eval_command
        or "python3 ako4all_v2_framework/agent/benchmark_gdn_decode_candidate.py --workspace <workspace> --candidate-json <candidate_json> --baseline-solution <baseline_solution> --batch-sizes <batch_sizes> --warmup <warmup> --iters <iters> --out-json <out_json>",
        "eval_commands": [
            args.eval_command
            or "python3 ako4all_v2_framework/agent/benchmark_gdn_decode_candidate.py --workspace <workspace> --candidate-json <candidate_json> --baseline-solution <baseline_solution> --batch-sizes <batch_sizes> --warmup <warmup> --iters <iters> --out-json <out_json>",
            "flashinfer-bench run --local smoke_dataset --definitions <definition> --solutions <candidate>",
        ],
        "success_criteria": [
            "correctness passes",
            "latency improves on target workloads",
            "no official contract violation",
        ],
    }
    json_path = packet_dir / f"{branch_id}.json"
    md_path = packet_dir / f"{branch_id}.md"
    json_path.write_text(json.dumps(packet, indent=2, ensure_ascii=False))
    md_path.write_text(render_md(packet))
    print(json_path)


def render_md(packet: dict) -> str:
    lines = [
        f"# Branch Packet: {packet['branch_id']}",
        "",
        f"Task: `{packet['task']}`",
        f"Parent variant: `{packet['parent_variant']}`",
        "",
        "## Hypothesis",
        "",
        packet["hypothesis"],
        "",
        "## Skills",
    ]
    for skill in packet["skills"]:
        lines.append(f"- `{skill}`")
    lines.extend(["", "## Doc Snippets"])
    for item in packet["doc_snippets"][:8]:
        lines.append(f"- `{item['path']}:{item['line']}` {item['snippet']}")
    lines.extend(["", "## Forbidden Changes"])
    for item in packet["forbidden_changes"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Eval Command", "", f"`{packet['eval_command']}`", "", "## Success Criteria"])
    for item in packet["success_criteria"]:
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
