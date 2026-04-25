#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def not_implemented_payload(task: str, candidate_json: Path, reason: str) -> dict[str, Any]:
    return {
        "task": task,
        "candidate_json": str(candidate_json),
        "compile_ok": False,
        "correctness_ok": False,
        "decision": "reject",
        "reason": reason,
        "status": "not_implemented",
    }


def resolve_python(workspace: Path) -> Path:
    candidate = workspace / ".venv" / "bin" / "python3"
    return candidate if candidate.exists() else Path(sys.executable).resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified benchmark entry for AKO4ALL-v2 AVO runtime.")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--candidate-json", required=True)
    parser.add_argument("--baseline-solution", required=True)
    parser.add_argument("--batch-sizes", default="1,8,32")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--out-json")
    args = parser.parse_args()

    framework_root = Path(args.framework_root).resolve()
    workspace = Path(args.workspace).resolve()
    candidate_json = Path(args.candidate_json).resolve()
    out_json = Path(args.out_json).resolve() if args.out_json else None
    python_bin = resolve_python(workspace)

    if args.task == "gdn_decode_qk4_v8_d128_k_last":
        cmd = [
            str(python_bin),
            str(framework_root / "agent" / "benchmark_gdn_decode_candidate.py"),
            "--workspace",
            str(workspace),
            "--candidate-json",
            str(candidate_json),
            "--baseline-solution",
            args.baseline_solution,
            "--batch-sizes",
            args.batch_sizes,
            "--warmup",
            str(args.warmup),
            "--iters",
            str(args.iters),
        ]
        if out_json:
            cmd.extend(["--out-json", str(out_json)])
        proc = subprocess.run(cmd, cwd=framework_root, text=True)
        return proc.returncode

    if args.task == "moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048":
        cmd = [
            str(python_bin),
            str(framework_root / "agent" / "benchmark_moe_candidate.py"),
            "--workspace",
            str(workspace),
            "--candidate-json",
            str(candidate_json),
            "--baseline-solution",
            args.baseline_solution,
            "--seq-lens",
            args.batch_sizes,
            "--warmup",
            str(args.warmup),
            "--iters",
            str(args.iters),
        ]
        if out_json:
            cmd.extend(["--out-json", str(out_json)])
        proc = subprocess.run(cmd, cwd=framework_root, text=True)
        return proc.returncode

    payload = not_implemented_payload(args.task, candidate_json, f"benchmark runner not implemented for task `{args.task}`")
    if out_json:
        write_json(out_json, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
