#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def solution_path(workspace: Path, solution_name: str) -> Path:
    return workspace / "smoke_dataset" / "solutions" / "cuda_gdn" / f"{solution_name}.json"


def load_solution_source(path: Path) -> str:
    data = json.loads(path.read_text())
    return "\n".join(src.get("content", "") for src in data.get("sources", []))


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify strategy injection markers.")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--workspace", default="/root/mlsys_flashinfer_challenge")
    parser.add_argument("--task", required=True)
    parser.add_argument("--solution-name")
    parser.add_argument("--solution-json")
    parser.add_argument("--json-out")
    args = parser.parse_args()

    framework_root = Path(args.framework_root).resolve()
    workspace = Path(args.workspace).resolve()
    manifest_path = framework_root / "tasks" / args.task / "init" / "strategy_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    solution_name = args.solution_name or manifest["root_solution"]
    if args.solution_json:
        source_path = Path(args.solution_json).resolve()
    else:
        source_path = solution_path(workspace, solution_name)
    src = load_solution_source(source_path)

    checks = []
    passed = True
    for strategy in manifest.get("injected_strategies", []):
        markers = strategy.get("expected_code_markers", [])
        missing = [m for m in markers if m not in src]
        ok = not missing
        passed = passed and ok
        checks.append(
            {
                "strategy_id": strategy["id"],
                "markers": markers,
                "missing": missing,
                "passed": ok,
            }
        )

    contract_checks = {
        "has_pybind": "PYBIND11_MODULE" in src,
        "has_run": "void run(" in src,
        "has_output_tensor": "torch::Tensor output" in src,
        "has_new_state_tensor": "torch::Tensor new_state" in src,
    }
    passed = passed and all(contract_checks.values())

    payload = {
        "task": args.task,
        "solution": solution_name,
        "solution_json": str(source_path),
        "passed": passed,
        "strategy_checks": checks,
        "contract_checks": contract_checks,
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.json_out:
        Path(args.json_out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
