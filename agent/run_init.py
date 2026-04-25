#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


TASK_TO_DEF_PATH = {
    "gdn_decode_qk4_v8_d128_k_last": "smoke_dataset/definitions/gdn/gdn_decode_qk4_v8_d128_k_last.json",
    "gdn_prefill_qk4_v8_d128_k_last": "smoke_dataset/definitions/gdn/gdn_prefill_qk4_v8_d128_k_last.json",
}

TASK_TO_ROOT_SOLUTION = {
    "gdn_decode_qk4_v8_d128_k_last": "gdn_decode_cuda_warp8",
    "gdn_prefill_qk4_v8_d128_k_last": "gdn_prefill_cuda_warp8",
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def task_kind(task: str) -> str:
    if "prefill" in task:
        return "prefill"
    if "decode" in task:
        return "decode"
    return "unknown"


def build_strategy_manifest(task: str, definition: dict, solution_name: str) -> dict:
    kind = task_kind(task)
    if kind == "decode":
        bottleneck = {
            "primary": "memory_bound_state_traffic",
            "secondary": ["launch_overhead_small_batch", "reduction_overhead"],
        }
        strategies = [
            {
                "id": "warp_row_mapping",
                "description": "One warp owns one K=128 state row.",
                "expected_code_markers": ["WARP_SIZE", "ROWS_PER_BLOCK", "warp_sum", "lane", "warp"],
                "expected_behavior": ["B=16/B=32 should improve over naive", "state/output correctness passes"],
            },
            {
                "id": "flashinfer_bench_contract",
                "description": "Keep official DPS run signature and output dtypes.",
                "expected_code_markers": ["PYBIND11_MODULE", "torch::Tensor output", "torch::Tensor new_state"],
            },
        ]
    elif kind == "prefill":
        bottleneck = {
            "primary": "recurrent_state_update",
            "secondary": ["varlen_scheduling", "chunkwise_scan_missing"],
        }
        strategies = [
            {
                "id": "warp_row_recurrent_baseline",
                "description": "One warp owns one state row through the token loop.",
                "expected_code_markers": ["WARP_SIZE", "ROWS_PER_BLOCK", "warp_sum", "for (int t = seq_start"],
                "expected_behavior": ["longer synthetic sequences should improve over naive"],
            },
            {
                "id": "future_chunkwise_prefill",
                "description": "Prepare for chunkwise recurrence search after recurrent baseline.",
                "expected_code_markers": ["cu_seqlens", "seq_start", "seq_end"],
            },
        ]
    else:
        bottleneck = {"primary": "unknown", "secondary": []}
        strategies = []

    return {
        "task": task,
        "definition_summary": {
            "name": definition.get("name"),
            "op_type": definition.get("op_type"),
            "tags": definition.get("tags", []),
            "axes": definition.get("axes", {}),
        },
        "target_gpu": {"name": "B200", "sm": "sm_100a"},
        "root_solution": solution_name,
        "bottleneck_model": bottleneck,
        "correctness_constraints": [
            "preserve official shapes",
            "preserve official dtypes",
            "preserve k-last state layout [*,H,V,K]",
            "preserve destination-passing style",
            "do not trust benchmark numbers not produced by scripts",
        ],
        "injected_strategies": strategies,
        "forbidden_strategies": [
            "split state update into multiple kernels unless explicitly benchmarking that path",
            "change output dtype",
            "change new_state dtype",
            "change run signature",
        ],
        "required_skills": [
            "workflow/init_base_strategy_injection.md",
            "workflow/ncu_guided_micro_tuning.md",
            "search/doc_retrieval_and_self_reflection.md",
            "operator/gdn_decode_memory_bound.md" if kind == "decode" else "operator/gdn_prefill_chunkwise.md",
            "operator/cutlass_cute_kernel_design.md",
            "hardware/ptx_isa_retrieval.md",
            "hardware/b200_ncu_interpretation.md",
            "hardware/ncu_metric_thresholds_b200.md",
            "hardware/sm100_tensor_core_and_tma.md",
            "flashinfer_bench/gdn_task_contract.md",
            "debugging/flashinfer_bench_correctness_debug.md",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize AKO4ALL-v2 task strategy.")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--workspace", default="/root/mlsys_flashinfer_challenge")
    parser.add_argument("--task", required=True)
    args = parser.parse_args()

    framework_root = Path(args.framework_root).resolve()
    workspace = Path(args.workspace).resolve()
    task_dir = framework_root / "tasks" / args.task
    init_dir = task_dir / "init"
    search_dir = task_dir / "search"
    init_dir.mkdir(parents=True, exist_ok=True)
    search_dir.mkdir(parents=True, exist_ok=True)

    def_path = workspace / TASK_TO_DEF_PATH.get(args.task, "")
    if not def_path.exists():
        raise FileNotFoundError(f"definition not found: {def_path}")
    definition = load_json(def_path)
    root_solution = TASK_TO_ROOT_SOLUTION.get(args.task, "")
    manifest = build_strategy_manifest(args.task, definition, root_solution)

    (init_dir / "strategy_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    (init_dir / "injection_plan.md").write_text(render_injection_plan(manifest))
    (init_dir / "strategy_lock.json").write_text(
        json.dumps(
            {
                "task": args.task,
                "root_solution": root_solution,
                "status": "initialized",
                "next_required_step": "verify_injection",
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    root_node = {
        "nodes": [
            {
                "node_id": "root",
                "parent_id": None,
                "task": args.task,
                "solution": root_solution,
                "status": "initialized",
                "strategies": [x["id"] for x in manifest["injected_strategies"]],
            }
        ],
        "frontier": ["root"],
    }
    (search_dir / "tree.json").write_text(json.dumps(root_node, indent=2, ensure_ascii=False))
    print(init_dir / "strategy_manifest.json")


def render_injection_plan(manifest: dict) -> str:
    lines = [
        f"# Injection Plan: {manifest['task']}",
        "",
        f"Root solution: `{manifest['root_solution']}`",
        "",
        "## Bottleneck Model",
        "",
        f"- primary: `{manifest['bottleneck_model']['primary']}`",
        f"- secondary: `{manifest['bottleneck_model']['secondary']}`",
        "",
        "## Strategies",
    ]
    for strategy in manifest["injected_strategies"]:
        lines.append(f"- `{strategy['id']}`: {strategy['description']}")
        markers = strategy.get("expected_code_markers", [])
        if markers:
            lines.append(f"  markers: `{markers}`")
    lines.extend(["", "## Forbidden", ""])
    for item in manifest["forbidden_strategies"]:
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
