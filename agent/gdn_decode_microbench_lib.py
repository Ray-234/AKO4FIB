#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any


SOLUTION_SUBDIR = Path("smoke_dataset/solutions/cuda_gdn")
LATEST_MICROBENCH_SUMMARY = "latest_microbench_summary.json"
LATEST_MICROBENCH_MATRIX = "latest_microbench_matrix.json"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def solution_dir(workspace: Path) -> Path:
    return workspace / SOLUTION_SUBDIR


def task_search_dir(framework_root: Path, task: str) -> Path:
    return framework_root / "tasks" / task / "search"


def task_solution_payloads(workspace: Path, task: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(solution_dir(workspace).glob("*.json")):
        try:
            payload = load_json(path)
        except Exception:  # noqa: BLE001
            continue
        if str(payload.get("definition")) != task:
            continue
        rows.append({"path": path, "payload": payload})
    return rows


def extract_rows_per_block(source: str) -> int | None:
    match = re.search(r"constexpr\s+int\s+ROWS_PER_(?:BLOCK|HEAD)\s*=\s*(\d+)\s*;", source)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    return None


def pick_latest_matching(payloads: list[dict[str, Any]], pattern: str, limit: int = 1) -> list[dict[str, Any]]:
    regex = re.compile(pattern)
    matches = [item for item in payloads if regex.search(str(item["payload"].get("name", "")))]
    matches.sort(key=lambda item: str(item["payload"].get("name", "")))
    return matches[-limit:]


def candidate_spec(
    *,
    path: Path,
    name: str,
    control_name: str,
    control_value: str,
    strategy_id: str,
    notes: str,
    source_kind: str,
) -> dict[str, Any]:
    return {
        "candidate_json": str(path),
        "candidate_solution": name,
        "control_name": control_name,
        "control_value": control_value,
        "strategy_id": strategy_id,
        "notes": notes,
        "source_kind": source_kind,
    }


def build_microbench_specs(
    *,
    workspace: Path,
    task: str,
    baseline_solution: str,
) -> list[dict[str, Any]]:
    payloads = task_solution_payloads(workspace, task)
    by_name = {str(item["payload"].get("name")): item for item in payloads}
    specs: list[dict[str, Any]] = []

    for name in ["gdn_decode_cuda_warp4", "gdn_decode_cuda_warp8", "gdn_decode_cuda_warp16"]:
        item = by_name.get(name)
        if not item or name == baseline_solution:
            continue
        source = str(item["payload"]["sources"][0]["content"])
        rows = extract_rows_per_block(source)
        specs.append(
            candidate_spec(
                path=item["path"],
                name=name,
                control_name="rows_per_block",
                control_value=str(rows if rows is not None else name),
                strategy_id="control_rows_per_block",
                notes="official warp-row mapping control",
                source_kind="official_solution",
            )
        )

    parallel_item = by_name.get("gdn_decode_cuda_parallel")
    if parallel_item and "gdn_decode_cuda_parallel" != baseline_solution:
        specs.append(
            candidate_spec(
                path=parallel_item["path"],
                name="gdn_decode_cuda_parallel",
                control_name="reduction_path",
                control_value="block_parallel",
                strategy_id="control_reduction_path",
                notes="official block-parallel reduction control",
                source_kind="official_solution",
            )
        )

    for item in pick_latest_matching(payloads, r"d03_gva_reuse", limit=1):
        specs.append(
            candidate_spec(
                path=item["path"],
                name=str(item["payload"]["name"]),
                control_name="gva_reuse",
                control_value="paired_v_heads",
                strategy_id="d03_gva_reuse",
                notes="latest discovered D03 candidate",
                source_kind="discovered_candidate",
            )
        )

    for item in pick_latest_matching(payloads, r"d05_vectorized_state_rw", limit=1):
        specs.append(
            candidate_spec(
                path=item["path"],
                name=str(item["payload"]["name"]),
                control_name="vectorized_state_io",
                control_value="float4_state_rw",
                strategy_id="d05_vectorized_state_rw",
                notes="latest discovered D05 candidate",
                source_kind="discovered_candidate",
            )
        )

    for item in pick_latest_matching(payloads, r"d09.*output|output_accum", limit=1):
        specs.append(
            candidate_spec(
                path=item["path"],
                name=str(item["payload"]["name"]),
                control_name="output_accum_path",
                control_value="fused_accum",
                strategy_id="d09_output_accum_fusion",
                notes="latest discovered D09 candidate",
                source_kind="discovered_candidate",
            )
        )

    deduped: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for spec in specs:
        if spec["candidate_solution"] in seen_names:
            continue
        seen_names.add(spec["candidate_solution"])
        deduped.append(spec)
    return deduped


def incumbent_row_value(workspace: Path, task: str, baseline_solution: str) -> str | None:
    for item in task_solution_payloads(workspace, task):
        if str(item["payload"].get("name")) != baseline_solution:
            continue
        source = str(item["payload"]["sources"][0]["content"])
        value = extract_rows_per_block(source)
        return str(value) if value is not None else None
    return None


def valid_speedup(entry: dict[str, Any], batch: str) -> float | None:
    value = (entry.get("benchmark") or {}).get("speedup_by_batch", {}).get(str(batch))
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def benchmark_ok(entry: dict[str, Any]) -> bool:
    benchmark = entry.get("benchmark") or {}
    return bool(benchmark.get("compile_ok") and benchmark.get("correctness_ok"))


def worst_batch_speedup(entry: dict[str, Any]) -> float | None:
    benchmark = entry.get("benchmark") or {}
    values: list[float] = []
    for value in (benchmark.get("speedup_by_batch") or {}).values():
        try:
            if value is not None:
                values.append(float(value))
        except (TypeError, ValueError):
            continue
    return min(values) if values else None


def strategy_bias_entry(score_delta: float, reason: str, evidence: str) -> dict[str, Any]:
    return {
        "score_delta": score_delta,
        "reason": reason,
        "evidence": evidence,
    }


def compute_strategy_bias(
    matrix: list[dict[str, Any]],
    baseline_solution: str,
    incumbent_row: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    bias: dict[str, dict[str, Any]] = {}
    recommendations: list[str] = []

    def add_bias(strategy: str, delta: float, reason: str, evidence: str) -> None:
        current = bias.get(strategy)
        if current is None:
            bias[strategy] = strategy_bias_entry(delta, reason, evidence)
        else:
            current["score_delta"] = float(current["score_delta"]) + float(delta)
            current["reason"] = f"{current['reason']} | {reason}"
            if evidence and evidence not in str(current.get("evidence")):
                current["evidence"] = f"{current.get('evidence')} | {evidence}"

    rows_family = [item for item in matrix if item.get("control_name") == "rows_per_block" and benchmark_ok(item)]
    if rows_family:
        best_by_batch: dict[str, str] = {}
        for batch in ["1", "8", "32"]:
            valid = [(item, valid_speedup(item, batch)) for item in rows_family]
            valid = [(item, value) for item, value in valid if value is not None]
            if not valid:
                continue
            valid.sort(key=lambda pair: float(pair[1]), reverse=True)
            best_by_batch[batch] = str(valid[0][0].get("control_value"))
        if len(set(best_by_batch.values())) > 1:
            add_bias(
                "d10_batch_regime_specialization",
                5.0,
                "rows_per_block control shows different winners across batch regimes",
                json.dumps(best_by_batch, ensure_ascii=False),
            )
            recommendations.append("rows_per_block winners differ by batch; favor D10 batch-regime specialization")
        best_rows = max(rows_family, key=lambda item: float((item.get("benchmark") or {}).get("geomean_speedup") or 0.0))
        if incumbent_row is not None and str(best_rows.get("control_value")) != incumbent_row:
            add_bias(
                "d11_register_pressure_control",
                1.0,
                "rows_per_block control suggests launch/register tuning remains active",
                f"best rows_per_block candidate={best_rows.get('candidate_solution')}",
            )

    families = {}
    for item in matrix:
        strategy_id = str(item.get("strategy_id") or "")
        families.setdefault(strategy_id, []).append(item)

    for strategy_id, items in families.items():
        if strategy_id == "control_reduction_path":
            valid = [item for item in items if benchmark_ok(item)]
            if valid:
                best = max(valid, key=lambda item: float((item.get("benchmark") or {}).get("geomean_speedup") or 0.0))
                batch_values = {batch: valid_speedup(best, batch) for batch in ["1", "8", "32"]}
                small_gain = max(v for v in [batch_values["1"], batch_values["8"]] if v is not None) if any(
                    v is not None for v in [batch_values["1"], batch_values["8"]]
                ) else None
                large_gain = batch_values["32"]
                if small_gain is not None and large_gain is not None and small_gain >= 1.03 and large_gain < 0.99:
                    add_bias(
                        "d10_batch_regime_specialization",
                        2.5,
                        "reduction-path control wins small/medium batch but collapses on large batch",
                        best["candidate_solution"],
                    )
                    recommendations.append("reduction-path control also shows batch split; D10 should outrank standalone fused kernels")
            continue
        if strategy_id.startswith("control_"):
            continue
        valid = [item for item in items if benchmark_ok(item)]
        all_fail_correctness = items and not valid
        evidence_name = str(items[-1].get("candidate_solution"))
        if all_fail_correctness:
            add_bias(strategy_id, -1.2, "microbench family had no correctness-passing candidate", evidence_name)
            recommendations.append(f"{strategy_id} family failed correctness in microbench")
            continue
        best = max(valid, key=lambda item: float((item.get("benchmark") or {}).get("geomean_speedup") or 0.0))
        geomean = float((best.get("benchmark") or {}).get("geomean_speedup") or 0.0)
        worst = worst_batch_speedup(best) or 0.0
        batch_values = {batch: valid_speedup(best, batch) for batch in ["1", "8", "32"]}
        small_gain = max(v for v in [batch_values["1"], batch_values["8"]] if v is not None) if any(
            v is not None for v in [batch_values["1"], batch_values["8"]]
        ) else None
        large_gain = batch_values["32"]

        if geomean > 1.005 and worst >= 0.99:
            add_bias(strategy_id, 2.0, "microbench family found an acceptance-grade candidate", best["candidate_solution"])
            recommendations.append(f"{strategy_id} has a correctness-passing candidate with acceptance-grade speedup")
        elif geomean < 1.0:
            add_bias(strategy_id, -0.8, "microbench best candidate is still below baseline geomean", best["candidate_solution"])
        if small_gain is not None and large_gain is not None and small_gain >= 1.03 and large_gain < 0.99:
            add_bias(
                "d10_batch_regime_specialization",
                1.5,
                f"{strategy_id} helps small/medium batch but regresses large batch",
                best["candidate_solution"],
            )
            recommendations.append(f"{strategy_id} shows strong batch split; favor D10 over standalone rollout")

    return bias, recommendations


def summarize_microbench(
    *,
    workspace: Path,
    task: str,
    baseline_solution: str,
    matrix: list[dict[str, Any]],
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for entry in matrix:
        grouped.setdefault(str(entry.get("control_name")), []).append(entry)

    control_results: dict[str, Any] = {}
    for control_name, entries in grouped.items():
        valid = [entry for entry in entries if benchmark_ok(entry)]
        best_valid = None
        if valid:
            best_valid = max(valid, key=lambda item: float((item.get("benchmark") or {}).get("geomean_speedup") or 0.0))
        control_results[control_name] = {
            "variant_count": len(entries),
            "valid_count": len(valid),
            "best_valid_candidate": best_valid.get("candidate_solution") if best_valid else None,
            "best_valid_geomean_speedup": (best_valid.get("benchmark") or {}).get("geomean_speedup") if best_valid else None,
        }

    strategy_bias, recommendations = compute_strategy_bias(
        matrix,
        baseline_solution,
        incumbent_row=incumbent_row_value(workspace, task, baseline_solution),
    )
    return {
        "task": task,
        "baseline_solution": baseline_solution,
        "matrix_entry_count": len(matrix),
        "control_results": control_results,
        "strategy_bias": strategy_bias,
        "recommendations": recommendations,
    }


def load_latest_microbench_summary(framework_root: Path, task: str) -> dict[str, Any] | None:
    path = task_search_dir(framework_root, task) / LATEST_MICROBENCH_SUMMARY
    if not path.exists():
        return None
    try:
        return load_json(path)
    except Exception:  # noqa: BLE001
        return None
