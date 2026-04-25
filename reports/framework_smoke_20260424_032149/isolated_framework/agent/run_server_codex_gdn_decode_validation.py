#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
from typing import Any

import torch

from flashinfer_bench.compile import BuilderRegistry
from flashinfer_bench.data import TraceSet


ROOT = pathlib.Path("/root/mlsys_flashinfer_challenge")
FRAMEWORK_ROOT = ROOT / "ako4all_v2_framework"
SOLUTION_DIR = ROOT / "smoke_dataset" / "solutions" / "cuda_gdn"
TASK_NAME = "gdn_decode_qk4_v8_d128_k_last"
BASELINE_NAME = "gdn_decode_cuda_warp8"
BATCH_SIZES = [1, 8, 32, 128]


def load_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: pathlib.Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def make_candidate_source(baseline_source: str) -> str:
    source = baseline_source
    source = source.replace(
        "__global__ void gdn_decode_warp8_kernel(",
        "__global__ void\n__launch_bounds__(ROWS_PER_BLOCK * WARP_SIZE, 2)\ngdn_decode_warp8_kernel(",
        1,
    )
    source = source.replace(
        "  const float new_v = beta * v_val + (1.0f - beta) * old_v;\n\n  float out_partial = 0.0f;\n",
        "  const float new_v = beta * v_val + (1.0f - beta) * old_v;\n"
        "  const float delta_v = new_v - old_v;\n\n"
        "  float out_partial = 0.0f;\n",
        1,
    )
    source = source.replace(
        "    const float state_remove = k_vals[i] * old_v;\n"
        "    const float state_update = k_vals[i] * new_v;\n"
        "    const float ns = old_states[i] - state_remove + state_update;\n",
        "    const float ns = fmaf(k_vals[i], delta_v, old_states[i]);\n",
        1,
    )
    if "__launch_bounds__" not in source or "const float delta_v = new_v - old_v;" not in source:
        raise RuntimeError("candidate transform failed")
    if "const float ns = fmaf(k_vals[i], delta_v, old_states[i]);" not in source:
        raise RuntimeError("fmaf transform failed")
    return source


def make_candidate_json(candidate_name: str) -> dict[str, Any]:
    baseline_path = SOLUTION_DIR / f"{BASELINE_NAME}.json"
    baseline = load_json(baseline_path)
    candidate = json.loads(json.dumps(baseline))
    candidate["name"] = candidate_name
    candidate["author"] = "server-codex"
    candidate["description"] = (
        "Server Codex validation candidate. Base=gdn_decode_cuda_warp8. "
        "Transforms=['fma_update', 'launch_bounds']."
    )
    candidate["sources"][0]["content"] = make_candidate_source(candidate["sources"][0]["content"])
    return candidate


def make_inputs(batch_size: int, device: str = "cuda:0") -> list[Any]:
    torch.manual_seed(20260423 + batch_size)
    q = torch.randn((batch_size, 1, 4, 128), device=device, dtype=torch.bfloat16)
    k = torch.randn((batch_size, 1, 4, 128), device=device, dtype=torch.bfloat16)
    v = torch.randn((batch_size, 1, 8, 128), device=device, dtype=torch.bfloat16)
    state = torch.randn((batch_size, 8, 128, 128), device=device, dtype=torch.float32)
    A_log = torch.randn((8,), device=device, dtype=torch.float32)
    a = torch.randn((batch_size, 1, 8), device=device, dtype=torch.bfloat16)
    dt_bias = torch.randn((8,), device=device, dtype=torch.float32)
    b = torch.randn((batch_size, 1, 8), device=device, dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(128.0)
    return [q, k, v, state, A_log, a, dt_bias, b, scale]


def allocate_decode_outputs(batch_size: int, device: str = "cuda:0") -> list[torch.Tensor]:
    return [
        torch.empty((batch_size, 1, 8, 128), device=device, dtype=torch.bfloat16),
        torch.empty((batch_size, 8, 128, 128), device=device, dtype=torch.float32),
    ]


def time_cuda(fn, warmup: int = 10, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end) / iters)


def max_abs_pair(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def geomean(values: list[float]) -> float:
    if not values:
        return float("nan")
    return float(math.exp(sum(math.log(v) for v in values) / len(values)))


def write_report(
    report_path: pathlib.Path,
    *,
    timestamp: str,
    candidate_name: str,
    candidate_path: pathlib.Path,
    compile_records: dict[str, Any],
    benchmark_rows: list[dict[str, Any]],
    geomean_speedup: float | None,
    summary: str,
    failure_reason: str | None = None,
) -> None:
    lines = [
        "# Server Codex GDN Decode Validation",
        "",
        f"- created_at: `{timestamp}`",
        f"- task: `{TASK_NAME}`",
        f"- baseline: `{BASELINE_NAME}`",
        f"- candidate: `{candidate_name}`",
        f"- candidate_json: `{candidate_path}`",
        "",
        "## Build Records",
        "",
        f"- `{BASELINE_NAME}`: `{compile_records.get(BASELINE_NAME)}`",
        f"- `{candidate_name}`: `{compile_records.get(candidate_name)}`",
        "",
    ]
    if failure_reason is not None:
        lines.extend(
            [
                "## Failure",
                "",
                "```text",
                failure_reason.strip(),
                "```",
                "",
            ]
        )
    if benchmark_rows:
        lines.extend(
            [
                "## Benchmark Summary",
                "",
                "| B | baseline_ms | candidate_ms | speedup | output_max_abs | state_max_abs |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in benchmark_rows:
            lines.append(
                f"| {row['batch_size']} | {row['baseline_ms']:.6f} | {row['candidate_ms']:.6f} "
                f"| {row['speedup']:.6f} | {row['output_max_abs']:.8g} | {row['state_max_abs']:.8g} |"
            )
        lines.extend(
            [
                "",
                f"- geomean speedup: `{geomean_speedup:.6f}`" if geomean_speedup is not None else "- geomean speedup: `n/a`",
                "",
            ]
        )
    lines.extend(["## Summary", "", summary.strip(), ""])
    report_path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timestamp", required=True)
    args = parser.parse_args()

    timestamp = args.timestamp
    report_dir = FRAMEWORK_ROOT / "reports" / f"server_codex_gdn_decode_{timestamp}"
    report_dir.mkdir(parents=True, exist_ok=True)

    candidate_name = f"gdn_decode_server_codex_{timestamp}_fma_launchbounds_warp8"
    candidate_path = SOLUTION_DIR / f"{candidate_name}.json"

    trajectory: dict[str, Any] = {
        "created_at": timestamp,
        "task": TASK_NAME,
        "baseline": BASELINE_NAME,
        "candidate": candidate_name,
        "candidate_json": str(candidate_path),
        "steps": [],
        "compile_records": {},
        "benchmarks": [],
    }

    candidate = make_candidate_json(candidate_name)
    write_json(candidate_path, candidate)
    trajectory["steps"].append(
        {
            "step": "create_candidate_json",
            "status": "ok",
            "path": str(candidate_path),
            "transforms": ["fma_update", "launch_bounds"],
        }
    )
    write_json(report_dir / "trajectory.json", trajectory)

    ts = TraceSet.from_path(str(ROOT / "smoke_dataset"))
    definition = ts.definitions[TASK_NAME]
    registry = BuilderRegistry.get_instance()

    compile_records: dict[str, Any] = {}
    benchmark_rows: list[dict[str, Any]] = []
    geomean_speedup: float | None = None
    failure_reason: str | None = None
    started_at = time.time()

    try:
        baseline_runner = registry.build(definition, ts._solution_by_name[BASELINE_NAME])
        compile_records[BASELINE_NAME] = True
        trajectory["steps"].append({"step": "build_baseline", "status": "ok"})
    except Exception as exc:  # noqa: BLE001
        compile_records[BASELINE_NAME] = False
        failure_reason = f"Baseline build failed: {exc}"
        trajectory["steps"].append(
            {"step": "build_baseline", "status": "error", "error": str(exc)}
        )
        trajectory["compile_records"] = compile_records
        trajectory["elapsed_seconds"] = time.time() - started_at
        write_json(report_dir / "trajectory.json", trajectory)
        summary = (
            f"候选 `{candidate_name}` 已创建，但 baseline `{BASELINE_NAME}` 编译失败，无法继续对比。"
        )
        write_report(
            report_dir / "REPORT.md",
            timestamp=timestamp,
            candidate_name=candidate_name,
            candidate_path=candidate_path,
            compile_records=compile_records,
            benchmark_rows=benchmark_rows,
            geomean_speedup=geomean_speedup,
            summary=summary,
            failure_reason=failure_reason,
        )
        return

    ts = TraceSet.from_path(str(ROOT / "smoke_dataset"))
    try:
        candidate_runner = registry.build(definition, ts._solution_by_name[candidate_name])
        compile_records[candidate_name] = True
        trajectory["steps"].append({"step": "build_candidate", "status": "ok"})
    except Exception as exc:  # noqa: BLE001
        compile_records[candidate_name] = False
        failure_reason = f"Candidate build failed: {exc}"
        trajectory["steps"].append(
            {"step": "build_candidate", "status": "error", "error": str(exc)}
        )
        trajectory["compile_records"] = compile_records
        trajectory["elapsed_seconds"] = time.time() - started_at
        write_json(report_dir / "trajectory.json", trajectory)
        summary = (
            f"候选 `{candidate_name}` 编译失败，已按要求停止，未继续发散搜索。"
        )
        write_report(
            report_dir / "REPORT.md",
            timestamp=timestamp,
            candidate_name=candidate_name,
            candidate_path=candidate_path,
            compile_records=compile_records,
            benchmark_rows=benchmark_rows,
            geomean_speedup=geomean_speedup,
            summary=summary,
            failure_reason=failure_reason,
        )
        return

    for batch_size in BATCH_SIZES:
        inputs = make_inputs(batch_size)
        baseline_outputs = allocate_decode_outputs(batch_size)
        candidate_outputs = allocate_decode_outputs(batch_size)

        def run_baseline() -> None:
            baseline_runner.call_destination_passing(*inputs, *baseline_outputs)

        def run_candidate() -> None:
            candidate_runner.call_destination_passing(*inputs, *candidate_outputs)

        run_baseline()
        run_candidate()
        torch.cuda.synchronize()

        baseline_ms = time_cuda(run_baseline)
        candidate_ms = time_cuda(run_candidate)
        output_max_abs = max_abs_pair(candidate_outputs[0], baseline_outputs[0])
        state_max_abs = max_abs_pair(candidate_outputs[1], baseline_outputs[1])
        speedup = baseline_ms / candidate_ms

        row = {
            "batch_size": batch_size,
            "baseline_ms": baseline_ms,
            "candidate_ms": candidate_ms,
            "speedup": speedup,
            "output_max_abs": output_max_abs,
            "state_max_abs": state_max_abs,
        }
        benchmark_rows.append(row)
        trajectory["benchmarks"].append(row)
        print(
            f"B={batch_size:>3} baseline={baseline_ms:.6f} ms "
            f"candidate={candidate_ms:.6f} ms speedup={speedup:.6f} "
            f"output_max_abs={output_max_abs:.8g} state_max_abs={state_max_abs:.8g}"
        )

    speedups = [row["speedup"] for row in benchmark_rows]
    geomean_speedup = geomean(speedups)
    best_row = max(benchmark_rows, key=lambda row: row["speedup"])
    worst_row = min(benchmark_rows, key=lambda row: row["speedup"])
    all_exact = all(row["output_max_abs"] == 0.0 and row["state_max_abs"] == 0.0 for row in benchmark_rows)

    summary = (
        f"候选 `{candidate_name}` 编译成功，"
        f"{'与 baseline 完全一致' if all_exact else '与 baseline 存在有限数值差异'}。"
        f" geomean speedup={geomean_speedup:.6f}，"
        f"最好 batch=B{best_row['batch_size']} ({best_row['speedup']:.6f}x)，"
        f"最差 batch=B{worst_row['batch_size']} ({worst_row['speedup']:.6f}x)。"
    )

    trajectory["compile_records"] = compile_records
    trajectory["elapsed_seconds"] = time.time() - started_at
    trajectory["best_batch"] = {
        "batch_size": best_row["batch_size"],
        "speedup": best_row["speedup"],
    }
    trajectory["worst_batch"] = {
        "batch_size": worst_row["batch_size"],
        "speedup": worst_row["speedup"],
    }
    trajectory["geomean_speedup"] = geomean_speedup
    trajectory["all_exact_match"] = all_exact
    write_json(report_dir / "trajectory.json", trajectory)
    write_report(
        report_dir / "REPORT.md",
        timestamp=timestamp,
        candidate_name=candidate_name,
        candidate_path=candidate_path,
        compile_records=compile_records,
        benchmark_rows=benchmark_rows,
        geomean_speedup=geomean_speedup,
        summary=summary,
    )


if __name__ == "__main__":
    main()
