#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import db as avo_db
import gdn_decode_microbench_lib as microbench_lib


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def resolve_python(workspace: Path) -> Path:
    candidate = workspace / ".venv" / "bin" / "python3"
    return candidate if candidate.exists() else Path(sys.executable).resolve()


def run_command(cmd: list[str], *, cwd: Path, log_path: Path) -> subprocess.CompletedProcess[str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log_path.write_text(proc.stdout, encoding="utf-8", errors="ignore")
    return proc


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_batch_sizes(text: str) -> list[int]:
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("batch sizes cannot be empty")
    return values


def render_report(payload: dict[str, Any]) -> str:
    lines = [
        "# GDN Decode Microbench Report",
        "",
        "## Summary",
        "",
        f"- task: `{payload['task']}`",
        f"- baseline_solution: `{payload['baseline_solution']}`",
        f"- matrix_entries: `{len(payload.get('matrix', []))}`",
        "",
        "## Strategy Bias",
        "",
    ]
    strategy_bias = (payload.get("summary") or {}).get("strategy_bias") or {}
    if not strategy_bias:
        lines.append("- none")
    else:
        for strategy, item in strategy_bias.items():
            lines.append(f"- `{strategy}`: delta=`{item.get('score_delta')}`, reason={item.get('reason')}")
    lines.extend(["", "## Matrix", "", "| control | value | candidate | correctness | geomean | worst_batch | decision |", "| --- | --- | --- | ---: | ---: | ---: | --- |"])
    for entry in payload.get("matrix", []):
        benchmark = entry.get("benchmark") or {}
        worst = microbench_lib.worst_batch_speedup(entry)
        lines.append(
            f"| {entry.get('control_name')} | {entry.get('control_value')} | {entry.get('candidate_solution')} | "
            f"{benchmark.get('correctness_ok')} | {benchmark.get('geomean_speedup')} | {worst} | {benchmark.get('decision')} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run controlled GDN decode microbench experiments and summarize strategy bias.")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--baseline-solution", required=True)
    parser.add_argument("--batch-sizes", default="1,8,32")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--report-dir")
    parser.add_argument("--max-variants-per-family", type=int, default=1)
    args = parser.parse_args()

    framework_root = Path(args.framework_root).resolve()
    workspace = Path(args.workspace).resolve()
    python_bin = resolve_python(workspace)
    batch_sizes = parse_batch_sizes(args.batch_sizes)
    report_dir = Path(args.report_dir).resolve() if args.report_dir else (
        framework_root / "reports" / f"gdn_decode_microbench_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    report_dir.mkdir(parents=True, exist_ok=True)

    specs = microbench_lib.build_microbench_specs(
        workspace=workspace,
        task=args.task,
        baseline_solution=args.baseline_solution,
    )
    if not specs:
        raise RuntimeError(f"no microbench specs available for task {args.task}")

    matrix: list[dict[str, Any]] = []
    for index, spec in enumerate(specs, start=1):
        variant_dir = report_dir / f"variant_{index:03d}_{spec['candidate_solution']}"
        variant_dir.mkdir(parents=True, exist_ok=True)
        benchmark_json = variant_dir / "benchmark_result.json"
        cmd = [
            str(python_bin),
            str(framework_root / "agent" / "benchmark_gdn_decode_candidate.py"),
            "--workspace",
            str(workspace),
            "--candidate-json",
            spec["candidate_json"],
            "--baseline-solution",
            args.baseline_solution,
            "--batch-sizes",
            args.batch_sizes,
            "--warmup",
            str(args.warmup),
            "--iters",
            str(args.iters),
            "--repeats",
            str(args.repeats),
            "--min-accept-speedup",
            "1.005",
            "--min-batch-speedup",
            "0.99",
            "--out-json",
            str(benchmark_json),
        ]
        proc = run_command(cmd, cwd=framework_root, log_path=variant_dir / "benchmark.log")
        benchmark = load_json(benchmark_json) if benchmark_json.exists() else {
            "compile_ok": False,
            "correctness_ok": False,
            "decision": "reject",
            "reason": f"benchmark command failed rc={proc.returncode}",
        }
        matrix.append(
            {
                **spec,
                "report_dir": str(variant_dir),
                "benchmark_json": str(benchmark_json),
                "benchmark": benchmark,
            }
        )

    summary = {
        "created_at": dt.datetime.now().isoformat(),
        **microbench_lib.summarize_microbench(
            workspace=workspace,
            task=args.task,
            baseline_solution=args.baseline_solution,
            matrix=matrix,
        ),
    }
    payload = {
        "created_at": dt.datetime.now().isoformat(),
        "framework_root": str(framework_root),
        "workspace": str(workspace),
        "task": args.task,
        "baseline_solution": args.baseline_solution,
        "batch_sizes": batch_sizes,
        "matrix": matrix,
        "summary": summary,
        "report_dir": str(report_dir),
    }

    matrix_json = report_dir / "microbench_matrix.json"
    summary_json = report_dir / "microbench_summary.json"
    write_json(matrix_json, payload)
    write_json(summary_json, summary)
    (report_dir / "MICROBENCH_REPORT_CN.md").write_text(render_report(payload), encoding="utf-8")

    search_dir = microbench_lib.task_search_dir(framework_root, args.task)
    microbench_lib.write_json(search_dir / microbench_lib.LATEST_MICROBENCH_MATRIX, payload)
    microbench_lib.write_json(search_dir / microbench_lib.LATEST_MICROBENCH_SUMMARY, summary)

    avo_db.append_record(
        framework_root,
        "score_events",
        {
            "task": args.task,
            "event": "microbench_completed",
            "baseline_solution": args.baseline_solution,
            "report_dir": str(report_dir),
            "summary_json": str(summary_json),
            "strategy_bias": summary.get("strategy_bias"),
            "recommendations": summary.get("recommendations"),
        },
    )

    print(json.dumps({"report_dir": str(report_dir), "matrix_json": str(matrix_json), "summary_json": str(summary_json)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
