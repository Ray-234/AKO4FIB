#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def log(message: str) -> None:
    print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def safe_name(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip())
    return text.strip("_") or "candidate"


def parse_candidate_spec(spec: str) -> dict[str, Any]:
    if ":" not in spec:
        raise ValueError(f"candidate spec must be STRATEGY:/path/to/solution.json, got: {spec}")
    strategy, raw_path = spec.split(":", 1)
    strategy = strategy.strip()
    path = Path(raw_path.strip()).expanduser().resolve()
    if not strategy:
        raise ValueError(f"candidate strategy is empty in spec: {spec}")
    if not path.exists():
        raise FileNotFoundError(f"candidate json not found: {path}")
    payload = load_json(path)
    name = str(payload.get("name", "")).strip()
    if not name:
        raise ValueError(f"candidate solution missing name: {path}")
    return {
        "strategy": strategy,
        "candidate_json": str(path),
        "solution_name": name,
        "definition": payload.get("definition"),
    }


def parse_batch_sizes(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("batch sizes cannot be empty")
    return values


def run_command(cmd: list[str], log_path: Path, timeout: int | None = None) -> tuple[int, str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log(f"run: {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        check=False,
    )
    log_path.write_text(proc.stdout)
    return proc.returncode, proc.stdout


def finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def speedups(metrics: dict[str, Any]) -> list[float]:
    raw = metrics.get("speedup_by_batch") or {}
    values: list[float] = []
    for value in raw.values():
        number = finite_float(value)
        if number is not None:
            values.append(number)
    return values


def worst_batch_speedup(metrics: dict[str, Any]) -> float | None:
    values = speedups(metrics)
    return min(values) if values else None


def result_sort_key(entry: dict[str, Any]) -> tuple[int, int, float, float]:
    metrics = entry.get("final_metrics") or entry.get("primary_metrics") or {}
    correctness = 1 if metrics.get("correctness_ok") else 0
    kept = 1 if metrics.get("decision") == "keep" else 0
    geo = finite_float(metrics.get("geomean_speedup")) or -1.0
    worst = worst_batch_speedup(metrics) or -1.0
    return (correctness, kept, geo, worst)


def metrics_summary(metrics: dict[str, Any] | None) -> dict[str, Any]:
    if not metrics:
        return {
            "compile_ok": None,
            "correctness_ok": None,
            "decision": None,
            "reason": None,
            "geomean_speedup": None,
            "worst_batch_speedup": None,
            "latency_by_batch": {},
            "speedup_by_batch": {},
        }
    return {
        "compile_ok": metrics.get("compile_ok"),
        "correctness_ok": metrics.get("correctness_ok"),
        "decision": metrics.get("decision"),
        "reason": metrics.get("reason"),
        "geomean_speedup": metrics.get("geomean_speedup"),
        "worst_batch_speedup": worst_batch_speedup(metrics),
        "max_output_abs": metrics.get("max_output_abs"),
        "max_state_abs": metrics.get("max_state_abs"),
        "latency_by_batch": metrics.get("latency_by_batch") or {},
        "speedup_by_batch": metrics.get("speedup_by_batch") or {},
    }


def run_benchmark(
    *,
    framework_root: Path,
    workspace: Path,
    baseline_solution: str,
    candidate_json: Path,
    batch_sizes: str,
    warmup: int,
    iters: int,
    repeats: int,
    min_accept_speedup: float,
    min_batch_speedup: float,
    out_json: Path,
    log_path: Path,
    timeout: int | None,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(framework_root / "agent" / "benchmark_gdn_decode_candidate.py"),
        "--workspace",
        str(workspace),
        "--candidate-json",
        str(candidate_json),
        "--baseline-solution",
        baseline_solution,
        "--batch-sizes",
        batch_sizes,
        "--warmup",
        str(warmup),
        "--iters",
        str(iters),
        "--repeats",
        str(repeats),
        "--min-accept-speedup",
        str(min_accept_speedup),
        "--min-batch-speedup",
        str(min_batch_speedup),
        "--out-json",
        str(out_json),
    ]
    code, _ = run_command(cmd, log_path, timeout=timeout)
    if out_json.exists():
        payload = load_json(out_json)
    else:
        payload = {
            "compile_ok": False,
            "correctness_ok": False,
            "decision": "reject",
            "reason": f"benchmark command failed without metrics, returncode={code}",
        }
        write_json(out_json, payload)
    payload["command_returncode"] = code
    return payload


def update_search_tree(
    *,
    framework_root: Path,
    task: str,
    strategy: str,
    candidate_json: Path,
    metrics_json: Path,
    parent_solution: str,
    log_path: Path,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(framework_root / "agent" / "update_search_tree.py"),
        "--framework-root",
        str(framework_root),
        "--task",
        task,
        "--strategy",
        strategy,
        "--candidate-json",
        str(candidate_json),
        "--metrics-json",
        str(metrics_json),
        "--parent-solution",
        parent_solution,
    ]
    code, stdout = run_command(cmd, log_path)
    try:
        payload = json.loads(stdout[stdout.rfind("{") :]) if "{" in stdout else {}
    except json.JSONDecodeError:
        payload = {}
    payload["returncode"] = code
    return payload


def render_report(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Multi-Strategy Explorer Report")
    lines.append("")
    lines.append(f"created_at: {summary['created_at']}")
    lines.append(f"task: {summary['task']}")
    lines.append(f"baseline_solution: {summary['baseline_solution']}")
    lines.append(f"batch_sizes: {','.join(map(str, summary['batch_sizes']))}")
    lines.append(f"dry_run: {summary['dry_run']}")
    lines.append("")
    lines.append("## Ranking")
    lines.append("")
    lines.append("| rank | strategy | solution | correct | decision | geomean | worst_batch | reason |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for idx, entry in enumerate(summary["ranked_results"], 1):
        metrics = entry.get("final_summary") or {}
        geomean = metrics.get("geomean_speedup")
        worst = metrics.get("worst_batch_speedup")
        geomean_text = f"{geomean:.6f}" if isinstance(geomean, float) else str(geomean)
        worst_text = f"{worst:.6f}" if isinstance(worst, float) else str(worst)
        reason = str(metrics.get("reason") or "").replace("|", "/")[:180]
        lines.append(
            "| "
            f"{idx} | {entry['strategy']} | {entry['solution_name']} | "
            f"{metrics.get('correctness_ok')} | {metrics.get('decision')} | "
            f"{geomean_text} | {worst_text} | {reason} |"
        )
    lines.append("")
    lines.append("## Batch Details")
    lines.append("")
    for entry in summary["ranked_results"]:
        metrics = entry.get("final_summary") or {}
        lines.append(f"### {entry['strategy']} / {entry['solution_name']}")
        lines.append("")
        lines.append("| batch | baseline_ms | candidate_ms | speedup |")
        lines.append("| --- | ---: | ---: | ---: |")
        latencies = metrics.get("latency_by_batch") or {}
        batch_speedups = metrics.get("speedup_by_batch") or {}
        for batch in summary["batch_sizes"]:
            key = str(batch)
            latency = latencies.get(key) or {}
            baseline_ms = latency.get("baseline_ms")
            candidate_ms = latency.get("candidate_ms")
            speedup = batch_speedups.get(key)
            baseline_text = f"{baseline_ms:.6f}" if isinstance(baseline_ms, float) else str(baseline_ms)
            candidate_text = f"{candidate_ms:.6f}" if isinstance(candidate_ms, float) else str(candidate_ms)
            speedup_text = f"{speedup:.6f}" if isinstance(speedup, float) else str(speedup)
            lines.append(f"| {batch} | {baseline_text} | {candidate_text} | {speedup_text} |")
        lines.append("")
    rec = summary.get("recommended_commit_candidate")
    lines.append("## Recommendation")
    lines.append("")
    if rec:
        lines.append(
            "建议进入 commit 审核: "
            f"{rec['solution_name']} ({rec['strategy']}), geomean={rec['geomean_speedup']:.6f}x."
        )
    else:
        lines.append("本轮没有满足 correctness、geomean 和 batch regression 门槛的候选。")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run multiple GDN decode strategy candidates and rank/retest them.")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--baseline-solution", required=True)
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        help="Candidate spec STRATEGY:/abs/path/solution.json. Repeat for parallel strategy lanes.",
    )
    parser.add_argument("--batch-sizes", default="1,8,32")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--retest-top-k", type=int, default=0)
    parser.add_argument("--retest-iters", type=int)
    parser.add_argument("--retest-repeats", type=int)
    parser.add_argument("--min-accept-speedup", type=float, default=1.005)
    parser.add_argument("--min-batch-speedup", type=float, default=0.99)
    parser.add_argument("--benchmark-timeout", type=int, default=720)
    parser.add_argument("--report-dir")
    parser.add_argument("--update-search-tree", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Parse candidates and write planned outputs without benchmarking.")
    args = parser.parse_args()

    framework_root = Path(args.framework_root).resolve()
    workspace = Path(args.workspace).resolve()
    batch_sizes = parse_batch_sizes(args.batch_sizes)
    if not args.candidate:
        raise ValueError("at least one --candidate is required")

    candidates = [parse_candidate_spec(spec) for spec in args.candidate]
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir = (
        Path(args.report_dir).resolve()
        if args.report_dir
        else framework_root / "reports" / f"multi_strategy_explorer_{timestamp}"
    )
    report_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates, 1):
        strategy = candidate["strategy"]
        solution_name = candidate["solution_name"]
        stem = f"{index:02d}_{safe_name(strategy)}_{safe_name(solution_name)}"
        candidate_json = Path(candidate["candidate_json"])
        entry: dict[str, Any] = {
            **candidate,
            "primary_metrics_json": str(report_dir / f"{stem}_primary.json"),
            "primary_log": str(report_dir / f"{stem}_primary.log"),
        }
        if args.dry_run:
            entry["primary_metrics"] = {
                "compile_ok": None,
                "correctness_ok": None,
                "decision": "dry_run",
                "reason": "dry run; benchmark not executed",
                "geomean_speedup": None,
                "speedup_by_batch": {},
                "latency_by_batch": {},
            }
        else:
            log(f"primary benchmark {index}/{len(candidates)}: {strategy} / {solution_name}")
            primary_json = Path(entry["primary_metrics_json"])
            entry["primary_metrics"] = run_benchmark(
                framework_root=framework_root,
                workspace=workspace,
                baseline_solution=args.baseline_solution,
                candidate_json=candidate_json,
                batch_sizes=args.batch_sizes,
                warmup=args.warmup,
                iters=args.iters,
                repeats=args.repeats,
                min_accept_speedup=args.min_accept_speedup,
                min_batch_speedup=args.min_batch_speedup,
                out_json=primary_json,
                log_path=Path(entry["primary_log"]),
                timeout=args.benchmark_timeout,
            )
            if args.update_search_tree:
                entry["primary_tree_update"] = update_search_tree(
                    framework_root=framework_root,
                    task=args.task,
                    strategy=strategy,
                    candidate_json=candidate_json,
                    metrics_json=primary_json,
                    parent_solution=args.baseline_solution,
                    log_path=report_dir / f"{stem}_primary_tree_update.log",
                )
        entry["final_metrics"] = entry["primary_metrics"]
        results.append(entry)

    retest_pool = sorted(results, key=result_sort_key, reverse=True)[: max(0, args.retest_top_k)]
    if not args.dry_run:
        for entry in retest_pool:
            primary_metrics = entry.get("primary_metrics") or {}
            if not primary_metrics.get("correctness_ok"):
                continue
            strategy = entry["strategy"]
            solution_name = entry["solution_name"]
            stem = f"retest_{safe_name(strategy)}_{safe_name(solution_name)}"
            log(f"retest: {strategy} / {solution_name}")
            retest_json = report_dir / f"{stem}.json"
            entry["retest_metrics_json"] = str(retest_json)
            entry["retest_log"] = str(report_dir / f"{stem}.log")
            entry["retest_metrics"] = run_benchmark(
                framework_root=framework_root,
                workspace=workspace,
                baseline_solution=args.baseline_solution,
                candidate_json=Path(entry["candidate_json"]),
                batch_sizes=args.batch_sizes,
                warmup=args.warmup,
                iters=args.retest_iters or args.iters,
                repeats=args.retest_repeats or args.repeats,
                min_accept_speedup=args.min_accept_speedup,
                min_batch_speedup=args.min_batch_speedup,
                out_json=retest_json,
                log_path=Path(entry["retest_log"]),
                timeout=args.benchmark_timeout,
            )
            entry["final_metrics"] = entry["retest_metrics"]
            if args.update_search_tree:
                entry["retest_tree_update"] = update_search_tree(
                    framework_root=framework_root,
                    task=args.task,
                    strategy=f"{strategy}_retest",
                    candidate_json=Path(entry["candidate_json"]),
                    metrics_json=retest_json,
                    parent_solution=args.baseline_solution,
                    log_path=report_dir / f"{stem}_tree_update.log",
                )

    ranked = sorted(results, key=result_sort_key, reverse=True)
    for entry in ranked:
        entry["primary_summary"] = metrics_summary(entry.get("primary_metrics"))
        entry["retest_summary"] = metrics_summary(entry.get("retest_metrics")) if entry.get("retest_metrics") else None
        entry["final_summary"] = metrics_summary(entry.get("final_metrics"))

    recommended: dict[str, Any] | None = None
    for entry in ranked:
        metrics = entry.get("final_summary") or {}
        if metrics.get("decision") == "keep" and metrics.get("correctness_ok"):
            recommended = {
                "strategy": entry["strategy"],
                "solution_name": entry["solution_name"],
                "candidate_json": entry["candidate_json"],
                "geomean_speedup": float(metrics["geomean_speedup"]),
                "worst_batch_speedup": metrics.get("worst_batch_speedup"),
            }
            break

    summary = {
        "created_at": dt.datetime.now().isoformat(),
        "framework_root": str(framework_root),
        "workspace": str(workspace),
        "task": args.task,
        "baseline_solution": args.baseline_solution,
        "batch_sizes": batch_sizes,
        "thresholds": {
            "min_accept_speedup": args.min_accept_speedup,
            "min_batch_speedup": args.min_batch_speedup,
        },
        "dry_run": bool(args.dry_run),
        "update_search_tree": bool(args.update_search_tree),
        "candidate_count": len(candidates),
        "ranked_results": ranked,
        "recommended_commit_candidate": recommended,
    }
    summary_path = report_dir / "multi_strategy_summary.json"
    report_path = report_dir / "MULTI_STRATEGY_REPORT_CN.md"
    write_json(summary_path, summary)
    write_text(report_path, render_report(summary))
    log(f"summary: {summary_path}")
    log(f"report: {report_path}")
    print(json.dumps({"summary_json": str(summary_path), "report_md": str(report_path), "recommended_commit_candidate": recommended}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
