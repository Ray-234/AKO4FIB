#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from gdn_decode_candidate_lib import SUPPORTED_STRATEGIES
import strategy_planner


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def resolve_python(workspace: Path) -> Path:
    candidate = workspace / ".venv" / "bin" / "python3"
    return candidate if candidate.exists() else Path(sys.executable).resolve()


def parse_batch_sizes(text: str) -> list[int]:
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("batch sizes cannot be empty")
    return values


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            rows.append({"raw": line, "error": "invalid_jsonl"})
    return rows


def run_command(cmd: list[str], *, cwd: Path, log_path: Path, check: bool = False) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(proc.stdout)
    if check and proc.returncode != 0:
        raise RuntimeError(f"command failed rc={proc.returncode}: {' '.join(cmd)}")
    return proc


def run_command_stream(
    cmd: list[str],
    *,
    cwd: Path,
    log_path: Path,
    check: bool = False,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                text=True,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            log_file.write(f"\n[TIMEOUT] command exceeded {timeout} seconds and was terminated.\n")
            proc = subprocess.CompletedProcess(cmd, 124)
    if check and proc.returncode != 0:
        raise RuntimeError(f"command failed rc={proc.returncode}: {' '.join(cmd)}")
    return proc


def find_init_paths(framework_root: Path, task: str) -> dict[str, Path]:
    task_dir = framework_root / "tasks" / task
    return {
        "task_dir": task_dir,
        "init_dir": task_dir / "init",
        "search_dir": task_dir / "search",
        "manifest": task_dir / "init" / "strategy_manifest.json",
        "injection_plan": task_dir / "init" / "injection_plan.md",
        "strategy_lock": task_dir / "init" / "strategy_lock.json",
        "tree": task_dir / "search" / "tree.json",
        "memory": task_dir / "search" / "experiment_memory.jsonl",
    }


def ensure_init_artifacts(
    *,
    python_bin: Path,
    framework_root: Path,
    workspace: Path,
    task: str,
    iteration_dir: Path,
) -> dict[str, Any]:
    paths = find_init_paths(framework_root, task)
    required = [paths["manifest"], paths["injection_plan"], paths["strategy_lock"], paths["tree"]]
    if all(path.exists() for path in required):
        return {"status": "reused", "paths": {k: str(v) for k, v in paths.items()}}

    cmd = [
        str(python_bin),
        str(framework_root / "agent" / "run_init.py"),
        "--framework-root",
        str(framework_root),
        "--workspace",
        str(workspace),
        "--task",
        task,
    ]
    run_command(cmd, cwd=framework_root, log_path=iteration_dir / "logs" / "run_init.log", check=True)
    return {"status": "created", "paths": {k: str(v) for k, v in paths.items()}}


def verify_solution(
    *,
    python_bin: Path,
    framework_root: Path,
    workspace: Path,
    task: str,
    solution_name: str,
    solution_json: Path | None,
    out_json: Path,
    iteration_dir: Path,
    log_name: str,
) -> dict[str, Any]:
    cmd = [
        str(python_bin),
        str(framework_root / "agent" / "verify_injection.py"),
        "--framework-root",
        str(framework_root),
        "--workspace",
        str(workspace),
        "--task",
        task,
        "--solution-name",
        solution_name,
        "--json-out",
        str(out_json),
    ]
    if solution_json:
        cmd.extend(["--solution-json", str(solution_json)])
    proc = run_command(cmd, cwd=framework_root, log_path=iteration_dir / "logs" / log_name)
    if out_json.exists():
        return load_json(out_json)
    return {
        "task": task,
        "solution": solution_name,
        "passed": False,
        "error": f"verify_injection exited rc={proc.returncode} without json output",
    }


def strategy_query(strategy: str, strategy_plan: dict[str, Any] | None = None) -> str:
    if strategy_plan and strategy_plan.get("selected_query"):
        return str(strategy_plan["selected_query"])
    if strategy == "fma_launchbounds":
        return "warp row mapping fma launch bounds occupancy state traffic"
    meta = strategy_planner.STRATEGY_LIBRARY.get(strategy)
    if meta:
        return " ".join(["gdn decode", strategy, str(meta.get("mutation_id", "")), " ".join(meta.get("keywords", []))])
    return strategy.replace("_", " ")


def build_hypothesis(
    manifest: dict[str, Any],
    tree: dict[str, Any],
    history: list[dict[str, Any]],
    strategy: str,
    baseline_solution: str,
    strategy_plan: dict[str, Any] | None = None,
) -> str:
    root_bottleneck = manifest.get("bottleneck_model", {}).get("primary", "unknown")
    same_strategy = [row for row in history if row.get("strategy") == strategy]
    prior_summary = "no prior memory" if not same_strategy else f"{len(same_strategy)} prior attempts recorded"
    plan = strategy_plan or {}
    plan_bits = ""
    if plan:
        plan_bits = (
            f" Strategy planner selected `{plan.get('selected_strategy')}` / `{plan.get('selected_mutation_id')}` "
            f"from profile signals {plan.get('profile_signals')} after excluding used strategies "
            f"{plan.get('used_strategy_ids', [])}. Rationale: {plan.get('selection_rationale', [])}."
        )
    return (
        f"Root bottleneck is `{root_bottleneck}` and current parent is `{baseline_solution}`. "
        f"Use profile-doc selected strategy `{strategy}` to preserve the task contract while changing only the allowed kernel body. "
        f"Current search tree has {len(tree.get('nodes', []))} nodes and history has {len(history)} entries; {prior_summary}. "
        f"{plan_bits} "
        "Success means compile passes, correctness stays within tolerance, and measured latency beats the baseline geomean."
    )


def package_branch_packet(
    *,
    python_bin: Path,
    framework_root: Path,
    task: str,
    strategy: str,
    hypothesis: str,
    parent_variant: str,
    eval_command: str,
    iteration_dir: Path,
    strategy_plan_json: Path | None = None,
    strategy_plan: dict[str, Any] | None = None,
) -> Path:
    cmd = [
        str(python_bin),
        str(framework_root / "agent" / "package_branch_task.py"),
        "--framework-root",
        str(framework_root),
        "--task",
        task,
        "--strategy",
        strategy,
        "--hypothesis",
        hypothesis,
        "--parent-variant",
        parent_variant,
        "--query",
        strategy_query(strategy, strategy_plan),
        "--eval-command",
        eval_command,
    ]
    if strategy_plan_json:
        cmd.extend(["--strategy-plan-json", str(strategy_plan_json)])
    proc = run_command(cmd, cwd=framework_root, log_path=iteration_dir / "logs" / "package_branch_task.log", check=True)
    path_text = proc.stdout.strip().splitlines()[-1].strip()
    packet_path = Path(path_text).resolve()
    if not packet_path.exists():
        raise FileNotFoundError(f"branch packet not found: {packet_path}")
    return packet_path


def synthetic_benchmark_failure(
    *,
    workspace: Path,
    task: str,
    baseline_solution: str,
    candidate_name: str,
    candidate_json: Path,
    batch_sizes: list[int],
    reason: str,
    error: str,
) -> dict[str, Any]:
    return {
        "workspace": str(workspace),
        "task": task,
        "baseline_solution": baseline_solution,
        "candidate_solution": candidate_name,
        "candidate_json": str(candidate_json),
        "compile_ok": False,
        "correctness_ok": False,
        "latency_by_batch": {str(b): {"baseline_ms": None, "candidate_ms": None} for b in batch_sizes},
        "speedup_by_batch": {str(b): None for b in batch_sizes},
        "geomean_speedup": None,
        "max_output_abs": None,
        "max_state_abs": None,
        "decision": "reject",
        "reason": reason,
        "error": error,
    }


def render_report(payload: dict[str, Any]) -> str:
    lines = [
        "# AKO4ALL-v2 单轮搜索实现报告",
        "",
        "## 运行摘要",
        "",
        f"- task: `{payload['task']}`",
        f"- strategy: `{payload['strategy']}`",
        f"- baseline: `{payload['baseline_solution']}`",
        f"- candidate: `{payload.get('candidate_name')}`",
        f"- decision: `{payload.get('benchmark', {}).get('decision')}`",
        f"- reason: `{payload.get('benchmark', {}).get('reason')}`",
        "",
        "## 初始化阶段",
        "",
        f"- init_status: `{payload.get('init', {}).get('status')}`",
        f"- baseline_verify_passed: `{payload.get('baseline_verify', {}).get('passed')}`",
        f"- candidate_verify_passed: `{payload.get('candidate_verify', {}).get('passed')}`",
        "",
        "## 分支任务",
        "",
        f"- branch_packet: `{payload.get('branch_packet')}`",
        f"- hypothesis: {payload.get('hypothesis')}",
        "",
        "## Benchmark 结果",
        "",
        f"- compile_ok: `{payload.get('benchmark', {}).get('compile_ok')}`",
        f"- correctness_ok: `{payload.get('benchmark', {}).get('correctness_ok')}`",
        f"- geomean_speedup: `{payload.get('benchmark', {}).get('geomean_speedup')}`",
        f"- max_output_abs: `{payload.get('benchmark', {}).get('max_output_abs')}`",
        f"- max_state_abs: `{payload.get('benchmark', {}).get('max_state_abs')}`",
        f"- benchmark_repeats: `{payload.get('benchmark', {}).get('benchmark_repeats')}`",
        "",
        "| batch | baseline_ms | candidate_ms | speedup |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for batch, latency in (payload.get("benchmark", {}).get("latency_by_batch") or {}).items():
        speedup = (payload.get("benchmark", {}).get("speedup_by_batch") or {}).get(batch)
        lines.append(
            f"| {batch} | {latency.get('baseline_ms')} | {latency.get('candidate_ms')} | {speedup} |"
        )
    lines.extend(
        [
            "",
            "## Disasm 摘要",
            "",
            f"- disasm_json: `{payload.get('disasm_json')}`",
            f"- disasm_signals: `{(payload.get('disasm') or {}).get('signals')}`",
            "",
        ]
    )
    for item in (payload.get("disasm") or {}).get("summary_lines", [])[:10]:
        lines.append(f"- {item}")
    lines.extend(
        [
            "",
            "## 搜索树写回",
            "",
            f"- tree_update: `{payload.get('tree_update', {}).get('node_id')}`",
            f"- tree_path: `{payload.get('tree_update', {}).get('tree_path')}`",
            f"- experiment_memory_path: `{payload.get('tree_update', {}).get('experiment_memory_path')}`",
            "",
            "## 产物路径",
            "",
            f"- report_dir: `{payload.get('report_dir')}`",
            f"- candidate_json: `{payload.get('candidate_json')}`",
            f"- benchmark_json: `{payload.get('benchmark_json')}`",
            f"- candidate_meta_json: `{payload.get('candidate_meta_json')}`",
            "",
            "## 当前限制",
            "",
            "- 本轮 candidate generator 仍是本地 deterministic 替身，不是真正并发 Codex 子智能体。",
            "- 当前只实装 `fma_launchbounds`，搜索树先以 append-only 方式记录节点与实验记忆。",
            "- correctness 判定采用绝对误差阈值与短 benchmark，适合 MVP 闭环，不等价于完整比赛评测。",
            "",
        ]
    )
    if payload.get("failure"):
        lines.extend(["## 失败信息", "", "```text", str(payload["failure"]).strip(), "```", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one AKO4ALL-v2 MVP search iteration.")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--baseline-solution", required=True)
    parser.add_argument("--batch-sizes", required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--report-dir")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--generator", default="deterministic")
    parser.add_argument("--fallback-generator", default="deterministic")
    parser.add_argument("--profile-json")
    parser.add_argument("--strategy-plan-json")
    parser.add_argument("--benchmark-timeout", type=int, default=600)
    parser.add_argument("--benchmark-repeats", type=int, default=1)
    parser.add_argument("--min-accept-speedup", type=float, default=1.0)
    parser.add_argument("--min-batch-speedup", type=float, default=0.0)
    args = parser.parse_args()

    if args.strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(f"unsupported strategy `{args.strategy}`")

    workspace = Path(args.workspace).resolve()
    framework_root = Path(args.framework_root).resolve()
    python_bin = resolve_python(workspace)
    batch_sizes = parse_batch_sizes(args.batch_sizes)
    report_root = Path(args.report_dir).resolve() if args.report_dir else (framework_root / "reports")
    iteration_name = f"search_iteration_{args.task}_{args.strategy}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    iteration_dir = report_root / iteration_name
    iteration_dir.mkdir(parents=True, exist_ok=True)

    benchmark_json = iteration_dir / "benchmark_result.json"
    candidate_meta_json = iteration_dir / "candidate_meta.json"
    baseline_verify_json = iteration_dir / "baseline_verify.json"
    candidate_verify_json = iteration_dir / "candidate_verify.json"
    disasm_manifest_json = iteration_dir / "disasm_manifest.json"
    disasm_summary_json = iteration_dir / "disasm_summary.json"
    report_path = iteration_dir / "SEARCH_ITERATION_REPORT_CN.md"

    payload: dict[str, Any] = {
        "task": args.task,
        "strategy": args.strategy,
        "baseline_solution": args.baseline_solution,
        "report_dir": str(iteration_dir),
        "python_bin": str(python_bin),
    }

    try:
        init_result = ensure_init_artifacts(
            python_bin=python_bin,
            framework_root=framework_root,
            workspace=workspace,
            task=args.task,
            iteration_dir=iteration_dir,
        )
        payload["init"] = init_result

        init_paths = find_init_paths(framework_root, args.task)
        manifest = load_json(init_paths["manifest"])
        tree = load_json(init_paths["tree"])
        history = load_jsonl(init_paths["memory"])
        strategy_plan = load_json(Path(args.strategy_plan_json).resolve()) if args.strategy_plan_json else {}
        payload["strategy_plan_json"] = str(Path(args.strategy_plan_json).resolve()) if args.strategy_plan_json else None
        payload["strategy_plan"] = strategy_plan

        baseline_verify = verify_solution(
            python_bin=python_bin,
            framework_root=framework_root,
            workspace=workspace,
            task=args.task,
            solution_name=args.baseline_solution,
            solution_json=None,
            out_json=baseline_verify_json,
            iteration_dir=iteration_dir,
            log_name="verify_baseline.log",
        )
        payload["baseline_verify"] = baseline_verify
        if not baseline_verify.get("passed", False):
            raise RuntimeError(f"baseline injection verification failed: {baseline_verify}")

        eval_command = (
            f"{python_bin} {framework_root / 'agent' / 'benchmark_gdn_decode_candidate.py'} "
            "--workspace <workspace> --candidate-json <candidate_json> "
            f"--baseline-solution {args.baseline_solution} --batch-sizes {args.batch_sizes} "
            f"--warmup {args.warmup} --iters {args.iters} --repeats {args.benchmark_repeats} "
            f"--min-accept-speedup {args.min_accept_speedup} --min-batch-speedup {args.min_batch_speedup} "
            "--out-json <out_json>"
        )
        hypothesis = build_hypothesis(manifest, tree, history, args.strategy, args.baseline_solution, strategy_plan)
        payload["hypothesis"] = hypothesis
        branch_packet_path = package_branch_packet(
            python_bin=python_bin,
            framework_root=framework_root,
            task=args.task,
            strategy=args.strategy,
            hypothesis=hypothesis,
            parent_variant=args.baseline_solution,
            eval_command=eval_command,
            iteration_dir=iteration_dir,
            strategy_plan_json=Path(args.strategy_plan_json).resolve() if args.strategy_plan_json else None,
            strategy_plan=strategy_plan,
        )
        payload["branch_packet"] = str(branch_packet_path)

        codegen_cmd = [
            str(python_bin),
            str(framework_root / "agent" / "subagent_codegen_runner.py"),
            "--framework-root",
            str(framework_root),
            "--workspace",
            str(workspace),
            "--task",
            args.task,
            "--strategy",
            args.strategy,
            "--baseline-solution",
            args.baseline_solution,
            "--generator",
            args.generator,
            "--fallback-generator",
            args.fallback_generator,
            "--branch-packet",
            str(branch_packet_path),
            "--out-json",
            str(iteration_dir / "candidate_solution.json"),
            "--meta-json",
            str(candidate_meta_json),
        ]
        if args.profile_json:
            codegen_cmd.extend(["--profile-json", str(Path(args.profile_json).resolve())])
        run_command(codegen_cmd, cwd=framework_root, log_path=iteration_dir / "logs" / "subagent_codegen.log", check=True)
        candidate_meta = load_json(candidate_meta_json)
        payload["candidate_meta_json"] = str(candidate_meta_json)
        payload["candidate_json"] = candidate_meta["candidate_json"]
        payload["candidate_name"] = candidate_meta["candidate_name"]
        payload["generator"] = args.generator

        candidate_verify = verify_solution(
            python_bin=python_bin,
            framework_root=framework_root,
            workspace=workspace,
            task=args.task,
            solution_name=candidate_meta["candidate_name"],
            solution_json=Path(candidate_meta["candidate_json"]).resolve(),
            out_json=candidate_verify_json,
            iteration_dir=iteration_dir,
            log_name="verify_candidate.log",
        )
        payload["candidate_verify"] = candidate_verify

        if candidate_verify.get("passed", False):
            benchmark_cmd = [
                str(python_bin),
                str(framework_root / "agent" / "benchmark_gdn_decode_candidate.py"),
                "--workspace",
                str(workspace),
                "--candidate-json",
                candidate_meta["candidate_json"],
                "--baseline-solution",
                args.baseline_solution,
                "--batch-sizes",
                args.batch_sizes,
                "--warmup",
                str(args.warmup),
                "--iters",
                str(args.iters),
                "--repeats",
                str(args.benchmark_repeats),
                "--min-accept-speedup",
                str(args.min_accept_speedup),
                "--min-batch-speedup",
                str(args.min_batch_speedup),
                "--out-json",
                str(benchmark_json),
            ]
            run_command_stream(
                benchmark_cmd,
                cwd=framework_root,
                log_path=iteration_dir / "logs" / "benchmark.log",
                timeout=args.benchmark_timeout,
            )
            benchmark = load_json(benchmark_json) if benchmark_json.exists() else synthetic_benchmark_failure(
                workspace=workspace,
                task=args.task,
                baseline_solution=args.baseline_solution,
                candidate_name=candidate_meta["candidate_name"],
                candidate_json=Path(candidate_meta["candidate_json"]),
                batch_sizes=batch_sizes,
                reason="benchmark command did not produce result json",
                error="missing benchmark_result.json",
            )
            if not benchmark_json.exists():
                write_json(benchmark_json, benchmark)
        else:
            benchmark = synthetic_benchmark_failure(
                workspace=workspace,
                task=args.task,
                baseline_solution=args.baseline_solution,
                candidate_name=candidate_meta["candidate_name"],
                candidate_json=Path(candidate_meta["candidate_json"]),
                batch_sizes=batch_sizes,
                reason="candidate injection verification failed",
                error=json.dumps(candidate_verify, ensure_ascii=False),
            )
            write_json(benchmark_json, benchmark)

        payload["benchmark_json"] = str(benchmark_json)
        payload["benchmark"] = benchmark

        if benchmark.get("compile_ok"):
            try:
                disasm_cmd = [
                    str(python_bin),
                    str(framework_root / "agent" / "disasm_candidate.py"),
                    "--workspace",
                    str(workspace),
                    "--task",
                    args.task,
                    "--solution-name",
                    args.baseline_solution,
                    "--solution-name",
                    candidate_meta["candidate_name"],
                    "--out-dir",
                    str(iteration_dir / "disasm"),
                    "--out-json",
                    str(disasm_manifest_json),
                ]
                run_command(disasm_cmd, cwd=framework_root, log_path=iteration_dir / "logs" / "disasm_candidate.log", check=True)
                analyze_cmd = [
                    str(python_bin),
                    str(framework_root / "agent" / "analyze_disasm.py"),
                    "--manifest-json",
                    str(disasm_manifest_json),
                    "--baseline-solution",
                    args.baseline_solution,
                    "--candidate-solution",
                    candidate_meta["candidate_name"],
                    "--out-json",
                    str(disasm_summary_json),
                ]
                run_command(analyze_cmd, cwd=framework_root, log_path=iteration_dir / "logs" / "analyze_disasm.log", check=True)
                payload["disasm_json"] = str(disasm_summary_json)
                payload["disasm"] = load_json(disasm_summary_json)
            except Exception as exc:  # noqa: BLE001
                payload["disasm_failure"] = str(exc)
                if disasm_summary_json.exists():
                    payload["disasm_json"] = str(disasm_summary_json)
                    payload["disasm"] = load_json(disasm_summary_json)

        tree_update_cmd = [
            str(python_bin),
            str(framework_root / "agent" / "update_search_tree.py"),
            "--framework-root",
            str(framework_root),
            "--task",
            args.task,
            "--strategy",
            args.strategy,
            "--candidate-json",
            candidate_meta["candidate_json"],
            "--metrics-json",
            str(benchmark_json),
            "--branch-packet",
            str(branch_packet_path),
            "--verify-json",
            str(candidate_verify_json),
            "--parent-solution",
            args.baseline_solution,
        ]
        if disasm_summary_json.exists():
            tree_update_cmd.extend(["--disasm-json", str(disasm_summary_json)])
        proc = run_command(tree_update_cmd, cwd=framework_root, log_path=iteration_dir / "logs" / "update_search_tree.log", check=True)
        payload["tree_update"] = json.loads(proc.stdout)
    except Exception as exc:  # noqa: BLE001
        payload["failure"] = str(exc)
        if benchmark_json.exists():
            payload["benchmark_json"] = str(benchmark_json)
            payload["benchmark"] = load_json(benchmark_json)
        elif payload.get("candidate_json") and payload.get("candidate_name"):
            benchmark = synthetic_benchmark_failure(
                workspace=workspace,
                task=args.task,
                baseline_solution=args.baseline_solution,
                candidate_name=payload["candidate_name"],
                candidate_json=Path(payload["candidate_json"]),
                batch_sizes=batch_sizes,
                reason="search iteration failed before benchmark completed",
                error=str(exc),
            )
            write_json(benchmark_json, benchmark)
            payload["benchmark_json"] = str(benchmark_json)
            payload["benchmark"] = benchmark

    write_json(iteration_dir / "iteration_summary.json", payload)
    write_text(report_path, render_report(payload))
    print(json.dumps({"report_dir": str(iteration_dir), "report_path": str(report_path)}, indent=2, ensure_ascii=False))
    return 0 if not payload.get("failure") else 1


if __name__ == "__main__":
    raise SystemExit(main())
