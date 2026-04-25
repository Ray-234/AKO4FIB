#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import candidate_store
import db as avo_db
import gdn_decode_microbench_lib
import lineage_store
import policy as avo_policy
import stagnation_detector
import strategy_planner
import strategy_supervisor


SOLUTION_SUBDIR = Path("smoke_dataset/solutions/cuda_gdn")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def resolve_python(workspace: Path) -> Path:
    candidate = workspace / ".venv" / "bin" / "python3"
    return candidate if candidate.exists() else Path(sys.executable).resolve()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def init_paths(framework_root: Path, task: str) -> dict[str, Path]:
    task_dir = framework_root / "tasks" / task
    return {
        "task_dir": task_dir,
        "manifest": task_dir / "init" / "strategy_manifest.json",
        "memory": task_dir / "search" / "experiment_memory.jsonl",
        "tree": task_dir / "search" / "tree.json",
        "lineage_state": task_dir / "lineage" / "lineage_state.json",
    }


def ensure_init(framework_root: Path, workspace: Path, task: str, session_dir: Path) -> dict[str, Any]:
    paths = init_paths(framework_root, task)
    required = [paths["manifest"], paths["tree"]]
    if all(path.exists() for path in required):
        return {"status": "reused", "paths": {k: str(v) for k, v in paths.items()}}
    python_bin = resolve_python(workspace)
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
    proc = subprocess.run(cmd, cwd=framework_root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (session_dir / "logs").mkdir(parents=True, exist_ok=True)
    (session_dir / "logs" / "run_init.log").write_text(proc.stdout)
    if proc.returncode != 0:
        raise RuntimeError(f"run_init failed: {proc.stdout[-4000:]}")
    return {"status": "created", "paths": {k: str(v) for k, v in paths.items()}}


def _parse_iteration_report_dir(stdout_text: str) -> Path | None:
    stdout_text = stdout_text.strip()
    if not stdout_text:
        return None
    try:
        payload = json.loads(stdout_text)
        report_dir = payload.get("report_dir")
        return Path(report_dir).resolve() if report_dir else None
    except json.JSONDecodeError:
        start = stdout_text.rfind("{")
        if start >= 0:
            try:
                payload = json.loads(stdout_text[start:])
                report_dir = payload.get("report_dir")
                return Path(report_dir).resolve() if report_dir else None
            except json.JSONDecodeError:
                pass
    return None


def _relative_gain(benchmark: dict[str, Any]) -> float:
    gain = benchmark.get("geomean_speedup")
    if gain is None:
        return 0.0
    return max(float(gain) - 1.0, 0.0)


def _source_signature_from_json(path: Path) -> list[str]:
    payload = load_json(path)
    return [str(src.get("content", "")) for src in payload.get("sources", [])]


def _lineage_duplicate_source(
    *,
    framework_root: Path,
    workspace: Path,
    task: str,
    candidate_json: Path,
) -> dict[str, Any] | None:
    if not candidate_json.exists():
        return None
    candidate_signature = _source_signature_from_json(candidate_json)
    commits_dir = framework_root / "tasks" / task / "lineage" / "commits"
    if not commits_dir.exists():
        return None
    for commit_path in sorted(commits_dir.glob("*.json")):
        commit = load_json(commit_path)
        paths: list[Path] = []
        if commit.get("candidate_json"):
            paths.append(Path(str(commit["candidate_json"])))
        if commit.get("solution_name"):
            paths.append(workspace / SOLUTION_SUBDIR / f"{commit['solution_name']}.json")
        for path in paths:
            if not path.exists() or path.resolve() == candidate_json.resolve():
                continue
            try:
                if _source_signature_from_json(path) == candidate_signature:
                    return {
                        "commit_id": commit.get("commit_id"),
                        "solution_name": commit.get("solution_name"),
                        "source_json": str(path),
                    }
            except Exception:  # noqa: BLE001
                continue
    return None


def _load_incumbent_profile_summary(framework_root: Path, task: str, lineage_state: dict[str, Any]) -> dict[str, Any] | None:
    commit_id = lineage_state.get("incumbent_commit_id")
    if not commit_id:
        return None
    commit_path = framework_root / "tasks" / task / "lineage" / "commits" / f"{commit_id}.json"
    if not commit_path.exists():
        return None
    try:
        commit = load_json(commit_path)
    except Exception:  # noqa: BLE001
        return None
    profile = commit.get("profile_summary")
    if isinstance(profile, dict) and profile:
        seeded = dict(profile)
        seeded["seeded_from_incumbent_commit"] = commit_id
        seeded["seeded_from_incumbent_solution"] = commit.get("solution_name")
        return seeded
    return None


def run_worker_session(
    *,
    framework_root: Path,
    workspace: Path,
    task: str,
    baseline_solution: str | None = None,
    batch_sizes: str = "1,8,32",
    warmup: int = 3,
    iters: int = 30,
    max_attempts: int = 4,
    profile_every: int = 1,
    session_root: Path | None = None,
    generator: str = "deterministic",
    fallback_generator: str = "deterministic",
    benchmark_timeout: int = 600,
    benchmark_repeats: int = 3,
    min_accept_speedup: float = 1.005,
    min_batch_speedup: float = 0.99,
    run_microbench: bool = False,
    microbench_iters: int = 20,
    microbench_repeats: int = 2,
) -> dict[str, Any]:
    python_bin = resolve_python(workspace)
    worker_id = f"worker_{task}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    root = session_root or (framework_root / "reports")
    session_dir = root / f"variation_worker_{task}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "logs").mkdir(parents=True, exist_ok=True)

    init_result = ensure_init(framework_root, workspace, task, session_dir)
    paths = init_paths(framework_root, task)
    manifest = load_json(paths["manifest"])
    history = load_jsonl(paths["memory"])

    root_solution = baseline_solution or str(manifest.get("root_solution"))
    lineage_state = lineage_store.init_lineage(
        framework_root,
        task,
        root_solution=root_solution,
        metadata={"init_status": init_result.get("status")},
    )
    incumbent_solution = str(lineage_state.get("incumbent_solution_name") or root_solution)
    parent_commit_id = str(lineage_state.get("incumbent_commit_id"))

    policy = avo_policy.build_policy(framework_root, workspace, task)
    allowed_session = avo_policy.check_write_path(policy, session_dir)
    if not allowed_session.get("allowed"):
        raise RuntimeError(f"worker session directory blocked by policy: {allowed_session}")

    attempts: list[dict[str, Any]] = []
    latest_profile: dict[str, Any] | None = _load_incumbent_profile_summary(framework_root, task, lineage_state)
    latest_supervisor: dict[str, Any] | None = None
    commit_snapshot: dict[str, Any] | None = None
    microbench_summary: dict[str, Any] | None = gdn_decode_microbench_lib.load_latest_microbench_summary(framework_root, task)

    if run_microbench:
        microbench_dir = session_dir / "microbench"
        microbench_cmd = [
            str(python_bin),
            str(framework_root / "agent" / "run_gdn_decode_microbench.py"),
            "--framework-root",
            str(framework_root),
            "--workspace",
            str(workspace),
            "--task",
            task,
            "--baseline-solution",
            incumbent_solution,
            "--batch-sizes",
            batch_sizes,
            "--warmup",
            str(warmup),
            "--iters",
            str(microbench_iters),
            "--repeats",
            str(microbench_repeats),
            "--report-dir",
            str(microbench_dir),
        ]
        microbench_proc = subprocess.run(microbench_cmd, cwd=framework_root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (session_dir / "logs" / "microbench.log").write_text(microbench_proc.stdout)
        latest = gdn_decode_microbench_lib.load_latest_microbench_summary(framework_root, task)
        if latest:
            microbench_summary = latest

    for attempt_index in range(1, max_attempts + 1):
        attempt_root = session_dir / f"attempt_{attempt_index:03d}"
        attempt_root.mkdir(parents=True, exist_ok=True)
        strategy_plan = strategy_planner.plan_next_strategy(
            framework_root=framework_root,
            task=task,
            manifest=manifest,
            history=history,
            worker_attempts=attempts,
            latest_profile=latest_profile,
            supervisor_hint=latest_supervisor,
        )
        strategy_plan_json = attempt_root / "strategy_analysis.json"
        write_json(strategy_plan_json, strategy_plan)
        avo_db.append_record(
            framework_root,
            "strategy_plans",
            {
                "task": task,
                "worker_id": worker_id,
                "attempt_index": attempt_index,
                "strategy_plan_json": str(strategy_plan_json),
                "selected_strategy": strategy_plan.get("selected_strategy"),
                "selected_mutation_id": strategy_plan.get("selected_mutation_id"),
                "profile_signals": strategy_plan.get("profile_signals"),
                "used_strategy_ids": strategy_plan.get("used_strategy_ids"),
                "exhausted_all_new_strategies": strategy_plan.get("exhausted_all_new_strategies"),
            },
        )
        strategy = str(strategy_plan["selected_strategy"])
        prior_profile_json: Path | None = None
        if latest_profile:
            prior_profile_json = attempt_root / "prior_profile.json"
            write_json(prior_profile_json, latest_profile)
        iteration_cmd = [
            str(python_bin),
            str(framework_root / "agent" / "run_search_iteration.py"),
            "--workspace",
            str(workspace),
            "--task",
            task,
            "--strategy",
            strategy,
            "--baseline-solution",
            incumbent_solution,
            "--batch-sizes",
            batch_sizes,
            "--warmup",
            str(warmup),
            "--iters",
            str(iters),
            "--report-dir",
            str(attempt_root),
            "--framework-root",
            str(framework_root),
            "--generator",
            generator,
            "--fallback-generator",
            fallback_generator,
            "--strategy-plan-json",
            str(strategy_plan_json),
            "--benchmark-timeout",
            str(benchmark_timeout),
            "--benchmark-repeats",
            str(benchmark_repeats),
            "--min-accept-speedup",
            str(min_accept_speedup),
            "--min-batch-speedup",
            str(min_batch_speedup),
        ]
        if prior_profile_json:
            iteration_cmd.extend(["--profile-json", str(prior_profile_json)])
        proc = subprocess.run(iteration_cmd, cwd=framework_root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (attempt_root / "worker_stdout.log").write_text(proc.stdout)
        report_dir = _parse_iteration_report_dir(proc.stdout)
        if not report_dir:
            raise RuntimeError(f"unable to parse run_search_iteration output: {proc.stdout[-2000:]}")
        summary = load_json(report_dir / "iteration_summary.json")
        benchmark = summary.get("benchmark") or {}
        candidate_name = str(summary.get("candidate_name") or "")
        candidate_json = Path(summary.get("candidate_json")).resolve() if summary.get("candidate_json") else None
        lineage_duplicate = None
        if benchmark.get("decision") == "keep" and candidate_json:
            lineage_duplicate = _lineage_duplicate_source(
                framework_root=framework_root,
                workspace=workspace,
                task=task,
                candidate_json=candidate_json,
            )
            if lineage_duplicate:
                benchmark = dict(benchmark)
                benchmark["decision"] = "reject"
                benchmark["reason"] = (
                    "candidate source duplicates an existing lineage commit: "
                    f"{lineage_duplicate.get('commit_id')} / {lineage_duplicate.get('solution_name')}"
                )
                benchmark["lineage_duplicate"] = lineage_duplicate
                summary["benchmark"] = benchmark
                if summary.get("benchmark_json"):
                    write_json(Path(summary["benchmark_json"]), benchmark)
                write_json(report_dir / "iteration_summary.json", summary)
        candidate_id = f"{worker_id}_attempt_{attempt_index:03d}"
        attempt_record = {
            "task": task,
            "worker_id": worker_id,
            "attempt_index": attempt_index,
            "attempt_id": candidate_id,
            "strategy": strategy,
            "baseline_solution": incumbent_solution,
            "candidate_name": candidate_name,
            "candidate_json": str(candidate_json) if candidate_json else None,
            "report_dir": str(report_dir),
            "compile_ok": benchmark.get("compile_ok"),
            "correctness_ok": benchmark.get("correctness_ok"),
            "decision": benchmark.get("decision"),
            "reason": benchmark.get("reason"),
            "geomean_speedup": benchmark.get("geomean_speedup"),
            "relative_gain": _relative_gain(benchmark),
            "lineage_duplicate": lineage_duplicate,
            "strategy_plan_json": str(strategy_plan_json),
            "search_policy": strategy_plan,
            "generator": generator,
        }
        attempts.append(attempt_record)
        avo_db.append_record(framework_root, "worker_attempts", attempt_record)

        if candidate_json and candidate_json.exists():
            metadata = {
                "task": task,
                "candidate_name": candidate_name,
                "generator": generator,
                "strategy": strategy,
                "baseline_solution": incumbent_solution,
                "worker_id": worker_id,
                "attempt_index": attempt_index,
                "report_dir": str(report_dir),
            }
            candidate_store.register_candidate(
                framework_root,
                task,
                candidate_id=candidate_id,
                candidate_json=candidate_json,
                metadata=metadata,
            )

        if summary.get("benchmark_json") and (attempt_index % max(profile_every, 1) == 0):
            profile_json = report_dir / "profile_result.json"
            profile_cmd = [
                str(python_bin),
                str(framework_root / "agent" / "profile_candidate.py"),
                "--framework-root",
                str(framework_root),
                "--task",
                task,
                "--benchmark-json",
                str(report_dir / "benchmark_result.json"),
                "--out-json",
                str(profile_json),
            ]
            subprocess.run(profile_cmd, cwd=framework_root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if profile_json.exists():
                latest_profile = load_json(profile_json)

        if benchmark.get("decision") == "keep" and candidate_json:
            commit_snapshot = lineage_store.commit_candidate(
                framework_root,
                task,
                solution_name=candidate_name,
                candidate_json=str(candidate_json),
                parent_commit_id=parent_commit_id,
                benchmark=benchmark,
                worker_id=worker_id,
                strategy=strategy,
                summary=f"Committed from variation worker after attempt {attempt_index}.",
                report_dir=str(report_dir),
                profile_summary=latest_profile or {},
                branch_packet=summary.get("branch_packet"),
            )
            incumbent_solution = candidate_name
            parent_commit_id = str(commit_snapshot["commit_id"])
            break

        stagnation = stagnation_detector.detect_stagnation(attempts, window=min(4, max_attempts))
        if stagnation.get("stagnated"):
            stagnation_json = attempt_root / "stagnation.json"
            write_json(stagnation_json, stagnation)
            latest_supervisor = strategy_supervisor.propose_strategy_redirect(
                task=task,
                manifest=manifest,
                stagnation=stagnation,
                latest_profile=latest_profile,
                attempts=attempts,
            )
            supervisor_json = attempt_root / "supervisor.json"
            write_json(supervisor_json, latest_supervisor)
            avo_db.append_record(
                framework_root,
                "supervisor_events",
                {
                    "task": task,
                    "worker_id": worker_id,
                    "attempt_index": attempt_index,
                    "stagnation": stagnation,
                    "supervisor": latest_supervisor,
                },
            )
            if latest_supervisor.get("decision") == "stop":
                break

    result = {
        "task": task,
        "worker_id": worker_id,
        "session_dir": str(session_dir),
        "init": init_result,
        "incumbent_before": root_solution,
        "incumbent_after": incumbent_solution,
        "commit_made": bool(commit_snapshot),
        "commit_snapshot": commit_snapshot,
        "attempt_count": len(attempts),
        "latest_profile": latest_profile,
        "latest_supervisor": latest_supervisor,
        "latest_microbench_summary": microbench_summary,
        "attempts": attempts,
        "lineage_state": lineage_store.load_state(framework_root, task),
        "generator": generator,
        "fallback_generator": fallback_generator,
    }
    write_json(session_dir / "worker_summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one AVO-style bounded variation worker session.")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--baseline-solution")
    parser.add_argument("--batch-sizes", default="1,8,32")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--max-attempts", type=int, default=4)
    parser.add_argument("--profile-every", type=int, default=1)
    parser.add_argument("--session-root")
    parser.add_argument("--generator", default="deterministic")
    parser.add_argument("--fallback-generator", default="deterministic")
    parser.add_argument("--benchmark-timeout", type=int, default=600)
    parser.add_argument("--benchmark-repeats", type=int, default=3)
    parser.add_argument("--min-accept-speedup", type=float, default=1.005)
    parser.add_argument("--min-batch-speedup", type=float, default=0.99)
    parser.add_argument("--run-microbench", action="store_true")
    parser.add_argument("--microbench-iters", type=int, default=20)
    parser.add_argument("--microbench-repeats", type=int, default=2)
    args = parser.parse_args()

    framework_root = Path(args.framework_root).resolve()
    workspace = Path(args.workspace).resolve()
    result = run_worker_session(
        framework_root=framework_root,
        workspace=workspace,
        task=args.task,
        baseline_solution=args.baseline_solution,
        batch_sizes=args.batch_sizes,
        warmup=args.warmup,
        iters=args.iters,
        max_attempts=args.max_attempts,
        profile_every=args.profile_every,
        session_root=Path(args.session_root).resolve() if args.session_root else None,
        generator=args.generator,
        fallback_generator=args.fallback_generator,
        benchmark_timeout=args.benchmark_timeout,
        benchmark_repeats=args.benchmark_repeats,
        min_accept_speedup=args.min_accept_speedup,
        min_batch_speedup=args.min_batch_speedup,
        run_microbench=args.run_microbench,
        microbench_iters=args.microbench_iters,
        microbench_repeats=args.microbench_repeats,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
