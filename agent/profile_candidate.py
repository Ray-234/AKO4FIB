#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import analyze_ncu
import db as avo_db


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def read_tail(path: Path, max_chars: int = 2000) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")[-max_chars:]


def infer_proxy_profile(task: str, benchmark: dict[str, Any]) -> dict[str, Any]:
    if task == "gdn_decode_qk4_v8_d128_k_last":
        bottleneck = "memory_bound"
        recommendations = [
            "Prioritize state layout, vectorized state IO, and coalesced access.",
            "If small-batch latency is weak, try persistent scheduling or launch-overhead reductions.",
        ]
    elif task == "gdn_prefill_qk4_v8_d128_k_last":
        bottleneck = "recurrent_state_update"
        recommendations = [
            "Move toward chunkwise recurrence and larger block reuse.",
            "Check varlen scheduling and block boundary state transfer.",
        ]
    else:
        bottleneck = "unknown"
        recommendations = ["Need true Nsight Compute run to classify bottleneck."]

    speedups = benchmark.get("speedup_by_batch") or {}
    dram_hint = 0.92 if bottleneck == "memory_bound" else 0.35
    occupancy_hint = 0.48 if bottleneck == "memory_bound" else 0.52
    return {
        "task": task,
        "created_at": dt.datetime.now().isoformat(),
        "source": "heuristic_proxy_from_benchmark",
        "profile_ok": True,
        "requires_true_ncu": True,
        "bottleneck": bottleneck,
        "metrics": {
            "dram_throughput_pct": dram_hint,
            "occupancy": occupancy_hint,
            "eligible_warps_per_cycle": 0.0 if not speedups else 3.1,
            "l2_hit_rate": 0.0 if not speedups else 0.58,
        },
        "recommendations": recommendations,
        "benchmark_ref": benchmark.get("candidate_json"),
    }


def build_true_profile(task: str, ncu_result: dict[str, Any], benchmark: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = {
        "task": task,
        "created_at": dt.datetime.now().isoformat(),
        "source": ncu_result.get("source_type"),
        "profile_ok": True,
        "requires_true_ncu": False,
        "bottleneck": ncu_result.get("bottleneck"),
        "metrics": ncu_result.get("metrics"),
        "recommendations": ncu_result.get("recommendations"),
        "ncu_source_path": ncu_result.get("source_path"),
    }
    if benchmark:
        payload["benchmark_ref"] = benchmark.get("candidate_json")
    return payload


def maybe_run_ncu(command: str, out_dir: Path) -> Path | None:
    ncu_bin = shutil.which("ncu")
    if not ncu_bin:
        return None
    csv_path = out_dir / "ncu_metrics.csv"
    metrics = ",".join(
        [
            "dram__throughput.avg.pct_of_peak_sustained_elapsed",
            "sm__throughput.avg.pct_of_peak_sustained_elapsed",
            "lts__t_sector_hit_rate.pct",
            "smsp__warps_eligible.avg.per_cycle_active",
            "sm__warps_active.avg.pct_of_peak_sustained_active",
            "launch__registers_per_thread",
        ]
    )
    cmd = [
        ncu_bin,
        "--csv",
        "--page",
        "raw",
        "--launch-count",
        "1",
        "--metrics",
        metrics,
        "--log-file",
        str(csv_path),
    ]
    cmd.extend(shlex.split(command))
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (out_dir / "ncu_run.log").write_text(proc.stdout)
    if proc.returncode != 0 or not csv_path.exists():
        return None
    return csv_path


def ncu_metrics_arg() -> str:
    return ",".join(
        [
            "dram__throughput.avg.pct_of_peak_sustained_elapsed",
            "sm__throughput.avg.pct_of_peak_sustained_elapsed",
            "lts__t_sector_hit_rate.pct",
            "smsp__warps_eligible.avg.per_cycle_active",
            "sm__warps_active.avg.pct_of_peak_sustained_active",
            "launch__registers_per_thread",
        ]
    )


def best_profile_batch(benchmark: dict[str, Any]) -> int:
    sizes: list[int] = []
    for key in (benchmark.get("latency_by_batch") or {}).keys():
        try:
            sizes.append(int(key))
        except ValueError:
            continue
    return max(sizes) if sizes else 32


def maybe_run_gdn_ncu_probe(benchmark: dict[str, Any], out_dir: Path) -> Path | None:
    status_path = out_dir / "ncu_probe_status.json"

    def record_status(**payload: Any) -> None:
        write_json(status_path, {"created_at": dt.datetime.now().isoformat(), **payload})

    ncu_bin = shutil.which("ncu")
    if not ncu_bin:
        record_status(status="ncu_not_found")
        return None
    workspace = benchmark.get("workspace")
    solution_name = benchmark.get("candidate_solution")
    if not workspace or not solution_name:
        record_status(status="missing_benchmark_solution", workspace=workspace, solution_name=solution_name)
        return None

    probe = Path(__file__).resolve().with_name("ncu_gdn_decode_probe.py")
    manifest_path = out_dir / "ncu_prebuild_manifest.json"
    prebuild_log = out_dir / "ncu_prebuild.log"
    probe_stdout = out_dir / "ncu_probe_stdout.log"
    csv_path = out_dir / "ncu_probe_metrics.csv"
    run_json = out_dir / "ncu_probe_run.json"
    batch_size = best_profile_batch(benchmark)

    prebuild_cmd = [
        sys.executable,
        str(probe),
        "--workspace",
        str(workspace),
        "--solution-name",
        str(solution_name),
        "--build-manifest",
        str(manifest_path),
        "--prebuild-only",
    ]
    try:
        with prebuild_log.open("w", encoding="utf-8") as log:
            prebuild_proc = subprocess.run(prebuild_cmd, text=True, stdout=log, stderr=subprocess.STDOUT, timeout=420)
    except subprocess.TimeoutExpired:
        record_status(status="prebuild_timeout", prebuild_log=str(prebuild_log), prebuild_log_tail=read_tail(prebuild_log))
        return None
    if prebuild_proc.returncode != 0 or not manifest_path.exists():
        record_status(
            status="prebuild_failed",
            returncode=prebuild_proc.returncode,
            prebuild_log=str(prebuild_log),
            prebuild_log_tail=read_tail(prebuild_log),
        )
        return None

    ncu_cmd = [
        ncu_bin,
        "--profile-from-start",
        "off",
        "--csv",
        "--page",
        "raw",
        "--launch-count",
        "1",
        "--metrics",
        ncu_metrics_arg(),
        "--log-file",
        str(csv_path),
        sys.executable,
        str(probe),
        "--workspace",
        str(workspace),
        "--solution-name",
        str(solution_name),
        "--build-manifest",
        str(manifest_path),
        "--no-build",
        "--batch-size",
        str(batch_size),
        "--warmup",
        "2",
        "--out-json",
        str(run_json),
    ]
    try:
        with probe_stdout.open("w", encoding="utf-8") as log:
            ncu_proc = subprocess.run(ncu_cmd, text=True, stdout=log, stderr=subprocess.STDOUT, timeout=420)
    except subprocess.TimeoutExpired:
        record_status(
            status="ncu_timeout",
            ncu_binary=ncu_bin,
            prebuild_manifest=str(manifest_path),
            probe_stdout=str(probe_stdout),
            probe_stdout_tail=read_tail(probe_stdout),
            ncu_metrics=str(csv_path),
            ncu_metrics_tail=read_tail(csv_path),
        )
        return None
    if ncu_proc.returncode != 0 or not csv_path.exists():
        record_status(
            status="ncu_failed",
            returncode=ncu_proc.returncode,
            ncu_binary=ncu_bin,
            prebuild_manifest=str(manifest_path),
            probe_stdout=str(probe_stdout),
            probe_stdout_tail=read_tail(probe_stdout),
            ncu_metrics=str(csv_path),
            ncu_metrics_tail=read_tail(csv_path),
        )
        return None
    record_status(
        status="ok",
        ncu_binary=ncu_bin,
        prebuild_manifest=str(manifest_path),
        probe_stdout=str(probe_stdout),
        ncu_metrics=str(csv_path),
        batch_size=batch_size,
    )
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create profile result for AVO profile-guided loop, preferring true NCU when available.")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--task", required=True)
    parser.add_argument("--benchmark-json")
    parser.add_argument("--ncu-file")
    parser.add_argument("--run-ncu-command")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    framework_root = Path(args.framework_root).resolve()
    out_json = Path(args.out_json).resolve()
    benchmark = load_json(Path(args.benchmark_json).resolve()) if args.benchmark_json else None

    ncu_file: Path | None = Path(args.ncu_file).resolve() if args.ncu_file else None
    ncu_probe_status: dict[str, Any] | None = None
    if not ncu_file and args.run_ncu_command:
        ncu_file = maybe_run_ncu(args.run_ncu_command, out_json.parent)
    if not ncu_file and benchmark and args.task == "gdn_decode_qk4_v8_d128_k_last":
        ncu_file = maybe_run_gdn_ncu_probe(benchmark, out_json.parent)
        status_path = out_json.parent / "ncu_probe_status.json"
        if status_path.exists():
            ncu_probe_status = load_json(status_path)

    if ncu_file and ncu_file.exists():
        try:
            ncu_result = analyze_ncu.analyze_ncu(ncu_file)
            profile = build_true_profile(args.task, ncu_result, benchmark=benchmark)
        except Exception as exc:  # noqa: BLE001
            if benchmark is None:
                raise
            profile = infer_proxy_profile(args.task, benchmark)
            profile["true_ncu_error"] = str(exc)[-1000:]
            profile["ncu_source_path"] = str(ncu_file)
    else:
        if benchmark is None:
            raise ValueError("benchmark-json is required when true NCU input is not provided")
        profile = infer_proxy_profile(args.task, benchmark)
    if ncu_probe_status:
        profile["true_ncu_probe_status"] = ncu_probe_status
    write_json(out_json, profile)
    avo_db.append_record(
        framework_root,
        "profile_events",
        {
            "task": args.task,
            "benchmark_json": str(Path(args.benchmark_json).resolve()) if args.benchmark_json else None,
            "profile_json": str(out_json),
            "ncu_file": str(ncu_file) if ncu_file else None,
            **profile,
        },
    )
    print(json.dumps(profile, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
