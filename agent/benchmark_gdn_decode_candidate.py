#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
import statistics
from pathlib import Path
from typing import Any


OUTPUT_ABS_TOL = 5e-4
STATE_ABS_TOL = 1e-4
SOLUTION_SUBDIR = Path("smoke_dataset/solutions/cuda_gdn")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def log(message: str) -> None:
    print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def parse_batch_sizes(text: str) -> list[int]:
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("batch sizes cannot be empty")
    return values


def solution_dir(workspace: Path) -> Path:
    return workspace / SOLUTION_SUBDIR


def stage_candidate_json(workspace: Path, candidate_json: Path) -> tuple[Path, dict[str, Any]]:
    payload = load_json(candidate_json)
    name = str(payload.get("name", "")).strip()
    if not name:
        raise ValueError(f"candidate solution missing `name`: {candidate_json}")
    staged_path = solution_dir(workspace) / f"{name}.json"
    staged_path.parent.mkdir(parents=True, exist_ok=True)
    if candidate_json.resolve() != staged_path.resolve():
        shutil.copyfile(candidate_json, staged_path)
    return staged_path, payload


def source_signature(payload: dict[str, Any]) -> list[str]:
    signatures: list[str] = []
    for src in payload.get("sources", []):
        signatures.append(str(src.get("content", "")))
    return signatures


def allocate_decode_outputs(batch_size: int, *, torch, device: str = "cuda:0") -> list[Any]:
    return [
        torch.empty((batch_size, 1, 8, 128), device=device, dtype=torch.bfloat16),
        torch.empty((batch_size, 8, 128, 128), device=device, dtype=torch.float32),
    ]


def make_inputs(batch_size: int, *, torch, device: str = "cuda:0") -> list[Any]:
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


def time_cuda(fn, *, torch, warmup: int, iters: int) -> float:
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


def max_abs_pair(a: Any, b: Any) -> float:
    return float((a.float() - b.float()).abs().max().item())


def geomean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(math.exp(sum(math.log(max(v, 1e-12)) for v in values) / len(values)))


def median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.median(values))


def make_failure_payload(
    *,
    workspace: Path,
    baseline_solution: str,
    candidate_json: Path,
    candidate_name: str | None,
    batch_sizes: list[int],
    reason: str,
    error: str,
) -> dict[str, Any]:
    return {
        "created_at": dt.datetime.now().isoformat(),
        "workspace": str(workspace),
        "task": None,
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
        "compile_records": {},
        "rows": [],
        "correctness_thresholds": {
            "output_abs_tol": OUTPUT_ABS_TOL,
            "state_abs_tol": STATE_ABS_TOL,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile and benchmark baseline/candidate GDN decode solutions.")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--candidate-json", required=True)
    parser.add_argument("--baseline-solution", required=True)
    parser.add_argument("--batch-sizes", required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--min-accept-speedup", type=float, default=1.0)
    parser.add_argument("--min-batch-speedup", type=float, default=0.0)
    parser.add_argument("--out-json")
    args = parser.parse_args()

    workspace = Path(args.workspace).resolve()
    candidate_json = Path(args.candidate_json).resolve()
    batch_sizes = parse_batch_sizes(args.batch_sizes)
    repeats = max(1, int(args.repeats))
    out_json = Path(args.out_json).resolve() if args.out_json else None

    try:
        log(f"stage candidate: {candidate_json}")
        staged_candidate_path, candidate_payload = stage_candidate_json(workspace, candidate_json)
        candidate_name = str(candidate_payload["name"])
        task_name = str(candidate_payload.get("definition", "")).strip()
        if not task_name:
            raise ValueError("candidate solution missing `definition`")
        log(f"load baseline: {args.baseline_solution}")
        baseline_payload = load_json(solution_dir(workspace) / f"{args.baseline_solution}.json")

        if source_signature(candidate_payload) == source_signature(baseline_payload):
            log("candidate source is identical to baseline; reject without timing")
            payload = {
                "created_at": dt.datetime.now().isoformat(),
                "workspace": str(workspace),
                "task": task_name,
                "baseline_solution": args.baseline_solution,
                "candidate_solution": candidate_name,
                "candidate_json": str(staged_candidate_path),
                "compile_ok": True,
                "correctness_ok": True,
                "latency_by_batch": {str(b): {"baseline_ms": None, "candidate_ms": None} for b in batch_sizes},
                "speedup_by_batch": {str(b): None for b in batch_sizes},
                "geomean_speedup": 1.0,
                "max_output_abs": 0.0,
                "max_state_abs": 0.0,
                "decision": "reject",
                "reason": "candidate source is identical to baseline",
                "compile_records": {
                    args.baseline_solution: {"built": True},
                    candidate_name: {"built": True},
                },
                "runtime_errors": [],
                "rows": [],
                "correctness_thresholds": {
                    "output_abs_tol": OUTPUT_ABS_TOL,
                    "state_abs_tol": STATE_ABS_TOL,
                },
            }
            text = json.dumps(payload, indent=2, ensure_ascii=False)
            if out_json:
                write_json(out_json, payload)
            print(text)
            return 0

        log("import torch and flashinfer_bench")
        import torch
        from flashinfer_bench.compile import BuilderRegistry
        from flashinfer_bench.data import TraceSet

        log("load trace set")
        ts = TraceSet.from_path(str(workspace / "smoke_dataset"))
        definition = ts.definitions[task_name]
        registry = BuilderRegistry.get_instance()

        compile_records: dict[str, dict[str, Any]] = {}
        runners: dict[str, Any] = {}
        for solution_name in [args.baseline_solution, candidate_name]:
            try:
                log(f"build solution: {solution_name}")
                runners[solution_name] = registry.build(definition, ts._solution_by_name[solution_name])
                compile_records[solution_name] = {"built": True}
                log(f"built solution: {solution_name}")
            except Exception as exc:  # noqa: BLE001
                compile_records[solution_name] = {"built": False, "error": str(exc)[-4000:]}
                log(f"build failed: {solution_name}: {str(exc)[-400:]}")

        compile_ok = all(compile_records.get(name, {}).get("built") for name in [args.baseline_solution, candidate_name])
        rows: list[dict[str, Any]] = []
        latency_by_batch: dict[str, dict[str, Any]] = {}
        speedup_by_batch: dict[str, float | None] = {}
        runtime_errors: list[dict[str, Any]] = []

        if compile_ok:
            for batch_size in batch_sizes:
                log(f"start batch benchmark: batch={batch_size}")
                key = str(batch_size)
                inputs = make_inputs(batch_size, torch=torch)
                baseline_outputs = allocate_decode_outputs(batch_size, torch=torch)
                candidate_outputs = allocate_decode_outputs(batch_size, torch=torch)

                def run_baseline() -> None:
                    runners[args.baseline_solution].call_destination_passing(*inputs, *baseline_outputs)

                def run_candidate() -> None:
                    runners[candidate_name].call_destination_passing(*inputs, *candidate_outputs)

                try:
                    run_baseline()
                    run_candidate()
                    torch.cuda.synchronize()
                    repeat_rows = []
                    baseline_samples: list[float] = []
                    candidate_samples: list[float] = []
                    speedup_samples: list[float] = []
                    for repeat_index in range(1, repeats + 1):
                        baseline_sample = time_cuda(run_baseline, torch=torch, warmup=args.warmup, iters=args.iters)
                        candidate_sample = time_cuda(run_candidate, torch=torch, warmup=args.warmup, iters=args.iters)
                        sample_speedup = baseline_sample / candidate_sample if candidate_sample else None
                        baseline_samples.append(baseline_sample)
                        candidate_samples.append(candidate_sample)
                        if sample_speedup is not None:
                            speedup_samples.append(float(sample_speedup))
                        repeat_rows.append(
                            {
                                "repeat_index": repeat_index,
                                "baseline_ms": baseline_sample,
                                "candidate_ms": candidate_sample,
                                "speedup": sample_speedup,
                            }
                        )
                    baseline_ms = median(baseline_samples)
                    candidate_ms = median(candidate_samples)
                    output_max_abs = max_abs_pair(candidate_outputs[0], baseline_outputs[0])
                    state_max_abs = max_abs_pair(candidate_outputs[1], baseline_outputs[1])
                    speedup = baseline_ms / candidate_ms if candidate_ms else None
                    log(
                        f"finish batch={batch_size}: baseline_ms={baseline_ms:.6f}, "
                        f"candidate_ms={candidate_ms:.6f}, speedup={speedup:.6f}, repeats={repeats}"
                    )
                except Exception as exc:  # noqa: BLE001
                    baseline_ms = None
                    candidate_ms = None
                    output_max_abs = None
                    state_max_abs = None
                    speedup = None
                    repeat_rows = []
                    runtime_errors.append({"batch_size": batch_size, "error": str(exc)[-4000:]})
                    log(f"runtime failed: batch={batch_size}: {str(exc)[-400:]}")

                row = {
                    "batch_size": batch_size,
                    "baseline_ms": baseline_ms,
                    "candidate_ms": candidate_ms,
                    "speedup": speedup,
                    "output_max_abs": output_max_abs,
                    "state_max_abs": state_max_abs,
                    "repeat_rows": repeat_rows,
                }
                rows.append(row)
                latency_by_batch[key] = {"baseline_ms": baseline_ms, "candidate_ms": candidate_ms}
                speedup_by_batch[key] = speedup

        valid_rows = [row for row in rows if row["speedup"] is not None]
        geomean_speedup = geomean([float(row["speedup"]) for row in valid_rows])
        max_output_abs = max((float(row["output_max_abs"]) for row in valid_rows if row["output_max_abs"] is not None), default=None)
        max_state_abs = max((float(row["state_max_abs"]) for row in valid_rows if row["state_max_abs"] is not None), default=None)

        correctness_ok = bool(
            compile_ok
            and valid_rows
            and not runtime_errors
            and max_output_abs is not None
            and max_state_abs is not None
            and max_output_abs <= OUTPUT_ABS_TOL
            and max_state_abs <= STATE_ABS_TOL
        )

        if not compile_ok:
            decision = "reject"
            reason = "baseline or candidate compile failed"
        elif runtime_errors:
            decision = "reject"
            reason = "runtime error while collecting correctness or latency"
        elif not correctness_ok:
            decision = "reject"
            reason = (
                f"correctness exceeded tolerance: output<={OUTPUT_ABS_TOL}, state<={STATE_ABS_TOL}, "
                f"observed output={max_output_abs}, state={max_state_abs}"
            )
        elif geomean_speedup is None:
            decision = "reject"
            reason = "no valid latency rows were collected"
        elif args.min_batch_speedup and any(float(row["speedup"]) < args.min_batch_speedup for row in valid_rows):
            decision = "reject"
            worst = min(float(row["speedup"]) for row in valid_rows)
            reason = f"candidate has per-batch regression below {args.min_batch_speedup:.6f}x, worst {worst:.6f}x"
        elif geomean_speedup > args.min_accept_speedup:
            decision = "keep"
            reason = f"candidate improves baseline with geomean speedup {geomean_speedup:.6f}x"
        else:
            decision = "reject"
            reason = (
                f"candidate does not meet min accept speedup {args.min_accept_speedup:.6f}x, "
                f"geomean speedup {geomean_speedup:.6f}x"
            )

        payload = {
            "created_at": dt.datetime.now().isoformat(),
            "workspace": str(workspace),
            "task": task_name,
            "baseline_solution": args.baseline_solution,
            "candidate_solution": candidate_name,
            "candidate_json": str(staged_candidate_path),
            "compile_ok": compile_ok,
            "correctness_ok": correctness_ok,
            "latency_by_batch": latency_by_batch,
            "speedup_by_batch": speedup_by_batch,
            "geomean_speedup": geomean_speedup,
            "max_output_abs": max_output_abs,
            "max_state_abs": max_state_abs,
            "decision": decision,
            "reason": reason,
            "compile_records": compile_records,
            "runtime_errors": runtime_errors,
            "rows": rows,
            "benchmark_repeats": repeats,
            "correctness_thresholds": {
                "output_abs_tol": OUTPUT_ABS_TOL,
                "state_abs_tol": STATE_ABS_TOL,
                "min_accept_speedup": args.min_accept_speedup,
                "min_batch_speedup": args.min_batch_speedup,
            },
        }
    except Exception as exc:  # noqa: BLE001
        log(f"benchmark failed before metrics: {str(exc)[-400:]}")
        payload = make_failure_payload(
            workspace=workspace,
            baseline_solution=args.baseline_solution,
            candidate_json=candidate_json,
            candidate_name=None,
            batch_sizes=batch_sizes,
            reason="benchmark script failed before producing metrics",
            error=str(exc)[-4000:],
        )

    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if out_json:
        write_json(out_json, payload)
    print(text)
    return 0 if payload.get("decision") in {"keep", "reject"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
