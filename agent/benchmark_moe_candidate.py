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


SOLUTION_SUBDIR = Path("smoke_dataset/solutions/torch_compile_moe")
REFERENCE_SUBDIR = Path("smoke_dataset/solutions/reference")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def log(message: str) -> None:
    print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def parse_seq_lens(text: str) -> list[int]:
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("seq lens cannot be empty")
    return values


def solution_dirs(workspace: Path) -> list[Path]:
    return [workspace / SOLUTION_SUBDIR, workspace / REFERENCE_SUBDIR]


def find_solution_json(workspace: Path, solution_name: str) -> Path:
    for directory in solution_dirs(workspace):
        path = directory / f"{solution_name}.json"
        if path.exists():
            return path
    matches = list((workspace / "smoke_dataset" / "solutions").rglob(f"{solution_name}.json"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"solution json not found for {solution_name}")


def stage_candidate_json(workspace: Path, candidate_json: Path) -> tuple[Path, dict[str, Any]]:
    payload = load_json(candidate_json)
    name = str(payload.get("name", "")).strip()
    if not name:
        raise ValueError(f"candidate solution missing `name`: {candidate_json}")
    staged_path = workspace / SOLUTION_SUBDIR / f"{name}.json"
    staged_path.parent.mkdir(parents=True, exist_ok=True)
    if candidate_json.resolve() != staged_path.resolve():
        shutil.copyfile(candidate_json, staged_path)
    return staged_path, payload


def source_signature(payload: dict[str, Any]) -> list[str]:
    return [str(src.get("content", "")) for src in payload.get("sources", [])]


def median(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def geomean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(math.exp(sum(math.log(max(v, 1e-12)) for v in values) / len(values)))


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


def matched_ratio(a: Any, b: Any, *, atol: float, rtol: float, torch) -> float:
    x = a.float()
    y = b.float()
    abs_error = torch.abs(x - y)
    rel_error = abs_error / (torch.abs(y) + 1e-8)
    bad = (abs_error > atol) & (rel_error > rtol)
    return float(1.0 - bad.sum().item() / max(1, bad.numel()))


def make_failure_payload(
    *,
    workspace: Path,
    baseline_solution: str,
    candidate_json: Path,
    candidate_name: str | None,
    seq_lens: list[int],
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
        "latency_by_seq_len": {str(t): {"baseline_ms": None, "candidate_ms": None} for t in seq_lens},
        "speedup_by_seq_len": {str(t): None for t in seq_lens},
        "geomean_speedup": None,
        "max_abs": None,
        "min_matched_ratio": None,
        "decision": "reject",
        "reason": reason,
        "error": error,
        "compile_records": {},
        "rows": [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark fused-MoE candidate against a chosen baseline solution.")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--candidate-json", required=True)
    parser.add_argument("--baseline-solution", required=True)
    parser.add_argument("--seq-lens", default="1")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--required-matched-ratio", type=float, default=0.95)
    parser.add_argument("--min-accept-speedup", type=float, default=1.0)
    parser.add_argument("--min-seq-speedup", type=float, default=0.0)
    parser.add_argument("--out-json")
    args = parser.parse_args()

    workspace = Path(args.workspace).resolve()
    candidate_json = Path(args.candidate_json).resolve()
    seq_lens = parse_seq_lens(args.seq_lens)
    repeats = max(1, int(args.repeats))
    out_json = Path(args.out_json).resolve() if args.out_json else None

    try:
        log(f"stage candidate: {candidate_json}")
        staged_candidate_path, candidate_payload = stage_candidate_json(workspace, candidate_json)
        candidate_name = str(candidate_payload["name"])
        task_name = str(candidate_payload.get("definition", "")).strip()
        if not task_name:
            raise ValueError("candidate solution missing `definition`")

        baseline_json = find_solution_json(workspace, args.baseline_solution)
        baseline_payload = load_json(baseline_json)

        if source_signature(candidate_payload) == source_signature(baseline_payload):
            payload = {
                "created_at": dt.datetime.now().isoformat(),
                "workspace": str(workspace),
                "task": task_name,
                "baseline_solution": args.baseline_solution,
                "candidate_solution": candidate_name,
                "candidate_json": str(staged_candidate_path),
                "compile_ok": True,
                "correctness_ok": True,
                "latency_by_seq_len": {str(t): {"baseline_ms": None, "candidate_ms": None} for t in seq_lens},
                "speedup_by_seq_len": {str(t): None for t in seq_lens},
                "geomean_speedup": 1.0,
                "max_abs": 0.0,
                "min_matched_ratio": 1.0,
                "decision": "reject",
                "reason": "candidate source is identical to baseline",
                "compile_records": {args.baseline_solution: {"built": True}, candidate_name: {"built": True}},
                "runtime_errors": [],
                "rows": [],
            }
            if out_json:
                write_json(out_json, payload)
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0

        import torch
        from flashinfer_bench.bench.utils import gen_inputs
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
        latency_by_seq_len: dict[str, dict[str, Any]] = {}
        speedup_by_seq_len: dict[str, float | None] = {}
        runtime_errors: list[dict[str, Any]] = []

        if compile_ok:
            for seq_len in seq_lens:
                key = str(seq_len)
                log(f"start seq benchmark: seq_len={seq_len}")
                workload_trace = next(
                    trace for trace in ts.workloads[task_name] if int(trace.workload.axes.get("seq_len")) == seq_len
                )
                torch.manual_seed(20260425 + seq_len)
                inputs = gen_inputs(definition, workload_trace.workload, device="cuda:0")

                def run_baseline():
                    return runners[args.baseline_solution](*inputs)

                def run_candidate():
                    return runners[candidate_name](*inputs)

                try:
                    with torch.no_grad():
                        baseline_out = run_baseline()
                        candidate_out = run_candidate()
                    torch.cuda.synchronize()
                    output_max_abs = max_abs_pair(candidate_out, baseline_out)
                    ratio = matched_ratio(candidate_out, baseline_out, atol=args.atol, rtol=args.rtol, torch=torch)
                    repeat_rows = []
                    baseline_samples: list[float] = []
                    candidate_samples: list[float] = []
                    for repeat_index in range(1, repeats + 1):
                        baseline_sample = time_cuda(run_baseline, torch=torch, warmup=args.warmup, iters=args.iters)
                        candidate_sample = time_cuda(run_candidate, torch=torch, warmup=args.warmup, iters=args.iters)
                        speedup_sample = baseline_sample / candidate_sample if candidate_sample else None
                        baseline_samples.append(baseline_sample)
                        candidate_samples.append(candidate_sample)
                        repeat_rows.append(
                            {
                                "repeat_index": repeat_index,
                                "baseline_ms": baseline_sample,
                                "candidate_ms": candidate_sample,
                                "speedup": speedup_sample,
                            }
                        )
                    baseline_ms = median(baseline_samples)
                    candidate_ms = median(candidate_samples)
                    speedup = baseline_ms / candidate_ms if candidate_ms else None
                    log(
                        f"finish seq_len={seq_len}: baseline_ms={baseline_ms:.6f}, "
                        f"candidate_ms={candidate_ms:.6f}, speedup={speedup:.6f}, matched={ratio:.6f}"
                    )
                except Exception as exc:  # noqa: BLE001
                    baseline_ms = None
                    candidate_ms = None
                    speedup = None
                    output_max_abs = None
                    ratio = None
                    repeat_rows = []
                    runtime_errors.append({"seq_len": seq_len, "error": str(exc)[-4000:]})
                    log(f"runtime failed: seq_len={seq_len}: {str(exc)[-400:]}")

                row = {
                    "seq_len": seq_len,
                    "baseline_ms": baseline_ms,
                    "candidate_ms": candidate_ms,
                    "speedup": speedup,
                    "max_abs": output_max_abs,
                    "matched_ratio": ratio,
                    "repeat_rows": repeat_rows,
                }
                rows.append(row)
                latency_by_seq_len[key] = {"baseline_ms": baseline_ms, "candidate_ms": candidate_ms}
                speedup_by_seq_len[key] = speedup

        valid_rows = [row for row in rows if row["speedup"] is not None]
        geomean_speedup = geomean([float(row["speedup"]) for row in valid_rows])
        max_abs = max((float(row["max_abs"]) for row in valid_rows if row["max_abs"] is not None), default=None)
        min_ratio = min((float(row["matched_ratio"]) for row in valid_rows if row["matched_ratio"] is not None), default=None)
        correctness_ok = bool(
            compile_ok
            and valid_rows
            and not runtime_errors
            and min_ratio is not None
            and min_ratio >= args.required_matched_ratio
        )

        if not compile_ok:
            decision = "reject"
            reason = "baseline or candidate compile failed"
        elif runtime_errors:
            decision = "reject"
            reason = "runtime error while collecting correctness or latency"
        elif not correctness_ok:
            decision = "reject"
            reason = f"correctness below matched-ratio gate {args.required_matched_ratio:.6f}, observed {min_ratio}"
        elif geomean_speedup is None:
            decision = "reject"
            reason = "no valid latency rows were collected"
        elif args.min_seq_speedup and any(float(row["speedup"]) < args.min_seq_speedup for row in valid_rows):
            decision = "reject"
            worst = min(float(row["speedup"]) for row in valid_rows)
            reason = f"candidate has per-seq regression below {args.min_seq_speedup:.6f}x, worst {worst:.6f}x"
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
            "latency_by_seq_len": latency_by_seq_len,
            "speedup_by_seq_len": speedup_by_seq_len,
            "geomean_speedup": geomean_speedup,
            "max_abs": max_abs,
            "min_matched_ratio": min_ratio,
            "decision": decision,
            "reason": reason,
            "compile_records": compile_records,
            "runtime_errors": runtime_errors,
            "rows": rows,
            "benchmark_repeats": repeats,
            "correctness_thresholds": {
                "atol": args.atol,
                "rtol": args.rtol,
                "required_matched_ratio": args.required_matched_ratio,
                "min_accept_speedup": args.min_accept_speedup,
                "min_seq_speedup": args.min_seq_speedup,
            },
        }
    except Exception as exc:  # noqa: BLE001
        log(f"benchmark failed before metrics: {str(exc)[-400:]}")
        payload = make_failure_payload(
            workspace=workspace,
            baseline_solution=args.baseline_solution,
            candidate_json=candidate_json,
            candidate_name=None,
            seq_lens=seq_lens,
            reason="benchmark script failed before producing metrics",
            error=str(exc)[-4000:],
        )

    if out_json:
        write_json(out_json, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if payload.get("decision") in {"keep", "reject"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
