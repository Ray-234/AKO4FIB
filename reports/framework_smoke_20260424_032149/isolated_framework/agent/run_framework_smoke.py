#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT_TASK = "gdn_decode_qk4_v8_d128_k_last"
BASELINES = ("gdn_decode_cuda_warp4", "gdn_decode_cuda_warp8", "gdn_decode_cuda_warp16")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def copy_runtime_tree(src_root: Path, dst_root: Path) -> None:
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)
    for name in ["agent", "prompts", "skills", "config", "docs"]:
        shutil.copytree(src_root / name, dst_root / name)
    for name in ["README.md"]:
        src = src_root / name
        if src.exists():
            shutil.copy2(src, dst_root / name)
    for name in ["db", "reports", "tasks"]:
        (dst_root / name).mkdir(parents=True, exist_ok=True)


def solution_source() -> str:
    return """#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

constexpr int WARP_SIZE = 32;
constexpr int ROWS_PER_BLOCK = 8;

__device__ __forceinline__ float warp_sum(float x) {
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    x += __shfl_down_sync(0xffffffff, x, offset);
  }
  return x;
}

__device__ __forceinline__ float softplus_stable(float x) {
  return log1pf(expf(-fabsf(x))) + fmaxf(x, 0.0f);
}

__global__ void gdn_decode_mock_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ old_states,
    const float* __restrict__ A_log,
    const float* __restrict__ a,
    const float* __restrict__ dt_bias,
    const float* __restrict__ b,
    float* __restrict__ output,
    float* __restrict__ new_state) {
  const int lane = threadIdx.x % WARP_SIZE;
  const int warp = threadIdx.x / WARP_SIZE;
  const int hv = blockIdx.x * ROWS_PER_BLOCK + warp;
  if (warp >= ROWS_PER_BLOCK) {
    return;
  }
  float x = dt_bias[hv] + static_cast<float>(a[0]) + static_cast<float>(b[0]);
  float g = expf(-expf(A_log[hv]) * softplus_stable(x));
  float old_v = warp_sum(static_cast<float>(q[0]) + static_cast<float>(k[0]) + static_cast<float>(v[0]) + g);
  #pragma unroll
  for (int i = lane; i < 128; i += WARP_SIZE) {
    float new_v = old_v + 1.0f;
    float k_vals[128];
    k_vals[i] = k[i];
    const float state_remove = k_vals[i] * old_v;
    const float state_update = k_vals[i] * new_v;
    const float ns = old_states[i] - state_remove + state_update;
    new_state[i] = ns;
    output[i] = ns;
  }
}

void run(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor state,
    torch::Tensor A_log,
    torch::Tensor a,
    torch::Tensor dt_bias,
    torch::Tensor b,
    double scale,
    torch::Tensor output,
    torch::Tensor new_state) {
  (void)q;
  (void)k;
  (void)v;
  (void)state;
  (void)A_log;
  (void)a;
  (void)dt_bias;
  (void)b;
  (void)scale;
  (void)output;
  (void)new_state;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &run, "Mock GDN decode");
}
"""


def solution_payload(name: str) -> dict[str, Any]:
    return {
        "name": name,
        "author": "ako4all-v2-smoke",
        "definition": ROOT_TASK,
        "description": f"Mock baseline for {ROOT_TASK}",
        "sources": [{"path": "gdn_decode_mock.cu", "content": solution_source()}],
    }


def definition_payload() -> dict[str, Any]:
    return {
        "name": ROOT_TASK,
        "op_type": "cuda_gdn_decode",
        "tags": ["mock", "gdn", "decode"],
        "axes": {"qk_heads": 4, "v_heads": 8, "head_dim": 128, "layout": "k_last"},
    }


def create_mock_workspace(workspace: Path) -> dict[str, str]:
    definition_path = workspace / "smoke_dataset" / "definitions" / "gdn" / f"{ROOT_TASK}.json"
    solution_dir = workspace / "smoke_dataset" / "solutions" / "cuda_gdn"
    write_json(definition_path, definition_payload())
    for name in BASELINES:
        write_json(solution_dir / f"{name}.json", solution_payload(name))
    return {
        "workspace": str(workspace),
        "definition": str(definition_path),
        "solutions": str(solution_dir),
    }


def create_mock_ncu_csv(path: Path) -> None:
    lines = [
        "Metric Name,Metric Value",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed,82.5",
        "lts__t_sector_hit_rate.pct,61.0",
        "sm__throughput.avg.pct_of_peak_sustained_elapsed,37.0",
        "smsp__warps_eligible.avg.per_cycle_active,1.8",
        "launch__registers_per_thread,132",
        "sm__warps_active.avg.pct_of_peak_sustained_active,31.5",
    ]
    write_text(path, "\n".join(lines) + "\n")


def run_step(name: str, cmd: list[str], *, cwd: Path, log_path: Path) -> dict[str, Any]:
    proc = subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    write_text(log_path, proc.stdout)
    tail = proc.stdout[-2000:] if proc.stdout else ""
    json_payload = None
    stripped = proc.stdout.strip()
    if stripped:
        start = stripped.rfind("{")
        if start >= 0:
            try:
                json_payload = json.loads(stripped[start:])
            except json.JSONDecodeError:
                json_payload = None
    return {
        "name": name,
        "returncode": proc.returncode,
        "log": str(log_path),
        "json": json_payload,
        "tail": tail,
    }


def render_md(payload: dict[str, Any]) -> str:
    lines = [
        "# AKO4ALL-v2 AVO Runtime Smoke Report",
        "",
        "## Summary",
        "",
        f"- passed: `{payload['passed']}`",
        f"- framework_root: `{payload['framework_root']}`",
        f"- isolated_root: `{payload['isolated_root']}`",
        f"- mock_workspace: `{payload['mock_workspace']}`",
        "",
        "## Steps",
        "",
        "| step | rc | log |",
        "| --- | ---: | --- |",
    ]
    for step in payload["steps"]:
        lines.append(f"| {step['name']} | {step['returncode']} | `{step['log']}` |")
    lines.extend(["", "## Artifacts", ""])
    for key, value in sorted((payload.get("artifacts") or {}).items()):
        lines.append(f"- {key}: `{value}`")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated AVO runtime smoke for AKO4ALL-v2.")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--task", default=ROOT_TASK)
    parser.add_argument("--report-root")
    args = parser.parse_args()

    framework_root = Path(args.framework_root).resolve()
    report_root = Path(args.report_root).resolve() if args.report_root else (framework_root / "reports")
    run_dir = report_root / f"framework_smoke_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    isolated_root = run_dir / "isolated_framework"
    mock_workspace = run_dir / "mock_workspace"
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    copy_runtime_tree(framework_root, isolated_root)
    mock_info = create_mock_workspace(mock_workspace)
    create_mock_ncu_csv(run_dir / "synthetic_ncu.csv")

    py = sys.executable
    steps = [
        run_step(
            "db_init",
            [py, "agent/db.py", "--framework-root", str(isolated_root), "init"],
            cwd=isolated_root,
            log_path=logs_dir / "db_init.log",
        ),
        run_step(
            "retrieve_docs",
            [
                py,
                "agent/retrieve_docs.py",
                "--framework-root",
                str(isolated_root),
                "--query",
                "warp row mapping state traffic launch bounds profile",
                "--top-k",
                "5",
            ],
            cwd=isolated_root,
            log_path=logs_dir / "retrieve_docs.log",
        ),
        run_step(
            "run_init",
            [
                py,
                "agent/run_init.py",
                "--framework-root",
                str(isolated_root),
                "--workspace",
                str(mock_workspace),
                "--task",
                args.task,
            ],
            cwd=isolated_root,
            log_path=logs_dir / "run_init.log",
        ),
        run_step(
            "verify_injection",
            [
                py,
                "agent/verify_injection.py",
                "--framework-root",
                str(isolated_root),
                "--workspace",
                str(mock_workspace),
                "--task",
                args.task,
                "--solution-name",
                "gdn_decode_cuda_warp8",
            ],
            cwd=isolated_root,
            log_path=logs_dir / "verify_injection.log",
        ),
        run_step(
            "subagent_codegen_deterministic",
            [
                py,
                "agent/subagent_codegen_runner.py",
                "--framework-root",
                str(isolated_root),
                "--workspace",
                str(mock_workspace),
                "--task",
                args.task,
                "--strategy",
                "fma_launchbounds",
                "--baseline-solution",
                "gdn_decode_cuda_warp8",
                "--generator",
                "deterministic",
                "--fallback-generator",
                "deterministic",
                "--out-json",
                str(run_dir / "det_candidate.json"),
                "--meta-json",
                str(run_dir / "det_candidate_meta.json"),
            ],
            cwd=isolated_root,
            log_path=logs_dir / "subagent_codegen_deterministic.log",
        ),
        run_step(
            "profile_true_ncu",
            [
                py,
                "agent/profile_candidate.py",
                "--framework-root",
                str(isolated_root),
                "--task",
                args.task,
                "--ncu-file",
                str(run_dir / "synthetic_ncu.csv"),
                "--out-json",
                str(run_dir / "profile_from_true_ncu.json"),
            ],
            cwd=isolated_root,
            log_path=logs_dir / "profile_true_ncu.log",
        ),
        run_step(
            "variation_worker_deterministic",
            [
                py,
                "agent/variation_worker.py",
                "--framework-root",
                str(isolated_root),
                "--workspace",
                str(mock_workspace),
                "--task",
                args.task,
                "--baseline-solution",
                "gdn_decode_cuda_warp8",
                "--batch-sizes",
                "1,8",
                "--warmup",
                "1",
                "--iters",
                "2",
                "--max-attempts",
                "2",
                "--profile-every",
                "1",
                "--generator",
                "deterministic",
                "--fallback-generator",
                "deterministic",
                "--session-root",
                str(isolated_root / "reports" / "worker_sessions"),
            ],
            cwd=isolated_root,
            log_path=logs_dir / "variation_worker_deterministic.log",
        ),
        run_step(
            "scheduler_codex_fallback",
            [
                py,
                "agent/run_search_scheduler.py",
                "--framework-root",
                str(isolated_root),
                "--workspace",
                str(mock_workspace),
                "--task",
                args.task,
                "--baseline-solution",
                "gdn_decode_cuda_warp8",
                "--rounds",
                "1",
                "--worker-max-attempts",
                "1",
                "--profile-every",
                "1",
                "--batch-sizes",
                "1,8",
                "--warmup",
                "1",
                "--iters",
                "2",
                "--generator",
                "codex",
                "--fallback-generator",
                "deterministic",
                "--report-dir",
                str(isolated_root / "reports" / "scheduler_reports"),
            ],
            cwd=isolated_root,
            log_path=logs_dir / "scheduler_codex_fallback.log",
        ),
        run_step(
            "db_summary",
            [
                py,
                "agent/db.py",
                "--framework-root",
                str(isolated_root),
                "summary",
                "--task",
                args.task,
            ],
            cwd=isolated_root,
            log_path=logs_dir / "db_summary.log",
        ),
    ]

    passed = all(step["returncode"] == 0 for step in steps)
    payload = {
        "passed": passed,
        "framework_root": str(framework_root),
        "isolated_root": str(isolated_root),
        "mock_workspace": str(mock_workspace),
        "task": args.task,
        "steps": steps,
        "artifacts": {
            "synthetic_ncu": str(run_dir / "synthetic_ncu.csv"),
            "det_candidate_json": str(run_dir / "det_candidate.json"),
            "det_candidate_meta": str(run_dir / "det_candidate_meta.json"),
            "profile_from_true_ncu": str(run_dir / "profile_from_true_ncu.json"),
        },
        "mock_info": mock_info,
    }
    write_json(run_dir / "FRAMEWORK_SMOKE_REPORT.json", payload)
    write_text(run_dir / "FRAMEWORK_SMOKE_REPORT.md", render_md(payload))
    print(json.dumps({"passed": passed, "report_dir": str(run_dir)}, indent=2, ensure_ascii=False))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
