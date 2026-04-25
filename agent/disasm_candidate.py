#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def resolve_cuda_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    fallback = Path("/usr/local/cuda/bin") / name
    if fallback.exists():
        return str(fallback)
    return None


def run_capture(cmd: list[str], out_path: Path) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
    except subprocess.TimeoutExpired:
        out_path.write_text("[TIMEOUT]\n", encoding="utf-8")
        return {"ok": False, "returncode": 124, "command": cmd, "output_path": str(out_path), "timeout": True}
    out_path.write_text(proc.stdout, encoding="utf-8", errors="ignore")
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "command": cmd,
        "output_path": str(out_path),
        "timeout": False,
    }


def load_trace_and_registry(workspace: Path):
    from flashinfer_bench.compile import BuilderRegistry
    from flashinfer_bench.data import TraceSet

    ts = TraceSet.from_path(str(workspace / "smoke_dataset"))
    registry = BuilderRegistry.get_instance()
    return ts, registry


def build_solution(workspace: Path, task: str, solution_name: str) -> dict[str, Any]:
    ts, registry = load_trace_and_registry(workspace)
    definition = ts.definitions[task]
    solution = ts._solution_by_name[solution_name]
    runnable = registry.build(definition, solution)
    binary = runnable.metadata.misc.get("binary")
    build_dir = str(Path(binary).resolve().parent) if binary else None
    return {
        "build_ok": True,
        "build_type": runnable.metadata.build_type,
        "binary": binary,
        "build_dir": build_dir,
        "entry_symbol": runnable.metadata.misc.get("entry_symbol"),
    }


def find_artifacts(build_info: dict[str, Any]) -> dict[str, Any]:
    build_dir = Path(str(build_info["build_dir"])).resolve()
    artifacts = {
        "build_dir": str(build_dir),
        "binary": str(Path(str(build_info["binary"])).resolve()) if build_info.get("binary") else None,
        "kernel_cu": None,
        "kernel_cuda_o": None,
        "build_ninja": None,
    }
    for name in ["kernel.cu", "kernel.cuda.o", "build.ninja"]:
        path = build_dir / name
        if path.exists():
            key = {
                "kernel.cu": "kernel_cu",
                "kernel.cuda.o": "kernel_cuda_o",
                "build.ninja": "build_ninja",
            }[name]
            artifacts[key] = str(path)
    return artifacts


def dump_disasm_for_solution(
    *,
    solution_name: str,
    task: str,
    workspace: Path,
    out_dir: Path,
    cuobjdump_bin: str | None,
    nvdisasm_bin: str | None,
) -> dict[str, Any]:
    solution_dir = out_dir / solution_name
    solution_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "solution_name": solution_name,
        "task": task,
        "created_at": dt.datetime.now().isoformat(),
        "build": {},
        "artifacts": {},
        "tool_status": {
            "cuobjdump": cuobjdump_bin,
            "nvdisasm": nvdisasm_bin,
        },
        "ptx_dump": None,
        "sass_dump": None,
        "nvdisasm_dump": None,
    }

    try:
        build = build_solution(workspace, task, solution_name)
    except Exception as exc:  # noqa: BLE001
        record["build"] = {"build_ok": False, "error": str(exc)[-4000:]}
        return record

    record["build"] = build
    artifacts = find_artifacts(build)
    record["artifacts"] = artifacts

    binary = artifacts.get("binary")
    if cuobjdump_bin and binary:
        record["ptx_dump"] = run_capture(
            [cuobjdump_bin, "--dump-ptx", binary],
            solution_dir / "ptx.txt",
        )
        record["sass_dump"] = run_capture(
            [cuobjdump_bin, "--dump-sass", binary],
            solution_dir / "sass.txt",
        )

    kernel_obj = artifacts.get("kernel_cuda_o")
    if nvdisasm_bin and kernel_obj:
        record["nvdisasm_dump"] = run_capture(
            [nvdisasm_bin, kernel_obj],
            solution_dir / "nvdisasm.txt",
        )

    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Build solutions and dump PTX/SASS artifacts.")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--solution-name", action="append", dest="solution_names", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    workspace = Path(args.workspace).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_json = Path(args.out_json).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cuobjdump_bin = resolve_cuda_tool("cuobjdump")
    nvdisasm_bin = resolve_cuda_tool("nvdisasm")

    payload = {
        "created_at": dt.datetime.now().isoformat(),
        "workspace": str(workspace),
        "task": args.task,
        "tools": {
            "cuobjdump": cuobjdump_bin,
            "nvdisasm": nvdisasm_bin,
        },
        "solutions": [],
    }

    for solution_name in args.solution_names:
        payload["solutions"].append(
            dump_disasm_for_solution(
                solution_name=solution_name,
                task=args.task,
                workspace=workspace,
                out_dir=out_dir,
                cuobjdump_bin=cuobjdump_bin,
                nvdisasm_bin=nvdisasm_bin,
            )
        )

    write_json(out_json, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
