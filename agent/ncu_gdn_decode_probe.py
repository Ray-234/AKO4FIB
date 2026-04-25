#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

import benchmark_gdn_decode_candidate as bench


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def torch_cache_root() -> Path:
    root = os.environ.get("FIB_CACHE_PATH")
    if root:
        return Path(root).expanduser().resolve() / "torch"
    return (Path.home() / ".cache" / "flashinfer_bench" / "cache" / "torch").resolve()


def entry_symbol(payload: dict[str, Any]) -> str:
    entry = str(payload.get("spec", {}).get("entry_point", "")).strip()
    if "::" not in entry:
        raise ValueError(f"unsupported entry_point: {entry}")
    return entry.rsplit("::", 1)[1]


def find_cached_binary(solution_name: str) -> Path | None:
    candidates = sorted(
        torch_cache_root().glob(f"torch_{solution_name}_*/torch_{solution_name}_*.so"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def remove_stale_torch_locks(solution_name: str, *, min_age_seconds: float = 60.0) -> list[str]:
    import time

    removed: list[str] = []
    now = time.time()
    for lock_path in torch_cache_root().glob(f"torch_{solution_name}_*/lock"):
        try:
            age = now - lock_path.stat().st_mtime
        except FileNotFoundError:
            continue
        if age < min_age_seconds:
            continue
        try:
            lock_path.unlink()
            removed.append(str(lock_path))
        except OSError:
            pass
    return removed


def build_manifest(
    *,
    workspace: Path,
    solution_name: str,
    out_json: Path,
    allow_build: bool,
) -> dict[str, Any]:
    staged_path = bench.solution_dir(workspace) / f"{solution_name}.json"
    payload = bench.load_json(staged_path)
    symbol = entry_symbol(payload)
    binary = find_cached_binary(solution_name)
    removed_locks: list[str] = []

    if not binary and allow_build:
        bench.log(f"cached extension missing; build solution before NCU: {solution_name}")
        removed_locks = remove_stale_torch_locks(solution_name)
        import torch  # noqa: F401
        from flashinfer_bench.compile import BuilderRegistry
        from flashinfer_bench.data import TraceSet

        ts = TraceSet.from_path(str(workspace / "smoke_dataset"))
        definition = ts.definitions[str(payload["definition"])]
        runner = BuilderRegistry.get_instance().build(definition, ts._solution_by_name[solution_name])
        binary_text = runner.metadata.misc.get("binary") if runner.metadata.misc else None
        binary = Path(binary_text).resolve() if binary_text else find_cached_binary(solution_name)

    if not binary:
        raise FileNotFoundError(f"compiled binary not found for solution {solution_name}")

    manifest = {
        "workspace": str(workspace),
        "solution_name": solution_name,
        "task": payload.get("definition"),
        "entry_symbol": symbol,
        "module_name": binary.stem,
        "binary": str(binary),
        "solution_json": str(staged_path),
        "removed_stale_locks": removed_locks,
    }
    write_json(out_json, manifest)
    return manifest


def load_compiled_callable(manifest: dict[str, Any]):
    binary = Path(str(manifest["binary"])).resolve()
    module_name = str(manifest["module_name"])
    symbol = str(manifest["entry_symbol"])
    spec = importlib.util.spec_from_file_location(module_name, binary)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load compiled extension: {binary}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return getattr(module, symbol)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one profiler-bracketed GDN decode candidate launch for NCU.")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--solution-name", required=True)
    parser.add_argument("--build-manifest")
    parser.add_argument("--prebuild-only", action="store_true")
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out-json")
    args = parser.parse_args()

    workspace = Path(args.workspace).resolve()
    staged_path = bench.solution_dir(workspace) / f"{args.solution_name}.json"
    bench.log(f"load solution for NCU probe: {staged_path}")
    payload = bench.load_json(staged_path)
    task_name = str(payload.get("definition", "")).strip()
    if not task_name:
        raise ValueError(f"solution missing definition: {staged_path}")

    manifest_path = Path(args.build_manifest).resolve() if args.build_manifest else None
    if args.prebuild_only:
        if not manifest_path:
            raise ValueError("--build-manifest is required with --prebuild-only")
        manifest = build_manifest(
            workspace=workspace,
            solution_name=args.solution_name,
            out_json=manifest_path,
            allow_build=not args.no_build,
        )
        print(json.dumps({"prebuild_ok": True, **manifest}, indent=2, ensure_ascii=False))
        return 0

    if manifest_path and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    elif manifest_path:
        manifest = build_manifest(
            workspace=workspace,
            solution_name=args.solution_name,
            out_json=manifest_path,
            allow_build=not args.no_build,
        )
    else:
        manifest = {
            "workspace": str(workspace),
            "solution_name": args.solution_name,
            "task": task_name,
            "entry_symbol": entry_symbol(payload),
            "module_name": None,
            "binary": None,
            "solution_json": str(staged_path),
        }

    bench.log("import torch for replay probe")
    import torch

    if manifest.get("binary"):
        bench.log(f"load prebuilt extension: {manifest['binary']}")
        callable_obj = load_compiled_callable(manifest)
    else:
        bench.log(f"build solution for NCU probe: {args.solution_name}")
        from flashinfer_bench.compile import BuilderRegistry
        from flashinfer_bench.data import TraceSet

        ts = TraceSet.from_path(str(workspace / "smoke_dataset"))
        definition = ts.definitions[task_name]
        runner = BuilderRegistry.get_instance().build(definition, ts._solution_by_name[args.solution_name])
        callable_obj = runner.call_destination_passing
        bench.log(f"built solution for NCU probe: {args.solution_name}")

    bench.log(f"allocate inputs for NCU probe: batch={args.batch_size}")
    inputs = bench.make_inputs(args.batch_size, torch=torch)
    outputs = bench.allocate_decode_outputs(args.batch_size, torch=torch)

    bench.log(f"warmup NCU probe: warmup={args.warmup}")
    for _ in range(args.warmup):
        callable_obj(*inputs, *outputs)
    torch.cuda.synchronize()

    bench.log("start profiler-bracketed launch")
    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    callable_obj(*inputs, *outputs)
    torch.cuda.synchronize()
    cudart.cudaProfilerStop()
    bench.log("finished profiler-bracketed launch")

    result = {
        "workspace": str(workspace),
        "task": task_name,
        "solution_name": args.solution_name,
        "batch_size": args.batch_size,
        "warmup": args.warmup,
        "profiled_launches": 1,
        "build_manifest": str(manifest_path) if manifest_path else None,
        "binary": manifest.get("binary"),
    }
    if args.out_json:
        write_json(Path(args.out_json).resolve(), result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
