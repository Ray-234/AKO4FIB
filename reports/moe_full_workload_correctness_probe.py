#!/usr/bin/env python3
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from flashinfer_bench.bench.utils import gen_inputs
from flashinfer_bench.compile import BuilderRegistry
from flashinfer_bench.data import Solution, TraceSet
from safetensors.torch import load_file


TASK = "moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048"
DATASET = Path("/root/mlsys_flashinfer_challenge/mlsys26-contest")
BASELINE_JSON = Path(
    "/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/torch_compile_moe/"
    "moe_torch_compile_streaming_baseline_v2.json"
)
CANDIDATES = [
    Path(
        "/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/torch_compile_moe/"
        "moe_codex_20260425_m22b_reuse_output_workspace.json"
    ),
    Path(
        "/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/torch_compile_moe/"
        "moe_codex_20260425_m18e_object_cache_no_cudagraph_mark.json"
    ),
]
OUT_JSON = Path("/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/moe_full_workload_correctness_probe_20260425.json")


def load_json(path: Path):
    return json.loads(path.read_text())


def matched_ratio(a, b, *, atol=1e-2, rtol=1e-2):
    x = a.float()
    y = b.float()
    abs_error = torch.abs(x - y)
    rel_error = abs_error / (torch.abs(y) + 1e-8)
    bad = (abs_error > atol) & (rel_error > rtol)
    return float(1.0 - bad.sum().item() / max(1, bad.numel()))


def load_workload_safetensors(workload):
    tensors = {}
    file_cache = {}
    for name, source in workload.inputs.items():
        if source.type != "safetensors":
            continue
        path = (DATASET / source.path).resolve()
        if path not in file_cache:
            file_cache[path] = load_file(str(path), device="cpu")
        tensors[name] = file_cache[path][source.tensor_key]
    return tensors


def main():
    ts = TraceSet.from_path(str(DATASET))
    definition = ts.definitions[TASK]
    traces = sorted(ts.workloads[TASK], key=lambda t: int(t.workload.axes["seq_len"]))
    registry = BuilderRegistry.get_instance()
    baseline_solution = Solution.model_validate(load_json(BASELINE_JSON))
    candidate_solutions = [Solution.model_validate(load_json(p)) for p in CANDIDATES]
    runners = {baseline_solution.name: registry.build(definition, baseline_solution)}
    for solution in candidate_solutions:
        runners[solution.name] = registry.build(definition, solution)

    rows = []
    for trace in traces:
        seq_len = int(trace.workload.axes["seq_len"])
        row = {"seq_len": seq_len, "candidates": {}}
        print(f"seq_len={seq_len}", flush=True)
        try:
            torch.manual_seed(20260425 + seq_len)
            safe_tensors = load_workload_safetensors(trace.workload)
            inputs = gen_inputs(definition, trace.workload, device="cuda:0", safe_tensors=safe_tensors)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                baseline_out = runners[baseline_solution.name](*inputs)
            torch.cuda.synchronize()
            row["baseline_once_s"] = time.perf_counter() - t0
            for solution in candidate_solutions:
                name = solution.name
                try:
                    t1 = time.perf_counter()
                    with torch.no_grad():
                        out = runners[name](*inputs)
                    torch.cuda.synchronize()
                    row["candidates"][name] = {
                        "ok": True,
                        "once_s": time.perf_counter() - t1,
                        "max_abs": float((out.float() - baseline_out.float()).abs().max().item()),
                        "matched_ratio": matched_ratio(out, baseline_out),
                    }
                except Exception as exc:  # noqa: BLE001
                    row["candidates"][name] = {"ok": False, "error": str(exc)[-2000:]}
            del inputs, baseline_out
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            row["error"] = str(exc)[-4000:]
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        rows.append(row)
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps({"dataset": str(DATASET), "task": TASK, "rows": rows}, indent=2, ensure_ascii=False))
    print(OUT_JSON)


if __name__ == "__main__":
    main()
