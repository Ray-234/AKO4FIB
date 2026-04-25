#!/usr/bin/env python3
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import torch
from flashinfer_bench.bench.utils import gen_inputs
from flashinfer_bench.compile import BuilderRegistry
from flashinfer_bench.data import Solution, TraceSet


TASK = "moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048"
DATASET = Path("/root/mlsys_flashinfer_challenge/mlsys26-contest")
BASELINE_JSON = Path(
    "/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/torch_compile_moe/"
    "moe_torch_compile_streaming_baseline_v2.json"
)
CANDIDATE_JSON = Path(
    "/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/torch_compile_moe/"
    "moe_codex_20260425_m23a_t1_fast_generic_fallback.json"
)
OUT_JSON = Path("/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/moe_synthetic_full_axes_probe_20260425.json")


def load_solution(path: Path) -> Solution:
    return Solution.model_validate(json.loads(path.read_text()))


def matched_ratio(a, b, *, atol=1e-2, rtol=1e-2):
    x = a.float()
    y = b.float()
    abs_error = torch.abs(x - y)
    rel_error = abs_error / (torch.abs(y) + 1e-8)
    bad = (abs_error > atol) & (rel_error > rtol)
    return float(1.0 - bad.sum().item() / max(1, bad.numel()))


def randomize_safetensor_inputs(workload):
    # Deep-copy and convert unavailable LFS-backed safetensors inputs to random inputs.
    w = copy.deepcopy(workload)
    for name, source in list(w.inputs.items()):
        if source.type == "safetensors":
            # If the input is absent from workload.inputs, gen_inputs falls back to random generation.
            del w.inputs[name]
    return w


def main():
    ts = TraceSet.from_path(str(DATASET))
    definition = ts.definitions[TASK]
    traces = sorted(ts.workloads[TASK], key=lambda t: int(t.workload.axes["seq_len"]))
    registry = BuilderRegistry.get_instance()
    baseline = load_solution(BASELINE_JSON)
    candidate = load_solution(CANDIDATE_JSON)
    runners = {
        baseline.name: registry.build(definition, baseline),
        candidate.name: registry.build(definition, candidate),
    }
    rows = []
    for trace in traces:
        seq_len = int(trace.workload.axes["seq_len"])
        row = {"seq_len": seq_len, "axes": dict(trace.workload.axes)}
        print(f"seq_len={seq_len}", flush=True)
        try:
            torch.manual_seed(20260425 + seq_len)
            synthetic_workload = randomize_safetensor_inputs(trace.workload)
            inputs = gen_inputs(definition, synthetic_workload, device="cuda:0")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                baseline_out = runners[baseline.name](*inputs)
            torch.cuda.synchronize()
            row["baseline_once_s"] = time.perf_counter() - t0
            t1 = time.perf_counter()
            with torch.no_grad():
                candidate_out = runners[candidate.name](*inputs)
            torch.cuda.synchronize()
            row["candidate_once_s"] = time.perf_counter() - t1
            row["max_abs"] = float((candidate_out.float() - baseline_out.float()).abs().max().item())
            row["matched_ratio"] = matched_ratio(candidate_out, baseline_out)
            row["ok"] = row["matched_ratio"] >= 0.95
            del inputs, baseline_out, candidate_out
        except Exception as exc:  # noqa: BLE001
            row["ok"] = False
            row["error"] = str(exc)[-4000:]
        rows.append(row)
        OUT_JSON.write_text(json.dumps({"task": TASK, "rows": rows}, indent=2, ensure_ascii=False))
        torch.cuda.empty_cache()
    print(OUT_JSON)


if __name__ == "__main__":
    main()
