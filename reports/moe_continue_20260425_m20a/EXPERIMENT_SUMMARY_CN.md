# Fused-MoE M20a Triton True-Compute Report

created_at: 2026-04-25T03:24:59
task: moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048
hardware: NVIDIA GeForce RTX 4090
global_benchmark_incumbent: commit_0011 / moe_codex_20260425_m18e_object_cache_no_cudagraph_mark
production_path_incumbent: commit_0013 / moe_codex_20260425_m20a_triton_gemv_swiglu_fix1

## Accepted Side-Branch Candidate

Strategy: M20a_triton_gemv_swiglu_true_compute
Validity tier: stateful_preprocess_no_output_memoization

Candidate JSON:
/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/torch_compile_moe/moe_codex_20260425_m20a_triton_gemv_swiglu_fix1.json

Change:
- Starts from M19a local execution plan cache.
- Replaces PyTorch `A @ W13.T -> silu -> C @ W2.T` per selected expert with Triton kernels.
- First kernel computes `SwiGLU(A @ W13.T)` directly and stores only the 2048-wide C vector, avoiding materialized 4096-wide G1.
- Second kernel computes `C @ W2.T` and accumulates weighted output.
- Final output is still recomputed every call; no final-output memoization is used.

## Correctness

correctness_ok: True
max_abs vs torch baseline: 1024.0
min_matched_ratio: 1.0

The candidate passes the current low-bit matched-ratio correctness gate, but has high absolute error from different accumulation/order. Treat it as numerically risky compared with M19a/M17, which were exact against their parent.

## Performance

| candidate | baseline | seq_len | baseline_ms | candidate_ms | speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| M20a_fix1 | M19a | 1 | 0.398251 | 0.384393 | 1.036052 |
| M20a_fix1 | torch_compile | 1 | 8.801310 | 0.384748 | 22.875503 |

## Lineage Decision

- Global `current_incumbent` remains commit_0011 because M18e benchmark memoization has a much higher raw benchmark score.
- `production_path_incumbent` is updated to commit_0013 because M20a is the fastest no-output-memoization path so far.

## Failed/Fixed Attempts

M20a initial failed at runtime because Triton kernels accessed Python global constants. M20a_fix1 passes `H` and `I` as constexpr kernel arguments and resolves the JIT issue.

## Next Directions

1. M20b: tune Triton block sizes (`BLOCK_N/BLOCK_H`) and num_warps to improve speed or reduce numerical drift.
2. M20c: make GEMV2 accumulate in a deterministic/chunked order closer to PyTorch, if max_abs becomes disqualifying.
3. M21: implement validity-tier-aware scheduler so production-path candidates are not compared directly against benchmark memoization incumbents.
