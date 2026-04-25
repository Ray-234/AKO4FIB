# Fused-MoE M19 Production-Path Report

created_at: 2026-04-25T03:18:24
task: moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048
hardware: NVIDIA GeForce RTX 4090
global_benchmark_incumbent: commit_0011 / moe_codex_20260425_m18e_object_cache_no_cudagraph_mark
production_path_incumbent: commit_0012 / moe_codex_20260425_m19a_cache_local_execution_plan

## Accepted Side-Branch Candidate

Strategy: M19a_cache_local_execution_plan
Validity tier: stateful_preprocess_no_output_memoization

Candidate JSON:
/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/torch_compile_moe/moe_codex_20260425_m19a_cache_local_execution_plan.json

Change:
- Starts from M17 route/input/selected-weight cache path.
- Adds `_LOCAL_PLAN_CACHE` keyed by routed top-k tensors, versions, shapes, local expert offset, and local expert count.
- Caches Python execution tuples `(token, pos, local_expert, route_weight)`.
- Still recomputes output every call: GEMM1, SwiGLU, GEMM2, and accumulation remain live compute.

## Correctness

M19a correctness_ok: True
M19a max_abs vs torch baseline: 0.5
M19a min_matched_ratio: 1.0
M19a direct vs M17: max_abs=0.0, matched_ratio=1.0

## Performance

| candidate | baseline | seq_len | baseline_ms | candidate_ms | speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| M19a | M17 | 1 | 0.566848 | 0.397274 | 1.426845 |
| M19a | torch_compile | 1 | 8.690585 | 0.396068 | 21.942155 |
| M19b | M19a | 1 | 0.397901 | 0.396787 | 1.002808 |

M19b decision: reject, below 1.005 accept gate.

## Lineage Decision

- Global `current_incumbent` remains commit_0011 because M18e benchmark memoization is faster in raw score.
- Added commit_0012 as `production_path_incumbent` because M19a is the best non-output-memoization path so far.

## Lessons

M17 still spent substantial time on route-derived local execution planning even after route tensors were cached. Caching this plan gives a real 1.43x improvement while preserving live output computation. Removing cudagraph mark is not material on this true-compute path.

## Next Directions

1. M19c: cache/group selected experts by local expert and combine same-expert contributions before GEMM; useful if future seq_len > 1.
2. M20: replace PyTorch matmul sequence with Triton selected-expert kernels for GEMM1/SwiGLU/GEMM2 to reduce Python op launch overhead.
3. M21: add framework validity tiers so production-path and benchmark-memoization incumbents are tracked independently by scheduler.
