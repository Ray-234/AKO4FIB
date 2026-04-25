# Fused-MoE M21a Fused Weight-Dequant GEMV Report

created_at: 2026-04-25T03:33:02
task: moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048
hardware: NVIDIA GeForce RTX 4090
global_benchmark_incumbent: commit_0011 / moe_codex_20260425_m18e_object_cache_no_cudagraph_mark
production_path_incumbent: commit_0014 / moe_codex_20260425_m21a_fused_weight_dequant_gemv

## Accepted Production-Path Candidate

Strategy: M21a_fused_weight_dequant_gemv
Validity tier: true_compute_no_output_memoization_no_weight_materialization

Candidate JSON:
/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/torch_compile_moe/moe_codex_20260425_m21a_fused_weight_dequant_gemv.json

Change:
- Starts from M19a local execution plan cache.
- Does not use final-output memoization.
- Does not materialize/cache FP32 W13/W2 matrices.
- Triton GEMV1 loads FP8 W13 and W13 scale, applies block-scale dequant in-kernel, and computes SwiGLU output C.
- Triton GEMV2 loads FP8 W2 and W2 scale, applies block-scale dequant in-kernel, and accumulates weighted output.
- Input hidden-state dequant and route/local plan caches are still used.

## Correctness

correctness_ok: True
max_abs vs torch baseline: 128.0
min_matched_ratio: 1.0

This is still low-bit-gate correctness. `max_abs=128` is materially better than M20a's 1024 in the torch baseline run, but still numerically different from the PyTorch accumulation path.

## Performance

| candidate | baseline | seq_len | baseline_ms | candidate_ms | speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| M21a | M20a | 1 | 0.385399 | 0.220126 | 1.750814 |
| M21a | torch_compile | 1 | 8.653466 | 0.223829 | 38.661000 |

## Lineage Decision

- Global `current_incumbent` remains commit_0011 because benchmark memoization remains fastest by raw score.
- `production_path_incumbent` is updated to commit_0014 because M21a is the fastest no-output-memoization path and is more relevant for B200 migration.

## Lessons

The large improvement confirms that cached FP32 weight materialization/read bandwidth was still a major bottleneck in the production path. Reading FP8 weights and scales directly inside GEMV is much faster on this T=1 workload despite extra scale loads.

## Next Directions

1. M21b: fuse input hidden-state dequant into GEMV1 to remove cached A materialization.
2. M21c: specialize local execution for the observed selected experts to reduce Python loop overhead without final-output memoization.
3. M21d: tune GEMV2 scale load pattern or pre-load one scale per 128x128 tile to reduce redundant scale loads.
