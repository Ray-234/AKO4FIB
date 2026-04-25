# Fused-MoE M22a C Scratch Reuse Report

created_at: 2026-04-25T03:41:39
task: moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048
hardware: NVIDIA GeForce RTX 4090
global_benchmark_incumbent: commit_0011 / moe_codex_20260425_m18e_object_cache_no_cudagraph_mark
production_path_incumbent: commit_0015 / moe_codex_20260425_m22a_reuse_c_scratch

## Accepted Production-Path Candidate

Strategy: M22a_reuse_c_scratch_buffer
Validity tier: true_compute_no_output_memoization_no_weight_materialization

Candidate JSON:
/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/torch_compile_moe/moe_codex_20260425_m22a_reuse_c_scratch.json

Change:
- Starts from M21a fused FP8 weight-dequant GEMV.
- Reuses per-slot 2048-wide float32 scratch buffers for the SwiGLU intermediate C vector.
- Avoids `torch.empty((2048,), ...)` allocation on every selected local expert.
- Still recomputes GEMV1/SwiGLU/GEMV2 and final output every call; no final-output memoization.

## Correctness

correctness_ok: True
max_abs vs torch baseline: 128.0
min_matched_ratio: 1.0
Direct vs M21a max_abs: 0.0, matched_ratio: 1.0

## Performance

| candidate | baseline | seq_len | baseline_ms | candidate_ms | speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| M22a | M21a | 1 | 0.234393 | 0.223834 | 1.047174 |
| M22a | torch_compile | 1 | 8.706266 | 0.221453 | 39.314318 |

## Lineage Decision

- Global `current_incumbent` remains commit_0011 because benchmark memoization remains fastest by raw score.
- `production_path_incumbent` is updated to commit_0015 because M22a is the fastest no-output-memoization path so far.

## Next Directions

1. M22b: reuse output float32 buffer if destination-passing semantics allow, otherwise keep allocation to preserve return semantics.
2. M22c: combine local plan specialization with scratch reuse to reduce Python loop overhead.
3. M23: CUDA/C++ persistent kernel exploration for selected experts, to reduce the current 2-kernel-per-expert launch pattern.
