# Fused-MoE M06 Continue Report

created_at: 2026-04-25T01:59:14
task: moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048
hardware: NVIDIA GeForce RTX 4090
previous_incumbent: commit_0002 / moe_codex_20260425_m05_t1_compact_routing
new_incumbent: commit_0003 / moe_codex_20260425_m06_triton_t1_routing_fix1

## Accepted Candidate

Strategy: M06_triton_t1_routing

Candidate JSON:
/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/torch_compile_moe/moe_codex_20260425_m06_triton_t1_routing_fix1.json

Change:
- Added a T=1 Triton routing kernel.
- The kernel fuses sigmoid, group top2, group top4 selection, top8 expert selection, and route weight normalization.
- Existing M05 GEMM/dequant path is unchanged.

## Correctness

correctness_ok: True
max_abs: 0.5
min_matched_ratio: 1.0

Note: `max_abs=0.5` differs from M05's exact match, but FlashInfer-Bench low-bit MoE correctness uses matched-ratio semantics; observed matched_ratio remains 1.0.

## Performance vs Torch Baseline

| seq_len | baseline_ms | candidate_ms | speedup |
| --- | ---: | ---: | ---: |
| 1 | 8.746957 | 7.158118 | 1.221963 |

geomean_speedup: 1.221963

## Incremental Performance vs commit_0002

geomean_speedup: 1.007285

Parent-comparison repeat samples:

| repeat | baseline_ms | candidate_ms | speedup |
| --- | ---: | ---: | ---: |
| 1 | 7.185561 | 7.331430 | 0.980104 |
| 2 | 7.187507 | 7.124429 | 1.008854 |
| 3 | 7.170406 | 7.133594 | 1.005160 |


## Failed/Fixed Attempts

- M06 initial: Triton compile failed because the kernel attempted `tl.load` from a register vector `keep`; fixed by using register broadcast reduction for group membership.
- M06 fix1: correctness passed and median speedup passed gate, but one parent-comparison repeat had `0.980104x`, so timing remains mildly noisy.

## Next Best Strategies

1. M07: reduce Triton routing numerical drift by matching PyTorch route ordering/tie behavior more closely; target `max_abs=0.0` while keeping speed.
2. M08: fuse local expert filtering into routing output so Python does not scan/reshape top8 before GEMM.
3. M09: replace Python selected-expert loop with a Triton/CUDA driver for the two local experts found in this smoke trace.
4. M10: revisit FP8 scaled GEMM with correct scale swizzle/layout, but only if we can build a verified layout transform.
