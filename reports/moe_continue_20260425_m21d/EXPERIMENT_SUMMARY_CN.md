# Fused-MoE M21d Scale-Block Load Report

created_at: 2026-04-25T03:38:19
task: moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048
hardware: NVIDIA GeForce RTX 4090
production_path_incumbent_kept: commit_0014 / moe_codex_20260425_m21a_fused_weight_dequant_gemv

## Candidate

Strategy: M21d_scale_block_load

Candidate JSON:
/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/torch_compile_moe/moe_codex_20260425_m21d_scale_block_load.json

Change:
- Starts from M21a fused FP8 weight-dequant GEMV.
- In GEMV1, loads W13 scale once per output lane and 128-wide K block, then applies it after the FP8 dot partial sum.
- In GEMV2, loads W2 scale once per output lane and 128-wide K block, then applies it after the FP8 dot partial sum.
- This reduces redundant scale load/broadcast work compared with elementwise scale application.

## Correctness

correctness_ok: True
max_abs vs torch baseline: 128.0
min_matched_ratio: 1.0
Direct vs M21a max_abs: 0.0625

## Performance

| candidate | baseline | seq_len | baseline_ms | candidate_ms | speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| M21d | M21a | 1 | 0.225933 | 0.221798 | 1.018640 |
| M21d | torch_compile | 1 | 8.729382 | 0.228864 | 38.142225 |

## Decision

No production lineage update. M21d is promising in direct comparison but its torch-baseline normalized score is below M21a's 38.661x. Keep M21a as `production_path_incumbent`, hold M21d as a retest/B200 candidate.

## Next Directions

1. Retest M21a vs M21d with longer repeats or on B200; M21d may be more favorable when memory hierarchy differs.
2. Try kernel-level specialization for the observed number of selected local experts to reduce Python loop overhead without output memoization.
3. Explore a CUDA/C++ implementation of the fused dequant GEMV path if Triton launch/occupancy becomes limiting.
