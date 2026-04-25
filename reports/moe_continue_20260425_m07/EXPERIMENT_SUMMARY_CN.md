# Fused-MoE M07 Continue Report

created_at: 2026-04-25T02:04:05
task: moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048
hardware: NVIDIA GeForce RTX 4090
previous_incumbent: commit_0003 / moe_codex_20260425_m06_triton_t1_routing_fix1
new_incumbent: commit_0004 / moe_codex_20260425_m07_triton_idx_torch_weights

## Accepted Candidate

Strategy: M07_triton_idx_torch_weights

Candidate JSON:
/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/torch_compile_moe/moe_codex_20260425_m07_triton_idx_torch_weights.json

Change:
- Triton T=1 routing still selects expert ids.
- Route weights are recomputed through PyTorch sigmoid/gather/normalize to reduce Triton exp/normalization drift.

## Correctness

correctness_ok: True
max_abs vs torch baseline: 0.5
min_matched_ratio: 1.0

Important: M07 did not eliminate the `max_abs=0.5` drift vs M05/torch baseline. It only matched M06 exactly in the direct M06 comparison. Low-bit correctness still passes with matched_ratio=1.0.

## Performance vs Torch Baseline

| seq_len | baseline_ms | candidate_ms | speedup |
| --- | ---: | ---: | ---: |
| 1 | 8.879309 | 7.175117 | 1.237514 |

geomean_speedup: 1.237514

## Incremental Performance

- vs commit_0003/M06: 1.004650x, max_abs=0.0
- vs commit_0002/M05: 1.003210x, max_abs=0.5

## Notes

The first smoke run had polluted timing, so commit decision uses repeated retests. One repeat vs M06 was below 1.0x, but the median passed the 1.001 gate and no required seq_len fell below the 0.99 gate.

## Next Best Strategies

1. M08: reproduce PyTorch top-k tie/order semantics in Triton or sort selected local experts into M05-equivalent accumulation order to remove max_abs=0.5.
2. M09: emit only local expert ids and weights from routing, so Python does not scan non-local top-k entries.
3. M10: fuse the selected local expert loop for the two smoke experts [0, 30] into one custom driver.
