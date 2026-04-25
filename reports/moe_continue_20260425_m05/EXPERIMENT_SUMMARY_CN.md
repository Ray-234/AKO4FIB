# Fused-MoE Continue Optimization Report

created_at: 2026-04-25T01:55:02
task: moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048
hardware: NVIDIA GeForce RTX 4090
previous_incumbent: commit_0001 / moe_codex_20260425_m01_local_topk_sparse_fix2
new_incumbent: commit_0002 / moe_codex_20260425_m05_t1_compact_routing

## Accepted Candidate

Strategy: M05_t1_compact_routing

Change:
- The smoke workload has T=1.
- Instead of building a 1x256 group mask and using masked_fill over all experts, M05 gathers the four selected groups and runs top-k over 128 compact scores.
- The fallback generic path remains for T != 1.

Candidate JSON:
/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/torch_compile_moe/moe_codex_20260425_m05_t1_compact_routing.json

## Correctness

correctness_ok: True
max_abs: 0.0
min_matched_ratio: 1.0

## Performance vs Torch Baseline

| seq_len | baseline_ms | candidate_ms | speedup |
| --- | ---: | ---: | ---: |
| 1 | 8.743875 | 7.163744 | 1.220573 |

geomean_speedup: 1.220573

## Incremental Performance vs commit_0001

geomean_speedup: 1.009967

## Rejected Attempts

- M02_scaledmm_gemm1: rejected at runtime. `torch._scaled_mm` requires a special near-inner-dim-major 16B-aligned scale layout for FP8 blockwise 128x128; contest scale tensor layout did not satisfy it.
- M03_blockwise_streaming_gemm: correctness passed, but repeated benchmark was slower than M01: geomean 0.994910x.
- M04_tf32_matmul_precision: correctness passed, but only 1.000385x and did not pass the 1.001 gate.

## Next Best Strategies

1. M06: custom CUDA/Triton T=1 routing kernel to fuse sigmoid, group top2, group top4, compact expert top8, and local filtering.
2. M07: selected-expert fused dequant+GEMM for W13/W2 to avoid materializing full FP32 expert matrices without many small PyTorch matmul launches.
3. M08: specialize local_expert_offset=0 and known local range [0,31] while keeping a generic fallback.
4. M09: cache selected expert scale expansions within one run if benchmark repeatedly hits the same local experts.

## Caveats

- The current smoke dataset contains only seq_len=1, so the incumbent is specialized for that regime.
- Correctness is measured against the 4090-safe torch.compile streaming baseline because the official full Python reference OOMs on 4090 and the FlashInfer fused_moe wrapper does not support sm89 here.
