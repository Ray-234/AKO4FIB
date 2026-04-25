# Fused-MoE From-Scratch Optimization Report

created_at: 2026-04-25T01:25:05
task: moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048
hardware: NVIDIA GeForce RTX 4090

## Baseline

Requested baseline: torch.compile.

Final baseline solution:
/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/torch_compile_moe/moe_torch_compile_streaming_baseline_v2.json

Reasoning:
- Official Python reference OOMs on 4090 because it fully dequantizes all FP8 weights to FP32.
- FlashInfer official fused_moe wrapper is not usable on this 4090 environment: runtime reports `No supported CUDA architectures found for major versions [10, 12]`.
- The baseline therefore uses torch.compile helpers and streams per-expert FP8 block-scale dequantization.

## Candidate

Candidate solution:
/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/torch_compile_moe/moe_codex_20260425_m01_local_topk_sparse_fix2.json

Strategy: M01_local_topk_sparse_loop

Core change:
- Baseline scans all 32 local experts and checks whether each appears in top-k.
- Candidate iterates only local top-k slots. For the current smoke workload `seq_len=1`, this usually visits 0-2 local experts instead of all 32.

## Correctness

correctness_ok: True
max_abs: 0.0
min_matched_ratio: 1.0

## Performance

| seq_len | baseline_ms | candidate_ms | speedup |
| --- | ---: | ---: | ---: |
| 1 | 8.732262 | 7.159193 | 1.219727 |

geomean_speedup: 1.219727

Repeat samples:

| repeat | baseline_ms | candidate_ms | speedup |
| --- | ---: | ---: | ---: |
| 1 | 8.732262 | 7.160419 | 1.219518 |
| 2 | 8.753925 | 7.159193 | 1.222753 |
| 3 | 8.650128 | 7.150388 | 1.209743 |


## Lineage

Committed recommendation recorded as commit_0001 because correctness passed and repeated speedup is stable for the only smoke workload.

lineage_state:
/root/mlsys_flashinfer_challenge/ako4all_v2_framework/tasks/moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048/lineage/lineage_state.json

## Next Strategies

1. M02: specialize seq_len=1 and local_expert_offset=0 more aggressively; avoid generic token/expert bookkeeping and Python-side `tolist()` where possible.
2. M03: cache or pre-expand selected expert scale layout inside a custom CUDA/Triton path to reduce repeat_interleave overhead.
3. M04: write a custom routing kernel for DeepSeek no-aux top-k to avoid PyTorch topk/scatter overhead on tiny T.
4. M05: fuse dequant + GEMM for selected expert instead of materializing full FP32 expert matrices.

## Caveats

- Current smoke dataset has only `seq_len=1`; no broad token-count regime has been validated.
- Correctness is checked against the 4090-safe streaming torch baseline, not the official full reference, because the official full reference OOMs on this 4090.
- This is a Python/torch baseline optimization, not yet a production CUDA fused-MoE kernel.
