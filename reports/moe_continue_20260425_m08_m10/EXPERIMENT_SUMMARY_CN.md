# Fused-MoE M08-M10 Rejected Branches Report

created_at: 2026-04-25T02:37:27
task: moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048
current_incumbent_kept: commit_0004 / moe_codex_20260425_m07_triton_idx_torch_weights

## Goal

Continue from M07 and try to either remove the remaining `max_abs=0.5` drift or reduce T=1 dispatch overhead.

## Results

| strategy | candidate | correctness | geomean | max_abs | decision | reason |
| --- | --- | --- | ---: | ---: | --- | --- |
| M08_m05_ordered_weights | moe_codex_20260425_m08_m05_ordered_weights | True | 0.998724 | 0.5 | reject | candidate does not meet min accept speedup 1.001000x, geomean speedup 0.998724x |
| M09_t1_host_scan_topk | moe_codex_20260425_m09_t1_host_scan_topk | True | 0.942047 | 0.0 | reject | candidate has per-seq regression below 0.990000x, worst 0.942047x |
| M10_no_cudagraph_mark | moe_codex_20260425_m10_no_cudagraph_mark | True | 0.997962 | 0.0 | reject | candidate does not meet min accept speedup 1.001000x, geomean speedup 0.997962x |

## Interpretation

- M08 restored the M05-style normalization order, but added back enough PyTorch routing work to lose speed; it was rejected.
- M09 made the T=1 local expert scan exact, but host `.item()` over top-k slots caused synchronization overhead and regressed to 0.94x.
- M10 removed `cudagraph_mark_step_begin`, but repeated timing slightly regressed, so the marker is not the bottleneck.

## Next Best Strategies

1. M11: write a Triton routing kernel that emits only local experts and weights in M05-compatible order, avoiding both global top8 host scan and PyTorch compact reroute.
2. M12: move selected expert GEMM/dequant into a custom Triton/CUDA path; routing-only changes are now yielding sub-1% gains.
3. M13: create an offline microbench for routing-only and GEMM-only slices to stop full-kernel noise from obscuring small changes.
