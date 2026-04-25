# Fused-MoE Autonomous Batch M11-M14 Report

created_at: 2026-04-25T02:45:04
task: moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048
incumbent_kept: commit_0004 / moe_codex_20260425_m07_triton_idx_torch_weights
incumbent_best_score: 1.2375142337729672

## Summary

| strategy | candidate | comparison | correctness | geomean | max_abs | decision |
| --- | --- | --- | --- | ---: | ---: | --- |
| M11_triton_local_only_routing | moe_codex_20260425_m11_triton_local_only_routing | vs M07 | True | 1.001374 | 0.0 | keep |
| M11_triton_local_only_routing | moe_codex_20260425_m11_triton_local_only_routing | vs torch baseline, repeats=5 | True | 1.230108 | 0.5 | keep |
| M12_compiled_dequant_matmul | moe_codex_20260425_m12_compiled_dequant_matmul | vs M07 | True | 0.978645 | 0.0 | reject |
| M13_trim_triton_route_loads | moe_codex_20260425_m13_trim_triton_route_loads | vs M07 | True | 1.001623 | 0.0 | keep |
| M13_trim_triton_route_loads | moe_codex_20260425_m13_trim_triton_route_loads | vs torch baseline, repeats=5 | True | 1.218177 | 0.5 | keep |
| M14_m07_tf32 | moe_codex_20260425_m14_m07_tf32 | vs M07 | True | 1.000364 | 0.0 | reject |

## Decision

No lineage update. M11 and M13 had small incremental signals against M07, but neither exceeded the current best score when measured against the torch baseline. M12 and M14 were rejected.

## Lessons

- M11 local-only Triton routing can make direct M07 comparison pass by a very narrow margin and gives `max_abs=0.0` vs M07, but its total score is below current best.
- M12 compiled dequant+matmul regresses; combining dequant and matmul in torch.compile does not fuse this path effectively.
- M13 removing unused Triton route loads is too small and noisy to commit.
- M14 TF32/high precision remains below the accept gate.

## Next Automated Direction

The next useful strategy should move beyond routing micro-edits. The highest-value path is a custom selected-expert GEMM/dequant kernel or a routing+local-filter kernel that outputs exactly the two local experts and avoids Python/Torch nonzero without host synchronization.
