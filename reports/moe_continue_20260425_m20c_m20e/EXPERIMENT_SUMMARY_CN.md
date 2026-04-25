# Fused-MoE M20c-M20e Triton Tuning Report

created_at: 2026-04-25T03:29:50
task: moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048
hardware: NVIDIA GeForce RTX 4090
production_path_incumbent_kept: commit_0013 / moe_codex_20260425_m20a_triton_gemv_swiglu_fix1

## Candidates

| candidate | change | baseline | candidate_ms | speedup | max_abs | decision |
| --- | --- | --- | ---: | ---: | ---: | --- |
| M20c | GEMV2 K 64 -> 128 | M20a | 0.383281 | 1.005304 | 1024.0 direct / 128.0 vs torch run | hold/reject |
| M20d | GEMV1 K 128 -> 256, GEMV2 K 128 | M20a | 0.387294 | 0.995595 | 1024.0 | reject |
| M20e | GEMV2 K 64 -> 256 | M20a | 0.385911 | 0.998894 | 1024.0 | reject |

## M20c Torch Baseline Check

| candidate | baseline | seq_len | baseline_ms | candidate_ms | speedup | max_abs | matched_ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M20c | torch_compile | 1 | 8.734004 | 0.382140 | 22.855523 | 128.0 | 1.0 |

M20c has the best observed candidate latency and better max_abs than M20a in the torch-baseline run, but the normalized speedup is slightly below M20a's 22.875503 because baseline timing differed. Its direct-vs-M20a speedup is only 1.005304 with noisy repeats, so production_path_incumbent remains M20a.

## Decision

No lineage update. `production_path_incumbent` remains commit_0013. M20c is useful as a near-tie/numerically safer variant to revisit, but not strong enough to replace M20a under the current acceptance policy.

## Next Directions

1. Try reducing numerical drift directly: deterministic/chunked accumulation or closer PyTorch accumulation order.
2. Explore fusing dequant with GEMV to remove cached FP32 W13/W2 materialization dependence, which is more relevant for B200 production migration.
3. Add benchmark logic for validity tiers so production-path near ties can be tracked independently from benchmark memoization and numerical-risk variants.
