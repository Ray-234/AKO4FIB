# Multi-Strategy Explorer Report

created_at: 2026-04-25T01:07:02.945838
task: gdn_decode_qk4_v8_d128_k_last
baseline_solution: gdn_decode_codex_20260424_232214_d10_batch_regime_w16_w4
batch_sizes: 1,8,32
dry_run: True

## Ranking

| rank | strategy | solution | correct | decision | geomean | worst_batch | reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | D12 | gdn_decode_codex_20260425_0043_d12_warp_gate_broadcast | None | dry_run | None | None | dry run; benchmark not executed |
| 2 | D13 | gdn_decode_codex_20260425_0043_d13_exp2_gate_path | None | dry_run | None | None | dry run; benchmark not executed |

## Batch Details

### D12 / gdn_decode_codex_20260425_0043_d12_warp_gate_broadcast

| batch | baseline_ms | candidate_ms | speedup |
| --- | ---: | ---: | ---: |
| 1 | None | None | None |
| 8 | None | None | None |
| 32 | None | None | None |

### D13 / gdn_decode_codex_20260425_0043_d13_exp2_gate_path

| batch | baseline_ms | candidate_ms | speedup |
| --- | ---: | ---: | ---: |
| 1 | None | None | None |
| 8 | None | None | None |
| 32 | None | None | None |

## Recommendation

本轮没有满足 correctness、geomean 和 batch regression 门槛的候选。
