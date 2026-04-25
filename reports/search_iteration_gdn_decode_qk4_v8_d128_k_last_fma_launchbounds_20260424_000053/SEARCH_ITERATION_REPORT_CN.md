# AKO4ALL-v2 单轮搜索实现报告

## 运行摘要

- task: `gdn_decode_qk4_v8_d128_k_last`
- strategy: `fma_launchbounds`
- baseline: `gdn_decode_cuda_warp8`
- candidate: `gdn_decode_ako4allv2_20260424_000053_fma_launchbounds_warp8`
- decision: `keep`
- reason: `candidate improves baseline with geomean speedup 1.006720x`

## 初始化阶段

- init_status: `reused`
- baseline_verify_passed: `True`
- candidate_verify_passed: `True`

## 分支任务

- branch_packet: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/branch_packets/branch_20260424_000053.json`
- hypothesis: Root bottleneck is `memory_bound_state_traffic` and current parent is `gdn_decode_cuda_warp8`. Use deterministic local-subagent strategy `fma_launchbounds` to preserve warp-row mapping while changing only the allowed kernel body. Current search tree has 1 nodes and history has 0 entries; no prior memory. Success means compile passes, correctness stays within tolerance, and measured latency beats the baseline geomean.

## Benchmark 结果

- compile_ok: `True`
- correctness_ok: `True`
- geomean_speedup: `1.0067197195410322`
- max_output_abs: `3.0517578125e-05`
- max_state_abs: `7.62939453125e-06`

| batch | baseline_ms | candidate_ms | speedup |
| ---: | ---: | ---: | ---: |
| 1 | 0.012294399738311767 | 0.012084266543388367 | 1.017388990400776 |
| 8 | 0.012151466806729634 | 0.012083199620246888 | 1.0056497607114225 |
| 32 | 0.01225386659304301 | 0.012288000186284382 | 0.9972222011129629 |

## 搜索树写回

- tree_update: `node_20260424_000307_gdn_decode_ako4allv2_20260424_000053_fma_launchbounds_warp8`
- tree_path: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/tree.json`
- experiment_memory_path: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/experiment_memory.jsonl`

## 产物路径

- report_dir: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_000053`
- candidate_json: `/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/cuda_gdn/gdn_decode_ako4allv2_20260424_000053_fma_launchbounds_warp8.json`
- benchmark_json: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_000053/benchmark_result.json`
- candidate_meta_json: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_000053/candidate_meta.json`

## 当前限制

- 本轮 candidate generator 仍是本地 deterministic 替身，不是真正并发 Codex 子智能体。
- 当前只实装 `fma_launchbounds`，搜索树先以 append-only 方式记录节点与实验记忆。
- correctness 判定采用绝对误差阈值与短 benchmark，适合 MVP 闭环，不等价于完整比赛评测。
