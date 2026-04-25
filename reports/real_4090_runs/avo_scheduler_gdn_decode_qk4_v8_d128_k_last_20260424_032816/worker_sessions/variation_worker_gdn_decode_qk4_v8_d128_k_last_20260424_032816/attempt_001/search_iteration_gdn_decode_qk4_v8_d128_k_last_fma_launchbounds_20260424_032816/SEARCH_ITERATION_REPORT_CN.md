# AKO4ALL-v2 单轮搜索实现报告

## 运行摘要

- task: `gdn_decode_qk4_v8_d128_k_last`
- strategy: `fma_launchbounds`
- baseline: `gdn_decode_deterministic_20260424_032220_det_20260424_032220_fma_launchbounds`
- candidate: `gdn_decode_codex_20260424_032816_det_20260424_032816_fma_launchbounds`
- decision: `keep`
- reason: `candidate improves baseline with geomean speedup 1.030292x`

## 初始化阶段

- init_status: `reused`
- baseline_verify_passed: `True`
- candidate_verify_passed: `True`

## 分支任务

- branch_packet: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/branch_packets/branch_20260424_032816.json`
- hypothesis: Root bottleneck is `memory_bound_state_traffic` and current parent is `gdn_decode_deterministic_20260424_032220_det_20260424_032220_fma_launchbounds`. Use deterministic local-subagent strategy `fma_launchbounds` to preserve warp-row mapping while changing only the allowed kernel body. Current search tree has 3 nodes and history has 2 entries; 2 prior attempts recorded. Success means compile passes, correctness stays within tolerance, and measured latency beats the baseline geomean.

## Benchmark 结果

- compile_ok: `True`
- correctness_ok: `True`
- geomean_speedup: `1.0302923970404938`
- max_output_abs: `0.0`
- max_state_abs: `0.0`

| batch | baseline_ms | candidate_ms | speedup |
| ---: | ---: | ---: | ---: |
| 1 | 0.013823999464511872 | 0.013619199395179749 | 1.0150375997435361 |
| 8 | 0.014233599603176116 | 0.013312000036239623 | 1.0692307365104865 |
| 32 | 0.013414399325847625 | 0.013312000036239623 | 1.0076922543065834 |

## 搜索树写回

- tree_update: `node_20260424_033030_gdn_decode_codex_20260424_032816_det_20260424_032816_fma_launchbounds`
- tree_path: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/tree.json`
- experiment_memory_path: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/experiment_memory.jsonl`

## 产物路径

- report_dir: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/real_4090_runs/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_032816/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_032816/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_032816`
- candidate_json: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/real_4090_runs/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_032816/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_032816/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_032816/candidate_solution.json`
- benchmark_json: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/real_4090_runs/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_032816/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_032816/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_032816/benchmark_result.json`
- candidate_meta_json: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/real_4090_runs/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_032816/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_032816/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_032816/candidate_meta.json`

## 当前限制

- 本轮 candidate generator 仍是本地 deterministic 替身，不是真正并发 Codex 子智能体。
- 当前只实装 `fma_launchbounds`，搜索树先以 append-only 方式记录节点与实验记忆。
- correctness 判定采用绝对误差阈值与短 benchmark，适合 MVP 闭环，不等价于完整比赛评测。
