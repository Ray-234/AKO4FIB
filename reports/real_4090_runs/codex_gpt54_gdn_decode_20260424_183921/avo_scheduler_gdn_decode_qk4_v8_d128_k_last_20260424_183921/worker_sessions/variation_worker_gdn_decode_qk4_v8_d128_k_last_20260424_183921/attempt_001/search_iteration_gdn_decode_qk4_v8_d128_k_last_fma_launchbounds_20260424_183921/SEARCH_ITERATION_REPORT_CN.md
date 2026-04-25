# AKO4ALL-v2 单轮搜索实现报告

## 运行摘要

- task: `gdn_decode_qk4_v8_d128_k_last`
- strategy: `fma_launchbounds`
- baseline: `gdn_decode_codex_20260424_164214_warp8_fma_launchbounds`
- candidate: `gdn_decode_codex_20260424_184019_warp4_fma_launchbounds_occ`
- decision: `reject`
- reason: `candidate does not beat baseline, geomean speedup 0.998959x`

## 初始化阶段

- init_status: `reused`
- baseline_verify_passed: `True`
- candidate_verify_passed: `True`

## 分支任务

- branch_packet: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/branch_packets/branch_20260424_183921.json`
- hypothesis: Root bottleneck is `memory_bound_state_traffic` and current parent is `gdn_decode_codex_20260424_164214_warp8_fma_launchbounds`. Use deterministic local-subagent strategy `fma_launchbounds` to preserve warp-row mapping while changing only the allowed kernel body. Current search tree has 8 nodes and history has 7 entries; 7 prior attempts recorded. Success means compile passes, correctness stays within tolerance, and measured latency beats the baseline geomean.

## Benchmark 结果

- compile_ok: `True`
- correctness_ok: `True`
- geomean_speedup: `0.9989588004604135`
- max_output_abs: `0.0`
- max_state_abs: `0.0`

| batch | baseline_ms | candidate_ms | speedup |
| ---: | ---: | ---: | ---: |
| 1 | 0.011673600226640702 | 0.01178639978170395 | 0.9904296853023477 |
| 8 | 0.011903999745845795 | 0.011776000261306763 | 1.0108695212040382 |
| 32 | 0.011827199906110763 | 0.011878400295972823 | 0.995689622458723 |

## 搜索树写回

- tree_update: `node_20260424_184235_gdn_decode_codex_20260424_184019_warp4_fma_launchbounds_occ`
- tree_path: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/tree.json`
- experiment_memory_path: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/experiment_memory.jsonl`

## 产物路径

- report_dir: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/real_4090_runs/codex_gpt54_gdn_decode_20260424_183921/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_183921/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_183921/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_183921`
- candidate_json: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/real_4090_runs/codex_gpt54_gdn_decode_20260424_183921/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_183921/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_183921/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_183921/candidate_solution.json`
- benchmark_json: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/real_4090_runs/codex_gpt54_gdn_decode_20260424_183921/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_183921/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_183921/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_183921/benchmark_result.json`
- candidate_meta_json: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/real_4090_runs/codex_gpt54_gdn_decode_20260424_183921/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_183921/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_183921/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_183921/candidate_meta.json`

## 当前限制

- 本轮 candidate generator 仍是本地 deterministic 替身，不是真正并发 Codex 子智能体。
- 当前只实装 `fma_launchbounds`，搜索树先以 append-only 方式记录节点与实验记忆。
- correctness 判定采用绝对误差阈值与短 benchmark，适合 MVP 闭环，不等价于完整比赛评测。
