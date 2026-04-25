# AKO4ALL-v2 单轮搜索实现报告

## 运行摘要

- task: `gdn_decode_qk4_v8_d128_k_last`
- strategy: `fma_launchbounds`
- baseline: `gdn_decode_cuda_warp8`
- candidate: `gdn_decode_deterministic_20260424_032220_det_20260424_032220_fma_launchbounds`
- decision: `keep`
- reason: `candidate improves baseline with geomean speedup 1.024204x`

## 初始化阶段

- init_status: `reused`
- baseline_verify_passed: `True`
- candidate_verify_passed: `True`

## 分支任务

- branch_packet: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/branch_packets/branch_20260424_032219.json`
- hypothesis: Root bottleneck is `memory_bound_state_traffic` and current parent is `gdn_decode_cuda_warp8`. Use deterministic local-subagent strategy `fma_launchbounds` to preserve warp-row mapping while changing only the allowed kernel body. Current search tree has 2 nodes and history has 1 entries; 1 prior attempts recorded. Success means compile passes, correctness stays within tolerance, and measured latency beats the baseline geomean.

## Benchmark 结果

- compile_ok: `True`
- correctness_ok: `True`
- geomean_speedup: `1.0242044472258578`
- max_output_abs: `3.0517578125e-05`
- max_state_abs: `7.62939453125e-06`

| batch | baseline_ms | candidate_ms | speedup |
| ---: | ---: | ---: | ---: |
| 1 | 0.01443839967250824 | 0.014028799533843995 | 1.029197091146402 |
| 8 | 0.014131200313568116 | 0.013926400244235993 | 1.014705887073502 |
| 32 | 0.014643199741840363 | 0.014233599603176116 | 1.0287769889615868 |

## 搜索树写回

- tree_update: `node_20260424_032433_gdn_decode_deterministic_20260424_032220_det_20260424_032220_fma_launchbounds`
- tree_path: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/tree.json`
- experiment_memory_path: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/experiment_memory.jsonl`

## 产物路径

- report_dir: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/real_4090_runs/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_032219/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_032219/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_032219`
- candidate_json: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/real_4090_runs/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_032219/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_032219/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_032219/candidate_solution.json`
- benchmark_json: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/real_4090_runs/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_032219/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_032219/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_032219/benchmark_result.json`
- candidate_meta_json: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/real_4090_runs/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_032219/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_032219/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_032219/candidate_meta.json`

## 当前限制

- 本轮 candidate generator 仍是本地 deterministic 替身，不是真正并发 Codex 子智能体。
- 当前只实装 `fma_launchbounds`，搜索树先以 append-only 方式记录节点与实验记忆。
- correctness 判定采用绝对误差阈值与短 benchmark，适合 MVP 闭环，不等价于完整比赛评测。
