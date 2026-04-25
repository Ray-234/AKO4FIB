# AKO4ALL-v2 单轮搜索实现报告

## 运行摘要

- task: `gdn_decode_qk4_v8_d128_k_last`
- strategy: `fma_launchbounds`
- baseline: `gdn_decode_cuda_warp8`
- candidate: `gdn_decode_codex_20260424_032150_det_20260424_032150_fma_launchbounds`
- decision: `reject`
- reason: `benchmark script failed before producing metrics`

## 初始化阶段

- init_status: `reused`
- baseline_verify_passed: `True`
- candidate_verify_passed: `True`

## 分支任务

- branch_packet: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/framework_smoke_20260424_032149/isolated_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/branch_packets/branch_20260424_032150.json`
- hypothesis: Root bottleneck is `memory_bound_state_traffic` and current parent is `gdn_decode_cuda_warp8`. Use deterministic local-subagent strategy `fma_launchbounds` to preserve warp-row mapping while changing only the allowed kernel body. Current search tree has 3 nodes and history has 2 entries; 2 prior attempts recorded. Success means compile passes, correctness stays within tolerance, and measured latency beats the baseline geomean.

## Benchmark 结果

- compile_ok: `False`
- correctness_ok: `False`
- geomean_speedup: `None`
- max_output_abs: `None`
- max_state_abs: `None`

| batch | baseline_ms | candidate_ms | speedup |
| ---: | ---: | ---: | ---: |
| 1 | None | None | None |
| 8 | None | None | None |

## 搜索树写回

- tree_update: `node_20260424_032150_gdn_decode_codex_20260424_032150_det_20260424_032150_fma_launchbounds`
- tree_path: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/framework_smoke_20260424_032149/isolated_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/tree.json`
- experiment_memory_path: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/framework_smoke_20260424_032149/isolated_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/experiment_memory.jsonl`

## 产物路径

- report_dir: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/framework_smoke_20260424_032149/isolated_framework/reports/scheduler_reports/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_032150/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_032150/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_032150`
- candidate_json: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/framework_smoke_20260424_032149/isolated_framework/reports/scheduler_reports/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_032150/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_032150/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_032150/candidate_solution.json`
- benchmark_json: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/framework_smoke_20260424_032149/isolated_framework/reports/scheduler_reports/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_032150/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_032150/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_032150/benchmark_result.json`
- candidate_meta_json: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/framework_smoke_20260424_032149/isolated_framework/reports/scheduler_reports/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_032150/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_032150/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260424_032150/candidate_meta.json`

## 当前限制

- 本轮 candidate generator 仍是本地 deterministic 替身，不是真正并发 Codex 子智能体。
- 当前只实装 `fma_launchbounds`，搜索树先以 append-only 方式记录节点与实验记忆。
- correctness 判定采用绝对误差阈值与短 benchmark，适合 MVP 闭环，不等价于完整比赛评测。
