# AKO4ALL-v2 单轮搜索实现报告

## 运行摘要

- task: `gdn_decode_qk4_v8_d128_k_last`
- strategy: `d10_batch_regime_specialization`
- baseline: `gdn_decode_codex_20260424_184701_fma_launchbounds_balance`
- candidate: `None`
- decision: `None`
- reason: `None`

## 初始化阶段

- init_status: `reused`
- baseline_verify_passed: `True`
- candidate_verify_passed: `None`

## 分支任务

- branch_packet: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/branch_packets/branch_20260424_231957.json`
- hypothesis: Root bottleneck is `memory_bound_state_traffic` and current parent is `gdn_decode_codex_20260424_184701_fma_launchbounds_balance`. Use profile-doc selected strategy `d10_batch_regime_specialization` to preserve the task contract while changing only the allowed kernel body. Current search tree has 11 nodes and history has 10 entries; no prior memory.  Strategy planner selected `d10_batch_regime_specialization` / `D10` from profile signals ['low_l2_reuse', 'low_occupancy', 'memory_bound'] after excluding used strategies ['d01_one_kernel_full_step_fusion', 'd02_k_last_thread_mapping', 'flashinfer_bench_contract', 'fma_launchbounds', 'fma_launchbounds_warp8_recovery', 'fma_update', 'gdn_decode_memory_bound_state_fusion', 'k_last_thread_mapping', 'launch_bounds', 'warp_row_mapping']. Rationale: ['manifest primary bottleneck is memory-bound state traffic', 'retrieved 6 supporting markdown/KB snippets', 'microbench bias +6.50: rows_per_block control shows different winners across batch regimes | d03_gva_reuse helps small/medium batch but regresses large batch']. Success means compile passes, correctness stays within tolerance, and measured latency beats the baseline geomean.

## Benchmark 结果

- compile_ok: `None`
- correctness_ok: `None`
- geomean_speedup: `None`
- max_output_abs: `None`
- max_state_abs: `None`
- benchmark_repeats: `None`

| batch | baseline_ms | candidate_ms | speedup |
| ---: | ---: | ---: | ---: |

## Disasm 摘要

- disasm_json: `None`
- disasm_signals: `None`


## 搜索树写回

- tree_update: `None`
- tree_path: `None`
- experiment_memory_path: `None`

## 产物路径

- report_dir: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_230621/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_230621/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_d10_batch_regime_specialization_20260424_231957`
- candidate_json: `None`
- benchmark_json: `None`
- candidate_meta_json: `None`

## 当前限制

- 本轮 candidate generator 仍是本地 deterministic 替身，不是真正并发 Codex 子智能体。
- 当前只实装 `fma_launchbounds`，搜索树先以 append-only 方式记录节点与实验记忆。
- correctness 判定采用绝对误差阈值与短 benchmark，适合 MVP 闭环，不等价于完整比赛评测。

## 失败信息

```text
command failed rc=1: /root/mlsys_flashinfer_challenge/.venv/bin/python3 /root/mlsys_flashinfer_challenge/ako4all_v2_framework/agent/subagent_codegen_runner.py --framework-root /root/mlsys_flashinfer_challenge/ako4all_v2_framework --workspace /root/mlsys_flashinfer_challenge --task gdn_decode_qk4_v8_d128_k_last --strategy d10_batch_regime_specialization --baseline-solution gdn_decode_codex_20260424_184701_fma_launchbounds_balance --generator codex --fallback-generator deterministic --branch-packet /root/mlsys_flashinfer_challenge/ako4all_v2_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/branch_packets/branch_20260424_231957.json --out-json /root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_230621/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_230621/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_d10_batch_regime_specialization_20260424_231957/candidate_solution.json --meta-json /root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_230621/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_230621/attempt_001/search_iteration_gdn_decode_qk4_v8_d128_k_last_d10_batch_regime_specialization_20260424_231957/candidate_meta.json --profile-json /root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/avo_scheduler_gdn_decode_qk4_v8_d128_k_last_20260424_230621/worker_sessions/variation_worker_gdn_decode_qk4_v8_d128_k_last_20260424_230621/attempt_001/prior_profile.json
```
