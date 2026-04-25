# AKO4ALL-v2 单轮搜索实现报告

## 运行摘要

- task: `gdn_decode_qk4_v8_d128_k_last`
- strategy: `fma_launchbounds`
- baseline: `gdn_decode_cuda_warp8`
- candidate: `None`
- decision: `None`
- reason: `None`

## 初始化阶段

- init_status: `reused`
- baseline_verify_passed: `True`
- candidate_verify_passed: `None`

## 分支任务

- branch_packet: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/tasks/gdn_decode_qk4_v8_d128_k_last/search/branch_packets/branch_20260423_235929.json`
- hypothesis: Root bottleneck is `memory_bound_state_traffic` and current parent is `gdn_decode_cuda_warp8`. Use deterministic local-subagent strategy `fma_launchbounds` to preserve warp-row mapping while changing only the allowed kernel body. Current search tree has 1 nodes and history has 0 entries; no prior memory. Success means compile passes, correctness stays within tolerance, and measured latency beats the baseline geomean.

## Benchmark 结果

- compile_ok: `None`
- correctness_ok: `None`
- geomean_speedup: `None`
- max_output_abs: `None`
- max_state_abs: `None`

| batch | baseline_ms | candidate_ms | speedup |
| ---: | ---: | ---: | ---: |

## 搜索树写回

- tree_update: `None`
- tree_path: `None`
- experiment_memory_path: `None`

## 产物路径

- report_dir: `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/search_iteration_gdn_decode_qk4_v8_d128_k_last_fma_launchbounds_20260423_235929`
- candidate_json: `None`
- benchmark_json: `None`
- candidate_meta_json: `None`

## 当前限制

- 本轮 candidate generator 仍是本地 deterministic 替身，不是真正并发 Codex 子智能体。
- 当前只实装 `fma_launchbounds`，搜索树先以 append-only 方式记录节点与实验记忆。
- correctness 判定采用绝对误差阈值与短 benchmark，适合 MVP 闭环，不等价于完整比赛评测。

## 失败信息

```text
fma_update transform target not found
```
