# Profile-Doc-Strategy 反循环优化逻辑更新

生成时间：2026-04-24

## 目标

本次更新解决一个实际问题：如果优化 loop 只有少量机械策略，Codex 很容易在 `fma_update / launch_bounds / warp8/warp16` 附近反复搜索，得到噪声收益或等价源码，而不是推进到新的优化面。

新的每轮流程改成：

```text
profile / proxy-profile
-> 分析可采纳策略面
-> 汇总已注入、已尝试、已提交策略
-> 检索 markdown / skills / prompts / 知识库
-> 排除已用策略
-> 选择一个新策略
-> 打包 branch packet 给子 agent 实现
-> compile / correctness / benchmark / profile
```

## 已实现文件

- `agent/strategy_planner.py`
  - 新增 profile + doc retrieval + strategy memory 的主策略规划器。
- `agent/variation_worker.py`
  - 每个 attempt 开始前生成 `strategy_analysis.json`。
  - 不再直接用旧的单策略 `search_policy`，而是先做 profile-doc-strategy plan。
- `agent/package_branch_task.py`
  - branch packet 现在携带 `strategy_plan`、`used_strategy_ids`、`forbidden_strategy_ids`、检索到的 doc snippets。
- `agent/run_search_iteration.py`
  - 接收 `--strategy-plan-json`，把策略计划写入 iteration summary 和 hypothesis。
- `agent/subagent_codegen_runner.py`
  - 对 D02-D11 策略强制要求 provider 返回匹配的 transform 和完整 `source_replacement`。
- `agent/gdn_decode_candidate_lib.py`
  - 扩展支持 D02-D11 策略 ID。
  - 对需要完整源码的策略，禁止 deterministic regex fallback 静默降级。
- `agent/providers/common.py`
  - Codex prompt 明确要求遵循 `strategy_plan.selected_strategy`，不得重复 `used_strategy_ids` 中的高层策略。
- `skills/operator/gdn_agent_mutation_catalog.md`
  - 增加 anti-loop planning rule。

## 策略库

当前 GDN decode 策略库包含：

- `fma_launchbounds`
- `d02_k_last_thread_mapping`
- `d03_gva_reuse`
- `d04_smem_swizzle_state_tile`
- `d05_vectorized_state_rw`
- `d06_prefetch_double_buffer`
- `d07_persistent_decode_scheduler`
- `d08_warp_specialization`
- `d09_output_accum_fusion`
- `d10_batch_regime_specialization`
- `d11_register_pressure_control`

其中 D02-D11 都要求 Codex 生成完整 `source_replacement`，避免被降级成重复的小 regex transform。

## 去重来源

`strategy_planner.py` 会从以下来源收集已用策略：

- 初始化 `strategy_manifest.json` 的 `injected_strategies`
- `strategy_lock.json`
- `experiment_memory.jsonl`
- 当前 worker attempts
- lineage commits
- branch packet 内记录的 `strategy_plan`

这些策略会进入 `used_strategy_ids`，并在下一轮被作为 forbidden strategy 排除。

## 每轮产物

每个 attempt 会新增：

```text
attempt_xxx/strategy_analysis.json
```

里面包含：

- profile bottleneck 与 profile signals
- used / injected / attempted / committed strategy ids
- 每个候选策略的 score、doc query、doc snippets、blocked reason
- selected strategy 与 rationale

这个文件会被传给 `run_search_iteration.py`，然后进入 branch packet 和 Codex prompt。

## 预期行为

如果上一轮已经尝试过 `fma_launchbounds`，下一轮会倾向选择新的 DocPack 策略，例如：

- profile 显示 memory-bound + L2 命中低：优先 `d05_vectorized_state_rw` 或 `d03_gva_reuse`
- profile 显示 occupancy/eligible warps 弱：优先 `d11_register_pressure_control`
- 小 batch 退化：优先 `d07_persistent_decode_scheduler` 或 `d10_batch_regime_specialization`
- 已提交或已注入策略再次出现：直接标记 blocked，不交给子 agent 重复实现

## 下一步建议

在 4090 服务器上用 Codex provider 跑一轮短实验，检查 `strategy_analysis.json` 是否成功避开已用策略，并确认 Codex 对 D02-D11 返回完整 `source_replacement`。

## 验证状态

本地验证：

```text
py_compile: passed
planner smoke: selected d03_gva_reuse after blocking fma_launchbounds and d11_register_pressure_control
```

服务器验证：

```text
py_compile: passed
planner smoke with real profile/history:
  profile_signals = [low_l2_reuse, low_occupancy, memory_bound]
  selected_strategy = d03_gva_reuse
  selected_mutation_id = D03
  exhausted_all_new_strategies = false
```
