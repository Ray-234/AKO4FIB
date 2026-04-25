# AKO4ALL-v2 闭环 MVP 实装报告

## 本次实装内容

本次没有试图一次性补完理想化的大系统，而是在已有初始化脚本、注入验证脚本、分支打包脚本和短实验脚本的基础上，补出一个可以直接运行的闭环 MVP：

- 初始化阶段继续复用 `agent/run_init.py`，生成 `strategy_manifest.json`、`injection_plan.md`、`strategy_lock.json` 与 `tasks/<task>/search/tree.json`。
- 注入验证继续复用 `agent/verify_injection.py`，在单轮搜索里分别验证 baseline 与 candidate 的策略 marker。
- 新增 `agent/gdn_decode_candidate_lib.py`，把已有 deterministic transform 归一到一个可复用库里，当前支持 `fma_launchbounds`。
- 新增 `agent/benchmark_gdn_decode_candidate.py`，统一完成 baseline/candidate 的编译、correctness 和短 benchmark，并输出结构化 JSON。
- 新增 `agent/update_search_tree.py`，把候选结果写回 `tasks/<task>/search/tree.json`，同时 append `experiment_memory.jsonl`。
- 新增 `agent/run_search_iteration.py`，用一条命令串起 init 检查、branch packet 生成、candidate 生成、benchmark、tree update 与中文报告输出。
- 小幅补充 `agent/package_branch_task.py`，让 branch packet 显式包含 `strategy`、`skills`、`eval_command` 这些闭环 MVP 必需字段，同时保留原有字段兼容性。

## 如何运行

推荐直接使用工程内虚拟环境：

```bash
cd /root/mlsys_flashinfer_challenge
.venv/bin/python3 ako4all_v2_framework/agent/run_search_iteration.py \
  --workspace /root/mlsys_flashinfer_challenge \
  --task gdn_decode_qk4_v8_d128_k_last \
  --strategy fma_launchbounds \
  --baseline-solution gdn_decode_cuda_warp8 \
  --batch-sizes 1,8,32 \
  --warmup 3 \
  --iters 30
```

如果初始化产物已经存在，脚本会复用，不会主动清空历史目录。若任一步骤失败，也会尽量保留：

- `benchmark_result.json`
- `candidate_meta.json`
- `baseline_verify.json`
- `candidate_verify.json`
- `iteration_summary.json`
- `SEARCH_ITERATION_REPORT_CN.md`
- 各步骤日志 `logs/*.log`

## 目录产物

单轮运行完成后，核心产物会落到两个位置：

1. 搜索状态目录

```text
ako4all_v2_framework/tasks/<task>/search/
  tree.json
  experiment_memory.jsonl
  branch_packets/*.json
  branch_packets/*.md
```

2. 报告目录

```text
ako4all_v2_framework/reports/search_iteration_<task>_<strategy>_<...>/
  SEARCH_ITERATION_REPORT_CN.md
  benchmark_result.json
  candidate_meta.json
  baseline_verify.json
  candidate_verify.json
  iteration_summary.json
  logs/*.log
```

此外，candidate solution JSON 会写到：

```text
/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/cuda_gdn/
```

## 当前限制

- 当前 candidate generator 仍然是“子智能体输出”的本地 deterministic 替身，不会真正并发启动多个 Codex 子进程。
- 当前只实装 `fma_launchbounds`，便于先验证 branch packet -> candidate -> benchmark -> tree update 这条闭环链路。
- benchmark 采用短 warmup/iters 和本地随机输入，目的是确保闭环可运行，而不是替代完整比赛评测。
- search tree 目前是 append-only MVP，记录节点、决策与实验记忆，但尚未实装 beam scheduling、value function、自动回溯与并发分支扩展。

## 下一步如何接入真正多 Codex 子智能体/树状搜索

后续可以沿着现有接口直接升级，而不需要推翻这次 MVP：

1. 保持 `package_branch_task.py` 输出格式不变，把 `gdn_decode_candidate_lib.py` 替换成真正的子智能体 codegen 层。
2. 在 `run_search_iteration.py` 外层加一个 scheduler，读取 `tree.json` 和 `experiment_memory.jsonl`，决定下一批要展开的 node 与 strategy。
3. 每个 branch packet 对应一个独立子智能体工作目录或 patch 产物，主分支统一回收并调用 `benchmark_gdn_decode_candidate.py`。
4. 根据 `update_search_tree.py` 已写入的结构化记录，逐步加上 beam width、depth limit、去重、失败类型聚类和 skill 沉淀。
