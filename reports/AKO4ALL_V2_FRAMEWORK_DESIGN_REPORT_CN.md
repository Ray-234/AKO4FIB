# AKO4ALL-v2 FlashInfer 算子优化框架设计报告

版本：v0.1  
目标机器：4090 当前验证，B200 后续主战场  
目标任务：FlashInfer-Bench / MLSys 挑战赛中的 GDN、DSA、Fused-MoE  
框架基座：AKO4ALL 思想 + 文档检索 + skill/prompt 注入 + 树状搜索 + 分智能体代码生成  

## 1. 目标

本框架的目标不是只跑一个自动调参脚本，而是把我们前面手工做 GDN 优化时形成的工作流固化下来：

1. 初始化阶段先把算子定义、官方合同、已知瓶颈、硬件文档、历史 skill 和 baseline code 统一读入。
2. 用线性迭代完成 debug 与策略注入，确保主智能体不是在空白状态下盲目搜索。
3. 注入完成后进入优化阶段，由主智能体做分支决策，再把候选策略打包给分智能体生成代码。
4. 所有候选回到主分支统一 correctness、benchmark、profile、计分估计和树状态更新。
5. 成功经验沉淀为新 skill，失败样例进入实验记忆，避免反复踩同一类坑。

一句话概括：

```text
初始化负责把智能体调到正确问题空间，优化负责在正确问题空间里做反馈驱动搜索。
```

## 2. 外部参考

当前设计参考了这些公开工程或文档：

- AKO4ALL: `https://github.com/TongmingLAIC/AKO4ALL`
- FlashInfer Bench Starter Kit: `https://github.com/flashinfer-ai/flashinfer-bench-starter-kit`
- FlashInfer Trace / 官方数据集: `https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace`
- PTX ISA 中文知识库: `https://github.com/FdyCN/PTX-ISA`
- NVIDIA 官方 PTX ISA: `https://docs.nvidia.com/cuda/parallel-thread-execution/index.html`
- KernelBench: `https://github.com/ScalingIntelligence/KernelBench`

其中 `ptx-isa` 被直接作为本地知识库使用；官方 NVIDIA 文档作为新架构语义的最终参考。

## 3. 总体架构

目录结构如下：

```text
ako4all_v2_framework/
  agent/
    retrieve_docs.py          # rg/grep 文档检索
    run_init.py               # 初始化任务、生成 strategy manifest
    verify_injection.py       # 检查策略是否真的进入代码
    package_branch_task.py    # 打包分支任务给子智能体
    run_framework_smoke.py    # 端到端 smoke 验证
  config/
    framework_config.json     # GPU、LLM、search、bench 配置
  docs/
    hardware/                 # ptx-isa-cn 等本地硬件知识库
    index/                    # docs manifest
  skills/
    operator/                 # GDN/DSA/MoE 算子策略
    hardware/                 # PTX/B200/NCU 经验
    debugging/                # correctness 与编译调试
    search/                   # 树状搜索与 branch packet
    flashinfer_bench/         # 比赛接口与计分约束
  prompts/
    system_main_init.md
    system_main_optimize.md
    system_subagent_codegen.md
    system_verifier.md
    system_doc_retriever.md
    system_ncu_analyst.md
    system_skill_curator.md
  tasks/
    <task>/
      init/                   # strategy_manifest / injection_plan / strategy_lock
      search/                 # tree / branch_packets / candidate records
  reports/
    *.md                      # 设计报告与 smoke 报告
```

运行时角色如下：

| 角色 | 输入 | 输出 | 是否写代码 |
| --- | --- | --- | --- |
| 主智能体 init | definition、baseline、skill、文档 | bottleneck model、strategy manifest、injection plan | 可以 |
| 策略验证器 | strategy manifest、源码 | marker 检查、合同检查 | 否 |
| 主智能体 optimize | tree、benchmark、profile、历史结果 | 分支选择、branch packet、keep/reject | 可以 |
| 文档检索器 | query | PTX/CUDA/skill 片段 | 否 |
| 分智能体 codegen | branch packet、代码示例、禁止项 | candidate patch / solution JSON | 是 |
| verifier/profiler | candidate | correctness、latency、score、NCU 摘要 | 否 |
| skill curator | 成功与失败实验 | 新 skill / 更新 prompt 建议 | 可选 |

## 4. 初始化阶段

初始化阶段是本次改造最重要的变化。原始自动搜索框架容易出现一个问题：模型还没有理解任务合同和硬件瓶颈，就开始生成大量候选代码。这样会浪费测试预算，也容易污染搜索树。

AKO4ALL-v2 把初始化显式拆成四步。

### 4.1 读取官方任务定义

`agent/run_init.py` 会从现有工程读取 FlashInfer-Bench definition，例如：

```text
/root/mlsys_flashinfer_challenge/smoke_dataset/definitions/gdn/gdn_decode_qk4_v8_d128_k_last.json
```

并抽取：

- op type
- tags
- axes
- 输入输出布局
- 目标 solution 名称

### 4.2 注入 skill 与硬件文档

初始化时默认注入：

- GDN decode: `gdn_decode_memory_bound.md`
- GDN prefill: `gdn_prefill_chunkwise.md`
- 硬件检索: `ptx_isa_retrieval.md`
- B200 profile: `b200_ncu_interpretation.md`
- correctness debug: `flashinfer_bench_correctness_debug.md`

这一步的目标不是让 prompt 变长，而是让主智能体形成稳定的“问题模型”。例如 GDN decode 应优先理解为 memory-bound state update，而不是盲目追 Tensor Core。

### 4.3 生成策略清单

初始化产物：

```text
tasks/<task>/init/strategy_manifest.json
tasks/<task>/init/injection_plan.md
tasks/<task>/init/strategy_lock.json
tasks/<task>/search/tree.json
```

`strategy_manifest.json` 会记录：

- root solution
- target GPU
- bottleneck model
- correctness constraints
- injected strategies
- forbidden strategies
- required skills

对 `gdn_decode_qk4_v8_d128_k_last`，当前 root 策略是：

```text
warp_row_mapping:
  one warp owns one K=128 state row
  expected markers: WARP_SIZE, ROWS_PER_BLOCK, warp_sum, lane, warp

flashinfer_bench_contract:
  preserve official DPS signature and output/new_state tensors
  expected markers: PYBIND11_MODULE, torch::Tensor output, torch::Tensor new_state
```

### 4.4 验证策略是否成功注入

`agent/verify_injection.py` 会读取候选 solution JSON，并检查源码 marker。

这一步很关键。没有这个环节，系统会出现“报告里说用了 warp-row mapping，但代码里其实没有”的假注入问题。当前检查不是最终形态，但已经能覆盖最基本的策略落地：

- CUDA extension 是否保留 `PYBIND11_MODULE`
- 是否保留 `void run(...)`
- 是否返回 `output` 与 `new_state`
- 是否出现对应策略 marker

后续可以把 marker 检查升级为 AST/regex/compile-level 检查。

## 5. 优化阶段

优化阶段采用主分支决策、分智能体生成、主分支统一评测的树状搜索。

### 5.1 搜索树

每个 task 有独立搜索树：

```text
tasks/<task>/search/tree.json
```

节点建议包含：

- node id
- parent id
- solution name
- 策略标签
- correctness 状态
- latency
- score estimate
- NCU 摘要
- keep/reject 原因

当前 smoke 版本先生成 root node 和 branch packet，后续可继续扩展成完整 beam search runner。

### 5.2 主智能体的职责

主智能体只做全局判断，不把所有分支代码生成都塞进一个上下文：

1. 读取搜索树和 benchmark 反馈。
2. 判断下一轮应该扩展哪类策略。
3. 用 `retrieve_docs.py` 检索 PTX/CUDA/skill 文档。
4. 用 `package_branch_task.py` 打包 branch packet。
5. 把 packet 分发给 GPT-5.4/Codex 子智能体生成候选代码。
6. 回收候选，统一跑 correctness 和 benchmark。
7. 更新搜索树和 skill 库。

### 5.3 分智能体的职责

分智能体只接收明确边界：

- 任务名
- parent variant
- hypothesis
- allowed files
- forbidden changes
- relevant skills
- doc snippets
- code examples
- eval commands
- success criteria

这样做的好处是：分智能体可以并行探索，但不会随意改变官方接口，也不会破坏其他分支。

### 5.4 分支选择策略

当前配置：

```json
{
  "initial_algorithm": "beam_search",
  "beam_width": 4,
  "max_depth": 5,
  "expand_per_node": 2
}
```

建议后续升级成 score-aware beam search：

```text
branch_value =
  normalized_score_gain
  - correctness_risk_penalty
  - compile_failure_penalty
  + novelty_bonus
  + doc_support_bonus
```

对于 GDN decode，优先扩展：

1. state layout / coalescing
2. vectorized load/store
3. warp-row mapping 微调
4. persistent kernel / launch overhead
5. mixed precision state storage

对于 GDN prefill，优先扩展：

1. recurrent baseline 稳定性
2. chunkwise recurrence
3. varlen scheduling
4. chunk 内矩阵化
5. 块间 state 传递压缩

## 6. 文档检索设计

文档检索脚本：

```text
agent/retrieve_docs.py
```

默认检索根：

```text
docs/hardware
skills
prompts
```

默认工具：

```text
rg -> grep fallback
```

示例：

```bash
python3 agent/retrieve_docs.py \
  --query "warp shuffle reduction memory coalesced" \
  --top-k 8
```

设计取舍：

- 先用 `rg` 做低成本强基线，不急着上复杂向量库。
- 搜索结果可以直接进入 branch packet，作为分智能体的引用上下文。
- 如果后续文档规模变大，可以增加 embedding index，但 grep/RAG 仍保留为可解释兜底。

## 7. FlashInfer-Bench 接入

当前框架假设外层工程为：

```text
/root/mlsys_flashinfer_challenge
```

其中包含：

```text
smoke_dataset/
  definitions/
  solutions/
```

以及我们之前写过的 GDN benchmark 脚本。

当前 smoke 使用：

```text
gdn_decode_qk4_v8_d128_k_last
root_solution = gdn_decode_cuda_warp8
```

后续需要补齐：

- `benchmark_candidate.py`: 接收任意 solution JSON，统一跑 correctness + latency。
- `score_candidate.py`: 本地近似官方计分。
- `profile_candidate.py`: 接入 Nsight Compute。
- `update_tree.py`: 把候选结果写回 `tree.json`。
- `curate_skill.py`: 从成功/失败样例生成新 skill。

## 8. 当前已生成的 skill 与 prompt

### Skills

```text
operator/gdn_decode_memory_bound.md
operator/gdn_decode_warp_row_mapping.md
operator/gdn_prefill_chunkwise.md
operator/gdn_state_precision_stability.md
hardware/ptx_isa_retrieval.md
hardware/b200_ncu_interpretation.md
debugging/shared_memory_reduction_race.md
debugging/flashinfer_bench_correctness_debug.md
search/beam_search_kernel_optimization.md
search/branch_packet_design.md
flashinfer_bench/solution_json_contract.md
flashinfer_bench/official_score_estimation.md
```

建议下一步补齐：

```text
operator/fused_moe_grouped_gemm.md
operator/fused_moe_persistent_schedule.md
operator/dsa_sparse_attention_layout.md
operator/dsa_prefill_decode_split.md
hardware/sm100_tensor_core_and_tma.md
hardware/memory_hierarchy_bank_conflict.md
debugging/numerical_drift_recurrent_kernel.md
debugging/cuda_extension_compile_failure.md
search/score_aware_branch_selection.md
search/experiment_memory.md
flashinfer_bench/gdn_task_contract.md
flashinfer_bench/moe_task_contract.md
flashinfer_bench/dsa_task_contract.md
```

### System Prompts

```text
system_main_init.md
system_main_optimize.md
system_subagent_codegen.md
system_verifier.md
system_doc_retriever.md
system_ncu_analyst.md
system_skill_curator.md
```

建议后续自定义时重点强化：

- 官方合同不可破坏项。
- 不同算子的瓶颈模型。
- B200/SM100 指标解释。
- branch packet 的输出格式。
- 成功经验沉淀为 skill 的标准。

## 9. 4090 Smoke 验证计划

框架同步到 4090 后执行：

```bash
cd /root/mlsys_flashinfer_challenge/ako4all_v2_framework
python3 agent/run_framework_smoke.py \
  --workspace /root/mlsys_flashinfer_challenge \
  --task gdn_decode_qk4_v8_d128_k_last
```

期望产物：

```text
reports/FRAMEWORK_SMOKE_REPORT.md
reports/FRAMEWORK_SMOKE_REPORT.json
reports/smoke_retrieve_docs.log
reports/smoke_run_init.log
reports/smoke_verify_injection.log
reports/smoke_package_branch_task.log
tasks/gdn_decode_qk4_v8_d128_k_last/init/strategy_manifest.json
tasks/gdn_decode_qk4_v8_d128_k_last/init/injection_plan.md
tasks/gdn_decode_qk4_v8_d128_k_last/search/tree.json
tasks/gdn_decode_qk4_v8_d128_k_last/search/branch_packets/*.json
tasks/gdn_decode_qk4_v8_d128_k_last/search/branch_packets/*.md
```

通过标准：

- 文档检索成功返回结果。
- 初始化成功生成 strategy manifest。
- 策略注入验证通过。
- branch packet 成功生成。

## 10. 4090 Smoke 验证结果

已在 4090 服务器完成一次端到端 smoke：

```text
server path:
  /root/mlsys_flashinfer_challenge/ako4all_v2_framework

command:
  python3 agent/run_framework_smoke.py \
    --workspace /root/mlsys_flashinfer_challenge \
    --task gdn_decode_qk4_v8_d128_k_last

result:
  passed = true
```

实际通过的步骤：

| step | result | 产物 |
| --- | --- | --- |
| `retrieve_docs` | rc=0 | `reports/smoke_retrieve_docs.log` |
| `run_init` | rc=0 | `tasks/gdn_decode_qk4_v8_d128_k_last/init/strategy_manifest.json` |
| `verify_injection` | rc=0 | `reports/smoke_verify_injection.log` |
| `package_branch_task` | rc=0 | `tasks/gdn_decode_qk4_v8_d128_k_last/search/branch_packets/branch_20260423_185951.json` |

关键验证结果：

```text
task = gdn_decode_qk4_v8_d128_k_last
root_solution = gdn_decode_cuda_warp8
bottleneck = memory_bound_state_traffic
target_gpu = B200 / sm_100a
strategy_injection = passed
branch_packet = generated
```

策略注入验证中，`warp_row_mapping` 的 marker 全部命中：

```text
WARP_SIZE
ROWS_PER_BLOCK
warp_sum
lane
warp
```

FlashInfer-Bench 合同检查也通过：

```text
PYBIND11_MODULE
void run(...)
torch::Tensor output
torch::Tensor new_state
```

文档检索已命中 `ptx-isa-cn/README.md`，说明 PTX ISA 知识库已经进入 `retrieve_docs.py` 的检索范围。

## 11. 后续路线

短期：

1. 把 GDN decode/prefill 的 benchmark 脚本接进统一 candidate runner。
2. 为 DSA 和 fused-MoE 增加 task contract 与 root solution 映射。
3. 增加 tree update、候选归档和失败去重。
4. 增加 NCU profile 摘要解析。

中期：

1. 接入 GPT-5.4 API 作为子智能体代码生成后端。
2. 支持并行分支生成，主分支统一 compile/test/benchmark。
3. 将 score-aware beam search 与官方计分近似结合。
4. 把 successful patch 自动总结成 skill。

B200 迁移时：

1. 更新 CUDA/NVCC/arch flag，例如 `sm_100a`。
2. 用官方 B200 workload 重跑 root baseline。
3. 用 NCU 校准 GDN decode 是否仍是 bandwidth-bound。
4. 优先验证 state layout、coalescing、低精度 state 和 chunkwise prefill。

## 12. 当前结论

AKO4ALL-v2 的核心改造已经落成一个可执行骨架：

- 有显式初始化阶段。
- 有策略注入产物。
- 有源码 marker 级验证。
- 有本地 PTX/skill/prompt 检索。
- 有 branch packet 打包。
- 有 smoke test 串联完整流程。

这不是最终自动优化系统，但已经具备“把我们之前做 GDN 优化的经验搬到 B200 并可复刻”的框架地基。下一步的主要工程量，是把候选代码生成、统一 benchmark、搜索树更新和 skill 自动沉淀补成闭环。
