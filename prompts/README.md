# System Prompt Inventory

这些 prompt 是 AKO4ALL-v2 的可编辑控制面。当前版本先用手写 prompt 占位，后续可以把比赛经验、B200 NCU 结论、失败样例继续注入。

| 文件 | 角色 | 主要职责 | 后续建议 |
| --- | --- | --- | --- |
| `system_main_init.md` | 主智能体初始化 | 读取任务定义、skill、文档与基线代码，形成瓶颈模型和策略注入计划 | 加入更多算子专用 checklist，例如 DSA 的稀疏索引布局与 fused-MoE 的 grouped GEMM |
| `system_main_optimize.md` | 主智能体优化 | 做树状搜索分支选择、打包任务、接收候选并统一评测 | 增加 UCB/beam search 选择公式与早停规则 |
| `system_subagent_codegen.md` | 分智能体代码生成 | 按 branch packet 生成局部 CUDA/CUTLASS 修改 | 加入更严格的文件边界、禁止修改项、输出 diff 格式 |
| `system_verifier.md` | 验证器 | 检查 correctness、合同、benchmark 与策略注入 | 加入官方计分脚本解析和异常归因模板 |
| `system_doc_retriever.md` | 文档检索器 | 使用 `rg`/grep 查询 PTX/CUDA/本地经验库 | 加入 query expansion 和引用片段去重 |
| `system_ncu_analyst.md` | 性能分析器 | 解释 Nsight Compute 指标，生成下一轮优化建议 | 加入 B200/SM100 指标阈值与 workload-specific 解释 |
| `system_skill_curator.md` | skill 管理器 | 从成功/失败实验中沉淀新 skill | 加入 skill 质量门槛和版本化规范 |
| `system_variation_worker.md` | AVO 变异执行器 | 在受限边界内多轮 edit/test/repair，只提交真正改进的候选 | 保持 bounded autonomy，禁止越界写入 |
| `system_strategy_supervisor.md` | AVO 监督器 | 检测停滞后回看 trajectory，给出 redirect 或有限 branching | 结合 profile / lineage / attempts 给出方向 |
| `system_lineage_summarizer.md` | 主线总结器 | 压缩 lineage 历史，为下一轮 worker 提供高信号上下文 | 应输出稳定 JSON schema |
| `system_attempt_critic.md` | 失败批评器 | 对 compile/correctness/benchmark 失败做结构化归因 | 与 skill curator 联动生成 lesson |
| `system_task_contract_auditor.md` | 合同审计器 | 审计 candidate 是否越过 task contract、dtype、layout、DPS 边界 | 应输出硬性 veto 与可修复项 |
| `system_profile_to_hypothesis.md` | profile 假设生成器 | 把 benchmark/NCU/profile 结果压成 1-3 个窄假设 | 要与 lineage 和记忆库联合使用 |
| `system_branch_packet_builder.md` | 分支包构造器 | 结合 docs、skills、lineage 构造高质量 branch packet | 应给出允许改动面与 kill condition |
| `system_doc_chunk_ranker.md` | 文档片段排序器 | 对检索到的 docs/skills/prompts 片段做排序和去重 | 优先官方语义与本地实战经验的互补组合 |

建议改 prompt 时遵守四条规则：

1. 先写不可破坏的约束，例如官方函数签名、dtype、layout、DPS 语义。
2. 再写要注入的优化策略，例如 warp-row mapping、chunkwise recurrence、state precision。
3. 对 AVO worker / supervisor 类 prompt，必须明确输入状态、允许读写边界、commit 条件和 no-commit 条件。
4. 最后写可观测验证项，例如源码 marker、benchmark 命令、NCU 指标和正确性阈值。

当前推荐的双工作流 prompt 组合：

1. 初始化基座：
   - `system_main_init.md`
   - `system_task_contract_auditor.md`
   - `system_doc_chunk_ranker.md`
2. 基于 NCU 的微调优化：
   - `system_main_optimize.md`
   - `system_profile_to_hypothesis.md`
   - `system_branch_packet_builder.md`
