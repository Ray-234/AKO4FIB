# Skill Inventory

这些 skill 是 AKO4ALL-v2 的可编辑经验库。当前版本按 operator、hardware、debugging、search、FlashInfer-Bench 五类组织。

## Operator Skills

- `operator/gdn_decode_memory_bound.md`: GDN decode 的状态读写带宽模型。
- `operator/gdn_decode_warp_row_mapping.md`: decode 中 one-warp-per-state-row 的实现与验证要点。
- `operator/gdn_prefill_chunkwise.md`: prefill 从 recurrent baseline 走向 chunkwise recurrence 的路线。
- `operator/gdn_state_precision_stability.md`: k normalize、gate 范围、低精度 state 与高精度累积。

建议补充：

- `operator/fused_moe_grouped_gemm.md`: grouped GEMM、expert routing、top-k gather/scatter、per-token scale。
- `operator/fused_moe_persistent_schedule.md`: persistent CTA、expert load balance、small batch latency。
- `operator/dsa_sparse_attention_layout.md`: DSA 稀疏索引、block map、packed KV 与 coalescing。
- `operator/dsa_prefill_decode_split.md`: DSA prefill/decode 的不同瓶颈。

## Hardware Skills

- `hardware/ptx_isa_retrieval.md`: 本地 PTX ISA 文档检索流程。
- `hardware/b200_ncu_interpretation.md`: B200/SM100 上常见 NCU 指标解释。

## Workflow Skills

- `workflow/init_base_strategy_injection.md`: 初始化阶段的基础策略注入流程。
- `workflow/ncu_guided_micro_tuning.md`: 使用 benchmark 与 NCU/proxy-profile 做窄面微调。
- `workflow/ncu_profiling_failure_playbook.md`: NCU profiling 失败时的分类、降级证据链和替代策略查询流程。
- `workflow/b200_long_run_optimization.md`: 迁移到 B200/SM100 做长时间优化时的环境探测、调度、证据优先级和 commit gate。

建议补充：

- `hardware/sm100_tensor_core_and_tma.md`: SM100 Tensor Core、TMA、async pipeline 与适用条件。
- `hardware/memory_hierarchy_bank_conflict.md`: HBM/L2/SMEM/register 的瓶颈判断与 bank conflict 处理。

## Debugging Skills

- `debugging/shared_memory_reduction_race.md`: shared memory reduction race 与 warp-level reduction 问题。
- `debugging/flashinfer_bench_correctness_debug.md`: FlashInfer-Bench correctness failure 排查。

建议补充：

- `debugging/numerical_drift_recurrent_kernel.md`: recurrent kernel 长序列误差增长与定位。
- `debugging/cuda_extension_compile_failure.md`: torch extension / NVCC / arch flag 编译错误。

## Search Skills

- `search/beam_search_kernel_optimization.md`: 主智能体 beam/tree search 逻辑。
- `search/branch_packet_design.md`: 给分智能体的任务包格式。
- `search/multi_strategy_explorer.md`: 多路策略/策略杂交候选的 benchmark、复测、排序和 search-tree 记账流程。

建议补充：

- `search/score_aware_branch_selection.md`: 按官方分数、p50/p90 latency、correctness risk 选分支。
- `search/experiment_memory.md`: 失败样例去重、回滚点、策略效果记账。

## FlashInfer-Bench Skills

- `flashinfer_bench/solution_json_contract.md`: solution JSON 和 DPS 函数签名约束。
- `flashinfer_bench/official_score_estimation.md`: 计分估计和本地近似。

建议补充：

- `flashinfer_bench/gdn_task_contract.md`: GDN decode/prefill 的输入输出、layout、状态语义。
- `flashinfer_bench/moe_task_contract.md`: fused-MoE 任务定义、shape、dtype、专家路由。
- `flashinfer_bench/dsa_task_contract.md`: DSA 任务定义、稀疏结构、prefill/decode 合同。
