# AKO4ALL-v2 Framework for FlashInfer-Bench Kernel Optimization

这是一个面向 FlashInfer-Bench / B200 / GDN 的 AKO4ALL 改造骨架。

核心思想：

```text
初始化阶段：
  skill + prompt + docs 深度推理
  -> 代码策略注入
  -> 线性 debug
  -> 策略注入验证
  -> 生成 strategy-locked root node

优化阶段：
  主智能体做分支决策
  -> 检索 docs/skills/db
  -> 打包 branch packet
  -> 分智能体生成 candidate patch
  -> 主分支统一 correctness/benchmark/NCU
  -> keep/reject/expand
```

## 目录

```text
agent/              可运行脚本：文档检索、初始化、策略验证、branch packet、smoke
config/             框架配置
docs/hardware/      本地硬件文档库，ptx-isa-cn 放在这里
docs/index/         文档 manifest
skills/             可编辑 skill 库
prompts/            可编辑 system prompt 库
tasks/              每个 operator/task 的 strategy、tree、branch packet
reports/            框架设计报告和 smoke 验证报告
```

## 最小验证

```bash
cd /root/mlsys_flashinfer_challenge/ako4all_v2_framework
python3 agent/run_framework_smoke.py \
  --workspace /root/mlsys_flashinfer_challenge \
  --task gdn_decode_qk4_v8_d128_k_last
```

验证内容：

- `rg` 文档检索是否可用。
- 是否能读取 GDN definition / solution JSON。
- 是否能生成 `strategy_manifest.json`。
- 是否能验证 warp-row 策略已注入。
- 是否能生成 branch packet。

## 需要人工后续编辑的文件

Skills：

```text
skills/operator/*.md
skills/hardware/*.md
skills/debugging/*.md
skills/search/*.md
skills/flashinfer_bench/*.md
```

System prompts：

```text
prompts/system_main_init.md
prompts/system_main_optimize.md
prompts/system_subagent_codegen.md
prompts/system_verifier.md
prompts/system_doc_retriever.md
prompts/system_ncu_analyst.md
prompts/system_skill_curator.md
```

## 知识库来源

PTX ISA 中文知识库建议使用：

```text
https://github.com/FdyCN/PTX-ISA
```

注意：它适合本地 `rg` 检索和快速理解；涉及 B200/SM100 最新特性时，应以 NVIDIA 官方 PTX ISA 文档为准：

```text
https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
```
