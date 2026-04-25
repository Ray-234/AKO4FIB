# GDN DocPack 集成与策略扩展报告

生成时间：2026-04-24

## 目标

本次改造把用户提供的 GDN Agent Init DocPack 纳入 AKO4ALL-v2 框架，使服务器端 Codex + gpt-5.4 xhigh 在优化 `gdn_decode_qk4_v8_d128_k_last` 时，不只重复已有 `fma_update / launch_bounds / fast_exp` 小变换，而能读取更完整的 GDN 任务契约、瓶颈分析和 DocPack 变异目录。

## 已写入的资料

- `docs/operators/gdn/gdn_agent_init_docpack.md`
  - 完整保存附件内容，作为 GDN decode/prefill/MTP 的任务契约、瓶颈分析、变异目录和 agent prompt 参考。
- `skills/operator/gdn_agent_mutation_catalog.md`
  - 提炼成 Codex 每轮搜索必须读取的操作技能，覆盖 decode 优先级、稳定性护栏和 prefill 后续路线。
- `docs/index/docs_manifest.json`
  - 增加 `gdn_agent_init_docpack` 索引项，便于文档检索模块命中。

## 框架改造

### 1. Provider Prompt 注入

`agent/providers/common.py` 已将以下资料注入 Codex prompt：

- 初始化策略注入 skill；
- NCU 微调 skill；
- GDN memory-bound / warp-row mapping skill；
- 新增 GDN mutation catalog；
- GDN task contract；
- GDN B200 playbook；
- 用户提供的完整 GDN DocPack。

Prompt 现在要求每个候选分支写出：

```text
Observation -> Bottleneck hypothesis -> Evidence -> Mutation -> Expected metrics -> Risks -> Validation plan
```

并要求尽量标注 DocPack 的 Dxx/Sxx 策略编号。

### 2. 完整源码生成通道

原框架只能让 provider 返回三个机械变换：

- `fma_update`
- `launch_bounds`
- `fast_exp`

这会限制 D04 SMEM swizzle、D05 vectorized state IO、D07 persistent scheduler、D08 warp specialization 等较大策略的落地。本次新增了 `source_replacement` 通道：

- 如果使用 `fma_update / launch_bounds / fast_exp`，可以继续只返回 transform；
- 如果使用 D02-D11 DocPack 变异，Codex 可以返回完整 CUDA/C++ source；
- 框架会把完整 source 写回 candidate solution JSON，再走原有 compile、correctness、benchmark、commit 流程。

### 3. 可选 DocPack Transform 标签

新增可识别策略标签：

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

这些标签本身不是简单 regex rewrite；使用时需要配合 `source_replacement`。

### 4. 评测接受策略加固

`agent/benchmark_gdn_decode_candidate.py` 现在支持：

- `--repeats`：每个 batch 多次运行，取中位数；
- `--min-accept-speedup`：默认 scheduler 使用 `1.005`；
- `--min-batch-speedup`：默认 scheduler 使用 `0.99`，避免只优化某个 batch 而严重伤害另一个 batch。

`agent/variation_worker.py` 增加 lineage source 去重：

- 若候选源码与已有 lineage commit 等价，则即使 benchmark 有噪声收益也拒绝；
- 这用于抑制之前 warp8/warp16/fma/launch_bounds 之间的等价振荡。

## 推荐下一轮搜索策略

优先让 Codex 生成完整 source 的候选，而不是只做机械 transform：

1. D11 register pressure control：调整 `ROWS_PER_BLOCK`、launch bounds、局部数组和活跃 warp 数，先压寄存器/occupancy 问题。
2. D09 output accumulation fusion：确认输出只从 updated state 累积，避免额外 state 读取。
3. D05 vectorized state load/store：只在对齐可证明时尝试，失败时保留 scalar fallback。
4. D03 GVA reuse：探索同组 q/k 在多个 value head 上的复用，注意跨 head 协作成本不能超过节省的 load。
5. D04 SMEM swizzle：只有在 profile 指向 shared-memory staging 有收益时再上，4090 上先做 correctness/latency 验证，B200 上再看 TMA/SMEM 细调。

## 服务器同步状态

已同步到：

```text
/root/mlsys_flashinfer_challenge/ako4all_v2_framework
```

远端已通过：

```text
python3 -m py_compile agent/benchmark_gdn_decode_candidate.py agent/run_search_iteration.py agent/variation_worker.py agent/run_search_scheduler.py agent/providers/common.py
python3 -m json.tool docs/index/docs_manifest.json
```

同步后又补充验证：

```text
python3 -m py_compile agent/providers/common.py agent/providers/gpt54_runner.py agent/gdn_decode_candidate_lib.py agent/benchmark_gdn_decode_candidate.py agent/run_search_iteration.py agent/variation_worker.py agent/run_search_scheduler.py
source_replacement smoke test: passed
```

后续推荐用服务器端 Codex 运行一轮小规模 smoke：

```bash
python3 agent/run_search_scheduler.py \
  --framework-root /root/mlsys_flashinfer_challenge/ako4all_v2_framework \
  --workspace /root/mlsys_flashinfer_challenge \
  --task gdn_decode_qk4_v8_d128_k_last \
  --rounds 1 \
  --worker-max-attempts 2 \
  --profile-every 1 \
  --batch-sizes 1,8,32 \
  --warmup 3 \
  --iters 40 \
  --benchmark-repeats 2 \
  --min-accept-speedup 1.005 \
  --min-batch-speedup 0.99 \
  --generator codex \
  --fallback-generator deterministic
```
