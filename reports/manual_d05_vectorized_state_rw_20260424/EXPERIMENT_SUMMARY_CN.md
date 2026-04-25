# GDN Decode D05 实验复盘

时间：2026-04-24

任务：`gdn_decode_qk4_v8_d128_k_last`

当前 incumbent：

- `commit_0006`
- `gdn_decode_codex_20260424_184701_fma_launchbounds_balance`
- `geomean_speedup = 1.011806662860114`

## 选定策略

- `D05_vectorized_state_rw`
- 目标：保留 `warp8` / k-last / destination-passing 语义不变，只改 state `float4` load/store 与 contiguous-K vec4 mapping。

## 实施轨迹

1. `gdn_decode_codex_20260424_203442_d05_vectorized_state_rw`
   - 首版 D05：每个 lane 处理 4 个连续 K，`state/new_state` 用 `float4` 读写，保留 scalar fallback。
   - 结果：`state` 通过容差，但 `output_max_abs = 0.001953125`，未过 correctness。
   - 性能：`batch1=1.072x`, `batch8=0.979x`, `batch32=1.055x`, `geomean=1.0347x`
   - 结论：指令面有潜力，但数值上出现 1 个 bf16 台阶差。

2. `gdn_decode_codex_20260424_204421_d05_vectorized_state_rw_fix1`
   - 尝试把 output reduction 顺序向 incumbent 对齐。
   - 结果：把 `__shfl_sync` 放进了按 lane 分歧的 `switch`，导致 warp 内未定义行为。
   - 表现：`output_max_abs = 86.5`，性能也大幅退化。
   - 结论：该版为无效修复。

3. `gdn_decode_codex_20260424_204421_d05_vectorized_state_rw_fix2`
   - 修复 divergent shuffle，改为先统一 shuffle 再按 component 选值。
   - 结果：回到稳定运行，但仍然 `output_max_abs = 0.001953125`，未过 correctness。
   - 性能：`batch1=0.895x`, `batch8=1.000x`, `batch32=0.798x`, `geomean=0.8941x`
   - 结论：为追求数值对齐加入的 shuffle 开销已经吞掉 D05 收益。

4. `gdn_decode_codex_20260424_204421_d05_vectorized_state_rw_fix3`
   - 进一步把 `old_v` reduction 也按 incumbent 顺序重构。
   - 结果：`state` 仍在容差内，但 batch=8 继续残留 `output_max_abs = 0.001953125`。
   - 性能：`batch1=0.949x`, `batch8=0.998x`, `batch32=0.595x`, `geomean=0.8259x`
   - 结论：D05 在当前实现形态下既未消掉 correctness 尾差，也明显损伤大 batch。

## 失败归因

- 纯 D05 首版说明 `float4` state IO 本身可能减少了 state 指令数，但没有在当前 benchmark tolerance 下稳定保持 output 数值一致。
- 为了贴近 incumbent 的 reduction 顺序，引入的 warp shuffle 重构会显著增加额外指令和跨 lane 通信，导致 batch32 明显退化。
- 当前 profile 是 memory-bound，但 D05 只改 state 指令形态、不改总 bytes；一旦为 correctness 加入更多 shuffle，收益很容易被抵消。

## 结论

- 本轮不建议 commit。
- 不更新 lineage。
- 推荐停止继续在当前 D05 线做微调。

## 下一步建议

优先切到 `D03_gva_reuse`：

- 该任务 `num_v_heads=8`, `num_q_heads=4`，天然存在 2-way GVA group。
- 可以把同组 v-head 的 q/k 加载和部分 gate-independent 计算做共享，减少重复 q/k traffic，而不必像 D05 那样深度改写 reduction 数值路径。
- 相比 D05，D03 更可能在保持 updated-state/output 语义不变的前提下拿到稳定收益。

次优先级：

- `D10_batch_regime_specialization`
- 如果后续确认 batch1/8/32 的最优 mapping 不同，可做 small/medium/large batch 分支，但前提是先有一个 correctness 稳定的新主策略。
