# GDN Decode D03 实验复盘

时间：2026-04-24

任务：`gdn_decode_qk4_v8_d128_k_last`

当前 incumbent：

- `commit_0006`
- `gdn_decode_codex_20260424_184701_fma_launchbounds_balance`
- `geomean_speedup = 1.011806662860114`

## 选定策略

- `D03_gva_reuse`
- 目标：利用 `qk4 / v8` 的 2-way GVA 分组，让同组两个 value head 复用同一份 q/k 读取和 gate-independent 工作。

## 实施轨迹

1. `gdn_decode_codex_20260424_210634_d03_gva_reuse_pair_tile`
   - 设计：一个 CTA 处理一个 q/k group 的 8-row tile，并在 block 内顺序处理该组下的两个 v-head。
   - 结果：correctness 全通过。
   - 性能：
     - batch1: `0.014104 -> 0.013875 ms`, `1.016x`
     - batch8: `0.012082 -> 0.012083 ms`, `1.000x`
     - batch32: `0.012568 -> 0.013580 ms`, `0.925x`
     - geomean: `0.9798x`
   - 结论：q/k 复用成立，但单 CTA 串行做两个 v-head，导致大 batch 下 block 粒度过粗。

2. `gdn_decode_codex_20260424_211025_d03_gva_reuse_pair_tile_fix1`
   - 设计：同组两个 v-head 改为 block 内并行处理，每个 head 4 rows/CTA，减少单 block 串行工作量。
   - 结果：correctness 继续全通过。
   - 性能：
     - batch1: `0.012033 -> 0.012186 ms`, `0.987x`
     - batch8: `0.013810 -> 0.012698 ms`, `1.088x`
     - batch32: `0.012173 -> 0.013184 ms`, `0.923x`
     - geomean: `0.9972x`
   - 结论：batch8 有明显提升，但 batch32 仍然回归，说明 D03 只靠 block 内 q/k 复用，还不足以压过大 batch 下 state read-modify-write 主成本。

## 失败归因

- D03 两版都保持了 `output/new_state` 语义和数值正确性，这说明 q/k 分组映射本身是对的。
- 但 profile 已经指出该任务主要是 state memory-bound；D03 减少的是重复 q/k traffic 和重复 gate 计算，而不是 state 主路径 bytes。
- 当 batch 变大时，state read/write 仍然占主导，D03 节省的 q/k 流量不足以抵消新的 CTA 调度/共享内存/分工开销。

## 结论

- 本轮不建议 commit。
- 不更新 lineage。
- D03 作为独立策略在当前 incumbent 基线上没有达到 acceptance，但它已经证明 correctness 稳定，可作为后续组合策略的一部分。

## 下一步建议

优先尝试 `D10_batch_regime_specialization`：

- D03 的现象很典型：batch8 受益、batch32 回归，说明不同 batch regime 的最佳 mapping 确实不同。
- 可以保留 incumbent 作为 large-batch 路径，仅在 small/medium batch 启用更激进的 grouped-head reuse or lighter CTA schedule。

次优先级：

- `D11_register_pressure_control`
- 如果做 batch-regime specialization，可同时针对 small-batch 路径降低 live values / rows-per-CTA，避免为 large-batch 优化的 mapping 反伤低批次。
