# D11 register pressure control 实验记录

## 目标

- task: `gdn_decode_qk4_v8_d128_k_last`
- parent incumbent: `commit_0007 / gdn_decode_codex_20260424_232214_d10_batch_regime_w16_w4`
- 新策略: `D11_register_pressure_control`

## 尝试 1: launch_bounds register control

- candidate: `gdn_decode_codex_20260424_233045_d11_launchbounds_regctl`
- JSON: `/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/cuda_gdn/gdn_decode_codex_20260424_233045_d11_launchbounds_regctl.json`
- 做法: 在 D10 模板 kernel 上添加 `__launch_bounds__(ROWS_PER_BLOCK * WARP_SIZE, 1)`，尝试约束寄存器/occupancy tradeoff。

| batch | baseline_ms | candidate_ms | speedup |
| ---: | ---: | ---: | ---: |
| 1 | 0.012030 | 0.012211 | 0.985128 |
| 8 | 0.012019 | 0.012403 | 0.969040 |
| 32 | 0.012086 | 0.013838 | 0.873396 |

- compile_ok: `true`
- correctness_ok: `true`
- max_output_abs: `0.0`
- max_state_abs: `0.0`
- geomean_speedup: `0.9411999820597335`
- decision: `reject`

## 尝试 2: register array trim

- candidate: `gdn_decode_codex_20260424_233418_d11_regarray_trim`
- JSON: `/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/cuda_gdn/gdn_decode_codex_20260424_233418_d11_regarray_trim.json`
- 做法: 去掉 `k_vals/q_vals` register arrays，只保留 `old_states[4]`，在 update/output path 重载 `q/k`，尝试降低寄存器压力。

| batch | baseline_ms | candidate_ms | speedup |
| ---: | ---: | ---: | ---: |
| 1 | 0.011981 | 0.014467 | 0.828158 |
| 8 | 0.012030 | 0.012813 | 0.938874 |
| 32 | 0.013043 | 0.013246 | 0.984690 |

- compile_ok: `true`
- correctness_ok: `true`
- max_output_abs: `3.0517578125e-05`
- max_state_abs: `7.62939453125e-06`
- geomean_speedup: `0.9148290889470494`
- decision: `reject`

## Disasm 归因

Disasm 产物在 `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/d11_manual_20260424_disasm/`。

相对 D10 baseline，两个 D11 候选的简单 PTX/SASS 计数摘要均未显示新增或减少的主要指令信号:

- `ld_global delta = 0`
- `st_global delta = 0`
- `shfl delta = 0`
- `bar_sync delta = 0`
- `ld/st local delta = 0`
- `signals = []`

这说明本轮 D11 变体没有形成可见的指令级优势。`regarray_trim` 源码层面的寄存器数组裁剪很可能被编译器重排/优化后没有产生预期的 register-pressure 改善，同时增加了调度不稳定性。

## 结论

不建议 commit，不更新 lineage。当前 incumbent 仍为 `commit_0007 / gdn_decode_codex_20260424_232214_d10_batch_regime_w16_w4`。

下一步最值得尝试的是 `D10 + D03 gated hybrid`: 保留 D10 batch dispatch，把 D03 pair-tile reuse 只接到 batch 8 的 small/medium regime，batch 1/32 继续走当前 D10 路径。原因是历史 D03 在 batch8 有明确收益，但 batch32 回归；D10 的分发框架已经提供了隔离这种回归的入口。
