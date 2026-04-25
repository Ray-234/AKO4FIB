# D10 + D03 gated hybrid 实验记录

## 目标

- task: `gdn_decode_qk4_v8_d128_k_last`
- parent incumbent: `commit_0007 / gdn_decode_codex_20260424_232214_d10_batch_regime_w16_w4`
- 策略: `D10 + D03_gva_reuse gated hybrid`

目标是在 D10 batch dispatch 基础上，只对 batch8 接入 grouped-value / pair-head 路径，避免 D03 原先 batch32 回归。

## 尝试 1: D03 shared q/k staging gated at B==8

- candidate: `gdn_decode_codex_20260424_234210_d10_d03_gated_b8`
- JSON: `/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/cuda_gdn/gdn_decode_codex_20260424_234210_d10_d03_gated_b8.json`
- 做法: `B==8` dispatch 到 D03 pair-tile shared q/k kernel，`B==1` 和 `B==32` 保留 D10 路径。

| batch | baseline_ms | candidate_ms | speedup |
| ---: | ---: | ---: | ---: |
| 1 | 0.012708 | 0.011841 | 1.073238 |
| 8 | 0.012774 | 0.013208 | 0.967201 |
| 32 | 0.012060 | 0.011917 | 1.011983 |

- compile_ok: `true`
- correctness_ok: `true`
- max_output_abs: `3.0517578125e-05`
- max_state_abs: `3.814697265625e-06`
- geomean_speedup: `1.0165498442191996`
- decision: `reject`
- reason: batch8 低于 `0.99x`

## 尝试 2: no-smem pair-direct gated at B==8

- candidate: `gdn_decode_codex_20260424_235005_d10_d03_pair_direct_b8`
- JSON: `/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/cuda_gdn/gdn_decode_codex_20260424_235005_d10_d03_pair_direct_b8.json`
- 做法: `B==8` dispatch 到 grouped-value pair mapping，但去掉 shared q/k staging，直接全局加载 q/k，减少 shared-memory/barrier 开销。

短 benchmark 结果:

| batch | baseline_ms | candidate_ms | speedup |
| ---: | ---: | ---: | ---: |
| 1 | 0.012045 | 0.015987 | 0.753428 |
| 8 | 0.013490 | 0.012646 | 1.066738 |
| 32 | 0.012749 | 0.012298 | 1.036655 |

复测 `warmup=5 / iters=80 / repeats=5`:

| batch | baseline_ms | candidate_ms | speedup |
| ---: | ---: | ---: | ---: |
| 1 | 0.012157 | 0.012685 | 0.958407 |
| 8 | 0.012109 | 0.011840 | 1.022703 |
| 32 | 0.013084 | 0.014029 | 0.932624 |

- compile_ok: `true`
- correctness_ok: `true`
- max_output_abs: `3.0517578125e-05`
- max_state_abs: `3.814697265625e-06`
- geomean_speedup: `0.9705145004647197` on repeats5
- decision: `reject`

## 归因

- D03 shared-staging path 在当前 D10 incumbent 上不再赢 batch8，说明 D10 的 warp4 stable path 已经比旧 incumbent 更强。
- no-smem pair-direct 能在 batch8 看到局部收益，但引入额外 kernel specialization 后 batch1/32 复测不稳定，无法通过 per-batch regression gate。
- 当前 benchmark 处于约 `0.012 ms` 的极低延迟区间，repeat 间波动明显；但 acceptance 要求不能有 batch 低于 `0.99x`，所以不能 commit。

## 结论

不建议 commit，不更新 lineage。当前 incumbent 仍为 `commit_0007 / gdn_decode_codex_20260424_232214_d10_batch_regime_w16_w4`。

## 下一步

最值得继续的是更细粒度的 `D10` regime tuning，而不是继续 D03 shared reuse：

- 对 `B==8` 单独试 `ROWS_PER_BLOCK=2/4/8` 的模板版本。
- 避免 shared q/k staging，优先保持 D10 的 direct global path。
- 用更高 repeats 的 microbench 先筛掉低延迟噪声，再做 lineage gate。
