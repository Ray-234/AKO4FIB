# D10 batch-regime specialization 实验记录

## 目标

- task: `gdn_decode_qk4_v8_d128_k_last`
- parent incumbent: `commit_0006 / gdn_decode_codex_20260424_184701_fma_launchbounds_balance`
- 新策略: `D10_batch_regime_specialization`
- candidate: `gdn_decode_codex_20260424_232214_d10_batch_regime_w16_w4`

## 策略来源

本轮先运行带 microbench 的 scheduler。Planner 基于 `latest_microbench_summary.json` 选择 `d10_batch_regime_specialization`，证据是 rows-per-block 控制实验在不同 batch 下 winner 不一致，同时 D03 family 呈现 small/medium batch 和 large batch 的分裂。

自动 scheduler 成功选中 D10，但 `subagent_codegen_runner.py` 仍只有旧 deterministic 模板，无法为 D10 生成完整 source replacement。因此改为手工生成 D10 候选，并保留官方接口、dtype、layout、destination-passing 语义和 k-last state layout。

## 实现

候选基于正确的 warp-row kernel 改成模板 kernel，并在 `run()` 中按 batch regime dispatch:

- `B == 1`: `ROWS_PER_BLOCK = 16`
- `B > 1`: `ROWS_PER_BLOCK = 4`

这样小 batch 使用更低 block 数的路径，batch 8/32 使用 microbench 中更稳定的 warp4 路径。`new_state` 仍由 updated state 写回，output 仍由 updated state 累加得到。

## Benchmark

命令使用 `.venv` Python 运行:

```bash
/root/mlsys_flashinfer_challenge/.venv/bin/python3 agent/benchmark_gdn_decode_candidate.py \
  --workspace /root/mlsys_flashinfer_challenge \
  --candidate-json /root/mlsys_flashinfer_challenge/smoke_dataset/solutions/cuda_gdn/gdn_decode_codex_20260424_232214_d10_batch_regime_w16_w4.json \
  --baseline-solution gdn_decode_codex_20260424_184701_fma_launchbounds_balance \
  --batch-sizes 1,8,32 \
  --warmup 3 \
  --iters 40 \
  --repeats 2 \
  --min-accept-speedup 1.005 \
  --min-batch-speedup 0.99 \
  --out-json /root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/d10_manual_20260424_232214_benchmark_result.json
```

| batch | baseline_ms | candidate_ms | speedup |
| ---: | ---: | ---: | ---: |
| 1 | 0.012480 | 0.012121 | 1.029601 |
| 8 | 0.011866 | 0.011777 | 1.007506 |
| 32 | 0.012070 | 0.012070 | 1.000033 |

- compile_ok: `true`
- correctness_ok: `true`
- max_output_abs: `3.0517578125e-05`
- max_state_abs: `7.62939453125e-06`
- geomean_speedup: `1.0123025546448245`
- benchmark decision: `keep`

## Lineage

候选通过 correctness，geomean 超过当前 incumbent，且 batch 1/8/32 均没有低于 `0.99x` 的严重回归。因此已写入 search tree 和 lineage。

- new commit: `commit_0007`
- incumbent solution: `gdn_decode_codex_20260424_232214_d10_batch_regime_w16_w4`
- candidate JSON: `/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/cuda_gdn/gdn_decode_codex_20260424_232214_d10_batch_regime_w16_w4.json`

## 下一步

下一步优先尝试 `D11_register_pressure_control`，但要以 D10 为父版本继续做局部化控制变量，避免重新退回 fma/launch_bounds 微调。具体方向是保留 D10 dispatch，同时给 `B > 1` 的 warp4 路径加 register budget / launch_bounds 对照，并用 disasm 检查是否出现 spill 或额外 global ldst。
