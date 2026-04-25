# Server Codex GDN Decode Validation

- created_at: `20260423_223718`
- task: `gdn_decode_qk4_v8_d128_k_last`
- baseline: `gdn_decode_cuda_warp8`
- candidate: `gdn_decode_server_codex_20260423_223718_fma_launchbounds_warp8`
- candidate_json: `/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/cuda_gdn/gdn_decode_server_codex_20260423_223718_fma_launchbounds_warp8.json`

## Build Records

- `gdn_decode_cuda_warp8`: `True`
- `gdn_decode_server_codex_20260423_223718_fma_launchbounds_warp8`: `True`

## Benchmark Summary

| B | baseline_ms | candidate_ms | speedup | output_max_abs | state_max_abs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.011624 | 0.011817 | 0.983644 | 0 | 3.8146973e-06 |
| 8 | 0.011857 | 0.013057 | 0.908071 | 3.0517578e-05 | 3.8146973e-06 |
| 32 | 0.011704 | 0.011889 | 0.984496 | 1.1920929e-07 | 7.6293945e-06 |
| 128 | 0.147220 | 0.149504 | 0.984720 | 0.00012207031 | 7.6293945e-06 |

- geomean speedup: `0.964653`

## Summary

候选 `gdn_decode_server_codex_20260423_223718_fma_launchbounds_warp8` 编译成功，与 baseline 存在有限数值差异。 geomean speedup=0.964653，最好 batch=B128 (0.984720x)，最差 batch=B8 (0.908071x)。
