# GPT-5.4/Codex GDN Decode Optimization Experiment

- created_at: `20260423_220012`
- task: `gdn_decode_qk4_v8_d128_k_last`
- parent: `gdn_decode_cuda_warp8`
- api_status: `http_error`
- api_model: `gpt-5.4`
- api_reasoning_effort: `xhigh`
- response_storage: `disabled/store=false`

## Candidate Trajectory

1. `gdn_decode_gpt54_20260423_220012_fma_warp8`
   - base: `gdn_decode_cuda_warp8`
   - transforms: `['fma_update']`
   - hypothesis: Fold remove/update into fmaf(k, new_v-old_v, old_state) to reduce arithmetic instructions without changing memory traffic.
2. `gdn_decode_gpt54_20260423_220012_fma_launchbounds_warp8`
   - base: `gdn_decode_cuda_warp8`
   - transforms: `['fma_update', 'launch_bounds']`
   - hypothesis: Keep warp-row mapping and add launch bounds to help register/occupancy decisions on fixed 256-thread blocks.
3. `gdn_decode_gpt54_20260423_220012_fma_fastmath_warp8`
   - base: `gdn_decode_cuda_warp8`
   - transforms: `['fma_update', 'fast_exp']`
   - hypothesis: Use approximate device exponentials for gate computation while preserving FP32 state update.

## Benchmark Summary

| solution | geomean speedup | best batch | best speedup | worst batch | worst speedup | max output abs | max state abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gdn_decode_gpt54_20260423_220012_fma_launchbounds_warp8 | 1.0403 | 32 | 1.0863 | 1 | 1.0110 | 0 | 0 |
| gdn_decode_gpt54_20260423_220012_fma_warp8 | 1.0325 | 32 | 1.0771 | 8 | 1.0135 | 0 | 0 |
| gdn_decode_gpt54_20260423_220012_fma_fastmath_warp8 | 0.9970 | 128 | 1.0166 | 8 | 0.9702 | 0.00195312 | 2.28882e-05 |

## Build Records

- `gdn_decode_cuda_warp8`: `True`
- `gdn_decode_gpt54_20260423_220012_fma_warp8`: `True`
- `gdn_decode_gpt54_20260423_220012_fma_launchbounds_warp8`: `True`
- `gdn_decode_gpt54_20260423_220012_fma_fastmath_warp8`: `True`

## Interpretation

GPT-5.4 API was attempted with `reasoning.effort=xhigh`, but the provider endpoint did not return a usable response. The framework therefore used the Codex fallback transform set and recorded the API error separately.
Best observed candidate by geomean speedup is `gdn_decode_gpt54_20260423_220012_fma_launchbounds_warp8` with `1.0403x` versus `gdn_decode_cuda_warp8`.
This experiment is intentionally narrow: it validates the tree-search plumbing, candidate packaging, compile/test loop, and trajectory logging before spending larger API/search budgets.
