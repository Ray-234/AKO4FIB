# GPT-5.4/Codex GDN Decode Optimization Experiment

- created_at: `20260423_193717`
- task: `gdn_decode_qk4_v8_d128_k_last`
- parent: `gdn_decode_cuda_warp8`
- api_status: `http_error`
- api_model: `gpt-5.4`
- api_reasoning_effort: `xhigh`
- response_storage: `disabled/store=false`

## Candidate Trajectory

1. `gdn_decode_gpt54_20260423_193717_fma_warp8`
   - base: `gdn_decode_cuda_warp8`
   - transforms: `['fma_update']`
   - hypothesis: Fold remove/update into fmaf(k, new_v-old_v, old_state) to reduce arithmetic instructions without changing memory traffic.
2. `gdn_decode_gpt54_20260423_193717_fma_launchbounds_warp8`
   - base: `gdn_decode_cuda_warp8`
   - transforms: `['fma_update', 'launch_bounds']`
   - hypothesis: Keep warp-row mapping and add launch bounds to help register/occupancy decisions on fixed 256-thread blocks.
3. `gdn_decode_gpt54_20260423_193717_fma_fastmath_warp8`
   - base: `gdn_decode_cuda_warp8`
   - transforms: `['fma_update', 'fast_exp']`
   - hypothesis: Use approximate device exponentials for gate computation while preserving FP32 state update.
4. `gdn_decode_gpt54_20260423_193717_fma_warp4`
   - base: `gdn_decode_cuda_warp4`
   - transforms: `['fma_update']`
   - hypothesis: Apply the arithmetic simplification to the 4-row block mapping, which was competitive for small batches.
5. `gdn_decode_gpt54_20260423_193717_fma_warp16`
   - base: `gdn_decode_cuda_warp16`
   - transforms: `['fma_update']`
   - hypothesis: Apply the arithmetic simplification to the 16-row block mapping, which was best among earlier large-batch variants.

## Benchmark Summary

| solution | geomean speedup | best batch | best speedup | worst batch | worst speedup | max output abs | max state abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gdn_decode_gpt54_20260423_193717_fma_launchbounds_warp8 | 1.0419 | 32 | 1.1944 | 16 | 0.9775 | 0 | 0 |
| gdn_decode_gpt54_20260423_193717_fma_fastmath_warp8 | 1.0411 | 32 | 1.1995 | 2 | 1.0062 | 0.0078125 | 2.28882e-05 |
| gdn_decode_gpt54_20260423_193717_fma_warp8 | 1.0158 | 32 | 1.1620 | 1 | 0.9030 | 0 | 0 |
| gdn_decode_gpt54_20260423_193717_fma_warp16 | 0.9957 | 32 | 1.1198 | 16 | 0.8850 | 0 | 0 |
| gdn_decode_gpt54_20260423_193717_fma_warp4 | 0.9720 | 32 | 1.1070 | 4 | 0.8748 | 0 | 0 |

## Build Records

- `gdn_decode_cuda_warp8`: `True`
- `gdn_decode_gpt54_20260423_193717_fma_warp8`: `True`
- `gdn_decode_gpt54_20260423_193717_fma_launchbounds_warp8`: `True`
- `gdn_decode_gpt54_20260423_193717_fma_fastmath_warp8`: `True`
- `gdn_decode_gpt54_20260423_193717_fma_warp4`: `True`
- `gdn_decode_gpt54_20260423_193717_fma_warp16`: `True`

## Official Runner Check

Command:

```bash
.venv/bin/flashinfer-bench run \
  --local smoke_dataset \
  --definitions gdn_decode_qk4_v8_d128_k_last \
  --solutions gdn_decode_gpt54_20260423_193717_fma_launchbounds_warp8 \
  --warmup-runs 0 \
  --iterations 1 \
  --num-trials 1 \
  --timeout 240 \
  --log-level INFO \
  --no-save-results
```

Result:

```text
Solution 'gdn_decode_gpt54_20260423_193717_fma_launchbounds_warp8' for workload smoke-gdn-decode-b1: PASSED with 34.38x speedup
```

## Interpretation

GPT-5.4 API was attempted with `reasoning.effort=xhigh`, but the provider endpoint did not return a usable response. The framework therefore used the Codex fallback transform set and recorded the API error separately.
Best observed candidate by geomean speedup is `gdn_decode_gpt54_20260423_193717_fma_launchbounds_warp8` with `1.0419x` versus `gdn_decode_cuda_warp8`.
This experiment is intentionally narrow: it validates the tree-search plumbing, candidate packaging, compile/test loop, and trajectory logging before spending larger API/search budgets.
