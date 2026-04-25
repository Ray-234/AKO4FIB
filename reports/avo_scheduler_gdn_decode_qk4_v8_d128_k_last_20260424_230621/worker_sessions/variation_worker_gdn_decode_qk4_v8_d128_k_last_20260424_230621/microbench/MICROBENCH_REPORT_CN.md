# GDN Decode Microbench Report

## Summary

- task: `gdn_decode_qk4_v8_d128_k_last`
- baseline_solution: `gdn_decode_codex_20260424_184701_fma_launchbounds_balance`
- matrix_entries: `6`

## Strategy Bias

- `d10_batch_regime_specialization`: delta=`6.5`, reason=rows_per_block control shows different winners across batch regimes | d03_gva_reuse helps small/medium batch but regresses large batch
- `d11_register_pressure_control`: delta=`1.0`, reason=rows_per_block control suggests launch/register tuning remains active
- `d03_gva_reuse`: delta=`-0.8`, reason=microbench best candidate is still below baseline geomean
- `d05_vectorized_state_rw`: delta=`-1.2`, reason=microbench family had no correctness-passing candidate

## Matrix

| control | value | candidate | correctness | geomean | worst_batch | decision |
| --- | --- | --- | ---: | ---: | ---: | --- |
| rows_per_block | 4 | gdn_decode_cuda_warp4 | True | 1.0193459959254432 | 1.0043086696550843 | keep |
| rows_per_block | 8 | gdn_decode_cuda_warp8 | True | 1.0148282724128397 | 0.9981762454001271 | keep |
| rows_per_block | 16 | gdn_decode_cuda_warp16 | True | 0.9840739591804282 | 0.8807375336127197 | reject |
| reduction_path | block_parallel | gdn_decode_cuda_parallel | True | 0.7189803492663444 | 0.38720859538550517 | reject |
| gva_reuse | paired_v_heads | gdn_decode_codex_20260424_211025_d03_gva_reuse_pair_tile_fix1 | True | 0.9632154987596608 | 0.8738437544224978 | reject |
| vectorized_state_io | float4_state_rw | gdn_decode_codex_20260424_204421_d05_vectorized_state_rw_fix3 | False | 0.758888035084498 | 0.6125819204866341 | reject |
