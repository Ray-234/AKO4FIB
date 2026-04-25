# GDN Decode Microbench Report

## Summary

- task: `gdn_decode_qk4_v8_d128_k_last`
- baseline_solution: `gdn_decode_codex_20260424_184701_fma_launchbounds_balance`
- matrix_entries: `6`

## Strategy Bias

- `d10_batch_regime_specialization`: delta=`2.0`, reason=rows_per_block control shows different winners across batch regimes
- `d03_gva_reuse`: delta=`-0.8`, reason=microbench best candidate is still below baseline geomean
- `d05_vectorized_state_rw`: delta=`-1.2`, reason=microbench family had no correctness-passing candidate

## Matrix

| control | value | candidate | correctness | geomean | worst_batch | decision |
| --- | --- | --- | ---: | ---: | ---: | --- |
| rows_per_block | 4 | gdn_decode_cuda_warp4 | True | 1.1239151068324649 | 1.0296648166753979 | keep |
| rows_per_block | 8 | gdn_decode_cuda_warp8 | True | 1.1473537364714017 | 1.0482758288469944 | keep |
| rows_per_block | 16 | gdn_decode_cuda_warp16 | True | 1.0302021646391246 | 0.9859537822213815 | reject |
| reduction_path | block_parallel | gdn_decode_cuda_parallel | True | 0.8067545304744322 | 0.4145082418463609 | reject |
| gva_reuse | paired_v_heads | gdn_decode_codex_20260424_211025_d03_gva_reuse_pair_tile_fix1 | True | 0.984162101023841 | 0.9588467751009769 | reject |
| vectorized_state_io | float4_state_rw | gdn_decode_codex_20260424_204421_d05_vectorized_state_rw_fix3 | False | 0.9268629693815156 | 0.773472898275394 | reject |
