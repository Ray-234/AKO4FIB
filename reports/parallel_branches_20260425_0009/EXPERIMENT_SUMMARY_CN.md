# Parallel Branch Exploration 20260425

## Context

- task: `gdn_decode_qk4_v8_d128_k_last`
- parent incumbent: `commit_0007 / gdn_decode_codex_20260424_232214_d10_batch_regime_w16_w4`
- goal: explore multiple non-FMA strategy surfaces while keeping benchmark runs serial to avoid 4090 latency noise
- branches: `D10 regime tuning`, `D04-lite`, `D09 output/update cleanup`

## Results

| branch | candidate | correctness | b1 speedup | b8 speedup | b32 speedup | geomean | decision |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| D10 rows2 | `gdn_decode_codex_20260425_0009_d10_b8_rows2` | True | 0.967603 | 0.995702 | 1.004338 | 0.989089 | reject |
| D10 rows8 | `gdn_decode_codex_20260425_0009_d10_b8_rows8` | True | 0.967505 | 0.967314 | 0.971687 | 0.968833 | reject |
| D10 rows16 | `gdn_decode_codex_20260425_0009_d10_b8_rows16` | True | 0.998851 | 0.960010 | 0.924499 | 0.960641 | reject |
| D04-lite shared gate | `gdn_decode_codex_20260425_0009_d04_lite_shared_gate` | True | 1.050855 | 1.003141 | 0.876260 | 0.973896 | reject |
| D09 fmaf cleanup | `gdn_decode_codex_20260425_0009_d09_fmaf_cleanup` | True | 0.872983 | 0.916063 | 0.950714 | 0.912698 | reject |

## Notes

- `D10 rows2` and `D10 rows8` showed attractive short-run spikes, but repeats=5 rejected both. This confirms sub-0.02 ms latency noise can invert conclusions.
- `D04-lite shared gate` preserved correctness but hurt batch32, so even tiny shared-memory synchronization is risky on this incumbent.
- `D09 fmaf cleanup` preserved correctness but regressed all batches; the D10 incumbent arithmetic form is preferable here.
- No candidate passed both geomean and per-batch gates; lineage remains `commit_0007`.

## Next Recommendation

Do not continue broad D04/D09 on this parent. The highest-signal next move is either a lower-noise measurement harness for `D10 rows2` variants, or a new structural strategy outside warp-row mapping, such as state-layout/vectorized IO with a stricter numerical reproduction plan.
