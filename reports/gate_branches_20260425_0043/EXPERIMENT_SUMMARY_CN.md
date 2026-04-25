# Gate Branch Exploration 20260425

## Context

- parent incumbent: `commit_0007 / gdn_decode_codex_20260424_232214_d10_batch_regime_w16_w4`
- external inspiration: FLA/GatedDeltaNet gate path ideas such as `use_exp2`, gate preprocessing, and reducing repeated gate work
- validation: serial benchmark against commit_0007, batch 1/8/32

## Results

| branch | candidate | correctness | b1 speedup | b8 speedup | b32 speedup | geomean | decision |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| D12 warp gate broadcast | `gdn_decode_codex_20260425_0043_d12_warp_gate_broadcast` | True | 0.951750 | 0.918726 | 0.955511 | 0.941849 | reject |
| D13 exp2 gate path | `gdn_decode_codex_20260425_0043_d13_exp2_gate_path` | False | 1.009596 | 1.074371 | 1.002116 | 1.028190 | reject |
| D14 A_log broadcast | `gdn_decode_codex_20260425_0043_d14_alog_broadcast` | True | 0.998023 | 0.926868 | 1.000000 | 0.974360 | reject |

## Lessons

- `D12` shows warp-level gate broadcast is slower than redundant per-thread gate math on this kernel; extra shuffle/control work is not worth it.
- `D13` confirms `exp2f` gate path can be faster, especially batch8, but output differs by one or more BF16 quanta and fails tolerance.
- `D14` shows broadcasting only `exp(A_log)` is also slower, so repeated `A_log` exp is not the limiting cost.
- No candidate should be committed; lineage remains `commit_0007`.

## Next

The only promising signal is D13 speed. A follow-up would need an accuracy-preserving exp2 variant, likely limited to sigmoid only or using exact `expf` for the decay `g` while testing whether `beta` alone can tolerate exp2. Otherwise shift away from gate micro-optimizations toward state IO/layout experiments.
