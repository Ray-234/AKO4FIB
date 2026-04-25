# Skill: GDN State Precision Stability

## Applies When

- Considering BF16/FP8/FP4 state storage.
- Recurrence length is greater than one token.

## Risks

- Unnormalized `k` can cause state explosion.
- Low precision state can accumulate drift.
- Official `new_state` output remains FP32 unless definition changes.

## Recommended Actions

1. Keep accumulation in FP32.
2. Test normalized-k synthetic cases first.
3. Add long-sequence drift tests before performance tuning.
4. Use per-head or per-tile scale for FP8/FP4.

## Anti-Patterns

- Changing official `new_state` dtype.
- Evaluating low precision on one token only.
- Ignoring state error because output passed.
