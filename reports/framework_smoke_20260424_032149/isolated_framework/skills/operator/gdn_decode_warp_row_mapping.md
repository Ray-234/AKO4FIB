# Skill: GDN Decode Warp-Row Mapping

## Applies When

- GDN decode state row has K=128.
- One output value dimension corresponds to one state row.

## Strategy

Use one warp per state row:

```text
32 lanes * 4 K elements = 128 K elements
```

Each warp computes:

```text
old_v = warp_sum(k * old_state)
new_state = old_state - k * old_v + k * new_v
output = warp_sum(q * new_state)
```

## Required Code Markers

```text
WARP_SIZE
ROWS_PER_BLOCK
warp_sum
lane
warp
```

## Common Bugs

- Wrong `hv -> qh/kh` mapping.
- Writing `[K,V]` while official state is `[V,K]`.
- Using incorrect warp mask.
- Accidentally changing `new_state` dtype.

## Verification

- Static marker verification.
- Structural check: no thread-0 serial reduction.
- Behavioral check: B=16/B=32 improve over naive.
