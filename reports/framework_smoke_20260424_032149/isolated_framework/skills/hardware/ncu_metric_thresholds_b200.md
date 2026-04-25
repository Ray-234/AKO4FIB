# Skill: NCU Metric Thresholds B200

## Use As Heuristics, Not As Law

These thresholds are meant to classify direction, not replace real profiling judgment. Calibrate them on the actual B200 environment.

## Metrics To Read First

- `dram_throughput_pct`
- `l2_hit_rate`
- `sm_throughput_pct`
- `eligible_warps_per_cycle`
- `registers_per_thread`
- `occupancy`

## Heuristic Interpretation

### `dram_throughput_pct`

- high and rising with batch: usually traffic-bound
- low with poor speed: likely not a raw bandwidth problem

### `l2_hit_rate`

- low: layout or reuse issue
- moderate but unstable: tiling or residency issue

### `sm_throughput_pct`

- high with low DRAM: compute-side opportunity
- low with high DRAM: memory-side limiter

### `eligible_warps_per_cycle`

- low: dependency chain, latency hiding weakness, or occupancy problem

### `registers_per_thread`

- high: watch for occupancy collapse

### `occupancy`

- very low: do not ignore launch shape, fragments, and temporary storage

## Action Mapping

```text
high dram + low sm -> fix traffic first
low l2 -> remap layout or improve reuse
high regs + low occupancy -> reduce fragment count or unroll
low eligible warps -> reduce dependencies or improve scheduling
```
