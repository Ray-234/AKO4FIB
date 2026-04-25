# Skill: B200 NCU Interpretation

## Applies When

- Candidate passed correctness but performance result needs explanation.

## Rules

- High DRAM throughput plus latency scaling with B means memory-bound.
- High barrier stalls means reduce block-wide sync.
- High registers/thread plus low occupancy means register pressure.
- Low L2 hit rate means layout/coalescing issue.
- Low eligible warps/cycle needs scheduler and dependency analysis.

## Recommended Next Actions

```text
memory-bound -> state layout or compression
barrier-bound -> warp-level reduction
register-bound -> reduce unroll/fragments
coalescing issue -> remap thread/data layout
```
