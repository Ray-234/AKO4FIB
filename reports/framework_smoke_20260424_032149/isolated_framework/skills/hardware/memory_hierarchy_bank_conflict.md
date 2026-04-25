# Skill: Memory Hierarchy And Bank Conflict

## Why This Matters

Many CUDA kernels look compute-heavy on paper but are actually limited by traffic patterns across HBM, L2, shared memory, and registers.

## Read The Hierarchy In Order

1. HBM / DRAM throughput
2. L2 reuse and hit rate
3. shared memory bandwidth and bank conflict risk
4. register pressure and occupancy

## Common Symptoms

### High DRAM, low SM

- likely memory-bound
- reduce traffic
- increase reuse
- vectorize/coalesce loads and stores

### Low L2 hit rate

- layout mismatch
- poor tile reuse
- state or metadata not resident long enough

### High shared-memory stalls

- bank conflicts
- too much shared-memory traffic
- over-synchronized staging

### High registers/thread with low occupancy

- too many fragments
- excessive unroll
- large local state footprint

## Practical Fixes

- reorder layout to match thread ownership
- use shared-memory swizzle when bank conflicts are likely
- prefer warp-local reductions over block-wide sync when possible
- shrink fragment count before shrinking math intensity
