# Skill: NCU-Guided Micro Tuning

## Applies When

- The task already has a contract-stable baseline.
- Correctness passes.
- The agent is in the second half of the dual workflow.

## Goal

Use benchmark plus NCU or proxy-profile evidence to drive narrow, reversible optimization steps.

## Loop

1. Read benchmark and profile
2. Name the bottleneck class
3. Pick one narrow hypothesis
4. Limit the patch surface
5. Re-run correctness and benchmark
6. Compare before/after profile
7. Distill a lesson

## Bottleneck To Action Map

```text
memory_bound -> reduce traffic, fix layout, vectorize loads/stores
latency_bound -> reduce launch overhead, synchronization, small-batch fixed cost
register_bound -> reduce fragments, unroll, temporary state
tensor_core_underuse -> matrixize or retile only if workload is large enough
```

## B200 / SM100 Priorities

Read these first:

- DRAM throughput
- L2 hit rate
- SM throughput
- eligible warps per cycle
- registers per thread
- occupancy

Then ask:

1. Is the kernel actually bandwidth-bound?
2. Is TMA or Tensor Core relevant to this shape?
3. Is the problem really memory traffic, or just low occupancy?
4. Is the candidate too large for a clean attribution?

## Micro-Tuning Rules

- One hypothesis per attempt.
- Keep the same contract unless the branch is explicitly a repair branch.
- Prefer directional evidence over noisy speedup spikes.
- Re-profile after meaningful changes, not after every cosmetic tweak.

## Query Templates

```text
b200 ncu dram throughput l2 hit rate occupancy
sm100 tensor core tma warp specialization tile scheduling
shared memory bank conflict swizzle register pressure occupancy
cutlass cute epilogue fusion grouped gemm persistent kernel
```

## When To Escalate

Escalate from small patching to bigger rewrites only when:

- repeated attempts hit the same bottleneck
- correctness is stable
- the profile consistently points to a structural limit
- the likely gain justifies CUTLASS/CuTe or layout migration work

## Good Outputs

Each attempt should record:

- bottleneck class
- chosen hypothesis
- code surface changed
- correctness result
- benchmark result
- profile delta
- lesson for memory
