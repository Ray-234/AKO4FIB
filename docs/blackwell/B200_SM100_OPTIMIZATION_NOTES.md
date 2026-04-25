# B200 / SM100 Optimization Notes

## Scope

These notes are meant to guide local reasoning for B200-targeted kernels. They are not a substitute for the official PTX ISA, CUDA guide, or Nsight Compute documentation.

## First Principles

1. Better asymptotic complexity does not guarantee better GPU performance.
2. B200 still rewards thick parallel work, regular access, and long-lived tiles.
3. Recurrent decode kernels often remain dominated by state traffic or launch overhead.

## What To Check First

- whether the kernel is really compute-bound
- whether data movement is regular enough for heavier staging machinery
- whether the candidate is occupancy-limited by registers or shared memory
- whether layout and coalescing are already clean

## Tensor Core Heuristic

Tensor Core work is most attractive when:

- the workload is matrix-like
- tile shapes are reasonably full
- epilogue fusion can avoid extra memory traffic

Tensor Core work is much less attractive when:

- the workload is effectively mat-vec
- decode is recurrent and tiny
- the main issue is state residency or metadata irregularity

## TMA Heuristic

TMA-like staging ideas are attractive when:

- tiles are large
- loads are regular
- data can be reused long enough to pay setup cost

TMA-like staging is weak when:

- shapes are tiny
- indexing is irregular
- work per launch is too small

## Profiling Questions

Ask these before rewriting the kernel:

1. Is DRAM already close to the effective ceiling?
2. Is L2 hit rate too low for the intended layout?
3. Are eligible warps low because of dependency chains or occupancy?
4. Is register pressure destroying latency hiding?

## Common B200-Side Directions

- traffic reduction
- better layout and coalescing
- swizzled shared-memory staging
- fewer barriers
- lower register footprint
- matrixization only where the shape supports it
