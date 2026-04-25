# Dual Workflow: Initialization Base And NCU-Guided Tuning

## Why Split The Workflow

Kernel optimization quality drops sharply when baseline repair, strategy injection, and aggressive tuning are mixed together.

AKO4ALL-v2 therefore uses two explicit phases:

1. initialization base
2. NCU-guided micro tuning

## Phase 1: Initialization Base

### Goals

- lock the task contract
- identify the first bottleneck model
- inject one or two foundational strategies
- create a root incumbent that is easy to debug

### Typical Work

- read task definition and baseline source
- retrieve contract and hardware snippets
- inject markers such as warp-row mapping or recurrent baseline ownership
- run build/runtime/correctness loops
- write strategy manifest and root lineage

### Success Condition

You are done only when:

- correctness is stable
- strategy markers are visible
- the baseline is a trustworthy parent for optimization

## Phase 2: NCU-Guided Micro Tuning

### Goals

- use evidence, not aesthetics
- map profile to one hypothesis at a time
- search with bounded branches

### Typical Work

- benchmark
- collect NCU or proxy-profile
- classify bottleneck
- choose a narrow patch surface
- re-run benchmark and compare deltas
- store lessons in lineage and memory

### Success Condition

The candidate must improve measured performance without violating correctness or contract boundaries.

## B200-Specific Guidance

- do not assume Tensor Core wins by default
- decode-like recurrent kernels are often traffic or latency bound
- use CUTLASS/CuTe only when the workload is thick enough
- use NCU to distinguish state traffic, occupancy collapse, and staging inefficiency

## CUTLASS/CuTe Placement

Good fits:

- fused-moe grouped GEMM
- DSA prefill block work
- GDN prefill chunked matrix work

Weak fits:

- tiny decode kernels
- narrow recurrent updates
- kernels dominated by state read/write volume

## Retrieval Queries

```text
init base strategy injection contract layout verifier
ncu memory bound occupancy register pressure l2 hit rate
b200 sm100 tma tensor core warp specialization
cutlass cute grouped gemm epilogue tile pipeline
```
