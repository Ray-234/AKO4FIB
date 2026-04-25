# Fused-MoE B200 Playbook

## Core Observation

Fused-MoE optimization is a combined routing, packing, grouped-GEMM, and epilogue problem.

## Initialization Base

- lock routing semantics
- confirm expert layout and output contract
- establish a baseline grouped work path

## Optimization Priorities

1. compact routing metadata
2. reduce gather/scatter traffic
3. improve expert load balance
4. move to grouped GEMM or persistent scheduling
5. fuse epilogue when it removes extra memory traffic

## B200 Guidance

- grouped GEMM is a strong CUTLASS/CuTe candidate
- routing imbalance can erase hardware advantages
- profile expert distribution, not just aggregate throughput
