# Skill: Fused MoE Grouped GEMM

## Core Idea

Single-node fused-MoE optimization is usually a routing-plus-grouped-GEMM problem, not just a raw GEMM problem.

## Primary Bottlenecks

- token-to-expert routing and sorting cost
- expert imbalance
- gather/scatter traffic
- small expert batch sizes
- epilogue traffic when activation, scale, and reduction are split apart

## Good First Directions

1. Keep routing metadata compact and contiguous.
2. Group tokens by expert before heavy math.
3. Use grouped GEMM or persistent scheduling when expert work is fragmented.
4. Fuse epilogue work if it reduces real memory traffic.
5. Track expert load balance, not just aggregate FLOPs.

## When CUTLASS/CuTe Helps

- grouped GEMM
- tile and stage exploration
- epilogue fusion
- B200 Tensor Core utilization on sufficiently large expert blocks

## When It Will Not Save You

- routing metadata is scattered
- expert batches are tiny and launch-bound
- imbalance causes half the machine to idle

## Benchmark Checklist

- throughput by token count
- small-batch latency
- expert imbalance statistics
- routing/gather overhead
- correctness under top-k expert routing
