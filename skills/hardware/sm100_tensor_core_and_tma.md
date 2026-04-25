# Skill: SM100 Tensor Core And TMA

## Applies When

- The target device is B200 / SM100.
- The candidate is thick enough to consider Tensor Core or TMA usage.

## Tensor Core Guidance

Tensor Core paths are best when:

- the problem is matrix-like
- tiles are thick enough
- data movement can be staged efficiently
- register pressure does not crush occupancy

Tensor Core paths are usually poor when:

- the kernel is dominated by tiny recurrent steps
- state traffic dominates compute
- launch overhead matters more than math throughput

## TMA Guidance

TMA is attractive when:

- loads are regular
- tiles are large and reused
- the kernel can overlap movement with compute

TMA is less attractive when:

- the tile is tiny
- indexing is highly irregular
- the kernel lifetime is too short to amortize setup cost

## Warp Specialization

Warp specialization can help when:

- one warp can stage data
- another warp can compute
- synchronization cost is controlled

It can hurt when:

- the kernel is already occupancy-limited
- control flow becomes too fragmented

## Query Hints

```text
sm100 tma async pipeline warp specialization
b200 tensor core tile shape register pressure occupancy
```
