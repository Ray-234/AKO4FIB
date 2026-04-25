# Skill: Doc Retrieval And Self Reflection

## Purpose

Prevent broad, weakly justified patches by forcing the agent to retrieve evidence and articulate a reasoning checkpoint before editing code.

## Retrieval Procedure

For every meaningful optimization attempt:

1. Start with the observed symptom.
2. Expand to the likely mechanism.
3. Expand again to the implementation surface.

Example:

```text
symptom: low occupancy
mechanism: register pressure, launch shape, barrier stalls
surface: launch bounds, fragment count, shared memory staging
```

## Query Expansion Patterns

From symptom to mechanism:

```text
slow decode -> launch overhead small batch persistent kernel
memory bound -> state layout vectorized load store coalesced access
bad L2 -> layout reuse tile residency state packing
```

From mechanism to library/runtime:

```text
grouped gemm -> cutlass cute grouped gemm epilogue
matrixized prefill -> tensor core tma pipeline cute tile
recurrent decode -> warp specialization shared memory staging
```

## Required Evidence Mix

Try to carry at least:

- one contract snippet
- one hardware snippet
- one operator or implementation snippet
- one lesson from existing skills or experiment memory

## Self-Reflection Template

Answer these before patching:

1. Observed symptom:
2. Suspected bottleneck:
3. Hard constraints:
4. Smallest useful patch surface:
5. Kill condition:

If any line is empty, the patch is probably still under-specified.

## Red Flags

Do not patch yet if:

- you cannot name the bottleneck
- you cannot point to a contract constraint
- you are changing multiple surfaces for one measurement
- you are reaching for CUTLASS/CuTe only because it feels more advanced

## B200-Focused Query Examples

```text
b200 sm100 tma warp specialization occupancy
b200 l2 hit rate dram throughput state traffic
cutlass cute sm100 epilogue fusion grouped gemm
gdn decode state layout launch bounds bank conflict
```
