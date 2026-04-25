# Skill: Shared Memory Reduction Race

## Symptom

- Smoke correctness may pass.
- Random sweep shows large output/state drift.
- Kernel uses shared memory reduction helper twice in one CTA.

## Root Cause

If a reduction helper stores result in shared memory and returns `smem[0]`, all threads must consume the result before the next reduction overwrites the same shared memory.

## Fix

```cpp
const float result = smem[0];
__syncthreads();
return result;
```

## Verification

- Compare optimized kernel with naive CUDA on multiple random seeds.
- Check both output and new_state max_abs.
