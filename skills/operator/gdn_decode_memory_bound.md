# Skill: GDN Decode Memory-Bound Optimization

## Applies When

- Operator is `gdn_decode_qk4_v8_d128_k_last`.
- State layout is `[B,H,V,K]`.
- State dtype is FP32.
- Latency scales strongly with batch size.

## Trigger Signals

- DRAM throughput is high.
- B=64/B=128 become much slower than small B.
- Tensor Core utilization is irrelevant.

## Recommended Actions

1. Fuse full single-token state update in one kernel.
2. Read state once and write new_state once.
3. Use warp-row mapping for K=128 state rows.
4. Sweep `ROWS_PER_BLOCK = 4,8,16`.
5. Move to state layout/compression only after row mapping is stable.

## Anti-Patterns

- Splitting `old_v`, state update, and output into separate kernels.
- Treating decode as a GEMM-first problem.
- Thread-0 K reduction as final implementation.
- Changing official output dtype.

## Verification

- FlashInfer-Bench smoke correctness.
- Decode B sweep: `1,2,4,8,16,32,64,128`.
- Compare against FlashInfer decode baseline.
- Check output and new_state against naive CUDA on random inputs.

## Useful rg Queries

```text
warp shuffle reduction
coalesced global memory
memory bound kernel
```
