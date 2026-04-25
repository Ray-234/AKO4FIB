# Skill: GDN Prefill Recurrent-To-Chunkwise Optimization

## Applies When

- Operator is `gdn_prefill_qk4_v8_d128_k_last`.
- Input is packed varlen with `cu_seqlens`.
- Token-by-token recurrent loop is correct but slow.

## Strategy

1. Start from recurrent warp-row baseline.
2. Build fixed-length single-sequence chunk prototype.
3. Sweep chunk size: `16,32,64,128`.
4. Add state checkpoints.
5. Add varlen scheduling and length buckets.
6. Matrixize chunk-internal work where possible.

## Correctness Risks

- Chunkwise recurrence changes floating-point order.
- State drift may grow over long sequences.
- Varlen tail blocks can hide indexing bugs.

## Verification

- Compare recurrent vs chunkwise for T=64,128,512,1024.
- Test normalized-k and stress-gate inputs.
- Check both output and final state.
