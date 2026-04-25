# Skill: GDN Agent Mutation Catalog

Use this skill when proposing or reviewing GDN kernel mutations for FlashInfer-Bench.

## Required Reasoning Card

Every branch must include:

```text
Observation -> Bottleneck hypothesis -> Evidence -> Mutation -> Expected metrics -> Risks -> Validation plan
```

Reject candidates that do not explain why the mutation should move a measured metric.

## Code Generation Mode

Use mechanical transforms (`fma_update`, `launch_bounds`, `fast_exp`) only for very small safe changes.
For DocPack mutations D02-D11, the sub-agent should return `source_replacement` containing the complete CUDA/C++ source for the solution JSON. The replacement must preserve:

- the `void run(...)` signature and tensor order;
- output/new_state semantics: output is computed from the updated state;
- k-last state layout;
- q/k GVA reuse and bf16/float accumulation rules;
- `PYBIND11_MODULE` binding.

## Anti-Loop Planning Rule

Before implementing a candidate, read the branch packet's `strategy_plan`:

- Use the selected new strategy, not a strategy from `used_strategy_ids`.
- If a strategy was already injected during initialization or committed in lineage, treat it as scaffolding only, not as the optimization target.
- Query docs/skills/prompts for the selected strategy and cite the retrieved evidence in the hypothesis.
- If the selected strategy requires `source_replacement`, return a complete source; do not downgrade it to a repeated mechanical transform.

## Decode Priority

1. `D01_one_kernel_full_step_fusion`: keep decay, old_v, delta update, updated-state output, and state writeback in one kernel.
2. `D02_k_last_thread_mapping`: map lanes along contiguous K for `[B, HV, V, K]` state and preserve coalesced state IO.
3. `D09_output_accumulate_during_update`: compute output partial from `state_new` in the update loop to avoid rereading updated state.
4. `D10_batch_regime_specialization`: treat small, medium, and large batch as different regimes; do not accept a candidate that only wins one regime unless the target score weights it.
5. `D11_register_pressure_control`: use launch bounds, fewer concurrent rows, or reduced accumulators when spills or low occupancy dominate.

## Medium-Risk Decode Ideas

- `D03_gva_reuse_qk_across_v_heads`: reuse q/k for value-head groups when `num_v_heads > num_q_heads`.
- `D05_vectorized_state_load_store`: try vectorized state copies only with alignment proof and scalar fallback.
- `D06_prefetch_next_tile`: prefetch only if the tile is large enough to amortize staging.
- `D07_persistent_decode_scheduler`: use for small-batch launch/scheduler overhead, but validate large-batch regressions.
- `D08_warp_specialization_load_compute_store`: only after simpler occupancy/register fixes plateau.

## Stability Guardrails

- Gate math stays FP32 unless a fast-math candidate passes strict A/B tolerance.
- Public `new_state` dtype/layout must remain task-contract compatible.
- Low-precision state experiments need FP32 accumulation and per-head/tile scale, and are not safe until long-sequence drift is tested.

## Prefill Priority

- Use chunkwise recurrence rather than token-by-token loops.
- Handle packed varlen `cu_seqlens` exactly; do not pad all sequences to max length.
- Use Tensor Core/CuTe/TMA for chunk matmul-like pieces only after proving recurrence semantics and final-state correctness.

Primary source: `docs/operators/gdn/gdn_agent_init_docpack.md`.
