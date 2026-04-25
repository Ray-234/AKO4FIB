# Skill: Profile to Strategy Mapping

Map observed bottlenecks to next actions.

If profile says:

- `memory_bound`:
  favor layout, vectorized IO, coalescing, traffic reduction
- `latency_bound`:
  favor persistent scheduling, launch reduction, less synchronization
- `recurrent_state_update`:
  favor chunkwise recurrence and state reuse
- `unknown`:
  re-run retrieval and narrow the patch instead of guessing big rewrites

Profile should redirect search, not merely annotate it.
