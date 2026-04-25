# Skill: GDN Task Contract

For FlashInfer-Bench GDN tasks, preserve:

1. destination-passing function contract
2. official output dtype and state dtype
3. k-last state layout
4. state semantic correctness across recurrent updates

Optimization must never silently change:

- output layout
- new_state layout
- gate interpretation
- sequence/state update semantics
