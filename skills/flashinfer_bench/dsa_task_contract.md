# Skill: FlashInfer Bench DSA Task Contract

## Focus

Keep DSA candidates within the official sparse-attention boundary while optimizing metadata layout and sparse execution.

## Preserve

- official sparse layout semantics
- packed input interpretation
- output shape and dtype
- prefill and decode task semantics

## Do Not Change

- definition files
- sparsity semantics
- mask or block-map meaning
- benchmark harness behavior

## Validate

- sparse map interpretation
- output correctness against official behavior
- decode and prefill mode boundaries
