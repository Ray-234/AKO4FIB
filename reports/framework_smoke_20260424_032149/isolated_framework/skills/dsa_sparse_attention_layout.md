# Skill: DSA Sparse Attention Layout

## Core Idea

Dynamic or block sparse attention is usually won or lost by sparse metadata layout and traversal order before any math trick matters.

## Primary Concerns

- sparse index format
- block map traversal
- packed KV layout
- varlen handling
- prefill and decode having different bottlenecks

## Decode Bias

Decode tends to care about:

- low fixed overhead
- sparse metadata locality
- avoiding branchy random access

## Prefill Bias

Prefill tends to care about:

- block organization
- tile thickness
- metadata reuse
- making sparse work regular enough to batch

## Useful Rules

- co-design metadata layout and thread mapping
- bucket similar sequence lengths or sparsity patterns when possible
- keep sparse maps compact and contiguous
- treat irregular memory access as a first-class bottleneck

## Escalation Rule

Do not reach for advanced Tensor Core restructuring until the sparse map and packed layout are already stable.
