# DSA B200 Playbook

## Core Observation

DSA is often constrained more by sparse metadata layout and irregular access than by raw math throughput.

## Initialization Base

- lock sparse layout semantics
- confirm packed tensor interpretation
- choose a readable baseline traversal order

## Optimization Priorities

### Decode

- metadata locality
- branch control
- small fixed overhead

### Prefill

- block scheduling
- sparse tile batching
- matrixization opportunities

## B200 Guidance

- use Tensor Core only when sparse work can be regularized enough
- prioritize metadata packing and cache friendliness first
- use NCU to separate memory randomness from compute shortage
