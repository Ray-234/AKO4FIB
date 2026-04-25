# GDN B200 Playbook

## Initialization Base

Start from:

- task contract
- state layout
- warp ownership
- numerical stability assumptions

The root baseline should make it obvious:

- where state lives
- how one step updates state
- where correctness can drift

## Decode Priorities

- single-step state traffic
- launch overhead
- warp-local reduction quality
- state layout and vectorized access

Do not assume Tensor Core is the answer for decode.

## Prefill Priorities

- recurrent-to-chunk transformation
- chunk-local reuse
- variable-length scheduling
- matrixization opportunity

Prefill is the natural place to explore CuTe/CUTLASS if chunking turns the workload into block-matrix work.

## Stability Guardrails

- normalize `k` or otherwise control update scale
- keep critical accumulation high precision
- verify chunked and recurrent forms against the same contract

## Good Query Seeds

```text
gdn decode state traffic warp row mapping launch bounds
gdn prefill chunk scan matrixize tensor core
gdn state precision normalize gate stability
```
