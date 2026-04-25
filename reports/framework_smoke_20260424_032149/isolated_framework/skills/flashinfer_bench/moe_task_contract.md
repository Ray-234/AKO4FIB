# Skill: FlashInfer Bench Fused-MoE Task Contract

## Focus

Keep fused-MoE candidates within the official task boundary while optimizing routing, grouped GEMM, and epilogue work.

## Preserve

- official input and output shapes
- official dtypes
- destination-passing or task-specific run signature
- routing semantics
- top-k expert semantics

## Do Not Change

- benchmark harness behavior
- task definition files
- semantic meaning of expert weights or routing outputs

## Validate

- routing correctness
- expert selection semantics
- output tensor shape and dtype
- grouped expert execution order only if order is semantically irrelevant
