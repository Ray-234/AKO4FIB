# Skill: PTX ISA Retrieval

## Applies When

- Need PTX instruction, state space, memory model, or warp primitive facts.
- Writing architecture-sensitive CUDA/PTX code.

## Sources

- Community Chinese reference: `docs/hardware/ptx-isa-cn`
- Official reference: NVIDIA PTX ISA documentation

## Policy

- Use local `rg` first.
- Prefer official docs for new architecture features.
- Return path and line number.
- Keep snippets short.

## Useful Queries

```text
shfl|shuffle|warp
state space|shared|global
barrier|membar|fence
ld.global|st.global|vector
```
