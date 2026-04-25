# Skill: FlashInfer-Bench Correctness Debug

## Key Contract

- Solution JSON must match definition.
- DPS kernels receive output tensors as final arguments.
- Shape and dtype must match exactly.

## Default Numerical Rule

Element fails if:

```text
abs_error > atol AND rel_error > rtol
```

## Debug Steps

1. Validate shape.
2. Validate dtype.
3. Check non-finite values.
4. Compare against reference and naive CUDA.
5. Check layout and head mapping.
6. Read isolated runner logs.
