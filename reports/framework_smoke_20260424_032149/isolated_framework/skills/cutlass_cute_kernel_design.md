# Skill: CUTLASS CuTe Kernel Design

## Applies When

- The workload can be expressed as a tiled matrix problem.
- A structural rewrite is justified by profile evidence.
- Fused-MoE, DSA prefill, or GDN prefill chunking is being considered.

## Use CUTLASS/CuTe For

- grouped GEMM
- epilogue fusion
- matrixized chunk compute
- Tensor Core friendly tiles
- pipeline and tile-shape experimentation

## Prefer Custom CUDA For

- tiny recurrent decode steps
- state-heavy mat-vec updates
- kernels dominated by launch overhead
- kernels where the main win is layout, swizzle, or local synchronization reduction

## Decision Rule

Ask three questions:

1. Can the workload be made thick enough to feed Tensor Cores?
2. Is the bottleneck compute-side rather than traffic-side?
3. Will CUTLASS/CuTe simplify tuning, or only hide the real issue?

If the answer is mostly no, keep the kernel custom.

## Design Heuristics

- Start from the data layout and tile ownership, not from the library API.
- Choose tile shapes that match problem thickness and register budget.
- Treat epilogue fusion as a traffic-reduction tool, not decoration.
- Use CuTe when layout algebra and tile mapping are the main problem.
- Use CUTLASS when kernel structure is mostly GEMM-like.

## B200 / SM100 Notes

- Tensor Core wins require enough work per tile.
- TMA and async pipeline pay off when loads are regular and the tile lives long enough.
- Overly aggressive fragments can destroy occupancy.
- Grouped GEMM and prefill chunking are natural CUTLASS/CuTe entry points.

## Validation

For every CUTLASS/CuTe candidate, verify:

- contract unchanged
- tile mapping matches the intended layout
- register pressure stays reasonable
- occupancy and issue rate do not collapse
- benchmark beats the simpler baseline
