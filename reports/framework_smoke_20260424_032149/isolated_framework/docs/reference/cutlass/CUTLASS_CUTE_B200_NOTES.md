# CUTLASS / CuTe Notes For B200-Oriented Kernel Work

## Why This Exists

CUTLASS and CuTe are powerful, but they are most useful when the workload shape actually matches what they are good at. This note helps decide where they belong in the search space.

## Strong Fits

- grouped GEMM in fused-MoE
- chunked prefill compute that becomes matrix-like
- epilogue fusion that removes real memory traffic
- tile and stage exploration on regular, dense subproblems

## Weak Fits

- decode kernels that are essentially stateful mat-vec updates
- kernels limited by launch overhead
- kernels where irregular indexing dominates

## Design Reminders

- start from layout and ownership
- choose tile shapes with register budget in mind
- keep epilogues close to the data if fusion reduces traffic
- treat template complexity as a cost, not as free speed

## B200 Interaction

- bigger hardware features only help if the tile is worth staging
- heavy fragments can silently reduce occupancy
- grouped GEMM often benefits more from good problem packing than from exotic template choices

## Search Advice

- try CUTLASS/CuTe after the baseline bottleneck is understood
- isolate one tile or epilogue idea per branch
- verify that the library abstraction is exposing, not hiding, the actual bottleneck
