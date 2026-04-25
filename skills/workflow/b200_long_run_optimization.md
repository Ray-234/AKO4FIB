# Skill: B200 Long-Run Optimization

## Applies When

- The search is moving from 4090/Ada rehearsal to B200/SM100 execution.
- The user wants AKO4ALL-style long-running kernel optimization.
- Scheduler rounds may run unattended for many hours.

## Goal

Make long B200 runs reproducible, resumable, and strategy-safe. Do not assume 4090 wins transfer directly to B200.

## Preflight Checklist

Run an environment probe before any long run:

```bash
python3 agent/b200_environment_probe.py \
  --out-json reports/b200_env_probe.json
```

Check:

- GPU name and compute capability are B200/SM100.
- CUDA and NVCC target can build the incumbent.
- NCU exists and counter permissions are known.
- Driver/container capabilities are recorded.
- Clock/power state is stable enough for latency testing.

## Required Smoke Before Long Run

For the current incumbent:

1. Compile on B200.
2. Run correctness on official task traces.
3. Run benchmark with conservative repeats.
4. Run true NCU if counters are available.
5. Run disasm and record PTX/SASS deltas baseline.
6. Write profile or NCU failure class into reports.

Do not launch long rounds until this smoke is complete.

## Long-Run Scheduler Policy

Use conservative gates on tiny decode kernels:

```text
min_accept_speedup >= 1.005
min_batch_speedup >= 0.99
benchmark_repeats >= 3 initially
retest winner with repeats >= 5 before lineage commit
```

For sub-0.02 ms kernels, treat single-run spikes as noise. A candidate must be stable across all required batch regimes.

## Evidence Priority

Prefer evidence in this order:

1. Correctness.
2. Repeated benchmark with per-batch gate.
3. True NCU metrics.
4. Microbench control variables.
5. Disasm signals.
6. Proxy profile and KB retrieval.
7. Manual intuition.

If true NCU fails, use `workflow/ncu_profiling_failure_playbook.md` and continue with substitute evidence.

## B200 Strategy Guardrails

- Do not use Tensor Core, TMA, or CuTe just because B200 supports them.
- Tensor Core/TMA require thick, matrix-like, reusable tiles.
- Single-token GDN decode is usually state-traffic or launch/latency bound.
- Prefer state traffic, layout, and scheduling changes before matrixization.
- Gate shared-memory staging with disasm: reject if `bar.sync` or shared ldst grows without stable benchmark gain.

## Resume And Hygiene

Each long run should preserve:

- scheduler summary JSON and report markdown
- lineage state and commit snapshots
- experiment memory JSONL
- profile summaries and NCU status
- benchmark result JSON for every candidate
- disasm summary JSON for every compile-success candidate
- environment probe JSON

Before each new long run:

- Record current incumbent.
- Record GPU/CUDA/driver/NCU state.
- Clean only stale compile locks, not benchmark data.
- Do not delete prior reports or lineage commits.

## Multi-Branch Rule

Parallelize generation, static analysis, and disasm builds when possible. Run latency benchmarks serially per GPU unless a GPU lock and isolation policy exists.

For one GPU:

```text
parallel candidate generation -> optional parallel compile/disasm -> serial benchmark -> repeat winners -> commit only stable winner
```

## Commit Rule

Update lineage only when all are true:

- compile passes
- correctness passes
- geomean speedup exceeds incumbent gate
- no required batch has severe regression
- repeats confirm the result if initial run is noisy
- strategy is not source-equivalent to parent

If a candidate is promising but noisy, record it as a retry candidate, not an incumbent.

## Good Long-Run Output

At the end of each long run, report:

- environment probe path
- incumbent before and after
- committed candidates, if any
- rejected top candidates and reasons
- profile/NCU status
- microbench/disasm lessons
- next three strategy priorities
