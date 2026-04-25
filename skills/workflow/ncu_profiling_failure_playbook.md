# Skill: NCU Profiling Failure Playbook

## Applies When

- Nsight Compute profiling was requested but did not produce usable metrics.
- `profile_candidate.py` fell back to `heuristic_proxy_from_benchmark`.
- The agent still needs to choose a next kernel optimization strategy.

## Goal

Turn NCU failure into a structured decision path instead of blocking search or guessing blindly.

## Failure Classes

Classify the failure before selecting a strategy:

```text
ncu_tool_missing -> ncu is not on PATH or not installed
ncu_permission_blocked -> ERR_NVGPUCTRPERM, RmProfilingAdminOnly=1, missing cap_sys_admin/cap_perfmon
ncu_child_process_missed -> no kernels profiled; likely missing --target-processes all or profiler bracket mismatch
ncu_timeout -> build/probe/profile exceeded timeout
ncu_metric_parse_failed -> CSV/JSON exists but analyzer cannot canonicalize metrics
ncu_kernel_replay_failed -> kernel launch ran outside profiler range or replay allocation failed
```

## Required Artifacts

Always preserve these files when available:

- `ncu_probe_status.json`
- `ncu_probe_stdout.log`
- `ncu_probe_metrics.csv`
- `profile_summary.json`
- benchmark JSON used to seed the probe

Record the failure class and exact short reason in experiment memory or report text.

## Permission Triage

For `ERR_NVGPUCTRPERM`:

1. Check whether `ncu` exists.
2. Check `/proc/driver/nvidia/params` for `RmProfilingAdminOnly`.
3. Check process capabilities for `cap_sys_admin` and `cap_perfmon`.
4. Do not assume `sudo` fixes container-level driver restrictions.
5. Fall back to non-NCU evidence if counters remain blocked.

Useful commands:

```bash
command -v ncu || true
grep -i 'RmProfilingAdminOnly\|RestrictProfiling' /proc/driver/nvidia/params 2>/dev/null || true
capsh --print 2>/dev/null | sed -n '1,25p' || true
```

## Child Process Triage

If NCU says no kernels were profiled:

- Add `--target-processes all` when the workload launches child processes.
- Prefer prebuilding torch extensions before profiling.
- Use `--profile-from-start off` plus `cudaProfilerStart/Stop` around exactly one launch.
- Confirm the probe log shows the profiler-bracketed launch completed.

## Strategy Selection Without NCU

When true counters are unavailable, query strategy using all substitute evidence:

1. Proxy profile from benchmark summary.
2. Microbench summary and per-batch winner split.
3. PTX/SASS disasm delta and signals.
4. Experiment memory, especially correctness failures and batch regressions.
5. Local docs/skills retrieval using the proxy bottleneck and failure class.

Recommended planner input:

```text
profile_signals + ncu_failure_class + microbench_feedback + disasm_feedback + experiment_memory
```

## Fallback Signal Mapping

Use these substitutions when NCU metrics are missing:

```text
benchmark geomean improves but one batch regresses -> batch_regime_specialization
microbench winners differ by batch -> D10 or gated regime tuning
shared ldst/barrier increases in disasm -> avoid broad D03/D04 shared staging
global ldst increases with slowdown -> reject register-trim reload paths
local ldst appears in disasm -> try D11 register pressure control
D05 correctness fails by small BF16 LSB -> treat as numerical path risk, not pure perf risk
```

## Decision Rules

- Do not stop because NCU failed.
- Do not accept a strategy solely because proxy profile says memory-bound.
- Prefer control-variable experiments over large source rewrites after NCU failure.
- Require per-batch acceptance gates to protect against noise in sub-0.02 ms kernels.
- If shared-memory strategies are selected by KB, first run a D04-lite or tiny tile control rather than full shared staging.

## Good Output

Each NCU-failure-guided decision should state:

- NCU failure class and evidence.
- Substitute evidence used.
- Chosen next strategy and why alternatives were demoted.
- Expected risk and validation command.
- Whether lineage should remain unchanged until benchmark passes.
