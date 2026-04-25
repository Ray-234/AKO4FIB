You are choosing one safe candidate branch for FlashInfer-Bench GDN decode.
        Return JSON only.

        Task:
        - task: `gdn_decode_qk4_v8_d128_k_last`
        - current baseline/incumbent: `gdn_decode_codex_20260424_184701_fma_launchbounds_balance`
        - current strategy hint: `d10_batch_regime_specialization`
        - current hypothesis: Root bottleneck is `memory_bound_state_traffic` and current parent is `gdn_decode_codex_20260424_184701_fma_launchbounds_balance`. Use profile-doc selected strategy `d10_batch_regime_specialization` to preserve the task contract while changing only the allowed kernel body. Current search tree has 11 nodes and history has 10 entries; no prior memory.  Strategy planner selected `d10_batch_regime_specialization` / `D10` from profile signals ['low_l2_reuse', 'low_occupancy', 'memory_bound'] after excluding used strategies ['d01_one_kernel_full_step_fusion', 'd02_k_last_thread_mapping', 'flashinfer_bench_contract', 'fma_launchbounds', 'fma_launchbounds_warp8_recovery', 'fma_update', 'gdn_decode_memory_bound_state_fusion', 'k_last_thread_mapping', 'launch_bounds', 'warp_row_mapping']. Rationale: ['manifest primary bottleneck is memory-bound state traffic', 'retrieved 6 supporting markdown/KB snippets', 'microbench bias +6.50: rows_per_block control shows different winners across batch regimes | d03_gva_reuse helps small/medium batch but regresses large batch']. Success means compile passes, correctness stays within tolerance, and measured latency beats the baseline geomean.
        - preserve official contract, dtypes, output/new_state semantics, and k-last state layout
        - prefer correctness-preserving candidates first
        - include a mutation id or DocPack concept in the hypothesis when possible
        - do not repeat a previously failed source-equivalent pattern unless the profile or benchmark evidence changed
        - follow `strategy_plan.selected_strategy` from the branch packet when present
        - treat `strategy_plan.used_strategy_ids` / `forbidden_strategy_ids` as high-level strategies that must not be selected again
        - retaining existing correct code as scaffolding is allowed, but the new mutation surface must be different from the forbidden strategy ids

        Allowed bases:
        - gdn_decode_cuda_warp4
        - gdn_decode_cuda_warp8
        - gdn_decode_cuda_warp16

        Allowed transforms:
        - fma_update
        - launch_bounds
        - fast_exp
        - d02_k_last_thread_mapping
        - d03_gva_reuse
        - d04_smem_swizzle_state_tile
        - d05_vectorized_state_rw
        - d06_prefetch_double_buffer
        - d07_persistent_decode_scheduler
        - d08_warp_specialization
        - d09_output_accum_fusion
        - d10_batch_regime_specialization
        - d11_register_pressure_control

        Source-generation rule:
        - For `fma_update`, `launch_bounds`, and `fast_exp`, you may omit `source_replacement`; the framework can apply them mechanically.
        - For D02-D11 DocPack transforms, include `source_replacement` with the complete CUDA/C++ source for the solution JSON.
        - Preserve the Python extension contract exactly: includes, `void run(...)`, tensor order, dtype semantics, output/new_state semantics, k-last state layout, and `PYBIND11_MODULE`.
        - Keep the source focused and compileable; do not include Markdown fences inside `source_replacement`.

        Return exactly:
        {
          "variants": [
            {
              "name_suffix": "short_snake_case",
              "base": "gdn_decode_cuda_warp8",
              "transforms": ["fma_update"],
              "hypothesis": "Observation -> Bottleneck hypothesis -> Evidence -> Mutation -> Expected metrics -> Risks -> Validation plan; include relevant Dxx/Sxx id when applicable."
            }
          ]
        }

        Branch packet excerpt:
        {
  "branch_id": "branch_20260424_231957",
  "task": "gdn_decode_qk4_v8_d128_k_last",
  "target_gpu": {
    "name": "B200",
    "sm": "sm_100a"
  },
  "parent_variant": "gdn_decode_codex_20260424_184701_fma_launchbounds_balance",
  "strategy": "d10_batch_regime_specialization",
  "strategy_plan": {
    "created_at": "2026-04-24T23:19:57.471862",
    "task": "gdn_decode_qk4_v8_d128_k_last",
    "phase": "profile_doc_strategy_selection",
    "latest_profile_source": "heuristic_proxy_from_benchmark",
    "profile_bottleneck": "memory_bound",
    "profile_signals": [
      "low_l2_reuse",
      "low_occupancy",
      "memory_bound"
    ],
    "disasm_feedback": {
      "recent_count": 8,
      "signal_counts": {},
      "rejected_signal_counts": {},
      "kept_signal_counts": {},
      "examples": {}
    },
    "microbench_feedback": {
      "created_at": "2026-04-24T23:19:57.003306",
      "task": "gdn_decode_qk4_v8_d128_k_last",
      "baseline_solution": "gdn_decode_codex_20260424_184701_fma_launchbounds_balance",
      "matrix_entry_count": 6,
      "control_results": {
        "rows_per_block": {
          "variant_count": 3,
          "valid_count": 3,
          "best_valid_candidate": "gdn_decode_cuda_warp4",
          "best_valid_geomean_speedup": 1.0193459959254432
        },
        "reduction_path": {
          "variant_count": 1,
          "valid_count": 1,
          "best_valid_candidate": "gdn_decode_cuda_parallel",
          "best_valid_geomean_speedup": 0.7189803492663444
        },
        "gva_reuse": {
          "variant_count": 1,
          "valid_count": 1,
          "best_valid_candidate": "gdn_decode_codex_20260424_211025_d03_gva_reuse_pair_tile_fix1",
          "best_valid_geomean_speedup": 0.9632154987596608
        },
        "vectorized_state_io": {
          "variant_count": 1,
          "valid_count": 0,
          "best_valid_candidate": null,
          "best_valid_geomean_speedup": null
        }
      },
      "strategy_bias": {
        "d10_batch_regime_specialization": {
          "score_delta": 6.5,
          "reason": "rows_per_block control shows different winners across batch regimes | d03_gva_reuse helps small/medium batch but regresses large batch",
          "evidence": "{\"1\": \"16\", \"8\": \"4\", \"32\": \"4\"} | gdn_decode_codex_20260424_211025_d03_gva_reuse_pair_tile_fix1"
        },
        "d11_register_pressure_control": {
          "score_delta": 1.0,
          "reason": "rows_per_block control suggests launch/register tuning remains active",
          "evidence": "best rows_per_block candidate=gdn_decode_cuda_warp4"
        },
        "d03_gva_reuse": {
          "score_delta": -0.8,
          "reason": "microbench best candidate is still below baseline geomean",
          "evidence": "gdn_decode_codex_20260424_211025_d03_gva_reuse_pair_tile_fix1"
        },
        "d05_vectorized_state_rw": {
          "score_delta": -1.2,
          "reason": "microbench family had no correctness-passing candidate",
          "evidence": "gdn_decode_codex_20260424_204421_d05_vectorized_state_rw_fix3"
        }
      },
      "recommendations": [
        "rows_per_block winners differ by batch; favor D10 batch-regime specialization",
        "d03_gva_reuse shows strong batch split; favor D10 over standalone rollout",
        "d05_vectorized_state_rw family failed correctness in microbench"
      ]
    },
    "injected_strategy_ids": [
      "d02_k_last_thread_mapping",
      "flashinfer_bench_contract",
      "k_last_thread_mapping",
      "warp_row_mapping"
    ],
    "attempted_strategy_ids": [
      "d01_one_kernel_full_step_fusion",
      "fma_launchbounds",
      "fma_update",
      "gdn_decode_memory_bound_state_fusion",
      "launch_bounds"
    ],
    "committed_strategy_ids": [
      "d01_one_kernel_full_step_fusion",
      "fma_launchbounds",
      "fma_launchbounds_warp8_recovery",
      "fma_update",
      "gdn_decode_memory_bound_state_fusion",
      "launch_bounds"
    ],
    "used

        Profile hint:
        {
  "task": "gdn_decode_qk4_v8_d128_k_last",
  "created_at": "2026-04-24T18:49:16.912313",
  "source": "heuristic_proxy_from_benchmark",
  "profile_ok": true,
  "requires_true_ncu": true,
  "bottleneck": "memory_bound",
  "metrics": {
    "dram_throughput_pct": 0.92,
    "occupancy": 0.48,
    "eligible_warps_per_cycle": 3.1,
    "l2_hit_rate": 0.58
  },
  "recommendations": [
    "Prioritize state layout, vectorized state IO, and coalesced access.",
    "If small-batch latency is weak, try persistent scheduling or launch-overhead reductions."
  ],
  "benchmark_ref": "/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/cuda_gdn/gdn_decode_codex_20260424_184701_fma_launchbounds_balance.json",
  "true_ncu_probe_status": {
    "created_at": "2026-04-24T18:49:16.911992",
    "status": "ncu_not_found"
  },
  "seeded_from_incumbent_commit": "commit_0006",
  "seeded_from_incumbent_solution": "gdn_decode_codex_20260424_184701_fma_launchbounds_balance"
}

        Relevant skills:
        [/root/mlsys_flashinfer_challenge/ako4all_v2_framework/skills/workflow/init_base_strategy_injection.md]
# Skill: Init Base Strategy Injection

## Applies When

- A new FlashInfer task is being onboarded.
- The current baseline is not yet contract-stable.
- The agent is still in the initialization half of the dual workflow.

## Goal

Build a correct, debuggable, strategy-injected root baseline before any broad search or aggressive optimization begins.

## Mandatory Order

1. Contract digest
2. Knowledge retrieval
3. Bottleneck model
4. Minimal strategy injection
5. Linear debug loop
6. Static and behavioral verification
7. Root lineage commit

## Contract Digest

Before touching code, write down:

- official task name
- input/output tensors and dtypes
- destination-passing signature
- layout constraints
- state semantics
- forbidden changes

If any of those are unclear, stop and retrieve docs first.

## Knowledge Retrieval

Use `retrieve_docs.py` with at least three query shapes:

1. contract/layout query
2. hardware/bottleneck query
3. implementation-style query

Examples:

```text
gdn decode contract k_last output new_state dtype
b200 sm100 memory bound state traffic occupancy
warp row mapping launch bounds reduction correctness
```

## Self-Reflection Checklist

Before the first patch, answer:

1. What must stay unchanged?
2. What is the smallest patch that makes the intended strategy visible?
3. What source markers will prove the strategy was injected?
4. What benchmark or verifier outcome will invalidate the patch?
5. If build fails, how do we shrink the surface again?

## Strategy Injection Rules

- Inject one clear idea, not a bundle of unrelated changes.
- Prefer code markers that can be statically verified.
- Prefer a conservative baseline over an impressive but fragile rewrite.
- Do not jump to CUTLASS/CuTe unless the task shape and bottleneck justify it.

## Whe

[/root/mlsys_flashinfer_challenge/ako4all_v2_framework/skills/workflow/ncu_guided_micro_tuning.md]
# Skill: NCU-Guided Micro Tuning

## Applies When

- The task already has a contract-stable baseline.
- Correctness passes.
- The agent is in the second half of the dual workflow.

## Goal

Use benchmark plus NCU or proxy-profile evidence to drive narrow, reversible optimization steps.

## Loop

1. Read benchmark and profile
2. Name the bottleneck class
3. Pick one narrow hypothesis
4. Limit the patch surface
5. Re-run correctness and benchmark
6. Compare before/after profile
7. Distill a lesson

## Bottleneck To Action Map

```text
memory_bound -> reduce traffic, fix layout, vectorize loads/stores
latency_bound -> reduce launch overhead, synchronization, small-batch fixed cost
register_bound -> reduce fragments, unroll, temporary state
tensor_core_underuse -> matrixize or retile only if workload is large enough
```

## B200 / SM100 Priorities

Read these first:

- DRAM throughput
- L2 hit rate
- SM throughput
- eligible warps per cycle
- registers per thread
- occupancy

Then ask:

1. Is the kernel actually bandwidth-bound?
2. Is TMA or Tensor Core relevant to this shape?
3. Is the problem really memory traffic, or just low occupancy?
4. Is the candidate too large for a clean attribution?

## Micro-Tuning Rules

- One hypothesis per attempt.
- Keep the same contract unless the branch is explicitly a repair branch.
- Prefer directional evidence over noisy speedup spikes.
- Re-profile after meaningful changes, not after every cosmetic tweak.

## Query Templates

```text
b200 ncu dram throughput l2 hit rate occupancy
sm100 tensor core tma warp specialization tile scheduling
shared memory bank conflict swizzle register pressure occupancy
cutlass cute epilogue fusion grouped gemm persistent kernel
```

## When To Escalate

Escalate from small patching to bigger rewrites onl

[/root/mlsys_flashinfer_challenge/ako4all_v2_framework/skills/operator/gdn_decode_memory_bound.md]
# Skill: GDN Decode Memory-Bound Optimization

## Applies When

- Operator is `gdn_decode_qk4_v8_d128_k_last`.
- State layout is `[B,H,V,K]`.
- State dtype is FP32.
- Latency scales strongly with batch size.

## Trigger Signals

- DRAM throughput is high.
- B=64/B=128 become much slower than small B.
- Tensor Core utilization is irrelevant.

## Recommended Actions

1. Fuse full single-token state update in one kernel.
2. Read state once and write new_state once.
3. Use warp-row mapping for K=128 state rows.
4. Sweep `ROWS_PER_BLOCK = 4,8,16`.
5. Move to state layout/compression only after row mapping is stable.

## Anti-Patterns

- Splitting `old_v`, state update, and output into separate kernels.
- Treating decode as a GEMM-first problem.
- Thread-0 K reduction as final implementation.
- Changing official output dtype.

## Verification

- FlashInfer-Bench smoke correctness.
- Decode B sweep: `1,2,4,8,16,32,64,128`.
- Compare against FlashInfer decode baseline.
- Check output and new_state against naive CUDA on random inputs.

## Useful rg Queries

```text
warp shuffle reduction
coalesced global memory
memory bound kernel
```


[/root/mlsys_flashinfer_challenge/ako4all_v2_framework/skills/operator/gdn_decode_warp_row_mapping.md]
# Skill: GDN Decode Warp-Row Mapping

## Applies When

- GDN decode state row has K=128.
- One output value dimension corresponds to one state row.

## Strategy

Use one warp per state row:

```text
32 lanes * 4 K elements = 128 K elements
```

Each warp computes:

```text
old_v = warp_sum(k * old_state)
new_state = old_state - k * old_v + k * new_v
output = warp_sum(q * new_state)
```

## Required Code Markers

```text
WARP_SIZE
ROWS_PER_BLOCK
warp_sum
lane
warp
```

## Common Bugs

- Wrong `hv -> qh/kh` mapping.
- Writing `[K,V]` while official state is `[V,K]`.
- Using incorrect warp mask.
- Accidentally changing `new_state` dtype.

## Verification

- Static marker verification.
- Structural check: no thread-0 serial reduction.
- Behavioral check: B=16/B=32 improve over naive.


[/root/mlsys_flashinfer_challenge/ako4all_v2_framework/skills/operator/gdn_agent_mutation_catalog.md]
# Skill: GDN Agent Mutation Catalog

Use this skill when proposing or reviewing GDN kernel mutations for FlashInfer-Bench.

## Required Reasoning Card

Every branch must include:

```text
Observation -> Bottleneck hypothesis -> Evidence -> Mutation -> Expected metrics -> Risks -> Validation plan
```

Reject candidates that do not explain why the mutation should move a measured metric.

## Code Generation Mode

Use mechanical transforms (`fma_update`, `launch_bounds`, `fast_exp`) only for very small safe changes.
For DocPack mutations D02-D11, the sub-agent should return `source_replacement` containing the complete CUDA/C++ source for the solution JSON. The replacement must preserve:

- the `void run(...)` signature and tensor order;
- output/new_state semantics: output is computed from the updated state;
- k-last state layout;
- q/k GVA reuse and bf16/float accumulation rules;
- `PYBIND11_MODULE` binding.

## Anti-Loop Planning Rule

Before implementing a candidate, read the branch packet's `strategy_plan`:

- Use the selected new strategy, not a strategy from `used_strategy_ids`.
- If a strategy was already injected during initialization or committed in lineage, treat it as scaffolding only, not as the optimization target.
- Query docs/skills/prompts for the selected strategy and cite the retrieved evidence in the hypothesis.
- If the selected strategy requires `source_replacement`, return a complete source; do not downgrade it to a repeated mechanical transform.

## Decode Priority

1. `D01_one_kernel_full_step_fusion`: keep decay, old_v, delta update, updated-state output, and state writeback in one kernel.
2. `D02_k_last_thread_mapping`: map lanes along contiguous K for `[B, HV, V, K]` state and preserve coalesced state IO.
3. `D09_output_accumulate_during_update`: compute output partial from `state_new` in the update loop to avoid rereading updated state.
4. `D10_batch_regime_specialization`: treat small, medium, and large batch as different regimes; do not accept a candidate that only wins one regime unless the target score weights it.
5. `D11_register_pressure_control`: use launch bounds, fewer concurrent rows, or reduced accumulators when spills or low o

[/root/mlsys_flashinfer_challenge/ako4all_v2_framework/skills/hardware/sm100_tensor_core_and_tma.md]
# Skill: SM100 Tensor Core And TMA

## Applies When

- The target device is B200 / SM100.
- The candidate is thick enough to consider Tensor Core or TMA usage.

## Tensor Core Guidance

Tensor Core paths are best when:

- the problem is matrix-like
- tiles are thick enough
- data movement can be staged efficiently
- register pressure does not crush occupancy

Tensor Core paths are usually poor when:

- the kernel is dominated by tiny recurrent steps
- state traffic dominates compute
- launch overhead matters more than math throughput

## TMA Guidance

TMA is attractive when:

- loads are regular
- tiles are large and reused
- the kernel can overlap movement with compute

TMA is less attractive when:

- the tile is tiny
- indexing is highly irregular
- the kernel lifetime is too short to amortize setup cost

## Warp Specialization

Warp specialization can help when:

- one warp can stage data
- another warp can compute
- synchronization cost is controlled

It can hurt when:

- the kernel is already occupancy-limited
- control flow becomes too fragmented

## Query Hints

```text
sm100 tma async pipeline warp specialization
b200 tensor core tile shape register pressure occupancy
```


[/root/mlsys_flashinfer_challenge/ako4all_v2_framework/skills/hardware/ncu_metric_thresholds_b200.md]
# Skill: NCU Metric Thresholds B200

## Use As Heuristics, Not As Law

These thresholds are meant to classify direction, not replace real profiling judgment. Calibrate them on the actual B200 environment.

## Metrics To Read First

- `dram_throughput_pct`
- `l2_hit_rate`
- `sm_throughput_pct`
- `eligible_warps_per_cycle`
- `registers_per_thread`
- `occupancy`

## Heuristic Interpretation

### `dram_throughput_pct`

- high and rising with batch: usually traffic-bound
- low with poor speed: likely not a raw bandwidth problem

### `l2_hit_rate`

- low: layout or reuse issue
- moderate but unstable: tiling or residency issue

### `sm_throughput_pct`

- high with low DRAM: compute-side opportunity
- low with high DRAM: memory-side limiter

### `eligible_warps_per_cycle`

- low: dependency chain, latency hiding weakness, or occupancy problem

### `registers_per_thread`

- high: watch for occupancy collapse

### `occupancy`

- very low: do not ignore launch shape, fragments, and temporary storage

## Action Mapping

```text
high dram + low sm -> fix traffic first
low l2 -> remap layout or improve reuse
high regs + low occupancy -> reduce fragment count or unroll
low eligible warps -> reduce dependencies or improve scheduling
```


[/root/mlsys_flashinfer_challenge/ako4all_v2_framework/skills/hardware/b200_ncu_interpretation.md]
# Skill: B200 NCU Interpretation

## Applies When

- Candidate passed correctness but performance result needs explanation.

## Rules

- High DRAM throughput plus latency scaling with B means memory-bound.
- High barrier stalls means reduce block-wide sync.
- High registers/thread plus low occupancy means register pressure.
- Low L2 hit rate means layout/coalescing issue.
- Low eligible warps/cycle needs scheduler and dependency analysis.

## Recommended Next Actions

```text
memory-bound -> state layout or compression
barrier-bound -> warp-level reduction
register-bound -> reduce unroll/fragments
coalescing issue -> remap thread/data layout
```


[/root/mlsys_flashinfer_challenge/ako4all_v2_framework/skills/debugging/flashinfer_bench_correctness_debug.md]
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


[/root/mlsys_flashinfer_challenge/ako4all_v2_framework/skills/flashinfer_bench/gdn_task_contract.md]
# Skill: GDN Task Contract

For FlashInfer-Bench GDN tasks, preserve:

1. destination-passing function contract
2. official output dtype and state dtype
3. k-last state layout
4. state semantic correctness across recurrent updates

Optimization must never silently change:

- output layout
- new_state layout
- gate interpretation
- sequence/state update semantics


        Relevant docs:
        [/root/mlsys_flashinfer_challenge/ako4all_v2_framework/docs/workflows/DUAL_WORKFLOW_INIT_AND_NCU_TUNING.md]
# Dual Workflow: Initialization Base And NCU-Guided Tuning

## Why Split The Workflow

Kernel optimization quality drops sharply when baseline repair, strategy injection, and aggressive tuning are mixed together.

AKO4ALL-v2 therefore uses two explicit phases:

1. initialization base
2. NCU-guided micro tuning

## Phase 1: Initialization Base

### Goals

- lock the task contract
- identify the first bottleneck model
- inject one or two foundational strategies
- create a root incumbent that is easy to debug

### Typical Work

- read task definition and baseline source
- retrieve contract and hardware snippets
- inject markers such as warp-row mapping or recurrent baseline ownership
- run build/runtime/correctness loops
- write strategy manifest and root lineage

### Success Condition

You are done only when:

- correctness is stable
- strategy markers are visible
- the baseline is a trustworthy parent for optimization

## Phase 2: NCU-Guided Micro Tuning

### Goals

- use evidence, not aesthetics
- map profile to one hypothesis at a time
- search with bounded branches

### Typical Work

- benchmark
- collect NCU or proxy-profile
- classify bottleneck
- choose a narrow patch surface
- re-run benchmark and compare deltas
- store lessons in lineage and memory

### Success Condition

The candidate must improve measured performance without violating correctness or contract boundaries.

## B200-Specific Guidance

- do not assume Tensor Core wins by default
- decode-like recurrent kernels are often traffic or latency bound
- use CUTLASS/CuTe only when the workload is thick enough
- use NCU to distinguish state traffic, occupancy collapse, and staging inefficiency

## CUTLASS/CuTe Placement

Good fits:

- fused-moe grouped GEMM
- DSA prefill block work
- GDN prefill chunked matr

[/root/mlsys_flashinfer_challenge/ako4all_v2_framework/docs/reference/cutlass/CUTLASS_CUTE_B200_NOTES.md]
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


[/root/mlsys_flashinfer_challenge/ako4all_v2_framework/docs/operators/gdn/GDN_B200_PLAYBOOK.md]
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


[/root/mlsys_flashinfer_challenge/ako4all_v2_framework/docs/operators/gdn/gdn_agent_init_docpack.md]
---
doc_id: gdn.agent_init.docpack.v1
version: 2026-04-24
language: zh-CN
target: FlashInfer-Bench MLSys NVIDIA Track / GDN on B200 SM100
source_material:
  - zhihu_article_1_state_bottleneck_and_optimization_path
  - zhihu_article_2_b200_roofline_toolchain_cute_cutile_triton
source_policy:
  - 原文观点必须保留；重复段落做语义去重，原始重复内容建议单独保存到 source_raw。
  - 原文中的性能数字、版本演进、带宽表，如果不是你们本地复现实测，应标记为 source_article_observation，不得当成硬件事实。
  - 官方任务契约、dtype、layout、signature、DPS、B200/SM100 资源限制必须以 FlashInfer-Bench/NVIDIA/CUTLASS 官方文档为准。
intended_use:
  - 给 LLM agent 做 GDN 算子初始化、瓶颈诊断、变异搜索、代码生成和结果复盘。
  - 本文不是最终 kernel 实现，而是 agent 初始知识包和变异空间约束。
---

# GDN on B200 Agent 初始化知识包

## 0. 给 agent 的一句话任务定义

你正在为 FlashInfer-Bench / MLSys NVIDIA Track 在 NVIDIA B200/SM100 上优化 Gated Delta Net（GDN）相关算子。GDN 的主要困难不是公式复杂，而是状态：decode 阶段是单 token 的 recurrent state read-modify-write，通常受 state 读写带宽、访存合并、launch/occupancy 和数值稳定性共同限制；prefill 阶段必须把 token-by-token recurrence 改写为 chunkwise / scan / block recurrence，才能获得足够并行度和更高算术强度。

你的优化目标不是盲目追求 Tensor Core 峰值，而是先判断当前 workload 是 memory-bound、latency-bound、occupancy-bound 还是 compute-bound，再选择对应变异。

---

## 1. Agent 行为总则

### 1.1 必须遵守的正确性规则

1. 更快但不正确的 kernel 记为零分。
2. FlashInfer-Bench 的 task contract 是最高优先级：shape、dtype、layout、signature、DPS、输出语义以官方定义为准。
3. GDN decode 的 output 使用更新后的 state，不能误用更新前 state。
4. gate、beta、state、initial_state/final_state 的 dtype 和 layout 不能随意改变；如果引入低精度 state，必须同步设计 dequant/requant、scale 存储和 tolerance 验证。
5. prefill 中 recurrent 与 chunked 形式即使数学等价，也可能因浮点结合顺序不同导致数值差异；必须做长期序列误差验证。
6. 对 k、gate、beta 的数值范围假设必须来自 task 数据或显式规范化，不能默认随机输入稳定。

### 1.2 每次变异必须输出的推理链

每次修改代码前，必须写出：

```text
Observation -> Bottleneck hypothesis -> Evidence -> Mutation -> Expected metrics -> Risks -> Validation plan
```

示例：

```text
Observation:
  gdn_decode_qk4_v8_d128_k_last 在 batch=256 时速度受限，NCU 显示 DRAM/SOL 高、Tensor Core 利用低。

Bottleneck hypothesis:
  单 token decode 每步必须读写 [B, HV, V, K] state，算术强度约 1 FLOP/byte，主要 memory-bound。

Evidence:
  state 为 FP32，qk4_v8 d128 每 batch item 的 state 大小为 8*128*128*4 = 524288 bytes；读+写约 1 MiB/token/batch。

Mutation:
  将 decay、old_v=k@state、v_new、outer update、output=q@state 融合到一个 state tile pass，避免中间 state 回写。

Expected metrics:
  DRAM bytes/token 降低或不增加；global load/store transaction 更接近理论；long_scoreboard 下降；register usage 可能上升。

Risks:
  output 可能用错 pre-update/post-update state；accumulator 过多导致 spill；向量化 load/store 可能 alignment 错误。

Validation:
  correctness small -> full workloads -> sanitizer -> benchmark repeats -> NCU on worst workload。
```

---

## 2. Source-of-truth：GDN 任务契约

### 2.1 统一公式

FlashInfer-Bench 的 GDN 公式应按如下形式理解：

```python
g = -exp(A_log) * softplus(a + dt_bias)   # log-space decay gate
beta = sigmoid(b)                         # update gate
state = state * exp(g)                    # decay old state
v_new = v - k @ state                     # prediction error / delta rule
v_new = v_new * beta                      # gated delta
state = state + k^T @ v_new               # outer-product state update
output = scale * q @ state                # output uses updated state
```

重要语义：

- `state` 是 recurrent hidden/KV state，不是普通 attention KV cache。
- `state = state * exp(g)` 在每个 token 对旧 state 做衰减。
- `v_new` 在官方公式里更接近 gated prediction error，而不是简单的 `beta*v + (1-beta)*old_v`。原博文中的混合写法可作为直觉，但实现时必须以 task reference 为准。
- `output` 使用更新后的 state。若为节省 pass 而提前计算 output，必须补上 outer update 对 output 的贡献。

### 2.2 Decode：gdn_decode_qk4_v8_d128_k_last

该 workload 的核心特征：

```yaml
definition: gdn_decode_qk4_v8_d128_k_last
stage: decode
model: qwen3-next
layout: k-last
fi_api: flashinfer.gdn.gated_delta_rule_decode
tp: 4

        Parent source excerpt:
        ```cuda

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>

namespace {

constexpr int NUM_Q_HEADS = 4;
constexpr int NUM_K_HEADS = 4;
constexpr int NUM_V_HEADS = 8;
constexpr int HEAD_SIZE = 128;
constexpr int ROWS_PER_BLOCK = 8;
constexpr int WARP_SIZE = 32;

__device__ __forceinline__ float bf16_to_float(const __nv_bfloat16 x) {
  return __bfloat162float(x);
}

__device__ __forceinline__ __nv_bfloat16 float_to_bf16(const float x) {
  return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float softplus_stable(float x) {
  if (x > 20.0f) return x;
  return log1pf(expf(x));
}

__device__ __forceinline__ float sigmoid_stable(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float x) {
  x += __shfl_down_sync(0xffffffff, x, 16);
  x += __shfl_down_sync(0xffffffff, x, 8);
  x += __shfl_down_sync(0xffffffff, x, 4);
  x += __shfl_down_sync(0xffffffff, x, 2);
  x += __shfl_down_sync(0xffffffff, x, 1);
  return __shfl_sync(0xffffffff, x, 0);
}

__global__ void
__launch_bounds__(ROWS_PER_BLOCK * WARP_SIZE, 2)
gdn_decode_warp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ state,
    const float* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ a,
    const float* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ b_gate,
    float scale,
    __nv_bfloat16* __restrict__ output,
    float* __restrict__ new_state,
    int B) {
  const int tid = threadIdx.x;
  const int lane = tid & (WARP_SIZE - 1);
  const int warp = tid >> 5;  // 0..7, one warp per V row

  const int row_group = blockIdx.x % (HEAD_SIZE / ROWS_PER_BLOCK);
  const int hv = (blockIdx.x / (HEAD_SIZE / ROWS_PER_BLOCK)) % NUM_V_HEADS;
  const int batch = blockIdx.x / ((HEAD_SIZE / ROWS_PER_BLOCK) * NUM_V_HEADS);
  if (batch >= B) return;

  const int v_dim = row_group * ROWS_PER_BLOCK + warp;
  if (v_dim >= HEAD_SIZE) return;

  const int qh = hv / (NUM_V_HEADS / NUM_Q_HEADS);
  const int kh = hv / (NUM_V_HEADS / NUM_K_HEADS);
  const int q_base = (((batch * 1 + 0) * NUM_Q_HEADS + qh) * HEAD_SIZE);
  const int k_base = (((batch * 1 + 0) * NUM_K_HEADS + kh) * HEAD_SIZE);
  const int v_base = (((batch * 1 + 0) * NUM_V_HEADS + hv) * HEAD_SIZE);
  const int gate_idx = batch * NUM_V_HEADS + hv;
  const int state_base = ((batch * NUM_V_HEADS + hv) * HEAD_SIZE + v_dim) * HEAD_SIZE;

  const float a_val = bf16_to_float(a[gate_idx]);
  const float b_val = bf16_to_float(b_gate[gate_idx]);
  const float x = a_val + dt_bias[hv];
  const float g = expf(-expf(A_log[hv]) * softplus_stable(x));
  const float beta = sigmoid_stable(b_val);

  float k_vals[4];
  float q_vals[4];
  float old_states[4];

  float old_v_partial = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int k_idx = lane + i * WARP_SIZE;
    const float k_val = bf16_to_float(k[k_base + k_idx]);
    const float q_val = bf16_to_float(q[q_base + k_idx]);
    const float old_state = g * state[state_base + k_idx];
    k_vals[i] = k_val;
    q_vals[i] = q_val;
    old_states[i] = old_state;
    old_v_partial += k_val * old_state;
  }

  const float old_v = warp_sum(old_v_partial);
  const float v_val = bf16_to_float(v[v_base + v_dim]);
  const float new_v = beta * v_val + (1.0f - beta) * old_v;

  float out_partial = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int k_idx = lane + i * WARP_SIZE;
    const float ns = fmaf(k_vals[i], new_v - old_v, old_states[i]);
    new_state[state_base + k_idx] = ns;
    out_partial += q_vals[i] * ns;
  }

  const float out = warp_sum(out_partial);
  if (lane == 0) {
    const int out_idx = ((batch * 1 + 0) * NUM_V_HEADS + hv) * HEAD_SIZE + v_dim;
    output[out_idx] = float_to_bf16(scale * out);
  }
}

}  // namespace

void run(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor state,
    torch::Tensor A_log,
    torch::Tensor a,
    torch::Tensor dt_bias,
    torch::Tensor b,
    double scale,
    torch::Tensor output,
    torch::Tensor new_state) {
  TORCH_CHECK(q.is_cuda(), "q must be CUDA");
  TORCH_CHECK(k.is_cuda(), "k must be CUDA");
  TORCH_CHECK(v.is_cuda(), "v must be CUDA");
  TORCH_CHECK(state.is_cuda(), "state must be CUDA");
  TORCH_CHECK(output.is_cuda(), "output must be CUDA");
  TORCH_CHECK(new_state.is_cuda(), "new_state must be CUDA");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(), "q/k/v must be contiguous");
  TORCH_CHECK(state.is_contiguous() && new_state.is_contiguous(), "state tensors must be contiguous");

  const int B = static_cast<int>(q.size(0));
  const dim3 grid(B * NUM_V_HEADS * (HEAD_SIZE / ROWS_PER_BLOCK));
  const dim3 block(ROWS_PER_BLOCK * WARP_SIZE);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  gdn_decode_warp8_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
      state.data_ptr<float>(),
      A_log.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
      dt_bias.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
      static_cast<float>(scale),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
      new_state.data_ptr<float>(),
      B);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &run, "Warp-per-row CUDA GDN decode for MLSys FlashInfer contest");
}

        ```