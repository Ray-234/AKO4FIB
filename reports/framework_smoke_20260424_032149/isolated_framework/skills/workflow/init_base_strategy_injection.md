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

## When CUTLASS/CuTe Is Premature

Do not force a CUTLASS/CuTe rewrite when:

- the kernel is still failing correctness
- the task is dominated by tiny recurrent decode steps
- the bottleneck model is not yet stable
- the contract has not been proven on the baseline path

## Output Artifacts

The initialization phase should leave behind:

- `strategy_manifest.json`
- `injection_plan.md`
- `strategy_lock.json`
- verifier output
- root search node
- root lineage entry

## Exit Condition

Initialization is complete only when:

- contract checks pass
- strategy markers are visible
- baseline path is debuggable
- later NCU-guided tuning can start from a stable incumbent
