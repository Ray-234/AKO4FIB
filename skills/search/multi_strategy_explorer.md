# Skill: Multi-Strategy Explorer

## Purpose

Run several independent or hybrid kernel optimization candidates through the same benchmark gate, rank them by correctness and speedup, then optionally retest and append results to the search tree.

Use this when a single strategy lane is too slow or when profile/proxy evidence supports multiple plausible branches, for example D03 reuse, D05 vectorized state IO, D10 batch specialization, and hybrid variants.

## Candidate Design

- Keep each candidate as a complete FlashInfer-Bench solution JSON.
- Encode the strategy lineage in the candidate name and explorer `--candidate STRATEGY:path` label.
- Prefer disjoint strategy lanes first; only hybridize after both parent strategies have a clear non-overlapping benefit or a plausible corrective interaction.
- Do not accept source-equivalent candidates, correctness failures, or single-batch wins with severe batch regression.
- For memory-bound decode, include at least one reuse/coalescing lane, one occupancy/register lane, and one batch-regime lane when time allows.

## Tool

Use `agent/run_multi_strategy_explorer.py`.

Example:

```bash
python3 agent/run_multi_strategy_explorer.py \
  --framework-root /root/mlsys_flashinfer_challenge/ako4all_v2_framework \
  --workspace /root/mlsys_flashinfer_challenge \
  --task gdn_decode_qk4_v8_d128_k_last \
  --baseline-solution gdn_decode_codex_20260424_232214_d10_batch_regime_w16_w4 \
  --candidate D03:/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/cuda_gdn/candidate_d03.json \
  --candidate D05:/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/cuda_gdn/candidate_d05.json \
  --candidate D10_D03:/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/cuda_gdn/candidate_hybrid.json \
  --batch-sizes 1,8,32 \
  --warmup 3 \
  --iters 40 \
  --repeats 2 \
  --retest-top-k 1 \
  --retest-repeats 3 \
  --min-accept-speedup 1.005 \
  --min-batch-speedup 0.99 \
  --update-search-tree
```

## Output Interpretation

- `multi_strategy_summary.json` is the machine-readable result packet.
- `MULTI_STRATEGY_REPORT_CN.md` is the human review report with ranking and batch tables.
- `recommended_commit_candidate` is only populated when the final metrics pass correctness, geomean threshold, and per-batch regression threshold.
- Treat primary-only wins as candidates for retest, not as commit-ready evidence, when the margin is small or timing variance is high.

## Hybrid Policy

- Hybridize only two ideas at first; avoid stacking many changes because failure attribution becomes unclear.
- A hybrid should have a concrete interaction hypothesis, such as D10 selecting a batch regime where D03 has lower reuse overhead.
- If a hybrid regresses while both parents pass, split it into narrower gates by batch or row tile before abandoning the idea.
- If both parents fail for the same reason, do not hybridize them unless the hybrid directly removes that shared failure mode.

## Search Tree Policy

- Use `--update-search-tree` for completed benchmark attempts so failures are remembered.
- Do not update lineage automatically from explorer output; use the recommended candidate as a commit proposal and review the report first.
- Preserve the current incumbent as `--baseline-solution` unless intentionally comparing against an intermediate branch.
