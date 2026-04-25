# Fused-MoE M23a Compatibility Candidate Report

created_at: 2026-04-25T09:56:48
task: moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048

## Candidate

Strategy: M23a_t1_fast_generic_fallback

Candidate JSON:
/root/mlsys_flashinfer_challenge/smoke_dataset/solutions/torch_compile_moe/moe_codex_20260425_m23a_t1_fast_generic_fallback.json

Change:
- Keeps M22b fast path when `seq_len == 1`.
- Adds a `T > 1` fallback based on M19a generic selected-slot path.
- This is intended as a compatibility bridge for full workloads, not as a speed improvement on smoke.

## Smoke Result

| candidate | baseline | seq_len | baseline_ms | candidate_ms | speedup | max_abs | matched_ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M23a | M22b | 1 | 0.193805 | 0.194778 | 0.995006 | 0.0 | 1.0 |

## Full Workload Status

Full correctness still cannot be verified because `mlsys26-contest/blob/workloads/moe/.../*.safetensors` are Git LFS pointer files and `git lfs pull --include='blob/workloads/moe/**'` fails DNS resolution for `cas-bridge.xethub.hf-mirror.org`.

## Decision

Hold as compatibility candidate. Do not update production incumbent: `commit_0016 / M22b` remains faster for smoke and current verified workload. M23a is useful once full LFS blobs are available.
