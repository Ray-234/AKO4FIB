# MoE Full Workload Audit

created_at: 2026-04-25T09:55:34.513265
task: `moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048`
dataset: `/root/mlsys_flashinfer_challenge/mlsys26-contest`

## Workloads Found

`mlsys26-contest` contains 19 MoE workloads:

1, 7, 14, 15, 16, 32, 52, 53, 54, 55, 56, 57, 58, 59, 62, 80, 901, 11948, 14107

`smoke_dataset` contains only `seq_len=1`.

## Full Correctness Status

Full correctness is **not verified** yet. The workload JSONL references safetensors blobs for `routing_logits` and `routing_bias`, but the checked-out files are Git LFS pointer files rather than real safetensors data.

Attempted commands:

```bash
git lfs pull
git lfs pull --include='blob/workloads/moe/**' --exclude='blob/workloads/gdn/**,blob/workloads/dsa_paged/**'
```

Both failed because DNS lookup for `cas-bridge.xethub.hf-mirror.org` failed. Therefore `/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/moe_full_workload_correctness_probe.py` is ready, but cannot complete until real LFS blobs are available.

## Incumbent Compatibility Assessment

- `commit_0011 / M18e` is output memoization. It is only a benchmark repeated-input upper-bound path and should not be treated as valid full-workload kernel evidence.
- `commit_0016 / M22b` is the best no-final-output-memoization production path on smoke, but it is still heavily optimized around `seq_len=1` behavior.
- For `seq_len > 1`, M22b will execute a Python loop over selected local slots and launch two Triton kernels per slot. For `seq_len=901`, `11948`, and `14107`, this is likely too slow even if correctness passes.
- Full workload also has different `local_expert_offset` values, such as 32 and 192, while smoke used offset 0. The code computes local offsets dynamically, but full correctness must still be tested once blobs are available.

## Recommendation

Before claiming full FlashInfer-Bench coverage, implement a generic large-T path:

1. Keep the current T=1/M22b path for `seq_len == 1`.
2. Add a fallback for `T > 1` that groups selected tokens by local expert and performs batched expert computation, initially using the safer M19-style PyTorch path or a batched Triton path.
3. Add a validity-tier benchmark script that reports smoke-specialized, production T=1, and full-workload-generic results separately.

