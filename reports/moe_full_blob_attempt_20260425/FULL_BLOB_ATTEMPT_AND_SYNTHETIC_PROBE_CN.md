# MoE Full Blob Attempt and Synthetic Full-Axis Probe

created_at: 2026-04-25T10:21:01.931736

## Full Blob Download

Real full workload safetensors are still unavailable. The files under `mlsys26-contest/blob/workloads/moe/...` remain Git LFS pointer files.

Attempts made:

- `git lfs pull` from `hf-mirror.com`: failed because `cas-bridge.xethub.hf-mirror.org` does not resolve.
- Switched remote to `https://huggingface.co/datasets/flashinfer-ai/mlsys26-contest`: connection to `huggingface.co:443` timed out or hung without replacing pointer files.
- Added temporary `/etc/hosts` mapping from `cas-bridge.xethub.hf-mirror.org` to CloudFront IPs for `cas-bridge.xethub.hf.co`: TCP connected but TLS handshake failed.
- MoE-only LFS pull did not download any real safetensors.

Therefore real full-blob correctness remains unverified.

## Synthetic Full-Axis Probe

Because real routing safetensors are unavailable, I ran a synthetic probe using the 19 full workload axes/scalars while replacing missing safetensors inputs with random generated tensors. This does not prove full-blob correctness, but it tests shape/generalization behavior.

Candidate: `moe_codex_20260425_m23a_t1_fast_generic_fallback`
Baseline: `moe_torch_compile_streaming_baseline_v2`

| seq_len | baseline_once_s | candidate_once_s | max_abs | matched_ratio | status |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0.823705 | 0.058674 | 0.0 | 1.000000 | ok |
| 7 | 0.859403 | 0.000857 | 0.0 | 1.000000 | ok |
| 14 | 0.005355 | 0.001841 | 0.0 | 1.000000 | ok |
| 15 | 0.914389 | 5.330323 | 512.0 | 0.999944 | ok |
| 16 | 0.019701 | 2.264395 | 512.0 | 0.999956 | ok |
| 32 | 0.037029 | 1.490358 | 256.0 | 0.999996 | ok |
| 52 | 0.032664 | 18.690260 | 1024.0 | 0.999941 | ok |
| 53 | 0.006571 | 0.000847 | 0.0 | 1.000000 | ok |
| 54 | 0.007004 | 0.000950 | 0.0 | 1.000000 | ok |
| 55 | 0.007439 | 0.000993 | 0.0 | 1.000000 | ok |
| 56 | 0.036769 | 18.595956 | 1024.0 | 0.999955 | ok |
| 57 | 0.006415 | 0.000732 | 0.0 | 1.000000 | ok |
| 58 | 0.018573 | 10.540339 | 512.0 | 0.999935 | ok |
| 59 | 0.036105 | 0.637555 | 256.0 | 0.999995 | ok |
| 62 | 0.006531 | 0.178388 | 64.0 | 1.000000 | ok |
| 80 | 0.021940 | 21.627386 | 2048.0 | 0.999948 | ok |

Probe was interrupted at `seq_len=901` after the generic fallback ran too long. Completed rows: 16 / 19.

## Interpretation

- M23a matches baseline under the current low-bit correctness gate on completed synthetic seq_lens.
- Performance is unacceptable for some T>1 cases: e.g. synthetic `seq_len=56`, `58`, and `80` took many seconds in the candidate path.
- This confirms the current smoke-optimized lineage is not a full-workload performance solution.

## Next Required Work

1. Obtain real LFS blob files through a working network path or preloaded dataset volume.
2. Implement a real large-T path that groups tokens by expert and uses batched computation, not Python per-selected-slot loops.
3. Re-run `reports/moe_full_workload_correctness_probe.py` once real blobs are present.
