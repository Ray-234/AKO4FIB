# Skill: FlashInfer-Bench Score Estimation

## Score

```text
speedup = FlashInfer_baseline_latency / candidate_latency
```

## GDN Track

```text
GDN_score = (decode_score + prefill_score) / 2
```

## Warning

4090 pseudo-score is not official. Official ranking depends on B200 workloads and FlashInfer baseline.
