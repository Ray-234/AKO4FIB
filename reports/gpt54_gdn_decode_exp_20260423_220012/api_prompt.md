Return JSON only.
You are choosing 3 CUDA optimization branches for FlashInfer-Bench `gdn_decode_qk4_v8_d128_k_last`.
Use model gpt-5.4 with xhigh reasoning. The kernel is memory-bound and uses one warp per K=128 state row.

Allowed bases:
- gdn_decode_cuda_warp4
- gdn_decode_cuda_warp8
- gdn_decode_cuda_warp16

Allowed transforms:
- fma_update
- launch_bounds
- fast_exp

Prefer correctness-preserving branches. Do not invent new transform names.
Return exactly:
{"variants":[{"name_suffix":"short_snake_case","base":"gdn_decode_cuda_warp8","transforms":["fma_update"],"hypothesis":"short reason"}]}