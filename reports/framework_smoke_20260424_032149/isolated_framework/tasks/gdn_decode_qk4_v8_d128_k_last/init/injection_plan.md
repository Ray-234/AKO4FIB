# Injection Plan: gdn_decode_qk4_v8_d128_k_last

Root solution: `gdn_decode_cuda_warp8`

## Bottleneck Model

- primary: `memory_bound_state_traffic`
- secondary: `['launch_overhead_small_batch', 'reduction_overhead']`

## Strategies
- `warp_row_mapping`: One warp owns one K=128 state row.
  markers: `['WARP_SIZE', 'ROWS_PER_BLOCK', 'warp_sum', 'lane', 'warp']`
- `flashinfer_bench_contract`: Keep official DPS run signature and output dtypes.
  markers: `['PYBIND11_MODULE', 'torch::Tensor output', 'torch::Tensor new_state']`

## Forbidden

- split state update into multiple kernels unless explicitly benchmarking that path
- change output dtype
- change new_state dtype
- change run signature
