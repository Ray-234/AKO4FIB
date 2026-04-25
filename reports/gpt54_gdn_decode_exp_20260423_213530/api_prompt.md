You are a CUDA kernel optimization subagent for FlashInfer-Bench GDN decode.

        Required model config:
        - model: gpt-5.4
        - reasoning effort: xhigh
        - store: false

        Task:
        - Optimize `gdn_decode_qk4_v8_d128_k_last` on a 4090 practice server, with B200 migration in mind.
        - Preserve the FlashInfer-Bench destination-passing signature, tensor dtypes, output shape, and k-last state layout.
        - The parent kernel uses one warp per K=128 state row.

        You must return JSON only, no markdown:
        {
          "variants": [
            {
              "name_suffix": "short_snake_case",
              "base": "gdn_decode_cuda_warp8",
              "transforms": ["fma_update"],
              "hypothesis": "why this should help"
            }
          ]
        }

        Allowed bases:
        - gdn_decode_cuda_warp4
        - gdn_decode_cuda_warp8
        - gdn_decode_cuda_warp16

        Allowed transforms:
        - fma_update: replace old_state - k*old_v + k*new_v with fmaf(k, new_v-old_v, old_state)
        - launch_bounds: add CUDA launch bounds for the fixed block size
        - fast_exp: use approximate __expf for gate exponentials

        Current benchmark summary:
        [
  {
    "batch_size": 1,
    "naive_ms": 0.011387360095977784,
    "parallel_ms": 0.011263999938964844,
    "warp4_ms": 0.011325119733810425,
    "warp8_ms": 0.011013120412826538,
    "warp16_ms": 0.011315200328826904,
    "flashinfer_ms": 0.016737279891967775,
    "naive_over_parallel": 1.0109517185441566,
    "parallel_over_warp4": 0.9946031656810557,
    "parallel_over_warp8": 1.0227800583970839,
    "parallel_over_warp16": 0.9954750787989479,
    "flashinfer_over_parallel": 1.4859090893697149,
    "flashinfer_over_warp4": 1.477889884201373,
    "flashinfer_over_warp8": 1.5197581851983148,
    "flashinfer_over_warp16": 1.4791854678283898,
    "parallel_over_flashinfer": 0.6729886822511967,
    "warp4_over_flashinfer": 0.6766403983747296,
    "warp8_over_flashinfer": 0.6579994171043132,
    "warp16_over_flashinfer": 0.6760477450255864,
    "parallel_vs_naive_output_max_abs": 0.00048828125,
    "parallel_vs_naive_state_max_abs": 1.71661376953125e-05,
    "warp4_vs_naive_output_max_abs": 3.814697265625e-06,
    "warp4_vs_naive_state_max_abs": 1.71661376953125e-05,
    "warp8_vs_naive_output_max_abs": 3.814697265625e-06,
    "warp8_vs_naive_state_max_abs": 1.71661376953125e-05,
    "warp16_vs_naive_output_max_abs": 3.814697265625e-06,
    "warp16_vs_naive_state_max_abs": 1.71661376953125e-05
  },
  {
    "batch_size": 2,
    "naive_ms": 0.012533760070800782,
    "parallel_ms": 0.011480159759521484,
    "warp4_ms": 0.011433440446853637,
    "warp8_ms": 0.011622400283813476,
    "warp16_ms": 0.011125919818878173,
    "flashinfer_ms": 0.015969280004501343,
    "naive_over_parallel": 1.091775753417147,
    "parallel_over_warp4": 1.0040861989779029,
    "parallel_over_warp8": 0.9877615190650343,
    "parallel_over_warp16": 1.031839159944533,
    "flashinfer_over_parallel": 1.3910329071210568,
    "flashinfer_over_warp4": 1.396716944364364,
    "flashinfer_over_warp8": 1.3740087774073457,
    "flashinfer_over_warp16": 1.4353222263389926,
    "parallel_over_flashinfer": 0.7188902540556313,
    "warp4_over_flashinfer": 0.7159646799123589,
    "warp8_over_flashinfer": 0.7277973885195457,
    "warp16_over_flashinfer": 0.6967076672049117,
    "parallel_vs_naive_output_max_abs": 0.0,
    "parallel_vs_naive_state_max_abs": 2.384185791015625e-05,
    "warp4_vs_naive_output_max_abs": 0.0,
    "warp4_vs_naive_state_max_abs": 2.574920654296875e-05,
    "warp8_vs_naive_output_max_abs": 0.0,
    "warp8_vs_naive_state_max_abs": 2.574920654296875e-05,
    "warp16_vs_naive_output_max_abs": 0.0,
    "warp16_vs_naive_state_max_abs": 2.574920654296875e-05
  },
  {
    "batch_size": 4,
    "naive_ms": 0.021155359745025634,
    "parallel_ms": 0.011499520540237427,
    "warp4_ms": 0.011289600133895874,
    "warp8_ms": 0.01109503984451294,
    "warp16_ms": 0.011274240016937255,
    "flashinfer_ms": 0.01787392020225525,
    "naive_over_parallel": 1.8396731995044417,
    "parallel_over_warp4": 1.0185941400804168,
    "parallel_over_warp8": 1.036455993073745,
    "parallel_over_warp16": 1.0199818810812733,
    "flashinfer_over_parallel": 1.5543187335257556,
    "flashinfer_over_warp4": 1.5832199537865494,
    "flashinfer_over_warp8": 1.6109829665095623,
    "flashinfer_over_warp16": 1.5853769456214624,
    "parallel_over_flashinfer": 0.643368685219176,
    "warp4_over_flashinfer": 0.631624176797623,
    "warp8_over_flashinfer": 0.6207390275309062,
    "warp16_over_flashinfer": 0.6307648176427868,
    "parallel_vs_naive_output_max_abs": 7.62939453125e-06,
    "parallel_vs_naive_state_max_abs": 2.288818359375e-05,
    "warp4_vs_naive_output_max_abs": 0.0009765625,
    "warp4_vs_naive_state_max_abs": 1.9073486328125e-05,
    "warp8_vs_naive_output_max_abs": 0.0009765625,
    "warp8_vs_naive_state_max_abs": 1.9073486328125e-05,
    "warp16_vs_naive_output_max_abs": 0.0009765625,
    "warp16_vs_naive_state_max_abs": 1.9073486328125e-05
  },
  {
    "batch_size": 8,
    "naive_ms": 0.038685760498046874,
    "parallel_ms": 0.011315519809722901,
    "warp4_ms": 0.011545599699020385,
    "warp8_ms": 0.011627520322799683,
    "warp16_ms": 0.012083200216293334,
    "flashinfer_ms": 0.0164300799369812,
    "naive_over_parallel": 3.4188230985911927,
    "parallel_over_warp4": 0.9800720711530466,
    "parallel_over_warp8": 0.973167063620177,
    "parallel_over_warp16": 0.9364671285066293,
    "flashinfer_over_parallel": 1.4519951547310797,
    "flashinfer_over_warp4": 1.4230598986014777,
    "flashinfer_over_warp8": 1.4130338611203694,
    "flashinfer_over_warp16": 1.359745733156553,
    "parallel_over_flashinfer": 0.6887075323506898,
    "warp4_over_flashinfer": 0.7027111093375319,
    "warp8_over_flashinfer": 0.7076971242622012,
    "warp16_over_flashinfer": 0.7354316146141316,
    "parallel_vs_naive_output_max_abs": 0.001953125,
    "parallel_vs_naive_state_max_abs": 2.09808349609375e-05,
    "warp4_vs_naive_output_max_abs": 0.001953125,
    "warp4_vs_naive_state_max_abs": 2.288818359375e-05,
    "warp8_vs_naive_output_max_abs": 0.001953125,
    "warp8_vs_naive_state_max_abs": 2.288818359375e-05,
    "warp16_vs_naive_output_max_abs": 0.001953125,
    "warp16_vs_naive_state_max_abs": 2.288818359375e-05
  },
  {
    "batch_size": 16,
    "naive_ms": 0.07370287895202637,
    "parallel_ms": 0.017049599885940552,
    "warp4_ms": 0.011463680267333985,
    "warp8_ms": 0.011192320585250855,
    "warp16_ms": 0.01105936050415039,
    "flashinfer_ms": 0.017956160306930542,
    "naive_over_parallel": 4.322850943429075,
    "parallel_over_warp4": 1.4872710585381355,
    "parallel_over_warp8": 1.5233301937766481,
    "parallel_over_warp16": 1.5416442821935432,
    "flashinfer_over_parallel": 1.0531719469697092,
    "flashinfer_over_warp4": 1.5663521563923084,
    "flashinfer_over_warp8": 1.6043286260574967,
    "flashinfer_over_warp16": 1.6236165102124938,
    "parallel_over_flashinfer": 0.9495125680828276,
    "warp4_over_flashinfer": 0.6384260371583643,
    "warp8_over_flashinfer": 0.6233136925677231,
    "warp16_over_flashinfer": 0.6159089869498329,
    "parallel_vs_naive_output_max_abs": 3.0517578125e-05,
    "parallel_vs_naive_state_max_abs": 1.9073486328125e-05,
    "warp4_vs_naive_output_max_abs": 3.0517578125e-05,
    "warp4_vs_naive_state_max_abs": 2.288818359375e-05,
    "warp8_vs_naive_output_max_abs": 3.0517578125e-05,
    "warp8_vs_naive_state_max_abs": 2.288818359375e-05,
    "warp16_vs_naive_output_max_abs": 3.0517578125e-05,
    "warp16_vs_naive_state_max_abs": 2.288818359375e-05
  },
  {
    "batch_size": 32,
    "naive_ms": 0.1438003158569336,
    "parallel_ms": 0.03189680099487305,
    "warp4_ms": 0.011924639940261841,
    "warp8_ms": 0.01165824055671692,
    "warp16_ms": 0.011494400501251221,
    "flashinfer_ms": 0.01767359972000122,
    "naive_over_parallel": 4.508298994624804,
    "parallel_over_warp4": 2.6748649145520997,
    "parallel_over_warp8": 2.7359875480091755,
    "parallel_over_warp16": 2.7749860457186024,
    "flashinfer_over_parallel": 0.5540869042899317,
    "flashinfer_over_warp4": 1.4821076198979257,
    "flashinfer_over_warp8": 1.5159748706522047,
    "flashinfer_over_warp16": 1.5375834275199793,
    "parallel_over_flashinfer": 1.8047710426968324,
    "warp4_over_flashinfer": 0.6747148362066117,
    "warp8_over_flashinfer": 0.6596415411356908,
    "warp16_over_flashinfer": 0.6503712137512656,
    "parallel_vs_naive_output_max_abs": 0.03125,
    "parallel_vs_naive_state_max_abs": 2.6702880859375e-05,
    "warp4_vs_naive_output_max_abs": 0.001953125,
    "warp4_vs_naive_state_max_abs": 2.6702880859375e-05,
    "warp8_vs_naive_output_max_abs": 0.001953125,
    "warp8_vs_naive_state_max_abs": 2.6702880859375e-05,
    "warp16_vs_naive_output_max_abs": 0.001953125,
    "warp16_vs_naive_state_max_abs": 2.6702880859375e-05
  },
  {
    "batch_size": 64,
    "naive_ms": 0.2840883255004883,
    "parallel_ms": 0.06160895824432373,
    "warp4_ms": 0.02104896068572998,
    "warp8_ms": 0.02073616027832031,
    "warp16_ms": 0.020643839836120604,
    "flashinfer_ms": 0.018734079599380494,
    "naive_over_parallel": 4.6111528841937925,
    "parallel_over_warp4": 2.92693587888599,
    "parallel_over_warp8": 2.9710880615026882,
    "parallel_over_warp16": 2.9843749386451988,
    "flashinfer_over_parallel": 0.3040804476044932,
    "flashinfer_over_warp4": 0.8900239721613026,
    "flashinfer_over_warp8": 0.9034497876141034,
    "flashinfer_over_warp16": 0.907490067162864,
    "parallel_over_flashinfer": 3.288603420173417,
    "warp4_over_flashinfer": 1.1235652423739055,
    "warp8_over_flashinfer": 1.1068683768700345,
    "warp16_over_flashinfer": 1.101940435696839,
    "parallel_vs_naive_output_max_abs": 0.0078125,
    "parallel_vs_naive_state_max_abs": 4.57763671875e-05,
    "warp4_vs_naive_output_max_abs": 0.0078125,
    "warp4_vs_naive_state_max_abs": 4.57763671875e-05,
    "warp8_vs_naive_output_max_abs": 0.0078125,
    "warp8_vs_naive_state_max_abs": 4.57763671875e-05,
    "warp16_vs_naive_output_max_abs": 0.0078125,
    "warp16_vs_naive_state_max_abs": 4.57763671875e-05
  },
  {
    "batch_size": 128,
    "naive_ms": 0.6085120010375976,
    "parallel_ms": 0.16659456253051758,
    "warp4_ms": 0.14660143852233887,
    "warp8_ms": 0.1467801570892334,
    "warp16_ms": 0.14739456176757812,
    "flashinfer_ms": 0.07067647933959961,
    "naive_over_parallel": 3.6526522342295986,
    "parallel_over_warp4": 1.136377406727371,
    "parallel_over_warp8": 1.1349937609702805,
    "parallel_over_warp16": 1.1302626130346338,
    "flashinfer_over_parallel": 0.4242424138342016,
    "flashinfer_over_warp4": 0.48209949405667024,
    "flashinfer_over_warp8": 0.4815124928407906,
    "flashinfer_over_warp16": 0.47950533922036515,
    "parallel_over_flashinfer": 2.357142914972218,
    "warp4_over_flashinfer": 2.0742606294510053,
    "warp8_over_flashinfer": 2.076789314645351,
    "warp16_over_flashinfer": 2.0854825133457635,
    "parallel_vs_naive_output_max_abs": 0.015625,
    "parallel_vs_naive_state_max_abs": 4.9591064453125e-05,
    "warp4_vs_naive_output_max_abs": 0.015625,
    "warp4_vs_naive_state_max_abs": 4.9591064453125e-05,
    "warp8_vs_naive_output_max_abs": 0.015625,
    "warp8_vs_naive_state_max_abs": 4.9591064453125e-05,
    "warp16_vs_naive_output_max_abs": 0.015625,
    "warp16_vs_naive_state_max_abs": 4.9591064453125e-05
  }
]

        Relevant skills:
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

__global__ void gdn_decode_warp8_kernel(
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
    const float state_remove = k_vals[i] * old_v;
    const float state_update = k_vals[i] * new_v;
    const float ns = old_states[i] - state_remove + state_update;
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