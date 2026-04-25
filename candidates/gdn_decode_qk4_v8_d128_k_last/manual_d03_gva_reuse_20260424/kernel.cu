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
constexpr int ROWS_PER_HEAD = 4;
constexpr int WARP_SIZE = 32;
constexpr int V_HEADS_PER_GROUP = NUM_V_HEADS / NUM_Q_HEADS;
constexpr int WARPS_PER_BLOCK = ROWS_PER_HEAD * V_HEADS_PER_GROUP;

static_assert(NUM_Q_HEADS == NUM_K_HEADS, "This D03 candidate assumes q and k head groups match.");
static_assert(NUM_V_HEADS % NUM_Q_HEADS == 0, "This D03 candidate assumes grouped-value attention.");
static_assert(V_HEADS_PER_GROUP == 2, "This D03 candidate is specialized for qk4_v8.");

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
__launch_bounds__(WARPS_PER_BLOCK * WARP_SIZE, 2)
gdn_decode_gva_pair_kernel(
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
  const int warp = tid >> 5;  // 0..7, split across the two value heads in the group

  const int row_group = blockIdx.x % (HEAD_SIZE / ROWS_PER_HEAD);
  const int qk_group = (blockIdx.x / (HEAD_SIZE / ROWS_PER_HEAD)) % NUM_Q_HEADS;
  const int batch = blockIdx.x / ((HEAD_SIZE / ROWS_PER_HEAD) * NUM_Q_HEADS);
  if (batch >= B) return;

  const int head_offset = warp / ROWS_PER_HEAD;
  const int row_in_head = warp % ROWS_PER_HEAD;
  const int v_dim = row_group * ROWS_PER_HEAD + row_in_head;
  if (v_dim >= HEAD_SIZE) return;

  const int q_base = ((batch * NUM_Q_HEADS + qk_group) * HEAD_SIZE);
  const int k_base = ((batch * NUM_K_HEADS + qk_group) * HEAD_SIZE);
  const int hv_group_base = qk_group * V_HEADS_PER_GROUP;

  __shared__ float q_shared[HEAD_SIZE];
  __shared__ float k_shared[HEAD_SIZE];
  __shared__ float g_shared[V_HEADS_PER_GROUP];
  __shared__ float beta_shared[V_HEADS_PER_GROUP];

  if (tid < HEAD_SIZE) {
    q_shared[tid] = bf16_to_float(q[q_base + tid]);
    k_shared[tid] = bf16_to_float(k[k_base + tid]);
  }

  if (tid < V_HEADS_PER_GROUP) {
    const int hv = hv_group_base + tid;
    const int gate_idx = batch * NUM_V_HEADS + hv;
    const float a_val = bf16_to_float(a[gate_idx]);
    const float b_val = bf16_to_float(b_gate[gate_idx]);
    const float x = a_val + dt_bias[hv];
    g_shared[tid] = expf(-expf(A_log[hv]) * softplus_stable(x));
    beta_shared[tid] = sigmoid_stable(b_val);
  }
  __syncthreads();

  float q_vals[4];
  float k_vals[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int k_idx = lane + i * WARP_SIZE;
    q_vals[i] = q_shared[k_idx];
    k_vals[i] = k_shared[k_idx];
  }

  const int hv = hv_group_base + head_offset;
  const int v_base = ((batch * NUM_V_HEADS + hv) * HEAD_SIZE);
  const int state_base = ((batch * NUM_V_HEADS + hv) * HEAD_SIZE + v_dim) * HEAD_SIZE;
  const float g = g_shared[head_offset];
  const float beta = beta_shared[head_offset];

  float old_states[4];
  float old_v_partial = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int k_idx = lane + i * WARP_SIZE;
    const float old_state = g * state[state_base + k_idx];
    old_states[i] = old_state;
    old_v_partial += k_vals[i] * old_state;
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
    const int out_idx = (batch * NUM_V_HEADS + hv) * HEAD_SIZE + v_dim;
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
  const dim3 grid(B * NUM_Q_HEADS * (HEAD_SIZE / ROWS_PER_HEAD));
  const dim3 block(WARPS_PER_BLOCK * WARP_SIZE);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  gdn_decode_gva_pair_kernel<<<grid, block, 0, stream>>>(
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
  m.def("run", &run, "GVA q/k reuse CUDA GDN decode for MLSys FlashInfer contest");
}
