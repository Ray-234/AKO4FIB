#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int NUM_Q_HEADS = 4;
constexpr int NUM_K_HEADS = 4;
constexpr int NUM_V_HEADS = 8;
constexpr int HEAD_SIZE = 128;
constexpr int ROWS_PER_BLOCK = 8;
constexpr int WARP_SIZE = 32;
constexpr int K_VEC_SIZE = 4;
constexpr int SHUFFLE_STRIDE = WARP_SIZE / K_VEC_SIZE;
constexpr int V_HEADS_PER_Q = NUM_V_HEADS / NUM_Q_HEADS;
constexpr int V_HEADS_PER_K = NUM_V_HEADS / NUM_K_HEADS;

static_assert(HEAD_SIZE == WARP_SIZE * K_VEC_SIZE, "This candidate expects HEAD_SIZE=128 with vec4 K mapping.");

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

__device__ __forceinline__ float4 load_float4(const float* ptr) {
  return *reinterpret_cast<const float4*>(ptr);
}

__device__ __forceinline__ void store_float4(float* ptr, const float4 v) {
  *reinterpret_cast<float4*>(ptr) = v;
}

__device__ __forceinline__ float4 load_bf16x4(const __nv_bfloat16* ptr) {
  const __nv_bfloat162* ptr2 = reinterpret_cast<const __nv_bfloat162*>(ptr);
  const float2 lo = __bfloat1622float2(ptr2[0]);
  const float2 hi = __bfloat1622float2(ptr2[1]);
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ float4 scale_float4(const float4 v, const float s) {
  return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

__device__ __forceinline__ float4 fma_float4(const float4 a, const float b, const float4 c) {
  return make_float4(
      fmaf(a.x, b, c.x),
      fmaf(a.y, b, c.y),
      fmaf(a.z, b, c.z),
      fmaf(a.w, b, c.w));
}

__device__ __forceinline__ float dot_float4(const float4 a, const float4 b) {
  float acc = a.w * b.w;
  acc = fmaf(a.z, b.z, acc);
  acc = fmaf(a.y, b.y, acc);
  acc = fmaf(a.x, b.x, acc);
  return acc;
}

__device__ __forceinline__ float shfl_component(
    const float x0,
    const float x1,
    const float x2,
    const float x3,
    const int src_lane,
    const int component) {
  const float y0 = __shfl_sync(0xffffffff, x0, src_lane);
  const float y1 = __shfl_sync(0xffffffff, x1, src_lane);
  const float y2 = __shfl_sync(0xffffffff, x2, src_lane);
  const float y3 = __shfl_sync(0xffffffff, x3, src_lane);
  switch (component) {
    case 0:
      return y0;
    case 1:
      return y1;
    case 2:
      return y2;
    default:
      return y3;
  }
}

__global__ void
__launch_bounds__(ROWS_PER_BLOCK * WARP_SIZE, 2)
gdn_decode_scalar_fallback_kernel(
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
  const int warp = tid >> 5;

  const int row_group = blockIdx.x % (HEAD_SIZE / ROWS_PER_BLOCK);
  const int hv = (blockIdx.x / (HEAD_SIZE / ROWS_PER_BLOCK)) % NUM_V_HEADS;
  const int batch = blockIdx.x / ((HEAD_SIZE / ROWS_PER_BLOCK) * NUM_V_HEADS);
  if (batch >= B) return;

  const int v_dim = row_group * ROWS_PER_BLOCK + warp;
  if (v_dim >= HEAD_SIZE) return;

  const int qh = hv / V_HEADS_PER_Q;
  const int kh = hv / V_HEADS_PER_K;
  const int q_base = ((batch * NUM_Q_HEADS + qh) * HEAD_SIZE);
  const int k_base = ((batch * NUM_K_HEADS + kh) * HEAD_SIZE);
  const int v_base = ((batch * NUM_V_HEADS + hv) * HEAD_SIZE);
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
  const float delta_v = beta * (v_val - old_v);

  float out_partial = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int k_idx = lane + i * WARP_SIZE;
    const float ns = fmaf(k_vals[i], delta_v, old_states[i]);
    new_state[state_base + k_idx] = ns;
    out_partial += q_vals[i] * ns;
  }

  const float out = warp_sum(out_partial);
  if (lane == 0) {
    const int out_idx = (batch * NUM_V_HEADS + hv) * HEAD_SIZE + v_dim;
    output[out_idx] = float_to_bf16(scale * out);
  }
}

__global__ void
__launch_bounds__(ROWS_PER_BLOCK * WARP_SIZE, 2)
gdn_decode_vectorized_state_rw_kernel(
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
  const int warp = tid >> 5;

  const int row_group = blockIdx.x % (HEAD_SIZE / ROWS_PER_BLOCK);
  const int hv = (blockIdx.x / (HEAD_SIZE / ROWS_PER_BLOCK)) % NUM_V_HEADS;
  const int batch = blockIdx.x / ((HEAD_SIZE / ROWS_PER_BLOCK) * NUM_V_HEADS);
  if (batch >= B) return;

  const int v_dim = row_group * ROWS_PER_BLOCK + warp;
  if (v_dim >= HEAD_SIZE) return;

  const int qh = hv / V_HEADS_PER_Q;
  const int kh = hv / V_HEADS_PER_K;
  const int q_base = ((batch * NUM_Q_HEADS + qh) * HEAD_SIZE);
  const int k_base = ((batch * NUM_K_HEADS + kh) * HEAD_SIZE);
  const int v_base = ((batch * NUM_V_HEADS + hv) * HEAD_SIZE);
  const int gate_idx = batch * NUM_V_HEADS + hv;
  const int state_base = ((batch * NUM_V_HEADS + hv) * HEAD_SIZE + v_dim) * HEAD_SIZE;
  const int k_vec_base = lane * K_VEC_SIZE;

  const float a_val = bf16_to_float(a[gate_idx]);
  const float b_val = bf16_to_float(b_gate[gate_idx]);
  const float x = a_val + dt_bias[hv];
  const float g = expf(-expf(A_log[hv]) * softplus_stable(x));
  const float beta = sigmoid_stable(b_val);

  const float4 k_vals = load_bf16x4(k + k_base + k_vec_base);
  const float4 q_vals = load_bf16x4(q + q_base + k_vec_base);
  const float4 old_state = scale_float4(load_float4(state + state_base + k_vec_base), g);

  const int component = lane & (K_VEC_SIZE - 1);
  const int src_base = lane >> 2;
  float old_v_partial = 0.0f;
  #pragma unroll
  for (int i = 0; i < K_VEC_SIZE; ++i) {
    const int src_lane = src_base + i * SHUFFLE_STRIDE;
    const float k_term = shfl_component(k_vals.x, k_vals.y, k_vals.z, k_vals.w, src_lane, component);
    const float old_state_term = shfl_component(old_state.x, old_state.y, old_state.z, old_state.w, src_lane, component);
    old_v_partial += k_term * old_state_term;
  }
  const float old_v = warp_sum(old_v_partial);
  const float v_val = bf16_to_float(v[v_base + v_dim]);
  const float delta_v = beta * (v_val - old_v);
  const float4 ns = fma_float4(k_vals, delta_v, old_state);

  store_float4(new_state + state_base + k_vec_base, ns);

  float out_partial = 0.0f;
  #pragma unroll
  for (int i = 0; i < K_VEC_SIZE; ++i) {
    const int src_lane = src_base + i * SHUFFLE_STRIDE;
    const float q_term = shfl_component(q_vals.x, q_vals.y, q_vals.z, q_vals.w, src_lane, component);
    const float ns_term = shfl_component(ns.x, ns.y, ns.z, ns.w, src_lane, component);
    out_partial += q_term * ns_term;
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
  const dim3 grid(B * NUM_V_HEADS * (HEAD_SIZE / ROWS_PER_BLOCK));
  const dim3 block(ROWS_PER_BLOCK * WARP_SIZE);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const auto state_addr = reinterpret_cast<std::uintptr_t>(state.data_ptr<float>());
  const auto new_state_addr = reinterpret_cast<std::uintptr_t>(new_state.data_ptr<float>());
  const auto q_addr = reinterpret_cast<std::uintptr_t>(q.data_ptr());
  const auto k_addr = reinterpret_cast<std::uintptr_t>(k.data_ptr());
  const bool can_use_vec4 =
      ((state_addr | new_state_addr) & 0xfu) == 0u &&
      ((q_addr | k_addr) & 0x3u) == 0u;

  if (can_use_vec4) {
    gdn_decode_vectorized_state_rw_kernel<<<grid, block, 0, stream>>>(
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
  } else {
    gdn_decode_scalar_fallback_kernel<<<grid, block, 0, stream>>>(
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
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &run, "Vectorized state load/store CUDA GDN decode for MLSys FlashInfer contest");
}
