---
doc_id: gdn.agent_init.docpack.v1
version: 2026-04-24
language: zh-CN
target: FlashInfer-Bench MLSys NVIDIA Track / GDN on B200 SM100
source_material:
  - zhihu_article_1_state_bottleneck_and_optimization_path
  - zhihu_article_2_b200_roofline_toolchain_cute_cutile_triton
source_policy:
  - 原文观点必须保留；重复段落做语义去重，原始重复内容建议单独保存到 source_raw。
  - 原文中的性能数字、版本演进、带宽表，如果不是你们本地复现实测，应标记为 source_article_observation，不得当成硬件事实。
  - 官方任务契约、dtype、layout、signature、DPS、B200/SM100 资源限制必须以 FlashInfer-Bench/NVIDIA/CUTLASS 官方文档为准。
intended_use:
  - 给 LLM agent 做 GDN 算子初始化、瓶颈诊断、变异搜索、代码生成和结果复盘。
  - 本文不是最终 kernel 实现，而是 agent 初始知识包和变异空间约束。
---

# GDN on B200 Agent 初始化知识包

## 0. 给 agent 的一句话任务定义

你正在为 FlashInfer-Bench / MLSys NVIDIA Track 在 NVIDIA B200/SM100 上优化 Gated Delta Net（GDN）相关算子。GDN 的主要困难不是公式复杂，而是状态：decode 阶段是单 token 的 recurrent state read-modify-write，通常受 state 读写带宽、访存合并、launch/occupancy 和数值稳定性共同限制；prefill 阶段必须把 token-by-token recurrence 改写为 chunkwise / scan / block recurrence，才能获得足够并行度和更高算术强度。

你的优化目标不是盲目追求 Tensor Core 峰值，而是先判断当前 workload 是 memory-bound、latency-bound、occupancy-bound 还是 compute-bound，再选择对应变异。

---

## 1. Agent 行为总则

### 1.1 必须遵守的正确性规则

1. 更快但不正确的 kernel 记为零分。
2. FlashInfer-Bench 的 task contract 是最高优先级：shape、dtype、layout、signature、DPS、输出语义以官方定义为准。
3. GDN decode 的 output 使用更新后的 state，不能误用更新前 state。
4. gate、beta、state、initial_state/final_state 的 dtype 和 layout 不能随意改变；如果引入低精度 state，必须同步设计 dequant/requant、scale 存储和 tolerance 验证。
5. prefill 中 recurrent 与 chunked 形式即使数学等价，也可能因浮点结合顺序不同导致数值差异；必须做长期序列误差验证。
6. 对 k、gate、beta 的数值范围假设必须来自 task 数据或显式规范化，不能默认随机输入稳定。

### 1.2 每次变异必须输出的推理链

每次修改代码前，必须写出：

```text
Observation -> Bottleneck hypothesis -> Evidence -> Mutation -> Expected metrics -> Risks -> Validation plan
```

示例：

```text
Observation:
  gdn_decode_qk4_v8_d128_k_last 在 batch=256 时速度受限，NCU 显示 DRAM/SOL 高、Tensor Core 利用低。

Bottleneck hypothesis:
  单 token decode 每步必须读写 [B, HV, V, K] state，算术强度约 1 FLOP/byte，主要 memory-bound。

Evidence:
  state 为 FP32，qk4_v8 d128 每 batch item 的 state 大小为 8*128*128*4 = 524288 bytes；读+写约 1 MiB/token/batch。

Mutation:
  将 decay、old_v=k@state、v_new、outer update、output=q@state 融合到一个 state tile pass，避免中间 state 回写。

Expected metrics:
  DRAM bytes/token 降低或不增加；global load/store transaction 更接近理论；long_scoreboard 下降；register usage 可能上升。

Risks:
  output 可能用错 pre-update/post-update state；accumulator 过多导致 spill；向量化 load/store 可能 alignment 错误。

Validation:
  correctness small -> full workloads -> sanitizer -> benchmark repeats -> NCU on worst workload。
```

---

## 2. Source-of-truth：GDN 任务契约

### 2.1 统一公式

FlashInfer-Bench 的 GDN 公式应按如下形式理解：

```python
g = -exp(A_log) * softplus(a + dt_bias)   # log-space decay gate
beta = sigmoid(b)                         # update gate
state = state * exp(g)                    # decay old state
v_new = v - k @ state                     # prediction error / delta rule
v_new = v_new * beta                      # gated delta
state = state + k^T @ v_new               # outer-product state update
output = scale * q @ state                # output uses updated state
```

重要语义：

- `state` 是 recurrent hidden/KV state，不是普通 attention KV cache。
- `state = state * exp(g)` 在每个 token 对旧 state 做衰减。
- `v_new` 在官方公式里更接近 gated prediction error，而不是简单的 `beta*v + (1-beta)*old_v`。原博文中的混合写法可作为直觉，但实现时必须以 task reference 为准。
- `output` 使用更新后的 state。若为节省 pass 而提前计算 output，必须补上 outer update 对 output 的贡献。

### 2.2 Decode：gdn_decode_qk4_v8_d128_k_last

该 workload 的核心特征：

```yaml
definition: gdn_decode_qk4_v8_d128_k_last
stage: decode
model: qwen3-next
layout: k-last
fi_api: flashinfer.gdn.gated_delta_rule_decode
tp: 4
seq_len: 1
num_q_heads: 4
num_k_heads: 4
num_v_heads: 8
head_size: 128
state_dtype: float32
qkv_dtype: bfloat16
output_dtype: bfloat16
state_shape: [batch_size, num_v_heads, head_size, head_size]
output_shape: [batch_size, 1, num_v_heads, head_size]
constraints:
  - num_v_heads >= num_q_heads
  - num_v_heads % num_q_heads == 0
  - num_k_heads == num_q_heads
```

Agent 必须理解：

- 这是 GVA（grouped value attention）配置，`num_v_heads > num_q_heads`。
- q/k head 与 v head 存在映射关系，同一个 q/k head 可服务多个 v heads。优化时应避免对同组 v heads 重复加载/重复计算 q/k。
- state 是 k-last layout，逻辑可理解为 `[B, HV, V, K]`，最后一维 K 连续，适合 lane 沿 K 维并行、向量化 load/store 和 warp reduction。
- 每个 batch item 的 state size 为 `8 * 128 * 128 * 4 = 524288 bytes = 512 KiB`；如果每步完整读一次又写一次，最少 state traffic 约 1 MiB/batch item/token，不含 q/k/v/gate/output 访存。

### 2.3 Prefill：gdn_prefill_qk4_v8_d128_k_last

该 workload 的核心特征：

```yaml
definition: gdn_prefill_qk4_v8_d128_k_last
stage: prefill
model: qwen3-next
layout: k-last
fi_api: flashinfer.gdn.chunk_gated_delta_rule
tp: 4
total_seq_len: variable
num_seqs: variable
num_q_heads: 4
num_k_heads: 4
num_v_heads: 8
head_size: 128
len_cu_seqlens: variable
q_shape: [total_seq_len, num_q_heads, head_size]
k_shape: [total_seq_len, num_k_heads, head_size]
v_shape: [total_seq_len, num_v_heads, head_size]
state_shape: [num_seqs, num_v_heads, head_size, head_size]
cu_seqlens_dtype: int64
output_shape: [total_seq_len, num_v_heads, head_size]
new_state_shape: [num_seqs, num_v_heads, head_size, head_size]
constraints:
  - len_cu_seqlens == num_seqs + 1
  - total_seq_len == cu_seqlens[-1]
```

Agent 必须理解：

- Prefill 是 variable-length + packed layout，不能按最大长度暴力 padding。
- `cu_seqlens` 决定每个 sequence 的边界；跨 sequence 不能共享 state recurrence。
- state 在 sequence 内沿 token 递推，chunk 之间仍有依赖。
- prefill 优化目标不是单步 latency，而是把 token recurrence 转成 chunked computation，提高并行度和算术强度。

### 2.4 MTP：作为扩展但不可忽略

MTP workload 用于 speculative decoding verification：

```yaml
definition_example: gdn_mtp_qk16_v32_d128_k_last
stage: mtp
seq_len: variable, must be > 1
layout: k-last
initial_state_shape: [pool_size, num_v_heads, head_size, head_size]
intermediate_states_buffer_shape: [pool_size, seq_len, num_v_heads, head_size, head_size]
```

优化含义：

- MTP 不是单 token decode，也不是长 prefill。
- 它适合小 T recurrent unroll：在一个 kernel 中顺序处理少量 token，减少 launch 和 state round-trip。
- 由于需要 intermediate states buffer，不能简单复用 decode kernel 而忽略中间状态输出。

### 2.5 DPS 与提交接口约束

FlashInfer-Bench 默认使用 Destination Passing Style（DPS）：输入和输出都作为参数传入，kernel 写入预分配输出，避免把 tensor allocation 纳入计时。

Agent 规则：

- CUDA/Triton/CuTe/TileLang 实现的 callable signature 必须匹配 DPS。
- 不要使用 variadic input arguments。
- 如果使用返回值风格，必须显式关闭 DPS；但比赛优化中优先使用 DPS。
- 每次改签名前必须查 task contract。

---

## 3. GDN 与 attention 的根本差异

### 3.1 Attention 为什么更容易做成高性能 kernel

标准 softmax attention 在 prefill 中天然具有大矩阵结构：

```text
S = Q @ K^T
P = softmax(S)
O = P @ V
```

高性能 attention kernel 的很多工作，都是把问题往 GEMM/Tensor Core 的甜点区移动：

- 更大的 tile；
- 更少的中间 HBM 写回；
- 更高 Tensor Core 利用率；
- 更好的 pipeline；
- 更强的 data reuse；
- 更复杂但更可并行的 scheduling。

### 3.2 GDN 为什么更像 RNN/SSM

GDN / Delta-rule 不显式构造完整 attention matrix，而是每个 token 更新一个 recurrent state：

```text
S_t = decay_t(S_{t-1}) + update_t(k_t, v_t, beta_t)
o_t = q_t @ S_t
```

这使 GDN 面临三类同时存在的问题：

1. 时间维依赖：当前 token 依赖上一步 state。
2. 大 state 读写：每步都要读/写 `[HV, 128, 128]` 级别 state。
3. 数值稳定性：递推系统容易放大误差或发生 overflow/underflow。

因此，GDN 的优化方向与 FlashAttention 分叉：decode 更像极致 memory-efficient 的 state update；prefill 更像并行 scan/chunk 算法设计。

---

## 4. 瓶颈模型：三层核心瓶颈

### 4.1 第一层：状态递推导致时间维并行性弱

Decode 阶段一次只生成一个 token：

```text
state_t -> output_t, state_{t+1}
state_{t+1} -> output_{t+1}, state_{t+2}
```

后一个 token 不能越过前一个 token 的 state update。后果：

- 单 token latency 关键；
- kernel launch overhead 被放大；
- 小 batch 难以填满 GPU；
- 不能简单靠增大 GEMM M/N/K 解决；
- persistent kernel、MTP unroll、CUDA graph/PDL 等降低 launch/调度开销的方法变得有价值。

### 4.2 第二层：state 读写通常压倒 FLOPs

以 `gdn_decode_qk4_v8_d128_k_last` 为例：

```text
state shape per batch item = [8, 128, 128]
state dtype = fp32
state bytes = 8 * 128 * 128 * 4 = 524288 bytes = 512 KiB
minimum read+write = 1 MiB / token / batch item
```

单 head 粗略 FLOPs：

```text
old_v = k @ state       ~ 2 * 128 * 128 FLOPs
outer update            ~ 2 * 128 * 128 FLOPs
output = q @ state      ~ 2 * 128 * 128 FLOPs
extra decay/gate ops     ~ O(128*128 + 128)
```

每 head 可估为约 100K-130K FLOPs；8 heads 约 0.8M-1.05M FLOPs。用 read+write state traffic 估算，算术强度约为：

```text
AI ~= 1 FLOP / byte
```

若按原文使用 B200 FP32 CUDA peak 约 74.45 TFLOPS、HBM 带宽约 8 TB/s，则 FP32 ridge point 约：

```text
74.45 TFLOPS / 8 TB/s ~= 9.3 FLOP/byte
```

因此：

```text
AI ~= 1 << 9.3 -> decode 极可能 memory-bound
```

Agent 结论：decode 的主战场是减少 state traffic、改善 coalescing、提升有效带宽、减少多 pass 和中间写回，而不是盲目追 Tensor Core。

### 4.3 第三层：低精度优化受稳定性约束

GDN 的 state 是递推系统。若 `k` 未规范化，`||k||^2` 量级可能接近 head_size；对于 head_size=128，delta rule 可能在多步递推中放大 state。风险包括：

- FP32 也可能在几十步内 overflow；
- FP16/BF16 state 更容易溢出或精度损失；
- FP8/FP4 state 必须配套 block scale；
- recurrent 与 chunked 实现的浮点误差可能不同；
- gate 参数范围过大可能导致 state 爆炸或快速下溢。

Agent 规则：

- `k` normalization / scale control 是 correctness 前提，不是可选美化。
- gate 计算中的 `softplus/sigmoid/exp` 不能随便近似；若使用 fast math，必须做 tolerance A/B test。
- state 压缩必须保留高精度累积路径。

---

## 5. Decode 初始化策略：memory-efficient recurrent state update

### 5.1 Decode 本质

Decode 一次处理一个 token：

```text
q: [D]
k: [D]
v: [V]
state: [V, K]
old_v = k @ state
state_new = decay(state) + outer(k, v_new)
output = q @ state_new
```

这更接近 GEMV / outer-product update，而不是 GEMM。Tensor Core 对 N=1 的向量乘场景通常价值有限，且算术强度太低，即使能强行 batch 成小 GEMM，也未必值得。

### 5.2 推荐 decode kernel dataflow

对每个 batch、每个 v head 或 v-head tile：

```text
1. 读取 q/k/v/gate/beta/scale
2. 计算 g = -exp(A_log) * softplus(a + dt_bias)
3. decay_factor = exp(g)
4. 遍历 state tile，计算 old_v[v] = sum_k k[k] * state_decay[v,k]
5. 计算 v_delta[v] = beta * (v[v] - old_v[v])
6. 再遍历同一 tile：
   state_new[v,k] = state_decay[v,k] + k[k] * v_delta[v]
   output_partial[v] += q[k] * state_new[v,k]
   写回 state_new[v,k]
7. 规约 output_partial，写 output[v]
```

注意：若不能把 state tile 保留到 old_v 和 output 两个阶段都可用，至少保证 state 只从 HBM 读一次、写一次。若必须两次读 state，必须用 NCU 证明增加的 traffic 被其它收益抵消。

### 5.3 变异 D01：完整单步 fusion

```yaml
mutation_id: D01_one_kernel_full_step_fusion
trigger:
  - decode workload
  - multiple kernels currently handle decay/old_v/update/output
  - DRAM bytes/token high
change:
  - fuse decay, prediction error, outer update, output into one CUDA/CuTe kernel
expected_metrics:
  - lower launch overhead
  - lower HBM round trips
  - lower intermediate tensor writes
risks:
  - output pre/post update semantic bug
  - register pressure increase
  - too much shared memory reducing occupancy
validation:
  - compare output and new_state against reference for multiple batch sizes
  - NCU: check dram bytes, long_scoreboard, registers/thread, occupancy
```

### 5.4 变异 D02：k-last layout aware mapping

```yaml
mutation_id: D02_k_last_thread_mapping
layout_assumption: state logical [B, HV, V, K], K is contiguous
change:
  - map lanes along K dimension for each V row
  - use vectorized load/store along K when alignment allows
  - let warp compute dot over K and reduce via shuffle
expected_metrics:
  - higher global memory coalescing efficiency
  - fewer memory transactions per state tile
risks:
  - alignment violation for float4/vectorized load
  - non-unit stride if logical V/K mapping is mistaken
  - GVA head mapping bug
validation:
  - enable scalar fallback for unaligned tail
  - test qk4_v8, qk8_v16, qk16_v32 variants separately
```

### 5.5 变异 D03：GVA q/k reuse

```yaml
mutation_id: D03_gva_reuse_qk_across_v_heads
context:
  - num_v_heads > num_q_heads
  - num_v_heads % num_q_heads == 0
change:
  - compute q/k head index once for each v head group
  - cache q/k vector in registers or shared memory for multiple v heads
expected_metrics:
  - reduce q/k loads
  - reduce repeated normalization/gate-independent work
risks:
  - wrong v_head -> q_head mapping
  - shared memory overhead exceeds benefit for small batch
```

### 5.6 变异 D04：shared memory staging + swizzle

```yaml
mutation_id: D04_smem_swizzle_state_tile
trigger:
  - NCU shows shared memory bank conflicts or high shared memory stalls
  - implementation stages state tile in SMEM
change:
  - load state tile into SMEM
  - apply XOR-style swizzle to K dimension or tile coordinates
  - use CuTe Layout + Swizzle when possible rather than hand-coded index math
expected_metrics:
  - lower shared-memory bank conflict
  - higher SMEM throughput
  - smaller code surface if CuTe handles layout algebra
risks:
  - wrong swizzle inverse on writeback
  - extra index arithmetic hurts latency
  - SMEM footprint reduces occupancy
note:
  - 原文示例 Swizzle<3,3,3> 是候选，不是普适最优；必须 autotune。
```

### 5.7 变异 D05：warp-level reduction and accumulator control

```yaml
mutation_id: D05_warp_reduction_register_budget
change:
  - use warp shuffles for K reductions
  - avoid block-wide reductions unless V tile requires cross-warp combine
  - cap number of simultaneous V accumulators
expected_metrics:
  - lower synchronization overhead
  - lower shared memory scratch
risks:
  - too many per-thread accumulators causing spills
  - warp divergence if V/K tile mapping has boundary branches
```

### 5.8 变异 D06：persistent decode scheduler

```yaml
mutation_id: D06_persistent_decode_scheduler
trigger:
  - small batch latency dominated by launch/scheduler overhead
change:
  - persistent CTA grid processes multiple (batch, head) tiles in a loop
  - use round-robin work assignment
expected_metrics:
  - better small-batch utilization
  - lower per-token scheduling overhead
risks:
  - complexity and potential load imbalance
  - persistent kernel may underperform for large batch
  - harder integration with FlashInfer-Bench DPS
```

### 5.9 变异 D07：mixed precision state storage

```yaml
mutation_id: D07_low_precision_state_storage_high_precision_accum
trigger:
  - decode confirmed memory-bound
  - correctness tolerance permits state quantization experiments
change:
  - store state in BF16/FP16/FP8/FP4 with per-head or per-tile scale
  - dequantize tile to FP32 for old_v/update/output accumulation
  - requantize after update
expected_metrics:
  - lower state traffic
  - higher effective bandwidth
risks:
  - numerical drift over long decode
  - scale update overhead may erase bandwidth gain
  - FlashInfer-Bench reference expects FP32 state for official workload, so changing visible state dtype may be disallowed unless hidden internal compression is legal
hard_rule:
  - Do not change public output/new_state dtype or signature unless task spec allows it.
```

---

## 6. Prefill 初始化策略：chunkwise recurrence and block parallelism

### 6.1 Prefill 本质

Prefill 处理整段 prompt，输入为 packed variable-length tokens。直接 token-by-token recurrence 会导致：

- 时间维串行；
- state 反复读写；
- Tensor Core 利用不足；
- variable length 下负载不均衡。

优化方向是 chunkwise recurrence：把每个 sequence 切成 chunk，在 chunk 内把部分计算组织成 matrix-matrix，并在 chunk 之间传递 state。

### 6.2 原文 chunk intuition 的修正

原文给出：

```python
O_chunk = S @ Q_chunk.T
for t in chunk:
    S = g[t] * S + outer(k[t], delta[t])
```

这是一个很好的 Tensor Core 直觉，但不是完整 GDN prefill 算法。真实 GDN chunk 内每个 token 的 output 依赖同 chunk 内之前 token 对 state 的更新；因此完整实现需要处理 intra-chunk recurrence、gate cumulative products、delta correction、WY/recompute 或 scan-like formulation。Agent 可以把 `S @ Q_chunk.T` 当作“把跨 chunk 初始 state 对 chunk queries 的贡献矩阵化”的一部分，但不能把它当作完整 output。

### 6.3 变异 P01：chunk size autotune

```yaml
mutation_id: P01_chunk_size_autotune
candidate_values: [16, 32, 64, 128]
trigger:
  - prefill variable total_seq_len
  - current implementation sequential per token or fixed suboptimal chunk
expected_tradeoff:
  - larger chunk: better Tensor Core utilization and AI
  - smaller chunk: less register/SMEM pressure, better tail handling
risks:
  - chunk too large increases spills and SMEM footprint
  - chunk too small remains memory-bound
validation:
  - test length distributions: 1x8192, 4x2048, mixed 1024/7168, many short seqs
```

### 6.4 变异 P02：tcgen05.mma for chunk matmul portions

```yaml
mutation_id: P02_tcgen05_chunk_matmul
change:
  - use CuTe/CUTLASS TiledMMA for matmul-like components such as S @ Q_chunk^T or chunk-local K/V products
  - keep accumulation in FP32 where needed
expected_metrics:
  - higher Tensor Core utilization
  - higher arithmetic intensity for long chunks
risks:
  - matmul portion may not dominate due to recurrence/gate overhead
  - Tensor Core setup overhead too high for short sequences
  - wrong accumulation order affects correctness
```

### 6.5 变异 P03：length-aware scheduling for varlen packed input

```yaml
mutation_id: P03_length_aware_varlen_scheduler
change:
  - bucket sequences by length or number of chunks
  - assign CTAs so that similar-length sequences share scheduling pattern
  - minimize branch divergence at tail chunks
expected_metrics:
  - better occupancy and load balance
  - less wasted work on padding/tails
risks:
  - extra preprocessing may not be allowed or may cost too much
  - packed index arithmetic can dominate if overcomplicated
```

### 6.6 变异 P04：persistent tile scheduler

```yaml
mutation_id: P04_persistent_tile_scheduler
context:
  - each tile corresponds to sequence/head pair
  - chunks for the same tile must be processed sequentially because state propagates chunk-by-chunk
change:
  - persistent CTA grid loops over sequence/head tiles
  - nonpersistent fallback grid maps blockIdx.x to sequence and blockIdx.y to head
expected_metrics:
  - improved scheduling for many small tiles
  - reduced launch overhead or tail imbalance
risks:
  - persistent scheduling may hurt if total tiles already large and balanced
  - complex state handoff bugs
```

### 6.7 变异 P05：minimize block-boundary state traffic

```yaml
mutation_id: P05_minimize_chunk_boundary_state_traffic
change:
  - keep state tile resident within chunk as long as possible
  - write only final state at sequence end when API permits
  - avoid full state write/read between adjacent chunks if same CTA owns sequence/head tile
expected_metrics:
  - lower HBM traffic
  - better L2/SMEM reuse
risks:
  - final_state must still be correct
  - occupancy loss if state tile residency too large
```

---

## 7. 稳定性初始化策略

### 7.1 稳定性是性能前提

GDN 的递推状态会累积误差。低精度优化、fast math、chunked formulation、gate approximation 都必须在数值稳定性框架下验证。

### 7.2 变异 S01：k normalization / scale control

```yaml
mutation_id: S01_k_normalization_guard
source_observation:
  - 原文指出 torch.randn 生成的 k 可能导致 ||k||^2 接近 head_size，从而放大 state。
change:
  - 如果 task 输入未预归一化，则在数据准备或 kernel 前置处理中保证 k 的尺度可控
  - 如果 task 已提供规范化 k，则不要重复 normalize，避免改变语义
validation:
  - compare against reference input generation
  - long sequence stress test
```

### 7.3 变异 S02：gate computation precision

```yaml
mutation_id: S02_gate_precision_guard
change:
  - compute softplus/sigmoid/exp-related gates in FP32
  - approximate math only behind compile-time flag
expected_metrics:
  - correctness stability
risks:
  - exp/softplus latency may matter in small batch
  - approximate exp can break tolerance
```

### 7.4 变异 S03：low precision storage + FP32 accumulation

```yaml
mutation_id: S03_mixed_precision_accumulation
change:
  - q/k/v may be BF16/FP8 per spec
  - state tile dequantized to FP32 for dot/update/output
  - dot accumulators and update accumulators remain FP32
expected_metrics:
  - preserve correctness while reducing traffic if storage dtype changes internally
risks:
  - public new_state expects FP32 in current spec
  - requant overhead may dominate
```

### 7.5 变异 S04：block-scaled state quantization

```yaml
mutation_id: S04_block_scaled_state_quantization
change:
  - maintain per-head/per-tile scale for state
  - dequant on load, requant on store
  - scale update based on tile max or running estimate
expected_metrics:
  - lower HBM bytes if internal compressed state cache is legal
risks:
  - scale memory overhead
  - dynamic range shifts over decode
  - mismatch with benchmark-visible FP32 new_state
```

---

## 8. B200 / SM100 硬件事实与 agent 使用方式

### 8.1 资源事实

Agent 使用这些事实时必须区分“官方硬件事实”和“原文经验值”。

```yaml
architecture: Blackwell SM100 / compute capability 10.0 for B200-class datacenter GPUs
hbm_capacity_per_b200: up to 180 GB
hbm_bandwidth_per_dgx_b200_system: 64 TB/s across 8 GPUs -> 8 TB/s per GPU inferred
combined_l1_smem_texture: 256 KB per SM
shared_memory_capacity_per_sm: 228 KB
max_dynamic_shared_memory_per_block: 227 KB with opt-in above 48 KB static limit
register_file: 64K 32-bit registers per SM
max_registers_per_thread: 255
max_blocks_per_sm: 32
max_warps_per_sm: 64
```

Correction for source article:

- 原文表格写 `SMEM / SM = 256 KB`，更精确说法是 B200 的 combined L1/Texture/Shared capacity 为 256 KB；可配置 shared memory carveout 最大为 228 KB per SM，单 block 动态 shared memory 最大约 227 KB。

### 8.2 Roofline 使用规则

Roofline 不是装饰性分析，必须用于决定变异方向。

```text
ridge_point = peak_compute / peak_memory_bandwidth
AI = FLOPs / bytes_moved
AI < ridge_point -> memory-bound, first optimize bytes/coalescing/reuse
AI > ridge_point -> compute-bound, first optimize Tensor Core/ILP/pipeline
```

对 GDN decode：

```text
AI roughly ~ 1 FLOP/byte
FP32 ridge roughly ~ 9.3 FLOP/byte under source assumptions
BF16 Tensor ridge much higher
=> decode should optimize memory bandwidth first
```

对 GDN prefill：

```text
chunking increases effective N dimension and reuse
chunk size 64/128 may move some components toward compute-bound
=> prefill can justify tcgen05.mma/TMA/CuTe TiledMMA experiments
```

### 8.3 tcgen05.mma 使用边界

Blackwell SM100 引入 `tcgen05.mma`，支持传统 TF32/FP16/BF16/INT8 以及 4/6/8-bit narrow precision 和 block-scaled variants。Agent 规则：

- 只有当操作能组织成足够大的 matrix-matrix tile，才优先考虑 tcgen05。
- Decode GEMV 的 N=1 场景不要强行上 Tensor Core，除非能把 batch/head/token 维重组为有效 N/M，且证明数据重排开销低于收益。
- Prefill chunk 内 matmul-like 部分是 tcgen05 的主要候选。
- Block-scaled FP4/FP8 需要 scale factor layout，不能只改 dtype。

---

## 9. 技术栈选择指南

### 9.1 技术栈表

| 技术栈 | 抽象级别 | 适合场景 | 风险 |
|---|---:|---|---|
| Raw CUDA C++ | 低 | decode 极致访存、手工 vectorize、inline PTX、精确控制寄存器/SMEM | 代码长、易错、维护难 |
| CuTe C++ | 中 | layout algebra、swizzle、TiledCopy/TiledMMA、B200 kernel 结构 | 模板复杂、编译慢 |
| CuTe DSL | 中 | Python 写 Blackwell/Hopper kernel、TMA/TiledMMA、快速迭代 | 生态仍快速变化，需要跟 pinned version |
| cuTile Python | 高 | 快速原型、tile-based Python DSL、希望由编译器管理硬件细节 | 性能与成熟度需实测 |
| Triton | 高 | 快速 baseline、autotune、多版本探索 | 对复杂 swizzle/TMA/SM100 特性控制可能不足 |

### 9.2 Agent 技术选型规则

```text
decode memory-bound + swizzle/layout 是重点 -> 优先 Raw CUDA 或 CuTe C++
prefill chunked matmul 是重点 -> 优先 CuTe/CUTLASS/CuTe DSL
快速验证 tile/chunk 参数 -> Triton 或 cuTile prototype
需要最高可控性 -> Raw CUDA
需要降低代码复杂度且仍控制 layout -> CuTe
```

### 9.3 原文版本演进数据的使用方式

原文中 v5/v7/v8/v9/v10 的性能表应作为“已有经验线索”，而不是硬性事实：

```yaml
source_article_observation:
  v5_triton:
    optimization: autotuning
    bandwidth_utilization_observed: about 35% on large batch
  v7_raw_cuda:
    optimization: float4 vectorized load/store
    bandwidth_utilization_observed: about 95% on large batch
  v8_raw_cuda:
    optimization: warp specialization
    bandwidth_utilization_observed: about 95% on large batch
  v9_cute:
    optimization: SMEM swizzle
    bandwidth_utilization_observed: about 95% on large batch
  v10_cute_advanced:
    optimization: TiledCopy/TiledMMA abstractions
    bandwidth_utilization_observed: about 95% on large batch
```

Agent 不能直接相信这些数字适用于当前代码和当前 trace。每次采用对应思路，必须复测：

- correctness；
- benchmark repeat；
- NCU bandwidth；
- shared memory bank conflict；
- registers/thread；
- occupancy；
- cache hit rate。

---

## 10. Decode mutation catalog

### D01 full step fusion

见 5.3。优先级最高。

### D02 state layout/thread mapping

见 5.4。优先级最高。

### D03 q/k reuse under GVA

见 5.5。中高优先级。

### D04 SMEM swizzle

见 5.6。适合 SMEM-staged 实现。

### D05 vectorized load/store

```yaml
mutation_id: D05_vectorized_state_load_store
change:
  - use float4 / uint4 / vectorized copy when state pointer and K dimension aligned
  - ensure tail-safe scalar fallback if alignment not guaranteed
expected_metrics:
  - higher memory transaction efficiency
  - fewer instructions for global load/store
risks:
  - misaligned address
  - aliasing issue with reinterpret_cast
  - vectorization may increase register pressure
```

### D06 load/store prefetch and double buffering

```yaml
mutation_id: D06_prefetch_next_tile
change:
  - prefetch q/k/gate or next state tile while computing current tile
  - use cp.async/TMA only if tile size and dependency justify overhead
expected_metrics:
  - lower memory latency stalls
risks:
  - extra SMEM reduces occupancy
  - decode single-token tiles may be too small to amortize pipeline
```

### D07 persistent scheduler

见 5.8。

### D08 warp specialization

```yaml
mutation_id: D08_warp_specialization_load_compute_store
change:
  - dedicate some warps to memory movement and others to dot/update/output
  - overlap load of next tile with compute on current tile when possible
expected_metrics:
  - improved overlap and latency hiding
risks:
  - synchronization overhead may exceed benefit
  - warp imbalance
  - harder to debug race conditions
```

### D09 output accumulation fusion

```yaml
mutation_id: D09_output_accumulate_during_update
change:
  - after v_delta is known, compute state_new and output partial in same loop before store
expected_metrics:
  - avoid rereading updated state for output
risks:
  - output must include both decayed state and outer update contribution
  - reduction precision
```

### D10 specialize by batch regime

```yaml
mutation_id: D10_batch_regime_specialization
variants:
  - small_batch_low_launch_overhead
  - medium_batch_occupancy_balanced
  - large_batch_bandwidth_saturation
change:
  - dispatch to different kernels or template parameters by batch size
risks:
  - dispatch overhead
  - too many variants complicate submission
```

### D11 register pressure control

```yaml
mutation_id: D11_register_pressure_control
change:
  - reduce concurrent V rows per thread
  - split old_v and output accumulation phases if spills dominate
  - use launch_bounds to guide compiler
expected_metrics:
  - fewer local memory spills
  - higher occupancy
risks:
  - more state passes if split incorrectly
```

### D12 low precision state experiments

见 5.9 与 7.5。低优先级，除非 rules permit hidden compression.

---

## 11. Prefill mutation catalog

### P01 chunk size autotune

见 6.3。

### P02 tcgen05 chunk matmul

见 6.4。

### P03 varlen scheduler

见 6.5。

### P04 persistent tile scheduler

见 6.6。

### P05 minimize state traffic

见 6.7。

### P06 gate cumulative preprocessing

```yaml
mutation_id: P06_gate_cumulative_preprocessing
change:
  - compute cumulative decay/log-gate terms per chunk in FP32
  - reuse them for chunk-local recurrence transformations
expected_metrics:
  - less repeated gate computation
  - more stable chunked formulation
risks:
  - extra memory pass
  - log/exp approximation error
```

### P07 tensor core tile shape autotune

```yaml
mutation_id: P07_tiled_mma_shape_autotune
candidate_shapes:
  - 64x64x32
  - 64x128x32
  - 128x64x32
  - 128x128x32
change:
  - autotune TiledMMA and TiledCopy shapes for chunk matmul pieces
risks:
  - tile shape valid for tcgen05 may have alignment constraints
  - too large tile increases SMEM/TMEM/register usage
```

### P08 split short and long sequences

```yaml
mutation_id: P08_short_long_sequence_split
change:
  - use simple kernel for short seqs
  - use chunked Tensor Core kernel for long seqs
expected_metrics:
  - avoid overhead on short seqs
  - maintain high throughput on long seqs
risks:
  - preprocessing and dispatch overhead
```

### P09 reduce packed indexing overhead

```yaml
mutation_id: P09_packed_index_fastpath
change:
  - precompute sequence/chunk offsets
  - use fast divmod or scheduler params to avoid repeated expensive division
expected_metrics:
  - lower integer overhead
risks:
  - index bug at sequence boundaries
```

### P10 final_state write optimization

```yaml
mutation_id: P10_final_state_write_policy
change:
  - write final_state only once per sequence/head
  - avoid per-chunk full-state write unless needed for API
expected_metrics:
  - lower HBM stores
risks:
  - MTP/intermediate state APIs may require more outputs
```

---

## 12. Anti-patterns

### A01 盲目追 Tensor Core

```yaml
anti_pattern: force_tensor_core_for_decode_gemv
why_bad:
  - decode N=1, Tensor Core tile cannot be filled naturally
  - state traffic dominates
  - data layout/repack overhead can exceed MMA benefit
allowed_only_if:
  - batch/head/token dimensions can be legally grouped into matrix-matrix
  - benchmark proves net speedup
```

### A02 多 kernel 分拆 decode step

```yaml
anti_pattern: split_decay_oldv_update_output_into_many_kernels
why_bad:
  - repeated state HBM reads/writes
  - launch overhead amplified
  - intermediate tensors pollute memory bandwidth
allowed_only_if:
  - individual kernels are reused across many tokens or CUDA Graph/persistent scheduling hides overhead
```

### A03 不处理 k/gate 数值范围就压低精度

```yaml
anti_pattern: naive_fp8_or_fp4_state_without_scale
why_bad:
  - recurrent state may overflow/underflow
  - per-head/tile dynamic range differs
  - long decode error accumulates
```

### A04 忽略 varlen prefill

```yaml
anti_pattern: pad_all_sequences_to_max_len
why_bad:
  - tail waste high
  - branch divergence and load imbalance
  - benchmark packed layout likely penalizes padding
```

### A05 把原文 performance table 当 universal truth

```yaml
anti_pattern: trust_article_bandwidth_numbers_without_reproducing
why_bad:
  - tile sizes, compiler, CUDA version, B200 clock, workload traces may differ
  - agent must measure on current harness
```

---

## 13. NCU / benchmark 诊断映射

```yaml
memory_bound_decode:
  symptoms:
    - high dram throughput or memory SOL
    - low FP32/Tensor utilization
    - long_scoreboard stalls high
  actions:
    - D01 full fusion
    - D02 coalesced mapping
    - D05 vectorized load/store
    - D09 output accumulation fusion

shared_memory_conflict:
  symptoms:
    - shared memory bank conflict metrics high
    - SMEM throughput lower than expected
  actions:
    - D04 swizzle
    - change tile layout
    - reduce non-unit stride accesses

occupancy_limited:
  symptoms:
    - low active warps
    - launch occupancy limited by registers/shared memory
  actions:
    - D11 register control
    - reduce V tile size
    - reduce SMEM staging footprint

launch_overhead_small_batch:
  symptoms:
    - small batch latency poor, GPU utilization low
  actions:
    - D06/D07 persistent scheduler
    - MTP unroll where applicable
    - CUDA graph / PDL experiments if allowed

prefill_compute_bound:
  symptoms:
    - Tensor Core utilization matters
    - chunked matmul dominates
  actions:
    - P02 tcgen05
    - P07 tile shape autotune
    - TMA / pipeline

prefill_load_imbalance:
  symptoms:
    - variable sequence lengths cause long tails
  actions:
    - P03 length-aware scheduling
    - P08 short/long split
    - P09 packed index fastpath
```

---

## 14. Agent 初始化 prompt

```markdown
You are a B200/SM100 GDN kernel optimization agent for FlashInfer-Bench.

You must initialize from this DocPack before writing code.

Task:
- Optimize GDN decode/prefill/MTP kernels for FlashInfer-Bench workloads.
- Use task contract as the source of truth for shapes, dtype, layout, and output semantics.
- Correctness is mandatory; faster incorrect kernels score zero.

Core facts:
- GDN decode is a single-token recurrent state update, usually memory-bound.
- GDN prefill must use chunkwise/scan/block recurrence to obtain enough parallelism.
- State is the central resource: avoid repeated HBM round trips.
- Low precision is attractive only if scale and FP32 accumulation preserve stability.
- Tensor Core is useful for prefill chunk matmul portions, not necessarily for decode GEMV.

Before every mutation:
1. Read the relevant task contract.
2. Read current best version and recent failed attempts.
3. Diagnose bottleneck from benchmark/NCU.
4. Retrieve at least one hardware fact and one recipe.
5. Propose exactly one mutation with expected metric movement.

After every mutation:
1. Run correctness.
2. Run sanitizer if memory/sync/layout changed.
3. Run benchmark with repeats.
4. Run NCU on key workload if performance changed materially.
5. Write success/failure card.

Never repeat a failed pattern without explaining what changed.
```

---

## 15. Query templates for retrieval agent

### Decode memory-bound query

```json
{
  "goal": "optimize gdn decode state update",
  "op": "gdn_decode",
  "hardware": "B200 SM100",
  "workload": "gdn_decode_qk4_v8_d128_k_last",
  "layout": "k-last [B, HV, V, K]",
  "symptoms": ["high DRAM", "low compute utilization", "long scoreboard"],
  "query": "GDN decode one pass state update k-last coalesced vectorized load shared memory swizzle B200"
}
```

### Prefill chunking query

```json
{
  "goal": "optimize gdn prefill chunked recurrence",
  "op": "gdn_prefill",
  "hardware": "B200 SM100",
  "workload": "gdn_prefill_qk4_v8_d128_k_last",
  "layout": "packed varlen k-last state",
  "symptoms": ["low parallelism", "varlen imbalance", "low tensor core utilization"],
  "query": "chunk gated delta rule prefill chunk size tcgen05 TiledMMA varlen cu_seqlens persistent scheduler"
}
```

### Stability query

```json
{
  "goal": "preserve correctness under low precision or fast math",
  "op": "gdn",
  "hardware": "B200 SM100",
  "symptoms": ["numerical mismatch", "overflow", "long sequence drift"],
  "query": "Gated Delta Net k normalization gate softplus sigmoid state fp32 accumulation block scale fp8 stability"
}
```

---

## 16. Minimum viable implementation roadmap

### Phase 1: Decode correctness-first baseline

1. Implement or inspect scalar/reference CUDA/Triton decode with exact formula.
2. Verify q/k/v/gate mapping and output-after-update semantics.
3. Add DPS-compliant signature.
4. Run correctness on qk4_v8 and other variants.

### Phase 2: Decode bandwidth-first optimization

1. Fuse full step into one kernel.
2. Use k-last coalesced mapping.
3. Add vectorized load/store with alignment guards.
4. Add output accumulation during update.
5. Profile bandwidth and long_scoreboard.

### Phase 3: Decode architecture-specific optimization

1. Introduce SMEM staging only if it reduces global traffic or helps reuse.
2. Add swizzle if SMEM bank conflicts appear.
3. Tune blockDim, V tile, K tile, warps per CTA.
4. Try persistent scheduler for small batch.
5. Try GVA q/k reuse.

### Phase 4: Prefill chunked baseline

1. Implement chunked recurrence matching reference.
2. Handle `cu_seqlens` and packed layout correctly.
3. Verify final_state for each sequence.
4. Compare against FlashInfer/FLA reference.

### Phase 5: Prefill Tensor Core path

1. Identify matmul-like sub-computations.
2. Use CuTe/CUTLASS/CuTe DSL TiledMMA/tcgen05.
3. Autotune chunk size and tile shape.
4. Add length-aware scheduler.
5. Minimize chunk-boundary state traffic.

### Phase 6: Low precision experiments

1. First preserve public FP32 state and only alter internal accumulation if allowed.
2. Add block scale only after FP32/BF16 path stable.
3. Validate long sequence drift and tolerance.
4. Use NCU to confirm traffic reduction outweighs scale overhead.

---

## 17. Acceptance checklist

Before accepting a candidate:

```text
[ ] DPS signature matches definition.
[ ] All dtypes match task contract.
[ ] q/k/v/gate head mapping is correct for GVA.
[ ] output uses updated state.
[ ] new_state/final_state matches reference.
[ ] correctness passes all target workloads.
[ ] sanitizer passes or known false positives are documented.
[ ] benchmark has repeat statistics, not a single lucky run.
[ ] no workload regresses beyond configured threshold.
[ ] NCU metrics support claimed bottleneck improvement.
[ ] success/failure card written back to lineage KB.
```

---

## 18. Compact summary for agent memory

```text
GDN differs from attention because its core resource is recurrent state, not just matrix multiply.
Decode: single-token, state read-modify-write, AI ~1 FLOP/byte, memory-bound. Optimize one-pass fusion, k-last coalescing, vectorized state load/store, SMEM swizzle if staged, GVA q/k reuse, small-batch launch overhead.
Prefill: variable-length packed sequence. Must chunk/scan recurrence; use Tensor Core only for chunk matmul-like pieces; handle cu_seqlens and state handoff carefully.
Stability: k/gate scale controls are mandatory; low precision state needs FP32 accumulation and block scale; recurrent and chunked forms must be numerically validated.
B200: tcgen05 is powerful for matmul, but decode GEMV usually cannot use it effectively. Shared memory is large but not enough to hold full state; use tiles.
```
