# MoE 专家分组 GEMM

同一层激活多个专家，每个专家拿到的 token 行数不同。gate/up 和 down 两次专家 GEMM 之间还需执行门控激活，最后按路由权重合并回 token 顺序。这条链直接影响 MoE 层耗时。

## 源码入口

`TritonExperts` 分两次调用 `invoke_fused_moe_triton_kernel`，中间有激活，后面有 `moe_sum`。底层 `fused_moe_kernel` 用 token 和专家索引选取输入与权重。BF16 的 CUDA 候选依配置选择。本版在 Hopper 上将两个 FlashInfer 候选后移，适合对照 Triton 在实际选择器中的位置。

- [Qwen3-MoE 前向](../../../vllm_source/vllm/model_executor/models/qwen3_moe.py#L219)
- [BF16 后端优先级](../../../vllm_source/vllm/model_executor/layers/fused_moe/oracle/unquantized.py#L52)
- [第一次专家 GEMM](../../../vllm_source/vllm/model_executor/layers/fused_moe/experts/triton_moe.py#L416)
- [激活与第二次 GEMM](../../../vllm_source/vllm/model_executor/layers/fused_moe/experts/triton_moe.py#L518)
- [Triton 专家 kernel](../../../vllm_source/vllm/model_executor/layers/fused_moe/fused_moe.py#L298)

## 第一个对照实验

固定专家权重与 top-k，改变 token 总数和每个专家实际收到的行数，观察 `BLOCK_SIZE_M` 对 padding 和吞吐的影响。分别计时专家部分和含路由、归并的完整 MoE 层。 [MoE 基准](../../../vllm_source/benchmarks/kernels/benchmark_moe.py)

[返回学习索引](../README.md)
