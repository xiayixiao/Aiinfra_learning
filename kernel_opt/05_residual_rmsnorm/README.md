# Residual + RMSNorm

Llama 每层对隐藏状态做归一化。带 residual 的路径既要产生归一化输出，又要保存加和后的 residual 供下一层使用。融合可以省下中间张量的一次写回和重读。

## 源码入口

从 decoder 的 `input_layernorm(hidden_states, residual)` 读到 `ir.ops.fused_add_rms_norm`。仓内 C++/CUDA 实现展示两个输出的语义。学习 Triton 时，可从 batch-invariant 模式使用的单行 `_rms_norm_kernel` 加上 residual 读取及保存。

- [Llama decoder](../../../vllm_source/vllm/model_executor/models/llama.py#L322)
- [RMSNorm 分发](../../../vllm_source/vllm/model_executor/layers/layernorm.py#L79)
- [vLLM C 实现注册](../../../vllm_source/vllm/kernels/vllm_c.py#L54)
- [融合 CUDA kernel](../../../vllm_source/csrc/layernorm_kernels.cu#L108)
- [单行 Triton 归约](../../../vllm_source/vllm/model_executor/determinism/batch_invariant.py#L1014)

## 第一个对照实验

固定 hidden size，分别观察少量和大量 token 下的开销。融合对照应包含独立 add 和 RMSNorm 两步，并分别校验归一化值与更新后的 residual。 [RMSNorm 基准](../../../vllm_source/benchmarks/kernels/benchmark_layernorm.py)

[返回学习索引](../README.md)
