# SwiGLU 门控激活

合并投影会生成 `[tokens, 2d]` 的 gate/up。`SiluAndMul` 取前半做 SiLU、与后半逐元素相乘，并写出 `[tokens, d]`。它位于两次大投影之间，也可与下游动态量化一起处理。

## 源码入口

Llama MLP 在 `gate_up_proj` 和 `down_proj` 之间调用 `maybe_fused_act_quant`。`SiluAndMul` 同时给出 PyTorch 语义和 CUDA 调用。带分组 FP8 量化的 Triton 实现可用于学习怎样复用寄存器内的激活值。

- [Llama MLP](../../../vllm_source/vllm/model_executor/models/llama.py#L119)
- [SiluAndMul](../../../vllm_source/vllm/model_executor/layers/activation.py#L116)
- [普通 CUDA 实现](../../../vllm_source/csrc/activation_kernels.cu#L299)
- [带量化的 Triton 实现](../../../vllm_source/vllm/model_executor/layers/quantization/utils/fp8_utils.py#L365)

## 第一个对照实验

用相同 token 数和 intermediate size 比较独立 SiLU、乘法与融合版本。量化场景另用相同的缩放粒度，对比完整的激活加量化路径。 [激活基准](../../../vllm_source/benchmarks/kernels/benchmark_activation.py) · [融合量化基准](../../../vllm_source/benchmarks/kernels/benchmark_silu_mul_fp8_quant.py)

[返回学习索引](../README.md)
