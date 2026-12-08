# FP8 激活量化与 scaled GEMM

FP8 W8A8 将权重与激活都表示为 8 位。动态量化激活时还需计算 scale。按块缩放的 GEMM 在 K 维累加时要应用相应的激活 scale 和权重 scale。

## 源码入口

从 `Fp8LinearMethod` 跟到 `init_fp8_linear_kernel`。当前 CUDA 的 block-scaled 候选包含 FlashInfer、DeepGEMM、CUTLASS、Triton 等，逐项检查支持条件。仓内 `_per_token_group_quant_fp8` 和 `_w8a8_triton_block_scaled_mm` 分别展示分组量化和矩阵乘。

- [FP8 线性层初始化](../../../vllm_source/vllm/model_executor/layers/quantization/fp8.py#L347)
- [CUDA 分块量化后端候选](../../../vllm_source/vllm/model_executor/kernels/linear/__init__.py#L485)
- [Triton 激活量化](../../../vllm_source/vllm/model_executor/layers/quantization/utils/fp8_utils.py#L83)
- [Triton 分块 scaled GEMM](../../../vllm_source/vllm/model_executor/layers/quantization/utils/fp8_utils.py#L841)

## 第一个对照实验

保持 M/N/K 和量化格式一致，分别测已量化输入的 GEMM、动态量化加 GEMM、BF16 基线。比较单次延迟，并用高精度参考检查 scale 的方向以及输出误差。 [FP8 GEMM 基准](../../../vllm_source/benchmarks/kernels/benchmark_fp8_gemm.py) · [Block FP8 GEMM 基准](../../../vllm_source/benchmarks/kernels/benchmark_block_fp8_gemm.py)

[返回学习索引](../README.md)
