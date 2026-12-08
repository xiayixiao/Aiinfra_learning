# INT4 W4A16 权重量化 GEMM

W4A16 保留 16 位激活，只压缩权重。对小 M 的投影，减小权重读取量可能降低延迟。计算时还要解包 4 位权重，并按组应用 scale 和可选零点。

## 源码入口

以 AutoGPTQ 的 `choose_mp_linear_kernel` 为入口，追踪两种可对照的实现。Marlin 路径会重排权重并调用专用 kernel。Triton W4A16 将解包、反量化、点积写在同一个 K 循环里。后端取决于权重格式、硬件和层形状。

- [AutoGPTQ 后端选择](../../../vllm_source/vllm/model_executor/layers/quantization/auto_gptq.py#L349)
- [混合精度后端选择器](../../../vllm_source/vllm/model_executor/kernels/linear/__init__.py#L876)
- [Marlin 执行入口](../../../vllm_source/vllm/model_executor/kernels/linear/mixed_precision/marlin.py#L181)
- [Triton W4A16](../../../vllm_source/vllm/model_executor/kernels/linear/mixed_precision/triton_w4a16.py#L40)

## 第一个对照实验

选一个受支持的 4 位分组格式，扫 M 并与同形状 BF16 投影对比。将模型加载阶段的权重重排和每一步推理耗时分开，先验证反量化权重的矩阵乘结果。 [Marlin 基准](../../../vllm_source/benchmarks/kernels/benchmark_marlin.py)

[返回学习索引](../README.md)
