# Dense GEMM

线性层计算 X[M,K] × W[N,K]ᵀ。M 是本步在该设备上参与投影的 token 行数。长 prefill 往往提供更多权重复用。小批量 decode 往往更受读取权重的成本影响。QKV 合并投影和 gate/up 合并投影是实际可见的形状。

## 源码入口

Llama 的 Attention 和 MLP 提供四种投影形状。未量化 CUDA `linear_backend=auto` 的普通路径经 `UnquantizedLinearMethod` 和 `default_unquantized_gemm` 调用 `torch.nn.functional.linear`。仓内 `matmul_kernel_persistent` 是 batch-invariant 路径的 Triton 实例，适合研究 M/N/K 分块。

- [Llama Attention](../../../vllm_source/vllm/model_executor/models/llama.py#L229)
- [Llama MLP](../../../vllm_source/vllm/model_executor/models/llama.py#L119)
- [未量化线性层](../../../vllm_source/vllm/model_executor/layers/linear.py#L166)
- [GEMM 分发](../../../vllm_source/vllm/model_executor/layers/utils.py#L679)
- [默认 F.linear 调用](../../../vllm_source/vllm/model_executor/layers/utils.py#L83)
- [Triton 持久化 GEMM](../../../vllm_source/vllm/model_executor/determinism/batch_invariant.py#L49)

## 第一个对照实验

从仓内权重形状表选一组 K、N，固定 dtype，将 M 从 1 增至数百。小 M 看单次延迟，大 M 同时看 TFLOP/s。基线使用相同形状的 `torch-bf16`。 [模型投影形状](../../../vllm_source/benchmarks/kernels/benchmark_shapes.py) · [BF16 基线分支](../../../vllm_source/benchmarks/kernels/benchmark_fp8_gemm.py#L112)

[返回学习索引](../README.md)
