# Q/K Norm 与 RoPE

Qwen3 对 Q 和 K 分别按 head 做 RMSNorm，再按位置做旋转位置编码（RoPE）。这些操作连续读写同一批元素。普通 Llama 源码提供只用 RoPE 的参照。

## 源码入口

先读 Qwen3 的展开写法，再读 `QKNormRoPEFusionPass` 如何匹配该模式、检查 dtype 和 head size。Qwen3-Next 的全注意力层在满足门控、位置编码及设备条件时有显式 Triton 调用，可对照观察它怎样处理附加的 gate。

- [Qwen3 的 Q/K 处理顺序](../../../vllm_source/vllm/model_executor/models/qwen3.py#L163)
- [Llama 的 RoPE 调用](../../../vllm_source/vllm/model_executor/models/llama.py#L229)
- [编译融合条件](../../../vllm_source/vllm/compilation/passes/fusion/qk_norm_rope_fusion.py#L196)
- [Qwen3-Next 分支](../../../vllm_source/vllm/model_executor/models/qwen3_next.py#L397)
- [带 gate 的 Triton 实现](../../../vllm_source/vllm/model_executor/layers/fused_qk_norm_rope.py#L17)

## 第一个对照实验

用相同的 QKV、位置、旋转维数和权重，对齐 Q/K 输出。普通 RoPE 的基准能给出单算子基线。衡量融合收益时，应给整段 Q/K Norm + RoPE 计时。 [RoPE 基准](../../../vllm_source/benchmarks/kernels/benchmark_rope.py)

[返回学习索引](../README.md)
