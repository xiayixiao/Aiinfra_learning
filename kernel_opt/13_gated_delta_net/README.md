# Gated DeltaNet 状态更新

Qwen3-Next 和 Qwen3.5 按层类型选择 `linear_attention` 或 `full_attention`。前者使用 Gated DeltaNet（GDN）。decode 每步读取并更新各序列的递推状态。状态大小与读写方式决定了这一层的优化方向。

## 源码入口

先看 Qwen GDN 如何选择 prefill backend，再读 Triton 的 chunk 状态计算，以及 packed decode 的 `fused_recurrent_gated_delta_rule_packed_decode_kernel` 如何按槽位更新状态。完整注意力层仍按模型的全注意力分支执行。

- [Qwen3-Next 层分发](../../../vllm_source/vllm/model_executor/models/qwen3_next.py#L500)
- [Qwen3.5 层分发](../../../vllm_source/vllm/model_executor/models/qwen3_5.py#L149)
- [GDN prefill backend](../../../vllm_source/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L356)
- [Triton chunk 状态更新](../../../vllm_source/vllm/third_party/flash_linear_attention/ops/chunk_delta_h.py#L45)
- [GDN decode 调用](../../../vllm_source/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2001)
- [Triton 递推 kernel](../../../vllm_source/vllm/third_party/flash_linear_attention/ops/fused_recurrent.py#L257)

## 第一个对照实验

从仓内 packed decode 正确性用例取代表性 shape，核对输出及最终状态，再分别计时单步 decode 和多 token prefill。基准需保留线上常见的非连续 QKV stride 与状态槽位映射。 [Packed decode 对照测试](../../../vllm_source/tests/kernels/fla/test_fused_recurrent_packed_decode.py)

[返回学习索引](../README.md)
