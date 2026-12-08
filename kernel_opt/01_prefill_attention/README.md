# Prefill attention

一次为多个新 token 算 attention。同一块 K/V 可以服务多行 query，逐块维护最大值、指数和与加权输出，能省去把整张注意力分数矩阵写回显存。先看因果掩码，再看变长请求如何定位各自的 query 和历史 KV。

## 源码入口

从 Qwen3 的 `self.attn(q, k, v)` 进入 `Attention`。CUDA 后端按配置选取，FlashAttention 有变长调用，FlashInfer 有 prefill wrapper。Triton 后端在 `forward` 里调用 `unified_attention`，主循环的两次 `tl.dot` 之间执行 `softmax_step`。

- [Qwen3 attention 前向](../../../vllm_source/vllm/model_executor/models/qwen3.py#L161)
- [FlashAttention 后端](../../../vllm_source/vllm/v1/attention/backends/flash_attn.py#L1055)
- [FlashInfer prefill](../../../vllm_source/vllm/v1/attention/backends/flashinfer.py#L2323)
- [Triton 后端调用](../../../vllm_source/vllm/v1/attention/backends/triton_attn.py#L693)
- [Triton 分块主循环](../../../vllm_source/vllm/v1/attention/ops/triton_unified_attention.py#L545)
- [在线 softmax 更新](../../../vllm_source/vllm/v1/attention/ops/triton_attention_helpers.py#L462)

## 第一个对照实验

固定头数、head size 和 dtype，对比 `q512`、`q2k`、`q8k` 的耗时与 prompt tokens/s。再加入已有前缀的 chunk，验证因果边界和变长序列的输出。 [标准 prefill 基准配置](../../../vllm_source/benchmarks/attention_benchmarks/configs/standard_prefill.yaml)

[返回学习索引](../README.md)
