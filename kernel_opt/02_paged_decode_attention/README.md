# Paged decode attention

常规 decode 每个请求只有一行新 query，却要遍历可见的历史 KV。上下文变长会增加读取量。低并发下，还要考虑有多少独立任务可以铺满 GPU。

## 源码入口

沿 `block_table` 看逻辑 token 位置如何映射到物理页。Triton 与 prefill 共用 `kernel_unified_attention`，开启分段时增加 KV 方向的并行度，最后由 `reduce_segments` 按各段最大值和指数和合并输出。`use_3d` 同时检查可用工作区、query 形状和并行任务数。

- [Triton 页表查找](../../../vllm_source/vllm/v1/attention/ops/triton_unified_attention.py#L432)
- [分段选择条件](../../../vllm_source/vllm/v1/attention/ops/triton_unified_attention.py#L1070)
- [分段归约](../../../vllm_source/vllm/v1/attention/ops/triton_unified_attention.py#L700)
- [FlashInfer decode 调用](../../../vllm_source/vllm/v1/attention/backends/flashinfer.py#L2546)

## 第一个对照实验

先固定 batch 比较 1K、8K、32K 上下文，再固定上下文改变 batch 和 Q/KV 头数比。记录每步耗时，检查分段多出的归约开销何时能被并行收益抵消。 [标准 decode 基准配置](../../../vllm_source/benchmarks/attention_benchmarks/configs/standard_decode.yaml)

[返回学习索引](../README.md)
