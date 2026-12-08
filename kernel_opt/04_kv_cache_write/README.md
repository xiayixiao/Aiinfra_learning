# KV cache 写入

写入处理本步新增的 token。`slot_mapping[token]` 给出物理槽位，将它除以页大小和对页大小取模，分别得到物理块号与块内位置。decode 的历史读取则沿每条序列的 `block_table` 寻址。这两个方向适合对照学习。

## 源码入口

从后端的 `do_kv_cache_update` 跟到 `reshape_and_cache`。Triton 实现先跳过负槽位，再按布局和 stride 计算地址。FP8 KV 配置还会改变存储类型及缩放处理。

- [FlashAttention 缓存更新](../../../vllm_source/vllm/v1/attention/backends/flash_attn.py#L1430)
- [Triton 缓存更新](../../../vllm_source/vllm/v1/attention/backends/triton_attn.py#L794)
- [Triton 写入 kernel](../../../vllm_source/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py#L33)

## 第一个对照实验

在两种实现都支持的 NHD 布局下比较 CUDA 和 Triton，固定写入 token 数看耗时及有效 GB/s。用打乱的槽位、跨页写入和负槽位验证未更新位置保持原值。 [KV 写入基准及布局条件](../../../vllm_source/benchmarks/kernels/benchmark_reshape_and_cache_flash.py#L43)

[返回学习索引](../README.md)
