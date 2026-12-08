# MLA 潜变量注意力

DeepSeek V2/V3 的 MLA 路径把 KV 的共享低秩表示及位置编码分量保存在缓存中。处理单个新 token 时，可利用投影的结合顺序，避免为所有历史 token 展开每个头的完整 K/V。

## 源码入口

`use_mla` 决定是否创建 `DeepseekV2MLAAttention`。先看公共层文件开头列出的张量和两种计算顺序，再看 prefill backend 与 decode 的 `forward_mqa` 如何分工。`TritonMLAImpl` 调用 `decode_attention_fwd`，可跟到分段计算和归约。

- [模型分支](../../../vllm_source/vllm/model_executor/models/deepseek_v2.py#L1289)
- [MLA 张量与计算顺序](../../../vllm_source/vllm/model_executor/layers/attention/mla_attention.py#L12)
- [MLA prefill 执行](../../../vllm_source/vllm/model_executor/layers/attention/mla_attention.py#L3225)
- [Triton MLA decode 调用](../../../vllm_source/vllm/v1/attention/backends/mla/triton_mla.py#L328)
- [Triton decode 实现](../../../vllm_source/vllm/v1/attention/ops/triton_decode_attention.py#L755)

## 第一个对照实验

按实际模型的 latent rank、位置编码维数、头数和缓存 dtype 估算每个 token 的缓存字节数。在固定这些维度的条件下分别测 prefill 与长上下文 decode。 [MLA prefill 配置](../../../vllm_source/benchmarks/attention_benchmarks/configs/mla_prefill.yaml) · [MLA decode 配置](../../../vllm_source/benchmarks/attention_benchmarks/configs/mla_decode.yaml)

[返回学习索引](../README.md)
