# vLLM 推理 kernel 优化学习索引

**第一批先读 prefill attention、paged decode attention 和 dense GEMM，再把 KV cache 写入与 decode 的读取连起来。** Prefill 和 decode 分别用于处理 prompt 和逐步生成新 token，两者都要执行 attention 和 MLP 的线性投影。长 prompt 优先观察 prefill attention 与大 M 的投影。低并发 decode 优先观察权重读取，以及上下文变长后 KV 读取量的变化。

本索引基于本地 `vllm_source`，提交 `db3b0f0fae`（2026-10-21）。以 NVIDIA CUDA 上的 V1 文本生成为基线，从 Llama、Qwen3 的 forward 跟到实际后端，并按量化格式、MoE 与混合注意力架构保留相应专题。排序依据是前向路径覆盖范围、读写量和矩阵形状。本次进行了静态核对，目录中的基准是后续测量入口，尚无特定 GPU 或模型的耗时占比。 [Llama decoder](../../vllm_source/vllm/model_executor/models/llama.py#L322) · [Qwen3 attention](../../vllm_source/vllm/model_executor/models/qwen3.py#L161)

## 从模型走到 kernel

以 Llama 为例，单层依次执行 RMSNorm、QKV 投影、RoPE、attention、O 投影、带残差的 RMSNorm、gate/up 投影、SwiGLU 和 down 投影。KV cache 的更新由 attention 层与后端协作完成。对照这个顺序看 trace，可以分清某段时间属于投影、读历史 KV，还是写本步新增的 K/V。 [Attention 与 O 投影](../../vllm_source/vllm/model_executor/models/llama.py#L229) · [MLP 投影与激活](../../vllm_source/vllm/model_executor/models/llama.py#L119) · [Attention 层调用](../../vllm_source/vllm/model_executor/layers/attention/attention.py#L551) · [缓存更新入口](../../vllm_source/vllm/model_executor/layers/attention/attention.py#L738)

对于纯文本、因果、非 MLA 的自动 attention 选择，此版 CUDA 在计算能力主版本 10 上先尝试 FlashInfer，在其他主版本上先尝试 FlashAttention。选择器再按当前配置过滤不支持的候选。Triton 是这里可直接阅读和实验的实现。普通未量化 CUDA Linear 的默认路径走 PyTorch `F.linear`。MoE 和量化 Linear 各有独立选择器。 [Attention 后端顺序](../../vllm_source/vllm/platforms/cuda.py#L157) · [兼容性筛选](../../vllm_source/vllm/platforms/cuda.py#L399) · [未量化 Linear 分发](../../vllm_source/vllm/model_executor/layers/utils.py#L679) · [MoE 选择](../../vllm_source/vllm/model_executor/layers/fused_moe/oracle/unquantized.py#L52) · [FP8 选择](../../vllm_source/vllm/model_executor/kernels/linear/__init__.py#L737)

## 专题目录

| 适用范围 | 学习要点 | 首先要回答的问题 |
| --- | --- | --- |
| 通用主线 | [Prefill attention](01_prefill_attention/README.md) | 长 prompt 的 QKᵀ、在线 softmax、PV 如何分块融合 |
| 通用主线 | [Paged decode attention](02_paged_decode_attention/README.md) | 单 token 如何读取历史 KV，何时值得切分 KV 再归约 |
| 通用主线 | [Dense GEMM](03_dense_gemm/README.md) | QKV、O、gate/up、down 投影在不同 token 数下如何利用权重复用 |
| 通用配套 | [KV cache 写入](04_kv_cache_write/README.md) | 新 K/V 如何按 slot 写入物理页 |
| 逐层融合 | [Residual + RMSNorm](05_residual_rmsnorm/README.md) | 如何把残差相加与行归约放进一次遍历 |
| 逐层融合 | [Q/K Norm 与 RoPE](06_qk_norm_rope/README.md) | 投影后的 Q、K 如何减少往返显存的次数 |
| 逐层融合 | [SwiGLU 门控激活](07_swiglu/README.md) | 如何减少 gate/up 中间结果的显存流量 |
| 量化模型 | [FP8 激活量化与 scaled GEMM](08_fp8_scaled_gemm/README.md) | scale 粒度和量化开销怎样影响低精度投影 |
| 量化模型 | [INT4 W4A16 权重量化 GEMM](09_weight_only_gemm/README.md) | 压缩权重带来的带宽收益能否覆盖解包成本 |
| MoE 模型 | [MoE 路由与 token 分组](10_moe_routing/README.md) | 如何将每个 token 的 top-k 选择变成专家可用的计算块 |
| MoE 模型 | [MoE 专家分组 GEMM](11_moe_expert_gemm/README.md) | 如何批量执行许多行数不同的专家矩阵乘 |
| DeepSeek MLA 模型 | [MLA 潜变量注意力](12_mla/README.md) | 压缩 KV 后，prefill 和 decode 怎样权衡计算与显存读取 |
| Qwen 混合注意力模型 | [Gated DeltaNet 状态更新](13_gated_delta_net/README.md) | 线性注意力层如何做分块预填充和递推解码 |

## 如何取舍

- **模型决定优先级。** 跑 Qwen3-MoE 时，应把路由和两次专家 GEMM 提到第一批。跑 DeepSeek V2/V3 的 MLA 层时，改看压缩 KV 的 attention。跑 Qwen3.5 时，先看配置里的 `layer_type`，线性注意力层优先看 GDN 状态更新。 [Qwen3-MoE](../../vllm_source/vllm/model_executor/models/qwen3_moe.py#L201) · [DeepSeek MLA](../../vllm_source/vllm/model_executor/models/deepseek_v2.py#L1289) · [Qwen3.5 层类型](../../vllm_source/vllm/model_executor/models/qwen3_5.py#L149)
- **融合看整段数据流。** RMSNorm、RoPE、SwiGLU 都逐层出现。挑选融合点时，计算省掉的中间读写和 kernel 启动次数，再比较完整前后两段。单次微基准可通过 attention 套件、层基准及模型 TP 切分后的真实形状复核。 [Attention 基准说明](../../vllm_source/benchmarks/attention_benchmarks/README.md) · [投影形状表](../../vllm_source/benchmarks/kernels/benchmark_shapes.py)
- **排除历史实现与已弃用入口。** 早期 PagedAttention 文档已标注为历史材料。分页 KV 的当前学习入口见专题 02、04。此 checkout 的 `benchmark_paged_attention.py` 明确限定 ROCm，CUDA attention 对照使用 `standard_prefill.yaml`、`standard_decode.yaml`。`fbgemm_fp8` 和 `fp_quant` 已列入弃用量化方法，FP8 分块 GEMM 仍有在用的独立路径。 [本地历史说明](../../vllm_source/docs/design/paged_attention.md#L4) · [旧名基准的设备检查](../../vllm_source/benchmarks/kernels/benchmark_paged_attention.py#L147) · [弃用清单](../../vllm_source/vllm/model_executor/layers/quantization/__init__.py#L52) · [当前 FP8 后端](../../vllm_source/vllm/model_executor/kernels/linear/__init__.py#L485)
- **单模型特例按目标选读。** 例如 Muse Spark 专用的 QK Norm、RoPE 与 KV 写入融合依赖该模型的数据布局，通用课程先用 Qwen3 的前向和融合条件解释这一问题。 [Muse Spark 专用实现](../../vllm_source/csrc/fused_muse_spark_qknorm_rope_kv_insert_kernel.cu) · [Qwen3 的 Q/K 与 RoPE](../../vllm_source/vllm/model_executor/models/qwen3.py#L163)
