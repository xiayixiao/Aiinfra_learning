# MoE 路由与 token 分组

router 为每个 token 选择专家和权重。专家 GEMM 需要知道哪些 token 属于本专家。分桶、索引和按 tile 对齐会引入开销，尤其在每个专家只分到很少 token 时。

## 源码入口

Qwen3-MoE 将 gate 和 `top_k` 交给 `FusedMoEFactory`。从 runner 的 gate 投影读到 `fused_topk`，再看 Triton 专家路径使用的 `_prepare_expert_assignment`。常规分支生成对齐后的 token 索引，满足小批条件时可跳过对齐。

- [Qwen3-MoE 配置](../../../vllm_source/vllm/model_executor/models/qwen3_moe.py#L201)
- [runner 的 gate](../../../vllm_source/vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L907)
- [Top-k 分发](../../../vllm_source/vllm/model_executor/layers/fused_moe/router/fused_topk_router.py#L143)
- [CUDA Top-k](../../../vllm_source/csrc/moe/topk_softmax_kernels.cu#L856)
- [专家分配条件](../../../vllm_source/vllm/model_executor/layers/fused_moe/fused_moe.py#L1541)
- [块对齐及输出约定](../../../vllm_source/vllm/model_executor/layers/fused_moe/moe_align_block_size.py#L55)

## 第一个对照实验

固定 expert 数与 top-k，比较均匀和倾斜路由，分别记录 Top-k 与分组耗时，以及对齐后行数和实际分配行数之比。Triton 练习可从一行 router logits 的 top-k 开始。 [Top-k 基准](../../../vllm_source/benchmarks/kernels/benchmark_fused_topk.py) · [对齐基准](../../../vllm_source/benchmarks/kernels/benchmark_moe_align_block_size.py)

[返回学习索引](../README.md)
