# KV Cache 推理优化专题

本专题按技术演进顺序组织：

1. **KV Cache 历史脉络图**：从 Paged KV、Prefix Cache 到 HiCache、HiSparse、Layer Split。
2. **第 0 章基础技术**：Block 化 KV、Prefix/Radix Cache、FP8/FP4 KV、CPU Offloading/多级缓存、P/D 分离。
3. **近期工程热点**：HiCache、HiSparse、DSA Cache Layer Split、Unified Radix Cache、低比特 KV 与异步传输。
4. **GitHub 活跃度观察**：按 SGLang/vLLM 近半年 PR 标题关键词和合入情况观察工程投入。
5. **尚未成为主线成熟能力的研究方向**：HCAttention、HqeKV、Behavior-Preserving、KVP、KVCrush、KVServe、KVCC 等，并单独辨析 TurboQuant 的跨框架状态。

## 主报告

[打开 KV Cache 专题网页](./index.html) · [阅读 Markdown 原文](./SGLang-vLLM工程落地与研究阶段分类.md)

**核对日期：2026-12-16。** GitHub PR 统计是关键词活跃度指标，不等于独立功能数或生产部署验证。实际支持范围需结合框架版本、GPU、Attention Backend、模型结构和并行拓扑复核。
