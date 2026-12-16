# KV Cache 推理优化技术全景：历史脉络、近期热点与前沿研究

> **资料核对日期：2026-12-16**  
> **重点观察窗口：2026-06-16 至 2026-12-16**  
> **研究对象：** 大模型推理中的 KV Cache 存储、复用、分层、传输、稀疏化与动态压缩。  
> **主要证据：** SGLang / vLLM 官方文档、GitHub 主线 PR、项目博客及公开论文。  
> **阅读方式：** 先看时间线，再看第 0 章的基础技术，随后重点阅读 HiCache、HiSparse、Layer Split 等近期工程热点，最后看尚未进入主流引擎主线的研究方向。

---

## KV Cache 技术演进时间线

这张图按“技术首次提出或进入主流推理引擎的可核实里程碑”排列。不同技术的论文提出时间、PR 创建时间、PR 合并时间和正式发布版本可能不同；图中标注的是可追溯的代表性工程节点，不代表学术界最早提出时间。

```mermaid
timeline
    title KV Cache 推理优化技术演进
    2023 : PagedAttention / Block 化 KV
         : vLLM 将 KV 分页管理带入主流推理引擎
    2024 : Prefix Cache / RadixAttention
         : 复用相同 Token 前缀的 KV，减少重复 Prefill
         : FP8 KV Cache 进入主流推理框架
    2025-02 : SGLang HiCache GPU + CPU 两级缓存起步
           : PR #2693
    2025-06 : vLLM CPU KV Offloading 开始合入
           : PR #19848
    2025-07 : HiCache 高效 CPU-GPU 传输与 L3 外部存储
           : PR #7313 / #7704
    2025-H2 : P/D 分离与 KV Connector 体系持续成熟
            : KV 从 Prefill 节点传输至 Decode 节点
    2026-03 : SGLang HiSparse 合入
            : Sparse Attention 的 Host KV + GPU Hot Buffer
    2026-04 : HiCache 扩展 Recurrent / Auxiliary State
            : 混合模型缓存不再只有 KV Tensor
    2026-07 : GLM-5.2 DSA Cache Layer Split 合入
            : Prefill CP ranks 分片持有不同 KV/Indexer 层
    2026-08 : HiCache 状态恢复、分支检查点、Buffer-only
            : 扩展可恢复状态与 Host 内存角色
    2026-08 : vLLM HiSparse 主体能力持续合入
            : Sparse-MLA Decode Hot Buffering
    2026-09 : Unified Radix Cache
            : 统一管理 Full / SWA / Mamba / DSA 等混合状态
    2026-10 : HiCache Hybrid Model 与 Mooncake L3 工程化
            : 更完整的跨层状态恢复与远端缓存
    2026-12 : HiSparse 与 HiCache 深度融合
            : SSD Tier、跨 DP Host Pool、L3 Prefetch、异步流水线
```

### 一眼看懂演进方向

```text
Block 化管理
    ↓
Prefix / Radix 复用
    ↓
KV 低精度表示（FP8 / FP4 / TurboQuant）
    ↓
GPU → CPU → SSD / Remote Store 多级缓存
    ↓
P/D 分离：KV 成为跨节点传输对象
    ↓
面向稀疏 Attention 的 KV 分层（HiSparse）
    ↓
按层切分 KV 所有权（DSA Cache Layer Split）
    ↓
混合模型状态统一缓存（Unified Radix / HiCache）
    ↓
未来：动态精度 + 动态淘汰 + 预测预取 + Attention 联合调度
```

> **时间线的边界：** PagedAttention、Prefix/Radix Cache、FP8 KV、CPU Offloading 和 P/D 分离是近半年之前已形成的基础设施。本报告不把它们包装成“最近半年新技术”，而是在第 0 章简要说明，后续重点放在近期的新架构与新优化。

---

# 第 0 章：近半年之前形成的 KV Cache 基础技术

本章只介绍技术作用和解决的问题，不讨论它们分别在哪个引擎中落地。

## 0.1 Block 化 KV Cache / Paged KV

将连续 KV Tensor 拆成固定大小的 Block/Page，通过 Block Table 或页表式映射管理 KV 的分配、释放、复用。

主要解决：
- 不同请求长度差异导致的显存碎片。
- 请求动态进入、退出时 KV 内存难以高效管理。
- Prefix 复用、KV 迁移和分布式传输缺乏统一管理粒度。

需要区分：Block 化主要是内存组织和管理方式，本身不减少每个 Token 的 KV 表示字节数。

## 0.2 Prefix Cache / Radix Cache

利用 Token 前缀完全相同这一条件复用已经计算过的 KV，避免重复 Prefill。

- Prefix Cache 是功能概念：缓存并复用相同前缀。
- Radix Tree / Radix Cache 是一种组织和查找前缀的结构。
- RadixAttention 将前缀树缓存与 Attention 请求处理结合。
- 命中依赖 Token 序列一致，不是语义相似就能复用。

主要收益：减少重复 Prefill 计算、降低 TTFT、提高共享 Prompt 场景的有效吞吐。

## 0.3 FP8 / FP4 KV Cache

将 KV 从 BF16/FP16 转成低比特表示，降低 HBM 占用和 KV 读取流量。

| 格式 | 相对 BF16 理论存储量 | 主要问题 |
|---|---:|---|
| FP8 | 约 1/2 | Scale 粒度、量化误差、Kernel 是否融合 |
| FP4 | 约 1/4 | Scale/Block 元数据、硬件与 Attention Backend 限制 |
| INT8 | 约 1/2 | 对称/非对称量化、RoPE 维度、反量化开销 |

理论容量收益不等于吞吐同比例增长。真正收益取决于 KV 是否是瓶颈、Attention Kernel 是否直接消费低精度数据，以及量化/反量化是否进入关键路径。

## 0.4 CPU KV Offloading / 多级缓存

把暂时不在 GPU 活跃工作集中的 KV 保存到 Host DRAM，必要时再恢复；进一步扩展到 SSD 或远端存储。

典型层级：

```text
GPU HBM (热数据)
    ↕
CPU DRAM (温数据 / staging)
    ↕
SSD / Distributed KV Store (冷数据)
```

核心权衡不是单纯的容量，而是：
- 命中后恢复是否比重新 Prefill 更便宜。
- D2H/H2D、Host/SSD、跨节点传输是否可重叠。
- 淘汰与预取是否会挤占计算和网络资源。
- 多级缓存的一致性、元数据和失败恢复成本。

## 0.5 P/D 分离与 KV Transfer

Prefill 与 Decode 放在不同实例或节点，Prefill 计算 KV 后传给 Decode 使用。

P/D 分离解决的是算力资源解耦和 TTFT/TPOT 调优问题；KV Transfer 是其关键数据通路。传输性能取决于：
- KV Layout 是否适合大块 DMA/RDMA。
- TP/PP/CP/DP 拓扑是否匹配。
- 是否需要跨设备重排、Gather/Scatter。
- 是否能与 Prefill/Decode 计算重叠。
- 传输失败时能否重试、回退或重新计算。

---

# 第 1 章：HiCache —— 从 GPU Prefix Cache 到多级、分布式 KV 状态缓存

<badge>近半年最值得跟踪的系统方向</badge>

## 1.1 核心思想

HiCache 不只是把 KV 从 GPU 搬到 CPU，而是把 Prefix Cache 扩展成多级缓存系统：

```text
                 HiRadixTree / Cache Controller
                            |
             ┌──────────────┼──────────────┐
             |              |              |
          L1: GPU         L2: Host       L3: External
           HBM             DRAM          Store / SSD
             |              |              |
          最低延迟       大容量本地层       最大容量
             └──────────────┼──────────────┘
                            |
                  Match / Prefetch / Backup
                            |
                     Scheduler / Request
```

HiRadixTree 节点不仅表示前缀 Token 区间，还记录对应 KV 位于哪些缓存层。请求到来时先做本地匹配，再按需预取；新 KV 生成后根据策略写回低层。

## 1.2 近期演进脉络

| 时间 | 工程里程碑 | 代表 PR / 资料 |
|---|---|---|
| 2025-02-24 | GPU + CPU 两级缓存起步 | [#2693](https://github.com/sgl-project/sglang/pull/2693) |
| 2025-07-07 | CPU-GPU 高效传输优化 | [#7313](https://github.com/sgl-project/sglang/pull/7313) |
| 2025-07-18 | L3 外部存储层 | [#7704](https://github.com/sgl-project/sglang/pull/7704) |
| 2026-04-14 | Recurrent / Auxiliary State 缓存 | [#21259](https://github.com/sgl-project/sglang/pull/21259) |
| 2026-08-06 | Target / Draft 状态恢复 | [#30393](https://github.com/sgl-project/sglang/pull/30393) |
| 2026-08-10 | 增量分支检查点备份 | [#33639](https://github.com/sgl-project/sglang/pull/33639) |
| 2026-08-19 | Host Buffer-only 模式 | [#34798](https://github.com/sgl-project/sglang/pull/34798) |
| 2026-10 | Hybrid Model 与 Mooncake L3 工程优化 | [SGLang HiCache Blog](https://www.sglang.io/blog/hicache) |

## 1.3 近半年最重要的优化点

### A. Layer-first / Page-first / Page-first-direct Layout

这是 HiCache 中非常值得从源码理解的部分。

GPU Attention 计算天然按 Layer 访问 KV，而 L3 存储更希望按 Page 批量读写。两者数据组织不同：

- `layer_first`：数据按 Layer 组织，适合 GPU 逐层计算。
- `page_first`：同一个 Page 的跨层 KV 尽量连续，适合 Host→L3 大块 IO。
- `page_first_direct`：在 Page 内按 Layer 组织成适合聚合搬运的区域，减少 L2→GPU 的细碎传输。

核心不是改变 KV 数学内容，而是让同一份 KV 在计算布局和存储布局之间高效搬运。

**工程影响：**
- Page-first 能减少 L3 读写的碎片化和小 IO 数量。
- Page-first-direct 进一步改善恢复到 GPU 时的传输粒度。
- Layout 转换自身有成本，必须测算搬运带宽收益能否覆盖重排开销。

参考：[HiCache System Design](https://docs.sglang.ai/advanced_features/hicache_design)。

### B. Compute-Transfer Overlap

在 Prefill 计算第 N 层时，提前把第 N+1 层所需 KV 从 Host 搬到 GPU，尽量隐藏 H2D 延迟。

```text
时间 →
GPU Compute:  [Layer N Compute] [Layer N+1 Compute] [Layer N+2 Compute]
H2D Transfer:        [Load N+1 KV]       [Load N+2 KV]
```

需要关注：
- 预取窗口是否足够大。
- 传输是否与计算争抢 SM、Copy Engine 或内存带宽。
- Layer N+1 的 KV 是否能提前确定。
- 发生 Cache Miss、请求取消或调度变化时如何处理过期预取。

### C. GPU-assisted I/O Kernel 与 Staged Write-back

除标准异步 memcpy 外，使用 GPU Kernel 做 KV Gather、Relayout、Staging，再执行大块写回。

代表 PR：
- [#56252 GPU page staging for page-unified direct-linker](https://github.com/sgl-project/sglang/pull/56252)
- [#39606 staged write-back for page-unified KV layout](https://github.com/sgl-project/sglang/pull/39606)

#39606 的实现说明中包含 MHA 与 MLA 两类布局，并通过 GPU Relayout Kernel 把每层 KV 聚合到连续 Staging Page；其 PR 测试报告覆盖 H20 上的 MHA/MLA 正确性测试。注意该 PR 明确指出其实现范围是 Write-back Primitive，Host Pool Integration 和 Load-back 不在该 PR 范围内。

### D. Buffer-only Host Memory

传统 L2 Host Cache 会长期保存 GPU KV 的副本；Buffer-only 的思路是让 Host 主要作为 GPU 与 L3 之间的传输缓冲区，避免在 L3 已保存数据的情况下，仍长期占用大量 Host DRAM 保存重复副本。

适用前提：
- L3 读写足够稳定。
- 冷数据可以从 L3 恢复。
- Host DRAM 更适合做短期 staging，而不是长期保留缓存。

代价是 L3 恢复路径可能增加延迟；它不是所有场景都比常规 L2 Cache 更好。

### E. Hybrid Model State Recovery

混合模型不只有标准 Attention KV：
- Full Attention KV。
- Sliding Window Attention 状态。
- Mamba / Linear Attention Recurrent State。
- DSA Indexer Cache。
- Speculative Decoding Draft State。

如果 Prefix 命中但缺少对应的 recurrent / auxiliary state，模型就无法从该前缀正确继续。因此缓存对象逐渐从“KV Tensor”扩展为“可恢复的模型执行状态”。

### F. L3 Prefetch Window

2026-12-16 SGLang 有新增 PR：[#58682 Add an L3 prefetch window for HiCache and the direct linker](https://github.com/sgl-project/sglang/pull/58682)。

目标是让 L3 预取更早启动，减少请求到来后才开始远端读取的等待时间。该 PR 在核对时仍为 Open，不能当作已合入能力。

## 1.4 HiCache 需要重点监控的指标

- L1/L2/L3 Hit Rate。
- L3 Lookup Latency、Prefetch Latency。
- H2D/D2H Effective Bandwidth。
- Page Relayout Cost。
- Compute-Transfer Overlap Ratio。
- L3 Backup Queue Depth。
- Restore-to-Recompute Ratio。
- Prefix Cache Retention Time。

**核心判断：** HiCache 的主要价值是延长 Prefix Cache 的有效生命周期、降低重复 Prefill，而不是直接减少每 Token KV 字节数。它最适合多轮对话、Agent 长会话、共享长 Prompt、长上下文批量请求等 Prefix 重用率高的工作负载。

---

# 第 2 章：HiSparse —— 面向 Sparse Attention 的 Host KV + GPU 热工作集

<badge>近半年非常活跃的方向</badge>

## 2.1 为什么需要 HiSparse

标准 KV Cache 假设 Decode Attention 会持续访问历史 KV；但 DSA / Sparse Attention 只会访问一部分候选 Token。

如果仍将所有历史 KV 常驻 GPU：
- 很多 Token 的 KV 长时间不会被访问。
- GPU HBM 被低频访问的 KV 占据。
- Decode 并发受 KV 容量限制，而不是纯算力限制。

HiSparse 的核心思路是：把稀疏层的大部分 KV 放在 Host Memory，仅将 Decode 当前需要的 Hot Working Set 保留在 GPU。

## 2.2 数据路径

```text
                  DSA Indexer / Top-K
                          |
                   选择本轮 KV Token
                          |
                 ┌────────┴────────┐
                 |                 |
             GPU Hit            Host Miss
                 |                 |
             直接访问          Swap-in / Gather
                 |                 |
                 └────────┬────────┘
                          |
                  GPU Hot Buffer
                          |
                    Sparse Attention
```

以 SGLang 当前指南中的 MiniMax M3 描述为例：
- Dense Layer 的 K/V 和 Index K 保留在 GPU。
- Sparse Layer 的 K/V 使用 Host Memory + GPU Working Set。
- Decode 根据稀疏索引选择需要的 KV，再将 Host Miss 的部分换入 GPU。

对于 Kimi-K3.1，只有 DSA 层使用 HiSparse，KDA Recurrent State 仍留在 GPU 并按常规方式传输。

## 2.3 关键实现机制

### A. Host-resident KV + GPU Working Set

Host Pool 保存较完整的历史 KV，GPU Device Buffer 只保存有限数量的 Token Slot。

配置中的核心概念：
- `top_k`：稀疏选择规模。
- `device_buffer_size`：每个请求 GPU Device Buffer 的 Token Slot 数。
- `host_to_device_ratio`：逻辑 Host Pool 相对 GPU Device Pool 的容量比例。
- `swap_in_block_size`：Swap-in Kernel 的线程块配置。

不要简单认为 `top_k` 就等于 GPU Cache 容量；实际还需要考虑索引宽度、工作集变化、并发请求数和预取空间。

### B. Shared-index Prefetch

某些 DSA 模型会让 Anchor Layer 计算一次 Top-K，后续多个 Skip Layer 复用同一组索引。

这使得后续层的 Host Miss 可以提前预测：
1. Anchor Layer 生成 Top-K。
2. 计算 Host Miss 对应的 Swap-in Plan。
3. 后续 Skip Layer 在 Side Stream 上提前搬运。
4. 与中间 Layer 的计算重叠。

这是 HiSparse 的重要性能优化：把原本位于 Decode Critical Path 的 Host→GPU 访问尽可能前移。

### C. HiSparse 与 HiCache 的分工

| 维度 | HiCache | HiSparse |
|---|---|---|
| 主要对象 | 可复用的 Prefix / 模型状态 | Sparse Attention 历史 KV |
| 访问模式 | 新请求到来时按前缀匹配 | 每轮 Decode 根据稀疏索引访问 |
| 主要目标 | 减少重复 Prefill、扩大缓存层级 | 扩大 Decode 可用 KV 工作集 |
| GPU 角色 | L1 热缓存 | 稀疏 Attention 热工作集 |
| Host 角色 | L2 Cache 或传输缓冲区 | 存放大量低频/非活跃 KV |
| 典型瓶颈 | Prefetch、Restore、L3 IO | Swap-in、Top-K、随机访问、带宽 |

二者不是简单替代关系。它们的缓存对象、访问时机和淘汰语义不同；能否组合要看模型结构、后端和具体版本。

## 2.4 部署约束与模型差异

SGLang 当前 HiSparse Guide 的约束包括：
- 需要 P/D Disaggregation。
- HiSparse 在 Decode Instance 启用。
- Prefill Instance 不需要启用 HiSparse。
- 部分模型需要关闭 Radix Cache。
- MiniMax M3、Kimi-K3.1 等混合 Attention 模型有不同状态管理方式。
- PP、Speculative Decoding 等组合存在限制，必须按当前指南和版本验证。

参考：[SGLang HiSparse Guide](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hisparse_guide.mdx)。

## 2.5 GitHub 活跃度观察

SGLang HiSparse 在 2026-03 已有首批实现，随后持续出现性能、分配器、P/D、HiCache 数据面、SSD 层和模型适配 PR。

代表性 PR：
- [#20343 HiSparse for Sparse Attention](https://github.com/sgl-project/sglang/pull/20343)（2026-03 合入）
- [#21591 Prefill→Decode DRAM 直接传输](https://github.com/sgl-project/sglang/pull/21591)
- [#49473 HiCache backend data plane](https://github.com/sgl-project/sglang/pull/49473)
- [#50005 Kimi-K3.1 DSA layers on PD decode](https://github.com/sgl-project/sglang/pull/50005)
- [#51506 优化 Swap-in Copy Kernel](https://github.com/sgl-project/sglang/pull/51506)
- [#57639 MiniMax M3 Host Pool 下增加 SSD Tier](https://github.com/sgl-project/sglang/pull/57639)（核对时 Open）
- [#58046 GLM-5.3 Hybrid Attention 的 FP8 KV HiSparse TileLang Backend](https://github.com/sgl-project/sglang/pull/58046)（核对时 Open）

vLLM 也有 HiSparse 的主线集成与持续优化：
- [#51323 Host-resident sparse-MLA decode hot-buffering](https://github.com/vllm-project/vllm/pull/51323)
- [#53781 HiSparse host-resident sparse-MLA decode hot-buffering](https://github.com/vllm-project/vllm/pull/53781)
- [#56629 跨 TP ranks 共享 HiSparse Host Cache](https://github.com/vllm-project/vllm/pull/56629)
- [#67510 Token-sharded sparse-MLA prefill under TP](https://github.com/vllm-project/vllm/pull/67510)
- [#74707 HiSparse + NVFP4 QSA KV Cache](https://github.com/vllm-project/vllm/pull/74707)

**核心判断：** HiSparse 不只是“把 KV 放 CPU”，而是利用 Sparse Attention 的访问稀疏性，将大容量 Host KV 与小容量 GPU 热工作集结合，并通过索引复用、预取和异步搬运降低 Decode 的访问代价。它尤其值得在 DSA/NSA/稀疏 MLA 模型上研究。

---

# 第 3 章：DSA Cache Layer Split —— 沿 Layer 维度分片 KV 所有权

<badge>长上下文 Prefill 的重要结构性优化</badge>

## 3.1 它解决什么问题

在 DSA 模型的 Prefill Context Parallel 场景中，如果每个 CP Rank 都持有完整的 KV/Indexer Cache Layer 集合，KV 容量会在 CP ranks 之间重复占用。

Layer Split 改变的是 **Layer 维度的 KV 所有权**：

- 不再让每个 CP Rank 都分配全部 Cache Layers。
- 每个 Rank 只拥有一段不重叠的 Layer Range。
- 其他 Rank 需要访问非本地 Layer Cache 时，通过跨 Rank 通信/预取获取。

这与常规 Context Parallel 的 Token/Sequence 分片不同：

| 机制 | 分片维度 | 每个 Rank 主要持有什么 |
|---|---|---|
| 常规 Prefill CP | Token / Sequence | 不同序列片段的计算数据 |
| DSA Cache Layer Split | KV Cache Layer | 不同 Layer 区间的缓存所有权 |
| Pipeline Parallel | 模型计算层 | 不同模型层的权重与执行阶段 |

## 3.2 GLM-5.2 的实现与容量结果

SGLang PR [#29421](https://github.com/sgl-project/sglang/pull/29421) 于 2026-07-09 合入。

该 PR 描述：
- 面向 GLM-5.2 的 DeepSeek Sparse Attention。
- 要求 Prefill Context Parallel。
- KV 与 Indexer Cache Layers 分布到 CP Ranks。
- 每个 Rank 持有不重叠 Layer Range。
- 在 GLM-5.2-FP8、78 Layers、CP=4、8192 Tokens 的 PR 测试场景中，单 Rank KV 内存从约 0.77 GB 降至约 0.20 GB，减少约 74%。

启用方式（以对应版本文档为准）：

```bash
--enable-dsa-cache-layer-split \
--enable-prefill-cp \
--attn-cp-size 4 \
--cp-strategy interleave
```

注意：容量减少比例来自 PR 中的特定模型、上下文长度和 CP 配置，不应直接当作任意模型/任意 CP Size 的通用比例。

## 3.3 代价与性能权衡

Layer Split 不是免费容量：
- 非本地 Layer Cache 的访问需要跨 Rank 读取或广播。
- Prefetch 调度必须和 Prefill Layer 执行顺序配合。
- Layer 所有权和 Cache Page 生命周期需要跨 Rank 保持一致。
- 如果通信无法和计算重叠，可能用通信开销换取显存容量。
- 不同模型的 KV/Indexer Cache 结构不同，适配成本不同。

所以要同时看：
- 每 Rank HBM 节省量。
- 跨 Rank KV 传输字节数。
- Prefetch 命中率和提前量。
- Prefill 计算/通信重叠率。
- TTFT、Prefill TPS 和最大可承载上下文。

## 3.4 后续演进

- [#48389 Ascend 上支持 GLM DSA Cache Layer Split](https://github.com/sgl-project/sglang/pull/48389)
- [#49859 DSA Cache Layer Split + NIXL Transfer Backend](https://github.com/sgl-project/sglang/pull/49859)
- [#53365 Layer Split Transfer Backend 切换 Mooncake](https://github.com/sgl-project/sglang/pull/53365)
- [#53724 DeepSeek-V4 Cache Layer Split 适配](https://github.com/sgl-project/sglang/pull/53724)

**核心判断：** Layer Split 与 HiSparse 的优化维度完全不同。HiSparse 根据 Token 访问稀疏性管理热/冷 KV；Layer Split 根据 Layer 所有权避免 CP ranks 重复保存完整 Cache。二者在某些模型上可能互补，但需要验证跨 Rank 传输是否成为瓶颈。

---

# 第 4 章：近半年其他值得关注的 KV Cache 工程趋势

## 4.1 Unified Radix Cache：从 KV Prefix 扩展到 Hybrid State Prefix

混合 Attention 模型可能同时包含：
- Full Attention KV。
- Sliding Window Attention KV。
- Mamba / Linear Attention Recurrent State。
- DSA Indexer State。

传统只按 Full Attention KV 组织的 Prefix Cache 很难保证完整恢复。Unified Radix Cache 的方向是统一前缀匹配和缓存状态边界，让命中后恢复对应模型状态，而不只是恢复一组 KV Tensor。

参考：
- [SGLang Unified Radix Cache Blog](https://www.sglang.io/blog/unified-radix-cache)
- [SGLang Releases](https://github.com/sgl-project/sglang/releases)

## 4.2 NVFP4 / MXFP4 KV Cache 与稀疏 Attention 协同

低比特 KV 逐渐从独立的量化能力，变成和稀疏 Attention / Host Cache 一起设计的存储格式。

近期可追踪：
- [SGLang #58626 GLM-5.3 MXFP4 KV Pool + HiCache](https://github.com/sgl-project/sglang/pull/58626)（核对时 Open）
- [SGLang #58602 DeepSeek-V4 MXFP4 KV + HiCache](https://github.com/sgl-project/sglang/pull/58602)（核对时 Open）
- [vLLM #74707 HiSparse + NVFP4 QSA KV Cache](https://github.com/vllm-project/vllm/pull/74707)（已合入）

需要区分：
- Active KV Quantization：GPU 活跃 KV 直接使用低精度格式。
- Cold-page Quantization：KV 卸载到 Host/SSD 时才压缩，恢复时再解码。
- Sparse KV Working Set：只将当前需要访问的 Token 搬回 GPU。

三者可以组合，但数据格式、Kernel 和恢复路径必须兼容。

## 4.3 vLLM Offloading：从 CPU Cache 到更完整的 Tiered KV Pool

vLLM 近半年持续扩展 Offloading：
- Hybrid Attention / Recurrent State 的缓存边界。
- CPU LRU 与二级存储层。
- Mooncake Store、NIXL 等 Connector。
- 跨 DP/TP 的共享 Host Pool。
- 预取、校验和、异步 Restore。
- 通过独立 Mooncake Store 节点扩展 CPU/磁盘容量。

参考：
- [vLLM KV Offloading Usage](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/)
- [vLLM AgentX 2026-09：Hierarchical KV Cache Offloading](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-09-08-vllm-agentx.md)

## 4.4 P/D KV Transfer 的系统化

近期优化重点从“能不能传 KV”转向：
- KV Layout 是否能直接作为大块传输对象。
- Prefill/Decode 是否能增量交付 KV。
- 多 Connector 的并行读写与元数据管理。
- P/D 的 KV 是否需要校验、压缩或分层存储。
- Decode 能否在 KV 到达过程中开始准备下一阶段工作。

这里的性能关键是端到端时间，而非只看 RDMA 带宽：

```text
T_total =
  T_pack + T_compress + T_network
  + T_unpack + T_sync + T_queue
```

若采用压缩，还要与重新计算 KV 的 Prefill 成本比较。

---

# 第 5 章：GitHub PR 活跃度——近期哪些方向最热？

本节使用 GitHub Search API 对 SGLang 与 vLLM 仓库做关键词检索，观察 2026-06-16 至 2026-12-16 的 PR 活跃度。

## 5.1 统计口径

- 仓库：`sgl-project/sglang`、`vllm-project/vllm`。
- 时间：近半年（2026-06-16 至 2026-12-16）。
- 查询：PR 标题包含对应技术关键词；统计已合入 PR 时使用 `is:merged` 和合并时间过滤。
- 数字是 GitHub Search 返回的关键词匹配结果数，不是独立功能数，也不是新增代码行数。
- 同一技术会有 Feature、Perf、Fix、Test、Docs 多种 PR；一个功能可能拆成多个 PR。
- 关键词搜索存在命名差异和误匹配，不能用单个数字直接给技术排绝对名次。

## 5.2 关键词 PR 结果快照

| 技术关键词 | 仓库 | 近半年匹配/合入 PR 搜索数 | 代表性近期工作 |
|---|---|---:|---|
| HiCache | SGLang | 397 个 merged 标题匹配 | L3 Prefetch、Staged Write-back、Buffer-only、Hybrid State |
| HiSparse | SGLang | 52 个 merged 标题匹配 | Swap-in Kernel、Allocator、HiCache Data Plane、SSD Tier |
| Layer Split | SGLang | 8 个 merged 标题匹配 | GLM-5.2、Ascend、NIXL/Mooncake、DSv4 适配 |
| HiSparse | vLLM | 85 个 merged 标题匹配 | Host Hot Buffer、TP Shared Pool、NVFP4 QSA |
| KV Offload | vLLM | 309 个 merged 标题匹配 | Hybrid State、P2P、FS Tier、Mooncake、Checksums |
| TurboQuant | vLLM | 11 个 merged 标题匹配 | ROCm Kernel、边界层 Layout、CI/Eval |
| TurboQuant | SGLang | 0 个 merged 标题匹配 | 曾有 PR 尝试，但相关 PR 未合入 |
| KVCrush | vLLM | 1 个 Open PR | [#47967](https://github.com/vllm-project/vllm/pull/47967)，尚未合入 |

> 注意：PR 搜索数只代表关键词活跃度。HiCache 和 KV Offload 的结果包含大量 Bugfix、测试和文档工作；这些工作反映工程维护热度，但不能全部算作新的算法创新。对“最火”的判断应结合合入情况、近期持续提交、跨模型适配和实际部署验证。

## 5.3 从 PR 活跃度看出的优先级

### 第一梯队：系统工程持续投入
1. HiCache / Tiered KV。
2. HiSparse / Sparse KV Working Set。
3. vLLM KV Offloading / Mooncake / NIXL。
4. Hybrid Model Prefix State。

### 第二梯队：模型结构专项优化
1. DSA Cache Layer Split。
2. FP8/FP4/MXFP4 KV 与 Sparse Attention 融合。
3. QSA / Sparse MLA 的 Host Hot Buffer。
4. Recurrent State 与 KV 的联合缓存。

### 第三梯队：算法研究与移植
1. 行为保持型 Token Eviction。
2. Learned Eviction Policy。
3. KVCrush 等聚类/淘汰压缩。
4. K/V 异构存储与按需 Value Fetch。

---

# 第 6 章：尚未形成 SGLang / vLLM 主线成熟能力的研究方向

本章专门讨论仍处于论文、独立原型、未合入 PR 或局部试验阶段的方法。这里的“未应用”特指：截至 2026-12-16，没有足够证据证明该具体方法已经成为 SGLang/vLLM 主线中可稳定配置、覆盖主流模型的成熟功能。个别方法可能已有未合入 PR 或第三方分支。

## 6.1 HCAttention：K/V 非对称异构访问

核心思想：
- K 用于计算 Attention Score，V 用于加权聚合。
- 将 K 和 V 分开管理：将更关键的 K 留在 GPU，把大规模 V 放在 Host。
- 通过 GPU 计算筛选需要的 Value，再按需从 Host 取回。

潜在收益：
- 减少 GPU HBM 中常驻的 KV 数据量。
- 对长上下文、KV 容量受限场景提供新的空间。

核心风险：
- Value Fetch 可能成为随机访存瓶颈。
- Top-K 筛选与 Host→GPU 传输可能进入 Decode Critical Path。
- 需要 Attention Kernel 与异步搬运协同设计。

## 6.2 HqeKV：量化与 Token Eviction 联合优化

核心思想：
- 高重要性 Token 保留较高精度。
- 中等重要性 Token 量化。
- 低重要性 Token 淘汰。
- 在固定 KV 预算下联合优化保留集合和精度分配。

关键挑战：
- 混合精度 KV 的 Page/Block 元数据。
- Attention Kernel 对混合格式的支持。
- 重要性估计与在线计算成本。
- 长上下文任务质量和不同模型结构的泛化。

GitHub 检索：截至核对日，SGLang/vLLM 未找到标题包含 HqeKV 的 PR。此结果只表示未发现以该方法名提交的主线 PR，不排除方法被其他名称实现。

## 6.3 Behavior-Preserving KV Compression：以模型行为衡量 KV 价值

传统 Eviction 常用 Attention Score 估计 Token 重要性，但 Attention 权重不一定等价于 Token 对最终输出的贡献。

该方向尝试估计删除某些 KV 后，模型 Logits 或输出分布会发生多大变化，再用行为差异指导保留与淘汰。

关键挑战：
- 行为差异估计本身可能很贵。
- Logits 变化与最终任务质量之间仍有差距。
- 需要避免为估计重要性额外执行大量模型计算。

## 6.4 KVP：学习型 KV Eviction Policy

核心思想：
- 从历史推理 Trace 学习 Token 的未来价值。
- 使用轻量策略预测哪些 KV 应长期保留。
- 根据 Head、Layer 或请求类型采用不同策略。

关键挑战：
- 离线训练与线上请求分布漂移。
- 模型、任务和上下文长度的泛化。
- 策略推理成本与 Cache Manager 调度复杂度。

## 6.5 KVCrush：聚类辅助的 Token Eviction / Compression

这是一个值得特别标注的例子：它不是完全没有工程代码。

vLLM 存在 [PR #47967 Add KVCrush KV Cache compression](https://github.com/vllm-project/vllm/pull/47967)，但截至核对日仍为 Open，不能算作已合入主线的成熟能力。

该 PR 的目标是结合 Attention Score 筛选和低开销聚类，在保留 Start / Recent / Budget Tokens 的基础上压缩活动 KV 集合。

因此分类为：**有开源移植尝试，但未合入主线；不等同于只有论文。**

## 6.6 KVServe：面向 P/D 服务目标的通信压缩控制

核心思想：
- 根据网络带宽、压缩开销、解压开销和 SLO 动态选择传输方案。
- 把 KV 压缩从静态参数变成在线控制策略。
- 重点优化 P/D 分离场景中的 KV Transfer。

端到端成本：

```text
T_transfer =
  T_compress + T_network
  + T_decompress + T_sync + T_queue
```

需要和重新计算 Prefill 的时间比较，而不是只看压缩率。

## 6.7 KVCC：KV 优化编译器与运行时

核心思想：
- 把 KV 压缩、淘汰、布局转换和缓存策略抽象成可组合的操作。
- 由 Compiler/Runtime 生成或集成优化实现。
- 降低每种 KV 优化都要修改 Cache Manager、Scheduler、Attention Backend 的成本。

挑战：
- KV 生命周期和跨层状态一致性。
- 与 CUDA Graph、异步传输、Prefix Cache、P/D Connector 的交互。
- DSL 的表达能力、生成 Kernel 性能和可调试性。

## 6.8 TurboQuant：不是“未应用”，而是跨引擎进展不一致

TurboQuant 不能简单放在“未应用技术”列表：
- vLLM 已合入 TurboQuant Attention Backend，代表 PR [#38479](https://github.com/vllm-project/vllm/pull/38479)，并持续有 ROCm、Kernel、评测和边界层适配工作。
- SGLang 曾有相关 PR（例如 [#22048](https://github.com/sgl-project/sglang/pull/22048)、[#23135](https://github.com/sgl-project/sglang/pull/23135)），但这些 PR 均未合入。
- 因此应归类为：**vLLM 已有主线实现；SGLang 有移植尝试但未合入。**

这也说明“某技术是否已应用”必须按框架分别核实，不能用论文或一个框架的实现替代另一个框架的状态。

---

# 第 7 章：针对长上下文、DSA/MLA 与 P/D 分离的研究路线

## 7.1 先做系统层优化，再做算法层压缩

推荐顺序：

1. Prefix Cache / Radix Cache 命中率与缓存路由。
2. HiCache / Host Offload / L3 Store 的数据布局和恢复效率。
3. P/D KV Transfer 的增量传输、异步流水线和网络利用率。
4. HiSparse 的 GPU Working Set 与 Host KV Swap-in。
5. DSA Layer Split 的跨 Rank 预取和容量收益。
6. 再考虑 Token Eviction、混合量化、行为保持压缩。

原因：系统层优化通常不改变模型 Attention 的数学语义，质量风险更可控；语义级 Eviction 可能减少 KV，但需要额外证明长上下文质量。

## 7.2 DSA / MLA / Hybrid Attention 的适配注意事项

不能把 MHA/GQA 论文方法直接套到 DSA/MLA：

- MLA 可能缓存压缩 Latent，而不是显式独立的 K/V Head。
- DSA 还包含 Indexer Cache、Top-K 选择和稀疏访问集合。
- Hybrid Attention 可能包含 SWA 与 Recurrent State。
- Prefix Cache 命中时必须恢复足够的模型状态，不是只恢复某一种 KV Tensor。
- P/D Transfer 的格式必须与目标 Attention Backend 和 TP/CP 布局一致。

## 7.3 建议统一的实验指标

| 指标 | 需要回答的问题 |
|---|---|
| KV Bytes / Token | 每 Token 实际占多少字节 |
| HBM KV Capacity | GPU 最多能保留多少 Token |
| Host / L3 Hit Rate | 下层缓存命中率 |
| Swap-in Bytes / Token Step | 每个 Decode Step 搬运多少 KV |
| Restore Latency | 恢复 KV 花多少时间 |
| Prefetch Accuracy | 预取的数据是否真正被访问 |
| Compute-Transfer Overlap | 传输隐藏了多少延迟 |
| Attention Kernel Time | Attention 是否因新布局变慢 |
| TTFT / TPOT | 用户端延迟是否改善 |
| Output TPS | 吞吐是否提升 |
| Quality | Needle、LongBench、RULER 等长上下文任务质量 |

**不要只报告 Cache Capacity 倍数。** 容量增加不等于可用吞吐增加；如果 Restore、Swap-in、跨 Rank 通信或 Attention Kernel 成为新瓶颈，最终 TPS 可能不升反降。

---

# 第 8 章：结论与优先级

| 优先级 | 技术 | 价值判断 | 最值得研究的问题 |
|---|---|---|---|
| P0 | HiCache | 生产系统基础设施 | L2/L3 布局、Prefetch、Write-back、状态恢复 |
| P0 | HiSparse | Sparse Attention 长上下文关键技术 | Host Hot Buffer、Swap-in、共享索引预取 |
| P0 | DSA Cache Layer Split | Prefill CP 的容量优化 | 跨 Rank 预取与通信隐藏 |
| P0 | P/D KV Transfer | 分离部署基础设施 | Layout、增量传输、RDMA、异步重叠 |
| P1 | FP8/FP4/MXFP4 KV | HBM 容量与带宽优化 | 量化误差、Kernel 融合、模型适配 |
| P1 | Unified Radix / Hybrid State | 混合模型缓存完整性 | 状态边界、跨层恢复和一致性 |
| P1 | TurboQuant | 更低比特 KV 表示 | Backend 性能、模型质量、硬件覆盖 |
| P2 | HqeKV / KVCrush | 量化与淘汰联合优化 | 质量—容量 Pareto 曲线 |
| P2 | HCAttention | K/V 异构存储 | Host Value Fetch 的延迟隐藏 |
| P2 | Behavior-Preserving / KVP | 语义级 KV 保留 | 重要性预测的线上成本 |
| P2 | KVServe / KVCC | 通信控制与系统编译 | 跨组件集成和在线控制 |

**最终判断：** 最近半年 KV Cache 的工程热点已经从单纯“把 KV 变小”转向“把 KV 放对位置、只搬需要的数据、在正确时间预取，并保证混合模型状态可恢复”。HiCache、HiSparse、DSA Layer Split 是这条路线中最值得深入理解的三类代表技术：分别解决多级缓存生命周期、稀疏访问工作集和 Layer 维度缓存所有权问题。

---

## 参考资料与源码入口

### SGLang 官方资料
1. [HiCache System Design](https://docs.sglang.ai/advanced_features/hicache_design)
2. [HiCache Blog — 2026-10-19](https://www.sglang.io/blog/hicache)
3. [HiSparse Guide](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hisparse_guide.mdx)
4. [Unified Radix Cache Blog](https://www.sglang.io/blog/unified-radix-cache)
5. [GLM-5.2 Deployment Guide / Layer Split](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/GLM/GLM-5.2.mdx)

### vLLM 官方资料
6. [KV Offloading Usage](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/)
7. [vLLM KV Offloading Connector Blog](https://vllm.ai/blog/2026-01-08-kv-offloading-connector)
8. [vLLM AgentX — Hierarchical KV Cache Offloading](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-09-08-vllm-agentx.md)

### 代表性 GitHub PR
9. [SGLang HiCache initial PR #2693](https://github.com/sgl-project/sglang/pull/2693)
10. [SGLang HiCache L3 #7704](https://github.com/sgl-project/sglang/pull/7704)
11. [SGLang HiSparse #20343](https://github.com/sgl-project/sglang/pull/20343)
12. [SGLang DSA Layer Split #29421](https://github.com/sgl-project/sglang/pull/29421)
13. [SGLang staged write-back #39606](https://github.com/sgl-project/sglang/pull/39606)
14. [vLLM TurboQuant #38479](https://github.com/vllm-project/vllm/pull/38479)
15. [vLLM HiSparse #51323](https://github.com/vllm-project/vllm/pull/51323)
16. [vLLM KVCrush proposal #47967](https://github.com/vllm-project/vllm/pull/47967)

### 论文与研究
17. [TurboQuant, arXiv:2504.19874](https://arxiv.org/abs/2504.19874)
18. [HqeKV](https://aclanthology.org/2026.findings-acl.201/)
19. [Behavior-Preserving KV Cache Compression](https://aclanthology.org/2026.emnlp-main.2010/)
20. [HCAttention](https://www.sciencedirect.com/science/article/abs/pii/S0925231226016450)
21. [Learning to Evict from KV Cache (KVP)](https://proceedings.mlr.press/v306/moschella26a.html)
22. [KVServe](https://arxiv.org/abs/2605.13734)
23. [KVCC](https://arxiv.org/abs/2612.16243)

---

## 版本与证据说明

- 本报告为 2026-12-16 的公开仓库与文档快照。
- GitHub PR 统计按标题关键词搜索，PR 数不是独立功能数；同一功能会拆分为多个实现、测试、修复和文档 PR。
- PR 为 Open 时只能称为“提交尝试/进行中”，不能称为主线已支持。
- PR Closed 不代表合入，必须检查 `merged` 状态。
- 官方文档支持不等于所有 GPU、Attention Backend、模型和并行拓扑都已验证。
- 论文实验数据不等于生产推理服务性能承诺。
- 对国产 GPU（包括昆仑芯 P800），必须单独核对设备内存管理、低比特格式、Attention Kernel、DMA/RDMA、Host Pool 和 Connector；NVIDIA CUDA 路径不能直接外推。
