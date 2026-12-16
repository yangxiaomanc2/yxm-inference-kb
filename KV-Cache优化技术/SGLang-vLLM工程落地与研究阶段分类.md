# KV Cache 优化：技术演进与关键实现

## KV Cache 发展路线

![KV Cache 发展路线](./kv-cache-evolution.svg)

---

## 0. 基础技术：KV Cache 的存储、复用与传输

### 0.1 Block / Paged KV：从连续分配到页式管理

将每个请求的 KV 从连续 Tensor 拆成固定 Token 数的 Block/Page，由 Block Table 将逻辑 Token 位置映射到物理 Page。

对单层、单请求，KV 的逻辑地址可表示为：

`physical_block = block_table[lfloor token_pos / block_size floor]`

`offset = token_pos \bmod block_size`

**解决的问题**
- 请求长度动态变化时的外部碎片与大块连续显存分配。
- 请求并发、抢占、释放时的细粒度内存管理。
- Prefix 共享、KV 迁移、Offload 和分布式传输的统一管理粒度。

**关键实现对象**
- Block/Page Pool：管理物理 KV 页的分配与回收。
- Block Table / Slot Mapping：逻辑 Token 到物理 KV 地址的映射。
- Refcount：多个请求共享 Prefix Page 时维护引用关系。
- Eviction：在显存压力下选择可回收的缓存页。

Paged KV 只改变内存组织，不改变 KV 的数学表示，也不减少单 Token KV 字节数。Page Size 越大，元数据与调度开销通常越低，但尾部浪费和细粒度回收能力会变差。

### 0.2 Prefix Cache / Radix Cache：复用已计算前缀

缓存键来自 Token 序列（通常还需纳入模型、LoRA、位置编码及其他影响 KV 的上下文标识）。新请求到达时，查找最长可复用前缀，只对未命中后缀执行 Prefill。

**Radix Tree 的组织方式**
- 边或节点表示一段 Token 序列；公共前缀合并为共享路径。
- 节点关联对应 KV Page、子节点、引用计数和缓存层位置。
- 插入新前缀时按最长公共前缀拆分节点。
- 请求结束后，KV 可保留在树中供后续请求命中；显存压力下按策略淘汰可释放节点。

**收益边界**
- 直接减少重复 Prefill FLOPs、TTFT 和共享 Prompt 的算力消耗。
- 不减少单个请求 Decode 时需要访问的历史 KV。
- 只对 Token 级完全匹配的前缀复用；语义相似不构成命中。
- 多租户场景还需处理缓存隔离、哈希碰撞、租户安全与路由局部性。

SGLang 的 RadixAttention 将前缀树与请求调度、KV 生命周期结合；混合 Attention 模型还需要在命中边界同时恢复 SWA 窗口、Mamba/Linear Attention 状态等，见 [Unified Radix Cache](https://www.sglang.io/blog/unified-radix-cache)。

### 0.3 KV Quantization：降低驻留容量与读取带宽

对 KV 做低比特表示，降低 HBM 占用以及 Decode Attention 的 KV 读取流量。

| 格式 | 相对 BF16 理论数据量 | 主要工程问题 |
|---|---:|---|
| FP8 / INT8 | 1/2 | Scale 粒度、量化误差、Attention Kernel 是否直接消费低精度 KV |
| FP4 / INT4 | 1/4 | Block Scale/元数据、反量化开销、硬件与 Kernel 覆盖 |
| 混合精度 | 依层/Head/Token 而定 | 元数据索引、非规则访存、Kernel 分支与调度开销 |

对标准 MHA/GQA，KV 原始存储量可估算为：

`M_{KV}=2\times L\times B\times S\times H_{kv}\times D_h\times bytes`

其中 2 对应 K/V，L 为层数，B 为请求数，S 为序列长度。MLA 等结构应按实际缓存的 Latent/压缩表示计算，不能直接套用 MHA 公式。

**性能判断不能只看压缩比：**
- 若瓶颈是 HBM 容量，量化可提高并发或上下文长度。
- 若 Decode 受 KV 带宽限制，低比特 Attention Kernel 才可能转化为 TPOT/吞吐收益。
- 若 Kernel 内部先反量化成 BF16 再计算，容量收益仍在，但带宽与计算收益可能被抵消。
- Prefill 与 Decode 对量化格式的收益可能不同；大 Head Dim、SWA 层和混合 Attention 模型需要分层验证。

vLLM 对 FP8 KV 的评测指出，精度修复、Head Dim 和 Sliding Window 层处理会显著影响结果，不能将“FP8 理论减半”直接等同于端到端速度翻倍：[FP8 KV Cache 技术评测](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-04-22-fp8-kvcache.md)。

### 0.4 CPU Offload / Tiered KV：扩大缓存容量

将不活跃 KV 从 GPU HBM 迁移到 Host DRAM，必要时扩展到 SSD 或远端 KV Store。

```text
GPU HBM  --D2H-->  Pinned Host DRAM  --异步 IO/RDMA-->  SSD / Remote Store
   ^                     |                                  |
   +------ H2D / DMA -----+----------- Restore -------------+
```

典型数据路径：
1. Cache Manager 选择可卸载 Page，建立 Host/Remote 元数据与索引。
2. D2H 将 KV 写入 Host Pool；若继续下沉，则由 Host 或 Direct I/O 写入二级存储。
3. 请求命中下层缓存时，查找 KV 所在 Tier，分配目标 GPU Page。
4. 异步恢复 KV；完成后更新 Page 映射、引用和请求可见状态。
5. 通过预取、流水线和计算重叠隐藏传输时间。

**关键权衡**
- Host Pool 是否 pinned、NUMA 是否与 GPU 亲和。
- D2H/H2D 是否使用独立 Copy Engine，是否与 Attention/Prefill 竞争 PCIe/NVLink 带宽。
- SSD/远端读写是否批量化，是否有 staging、校验和失败重试。
- 命中后恢复是否比重新 Prefill 更便宜。
- 淘汰、预取与请求调度是否造成缓存抖动或无效搬运。

vLLM 的 OffloadingConnector 将 offload 接入异步 KV Connector 生命周期，提供 CPU、Tiering 和文件层等 Spec；GPU/CPU DMA 可与模型计算并行：[KV Offloading Usage](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/)。

### 0.5 P/D Disaggregation：KV 成为跨实例数据对象

Prefill 与 Decode 部署在不同实例。P 节点计算 KV，D 节点接收 KV 并开始生成。

```text
Request -> Prefill Worker -> KV Export / Connector -> Network -> KV Import -> Decode Worker
```

性能不仅取决于网络带宽，还取决于端到端路径：

`T_{transfer}=T_{pack}+T_{layout}+T_{network}+T_{unpack}+T_{sync}+T_{queue}`

主要设计点：
- KV Layout 是否可直接 DMA/RDMA，还是需要跨 TP/PP/CP Rank Gather/Scatter。
- P/D 的 TP、PP、Attention Backend 和 KV dtype 是否兼容。
- 传输是否支持分块、增量交付和计算重叠。
- Decode 是否需要等待全部 KV 到齐，还是可以按层/Chunk 推进。
- 请求取消、超时、重试及 P 节点故障时，KV 状态如何清理或恢复。

vLLM 的 KV Transfer 抽象由 KV Pipe、KV Lookup Buffer、KV Connector 组成。Lookup Buffer 用 Token/请求键关联 KV，而不是假设 P/D 两侧严格按 FIFO 顺序处理：[Distributed KV Cache Transfer](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_transfer/README.md)。

---

## 1. HiCache：GPU Prefix Cache 扩展为分层、分布式缓存

### 1.1 数据结构与缓存层级

HiCache 将 Prefix/Radix Cache 的 KV 存储扩展为多级：

```text
                 Radix Tree / Cache Controller
                              |
             +----------------+----------------+
             |                |                |
          L1: GPU          L2: Host          L3: External
           HBM              DRAM             SSD / KV Store
             |                |                |
          最低延迟         本机大容量          集群共享容量
             +----------------+----------------+
                              |
                    Lookup / Promote / Backup
                              |
                         Scheduler
```

Radix 节点不仅关联 Token 前缀和 KV Page，还需要记录各层副本/位置、可用长度、引用与传输状态。L1/L2/L3 并非简单的硬件缓存自动替换：它们由 Cache Controller、请求调度器和 Connector 协同管理。

**Lookup 与 Restore**
1. 请求按 Token 前缀查询 Radix Tree，得到最长匹配长度。
2. 命中 L1 时直接复用 GPU Page。
3. L1 未命中的部分若在 L2/L3，则创建 Restore 任务，申请目标 Page 并启动异步搬运。
4. Restore 完成后更新物理映射，Scheduler 才能安全地将对应前缀交给模型执行。
5. Prefill 产生的新 KV 按策略写入更低层，供后续请求复用。

**Backup / Eviction**
- GPU Cache 保留高复用热前缀。
- Host Cache 可作为容量层，也可仅作为 GPU 与 L3 之间的 staging。
- L3 保存跨实例、跨进程或更长生命周期的 Prefix KV。
- 淘汰必须同时满足引用计数、请求锁、传输任务和下层副本状态约束。

### 1.2 Layout：计算访问与存储搬运的冲突

Attention Kernel 通常按 Layer 访问 KV；外部存储与批量 DMA 则希望同一 Page 的数据尽量连续。HiCache 的 Layout 选择决定重排成本和搬运粒度。

| Layout | 组织倾向 | 优化目标 | 主要代价 |
|---|---|---|---|
| layer-first | 按 Layer 聚合 | GPU 逐层计算与层级访问 | 跨层写入外部存储时可能需要 Gather/Relayout |
| page-first | 按 Page 聚合多个 Layer | Page 粒度批量读写、减少小 IO | 恢复到逐层计算布局可能需要转换 |
| page-first-direct / page-unified | 为 Page 级搬运与直接链路设计连续区域 | 降低 Host/L3 传输碎片化与 staging 成本 | 需要专用 Relayout Kernel，布局转换本身消耗带宽 |

SGLang 的 staged write-back 实现展示了具体布局：
- MHA：`(page, head_group, layer, 2, page_size, head_in_group, dim)`，K/V 由 2 维区分。
- MLA：`(page, layer, page_size, dim)`，每层保存压缩 KV，不存在 MHA 的独立 Head Group、K/V 和 Head 轴。
- GPU Relayout Kernel 将每层 KV Gather 到连续 Staging Page，再执行整页 D2H；支持分块处理大于 staging buffer 的传输。

实现与测试：[SGLang #39606](https://github.com/sgl-project/sglang/pull/39606)。该 PR 的范围是 Write-back Primitive 和正确性测试，不能据此推断所有 Host Pool Load-back 路径均已覆盖。

### 1.3 Compute–Transfer Overlap：按 Layer 预取

在计算 Layer N 时，提前将 Layer N+1 所需 KV 从 Host 搬到 GPU：

```text
GPU Compute:  [Layer N]       [Layer N+1]       [Layer N+2]
H2D Transfer:       [Load N+1]      [Load N+2]
```

实现时需满足：
- 预取目标在当前 Layer 计算前可确定。
- KV Page 已分配，目标地址不会被并发请求复用。
- Transfer Stream 与 Compute Stream 有明确 Event 依赖。
- 传输任务取消、请求抢占、Cache Eviction 时能撤销或安全完成。
- 预取窗口与请求队列、Prefill Token Budget 和可用 KV 容量协调。

预取太早会增加无效读取、占用 Host/GPU Page，甚至让尚未进入 Prefill 的请求提前挤掉热缓存。SGLang 的 L3 Prefetch Window PR 将 L3 Lookup 与实际 Read 分开：请求入队时先查命中长度，等调度预算允许时才启动读取，并临时保护命中的 GPU Prefix Page。PR #58682 在 2026-12-16 仍为 Open，属于进行中的调度优化，不能当作已默认启用能力：[SGLang #58682](https://github.com/sgl-project/sglang/pull/58682)。

### 1.4 Buffer-only Host Pool 与 L3

常规 L2 Host Cache 长期保存 GPU KV 的副本；Buffer-only 模式更强调 Host 作为 GPU 与 L3 之间的传输缓冲区，避免 L3 已保存数据时仍在 Host 长期保留重复副本。

适合 L3 容量和读写能力充足、Host DRAM 需要让给其他工作集的场景。代价是 Cache Miss 时可能增加 L3 Restore 延迟；是否优于常规 L2，取决于 L3 延迟、命中率、Host 容量和预取准确率。

### 1.5 Hybrid State：缓存对象从 KV 扩展为模型状态

混合模型的 Prefix 命中边界可能同时涉及：
- FULL Attention：匹配前缀对应的 KV。
- SWA：边界前连续窗口内的 KV。
- Mamba / Linear Attention：边界处的 Recurrent State / Snapshot。
- DSA：Indexer Cache、Index K 等辅助状态。
- Speculative Decoding：Draft / Verify 所需的辅助状态。

只恢复 Full Attention KV 并不一定能从命中位置正确继续执行。缓存键、状态边界、引用计数、淘汰和恢复必须覆盖该模型的全部状态类型。

SGLang Unified Radix Cache 将 FULL、SWA、Mamba 等混合状态纳入统一前缀树。FULL 需要匹配前缀 KV，SWA 需要边界前的连续窗口，Mamba 需要边界处的状态快照：[Unified Radix Cache](https://www.sglang.io/blog/unified-radix-cache)。

### 1.6 性能模型与观测指标

缓存命中带来的收益取决于“省下的 Prefill”是否大于“查找与恢复成本”：

`T_{hit}=T_{lookup}+T_{restore}+T_{sync}`

`T_{recompute}=T_{prefill}(matched\_tokens)`

只有在 `T_hit < T_recompute` 且恢复不阻塞关键调度路径时，命中才真正有利。

建议按层记录：
- L1/L2/L3 Hit Rate、Hit Length、Lookup Latency。
- L3 Read/Write Bandwidth、Queue Depth、IO Size。
- D2H/H2D Bytes、有效带宽、Relayout Latency。
- Prefetch Accuracy、Prefetch Lead Time、Unused Prefetch Bytes。
- Restore-to-Recompute Ratio、Compute/Transfer Overlap。
- GPU/Host/L3 Page 占用、Pinned Memory、NUMA 位置。
- TTFT、Prefill TPS、TPOT、总吞吐和尾延迟。

---

## 2. HiSparse：稀疏 Attention 的 Host KV 与 GPU 热工作集

### 2.1 核心机制

传统 Decode 通常将完整历史 KV 常驻 GPU。DSA/稀疏 MLA 等模型每轮只访问 Top-K 或其他稀疏选出的 Token 位置，因此可以把完整历史 KV 放在 Host，只在 GPU 保留有限的热工作集。

```text
                 DSA Indexer / Top-K
                         |
                  本轮需要的 Token
                         |
                +--------+--------+
                |                 |
             GPU Hit           Host Miss
                |                 |
             直接访问          Swap-in / Gather
                |                 |
                +--------+--------+
                         |
                  GPU Hot Buffer
                         |
                  Sparse Attention

       Host Pool: 保存完整或大部分历史 Sparse KV
```

这不是近似淘汰：对于模型定义的稀疏 Attention，如果 Indexer 已确定本轮需要访问哪些 Token，Host 中对应 KV 可按需搬入 GPU，Attention 仍可使用完整的 Top-K 集合。它与 H2O/SnapKV 等语义级 Token Eviction 不同。

SGLang 当前指南要求在 Decode Instance 启用 HiSparse，并使用 P/D Disaggregation；Prefill Instance 不启用。支持范围依模型结构和后端而异：[HiSparse Guide](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hisparse_guide.mdx)。

### 2.2 Decode Step 数据路径

1. Indexer 计算本轮稀疏索引或 Top-K Token 位置。
2. 根据索引查询 GPU Device Buffer 的 Slot Mapping。
3. GPU Hit 直接复用已驻留 Slot；Host Miss 生成 Swap-in 列表。
4. Swap-in Kernel 将 Host KV Gather 到 GPU Buffer，并更新 Token→Slot 映射。
5. Sparse Attention 使用映射后的 GPU Slot 执行计算。
6. 新生成 Token 的 KV 写入 Host Pool；GPU Buffer 根据工作集策略保留或替换 Slot。

对短序列（序列长度不超过 Device Buffer）可走全驻留快速路径；长序列则需要 Hit 检测、重排和 Miss 搬运。

### 2.3 Host Pool、Device Buffer 与容量参数

| 参数 | 含义 | 调优关注点 |
|---|---|---|
| `top_k` | Indexer/Attention 每轮选择的稀疏条目数 | 由模型选择机制决定，不等于 GPU Buffer 容量 |
| `device_buffer_size` | 每请求 GPU Device Buffer 的 Token Slot 数 | 应覆盖 Top-K、工作集变化与预取空间 |
| `host_to_device_ratio` | Host Pool 相对 Device Pool 的容量比例 | 影响可保留历史长度与 Host 内存消耗 |
| `swap_in_block_size` | Swap-in Kernel 的线程块配置 | 影响 Gather 并行度、访存合并和 Kernel 开销 |

实际 GPU 占用还包含索引、映射表、Page 对齐、并发请求和预留空间，不能仅用 `top_k × 每 Token KV Bytes` 估算。

### 2.4 Shared-index Prefetch

若一个 Anchor Layer 生成的 Top-K 索引会被后续多个 Skip Layer 复用，则这些层的工作集在 Anchor Layer 结束时已经可知：

1. Anchor Layer 产生 Top-K 索引。
2. 按各层当前 Slot Mapping 计算 Host Miss。
3. 生成后续层的 Swap-in Plan。
4. 在 Side Stream 提前搬运后续层 KV。
5. 后续层执行时直接消费已到达的 GPU Buffer。

该机制把 Host→GPU 搬运从后续 Layer 的关键路径前移。收益取决于 Index Share 范围、预取提前量、Host 带宽、GPU Buffer 命中率和 Stream 竞争。

### 2.5 P/D Direct-to-Host

HiSparse 的 P/D 路径可以让 Prefill 端将 KV 直接 RDMA 到 Decode 端 Host Pool，避免 Decode 端先接收至 GPU 再 D2H：

```text
Prefill GPU  --RDMA-->  Decode Host Pool
                              |
                         Swap-in Top-K
                              |
                         Decode GPU Buffer
```

这降低了 Decode GPU 在 KV 接收阶段的瞬时显存压力，也减少一次 GPU staging。但并非所有模型状态都走同一条路径：例如当前指南对 DeepSeek V4 描述为 C4 KV 进入 Decode Host Pool，而 c4_indexer 和 C128 KV 仍走设备间传输。

### 2.6 模型差异与部署约束

- MiniMax M3：Dense Layer 的 K/V 和 Index K 留在 GPU；Sparse Layer K/V 使用 Host Pool + GPU Working Set。
- Kimi-K3.1：仅 DSA 层使用 HiSparse，KDA Recurrent State 仍留在 GPU 并按常规方式传输。
- DeepSeek V4：使用其专属 DSA Backend 与状态路径，不能直接套用其他 DSA 模型的后端参数。
- P/D 两端 TP/PP、Attention Backend、KV dtype 需匹配；部分模型要求关闭 Radix Cache、使用指定 Backend 或预留 Decode Token。

### 2.7 主要瓶颈

HiSparse 将瓶颈从 HBM 容量转移到 Host→GPU 的随机/稀疏搬运：
- Swap-in Bytes / Decode Step。
- Host Pool 命中与 GPU Buffer Hit Rate。
- Gather Kernel 延迟、有效带宽与访存合并。
- Indexer Top-K 延迟及索引复用范围。
- Prefetch 命中率、提前量和无效搬运。
- Host NUMA、Pinned Memory、PCIe/NVLink 拓扑。
- P/D Direct-to-Host 带宽和接收队列。

当每步 Swap-in 的 KV 传输时间超过原本 Attention 读取时间，容量扩展就可能换来更差的 TPOT。需要把 Top-K、Buffer Size、并发数与链路带宽放在同一模型中评估。

工程实现可参考 [SGLang HiSparse #20343](https://github.com/sgl-project/sglang/pull/20343)、[vLLM HiSparse #53781](https://github.com/vllm-project/vllm/pull/53781) 及当前 [SGLang HiSparse Guide](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hisparse_guide.mdx)。

---

## 3. DSA Cache Layer Split：按 Layer 切分 KV 所有权

### 3.1 与 Context Parallel 的区别

常规 Prefill Context Parallel 主要沿 Token/Sequence 维度分配计算；DSA Cache Layer Split 则沿 KV Cache Layer 维度分配缓存所有权。

| 机制 | 分片维度 | Rank 持有内容 |
|---|---|---|
| Prefill CP | Token / Sequence | 不同序列片段的计算数据 |
| DSA Cache Layer Split | Cache Layer | 一段不重叠的 DSA KV / Indexer Cache Layer |
| Pipeline Parallel | 模型层 | 对应层的权重与计算阶段 |

### 3.2 Owned Layer 与 Remote Layer

设 CP Size 为 C，DSA Cache Layer 数为 L。每个 Rank 仅分配自己负责的 Layer Range，非本地 Layer 不分配完整 KV Page：

`owner(layer)=partition(layer, CP\_rank, CP\_size)`

- Owned Layer：本 Rank 分配并写入该层 KV/Indexer Cache。
- Remote Layer：本 Rank 不保留完整副本，需要读取时由 Owner Rank 提供。
- Remote Scratch：接收其他 Rank 广播来的 Layer Buffer，作为短期访问缓冲区。

SGLang 的实现将分片、广播和 Remote Scratch 的管理放在专门的 DSA Cache Pool 子类中，不改动通用 KVCache / MLA / DSA Pool 的核心结构。远端 Layer 读取时，Owner Rank 将对应 Buffer Broadcast 到其他 Rank 的小型 Remote Scratch Buffer。代码：[dsa_cache_layer_split.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/dsa_cache_layer_split.py)。

### 3.3 计算与通信过程

```text
CP Rank 0: Own Layer [0 ... a]  ----CP Rank 1: Own Layer [a+1 ... b] ----+-- Owner Broadcast --> Remote Scratch
CP Rank 2: Own Layer [b+1 ... c] ----+
CP Rank 3: Own Layer [c+1 ... L]  ----/

每个 Rank 仅长期分配 Owned Layer；
访问 Remote Layer 时临时接收 Owner 的 Cache Buffer。
```

**Prefill 阶段**
1. 根据 CP Rank 与 Layer Range 分配本地 KV/Indexer Cache。
2. 当前 Rank 计算并写入 Owned Layer。
3. 其他 Rank 需要该 Layer 数据时，通过专用 CP NCCL Communicator 从 Owner Broadcast。
4. 接收数据写入 Remote Scratch，供对应 DSA/Indexer 计算读取。

**P/D Transfer**
- Prefill 端按 Layer Range 注册各 Rank 持有的 KV。
- Bootstrap 元数据告知 Decode 端当前 Prefill 是否启用 Layer Split。
- Decode 端从所有拥有对应 Layer 的 Prefill CP Rank 拉取数据，而非只从 Rank 0 获取。
- 传输层需要理解分片范围，不能假设每个 P Rank 都持有完整 Layer 集合。

### 3.4 容量收益与成本

SGLang GLM-5.2 的合入 PR 报告：78 层、CP Size 4、8192 Token、FP8 配置下，单 Rank KV 占用由约 0.77 GB 降至 0.20 GB，下降约 74%。该结果是特定模型、长度和拓扑下的实测，不应直接推广为所有配置均按 CP Size 等比例节省。

PR：[SGLang #29421](https://github.com/sgl-project/sglang/pull/29421)。

理论上，Layer 所有权分片降低每 Rank 的常驻 Cache；但实际可用容量还取决于：
- Layer Range 分配是否均匀，是否存在不能分片的状态。
- Page 粒度、Indexer Cache、元数据和预留 Buffer。
- Remote Scratch 的大小与生命周期。
- Pool 的预分配策略和 Capacity 指标口径。
- P/D 传输缓冲区、CP 通信和运行时额外分配。

因此 Capacity 倍数不能简单按 CP Size 推算，必须拆分 Owned KV、Indexer Cache、Remote Scratch、预留 Page 和可用池容量分别核算。

**性能代价**
- Remote Layer Broadcast 增加 CP 通信量。
- Layer 访问顺序与通信时序可能影响 Prefill 关键路径。
- 多 Rank P/D Transfer 增加连接、元数据和调度复杂度。
- 若通信不能与计算重叠，容量收益可能以 Prefill TPS/TTFT 回退为代价。

核心评估指标：每 Rank HBM 节省量、Remote Layer Broadcast Bytes、通信延迟、计算/通信重叠率、P/D KV Transfer 时间、TTFT、Prefill TPS 和最大可承载上下文。

### 3.5 适用边界

当前实现面向 DSA MLA 模型的 Prefill CP，并受 CP Strategy、P/D Worker 角色和模型适配条件约束。它不是通用 KV Cache 分片开关，也不等价于 PP。开启前需要核对当前 SGLang 版本的参数校验与模型支持。

---

## 4. 交叉技术：压缩、稀疏化、缓存分层如何组合

| 技术 | 优化维度 | 减少的数据/资源 | 新增成本 |
|---|---|---|---|
| FP8/FP4 KV | 表示精度 | 每 Token KV Bytes、HBM 读流量 | Scale、量化误差、Kernel 适配 |
| HiCache | 缓存层级与生命周期 | GPU 常驻 Prefix KV | Lookup、Restore、Backup、IO |
| HiSparse | Token 访问集合 | GPU 常驻 Sparse KV | Top-K、Swap-in、随机搬运 |
| Layer Split | Layer 所有权 | 每 CP Rank 重复分配的 Cache Layer | Remote Broadcast、Scratch |
| P/D Transfer | 计算部署边界 | P/D 资源耦合 | 网络传输、Layout 转换、同步 |
| Unified Radix | 状态组织 | 混合模型状态遗漏/重复缓存 | 状态元数据、边界管理 |

组合时必须先明确数据对象和生命周期：
- FP8/FP4 可减少 HiCache 各层保存的数据量，但 Host/L3 Restore、Scale 元数据和 Attention Backend 必须支持该格式。
- HiSparse 管理稀疏 Attention 的 Token 工作集；HiCache 管理跨请求 Prefix 的复用生命周期，语义不同，不是同一层缓存的替代方案。
- Layer Split 管理 CP Rank 的 Layer 所有权；HiSparse 管理 Decode 的 Token 热工作集，理论上可互补，但需验证 P/D 传输与 Host Pool 的分片语义。
- Unified Radix 管理完整 Hybrid State Prefix；缓存对象不再局限于 KV Tensor。

---

## 5. 尚处于研究或局部工程尝试的技术

本章区分论文算法、独立原型和未合入 PR。技术是否可用应按具体框架版本、模型、硬件与 Backend 判断，不以论文发表或单个 PR 存在作为生产成熟度依据。

### 5.1 HCAttention：K/V 非对称异构存储

K 用于 QK Score 计算，V 用于加权聚合。该方向尝试将 K 与 V 分开管理：更关键或用于筛选的 K 留在 GPU，大规模 V 放在 Host，完成候选筛选后再按需 Fetch Value。

关键问题：
- Value Fetch 是否形成随机访存瓶颈。
- Top-K 与 Host→GPU 传输能否从 Attention Critical Path 前移。
- 不同 Head/Layer 的 K/V 访问模式是否稳定。
- Kernel 如何融合索引、Gather 与 Attention。

### 5.2 HqeKV：量化与 Token Eviction 联合优化

在固定 KV 预算下，根据 Token 重要性分配不同精度：
- 高重要性 Token 保留较高精度。
- 中等重要性 Token 低比特量化。
- 低重要性 Token 淘汰。

难点在于重要性估计开销、混合精度 Page 元数据、非规则 Kernel，以及模型/任务变化时质量稳定性。核心实验应给出同等显存预算下的质量—容量 Pareto 曲线。

论文：[HqeKV](https://aclanthology.org/2026.findings-acl.201/)。

### 5.3 Behavior-Preserving KV Compression：以输出行为评估 KV 价值

Attention Score 不一定等于 Token 对最终输出的因果贡献。该方向通过估计移除 KV 前后 Logits/输出分布变化，指导 Token 保留与淘汰。

关键难点：
- 行为差异估计本身可能需要额外前向计算。
- Logits 距离与下游任务质量并不完全等价。
- 需要将估计成本纳入在线收益模型，而不只比较压缩率。

论文：[Behavior-Preserving KV Cache Compression](https://aclanthology.org/2026.emnlp-main.2010/)。

### 5.4 KVP：学习型 KV Eviction Policy

利用历史 Trace 学习 Token 的未来访问价值或任务贡献，预测哪些 KV 应长期保留。可在 Head、Layer、请求类型或任务维度学习不同策略。

关键问题是离线训练与线上分布漂移、模型迁移泛化、策略推理成本，以及 Cache Manager 与异步预取的耦合。

论文：[Learning to Evict from KV Cache (KVP)](https://proceedings.mlr.press/v306/moschella26a.html)。

### 5.5 KVCrush：聚类辅助的 Token Eviction / Compression

在 Attention Score 筛选基础上，用低开销聚类保留代表性 Token，并保留 Start、Recent 和 Budget Token。有效 KV 长度从完整序列长度缩减为：

`S_{effective}=S_{start}+S_{budget}+S_{recent}`

vLLM 有对应实现 PR #47967，但截至 2026-12-16 仍为 Open；该 PR 还要求 Eager Mode，且压缩重排与 Prefix Cache 的 Block 共享存在冲突，需要关闭 Prefix Caching。它属于工程尝试，不应描述为 vLLM 主线默认能力：[vLLM #47967](https://github.com/vllm-project/vllm/pull/47967)。

### 5.6 KVServe：面向 SLO 的 KV Transfer 压缩控制

根据网络带宽、压缩/解压开销、排队延迟和 Prefill 重算成本，动态选择 KV 传输压缩策略。

`T_{compressed}=T_{compress}+T_{network}+T_{decompress}+T_{queue}`

应与不压缩传输和重新 Prefill 比较。压缩率高并不保证端到端延迟更低。

论文：[KVServe](https://arxiv.org/abs/2605.13734)。

### 5.7 KVCC：KV 优化编译器与运行时

尝试将量化、淘汰、布局转换和缓存策略抽象成可组合操作，由 Compiler/Runtime 生成或调度实现。难点在于 KV 生命周期、跨层状态一致性、CUDA Graph、异步传输、Prefix Cache 与 P/D Connector 的组合，以及生成 Kernel 的性能和可调试性。

论文：[KVCC](https://arxiv.org/abs/2612.16243)。

### 5.8 TurboQuant：低比特 KV 表示与 Kernel 协同

TurboQuant 属于量化算法与 Attention Kernel 联合设计方向，不能仅按“压缩比”评价；需要关注量化/反量化是否在 Attention Kernel 内融合、边界层处理、模型质量和硬件覆盖。vLLM 有主线实现与后续 Kernel 适配，SGLang 的相关尝试不能据此视为已合入。代表资料：[TurboQuant](https://arxiv.org/abs/2504.19874)、[vLLM #38479](https://github.com/vllm-project/vllm/pull/38479)。

---

## 6. 实验设计：从容量收益到端到端收益

### 6.1 统一基线

每项 KV 优化至少使用同一模型、权重精度、Attention Backend、并行拓扑、输入/输出长度分布和并发设置，对比：
- Baseline：关闭目标 KV 优化。
- Feature：仅开启目标优化。
- Ablation：分别关闭量化、预取、重排、异步传输等子模块。
- Stress：长上下文、高并发、Cache Miss、抢占、请求取消与 P/D 负载不均。

### 6.2 必须分开的指标

| 维度 | 指标 |
|---|---|
| 容量 | KV Bytes/Token、HBM KV Pool、Host Pool、L3 容量、最大并发 |
| 缓存 | Prefix Hit Rate、Hit Tokens、L1/L2/L3 命中、Eviction |
| 传输 | D2H/H2D/RDMA Bytes、有效带宽、IO Size、Queue Depth |
| 稀疏访问 | Top-K 延迟、Swap-in Bytes/Step、Device Buffer Hit Rate |
| 并行 | Remote Layer Bytes、Broadcast Latency、Rank 间负载不均 |
| 流水线 | Prefetch Accuracy、Overlap Ratio、Unused Prefetch Bytes |
| 服务 | TTFT、TPOT/ITL、Output TPS、总吞吐、P50/P99 |
| 质量 | Needle、RULER、LongBench 及目标业务任务准确率 |

### 6.3 收益判断

容量提升不能替代吞吐验证。应同时报告：
- 固定并发下的 TTFT、TPOT、吞吐变化。
- 固定 SLO 下最大可承载并发与上下文长度。
- Cache Hit 与 Miss 两类请求的性能。
- 预取无效率、恢复时间和额外通信成本。
- 长上下文质量是否变化。

### 6.4 技术选择的核心问题

- Prefix 重复率高：优先优化 Radix 命中、HiCache Restore 与缓存路由。
- 单请求历史 KV 太大、Decode 访问稀疏：评估 HiSparse。
- Prefill CP 下 DSA Cache 在 Rank 间重复占用：评估 Layer Split。
- Decode 明显受 KV 带宽限制：评估 FP8/FP4 与 Attention Kernel 融合。
- P/D 传输占比高：优化 KV Layout、增量传输、Connector 和传输重叠。
- Hybrid Attention 状态无法完整命中：先解决 Unified State Cache 的正确性与生命周期。

---

## 参考资料与源码

### SGLang
- [HiCache System Design](https://docs.sglang.ai/advanced_features/hicache_design)
- [HiSparse Guide](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hisparse_guide.mdx)
- [Unified Radix Cache](https://www.sglang.io/blog/unified-radix-cache)
- [DSA Cache Layer Split 实现](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/dsa_cache_layer_split.py)
- [HiSparse 初始实现 #20343](https://github.com/sgl-project/sglang/pull/20343)
- [DSA Layer Split #29421](https://github.com/sgl-project/sglang/pull/29421)
- [HiCache staged write-back #39606](https://github.com/sgl-project/sglang/pull/39606)
- [L3 Prefetch Window #58682](https://github.com/sgl-project/sglang/pull/58682)

### vLLM
- [KV Offloading Usage](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/)
- [KV Offloading Connector Architecture](https://vllm.ai/blog/2026-01-08-kv-offloading-connector)
- [Distributed KV Cache Transfer](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_transfer/README.md)
- [HiSparse host-resident hot buffering #53781](https://github.com/vllm-project/vllm/pull/53781)
- [KVCrush proposal #47967](https://github.com/vllm-project/vllm/pull/47967)
- [TurboQuant #38479](https://github.com/vllm-project/vllm/pull/38479)

### 论文
- [TurboQuant](https://arxiv.org/abs/2504.19874)
- [HqeKV](https://aclanthology.org/2026.findings-acl.201/)
- [Behavior-Preserving KV Cache Compression](https://aclanthology.org/2026.emnlp-main.2010/)
- [HCAttention](https://www.sciencedirect.com/science/article/abs/pii/S0925231226016450)
- [KVP](https://proceedings.mlr.press/v306/moschella26a.html)
- [KVServe](https://arxiv.org/abs/2605.13734)
- [KVCC](https://arxiv.org/abs/2612.16243)
