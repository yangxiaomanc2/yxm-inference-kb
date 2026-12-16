# KV Cache 优化技术：SGLang / vLLM 工程落地与研究阶段分类

> **核对日期：2026-12-16**  
> **范围：** SGLang、vLLM 主线文档/公开实现，以及 2026 年 6 月至 12 月值得关注的 KV Cache 新技术。  
> **目标：** 区分“推理引擎已有实现并有文档/测试依据”与“论文提出或研究原型验证，但尚无证据表明已进入 SGLang/vLLM 主线”。

## 0. 结论先行

KV Cache 技术不能只分成“已落地”和“理论”两类。至少要区分四个证据等级：

1. **引擎已集成：** SGLang/vLLM 官方文档或主线代码存在可配置实现。
2. **引擎有条件支持：** 功能已存在，但仅支持特定 GPU、Attention Backend、模型结构或 Connector。
3. **其他引擎已实现：** 例如 TensorRT-LLM 已提供功能，但不能据此推断 SGLang/vLLM 已支持。
4. **研究/原型阶段：** 有论文、实验或独立原型，但截至核对日期未找到进入 SGLang/vLLM 主线的可靠证据。

“官方文档列出支持”不等于“在所有模型和硬件上都经过生产验证”；“论文实验有效”也不等于“生产服务吞吐已经提升”。

### 总体分类

| 技术方向 | SGLang | vLLM | 结论 |
|---|---|---|---|
| Block/Paged KV 管理 | 已集成 | 已集成（PagedAttention 路线） | 工程成熟 |
| Prefix/Prompt KV 复用 | Radix Cache 已集成 | Automatic Prefix Caching 已集成 | 工程成熟 |
| FP8 KV Cache | 已集成，依赖 Backend | 已集成，支持多种 scale 方案 | 工程成熟但需校准 |
| FP4/NVFP4 活跃 KV | 已有实验性格式（nvfp4、fp4_mx_block16），Backend/平台受限 | NVFP4+SWA/FP8 混合格式，要求 SM100+ 与 FlashInfer TRT-LLM 路径 | 有条件支持，不能泛化 |
| CPU KV Offloading | HiCache L2 | OffloadingConnector | 已集成 |
| 多级/远端 KV 存储 | HiCache L3，支持多个后端 | TieringOffloading / Mooncake 等 Connector | 已集成，配置与成熟度不同 |
| P/D KV Transfer | 已集成多种传输方案 | KV Connector / Disaggregated Prefill | 已集成；vLLM 文档仍标注部分能力 experimental |
| Layer/Page Layout、异步搬运 | HiCache 有 layer_first/page_first/page_first_direct 与传输优化 | Connector/Worker 层支持异步传输，具体布局依 Connector | 已有工程实现 |
| KV 动态混合精度/冷页压缩 | 未找到等价主线实现证据 | 未找到等价主线实现证据 | 不能算 SGLang/vLLM 已落地 |
| Token 语义淘汰/行为保持压缩 | 未找到 | 未找到 | 研究阶段 |
| K/V 非对称异构访问 | 未找到 | 未找到 | 研究阶段 |
| RL 学习 KV 淘汰策略 | 未找到 | 未找到 | 研究阶段 |
| KV 优化 DSL/Compiler（KVCC） | 未找到主线集成证据 | 未找到主线集成证据 | 研究/原型阶段 |
| KVServe 自适应通信压缩 | 未找到 | 未找到 | 论文/原型阶段 |
| TriAttention | 未找到 | 未找到 | TensorRT-LLM 已实现，非 SGLang/vLLM 已验证 |

---

## 1. 已经在 SGLang / vLLM 应用的技术

### 1.1 Block 化 KV Cache 管理

**状态：SGLang、vLLM 均已应用。**

把连续 KV Tensor 拆分为固定大小的 Block/Page，由 Cache Manager 管理分配、释放、复用和淘汰，避免请求长度不同造成的大量显存碎片。

- vLLM：PagedAttention 是其标志性设计，KV block 由 block table 管理。
- SGLang：采用分页 KV 存储，并由 RadixAttention/Radix Cache 管理可复用前缀；不能把 SGLang 的 Radix Cache 简化为 vLLM PagedAttention 的同一个实现。
- 该类技术主要改善显存利用率和缓存管理，不直接减少每 Token 的 KV 数学表示大小。

**工程判断：成熟基础设施，不属于最近半年新技术。**

### 1.2 Prefix Cache / Radix Cache

**状态：SGLang、vLLM 均已应用。**

- SGLang：Radix Cache/RadixAttention，根据 Token 前缀匹配复用历史 KV。
- vLLM：Automatic Prefix Caching（APC），复用相同前缀对应的 KV blocks。
- 主要收益是减少重复 Prefill、降低 TTFT；并不意味着不同语义但 Token 不同的文本可以直接复用。
- 命中率依赖 Prompt 前缀稳定性、缓存容量、淘汰策略和请求路由。

**近期演进：** SGLang 在 2026-09 发布 Unified Radix Cache 相关介绍，重点是混合 Attention 模型中 FULL、SWA、Mamba 状态的统一前缀缓存语义。它是现有缓存体系的近期增强，不是 Prefix Cache 首次出现。

### 1.3 FP8 KV Cache Quantization

**状态：SGLang、vLLM 均已应用。**

作用：降低 KV 存储字节数，提升同一 HBM 容量可容纳的 Token 数，并降低 KV 读取带宽压力。

- SGLang：文档列出 FP8 E4M3/E5M2，并强调需要选择支持量化 KV 的 Attention Backend；若先反量化再执行 Attention、且没有融合 Kernel，可能出现明显性能倒退。
- vLLM：支持 FP8 KV Cache；支持 Per-tensor scale 和特定 Backend 下的 Per-attention-head scale；可使用默认 scale 或通过 llm-compressor 校准。
- 量化精度、scale 方式、Backend、模型层结构会共同影响输出质量和性能。

**工程判断：成熟功能，但不能只根据“FP8”标签判断性能。需要在目标模型、Backend 和输入分布上测 TPOT、吞吐和质量。**

### 1.4 FP4 / NVFP4 活跃 KV Cache

**状态：两边均有条件支持，不能泛化为通用支持。**

- SGLang：当前官方文档明确将 FP4 KV Cache 标为 experimental，提供 `nvfp4`、`fp4_mx_block16` 两种 E2M1 recipe；实际可用性受平台和 Attention Backend 支持矩阵限制。文档还列出 Ascend A2 DSA 场景的 INT8 packed KV，但存在模型、RoPE 维度、DCP、DSA layer-split 和 sparse offload 等限制。
- vLLM：文档列出 `nvfp4_swa_fp8`、`nvfp4_4over6_swa_fp8` 等混合格式：Full-attention 层用 NVFP4，SWA 层用 FP8；要求 SM100 GPU 和 FlashInfer TRT-LLM Attention 路径。
- 活跃 KV 量化是 GPU 中的 KV 本身使用低比特格式；与“只在 Host/SSD 冷存储层压缩，回到 GPU 前恢复运行时精度”的 Cold-page Quantization 不同。

**工程判断：有条件的工程实现。必须按 GPU 架构、Backend、模型 Attention 类型核对，不能直接推断 P800 等国产 GPU 可用。**

### 1.5 CPU KV Offloading / 多级缓存

**状态：SGLang、vLLM 均已应用，但架构和后端不同。**

**SGLang HiCache**
- L1：GPU HBM。
- L2：CPU DRAM。
- L3：外部/分布式存储。
- 支持 `layer_first`、`page_first`、`page_first_direct` 等 Host Memory Layout。
- 文档列出 file、Mooncake、HF3FS、NIXL、AIBrix 等存储后端。
- 提供 GPU/CPU 传输优化，并可在 Prefill 中尝试 Layer N 计算与 Layer N+1 KV 加载重叠。
- Buffer-only 模式让 Host 仅作为传输缓冲区，而不是长期保留 L2 缓存副本。

**vLLM OffloadingConnector**
- CPU 主缓存层，可选 TieringOffloadingSpec、FSOffloadingSpec 等配置。
- GPU↔CPU 使用异步 DMA 传输；多级层的次级存储访问通常经 CPU 主层中转。
- 可通过 MooncakeStoreConnector 等扩展到共享/远端 KV 存储。
- 文档列出的可用平台和 Connector 能力有约束，不能认为所有存储层均可直接 GPU DMA。

**工程判断：这是当前最值得生产优化的方向之一。重点不是“多一层内存”本身，而是命中率、迁移成本、预取、布局转换、传输与计算重叠。**

### 1.6 P/D 分离和跨节点 KV Transfer

**状态：SGLang、vLLM 均已有实现。**

- SGLang：支持 Prefill/Decode 分离及多种 KV Transfer/存储集成路径；具体依赖版本、传输后端和部署拓扑。
- vLLM：Disaggregated Prefilling 通过 KV Connector 在 Prefill Worker 与 Decode Worker 间传递 KV；官方文档明确标注 experimental，并指出该功能本身不提升整体吞吐，主要用于分别调优 TTFT/ITL、控制尾延迟。支持 NIXL、Mooncake、LMCache、Offloading 等 Connector，但生产级能力依 Connector 而异。
- vLLM 的 NIXL、Mooncake 等 Connector 还可与共享 KV Store、多 Connector 组合。
- P/D 分离与“KV 压缩算法”不是一回事：前者建立 KV 的生产者/消费者和传输通道，后者决定传输的数据表示或规模。

**工程判断：基础设施已落地，但跨 TP/PP/DCP 拓扑、KV Layout、模型状态、网络协议、校验和失败恢复必须按 Connector 验证。尤其 vLLM 当前 OffloadingConnector 文档注明 CUDA/ROCm/XPU 平台范围；canonical_layout 仅支持 TP-only，不支持 PP、PCP、DCP，也不支持 packed/cross-layer KV layout。**

---

## 2. 其他引擎已经实现，但不能归类为 SGLang/vLLM 已验证

### 2.1 Cold-page Quantization（NVFP4 / TurboQuant）

**状态：TensorRT-LLM 已提供；SGLang/vLLM 未找到同等功能主线实现证据。**

- GPU 热 Page 保持模型运行时 KV 类型（如 BF16/FP16/FP8）。
- Page 迁移到 Host/Disk/Mooncake 冷层时，编码成更紧凑的 NVFP4 或原型 TurboQuant 表示。
- 冷 Page 恢复到 GPU 后，解码回运行时 KV 类型，再交给常规 Attention。
- 因而不要求 GPU Attention Kernel 直接读取冷存储格式。
- TensorRT-LLM 文档列出对若干模型家族的测试；模型支持范围、RoPE 处理和混合状态处理有具体限制。

**为什么值得关注：** 这是“存储层压缩”，可与活跃 KV 精度解耦，适合冷 KV 容量或迁移带宽成为瓶颈的场景。

**不要混淆：** TensorRT-LLM 支持不等于 SGLang/vLLM 支持；也不能把 Cold-page NVFP4 等同于 Active NVFP4 KV。

### 2.2 TriAttention

**状态：TensorRT-LLM 已实现；SGLang/vLLM 未找到主线集成证据。**

- 生成期间周期性评估 KV Token 重要性。
- 保留较有价值的 Token，并物理压缩 Cache。
- 目标是减少活跃 KV 占用和 Attention 工作量。
- TensorRT-LLM 文档要求离线 Calibration 文件，并列出特定模型/Cache 结构限制；其支持表不包含 MLA/DSA 的通用支持。

**工程判断：** 可作为动态 Token Retention 的可运行参照，但不是 SGLang/vLLM 当前已验证能力。将其移植到 MLA/DSA 需要单独设计。

---

## 3. 仍处于论文研究、原型或未进入 SGLang/vLLM 主线的技术

以下分类的意思是：截至 2026-12-16，没有找到足够证据证明这些方法已进入 SGLang/vLLM 主线并成为可配置、可复现的官方功能。它们可能有论文代码或独立原型，不能简单称为“纯理论”。

### 3.1 HCAttention：K/V 非对称异构计算

核心思想：
- K 用于计算 Attention Score，V 用于加权聚合。
- 将 K 与 V 分开管理：部分 K 保留在 GPU，较大规模 V 保留在 CPU。
- GPU 先估计全局重要性，再按需获取 Value。
- 目标是在降低 GPU HBM 占用的同时，尽可能维持 Attention 行为。

主要风险：
- CPU Value Fetch 的延迟和随机访问。
- PCIe/NVLink 带宽与请求并发。
- Top-K 选择误差。
- Attention Kernel 与数据搬运的流水线融合。

**分类：研究/原型阶段；未证实进入 SGLang/vLLM 主线。**

### 3.2 HqeKV：量化与 Eviction 联合优化

核心思想：
- 高重要性 KV 保留高精度。
- 中等重要性 KV 采用低比特量化。
- 低重要性 KV 直接淘汰。
- 在固定内存预算下联合选择压缩精度和保留集合。

工程难点：
- 混合精度 KV 的 Block/Token 管理。
- Attention Kernel 对混合格式的支持。
- 动态量化、反量化和 Cache 元数据开销。
- 不同层、Head、上下文分布的精度敏感性。

**分类：论文/研究原型；未证实进入 SGLang/vLLM 主线。**

### 3.3 Behavior-Preserving KV Compression

核心思想：
- 不仅使用 Attention Score 作为 Token 重要性代理。
- 估计删除 KV 后模型输出分布/Logits 的变化。
- 用行为变化而非单一注意力分数决定保留与淘汰。

工程难点：
- 重要性估计额外计算成本。
- 压缩决策与线上 Decode 分布的偏差。
- 大词表 Logits 近似和跨层传播。
- 在线决策是否足够快。

**分类：论文研究阶段；未证实进入 SGLang/vLLM 主线。**

### 3.4 KVP：学习型 KV Eviction Policy

核心思想：
- 将 KV Token 保留/淘汰视为学习排序问题。
- 使用历史推理 Trace 训练轻量策略。
- 研究按 KV Head 学习不同的保留行为。

工程难点：
- 训练 Trace 与线上分布漂移。
- 模型、任务和上下文长度泛化。
- 策略计算与排序开销。
- Per-head 管理带来的碎片与调度复杂度。

**分类：论文/研究原型；未证实进入 SGLang/vLLM 主线。**

### 3.5 KVServe：Service-aware KV 通信压缩

核心思想：
- 针对 P/D 分离的 KV 传输，动态选择压缩策略。
- 联合考虑压缩、网络传输、解压和 SLO。
- 使用在线控制器在带宽、计算资源和质量之间取舍。

端到端传输成本应拆成：

`T = T_compress + T_network + T_decompress + T_sync`

需要与重新计算 Prefill 的成本比较，不能只看压缩率。

**分类：论文/原型阶段；未证实进入 SGLang/vLLM 主线。**

### 3.6 KVCC：KV 优化编译器与运行时

核心思想：
- 把 KV Cache 优化抽象为 DSL/基础操作。
- 使用 Compiler/Runtime 将压缩、淘汰、布局等策略集成进推理引擎。
- 降低每种 KV 算法都要修改 Cache Manager、Scheduler、Attention Backend 的集成成本。

工程难点：
- KV Block 生命周期和状态一致性。
- DSL 对不同 Cache 结构的表达能力。
- 与 CUDA Graph、异步传输、Prefix Cache 的交互。
- 编译器生成代码的可调试性和性能可预测性。

**分类：系统研究/原型阶段；未证实进入 SGLang/vLLM 主线。**

---

## 4. 最近半年（2026-06 至 2026-12）的技术时间线与边界

| 时间 | 技术/进展 | 正确归类 |
|---|---|---|
| 2026-07 | HqeKV 论文 | 研究方法 |
| 2026-08 | SGLang HiCache Buffer-only、分支检查点/状态恢复等增强 | SGLang 已有工程功能的近期演进 |
| 2026-09 | SGLang Unified Radix Cache 介绍 | SGLang 已有 Prefix Cache 的混合模型扩展 |
| 2026-10 | SGLang HiCache Hybrid Model / Mooncake L3 工程介绍 | SGLang 工程实现 |
| 2026-10 | HCAttention、Behavior-Preserving 相关研究 | 研究方法 |
| 2026-12 | KVCC 论文 | 系统研究/原型 |
| 2026-12-16 | 本次核对截止 | — |

**重要校正：** HiCache、Prefix Cache、FP8 KV、PagedAttention、KV Offloading 都不是最近半年才首次出现。最近半年值得关注的是它们在 Hybrid Model State、远端存储、传输布局、Buffer-only、异步流水线和多 Connector 方面的演进。

---

## 5. 对长上下文、MoE、MLA/DSA、P/D 部署的工程建议

### P0：优先验证现有引擎能力

1. FP8 KV：按模型和 Attention Backend 验证精度、KV Bytes/Token、TPOT。
2. Prefix Cache：测命中率、前缀长度分布、TTFT 和热点倾斜。
3. HiCache / OffloadingConnector：测 HBM 释放量、CPU/远端命中率、恢复延迟。
4. P/D KV Transfer：测端到端传输时延、有效带宽、失败恢复和 TP 拓扑兼容性。
5. Layout：对比 layer_first、page_first、page_first_direct，分别测 GPU↔Host 和 Host↔L3。

### P1：研究冷数据压缩

优先关注 Cold-page Quantization，而不是直接把所有活跃 KV 改成低比特：
- 热 KV 保持当前 Attention Backend 最稳定的运行时精度。
- 冷 KV 在卸载边界压缩。
- 恢复时解码为运行时格式。
- 分别测压缩时间、存储读写、恢复时间和精度。

注意：当前 TensorRT-LLM 的实现不能直接视为 SGLang/vLLM 或昆仑芯 P800 的现成功能。

### P2：研究动态 Token Retention

将 HqeKV、HCAttention、Behavior-Preserving、KVP 作为候选研究方向：
- 先在离线 Trace 上验证压缩率—质量 Pareto 曲线。
- 再评估每步 Decode 的在线策略开销。
- 最后才考虑接入 Cache Manager/Attention Backend。

对于 MLA/DSA，不要直接照搬 MHA/GQA 的 Token Eviction 算法；必须明确 latent KV、索引缓存、RoPE/NoPE、稀疏候选选择等状态是否需要一起保留。

### 必须统一统计的指标

| 指标 | 含义 |
|---|---|
| KV Bytes/Token | 每 Token 实际缓存字节数 |
| HBM KV Capacity | GPU 可容纳 Token 数 |
| L2/L3 Hit Rate | Host/远端命中率 |
| Eviction/Restore Rate | 淘汰和恢复频率 |
| KV Transfer GB/s | 有效 KV 传输带宽 |
| Restore Latency | KV 恢复延迟 |
| Attention Time | Attention Kernel 时间 |
| TTFT / TPOT | 首 Token 与单 Token 延迟 |
| Output TPS | 输出吞吐 |
| Quality | 长上下文检索、问答和任务质量 |

不要把 Cache Capacity 增长直接等同于吞吐提升；也不要把 Prefix Cache 命中率与压缩率混为一谈。

---

## 6. 最终判断

- **当前可以直接在 SGLang/vLLM 研究和验证：** Block KV、Prefix Cache、FP8 KV、条件性 FP4/NVFP4、CPU Offloading、多级存储、P/D KV Transfer、Layout 与异步搬运。
- **其他引擎已有实现、值得借鉴但不能冒充 SGLang/vLLM 能力：** TensorRT-LLM Cold-page NVFP4/TurboQuant、TriAttention。
- **仍需研究或移植：** HCAttention、HqeKV、Behavior-Preserving、KVP、KVServe、KVCC。
- **最现实的近期路线：** 先把现有 HiCache/Offloading + Prefix Cache + KV Transfer + FP8/FP4 Backend 组合调好，再评估冷页压缩，最后研究语义级 Eviction 和 K/V 非对称计算。

对当前 SGLang/vLLM 长上下文与 P/D 工程，优先收益通常来自缓存复用、分层存储、布局和传输流水线；论文级动态淘汰方法可能提供更高压缩率，但距离生产可用仍有算法、Kernel 和调度集成工作。

---

## 7. 参考资料（优先官方文档与论文）

### SGLang
1. [HiCache System Design and Optimization](https://docs.sglang.ai/advanced_features/hicache_design)
2. [HiCache in SGLang — SGLang Blog, 2026-10-19](https://www.sglang.io/blog/hicache)
3. [Unified Radix Cache — SGLang Blog, 2026-09-23](https://www.sglang.io/blog/unified-radix-cache)
4. [Quantized KV Cache](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/quantized_kv_cache.mdx)（FP8、实验性 FP4、Ascend A2 INT8 限制）
5. [Attention Backend Support Matrix](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/attention_backend.mdx)

### vLLM
6. [Quantized KV Cache](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/)
7. [KV Offloading Usage Guide](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/)（平台、canonical layout、TP-only 限制）
8. [Disaggregated Prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/)（experimental；官方明确说明本身不提升吞吐）
9. [MooncakeStoreConnector Usage Guide](https://docs.vllm.ai/en/latest/features/mooncake_store_connector_usage/)

### Other engines
10. [TensorRT-LLM KV Cache Compression](https://nvidia.github.io/TensorRT-LLM/features/kv-cache-compression.html)

### Research papers
11. [HqeKV: Towards Hybrid Quantization and Eviction for KV Cache in Long-Context LLM Inference](https://aclanthology.org/2026.findings-acl.201/)
12. [Behavior-Preserving KV Cache Compression](https://aclanthology.org/2026.emnlp-main.2010/)
13. [HCAttention: Extreme KV cache compression via heterogeneous attention computing for LLMs](https://www.sciencedirect.com/science/article/abs/pii/S0925231226016450)
14. [Learning to Evict from Key-Value Cache (KVP)](https://proceedings.mlr.press/v306/moschella26a.html)
15. [KVServe: Service-Aware KV Cache Compression for Communication-Efficient Disaggregated LLM Serving](https://arxiv.org/abs/2605.13734)
16. [KVCC: Compiling KV Cache Optimizations into Production Inference Engines](https://arxiv.org/abs/2612.16243)

## 8. 证据与版本说明

- 本文是截至 2026-12-16 的公开资料核对快照。
- “已集成”以官方文档、支持矩阵、公开代码或官方工程文章为依据；它不等于在任意模型/硬件上通过生产验收。
- “未找到主线集成证据”不等于断言绝对不存在第三方分支、私有补丁或实验 PR。
- 论文中的最高加速比、压缩率和质量数据属于作者实验结果，不能直接作为 SGLang/vLLM 的性能承诺。
- 对 P800 等非 NVIDIA 平台，必须重新核对 Attention Backend、量化格式、DMA/RDMA 路径和存储 Connector 的实际支持情况。
