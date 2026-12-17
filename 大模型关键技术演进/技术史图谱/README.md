# 大模型技术史图谱

[打开交互式图谱](./) · [返回大模型关键技术演进专题](../) · [查看节点数据](./milestones.json) · [查看原图索引](./figures.json)

## 图谱目前覆盖什么

数据截至 **2026-12-17**，目前收录 69 个精选技术节点，分为 9 条并行技术线：

- 基础架构：Attention、Transformer 与序列模型前史。
- 模型架构：GPT/BERT、MHA/MQA/GQA、MoE、MLA、Mamba/SSM 等。
- 训练与推理能力：Scaling Laws、Chinchilla、SFT、RLHF、DPO、GRPO、Reasoning 与 Test-time Compute。
- 推理系统与 KV：FlashAttention、PagedAttention、Prefix/Radix Cache、量化、P/D 分离、HiCache、Unified Radix Cache 等。
- 长上下文：RoPE 扩展、YaRN、LongRoPE、Ring Attention、Context Parallel。
- 检索与知识：DPR、RAG、RETRO、GraphRAG 与检索系统工程化。
- 多模态：ViT、CLIP、LLaVA 与视频/音频相关路线。
- Agent 与协议：ReAct、Toolformer、MCP、Agent Runtime/Harness。
- 框架生态：ChatGPT、GPT-4、Llama 2 等代表性模型/产品发布，以及 SGLang 等推理框架的工程阶段变化。

这是精选图谱，而不是完整论文目录。日期分别记录首次公开/预印本与正式发表/官方发布，避免把“论文提出”与“框架落地”混成一个时间。

## 数据字段

### milestones.json

每条技术节点至少应包含：

| 字段 | 含义 |
|---|---|
| `id` | 稳定唯一 ID；创建后尽量不修改 |
| `plot` | 时间线的数值横坐标，按首次公开时间换算 |
| `date` / `year` | 展示日期与年份 |
| `lane` | 所属技术泳道 |
| `kind` | paper / model / system / release / protocol / ecosystem 等 |
| `problem` | 该工作试图解决的具体瓶颈 |
| `design` | 原始设计和关键机制，不只写摘要结论 |
| `impact` | 对后续研究、模型或工程系统的影响 |
| `limits` | 适用边界、代价、未解决问题和容易误读的地方 |
| `firstPublic` | 首次公开/预印本日期；不清楚时标范围，不猜精确日期 |
| `formal` | 正式发表、官方发布或明确说明“持续工程演进” |
| `paper` | 优先填写原论文、官方公告或一手项目页面 |
| `implementation` | 相关的官方代码、框架文档或发布记录 |
| `figure` | 对应 figures.json 的图源 ID |
| `next` | 后续分支或相关节点 ID；每个 ID 必须真实存在 |
| `tags` | 用于检索的主题标签 |

### figures.json

每个图源记录论文/官方文章、Figure 编号或页面、原始 URL、类型、许可/使用策略和阅读提示。

- `pdf`：页面可以嵌入原始 PDF 对应页，并提供打开原文的链接。
- `web`：链接到官方博客或官方文档原页；不要擅自抓取并重托管原图。
- `image`：仅当来源与许可明确允许时使用原图 URL 或经授权的本地资源。

## 原图使用与版权原则

1. **优先原始设计图。** 原论文 Figure 往往比二次解释图更能体现作者定义的模块边界、数据流、假设和比较对象。
2. **能嵌入，不等于能复制。** 对 NeurIPS、USENIX、OpenAI、arXiv 等来源，默认嵌入原始 PDF/网页并链接出处；不把 PDF 截图复制到仓库当作自有图片。
3. **明确许可才本地复用。** 如果论文明确使用 CC BY 4.0 等许可，仍应保留作者、论文、Figure 和许可归属；其他许可不确定的图不下载、不改色、不裁切、不重托管。
4. **自绘图只做补充。** 对原论文未画出的系统级联系、跨论文技术谱系或教学辅助图，可以自绘；文件名与图注要明确标注“本专题补充示意图”，不能假装成原图。
5. **记录精确位置。** 对 PDF 原图标注 Figure 编号、论文标题和 PDF 页码；页码变化或不同版本有差异时注明所用版本。

## 新增节点流程

1. 找到一手论文、官方技术报告、官方仓库/发布说明；新闻转述或二手博客只能作为发现入口。
2. 分别记录首次公开日期、正式会议发表日期和工程落地日期。无法确认的日期写范围或“未单独标注”。
3. 用自己的话描述问题、设计、影响和限制；不要只复制 Abstract。
4. 把节点放在正确的技术层级和泳道中；不要把“论文提出”“框架支持”“生产默认启用”作为同一事件。
5. 增加后续分支关系，并确保所有 `next` ID 都存在。
6. 如果原文有图，优先在 figures.json 新增 PDF/官方网页来源，再把图源 ID 填入 milestone 的 `figure`。
7. 最后校验 JSON 语法、唯一 ID、图源 ID 和 next 引用，更新 CHANGELOG。

## 建议长期追踪方向

- KV Cache：表示压缩、保留策略、GPU/CPU/SSD 分层、跨节点迁移、缓存一致性与调度协同。
- Attention 与模型架构：MLA、GQA、混合 Attention/SSM、稀疏索引与长上下文误差边界。
- Serving：Prefill/Decode disaggregation、Chunked Prefill、Speculative Decoding、请求调度和 SLO。
- Agent Runtime：MCP 版本、Harness、权限、安全沙箱、长任务状态恢复、工具可靠性与多 Agent 协作。
- 多模态：图像/视频/音频统一表示、实时流式输入和混合状态缓存。

最后更新：2026-12-17。
