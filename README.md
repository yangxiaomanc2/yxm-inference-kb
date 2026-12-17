# 大模型推理优化知识库

在线地址：**https://yangxiaomanc2.github.io/yxm-inference-kb/**

以官方技术报告、论文和仓库源码为依据，做大模型架构、训练与推理系统研究。尽量标清原始来源，并区分公开结论与工程推断。

## 内容

| 页面 | 内容 |
| --- | --- |
| [知识库主页](./index.html) | 知识页卡片列表，专题正文存 Supabase，打开即读最新版 |
| [大模型关键技术演进](./大模型关键技术演进/) | 面向零基础读者：Transformer、MHA/GQA/MQA、MoE、KV Cache、FlashAttention、PagedAttention、长上下文、RAG、训练、多模态与 Agent |
| [大模型技术史图谱](./大模型关键技术演进/技术史图谱/) | 2014–2026 多泳道技术史：69 个代表性节点，记录论文/工程/协议的首次公开、正式发表、原始设计与后续分支 |
| [DeepSeek-V4.1-Flash 及 Flash 模型关键优化点](./article.html?p=flash) | CED、CSA2、分层稀疏索引、FP4 KV；890 字节/token 的逐项推导；横向对比 MiMo / Qwen / GLM / Step |
| [DeepInfer 框架与创新点](./article.html?p=deepinfer) | DeepSeek 生产推理引擎源码剖析：零开销异步调度、KV 数据模型、DSpark 投机解码、确定性推理 |
| [DeepSeek Harness 框架与创新点](./article.html?p=harness) | “一切皆插件”的 Agent 运行时：Cordis 架构、agent loop、工具流水线与权限边界 |
| [OpenRSI 框架与创新点](./article.html?p=openrsi) | AI4AI / 递归自我改进：搜索—经验—训练闭环、Frontis-MA1 的奖励设计 |
| [从原材料到大模型：AI 算力产业全链路关键技术](./ai-compute-supply-chain/) | 材料、设备、芯片设计、晶圆制造、先进封装、计算卡、数据中心、训练与推理的完整技术地图 |
| [推理优化知识概览](./推理优化知识概览/) | 学习地图：从并行策略到 kernel 开发，带前置依赖、动手练习与官方资料入口 |
| [当前大模型Thinking模式与实现](./当前大模型Thinking模式与实现/) | Thinking/Reasoning 模式、厂商接口、推理训练、vLLM/SGLang 服务端实现与评测方法 |
| [KV Cache 优化技术](./KV-Cache优化技术/) | 技术演进时间线；HiCache、HiSparse、DSA Layer Split；近半年 GitHub PR 活跃度；前沿研究方向 |

## 关于内容形态

知识页正文以 Markdown 存在 Supabase，页面打开时读取并在浏览器端渲染。支持在线编辑、实时同步和 Markdown 导出。\n\n知识页为公开内容，当前编辑入口未做账号隔离；请勿写入内部资料、个人隐私或其他敏感信息。专题中配套的 SVG 图示保存在仓库中，便于后续继续修改。

表中的内容为公开知识资料。专题尽量以原始论文、官方技术报告、官方文档为依据；重绘的概念图会明确标记，不将其冒充为论文原图。

