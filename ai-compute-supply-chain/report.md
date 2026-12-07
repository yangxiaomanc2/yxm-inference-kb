# From Matter to Intelligence
## 从原材料到大模型：AI 算力产业全链路关键技术

这份报告沿着“自然资源与基础材料 → 半导体材料和设备 → 芯片设计 → 晶圆制造与先进封装 → 计算卡和数据中心 → 大模型训练与推理 → 终端应用”展开，解释每一层的输入、核心技术、关键接口、产业角色与瓶颈迁移。重点不是罗列厂商，而是理解技术如何逐层转化为可用的 AI Token 产能。

> **核心结论**：AI 算力不是一颗 GPU 的峰值 FLOPS，而是材料、制造、计算、存储、互联、软件和应用共同构成的系统能力。端到端效率由最紧的资源约束决定，瓶颈会随着模型、负载和系统规模变化而迁移。

---

## 1. 产业链全景：七层主链与两条贯穿性支撑链

半导体产业的经典主流程是芯片设计、晶圆制造、组装测试与封装（ATP）。设计软件/IP、材料、设备则作为跨环节投入；AI 计算产品在封装后还要经过板卡、服务器、集群和软件栈，才成为可调用的模型服务。[OECD：Mapping the Semiconductor Value Chain](https://www.oecd.org/content/dam/oecd/en/publications/reports/2025/06/mapping-the-semiconductor-value-chain_5ba52971/4154cdbf-en.pdf)

```text
自然资源 / 基础化工
        │
        ▼
半导体材料 ─────── 制造设备 / 检测量测
        │                    │
        └────────┬───────────┘
                 ▼
          芯片架构与电路设计
       (EDA / IP / RTL / Physical Design)
                 │ Tape-out
                 ▼
           晶圆制造 (Fab)
     (光刻 / 沉积 / 刻蚀 / 注入 / CMP)
                 │
                 ▼
       晶圆测试 / 切割 / 封装 / 成品测试
                 │
                 ▼
        GPU / HBM / Chiplet 封装器件
                 │
                 ▼
          加速卡 / 主板 / 服务器
                 │
                 ▼
       数据中心 / GPU 集群 / 网络与存储
                 │
                 ▼
        模型训练 / 推理框架 / Serving
                 │
                 ▼
        Agent / API / 企业软件 / 终端设备
```

### 1.1 不能把产业链理解成一条完全线性的流水线

- **设计与制造是不同业务模式**：Fabless 设计公司把版图交给 Foundry；IDM 同时拥有设计和制造能力；Foundry 专注代工；OSAT 专注封装测试。
- **材料和设备是横向供给**：晶圆厂不是只购买硅片，还需要光刻胶、电子特气、湿电子化学品、靶材、抛光材料、设备、量测与维护服务。
- **存储器有独立产品链**：HBM/DRAM 既是独立芯片产品，也通过先进封装成为 GPU 系统的一部分。
- **系统软件贯穿全链路**：EDA 用于设计；固件、驱动和运行时连接硬件；编译器、通信库和推理框架把模型计算映射到计算卡。

### 1.2 主要商业模式

| 模式 | 主要职责 | 典型企业（举例） |
|---|---|---|
| Fabless | 芯片架构、设计与销售，不自建先进晶圆厂 | NVIDIA、AMD、Qualcomm、Broadcom |
| Foundry | 按客户设计制造晶圆 | TSMC、Samsung Foundry、GlobalFoundries |
| IDM | 设计、制造并销售自有芯片 | Intel、Samsung、Micron（产品结构不同） |
| OSAT | 晶圆后段组装、封装与测试 | ASE、Amkor、JCET |
| EDA / IP | 设计自动化工具和可复用电路/IP | Synopsys、Cadence、Siemens EDA、Arm |

企业可能横跨多个环节，表中仅表示其典型产业角色，并非完整业务边界。

---

## 2. 第一层：自然资源与基础原材料

### 2.1 从矿物到电子级材料

芯片制造并不是简单地“把沙子变成芯片”。自然资源必须经过多轮化学提纯、晶体生长、精密加工和污染控制，才可能成为半导体级投入品。

| 基础原料 / 元素 | 下游材料或部件 | 主要用途 |
|---|---|---|
| 石英（SiO₂） | 高纯石英制品、硅提纯原料 | 石英炉管、坩埚及硅材料产业链 |
| 硅 | 多晶硅、单晶硅、硅晶圆 | 逻辑芯片、存储芯片基底 |
| 铜 | 高纯铜靶材、铜箔、互联材料 | 芯片金属互联、封装基板、PCB |
| 铝 | 铝靶材、结构材料 | 薄膜沉积、封装和设备部件 |
| 钨、钽、钴、钌等 | 高纯金属及化合物 | 接触孔、阻挡层、局部互联等工艺 |
| 金、银、锡 | 键合、焊料和表面处理材料 | 封装连接与电气互联 |
| 氟、氯、氮、氩等 | 电子特气及化学品 | 刻蚀、沉积、清洗、保护气氛 |
| 镓、锗、磷、硼等 | 化合物半导体或掺杂源 | 特定器件、外延和电学性质调节 |

注意：并非所有芯片都使用相同材料。先进逻辑、功率半导体、射频器件、化合物半导体和存储器的材料体系存在差异。

### 2.2 硅材料链

典型路径：

1. 石英或其他含硅原料经过还原等工艺得到工业硅。
2. 工业硅经化学转化和提纯，得到适合半导体用途的高纯硅原料。
3. 通过直拉法（Czochralski, CZ）等晶体生长工艺形成单晶硅锭。
4. 硅锭经过切片、倒角、研磨、抛光和清洗，形成硅晶圆。
5. 晶圆厂对晶圆的平整度、颗粒、晶体缺陷、电阻率和金属污染进行严格控制。

300 mm（12 英寸）是先进逻辑和主流高端存储制造的重要晶圆尺寸，但并非所有半导体产品都使用 300 mm 晶圆。

### 2.3 这一层的关键技术壁垒

- **纯度与痕量杂质控制**：极低浓度的金属离子或颗粒也可能造成器件缺陷。
- **晶体缺陷控制**：位错、氧/碳含量、空洞和晶格缺陷会影响器件一致性。
- **表面质量**：纳米级平整度、粗糙度和颗粒控制决定后续工艺窗口。
- **批次一致性与规模化**：能做出样品不等于能持续供应高良率晶圆。

**产业理解**：上游资源丰富不等于具备半导体材料竞争力。核心能力在于提纯、晶体工程、精密加工、污染控制和长期稳定量产。

---

## 3. 第二层：半导体材料、设备与 EDA/IP

这一层由三类关键投入构成：材料、资本设备、设计软件与知识产权。它们共同决定芯片是否“可设计、可制造、可测量”。

### 3.1 半导体材料

| 材料类别 | 代表材料 | 工艺用途 | 关键指标 |
|---|---|---|---|
| 晶圆与衬底 | 硅片、SOI、SiC、GaN 衬底 | 提供器件制造基底 | 晶体缺陷、平整度、电阻率 |
| 光刻材料 | 光刻胶、显影液、底部抗反射涂层 | 将掩模图形转移到晶圆 | 分辨率、灵敏度、线边粗糙度 |
| 光掩模 / Reticle | 石英基板、吸收层、多层反射膜 | 携带待曝光电路图形 | 缺陷、CD、套刻 |
| 电子特气 | 刻蚀、沉积、掺杂和清洗气体 | 提供反应物或工艺环境 | 纯度、水氧含量、颗粒 |
| 湿电子化学品 | 酸、碱、溶剂、清洗液 | 清洗、去胶、湿法刻蚀 | 金属杂质、颗粒、浓度 |
| 薄膜材料 | PVD 靶材、ALD/CVD 前驱体 | 沉积导电、介电和阻挡薄膜 | 纯度、沉积均匀性 |
| CMP 材料 | 抛光液、抛光垫 | 化学机械平坦化 | 去除速率、选择比、缺陷 |
| 封装材料 | ABF、树脂、载板、底填胶、焊料 | 芯片互联和机械/热可靠性 | 翘曲、介电损耗、热膨胀 |

### 3.2 关键制造设备

| 设备 | 解决的问题 | 关键技术指标 / 难点 | 代表厂商 |
|---|---|---|---|
| 光刻机 | 把图形曝光到光刻胶 | 分辨率、NA、套刻、吞吐量 | ASML、Nikon、Canon |
| 涂胶显影设备 | 光刻前后处理晶圆 | 膜厚均匀性、颗粒、工艺稳定性 | Tokyo Electron 等 |
| 薄膜沉积 | 形成导体、介质和半导体薄膜 | 厚度、均匀性、台阶覆盖、成分 | Applied Materials、Lam、ASM、TEL |
| 刻蚀 | 按图形去除材料 | 各向异性、选择比、侧壁形貌 | Lam Research、TEL、Applied Materials |
| 离子注入 | 调整掺杂浓度和分布 | 剂量、能量、均匀性、损伤控制 | Applied Materials、Axcelis |
| CMP | 平坦化多层结构 | 去除速率、平坦度、划伤与残留 | Applied Materials、Ebara |
| 清洗 | 去除颗粒、金属和有机污染 | 清洁度、选择性、材料损伤 | SCREEN、TEL |
| 检测与量测 | 发现缺陷并反馈工艺 | 灵敏度、吞吐、测量精度 | KLA、Hitachi High-Tech |

### 3.3 光刻：关键，但不是唯一的先进制程能力

光刻的简化分辨率关系可用 Rayleigh 形式表达：

[
R approx k_1 rac{lambda}{NA}
]

其中：

- (R)：可分辨的特征尺寸近似值；
- (k_1)：工艺因子，受光刻胶、掩模、照明和计算光刻等影响；
- (lambda)：曝光光源波长；
- (NA)：投影光学系统数值孔径。

EUV 使用 13.5 nm 波长光源。High-NA EUV 通过提高数值孔径进一步改善成像能力。**光源波长、光刻分辨率、工艺节点名称和晶体管实际尺寸不是同一个概念。**

EUV 系统还需要高功率光源、多层反射镜、真空环境、精密晶圆台和复杂量测控制。ASML 公开资料介绍了锡滴等离子体光源、反射式光学系统和真空光路。[ASML：EUV lithography systems](https://www.asml.com/en/products/euv-lithography-systems)

### 3.4 EDA 与 IP：把架构变成可制造版图

典型数字芯片设计流程：

1. **架构与规格**：定义功能、性能、功耗、面积、接口和可靠性目标。
2. **RTL 设计**：使用 Verilog/SystemVerilog 描述时序逻辑和组合逻辑。
3. **功能验证**：仿真、形式验证、覆盖率和断言检查。
4. **逻辑综合**：把 RTL 映射为标准单元门级网表。
5. **物理设计**：Floorplan、Placement、Clock Tree Synthesis、Routing。
6. **Sign-off**：静态时序分析、功耗完整性、信号完整性、DRC/LVS 等。
7. **Tape-out**：交付 GDSII/OASIS 等版图数据给晶圆厂。

EDA 不是单一软件，而是一套相互衔接的设计、验证、综合、物理实现和签核工具链。Synopsys、Cadence、Siemens EDA 是重要供应商。Arm 等公司还提供处理器架构和可复用 IP。

---

## 4. 第三层：芯片设计——从计算需求到微架构

芯片设计的起点不是“选择多少 TOPS”，而是明确目标工作负载、数据类型、存储层级、并行方式、功耗和系统接口。

### 4.1 主要芯片类型

| 类型 | 核心定位 | AI 系统中的角色 |
|---|---|---|
| CPU | 通用控制和低延迟复杂逻辑 | 主机调度、数据准备、服务控制 |
| GPU | 大规模数据并行 | 训练和推理主计算 |
| NPU / AI ASIC | 针对神经网络工作负载优化 | 专用矩阵计算或特定算子 |
| FPGA | 可重构逻辑 | 网络、协议、特定加速和原型 |
| DRAM / HBM | 易失性高速存储 | 权重、激活、KV Cache |
| NAND Flash | 非易失性存储 | 模型文件、数据集、检查点和冷数据 |
| NIC / DPU | 网络与数据路径卸载 | 集群通信、存储和基础设施卸载 |

这些类别不完全属于同一维度：CPU/GPU/NPU 是计算处理器，DRAM/NAND 是存储器，NIC/DPU 是数据通信与基础设施处理器。

### 4.2 GPU 微架构关键模块

| 模块 | 职责 | 对 AI 的影响 |
|---|---|---|
| SM / Compute Unit | 组织线程、执行指令 | 并行执行能力 |
| CUDA Core / ALU | 通用算术和逻辑运算 | 标量/向量运算 |
| Tensor Core / Matrix Engine | 矩阵乘加 | GEMM、Attention、FFN |
| Register File | 线程私有高速状态 | Occupancy、寄存器压力 |
| Shared Memory / LDS | 片上显式共享存储 | 数据复用、算子分块 |
| L1 / L2 Cache | 缓存访问数据 | 减少 HBM 流量和延迟 |
| Memory Controller | 管理显存请求 | 访存并发和调度 |
| HBM PHY / Interface | 连接堆叠内存 | 显存带宽与功耗 |
| Die-to-die / Fabric | 芯粒间或 GPU 间互联 | 扩展计算与数据交换 |
| PCIe / CXL | 主机和设备连接 | CPU-GPU、设备与内存扩展 |

### 4.3 AI 芯片设计的六个关键维度

**计算数据类型与数值格式**

- FP32、TF32、BF16、FP16、FP8、FP4、INT8、INT4 等。
- 需要同时考虑吞吐、动态范围、舍入误差、累加精度和算子支持。
- 标称低精度峰值不等于端到端模型吞吐；量化格式、scale 粒度、累加路径和 kernel 实现都影响有效性能。

**矩阵计算阵列**

- 数据流（dataflow）、矩阵 tile 尺寸、累加器精度和流水线深度。
- Tensor Core 等矩阵单元提高规则矩阵运算吞吐，但不自动加速所有算子。

**存储层次**

- Register → Shared Memory → L1/L2 → HBM → Host DRAM → SSD。
- 不同层级在容量、带宽、延迟和能耗上差异巨大。
- 数据复用与访存布局通常与计算单元利用率同样重要。

**片上与片间互联**

- NoC、crossbar、mesh、die-to-die link、SerDes。
- 设计关注带宽、延迟、拓扑、拥塞、功耗和可扩展性。

**Chiplet 与异构集成**

- 将大芯片拆成多个芯粒，分别采用适合的工艺或 IP，再通过封装互联。
- 好处可能包括更好的良率、复用和扩展性；代价包括芯粒间延迟、功耗、封装复杂度和验证成本。

**功耗与热设计**

- 动态功耗近似与电容、频率和电压平方相关；漏电、供电网络和温度也会影响功耗。
- 需要在性能、能效、供电完整性、散热和可靠性之间折中。

---

## 5. 第四层：晶圆制造、先进封装与测试

设计文件交付后，芯片才进入物理制造。先进芯片并不是一次曝光完成，而是经过多轮薄膜、光刻、刻蚀、注入、清洗和量测，逐层形成晶体管和互联结构。

### 5.1 前道晶圆制造（Front-End）

| 工艺 | 作用 | 典型关注点 |
|---|---|---|
| 氧化 / 表面处理 | 形成或处理介质层 | 界面质量、厚度 |
| 薄膜沉积 | 形成导电、介电和半导体薄膜 | 均匀性、台阶覆盖、缺陷 |
| 光刻 | 定义图形 | CD、Overlay、光刻胶形貌 |
| 刻蚀 | 将图形转移到材料层 | 选择比、各向异性、损伤 |
| 离子注入 / 掺杂 | 控制器件电学性质 | 剂量、深度、活化 |
| 热处理 | 修复晶格损伤、激活掺杂等 | 热预算、扩散 |
| CMP | 平坦化表面 | 平坦度、残留和划伤 |
| 清洗 / 检测 | 去除污染并监控工艺 | 颗粒、缺陷密度、良率 |

这些步骤以不同顺序重复多次，构成多层器件和互联。ASML 对芯片制造流程的公开说明涵盖沉积、光刻、显影、刻蚀、量测、离子注入和重复构建等环节。[ASML：How microchips are made](https://www.asml.com/en/technology/all-about-microchips/how-microchips-are-made)

### 5.2 晶体管结构演进

| 结构 | 核心特征 | 主要意义 |
|---|---|---|
| Planar MOSFET | 栅极位于沟道一侧 | 传统平面器件 |
| FinFET | 栅极从多个方向控制鳍形沟道 | 改善静电控制 |
| GAA / Nanosheet | 栅极环绕沟道 | 进一步增强栅控能力 |

工艺节点名称不能直接当作某个晶体管尺寸；不同厂商、不同代际的节点命名并非完全可比。性能还取决于晶体管结构、标准单元、金属互联、设计规则和工艺库。

### 5.3 后道：晶圆测试、切割与封装

- Wafer Sort：晶圆级电性测试，筛出已知良品 die。
- Dicing：把晶圆切割成单颗 die。
- Die Attach / Bonding：固定芯片并建立电气连接。
- Encapsulation / Underfill：机械保护和结构支撑。
- Final Test：成品功能、电性和性能测试。
- Burn-in / Reliability Test：按产品要求开展老化与可靠性验证。

**良率（Yield）**是制造成本和供货能力的重要变量，但需要区分晶圆工艺良率、单颗 die 良率、封装良率和最终测试良率。不同口径不能混用。

### 5.4 先进封装：AI 芯片系统性能的一部分

| 技术 | 主要机制 | 价值与代价 |
|---|---|---|
| 2.5D / Interposer | 逻辑 die 与 HBM 并排，通过中介层互联 | 高带宽、短互联；封装面积和成本高 |
| CoWoS | 台积电的先进封装平台，支持逻辑与 HBM 等异构集成 | 适合 HPC/AI；产能、尺寸、良率和成本是约束 |
| 3D Stacking | die 垂直堆叠 | 缩短互联；热管理和测试更复杂 |
| TSV | 通过硅通孔建立垂直连接 | 支持堆叠互联 |
| Hybrid Bonding | 细间距直接键合 | 更高互联密度；工艺和良率要求高 |
| Chiplet | 多芯粒集成 | 模块化和工艺组合灵活；需要 die-to-die 标准和验证 |

TSMC 将 CoWoS 列为其 3DFabric 先进封装技术之一，定位于高性能计算和异构集成，并持续扩展中介层尺寸以支持更多 HBM 与计算芯片。[TSMC 3DFabric / CoWoS](https://www.tsmc.com/schinese/dedicatedFoundry/technology/platform_HPC_tech_WLSI)

### 5.5 HBM 为什么成为 AI 关键部件

HBM 是通过垂直堆叠 DRAM die，并借助 TSV 等结构实现高带宽访问的存储技术。它与 GPU 通过先进封装中的高密度互联连接。

HBM 关键指标：

- 容量：影响可驻留权重、激活和 KV Cache 的规模。
- 带宽：影响数据从显存供给计算单元的速度。
- 功耗与热：影响 GPU 封装内的功率预算。
- 堆栈数量、接口宽度和速率：共同决定总带宽。
- 良率、封装产能和供应：影响系统交付能力。

**工程含义**：HBM 不是 GPU 外部的普通配件，而是 AI 加速器体系结构和先进封装共同设计的一部分。

---

## 6. 第五层：计算卡、服务器与数据中心

一颗 GPU 芯片需要与 HBM、供电、PCB、散热和高速接口集成，才能成为可部署的计算卡或加速模块。多张卡进一步组成服务器和集群。

### 6.1 加速卡的主要组成

| 组件 | 功能 | 关键指标 |
|---|---|---|
| GPU / AI ASIC | 执行矩阵和其他计算 | 各精度吞吐、利用率、功耗 |
| HBM | 高带宽本地存储 | 容量、带宽、能效 |
| PCB / Substrate | 电气和机械连接 | 层数、走线密度、信号完整性 |
| VRM / Power Stage | 电源转换和供电 | 电流能力、效率、瞬态响应 |
| 散热器 / 冷板 | 热量导出 | 热阻、流量、压降、温差 |
| PCIe / 专用互联 | 设备连接 | 带宽、延迟、协议 |
| 固件 / 驱动 | 初始化和设备管理 | 稳定性、兼容性、错误恢复 |

### 6.2 单卡性能不能只看峰值算力

对一个 kernel，可用简化 Roofline 模型理解计算与访存约束：

[
P leq min(P_{mathrm{peak}}, BW_{mathrm{mem}}	imes AI)
]

其中：

- (P)：可达到的计算性能；
- (P_{mathrm{peak}})：对应数据类型和执行条件下的峰值算力；
- (BW_{mathrm{mem}})：可用内存带宽；
- (AI)：算术强度（每读取一个字节对应的运算量）。

当算术强度低时，性能容易受内存带宽限制；算术强度高时，才更可能受计算吞吐限制。真实性能还受 occupancy、指令效率、同步、数据布局和 kernel launch 等影响。

### 6.3 从单卡到单机多卡

节点内通信技术包括：

- PCIe：主机与加速器、设备之间的通用互联。
- NVLink / NVSwitch：NVIDIA GPU 系统中的高带宽互联方案。
- 其他厂商专用互联：取决于芯片和服务器平台。
- CPU-DRAM、GPU-HBM 与设备 DMA：共同组成数据搬运路径。

多卡扩展效率取决于并行策略和通信模式。8 张卡并不天然等于单卡性能的 8 倍。

### 6.4 从服务器到集群

| 层级 | 典型技术 | 主要瓶颈 |
|---|---|---|
| 节点内 GPU 互联 | NVLink、PCIe、NVSwitch | 拓扑、链路带宽、同步 |
| 节点间网络 | InfiniBand、RoCE、Ethernet | 带宽、时延、拥塞、丢包和拥塞控制 |
| 集群存储 | NVMe SSD、并行文件系统、对象存储 | 吞吐、IOPS、元数据、检查点写入 |
| 集群调度 | Kubernetes、Slurm、资源管理器 | 拓扑感知、故障恢复、碎片化 |
| 观测运维 | 指标、日志、trace、健康检查 | 故障定位、容量管理、SLO |

训练集群和推理集群的优化目标不同：训练更重视大规模同步计算、网络通信和 checkpoint；在线推理更重视 TTFT、TPOT、吞吐、尾延迟、缓存复用和服务稳定性。

### 6.5 数据中心基础设施

AI 数据中心还必须解决电力、供电冗余、散热、网络布线、机柜空间和运维问题。

关键约束包括：

- 供电容量、PUE、UPS 和备用电源。
- 风冷、液冷、冷板、CDU 和冷却水系统。
- 机柜功率密度、配电和线缆管理。
- 网络拓扑、光模块和链路可维护性。
- 设备利用率、故障域和服务可用性。

**产业判断**：当 GPU 单卡性能快速提升时，电力、散热、网络、HBM 和先进封装产能可能成为新的扩张约束。

---

## 7. 第六层：大模型——架构、训练与推理

大模型把数据和算法映射到前述计算系统。模型能力不只由参数量决定，还受数据质量、训练方法、架构、上下文长度、推理策略和工具使用影响。

### 7.1 Transformer 基础架构

Transformer 以 Attention 为核心，最初由论文 *Attention Is All You Need* 提出。[Google Research：Attention Is All You Need](https://research.google/pubs/attention-is-all-you-need/)

典型 Decoder-only 模型的数据路径：

1. Tokenizer 把文本转换为 Token ID。
2. Embedding 将 Token ID 映射为向量。
3. 多层 Transformer Block 执行 Attention、MLP/FFN 和归一化。
4. LM Head 将隐藏状态映射为词表 logits。
5. Sampling 根据 logits 选择下一个 Token。

核心模块：

| 模块 | 作用 | 关键技术 |
|---|---|---|
| Tokenizer | 文本与 Token ID 转换 | BPE、SentencePiece、词表设计 |
| Embedding | 离散 Token 转向量 | 维度、词表规模 |
| Attention | 建立 Token 依赖 | MHA、GQA、MQA、MLA、稀疏注意力 |
| FFN / MLP | 特征变换 | Dense FFN、SwiGLU |
| MoE | 稀疏激活专家 | Router、Expert、Load Balance |
| Position Encoding | 注入位置信息 | RoPE、其他位置编码 |
| Normalization | 稳定数值和训练 | LayerNorm、RMSNorm |
| LM Head | 输出 Token 分布 | Linear、Softmax、Sampling |

### 7.2 架构演进与硬件映射

**Attention：MHA → GQA/MQA → MLA 与稀疏 Attention**

- MHA：每个 Query Head 有独立 Key/Value Head，表达能力强，但 KV 存储开销较大。
- GQA：多个 Query Head 共享一组 KV Head，在表达能力和 KV 成本间折中。
- MQA：多个 Query Head 共享一个 KV Head，进一步减少 KV。
- MLA：通过潜在表示压缩 KV 状态，改变缓存与计算的数据路径。
- 稀疏 Attention：只计算部分 Token 关系，减少长上下文计算，但索引、稀疏访问和调度可能引入额外成本。

**Dense → MoE**

MoE 通过 Router 为 Token 选择部分专家，降低每个 Token 的激活计算量，但引入专家负载均衡、All-to-All 通信、路由抖动和专家并行调度问题。

**长上下文**

上下文长度增加会提升 Attention 计算量和 KV Cache 容量需求。具体增长关系取决于 Attention 类型、KV Head 数量、层数、dtype、缓存布局和稀疏策略，不能只用“上下文长度翻倍”推断所有资源都翻倍。

### 7.3 模型训练

典型训练循环：

1. 数据清洗、去重、过滤、混合和 Tokenization。
2. 前向传播计算预测与 Loss。
3. 反向传播计算梯度。
4. Optimizer 更新权重。
5. 重复训练并进行评测、checkpoint 和稳定性监控。

训练并行技术：

| 并行方式 | 切分维度 | 典型用途 / 成本 |
|---|---|---|
| DP | Batch / 样本 | 易扩展；需要梯度同步 |
| FSDP / ZeRO | 参数、梯度、优化器状态 | 降低单卡状态占用；引入通信 |
| TP | 张量维度 | 单层跨卡计算；通信频繁 |
| PP | 模型层 | 分阶段执行；有 pipeline bubble |
| EP | MoE 专家 | 分布专家；常需 All-to-All |
| CP | 序列 / 上下文 | 长序列切分；需要跨分片通信或状态交换 |

训练并行与推理并行的目标和通信模式并不完全相同，同一个缩写在不同框架中也可能有不同实现细节。

### 7.4 推理：Prefill 与 Decode

在线生成通常可以分为两个阶段：

**Prefill**

- 对输入 Prompt 做批量前向计算。
- 计算输入 Token 的 Attention 和模型状态。
- 生成供后续 Decode 使用的 KV Cache。
- 长输入下通常有较高计算量，实际瓶颈取决于模型、Batch、并行和算子实现。

**Decode**

- 逐步生成后续 Token。
- 每一步读取历史 KV Cache 并计算新 Token。
- 小 Batch 下常受 HBM 访问、访存延迟、kernel launch 和调度影响；高并发下也可能转向计算或通信瓶颈。

### 7.5 推理系统关键技术

| 技术 | 主要问题 | 核心机制 |
|---|---|---|
| Continuous Batching | 请求长度和到达时间不同 | 动态重组 batch |
| Paged KV Cache | KV 内存碎片和动态分配 | 分页管理 KV block |
| Prefix Cache | 重复 Prompt 计算 | 复用公共前缀状态 |
| KV Quantization | KV 容量与带宽压力 | 低精度缓存及 scale 管理 |
| FlashAttention | Attention 中间矩阵读写 | 分块计算、减少 HBM 往返 |
| Speculative Decoding | 自回归逐 Token 延迟 | Draft/Verify 并行验证 |
| TP / PP / EP / CP | 单卡容量和算力不足 | 模型或序列分布式切分 |
| PD Disaggregation | Prefill 与 Decode 资源特征不同 | 两阶段分离部署和 KV 传输 |
| Cache-aware Scheduling | 请求与缓存局部性 | 根据前缀命中和资源状态调度 |
| Kernel Fusion | launch 和中间张量开销 | 合并算子与数据路径 |

### 7.6 推理性能指标

| 指标 | 定义 / 关注点 | 用户体验含义 |
|---|---|---|
| TTFT | Time To First Token | 首字等待时间 |
| TPOT | Time Per Output Token | 输出过程中的单 Token 时间 |
| ITL | Inter-Token Latency | 相邻 Token 间隔 |
| Output TPS | 输出 Token 吞吐 | 生成速度 |
| Request Throughput | 单位时间完成请求数 | 服务承载能力 |
| Total Token Throughput | 输入与输出 Token 总处理速率 | 集群总处理能力 |
| P95 / P99 Latency | 尾延迟 | 慢请求体验 |
| KV Cache Utilization | KV 容量使用情况 | 缓存资源效率 |
| Goodput | 满足 SLO 的有效吞吐 | 可用服务产能 |

任何性能对比都必须明确模型版本、精度、输入输出长度、并发、请求分布、缓存冷热状态、并行策略、软件版本和统计口径。峰值 FLOPS、理论带宽或单次压测不能直接替代端到端服务吞吐。

### 7.7 推理软件栈

| 层次 | 代表技术 | 职责 |
|---|---|---|
| 设备驱动 / Runtime | CUDA、ROCm、CANN、厂商运行时 | 设备管理、内存、执行 |
| 通信库 | NCCL、RCCL、厂商集合通信库 | AllReduce、AllGather、All-to-All |
| 编译与 Kernel | Triton、编译器、手写 CUDA/设备 Kernel | 算子实现和代码生成 |
| 算子库 | GEMM、Attention、Norm、MoE Kernel | 核心计算 |
| 推理引擎 | SGLang、vLLM、TensorRT-LLM 等 | 调度、缓存、批处理、模型执行 |
| 服务层 | API Gateway、模型路由、监控 | 鉴权、限流、灰度和服务管理 |

不同硬件平台的软件成熟度、算子覆盖、编译器、通信库和调试工具可能造成显著差异。评估国产或非 CUDA 平台时，必须验证参数是否真正生效、算子是否走到目标 kernel，以及 fallback 是否发生。

---

## 8. 第七层：终端应用与商业价值

模型能力通过 API、应用服务和设备进入真实业务。终端不是简单的“最后一层 UI”，它会反向决定模型选型、推理负载和硬件部署策略。

### 8.1 主要应用形态

| 应用 | 典型链路 | 关键技术 |
|---|---|---|
| AI 助手 | 输入 → 模型 → 流式输出 | 对话管理、工具调用、上下文管理 |
| RAG 知识问答 | 检索 → 重排 → 生成 | Embedding、向量检索、Reranker |
| Coding Agent | 规划 → 读写代码 → 执行测试 → 复核 | 工具调用、沙箱、代码索引 |
| 通用 Agent | 规划 → 工具执行 → 观察 → 再规划 | 状态机、记忆、权限和恢复 |
| 多模态应用 | 图像/音频/视频 → 模型 → 输出 | VLM、ASR、TTS、视频理解 |
| 自动驾驶 | 感知 → 预测 → 规划 → 控制 | 多模态感知、实时系统、安全验证 |
| 机器人 | 感知 → 任务规划 → 动作执行 | VLA、控制、具身数据 |
| 企业应用 | 企业数据 → 权限过滤 → 模型服务 | 数据治理、审计、权限隔离 |

### 8.2 一次模型请求的完整路径

```text
用户 / 终端
   │ 文本、图像、音频、文件
   ▼
API Gateway / 鉴权 / 限流
   ▼
应用编排层
   ├── Prompt / Context 管理
   ├── RAG / Search
   ├── Agent / Tool Calling
   └── Safety / Policy
   ▼
模型路由与推理调度
   ├── 模型选择 / 负载均衡
   ├── Prefix Cache / Queue
   └── Prefill / Decode 调度
   ▼
GPU 集群
   ├── Prefill
   ├── KV Cache
   └── Decode
   ▼
后处理 / 工具执行 / 结果校验
   ▼
流式返回终端
```

Agent 任务可能多次调用模型和外部工具，所以单个用户任务的成本不能只按一次模型请求计算。应用层还需考虑工具成功率、重试、上下文膨胀、缓存复用和人工审核。

### 8.3 终端形态影响推理架构

- **云端集中式推理**：适合大模型和高算力需求，受网络延迟、数据隐私和服务成本约束。
- **边缘 / 端侧推理**：降低网络依赖和数据外传，但受内存、功耗、散热和模型规模限制。
- **云边协同**：小模型在端侧处理低延迟任务，复杂任务转云端。
- **专用设备**：汽车、机器人、工业设备需要确定性时延、故障安全和长期供货支持。

---

## 9. 全链路关键接口与瓶颈迁移

理解产业链最有价值的方式，是看相邻层之间传递什么，以及接口不匹配会造成什么问题。

| 上游 → 下游 | 交付物 / 接口 | 典型失配或瓶颈 |
|---|---|---|
| 原材料 → 半导体材料 | 纯度、晶体质量、化学品规格 | 杂质、批次波动、供应风险 |
| 材料/设备 → 晶圆制造 | 工艺窗口、设备能力、材料一致性 | 缺陷、设备 uptime、工艺漂移 |
| EDA/IP → 晶圆厂 | GDSII/OASIS、工艺设计套件 PDK | 设计规则、时序/功耗签核不收敛 |
| 晶圆制造 → 封装测试 | Wafer、die、良率和电性数据 | die 缺陷、翘曲、封装良率 |
| GPU die + HBM → 封装器件 | 微凸点/混合键合、TSV、中介层 | 带宽、热、封装面积和良率 |
| 封装器件 → 加速卡 | BGA/基板、PCB、电源和散热 | 信号完整性、供电瞬态、热阻 |
| 加速卡 → 服务器 | PCIe/专用互联、固件和驱动 | 拓扑、兼容性、链路降速 |
| 服务器 → 集群 | RDMA 网络、存储、调度和监控 | 拥塞、通信开销、故障域 |
| 集群 → 模型运行时 | Kernel、Runtime、通信库 | 算子缺失、fallback、利用率低 |
| 模型 → 推理服务 | Token、KV、调度和 API | TTFT、TPOT、缓存、尾延迟 |
| 服务 → 应用 | API、SLO、权限、计费 | 可靠性、成本、隐私与产品体验 |

### 9.1 瓶颈会随负载改变

同一计算卡可能在不同场景呈现不同瓶颈：

- 大 Batch GEMM：更可能受矩阵计算吞吐或 HBM 带宽限制。
- Batch=1 Decode：可能受权重/KV 读取、访存延迟和调度开销限制。
- 长上下文 Prefill：可能受 Attention 计算、临时内存和并行通信影响。
- MoE 大规模分布式推理：可能受专家负载不均、All-to-All 和网络拥塞影响。
- PD 分离：可能受 KV 传输带宽、网络拓扑、缓存布局和调度策略影响。
- 多节点训练：可能受集合通信、同步和 checkpoint I/O 影响。

因此，不能从某个单项硬件参数直接推断端到端吞吐比例。

### 9.2 从硬件峰值到有效 Token 产能

可以把有效推理能力抽象为：

[
	ext{Effective Throughput}
= f(	ext{Compute},	ext{HBM},	ext{Interconnect},	ext{Kernel},	ext{Scheduler},	ext{Model},	ext{Workload})
]

这不是一个可直接代入的物理公式，而是提醒：有效吞吐是多因素共同决定的系统指标。任何一项的提升，都可能因为另一项成为瓶颈而无法转化为同比例收益。

---

## 10. 产业竞争格局：谁控制关键环节

| 环节 | 全球代表企业（非完整名单） | 竞争核心 |
|---|---|---|
| 硅晶圆 | Shin-Etsu、SUMCO、GlobalWafers、Siltronic | 高纯材料、晶体与量产一致性 |
| 光刻设备 | ASML、Nikon、Canon | 光学、光源、精密运动和套刻 |
| 沉积 / 刻蚀 | Applied Materials、Lam Research、Tokyo Electron、ASM | 工艺窗口、设备性能和良率 |
| 检测量测 | KLA、Hitachi High-Tech | 缺陷检测、量测精度和数据闭环 |
| EDA | Synopsys、Cadence、Siemens EDA | 工具覆盖、算法和设计生态 |
| GPU / AI 芯片 | NVIDIA、AMD、Broadcom、Google、各类区域厂商 | 架构、软件生态、算力和系统能力 |
| 晶圆代工 | TSMC、Samsung、Intel Foundry、GlobalFoundries | 制程、良率、产能和客户生态 |
| HBM / DRAM | SK hynix、Samsung、Micron | 堆叠、带宽、容量、良率和供货 |
| 先进封装 / OSAT | TSMC、ASE、Amkor、JCET | 高密度互联、封装良率和产能 |
| 服务器 / 系统 | NVIDIA、Dell、HPE、Supermicro、ODM 厂商 | 系统集成、供电散热、交付和运维 |
| 云与模型服务 | AWS、Microsoft、Google、Oracle、模型厂商 | 算力规模、模型能力、服务和成本 |

该表用于识别产业角色，不是市场份额排名。各公司业务范围、产品代际和市场口径不同，不能把表格中的企业直接作营收或技术能力排序。

---

## 11. 面向大模型推理工程师的学习优先级

若目标是理解和优化大模型推理系统，建议按“深入掌握—系统理解—产业认知”分层。

### 11.1 深入掌握：直接影响推理性能

1. GPU 微架构：SM、Tensor Core、Register、Shared Memory、L2、HBM。
2. 内存系统：带宽、延迟、访问粒度、缓存、NUMA 和数据布局。
3. 互联：PCIe、NVLink、NVSwitch、RDMA、RoCE、InfiniBand。
4. 模型架构：Attention、MLA、MoE、稀疏注意力、量化。
5. 分布式并行：TP、PP、EP、CP、集合通信和计算通信重叠。
6. 推理运行时：SGLang、vLLM、调度器、KV Cache、PD 分离。
7. Kernel：GEMM、Attention、MoE、量化、融合和性能分析。

### 11.2 系统理解：知道性能约束从哪里来

- 制程和晶体管结构对密度、功耗和频率的影响。
- HBM 堆叠、封装和容量带宽关系。
- GPU 芯粒互联与服务器拓扑。
- 供电、散热、功率限制和频率降档。
- 编译器、驱动、固件和设备运行时的职责边界。

### 11.3 产业认知：理解供应链与技术演进

- 半导体材料和关键设备的供应关系。
- Fabless、Foundry、IDM、OSAT 的商业模式。
- HBM、先进封装和光刻设备的产能约束。
- 数据中心电力、散热和网络的扩张约束。
- 模型服务的 Token 成本、利用率、SLO 和商业化。

---

## 12. 结论

从原材料到大模型，AI 算力产业链可以归纳为三个相互耦合的系统：

1. **制造系统**：材料、设备、EDA、晶圆制造、封装测试，决定芯片能否以目标成本和良率制造出来。
2. **计算系统**：GPU、HBM、互联、服务器、数据中心和运行时，决定芯片能力能否转化为稳定的集群算力。
3. **智能系统**：模型架构、训练、推理、Agent 和终端应用，决定算力能否转化为有效 Token、产品能力和商业价值。

未来 AI 算力竞争不会只由单卡峰值 FLOPS 决定。HBM 与先进封装、芯片间互联、软件生态、数据中心能源效率，以及模型对硬件的适配能力，都会共同影响单位成本下的有效智能产出。

对推理优化而言，最重要的分析原则是：**沿着真实数据路径定位瓶颈，而不是沿着厂商宣传参数推断性能。** 从 Token 请求向下追踪到调度、Kernel、通信、HBM，再向上追踪模型结构和负载，才能解释一套算力系统的真实效率。

---

## References

1. OECD, *Mapping the Semiconductor Value Chain* (2025): https://www.oecd.org/content/dam/oecd/en/publications/reports/2025/06/mapping-the-semiconductor-value-chain_5ba52971/4154cdbf-en.pdf
2. Semiconductor Industry Association, *Introduction to Semiconductors*: https://www.semiconductors.org/dza4ep7j490hywp8tfdm6ryfbvse/
3. ASML, *How microchips are made*: https://www.asml.com/en/technology/all-about-microchips/how-microchips-are-made
4. ASML, *EUV lithography systems*: https://www.asml.com/en/products/euv-lithography-systems
5. TSMC, *3DFabric / HPC Platform / CoWoS*: https://www.tsmc.com/schinese/dedicatedFoundry/technology/platform_HPC_tech_WLSI
6. Google Research, Vaswani et al., *Attention Is All You Need* (2017): https://research.google/pubs/attention-is-all-you-need/
7. OECD, *Understanding the semiconductor value chain*: https://www.oecd.org/en/publications/promoting-the-development-of-the-semiconductor-ecosystem-in-viet-nam_f2037017-en/full-report/understanding-the-semiconductor-value-chain_89834fa9.html

## Evidence and scope notes

- 本文是产业链技术综述，不是市场份额报告，也不对各厂商的最新产品规格作完整横向排名。
- 企业名单用于说明典型产业角色，未穷举，也不代表份额排序。
- 公式和性能模型用于解释机制；未提供未经测量的性能数字。
- 工艺节点、芯片架构、封装技术和软件栈快速演进，涉及具体产品选型时应以对应厂商最新数据手册、技术报告和版本化文档为准。
- 对不同厂商的算力峰值、显存带宽和推理吞吐做比较时，必须统一精度、算子、Batch、输入输出长度、并发、并行配置和统计口径。
