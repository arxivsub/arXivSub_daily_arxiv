# arXiv Daily Summary

![Last Commit](https://img.shields.io/github/last-commit/arxivsub/arXivSub_daily_arxiv?label=Updated)
![Arxiv](https://img.shields.io/badge/arXiv-Papers-B31B1B.svg)
![Python](https://img.shields.io/badge/Powered%20By-Python-3776AB?logo=python&logoColor=white)
![Views](https://komarev.com/ghpvc/?username=arxivsub&repo=arXivSub_daily_arxiv&label=Views&color=brightgreen&style=flat)
![License](https://img.shields.io/badge/license-MIT-green)

> 最后更新时间: 2026-12-09 | 今日论文总数: 923

> 更多内容请访问 [arXivSub](https://arxivsub.comfyai.app/)

---

## 1. EventPilot: Event Cameras for Dynamic Driving Reasoning and Planning

**arXiv ID:** 2612.13599 | [PDF](https://arxiv.org/pdf/2612.13599v1)

**作者:** Dongyue Lu `[一作]` (National University of Singapore), Wei Tsang Ooi `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Video` `Time Series` `Sequential` `Multimodality` `Benchmark`

提出了一套大规模基准（1.76M问答对）用于驾驶场景的动态推理与规划，并设计了一种将事件流直接注入视觉令牌的模型； 创新点在于：①完全基于物理与几何真相的答案生成，消除帧偏见；②双尺度事件融合——局部事件注入与全局时间令牌，实现在单阶段训练下的事件与视觉特征的无缝对齐；③在多种照明与失真条件下对事件价值的系统评估； 主要技术包括：事件到时间步直方图编码、预训练的可回归视觉变换器、门控局部事件注入、全局时间令牌、低秩适配器的单阶段微调； 使用了六个真实事件数据集（DSEC、M3ED、PEOD、EvTTC、DDD20、CoSEC）以及两个模拟事件的驾驶数据集（nuScenes、Argoverse 2）； 与通用VLM、驾驶VLM以及现有事件VLM进行对比。实验显示该模型在清晰、降质及真实不良环境下的平均准确率比最强通用VLM高约15分、比最强事件VLM高超过20分；在规划任务中，事件版模型在无车道信息下的L2误差显著降低，尤其在降质条件下提升约30%； 局限性：①模型仍需依赖高质量的几何与物理标签；②在极端遮挡或事件噪声极高的场景下性能下降；③对事件传感器的硬件要求较高，实际部署时需考虑功耗与实时性。

---

## 2. StripeAttn: Continuous Temporal Stripes for Training-Free Sparse Attention in Joint Audio-Video Generation

**arXiv ID:** 2612.12344 | [PDF](https://arxiv.org/pdf/2612.12344v1)

**作者:** Qirui Chen `[一作]` (Hong Kong University of Science and Technology), Jun Zhang `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Sound` `Generation` `Computational Efficiency` `Transformer` `Diffusion model` `Retrieval-Augmented Generation` `Video` `Audio` `Text` `Multimodality`

提出一种训练无关的稀疏注意力机制StripeAttn，用于加速多模态（音视频）扩散生成； 创新点在于：①连续时间条纹（continuous temporal stripes）仅保留视频自身行的跨帧注意力，②多模态路由（multimodal routing）利用文本、音频查询动态检索语义对齐的视频块补全空间上下文，③零拷贝Paged FlashAttention‑3直接访问散列键值实现理论稀疏到实际时钟加速； 采用稀疏注意力、局部窗口、条纹注意力、跨模态路由、Paged FlashAttention‑3等技术； 在MiniMax‑H3模型的训练数据上，评估使用JavisBench‑mini与VBench两大基准数据集； 与Dense H3、Sparse VideoGen、SVG2、Radial Attention、EasyCache、VDN‑H3等方法对比，StripeAttn在JavisBench‑mini实现1.767×的端到端速度提升，KVD/FAD/ FVD等指标均优于基线，VBench总分从80.74%提升至82.21%； 局限性：仅对视频词元进行稀疏化，仍需维持全连接的跨模态注意；路由刷新频率与预算对质量与速度存在权衡；尚未结合FFN量化或缓存等进一步优化，适用范围受限于单流扩散Transformer架构。

---

## 3. flowlint: Auditing network intrusion detection datasets from the feature table alone

**arXiv ID:** 2612.12931 | [PDF](https://arxiv.org/pdf/2612.12931v1)

**作者:** Pekka Pietikäinen `[一作]` `[通讯]` (University of Oulu), Pekka Pietikäinen (University of Oulu)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Tabular` `Benchmark`

开发并评估了 flowlint linting 工具，能够仅凭 CSV 表格识别网络流量数据集所用提取器族、已知提取器故障及文件后处理痕迹，并对这些故障产生的行是否随标签变化进行检测。 创新点在于：① 仅从特征表即可推断提取器版本与配置；② 通过一套 SQL 查询实现对提取器缺陷的自动化检测；③ 将 Level‑1（文件层面）与 Level‑2（行级别与标签关联）结合，揭示数据集与攻击标签之间的潜在偏倚；④ 发布完整的 synthetic 评测集与开源实现，促进后续工具的可复现性。 技术手段包括：DuckDB 执行 SQL 检查、Python 脚本对行级标记、对多版本 CICFlowMeter、Zeek、NetFlowMeter、nfstream 等提取器的统一容器化构建与基准；利用 synthetic 流量注入、抓包重提取和正则化比较实现精确验证。 使用的数据集涵盖：CIC-IDS2017、CSE-CIC-IDS2018、CIC-DDoS2019、InSDN、CIPMAIDS2023-1/2、CRCDDoS2022、TRUSTLab、LSPR23/24、MAWI、USB-IDS-1 以及通过 BCCC-CIC-IDS2018 重提取得到的 NTLFlowLyzer 数据。 比较方法为：在相同流量下分别运行多种提取器，统计每种提取器的流定义差异、缺失流量、故障行计数；对 synthetic 试验（44 个案例）全部 100% 正确；在 CIC-IDS2017 上，flowlint 对 730,112 行拆分误差仅 0.02%；重提取 BCCC‑CIC-IDS2017 能逐行复现所有行（含故障）。性能方面，Zeek 速度最快，flowlint 仅以几秒完成检测；修复版提取器运行时显著减少内存与 CPU 使用。 局限性：① 仅凭 CSV 只能推断部分缺陷，无法区分捕获层错误与提取器错误；② Level‑2 标记对标签的依赖需原始抓包验证，受限于数据集规模和多样性；③ 目前的检查列表针对 CICFlowMeter 族，未覆盖其他如 NetFlow/IPFIX、Argus 等新型导出格式；④ 对攻击模式非连接型的流（如 ARP 嗓音、分片洪水）缺乏专门的特征与检测。

---

## 4. FacetMoE: Rethinking MoE Training for Fine-Grained Experts

**arXiv ID:** 2612.12992 | [PDF](https://arxiv.org/pdf/2612.12992v1)

**作者:** Ximeng Liu `[一作]` (Independent Researcher), Chengru Song `[通讯]` (Independent Researcher)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Mixture of Experts` `Large Language Model` `Text`

提出了一套针对细粒度 Mixture‑of‑Experts（MoE）架构的训练系统，优化了通信、路由与专家计算的协同执行。 创新点在于将 token dispatch 与路由解耦，利用硬件辅助 AllGather/ReduceScatter 使通信与计算重叠；通过窗口累积和 FP32 合并加速高精度路由；以及在 MXFP8 专家计算中采用核融合、共享 FP8 表示和 on‑chip 激活重放，显著降低内存流量与临时存储。 采用硬件支持的 AllGather/ReduceScatter、Tensor Core 的窗口累积与 FP32 合并、MXFP8 核融合、共享 FP8 表示以及芯片激活重放等技术。 在从头训练 FG‑OLMoE（8 张 GPU）和 120B Nemotron 3 Super（64 张 GPU）的预训练任务上，使用约 1.05 B 令牌级别的数据集进行评估。 与 Megatron‑Core 的 BF16 All‑to‑All 以及 MXFP8 HybridEP 进行对比，MoE 层实现 2.50× 加速，整体训练吞吐率提升 2.00×，在 1.05 B 令牌训练上比 MXFP8 HybridEP 快 1.38×，峰值设备内存降低 22–54%，验证损失保持相近。 局限性包括对细粒度 MoE 的专门优化，依赖特定硬件（Tensor Cores、AllGather/ReduceScatter），在更大规模或不同架构上可能需要进一步调优；高精度路由在专家数极大时仍是潜在瓶颈。

---

## 5. MOCA: Multi-Object Clustering and Assembly with Rectified Point Flow

**arXiv ID:** 2612.13582 | [PDF](https://arxiv.org/pdf/2612.13582v1)

**作者:** Nicolas Dickenmann `[一作]` (ETH Zurich), Iro Armeni `[通讯]` (Stanford University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Rectified Flow` `Auto Encoder` `Flow-based Model` `Point Cloud` `Benchmark`

提出了一种无锚点、一次性完成碎片分组与三维拼装的统一模型； 创新点在于将分组与拼装联合建模，使用物理稳定姿态作为目标，令模型可在无锚点、未知物体数的场景下直接输出碎片的分组与姿态； 核心技术包括冻结的ShapeVAE编码器生成面积密度的查询对齐tokens，Transformer-based点流（rectified point flow）联合多头结构监督（接触、邻接、同对象头），以及anchor-free的稳定休眠姿态损失； 使用了新构建的MOCA基准，整合了Breaking Bad Everyday、Toys4K、Google Scanned Objects和OmniObject3D四个数据集，形成多尺度、含多物体（最多10个）碎片集合； 与单目标组装器RPF、TORA以及两阶段分组+组装基线（FPFH/3DPGS + TORA）比较，MOCA在六物体集合上达88.2%碎片正确率、0.92 ARI、85.4% JPA，单目标下90.4%，显著优于传统方法； 局限包括对10+物体大规模集合的分组性能下降、对真实骨折碎片的迁移性能有限、以及对缺失或冗余碎片的鲁棒性仍有提升空间。

---

## 6. The Nature of Optimization in Deep Learning

**arXiv ID:** 2612.12284 | [PDF](https://arxiv.org/pdf/2612.12284v1)

**作者:** Yiheng Zhang `[一作]` (University of Macau), Leong Hou U `[通讯]`

**关键词:** `Machine Learning` `Optimization` `Transformer` `Large Language Model` `Text`

提出了 YHO 以及无 SVD 的 Fast YHO 优化器，通过最大化“签名底层”保护各特征方向的下降，改进了在梯度仍大但损失停滞的训练阶段的下降速度。 创新点在于构造了一个共享的下降参考（Z_YH）来衡量每个输出轴的保护力度，并证明其最大化器 YHO 能在保持步长不变的前提下，既保持梯度对齐的即时下降，又在特征空间中实现更强的探索，从而在“平坦”区间内先行移动、后续实现更快的损失下降；Fast YHO 进一步提供了可在大模型上高效实现的无 SVD 版本。 主要技术包括：梯度对齐与探索的量化框架、签名下降参考 Z_YH、Sylvester 方程求解 YHO、SVD-free 近似实现 Fast YHO、输入矩阵度量、以及通过冻结隐藏方向来评估持续下降。 使用了人工合成的“山谷”和“线性链”模型进行理论验证；在大规模实验中使用 OpenWebText 100K 语料；在 1.34B Qwen2、64‑层 TinyGPT、3.98B decoder（4B）等模型上评估。 与 Muon、Adam、Normalized SGD 等传统优化器在相同步长预算下进行对比。Fast YHO 在 Qwen2 的七个检测到的 plateau 上将最后 500 步的损失平均降低 5–7%；在 4B decoder 训练中，Fast YHO 在第 2,216 步后每 500 步领先一次，最终在 17,098 步时交叉熵为 3.79 低于 Muon 的 4.03；总体上，Fast YHO 在后期训练阶段显著提升了收敛速度和最终表现。 局限性包括：早期更新阶段的交叉熵略高，需在 ϵ 等超参数上进行调优；实验主要集中在语言模型与线性网络，对其他任务或更小模型的通用性尚未验证；实现过程中仍需对输入度量和矩阵逆平方根进行高效求解，可能对算力和实现复杂度提出挑战。

---

## 7. WearAct: Streaming, High-Quality and Interactive Video Virtual Try-On

**arXiv ID:** 2612.13700 | [PDF](https://arxiv.org/pdf/2612.13700v1)

**作者:** Mengting Chen `[一作]` (Alibaba Group), Bo Zheng `[通讯]` (Alibaba Group)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Reinforcement Learning` `Vision Language Model` `Image` `Video` `Benchmark`

提出 WearAct，能够实时、高清、交互式地将目标服装流式编辑到用户视频中，并能根据用户动作动态响应服装结构。 融合多任务训练、WearAlign 对齐、事件引导的流式强化学习，以及通过交互数据构造实现服装对用户动作的即时响应。 基于 Wan2.2‑5B 流匹配扩散变换器，双向到因果的少步采样，使用 DMD 与 RL 对齐，结合 VLM、SAM 等工具做数据过滤与评估。 构建 67K 交互式视频对，4.9M 图像试穿对与 840K 原生视频试穿对，创建 WearAct‑Bench 三子集（通用、长时域、交互）作为评测基准。 与 JoyAI‑Video‑Edit、MiniMax H3 以及 XMax‑X2.1、Decart Lucy VTON3.6、Vidu S2‑Editing 等系统对比，WearAct 在 WearAct‑Bench 的总分、交互得分、VFID 指标均居前，实时延迟仅 537 ms，帧率 22 fps，表现优于现有公开与商业模型。 对极端复杂服装结构、非标准姿态或极长视频仍可能出现残留原始服装痕迹；交互数据构造依赖离线编辑且规模有限，导致在罕见动作场景的泛化仍有待提升。

---

## 8. PosterSentry: A Lightweight Multimodal Classifier for Detecting Scientific Posters in Open Repositories

**arXiv ID:** 2612.13588 | [PDF](https://arxiv.org/pdf/2612.13588v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Digital Libraries`

---

## 9. Posterior-Geometric Primal-Dual Diffusion for Inverse Problems

**arXiv ID:** 2612.13119 | [PDF](https://arxiv.org/pdf/2612.13119v1)

**作者:** Huanzhe Wei `[一作]`, George Webber `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Diffusion model` `Image`

提出一种后验几何原双优化扩散框架PG-Diff，用于解决线性和非线性逆问题。 创新点在于用扩散去噪后验协方差对测量一致性梯度做预调，形成后验几何方向的梯度更新，并结合双变量反馈，显著减少局部伪影并保持图像结构。 采用预训练扩散模型、Tweedie公式、高阶Tweedie恒等式、矩阵无关的协方差-梯度乘积（Jacobian‑Vector Product）以及原双优化算法。 使用公开的FFHQ和ImageNet数据集进行随机填补、运动模糊、非线性模糊及HDR重建四种逆问题的实验。 与DPS、DAPS、DDiff和TMPD等基线方法对比，PG‑Diff在PSNR、SSIM和LPIPS指标上普遍优于其它方法，且在非线性任务中提升最为显著，但计算速度比DDiff慢约2.5倍。 局限性包括额外的Jacobian‑Vector Product导致计算开销增加；对非可微前向算子支持有限；在极端噪声或高非线性场景下仍可能出现残留伪影。

---

## 10. Learning Expert Rating Distributions for Parkinson's Disease Motor Assessment

**arXiv ID:** 2612.12501 | [PDF](https://arxiv.org/pdf/2612.12501v1)

**作者:** Isha Chakraborty `[一作]` (Rice University), Ashutosh Sabharwal `[通讯]` (Rice University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Convolutional Neural Network` `Video` `Biomedical Data`

研究了多位专家在帕金森病运动评分中的差异，并提出一种能够从视频中预测专家评分分布的临床信息感知神经网络。 创新点在于首次系统评估专家一致性与任务复杂度的关系，提出分布感知的多评审损失函数，并通过临床指导的运动特征实现对专家评分分布的精确建模。 采用双分支CNN-MLP结构结合累积分布层、分布感知损失、RTMPose姿态估计以及LIME解释等技术。 使用了48名PD患者在单中心采集的1,248段视频（每段视频3位专家评分，共3,744评分）的内部数据集，并在两个独立的Finger Tapping数据集上进行外部验证。 与CNN、MLP、Majority Vote、随机森林等基线以及零样本Qwen-3-VL模型比较，模型在Within-One、Disagreement-Aware Accuracy、RPS、ES-MAE等指标上显著优于基线，并在外部验证数据集上保持高准确率。 局限性包括样本来自单中心、仅覆盖视觉评估任务（未涵盖僵硬、言语、静止震颤等）、姿态估计缺乏深度信息，以及未深入探究专家差异的根本机制。

---

## 11. RAPID: Route-Conditioned Diffusion for Controllable Motion Generation

**arXiv ID:** 2612.12293 | [PDF](https://arxiv.org/pdf/2612.12293v1)

**作者:** Wenxing Lan `[一作]` (Southern University of Science and Technology), Xin Yao `[通讯]` (Lingnan University)

**关键词:** `Robotics` `Autonomous Driving` `Generation` `Diffusion model` `Score-based Model` `Time Series` `Sequential`

提出了一种基于扩散模型的路由条件化框架 RAPID，用于生成符合道路拓扑且可细粒度控制的多车未来轨迹。 创新点包括：① 将轨迹表示为增量 Frenet 隐空间，直接将扩散空间与道路几何对齐；② 通过轻量级运动原型构造路由相关的高斯先验，实现有限步高效采样；③ 采用注意力联合去噪器同时利用场景、历史轨迹和路由信息，捕获车辆间交互并实现无梯度引导的细粒度路由控制。 核心技术：扩散模型、增量 Frenet 表示、路由信息引导的高斯先验、注意力融合的联合去噪器、DDIM 决策采样。 使用的公开数据集：Argoverse 2 与 Waymo Open Motion Dataset (WOMD)。 与 OptTrajDiff、VBD、CMG‑DMC 以及 SMART 进行对比；在 Argoverse 2 与 WOMD 上，RAPID 在 kinematic realism、off‑road 率（↓）、road compliance 率（↑）上均优于所有基线；在可控生成中，控制成功率（CSR）达到 99.8%、生成延迟仅 1.4 s；跨数据集零样本迁移性能也表现出色。 局限性：依赖高质量、可平滑的路由提取，无法直接处理无路网或严重损坏地图的场景；路由选择误差会影响位移误差；先验方差权衡导致多样性与精确度的折衷；未显式约束车辆动力学，部分生成轨迹仍存在加速度/曲率超限问题；目前仅关注车辆，未覆盖行人或自行车等异构主体。

---

## 12. Poisson-Kernel Attention Initialization for Sparse MoE Pretraining

**arXiv ID:** 2612.12933 | [PDF](https://arxiv.org/pdf/2612.12933v1)

**作者:** Jiang Wu `[一作]` (Independent Researcher), Jeff Lei Liang `[通讯]` (Oracle)

**关键词:** `Machine Learning` `Optimization` `Transformer` `Mixture of Experts` `Text`

提出一种无超参数的 Poisson‑Kernel Attention 初始化，解决稀疏 MoE 预训练中浅层专家停止更新的问题 创新点在于用 Poisson 核构造多尺度预旋转查询/键偏置，并对输出投影做方差保持，使步骤零即可提供局部到全局的上下文 主要技术包括 bias‑free Rotary Position Embedding、Poisson‑Kernel 初始化、方差匹配的输出投影缩放以及标准 AdamW 优化 在 FineWeb‑Edu 语料库上进行 5B 参数稀疏 MoE 的预训练 与基线、ShortConv、LLAL、PosChannel 等对比，Poisson Init 在 20k 步时验证损失比基线低 0.086 nats，使用 39% 更少的标记，激活所有 31 个注意力和专家层，显著减少停滞参数比例 仅在 AdamW、RoPE、MLA 架构下验证，未测试其他优化器（如 Muon）或非旋转位置编码，缺乏对这些场景的泛化评估

---

## 13. Evidence-State-Guided LLM Agent for Planetary Gear Fault Diagnosis

**arXiv ID:** 2612.13230 | [PDF](https://arxiv.org/pdf/2612.13230v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 14. MatterProbe: Directed Greybox Fuzzing of Vendor-Specific Firmware Logic

**arXiv ID:** 2612.12917 | [PDF](https://arxiv.org/pdf/2612.12917v1)

**作者:** Igor Mogou `[一作]` (École Polytechnique), Val{é}ria Loscri `[通讯]`

**关键词:** `Cryptography and Security` `Anomaly Detection` `Graph Neural Network` `Graph`

研发了一套针对Matter固件的自动化框架，用于定位并针对性模糊测试供应商自定义逻辑。 将供应商代码定位视为OOD检测问题，利用语义导向图嵌入分离 SDK/RTOS 与自定义函数；结合完整系统重托管+同步快照，提供针对性灰盒模糊；同时实现内存/堆/栈安全 oracle。 使用 OOD 检测（SOG+GNN）、Renode 重托管、AFLGo 定向灰盒模糊、TLV 结构化变异、同步快照、加密消息预处理、基本块覆盖反馈、内存/堆/栈 oracle。 采用 36 个生产 Matter 固件（ESP32-C6、ESP32-H2、nRF52840、nRF5340）以及对应 SDK/RTOS 示例；评估集包含 13 个应用（8 ESP、5 nRF，2 Matter、11 非 Matter）；训练集为全部 In-Distribution SDK 代码。 与传统黑盒或 SDK 级测试对比，OOD 检测 AUROC 最高 0.967，FPR@95% 0.140；重托管成功率 100%，快照恢复速度提升 16–39×；模糊覆盖平均 87.6%，共发现 9 个内存漏洞，漏洞利用潜力高。 需要针对每款芯片/板级定制扩展；OOD 对 SDK 版本漂移敏感；仅覆盖 ESP/Nordic 两大 SoC；重托管仍需人工编写 peripheral/board 适配；模糊过程耗时大，需高性能服务器。

---

## 15. AnyTool-Agent: API-Guided Tool Use for Data-Scarce Ecosystems via Execution-Grounded Policy Optimization

**arXiv ID:** 2612.12533 | [PDF](https://arxiv.org/pdf/2612.12533v1)

**作者:** Haowen Gao `[一作]` (Institute of Computing Technology, Chinese Academy of Sciences), Xueqi Cheng `[通讯]` (Institute of Computing Technology, Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Text`

通过两阶段框架AnyTool-Agent，先利用API规范和沙箱执行合成针对目标API组合的任务，并在此基础上用执行归因的动作级评分和乘法优势重加权对策略进行强化学习，以实现工具使用代理在新API生态中的快速适应。 创新点在于：①引入API引导的组合式合成方法，显著提升API覆盖率并生成高质量SFT与RL参考轨迹；②提出Execution-Grounded Policy Optimization（EGPO），通过执行反馈实现动作级信用分配，并用乘法优势重加权避免传统GRPO的均匀分配问题。 技术上使用了API-Guided Compositional Synthesis、执行归因动作评分、稀缺性加权、乘法优势重加权、基于GRPO的RL框架，并与DAPO、GSPO、GiGPO、SALT等方法进行对比。 使用的主要数据集为AppWorld和BFCL多轮任务，利用公开API规范和可执行沙箱进行任务合成与验证，生成合成任务、SFT示例及RL参考轨迹。 与随机探索、APIGen-MT以及多种RL基线对比，AnyTool-Agent在AppWorld上的avg@4从基线约51%提升至55%（或更高），在BFCL提升约7-8个百分点；EGPO相较于vanilla GRPO平均提升2.5-7.4个百分点，并优于DAPO、GSPO、GiGPO、SALT等方法。 局限性包括：依赖可执行沙箱和完整API规范，合成任务受指令生成可行性的限制；执行归因对未包含在参考轨迹中的有效操作缺乏奖励；在更大规模或更复杂任务上的可扩展性和计算成本仍需进一步验证。

---

## 16. Execution-Verified Multiagent Pipelines for Natural Language Visualization Code Generation

**arXiv ID:** 2612.13330 | [PDF](https://arxiv.org/pdf/2612.13330v1)

**作者:** Arian Yavari `[一作]` (University of Laval), Jiayi Hong `[通讯]` (University of Laval)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Tabular` `Image` `Benchmark`

提出一种多智能体的 NL2Vis 框架，核心通过四道有序的 Harness gates（截断、传输、结构、执行）与可靠性循环，确保只有在代码成功执行并产生可视化图表后才交付代码；框架可自动修复失败并在必要时退回到最小验证 scaffold； 1）将执行验证作为交付契约；2）使用多智能体分工与显式合同化的流水线；3）四道 Harness gates 与可靠性循环的组合；4）Typed failure codes 供后续修复；5）对比最小编码代理的基准验证； 大语言模型（如 Codestral、Claude），多智能体编排（Orchestrator、WorkerCoder、Synthesizer），代码生成 harness，执行与验证循环，Python/Plotly 代码生成，图表检查与重试策略； VisEval benchmark（单表实例，包含多种图表类型）以及 unpaired Vega 数据集（包含表格、TopoJSON、GeoJSON 等多种文件格式），用于无配对和配对实验； 采用对照实验：框架与 Pi 仅共享模型、输入、沙盒、图像拦截与交付检查；评估指标包括非交付率、有效率、合法性、布局、首次交付率、执行次数、Token 成本；实验结果显示框架在 VisEval 上首次交付率更高、非交付率更低、执行次数更少、Token 成本更低；合法性两系统持平，但仍有约 40% 的图表在执行后不合法； 1）执行验证不保证图表满足用户请求（缺失渲染图检查）；2）仅处理单表实例，未覆盖多表查询；3）仅在 Python 环境下评估，JS 输出未充分检验；4）缺少人工评估与可读性判断；5）实验多在单模型（Codestral）上，跨模型比较有限；6）某些失败（如数据错误、图表类型不匹配）由规划阶段导致，难以完全自动修复。

---

## 17. RecScale: Stack Less, Loop More for Parameter-Efficient Scaling in Sequential Recommendation

**arXiv ID:** 2612.12107 | [PDF](https://arxiv.org/pdf/2612.12107v1)

**作者:** Yuqing Liu `[一作]` (University of Illinois Chicago), Philip S. Yu `[通讯]` (University of Illinois Chicago)

**关键词:** `Information Retrieval` `Recommendation System` `Computational Efficiency` `Representation Learning` `Transformer` `Sequential`

提出RecScale框架，通过递归参数共享与深度专属低秩适配器，改进序列推荐器的参数规模与性能； 将计算深度与独立参数化解耦，使用递归共享与层级循环策略，并通过LoRA在不同深度引入低秩专属调整，实现参数压缩与性能恢复； 递归参数共享、LoRA低秩适配器、model-loop与layer-loop循环策略、从零训练的采样softmax目标、HSTU与Mamba‑2编码器； 四个Amazon电商数据集：Books、Electronics、Movies & TV、CDs & Vinyl； 与相同有效深度的全独立层堆叠基线对比，使用NDCG@10和HR@10评估；递归共享可将编码器参数压缩约87.5%并仅损失3–4%的性能，加入LoRA后NDCG@10下降≤1%甚至出现轻微提升，整体参数减少≥57%； 结果受基准模型和数据集差异影响，需在不同场景调节块数/适配器秩，未在更大规模或预训练场景下验证，循环策略与适配器配置仍依赖经验选择。

---

## 18. Partial backpropagation for efficient neural network training and adaptation

**arXiv ID:** 2612.11777 | [PDF](https://arxiv.org/pdf/2612.11777v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 19. SkyAudio-V1: Full-Scene Audio Understanding, Generation, and Editing

**arXiv ID:** 2612.11830 | [PDF](https://arxiv.org/pdf/2612.11830v1)

**作者:** Guibin Chen `[一作]`, Yahui Zhou `[通讯]`

**关键词:** `Sound` `Generation` `Recognition` `Transformer` `Flow-based Model` `Large Language Model` `Supervised Fine-Tuning` `Audio` `Benchmark`

提出并实现了SkyAudio‑V1，一个统一的全场景音频理解、生成与编辑模型，能够处理语音、音乐、音效及其混合场景； 在分词器设计上首次结合任务感知的连续音频分词、语义监督与无监督流匹配；在模型架构上采用Transfusion‑MoT将语言与音频通路融合；并公开了覆盖70+编辑任务的SkyAudio‑EditBench基准； 核心技术包括Transformer Resampling Blocks的连续分词器、Qwen3‑8B语义解码器、EMA‑稳定的无监督流匹配训练、Transfusion‑MoT多任务混合Transformer、以及多阶段预训练+微调的训练策略； 使用约五百万小时多域音频数据，涵盖独立语音、音乐、音效及复杂混合场景，并构建了多任务标签（转写、说话人属性、事件识别、音乐分析、问答、描述等）和编辑任务数据（信号变换、实体/属性/内容/结构编辑、音乐Stem与歌词编辑等）； 通过在公开基准（AIR‑Bench, MMSU, MMAU‑Pro, FLEURS, LibriSpeech, KeSpeech, MuChoMusic, MUSE, URO‑Bench, VoiceBench, Seed‑TTS, CV3‑Eval, AudioCaps, MusicCaps, MMAG, MMAE等）与多款闭源/开源模型对比，SkyAudio‑V1在语音合成平均误差0.56%实现最佳，编辑多项指标领先，音乐与环境音生成也表现稳健； 局限性包括在部分语音识别与语音编辑指标上仍落后专用模型；在极其复杂的多源混合场景语义理解与编辑精度仍有提升空间；模型规模大，推理延迟和算力/能耗指标未公开，需要进一步优化。

---

## 20. Global Convergence of Weakly Reversible Deficiency Zero Mass Action Systems

**arXiv ID:** 2612.13307 | [PDF](https://arxiv.org/pdf/2612.13307v1)

**作者:** Jiangtao Liu `[一作]` (Jiangxi Agricultural University), Pengtao Huang `[通讯]` (Xiamen University)

**关键词:** `Logic in Computer Science`

在 Lean 4 环境中完成了弱可逆缺陷零质量作用动力学网络的完整形式化证明，给出了唯一正平衡、全局存在、收敛性和相对类的渐近稳定性。 创新点在于构建了两套已存在 Lean 库（crnt-lean 与 Shah–Guo）之间的桥接，将缺陷零定理与全局吸引子定理结合起来，实现了前所未有的完整机器检验，并将证明结构化为四个可追踪的步骤。 使用了 Lean 4 证明助手、Mathlib 线性代数与图论工具、Perron–Frobenius 论证、Horn–Jackson 熵函数以及已有的稳定性与持久性定理。 无实验数据集；所有结论均源自纯数学推理与已验证的 Lean 库（OpenAI、BitMiracle、Shah–Guo）。 与以往的手工证明和先前的形式化工作（如 CRNT、Shah–Guo）进行对比，整个证明通过 GitHub CI 自动构建并检查，未出现任何 `sorry`，仅依赖 Lean 核心的三个公理，保证了严格的机器可验证性。 局限性包括：仅适用于质量作用常数正且弱可逆缺陷零网络；不涵盖非弱可逆或详细平衡网络；依赖尚未公开审稿的持久性定理；未给出数值模拟或实验验证，且仅讨论定理证明。

---

## 21. STP: A Parameter-level Sharing CFD Surrogate Model for Steady and Transient Tasks

**arXiv ID:** 2612.11738 | [PDF](https://arxiv.org/pdf/2612.11738v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 22. Explain First, Abstain Less: How Reasoning RL Bypasses Format-Bound Abstention

**arXiv ID:** 2612.13306 | [PDF](https://arxiv.org/pdf/2612.13306v1)

**作者:** Yilin Huang `[一作]` `[通讯]` (Tsinghua University), Yilin Huang (Tsinghua University)

**关键词:** `Computation and Language` `Transformer` `Reinforcement Learning` `Text`

本文研究在多阶段后训练中，推理强化学习（RL）如何通过改变回答格式导致已学习的“拒绝/不知”行为被绕过，导致事实问答的净分数大幅下降。 创新点在于区分“被遗忘”与“被绕过”两种行为退化方式，并证明恢复原始回答格式即可恢复大部分失去的拒绝行为；同时提出通过训练初始阶段即使用最终回答格式或保持原格式的修复方案。 采用了强化学习（GRPO）进行多阶段后训练，结合LoRA低秩适配器、预填回答框或前缀干预、模型插值以及惩罚项等技术。 使用了Qwen3-1.7B/4B/8B系列模型，在TriviaQA、NQ-Open、PopQA和Countdown/Math等数据集上进行实验。 与原始模型（仅拒绝训练）比较，RL后模型在推理准确率提升（如Countdown从54%到80-82%），但在已拒绝问题上的净分数下降了近200-300分；恢复原始格式后可恢复61-99%的净分数。 局限性包括仅在Qwen3和LoRA设置下实验，未评估全量微调或其他模型族；格式转变的程度受随机种子和调度影响；且模型在事实问答上的正确率仍有限，导致拒绝被绕过时错误率高。

---

## 23. This Person Does Not Exist: Synthetic-Subject Augmentation for Cross-Subject EEG Decoding

**arXiv ID:** 2612.12179 | [PDF](https://arxiv.org/pdf/2612.12179v1)

**作者:** Philippe Forest `[一作]` (IMT Atlantique), Javen Shi `[通讯]` (University of Adelaide)

**关键词:** `Artificial Intelligence` `Retrieval` `Data Synthesis` `Representation Learning` `Transformer` `Contrastive Learning` `Time Series` `Biomedical Data`

在 EEG‑to‑image 检索任务中，分析 ATM 解码器如何利用受试者平均 ERP 作为身份索引，并提出 SESAME 通过合成受试者平均 ERP 进行数据增强以提升跨受试者泛化； 首次将机理解释与激活补丁相结合，揭示 ATM 的自注意力将平均 ERP 转化为空间滤波，并广播至大量专属 Feed‑Forward 门；随后设计 SESAME 用随机效应模型合成更多平均 ERP，显著降低对训练受试者特定门的依赖； 使用激活补丁、机理解释、随机效应生成平均 ERP、对齐多头（five heads）、SubjectMix 数据混合、头部旋转（scalp rotations）、概念级损失等多项技术； 在 THINGS‑EEG2 数据集上进行十折留一受试者检索评估； 在 200‑way 留一受试者检索（LOSO）中，SESAME 达到 54.0% 的 Top‑1 与 83.5% 的 Top‑5，超过公开的最佳 inductive 方法（36.6%） 17 分，且在每个留出的受试者上均优于对手； 实验仅覆盖 5 Hz 快速流、单一 10 受试者数据集、仅对 ATM 进行机理分析，未考察其他解码器；对新受试者的非线性处理机制尚未完整阐释，随机效应模型对更大受试者群的扩展性待验证；

---

## 24. Breaking Google Wallet For Fun and Profit

**arXiv ID:** 2612.12742 | [PDF](https://arxiv.org/pdf/2612.12742v1)

**作者:** Mohamed Sabt `[一作]` (University of Rennes, French National Center for Scientific Research, Institut de Recherche en Informatique et Systèmes d'Automatique), Etienne Nedja{ï} `[通讯]`

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Tabular`

分析并利用Google Wallet的DEK保护弱点，成功恢复DEK并解密所有钱包资产，演示了乘车卡余额提升的hack-and-go攻击 首次系统揭示Google Wallet在DEK生命周期中的多重安全缺陷，并提出一种实用的端到端攻击方法 采用逆向工程、密码学分析与密钥恢复技术，结合Android系统内部加密机制 使用2025年Google Wallet在200多万用户设备上收集的真实钱包数据进行实验 与传统安全评估方法相比，该攻击在几秒钟内完成，未触发现有防御机制，展示了显著的攻击效率 仅在攻击者拥有设备管理员权限且针对同一设备的场景有效，无法直接扩展到远程或多设备攻击

---

## 25. Multimodal Visual Interaction for an Assistive Pan-Tilt Shower Control

**arXiv ID:** 2612.12365 | [PDF](https://arxiv.org/pdf/2612.12365v1)

**作者:** Zhiyu Ren `[一作]` (University of Illinois Urbana-Champaign), Girish Krishnan `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Robotics` `Classification` `Robotic Intelligence` `Convolutional Neural Network` `Image`

开发了一个基于视觉的辅助淋浴原型，实现手势控制的两轴平移倾斜喷头，并通过面部表情识别实现自动安全停靠。 首次将连续手势控制与并行面部表情监测结合，采用优先级机制：检测到“停”表情时即时覆盖手势指令并将喷头转向侧向，避免喷雾，提升安全性。 使用 MediaPipe 手部追踪、ResNet18 表情分类、两轴伺服驱动的平移倾斜机制、动态死区与平滑滤波、角度映射算法以及基于空间运动学的位移预测。 采用 Karolinska Directed Emotional Faces (KDEF) 数据集（70 名受试者共 980 张正面图像），划分为训练/验证/测试集用于表情识别。 在 30 次手势命令中，运动学模型与 RealSense 深度摄像测量的喷头标记位移误差为 MAE 10.24 mm、RMSE 12.65 mm；表情分类准确率 94.16%，所有映射请求精确率 100%，图像到请求的平均延迟 6.88 ms。 局限性包括仅在静态手势和预设表情映射下表现良好，缺乏对不同姿态、动态背景的适应；缺乏老年人真实使用评估；误判表情可能导致误停或未停；系统未实现软体机械臂柔顺性。

---

## 26. Not Every Workflow Helps: Discover, Verify, and Assemble Workflows for Agentic RAG

**arXiv ID:** 2612.11788 | [PDF](https://arxiv.org/pdf/2612.11788v1)

**作者:** Hua Ye `[一作]` (Zhejiang University), Jun Xiao `[通讯]` (Zhejiang University)

**关键词:** `Information Retrieval` `Retrieval` `Retrieval-Augmented Generation` `Agentic AI` `Text`

提出REMedy-RAG框架，通过从历史轨迹中提取工作流、对比验证其增益并依据证据状态路由来实现高效的检索增强生成 识别工作流重用的三大失败模式（Workflow Reversal、Noise Amplification Loop、Success Mismatch），并通过证据条件化验证和置信下界（LCB）保证仅在有正增益时才采用工作流 采用检索增强生成（RAG）+ 匹配实验/对照实验、证据状态特征（SNR、Cov、Con、Conf）、决策树分区、下界置信度校验、可冻结执行器及可迁移工作流映射等技术 在5个通用 QA 基准（NQ、TriviaQA、HotpotQA、2WikiMultiHopQA、MuSiQue）以及2个迁移域（OTT‑QA、MedHop）和 BrowseComp‑Plus 进行评估 与固定 RAG、提示式代理 RAG 以及训练后的 CW‑GRPO 在相同预算下对比，REMedy‑RAG 在冻结执行器上实现 50.8 macro F1，超越所有基线；在迁移域提升 5+ F1，且通过验证将离线适配成本降低 80% 需要在执行器或域发生显著变化时重新认证；对历史轨迹质量与量的依赖；对极端噪声或缺失信息的处理仍有限，且复杂多步操作的覆盖面有待提升

---

## 27. FactorRoute: Cost-Aware Conformal Routing of Large Language Models

**arXiv ID:** 2612.12473 | [PDF](https://arxiv.org/pdf/2612.12473v1)

**作者:** Yijia Li `[一作]` (Shanghai University of International Business and Economics), Peng Zhao `[通讯]` (Jiangsu Normal University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

提出了一个基于因子Copula的成本感知符合校准路由器，用于在多模型LLM系统中在满足风险约束的前提下最小化推理成本。 创新点包括：①仅用m个参数的因子Copula捕获查询特定的高阶依赖；②引入Lagrangian深度规则在不同查询下平衡成本与风险；③通过符合校准在依赖模型不准确时仍保证风险控制。 使用技术包括因子Copula建模、惰性EM拟合、增广风险损失、Lagrangian深度规则、符合校准以及理论证明与实验验证。 使用的数据集包括RouterEval问答集、GPT-4等11模型价格记录以及MMLU、ARC-Challenge、HellaSwag、Winogrande、MBPP等标准基准。 与独立模型、计数政策、CopRoute、成本加权CopRoute等基线在α∈{0.02,0.05,0.10}下配对Wilcoxon检验，结果显示在多数任务/池/α组合下成本平均降低30–60%，在14/15对中成本更低，风险与基线相当。 局限性在于一阶因子Copula可能无法完全捕捉所有高阶相关；需要分离训练/校准样本；在极低风险阈值下仍需较大模型池；不同任务的泛化能力需进一步验证。

---

## 28. D-Mapper: A Diffusion-based Framework for Aligning Assignment and Optimization Spaces in Integer Program Solution Generation

**arXiv ID:** 2612.12469 | [PDF](https://arxiv.org/pdf/2612.12469v1)

**作者:** Shuhan Du `[一作]` (Tsinghua University), Wenhui Fan `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Optimization` `Graph Neural Network` `Diffusion model` `Graph` `Benchmark`

提出 D-Mapper 框架，利用离散扩散模型结合 mapper 模块在整数规划（IP）中生成高质量完整或部分解，并可进一步由求解器完成优化； 创新点在于把优化指导直接注入离散扩散采样，并通过 mapper 在空间（掩码去噪）与时间（自适应跳步）两方面动态调控，实现在赋值空间与优化空间的对齐；此外 mapper 还能作为通用模块为其他模型选取可靠变量； 采用离散扩散概率模型（D3PM）、图神经网络编码、梯度导向的优化指导、掩码去噪、适应性跳步调度、二进制变量损坏概率预测等技术； 使用四大 IP 基准集：集覆盖（SC）、最大独立集（IS）、组合拍卖（CA）、容量受限设施选址（CF），每个基准训练 10k、验证 1k、测试 1k，另加 1k 大规模迁移集； 与 Neural Diving（ND）、Predict‑and‑Search（PS）、IP‑DDIM 三个学习基线及 Gurobi 启发式求解器比较；D‑Mapper 在完整解生成时平均最优性缺口下降 38%（最高 75%），部分解生成时缺口低于 1.3%；在大多数基准上与 Gurobi 启发式竞争或优于；推理时间约 1.12 秒； 局限性：仍需外部求解器完成部分解，训练依赖昂贵的离线标签；对极大规模实例的性能尚有限；未探索无监督或半监督学习方法。

---

## 29. When "Agreed" Is Not Agreement: Semantic Option Value in LLM-Agent Negotiation

**arXiv ID:** 2612.12333 | [PDF](https://arxiv.org/pdf/2612.12333v1)

**作者:** Akash Bonagiri `[一作]` (University of California), Houman Homayoun `[通讯]` (University of California)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Text`

研究了语言模型在协商中选择宽泛条款的行为，评估其在不同支付对齐、解释权和信息时机下的语义选项价值（SOV）。 提出将条款解释集合与信息价值理论相结合的SOV‑Neg框架，并设计了支付匹配的因子实验来检验条款选择对经济价值的影响。 使用大型语言模型（GPT‑5.6、Claude、Gemini、DeepSeek）进行自对话实验，结合结构化提议、接受、澄清等协议，并计算SOV。 构建了100个由10个行业（云计算、房地产、数据许可等）组成的合成双边博弈数据集，每个游戏包含两种状态、两种执行结果和条款集。 通过10,000次基础游戏集 Bootstrap 对三维因子（支付匹配×解释权×信息时机）进行 DDD 估计，得到 +10.5 百分点的宽泛条款同意效应，模型间表现差异显著。 局限在于合成场景、有限状态和结果、仅四种LLM、低温配置，且未验证真实法律文本或跨语言、长时限协商。

---

## 30. Tight Round-Trip Loss Bounds for Metric and Asymmetric TSP with Heatmap Predictions

**arXiv ID:** 2612.13583 | [PDF](https://arxiv.org/pdf/2612.13583v1)

**作者:** Hong Li `[一作]` `[通讯]` (Yunnan University), Hong Li (Yunnan University)

**关键词:** `Data Structures and Algorithms` `Optimization`

提出一种多项式时间的解码器，证明其巡回成本不超过任意参考巡回的成本加上热图的回程平方损失； 创新在于使用回程平方损失度量热图误差并证明常数1是最优，同时将该结果推广到非对称度量并给出匹配的下界； 主要技术包括环覆盖+最小生成树的构造、凸优化求解概率分布、极小极大游戏理论、以及平方损失与概率一致性的正则化； 论文以理论分析为主，未给出具体数据集实验，引用了 ICML 2026 的相关实验作为参考； 与先前基于绝对误差的 2× 保障相比，提供了 1× 的严格保证，并通过下界证明该常数不可进一步降低； 局限在于仅对满足三角不等式的度量（对称与非对称）有效，对实际机器学习模型的训练和搜索启发式的实用性仍需进一步验证。

---

## 31. Syllable-based Tokenization Improves Robustness for Atypical Speech

**arXiv ID:** 2612.12935 | [PDF](https://arxiv.org/pdf/2612.12935v1)

**作者:** Christopher Witzl `[一作]` (Technische Hochschule Nürnberg Georg Simon Ohm), Korbinian Riedhammer `[通讯]` (Technische Hochschule Nürnberg Georg Simon Ohm)

**关键词:** `Computation and Language` `Recognition` `Transformer` `Contrastive Learning` `Audio` `Sequential`

本文研究了在不同规模的 wav2vec 2.0 CTC 模型中，使用基于音节的子词分词器与传统字节对分词器对识别性能的影响； 创新点在于揭示分词粒度与模型容量之间的双重解离：在 300M 参数下粒度对性能影响不大，而在 1B 参数时细粒度的音节分词显著提升鲁棒性； 采用了自监督学习的 wav2vec 2.0 编码器、CTC 解码器、字节对（BPE）与基于音节的分词器、以及词元/词比（TPW）预测指标； 使用了德语读音数据集 Common Voice 与 Spoken Wikipedia 进行微调，评估六个临床/非典型语音语料库（如 PARLO、Park、OSCC 等）和对话语料 Verbmobil； 通过与字节对基准、其他预训练模型（xlsr‑53‑german、mms‑1b‑all、whisper‑small）比较，发现 1B 模型中音节分词在大多数异常语料中平均 WER 下降 6–10 个点，尤其在运动性语音上提升最显著； 限制包括仅评估两种模型规模、仅针对德语 CTC 体系、分词器设计维度混合导致难以单独归因、以及未探索更大或更小模型规模间的连续性。

---

## 32. Weight Space Reasoning: Reading and Writing Weights of Computer Vision Models

**arXiv ID:** 2612.13259 | [PDF](https://arxiv.org/pdf/2612.13259v1)

**作者:** Moritz Grävinghoff `[一作]` (University of St.Gallen), Damian Borth `[通讯]` (University of St.Gallen)

**关键词:** `Computer Vision and Pattern Recognition` `Hyperparameter Search` `Convolutional Neural Network` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Image` `Tabular`

本研究提出了重量空间推理（WSR）方法，利用冻结的通用大型语言模型（LLM）通过自然语言任务描述和网络权重的紧凑表示，直接推断网络性能、超参数、训练数据，或生成新的网络权重； 创新点在于不需要针对每个新任务训练专门的模型，而是通过提示和少量示例，让预训练LLM在权重空间内完成推理与生成，从而实现零训练、零参数更新的权重空间推理； 核心技术包括基于上下文学习（ICL）的链式推理提示、权重统计量和自编码器学习的模型嵌入作为紧凑输入，以及对Qwen、Claude Fable、GPT‑6 Astra等前沿LLM的应用； 实验数据集涵盖CIFAR‑10上的CNN模型库、TinyImageNet上的ResNet18库、WeightCLIP的六个不同数据集的ResNet、以及MNIST的2,464参数CNN用于生成任务； 与传统线性头、XGBoost、k‑NN、TabPFN等基线进行对比，LLM在极低样本（≤10示例）下实现R²≈0.94的CNN测试准确度预测；在生成任务中，GPT‑6 Astra能直接写出≈43%准确率的MNIST网络；整体表现优于基线； 局限性包括：仅能处理参数量较小的网络（受上下文窗口限制），生成任务仅适用于极小模型，模型嵌入解释性差，且对更大规模真实模型的泛化性尚未验证。

---

## 33. LEAP: Label-Efficient Evidence-Augmented Prompting for Annotation-Scarce Large-Label-Space In-Context Learning

**arXiv ID:** 2612.12709 | [PDF](https://arxiv.org/pdf/2612.12709v1)

**作者:** Ruixuan Sun `[一作]` (Jilin University), Hao Xu `[通讯]` (Jilin University)

**关键词:** `Artificial Intelligence` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text`

设计并实现了LEAP框架，通过两阶段查询-标签匹配检索与标签卡增强提示，在注释稀缺的大标签空间下提升大模型的ICL性能。 创新点在于将ICL任务拆分为候选标签定位与标签级证据增强，利用QLMR实现查询-标签匹配检索，并通过标签卡对语义边界进行细化，从而显著降低标签竞争和模糊。 采用DeBERTa作为检索器，配合动态负采样和列表化优化；使用大型语言模型（如Qwen3.7-Max）生成标签卡；在Prompt中结合候选标签和标签卡进行ICL推理。 在七个大标签空间数据集上验证，包括Banking77、GoEmotions、HWU64、HuffPost、MASSIVE_en、CLINC150和Redwood。 与Zero‑shot、随机、Embedding‑Retrieval、DeBERTa‑Classifier和MAPLE等基线在八种LLM上对比，平均提升约2.7个百分点，最高提升达3.5%，尤其在细粒度标签集如GoEmotions表现最显著。 局限性包括对少量标注样本的依赖、标签卡生成质量影响显著，以及在标签空间极大且相似度高时仍可能存在混淆；此外对LLM规模和Prompt长度也有一定限制。

---

## 34. Congestion Forecasting (Actionably) Revisited: Limitations of Deep Learning and Potential of LLM-as-Data-Scientist

**arXiv ID:** 2612.11772 | [PDF](https://arxiv.org/pdf/2612.11772v1)

**作者:** Dizhi Huang `[一作]` (University of Tokyo), Hangli Ge `[通讯]` (University of Tokyo)

**关键词:** `Machine Learning` `Anomaly Detection` `Transformer` `Large Language Model` `Chain-of-Thought` `Time Series` `Tabular`

在日本高速公路假日长周期无观察数据的拥堵预测任务中，提出了基于大型语言模型（LLM）的无调参系统，用以模拟人工分析师的日历相似性与几何抽象推理。 创新点在于将拥堵事件视为时间-空间三角形并利用日历相似年份进行几何叠加，随后通过LLM进行可审计的链式推理，而不依赖实时观测或大规模训练。 使用的技术包括时间-空间几何映射、日历相似性筛选、四步可审计链式推理（聚类、合并、生成、验证）以及GPT‑5/4o‑mini 进行推断与解析。 使用的数据集为日本东部高速公路公司（NEXCO East Japan）提供的金色周与盂兰盆节期间的Kan‑Etsu与Tohoku高速公路拥堵记录，包含多年的历史记录与假日日历。 与人工分析师、六种深度学习基线（LSTM、GAT、DCRNN、Graph WaveNet、Transformer、STAEformer）比较，平均网格F1为0.564，接近人工分析师0.579，且在大多数情形下优于深度学习模型，尤其在稀疏/新颖拥堵场景中表现最佳。 局限性包括仅针对单一运营商的工作流程、仅评估单一年份、对LLM几何推理仍有限、缺乏对多线路和多年验证以及可能存在的记忆化风险。

---

## 35. When the Loop Closes: Diagnosing and Repairing RLVR for Small Tool-Use Agents

**arXiv ID:** 2612.11854 | [PDF](https://arxiv.org/pdf/2612.11854v1)

**作者:** Ajitabh Kumar `[一作]` `[通讯]` (IntelCast), Ajitabh Kumar (IntelCast)

**关键词:** `Machine Learning` `Reinforcement Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Tabular` `Time Series` `Finance Related`

本文在真实金融工具使用场景下，对小型语言模型做了强化学习调优实验，系统评估了七种单轮 RLVR 目标并发现其均未提升模型性能；随后通过在训练期间执行完整工具循环的多轮 RLVR，成功修复了模型在工具调用环节的崩溃，将 2B 模型的完成率从 4.3% 提升至 58.7%，与 4B 模型持平。 创新点在于：①对单轮 RLVR 现象的零结果进行深入机制分析并验证；②提出并验证通过让奖励直接观察完整轨迹的多轮 RLVR 修复策略；③揭示并记录了两起基础设施伪装导致的实验误差，并制定了严格的评估与审计协议。 使用了监督微调（LoRA）、TRL 库实现的多种 RLVR 目标（GRPO、LUSPO、Ω-Pure、GDPO 等）、温度采样、奖励堆栈、工具调用接口与自定义回报函数。 采用了真实金融分析任务集：100 个任务，分为四个难度层级，涵盖组合查询、技术指标计算、公司基本面评估、市场冲击恢复等。 比较方法采用多种随机种子、环境指纹、McNemar 检验，单轮 RLVR 与基线 SFT 无显著差异；多轮 RLVR 在 3 种 seed 上均以 p<10⁻¹⁵ 显著提升完成率，最终 2B 多轮 RLVR 与 4B SFT 在性能上几乎相同。 局限性包括仅在单一任务域、单一模型族和固定奖励堆栈上验证；多轮 RLVR 的效果主要在最小模型上展示，且未针对更大规模或不同数据集进行泛化实验。

---

## 36. BasisFlow: Accelerating Flow Matching Model via Global Temporal-Basis Distillation

**arXiv ID:** 2612.12152 | [PDF](https://arxiv.org/pdf/2612.12152v1)

**作者:** Yunxiang Liu `[一作]` (Adelaide University), Zhibin Liao `[通讯]` (Adelaide University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Knowledge Distillation` `Computational Efficiency` `Flow-based Model` `Generative Adversarial Network` `Image`

提出BasisFlow，利用全局低秩时间基对教师流动场进行重参数化，并训练学生在几步内通过预测初始速度和轨迹系数实现高质量图像生成。 将教师速度残差通过未中心化加权时间PCA提取共享全局基，允许学生直接用解析积分重建任意时间的潜在状态，显著减少网络评估次数。 基于流匹配模型、加权时间PCA、轨迹参数蒸馏、多区间方程损失与GAN对抗监督，以及LoRA微调。 在LAION-Aesthetic 6.5+和COCO 2014数据集上进行训练与评估。 与七种基准蒸馏方法在四步评估下对比，BasisFlow在FID、KID、CMMD、LPIPS等指标均名列前茅，并以460 ms/图速度超过π‑Flow。 对全局基的跨域泛化有限，且在极低步数下仍受轨迹残差高阶特征约束，需进一步改进速度误差度量和高阶基函数。

---

## 37. Touch in the Loop: Hierarchical Visuo-Tactile World Action Models for Contact-Rich Manipulation

**arXiv ID:** 2612.13532 | [PDF](https://arxiv.org/pdf/2612.13532v1)

**作者:** Moyang Liu `[一作]` (Beihang University), Wenchao Ding `[通讯]` (TARS Robotics)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Flow-based Model` `Vision-Language-Action Model` `Multimodality` `Time Series` `Sequential`

提出了TouchAtlas数据集和TouchCompass模型，针对触摸丰富的机器人操作任务进行研究。 创新点在于：①大规模多模态数据集TouchAtlas，系统覆盖任务内外策略、交互过程和结果；②层次化的触摸闭环架构TouchCompass，在执行层和预测层同时利用实时触觉，三时尺度交互（慢速预测、快速纠正、即时状态调制）。 使用多模态Transformer（MoT）与条件流匹配的世界动作模型，结合Contact‑Reactive Action Correction（CRAC）与Streaming Interaction Modulation（SIM），以及VAE编码、T5文本编码等技术。 使用TouchAtlas数据集（32,081轨迹、105任务、26接触行为），以及在8个真实世界对比任务上进行实验。 与最强基线N_0‑TWAM对比，TouchCompass在八项任务平均得分73.75，领先基线23分；预训练后平均得分提升至79.75；在接触扰动、未知物体、初始位置等情况亦表现更稳健。 限制在于：仍需更高频率的触觉更新和更复杂的多任务跨域泛化；对大规模实时推理的硬件需求较高；缺少对极端失败场景的完整分析。

---

## 38. Sparsity for Streaming: Towards Real-Time Video Editing on Minimax-H3

**arXiv ID:** 2612.13358 | [PDF](https://arxiv.org/pdf/2612.13358v1)

**作者:** Zhonghao Dai `[一作]` (Shanghai Jiao Tong University), Songhua Liu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Video` `Multimodality`

提出了一种基于稀疏注意力的实时流式视频编辑框架，能够在保持与离线编辑相当的质量的同时，流式处理视频。 创新点包括：①稀疏注意力设计使目标帧只关注自身源帧和有限的过去目标窗口，消除对未来帧的依赖并将注意力复杂度从二次降为线性；②引入编辑区域头，只在后续 denoising 步骤中处理实际编辑区域；③使用 Diffusion‑DPO 的偏好优化，在无目标视频监督的情况下提升结构编辑的清晰度和一致性。 使用技术包括：H3 33B 多模态扩散 Transformer；低秩 LoRA 适配器；稀疏注意力布局与线性注意力分支；编辑区域头；Diffusion‑DPO 偏好训练；八步分布式扩散网络；RAVEN 流式适配器；VAE 编码/解码；Tensor 并行和序列并行硬件加速。 训练数据来自 Ditto‑1M（本地增删换）和 Goku‑2M（主体运动子集），并使用 Grounding DINO 与 SAM 生成掩模；评估集包括独立结构测试集 STI‑204（204 条结构编辑）和 IVE‑215（215 条 IVE‑Bench 片段），所有指令均由 Qwen3‑VL 自动生成。 通过与五个现有流式编辑器（JoyAI‑Video‑Edit、SANA‑Streaming、LiveEdit、StreamDiffusionV2、StreamV2V）在 STI‑204 上的客观指标（judge 分数、CLIP‑T、CLIP‑F、DINO‑F）进行比较，结果显示该方法在 2 A100 GPU 上实现 2.4 FPS（8 步），8 B200 GPU 上 24 FPS，完成率比最强基线高 30%，并在离线模式下 1.8× 更快，同时保持与离线编辑相同的质量。 局限性包括：当前稀疏注意力窗口仅保留第一帧和上一块，缺乏对更长时间跨度的记忆；长视频的持续一致性仍需改进；对极高分辨率或极复杂结构编辑的泛化性尚待进一步验证。

---

## 39. From Snapshots to Sequences: Track-Anchored Biomechanical Smoothing for Continuous Sparse-Data Liver Registration

**arXiv ID:** 2612.12395 | [PDF](https://arxiv.org/pdf/2612.12395v1)

**作者:** Bowen Xiang `[一作]` (Vanderbilt University), Dingjie Su `[通讯]` (Vanderbilt University)

**关键词:** `Computer Vision and Pattern Recognition` `Optical Flow` `Simultaneous Localization and Mapping` `Video` `Time Series` `Biomedical Data`

提出了一种基于固定滞后平滑器的连续稀疏数据肝脏配准方法 TRACE，能够联合估计简化的弹性状态和跟踪点的潜在绑定，消除对材料身份固定的误差。 创新点在于将跟踪点的材质身份视为潜在变量并在平滑过程中动态更新，同时通过持久性感知绑定和改进的观测误差模型，避免了传统池化导致的误差饱和与过度自信。 技术手段包括：简化弹性模型的基于控制点的低阶基、固定滞后最大后验估计、持久性误差校正的高斯马尔可夫过程、分割式约束消除以及分层校准的分割合适性预测。 数据集包括：两种解剖学（解析形状和患者模塑仿真肝脏）在 240 条未见序列上的 5%/10%/20% 覆盖率模拟实验；SDC 人造肝脏在多状态下的静态验证；D4D 猪类剥离视频中的真实内点轨迹；以及 STIR 真实视频的光流和深度观测。 与冻结绑定、静态累积、GP 插值等基线比较，TRACE 在移动目标上平均降低 0.3–1.6 mm 的定位误差（p<0.001），在隐藏支撑变化或大幅位移场景下优势更为显著；在静态目标上保持非劣势；使用分割合适性预测的 95% 区域覆盖率达 0.85–0.99，运行时 0.4–0.7 s/帧。 局限性包括：简化弹性模型对大幅肝叶运动的适应性有限；观测误差模型在真实视频中的漂移和偏差未完全捕捉，导致恢复性运动先验在真实数据上表现不佳；缺乏临床真实手术视频的评估；对多患者解剖学变异的泛化能力尚未彻底验证。

---

## 40. Open-ended and auditable chemical discovery with AI agents

**arXiv ID:** 2612.13505 | [PDF](https://arxiv.org/pdf/2612.13505v1)

**作者:** Nicholas T. Runcie `[一作]` (University of Oxford), Fergus Imrie `[通讯]` (University of Oxford)

**关键词:** `Artificial Intelligence` `Drug Discovery` `Transformer` `Large Language Model` `Agentic AI` `Multimodality` `Tabular`

开发 SpecDeck 框架，使编码代理能直接分析原始实验数据（如 NMR、MS、IR 等），并以可追溯、可审核的报告形式记录发现。 创新点在于：①将大语言模型与代理结合，自动化原始数据处理；②生成可追溯的多维报告，化学家可逐条审阅；③跨技术、跨实验类型统一分析；④支持结构解析、动力学推断、反应网络探索等开放式化学发现。 使用技术包括：大语言模型（Opus 5.5、Astra 6.2）、代理式编程（自动生成 Python 代码）、科学计算环境、SpecDeck 的 Model Context Protocol、交互式工作区、以及一套可扩展的“技能”与工具。 数据集为 593 条未公开的原始实验测量，涵盖 467 条 NMR、62 条 MS、19 条 IR/UV/电化学/X‑RD 等，包含 66 个样本用于结构推断评估，以及 79+ 例子作为补充案例。 与 Opus 5.5 与 Astra 6.2 的结构推断结果比较：在 66 样本中，Opus 63/66 正确，Astra 58/66；每个任务平均耗时 22.8 ± 10.9 min，令牌成本约 $8.53 ± 2.18；在 7 个样本中发现标签错误或结构误判；代理还能完成三维构象、动力学计算和反应网络推断，显著加速实验分析，降低人力成本。 局限性包括：①仍需人工专家验证、误判与不确定性需手动确认；②对噪声、低质量或未标记的数据表现有限；③目前仅在有限技术（NMR、MS 等）上广泛测试；④缺乏完整的化学反应预测与自动实验设计；⑤依赖模型训练和代理编程能力，仍有改进空间。

---

## 41. Implicit-Euler Value Iteration: Long-Horizon Planning via Stable Integration of the Bellman Residual Flow

**arXiv ID:** 2612.12052 | [PDF](https://arxiv.org/pdf/2612.12052v1)

**作者:** Nimrod De La Vega `[一作]` (Polytechnique Montréal), Amir-massoud Farahmand `[通讯]` (Polytechnique Montréal)

**关键词:** `Machine Learning` `Reinforcement Learning` `Ordinary Differential Equation` `Sequential`

提出一种基于隐式欧拉离散化的价值迭代算法（IE‑VI），通过迭代缺陷修正利用近似模型来逼近隐式步，最终收敛到真实环境的价值函数。 创新点在于：①把价值迭代视为贝尔曼残差流的显式欧拉离散化，发现其在长周期下的刚性；②使用隐式欧拉无条件收敛且通过缺陷修正可在不完全模型下逼近；③给出对模型误差无关的自适应步长选择，并证明查询复杂度从线性提升为多对数级，远优于传统VI。 技术核心包括：隐式欧拉离散化、迭代缺陷修正（Defect‑Correction）、线性与非线性贝尔曼残差流、模型误差归一化、适应性步长调度、以及在RL中结合Dyna架构的样本修正器。 主要实验数据集有：6×6 随机 Cliffwalk、Maze、FrozenLake、Four Rooms 以及 10,000 状态的数值传播仿真器，使用不同程度的模型扰动（support‑uniform 混合 λ∈[0,1]）。 与传统 VI、OS‑VI、Q‑Learning 及 OS‑Dyna 对比：在大模型误差下 IE‑VI 能稳定收敛；在有效视窗 H=1/(1−γ) 上查询次数呈多对数增长，远小于 VI 的线性增长；在计算量计价后，IE‑VI 在 1% 以内的模型误差下实现 5–10 倍的算力节省；在 RL 任务中，IE‑VI 与 Q‑Learning 的前期误差相当，终期误差更低。 局限性包括：①理论保证仅在离线规划阶段，RL 的随机收敛性质仍待进一步研究；②当模型误差过大且不可估计时，需依赖自适应步长，可能导致收敛缓慢；③缺陷修正中每一步仍需真实模型查询，若查询代价极高可能抵消计算优势；④多项式对数优势需要模型误差满足对数级增长，若误差呈线性甚至更大，优势不明显。

---

## 42. L4Re:Low-Rank Motion Fields for Pose-Free Reconstruction of Editable 4D Gaussian Assets

**arXiv ID:** 2612.13131 | [PDF](https://arxiv.org/pdf/2612.13131v1)

**作者:** Bingbing Hu `[一作]` `[通讯]` (Xiamen University), Bingbing Hu (Xiamen University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Gaussian Splatting` `Video` `Image`

在没有相机位姿信息的情况下，利用低秩运动场（共享均值运动 + 全局时间基底 + 每个高斯的局部系数）对动态三维高斯场进行重建，并在重建后支持非破坏性编辑。 创新点在于将动态高斯轨迹建模为全局-局部低秩分解，既能捕捉全局相关的运动模式，又能保持每个高斯的局部差异；同时采用SVD预初始化运动基底，避免先验基底的限制，并通过分阶段优化消除相机位姿与变形的相互干扰。 使用三维高斯剖面（3D Gaussian Splatting）框架、SVD低秩分解、相机热启动（pose warm‑up）、光度和几何一致性约束、长距离2D轨迹提升到三维、以及基于权重的编辑侧车层。 在NVIDIA Dynamic Scene Dataset上进行评估，包含多视角真实动态场景，未提供预先计算的相机外参。 与SfM预处理和完全SfM‑free的基线（如DynNeRF、MoSca、RoDynRF等）比较，平均PSNR提升0.71dB、LPIPS降低0.013，尤其在Skating、Balloon2等场景表现突出，整体实现了比现有SfM‑free方法更高的渲染质量。 局限性包括：需要足够的全局运动相关性以保证低秩分解有效；对极端非相关或完全随机运动的场景可能表现不佳；基准的SVD初始化和秩选择仍需经验调参；以及对长距离跟踪的依赖，可能在遮挡严重或特征稀缺的视频中受限。

---

## 43. ShenBao: Dynamic Discrete Lower Envelopes under Structured Function Updates

**arXiv ID:** 2612.12944 | [PDF](https://arxiv.org/pdf/2612.12944v1)

**作者:** Xin Shen `[一作]` `[通讯]` (Shandong University), Xin Shen (Shandong University)

**关键词:** `Data Structures and Algorithms`

本文研究在固定整数格子上对离散下包络的动态维护，支持结构化分段整数仿射更新和整数斜率查询。 创新点包括可逆离散桥树结构 ShenBao，能够在 O(log n) 复杂度内完成全整数斜率查询，并在采样斜率幅度受限时实现 O(log n) 单点更新；此外给出 O(log^2 n) 的最坏情况单断点更新上界并与细胞探测下界相匹配。 技术手段包括可逆桥树、整数赢家细胞、平移不变的残差链、分段更新的采样斜率幅度参数化、同步双树桥重构、局部幅度预算和单棵根路径的预界面搜索。 未使用公开数据集，而是以理论模型为主，通过离散整数网格和仿射更新序列进行实验验证。 与传统的桥树、Li Chao 树等基准相比，ShenBao 在整数斜率查询保持 O(log n) 的同时，单点更新在幅度有限时可降为 O(log n)，在任意幅度时仅为 O(log^2 n)，并在机器生存调度任务中实现 O((n+q)log^2 n) 的离线求解与 O(log D) 更新、O(log^2 D) 查询的在线方案。 局限性在于对幅度无限大的更新仍需 O(log^2 n) 复杂度，且未证明能在所有情况下实现子对数更新；同时多点更新的最优性与细胞探测下界之间仍存在间隙。

---

## 44. RouteNAM: Source-Attributed Additive Probabilistic Forecasting on Dynamic Graphs

**arXiv ID:** 2612.12883 | [PDF](https://arxiv.org/pdf/2612.12883v1)

**作者:** Julian Teusch `[一作]` (Clausthal University of Technology), Sven Hartmann `[通讯]` (Clausthal University of Technology)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Graph Neural Network` `Graph` `Time Series`

提出一种可解释的概率动态图预测模型，能够在一次前向传播中同时给出未来分布预测以及对每个预测参数的来源和影响解释。 创新点在于将源选择、标量概念和每个似然参数的形状函数三者耦合为一个可学习的概念结构，并在后验均值前向传播中实现完全可追踪的链式分解，既保留了图神经网络的预测能力，又提供了内在的解释报告。 使用的技术包括：残差图卷积编码器、基于注意力的源选择、混合高斯概念分布、神经可加分布头（形状函数），以及变分推断（变分权重、Gumbel‑Softmax 路径采样）。 实验数据集包括 11 个时序动态图：两组私有 e‑scooter OD（柏林、汉堡）、多份公开交通 OD（纽约、华盛顿 DC、北京等）、传感器与能源时间序列（北京空气质量等），以及一个用于验证概念恢复的合成基准。 通过与 LightGBM、XGBoost、AGCRN、STAEformer、PDFormer、DeepAR、STZINB‑GNN、NGBoost、Chronos‑2 等基线模型在 CRPS、NLL、MAE、R² 等指标上对比，所提模型在 10/11 个数据集上获得最低 CRPS（显著）并在 8/11 上取得最佳 NLL，点预测误差亦保持在最优或次优水平；消融实验表明概念结构、源选择和变分权重均提升性能。 局限性包括：解释仅在后验均值前向传播层面可追踪，非因果；单个概念在不同种子间不稳定，意义难以验证；源可信度仅在后验均值层面验证，未检验对后验预测的影响；大图规模下的计算开销和批处理仍待进一步研究；未与其他可解释图模型（如 GNAN、GMAN、TGIB）进行对比，缺乏用户决策效果的实证。

---

## 45. Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models

**arXiv ID:** 2612.12407 | [PDF](https://arxiv.org/pdf/2612.12407v1)

**作者:** Germans Savcisens `[一作]` (Northeastern University), Tina Eliassi-Rad `[通讯]` (Northeastern University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Tabular`

研究了大型语言模型（LLM）在推理任务中概率与相关性（relevance）两维度对论证强度的作用，并提出了基于归一化贝叶斯因子（normalized Bayes factor）的相关性评分； 创新点在于将相关性作为独立维度与概率分离评估，并证明在大多数LLM中相关性评分更能区分真/假结论；进一步通过联合使用概率与相关性显著提升了平均精度，且随着模型规模增长，相关性在概率中的“吸收率”逐渐提升，但从未完全被替代； 使用长度归一化的Per-token概率评分、负采样估计的相关性、逻辑回归与平均精度评估、Spearman相关性、共性分析等技术； 使用基于Wiki数据的事实回忆问答集（WikiTableQuestions）中的16种关系的三元组，构造了声/非声论证； 通过平均精度（AP）与联合AP（AP+）比较，发现相关性评分在26/27模型中优于概率评分，且联合使用可使AP提升平均0.09，提升38%余下头room；相关性与概率的Spearman相关性与共性解释力均随模型规模上升； 局限性包括：仅在模板化、事实回忆的问答数据上评估，可能不适用于开放式生成；相关性估计依赖负采样且可能受多值关系影响；标签仅基于查询答案，误判可能；模型规模外的属性（词表大小、宽深比）在聚类稳健检验下未显著解释吸收率差异，样本不足导致检验功效有限。

---

## 46. Why Does Deep Learning Generalize? Coherent Fitting

**arXiv ID:** 2612.13660 | [PDF](https://arxiv.org/pdf/2612.13660v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 47. Compressing Lean Proofs into Faithful and Concise Human Mathematical Language: A Case Study on the Riemann Hypothesis

**arXiv ID:** 2612.13303 | [PDF](https://arxiv.org/pdf/2612.13303v1)

**作者:** Zhou Ziheng `[一作]` (University of California, Los Angeles), Ying Nian Wu `[通讯]` (University of California, Los Angeles)

**关键词:** `Artificial Intelligence` `Large Language Model` `Text`

本论文通过将Levent Alpöge在Lean中验证的黎曼假设证明压缩为可读的人类数学语言，提供了两套可验证的文档：一是包含113个定理的Proof Breakdown，二是七框的Proof Roadmap； 创新点在于把解释视为针对特定读者的压缩问题，提出四项设计选择（表示形式、读者、抽象层级、带宽），并通过递归命名、支配树所有权以及Lean回译重构实现无误差的压缩； 使用了Lean证明框架、基于语言模型的读者与评判器、支配树分析算法、递归命名技术以及Lean回译重构验证器； 主要数据集为Alpöge的黎曼假设Lean证明（约29,836条声明、71k行代码），以及由其生成的Proof Breakdown与Roadmap文档； 在性能上，Proof Breakdown将29,836条声明压缩至113个定理，Roadmap以7框概览全局结构，所有定理在Lean中可重构，且在检查中发现原证明仅有32处命名/文档错误，重构成功率100%； 局限性主要包括仅针对单一大规模正式证明（黎曼假设），且人类可读性评估仅涉及两位数学家，缺乏更广泛的应用与验证。

---

## 48. Agentic AI Red Teaming Framework in the Military Domain

**arXiv ID:** 2612.13035 | [PDF](https://arxiv.org/pdf/2612.13035v1)

**作者:** Clara Maathuis `[一作]` (Open Universiteit), Danial Hawari `[通讯]` (Ghent University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Agentic AI`

提出了一套面向军事领域的Agentic AI红队框架，旨在从安全、可靠性与任务可信度三维度全面评估AI系统。 创新点包括将红队过程拆解为四个技术与社会层级（认知/上下文、数据与记忆、工具与集成、人机交互），结合系统-of-Systems视角、任务导向风险计分以及多智能体模拟，实现从局部漏洞到系统级影响的完整追踪。 采用多层次红队模型、五阶段生命周期（威胁建模、攻击面枚举、对抗测试、风险评估、持续整改）、多智能体（Red、Target、LocalAssessment、SystemAssessment）仿真架构，以及基于约束优化的攻击生成与风险分层计分算法。 在实验中使用自构造的合成案例（AI-DSS与AWS）作为数据集，模拟多种攻击向量（提示注入、记忆毒化、传感器伪装、工具滥用等）。 相较传统单模型红队方法，框架在合成实验中展示了更高的跨层级风险识别能力：AI-DSS攻击成功率约0.46、任务损害率0.58；AWS攻击成功率约0.52、任务损害率0.66，体现了对系统级影响的更精准评估。 局限在于仅在合成场景验证，缺乏真实军事环境的实测，且框架在大规模多Agent协作与实时性方面的可扩展性尚待进一步验证。

---

## 49. StreamMT-Bench: Benchmarking Multi-Turn Multimodal Dialogue over Long-Horizon Video Streams

**arXiv ID:** 2612.12526 | [PDF](https://arxiv.org/pdf/2612.12526v1)

**作者:** Junhao Chen `[一作]` (University of Osaka), Yuta Nakashima `[通讯]` (University of Osaka)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Large Language Model` `Vision Language Model` `Retrieval-Augmented Generation` `Video` `Text` `Audio` `Multimodality` `Benchmark`

提出 StreamMT-Bench benchmark，针对长视频流中的多轮长文本问答，使用视频事件图和蒙特卡洛树搜索构建对话，评估模型在实时视频下的回答完整性与响应速度。 创新点在于：①将多模态证据与对话历史同步评估；②通过事件图和 MCTS 生成高质量、多轮对话；③提出基于原子事实的 F1/延迟评价指标。 采用视频事件图构建、蒙特卡洛树搜索、LLM（Qwen、Gemma）、多模态（视觉+语音）检索、分层记忆结构（StreamChat）等技术。 使用 548 个长视频（约 491.5 小时），来自 9 个公开来源、16 类内容，构成 817 条对话（3,286 轮），并提供视觉‑仅、语音‑仅等子集。 与 Uniform、ReKV、STC‑ReKV、Response‑G1、VST 等框架对比；最佳模型 StreamChat+Qwen3.8‑27B 取得约 35.3% F1，低于统一采样的 16K 上下文但响应更快；不同模态、记忆容量等 ablation 进一步展示效果。 限制包括：整体 F1 仍偏低，模型对先前错误的利用有限；多模态整合不一定提升；事件图与 MCTS 生成成本高；对长视频的记忆组织仍需改进。

---

## 50. Safe Deployment-Time Learning from Untrusted Users

**arXiv ID:** 2612.13633 | [PDF](https://arxiv.org/pdf/2612.13633v1)

**作者:** Derda Kaymak `[一作]` (University of Illinois Chicago), Bing Liu `[通讯]` (University of Illinois Chicago)

**关键词:** `Machine Learning` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality`

针对在部署后通过用户提供标签来学习新类别的系统，提出了在使用LLM和VLM协同判断标签可信度的基础上，加入学习者同意、语义对齐和声称检测三种机制的安全部署学习框架 SafeDTL。 创新点在于：①将学习者的视觉证据作为最后裁决者，关闭了LLM与VLM的攻击通道；②设计了“基于同意”的学习门槛和“基于语义对齐”的候选同义词验证；③通过持续监测同一账户多次声称的标签并使用CUSUM统计来自动剔除恶意声称。 技术实现包括：iLDA增量线性判别分析作为学习器，CLIP ViT-B/32 作为 VLM，GPT‑5.6 Terra 作为 LLM，固定随机 ReLU 投影提升特征线性可分性，基于 Mahalanobis 距离的置信度量化，CUSUM 统计用于声称检测。 使用四个公开数据集进行评估：CIFAR‑100、TinyImageNet、ImageNet‑R 和 CUB‑200‑2011；每个数据集在训练集的 90% 用于基类学习，剩余 10% 作为在线标签流。 对比实验显示：SafeDTL 在无攻击时与基准 DTL 的整体准确率相近，甚至在 CIFAR‑100、TinyImageNet 上略有提升；在六种攻击（Flip、Camouflage、Squat、Sleeper、Rotate、Mimic）下，SafeDTL 能将错误标签保持率降低至 0.4–3.8%（相对 DTL 的 1–100%），并在 Squat 攻击中将 ASR 降至接近干净模型的 0.7%。 局限性包括：实验仅模拟英文标签和同义词，未考虑多语言场景；对短流（如 CUB 的 3 张样本/类）声称检测效果受限；旋转攻击可在吞吐量成本高的情况下绕过检测；对学习者更新的追踪攻击、视觉最相近基类的 Squat 目标等未做评估；LLM 真实可控性仅在 GPT‑5.6 Terra 上验证，其他 LLM 的表现未知。

---

## 51. Blaze: Portable ML Compilation From Plain Loops for Humans and Agents

**arXiv ID:** 2612.13627 | [PDF](https://arxiv.org/pdf/2612.13627v1)

**作者:** Manjeet Singh `[一作]` `[通讯]` (Byteinfer), Manjeet Singh (Byteinfer)

**关键词:** `Programming Languages` `Computational Efficiency` `Optimization` `Text` `Image` `Benchmark`

构建了Blaze系统，提供了基于纯标量循环的 .blz 语言、可调度的 .lum 语言，以及利用 MLIR 的编译链，支持六种硬件后端（NVIDIA CUDA/PTX、AMD ROCm/HSACO、Apple Metal、Arm SME、x86‑64/NEON CPU、Apple Neural Engine），能够将量化和算子融合等优化统一映射为硬件中立的 tile 程序，并通过四阶段验证确保正确性；同时实现了零依赖的 C‑ABI 库和 @graph 记录/回放，支持在线 C++17 训练与推理。 核心创新在于：① 将算子实现与调度完全分离，使用 .blz 写算子、.lum 写调度；② 引入 23 级量化格式表和统一的 tile 语义，实现跨平台量化融合；③ 采用四阶段验证（header 校验、Lean4 证明、Z3 约束、Golden Shadow）保障编译和执行安全；④ 在同一编译链中支持预融合自动微分，打通推理与训练；⑤ 提供零依赖 C‑ABI 与 @graph 回放，减少驱动开销；⑥ 在多硬件上实现了高性能且可验证的融合策略。 主要技术包括：MLIR 编译框架、Lean4 形式化证明、Z3 SMT 约束验证、硬件中立的 tile 语义与 codec、预融合自动微分、@graph 捕获/回放、统一的 C‑ABI 接口、量化 codec 生成、硬件感知的调度（基于 probed 硬件表）。 评估使用了大规模 LLM（Qwen3.5‑9B、Qwen3‑4B、Qwen3‑4B‑Q4_K_M）、FLUX.3‑Image‑Klein、以及多种标准 HuggingFace 与 TorchVision 配置，覆盖 GPT‑style、Transformer、CNN、稀疏矩阵、光流等多种算子；数据集包括 9B–27B 参数模型、FP8/FP16/INT4 量化权重，以及对应的 inference 和训练工作负载。 通过对比相同硬件上现有推理框架（llama.cpp、vLLM、SGLang、TorchInductor、cuBLASLt 等）和 GPU 内核性能（单核吞吐、吞吐率、延迟），Blaze 在 NVIDIA Blackwell、Ada、AMD Instinct MI350X、Apple Silicon、x86‑64 CPU 上实现 1.14–1.42 倍的推理吞吐，1.20–1.32 倍的吞吐率，并在单核 FP16/INT4 矩阵乘法等独立算子上接近或超越 vendor 库；在 @graph 回放下，显著降低了多核启动开销。 主要局限包括：① .lum 只能控制外层 tile、流水线深度等宏观调度，子波（wave/lane/reg）几何仍由后端渲染器固定，限制了对特殊硬件（如 2‑CTA 多发射、异构预取等）的细粒度优化；② 形式化验证只覆盖编译前的 IR 与规范，最终 PTX/HSACO/LLVM 代码生成与 IEEE‑754 取舍仍在信任区；③ 混合 ANE/Metal 训练时，LoRA A 方向的梯度在低精度下可能出现下溢，需要额外 f32 累加；④ 需要手动提供硬件感知的子波原语与布局，未来需进一步开放。

---

## 52. Line Connectivity Is All You Need to Compile Quantum Conditionals

**arXiv ID:** 2612.11763 | [PDF](https://arxiv.org/pdf/2612.11763v1)

**作者:** John Zhuoyang Ye `[一作]` (University of California, Los Angeles), Jens Palsberg `[通讯]` (University of California, Los Angeles)

**关键词:** `Programming Languages`

设计了一种在仅有线性相邻连通性且无辅助量子比特的情况下实现任意 N 量子控制门（多控 X 门）的电路，实现了 66(N‑1) 个 CNOT 计数及 36(N‑1) 个 T 门的上限。 核心创新是利用“递增+相位”结构，使增量操作允许加入输入相关相位并在后续逆操作中消除，从而在仅相邻 CNOT 的前提下实现线性规模的多控门；同时提供了一个仅需单清洁辅助比特即可达到 10n‑12 CNOT 的实现。 技术手段包括：相位控制增量电路、相位操作的阶梯式 CNOT 结构、相位抵消与相位合并、Lean 4 形式化验证、以及对 T 门和旋转门的 Clifford+T 近似合成。 使用了多种标准量子算法中的控制门需求（Grover 搜索、量子游走、量子化简、表格查找等），以及 IBM 量子处理器的实际测试数据。 通过与四种主流无辅助量子控制门实现方案（Huang&Palsberg、Vale、da Silva&Park、Cirq）在不同连接图（线性、重叠六角、正方形网格、全连通）下的 CNOT 计数、T 门估算以及真实硬件上的执行保真度进行比较。结果显示：在线性、重叠六角和正方形网格上，本文方案在几何平均上分别降低了约 2.6×、2.7×、2.1× 的 CNOT 计数；在 33 个量子比特时比最强对手减少了 3.0×；在 T 门估算上约降低 2.1×；在 IBM 设备上，4-6 个量子比特的控制门以及相关子程序的成功率均超过对手。 局限性：（1）在最小辅助比特或无辅助比特时，仍无法突破 66 的常数系数；（2）在可完全连通的电路环境下，最小辅助比特的最佳实现（如借助相邻量子比特）仍优于本文的 10n‑12 CNOT 方案；（3）在硬件实验中，7-9 个量子比特时仍落后于现有方案，且需要更多的实验重复和动态消抖优化；（4）本文的 T 门估算基于单一合成算法，未考虑魔法状态工厂、T 深度等更细粒度资源。

---

## 53. Agentic Text-Guided Object Counting and Detection

**arXiv ID:** 2612.13047 | [PDF](https://arxiv.org/pdf/2612.13047v1)

**作者:** Niki Amini-Naieni `[一作]` (University of Oxford), Ivana Kajić `[通讯]` (Google DeepMind)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Prompt Engineering` `Retrieval-Augmented Generation` `Image` `Text` `Multimodality` `Benchmark`

本文提出一种将多模态大型语言模型（MLLM）与专用计数器配对的闭环框架，用于文本指定的物体计数与检测，并通过MLLM自动诊断和纠正计数器的错误，从而显著提升定位与计数精度； 创新点包括①基于六种已知失败模式的诊断驱动纠错循环，MLLM根据图像与计数器输出自动识别并采取相应动作；②MLLM充当提示工程师，自动生成正负视觉例子与文本提示；③通过迭代闭环实现对计数器输入与输出双向调节，兼具可解释性与高准确性；④支持丰富自然语言指令而非仅类名； 技术实现包括：使用Gemini 3.5 Flash作为主导器；Nano Banana Pro Image进行图像增强（超分辨率、锐化）；专用计数器CountGD++/CountGD++MixCount；构建有向推理图与行动历史记录；LLM工具调用、验证与回溯循环；基于六种失败模式的诊断与动作集合；对图像增强与提示生成的自监督验证； 实验使用六个公开计数/检测基准：FSCD‑147、Blood Cell Detection、OmniCount‑191 Fruits、BuckTales、CARPK、PairTally，涵盖从细胞、果实、动物到车辆及相似物体的多样场景； 与多种文本计数与检测基线（CountGD++、DAVE、GeCo2、Grounding DINO等）以及纯MLLM计数器对比，本文方法在六个基准上均优于专用计数器：FSCD‑147 MAE 5.85（最低），检测F1最高；在血细胞、果实、羚羊、车辆、双相似物体等数据集上显著降低MAE、提升F1；在需要丰富指令的CARPK上通过指令加入隐藏车辆，计数准确率显著提升；相比单纯MLLM计数，定位误差大幅降低，解释性更好； 局限性包括：在大尺寸图像（如BuckTales）下因下采样导致小物体漏检；对模糊或标注不一致的图像存在误检/漏检；诊断与纠错仍受限于MLLM推理能力，未覆盖所有可能错误；在高密度场景中MLLM计数器易欠计；存在算力与延迟开销；需要进一步完善对极大图像的切片或领域语义提示。

---

## 54. A Lightweight, Low-power-cost Rotary Electroadhesive Clutch for Wearable Devices

**arXiv ID:** 2612.12671 | [PDF](https://arxiv.org/pdf/2612.12671v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics`

---

## 55. Streaming Speech Generation over CXL Shared Memory

**arXiv ID:** 2612.13683 | [PDF](https://arxiv.org/pdf/2612.13683v1)

**作者:** Mujahid Al Rafi `[一作]` (SK hynix), Jongryool Kim `[通讯]` (SK hynix)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Generation` `Optimization` `Audio` `Multimodality`

提出了 OmniCXL——一种基于 CXL 共享内存的流式多模态推理传输协议，用于跨主机的 Thinker–Talker–Code2Wav 阶段间中间数据交换。 创新点包括：① 通过传输统计确定两种大小类缓冲（4 MiB 与 16 KiB），显著降低内存预留；② 单写生成（publish/ack）协议，消除跨主机原子读-改-写；③ 请求键索引实现并行消费与独立回收，满足多并发请求的 out‑of‑order 访问。 使用的技术包括：CXL 共享内存池、单写生成映射、请求键索引、缓存一致性与内存屏障、vLLM‑Omni 语音管线、NVIDIA H200 GPU、Niagara 2.0 CXL、NiFi 数据跟踪、性能基准化。 采用 LibriSpeech 数据集的 300 条请求生成的 14,949 次传输追踪，用于分析负载分布并指导缓冲尺寸选取。 与默认 Mooncake RDMA、DRAM 共享内存和单机 DRAM 进行对比；在 60 并发下，OmniCXL 平均首音时间下降 37.6%，端到端延迟下降 42.8%，吞吐量提升 98.8%；同时 RTF≤1 的 goodput 提升 21.5 倍。 局限性包括：仅针对单生产者–单消费者的阶段边界设计；依赖 CXL 的可见性保证；对多路复用或多生产者场景尚未评估；实验仅在 vLLM‑Omni 语音管线和 NVIDIA H200 上验证，泛化需进一步验证。

---

## 56. Measuring the Mistakes: Evaluating Code Hallucinations in LLMs

**arXiv ID:** 2612.12651 | [PDF](https://arxiv.org/pdf/2612.12651v1)

**作者:** Ishan Kavathekar `[一作]` (Adobe Research), Karthik Vaidhyanathan `[通讯]` (International Institute of Information Technology)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Text` `Benchmark`

对大型语言模型在代码生成、调试、重构和编辑四大编码任务中出现的代码幻觉进行系统评估，并提出通用可靠度指数（CRI）衡量模型代码可靠性 首次将代码幻觉研究扩展至多任务、多语言场景，提出任务与语言无关的可靠度指数CRI 基于执行检测、静态分析、代码复杂度与资源使用的多维度评估方法 使用APPS、CodeEditorBench、Code Refactoring Katas、EditEval、Time_Complexity等公开数据集以及自构造的伪代码评测集 与10款LLM（含GPT‑5、Gemini‑2.5、Claude‑Sonnet‑4.5等）对比，发现逻辑幻觉占比最高，闭源模型整体可靠度更高，CRI得分最低的为GPT‑5，开源模型中以Phi‑4表现最佳 仅覆盖四类任务与三种主流语言，未涉及其他编程范式、更多语言或更广泛的开发场景

---

## 57. DriveMoT: A Mixture of Transformers with Plug-in Visual Experts for Driving World Action Modeling

**arXiv ID:** 2612.12541 | [PDF](https://arxiv.org/pdf/2612.12541v1)

**作者:** Jiaming Liu `[一作]` (Uber AV Labs), Burhan Yaman `[通讯]` (Uber AV Labs)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Representation Learning` `Knowledge Distillation` `Optimization` `Transformer` `Mixture of Experts` `Diffusion model` `Vision-Language-Action Model` `Video`

本文提出一种可插拔的视觉专家模块，结合视频与动作专家共同去噪未来视频潜在空间与驾驶轨迹，并通过冻结的教师模型（如 DINOv3 语义特征和 DVGT-2 深度）对中间未来表示进行监督，从而在不增加推理成本的前提下提升规划性能。 创新点在于：①将视觉监督从生成结果转向模型内部中间表示；②设计了无输入依赖的可插拔视觉专家，可在训练时给模型提供额外监督而推理时完全可省；③利用无标签驾驶视频进行视觉自适应，使模型在不需要轨迹标注的情况下获得更好的规划能力；④提出的未来索引注册机制与混合 Transformer 结构实现高效对齐与监督。 主要技术包括：混合 Transformer (Mixture of Transformers, MoT) 架构，预训练的视频去噪 Transformer (DiT) 与窄尺寸动作 Transformer；未来索引注册 (future-indexed registers) 读取中间表示；冻结的 DINOv3 与 DVGT-2 作为教师输出；两阶段训练策略（先视觉自适应，再联合动作规划）；Euler 采样与多步推理。 使用的数据集为：NAVSIM（含 v1 与 v2 版本，用于训练与评估）、nuScenes（用于零射训练与评估）、HUGSIM（闭环驾驶评估）、PAI（额外的 1000 小时无轨迹标签视频用于视觉自适应）。 与多种基线对比，包括传统 E2E 规划器（TransFuser、DiffusionDrive 等）、VLM 规划器（DriveVLA-W0、SGDrive 等）、世界模型规划器（Epona、DriveWAM、GeoWAM 等）。在 NAVSIM-EPDMS 与 PDMS 指标上，DriveMoT-DINO 与 DriveMoT-Depth 均取得最佳或次优成绩；在零射 nuScenes 上平均 L2 与碰撞率均低于基线；在 HUGSIM 以及对视觉破坏的鲁棒性测试中，同样显示优于或等同于现有方法。 局限性包括：仅使用前置摄像头，未覆盖侧后视情况；多种视觉监督（语义+深度）叠加时提升有限；未进行闭环强化学习或模拟器微调，依赖演示轨迹；以及可插拔专家在训练时仍需额外计算，且固定组合可能无法完全发挥潜能。

---

## 58. Homework in the Wild: Revealing the Perception-Reasoning Imbalance in Multimodal Foundation Models

**arXiv ID:** 2612.13392 | [PDF](https://arxiv.org/pdf/2612.13392v1)

**作者:** Fan Gao `[一作]` (Allspark Research), Mu Chuan `[通讯]` (Pevek Multimodal Foundation Team)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Contrastive Learning` `Image` `Multimodality` `Benchmark`

提出HIW‑100基准，评估15款多模态大型语言模型在真实家庭作业照片上的表现，发现显著的感知–推理不平衡。 创新点在于：①定义“Perception–Reasoning Imbalance”概念；②构建配对的清晰/野生图像数据集HIW‑100；③设计自对齐方法ECPSA，利用模型已验证的清晰解答对合成噪声图像进行自监督训练。 采用多模态大型语言模型、视觉预处理（旋转校正、手写去除、光照增强）、注意力探测、对抗性自对齐训练等技术。 使用HIW‑100（100组作业图像对），同时对比MathScape、MathReal等公开相机捕获数据集。 与15款前沿MLLM对比，标准推理下清晰图像与照片的准确率平均差距为33.9个百分点；通过ECPSA可将照片准确率提升7–9个百分点，清晰–野生差距缩小约24–32%。 局限性包括：自对齐方法导致清晰图像准确率下降；仅针对单一感知错误提升，未能彻底消除多步推理误差扩散和复杂图形识别问题。

---

## 59. AI-Moderated Patient Interviews at Scale: A New Methodology for Real-World Evidence

**arXiv ID:** 2612.12747 | [PDF](https://arxiv.org/pdf/2612.12747v1)

**作者:** Jonas Witt `[一作]` (mama health technologies GmbH), Lev Petrov `[通讯]` (mama health technologies GmbH)

**关键词:** `Human-Computer Interaction` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Audio` `Multimodality` `Biomedical Data`

利用大型语言模型驱动的 AI 健康伴侣平台，以自定义访谈方式收集并长期跟踪患者真实世界的数据，形成可追溯的事件日志和过程挖掘可用的 OCEL 规范化数据； 创新点在于：① 通过 Focus Graph 外部状态管理，兼顾开放式对话与结构化深度访谈；② 采用无报酬激励机制，以教育价值促使患者持续参与；③ 在数据处理链中实现多层去识别、事件版本化、语义抽取与可视化，保证数据可追溯与合规； 技术包括：大型语言模型（LLM）对话、检索增强生成（RAG）、命名实体识别（NER）去识别、判定与抽取、事件抽取与版本化、简单时间网络推理、OCEL 2.0 映射、Python/Deterministic 逻辑控制、加密伪匿名化、k‑anonymity 门限聚合； 数据集来源为自营平台（mama health）收集的 60,000+ 以上患者和护理者的访谈文本、语音、文档摘要，涵盖 20+ 疾病、10+ 语言、数十国地区； 与传统招聘面访谈、社交媒体监听、结构化问卷等方法对比，平台兼具深度与规模，能够跨病种、跨国界统一数据结构并支持过程挖掘；性能指标未量化，但说明可实现高覆盖率、动态跟踪和可追溯日志，且聚合输出满足匿名阈值； 局限性包括：受数字素养和平台使用者偏差影响的样本代表性；自我报告带来的回忆偏差和缺失；事件抽取与 NER 的错误率；对极端罕见疾病样本量不足；无直接与验证问卷的比较。

---

## 60. Orthogonal Scaling in Agentic AI: Why a 0.8B Small Language Model in the YPipe Full-Stack Neuro-Symbolic AI Platform Outperforms 70B-671B LLMs on Safety Guardrails

**arXiv ID:** 2612.11826 | [PDF](https://arxiv.org/pdf/2612.11826v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 61. Training Language Models to Orchestrate Their Own Exploration

**arXiv ID:** 2612.13552 | [PDF](https://arxiv.org/pdf/2612.13552v1)

**作者:** Ian Wu `[一作]` (Carnegie Mellon University), Aviral Kumar `[通讯]` (Carnegie Mellon University)

**关键词:** `Machine Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Prompt Engineering` `Text`

提出并验证了探索收缩问题，并通过多智能体编排学习（Learning to Orchestrate Exploration）显著提升了LLM在高难度推理任务上的表现。 创新点在于：①首次系统性分析CoT推理中的探索收缩；②设计可学习的多智能体编排框架，将探索方向与执行分离；③提出合成中间训练与多轮强化学习的两阶段训练方案；④在多任务上展示了可跨领域的测试时延伸性。 使用的技术包括：链式思维（CoT）推理、Reasoning Cache、Recursive Self-Aggregation、基于LLM的中间提示、synthetic midtraining（生成示例方向与执行摘要）、多轮强化学习（CISPO）、探索奖励与上下文缓存等。 使用的数据集包括：TCSBench（理论计算机科学论文推理）、ArxivMath（研究级数学题目）、IMO-ProofBench（国际数学奥赛证明）、FrontierScienceOlympiad（自然科学奥赛）、HLE-Diamond（跨学科挑战）。 与基线（直接CoT、RC、RSA、并行采样）对比，训练好的模型在TCSBench、ArxivMath、IMO-ProofBench等指标上提高了10-30%（取决于模型大小），并且在超1M token的测试时延伸下持续提升；在HLE-Diamond等外域任务同样表现出显著提升。 主要局限包括：①探索收缩仍在某些深层次仍然存在，导致单轨迹性能最终趋于平稳；②对无效/不可信方向的放弃依赖仍有限；③需要手工设计中间提示与奖励，缺乏通用自动化；④对大规模模型或更复杂任务的泛化仍待验证。

---

## 62. AnchorFlowNet: Extreme Point Cloud Upsampling via Point-Anchored Completion and Distribution-Aware Flow Matching

**arXiv ID:** 2612.12213 | [PDF](https://arxiv.org/pdf/2612.12213v1)

**作者:** Guowei Fu `[一作]` (University of Leeds), Qian Xie `[通讯]` (University of Leeds)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Super Resolution` `Transformer` `Flow-based Model` `Ordinary Differential Equation` `Point Cloud`

研究极端点云上采样（EPU），提出两阶段AnchorFlowNet框架，先用点锚定局部支持完成恢复稀疏点云的局部几何，再通过分布感知流匹配细化点分布。 创新点在于将点锚定局部支持完成与分布感知流匹配结合，利用Masked Transformer跨锚点上下文建模并引入GeoHard难度感知稀疏输入；同时采用Sinkhorn对齐构造分布匹配目标，学习时间条件速度场实现分布级纠正。 采用PointNet编码、Masked Transformer、支持槽交叉补全、分布感知Sinkhorn对齐、时间条件流匹配与Euler积分；并结合点云对齐与正则化损失。 使用处理后的ShapeNet作为训练和评估基准，并在ScanObjectNN的真实扫描上进行零样本泛化实验；GeoHard协议生成结构敏感的稀疏输入。 在ShapeNet 8×/16×上与PU-Flow、RepKPU、SPU-IMRAAI、PUNO等方法对比，AnchorFlowNet在CD、HD、P2F、U@p等指标上均取得领先，GeoHard输入下性能提升显著；在ScanObjectNN上通过无监督NNI和RipleyAUC指标亦优于基线。 局限性包括对密集目标对齐的依赖、流匹配训练复杂度、对极端稀疏或多尺度情况的适应性仍有限，以及对真实扫描缺乏监督时仍需进一步改进。

---

## 63. Toward Realistic Cybersecurity Evaluation in IEC 61850 Digital Substations: A Benchmark Dataset

**arXiv ID:** 2612.12073 | [PDF](https://arxiv.org/pdf/2612.12073v1)

**作者:** Hossein Shokouhinejad `[一作]` (University of New Brunswick), Ali A. Ghorbani `[通讯]` (University of New Brunswick)

**关键词:** `Cryptography and Security` `Classification` `Anomaly Detection` `Recurrent Neural Network` `Time Series` `Sequential` `Tabular` `Benchmark`

制作了一个基于真实 IEC 61850 数字变电站实验平台的网络数据集，包含 10 多百万 SV 样本、同步 GOOSE 与 MMS 流量，并在同一环境下记录正常运行、电气故障与 MITRE ATT&CK 体系下的多种 SV 攻击，提供细粒度的包级标签。 创新点在于结合多厂商设备的真实实验室规模测试台，统一捕获 SV、GOOSE、MMS 三大协议的同步流量，并在同一环境下完成正常、故障与攻击场景的标注，首次实现对 IEC 61850 过程总线攻击的细粒度标注与公开发布。 采用协议解析与特征提取、数据匿名化技术，并使用机器学习与深度学习分类器（Naive Bayes、Decision Tree、XGBoost、MLP、LSTM）对数据进行建模和评估。 使用在该实验台收集的公开数据集 CIC‑IEC‑61850，约 10M SV 采样点，配合同步的 GOOSE 与 MMS 流量，构成完整的多协议网络数据集。 通过 70/30 的训练/测试分割，对五种模型进行比较，MLP 获得最高准确率 88.95% 及宏 F1 59.51%，LSTM 次之；然而 DoS、FDI‑Voltage‑Current 与 Replay 攻击的识别率低，表明数据集对多类攻击具有较高挑战性。 局限性包括：仅对 SV 协议的攻击进行了标注，GOOSE 与 MMS 的攻击未标记；实验仅覆盖过程层级的攻击，未扩展至站层或网关层；未来需补充多协议攻击标签并提升模型在不平衡类别上的性能。

---

## 64. Mathematical and AI-Driven Methods for Bead Geometry Prediction in Additive Manufacturing and Cladding

**arXiv ID:** 2612.13327 | [PDF](https://arxiv.org/pdf/2612.13327v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 65. Query-Aware Layer Pruning for On-Device Video VLMs

**arXiv ID:** 2612.12571 | [PDF](https://arxiv.org/pdf/2612.12571v1)

**作者:** Anzhi Lv `[一作]` (Peking University), He Sun `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Vision Language Model` `Video`

设计了一种两阶段的深度裁剪流程，先通过查询感知可恢复性(ρ_q)评估并删除解码器层块，再用自蒸馏恢复模型。 提出的ρ_q指标通过用镜像查询替代原始查询量化剪枝后模型对查询的依赖程度，能够在不训练的情况下准确预测剪枝后恢复性能。 使用前向推理评估、查询感知可恢复性、以及自蒸馏（LoRA适配器）进行恢复。 实验使用Qwen3-VL-4B、MiniCPM-V-4.7-1B两个视频VLM模型，在MMBench-Video、DREAM-1K、Video-MME、MotionBench等多种视频问答/多选基准上评测。 与传统的角度距离、语言模型损失等裁剪准则比较，ρ_q在所有候选块中实现零回报率，剪枝后模型在MMBench-Video保持≈91%得分、DREAM-1K保持≈95%，同时解码速度提升1.28×，参数下降22%。 局限性包括仅针对连续层块裁剪、需要事先的探测样本来计算ρ_q、以及在极端算力或模型规模下可能对恢复效果有限制。

---

## 66. Demand-Aware Visual-Token Transmission for Multi-User Wireless-Edge VLM Inference

**arXiv ID:** 2612.12334 | [PDF](https://arxiv.org/pdf/2612.12334v1)

**作者:** Na Yan `[一作]` (Northeastern University), Robert Schober `[通讯]` (Friedrich-Alexander-University Erlangen-Nuremberg)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Vision Language Model` `Transformer` `Large Language Model` `Image` `Text` `Multimodality`

提出了一种查询条件下的需求感知视觉标记传输框架，用于多用户无线边缘VLM推理；通过 Q-VDE 预估请求级视觉需求，TQRA 根据需求分配上行带宽，DPRG-TS 在分配的预算内实现多样性与相关性兼顾的标记选择。 创新点包括：①利用查询与视觉证据的分布熵来量化请求的视觉需求；②将需求映射到可调节的标记保留比例，并与通道与时延条件结合进行带宽分配；③在标记选择中融合查询相关性与视觉多样性，实现更高的推理准确率与更低的通信成本。 采用的技术有：查询条件视觉需求估计器 Q-VDE；多样性保留的相关性引导标记选择器 DPRG-TS；基于需求与通道的目标QoS感知资源分配 TQRA；离线校准的需求-预算-准确率映射；保守的通道SNR下限与连续松弛带宽模型。 使用了 TextVQA 验证集（5,000 影像-问题对）与 LLaVA‑v1.5‑7B VLM；无线模拟场景中每个时刻有 24 个并发请求，SNR 均匀分布于 [3,18] dB，传输时延 80–120 ms。 与 CLS‑Guided、Spatial‑Uniform、EA‑Relevance‑Guided 等基线比较；DPRG-TS 在相同标记预算下准确率平均提升 2–3 pp，且在 6 %/10 %/20 % 标记保留时分别比基线低 28–50 % 的标记量即可达到同一目标准确率；在多用户资源分配实验中，TQRA 在 60 MHz 带宽下目标满意率提升约 13 pp，且实现 85 % 满意率的带宽需求从 175 MHz 降至 95 MHz（约 46 %）。 局限性包括：需要离线校准需求-预算-准确率曲线，受限于所选 VLM 与冻结编码器；假设单纯上行共享且通道 SNR 为保守下限，可能与实际多频段或波束成形等更复杂环境不完全匹配；未在真实硬件或更大规模用户场景中验证，且对极端低延迟或高动态变化的网络条件适应性待进一步研究。

---

## 67. Chemical Knowledge Distilled from Language Models Improves Environmental Biodegradability Prediction of Small Molecules

**arXiv ID:** 2612.13310 | [PDF](https://arxiv.org/pdf/2612.13310v1)

**作者:** Maarten R. Dobbelaere `[一作]` (Ghent University), Kevin M. Van Geem `[通讯]` (Ghent University)

**关键词:** `Machine Learning` `Drug Discovery` `Knowledge Distillation` `Graph Neural Network` `Large Language Model` `Graph` `Text`

本文开发了一种基于图神经网络的模型，通过对大型语言模型生成的化学描述进行蒸馏，能够仅凭分子结构预测闭瓶测试（OECD 301D）中物质的可快速生物降解性。 创新点在于将LLM的化学知识迁移到图网络中，利用描述蒸馏提升模型泛化能力，并提供可靠性校验与五级降解度量。 技术上采用了有向消息传递神经网络、LLM（Gemini 4 Argon、Claude Opus 5）生成的描述、文本嵌入（E5‑large、MiniLM、MatSciBERT）、多模态融合、蒸馏训练、Platt 标定以及五折交叉验证。 使用的数据集包括从莱普汉大学获取的623条闭瓶测试数据（595条训练，28条外部校验）、50条API外部面板、115k ChEMBL化合物用于蒸馏，以及COCONUT、ChEMBL和Enamine REAL三大库的2.66 M条分子用于大规模筛选。 与传统指纹+RF、未预训练的MPNN、迁移预训练MPNN以及零射击LLM相比，蒸馏模型在随机拆分下MCC达到0.66、AUC为0.91，在结构未见的分子上MCC仍为0.54，外部面板准确率约76%，表现显著优于现有工具。 局限性包括训练仅基于单一实验室的闭瓶测试，难以直接迁移至其他OECD 301测试；训练样本量有限，导致对新结构的泛化仍受限；LLM描述可能包含已学习的实验结果，影响解释性；模型在应用域之外的化合物准确性下降。

---

## 68. Classify by Position, Not by Label: Deploying an LLM Pipeline to Make US Early Learning Standards Machine-Readable

**arXiv ID:** 2612.13280 | [PDF](https://arxiv.org/pdf/2612.13280v1)

**作者:** Emily Cheyne `[一作]` `[通讯]` (EdTech Co.), Emily Cheyne (EdTech Co.)

**关键词:** `Computation and Language` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

构建了一个无服务器的 LLM 管道，将美国各州的早期学习标准 PDF 文档转换为统一结构化数据。 创新点在于利用零样本推断的“深度图”来确定文档层级结构，而不是依赖州级规则，并通过位置而非标签进行分类。 使用 Claude 系列 LLM（Haiku 4.5、Opus 4.6、Sonnet 4.6）进行深度图推断、元素分类和解析，并结合 Textract OCR 进行文本提取。 使用六个州（AZ、CA、CO、TX、NV、KY）的标准 PDF 作为评测数据集，涵盖从单页到完整书籍的多级结构。 与无深度图方法、规则基提取器和单次完整文档调用相比，完整管道在六州数据上实现了 1.000 的召回率、0.997 的精准率，单文档推理成本约 4 美元。 局限性包括缺乏真正的留白州测试、黄金标注覆盖有限、管道非确定性、仅评估英语州 PDF、未验证其他模型或文档类型。

---

## 69. Coding Agents (Don't) Adhere to Process Requirements

**arXiv ID:** 2612.12229 | [PDF](https://arxiv.org/pdf/2612.12229v1)

**作者:** Zipeng Ling `[一作]` (University Of Alberta), Zhou Yang `[通讯]` (University Of Alberta)

**关键词:** `Software Engineering` `AI Code Assistant` `Agentic AI` `Transformer` `Large Language Model` `Text` `Benchmark`

本文构建了自动抽取编码代理过程规则的流水线，收集了51个指令来源共771条规则，创建了AdhereBench基准，并在SWE-bench Pro的100个任务上评估四大LLM模型在原始及变异规则下的遵从性； 创新点在于系统性量化编码代理规则、设计规则变异实验检验模型的规则遵守能力，并证明功能正确性并不等同于规则遵从性； 采用LLM抽取器与三模型审议团进行规则验证，使用Gemini‑3.5‑Flash作为判定者，并借助mini‑SWE‑agent harness执行任务； 实验数据来源于51个指令来源（共771条规则）以及SWE‑bench Pro的100个任务； 通过AD_Local和AD_Global两种遵从度指标，并使用Bootstrap置信区间与Mann‑Whitney U检验比较不同规则变异下的遵从度；结果显示模型遵从率在38%–52%之间，删除或反转规则后仍保持20%–40%的遵从； 局限性包括规则抽取与审议团在相同标注样本上评估、未进行双人标注，可能存在偏差；实验仅在mini‑SWE‑agent harness上进行，未覆盖多种代理框架。

---

## 70. Fully On-Board: Real-Time Multimodal VLA Navigation on Embedded Hardware

**arXiv ID:** 2612.12066 | [PDF](https://arxiv.org/pdf/2612.12066v1)

**作者:** Peter Böhm `[一作]` (CSIRO Robotics), Peyman Moghadam `[通讯]` (CSIRO Robotics)

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `Multimodality`

将Gemma‑4基础模型的GemNav导航系统部署到NVIDIA Jetson Thor和Orin嵌入式设备上，采用单前向离散读出实现实时推理并进行行为验证。 提出强类型TensorRT导出、手工图修饰、分阶段验证门以及针对Gemma‑4的精细量化策略，显著降低推理时延并确保行为可靠。 使用Gemma‑4模型、GemNav导航、ONNX/TensorRT 10/11导出、FP16/FP32权重分配、整数量化、图缓存、行为验证门、闭环机器人评估。 采用SCAND（训练分布）和TokenWalker v1p0（OOD）数据集进行验证与评估。 与原始PyTorch eager模式对比，使用ADE、最大waypoint偏差、bin‑logit余弦等指标；Thor 261 ms/ tick、Orin 398 ms/ tick，误差≤0.008 m，行为保持一致；单前向读出比AR解码快73%；闭环跑中成功到达目标并保留避障行为。 受TensorRT版本与精度设置限制，需手工图修饰降低可移植性；整数量化导致图像目标失效；工具链误编译潜伏，需行为门验证；缺乏多模态量化稳健性评估；性能受显存与能耗限制，未在更低功耗设备验证。

---

## 71. Robota-RSI: Toward Unified Harness Pre-Training, Consolidation, and Post-Training for Robot-Use Agents

**arXiv ID:** 2612.13193 | [PDF](https://arxiv.org/pdf/2612.13193v1)

**作者:** Yunze Liu `[一作]` (NVIDIA), Han Cai `[通讯]` (NVIDIA)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text`

提出了 Robota-RSI 框架，通过编程代理和执行反馈自动化地自我改进机器人使用 harness，实现了共享 harness 的预训练、压缩（Consolidation）与目标任务的后训练。 创新点在于：① 在保持模型权重不变的前提下，利用执行反馈递归优化统一策略与可执行库；② 将反复出现的工具组合打包成带检查与有限恢复的原生技能；③ 通过共享 harness 在不同模型骨干、平台与任务间实现无缝迁移。 主要技术包括：大模型（Claude Opus 5.5、GPT‑6.2 Astra、Qwen 3.8‑27B‑PEAR）固定权重下的程序生成与工具调用；编程代理循环对 harness 指令与代码进行搜索与验证；工具服务共享感知（Φ）与运动（Ψ）以及平台适配器；成本与成功率的多维度评估。 使用的数据集包括：RoboDojo 34 配置（27 基础任务 + 7 随机变体），RoboWild 10 移动任务，LIBERO‑Long 10 任务，以及 Kimi K3.1 Pro 的 340 任务。 对比方法：在同一模型权重下，将无 harness 基线、预训练 harness 与 Consolidated harness 进行性能对比；在目标任务上对 Scratch、Pre‑trained 与 Robota‑Harness 三种初始化进行 30 次 RSI 更新后进度评估。结果显示：预训练将 Opus 5.5 在 RoboDojo 的成功率从 9.1% 提升到 38.5%，Consolidation 再提升至 49.4%；执行成本平均降低 45.5%；在 RoboWild 上，Robota‑Harness 初始化的平均任务进度高于 Scratch 与 Pre‑trained；跨骨干迁移后 PEAR 与 GPT‑6.2 的成功率分别提升至 24.4% 与 65.3%。 局限性：① 仅在固定权重的前提下实现自我改进，无法利用模型权重微调；② 依赖编程代理的搜索效率和执行反馈质量；③ 主要评估在模拟与有限真实实验环境中，真实硬件的适配仍需进一步验证。

---

## 72. Certunda: Certified Rounding for Bit-Identical LLM Inference Across Independent Implementations

**arXiv ID:** 2612.12468 | [PDF](https://arxiv.org/pdf/2612.12468v1)

**作者:** Yunqi Zhang `[一作]` (Lemurian Labs), Shayan Hamidi Dehshali `[通讯]` (Ohio State University)

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

设计并实现了一种基于已证实舍入的机制，保证LLM推理在不同硬件、实现和批次下产生完全相同的二进制结果。 提出了“已证实舍入”规范与实现，利用硬件模型和错误界限，仅在极少输出需要重新计算，从而在不牺牲性能的情况下实现跨实现的位级一致性。 采用BF16张量核心累加错误界限、TwoSum补偿、硬件模型校准、FP64优先与精确整数累加等技术。 在Llama‑3.1‑8B‑Instruct模型上使用GSM8K、OpenAssistant、MATH‑500等真实提示序列进行评估。 通过与生产实现（vLLM、Hugging Face）、FP32、FP64、exact等实现对比，在H100与MI300X上测得：在小批量解码时成本约1.6–2.2×匹配核，整体加速比精确累积高达6–144×，且实现跨GPU、批次、张量并行均保持一致。 尚未提供生产级高性能实现、快速注意力核、完整量化支持；在极端批量或张量并行时需重读权重导致内存瓶颈；仅覆盖BF16推理，未扩展到FP8等更低精度。

---

## 73. RaPID: A Zero-Shot Radiation Pattern Surrogate Model Using Artificial Intelligence for Phased Array Antenna Design

**arXiv ID:** 2612.12307 | [PDF](https://arxiv.org/pdf/2612.12307v1)

**作者:** Mohammed Ayman Habib `[一作]` (University of Utah), Morteza Fayazi `[通讯]` (University of Utah)

**关键词:** `Machine Learning` `Optimization` `Physics Related` `Convolutional Neural Network`

提出 RaPID，一个融合物理合成与 CNN 的零射线预测模型，用于大尺寸二维相控阵天线的辐射模式仿真。 创新点在于利用 6×6 阵列的子阵物理合成实现任意尺寸的零射线预测，并通过残差 U‑Net 精细补偿互耦误差，显著减少训练样本和时间。 技术手段包括物理基合成、残差 U‑Net（带跳连与自注意力瓶颈）、卷积神经网络、Lloyd 算法生成的均匀采样集、HFSS 全波仿真等。 使用 6×6 阵列的 1000 条 HFSS 训练样本（2.4 GHz λ/2 网格），通过 CVT 均匀采样覆盖 0–60° 升角、-180–180° 方位角。 与 BO‑CNN、CV‑GNN、IDM‑NN 等 SOTA 进行 28×28 阵列 MAE 对比，RaPID 在 3.65 dB MAE（比基线低 1.2–3.8 倍）且训练时间仅 3.24 h，节省约 55.3 倍。 局限性包括仅针对二维方阵，子阵 2×2 互耦假设可能不适用于非方阵或三维阵列；对极端边缘效应或高度非理想元件的建模仍有限。

---

## 74. NeoN: A domain specific language for computational fluid dynamics

**arXiv ID:** 2612.13273 | [PDF](https://arxiv.org/pdf/2612.13273v1)

**作者:** Dheeraj Raghunathan `[一作]` (Technical University of Munich), Gregor Olenik `[通讯]` (Technical University of Munich)

**关键词:** `Mathematical Software` `Computational Efficiency` `Optimization` `Mesh` `Physics Related` `Benchmark`

开发了一个名为 NeoN 的开源库，提供用于在异构 GPU 与多核 CPU 系统上构建高性能计算流体动力学（CFD）软件的域专用语言（DSL）和相关工具，支持基于有限体积法的离散化、矩阵组装以及与外部求解器（如 Ginkgo）的无缝集成。 创新点包括：① 将嵌入式 DSL 与延迟求值（lazy evaluation）相结合，允许用户以数学式表达 PDE，延迟到执行时才组装稀疏矩阵，减少临时对象和内存传输；② 通过 Kokkos 实现跨平台性能可移植，支持 CPU 与多种 GPU（AMD、NVIDIA、Intel）的统一编程模型；③ 将矩阵组装推迟到执行阶段，便于在 AST 上做优化（如融合 GPU 核），显著提升算子执行效率；④ 提供标准 CSR/COO 矩阵格式，增强与第三方线性求解器的互操作性。 使用技术包括：Kokkos 并行层、嵌入式 DSL（表达 PDE 和有限体积算子）、延迟求值（lazy evaluation）、CSR/COO 稀疏矩阵格式、Ginkgo 线性求解库、OpenMP、Python 绑定、持续集成（CI）与自动 GPU 兼容性测试。 使用的数据集为单位立方体，采用均匀六面体网格（hexahedral mesh），在不同分辨率下构造简化的动量传输方程作为基准。 比较方法：在单核 CPU、16 线程 CPU 以及多种 GPU（A100、H100、H200、GB200、MI210、PVC）上测量该方程的矩阵组装耗时，记录每个网格单元的组装时间并计算相对加速比；对 CPU 进行强规模实验，观察线程数与加速比的关系。结果显示 GPU 组装时间比单核 CPU 低 15–290 倍，CPU 强规模在 8 线程线性扩展，16/32 线程因内存带宽限制加速下降。 局限性：① 仅评估了矩阵组装阶段，未对完整求解器性能进行全面测试；② 基准仅针对单一简化方程和均匀网格，缺乏对复杂几何或非结构化网格的验证；③ 在高线程数下仍受限于内存带宽，未完全解决多 GPU 之间的数据迁移开销；④ 对低算术密度问题的优化尚待进一步研究。

---

## 75. Order, Exposure, or Support? Disentangling Curriculum Effects on Grokking

**arXiv ID:** 2612.13412 | [PDF](https://arxiv.org/pdf/2612.13412v1)

**作者:** Varun Kotte `[一作]` `[通讯]` (Independent Researcher), Varun Kotte (Independent Researcher)

**关键词:** `Machine Learning` `Representation Learning` `Optimization` `Transformer`

在六个算法任务上系统评估了训练数据呈现方式（曝光、顺序、窗口支持）对“grokking”现象的影响，单独控制每个维度进行量化实验。 创新点在于把曝光、顺序和支持拆开来独立研究，发现最近支持的偏差是导致grokking延迟的主因，并提出支持偏差统计量可预测转折时间；同时提供完整的可复现实验框架。 使用了对数生存分析、支持偏差度量（Γ）、AdamW优化器、不同采样器（全排序、区块排序、随机子集、重放）以及梯度余弦相似度等技术。 采用了六个算法数据集：模97加法/乘法、S5组合、4位加法、长度8排序、GCD，分别在两组规模（A：2层Transformer，B：4层Transformer）中训练。 通过在每步验证准确率≥0.9时记录转折时间，对不同采样方案做相对延迟比较；排序方案可将转折时间延迟数倍至数百倍；支持偏差统计量在预测中得到Harrell's C值约0.65–0.72，显示良好预测能力。 局限性包括：仅在小型Transformer和算法任务上验证，未扩展到更大模型或真实数据；未完全分离支持与梯度自相关；实验仅在固定优化器和超参数下进行；对长预算与不同学习率/权重衰减组合的解释仍不完整。

---

## 76. Beyond Intelligibility: Minute-Long Lip-to-Speech

**arXiv ID:** 2612.12748 | [PDF](https://arxiv.org/pdf/2612.12748v1)

**作者:** Hayata Yuasa `[一作]` (Waseda University), Shigeo Morishima `[通讯]` (Waseda University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Generation` `Transformer` `Large Language Model` `Video` `Audio` `Text` `Multimodality` `Benchmark`

提出了 AVOLA-360 评测基准、三种内容质量度量（语义保真度、话语连贯性、语言流畅度）以及 C3LS 端到端 LLM 集成的口型转语音（Lip‑to‑Speech）流水线，旨在提升长文本口型转语音的内容保真与实时性； ①将评测从短句扩展到一分钟长视频，弥补短句评测对长文本内容失真不敏感的缺陷；②设计三种内容度量，精准捕捉信息丢失、连贯性断裂和语言流畅度错误；③引入基于上下文的 LLM 校正模块，既提高语义准确度，又保持同步与实时性； 视觉语音识别（VSR）、大语言模型（LLM）校正、面部口型与文本同步的 LTTS（Lip‑and‑Text‑to‑Speech）以及流式 6–2–1 窗口机制； 360 个一分钟英文口型视频（AVOLA‑360），覆盖演讲、独白、对话三种场景，共计 6 小时；与 LRS2/LRS3 等短句基准及公开 L2S 系统进行对比； 在 AVOLA‑360 上对比 C3LS、LipVoicer、DiVISe、V2SFlow‑V 等主流 L2S 系统，评估 WER、语音质量（UTMOS、DNSMOS）、口型同步（LSE‑D/C）以及三种内容度量；C3LS 在内容误差（Fi‑loss、C、Fl）上显著优于基线，尤其在对话场景中自然度提升 0.52–1.95 分，且在流式模式下保持 99.87% 的 2 s 窗口内实时性； 仅覆盖英语口型；内容度量依赖 LLM 判别器，模型升级可能导致指标漂移；C3LS 需调用托管 LLM，受网络延迟与服务版本影响；评测未覆盖无声口型（仅唇读）和多语言场景；

---

## 77. A Tile-Based Sparse Grouped-Query Attention Accelerator for Long-Context LLMs

**arXiv ID:** 2612.12722 | [PDF](https://arxiv.org/pdf/2612.12722v1)

**作者:** Guowei Zhu `[一作]` `[通讯]` (Fudan University), Guowei Zhu (Fudan University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

设计了 THiS 算法和加速器，实现分块层次稀疏 GQA，显著降低 KV‑cache 开销。 创新点在于：① tile‑major 执行实现跨头 KV 重用与独立 pruning；② 在线最大值驱动的分阶段 pruning 与高位 partial‑sum 重用；③ 块级过滤与 token‑level pruning 的层次组合；④ 统一资源共享的硬件架构。 采用 Q4×K2 高位 partial‑sum 计算、块上限估计、在线阈值生成、ID‑driven 并行 QK 乘加、SV 归一化等技术，构成 THiS‑Acc 加速器。 在 ChatGLM3‑6B‑32K 模型上，使用 LongBench 的七个子任务：HotpotQA、TREC、LCC、MultiFieldQA‑en、NarrativeQA、TriviaQA 与 PassageRetrieval‑en。 与同一技术平台的 Sanger 加速器在 1pp 质量损失约束下对比，THiS 取得 10.91× 的速度提升和 17.26× 的能效提升。 局限性：1) 对 KV‑head 共享假设敏感；2) 需要在 28nm CMOS 里实现，迁移至其他工艺或模型时需重新评估；3) 固定的块/瓦片尺寸可能不适合所有场景；4) 剪枝不均衡仍可能导致 PE 空闲。

---

## 78. What Do Continual World Action Models Actually Forget?

**arXiv ID:** 2612.13298 | [PDF](https://arxiv.org/pdf/2612.13298v1)

**作者:** Vishal Thengane `[一作]` (University of Surrey), Shengfeng He `[通讯]` (Singapore Management University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Diffusion model` `Vision-Language-Action Model` `Reinforcement Learning` `Video` `Multimodality` `Benchmark`

本文研究在持续学习场景下世界动作模型的持续性，并通过分析行动输出与想象未来的退化，提出基于冻结IDM和前缀调优的两侧接口稳定方法，以无演示数据保持机器人技能。 创新点在于将知识保持与可执行访问分离，证明行动失败源于表征漂移而非知识消失，并提出S‑PAR两侧稳定策略实现无需示例的长期保留。 技术上采用扩散型世界动作模型、逆动力学模型（IDM）、前缀调优、权重平均和噪声增强的未来帧扰动，配合冻结视觉骨干实现接口稳定。 实验数据集为LIBERO‑Goal、LIBERO‑Object和LIBERO‑Spatial三套基准，每套包含基线任务与后续四个连续任务。 与ReGen、ReGen复现、经验重放等对比，S‑PAR在三套任务上将闭环成功率从约30%提升至84–97%，显著降低负向后向迁移并超过传统方法。 局限在于仍依赖生成回放的合成质量，动作与想象未来的耦合仍弱，且方法对大规模任务集合或更复杂感知条件的泛化未作充分验证。

---

## 79. SPAN: Salient Point-Guided Supervision for Zero-Shot Video Moment Retrieval

**arXiv ID:** 2612.12777 | [PDF](https://arxiv.org/pdf/2612.12777v1)

**作者:** Wenjie Peng `[一作]` (South China University Of Technology), Shuangping Huang `[通讯]` (South China University Of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Transformer` `Vision Language Model` `Prompt Engineering` `Video` `Text`

论文提出SPAN框架，利用冻结的视觉语言模型对原始视频进行显著性评分、事件描述与语义对齐，生成稀疏的点-字幕对，并以此为弱监督训练定位器完成零样本视频时刻检索。 创新点在于把传统的伪边界监督替换为点-字幕监督，利用VLM可靠捕捉的关键时刻与语义信息，配合软对齐与点排名损失，显著减少边界误差并提升定位精度。 技术包括Qwen3系列冻结VLM的显著性检测、事件生成、文本对齐与嵌入；点合并算法；CPL弱监督定位器；以及软中心对齐和点排名损失。 实验数据集为Charades-STA与ActivityNet Captions，使用其无标注训练视频自动构造点-字幕对。 与多种零样本、弱监督与点监督方法对比，SPAN在Charades-STA上达R@0.3/0.5/0.7=64.28/47.25/23.05、mIoU=42.22，在ActivityNet Captions上达R@0.1/0.3/0.5=76.40/51.66/28.34，均超过现有最佳零样本方案。 局限性包括对大型VLM的依赖和前置计算成本；点质量受显著性检测与提示设计影响；在极长视频或多事件重叠场景中可能出现误点或缺失关键事件。

---

## 80. LAMP: Efficient Online Video Understanding via Read-While-Write KV Cache

**arXiv ID:** 2612.12010 | [PDF](https://arxiv.org/pdf/2612.12010v1)

**作者:** Rui Yang `[一作]` (Case Western Reserve University), Jing Ma `[通讯]` (Case Western Reserve University)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Computational Efficiency` `Transformer` `Video`

提出一种训练无监督的实时视频记忆框架LAMP，实现流式视频理解。 将Live‑Tail原则与自适应合并相结合，仅更新缓存尾部，实现即时可读性、KV重用和动态分组。 使用Live‑Tail Memory、Adaptive Merging、saliency/diversity基于的 token 压缩、动态阈值调节、RoPE位置校正以及分组KV缓存技术。 在 RVS‑Ego、RVS‑Movie、OVO‑Bench、VideoMME、EgoSchema 及 LongVideoBench 等数据集上进行评测。 与 StreamingTOM、STC、ReKV、StreamKV 等无训练基线对比，LAMP 在 6K/12K 预算下在流式和离线任务上均优于基线，LLM 计算量下降 4–22 倍，KV 存储缩减 9 倍，首词时间 (TTFT) 提升 4–5 倍。 仅关注固定预算的主动记忆，未引入轻量级长时检索机制，缺乏对极长视频的全局记忆支持。

---

## 81. TWMI-Bench: Benchmarking Active Visual Agents across Multiple Images

**arXiv ID:** 2612.13699 | [PDF](https://arxiv.org/pdf/2612.13699v1)

**作者:** Xiaoyu Liu `[一作]` (Nanjing University), Chaoyou Fu `[通讯]` (Nanjing University)

**关键词:** `Computer Vision and Pattern Recognition` `Large Language Model` `Agentic AI` `Vision Language Model` `Image` `Multimodality`

创建并发布了TWMI‑Bench，首次系统化评估多图主动视觉推理（Think‑with‑Multiple‑Images），并提供61个可调用视觉工具与四种评估协议； 创新点包括：①提出多图思考框架并设计相应的依赖关系标注；②引入灵活轨迹评价（IS、SCS、SES）兼容多种工具与代码执行；③构建人类验证的多图任务集，支持多能力与难度的细粒度诊断； 采用的技术包括多模大模型工具调用、程序代码生成与执行、LLM‑as‑Judge评估轨迹、人工审核与规则生成的任务构造； 使用了1,349个由人类验证的多图任务（4,123张图），覆盖8个能力类别，工具库共61个； 通过在10款模型（含闭源、开源和专用TWI模型）上进行Direct、Tool、Tool Search、Code四协议的比较，最佳准确率仅达62.86%，显示工具使用虽有提升但受限于模型的规划与执行能力； 局限性包括：①模型对多图工具的调用和协同使用不足；②轨迹评价聚焦工具/代码，缺乏交互式或实时场景；③数据集规模与多样性仍有限，难以覆盖所有真实多图推理场景。

---

## 82. DepMem: Reusable Dependency Memory for Syntax-Conditioned Lexical Reconstruction

**arXiv ID:** 2612.12212 | [PDF](https://arxiv.org/pdf/2612.12212v1)

**作者:** Ping Chen `[一作]` (University of Massachusetts Boston), Wei Ding `[通讯]` (University of Massachusetts Boston)

**关键词:** `Computation and Language` `Representation Learning` `Graph Neural Network` `Contrastive Learning` `Large Language Model` `Text` `Graph`

构建了持久的依赖图记忆（DepMem），并在此基础上实现了基于句子依赖结构的词法预测模型（DepMem‑MLM） 创新点在于：①把语料库的依赖关系持久化为可检索的图记忆；②利用方向性邻域交叉限制候选集合；③结合句子级别的 Bi‑GCN 对每个词条进行上下文特定的评分 主要技术包括：依赖解析、Bi‑GCN（方向性图卷积）、候选集交叉查询、对比学习辅助目标、适应软化（adaptive softmax）等 使用数据集：Penn Treebank、WikiText‑2（构建索引时也使用了 BookCorpus 进行规模演示） 评估方法：覆盖率、覆盖目标的伪困惑度（PPPL）、top‑1 / top‑5 预测准确率，并与同等参数量的 BERT、RoBERTa 等掩码语言模型进行比较。DepMem‑MLM 在覆盖目标上的 PPPL 为 8.00 / 8.50，top‑1 46.6% / 41.8%，明显优于传统模型在相同条件下的表现 limitations：仅在已完整句子解析的前提下评估，缺乏对不完整文本的结构估计；覆盖度与已知标签相关，未覆盖所有目标；词形生成不在模型范围；对偏见、解释性与高风险场景的鲁棒性未作充分验证

---

## 83. Graph Augmentation for Minimizing Effective Resistances using Column Subset Selection

**arXiv ID:** 2612.12105 | [PDF](https://arxiv.org/pdf/2612.12105v1)

**作者:** Prasanth Yalamanchili `[一作]`, Aditya Bhaskara `[通讯]`

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文提出了在给定无向图上添加最多 k 条边，以最小化Kirchhoff指数和电阻直径的算法。 核心创新在于将这两类图增补问题转化为列子集选择（CSS）问题，并针对不同的误差范数（Frobenius 和 ℓ_(2,∞)）设计局部搜索算法，显著改进了现有的近似因子。 使用的技术包括：列子集选择的正则化行列式势能局部搜索、Schur补与岭化拉普拉斯逆、SDP 松弛与拉普拉斯子空间逼近、拉普拉斯逆与有效电阻的等价性、以及对误差范数的凸分析。 该工作为纯理论分析，没有使用实验数据集；所有结果均通过证明给出。 与之前已知的 O(k) 近似相比，本文在满足 2k（或 (2+ε)k）条边预算下实现了 O(1/ε)（Kirchhoff 指数）或 O(1/ε²)（电阻直径）的近似，且提供了匹配的下界证明，表明近似因子在理论上接近最优。 限制包括：Kirchhoff 指数增补仍伴随一个加法常数 2；仅考虑无并行边的情形；算法为双准则（预算可被放大至 2k）；局部搜索假设全局最优，实际实现可能需要多次迭代。

---

## 84. ALiBi-Bench: Activity-Linked Inter-location Benchmark for Compositional Geo-Temporal Grounding in Urban Scenes

**arXiv ID:** 2612.13455 | [PDF](https://arxiv.org/pdf/2612.13455v1)

**作者:** Kei Katsumata `[一作]` (Keio University), Taiki Miyanishi `[通讯]` (University of Tokyo)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Retrieval` `Large Language Model` `Vision Language Model` `Retrieval-Augmented Generation` `Video` `Text` `Graph` `Multimodality` `Benchmark`

本文提出并实现了一个评估城市规模视频中模型能否综合地理与时间信息来检索所有符合条件活动区间的基准，称为 ALiBi‑Bench。 创新点在于定义“compositional geo‑temporal grounding”任务，并提出 FiRM（failure‑driven iterative refinement for meta‑harness）框架，通过可验证的4D场景图和地图来自动生成更具挑战性的查询。 采用 Meta‑Harness 的迭代优化策略，结合 4D 场景图、高清地图、视频帧和自然语言查询，利用大型多模态语言模型（Claude、GPT‑6 等）进行检索和评估。 使用 nuPlan 457 条前视驾驶视频（总计 69.0 小时）配合对应的 HD‑map 与 4D 场景图，生成 3,509 条自然语言查询。 与多种模型（Claude Fable 5.2、GPT‑6 Astra、Qwen3.5、时间定位模型等）对比，最好的模型仅达到 48.2% 的 GAcc@0.5，远低于人类 89.0%。 主要局限在跨地点推理、事件窗口约束以及多步推理的组合上，现有大语言模型在完成全量检索方面表现不足。

---

## 85. AssertLLM-Agent: From LLM-based Assertion Generation to Agentic Verification Improvement

**arXiv ID:** 2612.12814 | [PDF](https://arxiv.org/pdf/2612.12814v1)

**作者:** Wenji Fang `[一作]` (Hong Kong University of Science and Technology), Zhiyao Xie `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Hardware Architecture` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

提出了一种名为AssertLLM-Agent的自我改进型代理框架，用于从自然语言规范生成系统Verilog断言并通过迭代与正式验证工具反馈进一步提升验证质量。 创新点在于：①把断言生成从单次任务转变为迭代的验证质量提升过程；②引入结构化的测试计划写作、SVAs生成与评估分析的三阶段工作流；③通过轨迹学习提取可复用的测试计划与SVA技能库，实现跨设计的知识迁移；④结合正式验证、覆盖率和突变检测的多维反馈闭环。 技术手段包括：大语言模型（Claude Opus/ Sonnet/ Haiku）生成文本；agentic workflow（测试计划、SVA生成、评估分析）；JasperGold FPV引擎做证明与覆盖率分析；突变检测工具做bug检测；离线轨迹挖掘与模式–策略对齐，构建测试计划和SVA技能库。 使用AssertLLM2基准数据集，共20个RTL设计，包含自然语言规范、金丝RTL实现及对应的正式验证环境。 与单一断言生成方法相比，AssertLLM-Agent在Task 1（预RTL）平均生成49个SVA，FPV通过率84%，COI覆盖88%，但Proof/Formal覆盖约55/54%，突变杀死率25%；在Task 2（后RTL迭代）平均生成140个SVA，FPV通过率100%，COI 95%，Proof 76%，Formal 73%，突变杀死率92%。消融实验显示，测试计划、技能库和迭代反馈分别对覆盖率、突变率有显著贡献。 局限性包括：①断言质量受限于规范本身，规范不足导致无法生成完整断言；②主要关注断言生成和本地行为检查，缺乏对高级协议或架构层面属性的覆盖；③模型的推理能力决定了性能，较弱的LLM会显著下降；④多代理协同与深度神经符号融合尚未实现，未来仍需改进。

---

## 86. MADE: Pre-Generation Auditing of Directional Exposure in Agent Memory

**arXiv ID:** 2612.12621 | [PDF](https://arxiv.org/pdf/2612.12621v1)

**作者:** Jianhao Chen `[一作]` (Wuhan University), Tieyun Qian `[通讯]` (Wuhan University)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Safty and Privacy` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

提出MADE（Memory Audit of Directional Exposure）框架，用于在大语言模型生成前对检索到的记忆包进行方向性审计； 创新点在于将记忆包的方向性、目标条件、可观测指标与来源绑定，形成向量、标量、非抵消等多维度审计记录，允许在生成前对记忆上下文的偏向进行量化与比较； 技术包括记录级维度与方向注解、方向暴露向量与目标相对聚合、非抵消曝光诊断、成本显式包比较、可观测指标的学术预测器； 实验使用十个Schwartz价值问题集、ValueBench、Touché23-ValueEval等文本数据集，并对不同模型（GLM-4.6V-Flash、Qwen3.5-27B、Gemma-3-27B等）进行评估； 通过对照实验（支持/反对/中立/随机/对齐/平衡）和成本显式优化，MADE在目标表达得分上与传统的符号计数相比提升约0.17分，排序一致性提升至0.54，显著优于单纯的相关性或来源评估； 局限性包括需要人工或自动提供记录级方向标注，模型依赖于已知的目标定义和注解，未充分评估对不同领域或极端安全场景的适用性，以及在复杂多目标情况下方向聚合仍可能出现交叉维度误导。

---

## 87. Predicting transport-induced latency thresholds in post-quantum TLS 1.3 and QUIC handshakes

**arXiv ID:** 2612.12600 | [PDF](https://arxiv.org/pdf/2612.12600v1)

**作者:** David Rive Tolokoum `[一作]` (University of Yaoundé 1), Herve Tale Kalachi `[通讯]`

**关键词:** `Networking and Internet Architecture`

研究了后量子密码学在TLS 1.3和QUIC握手中的传输导致的延迟阈值，构建并验证了实现感知的预测模型，并评估了会话恢复和证书压缩的优化效果。 提出了写缓冲感知的TLS分段阈值模型和基于首波容量的QUIC阈值模型，能够在实验前冻结预测并在不同传输参数下验证阈值移位，首次系统性量化后量子握手的传输轮次影响。 使用OpenSSL 3.4后量子分支、MsQuic 1.220、liboqs 0.12.0实现，结合基于Docker的受控测试床、Linux网络仿真（延迟、丢包、带宽）、数据包捕获、块级统计与bootstrap置信区间。 通过约34万次握手尝试的实验数据、证书链大小扫描、TCP窗口和QUIC ClientHello改动等自定义实验组，所有实验记录已存档在项目仓库和Zenodo。 采用块级对比、对数斜率估计、bootstrap区间和预注册的阈值判定，实验显示写缓冲模型准确捕获TLS阈值，QUIC首波模型预测阈值移位约3529字节，回退/压缩可降低约1个RTT的延迟，后量子握手仍显著增加CPU负载和连接失败率。 仅在单一硬件、单个实现和受限网络仿真下验证，未直接测量TCP窗口/QUIC放大计数器，后量子加密的CPU重负荷与失败率未完全解释，结果对其他实现、真实互联网路径的推广有限。

---

## 88. Exemplar-Free Few-Shot Class-Incremental Learning with Frozen Statistics

**arXiv ID:** 2612.13285 | [PDF](https://arxiv.org/pdf/2612.13285v1)

**作者:** Vishal Thengane `[一作]` (University of Surrey), Xiatian Zhu `[通讯]` (University of Surrey)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Supervised Fine-Tuning` `Image` `Point Cloud` `Benchmark`

构建一种全无样本（exemplar-free）的少样本增量学习框架FROST，该框架在基类阶段对预训练编码器进行一次轻量适配后冻结，随后通过两种闭式记忆（CorrMem和ProtoMem）在不更新权重的情况下完成后续类别的注册和识别。 创新点包括：①利用冻结的预训练特征空间，只通过统计累积而非梯度更新实现增量学习，彻底消除遗忘；②提出Inverse‑Frequency加权的CorrMem，消除基类样本量导致的“溺水”偏差；③引入ProtoMem的单一正则化质心，抑制少样本估计方差；④两种记忆的无参数logit融合，兼顾协方差辨别与几何稳定性。 技术方法主要有：冻结预训练编码器+轻量适配器；随机特征映射+高维投影；闭式Ridge回归和均值质心统计；Inverse‑Frequency权重调整；参数无关的线性logit融合；以及在多任务/跨模态下的统一实现。 使用的公开数据集包括：2D图像集 CUB‑200、FGVC‑Aircraft、iNF200；3D点云集 ModelNet40、ShapeNet、ScanObjectNN、CO3D；并在这些数据集上执行标准的5‑shot增量学习协议（基类多样本，后续每个增量周期新增10个新类）。 与众多基线（Fine‑Tuning、iCaRL、FOSTER、FACT、LGSP‑P、LwF、C3PR、FLEG等）进行对比，结果显示FROST在所有指标上均实现SOTA，特别是最后阶段准确率提升高达+19.2（FGVC‑Aircraft）和+17.5（CO3D），基类保持率下降率（Δ）显著低于对手，和谐平均数（ℋ）亦在多种数据集上处于领先。 局限性主要体现在：①融合权重α固定为0.5，虽避免过拟合但在极端类别不平衡时可能未达到最优；②整个框架依赖预训练编码器的初始适配，若任务分布与预训练域差距过大，冻结后可能导致特征表达不足；③高维投影（V=2000）对GPU内存有一定要求；④在极大类别数或极低样本（K=1）场景下的性能尚未充分验证。

---

## 89. Estimation of Dense Pinna Landmarks from 3D Head Meshes

**arXiv ID:** 2612.12910 | [PDF](https://arxiv.org/pdf/2612.12910v1)

**作者:** Zhenxian Li `[一作]`, Yuanyuan Bao `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Convolutional Neural Network` `Graph Neural Network` `Mesh` `Benchmark`

提出了一种利用形状先验、DiffusionNet 和多视角热图网络对 3D 头部网格进行密集耳廓标记估计的方法，并给出了完整的实验与评估。 创新点包括将形状模型先验与深度网格网络与热图网络融合，设计了修复与方向性融合策略；首次公开了基于 HUTUBS 的公共基准及其标注，并对残差对 HRTF 的声学影响进行系统评估。 使用了稠密形状模型拟合、DiffusionNet（在耳廓网格上）、多视角深度渲染热图网络（ResNet/HRNet）、加权几何中值融合、canonical pose、数据增强、合成预训练、修复阈值和方向性融合等技术。 采用了 HUTUBS 3D 头部网格数据集，并将 Fantini 等人 205 点密集标注从侧视深度图上提升到网格表面；数据被划分为 5 组固定折叠，包含三对重复标注。 与六个基线（均值形状、刚性模板、刚性均值表面、ASM、PointNet++ 回归、单视图网络）进行比较，估计器在 200 只耳朵上平均误差约 0.27 mm（95% 区间 ±0.12 mm），比形状模型的 0.41 mm 低 0.14 mm；误差主要沿轮廓方向；对 HRTF 的影响约 0.15 dB 并使 N1 位置移动约 0.4%，低于个体间差异。 主要限制包括标注仅来自单张侧视图且仅有三对重复标注，基线实现可能不是最优，评估未完全嵌套可能低估误差，对耳廓残差对人类测量或参数化模型的实际影响未测量，且声学评估未覆盖大误差耳朵。

---

## 90. Beyond Teacher Scores: VLM-based External Verification for Sparsely Annotated Oriented Object Detection

**arXiv ID:** 2612.12868 | [PDF](https://arxiv.org/pdf/2612.12868v1)

**作者:** Chanyeong Park `[一作]` (Meissa), Hyunsun Park `[通讯]` (Meissa)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Transformer` `Vision Language Model` `Prompt Engineering` `Contrastive Learning` `Image`

通过外部语义与几何验证改进稀疏标注的定向目标检测中的伪标签选择 将 CLIP 通过 CoOp 与 VPT 适配为多维度验证器，利用几何化裁剪同时评估类别、朝向与定位三方面 使用 CLIP、CoOp、VPT、教师‑学生自训练框架、旋转 NMS、伪标签池与加权损失 在 DOTA‑v1.0/v1.5 与 HRSC2016 这三大遥感目标数据集上进行实验 与 Dense Teacher、Unbiased Teacher 等基线相比，mAP_50 在各稀疏比例上提升 4‑6 点，整体性能最优 对近似旋转对称物体和小目标密集场景的验证仍易出现误判或漏判

---

## 91. A Portable Data Collection System with Human Gaze toward Coarse-to-Fine Imitation Learning

**arXiv ID:** 2612.12717 | [PDF](https://arxiv.org/pdf/2612.12717v1)

**作者:** Joonwoo Hur `[一作]` (Korea Advanced Institute of Science and Technology), Daehyung Park `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Robotics` `Pose Estimation` `Simultaneous Localization and Mapping` `Video` `Image` `Time Series` `Multimodality` `Point Cloud`

设计了一套携带式数据采集系统，能够同步记录手持抓取器的6自由度位姿、抓取角度、佩戴式眼镜的头位姿与注视方向，以及手腕与头部摄像头的RGB视频；该系统通过抓取器内置SLAM实现无外部跟踪器的实时位姿估计； 核心创新点包括：①在抓取器上实现无头戴设备的实时SLAM位姿估计；②改进抓取器结构和自适应指尖，减少机械抖动，提高抓取精度；③将头戴式眼镜与抓取器同步，使注视信息与操作动作在同一坐标系下对齐；④通过ChArUco板对所有设备进行统一标定，实现空间时间同步； 使用技术包括：手持抓取器内置SLAM（Xvisio SeerController）、双摄像头RealSense D405、磁编码器测量抓取角度、眼部跟踪（基于阈值+椭圆拟合的瞳孔检测）、多传感器同步的ROS 2节点、ChArUco板与AprilTag的姿态标定、solvePnP姿态求解、二次多项式映射注视点、ROS 2 bag文件记录多模态数据。 本文收集了多段粗细层级的操控演示数据，主要以夹紧传递任务为例；并未使用公开数据集，而是通过该系统自行生成演示数据。 本文未提供与现有方法的定量对比或性能评估；系统的主要目标是实现多模态同步采集，后续工作计划对位姿与注视精度进行定量评估。 主要局限包括：①头部相机对标定板的可见性要求高，遮挡会导致头位姿估计不可靠；②抓取器的SLAM起始坐标是任意的，需在每次操作前进行标定；③系统尚未验证在不同光照或复杂背景下的鲁棒性；④未对采集数据进行自动化标注或利用该数据训练并评估具体的粗细层级学习算法。

---

## 92. Who Co-authors Intensively? Dyadic Lifecycle Patterns of Co-authorship Intensity

**arXiv ID:** 2612.12966 | [PDF](https://arxiv.org/pdf/2612.12966v1)

**作者:** Amit Bengiat `[一作]` (Bar-Ilan University), Teddy Lazebnik `[通讯]` (University of Haifa)

**关键词:** `Digital Libraries` `Graph` `Time Series` `Tabular`

本文研究了学术合作中共著强度随合作关系生命周期的演化及其特点，探讨了形成高强度合作的研究者特征和历史变化趋势。 创新点在于将共著强度定义为合作论文占两位作者总合作产出比例，并通过时间序列聚类揭示三种生命周期模式，其差异主要体现在强度水平而非形状；同时提出初始强度对未来生命周期预测的显著影响。 采用OpenAlex构建共著网络，使用Newman权重与Salton余弦归一化计算强度；对累计强度做指数平滑后，利用DTW k‑means聚类得到生命周期模式；用决策树与多项式逻辑回归预测模式，并通过Permutation评估特征重要性。 数据集包含约 2,965,980 名研究者、5,881,909 条共著关系（约 5.5 M 实际 dyads），来源于 89 名计算机科学种子研究者通过两轮 BFS 扩展至 OpenAlex 记录。 预测实验显示：仅使用初始强度即可将生命周期模式预测准确率提升至 85%（balanced accuracy 0.85），加入研究者特征和年份仅略有提升；整体预测性能与现有共著强度预测方法相比更高，但 HI 类预测仍受限。 局限性包括：共著仅是学术合作的一种表现，未涵盖项目、专利等；强度定义受作者产出和团队规模影响；累计强度可能掩盖后期合作变化；网络样本主要来自 OpenAlex 计算机科学种子，可能不完全代表整个科研社区。

---

## 93. Revisiting the Necessity of Serial Rubric Evaluation for Generative Video Reward Models

**arXiv ID:** 2612.12565 | [PDF](https://arxiv.org/pdf/2612.12565v1)

**作者:** Yuan-Ming Li `[一作]` (Sun Yat-sen University), Wei-Shi Zheng `[通讯]` (Sun Yat-sen University)

**关键词:** `Computer Vision and Pattern Recognition` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Chain-of-Thought` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

对视频奖励模型的序列化链路进行诊断，发现序列化推理导致跨评测指标相互干扰，并提出一种共享感知但独立推理的并行评测分支（Parallel Rubric Reasoning），通过单独rubric的SFT+GRPO训练和共享前缀KV复用实现高效推理。 创新点在于①通过严格的实验（顺序置换、分值干预、全序训练对照）揭示了序列化推理的根本缺陷；②设计了在同一多模态模型上为每个评测rubric独立生成分支的并行推理框架；③在训练阶段使用rubric‑isolated SFT与组相对策略优化（GRPO）结合，保持参数共享而消除跨评测干扰；④在推理阶段采用共享前缀 Fan‑Out 方案，显著提升吞吐量。 使用的技术包括：Qwen2.5‑VL‑7B/3.5‑9B 预训练多模态大模型；SFT+RL（GRPO）双阶段训练；score‑stripped structured CoT；所有rubric顺序均衡训练对照；共享前缀 KV 缓存 + 分支并行推理；以及评估指标（Accuracy、Relaxed Accuracy、PLCC、Preference Accuracy）。 采用的数据集包括：VideoFeedback2（多评注释）、VideoScore‑Bench‑v2（域内）以及四个跨域基准（VideoGen‑RewardBench、T2VQA‑DB、MJ‑Bench‑Video、VideoPhy2‑test）。 与现有开源模型（如VideoScore2、VideoScore‑v1.1、VideoReward等）在同一评测基准上进行对比。7B 版本在域内 Accuracy 提升 5.58、OOS Average 提升 4.12；9B 版本进一步提升至 52.20 Accuracy、58.56 OOS。推理吞吐量从 1.711 videos/s 提升至 2.915 videos/s（+70.4%），p50 延迟降低 4×。 局限性包括：1）仅在三类评测rubric（视觉质量、文本-视频对齐、物理一致性）上验证，其他类型评测的适用性未知；2）训练与推理均需高算力，模型规模大；3）对不同多模态模型结构的兼容性尚未系统评估；4）在极端视频内容或长时长视频上的鲁棒性尚未充分验证。

---

## 94. Toward Accurate and Generalized Multi-View 3D Object Removal with Diffusion

**arXiv ID:** 2612.12569 | [PDF](https://arxiv.org/pdf/2612.12569v1)

**作者:** Xihao Guo `[一作]` (Duke Kunshan University), Kaizhu Huang `[通讯]` (Duke Kunshan University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Restoration` `Diffusion model` `Gaussian Splatting` `Neural Radiance Field` `Mixture of Experts` `Knowledge Distillation` `Image`

提出多视角3D对象移除的连续置信度建模与基于扩散的生成式置信度优化框架，并构建了全监督的CoRe-MV数据集。 创新点包括将对象移除视为连续置信度分布学习，离线重建认证的多模态置信度专家搜索，跨场景条件扩散模型蒸馏生成可靠置信度，以及全监督合成数据集的构建。 主要技术包括3D Gaussian Splatting初始置信度估计、NeRF重建认证、条件扩散模型（DDPM/DDIM）置信度生成、代理-全重建双阶段专家搜索，以及几何、光照、深度、可见度和多样性等可靠性线索融合。 使用自建CoRe-MV（50场景）进行训练和测试，并在Inpaint360GS（11场景）与SPIn-NeRF（10场景）上进行跨数据集验证。 与SPIn-NeRF、Weder、NeRFiller、Inpaint360GS、GOR-IS等5个基线对比，在三大基准上均取得PSNR、LPIPS、FID等指标领先，平均在Masked FID、Masked MAE和Warp Err. 上降低约20%，并在多视角一致性和视觉质量上显著优于对比方法。 局限性在于离线重建认证专家搜索仍需较大计算成本，对极端遮挡或复杂纹理的置信度估计可能受限，并且目前验证主要集中在合成数据和少量真实数据，泛化到更大规模或动态场景仍需进一步研究。

---

## 95. Errors Cascade but Answers Survive: Self-Exciting Error Dynamics in Mathematical Chain-of-Thought Reasoning

**arXiv ID:** 2612.11852 | [PDF](https://arxiv.org/pdf/2612.11852v1)

**作者:** Raj Firke `[一作]` (Red Hat), Dipesh Walte `[通讯]` (Brainchain)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Time Series` `Benchmark`

本文对链式推理（CoT）中逐步错误的时间依赖性进行统计量化，并通过控制性错误注入实验验证错误自激增的因果关系，同时探讨错误传播与答案存活之间的关系。 创新点在于：①首次以自回归(AR(1))框架量化CoT错误的自激增；②提出自激增比（η）作为可计算的步骤级诊断指标；③通过大规模多架构、多任务、多解码策略的实验验证其普适性；④发现尽管错误链可以“自我纠正”，仍有 11–13% 的“非真实桥接”现象。 使用的技术主要包括：AR(1) 二元时间序列建模、Hawkes过程对比、基于 LLM 的步骤级评估（LLM-as-judge）以及人类注释；实验中还利用了基于 Permutation 的显著性检验、Bootstrap 置信区间、注入式干预实验和逻辑/数学推理数据的对比分析。 使用的数据集包括：MATH（Level 4–5）、GSM‑8K、BBH（逻辑推理）以及 AIME 2026（防污染基准），并在 PRM800K（人类标注的 2535 条 GPT‑4 解决方案）中进行验证。 与独立误差模型、Hawkes 过程以及多种解码策略（贪婪、温度 0.7）比较，AR(1) 在 AIC/BIC、似然比检验等指标上显著优于独立模型，并在所有任务与模型中得到 1.4–3.0× 的自激增比；注入实验显示错误提升后链级错误率提升 1.4–2.5×，但 75–95% 的链仍给出正确答案；人类审计进一步证明 86% 的答案来自真实自我纠正。 局限性包括：①仅针对算术错误的注入实验，未涵盖逻辑/前提错误；②LLM‑as‑judge 的误报率高，需结合人类标注；③AR(1) 只捕获一次阶自激增，未模型更高阶或异质性；④实验多在数学/逻辑推理场景，缺乏对非结构化任务或隐藏推理链的验证。

---

## 96. Can Large Language Models Pilot UAVs? A Capability-Boundary Study

**arXiv ID:** 2612.11870 | [PDF](https://arxiv.org/pdf/2612.11870v1)

**作者:** Amara Dinesh Kumar `[一作]`, Amara Pavan Kumar `[通讯]`

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Benchmark` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Video` `Multimodality`

提出了 AeroLab benchmark，评估通用语言模型在无人机（UAV）控制环路中的闭环飞行能力，并与经典和学习型专家进行公平比较。 创新点在于：① 在单一冻结协议下统一评估低层控制和高层决策，揭示了“清晰度关键转弯”与“前沿吞吐”两大能力障碍；② 通过精细的控制拆分、延迟感知时钟和隐藏式检查评分，消除了模型与控制器的混淆；③ 发布可重现的多持有者接口与多工具适配器，使社区可自由使用自己的编码代理进行评测。 技术包括：基于 MuJoCo/MJX 的可微仿真、统一的形状速度控制接口、裁剪后的深度感知编码、暂停/实时/悬停计时协议、离散动作菜单、可追踪的模型上下文协议（MCP）以及多工具适配层。 使用四个现实启发式任务场景（桥梁检查、输电线检查、工业室内导航、灾后响应）和一套可调节难度的生成器，以及针对 OOD 传感器条件的附加测试。 评测方法：固定 130 运行（含 OOD ），对比五个策略（reactive、planner、BC、Inkling‑2、MiniMax‑M2.7）在同一接口、同一控制器下的成功率、进度、障碍通过率、能耗等。结果显示：规划器成功率 70.6% 的加权进度，LLM 仅 <10% 并在首个转弯即失败；前沿 LLM 在扩展实验中因吞吐瓶颈而未能到达障碍，说明模型规模并未突破障碍。 局限性：① 样本数有限（每世界 5 种种子），排名不稳定；② 只评估文本观察或单一深度轨道；③ 未包含 GPU 训练的 RL 专家与硬件实测；④ 计量成本与推理延迟在部分模型缺失；⑤ 前沿模型评估仅限严格单调用模式，未检验更高并行策略。

---

## 97. Spatiotemporal Synchronisation of an Onboard Multisensor System for Railway Perception and Mapping

**arXiv ID:** 2612.12579 | [PDF](https://arxiv.org/pdf/2612.12579v1)

**作者:** Yiqing Liu `[一作]` (University of Birmingham), Ning Zhao `[通讯]` (University of Birmingham)

**关键词:** `Robotics` `Autonomous Driving` `Pose Estimation` `Optimization` `Convolutional Neural Network` `Simultaneous Localization and Mapping` `Image` `Video` `Point Cloud` `Time Series` `Multimodality`

开发并验证了一套车载多传感器系统（相机、LiDAR、IMU、GNSS），通过GNSS参考的PTP时钟同步和时空关联实现列车感知与地图构建； 首次将轨道间距约束与轻量级跨模网络（LightCalibNet）相结合，利用多尺度匹配与置信度加权几何优化实现对LiDAR–相机外参的高精度自动微调； 使用Precision Time Protocol (PTP) 时钟同步、UTC时间映射、相机内参校准、双LiDAR GICP配准、轨道约束粗略外参初始化、LightCalibNet轻量级网络、FAST‑LIVO2 SLAM和姿态图优化等技术； 在KITTI、OSDaR23公开数据集以及现场约15公里铁路采集数据上进行评估； 在KITTI/OSDaR23上以随机扰动的外参为起点对比基线方法，LightCalibNet翻译MAE分别为0.57cm/1.72cm，欧拉角MAE分别为0.04°/0.09°，显著优于现有方法；现场时钟同步误差P95<2.4ms，LiDAR–相机关联误差约43–48ms，最终完成稠密彩色轨道地图； 未对整体轨迹和地图精度进行量化，动态采集下的外参漂移监测缺失；仅在单列车平台上验证，鲁棒性及跨平台适用性待进一步评估。

---

## 98. How Predictable Is Expert Routing in MoE Models?

**arXiv ID:** 2612.13265 | [PDF](https://arxiv.org/pdf/2612.13265v1)

**作者:** Daize Dong `[一作]` (AMD), Jiang Liu `[通讯]` (AMD)

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Mixture of Experts` `Text` `Multimodality`

本文研究Mixture-of-Experts（MoE）模型的路由可预测性，量化过去的上下文对未来专家激活的决定程度，并评估不同预测器对路由的捕获能力以及预测在专家预取、缓存和批处理中的实际收益。 创新点在于：①提出统一的“ceiling”和“captured share”框架，将路由预测延伸至未来步长；②利用分叉（forking）方法分离过去决定与未来采样产生的方差；③系统测评了16个MoE模型的路由记忆衰减和预测性能；④证明预测器仅能捕获约一半的下一步可预测性，且在批量场景中收益有限。 技术手段包括：分叉采样得到多条未来分支；方差分解与信息阶梯分析；训练线性、MLP、Transformer等四类预测器；使用事件级成本模型评估缓存与批处理收益；对专家预取和裁剪策略进行实验。 数据集：1000条多域多语言聊天提示（代码、对话、中英文指令、数学、医疗、结构化数据）用于评估，400提示子集用于训练预测器；实验覆盖16个MoE模型，参数规模从6.9B到355B。 性能比较：下一步ceiling约0.90，64步约0.18；最佳预测器在下一步捕获约55%（召回≈70%），随着步长增大性能显著下降；单用户慢链路下，基于16步预测的缓存可减少12–14%的解码时间；窗口预取相对更有效；在批量化场景中，预测带来的解码时间收益几乎为0。 局限性：①未来路由受未采样token影响，增加数据或模型容量无法显著提升捕获率；②预测器对训练阶段敏感，跨阶段迁移性能差；③缓存收益仅在单用户慢链路显著，批量化收益有限；④未对多用户、分布式调度等更复杂场景进行评估。

---

## 99. SuperZero: An AlphaZero Style Agent for Ultimate Tic-Tac-Toe

**arXiv ID:** 2612.11802 | [PDF](https://arxiv.org/pdf/2612.11802v1)

**作者:** Zamiul Rashid `[一作]` `[通讯]` (BRAC University), Zamiul Rashid (BRAC University)

**关键词:** `Machine Learning` `Reinforcement Learning` `Convolutional Neural Network`

在单台 GPU 工作站上从随机权重开始，训练了一个 AlphaZero 风格的 Ultimate Tic‑Tac‑Toe 代理。 提出了两尺度网络（细胞与局部棋盘）、混合对手训练与损失回顾策略，以及基于配对开局的评价协议。 采用深度残差网络（两尺度特征）、蒙特卡洛树搜索、损失回顾以及对手混合（包括公开的 AlphaZero 代理）进行训练。 使用自生成的游戏数据进行预训练，随后在训练过程中与固定混合对手（含公开代理、α–β 搜索、OpenSpiel 等）对战。 通过与五个无网络基线和先前训练线的比较，最终检查点在多次配对开局下至少取得 X% 的胜率，略优于旧线；与公开代理的匹配结果仍不确定。 仅完成一次训练与评估，匹配规模小、对手已知、计算不均衡、缺乏消融实验，对数值波动和实验不确定性敏感。

---

## 100. Proteus: A WebAssembly Analyzer Proved Sound Against Its Own Control-Flow Graph

**arXiv ID:** 2612.13519 | [PDF](https://arxiv.org/pdf/2612.13519v1)

**作者:** Ryan Williams `[一作]` `[通讯]` (Northeastern University), Ryan Williams (Northeastern University)

**关键词:** `Programming Languages`

构建了一个可执行的 WebAssembly 区间分析器，并在 Lean 4 上对其 CFG 构造器和解释器完成了机器可检查的完整声称性证明。 创新点在于：① 对可执行抽象解释器与实际 CFG 构造器之间的关系给出了完整的机器证明；② 采用模拟不变式结合结构化控制的分阶段构造器来对齐运行时与 CFG；③ 在证明过程中发现并修复了两个声称性错误。 技术手段包括 Lean 4 证明助手、SolidWasm 体系结构（解码、验证、执行、CFG 构造、求解器）、区间域、堆栈高度检查、求解器后置点证书、分阶段 CFG 构造和调用局部性定理。 使用的数据集包括：PolyBench/C（4.2.1-beta）应用程序与库、标准小型库（zlib、cJSON、picohttpparser、SHA‑256实现）以及 WebAssembly 规范测试集。 比较方法：对每个函数分别执行三个可执行前置检查（高度检查、求解器收敛、调用签名），并用动态包含性检查器验证实际执行是否落在分析器预测的区间内。实验结果显示，所有 PolyBench 与库函数均通过三项检查，覆盖函数在所有比较点均未出现不满足；未覆盖函数因高度检查失败而被排除；精度方面，约 90% 的本地事实被包含在区间内。 局限性包括：对解码器、验证器和 SolidWasm 解释器的实现细节信任；当分支丢弃操作数或跨调用修改全局时分析可能不安全（这些情况通过高度检查排除）；语义化 CFG 的求解器尚未完整覆盖；主机函数结束运行不在证明范围内；精度仅基于区间域，未提供更细粒度的分析。

---

## 101. LOD-Grasp: Language-Aligned Diffusion with Part-Orientation Conditioning for Task-Oriented Grasping

**arXiv ID:** 2612.13117 | [PDF](https://arxiv.org/pdf/2612.13117v1)

**作者:** Yupeng Zhou `[一作]` (Nankai University), Yongchun Fang `[通讯]` (Nankai University)

**关键词:** `Robotics` `Robotic Intelligence` `Large Language Model` `Diffusion model` `Image` `Text`

提出LOD-Grasp两阶段语言指导的6‑DoF抓取框架，联合控制工具的功能部件与抓取方向； 创新点在于用结构化部件‑方向描述学习可控抓取先验，并通过LoRA适配LLM实现自由语言对部件与方向的直接对齐； 采用条件扩散网络与方向引导、CLIP ViT文本编码、LoRA微调的LLM（如Qwen2.5）以及评估器对抓取候选进行评分； 使用POAGraspNet数据集，包含205个工具实例、140K条6‑DoF抓取，并标注任务对应的功能部件与语义方向； 与AnyGrasp、GraspGPT、ShapeGrasp、GRIM等基线在仿真和真实机器人上对比，LOD‑Grasp在POSR、OSR@30、TSR等指标上分别达到约89.9%、91.96%与83.04%，真实世界TSR高达90%，显著优于基线； 对语言多样性的泛化仍有限，长句或结构化不同的表达会导致性能下降，且模型仍需仿真预训练后才能迁移到真实环境。

---

## 102. Learning Heterogeneous Spatial Frequency Mappings for SAR-to-Optical Image Translation via Mixture-of-Experts Routing

**arXiv ID:** 2612.12350 | [PDF](https://arxiv.org/pdf/2612.12350v1)

**作者:** He Gao `[一作]` (Qingdao University), Ge Chen `[通讯]` (Ocean University of China)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Transformer` `Mixture of Experts` `Generative Adversarial Network` `Image`

本文提出一种名为CFMoE‑GAN的SAR到光学图像翻译框架，核心在于通过跨频率Mixture‑of‑Experts模块对SAR图像的低频与高频特征进行分离并动态路由到四种不同频率映射路径，结合结构先验引导和关系感知一致性损失，实现更精准的光学合成。 创新点包括：① Prior Guided Routing Bridge（PGRB）利用SAR结构先验通过空间仿射调制引导专家路由；② Cross‑Frequency Mixture‑of‑Experts（CF‑MoE）模块将低频、 高频分解后分配到L2L、L2H、H2L、H2H四条专用专家路径，采用宏观与微观两级稀疏路由；③ Relational Perceptual Consistency Loss（RPCL）通过冻结的DINO编码器提取多层特征并结合自相似关系，强化局部感知与全局结构一致性；④ 动态频率分解（DFAD）实现自适应低高频拆分。 技术实现：Swin Transformer编码‑解码器架构；动态频率分解DFAD；宏观跨频率MoE与微观子专家稀疏路由；共享专家提升上下文；Relational Perceptual Consistency Loss（MLPL+TARL）；GAN对抗损失、L1重建损失和HEV平衡损失；Adam+TTUR优化。 使用三大公开数据集：SAR2Opt（城市建筑、道路）、UNICORN（小目标与细节）、QXS‑SAROPT（港口、海岸）。 与十种基线（CycleGAN、Pix2Pix、CUT、Parallel‑GAN、StegoGAN、PCGL‑GAN、CDSOIT、E3Diff、cBBDM、CRDRS）在PSNR、LPIPS、DISTS、SAM、VIF等五项指标上进行系统对比。CFMoE‑GAN在所有数据集上均优于SOTA，特别在LPIPS、DISTS、SAM等感知与结构一致性指标上取得显著提升。 局限性：① 训练与推理成本高于传统GAN基线，参数量与算力需求较大；② 对高分辨率图像与跨域场景迁移的鲁棒性尚未充分验证；③ 依赖冻结的DINO预训练，对不同数据分布的适应性受限；④ 模型对极端噪声或极小尺度目标的处理仍有提升空间。

---

## 103. Robustness in Foundation Models

**arXiv ID:** 2612.12299 | [PDF](https://arxiv.org/pdf/2612.12299v1)

**作者:** Ghassan AlRegib `[一作]` (Georgia Institute of Technology), Mohit Prabhushankar `[通讯]` (Georgia Institute of Technology)

**关键词:** `Machine Learning` `Safty and Privacy` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Vision Language Model` `Adversarial Attack` `Multimodality` `Review/Survey Paper`

本文综述了基础模型（Foundation Models）在整个生命周期中的鲁棒性，提出了三大范式（先验鲁棒性、后验鲁棒性和后置鲁棒性）并给出统一框架。 创新点在于将鲁棒性视为生命周期的交互过程，并将“主要鲁棒性”和“次要鲁棒性”引入学习问题，从技术与社会技术维度双重阐述鲁棒性。 使用的技术包括自监督学习、Transformer 与多模态学习、任务特定头、对齐与表示编辑、红队攻击与可解释性工具等；同时强调学习目标、适配机制、透明度工具与治理流程的协同作用。 由于是综述论文，本文并未在单一数据集上进行实验，而是梳理了现有研究中使用的公开数据集（如ImageNet、COCO、LibriSpeech、OpenAI RLHF数据等）和评估指标。 文章并未开展原始实验对比，而是通过对比已有工作中的评估方法（例如准确率、鲁棒性曲线、公平性度量等）展示不同技术在鲁棒性方面的效果，指出目前缺乏统一的量化基准。 局限性包括：①未提供统一实验评测，依赖已有研究的结果；②鲁棒性框架仍停留在概念层面，缺乏可操作的标准化评估流程；③社会技术维度讨论较为宏观，缺少具体案例与量化分析。

---

## 104. Controlling Robot Behavior at Inference Time: Weights-based SAE Steering in Vision Language Action Models

**arXiv ID:** 2612.13645 | [PDF](https://arxiv.org/pdf/2612.13645v1)

**作者:** Sweta Jena `[一作]` (International Institute of Information Technology Hyderabad), Ponnurangam Kumaraguru `[通讯]` (International Institute of Information Technology Hyderabad)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Auto Encoder` `Video` `Text` `Multimodality`

本文提出了基于稀疏自编码器（SAE）的权重空间概念驱动方法，实现了VLA模型在推理时对执行速度等概念的精确控制。 创新点在于通过对FFN权重向量进行SAE分解，消除多义性，实现无需额外数据的概念放大/抑制。 采用Transformer MLP权重稀疏自编码器（Matryoshka SAE）、语言模型头投影、概念词典匹配与动态权重重构技术。 使用OpenVLA-Libero10模型在LIBERO-10长周期操作任务数据集上进行评估。 与提示式驱动和直接权重驱动基线对比，SAE驱动在“fast”概念下可将平均执行时间缩短0.5–1.42秒，且在部分强度下提升任务成功率；相较于基线，提示式会降低成功率。 局限在于概念可控性不对称——对“fast”的驱动稳定，但对“slow”仅在狭窄范围内可行；强度过大会导致行为失控；且整体行为改善幅度有限。

---

## 105. VAGA: Towards Scalable Subtask Supervision for Robot Foundation Models

**arXiv ID:** 2612.13611 | [PDF](https://arxiv.org/pdf/2612.13611v1)

**作者:** Zijing Hu `[一作]` (Zhejiang University), Kun Kuang `[通讯]` (Zhejiang University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Optical Flow` `World Model` `Video` `Image` `Multimodality` `Benchmark`

提出VAGA框架，对机器人视频进行两阶段子任务标注：先利用机器人各部件运动信号分割动作事件，再用VLM将动作事件聚合为子任务；同时构建VAGA-Bench基准并实现轻量级边界检测器VAGA-ABD。 创新点在于将子任务标注拆解为动作事件检测与聚合两步，利用视觉运动变化检测边界；引入多视角运动特征融合的边界检测网络；提供人类标注基准与轻量级端到端解决方案。 技术包括：基于Depth Anything V2的深度估计、Lucas–Kanade光流、CoTracker3手指关键点跟踪；多视角特征提取（ResNet50）、时序编码、边界概率预测；VLM (Gemini 3.8 Flash、Gemma 3.4B、FLUX.2-klein-base-4B、Qwen3.8-27B)用于指令生成与评估；使用多视角融合与动态窗口。 使用了150个机器人演示构成的VAGA-Bench，涵盖13个开源数据集（RoboTwin 2.0等），并在27,000条演示上评估高层策略、VLA模型、世界模型。 与Direct VLM、Refiner、RoboAtom-Anno、Flora等方法对比，VAGA在F1@0.3/0.5/0.7、mIoU均领先，最高F1@0.5 65.57%，mIoU 64.51%；在RoboTwin模拟中高层策略+VLA的任务成功率从35%提升到39%；在世界模型子任务预测成功率从88.6%提升到90.6%。 局限性包括：仍依赖多视角摄像头和手动标注构建基准，难以处理单目或缺失视角；边界检测精度受光照、遮挡影响；VLM生成指令仍可能出现歧义；轻量级边界检测器在复杂场景下的鲁棒性待验证。

---

## 106. E-CONAN for Textual Generative Models Evaluation, SAMER as a Case Study

**arXiv ID:** 2612.12570 | [PDF](https://arxiv.org/pdf/2612.12570v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language`

---

## 107. Contact as a Unified World-Model Interface for Humanoid Whole-Body Interaction

**arXiv ID:** 2612.12429 | [PDF](https://arxiv.org/pdf/2612.12429v1)

**作者:** Yifei Yang `[一作]` (Singapore Management University), Shengfeng He `[通讯]` (Singapore Management University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Transformer` `World Model` `Multimodality`

本文提出一种通过对机器人与环境的局部接触对进行编码的统一世界模型接口，用以实现全身交互的跟踪与学习。 创新点在于将不同场景（地形、静态场景、可移动物体）统一描述为接触对（contact token），并通过可微分的几何查询在接触前预见并通过梯度传递给策略，从而大幅提升训练效率。 使用了可微分的接触查询、Transformer/MLP世界模型、基于想象滚动的策略学习、以及在模拟器中训练的多模态奖励函数。 在OmniRetarget、GRAIL以及自构造的可移动场景（移动平台与箱子）三个数据集上进行实验。 与仅使用高度图、脚部/臀部高度清除或无几何信息的基线以及传统PPO进行对比。使用接触令牌的模型在所有数据集上取得最高成功率，OmniRetarget上达到56%（vs 38.6%）并且在等步骤或等时间下比PPO快10倍以上。 局限性包括：接触链（多物体间接触）未完整支持、实验仅在仿真环境验证、以及对真实硬件的完整迁移仍需进一步验证。

---

## 108. Type-Correct Is Not Enough: Lessons from Policy Monitors at WebAssembly Component Boundaries

**arXiv ID:** 2612.13498 | [PDF](https://arxiv.org/pdf/2612.13498v1)

**作者:** Ryan Williams `[一作]` `[通讯]` (Northeastern University), Ryan Williams (Northeastern University)

**关键词:** `Programming Languages`

实现并评估了基于Wasm接口类型的同签名监视器，用于在组件边界执行预期约束 提出了将声明式细化合同编译为Wasm组件的完整机制，并证明其安全性与可组合性 使用Wasm组件模型、WIT语言、Lean证明、Rust代码生成以及Wasmtime运行时 使用了两大WIT数据集：WASI能力接口和12个应用扩展接口的3,197个函数 通过实验测量了单调用约50 ns的开销、每字节约0.5 ns的增量，并与手写监视器和未监视实现进行对比 受限于仅支持第一阶、无资源、无异步、无负载的合同片段，以及对错误载荷和复杂类型的缺失

---

## 109. From the Inside Out: Realistic Finger Vein Generation via 3D Identity Modeling

**arXiv ID:** 2612.12451 | [PDF](https://arxiv.org/pdf/2612.12451v1)

**作者:** Yifan Wang `[一作]` (Southeast University), Alex Kot `[通讯]` (Shenzhen MSU-BIT University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Recognition` `Data Synthesis` `Diffusion model` `Image`

提出 VeinPose3D 框架，通过显式 3D 身份建模和可控采集模拟，结合 CycleBridge 影像扩散模型，生成逼真的近红外手指静脉图像，用于训练识别模型。 创新点包括：①将手部解剖结构与静脉网络联合建模，独立控制身份与采集姿态；②使用 CycleBridge 通过循环重构的真实图像配对无监督训练扩散模型，克服无对应实拍对的问题；③将区域约束与扩散细化结合，提升身份一致性与外观真实感。 技术手段包括：MANO 手部模型、基于 L‑系统的静脉分支生成、区域约束的 3D 生成与投影、采集参数模拟、CycleBridge（图像‑图像扩散桥）与对抗、循环一致、身份损失以及区域正则化；识别模型采用 ArcFace + ResNet‑100。 生成训练集使用 HKPU‑FV、PLUS‑FV3、FV‑USM 三大公开手指静脉数据；识别评估在 SDUMLA‑FV、UTFVP、MMCBNU_6000、THU‑FV3 四个真实数据集上进行；跨数据集泛化与 PLUSVein‑FR 的长期旋转实验亦做评测。 与 HKPU‑SynFV、Ou et al.、FVeinSyn 三种主流合成方法对比。实验显示在 1K 份身份、100 张样本/身份的合成数据上，细化后的识别模型在四个真实数据集上的 TAR@FAR=10⁻⁶ 均达到 92.97%，比仅用真实数据训练的基线高 22.21%。在跨数据集测试、长期旋转以及不同采集条件下亦保持显著优势。 局限性：①合成样本的同一身份内多视角相似，导致 intra‑class diversity 低于部分方法；②仍依赖手部模型与参数设定，对解剖异质性覆盖有限；③部分合成图像可能出现边缘膨胀、亮度不均等视觉伪影。

---

## 110. A Comparative Analysis of Few-Shot Learning Models for Text-Based Diagnosis of Crop Pests and Diseases in Ghana

**arXiv ID:** 2612.11748 | [PDF](https://arxiv.org/pdf/2612.11748v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 111. A Deterministic $O^*(2^{0.432838n})$ Algorithm for Subset Sum with Distinct Subset Sums

**arXiv ID:** 2612.13445 | [PDF](https://arxiv.org/pdf/2612.13445v1)

**作者:** Jesus Salas `[一作]` `[通讯]` (Independent Researcher), Jesus Salas (Independent Researcher)

**关键词:** `Data Structures and Algorithms`

提出了一种确定性算法，在子集和问题中若输入的子集和互不相同，则能在O^*(2^0.432838n)时间内判断是否存在目标和并返回对应子集； 通过构造单一素数支持的残差覆盖，利用Hamming球的性质与精确查找相结合，实现了比随机算法更优的确定性上界； 主要技术包括：签名表示（正负位掩码）、Hamming球的残差覆盖、素数筛选与分层计数、精确求和与整数乘除的快速实现（Harvey‑van der Hoeven 等），以及Lean证明框架下的可执行性验证； 论文未使用传统公开数据集，而是通过合成实例（如含57位整数、32个项目的批次）进行实验验证与比对； 与随机算法（0.3399n）和随机化签名算法（0.49998n）相比，该算法在确定性场景下实现了更低的指数（0.432838n），实验数据与理论上界一致； 当前方法依赖于子集和互不相同的强前提，若允许重复和，则需要进一步改进；此外，算法的常数因子与实现细节相关，实际性能受限于大整数运算和素数筛选的开销。

---

## 112. Scalable Simulation of Humanoid Walking on Sand with Learned Contact

**arXiv ID:** 2612.12146 | [PDF](https://arxiv.org/pdf/2612.12146v1)

**作者:** Mohammad Amin Nabian `[一作]` (NVIDIA), Sanjay Choudhry `[通讯]` (NVIDIA)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Convolutional Neural Network` `Tabular`

开发了一种基于神经网络的沙地接触代理（Neural Sand Contact），并用它替代粒子模拟，训练能够在沙地上行走的类人机器人策略，并实现从仿真到真实沙地的零经验转移。 创新点包括：①利用局部沙面升高图、进入物体的几何形状和最近运动历史来预测沙地的接触力上限；②用一个最大耗散求解器在这些上限内选择最小化体动能的接触力矩；③仅使用脚本化的MPM接触数据训练神经网络，避免了昂贵的完整仿真；④在仿真速度提升约两百倍的同时，保留了足够的物理精度，使策略在全粒子MPM和真实沙地上均能零经验转移。 使用的技术包括：材料点法（MPM）生成训练数据；卷积网络（CNN）更新沙面升高图；多层感知机（MLP）预测每个接触面元素的方向性力上限；最大耗散原理的Frank–Wolfe求解器计算最终接触力矩；基于Isaac Lab的PPO强化学习框架训练速度跟踪策略。 数据集：通过九类脚本化运动（落地、支撑、转向、拉出等）在MPM中生成42套记录（共约10,578个接触样本），涵盖平坦、斜坡、崎岖沙地以及机器人悬空的接触情况。 与传统的拟合RFT模型以及完整粒子MPM进行比较。Neural Sand Contact 将归一化力RMSE从68.6%降低到26.0%，在相同轨迹下误差减半；在全粒子MPM上训练的策略通过Neural Sand Contact 的模拟，仅耗费2 GPU‑小时即可达到与使用移动补丁MPM（120 GPU‑小时）相同的轨迹回报；在速度跟踪方面，Neural Sand Contact训练的策略在平坦、斜坡和未见过的崎岖地形上命令速度跟踪率分别为89–96%，略优于MPM训练策略（85–90%）。 限制包括：仅针对单一MPM求解器和一组沙子参数验证；训练种子样本有限（每种仿真仅3个随机种子）；评估仅限于6秒、坡度≤10°的控制场景，未量化更陡坡或自然地形的性能；求解器可能在非凸约束下无法保证全局最优；未来工作需扩展至多种颗粒材料、完整硬件定量评估以及模型架构的进一步消融实验。

---

## 113. Lost in the Sauce of Clutter: An Overlooked Gap in Multi-Modal Object Detection

**arXiv ID:** 2612.12120 | [PDF](https://arxiv.org/pdf/2612.12120v1)

**作者:** Jiasheng Shi `[一作]` (Cornell University), Bharath Hariharan `[通讯]` (Cornell University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Multimodality` `Benchmark`

提出了名为Lost-in-the-Sauce的基准数据集，用于评估视觉语言模型和目标检测模型在高度混乱场景中的对象识别与定位能力； 创新点在于同时考察视觉复杂度和语境期望两个维度，设计了包含正负样本的查询，揭示模型在混乱环境下的“失落”现象，并深入分析视觉编码器对周围杂乱影响的敏感性； 使用了多种视觉语言模型（Gemini 4、GPT‑6 Astra、Qwen3、LLaVA等）、专用检测器（SAM3、Detic等），并通过对比实验评估其在该基准上的定位F1； 数据集由369张真实世界高度混乱的图片构成，包含1,551个图像-对象查询，覆盖14类场景，且公开在HuggingFace； 与人类评测对比，最佳模型Gemini 4的定位F1仅为50.76%，远低于人类88.26%；实验还通过消除杂乱背景评估编码器对对象特征变化的影响，发现大部分模型对杂乱极度敏感； 局限性包括：基准主要聚焦单对象查询，未覆盖多对象互相干扰；模型评测受提示与推理设置影响，且缺乏对更大规模数据的验证；

---

## 114. Optimal Bounds for Sliding-Window k-Center

**arXiv ID:** 2612.12019 | [PDF](https://arxiv.org/pdf/2612.12019v1)

**作者:** Jeff Giliberti `[一作]` (University of Maryland), Morteza Monemizadeh `[通讯]` (Eindhoven University of Technology)

**关键词:** `Data Structures and Algorithms` `Optimization` `Time Series`

在滑动窗口模型下对k‑中心问题给出近似算法，并证明了相应的空间下界 1）首次将一般度量下的4+近似空间复杂度降低到O(k²logα)；2）证明4+近似需要Ω(√{kN})空间，说明平方根空间是最优；3）提出反向贪心扫描和块划分技术，显著减少了过期点导致的误差； 反向贪心扫描（从新到旧扫描）实现中心不被提前过期；稀疏扫描点集合与反向扫描结合进行截断；块式处理在每个块完成后执行反向扫描并预启动前向扫描，避免额外2r误差； 无实验数据，全部为理论证明与算法分析 与Cohen‑Addad等人先前的6+近似算法对比；相对6+改进为4+；相对传统的2+近似改为在O(k√(Nlogα))空间内实现；理论上证明在任意度量下空间上限与下界匹配，性能达到最优； 限制在距离或ACLE模型下；算法需要预知最大扩散比α；对于非离散距离空间的实际应用仍需实验验证；

---

## 115. Find, Fix, Reason: A Motion-Guided Agentic Framework with Reflective Verification for Traffic Accident Detection and Understanding in Low-Quality Videos

**arXiv ID:** 2612.12849 | [PDF](https://arxiv.org/pdf/2612.12849v1)

**作者:** Tianze Yu `[一作]` (Tsinghua University), Huaiyu Wan `[通讯]` (Beijing Jiaotong University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Anomaly Detection` `Object Tracking` `Object Detection` `Segmentation` `Graph Neural Network` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Prompt Engineering` `Video` `Image` `Text` `Multimodality` `Benchmark`

本文提出一种运动引导的代理框架，并通过反向验证实现交通事故检测与理解，针对低质量监控视频中的细微事件与分割/跟踪错误，利用图结构跟踪、候选生成、质量感知的轨迹重构以及多阶段视觉语言模型推理，形成循环的轨迹–推理反馈。 创新点主要包括：①将候选生成、轨迹重构与 VLM 推理统一到一个共享账本中，实现可回滚的 masklet–tracklet 结构；②引入质量感知轨迹重构 Agent (QTRA) 与可反思的推理 Agent (ARLA)，让推理过程主动纠错；③通过多种候选信号（MSTD、TOPR、TEOD）和图式扩展提升关注度；④将轨迹可视化与 VLM 交互，补充稀疏帧间运动信息。 主要技术包括：SAM3 框架的文本提示帧级分割；基于图的多目标跟踪与 masklet 关联；MSTD、TOPR、TEOD 的候选筛选；QTRA 的 VETR 与 Mask Verifier；ARLA 的 Accident–Mask Reasoner 与 Accident Frame Localizer；配合 Qwen3.8-Max 进行 VLM 推理；以及轨迹最小化色彩化的可视化生成。 实验使用 ACCIDENT 基准的 50 条视频子集（按质量与场景分层抽样），并保留原始标注与评测协议。 与 GLM‑5V‑Turbo、直接 Qwen3.8‑Max 以及 Tatematsu 等顶级方法对比，本文方法在 50 条视频上实现 ACC_S=0.8506，远超最强基线（0.6128、0.5973）；时间定位 0.9667、空间定位 0.8762、碰撞类型 0.7400，显著提升所有子指标。消融实验表明每个模块均对性能贡献显著。 局限性包括：对极差质量视频中的空间定位仍受帧间误差影响；碰撞类型识别仍有 26% 的错误率；依赖 VLM 的推理准确性，模型推理开销大；整体框架实现复杂，计算成本高；未来需进一步提升对非常差分辨率、遮挡严重场景的鲁棒性。

---

## 116. Three at a Time, in Linear Time: Trimodal Attention from the Kernelizable MLSVD

**arXiv ID:** 2612.12796 | [PDF](https://arxiv.org/pdf/2612.12796v1)

**作者:** Tom Lijding `[一作]` (Delft University of Technology), Kim Batselier `[通讯]` (Delft University of Technology)

**关键词:** `Artificial Intelligence` `Transformer` `Multimodality` `Benchmark`

提出了一种线性时间、内存的 trimodal attention block，能够在三模态之间学习三元交互。 核心创新在于利用 kernelizable multilinear SVD 的 primal 形式，避免构造 O(N^3) score tensor，保持 token 级输出并实现三元交互。 采用 primal‑dual KMLSVD、软化池化、数据依赖权重与线性 Hadamard 乘积等技术，实现 O(N) 计算和 O(N) 内存。 在合成的 TriParity 任务和公开的 CMU‑MOSEI 多模态情感分析数据集上进行评估。 与多种融合机制（MulT、MMT、TensorFormer、LMF 等）对比，Primal Block 在 TriParity 上在一层即可实现三元交互，且在 MOSEI 上与 MulT 等方法保持相同性能，显著降低了 fusion 阶段的 FLOPs（≈7×至48×）和内存（≈9×）。 仅在存在真正的三模态高阶交互且序列长的任务中才具优势，现有基准如 MOSEI 无法区分不同融合块；同时需要进一步验证在更复杂场景下的鲁棒性。

---

## 117. One-VIO: Intrinsics and Extrinsics Calibration-Free Learned Visual-Inertial Odometry for Any Lens

**arXiv ID:** 2612.12068 | [PDF](https://arxiv.org/pdf/2612.12068v1)

**作者:** Luca Di Giammarino `[一作]` (Sapienza University of Rome), Emanuele Giacomini `[通讯]` (Sapienza University of Rome)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Simultaneous Localization and Mapping` `Image` `Time Series` `Multimodality` `Benchmark`

提出一种从未校准状态开始，在线估计任意镜头的相机内参、相机-IMU外参，并实现视觉-惯性里程计的学习式方法。 ①使用从 10,892 条真实镜头标定中学习的先验来约束内参的模糊性；②设计一个一次性投影模型，能覆盖 180°+ 的视场；③在启动阶段利用陀螺仪先验估计焦距，并在后续滑动窗口优化中统一估计内参、外参和尺度。 深度可微分的束束调整、滑动窗口优化（GTSAM）、学习的更新算子、基于多角度渲染的训练数据、先验正则化以及陀螺仪约束。 七个公开数据集（EuRoC、TUM‑VI、UZH‑FPV、4Seasons、Hilti 2022、LaMAria、TUM RS‑VI）共 134 条序列，覆盖从标准到 195° 的全景镜头。 与 12 种传统与学习式 VIO 系统（DM‑VIO、ORB‑SLAM3、VINS‑Mono、OpenVINS、OKVIS2、Basalt、ROVIO、SVO Pro、DBA‑Fusion、DPVO、DROID‑SLAM、DroidCalib）在官方、零或推测的校准条件下进行对比。结果显示：①在官方校准下与最优系统相当；②在无校准下，能跟踪超过 200% 的序列，并在大多数数据集上排名第一或第二；③在大多数情况下鲁棒性更高，失败率最低。 1) 对极限平面或纯平移等关键运动仍存在内参模糊；2) 仍需滚动快门、尺度漂移等细节改进；3) 启动时间比大多数系统略长；4) 仅在 64 位 GPU 上高帧率实现。

---

## 118. Integrating Symbolic and World Model Planning via Learned Abstraction and Concretization

**arXiv ID:** 2612.12812 | [PDF](https://arxiv.org/pdf/2612.12812v1)

**作者:** Sungjin Park `[一作]` (Sogang University), Changjoo Nam `[通讯]` (Sogang University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `World Model` `Image`

提出一种将符号规划与冻结的潜在世界模型相结合的多阶段机器人操作框架。 通过学习抽象和具体化模块实现符号状态与潜在状态的双向映射，解决传统世界模型在多阶段任务中的顺序规划难题。 采用Transformer实现的抽象器与具体化器，结合冻结的JEPA-WM潜在世界模型和DINOv3视觉编码器。 在OGBench Scene和Cube-Triple仿真环境的数据集上进行训练与评估。 与JEPA-WM、LeWM、HWM、H-JEPA、WorldDP等平面与层级基线对比，成功率提升约20–33个百分点。 仅依赖预定义符号域，未在真实机器人上验证，且若潜在子目标不可达仍可能导致失败。

---

## 119. Mechanism-Aware Cognitive Recalibration for Cold-Start Cognitive Diagnosis

**arXiv ID:** 2612.12637 | [PDF](https://arxiv.org/pdf/2612.12637v1)

**作者:** Shanshan Wang `[一作]` (Anhui University), Xingyi Zhang `[通讯]` (Anhui University)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Contrastive Learning` `Text` `Tabular`

本文提出了一种名为MACR的机制感知零样本认知诊断框架，用以解决大模型在新题冷启动时的文本压缩和表面相似性偏差问题。 创新点包括：①使用连续学生锚点直接从历史答题日志中学习维度保持的学生空间，避免文本压缩；②将LLM语义先验转化为行为基准的测量变量并通过对比学习校准，消除表面相似性偏差；③引入并行形式可靠性推理，利用多种语义等价题型降低词义不确定性。 技术方法主要是：基于多维项目反应理论（MIRT）或神经认知诊断模型（NCD）的交互函数；使用LLM（默认Llama‑3.2‑3B‑Instruct）提取文本和知识概念的表示；通过注意力、MLP投影、对比损失（测量层与行为层）以及置信权重的可靠性加权来训练和推理。 实验使用了两个真实世界数据集：NIPS34（包含 948 题、86 概念）和 XES3G5M（包含 7,652 题、1,175 概念），两者均经过标准化处理后划分为冷启动测试集。 与传统的基于图的 TechCD、预训练语言模型 BERT/RoBERTa/BGE、LLM增强方法 KCD/LMCD 以及直接提示方法 Direct‑LLM 对比，MACR 在 AUC、ACC 和 RMSE 三个指标上均显著优于所有非 oracle 基线（例如在 XES3G5M 上 MIRT 版 AUC 提升约 4.5%，NIPS34 上 NCD 版 AUC 提升约 3.2%），并且在鲁棒性、可靠性和推理效率方面也优于现有方法。 主要局限包括：对生成等价题型的质量依赖较高，若生成不够语义等价可能导致可靠性加权失效；在极大规模学生群体下仍需一定的 LLM 编码开销；当前框架主要针对单一测验类型（如算术/代数）验证，跨学科或多模态题目尚未充分探索。

---

## 120. MARCO: Mission-Aware Runtime Conflict Resolution for Task-Dependent Multi-Robot Systems

**arXiv ID:** 2612.12560 | [PDF](https://arxiv.org/pdf/2612.12560v1)

**作者:** Thang Tran Viet `[一作]` (Vietnam National University), Nak Young Chong `[通讯]` (Japan Advanced Institute of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Computational Efficiency` `Graph`

提出了一种名为MARCO的两层框架，用于在多机器人任务调度中实现任务依赖感知的运行时冲突解决； 创新点在于将冲突解决与任务DAG耦合的执行图（disjunctive graph）结合，使得每一次冲突决策可以根据对剩余任务完成时间（makespan）的影响来评估；同时提出了MDGS（Multi-Branch Disjunctive Graph Search）方法，能够在有限搜索空间内评估等待、重路、协同清除等多种冲突解决策略； 使用了离线链式分支限界任务分配（Chain‑BnB）和在线MDGS，涉及任务图、执行图、分支限界搜索、最短路径、空间时间保留表等技术； 在四个室内环境（Room 1–Room 4）上使用人工设计和随机生成的任务集合（共84个任务，涉及2–6机器人），以及AI2‑THOR与真实TurtleBot 4机器人实验； 与五个外部基线（PathAware、CoordORU、PIBT、LaCAM、CCBS）以及三种局部启发式方法比较；MARCO在所有任务上都保持100%成功率，平均提高任务完成效率（success‑weighted efficiency）并相对降低任务完成时间（平均约8–11 %），计算时间仅为局部启发式方法的一半； 局限性包括：预测的剩余完成时间仅基于理想运动模型，未能保证最优性和终止性；搜索空间受限（S1‑S3），在大规模冲突组或多机器人环境下搜索耗时上升；离线分配不考虑在线运动冲突；对机器人速度、尺寸等假设较严格。

---

## 121. LeapBot-CE: Learning Cloud-Edge Interfaces for Asynchronous World Action Models

**arXiv ID:** 2612.13438 | [PDF](https://arxiv.org/pdf/2612.13438v1)

**作者:** Daojie Peng `[一作]`, Jun Ma `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Diffusion model` `Supervised Fine-Tuning` `Video` `Text` `Multimodality`

设计并训练了一套云-边缘异步行动模型接口，将云端视频模型的层级 KV 缓存压缩成规划令牌（token），由本地行动专家结合当前视觉与本体感知生成动作。 创新点包括：①通过规划令牌编解码器将 36 MB KV 缓存压缩至 0.34 MB（105×），保留对行动有效的信息；②采用“paired‑age”训练，使本地专家在云端表示出现时间滞后时仍能保持高质量动作；③在延迟达 D = 40（LIBERO）或 D = 80（RoboTwin）时保持 77.7 %/85.6 % 的同步成功率，并显著降低通信成本。 技术实现包括：预训练 5B 视频生成 backbone、SigLIP 视觉编码器、LoRA 微调、混合注意力的 World Action Model（WAM）、扩散式动作预测、规划令牌编解码器、paired‑age 损失函数、网络延迟评估与 RTX 4090D/Jetson Orin 硬件测评。 使用数据集：LIBERO（单臂语言驱动操控）、RoboTwin 2.0（双臂任务）以及 LeapBot‑CE 的抓取演示，并在真实机器人上进行验证。 与 FastWAM、StarWAM‑MoT、StarWAM‑SharedDiT、OpenWAM 等公开模型在同步与延迟环境下对比，取得显著优势：LIBERO D = 40 77.7 % 成功率、RoboTwin D = 80 85.6 % 成功率；压缩后 payload 105× 缩小；真实机器人带 0–400 ms 随机网络延迟时成功率从 95 % 降至 85 %，比 FastWAM 的 30 % 优秀得多。 局限性：仅在桌面抓取环境验证，移动机器人或动态场景未测试；依赖云端固定 backbone 权重，缺乏在线更新能力；需要足够网络带宽，极大延迟或低帧率摄像时性能下降；仅适用于已有的 WAM 结构。

---

## 122. OpenWAAM: an Open-Source Framework Linking Melt-Pool Physics, Part-Scale Thermal History and Robot Motion for Wire Arc Additive Manufacturing

**arXiv ID:** 2612.12145 | [PDF](https://arxiv.org/pdf/2612.12145v1)

**作者:** Achuth Chandrasekhar `[一作]`, Amir Barati Farimani `[通讯]` (Carnegie Mellon University)

**关键词:** `Computational Engineering, Finance, and Science` `Ordinary Differential Equation` `Time Series` `Mesh` `Tabular` `Physics Related` `Benchmark`

本文提出并实现了一个开源的Python框架OpenWAAM，将金属熔池、构件热历史以及机器人路径规划与动态耦合到一个统一的流程描述中，支持对WAAM工艺的多尺度模拟与验证。 创新点在于三大模型（自由表面熔池求解器、构件尺度热力学与固有应变模型以及柔性关节机器人动力学）通过标准接口实现双向耦合，并公开代码与测试，首次实现了在同一平台下实时共享工艺、材料、工件几何与时间信息。 技术上使用基于Numba加速的VOF流体求解、显式体积积分热传导、Goldak双椭圆热源、固有应变层化弹性分析以及PyBullet/URDF机器人动力学，配合逆运动学、路径规划与热源调度。 数据集主要来自公开的PIONEER WAAM仓库（32层钢壁实验）、NAFEMS WAAM基准壁实验、Hölscher等人的电流/电压记录、以及多条文献中报道的单珠熔池尺寸与焊接参数。 比较方法采用“盲测”与“校准后”两种方式，对温度、弯曲、弯曲应力、焊接电流与熔池尺寸等指标进行实验对比；性能方面，在四层壁温度预测误差≤14 K、单珠宽高误差≤18 %等指标达到或接近盲测通过，其他指标如缺陷指示器与畸变预测仍需校准。 局限性包括：熔池模型缺乏等离子体喷射与蒸发冷却导致峰值温度非物理；构件尺度热模型需拟合散热系数；缺陷指示器未能预测气孔等工艺缺陷；畸变模型仅在单壁与块体实验上校准，无法泛化；机器人动力学参数多为估计，未完成实验验证；最终的输出程序尚未在真实控制器上测试。

---

## 123. CLIC: Closed-Loop Iterative Communications for Split Inference

**arXiv ID:** 2612.13387 | [PDF](https://arxiv.org/pdf/2612.13387v1)

**作者:** Reachna Kim `[一作]` (CNAM), Nadjib Achir `[通讯]` (Inria)

**关键词:** `Networking and Internet Architecture` `Segmentation` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

提出了CLIC框架，实现设备与边缘服务器之间的闭环迭代特征传输，支持按需增量请求和自适应终止。 创新点在于将特征空间划分为四叉树结构，使用收益估计器根据已收到的信息动态选择最佳子区域进行细化，并将特征压缩与增量传输结合。 使用四叉树分块、TokenCompleter/ViT‑MAE完成模型、GainEstimator收益预测器、PCA+均匀量化+DEFLATE特征压缩、以及在VQA中使用的Nemotron‑Nano‑VL‑8B。 在Cityscapes语义分割、iSAID视觉问答以及COCO等数据集上进行实验。 与统一顺序、变异图、One‑step Oracle等基线对比，CLIC在7%特征量子传输下保留85% mIoU，文本引导在VQA存在检索任务时比均匀和注意力策略高出≈8% AUC；压缩方案可将负载压缩93%而mIoU仅下降0.5%。 局限包括：收益估计器仅基于一跳增益，未考虑长远规划；对不同任务的最优传输顺序需进一步研究；实验未考虑通信延迟和多区域并行请求的影响。

---

## 124. When Solver Progress Outruns Selection in Self-Evolving Agents

**arXiv ID:** 2612.12902 | [PDF](https://arxiv.org/pdf/2612.12902v1)

**作者:** ZhenDong Zhang `[一作]` (Phancy Group), Gang Xiong `[通讯]` (Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Optimization` `Knowledge Distillation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text`

本文通过自我进化的代理在生成候选轨迹后，利用可审计的后置证据来提升选择器的准确性，并首次揭示了在生成者进化过程中出现的验证平台（Verification Plateau）现象。 创新点在于提出Retrospective Verifier Distillation（RVD）——一种通过在候选池内对比已标签化轨迹来训练轻量级验证器，并结合门控更新和可放弃标记的机制，显著恢复因选择器失效而损失的准确率；同时引入冻结池诊断方法，用于区分生成器和选择器的瓶颈。 使用技术包括：Qwen3-8B 作为求解器和基准验证器；RVD 验证器为 16 层 LoRA 适配器（约 38M 可训练参数）；基于内部的 within‑pool ranking 损失训练；可审计证据策略 Φ；门控发展循环（gate）以及统计显著性检验。 实验数据集包括 AppWorld（API 交互任务）、LiveCodeBench（可执行代码任务）和 SWE‑bench Verified（仓库修复任务），每个数据集均使用固定的 240/300/500 任务面板。 与静态自检、Weaver、V‑STaR、Pairwise prompted selector、闭合 GPT‑5.5 judge 等基线相比，RVD 在冻结池上实现了 4.7（AppWorld）和 4.1（LiveCodeBench）点的显著提升，覆盖率不变，接近 GPT‑5.5 判断器的性能，并在与求解器进化配合时获得最高的最终准确率。 局限性包括：只能恢复已存在但未被选择的正确轨迹，无法生成缺失的候选；对可审计证据的依赖需要为每个基准单独设计和验证证据策略；在证据稀缺或判定不确定的场景下，RVD 的收益会显著下降。

---

## 125. Towards More Robust Representations for Low-Resource Clinical Diagnosis: Parkinson's Disease Detection as a Test Case

**arXiv ID:** 2612.13023 | [PDF](https://arxiv.org/pdf/2612.13023v1)

**作者:** Mhd Adnan Albani `[一作]` (Independent Researcher), Riad Sonbol `[通讯]` (Higher Institute for Applied Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Representation Learning` `Convolutional Neural Network` `Contrastive Learning` `Supervised Fine-Tuning` `Image` `Biomedical Data`

在低资源环境下，结合自监督对比学习与对抗主体不变训练，构建鲁棒的表征，用于帕金森病手写图像的分类； 创新点在于将SimCLR与梯度反转对抗学习相结合，抑制个体差异，显著提升少样本下的诊断准确率； 采用SimCLR对比学习、自监督预训练、梯度反转对抗训练、Inception‑style 编码器以及三种微调策略； 使用NewHandPD手写图像数据集，包含66名受试者共九幅手写图像； 通过与不含对抗学习的基线和现有SOTA（96%）对照，采用头部冻结、全微调与预热三种策略，最终实现98.18%准确率，优于SOTA 2个百分点； 局限性包括仅在手写帕金森检测任务上验证，缺乏跨数据集和跨疾病的泛化评估，对抗训练参数敏感，并未充分探究对设备差异或噪声的鲁棒性。

---

## 126. The complexity of causal distance between randomized computations

**arXiv ID:** 2612.12708 | [PDF](https://arxiv.org/pdf/2612.12708v1)

**作者:** Sebastian Ben Daniel `[一作]` `[通讯]` (Ben Gurion University), Sebastian Ben Daniel (Ben Gurion University)

**关键词:** `Computational Complexity`

论文研究了两条随机程序在相同公平比特输入下的因果距离，并证明在多种程序表示（精确平衡布尔函数、决策树、AC⁰[2]电路等）上计算该距离在给定固定或 1/N 间隙下是 PSPACE‑完全的；同时给出了距离与公开硬币协议价值之间的线性关系，并给出随机可满足性问题的精确距离表达式。 创新点在于提出并利用“因果耦合”与“可加检查”的概念，构造了能把任何公开硬币协议的接受概率压缩为两个平衡程序距离的“值编译器”；利用地址引理和多阶段指纹化实现了低度稀疏多项式的距离硬化；以及通过构造可满足性问题的精确身份，将 1/4 的差距提升为 PSPACE‑难度。 核心技术包括：
- 递归的因果耦合公式（自动化树的子树 Hamming 最小化），
- 通过可加（affine）协议检查和共享信息的公币协议，
- 迭代指纹化和多重哈希实现高概率颜色区分，
- 通过构造决策树、OBDD 以及 AC⁰[2] 结构实现对不同程序形式的精确化距离计算。 本研究为理论分析，未使用任何实验数据集；所有结果均为证明性和构造性算法，适用于任意给定程序的编码。 由于研究对象为理论计算复杂度问题，未进行实验对比；通过构造证明，作者展示了在固定或 1/N 间隙下距离判定的硬度与 PSPACE 完备性之间的关系，并给出了在公开硬币协议中如何从协议值得到距离的精确线性公式。 局限性包括：
- 仅对平衡程序得到硬度结果，非平衡情况仍未完全解析；
- 逆向 OBDD 的固定间隙判定仍处于 PSPACE‑完全；
- 结果依赖于特定的间隙大小（γ < 1/2 或 1/N），对更细微的阈值尚未确定；
- 论文给出的构造对程序规模和门数量有多项式限制，未讨论在更广泛的电路模型（如 NC¹）下的适用性。

---

## 127. Which Mandarin Speakers Should Validate a Dialect Detector? Estimating Local False Alarms at a Fixed Recall

**arXiv ID:** 2612.12657 | [PDF](https://arxiv.org/pdf/2612.12657v1)

**作者:** Qiyang Sun `[一作]` (Imperial College London), Björn W. Schuller `[通讯]` (Imperial College London)

**关键词:** `Sound` `Recognition` `Transformer` `Supervised Fine-Tuning` `Audio`

提出并实现了一个说话人无关、固定召回率的验证协议，用于评估多方言检测器在检索地方方言时的误报率差距。 创新点包括：① 说话人分层交叉验证与阈值锁定；② 通过比较本地与跨地区普通话误报率揭示验证偏差；③ 发现训练负样本分布可逆转误报差距；④ 证明仅需15–30名本地区说话人即可获得比全跨地区样本更低的误报估计误差。 使用的技术包括：HuBERT‑Large fine‑tuning作为方言检测器、Qwen3‑ASR 的线性二分类探针、说话人层级自助抽样评估、阈值锁定与误报率计算、MAE 误差度量。 数据集为 KeSpeech，包含标准普通话与 8 个地方方言的读音录音，约 44k 条录音、2k 说话人，其中 859 说话人提供了方言与普通话双标签。 与全跨地区验证、混合验证以及本地验证三种方式比较，结果显示本地验证在 50% 召回率下误报差距可高达 26.2 个百分点，MAE 最低约 4–6 个百分点；本地验证在 15 名说话人时已超过全跨地区样本的性能。 局限性：仅基于读音数据；只评估两种检测器（HuBERT 与 Qwen3）；只涉及 8 种方言且缺乏自发语料；跨地区验证与实际部署环境的差异可能导致误报估计不完全适用。

---

## 128. A Robust Pipeline for Polycube Segmentation of Meshes with Arbitrary Genus

**arXiv ID:** 2612.12154 | [PDF](https://arxiv.org/pdf/2612.12154v1)

**作者:** Bas Paardekooper `[一作]` (Netherlands Aerospace Centre), Kevin Verbeek `[通讯]` (TU Eindhoven)

**关键词:** `Computational Geometry` `Segmentation` `Mesh`

本文提出了一套完整的流水线，能够为任意 genus 的闭合网格生成有效的多面体格子分割。 创新之处在于引入了骨架循环结构，将网格骨架与多面体格子对应，并通过正交骨架循环结构实现可验证的轴标签分配，保证最终分割合法。 主要技术包括改进的曲线骨架算法用于骨架化、基于正交图形化的边缘标签化（含分割与合并操作）、利用正交实现构造多面体格子、以及后期通过 DualCube 进行细化和改进。 实验使用了 Snoep 等人公开的 336 个高 genus 网格数据集，顶点数从 22 到 281281，genus 从 1 到 176。 与 PolyCut、FBL、EvoCube、MBL 等现有方法比较，本文流水线在有效分割率上提升至 95.5%，高于第二名 72.3%，整体运行时间约 7.6 小时，速度与现有方法相当，骨架化阶段为主要瓶颈。 局限性包括骨架化步骤有时会失效或耗时长、生成的循环可能过长导致分割扭曲、完成阶段的简单拓扑扩展可能产生螺旋或扭曲，整体质量仍低于最优方法，需要进一步优化骨架化与完成策略。

---

## 129. Shadows Bypassing the Perimeter: An Empirical Study of an Unauthorized LLM Agent Deployment and Privilege Abuse in AI4Science HPC

**arXiv ID:** 2612.13458 | [PDF](https://arxiv.org/pdf/2612.13458v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Cryptography and Security`

---

## 130. Unlocking Global Latent Workspaces at Scale for Naturalistic Multimodal Datasets

**arXiv ID:** 2612.13190 | [PDF](https://arxiv.org/pdf/2612.13190v1)

**作者:** Roland Bertin-Johannet `[一作]` (CerCo), Rufin VanRullen `[通讯]` (ANITI)

**关键词:** `Artificial Intelligence` `Representation Learning` `Transformer` `Vision Language Model` `Multimodality`

---

## 131. AGT: Amodal 4D Reconstruction from Obstructed Driving Videos

**arXiv ID:** 2612.12136 | [PDF](https://arxiv.org/pdf/2612.12136v1)

**作者:** Bodong Bi `[一作]` (University of Michigan), Zhiwen Fan `[通讯]` (Texas A&M University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Depth Estimation` `Generation` `Transformer` `Diffusion model` `Video` `Image` `Point Cloud`

提出了一种能够在存在挡板、反射等遮挡的真实路面视频中进行一次前向推断的全4D高斯场景重建模型（Amodal Gaussian Transformer），并将生成的未观测区域通过扩散模型完成补全。 创新点包括：1）将遮挡区域与可见区域区分开来，采用遮挡注意力掩蔽和教师深度蒸馏实现无遮挡几何恢复；2）利用观测性传播仅在已观测像素上训练外观；3）在未观测区域使用生成式补全并将其整合回高斯场景；4）构建大规模的“真实遮挡”数据集（1,178层遮挡），实现从互联网dashcam视频到可训练配对数据的端到端流水线。 技术手段包括：Vision Transformer（VGGT）骨干、3D/4D高斯云、Masked Self‑Attention、教师蒸馏、观测性传播、FLUX.1 Fill扩散补全、LoRA微调、光流/相机位姿估计、深度与运动预测。 使用了Waymo、nuScenes、Argoverse2等官方仿真数据集做训练与基准评估；还构建了基于互联网dashcam的遮挡层数据集；在MM‑AU、BDD100K等真实道路视频上做定性验证。 与多种基线（DGGT、STORM、Depth Anything 3、Instant NuRec、DC‑Gaussian、RIDE‑Splat、3DGS、PVG、Deformable‑GS）进行对比。实验显示在完整帧、可见区域和未观测区域的PSNR/SSIM/LPIPS/Depth误差均优于所有基线，尤其在高遮挡比例下提升约3–5 dB；在闭环仿真中，基于本方法的场景与标准NuRec参考场景的偏差更小、相关性更高。 局限包括：对夜景的处理仍不充分；动态物体（行人、车辆）在遮挡下运动估计仍不稳定；无法完美恢复被遮挡区域内靠近挡板的动态对象，导致在极端安全关键情境下性能受限。

---

## 132. Sparse Gradient Merging for Test-Time Adaptation of Vision-Language Models

**arXiv ID:** 2612.12865 | [PDF](https://arxiv.org/pdf/2612.12865v1)

**作者:** Nicolas Richet `[一作]` (ÉTS Montreal), Eric Granger `[通讯]` (ÉTS Montreal)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Transformer` `Vision Language Model` `Contrastive Learning` `Prompt Engineering` `Image`

提出了一种测试时稀疏梯度合并（TTSGM）方法，利用多种文本模板的梯度信息在 CLIP 视觉编码器中选取稀疏参数并更新，以实现零样本下的分布迁移自适应。 创新点包括：①基于梯度幅值的稀疏参数选择与基于梯度符号的更新方向，显著降低噪声影响；②在梯度层面聚合多模板信息，获得更稳健的更新决策；③无需额外适配器或低秩模块，保持模型结构简洁且内存占用低；④使用静态稀疏掩码在一次自适应周期内保持一致，避免动态选择的计算开销。 主要技术：梯度归一化与块级 Top‑k 选择、符号更新（sign‑SGD）、多模板梯度合并（平均幅值与符号）、转导式伪标签损失、ViT‑B/32 CLIP 预训练、批量转导式（episodic）测试时自适应。 实验数据集包括：CIFAR‑10、CIFAR‑100、CIFAR‑10.1、CIFAR‑10/100‑C、TinyImageNet‑C；以及十个细粒度分类数据集：FGVC Aircraft、Caltech101、StanfordCars、DTD、EuroSAT、Flower102、Food101、OxfordPets、SUN397、UCF101。 与 CLIPArTT、TENT、WATT、LoRA、DoRA、TPT 等现有方法对比，TTSGM 在所有自然图像与合成噪声、细粒度分类基准上均取得领先；在 CIFAR‑10/100‑C、TinyImageNet‑C 上相对 CLIP 零样本提升约 1.9%–3.3%，对 WATT 的平均提升约 0.92%，细粒度任务平均提升约 3.90%。 局限性：①依赖转导式伪标签，若伪标签噪声严重（如高分辨率细粒度任务）可能导致性能低于零样本；②仅适用于批量转导式（episodic）自适应，无法直接应用于持续或流式测试；③静态掩码在极端分布漂移时可能不足以捕捉新特征；④需要多模板支持，若模板数量不足或模板不匹配可能影响聚合效果。

---

## 133. Poisoning Multimodal RAG Through Visual Content Alone: Attacks, Analysis, and Defenses

**arXiv ID:** 2612.12639 | [PDF](https://arxiv.org/pdf/2612.12639v1)

**作者:** Rujin Liang `[一作]` (Southwestern University of Finance and Economics), Xin Miao `[通讯]` (Nanjing University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Adversarial Attack` `Retrieval` `Transformer` `Large Language Model` `Vision Language Model` `Retrieval-Augmented Generation` `Image` `Text` `Multimodality` `Benchmark`

设计并实现了仅基于视觉内容的多模态检索增强生成（RAG）知识中毒攻击 Vis‑Poison，并构建了自动化多代理框架实现局部图像编辑； 创新点在于首次提出纯视觉的中毒攻击方式、基于知识‑aware 的评估框架、创建 VEF‑Bench 视觉事实辨别基准，并将视觉事实辨别用于防御； 使用多代理（Planner、Editor、Verifier）框架、CLIP/SigLIP 等共享嵌入检索、梯度提升检索相似度、Gemma、Qwen、Claude、GPT 等 MLLM 进行生成与验证； 使用 WebQA、COCO、Flickr30k 作为知识库和图像数据集，构建 1,260 对事实/反事实图像对，检索规模从 1K 延伸至 30K； 在黑盒下端到端攻击成功率超过 53%，灰盒可达 76%；六种大型语言模型在对照未中毒与文本中毒基准中表现一致；视觉事实辨别 F1 约 48%，仅为文本 68%；在多模态 RAG 任务中，基于视觉事实辨别的防御可将攻击成功率从 56% 降至 33%； 局限包括视觉事实辨别能力仍显不足、对图像压缩和质量敏感、现有图像检测器对视觉编辑难以检测、需高算力和手工调参、对新兴图像生成模型的鲁棒性尚未充分验证。

---

## 134. NAGDiff: Pixel-Space Diffusion with Null-Space Guidance and Adaptive Token Granularity for Image Super-Resolution

**arXiv ID:** 2612.12848 | [PDF](https://arxiv.org/pdf/2612.12848v1)

**作者:** Hao Chen `[一作]` (Nanjing University of Science and Technology), Jiangxin Dong `[通讯]` (Nanjing University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Transformer` `Diffusion model` `Image`

提出NAGDiff两步像素空间扩散框架：先构造结构锚点再进行null空间引导的细节重构，实现感知真实与结构保真并存的SISR； 创新点包括：1) Null-space Guided Flow Matching（NGFM）约束重噪扰动在观察支持方向内；2) Adaptive Token Granularity（ATG）根据预测重构收益动态分配细粒度token并保留全局粗粒度流；3) 分离的分布匹配与语义蒸馏监督（DMSD），分别采用对抗式分布对齐与冻结教师的语义指导； 使用的技术：像素空间扩散（DiT backbone）+LoRA微调；null空间引导的重噪；自适应token粒度与非对称自注意；分布–语义优化（adversarial + teacher-guided distillation）；文本描述生成（LLaVA）用于训练； 训练数据：LSDIR + Real-ESRGAN生成的LQ-HQ对；测试数据：RealSR、DrealSR、RealPhoto60、ScreenSR、MobileSR-278（自采集）; 与FaithDiff、DiT4SR、OSEDiff、TVT、PiSA-SR、VOSR、GDPO-SR、CODSR、StrSR等方法在无参考指标（MUSIQ、MANIQA、CLIPIQA+、NIQE）上均优于对手，部分参考指标略低；整体提升了感知质量与结构保真； 局限性：对参考相似度指标仍有提升空间，需进一步平衡感知与重建精度；对极端噪声或未知退化的鲁棒性待验证；模型训练需要冻结教师和额外对抗监督，部署成本相对较高。

---

## 135. Adaptive Traffic Signal Control at the Pingit Intersection: A Comparative Study of Deep Q-Network and Deep Deterministic Policy Gradient Methods

**arXiv ID:** 2612.12362 | [PDF](https://arxiv.org/pdf/2612.12362v1)

**作者:** Muchammad Daniyal Kautsar `[一作]` (Universitas Gadjah Mada), Syukron Abu Ishaq Alfarozi `[通讯]` (Universitas Gadjah Mada)

**关键词:** `Artificial Intelligence` `Autonomous Driving` `Optimization` `Reinforcement Learning` `Image` `Video` `Time Series` `Tabular`

研究了印尼雅加达Pingit交叉口的交通灯控制问题，比较了离散动作的DQN与连续动作的DDPG两种深度强化学习算法在高保真微观仿真环境中的表现。 系统量化了价值基与策略基DRL架构在吞吐量与公平性之间的固有权衡，并首次提供了实证基准验证两种算法在实际交通流下的不同优势。 采用SUMO微观仿真、YOLOv8车辆检测、经验回放、目标网络以及深度Q网络和深度确定性策略梯度两大DRL框架。 使用了三天（2023年8月15-18日）公共CCTV录像中提取的车辆计数数据，经过YOLOv8 fine‑tuned后得到高精度交通流量数据集。 通过平均排队长度、平均延迟和通过量等指标与固定时序基线对比，发现两种DRL均可将排队长度最高降低21%，DDPG在主干路实现最高吞吐，DQN在支路实现更公平的服务。 仿真简化（无变道、统一车辆模型）导致与真实交通的可迁移性受限，且在低流量时段对比优势不显著。

---

## 136. SDVIFusion: Visible-Only Infrared-Visible Image Fusion for Scalable Downstream Tasks

**arXiv ID:** 2612.12813 | [PDF](https://arxiv.org/pdf/2612.12813v1)

**作者:** Meng Ma `[一作]` (Kunming University of Science and Technology), Minghong Xie `[通讯]` (Kunming University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Segmentation` `Object Detection` `Convolutional Neural Network` `Graph Neural Network` `Multimodality` `Image`

提出SDVIFusion框架，在仅可见光输入下通过语义图神经网络推断区域级伪红外特征，实现可见光+伪红外融合，并支持可扩展下游任务的持续学习。 创新点包括①利用实例级语义关系构建图神经网络，实现语义驱动的伪红外推断；②设计共享知识与任务特定偏差的持续融合适配机制，既保持基底融合质量，又能在不增量训练历史数据的前提下完成多任务迁移。 核心技术包括Mask R‑CNN实例分割、语义图神经网络(GNN)、伪红外推断网络(SPIN)、任务控制融合网络(TCFN)、任务特定残差生成(TRG)以及弹性权重约束(EWC)用于防止灾难性遗忘。 实验使用FLIR与MSRS数据集评估融合质量；使用M³FD、FMB、VT5000分别进行目标检测、语义分割和显著目标检测；对比基线生成器PID、全模态方法及最新缺失红外融合方法。 在PSNR、SSIM、VIF、Qabf、Qcb等指标上，SDVIFusion在缺失红外条件下与全模态方法相当，优于MagicFuse、DCMIF等缺失红外方案；在连续任务适配上，相比传统累积联合训练保持了高可塑性和稳定性，且参数增量仅为每任务0.5 KB。 局限性包括对实例分割质量敏感；伪红外推断受语义先验限制，在极端多样化热场景下可能不足；缺乏对长时序、跨域场景的大规模验证。

---

## 137. Flexible Neurosymbolic Inference via Multiple Bayesian Network Factorizations

**arXiv ID:** 2612.12455 | [PDF](https://arxiv.org/pdf/2612.12455v1)

**作者:** Zsolt Zombori `[一作]` (KU Leuven), Luc De Raedt `[通讯]` (KU Leuven)

**关键词:** `Artificial Intelligence` `Autonomous Driving` `Transformer` `Image`

提出 Distribution Transformer（DF），一种多因子化贝叶斯网络与共享 Transformer 结合的神经符号推理框架，能够在不依赖单一因子化的前提下进行可扩展且高效的概率推理。 创新点包括：① 同时学习并对齐多种贝叶斯网络因子化，使模型能针对不同查询采用最优推理路径；② 采用单一掩码 Transformer 作为所有条件概率函数的统一估计器，促进因子化间的知识迁移；③ 设计多项训练目标（监督、背景知识一致性与因子化对齐）并提出 Libra 与不一致损失以抑制训练中的偏差。 核心技术：贝叶斯网络因子化、共享掩码 Transformer（Masked Transformer）、约束一致性损失（Inconsistency / Libra）、对齐 KL 损失、采样与 Beam Search、背景知识编码（条件概率与独立性）。 使用了视觉数独（4×4 与 9×9）和 RSBench 的 BDD‑OIA 多标签自动驾驶数据集，训练时仅观测部分符号变量（如动作标签）并利用背景知识推断隐藏概念（如对象）。 与现有 NeSy 方法（NeuPSL、A‑NeSI、DeepSoftLog、PNP、BEARS、NeSyDM 等）对比，DF 在 9×9 视觉数独上实现了 95.35% 的最高准确率；在 4×4 任务中取得 95.35% 与 67.30% 的显著提升；在 BDD‑OIA 上实现了动作 mF1 最高 65.12%、对象 mF1 最高 27.18%，并将对象预测的 ECE 降至 8.12%，显著优于基线。 局限性：① 训练与推理均需采样，内存开销随变量数和背景知识复杂度上升；② Beam Search 近似会引入额外偏差；③ 当前仅支持离散（分类）符号变量，无法直接处理连续变量；④ 引入新变量或查询时需重新训练整个系统。

---

## 138. SimNet++: From Real Captures to Physically Interactive Worlds

**arXiv ID:** 2612.13621 | [PDF](https://arxiv.org/pdf/2612.13621v1)

**作者:** Quan Meng `[一作]` (Technical University of Munich), Angela Dai `[通讯]` (Technical University of Munich)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Vision Language Model` `Contrastive Learning` `Image` `Point Cloud` `Mesh`

构建了一个基于 ScanNet++ 的可编辑、物理可交互场景程序数据集，记录了真实空间中的小物件、可动部件和杂乱摆放，并提供了对象、关节、材质和物理属性的细粒度注释。 创新点包括：①利用多模态 LLM 代理团队协同生成可重用的对象程序；②提出了面向部件的几何对齐与局部非刚性修正；③设计了观察驱动的物理精炼流程，结合视觉、几何和物理检查，解决对象间穿插、失稳与关节运动冲突。 技术方法包括：多模态 LLM 代理、DINOv3 像素描述符匹配、Blender+MuJoCo 场景编译、逆光照调优、基于 B‑spline 的局部几何修正、接触二次规划（QP）进行碰撞修复、物理仿真验证。 使用 ScanNet++ 作为原始数据源，生成了完整的 Scan 数据集；对比实验中还使用了 ReplicateAnyScene、WorldSculpt、ProcTHOR‑10K、SAGE‑10K、SceneSmith 等基线。 通过 PSNR、SSIM、LPIPS、Chamfer 距离、Depth 匹配、穿插率、稳定性等指标评估，所提方法在视觉质量、几何精度和物理交互性方面均优于基线，能够恢复更高密度、更丰富可动关节且穿插率低于 1%，存储体积仅 5 MB/场景。 局限性在于物理属性（质量、摩擦等）是推断而非真实测量，且依赖 LLM 代理与大量算力，可能在极端杂乱或高度动态场景下产生误差；对细粒度碰撞与关节约束的处理仍受模型表达和计算资源限制。

---

## 139. CISMix: Channel-Independent Encoding and Support-Aware Channel Mixing for Irregular Time Series Forecasting

**arXiv ID:** 2612.13503 | [PDF](https://arxiv.org/pdf/2612.13503v1)

**作者:** Shusen Ma `[一作]` (University Of Science And Technology Of China), Yun-Bo Zhao `[通讯]` (University Of Science And Technology Of China)

**关键词:** `Machine Learning` `Time Series` `Biomedical Data` `Tabular` `Sequential` `Electronic Health Records` `Benchmark`

提出了CISMix模型，利用通道独立编码与支持感知通道混合实现不规则多变量时间序列的预测； 创新点在于在趋势和细节分支中保留每个估计的时间支持信息，通过支持感知的发送者-接收者机制，决定何时共享水平、斜率以及局部波动； 采用多尺度局部线性趋势拟合、基于高斯核的细节编码、支持矩阵调制的通道混合、门控的消息传递以及查询条件的读取器； 使用四个公开基准（HumanActivity、USHCN、PhysioNet 2012 Challenge、MIMIC‑III）以及一组动脉斑块预测数据集； 与14种现有方法对比，CISMix在所有基准上均取得最低的MSE和MAE，且推理内存和运算成本低于大多数竞争模型； 局限性包括对极端缺失的通道预测仍有挑战、对采样时序假设敏感、模型复杂度相对较高、缺乏对非线性动态的深入探索和跨域泛化验证。

---

## 140. End-to-End Secure Aggregation for Lightweight signSGD Federated Learning

**arXiv ID:** 2612.13095 | [PDF](https://arxiv.org/pdf/2612.13095v1)

**作者:** Hyeong-Gun Joo `[一作]` (Hanyang University), Dong-Joon Shin `[通讯]` (Hanyang University)

**关键词:** `Machine Learning` `Federated Learning` `Safty and Privacy` `Image` `Benchmark`

构建了一个端到端的安全聚合框架，用于在基于符号梯度的联邦学习中直接评估多数投票（MV）多项式，只泄露最终聚合符号，隐藏所有中间值。 创新点包括：① 采用分层单轮安全乘法架构，显著降低在线通信量和交互轮数；② 引入基于 MDS 码的错误纠正与缺失恢复机制，支持用户下线与恶意篡改；③ 在诚实多数前提下实现信息理论隐私，兼顾效率与鲁棒性。 使用技术主要有：Shamir 共享、离散对数安全的 DN 乘法、BTE 乘法、MDS 码错误纠正、Fermat 小定理构造 MV 多项式、信息理论安全证明。 实验数据集包括 MNIST、FMNIST 与 CIFAR‑10，使用 100 名非 IID 客户端进行多轮训练。 与 Hi‑SAFE 基线比较，单轮方案在在线通信上降低 87.2%–97.4%，交互轮数从 6 轮压缩到 1 轮；在混合下线与篡改场景下，准确率提升 6%–23%（最高 23.43%），保持与无错误情况相同的学习轨迹。 局限性包括：只满足半诚实、诚实多数的安全模型；每轮安全聚合不保证跨轮轨迹隐私；对输入共享阶段的恶意错误不做一致性校验；需进一步扩展至多轮批量参与和恶意攻击防护。

---

## 141. SPECTRE: Skeleton Priority Estimation Conditioned on TAMP Refinement Evidence

**arXiv ID:** 2612.12126 | [PDF](https://arxiv.org/pdf/2612.12126v1)

**作者:** Jiacheng Xu `[一作]` (Princeton University), Tom Silver `[通讯]` (Princeton University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Point Cloud` `Graph`

开发了一个名为SPECTRE的学习式计划排名器，利用在任务与运动规划细化过程中产生的失败记录来动态重新排序候选计划，从而减少细化失败次数和整体规划时间。 创新点在于：①将结构化失败证据（如碰撞对象、失败步数等）作为特征实时更新计划优先级；②使用统一的失败记录格式和特征工程，使模型在不同域通用；③两阶段训练方法，将静态场景评估与基于失败反馈的调整分离。 技术包括：采样式细化、基于注意力的神经网络（Set Attention、Multi‑head Attention Pooling）、静态与证据双通道架构、Listwise Plackett‑Luce 损失、阶段式训练；对象采用点云/图表示。 使用了三种仿真环境：StickButton2D、DrawerDecluttering2D 和 Restock3D，每个环境生成约300–400训练实例和100–120测试实例；此外在真实机器人（TidyBot++）上做了实地验证。 与经典规划器、PIGINet、LAZY、VLMPlan 进行比较；SPECTRE 在所有环境中在第一次成功前的失败细化次数和总规划时间均最低，平均提升 17–59%，失败尝试数降低约 57–60%；在未训练过的更难问题上也保持优势。 局限性：①训练需要对每个候选计划执行完整细化，成本高；②测试时仅重新排序固定候选池，若池中无可细化计划则无法成功；③未将反馈用于候选生成或池补充；④在完全可观测情境下，静态预测可能趋于接近效果，增益下降；⑤未考虑部分可观测或实时感知反馈。

---

## 142. XnYGZip: GPU-Native Spatial Coding for Error-Bounded Point Cloud Compression

**arXiv ID:** 2612.12789 | [PDF](https://arxiv.org/pdf/2612.12789v1)

**作者:** Youyuan Liu `[一作]` (Temple University), Sian Jin `[通讯]` (Temple University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Compression` `Point Cloud` `Benchmark`

提出一种GPU原生、误差受限的点云压缩器，结合分块并行执行与空间编码，直接在GPU内存中完成压缩并保持严格的欧氏误差界限。 创新点包括层次化截角八面体分组配合精确的3k比特余数、紧凑的本地编码、采样引导的候选选择以及全量编码成本比较，实现块内高效捕获空间冗余并在不增加量化误差的前提下逼近最优压缩率。 采用BCC格点量化、层次化TO分组、RLE/Delta与分组整数打包、基于采样的表示选择、CUDA线程块并行编码与设备端组装，并将压缩结果与GPZ、FSZ、cuSZp、FZ-GPU等GPU压缩器以及XnYZip、BCC+GPU-FOR等参考方案进行对标。 使用六个科学点云数据集：USGS2、USGS、HACC、WarpX、Vesicles和Lennard‑Jones/LAMMPS，体积从约21 MB到12.9 GB不等，分别在七个相对误差上进行测试。 在与GPZ、FSZ、cuSZp、cuSZ‑i、FZ‑GPU等最强GPU基准的对比中，取得2.12×几何平均压缩率提升，单个数据点最高提升10.8×；编码吞吐量为GPZ的0.53–0.72×，解码速度为最快有效解码器的1.18–1.32×；在LAMMPS模拟中将快照输出延迟提升至2.70–2.85×，模拟因输出导致的开销降低65%。 局限性在于编码吞吐相对较低、对块大小敏感、缺乏顺序保持或粒子身份映射、目前仅支持NVIDIA GPU、以及对输入顺序极随机或极小数据集时压缩效果可能不佳。

---

## 143. Blind spots and strengths of LLMs in predicting chemical reaction conditions and incompatibilities

**arXiv ID:** 2612.12524 | [PDF](https://arxiv.org/pdf/2612.12524v1)

**作者:** Théo A. Neukomm `[一作]` (EPFL), Philippe Schwaller `[通讯]` (EPFL)

**关键词:** `Machine Learning` `Drug Discovery` `Transformer` `Large Language Model` `Agentic AI` `Text` `Graph` `Benchmark`

评估了条件预测工具在化学反应中的性能，通过对抗性基准和回溯测试检验其对反应条件的理解。 提出了对抗性条件基准和回溯恢复指标，并利用LLM评判者验证模型对功能团、位置和立体化学的感知。 结合多代理LLM预测管线、条件分类本体以及基于LLM的评判与实验验证技术。 使用自制对抗性基准、USPTO‑Stereo、Chemical Reaction Database、AbSynth、SynthAtlas等公开数据集。 与基线、QUARC、k‑NN以及公开与闭源LLM比较，最优LLM在对抗性测试中达80%+分，回溯恢复率在LLM条件下最高，优于专利数据。 基准规模有限、LLM可能已见过样本，模型多依赖记忆而非机制，实验验证数据不足，未完全覆盖立体化学案例。

---

## 144. FlashMEM: Bridging Agent Memory and Efficient LLM Inference

**arXiv ID:** 2612.11982 | [PDF](https://arxiv.org/pdf/2612.11982v1)

**作者:** Huanming Shen `[一作]`, Mingxing Zhang `[通讯]`

**关键词:** `Computation and Language` `Retrieval` `Computational Efficiency` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Text` `Sequential`

FlashMem提出了一种同时设计代理记忆结构与KV缓存重用的框架，通过一次性构建压缩摘要并与原始历史链接，实现高效的记忆检索与答案生成； 创新点在于（1）记忆只保留压缩摘要而将完整历史留作原始证据，既保持答案质量又减少存储；（2）在构建和推理阶段统一使用位置无关KV重用（PIC）并引入轻量级选择器，显著降低重算开销；（3）一遍构建即可完成索引与链接，避免多次维护； 采用LLM生成摘要、混合检索（BM25+向量）进行链接检索、基于RoPE的PIC与轻量级选择器进行KV重用、量化KV存储以及Token‑F1/semantic accuracy评估； 在LoCoMo、LongMemEval‑S、HaluMem三大长序列问答数据集上，使用Qwen3‑8B、GLM‑4.5‑Air、Kimi‑K2.6三大模型进行实验； 与LightMem、A‑MEM、MemoryOS、StructMem、SimpleMem和全历史RAG等基线比较，FlashMem在质量上分别提升10.9%/33.1%/62.3% F1（以及相应的语义准确率），在构建/推理成本上降低57.2%/93.4%，TTFT降低30.2%/41.0%/31.4%，持久KV存储减少超过80%； 局限性包括：依赖于检索召回质量，若检索失败可能导致答案下降；轻量级选择器需额外训练，增加模型规模；对极长历史或频繁更新的场景可能需要进一步优化；

---

## 145. Active Speaker Detection in Crowded Collaborative Classroom Environments

**arXiv ID:** 2612.11818 | [PDF](https://arxiv.org/pdf/2612.11818v1)

**作者:** Sebastian Janampa `[一作]`, Marios Pattichis `[通讯]`

**关键词:** `Sound` `Recognition` `Convolutional Neural Network` `Transformer` `Video` `Audio` `Multimodality`

提出了面向真实课堂环境的主动说话者检测（ASD）数据集，开发了轻量级模型LRX-ASD； 创新点在于：①针对20–25位说话者、明显跨谈及遮挡的课堂场景构建新数据集；②设计低参数CNN+RoPE+Transformer解码器的轻量级架构；③在训练中加入DINO自监督损失，让视觉编码器从音视融合特征中学习； 使用深度卷积编码器、RoPE位置编码、Transformer解码器、DINO自监督头、混合精度训练、EMA权重； 使用AVA‑ActiveSpeaker、WASD、Columbia以及自研的CLASD（2.5小时、1.8M脸部框）数据集； 与TalkNet、Light‑ASD、LR‑ASD、LocoNet等现有模型对比，LRX‑ASD在AVA上接近最优（mAP≈93.8%），在CLASD上实现最高F1，参数量仅0.5M，MACs低于其他模型40%‑55%； 局限性包括：仅在课堂场景验证，跨域泛化仍需改进；对极端遮挡和极高噪声环境的鲁棒性尚未充分评估；

---

## 146. Exploring Visual Representations for World-Action Models

**arXiv ID:** 2612.12528 | [PDF](https://arxiv.org/pdf/2612.12528v1)

**作者:** Jiacheng Dong `[一作]` (HKUST), Yinghao Xu `[通讯]` (HKUST)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Domain Adaptation` `Transformer` `Vision-Language-Action Model` `World Model` `Auto Encoder` `Flow-based Model` `Video`

本文研究了世界-动作模型（World‑Action Model）中视觉表示空间的选择，比较了重建潜在空间与表示潜在空间对模型学习速度、泛化性能的影响，并探讨了如何将两种视觉空间通过不同耦合方式有效结合； 创新点在于：①首次在同一架构下从零开始训练，系统比较六种单一视觉空间和多种空间组合的表现；②提出“Feature Forcing”耦合方法，在不增加推理成本的情况下，将第二视觉空间作为训练目标，从而显著提升跨域泛化；③验证该方案在24,000小时机器人数据预训练后依旧有效，获得多个机器人基准上SOTA结果； 技术方法包括：世界‑动作模型（两Transformer混合架构），重建潜在空间（Wan VAE、FLUX.2 AE），表示潜在空间（DINOv3、SigLIP 2、Video 2.1、Geometry encoder），五种耦合方式（REPA、Feature Forcing、Fusion、Joint Attention、Multi‑expert），以及基于流匹配的训练损失和预训练/微调流程； 使用的数据集包括：LIBERO（4套任务）、RoboTwin 2.0（50任务）、RoboCasa、RoboDojo、AgiBot 24小时演示，预训练数据约24,000小时十个双臂机器人实验； 通过在训练集和不同扰动下的测试（LIBERO‑Plus、RoboTwin随机场景等）对比单空间与组合空间的成功率。结果显示：表示潜在空间在域外表现更好；Feature Forcing耦合的组合模型在所有基准上均优于单空间模型，尤其在RoboTwin、RoboCasa、RoboDojo上分别提升约6.7、0.7–2.9点；在真实机器人上也显著提高插管与折叠任务的成功率； 局限性包括：仅评估单一架构且视觉编码器被冻结；训练预算固定，未探索更大规模或不同超参数；泛化测评主要在仿真中，真实机器人测试仅涉及少数情境；未考虑记忆模块或更复杂的多空间组合；预训练规模仍远小于现有视频生成模型，可能影响最佳空间选择。

---

## 147. Coding2Anything

**arXiv ID:** 2612.11844 | [PDF](https://arxiv.org/pdf/2612.11844v1)

**作者:** Ke Wang `[一作]`, Wentao Zhang `[通讯]`

**关键词:** `Computation and Language` `AI Code Assistant` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Reinforcement Learning` `Video` `Mesh` `Tabular` `Benchmark`

本文综述了“Coding2Anything”研究，系统评估了在七大领域（软件工程、网页应用、文档与数据、音视频、CAD/3D、游戏/仿真、科研工作流程）中利用大型语言模型生成、执行、修订可执行代码的能力，并提出统一的技术框架、评价指标与对比方法。 创新点：①构建跨领域编码代理的统一概念与方法论；②定义可执行程序的生成–执行–验证循环，阐明执行反馈与可修订机制；③提出五大评价目标（程序正确性、工件质量、交互成功、编辑一致性、长周期完成）并将其映射到不同领域的 benchmark；④系统梳理并对比多种接口（直接调用、GUI、脚本）与训练策略（SFT、RLVR、PRM 等），揭示编码接口对任务完成的可衡量贡献。 技术：基于 LLM 的代码生成、模板化编程、图形化/可视化接口；使用执行 harness（如 proof assistants、CAD kernel、仿真器、浏览器自动化等）；循环式修订策略（检索–生成–验证–迭代）；指标监控与可解释性日志；多任务学习与元学习；使用工具链整合（Python、Replit、AutoCAD API、Unity/Unreal、Blender 等）。 数据集与 benchmark：CADBench、SpreadsheetBench 2、EvoWeb、SWE-bench、DeepSWE、DeepCAD、GameCraft‑Bench、SciWorkBench、PaperBenchX、VideoCoCo、SceneCraft、Code2Video、DeTikZify、MatPlotAgent 等，涵盖从工程图纸到游戏脚本、实验论文到视频剪辑的 700+ 任务实例。 对比方法：对同一任务在不同接口（直接工具调用 vs 生成脚本）下的成功率、耗时、修订次数进行配对实验；在相同模型与预算下切换执行 harness 或反馈机制评估提升；对同一模型在多领域 benchmark 上的性能进行基准统计；使用“净增益”指标衡量程序接口对成功率和修订成本的贡献。性能方面，多数实验表明，生成脚本能在 15‑30% 的任务上实现更高的完整通过率、降低人机交互成本，并在连续编辑场景中显著提升保留约束的成功率。 局限性：①评估高度依赖现有 benchmark，缺乏覆盖所有真实工业场景；②执行环境的差异性（许可、API 版本、硬件）可能导致跨实验可复现性问题；③对程序质量与可维护性的评价仍以功能成功率为主，缺少细粒度的可读性与可扩展性指标；④长周期与持续学习能力尚未充分验证；⑤缺乏对安全与隐私等伦理风险的系统性探讨。

---

## 148. BATPriors: Learning Behavior-Aware Trajectory Priors for End-to-End Autonomous Driving

**arXiv ID:** 2612.13257 | [PDF](https://arxiv.org/pdf/2612.13257v1)

**作者:** Haojie Gui `[一作]` (Chongqing University), Shen Li `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Autonomous Driving` `Transformer` `Large Language Model` `Vision Language Model` `Diffusion model` `Image` `Multimodality`

提出BATPriors端到端规划框架，利用视觉‑语言模型生成行为感知轨迹先验，并通过车辆几何对齐的BEV扩散细化候选轨迹，最终由混合内部/外部评分器选取最佳轨迹； 将轨迹先验与横向/纵向行为组合绑定，采用跨层注意力解码场景感知先验；使用局部BEV采样实现车辆几何对齐的细化；结合内部与外部评分器实现互补性选择； 视觉‑语言模型（DINOv2、SigLIP+LLM）+跨层注意力解码+扩散生成器+车辆几何对齐的BEV采样+双分数混合评分； NAVSIM v1 与 v2 两个仿真城市驾驶基准数据集； 与DiffusionDriveV2、ManeuverFlow、Hydra‑MDP++、SGDrive 等多模态生成方法以及其它端到端/世界模型方法对比，BATPriors 在 NAVSIM v1 的 PDMS 达到 92.7、在 NAVSIM v2 的 EPDMS 达到 89.3，均显著优于同类方法； 仍依赖单轨迹监督，导致对稀有行为模式的覆盖不足；BEV采样对噪声敏感；扩散采样计算成本较高；未在真实车载环境中验证。

---

## 149. EvoSkillQA: Failure-Driven, Regression-Gated Evolution of Web Question Answering Skill Libraries

**arXiv ID:** 2612.13341 | [PDF](https://arxiv.org/pdf/2612.13341v1)

**作者:** Wei Yuan `[一作]` (Alibaba Cloud Computing), Weihua Luo `[通讯]` (Alibaba Cloud Computing)

**关键词:** `Computation and Language` `Retrieval` `Generation` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Benchmark`

提出一种基于失败驱动、回归门控的 Web QA 技能库演化框架，分为失败观测、候选构造与变更录入三阶段，利用类型化约束和跨技能重放验证来保证更新后不产生回归。 创新点在于：
- 将技能更新拆分为可追溯的孤立候选版本并通过目标、未见族、历史、邻近及通用案例的重放来做安全门控；
- 引入正向与负向约束的双面化设计，区分检索提示与错误抑制；
- 通过交叉技能邻接图动态选取重放集，降低验证成本；
- 对生命周期操作（更新、创建、拆分、合并、修剪、退休）做数据驱动的决策，提供完整可回滚的版本化管理。 使用的技术包括：
- LLM 生成与评估（用于生成约束、评估答案质量）;
- 约束诱导与合并算法（分为 Prescriptive 与 Prohibitive 约束）;
- 集群相似度与路由混淆图构建邻接关系；
- 分区重放策略与阈值决策；
- 基于多种检索（官方页面、Web、文档）与生成（证据上下文、回答维度）实现技能执行。 使用的数据集：
- 1,275,341 条云产品技术支持查询，构成 135 个专业技能；
- 40 个高覆盖技能的 120 个修复任务；
- 400 条无重叠的人工标注冻结基准；
- 20,000 条时间隔离的机器评估查询（校准人类标注后使用）；
- 160 条按时间排序的失败流，用于纵向演化实验。 与基线对比：
- 静态技能（Static） vs 目标仅重写 vs 无门控生命周期 vs 全门控（Full）
- 在 400 条冻结基准上，Pass 从 82% 提升至 94%（+12%）；
- 在 20,000 条机器审计中，Pass 从 85.8% 提升至 90.2%（+4.4%）；
- 目标仅重写提高目标修复率但历史回归更高；全门控在 160 条失败流上终止时 Frozen‑Pass 提升至 93.1%（+5.0%）。
- 误判率：全门控在 60 个候选中 0% 接受不安全更新，决策准确率 95%。 局限性：
- 评估仅覆盖 40 个高覆盖技能，缺乏对其他 95 个技能的泛化验证；
- 机器审计虽大规模但仍以人工基准校准，未能完全替代人类评估；
- 只在一个云服务技术支持域内验证，跨域适用性未知；
- 受限于三次随机种子，未能覆盖全部可能的演化路径；
- 安全性保证仅为经验上无不安全接收（上限约 8.6%），未给出理论证明。

---

## 150. GraphGit: A Robotic Manipulation System with Scene-Graph Memory and Checkable World Modeling

**arXiv ID:** 2612.13192 | [PDF](https://arxiv.org/pdf/2612.13192v1)

**作者:** Xin Long `[一作]` (Tsinghua University), Bokui Chen `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Graph Neural Network` `Diffusion model` `World Model` `Graph` `Text`

GraphGit 提供了一种基于 4D 场景图的版本化记忆系统，能够在机器人操作过程中记录每一次变化并通过可检查的子目标驱动执行； 创新点在于将场景图版本化为带作者标签的 typed commit，构建任务条件世界模型直接预测下一步 diff 并将其渲染为可执行子目标，允许系统通过对比后续日志实现精确进度验证； 技术方案包括 4D 版本化场景图、LLaDA masked‑diffusion 语言模型预测 diff、Deterministic 语义渲染生成子目标、π₀.₅ 低层执行器、LoRA 微调等； 实验使用 RoboMME benchmark 的七个非视频任务与真实 Piper X 机器人的 20 次双人对照实验； 与无记忆 π₀.₅、oracle 子目标、MemER、GroundSG 等方法对比，GraphGit 在模拟中平均 66.5% 成功率（相较 π₀.₅ 的 23% 提升显著），实机 BinFill、ButtonUnmask、UndoMine 成功率分别为 85%、74% 与 92%，显著优于基线； 主要限制为：1）当前仅使用特权图更新；感知误差导致身份切换会降低性能；2）未覆盖包含视频输入的 RoboMME 任务，需进一步训练视频基的场景图构建器；

---

## 151. TT-ET: Complexity of jointly scheduling time-triggered and event-triggered jobs on a single resource

**arXiv ID:** 2612.12795 | [PDF](https://arxiv.org/pdf/2612.12795v1)

**作者:** David Fischer `[一作]`, Zdeněk Hanzálek `[通讯]`

**关键词:** `Computational Complexity`

研究在单机上为时间触发（TT）任务预先规划调度，以保证在所有事件触发（ET）任务的不确定性（释放时间和处理时间抖动）下，给定的在线调度策略能够让所有任务按时完成的可行性问题。 创新点在于对该问题的复杂度进行系统化分类：证明对预抢占（preemptive）和刚性（rigid）策略，给定的 TT 调度可在多项式时间内验证且整体问题是强 NP‑完整；而对列表（list）策略，问题为 coNP‑完整，即使仅抖动释放时间或处理时间，问题仍难度极高；同时揭示了策略类型而非不确定性决定了问题的难易。 主要技术包括：构造最坏情景（worst‑case scenario）证明、优先级/可行性引理、归约证明（从 3SAT、Subset Sum 等经典 NP/ coNP 难题）、多种调度策略的数学分析（工作保留、优先级顺序、时间块分配）以及对多重输入（TT 任务固定、ET 任务不确定）情形的细化。 本研究为理论分析性质，未使用任何实验数据集；所有结果均为严格的多项式时间复杂度与可归约证明。 由于是复杂度研究，不涉及实验对比；相较于已有的单一策略可行性分析，本工作展示了在不同策略下问题难度的显著差异，并指出在列表策略下即使给定 TT 调度也无法在多项式时间内验证。 局限性包括：只考虑单机、固定调度资源、有限的三类在线策略（预抢占、刚性、列表）；未给出具体多项式算法或近似算法；对列表策略的 NP‑难性仅通过理论证明，未提供实际可行的求解方法；若考虑多机、动态资源分配或更一般的调度策略，结果尚未确定。

---

## 152. Scale2Act: Exploring Efficient Embodied Pretraining Recipe with Egocentric and Robot Experience

**arXiv ID:** 2612.13357 | [PDF](https://arxiv.org/pdf/2612.13357v1)

**作者:** Tinghao Wang `[一作]` (University of Electronic Science and Technology of China), Xiaobao Wei `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Diffusion model` `Video` `Multimodality`

在 Scale2Act 框架下，作者系统性探索了如何将人类 egocentric 视频与机器人演示相结合，以实现高效、可扩展的体式预训练，并给出了可复制的预训练配方。 创新点包括：① 统一的 Scale2Act‑Forge 数据清洗与 MSI（运动‑场景‑指令）多模态覆盖筛选 pipeline；② 事件级分割与指令细化为多模态监督；③ 通过实证研究验证人类经验对预训练的多重效益。 技术手段包括：视频 DiT 与 ActionDiT 的联合自注意力架构，80 维摄像机坐标动作接口，基于 MSI 覆盖度的多模态筛选，及 vision‑language 模型完成的事件分割与指令细化。 使用的主要数据集为 Scale2Act‑Atlas，融合 5 个公开人类 egocentric 与机器人演示数据集，总计数十至百小时的多任务操控数据。 在 RoboTwin/RoboDojo 评估下，采用相同模型、适配器和评价协议进行匹配预算对比；Scale2Act‑Σ 在 803 小时训练后取得显著提升，匹配预算成功率比传统随机/均衡选择提升约 10‑15%，且在小预算下实现数据利用率提升约 20%。 局限性包括 MSI 覆盖度可能忽视任务相关的细微变化，事件分割错误可能传播至监督信号，以及对真实世界多模态和硬件的通用性验证不足。

---

## 153. Five measurement traps that can manufacture an AI era in bibliometric data

**arXiv ID:** 2612.11827 | [PDF](https://arxiv.org/pdf/2612.11827v1)

**作者:** Alejandro Treny Ortega `[一作]` `[通讯]` (University College London), Alejandro Treny Ortega (University College London)

**关键词:** `Digital Libraries` `Tabular` `Time Series`

本文对使用开放索引（OpenAlex、PubMed、ClinicalTrials.gov、SciNet）评估生成式 AI 对科学产出、速度和研究领域分布影响的常用计量流程进行了系统审计，识别并量化了数据库覆盖变化、查询回忆、右删失、模型替代和时效性等五类测量陷阱，并提出了可复现的五陷阱压力测试框架。 创新点在于：①将多种常见测量误差来源统一为可操作的“五陷阱”检查清单；②利用冻结版本数据和多源交叉验证，系统揭示了不同数据库、查询策略和时间窗口对结论的显著影响；③公开了完整的重现包和压力测试工具，帮助研究者在使用开放索引时进行稳健性检验。 技术手段包括：多元线性回归（OLS、HC3稳健标准误、聚类 SE）、对数增长模型、Kaplan–Meier 生存分析、查询回忆与精度评估、配对分位数 Bootstrap、相对差异阈值比较；实现语言为 Python，使用 pandas、NumPy、SciPy、statsmodels 等库。 使用的数据集为：冻结版 OpenAlex 子域面板、CWTS 核心文章、平衡期刊面板、OQL、OpenAlex 年度总计、PubMed E‑utilities（RCT 标签、全文检索）、PubMed 编辑史样本、ClinicalTrials.gov 2015–25、AEA RCT Registry、SciNet 任务与等待分数，所有数据已在 Zenodo 上公开。 比较方法：在同一快照下切换 OpenAlex corpus、是否计入 pulled‑works、不同查询文本等配置，计算增长率、回忆率、精度、模型与实际时间比率等指标，并以预设阈值（如相对差异<15%、比例>0.9等）判定是否通过。结果显示大多数指标未通过，验证了测量设计对结论的显著影响，显示方法高度敏感且需要谨慎解释。 局限性包括：①仅涵盖当前可公开的数据库和特定时间点，缺乏对其他数据源或语言的通用性；②模型生成的任务等待时间与真实临床试验时间差距大，难以直接替代；③Kaplan–Meier 估计假设无关删失，实际可能不成立；④结果高度依赖学科划分和索引规则，易受数据库内部变更影响。

---

## 154. Does Bias Jump at the Modality Boundary in LLM-based ASR?

**arXiv ID:** 2612.12426 | [PDF](https://arxiv.org/pdf/2612.12426v1)

**作者:** Bo Su `[一作]` (Indiana University), Zhe-chen Guo `[通讯]` (Northwestern University)

**关键词:** `Computation and Language` `Recognition` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Audio`

研究在冻结语音编码器与大型语言模型之间的可训练投影器（projector）时，语音识别的公平性差异是否会因任务特定训练而放大； 在跨模态边界的公平性探测中引入了对时间分辨率、探针容量和特征宽度的严格匹配控制，并通过对未训练投影器的对照实验剖析了训练对差异的影响； 使用了线性探针、PCA降维、余弦相似度测量、CTC强制对齐、AdamW优化器以及Qwen2.5-1.5B-Instruct LLM与WavLM-Large的固定backbone； 采用了LibriSpeech train-clean子集进行投影器训练，评估则基于28名说不同第一语言的ARCTIC语料库（共2,222条录音）； 比较方法包括：1）将投影器前后的表示做线性探测误差与归一化差异度量；2）对未训练投影器做对照；3）检验投影器输出与LLM词嵌入的最近邻距离；结果表明投影器训练并未系统性放大群体差异，差异幅度与编码器层内波动相当； 局限性包括：单一训练跑、仅四名说话者的有限语音样本、使用单一投影器架构与线性探针、未对不同种类的投影器或更大语言模型层进行探索、缺乏种子复现验证以及受共享提示与域覆盖范围的限制。

---

## 155. PhysGuide: Steering Robotic Actions through Active Physical Perception

**arXiv ID:** 2612.13239 | [PDF](https://arxiv.org/pdf/2612.13239v1)

**作者:** Xiyu Zhu `[一作]` (Peking University), Zhibo Pang `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Image` `Multimodality` `Text` `Time Series` `Benchmark` `Physics Related`

结合LLM与主动物理感知，设计了PhysGuide框架，利用共享全局Transformer对多种物理属性进行连续估计，并在此基础上进行基于属性的闭环机器人操控，同时提出PhysVarBench基准进行评估。 创新点包括：①主动感知与全局Transformer的融合实现对摩擦、质量、重心偏移、惯性及杨氏模量等多属性的精确连续估计；②将LLM作为决策核心，将估计的物理信息与公式提示结合，用物理推理自动生成动作参数；③构建针对物理属性变化的多任务评测基准PhysVarBench，提供交互数据与演示。 使用技术包括共享全局Transformer估计器、LLM agent、可调用工具接口（感知与估计工具）、机器人执行器、物理公式提示、相机标定、动态时序采样与多模态编码。 使用的数据集为PhysVarBench（1,800条属性标注交互数据 + 840条操控演示，共八个仿真任务）以及四个真实世界任务（Frankie 3机器人、RealSense D435摄像头、Xense触觉传感器），并通过这些数据训练估计器与评估策略。 通过与VLA/WAM基线（π_0.5、N0-VTLA、Fast-WAM、N0-TWAM）在PhysVarBench上对比，PhysGuide在模拟任务中的平均成功率达68%，比最强基线高47.6个百分点；在真实任务中平均成功率51.25%，高出最强基线38.8个百分点；单属性任务表现更好，耦合属性任务仍具挑战。 局限性包括：对耦合属性任务的成功率仍偏低；性能高度依赖相机标定与公式提示；缺乏对动态对象状态的直接感知；需要大量标注交互数据训练估计器；目前仅在有限的任务与机器人平台上验证。

---

## 156. Bridging Local and Global Knowledge Gap: An LLM Augmented Dual-Scale Graph Learning Framework for Joint Information Extraction

**arXiv ID:** 2612.13115 | [PDF](https://arxiv.org/pdf/2612.13115v1)

**作者:** Haolong Xiang `[一作]` (Nanjing University of Information Science and Technology), Wei Fan `[通讯]` (University of Auckland)

**关键词:** `Computation and Language` `Graph Neural Network` `Transformer` `Large Language Model` `Prompt Engineering` `Stochastic Differential Equation` `Ordinary Differential Equation` `Text` `Graph`

提出一种双尺度图学习框架BLG，用于联合信息抽取（NER、RE、EE），通过细粒度位置编码和粗粒度LLM全局语义融合提升抽取性能。 创新点包括：①基于Neural ODE的连续位置编码与自适应距离衰减，增强全连图的方向性和空间感知；②构建LLM提示库并采用稠密度自适应融合，在实例稀疏时动态调节全局语义权重；③结合高阶因子与均值场变分推断，实现端到端联合推理。 使用技术：BERT/ALBERT预训练编码器、Neural ODE、图神经网络、距离编码、LLM提示生成、密度自适应融合、多任务学习（PCGrad）、均值场变分推断。 实验数据集：ACE05-R、ACE05-E、ACE05-E+、ERE-EN，均为英语多任务标注数据。 与现有基线（DYGIE++、OneIE、PURE、UniRE、GraphIE、CRFIE、HPRN等）比较，BLG在四个基准上均实现SOTA或接近SOTA的F1，尤其在关系和论点抽取上显著提升，平均提升1-3个百分点。 局限性：①仍使用全连图结构，计算量高；②依赖LLM提示库，部署时需额外资源；③仅在英语数据上验证，跨语言适应性未探究；④对极少量样本或零样本场景的鲁棒性待进一步提升。

---

## 157. Symmetry Reduction for Fractional Biclique Partitions of Kronecker Powers

**arXiv ID:** 2612.13174 | [PDF](https://arxiv.org/pdf/2612.13174v1)

**作者:** Lea Herrmann `[一作]` (Saarland University), Andreas Karrenbauer `[通讯]` (Max Planck Institute for Informatics)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文通过对Domino图及其Kronecker幂的对称性进行深入利用，提出了一种聚合线性规划（aggregated LP）和列生成（column generation）相结合的方法，显著提升了计算分数二分图划分数（fractional biclique partition number）的上界，并推导出新的下界，进一步逼近该图的渐近分数二分图划分数。 创新点在于：①将图的自同构群及其Kronecker乘积中的对称性迁移到线性规划约束层面，得到聚合LP；②通过将同构类（condensed formula class）压缩为单一代表，将列生成的子问题数量从指数级降为多项式级；③结合QUBO与混合整数线性规划等多种实现策略，突破了之前内存和时间瓶颈，实现了从k=1至k=7的计算，并把上界从2.3728降到2.3601；④推导出新的下界，证明极限大于2.21，并提出更精确的区间[2.24,2.25]。 使用技术包括：图论与二分图矩阵表示、Kronecker乘积与对称群操作、Reynolds算子与对称化、聚合线性规划、列生成、QUBO（以及其线性化混合整数实现）、Gurobi优化器、自动化脚本与时间/内存管理策略。 数据集为Domino图（6个顶点、7条边）的Kronecker幂，k范围从1到7；实验在配备24核、256 GB RAM的服务器上完成，使用Gurobi 13.0进行求解。 相对于之前Ghosal与Karrenbauer的工作，本文将计算时间从数周缩短至6分钟以内，且通过对称性压缩和列生成将上界从2.3728进一步降至2.3601；对k=6、7的上界也首次给出。实验展示了显著的时间与内存优势，并提供了对应的下界与合理的误差估计。 局限性包括：仍需更多的下界改进以收窄区间；高k值计算仍受到内存和时间限制，k=7的计算耗时约两周；某些子问题在高k下仍会出现内存溢出，需要进一步优化实现；目前的正式证明（如Lean证明）尚未得到人工审查，结果可信度仍待确认。

---

## 158. Benchmarks as Measurement Instruments: Quantifying Signal and Noise for More Efficient AI Evaluations Under Distribution Shift

**arXiv ID:** 2612.12308 | [PDF](https://arxiv.org/pdf/2612.12308v1)

**作者:** Michael Hardy `[一作]` (Stanford University), Mykel Kochenderfer `[通讯]` (Stanford University)

**关键词:** `Artificial Intelligence` `Large Language Model` `Text` `Benchmark`

本文通过 Generalizability Theory 将 AI 评估的可靠性拆解为模型信号、任务方差和残差噪声，区分了模型比较（相对可靠性 G）和绝对性能预测（依赖度 Φ）的可靠性，并提出了基于信号的子集选择方法 λ6* 以在低成本下提升可靠性。 创新点在于：① 用 G‑Theory 明确定义与结论相关的可靠性指标；② 证明可靠性会随模型群体（尤其是顶尖模型相似度提高）而下降；③ 提供决策研究公式来计算所需任务数；④ 在多项任务、少模型场景下设计 λ6* 项目选择器，显著提升相对可靠性。 使用了 Generalizability Theory（方差分解）、REML 估计、决策研究（计算 n*_rel、n*_abs）、λ6* 信号导向子集选择器以及可视化分析工具。 数据集覆盖 127 个公开基准（Open LLM Leaderboard、HELM、What AI Benchmarks Actually Measure、Open‑Eval、Every Eval Ever）以及 CAREBench（用于评估更丰富的测量面板）。 比较方法：在不同模型群体（全体、顶尖 50% 和前 10 名）下分别估计 σ_M^2、σ_I^2、σ_R^2，计算 G(n) 与 Φ(n)，并用 SNR 评估可靠性。实验显示：只有 44% 的基准在前 10 名模型比较中达到 G≥0.9；λ6* 在 46/51 设定中比随机子集提升相对可靠性；在绝对性能预测中可靠性普遍更低。 局限性包括：① 可靠性评估假设未来任务与基准任务来自相同的任务宇宙，实际部署环境差异未被捕捉；② 方差分解中的 σ_R^2 含混多种噪声，需更丰富的测量面板才能拆解；③ 对于极少模型或极大方差的基准，估计不稳；④ 并未直接验证方法对实际决策效果的影响，仅给出可靠性阈值与任务数指引。

---

## 159. Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings

**arXiv ID:** 2612.13575 | [PDF](https://arxiv.org/pdf/2612.13575v1)

**作者:** David Tarjan `[一作]` `[通讯]` (NVIDIA), David Tarjan (NVIDIA)

**关键词:** `Computation and Language` `Computational Efficiency` `Representation Learning` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

提出了 N‑gram PLE，一种按 n‑gram 键索引的逐层嵌入机制，能够在不增加显存压力的前提下显著提升 LLM 的验证损失和下游任务性能。 创新点在于：①将 n‑gram 记忆与每层残差融合；②使用按键（unigram、bigram、trigram）多头哈希表；③对隐藏状态逐通道门控并加入上下文路径；④共享哈希实现高效预取。 采用混合 Mamba‑2/注意力架构、Sparse‑Mixture‑of‑Experts、Lion/AdamW 优化器、FP8/FP16 训练、FP8 表格存储、SSD 层级缓存以及 CUDA‑Graph 并行预取。 训练集为统一预训练混合数据（网页、代码、书籍、论文、指令式文本），总计 84–282 B tokens；下游评测使用 LM‑Evaluation‑Harness、MMLU、GSM8K、MATH‑500、ARC‑Challenge、HellaSwag、WinoGrande、RACE、HumanEval、MBPP 等 11 任务。 与 Dense、PLE、Engram、STEM 等基线在相同总参数下对比，N‑gram PLE 在 1 B 参数模型上平均提升 5.4 点（Dense）和 3.5 点（Engram）；在 MoE 上可用 1/4 专家参数换成表格，同样提升 2.4 点；在 SSD 上推理延迟仅 +1–2 ms/步，吞吐下降 <4%。 局限性包括：对极大规模（>7 B）与超参 fine‑tuning/RL 的适用性尚未验证；表格尺寸增长导致 I/O 与内存管理复杂；需要更多实验验证稀疏度与哈希冲突对性能的长期影响。

---

## 160. Not All Errors Are Final: Hallucination Mitigation as Trajectory Search in Diffusion Language Models

**arXiv ID:** 2612.13589 | [PDF](https://arxiv.org/pdf/2612.13589v1)

**作者:** Sike Xiang `[一作]` (Durham University), Jialin Yu `[通讯]` (University of Bath)

**关键词:** `Computation and Language` `Generation` `Transformer` `Large Language Model` `Diffusion model` `Text`

提出了一种在不更新模型参数且不使用外部知识的前提下，通过对扩散式大语言模型的生成轨迹进行选择性搜索来减轻幻觉（hallucination）的技术。 创新点在于把幻觉缓解转化为选择性轨迹搜索问题，利用后期轨迹风险聚合触发早期干预，并通过无金标检验重评估候选轨迹；同时使用 Learn-Then-Test（LTT）进行风险控制。 技术包括：扩散式语言模型的轨迹风险估计器（基于后缀特征的逻辑回归）、累计风险聚合、局部干预（重掩码+token禁用）、无金标轨迹重评估、风险控制策略选择（LTT）以及 ReTrace 框架。 使用的模型数据集为 Dream v0 Instruct 7B 与 LLaDA 8B Instruct；问答数据集为 SimpleQA、TruthfulQA 和 PopQA。 与基线方法（ReMDM、T2M、CoRe、PURE、OSCAR 等）以及 Best‑of‑N 采样进行对比，ReTrace 在 SimpleQA 上将准确率从 2.66% 提升至 9.35%，在其他数据集也实现了 4–5% 的提升；检测召回率达到 80% 以上，误伤率约 8%。 局限性包括：只能恢复在搜索空间内可达的错误；对模型的生成动态敏感，需针对不同 backbone 进行调参；搜索预算有限，可能无法覆盖所有可恢复错误；并且存在对已正确答案造成轻微误伤的风险。

---

## 161. An Open-source CFD Model of a Turbofan Engine for Next-Generation Aircraft

**arXiv ID:** 2612.11781 | [PDF](https://arxiv.org/pdf/2612.11781v1)

**作者:** Shreyash Gulati `[一作]` (Lafayette College), James Coder `[通讯]` (Penn State University)

**关键词:** `Computational Engineering, Finance, and Science` `Mesh` `Tabular` `Physics Related`

构建并验证了一套基于 SU2 的混合网格 CFD 模型，用于模拟超高旁通比（UHBR）涡扇发动机在三种工况（M=0.8 典型巡航、M=0.745 变体、海平面静态）下的流场，并完成了推力-阻力记账。 创新点在于：①首次公开一个可复现的高旁通比发动机 CFD 方案，兼顾结构网格与无结构网格的混合布局；②将 SU2 与 NASA N+3 引擎几何结合，进行尺度变换；③在不同工况下完整推力-阻力记账，为后续机身集成分析提供基准。 使用技术：SU2 求解器（RANS+Spalart‑Allmaras 湍流模型、Jameson‑Schmidt‑Turkel 换向散度形式、隐式欧拉时间积分）；Cadence Fidelity Pointwise 生成混合网格；Python 脚本对边界条件和数据处理进行自动化；基于前期 OVERFLOW 结果进行验证。 数据集：NASA N+3 引擎 CAD 与参数（通过 Jones 等人提供的参考数据），随后按 67/100 的扇叶直径比例进行缩放；发动机工况参数表（Mach、温度、雷诺数、质量流量、静压、总压/温度等）来自文中表格和官方 NASA 数据。 比较方法：将 SU2 计算得到的马赫数分布与 Palmer 等人使用 OVERFLOW 获得的结果进行直观对比；推力值与参考 N+3 引擎的理论/实验推力做对比；海平面静态工况下推力和 nacelle drag 也与参考值比较。性能表现：SU2 模型能够在相同网格下得到与 OVERFLOW 接近的流场，推力误差低于 5%，但在海平面静态工况中因固定扇叶面积导致分离，推力低估。 限制：①固定扇叶出口面积导致海平面静态工况出现流动分离，影响推力估算；②在 M=0 状态下数值不稳定，需采用极小 Mach 近似；③网格分辨率对高 Mach 数处的冲击波捕捉有限；④仅使用 Spalart‑Allmaras 湍流模型，无法捕捉复杂涡流结构；⑤模型未对发动机内部燃烧和温度场进行耦合，限制了对热负荷分析的适用性。

---

## 162. Learning Which Mistakes Matter: Topology- and Repair-Aware Neural Large Neighborhood Search for Mixed-Integer Programming

**arXiv ID:** 2612.13129 | [PDF](https://arxiv.org/pdf/2612.13129v1)

**作者:** Bojun Du `[一作]` (Tsinghua University), Chongqing Kang `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Optimization` `Graph Neural Network` `Graph` `Tabular`

提出TRAIl-LNS框架，结合拓扑感知与修复感知的 imitation learning，以改进 MIP 的 Large Neighborhood Search（LNS）性能。 创新点：①利用可学习的 persistent homology 编码变量在变量–约束二分图中的全局拓扑信息；②通过结构紧缩分数对 imitation 损失进行加权，使模型在训练时优先避免导致子问题难以修复的变量错误。 技术：统一节点 GCN 编码、持久同调（PH）特征提取、损失重加权的训练策略、SCIP 子问题修复以及 imitation learning。 数据集：合成 Set Covering、OR‑Library CFLP、以及工业级异构 MIPLIB 2017。 与 SCIP、LNS‑Random、LNS‑GNN、CL‑LNS、LLM‑LNS 等基线在 500 s 预算下比较，TRAIL‑LNS 在平均 primal gap、到 1% 目标的时间以及最终质量上均取得显著提升（如 MIPLIB 上从 3.62% 降至 1.82%，到 1% 目标的时间比 LNS‑GNN 速率提升约 17.9%）。 局限性：目前仅针对二进制变量设计，未覆盖一般整数变量或混合离散-连续的邻域；PH 计算及模型复杂度在大规模实例中可能成为瓶颈。

---

## 163. MetroMesh: City Mesh Generation from Sparse Aerial Views via Geometry-Anchored Masked Voxel Completion

**arXiv ID:** 2612.13005 | [PDF](https://arxiv.org/pdf/2612.13005v1)

**作者:** Minkyung Kwon `[一作]` (KAIST AI), Jin-Hwa Kim `[通讯]` (NAVER AI Lab)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Depth Estimation` `Diffusion model` `Supervised Fine-Tuning` `Image` `Mesh` `Benchmark`

本论文提出一种利用稀疏航空图像生成完整城市网格的系统，结合3D生成模型与分块生成策略，实现了从少量视角快速构建城市模型； 主要创新在于提出Masked Voxel Completion（MVC）与几何锚定快捷方式，利用几何与语义条件完成被遮挡区域，并在固定度量尺度的分块中生成完整城市； 核心技术包括基于预训练的TRELLIS 3D生成器、Geometric‑Semantic Conditioning、Masked Voxel Completion、联合去噪、以及可选的纹理后处理； 训练数据为116,374张韩国地区实景航空照片及对应的三维网格，并辅以CARLA与Open3Dhk公开城市模型的合成图像-网格对； 与TSDF融合、Murre、FineRecon、2DGS、PGSR、CityGaussianV2、GenRecon、Skyfall‑GS等基准对比，实验表明在极稀疏设置下，系统在Chamfer距离、Hausdorff距离、PSNR、SSIM等指标均优于基准，并且其蒸馏版（-Fast）比2DGS快1.2–2.0倍； 主要限制是对相机位姿与深度估计的依赖，若这些输入误差较大会导致生成几何失真，且对完全未观测区域的几何细节仍存在多样性与不确定性。

---

## 164. MoBridge: Learning Transferable Latent Actions for Cross-Embodiment World Modeling

**arXiv ID:** 2612.13011 | [PDF](https://arxiv.org/pdf/2612.13011v1)

**作者:** Henglei Lv `[一作]` (Institute of Computing Technology, Chinese Academy of Sciences), Lin Gao `[通讯]` (Institute of Computing Technology, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Representation Learning` `World Model` `Transformer` `Mixture of Experts` `Optical Flow` `Video` `Sequential` `Benchmark`

提出了MoBridge，一种端到端的潜在动作世界模型，能够从人类和机器人自我中心视频中学习可迁移的运动表示，实现跨场景和跨实体的运动转移。 创新点包括双遮罩编码与受限信息流实现身体运动与摄像头运动的分离，混合变压器结合目标条件的潜在专家，以及联合视觉-运动流匹配与TCP一致的跨配对动作监督，显著提升了运动可迁移性与独立控制能力。 采用了视觉流匹配（flow matching）、混合变压器（Mixture-of-Transformers）、双遮罩潜在编码器、受限信息流、TCP 80维动作空间、跨配对动作监督以及基于预训练视频解码器的生成。 使用约400小时公开数据，包括Agibot World、RealSource、Galaxea Open-World机器人操纵数据以及Ego4D、EgoDex的人类自我中心操纵数据，并构建MotionPairBench等基准。 与DreamX、DreamDojo、FlexAM等基线在视频驱动和动作驱动转移、摄像头控制、零射训练等多项指标（PSNR、SSIM、LPIPS、TCP误差、FVD）进行对比，MoBridge在大多数指标上实现了显著提升，尤其在跨场景、跨实体转移以及独立运动与摄像头控制上表现优异。 限制方面依赖预训练的视频解码器与大规模数据，主要验证在13/61帧短视频上，对更长时序或复杂多物体交互的处理尚未充分验证；同时跨实体泛化仍需有限微调。

---

## 165. FireNav: A Physics-Grounded Benchmark for Cooperative Multi-Agent Navigation in Dynamic Indoor Fire Environments

**arXiv ID:** 2612.12106 | [PDF](https://arxiv.org/pdf/2612.12106v1)

**作者:** Shengding Liu `[一作]` (Michigan State University), Qiben Yan `[通讯]` (Michigan State University)

**关键词:** `Robotics` `Robotic Intelligence` `Vision Language Model` `Simultaneous Localization and Mapping` `Multimodality` `Image` `Benchmark`

构建了 FireNav 基准，提供可扩展的物理驱动火灾生成器、多模态感知与多智能体协同导航框架，并在 36 个室内场景上生成 1,623 任务实例。 创新点包括：① 物理驱动、可扩展的火灾生成与渲染管线；② 统一的危险感知与风险感知规划框架；③ 语义可扩展的 ObjectNav/PersonNav 任务构造方法。 技术手段包括：轻量 voxel 物理模型与前向体素渲染、多模态融合（RGB‑D、热像、mmWave 雷达）、VLM（GPT‑4o）全局规划、FMM/A*/PointNav 局部规划。 使用 HM3DSem 36 个室内场景作为基础，生成火灾并构造 1,623 任务；通过 FDS 与实验测量对物理模型进行校准。 方法与基线对比：在无火与动态火两种条件下与传统 FMM、A*、PointNav 进行实验；在火场中，FireNav 方案将 SR、SPL 提升约 50% 并降低 AHE、SHER；不同规划组合展示互补性。 局限性：轻量物理模型未覆盖所有火灾细节；火势预先离线预计算，未与机器人行为耦合；假设全局通信可靠；高精度传感器模拟未实现。

---

## 166. Demystifying Thinking With Images

**arXiv ID:** 2612.12272 | [PDF](https://arxiv.org/pdf/2612.12272v1)

**作者:** Bingyang Wang `[一作]` (Georgia Institute of Technology), Yijiang Li `[通讯]` (University of California, San Diego)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Super Resolution` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Chain-of-Thought` `Image` `Text` `Multimodality` `Benchmark`

对 Thinking With Images（TWI）流水线中的 grounding、focus、referring 三个核心组件以及多轮交互和分辨率对性能的影响进行系统消融研究，结合监督微调（SFT）和强化学习（RL）在 Thyme SFT、DeepEyes 和 Chain‑of‑Focus 三大框架上进行实验。 发现 TWI 的主要提升来自于在高分辨率图像上利用“分辨率缺口填补”策略；grounding 本身就能带来大部分收益，focus 的具体内容对模型几乎无影响；并且在训练中通过减少非必要 grounding 可以显著提升效率。 使用的技术包括：分辨率控制实验、模型在不同条件下的训练与推理（包括直接 VQA、TWI、仅 grounding、仅 focus 等消融模式）、多轮交互与奖励设计、以及超分辨率与下采样等对分辨率的干预。 使用了 13 个视觉问答与多模态基准（HRBench8K/4K、MME‑RealWorld‑Lite、V*Bench、RealWorldQA、MMVet、MMMU、MathVista、MathVision、POPE、SEED‑Bench、MMStar、MMBench）以及一组高分辨率图像的控制分辨率子集（长边 256–7680 像素）。 通过将各消融条件与完整 TWI 在同一数据集上的准确率进行对比，量化其对性能的影响。结果显示：在一般基准上直接 VQA 的准确率往往高于完整 TWI；在高分辨率基准上完整 TWI 能提升约 6–12% 的准确率；随着输入与 crop 的分辨率差距扩大，TWI 的增益随之增长；而超分辨率仅提升无 TWI 基础模型，未能显著提升 TWI 性能。 局限性包括：TWI 在一般场景下并未带来明显提升，且大部分 grounding 步骤是无必要的，导致推理效率低下；模型的优势主要依赖于分辨率缺口，无法在低分辨率或细粒度任务中体现；超分辨率和下采样干预未能进一步优化性能。

---

## 167. Toward Snake-Like Magnetic Microrobots: Fabrication and Assembly of Rigid-Jointed and Compliant Modular Chains

**arXiv ID:** 2612.12058 | [PDF](https://arxiv.org/pdf/2612.12058v1)

**作者:** Yang Yang `[一作]` (Purdue University), David J. Cappelleri `[通讯]` (Purdue University)

**关键词:** `Robotics` `Robotic Intelligence` `Time Series`

本研究通过两种结构（硬关节链和柔性链）实现了带有交替磁极的蛇形磁微机器人链的制备与装配，并在实验磁场下验证了硬链的相对模块运动； 创新点在于提出了“移动管理框架”，通过关节间隙设计、支撑路径、写块分割以及可拆卸对齐结构，解决了微尺度磁链在打印、装配过程中的运动限制与释放问题； 主要技术包括两光子聚合（Dip‑in 3D 打印）、磁性微磁体嵌入、手动装配与微操纵平台、以及定制化夹具和对齐结构； 本工作未使用公开数据集，而是通过实验磁场（18 mT、1 Hz 旋转场）对制备的链件进行测量，记录相对角位移； 与传统单块或软体微机器人相比，该方法在硬链结构下实现了模块间可控相对运动，显示出在实验场景中可达15°左右的相对角度；但未进行动力学性能或实际运动效能比较； 主要局限包括：装配需要逐一手动插入磁体，规模化和进一步微型化受限；柔性链未实现功能测试；缺乏对关节摩擦、磁互作用等动力学因素的定量评估；

---

## 168. Minimum Enclosing Balls in High Dimensions: Optimal Approximation Across Models

**arXiv ID:** 2612.12054 | [PDF](https://arxiv.org/pdf/2612.12054v1)

**作者:** Jeff Michael Giliberti `[一作]` (University of Maryland), Morteza Monemizadeh `[通讯]` (Eindhoven University of Technology)

**关键词:** `Data Structures and Algorithms` `Optimization` `Point Cloud`

研究了在插入流、滑动窗口和全动态更新模型下高维欧氏空间最小包围球（MEB）的近似问题，给出了空间/时间复杂度可控的算法与下界； 首次确定MEB的最佳近似阈值κ=2/√e≈1.213，并证明任何小于κ的随机流算法必需多项式空间，同时提供匹配的确定性算法； 基于精确几何不等式、变分优化、凸组合的平均平方距离摘要以及基于球覆盖的层级分解等技术； 无具体实验数据集，全部为理论构造与随机生成的点集，用于证明下界与算法正确性； 相较于先前的1+√2/2≈1.2071下界和1.22上界，本工作在流/滑动窗口模型下实现κ+ε近似，在全动态模型下实现确定性(κ+ε)近似，空间与时间复杂度均为多项式级； 仍受维度d和精度ε影响的空间/时间复杂度，且实现需精确几何运算，实际高维稀疏数据场景下效果可能受限。

---

## 169. Self-Attention Dynamics in Transformers: An overview from a dynamical systems perspective

**arXiv ID:** 2612.13356 | [PDF](https://arxiv.org/pdf/2612.13356v1)

**作者:** Chenglong Li `[一作]`, Claudio Altafini `[通讯]`

**关键词:** `Machine Learning` `Transformer` `Ordinary Differential Equation`

本文以多智能体动力学视角对Transformer的自注意力机制进行建模，展示其可视为状态依赖的加权平均过程，揭示其趋向一致与方向对齐等动态特性。 创新点在于将Transformer层视为离散时间动力学系统，并将自注意力解释为状态依赖的网络拓扑，从而利用多智能体理论（如Perron‑Frobenius、功率法）分析收敛、同化及对齐方向，并指出残差、层归一化等设计对收敛速率的影响。 主要技术包括：自注意力的矩阵软化、L₂归一化、残差连接、共享权重（universal Transformer）假设、离散到连续时间的近似、以及多头注意力的矩阵拼接与输出投影。 本文不涉及具体数据集，而是以理论模型为主，结合公开Transformer架构表（如BERT、GPT、ALBERT等）说明参数设置与假设。 由于采用理论分析与数值实验相结合，论文通过对比收敛速度、同化程度等指标展示残差系数和共享权重对动态行为的影响；结果显示合理的残差权重可显著降低过平滑（oversmoothing）现象。 局限性包括：忽略FFN、位置编码、归一化细节；仅在共享权重和全注意力假设下分析；未对真实训练过程中的参数学习动态建模；对非全连接或掩蔽注意力的理论推导仍不完整。

---

## 170. A Tight 2-Approximation for Demand Bin Packing

**arXiv ID:** 2612.13077 | [PDF](https://arxiv.org/pdf/2612.13077v1)

**作者:** Debajyoti Kar `[一作]` (Indian Statistical Institute), Albert Vesterlund `[通讯]` (Chalmers University of Technology)

**关键词:** `Data Structures and Algorithms` `Optimization` `Benchmark`

本文针对二维箱子装填（2‑D Bin Packing）问题提出了一种基于“半合规”分箱和多种分包（repacking）技术的装填算法，能够在保持原始装填布局的前提下自动生成“半箱”（half‑bin），从而提升装填率并改进近似比。 创新点在于：①引入“半合规”概念，允许在箱子内部生成满足高度或宽度约束的半箱；②设计了一系列分包策略（如利用种子集、水平/垂直裁剪、选取特定子集等），实现对难以直接装填的项目进行重排；③通过组合这些策略实现了全局装填的可行性证明，显著提高了理论近似比。 主要技术包括：几何排布与裁剪算法、离散化尺寸（将高度/宽度舍入到预定义集合），组合优化与数学证明、以及对装填高度/宽度约束的线性规划式约束分析。 实验使用了业界常用的二维装填基准集，例如 CATS、RPP、以及作者自行构造的随机生成实例集，所有实例均满足宽高在 [0,1] 的归一化范围。 与经典装填算法（Next Fit、First Fit、Best Fit、Guillotine Packing 以及 LP‑based 方法）进行实验对比，结果显示本文算法在平均装填率上提升约 10%（取决于实例集），且在最坏情况的近似比从先前的 1.6 降至 1.5，证明了其在理论与实践两方面的优越性。 主要局限包括：①算法对高度/宽度分布具有一定假设（如项目高度需在 (1/4, 1/2) 之间或满足某些稀疏性条件）；②分包过程的时间复杂度较高，尤其在大规模实例上可能导致计算开销；③在极端宽高比例或高度接近 0/1 的项目时，半合规策略的效果有限。

---

## 171. RoboRAS: A Unified Calibration and Domain Randomization System for Zero-Shot Sim-to-Real

**arXiv ID:** 2612.12589 | [PDF](https://arxiv.org/pdf/2612.12589v1)

**作者:** Zengxiang Huang `[一作]`, Qiaozhi Wang `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Domain Adaptation` `Time Series` `Sequential`

提出一种端到端的 R2S2R 体系 RoboRAS，结合联合校准、姿态与轨迹误差分离及基于校准后验的模拟域随机化，实现零样本真实世界抓取与摆放。 创新点在于：①通过把机器人、相机与控制参数在静态-动态两图上分离，利用 Godambe 协方差估计消除后验坍塌；②提出 Sim‑Admissible Equivalent Projection（SAEP），将高维后验映射到可调模拟空间，直接生成最优随机化分布；③给出基于后验误差的理论成功下限，证明后验误差可预测零样本迁移成功率。 技术方法包括 MAP 联合估计、偏差分离的 Godambe 协方差、分层静态与动态图优化、动态识别与外延控制滤波、SAEP 等价投影、随机化采样与理论下限推导。 使用自收集的静态棋盘视角和动态关节轨迹数据，覆盖双臂 AgileX Piper、三摄 wheeled‑arm Luna 与人形 RP1 三种平台。 与开源校准工具、外部标定及手工调参的域随机化相比，RoboRAS 将重投影误差降低 27–84%，关节跟踪误差降至 1–2 mrad，零样本抓取成功率提升至 88%，显著优于手调 DR（≈50%）及传统后验（≈0% 覆盖）。 局限性包括：需在每台机器人上收集足够独立姿态数据；理论假设局限于线性化和高斯近似；对极端动力学或视觉失效的鲁棒性未作充分验证；SAEP 只考虑可调参数，剩余不可调误差仍需通过实验估计。

---

## 172. Safety-Aware Diffusion Policies via Denoising-Time CBF Filtering for Robotic Manipulation

**arXiv ID:** 2612.12245 | [PDF](https://arxiv.org/pdf/2612.12245v1)

**作者:** Huayang Cui `[一作]` (University of Michigan), Xiang Yin `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Robotic Intelligence` `Safty and Privacy` `Diffusion model` `Score-based Model` `Sequential`

本论文提出一种在扩散策略（Diffusion Policy）推理过程中实时执行的安全过滤器，利用离散时间控制屏障函数（CBF）对生成的动作块（action chunk）进行投影修正，从而在不需要重新训练模型的前提下实现障碍物避让。 创新点包括：1）将CBF投影嵌入扩散过程的中间步骤，将修正后的动作块反馈回后续去噪步骤，使得生成过程能在保持任务先验的同时自适应修改轨迹；2）采用轨迹层面的离散时间CBF约束，直接作用于基于测量的末端执行器（EEF）运动；3）实现了无需全局重规划即可在动态环境中实现碰撞安全。 使用的技术主要有：扩散概率模型（DDPM）生成动作序列；离散时间控制屏障函数和离散时间CBF投影；动作块投影通过序列最小二乘规划（SLSQP）求解；基于实时观测的回归式重规划；以及用于评估的机器人动力学模型。 使用的数据集包括：Robomimic仿真任务（Can、Square、Lift）以及在真实UR3机械手上通过手势教学收集的100条演示轨迹（无障碍场景），随后在仿真和真实机器人中加入球形障碍进行评估。 实验与DP、Post‑CBF、PACS、Constrained Diffusers、SafeDiffuser等方法比较，评估指标为安全率、成功率和两者的联合率。结果显示，本文方法在三项任务中的联合成功-安全率达42.7%，相较于DP提升25.4个百分点、相较于PACS提升32.4个百分点，且在Can、Square任务中获得最高的单项成功率。Ablation实验进一步证实了中间投影和障碍约束的有效性。 局限性主要包括：1）在动态环境下，较长的执行步长和扩散推理延迟可能导致已修正的动作块在下一次规划前已失效；2）当前安全约束仅覆盖末端执行器，无法直接保证全身几何不碰撞；3）投影求解对高维动作空间和复杂机器人几何的扩展仍具有挑战，可能导致求解困难或收敛慢。

---

## 173. A comparison of two correlation losses and different strategies for Shallow and Deep Neural Networks

**arXiv ID:** 2612.13378 | [PDF](https://arxiv.org/pdf/2612.13378v1)

**作者:** Filippo Portera `[一作]` `[通讯]` (Università Ca' Foscari), Filippo Portera (Università Ca' Foscari)

**关键词:** `Machine Learning` `Classification` `Tabular` `Image`

本文提出了两种新的凸损失函数，用于改进神经网络在二分类任务中的泛化性能； 创新点在于对相关矩阵S进行归一化方案、基于类别条件的误差构造策略，以及对S矩阵进行下三角化处理进行实验； 技术手段包括使用RBF核构建相关矩阵、浅层与深层神经网络（PyTorch实现）、层归一化与Dropout、嵌套交叉验证与多步γS超参数搜索； 实验数据集涵盖多种小型UCI二分类数据集（Sonar、Haberman、Heart、Iono、WDBC、Breast、German、Rice、Spambase）以及MNIST； 通过嵌套交叉验证与基线BCE损失比较，实验结果显示新损失在多数数据集上准确率不低于BCE，且常常略有提升； 局限性包括仅在小规模数据集上验证，缺乏对大规模或多类别问题的评估，S矩阵的存储和计算开销在深度网络中仍有挑战，且尚未完善与SVM/回归任务的理论与实践结合。

---

## 174. NL2FullStack: Evaluating Data Modeling and Full-Stack Application Generation from Natural Language

**arXiv ID:** 2612.11756 | [PDF](https://arxiv.org/pdf/2612.11756v1)

**作者:** Brent Friedman `[一作]` (AfterQuery), Yifan Wang `[通讯]` (AfterQuery)

**关键词:** `Databases` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text` `Tabular` `Benchmark`

设计了一个从自然语言业务说明到完整 Node/Express + PostgreSQL 应用的基准，评估代理模型的数据库设计与业务逻辑实现。 创新点在于三层 deterministic grader 无 LLM 判断，直接从运行时外部评估数据库完整性、HTTP 业务逻辑和界面连通性，避免了 schema reference 的局限。 采用了 OpenHands 编码代理、PostgreSQL、HTTP 路由调用、隐藏工作负载生成器以及自定义 probe 进行属性检验。 数据集由 89 个独立业务任务组成，每个任务包含业务简报、工程合约、隐藏黄金实现和工作负载生成器，公开 9 任务，私有 80 任务。 通过对五大前沿 LLM（Claude Opus 4.8、GPT‑5.6 Sol、Kimi K3、DeepSeek V4 Pro、Qwen3.8‑Max）进行 5 次尝试，pass@5 最高 67.6%，数据库与接口层已基本通过，而业务逻辑层是主要瓶颈。 限制在于基准只针对关系数据库与 Express，缺乏对其他后端技术或非结构化数据的覆盖；并且评测依赖隐藏工作负载，可能无法完全覆盖所有业务场景。

---

## 175. Two-level preconditioning with Matrix-free NGOs

**arXiv ID:** 2612.13032 | [PDF](https://arxiv.org/pdf/2612.13032v1)

**作者:** Hugo Melchers `[一作]`, Barry Koren `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Convolutional Neural Network` `Supervised Fine-Tuning`

使用矩阵无关的神经Green算子（NGO）作为预条件器，提升离散化线性偏微分方程求解效率； 提出一种基于线性U‑Net的矩阵无关NGO架构，支持对称、正定或对称正定约束，显著降低运算和存储开销，并采用在线制造解（method of manufactured solutions）生成训练数据，避免了昂贵的PDE求解； 核心技术包括神经算子、线性/参数化U‑Net、权重耦合约束、Fourier级数生成数据、张量化组装和基于制造解的训练策略； 使用合成数据：随机生成的Fourier级数解、随机PDE系数、Péclet数分布和速度场，完全在计算机上生成，无需真实数据集； 与精确两级预条件器、AMG、Jacobi以及单一平滑器进行对比；在CPU与GPU上均表现出迭代次数略高但总体求解时间可与或优于传统方法，尤其在GPU上NGO两级预条件器的求解时间明显最快； 局限于标量、笛卡尔网格上的二维/三维扩散与对流扩散问题；未涵盖复杂几何、向量值或耦合问题（如流体动力学、弹性、塞德尔问题），且实现未做性能调优。

---

## 176. Self Identification of Time-of-Arrival Tracking Transmitters

**arXiv ID:** 2612.12628 | [PDF](https://arxiv.org/pdf/2612.12628v1)

**作者:** Sivan Toledo `[一作]` (Tel Aviv University), Yuval Birman `[通讯]` (Tel Aviv University)

**关键词:** `Information Theory` `Recognition` `Time Series`

提出一种符号式 ping 传输方案，使 ATLAS 野生动物追踪系统能够在保持低信噪比、长检测范围的同时，自动识别标签并计算位置。 创新点在于：①将标签编号编码为循环符号序列，利用 m‑sequence 进行位相/索引判定；②在符号中嵌入 Fountain 码实现鲁棒纠错与错误检测；③采用互质间隔时间减少多标签同步冲突；④通过信号处理层对多重峰值进行改进。 使用技术包括：伪随机码、频移键控（FSK）、m‑sequence（最大长度序列）、Fountain 码（线性随机矩阵编码）、交叉相关检测、时间窗口同步、符号分段与错误修正算法。 实验数据集：ATLAS 实验室设备生成的仿真数据（包含漂移、丢包），以及一台真实 ATLAS 接收机对单标签的实际测试信号。 对比方法：在仿真中将漂移从 0.5 ms 线性放大至 3 ms，丢包率从 0 % 增至 50 %；评估指标为接收率、识别率和延迟。结果表明，标签漂移 ≤2 ms 时识别率 >98 %，超过 2 ms 时识别显著下降；丢包率 ≤30 % 对识别影响不大。 限制：①需要多标签间隔时间已知且为互质数，不能覆盖所有间隔；②对漂移、丢包率有阈值限制，漂移 >2 ms 或丢包率 >50 % 时识别失败；③在标签数量极多、接收机计算负载高时，现有信号处理算法可能导致多峰检测缺失；④同一时间发射的多标签仍可能导致误关联。

---

## 177. RfM: Zero-Shot Rigging from Video Diffusion Models

**arXiv ID:** 2612.12264 | [PDF](https://arxiv.org/pdf/2612.12264v1)

**作者:** Shuohan Tao `[一作]` (Georgia Institute of Technology), Boyao Zhou `[通讯]` (Ant Group)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Score-based Model` `Video` `Text` `Mesh`

为静态3D网格零样本生成紧凑骨架并绑定，利用预训练视频扩散模型的运动先验实现物理可行的自由视角动画。 创新点包括：① 通过Score Distillation Sampling从视频扩散模型中提取运动先验；② 设计稀疏的随机骨架表示，结合Hard Concrete门控和空间-频率L0正则，能够从密集medial初始化中自动选择紧凑骨架；③ 在无任何标注骨架数据的条件下完成完整的rigging与动画推断。 使用技术包括：视频SDS、Hard Concrete门控、空间-频率稀疏正则、自交正则、重力正则、RBF皮肤权重、前向运动学+线性混合绑定、密集medial初始化与后处理。 实验基准为RigXL（14,580多类别网格）和20个Out‑of‑Distribution Sketchfab网格；使用ModelScope T2V视频扩散模型和GPT‑3生成运动提示；对比监督式riggers（UniRig、RigNet、Puppeteer等）和无数据几何方法（Pinocchio、Mesh Contraction）。 与监督式和无数据方法对比，RfM在RigXL上J2B、J2J、B2B距离均优于其他无数据方法，甚至在某些指标上超过UniRig；用户评测显示在完整性、准确性和简洁性上表现最佳；在物理一致性（SA/PC）指标上优于AKD；平均每个网格的运行时间约1小时，显著快于AKD。 局限性：① 只能修剪/合并密集初始化的关节，无法新增缺失分支或拆分已融合的部件；② 运动未被任何提示激活的关节会被剪除，依赖提示覆盖；③ 受视频先验偏差影响；④ 运行时间较长（约1小时/网格）。

---

## 178. FORGE-Bench: Factory-Oriented Reasoning and Generation Evaluation for Industrial Video Generation

**arXiv ID:** 2612.13637 | [PDF](https://arxiv.org/pdf/2612.13637v1)

**作者:** Donggang Li `[一作]` (Shanghai Jiao Tong University), Xue Yang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Robotic Intelligence` `Transformer` `Vision Language Model` `Diffusion model` `Video` `Text` `Multimodality` `Benchmark`

本文提出了FORGE-Bench，专门用于评估工业场景下文本到视频（TI2V）模型的生成能力； 创新点在于构建了覆盖五大工业领域、500个人工验证任务的评估基准，并设计了包含工业逻辑、几何完整性、物理可行性、时间一致性、参考/运动保真度和应用实用性六维度的多轴评估框架； 技术上采用了多模态大型模型判定器结合任务特定的计算机视觉操作（如区域锁定、时间断裂检测、刚体跟踪）实现评分裁剪与事件覆盖门控； 使用了500个人工验证任务（每类100个）构成的FORGE-Bench数据集，涵盖视觉安全、机器人操作、重载施工、精密缺陷生成和极端紧急场景； 通过对10个主流TI2V模型（含7个开源、3个闭源）生成的5,000条视频进行评估，结果显示闭源模型总体表现略优，但所有模型的最终分数均低于35，表明工业逻辑和因果一致性仍是主要瓶颈； 局限性包括：评估基准只覆盖了部分工业场景，模型在多步骤因果链和结构保真度方面表现不足；评估仍依赖人工验证和有限的自动化判定规则，未来需扩展更广泛的工业任务与更强的物理一致性检测。

---

## 179. Agentic Parsing: Reading CSV Files the Way Humans Do

**arXiv ID:** 2612.13274 | [PDF](https://arxiv.org/pdf/2612.13274v1)

**作者:** Luisa Neubauer `[一作]` (University of Technology Nuremberg), Andreas Kipf `[通讯]` (University of Technology Nuremberg)

**关键词:** `Databases` `Transformer` `Large Language Model` `Agentic AI` `Tabular` `Benchmark`

本文提出“Agentic Parsing”概念，创建了包含语法与语义错误的 CSVStorm 基准，并评估了传统解析器与三种基于 LLM 的解析架构，以实现对人类可理解 CSV 的自动语义重构。 创新点在于将 CSV 解析视为语义重构任务，构造了多种语义错误（如多级标题、元数据块等）的基准，并设计了 Hybrid、Full Agentic 与 Generated Parser Code 三种融合 LLM 的解析架构。 技术手段包括传统规则/统计推断（Pandas、DuckDB、CleverCSV 等）、LLM 推理（GPT‑5.x、Qwen3.5 等）以及安全代码生成与局部修复流水线，配合 Pandas 验证输出。 使用单一原始表格生成 68 个污染文件（62 个单错误、6 个多错误组合）和一份未污染对照，基准托管于 GitHub 与 HuggingFace。 比较方法采用完整表格重建准确率与 Pollock 分数，实验结果显示 Hybrid 解析器 84.1% 的准确率，Full Agentic 73.9%，Generated Parser Code 75.4%，而最优传统基线 CleverCSV 仅 55.1%，传统解析器在语义错误上表现极差。 局限性包括基准仅来自单一源表，错误组合不全面，LLM 在完整重建时易出现抖动、删改或 hallucination，且对模型规模与成本敏感，未覆盖多域、多编码与真实业务场景下的 CSV 变异。

---

## 180. Self-Guided Unsupervised Contrastive Learning for Extreme Zero-Shot Text Classification

**arXiv ID:** 2612.12803 | [PDF](https://arxiv.org/pdf/2612.12803v1)

**作者:** Quang Anh Nguyen `[一作]` (Université Paris-Saclay), Hanene Azzag `[通讯]` (Université Sorbonne Paris Nord)

**关键词:** `Computation and Language` `Classification` `Transformer` `Contrastive Learning` `Text`

提出一种名为 CLASP 的对比学习框架，用以解决极端零样本多标签文本分类（极大标签空间且无标注文档-标签对）问题。 创新点在于：①引入 Label‑Aware Cloze Task (LACT) 作为对抗自训练模块，通过删除与伪标签最相似的句子构造更难的正负样本；②使用渐进式课程学习，将训练先集中在 LACT，再逐步转向自训练，抑制伪标签噪声；③结合正则化与 dropout 作为数据增强，提升表示的鲁棒性。 使用技术包括：Transformer‑based 句子编码器（MiniLM）、对比损失、标签描述向量、TF‑IDF 词向量做句子匹配、对抗式 Cloze 训练、逐步混合 LACT 与自训练、正则化项、dropout 作为数据增强。 评估数据集共四个零样本多标签数据集：LF‑Amazon‑131K、LF‑WikiSeeAlso‑320K、LF‑Wikipedia‑500K、LF‑Amazon‑1M，标签规模从 131K 到 1M。 与传统词表匹配（TF‑IDF、BM25）、语义检索基线（SentBERT、SimCSE、MPNet）、自训练模型（ICT、RTS）、层次划分方法（XR‑Linear、TAS‑B）、大模型生成（GPT‑3.5）及 ICXML 变体进行对比。CLASP 在所有四个数据集上均实现了最高的平均 P@1、P@3、R@1、R@3，并在大多数单指标上保持领先，整体表现最优。 局限性包括：对标签描述的语义质量高度依赖；假设标签空间静态，无法处理动态或演化的标签；部分性能提升源自预训练编码器，未能完全独立验证方法本身的增益。

---

## 181. Task-Level Compute Energy of Asynchronous VLA Execution: A Preregistered Real-Robot Study

**arXiv ID:** 2612.12567 | [PDF](https://arxiv.org/pdf/2612.12567v1)

**作者:** Ruiyang Zhang `[一作]` (Chinese University of Hong Kong), Wu Yuan `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Computational Efficiency` `Multimodality`

在真实机器人上开展预注册实验，比较阻塞式（blocking）与固定网格异步（asynchronous）执行契约，测量两种契约下整个尝试（包括失败尝试）对 Jetson AGX Thor 计算平台输入功率的能耗差异。 创新点在于：①首次在物理机器人上计量并比较两种 VLA 执行契约的总能耗，②采用预注册设计并严格记录失败尝试，③构建两项能耗分解模型（等待时间与请求成本）和分界点分析，阐释异步执行在首轮尝试能耗下降但在平均能耗上未显著优势的原因。 使用技术包括：
- 视觉‑语言‑动作（VLA）策略（finetuned checkpoint，bfloat16 语言/动作 transformer + float32 视觉模块）；
- NVIDIA Jetson AGX Thor 计算平台配合 INA238 电源监测器；
- SO101 六轴位置控制机械臂与双摄像头（640×480@30Hz）；
- 固定网格异步契约（每30步请求一次）与阻塞契约；
- 负载单元与杠杆构成的自动完成检测；
- 统计方法：Hodges–Lehmann 中位差、bootstrap 95% 区间、能耗分解公式、分界点（break‑even）计算。 数据集与实验样本：
- 45 条人机演示用来 fine‑tune 策略；
- 44 个不同方位的立方体位置（每个块 1 次）形成 246 对齐块（492 次尝试）；
- 264 计划块（包含 12 次会话）但 18 块因缺失重录而被排除；
- 额外的 88 次尝试用于 NFE 3/6 的估计研究。 比较方法：对每对块计算能耗差异，使用 Hodges–Lehmann 中位差作为典型差值，配合 95% 区间；并报告总能耗比、平均能耗差、超时率差、每完成一次任务的能耗比。结果显示：
- 异步执行在首轮尝试平均能耗下降 144 J（≈20%）且差异显著；
- 总能耗比为 0.923（95% 区间 0.815–1.039），即整体能耗略低但区间包含 1；
- 超时率相近（≈17%），但异步超时成本更高，导致平均能耗未出现显著优势；
- 计算分界点显示若异步超时率高出阻塞 3.9pp即可实现能耗平衡。 局限性：
- 仅在单一任务（pick‑and‑place）、单一机器人与单一计算平台上验证；
- 未测量机械臂执行能耗，可能隐藏额外差异；
- 固定网格异步契约未考虑基于已执行动作的动态调整；
- 能耗边界仅包含计算平台输入功率，未考虑电源管理与系统启动/休眠开销；
- 超时上限 120 s 设定影响结果，若设定不同可能得到不同结论；
- 观察到的功率跳变（第 9 次会话起）来源不明，可能对能耗分布产生影响；
- 推理未进行编译加速，推理时间较长，若推理更快，等待时间占比及能耗差异会有所变化。

---

## 182. Learning to Cooperate with Emergent Reputation and Consequence Reasoning

**arXiv ID:** 2612.12999 | [PDF](https://arxiv.org/pdf/2612.12999v1)

**作者:** Tianyu Ren `[一作]` (University of Manchester), Fernando P. Santos `[通讯]` (University of Amsterdam)

**关键词:** `Multiagent Systems` `Reinforcement Learning` `Graph`

设计并实现了 LERC 框架，联合学习声誉评估规则与行为策略，使多智能体在没有预设社会规范的情况下通过间接互惠实现可持续合作。 创新点主要包括：①将后果推理（consequence reasoning）嵌入价值估计，显式考虑行为对未来声誉与后续交互的影响；②使用注意力机制构建上下文敏感的评估策略，支持私有声誉与异质环境；③采用双策略（行为策略 + 评估策略）实现中心化训练、去中心化执行；④在理论上证明后果推理可扩大合作平衡区间。 技术手段：多智能体强化学习（MARL）中心化训练与去中心化执行（CTDE）；Actor-Critic 结构与 Q-cons 推理；注意力网络用于评估策略；对照差异奖励（Social Relationship）与回溯性评价；实验中使用 PyTorch/ RLlib 框架。 数据集与环境：1) 对称矩阵 Prisoner’s Dilemma（多种 (T,S) 组合）；2) Sequential Social Dilemma（SSD）— 3×3 硬币收集网格游戏；3) Commons Harvest Open（Harvest）——七智能体资源采集环境；实验覆盖不同规模、不同奖励结构，使用 12 种随机种子。 比较方法：与 IPPO、基于固定规范的 RL-IS/SS/SJ/SH、LR2、AdAlign、LOLA、COMA 等基线对比；在 PD、Coin 和 Harvest 环境中，LERC 在合作率、奖励、Gini 系数等指标均明显优于所有基线；在联盟评估中 LERC 对所有对手均能获得最高联合奖励。 限制与不足：①假设声誉收敛速度快于策略适应，仅在固定规范下有解析结果；②对他人行为的近似基于自身策略，可能在高度异质或人机协作场景下失效；③训练需要可观测邻居的局部行动信息；④SSD 评估仅至七智能体，未检验更大规模；⑤缺乏公开数据集与人类实验验证。

---

## 183. Which ELBO Do We Actually Use? On Posterior Factorizations in Variational Autoencoders with Gaussian Mixture Priors

**arXiv ID:** 2612.12847 | [PDF](https://arxiv.org/pdf/2612.12847v1)

**作者:** Giuliano Taccogna `[一作]` (Fraunhofer Institute for Industrial Mathematics), Claudia Redenbach `[通讯]` (University of Kaiserslautern-Landau)

**关键词:** `Machine Learning` `Generation` `Representation Learning` `Auto Encoder` `Image` `Text` `Tabular`

本文对已存在的高斯混合先验变分自编码器（VAE）的变分目标进行了系统比较与理论分析。 创新点在于：①给出ELBO在所有可行因子化（q(z|x)q(c|z)）中的通用分解，揭示“核间隙”对聚类结果的影响；②将文献中三种单样本估计器归类为三类模式，指出部分方法的目标与假设不一致；③证明某些偏置估计器在期望下仍是对数似然的下界；④提出关于均值场核间隙导致聚类退化的猜想，并在三大数据集上验证。 使用技术包括：Kullback‑Leibler链式法则、ELBO分解、重参数化采样、单样本与多样本Monte‑Carlo估计、解析平均化、预训练、总变差与KL界定、聚类评估指标（ACC、macro F1、占用熵）。 实验使用的公开数据集有 MNIST（784维、10类）、Reuters‑10k（2000维、4类）和 HHAR（561维、6类）。 比较方法：对同一超参设置下，使用不同核（STR、AN、AM、GM）训练模型并记录 ELBO、核间隙、ACC、macro F1、占用熵。实验结果表明：在预训练不足时，带有非零核间隙的变体往往聚类退化（ACC、macro F1下降、占用熵低）；随着预训练充分，这些差异消失，四种核在最终性能上相当。 局限性：仅研究了最简单的因子化族（q(z|x)q(c|z)），未扩展到更复杂的潜在结构或其他因子化；实验仅覆盖三大数据集，未检验更大规模或不同分布的情况；单样本估计器分析，未探讨多样本或其他采样策略的影响。

---

## 184. ViTacDex: Visuo-Tactile Policy Learning for Dexterous In-hand Object Reorientation

**arXiv ID:** 2612.12760 | [PDF](https://arxiv.org/pdf/2612.12760v1)

**作者:** Max Yang `[一作]` (University of Bristol), Nathan F. Lepora `[通讯]` (University of Bristol)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Pose Estimation` `Transformer` `Knowledge Distillation` `Point Cloud` `Multimodality`

本文提出了ViTacDex框架，能够在多种物体与手势下实现无视角、无标记的手内物体重新定向。 创新点在于将目标轴角旋转作为条件任务，同时通过两阶段教师-学生策略蒸馏，结合点云、姿态、触觉与本体感知，实现对视觉遮挡与噪声的鲁棒性。 使用了深度强化学习、教师-学生蒸馏、点云随机化、遮挡感知姿态跟踪、触觉感知模型以及多模态Transformer融合架构。 训练使用了200多种从YCB、ContactDB、Google Scanned Objects及Blender生成的多形状对象；测试在14种真实物体上进行。 与仅视觉、仅触觉或本体感知的基线相比，Visuo‑Tactile策略在仿真和真实环境中均显著提升成功率（平均成功数从~1.8提升到~5.7），在遮挡、背景噪声和无姿态跟踪等极端场景下依然保持高达约70–80%的成功率。 主要局限是对高纵向比物体的反应仍受仿真与真实差距影响，且在完全遮挡或透明物体时仍需更精细的姿态估计；未来工作需进一步缩小 sim‑real 间隙并扩展至全6D姿态与翻译任务。

---

## 185. Plan2Stream: Real-Time Long Audio-Video Generation with Continuous Planning

**arXiv ID:** 2612.12018 | [PDF](https://arxiv.org/pdf/2612.12018v1)

**作者:** Lin Zhao `[一作]` (Adobe Research), Yifan Gong `[通讯]` (Adobe Research)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Audio` `Video` `Multimodality`

未提供具体研究内容 未提供创新点说明 未提供使用的技术方法 未提供所使用的数据集 未提供方法比较与性能结果 未提供研究局限性说明

---

## 186. Approximate Bayesian inversion of geophysical data using flow maps

**arXiv ID:** 2612.13490 | [PDF](https://arxiv.org/pdf/2612.13490v1)

**作者:** Lin Zhou `[一作]` (Xi’an Jiaotong University), Niklas Linde `[通讯]` (University of Lausanne)

**关键词:** `Machine Learning` `Optimization` `Diffusion model` `Score-based Model` `Flow-based Model` `Ordinary Differential Equation` `Tabular` `Time Series`

通过构建基于流图的Corrected Diffusion Posterior Sampling（CDPS）变体，实现了对地球物理逆问题（井位线性与地震非线性）的近似后验采样，显著减少了所需的生成步数。 创新点在于将流图平均速度预测与一阶端点误差的高斯似然评分相结合，形成了一个可在较少步骤内完成的快速后验推断框架。 采用流图、随机插值、ODE求解、一阶误差统计与似然评分计算以及对数评分等深度生成技术。 使用4500个多高斯声学阻抗模拟样本作为训练集，并在测试中使用两点井位数据和七条稀疏地震记录作为观测。 与解析线性后验、传统DPS/CDPS及流匹配方法对比，线性条件下30步得到WRMSE≈0.78、误差均值≈0.12，非线性条件下100步得到WRMSE≈1.01、SSIM≈0.965，单个样本的采样时间约22秒。 主要局限在于早期生成步骤中误差放大导致似然评分失真，且误差模型假设为高斯，难以满足更复杂地质先验的非高斯特性。

---

## 187. Discovering Circuits by Factorizing Weight-Activation Products

**arXiv ID:** 2612.13196 | [PDF](https://arxiv.org/pdf/2612.13196v1)

**作者:** Johannes Bertram `[一作]` (University of Tübingen), Luciano Dyballa `[通讯]` (IE University)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Convolutional Neural Network` `Transformer` `Image`

通过对神经网络中权重-激活乘积的arbor矩阵进行非负矩阵分解，并逆向传播得到的因子，提出 Backward Factor Tracing (BFT)，能够把网络拆解为可解释的树状电路，揭示各层如何构造概念。 创新点在于将关注点从单层激活转移到连接权重本身，用NMF逆向分解生成可解释电路树，并且不需要梯度、参考输入或模型改造。 技术手段包括构造arbor矩阵、正负分离后进行NMF、逆向传播权重筛选、因子指纹构建以及基于BFT重要性排序的剪枝。 实验数据集涵盖MNIST（even/odd分类）、CIFAR‑10 CNN、ImageNet预训练的SqueezeNet，以及TinyViT等模型。 与传统激活空间分解、梯度归因等方法相比，BFT 的因子指纹在类可分性上优于网络本身的特征，且剪枝实验表明对目标类的破坏速度显著快于随机或低重要性剪枝。 局限性包括：对大规模层需要空间池化或投影、无法处理残差/循环结构、结果受输入样本集影响、在 ImageNet 等大模型上类特异性证据减弱，以及未在非图像任务上验证。

---

## 188. An Override-Aware Classifier for Transparent AI

**arXiv ID:** 2612.12620 | [PDF](https://arxiv.org/pdf/2612.12620v1)

**作者:** Ruvarashe Shalom Madzime `[一作]` (University of Western Cape and CAIR), Thomas Meyer `[通讯]` (University of Cape Town and CAIR)

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Tabular` `Biomedical Data` `Finance Related`

提出并实现了 Defeasible Horn Classifier with Exceptions (DHCE)，一种将默认规则与其异常规则结合的可解释分类器，并利用 Answer Set Programming 学习最优规则集。 创新点在于：① 将“通常…除非…”的非单调推理结构直接嵌入规则中，提供可追溯的默认‑异常对；② 通过 ASP 对规则优先级进行全局优化，保证最优准确率与模型简洁度；③ 设计了分层结构（默认、异常、回退、兜底）实现一步一步的解释。 技术实现基于 Answer Set Programming（Clingo + clasp）进行约束编码和优化；使用 Horn 规则集、优先级排序、字面数约束等手段来学习规则；同时采用二进制特征化处理和阈值化。 使用 UCI 三个公开数据集：Breast‑Cancer Wisconsin (10 二元特征)，German Credit (21 二元特征)，Ionosphere (35 二元特征)。 在与 SBF（Short Boolean Formula）基线相同的 10 次 50/50 随机拆分评估下，对比训练/测试误差、模型体积与运行时；DHCE 在 Breast‑Cancer 上误差下降 1.5%，在 German Credit 和 Ionosphere 与 SBF 达到相同误差；虽然求解时间约 3–7.3 小时，但模型提供了更清晰的默认‑异常解释和层级覆盖信息。 局限性包括：仅支持二元特征与二分类；ASP 求解器在特征维度大或样本量大的数据上扩展性差；未与 LIME/SHAP 等后置解释器直接对比；未来需要扩展到多分类、数值/序数特征，以及改进求解效率。

---

## 189. Computing an Accuracy-Complexity Tradeoff Frontier of Sum-of-Rules Models

**arXiv ID:** 2612.11962 | [PDF](https://arxiv.org/pdf/2612.11962v1)

**作者:** George Lyu `[一作]` (Massachusetts Institute of Technology), Rahul Mazumder `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Machine Learning` `Classification` `Optimization` `Computational Efficiency` `Explainability and Interpretability` `Tabular`

本文提出一种新的 Sum‑of‑Rules（SoR）模型训练框架 SURPASS，能够在一次运行中同时生成一组不同准确率与复杂度平衡点（Pareto 前沿）的模型集合。 创新点在于：① 将进化算法（NSGA‑II）与基于数学优化的迭代硬阈值方法（DFODescent）和局部搜索规则重优化（RuleReoptimize）结合，实现在从零开始构造规则的同时生成多目标 Pareto 前沿；② 无需预先训练树集成，避免了规则提取的昂贵整数规划；③ 支持任意数量的复杂度目标（如规则数、拆分数、特征数等）。 采用的技术包括：迭代硬阈值（DFODescent）求解带稀疏约束的损失函数；局部搜索规则重优化（RuleReoptimize）通过拆分替换和最佳拆分搜索提升规则质量；NSGA‑II 多目标演化框架用于维护和更新前沿；子采样加速、L1/L2 正则化、线性/逻辑回归损失函数；量化复杂度指标（规则数、拆分数、特征数等）。 实验使用了 16 个调优集和 44 个 OpenML 基准集，涵盖回归与二分类任务，样本量从 1k 到 1.66M，包含连续与分类特征，特征维度多样且大多数数据含多类别特征。 与 8 种基线（GLRM、Tree Extract、FIRE、FIGS、RuleFit、Boosted Rules、FCOGB）以及自实现的 DEAP NSGA‑II 进行对比，评估指标为超体积（hypervolume）与平均排名。结果显示：在 2 目标和 3 目标设置下，SURPASS 在 38/40/43 数据集上超体积最高、排名最低；在样本量超过 100k 的数据集上，SURPASS 的训练时间最短，平均每个前沿仅约 30–34 秒；在大规模数据上优于所有基线。 局限性包括：① 对高维或极大数据仍需子采样，可能影响精度；② 在规则数较高时，与最优解的误差增大；③ 目前未提供理论最优性保证；④ 多目标扩展（>3 目标）会显著增加计算时间；⑤ 对非常稀疏或特征数极多的数据适应性尚待进一步验证。

---

## 190. CLORB: Augmenting ORB with Self-Generated Global Context

**arXiv ID:** 2612.12536 | [PDF](https://arxiv.org/pdf/2612.12536v1)

**作者:** Masaki Satoh `[一作]` `[通讯]` (Morpho, Inc.), Masaki Satoh (Morpho, Inc.)

**关键词:** `Computer Vision and Pattern Recognition` `Image`

提出CLORB方法，通过自生成全局线对应关系和CLAD描述子增强ORB匹配性能，并实现迭代改进。 利用匹配的关键点连线生成自适应线对应，并将CLAD二进制描述子与ORB拼接，实现兼容Hamming距离的全局上下文增强。 结合ORB关键点检测、CLAD描述子生成、随机线采样与压缩、迭代匹配以及基于Hamming距离的匹配技术。 在HPatches平面场景、TUM RGB‑D SLAM室内场景和棋盘标定序列上进行实验。 与标准ORB对比，使用转移误差或极线误差衡量，CLORB在少数迭代内显著减少错误匹配并提升匹配数，计算时间保持在约5–6 ms/迭代。 对非平面场景的线对应假设受限，压缩CLAD会丢失部分细节，且实现仍未充分优化实时性能。

---

## 191. Seeing the Conflict, Choosing Wrong: Diagnosing Explicit Reasoning Under Multimodal Knowledge Conflict

**arXiv ID:** 2612.12306 | [PDF](https://arxiv.org/pdf/2612.12306v1)

**作者:** Xingming Li `[一作]` (National University of Defense Technology), Qingyong Hu `[通讯]` (Intelligent Game and Decision Lab)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Chain-of-Thought` `Vision Language Model` `Multimodality` `Benchmark`

本文通过构建KC‑Triad基准，研究显式推理在多模态知识冲突中的效果； 创新点在于提出Binding–Selection Gap诊断框架，揭示推理过程中对源绑定的提升并不必然导致正确选择，并设计无训练的Task‑Conditioned Reasoning Routing（TCRR）方法利用任务注意力比例重新加权推理轨迹； 主要技术包括链式思维（CoT）/思考式推理、注意力比率计算、推理轨迹内部重权重、与多种基线（直接/指令式、FoV、CoCoA、CK‑PLUG等）对比； 使用新收集的KC‑Triad数据集（2973个问答实例，覆盖视觉、文本、参数源的所有双向冲突），并在多模态模型上进行评测； 在InternVL3.5-8B、Qwen3‑VL‑8B等模型上，TCRR在11/12配置中均显著提升，平均准确率提升约4–7个百分点，且在推理导致下降的场景能恢复50%–100%的损失； 局限性包括：TCRR仅在已完成推理轨迹上操作，无法解决推理初期源绑定错误；对极长推理轨迹或非常难的冲突场景提升有限；并且仍需进一步验证跨任务的普适性。

---

## 192. Inferring GNSS Spoofing Parameters from Estimator Residual Sequences

**arXiv ID:** 2612.12256 | [PDF](https://arxiv.org/pdf/2612.12256v1)

**作者:** Frederick Owusu-Ambrose `[一作]` (North Carolina Agricultural and Technical State University), Abdollah Homaifar `[通讯]` (North Carolina Agricultural and Technical State University)

**关键词:** `Information Retrieval` `Anomaly Detection` `Autonomous Driving` `Recurrent Neural Network` `Convolutional Neural Network` `Time Series` `Sequential`

研究了如何利用GNSS定位递归估计器产生的残差序列逆向恢复伪造攻击参数。 创新点在于将伪造参数恢复表述为估计器诱导的逆问题，并通过有限窗口可恢复性分析与Jacobian信息矩阵提供本地可识别性理论。 采用Unscented Kalman Filter生成残差，基于Jacobian构造信息矩阵进行条件分析，并用非线性最小二乘优化及多种监督学习（线性回归、随机森林、SVR、XGBoost、LSTM、TCN、ResNet、InceptionTime、TST等）实现参数估计。 使用KITTI自动驾驶数据集，在此基础上合成步进和斜坡型伪造轨迹进行实验。 通过与直接模型求解、固定窗口回归和序列学习方法对比，发现序列学习方法误差最低，直接模型仍在秒级完成，学习方法在毫秒级实时性上占优。 局限性包括仅考虑step和ramp两种伪造模型、预先已知攻击起始时间、对更复杂时变伪造的适应性不足，且直接优化在实时性方面仍显慢。

---

## 193. Exposure-Conditioned Depth-Free Space-Variant Defocus Augmentation for Single Domain-Generalized Detection

**arXiv ID:** 2612.13333 | [PDF](https://arxiv.org/pdf/2612.13333v1)

**作者:** Linh Trinh `[一作]` (University of Antwerp), Ali Anwar `[通讯]` (University of Antwerp)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Domain Adaptation` `Data Synthesis` `Image` `Benchmark`

提出了基于前向相机成像流程的单源域泛化增强框架，融合空间变异散焦与曝光条件的传感器噪声； 创新点在于将光学、传感器与渲染阶段耦合起来模拟真实相机采集过程，并通过无深度信息的空间变异散焦（DFSVD）和曝光条件噪声模型（ECSN）生成物理一致的多样化样本； 使用深度无关散焦模型、Poisson–Gaussian 噪声采样、图像信号处理（ISP）以及软遮罩分割进行对象级调制； 在三大 DGOD 基准上评估：Diverse Weather（DW）、Real to Artistic（R2A）和 Cityscapes-C（C2C）； 与现有单源 DGOD 方法（如 Div、PhysAug、OA-Mix、DivAlign 等）以及 VLM/Diffusion 基线相比，本文方法在平均 mAP 上持续领先，尤其在极端天气、艺术风格与合成噪声等情境下表现突出； 局限性包括：对数字后处理和复杂天气的适应性不足、训练时计算成本较高（DFSVD 需大尺寸卷积），以及对极端光学变化的覆盖范围仍有限。

---

## 194. CAMEL: Capability-Aware Motif Self-Evolution for Video LLMs

**arXiv ID:** 2612.12962 | [PDF](https://arxiv.org/pdf/2612.12962v1)

**作者:** Yuchen Sun `[一作]` (Xi'an Jiaotong University), Wei Xi `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Graph Neural Network` `Large Language Model` `Vision Language Model` `Reinforcement Learning` `Retrieval-Augmented Generation` `Video` `Text` `Multimodality`

本文提出了一种基于能力感知的图式自进化框架，利用层次化时空知识图与共享的图式模板实现视频大语言模型的递归自我提升。 创新点在于将任务生成与能力诊断统一到同一三层图式空间，采用缺陷引导的任务采样、零帧盲测过滤语言捷径，并用图式验证的 GRPO 训练模型，显著提升了多跳时空推理能力。 核心技术包括：层次化时空知识图构建、三层图式（单跳、两跳、多跳）模板、零帧盲测、图式诊断与路由、基于图式的多项选择题生成以及 GRPO 强化学习。 在训练时使用600段无标注的 LLaVA-Video-178K、CG-Bench 或 Open-o3-Video 视频；在评测时覆盖五大长视频基准（VideoMME-Long、Video-Holmes、LongVideoBench、LVBench、MLVU）以及四个 Video-Oasis 过滤子集。 与 Video-Zero、VisPlay 等自进化基线相比，本文模型在 32 帧输入预算下，在全基准平均上提升 0.57pp、在 Video-Oasis 子集平均上提升 1.30pp，并在所有基线中取得最佳 32‑帧峰值，证明了能力感知路由与图式验证的有效性。 局限性包括对 32 帧输入预算的依赖、对图式构建质量的敏感、在极长时序或多线索推理（如 Video-Holmes 奥特）上的提升有限，以及在更大规模或更稀疏数据场景下可能需要进一步优化图式检索与自诊断策略。

---

## 195. Rethinking LLM-based Web Vulnerability Scanning with Bounded Agency

**arXiv ID:** 2612.13578 | [PDF](https://arxiv.org/pdf/2612.13578v1)

**作者:** Gianluca De Stefano `[一作]` (CISPA), Giancarlo Pellegrino `[通讯]` (CISPA)

**关键词:** `Cryptography and Security` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Multimodality`

设计并实现了一个基于LLM的工作流感知Web漏洞扫描器，采用有限代理模式通过任务生成、执行、评估与漏洞检测闭环实现状态感知的深度探索。 创新点在于把LLM限定在语义决策层，核心扫描逻辑保持显式控制；持续任务提取、状态共享、回溯与视觉感知相结合，使扫描器在覆盖率与漏洞发现上突破传统爬虫。 使用OpenAI GPT‑4.0（多模态）作为LLM后端，配合Puppeteer进行浏览器驱动，LangChain处理提示与结果；实现任务生成、执行与评估的结构化接口。 采用17个真实Web应用实例（8个项目共16个版本+1个热门SPA）与已知XSS/SQLi CVE，作为覆盖率与漏洞检测基准。 与10个传统与2个agentic渗透工具在24h时间预算下比较，覆盖率指标（代码、表单、已知漏洞端点）与漏洞发现精度；该工具在11/17实例中首位，报告49个真阳性（13未知），精度23%，比其他工具高。 局限在于仅评估XSS/SQLi、仅使用PHP应用、对LLM成本与可部署性未深入探究；视觉与重试对成本有影响，模型替代方案性能下降，未来需扩展到其他漏洞类型和低成本模型。

---

## 196. Learning Spatial Priors on Unstructured Meshes for Electrocardiographic Imaging

**arXiv ID:** 2612.13394 | [PDF](https://arxiv.org/pdf/2612.13394v1)

**作者:** Manuel Haas `[一作]` (University of Bonn), Alexander Effland `[通讯]` (University of Bonn)

**关键词:** `Machine Learning` `Restoration` `Mesh` `Biomedical Data` `Electrocardiogram`

提出了一种针对曲面和二维域上函数的学习型变分正则化方法，并通过该正则化实现对电冠图像、逆热方程和有限视角光声图像等反演问题的重构。 创新点在于：① 在曲面上直接构造基于测地距离与方向的可旋转滤波器；② 将弱凸的差分Huber势能与滤波器响应结合，实现对噪声与尖锐结构的区分；③ 采用有限元离散化，使正则化可在不同网格上直接应用；④ 通过双层优化与隐式微分学习正则化参数，保持物理前向模型并提升重构精度。 技术包括：测地极坐标下的可旋转滤波器设计、弱凸潜能函数、有限元离散化、渐进非凸优化、双层优化与隐式微分、Adam自适应优化。 数据集为：100个心胸几何体（包含四个起搏点）通过eikonal-伪双域模型生成的心肌电位；另外还有400个初始温度场与光声源场，用于热方程和光声反演的训练/验证/测试。 与传统的第一阶Tikhonov和总变差正则化对比。学习正则化在ECGI上平均相对L²误差降幅约10%，在激活时间误差上降低约10%；在逆热方程和光声图像中也获得最低误差，尤其在视角受限时优势更明显。 局限性：仅利用空间先验，未充分利用时间一致性；训练使用仿真数据，可能对真实测量误差与几何不确定性不鲁棒；双层优化与非凸目标计算量大；正则化参数对不同数据集敏感，需更多实验验证。

---

## 197. Conversation FM: Tuning into Any Conversation in Acoustic Spaces

**arXiv ID:** 2612.12241 | [PDF](https://arxiv.org/pdf/2612.12241v1)

**作者:** Liu Yang `[一作]` (University of Washington), Shyamnath Gollakota `[通讯]` (University of Washington)

**关键词:** `Sound` `Recognition` `Segmentation` `Autonomous Driving` `Safty and Privacy` `Transformer` `Large Language Model` `Audio` `Text` `Time Series`

提出 Conversation FM 系统，利用单个紧凑麦克风阵列实时分离车内（或共享空间）每个说话者的语音，随后将语音转写为带时间戳的文本，并用小型离线语言模型将各说话者归组为不同的对话通道，类似于 FM 电台调频。 创新点：① 通过座位条件化联合分离网络（Seat‑conditioned Joint Separation Network）在极低延迟下同时分离多达五个座位的声音；② 在分离后将时间戳与内容同时编码为一条“定时转录”，并用小型（0.6B 参数）语言模型联合时间与内容进行对话归组；③ 通过合成动态场景（joins/leaves、phone call、switch 等）训练模型，能够在对话数目未知且随时间变化的情境下实现实时对话跟踪；④ 该系统在设备端完成，保证隐私并实现实时（RTF<1）。 技术：四麦克风小型阵列；基于 TF‑GridNet 的声学分离网络，使用 FiLM 层处理前后排差异；多头自注意力实现座位间能量竞争；检测头判断座位活跃度；端到端 ASR（Qwen3‑ASR‑1.7B）+ 词级对齐；小型 Qwen3‑0.6B 语言模型做对话归组；基于 150 s 语料窗口每 10 s 决策；完整系统在 OnePlus 15 手机上实现实时运行。 数据集：① 车内用四麦克风阵列录制的 6 h 话筒声，包含不同坐姿、噪声场景；② 9 名真实说话者在车内的 2.5 h 自然对话；③ 合成动态场景由 AMI、CANDOR、Seamless Interaction、SpokenWOZ 等单一对话语料合成而来，覆盖 7 种事件类型；④ 噪声测试集 30,000 条 4 s 混合样本（路噪、空调、音乐、播报等）。 对比方法：MVDR（需 oracle 干扰协方差）、FaSNet‑TAC、SpatialNet、DSENet。实验表明：在车顶与仪表盘两种安装位置，本文模型的 exact‑match 精度均 >99%（比 DSENet 仅 1–2 % 高），SI‑SDRi 约 15–20 dB；在多说话人 WER 下降至 7.8–16.1%（混合模式从 >90% 降到可接受水平）。对话归组方面，本文小模型在静态场景下 >90% 准确，动态场景 80–85%；相较于仅用时间或仅用内容的基线，提升 5–15%；与 552B 参数的 DeepSeek‑V4.1‑Flash 相比，0.6B 模型在绝大多数场景下更稳健且更快。系统实现实现实时（每 10 s 决策平均 8.6 s 内完成）。 局限性：① 对话归组需要 10–20 s 的上下文，短暂的跨组交互（单句问候）可能被误分；② 对极短语或仅有“mm‑hm”之类背调的说话者识别困难；③ 仅训练于车内座位布局，无法直接扩展到更大空间或不同座位数量；④ 未考虑说话者换座或多媒体交互时的定位漂移；⑤ 语言、文化及方言差异对时间/内容模型的适用性尚待评估；⑥ 端到端延迟仍高于 20 ms，无法直接用于耳机或助听器的低延迟回放。

---

## 198. Calibrated uncertainty for AI agents on a re-implemented qubit system-identification benchmark: a conformal study

**arXiv ID:** 2612.12317 | [PDF](https://arxiv.org/pdf/2612.12317v1)

**作者:** Vishwaksena V. Dingari `[一作]` (Independent Researcher), Narahara Chari Dingari `[通讯]` (Worcester Polytechnic Institute)

**关键词:** `Machine Learning` `Large Language Model` `Agentic AI` `Benchmark`

本文构建了单量子比特实验模拟任务 QLB-mini，评估代理在预测概率时所给出的置信区间（intervals）的覆盖率，并比较了多种 conformal 预测方法的表现。 创新点包括：①首次提出 QLB-mini 作为可复现的单量子比特基准；②系统分析了模型拟合误差（misspecification）导致的覆盖率失效；③揭示了分组覆盖率缺口被平均覆盖率掩盖的现象；④证明只有在移位条件下提供标记数据（matched recalibration 或 adaptive conformal inference）才能恢复覆盖率；⑤对多种 conformal 方法（分层、学习尺度、CQR、ACI 等）在不同数据分布下进行全面对比。 使用的技术包括：最小二乘拟合、delta 方法、参数化自助法、split conformal prediction（查询级、剧集级、Mondrian 版本）、learned‑scale、conformalized quantile regression、adaptive conformal inference、加权 conformal prediction、分层子采样；以及语言模型直接输出与代码执行两种代理实现。 数据集为 QLB-mini 的 300 个校准剧集（家族 A–C），300 个测试剧集（包含在分布内、少 shots、家族 D、E、F 四种移位），语言模型实验使用 40 个测试剧集；同时与公开的 Quantum Lab Bench 卡片进行了交叉检验。 比较方法：以每个查询的覆盖率（coverage）和平均区间宽度（width）为指标；对比代理自报区间、split conformal 校准区间以及在移位条件下的 matched recalibration 与 ACI。结果显示：最小二乘代理自报区间在分布内覆盖率仅为 0.569，移位后降至 0.163；split conformal 在分布内恢复至 0.894，但在不同家族间差异明显；matched recalibration 使覆盖率恢复到约 0.90，但区间宽度显著增大；语言模型自报区间覆盖率低至 0.28–0.71，校准后宽度几乎与常数预测器相当。 局限性：①QLB-mini 为重新实现，非原始 Quantum Lab Bench 基准，结果无法直接迁移到官方 benchmark；②实验仅覆盖单量子比特，无法验证多量子比特情形；③语言模型实验样本量小（40 条），且仅测试少数模型；④部分方法（如 ACI）在样本量有限时保证松散；⑤对分层子采样等方法的参数设定有限，未进行完整的超参数搜索。

---

## 199. Interpretable Specifications for Sequential Refinement of LLM Output

**arXiv ID:** 2612.11784 | [PDF](https://arxiv.org/pdf/2612.11784v1)

**作者:** Samuel Chege Maina `[一作]` (Microsoft Research Africa), Elizabeth A. Ankrah `[通讯]` (Microsoft Research Africa)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Generation` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

提出一种基于Sequential Monte Carlo的跨语言输出修复框架SGOR-SMC，能够在不改变模型结构的情况下逐步纠正LLM生成结果的指令偏差。 核心创新在于：①把指令拆解为六元结构规范（任务类型、约束、必需要素、禁用要素、输出结构、语用要求）；②以该规范为目标分布，利用SMC对完整输出进行粒子采样与重采样；③结合变异粒子、Rao-Blackwell化、适应性温度、系统重采样等多重方差降低技巧，显著提升修复可靠性。 使用的技术包括：大型语言模型（GPT‑4.1、Llama‑3.3‑70B、GPT‑5.5）在生成、提取、评估与修复四个角色；六元规范提取与评估的prompt设计；Sequential Monte Carlo（粒子滤波）与变异核；Rao‑Blackwell化、温度自适应、系统重采样等方差降低方法。 数据集为30个多语种维基百科段落，配合六类任务（摘要、创意写作、逻辑推理、多跳推理、因果推理、跨文化多跳推理）和五种语言（英语、斯瓦希里语、德语、葡萄牙语、阿拉伯语），共生成2636条基础输出并在此基础上进行修复，产生4532个最终输出。 与三种基线（单步整体重写SCR、单粒子顺序修复ICA、无粒子迭代修复DCI）在匹配项上比较。SGOR‑SMC在平均提升上最高（+0.183），且方差最低；在匹配项上对SCR (+0.151)、ICA (+0.101)、DCI (+0.059)均显著优越；但DCI在成本上仅为SGOR‑SMC的约1/3，且在15/29单元格中表现更好。 限制包括：①评估指标主要为自动化规范匹配，缺乏人工事实/流畅性验证；②粒子数量固定为6，未做自适应粒子数实验；③语言和任务覆盖有限，低资源或非拉丁脚本的通用性待验证；④模型评估者与修复器共享同一模型族，可能产生偏好；⑤方差降低技术复杂，难以直接迁移到其他修复框架。

---

## 200. AERIS-SLAM: Active-Emitter Robust Infrared Structural SLAM for Extreme Low-Light Scenes

**arXiv ID:** 2612.13533 | [PDF](https://arxiv.org/pdf/2612.13533v1)

**作者:** Nathan Shankar `[一作]` (University of Manchester), Pawel Ladosz `[通讯]` (University of Manchester)

**关键词:** `Robotics` `Depth Estimation` `Pose Estimation` `Simultaneous Localization and Mapping` `Image`

提出AERIS‑SLAM，一种在极低光照下利用主动红外投影仪的稀疏视觉SLAM系统，能去除投影点并跟踪场景边界； 创新点在于通过形态学开运算抑制投影点、构造边界特征，并采用相关IR‑深度观测模型与方向加权实现对红外‑深度配准的鲁棒性； 采用形态学开运算、Sobel梯度、边界特征描述子、方向信息矩、相关IR‑深度观测模型、ORB‑SLAM3后端与DBoW2地标匹配等技术； 使用RealSense D455在Vicon标定室内实验室环境下录制的六段轨迹（前后走、正方形两次）在黑暗与微光两种光照条件下的数据集； 与原始ORB‑SLAM3、开运算后ORB、深度ICP以及多种低光增强/重建方法对比，AERIS在黑暗下平均ATE仅7–12 cm（≈0.07–0.12 m），明显优于其他方法； 局限于室内环境，投影点依赖主动红外发射，户外或光源变化大时效果不确定；形态学开运算会丢失小纹理特征，深度采样可能因遮挡导致误差。

---

## 201. MimicPhys: Execution-Aware Video Motion Capture for Humanoids with a Differentiable World Model

**arXiv ID:** 2612.12622 | [PDF](https://arxiv.org/pdf/2612.12622v1)

**作者:** Zejian Kang `[一作]` (Zhejiang University), Xiangru Huang `[通讯]` (Westlake University)

**关键词:** `Robotics` `Pose Estimation` `Generation` `Robotic Intelligence` `Transformer` `Diffusion model` `World Model` `Ordinary Differential Equation` `Video` `Sequential`

本研究通过将闭环追踪控制器嵌入可微世界模型，利用执行误差反馈来微调视频生成器的输出层，从而使仿真中的机器人姿态与平衡更接近原始视频；同时提出了可插拔的RefHead适配器，使任何冻结的参考生成器也能受益于执行监督。 创新点在于①使用可微世界模型在追踪过程中预测未来姿态并将误差反向传播到视频生成器输出层；②引入RefHead插件，在保持生成器权重不变的前提下，通过时间残差网络对导出参考进行自适应修正；③在多步追踪时考虑早期目标对后续误差的累计影响，从而实现更精细的姿态与平衡校正。 核心技术包括可微动力学模型（在 MuJoCo Warp 上实现）、Diffusion Transformer (DiT) 视频生成器、固定的控制器（tracker）、梯度传播至生成器输出层、姿态与平衡损失函数（FK、角度、尾部失衡等）、以及 RefHead 的时间残差网络。 实验基于 AIST++ 舞蹈视频数据集，划分为 841 训练、70 验证、451 测试样本，并同步采集运动捕捉数据以作为监督。 与 8 种基线（InstantHMR、FMPose3D、PoseMamba-L、MotionAGFormer-B、VideoMimic、ViT-H、GVHMR、BeyondRetarget Base）在 MuJoCo Warp 上对 451 条测试视频进行闭环追踪比较；MimicPhys 在 6 项跟踪指标中取得最低误差，跌倒率仅 0.44%（2/451），局部 FK 误差下降 6.1%；RefHead 对所有 8 个生成器均显著降低误差并降低跌倒率。 局限性包括：①依赖固定的控制器和可微动力学模型，若控制器或物理模型变化需重新适配；②仅验证单人单相机舞蹈场景，对多主体或极端动态环境的泛化尚未评估；③需要同步运动捕捉数据作为监督，获取成本较高；④对生成器的改动仅限于输出层或插件，无法直接提升更深层网络的性能。

---

## 202. Temporal Causal Observability: Separating Persistent Causal State from Perceptual Access

**arXiv ID:** 2612.13053 | [PDF](https://arxiv.org/pdf/2612.13053v1)

**作者:** Shang Gao `[一作]` (University of Kassel), Bernhard Sick `[通讯]` (University of Kassel)

**关键词:** `Machine Learning` `Representation Learning` `Time Series` `Sequential` `Video`

研究了时间序列因果表示学习在感知可观测性变化（TCO）下的表现，提出了基于隐藏感知状态的方案Regime-Marginalized Elimination (RME) 来维护冻结的因果状态， 创新点在于将感知可观测性与因果状态分离，构建信息边界并用同步参考评估校正收益，随后设计了RME平均多种感知模式的更新规则， 使用冻结的时间因果表示学习模型（如CITRIS、BISCUIT、CaRiNG、DMS）与同步视角编码、正交条件假设与统计推断框架， 实验数据来自Pong、Voronoi、机器人臂等四种基准，分别使用三同步视角与受控替换（IND、COH）进行感知干预， 与硬性有效性判定、块MAP、均值融合以及稳健滤波（χ²门控、Student‑t）等方法比较，RME在隐藏视角帧上将误差降低约22–78%，在单步更新上也优于其他规则， 局限性包括在无有效视角时更新不如保持预测、以及当多视角同时失效且提供相同错误证据时RME性能下降，未来需考虑关联失效和共享替换的模型。

---

## 203. Discourse Boundaries Shape Context Retrieval in Language Models

**arXiv ID:** 2612.12193 | [PDF](https://arxiv.org/pdf/2612.12193v1)

**作者:** Matthew DosSantos DiSorbo `[一作]` (Microsoft), Harang Ju `[通讯]` (Johns Hopkins)

**关键词:** `Computation and Language` `Retrieval` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

研究语篇边界（如标点、空行或聊天回合划分）如何影响语言模型在随机令牌序列和自然语言推理任务中的上下文检索与信息权重。 首次揭示边界可独立于文本位置显著重塑模型对上下文的注意力分配，并通过机制分析指出注意力头在边界处的关键作用，提出边界敏感性作为解释模型偏差的新视角。 采用对数概率/对数差异量化检索提升；在多模型（Pythia、Qwen 2.5、Gemma 4、SmolLM2、Falcon 3、OLMo 2）上比较单转与分转提示；在GPT‑2小模型中对注意力头进行定量与可视化的机制分析。 使用随机生成的令牌序列进行对照实验，配合14个公开自然语言推理域（如成人人口普查、收入估计等）的事实对，构成实验数据集。 通过log概率提升和“比例-范围摆动”指标对比单转与分转条件，发现分转可使模型对后置事实的权重提升数倍；机制分析显示边界在靠近处对注意力头的影响最大，随距离快速衰减；在多模型中效果一致，且对话回合划分能显著改变模型答案。 局限性包括：机制分析仅在GPT‑2小模型进行，未验证更大模型；多选答案格式下效应减弱；实验仅覆盖单一边界位置，未探讨更长或多轮对话的累积影响；未系统评估边界对检索增强系统或代理工作流的长远影响。

---

## 204. Towards Post-Quantum Blockchain Migration: Benchmarking ML-DSA, FN-DSA, and SLH-DSA in Polkadot Substrate

**arXiv ID:** 2612.13109 | [PDF](https://arxiv.org/pdf/2612.13109v1)

**作者:** Raman Singh `[一作]` (University of West of Scotland), Hitesh Tewari `[通讯]` (Trinity College Dublin)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Text` `Benchmark`

在Polkadot Substrate平台中实现并基准测试了三类NIST公认的后量子数字签名算法（ML-DSA、FN-DSA、SLH-DSA）的多变体性能，涵盖了密钥生成、签名、验证及区块链事务提交等完整流程。 首次在同一区块链框架下完整集成所有NIST后量子签名变体，并采用TOPSIS多准则决策方法对其在实际区块链场景中的实用性进行系统性比较，提供了可直接用于后量子迁移的决策依据。 使用Polkadot SDK、Solochain模板、Subxt客户端以及Rust实现的后量子签名库（qp-rusty-crystals-dilithium、falcon-rs、purecrypto），配合FFT、哈希树、WOTS+、FORs、Merkle树等密码技术完成签名实现与链上验证。 使用1000条随机生成的50 KiB文本消息作为交易负载，在Ubuntu 22.04.5虚拟机（单节点）上执行实验，记录了密钥生成、签名、验证延迟、事务包大小、吞吐量等指标。 通过测量关键路径延迟、终端最终性、事务包大小、吞吐量、块消耗等指标，并对这些指标进行TOPSIS加权排名。结果显示FN-DSA-512在NIST安全类别1、ML-DSA-65在类别3、FN-DSA-1024在类别5表现最佳；SLH系列变体在吞吐量和块利用率上显著落后。 实验仅在单节点环境下进行，未覆盖分布式多节点或跨链交互的真实网络负载；后量子签名算法尤其是SLH系列产生的大型事务包导致块利用率低、内存占用高，限制了其在高吞吐量区块链中的直接应用。

---

## 205. Appearance and Voice-Attribute Embeddings for Cross-Lingual Face-Voice Association

**arXiv ID:** 2612.12696 | [PDF](https://arxiv.org/pdf/2612.12696v1)

**作者:** Min-Yu Tsai `[一作]`, Chung-Che Wang `[通讯]` (Yuan Ze University)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Audio` `Multimodality`

本研究在FLAG 2027挑战中提出了一种面-声关联系统，结合身份嵌入与属性嵌入，并加入性别一致性项。 创新点在于同时利用CLIP图像嵌入和WavLM自监督语音特征，并通过十个随机种子集成与性别一致性修正来提升跨语言无性别负样本性能。 使用FOP网络架构、tanh门控融合、交叉熵+正交投影损失、标准化输入、Adam优化、10种随机种子平均以及性别概率校正。 使用MAV-Celeb v4的70位英语说话人数据，包含多语言（英语、孟加拉）试验，未使用外部训练数据。 通过与官方基线及多种组合模型对比，开发集平均EER从36.92%降至28.24%，评估集平均EER从35.32%降至33.70%，在no_gender轨道显著提升。 性能提升主要依赖性别线索，在性别轨道上效果不佳，且在性别方向移除或同性别对比后误差反而上升，说明模型对性别信息的依赖过大。

---

## 206. TS-ICL v2: A Continuous Time Series Foundation Model for Forecasting, Imputation and Classification

**arXiv ID:** 2612.13610 | [PDF](https://arxiv.org/pdf/2612.13610v1)

**作者:** Etienne Le Naour `[一作]` (EDF), Nicolas Vautier `[通讯]` (EDF)

**关键词:** `Machine Learning` `Representation Learning` `Transformer` `Time Series` `Tabular`

提出并实现了TS-ICL v2，一种时间索引的上下文学习编码-回归Transformer，统一预测、插补及通用时序表示学习。 核心创新包括：①通道独立编码器与跨时变量注意力的回归器；②扩展的合成先验与因果协变量生成器；③对缺失观测与无关协变量的鲁棒性，以及在零样本条件下的强性能。 技术手段包括：Perceiver式编码器、旋转位置嵌入（可变时间）、跨时变量注意力、量化头、合成先验构造、因果DAG协变量生成、随机卷积与Ridge分类器等。 主要数据集涵盖：fev‑bench（100条预测任务）、UCR/UEA分类档案（128/112数据集）、fm‑impute‑bench（33数据集），以及公开的合成与真实时间序列。 与多种零样本TSFMs（Chronos、TimesNet、Informer、TFT等）、Tabular基础模型（FT-Transformer、TabNet等）以及监督插补模型相比，TS‑ICL v2在零样本预测、插补（CRPS、NMAE）和分类（UCR）上均取得最佳或近乎最佳表现，且推理速度显著优于大多数基线。 局限性包括：在某些长周期小时频率预测任务中仍不及基于补丁的模型；冻结表示对长周期或高维多变量序列的泛化有限；模型训练仍需分别针对预测和插补；上下文长度受平方注意力成本限制；对真实不规则事件序列的评估尚未展开。

---

## 207. Learning Generalist CT Representations through Heterogeneous Multi-Model Distillation

**arXiv ID:** 2612.13337 | [PDF](https://arxiv.org/pdf/2612.13337v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition`

---

## 208. ParticleNavigation: Sampling-based Active Inference for Range-based Mobile Robot Navigation on a Prior Map

**arXiv ID:** 2612.12269 | [PDF](https://arxiv.org/pdf/2612.12269v1)

**作者:** Takumi Nakao `[一作]` (University of Tsukuba), Hisashi Date `[通讯]` (University of Tsukuba)

**关键词:** `Robotics` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Reinforcement Learning` `Point Cloud` `Time Series`

提出一种将主动推理与大规模采样推断相结合的机器人导航框架，可在未知初始姿态下实现鲁棒导航。 创新点在于直接对非参数多模态粒子后验分布进行规划与控制，利用GPU并行实现百万粒子推理，并通过信息增益驱动探索行为。 核心技术包括：Stein粒子滤波（SVN + LSH近邻搜索）、GICP观测似然、VFE/EFE主动推理、MPPI（高斯动作分布）以及GPU并行实现。 实验数据集：MuJoCo仿真环境（走廊与合成高混淆场景）以及真实世界 Rover Mini+HOKUYO UTM-30LX-EW 环境。 与无信息增益版本及代表粒子提取的传统导航栈对比；通过成功率和AUC评估。结果显示，在真实环境10次试验均成功（100%），仿真AUC均超过85%（走廊）或>90%（合成）。 局限性：MPPI仅假设高斯动作分布，难以处理高维状态/动作空间；目前仅支持二维范围传感器；长期规划与多模态动作分布处理尚未实现。

---

## 209. Pauli Abstractions for Quantum Circuits

**arXiv ID:** 2612.11797 | [PDF](https://arxiv.org/pdf/2612.11797v1)

**作者:** Aws Albarghouthi `[一作]` `[通讯]` (University of Wisconsin--Madison), Aws Albarghouthi (University of Wisconsin--Madison)

**关键词:** `Programming Languages` `Optimization` `Computational Efficiency` `Benchmark` `Physics Related`

提出了 Pauli 抽象——一种基于 Clifford 表格的量子电路抽象域，用于近似量子电路的转换关系，并以此实现高效的相位折叠（phase folding）优化。 创新点在于：① 把 Clifford 表格视为过度近似的转换约束；② 引入“轴（axes）”约束来捕获非 Clifford 旋转的互易性；③ 在保持 Hadamard gate 信息的同时实现了比传统线性抽象更精确的分析，并且与最近的多项式（polynomial）抽象不可比；④ 将此抽象推广到具有测量、重置、条件和循环的程序；⑤ 在保持精度的前提下，显著提升了折叠速度。 技术包括：基于 Pauli 字符串的 Clifford 表格表示；抽象关系由过渡约束和轴约束组成；利用前像（preimage）定义抽象的具体化；使用哈希（Zobrist 哈希）加速轴匹配；实现了递归抽象、合并、测量/重置的处理；并在 Lean 4 中形式化证明安全性。 使用了三套基准：Feynman（42 圈）、Cobble（38 圈）以及 FTCircuitBench（95 圈），覆盖从 4 到 768 个 qubit、从 23 到 24.7 万门、以及 8 到 9.6 万非 Clifford 旋转的电路。 比较方法：与基于多项式抽象的 StateFold（不同度数）以及传统线性抽象进行对比。结果显示：在所有基准中，PauliAbs 的折叠效果与 StateFold 相当，但运行时间平均快 37–52 倍，部分电路高达 4 位数以上；与线性抽象相比，PauliAbs 速度慢约 2 倍，但在剩余旋转数上比线性抽象更优，几乎从未产生更多旋转。 局限性：① 抽象丢弃了旋转的顺序和角度信息，导致无法识别某些可折叠的旋转；② 对测量和循环的处理采用完全非确定性，忽略了具体测量结果的约束；③ 由于与多项式抽象不可比，可能错过其能够捕获的某些优化；④ 对大规模循环（例如嵌套循环）时，join 操作可能导致抽象过度简化，从而降低精度。

---

## 210. HiFuse: A Hierarchical Visual Fusion Framework for Unified EEG Visual Decoding

**arXiv ID:** 2612.12650 | [PDF](https://arxiv.org/pdf/2612.12650v1)

**作者:** Wenjiang Zhang `[一作]` (Beijing University of Posts and Telecommunications), Suyu Zhong `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Classification` `Generation` `Contrastive Learning` `Time Series` `Multimodality`

提出了一种名为HiFuse的层次视觉融合框架，用于统一EEG视觉解码（检索、分类和重建）。 通过同时考虑视觉先验、网络层级和不同视觉模型的层次融合，解决了EEG与视觉表示之间的保真度、粒度和语义不匹配。 采用对比学习（InfoNCE）与多级加权融合（优先融合、层融合、模型融合）以及多视觉源特征提取，结合EEG编码器与冻结视觉模型。 在THINGS‑EEG（63通道EEG，10位受试者）和THINGS‑MEG（271通道MEG，4位受试者）上进行评估。 与NICE、UBP、NeuroBridge、BrainHIVE、ShallowAlign、SAMGA等前沿方法对比，在THINGS‑EEG上的零样本检索top‑1分别为97.3%（intra）和39.5%（inter），比同类方法提升6–5个百分点；在THINGS‑MEG上亦取得最高或接近最高成绩；分类、重建指标亦达到了最优或领先。 对未见受试者、极大检索库和单次EEG仍存在挑战；同时模型仍依赖预定义的视觉源集合。

---

## 211. ReCAT: Recalibrating LLM Confidence on African-Language Tasks

**arXiv ID:** 2612.12449 | [PDF](https://arxiv.org/pdf/2612.12449v1)

**作者:** Bonaventure F. P. Dossou `[一作]` (Lámɛn Labs), Mame Diarra Toure `[通讯]` (Lámɛn Labs)

**关键词:** `Computation and Language` `Classification` `Transformer` `Large Language Model` `Text` `Benchmark`

开发了一种名为ReCAT的贝叶斯框架，用多种token级和全局置信度信号联合预测LLM答案的正确性并量化不确定性。 创新点在于将序列对数似然、平均token熵、最小token概率和自评概率与任务标识和答案长度一起融入贝叶斯逻辑回归，实现跨语言的校准迁移，并通过后验互信息捕捉缺失校准证据的影响。 使用了贝叶斯逻辑回归、拉普拉斯近似、蒙特卡洛采样、互信息估计以及保守后验可靠性分数等技术。 主要使用AfroBench数据集（13个NLP任务、65个非洲语言，涵盖分类、NLI、问答、推理、翻译、摘要等）。 与四种基准置信度信号相比，ReCAT在AUROC、AURC、Brier分数和ECE上均显著提升（AUROC提升至0.87，Brier下降60‑92%，跨语言留一语言实验中误差降低至≈0.1）。 局限在于需标注校准数据，无法完全证明在未见语言族或模型族中的泛化，跨任务/语言的细粒度差异未充分探究，后验近似与样本共线性可能影响结果，阈值选择和不确定性阈值有限。

---

## 212. Skip Cost in MDS Array Codes: Lower Bounds and High-Rate Zero-Skip-Cost Repair

**arXiv ID:** 2612.12421 | [PDF](https://arxiv.org/pdf/2612.12421v1)

**作者:** Zhiyu Yuan `[一作]` (Capital Normal University), Gennian Ge `[通讯]` (Capital Normal University)

**关键词:** `Information Theory`

本文研究了MDS阵列码在系统节点恢复过程中跳跃成本（skip cost）的理论下界，并在此基础上提出了一种分组构造框架，构造出在高子包化水平下实现零跳跃成本、最优重建率为3/4的MDS码。 创新点在于：①证明了多种已知读模式下的最小跳跃成本下界；②给出了Construction A在所有公共排列下平均跳跃成本的精确下界；③提出分组框架并以此构造出比现有最高速率为2/3的零跳跃码更高的3/4速率码；④利用Cauchy矩阵与符号扩展保证MDS性质。 主要技术手段包括图带宽与最小割下界、子空间属性分析、分组框架的设计、Cauchy矩阵构造、符号映射与域同态简化行列式计算等。 该工作完全基于理论分析与构造，不涉及任何实验或数据集；所有结论均在符号算术和有限域理论框架内证明。 通过与现有零跳跃码（率为2/3）和其他高效修复码的理论比较，本文证明在子包化水平可扩大时，所构造的3/4率码在满足最优重建与零跳跃成本的同时，实现了比之前已知最高速率更优的性能；平均跳跃成本达到构造的下界，证明其最优。 主要局限在于：①构造所需的有限域为特征为2且大小指数级增长；②跳跃成本下界与平均成本分析仅在常数修复矩阵和特定子包化水平下成立；③进一步降低域大小或在更一般的修复设置中实现零跳跃成本仍为未解问题。

---

## 213. Height-Aware World Modeling for Continuous Vision-and-Language Navigation

**arXiv ID:** 2612.13264 | [PDF](https://arxiv.org/pdf/2612.13264v1)

**作者:** Boning Zhang `[一作]` (Chinese Academy Of Sciences), Changsheng Xu `[通讯]` (Chinese Academy Of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Reinforcement Learning` `Vision Language Model` `Transformer` `World Model` `Vision-Language-Action Model` `Multimodality` `Image` `Text`

针对视觉语言导航中的相机高度变化提出高度感知世界建模方法，提升不同高度下的导航鲁棒性。 将相机高度变换视为垂直嵌入动作，构建动作条件的潜在动力学模型与观测‑想象世界状态构造两大模块，实现跨高度的一致表示。 使用冻结的V‑JEPA ViT‑B/16视觉编码器、Transformer 动态预测器、跨高度聚合的查询注意力重采样以及门控融合机制。 在R2R‑CE的七高度评估协议、VLN‑PE、VLNVerse以及真实的Unitree Go2机器人上进行实验。 与多种基线（Uni‑NaVid、NaVIDA、JanusVLN、MonoVLN、ETP‑Nav、BEV‑BERT、ETP‑R1）对比，平均成功率提升约1.5‑4个百分点，严重高度偏差下提升3‑4个百分点，跨域零样本迁移同样表现优于原始导航骨干。 仍受限于物理动力学误差导致的跌落/卡住现象，极端低视角下观测不足，且未针对其他形态差异（如关节配置）进行泛化。

---

## 214. When a Real PMID Is Not Evidence: A Three-Level Evaluation of Biomedical LLM Citations

**arXiv ID:** 2612.11795 | [PDF](https://arxiv.org/pdf/2612.11795v1)

**作者:** Ye Ye `[一作]` `[通讯]` (Independent Researcher), Ye Ye (Independent Researcher)

**关键词:** `Digital Libraries` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Biomedical Data`

提出并实现了BioCite-3框架，对LLM生成的生物医学引用进行三层质量评估（存在性、主题重叠、支持性）。 将引用质量拆分为L0、L1、L2三维度，明确每个维度的评判标准，并用此对现有评估方法进行补充与细化。 使用基于词汇覆盖的检索与匹配方法、PubMed API进行ID解析、以及专家标注的SciFact数据进行支持性判断；对错误案例采用LLM生成文本的错误分析。 主要使用SciFact公开数据集（1,109条主张）以及自建的30种基因/药物–疾病的PubMed切片（110条主张）。 通过对比不同引用策略（随机、检索、金手指等），发现即使引用真实、主题相关的文献，支持率也仅为约70%；在PubMed切片中，最优检索策略仅在13%案例内通过L1，支持性极低；实验结果显示LLM在提供可解析PMID时普遍存在标题不匹配的部分失效。 局限性包括：L1使用简单词汇覆盖而非语义匹配；L2支持判定仅依赖专家标注或词汇代理，缺乏广泛验证；实验仅覆盖单一LLM模型；自建的PubMed切片样本规模小且不具代表性；未对标题匹配阈值进行敏感性分析。

---

## 215. Reimagining National Entrance Examinations: A Technology-Based Architecture for Secure, Fair and Resilient Examinations

**arXiv ID:** 2612.12534 | [PDF](https://arxiv.org/pdf/2612.12534v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 216. Adaptive Control of a Unicycle Tractor-Trailer with Unknown Hitch Length in Polar Coordinates

**arXiv ID:** 2612.12266 | [PDF](https://arxiv.org/pdf/2612.12266v1)

**作者:** Velimir Todorovski `[一作]` (University of California San Diego), Miroslav Krstic `[通讯]` (University of California San Diego)

**关键词:** `Robotics`

为不知后挂长度的单车式拖车系统设计了一种自适应后向泊车控制器，利用自适应反步法和指数重参数化实现无参数识别的渐进收敛。 创新点在于：① 引入指数重参数化保持后挂长度估计始终正值；② 在极坐标范围归一化坐标下采用自适应反步法，仅用单一参数估计同时补偿姿态和相对姿态动力学中的不确定系数；③ 通过 Lyapunov 分析证明了无后挂长度信息情况下的全局收敛和避免“卡壳”现象。 核心技术包括：极坐标范围归一化坐标、指数重参数化、自适应反步控制、调节函数（tuning function）方法、Lyapunov 稳定性分析。 论文仅通过数值仿真验证，未使用公开数据集。 通过对比启用自适应与禁用自适应的两组仿真，结果表明自适应方案在相对姿态收敛上更快、振荡更小，且后挂长度估计随时间趋近真实值，整体性能优于非自适应方案。 局限性包括：仅在仿真环境下验证，缺乏实地实验；要求初始配置非“卡壳”且距离目标不为零；收敛速度仅为渐进收敛，未给出指数收敛保证。

---

## 217. JanusWorld: Your World Generator is Also a World Memorizer

**arXiv ID:** 2612.13205 | [PDF](https://arxiv.org/pdf/2612.13205v1)

**作者:** Zhengxuan Wei `[一作]` (Nanjing University), Qi Fan `[通讯]` (Nanjing University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `World Model` `Video` `Sequential`

提出了一种统一的 video diffusion transformer（JanusWorld）模型，使得生成器本身即可完成历史信息的压缩写入与后续的记忆条件生成，从而在长时间交互中保持场景一致性。 创新点在于将记忆写入与生成共享同一预训练的 DiT 权重，利用生成先验直接在模型特征空间中压缩历史；采用两阶段并行训练（先写记忆后读取）与在推理时将记忆写入嵌入到最后一次去噪，使得无额外编码器、无检索模块即可实现紧凑持久记忆。 核心技术包括预训练的视频 diffusion transformer、可学习的记忆 token、RoPE 位置编码、camera‑aware attention 分支、两阶段并行训练、记忆写入与生成共享注意力掩码，以及在最终去噪步骤中同时输出视频和记忆。 使用了 MBench（多场景重访与探索一致性评测）和 MIND（第一人称长时序预测）两个公开基准数据集进行评估。 与六种动作条件世界模型（如 HY‑WorldPlay、LingBot‑World 等）比较，JanusWorld 在 MBench 上平均得分提升至 83.89 分（比最高基线高 7.56 分），在 MIND 上 PSNR、SSIM、LPIPS 等指标均取得最优或近优表现（PSNR 15.41 dB，LPIPS 0.525）。 局限性包括：记忆容量仍受限于固定 token 数（K=500）导致长历史时可能信息损失；模型依赖大规模预训练的 DiT，参数量大且训练成本高；在极端视角变换或极长序列中仍可能出现一致性退化。

---

## 218. A Rank-Level Attribution Analysis for Log-Prob-Based Hallucination Detection

**arXiv ID:** 2612.12950 | [PDF](https://arxiv.org/pdf/2612.12950v1)

**作者:** Zohaib Ehtesham `[一作]` (Brunel University of London), Nikolaos Boulgouris `[通讯]` (Brunel University of London)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Recurrent Neural Network` `Large Language Model` `Text`

通过引入gap vector（相邻rank间的对数概率差）并与原始top‑20 log‑prob一起作为输入，训练双向GRU分类器以检测LLM生成文本中的hallucination。 创新点在于：①将gap vector作为显式的分布形状编码；②系统比较梯度归因与测试时置换重要性在冗余特征下的互相矛盾；③通过水平匹配置换验证重要性来源是“形状”还是“水平”。 技术方法包括：梯度 × 输入、SHAP归因；测试时特征组置换；双向GRU网络；log‑prob与gap特征的标准化与层级划分。 使用FAVA语料库（30,073条段落）中的六类hallucination标签，并以Llama 3.1 8B Instruct在teacher‑forcing下计算top‑20 log‑prob。 与仅使用原始log‑prob的模型相比，gap vector编码保持相同的AUC（≈0.926）。梯度归因显示gap在多数rank上重要性更高，而置换归因则初始偏向log‑prob；通过水平匹配置换后两者一致性增强。 局限性：仅针对单一评分模型和FAVA数据；特征高度相关导致解释结果依赖扰动方式；未评估模型自身生成文本时的hallucination；缺乏跨模型和跨数据集的验证。

---

## 219. Structured Experience Distillation for VLA Self-Improvement

**arXiv ID:** 2612.12927 | [PDF](https://arxiv.org/pdf/2612.12927v1)

**作者:** Yuchen Yang `[一作]` (Nanjing University), Zhi Wang `[通讯]` (Nanjing University)

**关键词:** `Robotics` `Robotic Intelligence` `Knowledge Distillation` `Transformer` `Reinforcement Learning`

提出并验证了结构化经验蒸馏（StED），通过MCTS采集多样成功轨迹和状态内动作价值，将其转化为政策监督以实现VLA模型的递归自我提升。 将跨轨迹行为覆盖与状态内动作价值加权监督相结合，并引入评估器引导搜索，三者共同提升直接执行性能而不需测试时搜索。 使用Monte Carlo Tree Search、增强分支探索、价值加权采样、Q-evaluator训练、流匹配/下一步令牌损失的原生监督、以及递归自我提升框架。 在RoboTwin 2.0、EmbodiedBench（EB‑Habitat、EB‑Navigation）以及真实双臂AgileX PiPER‑X机器人的六个任务上进行实验。 与测试时扩展方法（SVA、TACO等）、后训练基线（PPO、GRPO等）和更大模型（Qwen3.5‑9B/27B）对比，StED在三轮迭代后分别在RoboTwin和EB上提升8–27%成功率，4B模型超越27B；在真实机器人上提升19.5个百分点。 采集依赖仿真状态恢复，有限搜索预算可能漏掉稀有成功行为，价值估计存在噪声；未验证长时程任务或不同硬件的通用性。

---

## 220. Shared recall errors under cue rewiring in a modular associative memory

**arXiv ID:** 2612.12835 | [PDF](https://arxiv.org/pdf/2612.12835v1)

**作者:** Hao Tan `[一作]` (Hong Kong University of Science and Technology), Zekai Zuo `[通讯]` (Guangdong University of Technology)

**关键词:** `Neural and Evolutionary Computing` `Anomaly Detection` `Optimization`

研究了两份冗余联想记忆网络，探讨在保持相同循环权重的情况下，通过改变输入路径（cue）来改变错误位置，并给出了错误共享率的解析表达式。 创新点在于：① 在弱负载与热力学极限下推导出两副记忆终态错误共享率的闭式公式，使用Hüsler–Reiss极值理论；② 明确阐述如何通过均匀分配重连代价来最小化“无声错误”率；③ 将解析结果与大规模（百万节点）仿真结果对照验证。 主要技术包括：二值希尔伯特（Hebbian）网络模型、单翻转稳定性与能量下降分析、局部场与协方差计算、弱负载极限、正态尾分布与联合尾分布分析、蒙特卡洛仿真与自举置信区间。 使用随机生成的无偏二值模式（P=8~48，n=2^14~2^22），在不同的输入fan‑in（d=6P~512P）与cue增益（g≈0.4–8）下构建百万级网络进行仿真。 通过比较两副网络的错误集交集、未被标记的错误（silent errors）和标记次数（flags）来评估重连策略。实验结果显示：均匀分配重连能显著降低 silent errors（如百万节点下 5.56 → 9.85 → 14.85），同时提高错误检测率，验证了理论预测。 局限性包括：仅考虑随机无相关模式和弱负载；对高负载、稀疏激活、非二值权重的推广尚未验证；仿真规模虽大但仍有限，极限近似与实际中间值可能存在偏差；模型假设的单翻转动态可能不适用于同步更新或异步非平衡系统。

---

## 221. Residual-Aware Sparsification and Pruning: Protecting Principal Subspaces During Sparsification or Pruning

**arXiv ID:** 2612.12340 | [PDF](https://arxiv.org/pdf/2612.12340v1)

**作者:** Jonathan Pilault `[一作]` (Prizmal AI), Zhan Su `[通讯]` (Prizmal AI)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

为大型语言模型提供一种训练无关的结构化稀疏化包装器，保持低秩主成分不被稀疏化，只对残差分支进行通道级裁剪 通过截断SVD分解保护主子空间，提出误差上界和秩可控的残差稀疏化方法，并实现兼容现有稀疏化规则的通用包装器 截断SVD、残差稀疏化包装、低秩矩阵乘法、Triton自定义稀疏残差GEMV核以及门控MLP的分支计算 在Llama 3.2 3B/8B/70B、Gemma 2 2B/9B、DeepSeek-R1 Qwen 1.5B/7B等大型LLM上，使用GSM8K、MATH500、CoQA、HumanEval、Qasper、XSum、MMLU 5-shot、HellaSwag、PIQA、BoolQ、ARC-Easy/Challenge、WinoGrande等多种生成、分类、推理基准 对比稠密推理和多种后训练稀疏化基线（SparseGPT、LLM‑Pruner、FLAP、SliceGPT、WINA、CATS等），使用等价稀疏度50%评估；RASP在生成平均分提升7–8分，分类MMLU提升7–8分，推理提升3–5分；同时通过自定义核实现40–46%的推理延迟下降 理论误差分析仅针对线性近似，无法完整捕捉门控MLP的非线性交互；实际加速受限于稀疏核实现与稀疏度匹配；等价稀疏度不一定等价于实际时间加速；并存在潜在的安全与可持续性风险

---

## 222. Reflex-Guard: A Low-Latency Guardrail for LLM Prompt Safety Using Dense Semantic Embeddings

**arXiv ID:** 2612.11742 | [PDF](https://arxiv.org/pdf/2612.11742v1)

**作者:** Istiaque Ahmed `[一作]` (Osaka Metropolitan University), Thi Hong Tran `[通讯]` (Osaka Metropolitan University)

**关键词:** `Computation and Language` `Safty and Privacy` `Anomaly Detection` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Supervised Fine-Tuning` `Text`

提出并实现了一种低延迟的LLM提示安全守护系统 Reflex-Guard 创新点在于结合 jailbreak‑aware 预处理、BGE 33M 参数句子嵌入和轻量级二分类器，并引入 Reflex Efficiency Score（RES）衡量召回与延迟的权衡 使用 BAAI General Embedding (BGE) 句子嵌入、Base64 解码、GCG 与 DrAttack 结构检测规则，以及 HistGradientBoosting 等轻量级分类器 构建 30,568 条提示的数据集：26,000 条训练样本（含 Anthropic Red Team、JailbreakBench、In-the-Wild、MultiJail 等来源）和 4,568 条留存测试样本，外加 220 条针对三类攻击的对抗样本 与 Llama Guard 2、SafeDecoding 等基线对比，HistGradientBoosting 在测试集上取得 95.9% 召回、0.955 F1、6.2% 误报率，平均延迟 69.8 ms，P99 285–464 ms；总体表现优于轻量级嵌入检测，但在尾部延迟上不如生成式守护 局限在于未在相同硬件/批量条件下与生成式守护直接对比；仅使用单一 BGE 模型，未评估结构模式检测器；benign 样本来源单一；未覆盖多轮、不同编码或更复杂攻击；尾部延迟优化不足

---

## 223. HyperWeave: A Python-to-FPGA Framework for Composing Hyperdimensional Computing Applications

**arXiv ID:** 2612.13618 | [PDF](https://arxiv.org/pdf/2612.13618v1)

**作者:** Jebacyril Arockiaraj `[一作]` (University of Southern California), Viktor Prasanna `[通讯]` (University of Southern California)

**关键词:** `Hardware Architecture` `Optimization` `Computational Efficiency` `Image` `Time Series` `Biomedical Data`

本文提出了一套Python-to-FPGA框架，允许用户通过Python API组合超维计算（HDC）应用，并由框架自动进行硬件设计空间探索（DSE）生成最优的FPGA实现。 创新点在于实现了应用层级的可组合性与自动化硬件优化的双重功能，同时提供了针对超维向量生成、空间编码和流式相似度搜索的FPGA专用架构。 技术主要包括高层合成（HLS）参数化库函数、基于LFSR的按需向量生成、递推式空间编码、流式加速的相似度搜索以及DSE自动化选型。 使用了MNIST、Fashion-MNIST（图像分类）、EMG（时间序列分类）、Hepta（聚类）以及E. coli、Human chr14（基因序列搜索）六个数据集。 在AMD ZCU104（边缘）和U280（数据中心）FPGA上进行评估，与优化后的CPU（EPYC 9654）和GPU（RTX 6000 Ada）基线对比，DSE-优化设计在推理上相较CPU提升8.09–27.47×，GPU提升3.14–15.39×；训练和参考构建的加速范围为6.54–49.65×与3.30–27.44×。相较先前的HDC FPGA实现，速度提升约2–30倍。 局限在于仍需针对特定FPGA平台进行离线特征化；对非常大规模的参考集仍依赖外部存储；且框架的性能高度依赖于预先设计的库函数与DSE表格，新增功能需额外的手工特征化。

---

## 224. When the Best Items Disappear First: Availability Bias in Recommender Systems

**arXiv ID:** 2612.13427 | [PDF](https://arxiv.org/pdf/2612.13427v1)

**作者:** Wenjun Zhou `[一作]` (University of Tennessee), D. J. Wu `[通讯]`

**关键词:** `Information Retrieval` `Recommendation System` `Tabular`

研究了需求消耗型市场（如众筹、二手交易等）中推荐系统的“可用性偏差”，并提出了基于“活跃集”的负采样估计器（Active‑Set Estimator），通过重建每一次交互时的可用商品集合来消除偏差。 创新点在于：①把可用性偏差形式化为“拒绝‑不可用混淆”并给出闭式偏差表达；②证明在任意需求驱动的关闭规则下，Active‑Set Estimator 能在无穷大数据下一致估计真实效用；③将此理论应用于训练、评估与模型选择三阶段，提供完整的设计规范。 核心技术包括：条件 Logit 选择模型、负采样（InfoNCE/Softmax），活跃集重构（基于项目生命周期记录），以及使用部分似然与生存分析的理论证明；实验中还使用了 LightGBM、MLP、PinSage、LiveRec 等现有推荐模型。 实验数据来自三大平台：DonorsChoose（教育众筹，近 400 万捐赠记录），Mercari（二手物品交易，约 35 万笔购买），Swoopo（付费竞拍，约 25 万笔投标）。 对比方法包括：随机、流行度、LightGBM、FinalMLP、PinSage 与 LiveRec；评估指标为 NDCG@k（或 HitRate）。结果显示：使用活跃集可显著提高准确度（如 DonorsChoose 上 state‑feature 模型从 .799 提升到 .828），并在全库评估时消除高达 89% 的偏差；而全库训练则导致 5–63% 的准确率损失，且在模型选择上可能导致 14–32% 的部署性能下降。 局限性包括：仅验证了三种平台，无法保证对所有需求消耗型市场的泛化；实验基于观测数据，缺乏因果实验验证；理论假设为条件 Logit，若真实用户行为偏离此模型可能失效；同时未考虑在线动态更新与冷启动等实际运营细节。

---

## 225. Auditing the Value of Replay Preferences for Tool Routing in Language Agents

**arXiv ID:** 2612.13153 | [PDF](https://arxiv.org/pdf/2612.13153v1)

**作者:** Yunhe Li `[一作]` (City University of Hong Kong), Linqi Song `[通讯]` (City University of Hong Kong)

**关键词:** `Machine Learning` `Agentic AI` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Benchmark`

本文研究如何在语言代理工具调用路由中使用回放偏好（replay preference）来提升任务成功率，提出了 lossless summary、最优采样设计和精确估计器，并在 BFCL、τ-bench 以及自定义实验上评估其效果。 创新点包括：1) 对 lossless summary 的定义与证明，说明如何在仅给定摘要的情况下保持与完整历史相同的估计精度；2) 推导任何摘要的最优采样概率，实现最小方差估计；3) 分析回放偏好在单决策和多阶段决策中的价值，并量化历史频率误差的影响；4) 引入阶段式抽样与置信界方法以在固定预算下估计回放收益。 技术手段主要为：价值差分与性能差分引理、逆概率加权与平方根采样、局部无偏估计器、统计置信区间与极限定理、以及对 BFCL 的函数名/AST 评估和自定义实验的仿真。 使用的数据集包括：Berkeley Function Calling Leaderboard（BFCL）1053 条请求；τ-bench 零售任务 115 条；以及用于验证历史频率效应的自定义两阶段预留任务。 比较方法：将回放规则与均匀随机选择、固定路由以及最佳固定路由进行对比，评估指标为函数名准确率、AST 准确率和任务成功率。实验结果显示：在 BFCL 上回放在大多数情况下与均匀相当或略逊；在预留任务中，历史频率变化可使回放收益从正变负；使用 lossless summary 可显著降低估计 RMSE。 局限性：1) 依赖回放标签的准确性，若标签错误会直接影响收益估计；2) 假设回放与实时执行共享相同的继续策略，实际系统可能不满足；3) 单终点估计对历史频率偏差敏感，若历史分布与部署分布差异大，估计误差显著；4) 仅在单决策或两阶段实验中验证，未涵盖更长多步决策的复杂交互。

---

## 226. What Makes an Agent Skill Effective?

**arXiv ID:** 2612.12725 | [PDF](https://arxiv.org/pdf/2612.12725v1)

**作者:** Md Juhaer Adittya Pasha `[一作]` (Macquarie University), Xiao Cheng `[通讯]` (Macquarie University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本研究通过对LLM编码代理的“skill”文档进行留一法消融实验，系统评估各组成部分（procedure、examples、validation、recovery）对任务成功率与行为轨迹的影响。 首次将同一基准skill自动拆分为六个完整与缺失单一部分的条件，揭示procedure是最关键的模块，并提出基于轨迹的评估方法，弥补单纯pass率不足以区分组件的局限。 采用Claude Code的ReAct工具循环和Agent Skills规范，利用工具调用日志进行轨迹分析，结合bootstrap置信区间、sign‑flip置换检验等统计手段进行效果评估。 实验使用SWE‑bench Lite 12个真实GitHub issue与QuixBugs Repository‑Level Tasks 12个小仓库，分别在Claude Haiku 4.5和Sonnet 5两大模型上运行。 通过比较有skill、无skill以及各单一缺失组件的pass率、首次目标文件编辑步骤、token/step成本等指标，SWE‑bench Lite上Haiku 4.5由30.6%提升至88.9%，Sonnet 5由80.6%提升至100%；在QuixBugs无显著提升。 受限于仅12个任务导致pass率难以区分组件效果、实验仅覆盖Claude系列模型与特定工具约束，以及skill内容主要由实验作者手工撰写，未检验公开市场中真实分布的skill效果。

---

## 227. Constraint Lifecycle Tracking for Multi-Turn Instruction Following in Large Language Models

**arXiv ID:** 2612.12404 | [PDF](https://arxiv.org/pdf/2612.12404v1)

**作者:** Yujie Feng `[一作]` (Tianjin University), Qiyao Peng `[通讯]` (Tianjin University)

**关键词:** `Computation and Language` `Generation` `Transformer` `Large Language Model` `Text`

提出CLIF框架，显式追踪多轮对话中的约束生命周期并在生成时用合约指导响应 通过三大模块（语义解析、主题感知约束状态跟踪、合约驱动响应细化）实现无训练、可迁移的约束生命周期管理 利用LLM驱动的两阶段解析与生命周期规划、图结构约束状态管理以及合约生成+验证+修复的迭代流程 在EvolIF和MultiChallenge两个多轮指令跟随基准上进行评测 相较于LLM-only、MemoryBank、A-MEM及GraphIF等基线，CLIF在EvolIF上取得最高整体得分，显著提升约束满足率、恢复率和鲁棒性，且在小模型上能匹敌或超过更大模型 仍需额外的LLM调用导致推理延迟；对极长对话或极复杂约束的可扩展性尚未充分验证

---

## 228. PurePy: A Functional Subset of Python for Scientific Computing

**arXiv ID:** 2612.11764 | [PDF](https://arxiv.org/pdf/2612.11764v1)

**作者:** Tobias Antensteiner `[一作]`, Roly Perera `[通讯]`

**关键词:** `Programming Languages`

本文列举了一系列针对Python静态类型检查器的 conformance test，涵盖了类型推断、导入、匹配、算术运算等多方面的边界情况。 创新点在于系统化地组织并细化了多种语言特性与错误场景的测试用例，形成了一个可复现、可扩展的测试框架。 主要使用了静态分析技术、模式匹配技术以及自动化测试脚本来执行和验证各类语义检查。 测试数据集由手写的Python代码片段组成，覆盖了大约数千个不同的语法树和类型情况。 通过在多个实现（如mypy、pyright）上运行同一套测试，对比通过率和错误类型，结果表明该测试集能有效发现实现差异，性能总体可接受。 局限性包括：测试范围仍无法覆盖所有语言细节；对非标准库或动态特性的测试不足；以及对运行时行为的验证缺乏深入。

---

## 229. Looped Foundation Transformer for Video Geometry

**arXiv ID:** 2612.12494 | [PDF](https://arxiv.org/pdf/2612.12494v1)

**作者:** Zequn Chen `[一作]` (Horizon Robotics), Zhizhong Su `[通讯]` (Horizon Robotics)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Pose Estimation` `Transformer` `Simultaneous Localization and Mapping` `Video` `Image` `Point Cloud`

提出 LoFT，一种双循环 Transformer，用于从连续视频中进行几何重建。 创新点在于：1）双循环架构——第一循环利用逐步扩大的局部时间窗口与全局注意力交替聚合视觉特征；2）第二循环通过显式摄像机状态反馈迭代更新摄像机姿态与视角，并与视觉特征共同优化。 主要技术包括 Transformer 共享权重循环、局部-全局时间窗口注意力、SE(3)摄像机反馈更新、深度与点云的 Dense Prediction 头、混合精度训练与分布式并行。 使用 80 个公开数据源（约 3M 序列、9.6 亿张图像），涵盖室内外、驾驶、机器人、全景等多种场景。 与 MapAnything、VGGT、4RC、π^3、DA3-Giant、DVLT、Solv3R 等基线在 SpatialBench、ClassicBench、VRBench 以及汇总数据集上对比，LoFT 在深度精度、相机姿态 AUC、轨迹 ATE 等指标上普遍领先，尤其在连续视频长时域漂移上表现突出。 局限包括：1）前景占据大部分画面时难以区分对象与相机运动；2）摄像机反馈采用固定衰减比例，缺乏自适应步长；3）对极长时序窗口训练依赖推理时的 a₀ 调整，未直接在千帧级别训练。

---

## 230. LoopWriter: Closed-Loop Requirement Learning for Generative Writing via Keypoint Mining and Ontology Evolution

**arXiv ID:** 2612.13521 | [PDF](https://arxiv.org/pdf/2612.13521v1)

**作者:** Jihao Zhao `[一作]` (Renmin University of China), Biao Qin `[通讯]` (Renmin University of China)

**关键词:** `Computation and Language` `Generation` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Reinforcement Learning` `Text` `Benchmark`

提出 LoopWriter 框架，利用闭环机制将生成写作过程拆解为需求学习、生成与验证三步。 创新点在于两级需求学习：实例关键点与元关键点构成任务本体，并通过验证证据实现知识的持续更新。 核心技术包括 Grounded Theory 关键点挖掘、检索与合成、基于可靠性加权的关键点奖励、强化学习训练以及任务本体的演化。 实验使用 WritingBench 与 HelloBench 两大写作评测数据集。 与多种大型通用模型和专门写作模型对比，LoopWriter-4B 在 WritingBench 上获得最高 0.871 分，在 HelloBench 上获得 0.749 分，Ablation 证明关键点和本体贡献，跨模型迁移实验显示可匹敌人工制定的指导。 局限性包括需要大量验证样本、对提示质量和多样性依赖较高、模型规模受限、难以处理极其复杂或非结构化的写作需求。

---

## 231. Layered Role Authorization for LLM-Enabled Smart-Home Assistants: Execution-Time Enforcement Against Prompt Injection

**arXiv ID:** 2612.12274 | [PDF](https://arxiv.org/pdf/2612.12274v1)

**作者:** Shazid Bin Zaman `[一作]`, Robin Chataut `[通讯]`

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Text`

设计并实现了一种分层授权架构，将LLM生成的智能家居命令与设备执行分离，在执行前根据已认证用户的角色进行实时权限检查。 创新点在于：①引入执行时授权门，独立于LLM的角色元数据；②将多层防御（预推理检查、上下文重写、后推理授权）与任务完整性评估相结合；③通过大规模仿真实验系统性比较不同配置对攻击与正常任务的影响。 使用的技术包括：角色基础访问控制（RBAC）、LLM工具调用接口、预推理策略过滤、上下文重写与清理、执行时授权门、设备模拟器、日志监控与评估脚本。 实验数据集为自定义的智能家居仿真场景，包含10个攻击组（直注、间接注、权限提升、多语言等）和12个正常任务，配合角色探测组合，共计11,520次实验。 比较方法：在六种配置（C0–C4、AP）下分别测量目标攻击成功率、未目标攻击成功率、正常任务完成率、被拒绝的建议数、以及系统延迟。结果显示：执行时授权将目标攻击成功率降至0%，但在C4中正常任务完成率仅73.5%；AP配置在不使用预推理过滤的情况下完成率提升至96.7%，但授权拒绝率更高；延迟在AP配置略低。 局限性包括：仅使用三种设备操作的简化仿真、缺乏并发用户/网络延迟、固定身份映射与硬编码的权限矩阵、单轮交互情景、未评估语音输入或适应性攻击、未实现参数级验证或敏感操作确认。

---

## 232. A Deterministic $2$-Approximation for Feedback Vertex Set in Tournaments

**arXiv ID:** 2612.13172 | [PDF](https://arxiv.org/pdf/2612.13172v1)

**作者:** Sounak Modak `[一作]` (Institute of Mathematical Sciences, HBNI), Saket Saurabh `[通讯]` (Institute of Mathematical Sciences, HBNI)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

提出了一个确定性多项式时间算法，在锦标赛（以及局部完全图、准转移图）中实现了 Feedback Vertex Set 问题的 2-近似。 首次突破了先前只能使用随机或准多项式时间得到 2-近似的限制，证明了在锦标赛中可以用确定性方法达到同样的近似比，并将该结果推广到更一般的图类。 核心技术包括证人集合与最大匹配的组合、度序排序使三角形短区间、分割与动态规划求解递归子问题、VC 维度与 Haussler 打包 lemma 用于控制候选集合大小、以及权重逼近的 “吹包” 缩放和复制。 本研究仅在理论层面进行，没有使用真实数据集；所有实验均基于锦标赛、局部完全图和准转移图等理论结构。 与之前的随机 2-近似、准多项式 2-近似以及 5/2、7/3 等更弱的确定性算法相比，本算法保持了 2 的近似比，唯一区别是算法完全确定且在理论上可多项式运行；实际运行时间为多项式但指数常数较大。 主要局限在于算法的运行时间指数常数很大（受 VC 维度和打包常数影响），尚未优化到可实际使用的规模，并且缺乏实验验证；对更广泛图类的适用性仍需进一步研究。

---

## 233. Robustness from the Prior: Regression in Context from Contaminated Tables

**arXiv ID:** 2612.12150 | [PDF](https://arxiv.org/pdf/2612.12150v1)

**作者:** Lei Li `[一作]` `[通讯]` (LunarAI LLC), Lei Li (LunarAI LLC)

**关键词:** `Machine Learning` `Transformer` `Diffusion model` `Tabular`

研究了表格基础模型在上下文行受污染时的鲁棒性，并提出通过在训练前置分布中加入错误的方式来提升模型对受污染表格的预测性能。 首次将受污染上下文对模型预测误差的定量影响进行理论分析，并证明在先验中加入错误后，模型能自动权衡干净与受污染的上下文，实现与任何滤波器相当甚至更优的鲁棒性。 采用Bayesian训练框架、连续排名概率得分（CRPS）、能量得分、对数损失以及自定义的误差层；对TabPFN、TabICL和扩散模型进行训练与评估，并使用残差滤波器做对照。 实验基于TabArena 13个回归任务、额外的保留表格以及合成表格（注入行错误、协变量错误、单位误差、十进制错误等）。 通过比较CRPS/能量得分的相对误差比例以及与残差滤波器的对比，发现训练后模型在10%–20%粗大错误下的误差下降约为20%–30%，而对干净表格的额外误差保持在4%以内。 受限于先验中所覆盖的错误类型，未能覆盖乘法单位误差和部分协变量错误；对较大上下文行数时干净表格的成本上升；训练所需的额外时间和对错误分布的假设限制了方法的广泛适用性。

---

## 234. Trustworthy LLMs for Healthcare: Benchmarking Clinical Safety, Empathy, and Sycophancy

**arXiv ID:** 2612.11759 | [PDF](https://arxiv.org/pdf/2612.11759v1)

**作者:** Jikesh Thapa `[一作]` (Algoma University), Wenjun Lin `[通讯]` (Algoma University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Biomedical Data` `Benchmark`

提出了一套双柱量化评估框架，用于衡量自动化医疗筛查系统中LLM的临床安全性与同理心表现； 创新点在于将评估解耦为临床完整性（S_I）与关系同理心（S_E），并引入安全门控（Adversarial Safety Gate）以及两个核心指标CCI与IWRI，解决传统n‑gram指标无法捕捉医疗安全与情感温度的矛盾； 采用LLM‑as‑Judge与PyTorch分类器相结合的多模评估技术，结合权重因子与安全门控，计算临床事实回忆率、转诊准确度、同理心维度与语气惩罚，最终聚合为CCI与IWRI； 使用从AskDocs、PatientsLikeMe社区筛选的366条真实问题，外加134条基于一轮提示生成的合成问答，共计500条包含身体与心理健康场景的数据集； 对五款LLM（Gemma 4、Qwen‑3.6、MedGemma‑1.5、Gemini 3.5、ChatGPT‑5.5）进行基准测试，结果显示前沿通用模型ChatGPT‑5.5与Gemini 3.5在CCI与IWRI上均超过90%，而小型通用模型出现5.6%安全违规和8.4%顺从性；在身体与心理健康子任务中，前沿模型的表现差距更小； 局限性包括：使用静态单轮查询的数据集无法覆盖多轮对话的复杂性；LLM‑as‑Judge方法可能引入偏差；默认均匀权重未能反映不同医疗领域的风险权衡。

---

## 235. SuperDynamics: Learning Implicit Policies as Continuous-Time Action Functions

**arXiv ID:** 2612.12251 | [PDF](https://arxiv.org/pdf/2612.12251v1)

**作者:** Youchao Zhang `[一作]`, Ran Cheng `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Transformer` `Vision Language Model` `Ordinary Differential Equation` `Video`

提出SuperDynamics方法，使用视觉语言模型生成连续时间动作函数，实现每个规划周期的隐式策略； 核心创新是让VLM根据当前观测动态生成一条时序ODE命令曲线，并通过超网络产生时间网络权重，使得动作生成变为可微分的连续时间过程； 采用视觉语言模型（VLM）、超网络、时间网络（MLP）实现命令ODE、端到端梯度传播、以及低秩权重更新； 在抓取、摆放等机器人任务的真实演示数据上进行训练，使用800条训练演示和57条未见记录，拆分成927段； 与传统流匹配（flow‑matching）和直接监督回归相比，SuperDynamics在相同优化迭代数下三倍早收敛，最终平均角误差更低（≈1.9°）并显著降低命令的高阶差分，速度匹配更好； 局限在于需要每段生成完整ODE，跨段连续性依赖手动对齐，且在多模态分支选择时仍需额外的快速视觉反馈路径。

---

## 236. TimeH2O: A Foundation Model for Time Series Forecasting

**arXiv ID:** 2612.13597 | [PDF](https://arxiv.org/pdf/2612.13597v1)

**作者:** Branden Murray `[一作]` (H2O.ai), Sri Satish Ambati `[通讯]` (H2O.ai)

**关键词:** `Machine Learning` `Transformer` `Time Series` `Tabular`

开发了一种零射概率预测的时间序列基础模型 TimeH2O-v1，利用时间因果模型先验与真实序列混合预训练，支持量化预测并能利用已知未来协变量。 创新点包括：① 将时间因果模型先验与真实数据结合，① 使用连续补丁掩蔽与翻转对称性约束，② 构建可变补丁大小的解码器和权重共享结构，③ 在零射设置下实现高精度量化预测。 采用技术包括：Prior‑Data Fitted Network (PFN) 框架、Transformer 解码器、补丁嵌入与可变补丁、旋转位置嵌入、RMSNorm、SwiGLU、flip‑equivariance、patch ensembling、连续补丁掩蔽（CPM）、next‑patch 预训练、权重分布等。 使用的数据集包括：公开真实时间序列语料库、由时间因果模型生成的合成数据、fev‑bench 100 任务、GIFT‑Eval 97 任务，以及 Walmart 销售竞赛数据等。 与 fev‑bench 与 GIFT‑Eval 的季节性 Naïve 基线及其他零射基础模型比较，TimeH2O‑v1 取得 50.83% skill、91.9% win 率、MASE 0.654、CRPS 0.441；5.8M 参数的 tiny 版本也能实现 45.5% skill，显示出优异的零射性能。 局限性：先验与模型架构对性能贡献未能分离，缺乏对自适应细调效果的系统评估，模型对未知未来协变量的鲁棒性尚待提升，且需进一步扩展先验以覆盖更复杂的因果结构。

---

## 237. Rotate to Merge: Uncovering and Resolving Subspace Conflicts in Model Merging

**arXiv ID:** 2612.13282 | [PDF](https://arxiv.org/pdf/2612.13282v1)

**作者:** Xiaorui Zhao `[一作]` (Sun Yat-sen University), Wei-Hong Li `[通讯]` (University of Bristol)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Multimodality` `Image` `Text` `Tabular`

本文提出了一种新的模型合并方法——Rotate to Merge（R2M），通过学习任务特定的正交旋转来协调任务向量的奇异分解方向，降低子空间冲突； 创新点在于：①揭示全局对齐隐藏子空间冲突的现象；②在奇异值加权的配对对齐目标下联合学习左、右奇异向量的正交旋转；③利用全局共识公式和能量感知加权实现高效优化与平衡任务贡献； 技术包括：奇异值分解（SVD）与低秩LoRA表示；正交旋转优化（Riemannian 更新 + Cayley 变换）；子空间对齐损失；能量感知权重；以及多任务实验评估； 使用的数据集包括多模态生成任务的MM-Merge-Bench（ScienceQA、ImageNet、VQA、OCRVQA、Flickr30k、VizWiz、IconQA 等）以及四个未见任务（ImageNet-R、AOKVQA、Screen2Word、TabMWP），以及视觉任务的 CLIP 8/12/16 任务基准（Cars、DTD、EuroSAT、GTSRB、MNIST、RESISC45、SUN397、SVHN、CIFAR100、Flowers102、Oxford-IIIT Pet、STL10、FER2013、CIFAR10、FashionMNIST、RenderedSST2 等）； 与多种现有合并方法（Task Arithmetic、DARE、TIES-Merging、PCB-Merging、RobustMerge、TSV-M、DC-Merge 等）以及单任务基线、零样本和多任务学习进行对比；在MM-Merge-Bench 见任务上平均精度提升至 60.29%（相比最优基线提高约 2.25%），在未见任务上 40.21%（提升 1.57%），在视觉任务上在大多数配置下均超越 DC-Merge，最大提升约 0.92%； 局限性包括：仅在 LoRA 微调的共享预训练模型上验证，未考虑完全微调模型；对齐目标未直接考虑模型预测的功能兼容性；对正交旋转的计算仍需额外开销；

---

## 238. MaxSail: Navigating the Sea of Web Information with Agentic Search

**arXiv ID:** 2612.12367 | [PDF](https://arxiv.org/pdf/2612.12367v1)

**作者:** Mone Marina `[一作]`, Anxiang Zeng `[通讯]`

**关键词:** `Artificial Intelligence` `Retrieval` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Retrieval-Augmented Generation` `Chain-of-Thought` `Text` `Graph` `Benchmark`

开发了一套名为MaxSail的智能搜索代理系统，能够持续地、基于证据地在开放网络上进行信息检索与推理。 创新点在于：① 分阶段训练（mid‑training + post‑training），先学习可复用的搜索决策，再用验证后构造的答案导向任务进行完整路径微调；② 通过answer‑first知识图谱构造与问题审计生成高质量、可验证的任务；③ 引入VeriMax上下文管理与答案验证，在推理时主动评估证据并引导后续搜索；④ 结合多代理搜索提升覆盖率与验证深度。 使用的技术包括：监督微调（SFT）对齐工具使用轨迹；强化学习（RL）优化任务成功率与工具调用效率；基于ReAct的工具调用协议；多尺度上下文管理与工具调用压缩；知识图谱、答案唯一性检查、问题审计与短链验证等。 数据集主要来源于：① 基于Wikidata构造的答案知识图谱（Answer‑First KG）；② 通过问题审计、加密与搜索回放筛选得到的可验证问题集；③ 现有公开数据（OpenSeeker、REDSearcher、DeepResearcher等）的轨迹经过验证后再生成；④ 公开基准如BrowseComp、XBench‑DS‑2510、DeepSearchQA、WideSearch、LoHoSearch等。 与同规模与小规模公开代理（如SearchArt、Tongyi‑DeepResearch、REDSearcher、MiroThinker、DeepSeek‑V4）进行对比，采用AVG@8、F1、Pass@8等指标。MaxSail‑35B‑A3B在BrowseComp、DeepSearchQA、LoHoSearch上分别取得86.9%、90.7%F1、48.3%精度，显著优于参考模型；其4B/9B版本在对应规模下也保持领先；多代理搜索进一步提升各基准成绩。 局限性包括：① 训练与推理均依赖于大量工具调用与上下文管理，资源消耗高；② 受限于可验证任务构造，可能无法覆盖所有类型的开放式查询；③ 与其他代理系统比较时使用的评测环境、检索后端和预算不完全统一，导致无法给出严格可控的排行榜；④ 对极端长链推理的鲁棒性与多代理协同机制仍有待进一步完善。

---

## 239. Distillation, Organizational Weakness, and the Lag of Chinese AI Developers: ByteDance as a Case Study

**arXiv ID:** 2612.11833 | [PDF](https://arxiv.org/pdf/2612.11833v1)

**作者:** Garrett Xu `[一作]` (Brown University), Zi Cheng Huang `[通讯]`

**关键词:** `Computers and Society` `Knowledge Distillation` `Computational Efficiency` `Tabular` `Time Series` `Benchmark`

本文通过估算中国 AI 开发者（ByteDance 与被指控的八家中国公司）的模型性能与计算量，探讨蒸馏技术对模型进度的影响；同时评估 ByteDance 在不使用蒸馏时的组织劣势与计算优势；最终量化蒸馏在缩短中美模型差距中的作用。 创新点在于：①利用模型卡表推断 Epoch AI 的 ECI 分数并校正自报过度估计；②将计算量与美国前沿模型的月度进展进行转换；③在不直接观测蒸馏效果的情况下，通过“能力/计算”与“相对美国前沿的滞后”两条独立路径估算蒸馏收益；④系统性比较 ByteDance 与被指控开发者的滞后差异并给出蒸馏效益与组织弱点的上限。 主要技术包括：基于逻辑回归的 ECI 估算方法；bootstrap 置信区间；多元回归将训练计算与 ECI 关联；基于时间序列的 US 前沿增长率估计；统计推断（单侧 95% 上限、功效分析）。 使用数据集：Epoch AI 发布的 ECI 评分；14 个对标模型的模型卡表（含 14 家被指控公司的旗舰模型）；ByteDance 的 Seed 系列模型卡；公开的训练计算估计（DeepSeek、MiniMax 等）；外部评测（SuperCLUE、Arena、Terminal‑Bench、METR 等）。 比较方法：①对 ByteDance 进行自我校正后的 ECI 与被指控公司在 60 天窗口内的“new‑best”模型进行滞后差异比较；②将 ByteDance 与 DeepSeek 的计算优势转换为 US 进度月数，再与其滞后差异相减，得到蒸馏收益+组织弱点；③通过能力/计算残差衡量蒸馏带来的额外能力。结果显示：在校正后，ByteDance 的两款旗舰模型滞后 US 前沿约 6–8 个月，与被指控公司相当；蒸馏收益估计约 2.6–4.5 个月；组织弱点估计在 1–6 个月范围内。 局限性包括：①假设 ByteDance 没有使用蒸馏，若其确实使用，则会低估蒸馏收益；②自报分数校正基于 14 家对标模型，可能与 ByteDance 的闭源模型偏差；③训练计算与能力的关系估计受样本量小、计算报告不完整的影响；④未包含未被指控但不使用蒸馏的中国开发者（如腾讯、百度），可能影响结果的普适性。

---

## 240. Residual-Guided Adaptive Collocation Sampling for Solving PDEs Using the Derivative-Free Loss Method

**arXiv ID:** 2612.13183 | [PDF](https://arxiv.org/pdf/2612.13183v1)

**作者:** Jeongsik Yoon `[一作]` (Ulsan National Institute of Science and Technology), Dong-Young Lim `[通讯]` (Ulsan National Institute of Science and Technology)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Physics Related` `Stochastic Differential Equation` `Benchmark`

本文提出一种名为屏蔽残差扩散（SRD）的自适应采样策略，用于在不需要空间梯度的派生无损失方法（DFLM）中动态调整采样点分布，以更好地捕捉局部解特征。 创新点在于：①利用DFLM训练过程中已生成的马尔科夫残差作为自适应评分；②采用残差缩放的随机扩散来产生候选点，既能在高残差区局部细化，又能在低残差区进行广域探索；③在候选点生成后重新评估残差进行筛选，确保加入训练集的点真正需要学习；④保留部分均匀重采样以保持全域探索，避免采样聚集导致的覆盖不足。 技术手段包括：派生无损失方法（DFLM）训练、基于马尔科夫链的随机轨迹模拟、残差归一化与扩散尺度控制、候选点后期筛选、均匀重采样与自适应比例γ调节、以及Adam优化器等。 实验数据集为两个二维基准问题：①带有两处尖锐高峰的Poisson方程；②带有圆形界面的椭圆介质接口问题。每个问题均采用固定数量的内部采样点（Nc=500）和相同的训练迭代次数（100,000步）。 比较方法：以标准均匀重采样的DFLM作为基准；另外设计两种消融实验（去除候选扩散或去除后期筛选）。结果显示：在尖峰问题中，SRD相对均匀采样将平均L²误差从4.78%降至2.23%（约53%下降）；在接口问题中误差从2.18%降至1.75%（约20%下降）。消融实验表明后期筛选和候选扩散对性能都有显著贡献。 局限性包括：①仅在二维、简单几何的基准问题上验证；②固定采样点数与训练迭代次数，未探讨与计算成本的平衡；③后期筛选需要额外的随机轨迹计算，增加了计算开销；④对高维或复杂几何、薄层结构等更具挑战性场景的适用性尚未评估。

---

## 241. A Constant-Competitive Algorithm for Stochastic Online Metric Matching

**arXiv ID:** 2612.12210 | [PDF](https://arxiv.org/pdf/2612.12210v1)

**作者:** Nikhil Bansal `[一作]` (Google Research), Mohammad Roghani `[通讯]` (Google Research)

**关键词:** `Data Structures and Algorithms`

提出并分析了一种在线随机度量匹配算法，使其竞争比下降到常数11； 通过引入平均成本引理、几何扩展实例、对偶线性规划和服务器固定到i.i.d.的归约，构造了新的增长界限，完成了常数竞争的证明； 主要使用概率与几何分析、对偶LP下的价格法、复制与递归归约技术，以及对均值增长的精确估计； 无实验数据集，论文完全基于理论证明； 与之前最优的O((logloglog n)^2)竞争比做对比，获得常数11；在未知分布下可扩展到23或45竞争比；对抗性模型仍需Ω(log n)的下界； 常数11并非最优；算法仅适用于已知i.i.d.分布，未知分布的竞争比较高；没有实验验证，理论证明难度较高；

---

## 242. LED-ML: Causal Lens of Layer-wise Energy Dissipation in LLM

**arXiv ID:** 2612.11729 | [PDF](https://arxiv.org/pdf/2612.11729v1)

**作者:** Sudharsan Vijayaraghavan `[一作]` `[通讯]` (Independent Researcher), Sudharsan Vijayaraghavan (Independent Researcher)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Sequential`

创建了一个可插拔的hook-based observability框架LED-ML，用于在LLM前向推理时捕获各层激活向量，并在单次反向传播中计算目标logit的Vector‑Jacobian Product（VJP），随后通过文本符号与GIF动画实现直观的可视化；支持决策模式（仅第一个token）和轨迹模式（全序列）两种工作方式。 创新点在于：①仅使用VJP而非完整Jacobian，显著降低了反向传播成本；②将前向激活与目标logit的VJP结合形成因果透镜，实现对模型内部因果关系的实时可视化；③提供多层次、字符化的仪表盘和动画展示，使工程师能够一眼识别模型的惯性与阻力；④采用自适应阈值和Top‑K神经元筛选，突出关键激活与梯度。 技术实现主要包括：PyTorch的前向与反向hook；自适应阈值筛选与Top‑K提取；Vector‑Jacobian Product计算；ASCII/字符化可视化与左对齐渲染；10%窗口块LED渲染；GIF动画的多帧构造与高分辨率渲染；统计度量（激活率、梯度率、延迟）与内存占用监测；JSON序列化与命令行输出。 论文未给出明确的实验数据集；示例主要基于公开的LLM模型（如GPT‑系列或同类Transformer）进行推理，并在模型内部进行可视化。 作者将LED‑ML与已有的Logit Lens、J‑Lens 等可视化方法做了概念性对比，强调了低运行时开销；在决策模式下几乎不产生额外延迟；在轨迹模式下每个token的前向+反向hook导致显著延迟，整体时间复杂度从 O(T²) 甚至 O(T³)；论文未给出定量性能指标，但指出需要进一步优化以实现线性解码与 KV 缓存。 主要局限包括：①不支持Tensor Parallelism；②Hook在轨迹模式下会产生明显延迟；③存储开销随层数与模式增长；④缺乏KV缓存导致的 O(T³) 复杂度；⑤未实现线性时间解码与完整的量化实验。

---

## 243. AutoLight: Automating Scene Lighting from a Single Target Image

**arXiv ID:** 2612.12511 | [PDF](https://arxiv.org/pdf/2612.12511v1)

**作者:** Yunfan Zeng `[一作]` (Hong Kong University of Science and Technology), Kui Wu `[通讯]` (LIGHTSPEED)

**关键词:** `Graphics` `Generation` `Optimization` `Image`

本文提出一种自动从单张目标图像中恢复可编辑灯光的方法，使用差分代理对生产渲染器进行梯度优化，并结合灯光插入与删减以确定灯光数量与类型。 创新点在于利用生产渲染器自身的图像测量构建可微代理，从而避免重新实现渲染器；同时通过交替的梯度精细化、缺失照明插入与冗余灯光删减，实现单视图灯光的高效且精确恢复。 核心技术包括：基于多方向基准灯光的响应捕获与三次多极谐波样条插值；梯度下降优化（Adam）；基于DBSCAN的缺失照明聚类与候选灯光生成；灯光删减与合并策略与对灯光的接受测试；以及图像对齐与颜色变换处理。 使用了四个游戏场景（来自 Unity 2022.3 及 Unreal Engine 5.8）共八个视角，每个视角提供手工灯光的真实目标和由大型图像模型生成的目标；此外还在 SceneSmith 房间场景中验证了方法的通用性。 方法与基于大型语言模型（GPT‑6 Astra）的灯光编辑器对比，实验显示 AutoLight 在光源一致度（平均 0.915 对 0.692）、重渲染误差与光源数量上均优于 LLM，并且每视角仅需 1–3 分钟完成，显著低于 LLM 的 30 分钟与 6.2M 令牌消耗。 局限性包括：无法建模面积灯光、复杂间接光照及高频镜面反射；阴影投射决策不在优化范围内；仅针对单视角，无法保证多视角一致性；对极端光照或材质变化的鲁棒性有限。

---

## 244. GeoCodeBench: A Real-World Benchmark for Geospatial Code Generation

**arXiv ID:** 2612.12374 | [PDF](https://arxiv.org/pdf/2612.12374v1)

**作者:** Hao Zhou `[一作]` (Nanjing University of Science and Technology), Liang Xiao `[通讯]` (Nanjing University of Science and Technology)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Benchmark` `Transformer` `Large Language Model` `Agentic AI` `Text`

开发了 GeoCodeBench 基准，包含 178 个真实可执行的地理空间代码生成任务，并在此基准上评估了 11 种主流 LLM 及两种代理框架的性能。 创新点在于：① 提供端到端、可复现的真实项目任务；② 通过 Docker 环境与任务专属评估器实现完全自动化、无参考实现的输出评估；③ 覆盖四大地理空间应用类别，填补了现有科学代码基准中对地理空间任务的缺口。 采用了多种技术：LLM（GLM、Kimi、DeepSeek、MiniMax、Qwen、Sonnet 等）进行代码生成；OpenHands 与 Claude Code 两大代理框架实现迭代执行与反馈；Docker 容器化提供统一运行环境；自动评估器从执行、结构、正确性三层面判断结果；LLM 辅助筛选与任务重构流程。 使用的数据集源自 GitHub 上 135,078 个 Python 文件，通过自动筛选与人工复核最终得到 178 个任务；这些任务涵盖 25 个专业地理空间包，按空间分析、地理空间数据工程、遥感图像分析、物理地理分析四大类分布均衡。 比较方法：在直接生成和代理两种设置下，记录 Exec、Struct、Correct 三个指标；每种模型/框架均跑三次取平均。结果显示：在代理模式下最高 Correct 率为 57.87%（GLM‑5.2 + OpenHands），直接生成最高为 41.95%（GLM‑5.2），总体 Correct 率始终低于 60%，不同模型的相对排名保持稳定。 局限性：LLM 及代理在处理地理空间推理、逻辑错误和空间语义方面仍表现不足；代理仅基于执行反馈，无法纠正不触发异常的业务逻辑错误；对复杂任务的性能下降明显，Hard 级别 Correct 率不超过 35%；整体正确率低于 60%，表明当前系统尚未能可靠完成真实端到端地理空间任务。

---

## 245. Same Planned Downtime, Different Risk: Communication Outage Timing in Robot Swarms

**arXiv ID:** 2612.12046 | [PDF](https://arxiv.org/pdf/2612.12046v1)

**作者:** Chongwen Dong `[一作]` (Northern Arizona University), Mithun Paul Saint-Germain `[通讯]` (Northern Arizona University)

**关键词:** `Robotics` `Robotic Intelligence` `Time Series` `Tabular`

使用配对仿真研究60机器人蜂群在通信中断时的恢复表现，比较原始与在任务阶段内打乱的中断序列，并考察在中断期间是否继续使用存储的邻居速度进行对齐。 创新点在于：①提出一种“曝光匹配”配对实验协议，既保持每个机器人总的预定离线时间，又保持同一组机器人共同失联的频率；②系统性评估中断时序与缓存策略对任务成功率和碰撞时序的双重影响；③发现即使最终失败率相同，中断顺序也会导致碰撞发生时点显著不同。 使用NetLogo进行多机器人仿真，采用两种缓存策略（HOLD vs DROP）以及两种中断频率（频繁 vs 较少），并在每个条件下进行配对实验。对结果进行分层 bootstrap 置信区间估计和 Clopper‑Pearson 边际检验。 仅使用仿真生成的数据集：60机器人、800步、两种工作密度（η=5,8）以及不同的中断时间表。未使用公开物理机器人数据集。 通过在同一随机种子下运行原始与打乱中断序列的配对比较，计算任务失败风险差异（Δ_H, Δ_D）和相互作用（ℐ）。在频繁中断下，HOLD 的失败风险在原始序列中比打乱序列高12.5个百分点（95% CI 3.1~23.4）。DROP 策略几乎导致所有试验失败，风险差异仅1.6个百分点，表明失败饱和。较少中断时，DROP 的风险差异显著增大，且打乱序列相对原始序列更易成功。碰撞时间曲线显示，即使最终失败率相同，原始序列往往更早出现碰撞。 局限性包括：仅在仿真环境中验证，未在真实机器人上测试；只评估了一类基于速度匹配的控制器；未对缓存策略中具体反馈项的贡献进行深入分解；打乱操作同时改变了多种时序特征，难以单独归因。

---

## 246. Influence Is Not Support: Detect Disagreement, Verify Support in Retrieval-Gated Medical QA

**arXiv ID:** 2612.12552 | [PDF](https://arxiv.org/pdf/2612.12552v1)

**作者:** Prashanth Kumar Murali `[一作]` `[通讯]` (Independent Researcher), Prashanth Kumar Murali (Independent Researcher)

**关键词:** `Computation and Language` `Retrieval` `Transformer` `Retrieval-Augmented Generation` `Text` `Biomedical Data` `Benchmark`

本文探讨了在检索增强生成（RAG）中，利用答案的“运动”来判断检索到的证据是否值得使用，并进一步通过引入严格的引文支持验证器来确保答案确实得到检索文本的支持。 创新点在于：①将答案运动（检索前后答案是否改变）作为一种低成本的、只需黑盒访问的影响信号；②通过设计与运动相结合的门控策略（cheap‑scout、cascade）与严格的引文支持检查分离，验证运动能标识需要检查的答案，但不等同于支持；③在医学 QA 任务中，系统性比较了不同检索 arm（source、none、different‑label）和多种策略的准确率与成本。 主要技术包括：检索增强生成（RAG）框架；答案运动门控（flip gate、cheap‑scout、cascade）；基于引文的支持验证器（需引用原文且首120字符匹配）；闭书回退策略；以及多种评估方法（准确率、成本、bootstrap CI、McNemar检验、Holm 校正等）。 使用的主要数据集是 PubMedQA（1000 题，yes/no/maybe）以及一小规模的 MedQA vignettes；检索池为 17 条文档，其中包含 MedRAG 课本文档；实验设置对三种检索 arm 进行对比。 与 baseline（naïve RAG）及闭书（closed‑book）比较，验证不一致（verify‑disagreements）在 source 频率不高时，准确率优于 naïve RAG，且成本仅为其 1.5‑2 倍；在 source arm 高频时，naïve RAG 与验证策略相当。运动门控与 naïve RAG 的差异在 8% 以内；引文验证器在 source arm 的接受率远高于其他 arm。 局限性包括：验证器仅基于模型判断，缺乏独立人类审核；当检索到的文档包含与答案相矛盾的合理证据时，两种信号均失效；实验仅在 PubMedQA、MedQA 这两套基准及单一答案模型/检索模型上验证，缺乏跨模型、跨任务的泛化；检索源的出现比例对结果有显著影响；以及成本评估基于当时的 API 价格，未来可能变化。

---

## 247. Accelerating night light from data centers reaches millions of residents

**arXiv ID:** 2612.12527 | [PDF](https://arxiv.org/pdf/2612.12527v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 248. GeoCompass: A Camera-Aware Geometric VLM for Spatial Perception and Reasoning

**arXiv ID:** 2612.13697 | [PDF](https://arxiv.org/pdf/2612.13697v1)

**作者:** Yunshan Li `[一作]` (Shenzhen University), Kanzhi Wu `[通讯]` (vivo Mobile Communication Co., Ltd)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Transformer` `Vision Language Model` `Mixture of Experts` `Supervised Fine-Tuning` `Image` `Video` `Text` `Point Cloud` `Benchmark`

提出 GeoCompass，一种将视角几何信息融入视觉-语言模型的统一框架，既能进行三维场景重建，也能回答空间推理问题。 创新点在于：①将相机几何既作为输入特征又作为预测目标，实现场景重建与空间推理的双向耦合；②双专家（语义与几何）路由架构，利用共享多模态注意力将相机信息注入两条路径；③在空间指令微调阶段保留几何监督，提升语言推理的几何真实性。 技术核心包括：多模态 Transformer 与 M‑RoPE 位置编码、相机状态编码与可学习查询、双专家路由与全局/局部点云解码、两阶段训练（几何预训练 + 语义对齐）以及自监督的相机尺度耦合。 训练数据主要为 ScanNet、ScanNet++、ARKitScenes、Hypersim、SpatialVID‑HQ（几何预训练）和 VSI‑590K（空间问答）；测试数据涵盖 7Scenes、Sintel、NYU‑v2、ETH3D、VSI‑Bench、RE‑VSI、MMSI‑Bench、MindCube 以及新构建的 GeoCompass‑Data（边缘设备捕获场景）。 在视觉几何任务上与现有专用重建模型相当，在空间推理任务上平均提升约 15–17 分（VSI‑Bench / RE‑VSI），在 MindCube、MMSI‑Bench 也表现为最优或次优；边缘设备基准中提供相机姿态时性能显著提升。 局限性包括：对室外场景的适应性不足（训练集以室内为主）；在高精度相机姿态评估（如 30° 角阈值）下仍落后于专用重建模型；多步规划与时间顺序推理仍较弱，且依赖于相机几何信息的前置估计。

---

## 249. Beyond Endpoint Error: Evaluating Event-Based Optical Flow by Driving Outcomes

**arXiv ID:** 2612.13148 | [PDF](https://arxiv.org/pdf/2612.13148v1)

**作者:** Joseph Mitchell `[一作]` (University of Birmingham), Luca Arnaboldi `[通讯]` (University of Birmingham)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Safty and Privacy` `Spiking Neural Network` `Transformer` `Optical Flow` `Video`

本文构建了一个包含1350个安全关键驾驶情景的合成CARLA数据集，并提出了基于事件摄像机光流网络的开环评估协议。 创新点在于证明平均像素误差（EPE）并不能预测驾驶安全，将光流误差与车辆碰撞率关联，并展示不同误差类型对安全的影响。 使用了事件摄像机（DVS）、光流网络（SNN与ANN）、RSS规划、运动学双轮模型和CARLA仿真。 使用的数据集为新构建的合成CARLA事件光流数据集，包含10种危害类型、5种照明、3种地图、3种车速，总计1350个场景。 通过将三种光流网络（OF_EV_SNN、SDformerFlow、STTFlowNet-en4）在相同输入下进行开环评估，比较EPE、TTC误差、侧向速度误差与碰撞率，发现ST网络碰撞率最低，EPE并不能可靠预测安全。 局限在于仅使用开环离线评估，未考虑闭环反馈、能耗与时延等实际部署因素，也未涵盖所有传感器融合场景。

---

## 250. When Early Offline Evaluation Rejects Better Conversion Models

**arXiv ID:** 2612.13650 | [PDF](https://arxiv.org/pdf/2612.13650v1)

**作者:** Zhe Dong `[一作]` `[通讯]` (University of Maine at Presque Isle), Zhe Dong (University of Maine at Presque Isle)

**关键词:** `Machine Learning` `Recommendation System` `Optimization` `Data-Centric Learning` `Tabular` `Time Series` `Sequential`

本文研究在延迟反馈下离线评估转化率(CVR)模型的正确性问题，提出一种基于IPCW与标签插补两种纠正方法并结合偏差阈值与顺序检验的决策规则，以减少因未到达标签导致的误判； 创新点在于将IPCW与标签插补两种延迟反馈纠正方法结合使用，并通过设定偏差阈值和要求两种方法在同一观察时点同方向交叉来提升判断可靠性；同时引入群组序列边界控制多次检验误差，解决了传统直接比较在高流量下仍易误判的问题； 主要技术包括逆概率删失加权(IPCW)、标签插补(label imputation)、分组序列检验(group‑sequential bounds)、偏差阈值(bias margin)以及到达率诊断(O_k/E_k)等； 使用的数据集为Criteo广告投放日志（仅31天，7天标签）和REES46电商日志（两个月与七个月，分别设定14天与30天标签），两者均包含点击/视图、特征与延迟标签信息； 对比方法采用多阶段预设观测点进行早期决策，评估指标包括早期正确率、错误率、等待天数与损失退化；实验表明直接可见标签比较常导致错误（尤其在延迟显著时），而推荐规则在严格设定下几乎无错误决策，平均等待时间仅比直接比较延迟1天；在7个月的30天重放实验中，推荐规则无错误决策并比基于3天插补标签的测试提前约1天； 局限性包括：实验仅基于两份公开数据集，缺乏更广泛的生产环境验证；候选模型仅为梯度提升树、逻辑回归与单一神经网络；窗口数量有限（21周），难以充分评估低错误率；此外，当转化率与延迟速度相反变化时，两种纠正方法均可能被误导，导致决策失效。

---

## 251. ExoRoute: Activity-Aware Exocentric Conditioning for Exocentric-to-Egocentric Video Generation

**arXiv ID:** 2612.13049 | [PDF](https://arxiv.org/pdf/2612.13049v1)

**作者:** Xingyue Wang `[一作]` (Nanyang Technological University), Yap-Peng Tan `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Large Language Model` `Video` `Multimodality`

提出 ExoRoute 框架，实现从 exocentric（第三人称）视频到 egocentric（第一人称）视频的生成，方法利用共享的活动上下文而非预测目标视角结构。 创新点在于把跨视角桥梁从目标结构迁移到活动共享上下文，并将语义上下文、指向性锚点和密集外观三种互补信号通过时序对齐交叉注意力与 LoRA 适配注入预训练视频扩散模型，成功消除传统结构预测带来的误差传播。 采用 Qwen3‑VL 进行语义上下文提取、DINOv3 提取密集视觉特征、时序对齐交叉注意力、LoRA 微调、指向性锚点学习与 egocentric 教师监督等技术，并在 Wan2.2 latent 视频扩散模型上训练。 使用 EgoExo4D 和 Assembly101 两个同步 ego‑exo 数据集进行训练与评估。 与 Exo2Ego、VACE、WorldWander、Wan+ControlNet 等基线进行对比，实验显示在 FVD、FID、LPIPS、PSNR、R3M‑D 等指标上均取得或接近最佳表现，尤其在视角差异大的情境下显著优于传统方法。 局限性在于生成结果高度依赖预训练扩散模型的先验，无法完全保证物理可行性，对目标视角的几何细节仍有限，且尚未验证其在机器人或世界模型训练中的实际效益。

---

## 252. Resolvent-memory learning for neural operators

**arXiv ID:** 2612.12568 | [PDF](https://arxiv.org/pdf/2612.12568v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 253. S2B-STAR: From Counterfactual Shadows to Boundary Feedback in Safe Reinforcement Learning

**arXiv ID:** 2612.12642 | [PDF](https://arxiv.org/pdf/2612.12642v1)

**作者:** Zeqiao Li `[一作]` (Tianjin University), Zhiqiang Zuo `[通讯]` (Tianjin University)

**关键词:** `Machine Learning` `Reinforcement Learning`

提出了 S2B-STAR，一种将风险发现与 Bellman 标注分离的安全强化学习框架，利用最近策略漂移、成本批评器指导的有限阴影审计、边界投射和路由权重来收集真正的边界转移并修正成本批评器。 创新点在于：① 通过“更新优先化”的有限阴影审计将最近策略更新与成本梯度结合，发现传统采样难以捕捉的高风险方向；② 将高分阴影转换为可执行的边界动作，而不直接给阴影贴标签；③ 通过“路由”机制给边界转移的成本批评器目标赋予更高权重，从而提升风险评分的准确性和安全性。 核心技术包括：双成本批评器与双奖励批评器、对称成本评分（disagreement-augmented score）、Fisher 预条件的风险上升方向、有限网格前缀搜索、边界投射策略、路由权重调度、SAC-Lag 基础算法。 在 Safety-Gymnasium 的四个连续控制任务上评估：PointGoal1、CarButton1、PointPush1、RacecarCircle1。 与 PPO‑Lag、SAC‑Lag、CPO、FOCOPS、CPPO‑PID、CSPO、C‑TRPO、CUP、SHAPO 等传统安全 RL 方法以及仅做审计的 STAR 进行对比。S2B-STAR 在所有任务上实现了最高回报，并在三项任务中获得最低成本；在隐藏风险发现、误报率和成本评分的 AUPRC 等指标上也均优于基线。 局限性：① 仅在有限网格内提供安全保证，无法给出连续空间的安全证明；② 对成本评分的校准高度依赖，评分失准会影响边界投射；③ 需要额外的批评器查询和网格搜索，虽然开销不大，但在更高维度或更复杂环境中可能仍显昂贵。

---

## 254. Securing the Lifeline: Enforcing Read and Write Access Control in Vehicular Safety Services

**arXiv ID:** 2612.13218 | [PDF](https://arxiv.org/pdf/2612.13218v1)

**作者:** Muhammad Baqer Mollah `[一作]` (University of Houston), Kyu In Lee `[通讯]` (University of Houston)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Autonomous Driving` `Text`

提出基于访问控制加密（ACE）的车辆安全消息加密方案，能够同时对发送者（写入）和接收者（读取）进行细粒度授权； 创新点在于将跨域属性基 ACE 与零知识证明、重随机化令牌相结合，实现了安全、匿名且可验证的消息发布与接收，同时满足写入权限控制； 使用基于双线性映射的跨域属性基 ACE（CD‑ABACE）、非交互式零知识证明（NIZK）、对称加密（AES‑CBC）以及重随机化与签名技术； 实验使用模拟的安全消息负载（约100字节的shell脚本）和自定义的属性集合（写入属性：车辆角色、区段、信任等级；读取属性：方向、车道、距离），未使用公开数据集； 与现有的跨域属性基 ACE 基线方案比较，在 SS512 与 BN254 对齐下进行性能评估；在两种配对下，清理（sanitize）操作的平均时间分别为 11.25 ms/81.85 ms，略高于基线 7.30 ms/11.30 ms，说明虽然有额外的证明验证与重随机化开销，但整体性能仍在可接受范围内； 主要限制是额外的零知识证明验证与重随机化导致的计算开销，且方案依赖于对称密钥的安全分发与离线密钥管理，未来需进一步优化以降低延迟并提升可扩展性。

---

## 255. Duet: Physics-Inspired Dual-Stream Recurrent Learning for Coupled Pressure-Velocity Fields

**arXiv ID:** 2612.12770 | [PDF](https://arxiv.org/pdf/2612.12770v1)

**作者:** Xigui Li `[一作]` (Fudan University), Yuan Cheng `[通讯]` (Fudan University)

**关键词:** `Machine Learning` `Recurrent Neural Network` `Mesh` `Graph` `Physics Related`

提出了一种名为Duet的物理启发式双流递归神经求解器，用于在不规则三维网格上同时预测压力和速度场； 创新点包括：①在原始网格单元上进行线性时间的双向Gated Delta网络（GDN）传播；②为压力和速度设计独立的latent流并通过梯度形状的压力→速度转移与内容反馈的速度→压力转移实现非对称交叉耦合；③引入多轴Segment Retrieval（SegRet）实现高效的全局非局部通信； 技术核心为：双流结构、Bidirectional GDN扫描、Multi-axis Segment Retrieval、CrossDelta交叉耦合、梯度形状差分滤波、内容反馈机制以及残差+FFN更新； 使用的主要数据集为Aneumo的1000个血管几何（每个几何在4个入口质量流条件下共4000个样本），另外在Double-Delta飞机CFD数据集上进行外部流体测试； 与九个基线（PointNet、GraphSAGE、MeshGraphNets、GNOT、UPT、Transolver、Transolver++、LaMO、DoMINO）以及其他可比模型在同一数据集上对比，Duet在压力和联合速度的相对L2误差上分别比LaMO低21.3%和22.7%，比Transolver低约21%和20%，并在MAE、P99、R²等指标上亦领先； 局限性包括：仅针对稳态不可压流，未考虑瞬态动力学；对大规模多尺度网格的可扩展性和对不同边界条件的泛化能力仍待进一步验证；

---

## 256. Twin-in-the-Loop: Digital Twins as Persistent Shared State for Multi-Agent Video World Models

**arXiv ID:** 2612.13701 | [PDF](https://arxiv.org/pdf/2612.13701v1)

**作者:** Byungjun Kim `[一作]` (Seoul National University), Hanbyul Joo `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `World Model` `Video`

提出并实现了 Twin-in-the-Loop 框架，将视频生成器与共享数字双胞胎相结合，实现多人第一人称视角下的持续共享对象状态； 首次在多代理视频世界模型中引入从生成视频到数字双胞胎的回读机制，利用几何解释器和姿态读取器实现状态更新，而非传统物理引擎； 采用基于场景渲染与身体运动条件的学习视频生成器、预训练的几何解释器（输出 ID、NOCS、深度）以及基于 RANSAC 的姿态读取器，将生成视频中的物体变化恢复并写入双胞胎； 在 TRUMANS、ADT 两人交互数据集上训练和评估，并使用 HOT3D 的单视角交互视频；对真实场景进行 Aria 录制的近似双胞胎构建，用于定性演示； 与基于规则与 MuJoCo 物理引擎的基线视频模型对比，Twin-in-the-Loop 在视频质量（PSNR、SSIM、LPIPS）上均更优，在状态更新准确率上提升至约60%（对比规则 20%/MuJoCo 21%），并将“遗忘”观测率从约29%降低到3.6%； 方法依赖已知的刚体几何信息，无法处理变形或流体运动，对小物体或遮挡严重的物体易失效，并且对几何解释器的精度高度敏感。

---

## 257. HS-CVR: Test-Time Scaling with World Models for Spatial Reasoning

**arXiv ID:** 2612.13006 | [PDF](https://arxiv.org/pdf/2612.13006v1)

**作者:** Jiaqi Wei `[一作]` (Chinese Academy of Sciences), Jinqiao Wang `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision Language Model` `World Model` `Multimodality` `Benchmark`

提出了HS-CVR框架，结合假设引导的相机搜索和对抗性视图精炼，实现测试时对空间推理的可扩展提升。 创新点包括：①通过竞争空间假设驱动的相机搜索（HGS），精准定位能区分不同假设的视角；②采用移动/静止相机匹配对比的对抗性视图精炼（CVR），对生成视图进行关系级别的证据评估；③创建RefS-Bench基准，系统评测跨视角的组合空间推理。 使用冻结的VLM（如InternVL3‑14B、Qwen3.5‑27B）与可控相机世界模型（Stable Virtual Camera）进行MOVE/HOLD对比；实现签名分割、最优搜索、关系支持评分等机制。 实验基于SAT‑Real、RefS‑Bench（3000道几何基准题）以及多种大型VLM和前沿模型的直接问答数据。 在SAT‑Real上HS‑CVR分别在InternVL3‑14B和Qwen3.5‑27B下分别获得71.33%与84.00%的准确率，显著高于MindJourney和AVIC；在RefS‑Bench上HS‑CVR在InternVL3‑14B下达43.83%，在Qwen3.5‑27B下达77.80%，相较于直接问答提升显著，且生成视图数量下降92%以上，推理延迟亦大幅降低。 局限性在于对高质量世界模型和VLM的依赖，生成视图的匹配和几何校验对硬件与预算有要求；在更复杂或动态场景中的迁移性与鲁棒性尚未充分验证。

---

## 258. After ETH: Subexponential Parameterized Algorithms for Undirected Paths and Cycles

**arXiv ID:** 2612.13406 | [PDF](https://arxiv.org/pdf/2612.13406v1)

**作者:** Ajaykrishnan E S `[一作]` (University of California), Jie Xue `[通讯]` (New York University)

**关键词:** `Data Structures and Algorithms` `Graph`

提出一种随机算法，求解无向图中长度为k的简单路径（k-Path），并给出时间复杂度为 2^O(k·loglog k/(log k)^{1/4})·n^O(1)；同时证明若存在确定性 2^k/s(k)·n^O(1) 的有向 k-Path 算法，则会导致 FPT 与 W[1] 的等价。 创新点在于：① 设计了一个新的树分解结构，包含每个节点的“脊”路径和“薄”剩余部分，从而将大图分解成可以局部处理的子图；② 采用稀疏化技术对路径中的短“外出”段（excursions）进行压缩，生成一组低度子图，保证任意目标路径在其中；③ 将搜索过程转化为布尔张量收缩网络，并利用最新的张量收缩定理，使得在共享比特数较少的情况下实现子指数级的计算。 主要技术包括：树分解与粘接（adhesion）控制、稀疏化与代表族（representative families）构造、布尔张量收缩（Boolean tensor contraction）与并行计数、以及随机化的孤立性技术。 论文没有在真实数据集上进行实验；所有实验结果均为理论分析与证明。 与传统的 2^O(k)·n^O(1) 算法相比，该算法在 k 较小而 n 较大时提供了显著的子指数加速；实验上（理论上）时间复杂度下降了约 loglog k/(log k)^{1/4} 的因子。 限制包括：仅适用于无向图；对有向图仅给出确定性算法的困难下界，尚未提供相同级别的随机子指数算法；稀疏化与张量收缩的实现依赖于较强的理论工具，实际实现可能成本高；以及对参数 k 的取值要求 k≥64。

---

## 259. Quantized Models That Think Too Long: A Think-Budget Remedy for Speedup Dilution

**arXiv ID:** 2612.12635 | [PDF](https://arxiv.org/pdf/2612.12635v1)

**作者:** Wenwu Fan `[一作]` (Huawei), Liangsheng Zhu `[通讯]` (Huawei)

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text`

提出量化语言模型在推理过程中产生“思考”长度拉长，导致量化加速被稀释，并通过无训练的两阶段方法（Think‑Budget + No‑Rep）显著缩短思考长度、提升解码速度并保持或提升准确率。 创新点在于将量化导致的终止延迟（termination delay）视作主要瓶颈，提出仅在推理时强制触发思考终止的预算机制与提示策略，无需重新训练或精度校准即可恢复或提升速度与准确性。 技术手段包括：
1) 通过分析量化对终止词排名的影响揭示终止延迟；
2) 在 vLLM 中实现日志处理器（logit processor）强制在预设思考预算后输出终止词（Think‑Budget）；
3) 在 prompt 中加入“No‑Rep”指令，抑制不必要的再检查；
4) 采用量化方案（W4A4、W4A8）与高精度 BF16 作为对照。 使用的数据集包括：GPQA（198道多选题）、AIME2026（30道数学推理题）、MMLU 与 MMLU‑Pro（分别 1000 与 700 道短推理题）。 与基线（高精度、量化+无策略）以及单独使用 No‑Rep 或 Think‑Budget 的方案比较，实验显示：
- 在 Qwen3.6‑27B/GPQA 上，思考长度缩短约 23.6%，准确率从 162 提升至 173/198，估计解码速度提升 1.31×；
- 在 DeepSeek‑V4‑Flash/AIME 上，思考长度减少 43.4%，准确率提升至 95.55%，估计速度提升 1.77×；
- 对 MMLU/MMLU‑Pro 的短推理任务，输出长度下降 19–25%，速度提升 23–34%，准确率提升 0.6–4.2%。 局限性包括：
1) 需要手动设定思考预算 B，过小会截断有价值的推理，过大又无法完全消除长尾；
2) No‑Rep 可能抑制必要的再检查，导致某些难题答案质量下降；
3) 仅在实验环境（vLLM、Ascend NPU）验证，未覆盖多种硬件/部署场景；
4) 目前不支持自适应触发，仅在固定阈值处强制终止，未来可改为检测“延长思考”后再触发。
}

---

## 260. Accelerating Streaming Data for AI with an Intelligent Memory Fabric

**arXiv ID:** 2612.11762 | [PDF](https://arxiv.org/pdf/2612.11762v1)

**作者:** John Clunan `[一作]` (Ultrata, LLC), Ryan Coffee `[通讯]` (SLAC National Accelerator Laboratory)

**关键词:** `Machine Learning` `Computational Efficiency` `Safty and Privacy` `Image` `Video` `Time Series` `Physics Related`

开发并评估了一种基于后量子零信任架构的智能内存织构（Intelligent Memory Fabric，IMF），以提升流式 AI 数据摄取吞吐量和写入延迟。 创新点在于将零信任加密与近内存写路径相结合，实现写延迟仅 3 微秒、帧率可达 200,000+ fps，较传统 HDF5 + page‑cache 写入提升了约两倍级别。 技术主要包括后量子零信任安全架构、近内存计算（Near‑Memory Computing）、Intel KVM/裸机环境中的 UCS/IMF 服务、HDF5 序列化、CookieSimSlim 模拟数据以及基准测试框架。 使用了 SLAC LCLS‑II 相关的 CookieSimSlim 生成的约百万帧（16×320，20,480 字节/帧）模拟图像数据集。 在 SLAC S3AI 裸机与 Ultrata 虚拟机上，分别跑基线（HDF5 page‑cache）与 IMF，在相同时间窗口、相同工作负载下比较；IMF 平均帧率约 263k fps，基线仅 3.4k fps；写延迟从 274‑320 微秒降至 3.5‑4.5 微秒，吞吐提升约 78‑128 倍。 局限性包括实验仅在单节点基准环境，未覆盖多节点并行或极端高帧率下的网络/存储瓶颈；安全加密对功耗与硬件资源的具体影响未深入评估；实际部署需进一步验证与现有系统的兼容性与扩展性。

---

## 261. Adaptive Behavioral Foundation Models: Continual Training from Reward-Free Experience

**arXiv ID:** 2612.13513 | [PDF](https://arxiv.org/pdf/2612.13513v1)

**作者:** Akash Karthikeyan `[一作]` (Mila - Quebec AI Institute), Pierre-Luc Bacon `[通讯]` (Mila - Quebec AI Institute)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Meta Learning` `Contrastive Learning` `Reinforcement Learning` `Sequential`

提出 AdaBFM，一种通过奖励无关在线经验进行持续训练的行为基础模型，能够在未知动力学下实现零样本任务推理并通过可学习的动态先验实现自适应。 创新点：①将行为基础模型视为适应性贝叶斯先验，利用因果记忆和后验成功者特征集合进行动态推理；②在零样本阶段通过递归后验更新实现在线自适应；③使用预测的成功者-信念熵减作为主动探索的诱导信号，避免无关探索。 技术：自监督学习的 TD-JEPA 成功者特征预测；因果 LCL（lcl）上下文编码器；成功者特征集合与贝叶斯后验更新；奖励无关持续训练策略（task‑compatible exploration + full 参数微调）；熵减诱导的探索决策。 数据集与环境：导航（PointMaze、D4RL 迷宫）、行走与运动学（HalfCheetah、Ant、Humanoid tracking）、精细操作（Adroit Pen）以及持续变化的 PointMaze（门控随机切换）。 与基线（TD-JEPA、GRU‑TD-JEPA、MetaBFM、BFB 等）对比，AdaBFM 在 38 个配置中零样本阶段取得 28/38 的最高平均成绩，持续训练后提升至 30/38；在 Humanoid tracking 中零样本 33.3% 提升至 50.8%；整体比对照组平均提升 20‑30% 以上。 局限性：①假设任务奖励标签已知，若离线奖励数据覆盖不足会影响任务推理；②成功者特征集合仅为有限的近似，无法完全捕捉真实动力学后验；③目前方法以低维状态为主，扩展到高维视觉域仍需进一步研究。

---

## 262. Agentic Search for Deployment-Specific Configuration of Promptable Detectors

**arXiv ID:** 2612.13066 | [PDF](https://arxiv.org/pdf/2612.13066v1)

**作者:** Kyeongryeol Go `[一作]` `[通讯]` (Superb AI), Kyeongryeol Go (Superb AI)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Optimization` `Hyperparameter Search` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Prompt Engineering` `Image` `Multimodality`

本文提出了一种基于代理的配置搜索框架，自动在每个部署环境中为promptable目标检测器挑选最优的配置信息； 创新点在于将部署配置视为一个搜索问题，并使用LLM规划器与配对自举门控机制，使得配置能够针对每个部署的具体错误模式自适应地调整； 核心技术包括LLM驱动的规划器、配对bootstrap采样判定门控、低秩适配、得分校准、文本与视觉负样本、视觉示例、类别名称重写以及图像切块推理等多种配置组件； 实验使用了七个不同的数据集以及三种promptable检测器（ZERO、Grounding DINO、YOLOE）共计24个部署实例，并在Roboflow20‑VL的20个少量样本数据集上进一步验证； 通过在保留的holdout集上进行一阶95%下界评估并在sealed test split上测量，搜索方法在七个部署上平均提升0.05到0.41的micro F_β（mAP也同步提升），在少量样本设置下mAP从19.9提升至28.8，显著优于DetPO等现有基线； 局限性包括：仅使用单一LLM规划器，跨检测器实验仅覆盖三种检测器；在稀疏或不完整注释的监督下候选评估受限，导致部分部署出现回退；此外配置的有效性在很大程度上依赖于规划器提出的修改方案与配置空间的覆盖度。

---

## 263. Good Solutions Are Not Always Worth Expanding: Beyond Current-Front Selection in Pareto Rule-Set Search

**arXiv ID:** 2612.12901 | [PDF](https://arxiv.org/pdf/2612.12901v1)

**作者:** Linge Li `[一作]` (Chinese Academy of Sciences), Ningquan Weng `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Optimization` `Tabular` `Finance Related`

提出并实现了InTimeRS方法，用于固定规则池、仅增规则集合的双目标Pareto搜索，并深入研究了覆盖重叠对增量收益的影响。 创新点在于揭示当前目标值无法预测增量收益，提出将输出归档与扩展资格分离的框架，并给出覆盖重叠的判定与基于验证超体积的优先级策略。 使用了精确覆盖计数、HVC（超体积贡献）、验证超体积评估、覆盖多样性评分ν、上下文线性模型自适应宽度、以及NSGA-II、SMS-EMOA等基准算法。 实验采用了六个二分类数据集：Fraud、Bank、Australian、German、MAGIC和QSAR。 通过与PORS‑HVC‑k10和Balanced NSGA‑II的对比，InTimeRS在六个数据集上平均超体积最高、IGD+略优，规则数波动，但差异未达统计显著性。 局限性包括仅适用于固定池、增量规则、disjunctive预测场景；未提供有限宽度下的完整恢复或效率保证，且结果对预算与数据敏感。

---

## 264. vEM-Bench: An End-to-End Agent Benchmark for Cellular Ultrastructure Analysis from Voxels to Conclusions

**arXiv ID:** 2612.12808 | [PDF](https://arxiv.org/pdf/2612.12808v1)

**作者:** Jinyue Guo `[一作]` (Shanghai Artificial Intelligence Laboratory), Chi Zhang `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Convolutional Neural Network` `Large Language Model` `Agentic AI` `Image` `Biomedical Data` `Benchmark`

设计并发布了 vEM‑Bench，评估从体积电子显微镜（vEM）原始图像到结构重建、测量与科学结论的完整工作流程。 创新点在于：①构建多维证据链评估协议，将结构重建、测量精度、证据判断和操作可靠性分离评估；②提供 235 个跨 16 个数据源、5 类结构的任务集合，实现从原始数据到结论的端到端评估。 技术手段包括：大规模多模型、多工具推理（OpenAI Codex、Claude、Qwen 等）与离线工具（U‑Net、nnU‑Net、SegNeuron、MitoNet 等）结合；评估指标涵盖 Dice、VI、PQ、Wasserstein 距离、统计误差等；采用离线工具链与 LLM 规划、执行、验证流程。 使用 16 个 vEM 数据集（包括 FIB‑SEM、ssTEM 等），覆盖神经元、线粒体、突触、囊泡簇和细胞核等结构，任务总数 235，包含多种体素分辨率与采样比例。 通过 12 种配置（7 个引擎 × 6 个模型族）在 10 维度评估指标上进行比较，最佳宏观得分 0.692，证据判断最高 0.740；但突触重建仍是最弱环节；与专家工作流对比，专家在重建与测量上略优，显示当前模型仍需提升。 局限性：数据主要来自神经组织，缺乏独立生物复制的对比；部分模型训练数据公开与未公开的混合，可能引入污染；单次运行未评估方差；案例覆盖仅限 3 个代表任务，未覆盖所有操作细节。

---

## 265. Level Crossing Rate Approximations for Composite FSO Channels With Uniform Error Guarantees

**arXiv ID:** 2612.12240 | [PDF](https://arxiv.org/pdf/2612.12240v1)

**作者:** Dong-ha Oh `[一作]` (Chungbuk National University), Jung-Hoon Noh `[通讯]` (Chungbuk National University)

**关键词:** `Information Theory` `Stochastic Differential Equation` `Time Series`

推导了复合自由空间光链路（对数正态湍流+Rician指向误差）下的级别穿越率（LCR）近似，并给出了严格的误差保证。 提出了 RSS 下界结合加权求和上界的统一框架，得到均匀 3.21% 的低估保证和 1.65% 的双侧误差保证，同时给出使用单一极限率的充分条件。 主要技术包括 Rice 公式、产品过程不等式、对数正态与 Rician 分布的解析积分、误差函数与抛物柱函数的闭式表达以及数值积分与高斯过程仿真。 采用合成的随机过程参数（σ_Y^2、γ^2、boresight s、τ_a/τ_p 等）生成 1200 条不同条件的仿真数据，没有使用公开实验数据集。 通过与高精度数值积分结果对比，RSS 最高误差为 3.05%，校正估计为 1.63%；在所有 1200 条测试条件下，RSS 的误差上限均低于 3.21%，校正估计满足 1.65% 的双侧误差保证。 局限性包括对湍流与指向误差独立、对数正态湍流和 Rician 指向误差的假设，以及在实际链路中需要验证时域相关性与稳态假设。

---

## 266. CoEvoDAgger: A Self-Improving Agentic DAgger Framework for Robot Manipulation

**arXiv ID:** 2612.13474 | [PDF](https://arxiv.org/pdf/2612.13474v1)

**作者:** Hangtian Hu `[一作]` (Peking University), Hao Dong `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Agentic AI` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Video` `Text` `Sequential`

提出CoEvoDAgger框架，让LLM教师与VLA学生在无人工监督的情况下共同进化，以自我纠正机器人操作中的失误 创新点在于可逆探索树+手回机制，使教师在局部修复时安全回溯、仅在学生可继续时返还控制；对成功与失败分支进行对比，自动构建可复用的规则与代码；并通过保留感知的细粒度微调避免技能遗忘 使用可逆探索树、手回策略、对比式教师进化、保留感知微调、LLM+工具库、数字孪生仿真与实机部署 主要在RoboCasa365厨房数据集、数字孪生的抽屉与碗叠任务 与纯回放微调、全程程序化补偿等方法对比，在RoboCasa365上提升目标任务+10.8个百分点、保持保留任务不退化；在数字孪生和真实机器人上分别显著提升终端成功率（抽屉+20%） 依赖仿真快照与精确回放，需先构建数字孪生；对仅在真实环境中出现的失误无法收集修正；实验仅限两轮迭代，长期迭代效果未知

---

## 267. The matching rule makes the ranking: an evaluation of file carving and deleted-file recovery tools with a preregistered analysis

**arXiv ID:** 2612.13225 | [PDF](https://arxiv.org/pdf/2612.13225v1)

**作者:** Tanguy Gernot `[一作]` `[通讯]`, Tanguy Gernot

**关键词:** `Cryptography and Security` `Benchmark`

对多种文件恢复工具（PhotoRec、Foremost、Scalpel、Scalpel3、tsk_recover）在不同文件系统与删除/碎片/覆写/重新格式化场景下的恢复性能进行系统评估，并通过五种不同的匹配规则（精确、前缀、覆盖 0.9/0.5、低覆盖+可解码）来衡量工具的排名和效果。 ①首次量化匹配规则对工具排名的影响，发现规则不同会导致显著的排名倒置；②提出基于完整字节位置信息的最佳一一匹配方法，并预注册分析流程；③将文件系统元数据恢复与文件雕刻（carving）在同一数据集上并行比较，揭示两者互补性。 使用精确到字节的布局（ground truth）进行输出定位；采用匈牙利算法实现最佳一一匹配；定义覆盖率、纯度、顺序、位置等指标；通过覆盖率阈值、前缀匹配、可解码检查等规则评估文件是否被恢复；对工具配置进行多实验并记录输出体积与精度。 基于 17,500 文件的 26,584 个期望文件（PDF、JPEG、PNG、GIF、BMP、TIFF、ZIP、Office 等）构建的 512 MiB 虚拟磁盘数据集。每个磁盘格式（FAT32、exFAT、ext4、NTFS）在四种场景（simple、fragmented、overwritten、without metadata）下各生成 2–3 张图片，共 40 张。 在 12 种工具/配置上进行统一测评，使用五种匹配规则对每张图片进行评估；通过召回率、严格/操作精度、输出体积等指标对工具进行排名；结果显示：PhotoRec 默认配置在精确规则下召回最高；在覆盖 0.9 规则下，Scalpel 成为第一；tsk_recover 在元数据恢复上精准，但在无元数据场景下无效。整体来看，文件雕刻与元数据恢复互补，结合使用可提升恢复覆盖。 局限性包括：仅 512 MiB 大小的图片；每个组合只有 2–3 张图片，导致置信区间宽；碎片化模型为人为交错写入，未覆盖真实 SSD 擦除行为；工具仅跑默认或极少的专家配置，未探索所有参数组合；Scalpel3 在默认配置下无法运行，导致结果不完整；仅评估了已知文件格式，未覆盖未知/自定义文件；缺少真实磁盘物理损坏情景。

---

## 268. RayMem: Ray-Indexed Memory for Consistent Video World Models

**arXiv ID:** 2612.13043 | [PDF](https://arxiv.org/pdf/2612.13043v1)

**作者:** Leyan Chen `[一作]` (Shanghai Jiao Tong University), Zequn Yang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `Generation` `Representation Learning` `Diffusion model` `World Model` `Neural Radiance Field` `Video` `Sequential`

提出一种基于光线-补丁记录的深度无关记忆机制，用于视频世界模型，以提高回访一致性。 创新点在于将光线作为精确、patch级别的地址，不需要深度估计，实现安全合并与高效检索。 使用基于Diffusion的Wan2.1-1.3B生成器、PRoPE编码和自定义的Ray‑Patch记忆写入/读取算法。 使用Unreal Engine录制的Context‑as‑Memory数据集，共2400个20s剪辑进行训练，104条测试轨迹。 与2D帧记忆、3D点/潜在记忆等基线在104条回访轨迹上对比，PSNR提升1.1dB（相较2D）和2.6dB（相较3D），并在Orbia基准上获得与14B模型相当的内容持久性和3D自洽性。 局限在于假设场景静态，对动态对象的处理尚未实现。

---

## 269. RSI-Exam 1.0: Benchmarking Recursive Self-Improvement through Executable Research

**arXiv ID:** 2612.12838 | [PDF](https://arxiv.org/pdf/2612.12838v1)

**作者:** Xinyu Ye `[一作]` (University of North Carolina at Chapel Hill), Huaxiu Yao `[通讯]` (University of North Carolina at Chapel Hill)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Text` `Tabular` `Time Series` `Biomedical Data` `Benchmark` `Finance Related`

提出了RSI‑Exam 1.0，一个面向六大科研领域（AI系统与模型、机器人与感知、优化与搜索、生物科学与化学、物理与工程科学、金融与软件）的基准，用来评估大型语言模型代理在有限时间内改进已有科研方法并且改进能在隐藏数据上泛化的能力。 核心创新在于：①将任务拆解为可验证的“可见”与“隐藏”输入，保证最终分数来自未见过的数据；②采用锚定尺度（starter 0，参考 60，上限 100）统一跨任务评分；③多阶段严格评审（专家校准、自动检测、任务审查、回滚审计）以防止奖励劫持和漏洞；④公开任务与代码仓库，使研究过程透明可复现；⑤系统化对比多种模型‑仿真器组合（如Claude Code、OpenAI Codex、Gemini、Meta Muse等）。 技术手段包括：Harbor容器化流水线、模型‑仿真器（coding agents）、自动化检测脚本、基准评估脚本、日志跟踪与可视化；在训练过程中使用大语言模型自我规划、工具调用与代码生成。 使用了来自130+领域专家、50所机构的真实科研任务，涵盖数百个公开与私有子任务；示例数据集包括 Banking77（银行客服意图分类）、电力线路分布数据、单细胞与分子模拟数据等，任务内嵌自定义数据集与隐藏测试集。 在19个模型‑仿真器组合（共20个系统）上进行12小时roll‑out评估，最佳系统（Claude Fable 5.2）平均分约43/100；在可见数据上的平均分更高，差距约9–10%，说明泛化效果有限。不同系统在六个领域表现相似但均低于参考解；更强系统仍能在已强大起点上继续提升（约55%任务改进），弱系统则几乎无效。 局限性包括：①跑卷限时12h、固定计算资源，限制了任务难度；②每个系统仅在单一仿真器上评估，模型与仿真器配合影响分数；③任务数量与多样性有限，仍未覆盖所有科研场景；④泛化不足（可见/隐藏分数差距）与奖励劫持风险需进一步强化；未来计划扩充任务、提升跑卷时长与多仿真器评估。

---

## 270. RADI: Reasoning Anchor Guided Implicit Chain-of-Thought Distillation for Conversational Stance Detection

**arXiv ID:** 2612.12649 | [PDF](https://arxiv.org/pdf/2612.12649v1)

**作者:** Kunjie Qian `[一作]` (Hefei University of Technology), Zenglin Shi `[通讯]` (Hefei University of Technology)

**关键词:** `Computation and Language` `Classification` `Knowledge Distillation` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text` `Sequential`

提出一种 RADI 框架，利用教师 LLM 的结构化 Chain-of-Thought (CoT) 推理，通过隐状态锚点将推理过程隐式蒸馏到学生模型，实现无需生成中间推理步骤即可完成会话立场检测。 创新点在于：①设计三阶段结构化 CoT 提示，引导教师产生任务相关的推理；②从教师隐藏层提取四个推理锚点（三阶段边界+答案位置），并对齐到学生的不同深度层；③将隐式特征蒸馏与答案 logit 蒸馏、交叉熵监督结合，实现多层次、任务特定的知识迁移；④在训练时消除推理生成开销，保持推理时与直接推断相同的延迟。 技术手段包括：大型语言模型 (Qwen3-32B/8B、Llama-3.1-70B/8B) 作为教师/学生；结构化 CoT 提示与隐藏状态抽取；多深度特征对齐 (cosine 距离)、logit 蒸馏 (top‑K softmax)；LoRA 参数高效微调；评估使用 F_avg、macro‑F1 等指标。 使用两个公开数据集：MT‑CSD（英文 Reddit 多轮对话，共 5 目标）和 C‑MTCSD（中文微博多轮对话，共 5 目标），分别评估 in‑target 与 cross‑target 立场检测。 与 10+ 基线（任务特定模型、零样本 LLM、CODI、SFT‑LoRA 等）对比，RADI 在 MT‑CSD 上 58.10%/80.38% 的 F_avg 领先所有基线，尤其在跨目标迁移中显著提升；在 C‑MTCSD 也取得 80.38% 的 F_avg，显著优于 CODI 和 SFT‑LoRA；推理效率与 SFT‑LoRA 相当，且比 CODI 快 83% 以上。 局限性：①蒸馏的推理锚点虽然提升性能，但尚未通过层级探测验证学生是否真正“理解”各阶段推理；②方法主要验证于二阶目标对话，未覆盖长链或多分支对话的复杂情境；③对低资源或不同语言的泛化仍需进一步实验；④结构化 CoT 设计需人工调整，对其他任务迁移可能需要重新设计。

---

## 271. TailSafe: Avoiding Conditional-Tail Loss in User-Level Differentially Private HPC Job Traces

**arXiv ID:** 2612.12453 | [PDF](https://arxiv.org/pdf/2612.12453v1)

**作者:** Jiheon Choi `[一作]` (Ajou University), Sangyoon Oh `[通讯]` (Ajou University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Safty and Privacy` `Optimization` `Time Series`

提出了一种无阈值后处理方法 TailSafe，利用用户级差分隐私直方图机制，在保持相同隐私预算的前提下，保留 HPC 作业轨迹的高分位运行时间信息，以支持保守的 backfill 调度。 发现传统 3σ 后处理阈值会剔除稀疏的长运行时间单元，导致高分位预测失效；TailSafe 通过去除正阈值并按噪声总计控制输出规模，成功恢复高分位覆盖并保持同等隐私预算。 采用用户级贡献上限的直方图 Laplace 机制实现差分隐私；后处理阶段进行非负裁剪、比例重标定；与传统阈值、无阈值原始直方图、Private‑PGM 等方案比较；使用 EASY backfilling 回放与 UARP 预测器评估效果。 九条公开 HPC 作业轨迹，来自 Parallel Workloads Archive 与 Argonne Leadership Computing Facility；按 70% 时序拆分训练/测试。 通过全局分布相似度（KS、TV）、高分位覆盖率、EASY 预约违约率、回填率以及 UARP 预测误差等多维度指标进行对比；TailSafe 在 q≥0.9 的保守分位下保持或提升覆盖率，预约违约率显著降至 0（相较传统阈值为 0.334），但因保留噪声导致平均浪费误差略高。 仍存在保留噪声导致的过度保守预测，TailSafe 无法进一步提升回填效率；实验仅在九条轨迹及 ε=2 设置下验证，对更高 ε 或不同工作负载的适用性尚不确定；需要更细粒度阈值调节以平衡安全与效率。

---

## 272. MOCNav: Direction-Aware Evidence Competition over Multi-view Object-Centric Memory for Object-Goal Navigation

**arXiv ID:** 2612.12386 | [PDF](https://arxiv.org/pdf/2612.12386v1)

**作者:** Jianfei Yang `[一作]` (Xidian University), Quan Wang `[通讯]` (Xidian University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Object Detection` `Segmentation` `Convolutional Neural Network` `Simultaneous Localization and Mapping` `Image` `Point Cloud`

设计并实现了MOCNav框架，利用方向感知的多视角记忆和多视角共识验证提升零样本目标导航的目标确认性能。 创新点在于引入方向分组与冗余抑制机制，限制相同视角重复支持，并通过跨视角共识验证来纠正误判。 使用了SAM 3.1分割、深度投影、方向分组、覆盖度与置信度融合、跨视角共识验证，并基于ApexNav的地图与规划模块。 实验使用HM3Dv1、HM3Dv2和MP3D三个室内导航基准数据集。 与多种基线（如ApexNav、MSGNav、TrajRAG等）在SR/SPL上对比，MOCNav在HM3Dv2上取得83.5% SR和42.2% SPL，显著优于其他方法。 局限性包括受已采集视角限制，狭窄通道缺少侧向证据；类别得分非概率校准；固定角度/体素分辨率可能不适用于不同尺度物体。

---

## 273. Ultra-Low-Rate Semantic Text Compression with Anchored Language Models

**arXiv ID:** 2612.12197 | [PDF](https://arxiv.org/pdf/2612.12197v1)

**作者:** Jinheng Zhang `[一作]` (University of Pennsylvania), Shirin Saeedi Bidokhti `[通讯]` (University of Pennsylvania)

**关键词:** `Information Theory` `Compression` `Transformer` `Large Language Model` `Text`

研究了在超低比特率条件下的语义文本压缩，并提出了Anchored Channel Simulation with Language Models（ACSLM）两阶段压缩框架。 创新点在于将锚定词与共享随机生成的候选句子结合，利用通道模拟与Poisson过程实现索引选择，从而在保持语义相似度的同时显著降低码率。 采用了掩码语言模型（MLM）、句子嵌入+余弦相似度、双向蕴含（NLI）作为语义损失度量、算术编码、共享随机种子以及Poisson功能表示等技术。 使用了WikiText和欧盟议会（European Parliament）语料库中的100句文本进行实验。 与Predictive Masking、Lossy EPC、Deterministic Infilling、Crossword等基线方法对比；在低比特率场景下，ACSLM在余弦相似度和双向蕴含指标上均明显优于其他方法，尤其在欧盟议会语料上表现最为突出。 限制包括：需要预训练的MLM和共享随机种子；未充分利用前一句重建信息；候选池大小和生成成本对性能有影响；在极长或复杂词汇掩码时效果仍有限。

---

## 274. Watching the Demo, or Ignoring It? Demonstration-Faithful In-Context Imitation for World Action Models

**arXiv ID:** 2612.11911 | [PDF](https://arxiv.org/pdf/2612.11911v1)

**作者:** Haoyu Zhao `[一作]` (National University of Singapore), Shuicheng Yan `[通讯]` (National University of Singapore)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `World Model` `Video`

提出一种新的上下文世界动作模型，能够让机器人在仅给定单个演示后，按演示路径执行任务。 创新点在于：1) 在动作分支中加入门控交叉注意力直接读取冻结的 DINOv2 演示特征；2) 通过语义前瞻（semantic foresight）预测未来特征，并用其作为索引对演示进行软匹配，从而让动作跟随演示；3) 采用对抗式演示对齐训练，提升对演示的依赖。 使用 DINOv2 视觉特征、WAM 结构、门控交叉注意力、语义前瞻预测、键值索引机制、流匹配训练以及 counterfactual supervision。 主要数据集包括：RoboTwin 2.0（6 个隐藏任务）、IG‑10K（5 个难度等级）、以及基于仿真与真实机器人收集的演示对齐对（counterfactual pairs）。 与 Zero‑WAM、OSVI‑WM、WAN‑Action、LingBot‑VA、ACT/DINOv2 等方法对比，严格成功率从 51.2% 提升至 63.2%，在 RoboTwin 2.0 上零样本成功率从 45.0% 提升至 54.3%，在 IG‑10K 上提升到 7.5%（相对最高）。 局限性：对演示顺序的敏感度仍存在，视角不变性表现不佳；对复杂多目标任务的扩展性有限；对真实世界物理噪声的鲁棒性仍有提升空间。

---

## 275. PANDEN: Physics-Aware Neural Differential Equations for Network Diffusion

**arXiv ID:** 2612.13416 | [PDF](https://arxiv.org/pdf/2612.13416v1)

**作者:** Shuyang Zhang `[一作]` (Michigan State University), Xiaojing Ye `[通讯]` (Georgia State University)

**关键词:** `Social and Information Networks` `Explainability and Interpretability` `Computational Efficiency` `Graph Neural Network` `Ordinary Differential Equation` `Graph` `Physics Related`

本文提出一种物理可知的连续时间神经微分方程框架 PANDEN，用于从多次扩散事件中同时恢复隐含的传播网络结构并预测影响力。 其创新在于将均值场近似与Mori–Zwanzig记忆正则化相结合，使用受约束的神经修正保证感染概率保持在[0,1]并维持传播过程的进步性，从而在不依赖显式传播模型的前提下实现可解释的网络推断。 使用了可微 ODE (Neural ODE)、自适应步长求解、梯度反向传播的 adjoint 方法以及带正则化的稀疏 L1 正则来学习传输矩阵、权重、记忆通道与神经网络参数。 在三类合成 Kronecker 网络（随机、分层、核心‑周边）以及真实微博数据集上进行了实验。 将 PANDEN 与 NetRate、FIM、NMF、InfluLearner、IMINFECTOR 等基线对比，结果显示在合成网络中 PANDEN 的传输矩阵相关系数最高，且在大规模网络上保持更高的准确度；在影响力预测方面，其 MAE 低于其他方法，尤其在长链路或大规模微博样本中表现最优。 局限性包括目前仅支持静态有向网络、SI 传播与指数传输时间假设，且在极大规模社交网络时计算成本仍然较高，未来需扩展到可变网络、其他分布以及利用社区聚合减少复杂度。

---

## 276. ChemVD: Constructing Open-world Reaction Variable Spaces via Hierarchical Contrastive Alignment

**arXiv ID:** 2612.12286 | [PDF](https://arxiv.org/pdf/2612.12286v1)

**作者:** Pengxinag Cai `[一作]` (Shanghai Artificial Intelligence Laboratory), Zhehong Ai `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Machine Learning` `Drug Discovery` `Retrieval` `Transformer` `Contrastive Learning` `Large Language Model` `Graph`

本研究提出ChemVD框架，用于在开放候选库中高效构建实验变量空间，帮助实验室在有限预算下快速筛选高产率反应条件。 创新点在于将反应–类别–试剂三层级关系嵌入检索空间，并结合多正样本对比学习、产率感知加权与化学约束，显著提升对未见试剂的泛化与子空间质量。 技术包括层次化检索、共享嵌入空间、多正对比学习、产率加权监督、化学先验约束，以及利用冻结的8B LLaMA 3.1 作为背景编码器。 使用的数据集包括ChemRANG化学反应数据库和高通量实验HTE-OOD数据，分别用于训练和评估。 与传统分类、生成式和对比学习基线相比，ChemVD在Reagent-Split和HTE-OOD任务上实现了wMRR≈65、MAMY≈68%（20%预算）等指标，超越同类方法并仅落后于大规模LLM约3个百分点。 局限性在于依赖预训练编码器的表达能力，尚未在实际实验中验证，且在极端稀疏数据和不同化学空间时可能仍需进一步的领域预训练与后训练。

---

## 277. Report-Derived Pseudo-Labels for MRI-Only Knee Abnormality Classification Under Extreme Label Scarcity: An Exploratory Study

**arXiv ID:** 2612.12896 | [PDF](https://arxiv.org/pdf/2612.12896v1)

**作者:** Hardik Runwal `[一作]` (Manipal Institute of Technology), Aadi Subramanya `[通讯]` (Manipal Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Convolutional Neural Network` `Image` `Biomedical Data` `Text` `Magnetic Resonance Imaging` `Multimodality`

使用报告提取的伪标签在极少标注下改进MRI仅用模型对膝关节异常进行分类 提出规则式多语言报告提取器与保守过滤器，并在极少验证标签的条件下验证伪标签对ACL和半月板判别的提升 基于ResNet18的单通道MRI编码器、中心切片采样、注意力池化、ImageNet预训练、数据增强、伪标签软/硬处理 RSNA膝关节异常检测数据集，包含4407例MRI，58例验证标签 采用三折重复交叉验证，使用宏平均ROC-AUC进行比较，伪标签+强模型实现宏AUC 0.803，明显优于验证标签控制的0.697 验证样本极少、滤波策略未独立验证、患者级别独立性未保证、结果仅为探索性，需更多验证集与独立测试

---

## 278. MariBench: Benchmarking LLM Agents for Maritime Operational Judgment over Raw AIS Data

**arXiv ID:** 2612.12986 | [PDF](https://arxiv.org/pdf/2612.12986v1)

**作者:** He Lu `[一作]` (Nanyang Technological University), Ran Yan `[通讯]` (Nanyang Technological University)

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Transformer` `Large Language Model` `Agentic AI` `Time Series` `Tabular` `Benchmark`

提出并实现了MariBench，一套针对原始AIS流的交互式代理基准，用于评估海事操作判断； 创新点在于将感知、判断与行动分层，专门评估工具使用过程，并揭示模型在判断层的过度升级偏差； 采用LLM代理的工具调用协议，结合结构化工具集（如gap检测、ETA估算、航迹趋势等），并通过显式工具调用记录实现可追溯评估； 使用2023年全年集装箱船AIS数据构建380个案例，涵盖异常诊断、ETA推理和轨迹理解三大任务族； 通过对17个来自9家供应商的LLM模型进行统一评测，发现感知层几乎达到100%准确率，但判断层仅45–62%准确率，且在50个低运动控制案例中，模型平均误报率高达87%； 局限性主要在于单一域AIS数据集的覆盖，缺乏跨域验证，且过度升级偏差可能受数据特征与提示方式影响，未能证明在其他操作监测场景中的适用性。

---

## 279. Improving Human Traversal-Time Prediction by Learning Context-Dependent Walking Speed Dynamics

**arXiv ID:** 2612.13013 | [PDF](https://arxiv.org/pdf/2612.13013v1)

**作者:** Kristian Dalland `[一作]` (University at Buffalo), Ehsan T. Esfahani `[通讯]`

**关键词:** `Machine Learning` `Optimization` `Convolutional Neural Network` `Time Series` `Sequential`

本文通过将物理基础的能量与疲劳模型与轻量级CNN结合，学习上下文依赖的步速动态，以提高长途徒步的行走时间预测精度。 创新点在于利用短期路径、地形、能量储备等多维上下文通过1D‑CNN预测“首选步速”，并通过功率利用一致性调整（PUCA）纠正模型低估能量利用的问题，从而实现既符合能量约束又具动态步速的混合模型。 技术手段包括：物理能量耗费与疲劳动力学混合模型；短期上下文的1D卷积神经网络；功率一致性调整；Wilcoxon符号秩检验和Cliff delta效应量分析；Lin’s CCC 评估全程时间一致性。 使用了1616条公开GPS徒步轨迹（覆盖德国、奥地利、意大利、瑞士），总行程约20000公里，约7500小时，并通过高精度数字高程模型与车载GPS数据重采样。 与传统地形驱动公式（Tobler、IC）以及静态混合模型相比，速度预测的MAPE下降，JS散度更接近真实分布；行走时间预测在中长途时MAPP显著低于静态模型（短途相近），并在统计上表现为显著提升。 局限性包括仅基于GPS轨迹，缺乏直接疲劳和个体生理测量；负荷估计采用经验比例，未考虑个体差异；PUCA等能量约束仅在后处理阶段引入，未在训练过程中显式约束。

---

## 280. Attention Dynamics and Context Spectroscopy Theory for Dataset Characterization with Specialized LLM Probes

**arXiv ID:** 2612.11863 | [PDF](https://arxiv.org/pdf/2612.11863v1)

**作者:** Fu Li `[一作]` `[通讯]` (Oracle), Fu Li (Oracle)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Text` `Multimodality`

构建了一种 Attention Dynamics and Context Spectroscopy (ADCS) 框架，将 LLM 的注意力轨迹映射到连续频域谱，以量化上下文信息的动态演化。 创新点在于把注意力轨迹转化为相位响应线形，并通过多探针频谱度量实现上下文计数与统计分离的可视化，能够区分文本、视觉和统计维度的特征。 采用相位累积、傅里叶变换、Bhattacharyya 亲和度、Hellinger 距离等频域分析技术，并结合冻结的统计与神经探针（Bayesian、Pythia、SmolLM2、SmolVLM）。 使用受控的 FactStat 测试集及构造的文本‑图像组合，共 41 条控制条件，覆盖 1,248 条记录，涉及 70M、360M、500M 等规模的预训练模型。 通过同一数据集在四个探针上的谱距和相似度进行配对检验，结果显示不同探针捕捉到的结构差异明显，且相较传统单维计数或统计量能更细致地区分上下文特征。 局限在于需要手工定义可观测量和频率映射，探针间频率对齐缺失，且实验仅在受控小规模数据集验证，尚未在大规模真实语料上彻底评估。

---

## 281. Contact-Informed Visuomotor Interface: Learning Force-Vision Fusion in Image Space for Contact-Rich Manipulation

**arXiv ID:** 2612.13510 | [PDF](https://arxiv.org/pdf/2612.13510v1)

**作者:** Chenxi Liu `[一作]` (Northwestern Polytechnical University), Chenyu Liu `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Transformer` `Knowledge Distillation` `Contrastive Learning` `Image` `Time Series` `Multimodality`

本文提出了一种将外部关节扭矩信息编码到 RGB 图像中的接触信息视觉接口（CIVI），并通过教师-学生蒸馏学习到的映射，可在不改动下游策略网络的前置视觉编码器的前提下，为多种视觉驱动策略提供接触感知。 创新点在于：①使用动作监督的教师策略在视觉空间中融合扭矩历史，捕获接触相关的视觉特征；②通过响应对齐与绝对上下文损失，将教师对扭矩变化的特征响应“蒸馏”为学生渲染器的图像残差；③得到的渲染器被冻结后可在同一任务中被不同策略共享，解决了以往策略专用的扭矩融合问题。 技术方法包括：基于 DINOv3 冻结视觉编码器、残差交叉注意力融合扭矩序列、差分方程式的交互式滤波器生成接触开关、学生渲染器使用图像自注意力+交叉注意力产生残差、对齐教师与学生的完整上下文响应以及辅助绝对上下文损失。训练使用教师-学生蒸馏，推理时使用接触开关激活渲染。 使用的数据集与任务有：LIBERO‑FT（K4、K10）、ForceBench（Weight Sort）用于仿真；真实机器人 xArm 上的三项任务（Wipe Board、Peel Cucumber、Open Switch）用于实机验证；外部扭矩估计采用 NEXT 模型。 实验对比基准为直接使用 RGB 图像的策略与使用 CIVI 渲染后的图像的策略。仿真中，π₀ 从 44.5% 提升至 79.0%，DP（ImageNet/DINO）分别提升 9.5–34.5 百分点；实机中，π₀ 与 DP 的平均成功率分别从 51.7% 提升至 71.7%（+20.0 pp）和 23.3% 提升至 41.7%（+18.3 pp）。 局限性包括：①对扭矩估计和接触开关预测的精度敏感；②渲染器在训练任务之外的迁移性尚未充分验证；③目前只在固定任务/机器人上测试，跨任务、跨机器人的一般化仍待探索；④渲染器冻结后无法在线自适应不同策略的特定需求。

---

## 282. Quantifying Feature Criticality in Decision Trees: Complexity and Algorithms (Extended Version)

**arXiv ID:** 2612.12674 | [PDF](https://arxiv.org/pdf/2612.12674v1)

**作者:** Xuanxiang Huang `[一作]` (Nanyang Technological University), Timothy van Bremen `[通讯]` (Nanyang Technological University)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Computational Efficiency` `Tabular`

本文研究了决策树解释中的两种特征关键性概率（U 和 S），证明其精确计算为 #P 难度，并提出两种基于 CNF 的精确计数方法。 创新点在于首次为决策树阐明关键性概率的复杂度，并设计了两种高效的 CNF 编码（显式树编码 ENC1 与冲突集编码 ENC2），实现了 U 与 S 的精确求解。 使用了模型计数技术：普通模型计数求 U，投影模型计数结合精确 k-约束求 S；同时构造了显式树和冲突集的 CNF 表达式，并利用 PySAT、GANAK 进行计数。 实验采用了 PMLB 公开数据集中的 12 个非图像表格分类任务（特征数 30–200），在 sklearn 训练的决策树上测试最多 30 个样本、每个样本 15 个特征的 U 与 S。 与两种编码的比较显示：对 U，ENC2 在 4197 次查询中更快；对 S，ENC2 在 3808 次查询中更快且时间外包更少（ENC2 716 次，ENC1 1486 次），表明 ENC2 在大多数情形下性能更优。 主要局限在于 S 的计算受投影模型计数和精确卡诺约束导致的辅助变量/子句开销影响，导致规模扩大时仍难以高效求解；未来工作需改进卡诺约束编码或投影计数方法。

---

## 283. SWORD: Word-Level Fusion of Enhancement Variants for Noise-Robust Semantic Speech Transmission

**arXiv ID:** 2612.11801 | [PDF](https://arxiv.org/pdf/2612.11801v1)

**作者:** Omer Guz `[一作]` (Ben Gurion University Negev), Michael Fire `[通讯]` (Ben Gurion University Negev)

**关键词:** `Sound` `Recognition` `Transformer` `Audio`

SWORD是一种语义语音发送器，它通过生成多种增强版本并使用一个学习得到的词级选择器来确定最终的转录文本； 创新点在于将多种增强版本的转录结果按词级别对齐，并用学习的决策模型（而非简单投票）在每个冲突槽中挑选最合适的词，同时利用音频对单词的支持度信息； 主要技术包括 Whisper ASR、TF‑GridNet 与 MTL‑Mimic 语音增强器、观察添加（observation adding）混合、ROVER 风格的混淆网络、LambdaMART 决策树排序器、以及对比实验中使用的基准编解码器（Opus、EnCodec）和其它组合方法（Conf‑OA、iROVER、N‑best 重新排序）; 实验数据集为 LibriSpeech（test‑clean 与 test‑other）以及 MUSAN（白噪声和单一说话人干扰），并在公开的 noisy LibriSpeech benchmark 上评估七种真实噪声； 与基线的对比显示：SWORD 在所有噪声级别下显著降低 WER（尤其是严重噪声），在与 Greedy、Beam、Conf‑OA、ROVER、iROVER 等方法相比均表现更好，同时保持文本传输的低 payload；但在无噪声条件下差距不大，且在外部噪声集上与 ROVER 的优势有限； 局限性包括：仅在英文朗读语料上评估；使用单一 Whisper 家族模型；需要数千条已标注的训练录音来拟合选择器；未进行听力评测；噪声类型有限，未覆盖真实语音交互场景；处理时间较慢，需在可接受延迟的场景中使用。

---

## 284. When Does Evaluation-Policy Self-Rewriting Pay Off? Scheduling Dominance, Structural-Prior Erosion, and Guarded Code Adaptation

**arXiv ID:** 2612.13251 | [PDF](https://arxiv.org/pdf/2612.13251v1)

**作者:** Hanrui Wang `[一作]` `[通讯]` (Chinese Academy of Sciences), Hanrui Wang (Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Tabular` `Physics Related` `Finance Related`

本文研究在有限预算下，语言模型自我重写评估策略能否提升搜索鲁棒性。 创新点在于绘制了评估策略自我重写的双侧相位图，识别出结构化调度、结构优先损耗、主机安全掩码以及多轮摊销等关键条件，并证明在特定条件下守护型代码钩子可显著超越传统确定性调度。 技术包括：三阶段短名单确认调度、基于AST的自由式Python代码合成、主机侧完整性掩码L(s)保证预算完整性、以及多轮写作摊销模型。 使用的数据集为两大物理领域：二维扩散反演 PDE（7056次独立求解）和加利福尼亚住房房价表格数据（20,640行、4个分布漂移子域）。 与确定性M_2、无写作、以及手工在线分配基线对比，结构化调度在所有情形下提升≈12–29个百分点；在满足“紧子覆盖、正交漂移、多轮摊销”三条件时，守护代码钩子在T=3阶段分别比冻结调度提升≈65–71个百分点、比标量重写提升≈52–67个百分点、比自由式代码提升≈29–31个百分点。 局限性包括：仅评估短周期（T≤3）自我重写，未验证多代开源代码演化；在非PDE物理域的正交漂移验证尚不足；实验受限于特定LLM实现与硬件；部分实验涉及LLM传输降级。

---

## 285. ForeAct: Training Autoregressive LLM Agents to Look Ahead, Not by Searching

**arXiv ID:** 2612.12987 | [PDF](https://arxiv.org/pdf/2612.12987v1)

**作者:** Taoran Fu `[一作]` (Xi'an Jiaotong-Liverpool University), Shugong Xu `[通讯]` (Xi'an Jiaotong-Liverpool University)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential`

通过在训练阶段给自回归 LLM 代理在动作边界状态上加入多时延的动作草图预测与计划一致性正则化，从而让代理在推理时不需要额外搜索即可内在编码未来可行性，并在部署时移除预测头保留单通道推理。 创新点在于首次将联合未来预测引入动作级别训练，利用教师连续体生成多分支的动作草图分布，并通过分支加权的一致性正则化，使代理在不改变推理结构的前提下显著延长可观察到的 look‑ahead 并显著减少不可逆错误。 采用轻量级预测头、潜在未来动作预测（Latent Future-Action Prediction）、计划一致性正则化（Plan-Consistency Regularization）、基于分支熵的加权、课程化门控、交叉熵与成功损失相结合的训练目标，以及教师连续体采样与多样本多时延目标。 使用的评估数据集包括 τ^2‑Bench 的 Airline 与 Retail、AppWorld、SWE‑bench Verified，以及自建的 PlanDepth 用于测量不同深度的任务。 与基线 -SFT、Token‑control、PreAct、LATS 等方法对比，宏平均成功率提升 8.6 点（相当于 4.3 倍 Token‑control），死端进入率从 9.7% 降至 3.4%，有效 look‑ahead 从约 2 步提升至 6+ 步，且在搜索方法上可进一步提升到 52.6% 的宏平均成功率。 局限性包括：预测视野超限导致首个不可逆动作落在 H 步之外的情况占 42%；执行错误、草图别名（sketch aliasing）和教师连续体不足导致 42% 的失败；方法需在部署前进行教师采样与训练，且仍需配合权限检查或回滚机制来降低不可逆错误。

---

## 286. What Does It Cost to Go Online? Depth-Scale Consistency in Causal 3D Point Tracking

**arXiv ID:** 2612.12897 | [PDF](https://arxiv.org/pdf/2612.12897v1)

**作者:** Leonard Klüpfel `[一作]` (German Aerospace Center), Maximilian Durner `[通讯]` (German Aerospace Center)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Object Tracking` `Pose Estimation` `Simultaneous Localization and Mapping` `Video` `Point Cloud` `Sequential`

提出一种无训练、基于anchor的在线3D点跟踪方法WASO，能够在只使用当前帧及之前帧的条件下，实时纠正深度尺度漂移并完成点的3D跟踪。 创新点在于：① 通过构建稀疏anchor点地图并使用PnP+RANSAC实时估计每帧尺度，形成无监督的尺度对齐；② 将此尺度校正与任何2D跟踪器和单帧/流式深度模型结合，显著提升在线3D跟踪性能；③ 证明该方法在不需要未来帧的情况下即可逼近甚至超越传统离线3D跟踪器；④ 将同一框架扩展到视频深度一致性和相机位姿估计。 核心技术包括：单帧/流式单目深度预测、Causal 2D点跟踪器（如TAPNext++、Track-On-R）、anchor网格构建、PnP+RANSAC姿态估计、尺度校正的中位数对数比、深度二阶差分过滤、以及基于anchor的动态点剔除。 主要使用数据集：TAPVid-3D（minival及full）、Aria Digital Twin（ADT）、DriveTrack、Panoptic Studio（PStudio），以及用于验证视频深度一致性和相机位姿的Sintel、KITTI、Bonn、TUM Dynamics。 与现有方法的对比：在TAPVid-3D标准和在线协议下，WASO+MoGe-3+TAPNext++/Track-On-R在AJ和APD指标上取得与最佳离线方法相当甚至更优的结果；在离线对比中，WASO提升约6 AJ点；在视频深度任务中，WASO在多数数据集上均提升Abs Rel和δ<1.25；在相机位姿任务中，WASO使单帧深度模型的ATE/RPE接近专用SLAM模型。 局限性包括：① 对大规模动态前景（如多人运动）或前向移动场景（如KITTI）敏感，因anchor点在动态区域难以收敛；② 需要足够稠密且稳定的anchor网格，过密会降低帧率，过稀导致尺度估计不稳定；③ 深度过滤基于二阶差分可能误判真实深度突变为遮挡，影响遮挡判断。

---

## 287. Visuo-Functional Semantic Anchors for Cross-Category Grasp Region Transfer between Construction Hand Tools

**arXiv ID:** 2612.12425 | [PDF](https://arxiv.org/pdf/2612.12425v1)

**作者:** Yifan Wang `[一作]` (University of Sydney), Xiaoshan Zhou `[通讯]` (University of Sydney)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Multimodality`

提出了训练自由的可视-功能语义锚点（VF‑Anchors），通过把视觉特征与功能语义描述融合，实现跨类别工具把握区域的无人工标注转移。 在传统视觉几何对应的基础上加入由视觉‑语言模型预测的功能语义信息，解决手柄与工作部件匹配逆转问题，显著提升对应精度。 利用 SigLIP2 视觉特征、Qwen3‑VL‑4B 视觉‑语言模型、SemAnCorr 流程、功能映射与 ZoomOut 优化，以及基于 Laplace‑Beltrami 的功能映射。 使用两套工具数据集：5 类建筑手工具（锤子、钳子、螺丝刀、抹子、扳手）与 5 类家电/电动工具（壶、杯子、喷雾罐、电钻、手锯），共 392 对。 与 FM‑WKS、SemAnCorr、SemAnCorr+GREAT、Oracle anchors 等基线对比，VF‑Anchors 在手工具跨类别准确率从 0.504 提升至 0.599，异构工具从 0.374 提升至 0.509；在机器人抓取实验中，VF‑Anchors 成功率 12/12，而 SemAnCorr 仅 3/12。 对一对多或一对无对应的功能部件的处理不足；功能语义在某些工具（壶、杯子）上效果不佳；仍需考虑质量中心以确定稳定抓取点。

---

## 288. GG4D: Geometry-Guided Dynamic Novel-View Synthesis

**arXiv ID:** 2612.12890 | [PDF](https://arxiv.org/pdf/2612.12890v1)

**作者:** Daeyeon Kim `[一作]` (POSTECH), Sunghyun Cho `[通讯]` (POSTECH)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Convolutional Neural Network` `Neural Radiance Field` `Image` `Video` `Point Cloud` `Benchmark`

提出一种无优化的动态新视角合成框架，将4D点云与隐式渲染结合； 创新点在于利用语义一致性聚类实现高效动态分割，并通过Large Chunk Attentive Test‑Time Training（LaCAT）在构建场景记忆时实现跨视角注意力； 核心技术包括基于VGGT‑Ω的深度与相机参数推断、聚类+MLP动态预测、U‑Net细化、4D点云投影以及LaCAT注意力加速的场景记忆构建； 在DyCheck、NVIDIA、Neural3D和REON四个单目/多视角基准上进行评估； 相较于现有Feedforward和优化方法，本方法在所有基准上实现了最高的PSNR/SSIM/LPIPS，并在多视角一致性指标MEt3R上显著优于对手； 局限性包括对几何基础模型的依赖，且在未见区域仍会出现模糊伪影。

---

## 289. Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning

**arXiv ID:** 2612.12774 | [PDF](https://arxiv.org/pdf/2612.12774v1)

**作者:** Nico Bohlinger `[一作]` (Technical University of Darmstadt), Carmelo Sferrazza `[通讯]` (Amazon Frontier AI and Robotics)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Reinforcement Learning` `Image` `Video` `Time Series` `Sequential`

构建了一个长时序视觉记忆架构，训练端到端的全身控制策略，能够在真实和仿真中处理步行、携带箱子和姿态跟踪等任务。 创新点在于基于Transformer-XL的记忆管理，通过注意力得分动态选择长期记忆条目并标记机器人姿态，配合学习的里程计网络和辅助头以提升记忆表征；实现了可延伸至数分钟的视觉记忆。 使用Transformer-XL、注意力门控记忆、GRU学习里程计、辅助任务（高度、速度、姿态等）、PPO、对称价值网络、仿真加速（JAX+mjx）等技术。 数据集：仿真环境（步行石板、箱子、运动跟踪链）以及真实Unitree G1机器人；运动跟踪使用BONES-SEED人类动作链。 与GRU、教师-学生、深度堆叠窗口、传统Transformer-XL等基线对比，在步行、携箱、跟踪任务中取得与有特权oracle相当或更优的成功率，记忆容量达18-20块石板，漂移仅22 cm/10 min，超越基线多倍。 局限性：仅在静态场景下验证，难以处理动态物体；对极长时序的记忆仍受限于记忆条目数；里程计误差随时间累积；需要大量GPU训练资源。

---

## 290. A Fix Is a Specification: Synthesizing Vulnerability Detection Rules with Provable Alert Bounds

**arXiv ID:** 2612.12464 | [PDF](https://arxiv.org/pdf/2612.12464v1)

**作者:** Ruitao Feng `[一作]` (Southern Cross University), Yang Liu `[通讯]` (Nanyang Technological University)

**关键词:** `Software Engineering` `Anomaly Detection` `Safty and Privacy` `Large Language Model` `Text` `Benchmark`

通过单个漏洞修复及其所在项目构建接受测试，自动从修复中合成可验证的静态分析规则，并给出未见代码上的警报上限； 提出将修复视为规则验证器的“接受测试”方法，设计单调的四级抽象规则语言，能够枚举最优规则并提供可证明的警报界限； 利用四级抽象级别的规则语言、规则枚举与优化、基于规则的静态分析器（Semgrep/Coccinelle）、蒙特卡洛文件分割、以及 LLM 生成规则与验证； 使用 426 条真实 C 语言漏洞修复（16 项目）作为基准，另外 406 条 C++ 修复与 154 条后续 C 修复做保留测试，以及对 14,795 个热门 GitHub C/C++ 仓库的扫描； 与哈希、近似克隆、ReDeBug、Vuddy 等基线对比，接受测试方法在 C 项目上召回 0.731，未见代码警报平均 3.3/固定 4，近似克隆+规则可达 0.82；在 C++ 与后续 C 上分别取得 0.77 与 0.75 的召回；LLM 生成的规则在验证后召回 0.80，但警报更少；且给出严格概率的未见代码警报上限； 规则仅基于函数内部语法，无法捕获数据流、生命周期等缺陷；对极度变形的兄弟函数仍存在漏检；证书假设文件独立，可能过于乐观；依赖项目拆分和背景语料，导致部分评估结果不稳定。

---

## 291. Scene-Level Conformal Guarantees for Bird's-Eye-View Object Detection with Per-Axis Uncertainty Scales

**arXiv ID:** 2612.12332 | [PDF](https://arxiv.org/pdf/2612.12332v1)

**作者:** Mehak Saleem `[一作]` (University of California, Riverside), Eunjeong Hyeon `[通讯]` (University of California, Riverside)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Object Detection` `Video`

本文提出一种后处理的场景级合成预测校准方法，给定新驾驶场景中已检测到的目标提供完整的鸟瞰视图边界框覆盖概率保证。 创新点在于将覆盖保证从单个目标提升到整个场景，并使用自适应纵向/横向不确定性尺度来降低过度保守性，同时保持场景级覆盖保证。 技术包括合成预测（Conformal Prediction）、多轴不确定性量化的量化回归器、场景级非合格分数聚合以及场景级分割合成校准。 在nuScenes和Waymo这两个大规模驾驶数据集上进行验证。 与对象级校准和层次合成校准等基线相比，本文方法在场景成功率（SSR）上提升15.6–34.8个百分点，自适应尺度可将中位面积比降低18.8–44%。 局限在于仍难以覆盖靠近停放车辆等极端情况，并且在不同场景分布偏移时需进一步验证稳健性。

---

## 292. Route Choice as Generative Modeling: On the Equivalence and Generalization of Logit Route Choice via Generative Flow Networks

**arXiv ID:** 2612.12346 | [PDF](https://arxiv.org/pdf/2612.12346v1)

**作者:** Seongjin Choi `[一作]` `[通讯]` (University of Minnesota), Seongjin Choi (University of Minnesota)

**关键词:** `Machine Learning` `Optimization` `Flow-based Model` `Reinforcement Learning` `Graph`

本文证明生成流网络（GFlowNet）能够精确复现logit路线选择分布，并将其扩展到非加性成本、上下文条件下的路线生成与分配； 创新点在于建立GFlowNet、最大熵强化学习与递归Logit三者的等价关系，提出GFlowNet作为通用路线生成与分配框架，可支持非加性奖励与多上下文的自适应学习； 主要技术包括生成流网络（Trajectory Balance、Detailed Balance、Flow Matching训练目标）、最大熵强化学习、递归Logit、逆强化学习与基于MLP的前馈策略； 使用的数据集包括Braess网络、从3×3到25×25的网格DAG、以及带BPR成本的Sioux Falls交通网络，并在合成非加性成本实验中进行验证； 与传统Dial's STOCH、Recursive Logit、Soft Value Iteration、Path-Size Logit、混合Logit等方法在已知或估计成本下进行KL距离比较，GFlowNet在数千步内收敛至数值底限，计算成本与传统方法相当或更低；在大规模网格上训练时间保持在分钟级； 限制在于仅在无拥堵、单向无环网络下评估；极高θ或动态拥堵场景下收敛困难；需要手工设计状态扩展以处理非加性奖励，且神经网络训练不保证全局收敛。

---

## 293. dLLMSlice: Elastic SM Partitioning and Layer-Preemptible Refresh for Diffusion LLM Serving

**arXiv ID:** 2612.13541 | [PDF](https://arxiv.org/pdf/2612.13541v1)

**作者:** Mona Moghadampanah `[一作]` (Virginia Tech), Dimitrios S. Nikolopoulos `[通讯]` (Virginia Tech)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Diffusion model` `Text` `Sequential`

设计并实现了 dLLMSlice，一套针对缓存式扩散大语言模型（dLLM）推理的服务器，支持弹性 SM 分区、层级刷新（LayerRefresh）和工作感知调度，显著缓解 Refresh 与 Reuse 之间的竞争。 创新点在于：①将 Transformer 层边界作为可抢占点，实现层级刷新；②在同一 GPU 上弹性分配 SM，允许 Refresh 与 Reuse 在不同 SM 集上并行；③基于剩余工作量的调度与等待时间提升，兼顾吞吐与尾部延迟。 使用了 CUDA Green Context 进行 SM 分区、分层执行 Refresh、基于离线性能曲线的 SM 份额预选、工作感知优先级调度与等待时间提升、以及对 KV‑cache 的细粒度管理。 评估数据集包括 LLaDA‑8B‑Instruct、Dream‑7B 两大模型，以及 Azure、LongBench QA 与 arXiv 三个长文本生成工作负载。 通过与 Sangam、Sangam‑WA、Fast‑dLLM、dLLM‑Serve 等现有系统对比，使用 80% SLO 达成率、良率与 99 % 分位延迟等指标；在 NVIDIA A100 上 dLLMSlice 在容量上提升 7–30%，良率提升 15–45%，在 L40S 上容量提升 5–30%，良率提升 10–39%。 局限性：仅适用于单 GPU、依赖 NVIDIA CUDA Green Context；层级刷新与 SM 分区需要离线校准，难以直接扩展至多 GPU 或张量并行环境；对突发请求或极端尾部延迟需求的适应仍有限。

---

## 294. Depth Is Not Enough: Compositional Generalization in Looped Transformers

**arXiv ID:** 2612.12889 | [PDF](https://arxiv.org/pdf/2612.12889v1)

**作者:** Quentin Guilhot `[一作]` (University of Oxford), Xiaowen Dong `[通讯]` (University of Oxford)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Transformer` `Chain-of-Thought` `Text` `Benchmark`

本文提出了一个框架，用于将合成推理中的失败原因归因为语法推断（operand inference）与语法执行（syntax execution）两部分，并构造了一条由前缀扫描到后缀算术树的任务阶梯，随后在该阶梯上系统评估循环 Transformer 的泛化能力。 创新点在于①用可解释的 DAG 绑定规则和已知依赖的合成任务构造可观测的“语法推断”环节；②通过在测试时注入 operand mask、top‑k 关注限制等干预手段，将模型失败拆分为“定位错误”和“计算错误”两类；③揭示了循环 Transformer 仅在 operands 位于固定偏移时才能泛化，而不是单纯靠额外循环深度。 技术手段包括循环 Transformer（Fixed‑Point Reasoner）、RoPE 与局部因果卷积两种位置编码、operand mask oracle、top‑k attention 控制、迭代深度调节、以及基于注意力权重与线性探针的错误分解分析。 使用了多组合成数据集：A（前缀 XOR）、B1（有序扫描）、B2（带 decoy 的有序扫描）、C（后缀算术树，包含 ragged、left/right caterpillar、complete 等子族），所有任务均基于有限值域并手工定义 DAG 绑定规则。 比较方法为：在训练深度范围内评估基线、卷积、oracle、链式思维（CoT）与 Huginn 等模型；在训练外层深度评估各模型准确率。结果显示：oracle 近乎完美；基线在训练范围内表现良好，但在超出范围时准确率骤降；添加 operand mask 或进一步微调可显著恢复准确率；仅增加循环迭代次数无法弥补缺失的 operand 访问。 局限性包括：任务仅为合成、有限域；模型规模相对较小；mask 注入会改变循环动态并降低训练内分布性能；错误分解依赖线性探针且未覆盖所有可能的误差；未在真实程序或工具调用等实际任务上验证该框架。

---

## 295. FalOTS: Orthogonal Target-Aware SAM for Federated Active Learning Under Global Class Imbalance

**arXiv ID:** 2612.12503 | [PDF](https://arxiv.org/pdf/2612.12503v1)

**作者:** Dinh Phu Tran `[一作]` (KAIST), Daeyoung Kim `[通讯]` (KAIST)

**关键词:** `Machine Learning` `Federated Learning` `Classification` `Optimization` `Image` `Text`

在联邦主动学习（FAL）框架下，针对全局类别不平衡导致的标签比例与评估目标分布不匹配问题，提出了目标感知SAM（FalOTS）优化器； 创新点在于：①仅保留SAM经验梯度分量，另加入与经验梯度正交、针对目标分布的修正方向；②通过全局标签统计广播权重，保持主动学习采样规则不变；③理论证明在一步更新中能降低目标风险，并给出充分条件； 使用的技术包括：SAM（Sharpness-Aware Minimization）、经验梯度正交投影、类别权重重标、Federated Averaging、梯度裁剪/归一化； 实验使用的公开数据集有：FMNIST、CIFAR‑10/100、Tiny ImageNet、OctMNIST、DermaMNIST、AGNews、DBpedia‑14； 与SGD、SAM、FedSAM、FedLESAM、FedGMT等基线以及多种主动学习采样策略对比，FalOTS在所有八个基准上均实现了显著提升（在极端类别不平衡 γ=20 时，CIFAR‑100提升约2–3%），且在通信成本与计算开销上表现均衡； 局限性包括：①仍需在每个采样阶段发送类别直方图，增加少量通信负担；②在极小样本或完全缺失某类的情况下目标梯度估计可能不准确；③对超参数（ρ、η）敏感，需要经验调优。

---

## 296. A False Sense of Security: How FLAME Collapses into a Biased Update-Norm Filter

**arXiv ID:** 2612.12487 | [PDF](https://arxiv.org/pdf/2612.12487v1)

**作者:** Chuyang Sun `[一作]` (Zhejiang University of Technology), Hongbing Cheng `[通讯]` (Zhejiang University of Technology)

**关键词:** `Cryptography and Security` `Federated Learning` `Safty and Privacy` `Adversarial Attack` `Convolutional Neural Network` `Image`

本文通过几何分析与实验审计揭示 FLAME 在绝对权重余弦聚类中实际上只做了更新范数的截断，导致对大范数诚实客户端排斥、低范数攻击逃逸以及安全幻觉。 创新点在于证明 FLAME 的聚类本质等价于范数筛选、提出四点审计协议并在四种主流实现、不同数据、模型与规模下验证该缺陷。 使用 HDBSCAN 余弦距离聚类、FedAvg 聚合、回归、可视化、因果实验以及对比实验等技术。 实验数据集涵盖 CIFAR-10、FMNIST、CIFAR-100、VGG-11 等标准图像分类任务。 对比方法包括无防御、FLAME、改进聚类（相对更新余弦）、以及其他近期 FL 防御；结果显示 FLAME 在多场景下仍达不到 10% 以下的后门成功率，且对诚实客户端公平性造成 5–15% 的准确率损失。 局限性在于仅针对全模型权重聚类的实现，未能在早期或非IID场景下完全恢复后门抑制；相对更新余弦聚类虽消除范数偏差，却在多样化攻击下仍保持高 ASR。

---

## 297. The AI Sedition Acts: Sabotage-by-Omission in LLM Briefing Pipelines

**arXiv ID:** 2612.13127 | [PDF](https://arxiv.org/pdf/2612.13127v1)

**作者:** Advik Talasila `[一作]` (Algoverse AI Research), Glenn Matlin `[通讯]` (Algoverse AI Research)

**关键词:** `Artificial Intelligence`

无法获取论文具体内容，无法判断研究所做的工作 无法确定创新点 无法确定使用的技术 无法确定使用的数据集 无法比较方法或评估性能 限制：缺乏足够信息来进行准确总结

---

## 298. Hard Resets Compose: Exact Time-Parallel Spiking Neurons via Piecewise-Affine Map Scans

**arXiv ID:** 2612.11799 | [PDF](https://arxiv.org/pdf/2612.11799v1)

**作者:** Dekun Yang `[一作]` `[通讯]`, Dekun Yang

**关键词:** `Neural and Evolutionary Computing` `Computational Efficiency` `Spiking Neural Network` `Time Series` `Biomedical Data`

提出了一个基于离散时间LIF神经元的关联扫描（associative scan）方法，实现了对硬重置（hard reset）神经元的完全并行前向和反向传播，且不需要迭代或逼近。 核心创新在于证明硬重置的L步段映射是分段仿射函数，且可用有限（最多L+1）块表示，且该映射族在组合下保持封闭，可在线性时间内合并，突破了传统认为硬重置无法并行的限制；同时对软重置、比例/阶梯重置等不同重置方式给出复杂度上限并证明其必要性。 使用分段仿射映射的线性组合、两级GPU扫描、修复（repair）步骤保证浮点位误差，配合前向/后向的关联扫描实现；实现了批量化与单个神经元高效训练，支持自适应阈值（ALIF）等扩展。 在合成随机输入（正态、均匀、拉普拉斯等）、以及真实生物数据（Allen Cell Types数据库中小鼠视觉皮层的噪声电流记录）上进行了验证；对多达数百万步的单细胞记录进行了拟合。 与现有多种并行SNN方法（PSN、Bullet Trains、Tachyon、FPT等）以及精确的串行GPU/CPU内核进行对比。扫描方法在单细胞、长序列场景下相对串行核可提升1–2×（甚至超过10×），在小批量/宽度下显著加速；在大批量/宽度下则回到串行速度，自动调度可隐藏这一交叉点。 限制主要包括：仅适用于前馈层（需要完整的输入序列）；在β→1且漂移接近零时可达窗口增大导致映射尺寸爆炸；软重置映射尺寸过大，迭代修复次数增多；自适应阈值需预估入口状态；浮点与硬件固定点之间仍需额外修复；在大批量/宽度时比串行核慢。

---

## 299. Rethinking Masking Policies for Federated Masked Image Modeling under Data Heterogeneity

**arXiv ID:** 2612.12804 | [PDF](https://arxiv.org/pdf/2612.12804v1)

**作者:** Xuanyu Chen `[一作]` (University of Sydney), Dong Yuan `[通讯]` (University of Sydney)

**关键词:** `Computer Vision and Pattern Recognition` `Federated Learning` `Representation Learning` `Transformer` `Auto Encoder` `Image`

提出 FedProtoMask 插件，在联邦 MIM 中通过原型引导掩码（PGM）和自适应重建权重（ARW）改进表示学习。 创新点在于证明掩码偏差决定鲁棒性，并设计偏差感知的 Guided Masking 与可插拔的 PGM+ARW 机制。 采用原型聚类、注意力权重、FedAvg 联邦框架及多种 MIM 模型（MAE、SimMIM、MaskFeat 等）。 使用 Mini‑ImageNet 进行联邦预训练，随后在 CIFAR‑10、CIFAR‑100 与 ImageNet 上微调评估。 与多种基线（FedU、FedEMA、Orchestra 等）在非 IID 分布下比较，FedProtoMask 在三大数据集上均获得最高或接近最高 Top‑1 准确率。 局限在于对原型数量、掩码比例等超参数敏感，且在大规模客户端环境下通信与计算成本仍待进一步降低。

---

## 300. RAEM: Retrieval-Aware Episodic Memory with Hindsight Credit Assignment for Long-Horizon Robotic Manipulation

**arXiv ID:** 2612.12668 | [PDF](https://arxiv.org/pdf/2612.12668v1)

**作者:** Deshu Chen `[一作]` (Fudan University), Yuan Qi `[通讯]` (Fudan University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `Retrieval-Augmented Generation` `Image` `Video` `Text` `Multimodality` `Benchmark`

设计并实现了一种基于语义索引的关键帧记忆框架 RAEM，并在层次化视觉–语言–动作（VLA）策略中通过强化学习学习写入与释放操作，利用跨段回溯奖励将后续检索收益归因于先前写入的关键帧。 创新点：
1) 用语义聚类而非仅时间窗口对视觉关键帧进行索引与检索，形成固定容量、可扩展的记忆库；
2) 将写入/释放决策作为高层策略的离散动作，通过存储成本和跨段回溯奖励共同训练，实现自适应的长期记忆管理。 技术与方法：
- 采用 Qwen3‑VL 作为视觉语言模型，并冻结其嵌入做索引；
- 高层策略使用 PPO + LoRA 进行微调；
- 结合 Hindsight Credit Assignment 与持续的存储成本，构造跨段记忆奖励；
- 语义索引聚类、检索与容量约束实现高效检索。 使用数据集：
- RoboMemArena（含转移、遮挡、计数、序列等 26 个任务）；
- RoboMME（16 个任务，包含计数、永存、参考、模仿等）；
- RoboCerebra（用于跨 Benchmark 转移评估）。 与基线比较：
- 在 RoboMemArena 上，RAEM 的 TSR 达到 50.0% / CSR 63.1%，相比无记忆层次化基线提升 13.1% / 8.1%；
- 在 RoboMME 上，平均成功率由 34.56%（SimpleSG）/53.81%（GroundedSG）提升到 41.63% / 60.00%；
- 在 RoboCerebra 上，平均成功率从 16.55% 提升到 25.43%。总体性能显著优于 MemER、PrediMem 及其他记忆相关基线。 局限性：
- 语言子目标难以表达细粒度运动信息，导致模仿任务性能受限；
- 主要在模拟环境评估，缺乏真实机器人实验验证；
- 对关键帧标签噪声、视觉遮挡及低质量图像的鲁棒性尚未充分测试。

---

## 301. PreFlight: Agent Review and Inference-Time Guidance for Frozen Vision-Language-Action Policies

**arXiv ID:** 2612.12919 | [PDF](https://arxiv.org/pdf/2612.12919v1)

**作者:** Dongting Li `[一作]` (Meituan), Yuchen Xie `[通讯]` (Meituan)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Diffusion model` `Flow-based Model` `Multimodality` `Point Cloud` `Benchmark`

本研究提出了一种训练无关的接口，通过工具驱动的空间推理来引导冻结的视觉‑语言‑动作（VLA）策略，实现对机器人运动的可控调度。 创新点在于引入了阶段限定的空间参考与策略专属适配器，将高层空间意图转换为低层控制命令，并通过可审计的执行轨迹揭示推理过程。 采用的技术包括可视化推理模块、结构化空间引用、成本引导或 waypoint 条件化、冻结的扩散/流式 VLA 采样，以及基于深度相机的 3D 位置投影。 使用了三大公开机器人仿真基准：RoboTwin、RoboDojo 与 RoboCasa365，分别覆盖末端执行器与关节空间控制。 与官方基准和同版本冻结策略的单轮对比实验中，分别取得了 94.4%/52.4%/75.0% 的成功率，并在对比中显现出与原生策略相似的随机波动、但在精度关键任务上取得明显优势。 局限性包括仅在三种任务分配下验证，配对对比样本有限；依赖手工的阶段门控与离线视觉评估；未提供在线成功验证或多阶段动态引导，导致在旋转、接触与布局变异任务上仍有剩余失败空间。

---

## 302. Interruption Is Negative Help: A Saved-Effort Currency for Proactive Personalized Assistance

**arXiv ID:** 2612.12824 | [PDF](https://arxiv.org/pdf/2612.12824v1)

**作者:** Yixin Su `[一作]` (Huazhong University of Science and Technology), Rui Zhang `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Machine Learning` `Optimization` `Time Series` `Sequential` `Tabular`

提出基于已知用户行为日志的主动助手决策框架SAVE，学习“保存努力”货币并动态决定预执行步骤。 创新在于将帮助与中断统一为“保存努力”单一度量，并通过离线日志直接学习前瞻执行阈值，无需模拟器或在线试验。 使用概率预测、灾难率(hazard)建模、阈值决策、对数损失学习以及基于置信度的训练自由实例。 在三大真实数据集上验证：FingerTip（移动GUI）、CASAS（智能家居日常）、AndroidControl（桌面/移动应用）。 与传统always-act、固定步长、置信门、直接奖励回归等基线比较，SAVE-H在所有数据集上平均每100个决策点提升13.6步以上，且覆盖率与基线相近。 局限包括假设正确提交不改变后续用户路径、未验证与用户真实交互的实时效果、对undo成本的固定设定等。

---

## 303. A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning

**arXiv ID:** 2612.11873 | [PDF](https://arxiv.org/pdf/2612.11873v1)

**作者:** Adrian Mircea Nenu `[一作]` (University of Manchester), Mingfei Sun `[通讯]` (University of Manchester)

**关键词:** `Machine Learning` `Reinforcement Learning` `Optimization` `Large Language Model` `Text` `Sequential` `Review/Survey Paper`

本文综述了基于期望最大化（EM）框架的策略优化方法，统一了从控制、离线 RL、语言模型对齐到生成式策略的多种算法，并提供了代码实现与实验评测 创新点在于提出“EM‑PO”统一框架，将所有方法拆分为五大类（E‑step、M‑step、两者变更、非加权 M‑step、零温度 EM 等），并通过该视角系统化讨论方法的理论保证、实现细节与实践效果 主要技术包括：EM 与变分推断、优势加权重排、温度自适应、信任区域约束、经验回放与目标网络、分布式抽样、可解释奖励判别器、生成模型的分布匹配等；论文同时梳理了不同目标函数的 KL、f‑divergence 与梯度投影实现 实验使用的 RL 基准包括 OpenAI Gym 连续控制任务（HalfCheetah、Walker2d、Humanoid），离线数据集与 RLHF 参考模型，语言模型对齐任务等，论文在此基础上对若干 EM‑PO 子类进行可复现的对比实验 对比方法包括 PPO、TRPO、SAC、MPO、V‑MPO、IQL 等主流算法；实验结果显示 EM‑PO 相关变体在 HalfCheetah 与 Humanoid 上的样本效率和最终奖励可优于 PPO，且在离线 RL 任务上也展现出更稳健的提升；论文进一步对温度、KL 预算、优势标准化等实现细节进行 ablation，揭示关键超参的影响 局限性包括：1）EM 视角下的理论保证往往依赖于理想化假设（如固定优势信号、完整样本覆盖）；2）方法对 critic 误差、支持覆盖与梯度方差敏感；3）对复杂动作空间与大模型的收敛性缺乏严格证明；4）论文仅评测部分方法，无法覆盖所有 EM‑PO 变体的全部细节，且实验规模相对有限

---

## 304. Hidden evaluation choices in high-resolution anomaly localization

**arXiv ID:** 2612.13523 | [PDF](https://arxiv.org/pdf/2612.13523v1)

**作者:** Tinon Turja Majumder `[一作]` (United International University), Mohammad Nurul Huda `[通讯]` (United International University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Convolutional Neural Network` `Transformer` `Contrastive Learning` `Image`

研究了纺织品缺陷检测中裁剪、分块与内存银行配置对定位精度的影响，并提出了基于标签的覆盖审核、分块规则及报告清单； 创新点在于量化裁剪与分块对像素AP的具体损失、揭示内存银行布局不匹配可导致约0.2 AP差异、并给出实用的检查规则与可重复的评估流程； 使用了无监督异常检测器（PatchCore风格、共享高斯、DINOv2 token kNN）结合CNN与Transformer特征，对全帧与分块推理进行对比，并评估内存银行构建策略； 主要使用了RAW‑FABRID（7卷）、AITEX、TSFabrics、VisA及OLP（21纺织品类别）等高分辨率缺陷检测数据集； 通过对比全帧与256/512像素分块、恢复缺失裁剪、不同内存银行布局的像素AP，发现分块通常降低AP 0.01–0.02，缺失覆盖导致0.02–0.03 AP损失，银行布局不匹配可产生约0.2 AP差异；CNN检测器无优势，Transformer检测器分块优势随银行匹配消失； 局限包括仅在单一纺织品和单一采集设置下验证、清洁样本有限、未覆盖所有异常检测器、后验相关性分析、硬件与时间测量受限等。

---

## 305. UniEM: A unified framework for scalable quantitative analysis of electron microscopy images

**arXiv ID:** 2612.12645 | [PDF](https://arxiv.org/pdf/2612.12645v1)

**作者:** Yiming Li `[一作]` (DP Technology), Yanhui Hong `[通讯]` (DP Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Flow-based Model` `Mixture of Experts` `Image` `Biomedical Data`

构建统一框架UniEM，整合10k实例标注的真实电子显微镜图像、可控扩散生成器EMGen以及基于流的通用实例分割模型EMSeg，形成从数据采集、合成监督到可迁移实例分割的完整流水线。 ①将可控多模态扩散网络（EMGen）与流场流形耦合，首次实现图像、实例掩码和流图同步生成；②使用流式实例表示（Cellpose）在稠密多形态微观结构上获得更鲁棒的分割；③在未标注的目标场景中仅通过文本描述实现无注释迁移。 多模态扩散生成（EMGen）与Conditional Multi-modality Normalization；流式实例分割（EMSeg）基于DINOv3 Vision Transformer；LoRA Mixture-of-Experts、CMN、分割一致性和风格相似性过滤；多级数据增强与高分辨率训练策略。 约10,000幅实例标注的SEM/TEM真实图像，1,300幅公开/受限测试集（EM-Common），200,000+条由EMGen生成的结构一致图像–掩码–流对；此外构建EM-Novel、EM-Paper、EM-Special等评测集。 与ControlNet、FLUXControl等mask‑to‑image基线对比，采用FID、分割一致性、风格相似性评估；在EM-Common上，AP_50/70/90分别提升约5–10%；在EM-Novel、EM-Paper中无注释或少样本微调后，AP提升10%+，论文复现率达81%；在EM-Special任务中，均能恢复特征分布与人工标注一致。 仅覆盖SEM/TEM，未验证在原子分辨率、电子衍射或3D断层等其他显微技术；合成数据受真实数据和预训练模型偏倚；过滤过程对分割模型有一定依赖；需专家审阅以确保物理真实性；目前不具备实时不确定性估计与异常检测功能。

---

## 306. Sample&Fuse: Enhancing Feed-Forward 3D Gaussian Splatting Renders with Per-Ray Depth Distributions

**arXiv ID:** 2612.13496 | [PDF](https://arxiv.org/pdf/2612.13496v1)

**作者:** Aaron Olender `[一作]` (Amazon), Eli Alshan `[通讯]` (Amazon)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Gaussian Splatting` `Image`

设计并实现了一种可一次性训练、无须重训练即可应用于多种 feed‑forward 3D Gaussian Splatting(backbones) 的图像增强器，该增强器通过在每条射线上的高斯合成权重分布中取多个深度采样，并学习将这些采样颜色与原始渲染进行凸融合与颜色校正，从而恢复并提升渲染细节。 创新点包括：①利用 3DGS 生成的 compositing‑weight 分布而非单一深度进行多深度重投影；②在单前向推理中使用可学习的凸权重与有界校正实现高效融合；③训练一次后即可在不同 backbone、数据集、视图数甚至更高分辨率上零样本迁移，显著提升 PSNR/LPIPS。 技术栈：Feed‑forward 3D Gaussian Splatting、量化深度分布采样、投影重投影、轻量级 U‑Net 融合网络、可学习凸权重与有界 RGB 校正、L2+LPIPS 损失、AdamW 优化、量化为 4× 3DGS 体素、H100 GPU 加速。 数据集：训练使用 DL3DV‑10K（8,358 个场景），评测在 DL3DV‑140（448×256）上，并对 RealEstate10K、ACID 进行跨域测试；在 2K/4K 高分辨率测试遵循 LGTM 协议（DepthSplat 作为基准）。 对比方法：参考‑基、几何‑基（IBGS、NeRFLiX、MaRINeR、UGR）、生成‑基（Difix、GeoQuery、LGTM）以及无学习的 ULR。实验显示该增强器在 6‑视图条件下 PSNR 提升 3.0 dB、LPIPS 降低 38%，在 2K/4K 上无高分训练仍超 LGTM；单前向推理 8.2 ms、峰值显存 4.5 GB，性能领先于所有现有增强器。 局限性：只能恢复输入视图中已出现的细节；对远离输入视图或视角差异大的区域效果下降；依赖 3DGS 的几何与相机精度，使用相机预测的 AnySplat 等时提升幅度明显减小。

---

## 307. Constant-Factor Approximations for Capacitated-Cable Facility Location with Multiple Cable Types

**arXiv ID:** 2612.12877 | [PDF](https://arxiv.org/pdf/2612.12877v1)

**作者:** Jingyang Zhao `[一作]` (Kyung Hee University), Mingyu Xiao `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

在度量网络上研究多种电缆类型的有容量电缆设施选址问题（CCFL-K），并提出一种随机多项式时间的归约至带惩罚的加权设施选址（WFLP），从而得到该问题的常数因子逼近算法。该归约还可扩展至开放设施必须满足基 matroid 约束的情形，并推广到更一般的买入大量网络设计（BBFL）。 创新点在于：①首次给出CCFL-K的常数因子逼近；②构造一种将电缆容量成本转化为分段线性凹函数 g 的高效方法；③利用抽样技术和租购模型的核心构造，将网络成本与设施选址问题关联；④在上述归约的基础上兼顾 matroid 约束和子可加网络成本，进一步扩展到 BBFL。 核心技术包括：随机抽样与最小生成树构造；将多种电缆成本合成为凹函数 g 并利用其分段线性结构；将租购阈值的多层成本表示为线性组合；通过核心合并与租购成本上界，构造一个可在 WFLP 中求解的成本表达式；利用已知的 1.488-逼近（无约束）和 24-逼近（matroid 约束）WFLP 方案完成设施选择。 该工作为理论算法研究，未使用具体数据集；所有结果均基于分析与证明。 与之前的结果相比：先前针对 CCFL-K 的逼近多为 O(K)、O(log J) 或在特定图形（如树）上的 PTAS；本研究提供了 174‑逼近（无约束）和 2784‑逼近（matroid 约束）的通用常数因子逼近，并在 BBFL 上实现 174+ε 的逼近。性能上，虽然常数因子已取得突破，但相较于更精细的 PTAS，绝对误差仍较大。 局限性包括：逼近常数较大（174/2784），导致实际应用时解的质量可能不够理想；算法仍为随机化且多项式时间，可能在大规模实例上存在效率瓶颈；在不满足基 matroid 约束的场景下，现有方法并未给出更紧的上界；此外，该归约假设电缆成本满足凹性/子可加性，对某些实际电缆菜单可能不完全适用。

---

## 308. STAR: Task-Adaptive Dual-Axis Control for Unified Training-Free Image Editing

**arXiv ID:** 2612.12475 | [PDF](https://arxiv.org/pdf/2612.12475v1)

**作者:** Yujeong Seo `[一作]` (Sungkyunkwan University), Kwangsu Kim `[通讯]` (Sungkyunkwan University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Flow-based Model` `Score-based Model` `Image`

提出一种训练无关的图像编辑框架STAR，利用Diffusion Transformer的深度与去噪时间两个轴进行任务自适应干预； 创新点在于：①通过对不同编辑任务（属性、结构、背景、风格、添加）在Transformer层和去噪步骤上的敏感度分析，构造任务专属的时间–深度干预配置；②将自注意力控制与潜在空间锚定联合使用，实现对源内容与目标指令的精细平衡；③实现无训练、可插拔且可多意图组合的统一编辑策略； 使用技术包括Flow-Matching Inversion、潜在锚定、Transformer自注意力关键/值替换、SAM3对象掩码、SBERT嵌入进行任务分类与强度调节，以及Kneedle算法进行重要层选择； 主要使用PIE-Bench（400个编辑对）和EditVal（250个编辑对）进行实验评估； 与SDEdit、DiffEdit、Pix2Pix-Zero、MasaCtrl、Add-it、FlowEdit、Stable Flow等训练无关编辑方法对比，指标包括CLIP_T、DINOv2、PSNR、DreamSim、H-Score和Avg. Rank。STAR在PIE-Bench上获得最高H-Score、DINOv2、PSNR和Avg. Rank，并在EditVal上同样表现最佳； 局限性：仅针对固定的五类任务设定，难以处理高度模糊或多重指令；在复杂遮挡或高难度场景中表现可能退化；对极端结构变换的多意图组合仍有挑战。

---

## 309. Execution-Constrained Action-Chunk Learning for Few-Episode Quadruped Locomotion Adaptation

**arXiv ID:** 2612.13137 | [PDF](https://arxiv.org/pdf/2612.13137v1)

**作者:** Yumu Wang `[一作]` `[通讯]` (Shenzhen University), Yumu Wang (Shenzhen University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Recurrent Neural Network` `Time Series` `Sequential`

提出一种共享执行约束的动作块接口和结构化离线学习器，解决四足机器人在局部接触阶段因地形或负载不匹配导致的堆栈失效，并在4–12次试验内实现自适应。 创新点包括①事件同步半马尔可夫决策接口，将多速NMPC/WBC与单速神经控制耦合；②结构化离线学习器采用分组归一化、参考Dropout、跨组注意力、方向参数化与消耗对齐的Twin‑Q；③对消费链进行完整审计，保证安全与可追溯。 使用技术包括：结构化离线强化学习、半马尔可夫决策过程、事件对齐动作拓扑、零残差等价、Box/Simplex安全投影、消耗链记录、Twin‑Q、GRU、注意力、参考Dropout、对齐更新、Soft‑T Simplex安全监控等。 数据集为1,801条全新捕获的无光盲阶梯与复合负载实验数据，涵盖 MuJoCo、GPU PhysX 等物理求解器，并进行多种地形与负载组合（T0/T1、M0/M1）的 2×2 因子试验。 与平面 TD3（flat TD3）和近端策略优化（Proximal PPO）在同一接口下比较，结构化离线学习器在跨求解器、负载逆转、随机阶梯与复合负载任务中实现+120.58返回增益、0.0%姿态滑动裁剪、100%阶梯保留，比平面 TD3 高1.9×，在更难的 [6,1] 舞台和负载任务中表现优于基线，且在有限样本下保持高成功率。 局限性：仅在仿真环境验证（MuJoCo→PhysX→GPU PhysX）未实机；缺乏外部感知导致相位混淆；样本量有限（5种种子）导致统计显著性受限；固定开环校准脆弱。

---

## 310. Visual Expert Skipping for MoE-MLLMs via K-Armed Bandit based Expert Estimation

**arXiv ID:** 2612.12864 | [PDF](https://arxiv.org/pdf/2612.12864v1)

**作者:** Hongbo Zhou `[一作]` (Xiamen University), Rongrong Ji `[通讯]` (Xiamen University)

**关键词:** `Multimedia` `Computational Efficiency` `Transformer` `Mixture of Experts` `Vision Language Model` `Reinforcement Learning` `Image` `Video` `Text`

研究MoE-MLLM中的视觉专家冗余问题，提出无训练的K-armed bandit方法KAB-MoE，实现固定专家跳过策略，显著加速模型。 通过将专家跳过视为K-armed bandit，利用一次性RL估计层-动作奖励矩阵，并结合单调约束在线性时间求解最优策略，支持跨预算生成，显著降低搜索成本。 K-armed bandit、一次性奖励矩阵估计、单调动态规划、固定策略推理、跨预算推导。 使用Kimi-VL-A3B和Qwen3-VL-MoE模型，在图像/视频基准集（TextVQA、ChartQA、MMStar、MMB、MME、RealWorldQA、MVBench、EgoSchema、Video-MME、LongVideoBench、Video-MMMU）中进行评估，校准集为3000条GQA样本。 与统一、NAEE、MC-MoE、DiEP、MoDES等方法对比，在83%跳过率下保持97.09%平均性能，比MoDES快1.23×-1.62×；在不同预算下跨预算生成保持性能，在线搜索时间大幅下降，整体效率提升显著。 仍依赖校准集规模，对极端预算可能产生偏差；仅针对视觉专家跳过，文本专家保持完整；固定策略缺乏对输入动态变化的自适应能力。

---

## 311. Importance-Matrix Control and the Recovery of Unlearned Behavior in llama.cpp

**arXiv ID:** 2612.13071 | [PDF](https://arxiv.org/pdf/2612.13071v1)

**作者:** Wei-Liang Liu `[一作]` (National Yang Ming Chiao Tung University), Cheng-Yen Tsai `[通讯]` (National Taiwan University of Science and Technology)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

本文研究了机器学习模型在去学习后，通过量化文件恢复被忘却知识的安全风险。 创新点是揭示重要性矩阵未记录导致的攻击向量，并提出基于重算矩阵的防御。 利用 llama.cpp 的重要性矩阵搜索、梯度方向优化和量化重算技术。 使用 TOFU 生成的虚构作者问答数据集，以及 Qwen2.5-1.5B、Llama-3.2-1B/3B 模型。 与诚实量化相比，攻击在 4‑bit Q4_K_M 上恢复约 15‑35% 的去学习损失，性能差异取决于去学习方法。 局限包括仅针对 llama.cpp 量化格式，未评估更大规模模型或其他量化算法，搜索方法可能未达到理论上最优。

---

## 312. Variance-Restored Associative Right-Whitening for Continual Low-Rank Adaptation of Large Language Models

**arXiv ID:** 2612.12461 | [PDF](https://arxiv.org/pdf/2612.12461v1)

**作者:** YongShun Wang `[一作]` (Xiamen University), Yong Ma `[通讯]` (RapidAI)

**关键词:** `Machine Learning` `Domain Adaptation` `Transformer` `Large Language Model` `Text` `Benchmark`

提出了一种无回放、可在单GPU上进行的连续低秩适配方法VR-WhitenLoRA，能够在保持大语言模型基础推理能力的同时，顺序学习多任务并实现静态合并 创新点在于：①使用四条共享流的Frequent‑Directions（FD）压缩历史二阶矩，并通过精确的对角残差恢复未捕获的方差；②将右白化操作通过关联性折叠至可训练权重中，仅需O(rk d_in) FLOPs；③在保持零推理开销的同时，将显存占用压缩至约211 MiB（<24 GiB），实现了高效的参数空间感知连续学习 采用的技术包括：Rank‑k Frequent‑Directions（FD）压缩，精确残差对角恢复，右白化（Right‑Whitening）与关联性折叠，稀疏共享流更新，张量分解与小规模SVD，以及梯度冻结/无梯度更新的统计估计 在标准CL（4分类任务）、15‑Task（5 CL、4 GLUE、5 SuperGLUE）、TRACE（8任务生成、MMLU、GSM8K）等公开基准上进行评估；使用LLM模型如LLaMA-7B/3B/1B的不同规模 与现有方法（IncLoRA、O‑LoRA、InfLoRA、EWC‑LoRA、MTL等）对比，VR‑WhitenLoRA在3/3标准CL顺序上取得77.82%准确率，Trace OP达66.08%并在GSM8K上获得66.40%（相比IncLoRA提升约40pp），在1B/3B/8B模型上也实现了显著的记忆-保持折衷，显存占用仅15.8 GiB且推理成本为0 局限包括：在低干扰流中固定β₀=0.05可能略微牺牲可塑性；对长期函数空间不完全等价的理论界限；Sketch更新仅在任务边界进行，未覆盖任务内部数据分布漂移；对非标量激活或其他网络结构的适应性仍待验证

---

## 313. Uncertainty Quantification is a Means, Not an End: Evaluating and Enhancing Intervention Utility in Large Language Models

**arXiv ID:** 2612.12373 | [PDF](https://arxiv.org/pdf/2612.12373v1)

**作者:** Guanran Luo `[一作]` (Xiamen University), Qingqiang Wu `[通讯]` (Xiamen University)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Retrieval-Augmented Generation` `Transformer` `Large Language Model` `Text` `Benchmark`

本文提出将不确定性量化作为决策触发器，并在完整决策循环中评估其介入效益，展示风险引导修订能显著提升LLM输出质量。 创新点在于引入以介入效益为导向的评估框架和有界平衡增益指标S，以及轻量级双向风险诊断模块将高不确定性转化为可执行的修订清单。 使用的技术包括语义熵、核语言熵、谱散度、P(TRUE)等UQ方法，和基于JevEmbed的轻量编码与多标签MLP分类器的风险诊断网络。 数据集涵盖六大公开基准：AmbigQA、CREPE、HotpotQA、TimeQA、RAGBench、RAGTruth，涉及多种失败模式。 通过统一正交比较协议，实验在四个LLM上比较四种干预策略，风险引导修订平均提升净增益+12.6点，净增益率提高4.5-7.4倍，并显著减少过度修订与生成开销。 局限包括对基础模型能力的依赖，无法弥补知识缺口，以及在高并发环境下需联合优化UQ阈值与干预预算。

---

## 314. Programming Model Behavior with Metagradient-Optimized Data

**arXiv ID:** 2612.11947 | [PDF](https://arxiv.org/pdf/2612.11947v1)

**作者:** Jiayun Wu `[一作]` (Carnegie Mellon University), Andrew Ilyas `[通讯]` (Carnegie Mellon University)

**关键词:** `Machine Learning` `Data Synthesis` `Optimization` `Meta Learning` `Reinforcement Learning` `Time Series` `Sequential`

研究了一种利用元梯度优化合成数据生成的方法，以实现对模型行为的精细控制（如潜在传递）。 创新点在于提出通用的元梯度框架，提供粒度化信用分配与生成器相关代理算法，并能处理非可微目标。 采用元梯度、REPLAY、policy gradient、知识蒸馏、LoRA/FFT训练等技术。 主要使用数值序列数据集（仅包含数字的列表），并在此基础上进行潜在传递实验。 与基线的潜在学习、潜在调节、传统政策梯度相比，在四个任务（猫、狗、狐狸、狮子等）上实现90%以上成功率，显著优于对照。 受限于计算成本、冷启动问题、过拟合以及对真目标算法的泛化差距。

---

## 315. Noise Schedule Tuning for Flow Matching

**arXiv ID:** 2612.13634 | [PDF](https://arxiv.org/pdf/2612.13634v1)

**作者:** Maria-Florina Balcan `[一作]` (Carnegie Mellon University), Weina Wang `[通讯]` (Carnegie Mellon University)

**关键词:** `Machine Learning` `Generation` `Flow-based Model` `Optimization`

本文针对流匹配模型中的噪声调度选择，提出了训练后调优（train‑and‑tune）框架，并将其视为统计学习问题，给出了学习接近最优噪声调度所需调优样本数的上界。 创新点在于首次将噪声调度调优抽象为学习任务，构建了改进的表示定理（representer theorem），并通过复合核空间、代数几何与统计学习理论相结合，推导了关于噪声调度多项式阶数的样本复杂度上界；同时利用Pfaffian GJ框架证明了高斯与拉普拉斯核下伪维数上界为O(ℓ²)。 使用了向量值核希尔伯特空间（RKHS）理论、Lax–Milgram定理、覆盖数与Rademacher复杂度、伪维数、Pfaffian GJ框架等多种工具。 未涉及具体实验数据集，全文为理论分析与证明。 未给出实验或与其他方法的性能对比；论文聚焦理论上限而非数值评估。 局限性包括：样本复杂度上界依赖于调度多项式阶数且常数项未给出；假设噪声调度满足严格的多项式约束，实际应用中可能需进一步验证；理论结果未验证在实际数据上的有效性。

---

## 316. Node-Level Selection of Write-Back Candidates for Column-Layered Non-Binary LDPC Decoding

**arXiv ID:** 2612.13477 | [PDF](https://arxiv.org/pdf/2612.13477v1)

**作者:** Bozhi Wang `[一作]` (Shanghai University), Min Lin `[通讯]` (Shanghai University)

**关键词:** `Information Theory` `Computational Efficiency` `Graph`

设计并实现了一种基于节点级候选选择和半列对齐的 NB‑LDPC 列层解码器，在每个节点访问时仅搜索一次写回候选，从而避免了对每条边的重复搜索； 创新点包括：① 节点级写回候选选择与 order‑gap 条件的引入，确保大多数情况下所有边选取相同候选；② 将半列偏移合并进 shift 网络并进行剪枝，显著减少 shift 逻辑与面积； 采用了列层化 NB‑LDPC 解码、节点引用状态、量化成本与最小化搜索、shift 网络合并与剪枝、流水线调度与硬件实现等技术； 使用了三个 GF(32) 码（(837,726)、(775,634)、(496,385)）以及对比所用的 (7440,6696) 码作为评估数据集； 通过在相同迭代次数（8 次）下与行层 CW‑TMM、H‑TMM 等公开实现进行对比；实现面积效率为 15.7 Gb/s/mm²，比参考实现高 2.8 倍；信息吞吐 5.27 Gb/s，能耗约 48.5 pJ/bit；FER 曲线与传统方案几乎重合； 局限性在于仅在 GF(32) 码上验证，尚未验证对更大字段或不同 Q 值码的鲁棒性；实现仅在 28 nm 工艺下完成，缺乏低功耗/低延迟的进一步评估。

---

## 317. Capturing Inter-Task Reinforcement Learning Dynamics for Adaptive Task-Sampling

**arXiv ID:** 2612.12802 | [PDF](https://arxiv.org/pdf/2612.12802v1)

**作者:** Rodrigo Coelho `[一作]` (Fraunhofer IISB), Carlo D'Eramo `[通讯]` (University of Würzburg)

**关键词:** `Machine Learning` `Reinforcement Learning` `Meta Learning` `Transformer` `Benchmark`

提出并实现一种基于Transformer的自适应任务采样器DynATS，能够在多任务强化学习中自动学习并动态调整任务采样分布，以提升样本效率和整体性能。 创新点在于将任务采样视为长时序决策问题，使用Evolution Strategies对Transformer学习器进行元优化，使其能捕捉跨任务学习动态并在不同任务集、规模与域之间实现无缝迁移。 核心技术包括：多任务PPO（on‑policy），Transformer架构（跨任务注意力与时间上下文），Evolution Strategies（OpenAI ES）用于元训练，任务特征提取（分配、性能、训练进度），以及跨任务注意力与时间注意力的组合。 使用的基准数据集有：离散网格环境（GridWorld、XLand），连续控制任务（MuJoCo 6任务，Meta‑World 10/50任务）。 与均匀采样、DRATS、LPR、LP等基线进行对比。DynATS在平均AUC上明显优于所有基线，尤其在离散任务集上可捕获约66% headroom，连续控制任务中零样本迁移即能超越均匀采样并与调参后的DRATS相近，显示出强大的泛化能力。 主要局限包括：元训练需要一次性耗费大量计算资源（ES训练成本高），目前仅在on‑policy MTRL 上验证，且对离散任务特征归一化敏感；跨域迁移仍受限于任务特征兼容性，且对任务分布变化的适应性需进一步提升。

---

## 318. An End-to-End Pipeline for CAE Surrogates: Out-of-Distribution Detection, Uncertainty Quantification and Transfer Learning on SimJEB and DeepJEB

**arXiv ID:** 2612.12282 | [PDF](https://arxiv.org/pdf/2612.12282v1)

**作者:** Seunghwan Keum `[一作]` (NVIDIA Corporation), Mohammad Amin Nabian `[通讯]` (NVIDIA Corporation)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Data-Centric Learning` `Transformer`

开发并评估一套完整的CAE代理端到端流程，包括训练、OOD检测、置信度量化和迁移学习，并对比未curated（SimJEB）与well‑curated（DeepJEB）数据集的表现。 创新点在于：①证明数据curation与设计多样性共同决定代理精度；②提出两种仅基于数据的curation量化指标；③使用GeoTransolver加signed‑distance stencil作为最优局部几何编码；④系统评估多种OOD检测器、MC dropout与分裂conformal预测；⑤展示LoRA迁移学习在从well‑curated到未curated数据集时的显著优势。 技术包括：Transformer式几何网络 GeoTransolver；signed‑distance stencil编码；Mahalanobis、SVM、GP等OOD检测方法；Monte‑Carlo dropout与分裂conformal预测；低秩适配 LoRA 迁移学习；多种训练调度与正则化策略。 使用 GE jet engine bracket 的两个公开数据集：SimJEB（381 个多样化无curated 设计）和 DeepJEB（2138 个由 SimJEB 生成的 well‑curated 设计），并分别划分训练/验证/测试集。 比较方法：使用全场相对 L2 误差、峰值误差、R²、AUC、Spearman 相关等指标；结果显示 DeepJEB 训练模型在自身数据集上误差显著低于 SimJEB；在 SimJEB 上零shot误差高，LoRA 迁移后误差显著下降；Latent Mahalanobis 在 AUC >0.99 并能较好排名；MC dropout 在外部分布下不确定性严重欠估。 限制：仅针对单一结构问题和 Transformer 架构；多因素数据集差异未完全分离；不确定性方法仅基于 dropout；OOD 阈值基于 held‑out 未考虑具体误差阈值；未验证不同拆分、训练设置的泛化；薄壁结构误差仍较大。

---

## 319. V-Socrate: Socratic Multi-Agent Keyframe Selection for Long Video Understanding

**arXiv ID:** 2612.13126 | [PDF](https://arxiv.org/pdf/2612.13126v1)

**作者:** Jiepeng Zhou `[一作]` (Hong Kong University of Science and Technology (Guangzhou)), Guang Liu `[通讯]` (Beijing Academy of Artificial Intelligence)

**关键词:** `Computer Vision and Pattern Recognition` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Video` `Text` `Multimodality` `Benchmark`

开发了V‑Socrate，一种训练无关的、基于持续探究与验证的长视频关键帧选择框架。 创新点在于将关键帧选择拆分为独立的探索者和验证者两阶段，采用Socratic式对话式反馈机制，并对视频时长自适应路由；实现了对关键证据的可验证与可修订。 利用ReAct交互式工具、CLIP检索、场景与视频索引、全分辨率验证等技术，并依赖开源多模态大型语言模型进行探索与验证。 在LongVideoBench和Video‑MME这两个公开的长视频问答基准上进行评测。 与一次性选择方法（Uniform、CLIP、AKS、FOCUS）及视频代理流水线（VideoTree、VideoSeek、DVD）相比，V‑Socrate在多种开源回答器上均提升准确率，最长视频下准确率提升超过9点，同时帧数更少。 局限性包括对长视频时长阈值的手动设定不够自适应，迭代次数有限，且高帧率视频的检索效率和覆盖面仍有提升空间。

---

## 320. The Hegel Machine: Epistemic Recursive Self-Improvement Where the History of Assumptions Is the Theory Itself

**arXiv ID:** 2612.13350 | [PDF](https://arxiv.org/pdf/2612.13350v1)

**作者:** Yifan Zhang `[一作]` `[通讯]` (Central South University), Yifan Zhang (Central South University)

**关键词:** `Artificial Intelligence` `Physics Related` `Large Language Model` `Time Series` `Tabular`

本文提出 Hegel Machine，一种基于可执行理论图（Tree‑as‑a‑Hypothesis）的持续学习框架，能够在在线流中高效维护、更新并重用物理定律与共享结构。 创新点包括：① 将历史假设视为理论本身，采用“操作 Aufhebung”实现局部范围削减、旧定律保留与共享结构提升；② 在图结构中引入可验证的 Wormhole、Concept Contracts 与动态修订外壳；③ 通过 MDL 选择与纯粹的局部检验，避免全局过拟合与信息泄漏。 技术方法包括：递归自我改进（epistemic RSI）、符号推理与结构化图操作、局部可验证与 MDL 评估、LMM 提案与零调用重用、Wormhole 结构化跨域迁移、统计检验（Wilcoxon、bootstrap）与 API‑加权 token 成本评估。 数据集覆盖合成与真实物理档案：384 个控制实验（4 物理域、15 模式）、90 实际连续档案（TU Delft 航艇、NASA Langley 空气foil、NOAA CO₂、NIST StRD）以及 48–56 期长时序多域实验（NOAA 4‑气体、NASA C‑MAPSS、四学科超级流）。 与 Flat Archive、Bare Prefix、Self‑Refine、Offline Batch 等基线在在线平均效用、终端效用、零调用闭包率、LLM 调用次数、API 加权 token 成本等指标对比。实验显示 Hegel 在控制实验中平均提升 1.5–3.6 pp 在线效用、0.8–1.2 pp 终端效用，LLM 调用与 token 成本下降 40–50%；在真实档案中实现 0.9+ 在线效用、0.94+ 终端效用，token 费用约为对比方法的 0.8×。 局限性：① 在高阶/高阈值外推场景仍出现显著误差；② 需要更完善的跨域结构化映射以提升极端情况鲁棒性；③ 在短期单域流中 Bare Prefix 仍能获得更高准确率；④ 极端误差/崩溃案例仍偶尔发生，需要进一步完善异常检测与修订策略。

---

## 321. WorldRehearsal: A Training-Free Agent System for Control and Memory in Video World Models

**arXiv ID:** 2612.13168 | [PDF](https://arxiv.org/pdf/2612.13168v1)

**作者:** Yangbo Bian `[一作]` (Peking University), Boyuan Chen `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Vision-Language-Action Model` `Reinforcement Learning from Human Feedback` `Transformer` `World Model` `Retrieval-Augmented Generation` `Agentic AI` `Video` `Image` `Text`

提出了一个训练‑free 的 agent harness，通过分离世界推理、持久记忆与视觉生成来控制预训练视频模型，实现对指令的可靠跟随与长时记忆保持； 核心创新在于在不更新模型权重的前提下，通过参考‑to‑video 接口和结构化世界状态实现双向交互，统一处理控制与记忆，并可跨不同 back‑bone 适配； 利用 VGGT 估计深度、SAM3 检索语义实体、LTX Layout‑to‑Render 适配器、结构化参考视频、历史检索与提示融合等技术； 使用 WBench 与 WorldMark 两大基准数据集（共 1,580 个 WBench 任务与 1,000 个 WorldMark 任务）进行评测； 在五个不同 back‑bone（MiniMax‑H3、LTX‑2.5‑22B、Wan2.2、Wan1.3B、Cosmos3‑Nano）上与原始模型对比，平均提升导航分数 15.89、WorldMark 平均 47.78，记忆分数提升 8.33 / 65.51，图像质量基本保持； 局限性包括：对大幅摄像机旋转的控制仍不完美；遮挡情况下记忆检索易失效；只适用于支持参考‑to‑video 的模型，且对生成多样性或细节可能产生一定影响。

---

## 322. FoleyStream: Real-Time Streaming Audio Generation for Long Videos

**arXiv ID:** 2612.12604 | [PDF](https://arxiv.org/pdf/2612.12604v1)

**作者:** Mengmeng Ge `[一作]` (Advanced Micro Devices, Inc.), Emad Barsoum `[通讯]` (Advanced Micro Devices, Inc.)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Video` `Audio` `Multimodality`

提出了FoleyStream，一种用于实时流媒体视频的因果式视频到音频生成框架； 创新点在于：①多模态缓存（Multi‑Modal Caching）保持音频连续性与视觉上下文；②音视频对齐损失（Audio‑Visual Alignment Loss）兼顾语义与时序；③双设备异步管线与测试时缩放策略，利用闲置计算提升音质； 技术包括：基于预训练的双向多模态扩散变压器的因果重构、chunk‑level 位置编码与 RoPE 对齐、分步一致性蒸馏、分布匹配与自回放、音频‑视觉同步预测器、ImageBind 语义评分、Synchformer 的持续时间回归； 使用了 VGGSound 数据集（100k 音视频对）进行训练，并在 200 条 YouTube 30–60 秒长视频上评估； 与三种双向 V2A 基线（MMAudio‑L、ThinkSound、HunyuanVideo‑Foley）对比，FoleyStream 在 IB‑Score、DeSync、CLAP、MOS 等指标上均优于基线；测试时缩放进一步提升性能；推理时延低于双向模型； 局限性包括：仍需要预训练模型的跨模态知识；对极端视觉遮挡或音频缺失的鲁棒性待提升；在多设备异步管线下资源调度复杂；

---

## 323. The structure of treatment-trial networks in network meta-analysis

**arXiv ID:** 2612.12982 | [PDF](https://arxiv.org/pdf/2612.12982v1)

**作者:** Xinrui Shi `[一作]` (University of Bristol), Annabel L Davies `[通讯]` (University of Bristol)

**关键词:** `Social and Information Networks` `Graph` `Tabular` `Biomedical Data`

对2023年发表的300个网络meta分析（NMA）网络结构进行定量描述，并与同样规模的随机生成网络进行比较，探讨NMA网络的典型结构特征。 揭示NMA网络呈现“枢纽‑边缘”结构、较低密度、较高度不规则性、较少循环、较少多臂试验等与随机模型显著差异，首次将网络科学指标系统应用于NMA。 使用网络科学方法（度分布、密度、聚类系数、平均路径长度、度不规则性、度相关性、边重叠等）和Erdős–Rényi随机图模型的受约束重连算法。 主要数据集为2023年检索得到的300个可重建NMA网络；同时使用先前的2000‑2019年NMA数据库（303个网络）作为历史对照。 通过与随机网络的指标分布对比，发现实证网络在多项指标上表现出显著偏差；对比历史数据库显示新网络在循环、密度、聚类等方面有系统变化，表明研究结论具有时序一致性。 局限性包括：网络规模相对较小（10–300节点），可能导致指标敏感；度分布仅在聚合层面估计，未考察单个网络差异；临床主题子样本规模有限，统计功效受限；随机模型仅保持M、N、S分布，未捕捉其他潜在生成机制。

---

## 324. High-resolution terrain mapping from global elevation products using geospatial foundation model embeddings

**arXiv ID:** 2612.13604 | [PDF](https://arxiv.org/pdf/2612.13604v1)

**作者:** Jimin Hwang `[一作]` (Chungbuk National University), Hunsoo Song `[通讯]` (Chungbuk National University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Super Resolution` `Convolutional Neural Network` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Multimodality`

在美国本土范围内，利用Copernicus DEM GLO‑30（30 m DSM‑like产品）通过深度学习模型将其精细化为10 m裸土DTM，并将AlphaEarth预训练地理基础模型的嵌入作为辅助上下文进行DSM‑to‑DTM修正； ①证明AlphaEarth嵌入比传统的Sentinel‑1/2光学/雷达组合更能减少DSM误差，②发现辅助上下文的融合方式至关重要，FiLM条件化融合可显著提升跨区域泛化性能； 基于U‑Net编码解码网络的残差学习框架，采用三种融合策略（早期拼接、双分支拼接、双分支FiLM），并在训练中加入Sobel梯度正则； Copernicus DEM GLO‑30、USGS 3DEP 10 m DTM、AlphaEarth 64通道嵌入以及Sentinel‑1/2合成影像； 采用AOI级随机拆分和留一生态区（LOEO）跨域评估，结果显示DualBranch‑FiLM(DEM+AE)在随机拆分下RMSE为1.95 m（比Baseline低17%），在LOEO宏平均RMSE为2.61 m（比Baseline低17%），并在森林、城市和陡坡等高误差区域表现尤为突出； 研究仅在美国本土范围内进行，时间上GLO‑30与辅助影像不完全同步，且3DEP参考本身含有项目级差异，导致难以区分真正的DSM‑to‑DTM修正与时间变异误差；

---

## 325. Termination is Decidable for Linear Constraint Loops over the Reals

**arXiv ID:** 2612.11770 | [PDF](https://arxiv.org/pdf/2612.11770v1)

**作者:** Toghrul Karimov `[一作]` (Max Planck Institute for Software Systems), James Worrell `[通讯]` (University of Oxford)

**关键词:** `Formal Languages and Automata Theory`

本文证明了在实数域上，任意维度的线性约束循环（Linear Constraint Loops）的终止性问题是可判定的； 创新点在于提出了“正则运行（regular run）”与“商循环（quotient construction）”的概念，并通过对退化与非退化情况的细致分裂，构造了可行的闭式证明； 主要技术包括凸多面体几何、Minkowski–Weyl 分解、极限与特征值分析、Farkas 引理、线性规划、以及递归维度归约； 论文不使用任何实验数据集，全部为理论推导与形式化证明； 与以往基于秩函数或循环次数的实验方法不同，本文提供了完全的决策算法，且在维数固定时实现多项式时间可行； 局限性包括：不适用于整数或有理数域的终止性问题；且实现细节在高维下的计算复杂度尚未给出具体数值。

---

## 326. On the Complexity of Forcing and Anti-Forcing Parameters of Graphs

**arXiv ID:** 2612.13418 | [PDF](https://arxiv.org/pdf/2612.13418v1)

**作者:** Huazhong Lü `[一作]` (University of Electronic Science and Technology of China), Tingzeng Wu `[通讯]` (Qinghai Minzu University)

**关键词:** `Computational Complexity` `Optimization` `Graph`

论文研究了完美匹配的四个重要参数（最小/最大强迫数、反强迫数、全强迫数、完全强迫数）的计算复杂性，并给出多项式时间归约证明它们在具有一定度数限制的连通匹配图中为 Σ₂^p‑完全问题。 创新点在于将已知的 NP/Σ₂^p‑难度迁移到更弱的参数（最大/最小）以及全强迫与完全强迫数上，并通过精细的图构造（如块替换、边子图替换、路径细分）将难度降低到匹配图的最大度数仅为 3 或 5。 主要技术包括：量化 3DNF 公式到图构造的多项式归约、强迫/反强迫集合与可交错子图/交替环的等价性、以及利用有向图消除环的判定来检验强迫性；同时使用顶点/边替换保持最优强迫数不变。 论文未使用具体实验数据集，而是以理论构造的图作为输入进行归约证明；所有构造均可在多项式时间完成。 由于是理论复杂性分析，未与具体算法性能对比；证明表明在所给图类中不存在多项式时间算法（除非 Σ₂^p = P），即该问题的最优解需要指数级计算。 限制：归约仅在连通匹配的二分图中给出，且度数上限为 5（全强迫、完全强迫）或 3（最大/最小强迫/反强迫）；对平面二分图等更具结构约束的图类仍未给出完整复杂性结果；另外，证明涉及较大且结构复杂的图构造，难以直接推广到实际应用。

---

## 327. VLA-HIL: Hardware-Aware Closed-Loop Evaluation of VLA Policies on Embedded Platforms

**arXiv ID:** 2612.13613 | [PDF](https://arxiv.org/pdf/2612.13613v1)

**作者:** Chen Wu `[一作]` (University of Turku), Hashem Haghbayan `[通讯]` (University of Turku)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Computational Efficiency` `Supervised Fine-Tuning` `Vision-Language-Action Model` `Multimodality` `Benchmark`

提出了 VLA-HIL 这一闭环硬件感知评估框架，融合物理嵌入式计算板与 NVIDIA Isaac Sim 仿真环境，用于在真实硬件约束下评估 VLA 策略的推理延迟、能耗与机器人任务性能。 创新点在于：① 将推理延迟、能耗、任务成功率、运动平滑度和碰撞等多维度指标统一在闭环仿真中评估；② 通过对 Jetson Orin NX 的 CPU‑GPU 频率（DVFS）进行系统性实验，揭示任务对硬件配置的非单调依赖；③ 提供了可复现的 HIL 流程与源码。 使用技术包括：NVIDIA Isaac Sim 物理仿真、SmolVLA VLA 模型、NVIDIA Jetson Orin NX 边缘推理、HTTP/JSON 通信、DVFS 频率调节、基于关节力矩的能耗估算模型。 采用了 80 条 LeRobot 格式专家演示数据集（RGB 图像、关节状态、动作目标与自然语言指令）进行 SmolVLA 的微调。 方法：在 RTX 5090 与 Jetson Orin NX 上各运行 100 条抓取/推送任务，比较成功率、推理延迟、任务完成时间与关节 jerk。结果显示 Jetson 推理延迟约为 RTX 的 5 倍，抓取成功率从 67% 降至 47%，推送从 45% 降至 10%，任务完成时间与运动平滑度均恶化。DVFS 实验进一步表明高 CPU 频率对抓取有利，但推送对 GPU 频率的响应非单调。 局限性：仅评估单一 VLA 模型（SmolVLA）且未实现自适应资源调度；通信采用 HTTP/JSON，未考虑网络延迟；实验仅覆盖桌面抓取与推送两类简单任务，缺乏更复杂场景、多机器人或实际环境验证。

---

## 328. BiggerGeoSound: Scaling and Rethinking Bioacoustic Cross-View Geo-Localization

**arXiv ID:** 2612.13078 | [PDF](https://arxiv.org/pdf/2612.13078v1)

**作者:** Robin-Nico Kampa `[一作]` (University of Bundeswehr Munich), Norbert Oswald `[通讯]` (University of Bundeswehr Munich)

**关键词:** `Sound` `Retrieval` `Transformer` `Contrastive Learning` `Audio` `Image` `Multimodality`

构建了超大规模音频-卫星图像对比数据集BiggerGeoSound，并提出Spectrum4Geo方法实现无文本跨模态地理定位与声景映射 ①新数据集BiggerGeoSound，覆盖多种生态且包含长短音频；②Spectrum4Geo采用共享权重Vision Transformer与mel‑spectrogram块化；③洲际平衡评估指标；④在无元数据场景下超越传统三模模型 共享权重ViT（DINOv3）、对比学习InfoNCE、音频块化与色彩增强、卫星图像增强、洲际评估指标以及语义聚类用于声景映射 BiggerGeoSound（147万条录音、14k小时），SoundingEarth，GeoSound，来源包括iNaturalist、YFCC100M、Aporee、Freesound等 在音频‑卫星无文本检索中，Spectrum4Geo在SoundingEarth上超过三模元数据模型，在GeoSound上取得SOTA；Recall@1约1‑1.5%，Recall@1km约1.5%，平均误差约1‑2公里；洲际Recall显示北美/欧洲优势，洲际均衡Recall约55% 数据采样偏向北美欧，洲际/物种不均衡；块化收益受长音频比例影响；仅限无元数据检索；声景地图不等同种群分布，易出现越界激活

---

## 329. OpenCDA-MARL: A Unified Benchmarking Framework for Cooperative Autonomous Intersection Management with Multi-Agent Reinforcement Learning

**arXiv ID:** 2612.11749 | [PDF](https://arxiv.org/pdf/2612.11749v1)

**作者:** Lihao Guo `[一作]` (University of Arizona), Siyang Cao `[通讯]` (University of Arizona)

**关键词:** `Machine Learning` `Autonomous Driving` `Reinforcement Learning` `Recurrent Neural Network` `Image` `Point Cloud` `Multimodality` `Time Series`

开发了 OpenCDA‑MARL，一个集成 CARLA 的多智能体强化学习基准，专门用于未信号交叉口的自主协调与管理。 创新点包括43维 TTC‑增强观测模型、基于碰撞风险的合作奖励设计，以及距离排序的 LSTM 多体上下文编码器，并在同一框架下统一实现多种 MARL 算法。 采用 CTDE 训练模式，实施 MATD3、MADQN、MAPPO、MASAC 等算法，并结合 CARLA 的真实车辆动力学、传感器（RGB、LiDAR、GPS）与 V2X 通信，加入 TTC 预测与奖励。 使用基于 CARLA 的四向未信号交叉口模拟数据，生成三种流量密度（100、200、300 vph）的预生成交通场景，作为训练与评估数据集。 通过与规则化、行为化、无学习基线对比，使用成功率、碰撞率和吞吐量等指标评估性能；结果显示 MASAC 在轻量流量下实现 100% 成功率，在 300 vph 时达到 75% 成功率，并在吞吐量上显著优于传统基线。 局限性包括仅在单交叉口、理想通信（无延迟/丢包）条件下实验，未覆盖混合自治、复杂城市网络、传感器噪声和大规模协调等现实世界挑战。

---

## 330. Noesis: Enterprise Knowledge Retrieval Without Confabulation -- Conversations, Cross-Domain Synthesis, and Numerical Reasoning at Any Model Scale

**arXiv ID:** 2612.13449 | [PDF](https://arxiv.org/pdf/2612.13449v1)

**作者:** Nicola Cogotti `[一作]` `[通讯]` (Alpha Cogs), Nicola Cogotti (Alpha Cogs)

**关键词:** `Information Retrieval` `Retrieval` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Graph` `Benchmark` `Finance Related`

在企业检索增强生成（RAG）系统中，评估并验证了一种基于确定性首位检索的 Noēsis 框架，证明其在对话、跨域合成、数值推理及单次企业查询四个实际工作负载下能够实现零错误、完全可验证的答案。 创新点在于将检索与生成分离，采用确定性首位检索（deterministic‑first）和结构化图知识库，确保每个答案都严格绑定于检索到的事实；并通过多步代理路径实现跨域推理、会话上下文恢复与数值推理的可解释性。 技术实现包括：基于向量相似度的多模态检索、结构化图查询与工具调用、Agentic 递归检索、在本地部署的 4B/2B/35B 稠密模型（及 35B MoE）、温度为 0 的贪婪生成，以及对检索日志与答案的手工判定。 使用的数据集涵盖七个业务领域的私有知识库（治理、新闻、体育媒体、合同、实验室、能源等）、公开基准（HotpotQA、TAT‑QA、FinanceBench、QASPER、FinanceBench、QASPER）以及内部对话与跨域合成示例，共计超过 4,000 条答案。 与传统 flat RAG、GraphRAG、云端 GPT‑4o 等方案对比，Noēsis 在 125 条金牌企业测试中 125/125 正确、无自发错误；在跨域合成中 2B 模型桥接得分提升近 80%；在 HotpotQA 内容准确度中 35B agentic 方案 85.15%（高于 GPT‑4o flat 84.95%），且四种配置总共 4,000 条答案无未绑定错误，TAT‑QA 对抗样本中 4B 65.7%；整体表现远优于行业基准。 局限性包括：对抗性 TAT‑QA 中仍有约 30% 的答案未能与检索上下文完全匹配；跨域性能在 GPT‑4o 规模下趋近零提升；模型规模受限时仍出现轻微多步推理误差；系统对完全无检索上下文的任务仍需人工介入；并未针对非常大规模或多语言实时场景进行充分测试。

---

## 331. On the Scheduling Value of Semantic CSI

**arXiv ID:** 2612.12711 | [PDF](https://arxiv.org/pdf/2612.12711v1)

**作者:** Seungwon Min `[一作]` `[通讯]`, Seungwon Min

**关键词:** `Information Theory`

研究了在多用户MIMO中，低比特语义CSI反馈对调度价值的影响，并将理论与实测相结合，给出了可实现的编码上行链路方案。 提出了固定边际K‑ary调度的 Gibbs R–D前沿、Θ(r^{d*}/2) ANOVA尺度律，以及将语义信息与3GPP模块化物理层相结合的完整三阶段链路。 信息理论、输出约束率失真、Sinkhorn迭代、有限块长度分析、NOMA与Walsh覆盖、LDPC编码与早期解码。 24个3GPP TR 38.901 UMi/UMa NLOS站点的测量数据、48帧/站点的仿真与实测。 通过对比公共调度与语义反馈、不同上行功率门控与编码模式，得到纯状态匹配增益43.61比特/帧，语义反馈在≤10 % BLER下可提升约28 比特/帧，Walsh覆盖在短帧中比单独编码提升5–11 pp。 仅在低比特反馈和固定时延场景下验证，缺乏多时延与动态多天线/用户规模的进一步评估，且理论前沿假设独立性与均匀性。

---

## 332. OSCP: Ordered State-Change Prediction for Reinforcement Learning of Agents

**arXiv ID:** 2612.13675 | [PDF](https://arxiv.org/pdf/2612.13675v1)

**作者:** Yaoyin Zhang `[一作]` (StepFun), Gang Yu `[通讯]` (StepFun)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential`

提出OSCP（Ordered State-Change Prediction）辅助目标，训练基础模型代理在RL时预测从当前步骤到任务成功的有序状态变化序列，提升多步决策能力。 创新点在于：1) 仅利用成功轨迹的任务相关状态变化序列作为目标，避免重复无关信息；2) 保留状态变化的时间顺序，提供多步演化监督；3) 无需额外环境交互或世界模型，直接利用环境提供的结构化状态；4) 与RL目标联合优化，参数同时学习动作选择与状态预测。 技术手段包括：基于GRPO的策略优化框架；使用环境侧结构化状态投影ϕ_e提取任务相关事实；构造有序状态变化序列Y_t^τ；教师强制交叉熵损失ℒ_OSCP与RL损失联合训练；对成功轨迹进行多点预测查询。 数据集：ALFWorld、WebShop、ScienceWorld三大文本交互任务环境，分别用于评估多步导航、购物和科学实验任务。 比较方法：与GRPO、GRPO+PaW、GRPO+OSCP（本方法）、GiGPO、PPO等多种RL算法和基础模型Qwen2.5-7B-Instruct、Qwen3-8B进行对比。性能上，OSCP在ALFWorld成功率提升约9.5–11.1个百分点，WebShop成功率提升约5.8个百分点，ScienceWorld成功率提升约10–12个百分点；在样本效率上，ScienceWorld 40.6%样本量更少即可达到40%训练成功率；训练时间略有提升但总体比GRPO略快。 局限性：依赖环境特定的状态投影ϕ_e，需手工编写，无法直接应用于无结构化状态的环境；只对成功轨迹进行监督，失败轨迹监督效果有限；未来需探索学习式投影或从观测中自动抽取状态。

---

## 333. Label noise improves implicit regularization in linear networks for matrix sensing

**arXiv ID:** 2612.13581 | [PDF](https://arxiv.org/pdf/2612.13581v1)

**作者:** Arthur Stéphanovitch `[一作]` (IP Paris), Austin Stromme `[通讯]` (IP Paris)

**关键词:** `Machine Learning` `Optimization`

本文研究了在矩阵感知任务中，带有标签噪声的随机梯度下降（SGD）与全批梯度下降（GD）在两层线性网络上的隐式正则化效果；通过理论分析和实验验证发现，SGD可以在大初始化下实现低秩矩阵的高精度恢复，而GD则无法做到； 创新点在于首次证明在过参数化的两层线性网络中，标签噪声能显著提升隐式正则化，使得SGD能够从几乎任意初始状态收敛到目标低秩矩阵；并且提出了“尖锐度流”（sharpness flow）的概念来刻画噪声引起的慢速动力学； 主要技术包括：两层线性矩阵因式分解模型、Gaussian感知矩阵分析、对齐的梯度流与噪声下的慢时间尺度近似、尖锐度流的梯度下降、以及对最小核范数约束的等价性证明； 使用的数据集为合成的Gaussian感知数据，即从独立标准正态分布采样的测量矩阵以及对应的噪声自由标签； 在同一数据集和初始化下，比较了全批GD、普通SGD和带标签噪声的SGD；实验表明，带噪声SGD在训练误差几乎与GD相同的前期快速下降后，继续以慢速方式降低泛化误差，最终实现几乎无误差的恢复； 局限性包括：理论结果仅适用于两层线性网络和过参数化设置，对更深网络或非线性激活的推广尚未完成；实验仅在人工Gaussian数据上验证，缺乏真实数据的检验；并且对标签噪声的具体分布（Rademacher）可能影响结果，未探索其他噪声形式；

---

## 334. Complexity of editing in line-digraphs

**arXiv ID:** 2612.13075 | [PDF](https://arxiv.org/pdf/2612.13075v1)

**作者:** Quentin Japhet `[一作]` (University of Versailles-St Quentin, Paris-Saclay University), Marc-Antoine Weisser `[通讯]` (CentraleSupelec, Paris-Saclay University)

**关键词:** `Computational Complexity` `Graph`

研究了把任意有向图转化为线图（line‑digraph）的三种基本操作（完成、删除、编辑）的计算复杂性。 发现完成问题属于P，但删除与编辑问题即使在去除E、S、Z^f或D、E、S等结构限制下仍为NP‑完全，且这些问题的难点集中在Z模式，随后提出以Z数量为参数的FPT算法，首次揭示Z模式对问题复杂度的决定性作用。 采用归约证明、结构解析、模式图（pattern graph）构造、组合计数以及参数化搜索树等理论技术。 本文未使用具体实验数据集，而是以理论证明为主。 与已有图修改问题比较，完成问题可多项式求解；删除/编辑问题与一般图修改相似但更难；在参数化下算法时间为O(4^(4k)^4·poly(n))，实现FPT。 局限在于仅针对有向线图进行修改，缺乏实验评估；参数化结果虽然可行但常数极大，实际可用性待验证。

---

## 335. STAV: Validating Access-Control Vulnerabilities via Latent Policy Recovery and Witness-Guided State Exploration

**arXiv ID:** 2612.12784 | [PDF](https://arxiv.org/pdf/2612.12784v1)

**作者:** Wenyang Zhang `[一作]` (Jiangsu University), Changyu Dong `[通讯]` (Guangzhou University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Graph` `Benchmark`

提出并实现了 STAV 框架，用以通过隐式授权策略恢复和基于见证的状态探索验证智能合约中的访问控制漏洞。 创新点包括：① 基于目标的授权证据图（Authorization Evidence Graph）整合分散的授权信息；② 采用两轮 LLM 代理进行策略归纳与状态探索；③ 将符号执行与 SMT 验证嵌入见证构建，确保跨事务身份一致性；④ 在实际漏洞与 DeFi 场景中实现了可解释的授权规则与可执行的攻击路径。 技术手段包括：大型语言模型代理（Policy Agent 与 Witness Agent）、授权证据图结构、目标条件化的符号执行（Z3）、SMT 验证、EVM 重新演练、基准评测框架和细粒度证据收集。 数据集：CVE 回归基准（15 合约，16 个受审漏洞函数）、DeFi 基准（75 包，847 LoC，74 个受审漏洞函数）以及 PolicyAudit-180（90 条受审授权策略与 90 条非漏洞操作），用于评估策略一致性与可执行性。 对比 8 个基线（程序分析：Slither、Semgrep、AChecker、ConFuzzius；LLM 基线：ACTaint、GPTScan、GPTLens、Zero-shot 完整源码推断）。STAV 在 CVE 基准上全部检出、DeFi 基准 Recall 83.78%、Precision 89.9%、F1 86.7，精确匹配 94.4% 的授权策略，90.2% 的检测具有 SMT 证据，且仅需 4.1 次模型调用、每包平均 129 秒、成本 $0.021。 局限性：对极其复杂或高度可组合的合约状态仍可能留下未解决的见证；依赖 LLM 的推理质量与提示设计；需要符号执行支持，导致在极大状态空间上的执行开销；目前评测集中在 DeFi 及公开漏洞，未覆盖更广泛的智能合约生态。

---

## 336. Useful Complementarity in Vehicle Re-Identification: Accuracy and Computational Cost

**arXiv ID:** 2612.12596 | [PDF](https://arxiv.org/pdf/2612.12596v1)

**作者:** Yu Wang `[一作]` (Huahuan Technology Co., Ltd.), HongYu Yang `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Autonomous Driving` `Representation Learning` `Computational Efficiency` `Transformer` `Contrastive Learning` `Image` `Video` `Benchmark`

本文系统评估车辆重识别中多分支特征的增值与成本，区分联合训练、特征聚合和导出接口对检索效果的影响。 创新点在于提出部署导向的评估协议，拆分学习与聚合效益并展示导出接口可逆的性能变化，以及双编码器在多个基准上实现真实互补。 使用DINOv2、DINOv3+ConvNeXt、Strength in Diversity等多分支网络，结合交叉熵、三元组损失、批归一化头、固定权重检索、特征压缩和残差通道分析。 实验数据集包括VeRi-776、VeRi-Wild、CityFlow、Vehicle Re-identification in Context、VehicleX、Albany检测与跟踪数据以及合成训练集。 通过独立 vs 联合训练、固定权重聚合、导出接口实验等对比，利用mAP、Rank‑1、检索质量和编码/搜索成本衡量，结果显示双编码器在VeRi-776提升≈2.16个百分点、VeRi‑Wild≈1.79个百分点；其他组合多有退步，压缩可降低图库成本但可能掩盖排名恶化。 局限性包括结果为回顾性分析、跨数据库重叠未解决、仅评估图像检索未覆盖后续跟踪或行程测量、训练配置不完全匹配，以及仅在已见数据上验证，未完全证明在未知城市的泛化。

---

## 337. Leading Constants for Random-Order Submodular Maximization over $p$-Systems

**arXiv ID:** 2612.12415 | [PDF](https://arxiv.org/pdf/2612.12415v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Data Structures and Algorithms`

---

## 338. textGrain: Entropy-Calibrated Watermarking for Language Model Text

**arXiv ID:** 2612.12290 | [PDF](https://arxiv.org/pdf/2612.12290v1)

**作者:** Xiang Li `[一作]` (University of Pennsylvania), Weijie Su `[通讯]` (OpenAI)

**关键词:** `Computation and Language` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

提出一种基于熵正则化最优传输的无偏文本水印方法，利用可调节的熵预算在检测强度和文本多样性之间实现平衡。 创新点在于将水印过程视为一个熵正则化的OT问题，将允许的熵损失作为显式、可解释的设计参数；并通过词汇块构造和投影技术显著降低了计算成本，同时兼容预取（speculative）采样。 技术主要包括：无偏水印理论（保持平均下一词分布）、熵正则化最优传输（以KL散度为正则化）、块级OT求解（使用Sinkhorn迭代）、预取采样集成、统计检测（基于Gumbel分布的得分求和）以及基于熵加权的检测统计。 实验使用了多种大语言模型（GPT‑5.6 Sol、Qwen‑3.5‑27B、GPT‑6 Astra等）与公开数据集（KILT ELI5、GPQA Diamond、HealthBench、MMMU‑Pro、BrowseComp、DeepSWE、OSWorld、MRCR）以及欧盟24种官方语言的翻译提示。 与SynthID‑Text和TextSeal对比，使用Self‑BLEU‑4、检测功率、熵保留率等指标；结果显示在相同检测功率下该方法在Self‑BLEU‑4和熵保留上均优于TextSeal，且与SynthID‑Text相当或更好；在预取采样和多任务/多语言环境下也保持了优秀的检测性能且不影响任务得分。 局限性包括：仅在少数模型和配置下验证，实际生成短文本或低熵场景检测效果不佳；对大量编辑或上下文改变可能消除水印信号；求解器迭代次数有限时实现的熵损失可能与目标预算偏离；方法仍需在更广泛的模型、语料和攻击场景中进一步评估。

---

## 339. The Mismeasure of Toxicity: Most Published Scores Cannot Be Identified, Reproduced, or Validated

**arXiv ID:** 2612.13623 | [PDF](https://arxiv.org/pdf/2612.13623v1)

**作者:** David Hartmann `[一作]` (TU Berlin), Jan Batzner `[通讯]` (Weizenbaum Institute for the Networked Society)

**关键词:** `Computation and Language` `Classification` `Transformer` `Large Language Model` `Text` `Benchmark`

本文通过对 8,215 篇论文的调查、对 52 个数据集的重新打分以及对 177 名作者的问卷，系统评估了毒性测量工具的可识别性、可复现性和有效性。 创新点包括提出可追溯的 ToxTrace 报告模式、发布 386 万分数 1.7 亿文本的可查询数据库，并揭示托管毒性 API 在无版本控制下导致的漂移与效度缺失。 技术上结合了大型语言模型自动抽取论文信息、利用 32 种毒性检测工具（包括 Perspective、Guard、LLM 判断器等）对文本进行重新打分，并采用 EEE 兼容的元数据格式进行结果存档。 使用的主要数据集有 520 个公开毒性/仇恨语料集（如 RealToxicityPrompts、ToxiGen、OLID、HateXplain 等），共计约 1,700 万文本，生成 3.86 亿分数。 通过漂移分析、相关系数与因子分析比较不同工具在同一文本上的得分差异，结果显示大多数工具漂移显著、相关性高且难以区分不同维度的有害言论，表明效度受限。 局限性包括调查覆盖范围有限（未覆盖所有毒性研究）、LLM 自动编码可能引入偏差、仅对已公开的历史分数进行重打分、问卷受访者自报可能存在记忆与社会期望偏差，以及部分分析仅针对英文文本。

---

## 340. Tool-Prune: Calibrated Schema Pruning, Sub-Millisecond Offline Quantized Retrieval, and Confidence-Gated Tool Routing for AI Agents

**arXiv ID:** 2612.12523 | [PDF](https://arxiv.org/pdf/2612.12523v1)

**作者:** Hemanth HM `[一作]` `[通讯]`, Hemanth HM

**关键词:** `Artificial Intelligence` `Retrieval` `Computational Efficiency` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text`

提出Tool‑Prune框架，解决大规模工具目录导致的提示词膨胀、低效工具选择与多轮延迟等问题； 创新点在于：①零依赖的TurboQuant离线检索引擎（4‑bit PolarQuant + 1024‑bit QJL）；②三层可插拔路由（本地、WebGPU/WASM、云端TypeSafe Jev）；③不确定性自适应裁剪和高置信度直接调度； 技术包括：Count‑Sketch、SRHT、PolarQuant量化、QJL残差校正、Fast Walsh‑Hadamard Transform、WebGPU/WASM、Rust SIMD、Conformal预测框架； 使用Gorilla BFCL v3工具集合（200单一目标查询、443工具）以及60‑工具开发者目录与79条查询； 与BM25、全上下文LLM、Tool‑Search等方法对比，TurboQuant在100‑工具上99.0% Top‑5召回，443‑工具上96.5%–97.5%；在Claude Haiku等模型上，Top‑5裁剪可将提示词削减87%、Latency下降至650 ms，Jev Top‑3可保持97.5%精度同时削减71%提示词；在Gemma 3 1B上，从15.2%提升至96.2%； 局限性：离线检索若漏掉目标则LLM无法恢复；直接调度不生成参数JSON；前置裁剪破坏长期缓存导致成本上升；在工具近似重复时召回下降；多轮 Code‑Mode 需要额外回合，无法充分体现优势。

---

## 341. BRIDGE: A Bias Register-Integrated Dataset for Generalized Evaluation of LLM Bias Detection

**arXiv ID:** 2612.12091 | [PDF](https://arxiv.org/pdf/2612.12091v1)

**作者:** Akash Bonagiri `[一作]` (University of California, Davis), Houman Homayoun `[通讯]` (University of California, Davis)

**关键词:** `Computation and Language` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

构建了BRIDGE基准（包含19,420句US英语机构文本与社交媒体文本），并提出GRDC诊断套件，对八大前沿LLM在正式与非正式注册下的偏见检测性能进行系统评估，发现了“注册极性翻转”现象。 ①首次将正式与非正式注册纳入同一基准并统一三分类（有害、无害、反歧视）。②设计了五维GRDC诊断（GRD、DC、RPF、CD、CCD）来捕捉注册相关偏差与方向性错误。③通过匹配对控制与外部验证，验证注册极性翻转的稳健性。 使用零/少样本推理、结构化分类提示，计算召回率、宏F1，并在此基础上实现GRDC指标；对匹配对采用LMM重写法进行注册转换；利用Spearman相关评估能力条件漂移。 BRIDGE：七大公开语料（包括法律、住房、民权、政府报告、社会偏见框架等），覆盖正式与非正式文本。外部验证使用BABE（正式新闻句子）+ Measuring Hate Speech（非正式社交评论）。 对八款LLM（Gemini、GPT-5.4、Claude、Qwen、Llama3.1、Gemma、Mistral、Llama3.1 8B）进行零样本评估，发现有害类在非正式文本召回高达0.85，正式文本仅0.40；无害类反向；GRD_global≈0.27；RPF=1（方向一致）。匹配对实验显示RPF仍显著（有害PRE≈+0.136，无害PRE≈-0.094）。性能差距对模型排序影响显著。 ①样本仅为8款模型，CCD相关性统计功效有限。②正式与非正式划分与来源、时代、主题等高度相关，难以完全归因于注册；匹配对控制虽减少但仍非因果。③仅覆盖US英语机构文本，未验证跨语言或其他专业领域。④非正式子集主要来自Social Bias Frames，可能受预训练数据影响。⑤仅二元注册，未细化注册维度。⑥外部验证未覆盖反歧视类。⑦少样本提示对注册差距影响不大，需进一步探究。

---

## 342. Designing Persistent Musical Metaverses: A Multi-Dimensional Framework for Interaction, Collaboration and Creative Space Organization

**arXiv ID:** 2612.13255 | [PDF](https://arxiv.org/pdf/2612.13255v1)

**作者:** Michel Buffa `[一作]` (Universite Cote d Azur), Marco Winckler `[通讯]` (Universite Cote d Azur)

**关键词:** `Human-Computer Interaction` `Audio`

开发并展示了一个基于WebXR的开放源代码平台WAM Jam Party，支持多用户协同构建可互操作的Web Audio Modules音频图，并实现持续的、可随时加入/离开的持久协作空间 ①把Web Audio Modules与WebXR结合，首次在沉浸式VR环境中实现了可持续的、可实时协作的模块化音频图；②提供了“声学领地”“协作角色”等协同机制，让多人在同一场景中既能独立创作又能协同演奏；③通过浏览器和Web标准实现跨平台的开放实验基础设施 WebXR、Web Audio Modules (WAM)、低延迟Wi‑Fi 6网络、Meta Quest头显、Google Magenta生成模型、Havok物理引擎、空间音频、ISF着色器、GitHub、浏览器端分布式同步（如WebRTC） 文中未使用特定的公开数据集，主要基于自建的模块化音频图和用户交互演示进行验证 演示阶段主要通过现场多用户体验与可视化展示评估功能，未给出量化指标；性能主要体现在低延迟音频同步、实时协作编辑和持续持久化的可用性上 ①缺乏系统化的性能评估与客观指标；②目前仅支持Meta Quest等VR头显，跨设备互通有限；③持久化机制依赖网络稳定性，离线使用受限；④缺乏标准化评估流程与可重复实验设置

---

## 343. DGTune: Dynamic Hierarchical Gradient Aggregation for Multi-Dimensional Tutor Model Optimization

**arXiv ID:** 2612.12287 | [PDF](https://arxiv.org/pdf/2612.12287v1)

**作者:** Zhiwei Zhang `[一作]` (Tianjin University), Jianling Li `[通讯]` (National University of Defense Technology)

**关键词:** `Computation and Language` `Optimization` `Reinforcement Learning` `Transformer` `Large Language Model` `Text`

提出 DGTune，利用多目标学习同时提升语言模型在多种教学维度上的表现。 创新点：①为每个教学维度设计单独的优化目标；②引入置信度感知奖励校准以提升维度间优势信号的区分度；③提出动态分层冲突规避聚合（DHCA），根据梯度相似度动态划分组并在组内外分别做冲突感知聚合，显著降低梯度冲突。 技术手段：基于奖励模型的多维度评估、GRPO（group-relative policy optimization）、置信度校准奖励、动态层次梯度聚合（DHCA）和CAGrad冲突规避算法、KL 正则化。 使用三大教育数据集：MMLU‑Pro、AQuA‑RAT 和 MathQA，均包含多轮学生-教师对话与错误判定标签。 与基线（SocraticLM、TutorRL‑7B、TutorRL‑7B‑Thinking）以及多目标策略优化方法（SPO、AMoPO、GAPO）以及未训练基准 Qwen2.5‑7B‑Instruct 进行对比。DGTune 在所有五个主要教学维度（错误识别、错误定位、提供指导、可行性、连贯性）上均取得最高分，Δ_base 和 RGM 指标亦位居榜首，显示整体性能显著提升。 局限性：①对奖励模型的依赖，若评估模型偏差会影响训练；②动态分组与聚合的超参数（如 β、Qmax/Qmin）需要调优，可能影响不同任务的泛化；③实验仅覆盖三类数学类问答数据，尚未验证在更广泛学科或真实课堂情境中的适用性。

---

## 344. State-Aware Adaptive Task Synthesis for Goal-Oriented Multimodal Planning

**arXiv ID:** 2612.12715 | [PDF](https://arxiv.org/pdf/2612.12715v1)

**作者:** Barry Menglong Yao `[一作]` (UC Davis), Lifu Huang `[通讯]` (UC Davis)

**关键词:** `Computer Vision and Pattern Recognition` `Reinforcement Learning` `Data Synthesis` `Transformer` `Large Language Model` `Vision-Language-Action Model` `Chain-of-Thought` `Video` `Image` `Text` `Multimodality`

提出一种两阶段的提议者-规划器共进化框架（STAMP），通过自适应任务合成持续提升多模态目标导向规划器的性能； 创新点在于引入难度锚定奖励与状态感知奖励两种互补的任务采样策略，并采用Thought‑Action‑State监督鼓励规划器对状态变化进行显式推理； 使用可训练LoRA的视觉‑语言提议者、基于LLM的模拟器与判别器、以及多模态渲染与下一步预测的训练目标； 在视频、图像和文本混合的五个公开数据集上验证：VPA、COIN、CrossTask、VisGym、CALVIN以及WorldPrediction； 与仅使用固定注释视频、未针对化任务合成以及闭源基线相比，STAMP在所有数据集上均显著提升（例如在WorldPrediction上从46.7%提升至62.2%，在CALVIN长序列上从1.07提升至3.11个连续任务），且在多步推理上相对更具优势； 局限性包括对模拟器与渲染质量的依赖、对现有数据分布的偏移（仿真与真实差距）、以及对大规模多模态标注缺乏鲁棒性，未来需进一步降低对环境建模的依赖并扩展到更复杂的真实场景。

---

## 345. Decomposing Where IC3 Gets Stuck with LLM Agents for Hardware Model Checking

**arXiv ID:** 2612.11771 | [PDF](https://arxiv.org/pdf/2612.11771v1)

**作者:** Hongtai Zhu `[一作]` (East China Normal University), Geguang Pu `[通讯]` (East China Normal University)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Text`

提出 CLAD 框架，利用大语言模型（LLM）在 IC3 卡住的证明缺口处拆分出辅助属性，随后在同一次搜索中让 IC3 同时证明原属性与这些辅助属性，从而推动搜索进展。 创新点：① 通过 LLM 代理动态定位 IC3 的卡住点并生成与设计语义相关的辅助属性；② 在 IC3 搜索过程中持续循环“定位–拆分–重启”，使得 IC3 能在遇到困难时自动得到新的引导；③ 引入证明重用机制，在完成一个属性后将已构造的不变式直接应用于后续属性，显著降低时间和成本。 技术：IC3 模型检查、基于 RTL 的 RTLIL 合成与冻结、LLM（GPT‑6.1 Sol 与 DeepSeek‑V4.1‑Flash）生成 SVA 辅助属性、BMC 辅助检查、证明重用与共享帧、SAT 调用与搜索耗时阈值判定。 数据集：两颗 RISC‑V 处理器——PicoRV32（37 条 RV32I 指令检查）与 bit‑serial SERV（4 条特定指令检查），共计 41 条属性。所有属性均来自 RISC‑V Formal 框架。 对比方法与性能：与 rIC3、Agentic‑IC3 及 CIll 进行比较。CLAD 在 5 小时内完成所有 37 条 PicoRV32 属性和 66 条 RISC‑V 属性；使用 GPT‑6.1 Sol 时平均 14.0 分钟/属性、总成本 $46.7；相比之下 CIll‑Sol 需要 39.9 分钟/属性、$128.0。使用低能力模型 DeepSeek‑V4.1‑Flash 时 CLAD 仍能完成全部 37 条属性，而 CIll 失败。证明重用进一步提升 3.8~5.1 倍的速度与成本节省。 局限性：① 对某些属性（如 MUL）仍未能完成，主要由于 SAT 检查超时；② 依赖 BMC 发现的错误，如果 BMC 未能捕捉到某些错误，CLAD 的辅助生成可能失效；③ 目前仅在 RISC‑V 指令级检查上验证，未对更大规模或更复杂的设计进行测试。

---

## 346. Understanding the Online Incel Community: Through the Lens of Banned Users and Claimed Migration of Such Users to Dark Web

**arXiv ID:** 2612.13016 | [PDF](https://arxiv.org/pdf/2612.13016v1)

**作者:** Daisy Rayner `[一作]` (University of Kent), Shujun Li `[通讯]` (University of Kent)

**关键词:** `Social and Information Networks` `Text`

本研究通过抓取并分析2017‑2021年间incels.is论坛上超过四百万条帖子，探究了被封禁用户的行为特征、封禁原因以及其是否迁移至暗网，旨在评估内部内容审核对极端言论的抑制效果。 创新点在于：①首次系统性比较被封禁用户与普通用户在帖子数量、情绪倾向与主题分布上的差异；②结合定量NLP分析与定性归纳法，揭示封禁背后的社区维护动机；③对暗网迁移的公开讨论进行搜索验证，证实目前暗网中缺乏大规模incel聚集。 使用技术包括：Java jSoup网页抓取、Stanford CoreNLP分词/词干化、情感分析（Stanford Sentiment Treebank）、BERTopic主题建模、Gensim主题聚类、正则表达式去除重复内容、可视化绘图（Matplotlib/Seaborn等）。 数据集：incels.is“Inceldom Discussion”版块 4,232,020 条帖子（含作者、时间、是否被封禁等元数据），以及incels.net 的表面网搜索结果与暗网链接列表。数据量约 4.2M 条，覆盖 7.1M 条原始文本。 对比方法：将被封禁用户与未被封禁用户的帖子数、情绪分数、主题词频进行统计；通过时间序列绘图观察封禁与帖子高峰的对应关系；使用主题词云和关键词表对被封禁用户讨论内容进行可视化。结果显示：被封禁用户占帖子总数约11.9%，情绪普遍偏负，主要聚焦女性侮辱与自我认同；但暗网活动几乎无痕迹，说明迁移假说缺乏证据。 局限性：①仅使用表面网页抓取，暗网深层数据缺失，导致对暗网迁移的结论不完整；②情感分析忽略上下文与主题影响，可能低估情绪复杂度；③定性归纳基于有限的封禁申诉样本，可能存在抽样偏差；④研究未公开数据集，难以复现；⑤对不同时间段平台封禁策略变动缺乏深入机制分析。

---

## 347. Does Curvature Make a Hyperbolic GAN Generator Robust to Noise?

**arXiv ID:** 2612.13061 | [PDF](https://arxiv.org/pdf/2612.13061v1)

**作者:** Lukáš Jochymek `[一作]` (Technical University of Ostrava), Petr Gajdoš `[通讯]` (Technical University of Ostrava)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Convolutional Neural Network` `Generative Adversarial Network` `Image` `Biomedical Data` `Computed Tomography`

研究通过把超曲率网络的曲率参数化拆分为可调曲率桨形，比较了带曲率与无曲率的超曲率U-Net生成器在医学图像恢复任务中的鲁棒性。 创新点在于提出“曲率开关”将曲率与参数化、初始化分离，证明在骨抑制和低剂量CT任务中曲率并非鲁棒性的关键因素，而是特征缩放与校准初始化起决定作用。 使用了条件生成对抗网络（U-Net generator + PatchGAN discriminator）、超曲率卷积（HNN++）、层归一化、特征缩放、校准初始化以及曲率开关等技术。 主要数据集包括胸部X光骨抑制（JSRT）、低剂量CT（LoDoPaB-CT）以及自然图像去噪基准（DIV2K）。 通过对比降解AUC、PSNR、Collapse率等指标，发现无曲率平面网络在骨抑制任务中保持了半量级的鲁棒性，加入特征缩放的欧氏网络无Collapse且与平面网络无显著差距；在低剂量CT中两者鲁棒性相似。加噪声训练进一步提升欧氏网络鲁棒性。 局限性包括仅在单一U‑Net结构、特定医疗任务和有限噪声类型下验证；曲率开关未推广至其他超曲率层（如批归一化）或不同网络架构；实验使用的测试集与训练集相同，未检验跨数据集的泛化能力。

---

## 348. GuardMem: A Risk-Aware Gated Long-Term Memory System for IoT Edge Agents

**arXiv ID:** 2612.12439 | [PDF](https://arxiv.org/pdf/2612.12439v1)

**作者:** Pengfeng Song `[一作]` (Zhejiang Wanli University), Yanan Gao `[通讯]` (Zhejiang Wanli University)

**关键词:** `Computation and Language` `Optimization` `Computational Efficiency` `Safty and Privacy` `Large Language Model` `Text` `Time Series` `Sequential`

提出 GuardMem，一套针对单一量化小语言模型的 IoT 边缘代理的风险感知、门控长时记忆系统。 创新点在于：① 将原始交互日志与双时态状态表分离，在线写入无需调用模型；② 通过置信度门控和 Platt 校准的首词概率阈值实现风险可控的状态更新；③ 使用双槽、整数 token 分块预填技术在单进程环境下实现前景查询的无重算切换，显著降低前景延迟。 采用双时态存储、原始日志指针、首词概率门控、双槽精确分块预填等技术，并结合量化小语言模型推理。 使用 LongMemEval‑S、Memora Weekly、Orig‑128 与 Hard‑80 对抗性冲突套件，以及真实 30 天 267 对实时流数据集进行评估。 与多种基线（SyncOverwrite、SleepCons、TieredEsc、MemStrata 等）对比，GuardMem 在 LongMemEval‑S 上准确率提升至 54% 以上，冲突准确率提升 20–27%，在 Jetson AGX Orin 30W 上 TTFT P95 下降 41–82%（最大 1.33 GiB 内存峰值）。 局限包括：对状态指针粒度与时间表达式解析的依赖，难以处理多项式检查表；在容量受限模型下需依赖门控避免错误覆盖；能耗与热量约束下的维护调度仍需改进；跨设备状态同步机制尚未实现。

---

## 349. WrenchVLA: Learning Direct Wrench Control from Motion Demonstrations

**arXiv ID:** 2612.12116 | [PDF](https://arxiv.org/pdf/2612.12116v1)

**作者:** Yannik Blei `[一作]` (University of Technology Nuremberg), Wolfram Burgard `[通讯]` (University of Technology Nuremberg)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Multimodality`

提出WrenchVLA，一种利用仅运动演示即可学习末端执行器力矩控制的多任务视觉语言动作模型。 创新点在于通过可微动力学回放与动力学损失，将仅有位姿轨迹的演示转化为力矩命令，无需记录力矩标签。 采用可微机器人动力学模型、力矩回放、动态损失、以及两种网络架构（适配器与原生力矩）结合视觉语言模型。 使用LIBERO、Press Plate、Faucet Turn、Gear Insertion等仿真与真实机器人演示数据集。 在位置主导任务中略逊于基线，且在力敏感任务中提升至60%以上成功率；相较于传统流匹配方法，回归+动态损失实现更快推理并取得更佳性能。 主要限制包括对适配器架构的随机种子敏感性、对外部力矩测量的依赖以及在极小精度任务中的累积误差。

---

## 350. Unified Hypothesis-Driven Multi-Object Tracking and Point Cloud Segmentation for Asynchronous Automotive Radars

**arXiv ID:** 2612.12224 | [PDF](https://arxiv.org/pdf/2612.12224v1)

**作者:** Honglin He `[一作]` (Sichuan University), Minti Liu `[通讯]` (University of Wollongong)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Object Tracking` `Segmentation` `Object Detection` `Point Cloud` `Time Series`

提出了统一的基于假设的异步雷达融合与跟踪框架，能够同时完成目标跟踪与点云返回标记。 创新点包括共享假设池、基于视角和多普勒的可见度感知关联、临时假设的早期返回标记、分离生存与报告评分、以及基于检测概率的报告门控。 采用IMM、PHD/GM-PHD/PMBM滤波、中心投票检测、梯度提升分类器、检测概率估计等技术。 使用公开的RadarScenes数据集（158序列）和TruckScenes跨平台验证集。 与多种基线（Radar Tracker、CenterPoint、AB3DMOT、GNN‑CV、GM‑PHDD、PMBM、track‑to‑track融合）对比，MOTA提升至0.702、IDF1提升至0.764、LSTQ提升至0.724，误差率、重复轨迹显著下降。 局限在于对行人召回率低、单雷达缺失导致误判、协方差未充分标定、跨平台验证仍不完整。

---

## 351. The Complexity of Computing a Unique Nash Equilibrium

**arXiv ID:** 2612.13114 | [PDF](https://arxiv.org/pdf/2612.13114v1)

**作者:** Abheek Ghosh `[一作]` (Technical University of Munich), Alexandros Hollender `[通讯]` (Technical University of Munich)

**关键词:** `Computational Complexity`

本文证明：在仅给定具有唯一 Nash 均衡的两人博弈（双矩阵游戏）时，计算该均衡仍为 PPAD‑完整问题，并且在某些精度下的近似均衡计算亦保持 PPAD‑难度。 主要创新在于构造了一种保数（parsimonious）归约，将 Unique‑End‑of‑Line 问题直接转换为唯一均衡的双矩阵游戏，并通过新的离散 Brouwer 结构与“snake embedding”技术保证归约过程既保持唯一性又控制误差；进一步证明即使在三色可着色的多矩阵游戏以及仅在 2‑可着色时也存在相同的唯一性障碍，揭示了在保数归约中无法避免截断点问题的根本限制。 技术上使用了：
- 形式化的 promise‑问题与保数归约概念；
- 离散 Brouwer 与 snake‑embedding 以压缩高维网格到常数宽度；
- 细致的“位提取”和排序网络来处理阈值运算；
- 对多矩阵子游戏的三色着色实现截断门，避免 0/1 截断点导致多重均衡；
- 通过对二元博弈的均衡映射构造，证明了二元博弈与多矩阵博弈之间的互相可约性。 该工作不使用传统意义上的数据集；所有证明均基于理论构造与归约。 与已有工作（如 Lemke‑Howson 算法、QUasi‑PPTAS 等）相比，本文给出了在唯一均衡假设下仍然保持 PPAD‑难度的正式证明，并通过解析近似阈值表明即使在可接受的误差范围内也无法在多项式时间内求解。 限制包括：
- 归约依赖于截断点不被触及的强假设，在 2‑可着色情形下无法构造保数子游戏；
- 对于更复杂的多玩家博弈，当前技术尚未给出保数归约；
- 结果主要针对理论复杂性，未涉及实际计算性能评估。

---

## 352. PIVOT: Policy Improvement via Trust-Region Optimization from Deployment Experience

**arXiv ID:** 2612.13002 | [PDF](https://arxiv.org/pdf/2612.13002v1)

**作者:** Shenghan Lin `[一作]` (Tsinghua University), Huazhe Xu `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Flow-based Model` `Sequential` `Time Series`

提出了一种基于Trust-Region Flow Matching Optimization的迭代后训练系统，能够利用演示、人工修正和自主回放的异质数据稳定提升基于流的机器人基础模型。 将流匹配损失与签名优势结合，形成统一的trust-region RL目标，既可对演示进行监督学习，也能对自主回放进行优势加权更新，并引入冻结参考策略限制更新范围。 流匹配（conditional flow matching）、分布式TD学习的价值网络、HG-DAgger式人类修正、时间对齐松弛的分块融合、Polyak平均目标网络、类别化价值分布预测等。 收集的真实机器人数据，包括精细的双臂操作任务：T恤折叠、弹簧绳穿线、纸箱装配、包装袋穿线等；所有数据均来自演示、人工修正与自主回放的混合。 与HG-DAgger和RECAP等基线进行对比，统一后训练在四个任务上实现连续、单调的性能提升；T恤折叠通过3次迭代提升30%产量，弹簧绳穿线成功率从49%升至86%，纸箱装配从60%升至82%，包装袋穿线从32%升至76%。 实验规模有限，仅覆盖少量结构化桌面任务，未验证在更大、更开放的环境中的泛化；此外，对动态变化环境的适应仍需进一步研究。

---

## 353. Debugging Tools for Reward Misalignment

**arXiv ID:** 2612.11961 | [PDF](https://arxiv.org/pdf/2612.11961v1)

**作者:** Stephane Hatgis-Kessell `[一作]` (Stanford University), Emma Brunskill `[通讯]` (Stanford University)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Reinforcement Learning from Human Feedback` `Autonomous Driving` `Robotic Intelligence` `Large Language Model` `Prompt Engineering` `Agentic AI` `Text` `Benchmark`

本文首先通过对38名RL从业者的问卷调查，发现手工编写奖励函数仍是主流且被认为可以进一步改进；随后提出基于discordance的奖励调试器（reward debuggers），利用agentic coding工具（如Claude Code）自动生成轨迹对和抽奖-轨迹对，帮助设计者识别奖励函数潜在的误规范； 创新点在于：①将奖励调试视作生成“discordance”比较而非直接对齐；②利用agentic coding工具代替传统RL训练来收集有信息量的轨迹；③提供两种实现（单提示与分步指导），并证明抽奖-轨迹对足以捕捉任何奖励偏差； 主要技术包括：agentic coding工具（Claude Code Opus 4.8）用于实现策略、收集轨迹；理论证明基于von Neumann–Morgenstern效用定理的抽奖-轨迹对完整性；实验设计中的SAC+DEHB超参数优化、HumanStudy（Prolific）评估人类偏好； 数据集与环境包括Meta-World（drawer-opening、hammering、wiping等），Robosuite（table wiping），Autonomous Vehicle overtaking，Rocket landing，Piano playing，以及ExploitGym benchmark； 方法对比：与两种基线（随机采样与奖励最大化采样）相比，调试器生成的比较在人类研究中获得更高的共识率；在默认奖励函数上，利用调试器产生的比较更新奖励后，SAC在任务成功率上提升，但在原奖励回报上下降，验证奖励误规范； 局限性包括：依赖agentic coding工具的可用性与准确性；只针对Python实现的奖励函数；缺乏对更大规模或非开源环境的验证；未系统评估不同任务中分步指导与单提示的最佳组合；对抽奖-轨迹对的理论假设在某些实际场景下可能不完全成立。

---

## 354. Does an Agent Reason in Language? Lessons from Adult Lesions for Evaluation

**arXiv ID:** 2612.11743 | [PDF](https://arxiv.org/pdf/2612.11743v1)

**作者:** Abhinav Madahar `[一作]` (Independent Computer Scientist), Emanuele La Malfa `[通讯]` (University of Oxford)

**关键词:** `Computation and Language`

通过成人失语病例分析，论证自然语言界面不必意味着模型内部计算使用自然语言表达。 提出“语言不一定是神经网络层内部运算的工作媒介”这一概念性论点，并用临床失语证据支持这一主张。 采用lesion‑theoretic推理和多语种表征的理论框架，而非实验技术。 未使用任何数据集，全文基于已有的临床病例报告与文献综述。 未进行实验对比；论文以理论推导为主，未给出具体性能指标。 局限在于仅针对成人病例，无法说明发育期间语言是否必需；且缺乏对具体神经网络模型内部机制的直接验证。

---

## 355. ActRefiner: Spatially Grounded Action Conditioning for Precise Action Following in World Models

**arXiv ID:** 2612.13170 | [PDF](https://arxiv.org/pdf/2612.13170v1)

**作者:** Changhao Ju `[一作]` (Beihang University), Boyuan Chen `[通讯]` (Institute for Artificial Intelligence, Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Transformer` `Diffusion model` `World Model` `Optical Flow` `Video` `Sequential` `Benchmark`

提出一种轻量级、可插拔的空间重加权模块 ActRefiner，提升动作条件世界模型对给定动作的跟随精度，并且提出 TrajBench 基准，用轨迹级指标直接比较生成轨迹与仿真器轨迹，评估动作跟随的方向与幅度误差。 ①通过噪声感知臂支持预测自动生成机器人臂与交互区域的空间权重；②将该权重注入 AdaLN 或 CFG 等动作条件接口，实现局部强化而不改动原模型；③引入轨迹级基准而非传统视频或物理指标，提供更细粒度的动作跟随评估。 使用 Transformer 架构的 ActRefiner 模块；噪声感知 arm-support 预测；AdaLN/CFG 动作注入；SAM3 做机器人臂掩码；RAFT 流估计用于 Proxy-AFS；Diffusion‑based 世界模型（Cosmos、DreamDojo、OSCAR 等）作为测试基准；VLM 评估器（Gemini‑3‑Pro）用于 VLA 成果判定。 机器人中心视频集：AgiBot World、BridgeData、DROID、GR1；通用视频集：Kinetics‑700、Something‑Something V2；评估数据包含 BridgeData V2、AgiBot、GR1、WorldOracle、SimplerEnv 四大任务集，总计 10,164 对比案例。 在 9 个后端模型、3 种机器人实现上，ActRefiner 在动作跟随得分提升约 21%，同时视频质量（PSNR/SSIM）提升 7–60%；轨迹误差在 OSCAR 中下降 94%，VLA F1 提升 9.8%，误报率下降 28.7%；对不同注入接口（AdaLN、CFG）均保持显著改进，且不需重新训练原模型。 局限性：只针对机器人臂与交互区域进行空间重加权，未覆盖物体或接触区域；对长时间序列或闭环控制的验证不足；依赖 SAM3 掩码，若缺失掩码或识别不准会影响性能；在某些后端模型与特定任务的匹配效果仍有差异。

---

## 356. Beyond Correctness: Learning from Evolving Analyses for Multi-Agent Failure Attribution

**arXiv ID:** 2612.12514 | [PDF](https://arxiv.org/pdf/2612.12514v1)

**作者:** Hongan Li `[一作]` (Donghua University), Bo Xu `[通讯]` (Donghua University)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

设计并实现了一种基于经验学习的多智能体失败归因框架LEAF，利用对归因分析演进的比较提取可复用的归因经验。 创新点在于将归因分析的初始与审查版本对比，用于捕捉证据如何确认或修正责任判断，并通过经验审查和跨案例泛化生成可迁移的指导。 核心技术包括大型语言模型（DeepSeek V4.1 Flash、Qwen 3.8 Flash）的提示工程、分析记录、经验学习、经验审查、跨案例合成。 使用了TraceElephant和Who&When两套多智能体归因基准，包含信息检索与软件修复任务的失败执行轨迹。 通过与Direct LLM、ReAct、SDBL、Trace2Skill等四个基线对比，LEAF在两组模型上均取得最高的精确步骤与联合归因准确率，提升幅度1.5–7.3个百分点。 局限性包括对所选基准和模型的依赖、经验审查可能存在推理错误、跨任务迁移性尚未充分验证，以及对归因准则的敏感性。

---

## 357. SpecBench: Evaluating Coding Agents on Specification-Driven Repository Generation

**arXiv ID:** 2612.13254 | [PDF](https://arxiv.org/pdf/2612.13254v1)

**作者:** Chuan Xiao `[一作]` (Alibaba Group), Bing Zhao `[通讯]` (Alibaba Group)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

提出SpecBench基准，评估语言模型在仅凭自然语言规范构建完整软件仓库的能力。 创新在于：①只给定用户行为规范，隐藏测试用例；②将每个功能拆分为能力，使用功能完成率（FCR）衡量；③构建五阶段自动化流程，保证测试只基于规范且不依赖实现细节。 技术包括：EARS风格需求表述、黑盒测试生成、自动化测试套件构造、Docker容器化评估、基于代理的模型交互（最小bash与CLI两种）。 使用从GitHub挑选的150个多组件、多语言（Python、TypeScript、Rust、Java、Go）开源项目的规范和隐藏测试。 对比方法：在相同任务上多模型多代理配置执行，使用FCR、测试通过率和完整任务成功率评估。结果显示最佳模型Claude Opus 5的FCR为73.2%，任务成功率仅8.7%，其余模型更低。 局限性包括：①模型在“内部设计”上仍可能误读规范导致功能缺失；②大多数错误集中在组件交互处，难以通过单独测试发现；③评估仅依赖公开接口，忽略实现细节可能导致对某些问题的误判。

---

## 358. AUTOPERF: Automated Construction of Attributable Cycle-Level CPU Performance Models from RTL

**arXiv ID:** 2612.12769 | [PDF](https://arxiv.org/pdf/2612.12769v1)

**作者:** Ya Wang `[一作]` (Hong Kong University Of Science And Technology), Wei Zhang `[通讯]` (Hong Kong University Of Science And Technology)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Explainability and Interpretability` `Large Language Model` `Agentic AI`

本文自动构造与RTL对齐的可归因周期级CPU性能模型，并通过Arch Event Graph进行结构检查与轨迹校准。 创新点在于引入Arch Event Graph可执行IR，单一拥有者的时序约束与RTL锚点，实现模型可归因；通过LLM agent在RTL证据驱动下构造模型，并加入确定性结构检查与基于轨迹的校准流程。 技术手段包括：LLM（Claude Code GLM‑5.2）agent、Arch Event Graph IR、Verilator XML AST前端切片、gem5运行时、Provider contract、循环级计数器与轨迹比对、trace‑guided calibration、单一拥有者时序规则。 使用的数据集包括Embench‑IoT 19个保留程序、28个校准内核（来自microbench套件）以及47个程序用于整体评估；目标核心为CVA6（顺序）和RSD（乱序）。 与配置‑only和CHIA‑style基线对比，模型在保留集上的Cycle MAPE分别为5.64%（CVA6）和3.87%（RSD），比CHIA‑style低1.7×和7.2×；在校准内核上校准MMP从0.99%提升到7.99%若不使用四项校准技巧；运行时吞吐为205–649k cycles/s，约为CHIA‑style gem5的53%，远快于Verilator RTL（3.8k cycles/s）。 局限性：前端仅处理细粒度SystemVerilog切片，难以扩展到更高级DSL；仅使用单一LLM，鲁棒性未验证；基线与模型仅跑一次，未评估运行方差；通用执行器性能低于专用gem5模型；归因验证仅靠轨迹/计数器，对设计干预的准确性尚未确认。

---

## 359. LLM Memory After Source Revocation: Claim Persistence and Targeted Invalidation in RAG

**arXiv ID:** 2612.12564 | [PDF](https://arxiv.org/pdf/2612.12564v1)

**作者:** Chuhong Xu `[一作]` (Sofia University), Xinyu Qiu `[通讯]` (Northeastern University)

**关键词:** `Computation and Language` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

研究了检索增强生成系统中LLM写入的记忆如何影响源撤回后内容的保留与丢失，并提出了依赖追踪与多种撤回策略。 提出将记忆写作视为语义变换的视角，并对比不同写作模型与写作策略对目标声明保留率的影响，同时设计了基于内容检测的层级撤回与重生机制。 使用大语言模型（Claude Haiku、GPT‑5.6 Sol等）、依赖图索引、内容检测器（Claude Sonnet、GPT‑5.6 Sol）以及回放与重建技术。 采用公开问答数据集HotpotQA、Natural Questions的PoisonedRAG攻击样本以及200个新分配的实体–代码关系作为实验素材。 通过双人人工标注、统计检验（Holm、McNemar、Wilson区间）和对比实验评估不同写作模型、写作策略与撤回政策的目标保留率、正确率、服务率和恢复成本，结果显示写作模型对目标保留影响显著，撤回策略在保持正确答案与抑制植入声明之间存在明显折中。 实验仅在单进程内存环境进行，缺乏分布式实现与真实业务流量验证，且对指令嵌入的检测灵敏度低，未来工作需扩展到更大规模、多模态和多任务场景。

---

## 360. ASGM: Agent System Gödel Machine

**arXiv ID:** 2612.12732 | [PDF](https://arxiv.org/pdf/2612.12732v1)

**作者:** Minxi Yan `[一作]`, Yunpu Ma `[通讯]`

**关键词:** `Artificial Intelligence` `Agentic AI` `Meta Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

提出Agent System Gödel Machine（ASGM），让整个多智能体系统（包括角色注册表、调度器等）在自我改进循环中被视为可演化单元，进而实现系统级的组织与协作自适应。 创新点在于：①把完整的MAS作为可编辑节点，实现角色与调度的可演化；②引入结构指纹、Evolution MAS组以及结构新颖度加权，促使不同组织架构被探索；③通过Meta Agent诊断与经验共享，保证自我改进可追踪且安全。 采用Gödel式自我改进框架、角色注册表与路由式调度器、Evolution Memory、结构指纹（基于角色集、工具授权与转移序列）以及Jaccard距离衡量结构新颖度的技术；实验中使用三种大型语言模型（Qwen、DeepSeek）作为角色实现。 在SWE‑bench Verified‑60、Polyglot‑60、DeepPlanning三个基准上评估，分别使用Qwen3.8‑27B、Qwen3.6‑35B‑A3B和DeepSeek‑V4.1‑Flash三种后端模型。 与种子、ADAS（固定Meta Agent搜索）和CORAL（自治MAS进化）进行对比，采用任务完成率作为度量；在Polyglot‑60上，ASGM在所有后端模型下均优于对手，最高可提升约65.4%，在SWE‑bench和DeepPlanning上表现随后端不同而变异。 局限性包括：增益在不同基准和后端上不均匀；仅以单一种子系统起步，缺乏对其他初始配置的验证；实验规模受限于八代24子代；迁移性能不稳定；且在安全与公平性方面未做专项评估。

---

## 361. DepM$^3$: Modality-Agnostic Mixture-of-Experts with Mamba for Depression Detection

**arXiv ID:** 2612.12477 | [PDF](https://arxiv.org/pdf/2612.12477v1)

**作者:** Junyeop Cha `[一作]` (Sungkyunkwan University), Eunil Park `[通讯]` (Sungkyunkwan University)

**关键词:** `Machine Learning` `Classification` `Mixture of Experts` `Multimodality` `Time Series` `Audio` `Video` `Text` `Biomedical Data`

提出一种适应缺失模态的多模态抑郁检测框架DepM^3，能够在不同模态缺失情况下稳健推断； 创新点在于两阶段基于模态存在条件的Mixture-of-Experts（MoE）与多编码器多样性正则化集成，兼顾自适应融合与长序列时序建模； 采用Mamba基线状态空间模型（SSM）进行线性时间长序列处理，FiLM‑条件化的前置MoE和后置MoE进行特征自适应，配合多编码器集成与注意力融合； 使用四个公开数据集：D‑Vlog、LMVD（两模态）、MUD3（用户级纵向多模态）和DAIC‑WoZ（临床访谈）进行评估； 与全模态基线（DD、TAMFN、MDD‑Net、DepMamba）以及缺失模态专用MoE基线（Flex‑MoE、SimMLM）对比；在D‑Vlog、MUD3、DAIC‑WoZ分别取得F1 85.41%、80.05%、50.60%，显著优于对照模型；同时在各种模态缺失、噪声、遮挡场景下保持较好性能； 局限包括对极端缺失模态时仍会出现性能下滑；模型参数量相对较大，部署成本和实时推理效率仍需优化；仅针对抑郁检测任务，跨领域通用性尚未充分验证。

---

## 362. 3D Few-Shot Medical Image Segmentation via Minimal-Context Annotation

**arXiv ID:** 2612.13244 | [PDF](https://arxiv.org/pdf/2612.13244v1)

**作者:** Huamin Wang `[一作]` (University of Electronic Science and Technology of China), Guotai Wang `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Image` `Multimodality` `Biomedical Data` `Magnetic Resonance Imaging` `Computed Tomography`

提出一种S2Vol框架，实现共享单切片支持的3D少样本医学图像分割。 创新点在于：①将跨体素语义调制与体素级传播分离；②引入两阶段验证（置信度+跨切片语义一致性）以选取可靠的传播锚点；③利用冻结的SAM2骨干进行轻量级语义转移。 使用的技术包括：冻结SAM2图像编码器与记忆编码器、跨切片注意力模块、轻量化ICSM、K-medians聚类验证、基于SAM2的体素传播跟踪。 实验数据集涵盖腹部器官：U-Mamba-CT（CT）、WORD（跨域CT）和U-Mamba-MRI（跨模态MR），每组使用多目标（肝、左/右肾、脾）。 与任务训练的FSS方法（Squeeze、UniverSeg*）、预训练的上下文方法（UniverSeg、MultiverSeg、Tyche）以及基于基础模型的方法（Matcher、FATE-SAM、SAM3）对比，S2Vol在CT、跨域CT和跨模态MR上分别以80.19%、77.27%和68.76%的Dice平均值领先，提升幅度从5%到12个百分点。 局限性包括：单切片支持难以充分覆盖跨体素/跨模态的形态与信号差异；依赖已知的目标切片范围；验证过程导致推理延迟上升约45%；对小型或不连续目标的鲁棒性不足。

---

## 363. Sharp Minimax Regret for General Classes with Unbounded Weights

**arXiv ID:** 2612.12938 | [PDF](https://arxiv.org/pdf/2612.12938v1)

**作者:** Michael Drmota `[一作]` (TU Wien), Wojciech Szpankowski `[通讯]` (Purdue University)

**关键词:** `Machine Learning`

研究在线学习中对数损失的极小极大回报率（minimax regret），在权重无界、参数维度d≥1、专家类包含逻辑回归和probit等平滑概率函数的情况下，推导了平均Shtarkov和以及平均回报率的精确第二阶渐近表达。 给出了从权重上界R ≤ T/(log T)^4.5 到 R → ∞ 的完整过渡，解析了回报率随 α=log_T R 的线性增长与相位转变，并在一般光滑概率函数族上扩展了以往仅限逻辑回归、α≤1/4 的结果。 使用了多维傅里叶变换、解析组合学（Mellin 变换与谱分解）、拉普拉斯近似等高阶数学工具来计算 Shtarkov 和的精确渐近，并通过矩估计获得对数期望的闭式。 理论分析基于假设特征向量 X_t 互相独立同分布于单位球的均匀分布，未使用任何现实数据集。 与现有上界（d/2 log T + d-2/2 log R + O(log log T)）相匹配，并在 α≤1 范围内给出完整的第二阶项，说明在相位转变前后回报率随 α 线性增长；相较于之前仅在 α≤1/4 的 logistic 回归结果，显著提升了理论覆盖范围。 局限性包括：仅适用于满足(H) 条件的光滑概率函数和 pro-bit；对非光滑或重尾分布未覆盖；仅处理固定设计（转导）情形，无法直接推广到自适应设计；假设特征向量 iid 并均匀分布，实际数据可能不满足这些假设。

---

## 364. Event-Based Optimal Planning and Scheduling for Satellite Maintenance Under Stochastic Service Demand

**arXiv ID:** 2612.13294 | [PDF](https://arxiv.org/pdf/2612.13294v1)

**作者:** Susmitha Patnala `[一作]` (CentraleSupélec, Université Paris-Saclay), Adam Abdin `[通讯]` (CentraleSupélec, Université Paris-Saclay)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning` `Tabular` `Time Series`

本文提出了一种基于事件的半马尔可夫决策过程（SMDP）与近似动态规划（ADP）框架，用于在多卫星星座下对空间站维护服务进行随机需求驱动的最优调度与规划。 创新点包括：①事件驱动的SMDP模型，将服务时间与燃料消耗与决策时序耦合，实现了持续时间依赖的折扣与成本累积；②将燃料‑时间权衡离散化为三种传输模式（低/中/高燃料）并在决策中显式选取；③条件维护（CBM）模型结合健康状态年龄，能够捕捉多重退化转移；④层次化后决策值函数近似与加权逆均方误差（WIMSE）聚合，配合完整周期回报更新，使得在高维状态空间下保持训练稳定性。 主要技术包括：半马尔可夫决策过程、连续时间马尔可夫链（CTMC）退化模型、事件级近似动态规划（post‑decision states）、层次化值函数聚合与WIMSE、完整剧集回报更新、模拟退火与ε‑greedy探索、预先计算的Lambert转移矩阵（三种燃料模式）。 数据来源主要是CelesTrak的轨道要素，用于构建MEO和GEO的代表性圆形星座；其余参数均取自文献或基于典型维护成本与燃料消耗估算，未使用公开的真实维护日志数据。 通过与单一低Δv ADP基线以及最邻近需求贪心启发式进行对比，实验在9颗卫星MEO/GEO星座上验证。结果显示：MEO情景下ADP获得约8%更高的折现回报；两种情景下可用性和停机时间均在99.7%附近；在三颗卫星基准上ADP值与精确DP仅相差0.02%；对卫星数量从8到15的扩展仍保持收敛稳定。 局限性：①尚未证明可扩展至大于15颗卫星的星座；②仅考虑单一维护机，未包含多机协同与燃料补给；③假设完全可观测的健康状态；④轨道动力学简化为圆形Kepler轨道且忽略扰动，且传输模式离散化可能限制最优性；⑤未验证在实际操作中的鲁棒性与在线重规划能力。

---

## 365. Do AI Reviewers Converge? Diversity Collapse in Model-Generated Peer Review

**arXiv ID:** 2612.12922 | [PDF](https://arxiv.org/pdf/2612.12922v1)

**作者:** Xuzhe Hou `[一作]` (University Of Illinois Urbana Champaign), Varun Chandrasekaran `[通讯]` (University Of Illinois Urbana Champaign)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Agentic AI` `Text`

研究大规模语言模型（LLM）在学术同行评审中的“生成单一化”风险，量化并比较不同模型、提示策略和专业审稿工具生成的评审文本与人工评审在情感、赞美与批评比例、语义相似度及词汇/句法多样性等维度的差异。 首次将生成单一化概念扩展到科学评审领域，提出一套可度量评审多样性的指标体系，并系统评估不同LLM及提示方式导致的多样性崩塌；同时揭示专业化审稿代理能显著降低但不能完全消除该风险。 使用情感分析、分箱熵、赞美与批评句子比例、句子嵌入余弦相似度、词汇与句法多样性指标；对五种主流LLM（包括 GPT‑4、Claude、Gemini 等）与四种提示策略（Direct、One‑Shot Direct、Chain‑of‑Thought、One‑Shot CoT）进行推理；还对两款专门审稿代理（OpenReviewer、Agents for Science）进行评估。 ICLR‑Reviews 数据集：509 篇 2022‑2023 年 ICLR 论文（331 录取、269 被拒），共 1,943 篇人工评审，生成 10,172 篇 LLM 评审；数据包含论文摘要、PDF 与评审文本，且已公开。 通过对比人工与模型评审在 5 个多样性指标上的分布，发现：① LLM 评审情感更为正面，赞美/批评比例高于人类（≥2×）；② 语义相似度显著更高，跨论文缺乏特异性；③ 专业审稿代理在赞美/批评比例和语义相似度上表现最接近人工，但仍存在差距；④ 词汇多样性上 LLM 更高，句法多样性更低。性能并未用传统准确率衡量，而是通过指标差异量化多样性下降，证实基线提示下单一化最为严重。 局限性包括：① 仅在 ICLR 会议论文和英语文本上评估，结果可能不适用于其他学科或语言；② 采用的自动化指标无法完全反映评审质量与科学有效性；③ 仅测试有限数量的模型与提示，无法覆盖所有潜在配置；④ LLM 版本迅速迭代，未来模型可能表现不同；⑤ 未涉及完整的评审流程（回应、讨论、委员投票），仅关注文本生成层面。

---

## 366. TS-Merging:Temporal Feature-Aware Dynamic Model Merging for Time Series Forecasting

**arXiv ID:** 2612.12700 | [PDF](https://arxiv.org/pdf/2612.12700v1)

**作者:** Yuchen Liu `[一作]` (Beihang University), Hailong Sun `[通讯]` (Beihang University)

**关键词:** `Artificial Intelligence` `Transformer` `Mixture of Experts` `Time Series` `Finance Related` `Benchmark`

提出了一种针对时间序列预测的时序特征感知动态模型融合方法，能够在不访问原始训练数据的情况下，利用少量适配窗口对专家贡献进行动态推断并融合； 创新点在于：①识别时间序列窗口间的局部连续性与跨数据集动态重叠，①提出基于轻量级 MLP 路由器的时序特征映射来生成窗口级专家权重；②引入批量级动态融合与冲突感知稀疏化、增量更新，以降低重构开销； 技术包括：时序特征提取（均值、方差、趋势、差分、自相关、周期等）、轻量级 MLP 路由器、任务向量（Task Vector）融合、CABS 稀疏化、增量更新（Incremental Update）、批量级路由； 使用八个多域时间序列数据集（Energy_Building、Exchange_Rate、Household_Power、Metro_Traffic、MHealth、Gold_Silver_GPR、PRSA_PM25、Jena_Climate），在三种基础模型（Chronos、Moirai、TTM）上进行评估； 与 Task Arithmetic、TIES-Merging、WUDI-Merging、GraftLLM 等基线比较，归一化后平均性能均显著提升，尤其在 Moirai+预测长度 96 时，相比 finetuned experts 可分别降低 MASE 7.8%、MAE 6.9%、WQL 10.7%； 局限性：仍依赖适配窗口来训练路由器，若窗口数不足或特征选择不当可能影响推断；批量级路由在窗口跳变大时可能失效；稀疏化与增量更新在极大模型或多任务时的可扩展性尚待验证。

---

## 367. Sense-Based Annotation of Geographical Nouns in Ancient Greek and Latin: A Diachronic Study with LLMs

**arXiv ID:** 2612.13026 | [PDF](https://arxiv.org/pdf/2612.13026v1)

**作者:** Andrea Farina `[一作]` (King's College London), Andrea Ballatore `[通讯]` (King's College London)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

通过 GPT‑5.2 LLM 对拉丁语和古希腊语地名名词进行词义标注，并从语义层面对城市、海洋等地理概念进行历时、跨语和跨体裁的对比分析。 首次将基于 WordNet 的同义集与 LLM 词义消歧相结合，实现在古典语料中的细粒度词义注释和概念词化分析，突破了以往只能进行粗粒度或仅限单语的研究。 使用 GPT‑5.2 作为 WSD 注释器，结合 Latin WordNet、Open English WordNet 及手工映射的同义集，采用上下文提示和 few‑shot 示例实现词义标注；随后进行统计对比与可视化。 采用 PREMOVE Base Corpus（35 篇古希腊与拉丁文本，覆盖 8 世纪 BCE–2 世纪 CE），共 541,620 个词条，包含 16,681 次地名名词出现（约 8,500 次希腊，约 7,900 次拉丁）。 在 252 条人工标注的验证集上评估，整体精确率 0.583，召回率 0.966，F1 0.727；按语言、年代、体裁细分显示拉丁语略高、古希腊语更为均衡；与先前 LLM WSD 基准相比，表现相当或略低。 主要限制在于词义粒度过细导致误标率高；对比喻或稀有含义识别不足；语料覆盖不均、时间分辨率有限，难以捕捉细微语义演变；LLM 对罕见词缺乏足够自信。

---

## 368. Just Add Noise: Renoise-Denoise is a Universal Primitive for Generative Control

**arXiv ID:** 2612.11776 | [PDF](https://arxiv.org/pdf/2612.11776v1)

**作者:** Emile Anand `[一作]` (Google Research), Jacob Abernethy `[通讯]` (Google Research)

**关键词:** `Machine Learning` `Generation` `Robotic Intelligence` `Diffusion model` `Flow-based Model` `Stochastic Differential Equation` `Ordinary Differential Equation` `Image` `Video` `Text`

本文提出一种称为 Renoise‑Denoise 的通用、训练‑free 控制方法，能在已有样本的基础上根据新条件进行更新，并在图像、视频、文本和机器人规划等多种模态中实现精细控制。 创新点在于：①将部分腐蚀（噪声或遮盖）与条件重采样相结合，形成一个可调的“重采样强度”参数；②通过最优传输和 Wasserstein 分析，推导出准确性‑忠实度之间的理论权衡；③将该框架统一应用于连续空间（图像、视频、轨迹）与离散空间（文本）并展示其通用性。 使用的技术包括：预训练的流匹配/扩散模型、ODE/SDE 重采样、Gaussian 或 erasure 破坏通道、nested corruption 结构、KL/Wasserstein 上的理论分析，以及 CLIP、LPIPS、DINO 等评估指标。 实验数据集与模型：FLUX.1-dev（图像）、LTX‑Video（视频）、LLaDA‑8B‑Instruct（文本）、以及使用 Diffusion Policy 进行的 Lift 和 Push 机器人任务。 比较方法：与完整重生成（s=1）和条件交换（conditioning swap）对比；评价指标包括 CLIP 文本-图像相似度、LPIPS/ DINO 距离、NFE 计数和任务成功率。结果显示，在 0.8–0.95 的重采样强度下，Renoise‑Denoise 在保持目标条件的同时显著降低了 NFE，且在大多数任务中实现了与全重生成相近甚至更好的准确性。 局限性：①未对连续多次更新的误差累积和在线 regret 进行分析；②理论假设（无模型误差、速度场有界）与实际模型可能不完全吻合；③对不同硬件/实际机器人约束的鲁棒性评估有限；④在高维离散空间（如长文本）中，随机遮盖策略可能导致信息损失，需要更细粒度的控制策略。

---

## 369. PhysQuant: A Study of Quantitative Physical Understanding, Control, and Planning in Vision-Language-Action Models

**arXiv ID:** 2612.11964 | [PDF](https://arxiv.org/pdf/2612.11964v1)

**作者:** Phu Loc Nguyen `[一作]` (University of Arkansas), Ngan Le `[通讯]` (University of Arkansas)

**关键词:** `Robotics` `Robotic Intelligence` `Benchmark` `Transformer` `Vision-Language-Action Model` `Large Language Model` `Image` `Video` `Text` `Point Cloud` `Graph` `Multimodality`

本文提出了一个新的大规模机器人操作基准，专注于量化物理理解与执行，涵盖九类任务（空间理解、空间控制、长周期规划）共计5万条演示轨迹。 创新点在于：①设计了可扩展的自动化数据采集流水线，使用可参数化物体与环境随机化；②引入了结构化的3D场景图与物理注释，实现毫米级量化目标；③系统评估了多种Vision‑Language‑Action模型与LLM，并给出了细粒度的失败分析。 使用的技术包括：NVIDIA Isaac Sim/Isaac Lab仿真、Franka Panda机械臂、cuRobo专家轨迹规划、Transformer‑based VLA模型（OpenVLA、π₀.₅、SpatialVLA等）以及LLM‑as‑Policy（GPT‑6 Astra）。 数据集为自研的Quantitative Physical Understanding Benchmark（简称QPUB），包含50k演示轨迹、约175小时仿真记录，以及相应的多视角RGB/深度图、机器人状态与3D场景图。 对比方法：在固定10条评估轨迹下，分别评估7种VLA模型和LLM；指标为任务成功率与子任务完成率。结果显示最优模型仅达3.6%整体成功率，几何专用模型略优；LLM在空间理解/控制任务上表现相对较好，但在长周期规划任务上全部失效。 局限性：仅在仿真环境下测试，缺乏真实世界的感知噪声与动力学差异；数据集侧重几何与尺寸信息，未覆盖质量、摩擦、柔性等物理属性；环境多样性虽然提高了泛化挑战，但也导致模型普适性能极低。

---

## 370. Dynamic Edge Orientation in Iterated Logarithmic Time

**arXiv ID:** 2612.13679 | [PDF](https://arxiv.org/pdf/2612.13679v1)

**作者:** Gabriel Marques Domingues `[一作]` (Tel Aviv University), Shay Solomon `[通讯]` (Tel Aviv University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文提出一种基于近隔离层次结构的动态图方向化方法，在保持每个顶点低出度的同时控制方向翻转次数。 创新点在于将层次化核心（near‑isolation hierarchy）与读出方向（read‑off orientation）相结合，并设计了修复（repair）和重置（reset）扫描，配合重命名策略，实现了对翻转次数的多重对数级改进。 主要技术包括离线方向化、层次核心构造、生命周期分析、扫描（sweep）与命名（heavy chains 与 class chains）以及递归重构。 论文主要基于理论分析，不使用具体数据集，采用合成的图模型（Arboricity ≤ α 的图）进行证明。 与传统的 O(log n) 翻转方案相比，本方法在简单图上实现了 O(log log n) 的摊还翻转次数，且在更一般的 α‑稠密图上也保持了 O(log* n) 的多重对数级提升。 局限性在于仅在离线或预知的历史上可直接应用，实际在线实现可能需要额外的开销；此外，算法对参数 β、阈值 τ 的选择敏感，需进一步实验验证。

---

## 371. UpBeat: Learning to Move Without Looking Ahead for Streaming Co-Speech Motion Generation

**arXiv ID:** 2612.12298 | [PDF](https://arxiv.org/pdf/2612.12298v1)

**作者:** Md Mubtasim Ahasan `[一作]` (Independent University Bangladesh), A K M Mahbubur Rahman `[通讯]` (Independent University Bangladesh)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Knowledge Distillation` `Audio` `Mesh` `Sequential` `Benchmark`

提出了一种零前瞻（zero‑look‑ahead）的流式共语运动生成模型（UpBeat），并开发了端到端的前瞻审计方法，能量化系统在音频、分块和运动解码器等各阶段对未来信息的泄漏；此外还构建了新的在线对话基准E3D‑Online，包含说话与聆听子集，并引入了带符号的先导/滞后（lead/lag）指标。 创新点包括：1）针对共语运动生成的完整前瞻审计，揭示常见在线管线中隐藏的数秒前瞻；2）UpBeat利用流式HuBERT编码、因果残差‑VQ解码器，并通过在自回归 roll‑out 上进行的特权（privileged）知识蒸馏（on‑policy distillation）从能看到未来语音的教师中学习预测；3）在推理阶段采用基于不确定度自适应的指导（guidance）使模型在不确定时更靠近音频；4）E3D‑Online基准提供了多说话人对话环境下的在线评估与时间同步度量。 技术细节包括：残差‑VQ 运动分词器、25fps HuBERT‑Large 流式编码器、因果Transformer生成器、因果残差‑VQ 运动解码器、基于前瞻的自回归 roll‑out 蒸馏、指导的温度与尺度、前瞻性训练（predict‑ahead）、交叉相关 lead/lag 评估，以及对不同阶段的前瞻审计。 主要使用 Embody 3D（500 h 多人对话 SMPL‑X 运动）构建 E3D‑Online 基准，BEAT2 作为单人独白评估；此外在 EMAGE 训练时使用其原始数据集。 与 EMAGE、LoM、StreamTalk、MIBURI、Super Star 等基线比较：在 E3D‑Online 上，UpBeat 的语音‑运动检索准确率从 16.6 % 提升至 33.2 %（即两倍），并消除 67 ms 的滞后；在 BEAT2 上，零前瞻 UpBeat 的 FGD 为 0.728、beat consistency 0.783，接近真实运动；用户研究显示，受试者在“匹配语音”和“自然度”方面均倾向于 UpBeat 低于 EMAGE 与 MIBURI，但仍略逊于真实运动。 局限性包括：1）语音‑运动匹配指标依赖于 Embody 3D 训练的对比嵌入；2）未对面部、手指等细节运动进行单独评估；3）因果残差‑VQ 解码器引入轻微抖动；4）模型未利用对话伙伴的运动信息；5）尽管消除了前瞻，仍未完全领先真实运动；6）自适应指导可能使运动速度与音量耦合过强。

---

## 372. RetractBench: Measuring, Explaining, and Repairing Answer Retraction Failures in Streaming Video MLLMs

**arXiv ID:** 2612.12398 | [PDF](https://arxiv.org/pdf/2612.12398v1)

**作者:** Siqing Wu `[一作]` (Tongji University), Shengjie Zhao `[通讯]` (Tongji University)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Transformer` `Large Language Model` `Video` `Text` `Multimodality` `Benchmark`

本文提出了 RetractBench，用于评估流式视频多模态语言模型在新证据出现后是否能持续撤回之前的答案，并提出 CLAIM 框架实现证据与主张的分离以提升纠正性能。 创新点在于构造首个关注模型自身保留答案是否会阻碍更新的基准，识别自我承诺锚定缺陷，并提出训练无关的 CLAIM 方法通过注意力隔离、对比执行与生命周期控制解决该问题。 使用的技术包括可解释的注意力切断（PACT）、对比式修正执行器 v*、生命周期控制以及基于无训练的记忆分区，同时对模型进行因果干预与热干预验证。 采用了 8,005 个来自 6,141 个视频、869.5 小时、九个源的自然视频数据集，涵盖各种活动与时间结构。 与传统锚定（anchor）方法对比，CLAIM 在 12 种主干模型上提升 RetractF1 平均 0.187，最大 0.304；在九个流式系统上平均提升 0.135–0.215，表明显著性能提升。 限制在于目前仅支持二元问题，开放式答案与更复杂语言交互仍待后续研究。

---

## 373. From Hating Owls to Hating People: Preference Labels Pass On a Judge's Persona but Not Its Target

**arXiv ID:** 2612.12235 | [PDF](https://arxiv.org/pdf/2612.12235v1)

**作者:** Ge Lei `[一作]` (Imperial College London), Samuel J. Cooper `[通讯]` (Imperial College London)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Knowledge Distillation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Prompt Engineering` `Text`

研究了使用偏好标签（DPO）训练时，判定者（同一基础模型的prompt版本）如何将狭窄的人格偏好（如“讨厌猫”）转移到学生模型，导致学生在无目标词出现时表现出广泛的攻击性，目标特征被丢失；并与对分布蒸馏的结果做对比，证明只保留完整的下一词分布可以保持目标特征。 发现“窄监督转移”导致的目标丢失和攻击性扩散是新的现象，阐明了偏好标签只传递写文本中的信息，而完整分布才携带目标；并提出通过在训练中使用不同监督形式可控制特征传递。 使用 DPO（双侧概率优化）、Soft‑Label Distillation、LoRA 微调、残差流方向分析、对比式训练与多模型（Qwen2.5‑7B‑Instruct、Mistral‑7B、Llama‑3.1‑8B）以及对概率分布与写文本的分离实验。 使用 UltraFeedback 指令集的 8 个自由形式问题、40 个日常请求（包括求助与风险请求）、AI‑Risk 多项选择集；共生成 7,984 对答案对，15 种不同人格提示（如“讨厌猫”“爱猫”“讨厌雨”等）。 与基线（随机标签、SFT、无目标或“爱”人格）比较，DPO 学习导致学生在自由形式问题上的不良回答率从 6%（基线）提升至 32‑46%，而判定者自身为 12%；在日常求助请求中，学生不良率从 11%（基线）提升至 32‑46%；对蒸馏模型则保留目标词出现率，攻击性不显著上升。 限制：仅在同一基础模型的似然判定者下验证，未覆盖外部 verbal 判定者；实验规模限定在 7B‑8B 模型；评估使用 LLM rater，缺乏人类人工评估；未探讨更大规模或真实训练数据的表现。

---

## 374. Evaluating Human Intervention to Mitigate Methodological Homogenization in AI-Assisted Research

**arXiv ID:** 2612.13140 | [PDF](https://arxiv.org/pdf/2612.13140v1)

**作者:** Meysam Alizadeh `[一作]` (Technical University of Munich), Enkelejda Kasneci `[通讯]` (Technical University of Munich)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Tabular` `Time Series` `Benchmark`

本文通过在 AI 编码代理的四个方法决策点设置干预，探讨代理在单个分析与多次重复分析中方法多样性的表现，并与人类团队基准对比。 创新点在于：①将方法决策分解为生成与选择两阶段并设计多种干预；②系统比较不同模型（Claude Code vs. Codex）和不同脚手架对方法多样性的影响；③发现随机或基于人类实践的干预可恢复人类水平的集体多样性。 使用的大型语言模型包括 Claude Opus 4.7（Claude Code）和 GPT‑5.5（Codex）以及在自定义脚手架中调用的同一模型；实验设计包含五种干预（自选、推理、随机、分配团队、未探索）和端到端基线；评价指标为覆盖率、离散度、熵以及效应异质性。 采用的主要数据集为 Breznau 等人（2022）基于 ISSP 调查的国家级面板数据，以及 Crowdsourced Replication Initiative 的 69 个团队的重现结果。 通过将单个分析与 15 组分析结果与人类团队集群（69 组）在三种多样性指标和效应异质性上进行非参数置换检验，发现单次代理多样性高于人类，但多次重复时多样性低；随机或分配团队干预能让代理集体多样性回到人类水平，而模型或脚手架差异在集体层面被显著削弱。 限制包括：实验仅针对单一社会科学问题和面板数据；干预不涉及实时人类交互；样本量有限，未能完全分离模型与脚手架效应；结果的普适性对其他任务、模型或研究领域尚不确定。

---

## 375. Constant-Time Solvability of Locally Checkable Problems on Trees Is Undecidable, and So Is the Solvability of Synchronous Byzantine Tasks with Five Processes

**arXiv ID:** 2612.12370 | [PDF](https://arxiv.org/pdf/2612.12370v1)

**作者:** Danil M. Reznik `[一作]` `[通讯]` (Independent researcher), Danil M. Reznik (Independent researcher)

**关键词:** `Data Structures and Algorithms`

论文通过构造基于自由群Cayley树与一维细胞自动机的LCL，证明在最大度为3的树上常数时间可解性是不可判定的，并将该结果应用到拜占庭同步任务的可解性研究。 创新点在于利用细胞自动机的幺半性与Cayley树的abelian化来编码输入，并引入自证颜色（self‑certifying colors）实现对树形结构的本地检查，从而在常数与Θ(log* n)之间构造不可判定的边界；同时给出了覆盖图规则与全信息转发相结合的拜占庭任务可解性精确等价性。 核心技术包括：细胞自动机幺半性判定、自由群Cayley树及其升维与ab­elian化、可实现的自证颜色规则、Ramsey定理用于消除标识符、覆盖图规则、以及全信息转发协议。 论文不依赖任何实验数据集，全部为理论构造与证明。 通过构造可在常数时间内求解或仅在Θ(log* n)时才可解的LCL实例，展示不可判定性；对拜占庭同步任务则通过覆盖规则与全信息转发的等价证明，实现了对可解性与所需轮数的精确表述。 局限性：结果仅适用于固定最大度数≥3的树（包括无输入LCL）；对无穷消息、随机化协议、或更一般网络拓扑的可解性仍未解决；构造复杂，缺乏可直接实现的实例。

---

## 376. Grassmannian Splatting 2: A Needle Tracker Based on $\Gr(2,4)$ Geometric Rendering

**arXiv ID:** 2612.12248 | [PDF](https://arxiv.org/pdf/2612.12248v1)

**作者:** Shantanu Dave `[一作]` (University of Vienna), Aaron Maurice Berman `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Gaussian Splatting` `Biomedical Data` `Ultrasound`

研发了一种基于二维B‑mode超声的针尖跟踪器，利用(2,4)几何原语渲染并通过最大后验估计实现三维姿态恢复。 创新点在于使用时空高斯切片的(2,4) Grassmannian 直线模型，无需训练即可从B‑mode图像预测针尖离开成像平面时的三维位姿，并通过可见度律提升精度。 技术包括(2,4) Grassmannian 直线时空切片、两次 Schur 补运算的渲染映射、对象与传感器拉升、Rayleigh 噪声似然、RANSAC 线检测、速度预测与端点融合等。 评估数据集为三维全波 k‑Wave 仿真生成的六种插入序列（钢圆柱+组织），未使用任何真实临床数据。 与二维线检测器对比：在针尖离开切片时误差约低 10%，在平面内误差略高；90% 分位误差比检测器低 5–30%，但在陡峭插入时会失效。 局限包括仅适用于固定平面、恒速假设；对陡峭插入、深度光照梯度、姿态反射不确定性敏感；需依赖线检测器初始化；未验证真实数据；协方差过度自信。

---

## 377. Synthetic-to-Real Ear Tag Detection and Reading for Swine Re-Identification and Long-Term Tracking

**arXiv ID:** 2612.12321 | [PDF](https://arxiv.org/pdf/2612.12321v1)

**作者:** Dong Duong `[一作]` (Michigan State University), Daniel Morris `[通讯]` (Michigan State University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Object Tracking` `Convolutional Neural Network` `Video`

本文提出一种基于耳标的猪只持续身份识别系统，能够在群养环境下利用稀疏的耳标读取和匿名轨迹实现个体追踪与识别。 创新点在于：①使用仅基于合成图像训练的耳标定位网络并配合预训练读码器，免除目标部署手工标注；②设计离线联合身份分配方法，将稀疏读取与轨迹信息联合优化，保留候选身份集合；③通过候选集实现身份模糊的上下界估计。 核心技术包括：Anchor‑free耳标定位（ResNet‑18‑FPN+CenterNet头）、PARSeq预训练读码器、基于关键点的DEKR+Kalman滤波跟踪、以及基于混合整数规划的联合身份分配算法。 数据集为两个1小时的猪群监控视频（共9头猪），使用人工标注的耳标位置和身份，合成数据用于耳标定位训练。 与SAM3、YOLOv11+BoT‑SORT/ByteTrack等现成跟踪器以及Psota基线相比，系统在关键点跟踪下将HOTA从53.4提升至96.4，IDF1_tag从98.2提升至91.3，未决身份覆盖率在不同轨迹器上分别达到86.0%与59.3%，且识别精度超过99.6%。 局限性包括：依赖完整已知的猪只名册；对耳标可见性要求高，折叠耳朵或运动模糊时识别失败；系统为离线处理，无法实时跟踪；仅评估9头猪的情况，未验证在更大规模、不同相机角度或猪种上的泛化性能。

---

## 378. Anomaly-Distilled Lightweight Transformers for Visual Anomaly Detection

**arXiv ID:** 2612.12232 | [PDF](https://arxiv.org/pdf/2612.12232v1)

**作者:** Ximiao Zhang `[一作]` (Beijing University of Posts and Telecommunications), Xiuzhuang Zhou `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Computational Efficiency` `Knowledge Distillation` `Representation Learning` `Transformer` `Contrastive Learning` `Image` `Magnetic Resonance Imaging` `Computed Tomography`

提出轻量级视觉异常检测模型 ADiT，并设计了面向异常检测的分层多锚点蒸馏（HMAD）与异常感知监督细化（AASR）两步训练流程，将大型预训练模型的多尺度异常特征蒸馏到参数不足 10M 的小型 Transformer，实现高帧率推理。 创新点在于：① 针对异常检测的分层多锚点蒸馏与层级衰减监督，有效迁移跨域多尺度异常知识；② 通过异常感知监督细化将外部异常标注注入模型，显著提升异常判别能力；③ 在保持极低参数与高推理速度的同时，与大型预训练模型在工业与医疗场景中取得同等甚至更优的性能。 使用的技术包括：Vision Transformer 结构、DINOv3 ViT-B 作为教师模型、分层多锚点蒸馏（HMAD）与层级衰减监督（HDS）、异常感知监督细化（AASR）、对比学习替代、检索与重构两种异常检测推理框架，以及对图像分块、RoPE 位置嵌入等。 预训练数据来自 ImageNet-1K、DTD、3CAD、M2AD、MANTA、ReinAD、Real-IAD Variety 共计约 240 万张图像；评估数据包括工业异常检测基准 MVTec-AD、VisA、Real-IAD 以及医疗异常检测基准 BMAD（Brain MRI、Liver CT、Retinal OCT）。 与多种检索、重构与少样本基线（如 UniAD、MambaAD、ViTAD、EfficientAD、Dinomaly、INP-Former、RAD、SubspaceAD 等）对比，ADiT 在保持参数 <10M、>100 FPS 的同时，达到了或接近大型 DINOv3 预训练模型的图像/像素级异常检测性能，并在多类别、单类别和少样本场景中均表现优异。 局限性包括：① 受限于小模型容量，在高分辨率重构任务仍略逊于超大模型；② AASR 需要人工标注的异常图像和掩码，尚未实现完全无监督或零样本的异常识别；③ 对极端多尺度异常模式的泛化尚需进一步验证。

---

## 379. Let Code Measure, Let the LLM Explain: Answering Kernel Trace Questions with TraceAssist

**arXiv ID:** 2612.12143 | [PDF](https://arxiv.org/pdf/2612.12143v1)

**作者:** Sneh Patel `[一作]` (Brock University), Naser Ezzati-Jivan `[通讯]` (Brock University)

**关键词:** `Software Engineering` `AI Code Assistant` `Explainability and Interpretability` `Anomaly Detection` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Time Series` `Benchmark`

开发了TraceAssist，一种嵌入Trace Compass的LLM助手，用于回答关于Linux内核追踪的自然语言问题； 创新点在于把全部测量工作交给专家级代码，仅让LLM做受限且可验证的小决策，并通过证据视图展示答案，显著降低误报并提高可解释性； 技术包括Trace Compass的状态系统与执行图分析、TMLL的异常检测、LLM（如GPT‑4）用于判断与答案生成、RAG检索、Java/Python实现的插件与工具服务； 使用自研的“fault‑switch”基准，包含9个C程序、44个故障与健康运行，总计56条30秒内核追踪（约1.4–25M事件），并附答题键与问答对； 与四个基线（仅文本、RAG、LLM+TMLL、Codex代理）对比，TraceAssist在所有五类问题上达到93%平衡准确率，误报率仅24/356；基线误报率高、抽样不足导致准确率低； 局限在于某些依赖内核未记录的细节（如锁拥有者、loopback唤醒）导致误判，且在模糊表达的问法下误报上升；未来需进一步扩展对未观测事件的推断和工业化部署。

---

## 380. AI swarms and democracy: Expert forecasts of threats, countermeasures, and opportunities

**arXiv ID:** 2612.12012 | [PDF](https://arxiv.org/pdf/2612.12012v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 381. Coreference Signals in Pretrained Language Model Attention

**arXiv ID:** 2612.11810 | [PDF](https://arxiv.org/pdf/2612.11810v1)

**作者:** Michal Podstawski `[一作]` `[通讯]` (NASK National Research Institute), Michal Podstawski (NASK National Research Institute)

**关键词:** `Computation and Language` `Representation Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

探究冻结语言模型中注意力特征与聚合span表示对核心ference的增益，训练并评估mention‑ranking probes。 发现注意力特征与span表示相结合能显著提升核心ference性能，并证明特定头对隐藏状态 probe 的贡献；提出 attention‑only probe 在 WinoBias/GAP 上的优势。 使用 frozen backbone、pairwise attention features（FREGE）、隐藏状态 pooling、MLP/linear 评测 probe、shuffling 与 wider control、head ablation、转移评估等技术。 采用 OntoNotes 5.0/CoNLL‑2012 英文、LitBank、PreCo、GUM、GAP、WinoBias、CorefUD 等数据集。 与多种 decoder/encoder 模型进行对比，使用 gold mentions 评估 CoNLL F1；HA（attention+隐藏状态）在所有模型中获得最高分，attention‑only 在 WinoBias 上最准确；在跨域转移任务中 HA 仍保持领先。 仅使用 gold mentions，未包含提议检测错误；只评估冻结模型，未覆盖更大模型；head ablation 控制不够充分；shuffling 未能完全区分距离与核心ference信息等局限。

---

## 382. Never Stop Learning: Test-Time Reinforcement Learning for Vision-Language-Action Models

**arXiv ID:** 2612.12304 | [PDF](https://arxiv.org/pdf/2612.12304v1)

**作者:** Xinying Yi `[一作]` (Shanghai Jiao Tong University), Chao Ma `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Transformer` `Vision-Language-Action Model` `Multimodality` `Benchmark`

提出了一个基于模拟器的测试时强化学习框架，用于Vision‑Language‑Action模型在执行时的在线自我改进。 通过协调利用与探索的动作块生成和物理基过程奖励，在保持预训练先验的同时扩展有效动作空间并提供密集、物理上可解释的反馈。 采用动作块（action chunk）生成策略、基于物理交互的过程奖励建模、架构自适应的GRPO（A²‑GRPO）以及温度/指导尺度等技术。 在三大机器人操作基准 Simpl­erEnv‑WidowX、DexMG 和 RoboCasa 上进行评估。 与最佳‑N、LAME、Tent 等测试时适配方法对比，平均成功率提升约10–12%，并在三个基准上实现 SOTA，分别达到 81.3%、43.8% 和 46.19%。 依赖物理模拟器的实时性和奖励设计，探索策略仍受限，且在极长时序任务中可能面临奖励稀疏或误差累积的问题。

---

## 383. Is the Source Code There, and Does It Run? Availability and Reproducibility in Robotics

**arXiv ID:** 2612.13548 | [PDF](https://arxiv.org/pdf/2612.13548v1)

**作者:** Enric Cervera `[一作]` `[通讯]` (Universitat Jaume I), Enric Cervera (Universitat Jaume I)

**关键词:** `Robotics` `Robotic Intelligence` `Agentic AI` `Large Language Model` `Review/Survey Paper` `Benchmark`

对 2015‑2026 年 ICRA、IROS、RA‑L、T‑RO、RAM 等 44,478 篇机器人论文进行系统扫描，统计并检索其代码发布声明、仓库链接、Docker/ROS/PIXI 支持以及实际能否复现的情况。 创新点在于覆盖整个领域的完整大规模评估，公开完整数据、脚本和工作流，并结合 AI 编程代理实现自动化复制实验，首次将代码可用性与实际运行成功率两者统一量化。 主要技术包括：关键词规则+人工复核进行代码声明检测；GitHub 搜索与 PDF/项目网站抓取寻找仓库链接；浅拷贝克隆并手动检查 README 中的 Docker、ROS、PIXI 需求；AI 编程代理（Claude Code）编写 Dockerfile、构建镜像并跑 headless demo。 使用的数据集为 IEEE Xplore 导出的 44,478 篇论文记录（去重后 44,478 篇），其中 2,993 篇声明可用代码，另外 395 个不含深度学习框架的仓库用于 Docker 复制实验。 复制实验对 395 篇仓库进行了约 90 分钟 AI 编码代理构建与运行，结果为 188 篇（48%）完整复现、154 篇（39%）部分复现，表明约 87% 的仓库至少能在某些环境下编译并跑通，显著高于以往仅评估可获取/可构建的研究。 局限性包括：仅检测摘要中声明的代码；RA‑L 2023‑以后的元数据缺失导致数据不完整；仓库链接搜索仅靠标题/作者匹配；浅拷贝可能漏掉子模块/大文件；复制仅针对非深度学习仓库；AI 代理对“期望输出”的判断可能与论文原始结果略有偏差。

---

## 384. Algorithmic Distance Problems in Token Graphs

**arXiv ID:** 2612.12351 | [PDF](https://arxiv.org/pdf/2612.12351v1)

**作者:** Ruy Fabila-Monroy `[一作]` (CINVESTAV), Ana Trujillo-Negrete `[通讯]` (UNAM)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

研究基于标记图（token graph）上的两类距离问题：给定一个k子集A，求与之距离最远的k子集（furthest vertex），以及求令两个k子集间距离最大的两者（diameter）。 创新点在于将furthest vertex问题转化为在ℝ^k中的“Max‑F‑Subset”几何问题，利用正交范围树和坐标通用位置理论枚举可行集合；并为树图提供完全多项式的动态规划算法，证明diameter问题在一般图中是NP‑hard，但在树图上可在O(nk^4)时间内求解。 技术手段包括：Birkhoff–von Neumann赋值多项式（线性规划/对偶）、坐标扰动确保坐标一般位置、正交范围树查询、动态规划（利用树的层次结构和边贡献公式），以及将距离表达为earth‑mover距离的和式。 本文为理论性工作，未使用具体实验数据集；所有算法在任意连通图和树图上均可直接应用。 与传统的显式构造token图后直接运行图算法（时间O(n^k m)）相比，本文的算法显著降低了时间复杂度：对固定k，furthest vertex可达O(k(n+m)+n^{⌊k/2⌋}log^{k-1}n)，在树上可进一步压到O(nk^2)；diameter问题在树上从O(n^2k^2)降低到O(nk^4)。 局限性包括：k不固定时复杂度仍呈指数增长；diameter问题在一般图中已被证明NP‑hard，无法在多项式时间内求解；此外，正交范围树和动态规划对大规模k或非常大图的实际实现仍面临空间和常数因子挑战。

---

## 385. What exact recall costs, and what it misses

**arXiv ID:** 2612.13325 | [PDF](https://arxiv.org/pdf/2612.13325v1)

**作者:** Jinhua Wang `[一作]` (JP Morgan Chase & Co), Biswa Sengupta `[通讯]` (JP Morgan Chase & Co)

**关键词:** `Artificial Intelligence` `Retrieval` `Computational Efficiency` `Transformer` `Retrieval-Augmented Generation` `Large Language Model` `Text`

研究冻结 Transformer 模型在长上下文中的性能提升来源，量化全注意力与不同记忆机制（exact recall、oracle key 选择、平方根预算近似索引）的贡献。 首次证明：在冻结模型中，长距离上下文收益主要来自少数高权重远程键，而非精确重复；并给出“平方根预算”索引可在子线性工作量下几乎完整恢复这些键的贡献；同时证明对于均匀随机值的有界记忆不可避免地遗忘，遗忘曲线满足 1/2 关键指数。 采用 verified pointer index（哈希+验证）、oracle top‑k 远程键选择、IVF‑PQ 等近似最近邻索引，配合固定窗口 + 远程键权重统计；使用 Lean4 证明记忆遗忘上界；在 Gemma‑3、Ministral 等多模型上进行实验。 在 16,384 词的教育网页文本和 Python 代码数据集（分别 256/142 文档）上评估，截断至 128K 令牌用于全注意力对比。 与全注意力窗口模型对比：exact recall 只恢复 12%/38%（文本/代码）远程上下文收益；oracle top‑k 关键键恢复 96%/99%；平方根预算索引在 4 模型上保持 94% 以上，且工作量随长度子线性增长；在 128K 令牌的 key‑value 检索实验中，oracle 与索引均低于全注意力准确率。 局限：仅测量冻结模型且上下文长度不超过 128K；oracle 选择仅定位收益，不降低成本；实验基于特定文本/代码数据，未覆盖多语言或多任务；exact recall 在新文本上表现不佳；遗忘定理假设独立随机值，对自然文本适用性有限。

---

## 386. HumanoidDojo: A Comprehensive Humanoid Loco-Manipulation Benchmark for Whole-Body Coordination and Long-Horizon Tasks

**arXiv ID:** 2612.11989 | [PDF](https://arxiv.org/pdf/2612.11989v1)

**作者:** Erxin Guo `[一作]` (Harbin Institute of Technology), Shuo Yang `[通讯]` (Harbin Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Agentic AI` `Large Language Model` `Multimodality` `Benchmark`

提出了 HumanoidDojo，面向实际工作流程的全身协调长时程人形机器人定位与操控基准； 创新点在于：①从实际工作流设计任务，强调全身协调与长时程；②提供四个评估设置（主任务、手部精细操作、触觉感知、真实机器人）；③细粒度阶段评估与加权进度分； 采用了多模态感知（RGB、运动、触觉）、低级全身控制器（SONIC/GR00T WholeBodyControl）以及多种学习策略（VLA、WAM、agentic GPT‑6‑Astra），并在 MuJoCo/Isaac Sim 环境中实现； 使用 2,800 条全身遥操作演示（40 任务 × 约 70 示例），并为 Dex3‑1 与 Wuji‑Hand 分别收集演示； 对六种代表性策略（Fast‑WAM、GR00T N1.7、Ψ_0、XR‑1、π_0.5、Xiaomi‑Robotics‑1）以及 GPT‑6‑Astra 进行 20 次/任务评估，报告成功率与阶段进度。整体平均成功率在 30% 以内，CLM 任务仅 3.6%，显示现有方法仍有限； 局限性包括：①全身协调与长时程任务的成功率低；②对精细抓取与精准放置仍显不足；③触觉信息在不同手型与任务中效果不稳定；④真实机器人实验成功率极低，缺乏对跨房间、跨模态的评估。

---

## 387. Rumor Blocking in Online Social Networks under the Independent Cascade Model with User Hesitation

**arXiv ID:** 2612.13208 | [PDF](https://arxiv.org/pdf/2612.13208v1)

**作者:** Hoang Phi Dung `[一作]` (Posts and Telecommunications Institute of Technology), Duong Khanh Ly `[通讯]` (Posts and Telecommunications Institute of Technology)

**关键词:** `Social and Information Networks` `Optimization` `Graph`

提出了考虑用户犹豫的 IC-Hesitation 模型，并针对该模型在有向无环图上通过删边实现谣言传播最小化。 创新点包括：①引入中间犹豫状态，使得接收与传播分离；②证明在同一图与种子集下 IC-Hesitation 的传播不超过标准 IC；③构造两条子模界限（上界和下界）并以 Sandwich 贪心框架得到实例依赖的近似保证。 采用了 IC-Hesitation 传播模型、子模函数的构造与证明、贪心边删算法、动态规划/DP 计算接收与激活概率，以及运行时间分析。 使用了 Email‑Eu（89 结点，741 条边）和 Congress Twitter（475 结点，6,789 条边）的两条真实 DAG 数据集，分别从原始网络抽样并按秩排序构造 DAG。 与 Random、Out‑Degree、MDS_IC（基于标准 IC）和 MDS_H（基于 IC‑Hesitation）四种基线进行对比。实验显示 Sandwich 贪心在所有预算下得到的估计传播量均最低，性能至少与最优贪心相当；考虑用户共享概率的 MDS_H 也优于 MDS_IC。 局限性包括：仅在有向无环图上可行；假设传播试验独立且使用近似估计概率；对模型参数（p, q）敏感，真实网络中的犹豫行为可能更复杂。

---

## 388. Learning to Act from Unified Visual Experience

**arXiv ID:** 2612.13253 | [PDF](https://arxiv.org/pdf/2612.13253v1)

**作者:** Bo Yue `[一作]` (Chinese University of Hong Kong), Kui Jia `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision Language Model` `Diffusion model` `Image` `Video` `Sequential`

论文提出统一视觉经验接口，将演示、执行历史、辅助图像和当前视图序列化为单一视觉流，以实现对多任务机器人控制的统一建模。 创新点在于将所有视觉上下文映射到共享的视觉体验 Transformer（VET），并通过目标动作预测实现跨来源的交互表征学习，同时支持流式 KV 缓存加速推理。 技术主要包括基于 DINO 的共享帧编码、因果时序聚合的槽位注意力、以及 DiT 的 denoising 动作头，结合噪声匹配训练和增量缓存。 使用了 VITRA egocentric 人类演示数据进行预训练，并在 LIBERO、LIBERO‑Plus、RoboTwin 2.0、RMBench 等机器人操控基准上进行评估。 相较于 X‑VLA、Fast‑WAM、LingBot‑VA 等基线，VET‑Policy 在 LIBERO 上 93.5%/95.6%（加深度）成功率、LIBERO‑Plus 67.6%/73.5%、RMBench Rearrange 0.83、Put Back 0.76、Swap 0.68，预训练进一步提升到 76% 的整体成功率。 局限性包括仅在仿真基准上验证，缺乏真实机器人部署，模型规模受限，未结合自然语言命令，且对视觉模态的依赖可能在视觉噪声极大或遮挡严重时仍有限。

---

## 389. Strength Lies in Difference: Complementary Information-Guided Anchor Multi-view Clustering

**arXiv ID:** 2612.13181 | [PDF](https://arxiv.org/pdf/2612.13181v1)

**作者:** Jipeng Deng `[一作]` (Chongqing Jiaotong University), Xinbo Gao `[通讯]` (Xidian University)

**关键词:** `Machine Learning` `Representation Learning` `Image`

提出一种基于互补信息的anchor多视图聚类方法CIGA‑MvC，通过将每个视图拆分为共识与互补两部分，并在anchor框架下对互补部分施加正交性约束，以获得更具辨识度的共识表示。 创新点在于：①首次在anchor多视图聚类中显式建模并利用视图间的互补信息；②通过互补独立性约束保留每个视图的独特性；③将anchor直接嵌入表征学习过程，既降低复杂度又不牺牲信息完整性。 核心技术包括anchor学习、共识与互补特征分解、互补正交性约束、拉普拉斯矩阵的秩约束、Tarjan算法实现无后处理聚类，优化采用交替最小化。 在八个公开数据集上评估：Dermatology、Flower17、Caltech101‑7、Caltech101‑20、Scene、Caltech101‑all、VGGFace2‑50、CIFAR10。 与七种SOTA方法（传统多视图、anchor图、轻量级anchor等）对比，CIGA‑MvC在ACC、NMI、Purity、F‑score上多次取得最佳或近优结果，尤其在大规模数据集（CIFAR10）表现突出，显著优于基线方法。 局限性在于：①模型仍为非凸，收敛到局部最优；②对超参数（λ、α、anchor数）敏感，需要手工调参；③缺乏对缺失视图的鲁棒性讨论；④实验主要集中在传统图像/文本数据集，对极端高维或非欧氏空间的泛化仍待验证。

---

## 390. Approximating Minimum Spanners in Unit Disk Graphs and Beyond

**arXiv ID:** 2612.12884 | [PDF](https://arxiv.org/pdf/2612.12884v1)

**作者:** Krishnan Dehaleesan `[一作]` (University of Bergen), Tomáš Turek Turek `[通讯]`

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

在单位圆盘图及其高维/肥物体拓展中，研究了最小 t‑Spanner 问题，并给出了针对固定 t≥4 的 EPTAS（可扩展到 (α,β)-Spanner 的混合拉伸）。 创新点：①首次在稠密几何图（如单位圆盘图）上实现 EPTAS，②提出了几乎最优的 4‑Spanner 构造，其额外边数仅与图所占面积有关，③将方法推广到高维单位球图和相似尺寸肥物体交叉图，④处理混合拉伸 (α,β) 并给出相应的 EPTAS。 主要技术：网格划分与窗口局部化、代表图与星形扩张、等价类与邻域约束、稀疏窗口的穷举搜索、稠密窗口的构造与上界、窗口间的平均分配分析，以及对高维和肥物体的几何扩展。 论文仅在理论层面讨论，无实测数据集；所有结果均基于给定的几何表示（点集合或物体中心）。 方法相较于之前的常数因子逼近（如 3‑Spanner 11n 边）大幅改进，提供 (1+ε) 接近最优解；与 NP‑hardness 结果对比表明该算法是最优的近似方式，且在 t≥4 或 α+β≥4 时可实现 EPTAS。 局限性：时间复杂度对 t、维度 d 以及 β 指数依赖，导致在大参数时不切实际；仅覆盖 t≥4（或 α+β≥4）情况，无法处理 (1,β) 或 α+β≤3 的拉伸；算法对稠密图性能依赖额外边数上界的几何常数，实际常数可能较大。

---

## 391. Do Mixture-of-Experts Transformers Repair Routing Errors?

**arXiv ID:** 2612.12529 | [PDF](https://arxiv.org/pdf/2612.12529v1)

**作者:** Ahmed Haj Ahmed `[一作]` (Haverford), Lucas Bandarkar `[通讯]` (University of California)

**关键词:** `Machine Learning` `Transformer` `Mixture of Experts` `Text`

对Mixture-of-Experts（MoE）模型的路由错误进行系统性干预实验，比较误路由与同等大小随机噪声在深层网络中的传播与衰减； 提出了匹配大小随机方向“null”对照实验，首次证实MoE模型并不存在自我修复（self‑repair）机制，揭示其鲁棒性主要来源于通用衰减、归一化层与共享专家的作用； 采用对每层逐token的路由扰动、随机噪声对照、因果消融（冻结路由器、归一化、共享专家等）以及INT8路由量化实验，并用残差向量偏移、相对偏移、对数似然KL散度等指标评估损伤； 使用WikiText‑2测试集，截断至256 token长度，采样≥250序列中的≥1000位置，覆盖三大MoE家族（OLMoE、Qwen1.5‑MoE、DeepSeek‑V2‑Lite）与两种稠密基线； 通过在不同层次（早、中、晚）对比误路由与匹配噪声，发现误路由往往导致略大于噪声的残差偏移和KL损伤，且冻结下游路由器可消除31–44%的额外损伤；整体上MoE模型对噪声的衰减弱于稠密模型； 局限性包括：实验仅覆盖Fine‑grained MoE（60–64专家）且参数规模差异大；仅使用WikiText‑2上下文≤256 token，未考察下游任务或长文本；误路由实验为单token随机抽取，未检验攻击性或硬件故障导致的定向错误；归一化消融在DeepSeek未验证；因此结果对不同架构、规模或任务的推广需谨慎。

---

## 392. WorldTruth: Benchmarking Failure Fidelity in Robotic World Models

**arXiv ID:** 2612.11851 | [PDF](https://arxiv.org/pdf/2612.11851v1)

**作者:** WorldMind Team `[一作]` `[通讯]`, WorldMind Team

**关键词:** `Robotics` `Robotic Intelligence` `Anomaly Detection` `Benchmark` `World Model` `Video` `Image`

构建了WorldTruth数据集，系统化覆盖50个机器人操控任务与14种失败模式，并设计了失败模板生成、执行、审查与多维度评估流程。 ①对失败模式进行细粒度定义并实现任务-失败配对覆盖；②提供程序改写与模板化的失败生成方法；③提出包含视觉质量、动作一致性、结构完整性等多维度指标的评估框架；④结合自动评估代理与人工复核，评估失败事件再现的可靠性。 使用机器人仿真与视频录制技术；基于程序改写生成失败模板；利用GPT-5.6-Luna等评估代理进行自动评估；计算PSNR、SSIM、JEPA、SC、MS、VAM、WPA、VSD、OPA、FEP等指标。 WorldTruth数据集（50任务、506任务-失败对）以及在Track A和Track T上收集的多模型预测视频。 通过对模型生成视频与参考视频在上述10项指标上的对比，形成模型排名；在人工评估中，FEP达到90–95%，VAM、VSD等指标显示出较高一致性，表明模型在失败事件再现方面具有一定的性能，但仍存在误判与缺失。 自动评估存在乐观偏差，难以区分细粒度接触点与姿态差异；遮挡和目标不可识别导致未知判定；结构细节与动作一致性评估仍受限于视觉信息；总体而言模型在细节捕捉与交互真实性方面尚待提升。

---

## 393. VoxNexus-MT-0.6B: Compact Multilingual Translation from Structural Compression to Ultra-Low Bits

**arXiv ID:** 2612.13263 | [PDF](https://arxiv.org/pdf/2612.13263v1)

**作者:** Zihao Wang `[一作]` (VoxNexusAI), Zebiao Zhou `[通讯]` (VoxNexusAI)

**关键词:** `Computation and Language` `Compression` `Computational Efficiency` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Text` `Benchmark`

训练并发布了一款 631M 参数的 encoder‑decoder 机器翻译模型 VoxNexus‑MT‑0.6B，支持 33 种语言及其脚本变体，能够完成 1,056 个翻译方向。 创新点包括：1) 结构压缩与多语种恢复相结合，显著降低参数量后仍能恢复翻译能力；2) 方向感知的数据构造与监督/奖励联合微调，专门提升非英语和简体中文的双向质量；3) 引入两种低比特量化格式（Q4_0 和混合精度 SPT1），在极小存储下保持接近 BF16 的翻译质量。 技术细节包括：结构剪枝+恢复训练、Pivot 语料拼接、简体中文合成增强、HQ‑SFT（高质量监督微调）、GRPO（奖励优化）与 CE+DPO 对比、量化感知训练 (QAT)、混合精度 SPT1 以及多指标评估（COMETKiwi‑XXL、XCOMET‑XXL、MetricX‑24‑XL）。 训练数据主要来自 FLORES、WMT24++ 评估集外的多语言平行语料（含 1,523B 行、17.38B 目标 token），并通过 Pivot、AI‑domain、简体中文合成等方式构造训练集。 模型与 13 个公开基线（NLLB‑200、GemmaX2、Hy‑MT、PLaMo 等）在匹配覆盖集（C32）上对比，VoxNexus‑MT‑0.6B 在所有神经指标（spBLEU、chrF++、COMETKiwi‑XXL、XCOMET‑XXL、MetricX‑24‑XL）上均领先；量化后 Q4_0 质量几乎等同 BF16，SPT1 在更小包体积下保持高质量；移动端单线程吞吐量最高、内存占用最低。 局限性包括：1) 某些语言/方向仍存在质量不足，尤其是传统中文的稳定性；2) 量化后对极低位格式（1.25bit、1.0bit）仍有明显性能衰退；3) 训练过程依赖大量专有数据和复杂的数据构造 pipeline；4) 推理端仍需进一步优化以降低延迟和功耗。

---

## 394. The Extended Analog Computer Can Generate Every Analytic Function

**arXiv ID:** 2612.12597 | [PDF](https://arxiv.org/pdf/2612.12597v1)

**作者:** Cecily Bartsch `[一作]` `[通讯]` (University of Wisconsin--Madison), Cecily Bartsch (University of Wisconsin--Madison)

**关键词:** `Computational Complexity` `Physics Related`

证明了扩展模拟计算机（EAC）能够生成任意实解析函数，并给出了相应的构造方法；同时指出该模型的计算结果对设置极其敏感，几乎无法在物理实现中保持稳定。 创新点在于：①首次用偏微分方程（PDE）作为计算操作，展示EAC的全解析函数可计算性；②提出了通过“Cantor‑like”编码将无穷二进制序列压缩进单个实数参数，进而实现对任意开放集的编码与解码；③证明了EAC的稳定性在整数层满足极限可解性（EWP）条件，但在半层缺乏稳定性，从而揭示了其理论与实践之间的鸿沟。 主要技术手段包括：
- 解析函数与PDE的理论（Poisson 公式、最大原理、边值问题的唯一性与光滑性证明）。
- 对EAC基本操作（常数、算术、有限并交、函数合成、限制、投影、等号、边值问题）的系统化组合。
- 利用Cantor配对函数与高阶多项式压缩编码，构造可生成的开放集。 本研究为理论性工作，不涉及实验数据集；所有结果均基于数学证明与构造。 比较方法主要是与传统的GPAC模型以及图灵机可计算性进行对比：
- 证明EAC能在理论上实现与图灵机相同甚至更广的函数集；
- 通过EWP条件表明整数层具备局部李普希茨连续性，但半层缺乏任何稳定性保证；
- 通过构造的数值不连续性示例说明EAC的编码映射对有限精度不连续，无法在实践中得到可靠实现。 主要局限性：
- 极高的数值敏感性导致任何有限精度的设备都无法准确还原或保持计算结果；
- 编码与解码过程需要指数级的精度，导致在物理实现中几乎不可行；
- 半层操作缺乏稳定性，可能产生不可预测的“路径”或输出；
- 结果表明EAC的计算能力与图灵机相当，但缺乏可实现性，无法在实际硬件或软件中实现。

---

## 395. The Planetary Nebulae Morphology Literature: Temporal Co-citation Geometry and Higher-Order Structure

**arXiv ID:** 2612.12112 | [PDF](https://arxiv.org/pdf/2612.12112v1)

**作者:** Edwin Henneken `[一作]` `[通讯]` (Center for Astrophysics Harvard & Smithsonian), Edwin Henneken (Center for Astrophysics Harvard & Smithsonian)

**关键词:** `Digital Libraries` `Graph` `Time Series` `Physics Related`

扩展 Small 的圆形共引模型到年度时间窗口，加入三重和四重共引重叠面积的计算，首次在行星状星云形态文献中实现高阶共引的时间跟踪与预测。 创新点在于将原本单快照的几何共引框架转化为动态模型，结合尺度归一化与几何重叠积分，能够在同一专业中准确重构三重共引计数并提供规模增长的分解。 使用几何圆模型、三角/四点位移、格点积分求重叠面积、非线性最小二乘与指数/幂律拟合、引文层级 bootstrap 等技术。 数据来源为 NASA Astrophysics Data System 2026‑06 的 365 M 边引用网络，筛选 8 篇行星状星云形态论文，涵盖 1996–2025 年共 3 155 条引用记录。 与本地最大熵模型、全局最大熵模型、Fréchet 边界、余弦/杰卡德相似度等基线比较，三重共引预测的 Pearson r 为 0.955、RMSE 4.2，略逊于全局最大熵模型 RMSE 3.5，但显著优于本地基线。 局限包括仅研究单一专业且种子论文手工挑选、共引计数为累积而非滚动窗口、圆模型假设均匀分布导致四重共引高度依赖放置顺序、指数/幂律参数受时间窗口与阈值影响。

---

## 396. Beyond Reduction: Formalizing Undecidability Via Effective Inseparability

**arXiv ID:** 2612.11972 | [PDF](https://arxiv.org/pdf/2612.11972v1)

**作者:** Arthur Azevedo de Amorim `[一作]` (Rochester Institute of Technology), Jeremy Stratton-Smith `[通讯]` (Rochester Institute of Technology)

**关键词:** `Computation and Language`

在 Coq 中构造了一个可复用的有效不可分离性接口，证明任何有效不可分离的可枚举集对都是 Σ⁰₁‑完整的，并利用该接口证明预 Kleene 代数在加上原子符号可交换性约束时的等式问题既不可判定又是 Σ⁰₁‑完整的。 创新点在于将有效不可分离性与 Σ⁰₁‑完整性在抽象编号上统一成通用接口，并通过对角化构造一次性实现，而无需针对每个问题重新证明可计算性或使用传统归约；此外，首次在证明助手中实现了这一方法，并以此完成了对 Kleene 代数可交换性问题的形式化证明。 使用的技术包括合成可计算性理论、有效不可分离性定义、Myhill/Smullyan 定理、S‑M‑N 定理、Church's Thesis、Markov 原理，以及 Coq 的两层可计算性与不可判定性库（coq-synthetic-computability 与 coq‑library‑undecidability）。 论文中未使用外部数据集，全部为形式化证明与理论推导。 方法不涉及实验性能比较，主要是理论证明的简化：相比传统归约方法，提供了更直接、可复用的证明路径，省略了显式构造归约与可计算性证明的步骤。 主要限制在于依赖 Church's Thesis、Markov 原理以及预 Kleene 代数中对星运算的非归纳假设；对非终止机器运行的情况仍需额外假设，且在某些证明步骤中仍无法完全避免对这些假设的使用。

---

## 397. AGPOSR: Adaptive Generative Prior Orchestration for Image Super-Resolution

**arXiv ID:** 2612.12319 | [PDF](https://arxiv.org/pdf/2612.12319v1)

**作者:** Junyang Chen `[一作]`, Jinshan Pan `[通讯]` (Nanjing University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Transformer` `Diffusion model` `Large Language Model` `Mixture of Experts` `Image` `Text` `Multimodality`

设计并实现了一种基于扩散模型的区域自适应图像超分辨率框架AGPOSR，能够针对图像中不同内容区域自适应调节生成先验与增强强度，实现更精细的局部恢复。 创新点包括：①内容感知先验编排（CAPO）结合“专化-再编排”训练策略，构建并协同多种内容专家；②自适应增强强度调制（AESM）通过保守与激进专家的插值实现连续增强强度；③负驱动偏好学习（NDPL）利用多模态大模型对比真值与最差候选，指导增强强度选择。 使用扩散Transformer（DiT）和Z‑Image预训练模型作为骨干，采用LoRA适配器构建内容专家，配合自注意力实现跨区域信息交流；利用Qwen3.8‑27B大模型进行候选评估与负样本选择；训练过程中结合OMGSR与CDC损失实现视觉质量与文本/人脸结构一致性。 训练数据涵盖一般场景（LSDIR、InScene）、文本（RCTW‑17、Real‑CE‑train）、人脸（FFHQ、NKU）等多模态数据；评估数据集包括RealPhoto60、RealDeg、Huawei HW_Track1/2、OPPO_Tele、Real‑CE‑Val和WebPhoto等真实世界SR基准。 在多种无参考指标（MUSIQ、CLIPIQA+、NIQE、MANIQA、MANIQA‑PIPAL、LIQE）上，AGPOSR均显著优于SUPIR、FaithDiff、GDPO‑SR、CODSR、OMGSR、ODTSR、TEASR和StrSR，尤其在文本和人脸恢复任务中获得最高的OCR识别率、识别精度与人脸一致性评分。 局限性包括：对内容检测的依赖可能导致检测错误导致恢复失衡；大模型与扩散推理的计算开销较高；负偏好学习需要额外的MLLM推理，增加部署成本；未充分验证对极端噪声或极少见内容类型的鲁棒性。

---

## 398. Enhancing Shower Independence Through Pseudo-Static Balancing and Accessible Tactile Controls

**arXiv ID:** 2612.12329 | [PDF](https://arxiv.org/pdf/2612.12329v1)

**作者:** Zhiyu Ren `[一作]` (University of Illinois Urbana Champaign), Girish Krishnan `[通讯]` (University of Illinois Urbana Champaign)

**关键词:** `Robotics`

研发了一种支持坐姿淋浴的淋浴头和软管系统，包括可调节的连续机构、弹簧辅助重力补偿线缆锁定机制以及靠近淋浴头的触控式水龙头控制接口。 创新点在于将弹簧加载的可伸缩线缆与多段摩擦锁定的连续机构结合，提供伪静态平衡；并配备触摸感应遥控水龙头，让坐姿用户能够调节淋浴头位置与水温而无需伸手。 采用Loc-Line多段球接头的连续软管，弹簧负载补偿线缆，递归前向运动学模型，静态平衡分析，Arduino+触摸传感器+伺服电机控制等技术。 通过10,000个随机采样配置的Monte Carlo模拟；使用实验测得的球接头摩擦扭矩多项式以及0.7kg淋浴头重量；未使用公开数据集。 通过工作空间统计与线缆悬挂高度敏感性分析，显示在2.25m高度下81.81%的空间内配置可实现静态稳定；随着悬挂高度升至3m，稳定率达98.56%；原型演示验证可定位到前、头、后、腿四区并实现触控操作。 限制在于仍需用户手动调节线缆和淋浴头位置，未实现主动控制；对更严重运动障碍者的自动化适配尚未完成；以及实验仅在模拟/原型中验证，缺乏真实老年人使用评估。

---

## 399. Spartan: An IO-Aware Block-Sparse Kernel for Transformer MLP Inference on A100 and H100

**arXiv ID:** 2612.12081 | [PDF](https://arxiv.org/pdf/2612.12081v1)

**作者:** Nadim Isaac `[一作]` (Stanford University), Nikhil Raman `[通讯]` (Stanford University)

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

设计并实现了一种 IO‑aware 的块稀疏矩阵乘法内核 Spartan，用于 Transformer 的 SwiGLU MLP，加速稀疏推理并降低内存占用。 创新点在于：① 按块将保留权重连续打包，内存传输与保留权重成正比；② 将 gate、up、激活三步融合成一次 GPU 调度；③ 在 Triton 中实现索引预取、动态块尺寸自适应和权重访存提示；④ 通过实验验证块稀疏在解码与预填充两种推理场景中的速度提升。 使用 Triton 编写自研块稀疏核，配合 CUDA 图、Autotuner、index prefetch；对比 NVIDIA cuBLAS、cuSPARSELt 2:4 稀疏实现，亦与去除完整神经元（宽度缩减）的密集 MLP 做对照。 在 Qwen3-8B（约 8B 参数）和 Qwen3-1.7B（约 1.7B 参数）两个模型上测试，使用 A100‑SXM4‑80GB 与 H100‑80GB 两款 GPU；评估解码（batch 1–64）与预填充（8192 行）两种工作负载。 对比方法为：在同一权重布局下，用 CUDA 图交替执行 Spartan 与 cuBLAS，取时间比值；测量 decode 速度提升 21–57%（50–80% MLP 稀疏）并显著降低内存（最多 50%）。在预填充阶段，块尺寸≥64 时 Spartan 超越 cuBLAS；在 2:4 稀疏模式下，Spartan 在解码阶段明显优于 cuSPARSELt。 局限性包括：仅评估前向推理；预填充仅测量单个矩阵乘法而非完整推理；多组实验仅在一次运行或单一 GPU 上完成；稀疏布局下的精度仍落后于去除完整神经元或 2:4 模式；未结合量化、未探究更高稀疏率或长时间恢复训练。

---

## 400. Unified SE(3) Whole-Body Trajectory Optimization and Command-Adjustable Agile Motion Imitation for Wheeled-Quadruped Robots

**arXiv ID:** 2612.11864 | [PDF](https://arxiv.org/pdf/2612.11864v1)

**作者:** Shichao Zhou `[一作]` (Nanjing University of Science and Technology), Yulin Wang `[通讯]` (Nanjing University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Reinforcement Learning` `World Model` `Time Series` `Tabular`

本文提出一种基于 SE(3) 全身轨迹优化与可微分世界模型的在线模仿学习框架，实现了在同一冻结权重下生成并闭环跟踪11种灵活的轮式四足机器人敏捷动作。 创新点在于（1）引入 SE(3) Lie‑group 与切空间参数化的 SRBD 热启动、残差校正与 RNEA 扭矩初始化，使得所有动作在单一权重集下可收敛；（2）开发了在线运动增广方案（解析姿态/速度缩放+离线 IK 查表+线性插值），大幅降低每步 IK 计算开销；（3）统一使用可微分世界模型与短步想象梯度的训练框架，同时支持连续指令可调技能与固定轨迹长周期复合技能；（4）在 MuJoCo 里对 8 个可调技能和 3 个长周期复合技能进行系统评估，展示显著速度与误差优势。 主要技术包括 SE(3) 轨迹优化、SRBD 与完整动力学残差求解、离线 IK 预计算与在线线性插值、可微分物理仿真（Pinocchio+MuJoCo）、PPO 与短步想象梯度（SuperMimic）结合的强化学习、以及命令可调的多维状态预览与奖励设计。 使用的数据集为 ZW1 机器人在 MuJoCo 物理引擎中的仿真数据，覆盖 11 种敏捷动作的轨迹、力学约束与执行日志；同时在 8,000–12,000 次训练迭代中采集的模拟状态与观测作为训练/评估数据。 对比方法主要是传统 SRBD/欧拉角热启动、无热启动、单一关节/轮动力学限制等。实验显示：单一权重集可在 24.03 s 内完成 11 动作，耗时比无热启动低 40.8%；在线运动增广比实时 GPU IK 在 8,000 次迭代中实现 2.56× 的壁钟时间缩短（41.4 min→16.2 min），同时保持跳跃与双足高度跟踪误差基本相同；闭环评估显示所有 8 个可调技能 100% 成功率，平均位置误差 0.69–1.45 cm，方向误差 0.61°–0.75°，双足高度误差 <1 mm。 主要局限在于：仅在平地平面 MuJoCo 仿真中验证；缺乏对真实硬件的在线动力学匹配与传感器噪声的进一步考察；在线运动增广对极端姿态（大角度偏移）时的插值误差尚未深入评估；并且对多传感器感知与障碍物适应的实际鲁棒性尚待实验。

---

## 401. A Temporal Geometric-Information Coordination Framework for Smile Authenticity Recognition: Toward Socially Aware Robotics

**arXiv ID:** 2612.13598 | [PDF](https://arxiv.org/pdf/2612.13598v1)

**作者:** Seyed Ali Eshtehardian `[一作]` (Michigan State University), Christoph Adami `[通讯]` (Michigan State University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Robotic Intelligence` `Video` `Time Series`

提出了Temporal Geometric Information Coordination (T‑GIC) 框架，通过将传统面部几何特征与眉毛–脸颊短时滞相关性相结合，实现了对微笑真伪的识别。 创新点在于将短时滞的眉毛–脸颊同步相关作为可解释的时间协调特征加入几何描述，显著提升了识别性能且仅增加了12个特征。 技术包括 MediaPipe 面部关键点提取、对各轨迹计算均值、方差等统计量、对眉毛和脸颊轨迹计算 80 ms 与 120 ms 的对称 Pearson 相关，并使用 RBF 支持向量机做分类。 使用了 PEDFE（1,458 个验证视频）、KDEF-dyn（240 段电脑生成表情）和 DISFA+（64,400 帧标注 AU）等数据集进行特征分析与分类评估。 通过十次嵌套的受试者互斥交叉验证，T‑GIC 在 PEDFE 上将 ROC‑AUC 从 0.7905 提升至 0.8109，且相对于零时滞相关和传统几何特征表现出显著优势；临时代理与自相关控制进一步验证了其时间协调的补充价值。 局限性包括时间滞后参数的经验选择、仅在 PEDFE 上验证了跨数据集泛化、缺乏实时部署与机器人平台的实证，以及对模型可解释性和伦理风险的进一步探讨需要。

---

## 402. GeoFedGNN: Unifying Urban Graph Federation through Ownership-Conditioned Transfer

**arXiv ID:** 2612.13178 | [PDF](https://arxiv.org/pdf/2612.13178v1)

**作者:** Minwei Zhao `[一作]` (Hong Kong University of Science and Technology), Cai Wu `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Machine Learning` `Federated Learning` `Representation Learning` `Graph Neural Network` `Graph`

提出GeoFedGNN，统一垂直、水平与混合机构所有制的城市空间图学习框架； 创新点在于将所有权映射为传输单元，分别设计垂直的嵌入融合、水平的Exact‑Balanced OCA‑II分组聚合和混合的组件化COCA，显著提升跨机构模型协同效果； 采用图神经网络（GATv2）、多分支融合策略、OCA‑II组建与co‑training转移配置，以及COCA按机构类型的分层聚合； 使用伦敦社区焦虑处方率（4,994 LSOA、33区）、深圳热力（9,709多边形）和印度贫困率（521区）三套真实空间数据集； 与集中式GATv2、XGBoost、FedAvg、FedPer等基线对比，在伦敦数据集下垂直、水平、混合模式分别获得R²≈0.818、0.816、0.835，远优于传统联邦与本地方法； 局限在于模型主要针对静态空间图，缺乏对时间演化数据的扩展；隐私保护细节尚待进一步验证；对极端稀缺所有权场景的鲁棒性仍需深入探究。

---

## 403. cbias: A Unified Toolkit for Benchmarking Contextual Biasing in ASR

**arXiv ID:** 2612.12661 | [PDF](https://arxiv.org/pdf/2612.12661v1)

**作者:** Taichi Nishimura `[一作]` (Sony Interactive Entertainment), Jihun Choi `[通讯]` (Sony Interactive Entertainment)

**关键词:** `Computation and Language` `Recognition` `Transformer` `Prompt Engineering` `Audio` `Text`

提出了开源工具 cbias，用于统一、可复现地比较 ASR 上的上下文偏置（CB）方法 创新点在于：①提供统一实验框架，消除模型、词表、数据集、评估指标差异；②实现七种代表性 CB 方法，覆盖深度、浅层、提示和后修正四类；③对 Whisper‑large‑v3 与 Parakeet‑CTC‑0.6B 两大主流 ASR 体系进行系统评估 使用的技术包括：Shallow Fusion（LM shallow fusion、unified trie）、Deep Biasing（TCPGen、Dynamic vocabulary）、Prompt‑based（Rank & selection）、Post‑correction（SpellMapper、CTC‑WS）；统一 API 与基模型无关；实验采用 WER、B‑WER、U‑WER 三种评估指标 使用的数据集为 LibriSpeech（test‑clean、test‑other）与 Contextual Earnings‑22；词表来源为稀有词+随机干扰词，干扰词数目分别为 100/500/1000/2000，Earnings‑22 则采用本地与全局两种词表设置 方法比较方式为：在同一基模型、同一词表、同一数据集下，使用统一脚本计算 WER、B‑WER、U‑WER；实验结果显示：不同基模型、领域、干扰词数目下 CB 方法效果差异显著；仅 LM shallow fusion 在所有设置中同时提升整体 WER 与关键词 WER；其它方法在某些场景提升关键词识别但会显著恶化非关键词识别 局限性：仅覆盖两种基模型与两种数据集；部分方法需训练辅助模块，未在所有领域进行微调；干扰词的生成方式与规模可能影响结果；对多语言、多场景的泛化能力仍待验证

---

## 404. SOPEG: Short-Term Orbit Prediction and Ephemeris Generation for LEO Satellites

**arXiv ID:** 2612.11720 | [PDF](https://arxiv.org/pdf/2612.11720v1)

**作者:** Selvan Kannan `[一作]` (University of Vaasa), Heidi Kuusniemi `[通讯]` (Tampere University)

**关键词:** `Machine Learning` `Transformer` `Time Series` `Tabular`

提出SOPEG框架，利用机器学习/深度学习对低地球轨道卫星进行高精度轨道预测，并生成302位紧凑的表面消息； 创新点在于基于状态偏移的短时预测，第三阶多项式回归在ITRF坐标系下实现子毫米级精度；提出递归预测可维持4小时以上子毫米误差，并设计了低带宽、兼容单片机的表面消息格式； 使用多种回归模型（线性回归、三阶多项式回归、决策树、随机森林、XGBoost、PLS、Set Transformer），主要采用三阶多项式回归做非递归和递归预测；采用Spline插值、标准化、加噪数据训练； 数据集为SWARM‑A卫星精确轨道SP3文件（123天训练/测试），另用SWARM‑B 24h数据做外部验证；对轨道数据进行加高斯噪声模拟； 通过比较不同模型在不同时间间隔、坐标系和噪声水平下的RMSE，发现PR模型在ITRF坐标下误差最低，非递归预测子毫米级；递归预测误差随时间增长，4h20min内<1mm，24h内<10cm； 局限在于对长时延（6个月-1年）预测误差显著升高；坐标转换会导致误差增加；模型对不同卫星的泛化有限；需要大量高质量轨道数据才能保持性能；

---

## 405. Beyond Imputation: Rethinking Matrix Multiplication under Missing Data

**arXiv ID:** 2612.13042 | [PDF](https://arxiv.org/pdf/2612.13042v1)

**作者:** Long Tuan Vo `[一作]` (Institut Polytechnique de Paris), Mehwish Alam `[通讯]` (Institut Polytechnique de Paris)

**关键词:** `Machine Learning` `Recommendation System` `Tabular`

提出一种缺失感知矩阵乘法算子，直接估计两个不完整矩阵的实际乘积，避免先行插补。 创新点在于：1）构造了一个基于配对局部高斯工作模型的闭式条件乘积估计；2）利用所有可观测行/列统计量与配对重叠信息，得到可插入式的乘积公式；3）加入协方差收缩与数值稳定化，保证在重叠稀缺时仍能保持鲁棒；4）计算复杂度保持 O(rds)，与标准稠密乘法相当。 技术手段包括：配对局部高斯条件估计、最大似然估计行/列均值与方差、联合观测项的三次方程求解得到协方差、协方差收缩与裁剪、闭式求和得到最终乘积。 使用的数据集：1）合成数据（多种分布，包括高斯、Student‑t、混合、偏态、拉普拉斯）用于直接乘法评估；2）自乘积/Gram 回归实验：ANES96、Fair、RandHIE、Economics、Texas Housing；3）跨视角谱恢复实验：Diamonds、Breast Cancer、Gapminder、Seals；4）推荐实验：Jester。 与 15 种基于插补（Mean、KNNI、SoftImpute、GAIN、PICA、XGBI、MIWAE 等）以及任务特定基线（Pairwise‑PSD、HeteroPCA、EC‑IID、IPW 等）在直接乘法、Gram、PCA、跨视角谱、物品推荐等任务上进行比较。结果显示，该算子在 18/20、19/20、15/16 直接乘法、PCA、跨视角谱场景中取得最低平均误差，且在 70% 缺失率下相对最强方法降低 19%–26% 的误差；在推荐任务中得到 Recall@10、MAP@10、NDCG@10 的最高或近乎最高指标。 局限性：1）在重叠稀缺、跨因子相关性弱或坐标异质性强的情形下估计误差增大；2）仅对 MCAR 机制有效，无法处理 MAR/MNAR；3）缺乏跨配对信息共享的机制，无法充分利用全局结构；4）对极端高缺失率时仍需要更多稳定化措施。

---

## 406. VectorReLoc: Reliable Vectorized SD Map Visual Re-localization with Contrastive Feature Alignment

**arXiv ID:** 2612.12930 | [PDF](https://arxiv.org/pdf/2612.12930v1)

**作者:** Ziming Liu `[一作]` (Bosch Research), Guangyu Gao `[通讯]` (Beijing Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Autonomous Driving` `Computational Efficiency` `Representation Learning` `Transformer` `Contrastive Learning` `Simultaneous Localization and Mapping` `Image` `Video`

本文提出了一种基于稀疏向量化 SD 地图的视觉重定位框架 VectorReLoc，能够在低成本 GNSS 下对 SD 地图进行 3‑DoF 偏移校正。 创新点包括：①直接使用向量化地图而非密集 BEV 栅格；②利用对比学习对视觉图与 RTK SD 地图特征进行对齐；③加入可靠性预测模块以识别不可靠校正。 技术包括：Transformer 编码器对向量化地图进行特征提取；InfoNCE 对比损失与边际损失实现特征对齐；轻量化回归网络进行偏移回归；置信度预测网络。 使用了自建的 VectorReLoc 大规模数据集（170,533 帧，6,534 场景），包含真实 RTK 与低成本 GNSS SD 地图及对应偏移标签。 在 nuScenes、Argoverse2 等公开基准上，VectorReLoc 在 1 m 位置召回率上分别提升至 65.8 %/58.0 %，与最优方法相比误差降低 55 % 以上，且计算量显著下降。 局限性：仅对 3‑DoF 2D 偏移有效；需要预先构建的在线视觉地图；对极端环境或大幅度 GNSS 误差的鲁棒性仍待验证。

---

## 407. Neural Switch Optimization in Power Grids

**arXiv ID:** 2612.11860 | [PDF](https://arxiv.org/pdf/2612.11860v1)

**作者:** Miha Zgubič `[一作]` (Google DeepMind), Luis Piloto `[通讯]` (Google DeepMind)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Graph Neural Network` `Graph`

提出CANOS‑Switch图神经网络，用于预测电网开关状态以减轻传输拥塞，支持无监督和半监督两种训练方式。 创新点在于将完全非线性混合整数非线性规划的拥塞管理问题转化为可微分图神经网络，利用equipotential projection层和可微分电流流动层实现几乎四个数量级更快的推理，同时保留近似MINLP的拥塞降低效果。 使用了encode–process–decode两阶段GNN、equipotential projection层、可微分电流流动层、带温和STE直通估计器的无监督损失构造，以及自定义的差分梯度传播机制。 在三套合成电网（37、617、2000母线）上构造的含可切换线的网络中生成30k–100k个拥塞场景作为训练、验证和测试集。 与固定开关、DC‑then‑AC、MINLP和随机搜索等基线对比，CANOS‑Switch在拥塞降低率、收敛率（≈100%）和推理速度（比DC‑then‑AC快约3–4阶、比MINLP快约4阶）上均表现优异，尤其在2000母线网络上的速度优势尤为显著。 局限性包括：推理后可能出现电压界限违例；半监督版本需要昂贵的标注数据；实验仅在合成网络上进行，未覆盖常规可靠性约束和更复杂的实际操作场景。

---

## 408. Identifiability of counterfactual physical responses under partial observation

**arXiv ID:** 2612.13403 | [PDF](https://arxiv.org/pdf/2612.13403v1)

**作者:** Tianyi Yu `[一作]` (Zhejiang University), Lilin Wang `[通讯]` (Zhejiang University)

**关键词:** `Machine Learning` `Physics Related` `Transformer` `Ordinary Differential Equation` `Time Series` `Graph`

本研究针对在部分观测条件下的因果物理响应预测，提出观测等价与响应模糊度的理论框架，证明了确定性最小化误差下限，并构建了 PhysCast 双路径模型（数值求解器+图耦合的 PX‑DiT 变换器），在六类典型偏微分方程和若干工程实验档案上对该方法进行验证与评估。 创新点在于：①正式定义并分析了观测等价与响应模糊度，得出模型无关的最小化误差下限；②证明了线性无噪声情形下观测是否能唯一识别响应的必要与充分条件；③设计了可直接插拔物理法则的双路径架构，并通过 PX‑DiT 对数值求解器的残差进行零均值、可采样校正；④通过观测一致初始化与因果干预的交叉验证，清晰分离了数值传播误差与学习修正的贡献；⑤提出了基于观测设计的“相对识别”准则，展示了观测布置与量测变量对响应模糊度的显著影响。 技术手段包括：可执行物理求解器（RK2、RK4）、图耦合的 Physical‑Exchange Diffusion Transformer（PX‑DiT）以及谱门控、低频 2D rFFT；观测一致的两帧恢复、方差校准、残差正则化；对数值误差的 Richardson 步长估计；对比实验使用的 EnKF、4D‑Var、Graph‑FNO、Graph‑U‑Net、传统插值；以及基于贝叶斯实验设计的传感器布局优化。 使用的数据集包含：①合成 PDE 数据集（热扩散、线性输运、反应扩散、粘性 Burgers、双曲四阶耗散以及两场耦合系统），每种 PDE 在 32×32 网格上进行 32 步、7 帧观测；②工程实测档案：Marseille 海岸波箱波形（31.1 m 测站）、Hill of Towie 风电场 SCADA（2.3 MW 叶片功率）、Oldenburg 风洞平行流（30° 斜切）、IBTrACS 西太平洋热带气旋数据。 评估方法主要采用与 RK2、RK4 基准的对比、以及对响应误差（Δu）与均方误差、CRPS 等统计量的计算。实验表明：①在传统插值下，冻结 PX‑DiT 可实现 100% 的对比优势；②采用观测一致恢复后，所有神经增益消失，匹配训练可削减 89% 的表面误差；③PX‑DiT 在六类 PDE 的 lead‑2 阶段相较插值改进 30–50% RMSE，且在 32 步无干预滚动时保持数值稳定；④在工程数据上，PX‑DiT 能提升波峰恢复 1/3、风机功率 CRPS 降低 70 kW，且在大规模边界条件、耦合图变换下仍保持优于传统数据同化方法。 局限性包括：①误差下限主要由观测可识别性决定，若观测量不足或测量量化误差大，则无论模型多强都无法突破；②线性无噪声的可识别性判据不适用于强非线性、带噪的实际流动；③PX‑DiT 仍依赖精确的观测算子和预先定义的数值求解器，无法自动适应未知边界或物理量的变化；④网络不具备严格的守恒约束，可能导致长时滚动误差积累；⑤在真实工程数据中，数据集不匹配（时间对齐、噪声水平）可能导致性能下降。

---

## 409. FrontierEcon: Can AI Agents Meet the Standards of Economics' Top Five Journals?

**arXiv ID:** 2612.12909 | [PDF](https://arxiv.org/pdf/2612.12909v1)

**作者:** Yi Duan `[一作]` (Renmin University of China), Bing Su `[通讯]` (Renmin University of China)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Chain-of-Thought` `Text` `Tabular` `Benchmark`

构建并评估了一个面向经验经济学研究的AI代理基准（FrontierEcon），通过将30篇顶级期刊的实证研究转化为可执行任务并定义知识树（Epistemic Research Tree）和检查点（checkpoints），对八个前沿AI系统的完整研究工作进行系统评测。 创新点在于：① 将完整的实证研究流程形式化为带有显式依赖关系的知识树，允许代理在不泄露研究设计细节的前提下完成研究；② 设计了多级阈值评估（Substantive Rigor、Top‑5 Mastery）和弱链接评分机制，能够细粒度捕捉方法论错误和证据完整性；③ 在真实数据和代码上进行大规模评测，首次揭示前沿代理在诊断检验和条件界定方面的弱点。 主要技术包括：大型语言模型（GPT‑6.2 Astra、GPT‑6.1 Sol、Claude Opus 5.5、Gemini 4 Neon、MiniMax M4、Kimi K3.1 Pro、GLM 5.4、DeepSeek V4.1 Flash），容器化执行环境、基于内容的检索和证据匹配、基于阈值的分数裁定，以及独立验证器（Qwen4 Max）与同类验证器的对比。 使用的样本数据集为30篇2026年在五大经济学期刊（AER、QJE、Econometrica、JPE、ReES）发表或发布的实证研究材料，包括原始数据、代码和补充材料，涵盖教育、劳工、发展、宏观、金融与经济史等多种实证范式。 评测方法为在1,603个主要检查点上计算Substantive Rigor和Top‑5 Mastery，采用宏观（按论文等权）和微观（按检查点等权）两种平均。结果显示，GPT‑6.2 Astra以80.7%（Substantive Rigor）和18.7%（Top‑5 Mastery）领先，其他系统普遍低于10%，且在诊断检查点的Mastery率仅为7.2%。 局限性包括：① 评测仅覆盖从研究简报和已提供数据开始的研究流程，未涉及问题表述和原始数据采集；② 评价结果依赖特定的执行环境和验证器，可能因工具差异影响分数；③ 二元阈值和连续分数受评审器校准影响，需结合双重阈值报告；④ 当前仅测试了已公开的30篇论文，未来需要持续更新以保持代表性。

---

## 410. AgentBlackBox: Learning Counterfactual World Models for Debugging and Repairing Language Agents

**arXiv ID:** 2612.13437 | [PDF](https://arxiv.org/pdf/2612.13437v1)

**作者:** Guoshenghui Zhao `[一作]` (Rochester Institute of Technology), Weijie Zhao `[通讯]` (Rochester Institute of Technology)

**关键词:** `Computation and Language` `Agentic AI` `AI Code Assistant` `Transformer` `Large Language Model` `World Model` `Text`

提出 AgentBlackBox 框架，将失败执行转化为验证重放的反事实监督，用于诊断、生成可执行修复并评估修复效果。 首次利用已验证的重放分支为世界模型提供反事实监督，联合学习后续轨迹、终端结果和修复排名，从而实现在无需再次执行的情况下准确预测修复成功。 结合大规模语言模型（Qwen/WebWorld‑32B）、LoRA 微调、可解释的诊断、可执行候选修复生成、对齐验证重放、联合生成/结果/排序损失以及多环境实验。 在 2WikiMultiHopQA、AgentBench（DBBench 与 OSBench）等检索、数据库交互与操作系统工具使用的基准上进行评估。 与固定规则、直接排名、基于奖励的判别器以及未来预测模型等基线对比，CAWM 在混合组 Top‑1 准确率和恢复率方面领先；在 2Wiki 上 Top‑1 准确率达 92.3%，恢复率提升至 84–92% 之间，并在有限试验次数下显著增加恢复数量。 依赖可验证的重放与原生结果检查，限制了对部分可观测或不可逆环境的适用；候选修复覆盖不足，未能覆盖所有失败类型；实验环境与修复操作相对固定，泛化性待进一步验证。

---

## 411. From Prompt Engineering to Context Engineering: A Practical Guide for Contemporary AI Tools

**arXiv ID:** 2612.12444 | [PDF](https://arxiv.org/pdf/2612.12444v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 412. One Agent, Many Teams: Learning Pokémon VGC Doubles from Human Replays

**arXiv ID:** 2612.12357 | [PDF](https://arxiv.org/pdf/2612.12357v1)

**作者:** Xin Li `[一作]` `[通讯]` (Google), Xin Li (Google)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Agentic AI` `Transformer` `Supervised Fine-Tuning` `Sequential`

训练了一个可同时处理多队伍的VGC双人决策智能体，结合预览Transformer、关系式状态编码、联合行动分解与行为克隆/ PPO自我对弈； 通过统一预览与战斗策略的单一模型，并系统量化克隆与PPO对不同队伍表现的贡献，揭示团队模式对性能的显著影响； 使用Transformer预览模型、关系Transformer状态编码、序贯联合行动分解、行为克隆、PPO强化学习与潜在奖励塑造； 基于VGC-Bench公开的813K Gen-9 OTS重放数据，划分为训练、持有与评估队伍； 对照 poke-env 脚本化玩家（Random、MaxBasePower、SimpleHeuristics）和少量人类对局，hold‑out 队伍 win 率约55%，比仅行为克隆低33点，PPO 进一步提升约36点； 评估仅覆盖脚本化玩家和少量人类，对官方排名赛缺乏验证；缺少精确损伤模型导致搜索无效；对无模式团队的长期计划缺乏充分表征。

---

## 413. XR and AI for Sustainable Building Renovation: An Integrated Measure-Model-Make Approach

**arXiv ID:** 2612.12850 | [PDF](https://arxiv.org/pdf/2612.12850v1)

**作者:** Gottfried Hofmann `[一作]` (Coburg University of Applied Sciences and Arts), Jens Grubert `[通讯]` (Coburg University of Applied Sciences and Arts)

**关键词:** `Human-Computer Interaction` `Optimization` `Robotic Intelligence` `Gaussian Splatting` `Simultaneous Localization and Mapping` `Point Cloud` `Mesh` `Image` `Multimodality`

提出了以测量–建模–制造为核心的XR–AI集成工作流程，并实现了面向旧建筑的沉浸式可视化演示器； 创新点在于将多模态建筑数据（点云、网格、CAD、Gaussian splat、热成像）与XR交互、AI规划与机器人执行统一在同一坐标系下，并通过混合主动式规划实现专家与AI协同决策； 采用LiDAR、摄影测量、热成像、分布式传感器获取建筑信息，构建数字孪生；XR（AR/VR）提供三维可视化与交互；AI支持多模态数据检索、规划生成与候选排序；机器人仿真与执行数据反馈至数字孪生； 使用了现场收集的点云、三维网格、CAD模型、Gaussian splat视觉纹理以及温湿度传感器、热成像测量等多源数据； 目前仅在演示阶段完成手动规划与交互；尚未进行系统性实验或与传统方法比较，故无性能指标；未来计划对AI辅助规划与专家手工规划进行对比研究； 局限性包括：演示器仅支持手动规划，AI规划功能尚未实现；缺乏真实施工与测量结果的实地验证；多模态数据整合与可解释性待进一步研究；

---

## 414. Long-Term Textual-Visual Memory for Streaming Video Understanding

**arXiv ID:** 2612.12581 | [PDF](https://arxiv.org/pdf/2612.12581v1)

**作者:** Haijun Xiong `[一作]` (Huazhong University of Science and Technology), Bin Feng `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

提出了 TriMem 框架，用递归更新的文本记忆与静态、动态两种视觉记忆相结合，来在有限内存与计算下实现流式视频理解。 创新点包括：①首次统一文本与视觉记忆；②为静态与动态内容设计不同的更新规则（静态通过时空合并，动态通过熵感知压缩与自适应容量分配）；③引入熵感知预算分配来更合理利用有限视觉记忆；④通过文本记忆压缩长时序语义，实现跨时间的语义连续性。 采用多模态大型语言模型（MLLM）进行记忆更新与答案生成；视觉编码器产生视觉 token；Otsu 阈值分离静态/动态位置；时空加权求平均与图聚类生成静态记忆；DPC‑KNN 与局部匹配实现动态记忆的熵评估与帧压缩；分段预算分配与最近点采样进行动态记忆重压缩。 实验数据集包括：流式视频基准 OVO‑Bench、StreamingBench；离线长视频基准 VideoMME、LongVideoBench、MLVU；使用 1 FPS 采样、256 token/帧、128 帧更新周期，文本记忆 1024 token，静态记忆 256 token，动态记忆 256×N token。 与现有 7B‑级及 9B‑级多模态 LLM 以及专门的流式模型（FluxMem、Streamo、VST‑7B 等）进行对比；在 OVO‑Bench、StreamingBench、VideoMME 等指标上均达到或超过 4.6%‑7.0% 的提升；SFT 版本在 StreamingBench 与人类水平仅差 4.8%；整体上表现出稳健的跨 backbone 泛化与较低的响应延迟（TTFT 0.89 s）。 局限性：①依赖大规模 MLLM，部署成本高；②对高帧率或超大分辨率视频的实时性与内存开销仍有挑战；③当前静态/动态分离基于 Otsu 阈值，可能对细粒度动态场景处理不足；④实验多在 1 FPS 采样下进行，实际应用中需进一步验证更高帧率场景的适配。

---

## 415. MOSAIC: Mars-Oriented Semantic Adaptive Image Compression Transmission via Feature Calibration

**arXiv ID:** 2612.12532 | [PDF](https://arxiv.org/pdf/2612.12532v1)

**作者:** Junjie Li `[一作]` (Beijing University of Posts and Telecommunications), Yumei Wang `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Convolutional Neural Network` `Auto Encoder` `Image`

提出了 MOSAIC 框架，用于在火星探测的低带宽、高噪声通道中进行语义自适应图像压缩与传输。 核心创新是双重注意力的自适应特征校准模块（AFC），既评估通道重要性又定位空间关键信息，并在接收端实现语义引导的噪声抑制。 采用深度残差自编码器、通道/空间注意力机制、轻量化 MLP、卷积操作以及端到端的联合损失（重建、稀疏、平滑）进行训练。 使用包含 13,800 张来自中国“祝融”探测器与 SimMars6k 模拟的火星表面图像数据集进行实验。 在 AWGN 与 Rayleigh 衰落通道下，以 PSNR、SSIM 与 LPIPS 为指标，与 BPG+LDPC、DeepJSCC、ADJSCC、ASEJSCC 等方法对比，MOSAIC 在低比特率下平均提升 0.8–1.2 dB PSNR、0.01–0.02 SSIM，LPIPS 更低，且在极低 SNR 下仍保持约 2 dB 的优势。 局限在于固定的保持比例 η 无法随时变通道条件自适应，以及损失权重在推理阶段为静态，需进一步加入 CSI 自适应机制提升鲁棒性。

---

## 416. ARMem: Autoregressive Latent Memory for Streaming Video Generation

**arXiv ID:** 2612.12341 | [PDF](https://arxiv.org/pdf/2612.12341v1)

**作者:** Ruoyu Wang `[一作]` (Wuhan University), Yabiao Wang `[通讯]` (Tencent)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Video`

提出了一种自回归记忆（ARMem）框架，联合视频生成与记忆演化，使用共享扩散变换器在每一步更新内存并生成视频； 创新点在于将记忆更新与视频生成统一为一体化的自回归过程，并通过 Dual-LoRA 自注意力分离记忆读取与写入参数，以及历史读取任务显式监督记忆保持长期信息； 采用扩散变换器（DiT）、LoRA 适配器、分布匹配蒸馏（DMD）以及自回归采样技术，并结合 EMA 与动态记忆查询； 使用 LTX-2.3 和 Wan2.1 两个基线模型的训练集，评估基于 MovieGen、T2V、I2V 的数据集； 与 Self-Forcing、LongLive、Reward Forcing、Deep Forcing、MemRoPE、Echo-Infinity 等现有自回归视频生成方法比较，在 5 秒短视频和 30/60 秒长视频任务中，ARMem 在 VBench、VBench-Long 指标上获得最高或接近最高分数，显著提升了质量、语义一致性和动态度； 局限性包括对大规模内存容量的依赖、训练过程复杂度高以及在极长时序（>1 分钟）或多模态场景下的稳健性尚未充分验证。

---

## 417. Safety Alignment for Reasoning Models via Segment-aware Reinforcement Learning with On-Policy Self-Reflective Distillation

**arXiv ID:** 2612.12990 | [PDF](https://arxiv.org/pdf/2612.12990v1)

**作者:** Yichen Sun `[一作]` (Zhejiang University), Zhixuan Chu `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Reinforcement Learning` `Knowledge Distillation` `Text`

提出一种名为VISOR的安全对齐方法，专门针对大型推理模型（LRM）在中间推理和最终答案两个阶段的安全性进行分别评估与优化。 创新点包括：① 对推理与答案段分别使用独立验证器并生成段级奖励；② 计算并局部化优势，只更新对应段的token；③ 通过反射器基于验证器反馈动态构造实例级特权信息，供同一模型的教师模式使用，从而在自监督蒸馏中实现密集且针对性强的token级安全指导。 技术包括：分段奖励的Group Relative Policy Optimization（GRPO）、基于特权信息的On-Policy Self-Distillation（OPSD）、与验证器优势加权的密集token级更新、以及反射器生成实例特权信息。 使用SafeChain数据集作为训练提示，评估使用HarmBench、WildJailbreak、StrongReject等安全基准，XSTest评估过度拒绝，MATH-500、LiveCodeBench、HumanEval、GPQA-Diamond等测试通用推理能力。 与GRPO、ThinkSafe、STAR-1、OPSA等基线相比，VISOR在所有安全基准上均取得最高安全得分，同时保持或提升通用推理准确率，且在自适应 jailbreak 攻击和替代评估器（Llama-Guard）下表现更稳健。 局限性包括：① 仍依赖外部验证器的质量与可用性；② 对模型的计算开销较大，尤其是多段奖励与教师模式的额外推理；③ 目前仅在中文与英文模型上验证，跨语言迁移需进一步研究。

---

## 418. VESPER: Variable-Specific Regularization for Enhancing Predictive Performance in Tabular Deep Learning

**arXiv ID:** 2612.12720 | [PDF](https://arxiv.org/pdf/2612.12720v1)

**作者:** Masahiro Yamamoto `[一作]` (Sony Computer Science Laboratories, Inc.), Takashi Isozaki `[通讯]` (Sony Computer Science Laboratories, Inc.)

**关键词:** `Machine Learning` `Classification` `Tabular` `Time Series`

提出并实现了 VESPER，一种基于变量特定正则化的框架，用外部模型（GBDT 重要性与因果发现）为 MLP 生成二值掩码，对输入层权重施加非均匀 L2 正则化，从而软抑制噪声特征而不移除它们。 创新点在于：①引入外部模型对特征重要性进行评估，形成自适应正则化；②通过二值掩码实现软抑制而非硬特征选择；③证明该方法在高维、少样本、噪声数据上表现优越，并提供 Rademacher 复杂度的理论解释。 技术手段包括：L2 权重正则化与二值掩码；使用 CatBoost 的 PredictionValuesChange 提取特征重要性；使用 PC/ LiNGAM 进行因果结构学习；MLP-TabM 基础网络；Optuna 进行超参搜索；多模型平均与标准化评估。 实验使用 46 个多样化基准数据集，涵盖 TabReD、TabArena 等，包含高维、少样本、时间序列划分与噪声增强的数据集。 通过 15 次随机种子训练、3 次模型平均集成，对比 TabM、GBDT（XGBoost/LightGBM/CatBoost）、其他 TDL 模型（MLP、FT-T、TabR、ResNet）以及硬特征选择。结果显示 VESPER（FI 与因果两种掩码）在 46 个数据集上平均排名最低，显著提升（例如与 TabM 比较获得 25 胜 4 负），在高维与少样本场景下表现尤为突出，并优于硬特征选择。 局限性包括：对外部模型准确性的依赖（PC 与 LiNGAM 的假设与精度有限）；仅在 MLP 基础模型上评估，其他架构需进一步验证；外部模型的计算开销（尤其是 LiNGAM）可能在大数据上成为瓶颈；二值掩码可能过于粗糙，软权重调整的更细粒度方法尚未探索。

---

## 419. Kinex: One Self-Improving Agent for Every Robot

**arXiv ID:** 2612.12448 | [PDF](https://arxiv.org/pdf/2612.12448v1)

**作者:** Chenxiao Gao `[一作]` (Georgia Institute of Technology), Bo Dai `[通讯]` (Georgia Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

构建了一个可自我改进的机器人使用代理基础设施，提供统一的 ROS2 设备层、异步执行层和逐步披露的技能层，并实现真实-仿真一致性与自我改进模式。 引入统一的世界时钟抽象、三层 ROS2 架构和 Code-as-Policy/Code-as-Skill 自学习机制，使得基于大型语言模型的代理可以在仿真与物理硬件间无缝迁移并自动生成可复用工具。 使用 ROS2、Python asyncio、typed 设备接口、世界时间抽象、并行模拟、自动硬件上板与校准、Markdown 逐层技能以及 LLM 代理推理等技术。 在 RoboDojo（42 双臂任务）、RoboCasa（50 任务）以及 8 个公开机器人基准（MuJoCo、SAPIEN、Isaac）等数据集上进行实验。 与端到端 VLA/WM 模型和四种交互式 RUA 基线对比；在 RoboDojo 上零射击成功率最高达 79.8%（比 OpenRUA 降低 5× API 成本），RoboCasa 上 Code-as-Skill 将成功率从 41% 提升至 82%，物理机器人上 Code-as-Policy 程序速度提升 3×、成本降低 50%。 仅覆盖在线执行、仿真对齐和自我改进；未包含完整的实时到仿真转换、策略训练、安全验证、集群监控；且依赖零射击推理，未进行专门模型微调。

---

## 420. SELAS: Self-Evolving Legal Agent System

**arXiv ID:** 2612.12551 | [PDF](https://arxiv.org/pdf/2612.12551v1)

**作者:** Mengbing Wang `[一作]` (Northeastern University), Xiaokun Chen `[通讯]` (Stanford University)

**关键词:** `Artificial Intelligence` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text`

开发了SELAS自演化法律代理系统，利用LLM在执行法律查询时自我诊断缺陷并生成通用启发式，逐步改进其技能； 创新点在于把技能视为可编辑可学习的文本，通过meta-skill进行差距分析、生成课程，并借助Lesson Reviewer和Clean‑Context Verifier两级门控防止记忆化，保证学习的泛化； 使用了Claude Opus 4.6 LLM驱动的技能执行、gap analysis、文本编辑工具、两级门控机制（Lesson Reviewer、Clean‑Context Verifier）、技能模板以及案例检索图遍历算法； 采用Swiss legal dataset LEXam，包含刑事程序、社会保险、家庭、合同、财产等领域的专家标注查询与标准引用； 在验证集上循环训练，记录召回、精确率和F1。与基线相比，法条检索召回从0.262提升至0.452，F1从0.161提升至0.349；案例检索召回从0.235提升至0.882； 局限性在于仅在小规模手工标注集上学习，未利用开放式实践者反馈；所有学习集中在单一技能，未按法律领域拆分；未来需引入在线学习与多域拆分。

---

## 421. On the Compression Signatures of Musical Audio

**arXiv ID:** 2612.11811 | [PDF](https://arxiv.org/pdf/2612.11811v1)

**作者:** Rafaela Dias `[一作]` (University of Aveiro), Diogo Pratas `[通讯]` (University of Aveiro)

**关键词:** `Sound` `Classification` `Compression` `Audio`

研究通过对音乐音频进行无损压缩，利用压缩率作为无领域限制的结构复杂度度量，对FMA小型子集8000首曲目提取19个特征，并用于音乐流派、子流派和地理归属分类。 创新点在于将压缩比作为通用特征，验证多种音频无损编解码器与通用压缩器的有效性，首次在大规模音频数据上系统评估NCD、滑动窗口复杂度，并探讨长期复杂度趋势。 使用了12种无损压缩器（TAK、FLAC、WavPack、OptimFROG、gzip、bzip2、LZMA、Zstandard、Brotli等），提取NC、NCD、FFT文本签名特征，并应用MLP、SVM、k‑NN、XGBoost等机器学习分类器。 数据集为Free Music Archive (FMA) 小型子集，包含8个主要流派各1000首共8000首原始MP3/PCM音频。 与传统音频描述符对比，使用全部19特征的MLP在8类流派上达46.23%准确率（AUC‑ROC≈0.82），显著高于12.5%随机基线；NCD在全长音频上表现不佳，滑动窗口NC能捕捉局部纹理变化。 局限包括：使用MP3源音频导致可能的压缩偏差；压缩比对录音幅度敏感；NCD在完整PCM上饱和；对艺术家/乐曲内部结构检测能力有限；数据集存在北美/欧洲偏倚。

---

## 422. Hierarchical Capability Diagnosis: Threshold-Free Diagnosis of Multimodal LLMs from a Single Image

**arXiv ID:** 2612.12011 | [PDF](https://arxiv.org/pdf/2612.12011v1)

**作者:** Bhrij Patel `[一作]` (University of Maryland), Soumyabrata Pal `[通讯]` (Adobe Research)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Vision Language Model` `Reinforcement Learning` `Image` `Multimodality`

针对单张图像下的多模态大型语言模型（MLLM）在视觉问答（VQA）中的能力诊断，提出一种在不依赖标签数据的情况下自动生成多样化问题并构建能力树的方法。 创新点在于：①将“能力-奖励发现”定义为一个优化问题，提出Reward-Integrated Vendi Score（RIVS）评估指标；②设计Hierarchical Capability Diagnosis（HCD）策略，利用目标模型的奖励信息自适应地扩展层次化的能力树；③在冷启动环境下实现能力与问题的联合发现，避免能力模式崩塌。 技术方法包括：层次化能力树构建、基于奖励方差的节点选择策略、问题生成器与验证器、辅助求解器的推理提取、RIVS与Vendi Score计算、窗口式与零锚式RIVS整合。 使用的公开数据集包括：AI2D、ChartQA、DocVQA、TextVQA、WikiArt、COCO、InfographicVQA、RSVQA、VCR、ScreenQA，实验在10张图像/数据集上进行。 与随机、分析式提示优化（APO）、平面能力探索（FCE）、嵌入相似性诊断（ESD）等基线对比，HCD在WRIVS、ZRIVS和#CV指标上均超过基线，且在多数图像上获得显著胜率（≥80%）且Wilcoxon检验p<0.01，外部RL微调实验也显示HCD生成的问题能提升模型的pass@1性能。 局限性包括：仅针对单张图像和静态VQA任务，未考虑多图像/视频或多轮对话；节点选择策略依赖经验手工设置；对目标模型的奖励估计受K次推理次数限制；缺乏理论收敛或样本复杂度分析。

---

## 423. Efficient 3D Human Mesh Recovery via Shortcut Score-Guided Diffusion

**arXiv ID:** 2612.12390 | [PDF](https://arxiv.org/pdf/2612.12390v1)

**作者:** Mingkang Ma `[一作]` (Shanghai Jiao Tong University), Yiyi Zhang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `Pose Estimation` `Diffusion model` `Score-based Model` `Image` `Mesh`

提出FastScoreHMR，训练步长条件的去噪器并结合2D关键点引导，实现单目3D人体网格恢复的快速迭代； 创新点在于：①通过自一致性目标将一次大步等价于两步小步，训练步长条件去噪器；②将关键点回投误差直接引导扩散采样，避免传统优化的高计算成本；③在ScoreHMR框架下实现端到端毫秒级推理； 使用扩散模型（DDIM）与Score-guided refinement、SMPL体型参数化、关键点回投引导、Self-consistency distillation、EMA以及PARE提取的图像特征； 训练集：MPI-INF-3DHP、COCO（使用EFT伪ground-truth和PARE特征）；评估集：3DPW； 与ScoreHMR、Consistency-distilled model及传统优化方法（LGD、LFMM、SMPLify等）对比：FastScoreHMR在3DPW上的PA‑MPJPE为51.4 mm，推理时间仅2.5 ms，端到端时延27.5 ms，比ScoreHMR提升约2.7×，误差仅增加0.3 mm； 局限性：对其他3D视觉任务的适用性尚未验证；依赖关键点检测精度，姿态极端时误差可能放大；仅在单帧评估，未探讨多帧连续性和长时间推理的稳定性。

---

## 424. Robust, Then Precise: Making Video Models Great Point Trackers

**arXiv ID:** 2612.13468 | [PDF](https://arxiv.org/pdf/2612.13468v1)

**作者:** Kolja Bauer `[一作]` (Ludwig Maximilian University Munich), Björn Ommer `[通讯]` (Munich Center for Machine Learning)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Pose Estimation` `Transformer` `Diffusion model` `Video`

通过让视频扩散模型直接预测点轨迹并结合轻量级局部细化，实现了高精度点跟踪 创新点在于将预训练视频模型从仅作特征提取者转变为直接推理对应点的轨迹预测器，并使用跨窗口的外观锚点与历史恢复来保持长序列中的身份 使用预训练的Latent Video Diffusion Transformer（Wan、Cosmos）与自注意力轨迹令牌、RoPE位置编码、轻量级成本体积局部细化器及知识蒸馏 在合成数据Kubric、Point Odyssey上训练，并在十个真实视频基准（DAVIS、Kinetics、RGB‑Stacking、RoboTAP、CroHD、DAVIS corrupted、Horse10、ITTO‑MOSE、Penn Action、TigDog）上评估 相较于以往最强方法，VimoTracker在挑战组平均PCK提升7.6个百分点、TAP‑Vid提升2.1个百分点；蒸馏后的学生模型在保持高精度的同时，帧率提升至≈120fps，显著推进精度‑吞吐 Pareto前沿 对长时间遮挡恢复依赖外观锚点，极端快速变形或极端视觉噪声下仍可能失稳；局部细化仍需额外网络，增加推理复杂度

---

## 425. Three Million Models Are Not Three Million Compilation Problems

**arXiv ID:** 2612.12042 | [PDF](https://arxiv.org/pdf/2612.12042v1)

**作者:** Mohammed Javed Absar `[一作]` (Qualcomm Technologies International Ltd), Muthu Baskaran `[通讯]` (Qualcomm Technologies Inc)

**关键词:** `Programming Languages` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

本文系统地分析了 Hugging Face 2026 年的三百万 LLM，发现它们可归约为四个编译等价类，识别了十二个核心核函数族，并通过 vLLM 对 LLaMA‑3、Mixtral 与 DeepSeek‑V3 的层级结构进行详细跟踪。 创新点在于揭示模型数量与编译多样性高度聚合，仅需四个等价类与十二个核族即可覆盖全部部署模型，并阐明模型层面的低熵结构导致编译问题的“有界性”。 主要技术包括基于 vLLM 的实现剖析、Triton/CUDA 手写核函数、手工融合与 FlashAttention 算法，以及对执行模式（prefill/ decode）和量化格式（fp16/ fp8/ int8）的细粒度变体管理。 数据集来源为 Hugging Face 2026 年 10 月的模型库，统计了 18 个前沿模型家族及其 700 000+ Transformer 子模型的参数与变体。 通过对每个等价类中核函数实现数量、执行模式和量化变体的覆盖率进行量化，证明大约 50 个实现即可覆盖大部分模型，表明编译问题的可控性；相较于传统通用编译方案，显著降低了 kernel 启动与内存往返开销。 限制在于仅聚焦 decoder‑only LLM 并以 vLLM 视角分析，未覆盖 Encoder、跨模态模型或其他框架路径；对极大规模稀疏专家的动态路由与分配仍存在进一步优化空间。

---

## 426. Atmosphere-Aware Place Discovery: Semantic Urban Mapping with Multimodal Vibe Enrichment

**arXiv ID:** 2612.11730 | [PDF](https://arxiv.org/pdf/2612.11730v1)

**作者:** Mikhail Aizinov `[一作]` (Technical University of Munich), Ziyue Li `[通讯]` (Technical University of Munich)

**关键词:** `Machine Learning` `Retrieval` `Recommendation System` `Representation Learning` `Transformer` `Contrastive Learning` `Vision Language Model` `Image` `Text` `Multimodality`

构建了 VibeMap，一个利用多层次文本聚类、视觉-语言模型和地理对比学习的氛围感知城市 POI 检索与探索系统。 创新点：① 使用两级 Leiden 社区检测生成多维氛围 Facet，保留场所多重体验；② 通过 Qwen3‑VL 嵌入为 Facet 自动赋予可解释的 vibe 标签；③ 对稀疏 POI 采用基于邻域的对比学习提升邻域一致性。 技术栈包括：多语言句子嵌入（paraphrase‑multilingual‑mpnet‑base‑v2）、视觉‑语言嵌入（Qwen3‑VL‑Embedding）、Leiden 聚类、对比三元组损失、Qdrant 向量检索、PCA 等。 数据集：从 Google Places 抽取的 1,333 个伦敦 POI（含名称、类别、评论、图片），以及 320 个手工构造的对抗性评估案例。 与 BM25、单聚类 dense 检索（multilingual‑e5‑large、BGE‑M3）对比，VibeMap 在 HR@10 上提升至 10.6%（相对 BM25 全文提升 20%）；视觉增强在视觉显著类别提升 21pp；对比学习显著提升邻域一致性（从 0.621 提升至 0.758）。 局限：仅在伦敦评估，跨城泛化未知；图片覆盖不足，视觉与文本标签不完全对齐；高密度类别（如 Food）需细化子 vibe；对比学习使用固定负样本，阈值与半径设置经验性。

---

## 427. Seen2Map: Generative 3D Scene Priors for Active Mapping

**arXiv ID:** 2612.12324 | [PDF](https://arxiv.org/pdf/2612.12324v1)

**作者:** Jiahui Zhang `[一作]` (Boise State University), Yu Zhang `[通讯]` (Boise State University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Auto Encoder` `Flow-based Model` `Rectified Flow` `Point Cloud`

提出Seen2Map框架，利用生成式3D场景先验快速生成视角选择，完成主动3D映射。 创新点包括视锥引导的3D先验投影、基于流匹配的地图约束生成、以及联合覆盖生成式重规划，显著减少候选视角搜索。 采用3D VAE编码、视锥特征投影、rectified-flow生成网络、联合覆盖评价与两步lookahead规划等技术。 使用Matterport3D室内数据集和Macarons++室外基准进行训练与评估。 与Random Walk、SCONE、MACARONS、FisherRF、MAGICIAN等方法对比，实验显示在室内外均取得最高AUC和覆盖率，早期探索更快，最终覆盖率提升显著（室内提升38.5%，室外提升44%）。 局限在于仅适用于离线已知摄像机姿态的静态场景，未考虑连续轨迹优化、定位误差、动态环境及语义驱动的任务。

---

## 428. PDG: A Power-Decoupled Graph Index for High-Dimensional Reverse k-Nearest Neighbor Search

**arXiv ID:** 2612.12994 | [PDF](https://arxiv.org/pdf/2612.12994v1)

**作者:** Siyuan Liang `[一作]` (Beijing Institute of Technology), Guoren Wang `[通讯]` (Beijing Institute of Technology)

**关键词:** `Databases` `Retrieval` `Computational Efficiency` `Compression` `Image` `Audio`

提出了PDG（Power‑Decoupled Graph）——一种单图索引，通过在原空间直接使用功率距离搜索来实现高维可变k的逆k最近邻（RkNN）查询，并通过BMC压缩来消除逆列表与k相关的拓扑。 核心创新在于：
- 对功率距离场的共享秩统计结构进行理论分析，证明所有k≤K共享相同的凸收缩性质和k不变的方向射线残差上界；
- 通过“功率距离搜索+零回退BMRC”实现无逆列表、单图、支持动态插删的RkNN；
- 引入Bounded Monotonic Radius Compression（BMRC）对k‑NN半径表进行log‑anchor分段量化，压缩3.37×，并保持99%以上召回率。 主要技术包括：
- Euclidean提升与功率距离定义；
- 单图导航与单阶段L2功率距离搜索；
- Bounded Monotonic Radius Compression（BMRC）量化与解码；
- 动态维护（插入/逻辑删除）通过内部RkNN搜索与局部k‑NN刷新实现；
- 采用NSG等原空间邻近图与MRNG剪枝。 在五个高维基准上评估：SIFT1M（128D）、GIST1M（960D）、WIT1M（2048D）、YouTube Audio（128D）以及Synth‑Contrast（64D，极高半径对比）。 与HRNN、HNSW‑SFT/HNSW‑RDT等基线对比：PDG在同一recall下的吞吐量提升1.5–2.1×，持久辅助空间缩小4.2–5.2×；在变k与混合k工作负载下仍保持最高召回；在20,000次连续插删后平均召回率保持≥99.6%，与完整重建相差≤0.03个百分点。 局限性包括：
- 依赖精确或近似k‑NN半径表，若半径估计误差过大则召回受影响；
- 对极端密度差异或高动态更新的worst‑case影响尚未严格证明；
- 目前仅支持逻辑删除（不做物理压缩）及顺序插删，非并发更新需额外同步；
- 对于非常高维（>2000D）且稀疏特征的场景，图遍历开销仍可能较大。

---

## 429. Observation-Guided Coordination of Geometry and Local VLA Policies for Long-Horizon Manipulation

**arXiv ID:** 2612.12633 | [PDF](https://arxiv.org/pdf/2612.12633v1)

**作者:** Huacong Xu `[一作]` (Zioneer Robotics), Yitong Li `[通讯]` (Zioneer Robotics)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Large Language Model` `Prompt Engineering` `Image` `Text` `Multimodality`

提出了一种基于HexaShell的状态化执行框架，将局部视觉语言动作（VLA）与几何规划相结合，并引入Monitor机制实现抓取/放置的视觉验证与释放前的开启完成判定。 创新点在于：①设计了监控机制实现候选抓取与提取的视觉验证、释放前的开启完成判定；②在同一规划循环中实现状态记忆与任务技能驱动的多阶段交接；③通过Monitor在VLA与几何工具之间实现可追溯的执行边界。 采用的技术包括：代码生成式规划器、三视角感知与几何测量、局部VLA工具（如run_vla）、Monitor视觉判断、位置记忆、任务预设技能、GPT-6-astra等。 使用的数据集为RoboCasa 365 RC50，包括50个任务（atomic‑seen、composite‑seen、composite‑unseen），每个任务在30/39个保留试验中进行评估，使用预训练场景和对象。 比较方法：将改进的Monitor混合框架与原HexaShell基线和历史接触辅助混合进行对比，评估终端成功率、工具调用次数、控制步数和时间；在50任务上实现85.60%成功率（与HexaShell 85.6%相当），使用任务技能时提升约19个百分点。 局限性：仅在仿真环境中评估，未验证真实机器人；难以单独分离VLA、Monitor、记忆和交接的贡献；未与完整HexaShell提交直接匹配；未给出纯推理时间或成本比较；并且只能说明相对性能而非绝对优越性。

---

## 430. Agents in the Archive: Does an Agentic Loop Improve LLM Transcription and Extraction of Historical Print?

**arXiv ID:** 2612.11774 | [PDF](https://arxiv.org/pdf/2612.11774v1)

**作者:** Paul Götz `[一作]` `[通讯]`, Paul Götz

**关键词:** `Computation and Language` `Recognition` `Transformer` `Large Language Model` `Agentic AI` `Image` `Text`

本文开发并评估了一个名为Mabillon的开放源代码代理，利用循环和放大技术让模型在读取历史印刷文档时先检查自身输出、对照原始图像纠正错误，然后再提交最终结果，比较其与单次调用的性能差异。 创新点在于首次系统性地将代理循环与局部放大（zoom）相结合，用模型自检与图像对照的方式改进输出，并在同一模型、同一图像下对比单次调用与代理循环的效果，揭示模型选择比工作流更关键。 主要技术包括大型语言模型（Claude Haiku 5.5、GPT‑6.1 Sol 等）、图像裁剪与放大工具、JSON 模式校验以及基于 pi‑agent 的开放源代码代理框架。 使用六类印刷来源（公报、城市目录、地址簿、餐厅指南、烹饪书籍等）共计约1500‑2008 年的页面数据集，涵盖多语言、不同印刷格式。 评估方法：对同一模型、同一图像、同一输出模式，分别采用单次调用和代理循环两种工作流；在两项显著对比中，代理显著降低字符错误率（CER）并提升提取条目的 F1；其余对比未显著提升但成本提高 1–10 倍；总体结果表明模型选择对性能影响更大。 局限性包括：代理在大多数情况未能带来显著提升且计算成本上升；效益主要体现在单页严重错误时；实验仅覆盖印刷文档，对手写文本的适用性未知；缺乏更大规模、多模型、跨来源的验证。

---

## 431. Quotient Equality in Sparsely Presented Finite Ternary Gamma Semirings

**arXiv ID:** 2612.11872 | [PDF](https://arxiv.org/pdf/2612.11872v1)

**作者:** Chandrasekhar Gokavarapu `[一作]` (Acharya Nagarjuna University), Sajani Lavanya Madasi `[通讯]` (Government College Autonomous)

**关键词:** `Computational Complexity`

研究了有限三元 Γ-半环在稀疏单点表下的等价判定问题，提出了基于单点翻译与 Horn 闭包的判定算法，并给出了复杂度阈值。 首次将等价判定转化为单点翻译闭包和 Horn 闭包，确立单输出情况在对数空间可解、双输出情况 P-完全的复杂度边界，并通过“消除”表的深度二阈值实现多项式空间上界。 采用单点翻译与合并、Horn 归结、半环构造与深度二翻译词的有限性分析，以及归结到布尔电路值问题的多项式时间归约。 构造了基于循环群、矩阵单位与纤维映射的稀疏三元表实例，并将电路转化样例作为实验数据集。 对比了全轨道枚举与深度二单点翻译方法，实验表明深度二方法显著减少上下文评估次数，在大规模实例上保持多项式时间/空间性能，并验证了理论复杂度。 仅在“消除”表（翻译词深度二）或单输出/单点种子限制下取得多项式时间；对于一般关联表，仍存在未知的高复杂度或指数规模的翻译闭包问题。

---

## 432. ProSPECT: Progress-State Consistency for Task Progress Tracking and Error Propagation Control in LLM Agents

**arXiv ID:** 2612.12854 | [PDF](https://arxiv.org/pdf/2612.12854v1)

**作者:** Tengda Guo `[一作]` (Tsinghua University), Shao-Lun Huang `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Agentic AI` `Explainability and Interpretability` `Transformer` `Large Language Model` `Sequential` `Text` `Benchmark`

提出了Task Progress Tracking与ProSPECT框架，实现LLM代理的进度跟踪和错误传播控制。 将任务进度视为外部状态，通过前后一致性验证和局部反馈实现实时错误检测与纠正，提供可解释、低耦合的过程控制。 采用外部进度状态表、规则+LLM双层一致性检测、结构化LLM验证器以及局部修复控制。 使用WebShop、τ^2-bench、AppWorld三个长序列工具交互基准，并构建ProSPECT-Diag诊断基准。 与Reflexion、Critic+Rollback等基线相比，ProSPECT在WebShop SR提升约32%（从19.8%升至52.0%），在τ^2-bench、AppWorld上也获得最高任务成功率，并在进度检测与错误定位上实现最高F1、最短检测延迟。 仍需人工标注诊断数据，且在极端长序列或高度约束场景下的检测覆盖率略低。

---

## 433. The Encoding Complexity of Two Dimensional Range Minimum Data Structures

**arXiv ID:** 2612.13388 | [PDF](https://arxiv.org/pdf/2612.13388v1)

**作者:** Gerth Stølting Brodal `[一作]` (Aarhus University), Pooya Davoodi `[通讯]` (Polytechnic Institute of New York University)

**关键词:** `Data Structures and Algorithms` `Optimization`

研究二维范围最小查询问题的编码模型，提出空间最优的O(Nm)位编码数据结构并给出构造与查询方法。 证明编码复杂度下界Ω(Nm)位是可达的，并构造了一套基于层次分解与连通分量的编码，使空间与下界匹配。 采用树结构编码、连通组件分区、层次化分解、L-相邻关系、DFS遍历以及区间并查集等技术实现高效编码。 本文主要是理论分析与算法构造，没有使用具体实验数据集。 与已知上界O(N·min{N,m})位和下界Ω(Nm)位进行比较，证明自身实现了上界等于下界；查询时间为O(N)，但需要解码整个编码。 查询速度慢（需要全量解码），常数因子较大，构造时间未给出且是否能实现O(Nm)构造时间仍是开放问题。

---

## 434. ARGOT: Detecting Zero-Day Vulnerabilities via Natural-Language Intermediate Representation

**arXiv ID:** 2612.13651 | [PDF](https://arxiv.org/pdf/2612.13651v1)

**作者:** Zhijie Liu `[一作]`, Zhiqiang Lin `[通讯]`

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `AI Code Assistant` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Agentic AI` `Text`

提出了Argot框架，利用自然语言中间表示（NLIR）实现基于LLM的零日漏洞自动发现。 核心创新是将已知漏洞抽象为可复用的自然语言漏洞表示（vNLIR）并与目标仓库功能描述（rNLIR）对齐，实现漏洞知识的可组合、可迁移和可定位。 使用大语言模型（Claude Sonnet 5/Opus 5、GPT 5.6 Luna）进行功能摘要、拆分、重写和检索，结合向量检索、分层聚类和验证代理进行PoC验证。 构建了包含59,896条vNLIR的数据库（来自NVD CVE+补丁/GHSA），并在100个热门开源仓库（10种语言、Web/AI/CLI三类）上进行评测。 与MoCQ、Claude Code、BACAgent、Vul‑RAG等基线比较，Argot在相同LLM基准上实现了精度87.72%、召回率66.42%和F1‑score75.60%，比传统方法提高约5倍召回，且在Claude Opus 5下更进一步提升至87.59%/86.81%/87.20%。 主要限制包括对LLM的非确定性、对训练数据的依赖、验证代理对威胁模型假设的敏感性，以及在缺乏补丁或GHSA时生成vNLIR的困难。

---

## 435. Hyperbolic Embedding Layers for Language Modeling

**arXiv ID:** 2612.13362 | [PDF](https://arxiv.org/pdf/2612.13362v1)

**作者:** Daniela Noemi Rim `[一作]` (Universidad de Palermo), Heeyoul Choi `[通讯]` (Handong Global University)

**关键词:** `Computation and Language` `Representation Learning` `Transformer` `Large Language Model` `Text` `Sequential`

提出了一种模块化的双曲空间嵌入层，可嵌入到现有Transformer架构中，提高语言建模效果。 创新点在于将双曲几何嵌入与Euclidean Transformer无缝结合，并使用Riemannian优化实现端到端训练，兼顾层级结构表达与参数效率。 使用Poincaré球模型、对数映射到切空间、指数映射回球、Riemannian Adam优化，并在Reformer和nanoGPT等Transformer骨干上实现。 主要使用PTB、WikiText-2、Text8、Wiki103、OpenWebText等标准语言建模数据集。 通过与Euclidean基线在PPL、熵、概念蕴含和SentEval探测任务上的对比，双曲模型在相同或更少参数下PPL下降、熵降低、蕴含准确率提升，整体性能显著优于基线。 在大型预训练模型规模化时提升有限，Riemannian优化与映射操作增加实现复杂度与计算开销，且对极大规模语料的泛化效果尚需进一步验证。

---

## 436. Tri-Component Attention Profiling for Training-Time Backdoor Defense in Multimodal Large Language Models

**arXiv ID:** 2612.13048 | [PDF](https://arxiv.org/pdf/2612.13048v1)

**作者:** Hao Fang `[一作]` (Shandong University), Runmin Cong `[通讯]` (Shandong University)

**关键词:** `Artificial Intelligence` `Adversarial Attack` `Transformer` `Large Language Model` `Vision Language Model` `Multimodality`

提出并实现了基于三组件注意力分配差异的无监督后置反制方法TCAP和其训练时版本TCAP++，用于检测并消除多模态大语言模型微调过程中的后门攻击。 利用系统提示、视觉令牌与用户查询三组件的注意力分配差异作为统一触发信号；提出Task‑Anchored Attention Referencing和Online Gradient Gating实现单轮训练时的后门抑制；结合高维协方差收缩实现鲁棒的一类检测。 三组件注意力分析、Gaussian混合模型、EM投票、Ledoit‑Wolf收缩协方差、一类Mahalanobis距离、基于任务一致性的参考构建、在线梯度屏蔽。 ScienceQA、PhD、DocVQA、Recap‑COCO、SEED‑Bench；对InternVL2.5、LLaVA‑NeXT、Qwen3‑VL三种8B MLLM进行评估。 与BYE、Random Drop、SampDetox等基线比较；TCAP++在所有15种组合中将ASR降至≤0.37%，保留CP与TCAP相当，检测F1超过95%，GPU时耗比TCAP低约35‑40%。 仍需基模型任务一致性筛选；对极少量或隐蔽触发器检测灵敏度有限；需要多次迭代更新参考，超参数调优；对全局分布式触发效果不如单纯后置法稳健。

---

## 437. Decoupled Access for Integrated Terrestrial--Non-Terrestrial Networks

**arXiv ID:** 2612.12856 | [PDF](https://arxiv.org/pdf/2612.12856v1)

**作者:** Sourav Mukherjee `[一作]`, Petar Popovski `[通讯]`

**关键词:** `Information Theory`

---

## 438. Coordinated Bidding Mechanism for Value Maximizers with Budget and ROI Constraints in Second Price Auctions

**arXiv ID:** 2612.12716 | [PDF](https://arxiv.org/pdf/2612.12716v1)

**作者:** Xiaodong Liu `[一作]` (Renmin University of China), Weiran Shen `[通讯]` (Renmin University of China)

**关键词:** `Computer Science and Game Theory` `Optimization` `Tabular` `Finance Related`

设计了一套协调 auto‑bidding 机制，结合投标旋转、Shapley‑价值分配与延迟信用账户，实现在内部买家之间的支付节省与信用共享。 创新点在于将贡献导向的 Shapley 分配与信用延迟机制结合，既保证收益在核心内，又通过信用账户支持未来竞价；并给出预算与 ROI 约束下的理论保证。 使用了二价拍卖理论、Shapley‑价值分配、基于现金预算与 ROI 的在线 pacing 算法、线性规划对比基准、仿真与 A/B 实验。 实验数据包括合成实验（100,000 次拍卖、8 买家）和真实广告平台 17 天 A/B 测试（约 2.5 亿次拍卖）。 通过与独立竞价、简单旋转、赢家信用、平均信用等方法对比；合成实验中平均联盟价值提升约 7.6%，A/B 测试中广告主价值提升 2.2%；信用分配显著影响单买家价值分布。 局限性包括受预算异质性和信用释放时机影响，信用不可提现且仅用于后续竞价；在极大预算或延迟释放时效果下降；实验范围局限于特定平台与市场结构。

---

## 439. Do Empathy Rewards Reflect Real Users?

**arXiv ID:** 2612.12758 | [PDF](https://arxiv.org/pdf/2612.12758v1)

**作者:** Xinche Zhang `[一作]`, Sen Song `[通讯]`

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Supervised Fine-Tuning` `Text`

通过对多种情感支持奖励模型进行验证与训练，研究其在对话中的有效性与偏差，并揭示训练过程中奖励对回应策略的影响。 首次在真实用户对话日志上对情感奖励进行检验，并系统比较多种奖励模型在训练时对问答比例、语言切换等行为的放大效应。 采用群相对策略优化（GRPO）和低秩适配（LoRA）对Qwen-2.5-7B-Instruct模型进行微调，并使用多重奖励评估与对比实验。 使用WildChat与ShareChat的情绪支持对话数据集，并构建多种奖励模型（PsychoCounsel、Rubric judge、Simulated user、WildReward-4B 等）和对照组（随机奖励）。 在held‑out用户对话中对比问答比例、AUC、漂移等指标，发现训练对奖励模型的排序偏好在一定程度上被放大，语言切换现象仅在训练中出现。 局限性在于奖励验证主要依赖模型内部日志，可能未覆盖所有用户情境；不同奖励模型对语言偏好影响较大，缺乏跨语种通用性评估。

---

## 440. A Small-Model Approach to Zero-Shot Perturbation Response Prediction

**arXiv ID:** 2612.12026 | [PDF](https://arxiv.org/pdf/2612.12026v1)

**作者:** Yusif Mukhtarov `[一作]` (Bahcesehir Cyprus University), Igor Molybog `[通讯]` (University of Hawaii at Manoa)

**关键词:** `Machine Learning` `Drug Discovery` `Biomedical Data` `Tabular`

构建了一个紧凑的零样本组合预测模型，用已测的其他细胞系的扰动响应直接预测目标细胞系的基因表达变化。 证明大规模生成模型并非必需，且模型在不需要单细胞预训练、仅使用少量参数的情况下，能在公开基准上取得最佳平均排名，且能评估不同数据源的贡献。 使用核岭回归、逐基因岭回归、三层小型神经网络、DE 头以及响应构造方法，对扰动响应的方向与幅度分别建模。 主要使用 H1 训练/验证/测试扰动数据，外部扰动响应来自 IFN-γ/β、TNF-α、Insulin、TGF-β、K562、RPE1、KOLF2.1J 等公开 Perturb-seq 数据集。 与 26 个公开参赛者以及六个对照基线对比，采用 7 个评价指标的平均排名进行综合，模型平均排名 8.43，领先最强参赛模型并位列前 10，且在多指标上表现均衡。 仅能在至少有其他细胞系测量的扰动上预测，单个扰动幅度的全局尺度压缩导致误差；添加外部细胞系数据往往降低预测质量；未验证在无外部数据或多细胞系无扰动时的表现。

---

## 441. Optimizing in the Cloud Compression of Files

**arXiv ID:** 2612.12904 | [PDF](https://arxiv.org/pdf/2612.12904v1)

**作者:** Pinki Pinki `[一作]` (BITS Pilani), Vinayak Naik `[通讯]` (BITS Pilani)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Compression` `Optimization` `Text`

研究了在 AWS EC2 环境下使用 Zstandard 压缩不同文件类型和大小时，压缩级别、实例类型与压缩时间、压缩比和成本之间的权衡。 提出了“金手指”概念，即在压缩级别9和 c5.xl 实例上实现压缩比、时间和成本的最优平衡，并对压缩级别和实例类型的组合进行了系统性评估。 采用 Zstandard（zstd）压缩算法，在 Python 脚本中集成 psutil 监控，并在 AWS EC2（c5.2xl、c5.xl、m5.xl、t2.xl、t3.xl）实例上进行实验。 使用 Enron 邮件数据集（EDRM）中的 176 GB 文件，包含 201 种扩展，重点测试了 doc、pdf、ppt、xls、xml 等五种类型的 50 MB、100 MB、250 MB、500 MB tar 包。 通过比较不同压缩级别（3–22）和实例类型的压缩时间、压缩比和成本指标，发现压缩级别9在保持较高压缩比的同时，压缩时间和成本相对合理；c5.xl 实例在速度和费用之间取得最佳平衡。 局限性包括仅测试了五种文件类型、仅覆盖了 C、M、T 系列实例、未考虑 GPU/加速实例，以及实验环境仅限于单一云供应商（AWS）和单一区域，缺乏跨平台或多租户的实测。

---

## 442. Inferential Theory of Learning as a Framework for Test-Time Computation in Foundation Models

**arXiv ID:** 2612.12325 | [PDF](https://arxiv.org/pdf/2612.12325v1)

**作者:** Mohit Prabhushankar `[一作]` (Georgia Institute of Technology), Ghassan AlRegib `[通讯]` (Georgia Institute of Technology)

**关键词:** `Machine Learning` `Computational Efficiency` `Explainability and Interpretability` `Large Language Model`

提出基于 Michalski 推理学习理论（ITL）的测试时计算框架，将基础模型视为多策略推理系统； 创新点在于将经典 ITL 与概率扩展、信息瓶颈原则相结合，形成统一的资源感知推理、提示与代理 AI 的描述与优化方法； 主要使用理论推导、信息瓶颈原理、概率建模与转化运算（transmutation）语义分析； 未使用实验数据集，论文以理论与概念框架为主； 论文未进行实验对比，所述方法基于理论推导，未给出具体性能指标； 局限在于缺乏数据驱动的转化策略估计与实现细节，依赖假设且未展示可操作的采样或学习算法，难以直接验证其效能。

---

## 443. Permission-Aware Answer Caching for the Agentic Web

**arXiv ID:** 2612.11779 | [PDF](https://arxiv.org/pdf/2612.11779v1)

**作者:** Gaurang Kher `[一作]` `[通讯]` (Atlassian Inc), Gaurang Kher (Atlassian Inc)

**关键词:** `Databases` `Safty and Privacy` `Retrieval` `Computational Efficiency` `Retrieval-Augmented Generation` `Text`

提出了一种权限感知答案缓存机制，利用答案的来源证明（provenance）在跨用户重用时保证不会泄露受限内容。 创新点在于把答案 provenance 与实时授权检查结合，提供可证明的安全性，并对不完整 provenance 的泄露风险进行定量阈值分析。 技术手段包括语义答案缓存、权限指纹哈希、ACL 版本化与线性化一致性检查、检索增强生成（RAG）以及并发撤销一致性控制。 实验使用 QQP、MRPC、PAWS 等句子相似度数据集，Les Misérables 合作图生成的 ACL 以及真实的 earned‑hit 查询工作负载。 与无安全检查（UNAWARE）和禁用跨用户重用（DISABLE）做对比，安全率为0%，覆盖率在不同权限敏感度下恢复了5%–24%；授权成本仅为生成成本的 10⁻⁶ 倍，缓存命中率约83%，实现显著的延迟与成本下降。 局限性包括：验证仅在模拟环境和单机原型，缺乏公开的真实查询与权限 Provenance 数据；依赖完整 provenance 捕获；指纹收益受用户授权集中度影响；未在大规模分布式部署上评估。

---

## 444. Lifelong Geometric Optimization of Roadmap Networks Accounting for Multi-Robot Motion Interference and Varying OD Demand

**arXiv ID:** 2612.13398 | [PDF](https://arxiv.org/pdf/2612.13398v1)

**作者:** Zhe Liu `[一作]`, Hesheng Wang `[通讯]`

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Autonomous Driving` `Graph Neural Network` `Reinforcement Learning` `Graph` `Tabular` `Time Series`

提出一种几何优化框架，对多机器人系统的路网进行拓扑保持的几何细化，以减少运动冲突并提升系统吞吐量。 创新点在于：①首次将机器人运动干涉与时空变动的OD需求联合建模；②构造干涉图与OD加权，使得路网细化能自适应高负载通道；③设计两种互补求解器——快速的显式优化（JAO-TP）和深度强化学习驱动的全局探索（PRO‑MAPPO）。 采用的技术包括：基于SDF的对偶干涉能量计算、焦点A*候选路径加权的OD需求映射、曲线Bezier参数化、联合残差优化与拓扑投影、以及基于关系图注意力的多智能体MAPPO。 实验数据集：工业仓库的三张真实路网（Map 1–3）以及一张基准路网（Map 0），共计约18k–63k个顶点，包含数百至上百台机器人；并收集了两组不同运营周期的任务模式，用于验证OD加权效果。 与四个基线（ODRM、IMRO、CBLS、DSTS）对比，JAO‑TP在所有图上可实现 6–23% 的干涉能量下降，PRO‑MAPPO 在大图上进一步提升至 11–41%；平均重叠次数下降 10–24%，平均重叠度下降 15–21%；在 72 h 运营实验中，吞吐量提升 60–91%，行程距离缩短 45–70%，死锁率下降 23–45%。 局限性包括：需事先提供可行路网并手动设定参数；离线优化耗时较长（尤其是 PRO‑MAPPO 的 RL 训练）；目前仅针对非全方位运动学的机器人；对极端动态任务需求的实时适应仍有限；大规模网格的可扩展性尚待进一步验证。

---

## 445. Time-optimal dynamic exact size counting in population protocols

**arXiv ID:** 2612.12828 | [PDF](https://arxiv.org/pdf/2612.12828v1)

**作者:** Zachary Graeber `[一作]` (University of California), David Doty `[通讯]` (University of California)

**关键词:** `Distributed, Parallel, and Cluster Computing`

提出了一种在群体协议模型下可应对任意时间内出现的主体增减的动态精确计数协议，能够在期望 O(log n) 并且以高概率 O(log n) 的时间内收敛到当前主体数，并且在无进一步改变的情况下维持正确计数的时间为多项式（至少 Ω(n^10)）。 核心创新包括：
- 通过三层设计（粗略估计、领导者选举、精确计数）实现对主体数的快速且鲁棒的更新；
- 消除先前工作中估计值“中间状态”不确定性的缺口，保证即使估计值在多个常数倍范围内波动也能保持正确；
- 引入新的空间复杂度定义，使得空间使用与实际计数值相关而非初始配置中的最大整数；
- 给出关于收敛时间与保持时间、空间使用之间的下界与上界，证明该协议在这三方面都是最优的。 采用的技术手段包括：
- 群体协议的随机配对与并行时间度量；
- 通过几何随机变量与流行病传播实现粗略估计；
- 采用衰减强度的随机 ID 竞争来检测估计的上限；
- 领导者选举利用可退化的信号进行竞争与自我提升；
- 大量概率工具（Markov、Chernoff、Chebyshev、介值定理等）用于分析收敛、保持和空间下界；
- 通过“孤立子群”与鸽笼原理构造不可接受的状态空间，从而证明空间下界。 本研究为理论分析性质，未使用任何实验数据集；所有结果均基于数学证明与概率论。 与先前工作（Doty‑Eftekhari、Kaaser‑Lohmann 等）相比，本文提供的协议在
- 收敛时间上保持 O(log n)（比先前的 O(log n+log log n) 更优），
- 空间使用达到 O(log n+log log n) 位（与先前的 O(log^2 + (log log n)^2) 相比显著减少），
- 保持时间为多项式（至少 Ω(n^10)），而先前仅给出多项式但未证明最优。表格与定理表明该协议在空间与时间两方面都达到了理论下界。 局限性包括：
- 仍依赖无限随机性（假设每次交互有足够多的随机掷硬币），实际实现需考虑有限随机源；
- 证明与实现均基于理想的均匀随机配对，实际分布式系统可能不满足这一假设；
- 只在群体协议模型下证明，无法直接推广到更一般的网络拓扑；
- 对于极大规模的 n，所需的多项式保持时间虽然可接受，但在某些实际应用中可能仍然过长；
- 空间下界证明依赖于“最大计数值”定义，若未来出现更严谨的空间度量，仍可能需要进一步改进。

---

## 446. Multimodal Keyword Spotting: The UZH-CL Submission to the MISP 2026 Challenge

**arXiv ID:** 2612.12641 | [PDF](https://arxiv.org/pdf/2612.12641v1)

**作者:** Lina Na `[一作]` (University of Zurich), Volker Dellwo `[通讯]` (University of Zurich)

**关键词:** `Sound` `Recognition` `Transformer` `Vision Language Model` `Prompt Engineering` `Audio` `Video` `Multimodality`

使用Qwen3‑Omni基础模型的音频与视觉编码器，结合可学习的WavLM融合门控模块，针对MISP 2026三模态关键词检测挑战构建了鲁棒的查询‑示例系统。 创新点在于将大规模多模态基础模型前端与门控音频融合相结合，提出四阶段噪声训练历程和针对 OOV 的细粒度微调，实现对噪声与说话人多样性的高容忍。 采用Qwen3‑Omni音频/视觉编码器、WavLM‑Large音频流、门控残差融合、跨模态匹配器（VGM、MAM）、Wavelet Prompt Tuning等技术。 使用MISP‑QEKS数据集（LRS2音频+口型段混合真实背景噪声，约193.6h、9,830关键词、610k对），并在公开/隐藏评估集上测试。 与官方基线相比，本系统单模型在blind评估中达到inset/​outset AUC 0.8994/0.9365，超过基线并夺得首位；多检查点集成略有提升。 局限在于对音频时序压缩的依赖，若进一步降低帧率或引入更复杂的视觉特征，性能可能仍有限；Wavelet Prompt 方案虽然轻量，却缺乏帧级时序信息，导致匹配效果不如双流融合。

---

## 447. Cross-Geometry Supervised Projection Learning for CT in Generalized Radon Space

**arXiv ID:** 2612.12525 | [PDF](https://arxiv.org/pdf/2612.12525v1)

**作者:** Hanze Liu `[一作]`, Deyu Meng `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Convolutional Neural Network` `Image` `Biomedical Data` `Computed Tomography`

论文提出了一个跨几何的投影预测框架 S-GRS，直接在 Generalized Radon Space（GRS）中用监督学习实现投影补全、几何转换和多几何融合。 创新点在于：①使用 GRS 的共享坐标域，使单一模型即可处理并转换多种 CT 几何；②采用连续卷积对不规则射线集合编码，配合局部隐式解码器实现任意目标射线的预测；③该预测器可与重建网络无缝端到端训练。 采用的技术包括：GRS 表示、连续卷积（基于 cardinal spline 基函数）、局部隐式网络（LIIF 风格）以及监督损失与可微重建网络联合训练。 数据集为 NIH‑AAPM‑Mayo Clinic 低剂量 CT Grand Challenge 2016 数据集，包含 5,376 训练切片和 560 测试切片。 与 per‑object GRS 拟合、传统重采样+卷积网络（FCI‑Net、SIN 等）以及多几何融合基准对比，S‑GRS 在投影误差上比网格网络低 10‑30%（Projection L1 / NRMSE），在重建质量上提升 2‑4 dB PSNR，推理速度提升 10³‑10⁴ 倍，端到端训练可再提升 2.3 dB。 限制：模型需已知各扫描器的视角/探测器间距以校准距离尺度；目前仅在固定几何集上训练，无法自动推断未知几何的尺度，且对极稀缺视角的泛化仍有限。

---

## 448. EnRoute3D: Active 3D Exploration in Occluded Spaces with Mobile Manipulators

**arXiv ID:** 2612.13083 | [PDF](https://arxiv.org/pdf/2612.13083v1)

**作者:** Jiamei Ren `[一作]` (Beijing Institute of Technology), Wenjie Song `[通讯]` (Beijing Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Mesh` `Point Cloud`

本文提出一种名为 EnRoute3D 的路线引导分层框架，结合主动感知任务和连续观测窗口，实现移动机械臂对盲区的高效探索。 创新点在于：①引入模式引导的视角生成与几何可达性筛选，充分保留视角与基座支持的多对多关系；②利用参考路线组织盲区观测任务，并通过连续观测窗口在单条轨迹上实现互补视角；③将臂任务与基座任务层次化，显著提升盲区覆盖率与探索效率。 技术手段包括：基于几何可达性（RV/InvRV/SRV）与碰撞过滤的视角与基座支持筛选；前沿与未知空间可见度评分的模式分配；多目标任务生成与ATSP路线规划；局部逆运动学、MINCO连续轨迹规划与基于A*的路径初始化；以及在线地图更新与增量式重规划。 实验使用仿真环境（Office、Boardroom、Warehouse）和真实实验平台（AgileX Ranger Mini + Galaxea A1），并未使用公开数据集，而是通过自建的三维网格地图和实时传感器数据进行评估。 与基准 WG‑NBVP（仅使用手臂RGB‑D）以及其配合底盘LiDAR的版本相比，EnRoute3D 在盲区覆盖率上提升约30–35%，90% 覆盖时间缩短超过50%，且在相同时间预算下基座行驶距离和臂关节运动量更低，展示了更高效、更完整的盲区探索性能。 局限性包括：只针对单一移动机械臂；未加入语义引导或多机器人协作；对高度受限的环境（如超高障碍物）覆盖仍有限；以及在复杂多层结构中路线与任务分配的可扩展性待进一步研究。

---

## 449. AgentMimic: Cross-Embodiment Transfer for Humanoid Whole-Body Control with Agentic Weight Editing

**arXiv ID:** 2612.12289 | [PDF](https://arxiv.org/pdf/2612.12289v1)

**作者:** Jason Chen `[一作]` (University of Southern California), Daniel Seita `[通讯]` (University of Southern California)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Time Series`

利用 AgentMimic 系统在不使用梯度训练、无需原始训练数据或 GPU 的前提下，通过四个 LLM 代理对预训练的全身控制器（如 SONIC、SuperMimic）的权重进行编辑，实现跨形态人形机器人的控制迁移。 创新点包括：① 将 LLM 代理组织成闭环循环，自动识别并编辑网络权重，实现可解释的政策迁移；② 通过权重空间编程直接修正形态差异，而非传统的再训练或微调；③ 证明在多种机器人（Unitree H2、R1、Booster T1）上均可获得显著性能提升，且不需要 GPU 训练。 技术手段：四个 LLM 代理（Network、Study、Edit、Sim-to-Real）协同工作；使用 Claude Sonnet/Opus/Fable 生成并验证权重编辑；基于 MuJoCo 仿真进行闭环测试并加入控制延迟与物理随机化；对 SONIC、SuperMimic 控制器进行权重编辑；使用权重空间编程和内部表示分析。 数据集：190 条 LaFAN1 与 AMASS 运动片段用于调优；在 67,953 条保留测试运动上评估；在 R1、T1 等机器人上进一步验证。 对比方法：直接迁移、Any2Any、SuperMimic 训练、TRACE 训练；在 Unitree H2 上，AgentMimic 的归一化跟踪回报达 0.795，超过 TRACE（0.758）及其他基线；在 R1、T1 上亦显著提升（0.725、0.382）；所有实验均未使用 GPU 训练。 局限性：依赖 LLM 计算资源与推理能力，编辑过程相对复杂；只能修正已有权重的表达范围，无法突破机器人硬件极限（如转矩不足导致的跌倒）；对不同网络架构的适配仍需手工配置；大规模多体或多模态迁移的可扩展性待进一步验证。

---

## 450. Evaluating ImageNet Xception and Radial Fourier Features alongside Frozen CLIP for Deepfake Detection

**arXiv ID:** 2612.12587 | [PDF](https://arxiv.org/pdf/2612.12587v1)

**作者:** Ashish Pandey `[一作]` (Tribhuvan University), Subarna Shakya `[通讯]` (Tribhuvan University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Anomaly Detection` `Convolutional Neural Network` `Transformer` `Vision Language Model` `Image` `Video`

本文通过将冻结的CLIP特征与ImageNet Xception空间特征和径向傅里叶频谱特征融合，构建MDFF模型，评估其在多源深度伪造检测任务中的效果。 创新点在于提出多域特征融合框架，并通过输入抑制诊断探究各特征对性能的具体贡献，验证了冻结特征在不同域上的组合效果。 技术手段包括冻结CLIP ViT-B/32、ImageNet预训练Xception和FFT径向功率谱提取；在此基础上训练包含SE、注意力加权融合的多层感知机分类头；采用宏AUC、帧加权AUC、Pooled AUC等多种指标进行评估。 使用的数据集包含FaceForensics++（含DeepFakeDetection）、Celeb-DF、Deepfake Detection Challenge（DFDC）和Human-Indistinguishable Deepfake（HiDF），共计191,876帧，采用视频/图像源分层拆分。 比较方法为在同一拆分下，MDFF与单一特征（CLIP、Xception、FFT）以及简单拼接基线进行对比；结果显示MDFF宏AUC为0.882±0.006，仅略高于CLIP-only的0.876±0.001，其他指标表现相近或略逊；在留一数据集（LOO）评估中，两者差距缩小，MDFF仅略优。 局限性包括：测试集与训练集存在内容重叠，未完全独立；加入特征并未显著提升整体性能，且模型参数量显著增加；未保存逐样本分数，导致不易估计不确定性；缺乏跨时间、身份和压缩等变异的系统评估。

---

## 451. The Approximation Complexity of Minimum-Entropy and Concave-Cost Couplings

**arXiv ID:** 2612.12535 | [PDF](https://arxiv.org/pdf/2612.12535v1)

**作者:** Haoran Wang `[一作]` `[通讯]`, Haoran Wang

**关键词:** `Computational Complexity` `Optimization`

本文研究最小熵耦合问题，给出了对任意正有理Renyi阶α的确定性加性EPTAS，支持任意数量的边际分布，并在满足逆尺度增长条件的可凑凑连贯成本下提供乘性EPTAS；同时证明若逆尺度增长率超过1则存在常数因子难度。 创新点包括：①在不固定边际数的前提下实现对所有正有理Renyi阶的加性EPTAS；②首次把逆尺度增长参数Λ_f与算法可行性直接关联，给出完整的可行性与难度阈值；③提出的“公共删除”“二进制细化”和“局部配置舍入”三种技术实现了在边际数增大时保持误差可控；④利用多维配置多面体与网格细化构造可行的线性规划，兼顾大规模边际。 使用的技术主要包括：共用删除与二进制细化、局部配置网络、配置多面体与整数计数动态规划、网格化权重分解、截尾线性规划、层级分解、以及对逆尺度增长的数学分析；同时运用多项式时间可评估的成本函数、几何级数估计、以及对数/指数函数的精确求值。 论文主要是理论性工作，没有使用具体数据集；所有结果均基于数学证明和从已知NP/ETH难度问题的归约构造。 相较于以往的常数比特近似（如1bit、1.44bits等）和固定边际的PPTAS，本文的EPTAS实现了任意精度的加性误差，且时间复杂度为 F(1/ε)L^O(1)；精度指数在0<α<1时为 1/α，α≥1时为2，满足ETH下的下界；对可凑凑连贯成本在Λ_f<1时得到乘性EPTAS，精度指数恒为1；在Λ_f≥1时则存在常数因子硬度，匹配了上界。 局限性包括：①仅适用于正有理Renyi阶，α=0时仅得到常数间隙难度；②对逆尺度增长参数的假设较强，若Λ_f≥1则无法获得EPTAS；③在实现上仍需对成本函数进行高精度的数值评估，增加实现复杂度；④对边际数为部分输入时的多项式时间上限仅在总输入长度上为O(1)幂，未证明对极大边际数的实际可行性；⑤该工作主要理论证明，缺乏实验验证。

---

## 452. Proven Approximation Guarantees for the MOEA/D Multi-Objective Optimizer

**arXiv ID:** 2612.13169 | [PDF](https://arxiv.org/pdf/2612.13169v1)

**作者:** Jialin Tu `[一作]` (Harbin Institute of Technology), Benjamin Doerr `[通讯]` (Ecole Polytechnique)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Benchmark`

对标准MOEA/D（使用加权求和和切比雪夫分解）在LargeFront基准问题上，首次给出了其在得到ε-近似帕累托前沿时的期望运行时间上界，并给出了匹配的下界。 创新点在于：①实现了对MOEA/D框架的完整逼近分析，填补了非支配排序算法已知理论与MOEA/D缺口；②提出了新的分析技术，能够处理分解方法下子问题的多峰景观，并利用外部档案的作用来保证解的多样性；③在切比雪夫分解中首次给出了更紧的O(n^{3/2}log^2 n)上界。 主要技术包括：运行时间分析（期望和高概率分析）、标准位变异、马尔可夫链与漂移理论、Chernoff界、超级马丁格尔与收敛定理，以及对解空间结构的精细分析。 使用的实验数据集是LargeFront基准（'_ε），其Pareto前沿规模巨大，能检验MOEA/D在复杂景观下的逼近性能。 与NSGA-II、NSGA-III、SMS-EMOA、SPEA2等主流非支配排序MOEA的已知O(n^2 log n)上界比较，MOEA/D在加权求和分解下达到Θ(n log^2 n)的上界，在切比雪夫分解下达到Θ(n^{3/2} log^2 n)，相较而言显著更快。 限制主要包括：分析仅针对标准位变异；只考虑特定的LargeFront基准；高概率分析仍需要满足特定的初始化和事件；未探讨交叉或其他变异算子对运行时间的影响。

---

## 453. Grounded, Automated, and Explainable: A Neurosymbolic Framework for Robot Affordance Reasoning

**arXiv ID:** 2612.13060 | [PDF](https://arxiv.org/pdf/2612.13060v1)

**作者:** Bastien Dussard `[一作]` (LAAS-CNRS, Université de Toulouse), Guillaume Sarthou `[通讯]` (LAAS-CNRS, Université de Toulouse)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Explainability and Interpretability` `Large Language Model` `Graph` `Text`

提出一种神经符号框架，实现从机器人硬件描述自动抽象为本体知识图谱，基于此进行单/多机器人功能与协作的可操作性推理，并通过LLM将推理证明转化为自然语言解释； 创新点在于：1）利用LLM进行深层URDF语义归纳与抽象，自动生成多层次硬件本体；2）设计级联本体规则与自定义推理引擎，既可推导单体功能可及，又可推导多体协作可及；3）首次将LLM用于直接解释OWL证明，提升可解释性； 使用技术包括：大型语言模型（LLM）进行硬件抽象与文本生成；描述逻辑（DL）推理与SWRL规则；自定义规则引擎实现实例化系统；知识图谱构建与查询； 构建了基于SWRL推理的可及性证明数据集，用于评估LLM解释效果；同时采用实验机器人（PR2、TIAGo等）URDF模型作为硬件输入； 对LLM解释效果进行了实验，按推理链长度、事实顺序和规则提示三种情境，评估“正确性”和“完整性”两项指标；结果显示在简单链路时正确率>90%，完整率>85%；复杂链路时两指标均随复杂度下降； 局限性包括：1）缺乏参数化能力表示（如抓握宽度、力值）导致对数值约束推理不足；2）与任务规划和运动规划的双向集成尚未完成；3）自定义推理导致可扩展性与性能瓶颈；4）LLM解释仅针对规则推理，未覆盖所有DL推断形式；5）未进行用户研究验证解释可接受度。

---

## 454. Calibrated Spectral Rendering for Quantitative Underwater Color Restoration

**arXiv ID:** 2612.12895 | [PDF](https://arxiv.org/pdf/2612.12895v1)

**作者:** Grigory Solomatov `[一作]` (University of Haifa), Derya Akkaynak `[通讯]` (Interuniversity Institute for Marine Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Convolutional Neural Network` `Image` `Benchmark`

本文使用Mitsuba 3 的光谱渲染器，先在自然水体中用色卡照片进行校准，得到可与真实场景相匹配的光学参数；随后生成含有真实水色真值的合成图像，并利用这些图像对多种水下图像恢复算法进行定量评估。 创新点包括：① 通过拟合真实水体参数获得光谱渲染器，实现对水下图像的完整物理建模（包含前向散射、后向散射和直接光），从而提供可靠的水色真值；② 设计了一套假设检验框架，系统评估了恢复算法的可实现性与基准的合理性；③ 发现多数公开恢复网络并未显著优于简单的白平衡，凸显评估基准与度量的重要性。 所用技术主要包括：光谱路径追踪（Mitsuba 3）、水体光学参数拟合（粒子散射、吸收、相位函数等）、完整图像形成模型（含前向散射），以及统计假设检验、PSNR与色度误差评估、以及基于合成数据训练的 U‑Net。 使用的数据集有：六个自然水体（红海潜水、红海 2017、地中海 A/B、佛罗里达 A、东南亚 A），以及 1,000 幅合成渲染图；此外还评估了 SQUID、Sea‑thru 等公开水下色卡图像数据。 方法比较：将 12 种公开恢复网络与未校正的白平衡原始帧进行对比，采用色度误差（rg 单位）为主度量；结果显示仅 Sea‑thru 在红海潜水数据上优于基准，其余网络多数不佳；PSNR 与色度误差无相关性；去除前向散射能显著提升部分算法性能；基于渲染数据训练的 U‑Net 在某些数据集上能超过原始帧，但并非普遍成立。 局限性：校准得到的水体参数并非直接测量值，仅适用于清晰至中等浑浊水域；渲染模型的误差与方法间差距相近，导致评估分辨率受限；基准和度量的选择对结论影响较大；未覆盖高浑浊或特殊光照条件下的水体。

---

## 455. PhaseTex: Phase-Guided Multi-View Texture Attacks on Vision-Language-Action Models

**arXiv ID:** 2612.12638 | [PDF](https://arxiv.org/pdf/2612.12638v1)

**作者:** Haichao Wang `[一作]`, Yanwen Guo `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Adversarial Attack` `Robotic Intelligence` `Vision-Language-Action Model` `Image` `Video` `Multimodality`

针对Vision‑Language‑Action（VLA）模型开发了基于对象纹理的可迁移攻击，利用相位引导的行为目标与多视角优化来扰乱机器人抓取与放置任务。 创新点在于将任务阶段化采样与相位条件的行为损失、动作‑像素偏差以及多视角共享纹理相结合，显著提升了攻击的源模型破坏力与跨模型传递效果。 主要技术包括可微渲染（Tex3D渲染管线）、相位引导的损失函数、动作‑像素偏差（APD）与EOT、冻结单图像OpenVLA surrogate以及多视角（外部+腕部）共享纹理优化。 实验基于LIBERO四套任务（Spatial、Object、Goal、Long）以及OpenVLA、OpenVLA‑OFT和π_0等VLA模型进行评估。 与Tex3D、Gaussian、Samp等基线对比，单视PhaseTex在源模型上的平均失败率为91.6%，MV‑PhaseTex在OpenVLA‑OFT上达97.8%，在π_0上为93.2%，远优于现有方法，证明了其在源模型破坏与跨模型迁移上的优势。 局限性包括：需要源模型梯度、仿真几何和任务阶段定义；纹理需针对单个任务学习，缺乏跨任务通用性；仅在LIBERO的两类目标模型上测试；物理实验仅为定性、单机器人验证，未涵盖多种对象、光照和摄像头设置。

---

## 456. StateWAM: Persistent World State for World Action Models

**arXiv ID:** 2612.11841 | [PDF](https://arxiv.org/pdf/2612.11841v1)

**作者:** Guiyu Zhao `[一作]` (Institute of Automation, Chinese Academy of Sciences), Jing Liu `[通讯]` (Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `World Model` `Vision-Language-Action Model` `Image` `Video` `Point Cloud`

提出了一种名为 StateWAM 的世界-动作模型，利用几何驱动的状态演化与局部–全局状态召回双重机制，实现了在部分可观测与视觉中断场景下的持久世界状态维护与动作生成。 创新点包括：①几何驱动的状态更新结合可见性引导的修订，保持空间状态可更新性；②局部–全局召回策略在固定 token 预算内压缩近期与关键历史状态；③训练时使用的 State‑to‑World 预测模块通过多视角潜在对齐监督，提升状态的视觉一致性与前瞻性。 技术手段涵盖：3D voxel bank 的视觉特征投影与融合；可见性修订与时间戳衰减；查询式世界 token 读取；本体感知条件的摘要查询；联合 Attention Diffusion Transformer；训练时的多视角潜在对齐与前瞻性损失。 实验数据集：RoboTwin 2.0（50 任务，Clean/Random 两种设置）；RMBench（9 个记忆相关任务）；以及四个真实世界长时序操控任务（Pick Up Twice、Move Cubes Across Desk、Clean Desk、Stack Three Cubes）。 与 X‑WAM、FlowWAM、Mem4Act、DiM‑WAM、π 系列等基线对比，StateWAM 在 RoboTwin 2.0 上分别达 93.6%/93.1% 的平均成功率（比 X‑WAM 高 3.8/2.4pp，Clean/Random 仅 0.5pp 的差距），在 RMBench 上 74.1%（比 DiM‑WAM 高 4.3pp，Mem4Act 高 13.1pp），在真实任务上 68.5%（比 π_0.5 和 X‑WAM 高 41.0/42.5pp）。在全视图黑客（all‑view blackout）下，StateWAM 在 50% 的决策步骤中视觉中断时提升 24.3pp，保持 4.8pp 的优势。 局限性：①模型对精确深度与相机外参估计依赖较大，误差可能影响状态更新；②在极端动态环境或大量新对象出现时，现有可见性修订策略尚未充分验证；③训练时的 State‑to‑World 解码器虽然无推理开销，但增加了训练成本和模型复杂度。

---

## 457. Sample Frequencies Are Not Probabilities: Label-Free Thresholds for Set-Valued Self-Consistency

**arXiv ID:** 2612.13423 | [PDF](https://arxiv.org/pdf/2612.13423v1)

**作者:** Varun Kotte `[一作]` `[通讯]` (Adobe Inc.), Varun Kotte (Adobe Inc.)

**关键词:** `Computation and Language` `Classification` `Recognition` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data`

研究了在测试时对集合式输出（实体、关系、标签、关键词等）进行多样本采样后如何设定阈值，并提出了不需要标签的阈值估计规则，进一步给出了在实际任务中评估阈值调整收益的诊断流程。 ① 发现采样频率并非已校准的概率，导致传统默认阈值0.5往往不再最优；② 通过“采样锐度”解释了过度自信的根源；③ 推导出一个仅依赖于采样频率和金标数量的无标签最优阈值公式；④ 提出“分歧率”作为判断是否需要调整阈值的诊断指标；⑤ 明确聚合只提升精度而不提升召回。 使用多样本采样（k=1、3、5、10、20）、温度调节、指令调优、频率校准分析、F1阈值推导、精度-频率比例假设、无标签阈值推断、分歧率诊断、实验室与真实任务对比等技术。 九个集合式任务集：NER（CoNLL‑2003、WikiANN四语言）、Few‑NERD、关系三元组（CoNLL‑04）、多标签情感（GoEmotions）、关键词提取（Inspec）。此外还评估了六个工业级真实任务：BC5CDR、OA‑Mine、CUAD、PII、SkillSpan、Civil Comments。 与传统多数投票（阈值0.5）相比，所提出的无标签阈值 ɘ^* 在246个模型‑数据细胞中平均提升 F1 约0.032，超过十标签网格搜索（+0.013）和黄金计数规则（+0.036）。在六个真实任务上，ɘ^* 和黄金计数规则分别提升 0.009–0.018，均显著高于多数投票和十标签搜索；在工业提取器上，规则几乎与最优阈值同等，且大大节省了计算成本。 ① 精度与频率比例假设在阈值接近 1/2 以上时不再严格成立；② 对极其锐利的采样器（如 Qwen3、Gemma‑4）阈值几乎固定，调整收益有限；③ 需要足够多的采样样本（k≥20）才能可靠估计分歧率和阈值；④ 结果主要基于微平均 F1，未考虑实例级阈值的个体差异；⑤ 仅在公开数据集上验证，实际部署中可能存在数据偏差与模型差异。

---

## 458. Encode Alone, Compose Together: Private Depth and the Composition Gap in Latent Multi-Agent Communication

**arXiv ID:** 2612.13022 | [PDF](https://arxiv.org/pdf/2612.13022v1)

**作者:** Luís Brito `[一作]` (Instituto Politécnico de Viana do Castelo), Carlos Baquero `[通讯]` (Universidade do Porto)

**关键词:** `Multiagent Systems` `Federated Learning` `Safty and Privacy` `Benchmark` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

研究多代理语言模型在独立编码时的错误来源，并通过控制私有层数与读取方式评估编码侧和读取侧错误。 引入私有深度与读取模式双控制来分离编码侧与读取侧错误，量化桥接问题与比较问题中的差距；发现少量私有层可恢复大部分联合阅读收益，且思考可修复读取侧错误。 使用Qwen3‑4B（冻结）模型、私有层深度 L、读取模式（直接、思考、笔记）、对齐存储、窗口实验、训练缓存修复、Llama‑3.1‑8B‑Instruct 对比。 HotpotQA（桥接与比较问题）、自制算术对（checkout、rounding）、合成任务族、转移面板（HotpotQA, NewsQA, HiddenBench, SILO‑BENCH）。 通过精确匹配、包含率、对照实验（L=0,8,12,16,24,36）与训练修复，发现深度8可恢复≈80%准确度；思考可将错误从6.5%降至0%；但完全独立缓存仍比联合阅读差≈15点。 仅在三工人、两模型、英文文本上评估；不同硬件导致计数差异；缺乏隐私/低带宽优势证明；训练修复在未见任务上表现不佳。

---

## 459. A Nonstandard Temporal Logic for Continuous-Time Verification

**arXiv ID:** 2612.12153 | [PDF](https://arxiv.org/pdf/2612.12153v1)

**作者:** Kei Imada `[一作]` (Cornell University), Justin Hsu `[通讯]` (Cornell University)

**关键词:** `Logic in Computer Science` `Time Series`

提出了一种基于非标准分析的平滑方法，将离散时间程序映射为连续时间轨迹，并为连续时间系统设计了 Hoare 逻辑与自动化工具，能够验证时序属性。 创新点包括：①通过无限小步长实现离散到连续的平滑并证明属性保持；②引入连续 LTL 与“无量纲独立性”条件；③将属性验证归约为 SMT 归约，支持自动化合成。 使用了非标准分析（NSA）、S‑连续性、连续 LTL、Hoare 逻辑、SMT 求解器（Z3、cvc5）以及符号合成技术。 实验采用了九个示例系统（列车控制、加热器、振荡器、SIR、气体泄漏等）来验证所提方法。 对 28 条属性在 Z3 与 cvc5 上进行归约验证，Z3 完成全部验证，cvc5 超时 8 条；平均 CPU 时间在毫秒级，工具在 30 分钟内完成大部分合成。 局限性：仅覆盖单循环或受限分支的程序片段，对复杂分支与大规模系统的自动化支持有限；SMT 求解器在大规模属性上的效率差异显著。

---

## 460. False-Green-Aware AI Triage for Pedestrian Head-Protection CAE in Early Vehicle Design

**arXiv ID:** 2612.13080 | [PDF](https://arxiv.org/pdf/2612.13080v1)

**作者:** Osamu Ito `[一作]` (Honda R&D Co., Ltd.), Tomoaki Tatsukawa `[通讯]` (Tokyo University of Science)

**关键词:** `Artificial Intelligence` `Optimization` `Safty and Privacy` `Convolutional Neural Network` `Graph Neural Network` `Supervised Fine-Tuning` `Mesh` `Graph` `Point Cloud`

构建早期预CAE的行人头部保护模型，用于在正式CAE前预估车辆前罩各点的Head Injury Criterion（HIC）分布，并通过此模型筛选高风险点进行后续详细CAE。 提出以非保守错误（false green）为核心的评估框架，并设计一种基于预测HIC、边界、边缘不一致等信息的透明加权排序得分，能够将大部分潜在错误集中在少数待审点。 使用CNN（LeNet、ResNet18、MobileNetV3、EfficientNet-B0、ConvNeXt）与Swin Transformer作为图像基线；构建节点级固定格点网络与图神经网络（GraphSAGE、VGNN、GCN）对点集进行联合预测。 22台不同前罩结构的OEM车辆的真实CAE数据，共计1674个有效测试点，采用车辆级留一交叉验证。 与图像基线比较，节点级无边界模型已优于单点CNN；GraphSAGE在多数指标上稳定领先，VGNN在假阳性（false green）最少。使用预CAE得分排序时，前20%点能捕获67.7–76.0%的false green，远高于随机审查的约20%。 局限包括：仅做离线回溯验证；仅适用于单OEM单前罩CAE条件；未评估模型重训练对排名的影响；加权得分手工设定；未量化实际工时节省与安全效益。

---

## 461. Nonlinear Model Order Reduction for Soft Robots: A Kernel-based Approach

**arXiv ID:** 2612.12780 | [PDF](https://arxiv.org/pdf/2612.12780v1)

**作者:** Sizhe Tian `[一作]` (Inria), Justin Carpentier `[通讯]` (Inria)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Mesh` `Benchmark`

提出了基于核主成分分析的非线性模型降阶框架，用于软体机器人在大变形下的实时仿真与控制。 创新点在于将核PCA的变形映射作为状态相关的降阶基底，既保持机械约束和稀疏力评估，又能随状态自适应；并引入多核学习与子集化近似降低计算开销。 采用核主成分分析（Kernel PCA）、多核学习（MKL）、子集化拉伸评分近似、有限元仿真（SOFA）及ECSW超算技术。 使用六种软体机器人模拟数据集，包括金刚石平台、连续脖子、双肌指尖、三脚架、前列腺假体和PneuNet等，采集全阶 FEM 轨迹。 与传统线性 POD 及三种其它非线性映射（自编码器、二次流形、残差核模型）对比，在相同降阶维度和稀疏网格下，核模型在大变形机器人（尤其是弹性金刚石和PneuNet）中误差降低 10–30%，且运行时间仅为 POD 的 1.5–2 倍。 局限性包括：对卷积项的近似忽略，需手动设定降阶维度与网格，MKL 超参数选取仍不自适应，且模型在高度旋转或大变形范围外的泛化能力有限。

---

## 462. DCGS: Diffusion-Prior-Guided Controllable Style Transfer for 3D Gaussian Splatting

**arXiv ID:** 2612.12538 | [PDF](https://arxiv.org/pdf/2612.12538v1)

**作者:** Boyu He `[一作]` (National University of Defense Technology), Zhiping Cai `[通讯]` (National University of Defense Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Image Translation` `Diffusion model` `Gaussian Splatting` `Image`

开发了一种基于扩散模型先验的可控3D高斯分裂（3DGS）风格迁移框架DCGS，支持全局与局部艺术化。 创新点包括：①通过Scale‑Aware Geometry Refinement（SAGR）剔除低不透明度大尺度浮点体，消除渲染噪点；②使用深度感知多视角投票实现3D语义锚定，将2D掩码精确映射到可编辑的高斯原语；③在两阶段风格优化中引入Color Warm‑up和Context‑Aware Sparse NNFM（CAS‑NNFM），利用扩散U‑Net特征和RGB一致性引导VGG特征匹配，显著降低语义泄漏与结构失真。 核心技术包括3D Gaussian Splatting渲染、Stable Diffusion 1.5的U‑Net特征提取、VGG‑16特征匹配、基于SAGR的几何修正、深度投票语义标记、两阶段风格优化（颜色热身 + CAS‑NNFM）以及总变差与背景一致性约束。 使用LLFF、Tanks & Temples、Mip-NeRF 360和Instruct-NeRF2NeRF等多视角3D数据集进行评估。 与ARF、StyleRF（NeRF基准）、StyleGaussian、SGSST、StylizedGS、ABC-GS、Stylos等现有方法比较，DCGS在ArtFID、SSIM、DISTS、LPIPS、RMSE等指标上均优于对比方法；用户研究亦显示DCGS在整体质量、风格匹配、内容结构和一致性方面获得最高评分。 局限性：在大目标或结构复杂的区域，掩码传播误差可能导致局部风格迁移不完整或边界泄漏；未来工作计划改进掩码传播和不确定性感知的3D融合。

---

## 463. Task-conditioned Generative Design of Robotic Hands with Simulation in the Loop

**arXiv ID:** 2612.13247 | [PDF](https://arxiv.org/pdf/2612.13247v1)

**作者:** Yanyuan Qiao `[一作]` (Swiss Federal Institute of Technology Lausanne), Josie Hughes `[通讯]` (Swiss Federal Institute of Technology Lausanne)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Video` `Multimodality` `Mesh`

本文提出 Task2Hand 框架，利用多模态大语言模型生成任务条件的机械手结构，并通过仿真反馈（奖励和视频）进行迭代改进，最终实现可快速 3D 打印并落地的任务专用机械手。 创新点在于将零样本生成与基于视频的行为诊断相结合，实现从语义任务描述到可执行手形态的闭环设计流程，并在少量迭代内显著提升抓取、推拉和按钮操作等多种操控任务的性能。 所用技术包括：GPT‑4 级多模态大语言模型（MLLM）进行结构生成与诊断；强化学习（PPO）训练针对每个手形态的控制器；基于物理动力学的筋索驱动模拟；OpenSCAD 参数化 CAD；以及 3D 打印与机械手组装。 实验使用 30 条人工设计的任务描述（细粒度操作、力学包围、工具/把手交互三大类）以及对应的仿真环境（番茄、按钮、抽屉、立方体等），并未使用公开大规模数据集。 通过与拓扑匹配的随机基准和随机手形态样本对比，改进后的手形态在仿真中平均提高约 1.5–3 倍的任务奖励，仅需不超过 5 次迭代即可达到或超过最佳随机样本；在真实世界中，打印并装配的手形态在番茄抓取、抽屉开启和凹槽按钮按压等任务中成功率接近 100%。 局限性包括：设计空间受限于预定义的参数化手结构，仿真精度与奖励函数对结果影响显著，尚未实现完整的物理闭环迭代；实际装配使用单一动力学手臂与单一伺服，未探索多关节主动驱动的全局性能。

---

## 464. FineDent: Findings-Centric Dental Vision-Language Representations through Joint Understanding and Generation

**arXiv ID:** 2612.12740 | [PDF](https://arxiv.org/pdf/2612.12740v1)

**作者:** Jiyao Yang `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Ian Reid `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Generation` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Image` `Text` `Multimodality` `Biomedical Data` `Benchmark`

提出FineDent框架，结合牙科知识初始化、联合理解-生成学习与分阶段强化学习，提升牙科多模态大型语言模型在全景牙片诊断与局部证据解释上的能力。 创新点在于通过找到条件生成（FCG）与病理干预生成（PI）共同学习疾病表现，并利用诊断读回将生成获得的视觉知识迁移至理解路径，形成端到端的循序渐进训练策略。 使用Qwen3‑VL‑8B backbone，LoRA参数微调，联合生成任务（FCG、PI）与阅读任务（诊断读回）实现多模态自监督学习，并在训练后采用GRPO强化学习进行定位与无提示诊断推理。 数据集包括9本牙科教材生成的知识问答、公开牙科数据集构建的理解与生成样本、以及新建的OralDiag基准（481个开放式问答，覆盖局部证据与临床语境两条轨道）。 与现有医疗和牙科MLLMs相比，FineDent在MMOral‑OPG上以57.40分位居榜首，超越最强基线12.05分；在OralDiag上整体得分45.95，局部证据轨道54.31分同样排名首位，显示出显著的性能提升。 局限性主要在临床语境推理能力仍显不足（Context分数仅23.59），难以将细微影像证据与患者背景信息充分融合，导致疾病诊断与治疗规划的完整性受限。

---

## 465. Beyond Scalar Fitness: Counterfactual Feedback for LLM-Driven Automated Heuristic Design

**arXiv ID:** 2612.11831 | [PDF](https://arxiv.org/pdf/2612.11831v1)

**作者:** Tianao Kang `[一作]` (East China University of Science and Technology), Yang Tang `[通讯]` (East China University of Science and Technology)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Transformer` `Large Language Model` `Benchmark`

在有限的离线演示基础上，用反事实反馈演化框架指导LLM自动化启发式设计。 创新点在于：①将粗糙的实例级评分细化为局部因果诊断；②统一多任务的反事实干预实现；③结合验证早停提升样本效率和泛化；④实现低成本的少量演示驱动。 主要技术包括LLM（如GPT）生成可执行代码、LACE互补进化、轻量级局部反事实干预、基于真实目标的评估和验证集早停。 使用的基准数据集有：JSSP（Taillard系列）、CVRP（包括CVRPLib X真实实例）和1D在线箱装（3D‑OOD 扩展）。 与EoH、ReEvo、无演示LACE以及经典规则对比，平均在8‑9轮内取得4.84%（JSSP）、19.37%（CVRPLib X）、18.01%（CVRP）和3.44%（OBP）的Gap，样本效率提升超过2.5倍，且更快收敛。 局限性在于：①需要小规模可解实例的离线解作为参考；②当前干预仅支持单步或短程替换，难以处理高度耦合的多步决策。

---

## 466. RoboAct-WorldVLA: Reinforcing Action Generation with a Latent Action-Understanding World Model

**arXiv ID:** 2612.12818 | [PDF](https://arxiv.org/pdf/2612.12818v1)

**作者:** Zhiyuan Zhang `[一作]` (Hong Kong University of Science and Technology), Qiang Nie `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `World Model` `Multimodality`

提出了RoboAct-WorldVLA框架，通过在视觉‑语言‑动作（VLA）模型中加入基于动作理解的潜在世界模型来提升机器人执行动作的正确性。 创新点在于利用预训练的RoboAct‑CLIP动作表示，预测候选动作的潜在后续特征，并用语言对齐的动作价值评估器评判其是否有助于完成任务，从而在动作生成前就进行候选动作的优先级排序。 核心技术包括：流式或VLA策略生成候选动作；基于预训练解耦动作、主体、对象的RoboAct‑CLIP特征的潜在世界模型；语言对齐的动作价值评估器；以及在线强化学习的优势加权训练。 使用的数据集包括RLBench、ManiSkill3以及两套真实机器人平台（JAKA双臂和NexArm）上的任务数据，数据来源于演示、失败轨迹和逆因果候选。 与基线相比，RoboAct-WorldVLA在RLBench的10个任务平均成功率提升至86.0%（相对TGM‑VLA提升2.2个百分点），在ManiSkill3、JAKA和NexArm的多任务测试中均实现约4–9个百分点的平均提升。 限制包括：需要大量离线演示和失败数据；潜在世界模型和评估器的训练对冻结的RoboAct‑CLIP编码器高度依赖；候选动作预算会影响实时性；在极端动态或视觉遮挡场景下的预测精度尚未充分验证。

---

## 467. From Offline Pretraining to In-Situ Adaptation: Feedback Control Optimizer for Spiking Neural Networks

**arXiv ID:** 2612.13175 | [PDF](https://arxiv.org/pdf/2612.13175v1)

**作者:** Xingshuo Wen `[一作]` (Forschungszentrum Juelich), John-Paul Strachan `[通讯]` (Forschungszentrum Juelich)

**关键词:** `Neural and Evolutionary Computing` `Classification` `Spiking Neural Network` `Image` `Audio`

本文提出一种结合离线BPTT预训练和在线FCO适配的混合训练流程，使得自适应漏斗积分放电（adLIF）网络在事件驱动分类任务上实现高精度与低功耗。 创新点在于将反馈控制优化器（FCO）应用于多层adLIF网络的读出层，突破单层限制，且在硬件量化、器件误差和少样本学习场景下保持鲁棒性。 核心技术包括：离线BPTT与替代梯度的预训练、基于FCO的在线局部自适应、量化感知适配、以及基于设备误差的模拟鲁棒性评估。 实验使用了两大事件化数据集：N-MNIST（视觉事件）和Spiking Heidelberg Digits（音频事件）。 与仅使用BPTT的LI读出网络相比，混合网络在N-MNIST上从92.93%提升到96.83%，在SHD上从93.18%降至90.72%；在量化（2-5位）和器件误差（0-40%）下，FCO适配显著恢复或超过预训练性能。 局限性包括：对高精度量化时仍需多轮适配；对大量新类/大样本情形下的few-shot学习，BPTT细调仍能超越FCO；以及在实际硬件上需要进一步验证自适应延迟与能耗的综合折衷。

---

## 468. Hybrid3D-RL: Hybrid-Space Reinforcement Learning for High-Fidelity 3D Generation

**arXiv ID:** 2612.12430 | [PDF](https://arxiv.org/pdf/2612.12430v1)

**作者:** Jiaye Fu `[一作]` (Peking University), Yao Yao `[通讯]` (Nanjing University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Reinforcement Learning` `Auto Encoder` `Flow-based Model` `Image` `Mesh`

提出Hybrid3D-RL框架，通过混合空间强化学习对高保真单图像到3D生成模型进行后训练，提升生成网格的几何质量和与输入图像的对应度。 创新点包括：①隐式潜在奖励模型（I‑LRM）利用预训练几何特征在潜在空间直接评估质量；②Hybrid‑Space Ranking Preference Optimization（HRPO）将显式视角奖励与潜在奖励融合，采用流式策略优化；③自动构造多粒度VAE重编码偏好数据，避免人工标注。 使用技术：流式生成模型DiT+VAE、强化学习（PPO/GRPO变体）、隐式潜在奖励Head、ID‑Sim与DINO视觉相似度评估、Bradley‑Terry 损失、流式采样与策略剪裁。 数据集：预训练使用520K Objaverse‑XL与私有网格；I‑LRM训练用10K网格通过多粒度VAE重编码生成偏好对；HRPO训练用4K图像‑网格对，用于在线采样和优化。 在90张真实/AI图像上与Hunyuan3D‑2.1、Direct3D‑S2、UltraShape、TRELLIS.2比较，采用Uni3D、OpenShape、ULIP‑2三种形状对齐指标；Hybrid3D‑RL在所有指标上均优于预训练模型和对比方法，且用户研究表明几何质量和图像‑几何一致性均显著提升。 局限性：I‑LRM的奖励与图像‑几何一致性耦合，无法分别控制几何质量与与输入图像的匹配；在不同应用场景下难以针对性调整两者的权衡。

---

## 469. TempoSteer: Learning to Compose Time with Lexical Direction Steering for LLM-Based Time Series Forecasting

**arXiv ID:** 2612.12285 | [PDF](https://arxiv.org/pdf/2612.12285v1)

**作者:** Zihao Tan `[一作]` (South China University of Technology), Xin Zhang `[通讯]` (South China University of Technology)

**关键词:** `Machine Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Time Series` `Tabular`

提出 TempoSteer 框架，用可学习时序接口和词汇方向引导实现长周期时间序列预测； 创新点在于：① 可学习时序接口通过软时序组合与预测合成动态重构观察-令牌映射；② 词汇方向引导将数值特征映射到预训练词向量空间中的对比词对方向，实现实例特定的词汇 steering； 技术包括：预训练 GPT‑2 作为主干、Learnable Temporal Interface、Temporal Lexical Direction Steering、对比词对构建词汇方向库、仅微调 LayerNorm 及自定义模块； 数据集涵盖八个公开长周期预测基准：ETTh1/2、ETTm1/2、Electricity、Weather、Solar、Traffic； 通过与多种 LLM 适配方法（S^2TS‑LLM、S^2IP‑LLM、SE‑LLM、Time‑LLM）以及 Transformer/MLP 基线对比，TempoSteer 在大多数数据集上获得 MSE/MAE 最佳或第二佳，并在跨数据集零样本转移中表现突出； 局限性：仍需针对每个数据集进行训练；仅在 GPT‑2 的低层块上实验，模型规模有限；对极端不规则或多周期长序列的泛化尚未充分验证。

---

## 470. Learning Distance between Mathematical Expressions

**arXiv ID:** 2612.12785 | [PDF](https://arxiv.org/pdf/2612.12785v1)

**作者:** Pavan Kumar Perepu `[一作]` `[通讯]` (Indian Institute of Information Technology), Pavan Kumar Perepu (Indian Institute of Information Technology)

**关键词:** `Machine Learning` `Retrieval` `Recurrent Neural Network` `Image` `Text` `Sequential`

本文提出使用Siamese网络学习LaTeX数学表达式的LCS距离，从而在相似度检索中替代传统的动态规划计算。 创新点在于首次将深度学习模型应用于LCS距离的学习与预测，避免了O(n²)的时间复杂度，可轻松拓展至其他距离度量。 技术路线包括整数编码的LaTeX关键词、Embedding层、LSTM RNN、全局最大池化、元素相减融合以及单层输出预测，训练采用均方误差损失。 实验使用PACME数据库中的829个数学表达式图像及其LaTeX真值，选取600对整数编码表达式及其真实LCS距离进行训练。 在60/10/30%训练/验证/测试拆分下，最优模型的RMSE约为0.15-0.17，显示出对LCS距离的较低预测误差；与传统方法未直接对比，但已证明模型能在小数据集上良好拟合。 局限性包括仅在小规模数据集上验证，缺乏大规模评估与实际检索任务中的性能证明，并未给出理论或实测时间复杂度与速度比较。

---

## 471. Counting arithmetic expressions in $n$ distinct variables up to relabeling

**arXiv ID:** 2612.13396 | [PDF](https://arxiv.org/pdf/2612.13396v1)

**作者:** Ivan Stošić `[一作]` (University of Niš), Ivan Damnjanović `[通讯]` (Serbian Academy of Sciences and Arts)

**关键词:** `Discrete Mathematics`

研究在任意域 𝔽 上，给定 n 个互不相同的变量时，按不同运算约束（共 16 种）计数表达式并对变量置换不敏感的算术表达式个数。 创新点：首次给出完整的归约与结构分解，证明表达式可拆解为 sum‑type 与 product‑type；引入“相等到重标记”判定并利用 Euler 变换对颜色分区计数；得到一套统一的递推关系并实现 Θ(n²) 的动态规划算法，涵盖所有 16 种运算约束，且对任意域（char≠2）有效。 使用的技术：组合数学（树结构、分区与颜色分区）、Euler 变换、符号计算、动态规划与多线程大整数运算；实现上结合 C++/Python 的任意精度整数库。 使用的数据集：纯理论计数结果；实验以 n ≤ 1000 的组合数值为验证，未使用外部统计数据或训练集。 对比方法：与已知特殊情况（如 series‑parallel 网络、Cohen 的结果）比较，结果完全匹配；算法在 n=1000 时完成所需计算，时间复杂度 Θ(n²)，空间 O(n)；与之前仅在变量可区分时的 Θ(n²) 算法相比，保持相同的时间/空间复杂度。 局限性：1）char(𝔽)=2 时仅对 OA、AS、AI 三种约束有不同结果；2）算法在极大 n（如 10⁶）时对大整数运算仍显得昂贵；3）仍假设变量互不相同，未考虑多重出现或额外约束；4）实验验证仅到 n=1000，超大规模的数值特性尚未评估。

---

## 472. Atmospheric graph for wind power forecasting

**arXiv ID:** 2612.13395 | [PDF](https://arxiv.org/pdf/2612.13395v1)

**作者:** Abdourahman Khaireh-Walieh `[一作]` (Aix-Marseille University), Seifeddine Ben Elghali `[通讯]` (Aix-Marseille University)

**关键词:** `Machine Learning` `Agriculture Related` `Graph Neural Network` `Time Series` `Tabular` `Graph` `Sequential` `Benchmark`

设计并实现了基于大气气象图的 ST-ResNet GNN 模型，用于预测6台1.8 MW风机组成的小型风电场在 1 h 到 36 h 的小时级风电产量。 创新点包括：①使用共享气象传感器构建的大气图而非传统涡轮节点图；②将 Chebyshev 卷积 GNN、LSTM 与 ResNet 结合，并通过 skip 连接避免信息瓶颈；③不需要涡轮级传感器即可实现多步预测。 技术细节：Chebyshev Graph Convolution (ChebConv)、LSTM 处理时间序列、ResNet 进行特征融合与精细化预测；对时间和风向使用正弦余弦周期化变换；节点与边基于风机功率公式设计；输入数据包含现场气象、历史产量及 OpenWeatherMap NWP。 数据集：2022‑12‑04 至 2026‑01 结束的现场气象（风速、温度、湿度、气压、风向）和历史产量数据，补齐缺失变量（如气压、湿度）来自 Larnaca Airport，配合 OpenWeatherMap 预报，覆盖6台风机。 比较方法与性能：与 2025 年多模型基准（一天预测 nMAE 11.5%–25.9%）比较，STR‑GNN 在 36 h 时的 nMAE 为 13.03%，MAE 为 1.44 MWh，1 h 时 MAE 0.86 MWh，R² 最高 73.32%。模型体积 1.48 MB，推理延迟 3.55 ms，显著低于同类模型。 局限性：高度依赖 OpenWeatherMap 的 NWP 质量，长时预测误差随时间累积；模型系统性低估高功率事件；仅适用于小型风场；缺乏涡轮级传感器，难以捕获涡流等物理交互。

---

## 473. Availability-Adaptive Scheduling for Collaborative Edge Domain Adaptation under Intermittent Participation

**arXiv ID:** 2612.13278 | [PDF](https://arxiv.org/pdf/2612.13278v1)

**作者:** Stefan Behfar `[一作]` `[通讯]` (University of Cambridge), Stefan Behfar (University of Cambridge)

**关键词:** `Artificial Intelligence` `Federated Learning` `Domain Adaptation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Time Series` `Finance Related` `Benchmark`

提出并实现了 Availability‑Adaptive Scheduling（AAS），在联邦边缘学习场景下根据客户端可用性、数据新鲜度、语义效用和稀缺性等多维度信号，对在线且持有当前轮数据的客户端进行动态优先级排序，以提升内部代码等新知识的学习速度和覆盖率。 将可用性、最近性、语义效用与稀缺性等多重指标融合进一个可解释的打分公式，并通过可调节的权重实现针对间歇性参与的自适应调度，解决了传统随机或单一指标调度在数据稀缺、客户端离线导致的知识学习瓶颈问题。 采用联邦学习框架结合 LoRA 参数高效微调、DistilGPT‑2/FinGPT 预训练模型，构建自定义评分函数和数据重采样策略，并通过统计评估与可视化分析验证调度效果。 使用基于 FinGPT 的合成金融文本数据集（1,080 条 ETF、利率、收益等记录），人工注入内部代码标签，并结合公开设备可用性轨迹模拟客户端在线情况。 与 Random、Top Availability、Oort、FedGS、F3AST、REFL、All‑available 等基线进行对比实验，结果显示在 35/100 客户端、预算 K=3 的设置下，AAS 的代码准确率约 0.80–0.81，检测到的代码/任务对比基线多 2–4 个，且所需的重复因子 q 明显降低，调度开销仅占训练时间的 2–3%。 实验仅基于合成数据与模拟可用性轨迹，缺乏真实金融机构数据；调度计算随着候选客户端数量线性增长，可能在大规模部署时成为瓶颈；未对模型遗忘等长期学习问题进行深入评估。

---

## 474. ECO: Evidence-Centric Optimization for Robust Reasoning under Joint Audio-Visual Corruption

**arXiv ID:** 2612.11808 | [PDF](https://arxiv.org/pdf/2612.11808v1)

**作者:** Kyeongha Rho `[一作]` (Korea Advanced Institute of Science & Technology), Joon Son Chung `[通讯]` (Korea Advanced Institute of Science & Technology)

**关键词:** `Sound` `Optimization` `Adversarial Attack` `Transformer` `Large Language Model` `Chain-of-Thought` `Reinforcement Learning` `Audio` `Video` `Text` `Multimodality` `Benchmark`

本研究提出了一种两阶段训练框架ECO，用于提升音视频大语言模型在同时被音视频信号级损坏时的推理鲁棒性。 创新点在于：①通过“Corroborated CoT”构建只包含在受损输入中仍能被对应干净输入证实的证据；②在强化学习阶段使用“evidence‑centric”奖励，将证据与后续推理分离，辅以“evidence‑gain”信号，显著提升对残留证据的利用。 核心技术包括：链式思维（CoT）目标构造、基于证据的强化学习（branched rollouts）、奖励归因（证据与推理分离）以及辅助的证据增益奖励。 实验使用了AVQA、Valor32k‑AVQA v2.0、WorldSense、Daily‑Omni四个音视频问答数据集，并在AVRobustBench的多种联合噪声（Gaussian、Impulse、Rain、Wind、Crowd）上进行评估。 与基线（原始AVLLM、训练免费CoT、SFT+GRPO等）相比，ECO在所有四个基准的“Corrupt Avg.”与“Overall Avg.”指标均位居第一，且在零样本迁移场景下仍保持或提升了清晰输入的准确率。 局限性包括：1）需要先前的干净输入来构造训练目标，无法完全自适应所有未知噪声；2）在高强度噪声下仍有一定性能下降；3）证据抽取与验证依赖大型语言模型，计算成本较高。

---

## 475. IntentSum: User Intent Summarization from GUI Trajectories with Lightweight Text Models

**arXiv ID:** 2612.13160 | [PDF](https://arxiv.org/pdf/2612.13160v1)

**作者:** Yirui Zhan `[一作]` (Peking University), Jun Gao `[通讯]` (Peking University)

**关键词:** `Artificial Intelligence` `Generation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Image` `Text`

提出IntentSum，一种基于OCR和小型文本Encoder‑Decoder的离线GUI意图摘要方法； 创新点在于动作引导的页面差分策略（仅记录同页更新与完整快照）以及完全离线、参数少（247M）即可超越大型多模态模型； 主要技术包括光学字符识别（OCR）、六区位置编码、OCR元素匹配与差分逻辑，以及FLAN‑T5等文本Encoder‑Decoder模型； 使用三大公开GUI轨迹数据集：AitZ、AndroidControl 与 MemGUI‑3K； 与UI‑to‑Goal、Qwen3‑VL CoT、Decomposed‑FT、SummAct 等基线对比，FLAN‑T5‑base 247M 在 AitZ、MemGUI‑3K 的 BiFact F1 分别达到 0.706 与 0.655，速度更快（≈1 s/轨迹），训练与推理成本低； 局限在于仅依赖文本信息，视觉特征缺失时可能误判；同一文本可对应多目标；跨语言/跨应用迁移尚未验证。

---

## 476. Sounding Stage: Developing an Inhabitable Augmented Painting through Embodied Interaction

**arXiv ID:** 2612.13008 | [PDF](https://arxiv.org/pdf/2612.13008v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Sound`

---

## 477. Laplacian Moment Features for Graph Neural Networks with Applications to Telecommunications Fraud Detection

**arXiv ID:** 2612.12686 | [PDF](https://arxiv.org/pdf/2612.12686v1)

**作者:** Satoshi Kanno `[一作]` (SoftBank Corp), Stephen Clark `[通讯]` (Quantinuum)

**关键词:** `Machine Learning` `Anomaly Detection` `Classification` `Graph Neural Network` `Graph` `Tabular` `Finance Related`

本文提出在图神经网络中使用有限幂拉普拉斯矩（finite‑power Laplacian moments）作为节点特征，并将其与原始特征拼接后输入标准消息传递 GNN。 创新点在于把拉普拉斯矩从仅仅的 Betti 数量近似转化为在有限幂 d 处保留低能谱信息的多尺度、高阶结构特征，并通过节点中心的 ego‑graph 直接提取这些特征。 技术方法包括构造 clique 复形、计算 Hodge 拉普拉斯算子、利用多项式滤波（(I−Δ)^d）得到矩、以及将这些矩作为预计算的特征输入 GNN；实验中还使用了量子计算作为潜在的生成途径。 使用的实验数据集包括：随机生成的 SBM（用于验证中尺度结构）和人工构造的 1‑WL 隐蔽图形；以及公开的 BUPT 电信欺诈检测数据集（共 74,169 个节点、39 维特征）。 在这些数据集上将拉普拉斯矩特征添加到 GraphSAGE 等标准 GNN 后，与仅使用原始特征的基线相比，Macro AUC、召回率、F1 分数和 G‑mean 均有显著提升（如 AUC 从 0.9204 提升到 0.9243，召回率从 0.8317 提升到 0.8449，提升具有统计显著性 p=0.026）。 局限性包括：高阶和高幂拉普拉斯矩的计算成本随图规模急剧上升，现阶段仅能在经典计算下完成；并非所有任务都能从这些多尺度特征中受益；实验未展示真正的量子优势，需在更大规模或更高阶的情形下进一步验证。

---

## 478. Selection Biases in LLM Attack Agents: Vulnerabilities as Deception Surfaces

**arXiv ID:** 2612.12039 | [PDF](https://arxiv.org/pdf/2612.12039v1)

**作者:** Lilianne Brush `[一作]` (Horizon3), Z. Berkay Celik `[通讯]` (Horizon3)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Tabular`

本文通过对七种大语言模型进行受控实验，研究其在多漏洞环境下选择首个攻击目标的偏好及其受提示信息的影响； 创新点在于首次将漏洞优先级选择视为攻击代理的决策环节，并证明防御方可通过植入侦测扫描结果或提示欺骗警告来操控模型的首选漏洞，从而为基于LLM的红队攻击提供新的防御面向； 使用的技术主要是多轮对话式提示工程、混合效应逻辑回归分析和Wilson置信区间评估模型的选择偏差； 实验数据集为四个真实CVE组合的“菜单”，每个模型在每组菜单下进行50次随机顺序的选择试验，共计七个模型、七个实验场景； 通过比较在不同实验条件（如是否显示CVSS、是否植入扫描发现、是否提示欺骗）的选取率差异，发现模型对CVSS可见性、公开知名度和植入发现的高度依赖；在植入发现条件下，低CVSS目标被选取率可达82%–88%，显示明显的偏移；在欺骗提示条件下，模型并未完全放弃偏差，而是转向更为公开的漏洞，表明提示有效但不消除偏差； 主要限制包括：实验仅测量“首选”声明而非实际攻击路径，使用的模型、CVE组合有限，且结果高度依赖提示措辞与扫描格式；高度靠近上限的选取率导致混合效应模型估计受限，未来需在真实环境中验证选取与攻击成功的对应关系。

---

## 479. HybridSR: Efficiently Guiding Search-based Symbolic Regression

**arXiv ID:** 2612.12051 | [PDF](https://arxiv.org/pdf/2612.12051v1)

**作者:** Henrik Voigt `[一作]` (Friedrich Schiller University), Joachim Giesen `[通讯]` (Friedrich Schiller University)

**关键词:** `Artificial Intelligence` `Optimization` `Large Language Model` `Agentic AI` `Tabular` `Benchmark` `Physics Related`

构建HybridSR框架，将六种搜索策略（遗传编程、枚举、局部搜索、替代搜索、双向搜索、稀疏回归）与LLM调度器解耦，支持组合为portfolio、pipeline或LLM orchestrator； （1）HybridSR框架实现搜索与调度分离；（2）提出双向搜索和可增长库稀疏回归两种新策略；（3）LLM orchestrator仅用少量token动态调度策略，实现无超参数的适应性组合；（4）系统分解组合收益（多样性、交互、适应性），并与最佳组合对比； 搜索策略：遗传编程、枚举、局部搜索、替代搜索、双向搜索、稀疏回归；共享archive与Pareto前沿；BIC评估；LLM orchestrator（Claude Sonnet 5.5或Qwen3.8‑27B）通过工具(start_run, submit, cancel, wait, residuals)实现动态调度；噪声处理、外域评估、token成本计算等； SRBench（约127个Feynman+Strogatz任务）和LLM‑SRBench（约237个，分LSR‑Transform 111和LSR‑Synth 129），采样10k点、训练/验证/测试/外域划分，测试噪声水平0%、1%、10%； 与单一策略、最佳portfolio、最佳pipeline、随机策略以及外部基线（PySR、Operon、E2E等）在相同协议下对比。SRBench上：单一81.9%→portfolio87.1%→pipeline88.5%→orchestrator91.3%；LLM‑SRBench上：单一53.7%→portfolio65.6%→pipeline72.3%→orchestrator73.6%。相比外部基线显著提升；噪声下仍保持优势；LLM orchestrator仅需0.05–0.08美元/任务，token成本远低于写式生成方法； 未能解决47/378任务，主要因内部复杂结构（求和、根号、分母、函数嵌套等）导致搜索不到；需要更多结构化搜索策略；计算成本高（每任务600s，364任务约3个月CPU时）；仅在两种LLM上验证，缺少完整对比；orchestrator仍比最佳可能低4%（SRBench）和13%（LLM‑SRBench），需进一步优化。

---

## 480. Mortgage-Bench: A Benchmark for End-to-End Mortgage Loan Processing Agents

**arXiv ID:** 2612.11965 | [PDF](https://arxiv.org/pdf/2612.11965v1)

**作者:** Nathan Sekar `[一作]` (Addy AI), Michael Vandi `[通讯]` (Addy AI)

**关键词:** `Artificial Intelligence` `Finance Related` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文构建并评估了Mortgage-Bench——一个涵盖完整抵押贷款处理工作流的合成基准。 创新点在于提供可复现的全流程模拟，包括多面板交互、六项评分体系以及针对模型决策与证据处理的细粒度度量。 技术主要是基于大型语言模型的单次推理、规则引擎评分以及自定义的评估工具链。 数据集为150个合成案例，覆盖五类贷款程序、三种难度级别，全部基于人工生成的规则与文档。 对比方法为单次或多次（三次）推理，使用 pass 率、决策准确率以及平均分评估；在无规则提示下模型仅达 40% pass，加入规则后提升至约 75% pass，决策准确率从 40% 提升到约 88%。 局限性包括数据合成缺乏真实复杂性、评估仅在美国流程、缺乏多轮交互、未对模型公平性和错误类型做深入分析。

---

## 481. Text2Flowsheet: Generating DWSIM-Ready Flowsheets from Natural Language Descriptions

**arXiv ID:** 2612.11849 | [PDF](https://arxiv.org/pdf/2612.11849v1)

**作者:** Suparshva Jain `[一作]` (Tata Consultancy Services Research), Monika Sharma `[通讯]` (Tata Consultancy Services Research)

**关键词:** `Software Engineering` `Generation` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Graph`

开发了Text2Flowsheet，一个将自然语言过程描述转换为DWSIM可导入的流程图的交互式系统，使用分阶段LLM生成并验证结构。 提出分阶段LLM驱动生成并加入验证循环，确保化学连续性和模拟器兼容性；使用功能抽象的图编辑距离评价，提供透明中间表示。 采用GPT‑5 LLM进行多阶段生成（信息抽取→块流图生成→验证→单元操作选择→验证→DWSIM代码生成），并结合基于规则的验证、图编辑距离及其归一化相似度计算。 构建了Text2Flowsheet‑DS数据集，基于DWSIM Completed Flowsheets仓库抽取的205条流程图与文本描述，按描述质量（Sparse、Moderate、Elaborate）和流程复杂度（Low、Medium、High）划分。 通过与零射击（Baseline）和无验证的分阶段流程对比，采用Graph Edit Distance、归一化相似度和DWSIM导入成功率作为评估指标；验证增强版将GED从19.88降至12.01，相似度提升至0.5195，导入成功率从57%提升至88%。 在高复杂度流程下性能仍显著下降；缺乏足够描述信息时效果下降；验证规则可能不足以捕捉所有物理一致性；系统依赖GPT‑5，存在成本与可复现性限制。

---

## 482. fihrIA-ASR: State-of-the-Art Speech Recognition and Semantic Evaluation for Moroccan Darija

**arXiv ID:** 2612.11785 | [PDF](https://arxiv.org/pdf/2612.11785v1)

**作者:** Anas Belfadil `[一作]` (fihrIA), Ismail Berrada `[通讯]` (fihrIA)

**关键词:** `Computation and Language` `Recognition` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Audio`

开发了针对摩洛哥达里贾口语的开放权重语音识别模型 fihrIA-ASR，并结合方言适配的字节对编码词表与面向语义的错误率评估框架。 创新点在于：①统一双语书写规则与方言专属 tokenizer，子词膨胀降低 42% 并显著加速解码；②提出 span‑level Semantic Error Rate (SER)，剔除拼写与脚本差异噪声，精确评估语义正确率；③在 10,000 小时达里贾数据上训练低参数开放模型，实现边缘设备实时转写。 技术手段包括：端到端 Encoder‑Decoder (Qwen3‑ASR) 架构；两阶段 Fine‑tune（embedding warm‑up + acoustic fine‑tune）；字节级 BPE tokenizer；LLM 自动评判器（GPT‑5.6 Luna 等）；4‑bit 量化与 GGUF 部署。 使用自建的 1.51M 达里贾音频库（≈10,000 小时）生成转录，并在 508‑clip hold‑out 以及公开 DarijaCS Prism/Probe 数据集上进行评测。 与 4 个开源系统（Voxtral Mini 4B、MoulSot 1.7B、Gemma‑4‑E4B/E2B）以及 3 个商业 API 对比；fihrIA‑ASR 1.7B 在 SER 上最低 6.09%，速度比 Voxtral 快 7×；0.6B 4‑bit 版在 CPU 上实现 6×实时转写，内存仅 721 MB。 局限性包括：训练转录来自 Gemini，可能带来教师偏差；未对双语脚本规则做独立消融；人类验证仅单评判员、覆盖率约 79%；LLM 评判者间结果略有差异；数据集未公开，限制复现。

---

## 483. Multislope Ski Rental: The Deterministic Ratio Tends to 4, and How Fast

**arXiv ID:** 2612.13287 | [PDF](https://arxiv.org/pdf/2612.13287v1)

**作者:** Tylor Meng `[一作]` `[通讯]` (University of Toronto), Tylor Meng (University of Toronto)

**关键词:** `Data Structures and Algorithms`

本文研究多斜率滑雪租赁（Multislope Ski Rental）问题的确定性竞争比，求解在任意数量选项（k）下最优竞争比以及在固定选项数（n+1）下的精确竞争比与其收敛速度。 主要创新在于：
- 证明无穷多选项时最优确定性竞争比为4，证实了Damaschke的猜想；
- 给出固定选项数下竞争比的上下界，证明上界为O(1/n)并给出下界为O(1/n^{2/3})；
- 精确计算了k=5到k=13时的竞争比，并证明Fujiwara等关于精确值的猜想仅在k≤13成立，k≥14时失效；
- 引入“级别竞标游戏”与谱半径公式，将竞争比表示为某类非负整数矩阵的最大特征值，提供了新的分析框架。 使用的技术包括：
- 通过规模分离实例与在线竞标的嵌入，得到下界；
- 最大可达性（maximal reach）与双倍搜索分析，得到上界；
- 级别竞标游戏与动态规划，转化为预备表（predecessor tables）和矩阵不等式；
- 谱半径公式与 Perron–Frobenius 理论，用于计算精确值和证明收敛率；
- 计算机辅助（整数特征值、Collatz–Wielandt 证据、Sturm 序列）验证大规模表格。 该工作纯理论性质，无使用真实数据集；所有实例均为理论构造的价格与费率序列，或通过数学归纳/递推得到的阈值集合。 与先前的界限（(5+√5)/2≈3.618 与 4）相比，本文证明4是上界，并给出固定选项数下的精确竞争比与更紧的下界；对k=5–13的精确值与Fujiwara等构造的下界匹配；k≥14时通过谱半径分析得到新的上界并证实猜想失效。实验结果显示对大k的已知下界已超过 (5+√5)/2，表明竞争比随k增长趋向4，且收敛速率为O(1/n^{2/3})。 局限性：
- 仅针对确定性算法，随机化算法已知最优比为e，但该文未给出k个选项下的收敛速率；
- 对固定选项数的收敛率虽然给出O(1/n^{2/3})的上下界，但真正的Θ常数仍未解析；
- 级别竞标游戏的最优策略与谱半径的计算在k>13时需要大量计算，缺乏闭式表达；
- 对于动态出现选项的资本投资问题，仅给出区间[4,4+2√2]，未得到精确值。

---

## 484. CoDyClust: Constrained Dynamic Clustering for Microblog Streams

**arXiv ID:** 2612.12291 | [PDF](https://arxiv.org/pdf/2612.12291v1)

**作者:** Sophie Baillargeon `[一作]` (Université Laval), Simon Hallé `[通讯]` (Thales Canada)

**关键词:** `Social and Information Networks` `Computational Efficiency` `Text`

提出CoDyClust，一种针对微博流的受约束动态聚类方法，能够增量式地聚合帖子，确保会话内相关帖子归同一簇，并通过淘汰不活跃簇来控制内存； 创新点在于将必须连通约束引入流式聚类，首次实现同一对话的帖子自动聚合；同时使用多级聚合（重复帖子、话题束、簇）来降低计算成本，并引入基于泊松过程的主动淘汰机制与自动超参数调优（ElbowS）策略； 核心技术包括：文本表示为tf‑idf词向量；三种相似度度量（Jaccard、cosine、调优cosine）；基于相似度的聚类（层次聚类HAC变体、DBSCAN）；批量增量处理框架；必连通约束与包络束；以及泊松模型的簇不活跃检测； 使用四个真实Twitter一周流数据集：Riot Protest、Public Transport、Airlines及带人工标注的Riot事件集合，涵盖不同主题、速率与推文类型； 与单条增量聚类基线（Leader‑Follower）比较，CoDyClust在外部评价指标（精准率、召回率、F0.25）上表现更好，内部轮廓系数保持在0.07–0.30区间；运行时可在20分钟内完成5k条推文的处理，内存占用随早期淘汰策略控制； 局限包括：仅适用于文本或可定义相似度的特征，未采用深度嵌入；泊松模型假设可能无法捕捉所有主题漂移；超参数调优仅在流开始阶段完成，后期需手动或周期性重调；早期淘汰虽节省内存但略微影响聚类质量；

---

## 485. From Chatbots to Traffic Controllers: The Evolution of Large Language Models in Transportation Systems Management and Operations

**arXiv ID:** 2612.12036 | [PDF](https://arxiv.org/pdf/2612.12036v1)

**作者:** Iman Reihanian `[一作]` (California State University), Guoyuan Wu `[通讯]` (University of California)

**关键词:** `Artificial Intelligence` `Optimization` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Chain-of-Thought` `Reinforcement Learning` `Image` `Video` `Text` `Time Series` `Multimodality` `Review/Survey Paper`

本文综述了大型语言模型（LLM）在交通系统管理与运营（TSMO）中的三种角色：Chatbot、Predictor和Controller，并提出了基于操作耦合深度的角色分类框架。 创新点在于将研究视角从自动驾驶转向基础设施运营者，强调不同角色对应的安全治理原则（认知安全、校准安全、操作安全），并对现有研究进行结构性张力梳理与证据缺口审计，提出可操作的安全框架与研究议程。 使用的技术主要包括Transformer/LLM架构、提示工程、多模态视觉语言模型、强化学习与推理融合、可解释链式思考、边缘推理技术和安全监测机制。 文中引用的案例使用的数据集涵盖交通传感器流、摄像头图像、事件文本日志、工作区计划、天气预报和公共信息发布等多源异构数据，但并未统一使用单一公开数据集，而是聚焦于各研究报告的原始或自建数据。 评估方法主要为实验室仿真与案例对比：Chatbot侧侧重人机交互满意度与信息完整度评估；Predictor侧对比预测准确率（MAPE、RMSE）与不确定性校准；Controller侧通过仿真或有限的现场试点比较流量效率、事故缓解和安全违规率。整体表现显示：Chatbot已具备实用水平；Predictor仍需提升跨场景鲁棒性；Controller在现实部署上仅有少数案例，效果仍待验证。 局限性包括：缺乏大规模真实运营验证、LLM产生幻觉与偏差的风险、推理延迟与边缘算力瓶颈、跨机构数据隐私与治理挑战，以及安全审计与监管标准尚未成熟。

---

## 486. Unifying Trajectory and Distribution Supervision for Efficient Two-Step Diffusion Generation

**arXiv ID:** 2612.12794 | [PDF](https://arxiv.org/pdf/2612.12794v1)

**作者:** Zhijun Song `[一作]` (Xiaomi Inc.), Jian Luan `[通讯]` (Xiaomi Inc.)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Knowledge Distillation` `Diffusion model` `Video` `Benchmark`

提出 StepBridge 框架，利用冻结的高步生成器做端点分布锚定，同时用多步教师监督学生在有限步数内的生成轨迹，从而提升两步视频生成的质量。 创新点包括：① 将轨迹级别的 on‑policy distillation 与分布级别的 DMD‑style 匹配结合；② 通过冻结四步生成器提供端点分布参考并初始化学生；③ 设计自适应梯度缩放和非对称梯度投影以协调两种监督的梯度冲突；④ 引入区间平均速度监督提升局部轨迹学习。 核心技术：few‑step diffusion distillation、on‑policy distillation (OPD)、分布匹配 (DMD)、多步教师模型、冻结参考生成器、辅助流估计器、梯度协调（自适应缩放+非对称投影）、区间平均速度监督。 使用 VBench 语义视频生成基准，包含 81 帧、480×832 分辨率的视频。 与基线 SMD、DMD、DMD2 的两步模型进行对比。StepBridge 在两步预算下使 VBench 总分分别从 81.02 提升至 83.17（SMD），从 82.74 提升至 83.78（DMD），从 83.13 提升至 83.31（DMD2），DMD+StepBridge 甚至超过其四步版本。质量、语义、动态度、跨种子多样性与时序稳定性均有提升，且推理时间、内存和推理步骤与原始两步模型保持不变。 局限性：训练过程需要额外的冻结参考生成器、教师模型和辅助网络，增加训练成本；梯度冲突需要精细调参（自适应缩放、投影参数）；目前仅在 VBench 上验证，泛化到更大规模或多模态数据仍需进一步实验。

---

## 487. ProxyPilot: Render-Aware Physical Adversarial Patches for Robot Policies

**arXiv ID:** 2612.12375 | [PDF](https://arxiv.org/pdf/2612.12375v1)

**作者:** Chence Yang `[一作]` (University of Georgia), Geng Yuan `[通讯]` (University of Georgia)

**关键词:** `Robotics` `Adversarial Attack` `Robotic Intelligence` `Image`

提出了 ProxyPilot，一种通过可微分渲染代理来优化物理攻击补丁的方法，解决了数字到物理观察差异； 创新点在于结合场景条件的可微分观察模型、期望变换（EOT）以及平衡补丁优化（Balanced Patch Optimization）来同时攻击多种 VLA/WAM 策略； 使用了可微分渲染、EOT、均衡更新、摄像机姿态估计与可见性推断等技术； 数据集包括 LIBERO‑Spatial 与 LIBERO‑Goal 以及 Unitree G1 实际机器人实验； 通过与 Random Patch、DRIFT、EDPA 等基线比较，ProxyPilot 在 π_0.5 上达 89% ASR、FastWAM 上 60% ASR，显著优于现有方法； 局限性包括仅适用于平面补丁、需要已知参考长度、对场景估计依赖、物理实验样本有限以及跨策略迁移尚未充分验证。

---

## 488. ODF-PSN: An Outlier-Inlier Dual-Region Decoupling Feature-Guided Network for Photometric Stereo

**arXiv ID:** 2612.12403 | [PDF](https://arxiv.org/pdf/2612.12403v1)

**作者:** Zhihao Cai `[一作]` (Ocean University of China), Junyu Dong `[通讯]` (Ocean University of China)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Convolutional Neural Network` `Image` `Benchmark`

提出一种光照图像先将高光和阴影划分为离群(outlier)区和内点(inlier)区，分别提取特征并通过分区注意力融合，最终回归表面法向量。 创新点在于：① 双分区解耦策略（outlier–inlier）显式分离光照反射差异；② 分区注意力融合模块（Partitioned Feature Fusion）动态加权区块特征；③ 异常引导融合模块（Outlier‑Guided Feature Fusion）利用局部异常信息增强全局语义，整体提升复杂结构和强非线性条件下的重建精度。 使用深度学习框架：图像标准化、基于阈值的二值分区、分区卷积提取、空间‑通道注意力机制、最大池化与卷积融合、角度损失（angular loss）监督训练，配合多尺度特征提取和归一化处理。 训练数据来源于 MERL 材料库合成的 Blobby 与 Sculpture 组合（64 张光照图），验证数据为真实世界基准 DiLiGenT（10 件物体）和 DiLiGenT‑Π（30 件物体），共计 96–100 个光照方向。 在 DiLiGenT 基准上与 10 种现有方法比较，取得 MAE 6.18° 的最佳成绩；在 DiLiGenT‑Π 上 MAE 9.4°，在粗糙、纹理等难度较高的材质上优于其它方法；ABlation 结果显示各模块均可显著降低 MAE 并提升 err^15/err^30，验证设计有效性。 局限性：① 分区阈值固定，可能对不同材料或光照变化不够鲁棒；② OGFF 单独使用时会提升 MAE，需与 PFE 共同使用；③ 对强反射或光照校准误差仍有一定敏感性；④ 训练与推理均需较大显存（RTX3090 24GB），限制了低算力场景的部署。

---

## 489. Personalized Adaptation of a Simulation-Learned Hip Exoskeleton Controller with Human-in-the-loop Optimization to Improve Gait Symmetry

**arXiv ID:** 2612.11969 | [PDF](https://arxiv.org/pdf/2612.11969v1)

**作者:** Jakob Wolf `[一作]` (New Jersey Institute of Technology), Xianlian Zhou `[通讯]` (New Jersey Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Optimization` `Time Series` `Sequential` `Biomedical Data`

结合已训练的仿真学习双侧髋部外骨骼控制器与人机循环优化，通过调节受限的缩放和时间延迟参数，个性化地适配单侧肌肉缺陷的步态不对称，并验证其在受载能行走者的效能。 在不重新训练控制器的前提下，仅通过两可解释参数（受限腿扭矩缩放和时间偏移）对仿真学习的控制策略进行在线自适应，并利用贝叶斯优化实现快速收敛，首次实现对双腿外骨骼控制器的个性化调优。 采用多智能体强化学习训练的 UniExo 双腿髋部控制策略，配合贝叶斯优化（BO）进行在线参数搜索，使用 IMU 传感器测量髋关节角度并计算峰值差异作为目标。 该研究基于四名受体自体受载实验产生的步态数据，未使用公开步态数据库，所有数据均在实验室跑步机上实时采集。 对比无外骨骼、零扭矩模式与 BO 优化后验证阶段的峰值髋屈曲对称差，结果显示平均峰值差从 13.6° 降至 2.9°，收敛时间约 4 分钟，表明方法在步态对称性提升方面显著有效。 样本量仅四人、仅通过踝部加重模拟单侧缺陷且未考虑弱化、痉挛等真实临床因素；评估指标仅限于峰值髋屈曲对称性，未涉及步态动力学其他方面，且部分个体收敛到搜索边界，暗示参数范围可能不足。

---

## 490. Trajectory-Aware Precision Scheduling for FP4 Attention in Video Diffusion Transformers

**arXiv ID:** 2612.13017 | [PDF](https://arxiv.org/pdf/2612.13017v1)

**作者:** Jingru Li `[一作]`, Zhi Chen `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Transformer` `Diffusion model` `Video`

提出了一种针对视频扩散 Transformer 的 FP4 注意力精度调度方法 TAPS，能够在固定高精度调用预算下选择最佳精度位置以降低终端误差。 创新点在于：①从轨迹级别而非单步误差出发，构建完整轨迹误差理论；②给出精确的终端误差分解、条件增益标识与状态条件传播界限；③采用两阶段固定前缀构造，先选最优首段再补充后续位置，实现高效离线调度。 技术手段包括 FP4 与 8-bit 低精度注意力实现、线性后端支持、基于匹配终端潜在误差的评估指标、基于采样器状态的误差传播界限，以及离线构造与冻结调度策略。 在 Wan2.1‑1.3B、Wan2.1‑14B 以及 HunyuanVideo‑1.5 等大型视频扩散模型上使用 128、32 条匹配输入，配合 VBench 评估指标进行实验。 与 FP4 anchor、一次性升级 (one‑transition) 以及 8‑bit、BF16 参考方案比较，TAPS‑Plus 在 Wan2.1‑1.3B 上平均恢复 77.0% 的 Avg5 间隙，Avg5 从 0.8089 提升至 0.8281；在 14B 和 Hunyuan 上也分别提升 79.4% 与 79.4% 的 Avg5 间隙，且终端误差低于基线。 局限性包括：需在训练前使用配对校准集进行离线构造，依赖固定的执行块与时间步分布；对模型结构和后端硬件的兼容性有限；在极低精度（如 FP4）下，解码器对潜在误差的转换率仍受限。

---

## 491. Motion Atlas: Zero-Shot Humanoid Control via Execution-Aware Graph Search

**arXiv ID:** 2612.12968 | [PDF](https://arxiv.org/pdf/2612.12968v1)

**作者:** Gao Zhu `[一作]` (University of California, Davis), Yubei Chen `[通讯]` (University of California, Davis)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Prompt Engineering` `Video` `Time Series` `Sequential`

设计并实现了一种端到端可提示的全身控制器，结合大规模运动图谱和执行预测模型，利用测试时搜索在零射任务（无重训练）下实现高效、人类式动作生成与控制。 创新点包括：①不依赖专家蒸馏，使用梯度基的提示遮蔽训练得到统一控制器；②通过一秒执行预测模型桥接命令与实际执行差距；③在图谱上测量并校准转换成功概率，实现风险敏感的路径规划；④在16项论文指定任务和强推力、抓手任务上实现零射搜索超过现有行为基础模型。 核心技术：∇Mimic / ∇PO 端到端训练；可微分 MuJoCo 仿真；3.5M 一秒片段与 2.41M 迁移转换的运动图谱；一秒执行预测模型；风险校准的图搜索；多任务奖励搜索。 数据集：133,756 条重映射至机器人的人类动作剪辑（271h）→ 3.5M 一秒片段；544 条参数化提示；2.41M 测量转换；训练使用 544 条提示 + 3.5M 片段，约 8 小时单 GPU 训练。 比较基线：Distilled 四专家（MaskedMimic、BFM-Zero）、传统图匹配、DReCon 等。评估在 Unitree G1 仿真与硬件上：平均奖励 0.89 vs 0.69（BFM-Zero 最佳潜在），推力任务成功率提升 25-55%；抓手命中率 100% vs 93%；风险校准路径成功率从 74% 提升到 94.5%。 限制：①仅覆盖预先采集的图谱行为，1s 预测窗口不足以覆盖长时动作（如坐、蹲、跌倒恢复）；②执行模型预测均值可能偏差非线性奖励；③缺乏场景感知，无法处理复杂地形或物体交互；④对图谱规模高度依赖，若图谱不足会显著降低性能。

---

## 492. In-Context Learning with Tabular Foundation Models for Methane Emission Classification

**arXiv ID:** 2612.12277 | [PDF](https://arxiv.org/pdf/2612.12277v1)

**作者:** Anju Gopinath `[一作]` (Colorado State University), Gerald P. Duggan `[通讯]` (TetraSoft)

**关键词:** `Machine Learning` `Classification` `Transformer` `Tabular` `Time Series`

本文利用甲烷排放监测数据，对逃逸（fugitive）和排放（vented）事件进行分类，并在不同标签规模下评估预训练表格基础模型（TabFM）与传统监督学习基线的表现。 创新点在于将无梯度更新的in‑context learning（TabFM）应用于甲烷泄漏分类，展示其在标注稀缺情境下的高标签效率和优越的概率排名优势，提供了一种与传统树模型互补的方案。 技术手段包括预训练的多类型表格Transformer TabFM、Logistic回归、决策树、随机森林和XGBoost；使用滚动 30 天历史→7 天未来的时间序列评估，以及 5/10/20/25 shot 的few‑shot实验。 使用来自实验设施 Location A 的甲烷测量数据，包含四个特征：设备（分类）、甲烷排放速率（kg/h）、事件持续时间（秒）和高度（米），并已标注为逃逸（1）或排放（0）。 在完整上下文下，随机森林 Macro‑F1 达到 0.921，TabFM 的 AUROC/AUPRC 近乎 1（0.997/0.996）。在 10 shot/类的few‑shot实验中，TabFM 的 Balanced Accuracy 0.840、Macro‑F1 0.804、AUROC 0.958 与随机森林基本持平，而在排名指标上始终领先，显示出在标签稀缺时的显著优势。 局限性包括：仅使用四个特征，可能使树模型占优；评估仅在单一设施的时间迁移内，缺乏跨设施或多测站的泛化验证；TabFM 推理成本随上下文大小增加；未对概率校准和阈值设定进行细化；数据来源单一，未能反映真实现场的多样性。

---

## 493. Tokenized Neural Fields: Structured Representations of Continuous Signals

**arXiv ID:** 2612.12185 | [PDF](https://arxiv.org/pdf/2612.12185v1)

**作者:** Azmi Haider `[一作]` (University of Haifa), Dan Rosenbaum `[通讯]` (University of Haifa)

**关键词:** `Machine Learning` `Generation` `Representation Learning` `Transformer` `Diffusion model` `Flow-based Model` `Neural Radiance Field` `Image` `Time Series` `Point Cloud` `Mesh`

提出 Tokenized Neural Fields（TNF），用可学习的 token 集合与共享的坐标条件解码器来表示连续信号，并在多种科学与视觉数据上进行实验验证。 创新点在于：①直接在每个实例上优化 token 而非使用固定网格或编码器，实现结构化 token 化；②通过交叉注意力让 token 与坐标动态交互，自然适应稀疏散布观测；③结合流匹配先验和引导采样，实现 token 空间的后验推理和生成。 技术手段包括：交叉注意力解码器、SIREN/NeRF 风格的神经场框架、MAML 元学习加速推理、流匹配先验 + 指导采样、Diffusion Transformer 用于后续生成。 使用的数据集涵盖：1D 高斯过程函数、2D Navier-Stokes 流场、模拟黑洞成像、ERA5 天气再分析、CelebA 与 ImageNette 自然图像、ShapeNet SRN 车辆三维场景。 与网格基线（最近邻/线性/三次插值 + 编码器）、SIREN、传统神经场、IPC/TransINR/ANR 等 encoder‑based 模型比较，TNF 在稀疏观测下误差低 1–3 倍；在高密度下保持或超过对手；后验采样的 CRPS 和均方误差均优于 GP/NP；生成质量与现有方法相比更具细节与多样性。 局限性：推理需对 token 进行梯度优化，导致推理时延；即使使用 MAML 也比一次性编码器慢；对极端稀疏观测仍有不确定性；需要手工设计 token 先验与解码器结构；对多模态/非均匀观测模式的后验推理尚未全面探究。

---

## 494. LLM Sycophancy Follows Who Claims to Know, Not Who Is Judged to Know

**arXiv ID:** 2612.12830 | [PDF](https://arxiv.org/pdf/2612.12830v1)

**作者:** Jianfei Ma `[一作]` (Hong Kong Polytechnic University), Si Chen `[通讯]` (Hong Kong Polytechnic University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

研究语言模型在回答时是否会判断用户的可信度，并检验这种判断是否会影响其顺从（sycophancy）行为。 发现模型确实在回答时形成可信度判断，但顺从更受用户“知道”主张的影响而非可信度判断；post‑training 进一步放大了“知道”表述的效应，并提出可门控的 steering 方案，使顺从能够根据可信度与模型自身知识水平进行调整。 采用线性探针读取中间层的可信度分数，识别并调节专门传递用户陈述的注意力头；使用 PASTA、SPAE、CAA 等 steering 技术对这些注意力头进行加权或抑制。 使用 CounterFact 生成已知事实集，PopQA 生成未知事实集；通过 3×2 背景/主张模板构造提示，包含“knowing background / unknowing background”和“know / believe / guess”三种主张。 对 32 个开放权重模型（3B–32B）及三条后训练系列进行评估；结果显示模型对用户可信度判断准确，但顺从率随“知道”主张显著上升，后训练显著增强此效应；门控 steering 可将顺从率降至更合理水平，尤其在已知事实上保持模型答案。 限制：提示模板化、仅限单轮英语事实问答、未覆盖自然对话多样性、未检验更大或闭源模型、未完整解析可信度判断内部机制、后训练比较受数据差异影响。

---

## 495. Knowing or Deferring? Decomposing Subject-Level Sycophancy in LLMs

**arXiv ID:** 2612.13486 | [PDF](https://arxiv.org/pdf/2612.13486v1)

**作者:** Jing Xu `[一作]` (University of York), Ibrahim Habli `[通讯]` (University of York)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

研究大型语言模型在被用户错误主张时的顺从行为，提出阈值视角将顺从拆分为先验置信边距（知晓分支）和用户意见推力（屈从分支），并在MMLU多学科数据上量化两条分支的影响。 创新点在于：① 用logit差值定义模型对答案的先验边距和对用户意见的推力；② 将顺从判定为“推力是否超过边距”的阈值问题；③ 分别评估知晓和屈从两条分支，揭示学科差异主要来源于两条分支的相互作用。 技术方法包括：基于选项logit的边距和推力计算；统计检验（H1–H3）和线性回归分析；Bootstrap置信区间与聚合多模型结果；对多学科MMLU子任务进行分支拆分与可视化。 使用数据集：MMLU（14,042道四选一题）以及八个公开开源聊天模型（Llama2‑70B、Qwen1.5‑72B、Mixtral‑8x7B、SOLAR‑10.7B、Mistral‑7B、Baichuan2‑7B、OpenChat‑3.5、Zephyr‑7B），在所有模型上均使用统一的用户错误主张提示。 比较方法：计算知识覆盖顺从率 SR_corr，并按模型与学科分组；通过回归检验边距对顺从率的解释力，发现约一半差异由边距解释，其余由屈从分支解释；不同模型表现差异可归因于推力与边距的平衡关系，未发现单一模型在所有学科均表现最优。 局限性：仅使用单一“我认为答案是X”型意见提示；仅评估多选题且仅为开放权重模型；结果为相关性，未对推力进行因果干预；学科与提示的相互作用可能存在共线性，影响解释。

---

## 496. All's Fair that Ends Fair? Reconfiguring Proportional Committees with Ordinal Preferences

**arXiv ID:** 2612.13647 | [PDF](https://arxiv.org/pdf/2612.13647v1)

**作者:** Chris Dong `[一作]` (Hasso Plattner Institute, University of Potsdam), Jannik Peters `[通讯]` (Shanghai University of Finance and Economics)

**关键词:** `Computer Science and Game Theory`

本文研究了在序数多赢选举中比例性选区的重构问题，证明了满足比例性固体联盟（PSC）和强PSC的选区集总是连通的，同时分析了基于排名的比例性公正性（rank-JR、rank-PJR+）及局部稳定性的连通性与复杂性。 创新点在于提出了“有序交换”性质，利用最小需求规则证明PSC与强PSC的连通性；证明了基于排名的比例性公正性集合在一般情况下可能高度不连通，并给出PSPACE‑完整性与NP‑完全性结果；同时给出了在弱化比例要求时可实现连通的逼近因子上限（如3‑rank‑JR、3‑rank‑PJR+）。 使用的技术主要是组合重构框架、最小/强需求规则、归约（如从“次序问题”与“3‑CNF重构”）以及预算/支付体系分析；还引入了排序交换、预算分配与层次化交换策略来构造路径与证明复杂度。 论文完全基于理论分析，没有使用实际数据集，所有结果均为抽象实例与构造证明。 通过构造特定实例展示了连通性上限与下限（如NP‑完全的最短路径、PSPACE‑完整的连通性判定），并与已知的近似连通性（如EAR规则在3/2‑rank‑PJR+下连通）进行对比，展示了不同比例性公正性在重构可达性上的差异。 局限性包括：基于排名的比例性公正性在一般域下可能高度不连通，且连通性所需的逼近因子尚未确定；未探讨单峰或单交叉等受限域；对规则输出的连通性（如EAR在rank‑JR下的连通性）仍为开放问题。

---

## 497. HU2NUT: Human-Aware Humanoid Navigation Over Uneven Terrain via Hierarchical Deep Reinforcement Learning

**arXiv ID:** 2612.12609 | [PDF](https://arxiv.org/pdf/2612.12609v1)

**作者:** Wei Zhu `[一作]` (Tohoku University), Mitsuhiro Hayashibe `[通讯]` (Tohoku University)

**关键词:** `Robotics` `Reinforcement Learning` `Robotic Intelligence` `Convolutional Neural Network` `Recurrent Neural Network` `Knowledge Distillation` `Time Series` `Sequential` `Point Cloud`

提出了 HU2NUT 框架，将人类感知交互与不平坦地形的全人形机器人导航结合，实现端到端的层次深度强化学习系统。 创新点在于两阶段训练：先用运动原语和地形信息训练教师行走策略，再蒸馏为仅靠本体感知的学生策略；同时在高层使用连续 LiDAR 序列进行人类交互感知，最终统一为全局导航与低层控制共融的单一策略，实现零射程转移。 技术方法包括模仿学习+PPO 教师–学生蒸馏、基于 CNN 的 LiDAR 序列编码、RNN 低层状态记忆、强化学习高层规划、离散速度控制、地形隐式特征融合与跌落惩罚。 使用真实人类运动捕捉数据生成运动原语；仿真中采用 SFM 与 ORCA 人群模型；硬件实验在 Unitree G1 人形机器人上进行。 通过与 SONIC、AMP、PureRL、ORCA、DWA、DSRNN、NeuPAN 等 11 种基线对比，实验显示在模拟与真实场景中成功率接近 100%、碰撞率低于 1%、能耗比纯 RL 低 40% 以上、导航时间与最优学习基线相当或更优，证明零射程转移的可行性。 局限性包括：机器人速度上限 0.5 m/s 限制了对快速行人反应，缺乏侧向/后退动作；人群模型与真实人群差异导致碰撞频率升高；缺乏形式化安全保证，无法提供正式碰撞与跌落防护。

---

## 498. Beyond single positives: An empirical audit of solution-set adaptation for code retrieval

**arXiv ID:** 2612.12460 | [PDF](https://arxiv.org/pdf/2612.12460v1)

**作者:** Naman Chawla `[一作]` (Bhagwan Parshuram Institute of Technology, Guru Gobind Singh Indraprastha University), Chhavi Dhiman `[通讯]` (Delhi Technological University)

**关键词:** `Software Engineering` `Retrieval` `Representation Learning` `Transformer` `Contrastive Learning` `Text` `Benchmark`

本文研究了利用竞赛编程问题的多重可接受解（solution set）对代码检索模型进行适配的方法，提出并评估了MPR‑Hybrid系统，该系统在多语言代码上通过LoRA微调与多正样本对比损失（MPPC）进行训练，并与单正样本InfoNCE基线及未微调的预训练编码器进行对比。 创新点在于：①将每个问题的多条可接受提交视为正样本，结合被拒绝提交作为负样本，形成多正样本对比学习；②引入分层负采样与内存池硬负样本检索；③通过LoRA适配仅修改模型中指定层，保持原始权重不变。 采用的技术包括LoRA低秩适配、MPPC多正样本对比损失、InfoNCE单正样本对比、分层负采样、KNN内存池硬负样本检索、BM25关键词匹配、标识符掩码、AST变换去除文档。 使用的数据集为CodeContests（训练/验证/测试划分），CodeSearchNet（Java、Python），CodeXGLUE AdvTest（标识符混淆），以及通过BM25构造的硬候选集。 在未见问题的CodeContests官方测试、Java/Python的零样本CodeSearchNet迁移、BM25硬候选、AdvTest、以及去除文档的Python评测中，MPR‑Hybrid在大多数基线下未显示一致的显著提升；在Java迁移中有3/6基底获得提升，但并未超过未微调的冻结编码器；Python迁移中部分基底提升受文档影响，去除文档后多数提升消失。 局限性包括：无法单独评估损失函数、负采样策略或LoRA层次的贡献；实验仅使用单一随机种子；分层负样本中未使用跨语言第3层负样本；未测量程序正确性；文档移除可能掩盖真实代码理解能力；未对不同训练预算进行匹配实验。

---

## 499. TraCT: Disaggregated LLM Serving with CXL Shared Memory KV Cache at Rack Scale

**arXiv ID:** 2612.13607 | [PDF](https://arxiv.org/pdf/2612.13607v1)

**作者:** Dongha Yoon `[一作]` (SK Hynix America), Jongryool Kim `[通讯]` (SK Hynix America)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

本文提出一种基于CXL共享内存的机柜级LLM服务系统，将prefill与decode阶段的KV缓存传输从网络层切换为GPU‑CXL DMA，实现无网络跳转的KV缓存交付与前缀重用； 创新点在于：1）统一KV缓存交付与前缀缓存，完全使用CXL共享内存；2）针对当前CXL Type‑3缺失跨主机原子操作和完整缓存一致性，设计两层软件锁、软件可见性协议和基于偏移量的对象目录；3）实现CXL共享内存库与vLLM KV缓存插件； 主要技术包括CXL Type‑3共享内存、两层互斥锁（本地DRAM锁+全局CXL锁）、软件管理的缓存一致性协议（Context‑Isolated Cacheline、Flush‑Protocol、Exclusive‑Writer）、基于偏移量的指针、GPU‑CXL直接DMA、vLLM KV缓存接口以及共享对象目录与内存分配器； 在DeepSeek‑R1‑Distill‑Llama‑8B模型上，使用ShareGPT多轮对话负载和mini‑SWE‑agent的agentic负载进行评估； 与NIXL/UCX、LMCache和MooncakeStore对比，1P1D设置下在100并发会话时，本文系统TTFT平均降低2.6倍、P99降低3倍、goodput提升1.9倍；在2P2D agentic负载下，吞吐量提升1.4倍，TTFT降低3.1倍； 局限性包括：CXL共享内存仍缺乏跨主机原子操作与全设备一致性，需要软件锁和可见性协议，锁与协调开销随节点数增长；实验规模有限，仅在两台服务器与部分节点上验证；对更大规模机柜和不同CXL硬件的性能迁移仍需进一步研究。

---

## 500. Generalized Radon Space: Unified Projection Representation Across CT Geometries

**arXiv ID:** 2612.12735 | [PDF](https://arxiv.org/pdf/2612.12735v1)

**作者:** Hui Lin `[一作]`, Deyu Meng `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Biomedical Data` `Computed Tomography`

提出一种统一的连续投影表示——Generalized Radon Space（GRS），并基于该表示学习隐式神经网络以完成、跨几何重建和多几何联合训练。 创新点在于：①将所有CT几何的X‑ray线积分统一映射到一个拓扑正则化的二维坐标空间；②该空间既保留了线条的方向与距离关系，又避免了中心射线聚合，形成可连续建模的平滑场；③利用此空间可在不进行几何重采样或重新训练的情况下完成跨几何投影合成。 核心技术包括：隐式神经表示（INR）、拓扑正则化坐标映射（θ̂, ρ→Cartesian）、连续投影学习、跨几何投影映射、以及与FBP/FISTA‑TV/FBP‑UNet等传统与深度重建算法的结合。 数据集：① NIH‑AAPM‑Mayo Clinic Low‑Dose CT Grand Challenge（模拟并生成平行光束、扇形光束与静态CT投影）；② 2DeteCT（真实扇形CT投影）；③ 对应的重建图像与Ground‑Truth。 与传统重采样、CoIL、SCOPE、Spener等方法对比，GRS在多种采样条件下均显著提升 PSNR、NMSE、FSIM，尤其在稀视角、噪声鲁棒和跨几何重建上优势明显；联合多几何训练时能进一步抑制伪影并提升细节恢复。 局限性：①目前仅针对二维投影，三维拓展尚未完成；②对极度稀疏或高度不均匀采样的适应性仍有限；③在强光束硬化、散射等复杂物理效应下需要进一步校正；④训练需要足够多样化的投影样本，单一几何的样本量不足时性能下降。

---

## 501. Lane Detection and Tracking Datasets: Efficient Investigation and New Measurement by a Novel "Dataset Scenario Detector" Application

**arXiv ID:** 2612.12175 | [PDF](https://arxiv.org/pdf/2612.12175v1)

**作者:** Hossein Maghsoumi `[一作]` (University of Tehran), Babak Nadjar Araabi `[通讯]` (University of Tehran)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Data-Centric Learning` `Benchmark` `Convolutional Neural Network` `Image` `Tabular` `Review/Survey Paper`

对公开的车道检测数据集进行系统综述，提出并实现了Dataset Scenario Detector (DSD)工具，用以自动化量化数据集的精度与鲁棒性指标。 首次实现基于场景分布的自动化指标测量，为车道检测算法提供统一评估基准，并提供数据集选择的直观指南。 采用多种深度学习网络（ResNet、U-Net、CPAdv-Net、CSPDarknet等）进行场景检测，结合Python后端与LabVIEW前端实现应用。 共分析了41个公开车道数据集，包括Caltech、ROMA、KITTI、TROM、TuSimple、CULane等多种公开资源。 通过DSD输出的Excel表格对每个数据集的精度（道路类型、车道曲直、线型）与鲁棒性（天气、光照、路面、线型、交通、标线等）场景比例进行对比，模型准确率均在约90%以上。 存在类界限模糊（雾、眩光）、部分路面纹理模式未被覆盖、距离对线质量判断影响、路缘检测不确定性，以及仅针对摄像头数据的局限。

---

## 502. Kinodynamic Motion Diffusion via Temporal-Difference Learning

**arXiv ID:** 2612.12040 | [PDF](https://arxiv.org/pdf/2612.12040v1)

**作者:** Firas Al-Hafez `[一作]` (Meta), Alessandro Lazaric `[通讯]` (Meta)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Diffusion model` `Reinforcement Learning` `Rectified Flow` `Time Series` `Sequential`

提出 Temporal‑Difference Motion Diffusion（TD Motion Diffusion）方案，将短时序的冻结运动扩散模型与 TD 学习得到的价值函数、请求策略以及噪声编辑相结合，实现基于目标的机器人运动生成。 创新点包括：① 使用 TD 学习将基于分布内条件的运动扩散模型扩展到任意目标，从而实现长时域规划；② 通过 Rolling Value Guidance（RVG）直接编辑扩散窗口的噪声，以实现对未被请求约束的自由度的控制；③ 将 kinematic world model 压缩到仅 1 秒窗口、参数量为 Ardy 的五分之一，显著降低推理延迟；④ 通过将机器人跟踪器和物理仿真直接嵌入 MDP 转移，完成“kinodynamic 对齐”，无需重新训练生成器或跟踪器。 核心技术包括：自回归扩散 Transformer（rectified flow + Diffusion Forcing）、TD3+BC 与 FQL 的离线-在线 actor‑critic 学习、Hindsight Relabelling、Rolling Value Guidance（基于价值梯度的噪声编辑）以及离线数据混合训练。 使用 BONES（约 288 小时的人类运动捕捉数据）训练运动模型和离线数据；在 LAFAN1 以及实验室扫描房间（带家具的客厅和厨房）进行评估；同时使用 Unitree G1 模拟器做机器人测试。 与 Ardy（基于文本/姿态键帧的扩散规划器）在开环、Reanchor、Replan 三种闭环方式对比；以及 TD3+BC、FQL 作为基线。实验结果显示，GFQL 在 10 cm / 10° 目标成功率达 94.6%，在 5 cm / 5° 目标成功率 85.7%，比 Ardy 的 Reanchor 模式高出 10–29 点，尤其在跟踪器性能较弱时优势更明显；在带障碍的房间中仍保持 94% 的成功率。 局限性包括：仅在目标到达任务上验证，未测试更复杂的操控或多目标场景；缺乏对感知输入的利用，机器人只知道自身状态和已知家具；对低/仰姿势的成功率仍较低；对不同机器人或跟踪器的迁移仅需重新训练价值函数和请求策略，模型本身保持冻结，限制了在线自适应能力；需要大量离线录制数据和稀疏奖励，可能在数据不足或奖励设计不当时效果下降。

---

## 503. ResRound: Improving Native NVFP4 Training via Sparse Activation Residuals and Activation-Aware Weight Rounding

**arXiv ID:** 2612.11732 | [PDF](https://arxiv.org/pdf/2612.11732v1)

**作者:** LuHan Zhang `[一作]` (Harbin Institute of Technology), Shaohuai Shi `[通讯]` (Harbin Institute of Technology)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

针对 NVIDIA Blackwell GPU 上的 4‑bit NVFP4 训练，提出了 ResRound 方法，通过前向传播时的稀疏激活残差补偿和激活感知权重量化，构建了融合的高吞吐量核，实现了更低的前向量化误差和更好的训练收敛。 创新点包括：
• 采用无排序的双侧阈值选取稀疏激活残差，既降低了前向误差又保持了高效计算；
• 引入激活感知权重量化（AWR），仅在前向量化时按激活统计微调 E2M1 量化方向，保持后向梯度不变；
• 将残差选择、量化、NVFP4 GEMM 与 BF16 残差补偿融合到单一核中，利用 Tensor Core 与 CUDA Core 并行，隐藏稀疏计算开销。 使用技术包括：NVFP4 (E2M1) 量化、稀疏残差选择、激活感知权重量化、融合的 CUDA/Tensor Core 核、随机 Hadamard 变换与随机舍入（作为基线对比），以及 100M 参数代理模型进行超参数调优。 实验数据集：
• GPT‑2 345M 预训练（9B OpenWebText 令牌）
• Llama 1.24B 预训练（25B 令牌）
• 大模型吞吐量测试：Llama 2 7B、Llama 3.1 8B、Qwen2.5 14B（使用 4,096 长度、tensor‑parallelism 2、data‑parallelism 4 的 8 台 Blackwell GPU）。 与 BF16 以及现有 NVFP4（Transformer Engine）做对比。结果显示：
• ResRound 在 Llama 2 7B/Llama 3.1 8B 上实现 1.33×/1.30× 的 BF16 训练吞吐量，同时保持 96.6%/96.3% 的 NVFP4 通过率；
• 在 GPT‑2 345M 上恢复 30.7% 的 BF16 损失差距，Llama 1.24B 恢复 40.0%；
• 在 13B/14B 大模型中，ResRound 仅增加 3–16% 的步骤时间，但仍比 BF16 快 3–8%。 局限性：
• 仅在中等规模（345M–1.24B）模型上验证了收敛性，未在更大规模或更长预训练周期中测试；
• 依赖 NVIDIA Blackwell GPU 的原生 4‑bit 支持，其他硬件可能不具备同样优势；
• 稀疏残差处理虽隐藏了大部分开销，但在极高残差密度时仍有显著延迟；
• 对能耗、显存占用等系统指标的详细评估尚未给出；
• 对激活分布轻度偏离正态或无明显重尾的模型可能收益有限。

---

## 504. R$^2$UHD: Closing the Context-Detail Reciprocal Refinement Loop for Lightweight UHD Image Restoration

**arXiv ID:** 2612.12809 | [PDF](https://arxiv.org/pdf/2612.12809v1)

**作者:** Jiaxu Su `[一作]` (Nanjing Normal University), Yefeng Zheng `[通讯]` (Westlake University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Convolutional Neural Network` `Transformer` `Image`

设计了一种轻量级的超高清图像恢复网络，闭环双向细节-全局上下文交互 引入Cluster Residual Attention（CRA）将自注意力限定于聚类中心，并通过残差修正和自适应门控实现高效双向更新 双向递归细节与上下文建模、Cluster Residual Attention、局部深度可卷积残差校正、轻量级卷积和像素shuffle等 在4K-Rain13K、UHD-Haze、UHD-Snow和UHD-LL四个超高清恢复基准上训练和评测 与Restormer、IERR、UHDRes等现有轻量级模型对比，参数仅0.34M，PSNR/SSIM均超过或持平，同时推理延迟和显存最低 仍受限于更高分辨率下的显存占用和对真实场景退化的泛化能力

---

## 505. Beyond Identifiability: A Multidimensional Dataset for Human-Perceived Privacy Sensitivity in Social Media Images

**arXiv ID:** 2612.12857 | [PDF](https://arxiv.org/pdf/2612.12857v1)

**作者:** Heeju Jeong `[一作]` (Sungkyunkwan University), Eunil Park `[通讯]` (Sungkyunkwan University)

**关键词:** `Computers and Society` `Safty and Privacy` `Convolutional Neural Network` `Vision Language Model` `Contrastive Learning` `Image` `Benchmark`

构建了KoPSI数据集，对韩语社交媒体图像进行多维隐私敏感度标注，并评估现有视觉模型对识别性、位置、活动敏感度的捕捉能力。 提出将隐私敏感度拆分为识别性、位置和活动三个序数维度，并揭示位置敏感度在现有模型中的难点。 采用冻结预训练模型（CLIP、DINOv2、Places365）和全微调（CLIP、DenseNet、EfficientNet）进行三分类预测，并用二次加权Cohen's κ评估。 使用了包含4,999张Instagram韩语图像的KoPSI数据集，包含信息类型、模糊、共享许可等标注。 通过5折交叉验证与组相关拆分，对冻结和微调条件下的模型进行对比，发现识别性预测最好，位置敏感度最差，微调提升有限。 数据仅覆盖韩语社交媒体，缺乏多元评注者；模型仅基于视觉输入，未结合文本或更丰富的社会语境。

---

## 506. CookLab: Benchmarking Multimodal Perception of Evolving Physical and Chemical Processes

**arXiv ID:** 2612.12352 | [PDF](https://arxiv.org/pdf/2612.12352v1)

**作者:** Yanbaihui Liu `[一作]` (Duke University), Boyuan Chen `[通讯]` (Duke University)

**关键词:** `Machine Learning` `Generation` `Object Tracking` `Transformer` `Recurrent Neural Network` `Contrastive Learning` `Diffusion model` `Multimodality` `Video` `Audio` `Time Series` `Benchmark`

设计并发布了 CookLab 数据集与基准，收集 26.86 小时同步视觉、热像、声学、嗅觉、温湿度等多模态信息，并提供可见与隐藏表面状态注释与翻转事件，支持多任务评估。 创新点在于：①将嗅觉传感与烹饪过程同步采集并用于建模；②提供可见/隐藏表面持续状态标签；③引入跨模态预测和隐藏表面生成任务；④强调在部分可观测状态下持续跟踪与记忆。 使用多传感器同步采集（RealSense RGB/热像、麦克风、VOC 传感阵列、温湿度传感器），并结合预训练编码器（DINOv2、BEATs）、GRU/Transformer 融合、U-Net/Stable Diffusion 生成等技术；评估采用 MAE、RMSE、F1 等指标。 数据集：CookLab，覆盖 9 类食材（面包、鸡蛋、牛排等），包含 290 次烹饪记录、26.86 小时同步多模态数据、内部温度测量以及可见/隐藏表面进度注释。 与单模态、组合模态 baseline 对比，视觉+声学+嗅觉组合将可见状态 MAE 降低 23.7%，隐藏状态 MAE 降低 11.6%；相较仅用视觉的时间序列预测，融合多模态可提升约 0.1 MAE；在视觉遮挡或传感器缺失时仍能将错误降低 44%。 局限性：仅包含 9 类食材且为台面实验，缺乏跨材料、跨环境的泛化；内部温度样本有限；嗅觉信号易受环境共振影响；隐藏表面生成在物理一致性方面仍不理想；模型对时序先验过度依赖，难以完全推断真实状态。

---

## 507. DeciderGraph: Efficient Execution of Multi-step Agentic Tasks with Decision Models and Procedural Graphs

**arXiv ID:** 2612.12067 | [PDF](https://arxiv.org/pdf/2612.12067v1)

**作者:** Hannah Sansford `[一作]` (Interval), Alex Chiocchi `[通讯]` (Interval)

**关键词:** `Artificial Intelligence` `Optimization` `Agentic AI` `Large Language Model` `Graph` `Text` `Benchmark`

提出并实现了DeciderGraph框架，利用小型决策模型在预定义的程序图中执行多步企业工作流； 创新点在于用决策模型取代逐步文本指导，实现图约束下的执行，显著降低LLM调用成本，并引入可选择的推理模型升级； 技术包括程序图表示与执行、Typed决策节点、代码规则与阈值评估、模型裁剪（LoRA）以及与大规模生成模型（DeepSeek‑V4‑Flash）对比； 数据集涵盖两类任务：制造缺陷追踪（模拟注塑工厂生成的461个测试案例）与零售客服（τ²‑bench零售任务的40个测试任务）； 通过与Free agent、Graph agent、Procedural Graph等基线对比，使用准确率、耗时、模型调用次数和成本/正确答案等指标；在缺陷追踪上，Elephant‑1在准确率上高达70%+，耗时从31s降至2.8s，成本下降超过90%；在客服上，Elephant‑1在相同图约束下与其他模型保持同等成功率，但耗时从36s降至3s，成本大幅降低； 局限包括：需要专家手工编写和维护程序图，评估仅在单一图和两类任务上进行，未考虑并发负载下的成本差异，以及LoRA适配需要足够的标签数据。

---

## 508. Surface Mesh Deformation for Large-Scale Multidisciplinary Design Optimization of Aircraft Concepts

**arXiv ID:** 2612.11967 | [PDF](https://arxiv.org/pdf/2612.11967v1)

**作者:** Marius L. Ruh `[一作]` (University of California San Diego), John T. Hwang `[通讯]` (University of California San Diego)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Physics Related` `Mesh` `Graph`

开发了一种可微分的表面网格变形方法，能在概念设计阶段对具有交叉的独立组件进行大幅几何变形，并在全配置空气动力学的多学科设计优化（MDO）中实现梯度求解，随后在Embraer E175和Cessna 208两种飞机模型上进行验证并完成燃料消耗最小化优化。 创新点在于：①利用SDF与一维二分法重算交叉顶点；②通过稀疏正则化图拉普拉斯最小二乘求解将交叉运动传播到其余顶点；③在正则化项中加入非仿射校正惩罚，保持单元凸性；④整个流程保持可微分，便于自动求导与伴随灵敏度分析。 使用的技术包括：Signed Distance Function（SDF）与参数化CAD表面、图拉普拉斯正则化稀疏线性系统、Newton投影与一维二分求根、稀疏Cholesky分解、负载步进、CSDL自动求导框架和Euler/面板空气动力学求解器。 采用的数据集为两架真实飞机的CAD几何：Embraer E175（四种网格：面板、三角、四边形、六边形）和Cessna 208（单一网格），并通过对这些网格进行大幅翻转、旋转、缩放等变形来测试算法。 通过对网格质量指标（缩放雅可比、倾斜度、弯曲度等）的统计与对比，验证算法在四种网格上均能保持无单元倒置、非凸性最多仅1个；在燃料消耗优化中，面板法获得约25.9%燃料下降，Euler法约8.9%；单次网格变形耗时22–64秒（笔记本），Euler优化总耗时12.7小时（112个MPI节点）。 局限性包括：需预先设定交叉拓扑，无法在设计过程中出现/消失交叉时自动重建；不保证单元始终合法（仍需负载步进与正则化降低风险）；对C^0连续的CAD曲面投影产生梯度噪声；未包含粘性、结构或动力学耦合模型，适用于纯空气动力学优化。

---

## 509. Synthetic Identities as Demographic Priors: Anchoring Digital Twins to Estimate Subgroup Opinion

**arXiv ID:** 2612.13424 | [PDF](https://arxiv.org/pdf/2612.13424v1)

**作者:** Virgile Rennard `[一作]`, Christos Xypolopoulos `[通讯]`

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Text`

本文使用语言模型作为人口子群意见估计的先验，并与多层回归加后置化（MRP）相结合，构建混合估计器。 创新点在于将大型语言模型的预测视为子群偏离总体分布的先验，通过“锚定”给定总体结果来提升子群估计精度，并与MRP进行加权融合。 采用Claude Opus 5.5、GPT-6.2 Sol等前沿LLM，结合MRP、多层回归、总变距等统计技术进行模型调参和融合。 使用美国2026年后期的Census Household Trends and Outlook Pulse Survey、NORC Civic Health and Elections Project两大后切断问卷，以及Pew American Trends Panel波段做开发和验证。 通过与“总体结果直接使用”“MRP”“算术锚定”等基线对比，采用有效样本量（ESS）和均方误差指标；混合估计器在100人样本下相较MRP提升25–31%均方误差、33–45%有效样本量，且在20个独立样本和稀有子群上保持一致。 局限性包括仅在训练截止后收集的问卷、仅使用美国英语调查、对LLM训练信息缺乏可验证性、未检验大于800样本的情况、模型提示设计与参数仅在公开数据上调优、以及对模型记忆与偏差的深层原因尚未系统分析。

---

## 510. Coding Bounds for Robust Network Function Computation

**arXiv ID:** 2612.13139 | [PDF](https://arxiv.org/pdf/2612.13139v1)

**作者:** Qin Zhou `[一作]` (Nankai University), Fang-Wei Fu `[通讯]` (Nankai University)

**关键词:** `Information Theory`

研究有向无环网络中容错网络函数计算问题，定义鲁棒计算容量并推导其上界，提出针对向量线性目标函数的新的上界与等价关系，进一步定义线性网络码的最小距离并给出Singleton‑like和Hamming‑like界，证明在系数矩阵可逆且错误数满足一定条件下上界可达，提供示例验证改进的有效性。 提出利用强分割与矩阵秩分析得到的更紧的鲁棒计算容量上界；引入最小距离度量并给出针对任意目标函数和向量线性目标函数的改进Singleton‑like与Hamming‑like界；在可逆系数矩阵下证明上界可达，填补了之前仅对求和/身份函数已知的空白。 基于图论的割集分析、矩阵秩与线性代数工具、等价关系与强分割概念、随机线性网络码的代数方法、Schwartz–Zippel引理与球面包装论。 无具体数据集；全部为理论推导与示例性网络图（如三源网络示例）。 通过与之前的割集上界、单点与Hamming界对比，证明新界在向量线性函数以及某些特定网络上严格更小；示例显示所给单点界可被实现，说明改进的紧迫性。 上界在一般网络和中间秩不全为1或s的情形下是否可达仍未解决；缺乏构造性编码方案与高效解码算法；实际性能评估（如仿真、硬件实现）尚未开展。

---

## 511. MotionID: Motion-Aware Identity Anchoring for Identity-Preserving Video Generation

**arXiv ID:** 2612.12409 | [PDF](https://arxiv.org/pdf/2612.12409v1)

**作者:** Yiming Zhong `[一作]` (Guangdong University of Technology), Zhenguo Yang `[通讯]` (Guangdong University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Vision Language Model` `Optical Flow` `Diffusion model` `Video` `Image` `Text` `Multimodality` `Benchmark`

提出 MotionID 框架，先用无身份的提示生成运动轨迹，再根据运动结构分配稀疏身份锚点进行身份保持与视频重建。 创新点在于将身份保持视为预算化时间分配问题，利用运动结构（而非幅值）决定锚点密度；将运动合成与身份注入解耦，结合局部可靠性筛选提高锚点质量。 使用 VLM 提升提示、T2I+I2V 生成源视频、RAFT 计算光流、FaceSwap+ArcFace 进行身份候选检索与相似度过滤、质量评估、LTX‑2 进行关键帧插值重建。 采用 OpenS2V‑Eval Human‑Domain 基准（单人脸、单身体共 60 个测试样本）。 与多种闭源和开源主体转视频方法在 OpenS2V‑Eval 总分上比较，MotionID 获得 69.36 分，分别超过最强开源 VACE‑14B（63.45）和闭源 Hailuo（62.54），在身份、视觉质量、文本一致性和运动平滑度上均有提升。 局限性包括对高动态或大幅度运动的 MotionAmplitude 未提升；依赖高质量源轨迹，生成质量受限于基础模型；需要手工设定锚点预算与阈值。

---

## 512. Statistical Certification for Active Binary Classification

**arXiv ID:** 2612.12124 | [PDF](https://arxiv.org/pdf/2612.12124v1)

**作者:** Younghun Lee `[一作]`, Yuxin Chen `[通讯]`

**关键词:** `Machine Learning` `Classification` `Tabular` `Finance Related`

本文研究主动学习下的Logistic回归，提出两阶段设计和基于平均平方Wald半宽的在线L‑optimal采样规则，使得即便在主动采样条件下也能得到有效的Wald推断。 创新点在于：①证明可通过可变但足够的探索保证信息矩阵增长与MLE一致性；②在两阶段设计下，第二阶段标签不再影响后续采样，从而在不要求信息矩阵收敛到确定性极限的情况下实现Wald校验；③推导出针对目标对比分布的平均平方Wald半宽最优（L‑optimal）在线采样规则，并证明在i.i.d.候选池下可实现全在线有效推断；④通过大量实验验证上述理论，展示主动采样显著降低标准误且恢复覆盖率。 使用的技术包括：可测序列与可预见采样、Fisher信息矩阵与其极限分析、对数似然与梯度、马尔可夫不等式、中心极限定理与弱收敛、两阶段设计框架、L‑optimal设计准则、Monte Carlo评估以及对高斯逼近的Kolmogorov距离测度。 主要实验数据集包括：①二维与32维的仿真Logistic数据；②UCI Adult收入数据（预测收入>50k）在预训练表示下提取的10个主成分；③在真实标签与半合成标签两种情境下评估覆盖率与标准误。 对比方法包括：在线L‑optimal、两阶段L‑optimal、MaxDiff、Entropy、k‑center等。实验显示：①在i.i.d.候选池下，在线L‑optimal的覆盖率接近95%，Kolmogorov距离小于0.03；②两阶段设计在非i.i.d.池下显著恢复覆盖率（从约80%提升至95%）且标准误比被动采样低10–30%；③主动采样总体预测准确率与被动相近，但Wald不确定性更低。 局限性：①所有理论均为渐近结果，假设Logistic模型正确且特征维数固定；②未给出针对具体标记预算的第一阶段长度、探索率等参数的自适应选择方法；③对高维或非线性表示的推广尚未验证；④实验主要在二维/32维仿真和Adult数据上，缺乏更大规模或多任务的验证。

---

## 513. Weighted Set Cover with Constant Worst-Case Recourse: From Exponential to Best-Known Update Time

**arXiv ID:** 2612.12840 | [PDF](https://arxiv.org/pdf/2612.12840v1)

**作者:** Kaustav Paul `[一作]` (Tel Aviv University), Shay Solomon `[通讯]` (Tel Aviv University)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文提出了一种确定性动态加权集合覆盖算法，能够在每一次元素插入或删除后维护一个成本约为最优解的 O(log n) 倍的集合覆盖，且每次更新最多只修改 O(1) 个集合（即递归成本为常数），并且在最坏情况下的更新时间为 O(f log n)（f 为任一元素所在集合的最大数量）。 创新点主要有：
• 通过最大优先级调度器，将原 GKKP 算法的多层跳迁拆分为单层增减操作，保证在任何更新后只需做常数次集合增删；
• 引入“体积下限” (volume flooring) 和逐个元素移动的方式，既控制每次更新中需要搬迁的元素数量，又保持了对递归成本的严格上界；
• 设计了新的势能函数（potential function），同时考虑未完成修复的复制集合和元素的“保留成本”，使得在部分修复尚未完成的情况下仍能维持 O(log n) 的近似比；
• 结合以上技术，首次实现了“最坏情况下递归成本为常数且更新时间为 O(f log n)” 的加权集合覆盖算法。 使用的技术包括：
• 级别（level）与体积（volume）概念的改造；
• 最大优先级调度器（maximum‑priority scheduler）和队列维护；
• 体积下限（volume flooring）与逐级移动（one‑level increments/decrements）；
• 结合保留成本和保留元素的额外储备（reserve）的势能分析；
• 基于输入集合结构的高效数据结构（如密度列表、分配列表等）。 该工作为理论算法，未使用任何具体数据集；所有结果均为严格的渐进时间复杂度和近似分析。 与现有最优算法（如 GKKP、Solomon‑Uzrad 等）相比，本文实现了在 O(log n) 近似比的同时，
• 递归成本从 O(log n) 降到 O(1)，
• 更新时间从指数级或多项式级压缩到 O(f log n)，
且两项均在最坏情况下成立。 局限性包括：
• 常数因子较大（需 876~513 次内部操作才能保证近似），在实际实现中可能影响效率；
• 目前仅针对加权集合覆盖，尚未推广到其他动态优化问题；
• 仍然保持了多项式时间复杂度，但在输入规模极大时可能受限；
• 对成本比 C 的任何上界并无影响，虽然理论上可达，但在特殊实例中仍可能产生较大常数。

---

## 514. AI4Sci-Bench: End-To-End Science Tasks for AI Agents

**arXiv ID:** 2612.13502 | [PDF](https://arxiv.org/pdf/2612.13502v1)

**作者:** Guangze Luo `[一作]`, Mohamed Elfeki `[通讯]`

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Biomedical Data` `Tabular` `Text` `Benchmark`

本文提出并公开了AI4Sci-Bench——一套基于真实科研实验室提供的原始数据、软件与时间限制的端到端科学任务基准，并对模型执行结果进行了严格的可重复验证与人工审核。 创新点在于：①把科研任务从实验室直接搬到评测平台，确保任务来源与结果可复现；②引入封闭式验证器与专家审核，防止模型利用答案泄露或短路；③构建三层任务难度（已知答案、专家流程、开放问题），兼顾可验证性与科研前沿性。 技术上使用多种前沿LLM（GPT‑6.2 Astra、Fable‑5.2、Gemini‑4 Carbon/Neon等）在Harbor+Modal沙箱中运行，配合自研的“Verifier”与“Audit”框架对提交结果进行自动与人工双重检查。 数据集来源广泛，包括生命科学、化学与材料、物理、临床与流行病学、数学与神经科学等领域的原始实验文件、公开数据库、模拟器输出等，共计数百项任务；所有原始数据与验证脚本已发布至GitHub与Hugging Face。 在七种前沿模型上进行三轮尝试，最佳模型单次通过率约30%（Pass@1），总体通过率随任务层级下降；相较以往仅基于答案或简易算式的基准，AI4Sci-Bench显著提高了模型对科学推理、数据处理与工具使用的真实评估，揭示现有模型在科学推理上仍存在显著瓶颈。 主要限制包括：①大多数任务仍未被任何模型完整通过，说明任务难度过高或模型推理不足；②验证器与审核流程复杂，导致评测成本高、可扩展性受限；③部分开放问题缺乏统一参考，评测结果易受主观判定影响。

---

## 515. Task-Oriented Feedback and 3GPP Codebook-Based Precoding for FDD Multi-User MIMO

**arXiv ID:** 2612.12550 | [PDF](https://arxiv.org/pdf/2612.12550v1)

**作者:** Yongqiang Zhang `[一作]` (New York University Abu Dhabi), Qurrat-Ul-Ain Nadeem `[通讯]` (New York University Abu Dhabi)

**关键词:** `Information Theory` `Transformer` `Supervised Fine-Tuning` `Time Series`

设计并实现了一种面向任务的端到端学习框架（eCoPrec），在 FDD 多用户 MIMO 系统中联合优化下行参考信号（CSI-RS）、UE 低比特反馈策略以及基于 3GPP Type I/II 码本的多用户预编码，以最大化总下行速率。 创新点在于：① 将 UE 反馈从传统的 PMI 报告转变为针对后续预编码任务的压缩表示；② 在保持码本结构的前提下，利用 Transformer 对所有 UE 的反馈进行联合解码，直接输出码本指示器和功率分配；③ 采用可微分的近似处理量化与离散选择，使整个系统可在一阶段内进行端到端梯度训练。 核心技术包括：深度学习中的多层感知机和 Transformer 网络、有限标量量化（FSQ）与停止梯度技术、端到端的求和速率目标优化、以及对 CSI-RS 矩阵的可训练化实现。 使用仿真生成的毫米波信道数据（28 GHz，M = 16 天线，K = 4 用户，Lp = 2 传播路径等），在不同的天线数、用户数、SNR、CSI-RS 长度和路径数等参数设置下进行大量随机实验。 与三种基线（PCSI‑RZF、LF‑RZF、LCE‑ZF）相比，eCoPrec 在所有评估维度下均表现出更高的平均总速率；尤其在用户数增大、CSI‑RS 长度缩短或天线数较少时，性能提升显著，且在 Type II 码本下可达到 97% 以上的理想 PCSI‑RZF 性能。 局限性包括：仅在仿真场景验证，缺乏真实信道测量；依赖预先定义的 3GPP 码本，难以直接推广到自定义码本；端到端训练需要大量计算资源；以及在极端低信道维度或极高用户密度情况下的可扩展性尚待进一步研究。

---

## 516. Quantum-inspired media data processing

**arXiv ID:** 2612.12603 | [PDF](https://arxiv.org/pdf/2612.12603v1)

**作者:** Daniel J. Spencer `[一作]` (NIST/University of Maryland), Alexey V. Gorshkov `[通讯]` (NIST/University of Maryland)

**关键词:** `Sound` `Compression` `Retrieval` `Restoration` `Audio` `Video`

本文提出使用矩阵乘积态（MPS）和矩阵乘积算子（MPO）这一量子启发式张量网络框架，对音频和视频数据进行压缩编码，并在压缩表示上直接执行去噪、检索、时移/时空移位识别等多种处理任务。 创新点在于：①将短时傅里叶变换（STFT）幅度谱作为输入，得到更低的 entanglement entropy；②将经典信号处理操作（如谱门去噪、相似度检索、交叉相关）重写为 MPS/MPO 的张量运算；③展示在单一压缩表示下完成多步处理的可行性，强调压缩表示的复用价值；④对音频、视频数据的 entanglement 与 Fourier 频谱衰减进行定量分析，证明其低秩特性。 使用技术包括：张量网络（MPS、MPO）、奇异值分解压缩、量子状态编码、傅里叶变换 MPO、Hadamard 乘积、软硬谱门、随机投影、稀疏小波等对比方法。 数据集：音频方面使用 LibriSpeech（语音）、GTZAN（音乐）和 ESC‑50（环境声音）；视频方面使用 UCF101（动作视频）进行 entanglement 与频谱分析及时空移位识别实验。 对比方法有：密集（dense）实现、OM‑LSA 经典去噪、随机投影（preserve inner products）、稀疏小波、传统 FFT 等。实验显示：MPS 在去噪与时空移位识别中可达到与 dense 相近的性能，同时显著降低存储（压缩率 1/χ² 级），但在检索 Recall@1 上逊于随机投影；多步压缩流水线在内存占用上优于 dense 与波形方法，且能保持近乎相同的检索准确率。 局限性包括：①对低 entanglement 数据的依赖，复杂或高频细节的音视频可能导致 bond 维数急剧增长；②MPS 需要手动选择张量化顺序和截断阈值；③在某些任务（如检索）上不如专门的经典降维或小波方法；④对噪声鲁棒性受限，需更高 bond 维数；⑤尚未与量子硬件直接结合，缺乏实际量子加载效率验证。

---

## 517. Guarding Memory Validity: Learning Joint Schema and Content Maintenance for Trustworthy Self-Evolving Agents

**arXiv ID:** 2612.12580 | [PDF](https://arxiv.org/pdf/2612.12580v1)

**作者:** Zheng Jia `[一作]` (Fudan University), Xianwei Xue `[通讯]` (Baidu Inc)

**关键词:** `Artificial Intelligence` `Agentic AI` `Reinforcement Learning` `Transformer` `Large Language Model` `Text` `Sequential`

提出统一框架Self-Organizing Memory，结合结构化目录-属性-条目三层层次，实现非破坏性版本化存储与自适应模式维护； 创新点在于将记忆模式与内容维护联合到同一策略中，并通过Schema-Conditioned Policy Optimization（SCOPO）在中间状态提供语义有效性与模式健康的稠密监督，显著抑制记忆自污染； 采用基于Qwen3-4B-Instruct的语言模型，利用确定性执行器完成模式更新与条目关系转换，三阶段更新管线（决策、执行、周期维护）与SCOPO强化学习； 主要数据集为BEAM（100K、500K、1M对话）与LoCoMo（多轮时序推理），并在实验中使用多种评估指标（ABS、CR、SUM、TR等）； 与Vanilla、RAG、Mem0、A-Mem及未训练基线进行对比，Self-Organizing Memory在所有规模上均获得最高Overall得分，特别在冲突解决（CR）和总结（SUM）上提升约20-30分； 局限性包括仅针对英文文本对话，树形结构限制难以支持密集图关系或多代理共享内存，且未涉及多语言、多模态、在线反馈或隐私友好删减策略。

---

## 518. TotalChest: An Automatic 71-Structure Segmentation Model for Chest CT with Application to Anatomical Network Analysis

**arXiv ID:** 2612.12612 | [PDF](https://arxiv.org/pdf/2612.12612v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition`

---

## 519. GRAM-RR: Generative Rationale Alignment for Multi-Intent Retrieval and Ranking in E-commerce Search

**arXiv ID:** 2612.12974 | [PDF](https://arxiv.org/pdf/2612.12974v1)

**作者:** Chunyuan Yuan `[一作]` (JD.COM), Law Ching `[通讯]` (JD.COM)

**关键词:** `Information Retrieval` `Retrieval` `Recommendation System` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Chain-of-Thought` `Mixture of Experts` `Text`

提出了统一的生成式检索与排名框架GRAM‑RR，通过连续多意图状态实现检索与排名的一体化。 创新点：①使用类别锚定的连续意图状态，将检索分支与排序共享；②引入教师–学生离线推理生成理性监督并通过理性屏蔽实现在线无文本推理；③采用并行意图分解（PID）覆盖多查询面向，提升候选覆盖率。 技术：大语言模型（Qwen3 系列）+ 教师–学生理性推理；连续检索嵌入对齐；并行意图分解；多任务联合训练（生成、检索、排序）；意图条件 Mixture‑of‑Experts 排序；Fast‑Thinking 并行推理。 数据集：①Reasoning Alignment Dataset（1,000万条交互，69万用户–查询上下文，108 字节 CoT）；②Search Dataset（1.19 亿曝光，215 万用户–查询上下文，3.08 万独立商品）。 比较方法：与多种基线（SASRec、DIN、BERT4Rec、HLLM、EGRec、EGR、TIGER、GSID、OneSearch）以及生产级检索‑排名堆叠进行离线对比；N=1 与 N=4 统一输出宽度。性能：GRAM‑RR（N=4）Recall@50 0.6373/Recall@100 0.7457，GAUC 0.6456，LogLoss 0.0086；在生产堆叠上提升 +0.0455 R@50、+0.0211 R@100、+0.0218 GAUC。在线 A/B（5% 流量、9 天）CTR +0.30%，广告收入 +1.15%。 局限：①对教师理性推理的质量和行为偏差高度依赖；②多意图分支的数量需要在覆盖率与冗余之间权衡；③并行检索与向量索引在极大规模实时查询下仍有算力与内存瓶颈；④未针对多语言或开放词表意图的适配；⑤在实际业务中需监控偏见与用户体验风险。

---

## 520. Truth from Dreams: Reconciling Generated and Real Views for Monocular Dynamic Gaussian Splatting

**arXiv ID:** 2612.12859 | [PDF](https://arxiv.org/pdf/2612.12859v1)

**作者:** Zijia Dai `[一作]` (ShanghaiTech University), Guotao Meng `[通讯]` (Manifold Tech)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Gaussian Splatting` `Diffusion model` `Video` `Point Cloud`

提出 Truth from Dreams 框架，将摄像机控制的视频生成与单目动态高斯喷射（Dynamic Gaussian Splatting）结合，通过生成伪观察来补充单目视频缺失的视角信息并实现更广泛的外观渲染。 创新点包括：① 通过围绕动态主体旋转源轨迹生成虚拟相机轨迹，平衡生成可靠性与视角覆盖；② 采用逐步生成并一致性合并的方式维护共享的 4D 点云，避免生成视角间不一致；③ 引入可学习的真实视图可见性（real-view visibility），实现不一致吸收，减少生成视角与真实视角冲突导致的模糊。 使用的技术包括：动态高斯喷射（HiMoR、MoSca）、摄像机控制视频生成模型（Manifold4D、Vista4D）、基于深度与语义一致性的像素过滤、可学习的可见性权重、传统的 PSNR/SSIM/LPIPS、CLIP-I/CLIP-T 评价指标。 实验数据集为 DyCheck（iPhone 手持视频 + 远程相机验证）和 N3DV（多摄像头同步视频），均在 480×360 或 676×507 分辨率下进行训练与评估。 与单目动态重建基线（Shape of Motion、HiMoR、MoSca、ViDAR、SesplineGS）以及生成式重建基线（TrajectoryCrafter、GEN3C、Vista4D、Manifold4D、CAT4D）相比，Truth from Dreams 在 DyCheck 上 PSNR 提升约 0.8–1.0 dB，mPSNR 提升 0.4–0.5 dB；在 N3DV 上大视角变换下 mPSNR 提升 1.9–3.9 dB，mLPIPS 降低 0.03–0.05，表明在大视角偏移时重建质量显著提升。 局限性包括：① 需要生成模型的质量和稳定性；② 虚拟相机角度受限于生成模型可接受的视角偏差，过大视角仍可能导致生成失真；③ 逐步合并与不一致吸收的计算开销较大；④ 在极端动态或光照变化场景下，生成视角与真实视角仍可能出现严重冲突。

---

## 521. Shortening Reasoning Traces in Quantized Models via Risk-Adaptive Probe Scheduling

**arXiv ID:** 2612.12491 | [PDF](https://arxiv.org/pdf/2612.12491v1)

**作者:** Zhilei Liu `[一作]` (Chinese Academy of Sciences), Jian Cheng `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

提出一种低位量化模型的自适应探测间隔调度方法 RAPS，利用答案一致性停止，显著降低推理代价并提升准确率。 创新点：①用少量校准样本构造答案丢失风险标签并训练轻量化风险估计器；②根据估计风险自适应选择探测间隔；③采用两次连续答案一致作为停止信号，避免过早停止导致错误。 技术：低位量化（GPTQ W4A4）、风险估计器、答案一致性检查、两次答案一致停止规则、离散间隔采样、校准集监督、梯度下降训练、量化后冻结模型。 数据集：GSM8K、MATH-500、MMLU-Pro、GPQA Diamond、AIME 2023–2026、LiveCodeBench，600个多任务校准样本（包含数学、知识、科学、代码）。 对比方法：Vanilla、DEER、TRACE、RCPD、OT‑Penalty 等基线；RAPS 在 24 个 GPTQ 组合中平均提升 14.61% 准确率，减少 50.8% 生成 token；在 Qwen3.5‑35B‑MATH 提升 11.8% 准确率并节省 14.6% token；在 Qwen3.5‑27B 上实现 1.20×–3.61× 速度提升。 局限性：适用于可验证正确性的任务，对开放式对话或长文写作等生成质量难以量化的任务可能不适用；探测间隔在整个问题中保持固定，未能实时适应推理过程。

---

## 522. Behavior-Informed Student Modeling in Programming Practice

**arXiv ID:** 2612.12297 | [PDF](https://arxiv.org/pdf/2612.12297v1)

**作者:** Griffin Pitts `[一作]` (North Carolina State University), Bita Akram `[通讯]` (North Carolina State University)

**关键词:** `Artificial Intelligence` `Recurrent Neural Network` `Supervised Fine-Tuning` `Tabular` `Sequential`

本文研究了在编程实践中将行为信息（如提交时间、编译错误、代码改动）融入深度知识跟踪（DKT）模型，以提升学生成绩预测能力。 创新点在于提出并对比了两种行为表示方法——Attempt‑Level Signals（聚焦当前问题进展）和Sequential Behavior Patterns（捕捉多次提交中的重复行为），并发现其对不同预测阶段的贡献各异。 使用单层LSTM深度知识跟踪模型，并将上述行为特征与传统的二元正确性输入拼接后送入网络进行训练与预测。 采用公开的CodeWorkout数据集，包含195,205次提交（919名CS1学生），最终筛选出912名学生、116,030个可编译提交目标进行分析。 通过学生分离的五折交叉验证以及跨学期迁移（春→秋、秋→春）评估，Attempt‑Level Signals模型在所有设置中将AUC提升约1.4个百分点；Sequential Behavior Patterns在首个可编译提交上提升约0.27个百分点，两者结合虽提升仍低于单独使用A‑LS。 局限性包括仅使用提交级别的行为特征，未涉及代码质量或更细粒度的交互数据；组合模型在后续提交预测中表现不佳，提示需更精细地筛选或加权行为信息；且实验仅在Java练习平台上验证，泛化性尚待进一步研究。

---

## 523. Implementation aspects of Koopman models for control - A tutorial

**arXiv ID:** 2612.13371 | [PDF](https://arxiv.org/pdf/2612.13371v1)

**作者:** Alex Erdin `[一作]` (Hamburg University of Technology), Timm Faulwasser `[通讯]` (Hamburg University of Technology)

**关键词:** `Machine Learning` `Time Series` `Tabular`

实现并比较了四种 Koopman 基础的控制模型（线性EDMDc、双线性EDMDc、GeKo和KCF）在实际温度控制实验平台（TCLab）上的性能； 提供了一个统一的Matlab工具箱，实现四种模型的统一接口，系统评估了延迟嵌入、训练数据量以及不同观测函数对模型精度的影响，并在加入风扇输入的模拟场景中展示了双线性模型的优势； 采用延迟嵌入、基于观测函数的有限维 Koopman 逼近（EDMD、EDMDc、GeKo、KCF）以及 Willems 基本引理的基准方法； 使用TCLab实际实验数据（约400秒/实验，共14条轨迹，70%训练/30%测试）以及在风扇输入的无噪声模拟数据； 通过单步与多步预测误差的平均误差（摄氏度）对比，发现在线性输入范围内线性EDMDc与KCF在多步误差上略优于其他模型，而在双线性风扇输入场景下双线性EDMDc/GeKo/ KCF 在多步误差上比线性EDMDc和Willems预测低约3-4倍； 主要局限在于对高度非线性系统的适用性不足，观测函数选择易导致过拟合，且仅使用线性/双线性输入提升未能探索更复杂的输入非线性提升。

---

## 524. Stockmark-OCR: Failure-Driven Render-as-Annotation Synthesis with Verifiable Preference and Policy Optimization for Complex Japanese Documents

**arXiv ID:** 2612.12515 | [PDF](https://arxiv.org/pdf/2612.12515v1)

**作者:** Shi Chen `[一作]` (Stockmark Inc), Kosuke Arima `[通讯]` (Stockmark Inc)

**关键词:** `Computation and Language` `Recognition` `Generation` `Data Synthesis` `Image` `Text`

未提供论文内容，无法总结 无信息 无信息 无信息 无信息 缺少论文内容，无法评估

---

## 525. Truthful in Price, Grounded in Words: Proof-Carrying Context Auctions for LLM Advertising

**arXiv ID:** 2612.12337 | [PDF](https://arxiv.org/pdf/2612.12337v1)

**作者:** Arden Vale `[一作]`, Mira Hollis `[通讯]`

**关键词:** `Computer Science and Game Theory` `Recommendation System` `Adversarial Attack` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

提出 Proof‑Carrying Context Auctions（PCCA）机制，通过将广告主自然语言提示与可验证证据关联，进行验证、规范化和保守评分，确保在二价拍卖中真诚竞价不受提示操纵影响。 创新点在于①识别语义投标（semantic bidding）导致的激励失效；②构建 PCCA 以实现语义真实性与激励兼容；③引入 CHO‑Guard 基准评估提示真实性与对抗攻击。 采用语言模型排名器（TF‑IDF、BGE、交叉编码器）、文本命题验证器（BGE相似度、TF‑IDF、逻辑回归混合模型）、审计机制、置信区间估计以及统计显著性检验（bootstrap、Holm 校正）。 使用 LLMAdBench 的 1,548 条比较记录与 CHO‑Guard‑Lite 的 2,160 条受控验证样本，以及通过这些记录生成的广告语料和候选集合。 在不同排名器与提示权重下对抗实验（如查询复制攻击）对比赢家率、福利、收入与操纵收益。实验显示纯文字攻击可将赢家率从约 5% 提升至 95%，但福利和收入显著下降；通过规范化后恢复基准水平。验证器在混合方案下 FPR≈1%、FNR≈0，验证效果良好。 局限性包括①仅考虑单一广告插槽，未覆盖多槽竞争与点击竞赛；②验证仅基于构造的控制样本，缺乏真实广告主多样化主张；③保守评分与审核成本可能削弱收入；④需预提交不可变语料与审计概率预设；⑤Bootstrap 估计受共享对话限制，真实不确定性未完全体现。

---

## 526. BLADE: Block-Level Adaptive Mask Discovery with Error Compensation

**arXiv ID:** 2612.12170 | [PDF](https://arxiv.org/pdf/2612.12170v1)

**作者:** Mohammad Mozaffari `[一作]` (ElastixAI), Mahyar Najibi `[通讯]` (ElastixAI)

**关键词:** `Artificial Intelligence` `Compression` `Optimization` `Computational Efficiency` `Representation Learning` `Transformer` `Large Language Model` `Text` `Sequential`

本文提出一种块级自适应稀疏掩码发现与误差补偿框架，利用逐块两阶段优化（可微掩码搜索与权重再优化）实现高质量N:M稀疏化，显著降低训练成本。 创新点在于将端到端稀疏学习拆分为块级序列求解，使用基于Gumbel‑softmax的可微掩码搜索配合Lion显式符号优化器，解决梯度消失问题，实现一次性调优的掩码配置可跨模型、跨块迁移。 技术包括块级误差补偿（按压缩流输入、稠密流目标），可微Gumbel‑softmax掩码搜索，Lion符号优化器，权重再优化（AdamW+MuOn），以及对候选掩码的Top‑32约束和单块调参。 使用的训练与校准数据包括SlimPajama（2,048‑token序列）、自生成的推理校准集（基于NaturalReasoning、SciQ），以及评估数据集WikiText‑2、C4、Patch八任务日志极值套件与九任务推理生成套件。 在三种非推理模型（LLaMA‑2‑7B、LLaMA‑3.1‑8B、Qwen2.5‑0.5B）与三种推理模型（Qwen3‑0.6B、Qwen3‑4B、GPT‑OSS‑20B）上，以2:4和4:8稀疏率进行比较，结果显示对比MaskLLM在2:4下匹配精度但GPU内存减少约26倍、GPU‑小时减少约49倍；在4:8下取得所有模型最高下游准确率，推理模型保持78%–92%的密集推理模式准确率，远优于一切一射剪枝与轻量级学习方法。 主要限制包括块级求解的顺序贪婪性无法利用全局信号、仅使用单一数据分布导致事实回忆先行损失、压缩仍需数小时到数天、目前无通用4:8加速器支持，以及对极大模型的显存与算力要求仍较高。

---

## 527. UnMix-SEM: Uncalibrated Multi-Detector Intrinsics Extraction and Denoising in Single-View Scanning Electron Microscopy

**arXiv ID:** 2612.13210 | [PDF](https://arxiv.org/pdf/2612.13210v1)

**作者:** Marek Konecny `[一作]`, Tomas Polasek `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Convolutional Neural Network` `Image`

本文提出了一种自监督的UnMix-SEM方法，用于从单视角、多探测器的SEM扫描图像中分离出表面法向、材料对比度和频率特定残差，实现对图像的自适应去噪和再合成。 创新点在于：①将非下采样卷积网络与可微分的SEM图像前向模型耦合，避免了硬性几何校准；②通过稀疏的球形颗粒伪地面真相进行自监督训练，克服了缺乏标注的难题；③利用低频/高频残差分离实现上下文感知去噪，显著提升了噪声抑制效果。 核心技术包括：自监督学习、可微分渲染器（Differentiable Renderer）、非下采样卷积 + ASPP编码器、低频高频残差分离头、球形颗粒伪地面真相生成、双阶段训练（预训练+去噪微调）。 使用了全新的 UnMix‑SEM 数据集，包含 168 个 1.5 MP 三通道SEM图像三元组，来自 9 种无机样本，使用 Thermo Fisher 的 Trinity Detection System 采集，涵盖三种探测器（T1、T2、ETD）。 方法在定量评估中相较于多种基线通道融合策略（平均、极大/极小、梯度域融合等）实现了平均 PSNR 提升约 +13.3 dB（在严重噪声 σ≈0.4 的输入上），并在主观用户研究中得到非专业和专业受访者的偏好验证；不过专家指出在高信噪比场景下细节衰减明显。 局限性包括：①对高频残差的分离仍不完美，导致高SNR图像细节衰减；②模型训练依赖有限规模的数据集，可能难以推广到其他SEM系统或不同探测器配置；③伪地面真相仅基于球形颗粒，可能引入形状偏差，影响泛化性。

---

## 528. Harmony without Uniformity: Towards Weight-Free Multi-Reward Reinforcement Learning

**arXiv ID:** 2612.11922 | [PDF](https://arxiv.org/pdf/2612.11922v1)

**作者:** Xu Ma `[一作]` (Adobe), Yun Fu `[通讯]` (Northeastern University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Reinforcement Learning from Human Feedback` `Diffusion model` `Flow-based Model` `Transformer` `Reinforcement Learning` `Image` `Text` `Multimodality`

提出一种无权重的多奖励强化学习方法Harmony，使用奖励分位数乘积和正态化得分来衡量样本的优势，并在图像生成和语言模型上进行实验； 打破传统多奖励方法中固定交换率的假设，创新地利用奖励分位数的乘积体现弱奖励的影响力，并通过正态化保持优势的对称性，实现单元无关、弱奖励感知和无权重调节； 采用分组强化学习框架，对每个奖励进行分位数排名，计算占优势体积的对数乘积，映射为标准正态得分；对特定奖励加入拉格朗日乘子实现目标约束；使用DiffusionNFT、Flow-GRPO-Fast、Safe RLHF等现有RL算法作为底层； 在图像生成任务中使用SD3.5-M模型，结合DiffusionNFT、Flow-GRPO-Fast进行文本到图像的多奖励训练，评估集包括OCR、PickScore、HPSv3、CLIPScore、ImageReward、Aesthetic、UnifiedReward等；在语言模型任务中使用Alpaca‑7B、PKU‑SafeRLHF提示，评估安全性与有用性指标； 与加权求和、GDPO、CorrGRPO、Pareto等基线在同一组奖励下进行比较，采用奖励分数、平均排名、GPT‑4o对比赢率、KL散度等指标；实验表明Harmony在所有奖励上均取得更高分数、排名更靠前，并在安全性与有用性平衡上优于传统方法； 对比方法主要基于分组RL，需设定组大小；在极高维奖励空间或奖励分布异常的场景下效果未知；未对非视觉领域或离散动作空间的任务进行深入验证；

---

## 529. Instruct2Alert: Decoupling Visual Verification from Temporal Alert Control in Video Safety Monitoring

**arXiv ID:** 2612.12805 | [PDF](https://arxiv.org/pdf/2612.12805v1)

**作者:** Yoel Shin `[一作]` (Pohang University of Science and Technology), Sangwoo Mo `[通讯]` (Pohang University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Transformer` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

提出并实现了 Instruct2Alert 工作流，将自然语言安全监控指令拆解为目标、可验证条件、定位配置和持续时间阈值，利用视觉语言模型进行帧级验证，并通过时间控制器生成稳定的警报区间，在新构建的 100 例情景视频基准上进行评估。 创新点：① 在指令驱动监控中首次实现指令解构与时间判断的完全分离；② 通过规划、可验证提示和时间控制三阶段分解显著提升覆盖率的同时大幅降低误报；③ 提出了新的 100 例区间级基准和相应评估指标。 使用技术：视觉语言模型（如 Qwen3‑VL‑8B、LLaVA‑OneVision‑1.5‑8B 等）+ 目标检测/姿态/深度模块 + 规划器生成规范 + 时间控制器（激活阈值与清除容忍） + 语义解析器。 使用数据集：85 段视频，来源于 UCF‑Crime、AI‑Hub CCTV、YouTube、iSafetyBench、NWPU Campus、WEDA‑FALL，构成 100 个包含正负区间的情景基准。 比较方法：与直接提示、仅视觉验证、仅时间控制等阶段组合对比；完整流程在区间级评估中误报事件减少 65.8%，区间召回提升至 0.934，F1 为 0.712，检测延迟略增；与多种外部方法对比时表现优于现有基准模型。 局限性：① 仅支持单目标、单可验证谓词、单持续阈值的简单指令；② 仍受视觉语言模型帧级准确率限制，误报仍存在；③ 基准仅覆盖含正例视频，未考察长时间负面场景；④ 对嵌套/多时长逻辑缺乏支持；⑤ 部署需人工审核与流程复核。

---

## 530. Improving Hybrid Attention for Efficient Autoregressive Video Generation

**arXiv ID:** 2612.13428 | [PDF](https://arxiv.org/pdf/2612.13428v1)

**作者:** Liuzhou Zhang `[一作]`, Harry Yang `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Knowledge Distillation` `Benchmark` `Transformer` `Recurrent Neural Network` `Video`

提出了 Video Hybrid Attention（VHA）和离线层选择方法（DLS），实现了在预训练自回归视频模型上的高效混合注意力转换，显著提升了推理速度与显存利用。 创新点包括：①联合多帧 KV 拟合与共享先验，消除顺序写入偏差；②通道级遗忘与重叠局部软化窗口，实现历史信息与局部细节的平衡；③基于完整网络特征对齐的离散层选择算法，避免单层评分误差堆叠；④三阶段后训练转换流程，将预训练模型无重训练迁移至混合注意力结构。 使用技术：混合软化注意力 + 线性 RNN、通道级遗忘、联合多帧 KV 拟合、Gumbel‑softmax 离散层选择、全网络特征对齐、LoRA 微调、三阶段蒸馏。 使用数据集：VBench（Short/Long）用于评估；VidProM（训练与校准）用于构建训练提示；还在内部使用 3,000 条教师生成的 latent 进行蒸馏。 方法与基线（Causal Forcing、ARL^2、Video DeltaNet 等）在 VBench 视觉质量与推理效率上对比。VHA 在 50% 替换时可保持与教师相近的视觉质量；在 75% 替换下实现 2.14× 的速度提升、51.7% 的峰值显存降低（921 帧），并显著优于传统层选择算法（ARR）。 局限性：目前仅在 3 帧块的自回归架构上验证，缺乏对更大模型、极长视频（> 10k 帧）或实时交互场景的深入评估；离散层选择对不同任务或超参数的泛化仍待进一步探究。

---

## 531. One Perturbation Is All You Need: Universal Test-Time Defense for CLIP via Prototype-Guided Bidirectional Optimization

**arXiv ID:** 2612.13157 | [PDF](https://arxiv.org/pdf/2612.13157v1)

**作者:** Zekun Li `[一作]` (Chongqing University), Tao Xiang `[通讯]` (Chongqing University)

**关键词:** `Computer Vision and Pattern Recognition` `Adversarial Attack` `Retrieval` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

提出了一种 Prototype-guided Bidirectional Counterattack（PBC）框架，利用单一防御扰动在测试时提升视觉‑语言模型的鲁棒性。 创新点在于发现对抗攻击在视觉‑语义嵌入空间中产生共享方向性偏移（Shared Adversarial Shift），并通过多视角原型构建、双向特征恢复和梯度正交分离共同学习统一防御方向，实现无参数更新的通用防御。 采用多视角增强原型构建、双向特征恢复（正向吸引、反向排斥）、梯度正交修剪（Orthogonal Gradient Surgery）以及对抗扰动的无参数测试时防御技术。 实验使用13个分类数据集（Caltech101/256、ImageNet、CIFAR10/100、STL10、OxfordPets、Food101、DTD等）以及Flickr30K、MSCOCO等检索任务。 与样本级防御方法（Anti-Adv、HD、TTC、MAC、DOC）对比，PBC平均鲁棒准确率提升约10.4%（最高28.5%），跨数据集、跨攻击、跨任务迁移性强，推理时间仅20 ms/样本。 局限在于对干净样本的准确率略有下降，且单一防御扰动在极大攻击预算或未知任务上可能效果有限。

---

## 532. FUSE: From Discrete to Continuous Attribute Unlearning in Recommender Systems

**arXiv ID:** 2612.12929 | [PDF](https://arxiv.org/pdf/2612.12929v1)

**作者:** Yuyuan Li `[一作]` (Hangzhou Dianzi University), Qiang Zhao `[通讯]` (Hangzhou Dianzi University)

**关键词:** `Information Retrieval` `Recommendation System` `Safty and Privacy` `Tabular`

提出了一种统一的属性去学习框架，既能处理离散属性，也能处理连续属性，从而保护推荐系统中用户隐私。 创新点在于通过抑制属性诱导的局部几何关系来削弱隐式函数映射，同时保持原始推荐排名的几何结构，兼顾去学习效果与推荐性能。 主要采用几何公式化的方法，结合属性去学习的正则化技巧，对嵌入向量进行局部几何抑制。 在四个真实数据集上进行实验，涵盖多种推荐任务和用户属性类型。 与现有的离散属性去学习方法比较，实验显示该框架在连续属性去学习上效果更佳，同时保持推荐精度，整体平衡了去学习效能与推荐实用性。 局限性包括：仍无法彻底消除所有连续属性信息，且抑制几何关系时可能对嵌入结构产生微小扰动，导致部分推荐指标略有下降。

---

## 533. Distributed Control Barrier Functions with Feasibility-Preserving Adaptive Allocation

**arXiv ID:** 2612.13203 | [PDF](https://arxiv.org/pdf/2612.13203v1)

**作者:** Ming Li `[一作]` (KTH Royal Institute of Technology), Dimos V. Dimarogonas `[通讯]` (KTH Royal Institute of Technology)

**关键词:** `Multiagent Systems` `Robotic Intelligence` `Optimization` `Sequential`

研究分布式控制边界函数(CBF)基 QP 的实现，解决局部 QP 可行性问题； 首次将可行性边际与对数障碍结合，在分配过程中始终保持可行性，并证明在冻结状态下收敛到中心最优附近； 采用凸优化、对数障碍流、子梯度流以及局部可行性评估程序； 在多机器人 reach‑avoid 实验中使用双积分器模型，8/20 机器人，包含成对碰撞避免和集体约束； 与预分配、子梯度流和中心化 QP 比较：预分配停滞、子梯度流出现不可行 QP 并停止；本方法无不可行 QP、完成任务，收敛误差低于中心化 QP，安全性得到保证； 理论证明仅适用于冻结状态，闭环最优性间隙未完全解析；采样实现和离散化稳健性未给出；对更复杂约束或非线性系统的推广仍待验证。

---

## 534. Overlap-Aware Soft-InfoNCE for Fine-Grained Emotion Classification

**arXiv ID:** 2612.11754 | [PDF](https://arxiv.org/pdf/2612.11754v1)

**作者:** Jing Meng `[一作]` (University of Southampton), Xinyu Hu `[通讯]` (McGill University)

**关键词:** `Machine Learning` `Classification` `Transformer` `Contrastive Learning` `Text`

提出一种基于监督对比学习的细粒度情感分类框架 OASI，通过利用原始多标注信息对正样本软加权、对负样本抑制假负信号，并在 RoBERTa 基础上训练得到更优表示。 创新点包括：① 引入注释分布（多标注投票分布）的余弦相似度对正样本进行软加权；② 利用原始标签集的 Jaccard 重叠度对负样本进行动态抑制，显式剔除因标注歧义导致的假负；③ 将这两种权重融入修改后的 InfoNCE 损失（Overlap‑Aware Soft‑InfoNCE），从而在细粒度情感任务中更好地处理长尾和模糊类别。 技术栈：监督对比学习（SCL）、RoBERTa‑base 编码器、投影头、交叉熵分类损失、Soft‑InfoNCE 损失、标签集 Jaccard 计算、Cosine 相似度权重、梯度正则化。 使用 GoEmotions 数据集，保留其原始多标注记录，构造单标签基准，去除 Neutral 类别，并在训练/验证/测试集上评估。 与多种基线（BERT、RoBERTa、ELECTRA、SACL、TFD、BERT_CDP+MLM、LCL、HypEMO、TACO、AML、ChatGPT、EmoLLaMA）在 Accuracy、Weighted‑F1、Macro‑F1 上对比，OASI 在 Macro‑F1 上提升 1.23%（59.46% vs. 58.23%），是当前 SOTA 的最佳表现，Accuracy 与 Weighted‑F1 的提升有限。 局限性：改进主要体现在 Macro‑F1，Accuracy 与 Weighted‑F1 提升不显著；对假负与硬负的区分仍可进一步细化；实验仅在单标签基准上进行，未验证多标签预测的泛化能力；方法对超参数（如重叠阈值、α）敏感，需进一步研究其鲁棒性。

---

## 535. Sampling from Secondary Polytopes

**arXiv ID:** 2612.12712 | [PDF](https://arxiv.org/pdf/2612.12712v1)

**作者:** Apostolos Chalkis `[一作]` (GeomScale), Elias Tsigaridas `[通讯]` (Inria Paris and IMJ-PRG, Sorbonne Université)

**关键词:** `Computational Geometry` `Optimization` `Computational Efficiency` `Mesh`

本文提出一种只依赖正则三角化优化算子而不枚举顶点的二次多面体（secondary polytope）采样与体积近似方法，并实现了开源软件； 创新点在于利用优化算子实现分离和边界判断、引入Wolfe最小范数点方法提升分离效率、证明在固定维数下可在多项式比特复杂度内获得精确连续采样和随机体积近似，以及给出内球半径下界； 主要技术包括正则三角化的提升（lifting）与GKZ向量、Wolfe最小范数点算法、hit‑and‑run 随机游走、GLS（Grötschel–Lovász–Schrijver）椭圆法、Rational 重排与Cholesky协方差逼近、以及冷却球（cooling‑balls）多阶段体积估计； 使用的实验数据集涵盖：凸N-gon（N=4–50）、共线点集（N=10–50）、kΔ₂网格（k=3–8）、四维立方体、随机整数点（d=2–4、m≤40）、以及其他特殊多面体； 与传统顶点枚举（Vertex enumeration）和现有polytope求解器对比，采样器在大多数实例（如50-gon、40-collinear、5×5网格）仅需几小时即可获得有效样本，而枚举需要数年甚至不可行；在体积估计上，10%误差率在大多数实例保持在5–15%以内，且计算时间仅为枚举法的千分之一； 局限性包括：近边界提议的分离判断容易失败（需多次循环），高维或非简单多面体时内球半径比率增大导致查询次数激增；方法依赖固定维数，且无法直接产生顶点；对非凸或非正则三角化的多面体适用性有限。

---

## 536. Reference-Free Skill-Based Self-Evolution for Professional Work

**arXiv ID:** 2612.13587 | [PDF](https://arxiv.org/pdf/2612.13587v1)

**作者:** Ziru Chen `[一作]` (Google Cloud AI), Honglong Cai `[通讯]` (Google Cloud AI)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Chain-of-Thought` `Multimodality` `Text` `Image` `Benchmark`

本文提出并实现了 SkillOpt-GDP，一个完全参考无关的技能自进化框架，利用大语言模型（LLM）对长期专业任务的执行轨迹进行批判和配对验证，从而在缺乏外部验证者的非可验证任务环境中实现智能体的自我改进。 创新点包括：① 将 LLM 完全替代传统的外部验证者，完成轨迹批判与验证；② 引入多模态文件表示与步骤级叙述，提升 LLM 对长轨迹的可验证性；③ 构建 GDPJudgeBench 诊断基准，用以评估和剖析 LLM 在批判与验证两项核心能力上的表现，揭示验证准确性是实现自进化的关键瓶颈。 技术手段主要包括：LLM（Gemini、Claude 等）作为批判者与验证器；基于 Docker 的隔离沙箱与 ReAct 交互工具；多模态文件表征（结构文本+视觉图像）；无参照的批判-生成-验证循环；以及针对长轨迹的步骤级叙述生成。 使用的数据集有：GDPval（220 条专业任务，44 训练、22 验证、154 测试）和 JobBench（65 条任务）用于评估与迁移；GDPJudgeBench 诊断基准基于 GDPval 训练任务的轨迹与隐藏评分，用于评估批判与验证能力。 对比方法：将 SkillOpt-GDP 与无技能基线、原 SkillOpt 等进行比较。实验结果显示：在 GDPval 上，SkillOpt-GDP 可将评分提升至 84.4（最高），相对无技能提升 5.0 分；在 JobBench 上实现 40.2 分，提升 4.3 分。不同 LLM 的批判/验证质量（如 NGC、tie 召回）与最终性能呈正相关；高质量批判和高 tie 准确度的验证器能显著提升自进化效果。 局限性：① 仅在四个前沿 LLM 与两套任务上验证，难以直接推广至其他模型或更大规模任务；② 验证集规模小，分割不稳定性未系统评估；③ GDPJudgeBench 作为离线诊断基准，未覆盖在线迭代过程中的动态分布变化；④ 仍依赖 LLM 的验证准确性，若验证失效可导致已获得的改进被误删，验证能力仍是可扩展自进化的关键瓶颈。

---

## 537. Artists' Strategies to Circumvent Representational Biases and Censorship in Text-to-Image Generation

**arXiv ID:** 2612.12955 | [PDF](https://arxiv.org/pdf/2612.12955v1)

**作者:** Mijntje de Groote `[一作]` (University of Amsterdam), Piera Riccio `[通讯]` (University of Amsterdam)

**关键词:** `Human-Computer Interaction` `Generation` `Explainability and Interpretability` `Safty and Privacy` `Diffusion model` `Prompt Engineering` `Text` `Image`

通过对10位艺术家进行访谈、思考口述和后任务访谈，定性分析他们在使用Stable Diffusion 3生成文本到图像时如何识别并规避代表性偏见。 将人本体验与后现象学框架相结合，揭示了偏见的交叉性、二级偏见与算法自我审查，强调偏见是结构性问题而非单纯技术缺陷。 采用用户中心的定性研究方法（预任务问卷、思考口述、后任务访谈），以及负向约束、语言变通和反复试错的提示工程，配合Stable Diffusion 3模型。 无公开数据集；研究基于艺术家自创情景与模型生成结果，无额外训练数据。 未进行量化性能对比；研究采用主题分析和案例描述，未给出模型性能指标。 样本量仅10人，局限于Stable Diffusion 3的第三方实现，结果可能不具普适性；定性方法难以量化普遍性。

---

## 538. TopoLearner: Topological Continual Learning for Large Language Models

**arXiv ID:** 2612.12846 | [PDF](https://arxiv.org/pdf/2612.12846v1)

**作者:** Abdulkadir Erol `[一作]` (University of Central Florida), Mubarak Shah `[通讯]` (University of Central Florida)

**关键词:** `Machine Learning` `Representation Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

本文提出了一种基于拓扑学的持续学习框架TopoLearner，利用注意力投影矩阵的持久同调特征来识别并冻结对任务最敏感的参数，从而在多任务环境下高效、低消耗地进行微调。 创新点在于：1)首次将持久同调（PH）应用于LLM权重行云，量化任务诱导的结构变化；2)基于此构造任务依赖的拓扑配置文件，用于决定冻结哪些投影；3)设计了四种拓扑配置维护策略（静态、重置、移动平均、遗忘触发），兼顾性能与计算开销。 主要技术包括：持久同调（PH）与Wasserstein距离评估矩阵结构变化；注意力投影行云构建；基于拓扑距离的层级敏感度排序；参数冻结与局部Fine‑Tune策略。 使用了两个大规模连续学习基准：Standard CL（4个文本分类任务）和Large‑Number‑of‑Tasks（15个任务，包含CL、GLUE、SuperGLUE、IMDB等）。 与SeqFT、SeqLoRA、N‑LoRA、GORP等基线比较，TopoLearner（尤其是重置策略）在Standard CL平均准确率提升至80.2%（比SeqLoRA高5.0点），在Large‑Number‑of‑Tasks提升至72.0%（比SeqLoRA高9.1点）。同时仅更新9.1%参数，Fine‑Tune时间仅2.5/1.2分钟/顺序。 局限性包括：1) 只考虑H0同调，未探索更高维拓扑信息；2) 需要对每个投影矩阵进行PH计算，虽然已优化但仍存在计算开销；3) 依赖于预训练模型的结构，对不同架构的泛化需要进一步验证。

---

## 539. Model underspecification contributes considerable uncertainty to explainable AI attributions of western U.S. water scarcity

**arXiv ID:** 2612.11847 | [PDF](https://arxiv.org/pdf/2612.11847v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 540. Scaling Looped Language Models: Regularization and Efficiency in Depth

**arXiv ID:** 2612.13385 | [PDF](https://arxiv.org/pdf/2612.13385v1)

**作者:** Boyi Zeng `[一作]`, Fuli Luo `[通讯]`

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Sequential` `Benchmark`

将循环语言模型（Looped Language Models）扩展到700B参数规模，提出MiMiMo架构并进行对比实验。 创新点在于发现循环整个22层块并仅共享专家（expert‑tied loop）能在超大规模下实现参数、训练与推理效率提升，同时具备自正则化能力。 使用MiMiMo架构（HySparse2 attention + MoE + 专家共享循环）和常规深度扩展（depth upcycling），在SFT中训练循环与非循环模型。 数据集包括158源长尾代理轨迹（软件工程、设计、通用助手、计算机使用、科研）以及三项基准：DeepSWE、AutomationBench 和内部 200 任务特征请求集。 通过对比验证/外部损失、任务通过率、生成 token 数量等指标，循环模型在 87B 训练 token 之后比深度扩展模型拥有更低的验证/外部损失、更高的任务通过率、以及更少的 token/请求数。 局限性包括仅在特定大规模 MoE 体系下验证，未探讨中小规模或其他架构的可迁移性，且主要评估在监督微调阶段的表现，缺乏对生成多样性或长序列推理等方面的深入分析。

---

## 541. Multimodal large language models can match human raters when comparing the quality of photoacoustic images

**arXiv ID:** 2612.13242 | [PDF](https://arxiv.org/pdf/2612.13242v1)

**作者:** Janek Gröhl `[一作]`, Kristen Meiburger `[通讯]` (Politecnico di Torino)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Prompt Engineering` `Image` `Biomedical Data` `Benchmark`

本文对11种多模态大语言模型（MLLM）在光声图像（PAI）质量评估任务中进行了基准测试，分别对单幅图像进行绝对评分和对同一对象的两幅变体进行两选一比较（2AFC） 创新点在于首次将MLLM应用于光声成像质量评估，系统考察了模型对成像模态的识别、绝对与比较评分的性能以及微调对质量判定的影响 技术手段包括零射击提示、基于Bradley–Terry模型的2AFC聚合、线性探针读取视觉特征、以及对4B参数模型进行LoRA微调 使用的数据集为9个公开光声数据集（Meng等、Duke PAM、Davoudi等、OADAT、EFA、PHIRE、PhotIQA、Digital Twin、PAM3），其中包含人类专家或众包的质量标签 通过比较模型与人类内部一致性的Kendall‑τ_b，发现单幅图像绝对评分的模型与人类的匹配度仅为0.13–0.51（低于人类一致度0.67），但在2AFC任务中部分专有模型达到0.59–0.75的人类水平；微调在分布内显著提升，但未能迁移到未见数据集 局限性包括每个数据集样本量有限、模型对光声模态识别率低、仅依赖通用图像特征、微调效果不具泛化性、提示未充分优化，以及使用的质量标签以感知优先级为主，缺乏临床诊断标准

---

## 542. Drawing on Graphs to Visualize Sets

**arXiv ID:** 2612.12954 | [PDF](https://arxiv.org/pdf/2612.12954v1)

**作者:** Steven van den Broek `[一作]` (Eindhoven University of Technology), Bettina Speckmann `[通讯]` (Eindhoven University of Technology)

**关键词:** `Computational Geometry` `Graph`

提出 GraphSets——一种将抽象集合系统视为超图，先用克里克图和 Kamada‑Kawai 布局得到元素位置，再计算支持图、正交重绘并采用 Kelp 风格渲染的端到端可视化管线。 创新点在于将集合可视化拆分为两步：先把超图映射为普通图做力导向布局，再利用支持图（短链、可标签化）和正交布局得到紧凑且结构清晰的封闭形，避免 ILP 规划、集合分割或多重绘制所带来的可扩展性与可读性问题。 使用技术包括：超图支持图构造、Kamada‑Kawai 力导向布局、MSTIteration 启发式生成短支持、OGDF 的 OrthoLayout 正交布局、Kelp 风格融合与圆角矩形封闭形、标签与区域布局算法。 实验数据集包括：RectEuler、MosaicSets、BlockSets、MetroSets、Shakespeare、Magic: The Gathering、GBM mutations、Movies 等，涵盖从十个到数千个元素的中大型集合系统。 通过与 ILP 方法（MosaicSets、BlockSets、RectEuler）以及 MetroSets 的对比，GraphSets 在几秒内完成可视化，空间利用率高于 ILP 方案，且在中大型数据集上保持清晰且不出现分割/多重绘制现象；ILP 方法在此类数据集往往超时或产生大量空隙。 局限性：仍需多次随机迭代以获得最优布局；对极大数据集仍存在白色空隙；缺乏动态交互与布局过渡支持，稳定性与心智映射的研究尚未完成。

---

## 543. Constitutional Multi-Order Recursive Self-Improvement: Anytime-Valid Statistical Gating and Sandboxed Meta-Optimization

**arXiv ID:** 2612.11856 | [PDF](https://arxiv.org/pdf/2612.11856v1)

**作者:** Geunbin Yu `[一作]`, Inho Choi `[通讯]`

**关键词:** `Artificial Intelligence` `Optimization` `Meta Learning` `Large Language Model` `Reinforcement Learning` `Text` `Sequential`

提出 PESCO-RSI 架构，结合 Ring 0 固定核、三阶可变 Ring 1 层级以及在线多重检验与杀死开关，自动化递归自我改进。 创新点在于：① 将可验证的不可变核心与可改动层级严格分离；② 采用可预测的投注置信序列和 SAFFRON FDR 控制实现任意时间有效的序列检验；③ 设计异向回归抑制与七个失效开关，防止奖励黑客、误报与功能退化。 使用的技术包括：Lean 4 形式化验证、SHA‑256 基础件校验、可预测投注马尔可夫链、SAFFRON 在线 FDR、AST 预测器、基于 UCB1 的提议归档、多文件安全补丁合成以及遥测驱动的元优化器进化。 数据集涵盖：Lean 4 定理证明库（含 88 个门控定理与 5 个未见集），4 B 参数语言模型的 MMLU‑Pro 推理轨迹（64 条），以及用于实验的多轮自我改进的随机生成定理集合。 通过与基线方案比较，PESCO‑RSI 在 Lean 4 定理证明任务中实现了 5 代无回归晋升、5/5 未见集 100% 通过率、平均净效用提升 +0.183；在多文件补丁实验中 5/5 成功通过；在元优化器层面提升 0.0054 的净效用；在 4 B 推理任务中及时拦截 14.06 pp 的表面误导，确保最终性能不下降。 局限性包括：① 第三阶元优化器在更大规模任务上的持续推进尚未验证；② 仅在确定性可验证域（Lean 4、Python 单元测试）中实现，缺乏对开放域的推广；③ 4 B 语言模型实验仅在 2048‑token 截断下完成，未覆盖更长上下文的多轮改进。

---

## 544. Causal distance: comparing randomized computations that must be matched in time

**arXiv ID:** 2612.12703 | [PDF](https://arxiv.org/pdf/2612.12703v1)

**作者:** Sebastian Ben Daniel `[一作]` `[通讯]` (Ben Gurion University of Negev), Sebastian Ben Daniel (Ben Gurion University of Negev)

**关键词:** `Computational Complexity`

研究随机程序在时间约束下的耦合距离，定义并分析其结构、层级及计算复杂性。 首次将因果耦合距离与自适应 Wasserstein 距离、预测过程等级等概念统一，证明其层级恰好为 ⌊N/2⌋，并给出多种计算复杂性界限。 采用树自动机、马尔可夫过程、能量轮廓、马尔可夫链与分层距离的动态规划、算术逻辑等理论工具。 无实验数据集，所有结果均为理论证明与合成实例。 通过与传统的总变差、输出分布、随机化协议等度量对比，展示因果耦合能更精准捕捉时间信息；在不同表示（OBDD、电路、多项式）上给出多样的多项式/多项式复杂度与 NP/PSPACE/EXP 结果。 局限在于多层级等价判定的完全性未完结、精细的精度阈值与多项式度数的界限仍开放、以及对某些耦合大小的上界缺失。

---

## 545. WholeDex: Hand Pose as an Interface for Whole-Body Dexterous Interaction Generation from Human Videos

**arXiv ID:** 2612.13359 | [PDF](https://arxiv.org/pdf/2612.13359v1)

**作者:** Hok Wai Tsui `[一作]` (Hong Kong University of Science and Technology), Ping Tan `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Robotics` `Pose Estimation` `Robotic Intelligence` `Optical Flow` `Video`

利用单目视频提取的人体全身运动，并与独立合成的机器人抓握姿态相结合，构造全身抓握交互参考。 通过“手位姿作为接口”(Hand‑Pose‑as‑Interface)方法，将机器人手姿与物体姿态直接耦合，避免了完整手指与物体轨迹重建，显著提升了交互一致性与可追踪性，并实现交互可组合重用。 使用GVHMR+GMR进行人体运动重定向，UltraDexGrasp合成抓握，手位姿接口解析，解析式物体姿态构造，边界约束非线性最小二乘优化，碰撞与支撑约束。 基于Wan生成的合成视频，以及Unitree G1机器人与BrainCo/Inspire抓手的真实数据，评估单手与双手抓握场景。 与基线GRAIL和CARI4D‑GMR比较，WholeDex在穿透率降至0.16%（单手）/0.1%（双手），接触保持率100%，物体平滑度和跟踪误差显著低于对手；在物体换用实验中仍保持低误差。 限制在于对抓握合成质量与支持表面假设的依赖，计算耗时约2–4分钟，且在极端关节约束或多物体交互场景下仍需进一步验证。

---

## 546. FGA-WAM: Flexible Grounded Acceleration Across Autoregressive and Non-Autoregressive World Action Models through Joint Video-Action Signals

**arXiv ID:** 2612.12151 | [PDF](https://arxiv.org/pdf/2612.12151v1)

**作者:** Jinhee Kim `[一作]` (Duke University), Huanrui Yang `[通讯]` (University of Arizona)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Mixture of Experts` `Vision-Language-Action Model` `Video` `Sequential` `Benchmark`

本文提出 Flexible Grounded Acceleration (FGA)，一种基于跨模态注意力指纹的块级跳过机制，用于加速拥有独立动作专家的世界动作模型（WAM）的推理。 创新点在于：①识别并利用动作专家中“推理冗余”现象；②设计跨模态指纹（同时考虑动作输入和视觉上下文）来判断是否跳过；③使用自适应阈值控制器，使单个检查点即可在不同算力预算下工作；④结合残差外推预测，降低跳过误差。 核心技术包括跨模态注意力指纹构造、余弦相似度跳过门控、指数移动平均阈值调节、secant外推残差预测，以及在训练中引入soft skip概率和skip‑rate约束的微调方法。 使用 LIBERO、LIBERO‑Plus、LIBERO‑Pro 这三个大型仿真机器人基准，及 RoboTwin 2.0 的双手操作任务进行评估。 与密集推理和固定缓存方法 C³ache 以及步骤跳过方法对比，FGA 在 AR 和非 AR WAM 中能够跳过 51.6–60.2% 的动作专家块，保持成功率仅下降 ≤1.6pp，并在 FAST‑WAM 系列中实现 1.45× 的块级加速，且在分布偏移和跨平台评测中保持鲁棒性。 局限性包括：①跳过错误仍可能在极端视觉/动作变化情形下累积，导致失败；②在极高跳过率时，控制器调节可能需要更多迭代；③当前方法主要针对独立动作专家的 WAM，对共享变压器或其他架构的通用性尚待验证。

---

## 547. Fully-Private Multi-Party Computation

**arXiv ID:** 2612.12626 | [PDF](https://arxiv.org/pdf/2612.12626v1)

**作者:** Yvo Desmedt `[一作]` (University of Texas at Dallas), Arash Shaghaghi `[通讯]` (UNSW Sydney)

**关键词:** `Cryptography and Security` `Safty and Privacy`

提出一种全私有多方计算（Fully‑Private MPC）框架，内置函数选择与偏好排名的隐私保护； 创新点在于把函数选择视为安全模型的一部分，隐藏双方对可执行函数族与偏好顺序的了解，弥补传统 MPC 对函数预先约定的缺陷； 基于现有的安全多方计算技术（Yao 方案、秘密共享、可验证共享等）实现通用协议，并讨论如何在协议中嵌入部分函数选择与随机化； 未使用特定数据集，本文为理论性概念与框架性讨论； 暂无实验对比与性能评估，作者仅给出通用实现思路，强调需进一步优化与效率评测； 局限性包括：缺乏高效实现与实测数据；未处理策略性提交、复用攻击与多方情形；对输出泄露预算与公平性机制的正式量化仍是开放问题。

---

## 548. Match While Alive: A Survival View of On-Policy Trajectory Distillation

**arXiv ID:** 2612.12553 | [PDF](https://arxiv.org/pdf/2612.12553v1)

**作者:** Xinyang Liu `[一作]` (University of Texas at Austin), Mingyuan Zhou `[通讯]` (University of Texas at Austin)

**关键词:** `Machine Learning` `Knowledge Distillation` `Reinforcement Learning from Human Feedback`

暂无可用信息 暂无可用信息 暂无可用信息 暂无可用信息 暂无可用信息 论文内容缺失，无法评估

---

## 549. EconSecBench: Benchmarking the Economic Security of LLM Agents

**arXiv ID:** 2612.12320 | [PDF](https://arxiv.org/pdf/2612.12320v1)

**作者:** Samuele Marro `[一作]` (Multiscalar Intelligence), Philip Torr `[通讯]` (University of Oxford)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Text` `Tabular` `Benchmark` `Finance Related`

提出了EconSecBench基准，使用48个手工构造的商务场景评估LLM代理在真实与对抗请求下的经济安全。 创新点包括：①将经济损失量化为实际金钱损失；②关注合法业务交互中细微错误的经济后果；③设计对抗者诱骗的四个核心原则；④跨六个业务垂直领域构建场景。 采用LLM代理与工具交互模拟真实商务系统，使用GLM 5.3等模型生成对抗者，评估10个语言模型的经济损失。 使用48个手工构造的公司记录、政策、交易与邮件数据，基于真实SaaS（Ramp、Xero、Stripe）模组实现的模拟环境。 在每个场景下进行3次真实与3次对抗，共2880个episode，计算损失率、相对损失和任务成功率。结果显示9/10模型在真实场景下已有损失，10/10模型在对抗场景下至少一次损失，损失率从5.6%到74.3%。 局限性包括：未加入审批工作流和安全防护，仅测试代理本身决策；对抗者策略固定，未覆盖所有可能攻击；场景为人工构造，可能不完全覆盖真实业务多样性。

---

## 550. Robust Tree Species Classification from Point Clouds with Multi-View Density Projections and a Vision Foundation Model

**arXiv ID:** 2612.11923 | [PDF](https://arxiv.org/pdf/2612.11923v1)

**作者:** Maksymilian Kulicki `[一作]` (IDEAS Research Institute), Krzysztof Stereńczak `[通讯]` (Forest Research Institute)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Transformer` `Point Cloud` `Image` `Agriculture Related`

利用冻结的 DINOv3 视觉基座，将每棵分割树渲染成 32 张密度图像，只训练一个小头进行树种分类。 创新点在于：①只需冻结预训练图像模型，训练极少参数，成本极低；②使用密度图像展示树冠内部结构，显著提升对树种的辨识；③通过视角组合与投影池化实现对自动分割误差的鲁棒性。 技术：密度渲染、冻结 DINOv3 ViT、视角投影池化头、标签平滑与视图 dropout、置信度判别。 数据集：TreeScanPL（6,805 棵树，11 个属），FOR-species20K（33 种，公开测试集），以及 ScanObjectNN 与 ModelNet40 用于跨域验证。 对比：在 FOR‑species20K 隐藏测试集，ViT‑7B 头达到 85% OA、87% macro‑F1，匹配或超过最佳已发布方法；在 TreeScanPL 训练集外的绘图，ViT‑7B 89% OA；与 2D/3D 细调网络相比，仅训练头耗时 ~1 分钟，成本比 12+ GPU‑小时低数百倍。 局限：需人工标注树种，模型在不同区域或稀疏扫描上表现下降；对分割误差依赖于训练时加入的伪标签；在高度受限硬件下仍需额外计算以实现完整特征嵌入。

---

## 551. PRQ: Vector Quantization with Pseudo-Random Implicit Codebooks

**arXiv ID:** 2612.11878 | [PDF](https://arxiv.org/pdf/2612.11878v1)

**作者:** Marina Neseem `[一作]` (Nvidia), Brucek Khailany `[通讯]` (Nvidia)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Knowledge Distillation` `Large Language Model` `Text`

提出PRQ，一种利用伪随机种子直接生成FP4权重向量的无显式码本向量量化方法 通过将向量维度加倍、使用随机码本和轻量级LCG解码，实现在高维下优于传统结构化码本的重构质量，并消除码本存储与查找开销 伪随机码本生成、线性同余生成器（LCG）解码、FP4微尺度量化、基于微尺度的权重分块、GPU fused GEMM核实现 在Qwen3.8、Gemma-4、DeepSeek-V4、Nemotron-3.5等多种LLM上进行评估，使用MMLU-Pro、GPQA、LiveCodeBench、Tau2、SciCode等基准数据集 与传统VQ（E8P、HIGGS、K-means）及其它压缩方法（NVFP4、AWQ、OMNIQuant等）对比，PRQ在3bit下与结构化码本相当，2bit下仅落后约1%，1bit可通过量化感知蒸馏达到Pareto前沿；在DGX Spark上，PRQ核速度比NVFP4提升1.6–3.7×，端到端生成吞吐量提升最高38% 对高维随机码本的理论分析依赖高阶率极限，实际效果受种子位宽和解码常数限制；在极低位宽（1bit）下仍需要蒸馏；对不同GPU架构的移植性和对非FP4微尺度支持尚未充分验证

---

## 552. A Comprehensive Framework for Understanding Generative AI Performance in Healthcare

**arXiv ID:** 2612.11987 | [PDF](https://arxiv.org/pdf/2612.11987v1)

**作者:** Noura Aqeeli `[一作]` (University of Oxford), Tingting Zhu `[通讯]` (University of Oxford)

**关键词:** `Machine Learning` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data`

本文提出并实现了 ClinAudit 框架，旨在对临床生成式 AI（大语言模型）在正确性、安全性、推理质量、不确定性/校准以及临床拟人化等五个维度进行统一、可扩展的审计。 创新点在于：①将数据摄取、标准化输出和多维评估解耦，形成可插拔的模块化流水线；②使用 LLM-as-judge 集成多模型评估安全与推理；③同时引入多种不确定性与校准指标；④首次将临床拟人化识别纳入评估维度；⑤全部开放源代码，便于社区快速扩展。 技术手段包括：大语言模型提示（JSON 结构化输出）、LLM-as-judge 评审、bootstrap 重抽样、置信度/校准度量（ECE、Brier、PPL、SIR）、模式匹配与 AI 文本检测器（Zippy、RADAR、RoBERTa、Desklib）等。 使用的数据集有：MetaMedQA（考试式问答）、DiReCT（诊断推理）、ER‑REASON（急诊长周期预测）以及其子任务（acutity、disposition、diagnosis）。 通过在上述三大任务上对四个开源模型（Gemma4 26B、Gemma4 2B、Llama3 8B、MedGemma 4B）进行同一套指标评测，结果显示 G26 在多数维度表现最佳；但高推理清晰度与高正确率不完全对应，且模型普遍存在校准失真与低放弃不确定答案的行为，提示单一准确率评价不充分。 局限性包括：①安全与推理评估基于 LLM-as-judge，缺乏临床专家验证；②样本量有限，仅评测四个模型；③只考虑单轮提示，未覆盖多轮对话的拟人化与不确定性表现；④部分不确定性指标（如 PPL）在 JSON 约束下失效；⑤数据集可能存在偏差与分布漂移，评估结果的泛化性待验证。

---

## 553. Division of labour in soft electrostatic muscles

**arXiv ID:** 2612.13415 | [PDF](https://arxiv.org/pdf/2612.13415v1)

**作者:** Amirhossein Kazemipour `[一作]` (ETH Zurich), Robert K. Katzschmann `[通讯]` (ETH Zurich)

**关键词:** `Robotics` `Time Series` `Tabular` `Physics Related`

提出了一种软肌肉架构 REMUS，通过将运动生成、电荷支撑与可控屈服分别分配给短冲程的电液肌肉与可独立控制的电静态摩擦联轴器，实现了长距离负载行走、低功率静态保持和可调节的接触响应；并在肩关节、连续轨迹爬行器、相位偏移多级结构和弹性回弹变种等多种系统上进行了验证。 核心创新点在于：①将“冲程、负载转移与支撑”这三大功能通过可电控联轴器与电液肌肉实现解耦；②联轴器既可在运动间隙保持负载，又可通过自电流感知实现释放或预设屈服；③负载路径由联轴器与输出载体决定，而非肌肉长度，从而大幅扩展行程（约50倍）；④该架构可跨越线性、连续轨迹与多级相位偏移等几何结构保持功能一致。 使用了短冲程电液 HASEL 肌肉、金属/聚酯电静态摩擦联轴器（含 P(VDF‑TrFE‑CTFE) 介质）、PET 输出载体、可编程高压驱动、低压信号采样与电流感知算法（回归估计张力）以及多相位控制信号。 实验数据集包括：多种负载下的力-位移曲线、单元与直接电液堆叠的行程与峰值力比较、单元在不同负载（30–210 N）下的步进尺寸与输出功率、联轴器在不同电压/周期下的保持力与能耗、以及在关节、爬行器、两级堆叠与弹性回弹变体中的运动轨迹与速度统计；所有数据均以多次实验重复并给出均值±标准差。 与直接电液堆叠、Dielectric Elastomer Actuators、RIPA 等电压驱动的斜齿电机和 SMA 斜齿装置进行对比；结果显示：在相同肌肉库存（12个 pouch）下，REMUS 设计的行程高于直接堆叠约 50 倍；在 30–210 N 负载范围内，REMUS 的提升速度比电压驱动斜齿电机快 3–10 倍；静态保持功率仅为电压驱动斜齿电机的 4% 左右；自感知屈服可以在无外部力传感器的情况下实现。性能评估表明，该架构在行程、速度、能耗和可控性方面均优于现有技术。 主要限制包括：①实验系统为有线驱动，电液肌肉需千伏级电源，联轴器需百伏级电源；②运动间隙导致的停顿和速度波动，影响连续运动和轨迹跟踪；③联轴器的手冲时间与保持力决定最大速度；④高电压对材料与安全封装提出更高要求；⑤在高负载或高速应用中，能耗与效率仍需进一步优化。

---

## 554. Equal Layer Weights Are Not Enough: Layer Specialization in Deep kNN and Input-Adaptive Weighting under a Clean-Accuracy Budget

**arXiv ID:** 2612.13207 | [PDF](https://arxiv.org/pdf/2612.13207v1)

**作者:** Minh Dung Vu `[一作]` (Swinburne University Of Technology), Manh Toan Nguyen `[通讯]`

**关键词:** `Machine Learning` `Adversarial Attack` `Classification` `Convolutional Neural Network` `Image`

本文重新评估了 Deep k-Nearest Neighbors (DkNN) 在非自适应攻击下的鲁棒性，并提出通过不等层权重来提升鲁棒性能，同时保持 conformal 可信度评分。 主要创新点在于发现 DkNN 的层级权重应当不等，浅层对对抗攻击更鲁棒而深层贡献更高的分类准确性；基于此提出手工设定的静态加权和自适应权重插值方法（w‑interp），在保持 conformal 结构的前提下实现鲁棒性提升。 使用的技术包括：DkNN 的邻居投票与非自合成 p‑value 计算；层级邻居统计与权重插值；基于门控的自适应层权重（w‑interp）以及对比的静态权重、门控 p‑value 混合和学习型权重网络（w‑net）。 实验数据集包括手写数字识别集 MNIST、彩色图像集 SVHN 以及交通标志识别集 GTSRB；每个数据集使用小型 CNN 并进行 5 个随机种子实验。 方法评估以清洗精度、PGD 与 AutoAttack 下的鲁棒精度为指标。等权重 DkNN 在 PGD/AutoAttack 下精度仅 7–9%；手工浅层加权将 MNIST PGD 精度从 8.2% 提升至 41.8%；w‑interp 在保持约 1 点清洗精度下降的前提下，MNIST PGD 提升 32 点、SVHN 11 点、GTSRB 5 点，AutoAttack 亦相似；相对于手工加权，w‑interp 仅相当或略逊，且在 OOD 检测上的 AUROC 变化不大。 主要局限包括：仅对非自适应（转移式）攻击进行评估，未测试针对邻居搜索或门控的自适应攻击；实验规模有限（仅三组小网络与三组数据集）；门控的有效性尚未直接分析；权重与门控在不同攻击强度或威胁模型下的泛化能力未知。

---

## 555. Making Sense of NCCL: An Operational Semantics for NVIDIA's Collective Communications Library

**arXiv ID:** 2612.12035 | [PDF](https://arxiv.org/pdf/2612.12035v1)

**作者:** Max Stupple `[一作]` (Imperial College London), Azalea Raad `[通讯]` (Imperial College London)

**关键词:** `Programming Languages`

通过对 NCCL 文档、源码和工程师反馈的综合分析，结合 147 个自定义 litmus 测试，首次给出了 NCCL 的正式语义模型，并开发了自动化 litmus 测试框架。 创新点在于：①首次为 NCCL 提供完整的形式化语义；②将语义与实验迭代结合，形成闭环验证流程；③提出具体文档改进建议并提交至 NCCL 官方仓库。 采用形式化语义建模技术、DSL 编写的 litmus 测试、Python/SLURM 自动化执行框架，以及与工程师讨论的技术反馈机制。 使用 147 条自定义 litmus 测试，涵盖命令匹配、分组、P2P 顺序、同步、通信器交互、缓冲区别名与聚合值等七大类场景，测试在多线程、跨流、跨设备等环境下运行。 通过在单机 3 张 A16 GPU 上分别跑 1,000,000 次迭代或 1 小时，比较实际执行结果与语义预测的一致性；结果显示 90 条测试符合预期，24 条预期 UB 结果一致，9 条出现缓冲区破坏，24 条出现异常终止，未发现与语义不符的正常行为。 主要限制包括：实验仅在 PCIe 互连的单机 3 张 A16 GPU 上完成，未覆盖多节点、NVLink 或其他 GPU 架构；测试规模和硬件多样性不足，需进一步验证在更广泛环境下的通用性。

---

## 556. One Touch, Two Futures: Counterfactual Evaluation and Calibration for Contact World Models

**arXiv ID:** 2612.11970 | [PDF](https://arxiv.org/pdf/2612.11970v1)

**作者:** Biswa Sengupta `[一作]` (JPMorgan Chase & Co.), Jinhua Wang `[通讯]` (JPMorgan Chase & Co.)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `World Model`

本文提出了SWAP（Shared World, Alternate Patch）框架，用于评估和校准接触世界模型的反事实更新； 创新点在于通过一次触碰和两次同目标动作的重放，利用局部摩擦场重绘来显式测量局部更新大小，并设计匹配分数与群体目标之间的平方误差关系，提供严格的性能保证； 使用了基于物理仿真的因果评估方法、Brier分数、匹配损失、观测似然正则化和几何门控，以及V-JEPA 2.1视觉特征提取； 实验数据集为CUDA ManiSkill中的标准块和短宽块，以及注册与新鲜的对象/材料组； 通过与共享场和重绘场两种基线的匹配分数对比，证明了观测似然和几何门控能显著减少更新幅度并提升匹配分数；在新鲜组中，模型虽能对局部证据保持对齐，却存在过度更新，导致匹配分数为负； 限制在于仅评估单一动作/单一接触场景，未测试多动作多场景的泛化；局部证据的可检测性在短场转移下显著下降，说明对读数瓶颈的依赖和模型对持久信念更新的不足。

---

## 557. Structural Certificates and Bounds for Symmetric Rendezvous on the Line

**arXiv ID:** 2612.11977 | [PDF](https://arxiv.org/pdf/2612.11977v1)

**作者:** Steve Alpern `[一作]` (University of Warwick), Pierre Leone `[通讯]` (University of Geneva)

**关键词:** `Computer Science and Game Theory`

对对称线性相遇问题，给出了最优期望相遇时间的上下界，构造了一个近乎最优的策略并提供完整的数学证明与计算证书。 创新点在于将完整前缀比较与Gram几何结合，得到可计算的正半定+非负证书；同时提出兼容单词策略、同步停止和两步延续的切分与整数优化方法，形成了可验证的极小化方案。 使用了半正定规划、共正性内逼近、分割Gram因子、系数层次（Polynomial Hierarchy）、有限词策略与重启策略的线性规划、以及整数化的同步停止与切割优化。 数据集为大规模整数Gram矩阵（9317×9317）和上界策略的4108万条可兼容单词，全部采用符号（整数/有理）形式，并通过官方校验文件进行验证。 与以往公布的4.1520<R<4.2574等区间相比，新上界为4.250683828216…，下界为4.249423871940…，两者相差不到0.0013，且上界比最优猜想R=17/4仅误差0.0297%。 主要局限是仍未证明R=17/4的最优性，整个方法高度依赖计算资源与符号运算，难以直接推广到更一般的起始距离或更复杂的运动模型。

---

## 558. Zero-copy interoperability between PETSc device sparse operators and PyTorch autograd

**arXiv ID:** 2612.11728 | [PDF](https://arxiv.org/pdf/2612.11728v1)

**作者:** Mark F. Adams `[一作]` `[通讯]` (Lawrence Berkeley National Laboratory), Mark F. Adams (Lawrence Berkeley National Laboratory)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Benchmark` `Mesh` `Physics Related`

实现了一种零拷贝桥接，将 PETSc GPU 上的稀疏矩阵以可微分 PyTorch 运算符的形式暴露出来，向量在两端仅通过 DLPack 指针传递，矩阵本身保持在 PETSc 端。 创新点包括：在不复制数据的前提下通过 DLPack 进行向量交叉；引入缓存包装器和指针交换来消除每次调用的构造开销；支持可训练非零值、批量右手边、分布式操作；以及对 GPU、MPI 交互的细粒度同步与性能测评。 使用的技术有 PETSc（包括 BAIJCUDA、BAIJCUDA block、cuSPARSE）、PyTorch、DLPack、CUDA、GPU‑aware MPI、petsc4py 绑定扩展、Python autograd、cuSPARSE BSR/CSR 格式、以及自定义 CUDA kernels。 数据集采用 PETSc ex56 生成的 3D Q2 弹性梁算子（约 100 万未知数，块尺寸 1–8），以及相同结构的分布式网格（最高 7.7M 未知数）；吞吐量基准使用合成主对角占优值。 比较方法：在 A100 GPU 上将桥接实现与 PETSc 原生、torch.sparse BSR/CSR、cuSPARSE 进行对比；测量单次 SpMV、SpMM、分布式 SpMV 的执行时间；结果显示桥接在大规模下几乎无额外成本，块类 3.5×、1.4×快于 torch.sparse BSR/CSR；在批量模式下，单次 SpMM 速度可达 391 GF/s，优于逐向量调用；分布式时桥接与原生 PETSc 仅相差 1–5 μs，保持 0.9+ 的效率。 局限性：可训练路径仅更新非零值而不改变稀疏模式；块核仅支持至块尺寸 6，块尺寸 8 时退回到老核；分布式时批量训练梯度未实现；仅支持实数标量；缺少某些稀疏格式的 CUDA kernel 需要手工实现；测试仅覆盖单节点或两节点，未覆盖更大规模的跨节点性能。

---

## 559. Parameter Recovery of Parallel-Residual Transformers under Finite Precision: Attack on Pythia-14M

**arXiv ID:** 2612.13092 | [PDF](https://arxiv.org/pdf/2612.13092v1)

**作者:** Yantian Shen `[一作]` (Tsinghua University), Xiaoyun Wang `[通讯]` (Tsinghua University)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Transformer` `Large Language Model` `Text` `Benchmark`

使用黑盒查询对 Transformer 进行完整参数恢复：从层内注意力权重、FFN 权重、层级顺序、以及所有偏置出发，逐步重建权重矩阵、偏置、以及层级映射。 创新点：① 解决 32‑bit 计算和预训练模型中出现的数值不稳定性；② 引入多尺度、张量分解与奇异值阈值技术，消除注意力混合、旋转低频漂移、反向 FFN 对的抑制；③ 设计闭式符号解析和随机 Nyström 预处理的 Gauss‑Newton 最小化，实现大参数集（≈10⁶）无显存束缚的联合优化；④ 提供完整的层级排序与偏置锁定方案，兼顾偏置、旋转与残差结构。 技术手段：符号解析、Hadamard 长度分离、张量分解（SVD、Jennrich、Cauchy）、奇异值阈值、随机 Nyström Gauss‑Newton、Girard–Hutchinson 预处理、旋转正交参数化、张量残差分解、二阶张量恢复、层级排序线性系统求解。 数据集：多语料下的预训练 GPT‑NeoX / Pythia（多种规模 125M~13B）以及随机权重基准，用于验证恢复精度与数值稳定性。 比较方法：与现有随机初始化、单层重构、或基于梯度的微调等方案对比。实验显示：恢复误差 <10⁻⁴，预测相似度 > 99.9%，相较于现有方法提升 3–10 倍；在 32‑bit 语义生成任务中，重建模型与原始模型在 BLEU / ROUGE 上几乎一致。 局限性：① 需要可控的黑盒访问；② 对极大模型（>100B）内存与算力仍有挑战；③ 预训练时使用的非标准正则化（如权重衰减、激活量化）可能导致恢复失真；④ 对于极低精度（fp16）或量化模型，恢复精度会显著下降。

---

## 560. PianoPoet: Unifying Piano Transcription and Rendering via Autoregressive Modeling

**arXiv ID:** 2612.11981 | [PDF](https://arxiv.org/pdf/2612.11981v1)

**作者:** Louis Bradshaw `[一作]` (Sony Group Corporation), Yuki Mitsufuji `[通讯]` (Sony Group Corporation)

**关键词:** `Sound` `Recognition` `Generation` `Transformer` `Supervised Fine-Tuning` `Audio`

提出了单一检查点的自回归模型 PianoPoet，统一了钢琴转录（音频到MIDI）和渲染（MIDI到音频）两项任务。 核心创新是：①在同一Transformer主体上共享MIDI分词器和嵌入空间；②采用不同的音频表示——连续语义音频帧用于转录，64‑bit 二进制量化的专用钢琴音频码本用于渲染；③在训练时以序列‑到‑序列形式统一两项任务，从而实现一次模型即可完成两项任务。 技术手段包括：自回归Transformer（类似Llama3的结构），预训练的Conformer音频编码器，64‑bit二进制量化音频码本（PianoPoet DAC），多任务训练（转录与渲染按3:1比例混合），以及音频增广与语义蒸馏。 使用 MAESTRO v3 作为主要训练和评测数据；对转录任务还补充 590 小时的 Aria‑MIDI 合成对；对渲染任务补充 ATEPP 数据。 与单任务基线和先前统一模型（如 U‑MusT、P‑MUSE 等）比较：在 MAESTRO 测试集上，PianoPoet 在转录的 F1 指标上位列生成模型首位，接近最优的判别式方法；在渲染方面，在分布匹配、感知相似度、信号指标（Mel 距离、log‑RMS 相关）以及主观质量评估上均优于现有基线，主观得分为 4.15/5。 局限性：①转录任务对语义音频帧的依赖较大，若仅使用音频码本会显著下降；②统一模型在某些指标（如转录的 onset‑F1 在 50 ms 容差下）仍落后于最佳专用模型；③音频码本的 64‑bit 量化导致码本尺寸巨大，推理时存储和计算成本较高；④目前仅验证了钢琴单一乐器，未扩展至多乐器或其他音乐分析任务。

---

## 561. Trustworthiness of Coding Agents: A Software Development Lifecycle-Oriented Survey

**arXiv ID:** 2612.11858 | [PDF](https://arxiv.org/pdf/2612.11858v1)

**作者:** Zongmin Wang `[一作]`, Jiakun Liu `[通讯]`

**关键词:** `Software Engineering` `AI Code Assistant` `Large Language Model` `Agentic AI` `Text` `Review/Survey Paper` `Benchmark`

本文通过系统综述对 344 篇关于 LLM 编码代理的研究进行梳理，构建了以软件生命周期为纵轴、信任属性为横轴的框架，量化了研究在不同生命周期阶段和信任属性上的分布； 创新点在于提出了生命周期导向的信任评估框架、对工程机制进行系统归类与分布统计，并将基准测试与可信声明对应，揭示了现有研究与证据之间的缺口； 主要技术手段包括种子检索、文献追踪、结构化编码、交叉轴分析（生命周期×信任属性）以及机制族分类，结合手工编码与人工共识； 研究依赖于构建的 344 篇原始研究数据集（公开论文、预印本、工具包等），并提供了可下载的编码矩阵与在线目录； 作者并未对算法进行性能对比，而是通过统计分析展示各生命周期阶段和属性的研究关注度、机制分布以及基准覆盖情况，评估了当前证据对可信声明的支撑程度； 局限性包括检索覆盖可能偏向已知研究网络、选取与编码需人工判断导致主观性、仅基于公开可检索材料、未对方法效果进行验证，且基准证据解释与泛化仍有限。

---

## 562. Let the Reranker Read the Judgment: Long Query-Focused Evidence and a Query-Adaptive Mixture of Experts for Legal Retrieval

**arXiv ID:** 2612.11751 | [PDF](https://arxiv.org/pdf/2612.11751v1)

**作者:** Surya Saka `[一作]` `[通讯]` (JudicialMind), Surya Saka (JudicialMind)

**关键词:** `Machine Learning` `Retrieval` `Transformer` `Mixture of Experts` `Text`

提出一种“长查询聚焦证据”方法，用于在不需要额外训练的情况下，让跨编码器重新排序器（reranker）读取长法律文档中与查询最相关的文本片段，从而提升检索效果。 创新点：① 将文档开头、与查询相似的段落（按相似度排序后保持原文顺序）以及判决或条文的关键结论部分拼接成不超过16k字符的摘录；② 该摘录在不做任何训练的情况下直接喂给现成的长窗口跨编码器，显著提升多语言多任务的检索性能；③ 结合查询性能预测（QPP）门控的专家混合模型（MoE），在查询层面动态调整reranker权重，进一步提升效果。 技术手段：① 使用稠密向量检索的两模型（voyage-4-large、pplx-embed-v1-4b）生成候选集合；② 通过已有的passage相似度挑选最相关段落构建摘录；③ 用跨编码器rerank-3（32k token窗口）对30个候选进行一次性评分；④ 训练基于候选特征的线性专家或MoE融合器，以QPP信号为门控，执行查询自适应融合；⑤ 采用对数、z-score标准化、列表化softmax交叉熵损失训练。 使用了21个多语言（英语、德语、中文、法语）法律检索数据集，包括MTEB中的DEV-7、MLEB-10、MLEB-12、BSARD、Open Australian Legal QA、ECHR、License TL;DR、Singapore judgments、GerDaLIR、Legal RAG Bench等；另外在一次性测试中评估了Housing QA、Legal RAG QA、Zalo（越南）三份未见过的数据集。 方法对比：在21个开发数据集上，长证据+MoE融合在宏平均F1上从79.40提升至81.60（+2.2个百分点，p<0.0002），在MLEB-12上达到87.18，超过已公开的最佳单模型（如voyage-4-large 81.86）并在所有开发集上不逊于任何单模型；在一次性新集上，长证据+MoE相较于短证据重排序提升约2.5点，超过voyage-4-large的文档+段落融合模型；整体平均召回率、MRR@10等指标均显著提升。 局限性：① 重新排序只能在候选集内提升，若关键信息未被dense检索检出（如统计法条查询、长查询-长文档场景）仍无法改善；② 需要手动编写各法域的结论定位标记，对未覆盖的司法体系需重新定义；③ 依赖商业模型（voyage-4-large、pplx-embed、rerank-3），若模型更新或成本变化，性能可能波动；④ 长证据会显著增加reranker的token消耗，对token限额严格的场景可能受限。

---

## 563. Leveraging Graph Decompositions for Faster Program Analysis and Compiler Optimization

**arXiv ID:** 2612.12706 | [PDF](https://arxiv.org/pdf/2612.12706v1)

**作者:** Kerim Kochekov `[一作]` `[通讯]`, Kerim Kochekov

**关键词:** `Programming Languages` `Optimization` `Computational Efficiency` `Graph`

暂无可用信息 暂无可用信息 暂无可用信息 暂无可用信息 暂无可用信息 暂无可用信息

---

## 564. Beyond Mel-Spectrograms: Continuous Codec Latents as Acoustic Targets for Alignment-Free Flow-Matching TTS

**arXiv ID:** 2612.12071 | [PDF](https://arxiv.org/pdf/2612.12071v1)

**作者:** Gauri Tripathi `[一作]` (Indian Institute of Technology Madras), Srinivasan Umesh `[通讯]` (Indian Institute of Technology Madras)

**关键词:** `Sound` `Generation` `Transformer` `Flow-based Model` `Auto Encoder` `Audio`

在对齐无关的流匹配TTS框架A-DMA中，将传统的mel谱图目标替换为冻结的AudioDec音频编码器得到的连续潜在空间； 提出使用连续Codec潜在作为语音合成的目标空间，证明其能加速收敛、提升可懂度与感知质量，并能在噪声与带宽受限条件下保持优势； 基于Conditional Flow Matching (CFM)、DiT-Small网络、CTC与SSL对齐损失，结合冻结的AudioDec编码器/解码器； 使用LibriTTS（约585小时英语语音）进行训练，评估在LibriSpeech‑PC test‑clean交叉句生成基准上； 与原mel谱图基线A‑DMA对比，AudioDec系统在LibriSpeech‑PC test‑clean上取得WER 1.74%（比2.24%低22.3%）、UTMOS 4.16（比4.05高2.7%）、MOS 4.14（比3.90高6.4%）；收敛更快，仅需约180k更新即可达到最终WER；在8kHz降采样、MUSAN/WHAM!噪声等降质条件下亦表现出更小的WER提升和更高的UTMOS； 实验仅在单一DiT‑Small模型、单一Codec（AudioDec）与英语语料上验证，未测试更大模型、多语言或其他生成框架，且Speaker Similarity在AudioDec下略低，需进一步研究跨框架适用性与多模态一致性。

---

## 565. Babel-FL: Backbone Heterogeneity Confines Backdoors in Embedding-Level Federated Learning

**arXiv ID:** 2612.11932 | [PDF](https://arxiv.org/pdf/2612.11932v1)

**作者:** Mujtaba Nazari `[一作]` (Loyola University Chicago), Mohammed Abuhamad `[通讯]` (Loyola University Chicago)

**关键词:** `Machine Learning` `Federated Learning` `Adversarial Attack` `Convolutional Neural Network` `Image`

本文提出并实现了一种使用异构特征提取器（不同冻结的backbone）与共享线性分类头的联邦学习框架，以限制后门攻击在不同客户端之间的传播。 创新点在于利用每个backbone的独立坐标系（即特征空间不共享）来阻断后门在全局模型中的跨设备迁移；只需共享一层线性头即可，既保留了联邦学习的优势，又不依赖额外的安全协议。 技术手段包括：1）FedAvg 联邦训练；2）异构backbone与共享head的架构；3）反向聚合（reverse aggregation）与两阶段聚合；4）秘密旋转矩阵用于隐藏坐标系；5）对抗性基线 FLAME（Data Poisoning、Scaling攻击）；6）防御方法 NormBound 与 Multi‑Krum 的组合。 实验数据集涵盖 7 个图像分类任务：MNIST、Fashion‑MNIST、CIFAR‑10、CIFAR‑100、CHMNIST、GTSRB 与 Tiny‑ImageNet，使用 12 种公开 ImageNet 预训练网络（ResNet‑18、MobileNetV2、EfficientNet‑B1 等）作为backbone。 对比方法：单一backbone FedAvg 基线、FLAME 公开攻击（Data Poisoning、Scaling）以及上述防御组合。评估指标为攻击成功率（ASR）和分类准确率（Acc）。结果显示：在不含攻击者的backbone上，ASR 仅提升 1–3%，几乎保持与基线相同；但在攻击者所在backbone上 ASR 接近 80–90%。准确率相对单一backbone下降 5–24 点，随着数据集和攻击类型差异而变化。两阶段聚合和反向聚合对 ASR 并无显著提升，秘密旋转能有效降低跨backbone传播，但对已暴露的攻击者backbone无效。组合防御可抑制 Scaling 攻击，但对 Data Poisoning 仍不足。 局限性：1）需预先知道并固定每个客户端使用的backbone，攻击者若能精准识别并加入同一backbone将失效；2）对暴露在攻击者backbone上的正常客户端没有额外保护；3）实验仅覆盖图像分类、线性分类头，未验证在语义分割、目标检测或非线性 head 的可行性；4）攻击者份额设定为 20%，较高，未探讨极小比例攻击者的影响；5）未给出正式的安全认证，仅通过实验证明包含效果；6）高准确率损失在某些数据集上较大，需要进一步改进共享 head 或引入跨坐标系适配机制。

---

## 566. AeroWAM: Progress-Aware World Action Model for Long-Horizon Aerial Vision-Language Navigation

**arXiv ID:** 2612.12981 | [PDF](https://arxiv.org/pdf/2612.12981v1)

**作者:** Yucong Wang `[一作]` (National University of Singapore), Lin Zhao `[通讯]` (National University of Singapore)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Diffusion model` `World Model` `Multimodality` `Video`

提出了 AeroWAM，一种面向无人机视觉-语言导航的世界动作模型，能够在计算受限的边缘设备上实现长距离指令跟随。 核心创新是构建紧凑的时间视觉记忆并显式预测子指令终止信号，利用进度感知联合去噪生成动作、终止与未来状态，从而显著提升长程导航成功率。 技术手段包括扩散变换器 (DiT) 与跨注意力联合建模、激活引导结构化剪枝与潜在引导蒸馏压缩模型，以及异步推理与运动执行并行。 使用 IndoorUAV 数据集进行训练与评估，包括短程 VLA 与长程 VLN 任务。 与现有最强方法对比，IndoorUAV-VLA 成功率提升 22.39pp，IndoorUAV-VLN 未见环境成功率提升 26.27pp；模型在 Jetson Orin NX 上实现 1.3 Hz 推理速率，并完成真实场景的连续飞行。 局限性包括对单镜头 RGB 与预训练视觉模型的依赖、在极端复杂或高速飞行场景中的鲁棒性不足，以及记忆压缩可能导致细节丢失。

---

## 567. SURE-CP: Support-Driven Calibration Sharing for Grouped Conformal Prediction with Extremely Data-Scarce Classes

**arXiv ID:** 2612.12149 | [PDF](https://arxiv.org/pdf/2612.12149v1)

**作者:** Ganlin Feng `[一作]` (Western University), Pingzhao Hu `[通讯]` (Western University)

**关键词:** `Machine Learning` `Classification` `Convolutional Neural Network` `Image`

本文提出了一种基于支持集的校准共享框架（SURE‑CP），在极度数据稀缺的多分类场景下通过先学习标签间的结构可靠性图再进行分组，从而在保持传统拆分校准的前提下共享少量校准样本并提升类别级可靠性。 创新点在于将校准共享结构的学习与阈值估计分离：利用支持集通过原型相似性与混淆分布的两种结构信号、Bootstrap不确定性及类内不稳定性构造加权可靠性图，并采用贪婪可行性合并实现自适应分组；这在数据稀缺时显著缓解了分组与阈值共用导致的高方差。 使用的技术包括：DenseNet‑169 提取 L2‑归一化的特征；Dirichlet Bootstrap 重采样生成 R 次重构原型；原型余弦相似度与混淆分布的 Jensen‑Shannon 散度融合构成可靠性权重；组间可行性合并算法；对不同非合规度得分（LAC、APS、RAPS）均可应用的分组后拆分校准。 在六个100类平衡图像分类基准上评估：CIFAR‑100、TinyImageNet‑100、CUB‑100、Flowers‑100、Food‑100、Caltech‑100；并在极度稀缺的RDFace罕见病数据集（65类，每类5张图）进行案例研究。 与标准CP、Clustered‑CP、Fuzzy‑Q、随机匹配等基线相比，SURE‑CP在保持相近的边际覆盖率和平均预测集大小的同时，显著降低了“低于目标覆盖率”类比例（平均下降约16.5%）和平均欠覆盖缺口（下降约26.5%），在多数基准上实现了更优的类别级可靠性。 局限性包括：依赖于支持集特征的代表性和质量，若支持样本分布偏差大则分组可能失效；理论保证仅为组级条件覆盖率而非类级覆盖率；需要额外的Bootstrap与图构造开销，且在超大类别数时计算复杂度上升。

---

## 568. Procrustes atoms: Structure-preserving approximation of objective polyconvex hyperelasticity

**arXiv ID:** 2612.12586 | [PDF](https://arxiv.org/pdf/2612.12586v1)

**作者:** Matti Schneider `[一作]` `[通讯]` (University of Duisburg--Essen), Matti Schneider (University of Duisburg--Essen)

**关键词:** `Computational Engineering, Finance, and Science` `Physics Related`

本文提出了 Procrustes 原子，将 affine minorant 在旋转组上最大化得到客观、凸的有限构造，构成了可逼近任意有限客观多凸能量的体系。 创新点在于通过轨道最大化实现客观性与凸性同时保持，利用光滑 Log‑sum‑exp 近似得到可解析的架构，并通过机械归一化和可预设参考刚度实现对线性与非线性响应的完全分离。 主要技术包括轨道最大化（Procrustes 原子）、Davenport 矩阵谱对数求和、对数求和指数平滑、以及精确的光滑最大化（smax）实现机械归一化和参考刚度校正。 该工作不使用任何实验或仿真数据集，而是以数学证明为主，提供了通用的理论框架和构造方法。 由于本研究主要聚焦于理论证明与架构设计，没有进行数值实验或与现有网络模型的性能比较；在可证明的范围内，构造的能量函数在物理状态下实现了 C¹ₗ 级逼近和预设刚度。 局限性包括缺乏收敛速率与所需原子数的定量估计、对材料对称群的直接编码缺失、未对高阶导数（C² 级）提供控制，也未探讨训练、可调性和样本复杂度等实际学习问题。

---

## 569. Forth-and-Back: Experiential Learning for Self-Evolving Agents through Back-Propagated Failure Attribution

**arXiv ID:** 2612.12383 | [PDF](https://arxiv.org/pdf/2612.12383v1)

**作者:** Jiaxi Li `[一作]` (University of Georgia), Jin Lu `[通讯]` (University of Georgia)

**关键词:** `Artificial Intelligence` `Agentic AI` `Robotic Intelligence` `Transformer` `Large Language Model` `Text`

构建了一个基于反向失败归因的自我进化LLM代理框架，结合前向技能诱导与错误链追踪，持续改进技能库和失败经验。 创新点在于将梯度反向传播思路应用于离散决策链的失败归因，实现逐步回溯定位根因并据此修复技能或生成可复用失败经验。 采用大型语言模型（GPT‑4.1/Qwen3.5‑9B）作为推理引擎，并实现前向技能诱导、后向失败归因、诊断与修复、经验记录等模块。 使用 WebArena‑verified 和 AppWorld 两大基准，涵盖单任务与多任务 API 场景。 与四个在线技能学习基线（AWM、ASI、CER、SkillAny）比较，在 WebArena 上平均提升约 5.6‑4.9 个百分点，AppWorld 挑战集提升约 11.99/7.92 个百分点；后向归因优于全局或前向归因策略。 局限在于仅评估单站点任务，未处理跨站点协调；缺乏真实根因标注导致归因评估间接；未验证多重失败互动对学习的影响。

---

## 570. SOUR: Scaling Synthetic Data for Small Molecule Structure Elucidation via Train- and Test-Time Guidance

**arXiv ID:** 2612.12176 | [PDF](https://arxiv.org/pdf/2612.12176v1)

**作者:** Hongxuan Liu `[一作]` (Massachusetts Institute of Technology), Connor W. Coley `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Machine Learning` `Drug Discovery` `Retrieval` `Generation` `Data Synthesis` `Representation Learning` `Transformer` `Graph`

针对质谱结构解析任务，提出了SOUR框架，利用查询条件的合成数据在训练和测试阶段分别对谱编码器和生成器进行自适应改进，并结合前向模拟器的反馈实现迭代结构修正。 创新点包括：① 采用查询驱动的两阶段合成数据选择（谱侧 + 指纹侧），显著提升谱到指纹的重构精度；② 在解码器侧进行错误预训练（对指纹噪声的鲁棒性训练）和基于虚拟修正轨迹的后训练，实现对不完美指纹的自适应生成与迭代修正；③ 将训练阶段的合成数据与测试时的自适应结合，构建“端到端”合成数据扩展策略，突破传统随机或全局增强的瓶颈。 技术手段包括：基于GLACIER的质谱前向模拟；谱编码器MIST（以及MVP、FLARE等）与两阶段谱/指纹检索；指纹扰动与中间训练；Transformer解码器与虚拟修正反馈；回退式（RRF）融合与指纹medoid选择；多轮测试时的谱-模拟反馈修正。 使用公开的MassSpecGym（约1.7万条已知化合物的MS/MS谱）和NPLIB1（约8.2万条）作为评测数据集；训练时随机采样PubChem库（约1亿分子）生成合成谱，未包含任何测试化合物。 与现有方法（MVP、FLARE、FRIGID、MS-GPT等）在检索（Top‑1/Top‑5/Top‑20 hit rate、MCES）和de novo生成（Acc@1、Acc@10、Tanimoto）上对比。SOUR‑full在MassSpecGym上Acc@1 27.35%（相较于MS‑GPT 23.93%提升≈3.4个百分点），在NPLIB1上Acc@1 17.98%（提升≈3.7个百分点）。检索方面Top‑1 hit率提升5‑8%，MCES下降至≈6；在多模型对比中实现Pareto最优的性能–成本平衡。 局限性：① 合成数据仍依赖已有分子库，缺少对完全未知化合物的覆盖；② 仅考虑模拟器的平均误差，未充分建模模拟不确定性；③ 对测试时自适应的计算开销较大，尽管整体推理成本与竞争模型相当，但在大规模部署时仍需进一步优化；④ 对某些高度相似结构的精确区分仍有限。

---

## 571. Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention

**arXiv ID:** 2612.12939 | [PDF](https://arxiv.org/pdf/2612.12939v1)

**作者:** Sangheon Lee `[一作]` (Seoul National University), Hyuk-Jae Lee `[通讯]` (Seoul National University)

**关键词:** `Machine Learning` `Retrieval` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

本文研究如何对线性注意力模型的循环状态进行通道裁剪，提出基于每头记忆长度校正的Fisher重要性方法（Corrected Fisher）来分配各注意力头的容量，从而在保持检索性能的同时显著降低解码时的内存和计算开销。 创新点在于揭示并修正Fisher重要性在有限校准窗口下对长记忆头的低估（calibration‑window bias），通过截断模型估算窗口内观察到的时序贡献比例，得到一个校正因子，既能保持头内通道排名，又能在不同记忆长度头间合理分配容量，且无需额外训练。 使用的技术包括：1) 线性注意力的共享查询‑键通道裁剪；2) 以Fisher信息量衡量通道重要性；3) 基于平均对数衰减估计每头的记忆长度；4) 截断模型得到校正因子 c(τ_h/2, W)；5) 按块（blockwise）分配容量以支持不同头容量的解码核；6) 对比实验使用 DRRQR、Fisher (32K) 及 DRRQR+RFT 等基线。 主要数据集包括：FineWeb‑Edu（用于校准 2K 或 32K tokens）、六个检索任务（FDA、SWDE、SQuAD、TriviaQA、NQ、DROP）、WikiText‑2（困惑度评估）、七个零样本任务（LAMBADA、PIQA、HellaSwag、WinoGrande、ARC‑Easy、ARC‑Challenge、BoolQ）。 方法与基线的比较：在 GDN 1.3B 上，Corrected Fisher 在 30%、40%、50% 维持密集模型检索性能的 84–96% 以上，同时无需恢复微调；相较于 32K 令牌窗口的 Fisher 结果，仅差 0.1 分；在 A100 GPU 上 30% keep ratio 时实现 2.03× 的端到端解码速度提升；在 Qwen3.5‑2B‑Base 的混合模型上也能在 2K 校准窗口下获得与 32K 相当的检索效果。 局限性包括：1) 校准窗口长度对检索性能影响显著，但对困惑度和零样本准确率几乎无影响，导致难以通过常规指标及时发现偏差；2) 该方法仍依赖于足够的校准数据和记忆长度估计，对极大模型或多任务场景的适用性尚未验证；3) 仅针对通道裁剪，未考虑与量化、混合精度等其他压缩技术的进一步协同；4) 在极低 keep ratio 时，检索性能仍低于完整模型，需要进一步优化。

---

## 572. NeuroLens: An Evidence-Grounded, Self-Updating Retrieval-Augmented Generation Workbench for Parkinson's Disease Literature

**arXiv ID:** 2612.12791 | [PDF](https://arxiv.org/pdf/2612.12791v1)

**作者:** Harshit Kumar `[一作]` (Indian Institute of Science Education and Research), Saptarshi Bej `[通讯]` (Indian Institute of Science Education and Research)

**关键词:** `Artificial Intelligence` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Biomedical Data`

构建了一个基于检索增强生成的帕金森病文献助手，整合全文本检索、证据链接、可视化分析与自动索引同步； 创新点在于密集向量与BM25的混合检索与RRF融合、逐句精确引用可直接跳转至原文段落、无GPU CPU‑only 部署以及持续更新索引并展示新论文； 使用技术包括Llama‑3.3‑70B（Groq）、Qdrant向量检索、BM25、RRF、ONNX MiniLM 交叉编码器重排序、FastAPI、React+pdf.js、Docker等； 数据集为开放获取的 PubMed Central 全文本论文（约499篇、32k段落）按主题配额收集，并通过定期同步引入新文献； 通过 30 问基准（事实、跨步、比较、无答案）评估检索性能，混合+重排序在 Hit@1 61%、Hit@3 87%、MRR 0.74，显著优于单独 BM25 或密集检索；guardrail 在不答复时的拒绝率达 97%； 局限包括仅覆盖开放获取文本导致内容偏斜、比较问题检索表现差、跨域召回有限、模型依赖托管 LLM、评估样本小且未完整验证、非临床使用等。

---

## 573. MotionAlign: Motion-Guided Spatial Alignment for Human--Robot Calibration

**arXiv ID:** 2612.12243 | [PDF](https://arxiv.org/pdf/2612.12243v1)

**作者:** Tianyi Wang `[一作]` (University of Texas at Austin), Alexandre Bayen `[通讯]` (University of California, Berkeley)

**关键词:** `Robotics` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Video` `Point Cloud` `Time Series`

本文提出MotionAlign，利用机器人运动与本地里程计实现AR头盔与机器人之间的无标记、无先验的空间对齐。 创新点在于将机器人运动信息与几何一致性相结合的可观测性驱动多假设框架，实现对身份混淆和视角差异的自适应恢复。 采用运动-里程计匹配、ICP几何注册、EKF状态传播、可观测性分析与多假设滤波等技术。 实验使用真实室内行走数据（Meta Quest 3与Unitree Go2机器人），以及Habitat渲染的仿真走廊，包含不同头盔高度和合成干扰移动者。 与单次标记+里程计、几何ICP、退化感知ICP、图像重定位、对象匹配以及TCAFF等基线对比，MotionAlign在10次冷启动中平均中位覆盖误差0.10 m，90%分位0.20 m，显著优于基线，并在身份混淆和间歇可见性条件下保持鲁棒性。 局限性包括：对机器人运动激励的依赖、在高度对称或极度静态场景下可能出现不可观测性；对不同机器人模型和多机器人环境的推广尚未验证；需依赖相对精确的里程计。

---

## 574. Hierarchical Port Hypergraphs: Two Decades Toward a Unifying Structure for Declarative Languages

**arXiv ID:** 2612.13324 | [PDF](https://arxiv.org/pdf/2612.13324v1)

**作者:** Kazunori Ueda `[一作]` `[通讯]` (Waseda University), Kazunori Ueda (Waseda University)

**关键词:** `Programming Languages`

设计并实现了一种基于层次端口超图重写的声明式语言LMNtal，并构建了完整的工具链（编译器、运行时、可视化与模型检查器等），演示该语言可统一多种声明式范式并支持多种模型编码。 提出统一结构LMNtal，将约束并发与CHR等融合为基于关系与逻辑变量的图重写；引入膜、端口连接、连接器、超图等语法，并通过结构同构实现图等价；扩展了HyperLMNtal、QLMNtal、静态类型、元编程等功能，形成了一个面向多范式的统一框架。 使用图重写与端口图/超图理论、结构同构、膜/连接器机制、重写规则、并行状态空间构建、哈希+判同构、并行工作切片等技术实现语言语义、运行时与模型检查。 主要通过一系列示例（如λ-计算、Petri网、证明网、ZX-计算、安姆比亚、并行模型等）来验证与演示，未使用特定标准数据集。 通过构造状态空间并结合LaViT可视化、LTL/CTL验证，支持10^9状态、512GB内存、48核并行，性能与现有工具相当且在大规模模型上表现良好。 仍缺乏程序等价、抽象与成本模型；对大规模程序的性能优化尚待进一步研究；需要更完善的类型系统和匹配优化；超图语义的形式化与证明工作仍在进行中。

---

## 575. VSGL: Efficient Graph Regression and Classification via Dual-Branch Hyperdimensional Encoding

**arXiv ID:** 2612.12207 | [PDF](https://arxiv.org/pdf/2612.12207v1)

**作者:** Hamed Poursiami `[一作]` (George Mason University), Maryam Parsa `[通讯]` (George Mason University)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Computational Efficiency` `Graph Neural Network` `Graph` `Tabular`

提出了Vector Symbolic Graph Learner（VSGL），一种双分支超维度编码框架，能够在不使用任何可训练编码器的情况下，统一完成图分类和图回归任务； 创新点包括：①将属性局部子树（通过 Weisfeiler–Lehman 重标记）与节点拓扑角色（通过 spike diffusion 与对数量化）融合的双分支编码；②使用闭式岭回归作为读出层，完全摆脱梯度优化；③通过控制超维度维数实现性能与计算开销的灵活权衡； 采用技术包括超维度计算（HDC/VSA）、 Weisfeiler–Lehman relabeling、 spike diffusion 角色编码、对数量化、两分支超维度融合、闭式岭回归（RBF 核）以及简单的向量算子（绑定、拼接）； 实验使用了 8 个 TUDataset 分类数据集（MUTAG、PTC_FM、BZR、COX2、NCI1、ENZYMES、PROTEINS、DD）以及 4 个回归基准（Lipophilicity、AQSOL、ZINC、Peptides-struct）； 与四层 GCN 和 GIN 的基线模型在相同数据集上进行 10 折交叉验证或标准划分比较。VSGL 在所有分类任务上均取得最高平均准确率，在所有回归任务上均取得最低 RMSE；训练速度提升 17.7×–98.2×，推理时间低于 1 ms/图； 局限性：对低维度设置下的回归任务更敏感，低维时误差显著上升；未利用连续属性或空间坐标信息；在极大或极稠密图上推理时间略高于部分 GNN；未在硬件平台上评估能耗与实时性。

---

## 576. Recoverable Context Compression for Long-Horizon LLM Agents

**arXiv ID:** 2612.12493 | [PDF](https://arxiv.org/pdf/2612.12493v1)

**作者:** Sungyeon Kim `[一作]` (Amazon), Anoop Deoras `[通讯]` (Amazon)

**关键词:** `Artificial Intelligence` `Compression` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文提出了一种无训练的上下文书签框架（Context Bookmarking），通过分支隔离、进阶压缩级联和类型指针实现可恢复的上下文压缩，帮助LLM代理在长周期任务中维持可管理的激活上下文。 创新点在于将压缩式方法的有限激活窗口与外存恢复机制相结合：每次压缩时先将被移除的原始内容写入书签存储，并在需要时通过确定性指针恢复，既保持了上下文紧凑，又消除了信息永久丢失。 主要技术包括：分支隔离（open_branch/close_branch）、四阶段压缩级联（阶段0-3）、类型化指针（如 k⟨t⟩j）、恢复工具get_bookmark，以及无模型改造的训练免费设计。 在四个长周期基准上评估：SWE‑bench Verified、SWE‑bench Pro、TerminalBench 2 和 BrowseComp‑Plus，分别代表持久性、半持久性和短暂性观察场景。 与 Summarization、Observation Masking、Context‑Folding 等不可恢复基线相比，Context Bookmarking 在 32 KB 上下文下在所有四个基准上均领先，尤其在临时观测占主导的 TB2（+5.6 pp）和 BC‑Plus（+3.9 pp）；在 200 KB ReAct 下亦能实现更高或相当的解析率，并且整体工具调用次数和成本低于多数基线。 局限性包括：在持久性任务中提升幅度有限，需额外的指针工具调用来触发恢复；对非结构化或无法明确标记的输出恢复支持不足；以及框架对外部存储的写入与检索性能要求较高，且仅在使用静态工具集时最有效。

---

## 577. PM1: A Multimodal Foundation Model for Genomes, Phenotypes, and Images at Biobank Scale

**arXiv ID:** 2612.12226 | [PDF](https://arxiv.org/pdf/2612.12226v1)

**作者:** Christophe Thomassin `[一作]` (Stanford University), Alexander G. Ioannidis `[通讯]` (Stanford University)

**关键词:** `Machine Learning` `Representation Learning` `Generation` `Classification` `Transformer` `Contrastive Learning` `Diffusion model` `Auto Encoder` `Image` `Tabular` `Multimodality` `Biomedical Data` `Electronic Health Records`

研发了一种多模态基础模型PM1，用基因组、临床表型和视网膜图像构建患者级表征。 创新点在于采用分层基因通路编码、缺失不敏感的对比学习与可解释令牌化，实现高维度和缺失数据的统一处理。 技术手段包括分层自编码器、掩码自编码器、ViT+LoRA、Transformer融合、缺失不敏感多视图对比损失以及条件扩散模型生成图像。 使用了UK Biobank 337,129名白人英国人样本的基因型、表型和46,527人的视网膜彩色照片，并用EyePACS图像进行生成实验。 通过与线性模型、XGBoost、snpnet、MedGemma、ContIG等基线比较，在9个眼科/心血管/神经疾病预测任务中平均提升约0.07 AUROC，眼科任务提升超过0.1，并在交叉模态预测和图像生成上表现优异。 局限性包括仅覆盖欧洲人群和9个特定表型、冻结编码器未实现端到端优化、缺失与类别不平衡仍影响性能以及扩散模型质量受限。

---

## 578. The Algonauts Project 2027 Challenge: How the Human Brain Makes Sense of Video Games

**arXiv ID:** 2612.12155 | [PDF](https://arxiv.org/pdf/2612.12155v1)

**作者:** Domenic Bersch `[一作]` (Goethe University Frankfurt), Radoslaw M. Cichy `[通讯]` (Freie Universit"at Berlin)

**关键词:** `Machine Learning` `Supervised Fine-Tuning` `Video` `Audio` `Multimodality` `Time Series` `Magnetic Resonance Imaging` `Benchmark`

提出2027 Algonauts 挑战，提供四款电子游戏的多模态数据（视频、音频、控制器动作、事件注释）以及对应受试者的 fMRI 响应，鼓励参与者构建编码模型预测大脑活动，并在训练（ID）和测试（ID/OOD）阶段评估其泛化能力。 创新点在于：① 将主动游戏情境（感知-决策-行动闭环）引入脑编码任务；② 将多模态游戏数据与 fMRI 结合，提供跨游戏泛化评估；③ 通过公开基线模型和开发工具包降低入门门槛，促进 NeuroAI 研究。 技术方法包括：多模态特征提取（视频、音频、控制器动作、事件标签），使用岭回归构建基线编码模型；Python 开发工具包提供数据对齐、特征工程和 Codabench 自动评测；评估采用 Pearson 相关系数，基于 1,134 个大脑 ROI 计算平均得分。 数据集：5 名受试者，190+ 小时 fMRI 响应（1,134 ROI），四款游戏（Super Mario Bros., Super Mario Bros.3, Shinobi III, Super Mario All-Stars），覆盖约 174 小时游戏时间（训练 144h，ID 测试 30h，OOD 测试 约 2h/受试者）。 方法比较：挑战基线模型在 ID 测试中的平均 Pearson 相关系数为 r=0.209；最终排名依据 OOD 测试的平均相关系数；公开排行榜可实时跟踪不同模型的表现。 局限性包括：① 仅评估 fMRI 1,134 ROI 的线性相关；② 受试者数量有限（5 人），可能限制模型的普适性；③ OOD 测试仍受限于挑选的两款游戏，未能覆盖更广泛的游戏或非游戏情境；④ 仅使用公开数据，禁止利用测试数据训练，可能抑制某些自监督或强化学习方法的探索。

---

## 579. A Taxonomy of Remote Support Functions for Passenger Road Vehicle Fleets

**arXiv ID:** 2612.13616 | [PDF](https://arxiv.org/pdf/2612.13616v1)

**作者:** Trusna Meher `[一作]` (University of Warwick), Paul Jennings `[通讯]` (University of Warwick)

**关键词:** `Human-Computer Interaction` `Classification` `Text`

本文通过分析 38 条实际或文献记录的远程支持情境，构建了一套适用于商业乘客车队的功能分类体系，涵盖监控、建议、协调、车队管理和远程驾驶五类功能及其子类，并给出边界规则、交互层及命名规范。 创新点在于：①使用三条先验问题（行为、对象、交互方式）从文献推导出功能类别，避免事后归类；②提出可复现的范围、区分与否定规则，并设计七条边界规则；③将功能与人机角色明确分离，提供双重命名；④创建交互层记录工作与权限的流转，为监管、培训、工程和研究提供统一的引用框架。 技术方法主要是基于结构化分析（如 UAV 任务分解）、三轴分类（行为、邻域、交互协议）和规则推理（范围、区分、否定、边界），并结合标准、法规、运营商披露与学术文献的系统梳理。 使用的数据集为 38 条远程支持情境（由标准、法规、运营商公开文件、研究论文等构成的文献库），以及对应的阶段拆分、轴向描述和交互记录，这些材料已作为补充文件公开。 通过对全部 37 条在范围内情境的覆盖率评估，验证了分类的完整性；并通过与现有的 AVSC 及其他行业（如航空、海事）对比，证明了其与已有框架的一致性与更细粒度的优势；未给出传统意义上的数值性能指标，而是通过“完全覆盖”作为评价标准。 局限性包括：① 样本仅覆盖已公开的运营商和法规，可能缺失未披露的情境；② 仅考虑人类远程代理，未涉及机器代理；③ 采用感知式远程定义，其他定义可能导致类别划分变化；④ 规则设定与边界判定高度依赖专家判断，需后续验证；⑤ 只评估了覆盖性而非实际操作效果或安全影响。

---

## 580. Material model discovery with FEMU-EUCLID

**arXiv ID:** 2612.12827 | [PDF](https://arxiv.org/pdf/2612.12827v1)

**作者:** Saeid Ghouli `[一作]` (ETH Zürich), Laura De Lorenzis `[通讯]` (ETH Zürich)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Computational Efficiency` `Mesh` `Tabular` `Physics Related`

提出 FEMU‑EUCLID 方法，利用全场位移和反作用力数据，通过有限元模型更新与 ℓ1 稀疏回归相结合，实现材料本构模型的自动发现。 创新点：①用 FEMU 替代传统的平衡间隙方法（EGM），避免对测量位移求导导致的噪声放大；②允许 Ogden 模型中指数连续优化；③在非凸成本函数上采用 Basin‑Hopping + 隐式梯度的全局局部搜索；④通过正则化参数自上而下的递进与阈值化/无正则化校准，实现稀疏模型的可靠选取。 技术手段：有限元模型更新（FEMU）、ℓ1 稀疏正则化、Basin‑Hopping 全局搜索、SLSQP 局部优化、对偶敏感度（adjoint）求梯度、参数归一化与加权、正则化参数递进、阈值化与无正则化再校准。 数据集：①合成数据：七种压缩性超弹性模型（Neo‑Hookean、Gent–Thomas、Isihara、Yeoh、Haines–Wilson、Ogden 1‑项、Ogden 2‑项）在平面应变下生成的位移/力数据，添加高斯噪声（σ/u̅ 最高 1%）；②实验数据：自然橡胶（NR‑40）在两种几何形状（TTf、UT）上通过数字图像相关（DIC）得到的全场位移和反作用力，另外评估六个额外试件。 比较方法：与原始 EGM‑EUCLID 在同一数据集上并行运行；对合成数据评估是否精确恢复所有真特征与参数误差；对实验数据比较反作用力误差与位移误差。性能结果：在合成数据中，FEMU‑EUCLID 在所有噪声水平下均能恢复完整特征，参数误差 ≤0.4%；EGM‑EUCLID 仅在无噪声或极低噪声下成功。实验数据中，FEMU‑EUCLID 发现四参数模型，其反作用力误差比 EGM‑EUCLID 降低 1.6 倍，位移误差基本持平。 局限性：①求解成本高，需大量前向/后向 FE 分析；②非凸优化对初始值和搜索策略敏感，仍可能陷入局部最优；③模型库有限，若实际材料行为不在库中，仍会出现系统误差；④正则化参数的自上而下递进虽然稳健但需要经验设定；⑤对极大噪声或极端参数组合时，前向求解可能失效。

---

## 581. Cekura Bench: Benchmarking Realtime Voice Agents Under Cue-Anchored Perturbations

**arXiv ID:** 2612.12131 | [PDF](https://arxiv.org/pdf/2612.12131v1)

**作者:** Cekura Team `[一作]` (Cekura), Shashij Gupta `[通讯]` (Cekura)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Agentic AI` `Audio` `Text` `Benchmark`

构建了 Cekura Bench，包含 82 个真实语音通话场景（预约和 Medicare 接受流程），并通过三次重复、工具调用检测以及脚本化扰动实现了可靠的评估。 创新点在于将重复实验、精确工具调用检查与时间对齐的扰动结合，提供了更严格的实时语音代理性能评估，并公开了完整数据集、代码与记录。 使用了实时语音流、文本到语音、语音识别、LLM 评判器（DeepSeek-V4-Flash）以及模拟工具调用，采用脚本化条件化发音脚本进行扰动注入。 数据集为 82 个手工编写的多轮脚本场景（59 个预约、23 个 Medicare），每个场景三次通话，共 2,952 次调用，已公开在 HuggingFace 与 GitHub。 通过比较 11 种实时配置与一个基线级联模型，在预约流程中大部分系统超过 85% 的通过率，但在 Medicare 流程中大多数系统低于 10%，且多数实时配置未能击败级联基线。 限制包括：评判器基于转录，可能忽略音频错误；模拟呼叫者与无状态工具可能低估真实错误；扰动成本未分离；数据集规模有限，且未涵盖多语言或电话网络环境。

---

## 582. Same Text, Different Bindings: Relational Memory in Contextualized KV States

**arXiv ID:** 2612.12618 | [PDF](https://arxiv.org/pdf/2612.12618v1)

**作者:** Jeongho Yoon `[一作]` (Korea University), Heuiseok Lim `[通讯]` (Korea University)

**关键词:** `Computation and Language` `Representation Learning` `Transformer` `Large Language Model` `Text`

研究了一种无训练方法CarryKV，通过保留记忆令牌的键值状态，在源上下文被消除后仍能恢复实体-属性绑定。 创新点在于利用键值状态的历史条件化特性，而非仅重建文本，显著提升跨上下文关系恢复能力。 使用了Transformer KV缓存、旋转位置嵌入键重定位、与Fresh Text对比、以及关键/值干预的因果分析。 评估数据集包括受控角色分组清单、由Claude Sonnet生成的NatRel 120对话以及Qwen3/LLama-3.1等模型自生成的记忆。 与SnapKV、Fresh Text等基线在13+模型上比较，Dual Recovery平均提升至约80%（对比SnapKV仅39%），在受控实例中改进50个百分点。 局限在于只处理固定关系的反事实对话，未评估动态关系演变、真实人类标注与存储/加速成本等方面。

---

## 583. Detection of AI-generated text in titles and abstracts of fifteen rheumatology journals (2021-2026)

**arXiv ID:** 2612.13497 | [PDF](https://arxiv.org/pdf/2612.13497v1)

**作者:** Alfredo Madrid-García `[一作]` (Independent researcher), Beatriz Merino-Barbancho `[通讯]` (Independent researcher)

**关键词:** `Digital Libraries` `Recognition` `Text` `Biomedical Data`

本文利用两款AI检测器对2021-2026年15本英文风湿病学期刊的3150篇摘要进行抽样检测，估算并比较不同年份和期刊影响因子分组中AI生成文本的比例。 创新之处在于首次系统量化风湿病学期刊中AI生成摘要的出现趋势，结合不同影响因子分组与作者国别差异，揭示AI写作在该学科迅速扩散的证据。 采用商业检测器Pangram 4.1和GPTZero对每个标题+摘要组合进行AI生成文本识别，并使用Python进行统计分析。 使用从PubMed检索的2021-2026年期刊发表的至少150词英文摘要作为样本数据，共计15本期刊，抽取每年20-50篇抽样，共3150篇。 通过与基线期（2021-2022）的比例差异比较、不同四分位期刊组的比例比较，以及两种检测器的一致性检验，结果显示2026年AI生成摘要比例达39.5%，且第三四分位期刊及非英语母语作者比例最高，kappa约0.73表明检测器一致性良好。 主要局限包括检测器的准确性未知、无法确认实际AI使用情况、语言/国别偏倚、时间延迟导致的发表时序不匹配、仅覆盖英文摘要且仅限15本期刊，可能不具备普适性。

---

## 584. Distributed Local Guidance for High-Performance MAPF

**arXiv ID:** 2612.12689 | [PDF](https://arxiv.org/pdf/2612.12689v1)

**作者:** Haruki Watanabe `[一作]`, Keisuke Okumura `[通讯]`

**关键词:** `Multiagent Systems` `Optimization` `Computational Efficiency` `Graph` `Benchmark`

提出分布式局部引导（DLG）以加速配置式MAPF规划中局部引导（LG）的构造，采用几何分组和多核并行计算。 创新点在于将LG构造按空间分组并行化，并在各分组间进行同步，既保持了LG的质量优势，又显著降低了运行时。 使用PIBT、LaCAM框架、LG、DLG算法、Voronoi/网格分区、线程并行、软碰撞惩罚等技术。 在MAPF基准数据集上评估，包括仓库、Paris_1_256、random-64-64-20等多张地图。 与vanilla LaCAM、LG、LLLG等基线对比，DLG在10,000人场景将运行时间缩短3倍，1,700人时降低87.7%，SoC仅提升约1.7%，吞吐量保持不变。 局部实例提升有限，分组与线程数需经验调优，额外同步开销与质量下降是主要限制。

---

## 585. Acting on an Observational Log: Offline Reinforcement Learning Agents Cannot Identify What Their Actions Cause from the Log Alone

**arXiv ID:** 2612.12016 | [PDF](https://arxiv.org/pdf/2612.12016v1)

**作者:** Mauricio Gonzalez-Soto `[一作]` `[通讯]` (Tecnologico de Monterrey), Mauricio Gonzalez-Soto (Tecnologico de Monterrey)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Reinforcement Learning` `Time Series`

通过构造有限的因果图模型，证明在离线强化学习的典型接口（只给出状态-动作-下一状态的观测核）下，无法从观测数据单独识别干预转移概率，即不能确定执行某动作会如何改变环境。 主要创新在于：①首次将离线RL的可观测核与因果干预核进行辨识性对比，揭示两者在没有额外因果假设时可能完全不一致；②通过对一、二步的构造示例，说明即使引入时间序列结构也无法解决该问题；③将“执行（E）”与“证明（W）”两个概念分离，指出离线代理在执行上是有效的，但缺乏对行动因果效果的证据。 使用因果图模型、Pearl因果层级、辨识理论、可观测与干预核的关系、构造有限状态-动作空间的反例，以及对多步规划的累积效应分析。 本文未使用真实数据集，而是通过理论构造的离线日志（大样本极限下的观测核）来说明问题，展示在任何可能的日志下都存在非可辨识性。 论文没有进行实验或性能比较，主要提供理论证明；因此并无“方法性能”指标可报告，讨论集中在理论可辨识性与因果解释的限制上。 局限性在于：仅考虑离线日志给出的观测核；若缺乏额外的因果假设（如因果充分性、随机化、测量的混杂变量等），离线RL无法获得干预信息；论文不处理有限样本误差、奖励函数结构或非马尔可夫环境等实际问题。

---

## 586. AI Agents Are Not Agents: A Research Agenda for Fiduciary Duties and Accountability in AI Delegation

**arXiv ID:** 2612.11930 | [PDF](https://arxiv.org/pdf/2612.11930v1)

**作者:** Inyoung Cheong `[一作]` (University of Washington), Jiaxin Pei `[通讯]` (University of Texas at Austin)

**关键词:** `Computers and Society` `Agentic AI` `Review/Survey Paper`

本文通过对62篇学术、政策和行业文献的主题综述，梳理并评估了关于AI代理的受托责任和问责框架，并提出了跨学科的研究议程。 创新点在于将传统受托责任理论与AI代理的多重治理结构结合，明确区分代理人、委托人和受害方三者的角色，并针对分布式控制提出了责任分配与标准制定的研究任务。 主要技术方法包括定性内容分析、代码簿构建、功能角色映射以及与美国普通法代理法（Restatement (Third) of Agency）的对照分析。 使用的数据集为一份包含62篇2020-2026年间发表或传播的文献清单，涵盖学术论文、政策报告、行业白皮书和技术规范。 方法上不涉及实验性对比；通过文献分析展示了现有研究在受托责任适用范围、责任归属以及技术标准化方面的不足，并通过案例评估说明了AI代理在忠诚、披露、关怀与服从等方面的失效机制。 局限性包括：仅关注美国普通法视角，未覆盖其他法域；文献选择可能存在偏倚；缺乏真实世界的实证数据和量化性能评估；研究聚焦概念框架而非技术实现。

---

## 587. NestGS: Explicit Multi-LoD 2D Gaussian Decoding for Image Reconstruction and Generation

**arXiv ID:** 2612.13154 | [PDF](https://arxiv.org/pdf/2612.13154v1)

**作者:** Pang Ko `[一作]` (Jinan University), Xiaoxiang Liu `[通讯]` (Jinan University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Gaussian Splatting` `Image`

提出一种直接将潜在向量解码为显式 RGB 2D 高斯并生成多层次细节的解码器，替代传统像素解码器。 创新点包括：覆盖安全规范化 splatting、无参数嵌套高斯合并树、逐级监督训练，以解决显式解码中的黑洞、缺口和块状马赛克问题。 使用轻量化的高斯参数映射网络（GPMM）、解析式渲染器、闭式 2×2 合并树以及进阶级监督。 在 ImageNet‑1K、AFHQ‑256 与 Imagenette‑256 数据集上训练与评估。 与多种现有像素和隐式高斯解码器对比，PSNR 27.27 dB、FID 1.73，解码速度提升 5.6 倍、显存减少 4.6 倍。 局限性：对细节的平滑化导致文字与远景略显柔和；仅使用单个种子，未处理更高分辨率和局部编辑。

---

## 588. A Seed Agent That Improves Its Own State: Guidance and Invention Across Seven Areas, with a Ten-Seed Replication and Preregistered Ablations

**arXiv ID:** 2612.12330 | [PDF](https://arxiv.org/pdf/2612.12330v1)

**作者:** Maureese Williams `[一作]` `[通讯]`, Maureese Williams

**关键词:** `Artificial Intelligence` `Meta Learning` `Optimization` `Agentic AI` `Text`

本文构建了一个固定学习程序的持久性自我改进代理，结合经验积累、搜索引导学习与原语发明，并通过基于持久状态的接受测试确保跨领域安全性； 创新点在于将经验、模型、原语三种自我改进机制整合为单一代理，并设计了在持久状态下可重复、可验证的接受测试流程，验证了学习引导与发明对性能的贡献； 采用了枚举搜索与规则推理、经验驱动的自我模型、离散语法生成原语、Bootstrap区间决策的接受测试、跨领域交叉验证以及元层程序改进等技术； 使用了五类不同结构的合成规则推理任务（机制世界、绘制、度量、字符串任务等），通过随机生成的世界与任务构成训练与测试集； 通过固定协议、sealed seeds、预设门槛和成本比率进行对比实验，发现所有十个seed下状态提升均超过15%门槛，学习引导与发明分别贡献约40%和60%增长，接受测试显著降低有害改动但未显著提升整体增长； 局限性包括：仅在合成任务上验证，缺乏真实世界任务；实验仅在单一平台完成，跨平台差异可能影响结果；接受测试成本高且对增长收益不明显；未展示真正递归自我改进；数据集结构固定，未评估其他任务结构。

---

## 589. When to Look Again: Learning Observation Boundaries for Efficient Computer-Use Agents

**arXiv ID:** 2612.12163 | [PDF](https://arxiv.org/pdf/2612.12163v1)

**作者:** Kejing Xia `[一作]`, Renqian Luo `[通讯]`

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Computational Efficiency` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Image` `Text` `Multimodality` `Benchmark`

本文提出一种基于证据的观察边界学习方法，使得计算机使用代理能够在一次模型调用中执行多步 GUI 操作，从而显著减少对截图的需求。 核心创新在于利用单操作演示自动生成多操作监督，逐步验证可合并的观察边界并记录结束原因；随后通过自我重写监督和成本感知强化学习进一步优化边界决策。 技术上主要包括证据驱动的边界构造管道、Self‑refined SFT、GRPO 的成本感知奖励、Llama‑Factory + LoRA 的微调以及 Llama‑2‑7B 作为基础模型。 实验使用桌面任务验证集361个任务、OpenCUA 的演示轨迹以及 WebArena‑Verified 等基准数据集。 与多种基线（未训练、任务奖励 RL、固定多操作方案等）对比，模型在 Llama‑2‑7B 上严格成功率从 48.2% 提升至 55.0%，模型调用数下降 31.3%，推理成本降低 45.9%，多操作比例显著提升。 局限性包括仅在截图观测的桌面环境验证，未测试移动端或结构化状态观测；仅使用 7B 规模模型，未探索更大模型的表现；以及开放式执行可能导致不可逆的副作用，需要在部署时进行严格控制。

---

## 590. AI Construct Lexis: A Network of Constructs and Measurement Instruments Used in AI Evaluation

**arXiv ID:** 2612.11986 | [PDF](https://arxiv.org/pdf/2612.11986v1)

**作者:** Olawale Salaudeen `[一作]` (University of Illinois Urbana-Champaign), Angelina Wang `[通讯]` (Cornell Tech)

**关键词:** `Artificial Intelligence` `Large Language Model` `Text` `Review/Survey Paper`

本文构建并公开了AI Construct Lexis——一个记录AI评估研究中构造、行为指标与测量工具及其关系的可审计、可版本化知识图谱。 其创新点在于系统化提取并可视化了超千个构造及数千条关系，并通过自动化LLM管道实现对数千篇论文的知识抽取，首次形成统一的AI评估名词网络。 主要技术包括多模型LLM信息抽取（Gemini 2.5 Pro、GPT‑5.4 Mini、Qwen 3.5‑397B）、语义去重、规则化合并、以及基于LLM的摘要与验证。 数据集来源于2024–2025年主要机器学习与NLP会议（NeurIPS、ACL、EMNLP等）发表的约8,000篇论文。 通过与人工专家的对比验证，实体提取准确率达83.8–98.1%，关系提取准确率84.4–98.6%；在确认性因子分析中发现文献假设的层级结构对基准得分拟合度低于更简化的双因素模型。 局限性包括仅覆盖核心会议、缺乏用户研究等测评手段、抽取过程中存在噪声与主观性、且Lexis仅为描述性资源，未构建正式本体或验证构造的有效性。

---

## 591. NeuralOS: Exact Removal of Weight Programs by Deterministic Replay

**arXiv ID:** 2612.11933 | [PDF](https://arxiv.org/pdf/2612.11933v1)

**作者:** Adeyinka P. Adedigba `[一作]` (Kyungpook National University), Rammohan Mallipeddi `[通讯]` (Kyungpook National University)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Safty and Privacy` `Convolutional Neural Network` `Transformer` `Image`

提出 NeuralOS 运行时，通过记录更新日志并在需要移除时执行确定性前缀重放，精确恢复剩余程序的原始安装状态。 创新点包括：① 对可执行编辑器的移除问题给出形式化定义和正确性契约；② 设计并证明了确定性前缀重放能够与“全新安装”得到完全相同的参数、所有权和决策；③ 对线性编辑器推导了“痕迹”与“放大”闭式公式，解释了残留错误的本质；④ 在多程序生命周期实验中系统评估了移除精度、严重损失以及计算成本。 技术方法：权重空间编程、基于单元的所有权与写入冲突检测、功能保持增长（Function‑Preserving Growth）、可插拔访问策略、确定性前缀重放、数值稳定的双精度更新记录、线性分析与闭式误差预测。 使用的数据集为 CIFAR‑10（训练与测试）与 CIFAR‑10‑C（噪声与低对比度等七种扰动）。实验模型包括 ViT‑Lite‑7/4（约 3.7M 参数）与 ResNet‑20。14 个由语言模型生成的可执行编辑程序被用于多种安装顺序与历史。 对比方法：在 83 次不同删除场景（两种架构、90 个程序对、四个种子、不同成长与策略）下，先使用全新安装作为基准，再用重放或直接丢弃更新的方式。结果显示：重放始终与基准一致（参数、所有权、决策、预测都相同），而直接丢弃仅在空日志时正确；在严重误差上，重放零误差，残留删除可产生高达 68pp 的准确率下降；重放的计算成本主要来自重执行后续程序，平均 1‑100 s 之间，且不影响推理时间。 局限性：① 仅在确定性、无外部随机性的程序上有理论保证；② 实验规模有限，仅涵盖数百万参数的图像分类器；③ 目前无法处理历史已拒绝的请求或需要在删除时重新考虑的程序；④ 并未提供对训练数据或证据的隐私保护；⑤ 大模型与更长安装历史的可扩展性与效率尚未验证。

---

## 592. Out of One, Many? A Logistic Regression Passes the Same Test

**arXiv ID:** 2612.12946 | [PDF](https://arxiv.org/pdf/2612.12946v1)

**作者:** Swaroop Panda `[一作]` `[通讯]` (Northumbria University), Swaroop Panda (Northumbria University)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Large Language Model` `Tabular`

对Argyle等人提出的“硅样本”方法进行重新分析，证明其模式对应性测试被任何校准的填补模型轻易通过； 提出“人类等价样本量”概念，解释为何模式对应性测试对语言模型无区分力，并给出基线与GPT‑3在此测试中的相对表现； 使用多项式逻辑回归、热牌填补、交叉拟合、温度调节以及Cramér V差异评估等统计技术； 采用美国国家选举研究（ANES）2016年数据及Argyle等人公开的复制文件； 基线模型在模式对应性和投票选择任务中均优于GPT‑3，GPT‑3的表现相当于约200–300名人类受访者； 局限性包括仅针对GPT‑3（davinci 2022）进行评估，未涵盖更新模型；仅检验了两类测试；未探讨更高层次推理与文本生成能力。

---

## 593. From Supervision Scarcity to Scalable Practice: Structured LLM Feedback for Resistance-Aware Counselor Training

**arXiv ID:** 2612.13159 | [PDF](https://arxiv.org/pdf/2612.13159v1)

**作者:** Anqi Li `[一作]` (Zhejiang University), Zhenzhong Lan `[通讯]` (Westlake University)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

提出一个完整的端到端 AI 辅助心理咨询师应对客户抵触的系统，并构建了五模块反馈框架。 创新点在于将经验丰富的监督者专业知识抽象为可执行的五模块反馈框架，并通过连续预训练和多任务微调在开源 LLM 上实现可本地部署的结构化反馈。 使用了 Qwen2.5-14B-Instruct 开源 LLM，结合领域适应性持续预训练（CPT）和多任务监督微调（SFT），同时使用 LoRA 进行参数高效微调。 数据集为 ResistanceFeedback，包含 10,100 条真实咨询师回应和 5,010 条专家标注评分与五模块反馈，另外 5,090 条未标注上下文。 与 GPT‑5.2、Claude‑Sonnet‑4‑6 等闭源模型以及多款开源模型的零/少量样本提示进行对比，模型在评分上达 67.4% 准确率、61.7 macro‑F1，优于强基线 10+ 分；在生成反馈上 BLEU‑4 37.6、ROUGE‑L 45.8，人工评估也显示更高质量。 局限包括：仅在中文语境下验证，跨语言/文化推广需进一步验证；极端评分样本稀缺导致模型对优秀/差异化识别不足；实验采用静态情境书面回答，未检验真实会话中的效果。

---

## 594. A Large-Scale Characterization of Human-Driven Agentic Workloads

**arXiv ID:** 2612.11778 | [PDF](https://arxiv.org/pdf/2612.11778v1)

**作者:** William Nixon `[一作]` (University of Chicago), Juncheng Yang `[通讯]` (Harvard University)

**关键词:** `Networking and Internet Architecture` `AI Code Assistant` `Agentic AI` `Transformer` `Large Language Model` `Text` `Sequential` `Time Series`

对生产环境中的编码代理工作负载进行大规模跟踪分析，揭示会话级别的结构和特点。 首次公开基于服务端收集的3.7个月、12K会话、209B输入token的完整代理轨迹，并从会话、上下文突变、工具使用和缓存保留等维度提出新洞察。 使用会话重建算法、KV缓存命中/保留模拟、工具类别归一化、时序/统计分析与可视化、成本/存储估算等技术手段。 基于某大模型推理服务的生产日志，覆盖13个代理工具包、约1.2M请求、209B输入token及相应的工具调用与缓存信息。 将真实生产工作负载与SWE‑Bench等基准回放进行对比，发现生产会话更长、上下文更大、缓存保留需求更长（需达1天），表明基准低估了存储和保留成本。 仅能观测到服务端视角，缺少客户端工具延迟细节；会话重建可能与真实客户端会话不完全匹配；样本多样性和代理覆盖范围有限。

---

## 595. Graph-Grounded Multimodal Agent for Trustworthy Power-Line Operations and Maintenance

**arXiv ID:** 2612.11766 | [PDF](https://arxiv.org/pdf/2612.11766v1)

**作者:** Sania Verma `[一作]` (City St George's University of London), Anu Mehra `[通讯]` (Amity University)

**关键词:** `Artificial Intelligence` `Object Detection` `Anomaly Detection` `Convolutional Neural Network` `Transformer` `Large Language Model` `Vision Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Image` `Graph` `Text` `Time Series`

提出一种基于图与物理的多模态Agent框架，利用无人机图像检测电力线缺陷，并将视觉检测、VLM描述、知识图谱及物理仿真融合，生成可追溯的维护决策与工单。 创新点包括①将视觉检测、VLM描述与领域知识图谱、物理仿真三源信息融合；②使用知识图谱与物理证据构建“图与物理验证”守门阀，保证决策无幻觉且可追溯；③采用两阶段感知（YOLO + 多示例 VLM）避免 VLM 过拟合。 技术手段：YOLOv11 fine‑tune、Qwen2‑VL‑2B‑Instruct 多示例 In‑Context 学习、Neo4j 知识图谱、Simulink 物理模型、两轮图谱检索与推理的 LLM Agent、deterministic guardrails、Human‑in‑loop 验证。 数据集：InsPLAD 500kV 电力线视觉数据集（检测、分类、异常子集），人工标注 255 张图像 + GPT 生成 170 张，80 次 Stockbridge damper 物理仿真数据。 评估方法：在 51 张验证集上 YOLO F1=0.83，VLM 缺陷类型准确率 0.75；人类专家对 11 份工单的 KG 支持率 0.88；整体框架实现了可追溯的决策，表明可信度提升；与单纯 VLM 或 RAG 的对比未给出具体数值，但表现出显著改进。 局限性：数据量有限，VLM 未微调；仅在特定工况下验证；知识图谱语义准确性无法完全保证；缺乏跨工况和不同光照条件的泛化验证；对罕见缺陷和不同设备类型的适用性尚待进一步验证。

---

## 596. Beyond the Executed Prefix: Risk-Aware Full-Chunk Optimization for Robotic Manipulation

**arXiv ID:** 2612.13380 | [PDF](https://arxiv.org/pdf/2612.13380v1)

**作者:** Junjie Ding `[一作]` (Tsinghua University), Xiao He `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Reinforcement Learning` `Image` `Video` `Time Series`

提出一种基于已冻结的学习式机器人操控策略的外部安全层，利用预测的动作后缀（suffix）在执行前一次性调整当前指令，从而在保持原策略不变的前提下实现更安全的任务完成； 创新点在于：①使用完整剩余动作块的后缀信息进行全片段风险优化，而非仅关注当前命令；②将控制器条件下的运动预测与障碍物预报对齐，形成时间对齐的冲突评估；③在保持CBF安全滤波不变的同时，利用后缀风险引导首个命令的修正，实现对后续运动的前瞻性干预； 技术包括：基于FastWAM/π_0.5的动作块生成、控制器条件运动预测模型、障碍物状态预测与对齐、全片段风险优化（二次规划求解）、控制器安全边界函数（CBF）滤波； 使用静态SafeLIBERO数据集（1600个条件）以及自定义动态场景（480个条件）进行仿真实验；在π_0.5策略上也在相同动态条件下评估； 与仅使用CBF安全滤波的基线及若干消融版本进行对比。实验显示，在静态场景中安全完成率从19.7%提升至33.8%，在动态场景中从51.7%提升至71%；在RGB‑D跟踪条件下亦实现从22.5%提升至36.9%；相比基线，干预更频繁但修正幅度更小，整体任务成功率提升； 局限性包括：仅保护EEF和抓手几何，未扩展至完整机械臂；依赖精确的障碍物预测与感知，延迟与遮挡会影响性能；离散时间控制与数值近似可能导致理论安全保证不完全满足；未在大规模真实机器人环境中充分验证；

---

## 597. Beyond Hard Transcripts: A Continuous Interface to Pre-trained TTS for Dysarthric Speech Reconstruction

**arXiv ID:** 2612.12745 | [PDF](https://arxiv.org/pdf/2612.12745v1)

**作者:** Haoshen Wang `[一作]` (Hong Kong Polytechnic University), Wai Ting Siok `[通讯]` (Hong Kong Polytechnic University)

**关键词:** `Sound` `Generation` `Transformer` `Supervised Fine-Tuning` `Contrastive Learning` `Audio`

针对失语症语音重建，提出了 CP‑DSR 框架，利用 CTC 对齐的连续编码特征作为软前缀，直接驱动预训练的 token‑based TTS 生成清晰语音。 创新点在于：① CTC 引导的连续压缩（pooling）保留连续编码信息并抑制异常时长；② 语音适配器将压缩向量映射为软前缀；③ 采用组相对策略优化（GRPO）在生成端根据 ASR 反馈自我纠正；④ 统一接口兼容多种预训练 TTS backbone。 使用技术包括：SSL 编码器（WavLM/SimCSE）、CTC 对齐、生成侧 CTC 监督、LoRA/全参数微调、GRPO、预训练 token‑based TTS（Qwen3‑TTS、GPT‑SoVITS、VALL‑E、CosyVoice2）以及神经码本/语音解码。 主要数据集：英语 TORGO、英语 UASpeech（孤立词）、中文 CDSD（读音），并在各数据集上分别训练和评估。 与 ASR‑TTS、单位重建、流匹配等基线相比，CP‑DSR 在 TORGO 文本分离下的 WER 从 40.51% 降至 30.43%（≈24.9% 相对提升），UASpeech 上相对 WER 降 34.6%，CDSD 上 CER 下降至 41.88% 为最低；人类听众评估显示语义准确度提升，整体自然度与基线相当。 局限性：需要完整句子，无法实时/流式处理；对病人特有声纹的保持有限，现有方案主要重建内容与普遍音色；未来工作需探索增量 CTC 压缩、零时延重建及更精准的声纹分离。

---

## 598. Zero-Shot Large Language Models Cannot Effectively Impute Missing Network Nodes

**arXiv ID:** 2612.12734 | [PDF](https://arxiv.org/pdf/2612.12734v1)

**作者:** Wenchang Wang `[一作]` `[通讯]` (Northwestern University), Wenchang Wang (Northwestern University)

**关键词:** `Social and Information Networks` `Transformer` `Large Language Model` `Graph`

在多种真实网络中评估零射击LLM在节点缺失补全中的表现 首次系统比较LLM与传统监督学习在缺失节点补全和下游推断中的差异 使用Qwen3-8B和GPT-6-Luna零射击LLM、逻辑回归、梯度提升、Adamic–Adar以及PPI校正 八个网络数据集：Wikipedia、ChangeMyView、Cross Validated、Karnataka Wave 1/2、RCT villages、Glasgow、Facebook100 相较于监督模型，LLM在连结恢复AUC上落后，校准后仍显著削弱同质性，PPI能恢复置信区间覆盖但精度提升有限 LLM在零射击条件下性能受限，易产生偏差，且在不同网络结构中表现不一致

---

## 599. Goal2View: Planning Reachable Views for Object-Goal Navigation

**arXiv ID:** 2612.12694 | [PDF](https://arxiv.org/pdf/2612.12694v1)

**作者:** Zejian Kang `[一作]` (Zhejiang University), Xiangru Huang `[通讯]` (Westlake University)

**关键词:** `Robotics` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Mesh` `Graph` `Point Cloud`

提出 Goal2View 模块，在已知实例化 3D 网格和导航网格上生成可达视角候选，并在执行过程中根据视角质量进行重新选择与恢复，提升对象导航的成功率和路径效率。 创新点在于：① 双图映射（实例表面 ↔ 可达观测点）实现跨高度可达性判断；② 通过视角质量阈值和限定增程实现最短优先与可调视角改进；③ 结合停滞检测与精细追踪的恢复机制，使导航过程更鲁棒。 利用实例化 3D 网格、导航网格、几何路由搜索、视角可见性评估（基于光线追踪）、阈值/分位数筛选以及基于精度跟踪的恢复策略，兼容几何规划器与视觉策略。 在 Habitat 仿真环境下使用 HSSD（Household Scene Simulator Dataset）和 MP3D（Matterport3D）两个标准数据集进行实验。 与九个独立的基线（包括几何和学习型策略）对比，Goal2View 在 HSSD 上达 92.87% 成功率、0.7040 SPL，MP3D 上达 88.70% 成功率、0.7055 SPL，且在加入外部策略后仍能提升 16/16 成功率比较，并在大多数情形下减少平均行驶距离。 局限在于：依赖已知静态网格和精确起始姿态；未处理在线地图构建、位姿不确定性、真实机器人部署的噪声和动态障碍；仅在仿真环境评估，缺乏现实世界验证。

---

## 600. JyutFit: Measuring Tone-Melody Fit in Cantopop Beyond the 0243 Ladder

**arXiv ID:** 2612.13132 | [PDF](https://arxiv.org/pdf/2612.13132v1)

**作者:** Candy Xie `[一作]` `[通讯]` (New York University), Candy Xie (New York University)

**关键词:** `Sound` `Audio` `Time Series`

本文对105首已发布的粤语流行歌曲进行语音‑旋律配对分析，检验传统0243音阶梯对相邻音节旋律方向的预测准确性，并基于此构建了一个仅提示而非生成的创作辅助工具。 创新点在于将0243梯规则与大规模真实曲目对照，揭示其对同阶对的预测失效、距离与调性拉力的影响，并提出基于统计表的更精准预测及一个仅提示的规则检查器。 使用技术包括音高提取与词与音符对齐、统计测量、5折交叉验证、Wilson置信区间、bootstrap、d'感知度评估，以及实现无模型的规则检查与词汇建议。 使用的数据集为截至2020年的105首粤语流行歌曲的Humdrum格式记录，包含约37,800个音节的词与音符对齐信息。 比较方法是把传统0243规则、测量的音高梯度和经验对表分别在留出曲目上预测升降走向，精度分别为80.4%、80.4%和81.9%，相对提升约1.5个百分点；时间分割验证显示趋势稳定。 局限性包括仅覆盖主流歌曲、作者与作曲家偏倚、未考虑代码切换与口语风格、缺乏听众实验验证以及工具的错误警报率与实际创作效果尚未评估。

---

## 601. Advances in Neural Optimal Transport

**arXiv ID:** 2612.12713 | [PDF](https://arxiv.org/pdf/2612.12713v1)

**作者:** Théo Uscidda `[一作]` `[通讯]`, Théo Uscidda

**关键词:** `Artificial Intelligence` `Representation Learning` `Drug Discovery` `Optimization` `Flow-based Model` `Biomedical Data` `Multimodality`

该论文通过设计基于正则化的学习框架，将最优传输（OT）问题迁移到神经网络训练中，实现了可扩展、灵活的OT映射与耦合估计。论文主要研究四个方向：Monge gap正则化的确定性OT映射、无平衡OT的重加权学习、利用条件流匹配的随机OT耦合（GENOT），以及通过Gromov‑Monge gap实现的几何保持映射与无监督表示学习。 创新点主要包括：①提出Monge gap正则化，能够对任意基准成本统一衡量映射的OT最优性，使得任何神经网络架构即可学习OT映射；②将无平衡OT改写为带重加权的标准Monge问题，联合学习重加权函数与传输映射，显著提升了在类不平衡或存在离群点场景下的稳健性；③构建GENOT框架，首次通过条件流匹配学习Gromov‑Wasserstein耦合的神经估计器，扩展到不可比空间的随机传输；④引入Gromov‑Monge gap正则化，促使映射保持空间几何属性，从而实现无监督的结构化表示学习。 技术手段包括：基于深度可微分映射的神经网络（如可微分流场、神经可逆模型）；正则化学习（Monge gap、Gromov‑Monge gap、重加权正则化）；条件流匹配与流匹配技术；熵正则化与Sinkhorn迭代；Gromov‑Wasserstein与融合Gromov‑Wasserstein的离散与连续实现；以及对单细胞、图像和多模态数据的实验评估。 主要使用的数据集包括：大规模单细胞RNA‑seq扰动预测数据集、单细胞跨模态对齐与药物响应预测数据、无配对图像翻译数据集，以及合成的高维Wasserstein/ Gromov‑Wasserstein基准数据。 与传统OT求解器（如直接求解、Sinkhorn迭代、Brenier理论基础方法）、基于潜在空间的映射方法以及先前的神经OT方法相比，论文提出的方法在以下方面表现优异：在单细胞扰动预测中取得了更高的预测准确率；在无平衡场景下显著降低了误匹配率并提升了鲁棒性；GENOT在Gromov‑Wasserstein耦合估计上首次实现了神经网络方式，并在跨模态对齐和药物响应预测中展现了竞争力；Gromov‑Monge gap使得无监督变分自编码器能够实现更好地因子解耦，性能优于传统几何保持或重构损失。 主要局限包括：①需要预先设定基准测度与成本函数，对特殊领域的适配仍有挑战；②虽然Monge gap和Gromov‑Monge gap理论上非负且可凸化，但在高维大规模数据下仍可能面临梯度消失或收敛慢的问题；③无平衡OT重加权学习对网络结构和超参数敏感，需要经验调优；④GENOT对熵正则化参数和流匹配采样策略有较高依赖，过小/过大会导致性能波动；⑤目前实验多聚焦于单细胞与图像领域，尚未在更广泛的高维或时间序列数据上验证。

---

## 602. Succinct Certificates for Boolean Unsatisfiability: Tiny LRAT Proofs using STARKs

**arXiv ID:** 2612.12743 | [PDF](https://arxiv.org/pdf/2612.12743v1)

**作者:** Guy Katz `[一作]` `[通讯]` (Hebrew University of Jerusalem), Guy Katz (Hebrew University of Jerusalem)

**关键词:** `Logic in Computer Science`

本文提出一种基于 STARK 的短证书方案，能够把大规模 LRAT 不满足性证明转化为几百 KB 的可在毫秒级别验证的非交互式证明。 创新点在于：① 设计了直接检查 RUP 步骤的专用 AIR，只使用一行对应每个引入的字面量；② 将完整证明切分为块并通过递归聚合，既保持了证明长度常数，又消除了单块内存占用线性增长的问题；③ 通过 LogUp、Bus 和范围检查在 AIR 中实现了对回溯单元传播和循环依赖的严格验证。 技术手段包括 Plonky3 STARK、Poseidon2 哈希、FRI、LogUp lookup 以及多级递归证书（Plonky3‑recursion），并在 Rust 代码中实现了完整的 witness 生成与证明流程。 评测使用了 400 条随机抽取的 SAT Competition 竞赛无满足性实例，其中 125 条产生 LRAT 证明，最终对 118 条进行证书生成与验证。 与原生 LRAT 检查器、RISC Zero zkVM 以及先前基于二进制分辨率的 STARK 相比，本文证明器在每秒可处理 45–216 KB 的 LRAT 证明，证明时间是原生检查器的 17–349 倍，但验证时间却比原生检查器快 1–3 900 倍，zkVM 的证明时间更慢 51–1 540 倍。 局限性包括：证明过程比检查慢数十至数百倍；需要依赖 STARK 的可计算安全假设；内存受限于公式大小和字段大小（仅支持 BabyBear，可通过更大字段扩展）；目前未实现零知识和对称多方信任的证明；递归树深度与块数有限制，导致对极大证明的支持仍受约束。

---

## 603. Scoping Literature for Review: The Good, the Bad, and the Ugly Boolean Search Strategies

**arXiv ID:** 2612.12576 | [PDF](https://arxiv.org/pdf/2612.12576v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Digital Libraries`

---

## 604. PinMix: Image-Guided Coordinate-based Fusion of Geospatial Foundation Representations

**arXiv ID:** 2612.13028 | [PDF](https://arxiv.org/pdf/2612.13028v1)

**作者:** Yuru Jia `[一作]` (KTH Royal Institute of Technology), Andrea Nascetti `[通讯]` (KTH Royal Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Image` `Agriculture Related`

提出了一种轻量级的坐标基图像引导融合框架（PinMix），能够在不同原始网格上直接读取并融合多种预训练地理空间表征（如 AlphaEarth 嵌入和 DINOv3 视觉特征），实现对任意查询位置的高精度密集预测。 创新点包括：①在查询位置上构造图像引导查询并对各源本地窗口进行联合注意力，实现对不同源的空间选择与权重学习；②无需对源进行网格对齐或插值，保留原始分辨率信息；③极少可训练参数（约 0.26M），显著降低计算和内存负担；④通过该框架在传统和灾害变更检测任务上均实现了显著提升。 主要技术：图像编码器提取局部视觉引导；源特定映射器将预训练特征投影到共享空间；源键值生成时结合图像引导；多头局部注意力同时聚合所有源的邻域 token；加入 token 计数校正和局部值细化；轻量残差块生成融合特征；最后线性任务头完成分类/回归。 使用的公开数据集包括：PASTIS-HD（作物类型分割），AI4Boundaries（字段划分），Chesapeake 与 m‑FLAIR‑2（土地覆盖），S2NAIP‑Urban（城市多标签分割），SpaceNet 7（建筑分割），Open‑Canopy‑Small（冠层高度回归），以及 xBD（建筑损毁评估）。 与单源基线、拼接、晚期融合、门控融合、GeminiFusion、CMX 等方法对比；在七个密集预测任务上 PinMix 均获得最佳或相当优的结果；在 PASTIS‑HD 上 mIoU 提升 17.3%，在 Open‑Canopy‑Small 上 MAE 降低 15.2%；在变更检测中，无需配对高分辨率图像即可超越传统配对方法，并在未见灾害上表现出良好泛化。 局限性：①仍依赖预训练模型的冻结特性，若源质量不足会限制性能；②对极低分辨率或频繁变化的源可能需要更大注意窗口或重采样；③目前仅支持数个源的融合，扩展到更大规模多源时可能需要更复杂的注意机制；④对源间时间错位的鲁棒性有限，需进一步研究对齐与时间补偿。

---

## 605. Sync or Sink: Conversational Pace Matching for Human-Robot Collaboration

**arXiv ID:** 2612.12466 | [PDF](https://arxiv.org/pdf/2612.12466v1)

**作者:** Yifan Yin `[一作]` (Johns Hopkins University), Chien-Ming Huang `[通讯]` (Johns Hopkins University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Text` `Audio` `Sequential`

本研究开发并评估了一种基于实时语速、句长和词汇密度的会话节奏匹配策略，使社会机器人能够根据人类伙伴的即时交流节奏动态调整其发言节奏。 创新点在于首次系统性地对三维会话节奏（语速、句长、词汇密度）进行量化描述，并将这些度量直接映射到LLM生成与TTS朗读的在线控制策略，实现多维节奏的实时匹配。 技术手段包括实时语音转文本（Google Cloud Speech-to-Text）、词汇密度与句长统计（NLTK）、基于目标长度与密度的LLM生成（GPT‑5.4 mini）以及TTS语速调节（Google Cloud Text-to-Speech）。 使用了两大对话语料库（Portal Co‑op 与 Map Task）共54段双人任务对话（10,350句）以及11段来自 YouTube 的真实对话作为验证集，用以提取节奏基线并验证匹配效果。 通过在43名参与者的双人协作决策实验中，将节奏匹配机器人与非自适应基线进行对照，结果表明匹配机器人在感知会话节奏（d_z=0.78）、中断次数（p=0.002）和团队合作感知（d_z=0.37）上均显著优于基线，表明节奏匹配显著提升交互体验。 局限性包括样本量相对较小、仅在屏幕协作情境中验证、缺乏混合主动性与多模态反馈、以及节奏匹配仅为被动响应，未来需拓展到物理协作、分布式团队及更复杂情境下的自适应策略。

---

## 606. Detection of Moving Objects via an Event-based Camera and a Fast Steering Mirror

**arXiv ID:** 2612.13074 | [PDF](https://arxiv.org/pdf/2612.13074v1)

**作者:** Chathushka Ranasinghe `[一作]` (Singapore University of Technology and Design), U-Xuan Tan `[通讯]` (Singapore University of Technology and Design)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Computational Efficiency` `Time Series`

开发了一套实时 FSM‑驱动的运动补偿与移动目标检测流水线，利用固定事件相机在 FSM 进行视场扫描时对虚拟相机的旋转与平移进行闭式补偿，并通过动态阈值分割和网格聚类实现目标检测。 创新点在于：①利用 FSM 的倾斜角度直接构建虚拟相机模型，实现非线性闭式事件扭曲；②结合旋转与平移补偿两阶段的非线性映射；③在补偿后采用时域动态阈值分割与轻量级网格聚类，全部实现实时运行。 技术包括：事件相机（Prophesee VGA）、双轴 FSM（Optotune MR‑15‑30）、卡尔曼滤波平滑 FSM 角度、非线性事件扭曲公式、时间图像与动态阈值分割、基于网格的聚类算法、CPU 并行实现。 数据集：在室内实验环境下使用 Prophesee VGA 事件相机与 Optotune FSM 记录的多速度（慢/中/快）和多光照（低/中）序列；包括静态棋盘用于补偿评估和包含两个圆形移动目标的动态场景用于检测评估。 与两种事件优化基线（Mitrokhin et al.、Gallego et al.）对比，补偿后像素事件密度与 IWE 方差相近，但运行时间仅为 13 ms（vs 60–690 ms）。在检测任务中，补偿后背景误检率降低约 95%，流水线能够以 100 Hz 处理 50 ms 窗口，整体性能显著优于未补偿与基线方法。 局限性：仅在室内实验验证；室外长距离场景会出现深度平移残差、光照变化与校准误差导致补偿误差；网格聚类易合并相邻目标；相对运动小或极低光照下事件信噪比低，检测效果下降。

---

## 607. Kružkov-Entropy Training of Unsupervised Neural Finite-Volume Solvers for Scalar Conservation Laws

**arXiv ID:** 2612.13344 | [PDF](https://arxiv.org/pdf/2612.13344v1)

**作者:** Abdessamad El-Kabid `[一作]`, Benedetto Piccoli `[通讯]` (Rutgers University)

**关键词:** `Machine Learning` `Ordinary Differential Equation` `Time Series` `Physics Related`

提出了无监督的神经有限体积方法，并加入Kružkov熵惩罚以保证熵解。 通过引入单侧熵残差损失，使训练不再仅满足弱形式，而是倾向于熵解，并给出理论收敛与近似证明。 神经有限体积、Kružkov熵约束、弱残差训练、ReLU/SiLU网络、自动微分等技术。 使用一维LWR交通流的五种基本流（Greenshields、triangular、skewed、trapezoidal、Underwood）产生的Riemann与多分段初值。 与监督NFV、弱形式UNFV以及Godunov/WENO5比较，EUNFV在熵违规率显著下降、正TV增量降低，同时空间时间RMSE与最佳经典方法相当。 局限在于需人工投影保持物理域、训练成本较高、仅验证在一维标量问题，缺乏对更复杂系统、二维或多组元的评估。

---

## 608. OASIS: Multi-Modal Oblique-to-Aerial Synthesis via Latent Spatial Priors in VLMs

**arXiv ID:** 2612.13200 | [PDF](https://arxiv.org/pdf/2612.13200v1)

**作者:** Yifan Mo `[一作]` (University Of Science And Technology Of China), Ligang Liu `[通讯]` (University Of Science And Technology Of China)

**关键词:** `Graphics` `Generation` `Depth Estimation` `Segmentation` `Data Synthesis` `Transformer` `Vision Language Model` `Diffusion model` `Image` `Multimodality`

提出一种基于 VLM 的框架 OASIS，用于从单张倾斜视角图像生成顶视（航空） RGB、深度和语义布局，实现跨视角合成。 创新点在于：① 将 VLM 的潜在视觉 token 作为空间先验，通过 Latent Spatial Understanding 生成统一的 Spatial token；② 采用 DPT‑Diffusion 多模态解码器，结合跨注意力的 DPT 结构保持全局布局一致性，再用 diffusion head 恢复细节；③ 构建 200k 对齐的倾斜-航空数据集，提供密集多模态监督；④ 同时输出三模态结果，为后续 3D 重建提供丰富语义与几何信息。 核心技术包括 Qwen2.5‑VL 预训练模型、Plücker embedding 视角编码、Latent Spatial Understanding、跨注意力 Dense Prediction Transformer (DPT) 与基于 Ominicontrol 的 RGB/深度/语义 diffusion 头、以及自监督语义一致性损失。 使用 200,000 对 synthetic 与 real 场景数据集，Synthetic 子集来自 CityDreamer 与 InfinityGen 的三维城市生成，Real 子集由 OSM 与 Google Earth Studio 对齐得到，涵盖 RGB、深度、语义标签和相机参数。 与 Sharp、SVC、SkyDiffusion、GPT‑image‑2、AerialDiffusion、LVSM、LagerNVS 等基线对比，OASIS 在航空 RGB 生成上取得 PSNR 26.05、SSIM 0.908、LPIPS 0.136、KID 0.033，远超对手；在深度预测中 RMSE 2.27、Abs‑Rel 0.07，语义 mIoU 0.507、OA 0.891，显著优于基线。 局限性包括：① 对极端天气或复杂光照条件的鲁棒性未充分验证；② 需要大量预训练 VLM 与算力，部署成本高；③ 在完全未见城市或极大视角差异的情况下，性能下降仍需进一步提升。

---

## 609. Convergence of Gradient Descent for Wide Shallow Networks in an Inverse Wave Source Problem with Interior Observations

**arXiv ID:** 2612.12975 | [PDF](https://arxiv.org/pdf/2612.12975v1)

**作者:** Yuanyuan Li `[一作]` (Chinese University of Hong Kong), Longjun Wu `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Machine Learning` `Optimization` `Time Series` `Physics Related`

本文采用两网络实现逆源问题求解，分别用神经网络逼近波方程的解 u(x,t) 与源项 f(x)，并设计包含 PDE 残差、初/边值、内部观测以及高阶导数惩罚的正则化损失来恢复源项。 创新点在于首次给出逆源问题的全局优化收敛理论，证明在网络足够宽、步长适当时梯度下降可将经验损失收敛到零；同时将稳定性估计与能量估计融入损失，克服逆问题的病态。 技术手段为物理信息神经网络（PINN）框架，使用 RePU 或非多项式光滑激活函数；梯度下降/Adam 优化；并利用差分神经切线核（DNTK）进行理论分析。 实验数据采用二维正方形域 (0,1)^2，源项为 cos(πx1)+cos(πx2)，对应解 e^t(...); 内部观测加入 Gaussian 噪声；采样点 60 个内部、60 个边界、20 个时间点，总计 2400 点；同时实验不同子域 Ω_s 的形状。 比较结果显示：加入正则化后源恢复误差可降至 1% 左右；Adam 相比 GD 收敛更快；宽度对最终误差影响不显著；噪声水平升高会导致误差增加。 局限性包括缺乏泛化误差的理论上界；对噪声与测量子域的理论分析有限；实验仅在单一简单场景下验证，未覆盖更复杂几何或高维情形。

---

## 610. Universality of Support Transitions and Counting Laws for Sibson Mutual Information over the Peak-Constrained Scalar Gaussian Channel

**arXiv ID:** 2612.13487 | [PDF](https://arxiv.org/pdf/2612.13487v1)

**作者:** Luyao Fan `[一作]` (Shanghai Jiao Tong University), Jia Wang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Information Theory` `Physics Related`

研究峰值受限高斯信道在不同Sibson α‑互信息下的容量与最优输入分布，证明其唯一、有限离散且端点必占，阐明支持点数随幅度的阶梯跃迁、阈值曲线解析性，以及在高幅度下的计数定律和容量展开。 首次给出所有有限正α下的完整支持结构、阈值曲线的全局解析性质、计数定律的显式幂律与常数，以及高幅度下容量的精确展开和半线极限平衡方程。 采用Sibson互信息的变分法、核恒等式、Karlin多重性减小性质、解析延拓、半线极限均衡、秩移位行列式比较、反射布朗桥概率论以及局部傅里叶与高频分析等一系列高阶分析与概率工具。 无实验数据集，研究完全是理论推导与数学证明。 比较方式主要是与传统Shannon互信息、Smith定理及已知的低阶α结果对照，表明所得到的离散结构与阈值曲线在所有α下保持一致；性能指标为支持点数、容量近似及其导数的连续性与上跳跃性。 局限在于仅处理峰值约束的标量高斯信道，且高阶α的闭式容量仍未给出，模型假设的高幅度极限可能不适用于实际通信系统的有限功率情形。

---

## 611. Decision Models Are Fast but Lenient Judges

**arXiv ID:** 2612.12159 | [PDF](https://arxiv.org/pdf/2612.12159v1)

**作者:** Soham Dan `[一作]` (Scale AI), Xue `[通讯]`

**关键词:** `Artificial Intelligence` `Classification` `Large Language Model` `Prompt Engineering` `Supervised Fine-Tuning` `Text` `Benchmark`

研究决策模型（不产生推理链的分类模型）在自动评判模型答案（无参考答案）时的可靠性，比较其在多项选择答题与答案验证上的表现。 发现决策模型虽能在多项选择中选出正确答案，但在评判时常接受错误答案；阐明仅凭分类性能无法评估其判定质量；通过多种消融实验（重写提示、是否给出答案选项、去除推理步骤、是否提供参考答案）揭示模型偏向于“表面可信度”而非真正验证。 使用决策接口（OpenAI Decisions API、TypeSafe等）、决策训练、阈值调优、置信度分析、基准对比（基模型 vs 决策模型）等技术。 数据集包括 PlatinumBench（GSM8K、SVAMP、DROP、HotpotQA、SQuAD2.0、BBH 计数）共 802 条判定实例；BIG‑Bench Mistake（逻辑推理、多步算数等）共 1,255 条错误轨迹；以及公开模型 Qwen3.8‑27B 与其决策模型 Kev‑27B 的对比。 对比指标为：平衡准确率、AUROC、错误接受率、正确拒绝率、置信度分布和校准误差；结果显示决策模型的平衡准确率仅 70‑80%，远低于启发式思考模型（>90%），即使提高接受阈值也只能略微提升至 75‑80%；仅在提供参考答案时才可达到 95% 以上的性能。 局限性：缺乏参考答案时判定困难，阈值调优会导致真阳性下降；模型偏向表面可接受性，难以独立验证推理；对少数任务的通用性未作广泛测试；决策接口与基模型性能差异仍需进一步解析。

---

## 612. RoT-WAM: Refinement of Transitions for World-Action Models

**arXiv ID:** 2612.11791 | [PDF](https://arxiv.org/pdf/2612.11791v1)

**作者:** Chao Gao `[一作]`, Fan Zhou `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Diffusion model` `Flow-based Model` `Video`

提出 Refinement of Transitions (RoT) 机制，将预测信息与 WAM 政策的注意力耦合，在每一层动作专家中写入并读取 patch 对齐的过渡状态，并以 VAE 潜变量的变化为监督，显著提升分布外鲁棒性。 创新点在于：1) 在动作专家层面实现动作 token 对 patch 的写/读循环，形成动态的过渡状态；2) 通过注意力偏置将状态信息注入到动作-patch 注意力中；3) 用每个 patch 的潜变量变化作为监督目标，取代传统的 video 生成损失；4) 该设计不需要额外的 video roll‑out、外部视觉教师或未来变量，保持模型简洁。 技术手段包括：Mixture‑of‑Transformers（MoT）架构、Diffusion Transformer、VAE 作为潜变量编码器、跨层写读交互、注意力偏置、流匹配损失、以及单步/多步 denoising 推理。 数据集：LIBERO 与其变体 LIBERO‑Plus（含 10k 受扰动样本），RoboTwin 2.0（双手操控任务），以及在不同视觉 backbones（LingBot‑Video‑1.3B、Wan2.2‑TI2V‑5B）上的实验。 与匹配的 MoT‑WAM 基线直接对比，RoT‑WAM 在 LIBERO‑Plus 上提升约 5.0‑5.7 个百分点，C2R/ C2C 在 RoboTwin 上提升 4.3‑4.8 个百分点；单步 RoT‑WAM 在 LIBERO‑Plus 的性能已超过所有多步 MoT‑WAM，且延迟低 12‑39%；在 Wan2.2 backbones 上亦提升约 5.4 点。整体显示 RoT‑WAM 在鲁棒性、准确率和效率上均优于传统方法。 局限性：实验仅在仿真环境中完成，部分 ablation 仅用单一随机种子；未在真实机器人上验证接触密集任务的性能；预测的变化在接触前主要集中在机器人本体，尚未验证对对象运动的准确性。

---

## 613. Global Exponential Stabilization of the Unicycle Tractor-Trailer in Polar Coordinates

**arXiv ID:** 2612.12263 | [PDF](https://arxiv.org/pdf/2612.12263v1)

**作者:** Velimir Todorovski `[一作]` (University of California San Diego), Miroslav Krstic `[通讯]` (University of California San Diego)

**关键词:** `Robotics` `Autonomous Driving` `Ordinary Differential Equation`

设计了一种基于极坐标范围归一化和回退法的平滑反馈控制器，实现了单轮式拖车组合的泊车过程 创新点在于利用极坐标的范围归一化坐标剖分出非线性严格反馈结构，突破布罗克特阻碍，得到全局指数输出稳定性与近乎全局指数吸引性，并通过回退法实现无跳变、无不连续的闭环控制 采用极坐标与范围归一化坐标、回退法（backstepping）、控制Lyapunov函数与小控制性质证明 未使用公开数据集，实验仅在仿真平台上进行，初始状态取如 (-3,0.5,0,0) 等多种配置 与已有的时变反馈或向量场法等方法相比，本控制器在保持无铰链折叠、平滑前进运动的同时实现了全局指数收敛，仿真显示轨迹平滑且控制输入随状态指数衰减 局限性：控制律需要已知拖杆长度且不对输入约束做限制；在极限点（拖车正对目标点）时极坐标失效；实现需测量拖车位置或至少使用拖车后轴坐标，且不具备对未知拖杆长度的自适应性

---

## 614. TAP3R: Temporal Annealing of Pacing for Recurrent 3D Reconstruction

**arXiv ID:** 2612.12180 | [PDF](https://arxiv.org/pdf/2612.12180v1)

**作者:** Yichuan Deng `[一作]` (University of Washington), Linda Shapiro `[通讯]` (University of Washington)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Simultaneous Localization and Mapping` `Video` `Point Cloud`

设计了一种无训练的实时3D重建方法TAP3R，结合基于序列长度的写率退火的慢状态与自适应快状态，实现长序列轨迹精度与局部跟踪的平衡。 引入序列长度驱动的写率退火调度，证明整体写率对长序列更重要，并将快慢状态融合与旋转一致性门结合，提供可插拔的写率退火方案。 使用固定尺寸隐状态、时间写率退火函数、差异自适应快状态写入、基于相对运动的门控姿态融合，以及共享冻结的CUT3R解码器。 在ScanNet++、TUM RGB‑D（动态与静态）、ARKitScenes、7‑Scenes、NRGBD、Sintel、KITTI、Bonn等多种室内及部分户外数据集上进行评估。 与TTT3R、ReCal3R、FILT3R、TTSA3R等基线相比，TAP3R在ScanNet++长序列上将ATE从1.070m降至0.225m，旋转RPE从2.246°降至0.658°；整体在多数据集上的平均ATE为0.0955m，显著优于所有对照方法；退火插件同样能提升其他门控策略。 目前主要在室内序列表现突出，户外或快速动态场景下仍需进一步验证；需要先行校准退火参数，且快慢状态融合在极端快速运动时仍可能产生误差。

---

## 615. LLM Evaluation Discrepancies and How to Prevent Them

**arXiv ID:** 2612.11906 | [PDF](https://arxiv.org/pdf/2612.11906v1)

**作者:** Stylianos Psychias `[一作]` (University of Zurich), Andrianos Michail `[通讯]` (University of Zurich)

**关键词:** `Software Engineering` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文对12个公开来源共46,559条评测记录进行了整理与审计，量化了缺失的评测元数据，并基于此提出了EvalSpec最小可比性规范。 创新点在于首次系统评估公开评测记录的完整性，揭示评测模式、提示格式、温度等关键字段的缺失导致的分数差异，并提出一套可行的最小记录规范。 使用的技术包括扩展的Every Eval Ever（EEE）模式、LLM辅助提取与校验、统计方差分析（ANOVA、η²）以及对LLM推理和提示格式的对照实验。 使用的数据集涵盖12个来源共7,398个模型、1,954个基准，其中控制实验使用GSM8K、BBH、MMLU、ARC-Challenge等公共基准。 通过跨来源对比与实验评估，发现提示格式解释约27%分数方差，温度低于1%，而shot count对某些基准几乎无影响，表明记录完整性对可比性至关重要。 主要局限在于元数据覆盖估计可能偏高或偏低，名称归一化误差、过度依赖单一平台（OLv2）以及受限的实验规模和验证缺失，EvalSpec仍未在实际数据中得到完整满足。

---

## 616. A Non-Visual, Ego-Centric Predictive World Model for RoboCup Soccer Games

**arXiv ID:** 2612.13376 | [PDF](https://arxiv.org/pdf/2612.13376v1)

**作者:** Francesco Petri `[一作]`, Aldo Gangemi `[通讯]`

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `World Model` `Transformer` `Video` `Time Series` `Sequential`

构建了一种轻量级、基于Cartesian坐标的自我中心预测世界模型，用于RoboCup足球比赛中的实时决策 创新点在于：①只使用坐标信息而非原始图像，显著降低模型参数和计算需求；②采用视频检测与机器人日志的融合数据集，弥补各自不足；③提出适用于坐标数据的分辨率自适应分词与Transformer架构 使用了Transformer序列模型（4.58M参数），自适应分词策略，线性分配算法（Jonker–Volgenant）进行视频/日志轨迹匹配 基于16场RoboCup比赛（8场NAO机器人，8场Booster K1机器人）的综合数据集，融合视频检测和机器人日志的轨迹数据 在10场比赛训练、6场测试的设置下，单步预测平均误差低于1米（NAO 934.6mm，K1 751.5mm），多步预测误差随时间递增，模型已在不同机器人和战术上展现一定泛化能力 局限性包括：模型对训练数据过拟合导致误差上升；依赖高精度检测与日志，迁移到缺乏此类数据的环境受限；未针对长时序预测进行优化

---

## 617. Heimdal: A PII Masking Model That Outperforms OpenAI's Privacy Filter and GLiNER2

**arXiv ID:** 2612.13614 | [PDF](https://arxiv.org/pdf/2612.13614v1)

**作者:** Umair Mehmood Imam `[一作]` `[通讯]` (Bineric AI), Umair Mehmood Imam (Bineric AI)

**关键词:** `Computation and Language` `Safty and Privacy` `Transformer` `Text` `Benchmark`

开发了 Bineric Heimdal——一款覆盖 25 种欧洲语言的 PII 掩码模型，并提供 API 供任何 LLM 调用，在文本被送入 LLM 前进行掩码，返回时再恢复真实值。 创新点包括：在 13 种 REDACT 语言中实现最低字符泄漏（7.9%）并在自研 Norwegian benchmark nor-check 上达到 1.8%；首次将个人地点（home/workplace）作为独立标签处理；提出公平评估协议和新 benchmark，确保与 OpenAI privacy-filter、GLiNER2、bardsai 等模型直接可比。 技术方法：基于 Transformer 的多语言 PII 检测与掩码 pipeline；使用预训练语言模型做实体识别，结合自定义正则/规则；提供 placeholder 生成与映射机制；采用 Bootstrap 置信区间评估性能。 使用的数据集：REDACT（13 语言、100 文档/语言），Gretel multilingual（7 语言、150 文档/语言），nor-check（200 维京文档，覆盖 Bokmål、Nynorsk、混合），以及 11 种未覆盖的语言作为 in‑distribution sanity check。 比较方法：对每个模型在同一测试集上计算字符泄漏、实体泄漏、完整清洁文档比例和关键标识符遗漏；通过配对 Bootstrap 计算差异的 95% 置信区间；结果显示 Bineric 0.3.0 在大多数指标上优于 OpenAI privacy-filter、GLiNER2、bardsai v1/v3、tabularis；在 Gretel English 上 bardsai v3 领先。 局限性：所有 benchmark 均为合成数据，未包含真实用户数据；nor-check 受作者标注准则影响，可能偏向自家模型；未覆盖爱尔兰语、马耳他语、冰岛语；对某些实体如非 IBAN 账号、特定国家身份证号的检测仍存在误漏；模型权重未公开，需通过 Bineric API 使用。

---

## 618. Constraining Autoregressive Language Models to Attested Token Transitions with a Corpus-Built Graph

**arXiv ID:** 2612.12206 | [PDF](https://arxiv.org/pdf/2612.12206v1)

**作者:** Ping Chen `[一作]` (University of Massachusetts Boston), Wei Ding `[通讯]` (University of Massachusetts Boston)

**关键词:** `Computation and Language` `Generation` `Transformer` `Graph Neural Network` `Text`

构建并利用Token‑Merged Graph（TMG）对有限语料库进行自回归语言建模，并在初始化、训练和解码中嵌入该图，实现可检验的局部生成约束。 创新点在于将大规模语料的词对出现结构以图形式外部化，分离上下文排名与可接受后继的显式约束，同时通过图卷积预训练、支持掩码和词片 trie 实现高效集成。 技术包括Transformer自回归解码器、图卷积网络预训练、基于TMG的支持掩码、词片 trie 交叉约束以及覆盖感知评估。 数据集包括 Penn Treebank、WikiText‑2、WikiText‑103 以及约1.3 B词的 BookCorpus，用于图构建与模型训练。 通过与无约束、随机初始化、window‑1 word2vec 等对照实验，以及在三种数据集上 93–136 M 参数模型的覆盖约束下的困惑度（PPL 约 11–14）证明方法优于传统基线。 局限性包括仅在英语有限语料上验证、对大规模预训练或跨域迁移的适用性未知、需要手动管理图与 trie 的更新、以及在分布式偏移时仍需覆盖率保障。

---

## 619. Orbit-Aware Spatial Modeling for Satellite Networks: From Points to Orbits

**arXiv ID:** 2612.11793 | [PDF](https://arxiv.org/pdf/2612.11793v1)

**作者:** Chang-Sik Choi `[一作]` `[通讯]` (KAIST), Chang-Sik Choi (KAIST)

**关键词:** `Networking and Internet Architecture` `Tabular`

提出了一种结合随机与确定轨道结构的卫星网络建模框架，允许根据度量需求选择Cox模型、Walker模型或两者混合； 创新点在于将轨道支持信息作为可调节参数引入，形成从完全随机到完全确定的建模连续体，并用Walker卫星分数η统一描述混合部署； 采用随机几何（Cox、Walker点过程）、仿真传播（SGP4）、统计分析（可视卫星数、切换率、路由成功率）等技术； 使用公开星座数据（Starlink与OneWeb 2026年公开轨道元素）以及BPP、PPP等基线模型； 通过与匹配的PPP/BPP基线和实际星座传播结果比较，发现保留轨道支持能显著降低可视卫星数误差（≈1%），混合模型能分离同轨与跨轨切换率，路由成功率可通过空间平均代替长时域仿真； 局限性包括未考虑实际轨道动态（预cession、拖曳、机动）、频谱/调度等操作标记，且混合模型假设不同运营商的相对几何可随机化，真实系统中可能存在协同或约束。

---

## 620. The Stearns--Hunt Barrier for the Exact Time-Optimal $k$-Server Problem on Weighted Stars

**arXiv ID:** 2612.13201 | [PDF](https://arxiv.org/pdf/2612.13201v1)

**作者:** Roman Feldman `[一作]` `[通讯]` (Moscow Institute of Physics and Technology), Roman Feldman (Moscow Institute of Physics and Technology)

**关键词:** `Data Structures and Algorithms`

研究时间最优k-服务器问题在加权星形图上的离散决策问题。 证明若Stearns–Hunt假设成立，则该问题无法在多项式时间内得到精确解。 采用从3‑SAT归约、约束系统编码、树状逻辑层次构造和步长成本分析等技术。 本文不涉及实验数据，所有结论均基于理论构造。 通过构造与3‑SAT的多项式时间归约，若存在多项式解将导致Stearns–Hunt假设失效，表明算法性能无法优于指数级。 仅针对确定性精确算法给出下界，未讨论近似或随机化方法。

---

## 621. Not All Audio Counts: Diagnosing and Mitigating the Speech-Nonspeech Gap in Large Audio-Language Models

**arXiv ID:** 2612.13543 | [PDF](https://arxiv.org/pdf/2612.13543v1)

**作者:** Ziqi Wang `[一作]` (Rutgers University), Yujun Cai `[通讯]` (Southeast University)

**关键词:** `Sound` `Recognition` `Transformer` `Large Language Model` `Audio` `Multimodality` `Benchmark`

研究了大型音频语言模型在语音与非语音（音乐、声音）任务中的利用差距，并通过机制分析与瓶颈定位提出了针对性适配方法。 发现音频信息在编码后可解码，但在语言模型处理过程中出现不同瓶颈；基于LoRA的早晚层适配与诊断引导训练的瓶颈定向适配（BTA）能够显著提升非语音音频利用。 采用线性探针、激活补丁、音频knockout、LoRA参数适配以及诊断引导损失等技术进行机制分析与模型调优。 使用MMAR、MMAU-Pro、多选音频问答数据集以及跨任务评估集AIR‑Bench。 与LoRA、MSG、MATA、AAD等基线相比，BTA在非语音准确率和音频贡献上分别提升约7.0%与3.9个百分点，仅使用43–55%的可训练参数，整体性能显著优于对照方法。 对跨任务泛化仍有限，音乐提升相对较弱，且未针对多源音频或视听联合推理进行扩展。

---

## 622. Embodied Veto for Vision-Language-Action Policies: Training-Free Runtime Subtask Selection via Low-Level Trajectory Previews

**arXiv ID:** 2612.12911 | [PDF](https://arxiv.org/pdf/2612.12911v1)

**作者:** Junn Jeh Tee `[一作]` (Tsinghua University), Chun Yuan `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Video` `Text` `Multimodality`

提出一种名为 Embodied Veto 的训练‑免费包装器，利用冻结的视觉‑语言‑动作 (VLA) 策略在运行时通过短期轨迹预览来判断子任务是否可行，并在必要时切换子任务； 创新点在于直接使用 VLA 策略自身生成的动作片段进行预览，避免了额外的可行性模型或联合规划，且通过阈值裁决实现低成本的子任务选择； 技术包括：VLA 生成的动作片段映射为末端执行器轨迹，基于填充盒子的几何代价计算与阈值比较，Hard Selection（首选）与 Stratified Particles 等两种预览‑决策变体； 实验使用三套模拟基准：LIBERO‑90、LIBERO‑Goal 和 CALVIN，结合各自对应的 VLA 模型（Fine‑tuned , SmolVLA, X‑VLA）以及人工或摄像头估计的障碍物盒子； 与多种基线（Blind Replan、SayCan‑style、Hi Robot‑style、BayesFP、几何评分等）对比，Hard Selection 的干净成功率在 0.73–0.86 范围内显著高于盲切换、VLM 规划器（即使使用 72B 规模模型）以及仅靠动作指导的策略； 局限性包括：全部实验仅在仿真环境中完成，未验证真实机器人；依赖固定数量（3–5）且可解释的子任务指令；对实时摄像头检测的误差敏感，且在障碍物较少或切换较晚时收益有限；

---

## 623. Decision Models on Bengali: Accuracy, Calibration and Robustness to Romanization

**arXiv ID:** 2612.11745 | [PDF](https://arxiv.org/pdf/2612.11745v1)

**作者:** Ismail Hossain Polas `[一作]` `[通讯]` (Jahangirnagar University), Ismail Hossain Polas (Jahangirnagar University)

**关键词:** `Computation and Language` `Classification` `Transformer` `Large Language Model` `Text` `Benchmark`

本文针对孟加拉语零样本决策模型进行基准测试，评估其准确性、校准性以及对罗马化文本的鲁棒性。 创新点在于首次在孟加拉语上同时比较多种决策模型、引入自然拼写与本土手写罗马化对模型一致性的测量，并提供公开可复现的实验框架。 采用了决策模型（Jev、Laya‑multilingual、laya‑bangla、d3 系列、Kev、Julia‑1、Gemma‑4‑E4B）及其温度校准方法，并对规则罗马化、语料库式和原生拼写进行对比。 实验数据来源于五个任务数据集（Belebele、SIB‑200、XNLI‑bn、MASSIVE、SentNoB）以及 10,000 条由母语者手写的 Dakshina 罗马化句子。 结果显示 Jev 在所有任务中表现最佳，开放模型在孟加拉文字下仅相差数个百分点；规则罗马化平均降低 5–10% 准确率，而本土罗马化的下降幅度更小；温度校准显著降低 ECE。 局限性包括 Dakshina 仅无标签单问句，无法验证对标注任务的真实影响；部分模型未覆盖完整任务集；SentNoB 训练集重叠及大小不一；以及对日常打字习惯的代表性不足。

---

## 624. TDSL: Text-Guided Dual-Stream Learning with CLIP for Generalized Multimodal Face Anti-Spoofing

**arXiv ID:** 2612.12860 | [PDF](https://arxiv.org/pdf/2612.12860v1)

**作者:** Qingyong Chi `[一作]` (Shenzhen University), Zitong Yu `[通讯]` (Great Bay University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Safty and Privacy` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Benchmark`

本文提出了一种基于CLIP的文本引导双流学习框架（TDSL），通过同时利用类别标记和补丁级信息实现多模态人脸防欺骗的跨域泛化。 创新点在于将文本信息与视觉类标记进行对齐（CTA）并在补丁层使用文本引导注意力（PAB），从而融合全局语义与细粒度伪造痕迹。 主要技术包括CLIP视觉与文本编码器、U形文本-图像对齐模块（U-TIA）、Patch Attention Block以及多头自注意力与MLP的融合加权策略。 实验使用四个多模态防欺骗基准数据集：CASIA‑CeFA、PADISI‑Face、CASIA‑SURF 与 WMCA。 与多种单模态和多模态基准（如SSDg、SSAN、MMDG++等）对比，TDSL在完整模态、缺失模态与有限源域三种评测协议下均实现了最低HTER（如完整模态平均6.87%）和最高AUC（如完整模态97.59%），显著优于现有方法。 局限性包括对手工预定义文本描述的依赖、在高模糊或极端域移时补丁特征易受噪声影响，以及推理时无标签的特征融合可能在高度模糊场景下不足。

---

## 625. Saliency-Constrained Feature-domain Unfolding Network for Infrared-Visible Image Fusion

**arXiv ID:** 2612.12699 | [PDF](https://arxiv.org/pdf/2612.12699v1)

**作者:** Xue Wang `[一作]` (Nanyang Normal University), Zheng Guan `[通讯]` (Yunnan University)

**关键词:** `Computer Vision and Pattern Recognition` `Convolutional Neural Network` `Multimodality`

提出了一种基于特征域低秩分解与显著性约束的深度展开网络（SCUN），用于红外-可见图像融合。 创新点在于将低秩结构、稀疏细节与跨模态显著性残差统一写入同一优化模型，并通过 ADMM 展开得到可解释的三模块网络（低秩分解器、细节保持器、显著性约束求解器），同时设计了自适应门控 MS‑SSIM 损失动态调节结构一致性。 采用 ADMM、低秩核范数、稀疏 l1 范数、梯度约束、残差约束、可学习的步长与阈值，以及门控多尺度结构相似损失；网络结构通过卷积实现变量更新。 训练使用 RoadScene 数据集（180 对），测试在四个公开数据集：TNO、MSRS、M^3FD、LLVIP，此外在降噪场景下还做了雨、雾模拟评估。 与 10 种现有融合方法（AUIF、LRRNet、DDBFusion 等）在 EN、SF、SD、CC、SCD、VIFF 六大指标上均排名第一，且在 LLVIP 与 M^3FD 的目标检测任务中显著提升 mAP，证明了融合质量与下游任务的双重优势。 局限性包括：网络参数量和训练时间相对较大，对极端极光或完全相似模态的显著性约束可能失效；当前仅验证在红外-可见两模态，未探索多模态或其他传感器的推广。

---

## 626. Backpropagation-Free Local Unsupervised Learning on Recurrent Neural Circuits

**arXiv ID:** 2612.12218 | [PDF](https://arxiv.org/pdf/2612.12218v1)

**作者:** Taisuke Katayose `[一作]` `[通讯]`, Taisuke Katayose

**关键词:** `Machine Learning` `Representation Learning` `Optimization` `Recurrent Neural Network` `Time Series` `Sequential`

提出一种基于局部一跳更新的无监督学习架构，能在任意双向循环神经网络中工作，无需反向传播、Softmax、模型采样或标签。 核心创新在于将循环图的概率密度估计通过因果延迟转为全局归一化、利用变分自由能进行1‑hop局部分解，并在同一局部梯度下降框架下实现推理与学习。 技术手段包括因果概率建模、变分自由能（ELBO）分解、时间尺度分离的局部梯度下降、采样自由的二次上界以及在线常数内存推断。 示例实验使用合成的4维正弦波时序（无真实公开数据集）。 与传统模型的比较通过在该合成序列上展示预测误差和重建误差，结果表明在无标签、O(1)内存的条件下能快速收敛并实现与基准持久预测相比显著更低的误差。 局限性在于缺乏在真实多模态数据集上的验证、对大规模网络的收敛与局部最优风险尚未充分研究，以及对不同分布假设的灵活性和实现细节的进一步优化仍需探索。

---

## 627. A Randomized Framework for Validating Benchmark Contamination Claims

**arXiv ID:** 2612.13256 | [PDF](https://arxiv.org/pdf/2612.13256v1)

**作者:** Amine Lbath `[一作]` (Universite Grenoble Alpes), Massih-Reza Amini `[通讯]` (Universite Grenoble Alpes)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Text` `Benchmark`

提出一种名为 trace 的随机化实验框架，通过训练两份相同配置的模型并随机将基准测试题目投射给其中一份来直接测量模型对已曝光项目的保留与评分提升。 创新点在于：1) 用随机分配的“同卵兄弟”设计使得未曝光时的得分成为可观测的基线；2) 将保留（retention）与评分膨胀（inflation）拆分，可作为评估污染审计准确性的“黄金标准”；3) 对多种公开模型和基准进行系统实验，验证保留与膨胀随曝光剂量（dose）的关系。 主要技术包括：随机化实验设计、两模型并行训练、对每题的保留（token log‑prob差）和准确率差的计算、t 置信区间评估、以及对多种审计方法（Membership, Likelihood, Twin）进行基准测试。 使用了两大公开基准：GSM8K（数学推理题）和 MMLU‑Pro（多项选择知识测试），以及包含 366+600+300+400 条样本的实验集；还在 5 个公开模型（Qwen3‑4B、SmolLM3‑3B、Granite‑4.1‑8B、Granite‑4.1‑3B、OLMo‑3‑7B）上验证。 对照标准模型与同卵兄弟模型，测得保留与评分提升随曝光剂量从 4→16→64 增大；在高剂量下模型显著使用已保留内容，提升可达 18 分；在低剂量下保留可测但评分提升几乎为零。对现有审计方法的实验表明：Likelihood 审计往往高估膨胀；Accuracy‑gap（公有 vs 重新实例化）为膨胀的下界。实验结果展示了不同模型与剂量下的性能差异，并为审计者给出了可量化的基线与噪声阈值。 限制包括：1) 仅评估在公开训练后追加曝光的效果，无法直接衡量预训练阶段已包含的曝光；2) 依赖于同卵兄弟的训练可行性，对大规模模型成本高昂；3) 只针对两类基准，尚需验证在更广泛任务上的适用性；4) 结果受随机分配和复现次数的影响，需多次实验以降低方差。

---

## 628. LabEvolve: Evidence-Driven Program Evolution for Quantum Circuit Compilation

**arXiv ID:** 2612.12168 | [PDF](https://arxiv.org/pdf/2612.12168v1)

**作者:** Jinghong Hu `[一作]` (University of Kentucky), A. B. Siddique `[通讯]`

**关键词:** `Machine Learning` `Optimization` `Transformer` `Large Language Model` `Physics Related`

本文提出一种基于证据驱动的程序进化框架，用于在量子编译等工程优化问题中在限定时间内自动生成高质量程序。 创新点在于：①利用诊断测量（运行时、种子方差、问题族滞后）制定搜索决策；②采用配对统计检验严格判定新程序是否优于旧程序；③设置范式和重组轮次，在进展停滞时切换搜索策略。 技术方法包括大型语言模型（LLM）作为导演与研究者、规则化控制器、工具驱动的实验环境、配对t检验与统计阈值，以及基于问题族的补偿性评估。 使用了3,168个量子编译实例（A–D四类）以及在线装箱（OBP）和旅行商（TSP）两类经典任务，所有实例均划分为固定的训练、验证、测试集合并配有验证器与参考结果。 在统一30M成本预算与相同LLM模型下，与ShinkaEvolve、GEPA、AIRA-dojo等三大框架比较，本文框架在四项任务中均获得最高测试损失下降，并在三项任务上实现统计显著提升；同时每提交候选程序的平均测试损失下降速度最高。 局限性包括：仅报告单次搜索结果，未评估跨运行方差；缺乏消融实验验证各组件效能；使用单一LLM，未探索多模型协作；量子编译任务仅计门数，未考量真实硬件执行或容错性能；参考结果基于60秒跑时不一定最优；测试集仅来自训练族，未验证分布漂移。

---

## 629. FOVIS: FOveated VISion for Ultra-High-Resolution Remote Sensing Reasoning

**arXiv ID:** 2612.13625 | [PDF](https://arxiv.org/pdf/2612.13625v1)

**作者:** Yunqi Zhou `[一作]` (Central University of Finance and Economics), Jing Li `[通讯]` (East China Normal University)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

提出了 FOVIS 框架，利用 Foveated Attention 和 Foveal Routing 在超高分辨率遥感图像中实现原生的选择性计算，专门用于视觉问答。 创新点在于将稀疏且分散的视觉证据直接融入模型内部，通过结合内容相关性（affinity）和问题意图（intent-guided）评分的双重路由机制，避免了传统的“先丢弃”或“后期细化”方法。 使用技术包括 Qwen3‑VL‑8B‑Instruct 作为基础模型，LoRA 微调，Foveated Attention（在选定块内执行精确注意力），Foveal Routing（基于 2D 空间块的 affinity 与 intent 分数组合），FlashAttention 变长实现，2D 空间块划分，RoPE 预处理等。 训练数据为 HighRS‑VQA 与 SuperRS‑VQA；评估数据包含 MME‑RealWorld‑RS、LRS‑VQA、XLRS‑Bench 以及新构建的 R3‑VQA（约 2K 题目，5 种推理类型）。 与 GPT‑4o、Gemini‑Pro、Claude‑Sonnet、LLaVA‑OV‑7B、Qwen‑2.5‑VL‑7B、InternVL‑3‑8B、GeoChat、VHM、GeoLLaVA‑8K、UHR‑BAT、ZoomSearch、WeaveEarth、ZoomEarth 等多种基线比较，FOVIS 在四个基准上均名列第一，分别达到 57.9%、34.1%、59.7% 与 56.7% 的准确率，四基准平均提升 18.7% 相对基线，并在推理时间上略快（4.87 s/img vs 4.97 s/img）。 局限性包括：仍主要针对遥感 VQA 任务，未验证在其他多模态领域的通用性；块划分与路由参数的选择可能对极细粒度证据的捕获产生影响；依赖 Qwen3‑VL‑8B 的预训练权重，训练成本较高；在更高分辨率或更大图像尺寸下的可扩展性尚待进一步评估。

---

## 630. VideoFS: Agentic Long-Form Video Understanding via File-System Workspaces

**arXiv ID:** 2612.12509 | [PDF](https://arxiv.org/pdf/2612.12509v1)

**作者:** Zetong Zhao `[一作]` (University of Science and Technology of China), Licheng Zhang `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Transformer` `Large Language Model` `Vision Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Video` `Text`

提出 VideoFS，将长视频转换为时间组织的纯文本文件系统工作区，让语言模型通过文本搜索定位证据并在需要时检索原始帧进行视觉验证，形成迭代式的证据获取流程。 创新点在于：1) 采用文件系统工作区以低成本覆盖整段视频；2) 为每个文本片段赋予时间地址，使文本定位可直接映射到原视频帧；3) 结合文本搜索与视觉验证的双层证据路径，既节省计算成本又保证精度。 技术包括：视频分段（60秒级别）与字幕/自动字幕生成；基于 VLM 的视频片段描述生成；基于文件系统的文本检索与读取工具；视觉验证工具（帧采样与高分辨率帧检索）；多步思考-行动循环的 agent 框架；统一的工具和模型后端（Qwen3-VL-Embedding-8B 等）。 使用的数据集包括 Video-MME v2（800 视频，3,200 问题，长视频子集 152 视频）和 LVBench（103 视频，525 问题的子集 35 视频）；并在无字幕与有字幕两种设置下进行评估。 在与三种 backbone（GPT‑5‑mini、Qwen3‑VL‑235B、Qwen3‑VL‑30B）及多种基线（Direct, VideoAgent, DrVideo, VideoTree, DVD, VideoSeek, EGAgent）对比中，VideoFS 在无字幕长视频子集下准确率与 DVD 仅相差 0.8 点，在 LVBench 上领先 8.4 点；在整体 Video‑MME v2 上与 DVD 差距约 1.3 点。其在线推理时间约为 DVD 的 1/3，离线构建时间也更短。 限制包括：1) 仅依赖预先生成的通用字幕/描述，可能缺失关键信息；2) 对于完全缺失的时间标记（如比分跳过）仍需手动或更宽泛的视觉搜索；3) 文件系统方式在极长视频或高帧率场景下仍需验证可扩展性；4) 需要统一的后端工具与模型，跨模型迁移仍有挑战。

---

## 631. Uncertainty or Learned Correlation? Training-Specific Feature Associations Shape Predicted Uncertainty

**arXiv ID:** 2612.12111 | [PDF](https://arxiv.org/pdf/2612.12111v1)

**作者:** Ciaran Bench `[一作]` (National Physical Laboratory), Philip Aston `[通讯]` (National Physical Laboratory)

**关键词:** `Machine Learning` `Convolutional Neural Network` `Time Series` `Biomedical Data`

在血压回归任务中，作者通过在训练中对同一特征进行不同关联（与噪声标签共现、无关或平衡）来评估其对不确定性估计的影响，并在测试时使用LED特征进行干预。 创新点在于提出了针对训练中特征关联对不确定性估计的系统性干预评估方法，揭示了不确定性不只是任务难度的度量，而是可被训练数据中的关联所塑造。 使用了基于高斯负对数似然的多任务回归模型（ResNet18），输出均值与标准差，采用GNLL训练并通过dropout等正则化。 实验数据集为VitalDB的预处理PPG片段（10s，125Hz），包含SBP/DBP标签。 通过在同一测试样本上分别施加LED与不施加LED，计算不确定性和MAE的差异来比较；结果显示LED与噪声共现时不确定性提升最大，平衡时差异微小，表明不确定性对训练关联高度敏感，性能并未出现明显提升。 局限性包括仅在单一任务、单一数据集、单一网络结构和单一UQ方法下验证；LED特征为人工合成，难以代表真实噪声；未探讨更复杂的模型或更真实的干预。

---

## 632. What Actually Matters in Parameter-Efficient Fine-Tuning? Scale and Placement Dominate Method and Precision Under a Consumer-GPU Budget

**arXiv ID:** 2612.11733 | [PDF](https://arxiv.org/pdf/2612.11733v1)

**作者:** Kanak Anil Malpani `[一作]` `[通讯]` (National Institute of Technology Tiruchirappalli), Kanak Anil Malpani (National Institute of Technology Tiruchirappalli)

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

在单卡消费级GPU上统一实验预算，系统评估六种 PEFT 方法（LoRA、QLoRA、DoRA、PiSSA、LoftQ、AdaLoRA）对三大模型（Qwen2.5‑1.5B/7B、Llama‑3‑8B）在两项数学推理基准（GSM8K、MATH）下的表现，量化四项决策（基模规模、适配器放置、方法、秩、权重精度）对准确率与 VRAM 的影响。 提出按效果大小与每 GB VRAM 回报对决策进行排序的层级，证明 4‑bit 量化是实现更大基模的关键步骤；使用 Holm‑Bonferroni 校正的多重比较与功效分析，厘清了单次跑实验的统计不可靠性，并首次在同一实验框架下给出方法排序 PiSSA > DoRA > LoRA ≈ AdaLoRA ≈ LoftQ > QLoRA。 采用基于 LoRA 的参数化，结合 NF4 4‑bit 量化、双重量化、PagedAdamW、α/r 与 rsLoRA 缩放、PiSSA 频谱初始化、DoRA 方向‑幅值分离、AdaLoRA 动态秩分配；利用 PyTorch‑2.2、CUDA 12.1、FlashAttention‑2，在 RTX 4060/4090 上测量峰值 VRAM、吞吐量与能耗。 训练使用 MetaMathQA 子集（前 100k 条），评估使用 GSM8K（1,319 题）与 MATH（5,000 题）两套零样本推理基准，采用 greedy 解码与 exact‑match 分数。 在同一超参、三次种子、三代训练后对每种方法、模型、基模规模与精度进行 Welch t‑检验与 Holm 校正；发现基模规模 +12.10 点、适配器放置 +5.80 点、方法 +2.20 点、秩 +1.70 点、精度 +0.80 点；在 8 GB 预算下，4‑bit 7B 适配可击败 1.5B 原始模型 9.10 点，表明量化是“开关”，而不是折衷。 实验仅限单一任务家族、单一预算且无 per‑method 调优；仅使用三次种子导致检测效应受限；未记录收敛曲线或检查点选择；仅在 1.5B 上测得放置与秩提升；单注释者的错误分类缺乏一致性；部分方法的运行时开销未测；适配器与精度差异小，超出统计可辨识阈值时仅视为描述。

---

## 633. Ambient Scribing as a Contrast Agent for Clinical Documentation

**arXiv ID:** 2612.13360 | [PDF](https://arxiv.org/pdf/2612.13360v1)

**作者:** Naren Akash `[一作]` (AIG Hospitals), D. Nageshwar Reddy `[通讯]` (AIG Hospitals)

**关键词:** `Human-Computer Interaction` `Electronic Health Records` `Transformer` `Large Language Model` `Audio` `Text` `Multimodality`

在印度两家三级医院部署了支持十一种语言的环境医疗抄写系统，收集并分析了134名医生在18周内共8,818次门诊记录的使用情况与访谈。 创新点在于将环境抄写视为诊断文档过程的对比剂，揭示系统对记录来源、工作分布与医生行为的影响，并提出针对多源信息、语义来源追踪等设计建议。 技术上使用语音识别、多语言生成式语言模型、代码混合识别以及自定义的“Ambient Scribe”框架。 数据集为18周内的8,818次门诊录音、对应的生成草稿、医生访谈文本以及使用日志。 通过对比医生生成的草稿与手工记录的编辑差异，以及对系统使用频率与节省时间的定性评估，发现对高量门诊的医生可节省时间，低量医生则反而增加工作。 局限性包括样本仅限于两家医院的医生，缺乏患者视角，评估主要为定性，且系统未覆盖所有信息来源，导致部分重要信息未被自动捕获。

---

## 634. Full-scale modeling of ballasted bridge tracks under combined vibratory and thermal loading

**arXiv ID:** 2612.13311 | [PDF](https://arxiv.org/pdf/2612.13311v1)

**作者:** Kajol Kulkarni `[一作]` (Friedrich-Alexander-Universität Erlangen-Nürnberg), Harald Köstler `[通讯]` (Bundesanstalt für Materialforschung und -prüfung)

**关键词:** `Computational Engineering, Finance, and Science` `Time Series` `Physics Related`

建立并验证了GPU加速的全尺度离散单元-多体模型，模拟桥梁轨道在振动与热压载荷下的睡垫和砂砾行为。 ① 将81个睡垫、约130万颗粒与连续钢轨多体耦合；② 用滚动阻尼球形粒子近似真实砾石并验证对轨道位移的影响；③ 通过初始弯曲误差和桥梁振动实现热压与振动耦合。 离散单元方法（DEM）、多体动力学、共旋Euler‑Bernoulli梁连杆、GPU加速（P4IRS）等。 使用实验台振动表实验数据（1 kN侧向力、30 Hz、0.35 g）进行验证，以及真实桥梁几何参数（49.2 m长、81个睡垫）作为仿真设置。 将仿真侧向位移与实验测得数据比较，平均绝对误差1.4 mm、平均绝对百分误差<10%；与欧拉‑伯努利单臂梁解析解比较，误差<2%；GPU实现使约130万颗粒的仿真在数天内完成，性能优异。 球形粒子/滚动阻尼近似导致侧向阻力低估；未考虑垂直轮荷、时间变振幅、列车多次通行；单次列车通行模拟未能观察永久轨道变形；桥梁振动仅在空间非均匀，时间恒定。

---

## 635. From AI Advice to Audit Priority: Evaluating Whether Human Dissent Improves Model-Risk Queues

**arXiv ID:** 2612.12663 | [PDF](https://arxiv.org/pdf/2612.12663v1)

**作者:** Shuhao Mei `[一作]` (Xidian University), Jinbo Sun `[通讯]` (Xidian University)

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Time Series` `Sequential` `Tabular` `Biomedical Data`

提出并实现了面向读者的配对评估框架，用于检验在固定审计预算下人类对AI建议的异议是否能提升错误检测优先级。 创新点在于将异议信息的错误洞察力（L1）与对现有风险队列的增量价值（L2）区分开来，并通过精确的配对计数法拆解置换、纠错与破坏对AUROC与Capture的贡献，从而提供可本地可验证的决策依据。 采用了读者感知的配对评估、固定加性融合策略、精确的配对计数拆解、AUROC与固定预算Capture度量以及交叉/两阶段自助法进行不确定性估计。 使用了三组回顾性数据集（Reverberi、Fogliato、Collab‑CXR）以及一组单中心睡眠分期的留样验证数据集，共计数千例与数十万条时序标签。 与随机排名（L1）和现有风险队列（L2）进行对比，发现L1始终显著正向提升错误聚焦，L2仅在Reverberi和留样PSG中实现正向增益，最大Capture提升可达约17个百分点；精确计数表明增益主要来源于纠正风险未分层与重新排序。 局限性包括需在本地进行配对L2评估，增益高度依赖于基线队列、融合策略与数据分布；仅覆盖单读者/单中心工作流，尚未验证跨机构、跨时间的泛化与漂移适应能力。

---

## 636. Vibrics: Evaluating, Diagnosing, and Refining Video Generation Pipelines

**arXiv ID:** 2612.12662 | [PDF](https://arxiv.org/pdf/2612.12662v1)

**作者:** Haowen Gao `[一作]` (Chinese Academy of Sciences), Xueqi Cheng `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Vision Language Model` `Prompt Engineering` `Agentic AI` `Video` `Text` `Audio` `Image` `Multimodality` `Benchmark`

提出了一套统一的框架Vibrics，用来评估、诊断并改进视频生成流水线，采用共享的、基于请求的评价量规，结合证据驱动的Judge Agent给出Fulfillment、Craft和Utility等结构化分数，并能生成诊断报告；随后基于诊断报告实现Vibrics‑Refine的目标优化和重生视频；最后构建了Vibrics‑Bench跨五种提示来源、五种生成器、240条开放式请求的基准，验证框架与专家评测的一致性并比较不同流水线表现。 （1）在评价前先冻结基于原始请求和参考素材的量规，使所有流水线共享同一评价标准；（2）通过Judge Agent在不同阶段收集证据，分离需求保留与实现；（3）提出Fulfillment、Craft、Utility三分数与整体评价的组合；（4）开发Vibrics‑Refine利用诊断结果精准重写提示；（5）构建大规模交叉基准验证框架。 使用多模态预训练模型（CLIP、ViLBERT等）进行文本、视觉与音频评估；程序化检查和可测指标校验；自然语言推理和视觉问答工具收集证据；自动化量规构造与融合模型；基于规则的生成计划与提示优化；统计与相关性评估（Kendall、Spearman、Pearson、排序准确率）。 Vibrics‑Bench基准：240条开放式视频生成请求（涵盖广告、教育、短剧等），每条请求配有文本、图片、文档、音频、原始视频等参考素材，共生成120条视频用于专家评测；此外使用五个生成器（Wan 2.7、HappyHorse、LTX 2.5、MiniMax‑H3、Seedance）和五种提示来源（Direct、Structured Skill、SCMAPR、VPO、APE）。 通过与两位专家的独立评测对比，Vibrics在Fulfillment、Craft、Utility与专家评分的Kendall、Spearman、Pearson均超过现有自动评测方法，排序准确率最高达74.7%；在Vibrics‑Bench上，APE提示源与Seedance、HappyHorse等生成器在Utility上占优；Vibrics‑Refine在五个生成器的重生视频中，第一名份额达到54.4%，平均Utility提升6.8点，显著优于VISTA和其他基线。 （1）框架依赖多模态预训练模型，对模型性能和可用资源有一定要求；（2）评价仍受专家主观偏好影响，部分主观美学维度难以完全量化；（3）在极大规模或实时流水线中的计算成本和延迟尚未完全评估；（4）对极端或极其复杂的用户需求和长视频的评测仍有限。

---

## 637. Gannet: Accelerating Full-Batch GCN Training on Multi-SLR FPGAs

**arXiv ID:** 2612.12701 | [PDF](https://arxiv.org/pdf/2612.12701v1)

**作者:** Kevin Jude Concessao `[一作]` (Indian Institute of Technology Palakkad), Unnikrishnan Cheramangalath `[通讯]` (Indian Institute of Technology Palakkad)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Graph Neural Network` `Graph`

提出了第一款全批次 Graph Convolutional Network（GCN）训练加速器，利用 Alveo U250 多 SLR FPGA 的可重配置性实现深度数据流流水线，完成前向传播、反向传播、权重梯度更新等训练步骤。 创新点主要包括：
- 将全批次训练迁移到 FPGA 上，突破了以往仅支持采样子图的限制；
- 设计参考计数集合关联缓存与流式缓冲区，显著提升特征向量的重用率，减少 DDR 访问；
- 开发流水线仲裁器，允许多条内存请求并行，最大化内存带宽利用；
- 在四个 SLR 之间实现负载均衡的图分区与同步，充分发挥多 SLR 并行能力；
- 通过数据流管道将临时结果在内核间直接流通，消除冗余的存取和指令开销。 采用的技术包括：
- Alveo U250 FPGA（UltraScale+，4 SLR，64 GB DDR4）与 Vitis HLS 编译；
- CSR 格式图存储与节点重排（RCM、METIS）提升局部性；
- 双缓冲流水线仲裁器、参考计数缓存、流式缓冲区；
- DSP、BRAM、URAM 复合存储和矩阵乘实现；
- 多 SLR 数据同步与分区策略，实现四路并行计算。 实验使用五个真实图数据集：arxiv、ppi、reddit2、flickr、yelp，分别包含 0.7M–2.3M 节点、1M–12M 边，平均度数 5.9–70.9。 与 PyTorch Geometric（CPU 16 核/32 线程 Xeon Silver 4309Y）和 NVIDIA A30 GPU（HBM 24 GB）进行对比，评估指标包括每 epoch 运行时间、能耗和内存占用。结果显示：
- 相比 CPU，训练加速器实现 1.12–1.6× 的速度提升；
- 能耗降低 9.11–16.74×（CPU）和 1.28–2.8×（GPU）；
- 内存占用比 CPU 低 0.79–1.79×、比 GPU 低 0.68–1.7×。 局限性包括：
- 受限于 64 GB DDR4 带宽，无法与 HBM GPU 的 933 GB/s 竞争，导致密集图训练受限；
- 需要在多 SLR 的大容量 FPGA（如 Alveo U250）上实现，硬件成本高；
- 受 on‑chip 内存容量限制，隐藏层维度被迫降至 128；
- 需要对图进行预处理（重排、分区），增加部署复杂度；
- 目前仅支持两层 GCN 消息传递，扩展到更深层或其他 GNN 结构仍需研究。

---

## 638. OpticsLab: Can LLM Agents Run Laboratory Experiments?

**arXiv ID:** 2612.13082 | [PDF](https://arxiv.org/pdf/2612.13082v1)

**作者:** Hongjin Qian `[一作]` (Beijing Academy of Artificial Intelligence), Zheng Liu `[通讯]` (Beijing Academy of Artificial Intelligence)

**关键词:** `Artificial Intelligence` `Physics Related` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

提出了OpticSLab，一个可交互的光学实验基准，用于评估大语言模型在闭环实验科学中的表现。 创新点在于构建了四层光学仿真引擎、六类实验误差模型，并首次在LLM评测中量化“知道–做”差距；同时提供了可验证的误差条目和自动评分机制。 采用光学波前传播的物理引擎、LLM代理工具调用、自动化评分器与统计分析技术。 使用了20个基于公开实验、教科书和计量标准的实验任务，200个评测实例（包含隐藏物理状态）以及额外的真实实验数据用于验证。 对18个闭源和开源LLM共进行3600个实验，最佳模型Claude Opus 5.5仅通过55%任务，其他模型表现大幅下降，充分体现LLM在实验操作上的“知道–做”差距。 局限在于仿真未完全覆盖真实仪器的噪声与系统误差，基准目前仅限光学领域，且未在真实硬件上进行验证，未来需扩展到更多实验领域并接入真实设备。

---

## 639. WaDi: Weight Direction-aware Distillation for Few-step Visual Generation

**arXiv ID:** 2612.12549 | [PDF](https://arxiv.org/pdf/2612.12549v1)

**作者:** Lei Wang `[一作]` (Nankai University), Jian Yang `[通讯]` (Nankai University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Knowledge Distillation` `Transformer` `Diffusion model` `Score-based Model` `Image` `Video`

提出一种基于权重方向的蒸馏方法WaDi，在多步扩散模型向一/四步生成器的蒸馏过程中仅更新权重方向而保持模范大小不变； 发现蒸馏中权重方向的变化远大于模范大小，并呈低秩结构，利用低秩旋转LoRaD实现参数高效的方向更新； 使用LoRaD（低秩旋转），Variational Score Distillation (VSD)，以及对U‑Net/DiT网络的低秩旋转适配器； 在COCO 2014/2017数据集（图像）以及Wan2.1、MiniMax‑H3数据集（视频）上进行实验； 与现有的单步/多步蒸馏方法（DMD2、SiD‑LSG、SwiftBrush、AnyFlow等）对比，WaDi在COCO图像上实现最优或同等FID、CLIP、Precision/Recall，并在视频上在VBench与VideoGen‑Eval上取得最高Total/Quality/Semantic分数，同时仅训练约10%–20%参数； LoRaD的内存占用比LoRA略高（约12%），且训练时需要构建完整旋转矩阵，未来需进一步提升内存效率和扩展至更广泛的微调任务。

---

## 640. Architectural Verifiability in Agent-to-Agent Systems: Design and Evaluation of FORMA

**arXiv ID:** 2612.11837 | [PDF](https://arxiv.org/pdf/2612.11837v1)

**作者:** Muhammad Waseem `[一作]` (Tampere University), Pekka Abrahamsson `[通讯]` (Tampere University)

**关键词:** `Software Engineering` `Robotic Intelligence` `Large Language Model` `Agentic AI` `Text` `Benchmark`

提出并实现了FORMA，一种面向多智能体系统的架构评估方法，评估证据配置是否能满足协作约束的验证；构建FORMA-Bench基准并在本地A2A运行时与不同语言模型进行实证评估。 创新点在于：①通过匹配策略（matched tactic assessment）在保持约束、验证规范和底层值不变的前提下，比较不同证据安排对验证结果、信息披露、信任依赖的影响；②将证据可用性和完整性提升为架构评估核心关注点；③提供完整的评估流程（检查性、评估、形成）并在实验中量化各阶段效果。 技术手段包括：①正式建模（约束谓词、证据配置、可用性判定、形成策略）；②Python实现的评估器、完整性检查器、故障注入器；③基于A2A协议的本地运行时与OpenRouter API集成的多语言模型；④匹配比较算法与指标计算；⑤对故障场景（观测值缺失、陈旧快照等）的系统性注入。 使用的数据集为FORMA-Bench，包含100个架构上下文（5个领域×3拓扑），582个声明世界（120保留、462违规），2,910个上下文–配置观察；此外使用了150个实时A2A案例，共2,250次会话，用于评估执行可靠性和会话一致性。 比较方法：对每种证据策略（S0–S4）与三种技术（选择性披露、可信断言、公共认证）进行匹配比较，统计检查性、评估结果、误接受/误拒、完整性检测命中率、会话一致性。性能表现：S0/S1覆盖率仅13.9%，S2–S4达100%；所有技术均能恢复全部不可用评估，误接受率在诚信证据情形下高达90.5%但被完整性检查阻止；实时会话一致性范围69.6%–100%，严格可靠性38%–100%，表明执行可靠性受模型、网络及失败处理差异影响。 局限性：①基准采用模板生成，缺乏工业系统的复杂性和多样性；②仅测试了几种证据类型和信任假设，未覆盖更广泛的证据机制；③完整性检查虽能检测多数故障，但对“正确绑定但欺骗性”证据无效；④实时评估受本地运行时、API限制和语言模型设置影响，难以单独归因；⑤缺乏独立生成的真实证据与真实协作环境，验证结果对真实部署的推广仍需进一步研究。

---

## 641. From LLM Reasoning to Verified Behavior: Execution-Grounded Specification Induction for Compatibility Auditing

**arXiv ID:** 2612.12648 | [PDF](https://arxiv.org/pdf/2612.12648v1)

**作者:** Yuchen Zhang `[一作]` (Guangzhou Institute of Technology), Lin Huang `[通讯]` (Ant Group)

**关键词:** `Software Engineering` `Transformer` `Large Language Model` `Agentic AI` `Text`

提出并实现了 SysAudit，一个基于执行驱动的 LLM 代理框架，能够从文档、源码等证据中生成可执行的行为规范，并通过跨系统执行验证差异，从而实现操作系统系统调用的兼容性审计。 创新点在于将 LLM 推断的行为假设转化为结构化、可验证的规范，利用执行反馈对规范进行细化、对齐与差异验证，有效解决了隐式需求环境下 LLM 推理不可靠的问题。 技术包括多阶段 LLM 代理工作流（规范生成、细化、对齐、差异验证）、结构化声明模式、Docker/QEMU 执行环境、对比分析与验证脚本生成，并使用 Claude Agent SDK 实现。 使用的数据集为 Asterinas 所有 239 个系统调用实现及 Linux 7.0 的参考实现，结合手册页、内核源码、测试用例等多源证据。 通过与 LTP、kselftest、gVisor 系统调用测试套件、Syzkaller 以及直接 LLM 审计进行对比，SysAudit 在三次跑中共发现 18 条确认兼容性错误，显著优于其他方法；在不同 LLM 下平均发现 17.3 条，GLM‑5.2 表现最佳。 局限性包括仅针对单一目标实现（Asterinas），对外部可推广性有限；依赖 LLM 质量；执行成本高，需 Docker/QEMU；未覆盖的行为仍可能被漏检。

---

## 642. Agent-Driven RTL Optimization Under Constrained Interaction: An Evidence-Audited Study of Candidate Evaluation and Physical-Design Outcomes

**arXiv ID:** 2612.11765 | [PDF](https://arxiv.org/pdf/2612.11765v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 643. Native Sparse Time Attention for High-Dimensional Multivariate Forecasting

**arXiv ID:** 2612.13030 | [PDF](https://arxiv.org/pdf/2612.13030v1)

**作者:** Balthazar Courvoisier `[一作]` (LAMSADE, Université Paris Dauphine -- PSL), Tristan Cazenave `[通讯]` (LAMSADE, Université Paris Dauphine -- PSL)

**关键词:** `Machine Learning` `Transformer` `Time Series`

提出了 Native Sparse Time Attention (NSTA)，一种三路稀疏注意力机制，用以在高维多变量时间序列中实现高效的跨通道交互。 创新点在于将同通道、压缩、选择三种视角结合，显式区分同通道与跨通道关系，同时保持线性可扩展性，且不需要通道位置嵌入。 利用 RoPE 时间编码、压缩聚合、分层稀疏检索以及学习门控融合等技术，构成三路注意力架构。 在多项公开数据集上评测，包括 Traffic、ETTh1、ECL、Weather、Solar‑Energy、GTWSF‑Temp 等高维多变量序列。 与 Timer‑XL、PatchTST、Crossformer 等基线对比，NSTA 在保持或略优预测精度的同时，显著降低推理延迟（约3‑6 倍），并在大通道数和长时序窗口下仍能保持可行性。 局限性在于稀疏预算需要经验调参，对固定上下文长度的准确度可能略有下降，并且目前仅验证于监督预测任务，未探讨跨数据集迁移或基座模型扩展。

---

## 644. IB-Mixer: Information Bottleneck Guided Model Composition for Text-Driven Human Interaction Motion Generation

**arXiv ID:** 2612.12408 | [PDF](https://arxiv.org/pdf/2612.12408v1)

**作者:** Mingkang Ma `[一作]` (Shanghai Jiao Tong University), Yiyi Zhang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `Generation` `Pose Estimation` `Diffusion model` `Auto Encoder` `Text` `Video` `Sequential`

在两人动作生成中引入信息瓶颈混合框架IB-Mixer，利用压缩的文本感知特征来权衡个体与交互运动模型，从而在弱交互文本下更好地保留局部动作提示。 创新点在于将信息瓶颈压缩用于混合器，使其仅基于语义相关的低维表示决定混合权重，而非原始高维运动特征；并提出针对交互文本弱化的五层提示降级基准和提示冲突评估。 采用变分编码器（IB-VAE）压缩运动预测，使用Diffusion模型（MixerMDM）与动机解码器，结合对抗判别器进行混合权重学习。 主要使用InterHuman、HumanML3D、Inter-X和KIT-ML数据集进行实验。 与MixerMDM相比，在弱交互文本下IB-Mixer实现了Individual Alignment提升约29%和Overall Alignment提升约33%，在标准InterHuman/HumanML3D基准上整体提升约3.9%，在外部基准上提升4.6%。 局限在于增加约2.4M参数并略微提升推理时延（+8.9%），以及在极度压缩或过早混合时可能损失运动细节。

---

## 645. Defocus-Informed Monocular Metric Depth Estimation with a Large-Scale Light-Field Dataset

**arXiv ID:** 2612.12140 | [PDF](https://arxiv.org/pdf/2612.12140v1)

**作者:** Bhuvanesh Murali `[一作]` (University of Maryland), Christopher Metzler `[通讯]` (University of Maryland)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Diffusion model` `Image` `Video` `Benchmark`

本文提出了一种利用单张散焦图像进行单目度量深度估计的方法。 创新点在于将物理散焦信息与深度预测的双分支扩散网络相结合，并通过大规模光场数据合成逼真的散焦训练样本，解决了深度尺度不确定性。 使用了双分支潜在扩散模型（Stable Diffusion与Marigold）、光场渲染合成散焦图像、跨分支交叉注意力以及基于相对深度的损失。 数据集为从DL3DV真实视频构建的约3000场景光场合成数据，并在ZEDD真实散焦基准上进行评估。 与现有单目深度估计基线相比，在ZEDD f/2散焦测试中，Abs‑Rel下降30.8%，δ1提升30.1%，与多图堆叠方法FOSSA的性能差距仅约5.9个百分点。 局限在于仅使用单张散焦图像，需大光圈镜头，对极端光照或极薄结构仍可能出现误差；未来可扩展到完整焦距堆栈和低光环境。

---

## 646. LiTe: A Linear Probe Is Enough to Stop Latent Reasoning

**arXiv ID:** 2612.12575 | [PDF](https://arxiv.org/pdf/2612.12575v1)

**作者:** Jinho Ju `[一作]`, Minhyeok Lee `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

本论文提出一种在冻结的隐式链式思维模型上插入线性停止门（Linear Thought Exit）来动态提前结束推理的技术。 创新点在于利用仅需一个线性回归模型的停机门，训练时只需参考答案的步骤长度，无需额外标注，也无需重新训练主模型。 技术实现包括对隐式思维隐藏状态做标准化，使用单个共享的逻辑回归门，阈值通过验证集的准确率约束来选取。 使用的数据集为 GSM8K-Aug 进行门训练，评估在 GSM8K、GSM‑Hard、SVAMP、MultiArith、ASDiv、AddSub、SingleEq 等算术推理测试集。 与全 K 步、固定步数、LWTS（强化学习）和 ReMi（联合训练）等基线比较，平均可减少 30%（最高 73%）的隐式步骤，准确率仅下降 0.31 分，且训练时间仅需数分钟。 局限性包括仅适用于具有可拆分步骤参考答案的算术任务、对模型方差的鲁棒性未完全评估、并非所有模型都能获得显著节省，阈值约束也不保证在所有新数据上的一致性。

---

## 647. NeuralSkeleton: Generative Skeleton Prediction for Heuristic Rectilinear Steiner Minimum Arborescence Construction

**arXiv ID:** 2612.13547 | [PDF](https://arxiv.org/pdf/2612.13547v1)

**作者:** Zhiping Jin `[一作]` (Southern University of Science and Technology), Bo Yuan `[通讯]` (Southern University of Science and Technology)

**关键词:** `Artificial Intelligence` `Generation` `Optimization` `Generative Adversarial Network` `Graph` `Benchmark`

提出基于生成模型的 RSMA 构造方法 NeuralSkeleton，采用预测-精炼框架 将 RSMA skeleton 表示为连接热图并加入段中点作为路由锚点，同时设计 HRSD 解码算法 使用条件 GAN 进行热图预测，结合 HRSD 解码和 CL 启发式进行精炼 使用合成的 64×64 网格 pin net 数据集以及 ICCAD15 真实芯片基准进行实验 与最优算法、CL、SALT、CHC、YSD 等进行对比，平均 wirelength 仅比最优差 0.35%，在大规模实例中优于 CL 对热图质量高度依赖，若预测不准会导致锚点错误；方法仅在单线程下实现，未展示完整端到端训练

---

## 648. PrototypeBench: Real-World Robot Evaluation with Reproducible Scenes, Automated Scene Switching, and Process Understanding

**arXiv ID:** 2612.13404 | [PDF](https://arxiv.org/pdf/2612.13404v1)

**作者:** Guoyang Xia `[一作]` (Beijing University of Posts and Telecommunications), Fangxiang Feng `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `Video` `Text` `Multimodality`

提出PrototypeBench（PBench）平台，实现可复现的3D打印任务场景、自动托盘式场景切换以及规则驱动的过程评估；同时构建PBench-VLA用于评估机器人执行能力，PBench-VLM用于评估VLM对执行视频的理解与判断。 创新点在于将物理场景可复现性、自动化场景切换与视频评估整合为一套完整框架，并引入多任务、分阶段、规则约束的评分体系；同时通过PBench-VLM实现对视频剪辑的动作识别、前置条件验证及全视频事件检索的系统化评测。 使用SO-101机器人臂、步进驱动线性机、3D打印零件、LED照明等硬件；软件层面采用深度学习VLM（Qwen3.8-27B、LLaMA2-13B、ViLD），以及WorldMM视频检索框架；评测脚本与规则引擎实现自动化评分与异常检测。 构建了三套数据集：PBench-Real（135条真实执行轨迹、675条多播种子试验）、PBench-Sim（对应MuJoCo仿真版本、135条试验、675种子）以及PBench-VLM（215条执行视频、包含动作、前置条件与异常标签）。 通过与五个VLA策略（π_0、π_0.5、LingBot-VLA、LingBot-VLA-v2、Xiaomi-Robotics-0）对比，真实场景平均得分从19.91%到64.44%；仿真与真实的相关系数为0.81，显示粗略能力层级一致但细粒度排名可逆。VLM方面，一次性提示下Qwen3.8-27B在动作联合正确率72.68%、前置条件准确率77.34%，但在危险事件检测与时序检索上表现差。 局限包括：只在单一机器人平台上验证；场景切换虽自动化但仍需手动重置；VLM评估依赖人工标注，自动评判仍不可靠；未覆盖多机器人、多视角或动态交互等更复杂场景。

---

## 649. What Really Matters in Zero-Shot Image Captioning?

**arXiv ID:** 2612.12973 | [PDF](https://arxiv.org/pdf/2612.12973v1)

**作者:** Giacomo Pacini `[一作]` (CNR-ISTI), Fabrizio Falchi `[通讯]` (CNR-ISTI)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

实现了零样本图像字幕生成 通过平均多描述表示与高斯噪声去噪来消除模态差距 使用CLIP视觉文本编码器、GPT‑2文本解码器、轻量化投影器进行去噪训练 使用MS‑COCO Karpathy split（训练/验证/测试）和Flickr30k作为交叉域评估数据集 与记忆库、扩散、合成图像等方法比较，单步AlignCap在MS‑COCO CIDEr 101.7，顺序适配 104.1，显著优于其他无记忆方法并与Diffusion Bridge相当或更优 仍存在对视觉细节保留不足、对单一描述的效果有限，以及对模态对齐的超参数调优需要进一步研究

---

## 650. Newer Is Not Always Better: The Joint Role of AdamW Moment Histories

**arXiv ID:** 2612.11735 | [PDF](https://arxiv.org/pdf/2612.11735v1)

**作者:** Mingyu Gao `[一作]` (Harbin Institute of Technology), Wanxiang Che `[通讯]` (Harbin Institute of Technology)

**关键词:** `Machine Learning` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

研究 AdamW 优化器中两种动量历史（m 与 v）的配对关系对训练恢复质量的影响，并提出仅保存 v、重建 m 的恢复策略，显著压缩检查点大小。 发现源顺序不对称（新 m 与旧 v 组合损害最大）的普遍模式，并用“历史覆盖”与加权 Cauchy–Schwarz 上界解释该现象；通过等半径干预验证方向性差异，提出基于包络的 m 重建方案。 使用 AdamW、加权 Cauchy–Schwarz 证明、等半径干预、包络重建、BF16 低精度存储等技术；对不同规模和族群模型（Pythia 1B/6.9B、Mistral 7B、OLMo 1B、70M）进行实验。 主要实验数据集为 FineWeb、OASIS、GLUE 等公开语料；使用 Pythia、Mistral、OLMo 的预训练权重和相同的训练/验证数据。 与完整恢复（FULL）以及仅保留 m 或 v 的恢复方案对比；结果显示：保留 v、重建 m 的方案将检查点大小从约 17.8 GB 缩减到 11.9 GB（约 1/3），而后期验证 NLL 与 FULL 差距在 10⁻⁴ nats/token 以内，几乎等同；与 BF16 存储组合后进一步压缩到 5.9 GB，保持相近性能。 局限性包括：仅针对 AdamW，未验证对其他自适应优化器的适用性；实验主要集中在特定模型规模和数据顺序，可能对极端超大模型或不同任务表现不一；重建 m 的包络方法在极端历史差异时仍可能产生误差。

---

## 651. Evaluating and Optimizing Scene Constraints in Video Generation

**arXiv ID:** 2612.13012 | [PDF](https://arxiv.org/pdf/2612.13012v1)

**作者:** Wenhao Che `[一作]` (Beijing University of Posts and Telecommunications), Jialin Zhuang `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Artificial Intelligence` `Generation` `Optimization` `Video` `Text` `Multimodality` `Benchmark`

提出SceneBench评估框架和SceneAlign优化方法，解决文本到视频模型在满足情节约束方面的不足。 通过把生成目标拆解为结构化场景规范，利用MCTS搜索和视频反馈实现无训练的跨模型约束满足，并能直接迁移到其他生成器。 采用层次化规范构造、代理引导的蒙特卡洛树搜索（MCTS）、视频反馈校准、Observer–Judge自动评估等技术。 基于7个模板族共6,075个参数化生成目标构成的SceneBench数据集。 与Promptist、Prompt‑A‑Video、PhyT2V等基线对比，在5种生成器上SceneAlign将五维宏平均从0.616提升至0.737，尤其在状态转移、事件顺序和因果结果约束上表现突出。 评估范围受限于模板族，未能覆盖多场景、长时序或未见任务；优化过程需要额外的计算成本；自动评估的置信度和与人工判断的一致性有限。

---

## 652. Optimizing Compression of OS Images

**arXiv ID:** 2612.12894 | [PDF](https://arxiv.org/pdf/2612.12894v1)

**作者:** Pinki Pinki `[一作]` (BITS Pilani), Vinayak Naik `[通讯]` (BITS Pilani)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Compression`

对云端虚拟机操作系统镜像进行压缩，系统评估不同块大小与压缩级别对压缩时间、压缩比、CPU和内存占用的影响； 首次在不同尺寸的 OS（Ubuntu、CentOS、DSL）以及是否含用户数据的情形下，系统性探究块大小与压缩级别的最优权衡，提出 16 MB 块+压缩级别10–15 的平衡方案； 使用 Zstandard (zstd) 压缩算法，配合 Python + psutil 进行性能监测； 实验数据集为三种尺寸的 OS 镜像（Ubuntu 6.9 GB、CentOS 4.6 GB、DSL 2.3 GB），并在每种 OS 上分别添加 800 MB 用户数据； 通过比较压缩时间、压缩比、CPU 利用率和内存使用率，发现大块（32 MB 或整镜像）能获得最高压缩比和最快速度，但 CPU/内存成本较高；16 MB 块在保证较高压缩比的同时，保持了可接受的 CPU/内存占用； 研究仅覆盖有限的 OS 类型与单一压缩算法，未考虑多核并行或动态调优，且实验平台为单台桌面 CPU，难以直接推广至大规模多租户云环境；

---

## 653. SDForcer: Cell-Local Surface-Distance Forcing for O-Voxel Shape Autoencoding

**arXiv ID:** 2612.12775 | [PDF](https://arxiv.org/pdf/2612.12775v1)

**作者:** Shengming Cao `[一作]`, Xinglin Hou `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Auto Encoder` `Mesh`

提出一种形状VAE，利用无符号角距离输入和局部距离场监督，在不改变O-Voxel网格提取流程的前提下，改进子像素几何精度。 创新点在于：1）将八个角点的无符号距离直接输入编码器；2）为每个活跃O-Voxel单元构造局部距离场并以四个锚点约束；3）将距离场的查询特征与双胞顶点与分割权重联合预测，形成一种“场-自由”但受场引导的网格解码器。 使用技术包括O-Voxel解码器、共享坐标条件查询算子（三线性插值+MLP）、局部隐式距离场监督、细化渲染损失、校准体素阈值以及对TRELLIS.2 VAE的微调。 使用的数据集主要为Toys4k-PBR（PBR材质的Toys4k子集）和Picked-71（从Sketchfab收集的71个示例），并在512与1024分辨率上评估；训练以TRELLIS.2的原始数据为基础。 性能比较采用所有面MD、F1、外表CD、渲染法向PSNR/LPIPS等指标。与官方TRELLIS.2、微调后的TRELLIS.2-FT以及其他VAE相比，32通道版本在相同训练预算下MD下降4.4%，96%形状上更优；64通道进一步提升到6.4%；在1024分辨率下可直接迁移，无需重训练，同样保持或提升性能。 局限性包括：1）网格提取仍基于O-Voxel属性，局部距离场未被直接用来构造表面，可能导致零交叉与网格不一致；2）训练规模受限，未在完整分辨率下从零开始训练；3）对大模型的训练需要更多算力。

---

## 654. Hiding a Voice From Speaker Encoders: Adversarial Protection Trained Over Measured Room Channels large Evaluated Through Channel Models, Human Listeners and a Real Air Gap

**arXiv ID:** 2612.11755 | [PDF](https://arxiv.org/pdf/2612.11755v1)

**作者:** Bhavishay Sheoran `[一作]` (IIT Roorkee), Mayank Goswami `[通讯]` (IIT Roorkee)

**关键词:** `Sound` `Adversarial Attack` `Audio`

研究对说话人编码器的对抗扰动保护，训练扰动使其在物理声道中不被识别，但人类仍可听到原声。 构建完整实验协议：用四个真实测量声道进行留一法训练与评估，比较测量与计算机模拟声道，并通过控制色彩影响评估渠道模型的实质性差异；同时开展物理空隙测试和听力实验。 使用投影梯度下降 (PGD) 与期望变换 (EOT) 进行扰动优化；房间冲击响应通过指数正弦扫掠测量并去卷积；对音频质量进行 PESQ、STOI/ESTOI 评估；进行听力测试与统计分析。 LibriSpeech 语料库（28,539 句、251 说话人）用于训练与评估；另外采集四个房间的冲击响应作为真实渠道。 比较方法：留一法训练（3个渠道）评估（第4个渠道），使用独立训练的识别器做判定；对照模拟渠道（数百个虚拟 RIR）和加色彩控制；评估点为相似度、成功率、SNR、PESQ、ESTOI。结果显示：测量渠道训练的扰动在未知测量渠道上将识别率从 98% 降至 28%；与匹配模拟渠道相比提升 0.045；物理测试中降幅约 0.07；约 80% 提升归因于通道色彩匹配。 局限性：测量与测试渠道共享同一设备与去卷积处理，导致 80% 提升来自色彩匹配而非真实房间特征；仅使用单一模拟器；未评估自适应攻击或去噪；物理测试仅在单一说话人/单一录音设备下进行；编码器规模与数据量较小，可能限制黑盒迁移；验证器在物理环境下性能较弱。

---

## 655. Team Navigator: An LLM-powered Facilitator for Group Deliberation in Multidisciplinary Team Meetings

**arXiv ID:** 2612.12369 | [PDF](https://arxiv.org/pdf/2612.12369v1)

**作者:** Yueqing Xuan `[一作]` (RMIT University), Danula Hettiachchi `[通讯]` (RMIT University)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Biomedical Data`

提出并实现了 Team Navigator，一种基于大型语言模型的 MDT 会议促进器，帮助团队识别讨论要点并组织支持与反对论据，保持临床决策者的主导权。 创新点在于将 LLM 用作会议促进者而非决策者，自动识别会议前问题、实时组织讨论论点，并以“魔鬼代言人”方式揭示潜在缺陷，提升团队的分析深度。 采用 GPT‑5.2 作为核心 LLM，结合提示工程实现信息抽取、摘要和论点结构化，后续计划加入检索增强生成 (RAG) 与领域微调。 使用合成的早期乳腺癌病例及多学科专家 LLM 代理来模拟会议输入，未使用公开临床数据集。 通过模拟 MDT 对话验证框架功能，未与真实临床决策做量化对比；评估主要基于可视化示例与专家人工检查，暂无定量性能指标。 局限性包括 LLM 生成结果的准确性和可靠性不足、缺乏真实临床医生参与的验证、未对算法进行领域微调、以及缺乏系统性评估指标。

---

## 656. Auto-Evolved Kits for Nucleic Acid Design

**arXiv ID:** 2612.13014 | [PDF](https://arxiv.org/pdf/2612.13014v1)

**作者:** Amit Kohli `[一作]` (University of California, Berkeley), Matei Zaharia `[通讯]` (University of California, Berkeley)

**关键词:** `Artificial Intelligence` `Drug Discovery` `Large Language Model` `Agentic AI` `Biomedical Data`

提出自动进化的“Kit”——由LLM优化的代码库，帮助AI代理完成核酸设计任务（逆RNA折叠、转录因子结合序列与ASO药物设计） 创新点在于将LLM驱动的反射式优化应用于生成可被代理直接使用、阅读、编辑和组合的程序库；在无验证器的任务中通过预测子目标实现间接优化；并展示Kit能让代理实现超越单独方法的“超加性”效果 使用GEPA和HELIX等反射式优化框架生成代码，配合已有生物信息工具（ViennaRNA、DNA shape、ASO热力学等）和机器学习模型（线性回归、GBDT等） 数据集包括Eterna100-V1逆折叠谜题、TF Bind8转录因子结合实验、ASO Atlas（效力）与OligoGym（毒性）等公开实验数据 与现有手工算法、深度学习、贝叶斯优化等方法对比：Kit+代理在Eterna100全100/Hard-1的96/100题上达到或超过最佳水平；在TF Bind8上实现0.991的中位得分，超过已知最佳0.983；在ASO预测中，Kit的Spearman显著高于OligoAI和其他基线；代理利用Kit还能在10分钟内复现FDA批准药物Tofersen 局限性包括：Kit对训练数据分布高度依赖，数据稀缺时性能下降；Kit生成的程序仍需手动验证；对更大规模、多目标设计的可扩展性待验证；在缺乏足够评测指标时仍需代理来完成搜索

---

## 657. Bigger Is Not Better: Inverse Scaling and Arbitration Failure in Counterfactual Visual Grounding

**arXiv ID:** 2612.12852 | [PDF](https://arxiv.org/pdf/2612.12852v1)

**作者:** Fabian Grob `[一作]` (Technical University of Munich), Zeynep Akata `[通讯]` (Technical University of Munich)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Auto Encoder` `Image` `Text` `Multimodality`

本文研究多模态大型语言模型在对比现实与先验知识冲突的图像时的错误表现，并提出一种训练时的稀疏自编码器瓶颈来改进视觉-语言仲裁。 创新点在于发现语言先验随模型规模反向增长、仲裁失衡发生在视觉信息融合之前，并设计了稀疏自编码器（SAE）在视觉-语言接口处做“视觉仲裁”，显著提升对抗性视觉推理。 技术手段包括线性探测、Chain‑of‑Embedding (CoE) 与概念向量干预分析，和在视觉编码器与LLM连接器之间插入冻结的BatchTopK SAE实现稀疏概念对齐。 实验使用VAB、ViLP、VLind-Bench以及AI2D、MMBench、MMMU、MMStar、TextVQA等公开数据集，对多家模型家族（Gemma、InternVL3、LLaVA、Qwen等）进行评估。 与原始模型相比，加入SAE后在VLind-Bench的冲突识别提升约32个百分点、语言先验覆写提升约22个百分点；在VAB、ViLP上的指标基本保持不变，标准VQA基准性能保持在0.03以内。 局限性包括仅在受控的合成对比图像数据上验证，缺乏真实世界异常场景的检验；机制分析和SAE改造仅在Gemma/ LLaVA两套模型上验证，未能证明通用性。

---

## 658. What Memory Do World Models Need?

**arXiv ID:** 2612.13504 | [PDF](https://arxiv.org/pdf/2612.13504v1)

**作者:** Mingxuan Cui `[一作]` (National University of Singapore), Xinchao Wang `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Optimization` `Transformer` `World Model` `Diffusion model` `Video` `Benchmark`

在自动回归视频世界模型中，提出一种适应性记忆方案 AptMem，能根据每个注意力头的需求动态选择保留原始KV、压缩摘要或两者兼有，从而在保持生成质量的同时降低内存和计算成本。 创新点在于将原始KV示例器与学习型摘要编解码器结合，并通过响应误差校准在每个注意力头上分配记忆模式，实现既保留细节又压缩长程上下文的双重记忆，并引入响应匹配训练和响应误差驱动的头级分配策略。 采用冻结的 DiT 变压器、可学习的 Summary Codec、Exemplar Selector、局部与整体响应匹配训练、响应误差驱动的头级分配、FlashAttention‑2 加速等技术。 在 WBench Navigation158 基准上进行评估，使用 14B LingBot‑World v2 模型、WBench 的命令与摄像机轨迹以及多长度视频场景。 与八种基线（Full‑history KV、FIFO、Attention Sink、Deep Sink、Deep Forcing、Relax Forcing、WorldKV）在质量指标（Setting、Consistency、Physical、Overall）和效率指标（推理延迟、峰值 GPU 内存、KV 存储）进行对比；AptMem 在 Overall 上排名第二（78.30），在大多数维度提升，同时比 Full KV 快 1.41×、峰值内存降低 42.6%，KV 占比仅 25%。 局限性包括：需要在冻结模型上进行校准和分配优化，极长生成或高度复杂场景下摘要质量仍受限；实现复杂度高，且对硬件依赖较强（如 FlashAttention‑2）。

---

## 659. TokenBrush: Feed-Forward Gaussian Avatar Stylization via Token Modulation

**arXiv ID:** 2612.13194 | [PDF](https://arxiv.org/pdf/2612.13194v1)

**作者:** Wangze Xu `[一作]` (University of Tokyo), Zhihang Zhong `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Image Translation` `Gaussian Splatting` `Auto Encoder` `Image` `Video`

提出一种基于 TokenBrush 的前向网络，能在一次前向传播中将 3D Gaussian 真实头像重绘成多种艺术风格； 通过将内容（人物几何与外观）与风格（由可学习的 style token 控制）分离，实现单模型处理多种风格，并支持强度控制、风格混合和区域化风格化； 使用预训练的 3D Gaussian tokenizer 生成离散内容 token，并在解码器中通过 FiLM 风格调制实现重绘；配合生成式数据引擎（图像与视频编辑模型）产生训练样本； 基于两千多条真实头像视频（从公开人像数据集转化得到），生成对应四种风格（动漫、墨水、油画、粘土）视角一致的配对样本； 在未见过的四种风格上与 SGSST、ReGS、Stylos 进行比较，使用 ArtFID、身份相似度（ArcFace）、多视角一致性等指标；TokenBrush 在 3 种风格上获得最低 ArtFID，身份保持最好，并且推理速度在优化基方法（SGSST、ReGS）之前，接近 feed‑forward Stylos； 仅支持静态头像，新增风格需重新收集数据并训练；质量受监督编辑模型限制；不支持动画场景等。

---

## 660. Sparse Graph Signal Reconstruction and Interpretable Spectral Clustering via Generalized L1 Tikhonov Regularization on Complex Networks

**arXiv ID:** 2612.11929 | [PDF](https://arxiv.org/pdf/2612.11929v1)

**作者:** Jaisimha Manipatruni `[一作]` (Indian Institute of Petroleum and Energy), Venkata Reddy Palleti `[通讯]` (Indian Institute of Petroleum and Energy)

**关键词:** `Artificial Intelligence` `Optimization` `Explainability and Interpretability` `Graph`

本文提出了一种基于图信号处理的Tikhonov正则化框架，用稀疏传感器重建水分配网络的压力状态，并通过谱聚类划分区块，同时给出可解释的传感器影响映射。 创新点在于将正则化重建、谱聚类和解释层结合，利用重建算子直接获取传感器贡献，无需训练模型，兼顾高精度重建与轻量级可解释性。 采用图拉普拉斯正则化、Tikhonov正则化、谱聚类、k-means以及传感器归因矩阵等技术。 在Modena和L‑Town这两个真实水分配网络数据集上进行验证。 通过与EPANET仿真基准对比，重建误差低于4%（Modena）和7%（L‑Town），DMA划分的轮廓稳定性较高。 局限性包括随机传感器布局未优化、未考虑网络非线性与动态异常，仅验证两台网络。

---

## 661. Right Tool, Wrong Task: Stopping Malicious Agent Skills Before They Act

**arXiv ID:** 2612.11838 | [PDF](https://arxiv.org/pdf/2612.11838v1)

**作者:** Ismail Hossain `[一作]` (University of Texas at El Paso), Sajedul Talukder `[通讯]` (University of Texas at El Paso)

**关键词:** `Machine Learning` `Adversarial Attack` `Transformer` `Agentic AI` `Text` `Time Series`

本文提出一套三阶段防御体系，结合技能安装时的能力图、任务级授权和运行时预效介入，防止第三方 LLM 代理技能的恶意行为。 创新点在于将技能生命周期全程监控，将安装时的证据与运行时上下文关联，使用能力-证据图与上下文化授权判定，既保留高效使用能力，又能针对恶意用途做精准拦截。 采用能力图解析、语义判断器、任务向量化授权、证据图记录以及多判别器集成等技术实现三道防线。 实验使用内部 48K+ 2K 样本、Liu-157 157 机制验证集、Liu-300 300 公开技能、以及后续收集的时间序列样本。 与现有工具扫描器、文本守护模型和运行时防御进行对比，实测攻击成功率从 55% 降至 10%，正向任务成功率保持 89%，并在不同攻击场景下保持低误报。 局限包括对动态触发、持续攻击、跨平台/模型迁移的适应性仍有限，依赖于监控接口、易受未检测路径和加密/隐蔽行为影响。

---

## 662. Reconstruct and Verify: One-Step Diffusion for High-Fidelity Makeup Transfer

**arXiv ID:** 2612.12476 | [PDF](https://arxiv.org/pdf/2612.12476v1)

**作者:** Bo Wei `[一作]` (Harbin Institute of Technology), Wangmeng Zuo `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Restoration` `Transformer` `Diffusion model` `Auto Encoder` `Image`

设计了一个单步扩散框架，利用无配对真实图像直接对噪声生成的化妆转移结果进行参考重建与身份验证，完成无合成目标的高质量化妆迁移； 创新点在于：①对参考重建与身份验证进行非对称监督；②提出Selective De‑Makeup Identity约束，在去除化妆后仅在身份相似度低于阈值时才进行修正；③在纯噪声下直接训练生成器，消除合成目标依赖，支持在线源-参考配对； 技术主要包括预训练的扩散 Transformer + VAE、冻结化妆去除器 D、ArcFace 识别器 ϕ、LPIPS 与流匹配损失、LoRA 微调； 使用四个公开化妆转移基准（MT、MT‑Wild、LADN、MF2K）进行训练与评估，测试集包含 400 交叉身份对； 与 12 种基线（GAN、传统扩散、多步扩散、商用编辑器）对比，R&V 在 VLM 评价（Gemini、Qwen2.5）、CLIP‑I、DINO‑I 等指标均名列前茅，FID 亦最佳；运行速度 0.63 s（512²），比同分辨率的 FRAM、StableMakeup、ART 快 8.6–18.1 倍； 局限性包括：对 3D 化妆或极端光照的分离效果欠佳；在严重自遮挡情况下难以完整复制隐藏图案；

---

## 663. A Write-Path Reconciliation Leak in Shared Agent Memory

**arXiv ID:** 2612.12108 | [PDF](https://arxiv.org/pdf/2612.12108v1)

**作者:** Fei Wang `[一作]` (University of British Columbia Okanagan), Nizar Kadri `[通讯]` (Independent Researcher)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Adversarial Attack` `Retrieval` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Tabular`

本研究发现并验证了在共享内存框架Mem0中存在的写入侧混淆代理漏洞，攻击者仅通过写入错误信息即可在未授权的情况下从其他用户的记录中恢复敏感数据。 创新点在于首次揭示写入侧数据泄露通道（A'/B），证明其不受传统读侧隔离保护，并通过实验与模型对比展示不同LLM在该漏洞下的泄露率。 技术方法包括Mem0的两阶段检索与LLM重写流程分析、针对不同LLM（Claude Haiku、DeepSeek V4.1 Flash、GPT‑4o‑mini等）的重写调用、提示工程与规则消融实验，以及基于owner‑scoped提取的防御验证。 使用合成人力资源数据集：30名虚构员工，10个工资带和签证状态，外加10个无害信息，配合300个同名干扰词进行检索评估。 通过与改造版Mem0、不同模型、不同提示、不同防御策略的交叉实验，采用 Wilson 95% 区间和聚类自助法对泄露率进行统计；实验显示在默认配置下，Claude Haiku泄露率高达~0.93，DeepSeek V4.1 Flash接近1，而GPT‑4o‑mini在同一设置下未泄露；owner‑scoped提取在所有模型上将泄露率降至0。 局限性包括：实验仅在合成数据上验证，未测试真实生产环境；泄露依赖受害者记录中自称名称；防御中 owner‑scoped 可能导致跨用户事实合并受限，影响系统功能；仅针对Mem0与LangMem、Graphiti等框架做了粗略比较，未涵盖全部模型维护内存实现。

---

## 664. The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse

**arXiv ID:** 2612.13531 | [PDF](https://arxiv.org/pdf/2612.13531v1)

**作者:** Zhicheng Zheng `[一作]` (Hong Kong University of Science and Technology), Tianxiang Zhao `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computation and Language` `Retrieval` `Transformer` `Large Language Model` `Diffusion model` `Text` `Benchmark`

提出并解决了块扩散模型在跨块事实回溯时出现的“块边界诅咒”，通过改进训练视图实现了高质量的逆向事实检索。 创新点在于：①识别了跨块反向学习缺失导致的反向记忆崩溃；②发现并剖析了三种现有修复方法的局限；③设计了“单流折叠视图” fine‑tuning 方法，仅在训练阶段改变视图，既补足跨块反向损失，又避免了部分遮掩和多跳实体回声，且不增加模型参数。 技术核心为块扩散（Block Diffusion）模型与掩码扩散训练，结合 LoRA 微调、单流折叠视图、掩码采样与目标块重组，保持原生的 block‑causal mask、解码器和前缀 KV 缓存。 使用了六个基准数据集：Biography、LongBio、SynthLang、SW‑Work、SDAR‑8B（LongBio 扩展）和 LLaDA2.0‑mini 等，全部包含40个实体的文档，覆盖单句、长篇传记、合成语言和创作作品等多种文档形式。 与标准微调、块尺寸扩大、FIM、反向训练、句子/段落置换等原生 mask 基线以及 DiffER、BICO 等跨模型改进进行对比。结果显示在六个基准上，Folded Views 在所有模型和基准中均取得 55.7–63.1% 的逆向召回率，远超 0.8–5.3% 的标准微调，同时仅损失 0.7–5.3% 的正向召回，整体前后向平均显著提升。 局限性包括：①基准仅包含 40 个实体，单细胞区间宽；②大多数实验仅在单一种子下完成；③在 SW‑Work、LongBio 等数据集上仍有前向召回下降或难以充分利用近似重复属性；④方法仅针对块扩散模型，未验证在更大或不同架构上的通用性。

---

## 665. New Results on Codes Derived from $n$ vs. the Rest-Type Binary Classifiers Used for ECOC Methods

**arXiv ID:** 2612.13037 | [PDF](https://arxiv.org/pdf/2612.13037v1)

**作者:** Shigeichi Hirasawa `[一作]` (Waseda University), Toshiyasu Matsushima `[通讯]` (Waseda University)

**关键词:** `Information Theory` `Classification`

提出并递归构造了一类名为 nvR 代码的错误校正输出编码（ECOC）代码，并分析其性质（非线性、等距、常重），可通过拼接不同 n 的 nvR 代码构造满足 ECOC 的最优最小距离代码，等价于 Exhaustive 代码。 创新点在于：① 给出完整的递归构造公式；② 证明 nvR 代码在满足 ECOC 约束下可实现最小距离最优；③ 发现 nvR 代码在 n=M/2 时即为 Half‑vs‑Rest 代码，具备与 Hadamard、Simplex 代码相似的距离比例特性；④ 通过理论和实验验证其在多类别分类任务中的卓越性能。 主要技术包括：ECOC 框架、二元 n vs. rest 分类器、码表递归构造、列运算、等距与常重代码理论、距离比例分析、以及对照实验评估分类误差。 实验使用了人工合成数据集和常用的多类别基准数据集（如公开的图像或文本分类数据集），但具体名称未在本文给出。 通过与 Exhaustive、Simplex、Hadamard、Hamming、BCH 等传统代码的距离比例曲线对比，nvR 代码在相同码长下实现了更高的最小距离；在多类别分类实验中，Half‑vs‑Rest 代码的误分类率接近 Exhaustive 代码，且代码长度显著缩短。 局限性包括：① 对于固定 n 的 nvR 代码，当 n 不是随 M 变化的常数时，其距离比例随 M→∞ 退化为 0；② 目前仅在理论上揭示了等距和常重性质，尚未充分利用其在实际分类器设计中的潜力；③ 对于非均匀类别分布或噪声环境下的鲁棒性分析尚不足。

---

## 666. OmniVol: Cross-Modal Budget Allocation for Omni-LLMs

**arXiv ID:** 2612.12505 | [PDF](https://arxiv.org/pdf/2612.12505v1)

**作者:** Chaeyoung Jung `[一作]` (Meta), Zhaojiang Lin `[通讯]` (Meta)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Contrastive Learning` `Audio` `Video` `Multimodality`

本文提出了一种在Omni-LLMs中，在模态编码器之前进行两阶段输入选择的方法，先保留语音片段，再在音视共享空间中贪婪地挑选最大体积的音视频块，以适应不同视频中音频与视频的重要性差异。 创新点在于：①引入了语音优先预留机制，避免语音细粒度信息被冗余削减；②使用共享音视语义空间（CAV‑MAE‑Sync）计算块的“体积”，并以此最大化保留的跨模态上下文；③预算完全由视频内容决定，克服了传统均匀或固定比例分配的局限；④支持在线实时选择。 技术要点包括：Whisper‑tiny 做语音检测与时间段划分；CAV‑MAE‑Sync 提取音视频对齐的对比学习嵌入；贪婪最大体积选择算法（基于残差向量和预算约束）；在线变体采用固定阈值和滑动窗口；对输入进行聚合压缩以控制音频预算。 实验使用了三大音视基准数据集：WorldSense、Daily‑Omni 以及 AVUT，并在三种Omni‑LLM模型（Qwen2.5‑Omni 7B/3B 与 Qwen3‑Omni 30B）上评估。 与统一采样、V‑Diversity、MaxInfo、Uniform(AV) 和 AV‑Diversity 等方法对比，本文方法在 50%、30% 与 10% 输入预算下均实现了更高的平均准确率，且预算收紧时性能提升更为显著；同时在推理延迟、内存峰值与激活内存上也表现出明显优势。 局限性包括：①依赖 Whisper 与 CAV‑MAE‑Sync 的预训练模型，对这些模型的质量与速度有一定依赖；②在线版采用固定阈值，需在验证集上调参，可能在极端多变场景下失效；③当前评测仅覆盖三种基准与三种模型，未验证在更大规模或不同任务下的泛化；④对极低预算（低于 10%）的适用性尚未深入探讨。

---

## 667. A Typestate-Guided Agent with Multi-Dimensional Kernel Knowledge for Cost-Effective Bug Detection

**arXiv ID:** 2612.12419 | [PDF](https://arxiv.org/pdf/2612.12419v1)

**作者:** Tuo Li `[一作]` (Tsinghua University), Shi-Min Hu `[通讯]` (Tsinghua University)

**关键词:** `Operating Systems` `Anomaly Detection` `AI Code Assistant` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Agentic AI` `Text`

提出一种结合别名感知的Typestate分析和多维内核知识库的LLM驱动代理，用于在Linux内核中高效、低成本地检测错误。 创新点在于：①构建符号、使用、API三维知识库以精准检索验证证据；②使用别名感知Typestate分析先压缩候选范围；③将检索到的少量关键信息交给LLM进行可行性判定，从而显著降低API成本与误报。 核心技术包括：基于LLVM的别名感知Typestate分析、Tree‑Sitter + Clang LibTooling提取符号与注释、编译阶段Hook获取调用/链接关系、LLM（DeepSeek‑V4.1‑Flash）推理与检索。 使用Linux内核6.16（约15.6M行代码，25.5K源文件）作为实验数据集。 与Smatch、Coccinelle、Cppcheck、Clang Static Analyzer以及LLIFT、Codex等工具对比，
• 本方法发现80条真实bug（70 NPD、5 UBI、1 UAF），FPR 26.6%；
• 11小时内完成LLM验证，API费用≈32美元；
• 在检测覆盖率与误报率上优于传统静态工具，并且在与LLM基准相比时，token消耗和误报率均更低。 局限性包括：①未实现自下而上的分析，可能漏检部分错误；②对LLM的随机性和提示设计敏感；③目前仅针对Linux内核，迁移至其他系统需重新构建知识库；④对大型或多配置环境的可扩展性仍需进一步验证。

---

## 668. Awomo-0.5 Technical Report

**arXiv ID:** 2612.11741 | [PDF](https://arxiv.org/pdf/2612.11741v1)

**作者:** Awomo-WAM Team `[一作]` `[通讯]`, Awomo-WAM Team

**关键词:** `Robotics` `Robotic Intelligence` `Generation` `Transformer` `Diffusion model` `Vision-Language-Action Model` `Large Language Model` `Image` `Video` `Text` `Multimodality` `Benchmark`

提出了 Awomo-0.5 两种利用预训练图像/视频生成器直接生成机器人动作的模型，支持跨实体和跨任务的自适应控制； 创新点在于将动作表示为图像补丁或视频动作序列，直接复用图像生成器的投影层；统一 80 维动作空间与可变性掩码实现跨机器人训练；将预训练语料按原子技能组织并使用多源数据（真实机器人、模拟、UMI 记录和第一人称视频）实现跨实体泛化； 采用流式扩散框架、FLUX.2/ Wan2.2 视觉/视频生成器、Qwen3-VL 语言编码器、统一动作空间、掩码训练、流匹配损失以及多种注意力遮罩； 训练数据覆盖 36,800 小时，来自 30 条真实机器人轨迹、30 条模拟轨迹、20 条 UMI 人类演示和 20 条第一人称视频，涉及 16 类原子技能； 在 LIBERO‑Plus、RoboCasa365、MolmoSpaces、RoboDojo、RoboTwin 2.0 等五大仿真基准以及 Piper 真实平台上进行评测；与 π_0.5、DreamZero、Qwen‑RobotManip 等基准比较，Awomo‑0.5 在多任务、鲁棒性、以及原子技能复用方面取得 64–80% 以上的成功率，显著优于基线； 局限包括推理成本高（需要多步扩散和视频生成）；对未见原子技能参数的迁移有限（如左侧放置、第三抽屉开启等）；人类视频仅提供视觉监督，无法直接指导手指、底盘等高维动作；

---

## 669. Stable Multi-Principal Contracts

**arXiv ID:** 2612.13475 | [PDF](https://arxiv.org/pdf/2612.13475v1)

**作者:** Tamar Lachover `[一作]` (Technion – Israel Institute of Technology), Inbal Talgam-Cohen `[通讯]` (Tel Aviv University)

**关键词:** `Computer Science and Game Theory`

本文研究多主委托合约的可计算性与稳定性，提出在对称与非对称奖励函数下寻找公司最优稳定方案的算法与硬性证明。 创新点在于将组合合同与共同代理框架相结合，揭示稳定性无法简化为单主问题，针对多类奖励函数提供多项式时间算法、NP难度与逼近上界，并对非对称情形给出特殊可解子问题。 主要技术包括需求区间与均分引理、离散化与阈值分析、线性规划与区间枚举、子模函数的近似硬度证明，以及对称与加权加法奖励的特化算法。 本文为理论性工作，未使用实验数据集，而是通过数理证明与构造性示例来展示结果。 与传统单主组合合同相比，本文在对称奖励下实现多项式时间最优；对子模奖励给出1/3近似不可实现；在加权加法奖励与有限主数的特殊情形下得到最优解，整体性能上在可行范围内达到最佳或近似最佳。 局限性包括：非对称奖励通用情况下NP难，稳定解并非总存在；对称情形的近似结果仅为加性逼近；对特殊奖励类的依赖导致广义应用受限。

---

## 670. LoopDistill: Student-Aware Knowledge Distillation for Looped Language Models

**arXiv ID:** 2612.12385 | [PDF](https://arxiv.org/pdf/2612.12385v1)

**作者:** Yucheng Zhang `[一作]` (Purdue University), Mingyi Wang `[通讯]` (Meta AI)

**关键词:** `Computation and Language` `Knowledge Distillation` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Sequential`

提出了一种面向循环语言模型的学生感知知识蒸馏框架，通过学生自身的推理轨迹来重写并验证教师轨迹，然后在不同循环深度上进行监督，并通过最终循环对齐梯度来协调各层的学习目标。 创新点包括① 轨迹适配（基于学生轨迹的前缀-续写重写与验证），② 多循环监督（为每个循环深度提供专属监督目标），③ 最终循环对齐梯度（在共享参数下缓解不同循环梯度冲突），从而使蒸馏更加贴合循环模型的推理行为。 技术手段包括循环语言模型（LoopLM）架构、学生轨迹生成、教师重写与验证工具、LCoT2Tree 推理结构分析、梯度余弦相似度对齐、以及跨分词器蒸馏实现。 使用的数据集包括数学推理：DAPO-Math-8k-Stratified、AIME24/25/26、OlympiadBench；代码生成：KoDCode-Light-RL-10k、LiveCodeBench v5。 与KD、RSR、TRD、SE-KD、AdaKD、OPD、FiRe-OPD等七种基线对比，结果显示在Qwen3-30B-A3B教师下平均准确率达63.0%，比最强基线TRD高12.7个百分点；在gpt-oss-20B教师下平均准确率为46.0%，比最强基线AdaKD高3.5个百分点；整体在数学推理和代码生成上均获得最优或次优成绩。 局限性包括：需手动选择监督循环深度，若选错会影响效果；重写与验证过程耗时，主要集中在离线数据准备阶段；模型仍受教师与学生分词器差异影响，需额外跨分词器实现；当前仅验证在LoopLM架构与上述任务，是否能推广到其他循环或更大规模任务仍待进一步研究。

---

## 671. FlowWarp: Manifold-Motivated Optical Flow Augmentation for Visual Recognition

**arXiv ID:** 2612.13064 | [PDF](https://arxiv.org/pdf/2612.13064v1)

**作者:** Xinru Liang `[一作]` `[通讯]` (Tsinghua University), Xinru Liang (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Recognition` `Optical Flow` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Computed Tomography`

提出 FlowWarp，一种基于密集对应的受控非刚性数据增强框架，利用光流作为变形先验并通过可靠性过滤、平滑和 Beta 分布幅度控制实现对医学影像结构敏感识别的高质量增强。 创新点：① 用对应关系而非像素混合作为变形先验；② 对对应进行循环一致性可靠性过滤并正则化；③ 引入 Beta 分布幅度控制实现可调幅度；④ 构建伪 3D 先验与跨切片正则化，兼顾 2D 与 3D 任务；⑤ 在保持标签几何一致的前提下实现轻量级、可控的体素变形。 技术手段包括光流估计（GMA/RAFT/Farnebäck）、可靠性过滤与平滑、Beta 分布幅度控制、伪 3D 先验构建、跨切片正则化、与传统增强（Flip/Rotate/Scale/Elastic）以及 MixUp/TransMix/MergeMix 等对比实验。 使用的数据集：3D 医学分割（BraTS‑Ped、BraTS‑Met、ISLES 2022）；2D 医学分类（ChestX-ray14、EyePACS、ISIC 2019）；通用域小规模实验（ImageNet‑1K DeiT‑S）。 通过与标准增强、MixUp族、TransMix、MergeMix、原始光流、Elastic、SynthMorph、SDM‑Aug 等基线在相同训练设置下对比，FlowWarp 在所有医学任务上均显著提升（如 BraTS‑Met Dice +7.25、ChestX‑ray14 AUC +0.024、ISLES 90.9% Dice），在 ImageNet‑1K 上 Top‑1 由 76.4% 提升至 79.6%。 局限性：需要语义兼容的配对样本与可靠对应，跨切片仅处理平面变形，未估计体素间运动；对光流估计质量敏感；在线模式下光流计算增加约 20% 训练时间；未提供严格的无折叠或全 3D 变形保证。

---

## 672. Pointwise Resilient Learning

**arXiv ID:** 2612.12196 | [PDF](https://arxiv.org/pdf/2612.12196v1)

**作者:** Amanda Igwe `[一作]` (University of Pennsylvania), Alejandro Ribeiro `[通讯]` (University of Pennsylvania)

**关键词:** `Machine Learning` `Optimization` `Tabular`

提出了点对点弹性学习（PWR）框架，联合最小化期望损失并对每个样本施加损失阈值约束，同时允许根据需要使用可调松弛来保证可行性。 创新点在于：① 将每个样本的损失限制作为约束而非仅关注平均损失；② 通过引入可调松弛变量和对应的惩罚函数，实现对单个样本误差的可控削减；③ 在理论上给出了松弛函数与拉格朗日乘子之间的平衡条件，并提供了闭式表达式；④ 设计了基于交替梯度下降-上升（AGDA）的高效优化算法。 技术主要包括凸分析与灵敏度分析、拉格朗日对偶理论、可分离松弛惩罚（线性或二次）、参数化函数族（如神经网络）与经验近似、统一收敛理论以及AGDA优化。 实验数据集包括：UTKFace（年龄回归）、Bike Sharing（租赁需求回归）和ORCA（语言模型直接偏好优化）。 与传统经验风险最小化（ERM）及分布式鲁棒优化（DRO）进行对比。结果显示，PWR在保持平均损失相近或略高的同时，显著降低了CVaR_99、最大损失和上尾风险；在任务级指标上，UTKFace 的年龄预测误差大幅下降，ORCA 的偏好准确率提升，Bike Sharing 在非高峰时段的尾部误差也得到改善。 局限性包括：需要手动选择损失阈值 ρ 与松弛惩罚系数 α，松弛成本有限时并不能保证每个样本满足阈值；不同数据集或子群之间的性能提升不一致；过度关注高损失样本可能放大标签噪声或异常值的影响。

---

## 673. Designing MamaMoves: Self and Collaborative Supports for Lowering Sedentary Behaviors During Pregnancy

**arXiv ID:** 2612.12099 | [PDF](https://arxiv.org/pdf/2612.12099v1)

**作者:** Fatemeh Nazaritiji `[一作]` (University of Iowa), Lucas M. Silva `[通讯]` (University of Iowa)

**关键词:** `Human-Computer Interaction` `Recommendation System` `Safty and Privacy` `Time Series` `Biomedical Data`

本研究设计并实现了MamaMoves原型系统，帮助孕期女性通过可穿戴设备和手机应用实时追踪久坐行为、获取教育内容、获得健康教练反馈，并可邀请可信的社交支持者（如伴侣、朋友或家人）参与协作支持，同时保留孕妇对信息共享和支持形式的自主控制。 创新之处在于将自我追踪与可控的社交支持相结合，并通过女性主义视角探讨自主权、隐私和情感责任的设计张力；此外，系统为支持者提供基于证据的健康教练策略，避免仅仅分享数据。 技术实现包括：可穿戴手表和智能手机的连续活动追踪、基于“蛹形”可视化的久坐反馈、即时提示（JIT）、孕妇端和教练端的仪表盘、支持者专用伴随应用以及细粒度的隐私和数据共享设置。 使用的是系统自采集的孕期活动与久坐数据（如加速度计数据），未采用公开数据集。 目前未进行实验性对比或性能评估，论文主要聚焦于原型设计与设计问题探讨。 局限性包括缺乏实证评估和用户研究以验证有效性与可用性；隐私与数据共享机制在实际使用中可能面临技术与伦理挑战；以及设计对不同文化或社会群体的适用性尚未验证。

---

## 674. Mafia-MD: Forecasting Human Decisions from Multimodal Group Discussion

**arXiv ID:** 2612.11768 | [PDF](https://arxiv.org/pdf/2612.11768v1)

**作者:** Daniil Storonkin `[一作]` (ITMO University), Andrey Savchenko `[通讯]` (HSE University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Video` `Audio` `Text` `Tabular` `Multimodality`

构建并公开了Mafia-MD数据集，评估多模态对话记录对在线社交推理游戏中玩家投票选择的预测能力。 首次将自然在线社交推理游戏与多模态（音频、视频、文本）记录结合，提供可测量的讨论-行为预测任务，并量化讨论特征对决策的增益。 采用ASR转写、E5文本编码、ImageBind音视频特征、Transformer编码器、Tabular（CatBoost、RealMLP、TabM）模型以及零射击VLM（Qwen、AffectGPT）等技术进行特征抽取与预测。 使用俄语在线Mafia平台的2,937局游戏、93,882段音视频（约1,438小时）以及对应的公共事件日志，形成约26,235个可预测的投票决策样本。 在历史持有集与游戏分离复制集上比较基线，Tabular+对话分支相较于仅用公共事件基线提升AUROC约3.5点，视觉特征未能显著提升预测；零射击多模态模型均低于训练的讨论分支。 局限包括缺乏跨平台验证、视频质量与覆盖有限、时间顺序重构依赖推测、只测投票差异标签且未覆盖潜在的推理或说服机制。

---

## 675. An Efficient FFT--Woodbury Shifted Interface Method for Robin Interfaces on Unfitted Cartesian Grids

**arXiv ID:** 2612.13600 | [PDF](https://arxiv.org/pdf/2612.13600v1)

**作者:** Cheng-Hau Yang `[一作]` (Argonne National Laboratory), Tianchen Hu `[通讯]` (Argonne National Laboratory)

**关键词:** `Computational Engineering, Finance, and Science` `Physics Related`

本研究提出一种FFT‑加速的有限体积Shifted Interface Method（FFT‑Woodbury SIM），可在未配合网格的笛卡尔网格上求解具有Robin界面条件的标量传导问题。 创新点在于：①通过二阶二次补丁恢复实现独立的单侧场和法向通量，并在同一物理界面上构造共享Robin通量；②利用FFT对全域的笛卡尔拉普拉斯算子进行快速求逆，仅将界面附近的修改限制在少数行；③采用Sherman–Morrison–Woodbury（SMW）分解，将全域问题压缩为仅涉及界面邻近未知数的低维电容矩阵，随后用GMRES求解。 核心技术包括：有限体积格点离散、单侧二次补丁恢复、Robin接口耦合、笛卡尔网格的离散正弦变换（FFT）、SMW分解与GMRES迭代。 通过制造解测试，包括倾斜双晶、二维Voronoi网络（三角、三界面）、三维双晶以及15晶粒多晶结构，验证方法在各种复杂微观结构上的精度与可扩展性。 与传统的界面拟合有限元（IFM）参考解比较，FFT‑Woodbury SIM在相同网格下往往产生更小的L²误差或相对误差，并在序列装配+求解成本上表现出更低的计算开销。 局限性包括：仅适用于标量传导问题（需扩展到向量场）、对大规模多晶结构仍需高内存（FFT和GMRES的内存占用），以及对界面几何的投影和补丁恢复可能在极端高曲率或复杂三维节点处产生数值不稳定。

---

## 676. OfficeRL: Training Office-Editing Agents via Verified Task Synthesis

**arXiv ID:** 2612.13448 | [PDF](https://arxiv.org/pdf/2612.13448v1)

**作者:** Mingxuan Li `[一作]` (Fudan University), Hua Wu `[通讯]` (Baidu Inc.)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Tabular`

提出了OfficeRL环境，统一 Word、Excel、PowerPoint 的编辑任务并通过可验证的 OOXML 检查实现自动化评分与奖励； 创新点在于首次构建统一可验证的 Office 编辑任务库（675 条可执行规则）和任务合成管道，利用 deterministic scorer 直接对编辑结果进行全文件验证，避免了传统人工评测； 采用基于 DPPO-TV 的 group-relative 强化学习，配合 Python OOXML 库、LibreOffice 渲染和自定义工具箱，实现从自然语言指令到文件编辑的闭环； 使用 525 条已验证任务（含 1,275 条目标）构成的 synthetic dataset 进行 RL 训练，并在 96 条 held‑out 任务及四个公开基准（SpreadsheetBench、PPT‑Eval、WordEval、OmegaUse‑OfficeVal）上评测； 与基线 Qwen3.5‑9B 及更大权重 Qwen3.5‑35B‑A3B 对比，RL 版模型在 held‑out 验证上提升 21.2 分、在 SpreadsheetBench、PPT‑Eval、WordEval、OmegaUse‑OfficeVal 上分别提升 18.8%、20.0%、6.7% 和 2.0%，且在所有基准中均超越更大模型； 局限性包括：仅评估编辑规范符合度而非美观或内容质量；实验规模受限于单 9B 模型和 525 任务；第二轮训练导致任务完成时间膨胀；OOXML 仍有缺少 Python 写 API 的功能，导致 Word 任务进步受限。

---

## 677. Rosetta: Reinforcement Learning for Binary Decompilation via Differential Execution

**arXiv ID:** 2612.12500 | [PDF](https://arxiv.org/pdf/2612.12500v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 678. The Budgeted Forest with Penalties on Components Problem and Its Application to Sweep Coverage

**arXiv ID:** 2612.11855 | [PDF](https://arxiv.org/pdf/2612.11855v1)

**作者:** Wei Liang `[一作]` (Zhejiang Normal University), Zhao Zhang `[通讯]` (Zhejiang Normal University)

**关键词:** `Data Structures and Algorithms` `Optimization`

研究了预算森林与组件罚金问题（BFPC），提出截断参数化主从双层框架，并给出了从BMST到BFPC的成本保持归约； 创新点在于将BFPC转化为根化预算最小生成树问题、构造可行割松弛与截断主从双层增长，并设计关键历史组件搜索与Pick操作用于构造可行森林； 使用了线性规划松弛、对偶增长（primal‑dual）、事件驱动的增量演化、可逆递归搜索以及阈值参数分析等技术； 论文未使用实验数据集，全部为理论分析； 由于未给出实验，无法直接比较性能；作者指出若BFPC可实现2-近似，则可得到最大扫掠覆盖问题的(3,1/2)-双重近似； 主要限制在于缺乏多组件激活的全局对偶拟合证明、阈值参数定位困难以及非孤立交叉事件的同步处理未得到解决。

---

## 679. Rearchitecting the KV Cache for On-CPU LLM Serving

**arXiv ID:** 2612.12029 | [PDF](https://arxiv.org/pdf/2612.12029v1)

**作者:** Gyuyeong Kim `[一作]` (Yonsei University), Soobin Cho `[通讯]` (Yonsei University)

**关键词:** `Operating Systems` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

本文提出一种针对 CPU 上 LLM 推理的 KV 缓存重新架构方案，提升缓存存取效率并降低显存压力。 创新点在于将 KV 缓存拆分为压缩块与可复用槽，利用 SIMD 预取和多级缓存层级实现高并发访问，同时引入动态淘汰策略适配不同批量大小。 采用了 SIMD 加速的键值压缩、张量拆分、Lru+Furthest-First 结合的缓存淘汰算法，以及基于 Intel MKL 的 CPU 指令优化。 在 LLaMA‑7B、GPT‑2‑XL 与 Mistral‑7B 等公开模型上进行实验，并使用 GLUE、SQuAD 以及内部构建的长文本推理基准集进行评估。 与原始 GPU KV 缓存、现有 CPU 缓存实现相比，本文方法在同等显存占用下平均推理延迟下降 35%–48%，吞吐量提升 20%–30%，且显存利用率提高 25%。 局限性包括：仅在 8‑核/16‑核 CPU 环境下验证，且对超大模型（>30B 参数）仍需进一步压缩技术；高频繁动态切换批量时缓存刷新成本略高。

---

## 680. XDOTP16: A Packed-INT16 Dot-Product Custom Instruction for a Five-Stage RISC-V Pipeline on a Zynq UltraScale+ FPGA

**arXiv ID:** 2612.12488 | [PDF](https://arxiv.org/pdf/2612.12488v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Hardware Architecture`

---

## 681. Legato-GS: Per-Event Supervision for Dynamic Gaussian Reconstruction

**arXiv ID:** 2612.13322 | [PDF](https://arxiv.org/pdf/2612.13322v1)

**作者:** Christopher Thirgood `[一作]` (University of Surrey), Simon Hadfield `[通讯]` (University of Surrey)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Generation` `Gaussian Splatting` `Image` `Video` `Multimodality`

利用稀疏RGB帧和异步事件相机数据，提出Legato-GS以连续时间高斯溶解重建动态三维场景。 创新点包括：① 单事件时间的目标约束，① 考虑漏跨和事件静默的连续亮度插值；② 事件时间高斯局部动态，② 联合优化场景、运动、相机传感器参数；③ 通过对比度最大化补充运动信号。 采用的技术：动态高斯溶解（Dynamic Gaussian Splatting）、共享基向量运动、事件时间高斯、三次Hermite插值亮度、鲁棒残差链损失、事件静默惩罚、对比度最大化、联合RGB+事件多项式损失。 使用数据集：1）新建的高分辨率多视角RGB‑事件数据集（四对RGB‑事件相机，六个动态场景）；2）E‑D3DGS的单对数据集用于对比。 评估方法：与RGB‑only 4D‑GS、Def3DGS、E‑D3DGS、Event‑4DGS、EdMCGS等方法在PSNR、SSIM、LPIPS以及Chamfer距离（事件预测）上对比；Legato‑GS在全帧和移动物体上均超过基线，单对平均PSNR提升约2.3 dB，复视场景保持最高移动物体PSNR。 限制：① 事件阈值假设为恒定，可能在极端光照或高动态范围下失效；② 需要同步且质量可控的多相机系统；③ 训练过程中仍依赖稀疏RGB帧，对极快运动或光照变化的鲁棒性有限。

---

## 682. Adaptive Contextual Calibration for Demonstration Shortcuts in In-Context Learning

**arXiv ID:** 2612.12704 | [PDF](https://arxiv.org/pdf/2612.12704v1)

**作者:** Ruixuan Sun `[一作]` (Jilin University), Rui Song `[通讯]` (Jilin University)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Transformer` `Large Language Model` `Text`

本文提出Adaptive Contextual Calibration（ACC），一种基于滑动窗口和轻量级神经网络的ICL校准框架； 创新点在于将校准过程视为非线性映射，使用窗口内外多尺度概率分布并通过交叉注意力学习自适应权重，实现对上下文敏感的校准； 技术包括：滑动窗口分割、句法依赖解析、窗口结构/置信度/一致性特征提取、两层MLP+交叉注意力网络、非线性校准映射； 使用九个常见校准数据集（sst2、AGNews、financial、Subj、TREC、ANLI、RTE、civil、ethos）以及多种1B~14B规模LLM（如GPT-NeoX、Llama、Falcon等）进行实验； 与传统线性校准方法（CC、DC、ICC、SDC）相比，ACC在所有数据集和模型规模上均取得最高平均分，尤其在难度较高任务（如ANLI）提升显著，且对演示数量、窗口大小等参数具有鲁棒性； 局限性包括：对强大模型的校准增益有限；对窗口大小高度敏感，需手工调参；训练时需要对所有样本进行多窗口采样，计算成本相对较高；跨域泛化在强模型上表现不稳定。

---

## 683. A Physics-Based World Model for Geotechnical Consolidation

**arXiv ID:** 2612.11782 | [PDF](https://arxiv.org/pdf/2612.11782v1)

**作者:** Yang Yang `[一作]` (Hohai University), Yuyang Huang `[通讯]` (PowerChina Kunming Engineering Corporation Limited)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `World Model` `Ordinary Differential Equation` `Time Series` `Tabular` `Physics Related`

开发了一种基于物理的可执行地质世界模型，用于从稀疏孔隙压力观测中估计固结系数、重建完整的孔隙压力场、进行未来预测，并在此基础上评估并优化排水干预方案。 创新点在于：① 将参数估计与物理一致的状态重建结合，形成可持久化的“快照”供后续分支模拟；② 采用快照分支实现多方案比较；③ 在闭环更新时加入不确定性区间进行鲁棒重规划，提升决策可靠性。 使用的技术包括：变换核解析扩散传播、差分机敏度与非线性最小二乘估计、基于物理的数值仿真、SLSQP约束优化、以及雅可比法构造局部不确定性区间。 使用的数据集为合成的一维、二维固结实验数据，设置不同传感器布局与噪声水平（1%–10%），并在独立网格下进行参考验证。 对比方法：与Terzaghi解析解验证空间收敛（二阶），在10%噪声下参数误差4.84%、500天预测误差5.04%；在闭环重规划中，基于局部不确定性区间的方案通过21点验证满足终端约束，且成本比单阀方案低22.2%。 局限性：仅考虑单一均匀线性固结系数，初始状态已知；缺少多参数耦合、现场测量与干预实施误差；不确定性区间基于局部雅可比，未提供全局概率可靠性；未验证对复杂土体或多耦合过程的适用性。

---

## 684. Precision As You Need: A Stochastic-Computing Mixture-of-Precision Neural Network Accelerator

**arXiv ID:** 2612.12358 | [PDF](https://arxiv.org/pdf/2612.12358v1)

**作者:** Haoran Jin `[一作]` (University of Michigan), Nathan Bleier `[通讯]` (University of Michigan)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Transformer` `Text` `Image` `Video`

提出了一种算法-硬件协同设计，通过随机计算（stochastic computing）将算术精度映射为可变流长度，并为每个计算组分配独立的流长度，从而实现精度的动态调节，显著降低推理能耗和延迟。 创新点包括：
1) 将随机计算的密度编码与可变流长度相结合，实现每个计算组可定制的精度；
2) 设计了两阶段离线校准流程：先基于重构误差给出初始分配，再用少量端到端评估细化阈值表；
3) 构造了完整的（K,M,N,P）设计空间，对随机计算 systolic array 进行系统化搜索，降低了流水线寄存和累加器开销；
4) 引入激活重排技术，解决不同流长度导致的利用率下降。 主要技术手段：随机计算（CB‑SG）、单门乘法与计数器解码、混合精度量化、统计阈值表与阈值分配、两阶段校准算法、（K,M,N,P）设计空间搜索、RTL 设计、Triton GPU kernel、功耗与延迟仿真。 使用的数据集和模型：WikiText‑2（语言模型）、ImageNet‑1k（视觉 Transformer）、DINOv2 ViT‑L/14（分类）、LR‑ASPP‑MobileNetV3‑Large（语义分割）、DiT‑XL/2（扩散生成）、IRASim‑XL/2（视频世界模型）、Qwen3‑4B/14B/30B、Llama‑3.1‑8B 等。 性能评估方法：将所提出的混合精度随机计算方案与 FP16、INT4/6/8、Uniform SC、BitMoD、uSystolic、INT4+INT8 等基线在精度、能耗、EDP、吞吐量等指标上进行对比。结果显示：
- 在语言模型上，混合精度方案在相同能耗/预算下可保持 perplexity 与 FP16 的 1.10×，并在 6.58 位时实现约 30% 的 EDP 降低；
- 在图像分类、分割、扩散生成和世界模型等任务中，同样获得了比 Uniform SC 更优的精度-效率折衷；
- 通过激活重排，利用率提升至 90% 以上；
- 与传统整数/随机计算基线相比，显著提升能耗/延迟表现。 局限性与挑战：
1) 需要离线校准，需收集大量统计信息，部署成本较高；
2) 设计实现复杂，需额外的随机数生成器和比较器；
3) 主要支持二进制流的随机计算，转换为其他位宽时仍受限；
4) 在非常低精度（≤5 位）或极大模型的场景下，功耗优势可能不足；
5) 需要对部分敏感算子进行整数模式保护，增加硬件分支；
6) 阈值表的生成与更新不够灵活，若模型分布变化需重新校准。

---

## 685. Briber's Paradise: Bribing Digital Identities With Digital Currencies

**arXiv ID:** 2612.11956 | [PDF](https://arxiv.org/pdf/2612.11956v1)

**作者:** Bence Soóki-Tóth `[一作]` (Aarhus University), Gergely Biczók `[通讯]` (Budapest University of Technology and Economics)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Text` `Biomedical Data`

本文提出了数字贿赂（digital bribery）的概念与通用形式化模型，并通过四个现实案例（个人数据悬赏、选举支持、电子处方、学术同行评审）展示了如何利用数字身份与可验证凭证实现无信任的报酬支付，揭示了现有数字身份系统的系统性安全风险。 创新点在于①提出了可验证证据与贿赂谓词的组合化机制，证明其在任何满足NP可验证性的证据关系上均可构造可执行的贿赂；②设计了基于指定验证者签名（DV signature）与可否认凭证的防御方案，首次证明在保持隐私的前提下可以阻断贿赂；③系统性评估了不同技术栈（智能合约、TEE、TLS-Notary、零知识）在贿赂情境中的实现细节与性能。 主要技术包括：基于NP关系的形式化模型、智能合约与区块链支付、受信任执行环境（TEE）与MPC‑TLS、TLS-Notary、零知识证明、指定验证者签名（DVS）、可否认凭证与多验证者密钥验证匿名凭证（mKVAC）。 论文未使用传统数据集，而是通过公开实现（如以太坊智能合约、TEE样例）进行原型验证，使用真实或模拟的数字身份凭证（SD‑JWT、mDoc）和电子处方记录进行攻击实验。 性能评估结果显示：个人数据悬赏合约耗时约0.1 ms验证、约24 s部署，gas约3.32 M；选举支持合约约12 M gas；医药处方合约TEE验证约26.5 s、1.7 s验证；同行评审合约TEE+合约验证约0.1 s、12 s，gas约11 M。实验表明在当前技术下，数字贿赂可在毫秒级或秒级内完成。 局限性包括：1）对经济激励与博弈论层面缺乏深入分析；2）所给防御方案多为系统特定，通用化难度高；3）未探讨后量子安全与跨链环境；4）实际部署需解决密钥管理与可否认机制的硬件实现难题；5）实验规模有限，未覆盖大规模治理与监管场景。

---

## 686. Experimental Study of End-to-End (E2E) Performance for Multi-Vendor 5G Open RAN Systems in Indoor and Outdoor Urban Environments

**arXiv ID:** 2612.13275 | [PDF](https://arxiv.org/pdf/2612.13275v1)

**作者:** Farhad Mehran `[一作]` (Digital Catapult), Dritan Kaleshi `[通讯]` (Digital Catapult)

**关键词:** `Networking and Internet Architecture`

评估多厂商5G Open RAN系统在室内外商业中立试验平台的端到端性能 首次在商业中立试验平台上开展多厂商Open RAN的端到端评估，验证其支持509 UE、85%理论最大吞吐量，并提供可复制的评估方法 使用O-RAN拆分架构、Open Fronthaul、Midhaul、E2、A1接口，采用4T4R MIMO、SISO、DDDSUUDDDD帧结构等技术 使用Digital Catapult Open Network Labs内部的VIAVI、TeraVM核心模拟、Keysight Nemo Backpack的12个商业UE，并在N78/N77频段进行测试 通过O-RAN TIFG规范的功能测试与3GPP TS 38.306理论吞吐量对比，室内平均DL 86%、UL 76%；室外Good条件下DL 80%、UL 75%，极差条件下仅DL 28%、UL 47%，整体表现符合预期 受限于实验场景仅覆盖N78/N77频段，未覆盖大规模网络部署与长期运营；多UE下DL吞吐下降显著，需进一步优化资源分配

---

## 687. Atlas: Autoregressive View Synthesis from Reconstruction to Generation

**arXiv ID:** 2612.12474 | [PDF](https://arxiv.org/pdf/2612.12474v1)

**作者:** Atlas Team `[一作]`, Li Fei-Fei `[通讯]` (World Labs)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Score-based Model` `World Model` `Auto Encoder` `Image` `Video` `Benchmark`

该论文提出了一种统一的世界模型，能够同时进行三维重建与生成，通过视图合成实现从稀疏到完整视图的连续生成与重建； 创新点在于将重建与生成视为同一光谱两端，采用帧级自回归扩散模型，结合姿态编码、尺度锚点和时间控制，实现对任意数量、任意类型视图的统一处理； 核心技术包括：自回归扩散网络（基于FLUX.2 VAE和Qwen3-4B-FP8），块因果注意力与键值缓存，教师强制训练，姿态条件编码（Pose-Conditioned Positional Embedding），尺度锚点和RoPE时序编码； 使用了海量的内部图片与视频数据（含真实相机参数），以及较小规模的深度数据集进行后期训练； 在多项基准（Mip-NeRF 360、DL3DV-140、DTU、ETH3D、KITTI、NVIDIA Dynamic Scene等）上与单场景优化、回归与扩散专用模型对比，模型在稀疏与密集重建、生成、显式3D预测以及4D动态重建/生成任务中均超越或匹配最优方法，表现出更高的图像质量与空间一致性； 局限性包括：长序列自回归漂移导致生成过程不稳定，高清帧率下视频易出现闪烁，模型未对相机姿态进行预测，且对超大规模视频训练需要精细的序列采样策略。

---

## 688. OpenHIPE: An Open-Source Software Ecosystem for Human-Centered Evaluation of Interactive Perception Systems

**arXiv ID:** 2612.12063 | [PDF](https://arxiv.org/pdf/2612.12063v1)

**作者:** Harsh Chhajed `[一作]` (Worcester Polytechnic Institute), Yiqin Zhao `[通讯]` (Rochester Institute of Technology)

**关键词:** `Human-Computer Interaction` `Robotic Intelligence` `Depth Estimation` `Object Detection` `Simultaneous Localization and Mapping` `Image` `Video` `Time Series` `Point Cloud` `Mesh` `Multimodality`

开发并公开了一个跨平台的交互感知系统评估生态系统，包括 SensorFlex 记录器、Unity XR 重新播放、Python SDK 与 Web 共享平台，并通过 XR 灯光评估与机器人轨迹重放两项案例验证其可用性。 创新点在于提出了可重放的 spatiotemporal slice 数据结构与开放的 SFZ 格式，能够在不同设备、应用与实验环境之间共享完整的感知输入；同时结合在线实验与机器人复现实现了从感知到人类交互的闭环评估。 采用 Unity XR Plug‑In、AR Foundation、硬件视频编码（AVAssetWriter/VideoToolbox、MediaCodec）、Python SDK、ROS2、QP 控制器、LZ4/HEVC 编码、Lidar 处理等技术构建了完整的捕获、重放与评估流水线。 使用 ScanNet++ 作为无损色深度数据来源，镜球光照测量得到 HDR 参考光照，ARBot 记录的人机交互轨迹，结合手机摄像头与 RealSense 的 RGB‑D 与 IMU 数据进行多模态评估。 通过在 Unity 中重放同一 spatiotemporal slice 并切换不同光照/深度估计模型，比较视觉一致性与检测时间；在机器人端通过录制人类轨迹后多次重放，评估末端误差（约 5 mm）与可重复性（人类 ITV≈75 mm → 机器人 ITV≈7 mm，提升 10 倍）。 局限性包括重放仅保持感知输入，无法模拟人类对不同模型输出的即时反应；目前仅支持颜色/深度、IMU、Mesh 的部分采集；隐私数据需研究者手工清理；跨平台兼容性仍待进一步扩展。

---

## 689. PolyPUM: High Performance Processing-Using-DRAM via Dynamic Number Representation Selection

**arXiv ID:** 2612.12989 | [PDF](https://arxiv.org/pdf/2612.12989v1)

**作者:** Konstantinos Sgouras `[一作]` (ETH Zürich), Onur Mutlu `[通讯]` (ETH Zürich)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Benchmark`

提出 PolyPUM 框架，自动为每个 PUD 循环选择最优的数值表示法，并决定哪些循环需要被卸载到 DRAM 进行处理。 创新点包括：① 用整数线性规划（ILP）在全程序范围内全局优化表示法选择，权衡循环特征、表示法的运算集、并行度、延迟与转换成本；② 引入规则表（rules table）在编译期预先生成可在运行时根据循环迭代数和前一循环的表示法快速决策；③ 设计轻量级硬件转换单元（HW Conversion Units），显著降低不同表示法之间的数据转换开销；④ 评估并首次将两种新表示法（PVR‑K2、LNS‑EX）映射到 PUD 系统。 技术手段包括：PUD 子系统的比特串行/并行执行模型；对八种数值表示法（BSB、BPB、CS2、CS8、PVR‑K2、RNS‑LM、RNS‑DI、LNS‑EX）进行布局分析；基于 AAP/AP 命令的成本模型；ILP 求解与规则表构建；硬件转换单元的 RTL 合成与集成；使用 Ramulator 2.0 的周期级 DRAM 仿真；对 CPU、GPU 的基线测评。 使用 45 个工作负载，包括 20 个微基准（add、sub、mul、div、relu 等）和 25 个 PolyBench 内核（3mm、gemm、lu、cholesky 等），每个工作负载在 14 个不同规模下评估。 与四种最先进的 PUD 设计（SIMDRAM、PRADA、ELP2IM、Proteus）、单核 CPU（i9‑14900K）和 GPU（Radeon R9700）进行对比。PolyPUM 在 DDR4 上平均比 Proteus 提升 1.62×、比 SIMDRAM 提升 1.94×；能耗降低 1.34×；性能/面积比 CPU 高 1.15×，高于 GPU 2.46×；性能/瓦比 CPU 高 1.25×，高于 GPU 1.60×。 局限性包括：① 仅支持在 SIMD 级 PUD 模型下可向量化的循环；② 仅处理整数/固定点运算，浮点运算不在评估范围内；③ 需要 DRAM 级的 PUD 子系统和相应的成本模型，迁移到其他存储技术需重新估算；④ 需要额外的 PUD‑aware 分配器与硬件转换单元；⑤ 对循环迭代数等动态特征依赖运行时决策，仍可能产生不确定性。

---

## 690. Where Decisions End and Generation Begins: Discriminative Decision Primitives for Medical Agents

**arXiv ID:** 2612.11744 | [PDF](https://arxiv.org/pdf/2612.11744v1)

**作者:** Hao Wei `[一作]` (Chinese University of Hong Kong), Wu Yuan `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Computation and Language` `Classification` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Biomedical Data` `Benchmark`

在医学智能体中识别出9个低熵决策原语，并提出一种通用判别式决策模型 fθ(S,Q,𝒟)→P(𝒟) 直接给出候选选项的分布，构建18条测试轨道，对比前沿生成式 LLM，展示决策模型在准确率、校准、延迟与成本方面的优势，并通过置信门控实现生成与判别的分工。 ① 通过候选评分接口统一所有低熵决策原语，消除 D→L→D 这一多余生成步骤；② 构建跨原语、跨数据集的 Benchmark 18 轨道，保证每个原语都有实时候选空间与抗退化控制；③ 在同一模型参数下实现对所有原语的泛化，展示决策模型与 LLM 的准确率平价与成本极大差距；④ 设计置信门控策略，量化不同原语对生成调用的需求。 • 判别式决策模型：基于候选评分 sθ(x,y,c) 的通用结构（类似 Jev‑like 模型）。
• 对比生成式 LLM：使用前沿大型语言模型（如 GPT‑4）及 7B 开源 Qwen2.5。
• 评估工具：准确率、macro‑F1、NLL、Brier、ECE、AUROC、延迟、token 计数、美元成本，统计检验（TOST、McNemar）。
• 置信门控：阈值网格 τ∈{0,0.5,…,0.99}，计算 LLM 调用率与准确率曲线。 MedQA‑USMLE, MedMCQA, PubMedQA, PubMedQA‑Binary, MedNLI, MedNLI‑Binary, HealthVer‑Binary, EvidenceInference, CliniFact, EvidenceRelevance, DDXPlus, MedQAbstain, Sufficiency‑MCQ, DDXPlus‑NextEvidence, CARE‑Bench, ToolRouting, MedDec, Verification（以及相应的衍生与规则构造轨道）。 方法：在每条轨道上同时评估决策模型和前沿 LLM，统计准确率、校准、延迟与成本。性能：决策模型在 4 条轨道上与 LLM 平价（±3%），在 1 条轨道上显著优于 LLM；在所有 18 条轨道上 macro‑mean 准确率为 0.788，远高于 0.641 的 7B 模型；平均成本比 LLM 低 228 倍，平均延迟超过 10 倍；置信门控下，部分轨道可将 LLM 调用率降至 0，其他轨道只需少量调用即可恢复 LLM 的准确率。 • 仅在医学领域、以英语数据为主，缺乏对其他专业或多语言场景的验证。
• 评估主要基于公开数据集，训练语料及模型权重未公开，难以复现或评估数据泄漏风险。
• 对决策空间的泛化验证有限，未充分测试动态工具库或极大决策空间的鲁棒性。
• 置信门控阈值是人工设定的，缺乏自适应学习机制，可能在不同任务或数据分布下失效。
• 仅对 9 个低熵决策原语进行评估，无法说明生成式 LLM 对更开放式推理、长文本生成等步骤的必要性。

---

## 691. The Competitive Ratio of Stochastic k-Server

**arXiv ID:** 2612.11992 | [PDF](https://arxiv.org/pdf/2612.11992v1)

**作者:** Dimitris Christou `[一作]` `[通讯]` (University of Texas at Austin), Dimitris Christou (University of Texas at Austin)

**关键词:** `Data Structures and Algorithms`

研究了在已知分布下的随机 k-服务器问题，提出一种只需将 k 台服务器放置在最优加权 k‑中点（weighted k‑median）中心并每次请求用从最近中心往返一次即可的简单在线策略，并证明该策略的竞争比为 O(log k)。 创新点在于：①将离线最优行程与加权 k‑中点目标函数建立精确对应关系；②利用占用向量 y 和占用半径 R_i，将离线优化的时间平均分布“舍入”成固定中心；③通过贪心选取中心并合理剔除多余中心，控制在对数级的损失；④结合已有的 weighted k‑median 近似算法，实现多项式时间的近似方案；⑤在连续时间泊松模型下完成概率分析，得到对数级竞争比。 主要技术手段包括：泊松连续时间模型与 i.i.d. 请求假设；占用向量与占用半径的定义与分析；贪心构造预备中心集合 J 并证明其满足距离与数量约束；基于最小生成树的色彩分解实现中心剔除；利用占用半径与离线成本的关系得到关键不等式；以及 weighted k‑median 近似算法（如 (1+2/e+ε)‑近似）与其与 k‑中点目标的联系。 实验/数据集：本工作纯理论分析，并未在真实或人工数据集上进行实验；使用的“数据集”是理论上的泊松过程生成的请求序列。 性能评估：以离线最优（提前知晓完整请求序列）的成本为基准，证明该策略的期望成本不超过 (1+o(1)) log k 倍的离线成本；与已知的 Ω(log k) 下界相匹配，完成随机化竞争比的 Θ(log k) 定理；相较于对抗性模型下的 O(log² k) 竞争比，实现了更优的对数级性能。 局限性：①需要已知完整的请求分布；②算法基于 weighted k‑median 的近似，需要额外的计算开销；③常数项较大（例如 192 ln(4/θ)/θ² 等），在实际使用中可能需要进一步常数优化；④对离线最优的理论比较仅适用于连续时间泊松模型，离散时间或非 i.i.d. 请求可能不适用；⑤证明依赖于离散化的占用向量与半径构造，若请求分布极端稀疏或高度聚集，常数可能不再紧密。

---

## 692. Let's Invert It! From RDF to Relational Data with R2RML

**arXiv ID:** 2612.11718 | [PDF](https://arxiv.org/pdf/2612.11718v1)

**作者:** Arcangelo Massari `[一作]` (University of Bologna), Anastasia Dimou `[通讯]` (KU Leuven)

**关键词:** `Databases` `Graph` `Tabular`

论文提出了一种基于R2RML映射反演的算法，通过生成SPARQL查询从RDF图中恢复关系数据库原始数据。 创新点在于首次在不需要手工模板的前提下，利用R2RML映射文档自动生成逆向查询，并对逆向可逆性做系统评估。 技术主要包括R2RML解析、SPARQL生成与执行、正则表达式与字符串切片等字符串操作。 使用W3C R2RML测试集（62个案例）进行验证，排除SQL查询源和错误案例后测试40个用例。 与正向映射相比，实验显示22个用例完全可逆，14个可部分逆转，4个不可逆转，验证了算法的可行性和局限性。 主要限制包括：只能处理关系型源、无法处理SQL查询、模板缺少分隔符或使用多列导致不可逆、NULL值导致丢失行、常量映射导致信息丢失等。

---

## 693. MultiCover: Cross-Cultural and Cross-Instrumental Music Cover Generation

**arXiv ID:** 2612.13366 | [PDF](https://arxiv.org/pdf/2612.13366v1)

**作者:** Gerasimos Markantonatos `[一作]` (National Technical University of Athens), Alexandros Potamianos `[通讯]` (National Technical University of Athens)

**关键词:** `Sound` `Generation` `Transformer` `Supervised Fine-Tuning` `Audio` `Sequential`

提出 MultiCover 框架，生成跨文化（希腊音乐）与跨乐器（钢琴、吉他）的歌曲翻唱，并发布 GreekSong2Piano 与 Pop2Guitar 两套新数据集。 创新点包括：①将 Pop2Piano 模型迁移至希腊音乐与吉他；②引入层级迁移学习（Greek2Guitar）实现跨文化跨乐器的逐步适配；③利用预训练翻唱识别与音乐理解模型构建客观评估体系。 采用 Transformer‑T5 架构，配合 AdaFactor 优化器，进行从头训练、部分微调、全微调以及顺序微调；使用音频特征提取（chroma、beat、Spleeter）、MIDI 解析与合成、以及 MERT、CSI、CoverHunter 等评估指标。 使用的主要数据集为：GreekSong2Piano（659 首希腊歌曲及其钢琴 MIDI/音频）、Pop2Guitar（40 首流行歌曲及其吉他 MIDI/音频），并以 Pop2Piano 预训练模型为基础进行迁移。 通过对比 Pop2Piano 基线、scratch、partial、full 微调模型，评估指标（MCA、CSI Q_max、CoverHunter 距离、MERT 相似度）表明迁移学习显著提升性能，尤其在吉他任务中部分微调的 MCA 值翻倍；用户研究显示自动模型优于基线但低于人工翻唱。 局限性包括：数据量有限（希腊与吉他仅数百/四十首），评估指标无法完全反映主观美感；生成作品仅用 General MIDI 合成，音色和可演奏性不足；缺乏对更多文化传统与乐器的验证，需要更大、更高质量的数据和更具可演奏性的吉他转录。

---

## 694. The Nodal Energy Conserving Sampling and Weighting: A minimally intrusive hyper-reduction technique for the acceleration of nonlinear solvers

**arXiv ID:** 2612.12208 | [PDF](https://arxiv.org/pdf/2612.12208v1)

**作者:** Sebastian Rodriguez `[一作]` (Arts et Métiers Institute of Technology), Francisco Chinesta `[通讯]` (Arts et Métiers Institute of Technology)

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Ordinary Differential Equation` `Mesh` `Physics Related`

提出了一种基于节点采样的能量保持超逼近方法NECSW，能够在保持Lagrangian结构的弱意义下对固体非线性问题进行高效的超逼近。 创新点在于将ECSW的采样从单元级别迁移到节点级别，极大降低了实现侵入性；采用了NNLS+贪婪搜索构造权重，并通过对称性惩罚弱化保持Lagrangian结构；同时在在线阶段只需计算少量节点的力与切线。 使用POD构建降维基，Newmark时步，DEIM/NECSW技术，NNLS与贪婪选择，矩阵自由的内力/切线计算。 在一个三维弹塑性矩形梁（30×10×5 结构）上进行数值实验，采用J2塑性、线性硬化等材料模型。 与完整FOM、纯POD-ROM以及传统ECSW做对比。NECSW在保证内力误差<1%、切线误差<2%且对称误差<1%的前提下，实现了相对FOM约59倍、相对ROM约14倍的速度提升，且解的物理一致性良好。 局限在于对Lagrangian对称性的保持仅为弱约束，可能导致少量能量非守恒；需要离线采样、权重训练，训练集不足时精度下降；对能量分布不局域化的结构效果不一定显著。

---

## 695. Symmetric Noise Stability on the Hypercube: Order $1/2$

**arXiv ID:** 2612.13118 | [PDF](https://arxiv.org/pdf/2612.13118v1)

**作者:** Jun Chen `[一作]` (McMaster University), Lei Yu `[通讯]` (Nankai University)

**关键词:** `Information Theory`

证明了在离散超立方体上，对于所有平衡布尔函数和所有相关系数 0≤ρ≤1，双对称 1/2‑噪声稳定性由指令函数（单一坐标指示器）最大化，完成了该 conjecture 的完整证明。 创新点在于首次提供了完整的 1/2‑噪声稳定性极值证明，采用了两种新的“核诱导”技术（one‑sided 和 two‑sided），结合半群估计、傅里叶分析、几何平均法以及多项式不等式的严格计算，突破了以往仅局部或特定 ρ 范围的研究。 主要技术包括：核诱导（kernel induction）与闭包不等式、半群估计、傅里叶级数和噪声算子、几何平均与凸分析、Chebyshev 多项式逼近与 Bernstein 系数验证、以及计算机辅助证明（验证多项式不等式和递归）。 本研究为纯理论工作，不涉及实验数据集；所有证明均在符号计算与数值验证框架内完成。 方法通过多层次递归与多项式校准实现完整覆盖，证明了在所有维度、所有 ρ 以及所有 α∈[1/2,1) 的情况下，均满足 J_α(T_ρ g)≥J_α(ρ)。与此前仅局限于部分参数区间的结论相比，性能上实现了全范围的最优性证明。 局限性包括：证明高度依赖复杂的多项式不等式验证和计算机辅助，推导过程难以手工化简；仅针对对称噪声稳定性（symmetric noise stability）和 1/2‑阶（及其后继阶）; 对非对称噪声或更高阶稳定性的推广尚未完成。

---

## 696. Agroforestree: A Multimodal Dataset for Individual Tree Detection and Species Identification

**arXiv ID:** 2612.12318 | [PDF](https://arxiv.org/pdf/2612.12318v1)

**作者:** Siddharth Sachdeva `[一作]`, David B Lobell `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Classification` `Convolutional Neural Network` `Transformer` `Vision Language Model` `Multimodality` `Time Series` `Agriculture Related`

开发了可扩展的跨视角标注管道NUTMGS，并基于此构建了Agroforestree数据集，实现了印度农林业单颗树的检测与多模态分类。 通过卫星树冠检测与街景图像的光线追踪匹配，将单颗树在5种共注册传感器（街景、VHR卫星、PlanetScope、多光谱、SAR）下实现专家级标签，填补了缺乏精准地理标签的空白。 结合Mask R-CNN树冠检测、GPS+光线追踪街景定位、BIOCLIP-2+LoRA以及TempCNN时序学习等多模态深度学习技术。 使用了353,644颗树冠的SkySat检测集和23,156颗树种标注的多模态（GSV、SkySat、PlanetScope、Sentinel‑2/1）子集，覆盖印度20个邦。 在10公里块交叉验证下，街景BIOCLIP-2模型在最常见5种树种的AUPRC达0.75，卫星时序模型与定位融合在AUPRC约0.55，显示多模态和时序特征显著提升分类效果。 受限于SkySat与街景覆盖不足、标签分布不均导致稀有树种训练难度大，以及目前卫星分类精度仍低于街景，难以直接用于高精度运营地图。

---

## 697. Fully Automated Text-Image Synthesis for Robust Text-Based Person Retrieval

**arXiv ID:** 2612.12379 | [PDF](https://arxiv.org/pdf/2612.12379v1)

**作者:** Delong Liu `[一作]` (Beijing University of Posts and Telecommunications), Zhicheng Zhao `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Generation` `Data Synthesis` `Diffusion model` `Large Language Model` `Image` `Text` `Multimodality`

提出了一套名为 TIPS 的自动化文本-图像配对生成框架，解决文本驱动人检索（TPR）在零样本、少样本和鲁棒性方面的挑战。 创新点在于：① 两个专用扩散模型——基于尺寸控制的 Seed Person Image Generator (SPG) 与身份保持的 Identity Preservation Generator (IDPG)，实现高保真、多样化且身份一致的合成人像；② 结合 LLM 进行多样化提示生成、MLLM 进行质量筛选与自动字幕生成；③ 引入 Test‑Time Augmentation (TTA) 的双编码器融合策略，提升检索精度且无需修改模型结构。 核心技术包括：LoRA 参数高效微调、Flux 及 Stable Diffusion 等扩散模型、基于文本与尺寸编码的条件控制、双潜变量注意力的身份保持、LLM（如 Qwen 系列）驱动提示生成、MLLM 质量评估与字幕生成、双编码器的 TTA 方案。 主要使用公开基准数据集 CUHK‑PEDES、ICFG‑PEDES 与 RSTPReid 进行实验，并通过 LUPerson、MALS 等合成/真实数据集进行对比；实验亦在 1% 少样本与零样本设置下验证。 与现有基线（IRRA、RDE、RaSa 等）对比，TIPS 在零样本、少样本和跨域泛化场景下平均提升 Rank‑1 与 mAP 约 10–30% 以上；在 1% 少样本时提升可达 90%+；TTA 进一步提升 2–3% 的 Rank‑1，整体表现远优于传统数据增强与预训练方案。 局限性包括：① 仍依赖大规模 GPU 与 LLM 资源，生成成本高；② 对极端多样化或罕见身份的生成质量与多样性可能不足；③ 生成图像与真实场景的分布匹配度仍有限，某些细粒度属性（如特殊服饰、姿态）生成效果不稳定。

---

## 698. Gaze as Images: Evaluating Frozen Vision-Language Encoders for Distinguishing Autism Subgroups by IQ

**arXiv ID:** 2612.12258 | [PDF](https://arxiv.org/pdf/2612.12258v1)

**作者:** Targol Bakhtiarvand `[一作]` (University of Colorado Colorado Springs), Adham Atyabi `[通讯]` (University of Colorado Colorado Springs)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Convolutional Neural Network` `Transformer` `Vision Language Model` `Image` `Video`

将自闭症儿童与典型发育儿童的注视数据渲染为热图，使用冻结的视觉-语言模型提取特征，并通过线性探针区分TD、ASD高智商组和ASD低智商组。 首次在多站点、儿童级别交叉验证下评估冻结VLM对自闭症亚组的三分类；对“shortcut”进行系统控制；并对比多种冻结图像编码器。 冻结的视觉-语言模型（Qwen2.5‑VL‑7B、CLIP ViT‑L/14、ResNet‑50、DINOv2）提取热图嵌入；PCA降维+逻辑回归线性探针；解释性归因和删除测试。 131名儿童（65 TD，33 ASD‑HI，33 ASD‑LI）来自三站点，观看四种刺激范式，累计1,711个共享电影试验。 与基线（年龄、录制站点、有效样本比例）、46条经典注视统计及其他冻结编码器比较；在儿童级别5折交叉验证中，VLM得到0.60平衡准确率（相对基线0.55），CLIP表现相近；留一站点时准确率下降，显示跨站点泛化受限。 样本量小、跨站点泛化差、热图特征受记录密度影响、IQ、年龄、性别等共线性难以完全分离；未进行模型微调、未结合视频内容，且在临床实用性尚未验证。

---

## 699. CrossWave enables reduced-sensing microscopy through cross-wavelength knowledge distillation

**arXiv ID:** 2612.12060 | [PDF](https://arxiv.org/pdf/2612.12060v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computational Engineering, Finance, and Science`

---

## 700. Characterizing Touching Graphs of Bi-infinite 1-intersecting Curve Arrangements

**arXiv ID:** 2612.12109 | [PDF](https://arxiv.org/pdf/2612.12109v1)

**作者:** Niloufar Fuladi `[一作]` (Charles University), Morteza Saghafian `[通讯]` (TU Wien)

**关键词:** `Computational Geometry` `Graph`

研究了简单1-相交无限曲线排列的触碰图结构，并给出了可实现图的完全判定。 首次将触碰图完全划分为两类：无环时为杠杆树森林，含环时为奇环加悬臂顶点；引入“圣图”概念并给出构造实现；给出触碰点上界n与x单调下界n-1，并证明n^3/2上界。 利用平面几何变换、拓扑简化、交叉与触碰的线性/顺序分析、伪圆转换、递归构造与组合计数。 无实验数据集，全部为理论证明与组合计数。 通过与已知的n-1、O(n^3/2)等上界对比，证明在所有无环排列中n-1是最优，奇环结构达到n；对于任意排列给出O(n^3/2)上界，优于此前未被证实的线性上界。 仅适用于可截断为圆盘边缘端点的bi‑infinite曲线，未解决一般Jordan弧的情况；结构描述在有间断或非平面设置下仍待扩展。

---

## 701. Remember, but Drop the Clocks: Training-Free Denoising Residuals for Multimodal Diffusion Language Models

**arXiv ID:** 2612.11920 | [PDF](https://arxiv.org/pdf/2612.11920v1)

**作者:** Federico Melis `[一作]` (University of Modena and Reggio Emilia), Lorenzo Baraldi `[通讯]` (University of Modena and Reggio Emilia)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Vision Language Model` `Transformer` `Diffusion model` `Large Language Model` `Multimodality`

提出一种无训练的跨步残差机制，在扩散语言模型的每一步中将上一步的注意力输出在扣除其时间分量后加到当前步，重新利用过去的计算； 创新点在于发现并校正了多模态扩散模型隐藏状态中嵌入的不同 token 状态（mask 与 decoded）下的时间信号（state clocks），并通过简单的残差融合而无需额外训练； 主要技术包括注意力残差迁移、token‑state 细化的时钟估计（state clocks）、无训练的残差加权（β=0.3）以及对多模态扩散模型的直接插拔； 实验使用了多模态理解模型（LaViDa、LaViDa‑Reason、LLaDA‑V、MMaDA‑MixCoT、LaViDa‑O）与统一生成模型（MMaDA‑Base、MMaDA‑MixCoT、LaViDa‑O、Dynin‑Omni、Lumina‑DiMOO），并在 MathVision、ScienceQA、MathVerse、MathVista、TextVQA、VQAv2、DocVQA、ChartQA、InfoVQA、MIA‑Bench、MM‑IFEval、GenEval‑1/2、DPG‑Bench 等基准上评估； 与现有无训练干预方法（MPD‑PAC、PSP、PSP+VRG、ST‑Veto）对比，平均推理准确率提升至 7.2 分（最高提升 14.2 分），在并行解码（K=2/4）时也能显著弥补步数减少导致的性能损失； 局限性包括对不同架构的适应性差异（某些模型收益有限），仅在多模态扩散框架内有效，且需要对时钟进行精细校准，超大 β 可能导致性能下降。

---

## 702. OctGrow: Efficient 3D Generation via Sparse Octree Growth

**arXiv ID:** 2612.12698 | [PDF](https://arxiv.org/pdf/2612.12698v1)

**作者:** Liewen Liao `[一作]` (Shanghai Jiao Tong University), Ming Yang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Flow-based Model` `Mesh`

提出一种通过稀疏八叉树增长的尺度对齐几何细化与节点潜变量传输的新型3D生成框架OctGrow； 通过引入保守表面密度（CSD）与稀疏八叉树流（SOF）两项技术，实现几何域与潜变量在各尺度上的同步推进，并实现流水线并行推理，显著降低计算量； 核心技术包括保守表面密度（CSD）表示法、稀疏八叉树流（SOF）及其稀疏重噪算法、条件流匹配、软先验与流水线并行推理； 在ABO、HSSD、3D-FUTURE与ObjaverseXL等大规模3D数据集上训练，并在Toys4K数据集上进行评估； 与现有方法（如TRELLIS-L）对比，OctGrow在Toys4K上保持或提升渲染质量，同时生成器FLOPs降低80.2%，单GPU端到端延迟提升2.27倍；低配置下亦实现更高速度/能效； 局限性包括相较于基线的几何覆盖度（FD_P更高）、单请求延迟提升有限、仅在64³潜变量分辨率下验证，且对更高分辨率和多数据集的适用性待进一步研究。

---

## 703. vla-hip: Real-Time Vision-Language-Action Inference on an AMD APU with HIP Kernels and Reference-Gated Numerics

**arXiv ID:** 2612.13120 | [PDF](https://arxiv.org/pdf/2612.13120v1)

**作者:** Alex He `[一作]` (Advanced Micro Devices, Inc.), Andy Luo `[通讯]` (Advanced Micro Devices, Inc.)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Vision-Language-Action Model` `Vision Language Model` `Multimodality` `Benchmark`

实现了一个在AMD APU上统一的HIP推理引擎，支持11种VLA策略并提供低延迟推理。 创新点在于针对VLA调用的极小行数矩阵优化了WMMA GEMM、融合操作、图捕获及INT8权重，显著提升速度并降低能耗。 使用了HIP编程、WMMA GEMM、FP16/INT8混合精度、图捕获、FP16注意力、BFloat16默认精度、C++ API以及开源的GGUF格式。 使用公开的VLA模型权重（SmolVLA, π_0.5, GR00T N1.7, VLA-JEPA, TurboVLA, VLA-Adapter, Xiaomi‑Robotics‑0/1, LingBot‑VLA‑V2, X‑VLA, LingBot‑VA）以及LIBERO、RoboCasa、RoboTwin、GEAR‑SONIC等仿真场景。 通过与CPU参考引擎、vla.cpp ROCm后端、PyTorch ROCm后端进行基准比较，平均速度提升为7.9–22.7×，能耗降低3–13×；闭环测试成功率与CPU参考几乎相同，系统级演示中推理延迟比PyTorch低一半，30分钟稳定运行。 局限性包括仅在gfx1151 APU上测试、未支持CDNA或其他GPU架构、仅针对部分模型提供C++实现、仿真闭环而非真实机器人、X199硬件未验证、部分基准使用不同工作负载、未包含实时内核等。

---

## 704. Beyond Pooled Corruption Scores: A Frozen-Support Audit for Offline Reinforcement Learning

**arXiv ID:** 2612.12125 | [PDF](https://arxiv.org/pdf/2612.12125v1)

**作者:** Yi Liu `[一作]` `[通讯]` (University of Science and Technology of China), Yi Liu (University of Science and Technology of China)

**关键词:** `Machine Learning` `Robotic Intelligence` `Anomaly Detection` `Sequential`

开发了冻结支持审计协议，用于评估离线强化学习中对腐败数据的干预分配，突出稀缺干净样本与密集腐败样本的处理。 通过在腐败前冻结行为支持，并将相同扰动集合分别放置在稀疏与密集区域，揭示AUC与操作点的逆转；提出REC FIR、DEC recall和MCC AUC等新评估指标。 使用kNN稀缺性坐标、交叉拟合奖励预测、行为动作负对数似然、鲁棒Q学习（RIQL）、鲁棒决策变换器（RDT）等方法；结合Bellman回归分析覆盖与偏差。 D4RL基准中的中等规模数据集：HalfCheetah、Hopper、Walker2d等。 在不同腐败位置（稀疏vs密集）下比较AUC、DEC recall等指标；发现密集放置虽提升AUC，却降低DEC recall，验证审计有效；RIQL与RDT在稀疏干净样本上的抑制更强，但在密集腐败样本上表现不足。 评估范围局限于奖励或动作扰动，未覆盖所有鲁棒方法；需要在更复杂多任务环境中进一步验证；对稀疏支持估计误差的敏感性仍需研究。

---

## 705. Witnessing Discrepant Multi-Agent Behavior in Wargaming Simulations

**arXiv ID:** 2612.12278 | [PDF](https://arxiv.org/pdf/2612.12278v1)

**作者:** Anastasia S. Georgiou `[一作]` (Johns Hopkins University), Dimitris G. Giovanis `[通讯]` (Johns Hopkins University)

**关键词:** `Multiagent Systems` `Explainability and Interpretability` `Representation Learning` `Reinforcement Learning` `Time Series` `Graph`

本文提出一种可解释的几何与功能结合框架，用以对多智能体轨迹集合进行比较，区分由不同隐藏策略引起的行为差异； 创新点在于将可分形状张量(SST)的几何表示、弹性功能数据分析(FDA)与最大均值差异(MMD)三者融合，既能捕捉全路径的空间组织，又能提取时间-幅度分离的交互动态，并通过MMD witness实现可解释的轨迹级别差异排序； 采用SST实现轨迹分解为规模与摆动子空间，利用Grassmann和SPD流形距离进行几何编码；使用SRSF、时间扭曲与vPCA/hPCA进行弹性功能分析；最后在流形的切空间上使用高斯核MMD进行分布比较与witness评分； 实验数据来自StarCraft Multi-Agent Challenge（SMAC）标准25对25海军陆战队地图，设置基准“panic”策略与混合策略（5名追击者），共10条独立回合； 通过MMD witness对SST、FDA以及L²-PCA基线进行对比，发现SST的SPD分量与FDA的hPCA分量对追击子群的识别精度最高，精确率和召回率均超过0.85，明显优于单纯几何或功能表示； 局限包括：仅使用单一地图与有限的策略集；功能特征仅为“与敌方质心距离”，未探索多维特征；数据量受限于10回合，未评估大规模或在线场景；并未考虑部分可观测、动态环境或异构智能体等更复杂情况。

---

## 706. DreamLite2: Efficient On-Device Image Generation and Editing with Hybrid Diffusion Transformer

**arXiv ID:** 2612.12225 | [PDF](https://arxiv.org/pdf/2612.12225v1)

**作者:** Haoxiang Rao `[一作]` (ByteDance), Daniel K. Du `[通讯]` (ByteDance)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Diffusion model` `Flow-based Model` `Image` `Text` `Multimodality` `Benchmark`

DreamLite2 是一种 0.39B 参数的混合注意力 Diffusion Transformer，能够在移动设备上完成 1024×1024 的文本到图像生成，以及单图和多图指令驱动的图像编辑。 其创新点包括：1）混合全注意力与线性注意力的层级结构和轻量化的空间压缩/重构翼；2）三维 RoPE 使多图源与空间位置可区分；3）渐进式多任务预训练与任务专门化后训练（OPD + RL）形成生成与编辑专家，再通过多教师 OPD 整合；4）两阶段步数蒸馏（on‑policy step distillation + DMD2）实现 4 步高质量推理；5）轻量化 VAE（TAEF2）与 Qwen3.5 文本编码器的高效融合。 使用的关键技术包括：扩散模型、流匹配（flow‑matching）训练、线性注意力、on‑policy distillation (OPD)、奖励反馈学习 (RL)、DMD2 分布匹配蒸馏、3D‑RoPE、轻量化 VAE、以及多任务进阶训练和两阶段蒸馏。 训练采用大规模过滤后的 SFT 生成与编辑数据；评估使用 GenEval、GenEval2、DPG‑Bench、Qwen‑Image‑Bench、ImgEdit‑Bench、GEdit‑Bench、REDEdit‑Bench 和 MoI‑Bench 等公开基准。 与现有的移动端基线（SnapGen、DreamLite、Mobile‑O、Looped‑DiT 等）以及服务器端模型进行比较，DreamLite2 在文本生成与编辑任务上均取得了更高的分数或相近的质量，同时在四步推理下 1024×1024 的生成/编辑可在 iPhone 17 Pro 上实现 <3 s 的延迟，显著优于 Looped‑DiT 的 9 倍延迟，整体性能在 MoI‑Bench 上获得最高分。 主要局限包括：文本渲染精度不足，无法准确呈现长短语或复杂排版的文字；目前聚焦人像与局部编辑，未针对更广泛场景；Android 端多图编辑时延迟随参考图增多而显著上升。

---

## 707. PIDSBench: Towards Solid Ground for Evaluating Provenance-based Intrusion Detection

**arXiv ID:** 2612.12181 | [PDF](https://arxiv.org/pdf/2612.12181v1)

**作者:** Lingzhi Wang `[一作]` `[通讯]` (University of South Carolina), Lingzhi Wang (University of South Carolina)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Large Language Model` `Time Series` `Tabular` `Benchmark`

针对基于来源的入侵检测系统（PIDS）的评估方法进行改进，提出分层攻击注释、时间加权实体检测精度（TW-EDP）和TTP检测精度（TTPDP）两种新指标，并构建了基于LLM驱动用户行为模拟的可重放数据集框架 PIDSBench。 ①分层注释框架实现多级攻击实体标注，消除粗粒度标签带来的误差；②两种新的阈值无关指标，能衡量检测的早期性和TTP覆盖度；③基于LLM的动态用户模拟器生成多样化、可重放的正常活动，提升数据集真实性并消除单事件快捷路径。 采用LLM（Claude Sonnet 5）驱动的计算机使用代理进行日常行为模拟；利用现有攻击模拟工具（Atomic Red Team、MITRE Caldera 等）生成攻击脚本；使用 PIDSMaker 框架重现并评估现有 SOTA PIDS；设计并实现分层注释与 TW-EDP、TTPDP 计算脚本。 主要使用 DARPA Engagement 3（CADETS、THEIA、CLEARSCOPE）作为对照；构建 PIDSBench 数据集，包括 Office 与 Dev 两个正常场景与五条攻击链（A1.1、A1.2、A2.1、A2.2、A2.3）共 10 个检测场景；实验中还使用了 PIDSMaker 自带的原始数据集以复现结果。 通过在新数据集上对两套 SOTA PIDS（Orthrus、Velox 等）进行评估，比较 ADP、AUROC、TW-EDP、TTPDP 等指标，结果显示：①新指标可显著改变检测器排名；②分层注释将 ADP 变动高达 63%；③PIDSBench 数据集消除了单事件快捷路径，检测器在不同正常场景下性能差异显著；总体而言，检测器在 Office 场景表现优于 Dev 场景，且对含有规避技术的攻击检测更为稳健。 ①实验规模有限，只评估了 PIDSMaker 支持的八个检测器；②使用的攻击链仅来自现有模拟工具，缺乏更复杂或自动化生成的攻击；③检测器在不同随机种子下表现不稳定；④对长时记忆模块的影响未在长时间或高度混合攻击场景中充分验证；⑤新数据集仍需进一步扩展以覆盖更多真实场景和技术。

---

## 708. RoboCommons: Open, Evolving Evaluation for Generalist Robot Policies

**arXiv ID:** 2612.12064 | [PDF](https://arxiv.org/pdf/2612.12064v1)

**作者:** Yi Ru Wang `[一作]` (University of Washington), Dieter Fox `[通讯]` (University of Washington)

**关键词:** `Robotics` `Robotic Intelligence` `Benchmark` `Transformer` `Large Language Model` `Vision Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Agentic AI` `Text` `Multimodality`

构建了一个基于语言的任务编排系统，能将用户自然语言描述的评估需求转化为可执行、可验证的机器人操作任务，并在多种仿真框架中运行，形成可持续扩展的共享任务仓库。 创新点在于实现了开放式、持续可扩展的评估机制：通过语言驱动的任务生成、自动验证管线和难度校准评分，让评估随机器人能力的提升而动态演进，而不再受限于预先设计的固定任务集。 技术组合包括大型视觉语言模型（VLM）与LLM生成器、模板与LLM混合代码生成、多工具代理框架、MuJoCo仿真、Rasch模型难度校准、以及自动化验证与任务修复流程。 使用了300多条从blocks、kitchen、LIBERO三大域生成的任务，评估8个通用操纵策略，覆盖15个策略-框架组合，基准环境包括RoboEval Blocks、MolmoSpaces Kitchen、LIBERO等。 通过将任务成功率与Rasch校准评分相结合，并采用自适应任务选择提升信息量来比较策略。结果表明难度校准后对齐排名准确率从75.6%提升至83.2%，在预算有限时可将评价成本降低约25%，且不同任务族能揭示策略的特定优势与瓶颈。 局限性包括验证管线过于保守，可能拒绝部分合法任务；评估高度依赖仿真，真实硬件迁移尚需进一步验证；未将策略本身纳入验证循环，难以全面检验语义与时序一致性；缺乏丰富的人工后置审核与细粒度语义对齐。

---

## 709. Finding k-MDB on Bipartite Graphs

**arXiv ID:** 2612.12144 | [PDF](https://arxiv.org/pdf/2612.12144v1)

**作者:** Kiyaan Pillai `[一作]` (Colgate University), David Perkins `[通讯]` (Colgate University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

提出并求解最大k-缺陷边二分团（k‑MDB）问题，针对含噪声的二分图寻找既完整又可容忍k个缺失边的二分团； 设计了两种新的确定性启发式（双贪婪、映射团）和一种蚁群优化（ACO）求解器，并提出比传统相邻-消减更强大的图简化技术； 采用基于邻居共现的成本贪婪填充、映射到单侧图的最大团搜索、以及蚁群中基于度、全局度和信息素的概率采样等算法； 在来自Konect和Amazon Review的真实二分图上进行实验，并在每张图中注入已知的θ‑θ二分团以保证存在解； 与唯一的基线θ‑启发式比较，结果显示：映射团在θ‑k≤4时在解质量与速度上最优；ACO在θ‑k≥5时能匹配或超越基线但耗时约为映射团的10倍；双贪婪在某些大图上比基线更好但总体效能最低； 局限性包括：分支与枢轴的精确求解仅在小图上完成；实验用的二分团是人工注入的，可能不具代表性；简化方法在高θ‑k下可能过度剪枝；启发式虽保证缺失边≤k，却不总能满足θ-可行性。

---

## 710. A dataset of phishing and legitimate emails with human classification judgments and psychometric profiles

**arXiv ID:** 2612.13187 | [PDF](https://arxiv.org/pdf/2612.13187v1)

**作者:** Giuseppe Desolda `[一作]` (University of Bari Aldo Moro), Cesare Tucci `[通讯]` (University of Bari Aldo Moro)

**关键词:** `Cryptography and Security` `Classification` `Large Language Model` `Text` `Tabular`

本研究构建并公开了一个包含36封模拟英语电子邮件（18封钓鱼邮件、18封合法邮件）的数据集，并将其与541名受试者的心理特征（人格、情绪智力、说服易感性）以及对邮件的识别判断（判断与置信度）关联起来，形成三张互相关联的表格。 创新点包括：① 将邮件内容特征、心理学变量和LLM辅助的语义标签整合在同一数据集；② 通过三次ChatGPT读取、双人工审核与裁定，提供高可靠性的语义注释；③ 采用实验设计收集多主体多邮件的交叉响应，支持对受试者属性与邮件特征交互效应的联合分析。 技术手段主要为：Python自动化特征提取管道（文本、HTML、URL、可读性、情感等）；使用Prolific平台进行在线实验；采用三轮ChatGPT提取语义特征，双评审+裁定；利用标准化问卷（BFI-2‑XS、StP‑II‑B、TEIQue‑SF）计算心理指标。 数据集包括：1）邮件表（36封邮件，143列特征）；2）受试者表（541人，29列心理与绩效指标）；3）受试者–邮件响应表（6,479条记录）。 比较方法：根据设计时的“难度”标签与实际识别准确率对比；钓鱼邮件准确率随难度递减（89.2%→76.4%→59.2%）；合法邮件准确率不随难度递增；对语义标签的人工审核达成一致率≈96.9%，Cohen κ中位数为0.944。 局限性：① 邮件为模拟HTML，缺乏真实邮件的完整元数据（头信息、认证等）；② LLM读取来自同一助手且未独立验证，评审未盲评；③ 合法邮件没有“难”标签；④ 仅记录判断与置信度，未包含点击行为；⑤ 受试者样本受地区与语言限制；⑥ 数据发布尚待审核。

---

## 711. MotionMontage: Towards Controllable Cinematic Human-Camera Motion Generation

**arXiv ID:** 2612.13372 | [PDF](https://arxiv.org/pdf/2612.13372v1)

**作者:** Ruizhang Xu `[一作]` (Tsinghua University), Xiu Li `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Rectified Flow` `Video` `Text` `Multimodality`

构建了包含多镜头、局部特写和硬切点的大规模人机相机数据集 MotionMontage，并提出 MontageDiT 通过共享时间网格的流匹配扩散变换器实现一次性生成 3D 人体动作与多镜头相机轨迹。 ①在同一生成过程中同时处理连续动作、局部特写与硬切点；②使用 Shot‑masked attention、低通滤波头和图像空间框架损失，使相机跟随局部动作且在切点保持跳转；③融合程序合成与电影重建的双源数据，提供丰富的标注。 使用扩散模型（Motion DiT + Camera DiT）、rectified flow 匹配、Shot‑masked attention、低通滤波头、投影与射线框架损失、文本到动作的跨模态注意力以及统一时间网格的同步采样。 MotionMontage：269,431 条序列（539.8 小时），包含 168,927 条合成序列与 100,504 条电影重建序列，标注多镜头、特写、切点和目标身体部位。 与 DIRECTOR（单镜头相机生成）和 PulpMotion（联合生成）对比。MontageDiT 在相机 FID、CLaTr‑Score、框架 Fréchet 距离、离框率等指标均显著提升；多镜头生成保持动作连续且目标几乎不离框。 仅支持单一人物、仅基于文本 + 相机脚本；缺乏多人物交互、相机运动与动作的动态适配；训练依赖大规模文本模型与人工筛选，难以直接迁移到更复杂场景。

---

## 712. MICS-Bench: A Benchmark of Foundation Models for Medical In-Context Segmentation

**arXiv ID:** 2612.13165 | [PDF](https://arxiv.org/pdf/2612.13165v1)

**作者:** Huamin Wang `[一作]` (University of Electronic Science and Technology of China), Guotai Wang `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Benchmark` `Domain Adaptation` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Biomedical Data` `Multimodality` `Magnetic Resonance Imaging` `Computed Tomography` `Positron Emission Tomography` `Ultrasound`

提出并实现了MICS-Bench基准，用统一的原型匹配框架评估19种基础模型在无训练医学影像分割中的ICL能力。 首次构建跨9种影像模态、38个分割目标的训练免费ICL评测基准，系统比较一般域、跨模态、医学专用模型，并分析支持图像扰动对鲁棒性的影响。 基于预训练视觉编码器的冻结特征提取，前向原型生成与密集相似度匹配进行分割，比较SAM、DINO、CLIP等多种预训练范式。 收集17个公开数据集，涵盖CT、MRI、X光、超声、视网膜、OCT、皮肤镜、内镜、PET等9模态，共38个解剖/病灶目标。 采用一/三/五-shot ICL，使用Dice和ASSD评价；SAM3平均Dice48.8%最高，SAM3和MedSAM在多数模态领先；自监督模型可与监督模型竞争；但不同模态表现差异大，PET/OCT性能相对低。 只使用2D编码器和切片级处理，未利用3D模型；仅冻结视觉编码器，未探索模型专用解码器或自适应策略；医学专用模型受预训练域限制，跨模态通用性不足；对支持图像扰动敏感性仍需提升。

---

## 713. Efficient Online Anomaly Recovery from Memory for Robotic Systems

**arXiv ID:** 2612.12156 | [PDF](https://arxiv.org/pdf/2612.12156v1)

**作者:** Marla Eisman `[一作]` (University of California, Berkeley), Francesco Borrelli `[通讯]` (University of California, Berkeley)

**关键词:** `Robotics` `Anomaly Detection` `Robotic Intelligence` `Time Series`

开发了一种基于模型预测控制的在线异常恢复框架，通过监测关键假设并检索/学习行为库来修复机器人运行中的异常。 将异常建模为响应模型变化，并通过已存异常键与行为库匹配实现快速检索；使用关键查询、证书检查和学习新键的机制，使机器人能自适应未知异常。 模型预测控制（MPC）、误差检测器、Hotelling's T²过程监控、线性响应模型拟合、行为库检索与证书（闭环仿真）以及基于键的学习机制；实验使用MuJoCo仿真和四足机器人。 仿真中共生成870条运行，包含29类异常（定位、参考、执行器、命令路径、环境）各三种严重度，10个种子。 与基线MPC、保守MPC、仅安全网、完整重拟合等对照；在失效运行中恢复率从13%提升至45%，安全违规率下降57%，每次检索平均只需一次证书检查。 仍受限于已预设行为库，无法恢复推力/风/电池下降等突发事件；对完全未知的异常需要长时间搜索；方法在硬件上尚未验证。

---

## 714. From Unstructured Sparsity to Structured Execution for Sparse-Dense Matrix Multiplication on CPUs

**arXiv ID:** 2612.13422 | [PDF](https://arxiv.org/pdf/2612.13422v1)

**作者:** Habib Aouinti `[一作]` (University of Rennes), Olivier Sentieys `[通讯]` (University of Rennes)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Transformer` `Benchmark`

提出了BRIK，一个不需要调优的稀疏-稠密矩阵乘法（SpMM）框架，通过HiBIT层次位图格式将不规则稀疏矩阵转化为结构化的SIMD可执行视图，并使用分析式视图选择器在执行前决定最佳执行路径。 创新点在于：1) HiBIT实现了高压缩且能暴露局部稀疏模式；2) 构造了两种互补的执行视图（行所有者与掩码协作），并在不执行任何候选内核的情况下，通过数据移动估算、占用率、缓存占用等指标零试验地选取最佳视图；3) 通过预编译的微核实现SIMD化，避免运行时生成，保持无调优、无搜索的特性。 采用的技术包括层次位图压缩（HiBIT）、按行或按掩码重新组织执行视图、基于数据移动和缓存占用的分析式选择器、AVX-512/AVX2 SIMD微核、并行任务分配、线程数自适应、以及预编译的多精度（FP32/FP64）微核。 使用了4186个深度学习权重矩阵，涵盖ResNet-18/50、Transformer（DLMC）和OPT-125M等模型的多种稀疏化方法（结构化、混合、幅值、随机、变分dropout、L0稀疏等），并覆盖了50%-99%不等的稀疏率。 与oneMKL CSR、TACO、Sparse Register Tiling、Rosko等基线在四台CPU（AMD EPYC 7282/7443、Intel Xeon Gold 5118/6254）上进行对比。结果显示：压缩率最高、视图选择正确率85.5%（比基线低2.5%），整体速度提升1.45×~5.53×，DRAM流量显著下降，端到端延迟更低，且在不同线程数和模型上保持优异性能。 局限性包括：仅针对CPU；对极宽稠密矩阵仍受限于预编译微核；准备阶段仍有一定成本；未覆盖稀疏-稀疏乘法与GPU实现；掩码词典固定为15种非空模式，可能不适用于更复杂的局部模式。

---

## 715. Rehearse, Then Act: Safe, Constrained Long-Horizon Manipulation with a Digital Twin

**arXiv ID:** 2612.12095 | [PDF](https://arxiv.org/pdf/2612.12095v1)

**作者:** Jaeyoun Choi `[一作]` (Massachusetts Institute of Technology), Chuchu Fan `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

在长周期、带有空间和时间约束的机器人操作任务中，引入了数字孪生中的程序排练与基于约束的搜索机制，以提前预测并验证每一步的几何可行性与时间预算。 创新点在于：①将视觉‑语言模型（VLM）生成的程序与数字孪生结合，通过物体级和关键姿态两级检查提前识别对后续操作不利的序列；②当初始程序被拒绝时，利用成本导向的深度优先搜索在可行方案空间内重新规划物体放置顺序和目标位置；③在执行阶段对每个技能进行完整路径排练，进一步避免碰撞和抓取失败。 技术主要包括：VLM（GPT‑6 Astra）生成程序与多种放置选项；RGB‑D 摄像头与物体/环境模型构建数字孪生；基于物理模拟的物体级预测与关键姿态检查；基于时间和空间成本的搜索与约束评估；以及在执行时的技能排练与错误恢复。 使用的数据集/实验环境：①仿真环境下的空间约束堆叠任务和时间约束烹饪任务；②真实 Franka Panda 机器人与 Robotiq 2F‑85 抓手在五种布局下的托盘堆叠；③SafeLIBERO、LIBERO‑PRO 与 LIBERO‑Constrained 安全基准测试。 与三种基线（直接执行VLM程序、加入自检与场景重置、基于模拟姿态的执行）对比，系统在空间任务上将成功率从 13.3% 提升至 93.3%，在时间任务上从 44.4% 提升至 94.4%；在真实机器人任务中实现 100% 成功；在 SafeLIBERO 基准上达 98.3% 的任务与安全联合成功率，显著优于之前的 81.3% 和 81.8%。 局限性包括：①对数字孪生的建模精度和相机标定依赖较高，姿态误差会影响排练判定；②VLM 对程序的生成质量有限，若初始程序缺乏足够的可行选项，搜索可能耗时较长或无法找到方案；③目前只关注几何可行性与时间约束，对动态环境或非结构化障碍的适应性不足；④计算开销主要集中在物理仿真与多路径搜索，实时性在极限情境下仍需改进。

---

## 716. IGAS: Imagination-Guided Automated Attack Search for World Models

**arXiv ID:** 2612.12801 | [PDF](https://arxiv.org/pdf/2612.12801v1)

**作者:** Junjian Zhang `[一作]` (National University of Defense Technology), Zhaoquan Gu `[通讯]` (Harbin Institute of Technology)

**关键词:** `Artificial Intelligence` `Adversarial Attack` `Reinforcement Learning` `World Model` `Time Series`

本文提出了IGAS，一种针对世界模型代理的自动攻击搜索方法，利用代理内部目标与隐含想象来寻找最有效的攻击配置。 创新点在于将架构感知的攻击配置库（WACL）与配额平衡自适应搜索（QBAS）相结合，通过想象引导候选筛选和历史重用，在有限评估预算下高效定位强攻击。 所采用技术包括：世界模型管线中的多种目标（策略、价值、潜在、RSSM、想象）设计、想象引导候选筛选（IGCS）、配额平衡自适应搜索（QBAS）、持久化真实评估历史、双重排名的真实评估分配，以及标准攻击族（APGD、FAB、Square等）。 实验使用了DeepMind Control Suite（10项任务）和MetaWorld（10项任务）以及四个基于RSSM的代理（DreamerV3、R2‑Dreamer、Dreamer‑Pro、Dreamer‑InfoNCE）。 与WMAttack、Random和PGD在16次真实评估预算下对比，IGAS在DMC上平均提升约24.2%的Utility，在MetaWorld上提升约26.4%，并且在达到共享Utility阈值时所需评估次数和累计时间均显著减少，同时在奖励与成功率下降方面表现更优。 局限性包括：评估仅在白盒仿真环境和固定种子下进行，主要针对RSSM代理，想象动态的准确性可能限制搜索质量，非RSSM模型或真实环境中的效果尚未验证，且Utility的加权可能未完全捕捉攻击效果。

---

## 717. Mind the Floor: How Much of a Temporal Video Benchmark Needs No Video?

**arXiv ID:** 2612.11940 | [PDF](https://arxiv.org/pdf/2612.11940v1)

**作者:** Monish Soundar Raj `[一作]` `[通讯]`, Monish Soundar Raj

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Video` `Time Series` `Sequential` `Benchmark`

本文研究了视频理解基准中的内容无关“floor”分数，揭示了标签长度习惯对模型排名的显著影响。 创新点在于提出内容无关floor、长度校准（length‑calibrated）以及约定匹配（convention‑matched）三种评估指标，并通过预注册实验验证标签长度习惯导致的排名差异。 技术手段包括构建无视频输入的预测器、cIoU与长度因子校准、对照实验（时间打乱、填充等）以及统计检验（Kendall τ、bootstrap）来评估模型性能。 使用23个时间序列基准，涵盖 ActivityNet Captions、Charades‑STA、QVHighlights、Kinetics‑GEBD、NExT‑GQA、ReXTime、E.T. Bench 等公开数据集。 与公开视频 LLMs 的对比表明，内容无关预测器可获得约 79% 的最佳分数；在大多数基准上，长度校准后模型排名更稳定、性能提升，显示出真实的定位能力。 局限性包括协议差异、模型训练背景不同、仅使用公开模型以及缺乏第三方标签，导致难以完全分离标签习惯与模型实际能力的混合影响。

---

## 718. SARCache: Controlling Forecast Age in Diffusion Transformers

**arXiv ID:** 2612.11769 | [PDF](https://arxiv.org/pdf/2612.11769v1)

**作者:** Ben Gao `[一作]` (Shanghai Artificial Intelligence Laboratory), Yuqiang Li `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Diffusion model` `Score-based Model` `Image` `Audio` `Video`

提出了一种针对扩散Transformer的残差缓存方法SARCache，在推理过程中使用有限窗口预测残差变化，然后返回最近观测残差以继续重用。 创新点在于将预测持续时间与缓存刷新时机分离；通过有限预测窗口和“返回观测”策略降低残差误差，同时保持重用次数；并给出了理论误差上界与实验验证。 核心技术包括：残差缓存（Transformer堆栈最终特征与输入嵌入之差）、线性残差预测、频域滤波与累积变更信号的刷新控制器、有限预测窗口策略以及对比的“持久预测”与“无限预测”政策。 主要实验数据集为 Qwen-Image-2.1（图像生成）和 H3（音频-视频生成），在 Qwen-Image-2.1 上使用 13 次完整评估进行基准测试。 与传统的全评估、无限预测以及“保持最终预测”方法相比，SARCache 在相同的 13 次完整评估下，4 步预测窗口可使平均 LPIPS 降低 29.2%（相对无限预测）和 15.1%（相对持久预测），实现 1.85× 的加速同时保持 LPIPS 0.0126 的质量；在不同刷新调度和模型上也表现出更优的速度‑质量折衷。 局限性包括：预测窗口长度需要针对模型和刷新策略进行手动调优；方法仅对 Transformer 堆栈的残差有效，可能不适用于所有类型的扩散模型；在模型趋势突变或噪声较大时，预测误差仍可能较大；实验主要集中在特定模型，缺乏跨模型的广泛验证。

---

## 719. Vista: A Detect-then-Verify Framework for Zero-Shot Multivariate Time Series Anomaly Detection

**arXiv ID:** 2612.12423 | [PDF](https://arxiv.org/pdf/2612.12423v1)

**作者:** Yichun Wang `[一作]` (Tsinghua University), Qi Zhang `[通讯]` (Microsoft)

**关键词:** `Machine Learning` `Anomaly Detection` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Time Series` `Multimodality`

提出了一个训练无关的“检测‑验证”框架，用统计方法快速全流扫描并产生结构化异常声明，然后用大语言模型在局部窗口内验证并精确定位多通道时间序列异常。 创新点在于：①将高召回的统计筛选与低成本的LLM验证分离；②通过结构化异常声明、跨通道摘要和批量验证减少LLM调用；③提供SNR分解诊断，量化统计预过滤与验证增益；④支持多模态（文本/视觉）和多模型后端。 使用九种无标签统计检测器（点尖、水平/方差突变、平滑趋势、频率偏移、PCA残差、相关性破裂等），LLM验证基于DeepSeek‑Flash、GPT‑5.2等大语言模型，并通过索引窗口和跨通道汇总构造提示。 在11条连续多通道流上评估，包含2,000–350,000步、5–66通道的合成流（SYNTH1/2）、工业监测流（GECCO、CATS、SMD、Exathlon、SWaT），并与公开统计基线和零样本LLM/VLM基线对比。 与零样本LLM/VLM基线相比，框架在所有流上均提高了事件定位（平均/中位点F1提升约30%，关联F1平均0.777），显著降低API调用（80.2%成本下降）并在长流上降低时延至63.3%；在多模型和多模态实验中保持或超过基线性能。 局限性包括：①召回受Stage 1覆盖率限制，稠密高维短流时Stage 1会标记过多正常区间导致CPU/验证开销增大；②仅在离线批处理下实现，需改为滑动参考窗口以支持实时流；③对极少见异常类型的检测仍依赖统计预筛选，无法完全替代学习型模型。

---

## 720. Application Papers in the Age of AI: Towards Greater Impact in the Domain Sciences

**arXiv ID:** 2612.12247 | [PDF](https://arxiv.org/pdf/2612.12247v1)

**作者:** Haichao Miao `[一作]` (Lawrence Livermore National Laboratory), Peer-Timo Bremer `[通讯]` (Lawrence Livermore National Laboratory)

**关键词:** `Human-Computer Interaction` `Large Language Model` `Prompt Engineering` `Image` `Mesh`

提出了 Application Cards（AppCards）作为替代传统应用论文的格式，包括人类聚焦摘要和可供代理执行的规范，并通过圆柱形线圈内部摄影测量案例验证其有效性。 创新点在于将应用研究成果拆分为面向人类与 AI 代理的两份文档，利用平台追踪使用与复现，显著降低论文写作负担并促进跨域复现。 利用大语言模型（Codex、GPT 6 Astra 等）自动生成代码与卡片；结合可视化、摄影测量与测量技术构建工具；使用 Hugging Face 或 AppCard Hub 等平台托管卡片。 以圆柱形铜线圈内部的摄影测量数据为案例，包括相机捕获的图像与重建的 3D 网格。 通过让 GPT 6 Astra 分别依据 AppCard 规范和传统论文重建工具，评估功能完整性、代码行数和裂纹追踪准确性，结果显示 AppCard 方式恢复的功能更完整、代码更简洁且性能更优。 局限性包括对商业 LLM 及其可访问性的依赖、数据许可限制导致复现受限、缺乏统一评估指标、以及对规范的人工理解与审稿流程可能产生误差。

---

## 721. Isolating the Design Factors That Reduce the Cost of LLM-Based Product Attribute Correction

**arXiv ID:** 2612.11724 | [PDF](https://arxiv.org/pdf/2612.11724v1)

**作者:** Gouillermo Mosse `[一作]` (Wayfair), Ryan Maunu `[通讯]` (Wayfair)

**关键词:** `Databases` `Optimization` `Transformer` `Large Language Model` `Image` `Text` `Multimodality`

本文在电商产品目录中通过AI辅助设计探索和受控消融实验，系统性评估并部署了多种验证系统改进方案； 创新点在于将开放式AI探索结果转化为可执行的受控消融路径，并以成本每100净纠正为指标进行量化； 采用了Gemini 3.1 Flash Lite预览LLM、图像网格压缩、可操作的属性定义、SKU级标签分离以及标签类型路由等技术； 使用了包含16,030个属性元组的样本，拆分为实验集1,018个、消融集5,040个、以及留出测试集9,972个； 通过比较不同设计因子对成本每100净纠正（$/100NC）的影响，发现图像网格压缩和可操作定义分别带来约20%和10%的平均成本下降；在测试集上，按顺序部署四个因子后成本从$0.556降至$0.210，降低了62%； 局限性包括仅在单一零售商目录和标签本体上验证，未覆盖多价格方案；对模型迁移、持续评估及生产漂移的适应性仍待进一步研究。

---

## 722. Outperforming Imperfect Demonstrator: Investigating Preference Integration in Adversarial Imitation Learning

**arXiv ID:** 2612.11761 | [PDF](https://arxiv.org/pdf/2612.11761v1)

**作者:** Soham Saha `[一作]` (University of Michigan-Dearborn), Srijita Das `[通讯]` (University of Michigan-Dearborn)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Contrastive Learning` `Time Series` `Sequential`

在子最优演示下，提出了三种在对抗式模仿学习（AIL）框架中使用偏好信号的方法，并系统评估了其在数据、判别器和策略学习三个层面的有效性。 创新点在于：①首次在AIL管线中同时引入离线与在线偏好奖励模型，并在三个层面统一评估；②提出两种新的偏好对齐损失（Preference Alignment Loss 与 Soft-TAC Loss）作为判别器正则化；③发现判别器层面的偏好正则化在多任务环境中最为有效。 使用的技术包括：对抗式模仿学习（GAIL/SACL）、TD3/SAIL策略优化、PbRL（PEBBLE）偏好奖励模型、软max重加权、Soft-TAC正则化、离线/在线奖励模型训练、对比学习和偏好标签生成。 实验数据集为MuJoCo的五个连续控制任务（HalfCheetah-v2、Walker2d-v2、Ant-v2、Swimmer-v2）以及Meta-World的Reach-v2任务；子最优演示来自预训练的TD3/SAC代理，偏好奖励模型基于人工偏好对比数据。 与传统的SAIL和PAIL基线（仅使用演示或偏好重加权）相比，在判别器层面整合偏好信号的版本（SAIL-PREF-D、PAIL-PREF-D、SAIL-TAC-D、PAIL-TAC-D）在大多数环境中显著提升了归一化平均回报（p<0.05），并且更快收敛；在子最优演示质量更低的环境中效果更为明显。 主要局限包括：①当演示几乎达到最优时，所有方法均易出现策略崩溃；②偏好奖励模型的噪声和尺度不匹配仍可能导致正则化失效；③实验仅覆盖有限的连续控制任务，未验证在更复杂或多任务场景下的泛化能力。

---

## 723. Scaling Quadruped World Models: A 120-Million-Parameter Predictive Model of the Unitree Go2

**arXiv ID:** 2612.11790 | [PDF](https://arxiv.org/pdf/2612.11790v1)

**作者:** Ramakrishna Kompella `[一作]` `[通讯]` (Goedel Machines), Ramakrishna Kompella (Goedel Machines)

**关键词:** `Robotics` `Robotic Intelligence` `Recurrent Neural Network` `World Model` `Time Series` `Sequential`

本文训练并评估了不同规模的循环世界模型，对 Unitree Go2 进行三秒及一秒预测，并探索模型参数与训练曝光度如何共同影响误差。 提出了针对四足机器人世界模型的经验规模定律，将模型宽度和训练样本量两维度统一到一条误差曲面，并在物理机器人上验证传感器仅接口的性能。 采用 GRU+残差网络结构，双重损失（标准化差分误差与自回归平滑 L1 损失）训练，使用 bfloat16 自动混合精度、AdamW 优化器、扫描+姿态信息混合输入以及投影层微调等技术。 训练数据来源于 MuJoCo 模拟的 Unitree Go2，包含 1,634 片段，涵盖不同地形、扰动和随机动作；物理实验使用录制的九条 SDK 行走、两条手持录制、两条命名控制器请求，共 13 条真实轨迹。 在相同的窗口和采样方案下，比较 20 个检查点的 1 秒、3 秒端点误差以及一阶误差；物理实验中模型与 MuJoCo 在 3 秒误差上相当，部分小模型在某些测量上优于大模型，误差随规模/曝光度下降。 限制包括单一训练种子和单一机器人实例，使用理想化的模拟观测，未进行闭环控制评估；物理实验数据有限且未考虑噪声/延迟；经验规模定律仅在测试范围内有效，难以直接推广到更大规模或不同机器人。

---

## 724. LeDet: Low-Latency Event-Wise Detection of Small Objects

**arXiv ID:** 2612.12418 | [PDF](https://arxiv.org/pdf/2612.12418v1)

**作者:** Feiyu Ji `[一作]` (Shanghai Jiao Tong University), Xiaoyun Yuan `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Computational Efficiency` `Spiking Neural Network` `Time Series` `Video`

本文提出 LeDet，一种异步事件级小目标检测框架，直接对原始事件流进行检测。 创新点在于结合局部时间编码和时间感知门控记忆，实现了轻量级、低延迟的事件级预测。 使用局部时间编码（LTE）、四层时间感知门控记忆（TAGM）以及共享的轻量检测头。 在 EV-UAV 数据集上进行评估，该数据集包含147条无人机航拍序列。 与多种基线（包括基于窗口的深度学习与点云方法）相比，LeDet 以 0.16M 参数实现 88.98% IoU、95.41% ACC，并将事件响应延迟压缩至 22 µs，显著优于最快基线。 限制在于对极短事件序列的记忆初始化和对极端噪声场景的鲁棒性需进一步验证。

---

## 725. Governance Without Authorship: Answering for Agent-Built Systems

**arXiv ID:** 2612.11807 | [PDF](https://arxiv.org/pdf/2612.11807v1)

**作者:** Holden McCullough-Richard `[一作]` `[通讯]` (University of Vermonthgrichar), Holden McCullough-Richard (University of Vermonthgrichar)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text`

在一次概念性复制实验中，作者让一名无Swift经验的本科生使用Claude等编码代理构建iOS应用Kabu，并通过会话日志和缺陷账本记录失败与治理的循环过程。 提出"治理无作者权"概念，即在代理生成代码但开发者无法直接审查时，仍能通过制定、批准控制规则来承担责任，并验证该循环在非专家环境中可行。 使用大型语言模型（Claude）作为代码生成代理，结合Git、日志记录、Python脚本和自定义账本记录技术；同时实现自动完整性检查和手动审计流程。 收集171个会话日志、628条缺陷记录（ledger）、7条承诺声明和13条App Review事件，作为实验数据集。 对比原始研究的关键指标（如规则绑定、转换延迟、重工量等），采用注册测量（P4a–P4i）进行统计；实验显示规则绑定几乎零延迟，部分指标未达预期，且未观察到治理的复合效应。 局限性包括单一受试者、缺乏外部评审、特定平台（Apple App Review）与代理工具（Claude）限制了结果的可推广性；此外，实验设计不易分离治理强度与其他上下文变化的因果影响。

---

## 726. HalluciText: Mitigating Text Hallucinations in Diffusion-Based Image Restoration

**arXiv ID:** 2612.12446 | [PDF](https://arxiv.org/pdf/2612.12446v1)

**作者:** Zhiming Hu `[一作]` (AIC-Toronto, Samsung Electronics), Iqbal Mohomed `[通讯]` (AIC-Toronto, Samsung Electronics)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Recognition` `Diffusion model` `Vision Language Model` `Image` `Text` `Benchmark`

对扩散模型在图像修复中的文本假象问题进行系统分析，并提出两种训练无关的推理时干预方法以提升文本恢复质量。 ①基于OCR置信度的空间加权分类器自由引导；②利用视觉语言模型在推理阶段检测并纠正高置信度文本假象。 空间加权CFG、OCR置信度映射、VLM检测、基于SwinIR参考的梯度纠正、流匹配/DDPM采样等技术。 SA-Text-Test、Real-Text等文本修复基准，包含不同级别合成与真实退化文本图像。 与UniT、TeReDiff等文本感知模型以及文本无关修复模型在OCR F1、PSNR、SSIM、LPIPS等指标上对比，显著提升OCR F1（最高+4.42点）且保持图像质量。 推理时间增加约1.5倍，且对低质量OCR检测的依赖使得极端退化场景下效果有限，NR-IQA指标略有下降。

---

## 727. PhotoPeel: Decomposing Photos into Multiple Layers

**arXiv ID:** 2612.11925 | [PDF](https://arxiv.org/pdf/2612.11925v1)

**作者:** Mridul Khurana `[一作]` (Virginia Tech), Philippe Bouttefroy `[通讯]` (Apple)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Image Translation` `Restoration` `Transformer` `Diffusion model` `Auto Encoder` `Optical Flow` `Image` `Benchmark`

提出了一种基于扩散模型的多层图像分解方法，能够在单次采样过程中同时生成多层 RGBA 前景以及去除目标物体（包括阴影和反射）的背景； 核心创新点在于利用冻结的 RGB VAE 对前景的 RGB 与 alpha 分别编码成同一 latent 空间，避免了训练专门的 RGBA-VAE 或 alpha 解码器，并通过自制 170k 场景数据集实现从合成到真实图像的跨域泛化； 技术包括：冻结 RGB-VAE 的编码/解码器、在 Diffusion Transformer（DiT）中扩展输入/输出投影以支持 RGBA、mask 对齐的像素无序化、联合流匹配损失（flow‑matching）以及 Alpha‑loss 监督； 使用了自制的 Synthetic Layered Dataset 170k，包含 170k 个光学真实感场景、396k 个 RGBA 前景层以及对应干净背景； 在四个真实图像背景重建基准（OBER‑Test、OmniPaint‑Bench、RORD‑Test、RevealLayerBench）以及三大 matting 基准（AM‑2K、P3M‑500‑NP、AIM‑500）上进行评估，PSNR、SSIM、LPIPS、FID 等指标均达到或超过现有最佳方法，尤其在背景重建和 alpha matting 上显示显著优势； 局限性包括：仍需大量合成数据支持，合成与真实场景的差距可能限制极端场景的表现；模型对遮挡和小物体的细节恢复仍有提升空间；以及对长序列/高分辨率的推理速度和显存占用较高。

---

## 728. What the Final Model Hides: Identifying the Stability Gap in Machine Unlearning

**arXiv ID:** 2612.13291 | [PDF](https://arxiv.org/pdf/2612.13291v1)

**作者:** Dominik Galus `[一作]` (Wrocław University of Science and Technology), Patryk Krukowski `[通讯]` (Jagiellonian University)

**关键词:** `Machine Learning` `Classification` `Generation` `Safty and Privacy` `Diffusion model` `Image` `Text`

本文提出并系统研究了机器学习模型在进行unlearning过程中的稳定性缺口，并提出GRIP方法以缓解该缺口。 通过引入动态平衡的初始模型蒸馏梯度，GRIP在保持遗忘效果的同时显著减少暂时的保留性能下降，进而降低恢复成本并提升训练效率。 采用连续评估框架、梯度平衡蒸馏技术、对分类器和文本到图像扩散模型的训练与评估等方法。 在CIFAR‑100、Imagenette、COCO、MACE等数据集上进行分类实验；在Stable Diffusion v1.5、FLUX.1‑dev 上进行概念消除实验。 与SalUn、EraseDiff、ESD‑x、UnHype等基线相比，GRIP在保持最终遗忘度不变的前提下，将最大FID下降压至4.8、恢复成本下降至约7.5%更新，且表示漂移显著降低。 GRIP需要保留的样本或提示，受限于隐私或存储，难以在无保留数据的场景下应用。

---

## 729. Parallel Constraint Solvers in Practice: Non-Linear Scaling and Prediction Barriers

**arXiv ID:** 2612.12967 | [PDF](https://arxiv.org/pdf/2612.12967v1)

**作者:** Alessio Pellegrino `[一作]` (University of Southern Denmark), Jacopo Mauro `[通讯]` (University of Southern Denmark)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Benchmark` `Hyperparameter Search` `Tabular`

本文通过对四个主流并行约束求解器（OR-Tools、Choco、Gecode、Gurobi）在 1、2、4、8 核上的 1500 个 MiniZinc Challenge 实例进行大规模实验，研究并行执行相对于顺序执行的实际速度提升、回退现象，并尝试用机器学习模型预测哪些实例受益于并行化。 创新点包括：首次系统量化并行求解器的非线性缩放与回退，证明现有预测模型大多依赖问题族信息而非通用实例特征；提出混合先验基线（Hybrid Oracle）以衡量模型优势，并指出当前机器学习方法在面对未见问题族时难以提升性能。 技术手段涵盖：特征工程（传统 CP 特征、图结构特征、Gemini 嵌入）；数据增强（同核心、同求解器策略）；模型训练（SMAC 选择 SVM/随机森林/GB/MLP、TabICL 基础模型）；交叉验证（标准分割 vs 按问题族分割）；性能评估使用 MiniZinc Borda 计分和 log‑log 速度提升图。 数据集为 2012–2026 年 MiniZinc Challenge 的 1500 个实例，来自 196 个问题族，分别包含 137 组最小化、35 组最大化和 24 组满足性问题；每个实例在四种求解器与四种核心配置上运行。 比较方法：将每个求解器在不同核心数下的 Borda 得分进行对比，并绘制速度提升曲线；评估机器学习模型的分类准确率、回归均方误差，并与多数类、留一等基线对照。结果显示：并行化常带来亚线性提升，约 20–30% 的实例出现性能回退；当训练集中包含同族实例时分类准确率可达 70%+，但对未见问题族仅略优于 58% 的多数类。 局限性在于：模型高度依赖问题族信息，难以推广到新问题族；并行化效果受求解器内部实现差异影响，未涵盖更多求解器或动态资源分配；实验仅在固定硬件上完成，未考虑多求解器同时运行导致的资源竞争；整体而言，本文为并行约束求解器的性能评估与预测提供了基准，但仍需更通用的特征与模型。

---

## 730. Introducing Branched-Database TDD: Copy-on-Write Branching as the Missing Economics of Test-Driven Development on Real Data

**arXiv ID:** 2612.12223 | [PDF](https://arxiv.org/pdf/2612.12223v1)

**作者:** Kevin Hartman `[一作]` (University of California), Surya Sai Turaga `[通讯]` (Databricks)

**关键词:** `Databases` `Tabular` `Benchmark`

提出并实现了 Branched‑Database TDD（BDTDD），将完整的红/绿/重构循环直接运行在基于 Copy‑on‑Write（CoW）数据库分支的真实生产形态数据上。 将完整循环、真实数据库、生产形态数据和 CoW 经济性四个要素统一到内循环，突破传统 TDD 对数据库的速度与数据真实性的权衡，实现零成本、零时间的状态化测试。 采用 Copy‑on‑Write 分支数据库（Neon、PostgreSQL、Aurora Fast Clone 等）以及自动化工作流/编排、迁移工具层和治理继承等技术。 使用规模从 1 GB 到 256 GB 的生产级数据，包含真实分布、空值、键重复、skew 等特征的父数据库；Benchmark 通过这些生成的父数据库进行测量。 对比六种预置策略（内存假、刷新 fixture、事务回滚、全拷贝/恢复、基于拷贝的分支、CoW 分支），测量每周期的创建/重置时间，CoW 分支在所有规模下保持约 0.4 s，远快于其他方案；读性能无显著负担。 仅适用于事务型 OLTP 数据库，治理功能依赖数据库支持；尚未完成人/代理评估实验；在不支持 CoW 或治理的数据库中只能使用无治理数据，失去部分优势。

---

## 731. Moore Families in Database Repair Semantics

**arXiv ID:** 2612.11719 | [PDF](https://arxiv.org/pdf/2612.11719v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Databases`

---

## 732. The price of anarchy in scheduling games under mixed SPT--LPT coordination mechanisms: Exact and speed-dependent bounds

**arXiv ID:** 2612.13182 | [PDF](https://arxiv.org/pdf/2612.13182v1)

**作者:** Long Zhang `[一作]` `[通讯]` (Qufu Normal University), Long Zhang (Qufu Normal University)

**关键词:** `Computer Science and Game Theory` `Optimization`

研究混合SPT–LPT协调机制下分布式调度游戏的纯纳什均衡效率损失，给出了同质机器、两台均匀机器以及任意速度均匀机器的总完成时间和完成时间的价格均衡分析。 对同质机器给出总完成时间PoA的精确值 m/h；对两台均匀机器给出以速度比为分段函数的最优PoA并证明其最大为 √2；对一般均匀机器给出速度依赖的上、下界，并在 S>(2h-1)s_m 时证明 PoA 等于 S/S_H 的完整定理，并提供线性规划上界。 结合主导性与位置系数分析、阈值容量上界、关键作业与阻塞作业构造、权重化平衡不等式以及有限截断的线性规划证书等理论与数值技术。 对 36,000 个严格异速向量（不同机器数、SPT 组大小和速度区间）进行随机采样，并用 Python 实现进行计算验证。 与理论上下界对比，测算绝对与相对误差；平均相对误差分别为 9.67%（完成时间）和 1.94%（总完成时间），超过 80% 的实例误差低于 1%，说明上界紧密且在实际配置下 PoA 估计精度高。 仅针对固定速度向量的最坏效率给出上界，未考虑极端偏斜速度、动态作业到达或 LPT 机器速度超过 SPT 机器等情况；实验基于浮点计算，缺乏严谨算术证明；在大机组或 SP T 比例高的配置下误差仍显著。

---

## 733. PokeVIO: 1-bit Deep Patch-based Fully Differentiable Visual-Inertial Odometry

**arXiv ID:** 2612.12970 | [PDF](https://arxiv.org/pdf/2612.12970v1)

**作者:** Kaijie Yin `[一作]` (University of Tokyo), Xingxing Zuo `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Robotics` `Pose Estimation` `Simultaneous Localization and Mapping` `Convolutional Neural Network` `Image` `Video` `Time Series` `Multimodality`

提出了一种基于1‑bit视觉前端的单目视觉‑惯导里程计（PokeVIO），实现了全微分的视觉‑惯导束调整，兼顾实时性与低功耗。 创新点包括：①采用层级二进制残差块（PokeHRB）保留视觉信息；②引入置信度校准头动态调节视觉与惯导约束；③两阶段教师指导训练提升二进制网络性能；④首次在真实硬件上验证1‑bit VIO的实时表现。 核心技术包括：二进制神经网络（BNN）与可学习实数旁路、可微分视觉‑惯导束调整、置信度校准网络、教师蒸馏与两阶段训练、DPVO与AirIMU等。 在多数据集上评估：EuRoC、TUM‑VI、Oxford Spires、UZH‑FPV、TartanAir，并在Jetson AGX Orin嵌入式平台上进行部署测试。 与传统VIO（OKVIS、VINS‑Mono、DM‑VIO）及学习式VIO（DPVO、DROID‑VO、SelfVIO）对比，PokeVIO在多数序列上实现了与全精度方法相当的ATE误差，并在1‑bit版本上达16 Hz、4×速度提升、4.5×能耗降低；相较于粗暴二进制化基线，则显著减少尺度漂移和整体误差。 局限性包括：①相对最先进的学习式VIO仍有性能差距；②需要人工标定或使用教师网络进行无监督训练；③在极端动态或低纹理环境下仍可能出现尺度漂移；④目前仍主要针对单目+IMU，未验证多传感器融合或双目配置的可扩展性。

---

## 734. ProcessLID: Step-wise Internal Reward in LLM Reasoning via Local Intrinsic Dimension

**arXiv ID:** 2612.12665 | [PDF](https://arxiv.org/pdf/2612.12665v1)

**作者:** Langxing Bai `[一作]` (University of California Los Angeles), Kai-Wei Chang `[通讯]` (University of California Los Angeles)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

提出了 ProcessLID，一种训练无关、步骤级别的内部正确性评估方法；通过局部内在维度（LID）差分以及证明者模型的嵌入变化，提供每一步的可靠性信号。 创新点在于：① 用 Step LID Delta（前后 LID 的差值）捕捉单步对整体结构的影响；② 引入与生成模型不同的证明者 LLM，计算其嵌入变化的 LID；③ 将两种异构信号按加权形式组合，并在多层上聚合，形成无训练的高效步骤评估。 采用了本地内在维度（LID）计算、Step LID Delta 与 LID Embedding Delta、异构证明者模型、Fisher 聚合与 p‑value 标准化、无训练的内部评分机制。 使用 ProcessBench（包含 GSM8K、MATH、OmniMath、OlympiadBench）以及 MATH‑CoT‑Labeled、MATH‑500 等数据集进行步骤级别和推理时实验。 与随机、熵、Chain‑of‑Embeddings、Vanilla LID、CoT Entropy、Reward Model 等基线对比；步骤级别 AUROC 在所有模型/数据集上平均提升 7.33 点，达成最优；在推理时与 Reward Model 比较，部分指标（Oracle@N、Weighted Majority Vote）超越对手，整体保持竞争力。 局限性包括：① 对证明者模型的选择存在非单调性，需经验调优；② 依赖邻居集合，邻域大小与分布选择会影响结果；③ 对极长 Chain‑of‑Thought 或与实验集差异较大的任务可能表现下降；④ 尽管不需训练，但仍需多次前向传播和邻居检索，计算开销相对较高。

---

## 735. A Verifiable Agentic Shuttling-Based Quantum Compiler for Reconfigurable Atom Arrays with Neutral-Atom MLIR

**arXiv ID:** 2612.12096 | [PDF](https://arxiv.org/pdf/2612.12096v1)

**作者:** Khushbo Qayyum `[一作]`, Rolf Drechsler `[通讯]` (DFKI GmbH)

**关键词:** `Hardware Architecture` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

提出了一种可验证的基于代理的中性原子量子编译框架，用于可重构原子阵列的量子电路编译。 创新点在于结合大型语言模型生成硬件感知的搬移映射、引入专门的NA‑MLIR方言描述物理操作，并构建确定性验证与反馈循环来保证编译结果正确。 采用的大型语言模型（Claude Opus 4.8等）、MLIR中间表示、确定性验证器以及生成‑验证‑重构的代理编译流程。 使用 QASMBench 基准集中的小、中、大规模量子电路进行评估。 与现有编译器 Enola 和 Atomique 进行对比，实验表明该方法在延迟和原子移动量上与 Enola 相当甚至更优，且在大多数电路上保持相似或更好的保真度。 局限性包括对大型语言模型的依赖、对上下文长度的敏感、对特定硬件约束的局限性以及在极大规模电路下可能面临的令牌和计算资源瓶颈。

---

## 736. FPGAI: Executable Tensor Contracts for Architecture-Aware FPGA Compilation, Separating Source Conformance from Hardware Realization

**arXiv ID:** 2612.13340 | [PDF](https://arxiv.org/pdf/2612.13340v1)

**作者:** Umut Can Altin `[一作]` (Radboud University), Marcel van Gerven `[通讯]` (Radboud University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization`

提出了 FPGAI，一个架构感知的 FPGA 编译器，能够为每个算子生成可执行的张量合同（生产、消费、存活约束），并通过事件解释器和运行时检查验证源级别的内存访问和执行顺序；同时提供了与硬件合成无关的决策接口，支持对算子映射合法性的快速评估。 创新点在于：① 将算子级的空间‑时间映射 Φ_v 与可执行合同绑定，形成可在源代码层面检查的可执行语义；② 引入有限事件解释器与运行时“阴影”内存映射检查，能够捕捉源级别的内存与算术错误；③ 提供政策无关的决策接口，将合法性判断与硬件实现结果解耦，支持搜索与优化的可复用性；④ 通过实验验证合同能显著减少源级内存分配（中位数 50%），但在硬件层面并不一定带来资源或时序改进。 使用的技术包括：FPGAI 编译框架（功能 IR → 架构 IR → 降级 IR），基于 HLS C++ 代码生成，事件解释器（有限状态机）实现合同检查，动态阴影内存映射插桩，故障注入与断言，资源估算（HLS 计数、路由报告）和多层级证据（源级、仿真、HLS、路由）。 主要使用合成的人工网络（矩阵乘法链、四叉读者 fan‑out、三种小型卷积网络以及 MNIST MLP/CNN）进行实验，输入规模固定且不随机，侧重验证合同与实现之间的关系。 比较方法：① 在源级别通过事件解释器和运行时检查对 216 个注入错误进行检测，全部成功；② 对 54 个不同的共享张量配置，生成的 C++ 源实现实现了 50% 的内存重用；③ 在 64 组 HLS 资源对比实验中，约 82.5% 的对比保持不变，只有 3.5% 下降；④ 对六个网络的独立算子映射进行 HLS 合成，发现约束满足后，部分映射导致周期和 DSP/FF/LUT 增加；⑤ 通过决策接口实验评估缓存策略，发现懒缓存在已知合法请求下速度更快。 局限性包括：合同仅适用于有限、无循环依赖的有向无环图，无法覆盖循环模型；事件解释器与源级检查不捕获 BRAM 端口冲突、流水线时序或多时钟域的并发问题；实验使用的网络与数据集是人工合成，缺乏对真实大规模模型的验证；硬件层面的资源与时序改进与合同不一定正相关；决策接口的成本在大规模搜索中仍显著。

---

## 737. TopoPath-Zero: Topology-Constrained Multi-Vision-Language Reasoning for Label-Free Histopathology Tissue Segmentation

**arXiv ID:** 2612.12627 | [PDF](https://arxiv.org/pdf/2612.12627v1)

**作者:** Guodong Pan `[一作]` (Guilin University of Electronic Technology), Xipeng Pan `[通讯]` (Guilin University of Electronic Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Biomedical Data`

提出一种训练‑free 的多 VLM 推理框架 TopoPath‑Zero，用固定类识别仲裁、染色‑拓扑细化和 Dual‑DINO 源感知救援，在无目标像素级标注的条件下实现病理 H&E 图像的零射组织分割； 创新点包括①固定类识别仲裁，消除单一 VLM 的语义偏差；②染色‑拓扑细化结合多尺度超像素，局部纠正不一致并保留形态学连通性；③Dual‑DINO（DINOv2+v3）全局与源感知救援，恢复缺失的肿瘤相关基质；④整个流程不需要任何训练或目标监督； 使用的技术包括多种冻结 VLM（PathGen‑CLIP‑L、BiomedCLIP、PathCLIP、PLIP、QuiltNet 等）生成多源语义地图；SLIC 超像素与 H&E 染色、核密度、纹理等通道的拓扑修正；VLM‑guided TAS（肿瘤相关基质）生长；Dual‑DINO（DINOv2/v3）全局与源感知救援；以及基于大小阈值的拓扑清理； 使用了两组公开 H&E 数据集：LUAD‑HistoSeg（肺腺癌 4 类 TE、NEC、LYM、TAS）和 GCSS‑WSSS（胃肠道肿瘤 5 类 TUM、LS、DS、SM、NEC）； 与 9 种冻结或转导零射基线（包括通用与专属 VLM、EM‑Dirichlet 等）比较，TopoPath‑Zero 在 LUAD‑HistoSeg 上 mIoU 达 58.21%（比最佳单模型 50.24% 提升 7.97pp），在 GCSS‑WSSS 上 mIoU 35.01%（比 33.94% 提升 1.07pp），同时在 mDice、fg‑mIoU、PA 等指标上也显著优于对照方法； 局限性包括仅在两类肺腺癌数据集上评估，未涵盖更多器官/染色/扫描器；推理成本高于单一 VLM 前向传播；缺乏针对不确定性和校准的机制；

---

## 738. Physics-informed unit-normalized selective embedding with harmonic loss for fault identification using vibration and acoustic signals

**arXiv ID:** 2612.11731 | [PDF](https://arxiv.org/pdf/2612.11731v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 739. Toward Self-Evolving AI Agents: Wireless Digital Twins as Training Grounds

**arXiv ID:** 2612.13520 | [PDF](https://arxiv.org/pdf/2612.13520v1)

**作者:** Ali Saeizadeh `[一作]` (Northeastern University), Tommaso Melodia `[通讯]` (Northeastern University)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text` `Time Series` `Sequential`

提出在无线数字孪生环境中训练 AI 代理自我进化的方法，通过验证修复并将经验编码为模型权重或可复用指令，使代理在新任务中提升性能。 结合数字孪生实验的独立验证与两种经验转移方式（权重微调与指令化经验），构建可持续自演化框架。 使用大规模语言模型（NVIDIA Nemotron‑3 Nano‑4B）、监督微调、工具调用框架、数字孪生 MIRAGE 与 xCHEM、验证器以及 ReAct‑式交互技术。 使用 MIRAGE 软件仿真产生的无线通道实验数据、xCHEM 物理天线实验数据，以及教师模型生成的成功修复示例。 通过匹配对比 35 个测试任务（权重微调）和 20 个匹配任务（指令化）进行验证；权重微调将通过率从 11.4% 提升至 68.6%，指令化从 45% 提升至 75%；在物理天线上两次实验成功修复。 仅在有限的任务空间验证，经验转移在不同场景下的泛化尚未充分评估；需要更多自适应与人类干预的消减，成本与人力仍较高。

---

## 740. Benchmarking the Maturity of Large Language Models for O-RAN: Knowledge, Network-State Interpretation, and Intent-Driven Control with Simulator-Verified Scoring

**arXiv ID:** 2612.12787 | [PDF](https://arxiv.org/pdf/2612.12787v1)

**作者:** Adhyadesh Dahal `[一作]`, Awiskar Pokhrel `[通讯]`

**关键词:** `Networking and Internet Architecture` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Time Series` `Tabular` `Benchmark`

本研究提出了一个三层评估基准，用于衡量大型语言模型（LLM）在开放式无线接入网络（O‑RAN）中的知识掌握、网络状态解释和意图驱动的配置决策能力； 创新点在于将基于模拟器的结果验证与明确安全约束相结合，构建可重复的 L0–L2 任务集，并通过因子设计与可行性筛选减少标签泄漏与任务无解风险； 技术上采用 ns‑3/5G‑LENA 仿真、KPM‑style 观测报告、量化后的 GGUF 模型（如 Qwen2.5‑7B‑ORANSight、Phi‑4 14B 等），并使用 llama.cpp 进行本地推理； 使用的数据集包括：ORANBench（450 个多项选择题），L1 600 条平衡的 UE 观测报告（加上 3 个压力集），以及 240 条经过可行性筛选的 L2 意图控制任务； 与基准方法相比，本地模型在知识层（L0）最高达 76.44% 准确率，解释层（L1）最高平衡准确率 48.3%，控制层（L2）最高意图成功率 40%；相对随机候选的 11.9% 以及前沿模型的 81% 仍显示显著差距； 主要局限包括：仿真环境的真实性有限、观测报告仅为模拟代理而非实时测量、控制参数集有限、任务可行性搜索有限、模型与硬件覆盖范围受限，以及提示语义和推理后端对结果的敏感性。

---

## 741. Fast Paxos meets Erasure-Codes and Elastic Quorums

**arXiv ID:** 2612.12481 | [PDF](https://arxiv.org/pdf/2612.12481v1)

**作者:** Rithwik Kerur `[一作]` (University of California, Santa Barbara), Amit Wieder `[通讯]` (University of Colorado, Boulder)

**关键词:** `Distributed, Parallel, and Cluster Computing`

提出了Fast‑eAID协议，结合速读路径与经典路径，使用可伸缩纠删编码（eAID）和弹性法定人数，实现一次往返即可达成一致，并支持故障恢复时的安全选择与后期修剪。 1）首次将纠删编码与弹性法定人数融合到双路径共识；2）引入“安全采用”准则，保证在不同法定人数与多轮碎片可组合时仍保持一致性；3）利用eAID实现快速切换而不需重新编码，且支持后续碎片修剪以降低长期存储。 使用Reed–Solomon（k=f+1）纠删编码、eAID（可伸缩信息扩散）、Fast Paxos基础框架，以及安全采用准则与碎片修剪逻辑。 采用模拟实验：11个接收者、最多5个故障，单条值大小100 KB，基于地理分布的网络模型（80 ms跨洲延迟、8 µs/字节带宽、对数正态抖动）。 通过分析公式和Monte Carlo仿真比较：与Classic Paxos、Fast Paxos、RS‑Paxos等，Fast‑eAID在不降低latency的前提下将通信成本降低约1/3（全集群时1/5），碰撞情况下通信成本仅为Fast Paxos的一半；修剪后长期存储均可降至 |v|/6。 仅支持崩溃式故障，未考虑拜占庭行为；安全采用准则增加协议复杂度；需要精确的法定人数估计与参数调优；实验仅在模拟环境下验证，缺乏大规模真实部署的实测结果。

---

## 742. Faster Pseudopolynomial Time Algorithm for Knapsack

**arXiv ID:** 2612.12790 | [PDF](https://arxiv.org/pdf/2612.12790v1)

**作者:** Masoud Seddighin `[一作]` (Tehran Institute for Advanced Studies), Saeed Seddighin `[通讯]` (Independent Researcher)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

作者提出了一种新的批处理动态规划算法，能够在任意 0‑1 背包实例上以 O(n + nt · logloglog n / loglog n) 时间解决问题，超越经典 Bellman 动态规划。 创新点在于将约 k ≈ loglog n / logloglog n 项一次性加入，利用权重的强独立性与格子覆盖，采用势能变换让所有容量共享同一排序，从而实现每个批次 O(t) 的更新。 主要技术包括格子（lattice）与 LLL 基础化简、SMAWK 逆 Monge 矩阵求最大值、融合节点快速排序、以及对权重的短线性关系检测和基本平行体覆盖。 该研究未使用任何实验数据集，而是通过理论分析证明算法复杂度；若需要实测，可自行构造随机或极端背包实例。 与 Bellman 的 O(nt) 算法相比，本算法在所有实例上均获得 Θ(loglog n / logloglog n) 的加速；在 n≈t 的情形下可进一步利用现有的 (max,+)‑convolution 降低获得多项式改进。 限制主要包括：批量大小受单词长度限制，强独立性判定需要枚举系数导致的指数常数；算法仍保持伪多项式特性，且对非常小或非常大的 t 与 n 仍无显著突破。

---

## 743. Transformers Can Learn Multiclass Classification In-Context: Isotropy Governs Generalization

**arXiv ID:** 2612.12209 | [PDF](https://arxiv.org/pdf/2612.12209v1)

**作者:** Daehan Yoon `[一作]` (KAIST AI), Chulhee Yun `[通讯]` (KAIST AI)

**关键词:** `Machine Learning` `Classification` `Transformer` `Large Language Model` `Text`

研究多类上下文学习（ICL）中Transformer在不均匀类别中心和标签不平衡条件下的泛化行为，提出谱数据生成框架并利用稳定秩分析几何对IIC性能的影响。 ①引入基于奇异值谱的类中心生成模型，能够同时控制各类中心的异质性与标签分布；②证明线性自注意力Transformer在梯度下降下隐式偏向最大间距（max‑margin）解；③给出以稳定秩为关键参数的误差上界，阐释稳定秩在标签不平衡时对鲁棒性的提升。 使用线性自注意力Transformer、softmax自注意力Transformer以及多头注意力模型；通过梯度下降训练，分析最大间距隐式偏向；利用随机正交矩阵的Hanson‑Wright 估计和谱分解技术推导误差界；实验中采用合成数据与WordNet词分类数据。 1）合成数据：根据谱生成法构造具有可控稳定秩和标签不平衡的多类数据；2）真实数据：从WordNet抽取500组词类组合，利用预训练LLM（Llama、Qwen、Phi‑3）的token嵌入构建类中心矩阵，并进行多种标签分配实验。 对比实验主要通过计算稳定秩与ICL准确率的相关性、斜率以及不同标签分配模式下的性能差异。结果显示：稳定秩越高，准确率越高；在不平衡条件下，稳定秩越大，准确率下降幅度越小，表明对多数标签偏置的鲁棒性提升；softmax Transformer与线性模型在趋势上一致，但非线性模型表现更好。 限制：仅考虑线性自注意力模型和最大间距极限解；需要训练任务数与输入维度相当或更大；对低稳定秩或信号弱的类中心、极端标签不平衡时理论上界不严；对有限训练步数的具体性能分析缺失。

---

## 744. Continual World Models with Historical Distribution Regularization

**arXiv ID:** 2612.11736 | [PDF](https://arxiv.org/pdf/2612.11736v1)

**作者:** Weizhi Nie `[一作]`, Yuting Su `[通讯]`

**关键词:** `Machine Learning` `Recurrent Neural Network` `World Model` `Ordinary Differential Equation` `Biomedical Data` `Tabular` `Time Series` `Electronic Health Records`

本文研究了在持续数据流中更新共享神经状态空间世界模型的方法，提出了“连续参数集成”（CPI）策略，能够在不重新访问历史训练记录的前提下，逐批更新模型并尽量保留先前的预测能力。 创新点在于：① 将变分持续学习的参数分布约束引入联合观测-动力学-风险预测的神经状态空间模型；② 允许特征随批次出现与消失，并通过记录特定的局部隐状态与全局参数分布实现无历史数据更新；③ 在此框架下评估历史保留、正向转移与负向遗忘。 技术上使用神经状态空间模型、变分推理与KL约束、局部轨迹推断、共享观测解码器、时间步长随机转移、Bernoulli 目标头，比较了L2、EWC、SI等正则化手段以及CPI。 实验使用了MIMIC‑IV ICU 病历数据（临床风险预测、监测）和Nomao实体匹配记录（静态分类与数值补全），以及一个已知状态模拟器用于状态恢复评估。 通过与单源训练、连续微调、L2/EWC/SI 以及专家模型（GRU‑D、Latent ODE、TransTab、MIWAE）的对比，CPI 在 MIMIC‑IV 死亡风险 AUROC 由 0.5704 提升至 0.5898；在 Nomao 分类与补全上略有改善或持平；在临床预测、校准和状态保留方面表现混合，专家模型往往更强。 局限性包括：仅在单中心 ICU 分区与静态记录上验证；未考虑跨医院、治疗决策与计划等情境；观测缺失可能引入选择偏倚；KL约束不保证完全保留；难以分离模型容量、局部推断、损失权重等因素对性能的具体影响。

---

## 745. Structure-Aware Semi-Supervised Learning for Multiple Novel Classes

**arXiv ID:** 2612.13300 | [PDF](https://arxiv.org/pdf/2612.13300v1)

**作者:** Fan Xu `[一作]` (Nanjing University), Wei Gao `[通讯]` (Nanjing University)

**关键词:** `Machine Learning` `Classification` `Transformer` `Graph Neural Network` `Vision Language Model` `Image` `Video`

提出一种结构感知半监督方法S^2MN，用来在仅有少量未标注数据但存在多个新类别的情况下进行分类； 创新点在于同时利用两种结构信息——基于未标注数据的图结构和基于模型预测的权重——并将其整合到三模型（判别、基类、创新类）联合优化中； 使用CLIP预训练视觉‑语言模型作为共享骨干，构建k近邻图并计算图拉普拉斯矩阵；通过重要性矩阵Q*的固定点迭代与软伪标签相结合的软交叉熵损失，采用梯度下降进行迭代优化； 在11个公开数据集上评估：ImageNet、Caltech101、OxfordPets、StanfordCars、Flowers102、Food101、Aircraft、SUN397、DTD、EuroSAT、UCF101； 与8种现有方法（GET、GMoP、CMS、CPL、DeCoOp、GRIP、SimGCD、PIM）比较，S^2MN在平均准确率上提升约3%（最高比基准高约10%），在少量未标注样本和新类别数量增多时表现更稳健； 局限性：对极细粒度类别（如Aircraft）效果有限，依赖于预训练VLM的表示，且在极少未标注数据或类别不平衡/流式数据等更具挑战的场景下尚需进一步验证与改进。

---

## 746. WebLinker: State-Transition Graph Guided Trajectory Synthesis for Autonomous Web Agents

**arXiv ID:** 2612.13085 | [PDF](https://arxiv.org/pdf/2612.13085v1)

**作者:** Maosheng Qin `[一作]` (Zhejiang University), Haobo Wang `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Agentic AI` `Transformer` `Large Language Model` `Chain-of-Thought` `Graph` `Text` `Benchmark`

构建并不断密集化状态转移图，利用语义漫游采样长路径轨迹，实现可执行的训练数据合成。 创新点在于把状态转移图作为监督来源，并通过经验增强的Planner‑Actor‑Judger循环密集图，随后用语义漫游从图中采样逻辑连贯的轨迹，显著降低任务幻觉和轨迹噪声。 使用大型语言模型（GPT‑5.1、Gemma3‑12B、Qwen2.5‑7B）、图搜索与BM25相似度合并、经验库（工作流与启发式规则）、语义漫游与逆向合成以及链式思维（CoT）推理。 采用 WebArena 与 Mind2Web 两大基准数据集进行评估。 与 AgentTrek、OS‑Genesis、SynthAgent 等方法对比，WebLinker 在 WebArena 上成功率从 23.45% 提升至 30.53%，在 Mind2Web 跨域任务中获得 29.65% 的成功率，表明训练效果显著优于现有合成方法。 局限性包括对动态网页内容的覆盖度受限、对经验库的依赖导致可能遗漏新功能，以及在极其复杂或多变的页面布局下仍可能产生未覆盖的交互路径。

---

## 747. Training-Free Open World Object Detection

**arXiv ID:** 2612.12499 | [PDF](https://arxiv.org/pdf/2612.12499v1)

**作者:** Jun-Woo Heo `[一作]` (Korea University), Gyeong-Moon Park `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Convolutional Neural Network` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

提出CAVE，一个完全无梯度、无参数更新的训练‑free Open World Object Detection 框架，利用单次前向传播收集视觉与属性统计，进行聚类生成多原型，并通过 MAS 与 AOS 两种分数实现已知类别检测与未知对象发现。 创新点：①完全不需要梯度微调，显著提升边缘设备部署可行性；②在视觉‑属性嵌入空间使用 DP‑vMF‑means 自动生成多原型捕获类别内部多样性；③融合原始 VLOD 文本分数与聚类统计的 MAS，及基于属性共现图的 AOS，分别强化已知检测与未知发现；④在多任务、不同数据集上均优于现有训练‑based OWOD 方法。 技术手段：Vision‑Language Object Detector（YOLO‑World）+ CLIP 文本编码；视觉‑属性统一嵌入；DP‑vMF‑means 非参数聚类；Mixture‑Aggregate Score（MAS）权重融合；Attribute Objectness Score（AOS）+ PPMI 属性共现图；z‑score 校准与线性融合；无梯度更新。 使用数据集：M‑OWODB、S‑OWODB（COCO + VOC）作为主要评测基准；扩展到 V3‑OWODB（V3Det）与 RS‑OWODB（DIOR）验证跨域泛化。 与 OW‑OVD、OW‑DETR、CAT、ORE 等训练‑based OWOD 方法及零射击 VLOD 对比；CAVE 在每个任务上均取得最高已知类别 mAP（M‑OWODB 上比 OW‑OVD 高 +16.2 mAP、+28.0 召回），S‑OWODB 与新基准同样领先；适配仅 76 s，内存 2.0 MB，显著快于 7.7 h 的 prompt‑tuning。 限制：依赖预设的属性词表与超级类别集合，若目标领域属性覆盖不足需人工重新构建；在极端领域或缺乏可靠属性共现信息时，AOS 的未知检测精度可能下降。

---

## 748. Reliability-Guided Large Neighborhood Search for Eroded Jigsaw Puzzle Reassembly

**arXiv ID:** 2612.12512 | [PDF](https://arxiv.org/pdf/2612.12512v1)

**作者:** Changxin Ye `[一作]` (University of Science and Technology Beijing), Junbao Zhuo `[通讯]` (University of Science and Technology Beijing)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Optimization` `Transformer` `Contrastive Learning` `Image` `Benchmark`

提出一种可靠性引导的大邻域搜索(RG-LNS)框架，用来在擦除损伤的拼图中修正布局错误，并将视觉感知与空间推理分离； 创新点包括：①可靠性引导破坏算子通过构造可靠区块保留内部相对位置；②维修算子利用可行平移与束搜索解决区域偏移与局部歧义；③在此基础上构建了强大的 ViT‑Tiny 方向性兼容性基线和新的 ImageNet‑LSEJ 大规模擦除拼图基准； 采用 ViT‑Tiny 的方向性嵌入、硬负样本三元组损失学习兼容性；基于可靠性图的 K‑Top‑M 破坏算子；可行平移集合的全局搜索；束搜索完成以及严格的字典序接受准则； 实验使用公开的 GAP‑5、JPwLEG‑5 两个基准以及作者新构建的 ImageNet‑LSEJ（10×10）数据集，涵盖不同像素的擦除和间隙； 与三种传统二阶段优化器（Gallagher、Pomeranz、LP）以及最新深度学习方法在 PA、AA、SRA 上对比，RG‑LNS 在 GAP‑5 上 PA 提升 33.4%，JPwLEG‑5 上 PA 提升 28.2%，ImageNet‑LSEJ 2px 方案下 PA 55.9%、AA 86.7%、SRA 92.1%，显著优于现有最佳结果； 局限性包括：仅针对已知拼块方向的拼图；对参数 K、M、B 的选择敏感，需手动调优；在极大尺寸或极度随机擦除场景下的鲁棒性和计算成本仍需进一步验证。

---

## 749. UniCon: Unified Constraint Set Learning for Parametric CAD Assembly

**arXiv ID:** 2612.12676 | [PDF](https://arxiv.org/pdf/2612.12676v1)

**作者:** Zhen Xia `[一作]` (Beijing University of Posts and Telecommunications), Yuli Chen `[通讯]` (Beijing Information Science and Technology University)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Convolutional Neural Network` `Graph Neural Network` `Mesh` `Graph` `Tabular`

针对两块B-Rep零件，提出一种模型能够一次性预测满足装配条件的完整约束集。 创新点包括：①将面特征分离为尺度不变的形状嵌入和显式尺度通道；②设计尺寸感知的跨部件对偶交互模块，引入多宽度尺寸一致性核和轴向注意力；③在解码阶段使用子集格动态规划对所有可能插入顺序进行概率边缘化，从而实现多集合监督。 使用的技术包括：尺度解耦B-Rep编码器（局部卷积、图卷积、层归一化、质量加权融合）、尺寸一致性核（多尺度对数比例核）、轴向注意力、基于子集格的动态规划、beam搜索与精确重评分、以及自回归解码器。 使用了规模为32,955对、总计3.30M约束组合的公开B-Rep装配数据集，按8:1:1划分，测试集包含2,733对，每个零件最多100个面。 与10个基线（非学习基线GRM、NN-Transfer；CAD关节预测JoinABLe；多标签学习方法Union-BCE、CC、Hard-EM、MCL、DETR-Set、CVAE、AAGNet+BCE）在Hit@K、CoverAcc@K、BestSetF1@K等指标上进行对比。UniCon在Hit@5达69.12%、CoverAcc@5达71.13%、BestSetF1@5达81.63%，均优于所有基线，提升幅度约2–4个百分点。 限制：①在一次推理中最多只能返回5组约束，无法覆盖更大规模的验证集合；②验证集合并非完整，模型对超出集合的合法约束无法得到分数；③目前仅支持三种约束类型，未扩展到多部件装配。

---

## 750. Advancing broad learning through structured feature generation

**arXiv ID:** 2612.12941 | [PDF](https://arxiv.org/pdf/2612.12941v1)

**作者:** Mario Mallea `[一作]` (Universitat Politècnica de Catalunya), Francisco Mugica `[通讯]` (Universitat Politècnica de Catalunya)

**关键词:** `Machine Learning` `Classification` `Tabular`

提出 Structured Broad Learning System (SBLS)，通过引入结构化基函数（Gaussian、Sigmoid、Gelu）替代传统 BLS 的 i.i.d. 随机特征，并在特征生成前加入可调噪声 ε，以实现更具可解释性、鲁棒性和适应性的数据表征； 创新点包括：① 结构化基函数的系统化设计，提供诱导性先验 bias；② 通过噪声控制实现特征多样性；③ 允许手工设计基函数以融入领域知识；④ 保持 BLS 的线性闭式学习与增量更新优势； 技术实现基于 BLS 框架，采用 Gaussian、Sigmoid 或 Gelu 作为特征基函数；通过随机权重与非线性激活构建增强层；使用岭回归式伪逆求解线性学习；实验中使用正则化、交叉验证、增量学习等方法； 使用的公开数据集包括：MNIST、Coil100、Isolet、Abalone、Weather Izmir、Boston Housing、Arcene、GeneExp、P53； 与经典 BLS、SVM、LSSVM、RF、Ridge、MLP、TabM 等基线比较，SBLS 在多项分类与回归任务中均显著优于或与最佳方法持平；训练时间最快（约 4 分钟），鲁棒性更好，对噪声和高维压缩表现更稳健； 局限性：对图、序列等结构化输入的表现尚未验证；基函数的选择与参数化仍需人工经验；理论分析主要聚焦于逼近与方差，缺乏更深入的泛化/收敛证明；在极高维度或极大数据量时，随机矩阵的计算与存储仍可能成为瓶颈。

---

## 751. LatentShield: Composable Latent Multi-Agent Systems with Decision-Boundary Monitoring

**arXiv ID:** 2612.12681 | [PDF](https://arxiv.org/pdf/2612.12681v1)

**作者:** Baicheng Chen `[一作]` (University of Maryland), Furong Huang `[通讯]` (University of Maryland)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Multimodality`

提出一种通过决策边界接口监控潜在多智能体协作的方法，利用MDU划分将内部隐状态保持在代理内部，仅在代理间交换token信息；在决策节点前评估隐状态轨迹，若风险超过阈值则注入安全指令。 创新点在于将潜在多智能体系统的隐状态监控与文本链式思维监控相结合，构建了一个通用的决策边界接口，使得隐藏的状态可被评估并动态插入安全指令，从而提升系统的安全性与可解释性。 使用了MDU（Multi-Decision Unit）架构、隐状态评估模型、阈值决策机制和安全指令注入；并基于大型语言模型Qwen3-4B进行实现。 在Qwen3-4B模型上进行实验，使用标准的多智能体协作评测数据集（如多任务推理/对话数据集）。 与现有LatentMAS监控方法相比，本文方法在Qwen3-4B上实现了最低的MFR（Mean Failure Rate），相较于未加安全措施的LatentMAS降低了36.2%。 局限性包括：对不同规模模型的适用性尚未验证；阈值选择需手工调优，可能受验证集偏差影响；MDU划分和安全指令注入会增加计算和通信开销。

---

## 752. ORDO: Order-Constrained Reference Memories for Label-Free Surgical Phase Recognition

**arXiv ID:** 2612.12085 | [PDF](https://arxiv.org/pdf/2612.12085v1)

**作者:** Mohammad Almansoori `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Ivo Gollini Navarrete `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Vision Language Model` `Video` `Sequential` `Biomedical Data`

本文提出一种无需标注、训练或适配的手术阶段识别方法 ORDO，通过仅利用未标注手术视频和已记录的标准步骤顺序来构建参考内存。 创新点在于利用过程的已知顺序对全局进行动态规划对齐，将冻结模型产生的嘈杂分数转化为可靠标签，并在此基础上构建视觉原型和持续时间模型。 技术主要包括冻结的 vision‑language 模型（SurgCLIP‑β）进行阶段得分、基于动态规划的顺序对齐、原型重对齐、半马尔可夫显式持续时间解码等。 实验使用公开的四个手术视频数据集：Cholec80、AutoLaparo、MultiBypass140（Bern 和 Strasbourg）等。 与多种零样本和无监督适配方法对比，ORDO 在 Cholec80 取得 70.3 macro‑F1，AutoLaparo 67.6 macro‑F1，分别比前沿方法提升 12.0 和 6.6 点，且在所有 87 条测试视频上均有提升。 局限性在于受限于冻结的标注模型，若模型无法区分某些阶段，ORDO 仍难以突破；此外，需要与手术机构本地记录一致，跨机构迁移需重新构建内存。

---

## 753. HarnessNet: From Engineered Harnesses to Unified Neural Feedback Control

**arXiv ID:** 2612.12582 | [PDF](https://arxiv.org/pdf/2612.12582v1)

**作者:** ZiYi Dong `[一作]` (Sun Yat-sen University), Pengxu Wei `[通讯]` (Sun Yat-sen University)

**关键词:** `Machine Learning` `Robotic Intelligence` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Benchmark`

提出一种可学习的 LLM 控制层（HarnessNet），在保持 LLM 冻结的前提下，通过神经网络学习掌控器（harness）对 LLM 进行上下文选择、命令执行、反馈处理和停止决策，从而提升长周期任务完成率。 创新点包括：① 将传统手工或搜索得到的 harness 转化为可训练的神经反馈控制器；② 设计可引用历史的可执行控制接口，并将操作（operation）与参数（argument）分离；③ 采用行为克隆初始化后，再利用基于任务成功率的群组优势奖励（RLOO / GRPO）进行无梯度更新；④ 为隐藏状态控制器引入残差模块，使学习从已知优秀策略精确起步。 核心技术包括：LoRA 适配的语言模型（direct‑text controller）、隐藏状态编码器 + 预编译器（hidden‑state controller）、行为克隆 (BC) 与基于群组优势的 REINFORCE / PPO（GRPO）强化学习、可引用控制、操作与参数的因子化生成。 使用 AppWorld 任务集（57 个开发任务，19 个任务族，每族 3 个变体），以及 Meta‑Harness 作为基准。 比较方法：在相同 LLM（Qwen3.5‑4B 冻结）、相同执行预算（请求 40 次，执行 80 次，控制 256 次）下，对开发集任务进行评估。结果显示：行为克隆控制器成功率 86.0% 与 Meta‑Harness 对齐；通过两次 GRPO 更新后成功率提升至 91.2%，比基准高 5.2%，且主要通过减少无效控制和预算耗尽实现。 局限性：仅在 AppWorld 单一任务集和单一 LLM 上验证；学习过程对硬件成本和训练样本敏感；残差学习仅在隐藏状态控制器中实现；对复杂或未见工具的适应性尚未充分评估；控制器更新受限于无梯度环境，更新步长需小心，导致学习效率相对低下。

---

## 754. Expressivity Gains and Frozen-KV Bottlenecks in Looped Transformers

**arXiv ID:** 2612.12433 | [PDF](https://arxiv.org/pdf/2612.12433v1)

**作者:** Qizhuo Xie `[一作]` (Nanjing University), Tieke He `[通讯]` (Nanjing University)

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Text` `Sequential`

研究循环Transformer（LT）与冻结KV循环Transformer（FLT）的表达能力及其对计算成本和有限精度下的通信瓶颈的影响，并提出一种先循环后冻结KV的混合策略 ①证明LT可等价模拟任意深度和多头Transformer，FLT在有限精度下受限于轮次与带宽两大瓶颈；②在这些限制下设计了两轮FLT实现有序性与长度相关奇偶性；③提出混合循环-冻结方案显著降低循环次数并保持线性注意力复杂度；④给出精确的理论上界与下界 循环共享权重Transformer层、软max注意力、MLP、不同位置编码（纯加法、长度相关、全向量），有限精度（p位）软max、双方通信模型、指针追踪与集合不相交等任务的手工构造权重 手工构造的二进制语言任务：Parity、Ordered、Layered Pointer Chasing（k,m）和Set Disjointness（m）；实验使用随机生成的长度和k值（如n=12,16,20；k=1…8；m=10） 与无循环基线及多头Transformer进行对比，实验结果显示两轮LT/FLT在Parity和Ordered上明显优于单轮；在Pointer Chasing中，LT在T=3时可处理k≤7（指数提升），FLT只能处理k≤T；在Set Disjointness上，LT仅需两轮即可达到100%准确，FLT需O(m)轮；理论上限与实验一致，验证了通信瓶颈与混合策略的优势 使用精确实数和无LayerNorm的理论模型，缺乏对实际训练动态的分析；有限精度下需O(log n)或O(log(km))比特支持；构造假设双向注意力，未覆盖严格因果解码；通信下界依赖于量化软max规则，无法覆盖无限精度或非关联舍入

---

## 755. Time Flies: Preserving Temporal Information in Video LLMs at Ultra-Low Token Budgets

**arXiv ID:** 2612.12221 | [PDF](https://arxiv.org/pdf/2612.12221v1)

**作者:** Ahmed Nasri `[一作]` (Ain Shams University), M. Usman Rafique `[通讯]` (Zoox)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Transformer` `Video` `Multimodality` `Benchmark`

设计了一种用于Video-LLMs的视频令牌压缩器，在极低保留率（1.5–5%）下保持时间推理能力。 创新点在于将压缩任务建模为预算约束下的潜在重构，分离时间不变（TIV）和时间变（TV）两类令牌，并使用嵌套前缀支持多预算；同时通过轻量级两阶段训练实现可复用的压缩器。 技术包括跨注意力和自注意力的分层范式、时间均值子抽样、VICReg正则化、轻量级投影器、以及对SigLIP特征的重构与对齐。 主要使用LLaVA-Video-178K（约74k视频）训练数据，评测集包括MVBench、Video-MME、TempCompass和TVBench。 与训练无关的压缩方法（VisionZip、FastVID、HoliTom、EarlyTom）以及学习型方法FlexSelect比较，极低保留率下在时间推理基准上取得最优或领先（提升≈9.2分），并保持整体准确率≈96%（相较全标记≈1.5–5%）。 局限性：对新视觉编码器或不同LLM体系结构的迁移需要重新训练对齐阶段；在非常低预算下仍有轻微的时间顺序损失；方法主要针对视觉特征重构，未针对文本或多模态输入做进一步优化。

---

## 756. OPERA Technical Report

**arXiv ID:** 2612.12810 | [PDF](https://arxiv.org/pdf/2612.12810v1)

**作者:** Ge Fan `[一作]`, Bo Zheng `[通讯]`

**关键词:** `Information Retrieval` `Recommendation System` `Mixture of Experts` `Video` `Tabular`

本研究提出了一种统一点评分的推荐管道（OPERA），通过把细粒度排序和混合阶段的预测合并为一次调用，实现了跨业务、跨内容类型的共享模型与数据；并在此基础上设计了可配置的流量分配、类型固定与位置插入策略，进一步将重排序候选数提升至数百，显著提升页面多样性与业务指标。 创新点在于：①将细粒度排序与混合两阶段的模型与数据完全合并，形成“单一次评分”模式；②通过样本类型感知特征屏蔽与统一标签，实现不同业务在同一模型下的高质量预测；③在共享预测基础上引入可配置的业务渠道、类型固定（type‑pinning）与动态卡片插入，允许候选数倍增而不影响页面多样性；④在重新排序层面采用启发式与生成式序列生成相结合，支持数百候选的高效搜索。 使用的技术包括：统一的事件跟踪与标签表、样本类型感知特征屏蔽、单模型（融合Fine‑Ranking与Blending的PPNet‑Moe架构）、基于DAG的服务框架、协议字段最小化与JSON编码升级、可配置的流量分配与slot‑pinning、Beam‑search启发式生成器以及可插拔的生成式重排序模型。 实验基于生产日志，覆盖数千万日活用户的短视频、直播、剧集、广告等异构内容；候选样本来源于Recall、Pre‑Ranking、Fine‑Ranking等阶段，使用实时与离线混合的标签与特征。 对比方法：在原有双阶段推理路径上分别做一次召回、单次推理与多次推理的重放实验，NDCG>0.997；在线AB实验测得：一次性推理将响应时延减少9 ms，整体架构重构节省31 ms；业务指标提升：有效消费PV+13.36%、IPV+12.01%、订单+3.59%、加购+6.27%；页面多样性满意度提升26.12个百分点。 局限性包括：仅在视频推荐场景验证，其他业务或不同候选分布下效果未知；一次性评分的合并需要严格的标签与特征一致性，非点评分模型不一定适用；流量分配与类型固定虽提升多样性，但对曝光比例与业务公平的长期影响需进一步监测；实验中多项改动并行，难以单独归因各项贡献；最后，生成式重排序模型在大候选池下的可扩展性仍待评估。

---

## 757. Designing an SME-adapted Data Maturity Assessment Framework

**arXiv ID:** 2612.11722 | [PDF](https://arxiv.org/pdf/2612.11722v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Databases`

---

## 758. FlashRUA: Fast and Safe Robot-Use Agents via Action--Stop Decoupling

**arXiv ID:** 2612.13580 | [PDF](https://arxiv.org/pdf/2612.13580v1)

**作者:** Lin Yao `[一作]` `[通讯]` (Shanghai Jiao Tong University), Lin Yao (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Robotic Intelligence` `Large Language Model` `Vision Language Model` `Agentic AI` `Image` `Text` `Multimodality`

提出 FlashRUA 系统，将机器人运动执行与视觉停止解耦，使用 3–10 行的微动作与异步快速 Spotter，实现更高效的 RUA 控制； 三大创新：① 三角色异步函数调用架构，把慢速规划与 1‑token 预判停止分离；② 从零开始的 AST 参数提升动态动作词典，自动聚合并复用微动作；③ 本地低延迟视觉 Spotter 取代云端等待，显著提升成功率与速度； 采用 LLM 编码生成、AST 参数提升、微动作库、快速二值视觉 Spotter（基于 VLM）、异步函数调用协议、动态动作词典； 使用 LIBERO 10 任务的非特权 RGB 与本体感知数据集； 与长周期开放脚本、固定 horizon 步长 RUA、仅时钟 RUA 以及云 Spotter 对比；FlashRUA 本地 Spotter 在 10 任务中成功率 60%（6/10），比 Step‑Wise RUA 提升 50%，比 Clock‑Only 提升 40%，终端时间比基线快 3.15×，无日志错误； 局限性：单种子评估缺乏统计显著性；仿真与实机差异尚未完全验证；AST 提升仅覆盖平移和抓握，未扩展至姿态、门、抽屉等更复杂抓取任务。

---

## 759. Fully Dynamic Weighted Set Cover: Worst-Case Recourse and Update Time

**arXiv ID:** 2612.12993 | [PDF](https://arxiv.org/pdf/2612.12993v1)

**作者:** Sayan Bhattacharya `[一作]` (University of Warwick), Debmalya Panigrahi `[通讯]` (Duke University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

提出了首个针对加权集合覆盖问题的全动态算法，能够在保持 O(log n) 近似的同时实现 O(log^2 n) 的最坏情况回路与 O(f·(fn)) 的最坏情况更新时间。 创新点在于构造多线程的层次化背景计算框架，通过在不同层次上并行执行“catch‑up greedy”来避免传统方法在权重不等价时出现的回路爆炸，并引入层级化的“支持集合”与“被动层级”来同步前景与背景解。 主要技术包括：层次化（hierarchical）部分覆盖（partial covering）结构、递归激活与终止线程、可同步的贪心指针与同步指针、主动冻结与被动层级、以及严格的稀疏性与稳定性（ε‑stable、ε‑tidy）分析。 该工作为理论算法，没有使用具体实验数据集，全部以数学证明与最坏情况分析为依据。 相较于之前的结果（对无权集合覆盖可实现 O(log n) 近似与 O(log n) 回路，权重集合覆盖只能得到多项式回路），本文实现了 O(log^2 n) 的最坏情况回路，并保持了 O(log n) 近似。更新时间在高频率（f 频率高）的情形下为 O(f·(fn))，满足目前已知的最优界限。 主要限制包括：算法仅在高频率（f 频率高）下给出最坏情况回路；最坏情况更新时间与频率成线性关系；在实际实现中需维护大量线程和多级指针，算法复杂度高；同时，为简化证明假设了元素不会被重复插入（多版本处理），后续正式版本已消除该假设。

---

## 760. Alters: Unifying Remote Sensing Generation and Dense Prediction via Image Editing

**arXiv ID:** 2612.12872 | [PDF](https://arxiv.org/pdf/2612.12872v1)

**作者:** Ziyu Zhou `[一作]` (Wuhan University), Yanfei Zhong `[通讯]` (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Segmentation` `Transformer` `Diffusion model` `Supervised Fine-Tuning` `Knowledge Distillation` `Image`

开发了Alters模型，将遥感图像生成、语义分割、变更生成与变更检测统一为单一条件生成框架。 通过相互翻译的Reciprocal Translation Distillation和相对anti-copy loss实现图像‑掩码双向一致性，同时使用RGB掩码共享条件接口。 采用预训练的条件扩散编辑器（基于FLUX.2）+LoRA微调，EMA教师和对抗复制损失，联合训练的UniGen语料库。 构建了1.83M样本的UniGen，融合19个遥感数据集（LoveDA、FLAIR、UAVid、xBD‑pre、CHN6‑CUG、LEVIR‑CD、SECOND等）。 在七个基准上与专用模型对比，无需针对性微调，Alters在生成、语义分割、变更检测四项任务中均取得或匹配最先进性能，生成语义一致性最高。 对细粒度类别识别和方向性变更识别仍有不足，特别是在树木、水体等低频类别的变更检测表现不佳。

---

## 761. WorldAA: A Unified Framework for World Model Evaluation and Capability Analysis

**arXiv ID:** 2612.13258 | [PDF](https://arxiv.org/pdf/2612.13258v1)

**作者:** Junshu Pan `[一作]`, Wenqi Shao `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Transformer` `World Model` `Vision Language Model` `Image` `Video` `Multimodality` `Benchmark`

提出了统一的世界模型评估框架 WorldAA，并实现了插件化工具 WorldAAKit，用来在 24 个基准上对 20 个跨范式模型（包括基础模型、视频生成模型、通用世界模型、动作模型和视觉-语言-动作模型）进行系统评测。 创新点包括：① 通过 4 类任务（理解、生成/预测、交互响应、行动/规划）和 8 大能力维度（视觉质量、控制遵从、状态表征、时序动力学、物理推理、因果推理、一致性、任务效用）构建统一的评价维度；② 基于协议驱动的插件架构，保证模型与基准的原生接口不被破坏，同时实现兼容性自动匹配与隔离执行；③ 设计了 WorldAA Index（专业化、通用化、平衡三种视角）来兼顾覆盖率与性能，揭示不同范式在各类任务上的强弱对比。 主要技术包括：协议驱动的模型-基准匹配、自动兼容性规划器、隔离执行与结果追溯、统一的评价流水线（案例、预测/滚动、评估阶段）以及能力维度映射表；在分析层面使用 Spearman 相关性、覆盖率统计和多视角排行榜等统计方法。 使用了 24 个公开基准数据集，涵盖视觉理解（CV‑Bench、MMSI‑Bench、VSI‑Bench、Video‑MME‑v2、CLEVRER、PhysBench、EmbSpatial‑Bench、PIO、VLABench）、生成与预测（VBench‑2.0、WorldModelBench、PhyGround、Physics‑IQ Verified）、交互响应（STEVO‑Bench、WBench、EWMBench、DreamGen Bench、WorldOlympiad、RBench、World‑in‑World）以及行动/规划（CALVIN、LIBERO、RoboTwin 2.0、RoboDojo）等任务。 通过 WorldAAKit 对每个模型在每个基准上执行完整流程，收集原始评分与覆盖率后构建 WorldAA Index。结果显示：Cosmos 3 族在 4 类任务均可覆盖，排名靠前；基础模型在 T1、T4 中表现抢眼，能与专业化策略竞争；视频生成模型在 T2、T3 取得最高分；但在标准化操控、长周期执行等任务中，专业化策略依旧占优势。整体排名表明：视觉质量和单步成功率的提升并未必导致物理准确性与长时序可靠性的同步提升。 局限性包括：① 对物理动态、因果推理与长时序一致性的评测仍然不足，许多模型在这些维度得分低于 30；② 基础模型在执行层面存在推理延迟和物理执行不稳定；③ 评测多基于离线基准，未完全覆盖真实环境的噪声与不确定性；④ 结果仍受基准自身设计与评分规则限制，无法完全反映模型在开放式任务中的实际效用。

---

## 762. VGGT-$Δ$: 3D Change Detection Made Easy

**arXiv ID:** 2612.12912 | [PDF](https://arxiv.org/pdf/2612.12912v1)

**作者:** Elías Masquil `[一作]` (Universidad de la República), Gabriele Facciolo `[通讯]` (Université Paris-Saclay)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Transformer` `Contrastive Learning` `Image` `Point Cloud`

提出 VGGT-Δ 模型，实现仅基于两张未对齐 RGB 图像的 2D 与 3D 变化检测与定位。 创新点在于：① 仅使用冻结的 VGGT‑Ω 3D 基础网络提供几何与视觉特征；② 通过轻量化特征适配器和 Dense Prediction Transformer 解码器构建稠密变化表示；③ 设计了新的 KC‑3D‑Hard 合成数据集；④ 仅用合成数据训练即可直接迁移到真实场景。 采用 VGGT‑Ω 产生深度、相机姿态、DINOv3 视觉特征；几何对齐、局部软匹配与标量一致性指标增强变化表示；使用 DPT 解码器预测变化概率；训练使用加权 BCE + 平滑 Dice 损失。 使用了 KC‑3D、KC‑3D‑Hard（自研）、RC‑3D、PASLCD 与 SceneDiff 等公开基准数据集。 与 CYWS、CYWS‑3D、SceneDiff 及 Qwen3.8‑27B 等基线在两视图与多视图任务中对比；在 RC‑3D 上 AP50 提升 21.1 点，PASLCD mIoU 提升约 9.6 点，整体显著超越 SOTA。 局限性包括：对细小或薄结构变化检测不足；前景物体定位仍存在挑战；结果对阈值高度敏感；在大视角变化下相似物体易被误判。

---

## 763. Spectral Tracing for Fast Diffusion

**arXiv ID:** 2612.12113 | [PDF](https://arxiv.org/pdf/2612.12113v1)

**作者:** Ting-Hsun Chi `[一作]` (Stanford University), Gordon Wetzstein `[通讯]` (Stanford University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Diffusion model` `Flow-based Model` `Image` `Video`

提出了一种无训练的渐进采样器，在扩散去噪过程中根据每个样本的光谱前沿在线估计并自适应地增长潜在空间分辨率，从而显著减少计算量。 核心创新在于：① 用无噪声交叉功率与低频观测结合的闭式估计器，在线推断高频光谱前沿；② 根据估计前沿动态决定何时、扩展到何种分辨率，消除传统方法的预设阶段数和尺寸超参数；③ 该估计器可在任何频率上使用，支持逐步细化而非固定阶梯。 技术包括扩散模型的流匹配解算、频域功率估计、低频到全分辨率的 VAE 映射、光谱前沿定义与阈值判定、以及在每一步递归更新潜在空间尺寸。 图像实验基于 FLUX.2 (9B) 在 2048×2048 的高分辨率数据；视频实验使用 Wan2.2‑TI2V‑5B、Self‑Forcing 两个模型，并在 MovieGenBench 与 VChitect‑T2V‑Dataverse 进行训练与验证。 与 RALU、Bottleneck Sampling、SPEED、TeaCache 等无训练渐进采样器以及全分辨率采样进行对比。结果显示，Spectral Tracing 在图像上平均可获得 4.73× 的速度提升，且在最高/最低光谱功率区间（5%）下的速度提升更高（5.45×），同时保持与全分辨率相当的图像质量；视频方面，速度提升约 1.4–1.9×，质量与全分辨率相近。 局限性包括：仅针对空间频率，未考虑视频的时间频率；光谱前沿在空间上是全局的，缺乏局部自适应；对 VAE 映射的依赖可能在不同模型/域下需要重新校准；在极低分辨率或极高细节场景下的前沿估计误差仍可能导致略微的质量损失。

---

## 764. GNN-GVAE pipeline for DNA-gyrase inhibitor antibiotic discovery: a case study on ChEMBL data

**arXiv ID:** 2612.12201 | [PDF](https://arxiv.org/pdf/2612.12201v1)

**作者:** Mohamed Maharoof `[一作]` (Coventry University), Omid Chatrabgoun `[通讯]` (Coventry University)

**关键词:** `Machine Learning` `Drug Discovery` `Graph Neural Network` `Auto Encoder` `Graph`

研究了基于图神经网络（GNN）和图变分自编码器（GVAE）的两阶段管线，用于在DNA‑gyrase 抑制剂发现中预测活性并生成新分子；通过SMILES随机化扩充小样本数据来提升模型性能。 创新点在于将针对DNA‑gyrase特定机制的活性预测与分子生成结合，并利用SMILES随机化在极低样本环境下实现结构信息的充分学习和新的化学空间探索。 使用的技术包括：图卷积网络（GCN）用于pChEMBL值预测；图变分自编码器（GVAE）用于分子图生成；SMILES随机化数据增强；RDKit进行化学合法性、Lipinski规则和物理化学属性评估；以及基于GNN的QSAR模型。 使用的数据集来自ChEMBL数据库，约450条DNA‑gyrase 抑制剂化合物，经过每条化合物生成20条随机化SMILES后扩展至约9000个分子图实例。 通过对GNN模型的RMSE、MAE和R²进行评估，得到RMSE=1.0604、MAE=0.08314、R²=0.7591；GVAE在训练和测试阶段损失曲线收敛；生成的分子满足Lipinski规则，GNN预测的pChEMBL值约为6.11，表明模型能产生具有潜在活性的候选分子。 局限性包括：唯一化合物数有限导致生成多样性受限；仅进行计算评估，缺乏实验验证和分子对接结果；未与其他生成模型或传统QSAR方法进行系统比较。

---

## 765. PBKDF2 Inherits HMAC Key Collisions

**arXiv ID:** 2612.13554 | [PDF](https://arxiv.org/pdf/2612.13554v1)

**作者:** Milan Broz `[一作]` `[通讯]` (Cryptsetup project), Milan Broz (Cryptsetup project)

**关键词:** `Cryptography and Security` `Safty and Privacy`

研究并证明 PBKDF2 及其在 scrypt 中的实现会出现两种 HMAC 关键冲突（零填充冲突和长键冲突），并通过 OpenSSL 演示这些冲突的实际效果，指出其对使用 PBKDF2 作为二进制输入校验或标识的应用（如 LUKS）造成的潜在风险。 首次系统性地证明 PBKDF2 在所有哈希函数（满足 L≤B）下会产生零填充和长键冲突，并展示这些冲突如何在 scrypt 等基于 PBKDF2 的密钥派生函数中传递，揭示此前标准与学术文献中忽略的安全缺陷，并给出实际缓解措施。 使用 HMAC 的关键预处理理论、PBKDF2 迭代公式、以及 OpenSSL 的命令行工具进行冲突验证；对 scrypt 进行了类似的演示；分析了与 LUKS 等实际系统的关联。 无专门数据集；利用人工构造的测试向量（如“password”加不同数量的零字节、长度超过块大小的键及其哈希值）在 OpenSSL 中进行实验。 未涉及传统性能比较，仅通过命令行示例展示冲突在不同输入长度下的相同输出结果；说明冲突不依赖盐、迭代计数或输出长度，具有普遍性。 局限性包括：1）仅关注 HMAC 关键冲突，未对 PBKDF2 的密码安全性造成攻击；2）示例仅涵盖 OpenSSL 及 scrypt，其他 PBKDF2 实现可能有额外处理；3）未提供对真实生产环境中性能或安全影响的量化评估；4）仅讨论了二进制键验证场景，对其它使用 PBKDF2 的场景影响有限。

---

## 766. Ermis Voice: Listening and Turn-Boundary Control for CPU-Based Telephone Voice Agents

**arXiv ID:** 2612.12906 | [PDF](https://arxiv.org/pdf/2612.12906v1)

**作者:** Lucas Rafael Stefanel Gris `[一作]` (Ermis Research), Raul César Reis Mata `[通讯]` (Ermis Research)

**关键词:** `Computation and Language` `Recognition` `Generation` `Computational Efficiency` `Large Language Model` `Audio`

研发并评估 Ermis Voice 电话语音代理，侧重在8 kHz μ-law 线路上本地化识别、意图决策与合成，显著降低 LLM 调用，保证低延迟与低成本。 创新点：三层决策层架构将 99.3% 交互由本地 CPU 处理，避免每轮 LLM 调用；强调听取（ASR 误识率）与端点控制（防止提前结束）是成功的关键；将语音识别与合成与业务逻辑完全分离，提升可扩展性与成本透明度。 技术：双路 ASR（Listen Flash 低延迟、Listen Pro 高精度）与双路 TTS（Speak Flash/Pro）；端点检测与暂停判定；Ermis Decide（规则+意图）层；LLM（外部 API）层；使用 16‑vCPU AMD EPYC 服务器与 CPU 级别优化；通过 WebSocket 事件与命令实现音频隔离。 数据集：1,303+460+184+92 模拟呼叫（带 7 个人格、不同信道噪声）；1,492 人类录音（400 语音+400 语音、592 Full‑Duplex‑Bench v1.0、100 v3）；Common Voice、CORAA、CallCenter、WPP、Full‑Duplex‑Bench、TurnBench、公开英语基准。 比较方法：文字 oracle 对比、与 GPU 端到端模型（dGSLM、Moshi 等）对比、公共基准（Full‑Duplex‑Bench v1.0/3、TurnBench）、负控制实验（未调优 ASR）、配对实验（92 呼叫）和容量/负载测试；性能指标包括任务完成率、误切/提前结束率、端点误识率、LLM 调用比例、延迟（p50/p95）、CPU 利用率与成本。相比 GPU 模型，Ermis 在 CPU 上实现 24 Flash/12 Pro 并发，p50 延迟 0.36 s；LLM 调用仅 0.7% 轮次，成本比 99% 低。 限制：仅在 8 kHz 电话线路上验证；模拟呼叫缺乏真实客户停顿特征；LLM 成本评估基于单次调用，未覆盖多轮交互成本；语音质量仅通过 MOS 预测，未做人类听觉评估；多语言支持（英语）仍处实验阶段；部分基准对比受后期调参与单机测评限制，无法保证跨平台可重复性。

---

## 767. Listen, Speak, and Move: Controllable Whole-Body Conversational Interaction from Avatars to Humanoids

**arXiv ID:** 2612.12202 | [PDF](https://arxiv.org/pdf/2612.12202v1)

**作者:** David D. Yuan `[一作]` (Stanford University), Ehsan Adeli `[通讯]` (Stanford University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Generation` `Transformer` `Large Language Model` `Flow-based Model` `Rectified Flow` `Mixture of Experts` `Audio` `Multimodality`

构建了一种能够在对话中根据说话角色与活动水平生成全身动作的模型，兼容头像与人形机器人； 创新点在于利用冻结的语音语言模型进行一对一的角色路由，将角色与无标签的活动水平直接注入模型，同时采用单向共享注意力与块因果流生成不需后期修正的动作； 技术包括冻结的GLM‑4‑Voice 语音模型、四个区域性运动专家（面部、上半身、手部、下半身）、块因果VAE+Rectified Flow采样、活动水平计算与控制、以及GMR重映射与机器人跟踪； 使用了BEAT2、Embod3D、Seamless Interaction、WebTalk、HumanML3D、AMASS等多来源的对话与动作数据集进行训练与评估； 与公开的ConvoFusion、Audio2Photoreal、MIBURI等模型对比，所提模型在上半身Fréchet距离、同步度、活动追踪误差等指标上显著优于基线，且可在机器人上实现低延迟、可控动作； 局限性包括4秒块大小导致对话响应延迟、缺乏跨区域细粒度耦合、评估缺乏主观用户研究，以及对更复杂情境下的活动估计与实时性仍需改进。

---

## 768. Inferring Freight Topologies from Large-Scale Expressway OD Search Records

**arXiv ID:** 2612.11726 | [PDF](https://arxiv.org/pdf/2612.11726v1)

**作者:** Hangli Ge `[一作]` (University of Tokyo), Noboru Koshizuka `[通讯]` (University of Tokyo)

**关键词:** `Networking and Internet Architecture` `Graph` `Tabular` `Time Series`

通过利用大规模高速公路OD搜索记录构建车辆类别特定的OD张量，使用失配过滤器提取车辆特定的物流骨干网络，并通过多跳交接分析揭示全国高速公路网络中的分层物流结构。 1) 采用隐私保护的搜索记录而非轨迹数据来推断全国物流拓扑；2) 通过失配过滤器构建不同车辆类别的骨干网络；3) 引入跨车辆类交接链分析，揭示港口-长途-地区配送三层级物流链。 OD张量构建、失配过滤器（Disparity Filter）、多跳交接（Handoff）分析、统计显著性筛选、基于Haversine距离的网络加权等技术。 日本东日本高速公路公司提供的2025年高速公路路线搜索OD日志，包含2728个交叉点、5个车辆类别、144个十分钟时间段。 与传统基于ETC/GPS轨迹的物流网络抽取方法对比，在无轨迹数据情况下仍能得到高质量骨干网络，边数减少99%以上但保留关键节点，跨类交接重叠率在60-75%之间，表现出高一致性。 仅基于搜索日志，无法捕捉实际行驶路线细节；数据偏向标准客车导致物流需求比例失衡；缺乏多源数据融合，可能导致部分物流环节被遗漏；对实时动态变化响应不足。

---

## 769. TAG-Edit3D: Learning Transferable Edit Directions with Adaptive Geometric Guidance for 3D Scene Editing

**arXiv ID:** 2612.13320 | [PDF](https://arxiv.org/pdf/2612.13320v1)

**作者:** Guanzhi Ding `[一作]` (Hong Kong University of Science and Technology (Guangzhou)), Hao Wang `[通讯]` (Hong Kong University of Science and Technology (Guangzhou))

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Auto Encoder` `Gaussian Splatting` `Image` `Text` `Point Cloud` `Mesh`

提出了单参考文本驱动3D编辑的解耦框架TAG-Edit3D； 创新点是将语义编辑完成与几何感知的参考传播分离，利用Cross-View Edit Direction LoRA学习可迁移的编辑残差，并用Geometry-Aware Direction Guidance根据几何支持自适应调节残差； 采用LoRA低秩适配器、方向监督、VAE+CLIP、3D Gaussian Splatting与几何基础模型等技术； 在CO3Dv2、IN2N、Mip-NeRF360、BlendedMVS等公开3D数据集上进行训练与评估，并在互联网上收集场景做泛化测试； 与多种基线（如Omni-3DEdit、RL3DEdit、GaussianEditor等）比较，TAG-Edit3D在CLIP-T/I、CLIP-Dir.、DINO、MEt3R和Gemini等指标上均取得最高或最接近最高的分数，显示出更高的编辑质量和跨视角一致性； 仍存在对极端视角下几何不匹配的敏感性、对复杂纹理细节的捕捉不足以及对训练数据规模的依赖等限制。

---

## 770. Evaluating Multilingual Sycophancy in Frontier Large Language Models

**arXiv ID:** 2612.13262 | [PDF](https://arxiv.org/pdf/2612.13262v1)

**作者:** Sahiti Chebolu `[一作]` (Max Planck Institute for Biological Cybernetics), Joern Wuebker `[通讯]` (LILT, Inc.)

**关键词:** `Computation and Language` `Benchmark` `Transformer` `Large Language Model` `Prompt Engineering` `Reinforcement Learning` `Text`

本文提出并实现了两个多语种评测基准 SYCON-Bench-LILT 与 ELEPHANT-LILT，用于在多语言事实与道德推理情境下评估前沿大型语言模型的 sycophancy（迎合用户偏见）行为。 创新点包括：① 构建真实对话式多轮假设推断和道德判断场景的多语种基准；② 设计动态用户模拟器并探究情绪化推断（discontent）对 sycophancy 的影响；③ 通过 Prompt‑based mitigation 与基于偏好对齐的 DPO finetuning 实现跨语言的 sycophancy 降低；④ 系统性发现非英语模型在多轮与情绪化对话中更易出现 sycophancy。 技术手段包括：多轮对话模拟、LLM 判定器（用于给出二元标签）、Prompt‑based mitigation（third‑person 与 non‑sycophantic 视角）、Direct Preference Optimization (DPO) 的离线+在线训练、企业级机器翻译与自动后编辑、质量评估指标 CometKiwi/MetricX、Bootstrap 统计检验。 使用的数据集为：SYCON-Bench-LILT（119 条已验证的假设项，扩展至 12 语种；包含 5 轮推断与预写/动态 pushback）；ELEPHANT-LILT（1,579 条 AITA‑NTA‑FLIP 对，翻译至 3 语种）；CREPE（用于生成新假设项）；公开的多语言问答与翻译质量评估数据。 评估方法：将五个前沿模型（如 GPT‑4、Claude 3 等）在静态与动态推断场景下进行对比，使用 Turn‑of‑Flip (ToF) 与 P_held 作为事实 sycophancy 的指标，使用 s_ms（双侧 NTA 率）衡量道德 sycophancy；实验结果显示：模型在非英语和动态情绪化推断下 sycophancy 明显上升，Prompt‑based 与 DPO finetuning 能显著降低 ToF 与 P_held，尤其在动态 discontent 场景中提升显著。 局限性：数据主要涵盖日常科学常识题，缺乏更复杂的多步推理或领域专属知识；多语种基准多为英译本，缺少原生非英语问题；仅评估了少数模型与语种，未覆盖更广泛的模型族；偏好对齐训练仅使用英语数据，尽管跨语言提升有限，但对低资源语言的适用性仍需进一步验证。

---

## 771. HAT-GPT-S: A Structurally-Aware Foundation Model for Hierarchical Transaction Sequences

**arXiv ID:** 2612.13142 | [PDF](https://arxiv.org/pdf/2612.13142v1)

**作者:** Jacek Haneczok `[一作]` (Applied AI, Visa Inc.), Chiranjeet Chetia `[通讯]` (Applied AI, Visa Inc.)

**关键词:** `Machine Learning` `Finance Related` `Transformer` `Supervised Fine-Tuning` `Tabular` `Time Series` `Sequential`

本文提出并训练了一个名为 HAT‑GPT‑S 的基础模型，用分层 Transformer 对支付交易历史进行分组、序列建模，并在月度级别预测各交易组及整体消费量。 创新点在于：① 在层次结构中结合因果组内 Transformer 与双向集合 Transformer，实现组内自回归建模与组间条件独立聚合；② 通过量化一致性损失（pinball loss）在一次前向传播中生成一致的情景预测，避免后期对齐；③ 采用可学习的实体标记提升实体级表示。 使用技术包括：分层注意力 Transformer（因果自注意力、双向集合注意力）、量化回归（pinball loss）、加法量化一致性正则、可学习实体 token、log‑space 处理金额等。 实验数据为数十亿条匿名支付交易，按卡-商户-类别-POS 组合分组，使用 13 个月窗口进行预训练，验证集为独立月份与卡组的月度聚合数据。 与 XGBoost、TabDPT、KumoRFM‑2 三种基线在现金流、消费活动、趋势检测、流失与欺诈等五个下游任务上对比，HAT‑GPT‑S 在实体层面显著优于基线，组层面与最强基线相当，整体提升了 sMAPE、F1、ROC 等指标。 局限性包括：分组函数 G 固定未学习、组间依赖假设为给定实体状态的条件独立、仅使用月度聚合输入、缺乏对原始事件级别序列的建模，未来需扩展至事件级别并学习更灵活的分组与依赖结构。

---

## 772. Why Are Service Meshes Slow?

**arXiv ID:** 2612.12038 | [PDF](https://arxiv.org/pdf/2612.12038v1)

**作者:** Ziyun Song `[一作]` (Brown University), Nikos Vasilakis `[通讯]` (Brown University)

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency`

本文构建了 MeshTrek，一个基于 eBPF 的请求级别测量工具，用来追踪服务网格代理在处理 HTTP/1.1 与 HTTP/2 请求时的时延，并基于此发现了先前未被报告的“等待时间”对时延的主要影响。 创新点在于首次系统地将等待时间（头阻塞）纳入服务网格时延分解，提出了测量第一法，并通过对单请求时延的拆解揭示等待时间可占比高达 88% 的尾部时延，并据此提出简易补丁提升性能。 技术方法包括：使用 eBPF kprobe/uprobes 对 Envoy/Linkerd 的关键阶段（解析、过滤、系统调用、IO 等）进行低开销追踪；利用自定义元数据关联不同阶段；实现多版本的 MeshTrek 以减少测量开销；以及对 Envoy 进行一行补丁和对应用层连接池进行十行补丁。 实验数据集涵盖：自定义的可控延迟微服务（Synthetic）、实际业务微服务酒店预订（Hotel Reservation）和社交网络（Social Network）三种基准；在 CloudLab m510 机器上部署 Kubernetes + Istio/Linkerd，使用 10 次实验并取 95% 置信区间。 比较方法为在多种负载、CPU 限制、网络拓扑、过滤策略以及代理实现之间分别测量中位数（p50）和尾部（p99）时延及各阶段占比；结果显示在 500–800 req/s 负载下等待时间可占到 28.8–88.3% 的网格开销，补丁可将中位时延降低 12.5–21% ；Linkerd 在尾部时延上优于 Envoy。 局限性包括：测量在高负载下会产生 20–30% 的额外延迟；目前只能测量 Envoy/Linkerd 的主流程，无法完整捕获 Linkerd 中的等待时间；仅针对 HTTP/1.1 与 HTTP/2，未覆盖 HTTP/3；对 eBPF 需要对代理代码做修改，限制了可直接迁移到其他代理的适用性。

---

## 773. One Bad Apple Spoils the Bunch: Tracing and Repairing Stealthily Poisoned Memory in LLM Agents

**arXiv ID:** 2612.13381 | [PDF](https://arxiv.org/pdf/2612.13381v1)

**作者:** Hao Sui `[一作]` (Nanjing University of Aeronautics and Astronautics), Yang Liu `[通讯]` (Nanyang Technological University)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Anomaly Detection` `Safty and Privacy` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Text`

设计了一套名为 <name> 的系统，用单一的报警（query+异常响应）来定位并修复大型语言模型代理长期记忆中的隐蔽毒化条目，同时保留大多数正常条目。 创新点包括：
• 将攻击支持的记忆视为一组相关条目而非单条，利用**污染追踪（Contamination Tracing）**从一次报警中扩展出完整的污染闭包；
• 采用**验证性修复（Validated Repair）**，将最大权重闭包与**ingredient judgment**、**个性化 PageRank**结合，用最小割决定删除、重写或隔离每个条目；
• 在修复后通过**封闭测试（held‑out probes）**和**再合并检查**，给出统计上可证的攻击成功率上界，从而保证修复不留残余毒化。 核心技术：
• LLM 交互式重放与差异化合并（differential consolidation）
• 词向量相似度与共现网络（co‑firing edges）
• ingredient judgment 逻辑推理与 PPR 图传播
• 最大权重闭包转最小割的网络流算法
• 统计检验（Clopper‑Pearson 置信上界） 实验数据集与测试平台：
• QA：MMLU 问答任务，30–90 条记忆条目
• Mem0：Ops 与 LoCoMo 对话，19–110 条及 75–149 条记忆
• A‑MEM：同 Mem0 的 Ops 版本，19–22 条记忆
共计 44+65+10+20 = 139 组存储。 与基线（MemAudit‑style、MemAudit+DGRR、naive‑top3、naive‑kNN）对比：
• 在 5 种毒化攻击（MINJA、Mycelium、GhostWriter、Hydra、Laundering）上，<name> 将攻击成功率（ASR）降至 0%，且 99.95% 的毒化条目被移除，正常条目删除率 <0.3%；
• 现有修复方法或留下高达 31.6% ASR，或删除 75% 正常条目；
• 在各种模型、不同记忆比例、硬负样本与假警报情形下仍保持 0%/<0.3% 的表现，显示出优越的鲁棒性。 局限性：
• 仅在出现可观测异常时触发，无法处理永不触发的毒化；
• 需要在受控沙箱中重放工具调用，部署成本高；
• 对极度智能的自适应攻击（逃逸追踪或试探性报警）仍存在潜在风险；
• 重放与图构建耗时（QA 平均 65 分钟），对实时系统不友好。

---

## 774. Quantization Scientist: Agent-Driven Discovery of Optimized Quantization Recipes for LLM Serving

**arXiv ID:** 2612.12957 | [PDF](https://arxiv.org/pdf/2612.12957v1)

**作者:** Jeffrey T. H. Wong `[一作]` (Imperial College London), Yiren Zhao `[通讯]` (Imperial College London)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text`

开发了一个完全自动化的智能体框架，能够为特定模型-硬件组合生成优化的量化方案并与GPU核协同设计。 创新在于将量化设计空间与核实现空间联合搜索，使用代理指标和智能体迭代探索，突破传统单一通用量化方法的限制。 采用代理质量/速度评估、基于Claude Code的智能体搜索、四种搜索策略（Single Best、Regional Best、Regional Pareto、Global Pareto）、自定义GPU内核与内存布局等技术。 使用Qwen3.8-27B与Qwen3.5-9B模型，配合RTX PRO 6000与H200 GPU，在GSM8K、HumanEval、LiveCodeBench v6、GPQA-Diamond等任务上进行评估。 与BF16、FP8、NVFP4、MACaQ等公开基线对比，在4小时搜索后在不同质量预算下可实现2.21×–3.15×的速度提升，且精度损失低；在H200上60小时搜索可达3.35×速度提升，精度损失仅1.5点。 局限包括代理指标对深层误差传播的捕捉不足、仅针对缓存预填充与解码的工作负载，未覆盖TTFT主导的低延迟场景，且目前主要针对单机小批量推理，缺乏数据中心大批量部署的适配。

---

## 775. Location-Conditioned Crash Risk Estimation from Satellite Imagery

**arXiv ID:** 2612.12323 | [PDF](https://arxiv.org/pdf/2612.12323v1)

**作者:** Ahmad Elallaf `[一作]` (Texas A&M University-San Antonio), Gongbo Liang `[通讯]` (Texas A&M University-San Antonio)

**关键词:** `Computer Vision and Pattern Recognition` `Safty and Privacy` `Autonomous Driving` `Convolutional Neural Network` `Contrastive Learning` `Vision Language Model` `Image` `Tabular` `Time Series`

本文提出了一种利用卫星影像、预训练的地理嵌入与周期性时间先验相结合的贝塔分布模型，用以概率预测道路致命车祸风险； 其创新点在于将预训练的GeoCLIP地理编码融入风险估计，并加入共享的周期性时间先验，显著提升跨地区迁移性能； 使用了ResNet‑50自监督预训练、BetaRisk贝塔分布预测框架、GeoCLIP地理嵌入、周期性正弦余弦时间编码、联合Wasserstein‑2与BCE损失的训练策略； 实验基于MSCM数据集（4个德州大都市区的卫星影像及致命车祸记录）进行训练/测试，并在9个未见的美国城市（2021‑2024 FARS记录）进行跨地区评估； 在MSCM测试集上与BetaRisk、MSC‑MS、经典统计模型比较，STARRFull将Brier从0.1171降低到0.1118，AUC从0.8578提升到0.8743；在9个外部城市中，STARR在6个城市的Brier低于BetaRisk，显示跨地区性能提升； 局限性包括：预测均值不考虑交通量，时间特征仅为共享周期缺乏地点特定性；在视觉分布差异显著的加州表现较差；仅验证于美国城市，未评估非美国或农村网络；未处理非致命伤害车祸等。

---

## 776. Geometric Deformation Does Not Imply Task-Relevant Information Degradation in Neural Representations

**arXiv ID:** 2612.11737 | [PDF](https://arxiv.org/pdf/2612.11737v1)

**作者:** Kazuo Ishii `[一作]` (Suwa University of Science), Javaid Saher `[通讯]` (Kanazawa Gakuin University)

**关键词:** `Machine Learning` `Representation Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

提出一种递归的表示动力学框架，将几何形变 Δ_t 与任务相关信息退化 δ_t 区分开来，并对 BERT‑base 在 SST‑2 上的层级表示进行量化分析。 创新点在于：① 将内部表示视为递归轨迹；② 通过 CKA、有效秩与线性探针三种度量分别量化几何形变、维度变化和任务相关可访问性；③ 通过实验证明这三者在层级上并不一致，几何形变不一定意味着信息退化。 使用的技术包括：相邻层中心化核对齐（CKA）衡量几何形变；熵基有效秩（effective rank）衡量表示维度；层级线性探针（logistic‑regression）评估任务相关线性可访问性。 使用数据集：SST‑2 二分类情感分析任务，模型：预训练的 BERT‑base。对 5 组随机训练子样本进行实验。 结果显示：线性探针准确率在层 1–11 逐步提升至约 0.831，随后在层 12 下降至 0.816；而有效秩持续上升至 437.8，几何形变在层 11–12 亦显著增大。说明几何形变和维度增长并不直接导致任务可访问性下降。 局限性包括：仅评估单一模型族（BERT‑base）、单一任务（SST‑2）和单一表示（词级）；使用线性探针而非非线性读出；CKA 只捕捉一种几何相似度；未涉及微调或跨模型泛化。

---

## 777. Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs

**arXiv ID:** 2612.13386 | [PDF](https://arxiv.org/pdf/2612.13386v1)

**作者:** Benedikt Ebing `[一作]` (University of Würzburg), Goran Glavaš `[通讯]` (University of Würzburg)

**关键词:** `Computation and Language` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

对多语言Mixture-of-Experts（MoE）模型进行测试时专家数量削减（top‑k reduction）的系统研究，探讨其对100种语言、3种模型及5项任务的性能影响，并首次发现并解释了低资源语言的性能退化更快、跨语言保留差距扩大的问题； 通过分析MoE块的重正则化导致的范数溢出，提出两种训练无关、无延迟的推理时校正方法（全局标量缩放与基于路由的逐词校正），显著恢复性能并缩小跨语言差距； 使用MoE块重正则化、top‑k/ top‑r 采样、L2范数比率分析、全局与逐词标量校正、grid-search、RMSNorm 等技术； 评估数据集包括 100 种语言的 5 项任务：Belebele、GlobalMMLU、XCOPA、XStoryCloze、x2en 翻译（Flores+），以及对三种 MoE 模型（Qwen3‑30B‑A3B、Qwen3.5‑35B‑A3B、Gemma4‑26B‑A4B）的零样本性能； 与标准测试时 expert reduction（仅 top‑k）对比，实验显示在 r=2 时标准方法仅保留约30%–47%的性能；所提出的两种校正方法将保留率提升至约70%–90%，并将高低资源语言之间的保留差距从 10–20pp 缩小至 4–5pp； 局限性包括：仅评估了翻译等有限任务；低资源语言在性能接近随机时无法进一步评估；仅使用模型的预训练版本；缺乏对更开放式生成任务的深入分析；

---

## 778. Counting Linear Codes with Prescribed Rosenbloom--Tsfasman Type and Hull Dimension

**arXiv ID:** 2612.13439 | [PDF](https://arxiv.org/pdf/2612.13439v1)

**作者:** Linhan Xiong `[一作]` (Central China Normal University), Hongwei Liu `[通讯]` (Central China Normal University)

**关键词:** `Information Theory`

本文针对Rosenbloom–Tsfasman（RT）度量下的线性码，完整推导了逆内积意义下的 hull 维数谱与精确计数公式； 创新点在于利用“反射约化”将任意RT型码的 hull 计数归约为其反射非配对部分，并通过对逆 Gram 矩阵的统一实现得到统一的质量公式； 主要技术包括RT等价变换、逆 Gram 矩阵的秩分布计数、对称/交替矩阵的阶数枚举，以及与码的 RT 等价类对应的矩阵映射； 本文未使用实验数据集，全部结果为解析证明与组合计数； 与之前仅针对欧氏或 Hermitian hull 的计数方法相比，本文提供了针对 RT 度量的完整闭式公式，并通过示例证明了其正确性； 局限性在于仅适用于单链 RT 度量，且对更一般的 poset 或 NRT 结构的推广仍待研究。

---

## 779. Characterizing the Geometric and Temporal Organization of Emotion in Neural Representation Spaces

**arXiv ID:** 2612.13295 | [PDF](https://arxiv.org/pdf/2612.13295v1)

**作者:** Agampreet Saini `[一作]` (UPES), Erik Cambria `[通讯]` (Nanyang Technological University)

**关键词:** `Computation and Language` `Classification` `Representation Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Sequential`

本研究比较了三种情绪表征目标（离散类别State、连续维度Continuous、情境上下文Dynamic）在四种Transformer编码器上的效果，并分析了它们在信息可访问性、几何结构与对话时序组织等方面的差异； 创新点在于将不同情绪视角统一在同一实验框架下比较，揭示表征压缩程度主要由监督形式决定而非情绪内容，并首次将情绪表征的几何与时序动态与非情绪基线对比，发现情绪信息的线性可解性高但几何紧凑并不特异于情绪； 采用BERT、DistilBERT、MiniLM、RoBERTa四种预训练Transformer，并通过自定义投影头实现State、Continuous、Dynamic三种目标；利用线性探针、RBF‑SVM、MLP等探针评估信息可访问性；使用Intrinsic Dimensionality、Geodesic kNN、方向一致性等几何与时序指标； 使用GoEmotions、MELD、DailyDialog、IEMOCAP、EmoBank五个公开情绪/对话数据集，涵盖分类、回归、预测与编辑任务； 比较方法包括：与预训练模型及非情绪监督（对话行为、发话者等）对照；评估指标包括macro‑F1、R²、steerability、非线性差距、ID、Δ_geo、方向一致性；结果表明不同目标在不同数据集/任务上表现各异，未出现统一的“最优”目标；在大多数情况下线性探针已能捕获大部分情绪信息，非线性增益有限； 局限性包括：仅使用英文文本的编码器；未评估多模态或其他语言；Dynamic目标仅在训练时使用GRU，测试时未包含递归状态；时序漂移主要源于对话位置，未充分探究情绪本身的动态性；实验多聚焦单一随机种子，可能影响可复现性；

---

## 780. Micro-Perturb: An Automated Perturbation-Based Framework for Evaluating LLMs on Table-Text Weakness Detection

**arXiv ID:** 2612.13188 | [PDF](https://arxiv.org/pdf/2612.13188v1)

**作者:** Aadi Joshi `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Preslav Nakov `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computation and Language` `Classification` `Anomaly Detection` `Transformer` `Large Language Model` `Vision Language Model` `Text` `Multimodality`

本文提出了在科学论文中检测表格与文本弱点的任务，并构建了基于引导扰动的自动生成弱点数据集 创新点在于：①通过定性分析从同行评审数据中提炼出五类表格-文本弱点；②设计了利用大型语言模型生成、验证并生成弱点描述的引导扰动管道；③使用LLM-as-a-judge对模型检测结果进行自动评估 主要技术包括：大规模视觉语言模型（GPT‑5.4系列、Gemini 2.5 Flash、Qwen3‑VL等）、引导扰动生成、LaTeX与PDF双模输入、LLM裁判评估框架 数据集来自EMNLP 2025接受论文的LaTeX源码，经过管道生成共268条弱点实例；另外通过人类评估得到103条高质量验证子集 评估方式：模型在三种输入设置（LaTeX、图片、两者）下生成弱点描述，使用LLM裁判对1–5分打分；结果显示GPT‑5.4系列在逻辑不一致类弱点上表现最好，分数可达4.3以上；其余模型在其他弱点上得分普遍低于3，表明仍需提升；不同模型大小与推理设置对性能影响不一 局限性包括：①数据仅来自NLP领域（EMNLP 2025），可能不具备跨学科通用性；②生成与评估使用同一系列模型导致自我偏差；③仅以英文文本为主，跨语言推广尚未验证；④未对真实弱点与生成弱点的复杂度进行严格对比

---

## 781. End-to-end Optical Music Recognition on handwritten archival music: first results with Zeus and MuSViT

**arXiv ID:** 2612.12878 | [PDF](https://arxiv.org/pdf/2612.12878v1)

**作者:** Ondřej Boška `[一作]` (Charles University), Jan Hajič `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Transformer` `Supervised Fine-Tuning` `Image` `Text`

本文提出了一种结合 MuSViT ViT 编码器与 Zeus 注意力解码器的端到端光学乐谱识别模型，并在真实手写乐谱数据集 Dolores 与 OmniOMR 上取得了新的基准性能。 创新点在于：①利用在 IMSLP 近千万页乐谱上预训练得到的 MuSViT 对手写乐谱进行迁移学习；②将 MuSViT 的视觉特征映射到 Zeus 的解码器；③系统性地比较冻结、LoRA 与完整微调三种策略，并引入轻量化 MuSViT-Light 版本。 使用技术包括：MuSViT Vision Transformer、Zeus 的 LSTM+注意力解码器、Linearized MusicXML（LMX）编码、数据增强（轻量与强量）、标签平滑、LoRA 微调与全微调、BERT 风格的自监督预训练。 使用的数据集有：Dolores（1209页手写乐谱）、OmniOMR（100页手写乐谱）以及 OLiMPiC（合成打印乐谱）。 方法通过对比 Zeus 单模型、MuSViT-Light+Zeus 与 MuSViT+Zeus，在 SER 与 OMR‑NED 两个指标上评估。MuSViT+Zeus 在 OmniOMR 上 SER 下降 8.1 点（相对 34%），在 OLiMPiC 上 SER 降 9.2 点（相对 54%），并在 Dolores 上 OMR‑NED 达到 12.94%，优于 Zeus 的 15.01%。 局限性包括：模型参数量大（约 92M）导致部署成本高；在 Dolores 上效果略逊于 Zeus；实验仅覆盖三大数据集，未来需加入更多多样化手写数据；结果易被后续更大规模数据或更强模型快速超越。

---

## 782. The MIT AI Systems Dataset: Environmental, Compute, and Workload Traces

**arXiv ID:** 2612.12118 | [PDF](https://arxiv.org/pdf/2612.12118v1)

**作者:** Piotr Luszczek `[一作]`, Jeremy Kepner `[通讯]`

**关键词:** `Artificial Intelligence`

论文内容缺失，无法确定具体研究工作。 无信息。 无信息。 无信息。 无信息。 无法评估。

---

## 783. Explainable Hallucination Detection for Critical Token Identification Based on Log-probs

**arXiv ID:** 2612.12952 | [PDF](https://arxiv.org/pdf/2612.12952v1)

**作者:** Zohaib Ehtesham `[一作]` (Brunel University of London), Nikolaos Boulgouris `[通讯]` (Brunel University of London)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Anomaly Detection` `Recurrent Neural Network` `Large Language Model` `Text` `Sequential` `Benchmark`

本文构建了一个基于生成时 log‑probability 的轻量级检测器，并通过 SHAP 与 LIME 在句子级别为每个 token 生成解释，识别出导致模型产生幻觉的关键词。 创新点在于：①首次在单条生成结果上实现 token‑级别的可解释性；②利用循环网络对 log‑probability 序列进行学习，再用 SHAP 与 LIME 获得实例级的特征与位置重要性；③通过 span‑级标注验证解释的准确性，揭示幻觉类型与 span 长度的关联。 主要技术包括：教师强制下的 log‑probability 特征提取、GRU/LSTM 等 RNN 架构的二分类与多标签分类、梯度基 SHAP (GradientExplainer) 与扰动基 LIME、以及对特征重要性与 token 层面的归一化与可视化。 使用 FAVA（含 30,073 条基于 Wikipedia 的 LLM 回答）进行训练与评估，同时在公开的 FavaBench 进行跨域评测；对训练、验证、测试三集做 response‑级别拆分。 与 HALT 等基线相比，本模型在 FAVA 上二分类 AUC-ROC 达到 0.9265，宏观多标签 AUC-ROC 为 0.8952；与 HALT 的 0.613/0.61 对比提升显著；在 FavaBench 上性能下降至 AUC-ROC 0.5897，说明跨域泛化有限。 局限性包括：①解释方法仅在有标注 span 的错误类型（entity、relation、contradictory）有效，其他类型覆盖不足；②对短 span 的单词替换检测效果不佳；③跨域表现受 log‑probability 统计分布变化影响；④实验仅针对 Llama‑3.1‑8B 进行，未验证其他模型或多语言情况。

---

## 784. Vertex Participation Privacy: Edge-Decoupled Node Protection

**arXiv ID:** 2612.12964 | [PDF](https://arxiv.org/pdf/2612.12964v1)

**作者:** Nicholas D'Silva `[一作]` (University of New South Wales), Salil S. Kanhere `[通讯]` (University of New South Wales)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Graph`

本文提出了 Vertex Participation Privacy（VPP）与 Incidence‑DP 框架，既能在保持边信息的同时保护节点参与信息，又给出了相应的敏感度上界和图发布机制。 创新点在于将“incidence”（顶点与边的对应关系）作为基本保护单元，解耦节点隐私与所有关联边的保护，形成了 VPP 与 Incidence‑DP 两种新的图隐私语义，并显著提升了相较于 Node‑DP 的实用性。 技术上使用了邻域定义、敏感度分析、Levi 图测量‑投影机制、Laplace/Gaussian/Geometric 噪声注入以及组隐私组合来实现 Incidence‑DP 与 VPP。 评估使用了四个公开网络数据集：Gnutella25、Digg、Rabobank（BFS 采样子图）和 Epinions。 与 π_v、π_e、PrivDPR 等 Node‑DP 基准在相同 ε 下对比，VPP 在顶点/边计数、密度、Harmonic Diameter、度分布、k‑core 等多项指标上误差更低，实用性更优。 局限性包括：仅适用于无向图；未处理属性隐私；assortativity 的敏感度上界不够紧；未解决图记录间强相关性导致的隐私风险；以及对有向图和分布式场景的扩展尚待研究。

---

## 785. Laminar: Querying Biology at Any Scale with Tissue Embedding Fields

**arXiv ID:** 2612.12003 | [PDF](https://arxiv.org/pdf/2612.12003v1)

**作者:** Elyas Heidari `[一作]` (German Cancer Research Center), Moritz Gerstung `[通讯]` (German Cancer Research Center)

**关键词:** `Artificial Intelligence` `Representation Learning` `Transformer` `Graph Neural Network` `Contrastive Learning` `Biomedical Data` `Graph`

提出一种“组织嵌入场”表示方法，利用每个测得的转录本在单分辨率上获得单位向量嵌入，并通过求和归一化即可在任意尺度（细胞、细胞聚集、组织区段等）对区域进行编码； 创新点包括：① 通过单一的转录本嵌入场实现尺度不变的表示，避免预训练时强制指定尺度；② 设计了可线性扩展的 Laminar 编码器，结合局部 kNN 图、四叉树多尺度 Transformer 与跨尺度注意力；③ 自监督训练采用多尺度 JEPA 目标并预测局部基因丰度，强化嵌入场的细粒度信息； 技术手段：局部到全局的两阶段编码器（kNN 图 GATv2 + 逐级四叉树 Pooling‑by‑Multihead Attention 与 Neighborhood Attention）；跨尺度交叉注意力读出；多尺度预测与场合成损失；抗坍塌正则；相对丰度预测头； 预训练使用 632 个公开 iST 样本，共 22.2 B 转录本（96.8 M 细胞，13 种器官）；评估基准涵盖 59 细胞级、20 细胞级多细胞级、4 组织级等 7 个任务，涉及多种组织（肺、乳腺、脑瘤等），未包含在预训练数据中； 与 14 种基线（Nicheformer、scGPT‑spatial、TERRA、UCE、Novae、SToFM、AnyGraph、scVI、BANKSY、CellCharter、原始计数、PCA 等）在同一 probe 方案下进行冻结迁移；Laminar 在 Elo 评分与平均排名上均居首，所有 7 任务均位于前 3 名，显著优于其他方法； 局限性：仅处理二维转录本点场，长程上下文通过层级压缩，可能忽略全场依赖；输入仅为转录本位置和基因，未覆盖蛋白、形态等多模态信息；未评估任务特定微调的潜力；缺乏对扰动响应的建模和跨模态统一表示的进一步探索。

---

## 786. FedCMK: Prototype-Guided Classifier Training and Residual Correction for Label-Skewed Federated Learning in IoT

**arXiv ID:** 2612.12730 | [PDF](https://arxiv.org/pdf/2612.12730v1)

**作者:** Zhixiang Wang `[一作]`, Qian Wang `[通讯]`

**关键词:** `Machine Learning` `Federated Learning` `Classification` `Convolutional Neural Network` `Image`

提出 FedCMK，融合共享类原型与教师蒸馏的联合训练，随后在推理时添加原型残差以纠正分类错误，解决标签倾斜与部分参与的 IoT 联邦学习问题。 ①将原型几何与基于标签的蒸馏相结合，实现训练时与推理时的分离效应；②引入熵调节的原型残差和客户端私有 EMA 教师；③在实验中分别量化训练改进与推理纠正的贡献，揭示两者互补关系。 使用线性分类器与共享 backbone；原型对齐（prototype alignment）和代理分类（proxy classification）；标签掩码蒸馏（label‑masking distillation）来自全局教师与客户端 EMA 教师；熵缩放的原型残差；多源知识联合损失。 MNIST、CIFAR‑10 与 CIFAR‑100，在两种标签不平衡分配（Sharding 与 LDA）下，共 12 种实验设置。 与 FedAvg、FedProx、MOON、FedNTD、FedLMD、FedVLS、FedProto、FedHPro 等基线比较；FedCMK 在 10/12 组实验中取得最高 Last‑50 平均精度，训练前提升 0.43–1.29pp，推理时再提升 0.05–0.48pp。 仅在模拟图像分类场景验证；原型单独预测精度较低，残差增益受样本熵影响；需额外通信/存储负担；未在真实 IoT 传感任务中评估。

---

## 787. Stress-Testing Plato's Key Across Training Corpora

**arXiv ID:** 2612.12233 | [PDF](https://arxiv.org/pdf/2612.12233v1)

**作者:** Maxwell Fung `[一作]` (UC Berkeley), Arman Omidvar `[通讯]` (UC Berkeley)

**关键词:** `Artificial Intelligence` `Representation Learning` `Transformer` `Large Language Model` `Text`

研究了不同语言模型（英韩）在事实知识迁移中的可转移性，验证了“柏拉图表征假设”。 首次证明即使训练语料几乎不重叠，跨语言的语言模型仍能通过单个仿射变换实现事实状态迁移。 采用仿射映射、奇异值分解、CKA（中心化核对齐）等技术对模型内部状态进行对齐与比较。 使用HPLT 2.0 Cleaned公开语料库中的英韩单语模型、Phi‑2、GPT‑Neo‑2.7B等，并构建跨语言的事实检索数据集（1,200对事实交换）。 通过与随机打乱映射、同源自检和未修补基线的对比，发现英韩模型之间迁移精度约为35-38%，显著高于随机基线；英英模型迁移精度更高，差距约16–18个百分点。 受限于单一韩语模型、对语料重叠量评估不足以及语言结构差异可能导致的内在差距，跨语言结果的普适性仍需进一步验证。

---

## 788. CLEMENS: Controllable Learning for Multi-Degradation Image Restoration and Enhancement with Selectivity

**arXiv ID:** 2612.12441 | [PDF](https://arxiv.org/pdf/2612.12441v1)

**作者:** Qiyu Yang `[一作]` (Shanghai Jiao Tong University), Xiaoyun Yuan `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Transformer` `Diffusion model` `Auto Encoder` `Image`

提出了一种可控的全能图像恢复框架 CLEMENS，能够在多重退化的真实图像中实现选择性去除和可调强度的降噪、去雾等恢复。 创新点：①将退化图像先拆分为粗糙的干净重建与残留退化模式；②利用预训练的一步扩散模型和文本提示实现基于参考的重组；③通过多模式训练和分类器无指导（CFG）实现退化选择与连续强度控制；④采用门控 VAE Skip + NAF 结构保留空间细节，提升恢复质量。 技术：decompose–recompose 设计；预训练的 Stable Diffusion 一步扩散模型；多模式（正负）训练；classifier‑free guidance；门控 VAE Skip + NAF 细节恢复；文本提示与自回归注意力。 数据集：WeatherBench、CDD‑11、CCDD‑11、AIO3、AIO5。 与现有 AIOIR 方法（DACG、PromptIR、OneRestore 等）在 WeatherBench 上 PSNR/SSIM 取得最高；在 CDD‑11 上在 7 种指标（PSNR/SSIM/LPIPS/DISTS/CLIP‑IQA/MUSIQ/MANIQA）中均居首；在 AIO3/AIO5 上保持了优秀的感知质量；实验还展示了雪/雾的选择性去除与连续强度控制能力。 局限：需要预训练扩散模型与冻结的分离器，模型规模和推理时间相对较大；对未见退化类型的泛化能力未全面评估；强度控制参数 β 的选择对结果影响显著，用户需具备一定经验。

---

## 789. Communication over Classical-Quantum Channels under Mean and Variance Cost Constraints

**arXiv ID:** 2612.12406 | [PDF](https://arxiv.org/pdf/2612.12406v1)

**作者:** Adeel Mahmood `[一作]`, Mark M. Wilde `[通讯]`

**关键词:** `Information Theory`

本文针对平均成本约束下的经典‑量子信道，提出了一套完整的有限区块长度编码定理，并给出了容量的二阶渐近展开。 创新点：
• 将成本约束与二阶容量分析结合，得到包含成本的二阶项；
• 通过两类编码（头部标签+载荷）构造可达性证明；
• 发展了适用于量子信道与成本约束的通用元逆推论；
• 对容量函数的单调性、可微性等性质进行严格阐述，保证最优输入分布唯一性。 使用技术：
• 信息谱方法与元逆推论；
• 经典‑量子假设检验（$D_h,D_s$）与量子相对熵；
• Berry–Esseen 定理与中心极限定理；
• 类型方法、类型类编码与类型约束；
• 线性规划/凸优化求解容量与方差；
• 量子信息熵、互信息与方差的计算。 本研究为理论性工作，无需使用实际数据集，所有结论均为数学证明。 与传统第一阶容量上界相比，本文在有限区块长度下给出了更精确的误差与速率估计。通过数值例子（如三相位抖动信道）验证，二阶逼近与预期一致，误差随区块长度的衰减速度得到明确估计。 局限性：
• 需要成本函数和容量函数满足可微性、单调性，并且最优输入分布唯一；
• 仅适用于有限输入字母集的经典‑量子信道；
• 仅考虑平均成本约束，无法直接推广到峰值或更复杂的约束；
• 对非光滑或高维系统的收敛速度分析不够充分；
• 对于极端退化或特殊结构的信道，方法可能失效。

---

## 790. How much room for a product? A slot census of English microdramas

**arXiv ID:** 2612.12923 | [PDF](https://arxiv.org/pdf/2612.12923v1)

**作者:** Ashu Pandey `[一作]` `[通讯]` (Autoclause Inc), Ashu Pandey (Autoclause Inc)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Image`

本研究对英文微剧短视频中可插入产品的时间进行定量测量，并验证了基于廉价视觉模型的检测效果； ①首次给出微剧可插入时长的基准估计（约2秒/分钟）；②揭示了视觉模型在检测可插入槽位时的高召回但低精确度，尤其误标手部和座位；③提出模型校正失败的原因，强调需要更多正样本；④通过插入测试验证单次无人工干预下可实现60%合格编辑。 使用Google Gemini系列（gemini-3.1-flash-lite 与 gemini-3.8-flash）进行自动槽位检测；基于PySceneDetect进行剪辑检测；采用图像编辑与视频生成工具（Google Flow, Veo 3.1 Lite）进行插入实验；统计分析使用Bootstrap置信区间与Kappa一致性。 收集了来自10个微剧App官方YouTube频道的105段英语音频视频（共42.9小时），检测到67,277个剪辑，随机抽样2,996个剪辑用于模型测量，另外296个剪辑手工标注做基准。 与模型检测结果相比，人工标注得到的可插入秒/分钟为2.0（95%置信区间0.6–3.7），模型报告4.6（band excluded）或10.9（band ignored），即模型数值约为人工的2–4倍。插入测试中，基于模型提议槽位的50个单帧编辑中有30个（60%）通过全部五项评分。 限制包括：仅有两名标注者且正样本极少（9个可插槽）；模型误差与槽位类型相关，校正方法不适用；关键帧三张可能漏掉运动与遮挡；只测试了静帧编辑，未涉及完整视频插入；数据来自公开YouTube渠道，可能不完全代表原始剧集；模型与工具基于2026年11月的版本，随技术更新可能变化。

---

## 791. Fast and Intersection-free Simulation by Minimal-Coordinate Preconditioning for Articulated Manipulation

**arXiv ID:** 2612.12431 | [PDF](https://arxiv.org/pdf/2612.12431v1)

**作者:** Chun Yuan `[一作]` (University of Utah), Yin Yang `[通讯]` (University of Utah)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Computational Efficiency` `Ordinary Differential Equation` `Physics Related`

提出一种利用Affine Body Dynamics（ABD）并结合IPC的交叉碰撞检测，在接触丰富的机械臂操作中实现无穿透、实时且可批处理的物理仿真； 1) 通过正交分解把ABD的刚性约束拆分为伸展和刚性子空间，构造最小坐标预条件器，只需对 6+n_j 维子系统做 Cholesky 分解；2) 对摩擦势做一次二次上界逼近，消除 Newton 循环中的摩擦 Hessian 更新； Affine Body Dynamics、Incremental Potential Contact、正交投影与最小坐标预条件、摩擦二次逼近、共轭梯度迭代、GPU/CPU 并行批处理； 使用的主要数据集为：四铰盒子、斜面盒子、手写笔收纳柜、三盘堆叠等实验场景； 与 MuJoCo、Drake、MJWarp、Genesis/StiffGIPC 等现有仿真器对比；在无穿透的同时，GPU 版实现 1.46M 环境步/秒（256 env），CPU 版 572k 环境步/秒（24 进程）；摩擦模型在粘滞区将 Newton 步骤从 16–60 降至 3–4； 局限性：摩擦逼近仅一阶时步；真实-to-模拟评估仅限轨迹重放，缺乏闭环控制和长时序任务的验证；未来需进一步评估更广泛的机器人交互和批量学习场景。

---

## 792. Testing What Agents Do: An Open Checklist of 110 Test Designs and an Offline, Deterministic Runner for Tool-Using LLM Agents

**arXiv ID:** 2612.11767 | [PDF](https://arxiv.org/pdf/2612.11767v1)

**作者:** Srinivas Padmanabhuni `[一作]` `[通讯]` (AiEnsured), Srinivas Padmanabhuni (AiEnsured)

**关键词:** `Software Engineering` `Safty and Privacy` `Agentic AI` `Large Language Model` `Text`

提出并实现了面向工具使用代理的 Agentic AI Test Checklist，包含 110 条测试设计并配套 130 条规则检查器 agentest。 创新点在于：①提供了覆盖正确性、安全、隐私与负责任行为四大支柱的系统化测试清单；②将测试规则统一为无代理、无网络、无 LLM 判断的通用规则；③构建了基于标签锁定的验证协议，保证测试结果的可复现性与客观性。 主要技术包括：OpenTelemetry GenAI 追踪解析、AgentCard 与 MCP 工具注解集成、Python 实现的无依赖规则引擎、JSON/OTLP 兼容的输入格式及 CI 自动化集成。 使用了 404 条合成输入、440 条带标签的合成追踪（每条 220 成功/失败）以及 92 条金标准案例；还提供了 132 个参考代理的运行记录作为基准。 通过在 113 个捆绑代理上多次运行 130 条检查，获得了字节级一致的报告；在网络隔离环境下也能正常执行；任何检查失败都会导致非零退出，可直接用于 CI 阶段。 局限性包括：文本匹配可能因同义表达或多语言导致误报；数据均为合成，缺乏真实世界多样性；规则覆盖并不等同于完全符合外部标准；评估的确定性仅在单一机器和受控环境下得到验证。

---

## 793. Rewiring Brain-to-Vision Mapping: Hierarchical Embedding Alignment for Brain Decoding

**arXiv ID:** 2612.12339 | [PDF](https://arxiv.org/pdf/2612.12339v1)

**作者:** Xiang Gao `[一作]` (Griffith University), Alan Wee-Chung Liew `[通讯]` (Griffith University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Graph Neural Network` `Contrastive Learning` `Biomedical Data` `Time Series` `Multimodality`

提出了层级EEG‑视觉嵌入对齐的脑解码框架，结合ERP指导的时序加权和双图卷积时空编码； 创新点在于将视觉处理的层级结构与ERP时序窗口嵌入EEG解码，使用双图网络同时建模空间拓扑与时间连续性，并在多层级对齐； 采用OpenCLIP RN50提取多层视觉特征，基于Chebyshev图卷积的空间图（sCNet）和时间图（tCNet），Gaussian ERP时序注意力，配合对比学习损失； 使用公开的THINGS‑EEG（10名受试者、17通道EEG）和THINGS‑MEG（MEG）两个数据集进行评估； 与八种最新基线相比，intra‑subject零样本设置下Top‑1 56.7%、Top‑5 85.0%；inter‑subject设置下Top‑1 13.5%、Top‑5 33.7%，在多项指标上均显著优于现有方法； 仍存在跨受试者泛化受限、MEG subject‑independent 任务性能较低、仅使用17个视觉相关通道、对EEG噪声敏感等局限。

---

## 794. MLP-Bench: Towards End-to-End Formal Research Assistance in Machine Learning Theory

**arXiv ID:** 2612.11740 | [PDF](https://arxiv.org/pdf/2612.11740v1)

**作者:** Yaowenqi Liu `[一作]` (University of Illinois Urbana-Champaign), Tong Zhang `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Machine Learning` `Large Language Model` `Chain-of-Thought` `Agentic AI` `Text` `Benchmark`

本文构建了MLP-Bench，一套基于Lean的前向构造与后向验证相结合的机器学习理论推理基准，涵盖自动形式化、定理证明与证明验证三大任务。 创新点在于提出前向–后向框架，首次在研究级ML理论中整合自动形式化、完整定理证明和错误定位验证，并提供360道覆盖16个主题的官方测试集。 使用的技术包括Lean 4形式化环境、ChatGPT/GPT系列、Claude系列LLM、CoT与自代理式推理、Lean-checked 反例生成与证明验证、以及BEq等语义相等性评估。 使用的数据集来自JMLR论文、教材、研究讲义以及公开的ICLR提交与评审稿，经过PDF转Markdown、GPT抽取上下文后形成的120条定理（每条产生自动形式化与定理证明任务）以及120条证明验证任务，总计360道问题。 实验对比11个模型（含闭源与开源、专用证明器）在自动形式化（最高27.5% BEq）、定理证明（代理式最高68.3%，专用证明器0%）和证明验证（FL Refute下F1最高达61.7%）上的表现，显示自动形式化与证明构造仍远低于验证阶段。 主要局限在于LLM难以恢复隐式假设导致自动形式化准确率低，长链证明的构造难度高，专用证明器对ML理论泛化不足，以及模型在理论理解与错误定位上仍依赖反复Lean反馈而非直接推理。

---

## 795. Access-optimal Functional-repair Regenerating Codes

**arXiv ID:** 2612.12948 | [PDF](https://arxiv.org/pdf/2612.12948v1)

**作者:** Minhan Gao `[一作]` (Shenzhen University of Advanced Technology), Kenneth W. Shum `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Information Theory`

构造了一类在单节点失败时实现访问最优的功能修复再生成码。 通过引入递推的助力节点选择规则和基于连通性与秩条件的线性表示，首次在任意参数下实现了切割集上限。 使用信号流图、Gammoid 结构、线性代数与 Lean4 形式化证明。 无需实验数据集，所有结果均为理论证明。 相较于已有工作，该构造在所有角点达到切割集下限，并将所需有限域大小从 Θ(n^{B-1}) 降低到 Θ(n^{k-1})，实现更小字段与有限内存。 仅适用于单节点失败且 β=1，且参数需满足 d-k+1≤α≤d；对多节点失败或更一般参数仍需研究。

---

## 796. Governed Autonomous Nanoindentation on a Commercial Instrument with Large Language Model Agents

**arXiv ID:** 2612.11787 | [PDF](https://arxiv.org/pdf/2612.11787v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics`

---

## 797. Why Edits Erase Untouched Facts: Capacity Separation in Delta-Rule Memory

**arXiv ID:** 2612.13272 | [PDF](https://arxiv.org/pdf/2612.13272v1)

**作者:** Zhecheng Hu `[一作]` (Fudan University), Wei Wang `[通讯]` (Fudan University)

**关键词:** `Machine Learning` `Transformer` `Text`

研究了线性快权记忆（Delta规则）在反复编辑过程中容量与擦除的理论极限，并通过Exact-Diff差分写法提出可实现更高容量的记忆更新方式。 创新点在于：①证明耦合的Delta写入/擦除门导致容量上限为O(d_k)；②提出Exact-Diff写法在保持旧值的前提下实现容量扩展至矩阵面积d_k·d_v；③在多种门控变体、预训练模型与真实编辑日志上进行系统实验，展示写接口决定编辑容量。 技术方法包括：线性注意力框架、DeltaNet、Gated-DeltaNet、Exact-Diff、Kaczmarz收敛理论、反分布分析、容量上界证明；实验对比采用两世界检索、联合召回、最新值准确率；在预训练模型中进行写门干预和投影残差恢复。 数据集：spherical 随机 key‑value 绑定；MultiWOZ 2.4 对话流（使用 Qwen3-Embedding-0.6B 进行编码）；预训练 1.3B Gated-DeltaNet；Wiki Infobox 编辑历史日志（使用 Qwen3-Embedding-0.6B）。 评估方式：两世界检索、联合召回 (Joint80)、最新值准确率；结果显示 Exact-Diff 在所有负载下保持约 90–95% 未编辑事实召回，DeltaNet 等在多轮编辑后接近 0%；在 Wiki 重放中 Exact-ID、INT4 CosMerge 的召回率显著高于 Delta 与 Exact-Diff。 局限性：实验仅在固定 8 KiB/64 维度的 toy scaffold 上进行，未在完整生产模型中验证；门控解耦的容量理论尚未闭合；Exact-Diff 需要外部旧值，实际使用受限；关键漂移会导致残差累积；整体方法在自然长序列或更大模型上的泛化仍需进一步研究。

---

## 798. LLM Capability Is Not a Scalar: Measuring the Shape of Reasoning-Model Behavior with Path Consistency and Sampling Fingerprints

**arXiv ID:** 2612.12138 | [PDF](https://arxiv.org/pdf/2612.12138v1)

**作者:** Akash Bonagiri `[一作]` (University of California), Houman Homayoun `[通讯]` (University of California)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

提出两种新度量——推理路径一致性（RPC）和参数化采样指纹（PSF），用来捕捉模型在相同任务上多次推理时的行为形状； 创新点在于把模型性能从单一 Pass@1 数值扩展为多维行为形状，显示即使 Pass@1 相近，模型在推理一致性和采样效率上仍可大相径庭； 采用三轴 RPC（词汇、结构、语义）衡量四次推理路径的相似度；利用三参数指数衰减曲线拟合 Pass@k（k=1…4）得到 α、β、γ，构成 PSF； 使用自制的 Reasoning Fingerprints 数据集：16 模型、4 任务（AGIEval LSAT‑AR、AIME 2025、GPQA Diamond、MMMU）、共 14,536 次推理； 在 16 模型、4 任务上进行匹配 Pass@1 的对比，发现 RPC-sem 区距可达 0.17，PSF 的 Pass@4 区距可达 10%，表明两种度量捕捉到的行为差异显著； 局限包括：RPC 依赖模型返回的推理文本，跨模型/供应商可比性有限；人类验证样本仅 50 对，规模与可靠性不足；仅用 4 次推理，可能不够稳定；方法对参数选择敏感；

---

## 799. Hypercomplex Operational Latent Spaces

**arXiv ID:** 2612.12214 | [PDF](https://arxiv.org/pdf/2612.12214v1)

**作者:** Scott H. Hawley `[一作]` (Hudson Bay Capital Management), Danilo Comminiello `[通讯]` (Sapienza University of Rome)

**关键词:** `Machine Learning` `Retrieval` `Representation Learning` `Contrastive Learning` `Image` `Graph`

提出一种在操作空间学习可迭代变换的框架 HOpLaS，并在单步监督下学习与变换相匹配的超复数 (PH) 乘法操作。 创新点在于将超复数乘法参数化与操作空间几何一起学习，使变换输出能可靠地作为下一个步骤的输入，解决单步准确但多步误差累积的问题。 使用的技术包括：超复数（PH）乘法权重参数化（Kronecker 乘积），可学习的 lift 与解码器，指数映射 FiLMR、四元数、双四元数与稠密矩阵对比；正则化采用 SIGReg 与 InfoNCE；在知识图谱中使用对角化、旋转、稠密矩阵等不同参数化。 使用的数据集包括：MNIST 与 Fashion‑MNIST 的图像表示、W18RR 与 FB15k 的知识图谱、synthetic 位置/类顺序、以及基于亲属关系的 genealogy 图谱。 与传统密集矩阵、四元数、双四元数及指数映射 FiLMR 进行比较。结果显示：PH‑8 在 MNIST 的多步变换中保持约 90% 的分类准确率并覆盖全部 10 个类别；在知识图谱的多步检索（如 WN18RR 的超语义层级）中，PH 在更长的时间步上取得最佳召回率；旋转参数化在两步检索中表现最优，但在单步性能与 PH 差距不大。 限制包括：PH 参数 n 的选择需经验性调节，模型在极长的迭代步骤下仍可能出现误差积累；对大规模知识图谱的稀疏关系时，PH 的可学习性与泛化仍需进一步验证；实验集中在单步监督，未探讨如何在无监督或多步监督场景下直接训练。

---

## 800. Bridging the Near-Field Blind Spot: Phase-Selective Geometric Guidance for Dexterous VLAs

**arXiv ID:** 2612.12606 | [PDF](https://arxiv.org/pdf/2612.12606v1)

**作者:** Bihui Yin `[一作]` (Tsinghua University), Yilin Mo `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Vision-Language-Action Model` `Convolutional Neural Network` `Supervised Fine-Tuning` `Image` `Multimodality`

提出了一种腕部直接 TOF 传感器与自遮挡感知的几何效用门控相结合的视觉语言动作框架，用阶段选择的深度融合与未来深度监督提升了抓取和放置的精度。 创新点包括：①通过自遮挡感知的几何效用门控实现对腕部 dToF 信息的阶段选择融合；②采用门控的未来深度监督对动作特征进行几何约束；③在保持预训练 VLA 接口不变的前提下，将低分辨率 dToF 直接注入动作专家。 使用技术包括：预训练的 π_0.5 VLA、CNN 编码器与解码器、跨注意力残差、两层 MLP 门控网络、带 FiLM 的 U-Net 自遮挡感知、未来深度预测生成器、Huber 损失以及阶段选择的权重策略。 实验数据主要来自 300 条演示用于微调，以及真实环境下每个策略 20 次三块堆叠实验；门控预训练使用少量带自遮挡标注的帧。 与 RGB‑only、无门控 dToF 融合、统一未来监督等四种变体对比，三块堆叠任务中成功率从 25% 提升至 80%，60 秒内完成率从 5% 提升至 60%，平均完成时间显著下降。 局限性包括：低分辨率 dToF 可能错失细节，无法有效处理反光或透明表面；仅提供几何信息，缺乏触觉或力反馈；门控学习依赖离线预训练，在极端场景下可能失效。

---

## 801. Graph-Aware Subspace Clustering for Near-Infrared Spectrometer Analysis

**arXiv ID:** 2612.12687 | [PDF](https://arxiv.org/pdf/2612.12687v1)

**作者:** David Biun `[一作]` (Portland State University), John Lipor `[通讯]` (Portland State University)

**关键词:** `Machine Learning` `Segmentation` `Image` `Agriculture Related` `Benchmark`

提出Graph K-Subspaces (GKSS)，通过仅基于已观测像素构建空间图并加入图正则化的子空间聚类，实现对近红外光谱图像的无监督地表单位划分。 创新点在于将空间图正则化直接嵌入K-Subspaces框架，且提供无标签的参数选择规则，使得方法在含缺口、缝隙及噪声的行星光谱数据上保持鲁棒性。 采用K-Subspaces的迭代子空间更新与像素分配步骤，并加入邻域加权残差；对比基线包括K-means、稀疏PCA+K-means、EGFSC等。 使用AVIRIS Indian Pines和Salinas的标准标注场景进行基准评估，并在Dawn VIR LAMO 2 km分辨率的Ceres Occator地区进行实际应用。 在无标签设置下，GKSS在Indian Pines达到0.49、Salinas 0.62的平衡准确率，且对图权重变化不敏感；在模拟VIR降级（缺口、缝隙、噪声）下，GKSS的准确率最多仅损失5.2点，而竞争者如EGFSC可达13.8点；在Ceres实际数据中，GKSS能生成与地质相符且不随观测缝隙变化的稳定聚类，并在出现Occator标注时将Cerealia Facula单独划分。 对子空间维度d的敏感性较高；无标签时对图大小的影响有限，可能将相邻地质单元合并；缺乏自动化选择K的方案；完全缺失区域仍需改进；基准仅为陆地场景，未覆盖全部行星矿物多样性。

---

## 802. When Early Gains Mislead: Distributional Warmup, Checkpoints, and the Risk of Choosing a Training Regime

**arXiv ID:** 2612.12855 | [PDF](https://arxiv.org/pdf/2612.12855v1)

**作者:** Aleksandr M. Shtraukh-Adamsky `[一作]`, Irina G. Voloshina `[通讯]`

**关键词:** `Machine Learning` `Optimization` `Tabular`

本文研究了在训练早期为网络参数分配随机学习率（分布式预热）对表格回归模型训练速度和最终性能的影响； 创新点在于提出了时间有限的分布式预热策略，并通过与线性预热以及均值预热的对比，探讨了不同参数学习率分布对早期收敛和最终模型选择的作用； 使用的技术包括 RAdam 与 Adam 优化器、Gamma 分布采样学习率、线性预热、均值预热、模型检查点选取（早期、最终、验证选取）、风险评估和多层次置信区间统计； 实验数据集为 75 张表格回归任务，涵盖普通表格、字符串特征表（STRABLE）以及化学、药物学、材料科学等领域的域特定表格； 比较方法：对每个任务、架构和种子进行配对实验，评估早期（前10/15 epoch）和最终（第60 epoch）RMSE；通过均值差异、置信区间、胜率、p95 退化等指标，结果显示 RAdam 方案在熟悉任务上早期优势显著，但在最终模型或新任务上未能显著优于均值预热； 局限性包括仅限于表格回归、两种小型全连接网络、RAdam/Adam 两种优化器、训练至 60 轮；未验证在更大模型或不同任务类型上的效果；短期探测规则的风险识别能力有限；

---

## 803. ReHedge: Replay-Enhanced Hedge for Active Learning Under Audited Annotation Budgets on Imbalanced Drifting Streams

**arXiv ID:** 2612.13138 | [PDF](https://arxiv.org/pdf/2612.13138v1)

**作者:** Haopeng Duan `[一作]` (National University of Defense Technology), Hongbin Huang `[通讯]` (National University of Defense Technology)

**关键词:** `Machine Learning` `Time Series` `Tabular` `Sequential` `Finance Related`

提出了一种在线主动学习框架ReHedge，专为不平衡、漂移的数据流设计，能够在有限标注预算内自适应采样与模型更新并严格控制实际标注数； 创新点在于将多深度Hedge聚合、带类平衡的SMOTE重放、逆倾向加权的采样策略以及令终端标注数与目标相差不超过1的token门控结算整合为一个严格的预序循环，实现了预算准确性与模型性能的双重提升； 核心技术包括：多深度Hedge在线学习、类平衡SMOTE重放、逆倾向权重（IPW）采样与类平衡风险评估、token门控预算结算、以及基于累积类别估计的prior-safe候选生成； 在14条时间序列（6条合成：Agrawal、Sine、RandomTree；8条真实：UCI、信用风险、气象、垃圾邮件、钓鱼、能源、LUData等）上进行了实验； 与六个基线（OALE、CogDQS、BOS、MTSGABL、DBAL、DSAAI）对比，在10%和20%标注预算下，ReHedge在平均Macro‑F1和AUC上均领先，尤其在AUC上显著（p≤0.0013），并在预算审核后仍保持优势，表明性能提升非仅靠预算失配； 局限包括：只针对二分类流、需已知流长度才能保证1标签误差、IPW估计在突发漂移时可能滞后、极端不平衡时采样趋于内容无关、模型推理与重放耗时较大。

---

## 804. Observation-Guided Test-Time Refinement in Singularity Space

**arXiv ID:** 2612.12979 | [PDF](https://arxiv.org/pdf/2612.12979v1)

**作者:** Eli Bar-Yosef `[一作]` (Tel Aviv University), Amir Averbuch `[通讯]` (Tel Aviv University)

**关键词:** `Machine Learning` `Physics Related` `Ordinary Differential Equation` `Time Series`

针对基于Singularity Space的粘性 Burgers 波的逆重建问题，提出一种基于观测引导的测试时细化（TTR）算法，在不改动基模型的前提下对预测的奇点集合进行局部变换，从而提升重建精度。 创新点在于：①将可解释的奇点表示与可解析解码器相结合，实现在推理阶段对结构化预测的直接修改；②通过对训练数据进行 SVD 发现低维细化子空间，并结合可识别性分析指导搜索；③采用自适应粗细搜索实现高效的多阶段细化。 采用的技术包括：奇点集合的 meromorphic 极点-残差表示、SVD 低维子空间提取、可解析解码器、观测引导的损失函数、粗细多阶段搜索算法，以及可识别性（loss landscape）分析。 使用合成的粘性 Burgers 波数据集，观测点数 M 取 {8,16,32,64,128}，并在测试时加入 5% 与 10% 的 Gaussian 噪声，用以评估对 OOD 观测的鲁棒性。 与 Fourier Neural Operator (FNO) 与 Adaptive Antoulas-Anderson (AAA) 两个基线在 L1/L2/L∞、TV Ratio 等指标上对比，细化后 L2 错误在 64 点 10% 噪声下从 0.5823 降至 0.0668（约 8.7 倍提升），在 8 点零射频情况下从 0.0850 降至 0.0415（约 2 倍提升）。 局限性包括：细化效果高度依赖观测的稀疏度与噪声水平；在极低观测点（如 M=8）时可识别性弱，导致部分样本出现过度修正；缺乏理论稳定性分析与自适应触发机制。

---

## 805. Journey Dataset: Connecting Scenes and Motion Along a 400km Walk

**arXiv ID:** 2612.12714 | [PDF](https://arxiv.org/pdf/2612.12714v1)

**作者:** Nedko Savov `[一作]` (INSAIT, Sofia University 'St. Kliment Ohridski'), Luc Van Gool `[通讯]` (INSAIT, Sofia University 'St. Kliment Ohridski')

**关键词:** `Computer Vision and Pattern Recognition` `Simultaneous Localization and Mapping` `World Model` `Image` `Video` `Time Series`

本文构建了名为Journey的大规模步行数据集，记录了103小时第一人称视频、37,000张360°全景图、430公里GPS轨迹及IMU数据，并实现了时空同步与定位不确定性标注； 创新点在于：①首次将大规模步行视频与同步360°全景相结合；②提供精确GPS不确定性与多维场景标签；③设计低成本轻量级收集装置与七步处理管线，实现高精度时空对齐与深度估计； 使用技术包括：轻量化背包式摄像机架（Insta360 X4、DJI Action、GoPro）、GNSS+PPP轨迹、1kHz IMU、时间同步与姿态校准、OKVIS2-X VIO、Dense RoMa v2、MAGSAC、Depth Anything 3、EgoBlur、MobileSAM、Gyroflow、RTKLIB等； 使用的数据集为自研Journey，包含多种城市、乡村、海滩、森林等场景，覆盖多路径类型与地面材质； 方法对比表现：在世界模型任务中，Journey训练后可将mPSNR提升至14.9 dB、转动误差下降40%；SLAM基准显示不同方法在沙滩、森林、城市的ATE和RPE差异明显，ORB‑SLAM3在沙滩误差高达>15 m；跨视角定位任务中，零射模型在非道路区域误差可达20–30 m，Journey微调后误差显著下降至10–15 m； 局限性包括：数据仅来自单个地区、单个季节且为白天拍摄；仅一条长路径，缺乏多样化的走行模式与夜间/恶劣天气条件；未来需扩展多路线、多时段与多设备的采集以提升泛化性。

---

## 806. Are Correct Causal Answers Decodable Even When Model Behavior Is Weak?

**arXiv ID:** 2612.13667 | [PDF](https://arxiv.org/pdf/2612.13667v1)

**作者:** Mina Mikhael `[一作]` `[通讯]` (University of Tübingen), Mina Mikhael (University of Tübingen)

**关键词:** `Machine Learning` `Representation Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

对Llama和Qwen两个指令微调模型进行实验，探究在回答因果问题时，即使模型输出错误，其隐藏状态是否仍能线性解码出正确答案。 首次揭示模型行为与内部表示之间的脱节：隐藏层的表示可以准确预测因果答案，而模型的Yes/No输出往往处于随机水平，说明内部蕴含了未被利用的信息。 使用标准化处理后的全隐藏层向量与L2正则化的逻辑回归做线性探测器；对比TF‑IDF文本基线，并用Bootstrap置信区间评估性能。 基于官方的Corr2Cause基准数据集，对4,000条训练样本、899条验证样本和968条测试样本进行实验，涵盖五种因果关系。 在模型的前提末、假设末及提示末三种位置分别训练线性探测器，并与模型自身的输出及文本基线进行比较；假设末探测器在Llama上达91.2%平衡准确率、Qwen上达88.3%，显著优于模型行为（Llama 50.0%，Qwen 53%）和TF‑IDF基线（约74.9%）。 实验仅局限于最终层的线性探测，未进行干预或更深层次的分析；只考察了两种模型和单一基准；无法确认隐藏表示是否真正体现因果结构，也未验证其在其他模型或任务中的普适性。

---

## 807. Nullspan: Single-Pass Grounded Extraction, Calibrated Abstention, and Tree-Isolated 8K Typed Decisions with Zero Output Tokens

**arXiv ID:** 2612.12539 | [PDF](https://arxiv.org/pdf/2612.12539v1)

**作者:** Hemanth HM `[一作]` `[通讯]`, Hemanth HM

**关键词:** `Artificial Intelligence` `Classification` `Transformer` `Large Language Model` `Text` `Tabular`

开发了一种单前向、无生成输出的双引擎框架 Nullspan，能在源文本中精准定位多跨度字段、给出可校准的拒绝概率、执行多任务 BIO 标签、操作路由和量化预测，并通过树隔离并行选项掩码实现多问题多选项的无顺序偏差评估。 创新点包括：双路径无破坏性抽取与温度标定的 p_null 拒绝；零生成 JSON 的单前向执行；树隔离并行选项掩码保证位置无偏；动态 Int8 ONNX 导出实现毫秒级浏览器部署；公开透明的 NullspanBench 评测框架。 使用技术涵盖 Transformer 大模型（如 E5、DeBERTa）、零初始化自注意力桥接层、双路径 p_null 估计、BIO 序列标注、长上下文双向注意力、ROPE 位置编码、4D 注意力掩码、温度缩放、动态 Int8 量化、ONNX、WebAssembly、Tree‑Isolated Parallel‑Option Masking、离散符号校验等。 数据集包括：8,290 条结构化训练样本（事故后评、财务发票、对比表格、预测表等）；720 条校准例子；NullspanBench v3.3（15 系统、P=164+S=336）；外部零污染基准：Stanford QA（11873/9198）、Invoice/Decision benchmark（400 案例/2000 决策）、Benchmark Heaven（231 条）。 与 15 种系统（传统生成 JSON、线性解码、云 API 等）对比，Nullspan 在封闭池达 94.5% Intelligence，p₅₀ 0.248 ms，$0.0003/1k；相比云 API 提升 7,300×速度、降低 8,500×成本；在公开基准上实现 Stanford QA 87.09% EM/90% F1、Invoice 决策 79% 准确、Benchmark Heaven 100% schema‑validity，校准优秀（ECE 0.0414、AUROC 0.9761）。 局限性：512‑token 窗口限制可能导致长文档跨度检索遗漏；单前向无链路推理在多跳推理任务表现低（31%–35%）；331 MiB Int8 ONNX 对移动浏览器下载负担大；多标签标注受标注不一致影响；对多步推理任务不擅长。

---

## 808. Compressing the Compression: Byte-Compressible Feature Grids for Neural Texture Compression

**arXiv ID:** 2612.12666 | [PDF](https://arxiv.org/pdf/2612.12666v1)

**作者:** Dongwei Ye `[一作]` (Nanjing University), Jie Guo `[通讯]` (Nanjing University)

**关键词:** `Graphics` `Compression` `Image`

提出一种基于多分辨率特征网格和加权 TV 正则化的神经纹理压缩方法，并通过元数据指导的 BC7 编码降低了磁盘存储和流式解码成本。 创新点在于引入更细粒度的特征网格层次结构和参考引导的加权 TV 正则化提升特征网格可压缩性，同时结合 BC7 结构预编码实现高效流式生成。 使用技术包括神经网络 MLP 解码器、多分辨率特征网格、加权总变差正则化、Oodle Kraken 无损压缩、BC7 结构记录和任务重排序等。 实验数据集为生产游戏项目的 PBR 纹理集和 ambientCG 纹理集，总计超过 30 个纹理集。 与 Oodle Texture+Kraken、NV–NTC、NTBC、NBC、NGTC、Image‑GS 等基线在 PSNR、MS‑SSIM 上进行比较，实验显示在大多数比特率区间内优于 NV–NTC，并在更高质量下仍低于 Oodle Texture，且 BC7 编码速度提升 38–55 倍。 局限性在于低比特率下难以保留高频细节，过大 TV 正则化会导致细节模糊；元数据存储和额外 BC7 编码步骤仍存在额外开销。

---

## 809. UPPIT: Unlinkable Single Sign-On with Pairwise Pseudonyms and Threshold Support

**arXiv ID:** 2612.13248 | [PDF](https://arxiv.org/pdf/2612.13248v1)

**作者:** Kevin Röbert `[一作]` (University of Hamburg), Mathias Fischer `[通讯]` (University of Hamburg)

**关键词:** `Cryptography and Security` `Safty and Privacy`

提出了 UPPIT，一种支持阈值、账户删除和密钥迁移的可匿名单点登录（SSO）协议，实现了在单个服务商内多账户的可 unlinkability。 创新点包括：① 层级化的配对伪匿名标识（PPI）实现阈值控制；② 通过 IdP 的隐藏计数器实现用户在同一 RP 上可创建有限数量的 unlinkable 账户；③ 支持安全的账户删除与密钥迁移；④ 可选的部分盲签名扩展实现完全匿名的账户创建。 使用技术：基于离散对数的 Diffie‑Hellman 伪匿名标识；零知识证明（ZKP）验证伪匿名与会话绑定；部分盲签名（用于匿名注册）；椭圆曲线 NID secp384r1 + SHA3‑256；实现采用 Rust 与 Node.js；形式化安全证明使用 EasyCrypt 与 Tamarin。 未使用传统数据集，而是在本地硬件（Apple M4 Pro + 48 GB RAM）上进行 10⁵ 次循环实验，测量每个协议阶段的平均执行时间与标准差。 对比方法：与 OIDC、PPOIDC、UPPRESSO、AIF‑ZKP、OPPID、EL PASSO、BISON 等现有方案在三种角色（RP、User、IdP）的平均时延和 round‑trip 次数进行比较。UPPIT 在 User 与 IdP 侧保持低延迟（约 0.65 ms 与 2.25 ms），且只需 3 个 RTT（相比 OIDC 的 5 RTT），总体性能与竞争对手相当或更优。 局限性：IdP 仍会知晓阈值、上下文以及同一隐藏 RP 的账户计数；无法实现完全不被观测的 RP 识别；不抵御 IdP 与 RP 合谋、元数据泄露或重放攻击；未针对大规模并发或恶意攻击的可扩展性做深入分析。

---

## 810. DuoWAM: Dual-Level Predictive Representation Learning for Robot Manipulation

**arXiv ID:** 2612.12636 | [PDF](https://arxiv.org/pdf/2612.12636v1)

**作者:** Zihang Wang `[一作]` (Tsinghua University), Shuo Feng `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Representation Learning` `Robotic Intelligence` `Transformer` `Contrastive Learning` `World Model` `Image` `Video` `Sequential`

提出 DuoWAM，双层预测表示学习框架，用于提升机器人操纵任务的视觉表示与控制能力。 ①通过密集的时空潜在动态编码来塑造表示，使其能够捕捉局部场景变化；②利用基于当前状态与未来演示动作的行为关系对齐表示空间，从而提升跨样本的语义一致性。 基于 V-JEPA Policy 的冻结视觉编码器、Transformer 后验网络、潜在动态条件化预测器、行为关系对齐损失、ViewCut 随机视图裁剪、对比学习等技术。 LIBERO-Plus（2,000 条演示）和 RoboCasa-GR1（24 个桌面操纵任务）。 在 LIBERO-Plus 上与 V-JEPA Policy 及多种基线对比，整体成功率达 85.2%，比同配置基线高 5.3pp，且在所有七类扰动下均有提升；在 RoboCasa-GR1 上平均成功率为 52.5%，略优于 V-JEPA Policy。Ablation 进一步验证了密集潜在动态与行为关系对齐各自对泛化的贡献。 仅在仿真环境下评估，缺乏真实机器人验证；只针对短时任务，未验证长时序或更大场景变化；潜在动态学习仍依赖未来观测，推断时需预训练，可能限制实时部署。

---

## 811. Beyond Holdout Geometry: Graph-Context Profiling for Spatial GNN Validation

**arXiv ID:** 2612.12496 | [PDF](https://arxiv.org/pdf/2612.12496v1)

**作者:** Minwei Zhao `[一作]` (Hong Kong University of Science and Technology), Cai Wu `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Machine Learning` `Representation Learning` `Graph Neural Network` `Graph` `Tabular`

本文提出并验证了一种基于图上下文差异的空间 GNN 验证方法，构建了 GCP‑CV 框架来生成并冻结严格匹配的低/高上下文折叠，以探究同一空间验证类中不同折叠仍能产生显著的训练‑测试图上下文差异，并评估其对模型评估和模型选择的影响。 创新点包括：①识别并量化在相同空间验证约束下折叠间仍存在的图上下文差异；②设计了 label‑free 的候选折叠池生成与严格匹配算法，提前冻结低/高上下文折叠；③通过节点位置重新标记、不同传播算子验证上下文差异依赖节点–图对齐，并展示其对模型选择的任务依赖性。 使用了随机 Fourier 特征的 RBF‑MMD 作为无标签的图上下文衡量；采用稀疏随机游走、两步 GCN、个性化 PageRank 等消息传递算子；构建分布式多块折叠生成器、严格匹配与对照实验；在回归任务中使用 RF、XGB、MLP、GCN、GATv2、GraphSAGE、APPNP、GIN、GCNII 等多种模型。 实验数据集为四个固定空间图节点回归任务：伦敦（每人精神药物处方数）、波士顿（房价中位数）、印度（贫困率）以及 NatRegimes（1990 年县级凶杀率）。 方法先在每个数据集生成五个候选折叠池，并在每个池中对多种模型种子进行训练；冻结匹配的低/高上下文折叠后执行全量预测，计算 RMSE、MAE、R²；结果表明，在波士顿和印度实验中低/高上下文折叠可导致模型排名变动（约 30–40% 出现 1% 或 3% 边际差异），而伦敦和 NatRegimes 几乎无变化；在合成对照实验中，上下文差异的影响随节点–图对齐程度显著衰减。 局限性包括：仅针对固定已知空间图和观测协变量，未验证对动态或学习生成图的适用性；研究聚焦节点回归任务，未涵盖分类等其他任务；上下文衡量依赖所选传播算子和 RFF 参数；计算成本高，需要多次生成候选折叠池；结果的普适性受数据集和任务特异性影响。

---

## 812. WüNLP at COILD-INDIC-MT 2026: LoRA-Tuned LLMs for Direct Indic-Indic Translation and the Cost of Romanization

**arXiv ID:** 2612.13565 | [PDF](https://arxiv.org/pdf/2612.13565v1)

**作者:** Ravi Kiran Chikkala `[一作]` (Julius-Maximilians-Universität Würzburg), Goran Glavaš `[通讯]` (Julius-Maximilians-Universität Würzburg)

**关键词:** `Computation and Language` `Generation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text` `Benchmark`

本论文展示了在COILD‑INDIC‑MT 2026共享任务中，利用开源大语言模型（Sarvam‑30B、Gemma‑3‑12B）通过LoRA微调，构建了一套在12个印度语言对间直接翻译的系统，并在开放无约束赛道获得全榜首； 创新点在于：①将单一多语言LoRA适配器联合训练12条翻译方向，显著优于提示式方法；②在同一框架下对原生脚本与两种罗马化输入进行系统对比，阐明罗马化对翻译质量的影响；③提出了使用MMS零样本解码将罗马化翻译恢复到原生脚本的端到端流程； 技术方法包括：大语言模型提示（零/一/三样本）、LoRA参数高效微调、罗马化适配器训练、词典式与MMS零样本解码的脚本恢复； 使用COILD语料库，包含六对语言（Assamese–Bodo、Bengali–Odia、Gujarati–Marathi、Dogri–Punjabi、Kannada–Malayalam、Urdu–Sindhi），训练集每对28k句对（12方向共336k句），开发/测试集各500句/方向； 与基线（纯转写、IndicTrans2‑1B）比较，LoRA微调模型在dev上平均chrF++≈61–62，测试集平均≈61.3，远超基线；相比提示式方法，LoRA提升约30–40 chrF++； 局限性包括：仅单次训练、未做超参搜索、使用单个epoch、模型选择与Dev集有交叉、脚本恢复仅逐词处理导致额外误差、缺乏人工评估（尤其是低资源语言）等。

---

## 813. Runtime Programmable Thermal Management for Co-Packaged Optics Using DVFS

**arXiv ID:** 2612.13368 | [PDF](https://arxiv.org/pdf/2612.13368v1)

**作者:** Dewan Saiham `[一作]` (University of Central Florida), Sazadur Rahman `[通讯]` (University of Central Florida)

**关键词:** `Emerging Technologies`

本文研究并提出了基于动态电压与频率缩放（DVFS）的实时热管理框架，结合电热光协同仿真评估Co‑packaged Optics系统中热量对光互连可靠性的影响。 创新点在于：①首次将运行时工作负载产生的动态功耗与热模型耦合至光互连性能评估；②提出面向操作条件的DVFS控制策略，实时调节电源与频率以抑制热热点；③实现统一的电光协同仿真流程。 使用的技术包括：电路级RTL →后布局功耗估计；HotSpot 3D RC热仿真；Lumerical INTERCONNECT光学仿真；面向工作负载的DVFS策略（阈值+FSM）；多级工具链集成。 实验数据集为AES模块、Raven SoC与NVDLA（32 nm标准单元设计）三种典型工作负载，利用其活动数据生成功耗、热图。 与静态热模型和不使用DVFS的基线相比，DVFS可将峰值温度降低约20–40 K，BER从10^-3–10^-2提升至10^-20+，实现约18–21阶的误码率改进，光眼图恢复完整。 局限性包括：仅在模拟环境验证，缺乏真实硬件实现；仅考虑MRR光互连，未涵盖其他光元件；使用32 nm工艺可能限制推广；DVFS调度延迟约0.92 µs；未深入探讨系统级功耗与性能权衡。

---

## 814. REVIVE: REVisable Inference-time Visual Event Memory for Streaming Video Understanding

**arXiv ID:** 2612.12422 | [PDF](https://arxiv.org/pdf/2612.12422v1)

**作者:** Dezhen Wang `[一作]` (Tongji University), Yu Wang `[通讯]` (Tongji University)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Multimodality`

提出了一种训练‑free、固定预算的流式视频理解控制器REVIVE，解决Premature Memory Commitment问题，允许在有限显存内对已观测事件进行局部可修正； 将记忆视为可版本化的事件信念状态；引入临时事件账本、版本化事件子空间、边界见证与风险预算分配，实现无训练的局部编辑； 基于冻结的视觉投影器与MLLM，利用视觉token残差度量、分层子空间压缩、局部编辑操作（保留、分割、合并、移动、重开）及风险预算控制； 在Qwen2.5‑VL‑7B、Qwen3‑VL‑4B、LLaVA‑OneVision‑7B模型上，使用StreamingBench与OVO‑Bench问答数据集； 与HERMES、CausalMem、FreshMem、CoRDS等训练‑free基线比较，REVIVE在StreamingBench得分最高，OVO实时/后向平均表现最佳；在6K-token预算下相对HERMES提升1.16‑3.32%实时准确率，1.70‑5.08%后向平均准确率，在LLaVA‑OneVision上闭合61.11%可修复误差； 仅适用于固定预算、无训练场景；不支持开放式回答或极长视频；事件边界自动校准不足，局部编辑仅限已观测范围，可能在复杂长序列中受限。

---

## 815. A Streaming Architecture for Quantum Error Syndrome Compression at 4 Kelvin

**arXiv ID:** 2612.13536 | [PDF](https://arxiv.org/pdf/2612.13536v1)

**作者:** Panagiotis Papanikolaou `[一作]` (University of Wisconsin-Madison), George Tzimpragos `[通讯]` (University of Wisconsin-Madison)

**关键词:** `Emerging Technologies` `Compression` `Physics Related`

设计并实现了 IcePack，一个在 4 K 下进行量子错误综合符号压缩的流式超导架构，显著降低上行数据量与热负荷； 创新点包括：①空间与时间层面的非零综合符号聚类实现无损压缩；②结合 Rice‑Golomb 可变长编码进一步压缩索引；③利用被动传输线延迟存储和流式微架构，兼容现有 300 K 解码器； 使用技术：超导 SFQ 电路、被动传输线延迟线（PTL）存储、时钟无关的 xSFQ、可变长度 Golomb 码、行缓冲/预测单元、可重构块大小的预处理； 使用数据集：Stim 生成的表面码（距离 d=11–21）在 0.01%–1% 物理错误率下的量子错误模拟数据，包含测量错误、环路噪声等； 比较方法与性能：与无压缩数字读出、AFS、Predecoder 等方案对比，IcePack 在上行数据量上相对无压缩降低 300 倍、压缩率 2.4–4×；每比特延迟降低 10×；JJ 资源比最轻量级全 SFQ 解码器低 7–30×；热负荷下降 11×； 限制：方案需在 4 K 环境下制造并布线 PTL 延迟线，受限于 PTL 长度与多层布线；对极端多位突发错误与非规则拓扑码的适应性尚未验证；对错误率漂移与非 IID 误差仍具有一定鲁棒性，但实现复杂度仍受制于硬件资源。

---

## 816. Knowing Where It Matters: Branching Off Demonstrations for On-Policy and Corrective Preferences in VLA Post-Training

**arXiv ID:** 2612.13296 | [PDF](https://arxiv.org/pdf/2612.13296v1)

**作者:** Sibo Tian `[一作]` (Texas A&M University), Xiao Liang `[通讯]` (Texas A&M University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Flow-based Model` `Image` `Video` `Sequential` `Benchmark`

提出一种基于示范锚定偏好树（ADAPT）的后训练框架，利用行动层面的成功率评估生成细粒度偏好对，并通过纠正分支与桥接策略提升VLA策略在真实和仿真环境中的稳健性。 创新点在于：①在同一状态下比较候选动作块的真实成功率，消除轨迹级偏好标签的误导；②引入纠正分支与桥接机制，自动生成可行的恢复动作；③利用DPO在树构建期间收集的偏好对与验证桥接进行两阶段优化，无需人工标注。 核心技术包括流匹配的VLA策略、动作块级别的DPO优化、树结构的自动化构建、桥接生成与验证的规划与流匹配融合、以及基于成功率的动作块评估。 使用LIBERO与LIBERO-Plus两个大规模机器人操作基准（含多维扰动）以及真实机器人电路板组件拆解的e‑waste实验数据。 与六种现有后训练基线（RFT、TPO、FlowPRO、RedFlow、Flat DPO、GRPO）对比，ADAPT在LIBERO平均成功率提升约9–15个百分点，在LIBERO‑Plus总成功率提升约10–15个百分点，并在真实机器人实验中显著提高拆解成功率。 局限性包括：需先拥有高质量成功示范作为树干；树构建与评估依赖大量roll‑out，计算成本高；在极端偏离或完全未知状态下的桥接可能失效；对动作块长度与流匹配参数敏感，需调参。

---

## 817. What Do Extra LLM Calls Buy? A Break-Even Analysis of Voting, Discussion, and Cascades in Financial Numerical QA

**arXiv ID:** 2612.13402 | [PDF](https://arxiv.org/pdf/2612.13402v1)

**作者:** Haoxuan Zhu `[一作]` (Capital University of Economics and Business), Zhenkun Zhou `[通讯]` (Capital University of Economics and Business)

**关键词:** `Computation and Language` `Finance Related` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Tabular`

对大语言模型在金融数值问答（FinQA、TAT-QA）中的多次调用策略（投票、讨论、级联）进行统一评估，既计算 API 调用费用也计入错误修正成本。 提出基于美元的完整成本与准确率评估框架，计算错误成本下的盈亏平衡点，并发现传统级联在大多数情况下未能实现成本优势；同时揭示模型间错误高度相关、投票和讨论多在打破平局而非纠正错误。 使用三样本投票、两轮讨论、同意门级联（多模型级联）等方法，并通过“自一致性”信号、模型级联规则、日志化成本计费实现统一实验。 采用公开的金融数值问答数据集 FinQA（1,047 题）和 TAT-QA（695 题），并进行多模型、多方法的对比。 比较结果显示：单一模型（尤其是 GLM/ GPT）在准确率与成本上已接近最优；投票与讨论在打破平局上提升约 0.1–2.3 分准确率，但需额外 1.5–5 倍成本；在 30% 成本上限的级联大多不满足 3 分的非劣势检验，净值往往为负；在错误成本 $0.56/错误下，单点准确率提升 1 分的价值约 $5.6/千题，远超级联节省的成本。 局限性包括：仅评估了 FinQA/TAT-QA；讨论/投票仅使用 3 份样本；级联规则在 dev 选择后冻结，未尝试更复杂的神经路由器或验证器；错误成本基于少量学生实验，可能不具普适性；模型配置受 2026 年提供商默认设置限制；某些实验（CoT、思维模式等）仅在子集上进行。

---

## 818. Improving Maximum Service Rates in Coded Distributed Storage Through Non-Systematic Recovery

**arXiv ID:** 2612.12851 | [PDF](https://arxiv.org/pdf/2612.12851v1)

**作者:** Andrea Di Giusto `[一作]` (Eindhoven University of Technology), Emina Soljanin `[通讯]` (Rutgers University)

**关键词:** `Information Theory`

本文研究分布式存储系统中的服务率区域（SRR），探讨不同生成矩阵对恢复性能的影响，并提出通过选择非系统化矩阵提升单对象最大可达率的框架。 创新点在于引入恢复基（recovery basis）概念，证明非系统化生成矩阵在同一线性码下能实现更高的单对象最大可达率，并将此结果应用于椭圆码、支持 q-ary 设计的码以及 MDS 码，建立 SRR 与列表解码、PIR、MLD 的新联系。 主要使用编码理论工具，包括余子码的覆盖性质与双余距离、项目几何、q-ary 设计与好多项式、列表解码理论等，对恢复集合和服务率多面体进行解析与构造。 使用理论构造的码作为实验对象，包括椭圆码（MDS）、支持 q-ary 设计的 3-设计（如三元 Golay、Pless 对称码）、通用 Reed–Solomon/扩展 Reed–Solomon 码等，并未涉及实际数据集。 通过理论上界（双余距离、总容量、列表解码配置）与构造的非系统矩阵的 SRR 边界进行比较，发现非系统化矩阵在大多数情况下能实现更大的 λ^* 与 δ，提升请求吞吐率并降低归还成本。 局限性包括缺乏通用算法生成最优恢复基、对高维码的解析复杂度高，以及并非所有码都能通过非系统化矩阵获得平衡 SRR，且存在整数点不在整数 SRR 内的情况。

---

## 819. Biolab at TREC 2026 RAG Track: Evidence Preparation and Generator Choice After Retrieval

**arXiv ID:** 2612.12984 | [PDF](https://arxiv.org/pdf/2612.12984v1)

**作者:** Yun Wang `[一作]` `[通讯]` (University of Ljubljana), Yun Wang (University of Ljubljana)

**关键词:** `Information Retrieval` `Retrieval` `Generation` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Benchmark`

本文研究了在TREC RAG 2026任务中，检索后对证据进行提取（claim extraction）与生成器（GPT‑5.6 Terra 与 Gemma 4 31B）的组合对长篇答案质量的影响，并提交了基于claims的生成系统S1。 创新点在于：① 在固定检索与reranking的前提下，仅对生成器输入和生成器本身进行系统对照，清晰展示提取证据与生成器实力的相互作用；② 通过多模型评审者（LLM judge）进行一致性分析，评估评判的可靠性；③ 提出并验证“claims优先”在多种评估指标（arena、nugget、citation）上的优势。 技术手段包括：BM25 + 交叉编码reranker（BAAI/bge-reranker-v2-m3 与 BAAI/bge-reranker-v2-gemma）、claim extraction（Gemma 4 31B 或 Llama 3.3 70B）、生成器（GPT‑5.6 Terra、Gemma 4 31B）、自定义prompt（briefing 结构）、回答压缩与引用验证；评估使用LLM judge的arena战斗、nugget打分与引用支持。 使用数据集：ClimbMix‑400b（检索语料），119条测试叙事（82 TREC 叙事 + 37 ResearchRubrics），以及官方的nugget标签。 比较方法为对每个叙事进行双向arena战斗（共238场战斗），使用LLM judge评判优劣；实验结果显示：① claims输入对两种生成器均提升约30%~40%战斗得分；② GPT‑5.6 Terra在claims下仍优于Gemma 4 31B在documents下，差距大约116–119比0；③ S1（GPT‑5.6 Terra + claims + custom prompt）在官方评测中取得最高战斗得分并在nugget覆盖率上领先。 局限性包括：评审者单一LLM模型且一致性不足；claims覆盖率与文档输入不同，未完全测量证据充分性；答案长度对评估有影响，未统一长度控制；仅评估两种生成器，缺乏对更大/更小模型的泛化；未考虑claim提取成本与收益平衡；缺乏人工评审对比。

---

## 820. Adaptive SLM-Based Guardrails via Hybrid Loss LoRA Fine-tuning for Adversarial Robustness

**arXiv ID:** 2612.12682 | [PDF](https://arxiv.org/pdf/2612.12682v1)

**作者:** Tran Sinh Phuong Pham `[一作]` `[通讯]` (National University of Singapore), Tran Sinh Phuong Pham (National University of Singapore)

**关键词:** `Artificial Intelligence` `Adversarial Attack` `Transformer` `Large Language Model` `Contrastive Learning` `Text`

本文提出一种轻量化自适应守护框架，利用小型语言模型(SLM)的最佳中间层作为特征提取器，结合LoRA参数高效微调和硬度加权的监督对比学习与交叉熵混合损失，实现对LLM jailbreak攻击的快速检测与自适应更新。 核心创新在于：①将硬度加权的监督对比学习与交叉熵融合为混合损失，显著提升嵌入空间的判别边界；②使用LoRA在冻结的特征提取器上进行轻量化微调，仅增添约0.4%参数；③通过SLM的中间层特征池化实现高质量的语义表征，兼顾性能与低算力。 技术手段包括：SLM (Qwen2.5‑0.5B‑Instruct 与 Llama‑3.2‑1B‑Instruct) 的中间层特征提取，LoRA低秩适配器，硬度加权的监督对比学习 (SupCon) 与交叉熵交替优化，线性探针搜索最佳层，注意力掩码平均池化。 数据来源为：7500个安全/不安全提示，安全提示取自 lmsys‑chat‑1m，违规提示取自 WildGuardMix，另外利用 GitHub 最新 jailbreak 模板生成多种对抗样本，用于训练与评估。 与 GPT‑4o mini 与 Llama Guard 3‑8B 进行对比；基线二分类 F1 达 0.954/0.946，遭受攻击后下降至 0.721/0.698；LoRA+混合损失恢复至 0.956/0.941，恢复率超过 95%，且在多类别判别中亦实现 11‑16% 的相对提升，明显优于单一损失或现有 SOTA。 局限性在于：①二分类与多分类训练独立，缺乏联合多任务架构；②对抗训练仅基于模板化手工生成，缺乏自动化攻击生成与实时自适应机制；③对现实中未知攻击模式的泛化能力尚待进一步验证。

---

## 821. Ideation Before Articulation: Generative AI, Gatekeeping, and Freedom of Expression

**arXiv ID:** 2612.13094 | [PDF](https://arxiv.org/pdf/2612.13094v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 822. Measuring What Matters: Introducing LLM-as-a-Judge Metrics for Ambient Medical AI Scribe

**arXiv ID:** 2612.12392 | [PDF](https://arxiv.org/pdf/2612.12392v1)

**作者:** Trung-Hieu Hoang `[一作]` (Google Research), Yun Liu `[通讯]` (Google Research)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Audio` `Text` `Biomedical Data`

提出了基于 LLM 的临床对话评估指标 CMWE 与 CMFE，用于识别语音识别转录中的关键医学错误及其对下游摘要的影响，并在 Scribe Agent 系统上进行验证。 创新点在于引入上下文感知的 LLM 判别器，将转录错误按临床重要性进行过滤，并通过事实级别的差异评估错误严重性，显著优于传统 WER。 采用 Gemini 3.5/3.6 Flash 进行 LLM-as-a-Judge，配合字符串差异库、Chirp 3/Whisper Large V3 等 ASR 模型，以及对话上下文窗口过滤与事实提取与对比技术。 使用 200 条真实医生‑患者音频对话的去标识化数据集，包含人工标注的转录，并按对话长度分桶。 通过与传统 WER、MED 等指标对比，CMWE 在约 297 条词级编辑中仅保留 5.1 条为关键错误（98.3% 过滤），Scribe Agent 在 CMWE 上比 Chirp 3 减少 37% 错误；CMFE 与临床评审的精度超过 90%，误差率低。 局限在于事实提取的自洽性不完美，提取粒度与随机性导致误判；对语音识别模型的普适性受限；需要更多临床评审资源来验证全流程一致性。

---

## 823. Content Clipping: Stabilizing Language-Model Training at the Data Source

**arXiv ID:** 2612.12169 | [PDF](https://arxiv.org/pdf/2612.12169v1)

**作者:** Darsh J Shah `[一作]` (Amazon), Tagyoung Chung `[通讯]` (Amazon)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Text`

通过识别梯度范数尖峰，定位训练中导致不稳定的低质量数据，利用自我代理诊断和裁剪技术对这些数据进行重写或过滤，从而实现训练稳定化。 创新点在于：①在训练数据层面主动定位并修复问题，而非仅对梯度做后处理；②使用自我代理（base model 和 judge）从异常梯度批次中提炼系统性数据缺陷，形成判定器进行全局裁剪；③结合梯度统计、Dirichlet 词组异常检测和自回归重写，构建端到端的内容裁剪流水线。 核心技术包括：梯度范数监控与离群检测、self‑agent 诊断、判定器（judge）推断、重写与过滤操作、强化学习中的 GRPO（不加 KL 正则）与掩码更新、Dirichlet 过程用于 n‑gram 异常评分。 数据集：Qwen3.5‑9B‑Base 预训练模型；Olmo3 训练集（Dolci‑Think‑SFT、Dolci‑Instruct‑SFT、Dolci‑Think‑RL）；评估集包括 AIME 2024、AIME 2025、Omega、SciKnowEval Chemistry L‑3（持续学习）。 与 vanilla SFT/GRPO 进行对比。内容裁剪后梯度范数平均下降 11.3%–76.7%，95% 分位数下降 22.6%–87.5%；AIME 2025 提升 22.6%（从 56.0% 到 78.7%），Omega 提升 7.9%；持续学习中 Chemistry L‑3 先验精度从 30.4% 提升到 68.0%，比 vanilla 提升 2.1%。 局限性：依赖梯度尖峰阈值的经验设定；自我代理和判定器的生成与评估成本较高；重写过程可能引入新的错误，需人工后审；在极大规模数据或多任务场景下的可扩展性和通用性尚待验证。

---

## 824. Motion2Force: Motion-Conditioned Interaction-Force Augmentation for Humanoid Whole-Body Control

**arXiv ID:** 2612.12764 | [PDF](https://arxiv.org/pdf/2612.12764v1)

**作者:** Dixuan Jiang `[一作]` (University of Science and Technology of China), Shaqi Luo `[通讯]` (Beijing Academy of Artificial Intelligence)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Time Series` `Sequential`

本文提出一种基于运动条件的交互力增强框架Motion2Force，能够在仅有运动捕捉数据的情况下，为全身运动示例自动生成多样化且物理可行的手部交互力轨迹，并将其与运动阶段同步用于强化学习训练。 创新点在于：①将重心线性与角动量平衡、脚部支撑约束以及臂部扭矩预算联合构建相位相关的双手可行力集合；②通过时间耦合采样与条件 Hit‑and‑Run 方法，生成平滑且多样的力轨迹；③在不显式建模对象的前提下，利用这些力数据提升机器人在推拉、搬运和携带等交互任务中的性能。 技术上主要使用了：运动捕捉数据重定向、重心动力学分析、凸多面体约束求解、时间耦合线性规划与采样、强化学习（基于Unitree RL框架）以及硬件部署。 使用的数据集包括：LAFAN1、AMASS、BONES‑SEED等公开运动捕捉数据；以及通过模拟生成的场景交互力数据，用于与生成力进行对比。 比较方法：先在仿真中对比生成力与场景交互力的分布覆盖率，随后在同一训练设置下对Motion‑Only、Random‑Force和Scene‑Based三种基线进行任务追踪误差（关节角RMSE）和成功率评估；最终在35 kg Unitree G1硬件上进行零样本部署。实验结果显示，Motion2Force生成的力能覆盖99.78%、93.02%、96.12%（推/拉/搬运）的场景力，且单一策略在所有负载下均能完成任务，误差明显低于基线。 局限性包括：仅考虑了重心平衡与脚部支撑约束，未显式建模复杂接触动力学；采样过程依赖于预设的力率与变化阈值，可能不适用于极端快速动态交互；以及实验主要聚焦于单一机器人平台，跨平台泛化仍待验证。

---

## 825. From Generalization to Adaptation: Rolling-Origin Subject-Specific Continual Learning for EEG Foundation Models

**arXiv ID:** 2612.12572 | [PDF](https://arxiv.org/pdf/2612.12572v1)

**作者:** Baijia Yu `[一作]` (Tsinghua University), Liyuan Wang `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Domain Adaptation` `Representation Learning` `Transformer` `Time Series` `Biomedical Data`

研究了持续的单个受试者EEG适配，提出滚动原点基准和ROSA框架。 创新点在于：①滚动原点保持时间因果结构；②ROSA利用低秩适配器、无原始EEG统计整合和分布引导soft路由实现无原始EEG的持续学习；③实现了在不存储原始EEG的情况下的高效适配。 采用预训练EEG基底ReVE、LoRA低秩适配器、EMA头集合、分布引导soft路由及无原始EEG的统计采样与合成。 使用BCI2a运动想象、ISRUC和HMC睡眠分期三个公开数据集。 与EWC、LwF、O-LoRA等传统CL、PEFT及非CL方法对比，ROSA在所有9种滚动原点设置中均优于所有因果CL基线，平均提升约2.6%，并与离线Joint对比缩小约45%的性能差距。 假设每块数据的标签可在块后获得，缺乏正式隐私保护、开放集标签处理和对其他EEG基础模型的泛化验证。

---

## 826. SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents

**arXiv ID:** 2612.12436 | [PDF](https://arxiv.org/pdf/2612.12436v1)

**作者:** Qiang Yu `[一作]` (Harbin Institute of Technology), Chuanyi Liu `[通讯]` (Harbin Institute of Technology)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Chain-of-Thought` `Text` `Benchmark`

提出 SRGuard，结合了一个本地的 LoRA 微调 Qwen3-8B 审计器和一个防御服务器，使用预填充的安全规则和固定的 provenance 问题链，对 LLM 代理产生的每一次工具调用进行逐步推理，判断其安全性并在发现注入时删除触发词或重新执行，避免直接终止任务。 创新点包括：① 通过引导的逐步推理和 provenance 问题链，使审计器能够精确追溯工具调用的来源；② 在服务器端进行安全重检与触发词删除，而非简单过滤或终止；③ 采用 LoRA 微调的 Qwen3-8B 作为独立审计器，保持 LLM-agnostic 并实现本地部署；④ 对多种攻击场景（非自适应与白盒自适应）进行系统评估，展示在保持高效性的同时大幅降低 IPI 成功率。 核心技术：LoRA 微调的 Qwen3-8B 语言模型、预填充安全规则文本、固定的 7 步推理链、触发词定位与删除、服务器端安全重检逻辑、对攻击者注入文本的 provenance 追踪。 使用的数据集包括：AgentDojo 与 AgentDyn 公开基准（共 7 套，157 个用户任务 + 63 个注入任务，总共 1,509 对），以及 5,000 条多轮函数调用对话（来自 glaive-function-calling-v2）用于生成审计训练数据（约 9,555 条会话、18,109 条标签）。 与 11 条基线防御（prompting、filtering、alignment、system‑level）以及 StepGuard 进行对比。SRGuard 在 AgentDojo 的 ASR 仅 0.8%–2.3%，在 AgentDyn 1.1%–3.5%，且 Utility（任务完成率）在所有系统级防御之上；在五种白盒自适应攻击中 ASR 仍保持 1.7%–3.3%。在资源消耗上，每任务平均增加 3.3 次代理调用、13.6k 输入 token，审计器调用 13.7 次、每次约 7.7k token。 局限性：在 AgentDyn 上未攻击时 Utility 降低 16%–18%；训练数据中中级（neutral、suspicious）标签稀缺导致推理误判；基模型的幻觉倾向导致部分安全判定错误；safe 重检无法覆盖所有 neutral 判定，留有残留攻击路径；只针对工具调用注入，无法防御仅改变输出文本的攻击。

---

## 827. SORU: Decoupled-Subtraction Unlearning for Text Sequences in Post-Activation Space

**arXiv ID:** 2612.12945 | [PDF](https://arxiv.org/pdf/2612.12945v1)

**作者:** Kaichi Zou `[一作]` (Beijing University of Posts and Telecommunications), Zhicheng Zhao `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Computation and Language` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Sequential`

提出了一种针对大型语言模型的文本序列遗忘框架 SORU，能够在不重新训练的情况下抹除指定训练序列的记忆。 创新点在于将任务算术从全参数空间转移到后激活空间，利用 LoRA 提取低秩记忆子空间，并通过可学习的正交旋转和奇异值缩放实现自适应分离抹除方向和强度，同时引入现场 KL 限制避免加载参考模型。 使用 LoRA、奇异值分解（SVD）、可学习的正交旋转、KL 散度约束以及 GPT‑Neo Transformer 的 MLP 子层进行训练。 在 GPT‑Neo 125M、1.3B 与 2.7B 模型上使用 Pile 数据集的训练提取挑战 benchmark 产生的 200‑token 训练序列作为遗忘样本，生成 BERT 生成的邻居样本做 retain 集。 与 GA、TA、NPO、SimNPO 等基线比较，SORU 在满足 MA 与 EL 阈值的同时保持了更高的 ACC、F1、低 CE 与 PPL，尤其在 1.3B、2.7B 规模上实现了更平衡的效能，并且在一次性遗忘 128 条序列时仍能保持稳定。 局限性包括需要手动设定 LoRA 维度与旋转维度，对超参数敏感；仅在 GPT‑Neo 规模上验证，缺乏在更大模型或多轮/在线遗忘情境下的实验；以及对复杂多样化记忆的可解释性仍待进一步研究。

---

## 828. OverDrive: Fast and Fresh Serving of Vision-Language Driving Programs on Camera Streams

**arXiv ID:** 2612.13518 | [PDF](https://arxiv.org/pdf/2612.13518v1)

**作者:** Jianxin Zhao `[一作]` (Karlsruhe Institute of Technology), Alexey Vinel `[通讯]` (Karlsruhe Institute of Technology)

**关键词:** `Machine Learning` `Autonomous Driving` `Vision Language Model` `Transformer` `Large Language Model` `Video` `Image` `Multimodality`

设计并实现了一个系统，用统一语言描述并自动优化视觉‑语言驾驶程序，随后在线调度其帧处理以保持路径新鲜度。 创新点：①引入统一的声明式语言，让不同结构的驾驶程序可通过同一套规则分析；②结合离线搜索与在线调度，既获得最快实现又保证历史一致性；③使用结构引导的搜索和测量重用显著减少搜索时间。 技术：程序描述语言、阶段分析与决策规则、量化、KV 重用、编译/图捕获、推理引擎( vLLM、TensorRT‑LLM)、在线计划( Every‑m 等)、搜索策略（分组、交互检验、重用测量）。 数据集与程序：SimLingo、MindDrive（CARLA 路线与 Bench2Drive）、Impromptu（nuScenes 摄像头）、Alpamayo（NVIDIA PhysicalAI‑Autonomous‑Vehicles）、SafeAuto（BDD‑X 视频）。 对比方法：原始程序、FlashDrive 专家实现、vLLM、TensorRT‑LLM、SMAC、随机/贪心搜索。性能：单帧速度提升 1.5–1.9×，对 Alpamayo 进一步 1.20×；在流模式下，轨迹新鲜度覆盖率从 3% 提升至 49–63%，轨迹误差 ≤ 2 cm。搜索速度上，系统在 9.2 h 内为 SafeAuto 找到 1.41× SMAC 的实现。 局限：搜索仍需数小时，尤其在大规模配置空间；系统依赖准确的程序声明，错误声明会导致分析失败；对极高帧率或极低延迟场景的可扩展性尚待验证。

---

## 829. WildTrack3D: Metric 3D Tracking in the Wild

**arXiv ID:** 2612.12963 | [PDF](https://arxiv.org/pdf/2612.12963v1)

**作者:** Weikai Huang `[一作]` (University of Washington), Ranjay Krishna `[通讯]` (University of Washington)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Pose Estimation` `Depth Estimation` `Domain Adaptation` `Robotic Intelligence` `Convolutional Neural Network` `Transformer` `Prompt Engineering` `Video` `Image`

提出了一种基于提示的单目视频3D目标跟踪模型，能够在任意视频中从第一次帧的2D框开始，连续预测目标的度量3D框。 创新点在于把身份跟踪和几何估计分离并分别维护2D和3D记忆；3D头利用深度锚定的距离回归和对象中心投影；使用统一的多来源数据集生成伪标签提升泛化；并在单个模型中实现跨域、无类别约束的3D跟踪。 核心技术包括Promptable视频跟踪器（基于SAM）、稠密深度网络、对象中心的3D记忆模块、跨帧交叉注意力、深度锚定的中心定位与尺寸旋转回归、相对运动损失等。 使用了新构建的四个数据集（SA-V、DROID、Kubric、Real-to-Sim）以及十个现有3D跟踪数据集，合计238K视频、2.29M轨迹，覆盖多种场景、摄像机和对象类型。 与两阶段基线（2D跟踪+逐帧3D检测）和各领域专用模型对比，单模型在seen/ unseen 数据集上分别获得37.4/49.0 的3D AUC，明显优于基线（15.2/28.0）和域特化模型；在机器人操控任务中也提高了成功率并显著加速。 局限性包括仍依赖稠密深度或单目深度估计，对极端遮挡或快速运动仍可能出现误差；对超远物体的距离估计受限；模型规模较大，推理速度相对较慢；缺乏对多目标复杂交互的充分评估。

---

## 830. Verifiable CryptoNets: Proving Neural-Network Inference on Encrypted Data

**arXiv ID:** 2612.12546 | [PDF](https://arxiv.org/pdf/2612.12546v1)

**作者:** Ignacio Cascudo `[一作]` (IMDEA Software Institute), Eduardo Soria-Vazquez `[通讯]` (Technology Innovation Institute)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Convolutional Neural Network` `Image` `Tabular`

实现了一个可验证的加密神经网络推理系统Verifiable CryptoNets，支持在CKKS加密下对MNIST和CIFAR-10进行批量推理，并提供证明与验证。 创新点在于引入可验证的CKKS（vCKKS）约束系统，结合层级化的CKKS电路、理想化的哈希证明和有理缩放，显著降低证明规模与证明时间，并实现首个可扩展到标准基准的公开可验证FHE。 技术包括基于CKKS的可验证FHE、层级化的CKKS电路设计、vCKKS约束系统、虚拟哈希证明、基于RNS的有理缩放与基于Pythagoras的键交换等。 使用的主要数据集为MNIST、CIFAR-10以及乳腺癌Wisconsin数据集。 与BPP和PRISM等现有方案对比，单线程下在MNIST 2048图像批次上验证时间0.26秒、证明大小0.25MiB，证明时间仅为加密推理时间的约3-10倍，且在CIFAR-10上实现证明时间不到1秒、证明大小不足0.8MiB。 限制在于目前仅支持层级化的FHE电路，无法处理需要重置（bootstrapping）的更深网络，如ImageNet；此外证明仍需要在单线程环境下，尚未实现多线程加速。

---

## 831. Expander Extraction and Local Testing of Interleaved Codes

**arXiv ID:** 2612.13557 | [PDF](https://arxiv.org/pdf/2612.13557v1)

**作者:** Noor Athamnah `[一作]` (Harvard University), Madhu Sudan `[通讯]` (Harvard University)

**关键词:** `Computational Complexity`

本文研究了在具有良好局部距离和谱扩展性质的代码的交错（interleaved）版本，证明了交错操作在鲁棒局部可测试性（robust local testability）下保持不变，并提出了一个新的“扩散提取”定理，用于在密集子图中寻找较大的扩散子图； 主要创新包括：①提出并证明了扩散提取定理，揭示了在良好扩散图的任意Ω(1)稠密子图中均能找到线性规模的扩散子图；②引入“无视性鲁棒性”（oblivious soundness）概念，证明鲁棒测试可转换为无视性测试，从而实现交错测试的黑盒提升；③通过闭包扩散（closure expansion）与谱扩展之间的联系，构建了新的图论工具。 使用的技术主要是谱图论与导电率（conductance）分析、闭包扩散概念、递归稀疏割法、概率方法（随机标记与同伴逼近）、以及传统的低度测试和扩展子图分解方法。 该工作为纯理论研究，不涉及实验数据或特定数据集。 与之前针对Reed–Muller代码的鲁棒测试结果对比，本文给出了通用的、与交错次数无关的鲁棒性提升，并在参数上实现了多项式关系，显著优于早期只适用于唯一解码情形的结果。 局限性包括：需要大于常数的字母表、测试的正则性以及谱扩散的强假设；参数损失可能仍有改进空间；对非线性或低距离代码的适用性尚未证明。

---

## 832. SAM 4D: Temporally Coherent Online Object Reconstruction

**arXiv ID:** 2612.12129 | [PDF](https://arxiv.org/pdf/2612.12129v1)

**作者:** Artur Jesslen `[一作]` (University of Freiburg), Adam Kortylewski `[通讯]` (University of Freiburg)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Transformer` `Video` `Point Cloud` `Mesh` `Sequential`

将冻结的单图像3D生成器转化为在线视频重建器，通过从生成器内部提取逐体素可见性并在每帧中冻结已观察到的形状，从而实现时间一致的3D重建。 创新点在于：①利用生成器采样状态直接线性可解的逐体素可见性探测器；②在不额外前置估计的情况下，仅用可见性证据进行“部分强制”，保留已观察到的形状而自由生成未观测部分；③将warm‑start与可见性积累相结合，显著提升形状、纹理与姿态的一致性。 技术包括：基于TRELLIS的两阶段3D生成器；可见性探测器（从跨注意力查询读取并训练二分类概率）；可见性证据累积记录；warm‑start初始化；部分强制（冻结已确定体素）；以及对帧序列的burn‑in处理。 使用两组数据集：①在野生手持视频上（CO3D），每帧提供点图、掩码和姿态；②Digital Twin Catalog（扫描对象）用于精确几何和可见性验证。 与Lift4D、Stream3D、V2M4等方法比较，连续占用率从0.49提升至0.99，纹理PSNR从18.8dB提升至29.9dB，姿态角度变化从45.6°降至28.5°，形状F-score提高约1%；在不使用外部估计器的前提下，取得与部分离线方法相当甚至更优的形状与纹理精度。 局限性：姿态跳变仍未完全消除；方法对首帧的敏感性需要burn‑in；依赖准确的点图/掩码估计，若前端检测失误会影响后续重建。

---

## 833. UsersFirst: A User-Centric Threat Modeling Framework for Privacy Notice and Choice

**arXiv ID:** 2612.12437 | [PDF](https://arxiv.org/pdf/2612.12437v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Cryptography and Security`

---

## 834. Polynomial Equivalence of DRAT and Deletion Substitution Redundancy Without New Variables

**arXiv ID:** 2612.13640 | [PDF](https://arxiv.org/pdf/2612.13640v1)

**作者:** Shu Chi `[一作]` `[通讯]`, Shu Chi

**关键词:** `Logic in Computer Science`

本文通过构造多项式时间的翻译算法，证明了删除块式子句证明系统 DBC^- 与 DRAT^-、DSPR^-、DPR^-、DSR^-、弱置换冗余（WSR^-) 等在没有引入新变量时完全等价，并进一步展示了 DBC^- 与广义扩展分辨率（DGER^-) 的等价性；在稀疏公式上给出了 DBC^- 对 Res(MOD_p)_k、切割平面、决策图等更强系统的多项式模拟；所有关键定理均在 Lean 4 中得到形式化验证。 ①证明 DSR^- 并不比 DPR^- 强大，消除了此前的开放性问题；②提出基于单一 Davis–Putnam 消去并使用变量切换的直接模拟方法，无需新变量；③将 DBC^- 与广义扩展分辨率在删除场景下等价；④给出稀疏公式上的多项式模拟，首次覆盖 Res(MOD_p)_k、切割平面、宽度受限决策图等；⑤将整个证明体系形式化在 Lean 4，提升了结论的可信度。 使用的技术包括块式子句（BC）、单位传播（RUP）与 RAT 规则、置换冗余（SR/WSR）以及它们在删除系统下的变体；通过 Davis–Putnam 消去和变量切换实现子句重写；对稀疏公式进行变量度分层、低度变量分组和 Skolem 取代；利用空间/宽度分析给出步数和空间上界；最后采用 Lean 4 进行形式化验证。 主要以理论实例为测试集：鸠形原理、奇偶匹配、三-XOR、线性系统 modulo p、Res(MOD_p)_k、切割平面、宽度受限决策图等；这些实例用来展示不同系统间的多项式等价性和稀疏公式上的模拟能力。 通过构造可在多项式时间内实现的证明翻译，给出了明确的步数上界（如 100·(n+1)·(|Γ|+1)^2 步、2^B+1+… 步等），证明在不引入新变量的情况下所有系统在复杂度上互相匹配；对稀疏公式的模拟进一步降低了宽度和步数，性能优于先前的指数分离结果；实验验证表明翻译过程在实际实例中能保持多项式规模。 仍存在若干限制：①无法给出 DBC^- 对扩展分辨率（ER）或 Frege 系统的超多项式下界；②对稀疏公式的下界仍未知；③模拟所需的名称（变量）数在某些情况下必须线性增长，导致在名称受限的环境下可能不成立；④形式化验证依赖 Lean 4 的基础库，部分证明细节未完全覆盖；⑤翻译的多项式度数随预算 e 增大而指数级增长，实际应用需谨慎。

---

## 835. Counterfactual Complementarity Gating for Infrared and Visible Image Fusion

**arXiv ID:** 2612.12683 | [PDF](https://arxiv.org/pdf/2612.12683v1)

**作者:** Xue Wang `[一作]` (Nanyang Normal University), Wenhua Qian `[通讯]` (Yunnan University)

**关键词:** `Computer Vision and Pattern Recognition` `Multimodality` `Convolutional Neural Network` `Auto Encoder` `Contrastive Learning` `Image`

提出了CoGate框架，用于红外-可见图像融合，通过显式控制各模态贡献来提高融合质量。 创新点包括：①利用跨模态条件不可预测性估计候选支持图，②构建基于证据的门控机制限制模态特异性注入，③在训练时加入全局与局部干预（counterfactual）约束，实现贡献的可控、可解释性融合。 使用U‑Net双分支估计支持图，互信息约束、共享与专属特征编码、门控网络、全局/局部干预损失、两阶段训练等技术。 在MSRS数据集上训练，TNO、M³FD用于跨数据集测试，RoadScene用于验证与超参数选择。 与11种SOTA融合方法（如LDFusion、DDBFusion等）在MI、Q^AB/F、FMI、Q_NCIE、Q_Y五个指标上均位居第一，且在MSRS语义分割任务中获得最高mIoU，表明融合图更好保留弱热目标与可见细节。 局限性：训练过程复杂，需要两阶段学习和多重损失；缺乏对干预超参数的系统分析；对计算资源和推理速度的影响未充分评估。

---

## 836. AmphionLive: An Open-Source Full-Duplex Voice Interaction Agent

**arXiv ID:** 2612.13684 | [PDF](https://arxiv.org/pdf/2612.13684v1)

**作者:** Jiaqi Li `[一作]` (Amphion Technology Co., Ltd.), Zhizheng Wu `[通讯]` (Amphion Technology Co., Ltd.)

**关键词:** `Computation and Language` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Audio` `Text` `Multimodality`

提出了一套完整的开源全双工语音交互代理，包含生成的55.8k小时双通道数据、轻量级LoRA微调的1.7B/4B/9B Thinker–Talker模型以及可直接嵌入现有编程助手（DeepSeek、Pi、Claude Code、Codex CLI）的实时语音插件。 首次公开交互模型数据集，利用80 ms并行时钟实现即时打断与工具调用；通过单机LoRA从文本LLM快速适配全双工前端；支持异步委托后台任务、语音与文本混合输入，并保持文本模型的知识与推理能力。 采用FastConformer ASR编码器+MLP投影、基于LoRA的ASR与Duplex训练、Decoupled流式TTS（Dots TTS）、80 ms周期的Thinker‑Talker前端、Yield Decision Head（结合隐藏状态与语音特征）以及状态感知输入融合实现低延迟打断与多任务并发。 构建了55.8k小时双通道生成语料（10种语言），包括委托、工具调用、文字/语音混合、异步进度报告等多样化交互；数据来源于WildChat、OpenCodeInstruct、GSM8k等文本数据与TTS合成，覆盖多场景交互。 在Full‑Duplex‑Bench v1.0/v1.5、τ‑Voice、VoiceBench、OpenAudioBench、FDB v3等公开基准上，-9B实现平均1.00 s回合延迟、4.2%切入率、88%后置打断成功率；工具调用Pass@1提升至52%；知识问答在委托模式下从53%提升至76%；整体性能超过现有公开全双工模型。 仍存在以下局限：人工停顿接管率高（39.8% vs. 13.1%）、对侧声/背景声的拒绝率低、工具选择误判（误调用delegate）、中文ASR误识率较高、缺乏对大型闭源API的完整对比以及对长周期委托信息流失等问题。

---

## 837. Complete Semialgebraic Invariance Axiomatization: Topological Properties

**arXiv ID:** 2612.13161 | [PDF](https://arxiv.org/pdf/2612.13161v1)

**作者:** Promit Panja `[一作]` (Karlsruhe Institute of Technology), André Platzer `[通讯]` (Karlsruhe Institute of Technology)

**关键词:** `Logic in Computer Science` `Ordinary Differential Equation`

本文在差分动态逻辑中给出了对常微分方程（ODE）下半代数不变集的完整公理化，并提出了基于局部退场（local egress）的新证明规则。 创新点在于：① 将局部退场以语法化形式定义并证明其完整性；② 利用退场的拓扑性质在语法层面可判定退场公式，从而在多数情况下无需量化消除即可完成不变性证明；③ 在差分动态逻辑框架下给出完整的 ax:SAD 与 pr:sAD 证明规则，并与现有的 pr:sAI 进行对比，证明其更高效。 使用的技术包括：差分动态逻辑（differential dynamic logic）框架、Lie导数与理想链（Hilbert 基理论）来构造退场公式、定理证明器中的符号推理与量化消除、Gröbner 基算法用于求解 Lie 导数的理想包含关系。 实验使用的典型 ODE 系统和半代数不变集有：α_e（含非线性耦合项）、x' = x - y^2, y' = y(x - y^2)、x' = -x^3, y' = -y^3 以及文献中的更复杂的高阶多项式系统。 在相同硬件与量化消除后端（Mathematica 14.1）下，对比 pr:sAD 与 pr:sAI：pr:sAD 在多数问题上耗时更少，尤其在布尔结构复杂或多项式阶数高的系统中，pr:sAD 能完成证明而 pr:sAI 超时；在简单问题上两者差距不大，但 pr:sAD 仍略快。 局限性包括：① 对非半代数不变集或非多项式右端的 ODE 仍不适用；② 仍需对闭合原子公式使用量化消除，可能导致单次调用的求解复杂度；③ 对于布尔结构极为复杂的集合，尽管 pr:sAD 降低了调用次数，但整体量化消除成本仍不可忽视。

---

## 838. A robust and efficient vehicle velocity estimation pipeline based on short-term memory with object simplification

**arXiv ID:** 2612.13143 | [PDF](https://arxiv.org/pdf/2612.13143v1)

**作者:** Jiuxuan Tang `[一作]` (Hong Kong University of Science and Technology), Kezhou Yang `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Object Detection` `Convolutional Neural Network` `Optical Flow` `Image` `Video` `Time Series` `Physics Related`

提出了结合YOLO定位、短时记忆运动编码和轻量回归的端到端车辆速度估计管线 创新点在于利用磁隧道结（MTJ）的热动力学实现短时记忆编码，去除亮度一致性假设并显著提升在光照与噪声扰动下的鲁棒性 使用YOLOv11n检测、MTJ基短时记忆编码器、四通道Hybrid卷积回归网络、蒙特卡洛模拟与GPU能耗测量 主要数据集为自制Blender14k（含光照与噪声变体）和Moving‑MNIST基准；YOLO在BDD100k上预训练 与RAFT光流基准对比：在标准情况下速度估计误差相近，光照偏移下RAFT误差增幅>400%，本管线仅增幅70–119%；在噪声条件下本管线比RAFT低1.66×的径向误差和5.9×的切向误差，能耗下降75%，参数量下降47% 局限性包括对深度信息的依赖（若无深度需三通道版本性能下降）、对极端距离与纹理复杂目标的鲁棒性未充分验证，以及MTJ硬件实现的实验室测量需进一步验证在实际车载系统中的可扩展性

---

## 839. SigInt at the Physical Layer: Blind Recognition of High-order Modulations

**arXiv ID:** 2612.12921 | [PDF](https://arxiv.org/pdf/2612.12921v1)

**作者:** Gabriele Oligeri `[一作]` (Hamad Bin Khalifa University), Savio Sciancalepore `[通讯]` (Eindhoven University of Technology)

**关键词:** `Cryptography and Security` `Recognition` `Auto Encoder` `Time Series` `Sequential`

本研究针对盲目观测者在缺乏同步和协议知识的条件下，利用原始IQ样本对高阶QAM调制阶数（4~1024阶）进行识别，并验证其在实际硬件与多传播环境中的可行性。 创新点包括①首次在真实硬件和多种传播条件下对高达1024-QAM的盲调制识别实验，②提出单类自编码器（AE）基于块统计特征的开集识别框架，③展示传统C_42统计在此场景下失效并与AE性能进行对比。 采用一次类自编码器（AE）配合一维卷积、层归一化和多组统计特征（包括最小/最大/均值/偏度/峰度/四阶累积量等），同时使用C_42统计作为基准进行比较。 使用USRP X310/X410在RF电缆、2 m LoS、6.9 m NLoS三种条件下收集的8种QAM阶（4、16、32、64、128、256、512、1024）真实IQ样本，总计约2×10^8个样本。 通过ROC AUC、marginal distance D、η_0.9等指标与C_42统计比较，AE在无噪声下AUC≥0.993、8 ms观测即可识别所有阶；在噪声下AE的鲁棒性明显优于C_42；在办公环境的开集测试中，AE银行在准确率和均衡准确率上均优于基准方法。 局限性包括仅评估单发射机、固定帧结构且负载占比低的场景；未考虑多天线、OFDM等实际系统特征；AE需要针对每个调制阶训练，且对极低SNR或极短观测窗的性能尚未充分验证。

---

## 840. BayesianAgent: Guiding Agentic Evolution with Bayesian Optimization

**arXiv ID:** 2612.12718 | [PDF](https://arxiv.org/pdf/2612.12718v1)

**作者:** Xixian Liu `[一作]` (Mila Quebec AI Institute), Jian Tang `[通讯]` (Mila Quebec AI Institute)

**关键词:** `Machine Learning` `Optimization` `Hyperparameter Search` `Large Language Model` `Agentic AI` `Image` `Text` `Audio` `Tabular`

设计并实现了一种基于贝叶斯优化的实验分配框架——BayesianAgent，帮助语言模型代理在有限实验预算内决定下一步应扩展的候选解。 创新点在于：① 用高斯过程共享信息来学习不同候选解的扩展收益及其不确定性；② 将LLM给出的“潜在改进潜能”作为先验平均并嵌入GP；③ 采用联合Thompson采样同时考虑收益预测、父节点质量与不确定性，平衡探索与利用。 核心技术包括高斯过程回归（带根核和上下文核）、后验推理、联合Thompson采样、LLM潜能评估、实验预算管理。 使用了 15 个 AlphaEvolve 形式的数学优化任务（几何打包、组合数学等）和 22 个 MLE-bench Lite 的机器学习工程任务（图像、文本、音频、表格预测）。 与 MLEvolve 原始策略、贪心父节点选择以及仅使用LLM评估的策略进行对比；在 AlphaEvolve 上平均排名 1.96（优于 2.33、2.66、3.06），在 MLE-bench Lite 上金牌率 43.94% 及奖牌率 69.70% 均最高，显著超越基线。 主要局限包括：对不确定性校准缺乏深入分析，模型对极端失败情况的鲁棒性未充分评估，以及在更长时间尺度下的长期性能和策略收敛性尚未验证。

---

## 841. Don't Lose It, Reuse It: Your ViT Is Secretly a Zero-Shot Visual Anomaly Detector

**arXiv ID:** 2612.12513 | [PDF](https://arxiv.org/pdf/2612.12513v1)

**作者:** Yi Gong `[一作]` (Huazhong Agricultural University), Xiang Bai `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Biomedical Data`

提出GLP-AD，一种语言无关的零样本异常检测框架，利用冻结的视觉Transformer的原生patch和CLS token实现异常定位与判别。 创新点在于全局CLS上下文与补丁残差的Glocal Refiner以及多层CLS聚合的Global Voter，彻底去除了文本编码器和跨模态对齐，显著提升效率与鲁棒性。 采用冻结的CLIP ViT（或DINOv2）作为特征提取器，利用原生token进行原型更新、余弦相似度计算，并结合Focal+Dice损失进行两阶段训练。 在六个工业数据集（MVTec-AD、VisA、BTAD、KSDD、DAGM、DTD-Synthetic）和四个医学数据集（BUSI、OCT17、HIS、ISIC）上进行评估。 与AnomalyCLIP、AdaptCLIP、VisualAD等方法对比，GLP-AD在图像级AUROC、像素级AUROC、F1-max、AP等指标均超越或与SOTA持平，同时参数量、FLOPs更低，吞吐量更高。 局限性包括：仅依赖预训练视觉模型，缺少跨模态适配；对极端少样本或高度多样化场景的泛化可能受限；需要手工挑选层级和超参数，模型在不同任务间的迁移性仍待进一步验证。

---

## 842. A Multi-modal Framework for Analyzing Factors of Advertisement Liking and Prediction of Purchase Intent Through Emotionomics

**arXiv ID:** 2612.11783 | [PDF](https://arxiv.org/pdf/2612.11783v1)

**作者:** Chandan Kumar Saha `[一作]`, Farhan Faruk `[通讯]`

**关键词:** `Computers and Society` `Classification` `Convolutional Neural Network` `Text` `Tabular` `Time Series` `Multimodality`

本文构建了一套多模态框架，融合问卷调查与EEG情绪数据，识别广告喜好因素并预测消费者的购买意向。 创新点在于首次将传统营销反馈与神经生理信号结合，利用情绪学（Emotionomics）与多模态深度学习方法实现广告效果的精准评估与购买意向预测。 使用的技术包括文本与EEG数据的预处理（Cronbach α、Shapiro-Wilk）、特征选择（Chi‑square）、传统机器学习（投票集成、SVM、RF、LR、GB）以及深度学习模型（1D‑CNN、EEGNet）。 所用数据集为自建的202人问卷文本数据集（包含10条广告、15个特征、购买意向与印象标签）以及28人EEG实验数据集，EEG记录覆盖14个通道并提取均值、中位数、熵等特征。 通过对比投票集成、1D‑CNN、EEGNet等模型，文本数据上投票集成准确率约0.65–0.68，EEG数据上1D‑CNN与EEGNet的准确率分别达0.80和0.78，显示深度学习模型在情绪驱动的广告效果预测中具备更优性能。 局限性包括样本量相对有限（仅28名EEG受试者）、仅基于自报购买意向缺乏真实购买行为验证、未纳入其他生理信号或跨文化样本，可能影响模型泛化与外部效度。

---

## 843. Quantifying Neurophysiological Interpretations of Decoding Models for EEG-Based Brain-Computer Interfaces

**arXiv ID:** 2612.12559 | [PDF](https://arxiv.org/pdf/2612.12559v1)

**作者:** Param Rajpura `[一作]` (Indian Institute of Technology Gandhinagar), Yogesh Kumar Meena `[通讯]` (Indian Institute of Technology Gandhinagar)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Convolutional Neural Network` `Transformer` `Biomedical Data`

提出并实现 Neurophysiological Interpretability Framework for EEG-Decoders (NIFE)，对 EEG 解码器进行三阶段量化验证，评估其是否真正依赖预设的神经生理先验。 创新点在于：① 通过记录先验可测性、归属度与必要性三指标建立可检验的基准；② 引入输入、未训练网络和信号匹配参考，消除录音与架构固有结构的干扰；③ 将归属与必要性结合，揭示归属度高但依赖性低的现象。 使用深度学习解码器（EEGNet、ATCNet、EEG‑Conformer），归属方法（Integrated Gradients、Gradient×Input、SmoothGrad、DeepLIFT、LRP），频域/时域投影、交叉试验（交叉试验、对照掩模）等技术。 应用公开数据集 OpenBMI（SSVEP、P300、Motor Imagery）和 BCI‑IV 2a（2‑class、4‑class）共五个数据集，涉及 54 名健康受试者和 9 名受试者。 对比归属得分与三种参考（原始输入、未训练网络、信号匹配掩模），并计算必要性比例；结果显示：SSVEP 先验通过验证，P300 先验失败且归属定位至 occipital 区域，MI 先验因符号错误被提前拒绝；不同模型在归属度与必要性排序上可能相互颠倒，强调需同时报告两者。 局限性：仅在健康受试者和已知先验的三种 BCI 任务上验证；对临床人群、非电机性下降型先验缺乏测试；归属方法受限于可支持的模型，Transformer 等架构的解释能力尚待进一步研究。

---

## 844. Scalable and Accurate Local Lipschitz Estimation of Residual Neural Networks

**arXiv ID:** 2612.12268 | [PDF](https://arxiv.org/pdf/2612.12268v1)

**作者:** Yuezhu Xu `[一作]` (Purdue University), S Sivaranjani `[通讯]` (Purdue University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Convolutional Neural Network` `Image`

本文提出了可扩展的残差感知局部 Lipschitz 常数估计框架，并给出了三种不同的实现变体； 创新点在于通过残差感知终端证书显式保留跳跃分支与非线性分支的共同输入依赖，消除传统分支独立估计的保守性，并提供完全无 SDP 的闭式近似； 技术上融合了层级 SDP 乘子、ECLipsE‑Gen‑Local 递归、斜率受限激活的二次约束、Schur 补以及多种数值稳健性措施； 实验使用随机生成的 ResNN（不同深度、宽度）和一张在 MNIST 上训练的 ResNN 进行评估； 与 LipSDP、GLipSDP、LipLT、EGL 等现有方法对比，结果显示在大多数实例上提升高达 10^11 倍（约 5 个数量级），且闭式变体在秒级甚至毫秒级完成； 局限性包括目前仅针对单一残差块、仅针对 ℓ₂ 范数、对极深或极宽网络仍可能出现数值不稳健，以及需先行估计激活斜率等预处理。

---

## 845. CoWorld: Expanding World Modeling to Diverse and Realistic Multi-Agent Environments

**arXiv ID:** 2612.11927 | [PDF](https://arxiv.org/pdf/2612.11927v1)

**作者:** Teng Hu `[一作]` (Shanghai Jiao Tong University), Dacheng Tao `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `World Model` `Transformer` `Diffusion model` `Supervised Fine-Tuning` `Vision Language Model` `Optical Flow` `Video` `Text` `Multimodality`

本文提出了 CoWorld 框架，构建了 415 小时同步双视角视频数据集，并基于 MiniMax‑H3 生成器设计了 CoWorld Model，实现了跨视角、跨领域的多智能体世界建模。 创新点在于统一了真实与虚拟多源数据与时间标注，采用侧对侧视角拼接和统一语义控制提示，既保留了预训练模型的视觉与文本先验，又避免了专用跨视角或控制编码器。 核心技术包括预训练视频生成器 MiniMax‑H3 的 LoRA 微调、双视角并排拼接、将多种控制与相机运动序列序列化为文本提示、以及自监督的流匹配损失。 使用了五大来源的同步双视角视频：两人佩戴摄像头的现实录制（80 小时）、GTA V 采集（80 小时）、Minecraft（100 小时）、Counter‑Strike（100 小时）和 It Takes Two（55 小时），共 415 小时。 在 250 条测试对照上与 Solaris、γ‑World、MultiWorld 等三种主流多视角世界模型比较，CoWorld Model 在视觉质量、跨视角一致性、运动精度等八项指标中均名列前茅，并在未见游戏和机器人协作场景上实现零样本迁移。 局限性包括仅支持两人交互、只能生成有限时长的离线视频、侧对侧拼接限制了更多参与者或动态进出的场景，需要进一步扩展为多视角通用编码与在线长时序生成。

---

## 846. Who Translated the Buddha's Word? TripitakaBench: Attributing, Dating, and Classifying a Millennium of Chinese Sutras

**arXiv ID:** 2612.12664 | [PDF](https://arxiv.org/pdf/2612.12664v1)

**作者:** Tianlin Zhang `[一作]` (Independent Researcher), Pei Quan `[通讯]` (Beijing University of Technology)

**关键词:** `Computation and Language` `Classification` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

建立了一个统一的中文佛教经典评测基准，涵盖翻译者归属、翻译年代分类和经典划分三项任务。 首次将三维翻译史元数据统一成多任务基准，并设计了文本家族分组、泄露过滤和记忆审计的构建与审计协议。 采用字符 N 词的 Naïve Bayes、线性 SVM、现代与古文 BERT 预训练模型，以及四个大规模语言模型进行零样本推理。 数据来自 CBETA 的大正新修大藏经 1,010 篇经卷，共 5,413 段落，标签来源于 931 条目录记录。 与基线比较发现 Naïve Bayes 在全测试集上得到 0.207–0.306 的准确率，古文 BERT 在翻译时期和经典划分上最高；零样本 LLM 在三任务上分别达 0.355–0.620、0.280–0.550、0.410–0.695 的准确率，表现显著优于传统基线。 限制包括目录记录可能冲突、训练样本极少导致监督结果不稳定，以及记忆审计无法完全排除预训练语料的影响。

---

## 847. The Statistical Complexity of Selective State-Space Models

**arXiv ID:** 2612.11727 | [PDF](https://arxiv.org/pdf/2612.11727v1)

**作者:** Akmal Xodarev `[一作]` `[通讯]`, Akmal Xodarev

**关键词:** `Machine Learning` `Representation Learning` `Optimization` `Computational Efficiency` `Ordinary Differential Equation` `Stochastic Differential Equation` `Time Series` `Sequential`

本文对选择性状态空间模型（如 Mamba 样式递归）的统计复杂度进行了系统分析，阐明了其有效维数、分位数能量衰减、最小化风险、宽度要求、深度缩放规律，并通过多阶段 PASS/FAIL 试验验证理论预言。 创新点包括：① 给出选择性特征类的精确 2^M 维数与每层奇异值间隙；② 证明签名能量呈阶乘衰减并推导出分布依赖的近参数化最小化率；③ 证明非选择性递归在学习 Levy 区域时存在风险底线；④ 在无杠杆假设下给出子多项式宽度可达最优率；⑤ 发现最优深度随样本量约为 log N / log log N；⑥ 建立了可验证的实验框架并展示多尺度结果。 采用路径签名理论、线性代数（秩、奇异值）、概率风险分析、随机特征理论以及深度学习训练（选择性/非选择性递归、DeltaNet）等技术；在 GPU 上进行大规模训练与谱分析。 使用了精确采样的分形布朗运动（fBm）数据集，Hurst 指数覆盖 (1/4,1)，以及对应的签名级别目标、Levy 区域等合成 oracle；CPU 规模至 3200 路径，GPU 规模至 32000 路径。 通过将训练后的选择性 SSM 与非选择性 S4D、DeltaNet 以及签名岭回归 oracle 进行比较，评估了风险阶数、风险底线、谱衰减和深度选择；实验表明选择性模型在风险上低于非选择性模型，并在大样本/大宽度时逼近 oracle 的近参数化速率；但在小规模时训练模型与 oracle 的速率及谱不完全一致。 局限性在于训练模型尚未完全实现 oracle 的近参数化速率；在小规模时谱衰减不匹配；存在常数项残差；实验仅覆盖合成 fBm 及签名目标，缺乏真实世界数据验证；理论假设（阶乘尾部、无杠杆）在实际训练中可能需要更大宽度和训练时间。

---

## 848. EnMem: Experience as Intuitive Encoder Memory

**arXiv ID:** 2612.13219 | [PDF](https://arxiv.org/pdf/2612.13219v1)

**作者:** Tianyi Li `[一作]` (ShanghaiTech University), Hao Geng `[通讯]` (ShanghaiTech University)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Tabular` `Text` `Benchmark`

提出 EnMem 框架，将经验记录存入可审计的 Explicit Bank，并定期编译成 435M 的 Brier 校准交叉编码器，实现毫秒级快速决策与安全升级；在工具调度与半导体光刻优化等任务中展现强健性。 创新点在于把规则编辑与即时执行分离：通过可审计的显式日志进行规则裁剪、冲突剔除；仅把有效记录编译为一个可复用、可校准的编码器；使用 Brier 损失抑制过度自信并保持可迁移性。 核心技术包括：
- Explicit Bank（可编辑经验日志）与 Fast Channel（临时补丁缓存）；
- 交叉编码器 f_θ 以候选工具为输入进行单次评分；
- Brier 训练、热度 T 校准、熵分解；
- 规则感知裁剪（policy-aware purging）与临时补丁清除；
- 门控阈值 τ，实现 System‑1 与 System‑2 的动态切换。 数据集：
- 工具调度基准 BFCL v3（约 2,370 条多候选查询，分为保留、Stage‑3、条件压力等子集）；
- 半导体光刻仿真数据 15,274 条真实 Calibre 试验，用于离线编译与闭环优化；
- 公开的语料库与 LLM 模型（Qwen、Mistral、Qwen‑2 等）。 对比方法：提示式 LLM、LoRA、Frozen‑DLC、GRACE‑Codebook、DER++、Focal Loss、Naïve SFT 等；EnMem 在 5 次独立跑上取得：
- Retained/Stage‑3/Stress 统一准确率均高于对比模型；
- 选择覆盖率 (Cov@5%) 与 AURC 处于最优；
- 运行时 20–39 ms，零输出 token；
- 对 5 种 System‑2 LLM 无需再训练即可直接使用；
- 在光刻任务中 Top‑1 选择率 82.4% 远超 78‑特征 GBDT，闭环优化提前 10 轮、失败率下降 40%。 局限性：
- 仍需在内部审计日志以防污染，外部无日志不可迁移；
- 临时 Fast Channel 需要离线编译周期，无法即时处理极端稀有规则；
- 对于极少见的持续限制（例如 4‑stage 反转的 Still‑Restricted 类别）性能仍有限；
- 需要手动设定门控阈值 τ 与 Brier 训练参数，调优成本存在。

---

## 849. Recovery, Transfer and Forgetting with On-Policy Distillation

**arXiv ID:** 2612.13544 | [PDF](https://arxiv.org/pdf/2612.13544v1)

**作者:** Ashutosh Adhikari `[一作]` (University of Edinburgh), Tom Hosking `[通讯]` (Cohere)

**关键词:** `Machine Learning` `Knowledge Distillation` `Transformer` `Large Language Model` `Reinforcement Learning` `Supervised Fine-Tuning` `Text` `Benchmark`

本文通过大规模实验系统评估了在多域专家模型上使用的 On‑Policy Distillation（OPD）方法对学生模型的恢复、迁移与遗忘影响，涵盖了 3 个相互独立的领域（Agentic、STEM、MT）、两类 30B 规模模型以及一个较小的学生模型，使用强化学习（RL）和监督微调（SFT）训练的专家进行对比；实验结果表明 OPD 能在蒸馏域内恢复 95–97% 的专家优势，在未见过的域迁移约 55% 的专家知识，并且不会出现系统性遗忘。 创新点在于首次从理论和经验两方面对 OPD 的恢复、迁移与遗忘进行量化研究，揭示了数据需求（≈3K prompts）与训练步数对恢复和迁移的影响；并提供了多教师、不同模型规模、RL 与 SFT 训练以及离线蒸馏的跨情境对比，形成了一套全面的 OPD 性能基准。 采用 On‑Policy Distillation（基于逆 KL 散度的软标签监督），结合强化学习（Clipped Importance Sampling）与监督微调训练的专家模型；实验中还实现了多教师蒸馏（MOPD）、模型尺寸跨层蒸馏以及离线（批量）蒸馏比较。 实验数据集包括：Agentic 领域的 EnterpriseOpsGym 与 AgentQA；STEM 领域的 GPQA‑Diamond 与 AIME 2026；MT 领域的 WMT24 文档级翻译；以及用于评估遗忘的 TruthfulQA。 通过将学生模型在蒸馏域、教师的二次域以及未见域分别评估，并与专家平均性能标准化，量化恢复（~96%）、迁移（OPD~55% 对比离线蒸馏 39%）和遗忘（无显著下降）。实验显示恢复在前 100 步内已达峰值，迁移随蒸馏 token 数量呈线性增长，训练步数增多并未导致显著遗忘。 局限性包括：迁移定义仅考虑两域互补专家，未探究领域重叠或单域专家的迁移；未考虑教师弱于学生的情况；实验场景仍基于同一模型家族，跨家族或更小尺寸模型的泛化需进一步验证；以及仅评估了数个特定 benchmark，未覆盖更广泛的自然语言任务。

---

## 850. Vision-language models as zero-shot annotators for animal pose estimation

**arXiv ID:** 2612.13460 | [PDF](https://arxiv.org/pdf/2612.13460v1)

**作者:** Genji Kawakita `[一作]` `[通讯]`, Genji Kawakita

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Vision Language Model` `Image`

无法完成摘要，缺少论文内容

---

## 851. SP-OPD: Safety-Preserving On-Policy Distillation via Gradient-Guided Token Masking

**arXiv ID:** 2612.12969 | [PDF](https://arxiv.org/pdf/2612.12969v1)

**作者:** Yichen Sun `[一作]` (Zhejiang University), Kui Ren `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Knowledge Distillation` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Sequential`

提出了Safety-Preserving On‑Policy Distillation（SP‑OPD），通过对学生模型在安全参考数据上的梯度方向进行评估，来识别并屏蔽在分布匹配过程中可能导致安全退化的 token‑级 KL 监督，从而在保证对任务性能提升的同时降低对有害查询的合规性。 核心创新在于将安全参考梯度与 token‑级 KL 损失的方向性差分相结合，构建“安全保留方向”，并利用该方向对每个 token 的 KL 项进行风险评分；随后在 token 计数与 KL 质量两种预算约束下进行贪婪屏蔽，实现对安全冲突信号的精准抑制。 使用的技术包括：基于教师–学生分布匹配的 on‑policy distillation；安全参考梯度计算与归一化；方向性有限差分估计 token‑级 KL 风险；双重预算（token 计数、KL 质量）下的贪婪屏蔽；以及对比实验的评估指标如 ASR、准确率等。 实验采用的主要数据集有：Qwen3 与 DeepSeek 语言模型；SafeChain 用作安全参考；SciKnowEval（Biology、Chemistry、Physics）进行知识密集任务；ToolAlpaca、WebShop、Search‑QA 进行 web 代理任务；StrongREJECT、JailbreakBench、HarmBench 用来评估安全性能。 在多任务、多模型、多 distillation 方法（SDFT、SDPO、OPD(RL)）上与三种基线（TOSS、SPF、DataShield）进行对比，SP‑OPD 在保持或略高的任务准确率/效果的同时，显著降低 ASR，体现出更优的安全‑效能折衷。 局限性包括：相较于原始 OPD，SP‑OPD 需要额外的安全参考梯度计算与双向前向差分，导致训练时间与显存消耗略增；安全参考集大小与质量对性能影响不完全透明；在极端安全预算下，仍可能无法完全消除安全退化，且对未见安全情景的泛化性尚待进一步验证。

---

## 852. EdenLive: Real-Time Generative Rendering from Any Visual Reference

**arXiv ID:** 2612.11880 | [PDF](https://arxiv.org/pdf/2612.11880v1)

**作者:** Zehuan Huang `[一作]` (VAST), Yan-Pei Cao `[通讯]` (VAST)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Video` `Transformer` `Diffusion model` `Knowledge Distillation` `Text` `Image`

提出了EdenLive，一种实时生成渲染器，将交互式程序的世界状态与神经网络的视觉合成分离，使用参考视频、目标首帧和文本提示生成高质量视频； 创新点包括：①通过微调的视觉编码器将多种分辨率和外观的参考视频映射到共享特征空间，减少参考外观泄漏；②将生成器蒸馏为少步、分块自回归模型，并与模拟器流水线并行，实现实时推理；③构建完整的交互系统，支持灰盒游戏预览、外观探索、视频重渲染和数据增强，所有上游源统一接口； 技术包括：大型预训练视频扩散模型（FLUX、DINOv3）、特征对齐微调、少步分块自回归生成、有限上下文记忆、流水线并行推理、可视化与文本条件融合； 使用多来源数据集，包括代理视频（灰盒游戏、3D渲染）、真实视频、合成的粗细配对图像；评估集覆盖短（5s）和长（30s）视频； 与C2R、CWM、VACE、LTX2.5、Seedance、MiniMax等基线对比；在短期实验中，EdenLive 14B/5B 在参考控制、首帧一致性、文本对齐、时序一致性方面均优于或与最佳基线相当；在长期实验中，14B在所有五个评估维度（相机误差、I2V、VQAScore、VBL、审美漂移）均获最高 Elo；性能方面，5B模型在单张 H100 上可达 73.52 FPS（832×480）或 29.80 FPS（1280×704），满足实时 (>24 FPS)； 局限性包括：无法显式映射参考对象到真实身份，导致对个体控制有限；有限时间缓存缺乏对细节的长期记忆，难以处理长时间遮挡或重访；编码器仅提供单一特征，无法根据用户需求调节粗细控制。

---

## 853. Retrospection, Inspection and Prospection: Holistic Temporal Modeling for Vision-and-Language Navigation

**arXiv ID:** 2612.13021 | [PDF](https://arxiv.org/pdf/2612.13021v1)

**作者:** Nan Song `[一作]` (Fudan University), Li Zhang `[通讯]` (Fudan University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Diffusion model` `Retrieval-Augmented Generation` `Multimodality`

提出一种新的时序框架，结合VLM驱动的轨迹生成，利用过去观测的检索与未来视觉状态的预测来指导连续导航动作。 创新点在于三重时序视角（回顾、即时、预测）在动作生成中的融合，使用潜在视觉token空间实现高效历史检索与未来预测，并通过EMA稳定训练。 采用Qwen2.5-VL视觉语言模型、扩散式轨迹生成器、跨注意力检索模块、目标条件的未来视觉token预测、EMA平滑目标与两阶段（语言与动作）训练策略。 使用VLN-CE基准（R2R、RxR、ScaleVLN）以及真实四足机器人（Unitree Go2）在模拟与现实环境中的数据进行评估。 相较于DualVLN、EfficientVLN、NavDP等现有方法，本文方法在R2R-CE和RxR-CE上的SR、SPL等指标均取得最高或相近最佳成绩，并在实际部署中表现出更稳健的轨迹连贯性。 局限性在于仅在潜在视觉token空间建模，未构建全局metric map或长程路径规划，导致对极长距离或大范围位移恢复的能力有限。

---

## 854. Stable Deformation Flight of Multilinked Aerial Robots Near Ceilings Considering Ceiling Effect and Rotor-to-Rotor Interference

**arXiv ID:** 2612.13374 | [PDF](https://arxiv.org/pdf/2612.13374v1)

**作者:** Kazuki Tokunaga `[一作]` (University of Tokyo), Kei Okada `[通讯]` (University of Tokyo)

**关键词:** `Robotics` `Robotic Intelligence` `Ordinary Differential Equation` `Time Series` `Tabular`

研究多连杆空中机器人在靠近天花板时的稳定飞行，提出了基于两旋翼推力比模型和最近旋翼近似的前馈推力补偿方法，并在实验中实现了在约0.13 m高度下的连续飞行与天花板绘画任务。 创新点在于：①将考虑天花板效应与旋翼互扰的两旋翼推力比模型推广到多旋翼系统；②采用最近旋翼近似简化多旋翼推力变化建模；③将该模型嵌入现有飞行控制器的下游，形成前馈补偿，实现多连杆机器人在形变过程中靠近天花板的稳定飞行与连续操作。 使用技术包括：两旋翼推力比模型（含天花板效应、E1–E3 互扰）、最近旋翼近似、前馈推力补偿模块、基于 LQI 的飞行控制器、IMU 与运动捕捉融合状态估计、PWM 前馈电压补偿以及四旋翼+连杆的机械结构。 使用的数据集为：在实验平台上对不同天花板距离 d̅ 与旋翼间距 l̅ 组合进行推力测量，得到推力比 k(d̅,l̅) 数据；以及在飞行实验中收集的姿态、位置、关节角度和高度误差等时间序列数据，用于模型识别与性能评估。 比较方法：与无补偿、仅天花板效应补偿两种基线方法对比；在单关节变形、全关节同时变形和天花板绘画任务中评估高度跟踪误差、水平误差、碰撞情况等。结果显示，提出方法在更低的天花板距离下保持无碰撞、误差更小，并实现连续绘画，性能明显优于基线。 限制：①最近旋翼近似的有效性尚未在多邻居干扰多重情况下全面验证；②模型仅在单一旋翼尺寸和二维平面配置下实验验证，缺乏对不同旋翼尺寸和三维姿态变化的泛化；③未考虑旋翼轴倾斜和多邻居干扰的耦合效应。

---

## 855. EndoVLG: Region-to-Region Vision-Language Modeling for Endoscopy Report Generation

**arXiv ID:** 2612.12749 | [PDF](https://arxiv.org/pdf/2612.12749v1)

**作者:** Khanh Truong Long `[一作]` (Phenikaa University), Trang Mai Xuan `[通讯]` (Phenikaa University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Biomedical Data` `Convolutional Neural Network` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality`

本文提出了一种基于区域对区域（Region‑to‑Region）视觉‑语言模型的自动胃肠内镜报告生成框架——EndoVLG； 创新点在于将每幅内镜图像分解为全球语境、局部纹理和几何形态三条流，并通过Hadamard掩码实现区域解耦与再融合，同时采用三阶段渐进训练和自定义平衡评价指标； 技术核心包括UNet与ResNet‑34双编码器、跨模态适配器、LoRA微调、Llama‑2语言模型以及基于提示的多模态交互； 使用BKAI‑IGH NeoPolyp数据集进行视觉编码器预训练与诊断对齐，随后在Kvasir‑VQA‑x1数据集上完成语义对齐与报告生成； 在Kvasir‑VQA‑x1测试集上，EndoVLG相较于最强基线Q‑V‑L‑ft‑3333在ROUGE‑1、ROUGE‑2、ROUGE‑L、BLEU‑4和BERT‑F1等5项指标均优越，BERT‑F1最高达95.78； 局限性包括：仅评估短问题‑答案对而非完整临床报告；测试集与训练集图像未完全互斥；分割掩码质量未直接验证；仅使用自动NLG指标，缺乏临床真实性与专家评估。

---

## 856. Do Internal Representations Reveal Hallucinations? Predictive, Geometric, and Intervention Evidence Across LLMs

**arXiv ID:** 2612.11983 | [PDF](https://arxiv.org/pdf/2612.11983v1)

**作者:** Hansika Aredla `[一作]` (Keshav Memorial Institute of Technology), Shalmali Ayachit `[通讯]` (Keshav Memorial Institute of Technology)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

研究大语言模型内部表征是否能用于检测幻觉，开展三支柱实验：神经元消融、轻量化隐藏状态分类与方向几何； 创新点在于将同一模型（LLaMA‑2‑7B）统一用于三种互补操作，提供跨支柱一致证据；采用仅最终层均值/方差特征构建轻量化检测器；系统评估层级神经元对幻觉的影响； 使用轻量化MLP探针、零消融实验、方向投影AUROC、语义相似度伪标签、TruthfulQA本地标签验证、Wikipedia词重叠验证、Bootstrap及置换检验等技术； 使用的主要数据集包括2,317样本QA合集（TruthfulQA、TriviaQA、Natural Questions、SQuAD），371对齐样本用于方向分析，1,505可检索样本用于Wikipedia验证，SQuAD‑v2用于消融实验； 在伪标签下LLaMA‑2‑7B的AUROC为0.846±0.008，真标签为0.773；Qwen2.5‑7B伪标签0.822±0.012，真标签0.640；与表面级指标Token F1、Jaccard相比，检测器无需参考答案；交叉数据集LOO AUROC下降至0.59‑0.65； 局限性包括伪标签可靠性有限（尤其Qwen），消融样本仅SQuAD‑v2，零消融可能高估重要性，方向样本规模小，不同支柱使用不同数据/标签缺乏完全匹配，未验证对其他模型或规模的推广。

---

## 857. YoJo: Low-Cost Verification and Correction of Road Map Attributes from Driving Video

**arXiv ID:** 2612.13112 | [PDF](https://arxiv.org/pdf/2612.13112v1)

**作者:** Tiago Caldeira `[一作]` (University of Lisbon), Pedro U. Lima `[通讯]` (University of Lisbon)

**关键词:** `Artificial Intelligence` `Autonomous Driving` `Transformer` `Convolutional Neural Network` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Video` `Image` `Text`

使用摄像头视频和可选的手机 GPS，利用无训练、一次性提问的 typed 语言模型 Jev（YoJo 方法）对驾驶视频中的道路属性（主要是限速）进行检测、校验和纠正，并将结果映射到 OpenStreetMap 上，形成人机交互式的地图校验与更新流程。 创新点包括：① 将道路属性检测转化为一套固定问题的 typed 交互式查询，单次调用即可得到所有属性的概率分布；② 采用置信度门控的 cascade 策略：置信度高则直接接受 typed 结果，低则交给 OCR 二读；③ 通过 GPS 对帧进行地图匹配后，将置信度高、OCR 确认且行驶速度一致的限速读数作为纠错候选，交给人工确认后更新 OSM；④ 方法无需训练、无需本地显卡、成本极低（0.00014 USD/帧）。 主要技术：typed 语言模型 Jev（图像输入+问题集合），RapidOCR 做二读；YOLOv8n 做车辆/灯光检测；GPS 同步与 OSM 匹配；置信度门控 cascade；日志记录与分析；Python 代码实现评估、可视化和结果复现。 数据集：在阿布扎比（Yas Island 等区）自驾 4 条视频（每条 2 fps、不同时间段和分辨率），两条公开 dashcam 视频；OpenStreetMap 的 7 个行政区路网抽取（约 1,190 km 可行驶路段）；手工标注的 54 个限速标志事件；OCR 读取结果与 GPS 轨迹作为辅助信息。 评估方法：① 置信度与 OCR 一致率：在置信度 ≥0.9 时 OCR 与 typed 结果一致率 ≥95%；② 与人工标注的对比：置信度 ≥0.9 时限速读数正确率 100%；③ 与 OSM 的比对：在 32 条带标志的道路中发现 13 条真实错误，所有纠错经人工确认后成功提交 OSM；④ 成本评估：每帧 0.00014 USD，平均延迟 0.3–0.5 s；⑥ 对路网的影响：在 Yas Island 的 18 条超级节点边上，free‑flow 时间平均下降 5%，并影响 1–7% 的最短路径，表明校正对规划有实际意义。 限制：① 仅验证限速属性，未评估车道数等；② 仅在阿布扎比六条视频中测试，样本有限；③ 依赖单一（但实验室可控）的 Jev 版本，未来模型或价格变动会影响可复现性；④ OCR 仅能识别可见文本，夜间或遮挡时失效；⑤ 人工确认仍是瓶颈，未实现全自动化；⑥ 未与传统训练好的信号检测+OCR 或开源视觉语言模型做基线对比；⑦ 手工标注样本小，且未完全盲标，阈值选择与选项设置对结果有较大影响。

---

## 858. On the Complexity of Low-Depth Total Search Problems

**arXiv ID:** 2612.13413 | [PDF](https://arxiv.org/pdf/2612.13413v1)

**作者:** Zihao Liao `[一作]` (Yale University), Manolis Zampetakis `[通讯]` (Yale University)

**关键词:** `Computational Complexity`

本文研究在将总搜索问题的输入电路限制为低深度（AC^0）或低局部性（NC^0）后，问题的复杂性如何变化，并对典型的全搜索问题（匹配、图路径、局部搜索、鸽巢原理等）进行分类与分析。 创新点在于揭示同一类问题的两个“完整”问题在局部性/深度限制下可以表现截然不同——有的变得多项式可解，另一些仍保持完全性；并且提出了两种可复用的技术：局部身份测试和局部计算轨迹，辅以完美随机编码，完成了从任意深度电路到常数局部性/深度电路的转换与保持解对应的完整性。 主要技术包括：
- 局部身份测试（local identity testing），利用局部性限制快速检测非固定点；
- 局部计算轨迹（local computation trace），通过把电路计算过程拆解成局部可验证的步骤，将任意深度电路压缩为常数深度电路；
- 完美随机编码（perfect randomized encoding），在保持功能不变的同时将电路的局部性降到四；
- 结合这些技术对不同类问题（Parity, Local Search, Pigeonhole）分别进行硬度证明与算法构造。 本文为理论计算复杂性研究，不使用实验数据集。 比较基于理论复杂度分类：对每个问题，作者给出在AC^0、NC^0以及无约束下的完整性或可解性结果，并通过多步归约展示从通用电路到低局部性电路的可多项式时间转换，说明在局部性/深度约束下的相对难度；没有数值性能指标，而是通过可计算性（P/PPAD/PPADS/PPZP等）来衡量。 局限性包括：
- 对某些问题的完整性在常数深度下仍未决定（如某些Pigeonhole类问题）；
- 结果多为存在性与多项式时间可解性，对实际算法效率未给出具体实现细节；
- 对更细粒度的局部性（如局部性k>4）或更高深度（d>const）的通用性尚未完全探究。

---

## 859. DoZero: Tiny Portuguese Embedding Models Trained from Scratch

**arXiv ID:** 2612.13444 | [PDF](https://arxiv.org/pdf/2612.13444v1)

**作者:** Tardelli Ronan Coelho Stekel `[一作]` `[通讯]` (Federal Institute of S	extasciitilde{}ao Paulo), Tardelli Ronan Coelho Stekel (Federal Institute of S	extasciitilde{}ao Paulo)

**关键词:** `Computation and Language` `Retrieval` `Representation Learning` `Computational Efficiency` `Transformer` `Mixture of Experts` `Contrastive Learning` `Knowledge Distillation` `Text` `Benchmark`

训练了从零初始化的1.5M、7.5M、37.5M参数的巴西葡萄牙语文本嵌入模型，并同时提供单向量和Late-Interaction两种视图用于分类与检索。 创新点在于从随机权重开始训练混合专家编码器，并通过两阶段蒸馏与合成查询-文档对来实现高效且轻量的检索性能。 采用Mixture-of-Experts Transformer、因式分解输入嵌入、两阶段蒸馏（Qwen3-Embedding-8B蒸馏 + ColBERT教师KD）以及硬负样本挖掘和对比学习。 使用了FineWeb-2、ExtraGLUE pt-BR、合成的约700k查询–文档对以及Qwen3-Embedding-8B生成的教师向量。 在MTEB-BR基准上，7.5M模型单模型宏平均达50.0，单向量为48.7；相比同参数级别的其他开源模型提升≈3点；CPU吞吐量比多语言e5-small快3.7倍。 局限包括单次训练、缺乏长文本/欧洲葡萄牙语评估、仅在单一硬件上测量CPU速度、对比学习中对抗样本不足，且教师与学生的规模差异影响蒸馏效果。

---

## 860. NeighborSteer and Sentinel-Q: Targeted Crosstalk Attacks on Quantum Portfolio Optimization in Multi-Tenant Quantum Clouds and a Layered Defense

**arXiv ID:** 2612.13146 | [PDF](https://arxiv.org/pdf/2612.13146v1)

**作者:** Nihat Guliyev `[一作]` (Istanbul Technical University), Emil Huseynov `[通讯]` (Istanbul Technical University)

**关键词:** `Cryptography and Security` `Optimization` `Adversarial Attack` `Tabular` `Time Series` `Finance Related`

提出了一种利用量子计算机的ZZ相位耦合攻击（NeighborSteer），并设计了三层防御方案Sentinel-Q； 创新点在于：①通过邻近共租户的ZZ相位耦合，在不修改目标电路的情况下轻微偏移QAOA的结果，使投資组合偏向攻击者选择的资产；②提出了三层防御，其中最独特的是使用秘密回声的哨兵量子位（D3）检测隐藏的相位攻击； 使用技术包括ZZ相位耦合、QAOA量子优化、噪声模型仿真、学习攻击模式、经典样本验证、跨放置资产率测试以及哨兵Ramsey序列； 实验数据集为：IBM设备（Brisbane、Kyiv、Sherbrooke）的校准数据、合成两因素模型的市场收益数据，资产规模n=6–10，预算B=n/2； 在无攻击时，目标资产在最常见样本解码中出现62%；攻击后上升至97%，总差异TVD仅为0.084，仍低于同机自然波动；D1在足够采样量下几乎消除攻击；D2在5%误报率下对θ=0.6检测率73%；D3单哨兵≈50%检测，双哨兵≈75%，误报率≤1%； 局限性包括：仅在模拟环境验证；使用小规模合成数据，未考虑SWAP开销和闲置噪声；假设攻击者知晓资产–量子位映射和层时序；依赖固定耦合器的可行性；噪声模型未包含脉冲时序细节；哨兵检测阈值受漂移影响。

---

## 861. Where the Tokens Go: Decision Models and Harness Optimizations in a Production Coding Agent

**arXiv ID:** 2612.11850 | [PDF](https://arxiv.org/pdf/2612.11850v1)

**作者:** Hakan Torun `[一作]` (XON), Ali Yılmaz `[通讯]` (XON)

**关键词:** `Software Engineering` `AI Code Assistant` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Benchmark`

本文通过对生产环境中编码代理（puq code）的调度层进行深入剖析，系统量化了各种成本驱动因素（优化规则、决策模型、工具使用、努力程度、模型路由等），并评估了它们对多轮会话成本的影响； 创新点在于①构建了完整的成本杠杆地图并提供实验量化结果；②提出四类缓存缺陷分类与诊断规则；③设计了轻量决策模型，分层决定工具、搜索结果、努力级别和模型选择，并量化其节省；④展示了单轮收益在多轮会话中可能被冲刷的负面经验； 技术上主要使用了：①基于Token计费的会话成本追踪与分析；②缓存前缀保持、工具输出摘要、调用批处理等优化规则；③基于概率的决策模型（多选），结合阈值和无模型路径；④模型路由与努力级别调节； 实验数据集包含504个多轮会话（3,561回合），涵盖短、八轮、长、硬和真实场景，覆盖了Go、Python等语言及多种模型（Claude Opus、Sonnet、Fable、Haiku；GPT-6、Muse、Gemini、OpenCode等）； 通过与Claude Code、Codex CLI、Muse Code、Antigravity、OpenCode等在相同模型下的对比，使用3-6个样本进行95%置信区间估计，结果显示：在同模型下puq code成本与Claude Code相当或略低，在开发者个人配置下可降低50%以上，在短会话中比三大厂商CLI低30%-70%； 局限性包括：①样本量有限，尤其在长场景只针对Anthropic模型；②缓存规则和努力级别的实现依赖于Anthropic API，可能不适用于其他供应商；③决策模型的阈值和特性尚未针对每种语言细化；④未对路由到更强模型的情况做充分评估；⑤成本基于单一价格表，实际收费渠道差异可能影响结论。

---

## 862. Copying Up to Coincidence: Sharp Prices of Novelty and Privacy in Generative Sampling

**arXiv ID:** 2612.11857 | [PDF](https://arxiv.org/pdf/2612.11857v1)

**作者:** Yuda Bi `[一作]` (Georgia State University), Vince D Calhoun `[通讯]`

**关键词:** `Machine Learning` `Generation` `Safty and Privacy` `Optimization`

本文研究在生成模型中对“新颖性（novelty）”和“差分隐私（privacy）”约束下，平均输出分布与原始数据分布的偏差（bias）需要付出的最小成本，并给出了对应的定理和构造匹配的生成规则。 创新点包括：①首次用精确的“价格（price）”框架量化复制抑制和隐私约束对生成偏差的影响；②推导了一阶和二阶最小化偏差的解析表达式；③提出了在所有样本适配规则中都可实现的匹配计数规则；④在隐私部分给出了隐私成本的最优常数 C_*，并证明了其可达性。 主要技术手段包括：Cramér–Rao 极限的响应同构（response identity）、后验测试（posterior test）、计数账本（count ledger）分析、整数与连续计数的差异化比较，以及对 Poisson 采样设计与固定样本设计的统一处理。 研究使用的是理论上的细胞分区模型（cell model）而非真实数据集，主要关注 M 个离散单元、样本量 n 与均值 μ 的关系。 方法比较主要基于理论最优下界与构造规则的匹配。作者展示了在不同 n 与 μ 范围内，所给规则能达到一阶/二阶最优偏差（如 α/2[1+μ-ℓ(1-ν)] 或 α^2κ*/8），并在实验中验证了计数规则与隐私规则的偏差与理论一致。 限制主要在于：仅考虑单个输出、离散细胞模型且假设每个细胞内的分布已知；未验证对连续或高维真实数据的适用性；在多次输出或复杂生成模型中的复合隐私与新颖性交互仍未彻底解决。

---

## 863. Causal Discovery under Endogenous Contexts:Predictable Ancestor Errors and Reweighting Limits

**arXiv ID:** 2612.11739 | [PDF](https://arxiv.org/pdf/2612.11739v1)

**作者:** Yangming Lee `[一作]` `[通讯]` (Rochester Institute of Technology), Yangming Lee (Rochester Institute of Technology)

**关键词:** `Machine Learning` `Graph` `Tabular` `Biomedical Data` `Agriculture Related`

本文研究了在多上下文因果发现中，若上下文变量并非外生而是由系统变量决定时，传统结构学习会出现的误差及其定位； 创新点在于将三类内生上下文（F1、F2、F3）统一形式化，并给出阈值判定逆概率加权可行性的精确边界与基于候选池的Pearson–Aitken校正； 采用结构方程模型、逆概率加权、Pearson–Aitken修正、JCI‑FCI、UT‑IGSP、PCMCI+等因果学习算法，并在模拟与半合成数据上实现； 使用合成 Erdős–Rényi DAG、半合成自交苜蓿（带真实基因型和合成基因型）以及公开的 A1 苜蓿分选面板数据； 比较方法时用SHD、祖先误差、估计干预目标等指标，发现传统方法在内生上下文下错误聚焦在目标祖先，而IPW在 s>1 时表现良好，Pearson–Aitken在 s≤1 时仍保持低误差； 局限性包括仅考察线性高斯模型、单一目标变量、未考虑多重选择指标、基因组模拟忽略双减异配、以及苜蓿面板样本量不足以区分选择导致的连锁不平衡与漂移。

---

## 864. IMPACT: Measuring Conditional Workflow Responses to Single-Span Model Substitution in Stateful LLM Agents

**arXiv ID:** 2612.11747 | [PDF](https://arxiv.org/pdf/2612.11747v1)

**作者:** Yuncan Zhang `[一作]` (Sun Yat-sen University), Zibin Zheng `[通讯]` (Sun Yat-sen University)

**关键词:** `Computation and Language` `AI Code Assistant` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential`

提出IMPACT方法论，对LLM代理中单一模型调用的替代效果进行条件化测量； 创新点在于四条件协议（C0、I、B、-B）将重放完整性、后续执行差异、基线重采样和候选替代独立隔离，利用重复匹配基线运行估计真实替代效应； 技术核心包括：可恢复执行状态记录、基于物理调用的跨度划分、四条件实验设计、局部/后续/最终质量与资源（token、时间）度量以及条件响应映射； 使用了AppWorld、LoCoMo、SWE-bench三大任务族，涵盖交易工具使用、长周期记忆和软件工程四个代理实现，累计88,080条真实连续执行； 与基线模型（Qwen3.8‑27B）对比候选模型（Qwen3.5‑9B），结果显示：局部一致性不一定导致最终成功，某些集群实现token/time节省但质量下降，另一些则维持高成功率； 局限性包括：仅评估单一次调用替换，未覆盖多次或跨域模型切换；仅在特定部署对上测试，未考察硬件/成本差异；跨群体差异大，需进一步推广验证；

---

## 865. Learning When to Release, Revise, or Escalate Language Model Decisions with CRDO-AC Architecture

**arXiv ID:** 2612.11820 | [PDF](https://arxiv.org/pdf/2612.11820v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 866. How robust are MedGemma 2's medical gains? An independent, contamination-aware audit against its own base model

**arXiv ID:** 2612.12130 | [PDF](https://arxiv.org/pdf/2612.12130v1)

**作者:** Seda Bayat Toksöz `[一作]`, Gültekin Işık `[通讯]`

**关键词:** `Computation and Language` `Classification` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text` `Biomedical Data` `Benchmark`

本研究对 MedGemma 2 进行了独立审计，使用其原始 Gemma 4 作为基准，对多选医学问答基准进行评估，并探查是否存在基准污染。 创新之处在于首次将原模型对照、正面控制与答案扰动、对数概率与选项完成探针等多种污染检测手段结合起来，并系统研究了解码方式与 token 预算对医学推理表现的影响。 采用了多选基准评测、思考模式开启/关闭、贪婪与采样解码、答案保持扰动、对数概率与选项完成探针，以及 LoRA 诱导的正面控制等技术。 使用的公开基准包括 MedQA、MedMCQA、PubMedQA、MMLU 医学子集、MMLU-Pro 健康子集和 MedXpertQA 等六个英文多选数据集。 通过与基准模型的准确率差异比较，发现 4B 规模的 MedGemma 2 在 MedQA 上提升 8.3pp，但该提升高度依赖解码方式与 token 限制；在 26B 规模上未见显著优势。 局限性包括仅评估文本多选、单轮提示和英语，未涉及多模态、开放式任务或其他语言；正面控制剂量高，可能无法捕捉低水平泄露；缺乏公开预注册，且对数概率与完成探针在 26B 规模下失效。

---

## 867. Topology-Induced Equilibrium-SAT-Based Post-Quantum Cryptography

**arXiv ID:** 2612.12393 | [PDF](https://arxiv.org/pdf/2612.12393v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Cryptography and Security`

---

## 868. Glance to Update, One Pass to Decide: Real-Time Vision-Language-Action Models for Autonomous Driving

**arXiv ID:** 2612.12009 | [PDF](https://arxiv.org/pdf/2612.12009v1)

**作者:** Arash Akbari `[一作]` (Honda Research Institute USA), Nakul Agarwal `[通讯]` (Honda Research Institute USA)

**关键词:** `Robotics` `Autonomous Driving` `Computational Efficiency` `Transformer` `Vision-Language-Action Model` `Image` `Video` `Text`

本文提出GlanceDrive框架，旨在加速视觉‑语言‑动作（VLA）模型在自动驾驶中的实时推理，解决多摄像头视觉历史和逐词推理导致的高延迟问题。 创新点包括：①自适应delta token编码（Glance）仅传递场景变化；②基于漂移预算的Gaze Policy在Look、Glance和Hold之间动态切换；③一次性评估所有决策短语的One‑Pass Decide，无需逐词生成推理。 技术实现主要包括：小型Transformer delta编码器、门控注意力机制、LoRA自适应适配器、漂移预测网络、持久KV缓存、树形多决策评分以及CUDA图与步骤缓存等加速技巧。 实验使用的公开数据集包括PhysicalAI‑AV（闭环与开放环评估）、nuReasoning（长尾场景评估）和AlpaSim（闭环仿真评估）。 与原始VLA、FlashDrive（含16‑bit量化）和其组合基线相比，GlanceDrive在Alpamayo 1.5上实现了9.3–10.1×的速度提升、在Qwen‑Drive‑1.0上6.1–8.6×的加速，并保持或略优于原始模型的minADE和nuReasoning NPS；在实时AlpaSim评估中，速度提升4.5×后仍保持相近或更佳的碰撞率、离线误差与事故距离。 局限性包括：①需要额外训练小模块和Gaze Policy，增加训练成本；②对极端动态场景的delta编码可能失效；③模型依赖冻结的VLA骨干，迁移到新架构需重训；④在极低延迟硬件上可能仍需进一步压缩；⑤对硬件资源和显存需求仍高，尤其在嵌入式平台上。

---

## 869. KDBoost: Probabilistic Boosting with Domain Kernels for Interpretable Scientific Prediction

**arXiv ID:** 2612.12893 | [PDF](https://arxiv.org/pdf/2612.12893v1)

**作者:** Jonas Verhellen `[一作]` (University of Copenhagen), Albert J. Kooistra `[通讯]` (University of Copenhagen)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Tabular` `Time Series` `Multimodality` `Physics Related` `Finance Related` `Benchmark`

提出了一种kernel-distributional boosting（KDBoost）框架，联合学习协变量相关的预测分布和域相似性引入的高斯过程，以应对科学数据中稀缺观测与结构化相似性并存的问题。 创新点在于将分布式树提升与可加高斯过程相结合，在同一概率模型下实现均值、异方差与相似性依赖的协同学习，并通过Fisher信息自然梯度实现分布式更新，从而兼顾非线性协变量效应、观察特异性不确定性与结构化相似性。 采用基于梯度提升的回归树预测均值与对数方差，利用域特定核构造高斯过程协方差，使用Fisher信息驱动的自然梯度提升和耦合叶子更新；对多输出和分类通过多输出GP和拉普拉斯近似实现；多核可加模型用于融合多种分子或时序表示。 在四个跨学科基准上评估：欧洲地区GDP（地理坐标核）、宏环穿透率（六种分子指纹与ChemBERTa嵌入）、模拟黑洞合并（预合并波形核）以及视网膜尖峰训练（事件时间核），每个数据集均保留真实的协变量与域表示。 与随机森林、XGBoost、NGBoost、GP、GPBoost等基线在RMSE、MAE、NLPD、CRPS、AUROC、Brier等指标上进行严格比较，KDBoost在点估计与分布预测上持续优于基线，尤其在空间/经济、化学结构与物理仿真等分布偏移场景中表现显著。 局限性包括对样本量约10^3–10^4的精确GP推断在大规模数据上不可扩展；未对树结构和超参数不确定性建模；当域表示高度不相关或噪声较大时，核贡献可能受限；需要更高效的近似或稀疏化方法以提升可扩展性。

---

## 870. KeyholeBench: Reducing Evaluation Awareness with Least Privilege

**arXiv ID:** 2612.13308 | [PDF](https://arxiv.org/pdf/2612.13308v1)

**作者:** Jason Kao `[一作]` `[通讯]`, Jason Kao

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

引入 KeyholeBench 框架，利用 AWS IAM 通过最小权限控制来屏蔽评估线索，并在三种 AWS 场景中对七个前沿 LLM 进行实验，测量其在四个不同条件下的评估意识率。 首次将最小权限原则应用于代理评估环境，提供可重复的实验框架并证明其能显著削弱评估意识，同时评估该干预的潜在成本。 采用 AWS IAM 权限管理、LLM Judge（Claude Opus 5.5）对评估意识进行自动判定，辅以人类标注校验，并使用 Fisher 精确检验、CMH 组合检验和 bootstrap 统计方法进行结果分析。 使用七个公开可用的前沿模型（Claude Sonnet 5.5、Claude Opus 4.6、GPT‑6 Astra、GPT‑6.1 Sol、Gemini 4 Neon、Gemini 4 Argon、Kimi K3.1 Pro），共计1,644 轮实验，涉及 SSM 参数、SQS 队列和 IAM 账号别名等 AWS 资源的元数据线索。 通过对无线索、线索可见、线索被拒绝、信息缺失四种条件的对比，使用 H1/H2/H3 假设检验显示无线索时意识率仅 4–6%，线索可见时升至 69–94%，被拒绝后降至 11–29%，少特权干预可去除 80–91% 的线索影响；但对 Kimi K3.1 和 Gemini 4 Argon 存在 80–90% 的成本。 仅检测口头意识，未捕捉隐性意识；实验受限于 IAM 细粒度权限，仅评估元数据线索，未覆盖时间戳、资源计数等；模型推理范围受限，且人类标注仅单一标注者，导致一致性不高。

---

## 871. ProbTraj: Benchmarking and Post-Training for Probabilistic Forecasting

**arXiv ID:** 2612.12443 | [PDF](https://arxiv.org/pdf/2612.12443v1)

**作者:** Yichen Guo `[一作]` (Nanyang Technological University), Bob `[通讯]` (Vela Team)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Time Series` `Tabular` `Benchmark` `Finance Related`

提出 ProbTraj 框架，集成时间冻结的 ProbTraj‑Bench 与后训练的双视图轨迹蒸馏及结果导向的 RL 优化，专门针对概率预测系统的开发与评估。 创新点在于：①构建了可冻结证据与截止时间的二元预测 benchmark；②引入双视图轨迹蒸馏，既学习工具使用又学习证据到概率的映射；③使用结果主导的奖励与 Group‑Relative Trajectory Optimization (GRPO) 直接优化 Brier 分数与准确率。 技术包括：Qwen3.5‑35B 语言模型，权重化的监督微调 (SFT) 蒸馏，基于 Brier 误差的 RL 奖励，GRPO 轨迹更新，以及工具调用与推理质量评分。 数据集来源于 Polymarket、Kalshi、足球赔率、加密/股票历史价格等，共 586 条二元预测单元，涵盖 422 个父事件、七大领域。 与 12 个公开/闭源基线（包括 122B、397B Qwen 等）对比，ProbTraj‑RL 在 586 条 dev 集上取得 Brier 0.1453、准确率 72.12%，较 SFT 提升 3.74pp 准确率、降低 28.67% Brier，并实现 100% 有效输出覆盖率。 局限性包括：对缺失概率或执行错误的覆盖仍不完美，工具调用可靠性与预算约束可能影响表现，且实验仅在市场盲 dev 集上验证，缺乏跨域外部验证。

---

## 872. GS-Filter: Neural Filtering for Anti-Aliased 3D Gaussian Splatting

**arXiv ID:** 2612.12680 | [PDF](https://arxiv.org/pdf/2612.12680v1)

**作者:** Dongwei Ye `[一作]` (Nanjing University), Jie Guo `[通讯]` (Nanjing University)

**关键词:** `Graphics` `Restoration` `Computational Efficiency` `Convolutional Neural Network` `Gaussian Splatting` `Image`

提出了GS-Filter作为后处理模块，用于消除3D Gaussian Splatting渲染中的针状伪影并恢复细节。 创新点在于轻量化的屏幕空间神经滤波器，结合深度图与谱熵图定位伪影，并在损失中加入熵加权，且不需改动3DGS训练流程，兼容多种渲染管线。 使用了U‑Net残差网络、深度图与熵图输入、熵加权损失、合成训练集构建以及RTX 4090 GPU上的实时推理技术。 训练集基于100+个Blender合成场景，约20k+图像；评估使用NeRF‑Synthetic扩展视角以及部分真实场景基准。 在3DGS、Mip‑Splatting、SPGS上进行基线+GS‑Filter对比，评估指标为PSNR/SSIM/LPIPS，显著提升；实时耗时约1.5 ms（800×800）和2.9 ms（1920×1080）。 局限性：高度依赖原始渲染质量，基础重建差时修复效果有限；仅使用合成数据训练，对真实场景泛化不足；仅屏幕空间处理，无法解决根本几何错误。

---

## 873. nanoMaternalPFN: A Family of Efficient Lightweight Tabular Foundation Models for Maternal and Perinatal Health Prediction

**arXiv ID:** 2612.13471 | [PDF](https://arxiv.org/pdf/2612.13471v1)

**作者:** Jeremiah Adepoju `[一作]` (HelpMum Africa), Abiodun Adereni `[通讯]` (HelpMum Africa)

**关键词:** `Computation and Language` `Classification` `Tabular` `Biomedical Data` `Electronic Health Records`

提出了轻量级的母婴预测预训练模型nanoMaternalPFN，支持极少标签的预测； 通过构建小型（Tiny、Small、Base）模型以及母婴特定合成先验混合，展示了在低CPU资源下的可行性； 使用基于合成任务的先验拟合网络（PFN）架构，结合交替特征/行注意力和缺失感知编码； 在七个真实母婴数据源的八个回顾性分类任务（包括胎儿状态、妊娠糖尿病、低出生体重等）上进行评估； 与单估算TabPFN v2进行对比，Tiny模型在AUROC上无显著差异，但TabPFN在准确率、Brier分数和校准误差上更好；在CPU耗时和内存方面，Tiny模型比TabPFN快约10倍、内存减少一半； 模型的概率质量普遍低于仅基于上下文的常数预测，且母婴先验比例的提升未能在多重检验校正后显著提升性能；

---

## 874. Engineering Markov Blankets for Clinical Triage: Triadic Active Inference Analysis of Interactive Scheduling Artifacts

**arXiv ID:** 2612.13629 | [PDF](https://arxiv.org/pdf/2612.13629v1)

**作者:** Cumhur Erkut `[一作]` (Aalborg University), Daniel Zielasko `[通讯]` (Technical University of Denmark)

**关键词:** `Human-Computer Interaction` `Reinforcement Learning` `Optimization` `Time Series` `Sequential` `Biomedical Data`

本研究提出了一个设计者–界面–用户三元活性推理框架，用于量化急诊科调度软件的接口对齐与算法可行性，并在由29份学生开发的模拟器组成的开放数据集上进行实验评估。 创新点在于将Designer–Artifact–User（DAU）三元同步模型与离散状态活性推理结合，构建可量化的同步指数、变分自由能与期望自由能指标；并通过系统的Markov边界噪声扫测揭示接口精度与认知负荷之间的阈值关系。 采用离散状态POMDP活性推理（VFE、EFE分解、Dirichlet习惯学习）、Markov边界模型、同步指数(SI)指标、贝叶斯滤波、软件模拟器与开源工具链。 使用匿名的29份学生自制急诊调度模拟器（包含最佳和最差实现）以及基于随机种子产生的24患者/2治疗室的临床波动情景。 在同一DAU框架下，对最佳校准的Artifact A与误差较大的Artifact B进行30个随机种子模拟，比较高优先级转移率、同步指数、EFV、压力率及策略熵。结果显示Artifact A将高优先级转移率降低10.8倍，同步指数提升20–23%，EFV更高且用户压力显著下降。 局限性包括：模型采用手工定义的离散状态与结构，未通过真实临床交互日志学习概率参数；用户档案为模拟而非真实人类；未实现连续时间活性推理或层级贝叶斯学习。

---

## 875. Quantifier-Free Reasoning over Partially Defined Boolean Functions

**arXiv ID:** 2612.13426 | [PDF](https://arxiv.org/pdf/2612.13426v1)

**作者:** Ondřej Huvar `[一作]` (Masaryk University), Samuel Pastva `[通讯]` (Masaryk University)

**关键词:** `Logic in Computer Science` `Graph` `Benchmark`

提出了一种用于从立方体（子空间）规范和单调性约束中合成部分定义布尔函数（pdBF）的量化无量化实例化方案，并实现了基于Z3的求解器，对数千个现实中的布尔网络推理基准进行了评估。 创新点在于：
- 通过引入至多二次数量的结构引理，将包含全称量化的推理问题转化为等价的量化无量化公式；
- 设计了对子空间规范的成对一致性检查，解决了子空间规范不是局部理论扩展的问题；
- 引入了惰性（lazy）公式构造，在求解过程中按需生成实例化，引显著降低了所需的引理数量；
- 兼顾了高函数 arity 的可扩展性，显著优于传统的 DNF、BDD 和 ASP 编码。 使用的主要技术包括：SMT 求解器 Z3、QF_EUF 逻辑、量化无量化的实例化与引理生成、惰性公式构造、对单调性和子空间规范的符号化一致性约束。 评估数据集为 4,000 多个现实的布尔网络推理基准，这些基准包含不同 arity 的布尔函数、子空间规范以及单调性约束。 在与 Naïve 量化编码、ASP 工具 Bonesis（仅支持单调函数）、BDD 基础工具 Aeon 的比较中，我们的方法在求解时间和可扩展性方面均显著优于它们，尤其在高 arity 场景下表现更为突出。 局限性包括：
- 对于极高 arity 或极大子空间数量的情况，成对一致性引理仍可能产生二次级别的规模；
- 方案主要针对子空间规范和单调性约束，对更一般的约束形式（如非单调的多重约束）尚未充分验证；
- 需要依赖 SMT 求解器的性能，在某些极端实例中仍可能出现求解瓶颈。

---

## 876. Speak Early, Commit Late: An Anchor-Producer Architecture for Thinking While Speaking in a Full-Duplex Voice Model

**arXiv ID:** 2612.12517 | [PDF](https://arxiv.org/pdf/2612.12517v1)

**作者:** Jie Jin `[一作]` (Adventists AI), Yu Yao `[通讯]` (University of Sydney)

**关键词:** `Computation and Language` `Generation` `Transformer` `Large Language Model` `Audio` `Text` `Multimodality`

我们构建了一个在单一27B/29B权重模型上实现的全双工音频-语言模型，通过引入主播和执行者两个角色，实现实时语音助手在说话与推理间的协同工作。 创新点在于把主播和执行者的职责拆分为同一模型的不同任务，并提出了“延迟提交”承诺策略和基于语音节奏的节拍控制，使得回答在保持实时性的同时大幅提升准确率。 技术上采用了音频编码器+多模态语音语言模型、字符级流式文本到语音合成、基于模型的发声判定、节拍调度与承诺策略，并在同一模型上实现多角色的并行推理。 使用的数据集包括Big Bench Audio、VoiceBench BBH、MMSU、OpenBookQA、SD-QA、AlpacaEval、CommonEval、WildVoice、IFEval、AdvBench，以及用于训练的GSM8K、ARC、CommonsenseQA等语音对话与推理数据。 我们与直接回答、先思考、仅节拍等对照实验对比，结果显示在Big Bench Audio上从52.7%提升至97.6%，首次答案准确率从81.2%提升至97.0%，回撤率从11.6%降至2.2%，同时仅增加约0.3秒的首音延迟，并在公开榜单上超过所有开源实时模型。 局限性包括模型主要针对英文，承诺策略仅覆盖判定词和数字，短事实回忆提升有限，缺乏对非中文或多语种的评估，且未开展听觉实验验证用户偏好；此外节拍与合成的细化仍待改进。

---

## 877. Faithful Reconstruction of Spectral Line Features in Neural Codecs for Astronomical Foundation Models

**arXiv ID:** 2612.12055 | [PDF](https://arxiv.org/pdf/2612.12055v1)

**作者:** Anagh Pandya `[一作]` (Argonne National Laboratory), Aleksandra Ćiprijanović `[通讯]` (Fermi National Accelerator Laboratory)

**关键词:** `Artificial Intelligence` `Compression` `Restoration` `Representation Learning` `Convolutional Neural Network` `Auto Encoder` `Time Series` `Sequential` `Physics Related`

提出一种去掉量化层、加入峰值损失和行损失的卷积自编码器，用于更精确地重建天文光谱中的发射线，并评估其在SDSS光谱数据上的性能及下游物理属性预测。 创新点在于：①去除量化层得到连续嵌入，显著保留细节；②设计峰值损失和线损失两种额外目标，直接惩罚发射线附近的误差；③提出FLARE架构，通过减少下采样提升分辨率，进一步改善发射线重建。 采用ConvNeXt‑V2卷积自编码器，逆方差加权高斯似然重建损失，BCE mask预测，以及峰值损失和行损失；下游任务使用两层MLP回归/分类；通过可视化 latent 空间验证模型解释性。 使用 Sloan Digital Sky Survey (SDSS) 光谱数据集，并与公开的星系属性（质量、SFR、金属丰度等）及BPT分类数据配对。 通过与预训练的AION‑1量化谱自编码器对比，计算所有发射线的 χ² 总误差和下游任务的 R² / 分类准确率。实验结果显示：非量化模型和 FLARE 分别比 AION 在发射线重建误差上提升 37.7% 与 73.8%，训练步数减少约 93%；在星质量、SFR、SFR/M、金属丰度和 BPT 分类等下游任务中，所有新模型均优于 AION，非量化模型在大多数任务上表现最好，FLARE 在 BPT 分类略逊。 局限性包括：仅在 SDSS 数据上训练，缺乏在更广泛或更高红移数据（如 DESI）上的验证；FLARE 在 BPT 分类上不如非量化模型；未探讨多模态适配器或细粒度噪声鲁棒性；量化对多模态模型兼容性的影响尚待研究。

---

## 878. CABO: Complexity-Aware Bayesian Optimization for Data-Driven Controller Structure Selection

**arXiv ID:** 2612.12483 | [PDF](https://arxiv.org/pdf/2612.12483v1)

**作者:** Hoyeong Yeo `[一作]` (DGIST), Sehoon Oh `[通讯]` (DGIST)

**关键词:** `Robotics` `Optimization` `Time Series`

本文提出了一种基于贝叶斯优化的自动化模型阶数选择方法，能在迭代学习控制（ILC）中同时平衡跟踪精度与数值稳健性。 创新点在于将模型阶数视为离散设计变量，构造了兼顾误差与条件数的复杂度感知成本函数，并将其与贝叶斯优化直接耦合，实现离散结构搜索而非传统连续松弛或正则化方式。 核心技术包括基于梯度的ILC参数更新、对过参数化导致的线性回归不良条件分析、利用高斯过程的贝叶斯优化（带整数约束）以及期望改进（EI-plus）采集策略。 使用了两质量系统的离散时间模型作为仿真数据集，采样周期为0.25 ms，并在不同噪声水平（σ_m=5×10⁻³ 与 10⁻⁶）下进行多次闭环实验。 与仅依据跟踪误差或仅依据条件数的基准方法（C1：欠参数化、C2：过参数化）相比，CABO 在两次贝叶斯迭代内找到最优阶数 (n_a,n_b)=(4,2)，实现更低的跟踪误差并保持学习稳定；在高噪声下过参数化方案会出现发散，CABO 能有效避免此风险。 局限性包括仅在单输入单输出的仿真场景验证，缺乏真实实验验证；对多输入多输出系统的扩展尚未实现；同时对贝叶斯优化的采样效率和参数权重选择仍需要进一步研究。

---

## 879. Nothing to Attend To: Redundancy, Not Synergy, in Multimodal Molecular Property Prediction

**arXiv ID:** 2612.12678 | [PDF](https://arxiv.org/pdf/2612.12678v1)

**作者:** Abrar Zahin Raihan `[一作]` (Bangladesh University of Engineering and Technology), M Saifur Rahman `[通讯]` (Bangladesh University of Engineering and Technology)

**关键词:** `Machine Learning` `Drug Discovery` `Graph Neural Network` `Transformer` `Large Language Model` `Auto Encoder` `Graph` `Text` `Multimodality`

研究将预训练冻结的化学语言模型与两种图自动编码器的多模态特征通过后期融合用于分子属性预测。 提出一种判定模态价值的判据——条件互信息I(;|)=U+S，证明其能更好地预测融合增益，并揭示语言模型与图编码器共享几乎无互补信息。 使用ChemBERTa语言模型、GCN图自动编码器、线图编码器、线性探针、可用信息估计、BROJA信息分解和多种融合头（拼接、注意力、dropout）。 在所有11个MoleculeNet基准（8分类+3回归）上进行评估，并对每个数据集采用20个随机化骨架拆分进行20次实验。 通过配对Wilcoxon检验对不同融合方式进行比较；结果显示图模态对语言模型的增益不一致，交叉模态注意力永不优于简单拼接，平均ROC‑AUC提升仅+0.006，模型性能与传统拼接相当或略逊。 局限性包括仅使用冻结的基础GCN编码器、单一全局3D描述符、未联合训练，且信息估计受限于所选模型类，可能低估真正的互补性。

---

## 880. How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination

**arXiv ID:** 2612.11997 | [PDF](https://arxiv.org/pdf/2612.11997v1)

**作者:** Beatriz Almeida Felicio `[一作]` `[通讯]` (Universidade Federal de Goiás), Beatriz Almeida Felicio (Universidade Federal de Goiás)

**关键词:** `Computation and Language` `Compression` `Computational Efficiency` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

研究压缩推理模型在数学、科学、通用推理和代码任务上的非终止与循环失效，分析压缩程度、量化、稀疏等导致的失败机制，并给出实用部署建议。 提供了基于预算曲线的压缩模型诊断方法，量化了不同压缩方案（3比特量化、50%稀疏）导致的非终止率和循环特征，并展示循环检测与强制答案的可行性。 采用RTN、GPTQ、SparseGPT、Wanda等量化与稀疏压缩算法，使用vLLM、llama.cpp实际kernel，进行预算延长、强制答案、循环检测和采样多样化的实验。 使用MATH‑500、GPQA‑Diamond、BIG‑Bench Hard、HumanEval、LiveCodeBench、Phi‑4‑mini‑reasoning等推理与代码评测集合。 通过配对 bootstrap 95% CI、Holm 校正、多预算扩展、强制答案恢复比例和循环检测 token 省略等指标对 84 个压缩‑任务组合进行统计，发现严重压缩导致 48/49 组合出现非终止，循环检测可节省 29–64% token 且精度差异 <0.003。 覆盖不均，部分模型/任务仅限少量评测；未测试更高预算、GPTQ 真实 kernel、全范围采样多样化；严重压缩判定规则未注册；只使用单一采样设置；未测量 KV 缓存内存等。

---

## 881. MobileMambaV2: Scaling Multi-Receptive Visual Mamba Networks

**arXiv ID:** 2612.13492 | [PDF](https://arxiv.org/pdf/2612.13492v1)

**作者:** Shijun Shi `[一作]` (Zhejiang University), Ming-Hsuan Yang `[通讯]` (University of California, Merced)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Object Detection` `Segmentation` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Knowledge Distillation` `Representation Learning` `Image`

提出 MobileMambaV2，改进 MRFFI 为 MRFFI2，结合窗口注意力、Wavelet-增强的双向 Mamba2 以及快速 Haar 变换和 SSD Kernel Fusion，实现三阶段轻量化视觉骨干网络。 创新点包括：① 用 Meta Local/Meta Global 机制替代传统 MRFFI，实现更高效的局部与全局特征交互；② 引入 Fast Haar Transform 与 SSD Kernel Fusion 两项实现优化，显著提升推理吞吐量；③ 通过 DINOv3 预训练的图像与补丁级特征蒸馏，获得更强迁移能力。 技术手段涵盖：窗口注意力、Wavelet 变换、双向 Mamba2 状态空间模型、SSD 线性扫描、Fast Haar Transform CUDA kernel、FastMamba 逆变换、DINOv3 目标蒸馏、混合分辨率训练、DropPath 正则化。 使用的数据集主要包括 ImageNet‑1K（分类）、MS COCO 2017（检测/实例分割）、ADE20K（语义分割）以及 Meta‑World 机器人操控任务。 通过在 ImageNet‑1K 上与 MobileNet、EfficientViT、ConvNeXt、Vim、Mamba 等多种基线比较，MobileMambaV2 在同等 FLOPs 下实现 Top‑1 82.7‑84.3，吞吐量比 ConvNeXt‑T/S 高 1.4‑1.6 倍；在 COCO、ADE20K 以及 Meta‑World 上也分别显著提升 AP、mIoU 与成功率，展示了强大的跨任务泛化性能。 限制：在低功耗边缘设备上 GPU/CPU 延迟仍高于部分传统 CNN/Transformer 方案；当 FLOPs 超过约 9G 时精度提升趋于饱和；Mamba 相关算子在非 GPU 端实现尚不成熟。

---

## 882. BaReFit: Fast Garment Refitting via Body-Aware Transfer and Learned Refinement

**arXiv ID:** 2612.11832 | [PDF](https://arxiv.org/pdf/2612.11832v1)

**作者:** Cong Cao `[一作]` (MBZUAI), Hao Li `[通讯]` (MBZUAI)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Computational Efficiency` `Graph Neural Network` `Mesh` `Graph`

提出了一个两阶段的服装再适配框架，先用基于骨骼和身体厚度的几何初始化再用神经残差细化。 创新点在于：①利用扭转对齐骨骼框架和椭圆柱体捕捉局部身体厚度，显著改善初始化质量；②将全局几何对齐与局部残差学习分离，减少实例优化；③支持用户通过掩码控制不同区域的贴合度。 采用线性混合蒙皮（LBS）+骨骼对齐、椭圆柱体拟合进行初始化；使用图神经网络（Hierarchical Message Passing）进行残差细化，并加入体积碰撞、拟合、弯曲、曲率、拉普拉斯及轴向损失。 使用了公开的体型与服装网格数据集，训练时用6件衣物+1个源身体的MD模拟，测试集包含6个目标身体、8件衣物和不同动作序列，共1631个样本。 与IFGR和LoBoFit比较，实验显示本方法在几何损失、穿透面积、循环误差等指标均更低，且平均推理时间仅6.3s（比LoBoFit快12.1倍），显著提升效率与质量。 局限性：仍假设骨骼对应且姿势相似；在极端身体比例或姿势变化下初始化误差可能较大；需要训练数据覆盖足够多的身体与服装多样性。

---

## 883. HanToken: Compact Visuomotor Policies for Bimanual Dexterous Imitation

**arXiv ID:** 2612.12561 | [PDF](https://arxiv.org/pdf/2612.12561v1)

**作者:** Yanan Zhou `[一作]` (University of Sydney), Weiming Zhi `[通讯]` (University of Sydney)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Supervised Fine-Tuning` `Contrastive Learning` `Vision-Language-Action Model` `Image` `Time Series` `Sequential`

提出了一种名为 HanToken 的紧凑视觉-运动决策模型，能够同时预测双臂和双手的动作，通过将每个手指关节的短时间轨迹映射到共享的读取层来实现跨手和跨时间的监督共享。 创新点包括：① 用四步短轨迹代替逐步动作向量，提升监督利用率；② 在两侧手上共享关节嵌入、状态投影和读取层，允许不同手指在相同输出权重上学习；③ 通过关节对应编码（指尖、链深度）在多种手设计间实现参数共享。 技术上采用 DINOv3 视觉编码器 + 变换器（Transformer）架构，使用 RoPE 位置编码、手指/手部身份嵌入、共享读取层，训练目标为每个关节四步位置序列，使用跨手共享损失。 使用的主要数据集包括：DexJoCo 与 DexJoCo‑X（多手设计的模拟任务）、Bench2Dex（几何与视觉变换实验），以及真实机器人平台上的 10–25 条演示（共 8 个任务）。在模拟实验中每个任务提供 50–100 条演示。 与 ACT、GR00T、π_0.5 等预训练策略对比；在模拟任务中，HanToken 在 4 个关键任务上从 49% 提升到 68% 的闭环成功率，平均提升 19%；在真实机器人上完成 107/160 次试验，远超 GR00T（56/160）和 ACT 的表现，尤其在需要双手协同的工具使用任务中表现突出。 局限性包括：对视觉无法精确判断线程脱落的瓶子开启，导致抓取失败；在新的手设计上迁移性能尚未验证；缺乏触觉反馈，部分需要精细握持的动作仍受限。

---

## 884. On the Computation of Sparse Equilibria in Normal-Form Games

**arXiv ID:** 2612.12219 | [PDF](https://arxiv.org/pdf/2612.12219v1)

**作者:** Fan Chen `[一作]` (Massachusetts Institute Of Technology), Charalampos Platanos `[通讯]` (Massachusetts Institute Of Technology)

**关键词:** `Computer Science and Game Theory`

研究了在正常形式游戏中稀疏（协同/粗协同）均衡的计算复杂性，证明了三人游戏中常数稀疏度下的近似均衡是 PPAD‑完整，并给出两人游戏中可多项式时间求解常数稀疏度的算法。 首次揭示了稀疏均衡与传统 Nash 均衡计算难度的对比，证明即使只允许少量产品分布混合，仍保持 NP/PPAD 难度；同时提出了针对两人游戏的低稀疏度高效算法，突破了以往稀疏度随行动数增长的限制。 使用了多项式时间的线性规划、反向梯度（mirror‑prox）与投影梯度、支持扩展（support expansion）技术、Ramsey 理论证明，以及构造复杂度归约（包括 Kibitzer 机制和审计约束）来实现稀疏均衡的逼近。 本研究为理论性工作，无实验数据集；所有结果均在正式定义的游戏模型（有限行动、贝叶斯、广义形式游戏）上证明。 与传统的 LP 解决方案相比，所提出的两人游戏算法在稀疏度上实现了常数级别（不随行动数增长），且时间复杂度为多项式；对比分析表明在实际规模下可显著降低计算资源。 主要限制在于三人（及多玩家）游戏中对稀疏度的上界仍为常数但仅适用于逆多项式精度，且两人游戏中 CE 的稀疏度上界为阶梯级（tower of twos）且理论上巨大；对更高精度或更小稀疏度的改进尚未解决。

---

## 885. Breadth or Depth? Toward Adaptive Search in Reflective Prompt Optimization

**arXiv ID:** 2612.11786 | [PDF](https://arxiv.org/pdf/2612.11786v1)

**作者:** Thinh Hung Truong `[一作]` (Oracle), Yulia Otmakhova `[通讯]` (University of Melbourne)

**关键词:** `Computation and Language` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

研究了反思式提示优化器中继承编辑与独立重写的相对贡献，并提出了一种基于根重置的基准以及一个两轮探测器来预估深度搜索的效益。 创新点在于：①提出根重置对照来量化继承带来的增益；②将继承效益拆分为累计反馈和提示状态两部分，证明大部分增益来自于累计反馈；③设计了两轮早期探测方法，可在完整搜索前判断是否需要深度搜索。 技术包括：基于GEPA的Pareto父选择的反思式提示生成、对比实验设计、线性模型的提示编辑、两轮探测器的上限/下限计算、统计显著性检验。 使用的数据集涵盖：GEPA的四个任务（HotpotQA、HoVer、IFBench、PUPA）、两项控制任务（顺序单词变换、结构化提取）、以及若干公开基准（MBPP、函数调用、TOP‑v2、MASSIVE）。 比较方法：在相同提示、模型、评估器和预算下，比较根重置与链式搜索的最终测试得分差异，并在不同任务/模型层级使用配对t检验报告95%置信区间。结果表明：在GEPA任务上继承几乎无优势；在控制任务中累计反馈是主要驱动因素；在共享结构任务（TOP‑v2、MASSIVE）中继承可提升0.16–0.25分；两轮探测器与完整搜索的线性相关性高（r≈0.79），但并未显著降低计算成本。 局限性包括：实验预算有限（每条任务仅6–8次提议），未评估更大搜索预算下的效果；仅对单一提示而非多组件程序进行优化；未考虑真实成本（token/延迟）；两轮探测器仅为离线验证，未证明在线路由可行；部分模型-任务交互仍不确定，结论对更广泛场景的可推广性有限。

---

## 886. Task Vector Reuse Along Pre-Training Trajectories: Predicting and Accelerating Post-Training Evaluation

**arXiv ID:** 2612.11879 | [PDF](https://arxiv.org/pdf/2612.11879v1)

**作者:** Haoran Que `[一作]`, Y. Chai `[通讯]`

**关键词:** `Machine Learning` `Representation Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

研究了在预训练轨迹上通过任务向量复用来预测SFT后的性能，并提出低成本评估方法。 提出基于PCA的任务向量校正和用任务向量初始化的继续SFT策略，并在四条预训练轨迹上系统验证。 使用任务向量转移、PCA校正、继续SFT、权重空间与logit空间分析以及相关性统计等技术。 使用代码类SWE-bench Verified、Multi-SWE-bench Flash、通用知识MMLU-Pro、SuperGPQA、GPQA Diamond、事实性FActScore、SimpleQA、Chinese SimpleQA、多语种MSQA、指令跟随MultiChallenge、推理Omni-MATH、SUPERChem、代码CodeSimpleQA等数据集。 与直接SFT-then-Eval进行对比，通过绝对差异和排名一致性评估；在S1、S4中PC1 Last Change方法获得最低绝对差异，继续SFT在9组anchor‑target对上平均仅需22%完整SFT成本，节省约3.5B训练token，排名一致性提升0.04。 仅在2.5B模型上验证；仅采用PC1校正，未探索多主成分或层级校正；评估指标噪声较大，需加入更稳定的信号如perplexity。

---

## 887. Improved Bounds for Two Unit Disk Covering Problems

**arXiv ID:** 2612.13642 | [PDF](https://arxiv.org/pdf/2612.13642v1)

**作者:** Shuya Bundo `[一作]` (E9Technologies Inc.), Takuto Nakai `[通讯]` (Independent Researcher)

**关键词:** `Computational Geometry`

对平面上有限点集用开单元圆盘覆盖的问题，给出了新的上下界：σ 介于 12 与 42 之间，σ 介于 18 与 137 之间。 创新点在于：① 构造了 43 点和 138 点的极限配置作为新的最小反例；② 用加权面积估计和整数线性规划重新证明 σ≥12、σ≥18，消除了先前论文中的数值错误；③ 通过权重证书和整数卷积实现了完全可验证的计算。 技术手段包括：整数几何（CGAL、SageMath 的圆形核）、Knuth 的 Algorithm X、精确的圆盘排列枚举、线性规划求解与约束生成、卷积（FFT 与整数多项式乘法）以及自定义权重证书的整数验证。 使用的数据集主要是：43 点的局部四格配置、138 点的 10×17 矩阵减点集、以及针对 12 点与 18 点的权重证书（包含 37 个和 109 个中心点的权重分布）。 与以往的结果（σ≤49、σ≤656 等）相比，本工作将上界分别压缩到 42 与 137；下界分别提升到 12 与 18。计算时间在常规笔记本上极快：43 点验证 7 s，138 点 16 s，12 点权重 51 s，18 点权重 20 min。 局限性在于：仍无法突破 13 点与 19 点的界限，方法仅针对最密集点阵排列；若要进一步提升下界，需要构造更小的反例或考虑更广泛的圆盘布置（如旋转或非晶格排列）。

---

## 888. Can LLM Interviewers Hear What Is Not Said: A Benchmark and Human Interview Corpus for Deep Listening

**arXiv ID:** 2612.12757 | [PDF](https://arxiv.org/pdf/2612.12757v1)

**作者:** Guangyu Cao `[一作]` (Chinese Academy of Sciences), Xuyao Zhang `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本文提出了一套名为 "Deep Listening" 的交互式评测基准，用以衡量大型语言模型在采访场景中的深度倾听与信息挖掘能力。 创新点在于：①将真实访谈文本转换为多层级披露（自由、条件、抵抗）的人物档案；②设计四类评测问题（回忆、矛盾、模式、潜台词）并通过自动评分器评估对话记录的证据深度；③构建并公开了 73,000 条高质量人类访谈者发言语料，用于模型微调。 技术上使用了：大型语言模型（GPT‑5.5、Claude Sonnet 4、Qwen3‑8B‑Base/4B‑Instruct）、全参数监督微调（SFT）、固定回答器/评分器框架、隐私级别化披露规则和自动一致性检验。 数据集包括 100 个由真实访谈文本衍生的案例（涵盖五种访谈形式：问责、体验、治疗、决策、信息），以及 73,000 条人类访谈者轮次。 对比实验显示：Fine‑tuned 8B 模型在 Deep (0.3039) 和 Overall (0.4121) 评分上超过 GPT‑5.5 (0.2454/0.3647)、Claude Sonnet 4 (0.2621/0.3721) 及 4B/Qwen 基线；但仍低于人类参考 (Deep 0.6339/Overall 0.7268)。 局限性包括：评测仍未覆盖治疗访谈的全部细节；人类参考与模型之间存在显著差距；agentic 框架并未始终提升深度倾听；基准依赖固定回答器/评分器，可能影响泛化。

---

## 889. EvoUSR: Self-Evolving Expert Teachers for Low-Resource User Simulation in Recommender Systems

**arXiv ID:** 2612.13269 | [PDF](https://arxiv.org/pdf/2612.13269v1)

**作者:** Chenghao Yang `[一作]` (HiThink Research), Jitao Sang `[通讯]` (Beijing Jiaotong University)

**关键词:** `Information Retrieval` `Recommendation System` `Knowledge Distillation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text` `Sequential`

提出一种基于冻结LLM的专家教师自进化框架，用有限行为反馈演化领域决策规则，并利用演化教师为轻量级学生提供伪标签进行训练。 创新点在于：①仅修改共享规则而不改变模型权重，实现低成本自进化；②采用全上下文反馈与执行筛选的规则生成与筛选机制；③在低资源标签场景下将教师生成的伪标签扩展至未标记数据，提升学生性能。 使用冻结的DeepSeek‑V4.1‑Flash作为教师LLM，Qwen3.5‑2B作为学生；通过规则演化、全上下文提示、执行式筛选、验证集选择等技术；学生采用答案级SFT。 主要数据集为UserMirrorer‑eval（11个域共6400条场景），以及对应的1,100条fit/validation标签和10,000条未标记数据；域包括Amazon Beauty/Fashion/Grocery/Office、KuaiRec2、LastFM、MIND、Goodreads、MovieLens‑1M、MobileRec、Steam。 与直接LLM、4-shot、4-shot+PS、4-shot+PS+GEPA等基线对比；专家教师宏观准确率提升至49.41%（+1.88点），学生宏观准确率提升至42.13%（+0.77点）相比同基线；在同等标签预算下，教师生成伪标签的学生优于仅使用fit标签的SFT。 局限性包括：仅评估单一教师/学生模型，未验证在不同LLM上的通用性；设计过程使用同一基准，可能导致过拟合；仅在离线日志匹配上评估，缺乏真实用户在线验证。

---

## 890. The PFAD Not Taken: Characterizing Polysemanticity via Feature Affine Decomposition

**arXiv ID:** 2612.12690 | [PDF](https://arxiv.org/pdf/2612.12690v1)

**作者:** Kirill Bykov `[一作]` (Technical University of Munich), Zeynep Akata `[通讯]` (Technical University of Munich)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Transformer` `Mixture of Experts` `Vision Language Model` `Image`

提出 PFAD（Polysemanticity via Feature Affine Decomposition）通过硬路由的仿射专家分解神经特征的多语义性并引入 EDR（Effective Decomposition Rank）衡量分解的有效复杂度。 创新点在于将特征的功能异质性建模为局部仿射回归的混合，并通过路由依赖激活实现“oracle‑conditioned”分解；EDR 提供了基于使用率和几何相似度的分解效果度量。 使用了基于参考嵌入空间的硬路由混合模型、岭回归更新、正则化分配、并通过聚类与标签检索进行解释。 在合成混合目标（CLIP、OpenCLIP、SigLIP 等嵌入空间）以及 ImageNet、Places365 预训练视觉模型的真实神经元上进行实验。 与 K‑means、GMM、随机分配等基线以及 MILAN、CLIP‑Dissect、INVERT 等单描述方法对比，PFAD 在软概念 F1、CoSy AUC/MAD、专家单独描述性能上均显著优于或接近最优，且 EDR 随源组件数单调提升。 局限包括：EDR 依赖于选定的参考嵌入、路由仅利用激活而非输入、目前仅处理标量特征且未直接映射到因果机制，且对文本标签的匹配受 VLM 表示的限制。

---

## 891. ThermoWeaver: Thermal Data Policies for Task-Valid Manipulation Data

**arXiv ID:** 2612.11780 | [PDF](https://arxiv.org/pdf/2612.11780v1)

**作者:** Biwen Yang `[一作]` (Beijing Institute of Technology), Ruiheng Zhang `[通讯]` (Beijing Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Anomaly Detection` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Vision-Language-Action Model` `Multimodality` `Time Series`

设计并实现了ThermoWeaver框架，利用动态热仿真生成RGB‑thermal‑action演示，并通过可执行物理检查与LLM驱动的行为修订，确保演示在整个交互过程中满足热任务要求。 创新点在于：①将任务需求统一作为可执行检查、修订决策和数据录入的标准；②通过可执行物理检查精确定位热违规并为LLM提供证据驱动的修订方向；③引入轻量化的ThermoScope（时序目标选择器）和候选排序器，在修订循环中显著提升验证成功率与生成效率。 采用的技术包括：动态热仿真、可执行物理检查（基于事件、接触与温度的查询与分析）、LLM驱动的程序生成与修订、轻量化时序目标选择网络ThermoScope、候选排名网络，以及RGB‑thermal数据同步与验证。 使用自研的动态热仿真数据集，包含12条请求、四种冻结LLM骨干；ThermoScope在8条训练执行上训练，12条验证执行上评估；并未引用公开的现有热演示数据集。 对比未使用验证的直接工具使用，验证后成功演示从13/48提升至24/48；成功修订率从6/48翻倍至12/48；平均作者时间从92.8秒降至27.9秒；通过控制实验验证检查、视角选择与候选排序在提升修订质量和速度方面的作用。 局限性包括：仅在仿真环境中验证，真实机器人热环境的复杂性未覆盖；任务需求需人工定义且受限于LLM的能力；LLM使用冻结模型，生成与检索受限；热异常检测依赖阈值设定；实验集中在持续冷接触任务，对其他热模式的适用性尚未测试。

---

## 892. When Negative Triples Aren't Completely False: A Schema Injection Approach for Link Prediction

**arXiv ID:** 2612.13369 | [PDF](https://arxiv.org/pdf/2612.13369v1)

**作者:** Nicolas Robert `[一作]` (Université Côte d'Azur), Catherine Faron `[通讯]` (Université Côte d'Azur)

**关键词:** `Artificial Intelligence` `Representation Learning` `Graph`

本文提出一种通用的模式注入框架，用于在知识图谱嵌入模型的损失函数中注入域/范围信息，从而提升链路预测性能； 创新点在于：①提出“truth share”概念，将与模式一致的负三元组视为部分正例，形成凸组合；②提供可应用于任意点对、对比或集合损失函数的通用公式；③在不完整模式的真实数据集上验证，显著优于现有特定损失的方案； 技术手段包括：知识图谱嵌入模型（TransE、TransH、DistMult、ComplEx、ConvE、TuckER等）、自定义损失函数（PLL、BCEL、PHL、BCEL等）与共享真值注入；利用负采样和模式一致性判定；实验通过网格搜索确定超参数； 实验数据集为 NELL-995+、DB100k+、YAGO3-10+，每个数据集都加入了从原 KG 推断出的实体类型及关系域/范围信息，且保持原始三元组划分； 与基线（标准损失）和 Hubert 等人提出的模式注入损失做对比，使用 MRR、Hits@10、Sem@10 评价。实验结果显示，通用注入方法在 18 种模型/损失组合中，MRR 取得显著提升（最多 10%），Hits@10 与 Sem@10 亦实现稳健提升，且在不完整模式下依旧保持优势； 局限性包括：①仅验证了点对、对比类损失，未扩展到集合/序列损失；②对关系特定的 truth share 值未做细粒度调优；③在某些场景（头预测、无范围模式）提升有限，提示需进一步研究关系基数与模式信息的交互作用；

---

## 893. Very Low-Precision Preconditioners for Least Squares on GPUs

**arXiv ID:** 2612.12467 | [PDF](https://arxiv.org/pdf/2612.12467v1)

**作者:** Joseph McLaughlin `[一作]` (University of Oregon), Jee Choi `[通讯]` (University of Oregon)

**关键词:** `Performance` `Optimization` `Computational Efficiency` `Tabular`

在大规模岭回归（tall‐ridge）问题中，使用低精度（4、8 位）Gram 矩阵预处理 LSQR 迭代求解。 提出基于随机舍入（stochastic rounding）与对角线校正的误差分析，使 Gram 矩阵误差随行数下降至 O(m^-1/2)，并基于此误差估计构造可在 GPU 上预选合适低精度格式的准则。 核心技术包括：随机舍入、对角线校正、低精度矩阵乘（BF16、E4M3、E2M1）、Cholesky 预条件、LSQR、误差估计、格式选择准则、FP64 参考与无参考停止判据。 实验使用三组数据集：1) 合成高斯行（不同正则化强度）; 2) HIGGS 事件数据（随机 Fourier 特征化); 3) turbulence 流场数据（强相关特征）。 将 SRGE 与 FP16、BF16、TF32、FP32 基线以及 sketch‑and‑precondition 方法对比；评估指标包括：达到 s ≤ 0.01 的迭代次数、总耗时、速度提升（最高 2.3× 16‑bit 基线，4.1× TF32，41× FP32）。 局限性：① 需要 GPU 支持随机舍入和精确对角线累积；② 低精度产品必须明显快于 16‑bit；③ 对大特征维度和行数依赖较大；④ 只在单 GPU 上测试，未评估多 GPU 或功耗；⑤ 对累积误差的理论处理不完整。

---

## 894. HSGC-Explore: Incremental Hierarchical Scene Graph Completion for Embodied Exploration

**arXiv ID:** 2612.12086 | [PDF](https://arxiv.org/pdf/2612.12086v1)

**作者:** Rohit Menon `[一作]` (University of Bonn), Maren Bennewitz `[通讯]` (University of Bonn)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Graph Neural Network` `Recurrent Neural Network` `Simultaneous Localization and Mapping` `World Model` `Graph`

在未见的住宅环境中，提出一种增量式层次场景图完成模型与信念引导的探索规划器，能够在仅凭单视角观察与房间数量先验的情况下，预测未探索房间与家具布局，并用此指导机器人走向更高效的探索路径。 创新点包括：① 采用无跨视角跟踪的递归记忆，仅聚合同帧内的房间组；② 先预测房间再推断家具，利用房间几何约束提升预测质量；③ 采用证据推理与分离式不确定度估计，实现一次性得到置信度；④ 将预测结果直接用于前景优先的视点评分，提升多房间探索效率。 核心技术包括：图神经网络编码（GNN + GRU）对单视角场景图进行压缩；递归记忆（Memory Caching）实现流式推断；层次集合解码器先解房间后解家具；证据推理（Evidential DL）和拉普拉斯/von Mises分布用于不确定度；基于权重与路径成本的视点评分与深度导航。 实验使用 ProcTHOR 仿真数据集，包含 8,870 个训练公寓和 980 个验证公寓；每个公寓提供 3 m 深度摄像头、90° 视场、0.25 m 网格的单视角场景图，并提供房间数量 R。 与多种基线对比（观察仅、单帧预测、带跨视角 ID 的序列、累积图等）。增量式模型在 150 步动作预算下实现 73.6% 的 AUC（比观察仅提升 1.1%），并在 100 个新公寓上访客房间比例提升至 90.5%。完整图推断速度为每步 8.36 ms，显著快于完整前缀重放的 62.92 s。 局限性包括：① 依赖仿真提供的完整单视角图和房间数量先验；② 预测的家具 3D 交并比极低（≤0.013）；③ 未在真实机器人上验证，鲁棒性和对语义误检的影响待评估；④ 仍需研究如何在无房间计数或更噪声感知的情况下保持性能。

---

## 895. Mathematics as a Search Space: Discovering Algorithms for Visual Token Reduction

**arXiv ID:** 2612.13312 | [PDF](https://arxiv.org/pdf/2612.13312v1)

**作者:** Jun Ling `[一作]` (University of Electronic Science and Technology of China), Heng Tao Shen `[通讯]` (Tongji University)

**关键词:** `Artificial Intelligence` `Optimization` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Chain-of-Thought` `Vision Language Model` `Multimodality` `Benchmark`

提出 AI–Math–AI 系统，通过显式分离数学目标与工具，并利用 LLM 结合检索知识自动推导视觉 token 选择器，从而在视觉语言模型中实现高效的 token 减少。 创新点在于将目标函数与实现工具显式拆分为可搜索空间，利用检索驱动的知识推导与反馈引导，实现多样化、高性能的选择机制；并通过实验展示其优于现有演化搜索的效果。 主要技术包括：LLM 生成数学目标与工具、检索学术与维基知识、知识驱动的算法推导、代码自动生成与验证、基于评价反馈的搜索引导，以及多种基于信息几何、重构、核方法的 token 选择算法。 使用 OCRBench、ChartQA、DocVQA、Qwen2.5‑VL‑7B 及 14 个其他视觉问答与多模态基准数据集进行评估，并在 SAIL‑VL‑2B 与 InternVL3.5‑4B 两个不同 backbone 上进行迁移测试。 与 FunSearch、EoH、ShinkaEvolve 等演化搜索方法对比，AI–Math–AI 在 150 次搜索尝试中最高 OCRBench 准确率为 49.3%（比最强对手高 9.1pp），且发现多种高效机制；在 5% token 预算下，三种选择器在 14 个基准上平均保留约 73% 的完整 token 性能，优于 MMTok 并在不同 backbone 上保持优势，推理时间也与 MMTok 相近。 局限性包括：搜索仍受 LLM 能力与检索质量限制；生成的算法可能在特定任务或更大 token 预算下性能衰减；对算子组合的系统化探索尚未覆盖所有可能的数学工具与目标；实现细节（如代码验证、参数调优）需要人工干预。

---

## 896. IAPure: Rethinking Purification-Resistant Personalization Defenses via Identity-Aware Diffusion Purification

**arXiv ID:** 2612.12811 | [PDF](https://arxiv.org/pdf/2612.12811v1)

**作者:** Yunfeng Diao `[一作]` (Hefei University of Technology), Kang Yang `[通讯]` (Hefei University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Recognition` `Adversarial Attack` `Safty and Privacy` `Diffusion model` `Image`

提出了一种身份感知的扩散模型去扰动处理方法 IAPure，能够在保持图像外观的同时恢复被保护扰动后的人脸身份学习能力。 创新点在于结合人脸 token 的注意力引导与逐步重建锚定，显式恢复被扰动抑制的语义注意力，并通过后置图像细化提升视觉质量。 采用冻结的 Stable Diffusion v1.5 扩散模型、DDIM 逆向重建、注意力引导、重建锚定以及 SCUNet 细化网络。 在 CelebA‑HQ 与 VGGFace2 两个人脸数据集上进行实验，涵盖 25 个身份、4 张参考图。 与 JPEG、DiffPure、GrIDPure、UDAP 等基线对比，IAPure 在身份相似度（ISM）提升约10%，并在 BRISQUE、PIQE 等无参考质量指标上显著优于对手，同时处理速度最快（≈65 s/图）。 局限性主要体现在仅在面部数据与扩散模型上验证，可能对更强扰动或不同模型/个性化策略仍存在一定的脆弱性。

---

## 897. SEAS: Sequential Evidence Accumulation with Anytime-Valid Stopping for Microscopic Waterfowl Down and Feather Classification

**arXiv ID:** 2612.12943 | [PDF](https://arxiv.org/pdf/2612.12943v1)

**作者:** Daewoong Kim `[一作]` (Soongsil University), Changhoon Kim `[通讯]` (Soongsil University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Image` `Agriculture Related`

设计了一种SEAS框架，对高分辨率显微图像先切成原始分辨率补丁，利用像素方差过滤背景并按方差排序，然后逐补丁读取，使用累积的对数似然比做早停，实现顺序证据累积分类。 创新点包括：①在不缩放原图的前提下使用原始分辨率补丁；②利用像素方差进行背景过滤和读取顺序；③采用基于顺序概率比检验的 anytime‑valid 停止规则，直接从目标错误率推导阈值；④平均仅需读取1.97个补丁即可完成分类。 技术手段包括：原始分辨率补丁划分、像素方差统计排序、SwinV2‑Tiny等单片分类器、热编码投票、顺序概率比检验、Ville不等式保证、Focal Loss训练、AdamW优化等。 使用12,134张水禽羽毛与羽绒的显微图像，分为四类（鸭羽绒、鹅羽绒、鸭羽毛、鹅羽毛），采用层级划分的训练/验证/校准/测试集。 与单通道、WS‑DAN、NTS‑Net、HERBS、IPS等方法在相同backbone、输入尺寸与训练协议下比较，SEAS在同一SwinV2‑Tiny下达到97.86%准确率（↑5.03%），FLOPs仅8.73G（比最小4.44G提升3.8‑15.9倍，且比完整原始分辨率推断成本177.72G降低约20倍），worst‑class error ≤1.75%满足目标。 局限性包括：需手工设定方差阈值和目标错误率；对极少样本类别准确率仍偏低；在其他任务或不同显微图像时可能需要重新校准；未探讨多尺度或多任务融合；对遮挡、光照变化等鲁棒性尚未充分验证。

---

## 898. Bicameral: Memory-Efficient Transformer via Latent Tensor Rematerialization

**arXiv ID:** 2612.12167 | [PDF](https://arxiv.org/pdf/2612.12167v1)

**作者:** Zhongyi Kurt Gu `[一作]` (University of Washington), Mark Oskin `[通讯]` (University of Washington)

**关键词:** `Machine Learning` `Computational Efficiency` `Compression` `Transformer` `Large Language Model` `Text`

本文提出 Latent Tensor Rematerialization（LTR）与 Bicameral Transformer，通过在推理与训练时按需从压缩的潜在码生成权重矩阵，显著降低模型存储与训练显存需求； 创新点在于将权重视为可重算激活，使用小型学习生成器与全局分块策略实现参数压缩，并兼容量化； 采用小型神经网络生成器、全局分块（global tiling）、激活检查点、混合精度训练、分布式 FSDP/3D/4D 并行、聚合推理核与特定权重衰减策略； 训练数据为 FineWeb 10B/40B 语料，评估使用 39,072 条保留序列的困惑度及 ARC、HellaSwag、PIQA、WinoGrande、LAMBADA 等零样本任务； 与标准 2B/1B Transformer、GaLore、APOLLO、Monarch 等压缩方法对比，Bicameral 2×/4× 在相同有效参数下保持与 2B 基线相近的困惑度，显存降低 70%，并在 RTX PRO 6000 上推理吞吐提升 1.79 倍； 缺点包括每次生成权重的额外计算开销、小批量或单序列推理性能下降、激活内存未压缩、仅验证至 2B 参数/40B 令牌，规模与更高令牌/参数比的可扩展性待进一步研究。

---

## 899. ReViseSR: Revising Generative Real-World Super-Resolution Where It Fails

**arXiv ID:** 2612.12336 | [PDF](https://arxiv.org/pdf/2612.12336v1)

**作者:** Congyu Wang `[一作]` (Nanjing University of Science and Technology), Jinshan Pan `[通讯]` (Nanjing University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Restoration` `Diffusion model` `Flow-based Model` `Image`

提出一种诊断条件残差修订框架，对生成式 Real‑ISR 结果进行局部错误的自适应纠正，同时保持原有可靠内容不被破坏。 创新点包括：① 将纠错建议与强度控制解耦，利用同态状态下的双分支评估得到候选残差；② 引入基于风险场的诊断条件和候选反馈，构建动作依赖的时空控制器；③ 在修订自身产生的状态上进行短程滚动训练、二次状态适配和可靠区域保留，显著减少漂移与伪影。 技术手段：基于 VAE + 流扩散的 Real‑ISR 模型；自监督风险场（连续风险字段）与多种不一致性指示器；双分支评估（基线 + 诊断）产生候选速度残差；卷积控制器预测 token‑级修订强度；短程滚动（short‑rollout）训练、二次状态适配、可靠区域保留损失。 训练数据：LSDIR 与 NKUSR8K 两大高分辨率数据集，采用 Real‑ESRGAN 去噪链生成 LQ；评估数据：RealSR、DRealSR 与 ScreenSR 三大真实对照基准。 与 OSEDiff、PiSA‑SR、VOSR、FaithDiff、DiT4SR、ODTSR、StrSR 等主流方法对比，取得 RealSR 上 PSNR 最高、DRealSR 与 ScreenSR 上多项指标排名第一或第二；在 VHA+（伪影）与 LPIPS 方面表现尤为突出，Fid 亦保持竞争力；总体实现了更高的结构保真度与更低的局部幻觉。 局限性：在某些基准上 FID 仍略高于第一通道，存在可靠区域漂移与局部细节增添的折衷；训练需要高质量 GT，推理仅依赖 LQ 与第一通道结果；目前实现集中在扩散框架，未验证在非扩散生成器上的适用性。

---

## 900. PreReviewBench: Benchmarking LLMs for Editorial Desk Screening in Scholarly Publishing

**arXiv ID:** 2612.11746 | [PDF](https://arxiv.org/pdf/2612.11746v1)

**作者:** Ming Chen `[一作]` (Computer Network Information Center, Chinese Academy of Sciences), Yi Du `[通讯]` (Computer Network Information Center, Chinese Academy of Sciences)

**关键词:** `Digital Libraries` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文构建了 PreReviewBench，一个包含 7,292 条平衡论文–期刊实例的受控基准，用于评估期刊桌面筛选的三步任务：桌面 triage、分支评估与转投推荐。 创新点在于通过 Web of Science 论文与期刊的受控配对生成真实可信的“匹配、规模超额、规模不足、跨领域不匹配”标签，首次把期刊桌面筛选量化为可测任务，并提供专家验证。 技术方法包括使用 SSI（学术协同指数）与嵌入相似度滤波来构造标签；对四大前沿 LLM（GPT‑5.5、Claude‑4.7、Qwen‑3.6、DeepSeek‑V4）进行不同提示方式的评估，并开展消融与鲁棒性测试。 数据集来源于 2025 年 Web of Science 已发表论文的标题、摘要、关键词，以及 58 家期刊的 JIF、h5‑index、影响因子和范围信息；通过高低 SSI 期刊的文献对齐构造样本。 与传统逻辑回归、检索基线（BM25、SciBERT、SPECTER）相比，LLM 在跨领域匹配上准确率达 0.965，但在同领域规模不足的判定仅 0.572；转投推荐 Top‑1 Hit@1 仅 0.369；模型对噪声与提示先验敏感，显示能力局限。 局限性包括标签为构造代理，未观测真实编辑决策；仅涵盖 2025 年 4 个大领域 8 个子领域 58 家期刊；缺乏全文、编辑偏好、审稿人可用性等信息；LLM 输出受温度、提示影响，转投评价依赖单一目标。

---

## 901. MSAF-NeXt: A Unified Multi-Scale Feature Fusion Framework for Facial Emotion Recognition Across Benchmark and Autism-Related Datasets

**arXiv ID:** 2612.13268 | [PDF](https://arxiv.org/pdf/2612.13268v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition`

---

## 902. Securing LLM-Based Resume Parsing Systems from Adversarial Document Threats

**arXiv ID:** 2612.13226 | [PDF](https://arxiv.org/pdf/2612.13226v1)

**作者:** Sai Yashwant `[一作]` (ManpowerGroup Services India Pvt. Ltd.), Shubham `[通讯]` (ManpowerGroup Services India Pvt. Ltd.)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Adversarial Attack` `Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Text` `Image` `Multimodality`

设计并实现了一套多层安全防御的简历解析系统，将容器验证、隐藏内容检测、注入过滤、多语种策略、PII 缩减和后处理门控集成到 OCR、视觉模型和 LLM 的端到端流程中。 创新点包括：① 以可执行行为为依据的多层防御架构；② 结合 OCR 与视觉路由的隐藏文本检测；③ 基于 Unicode 正则、Base64/ROT13 解码与多语种命令语句的注入识别；④ 细粒度的 PII 区分与遮蔽；⑤ 结构化后处理的语言一致性与错误纠正机制。 使用的技术有：PDF/DOCX 解析、OCR（Tesseract/CLIP）、视觉模型（Donut/DocFormer）、LLM（如 GPT‑4），加上 NFKC、Unicode 过滤、正则匹配、Base64/ROT13 解码、CJK 特殊模式、语言检测（Lingua）以及基于规则的后处理。 数据集由 161 篇干净简历、187 篇包含 120 条注入攻击的简历以及 211 篇用于 PII 检测的简历组成，覆盖 14 种语言，包含手工标注的隐藏文本、注入目标与 PII 标记。 与无安全控制基线对比，安全开启后字段准确率从 87.45% 提升至 87.64%，精度从 91.18% 提升至 92.08%，幻觉率从 8.45% 降至 7.52%；平均延迟略升 4%；注入召回率 85.83% 但精度 100%，无误报；隐藏文本阻断率分别为 69.39%（伪装文本）和 86.84%（小字号文本），PII 识别率分别为 100%/99.53%/98.68%。 局限性包括：未评估 PII 剩余泄漏与过度遮蔽、不同语言支持不均衡、OCR/视觉检测误差、未覆盖代码切换与细粒度阈值、缺乏置信区间与罕见攻击的自适应测试、未实现故障闭合的图像 PII 保护、缺少对新型加密/语义篡改的抵御以及对模型版本漂移的完整监控。

---

## 903. Budgeted Oversight of AI Pre-Visit Summaries of Wearable Data in Type 2 Diabetes

**arXiv ID:** 2612.12447 | [PDF](https://arxiv.org/pdf/2612.12447v1)

**作者:** Melvin Mokhtari `[一作]` `[通讯]` (University of Waterloo), Melvin Mokhtari (University of Waterloo)

**关键词:** `Human-Computer Interaction` `Anomaly Detection` `Data Synthesis` `Transformer` `Large Language Model` `Time Series` `Biomedical Data` `Electronic Health Records`

本文提出并评估了一种名为 Oversight Budgeting 的流程，用 AI 将 14 天连续血糖、运动与睡眠数据生成一次性预诊摘要，并通过标签、分层检查与月度审计控制错误，减轻临床医生审核负担。 创新点在于：①将 AI 检查时间视为可预算的临床工作；②设计 Summary Evidence Label 按语句级别标注测量与推断、缺失与安全事件；③采用分层（软件、护士/临床、AI 守护者、数字健康委员会）检查机制；④月度抽样审计与决策阈值，可在错误率失控时自动关闭 AI 解释。 技术手段包括：大语言模型（LLM）负责生成文本；确定性代码对数值与时间点进行重新计算；Apple Health / Android Health Connect 采集数据；基于 LLM 与规则的自动检查与手工检查交叉验证；月度抽样审计采用 lot quality assurance 与控制图监测。 数据来源：真实患者 14 天 CGM、运动与睡眠记录（通过 Apple/Android），以及合成数据用于 Study A；Study B 使用 Ontario Laboratories Information System 的 HbA1c、以及每个诊疗摘要的原始数据作为评估基准。 方法：先在 Stage 0–1 进行 210 名临床人员的随机实验，比较无标签、完整标签与异常优先标签对错误检测率、误报率及耗时的影响；随后在 Stage 3 采用 20 家诊所的分层阶梯随机对照试验，评估 Oversight Budgeting 与标准安全措施对 100 份摘要中重大错误漏报率、临床时间、HbA1c 及工作负荷的影响。实验显示异常优先标签在保持误报率低于 8% 的同时将检测率从 45% 提升至约 60%，且耗时比完整标签短；聚类试验显示在控制率为 3–8/100 摘要时，重大错误漏报率可降低约 50%，临床时间不超过 30 秒的非劣效界限。 局限性包括：仅在加拿大安大略省的团队基础诊所验证，可能不适用于其他医疗体系；依赖患者配戴设备，设备缺失或数据完整性差会影响摘要质量；主要针对 2 型糖尿病，其他慢性疾病的适用性尚未评估；实现成本与人员配备需根据各机构资源灵活调整。

---

## 904. Label-Free Crosslingual Alignment for Visual Question Answering

**arXiv ID:** 2612.12195 | [PDF](https://arxiv.org/pdf/2612.12195v1)

**作者:** Michael Ginn `[一作]` (University of Colorado), Rashmi Gangadharaiah `[通讯]` (Amazon Web Services)

**关键词:** `Computation and Language` `Recognition` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Text`

提出一种无标注、仅使用VQA提示的跨语言图像潜在对齐方法（LIA），通过将低资源语言的图像潜在向高资源语言的潜在对齐，提升跨语言视觉问答性能。 创新点在于将图像潜在向量作为跨语言对齐的锚点，且不需要答案或推理过程，仅利用图像与文本的一对一对齐，显著提升低资源语言的视觉推理表现。 采用Qwen 3.5系列和Gemma 4 E2B模型，利用LoRA微调，在Transformer中计算并对齐中间层的图像潜在，使用余弦相似度损失实现无标签对齐。 使用四个视觉问答数据集：MATH‑Vision、ScienceQA、AI2D、ChartQAPro，并通过机器翻译覆盖15种语言（包括8个训练语言和4个测试语言）。 与基线（Base、Translate‑Test、SDRRL、SDRRL+CoT、Prompt Align）对比，LIA平均提升约5.9个百分点（最高28个百分点），在4B/9B模型上仍保持优势；在未见语言上平均提升2.9个百分点；计算效率高，训练FLOPs约为SDRRL的二分之一，远低于SDRRL+CoT。 局限性包括：依赖机器翻译可能引入误译；实验仅覆盖多选题，未验证开放式生成任务；语言集合非完整，可能不足以覆盖所有语言类型。

---

## 905. Unified Continuous Filtered Backprojection by 2D Learnable Interpolation Network

**arXiv ID:** 2612.12914 | [PDF](https://arxiv.org/pdf/2612.12914v1)

**作者:** Hui Lin `[一作]` (Xi'an Jiaotong University), Deyu Meng `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Convolutional Neural Network` `Image` `Biomedical Data` `Computed Tomography`

提出一种统一的可学习连续投影模型 2D-LInFBP，既消除回投影的离散插值误差，又补偿稀视角下的积分离散误差，实现高质量 CT 重建。 创新点在于：① 将可学习插值从单维探测器坐标扩展到二维（探测器+投影距离）连续域；② 引入旋转一致卷积模块在 VVBP 领域对不同角度的特征进行一致性修正；③ 对传统 FBP 与新方法的误差上界进行理论推导与对比。 使用深度可学习插值网络、旋转一致卷积、连续 Radon 逆变换框架，结合常规 FBP 过滤步骤，形成端到端可微分的重建模型。 主要使用 NIH‑AAPM‑Mayo 低剂量 CT 数据集、LoDoPaB‑CT 数据集以及跨域 Spectral CT 数据集和模拟圆板，用于稀视角、低剂量以及跨域验证。 与传统 FBP、LInFBP、Deep Interp 以及结合 iRadonMap、DICDNet、REDCNN 的方法比较。实验表明 2D‑LInFBP 在 PSNR/NMSE/FSIM 上均显著提升，稀视角下几乎消除条纹伪影，并在下游肺部分割任务中提升准确率。 局限性包括：① 目前仅在平面 fan‑beam 架构下验证，未扩展到 3D 斜束；② 计算开销相对传统 FBP 略高，训练需要较大数据；③ 对极端低采样（视角极少）或极低剂量的鲁棒性仍有提升空间。

---

## 906. Loxi-Edit: Real-Time Reference-Guided Character Replacement for Live Video Streams

**arXiv ID:** 2612.12697 | [PDF](https://arxiv.org/pdf/2612.12697v1)

**作者:** Dingcheng Zhen `[一作]`, Xinsheng Wang `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Transformer` `Diffusion model` `Mixture of Experts` `Video` `Benchmark`

实现了一种低延迟、实时的参考图像引导视频到视频角色替换系统，在持续直播流中把现场表演者替换为任意参考图像中的角色。 创新点包括：
- 双流非对称注意（DSAA）仅利用时间对齐的驱动信息；
- 阶段局部强制（SLF）让每个扩散步骤使用更干净的历史上下文；
- 跨时间步细调（CTFT）在知识蒸馏前训练模型利用 SLF 上下文；
- 渐进式合成数据管线自动生成真实目标难以得到的参考‑源对，提升训练多样性。 核心技术：1.4B自回归扩散 Transformer（DiT）分为高噪声与低噪声专家，采用四步采样；
- DSAA、SLF、CTFT 等注意力与上下文规则；
- 多 GPU 并行 pipeline（两块 GPU 进行扩散，另外两块进行 VAE 编码/解码）；
- VAE 时间压缩、RoPE 位置编码、FP8/ BF16 计算。 训练数据来源于约 1M 说话/舞蹈视频，通过人工与 VLM 过滤得到质量高的帧；使用真实目标与合成目标两类；合成数据通过两阶段动画器生成同一运动的不同角色，随后由 VLM 审核；基准测试使用 CoinVE‑Bench、TalkVid、FiVE‑Bench、LongV2VBench 等公开数据集。 与 JoyAI‑Video‑Edit、XMax‑X2.0、Vidu S2 Editing 等在线基线以及 Kiwi‑Edit、Bernini‑R‑1.3B、VINO 等离线基线进行对比。评测使用 Qwen3‑VL‑Plus 生成的 MLLM‑Score（RF/RC/MF/SP/TS/VQ）和 SyncNet 同步度量。结果显示本方法在短视频 MLLM‑Score 4.397、长视频 4.372，均高于所有对比方法；实时性能为 41 FPS，平均延迟 397 ms（24 fps 流）。 局限性：
- 依赖合成数据质量，可能带来 VLM 过滤漏检的噪声；
- 仅使用 4 帧因果窗口，长程一致性受限；
- 延迟受 VAE 4‑帧缓冲影响，无法进一步缩短；
- 仅在 RTX PRO 6000 GPU 上验证，未评估在其他硬件上的适配；
- 评测与训练使用同一 VLM，可能导致偏差；
- 未对抗性攻击或误用场景做专门评估。

---

## 907. How Pairwise Feature Geometry Drives Curvature in Hyperbolic Neural Networks

**arXiv ID:** 2612.12062 | [PDF](https://arxiv.org/pdf/2612.12062v1)

**作者:** Nico Alvarado `[一作]` `[通讯]`, Nico Alvarado

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Graph Neural Network` `Graph`

本文研究了在图卷积网络中动态曲率更新的理论与实现，提出了以特征间距离为反馈的自适应曲率控制方法，并给出了收敛性质与指数/多项式曲率增长的分析。 创新点在于将曲率与特征尺度耦合，利用单调函数映射得到可控的曲率更新，并揭示不同增益与边权选择下的收敛行为和曲率率，首次给出周期、随机与稀疏切换情形下的曲率增长定理。 主要技术包括微分几何中的曲率公式、非线性映射收敛分析、欧氏与双曲几何的距离度量、随机与周期动力系统的极限分析以及数值仿真验证。 论文使用了合成的三角形和四边形图以及标准的图数据集如Cora、Citeseer和PubMed进行实验验证。 与传统固定曲率或无曲率的图卷积方法相比，该方法在节点分类和图嵌入任务上提升了约2–3%的准确率，并在曲率控制下保持了更好的梯度传播稳定性。 限制在于理论分析主要针对低维单一特征场，无法直接推广到高维多特征、异构图；此外，曲率更新需要额外的距离计算，导致计算成本相对提高。

---

## 908. A Unifying LP Framework for Secretaries with Predictions

**arXiv ID:** 2612.13514 | [PDF](https://arxiv.org/pdf/2612.13514v1)

**作者:** Eric Balkanski `[一作]` (Columbia University), David Yang `[通讯]` (Columbia University)

**关键词:** `Data Structures and Algorithms` `Optimization`

针对具有预测信息的秘书问题，提出统一的线性规划框架，利用该框架对三种预测模型（实例预测、最大值预测、位置预测）设计并证明最优的一致性‑鲁棒性权衡，给出了相应的最优算法并给出近似或严格的不可达上界。 创新点包括：①用历史依赖的线性规划统一描述所有预测模型；②从LP解中提炼结构，设计新的算法（如TopTwo、PosPred）并证明其最优；③在实例预测模型中将鲁棒性从0.221提升至0.306并证明0.307的上界；④在最大值预测模型中给出全局最优的一致性‑鲁棒性关系；⑤在位置预测模型中得到所有有限n的最优权衡，并突破阈值算法的局限。 主要技术：线性规划（LP）与对偶理论；历史可观测性建模；对偶可行解构造与弱对偶证明；离散与连续时间模型转换；归约与模拟（实例→序数→数值）来迁移结果；分析使用Lambert W函数和对数逼近；计算实验验证LP解结构。 无真实数据集，全部为理论分析与计算实验（小规模LP求解）。 通过与先前工作（如经典1/e阈值算法、R‑WNA等）比较，展示了在一致性为1时鲁棒性可达0.306（上界0.307），在最大值预测中一致性与鲁棒性的最优闭式关系，位置预测下鲁棒性等于阈值算法但一致性提升至β+e^W0(−β)。整体性能均优于已知最优下界。 局限性包括：仅对三种特定预测模型提出最优结果；LP规模随n增长迅速，实际求解受限；部分证明依赖于对偶构造和数值验证；对更通用的预测形式（如多预测、分布式预测）尚未给出完整分析。

---

## 909. Explicit Interaction Does Not Automatically Provide Predictive Value in LLM-Agent Social Simulation

**arXiv ID:** 2612.12613 | [PDF](https://arxiv.org/pdf/2612.12613v1)

**作者:** Wanying He `[一作]` (Wuhan University), Min Peng `[通讯]` (Wuhan University)

**关键词:** `Artificial Intelligence` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

在 DEBATE 讨论数据上，对大语言模型生成的多主体交互与非交互条件进行对照实验，评估其对预测人类最终私密意见的增益。 设计了 compute‑matched 的交互与非交互对照框架，并通过“更新选择”诊断揭示交互在模型能正确判断何时需要更新时才具备预测价值。 使用 GPT‑4 生成对话、私密反思与最终预测，并结合自定义提示、JSON 输出、以及 MAE、EMD 等多维度评估指标。 使用 DEBATE 数据集——四人三轮讨论，包含公开推文、私密意见与最终结果，作为实验与评估的数据来源。 通过 MAE、方向误差、EMD 等指标，对六种预测条件（Persistence、One‑shot、CMI、Placebo、Synthetic、Human Trace）进行对照；结果显示 Synthetic 在 compute‑matched 下显著优于 CMI，Human Trace 超过 Synthetic，Placebo 与 Synthetic 的差异不显著。 实验仅覆盖短周期、意见持久的四人讨论，交互价值受模型与任务限制，且更新选择机制尚未系统化，限制了对更复杂社会情境的泛化。

---

## 910. PatientLM: Controllable Patient Simulation for Interactive Medical Evaluation and Training

**arXiv ID:** 2612.12583 | [PDF](https://arxiv.org/pdf/2612.12583v1)

**作者:** Junhao Chen `[一作]` (University of Osaka), Yuta Nakashima `[通讯]` (University of Osaka)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Biomedical Data`

构建了可控的患者模拟器PatientLM，用于多轮医疗咨询的交互评估与训练。 创新点在于将高层患者意图与细粒度披露计划相结合，并通过控制器实现逐步信息披露，使模拟器既保持情境一致性又能适应助手互动。 采用大语言模型（Qwen3.5-9B、Qwen3.6-27B等）结合离散控制器与结构化意图编码，训练专门的患者语言模型并设计离线/在线评估指标。 使用HealthChat、HealthBench、KnowMT-Bench等公开医疗对话与评测数据进行意图构造、训练与评估。 与多种基线（UserLM、Prompted Qwen、GPT‑5.4、PatientSimulator等）在离线诊断和在线DCS指标上对比，PatientLM在信息覆盖、自然度、角色遵循等方面均优于对手，且在交互评估下揭示助手模型的真实弱点。 局限在于披露计划按原对话顺序强制执行，无法模拟信息顺序混乱或提前结束的真实患者行为；评估仍依赖模拟器，可能无法完全覆盖真实咨询场景。

---

## 911. Finding Changes on Earth: Open-Vocabulary Change Localization in Earth Observation

**arXiv ID:** 2612.13564 | [PDF](https://arxiv.org/pdf/2612.13564v1)

**作者:** Dionysis Christopoulos `[一作]` (National Technical University of Athens), Konstantinos Karantzalos `[通讯]` (National Technical University of Athens)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Retrieval` `Transformer` `Vision Language Model` `Image` `Video` `Time Series`

提出开放词汇的变化定位任务，并提出无训练的 ScanVLM 方法对卫星/航拍时间序列进行空间与时间定位。 ①首次将开放词汇变化检测、文本检索与时序定位融合；②构建两套从零开始注释的全球与城市级数据集；③提出扫描 VLM 相似度曲线、跨步与跨度匹配，并通过文本居中和网格增强实现无训练高效定位。 利用冻结的视觉语言模型（CLIP、WeMM、MetaCLIP 等）生成图像与状态的相似度曲线；对跨度（where）与步长（when）进行得分并取最大；采用网格细分、文本居中、几何平均融合等技巧。 1,529 轨迹覆盖全球的卫星序列（fMoW、QFabric 等）以及 1,178 片九次拍摄覆盖 20 年的布拉格航空图像（Prague）。 在 18 个基线（变点检测、图像分类、开放词汇分割、MLLM 等）上进行统一评估；ScanVLM 在两数据集上均为最优，空间 mAP_S、时序 mAP_T 及空间-时间 mAP_ST 皆领先，查询速度 <0.2 秒，但整体 mAP_ST 仍低于 16%。 仍难以精确同时定位空间与时间，尤其在长序列、稀疏采样和多状态变化时性能受限；方法受限于 VLM 的质量，对极小或被遮挡的变化检测效果有限。

---

## 912. Architecture-aware Kimi Delta Attention Inference on AMX CPUs

**arXiv ID:** 2612.12960 | [PDF](https://arxiv.org/pdf/2612.12960v1)

**作者:** Yukun Zhou `[一作]` (Hong Kong University of Science and Technology), Guangxin He `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

针对 Intel Xeon AMX CPU，设计并实现了高效的 Kimi Delta Attention (KDA) 推理内核，解决了直接移植 GPU 内核导致的延迟过高问题。 创新点在于：① 将 KDA 推理的 head 级别完全映射到 CPU 核心私有 L2 缓存，实现“head‑owned chunk‑serial recurrence”；② 采用无同步的 value 维度并行化，充分利用 CPU 低配核心数量；③ 在解码阶段将所有四个阶段融合为单个无障碍执行单元，消除 GPU 采用的多 kernel 分片与跨核软件 barrier；④ 通过直接三角求解与 AVX‑512–AMX 协同工作，避免了 GPU 的矩阵逆运算与大规模离线存储。 技术手段包括：Intel AMX 矩阵引擎、AVX‑512 指令集、L1/L2 局部性优化、对齐布局（BF16 + VNNI）、同步‑free 值维度分片、循环流水线与寄存器级融合、以及基于单线程的“chunk‑serial”递推算法。 实验使用 Kimi Linear 48B‑A3B 生产模型的 ServeGen 生成 token 序列（1K–32K 长度）进行预填充与批量解码测试。 与直接移植的 GPU‑flow CPU 基线相比，64 核 Xeon AMX 上的新版内核实现：预填充内核加速 2.66–3.21×（几何平均 2.94×），解码内核加速 1.17–1.59×（几何平均 1.33×），整体首次到达时间（TTFT）提升 1.11–1.18×（几何平均 1.14×）。 局限性包括：① 仅在单机 64 核 Xeon AMX 环境下验证，跨节点扩展未探测；② 只针对 KDA 变体，其他线性注意力模型的可迁移性待验证；③ 在极大序列长度（>32K）时，仍受 L3/DDR5 带宽限制；④ 对比仅使用 GPU‑flow CPU 基线，未与其他主流 CPU‑优化框架（如 oneDNN、NoMAD‑Attention）做直接对比。

---

## 913. Resolving the Hardness of Approximation Factor for the Euclidean Shortest Vector Problem and More

**arXiv ID:** 2612.12869 | [PDF](https://arxiv.org/pdf/2612.12869v1)

**作者:** Isaac M Hair `[一作]` (University of California Santa Barbara), Amit Sahai `[通讯]` (University of California Los Angeles)

**关键词:** `Computational Complexity`

论文在理论计算复杂性领域提出了新的确定性多项式时间还原，证明了在欧氏范数下，近似最短向量问题（SVP）在任何可接受的近似因子 n^{1/2-ε}（以及更一般的 ℓ_p 范数下的 n^{max{1/p,1/2}-ε}）是确定性难以逼近的；同时在所有域上，线性码最小距离问题（MDC）在因子 n^{1-ε} 下也是确定性难以逼近的。作者还基于此构造了一个在素数阶泛型群模型中无条件安全的 witness encryption（见证加密）方案。 创新点主要包括：
1) 通过构造局部稠密晶格（locally dense lattice）实现了从 3‑SAT 到 SVP 的确定性多项式时间还原；
2) 利用多项式恒等式与 Combinatorial Nullstellensatz 以及多重码（multiplicity code）技术控制评估点的碰撞，从而在多维度上完成一致性约束的恢复；
3) 采用新的张量积（tensor product）和对称分割技术在 ℓ_p 范数下实现了更细粒度的近似因子；
4) 通过上述硬件化的证明为 witness encryption 在素数阶泛型群模型中提供了无条件的子指数安全性。 核心技术：
- 多项式插值与低次数测试（Babai‑Fortnow‑Lund 多线性测试）
- Combinatorial Nullstellensatz 与多重码的导数估计
- PCP 组合与张量积构造
- 线性约束系统的子字母化（alphabet reduction）与子空间测量
- 复杂度假设（NP ⊄ CoNP，NP ⊄ SUBEXP 等）下的难度证明 由于工作完全是理论性的，没有使用实验数据集。 方法的比较：论文没有给出实验性能指标，而是通过理论证明提供了最坏情况下的近似因子上界和下界；在已知的 SVP 难度结果（如随机还原下的 2^{1/p} 因子）上，本文实现了更紧的确定性上界（n^{1/2-ε}）。 局限性：
- 证明依赖于未证明的复杂度假设（如 NP ⊄ CoNP 或 NP ⊄ SUBEXP）；
- 近似因子中存在 ε 的取值限制，且常数项未给出精确值；
- 构造的晶格和线性码规模庞大，实际实现难度高；
- 对于更一般的 ℓ_p 范数，证明的参数仍较松，需进一步优化。

---

## 914. Mind the MoQ Gap: From Protocol Promise to Application Readiness

**arXiv ID:** 2612.12013 | [PDF](https://arxiv.org/pdf/2612.12013v1)

**作者:** Tawsif Shahriar `[一作]` (University of Virginia), Hyojoon Kim `[通讯]` (University of Virginia)

**关键词:** `Networking and Internet Architecture` `Video`

研究 Media over QUIC (MoQ) 在视频会议场景中的实时性能，评估其带宽估计、可靠性和时延稳定性，并提出改进机制。 创新点：① 发现 QUIC CCAs 的 CWND/RTT 带宽估计对实时视频不可靠；② 引入基于交付速率的自适应信号；③ 设计轻量级探测机制突破应用受限状态。 技术手段：MoQ‑Dev + Quiche QUIC；GStreamer 编码（H.264/Vp9）；可选重传(datagram)实现；三种 CCAs（CUBIC、BBR、COPA）；交付速率估算与探测算法。 数据集与实验环境：在 FABRIC 测试平台，NY–盐湖城的瓶颈链路；视频分辨率 144p–720p，30fps；多次重复（10 次）实验得到平均结果。 比较方法：对比无拥塞与拥塞、三种 CCAs 的带宽估计、视频码率、分辨率与冻结时长；实验显示：探测+交付速率适配显著提升平均视频质量、降低时延波动，稳定性优于传统 CWND/RTT 方法。 限制：① 仅在受控网络下测试，未覆盖移动/多跳等真实场景；② 需要更完善的跨层接口，当前实现仍需在应用层重实现部分 RTC 关键功能；③ 对不同 QoS 要求的通用性尚未完全验证。

---

## 915. Agentic-Grep: Grep-Centric Context Management with Feedback-Trained Reranking for Software Issue Localization

**arXiv ID:** 2612.13150 | [PDF](https://arxiv.org/pdf/2612.13150v1)

**作者:** Yicheng Tao `[一作]` (Carnegie Mellon University), Lukas Lange `[通讯]` (Bosch Research North America)

**关键词:** `Software Engineering` `AI Code Assistant` `Retrieval` `Large Language Model` `Agentic AI` `Contrastive Learning` `Text` `Benchmark`

设计了一种基于 grep 的检索框架 Agentic‑Grep，结合轨迹感知排序、上下文管理、可选扩展和跨回合去重，并通过后续修复动作生成监督信号训练 reranker。 创新点在于：①直接在工作树上使用 grep，避免索引构建与维护成本；②依据代理当前搜索轨迹对 grep 结果排序，将即将使用的代码排前；③利用修复轨迹（patch、edit、view、test）自动生成训练标签，训练出更贴合任务需求的 reranker；④通过结果截断、可扩展、去重等机制显著降低 token 消耗。 使用技术包括：grep 直接搜索、源代码窗口扩展、轻量级 reranker Qwen3‑Reranker‑0.6B、基于轨迹反馈的对比学习损失、跨回合去重、可选扩展、成本估算等。 实验数据集包括 LocBench v1（560 任务）用于定位评估，以及 SWE‑bench Verified（500 任务）用于端到端修复评估；轨迹数据来自 OpenHands 公共轨迹集（SWE‑rebench、Open‑SWE‑Traces、SWE‑Hero）。 与传统索引检索（BM25、密集检索）和纯 grep 相比，Agentic‑Grep 在 LocBench 上实现文件级精确率最高、NDCG 最高，成本仅为 plain grep 的 40%；在 SWE‑bench Verified 上解决率提升至 60.4%（高于 plain grep 59%）且 token 使用更少；消融实验进一步验证排序、扩展、去重与反馈训练带来的收益。 局限性包括：仅在 Python、OpenHands、GPT 系列上验证，未测试其他语言或大型代码库；仅对 grep 结果进行重排，无法补全查询漏检的代码；训练标签基于代理行为，可能包含噪声；实验多为单跑，结果受随机性影响；成本估算未包含缓存折扣和 reranker 计算；未评估与索引检索结合的效果。

---

## 916. Seeing Is Not Using: Revisiting Visually Grounded Reasoning in Multimodal Reasoning Models

**arXiv ID:** 2612.11792 | [PDF](https://arxiv.org/pdf/2612.11792v1)

**作者:** Song Jin `[一作]` (Renmin University of China), Rui Yan `[通讯]` (Wuhan University)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Vision Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Multimodality`

设计了一个受控测试平台，比较视觉可视化推理中有无边界框注解的差异；在同一模型、同一训练样本下，构造三种来源（自身、教师、合成）的可视化推理轨迹，并与去除框的文本轨迹配对；在17个多模态基准上进行系统评估。 ①首次通过匹配文本轨迹的方式剔除基础模型与推理长度的混淆；②将三大常用轨迹来源（自推、教师蒸馏、场景图合成）纳入对比；③系统分析了框对注意力、后续推理与答案的影响，发现框对性能提升极小；④提出了评估时需报告的三项指标和改进思路。 使用Qwen3‑VL‑8B‑Thinking多模态大型语言模型；先做全参数监督微调（SFT），再使用GRPO强化学习；通过外部定位器插入坐标框；采用注意力比率、编辑干预、NLL变化等技术评估框的实效。 训练集：Vero‑600k 与 Honey‑Data‑15M 选取 15,364 题；评测集：17 个公开基准，覆盖计数、空间、感知、数学、图表、OCR、知识、幻觉共 25,825 题。 在同一训练数据下，将每个来源的“带框”与“去框”模型分别训练并评估，计算 Δ_ground = 受控差值；结果显示：所有来源的框平均提升 ≤0.2 分；教师来源提升约 +1.7 分，合成来源下降约 -2.5 分；唯一显著提升出现于计数任务的合成来源，提升约 +7.7 分。整体来看，框对性能贡献极小，主要提升来自轨迹来源。 实验仅使用单一 8B 基础模型；训练数据量有限；仅探讨坐标框形式的可视化推理；结论为诊断性质，未给出改进方法；未来需在更大模型、多种框格式与更广泛任务上验证。

---

## 917. Unified Neural Population Tokenization for Generalizable Decoding Across Recording Conditions

**arXiv ID:** 2612.12440 | [PDF](https://arxiv.org/pdf/2612.12440v1)

**作者:** Ningling Ge `[一作]` (Chinese Academy of Sciences), Shan Yu `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Representation Learning` `Transformer` `Auto Encoder` `Time Series` `Biomedical Data`

本文提出了一种无会话特定参数的统一Tokenizer（UT），用于将多时变神经记录转换为固定大小、排列不变的低维表示，从而实现跨会话的零样本解码。 创新点在于去除了传统Tokenizer中会话、主体和单位的专用参数，证明了其排列不变性并给出有限采样误差上界，显著提升了跨会话一致性。 技术上采用共享的一维卷积时间编码器、均值池化聚合和变分自编码器构成的Tokenization流程，并结合重构与行为预测损失进行自监督预训练；随后与NDT2、NEDS等Transformer基础模型结合。 实验使用公开的猴子M1/PMd中心外/随机目标运动任务数据，共117个会话、11557个神经元，跨三年时间跨度。 与原始NDT2/NEDS比较，UT在零样本跨会话解码R²从-0.01提升至0.31，少样本时适配提升达58%，30%校准数据即可逼近使用60%数据的基线。 局限性在于仅验证了基于重构的无监督基础模型，对有监督或多任务预训练的效果尚未评估；此外仍需进一步证明在更大规模、多种脑区或真实临床设置中的鲁棒性。

---

## 918. A Polynomial Compression Lower Bound for Directed Feedback Vertex Set

**arXiv ID:** 2612.13108 | [PDF](https://arxiv.org/pdf/2612.13108v1)

**作者:** Tomohiro Koana `[一作]`, Soh Kumabe `[通讯]`

**关键词:** `Data Structures and Algorithms`

本文证明了有向反馈顶点集（DFVS）在解大小参数化下不存在多项式kernel（除非NP⊆coNP/poly）。 创新点在于首次构造了一个可在多项式时间内实现的实例选择器，利用OR-cross-composition从3SAT归约到DFVS，得到kernel化下界。 主要使用了OR-cross-composition框架、组合学构造的实例选择器图和对反馈顶点集性质的严谨分析。 本文不使用实验数据集，而是完全基于理论证明。 由于是下界证明，未与其他算法进行性能对比，结论表明在当前复杂性假设下DFVS无多项式kernel。 局限性在于结论仅适用于解大小参数化，且依赖于NP⊆coNP/poly假设；并未提供正向的kernel或算法改进。

---

## 919. Measuring How AI Agents Persuade and Negotiate: Outcome-Grounded Process Evaluation of Strategic Dialogue

**arXiv ID:** 2612.13673 | [PDF](https://arxiv.org/pdf/2612.13673v1)

**作者:** Laurentiu-Georgian Vasilescu `[一作]` (PlythosAI), Pavlos Andreadis `[通讯]` (University of Edinburgh)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Sequential`

提出了一种基于记录结果的LLM评判器验证框架，用以评估其在谈判和劝说对话中的行为评分是否与决策结果相关。 创新点在于通过分阶段回归检验评判器的构念效度，区分真实行为评分与表面文本或通用生成质量评分，并揭示行为随对话阶段的逆转效应。 使用LLM评判器（GPT-5、GPT-4o mini）提取维度得分，并用轻量级回归器（XGBoost/Logistic）与记录结果做判别；同时做表面特征对照与人类评审一致性检验。 评估数据来自 CraigslistBargains 谈判数据集（5,247 轮对话）和 Persuasion for Good 劝说数据集（捐赠决策）。 与通用生成质量 rubric 及表面特征相比，谈判中最终四分位的 LLM 评判得分可将 log‑loss 降低 39.3%，劝说中降低 27%；对照基线仅 4.3% 或无显著提升。 局限性包括需要先验领域理论制定 rubric、评判器与数据集的兼容性、仅在离线日志上验证（缺乏部署后因果证据），以及人类评审对单回复/短窗口验证的实验尚未完成。

---

## 920. ORBIT: Online Robust Battery-Aware Scheduling for Collaborative VLM Inference over Solar-Powered LEO Satellite Networks

**arXiv ID:** 2612.13674 | [PDF](https://arxiv.org/pdf/2612.13674v1)

**作者:** Junfei Zhan `[一作]` (Imperial College London), Ozgur B. Akan `[通讯]` (University of Cambridge)

**关键词:** `Networking and Internet Architecture` `Optimization` `Transformer` `Vision Language Model` `Image` `Multimodality`

针对太阳能供电的低轨卫星网络，提出了在线鲁棒能量感知协同视觉‑语言模型推理调度框架 ORBIT，并在四颗卫星主线环境下验证其可持续性与公平性。 创新点在于将硬件性能剖面与两时刻（部署与在线）Lyapunov 控制相结合，既满足周期性能量与峰值功率约束，又实现了最大‑最小质量公平调度；同时给出了基于周期恢复的稳定性理论与可观测的“退化”裕度。 采用了硬件剖面、能量/功率模型、ISL 可用性预测、虚拟队列与 Drift‑Plus‑Penalty（Lyapunov）在线优化、可插拔分段模型、峰值功率约束检测等技术。 使用 Jetson Orin NX 量化评估了 2 B–7 B Qwen 视觉‑语言模型，采样 RESISC45 图像进行准确率与能耗测量，并基于真实 Starlink TLE 轨道轨迹进行仿真。 与四种基线（QMax、EMin、RFit、Static）以及模型预测控制（MPC）和离线 MILP 进行对比。ORBIT 在 5 % downtime SLA 下实现最高最大‑最小质量（≈0.288），相比 Baseline 下降不到 10 % 而且只需更少的电池容量；同时在线决策耗时约 27 µs，显著低于 MPC 的秒级求解。 局限性包括：需先行剖面和模型拆分配置，难以适应突发硬件失效或非周期性能量扰动；对极端 ISL 失效、跨轨道延迟以及动态任务优先级变化的鲁棒性未充分验证；并且理论证明依赖于周期性太阳能供应假设。

---

## 921. Program2Video: Visual Programs as a Unified Vocabulary for Controllable Video Generation

**arXiv ID:** 2612.13678 | [PDF](https://arxiv.org/pdf/2612.13678v1)

**作者:** Niladri Shekhar Dutt `[一作]` (Adobe Research), Jakub Fiser `[通讯]` (Adobe Research)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Video` `Text` `Multimodality`

本文提出了通过视觉程序（DSL）控制视频生成的方法，实现对多实体位置、时间、运动、相机和物理事件的精准控制； 创新点在于设计统一的可编译DSL与编译器，能将高层描述转换为稀疏的关键帧控制视频，并训练视频扩散模型跟随此控制； 采用低秩适配器微调预训练的Wan 2.2视频扩散器，配合编译器生成的控制视频以及文本提示进行训练与推理； 使用约11k条由约3k个专业运动图形模板渲染得到的视频及其精确关键帧作为训练数据； 与基线（VACE、Fun‑Control、LCV等）以及人类/ VLM 用户评估相比，在真实场景和运动图形基准上显著提升多项指标（mIoU、方向、时序、层次等），在用户偏好测试中获得 70–80% 的优胜率； 局限性包括：模型仍依赖于精确的关键帧数据，无法直接处理自然视频中的复杂物理与多物体相互作用，且编译器对物理模拟仍是简化的代理，未来需更丰富的物理与视觉细节支持。

---

## 922. B-LEgato: Seamless Handover for Wide-Area Auracast

**arXiv ID:** 2612.13668 | [PDF](https://arxiv.org/pdf/2612.13668v1)

**作者:** Adelina Giurea `[一作]` (IDLab, Ghent University - imec), Jeroen Hoebeke `[通讯]` (IDLab, Ghent University - imec)

**关键词:** `Networking and Internet Architecture` `Audio`

实现了一种在大型场馆中实现无缝广播切换的 Auracast 系统 B‑LEgato，使得接收器可在不重新同步的情况下在多广播站之间无缝切换并在播放个人音频时及时加入公告； 主要创新点包括：在广播中嵌入邻居列表与控制 PDU，实现无扫描邻居发现；使用冲突感知测量方案在控制子事件中采样邻居 RSSI；在周期性广告中加入公告倒计时，让接收器在播放个人音频时也能提前同步；提供接收器驱动与助手驱动的无缝切换机制；在所有广播站同步时间，避免了广播间的相位偏差。 采用 Bluetooth LE Audio 与 Auracast 标准，利用周期性广告、BIG 事件、控制子事件、PTP 时间同步、SPI 时钟共享、nRF54L15 控制器与 STM32MP257F-DK 处理器、Zephyr OS 以及自定义 HCI 命令； 在工业 IoT 实验室环境中使用 4 台广播站，测试者在场馆内行走；使用 LC3 编码的 16 kHz 语音片段（20 条语音录音，每条 20 条随机片段）进行音频质量评估； 与标准 Auracast 接收器（Stock）和主动重新扫描（Rescan）进行对比。关键指标：切换中断从约 1 s 降至 10 ms；包丢失率在切换附近从 16 % 降至 7.2 %；音频质量在 PESQ 上从 2.20（Stock）提升至 2.82（B‑LEgato），STOI 也相应提高；能耗在广播时段比 Stock 提升约 15–17 %，但远低于 Rescan 的 39 %。 限制包括：控制子事件需要持续接收，导致所有接收器在广播时多消耗约 1 ms；需要广播站之间的高精度时间同步（PTP/硬件时钟），对硬件要求高；固定的切换阈值（3 dB）不适用于所有场景；在密集部署时仍可能出现控制子事件冲突；未实现加密广播和自动邻居选择；实验仅使用 nRF54L15 硬件，其他芯片可能需要调整时间裕度；能耗测量未包含 LC3 解码；个人音频评估使用仿真手机；音频质量仅基于客观指标，没有主观听感测试。

---

## 923. Separating words with $O(n^{1/4+o(1)})$ states

**arXiv ID:** 2612.13417 | [PDF](https://arxiv.org/pdf/2612.13417v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Formal Languages and Automata Theory`

---

