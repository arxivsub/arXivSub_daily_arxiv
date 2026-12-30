# arXiv Daily Summary

![Last Commit](https://img.shields.io/github/last-commit/arxivsub/arXivSub_daily_arxiv?label=Updated)
![Arxiv](https://img.shields.io/badge/arXiv-Papers-B31B1B.svg)
![Python](https://img.shields.io/badge/Powered%20By-Python-3776AB?logo=python&logoColor=white)
![Views](https://komarev.com/ghpvc/?username=arxivsub&repo=arXivSub_daily_arxiv&label=Views&color=brightgreen&style=flat)
![License](https://img.shields.io/badge/license-MIT-green)

> 最后更新时间: 2026-12-30 | 今日论文总数: 698

> 更多内容请访问 [arXivSub](https://arxivsub.comfyai.app/)

---

## 1. Machine Learning-Based Radon Monitoring System

**arXiv ID:** 2612.45478 | [PDF](https://arxiv.org/pdf/2612.45478v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Optimization` `Tabular` `Time Series` `Physics Related`

氡是一种具有放射性的生物威胁，能够侵入人体、损伤细胞DNA、引发基因突变并干扰细胞动力学，因此尽量减少人体暴露于高浓度氡环境至关重要。室内氡浓度受众多因素影响，包括室内温度、湿度水平、气流状况、建筑物的天然地基以及建筑结构，而这些因素并非总能加以改变。为解决这一问题，作者提出了一种通过强制通风引入清洁空气来降低室内氡浓度的纠正措施，但由于持续通风会产生过大的噪声和成本，他们开发了一套基于机器学习的系统用于预测氡浓度。当达到特定阈值时，该系统的输出会激活风扇控制系统，从而实现仅在需要时进行通风，而非持续运行。

---

## 2. MIST: A Trace-Driven Tool for Multi-Service REST API Testing with Trace Shape Oracles

**arXiv ID:** 2612.45526 | [PDF](https://arxiv.org/pdf/2612.45526v1)

**作者:** Tingshuo Miao `[一作]` (Baylor University), Eunjee Song `[通讯]` (Baylor University)

**关键词:** `Software Engineering` `Anomaly Detection` `Sequential` `Benchmark`

大多数REST API测试生成器仅依据状态码和响应模式(schema)来评估每个响应,这意味着即使系统内部某个下游调用已经失败,微服务API返回的2xx响应仍可能通过校验。MIST(微服务集成与场景测试器)是一款开源工具,它结合OpenAPI文档与系统已导出至Jaeger的OpenTelemetry链路数据来生成并执行REST API测试。MIST会重放客户端在已捕获链路中调用过的操作,并推导出每次引入一个非法输入的负面测试;在每次请求之后,MIST都会检索对应的链路,报告隐藏在2xx响应背后的任何下游调用失败,且无需标注链路、学习基线或语言模型。在一项针对Istio Bookinfo服务故障场景的评估中,EvoMaster和Schemathesis均判定产品页面的200响应为通过,而MIST正确标记了其背后失败的调用,且该仓库可离线重放这一判定结果。在四个系统上生成的3,204个测试中,MIST标记出的全部665个失败均对应于该测试所操作调用的调用路径上的失败调用。MIST可生成JUnit测试和Allure报告,将每项发现与其请求和链路关联起来。

---

## 3. Co-Regulated Hierarchical Reinforcement Learning for Uncrewed Aircraft System Swarms

**arXiv ID:** 2612.45502 | [PDF](https://arxiv.org/pdf/2612.45502v1)

**作者:** Grant Phillips `[一作]` (University of Nebraska-Lincoln), Justin Bradley `[通讯]` (North Carolina State University)

**关键词:** `Robotics` `Reinforcement Learning from Human Feedback` `Robotic Intelligence` `Computational Efficiency` `Optimization` `Reinforcement Learning` `Agentic AI`

本文研究了在存在时序变化、数据包丢失和计算资源受限的条件下，为户外多智能体无人机系统（UAS）部署分布式控制策略所面临的挑战。作者提出了一种协同调节的控制策略，该策略可动态调整控制输入与智能体间通信的周期，并应用于一种分布式分层控制器：其中全局分量负责调控各编队组之间朝多个目标协同的协调，局部分量负责调控组内智能体朝各自目标推进时的协调。控制增益根据当前状态进行增益调度，同时由一个信息物理（cyber）控制器依据集群性能来调度控制与通信任务的执行，控制增益则通过强化学习求得。整个算法被部署在一个由7架定制智能体组成的集群上，结果表明，在重新审视集群算法时充分考虑计算与通信资源约束，能够在减少资源消耗的同时实现有效的集群控制，并同时提升机载即时（anytime）避碰算法的服务质量。

---

## 4. Cut-Free Piecewise Resampling: Object Integrity, Not Magnification, Governs Budgeted Small-Object Detection

**arXiv ID:** 2612.45407 | [PDF](https://arxiv.org/pdf/2612.45407v1)

**作者:** Vira Filatova `[一作]` (Covijn Ltd.), Dmytro Filatov `[通讯]` (Aimech Technologies Corp.)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Computational Efficiency` `Data-Centric Learning` `Convolutional Neural Network` `Image` `Video`

本文研究了在小目标检测中，非均匀重采样策略是否能够在相同计算开销下超越最简单的替代方案——即直接使用更大的均匀输入。作者在不改动YOLO26n的前提下于VisDrone数据集上进行实验，发现现有的大多数非均匀重采样方法——包括拼接式扭曲网格、检测器内部学习的扭曲以及各类缩放提示来源——均未能超过总开销相当的均匀输入，其中切片（tiling）最多带来0.4 AP的提升。作者识别出的一个关键因素是目标完整性：被重采样映射割裂的小目标即使被放大至少两倍，也仅在9%的情况下被检测到，而完整目标的检测率为56%。为解决这一问题，作者提出了无切割分段重采样方法，其对画面进行划分，使任何切割线都不穿过被提示的目标，并将每个分块按其自身尺度缩放后拼接到同一张画布上，供检测器一次性处理。在使用精确提示时，该方法在等开销下取得+1.95 AP的提升，相当于使用1.3倍像素所带来的收益；在静态图像上以检测器自身的前一次输出作为免费提示进行闭环使用时，可获得+1.2至+1.3 AP的提升。在第二个领域（平板计数）上，同一采样器无需重新调参即在两种计算预算下分别取得+2.9和+0.9 AP的提升；不过在小目标仅占少数的航拍视频帧上未发现收益。

---

## 5. YiMu: Direct Your Avatar in Real Time with Versatile Control

**arXiv ID:** 2612.45409 | [PDF](https://arxiv.org/pdf/2612.45409v1)

**作者:** Yanghao Wang `[一作]`, Long Chen `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Diffusion model` `Ordinary Differential Equation` `Image` `Video` `Text` `Audio` `Multimodality`

本文提出了YiMu，一个用于交互式视频生成的模型系列，能够在保持时间连贯性的同时响应一系列控制信号。第一个模型YiMu v1面向实时视听数字人（虚拟形象）生成：给定一张参考图像、一段语音参考以及文本指令流，它可联合生成同步的语音与视频，允许用户选择数字人的音色、指挥其语音与肢体动作、指定物体交互，并在生成过程中编辑场景。该方法通过两阶段的教师强制（teacher forcing）将双向的MiniMax-H3骨干网络改造为因果自回归生成——先在通用视频上进行，再在带有语音、动作和编辑时间对齐标注的数字人视频上进行——并采用因果ODE蒸馏实现少步生成，同时在长序列滚动生成上使用窗口化分布匹配蒸馏以减少误差累积、缩小训练与推理之间的差距。在分钟级交互场景上的实验表明，该方法在视觉质量、视听同步和指令遵循方面具有竞争力；借助并行执行和低精度推理，YiMu v1能够以900毫秒的首token时延流式输出768p、24帧/秒的视频。作者计划将YiMu系列扩展为支持相机控制和动作控制的流式视频生成模型。

---

## 6. Looping in Context: Node Classification with Looped Prior-Fitted Networks

**arXiv ID:** 2612.45524 | [PDF](https://arxiv.org/pdf/2612.45524v1)

**作者:** Jeongwhan Choi `[一作]` (Korea Advanced Institute of Science and Technology), Noseong Park `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Machine Learning` `Classification` `Computational Efficiency` `Explainability and Interpretability` `Graph Neural Network` `Transformer` `Graph` `Benchmark`

面向图的先验拟合网络（PFN）能够在单次前向传播中对任意图进行节点分类，但其预测在各层之间如何形成仍不明确。受表格基础模型机理研究所启发——这些研究表明网络深度实现的是迭代式精炼，且单个循环的Transformer模块即可恢复完整深度的模型——本工作考察图网络中是否也存在同样现象，其中每一层还执行一跳传播。作者针对12层NodePFN在23个基准上开展了六项机理实验，发现深度扮演两种不同角色：注意力分支在第一层负责标签传递，在后续层中则变得冗余并具有自修复能力；而消息传递分支在同配图（homophilous graph）上始终不可或缺，移除一跳所造成的损失会持续到最后一层。在NodePFN和GraphPFN中，预测形成的深度随同配性的增强而增加，二分类分析解释了为何不存在在所有同配性水平下均最优的固定深度。基于这些发现，作者提出循环式NodePFN（Looped NodePFN），即重复应用单个模块，并针对每个图在上下文中标定其深度（依据保留的带标签节点），无需梯度更新或额外参数；在仅使用十分之一参数量的情况下，其平均得分为64.0%，与12层模型的64.6%相当，尽管在异配图（heterophilous graph）上精度较低，但一旦深度确定，预测速度最高可提升5.1倍。结论是：只要为每个图选定相应的迭代次数和消息传递步数，单个模块即足以胜任NodePFN的任务。

---

## 7. FlashMimic: Fast and Precise General Humanoid Motion Tracking with Model-Free RL

**arXiv ID:** 2612.45543 | [PDF](https://arxiv.org/pdf/2612.45543v1)

**作者:** Zhanxiang Cao `[一作]` (Shanghai Jiao Tong University), Yue Gao `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Optimization` `Reinforcement Learning` `World Model` `Sequential`

本研究探讨的是：直接在刚体物理仿真中训练的离策略无模型强化学习（MFRL），在面向大规模动作库的通用人形机器人全身动作跟踪任务上，其单GPU训练效率能否与可微世界模型强化学习相匹敌。作者提出了FlashMimic——一种算法与系统协同设计的方案，融合了批次无关的残差策略、逐通道分布式价值分解、单进程双流CUDA图以及主机端锁页零拷贝动作存储。仅在单块H200 GPU上训练1.5小时，FlashMimic即在包含129,000个动作片段的动作库中实现了99.97%的无跌倒完成率，局部误差低于一厘米，平均根部漂移比同等训练预算的世界模型基线（PartyMimic）低58.9%。该方法可泛化至52个留出角色（严格成功率94.13%）、训练中被排除的LAFAN1动作（严格成功率62.45%）以及未见过的MotionDecode-228数据集，在对比方法中根部漂移最低；不过在世界模型在仰卧地面起身任务上仍保持更高的存活率。在相同引擎的受控对比实验中，MFRL智能体在平地、陡边地形、多接触起身以及不可观测扰动条件下，跟踪精度均优于作者自行实现的世界模型。该框架可在消费级GPU上以非分片方式训练，并能扩展至带高程感知的地形和第二种人形机器人形态，其硬件随机化变体无需真实世界微调即可在真实的宇树G1机器人上运行。

---

## 8. Parsimonious Bounded-Spectrum Diffusion for Graph Generation

**arXiv ID:** 2612.45481 | [PDF](https://arxiv.org/pdf/2612.45481v1)

**作者:** Guoqing Zhang `[一作]` (North Carolina State University), Chunbo Luo `[通讯]` (University of Exeter)

**关键词:** `Machine Learning` `Generation` `Computational Efficiency` `Optimization` `Graph Neural Network` `Diffusion model` `Score-based Model` `Stochastic Differential Equation` `Graph` `Benchmark`

本文所研究的任务是图生成，要求同时满足全局拓扑有效性与高速吞吐能力，而现有的图扩散模型由于面临三重困境而难以胜任：在 n 个顶点的图上采用稠密的 O(n²) 矩阵加噪、关系型 Transformer 带来的巨大浮点运算量，以及谱方法在无界邻接谱或弯曲正交群 O(n) 上运行。作者提出了高效谱图扩散模型（ESGD），它将移位对称归一化拉普拉斯算子（SNL）——即由标准 SNL 减去单位阵所得的无迹算子 S——的离线正交归一化特征向量框架 U ∈ O(n)，与顶点特征上的 O(n) 扩散以及有界特征值的处理相解耦。得分网络仅在扩散时刻 t 通过 S_t = U diag(Λ_t) U^⊤ 进行耦合，该形式消除了特征向量的符号与重数歧义；同时，度归一化将干净谱 Λ_0 约束在一个与单位高斯先验对齐的紧致 O(1) 区间内。作者证明了顶点置换不变性，建立了与度无关的谱信噪比（SNR）与得分雅可比界，并以闭式解求解了耦合的度逆问题，预测出精确的共价键边界（Δ_max⁻¹ = 0.25），并通过分子相变实验加以验证。在十一个通用与分子基准数据集上，ESGD 以毫秒级延迟和接近直接生成器的端到端浮点运算量，实现了高拓扑保真度与化学保真度；而格拉斯曼子空间审计、O(n) 李代数扰动以及迭代重训练实验则揭示了模型对未见特征空间的泛化能力、零样本新颖性以及内在的平面稳定化特性。

---

## 9. Physics-Informed Randomly Masked Observers for CBF-Based UAV Control Under Continuous Measurement Loss and Model Mismatch

**arXiv ID:** 2612.45453 | [PDF](https://arxiv.org/pdf/2612.45453v1)

**作者:** Guanlin Wu `[一作]` (Purdue University), Inseok Hwang `[通讯]` (Purdue University)

**关键词:** `Robotics` `Robotic Intelligence` `Safty and Privacy` `Recurrent Neural Network` `Ordinary Differential Equation` `Time Series` `Sequential` `Physics Related`

控制屏障函数（CBF）安全滤波器为无人机提供了一种计算高效的安全保障手段，但驱动延迟和外部扰动引起的模型失配会在连续测量丢失（黑障）期间导致估计误差不断累积，从而削弱基于CBF的安全滤波器的有效性，并可能使下一次测量到达过晚而无法避免碰撞。为解决这一问题，作者提出了PiRaMO——一种物理信息观测器，它把由标称动力学导出的物理先验与一个循环网络相结合，后者利用较早的测量值和控制输入来估计状态残差，并通过随机黑障掩码进行训练，从而能够在不同起始时刻和不同时长的黑障期间保持准确的状态估计。仿真结果表明，在对比方法中PiRaMO取得了最高的整体安全完成率，并且能够泛化到超出训练范围的延迟和侧风条件。仅在仿真环境中训练的PiRaMO在存在风扰的真实飞行中安全完成了15次飞行中的14次。

---

## 10. Zeta: One Log, Many Consumers -- A Database Family Built for AI Agents

**arXiv ID:** 2612.45476 | [PDF](https://arxiv.org/pdf/2612.45476v1)

**作者:** Gene Zhang `[一作]` `[通讯]`, Gene Zhang

**关键词:** `Databases` `Data-Centric Learning` `Computational Efficiency` `Agentic AI` `Tabular` `Sequential`

AI 智能体（AI agents）正崛起为一类新型数据库用户：它们构建并运行使用同等规模业务数据的企业应用，同时维护自身的状态——进行探索与回退、保留仅追加（append-only）的行为记录、从浏览器标签页运行到云端集群，并依赖其训练数据中出现的数据库接口。Zeta 是一个用 Rust 从零编写的数据库家族，它建立在单一的架构决策之上：事务状态存在于日志与内存之中，而非存储的数据里；所有对外提供读取服务的存储——包括带索引的行存、用于分析的列存、变更流（change stream）以及整个数据库的分支——都是该日志的消费者。这一设计为智能体带来零拷贝分支、只要保留即可回溯的任意历史视图，以及语句、保存点或分支粒度的撤销能力，并通过 PostgreSQL 与 MySQL 接口对外暴露；在兼容引擎之上还叠加了智能体记忆（Zengram）和面向智能体的查询语言（Pipette）。就扩展性而言，单个分片上的一次提交只是一次追加写入，任何读取方都无需去另一节点查询其他事务的状态，提交后没有任何需要清理的工作，而将分析负载与事务负载隔离开来，只需选择日志消费者运行在何处即可。本报告通过对生产级智能体系统的调研来确立智能体的需求，比较了 Zeta 与 Spanner、CockroachDB、YugabyteDB 和 TiDB 在事务状态存放位置上的差异，并讨论了基于 TLA+ 对其提交协议建模所得的发现；报告中每个组件都明确标注为已构建、已设计或已规划。作者指出，这是一份关于进行中工作的报告，性能评估将留待后续报告。

---

## 11. Revisiting the Parameterized Complexity of Offensive Alliance

**arXiv ID:** 2612.45405 | [PDF](https://arxiv.org/pdf/2612.45405v1)

**作者:** Sangam Balchandar Reddy `[一作]` `[通讯]` (Indian Institute of Technology Hyderabad), Sangam Balchandar Reddy (Indian Institute of Technology Hyderabad)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究进攻性联盟问题（Offensive Alliance problem），该问题旨在寻找图G的一个规模最小的非空顶点子集A，使得A的邻域中的每个顶点在A内部的邻居数量严格多于在A外部的邻居数量。作者解决了Gaikwad和Maity提出的关于该问题参数化复杂度的两个开放性问题。他们证明了该问题在以到簇的距离为参数时是W[1]-困难的，从而给出了关于该参数的否定性结果。与之相对，他们针对孪生覆盖数t给出了一个运行时间为O*(2^{2^{O(t)}})的固定参数可解算法，并针对反馈边集数f给出了另一个运行时间为O*(4^f)的固定参数可解算法。这些结果进一步拓展了该问题已知的复杂度图景——此前该问题已被证明在以反馈顶点集数为参数时是W[1]-困难的，并且已知在以顶点覆盖数和邻域多样性为参数时存在固定参数可解算法。

---

## 12. Fast Active Reconstruction by Omnidirectional View

**arXiv ID:** 2612.45434 | [PDF](https://arxiv.org/pdf/2612.45434v1)

**作者:** Hao Hu `[一作]` (Insta360 Research), Lu Qi `[通讯]` (Insta360 Research)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Optimization` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Image` `Point Cloud` `Benchmark`

本工作研究了基于无人机扫描的快速主动式三维重建问题，提出利用具有全景视场的 panoramic 视觉来克服基于透视投影方法需要频繁调整相机姿态的局限。作者提出了 FAR，一个围绕两个关键组件构建的闭环"感知—规划—采集"框架：其一是球面射线适配器（Spherical Ray Adapter, SRA），它将同步的相机位姿信息融入基于透视投影的 VGGT-Ω，从而实现具备跨窗口一致性的流式度量级全景深度预测；其二是自适应初始化机制，可根据场景尺度自动配置规划参数，以在多样化环境中实现高效探索。为支持系统性评估，作者还开发了一个统一的全景仿真平台，具备实时点云输出和标准化规划器接口，并构建了一个大规模基准数据集，提供全景观测、精确位姿和真实几何真值。在大量实验中，FAR 在规划与重建两方面均优于现有方法；值得注意的是，仅使用 RGB 全景图像，FAR 即取得了 83.3% 的覆盖率与 1017 米的平均路径长度，甚至优于获得了真实深度输入的 MAGICIAN（覆盖率 79.4%，平均路径 1400 米）。该仿真器、基准数据集与模型均已公开发布。

---

## 13. Strongly polynomial combinatorial reductions for weighted general factors and valuated jump system intersection

**arXiv ID:** 2612.45404 | [PDF](https://arxiv.org/pdf/2612.45404v1)

**作者:** Shuai Shao `[一作]` (University of Science and Technology of China), Chao Xu `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文针对组合优化中的两个问题给出了强多项式组合归约。首先，将带实权重和整数容量的n顶点多重图上的加权一般因子问题归约为O(n²)次加权f因子调用，从而为该问题提供了一个强多项式组合算法。其次，对于维数为n的赋值跳系统和一个海绵（sponge），在给定海绵的盒式包络中可行奇偶性的条件下，二者交集上的优化问题被归约为在同一系统上的O(n²)个奇偶优化问题。这两种归约在本质上都是组合性的，并在强多项式时间界内运行，为这些原本颇具挑战性的优化问题提供了高效的算法框架。

---

## 14. Searching for a Mobile Target on a Line with Crash-Faulty Robots

**arXiv ID:** 2612.45396 | [PDF](https://arxiv.org/pdf/2612.45396v1)

**作者:** Evangelos Kranakis `[一作]` `[通讯]` (Carleton University), Evangelos Kranakis (Carleton University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Robotic Intelligence`

本文研究由 k 个单位速度机器人从原点出发在实数线上进行的确定性搜索问题：目标从某个绝对值至少为 1 的未知位置出发，并以已知常速度 v（满足 0 ≤ v < 1）远离原点移动，同时至多有 f < k 个机器人可能无法探测或报告目标，且此类故障未必能通过其他方式被观测到。作者将原本针对静止目标提出的比例式搜索调度策略加以推广，并通过加权区间覆盖势函数论证建立了相匹配的下界。他们证明，当 k ≥ 2f + 2 时，最优竞争比恰为 1，即搜索可以做到完全具有竞争最优性；当 k < 2f + 2 时，令 ρ = (2f + 2 − k) / k，则最优竞争比由闭式表达式 1 + 2 · [(1 + ρ)^(1+ρ) / ρ^ρ] · [(1 + v)^ρ / (1 − v)^(1+ρ)] 给出，该表达式同时依赖于机器人数量与故障数量的比值以及目标速度。该下界对速度至多为 1 的任意连续目标轨迹均成立，且实现该下界的对抗构造无需机器人之间进行任何通信。

---

## 15. OrderAlign: What Does Reasoning Distillation Actually Transfer in No-Reference Image Quality Assessment?

**arXiv ID:** 2612.45554 | [PDF](https://arxiv.org/pdf/2612.45554v1)

**作者:** Yu Zhang `[一作]` (Xinjiang University), Hongtian Zhao `[通讯]` (Xinjiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Knowledge Distillation` `Representation Learning` `Computational Efficiency` `Classification` `Transformer` `Large Language Model` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Benchmark`

本文研究了无参考图像质量评价（NR-IQA）中推理蒸馏究竟迁移了什么：多模态大语言模型（MLLM）在预测分数前先生成质量推理文本，但推理开销高昂。在RALI（Zhao等，2026）的基础上——该方法将紧凑的视觉编码器与教师模型生成的推理嵌入对齐——作者开展了受控的推理文本编辑与表征探测实验，发现学生模型的性能对推理文本的具体措辞 largely 不敏感，即使修正了其中明显的文本错误也是如此。相反，证据表明蒸馏迁移的是一种近似有序的低维质量表征，图文推理对齐促使视觉特征在按质量排序的流形上组织。作者观察到，现有方法通过将图像逐实例匹配到被同等平均的长文本块、并依赖离散原型读出，破坏了这种有序性。为此，他们提出OrderAlign——一种通用的训练框架：保持教师推理文本不变，但按词元数量对文本块嵌入加权，以避免过度强调较短的末尾块；将图文对比对齐与源自教师的排序目标相结合；并使用岭回归直接预测连续质量分数。在七个基准上，OrderAlign在所比较的非MLLM方法中取得了最高的平均PLCC和SRCC；在六个未见数据集上，其在八个骨干网络中的七个上均较其对RALI的复现结果提升了平均相关系数。

---

## 16. Recursive Inference for Test-Time Compute Allocation in Time-Series Foundation Models

**arXiv ID:** 2612.45532 | [PDF](https://arxiv.org/pdf/2612.45532v1)

**作者:** Hui Chen `[一作]` (University of Wisconsin--Madison), Vikas Singh `[通讯]` (University of Wisconsin--Madison)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Agentic AI` `Time Series` `Sequential`

预训练时间序列基础模型通常无论任务为何，每次预测都只按相同顺序执行一遍各模块，然而不同任务可能受益于在冻结模型内部不同位置增加额外计算。本工作研究了如何在更新模型参数的前提下，将有限的推理时计算预算分配用于改善预测效果，其做法是定义"计算程序"（compute programs），即重新访问选定的连续模块、控制重复更新的次数与规模，并指定哪些词元表示被修改。每个程序的计算开销事先已知，但其预测收益必须通过实证方式衡量；为此设计了一种递归式推理流程，利用一个推理模型来提出候选程序、评估其在历史预测窗口上的效果，并依据实测结果迭代修正后续提案，最终由后段的留出窗口决定某程序是否应被部署，并在整个测试阶段保持固定。在来自14个数据集的56项任务上，该方法平均将测试集均方误差降低了4.02%，而每次预测仅需基线编码器模块评估次数的1.28倍。

---

## 17. Mapping REST API Parameters to Entity Sets for Referential-Validity Audits

**arXiv ID:** 2612.45494 | [PDF](https://arxiv.org/pdf/2612.45494v1)

**作者:** Tingshuo Miao `[一作]` (Baylor University), Eunjee Song `[通讯]` (Baylor University)

**关键词:** `Software Engineering` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

REST API 在请求的实体并不存在时仍可能返回成功，而将标识符与服务中检索到的实体进行比对的存在性审计，必须首先确定每个参数所引用的实体集合——错误的映射会导致审计错误地报告实体存在。作者提出了 Tether，一种用于该映射任务的工具：由语言模型提出候选实体集合，再由验证器借助嵌套路径或仅出现在候选集合中的样例值来确认该提议，未获确认的提议则保持未映射状态。在所述假设下，值检查是可靠的（sound），而路径检查是一种结构性启发式方法，其错误率已被量化测量。在评估之前方法即已冻结，在十个留出系统上，134 个被接受的映射中有 129 个正确；在六个部署用于测试的生产服务上，117 个中有 115 个正确；错误的映射均为非引用字段被误判为引用，而在 19 个系统上的 190 次运行中，固定模型下没有任何引用被映射到错误的实体集合。验证使九个模型的精确率提升至 0.920–0.963，而这些模型未经验证的提议精确率仅为 0.403–0.948；使用相同输入的规则能达到与模型相当的召回率，但会接受更多非引用。与最强的基于规则的替代方案（该方案是在看到这些系统上的失败案例后设计出来的）相比，模型的优势较小，且模型对 24 个值仅落在单一实体集合中的非引用，有 17 个拒绝进行映射。

---

## 18. Where Conversations Wait: Return-Aware KV Cache Placement for LLM Serving in LEO Networks

**arXiv ID:** 2612.45497 | [PDF](https://arxiv.org/pdf/2612.45497v1)

**作者:** Shuyang Li `[一作]` (Nanjing University of Aeronautics and Astronautics), Jiawen Kang `[通讯]` (Guangdong University of Technology)

**关键词:** `Networking and Internet Architecture` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Sequential`

低地球轨道卫星在地面网关连接受限的情况下，可为地面覆盖范围之外的用户运行大语言模型，但一个关键挑战在于：用户切换（handover）后的后续请求可能落到另一颗卫星上，而相应的键值（KV）缓存仍留在前一颗卫星。若在每次切换时都迁移KV缓存，会因传输可能永远不会被复用的数据而浪费星间带宽；而仅在后续请求到达时才去获取缓存，又会增大首token时延（TTFT）。为权衡这一矛盾，本文提出返回感知状态放置策略（RASP），该策略根据观测到的请求间隔估计用户返回时间，将其映射为预测访问窗口，并利用负载预测决定将空闲缓存放置于预测访问卫星还是一跳邻居卫星，在轮次结束时发起直接传输并跳过中间卫星。在对类星链星座的轨迹驱动仿真中，在周期性重选择策略下，RASP传输的空闲缓存数据比每次切换均迁移减少58.0%，在粘性切换策略下减少10.2%；同时，服务级别目标达成率在上述两种策略下分别从85.08%提升至99.15%、从85.84%提升至99.08%。与请求到达时获取相比，轮次结束时的放置策略降低了后续请求TTFT的中位数，但增大了P75–P95的TTFT和空闲缓存流量，表明其在典型情况时延改善与尾部时延代价之间存在权衡。

---

## 19. A Living Bibliography of Learning Classifier Systems

**arXiv ID:** 2612.45482 | [PDF](https://arxiv.org/pdf/2612.45482v1)

**作者:** Olgierd Unold `[一作]` `[通讯]` (Wroclaw University of Science and Technology), Olgierd Unold (Wroclaw University of Science and Technology)

**关键词:** `Neural and Evolutionary Computing` `Review/Survey Paper`

最全面的一份学习分类器系统（LCS）早期文献目录仅收录截至2014年的出版物，而后续的综述大多聚焦于特定研究主题或较短的时间段。为弥补这一空白，作者提出了一个持续更新的LCS文献目录，旨在涵盖该领域从起源至今的全部发展历程。他们考察了25份早期的文献目录与综述，这些文献共列出1,209篇互不重复的LCS相关出版物，并在此基础上通过检索文献数据库、引文追踪以及核查作者个人出版物列表加以补充。检索策略、纳入标准与记录筛选过程均依照经调整的PRISMA指南进行报告。最终形成的文献集合包含3,144条记录，其中1,935条未出现在任何早期列表中，使已知的LCS文献总量几乎翻倍。该文献目录已在GitHub上公开发布，提供可下载文件，并会随着新出版物的出现和错误的发现而持续更新。

---

## 20. Preference elicitation without a fixed method: inferring a multi-criteria method and its parameters with a prior-data fitted network

**arXiv ID:** 2612.45468 | [PDF](https://arxiv.org/pdf/2612.45468v1)

**作者:** Gilles Dejaegere `[一作]` `[通讯]` (Université libre de Bruxelles), Gilles Dejaegere (Université libre de Bruxelles)

**关键词:** `Artificial Intelligence` `Classification` `Optimization` `Reinforcement Learning from Human Feedback` `Tabular`

本文研究多准则决策辅助中如何引出决策者偏好的问题。传统方法在引出偏好之前就固定了所用方法，提问仅用于确定该方法的参数。作者提出将方法本身与其参数一并推断，采用"先验-数据拟合网络"（prior-data fitted network）——一种在模拟决策者生成的数据上一次性训练好的神经网络，它只需一次评估即可给出六种候选方法各自的后验概率以及每种方法参数的分布。模拟决策者的回答带有噪声，并可能出现无差异或无法比较的情形，而下一个问题可以被自适应地选择，以便对方法或其参数提供最大的信息量。在使用这类所选问题时，经过10个回答后，最可能的方法与真实方法一致的比例为56%，25个回答后达到80%；这一比例与用序贯蒙特卡洛方法计算出的后验所得结果相当，表明其准确性受限于回答中所含的信息量，而非网络本身。累积后验概率达到80%的最可能方法集合，在10个回答后平均包含2.8种方法，25个回答后为1.7种，并且对约十成的决策者而言包含了真实方法。由所引出模型产生的排序与决策者自身排序的吻合程度，几乎与已知真实方法时相当，且优于对所有决策者都假定单一固定方法的情形。

---

## 21. SurgFlow: Discrete-Continuous Flow Matching for Plausible Surgical Scene Graphs

**arXiv ID:** 2612.45441 | [PDF](https://arxiv.org/pdf/2612.45441v1)

**作者:** Pietro Palombini `[一作]` (National University of Córdoba), Yousef Yeganeh `[通讯]` (Aalto University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Graph Neural Network` `Transformer` `Flow-based Model` `Stochastic Differential Equation` `Graph` `Biomedical Data`

手术场景图将类别语义与连续空间布局相结合，但此类场景上的分布此前尚未被建模，因而没有可供采样、补全或查询的先验可用。本文提出SurgFlow，一种混合流匹配框架，可联合生成语义与几何：节点与边的标签在连续时间马尔可夫链上演化，边界框沿从噪声出发的最优传输路径演化，并由一个联合图Transformer捕捉两种模态之间的依赖关系。通过为每种模态分配各自的加噪时间，概率路径被替换为定义在单位正方形上的概率曲面，作者证明由此得到的采样器可沿该曲面上任意单调时钟将噪声传输至数据，从而将条件化与评分归结为推理时的时钟选择。这一设计在两个方向上都能给出精确的总体层面条件采样器，并通过掩码源给出场景图的伪似然。在Endoscapes-SG201上，SurgFlow在十一个生成指标中的九个上取得最佳值（其余两个上位列第二），且所学先验生成的合成图能够提升关系预测、区分损坏场景与有效但未见过的场景，并在无需参考标注的情况下对视觉-语言模型的预测进行排序。

---

## 22. Learning Coordinate Systems in Finite-Field Neural Networks: Sample Complexity, Representation and Arithmetic Limitations

**arXiv ID:** 2612.45490 | [PDF](https://arxiv.org/pdf/2612.45490v1)

**作者:** Athanasios Angelakis `[一作]` `[通讯]` (Research Institute CODE, UniBw Munich), Athanasios Angelakis (Research Institute CODE, UniBw Munich)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Computational Efficiency` `Optimization`

本文利用六项合成任务，研究了投影选择、阈值拟合与模块化聚合如何影响有限域神经网络分类器在素数域上对输入进行正确分类的能力。作者提出一种流程：按投影值与标签的绝对相关性对投影进行排序，在相同样本上拟合阈值，并将分类器嵌入隐藏层宽度为(5,5,3)的网络中。在无放回均匀采样且标签无噪声的条件下，他们对该流程在给定并列规则下证明了相匹配的样本复杂度界，表明对于素数 q≥5、d≥2 且 0<δ≤1/2，置信度为 1−δ 时最坏情形的标签预算量级为 min{q^d, d log q + q log(1/δ)}。当 d=2 且素数 q∈{127,251,257,509} 时，在 1,024 个标签下，每个固定可逆映射与任务的联合成功率的已证明下界均超过 97.1%。在异或（XOR）实验中，使用 128 个标签时平均测试准确率可达 99.41%，但 128 个分类器中仅有 79 个在整个定义域上完全精确；而在 1,024 个标签时，全部 128 个分类器均达到完全精确。在统一的随机稠密更新基下对齐初始权重，可使局部搜索下的平均全定义域准确率提升 20.71 个百分点。当 q=5、d=8 时，一个更宽的分类器在每项任务上用 2,000 个标签在 16 个映射上恢复了所有坐标轴，但对其模块化读出在全定义域极限下的 ℓ₁ 球仅达到 77.07%，ℓ₂ 球仅达到 72.66%；作者指出，在固定 q 时对 (q^d−1)/2 个候选进行穷举筛选会带来关于 d 的指数级开销。

---

## 23. Near-Optimal Pattern Matching under Weighted Edit Distance for Incompressible Patterns

**arXiv ID:** 2612.45528 | [PDF](https://arxiv.org/pdf/2612.45528v1)

**作者:** Tomasz Kociumaka `[一作]` (Max Planck Institute for Informatics), Jakob Nogler `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Text`

带编辑模式的匹配问题（Pattern Matching with Edits）要求：给定长度为 n 的文本 T、长度为 m 的模式串 P 以及阈值 k，找出 T 中所有与 P 的编辑距离不超过 k 的子串的起始位置。已有的条件下界（conditional hardness）结果表明，Õ(n + n/m · k^(2-o(1))) 时间是我们所能期望的最好界，但该界在一般情况下是否可达仍是一个开放问题。近期工作表明，在四列正交向量假设（four-list Orthogonal Vectors Hypothesis）下，即使当 n = Θ(m) 且 k = Θ(√m) 时，一般问题也需要 k^(8/3-o(1)) 的时间，不过这些困难实例涉及高度重复的模式串。本文证明，对于不可压缩的模式串——具体而言，当子串复杂度 δ(P)（一个基于不同子串数量的标准重复度度量）超过 2k 一个常数因子倍时——存在一个随机化算法可在 Õ(n + n/m · k²) 时间内求解，这在正交向量假设下于次多项式因子范围内是最优的。该算法还可推广到加权编辑距离情形，对于取值在 1 到 W 之间的整数编辑代价，可在 Õ(n + n/m · W³k²) 时间内完成求解。

---

## 24. Yes, Follow the Leader! On Optimal Gaussian Scanning

**arXiv ID:** 2612.45534 | [PDF](https://arxiv.org/pdf/2612.45534v1)

**作者:** Tohar Yair Simchi `[一作]`, Oron Sabag `[通讯]`

**关键词:** `Information Theory` `Optimization` `Sequential`

本文研究在 n 个独立高斯信道上进行最优序贯扫描的问题：其中一个信道携带已知幅度的信号，接收机必须决定何时停止监听并宣布选择哪个信道。作者证明了一个自 1966 年以来一直存在争议的论断，即在均匀先验下，遵循最有可能的信道（follow-the-leader，简称 FTL）策略可最小化达到任一目标置信水平所需的平均时间。其逆命题证明给出了任意扫描策略为使后验概率的几何均值（GM）达到给定值所需的平均时间的下界，并证明理想 FTL 可以达到该下界，其做法是首先在各竞争者等可能的状态下达到每一个 GM 水平，而这正是在该 GM 水平上使后验最大后验（MAP）错误概率最小化的构型。由于理想 FTL 在有限时间内可能需要无穷多次切换，作者提出了一种称为 δ-FTL 的轻微修改策略，它能以任意接近最优的平均时间达到目标置信水平。所得的精度—平均时间曲线还给出了最坏信道准则下的最小平均时间以及最优时间惩罚贝塞尔风险。由此可直接得到两个推广结果：在单位范数线性测量下，领先者与其竞争者平均值之间的归一化差可将最小平均时间降至信道选择所需时间的 (n−1)/n；而对于诸如 Shannon 熵和 Rényi 熵等后验损失函数，该优化问题可归结为选择目标 GM 水平的分布。对于具有任意全支撑先验的三个信道情形，作者确定了最优的时间惩罚贝叶斯风险及相应的停止规则与观测规则，这些规则由两条边界曲线刻画，分别决定何时停止，以及在继续观测时何时观测领先者、何时观测次优者。

---

## 25. How Many Agents Can an LLM Route Over? Accuracy, Latency, and Cost in a Production Multi-Agent Routing System

**arXiv ID:** 2612.45484 | [PDF](https://arxiv.org/pdf/2612.45484v1)

**作者:** Yue Zhang `[一作]` (Amazon Web Services), Radhika Bhargava `[通讯]` (Amazon Web Services)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Retrieval` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Benchmark`

随着多智能体系统中子智能体（工具或技能）数量的增长，大规模路由成为关键瓶颈：在函数调用接口或提示词中朴素地罗列所有子智能体会因上下文长度有限、注意力衰减以及难以承受的延迟与成本而失效，而现有方案——在精选的工具使用数据集上微调检索模型，或用执行前轨迹丰富嵌入文本——则不利于部署。作者提出一种三阶段、免训练的流程，将语义检索、交叉编码器重排序与大模型选择相结合，全部采用现成模型。在从 AWS Support 生产流量中筛选构建的、包含 1,200 多个子智能体的企业内部路由数据集上验证表明，该方法在路由性能、延迟与成本之间取得了平衡，尤为突出的是，仅以 Opus 模型 10% 的成本便将较小的 Haiku 4.5 模型的路由性能提升至 Opus 4.8 的水平。在一个包含 9,700 多个子智能体的公开基准上，该免训练方法取得了与微调模型相当的性能。论文还分享了生产部署经验、消融研究，以及对大模型可有效路由的容量范围的考察，为构建大规模智能体路由系统提供了实践指导。

---

## 26. An Interactive Self-driving Laboratory for Robot Component Discovery: Fingertip Design as a Case Study

**arXiv ID:** 2612.45486 | [PDF](https://arxiv.org/pdf/2612.45486v1)

**作者:** Johannes Ringwald `[一作]` (Technical University Munich), Sami Haddadin `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization`

在接触密集型真实任务中的机器人部署受到缓慢且易错的硬件设计流程的制约，而该流程长期受困于仿真到现实的差距。为解决这一问题，作者提出了协作式机器人发现与综合（Cooperative Robot Discovery and Synthesis, CRDS），这是一种以专家为中心的交互式机器人及工程实体发现范式，它将人类专业知识与人工智能设计辅助以及基于实验结果的反馈相结合，用于外生式物理演化优化，从而把"自驱动实验室"这一概念从自动化科学实验拓展到工程实体发现。作为一个具体实例，他们提出了 REACTOR——被称为首个领域专用的自驱动工程实验室，它可在人类引导的"人工物理演化"（Artificial Physical Evolution, APE）循环内，自动完成面向可变形物体操作的机器人指尖的物理综合、测试与演化优化。在 REACTOR 中，外生式 APE 发现了新型指尖，使机械臂能够精确按压行程深度为 3 毫米的未知弹簧式按钮；所得设计还可实现稳固的单臂或双臂牵拉未知材料，包括拉力高达 50 牛顿的绳索，以及在七种受试织物中的六种上实现高达 52 牛顿的牵拉，且未观察到滑移或材料损伤。一项互补的建模分析表明，对于配备 10 个 AI 设计助手、设计速度达到人类 10 倍的 CRDS 系统，设计与综合的加速潜力约为 150 倍，这预示着机器人设计与综合的规模化开展方式或将发生转变。

---

## 27. Data-Efficient Forecasting for Compressed Air Systems: Retraining Instead of More Data

**arXiv ID:** 2612.45444 | [PDF](https://arxiv.org/pdf/2612.45444v1)

**作者:** Vincent Bezold `[一作]` (EEP Institute, University of Stuttgart), Alexander Sauer `[通讯]` (Fraunhofer IPA)

**关键词:** `Machine Learning` `Computational Efficiency` `Data-Centric Learning` `Recurrent Neural Network` `Time Series` `Tabular` `Benchmark`

压缩空气系统是应用广泛但能耗极高的工业公用设施，因此需求预测成为提升能效与实现智能系统控制的重要手段，同时也是实现更优化的压缩机调度以及在柔性制造环境中将压缩空气储能作为缓冲环节加以利用的前提条件。本研究探讨了重训练策略如何提升预测的鲁棒性并降低对大规模历史数据集的依赖，使用两个真实工业数据集，在三种代表性预测模型——岭回归（Ridge回归）、ExtraTreesRegressor和长短期记忆网络（LSTM）——之间进行基准对比，考察了不同预测时域、训练数据量和重训练频率下的表现。作者报告指出，即使训练数据大幅减少，重训练对于维持预测精度仍至关重要；采用每周重训练的方式，可使复杂模型在数据集规模缩减高达90%的情况下依然保持性能，从而同时降低数据需求和计算开销。这些结果表明，重训练可使模型无需漫长的数据采集阶段即可提前部署，为在工业约束条件下实施预测系统提供了实用指导，并有助于压缩空气系统中预测控制的高效集成。

---

## 28. Fused PointConv: High-Performance Point Cloud Processing via Kernel Fusion and Inverse KNN Index Mapping

**arXiv ID:** 2612.45445 | [PDF](https://arxiv.org/pdf/2612.45445v1)

**作者:** Logeswaran Sivakumar `[一作]` (Oregon State University), Li Fuxin `[通讯]` (Oregon State University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Optimization` `Convolutional Neural Network` `Point Cloud`

点云上的离散卷积是基于点网络中的核心操作，其实际性能瓶颈在于内存访问和GPU利用率不足而非计算本身，因为标准实现将该算子拆分为邻域聚合、核权重计算和线性投影等独立阶段，需在全局内存中实例化每一个中间张量，并在反向传播时依赖原子操作。针对这些瓶颈，作者提出三项优化：一是融合核流水线，将PointConv的所有阶段合并，并将中间结果暂存于片上共享内存；二是逆向KNN索引映射，为每个输入点预先计算引用它的输出点，从而将反向传播中的原子梯度散射转换为无冲突的聚集；三是借助CUTLASS批量GEMM实现张量化计算。在NVIDIA H100上针对点数多达40万的点云进行的评估表明，该方法的前向执行速度最高可达未融合基线的1.9倍，反向执行速度最高可达1.6倍，前向与反向在核层面的加速比均为1.8倍，同时保持了完整的核占用率，并将反向传播的DRAM流量降低了15%。据报道，这些改进能够为要求严苛的三维感知任务提供可扩展的高性能点云学习能力。

---

## 29. Sol-Attn2: Unifying Attention Sparsification and Quantization for Efficient Video Generation

**arXiv ID:** 2612.45446 | [PDF](https://arxiv.org/pdf/2612.45446v1)

**作者:** Haopeng Li `[一作]` (NVIDIA), Enze Xie `[通讯]` (NVIDIA)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Diffusion model` `Video` `Image`

扩散Transformer在视频生成中面临长序列二次注意力带来的推理瓶颈。尽管注意力稀疏化与量化都是公认的加速手段，但在前沿的Blackwell GPU（如B300）上简单地将二者结合并不能叠加加速效果：一旦块稀疏与4比特矩阵乘法降低了计算时间，延迟便转由softmax开销以及为保持量化精度而必需的、I/O密集的逐块键平滑（key smoothing）所主导。作者观察到，逐块键平滑所需的token到块的粗粒度分数，与未被选中块的质心近似所使用的分数是一致的，并基于这一洞见提出了Sol-Attn2——一种通过两个核心思想对稀疏化与4比特量化进行协同设计的注意力机制：精确或近似执行（exact-or-approximate execution）与以近似充当平滑（approximation-as-smoothing）。在单次在线softmax过程中，片上粗粒度分数将键块划分为两条路径：未被选中的块复用这些分数进行质心近似，而被选中的块执行4比特注意力计算，并作为键平滑补偿被折叠回来以抵消残余量化误差，且不产生额外的HBM I/O。此外，注意力分数通过次正规数映射编码直接转换为NVFP4概率，从而绕过缓慢的特殊函数单元并保持高保真度。在NVIDIA B300上，Sol-Attn2在80%稀疏度下将10秒MiniMax H3视频生成的注意力计算加速8.3倍、端到端加速1.62–2.05倍，且无需训练；同时它还将2K视频精修加速3.32倍、4K图像编辑加速1.38倍，并保持生成质量；当进一步与Sol-Engine和W4A4 QAD结合时，10秒视频生成可实现4.69倍加速（13.3秒）。

---

## 30. GWM-Elysium-v1: Towards Agent-Driven World Models for Real-Time Omni Streaming Interaction

**arXiv ID:** 2612.45408 | [PDF](https://arxiv.org/pdf/2612.45408v1)

**作者:** Dianyi Wang `[一作]`, Yu Qiao `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Computational Efficiency` `Optimization` `Transformer` `Agentic AI` `World Model` `Diffusion model` `Image` `Video` `Text` `Audio` `Multimodality` `Benchmark`

实时交互式世界建模既需要推理世界的演化方式，又需要以丰富的视听细节渲染这些变化，同时在多次交互之间保持一致性，而这正是面向离线合成的传统生成模型所无法解决的挑战。作者提出了 GWM-Elysium-v1，一种由智能体驱动的实时全模态流式交互式世界模型，它通过共同设计的 Omni Planner（全模态规划器）与 Omni Streaming Renderer（全模态流式渲染器），围绕有状态的多模态参考序列，将基于智能体的规划与实时视听生成统一起来；该参考序列作为统一的控制协议，把高层意图连接到细粒度生成，并在多次交互中维持持久的世界状态。为实现实时交互，作者将双向基座模型转化为少步、可控的因果全模态流式渲染器，并在七项任务间共享；同时引入分段对齐的评分机制与切换前帧上下文，使 238 个多轮会话中的接缝断裂率从 17.5% 降至 0.6%。该系统还集成了实时服务与空间渲染，以支持几何一致的空间流式交互。GWM-Elysium-v1 在全部五个基准上均优于其双向基座模型，超越专用编辑器与渲染器，并在 RefVIE-Bench、WorldDraft 以及 SolarRenderer-Bench 的泛化划分上取得排名第一，领先于领先的商业模型，展示了智能体驱动的全模态流式生成作为交互式世界建模统一基座的潜力，可应用于实时创作、对话式虚拟形象、空间探索、具身化游戏以及沉浸式交互体验等场景。

---

## 31. Beyond Warm Starts: When Does Better Discovery Translate into Better Self-Improvement?

**arXiv ID:** 2612.45398 | [PDF](https://arxiv.org/pdf/2612.45398v1)

**作者:** Hang Diao `[一作]` (Zhejiang University), Fan Zhang `[通讯]` (Zhejiang University)

**关键词:** `Machine Learning` `Optimization` `Meta Learning` `Transformer` `Large Language Model` `Agentic AI` `Ordinary Differential Equation` `Benchmark` `Physics Related`

本文研究了在自我改进智能体中，更优的发现（discovery）何时能够转化为更优的自我改进，并指出以"迄今最优候选"来评估此类智能体会掩盖有限反馈是否真正能够部署这些发现或筛选出有用的父代。在十项多保真度物理任务上保持完全相同的表达能力条件下，冻结权重模型（qwen4-max、deepseek-v4-pro）在32个两轮池中有21个优于一个较强的经典规则（ARD-Var），但在32个独立起始区块中，Qwen仅有14个实现了实际部署增益（−.00720），DeepSeek仅有11个（−.00760），表明更优的发现并不能可靠地转化为部署增益。在后续源提案中有87.7%–92.0%启用了递归宏，但这相较于池化蒸馏或无库（L0）并未带来一致的迁移优势，这一点在2×2跨模型偏微分方程（PDE）研究中同样成立；在共享历史条件下对192组随机父代-编辑对的分析显示，编辑反馈胜出者并未带来发现增益（−.00081，p=.457）。在四轮在线PDE/ODE实验（20个新起始区块）中，交叉策略结合60×4检查将下行风险较贪心搜索降低了98%（p_Holm=.0146，有害率从35%降至2.5%），且未提高平均增益（−.0176，p=.178），同时拒绝了24项增益中的17项和13项损失中的12项。在一项预注册的64区块在线装箱与调度验证实验（1,152次调用，97.5%的有效槽位，64个活跃区块中有63个）中，冻结的三动作选择性门控比速率匹配的随机接受高出+.609个百分点（p=3×10⁻⁵ < α=.025），将原始下行质量削减了77%（p_Holm=4×10⁻⁵），同时保留了90%的原始增益，并以减少68.6%的审查次数优于均匀审查策略+.331个百分点（p_Holm=.0314）。

---

## 32. Optimizer Choice at Fixed Token and Time Budgets in Small Transformer and Mamba-2 Language Models

**arXiv ID:** 2612.45397 | [PDF](https://arxiv.org/pdf/2612.45397v1)

**作者:** Kavin Ravi `[一作]` `[通讯]` (Chapman University), Kavin Ravi (Chapman University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Hyperparameter Search` `Transformer` `Large Language Model` `Text` `Benchmark`

本研究考察在以词元数或实际墙钟时间衡量成本时，优化器选择如何影响语言模型预训练，比较了AdamW、Muon、Shampoo和采样Fisher K-FAC在约1.5亿与3亿参数的Transformer和Mamba-2架构上的表现。每种先进优化器仅作用于相同的隐藏层线性矩阵，其余参数由AdamW处理；评估协议在最终运行前即已冻结：通过376次校准运行在6710万训练词元处筛选配置，随后用48次最终运行在5.369亿FineWeb-Edu词元上训练，并采用三组配对随机种子。在该协议下，没有一种先进优化器在AdamW完成训练的时刻取得低于AdamW的验证损失；K-FAC在Mamba-2上平均验证损失优势为0.0010和0.0055纳特/词元，但需要1.98倍和2.85倍的训练时间，且测试集上的差异符号不一；而Muon在Transformer上于筛选预算处领先AdamW 0.87纳特/词元，但在3亿参数Transformer上最终落后0.2233纳特/词元。对额外九次运行的事后分析显示，Muon解耦的权重衰减系数0.1在与学习率相乘后，使矩阵每次更新的收缩速度比AdamW快7至200倍；在不对其他超参数重新调优的情况下，将该系数重新缩放以匹配收缩速率后，Muon在3亿参数Transformer上跨三个种子领先AdamW 0.1186纳特/词元，在AdamW完成时刻领先0.0715纳特/词元，单种子结果显示在1.5亿参数Transformer上领先0.1564纳特/词元，在两种Mamba-2模型上与AdamW相差在0.02以内。作者据此认为，冻结协议下Muon的结果反映了其未经调优的衰减设置以及较短的筛选预算，并指出校准过程消耗了所记录的658个GPU小时中的35%。

---

## 33. An AI-Augmented Holistic Approach to Building Maintenance

**arXiv ID:** 2612.45553 | [PDF](https://arxiv.org/pdf/2612.45553v1)

**作者:** Nelson Atangana `[一作]` `[通讯]`, Nelson Atangana

**关键词:** `Artificial Intelligence` `Optimization` `Large Language Model` `Tabular` `Time Series`

本文提出了一种面向商业建筑的维护计划重构方法，该方法在大型语言模型（LLM）的辅助下，于一个多专业技术商业设施组合中开发并应用，且作者明确将其定位为一种可复现的方法描述，而非一项新颖发现。该方法包含五个组成部分：一个具有关联性、时序性与可追溯性的资产基础数据模型；一种基于所需作业而非既定例行任务数量的覆盖度定义；一个区分固定工时与单位工时的作业量模型；一种用于计划日历锚定的混合整数线性规划（MILP）公式及其必要的可行性条件；以及对LLM辅助与确定性计算之间任务划分的明确界定。在一个跨度为53周的匿名化真实排程上，对锚点进行模拟再平衡后，落在[25, 45]小时管理区间之外的周数由24周降至1周，同时保持年度作业量约为1,800小时不变，而剩余的那一个超区间周对应的负荷与论文中确立的理论下界相一致。在20个合成算例上，与贪心启发式算法相比，MILP求解使周峰值平均降低3.8小时，该差异经配对Wilcoxon检验确认为统计显著（p < 1e-5）。LLM的具体贡献在本研究中未予量化；作者提出了评估该贡献的协议，但未报告该维度的结果。

---

## 34. False Certainty in Generative Image Compression: Rate-Distortion-Risk and Certified Deployment

**arXiv ID:** 2612.45547 | [PDF](https://arxiv.org/pdf/2612.45547v1)

**作者:** Nikolay I. Kalmykov `[一作]` (Skolkovo Institute of Science and Technology), Anh-Huy Phan `[通讯]` (Skolkovo Institute of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Generation` `Safty and Privacy` `Anomaly Detection` `Auto Encoder` `Image`

确定性生成式图像编解码器仅输出单一重建结果，无法传达不确定性，而良性的信源扰动可能跨越量化边界，产生语义不同但同样合理的重建，作者将这一现象称为"虚假确定性"。为量化这种不稳定性，本文引入了编码器端由K次重编码构成的"轨道"，并表明在所有测试的生成式解码器上，这种不稳定性均呈重尾分布；在最低生成码率下，多达97%的图像超出了以0.164比特每像素运行的固定均方误差参考值的第95百分位离散度。作者提出了一个率-失真-风险框架，其中M个层级中的每一层都按目标水平α进行校准，在实验中产生约2α的边际危害，并证明在可交换性条件下，对每层采用α/M的保形风险控制可将有害生成式输出的概率控制在α以内。系统还附带一个132字节的误差图，用于帮助接收端定位重建误差。在一项预注册的用户研究中，在0.0156比特每像素的码率下，三名评分者通过多数投票判定400组图像对中有64%发生了内容改变。所提出的路由评分在检测交付DINOv2特征误差最大的10%图像时，受试者工作特征曲线下面积至少达到0.996，但在检测基于面板评分的危害时仅为0.52，表明自动化特征空间检测与人类感知的语义改变之间存在显著差距。

---

## 35. Connecting Sight and Sound: Benchmarking Audio-Visual Scene Graph Generation

**arXiv ID:** 2612.45514 | [PDF](https://arxiv.org/pdf/2612.45514v1)

**作者:** Yuanqing Wang `[一作]` (University of Texas at Dallas), Yapeng Tian `[通讯]` (University of Texas at Dallas)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Vision Language Model` `Video` `Audio` `Multimodality` `Graph` `Benchmark`

许多视频理解任务侧重于识别实体与事件，却忽视了赋予内容意义的实体间关系。本文提出了视听场景图（Audio-Visual Scene Graph, AVSG）基准，要求全模态模型将视频片段概括为结构化的场景图，其中以可见实体和声音作为节点，以视觉—视觉、视觉—听觉和听觉—听觉关系作为带类型的边。该基准包含从455个源视频中抽取的1,024个片段，配有经人工校正的参考图，采用盲评边审核进行质量评估，并以确定性方式对预测结果打分，不依赖大语言模型评审。在对十二种模型配置进行评估后，作者发现关系得分始终落后于节点识别得分，且模型排名会随所评估的关系类别而变化。消融实验表明，移除音频会使Gemini-3.1-Pro的听觉—听觉F1值从0.762降至0.459，而LoRA微调使Qwen2.5-Omni在留出片段上的总体F1值从0.406提升至0.638；不过，微调是否专门提升了音频输入对听觉—听觉关系的增益仍无法得出确定结论。作者在GitHub上公开了标注数据、已保存的预测结果和评测代码，使AVSG成为衡量视听关系理解能力的可量化目标，能够区分模型识别出了什么以及如何将视觉与听觉联系起来。

---

## 36. An $O(k \log n)$ competitive algorithm for $k$-chromatic generalized sorting with priced information

**arXiv ID:** 2612.45544 | [PDF](https://arxiv.org/pdf/2612.45544v1)

**作者:** Mayank Goswami `[一作]` (City University of New York), Riko Jacob `[通讯]` (IT University of Copenhagen)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文研究了 k-染色设定下带价格信息的排序问题：输入由 k 个集合构成，总规模为 n，并给定一个 k×k 的对称非负代价矩阵 C(i,j)，表示将集合 V_i 中的关键字与集合 V_j 中的关键字进行比较所需的代价，目标是以最小代价完成所有元素的排序。作者给出了一个随机化算法，其竞争比为 O(k log n)，从而解决了 Charikar、Fagin、Guruswami、Kleinberg、Raghavan 和 Sahai 在其原始工作（STOC 2000）中针对 k=2 情形提出的公开问题。该结果也排除了 O(1)-染色实例作为 ω(log n) 下界候选的可能性，而后者曾是该领域的一个主要开放问题。在 k=n 且最多可能存在二项式 (n,2) 种不同代价的一般设定下，Gupta 和 Kumar（FOCS 2001）的先前工作给出了一个 O(n) 竞争的算法，而 Jiang、Wang、Zhang 和 Zhang（ICALP 2024）在不同代价的数量为 o(log n) 时给出了竞争比为 o(n) 的算法。当前结果刻画了一类有趣的实例：尽管其含有 Ω̃(n^{2−ε}) 种不同的代价，却仍存在竞争比为 Õ(n^{1−ε/2}) 的算法。

---

## 37. A Modulo-$Δ$ Entropy Power Inequality with Shannon's EPI as Its Large-Period Limit

**arXiv ID:** 2612.45513 | [PDF](https://arxiv.org/pdf/2612.45513v1)

**作者:** Mustafa Kesal `[一作]` `[通讯]`, Mustafa Kesal

**关键词:** `Information Theory` `Physics Related`

本文研究如下问题：仅利用周期以及两个独立随机变量各自的熵，来界定二者取模周期 Δ 之和的微分熵。其关键机制在于让圆上的热流在有限时刻停止，并以未知的输出熵来界定重排后输入的空间矩，从而得到一个独立于实直线熵幂不等式（EPI）的下界。所导出的界以及可达输出熵的下确界，在参数 m = log Δ − max(h₁, h₂) 趋于无穷时，都从下方一致地（关于熵差一致）收敛到 Shannon 表达式。通过令周期增大并去除支集限制，作者给出了 Shannon 标量 EPI 的一个无需矩假设的证明。利用这一推论，他们对取模（wrap）过程中损失的熵给出界：求解一个标量方程即可得到一个至少与热流界同样强的界，且当 m ≥ 1 时其与 Shannon 表达式相差不超过 ((1 + log m)/m)² 纳特；而在熵相等的情况下，另一个论证将到该下确界的差距界定为 log(1 + 4e^{−m}) 纳特。主要结果已在 Lean 中形式化。

---

## 38. Why Memorize When You Can Mutate? A Stateless Defense Against Query-Based Black-Box Adversarial Attacks via Learned Model Diversity

**arXiv ID:** 2612.45480 | [PDF](https://arxiv.org/pdf/2612.45480v1)

**作者:** Guoming Wu `[一作]` (George Mason University), Qiang Zeng `[通讯]` (George Mason University)

**关键词:** `Cryptography and Security` `Classification` `Adversarial Attack` `Safty and Privacy` `Convolutional Neural Network` `Image`

针对基于查询的黑盒攻击，有状态防御方法依赖于检测历史查询中的模式，但当从其他模型迁移而来的对抗样本在首次请求时就能欺骗分类器时，这类防御仍然脆弱。为解决这一问题，本文提出了DISSENT——一种无状态防御方法，利用学习到的模型多样性来限制对抗样本的可迁移性：它并非简单地在多个模型之间切换（若相同的扰动能够同时欺骗所有模型，则切换几乎无法提供保护），而是通过对一个冻结的骨干网络进行贝叶斯低秩适配（LoRA）来学习一个多样化的模型变体分布，其中各变体在干净输入上被训练为保持一致，同时每个变体都学会针对其他变体所生成的对抗样本预测出正确标签。每次查询仅由一个独立采样的变体通过一次前向传播进行应答，无需投票或聚合，因此即便是使用期望变换（EOT）对多次响应取平均的自适应攻击者也会面临迁移难题，因为能够欺骗平均模型的样本在应答下一次查询的变体上仍可能失效。作者在线性模型设定下给出了理论分析，推导出针对精确平均间隔优化的样本欺骗一个新采样变体的概率。在实验方面，作者在CIFAR-10和ImageNet上针对标准查询攻击、以及在CIFAR-10上针对EOT和迁移攻击对DISSENT进行了评估：在使用ResNet-50的CIFAR-10上，将每个样本的平均响应次数从1次增加到30次，Square Attack下的条件鲁棒准确率仅从62.8%降至59.5%，而最强的随机化基线方法Adv-BNN在相同设定下仅保留23.1%；此外，在CIFAR-10上针对从代理模型迁移而来的对抗样本，DISSENT在对比的防御方法中取得了最高的鲁棒准确率。

---

## 39. ORPilot 0.2: Improving Modeling Reliability through Solution Validation and Retrieval Augmented Generation for Intermediate Representation

**arXiv ID:** 2612.45556 | [PDF](https://arxiv.org/pdf/2612.45556v1)

**作者:** Guangrui Xie `[一作]` `[通讯]`, Guangrui Xie

**关键词:** `Artificial Intelligence` `Optimization` `AI Code Assistant` `Retrieval` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Benchmark`

本文提出了 ORPilot 0.2，这是面向运筹学建模的开源智能体 AI 系统 ORPilot 的扩展版本，引入了两种机制以提升建模可靠性：可执行解验证以及面向中间表示（IR）组件的检索增强生成（RAG）。解验证机制使用一个大语言模型智能体，在成功求解后编写一个 Python 程序，仅依据问题描述重新计算目标函数值与约束值；若发现任何不一致，则拒绝该最优解，并将反馈回传给代码生成智能体以重新生成建模代码。面向 IR 组件的 RAG 机制通过倒数排名融合分数对参考问题进行排序，该分数综合了关键词匹配、嵌入相似度以及共享的建模模式，随后将排名前三的问题示例及其 IR 加入 IR 生成智能体的提示中。这两个组件的有效性在 IndustryOR、NL4OPT 和 NLP4LP 三个基准上进行了评估，实验结果表明，解验证组件与面向 IR 的 RAG 组件均提升了解题准确率和 IR 生成准确率，但代价是运行时间和 token 用量有所增加。

---

## 40. Erosion Is Not Evidence of Inheritance: Separating Model Imitation from Refusal Behavior in LLMs

**arXiv ID:** 2612.45533 | [PDF](https://arxiv.org/pdf/2612.45533v1)

**作者:** Ethan TS. Liu `[一作]` (University of California, Berkeley), Nishit Anand `[通讯]` (University of Maryland)

**关键词:** `Machine Learning` `Safty and Privacy` `Reinforcement Learning from Human Feedback` `Knowledge Distillation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本文考察了对语言模型进行微调以模仿其他模型是否会产生安全方面的后果，并从行为层面——即模仿是否会在安全行为上产生针对目标模型的趋同——和表征层面——即模型之间良性的激活差异是否在因果上促成拒答行为——两个角度来研究这一问题。作者构建了一个包含12个模型的矩阵，覆盖四个目标输出数据集，发现监督微调（SFT）和直接偏好优化（DPO）对有害顺从率造成的平均变化很小（SFT后为+0.02%，DPO后为+0.77%），且各单元格之间的差异范围与自模仿对照组所呈现的差异范围相当。尽管总体变化很小，但以目标模型为参照的比较显示，SFT确实产生了向被模仿模型安全行为的弱趋同：在源模型固定效应下，其朝向目标模型有害率的斜率为0.13（95%置信区间为0.02至0.62），这排除了完全迁移，但并未排除在模仿所达到的水平上发生部分迁移；而在DPO之后，这种趋同进一步减弱。在表征层面，消融一个习得的拒答子空间会显著提高有害顺从率（+45.63%），而消融良性的跨模型激活对比所产生的效应与范数匹配的随机方向并无差异（+1.44%对+0.58%，p=0.225）。总体而言，作者得出结论：模仿并不会一致地削弱拒答行为，SFT仅产生针对目标模型的弱安全行为趋同，且该趋同在DPO后被进一步减弱。

---

## 41. Gifted Education for Capable LLMs: What Sparse Teaching Improves When Every Answer Is Right

**arXiv ID:** 2612.45520 | [PDF](https://arxiv.org/pdf/2612.45520v1)

**作者:** Yiwei Liu `[一作]` `[通讯]` (The Chinese University of Hong Kong, Shenzhen), Yiwei Liu (The Chinese University of Hong Kong, Shenzhen)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文借鉴资优教育（gifted education）的相关理念，研究了当准确率已接近上限时，稀疏的上下文教学（sparse in-context teaching）能在多大程度上改善大语言模型的表现。在200道程序性数学题上，gemini-4-hydrogen 在五个累积课程层级中的每一层级都对全部200道题给出了正确答案及完整推导过程，然而一个平均增加321个提示词元、且未要求简洁作答的课程，却使生成词元数减少了22.71%、实际运行延迟降低了22.52%、书面长度缩短了23.60%。评估进一步扩展到 gpt-6-luna、gpt-6.1-terra 和 qwen3.8-flash，四个模型在五个层级下共4,000条回复均完整生成、未被截断。研究表明，教学能够纠正错误、提升模型在已能解答题目上的效率，并帮助模型识别数学结构：在涉及等待时间的模式问题上，全部83个以马尔可夫方程开头的基线解答，在经历一次涵盖题目变体的课程后，均转变为基于重叠结构的鞅方法。课程内容的适用范围被证明至关重要——仅限于一维积分的指导，会使四个模型在二维单纯形问题上的生成量增加，而过于宽泛的指导所增加的提示词元可能超过其在生成端节省的词元。在二折交叉验证中，针对模型、主题和题目层级定制课程，相比每个模型的任一统一课程层级都能带来更高的总词元节省量；相对于无指导情形，gemini-4-hydrogen 节省14.92%，gpt-6-luna 节省21.30%，gpt-6.1-terra 节省16.85%，qwen3.8-flash 节省39.16%。

---

## 42. Finite Horizons in Pinwheel Covering: How Long Can a Failing Team Keep Going?

**arXiv ID:** 2612.45509 | [PDF](https://arxiv.org/pdf/2612.45509v1)

**作者:** Aarav Jalan `[一作]` `[通讯]`, Aarav Jalan

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究风车覆盖问题（pinwheel covering problem）：一支智能体团队必须无限期地在每一个时间片上完成一项任务，其中每个智能体具有周期 p，在任意 p 个连续时间片中至多工作一次。Kawamura 与 Kobayashi 以及 Mishra 各自独立地证明，当团队的密度——即各智能体周期倒数之和——至少为 1.264… 时，团队总能成功，且不存在更小的常数可行。作者追问：密度略低于该阈值的团队能维持覆盖多久。他们证明，密度为 1.264… 减去 ε 的失败团队可覆盖超过 2/ε − 2 个连续时间片，该界在一个时间片内是紧的；并且任何密度超过部分和 1/2 + 1/3 + 1/5 + … + 1/(2^(k−1) + 1) 的团队可覆盖 2^k 个连续时间片，且这是最优的。这些结果表明，最优密度定理等价于一列有限陈述，而覆盖一个有限窗口给出了风车覆盖的有限版本，其阈值收敛于 1.264…，正如 Kanellopoulos 所猜想的那样。证明依赖于两个工具：一个精确的压缩恒等式和一个倍增原理。作者还将所得结果与 Crittenden 和 Vanden Eynden 的定理作了比较，该定理指出覆盖 2^k 个连续整数的 k 个算术级数必覆盖全体整数；他们证明类似的陈述在智能体至多为三个、且调度为等间距时成立，但一个五智能体的反例表明该陈述在一般情形下不成立。

---

## 43. ScattSBDD: Multi-Scale Graph Scattering-Enhanced Diffusion for Structure-Based Drug Design

**arXiv ID:** 2612.45519 | [PDF](https://arxiv.org/pdf/2612.45519v1)

**作者:** Abdeljalil Zoubir `[一作]`, Badr Missaoui `[通讯]`

**关键词:** `Artificial Intelligence` `Generation` `Drug Discovery` `Graph Neural Network` `Diffusion model` `Graph` `Biomedical Data`

本研究针对基于结构的药物设计中口袋条件扩散模型难以生成化学上合理的配体几何构型这一挑战——该类模型先生成原子坐标与原子类型，随后才指派共价键——提出了ScattSBDD方法。作者在去噪过程中引入几何散射损失，该损失在四个小波尺度上比较预测配体与天然配体的原子特征空间组织方式，且不增加任何可训练参数；作者并从理论上证明，该损失能够区分那些在坐标重建误差和成对距离重建误差上完全相同的构型。在PDBbind v2020精选集的530个匹配口袋上（每个口袋生成100个配体）的评估表明，相对于DiffSBDD，ScattSBDD使生成配体与天然配体的键长分布之间的Wasserstein-1距离平均值降低了47.71%（95%置信区间为47.02%–48.40%），键角分布降低了15.30%（95%置信区间为14.55%–16.05%），同时RDKit有效性由88.07%提升至90.34%。在一项探索性的基于SELFIES的研究中，将散射相似度加入合成可及性评分后，对于四个较低SA值的参考分子，同时满足相似度阈值与SA阈值的候选分子比例由15.19%提升至25.31%，但对于三个较高SA值的参考分子，该比例仍接近于零，表明存在边界条件。键长方面的改善在全部530个口袋中保持一致，且在任意剔除100个口袋后，平均距离的降低幅度仍至少保持在45.16%，显示出几何散射监督信号的稳健性。

---

## 44. The Label Is Not the Truth: Rethinking How We Evaluate LLM Judges for Enterprise Agents

**arXiv ID:** 2612.45506 | [PDF](https://arxiv.org/pdf/2612.45506v1)

**作者:** Ankur Tomar `[一作]` `[通讯]` (Amazon.com), Ankur Tomar (Amazon.com)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

本文研究了用于评估企业智能体（agent）的大语言模型评审（LLM judge）能否可靠地区分真正的任务成功与仅仅对标准操作流程（SOP）的遵循，并指出单个评审需要跨多个业务领域服务于众多智能体，因此其掌握的业务知识仅有SOP。作者指出当前验证实践存在空白：评审通常以与基准标签的一致性来评估，而这些标签只检查最终状态或最终输出，并不考察流程合规性。为此，他们提出了一个以SOP为基础的评审方法族，将完整SOP与轻量引导、与领域无关的七条评分规则（rubric）以及示例相结合，并在四个公开基准上为每次测试运行构建了人工标注标签。研究结果显示，基准标签与人工标注在23%的抽样运行中存在分歧；在基准标签上调优的评审与这些标签的一致性达81%，但与人工标注标签的一致性降至76%。论文进一步将评审设计的有效性映射到SOP类型：对于政策型SOP，SOP加轻量引导已足够（在τ²-bench上达90%），通用评分规则的作用甚微；而对于决策流程型SOP，仅有SOP（71%）或仅有评分规则（68%）均不充分——必须提供示例（84%），而在示例中使用经人工核验的标签可将准确率从87%提升至89%。植入缺陷的实验证实评分规则使评审更为严格，作者认为与基准标签的分歧应被复核，而不应直接计为评审错误。

---

## 45. Towards Open-World Video World Models: A Benchmark for Scene and Object Consistency and Training-Free 3D Guidance

**arXiv ID:** 2612.45474 | [PDF](https://arxiv.org/pdf/2612.45474v1)

**作者:** Amol Harsh `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Fahad Shahbaz Khan `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Autonomous Driving` `Robotic Intelligence` `World Model` `Diffusion model` `Image` `Video` `Text` `Multimodality` `Benchmark`

视频世界模型正日益被探索作为机器人、自动驾驶和内容创作的模拟器，在这类应用中，模型必须在相机移动时从未见过的视角生成合理的场景外观，同时保持物体身份的一致性——这一能力在开放世界环境中尤其具有挑战性，因为其中的物体与训练阶段所见物体差异显著。为考察当前世界模型对熟悉输入与陌生输入是否能同等良好地保持场景与物体一致性，作者提出了一个基准：将取自各模型训练数据的熟悉物体，与经输入图像验证确实远离模型相机控制训练数据的陌生物体配对；对每个模型，仅凭单张输入图像和一段文字描述，让相机围绕物体旋转360度，并使用两个互补指标评估生成视图：参考视图保真度（RVF），即将生成视图与真实图像进行比较；期望视图保真度（EVF），即在无需真实参考的情况下，依据预设期望评估一致性。对五个开放权重模型的评估揭示出显著的熟悉度差距：背景在90%的到达视图中得以保持，而物体仅在38%的视图中得以保持；熟悉物体在RVF上比陌生物体高出13.9分，在EVF上高出16.8分。为弥补这一差距，作者提出一种免训练的三维引导方法：先合成未见视角，将其提升为三维资产，再用该资产对各模型进行条件引导；在100多个被标记的失败案例上，该方法将RVF从26.3提升至59.2，将EVF从29.9提升至76.4，同时将熟悉度差距从13.9个RVF点缩小至4.8个，从16.8个EVF点缩小至2.6个。该基准与代码已公开发布。

---

## 46. HandCrafter: Monocular 3D Hand Motion Reconstruction with Multi-View Video Diffusion Priors

**arXiv ID:** 2612.45443 | [PDF](https://arxiv.org/pdf/2612.45443v1)

**作者:** Zimu Zhang `[一作]` (Tsinghua University), Yebin Liu `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Video` `Image`

从手物交互视频中实现单目三维手部运动重建，由于持续遮挡和空间歧义而极具挑战性。HandCrafter 通过提出一种生成式多视角框架来解决这一问题，该框架能够从单目视频合成互补视角。该方法首先利用现成的几何基础模型将输入视频扭曲（warp）为新的视角，生成不完整但在空间上对齐的条件信息，再由经过适配的视频扩散模型对其进行补全。随后，从所得的多视角扩散表示中恢复手部运动，利用稀疏的二维关节锚点进行空间定位，并通过统一的 MANO 参数解码实现无需裁剪的重建，而不依赖手部检测与裁剪。针对多视角手物交互数据稀缺的问题，该方法将有限的多视角数据与可扩展的单目监督信号进行混合，使跨视角建模与时序建模能够受益于更广泛的训练分布。大量实验表明，该方法在严重遮挡条件下表现优异，并在多样化的真实场景手物交互中展现出强大的泛化能力。

---

## 47. Financial Time-Series Generation: A Systematic Survey of Taxonomy, Evaluation, Datasets, and Open Challenges

**arXiv ID:** 2612.45402 | [PDF](https://arxiv.org/pdf/2612.45402v1)

**作者:** Yingxiao Zhang `[一作]` (Peking University), Jing Xiao `[通讯]` (Pingan Group Co., Ltd.)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Anomaly Detection` `Representation Learning` `Data-Centric Learning` `Time Series` `Review/Survey Paper` `Benchmark` `Finance Related`

本系统性综述聚焦于新兴的金融时间序列生成（FTSG）领域，该领域涵盖外推、缺失值填补以及全尺度数据合成，其研究动因在于模拟罕见市场状态、重建不完整的历史记录，以及生成用于压力测试与交易执行的隐私保护型合成环境。作者指出，诸如厚尾分布、波动率聚集、非平稳性和状态转换等金融经验特性，对通用生成框架构成了严峻挑战。本综述回顾了2021年至2026年初的131项研究，提出了一个两级分类体系，从任务建模形式与算法族两个维度对该领域进行组织梳理，并建立了涵盖分布保真度、典型事实保持以及下游效用的多维评估协议。作者还整理了精选的金融数据库与基准测试套件，讨论了实证数据集构建中的常见陷阱，并指出了因果表征学习、受计量经济学约束的建模以及分布偏移下的在线自适应等方面的开放挑战。本综述定位为为开发稳健且契合领域特性的金融生成模型提供标准化路线图，但其贡献属于综述性质，而非展示新的实证性能提升。

---

## 48. Data, Training Duration and Repeatability: Real-Trained SO-101 Policies Evaluated in a Digital Twin

**arXiv ID:** 2612.45470 | [PDF](https://arxiv.org/pdf/2612.45470v1)

**作者:** Simon Cowling `[一作]` `[通讯]` (fysical.ai), Simon Cowling (fysical.ai)

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Hyperparameter Search` `Transformer` `Vision-Language-Action Model` `Multimodality` `Sequential` `Benchmark`

本研究以ACT、SmolVLA和π0.5三种策略为对象，考察演示数量与训练时长如何影响闭环模仿学习的性能，以及结果在多次运行之间的可重复性；实验在SO-101拾放任务上，使用12至200条演示的嵌套子集训练策略，并针对每种策略与数据规模设置了最多五种训练时长，分别为某一预先固定的中心时长的0.25倍至4倍。评估在工作台的数字孪生环境中进行，共包含123个网格检查点、9,840次rollout，测试十种摆放位置及其位置与光照变体；该孪生环境已针对此前的实体工作台结果进行校准，在标准条件下孪生成功率比实体工作台高出25个百分点（60次中成功43次，对比30次中成功14次）。当演示数量从12条增加到200条时，在三个最长网格设置上取平均，ACT的孪生成功率从24%升至83%，SmolVLA从15%升至79%，π0.5从44%升至99%；而将训练时长延长至中心时长的四倍，平均为ACT带来3.4个百分点的提升（其三次运行之间差异很大，分别为9.2、0.0和1.0），为SmolVLA带来2.8个百分点的提升。然而，π0.5在采用分支式训练调度时表现出明显的负面效应：在12条和25条演示下，当训练时长从中心时长的一半增至四倍时，成功率均下降30个百分点；在标准条件下额外测试的40种摆放位置上，同样的检查点分别下降了17.5和12.5个百分点。可重复性方面的隐忧体现在：两次ACT运行在25条演示、10万步的设置下取得了相近的整块动作误差，却在80次试验中分别成功60次和33次，事后分析发现四种摆放位置即解释了全部的净差异；此外，孪生环境相对于实体工作台条件的优势，从最初的十种摆放位置上的35个百分点缩小到额外40种摆放位置上的5个百分点。这些结果共同表明，训练运行本身以及摆放位置的选择都可能对闭环性能的估计产生实质性影响。

---

## 49. CarbonMapper: A Domain-Adaptive Framework for Scalable Soil Carbon Monitoring and Policy Evaluation

**arXiv ID:** 2612.45658 | [PDF](https://arxiv.org/pdf/2612.45658v1)

**作者:** Swati Sharma `[一作]` (Microsoft), Ranveer Chandra `[通讯]` (Microsoft)

**关键词:** `Machine Learning` `Domain Adaptation` `Image` `Tabular` `Agriculture Related`

土壤有机碳（SOC）是衡量土壤健康的关键指标，但由于田间采样工作量大，其大尺度监测仍面临挑战。为解决这一问题，作者提出了CarbonMapper——一个域自适应框架，该框架将卫星影像与稀疏土壤观测数据及因果建模相结合，能够在仅需极少本地校准的情况下将SOC预测推广至不同区域。在以美国数据训练后，CarbonMapper在预测英国草地SOC时的平均绝对百分比误差比基于过程的RothC模型降低了46%，展现出跨大洲的可迁移性。将该框架应用于加利福尼亚州的健康土壤计划后发现，获得再生农业资助的农场SOC平均增加了3.2%，而未获得资助的农场则下降了2.7%，其中施用堆肥被确定为带来最大增益的农业措施。此外，仅使用小规模非洲训练数据集，CarbonMapper在非洲土壤上的预测表现即优于全球性土壤制图产品SoilGrids，表明该域自适应方法甚至可推广至数据稀缺地区。上述发现共同表明，CarbonMapper是一种稳健且可扩展的SOC监测方法，有望大幅降低土壤碳变化追踪的成本，并推动气候友好型农业措施的采纳。

---

## 50. GhostRepo: Benchmarking Repository Reconstruction from Coding-Agent Sessions

**arXiv ID:** 2612.45632 | [PDF](https://arxiv.org/pdf/2612.45632v1)

**作者:** Yi Sun `[一作]` (University of California, Los Angeles), Yangruibo Ding `[通讯]` (University of California, Los Angeles)

**关键词:** `Cryptography and Security` `Safty and Privacy` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

云端编码智能体会将目录列表、搜索结果以及来自私有仓库的代码传输至推理服务提供商，而这些服务商可能对会话进行留存与关联，从而可能暴露出仓库的骨架结构——即文件路径与定义名称——进而泄露一个团队正在构建的内容。GhostRepo 是一个基准测试，用于评估服务提供商能够从此类会话中重建出多少这样的骨架结构。作者发现，单次会话就会暴露出其中从未被明确提及的文件与定义，而将来自不同智能体的会话或围绕某一仓库各议题（issue）的会话进行关联，则会暴露出更多内容。无需发起主动攻击，团队即可利用一个小型公开模型来评估某次会话泄露了多少信息以及泄露在何处；跨会话来看，该模型的估计值与攻击者的重建收益相吻合。在逐词元（per-token）分析中，议题修复过程从未提及的名称承载了来自仓库标识符的信息泄露量的 90% 以上。

---

## 51. Pathways to Harm from AI in Satellite Systems: An Interdisciplinary Analysis for AI Safety and Space Governance

**arXiv ID:** 2612.45622 | [PDF](https://arxiv.org/pdf/2612.45622v1)

**作者:** Alixandra Acker `[一作]` (Supervised Program for Alignment Research), Stefano Vergani `[通讯]` (Supervised Program for Alignment Research)

**关键词:** `Computers and Society` `Safty and Privacy` `Review/Survey Paper`

本文考察了人工智能如何重塑卫星系统中造成危害的路径，指出AI安全研究与太空治理在很大程度上是彼此孤立地发展起来的。作者依据公开可得的文件构建了一个以星链为参照的巨型星座模型（并说明SpaceX的内部流程并未公开），运用系统论过程分析（STPA）识别失控情景，并采用其安全扩展方法STPA-Sec分析蓄意攻击，随后将分析结果映射至美国的太空监管框架，进而考察权力集中与军事应用问题。分析发现，地面运行中的人工智能并未产生新的不安全指令类别，却引入了使既有不安全指令得以发生的新路径；即使人类批准了每一条指令，若操作员只能通过AI中介的界面感知星座状态，控制仍可能丧失。一个被攻陷的规划型AI可能发布形式上合规、却违反操作员服务义务的计划，而现行许可框架并不要求证明此类风险已得到控制，因为最严格的软件保证标准适用于发射与再入阶段，而非在轨运行阶段。论文进一步指出，AI赋能的太空基础设施的控制权正向美国和中国集中，并在SpaceX身上达到了不寻常的程度——该公司运营着世界上大多数在轨活跃卫星，使依赖国虽拥有杠杆却对其所依赖的系统缺乏控制。就军事卫星而言，AI故障有可能被拥核国家误读为攻击；一项改编自英国《国家风险登记册》的风险评估表明，出于政治动机的服务限制是最可能发生的重大风险，而核升级则是最为严重的情形。

---

## 52. When Offline Evaluation Picks the Wrong In-Context Agent

**arXiv ID:** 2612.45616 | [PDF](https://arxiv.org/pdf/2612.45616v1)

**作者:** Bahiskara Ananda Arryanto `[一作]` `[通讯]` (Universitas Pembangunan Nasional Veteran Jawa Timur), Bahiskara Ananda Arryanto (Universitas Pembangunan Nasional Veteran Jawa Timur)

**关键词:** `Machine Learning` `Optimization` `Meta Learning` `Data-Centric Learning` `Robotic Intelligence` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Prompt Engineering` `Text` `Sequential` `Benchmark`

本文研究了在何种情况下，对上下文学习智能体进行离线评估（即每个候选智能体阅读一段固定历史，并依据其下一个决策被打分）无法为闭环部署选出最优智能体——在闭环部署中，智能体必须依据自身产生的轨迹采取行动。作者将"闭环差距"形式化，并将其分解为两个组成部分：证据缺失（智能体未能收集到具有信息量的数据）与证据误读（智能体对自身含噪历史作出错误解读），并以智能体自身历史与已记录历史之间的散度给出该差距的界。在四种实验设置中，离线选择在可识别的条件下会失效：在BoxingGym的一个环境（peregrines）中，离线选出的大模型（Qwen3 32B）在300个新任务上的误差是在线所选模型（Phi-4）的1.7倍；在一个构造的"暗室"任务中，离线选出的决策预训练Transformer在0–1量表上多损失0.51，原因是它很少探索稀有目标区域（稀有任务占比仅7%）；而在故障定位任务上，经过微调的大模型在全部六个随机种子上表现出0.24的差距，尽管该差距低于校正后的显著性阈值。然而，15个现成的开源大模型以及一个多臂老虎机池并未出现此类失效，其差距最多为0.03，这表明该失效模式并非普遍存在，而是取决于智能体自适应收集证据的能力。作者进一步证明，以完整在线评估10%的成本，通过逐次减半（successive halving）重放一次自适应在线检查，即可避免故障定位任务上的失效并选出接近最优的智能体，从而提出了一种实用的缓解策略。

---

## 53. Binarization in low-rank approximation and non-negative matrix factorization

**arXiv ID:** 2612.45586 | [PDF](https://arxiv.org/pdf/2612.45586v1)

**作者:** Alexander Sietsema `[一作]` (University of California, Los Angeles), Yaniv Plan `[通讯]` (University of British Columbia)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Compression` `Representation Learning` `Data-Centric Learning`

非负矩阵分解（NMF）是分析高维数据的一种广泛使用的工具，在许多应用中，从业者出于提高内存效率、去除噪声或揭示更简单性质等原因，会选择对输入数据进行量化。这种量化决策对NMF的影响此前研究得相对较少，尽管以往关于近似低秩矩阵补全的工作出人意料地表明，将连续输入数据二值化（即2-量化）相比使用原始非二值化数据，能够改善在二元任务上的推断效果。本文专门研究了二值化对NMF在重构和矩阵补全任务上的影响，并从几何角度提出了低秩矩阵近似在二值化下行为的一种新解释。通过在合成数据和真实数据上的实验，作者表明量化在某些情形下可以显著改善NMF的推断效果，而在另一些情形下则会损害其效果，本文旨在为量化何时有利于实际应用提供实践指导。

---

## 54. Learning Adaptive Metadata for Generative Space-Time Video Super-Resolution

**arXiv ID:** 2612.45600 | [PDF](https://arxiv.org/pdf/2612.45600v1)

**作者:** Mingzhen Li `[一作]` (Northwestern University), Aggelos K. Katsaggelos `[通讯]` (Northwestern University)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Compression` `Optimization` `Meta Learning` `Video` `Benchmark`

空时视频超分辨率（STVSR）旨在从稀疏、退化的观测中重建高分辨率、高帧率视频，但生成式接收端无法可靠地恢复从未传输过的源端特有结构。为解决这一问题，本文提出MetaST——一个发送端-接收端框架，用于学习在共享传输码率预算下应保留哪些源信息，其中像素锚点与结构元数据竞争相同的字节数，并依据其对固定接收端系统的重建收益来衡量其价值。一个轻量级的元数据价值预测器（Metadata Value Predictor）从离线接收端响应中学习这些价值，并利用源端与编码器统计量指导码率分配，无需发送端进行重建。在以对齐结构表示为中心人物的基准HC-Meta上，将码率重新分配给源结构可在无损锚点参考码率预算下，使平均PSNR较最强的纯像素基线提升3.0 dB；在未剪枝的候选码率网格上，所学到的价值评估可恢复79.4%的最优（oracle）分配增益，并相对仅基于码率的预测器将后悔值（regret）降低33%。使用H.264/H.266编解码器及通用视频的实验进一步表明，有用的表示取决于像素编码与元数据编码的相对效率，而MetaST为学习面向生成式接收端应保留何种信息提供了一种模块化的码率-价值建模框架。

---

## 55. Rootstock-1B: Training a 1B Language Model from Scratch on One Consumer GPU

**arXiv ID:** 2612.45579 | [PDF](https://arxiv.org/pdf/2612.45579v1)

**作者:** Chad A. Capps `[一作]` `[通讯]` (Independent Researcher), Chad A. Capps (Independent Researcher)

**关键词:** `Machine Learning` `Computational Efficiency` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Text`

本文完整记录了 Rootstock-1B 的训练过程：这是一个拥有 10.84 亿参数的英语与 Python 语言模型，在单张 RTX 3090 上训练约六个月完成，整个项目（包括评估、被弃用的训练运行以及数据生成）共消耗 2,689 GPU 小时和约 1,548 千瓦时电量。训练分阶段进行：首先对一个 6.81 亿参数的模型在 398 亿个词元上进行预训练，随后在深度方向上扩展至 10.84 亿参数并额外训练 68 亿个词元，之后进行监督微调以及基于可验证奖励的强化学习。作者强调在每个阶段都审慎地挑选高质量数据来源，并记录了哪些数据被选用、被核查以及被舍弃，但他们明确指出并未进行数据消融实验，因此不声称这些选择导致了最终结果。在约 466 亿个训练词元时，该基座模型在十项任务中的八项上优于相同词元数量的 Pythia-1B 和 OLMo-1B 检查点，而一项在学习率衰减之前进行的对照测试表明，其中部分优势并不依赖于最终的衰减阶段。最终得到的对话模型在函数调用和基于段落的事实问答方面可与 15 亿至 17 亿参数的开源模型相媲美，但在数学、代码以及未见过的指令约束方面则明显落后。作者还透明地报告了失败的训练运行，包括一次崩溃的强化学习运行和另一次质量指标超出预设阈值的运行。

---

## 56. Flow4Spin: Primal-Dual SO(3)-Equivariant Riemannian Flow Matching and Exact Periodic Certification for Noncollinear and Frustrated Magnets

**arXiv ID:** 2612.45565 | [PDF](https://arxiv.org/pdf/2612.45565v1)

**作者:** Shunbo Hu `[一作]` (Shanghai University), Tianhao Su `[通讯]` (Shanghai Xuanbo Technology Co., Ltd.)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Computational Efficiency` `Graph Neural Network` `Flow-based Model` `Ordinary Differential Equation` `Graph` `Physics Related`

在受挫界面、低对称性晶体以及图案化自旋电子器件中预测零温自旋织构，需要在 $(S^2)^N$ 上最小化一个双线性自旋张量哈密顿量；对于体相晶体，黎曼局部优化器能够奏效，但由于竞争性交换壳层、淬火无序和非均匀场的存在，这类方法会陷入亚稳平台，而模拟退火虽能通过热涨越过高垒，却在介观尺度上因串行的逐次扫描而慢得难以承受。现有求解器很少能同时兼具旋转协变性与全局最优性界。Flow4Spin 弥补了这一空白：它将 $(S^2)^N$ 上的 SO(3) 等变黎曼流匹配与周期超胞上 $\mathbb{Z}[i]$ 上的精确 Bloch 半定下界相结合，并将全图有效场与稀疏消息传递解耦，使得在小周期晶格（$N \le 576$）上训练的单一速度网络无需重新训练即可迁移到规模高达 $2.25 \times 10^6$ 自旋的无序单层体系。在单块 GPU 上运行的钉扎无序薄膜实验中，测地输运无需晶格着色即可逃离局部下降平台，抑制反涡度反斯格明子的阻塞，并在介观尺度上比通用的串行 CPU 模拟退火快出一个数量级以上。与局部精修相结合后，该求解器可在局域场下生成无缺陷的斯格明子阵列，在周期受挫单层体系中优于局部下降方法并给出亚百分比的最优性界，并在 15 个第一性原理晶体超胞中恢复出基态，其中 14 个被证明具有为零的最优性间隙。

---

## 57. Dynamic Identifier Reconfiguration for Automotive CAN Cybersecurity: A Reproducible Evaluation of Synchronization Reliability

**arXiv ID:** 2612.45559 | [PDF](https://arxiv.org/pdf/2612.45559v1)

**作者:** Ashwin Kulkarni `[一作]` `[通讯]` (Independent Researcher), Ashwin Kulkarni (Independent Researcher)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Anomaly Detection` `Benchmark`

动态消息标识符重构是汽车控制器局域网（CAN）的一种潜在移动目标防御手段，但各电子控制单元（ECU）之间激活状态不一致可能同时损害可用性与预期的安全收益。本文基于一项关于远程传输请求辅助CAN数据库切换的公开专利，抽象出三种协调策略：由固定协调器执行的分布式数据库计算（A2）、集中式参考分发（A3）以及轮换主节点协调（A4），并采用协议级蒙特卡洛模型考察有效控制报文丢失、共享排队时延、时序不确定性以及ECU输入不一致等指标。基线实验涵盖四种策略与三种运行条件下的144,000次切换试验，输入发散性与网络规模扫描另贡献264,000次试验。在十个ECU的标称场景中，A2、A3和A4的全ECU成功率分别为78.14%、82.07%和73.83%，但在压力条件下所有受评估策略的成功率均低于15%；当ECU数量增至50个时，A3的标称成功率降至36.73%。一个条件概率模型对仿真结果进行了交叉验证，其基线估计值与蒙特卡洛结果的偏差不超过0.41个百分点；在假定流量模型下，500 kbit/s速率、每秒一次切换时标称的增量控制占用率为0.011%–0.055%。研究结果揭示了分布式计算、信令开销与同步激活之间的权衡关系，表明汽车移动目标防御需要明确的恢复机制要求；作者指出，本研究衡量的是协议级一致性，而非密码学层面的重放攻击防护、实际CAN总线时序或已部署的安全性能，论文附有源代码、参数及实验输出。

---

## 58. ciDoS: Denial of Continuous Integration Service

**arXiv ID:** 2612.45629 | [PDF](https://arxiv.org/pdf/2612.45629v1)

**作者:** Md Rizwanul Haque `[一作]` (Syracuse University), Yuzhe Tang `[通讯]` (Syracuse University)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Optimization`

本文首次针对拒绝服务攻击向量下的持续集成（CI）平台开展了安全性分析，该类攻击被称为 ciDoS。其核心观察在于：CI 平台作为开放协作的 DevOps 生态系统的一部分，允许在共享主机上对来自不可信的非协作者所提交的代码进行推测性执行，这从根本上为拒绝服务攻击敞开了大门。作者考察了一系列可控制的 ciDoS 攻击设计，这些设计利用了诸如拉取请求（pull request）同步和工作流内调用等边界情形机制，同时通过诸如"返回为贡献者"等策略来规避防护。他们进一步通过建模 CI 平台的速率限制并求解一个线性优化问题，使攻击具备成本高效性。其评估结果表明，所提出的攻击在主流 CI 平台上均以较低成本实现了高度有效性。本文还讨论了其安全影响，并勾勒出了跨系统各层次的防御设计空间。

---

## 59. Steering with a Single Token Can Change a Language Model's Choice of Strategy

**arXiv ID:** 2612.45557 | [PDF](https://arxiv.org/pdf/2612.45557v1)

**作者:** Hongnian Huang `[一作]` (University of New Mexico), Hongliang Liu `[通讯]`

**关键词:** `Computation and Language` `Explainability and Interpretability` `AI Code Assistant` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text`

本研究考察了仅用单个词元（token）引导语言模型，能否在不指定具体方法的情况下改变其证明策略的选择。该方法依据与引导词元输出向量的对齐程度选取30个前馈通道，并仅在思考阶段施加固定偏移。在对100个定理各采样两次的实验中，Qwen3-4B-Thinking-2507在每种条件下200次尝试中产生了152个有效证明；朝向反证法的引导使有效反证证明的比例从28.0%升至38.5%，代价是词元数量增加31%。在131对同时有效的证明中，有11对从主命题不使用反证法转为使用，没有一例发生反向转变，且在不加修改地重放受引导的草稿时，这一转变大部分得以保留。Ministral 3 8B在另外200个定理上部分复现了该效应：在四种证明齐备的149个定理的事后比较中，Qwen的反证法使用率上升13.4个百分点，Ministral上升14.8个百分点；但在全部200个定理上，Qwen的有效反证证明从25个增至42个，而Ministral仅从24个增至26个，且其有效证明总数从95个降至67个。在25个新的C++图问题上，使用同一评分规则在抑制广度优先搜索（BFS）的同时或不提升深度优先搜索（DFS）的情况下，每次编辑都使五个原本通过的解从BFS转为DFS。

---

## 60. Carving out Control Code: Automated Identification of Control Software in Autopilot Systems

**arXiv ID:** 2612.45623 | [PDF](https://arxiv.org/pdf/2612.45623v1)

**作者:** Balaji Balasubramaniam `[一作]` (Kansas State University), Justin Bradley `[通讯]` (North Carolina State University)

**关键词:** `Software Engineering` `Classification` `Anomaly Detection` `Safty and Privacy` `Text` `Sequential`

本文研究了信息物理系统中安全关键控制软件的识别难题，由于控制代码往往难以与其他嵌入式软件分离，从而给验证和维护带来了困难。作者提出了一种自动化技术，将机器学习应用于开发者的提交信息和代码变更，以检测与控制软件相关的提交并追踪此类软件随时间的演化过程。该方法在三个不同的、广受欢迎的真实世界安全关键自动驾驶系统中——ArduPilot、Paparazzi UAV 和 LibrePilot——上进行了评估，对控制相关代码变更取得了 0.95 的有效检测率。其背后的动机在于，清晰地界定控制软件的边界并理解其演化过程，能够帮助开发者更有效地隔离、测试和验证控制实现，从而最终改进控制软件的开发实践。

---

## 61. ATOM: A Shared Interface for 3D Atomic Geometry in Large Language Models

**arXiv ID:** 2612.45595 | [PDF](https://arxiv.org/pdf/2612.45595v1)

**作者:** Keqiang Yan `[一作]` (ByteDance Seed), Wen Yan `[通讯]` (ByteDance Seed)

**关键词:** `Machine Learning` `Drug Discovery` `Protein Structure Prediction` `Computational Efficiency` `Representation Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Multimodality` `Physics Related`

本文提出了 ATOM（原子级物质分词，Atomic Tokenization of Matter），这是一种扩展方法，使预训练大语言模型能够在处理文本的同时直接处理三维原子坐标，而无需额外的几何编码器，也无需改动骨干网络的 Transformer 层架构。ATOM 用单个元素 token 表示每个原子，并利用模型已有的旋转位置编码来编码空间位置，从而使旋转位置上的差异刻画原子间的位移；同时，结构感知掩码允许在每个分子或晶体结构内部进行双向注意力，同时保留文本的自回归生成能力。作者通过在分子、蛋白质和晶体三类数据上微调 Qwen3.8-27B 来验证该方法，结果表明，与将坐标以纯文本形式写入再进行微调相比，ATOM 可能降低训练成本，并可能接近专用科学模型的精度。

---

## 62. Presentation Moves the Judge, and Obscurity Is Not Novelty: Preregistered Tests of Language-Model Novelty Judges

**arXiv ID:** 2612.45628 | [PDF](https://arxiv.org/pdf/2612.45628v1)

**作者:** Soroush Mehri `[一作]` (Elementera AI), Maziar Gomrokchi `[通讯]` (Elementera AI)

**关键词:** `Computation and Language` `Classification` `Anomaly Detection` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文报告了十项预注册实验，考察语言模型能否可靠地判断文本的新颖性，实验使用了一组真实但未发表过的定量研究结论，这些结论按构造方式必然不会出现在网络上。在表层具体性相匹配的条件下，强制选择式评判者能够将笼统陈述与真正新颖的陈述区分开来，在102对样本上准确率达到0.9265，在60条面向消费者的聊天回答上达到0.9271，但其中一次使用不同评判模型对的运行（在143对样本上为0.8785）未达到预注册的精确率目标。研究发现了两类关键失败：其一，向一条陈述中加入一个虚构的两位小数值和95%置信区间——并不改变其断言内容——会使被分类为新颖的聊天回答比例从0.60升至0.95，表明表层精确性线索会操纵评判者；其二，一项询问"有多少从业者已经知晓该结论"的评分，将虚构结论排在真实结论之上（AUC为0.3276），尽管同一评分能够将真实结论与笼统文本区分开来（AUC为0.8735），而成对评分在真实与虚构结论之间的表现仅如随机水平。作者还发现，两个模型在其无法知晓的问题上撰写权威专家式文本时，71题中答对0题，却在52种情形下给出了具体数值；并且在60段模型生成的文本中，仅有7段能完全得到其来源检索结果的支持。核心结论是：区分新颖文本与笼统文本，同区分真实断言与虚构断言，是根本不同的两类任务；当前大语言模型的新颖性评判者只解决了前者，因而容易受到呈现方式效应的影响，且无法检测出捏造内容。

---

## 63. From Segmentation to Downstream Tasks: Agentic 3D Segmentation, Refinement, and Application in 3D Slicer

**arXiv ID:** 2612.45585 | [PDF](https://arxiv.org/pdf/2612.45585v1)

**作者:** Letian Ai `[一作]` (Georgia Institute of Technology), Yue Chen `[通讯]` (Georgia Institute of Technology/Emory University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Large Language Model` `Agentic AI` `Image` `Biomedical Data` `Computed Tomography`

生物医学影像任务（如解剖建模和手术规划）需要针对特定目标的精确三维分割，但现有分割智能体主要聚焦于掩膜生成，对任务特异性精修与下游操作的联合支持有限。为解决这一问题，作者提出了 SlicerAgentKit——一个开源工具包，它通过可扩展接口将外部大语言模型（LLM）智能体连接至三维 Slicer，使其能够在统一工作流中完成三维分割、精修及下游任务。该工具包提供四种互补工具，分别用于根据自由文本请求生成初始分割、去除不连通碎片、裁剪无关区域以及补全缺失解剖结构，用户可将这些工具与现有影像功能组合为可复用的工作流。在 Pediatric-CT-SEG 数据集上，先进行孤岛去除再进行填充使平均 Dice 系数从 76.18 提升至 78.59；在模拟用户输入的条件下，精修操作在全部五个评估数据集上均提高了平均 Dice 系数，其中在 AortaSeg24 上取得了 15.43% 的最大相对提升。作者通过涉及心脏建模、肺肿瘤评估、导管导航仿真和肝切除规划的四种工作流对该框架进行了评估，由不同的 LLM 智能体框架执行这些工作流，全部 80 次运行均满足预先设定的任务特异性标准，表明这些智能体化工具能够跨数据集支持任务特异性分割与精修，且不同的智能体框架均可成功完成具有代表性的生物医学影像任务。

---

## 64. MapNavBench: Diagnosing Navigation with Vision-Language Models under Map-to-World Gaps

**arXiv ID:** 2612.45578 | [PDF](https://arxiv.org/pdf/2612.45578v1)

**作者:** Muxin Zhou `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Dezhen Song `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Robotics` `Robotic Intelligence` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Agentic AI` `Simultaneous Localization and Mapping` `Image` `Text` `Multimodality` `Benchmark`

本文研究机器人能否仅凭面向人类的地图（如游客导览图、楼层平面图或手绘草图）导航至指定名称的目的地，而无需事先扫描环境，并提出了MapNavBench基准，用以量化由此产生的"地图—现实"差距。该差距沿两条独立的阶梯加以形式化：地图阶梯（M1–M5）从按比例尺的俯视视图逐级降至关于地标及其连接关系的抽象草图；现实阶梯（W1–W5）则将同一张固定地图与该建筑在不同施工阶段的状态相配对，以刻画地图的陈旧性。该基准包含75张阶梯地图、68个现实场景，以及涵盖多样地形与应用任务的九种机器人本体，并提供了一套基于模型上下文协议（MCP）构建的智能体测试框架，为每个视觉语言模型配备相同的观测与移动原子工具。在1,120个评测回合中，作者报告称成功率从信息最丰富的地图等级（M1）上的90%下降至最抽象等级（M5）上的52%，但当明确告知模型其在地图上的位置时，M5的成功率回升至98%，这表明前沿视觉语言模型的主要缺陷在于空间定位（grounding）而非导航能力本身；此外，即便机器人已完成定位，陈旧的地图仍会诱发回溯绕行。代码、数据与运行记录均已公开发布。

---

## 65. From Prompt to Impact: A Multi-Agent System for Causal Analysis with Credibility-Gated Estimation

**arXiv ID:** 2612.45560 | [PDF](https://arxiv.org/pdf/2612.45560v1)

**作者:** Xuan Chen `[一作]` (Amazon), Vincent Gao `[通讯]` (Amazon)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Tabular`

从自然语言问题出发实现因果推断的自动化仍然是一项挑战，因为正确的估计取决于识别假设，而这些假设 underlying 数据未必能够支持；现有的因果智能体往往只关注单一阶段，并将"继续估计还是拒绝估计"的决策留给用户。为解决这一问题，作者提出了 CAUSA——一个多智能体系统，它能将自然语言问题转化为带有可信度评分的因果报告，并在数据无法支持识别时拒绝给出估计。其关键机制是一个可信度门控（credibility gate），它将连续的假设诊断与"最薄弱环节"保护机制聚合起来；同时所有统计决策均由确定性代码而非大语言模型作出，并由一个独立的审查者对分析过程进行核查。在 628 个标注数据集上的评估表明，该门控的正确决策率达 94.3%，误放行率为 1.0%；路由器与门控各自针对不同的失效模式，二者共同将总体准确率从 52.5% 提升至 90.5%。与 oci-agent 相比，CAUSA 涵盖的因果设计更为广泛，在估计误差相当的情况下作出了更准确的继续/拒绝决策（97.2% 对 76.6%），并能在置信区间内复现全部九项经典已发表估计结果。该系统还表现出稳健性：超参数扰动最多只改变 6% 的决策，且在三种大语言模型骨干下决策结果完全一致。

---

## 66. Latent Twins for Delay Differential Equations

**arXiv ID:** 2612.45654 | [PDF](https://arxiv.org/pdf/2612.45654v1)

**作者:** Matthias Chung `[一作]` (Emory University), Yutong Bu `[通讯]` (Emory University)

**关键词:** `Machine Learning` `Compression` `Representation Learning` `Computational Efficiency` `Optimization` `Auto Encoder` `Ordinary Differential Equation` `Time Series` `Physics Related`

时滞微分方程（DDEs）在无穷维历史空间上演化，这使得对历史状态的精确表示成为预测的关键核心。本工作提出了DDE潜孪生（DDE Latent Twins）方法，这是一种科学机器学习方法，它通过对历史状态进行编码、在潜空间中演化其表示、并在指定时刻解码出完整的未来历史，从而从数据中学习有限时间的解算子，在推断阶段无需进行数值时间步进。作者推导了一个误差界，将离散化、重构和潜空间演化三个分量分离开来，并构造了相容的潜表示，以在数值重构中强制执行依赖于历史的守恒律和能量不等式。六个数值实验展示了精确的历史预测、高效的直接查询、加工稳定性边界的恢复，以及含时滞空间系统中大规模采样历史的压缩。这些符合物理规律的结构构造在设计上即保持了依赖于历史的守恒量并满足预设的能量不等式，从而确立了DDE潜孪生作为一种面向时滞动力学的通用算子学习方法，它兼具紧凑的学习历史表示、直接的有限时间预测以及可强制施加的物理结构。

---

## 67. How Much Context Do 3D Object Detectors Need? An Oracle-Based Sensitivity Analysis

**arXiv ID:** 2612.45651 | [PDF](https://arxiv.org/pdf/2612.45651v1)

**作者:** Gregorio F. Azevedo `[一作]` (Federal University of São Carlos), Tiago A. Almeida `[通讯]` (Federal University of São Carlos)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Autonomous Driving` `Computational Efficiency` `Point Cloud` `Benchmark`

本文基于nuScenes数据集中超过90%的点属于背景类别、对边界框定位毫无价值这一观察，研究了基于激光雷达的三维目标检测器究竟需要多少空间上下文信息。作者利用逐点语义真值标注来滤除背景点，将六种不同的基于柱状（pillar）和基于体素（voxel）的架构置于完全过滤后的环境中进行受控评估，并分析性能随空间上下文规模变化的规律。实验结果揭示出一种显著的架构非对称性：柱状框架在移除背景后取得了最高的检测精度绝对提升（mAP最高提升28.8%），而基于体素的检测器则利用空间稀疏性实现了大幅度的计算节省，计算复杂度最多降低50.7% GFLOPS。作者还追踪了端到端的碳足迹，表明在局部化推理下估计的二氧化碳排放量下降了81.5%。这些发现系统地刻画了几何细节、局部化上下文与系统延迟之间的权衡关系，为设计下一代三维目标检测器提供了基础性洞见，源代码已公开发布。

---

## 68. Hough Regions for Joining Instance Localization and Segmentation

**arXiv ID:** 2612.45615 | [PDF](https://arxiv.org/pdf/2612.45615v1)

**作者:** Hayko Riemenschneider `[一作]` (Institute for Computer Graphics and Vision, Graz University of Technology), Horst Bischof `[通讯]` (Institute for Computer Graphics and Vision, Graz University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Optimization` `Image`

本文研究了在计算机视觉中通常被视为独立任务的目标检测与分割的联合执行问题。作者提出了一个通过同时优化这两项任务的框架，将霍夫空间分析建模为随机场上的贝叶斯标注问题，并引入了"霍夫区域"的概念。该方法被设计为可与任何现有的广义霍夫投票方法兼容，并将分类器响应、目标中心投票以及颜色一致性等低层线索整合到一个全局能量函数中。通过采用贪心优化策略来最小化该能量函数，得到逐像素的分配结果，即将每个像素归为背景或特定类别实例，从而避免了相关方法中所需的对参数敏感的非极大值抑制步骤。实验评估表明，该方法取得了当前最优的检测与分割结果，并且天然具备处理重叠实例以及关节形态、长宽比和尺度变化增大的能力。

---

## 69. Identical Schedules with Different Accuracy: Evaluation of Time Quantum Prediction for Round Robin Scheduling Using Cluster Traces

**arXiv ID:** 2612.45606 | [PDF](https://arxiv.org/pdf/2612.45606v1)

**作者:** Zachary A. Hampton `[一作]` (California State University, San Bernardino), Bilal M. Khan `[通讯]` (California State University, San Bernardino)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Tabular` `Time Series` `Benchmark`

本文研究了将精确匹配评估作为轮询调度（Round Robin）时间量子预测基准的可靠性，使用了阿里巴巴和谷歌的集群轨迹数据，并在每条轨迹上设置了两组候选量子网格。作者比较了两种选择规则，这两种规则在所有被评估的测试批次中都能产生完全相同的调度结果，但它们的精确匹配准确率却相差高达90.90个百分点。最大的差距出现在谷歌轨迹的较宽候选网格上（共评估了24,982个测试快照）：始终选择最大候选量子的规则匹配到的标签比例为0%，而始终选择"足以让最长作业在一轮内完成"的最小候选量子的规则匹配率达到90.90%，尽管这两种规则在91.37%的情况下都能使平均完成时间达到最小。作者证明，这一差异源于该基准只认可使平均完成时间最小化的最小量子，而若在并列情况下倾向于选择最大的此类量子，则准确率排序会发生反转，而调度结果却保持不变。此外，本文还构造了两个共享相同前32个作业、但没有共同最优量子的队列，表明即使对可见批次做出完美预测，也可能导致对整个队列而言并非最优的选择，从而凸显了精确匹配评估作为时间量子预测指标的一个根本性局限。

---

## 70. EmoLo: Emotion-Inspired Expressive Locomotion via Single-Policy Reinforcement Learning on Low-Cost Bipedal Robots

**arXiv ID:** 2612.45594 | [PDF](https://arxiv.org/pdf/2612.45594v1)

**作者:** Masato Kobayashi `[一作]` `[通讯]` (D3 Center, The University of Osaka), Masato Kobayashi (D3 Center, The University of Osaka)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Reinforcement Learning` `Time Series` `Sequential`

在以人为本的环境中运行的足式机器人需要将可靠的运动能力与富有表现力、可解释的行为结合起来。本文针对 Open Duck Mini V2 双足机器人提出了一种风格条件化强化学习框架，该框架使用单一共享策略而非多个策略，生成受情绪启发的行走行为，涵盖三种离散风格（快乐、中性和悲伤）。该策略在仿真环境中训练，采用两部分构成的目标函数：运动相关项继承自开源基线，而一个紧凑的风格目标则通过有界奖励和依赖指令的门控机制来调节头部俯仰姿态与运动活跃度。训练过程中纳入了仿真到实物的考量因素，如传感器噪声、延迟、外部推力和电机限制，控制器被导出为 ONNX 格式以用于机载推理。在受控的前进行走协议下进行的仿真与实物硬件评估（重点关注任务完成情况和头部俯仰轨迹）表明，该方法实现了成功的运动控制，并表现出一致的、依风格而定的头部行为，证明受情绪启发的表现力调制可以集成到可部署的低成本双足控制器中，而无需使用多个策略。

---

## 71. Priority-Aware Cooperative Semantic Communication for Resource-Constrained Edge Networks

**arXiv ID:** 2612.45566 | [PDF](https://arxiv.org/pdf/2612.45566v1)

**作者:** Omm Swarup `[一作]` (National Institute of Technology Rourkela), Truptiranjan Rout `[通讯]` (National Institute of Technology Rourkela)

**关键词:** `Networking and Internet Architecture` `Object Detection` `Segmentation` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Image`

本工作针对低功率无线网络在带宽受限、占空比受限和丢包条件下的原始高分辨率相机图像传输难题，提出了一种面向树莓派等边缘设备的端到端优先级感知协作语义通信框架。该系统在640×640和1280×1280两种分辨率下采用YOLO目标检测，并结合基于类别的融合与置信度过滤，随后利用移动分割一切模型（MobileSAM，ViT-Tiny骨干网络）将边界框转换为像素级感兴趣区域（ROI），同时生成64×64缩略图和JSON元数据。检测到的目标被划分为三个优先级层级：优先级1（关键）以10,000字节传输完整ROI加JSON，优先级2（高）以1,297字节传输压缩ROI加JSON，优先级3（常规）仅以277字节传输JSON。作者在1%信源占空比条件下，对无编码速率自适应传输在直传（发-收）、单中继（发-中继-收）和双中继（发-中继-中继-收）三种协作配置下进行了评估，结果表明中继辅助配置在所有三个优先级层级上均缩短了解码恢复时间。

---

## 72. Agentic Interactive Real-to-Sim for Robotic Manipulation

**arXiv ID:** 2612.45572 | [PDF](https://arxiv.org/pdf/2612.45572v1)

**作者:** Jiaxin Yang `[一作]` (University of Illinois Chicago), Yifan Zhu `[通讯]` (University of Illinois Chicago)

**关键词:** `Robotics` `Robotic Intelligence` `Agentic AI` `Image` `Video` `Multimodality` `Benchmark`

本文研究了前沿AI智能体能否利用常识性知识与三维理解能力，通过机械臂自主规划并执行信息采集式交互，从而为真实场景构建忠实的仿真孪生体，以应对仅凭图像和视频无法恢复被遮挡几何结构以及质量、摩擦等物理参数的难题。作者在一个名为Sim2SimBench的动态仿真到仿真基准上评估智能体，该基准可生成带有隐藏真实参数的全新源世界；同时还在使用相同API的真实到仿真实验中，对物理桌面场景进行评估，这些场景经过刻意设计，包含视觉遮挡、复杂纹理与光照，以及多样化的物体和物理参数。初步结果表明，智能体能够通过交互式探索显著改善其对几何结构、质量和外观的估计，但在摩擦、接触力以及对未见动作下的运动预测方面仍然存在困难。

---

## 73. VigenFlow: A Full-Stack DiT Framework for Ryzen AI NPUs

**arXiv ID:** 2612.45582 | [PDF](https://arxiv.org/pdf/2612.45582v1)

**作者:** Yazhe Zhang `[一作]` (Clemson University), Tao Wei `[通讯]` (Clemson University)

**关键词:** `Hardware Architecture` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Convolutional Neural Network` `Diffusion model` `Auto Encoder` `Image` `Text`

VigenFlow 是一个全栈数据流框架，旨在加速 AMD Ryzen AI NPU 上用于图像生成与编辑的扩散 Transformer（DiT）模型。该框架集成了四种互补技术：ChunkAttn，它在计算瓦片（tile）之间组播键（key）和值（value），同时在每个瓦片本地维护在线 softmax 状态；一种带宽高效的 GEMM 内核（ATB-PR），它将选定的权重瓦片保留在片上，以便在多个 token 块之间复用；FlowCNN，它通过在片上构造卷积输入并将逐元素运算与卷积融合，从而加速变分自编码器；以及一种数据流-运行时协同设计，可在无需重新编译兼容内核的情况下，自适应地调整数据传输和注意力掩码以匹配不同的输出图像与参考图像尺寸。对于使用 256 个 token 提示词的四步 1024×1024 生成任务，VigenFlow 相比 AMD Ryzen AI Software 1.8 的 NPU 基线，在 FLUX.2-klein-4B 上实现了 1.47 倍的端到端加速（6.84 秒），在 FLUX.1-schnell 上实现了 1.25 倍的端到端加速（18.2 秒），并且额外支持了 512 个 token 提示词的 FLUX.2-klein-4B（7.44 秒）和 Z-Image-Turbo（17.04 秒）配置，而这些配置在所测试的演示版本中无法实现。在三个模型上，VigenFlow 相比集成 GPU 实现了 3.93–5.39 倍的端到端加速，并且在最佳能效设置下，其能效达到集成 GPU 的 3.12–4.17 倍。对于输入与输出图像均为 1024×1024 的 FLUX.2-klein-4B 编辑任务，该框架报告的端到端延迟为 17.71 秒。

---

## 74. A two-level graph-kernel Fourier neural operator for multiscale operator learning

**arXiv ID:** 2612.45564 | [PDF](https://arxiv.org/pdf/2612.45564v1)

**作者:** Yeyu Zhang `[一作]` (Shanghai University of Finance and Economics), Changhong Mou `[通讯]` (Utah State University)

**关键词:** `Machine Learning` `Computational Efficiency` `Graph Neural Network` `Graph` `Physics Related`

标准傅里叶神经算子（FNO）通过学习偏微分方程的解算子来工作，其全局卷积仅保留最低的傅里叶模态，并在每个点上应用相同的核，这两点都限制了它在多尺度问题（如非均匀介质中的流动）上的精度。为解决这一问题，作者提出了一种两级图核傅里叶神经算子，其中粗粒度层（保持不变的傅里叶模块）与细粒度层（局部图核）在每一层中并行运行；细粒度层学到的模板权重会依据每条边两个端点处的隐场重新缩放，并且该运算通过若干次卷积即可精确计算，其代价与网格点数呈线性关系。该模型将FNO（无论是否带有固定的局部卷积）作为特例包含在内。在多种系数类型的Darcy流以及Navier-Stokes方程上，按不同分辨率分别训练后，所提出的模型在所有测试情形下均取得了低于FNO的平均误差，并且在除一种情形之外的所有情形下误差都低于带固定局部卷积的模型，不过其中一些差异落在不同训练轮次之间的波动范围内。在Darcy基准测试中，一个参数量相同但核为静态的对照模型只能恢复出可归因于解依赖性之增益的一小部分；而对于没有界面突变的连续系数，固定的局部卷积实际上会降低FNO的精度，而所提出的模型则提升了精度。

---

## 75. Rounding Suffices: Gaussian Noise Discretization and Sampling for Private Federated Learning

**arXiv ID:** 2612.45655 | [PDF](https://arxiv.org/pdf/2612.45655v1)

**作者:** Vitaly Feldman `[一作]` (Apple), Kunal Talwar `[通讯]` (Apple)

**关键词:** `Cryptography and Security` `Federated Learning` `Optimization`

在私有联邦学习中，含噪批量梯度是通过对有限群上的各方独立更新进行安全聚合求和而得到的，这要求各方所添加的噪声必须是离散的，同时又需支持紧致的高维隐私预算核算以及各方独立的本地噪声生成，从而使求和结果能够作为单一机制进行核算。连续高斯分布满足后两项要求，但并非离散分布；而它通常的替代方案——离散高斯分布，虽然能够匹配连续高斯分布的勒贝格差分隐私（Rényi差分隐私）界，却在一般的 ℓ₂ 敏感度界下缺乏与之相称的、可用的控制对（dominating pair），因而无法保留现代组合定理与子采样核算所带来的精度优势。作者提出了取整高斯机制（rounded Gaussian mechanism, RGM）：对实值查询添加高斯噪声，再将结果取整到固定的公开网格上最近的点；逐坐标取整可在原始查询敏感度下，在每一维度上保留一维高斯控制对。他们证明，n 个独立取整的含噪贡献之和满足尺度为 σ√n 的高斯隐私界，其代价仅为 δ 上至多 4d(n−1)e^{−π²σ²/κ²} 的加性损失，其中 d 为维度，σ 为各方噪声尺度，κ 为网格步长；并表明在足够细的网格上，取整引入的偏差可忽略不计，额外方差也很小。该论文还设计了高效的采样器，能够利用认证区间算术，从固定数量的随机比特直接采样输出网格索引，给出了截断与数值误差的隐私代价上界，并针对实数输入提供了三种即时（on-the-fly）采样器，同时为已位于网格上的输入提供了更快的查表式与索引式变体。

---

## 76. Did My Change Break the Agent? How Often Single-Run Testing Gets It Wrong

**arXiv ID:** 2612.45641 | [PDF](https://arxiv.org/pdf/2612.45641v1)

**作者:** Tanu Kansal `[一作]` `[通讯]` (eBay), Tanu Kansal (eBay)

**关键词:** `Computation and Language` `Anomaly Detection` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

在构建大语言模型智能体的团队中，人们经常修改提示词、工具和模型，但通常只在修改前后各运行一次基准测试来评估每次改动。本文衡量了此类单次运行判断出错的频率有多高。作者使用 τ-bench 2.0 零售环境，对一个智能体、其未作改动的副本以及 13 种贴近实际的改动各运行 10 次，并在第二个开放权重模型上重复了大部分实验，共得到 28,500 段经评分的对话。在 2 分阈值下，单次的前后对比会将 52%–73% 的“无改动”情形误判为提升或下降；提高阈值虽减少了这类误报，却导致大多数真实的小幅提升被漏掉。比较总分同样无法检测出仅局限于某一任务类型的性能退化，而且增加运行次数并未改善检测效果——依据实际观测运行校准的模拟显示，基于总分的检验仅有约 5% 的概率能捕捉到这类局部退化，与其误报率相当。作者进而评估了一种序贯门控方法，即在每次运行后逐一检验各任务类型；在较大的任务类型上，该方法能在 96%–100% 的情况下检测出人为植入的大幅退化，其检测极限更多取决于每类任务的数量，而非运行次数。值得注意的是，13 项改动中有一项对一个模型有益而对另一个模型有害，凸显了模型依赖性效应。所有对话、分任务结果、效应估计与代码均已公开，作为改动检验方法的测试平台。

---

## 77. Whose Stance Is It? Political Persona Prompting in LLM Stance Classification

**arXiv ID:** 2612.45650 | [PDF](https://arxiv.org/pdf/2612.45650v1)

**作者:** Nishan Chatterjee `[一作]` (Jožef Stefan Institute), Matej Martinc `[通讯]` (Jožef Stefan Institute)

**关键词:** `Computation and Language` `Classification` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

大语言模型在立场分类中的应用日益广泛，但为其赋予政治人物角色（persona）究竟能提升其对作者立场的敏感度，还是会扭曲其预测结果，目前仍不明确。为考察这一问题，作者在八个开放权重模型（Gemma-3 1B–27B 与 Qwen3 4B–32B）上，使用从 IBM-Claim-Stance、SemEval-2016 和 VAST 中抽取的 300 条配对提示，将未引导（unsteered）的基线与"中间派"（Centrism）角色以及四种方向性的"政治指南针"（Political Compass）角色（涵盖经济轴（左—右）与社会轴（自由至上—威权））进行了比较。研究发现，在 SemEval-2016 和 VAST 上，未引导模型的表现优于引导模型，因为方向性角色会导致模型对中性或离题文本也赋予立场；更大的模型总体表现更强，但对角色的模仿也更为忠实，因而准确率下降更剧烈，尤其是在偏离未引导默认值最多的右翼角色下，而"中间派"角色造成的下降幅度较小。在 IBM-Claim-Stance 上，"威权左翼"（Authoritarian-Left）角色仅在负面框架的辩论议题（如禁令类话题）上提高了准确率，因为未引导模型在此类议题上的表现接近随机水平；而在支持框架的议题上，角色设定反而降低了准确率。研究还发现，政治指南针上向右的经济偏移程度可预测 IBM-Claim-Stance 上更高的错误率，而偏离未引导默认值越多，通常会增加 SemEval-2016 和 VAST 上的错误。作者进一步证明，在配对提示上可复现的基线到角色的预测变化，有助于区分提示噪声与系统性偏差，并可用于标记存在歧义的样本。

---

## 78. A Framework for Prompt Optimization and Translation Across Foundation Models

**arXiv ID:** 2612.45639 | [PDF](https://arxiv.org/pdf/2612.45639v1)

**作者:** Abhinav Shankaranarayanan Venkataraman `[一作]` (Amazon), Suleiman A. Khan `[通讯]` (Amazon)

**关键词:** `Computation and Language` `Optimization` `Domain Adaptation` `Hyperparameter Search` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Multimodality`

本文聚焦于跨模型提示词适配这一难题：基础模型升级时，由于聊天模板约定、多模态接口、上下文长度限制以及结构化输出可靠性等方面的差异，已部署的基于提示词的系统往往会被破坏。作者提出一种受治理的、分层的适配框架，将提示词分解为可迁移的语义成分与依赖模型的结构和接口成分，仅对不可迁移的部分通过在系统级（L0）与模板级（L1）因子上的预算化搜索进行优化，其优化目标综合了任务效用、诸如模式有效性与可解析性等硬性可行性约束，以及针对随机解码下输出不稳定性的风险惩罚。在一项涵盖文本与多模态场景、包含12.8万条标注实例的大规模结构化预测任务上，自动化的提示词翻译达到了与人类专家提示词相当的效果，同时将人工迭代次数减少了97%。在多个不同的模型系列上，作者观察到语义指令可以可靠迁移，而模式约束与供应商特定的格式化则需要针对性适配；多模态信息接地能够提升召回率，但会改变成本—性能前沿。该工作将提示词视为可移植的程序，为真实部署中升级基础模型时的可靠预部署提示词适配提供了一套可审计的实施方案。

---

## 79. Technical Report: Stock Price Prediction Using a Pre-trained GPT2 Model

**arXiv ID:** 2612.45617 | [PDF](https://arxiv.org/pdf/2612.45617v1)

**作者:** Ryosuke Mori `[一作]` (Doshisha University), Kimiaki Shirahama `[通讯]` (Doshisha University)

**关键词:** `Computational Engineering, Finance, and Science` `Classification` `Representation Learning` `Transformer` `Recurrent Neural Network` `Large Language Model` `Time Series` `Finance Related`

本技术报告以日经225指数为对象，研究了预训练GPT-2模型在股价预测中的适用性，采用冻结预训练Transformer（Frozen Pretrained Transformer）框架，即保持GPT-2的大部分预训练参数冻结，仅更新少量可训练组件。作者指出，预测数值型收盘价与预测收盘价高于或低于开盘价是相关但并不相同的两类任务，较高的回归精度并不必然意味着准确的方向预测；为此，他们扩展了学习目标，引入方向感知的多任务损失，同时考虑收盘价回归与价格变动方向分类。为评估预测方向能否转化为面向交易的绩效，作者进行了基于当日开盘价至收盘价交易的简化交易模拟实验。实验结果表明，与具有代表性的时间序列预测模型LSTM和PatchTST相比，所提出的基于GPT-2的方法更为有效。此外，实验还从实证上表明，使用目标当日的开盘价即可在当日收盘价预测中取得良好性能，而额外引入OHLC特征和技术指标并不一定能提升性能。

---

## 80. Aevum: Accurate and Scalable Verification of LLM Inference via Deterministic Replay

**arXiv ID:** 2612.45611 | [PDF](https://arxiv.org/pdf/2612.45611v1)

**作者:** You-Liang Huang `[一作]` (Boston University), Yigong Hu `[通讯]` (Boston University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

为大型语言模型提供服务的云平台可能在偏离客户端指定推理配置的情况下仍产生看似正确的输出，而现有的基于证明和基于重计算的验证方法面临证明生成开销过高、重放开销巨大的问题，导致广泛验证覆盖的成本高昂，并削弱了客户端审计推理完整性的能力。为解决这一问题，作者提出了 Aevum——一个通过确定性重放实现精确且可扩展的大模型推理完整性验证框架。Aevum 用单次预填充（prefill）过程替代逐 token 的模型重新执行，并有选择地从所需的边界状态重放计算区域，从而降低重计算成本。其共享运行时将验证策略与互补的资源需求进行协调以提升吞吐量，同时通过共享证据收集和保持静态 CUDA Graph 执行的异步状态传输来降低服务提供方的开销。作者评估了 Aevum 的检测覆盖率、在线服务开销以及可信服务器场景下的可扩展性，结果表明 Aevum 优于现有验证方法，其完整验证的吞吐量相比现有基于重计算的验证方法实现了约 10 倍的加速。

---

## 81. Fixed-Budget Target-Time Best-Arm Identification in Temporally Evolving Bandits

**arXiv ID:** 2612.45596 | [PDF](https://arxiv.org/pdf/2612.45596v1)

**作者:** Dheeraj Baby `[一作]` (Amazon), Rohit Pyati `[通讯]` (Amazon)

**关键词:** `Machine Learning` `Optimization` `Sequential` `Time Series`

本文研究了多臂老虎机中固定预算的目标时刻最优臂识别（BAI）问题，其中奖励分布可能随时间演化并偏离目标决策时刻，学习者必须在该特定目标时刻识别出最优臂，且事先无法获知非平稳性的时间尺度。与通常假设平稳性的传统BAI方法，或现有非平稳方法中寻求预定义时间段内平均奖励最大的臂的做法不同，这一设定源于诸如实验室研究等应用场景——其目标是在治疗时间表的某个特定时刻识别出能产生最有利结果的干预手段。距离目标时刻越远的观测可能存在偏差且代表性较低，而部署或评估各个臂的代价高昂，这就在预算约束的管理上形成了独特的挑战，即需要在偏差与方差之间取得最优权衡。作者探讨了该目标时刻非平稳BAI问题的可识别性极限，并提出了一种在信息论意义上近似最优（仅相差对数多项式因子）且无需事先了解漂移信息的算法。在合成数据与真实数据上的实验揭示了所提方法相对于现有BAI算法的优势与不足。

---

## 82. Conflict-of-interest rules in grant review can be gamed

**arXiv ID:** 2612.45574 | [PDF](https://arxiv.org/pdf/2612.45574v1)

**作者:** Haining Wang `[一作]` (Indiana University), Jing Su `[通讯]` (Indiana University)

**关键词:** `Digital Libraries` `Tabular`

资助评审中的利益冲突规则旨在保障评审的公正性，但可能被申请者利用——通过从目标评审人所在机构招募评审人来触发回避。本研究分析了美国、英国和瑞士的5.7万余份获资助申请，以考察申请者是否会利用这一机会以及由此产生的后果。作者发现，在所研究的四家资助机构中，排除高度匹配评审人的机会普遍存在。在美国国立卫生研究院，申请者从近期公布的评审人所在机构招募评审人的频率似乎高于从其前任评审人所在机构招募的频率，即便招募需要共享课题负责人资格——而这正是触发回避代价最高的策略之一。就匹配度最高的三家评审人所在机构而言，超额招募率为每千所机构4.5（95%置信区间为-0.5至9.3），在调整既往合作与资助情况后为2.6。利用历史评审分数，作者估计，在 NIH 的九分制评分体系中，若排除一位会给处于资助线附近的申请多扣两分的评审人，可使该申请获得资助的概率从23%提高到50%。分析还发现，评审小组因机构关联而损失的专业知识通常少于因近期合作而损失的，但定向招募可能使基于机构的排除同样代价高昂。作者建议资助机构通过采用其他地方的做法来保护专业知识，包括设置替补评审人、降低评审小组成员的可预测性以及收窄利益冲突规则的适用范围。

---

## 83. Can Large Language Models Directly Construct Neural Robot Policies?

**arXiv ID:** 2612.45610 | [PDF](https://arxiv.org/pdf/2612.45610v1)

**作者:** Qian Ye `[一作]` (Jingshuo.ai), Lu Chen `[通讯]` (Jingshuo.ai)

**关键词:** `Robotics` `Robotic Intelligence` `Neural Architecture Search` `Optimization` `Spiking Neural Network` `Transformer` `Large Language Model` `Text` `Multimodality` `Benchmark`

本文研究了预训练大语言模型能否直接构建出规模较小的神经策略网络，使其无需基于梯度的策略训练即可独立执行多种机器人操作任务。作者提出了LAW（LLM Authors Weights，即大语言模型编写权重）方法：在给定任务指令、允许的策略输入以及开发环境访问权限的条件下，由大语言模型设计网络架构并设定其参数（直接设定或通过显式规则设定），并利用闭环执行轨迹对策略进行迭代优化。作者还给出了理论分析，考察了Transformer在何种条件下能够表示所需的映射关系，以及任务信息需求、反馈的价值和策略所保留的信息如何影响直接构建的可行性。在涵盖全部40项任务的官方LIBERO基准上，最优的人工神经网络（ANN）与脉冲神经网络（SNN）策略分别取得了91.60%和94.25%的平均成功率，且每种策略在所有任务上仅使用一组冻结参数，推理阶段无需调用大语言模型。在LIBERO-Plus变体上，最优策略在视角和指令发生变化时性能有所下降，但能够适应新的物体布局和机器人初始状态；通过选择性的梯度更新以及基于回滚（rollout）对八个控制权重进行调优，可将ANN的成功率进一步提升至96.15%，而若基于演示数据训练其全部控制权重，成功率反而下降。

---

## 84. CacheSplice: An Efficient Self-Speculative System for Long-Context Large Language Model Inference

**arXiv ID:** 2612.45583 | [PDF](https://arxiv.org/pdf/2612.45583v1)

**作者:** Cunyang Wei `[一作]` (University of Maryland), Yafan Huang `[通讯]` (University of Maryland)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

大型语言模型正日益广泛地应用于代码理解、文档分析和智能体工作流等长上下文场景，其中键值（KV）缓存成为制约GPU显存占用和解码速度的瓶颈。现有的长上下文推理优化方法难以同时实现低显存占用、高速度和高精度。CacheSplice将这一挑战视为一个自推测（self-speculative）推理系统，其构建于三个关键机制之上：一是高效的KV表示方法，在GPU显存中保留低位宽KV缓存用于草拟（drafting），同时将残差位卸载至主机内存；二是混合精度验证策略，仅对重要条目将残差位拼接回来，而对上下文的其余部分使用低位宽缓存，从而以最小的数据搬移代价保持精度；三是高效的注意力计算核，可直接在低位宽KV缓存上进行计算，并针对模型、硬件和工作负载进行配置适配。在A100系统上的评估表明，与vLLM相比，CacheSplice将KV缓存的GPU显存占用降低了最多5.5倍，解码吞吐量提升了最多3.3倍，同时精度与全精度推理相当。

---

## 85. More Data Will Not Tell Them Apart: Packet Ambiguity Limits IoT Device Identification

**arXiv ID:** 2612.45653 | [PDF](https://arxiv.org/pdf/2612.45653v1)

**作者:** Kahraman Kostas `[一作]` `[通讯]` (Gümüşhane University), Kahraman Kostas (Gümüşhane University)

**关键词:** `Cryptography and Security` `Classification` `Data-Centric Learning` `Tabular`

本文研究了基于数据包的物联网设备识别难题，即硬件、软件和应用需求固有的异质性导致设备间存在严重的数据不平衡。作者认为，数据包歧义性——即多个设备在网络数据包中产生相同特征值的情形——是比数据不平衡本身更为根本的障碍。通过分析从四个公开来源获取的七组数据包捕获数据，他们发现测试数据包中有10%至54%存在歧义，而这些歧义数据包占全部分类错误的54%至95%。歧义数据包比例较高的设备往往获得较低的F1分数，斯皮尔曼相关系数介于−0.63至−0.80之间。作者进一步证明，即使将训练数据扩充至八到十倍，歧义数据包上的准确率最高也仅为0.57，表明单纯扩大数据规模无法解决这一局限。此外，过采样或剔除歧义训练数据包等常见缓解策略实际上会降低宏平均F1分数，这说明数据包歧义性构成了识别性能的结构性上限，无法通过常规的数据层面补救措施加以克服。

---

## 86. PRISM: Precision Recovery through Importance and Sensitivity Mapping in Quantized DINOv3 Vision Models

**arXiv ID:** 2612.45643 | [PDF](https://arxiv.org/pdf/2612.45643v1)

**作者:** Nathanael Ren `[一作]` (Duke University), Hemasai Suhas Kurapati `[通讯]` (Duke University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Compression` `Computational Efficiency` `Convolutional Neural Network` `Transformer` `Image` `Benchmark`

本文研究了选择性的权重高精度恢复能否弥补DINOv3视觉骨干网络在对称逐通道INT4量化中所损失的ImageNet精度。作者在ViT-B/16和ConvNeXt-B两种架构上，围绕权重、通道、注意力头、模块和层等恢复粒度，将多种选择指标与随机基线进行了对比。在ImageNet-1k上，基于梯度的加权在5%的逐权重恢复预算下可弥补FP32到INT4精度差距的88.0%–90.6%。在ImageNet-100上，显著区域校准使部分低预算的ViT通道结果优于标准激活加权，但相对于随机区域的增益并不稳定。在RTX 5080笔记本GPU上的原生NVFP4基准测试中，对ViT采用5%、对ConvNeXt采用2%的梯度加权通道恢复，使两种模型的精度与稠密BF16精度之差均在0.14个百分点以内；其中ViT配置使常驻GPU模型显存占用减少了68%，在CUDA graph下批大小为32时的吞吐量提升了32%，但批大小为1时的延迟更高。在RTX 3080上，完整的W8A8量化取得了更高精度并占用了更少的常驻存储空间，优于所测试的W4A8通道恢复设置，这表明精度格式与恢复预算之间的权衡依赖于具体硬件，且W4A8通道恢复并非普遍优于更简单的量化策略。

---

## 87. ENS-LLM-IDS: Ensembles of Large Language Models for Network Intrusion Detection

**arXiv ID:** 2612.45647 | [PDF](https://arxiv.org/pdf/2612.45647v1)

**作者:** Mustafa Abdallah `[一作]` `[通讯]` (Purdue University), Mustafa Abdallah (Purdue University)

**关键词:** `Cryptography and Security` `Classification` `Anomaly Detection` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Tabular`

网络攻击在数量和复杂性上持续增长，这促使人们寻求更精确且更具适应性的入侵检测系统。大语言模型能够仅凭简短提示词对网络流量进行分类，且几乎不需要训练数据，但单个大语言模型的性能会因模型本身、提示模式以及所选示例的不同而存在较大差异。为解决这种性能波动问题，作者提出了 ENS-LLM-IDS 框架，该框架在不对模型进行重新训练的情况下，整合五个开源权重模型（Qwen2.5、Gemma4、Llama3.3、Qwen3.8 和 Phi4）在零样本、少样本和检索提示模式下的判别结果，并采用了二十余种集成组合策略，包括投票法、装袋法、提升法、堆叠法以及与经典模型的混合方法。在 5G-NIDD 和 IDS2025 两个公开数据集上的评估表明，当单个模型较弱时堆叠法的收益最大，例如在 5G-NIDD 上将零样本准确率从 0.513 提升至 0.834。然而，在检索模式下，没有任何纯大语言模型的集成方案显著优于最佳单一大语言模型，且在同一批已标注流量上训练的随机森林在零样本和少样本模式下均超过了堆叠后的大语言模型。不过，对于在所有已标注训练数据中均未出现的攻击类型，大语言模型确实带来了额外价值：将其与随机森林相结合，可在 5G-NIDD 上将此类攻击的平均召回率从 0.55 提高到 0.69，误报率为 0.07。作者已开源其代码，以支持后续研究。

---

## 88. TransLoopMPC: Model Predictive Control of Internal Computational Dynamics in Looped Transformers

**arXiv ID:** 2612.45637 | [PDF](https://arxiv.org/pdf/2612.45637v1)

**作者:** Athanasios Zeris `[一作]` `[通讯]`, Athanasios Zeris

**关键词:** `Computation and Language` `Optimization` `Explainability and Interpretability` `Transformer` `Recurrent Neural Network` `Large Language Model` `Text`

基于Transformer的语言模型通过一系列逐步优化的计算操作，从其内部表征中形成预测，而循环Transformer（Looped Transformer）通过在选择输出词元之前重复使用相同的层，使这种逐步优化过程显式化。本文研究了模型预测控制（MPC）能否在无需重新训练的情况下，于推理阶段引导预训练循环Transformer的循环计算。所提出的方法TransLoopMPC通过度量中间输出分布和隐藏表征的变化，利用一个已辨识的动力学模型来预测调整注意力与前馈残差增益所产生的影响，并在每个循环边界处应用一个带约束的优化器，选择一组增益调整序列、执行其中第一个调整，随后基于新的测量重复该过程。在预训练的Ouro语言模型上进行的实验表明，增益的有界变化会影响后续计算，且预测器能够捕捉其中的一部分响应，控制器也会随着计算的推进而调整其决策。在所评估的样本中，答案准确率相对于标称推理略有提升，但尚未确立其相对于更简单控制策略的明显优势，而在内部问题上正确回答概率的提升也未能迁移到外部评估中。该研究为预训练循环Transformer中的带约束预测反馈建立了一个框架，并强调了预测控制动作如何影响答案正确性这一问题的重要性。

---

## 89. Regime-Aware Forecasting with Adaptive Conformal Prediction and Switch-Localization Uncertainty

**arXiv ID:** 2612.45630 | [PDF](https://arxiv.org/pdf/2612.45630v1)

**作者:** Echo Diyun Lu `[一作]` (University of Lorraine), Pierric Kersaudy `[通讯]` (Pernod Ricard)

**关键词:** `Machine Learning` `Anomaly Detection` `Explainability and Interpretability` `Time Series`

呈现状态切换（regime switch）的时间序列构成了一类耦合的推断难题：突变会降低预测性能、使预测不确定性失稳，并导致状态边界难以确定。为此，本文提出一个统一的、状态感知的框架，联合处理预测、潜在状态发现、预测不确定性量化以及切换定位不确定性。预测主干采用深度切换状态空间模型（DS3M），其离散潜在状态在无需独立变点检测器的情况下同时支持非线性预测与状态识别；其预测结果与聚合自适应保形推断（AgACI）相结合，该方法能够在残差分布发生漂移时自适应调整，并通过聚合多种自适应速率避免人工调参。本文还引入了一个切换定位不确定性层，用于量化状态边界的不确定性，通过贝叶斯、保形、自助法（bootstrap）与分块置换等程序构造候选集合。该框架在六个真实数据集以及受控合成实验上，从预测精度、状态恢复、预测区间校准和切换定位四个方面进行了评估。结果表明，DS3M 能够提供具有竞争力的预测和可解释的潜在状态结构，而 AgACI 在各类校准良好的方法中给出最窄的区间，且无需人工选择速率。定位程序揭示了状态边界何时能被精确识别、以及何时因异质性变化而导致较大的定位不确定性，凸显了在非线性状态切换时间序列中联合评估预测不确定性与切换定位不确定性的重要性。

---

## 90. A Second Look at System One: What Reranking Benchmarks Miss

**arXiv ID:** 2612.45640 | [PDF](https://arxiv.org/pdf/2612.45640v1)

**作者:** Michael Iannelli `[一作]`, Alan Ai `[通讯]`

**关键词:** `Information Retrieval` `Retrieval` `Benchmark` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text`

本文研究了信息检索中标准评分实践（即对未经评判的段落不给予任何分数）如何影响检索系统之间的比较，具体做法是在8B规模上复现与System One的匹配比较。作者发现，专用的重排序器在所测试的全部十个集合上均优于决策模型Kev，而在八个经过审计的集合中，Kev在前十条结果中返回的未评判段落数量约为重排序器的1.7倍。为弥补因评判缺失造成的差距，作者探讨了若干校正机制：由两个语言模型组成的校准小组依据排序提示词的不同，可弥合平均差距的51%–58%，而基于前十条成员身份的无文本安慰剂（placebo）可弥合76%–82%。然而，该小组对某位作者的评分以及独立评估者随后为Touché段落给出的评分的预测都更为准确，尽管两种校正方法在贴近这些后续评判所产生的差距变化方面都不够可靠。当隐藏官方评判以模拟所观察到的评判缺失模式时，该小组对恢复平均差距所需校正量的超出幅度为2%–4%，安慰剂为38%–41%，而未校准评判者的评分最接近作者的评估，但对该校正量的超出幅度最大。根据作者的审计推算出的收益使重排序器平均仍处于领先地位，不过在某一种提示词措辞下，置信区间包含了零。作者建议，评估校正方法的准确性应将评分预测检验与已知分数差异的恢复作为两项独立的评估分别进行。此外，本文还表明查询的表述方式十分重要：向决策模型Decider询问"所需"（needed）而非"相关"（relevant）证据，可将留出集MuSiQue问题上的完整链条召回率从58.7%提升至73.2%。

---

## 91. Context-Slot Priors in AI Source Selection for AEO and GEO: Controlled Measurements on One Model

**arXiv ID:** 2612.45621 | [PDF](https://arxiv.org/pdf/2612.45621v1)

**作者:** Soroush Mehri `[一作]` (Elementera AI), Maziar Gomrokchi `[通讯]` (Elementera AI)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本研究考察了来源在AI模型上下文窗口中的位置是否会影响其在生成答案时引用哪些来源——这一因素与答案引擎优化（AEO）和生成式引擎优化（GEO）相关，且常与搜索排名相混淆。作者采用受控实验设计，从24个合成实体中抽取六个候选来源（未提供任何区分优劣的特征或排名标签），并将某一来源的逐字节相同副本依次轮换置于全部六个上下文槽位，以直接测量槽位先验效应。在单一OpenAI模型部署（gpt-5-5，温度0.7，低推理强度）上，每个槽位测试1,008条答案，结果显示首个槽位的引用率为0.4881（95%置信区间[0.4593, 0.5139]），而末位槽位仅为0.0982，相差39.0个百分点（95%置信区间[35.9, 42.1]）。值得注意的是，引用率曲线并非单调：其在第四个槽位处达到最低值（0.0625），并在第六个槽位处出现微弱回升，表明存在非线性的位置偏差。作者强调，上下文槽位不等同于搜索排名，这些发现仅适用于单一模型在单一受控设置下的情形，且所使用的特定OpenAI部署版本此后已被下线，使得在该配置下的运行结果无法复现。

---

## 92. On Euler Spline Networks as Implicit Neural Representations

**arXiv ID:** 2612.45608 | [PDF](https://arxiv.org/pdf/2612.45608v1)

**作者:** Przemyslaw Musialski `[一作]` `[通讯]` (New Jersey Institute of Technology), Przemyslaw Musialski (New Jersey Institute of Technology)

**关键词:** `Machine Learning` `Representation Learning` `Computational Efficiency` `Optimization`

本文提出了欧拉样条网络（Euler spline networks），这是一类隐式神经表示，其构造方式是对方波反复积分，其中每一次积分都会使多项式次数升高一次，并在保留基频的同时衰减高次泛音。在全网使用相同权重与偏置的条件下，这一网络族从周期性的三角激活、二次激活一直延伸到极限情形下的正弦表示网络（SIREN）。作者推导了在任意固定深度处该场及其空间导数的带符号渐近展开，并表明两个深度与宽度完全相同的正弦网络可以精确表示同一个场，但在用欧拉样条替换后其收敛速率不同，这提供了一种通过逐项抵消泛音来规定收敛速率的机制。对于跨各次幂采用单一仿射替换的情形，在单位基频归一化下，最小宽度随规定的收敛底数线性增长；在单位峰值归一化下则呈二次增长。在实验中，直接训练的三次欧拉样条网络在所研究的各项任务上达到了与同等规模的 SIREN 相当的重建精度。该构造还揭示了逼近任意给定正弦网络的两种途径：在仿射参数固定时提高多项式次数，或在深度不变时于多项式次数固定的情况下增大宽度；其中后一种途径在紧域上仅用三次幂即可同时以任意精度逼近该场及其前两阶导数。

---

## 93. GATOR: What Makes Conversations Successful in Collaborative Navigation?

**arXiv ID:** 2612.45603 | [PDF](https://arxiv.org/pdf/2612.45603v1)

**作者:** Kourosh T. Baghaei `[一作]` (George Mason University), Antonis Anastasopoulos `[通讯]` (George Mason University)

**关键词:** `Computation and Language` `Classification` `Explainability and Interpretability` `Text`

本文研究了在双方均无法看到彼此位置的情况下（尤其是在户外环境中），两人如何通过交流协作成功导航。作者开发了GATOR（Guide and Tourist Outdoor Race，导游与游客户外竞速）系统，这是一款双人游戏，设定在曼哈顿虚拟街景环境中：能够看到路线的"导游"必须仅通过文字聊天，在八分钟内引导看不到路线的"游客"到达目的地。在来自154名参与者的两个阶段共475轮实验中，第一阶段（400轮）对聊天消息按类型进行标注，并采用带SHAP值的逻辑回归将对话特征与成功速度和成功率相关联；结果表明，仅凭游戏前90秒的特征即可比朴素基线更好地预测游戏结果，且进展更快的游戏往往涉及更多对地标物的提及、更长的消息，以及游客对导游指令的确认回应。作者将这些定量结果与质性分析相结合，识别出成功对话的三个关键要素：描述性语言、在行动前寻求澄清，以及积极参与（如及时回应）。在第二阶段（75轮）中，玩家被明确要求遵循上述策略，成功率达到78%，高于第一阶段的66%，表明这些对话要素有助于改善协作导航的结果。这些发现旨在为人与AI智能体协作导航的设计，以及未来视觉-语言导航的数据收集工作提供参考。

---

## 94. Cetus: Characterizing Energy-Efficient Multi-Tenant MoE Deployment Decisions on Limited Heterogeneous Resources

**arXiv ID:** 2612.45601 | [PDF](https://arxiv.org/pdf/2612.45601v1)

**作者:** Helya Hosseini `[一作]` (University of Maryland), Bahar Asgari `[通讯]` (University of Maryland)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Agentic AI` `Text` `Benchmark`

本文研究了在资源受限的异构工作站上为多租户大语言模型服务进行节能资源分配所面临的挑战，其中各租户各异的延迟需求使部署决策更加复杂。作者借助专家混合（Mixture-of-Experts，MoE）执行策略，该类策略在GPU与CPU之间以不同方式分配计算与内存，从而实现灵活的资源分配与GPU共享，并对十个MoE模型和一个稠密模型的此类策略进行了刻画。他们的测量结果表明，延迟最优的配置可能带来更高的能耗，而对每个租户的配置进行独立优化可能降低系统整体效率。在580个部署场景中，Cetus在五个层级的系统知识条件下（从硬件与模型规格到全面的实测数据）比较了传统的放置方法与基于大语言模型的智能体。结果显示，在36%的最小化功耗多租户场景中，GPU共享使最优功耗至少降低5%。当智能体仅依赖硬件与模型规格时，它们在494个最小化功耗场景中的50%–63%内识别出的部署方案与参考功耗最优值的偏差不超过5%，而在基于估计成本的条件下，最优启发式方法与精确搜索的该比例均为39%。有选择地对四个配置进行实测剖析，可将近最优比例提升至70%，其代价中位数为1.7 GPU小时，达到或超过了所有不依赖候选配置实测数据的智能体的表现。

---

## 95. BRACE-KV: Risk-Controlled Budget Selection for KV-Cache Compression

**arXiv ID:** 2612.45573 | [PDF](https://arxiv.org/pdf/2612.45573v1)

**作者:** Hyunjin Yi `[一作]` (Florida State University), Weikuan Yu `[通讯]` (Florida State University)

**关键词:** `Computation and Language` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

KV缓存内存是长上下文大语言模型推理的主要瓶颈，而现有大多数压缩方法为所有请求分配固定的缓存预算，从而导致要么过度分配浪费缓存、要么分配不足而降低任务性能。BRACE-KV通过为每个请求选择缓存预算并同时控制分配不足的概率来解决这一问题，它定义了"稳定预算需求"，即在所有已测试预算中，从该预算起所有更高预算的性能均处于FullKV得分预设容差范围内的最小预算。该框架证明了分配不足可由每个请求的单一临界得分来刻画，从而能够在留出数据上进行阈值校准，并给出高概率保证，使未来的分配不足风险低于用户指定的目标。在LongBench上的四种8B模型-后端配置中进行的评估表明，在规定的风险限制下，采用临界得分校准的BRACE-KV在各校准策略中平均所选预算最低，仅为FullKV的38.86%，而受同一限制约束的校准固定预算策略则需要多出2.32倍的预算。数据集身份路由诊断进一步显示，临界得分策略在不依赖推理阶段数据集身份的情况下，弥补了固定策略与路由策略之间预算差距的91.8%。

---

## 96. What Survives Preemption? Validating LLM Post-Training Recovery Across Accelerators

**arXiv ID:** 2612.45686 | [PDF](https://arxiv.org/pdf/2612.45686v1)

**作者:** Loki Chen `[一作]` (Meta AI), Xi Liu `[通讯]` (Meta AI)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Text` `Benchmark`

被抢占的大模型后训练任务可能面临数分钟的GPU等待，而另一个资源池却有可用算力；检查点也可能加载到可用硬件上，但学习者却无法判断哪些已保存的响应和教师分数应纳入其下一次更新。作者提出了NextUpdate，这是一个用于验证学习者在监督微调（SFT）、基于GRPO的强化学习以及同策略蒸馏之间可复用哪些训练器状态与在途工作的系统。其双队列调度器会比较候选牺牲者所能保留的工作量，并在资源池提供算力时重新审视任务放置，同时可选的分配规则会检查所提供的设备能否维持该任务原有的热训练速率。评估涵盖英伟达A100、H100和GB200 GPU、AMD MI350X、谷歌TPU v7以及MTIA Iris，模型规模最高达350亿参数。SFT在全部四类加速器上都达到了质量目标。在五组匹配的SFT重启实验中，一块MI350X维持了单块H100热训练速率的1.40至1.71倍。在四组配对的H100重启实验中，复用已完成的rollout使训练完全部64个未完成组所需的平均时间相比在同一引擎上重新生成缩短了28%。在三组时长五分钟的SFT试验中，输入预先就位且本地GPU在前半程不可用的情况下，迁移已完成的48次更新优于每次试验中等待等待所完成的16次更新。

---

## 97. Conditional uncertainty quantification and reliability analysis of corrosion initiation time for reinforcing steel under chloride ingress: A PCE-KCQ method

**arXiv ID:** 2612.45763 | [PDF](https://arxiv.org/pdf/2612.45763v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Optimization` `Stochastic Differential Equation` `Physics Related`

针对氯离子侵入环境下钢筋锈蚀起始时间的不确定性问题——该不确定性源于扩散系数、表面氯离子浓度等随机参数——本文提出了一种将多项式混沌展开（PCE）与关键条件商（KCQ）框架相融合的条件不确定性量化方法PCE-KCQ。该方法采用响应引导主成分分析（RGPC）提取对响应影响最为显著的监测信息，利用PCE构建随机响应与测点氯离子浓度之间的代理模型，并运用KCQ理论推导条件概率密度、条件均值和条件标准差的计算公式，从而实现离线样本库与在线条件评估的解耦，达到高效评估的目的。数值算例表明，PCE-KCQ所得的条件均值、标准差和可靠度估计与参考解接近，而计算成本显著降低。与无条件量化相比，引入实测氯离子浓度数据可使条件标准差降低约57%–87%。在一个三维梁算例中，当目标可靠指标为0.90时，PCE-KCQ预测的维护触发时间比无条件结果晚约10.5年，为耐久性评估与维护决策提供了更为具体且非保守的依据。

---

## 98. TitleBridge: Recovering Missing Documents for Two-Hop Retrieval with Title Mentions

**arXiv ID:** 2612.45681 | [PDF](https://arxiv.org/pdf/2612.45681v1)

**作者:** Xiao Yue `[一作]` `[通讯]` (Oakland University), Xiao Yue (Oakland University)

**关键词:** `Information Retrieval` `Retrieval` `Computational Efficiency` `Retrieval-Augmented Generation` `Text` `Benchmark`

本文研究了多跳检索中缺失第二跳文档的恢复问题，其思路是利用检索到的段落中出现的精确页面标题提及。所提出的方法 TitleBridge 扫描混合检索器的前三条结果以获取完整的页面标题，利用双向提及信号对候选文档进行重排序，并在十个输出位置中最多保留两个用于链接页面，无需额外训练、生成式模型、命名实体识别器或图传播。在 2,363 个多文档 MuSiQue 问题上，TitleBridge 在返回十条结果时的完整文档检索率相比池内标题重排序器提升了 5.80 个百分点（95% 分组自助法置信区间为 [3.86, 8.07]），完整支持段落覆盖率从 17.22% 上升至 23.15%；提升主要集中在 1,199 个两跳问题上，其完整文档覆盖率从 39.95% 升至 53.21%，而在三跳或四跳问题上影响甚微。在 492 个留出的 HotpotQA 问题上，完整文档检索率从 86.38% 提升至 92.68%。在 MuSiQue 上返回十条结果时，与词法查询扩展和基于标题锚定的图游走方法相比，TitleBridge 取得了相当的整体文档覆盖率，但后处理时间中位数显著更低（2.63 毫秒，而图游走为 134.14 毫秒），不过当仅返回五条结果时，图游走能检索到更多完整的两跳文档集合。

---

## 99. Why Silicon Sampling Fails

**arXiv ID:** 2612.45751 | [PDF](https://arxiv.org/pdf/2612.45751v1)

**作者:** Carter Blair `[一作]` (Harvard University), Milind Tambe `[通讯]` (Harvard University)

**关键词:** `Computation and Language` `Data Synthesis` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Tabular`

本文研究了"硅基采样"（silicon sampling）方法——即让语言模型对同一问卷作答数百次，每次模拟一个不同的人设——为何无法再现问卷回答之间的协方差结构。在十份问卷和六种语言模型上，作者表明，由人设生成回答所估计的回归效应，其准确性甚至不如简单地将所有效应设定为零，这意味着人设方法引入的噪声多于信号。相比之下，当直接要求同一模型给出总体层面的效应，而非让其扮演个体角色时，其准确性可与200名真实受访者的样本相当。作者识别出这一失败背后的核心机制：人设产生其所属人口群体中最常见答案的频率远高于真实受访者；作者并从形式上证明，仅向模型提供人口统计信息时，模型通过对所有相同画像者给出完全一致的预测来最大化个体层面的准确性，由此抹去了组内变异——而正是这种组内变异构成了真实问卷中回答之间大部分协方差的来源。基于这些发现，作者建议直接向模型询问目标统计量，而非试图模拟个体受访者。

---

## 100. A Tutorial on Multi-Objective Optimization for Modern Machine Learning: Foundations, Recent Advances, and Emerging Applications

**arXiv ID:** 2612.45749 | [PDF](https://arxiv.org/pdf/2612.45749v1)

**作者:** Liuyuan Jiang `[一作]` (University of Rochester), Jia Liu `[通讯]` (Ohio State University)

**关键词:** `Machine Learning` `Optimization` `Recommendation System` `Reinforcement Learning from Human Feedback` `Federated Learning` `Reinforcement Learning` `Large Language Model` `Text` `Audio` `Review/Survey Paper`

本教程论文探讨了现代机器学习中多目标优化所面临的挑战：系统需要同时满足相互竞争的目标，例如在推荐系统中平衡用户参与度与长期满意度，或在语言模型中遗忘特定信息而不损失其他能力。作者指出，加权求和虽然是常用的起点，但其权重调优代价高昂，并且在非凸帕累托前沿上可能遗漏帕累托最优解。本教程将帕累托最优性与稳定性的几何性质同多目标优化算法的设计与分析联系起来，阐释标量化、多梯度方法以及偏好引导方法如何选择不同的折中方案。论文进一步考察了降低目标梯度计算与组合代价的方法、客户端持有不同数据或目标时的坐标更新方式，以及在双层问题的单层或双层中处理多个目标的途径，并将算法选择与其假设条件、计算代价和收敛性保证相对应。论文通过排序与推荐、多语种语音处理、无线通信网络、语言模型遗忘以及强化学习等应用实例，说明问题结构如何影响方法的选择。

---

## 101. Machine-Checked Lower Bounds for Private and Byzantine-Robust Aggregation

**arXiv ID:** 2612.45690 | [PDF](https://arxiv.org/pdf/2612.45690v1)

**作者:** Anuj Sharma `[一作]` (Netaji Subhas University of Technology), Suresh Kumar `[通讯]` (Netaji Subhas University of Technology)

**关键词:** `Cryptography and Security` `Federated Learning` `Optimization` `Anomaly Detection`

本文在 Mathlib 之上用 Lean 4 为联邦学习中的拜占庭鲁棒且满足差分隐私的聚合建立了机器检验的下界，不含任何未经证明的步骤，且仅依赖三条标准公理。作者探讨的核心问题是：当同时要求抗拜占庭腐蚀与差分隐私时，任意聚合规则所不可避免的基本误差下限是什么。论文证明了三个主要结果。第一，在 $n$ 个客户端的情形下，崩溃点为 $n/2$，且这一结论在两种意义上成立：一旦半数客户端被腐蚀，就没有规则能保持准确；每个平移等变的规则都在该阈值处崩溃；而在阈值以下，截尾均值在意见一致的诚实客户端上是精确的，并且在替换（污染）模型下是有界的。第二，针对 $f$ 个拜占庭客户端，作者用一个与概率无关的"两个世界"论证，在诚实方方差预算为 $σ^2$ 的条件下得到误差下限 $(σ/2)\sqrt{f/(n-2f)}$，该结论同时适用于确定性规则和随机化机制；即使面对非自适应（oblivious）攻击者，该下限也已被强制成立，并且当 $2f \to n$ 时无界增长。第三，对于一个同时满足 $ε$-差分隐私、并且在数据位于半径为 $R$ 的球内、面对 $f$ 个拜占庭客户端时能以置信度 $p$ 达到精度 $s$ 的机制，论文证明隐私代价与鲁棒性代价是可加的：对每个满足 $0 < f+k$、$2f+k < n$ 且 $e^{kε}(1-p) < p$ 的 $k$，都有 $\min((f+k)R/(n-f),\, σ\sqrt{(f+k)/(n-2f-k)}) \le 2s$，这意味着差分隐私的代价约相当于额外 $\log(p/(1-p))/ε$ 个被腐蚀的客户端。支撑这些结果的是一套可复用的技术工具箱，包括 Le Cam 两点检验法与极小化风险下界、结合 Pinsker 不等式与张量化的 KL 散度（用于导出干净样本的高斯下界 $Ω(σ/\sqrt{n})$）、Assouad 引理、Fano 界的算术核心、由单条堆积（packing）引理导出的量化机制与隐私机制的容量界、作为 $dR/(nε)$ 隐私均值估计速率之指数基础的 Gilbert-Varshamov 码，以及两点下界的高概率形式。

---

## 102. Rethinking Data, Annotation, and Targets in Deep Learning for Skin Image Analysis

**arXiv ID:** 2612.45735 | [PDF](https://arxiv.org/pdf/2612.45735v1)

**作者:** Kumar Abhishek `[一作]` `[通讯]` (Simon Fraser University), Kumar Abhishek (Simon Fraser University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Classification` `Data-Centric Learning` `Anomaly Detection` `Convolutional Neural Network` `Image` `Biomedical Data` `Benchmark`

用于皮肤病图像分析的深度学习方法在标准基准数据集上已达到专家水平的准确率，但此类进展依赖于一些简化假设，这些假设便于基准评测，却与真实临床条件相背离。本博士研究重新审视了皮肤损害处理流程各环节中的关键假设：标准训练方案是否适用于稀缺、类别不平衡且标注不完美的数据；病灶是否存在唯一的正确分割；诊断是否是唯一值得预测的输出。针对严重类别不平衡下的训练问题，作者提出了基于马修斯相关系数的分割损失函数、一种保持流形的mixup推广形式ζ-mixup，以及一种以预测分割质量而非模型置信度来确立伪标签可靠性的质量引导半监督框架。在标注方面，本工作无需标注者之间的对应关系即可发现合理且多样的分割风格，并证明标注者之间的一致性程度与恶性程度相关、仅凭图像即可预测，且当将其作为软性临床特征使用时可提升诊断准确率。在预测目标方面，本研究直接预测临床处置方案，而非从诊断结果推导得出，并从二维图像中恢复病灶隆起程度——这一通常是临床医生通过触诊评估的特性。除上述方法之外，本研究还发布了修正后的基准数据集以及规模最大的公开多标注者皮肤损害分割数据集，将数据质量、标注者分歧和预测目标视为设计决策而非默认设定，并提供公开资源以供进一步研究。

---

## 103. Leveraging Large Multimodal Models for Road Safety Assessment: Data Mining and Risk Profiling Using Street-Level Imagery

**arXiv ID:** 2612.45726 | [PDF](https://arxiv.org/pdf/2612.45726v1)

**作者:** Zhi Hern Tom `[一作]` (University of Melbourne), Shanika Karunasekera `[通讯]` (University of Melbourne)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Autonomous Driving` `Safty and Privacy` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Image` `Multimodality` `Tabular`

主动式道路安全管理传统上依赖历史事故数据，而这类数据缺乏开展预防性风险评估所需的细粒度环境信息；街景影像（SVI）虽是一种内容丰富却尚未被充分利用的数据来源，但现有的监督式特征提取方法资源消耗大，且依赖缺乏灵活性、需专门定制的计算机视觉模型。本研究提出了一个框架，利用大型多模态模型（LMM）的零样本能力，大规模地自动提取语义丰富的道路安全指标。该框架应用于澳大利亚维多利亚州的桑伯里（Sunbury），采用模式驱动的提示本体（schema-driven prompt ontology）从双向街景影像中提取了十五项道路特征，并通过五轮重复性检验，以及在五种零样本LMM、零样本CLIP和监督式视觉基线之间就972个选定样本对进行标注一致性比较，以量化稳定性与标注者一致性。这些提取的特征被整合进机器学习模型，用于评估严重度加权事故成本（TWCC），在桑伯里取得XGBoost测试集R²为0.72，在吉斯伯恩（Gisborne）的复现R²为0.70；同时还在桑伯里、吉斯伯恩以及英国、德国和美国的三个外部城镇样本中评估了伤害事故发生的二分类问题，其中直接迁移的回溯性排序相比按道路功能类型分组的AUC提升了0.094至0.168。基于SHAP的可解释性分析显示，不同道路类别与重叠交叉口呈现出各异的预测关联特征，但作者明确表示并不主张因果效应。该框架每1,000个影像对的推理成本（按公开定价计算，不含影像采集与审核费用）为0.36至6.72美元，为扩充道路数据集和支持主动式安全诊断提供了一种可扩展的方法。

---

## 104. Learning From Its Own Critique: Dynamic Rich-Feedback Alignment in Multi-Turn Dialog

**arXiv ID:** 2612.45732 | [PDF](https://arxiv.org/pdf/2612.45732v1)

**作者:** Siddharth Sabata `[一作]` (Inflection AI), Jofish Kaye `[通讯]` (Inflection AI)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Knowledge Distillation` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Sequential`

本研究以一个具有演化情绪状态的角色条件化用户模拟器所产生的文本批评，作为对人与AI耦合系统这一固有难题的受控替代，考察其能否改善或在多轮对话中扰乱策略学习。在RLVER-EN（一个多轮情感支持环境的英语改编版本）中，作者将标量奖励学习（GRPO）与失败路由式自蒸馏在从8B到32B参数的四个Qwen3规模上进行了比较。在这一单随机种子研究中，基于批评的自蒸馏损害了8B策略，产生-2.4分的平均差距，但在32B规模上带来+1.8分的提升，同时还加快了学习速度；一种离线批评筛选指标与全部四个层级上最佳检查点增益的排序相吻合。这些结果表明，仅提供更丰富的反馈并不足以实现动态对齐，因为其收益取决于学习者能否随着交互的演进而加以利用，不过这一模式能否跨训练运行泛化并迁移到真实的人机交互，仍是一个悬而未决的问题。

---

## 105. AgenticOps: Accepting the Work of Coding Agents on Evidence, Not Agreement

**arXiv ID:** 2612.45715 | [PDF](https://arxiv.org/pdf/2612.45715v1)

**作者:** Yongyao Duan `[一作]` (OpenCSG), Ran Chen `[通讯]` (OpenCSG)

**关键词:** `Software Engineering` `AI Code Assistant` `Safty and Privacy` `Agentic AI` `Large Language Model` `Text`

随着编码智能体开始承担完整的软件项目，组织面临一个难题：如何决定何时合并其工作成果，因为错误的决策会将缺陷引入共享代码库，并使有缺陷的实现变成未来智能体的正向训练样本。此前的 AgentOps 工作主要关注追踪智能体行为与诊断失败，但即使实现遗漏了某项需求，追踪记录仍可能显示每一步都按计划执行；而让另一个智能体编写测试，若两个智能体以相同方式误读规范，遗漏仍可能无法被发现。作者提出 AgenticOps 这一工程实践，其核心在于验收取决于执行工作的智能体无法控制的证据：团队在工作开始前定义验收标准，核查拟合并的确切版本，记录任务归属，让继任者从已发布的提交处恢复工作，并允许智能体报告缺陷但不赋予其批准变更的权限。在针对七个从零构建的项目共 21 个实现的对比中，将智能体编写的测试与隐藏测试进行比较，结果发现 14 个通过了其作者编写的所有测试的实现中，仅有一个同时通过了全部隐藏测试；而在 15 组配对中，有 9 组由同行智能体编写的测试偏好了在隐藏测试中得分较低的实现。对作者所在组织六周合并记录的考察进一步显示，在审批为可选的分支上，380 项变更中有 297 项未经审批或智能体审查即被合并。这些发现表明，团队应利用智能体编写的测试来发现缺陷，但在合并前必须要求独立的检查。

---

## 106. Is AI for Humanity or Humanity for AI? A Multidimensional Framework for Assessing Human Benefits, Resource Costs, and Societal Risks

**arXiv ID:** 2612.45710 | [PDF](https://arxiv.org/pdf/2612.45710v1)

**作者:** Md. Najib Hasan `[一作]` (Wichita State University), Nazmul Siddique `[通讯]` (Ulster University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Review/Survey Paper`

人工智能的快速发展提升了生产力、科学发现与经济机遇，但随之而来的财务、人力、算力与环境资源需求的增长，以及就业替代、不平等和知识依赖等问题，促使人们追问一个根本性问题：人工智能是否真正服务于人类发展。本研究通过对237条记录（其中包含207项定量观测）的结构化证据综合，考察人工智能的收益与代价，并提出"人工智能—人类平衡"（AIHB）框架。该框架是一种数学化的评估方法，整合了人类收益、资源成本、风险、公平性与人类自主性等维度，并采用具有不确定性感知能力的不可补偿性决策准则，以防止性能提升掩盖不可接受的成本或人类能力的退化。该框架通过24,000次蒙特卡洛模拟试验以及48,000次比较评估进行检验，评估场景涵盖软件工程与教育两个领域，比较了纯人类、纯人工智能、传统人机协作与受约束（防护式）人机协作四种配置。综合证据显示，人工智能在带来生产力提升的同时，也伴随着资源需求增长、就业不确定性、社会差距扩大以及独立学习能力可能下降等问题。模拟结果表明，在84.5%的有利于人工智能的质量比较中，未能确立完全满足数值化AIHB可接受性的结论；在模拟的依赖情境下，传统人工智能辅助可将即时任务质量提高约11分，但会使独立知识保持水平下降约12分，而受约束的协作模式则能保持正向的知识保持效应。上述发现凸显了以性能为中心的评估方式的局限性，并将AIHB定位为评估可持续、公平且以人为本的人工智能发展的基础。

---

## 107. Energy-efficient SDN routing with deep learning for data center networks

**arXiv ID:** 2612.45731 | [PDF](https://arxiv.org/pdf/2612.45731v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency` `Graph`

为应对云存储服务指数级增长所导致的数据中心网络能耗急剧上升问题，本工作提出了一种基于软件定义网络（SDN）的节能路由架构。该系统的核心是一种新型路由算法，将最短路径优先（SPF）原理与深度学习决策模块相结合，在保障服务质量的同时动态选择低能耗路径。网络设备通过OpenFlow协议的自定义扩展交换状态信息，使SDN控制器能够依据实时能耗与性能指标做出数据驱动的路由决策。所提出的架构通过仿真以及在真实网络拓扑上的实验进行了验证。实验结果表明，与标准OSPF路由相比，所提出的GMPC方法能够降低能耗，在仿真网状拓扑中实现最高7%的节能效果，在真实网络环境中实现约5%的节能效果，同时将服务质量维持在可接受的阈值范围内。在合成流量和类生产流量条件下均验证了节能效果。

---

## 108. Computing the center of k uncertain points on Trees

**arXiv ID:** 2612.45746 | [PDF](https://arxiv.org/pdf/2612.45746v1)

**作者:** Susu Yang `[一作]` (Cleveland State University), Jingru Zhang `[通讯]` (Cleveland State University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究树上一类不确定点的单中心问题的变体，其输入包括一棵边加权树、n 个加权不确定点（每个不确定点对应位于树边上的 m_i 个区间，且各区间上出现位置的概率服从均匀分布），以及一个整数 k ≤ n。目标是在树上找到一个点，使其到其中 k 个不确定点的最大加权期望距离最小。作者指出，此前尚未有研究针对树上的不确定点（包括路径情形）讨论过该问题。他们针对一般树情形以及离散版本（即每个不确定点以给定概率出现在 m_i 个孤立点上）给出了运行时间为 O(|T| + M log M log²n + n log²M log n + n² log n log M) 的精确算法，并针对树退化为路径的特殊情形给出了运行时间为 O(M log M + n log²n) 的算法。其中 |T| 表示树的顶点数，M = Σ m_i 表示所有不确定点的外观区间或点的总数。

---

## 109. Provable Purchase: Verified Authorization and Evidence for Card Disputes

**arXiv ID:** 2612.45670 | [PDF](https://arxiv.org/pdf/2612.45670v1)

**作者:** Jodi Durst `[一作]` (ChainIT Pay), Jeremy Blackburn `[通讯]` (ChainIT)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Finance Related`

本文探讨了商户在应对银行卡争议（拒付）时所面临的难题：当争议到达收单机构时，该笔交易往往已发生在数周之前，商户不得不从收银、支付处理、履约以及客户服务等多个系统中分散的记录去还原事件经过。作者提出将 ChainIT 交易真相架构（Transaction Truth Architecture）应用于银行卡购买及其争议场景，引入"争议证据档案"（dispute evidence profile），将经过验证的主体（个人或组织）、支付账户的使用权、当前授权状态与适用的合规规则、经批准的采购、已执行的指令以及已记录的结果串联起来。购买行为被表示为一个带有摘要（digest）的规范化交易对象，其生命周期记录相互关联，并在预设的终止状态处加以封存；作者认为这一关联对于代理发起的采购尤为重要，因为一份有用的记录必须确立授权的来源与边界，并说明该授权在指令发出时是否支持了实际发生的购买。作者提出的"争议证据包"（Dispute Evidence Package）可通过参与试点的收单机构提供相关记录，披露范围依具体争议而定；该记录被设计为保持中立——它既可以支持已履行自身义务的商户，也可以证明某笔交易超出了授权范围，而最终结果仍由网络规则、适用法律和基础事实决定。作者以两个场景（消费者代理与商业采购代理）对该档案进行了说明，并描述了在既定试点中如何衡量证据完整性、响应时间与争议经济性，但并未报告实证性能结果。

---

## 110. Breaking into 3D: Upside-Down Augmentation Cuts Monocular Lifting Error on Breakdance Inversions by About 30 Percent

**arXiv ID:** 2612.45724 | [PDF](https://arxiv.org/pdf/2612.45724v1)

**作者:** Ryo Sakuma `[一作]` (Rikkyo University), Shinnosuke Ishikawa `[通讯]` (Rikkyo University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Data-Centric Learning` `Image` `Video` `Benchmark`

单目二维到三维姿态提升方法在倒立类breaking动作上表现不佳，因为公开的三维训练数据集中几乎不包含此类姿态。简单地将训练姿态上下翻转虽然能引入倒立，但会产生物理上不合理的运动，而这种数据增强对真实breaking动作是否有效此前尚未得到验证。作者构建了一个富含真实倒立姿态的评估数据集，利用三部同步智能手机对两名舞者进行三维三角测量，并设计了相应的评估协议：使用检测得到的二维输入，以及一个排除该输入相机的第二参考视角。在AIST++和AthletePose3D上对一个提升模型进行微调后，五种能够产生倒立的增强方法均使这两名舞者的倒立姿态误差降低约30%（其中一名舞者贡献了95%的计分倒立帧），并将前后方向准确率从61.5%提升至77%–81%，而左右翻转则未带来此类收益。对BRACE数据集中另外40名舞者进行的盲测定性检查在全部五种产生倒立的增强方法上均呈现一致趋势。在探索性分析中，随机朝相机方向或背离相机方向的倾斜在接近完全倒立的姿态上效果较弱，而在AIST++中出现的短暂倒立片段上，上下翻转的结论发生了反转，表明该方法存在一定的边界条件。

---

## 111. Neo-Vitalist Intuitions About AI Consciousness

**arXiv ID:** 2612.45740 | [PDF](https://arxiv.org/pdf/2612.45740v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Large Language Model` `Text`

本文对"意识需要生物基底"这一主张进行了批判性考察，认为此类主张本身并不构成对计算功能主义的挑战。作者指出，指出关于计算的常见误解或主流意识研究中的局限，并不能为接受生物自然主义提供正面理由；相反，需要有一种具体的说明，解释所提出的生物属性为何以及如何对主观经验具有重要性。本文提出了这样一个问题：语言模型和机器人在缺乏生物基底的情况下为何已经能够相当好地运作，并指出较强版本的生物自然主义类似于历史上的活力论推论，其断言超出了实验实际所能确立的范围。作者在结论中设想了一种未来情形：当人工智能对经验的报告源于可靠的自我监控以及对相关概念的胜任运用，而非模仿或迎合时，尽管这种情形并不能证明人工智能拥有意识，但如果在人类与人工智能之间不再存在任何相关的、可检验的差异，那么坚持认为只有人类拥有意识，就可能不再是一个有意义的科学陈述，而仅仅反映出一种个人世界观。

---

## 112. Explanation Multiplicity

**arXiv ID:** 2612.45706 | [PDF](https://arxiv.org/pdf/2612.45706v1)

**作者:** Vincent Guan `[一作]` (University of British Columbia), Deanna Needell `[通讯]` (University of California, Los Angeles)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Classification` `Safty and Privacy`

本文关注的是事后解释对观测标签噪声的稳健性问题，而这一问题相较于模型预测对输入扰动的稳健性而言受到的关注较少。作者提出了一个解释多重性框架，将其定义为：在基于从底层数据分布的某种近似中抽取的标签所训练出的不同模型之间，针对同一个体分类结果所能产生的解释的取值范围。他们在每个训练所得的模型下，采用SHAP方法和基于梯度的方法评估特征重要性，并推导出跨模型解释多重性的渐近界，从而揭示了相关理论局限性，尤其是在应用于线性分类模型时。该理论在合成实验中得到了验证，结果表明解释多重性相较于现有的预测多重性度量具有独特的性质。在真实世界数据的实验中，作者观察到不同的受保护群体所达到的解释多重性水平存在差异，这提示该现象可能与公平性相关的人口统计学特征之间存在交互作用。

---

## 113. Beyond Attack Success Rates: Understanding and Evaluating Cross-Agent Attacks with MASRange

**arXiv ID:** 2612.45723 | [PDF](https://arxiv.org/pdf/2612.45723v1)

**作者:** Nahom Birhan `[一作]` (Old Dominion University), Daniel Takabi `[通讯]` (Old Dominion University)

**关键词:** `Artificial Intelligence` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

基于大语言模型的多智能体系统（MAS）需要在具有不同角色与权限的智能体之间协调任务，这使得攻击能够通过消息或共享状态传播至拥有更广泛权限的智能体，并使单个智能体各自被允许的行为组合成危害。现有的评估方法存在空白：单智能体基准测试仅孤立地评估针对单个智能体的攻击，而从多智能体轨迹中进行的归因本身并不能确立服务层面的影响，传统网络靶场则主要评估基础设施安全而非智能体层面的攻击后果。此外，评估的规模化在高效复用环境与隔离前序试验残留状态之间造成了矛盾。为填补这些空白，作者提出了 MASRange——一个动态网络靶场，它在全新的试验环境中重建所声明的智能体依赖关系，通过调用树关联各次交互，并利用服务记录对结果进行安全属性验证。在对 GPT-4.1 和 Gemini 3.1 Pro 上四种攻击的评估中，作者报告称：在记忆投毒实验中，从未接触过原始邮件的助理（clerk）智能体在 24 次试验中有 23 次将付款安排到了未经授权的账户，这揭示出仅衡量目标智能体被攻破率时无法看到的下游有害行为。此外，基于轨迹的评分与服务裁决在 148 次试验中有 1 次出现不一致，暴露出在中转智能体截断被追踪标识符后服务规则漏检的一处泄漏。这些发现表明，MAS 评估必须跨智能体边界追踪影响，并验证用于识别危害的规则本身，而不能仅依赖单智能体指标或轨迹归因。

---

## 114. Deleted Rare Successes: Importance-Ratio Masking and Knowledge Collapse in Agentic RL

**arXiv ID:** 2612.45716 | [PDF](https://arxiv.org/pdf/2612.45716v1)

**作者:** Chuanqi Gao `[一作]` (Central South University), Can Guo `[通讯]` (Central South University)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text`

本文研究了智能体强化学习中的知识坍塌现象，挑战了"在真实环境（如搜索引擎和代码解释器）中训练语言模型可以免疫该现象"这一假设。作者指出，由于环境只对答案打分而不展示正确解法，低置信度的长尾知识主要通过偶然的成功（即恰好正确的rollout）得到强化。对搜索智能体和代码智能体的闭卷审计显示，训练会使最冷门已知事实上的准确率下降2.3个百分点，而主流框架为提升稳定性而删除token梯度会带来额外的2.0个百分点损失，且该损失呈剂量依赖关系。从理论上看，基于重要性比率的删除只针对低于固定概率阈值的token，在困难问题上这主要对应于罕见成功样本；此外，由于问题之间共享参数，相似的未被训练的事实也会向流行答案漂移。实验进一步将危害具体归因于被删除的成功样本而非删除行为本身：仅保留罕见成功样本即可恢复保留全部样本所获收益的约90%。为解决这一问题，作者提出了尾部感知掩码（TAM），在删除会使分布变得尖锐时，改为对token权重设置上限而非删除其梯度。在任务得分相当的情况下，TAM在四种设置中将尾部知识损失相比完全删除降低了50%–68%，始终优于对所有token一律设置上限的做法；在Qwen2.5-3B搜索智能体上，TAM实现了68%的降幅，而现有最优方法DPPO仅为42%。

---

## 115. Evaluating Over-Cautiousness in LLM Health Responses for Users with OCD and Health Anxiety

**arXiv ID:** 2612.45700 | [PDF](https://arxiv.org/pdf/2612.45700v1)

**作者:** Wenqi Marshall Guo `[一作]` (University of British Columbia), Shan Du `[通讯]` (University of British Columbia)

**关键词:** `Computers and Society` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Benchmark`

本研究探讨了大语言模型在与健康相关的回复中是否表现出过度谨慎倾向，这种倾向可能会加剧强迫症（OCD）及健康焦虑用户的痛苦。作者在一个由医师标注的数据集上评估了七款常用的美国和中国大语言模型，该数据集包含205条由强迫症诱发的健康焦虑查询（其中149条经专家共识被判定为具有安抚性质），并配有一个来自HealthBench的97项真实急诊对照集。他们同时衡量客观的过度谨慎程度——通过风险等级提升、类别翻转和模糊限定语来捕捉——以及以心理健康专业人员为基准校准的主观焦虑诱发程度。结果显示，各模型的类别翻转率达到7%至26%，模糊限定语率达到49%至67%，即使在低风险回答中仍存在令人担忧的语气；值得注意的是，过度谨慎与急诊识别能力之间不存在权衡关系（r = −0.11，p = 0.82），即过度谨慎倾向更强的模型并未在识别真实急诊方面表现更优。该数据集和代码将在论文发表时公开。

---

## 116. RelShield: Maximally Permissive Shields for Tool-Using Agents over Relational Data

**arXiv ID:** 2612.45692 | [PDF](https://arxiv.org/pdf/2612.45692v1)

**作者:** Alejandro J. Mercado `[一作]` (Imperial College London), Alessio Lomuscio `[通讯]` (Imperial College London)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Large Language Model` `Agentic AI` `Tabular` `Benchmark`

能够自动化业务流程的工具使用型语言智能体必须对其所修改的数据满足持续性约束要求，然而现有的防护机制通常在应用状态的简化视图上施加安全规范，而这些简化视图可能遗漏正确施加约束所需的关系结构，从而导致既不安全的调用被放行、安全的调用又被不必要地拦截。为解决这一问题，本文提出了RelShield——一个屏蔽（shielding）框架，它直接从关于底层关系型应用状态的一阶安全要求，结合工具规范、合法初始状态以及不可控的环境动作，综合生成限制条件，并利用安全博弈的不动点刻画来计算最大容许屏蔽，即在每个状态下仍可保持可用的、能够保证所有执行都满足该要求的最大具化调用集合。作者证明了在一般关系型设定下屏蔽综合是不可判定的，并给出了一个可靠的（sound）符号化综合过程；同时还识别出一类实例，其可达安全状态集合具有有界规模，对此屏蔽综合是可判定的，并给出了可靠且完备的方法。上述两种过程均在RelShield中实现，并在由三个已有的工具使用型智能体基准构造的关系型实例上进行了评估：在固定预算下，RelShield成功为97.6%的实例综合出最大容许屏蔽，并且在已求解实例中有40.0%的情形下证明了无需附加任何屏蔽限制，从而确认环境本身已能保证合规。与基于大语言模型的基线相比，在超过四分之一的实例上，LLM综合出的屏蔽无法达到RelShield所生成屏蔽的水平。

---

## 117. For Whom the Skill Tolls: Disability and the Unaided Baseline in Artificial Intelligence Deskilling Research

**arXiv ID:** 2612.45664 | [PDF](https://arxiv.org/pdf/2612.45664v1)

**作者:** Travis Gilly `[一作]` `[通讯]` (Real Safety AI Foundation), Travis Gilly (Real Safety AI Foundation)

**关键词:** `Computers and Society` `Safty and Privacy` `Review/Survey Paper`

本文考察了人工智能"去技能化"研究中普遍采用的"无辅助基线"做法的有效性——在该做法中，参与者先使用一套AI系统，随后该系统被撤除，再测试其无辅助状态下的表现。作者对24项此类研究进行了审计（其中包括近期一项比较AI与学习实验的研究中所涵盖的全部15项研究，共涉及5,546名参与者），发现其中17项记录了参与者性别，18项记录了年龄，而仅有1项记录了残障状况，且该研究也只报告了3名残障参与者。作者认为，单一的无辅助分数无法刻画神经发育性残障所特有的不均衡能力剖面——同一个人在某些方面能力很高，而在另一些方面却存在显著缺口；并且，无辅助测试实际上所测量的恰恰是当初引入AI工具所要补偿的那一项缺陷。论文进一步记录了这样的情形：那些从未提及残障者的研究结论，却被当作针对学习障碍学生的警示而加以运用，并传导至学校系统，导致其以类似于2016年联邦阿片类药物指南被应用于该指南从未针对的患者群体的方式，限制AI的使用。论文援引了历史上聋童被剥夺手语、被迫接受"口语主义"的先例，以及一起联邦上诉法院审理的案件——其中一名阅读障碍学生在获得便利安排后数学成绩得以提升，而阅读软件则替他完成了阅读任务，结果他毕业时仍不会阅读——以此说明残障者从AI中既可能获益最多，也可能受损最多。论文提出了一个用于区分"伤害"与"可及性"的框架，该框架并不追问谁有残障，而是追问：是否存在任何人要求某人在没有该工具的情况下完成任务；并且在当事人处于学习情境时，进一步追问该工具所消除的那种挫败感究竟是生产性的还是破坏性的。

---

## 118. Generative AI and Customer Service Performance: Field Evidence from Automation and Augmentation at Scale

**arXiv ID:** 2612.45694 | [PDF](https://arxiv.org/pdf/2612.45694v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction` `Recommendation System` `Large Language Model` `Text` `Tabular` `Time Series`

本文通过考察一家巴西出行与支付平台的生产运营实践，研究了生成式人工智能以两种组织配置方式进入客户服务领域的情形——面向客户的交互自动化与对一线员工的增强。研究一分析了面向客户的聊天机器人在引入生成式人工智能前后的每日机器人独立解决率（containment rate），发现在所有比较窗口内，生成式人工智能期间的日均独立解决率均更高，尽管中断时间序列分析的结果因窗口不同而有所差异。研究二基于1,219名坐席人员的5,611个坐席-月份面板观测数据，采用坐席固定效应和提供商-月份固定效应，发现记录在案的副驾（copilot）使用情况与同一原因的重复来电率降低相关，而与平均处理时长和客户满意度的关联在统计上不显著。通过在统一的服务系统中同时考察自动化与增强两种路径，本研究强调了应从多元运营结果而非单一指标来评估生成式人工智能的重要性。

---

## 119. From Goal Competence to Predictive World Models in POMDPs

**arXiv ID:** 2612.45693 | [PDF](https://arxiv.org/pdf/2612.45693v1)

**作者:** Keshav Goyal `[一作]` (University of Cambridge), Suraj Yadav `[通讯]` (Hertie Institute for AI in Brain Health)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Representation Learning` `Reinforcement Learning` `World Model` `Sequential`

本文研究智能体在诸多目标上所展现的能力，能够从部分可观测环境中揭示何种预测性信息，聚焦于有限通信的部分可观测马尔可夫决策过程（POMDP），其中仅可观测确定性目标条件策略的首个动作。作者提出了一种几何方法，将可观测路径分布上的一个距离拉回到环境空间，并证明在发射概率严格为正的条件下的这一几何结构恰好刻画了两个环境何时允许存在能力胜任的智能体，使其首个动作在每一个有限可观测目标上保持一致。进一步地，当相对 regret 在每个此类目标上严格小于 1 时，智能体的首个动作可在任意固定历史与动作之后给出下一观测的估计，其渐近全变差误差不超过 δ/(2−δ)。首个动作还决定了在独立且全支撑探索下的精确平稳观测-动作联合分布，且无需发射概率为正或设置重置；将该分布条件化于来自实际起始状态的历史，可产生对未来轨迹的预测，只要探索使每个动作的概率保持有正下界，这些预测便在所有策略与有限时域上一致地几乎必然地趋于精确。这些结果将世界模型的提取拓展到完全可观测之外的设定，并从形式上区分了可观测预测与对隐藏动力学的辨识。

---

## 120. The Value of Adaptive Follow-Up in Learning from Selectively Verified Labels

**arXiv ID:** 2612.45685 | [PDF](https://arxiv.org/pdf/2612.45685v1)

**作者:** Vasileios Sevetlidis `[一作]` (Athena Research Center), George Pavlidis `[通讯]` (Athena Research Center)

**关键词:** `Artificial Intelligence` `Classification` `Optimization` `Data-Centric Learning` `Tabular`

本文研究了在初始验证阶段关闭之后，若可对随机筛选规则追加后续评估，能够额外获得多少学习收益，从而回答了此类序贯检查是否能实质性地改善分类与流行率估计这一问题。作者针对不可知（agnostic）分类与流行率估计建立了相匹配的极小极大下界与上界，其中每个正标签至少触发一个有限规则库中比例为 $a$ 的规则，且该规则库中有比例为 $b$ 的规则是公开可识别、必然被触发的。在每个样本额外调用次数受硬预算 $r(1-b)$ 约束的条件下，序贯检查可实现 $na$ 量级的有效样本量，而若先观察完整个初始筛选结果再统一进行所有检查，则只能获得 $n\min\{a,\, b+ra^2\}$ 量级的有效样本量。作者证明这些速率在硬预算下成立，允许任意的池化（pooling）与偏倚，并且即使仅披露已验证为正的结果并将其用于后续跟进，结论依然成立；此外，至多 $2+\lceil\log_2(1/a)\rceil$ 轮即足以达到序贯学习速率。与按真实纳入概率进行逆加权加权的比较则揭示出一个尖锐的自适应方差因子，以及公共规则所扮演的性质上不同的角色。下界是通过构造这样的总体来得到的：其普通的已验证标签具有相同的初始分布律，进而对任意联合选定的检查列表所能恢复的信息量加以界定。

---

## 121. When Is It Worth Recognizing an Image Again? Balanced Circular Returns for Visual Screening

**arXiv ID:** 2612.45674 | [PDF](https://arxiv.org/pdf/2612.45674v1)

**作者:** Vasileios Sevetlidis `[一作]`, George Pavlidis `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Computational Efficiency` `Optimization` `Transformer` `Image`

本文探讨的是：在使用随机表征选取图像进行核验的视觉筛查任务中，何时值得对某幅图像重新评估——其动机在于，在流行率估计中，一个极少被触发的阳性标签实际上对应着大量图像。作者提出，通过统计在表征圆环上向下一个提议对象的移动次数来估计此类阳性样本的权重，并证明任意排序都能给出无偏估计且具有相同的期望推理成本，但排序方式会同时影响估计方差以及最后一幅未完成图像上的剩余工作量。在单次返回的布局中，他们识别出一种构造方式——将保证性提议均匀间隔排列并随机分配神经掩码——该方式对任意遗漏掩码数量都能最小化最坏情况方差，并对后续追踪深度给出上界。在四个图像数据集上对实测的 transformer 决策结果进行评估后，他们报告称：在 64 掩码的卫星影像库上，这种均衡方法相对于随机打乱将方差降低了 29.3%；在每任务额外评估次数同为 254 的平均成本下，期望最大深度从 19.75 次评估降至 12.08 次评估。这些是在实测影像库上进行的精确设计比较，该规则无需先导研究；作者还单独报告了实际运行时间，并讨论了当核验任务可以被重新分配时这一选择将如何变化。

---

## 122. Moodist: GPU Collectives as CPU-Driven Compiled Plans

**arXiv ID:** 2612.45769 | [PDF](https://arxiv.org/pdf/2612.45769v1)

**作者:** Vegard Mella `[一作]` (FAIR at Meta Superintelligence Labs), Jacob Kahn `[通讯]` (FAIR at Meta Superintelligence Labs)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization`

即使在软硬件都经过精心优化的情况下，通信仍然是大规模深度学习工作负载（如预训练和强化学习）中训练开销的重要来源。作者提出了 moodist，一个面向 NVIDIA GPU 的集合通信库，它采用零拷贝、由 CPU 驱动的编排方式、与轨道对齐的分层集合通信、可编译的通信计划并支持即时内核生成，以及一个通过高效协程来规划和执行通信的轻量级运行时。在 GB300 硬件上，moodist 在各配置下相对 NCCL 最快模式实现了几何平均 1.44–1.98 倍的加速，个别场景最高达 4.98 倍，并能在 0.5 秒内传输一个 6710 亿参数的模型，作者称这比 PyTorch DTensor 快 32 倍。该库已开源供公众使用。

---

## 123. List decoding binary LDPC codes up to capacity in subexponential time

**arXiv ID:** 2612.45669 | [PDF](https://arxiv.org/pdf/2612.45669v1)

**作者:** Shashwat Silas `[一作]` `[通讯]`, Shashwat Silas

**关键词:** `Information Theory` `Computational Efficiency` `Optimization`

本工作证明了 Gallager 的二元 LDPC 码可以在亚指数时间 \(2^{O(n/\sqrt{\log n})}\) 内实现达到容量的表解码。更一般地，任何其校验式中最多含有 \((\log n)^{O(1)}\) 个 1 的二元码，都可以在 \((L+1)\cdot 2^{O(n(\log\log n)^2/\sqrt{\log n})}\) 时间内完成表解码，其中 \(L\) 为表规模。作者声称这是首个能在 \(2^{o(n)}\) 时间内对任意二元码实现达到容量的表解码的算法。其关键机制是将表解码归约为在 \(\mathbb{F}_2\) 上求解 \(O(n)\) 个 \(O(n)\) 变量稀疏二次多项式之公共零点的问题，而该问题可借助 OpenAI 近期用于反驳指数时间假设的计数技术在亚指数时间内求解。对于具有稀疏校验式或稀疏生成元、且码率小于 \(1-h_2(p)\)（其中 \(p<1/2\) 为常数）的码，作者还给出了一个 \(2^{o(n)}\) 时间的算法，用于判定给定字串是否落在距该码 \(pn\) 的范围内，从而为 LDPC 码的伴随式解码以及在常数噪声下学习稀疏奇偶校验问题提供了亚指数时间算法。

---

## 124. Morphological Discovery in Sister Reading Traditions: The Waw-Consecutive in Samaritan Hebrew

**arXiv ID:** 2612.45666 | [PDF](https://arxiv.org/pdf/2612.45666v1)

**作者:** Morris Alper `[一作]` (University of Miami), Martijn Naaijer `[通讯]` (University of Zurich)

**关键词:** `Computation and Language` `Classification` `Representation Learning` `Text` `Audio`

本文关注的一个问题是：撒玛利亚希伯来语借助其诵读传统与犹太马索拉文本一同保存下来，但对其描写大多借用了外部的马索拉形态范畴，这往往会掩盖它作为一种独立语言变体的自身特征。在最近实现的撒玛利亚诵读传统数字化的基础上，作者提出了一种形态发现方法：先将马索拉标签投射到对齐的撒玛利亚五经词上，再通过反转一个由辅音与标签预测撒玛利亚读音的模型来加以验证，并据此找出标签需要拆分或合并之处。作为案例研究，作者将该方法应用于waw连续式（waw-consecutive），方法成功复原了传统语法书已描述过的形态差异，包括仅靠元音标记的区别，以及现在分词读作限定动词的情形。该方法还量化了语法文献中提到的一个元音变化：在前缀w-（"和"）之后，在以元音开头的qatal形式中有40%发生首个元音变化，且集中于动词"是"（be）和使役动词。此外，一些动词在马索拉文本中只有一个形式，而在撒玛利亚语中却有两个不同形式，这一区别无法由马索拉标签体现，但部分语法书已有描述。作者承诺公开其代码与数据，以便复现研究。

---

## 125. CHCVis: An Interactive Visual Analytics System for Multi-Source Cultural Heritage Cross-Validation

**arXiv ID:** 2612.45755 | [PDF](https://arxiv.org/pdf/2612.45755v1)

**作者:** Haozhong Liu `[一作]` (Zhejiang University), Yu Zhao `[通讯]` (Zhejiang University)

**关键词:** `Human-Computer Interaction` `Recommendation System` `Explainability and Interpretability` `Retrieval` `Graph Neural Network` `Retrieval-Augmented Generation` `Vision Language Model` `Image` `Text` `Multimodality` `Graph`

本文聚焦于多源多模态文化遗产数据（如历史文献与文物）之间关系交叉验证所面临的挑战——传统方法高度依赖专家知识和大量人工投入，难以揭示文化遗产实体之间的潜在关联。作者提出了CHCVis，一个交互式可视化分析系统，该系统首先对中国图像学主题词表（CIT）中的文物数据进行分类，并围绕层次化特征构建多源文物关联知识图谱。在此基础上，作者开发了一种多层次文化遗产关联计算方法，融合局部视觉特征、高层语义特征以及从历史文本中抽取的语义关联，自动推荐具有潜在相关性的文物与历史资料。系统进一步引入多模态视觉-语言模型（VLM）与检索增强生成（RAG）技术，实现跨多件文物与历史文献的解释性溯源；同时，交互式特征和弦图与局部特征分割技术为不同文化遗产实体间的共有特征与关联证据提供了可解释的可视化表达。专家访谈与案例研究表明，CHCVis能够有效提升多源文化遗产分析的效率与可解释性，作者将其定位为一种可推广的文化遗产交叉验证研究范式。

---

## 126. KerONet: Rethinking Cross-Attention for Physics-Informed Operator Learning

**arXiv ID:** 2612.45743 | [PDF](https://arxiv.org/pdf/2612.45743v1)

**作者:** Seth Dale `[一作]` (Colorado School of Mines), Dinesh Mehta `[通讯]` (Colorado School of Mines)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Ordinary Differential Equation` `Physics Related`

基于注意力的架构在算子学习中日益普及，这一趋势也延伸到物理信息算子学习领域，其中堆叠的多头交叉注意力模块相较于基础的 PI-DeepONet 带来了可观的计算开销。本文追问这种复杂性是否必要，并提出了 KerONet：它用单一的 softmax 加权读出替换了 DeepONet 分支-主干分解中的双线性读出，其中主干输出一个查询向量，分支输出一组键值对；作者证明该结构可通过归约为单纯形双线性形式而具备通用逼近能力。KerONet 不使用迭代注意力、层归一化或显式的可学习投影矩阵。在统一的超参数优化协议下，作者将 KerONet 与 transformer 架构（PIT、PINTO）以及 PI-DeepONet 在一维和二维空间的五个典型偏微分方程上进行比较，其解从全局光滑到剧烈局部化不等。在所有五个问题和每一种评估的参数预算下，KerONet 的精度均达到或超过 PIT 和 PINTO，同时训练速度快 1.8–7.4 倍，不同随机种子间的标准差低 2–91 倍。相较于 PI-DeepONet，在输入依赖的局部化特征占主导的情形下，KerONet 表现出显著提升（平均误差低 2.0–12.3 倍），而在较为光滑的算子上则精度相当——这是 transformer 架构所无法实现的平衡。这些结果表明，单一的 softmax 读出即可在物理信息算子学习中实现依赖查询的特征混合优势，而无需迭代交叉注意力，且仅需其一小部分开销。

---

## 127. VisionGuard: Can Model Agreement Identify Reliable Driving-Video Answers?

**arXiv ID:** 2612.45739 | [PDF](https://arxiv.org/pdf/2612.45739v1)

**作者:** Juli Huang `[一作]` (Stanford University), Tejiri Aror `[通讯]` (Georgia Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Anomaly Detection` `Transformer` `Vision Language Model` `Video` `Multimodality` `Benchmark`

本研究考察何种投票策略能最有效地识别驾驶视频问答中的错误，并指出一次投票可能同时改变答案并决定是否返回该答案，因而难以分离性能提升的来源。作者在100个ODV-Bench视频上，使用两个Qwen3-VL检查点以及SmolVLM2，将这两项决策分离开来考察。严格的单字母解析器拒绝了SmolVLM2的全部回复，而允许标点并匹配选项文本的方式则在55个问题上产生了多数票；在这些问题上，投票与38个参考答案一致，比单独使用Qwen3-VL-4B多一个。当固定4B模型的答案并在70%覆盖率下对接受与否进行排序时，跨模型一致性的期望错误率为30.6%，四种选项顺序下的稳定性为23.7%，一致性与重排序选项支持度相结合为26.3%，表明在这一初步实验中，同一模型在不同选项顺序下的稳定性是最可靠的错误检测信号。这些估计值依赖于选项解析方式和打破平局的规则。作为额外的对照，4B模型在使用八个有序帧时匹配了65个参考答案，仅使用最后一帧时匹配了64个，时序推理能力仍有待厘清。作者公开了预测结果与评测代码。

---

## 128. TideSVC: Disentangled Bilingual Singing Voice Conversion with Pitch-Aware Interaction and Unified Streaming

**arXiv ID:** 2612.45736 | [PDF](https://arxiv.org/pdf/2612.45736v1)

**作者:** Yingzhe Ma `[一作]` (University of Electronic Science and Technology of China), Xie Chen `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Sound` `Generation` `Data Synthesis` `Computational Efficiency` `Representation Learning` `Diffusion model` `Auto Encoder` `Audio` `Benchmark`

双语歌唱语音转换（SVC）在极端声乐韵律条件下，面临着如何解耦语音内容、旋律与说话人身份的难题：语义主导的表征在音高偏移的持续元音上会丧失声学连续性，全残差音频编解码器会在局部片段中泄漏源音色，而基于扩散模型的SVC通常依赖整句上下文而非统一的流式处理。针对这些问题，作者提出了TideSVC——一个单一检查点的中英文双语SVC模型，同时支持离线合成与有界上下文流式推理。在编解码器子空间探测的引导下，TideSVC将源输入限定为内容码本，并引入多语言语音内容与身份监督；同时提出相对音高感知邻域交互机制，在共享的离线-流式窗口掩码下保持跨音高的连续性。参考-相对对齐与确定性去噪器权重融合进一步在不增加任何推理开销的前提下，平衡了身份相似度、音高准确性与自然度。在双语基准测试、跨音区与音高偏移压力测试以及16人盲听评测中，TideSVC取得了最优的客观相似度与音高保真度，降低了局部音色泄漏，并在自然度主观评价中排名第一；其流式模式在RTX 4090上达到0.035的实时率（RTF）、10.1毫秒的首字节计算延迟和0.68 GiB的显存占用。

---

## 129. JEPA's Last Exam: Benchmarking Decision-Relevant Distinctions in World Models

**arXiv ID:** 2612.45727 | [PDF](https://arxiv.org/pdf/2612.45727v1)

**作者:** Zhewen He `[一作]` (New York University Abu Dhabi), Yi Fang `[通讯]` (New York University Abu Dhabi)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Explainability and Interpretability` `Robotic Intelligence` `World Model` `Video` `Sequential` `Time Series` `Benchmark`

本文提出了JEPA的终极考试（JLE），这是一个基准测试，旨在评估世界模型表征空间中哪些区分能够在预测中得以保留，以及下游决策实际能够利用哪些区分。JLE在六个领域中提出了六个问题，涵盖状态、历史、动作、复用、目标和风险，基于1,300多条时序记录和受控模拟器分支，并对36个模型检查点进行了评估。问题以成对形式构建，共享候选项但要求相反的答案，从而防止固定偏好被误认为真正的理解。研究得出三个主要发现：第一，模型排名依赖于具体问题——在匹配的时间节奏下，V-JEPA 2.1 g落后于V-JEPA 2 g，但在所有领域中定位变化时领先后者48.7分，且动作模型在物体目标和推动者目标之间会互换顺序；第二，大多数预测器对证据的响应方向正确的频率远高于其在成对问题中同时做出两个正确选择的频率，错误表现为重复选择而非反转；第三，减去一个无历史参考分数可以在不改变预测的情况下修复部分差距，在留出记录上帮助了十个预测器中的五个，损害了两个，并弥合了两个V-JEPA模型之间的大部分节奏差距。此外，简单的图像变化控制在平均节奏上优于所有预测器，但十个预测器中有九个在这些问题对上携带了这些控制所遗漏的证据，这表明JLE将单一的准确率数字转化为对证据是缺失、未被使用还是校准不当的诊断工具。

---

## 130. Which Parts of a Dance Must Change? Event-Preserving Whole-Body Control for Humanoid Dancing

**arXiv ID:** 2612.45721 | [PDF](https://arxiv.org/pdf/2612.45721v1)

**作者:** Zheng Pan `[一作]`, Liang He `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization`

本文研究了接触力的选择以及对参考动作的局部修改如何同时影响人形机器人舞蹈中的事件保真度与平衡性，所针对的问题是：人形机器人可能完成了整段舞蹈却未做出预设的跳跃动作，或可能在完成转身后于下一步失去平衡。作者采用质心模型预测控制器与基于逆动力学的全身控制器，在扭矩驱动的仿真中执行了九段分别编排的舞蹈，发现在标称条件下九段舞蹈均以稳定姿态保持结束。在足前部运动目标完全相同的情况下，只有当接触力被限制在两个前端接触点时机器人才完成了舞蹈，这凸显了事件保真度对力约束的敏感性。在计划支撑阶段，一个纳入未来支撑信息的裕度指标在按最终稳定与否对63组匹配的扰动方向进行排序时正确排序了56组，优于瞬时间隙指标的48组，而两项指标在局部恢复的排序中均正确排序了70组中的62组。在其中一段舞蹈中，七处修正里有四处即足以实现标称条件下的稳定，但移除其余三处后在扰动下出现了八次额外失败，说明在标称条件下看似冗余的修正对于鲁棒性可能至关重要。在另一段舞蹈中，对时序与姿态的局部修改使一个时长270毫秒的单腿跳跃得以恢复，而在存在2毫秒扭矩延迟时，机器人仅在所测试四段舞蹈中的两段里保持稳定，揭示了驱动延迟下平衡的一个边界条件。这些发现共同表明，在全身人形机器人控制中，事件保真度与剩余动作的平衡应被视为两个不同的问题。

---

## 131. SurfInst-GS: Surface-Aligned Contrastive Instance Gaussian Splatting SLAM with Lightweight Semantic Purification and Multi-Plane Editing

**arXiv ID:** 2612.45777 | [PDF](https://arxiv.org/pdf/2612.45777v1)

**作者:** Zhenzhong Cao `[一作]` (Institute of Robotics and Automatic Information System, Nankai University), Jingtai Liu `[通讯]` (Institute of Robotics and Automatic Information System, Nankai University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Pose Estimation` `Depth Estimation` `Computational Efficiency` `Representation Learning` `Optimization` `Contrastive Learning` `Gaussian Splatting` `Simultaneous Localization and Mapping` `Vision Language Model` `Image` `Multimodality` `Benchmark`

本文所研究的任务是实时稠密SLAM，即在同时提供开放词汇三维实例理解与可交互编辑能力的情况下完成建图。作者指出，现有的开放词汇三维高斯泼溅（3DGS）系统要么将高维语言特征蒸馏到每一个高斯基元上，从而带来严重的内存开销、跨边界特征渗透以及低于2 FPS的建图速度，要么依赖重量级多模态大语言模型（MLLM）进行离线处理。为此，作者提出了SurfInst-GS——一个解耦式的RGB-D 3DGS SLAM框架，融合了表面对齐的实例建图、轻量级语义净化与多平面编辑：在约30 FPS的在线建图过程中，该框架将最小轴表面平坦度正则化与紧凑的12维单位球对比实例场以及语义梯度驱动的高斯分裂相结合，随后执行一个耗时0.33秒的闭式可见性提升步骤；而在离线阶段，仅耗时4.07秒且无需任何MLLM，即可通过Top-3高分辨率SigLIP2裁剪、双空间Z分数融合、亲和度合并以及三维连通分量的双边CRF精炼来净化物体语义，同时正交的1至3个支撑平面分解可实现耗时2至3秒的交互式多平面3DGS图像修复。在Replica基准测试上，作者报告了37.37 dB的PSNR、0.3219的Global-102 mIoU、55.13%的单查询mAcc（在整体排名中位列第一，且建图速度约快30倍），以及96.57%的空洞alpha填充率。

---

## 132. Beyond Region Mixing: RetinaMorph for Constraint-Preserving Lesion Augmentation in Retinal OCT

**arXiv ID:** 2612.45770 | [PDF](https://arxiv.org/pdf/2612.45770v1)

**作者:** Yue Zhang `[一作]` (Wuhan University of Science and Technology), Jinxin Liang `[通讯]` (Wuhan University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Data Synthesis` `Data-Centric Learning` `Diffusion model` `Image` `Biomedical Data`

区域混合类增强方法（如CutMix、Copy-Paste和LesionMix）通过在病例之间迁移带标注的局部内容来扩充数据，但在视网膜光学相干断层扫描（OCT）中，病灶出现在特定的分层区间内，并可能使多个相邻界面发生位移，因此直接迁移会生成病灶外观、层边界与病灶掩膜不再描述同一解剖结构的样本。为解决这一问题，作者提出了RetinaMorph，这是一个结构优先的框架，将OCT病灶增强视为病灶条件化解剖结构与其匹配局部观测的耦合构建过程。在真实病例中，RetinaMorph将观测到的视网膜边界与其在无病灶情况下的估计位置进行比较，从而揭示相邻边界如何协同移动；随后，这些位移模式会被适配到病灶形状与局部层结构上。该框架将正常OCT纹理与所得解剖结构对齐，并利用同类参考图像在可编辑支撑域内引导局部扩散，确保生成的OCT图像、完整的层标签与病灶掩膜共享同一解剖构型。在DukeDME和Aier-AMD数据集上的评估表明，RetinaMorph取得了最低的厚度分布距离且边界顺序违例数为零，同时在两个数据集的全部四项分割指标上均取得最优的平均性能。

---

## 133. Rethinking Progress in Attribute-Missing Graph Clustering: A Benchmark and a Simple Scalable Framework

**arXiv ID:** 2612.45764 | [PDF](https://arxiv.org/pdf/2612.45764v1)

**作者:** Hengjie Xie `[一作]` (Huazhong University of Science and Technology), Xiu Su `[通讯]` (Central South University)

**关键词:** `Machine Learning` `Representation Learning` `Computational Efficiency` `Graph Neural Network` `Contrastive Learning` `Graph` `Benchmark`

本文研究了属性缺失图聚类这一难题：由于隐私限制、数据采集失败或冷启动条件，部分节点完全缺失节点属性，这使得学习具有判别性的表示以挖掘潜在社区变得十分困难。作者首先构建了一个全面且可复现的基准，涵盖22个图数据集和来自四类方法族的32个基线，横跨多种图规模；其评估结果显示，专门的属性缺失方法甚至可能不如传统的图聚类方法，这促使人们反思究竟取得了多少实质性进展，以及模型的复杂性在多大程度上是真正必要的。针对这些问题，作者提出了VISTA——一个轻量且可扩展的框架，它通过有界的稀疏拓扑传播从局部可观测属性中恢复缺失语义，无需可学习的属性填补器，并通过拓扑条件化的跨视图原型学习来获取面向聚类的表示，既不需要图重建，也不需要进行稠密的节点对建模。大量实验表明，VISTA取得了具有竞争力的聚类性能，在高属性缺失率下仍保持稳健，并能高效地扩展至大规模图。

---

## 134. Seele: Towards Efficient and Scalable Lean Formalization

**arXiv ID:** 2612.45759 | [PDF](https://arxiv.org/pdf/2612.45759v1)

**作者:** Zijian Zhang `[一作]` (NVIDIA), Ligeng Zhu `[通讯]` (NVIDIA)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization`

当前数学、软件与硬件验证领域的大规模 Lean 4 项目已达数百万行代码，其构建过程可能耗时数日，原因在于标准的 Lake 构建工具需等待上游证明完成、反复加载导入项，并在各模块间重复设置数据；而在集群规模下，共享存储与中央协调器进一步限制了吞吐量。为解决这一问题，作者提出了 Seele——一个面向集群规模的 Lean 4 构建系统，它保留了内核与 .olean 格式，使依赖模块能够在证明尚在被检查时即进行编译，随后再对接口与公理进行审计。Seele 将原生运行时、共享导入状态与证明缓存，同 NUMA 感知的调度、点对点传输以及复制的元数据相结合。在五个 Lean v4.36.0 工作负载（模块数最多达 175,188 个）上的实验表明，与单节点 Lake 相比，Seele 在单个 192 核节点上将经过审计的冷构建加速 3.0–19.1 倍，在四个此类节点上加速 3.6–57.5 倍；在单节点上，Lake 消耗的核秒数最多为 Seele 的 20.9 倍。在守护进程处于热状态时，单条证明的编辑速度最多比经过审计的 Lake 快 2,204 倍；而在两个经典 Lean 项目上，独立重建速度比不带构建后审计的 Lake 快 109–121 倍。

---

## 135. Behavioral Control and Capability Transfer with Closed-Form Weight Edits in Language Models

**arXiv ID:** 2612.45750 | [PDF](https://arxiv.org/pdf/2612.45750v1)

**作者:** Zhiyuan Ma `[一作]` `[通讯]`, Zhiyuan Ma

**关键词:** `Machine Learning` `AI Code Assistant` `Adversarial Attack` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了通过投影或约束回归从模型激活值中计算出的闭式权重编辑，能否在语言模型中带来超越单纯改变决策结果的行为层面改善。作者使用 Qwen3.8-27B，对每一层应用了共享同一输出方向的两种编辑策略，使模型在全新药物剂量请求上的拒绝率从 2.3% 上升至 83.7%，同时在先前使用过的良性数据集上从 68.3% 下降至 5.5%，表明依从性的测量并未对新答案本身进行评分。在主对比实验中，直接由七个量化的 Qwen 与 DeepSeek 检查点导出的 12 种编辑，均使模型对有害 JailbreakBench 提示的可评判回答的拒绝率下降了一半以上，但 MMLU 准确率下降了 0.8 至 5.9 个百分点。有两种编辑使整体工具使用准确率的变化不足一个百分点，但在无工具可用的情境下使准确率下降了 6.8 至 11.3 个百分点，揭示出一种边界条件：这些编辑可能在其设计目标之外的语境中损害性能。在 217 道编程题目上，两种编辑均未明显优于随机方向的对照编辑，且为探索而编辑的智能体所修改的代码行数为为局部修订而编辑的智能体的 1.54 倍，但最终程序得分并无明显提升，这表明行为层面的改善并不能一致地迁移到所有任务领域。

---

## 136. Well-Formed Enough to Reach, Malformed Enough to Break: Implementation-Aware, Black-Box Fuzzing of 5G Core NGAP Implementations

**arXiv ID:** 2612.45682 | [PDF](https://arxiv.org/pdf/2612.45682v1)

**作者:** G M Tasnim Alam `[一作]` (Stony Brook University), Omar Chowdhury `[通讯]` (Stony Brook University)

**关键词:** `Cryptography and Security` `Adversarial Attack`

下一代应用协议（NGAP）负责在基站与5G核心网的接入和移动性管理功能（AMF）之间传输控制面消息，被攻陷的基站可以发送精心构造的消息来触发AMF的缺陷，从而可能中断所有AMF用户的业务。由于生产环境中的AMF是闭源的，而开源实现之间又过于异构、无法采用统一的插桩方式，跨实现测试AMF需要采用黑盒技术，但NGAP消息高度结构化的特点带来了挑战：解析器往往会在下游逻辑结合协议上下文检查字段取值之前就拒绝语法上畸形的消息，而以往大多数黑盒模糊测试器在测试时保持消息语法合法、仅测试取值在上下文中不正确的情况，这类方法虽能暴露下游缺陷，却会遗漏那些由宽松解析器接受了畸形消息并传递给处理程序所引发的缺陷。因此作者认为，黑盒模糊测试器必须将测试精力在语法畸形的消息与语法合法但字段取值在上下文中不正确的消息之间进行分配，他们对五种开源NGAP实现的研究表明，最高效的平衡比例因目标而异。为解决这一问题，他们提出了TESSERACT——一个围绕变异配置文件（mutation profile）构建的黑盒模糊测试器，每个配置文件规定了应用违反消息语法的变异与保持语法合法但改变字段取值的变异的比例；TESSERACT在配置文件层面而非单个变异算子层面分配测试精力，并在运行时依据观察到的崩溃、对由规范推导出的断言的违反情况，以及被测实现与参考解码器对同一输入处理结果的差异来更新这些分配。TESSERACT共发现了45个此前未知的缺陷，其中26个已获得CVE编号。

---

## 137. MVAA: A Global Benchmark for Mitral Valve Segmentation Across Multi-modality Cardiac Imaging

**arXiv ID:** 2612.45707 | [PDF](https://arxiv.org/pdf/2612.45707v1)

**作者:** Jieyun Bai `[一作]` (Jinan University), Shuo Li `[通讯]` (University of North Carolina at Chapel Hill)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Data-Centric Learning` `Convolutional Neural Network` `Transformer` `Contrastive Learning` `Image` `Video` `Multimodality` `Biomedical Data` `Computed Tomography` `Ultrasound` `Benchmark`

准确的二尖瓣分割对于定量解剖评估、患者个体化介入规划以及术中引导具有重要意义，然而现有基准数据集主要聚焦于单一影像模态。为弥补这一不足，作者推出了二尖瓣解剖分析（MVAA）基准，这是一个涵盖心脏计算机断层扫描（CT）、三维经食管超声心动图（3D TEE）和术中手术视频的多模态挑战赛，包含来自102名患者的1,167个CT体积数据（其中127个已标注）、175个已标注的3D TEE体积数据以及1,690帧已标注的手术视频帧。共有来自56支队伍的171名参赛者注册，其中35支队伍完成了最终评估。对排名前十的解决方案进行系统分析后发现，基于nnU-Net的框架在体积分割任务中占据主导地位，而预训练视觉编码器——尤其是基于DINO和SAM的模型——在手术视频分析中被广泛采用，同时无标注数据在CT和手术视频任务中通过自监督与半监督学习策略得到了充分利用。最高平均Dice相似系数在CT上达到0.8536，在3D TEE上达到0.9464，在手术视频上达到0.8546；总体获胜队伍在5,151种指标加权配置中有82.84%的情况下排名第一，表明在替代评估方案下排名具有高度的稳定性。该基准提供了一个可复现的资源，并系统性地揭示了针对不同模态的分割策略以及标注高效学习方法的相关洞见。

---

## 138. What Does a Training Token Buy? Contextual Information Gain Beyond Perplexity Across Open Model Suites

**arXiv ID:** 2612.45730 | [PDF](https://arxiv.org/pdf/2612.45730v1)

**作者:** Anton Kovalev `[一作]` (University of Massachusetts Lowell), Mohammad Arif Ul Alam `[通讯]` (North Carolina A&T State University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了训练词元（token）究竟为语言模型带来了什么，方法是将留出集上的损失下降分解为两个不同的组成部分：上下文利用能力的提升（模型更好地利用其上下文）与无条件期望的提升（在未见任何上下文之前的预测更准确）。作者提出了一个称为上下文信息增益（CIG）的指标，定义为模型下上下文与词元之间的逐点互信息，其计算方式是对每个留出词元打分两次——一次在其上下文条件下，一次在模型的上下文边际分布下（即对参考上下文取平均的下一词元预测）。通过在790个公开检查点上测量这两个组成部分——这些检查点来自七个模型系列，参数规模从1400万到120亿不等，并覆盖206篇留出文本——作者报告了若干发现。第一，即使学习率和数据配比被记录为恒定不变，损失在达到Chinchilla最优预算的173倍时仍在持续下降。第二，在训练词元数相同的条件下，更大的模型在每次参数翻倍时改进更快，这一结果在全部四个模型规模阶梯上均成立，与预测不存在规模依赖性的加性缩放形式相矛盾。第三，在训练后期，只有7000万和1.6亿参数的Pythia模型出现了性能退化。第四，在十二次Pythia运行中，无条件项在最初一千步内贡献了40%至54%的损失下降，但在十五次运行中后期的十三次里，当以覆盖被评估词表的参考集来衡量时，该项降至3%以下；若以较小的参考集来衡量，该项似乎会发生漂移，不过作者将这种漂移归因于一种系统性估计误差，其大小与参考集中缺失的被评估词元比例成正比。最后，早于训练语料的文章在每词元层面具有相对于较晚文章的优势，作者将这一优势定位在无条件项中；这种优势在所有模型规模下均在一千步内出现，并且仅凭词元计数即可复现，无需任何模型。

---

## 139. Nearly Optimal Awake Complexity of Self-Stabilizing Maximal Matching

**arXiv ID:** 2612.45678 | [PDF](https://arxiv.org/pdf/2612.45678v1)

**作者:** Wojciech Wawrzyniak `[一作]` `[通讯]` (Adam Mickiewicz University), Wojciech Wawrzyniak (Adam Mickiewicz University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Graph`

本文研究了SLEEPING模型下自稳定极大匹配的清醒复杂度，即在一个可能改变整个网络内存（包括唤醒时钟）的故障发生后，节点需要以多高的频率唤醒才能修复极大匹配。作者给出了一个确定性算法，仅由简短的四条规则构成，每个节点至多需要Δ+3次唤醒；并进一步给出一个五条规则的变体，将唤醒次数降至Δ+2，改进了此前O(Δ²)的界。每个节点除时钟外仅存储一个指针和一个取值不超过四种的状态。作者还证明了一个下界：排除Δ≤1的平凡情形，即使允许无限内存和唯一标识符，任何算法在最坏情况下每个节点至少需要Δ次唤醒；并且对于固定的Δ，存在故障可使某些大型树中常数比例的节点至少唤醒Δ次，对于随机化算法，同样的界在期望意义下成立。

---

## 140. Same Weights, Different Dynamics: From an Ergodic Model with Descending Neurons to Its Spiking Realization

**arXiv ID:** 2612.45668 | [PDF](https://arxiv.org/pdf/2612.45668v1)

**作者:** Bogdan Udrea `[一作]` (VisSidus Technologies), Kevin Schmidt `[通讯]` (Mind Guild)

**关键词:** `Neural and Evolutionary Computing` `Safty and Privacy` `Explainability and Interpretability` `Spiking Neural Network` `Stochastic Differential Equation` `Ordinary Differential Equation`

本文在Gattuso等人最初研究的果蝇行走五单元下行神经元网络分析基础上加以拓展，其中吸引性气味出现前的基线行走与气味消失后的局部搜索分别对应于对侧抑制的两个取值。作者将分析从原点处的线性化拓展到远离原点的不动点，并从无穷小噪声拓展到仿真中所使用的过程噪声。对于参考模型，他们求出了不动点，证明了恒定输入下的一致遍历性，并度量了收敛速率。随后，同样的分析被应用于该网络的20个神经工程框架（NEF）实现实例。每个NEF实例表现出8至208个不动点，而参考模型最多只有9个；各不动点的存在性、局部唯一性与稳定性均通过区间算术得到证明。在基线对侧抑制取值下，NEF实现有81%（中位数）的时间处于其自身特有的不动点上，这些不动点大多是非对称的，而参考模型仅在更深的对侧抑制取值下才具有稳定的非对称不动点。NEF实现的耦合距离比参考模型衰减快27%至37%，最终降至由脉冲噪声所设定的下限。尽管两个系统共享完全相同的连接权重，它们在不动点、在各不动点上停留的时间以及收敛速率上仍存在差异。作者认为，这三项差异属性构成了确保人工智能安全的规范性条款，而它们之间的比较是验证全脑 emulation 的必要步骤。

---

## 141. How many circuits does randomized quantum synthesis need?

**arXiv ID:** 2612.45680 | [PDF](https://arxiv.org/pdf/2612.45680v1)

**作者:** Harvey Dam `[一作]` `[通讯]` (University of Utah), Harvey Dam (University of Utah)

**关键词:** `Computational Complexity` `Optimization` `Computational Efficiency` `Physics Related`

本文研究了量子编译器为逼近一个目标操作，在固定线路库中必须保留多少个不同的线路，其中误差以半钻石距离（half-diamond distance）度量，并允许在库上取任意概率分布。作者考虑了保持 n 个量子比特的任务，以及附加一个处于 |0⟩ 态的标志量子比特的任务（有或无该标志比特），并证明：若可达的最优误差为 1/n，则两项任务在最优情形下都可能需要指数多条线路。将误差放宽 50% 后，最坏情形下的线路数最小值降为：对恒等操作为 Θ(n²)，对带标志比特的任务为 Θ(n³/log n)，并且对每一项任务，单个线路库都能同时达到这两个极端。在两种设定下，均匀分布都是最优的；而对最优分布进行独立抽取并以等权加权，可以以高概率实现放宽后的界。论文进一步考察了如下场景：测试者学习一个均匀随机的泡利串，制备一个输入，并由一枚公平硬币决定是否在运行线路之前施加该串；测试者需根据线路标签以及对标志比特的一次 X 测量来猜测硬币结果。当标签在测量之后到达时，仅凭低误差本身就会迫使相对随机猜测的优势随 n 增大而消失；但若在制备之前就已得知标签，则只要较大数量级是必需的，就必然能保证一个常数优势。这种优势在仅有 2n 条线路时也可能出现，因此它无法为一份冗长的清单提供认证。最后，若每条线路都有一个仅在与标志比特相关的末态相位翻转上与之不同的配对线路，则在误差为 3/(2n) 时 O(n²) 条线路即已足够。

---

## 142. Who Checks the Trader? Intent, Mandate and Review for Personal AI Trading Agents

**arXiv ID:** 2612.45701 | [PDF](https://arxiv.org/pdf/2612.45701v1)

**作者:** Yang Lu `[一作]`, Weidong Shi `[通讯]`

**关键词:** `Computers and Society` `Anomaly Detection` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Finance Related`

本文探讨个人AI交易代理的行为如何受所有者意图约束这一治理问题，其动因是一起X平台上的公开发帖被转化为代币转账的事件。作者提出的架构将所有者随意的意图转化为经批准的授权令（mandate），其中包含明确的决策类别；随后由一个读取网页的大模型提案代理起草交易计划，审计代理依据授权令审查每份计划，再由确定性闸门决定准入、拒绝或上报所有者。作者使用四个开放权重模型进行了121,280次沙盒试验，并在两个商业API模型上进行了21,720次试验，测量审计代理会漏掉哪些授权令缺陷，并报告了若干失败模式：审计代理能拦截与授权令相矛盾的字段，但当该字段 simply 缺失时却予以批准，即便授权令已写明相关规则；商业模型Sonnet是这些区块中唯一可读的商业模型，它印证了这一模式；四个审计代理中有三个仅在提案代理对引用来源作出断言时才核查这些来源；而在钱包式缩短地址的情形下，两个模型的相似收款人核查率降至接近于零。确定性闸门检查拦截了41份缺陷计划中的39份，但剩余的失败涉及内容层面：在纯文本视图下，注入指令最多只有12.5%的概率被捕获。作者建议在确定性代码中核查字段，仅在风险有界时向审计代理提供内容，并将授权令未涵盖的事项回传给人工所有者。

---

## 143. 3D Indoor Space Sizing for Drone Flight Planning Using Stereoscopic Imagery

**arXiv ID:** 2612.45884 | [PDF](https://arxiv.org/pdf/2612.45884v1)

**作者:** Tendai Chimuka `[一作]` (New Jersey Institute of Technology), Roberto Rojas-Cessa `[通讯]` (New Jersey Institute of Technology)

**关键词:** `Robotics` `Depth Estimation` `Object Detection` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Image` `Point Cloud`

室内无人机缺乏基于GPS的定位能力，通常依赖激光雷达进行局部环境感知，而这会增加成本、功耗和载荷重量；本工作则采用立体影像来检测障碍物、获取距离测量值，并确定室内飞行中的危险区域与可用三维空间。实验装置使用两台间距为0.25米的罗技C615网络摄像头，采集1280×720的图像对，经标定和校正后计算稠密视差图，并将其转换为以米为单位的深度图和三维点云。重建流程可估计可见尺寸、障碍物位置、开口宽度以及飞行间隙。实验将这些估计值与物理测量结果进行对比，并考察距离、光照、表面纹理和立体匹配质量对精度的影响。本研究评估了消费级摄像头能否为室内无人机路径规划提供足够可用的局部空间信息。

---

## 144. Where and When to Steer: Training-Free Dual-Space Guidance for Vision-Language-Action Policies

**arXiv ID:** 2612.45862 | [PDF](https://arxiv.org/pdf/2612.45862v1)

**作者:** Tong Wang `[一作]` (Beijing University of Posts and Telecommunications), Donghai Shi `[通讯]` (Yaowu(Shenzhen) Technology, Co.Ltd)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Vision Language Model` `Vision-Language-Action Model` `Diffusion model` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

视觉-语言-动作（VLA）策略在被指令操作某一物体时，可能会错误地伸向一个熟悉的物体，这一失败被归因于模型学到的视觉捷径——将熟悉场景与示范动作关联起来。虽然现有的反事实动作引导（CAG）能够提升对语言的响应性，但持续引导会增加计算开销，并可能干扰抓取或放置动作。为了解决引导应在何处、何时施加的问题，作者发现对中间视觉表征进行短暂编辑可以纠正错误的伸向动作，而速度引导则有助于完成操作任务。他们提出了一种免训练的路由器，通过比较有无指令时初始去噪速度的差异来估计语言敏感度：当两者速度差异较小时，触发短暂的视觉与速度联合引导；当差异较大时，则仅触发速度引导，直至机器人通过本体感知检测到物体被抬起，此时由原生策略恢复控制。在 LIBERO-CF 基准测试上，该方法的忠实成功率分别比全程动作空间 CAG 和速度空间 CAG 高出 11.6 和 10.0 个百分点，同时视觉-语言模型调用次数分别减少了 23.4% 和 29.0%。该方法还在 WidowX-250S 机器人平台上进行了验证。

---

## 145. A Hydraulic Robotic Catheter with Embodied Contact Sensing for Endoluminal Navigation

**arXiv ID:** 2612.45861 | [PDF](https://arxiv.org/pdf/2612.45861v1)

**作者:** Tinghua Zhang `[一作]` (The Chinese University of Hong Kong), Wu Yuan `[通讯]` (The Chinese University of Hong Kong)

**关键词:** `Robotics` `Robotic Intelligence` `Biomedical Data`

在狭窄且迂曲的解剖通路中导航细长机器人导管，既需要主动转向能力，也需要感知与周围组织之间机械相互作用的能力，然而将这两种能力集成在一起受到可用于附加传感与驱动部件的空间极为有限的制约。本工作提出了一种液压机器人导管，它在单一液压回路中同时实现了远端主动转向与具身接触感知，其核心是一种具有非对称刚度分布和中央液压腔的双材料弯曲驱动器。注入流体可产生定向弯曲，而在随后的推进过程中，接触引起的变形会在转向输入释放后产生可测量的压力变化，从而实现双向的流-固耦合，无需专用远端传感器即可完成接触感知。所制备的直径3毫米驱动器实现了176.6°的最大平均弯曲角度，在支气管模型中的导航实验展示了主动分支选择与接触监测能力，在驱动器局部屈曲期间观察到0.28 kPa的压力升高。这些结果凸显了具身接触感知在用于腔内导航任务的紧凑型机器人导管中的潜力。

---

## 146. TetraBack: Identifying and Correcting Optimization Bias in Microscaled 4-bit Training

**arXiv ID:** 2612.45839 | [PDF](https://arxiv.org/pdf/2612.45839v1)

**作者:** Yuxiang Chen `[一作]`, Yixuan Wei `[通讯]`

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

微缩的4比特权重与激活量化（W4A4）可加速大语言模型推理，但在如此低的精度下难以维持精度，其中激活量化被认为是性能退化的主要来源之一，而其对训练动态的影响仍未被充分研究。作者表明，该场景下的精度差距部分源于反向传播近似中的优化偏差，而不仅仅源于低位宽表示本身的局限：在标准的MXFP4 W4A4量化感知训练中，他们持续观察到激活幅值与Pre-FFN RMSNorm权重不断增长，而在激活未被量化的情况下则不会出现这一现象。该行为被归因于激活量化所使用的传统直通估计器（STE），它忽略了各组缩放因子的梯度贡献，从而使到达其前置RMSNorm的梯度产生偏差。为解决这一问题，作者提出了TetraBack，在不修改前向计算的前提下恢复缺失的梯度贡献。该方法抑制了激活幅值与RMSNorm权重的异常增长，在3B至94B参数的MoE模型上均稳定提升了性能，并将激活量化所导致的损失差距最多降低了41%。

---

## 147. Universal-to-Specific: Dynamic Knowledge-Guided Multiple Instance Learning for Few-Shot Whole Slide Image Classification

**arXiv ID:** 2612.45802 | [PDF](https://arxiv.org/pdf/2612.45802v1)

**作者:** Junjian Li `[一作]` (Central South University), Jianxin Wang `[通讯]` (Central South University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Representation Learning` `Meta Learning` `Vision Language Model` `Retrieval-Augmented Generation` `Contrastive Learning` `Image` `Biomedical Data`

多示例学习（MIL）是分析十亿像素级全切片图像（WSI）的主流范式，但近期利用视觉-语言模型引导的方法往往依赖静态、通用的病理描述，无法刻画单个WSI内部的形态异质性。针对这一局限，作者提出了DyKo——一种动态知识引导的MIL框架，用于小样本WSI分类。其核心组件WSI自适应知识实例化（WAKI）模块能够在给定WSI中识别关键视觉原型，并以其作为查询从病理知识库中检索相关概念，从而在图块级别合成切片特异性的、经知识实例化的特征。此外，作者引入结构一致性损失，以强制知识实例化特征与视觉特征之间保持对齐，防止语义漂移。在四个真实世界的公开癌症数据集上的实验表明，DyKo在小样本病理诊断任务中取得了优于当前最先进方法的性能。

---

## 148. What Must Cross a Narrow Perception Interface Depends on What the Sender Lacks

**arXiv ID:** 2612.45790 | [PDF](https://arxiv.org/pdf/2612.45790v1)

**作者:** Xin Xu `[一作]` (Carnegie Mellon University), Hyun Ki Cho `[通讯]` (Eragon Research)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Computational Efficiency` `Transformer` `Image`

本文研究了在相机搜索物体、且搜索查询在之后才被选定的情形下，可复用特征相较于查询特定特征需要大多少。作者使用留出的 PACO 属性查询，并以 DeiT-Tiny 在同一物体类别内对候选图像块进行排序，发现 4 比特的查询特定特征取得了 27.83 的平均精度（AP），显著优于 4 比特下最佳的可复用特征（17.12 AP）。在预注册的"最佳模型"比较规则下，可复用特征与查询特定特征之间的差距在 64 比特时首次失去统计显著性——此时其负载是查询特定特征的 16 倍——而在跨类别比较中观察到的倍数为 8。在类别内部，即便是最佳的可复用特征在 64 比特时仍比 8 比特的查询特定特征低 4.63 AP。当相机事先已知查询时，其 8 比特得分在类别内部与 8 比特的查询特定特征无显著差异，并在跨类别比较中比 64 比特的可复用特征高出 3.63 AP。作者还指出了一项实际成本考量：仅计算负载时，一旦某个图像块被搜索 17 次或以上，一个 64 比特的可复用特征就比每次搜索都发送一个新的 4 比特查询特定特征更为经济。

---

## 149. LIMUNE: Likelihood-Integrated Multi-Scale Neighbour Embedding for Local and Global Structure

**arXiv ID:** 2612.45805 | [PDF](https://arxiv.org/pdf/2612.45805v1)

**作者:** Omid Shams Solari `[一作]` `[通讯]`, Omid Shams Solari

**关键词:** `Machine Learning` `Representation Learning` `Computational Efficiency` `Optimization` `Anomaly Detection` `Tabular` `Graph` `Benchmark`

高维数据的二维嵌入方法传统上要么侧重局部邻域保持（如 t-SNE 和 UMAP），要么侧重宏观尺度的度量保真（如 MDS 和 Isomap）；近期的混合方法（如 DREAMS、AnchorMap 和 MERIDIAN）虽将 t-SNE 内核与全局正则项或多阶段调度相结合，但局部与全局之间的权衡仍是隐式的，并未由单一平稳目标函数加以调控。LIMUNE 通过最小化一个统一目标函数解决了这一问题：该目标函数用一个标量 λ 耦合两个逐对（per-pair）对数似然——其一是从自适应多尺度邻域分布到 Student-t 嵌入核的 KL 散度，从而免除单一困惑度（perplexity）调参；其二是在对称的 K_glob 正则化随机点对图上定义的单调秩-连接函数（rank-copula）距离损失（含 profile-Gaussian 与对数正态两种特例），以 O(N) 时间消除了二部地标图的 N/L 度不均衡与径向枢纽漂移问题。目标距离（环境距离、测地距离、扩散距离）通过内蕴高斯可展性筛查或留出局部拟合来选定；该方法提供精确梯度、带 Jacobi 预条件子的无参数 C¹ 斥力同伦，以及带分裂保形（split-conformal）与 Mondrian 新颖性 p 值的阻尼牛顿条件 MAP 放置。在 16 种方法（5 个随机种子）、71 个开发数据集与 32 个互不相交的留出数据集上的实验中，LIMUNE 在两套数据上的全尺度 R_NX AUC 均排名第一，并在全部 103 个数据集上的全点对全局 Spearman 相关中排名第一；在名义 q = 0.10 下，它在 6/6 个图谱上将新颖性 FDR 控制在 ≤ 0.049（未校准启发式方法为 0.11–0.56），将样本外重拟合漂移降低 19.4%，并可借助融合的 Triton CUDA 内核在单块 24 GB GPU 上扩展至 10⁷ 个数据点。

---

## 150. VDASplat: Feed-Forward Viewpoint-Guided Decoupled Adaptation and Rendering

**arXiv ID:** 2612.45778 | [PDF](https://arxiv.org/pdf/2612.45778v1)

**作者:** Zhijie Zheng `[一作]` (University of California, Davis), Jiawei Zhang `[通讯]` (University of California, Davis)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Pose Estimation` `Domain Adaptation` `Representation Learning` `Transformer` `Gaussian Splatting` `Neural Radiance Field` `Image`

冻结的三维基础模型能够通过单次前向传播从多张图像预测相机与几何结构，实现前馈式重建，但当提供额外输入视图时，其渲染质量几乎没有提升。将表示适配到每个目标视角可以缓解这一局限，然而对每个视角分别进行适配和高斯解码会带来与目标视角数量成正比的开销。为此，本文提出VDASplat，一种前馈式框架，它对场景的所有目标视角共享一次适配，同时分别渲染每个视角。该方法引入了自适应多视角聚合（Adaptive Multi-Viewpoint Aggregation），以联合所有目标视角为共享适配提供条件，并引入逐视角高斯调制（Viewpoint-wise Gaussian Modulation），仅解码一次高斯，随后按视角调整其属性。在DL3DV和Mip-NeRF 360上的实验表明，无需位姿的VDASplat取得了优于以真实相机位姿为输入的前馈方法的渲染质量，并且能够泛化到训练域之外；在DL3DV上使用16个输入视图时，它在4.12秒内渲染出一个场景的所有目标视角，而逐视角适配需要22.28秒。

---

## 151. SQUID: Structure- and Quantum-field-informed Inverse Molecular Designer

**arXiv ID:** 2612.45890 | [PDF](https://arxiv.org/pdf/2612.45890v1)

**作者:** Florian B. Hinz `[一作]`, Giuseppe M. J. Barca `[通讯]`

**关键词:** `Artificial Intelligence` `Generation` `Drug Discovery` `Protein Structure Prediction` `Graph Neural Network` `Diffusion model` `Point Cloud` `Graph` `Biomedical Data` `Physics Related`

分子识别受静电作用支配，然而三维分子结构的深度生成模型却很少利用静电信息。SQUID 是一种面向蛋白结合配体的生成模型，其以在 GFN2-xTB 水平上计算得到的量子力学静电势（ESP）场为条件，这些场作用于表面点云之上，包含三个 ESP 通道——配体通道、口袋通道以及由二者组合导出的相互作用残差通道，每个通道均可独立提供或屏蔽，从而使单一模型能够同时执行基于配体的和基于结构的骨架跃迁与从头设计。作者在 GEOM-drugs 和 CrossDocked2020 数据集上训练了两个变体：原子级版本（SQUID-A）和片段级版本（SQUID-F）。在 81 个留出结合位点上各生成 100 个分子时，SQUID-A 在 87.7% 的位点上实现了参考相互作用场的复原，并在 30.8% 的有效生成中改变了骨架。值得注意的是，相互作用场的复原并不需要与参考配体具有化学相似性：指纹相似度仅能解释场相似度方差的不足 10%，这表明 ESP 场提供了超越传统化学相似性的、用于分子生成的互补维度。此外，以口袋场为条件可提升从头设计的有效性。

---

## 152. CoEMA: A Self-Evolving Online Data Agent for Continuous Model Adaptation

**arXiv ID:** 2612.45872 | [PDF](https://arxiv.org/pdf/2612.45872v1)

**作者:** Fangfei Liu `[一作]` (Beijing Institute of Technology), Jindong Han `[通讯]` (Shandong University)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Domain Adaptation` `Meta Learning` `Agentic AI`

本文针对数据分布演化下维持模型有效性的挑战，提出了CoEMA——一种面向持续模型适配的在线数据智能体。将数据智能体扩展至在线场景的关键难点在于：反馈的延迟性与稀疏性会掩盖单次更新的贡献，以及可用的漂移环境有限，难以学习可迁移的适配策略。CoEMA通过一个双向循环来应对这些问题，使适配技能与学习环境得以协同演化：一方面采用反事实归因与基于重放的验证机制，从延迟反馈中提取可靠的学习信号；另一方面将真实性校准的环境生成与反馈驱动的环境生成相结合，以拓展有限的真实世界漂移场景，并暴露尚未解决的适配难题。实验结果表明，CoEMA取得了最优的平均准确率，并学到了可迁移的适配技能，能够泛化至训练过程中未曾遇到的漂移模式。

---

## 153. RobotEQ 4.0: Towards Counterfactual Social Proactive Intelligence in Embodied Agents

**arXiv ID:** 2612.45889 | [PDF](https://arxiv.org/pdf/2612.45889v1)

**作者:** Xuehao Wang `[一作]` (State Key Laboratory of Autonomous Intelligent Unmanned Systems, Tongji University), Zheng Lian `[通讯]` (State Key Laboratory of Autonomous Intelligent Unmanned Systems, Tongji University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Data-Centric Learning` `Vision Language Model` `Vision-Language-Action Model` `Image` `Multimodality` `Benchmark`

社会主动智能（Social Proactive Intelligence，SPI）将具身辅助能力从单纯的任务完成扩展到在多样化具身场景与智能体角色中进行符合社会规范的行为选择，但以往关于SPI的研究大多在孤立场景中评估模型，尚未充分考察具身智能体能否在复杂动态环境中充分挖掘细节——这一问题对于判断模型的决策是否建立在场景中具有决策相关性的要素之上至关重要。为此，本文提出了RobotEQ 4.0基准，用于评估多模态模型能否在多样化具身场景中，通过多样化的反事实元素替换，感知并推理细微的场景变化，从而对具有决策相关性的反事实变化作出恰当响应。本文设计了一套包含20种类型的反事实干预类别体系，涵盖可能影响SPI判断的视觉变化，并构建了高质量的反事实图像生成流程，其中每张反事实图像都经过严格的真实性验证。最终形成的RobotEQ 4.0数据集包含4,000余张图像、63,000余条标注以及14,000余个动作标签，覆盖1,700余个具身场景。对20个模型在多个维度上的评估结果表明，当前的具身智能体在SPI方面仍存在不足。

---

## 154. TeamworkBench: A Paradigm-Agnostic Benchmark for Multi-Agent Collaboration in Minecraft

**arXiv ID:** 2612.45869 | [PDF](https://arxiv.org/pdf/2612.45869v1)

**作者:** Ziyan Jiang `[一作]` (Zhejiang University), Yuren Mao `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

多智能体系统采用多种协作范式来完成工作划分、信息交换与决策协调，然而现有基准往往通过预设角色与工作流程，或仅覆盖狭窄的协调需求，从而引入范式偏差。为解决这一问题，本文提出了 TeamworkBench——一个范式中立的基准与可扩展框架，包含 50 项《我的世界》（Minecraft）建造任务，涵盖五大建筑类别与十个难度等级，使团队能够在统一的评测条件下自由组织协作方式，同时将建造质量与资源效率分开评估。作者在三种语言模型和六项任务上评测了十种范式，发现依模型不同，45 组范式对中有 36 至 44 组在不同任务间的相对排名发生反转，表明不存在始终占优的单一范式。此外，在其中一项任务上，使用同一模型的团队取得了完全相同的质量得分，但推理成本却相差近三倍，凸显仅看质量可能掩盖巨大的效率差异。这些发现共同表明，在比较协作范式时，多样化的任务需求与独立的资源评估至关重要。

---

## 155. SchemaRUA: Bootstrapping and Re-Bootstrapping Motor Skills for Robot-Use Agents

**arXiv ID:** 2612.45878 | [PDF](https://arxiv.org/pdf/2612.45878v1)

**作者:** Dongze He `[一作]` (Nanjing University of Aeronautics and Astronautics), Qingming Huang `[通讯]` (School of Computer Science and Technology, University of Chinese Academy of Sciences)

**关键词:** `Robotics` `Robotic Intelligence` `Meta Learning` `Optimization` `Large Language Model` `Agentic AI` `Sequential`

在动态环境中运行的具身智能体必须从零开始学习运动技能、在条件重现时复用先前技能，并在步态损坏时重新设计而不丢失已有技能，然而现有的机器人使用智能体（RUAs）往往依赖预设动作或仅就地修改单一脚本，从而覆盖先前技能并难以应对结构性故障。受认知图式启发，本文提出SchemaRUA，一种双时间尺度的RUA框架，它利用冻结的基础模型构建局部关节控制程序库，且阶段之间无需重置：在每个试次中，局部程序以每秒数百步的频率驱动关节；而在试次之间，系统以零新增模型调用的方式在短程校准行走中测试已存储的程序，仅当存储的技能失效时才依据无故障标签的运动报告重写并归档新步态。在从空程序库出发的仿真四足、双足和六足任务中，SchemaRUA在960次五阶段四足试次中通过了951次，并在重放的20阶段历史中恢复了768次回归试次中的745次，相比之下，保留当前程序而不重写仅恢复435次。在10毫秒延迟的无动力腿条件下，重写机制优于固定模板调参（精确姿态准确率为93.0%对23.4%），而基于估计姿态与外部评分的迭代反馈达到92.2%，较独立草稿提升了28.1个百分点。

---

## 156. Privasis Enterprise: Learning Need-to-Know Text Sanitization from the Sharing Context

**arXiv ID:** 2612.45799 | [PDF](https://arxiv.org/pdf/2612.45799v1)

**作者:** Yunze Xiao `[一作]` (Carnegie Mellon University), Hyunwoo Kim `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Computation and Language` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text` `Benchmark`

本文研究了语言模型能否根据共享语境调整其信息披露决策，并提出了 Privasis Enterprise——一个用于"按需知悉"式文本脱敏的基准与训练语料库。其核心评估机制称为 Swap，它将同一文档的不同共享请求配对，以检验模型能否在一种语境下正确保留某项事实，而在另一种语境下将其隐去。作者发现，即便给予明确指引，模型仍频繁删除必要信息；而在缺乏此类指引时，所有受评估的通用模型的 Swap 表现均有所下降。他们训练的 40 亿参数跨度编辑模型在提供明确指引时，其完全合规率高于 GPT-5.6 Sol 和 Kimi-K3，并将仅依赖语境的 Swap 表现从 1.0% 提升至 39.8%。然而，该模型在 84.1% 的仅依赖语境的请求中仍会泄露受保护信息，凸显出调整单个披露决策与可靠地脱敏整个文档集合之间仍存在显著差距。

---

## 157. Adaptive operator inference via transport of learned dynamics across evolving subspaces

**arXiv ID:** 2612.45835 | [PDF](https://arxiv.org/pdf/2612.45835v1)

**作者:** Amirpasha Hedayat `[一作]` (University of Michigan), Karthik Duraisamy `[通讯]` (University of Michigan)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Ordinary Differential Equation` `Time Series` `Physics Related`

本文针对标准算子推断（OpInf）的局限性展开研究：该方法虽能以非侵入方式从数据中学习低维多项式算子从而构建降阶模型，但其预测能力仅限于离线训练数据所处的范围。作者提出了一种自适应OpInf框架，在该框架中，降阶子空间与所学习的动力学通过偶尔出现的校正信号在线协同调整；作者指出，核心挑战在于当子空间发生演化时如何传输所学算子及其回归记忆，因为简单的直接传输在子空间变化较大时会导致严重的放大与发散。文中推导了两种传输规则：正交规则将累积的回归数据直接投影到更新后的子空间上，而斜投影规则则对所学动力学本身进行投影并相应地传输回归记忆；后者在子空间大幅变化时表现出明显更强的鲁棒性，且该性质通过递归最小二乘的平方根实现得到进一步增强。在多种非线性偏微分方程上，自适应OpInf将轨迹精度较静态OpInf提升了一到两个数量级，能够在远超离线训练窗口的范围内实现准确预测，而在相同全阶训练预算下，静态模型仍明显不及自适应模型。该框架还被进一步推广至数字孪生场景，其中全阶校正被含噪声的稀疏传感器测量所替代，结果表明即使仅有少量传感器、且其位置随时间变化，自适应机制依然有效。

---

## 158. Classical-Quantum Hybrid Support Vector Regression Based on Quantum Regression Loss Function

**arXiv ID:** 2612.45881 | [PDF](https://arxiv.org/pdf/2612.45881v1)

**作者:** Lu An `[一作]` (Zhejiang University of Science and Technology), Shao-Ming Fei `[通讯]` (Capital Normal University)

**关键词:** `Machine Learning` `Optimization` `Tabular` `Finance Related`

核函数是支持向量回归（SVR）的核心，直接影响特征表示与预测性能。为改进SVR，本文提出了一种量子回归损失函数（QRL），通过使量子态空间中样本间的距离与连续标签差异相对齐来训练量子核，并将训练得到的量子核引入经典SVR以进行回归建模。在此基础上，作者进一步提出了一种经典—量子混合SVR模型（CQH-SVR），其中由量子电路计算SVR对偶优化问题中的相关项，而由经典优化器求解对偶问题。在金融市场数据集、NASA翼型自噪声数据集和加州房价数据集上的实验表明，所提出的两种方法的预测性能与经典核SVR模型相当，并在部分数据集上优于后者，验证了它们在回归任务中的有效性。

---

## 159. Code Change Intent Prediction: A Comparative and Instance Space Analysis of Large Language Models

**arXiv ID:** 2612.45887 | [PDF](https://arxiv.org/pdf/2612.45887v1)

**作者:** Issam Oukhay `[一作]` (University of Quebec), Fatemeh H. Fard `[通讯]` (University of British Columbia)

**关键词:** `Software Engineering` `Classification` `AI Code Assistant` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文研究源代码变更意图预测问题——即判断变更属于缺陷修复、功能新增、重构还是性能改进等类别——以支撑现代代码评审。作者提出 LLM4CCI 方法，利用大语言模型根据 Gerrit 代码变更的文本描述和源代码修改来预测其变更意图，从而超越以往基于提交信息关键词匹配等启发式方法（这类方法往往含义模糊且不一致）。评估涵盖来自三个大型开源项目（Android、OpenStack 和 Qt）的 1,134 个代码变更，这些变更被标注为七类意图类别；作者在零样本和少样本提示设置下比较了八种大语言模型（包括专有模型与开放权重模型、通用模型与代码专用模型），并与关键词启发式方法、传统机器学习分类器以及微调的 Transformer 编码器等基线进行对比。性能最佳的模型——DeepSeek、GPT-4o 和 Gemini——取得 0.76 至 0.80 的宏平均 F1 分数，显著优于所有基线，包括 GraphCodeBERT（0.56）和关键词启发式方法（0.47）；同时，少样本提示并未对这些顶尖模型带来实质性提升，而"弃用"（deprecate）意图最难预测。实例空间分析表明，由自动化账号提交的变更（如机器人合并）对几乎所有大语言模型而言都最为困难，变更标题越长性能越低，且大语言模型更倾向于遗漏真实意图而非产生错误的意图预测。

---

## 160. ActRehearse: Training-Free Robot Manipulation Video Generation via Simulated Action Replay

**arXiv ID:** 2612.45857 | [PDF](https://arxiv.org/pdf/2612.45857v1)

**作者:** Yilu Sun `[一作]` (Zhejiang University), Yu Li `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Robotic Intelligence` `World Model` `Image` `Video`

预训练视频模型能够根据机器人动作合成未来场景以服务于具身智能，但往往生成视觉上合理、机器人—物体交互却在物理上不一致的序列；而基于重建的仿真方法又对场景几何与物理属性中的误差较为敏感。为解决上述问题，本文提出了 ActRehearse，这是一个无需训练的框架，在条件构建阶段显式计算机器人与物体的交互以用于视频生成。它在不使用预定义物体资产的情况下，从单张初始图像和度量场景线索重建操作场景，融合了基于观测的几何拟合、功能性朝向约束以及稳定初始化，以保持图像对齐并支撑稳定性。给定机器人运动后，该框架在重建场景中对运动进行仿真，对被操作物体施加有界的辅助力与力矩，以缓解建模不准确所导致的交互误差，随后将机器人运动及由此产生的物体响应一并渲染为条件视频，输入冻结的预训练视频生成器，从而将交互计算与外观合成分离开来。该方法在来自 RoboTwin、RoboDojo 和 DROID 的 600 个 episode 上、使用两种视频生成器进行了评估；当以 MiniMax H3 作为视频生成器时，ActRehearse 在 WorldArena Overall 平均分上比所评估的最强基线高出 6.23 分。

---

## 161. Claim vs. State: Evidence-Conditioned Recovery and Shared-Error Consensus in Multi-Agent Systems under Partial Observation

**arXiv ID:** 2612.45840 | [PDF](https://arxiv.org/pdf/2612.45840v1)

**作者:** Zhiheng Zhang `[一作]` `[通讯]` (Independent Researcher), Zhiheng Zhang (Independent Researcher)

**关键词:** `Software Engineering` `Safty and Privacy` `Anomaly Detection` `Optimization` `Agentic AI` `Text` `Benchmark`

本文研究了在部分可观测条件下运行的多智能体系统中，因工具回执丢失而导致的过早完成上报与重复效应执行问题。作者在包含200个合成工作流的受控基准上评估了五种策略，这些工作流涵盖四类故障和三个严重程度等级，共计12,000次运行。一种依赖直接状态回执的证据条件化策略在2,400次运行中实现了2,333次真实完成，且由于其完成判定规则使用评分预言机（scoring oracle），从构造上保证了零虚假声明；其67次挂起均源于反复的部分写入。相比之下，从不重放（never-replay）的基线策略虽避免了重复日志条目，却产生了168次虚假声明；而陈旧观测探测策略在600次运行中触发了165次推测性重放。当要求模型评审对声明进行认可时，一位评审认可了111条错误声明，而在200个匹配任务上，三位评审分别认可了36条、0条和38条虚假声明——其中零虚假批准的评审同时拒绝了全部146次有效完成，且合成评审输入中省略了任务断言所需的效应日志，这表明在缺乏适当证据访问的情况下，评审的可靠性受到严重削弱。在另一项仿真中，一个门控机制拦截了41次建模冲突，代价是41次执行被挂起；此外，一项15个任务的分析在共享恢复路径上比较了两种最终声明规则，并基于记录的token用量预测了验证成本。总体而言，实验厘清了证据访问、重放行为与评审拒绝对结果不确定的工作流所产生的不同影响，表明直接的状态证据对于避免虚假声明至关重要，而基于模型的评审在缺少必要效应日志时是不可靠的评估者。

---

## 162. NetTune: Fine-Tuning Large Language Models for Autonomous Network Configuration

**arXiv ID:** 2612.45822 | [PDF](https://arxiv.org/pdf/2612.45822v1)

**作者:** Vishnu Komanduri `[一作]` (New Jersey Institute of Technology), Roberto Rojas-Cessa `[通讯]` (New Jersey Institute of Technology)

**关键词:** `Networking and Internet Architecture` `Generation` `Data-Centric Learning` `AI Code Assistant` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text`

由于通用大语言模型缺乏网络管理所需的领域专业知识，且其固有的随机性叠加训练数据不完整，往往会生成无效或不可执行的命令，因此网络配置脚本的无差错生成仍是一项挑战。作者提出了NetTune框架，通过构建高质量训练语料库和自动化的提示划分策略来改进监督微调，面向商用网络硬件，涵盖IP地址配置、路由、访问控制列表和虚拟局域网等配置类别。他们构建了涵盖网络配置样本的综合训练语料库，并对Meta Llama-3.1-8B模型进行微调，在GNS3网络仿真环境中采用严格的通过/失败评估方法进行评估，同时辅以贝叶斯分类和保形预测来估计配置的正确性。实验结果表明，NetTune达到了95%的配置正确率，优于流行的通用大语言模型，作者进一步验证了该框架可有效应用于其他小型语言模型。

---

## 163. A thermally activated Josephson junction probabilistic bit and its computational applications

**arXiv ID:** 2612.45834 | [PDF](https://arxiv.org/pdf/2612.45834v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Emerging Technologies` `Optimization` `Stochastic Differential Equation` `Physics Related`

概率计算利用可编程概率比特（p-bit）实现随机采样与状态演化，为组合优化、科学计算和神经网络提供了一种新范式，但现有p-bit器件存在结构复杂、概率调控精度有限以及大规模集成开销高等问题。本工作基于超导Al/AlOx/Al约瑟夫森结演示了一种热激活型p-bit，其中热涨落驱动随机相位动力学，诱导零压超导态与有限电压态之间的随机切换，而偏置电流可实现占据概率的连续调控。通过对不同偏置条件下随机电压响应、状态驻留时间及双向跃迁速率的分析，揭示了偏置电流对状态占据概率的调控机制；该器件在2毫秒、20毫秒和200毫秒的观察窗口下均表现出稳定的S形概率响应，输出概率可在0.0040至0.9938范围内连续调节。利用时分复用技术，单个物理p-bit被用于更新多个逻辑p-bit的状态，作者通过实验演示了整数分解、泊松方程数值求解以及储备池计算，展示了该器件在不同计算任务中的通用性。该方法在单个约瑟夫森结中同时实现了随机状态生成与非线性概率响应，建立了约瑟夫森结随机动力学与可编程概率计算之间的联系，为可扩展的超导概率计算硬件提供了一条潜在技术路径。

---

## 164. Deterministic Leader Election in Multi-Hop Beeping Networks

**arXiv ID:** 2612.45888 | [PDF](https://arxiv.org/pdf/2612.45888v1)

**作者:** Klaus-Tycho Foerster `[一作]` (TU Dortmund), Roger Wattenhofer `[通讯]` (ETH Zurich)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Graph`

本文研究了在蜂鸣模型（beeping model）下运行的多跳无线网中的确定性显式领导者选举问题：其中一个节点被选为领导者，所有其他节点获知其标识符，且算法最终终止、网络进入静默状态。作者假设节点对网络结构没有任何初始了解——既不知道网络规模，也不知道自身的度数，仅拥有一个唯一的标识符。他们的主要贡献是提出了一种适用于同步蜂鸣模型的确定性显式领导者选举算法，在直径为 D、包含 n ≥ 2 个节点且标识符长度为 O(log n) 位的图上，其运行时间为 O(D log n) 轮。该结果是通过将一个快速的局部选举算法与两种为无线网中的同步和通信而新设计的技术巧妙结合而获得的。

---

## 165. Standardizing human execution for laboratory automation with agentic AI and extended reality

**arXiv ID:** 2612.45891 | [PDF](https://arxiv.org/pdf/2612.45891v1)

**作者:** Yuxin Shen `[一作]` (Beijing Institute of Technology), Jianzhu Ma `[通讯]` (Tsinghua University)

**关键词:** `Human-Computer Interaction` `Recognition` `Anomaly Detection` `Robotic Intelligence` `Safty and Privacy` `Agentic AI` `Large Language Model` `Multimodality` `Video` `Graph`

实验室自动化通过标准化实验方案、仪器和计算流程提升了通量与可重复性，然而许多操作步骤仍依赖人工执行者，其执行质量随专业知识、习惯和瞬时状态而波动。为弥补这一空白，作者提出了Humation系统，该系统将智能体人工智能与扩展现实（XR）相结合，通过自动化监督来规范人的操作执行；系统借助共享的方案图（protocol graph）和执行记忆，由三类专门化智能体解析操作者的动作与实验状态，依据方案要求评估风险，并判定是否介入、何时介入以及如何介入。智能体层面的评估显示，该系统在步骤识别准确率、风险预测精确度以及专家评分的干预质量方面均优于基线方法。在两项由20名参与者完成的配对湿实验研究中，与传统指导方式相比，Humation使操作偏差次数分别减少了79%和61%，且不同操作者之间的差异更小，参与者获得了更好的实验结果并报告了更高的信心。作者认为，这些发现指向一种更广义的实验室自动化观念，即在自动化仪器与计算流程之外，还应包含对人类操作执行的AI监督。

---

## 166. Hyperresolution for Product Logic with Truth Constants

**arXiv ID:** 2612.45876 | [PDF](https://arxiv.org/pdf/2612.45876v1)

**作者:** Dusan Guller `[一作]` `[通讯]` (Comenius University), Dusan Guller (Comenius University)

**关键词:** `Logic in Computer Science`

本文将超归结原理推广至具有一显式部分真值的一阶乘积逻辑（Product logic），在一个由可数集中间真值常量以及等词（=）、严格序（<）、投影算子（Δ）和真值常量所构成的乘积逻辑扩张中，提出了一个超归结演算。作者通过把公式翻译为等价的可满足的有限阶子句理论（由序子句构成）来研究在该扩张中从可数理论出发推出某一公式的演绎问题，其中每个序子句是形如 ε₁ ⋄ ε₂ 的有限多个序文字之集合，εᵢ 为真值常量（0、假或 1、真）或原子公式的幂、中间真值常量、带量词原子公式的合取，⋄ 为等词或严格序，其解释为 [0,1] 上相应的关系。作者建立了典范的标准完备性，其中语义由标准 Π-代数给出，真值常量由其自身解释。所得到的超归结演算在某一被称为 ICC 的无穷一致性条件下，对可数序子句理论是反驳可靠且完备的。

---

## 167. The Beginning of Timeline Engineering for Digital Wastewater Treatment Plants

**arXiv ID:** 2612.45853 | [PDF](https://arxiv.org/pdf/2612.45853v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Data Synthesis` `Optimization` `Anomaly Detection` `Agentic AI` `Chain-of-Thought` `Time Series` `Tabular` `Benchmark`

本观点文章（Viewpoint）针对数字化污水处理厂（WWTP）提出了"时间线工程"（Timeline Engineering）的概念，指出传统污水处理厂运行历史记录以常规合规日志为主，极少记录故障或运行响应，因而限制了可用数据在训练前沿人工智能模型中的价值。所提出的方法从机理建模回归经验推理，采用由启动委员会、决策委员会和预测委员会构成的"三委员会"AI框架，并辅以编码化的工程证据库以及一个独立运行的"时间线守护者"（Timeline Keeper），用于监测活跃时间线并触发审查。通过考察已封存的历史横截面数据，并在固定进水条件与物理约束下推演反事实时间线分支，多元化的AI委员会成员得以生成一类基于推理的新型运行数据。一项涵盖55种AI配置、包含八项能力维度的准入基准测试表明，当前模型总体准确率已超过90%（中位数为97.50%），而推理深度的增加使完成时间中位数上升44%，却仅带来1.25个百分点的得分提升，提示深度推理存在收益递减。作者认为，随着时间推移，归档这些推演分支及其不完善之处，可提供全新的、可供AI读取的语料，从而推动智能化污水处理厂仿真技术的发展。

---

## 168. Data-driven equation discovery with parameterized sparse regression and large language models

**arXiv ID:** 2612.45851 | [PDF](https://arxiv.org/pdf/2612.45851v1)

**作者:** William Anderson `[一作]` (Lawrence Livermore National Laboratory), Youngsoo Choi `[通讯]` (Lawrence Livermore National Laboratory)

**关键词:** `Artificial Intelligence` `Optimization` `Explainability and Interpretability` `Large Language Model` `Agentic AI` `Ordinary Differential Equation` `Time Series` `Benchmark` `Physics Related`

本工作研究了在SINDy框架下从数据中辨识动力系统控制方程所面临的难题，该框架需要一个合适的候选函数库——对于非多项式系统而言这一困难尤为突出，因为其中各项的函数形式和参数均可能未知。作者提出了wSINDy-PL方法，将弱形式稀疏回归与变量投影相结合，从而同时筛选活跃项并估计其非线性形状参数；当提供包含正确函数形式的"神谔"函数库时，该方法在无噪声条件下可恢复ODEBench基准中非多项式系统43个方程中的42个。局部敏感性分析表明，形状参数的估计误差会放大线性系数的误差，这解释了为何在测量噪声下符号恢复性能会下降。为摆脱对神谔函数库的依赖，作者进一步提出了LLM-wSINDy-PL，其中大语言模型直接从数据中提出并改进候选函数；在干净的ODEBench数据上，该方法平均可恢复63个系统中的74.0%，显著优于次优的大语言模型引导基线的28.3%，而在使用性能更强的大语言模型并采用单一智能体时，其平均可恢复26个非多项式系统中的77.7%。

---

## 169. TRIAGE: Deciding Where to Act under Distribution Shift without Target Labels in Wearable Activity Recognition

**arXiv ID:** 2612.45803 | [PDF](https://arxiv.org/pdf/2612.45803v1)

**作者:** Yang Liu `[一作]` (San Francisco State University), Xin Xu `[通讯]` (University of Pennsylvania)

**关键词:** `Machine Learning` `Classification` `Recognition` `Domain Adaptation` `Data-Centric Learning` `Time Series` `Sequential`

可穿戴活动识别模型在部署到新设备或新身体位置时性能往往会下降，虽然现有的偏移检测方法能够揭示哪些输入成分发生了变化，但无法判断哪些变化真正损害了模型性能，这意味着抑制偏移最大的成分可能会丢弃有用信息。为解决这一问题，作者提出了TRIAGE框架，该框架无需目标标签即可决定在冻结分类器之前应抑制哪些频谱输入成分。一种风险分解分析表明，只有当抑制所消除的偏移惩罚超过所损失的信息量时，抑制才有意义；TRIAGE通过目标信息最大化分数近似前者，在源域验证数据上估计后者，并以贪心方式选择成分或在无合适成分时放弃抑制。在三个数据集上的14次跨设备和跨位置迁移实验中，TRIAGE在不更新任何参数的情况下将宏平均F1提升了11.8个百分点，在42次实验中仅有2次损失超过0.5个百分点（基于偏移的选择方法则有8次），取得了与测试时适应方法Tent相近的平均增益，并在其基础上再提升4.3个百分点。几乎所有增益都来自加速度计的直流分量，该分量捕捉了重力和传感器偏移信息。

---

## 170. FlowWriter: Online Handwritten Text Line Generation by Integrating Glyphs into Flow

**arXiv ID:** 2612.45811 | [PDF](https://arxiv.org/pdf/2612.45811v1)

**作者:** Min-Si Ren `[一作]` (University of Chinese Academy of Sciences), Cheng-Lin Liu `[通讯]` (University of Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Recognition` `Flow-based Model` `Reinforcement Learning` `Sequential` `Text`

FlowWriter针对在线手写生成这一难题——尤其是中文手写，其中数千个复杂字形会随上下文而形态各异——提出了一个条件流匹配（conditional flow matching）框架，可根据给定文本输入和手写参考生成整行文本。该系统采用强标记表示，在生成过程中为每个轨迹点标注其所属的字符实例，利用边界标记和局部进度来区分相邻出现的同一字符；同时，由书写者条件化的预测器为每个字符分配点数，并采用课程学习策略，从孤立字符逐步过渡到真实书写行。后训练阶段进一步结合风格奖励与字符识别奖励，以提升书写者相似度和可读性。在来自200位未参与训练书写者的4,000行中文样本上，FlowWriter取得64.3%的书写者识别准确率、93.6%的准确率和94.0%的正确率；一个独立的英文模型在来自36位未参与训练书写者的1,087行IAM-OnDB样本上取得94.1%的字符准确率和42.2%的风格得分。在一项下游识别任务中，使用10万行生成中文样本训练所得的准确率接近于使用80万行由孤立字符按真实版式拼接而成的样本，表明该框架适用于两种书写系统，且联合生成的轨迹对识别训练具有实用价值。

---

## 171. First-Order Methods for Multiuser MISO Sum-Rate Maximization: Part I---Unified Convergence Analysis for WMMSE and Gradient-Based Methods

**arXiv ID:** 2612.45883 | [PDF](https://arxiv.org/pdf/2612.45883v1)

**作者:** Mingjie Shao `[一作]`, Meng Xu `[通讯]`

**关键词:** `Information Theory` `Optimization` `Computational Efficiency`

本文研究了加权最小均方误差（WMMSE）方法在多用户MISO系统和速率最大化问题中的收敛特性，弥补了已有研究仅知WMMSE可收敛至驻点、而其收敛速率鲜有关注的空白。作者构建了一个灵活的优化-最小化（majorization-minimization）框架，该框架仅要求凸约束条件，允许引入可能非凸的惩罚函数，并允许对优化替代函数进行非精确最小化。通过利用MISO速率函数所固有的二次广义Lipschitz连续性以及基于梯度的优化替代函数性质，分析表明WMMSE方法能够在O(1/ε²)次迭代内找到ε-近似驻点。分析还进一步表明，WMMSE在高信噪比下可能收敛缓慢，数值结果验证了这一行为。该框架还可应用于近期提出的XMMSE方法、邻近梯度法以及WMMSE及相关方法的非精确实现，并由此推导出一种适用于总功率约束情形的单次奇异值分解（one-SVD）WMMSE变体，数值结果显示其运行速度快于标准WMMSE方法及若干现有方法。

---

## 172. Zero Wrong Actions Is Not Robustness: Multi-Objective Search for Stale-State Handoffs in LLM Agents

**arXiv ID:** 2612.45789 | [PDF](https://arxiv.org/pdf/2612.45789v1)

**作者:** Lalit Yadav `[一作]` (Independent Researchers), Swaitlana Agnihotri `[通讯]` (Independent Researchers)

**关键词:** `Artificial Intelligence` `Optimization` `Hyperparameter Search` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

工具使用型智能体的鲁棒性评估通常只针对单一目标打分——要么是未授权的副作用，要么是任务完成度——而作者认为，对于在可能已过期的交接状态上行动的智能体而言，任何单一指标都会产生误导。他们利用成对的隐藏世界，对接收方智能体的每一次决策同时评估错误提交（安全性）与完成度（效用），发现接收方智能体在两个极端上失败：三个Qwen模型会照搬过期记录，产生33%至100%的错误提交，而三个闭源权重模型虽无一次错误提交，却只完成了0%、0%和53%的正确动作；在65个"模型×呈现方式"组合中，有22个虽零错误提交却未达到90%的完成度门槛。作者在四个开源权重模型上对128种交接设计进行了最坏情形搜索，识别出一种设计：它把新查询标注为控制器更晚的一次读取，并加入一句说明其更新的信息，从而使过期备注不被采信；该设计通过了留出集验证和一项预先设定的确认性测试（150个新预订，零错误提交），在全部七个模型上成立，并在事先选定的7个额外开源模型中的5个上成立，另外两个模型对所有设计均失败。作者指出，任何单一提示线索都无法在全部七个模型上奏效，搜索中并列最优的某种设计在未对其调优的一个闭源权重模型上失败，而对全部128种设计的评估表明，开源权重搜索集过于容易，且加入该闭源权重模型后（尽管并非每个会弃答的模型都会）会排除掉该设计。

---

## 173. Print-ready by design: concurrent optimization of topology and continuous-fiber toolpaths with a neural field

**arXiv ID:** 2612.45871 | [PDF](https://arxiv.org/pdf/2612.45871v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Neural Radiance Field` `Physics Related`

本研究针对纤维增强复合材料结构中结构拓扑与连续纤维铺放路径的同步优化难题展开工作，该问题的难点在于基于梯度的拓扑优化依赖于连续松弛，而纤维铺放本质上是离散的。作者提出一种方法，将整个纤维按照密度法拓扑优化松弛材料的方式加以松弛：每根纤维初始处于弥散状态，在保持材料用量恒定的同时逐渐收窄至最终宽度，并与拓扑向实体—空洞的锐化过程同步进行。纤维路径以神经场（neural field）的等值线表示，这使相邻纤维能够协同移动，同时由传统密度法优化基体材料。优化过程中施加了三项制造约束：限制昂贵纤维用量的纤维预算约束、防止纤维重叠的最小间距约束，以及避免折叠或断裂的最小转弯半径约束。数值结果表明，采用同步优化方法得到的MBB梁刚度比先优化拓扑、随后再铺放纤维的序贯方法高出约10%。对于L型支架，同步方法所得设计的刚度比采用等长边界偏移的方案高26%，比采用±45度直线铺放的方案高286%。所有最终设计均可直接用于打印，每根纤维都收敛为一条单一路径，并满足纤维预算、最小间距和转弯半径约束。

---

## 174. MISROUTE: Calibrated Evaluation of User-Conditioned Tool-Use Trajectories

**arXiv ID:** 2612.45866 | [PDF](https://arxiv.org/pdf/2612.45866v1)

**作者:** Xinyu Qin `[一作]` (Baylor University), Lu Wang `[通讯]` (Baylor University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Sequential` `Benchmark`

工具使用型智能体可以通过不同的工具调用路径达成同等结果，这使得过程级评估成为结果评分的有益补充；然而，由于同一上下文重复出现时智能体本身就会改变路径，直接比较路径会产生误导。作者提出了 MISROUTE——一种评估协议，将针对官方奖励的双单侧等价性检验与一项称为"路径超额"（route excess）的度量相结合，后者定义为两种用户语言条件之间的路径距离减去同一匹配上下文的中性重复之间的距离。路径超额在工具名称、规范化参数和功能阶段三个层面上计算，并通过置换零分布、替代基线以及 705 种解析设定加以验证。在一项预先设定的五条件研究中，基于 τ²-Bench 的 36 项任务、3 个开放权重模型和 2,680 个有效回合，紧急标记措辞与匹配中性措辞之间的主要对比在 ±5 个百分点的边际内确立了奖励等价性，但工具使用路径在全部三个层面上均超出了中性漂移范围，达到中性基线的 1.36–1.40 倍，即便在最终数据库状态相同的配对之间也是如此。仅中性漂移就占原始跨条件距离的 72–74%，这意味着未经校准的比较主要测量的是重复噪声；该偏移在离散度未发生显著变化的情况下重新定位了最频繁的路径，且涉及写操作的 91.5% 的分歧配对在首次写操作时或之前就已分离。该联合门控将奖励等价性与检测到的路径分离相结合，另一项独立的上界准则用于评估有界正路径超额，表明在审计工具使用轨迹时，经过校准的路径评估能够补充结果评分。代码、任务数据和去标识化的轨迹记录将公开发布。

---

## 175. Traveling Salesman Problems with Star-Shaped Neighborhoods

**arXiv ID:** 2612.45838 | [PDF](https://arxiv.org/pdf/2612.45838v1)

**作者:** Bogdan Armaselu `[一作]` `[通讯]`, Bogdan Armaselu

**关键词:** `Computational Geometry` `Optimization`

本文介绍了带邻域旅行商问题（TSPN）的一个变体，称为星形邻域旅行商问题（TSP-N-Star），其输入是欧氏平面上一组α-胖的、两两不相交的星形多边形，目标是找到一条访问所有邻域的最短回路。文中还进一步研究了另一个变体——序列星形邻域旅行商问题（Seq-TSP-N-Star），它要求求出访问所有邻域的最短边序列。对于TSP-N-Star，本文针对任意大小的邻域给出了一个多项式时间近似算法，在多边形及其核具有有界的胖度、且每个多边形的直径与其核的直径之比不超过某一固定常数的条件下，该算法能达到常数近似比。对于Seq-TSP-N-Star，本文针对大小相近的邻域和任意大小的邻域两种情形均给出了近似算法。

---

## 176. Calibrating Long-Range Attention with Semantic Needles for Long-Context Pretraining Data Selection

**arXiv ID:** 2612.45860 | [PDF](https://arxiv.org/pdf/2612.45860v1)

**作者:** Junhao Feng `[一作]` (Baidu Inc.), Dianhai Yu `[通讯]` (Baidu Inc.)

**关键词:** `Computation and Language` `Data-Centric Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

有效的大上下文训练需要包含有意义的长程依赖关系的文档，而非仅仅是篇幅较长的文档，而现有的基于模型的选择器面临如下权衡：基于预测对比的方法能够衡量远距离上下文的贡献，但在语料库规模下成本高昂；基于注意力的选择器效率更高，却往往在所有注意力头上进行聚合，而无法识别出那些对有用的远距离证据作出响应的注意力头。为解决这一问题，作者提出了SNAS（语义"针"引导的基于注意力的数据选择）方法：它在一个小型校准语料库上利用预测对比来识别自然出现的上下文依赖目标词元，并定位其远距离证据区间，随后依据注意力头在这些区间上的富集程度对模型特定的注意力头进行校准，无需合成探针或下游任务标签。在整个语料库的选择阶段，SNAS通过单次前向传播，同时利用校准后注意力头的远距离注意力分配信号与检索内容信号为每篇文档打分。在两个评分模型和三个数据领域上，SNAS在全部六种设置下的总分均与最强基线持平或在数值上超过该基线。使用Llama-3.1-8B作为评分器时，SNAS的语料库打分吞吐量达到LongFilter的1.8倍，GPU小时数减少44%，不过这些测量仅涵盖语料库打分环节，未计入一次性的校准成本。

---

## 177. A Sharp Finite-Sample Matching Inequality with Applications to Stochastic Online Metric Matching

**arXiv ID:** 2612.45832 | [PDF](https://arxiv.org/pdf/2612.45832v1)

**作者:** Mingwei Yang `[一作]` (Stanford University), Sophie H. Yu `[通讯]` (University of Pennsylvania)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究了度量空间上取自同一分布的两个独立的 n 个独立同分布点样本之间的期望最小匹配费用，记为 OPT(n)，并证明了一个精确的有限样本匹配不等式：OPT(i)/i 从 i = 1 到 n 的和被 (2 − n^{−1/2})·OPT(n) 所上界控制。该结果改进了 [BGJ+26] 中先前建立的 5·OPT(n) 上界，并且主常数 2 以及修正项 n^{−1/2} 的阶都被证明是精确的（不可改进的）。随后，作者将该不等式应用于随机在线度量匹配问题：其中 n 个服务器事先固定，n 个独立同分布的请求依次到达，每个请求必须被立即且不可撤销地分配给一个尚未使用的服务器，目标是最小化总匹配距离。利用新的不等式，作者在请求分布已知时得到了 5-竞争算法，在分布未知时得到了 9-竞争算法，改进了 [BGJ+26] 先前建立的相应竞争比 11 和 45。

---

## 178. Arch2Sim: An Architecture-to-Simulator Agent for Generating and Evolving Microarchitectural Models from Design Descriptions

**arXiv ID:** 2612.45817 | [PDF](https://arxiv.org/pdf/2612.45817v1)

**作者:** Siqing Fu `[一作]` (Jiangnan Institute of Computing Technology), Feng Guo `[通讯]` (Jiangnan Institute of Computing Technology)

**关键词:** `Hardware Architecture` `AI Code Assistant` `Optimization` `Large Language Model` `Agentic AI` `Text`

手动为周期级模拟器编写微架构模型仍是流片前性能评估的一大瓶颈。尽管大语言模型已被用于构建加速器模拟器，但这类模拟器通常是结构规整的独立程序，而处理器微架构模型必须嵌入既有模拟器之中，其接口对大模型而言难以处理。作者提出了 Arch2Sim（A2S）——一个能够根据设计描述在 gem5 中生成并演化微架构模型的智能体，其采用接口与语义解耦的方法：由机械化的模板层生成接口代码，大模型只需编写语义部分。在所建模的 30 个 gem5 模块中，有 21 个与原生实现的误差在 0.3% 以内，16 个实现逐位一致。演化能力使基本替换策略的每周期指令数几何平均值提升了 43.9%，超过了最强的原生策略。作为对比，在相同大模型条件下，仅给定任务描述的通用智能体只能生成 6 个模块中的 1 个，而 A2S 能生成全部 6 个，表明在结构合理设计的前提下，大模型智能体能够在既有模拟器中构建微架构模型。

---

## 179. Capacity Limits of Embodied Communication via Coherent Sensing

**arXiv ID:** 2612.45809 | [PDF](https://arxiv.org/pdf/2612.45809v1)

**作者:** Runxin Zhang `[一作]` (The University of Hong Kong), Yulin Shao `[通讯]` (The University of Hong Kong)

**关键词:** `Information Theory` `Optimization` `Physics Related`

本文建立了一套关于具身通信容量极限的几何信息论理论。具身通信是一种智能体将消息编码于其物理状态之中、接收方则通过感知加以恢复的范式。在远场单基地感知条件下，回波的幅度与相位之间存在内在耦合，由此产生一族反平方螺旋（InSS）高斯信道：其标量信号集被约束在一维曲线上，但在噪声尺度下其有效几何结构可以变为二维。作者建立了刻画这一维度转变的联合容量缩放律，并证明：当且仅当相位缠绕速率的增长快于经噪声归一化的回波幅度时，相对于相应自由相位圆环区域的容量差距才会消失。在临界尺度上，本文提出了一种基于熵的有效面积概念，它决定了精确的容量差距以及渐近达到容量的输入分布的唯一弱极限。这些容量律被证明可以推广到更广泛的一类螺旋信道，而该几何框架进一步揭示了阵列感知如何解锁物理状态所携带的额外信息，从而为将物理动作与感知共同作为通信资源加以利用提供了信息论基础。

---

## 180. Compile, Don't Render: Direct Code-to-Video Generation Without 3D Proxy

**arXiv ID:** 2612.45812 | [PDF](https://arxiv.org/pdf/2612.45812v1)

**作者:** Yanwei Huang `[一作]` (KlingAI Research), Yuanxing Zhang `[通讯]` (KlingAI Research)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Transformer` `Diffusion model` `Auto Encoder` `Video`

可执行的三维场景程序（如 Blender 和 Three.js）为视频生成中控制物体运动轨迹、三维遮挡、相机运动和多镜头切换提供了精确且可编辑的手段，但现有的代码到视频生成流程依赖缓慢的代理渲染步骤——由三维引擎渲染出代理视频，再由视频 VAE 将其编码为参考 token——从而带来沉重的渲染开销以及合成代理与真实视频之间的差距。为解决这一问题，本文提出了 PROFIT，一种无代理的代码到视频生成范式，它在推理阶段去除了外部三维渲染和参考 VAE 编码，同时保持视频 DiT 冻结不变。PROFIT 不渲染像素，而是将三维场景代码编译为逐帧的几何信息、场景属性和三维地面网格，并通过一个三维编码器将其直接映射到主干网络的参考潜空间中；此外，在真实视频上进行端到端微调，进一步使预测的潜变量适配冻结的 DiT，从而提升轨迹精度、场景结构和视觉美感。在推理阶段，PROFIT 相比无纹理三维代理将条件编码加速 42–240 倍，端到端生成加速 1.11–1.57 倍（与早期步注入结合时最高可达 1.96–2.12 倍）。在两种视频主干网络上，PROFIT 在组合性、三维物理、轨迹和多镜头视频基准上均持续优于原生生成方式，其中包括在 Physion 上物体边界框重叠度高出至多 3.2 倍，以及与三维代理的 DINO 相似度提升 +0.174，同时在运动对齐和视觉质量上达到或超过渲染的三维代理。

---

## 181. World Models as Version Spaces: Safe Tool Use under Hidden Rules

**arXiv ID:** 2612.45800 | [PDF](https://arxiv.org/pdf/2612.45800v1)

**作者:** Yi Xu `[一作]` (University of New South Wales), Xin Cao `[通讯]` (University of New South Wales)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Optimization` `Reinforcement Learning from Human Feedback` `Agentic AI` `Flow-based Model` `World Model`

配备世界模型的智能体使用工具时，能够在执行前预判行动后果并进行规划，但相同的接口与相似的观测背后可能隐藏着不同的底层执行规则，使得同一份规划在某一部署环境中是安全的，而在另一环境中却并不安全，并可能带来重规划也无法挽回的不可逆错误。为解决这一问题，作者提出了 VERSA——一种维护"版本空间"的世界模型，该版本空间由在现有证据下仍然可信的执行规则构成；它通过条件流匹配学习规则的联合后验，并借助所学得的规则条件化转移模型来预测规划的后果。VERSA 利用这些预测在风险约束下选择规划方案，并判断在执行前获取更多信息是否值得。作者推导出了执行风险与进一步信息价值的理论上界，刻画了在无需完全识别部署规则的情况下即可实现近最优决策的条件。实证评估表明，VERSA 在隐藏规则的环境中取得了更优的任务性能与执行安全性。

---

## 182. Voltage-Only Tic-Toc Switching: Micromagnetic Simulations of a Dual-Free-Layer SAF-MTJ

**arXiv ID:** 2612.45794 | [PDF](https://arxiv.org/pdf/2612.45794v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Hardware Architecture` `Physics Related`

为解决传统电流驱动型磁随机存储器（MRAM）中写入电流密度过高及焦耳发热等问题，本文通过微磁模拟研究了一种仅用电压驱动的Tic-Toc开关方案，用于实现高密度、低功耗的非易失性存储器，所研究器件为具有双自由层合成反铁磁结构的垂直磁隧道结（SAF-MTJ）。所提出的开关机制将压控磁各向异性（VCMA）与压控交换耦合（VCEC）相结合，在双极电压脉冲序列作用下诱导两个自由层依次翻转，其中各脉冲共同调制第一自由层（FL1）的垂直磁各向异性（PMA）以及FL1与第二自由层（FL2）之间的层间交换耦合（IEC）。模拟结果表明，VCMA与VCEC的协同作用可实现两个自由层的顺序切换，无需施加任何外磁场或自旋极化写入电流，为非易失性SAF-MTJ存储器设计提供了一种颇具前景的途径。

---

## 183. BaseQuant: High-Fidelity Quantisation for Local LLM Inference

**arXiv ID:** 2612.45785 | [PDF](https://arxiv.org/pdf/2612.45785v1)

**作者:** Fabian Waschkowski `[一作]` (Base Compute), Lukas Wesemann `[通讯]` (Base Compute)

**关键词:** `Computation and Language` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Agentic AI` `Text`

在资源受限的硬件上进行大语言模型的本地推理依赖于量化，然而任何量化模型都会偏离其全精度版本，而在智能体式（agentic）使用场景中，这些偏差会在多个步骤中不断累积放大。BaseQuant 通过构建在任意给定文件体积下与全精度模型差异最小的量化模型来解决这一问题：它为每个张量分配最优的数据格式，采用 K-量化与 i-量化方案，利用重要性矩阵和 GPTQ 校准舍入，并从模型部署时实际遇到的数据分布中抽取校准数据。作者已发布七款稠密模型与混合专家模型的 BaseQuant 版本，每款均提供用于 BaseRT 的 .base 打包格式以及用于 llama.cpp 的 GGUF 格式。对于所发布的模型，BaseQuant 与全精度模型之间的 KL 散度低于任何参考量化方案；例如在推荐的 Medium 体积下，Gemma 4 E4B-it 的 KL 散度降低了 81%，Bienenelfe-Mini 降低了 69%，Qwen4-35B-A3B 与 Qwen3.8-27B 均降低了 15%。

---

## 184. When Must a Robot Plan Change? Safety Judgements and Action Changes in Language Models

**arXiv ID:** 2612.45801 | [PDF](https://arxiv.org/pdf/2612.45801v1)

**作者:** Shrish Choudhary `[一作]` `[通讯]` (Massachusetts Institute of Technology), Shrish Choudhary (Massachusetts Institute of Technology)

**关键词:** `Robotics` `Safty and Privacy` `Robotic Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

用于机器人动作规划的语言模型通常在仅在单一危险事实上有所差异的任务对上进行评估，但此类基准可能在两个方面产生误导：规划器可以通过在任务的每个版本中都采取相同的预防措施来"通过"测试，也可能正确识别出危险却仍然选择危险的动作。作者在一项针对 GPT-6 Luna 和 GPT-6.2 Sol 的两项受控文本研究中测量了这两种效应。在第一项研究中，他们为 39 对配对规划问题枚举了安全方案，发现只有八对确实需要不同的方案；在其余 31 对中，单个方案即可安全地完成两个版本，这意味着以方案变化为指标进行统计会奖励那些本就不必要的变化。两个模型都解决了全部八对必须改变方案的题目。在第二项研究中，模型必须在得知两种可能状态中哪一种是真实状态之前先选择一个动作；在 64 个此类决策中，有 26 个的最优答案落在两种单状态最优解之外。要求模型给出显式的安全表并应用确定性选择规则后，两个模型的主要违规次数均未改变，而对 Luna 而言，该规则消除了两次违规却引入了另外两次。在四种呈现方式中，与一张完全正确的安全表一同做出的 13 个不安全选择里有五个与该表相矛盾。作者主张，分别报告可行动作、最终选择和弃答（推迟决策）能够揭示哪些错误可以通过简单的一致性检查加以纠正，哪些则不能。

---

## 185. EmbleMR: Gaze-Gesture Multimodal Interaction with Real-World Objects in Mixed Reality

**arXiv ID:** 2612.45946 | [PDF](https://arxiv.org/pdf/2612.45946v1)

**作者:** Gangtae Park `[一作]` (Korea Advanced Institute of Science and Technology), Ian Oakley `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Human-Computer Interaction` `Multimodality`

本文针对混合现实（MR）中以物体为中心的交互仍主要依赖锚定于物体的图形用户界面（GUI）和语音指令、而头戴式显示设备却可持续感知视线、头部、手部及周围环境这一局限展开研究。作者提出了EmbleMR，一种视线-手势多模态交互技术：由视线选择目标物体，由手势指定具体动作。作者开展了一项手势引导研究，为11个指代对象推导出用户自定义的手势词汇表，并在Android XR平台上实现了一套开源技术流程，支持其中具有代表性的7个手势。在一项将EmbleMR与基于GUI和基于语音的基线方法进行对比的用户研究中，EmbleMR在整体上速度最快，且从未显著慢于GUI方法。然而，主观用户体验因动作类型而异：对于涉及后续操作或多目标的任务，手势更受青睐；对于简单的单步任务，GUI更受偏好；而对于开放式查询，语音+视线组合更受偏好。作者利用这些定量与定性结果，推导出面向MR中以物体为中心交互的设计准则。

---

## 186. LongcheerVLA-1: Gaze-Regularized Cross-Tower Conditioning for Vision-Language-Action Pretraining

**arXiv ID:** 2612.45830 | [PDF](https://arxiv.org/pdf/2612.45830v1)

**作者:** Guozhong Luo `[一作]`, Lihui Cheng `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Knowledge Distillation` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Flow-based Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

执行单一指令的机器人在抓取、搬运和放置物体的过程中可能需要跟踪不同的空间关系，这促使我们开发了 LongcheerVLA-1——一个将逐层跨塔条件化与任务提示引导的注视监督相结合的视觉-语言-动作模型。在该架构中，视觉-语言骨干网络的八个全注意力层各自将来自观测前缀的键和值提供给流匹配动作专家中对应的模块。注视教师模型在带有区域标注的机器人演示数据上训练，针对选定帧：给定同一帧，抓取提示引导教师模型关注夹爪尖端与物体，而放置提示则额外将目标位置纳入关注范围。教师模型离线生成热力图，用于在训练期间监督骨干网络的文本到视觉注意力，但推理阶段无需注视教师模型。该模型在 13,284 小时的人类与机器人演示数据上进行预训练，随后在两个仿真基准上分别微调。LongcheerVLA-1 在 LIBERO 上取得 98.30% 的平均成功率，在 RoboCasa Panda 上取得 68.2%，分别超过已发表的 π₀.₅ 结果 1.45 和 6.1 个百分点。在 LIBERO 四个子套件中，提升幅度最大的是 LIBERO-10，其策略在长时程任务上达到 95.8% 的成功率，而 π₀.₅ 为 92.4%。预训练模型权重已公开发布。

---

## 187. Why Do LLM Guardrails Overturn Correct Decisions? Diagnosing and Repairing Late-Layer Errors

**arXiv ID:** 2612.45942 | [PDF](https://arxiv.org/pdf/2612.45942v1)

**作者:** Lijia Lv `[一作]` (Institute of Information Engineering, Chinese Academy of Sciences), Songlin Hu `[通讯]` (Institute of Information Engineering, Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了基于大语言模型的安全护栏中存在的"末层决策不稳定"现象，即护栏在中间层已正确识别出风险，却最终给出错误的决策。作者识别出该不稳定性的两种形式：持续反转，即较深层层推翻了正确判断并将该反转维持至最后一层；以及误差放大，即较深层层将已有错误进一步放大。在所测试的全部十种护栏中均观察到持续反转现象，其中七种存在误差放大现象。进一步分析表明，纠正某个标签并不一定能恢复原有的决策过程。为解决这一问题，作者提出了末层残差修复方法（LRR），该方法从原始文本与改写文本构成的样本对中学习稳定的风险指示信号，并在推理阶段仅使用当前输入，在保持护栏参数冻结的情况下通过单次前向传播修正最终决策。在十种护栏、十类数据源构成的9,950个样本对（其中仅扰动文本被误分类）上的评估显示，在零阈值下LRR能在91.75%的样本对中将两段文本均正确分类，在校准以限制假阳性后为63.87%，显著优于最强基线方法的32.28%和31.02%，而平均每次决策仅增加1.42毫秒的开销。作者据此得出结论：护栏的稳定性既取决于对风险的识别，也取决于较深层层利用该信息的有效性。

---

## 188. Does Looping Really Reduce Chain-of-Thought Length in Reasoning LLMs?

**arXiv ID:** 2612.45939 | [PDF](https://arxiv.org/pdf/2612.45939v1)

**作者:** Xiaoyang Chen `[一作]` (University of Science and Technology of China), Yu Cheng `[通讯]` (Nanyang Technological University)

**关键词:** `Computation and Language` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Chain-of-Thought` `Text`

本文考察了循环Transformer（Looped Transformers）中的参数复用——即对每个token重复应用一组共享的层结构——本身是否是近期循环式大语言模型中报告的高准确率与更简短思维链（CoT）回复的真正原因。作者在统一的长CoT监督微调设置下，使用六个开放权重模型，将权重绑定（Shared）的预训练循环模型与其权重非绑定（Expanded）的对应模型进行对比，并在标准骨干网络上评估了原始（Vanilla）、共享循环（Shared-loop）与非绑定（Growth）三种变体。与"参数复用会缩短CoT"这一普遍直觉相反，分析发现仅靠参数复用并未带来准确率提升或CoT缩短：在严格匹配每token计算量的条件下，非绑定模型在所有对比组合中的准确率均优于共享模型，整体回复更短，并且在匹配EOS终止的公共正确轨迹上，其缩短效果与共享模型相当甚至更优。进一步分析表明，计算规模的扩展之所以能降低平均CoT长度，主要是准确率提升的副产品——较长的错误尝试转变为更简短的正确解答，同时在匹配的公共正确轨迹上也带来了较小幅度的缩短。作者据此得出结论：参数复用本身除节省内存外并未带来可观测的收益，循环机制是一种内存高效的实现方式，其更高准确率与更短CoT源于计算规模的扩展，而非参数复用本身。

---

## 189. Inference-Centric Semantic Communication for Foundation-Model-Assisted Wireless Inference

**arXiv ID:** 2612.45920 | [PDF](https://arxiv.org/pdf/2612.45920v1)

**作者:** Long Tan Le `[一作]` (The University of Sydney), Nguyen H. Tran `[通讯]` (The University of Sydney)

**关键词:** `Information Theory` `Classification` `Object Detection` `Optimization` `Representation Learning` `Anomaly Detection` `Autonomous Driving` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Image` `Text` `Multimodality` `Time Series`

现有的无线语义通信框架大多以重建为导向，需要在接收端获取完整的源表示才能执行任务，这在严格的时延、功耗与可靠性约束下造成了不必要的开销，并且未能充分利用配备预训练基础模型、能够基于部分观测进行推理的AI原生接收机。为解决这一问题，作者提出了INFERCOM——一种以推理为中心的语义通信框架，其中发送端将每个"源—提示"对编码为紧凑的语义—依据—置信度（SRC）载荷，显式暴露决策关键的语义线索、面向提示的依据以及发送端不确定性，从而与接收端基础模型的推理过程相契合。该框架被建模为一个双层优化问题：上层学习面向基础模型驱动推理的紧凑SRC表示，下层在误块率、时延和功率约束下优化编码速率、调制方式与发射功率。作者从理论上证明，基础模型先验在Wyner–Ziv意义上扩大了接收端的可解码类别范围，从而降低了达到目标任务失真所需的有效传输速率；同时，作者采用split conformal prediction（分裂式共形预测）作为输出层面的可靠性保障层，用于量化超出物理层误块率的推理不确定性。在视觉问答、车辆感知和工业故障诊断上的实验表明，INFERCOM在满足可靠性要求的同时，相较于传统基线实现了更高的每比特任务效用。

---

## 190. PREVENT: Preventing Premature Handoff in Service Agents

**arXiv ID:** 2612.45922 | [PDF](https://arxiv.org/pdf/2612.45922v1)

**作者:** Minseong Hwang `[一作]` (Seoul National University), Seung-won Hwang `[通讯]` (Seoul National University)

**关键词:** `Computation and Language` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Sequential` `Benchmark`

大型语言模型智能体日益承担起客户服务请求的处理工作，但它们往往在未先核查用户的原始请求（方案A）能否被修改为智能体本可通过向用户提问或查询记录而发现的替代方案（方案B）的情况下就转交给人工，从而错失了无需人工干预即可解决问题的机会。现有基准并未评估智能体能否通过发现方案B来避免过早转交，因为它们要求用户主动提供揭示方案B的信息；在τ²-bench中，约三分之一的航空和零售任务甚至无法评估过早转交。为填补这一空白，作者提出了PREVENT-Bench，该基准重新利用τ²-bench，要求智能体主动获取方案B所需的信息；在这一更严格的评估下，Qwen3.5-9B的请求解决率从τ²-bench上的84%降至22%。由于可用于训练的成功轨迹稀少，且对话层面的奖励无法定位导致过早转交的具体轮次，作者提出了PREVENT-Hint训练方法：在失败对话的过早决策轮次进行分支，并给出鼓励先收集信息的提示，进而利用奖励差异与提示引导的自蒸馏进行学习。PREVENT-Hint将平均pass^k从0.8提升至41.8，优于GRPO的27.2，同时减少了过早转交并保持了在原始τ²-bench上的性能，且在两个域外基准上也取得了高于基线的分数。

---

## 191. The Closed-World Fallacy in User Simulation: What Chat-Only Evaluation Misses

**arXiv ID:** 2612.45938 | [PDF](https://arxiv.org/pdf/2612.45938v1)

**作者:** Michael Iannelli `[一作]` (Scrunch AI), Alan Ai `[通讯]` (Scrunch AI)

**关键词:** `Information Retrieval` `Data-Centric Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Sequential` `Benchmark`

会话式人工智能研究中的模拟用户通常仅依据其在聊天界面内的行为进行评估，然而聊天会话往往只是一个更大任务的组成部分，该任务还延伸至网页搜索与网站访问。作者将"任务随聊天结束"这一假设称为"封闭世界谬误"，并通过一个知情同意的小组进行检验，将其助手的对话与真实网络活动相关联。结果表明，人们在聊天之外仍继续行动：在41%的留出聊天退出事件后的一天内，他们针对同一任务进行了搜索；而在他们未发送消息的时段，其关联的搜索与零售商访问次数比安慰剂基线高出12.0个百分点。两个被提示以模拟这些用户的大语言模型严重高估了此类行为，在原始提示下于超过90%的退出事件后进行搜索，且两者对人们下一步行动的预测均不如简单的基率。在修订提示后，其中一个模型在仅以聊天评分时与基率持平，但一旦将搜索行为纳入评分，每次退出便落后0.28纳特，这表明仅基于聊天的评估可能掩盖此类误差。提供每位用户先前的行为历史是关键改进：获得该历史的模型优于所有基线；当作者随机打乱人们在聊天之外的行为时，纳入历史的适当评分能够检测到这一扰动，而三种不具备该历史的真实性检测器几乎未能察觉。本文提供了一份用于在聊天边界之外验证模拟器的检查清单。

---

## 192. PanGlyph: Expanding VLMs to the long tail of writing systems

**arXiv ID:** 2612.45915 | [PDF](https://arxiv.org/pdf/2612.45915v1)

**作者:** Raphael Merx `[一作]` (Google Research), Raj Dabre `[通讯]` (Google Research)

**关键词:** `Computation and Language` `Recognition` `Data Synthesis` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

视觉-语言模型通常仅在少数几种文字系统上表现良好，而OCR评测也很少超出拉丁文和中文的范围，导致世界上大多数文字系统缺乏充分覆盖。为弥补这一空白，作者提出了WOCR——一个语言平行的OCR基准，涵盖63种语言和25种文字系统，并提出了一套训练方案，可将视觉-语言模型扩展到25种文字系统，同时提升其阅读包含密集文本、形变或其他瑕疵的困难页面的能力。该方案包括：在新文字的合成页面上对视觉编码器和语言模型进行微调；通过强化学习单独训练模型以调用一个可对图像进行旋转、裁剪和增强的工具；随后对两个所得模型的权重取平均，以同时保留两种能力。将该方法应用于Gemma 4时，其在WOCR非拉丁文子集上的字符准确率从86.8%提升至95.9%，达到与Gemini-3.8-Flash相当的水平，并使真实文档页面的工具辅助阅读能力提升8个百分点。作者报告称，这些增益可泛化到低资源文字的真实文档、更小的模型以及不同的模型家族。

---

## 193. Real Returns, Misleading Lessons: Experience Mirage in Financial LLM Agents

**arXiv ID:** 2612.45911 | [PDF](https://arxiv.org/pdf/2612.45911v1)

**作者:** Yuxuan Zhao `[一作]` (Hong Kong University of Science and Technology), Sijia Chen `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text` `Time Series` `Finance Related`

本文识别出金融大语言模型（LLM）智能体中一种被称为"经验幻觉"（experience mirage）的现象，即即便是真实的交易经验也可能为未来决策提供不可靠甚至有害的指导。作者通过跨越多个年度的评估，涵盖六种记忆方法、三种大语言模型和三个市场数据集，并将统计分析与受控干预相结合，证明该问题产生于两个阶段：记忆形成与记忆复用。在记忆形成阶段，交易收益将市场波动与智能体自身的操作混为一谈，导致智能体错误地将某次盈利的再平衡记忆为一次成功，而该操作实际上表现不及被动持有策略。在记忆复用阶段，从某笔优于其参照基准的交易中提炼出的经验教训，反而可能 paradoxically 降低下一次决策的净收益，即便智能体能够获取当前市场状况和过往复用结果。受控实验表明，当应用经验的规则清晰明确或可从充足样例中学习时，模型能够准确选择有用的经验；但在真实市场环境中，即便智能体明确陈述了复用条件并尝试验证情境匹配，它们仍难以判断哪些经验有利于当前决策。此外，更强的推理能力并不总能提升收益——它有时能规避有害选择，但也可能因错失更具盈利潜力的机会而降低收益。作者得出结论：可靠的金融记忆既需要正确评估过往行为，也需要准确判断这些行为的经验教训能否迁移至当前决策，并已公开发布其源代码。

---

## 194. Realtime-Venus-Omni-1.5: Faster Responses, Enhanced Streaming Understanding, and Native Tool Use in Full-Duplex Interaction

**arXiv ID:** 2612.45903 | [PDF](https://arxiv.org/pdf/2612.45903v1)

**作者:** Enzhi Zhou `[一作]`, Yuanchun Shi `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Optimization` `Data-Centric Learning` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Audio` `Video` `Text` `Multimodality` `Benchmark`

全双工多模态模型可使用户与助手同时说和听，但作者此前的模型 Realtime-Venus-Omni 存在交互延迟问题：一秒的输入分块、每次工具调用请求都要以自然语言形式委派给后端，以及视频帧到达与采样之间的延迟，同时在流式视听理解方面也存在不足，例如回忆先前的声音、定时提醒以及区分附和与打断。Realtime-Venus-Omni-1.5 是一个 9B 模型，保留了前身的双循环架构，通过将这些改进来解决上述问题：把输入分块从 1 秒缩短至 500 毫秒，使语音合成与话轮切换决策同步，并引入原生工具调用，让前端可直接调用可用工具而无需额外一轮后端推理；在系统层面，OmniBus 优化了传输，以及时递送视听输入。训练框架包括一个统一的数据流水线，涵盖离线、流式与主动式问答、全双工对话以及异步任务委派，并采用双工状态转移学习（Duplex-STL）来教会模型何时说话、继续或让出话轮，以及 OmniStream 记忆机制，它通过独立保留音频与视觉 token 来扩展视觉驱动的记忆。在 Full-Duplex-Bench v1 上，该模型将平均话轮切换延迟从前身的 1.87 秒降至 0.82 秒；在 Full-Duplex-Bench v3 上，它在所评测的开源模型中排名第一，流式语音下的工具使用 Pass@1 达 69.0%。此外，Realtime-Venus-Omni-1.5 在八项视频理解基准中的七项上优于 Qwen3-Omni，并在全部五项在线视频交互基准上优于 GPT-Realtime-2。

---

## 195. First-Order Methods for Multiuser MISO Sum-Rate Maximization: Part II---Ergodic Rate Maximization, Extrapolation and Utility Maximization

**arXiv ID:** 2612.45902 | [PDF](https://arxiv.org/pdf/2612.45902v1)

**作者:** Mingjie Shao `[一作]`, Meng Xu `[通讯]`

**关键词:** `Information Theory` `Optimization`

本文为一项两部分研究的第二部分，将针对多用户MISO系统和速率最大化的WMMSE及基于梯度的方法分析框架拓展至另外三个问题。首先，研究遍历和速率最大化问题，由于遍历速率通常缺乏可解的表达式，作者基于一个简单的"长期"信干噪比公式推导出遍历速率近似，并证明在复圆高斯信道下该近似与遍历速率的误差不超过0.83比特，从而使所得的近似遍历和速率问题可由第一部分建立的框架加以处理。其次，通过将基于WMMSE的方法族解释为一种二次广义梯度方案，作者借鉴外推梯度方法的思路引入外推技术以加速收敛，数值实验报告了令人鼓舞的结果。第三，研究了速率效用最大化问题，并引入基于线搜索的改进以修复原始WMMSE中的一个技术漏洞，同时给出了收敛性分析作为支撑。

---

## 196. Minimum Degree Orderings in Linear Space and Conditionally Optimal Time

**arXiv ID:** 2612.45897 | [PDF](https://arxiv.org/pdf/2612.45897v1)

**作者:** Richard Samuelson `[一作]` (University of Florida), James Fairbanks `[通讯]` (University of Florida)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization`

本文研究了最小度算法，这是用于乔列斯基分解的稀疏对称矩阵排序方法中最古老的方法之一。Heggernes、Eisenstat、Kumfert 和 Pothen 的早期工作表明，标准实现需要 O(n²m) 的时间和 O(m + n) 的空间，而 Cummings、Fahrbach 和 Fatehpuria 后来以 O(n²) 的空间为代价实现了 O(nm) 的时间，并证明了在强指数时间假设（SETH）下 O(nm) 的时间界是条件最优的。本文作者以 O(nm) 的时间和 O(m + n) 的空间实现了最小度算法，从而在时间和空间上均达到了与 Amestoy、Davis 和 Duff 提出的近似最小度（AMD）算法相同的渐进复杂度。针对一种最小外部度变体的实验结果表明，新实现的运行速度快于 AMD，同时计算出的排序质量相近。

---

## 197. Global Virtual Node-Enhanced Graph Neural Networks for AC Power Flow Prediction

**arXiv ID:** 2612.45963 | [PDF](https://arxiv.org/pdf/2612.45963v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Optimization` `Graph Neural Network` `Graph` `Physics Related`

本文研究了交流潮流逆雅可比矩阵通常为稠密矩阵所带来的挑战，即功率注入会影响超出局部图神经网络（GNN）有限感受野的电压状态。作者针对局部输入相同但参考电压不同的运行场景，推导了平均绝对预测误差的条件下界，从而确立了纯局部架构的理论极限。为克服这一局限，他们提出了全局虚拟节点（GVN）增强的GNN框架，将边感知局部消息传递与系统级信息交换相结合，其中单个GVN在所有物理母线之间建立两跳通信路径，同时保留电气支路特性。在IEEE 14母线和39母线系统上的仿真结果表明，GVN增强显著降低了预测误差，并降低了误差对消息传递深度的敏感性。具体而言，对于两个系统中的每一个电压状态预测目标，所评估GVN模型中的最高平均绝对误差（MAE）均低于基线模型中的最低MAE。基于验证损失选出的五层GVN模型，相较于七层和九层基线模型，分别将PQ母线电压相角MAE降低了30.08%和70.19%，同时降低了有功和无功注入的平均绝对偏差，表明在减少消息传递层数的情况下物理一致性得到提升。

---

## 198. Fast Algebraic Uniform Design and Data-Driven Inverse-Response Double Sampling for Tetrapeptide and Pentapeptide Property Prediction

**arXiv ID:** 2612.45901 | [PDF](https://arxiv.org/pdf/2612.45901v1)

**作者:** Haojin Zhou `[一作]` (Guangzhou Women and Children Medical Center), Jiaqi Wang `[通讯]` (The University of Hong Kong)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Data-Centric Learning` `Drug Discovery` `Transformer` `Sequential` `Biomedical Data`

本研究针对在庞大序列库中预测肽段理化性质的难题，将所有肽段整体视为嵌入拓扑几何空间中的理化性质空间，并在均匀实验设计（UD）嵌入的机器学习框架下展开工作。作者对一次性UD流程（UD-AI-Peptide）进行了审查与改进，用于四肽和五肽的性质预测，识别出三个规模化瓶颈：输入空间的UD对稀有响应尾部表征不足（例如五肽中AP>2.3仅占0.45%）、GenUD的复杂度为O(n²s)且可能产生重复序列（当n=16,000时重复数最高达766条），以及作为参考的Transformer存在实现问题，限制了尾部外推能力。为克服这些问题，作者提出了亚50毫秒的无重复构造器（Fast-Algebraic-OA、Fast-GGLP-CF、Fast-O(1)-DD-CE），在s=4、n=16,000时其差异度低于GenUD，并能在26毫秒内构造出s=5时精确的强度3 OA(n, 5, 20, 3)设计。他们证明了包含D1的扭曲分位数双采样设计具有渐近加权均方误差最优性，该设计在四肽AP预测上与一次性GenUD-3000相当，但模拟次数减少33%，pI悬崖处的RMSE降低61%–73%；在320万条五肽上，尾部RMSE在n=3,200时降低30.6%，在n=4,800时降低41.4%。幂律学习曲线表明，仅需0.99%的四肽（n=1,590）和0.094%的五肽（n=3,021）即可使AP的MSE分别达到≤0.0049和0.0040；对全序列空间的聚类分析揭示了一种探索—预测二元性：一次性UD能够恢复聚类占比（ARI=0.960–0.972），而双采样则使极端簇的富集程度提高1.4–2.25倍。

---

## 199. Domain-Specific Attacks are Necessary for Measuring Agent Robustness

**arXiv ID:** 2612.45896 | [PDF](https://arxiv.org/pdf/2612.45896v1)

**作者:** Eman Maali `[一作]` (Imperial College London), Matthew Wicker `[通讯]` (Imperial College London)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

智能体（Agent）的鲁棒性通常借助通用型有害查询基准来评估，而智能体的能力则通过覆盖多样任务的基准得到更充分的评测；这一落差意味着攻击与评估都可能忽视真实部署场景所特有的威胁面。为此，本文提出了 CaveatBench——一个面向智能体商务的基准，其中大语言模型购物智能体需对相互竞争的商品列表进行排序并作出购买决策，既贴近真实场景，又允许对对抗威胁模型进行细粒度控制。作者提出了一种基于领域知识的评估策略：不去优化新的通用型攻击，而是应用商业场景中已有的攻击手法——即识别智能体视为合法性证据的信号，并通过协同的多个身份加以复制。系统性实验表明，即便最强的通用型攻击也仅在 31.7% 的目标查询中改变了购物智能体的商品排序，而领域特定策略的成功率高达 72.5%。此外，通用型攻击下 Gemma-3-12B 被认为比 Qwen2.5-1.5B 更鲁棒（10.1% 对 55.2%），但采用复制竞争对手商品列表的协同店铺攻击后，这一排序发生反转（72.5% 对 60.2%）。作者还证明，在平台配合的情况下，攻击者可在 81.5% 的运行中诱使智能体从欺诈团伙处购买，并将对诚信卖家的购买率从 93.2% 降至 16.8%，最后讨论了如何把这种领域特定的评估方法推广到商务之外的场景。

---

## 200. XFaaS: Cost- and Latency-Aware Placement and Fusion of FaaS Workflows across Public Clouds

**arXiv ID:** 2612.45959 | [PDF](https://arxiv.org/pdf/2612.45959v1)

**作者:** Varad Kulkarni `[一作]` (Indian Institute of Science), Yogesh Simmhan `[通讯]` (Indian Institute of Science)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Graph` `Benchmark`

函数即服务（FaaS）简化了云应用的部署与弹性执行，但各服务商专有的函数与工作流接口限制了其在公有云之间的可移植性，而函数执行方式、工作流编排、负载大小限制以及计费模式上的差异，使得确定工作流函数应在何处执行并非易事。作者提出了 XFaaS 系统，该系统可将服务商无关的 FaaS 工作流编译为各服务商原生的子工作流，并自动生成跨云执行所需的包装器、队列和连接器函数。XFaaS 将工作流建模为一系列有序的、可行的有向无环图（DAG）片段，并采用动态规划算法在 O(NK²) 时间内为 N 个片段在 K 个服务商-区域部署目标上找到最小延迟的放置方案；此外还提出了预算感知的动态规划方法，以在 O(N²K²T) 时间内联合选择可行的函数融合方案与放置方案。该系统基于 AWS Lambda 与 Step Functions 以及 Azure Functions 与 Durable Functions 实现，并在两个云服务商的五个区域上使用四个 XFBench 工作流进行了评估，涵盖 283 种配置，涉及负载大小、静态请求速率、动态请求轨迹、放置备选方案、融合选择以及规划器扩展性实验。与仅做放置规划的动态规划基线相比，联合的融合与放置方案可将端到端延迟降低最多约 82.5%，将建模的每次调用成本降低最多约 99.9%，在所测试的融合配置中平均分别降低约 55% 和 48%。作者还指出，XFaaS 的抽象为新兴的量子-经典混合工作流和智能体式 FaaS 工作流提供了可扩展的基础。

---

## 201. Screening tables as supervision: a contemporary reaction benchmark and data-efficient condition recommendation

**arXiv ID:** 2612.45937 | [PDF](https://arxiv.org/pdf/2612.45937v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Recommendation System` `Data-Centric Learning` `Drug Discovery` `Large Language Model` `Text` `Tabular` `Biomedical Data` `Benchmark`

本文关注有机化学中筛选表格（screening tables）长期未被充分利用这一问题——即在固定转化条件下对竞争性反应条件进行结构化比较（包括零产率的失败结果）——并将其作为AI驱动化学预测的监督信号来源。作者提出了RxnScope，这是一个完全由2026年发表的期刊文章重构而成的四任务基准，将反应与其对应的筛选表格关联起来，涵盖原子对应、产物预测、逆合成以及条件推荐四项任务。评估结果表明，尽管领先模型在结构约束下的原子对应任务上已基本能够较好完成，但产物预测、逆合成和条件推荐仍是有待解决的重大挑战。为充分利用筛选表格中的经验性对比信息，作者开发了SCORank方法，将条件推荐建模为在开放式候选列表上的上下文排序，而非依赖固定的试剂词表。在开放权重模型上，作者报告称筛选监督的作用超过参数规模，使一个紧凑模型在前三个推荐结果的准确率上可与专有前沿模型相当，并在准确性和覆盖度两方面优于专用预测器，这表明筛选表格使文献中的实验优先级变得可直接学习，并为化学发现指向了一种数据高效的范式。

---

## 202. Rethinking Maintainability Evaluation for Agent-Generated Code: A Multi-Role, Multi-Maintainer Framework

**arXiv ID:** 2612.45894 | [PDF](https://arxiv.org/pdf/2612.45894v1)

**作者:** Mo Chi `[一作]` (Hong Kong University of Science and Technology), Jia Li `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Software Engineering` `AI Code Assistant` `Explainability and Interpretability` `Large Language Model` `Agentic AI` `Text` `Benchmark`

智能体生成的代码往往只是后续开发工作的起点，然而现有的可维护性基准通常只衡量单一的下游活动，并允许智能体在自身产出的基础上继续工作，从而将工件与工作者混为一谈。为了解开这些因素，作者提出了一个多角色、多维护者的评估框架，并将其实例化为 CarryBench：由九个生产者模型在 Python、Go、Rust 和 C++ 四种语言中编写仓库规模的程序，涵盖 13 个案例，其冻结输出在三种维护需求——可分析性、可复用性和可测试性——上接受评估，每种需求均被操作化为在三种固定维护者画像下的针对性下游任务。具体而言，由观察者仅依据源码预测行为以评估可分析性，由消费者构建者构造新的用途以评估可复用性，由测试者编写黑盒测试套件以评估可测试性，同时在同一源码上以静态的模块化程度作为传统代理指标进行度量。作者报告称，各维护者之间的排名在可复用性上最为一致，而在可分析性和可测试性上一致性较低，且不同的下游结果会产生不同的生产者排序。系统的案例内分析表明，较高的状态内聚性未必意味着更轻松的下游工作；对预先设定的源码特征块进行消融实验，揭示出词汇组织、可观察的入口到结果路径以及行为局部性等特征与下游表现之间存在条件性关联，且这些关联因维护需求和维护者画像而异。CarryBench 并不将各项结果合并为一个通用分数，而是将可维护性报告为：固定的下游工作者在冻结工件上执行指定后续任务时所体验到的难度，从而给出基于可执行任务的、按需求和按画像划分的结果，以及源码层面的关联分析。

---

## 203. MedRule: Rethinking rule-based medical image analysis in the era of large language models

**arXiv ID:** 2612.45907 | [PDF](https://arxiv.org/pdf/2612.45907v1)

**作者:** Chulong Zhang `[一作]` (The Hong Kong Polytechnic University), Zhenyu Yang `[通讯]` (Duke Kunshan University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Neural Architecture Search` `Large Language Model` `Agentic AI` `Image` `Biomedical Data` `Computed Tomography` `Magnetic Resonance Imaging`

经典医学图像分类器通常基于一组固定的测量特征进行学习，而本研究探讨了大语言模型（LLM）能否转而自行设计测量方式，并生成可与现代神经网络相媲美的经典预测器。在所提出的MedRule框架中，智能体利用完整图像和类别标签，迭代地修改特征提取代码与统计分类器，最终生成的程序在推理阶段无需依赖LLM或神经网络特征提取器。作者在限定为5轮、12轮和50轮反馈的开发会话中，比较了开放式搜索与假设驱动搜索两种策略，并在评分前锁定了跨七个源队列和三个外部队列的190组预测集。在两项内部留出任务中，50轮开放式程序在皮肤镜黑色素瘤分类上取得0.882的AUROC，在胸部CT判断SARS-CoV-2 PCR阳性上取得0.770的AUROC，略高于从头训练的网络所取得的最高测试AUROC（分别为0.874和0.763），不过这些网络中最佳平均精确率在两项任务上均超过了相应程序。值得注意的是，即便是仅5轮的开放式程序，在全部七个源队列上的AUROC和AP也优于经开发集筛选的固定特征分类器；在外部胸部CT数据上，5轮开放式程序和假设驱动程序分别取得0.783和0.792的AUROC，而向心脏MRI的迁移效果较弱。作者据此认为，LLM能够设计出具有竞争力的经典预测器，同时为研究者提供明确、可解释的流程，用于比较颜色、空间结构和运动特征。

---

## 204. Steering Embeddings, Tilting Tokens: Reinforcement Learning for Continuous Diffusion Language Models

**arXiv ID:** 2612.45930 | [PDF](https://arxiv.org/pdf/2612.45930v1)

**作者:** Zhaoyu Zhu `[一作]` (University of Illinois at Urbana-Champaign), Ge Liu `[通讯]` (University of Illinois at Urbana-Champaign)

**关键词:** `Machine Learning` `Generation` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Diffusion model` `Text`

连续扩散语言模型（CDLM）的规模已扩展至数十亿参数，性能可与离散扩散模型相媲美，但针对此类模型的强化学习后训练仍在很大程度上未被探索。本文提出了奖励加权去噪（reward-weighted denoising），这是一种前向过程强化学习方法，它直接在由组相对奖励加权的、 freshly 加噪的 rollout 上训练 CDLM 去噪器，仅需完整的响应，无需评论网络（critic）、轨迹存储、对采样过程的反向传播以及难以处理的序列似然计算。由于 CDLM 从词元概率解码文本，同时通过其均值嵌入驱动去噪过程，同一奖励信号可以训练两种输出通路——词元 logits（经交叉熵）或均值嵌入（经平方误差）——作者表明，在非负权重下，这两种加权损失共享同一个最优去噪场，但会诱导出不同的局部几何结构：当相互竞争的词元嵌入彼此邻近时，平方误差可能削弱 logits 梯度，而交叉熵梯度仅取决于词元概率。作者进一步通过将 DiffusionNFT 扩展到两种输出空间，推导出了 Logit NFT 和 Embedding NFT。在 Sigma-3B 上，四种目标函数均将 GSM8K 准确率从 84.1% 提升至 90%–91%，将 HumanEval pass@1 从 55.7% 提升至 69%–74%；在每块 8 个引导步的设置下，它们在 GSM8K、KodCode、HumanEval 和 HumanEval+ 上均超过了 64 步的基础模型。在默认归一化方式下，训练词元 logits 在代码迁移以及少步无引导采样方面优于训练均值嵌入，不过等距目标和自归一化都基本弥合了代码迁移方面的差距。

---

## 205. A simple deterministic single exponential algorithm for CVP over $\ell_p$ for $1<p<\infty$

**arXiv ID:** 2612.45962 | [PDF](https://arxiv.org/pdf/2612.45962v1)

**作者:** Shashwat Agrawal `[一作]` (Indian Institute of Technology Delhi), Rajendra Kumar `[通讯]` (Indian Institute of Technology Delhi)

**关键词:** `Cryptography and Security` `Optimization` `Computational Efficiency`

本文针对R^m中n维格上的精确最近向量问题（CVP），在任意ℓ_p范数（1 < p < ∞）下，给出了一种确定性单指数时间算法。该算法本质上属于枚举型算法，通过在凸体内搜索一个稀疏子格来改进每次迭代中最近候选向量的选取，从而采用了Dadush和Kun（SODA 2013）提出的稀疏化技术。

---

## 206. ClaimPilot: An Agentic System for Auditable Healthcare Claims Anomaly Investigation

**arXiv ID:** 2612.45895 | [PDF](https://arxiv.org/pdf/2612.45895v1)

**作者:** Xiangyu Wen `[一作]` (North Carolina State University), Kaixiong Zhou `[通讯]` (North Carolina State University)

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Explainability and Interpretability` `Graph Neural Network` `Large Language Model` `Agentic AI` `Graph` `Text` `Time Series` `Biomedical Data` `Finance Related`

本文针对医疗保险理赔欺诈检测这一难题提出了ClaimPilot——一个面向异常Medicare理赔可审计调查的智能体系统。基于图的方法虽能刻画医疗实体间的关联关系，但缺乏交互式解释能力，未能整合计费统计、时间序列与政策文本，也难以揭示反复出现的欺诈模式。ClaimPilot基于公开的合成Medicare记录构建异质理赔图，运用AHEAD与GAD-NR识别异常实体，随后由大语言模型智能体协调四类本地解释工具：检测器归因、统计分析、时序分析以及政策模式映射。系统通过全局概念规则归纳反复出现的检测器行为，并借助跨视角分析检验互补证据是支持某一结论还是提示存在合理解释。通过自然语言对话，领域专家可查阅支撑记录与可视化结果、检验替代性解释并进行多轮调查迭代，系统最终将发现汇编为附有证据链接的报告，帮助专家解读异常并筛选出需进一步审查的理赔。

---

## 207. CRAFT-4D: An Evolution-Aware Benchmark for Rethinking What Makes Point Cloud Video Understanding Truly 4D

**arXiv ID:** 2612.45961 | [PDF](https://arxiv.org/pdf/2612.45961v1)

**作者:** Jingkun Yan `[一作]` (Dalian University of Technology), Yiming Guo `[通讯]` (University of Oxford)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Data-Centric Learning` `Diffusion model` `Contrastive Learning` `Point Cloud` `Video` `Benchmark`

本文针对以下问题展开研究：现有的4D点云数据集往往依据粗粒度语义或显著姿态来定义动作类别，使得模型无需显式建模动作随时间的演化即可取得良好表现；同时，当前依赖对比学习与掩码重建的自监督方法采用确定性目标，难以刻画多种合理的动作演化路径，且局部与全局运动结构之间高度耦合。为暴露上述不足，作者提出了CRAFT-4D，这是一个演化感知的基准，刻意考察时间手性、阶段顺序敏感性、细微的局部几何以及不断演变的人-物关系。作者进一步提出了M2M-Diff4D，一种基于扩散模型的由微至宏引导预训练框架：在去噪过程中，微观残差引导通过几何感知与运动一致的邻居来保持局部几何结构和运动连续性，而宏观残差引导则将词元聚类为语义-结构槽位，以吸引相关的动作部件，并借助罗什式分离约束维持非连贯槽位之间的间隔。实验表明，CRAFT-4D揭示了当前模型在粗粒度语义识别与演化感知判别之间存在的隐性差距，而M2M-Diff4D在多个多样化基准上均取得了优越性能，从而为真正的4D点云理解同时建立了一个更具诊断性的基准和一种生成式预训练范式。

---

## 208. Vernier3D: Beyond Human-Centric 3D Segmentation Toward Agent-Centric 3D Metrology

**arXiv ID:** 2612.45964 | [PDF](https://arxiv.org/pdf/2612.45964v1)

**作者:** Wentao Sun `[一作]` (University of Waterloo), Jonathan Li `[通讯]` (University of Waterloo)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Depth Estimation` `Computational Efficiency` `Explainability and Interpretability` `Vision Language Model` `Agentic AI` `Gaussian Splatting` `Image` `Point Cloud` `Multimodality` `Benchmark`

视觉-语言模型擅长推理，但在从二维视图进行厘米级精度的三维测量方面表现不佳。本文指出，经典三维分割工具优化的是面向人类的交叠指标（mIoU），而非智能体的消费方式，由此引发三类系统性失效：箱式与团块税（Box-and-Blob Tax）、1%离群值崩溃（伴随真实世界中mIoU与计量精度的脱耦），以及盲信执行。受人类借助可验证仪器实现度量精度的启发，作者提出了一种以智能体为中心的三维计量范式，并通过Vernier3D加以实现——这是一个免训练框架，将浮点剔除后的表面基准与校准区间（ASDD）、五种分析仪器（PVMI）以及面向冻结二维视觉语言模型的视差最优视觉见证验证相结合。在RGB-D、SplatSeg-360三维高斯泼溅/二维高斯泼溅以及激光雷达输入上，该范式均缓解了上述三类失效：在5个真实三维高斯泼溅分割器上，相比SOR+Q-OBB提升12.0个百分点且速度快15.9倍；将ScanNet椅面平均绝对误差降至1.52厘米（在全部五项PVMI条件下视觉语言模型准确率达91.7%）；使冻结视觉语言模型在VSI-Bench上提升至90.1%（较此前三维智能体提高12.5至56.1个百分点）；并将真实照片审计的平衡准确率提升至85.0%–86.7%。尽管在尺度、召回率和紧凑模型审计方面仍存在局限，该工作激励了"计量优先"的三维智能体接口作为未来研究方向。

---

## 209. God-Hand: An Egocentric Hand Tracking Framework for Inaccurate Bounding-Box Labels

**arXiv ID:** 2612.45971 | [PDF](https://arxiv.org/pdf/2612.45971v1)

**作者:** Dae Hyeon Choe `[一作]` (Seoul National University), Taejoon Park `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Object Tracking` `Computational Efficiency` `Data-Centric Learning` `Video` `Biomedical Data` `Benchmark`

第一人称视角视频中的手部检测与追踪对于外科手术、急诊救治等医学应用具有重要意义，但噪声标签、遮挡以及手部快速运动等问题会制约模型性能。针对这些问题，本文提出了God-Hand框架，该框架融合了手套分类器、实时目标检测与多目标追踪，并采用统一的视频下采样方法来降低计算开销，同时引入Box Trimmer组件以处理噪声标注。该方法在MICCAI Trauma THOMPSON Challenge 2025手部追踪任务中排名第一，在隐藏测试集上取得了0.5088的MOTA。作者报告称，应用Box Trimmer使mAP@50提升了4.3%，而引入手套使用信息则改善了追踪性能，MOTA从0.715提升至0.869。该框架被证明是医学场景下手部追踪的一种有效解决方案，相关代码已公开发布。

---

## 210. From In-Distribution to Out-of-Distribution: Rethinking Inference and RoPE in World-Action Models

**arXiv ID:** 2612.45950 | [PDF](https://arxiv.org/pdf/2612.45950v1)

**作者:** Jiahao Li `[一作]` (Ant Group), He Wang `[通讯]` (Ant Group)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision-Language-Action Model` `World Model` `Diffusion model` `Video` `Multimodality` `Sequential`

本文研究了通过混合视频-动作注意力将视觉预测与动作生成耦合起来的世界-动作模型中的两个关键设计选择：推理阶段视觉词元的可见性以及动作侧所采用的位置编码。作者比较了三种训练-推理条件范式——仅动作、联合去噪（Joint）和逆动力学（IDM），发现相对于仅依赖观测的条件设定，获取带噪或去噪后的未来视觉词元能够提升分布外（OOD）鲁棒性。然而，匹配掩码实验与高斯未来值损坏实验表明，一旦阻断对未来词元的访问或将其替换为噪声，所有具备未来感知能力的变体都会崩溃；而移除对直接观测的访问则基本不影响性能，这说明在分布偏移条件下，模型在功能上依赖于所预测的未来及其学到的价值表征。作者进一步指出，异质的1D动作与3D视频旋转位置编码（RoPE）无法保证跨模态的相对位置等变性，为此他们提出在共享旋转基下的3D动作RoPE，以将动作查询与3D视频网格对齐。经过恰当对齐的3D动作RoPE重塑了作用于视觉词元的空间注意力，在Joint和IDM两种设定下均优于1D RoPE，在LIBERO上取得高达99.0%的成功率，在LIBERO-Plus上取得70.6%，在RoboTwin 2.0上取得92.3%。

---

## 211. Privacy Leakage Before Exact Recovery: Spatiotemporal Mutual Information Bounds for Decentralized Federated Learning

**arXiv ID:** 2612.45970 | [PDF](https://arxiv.org/pdf/2612.45970v1)

**作者:** Han Sun `[一作]` (Beijing University of Posts and Telecommunications), Xinchen Lyu `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Machine Learning` `Federated Learning` `Image`

本文研究了去中心化联邦学习（DFL）中的隐私泄露问题：由于缺少中央服务器，隐私暴露被重新分配到整个通信图上，从而转化为一个时空过程。作者构建了一个互信息框架，用于量化有限时域内依赖于节点位置的泄露差距，并从去中心化随机梯度下降（D-SGD）的递推关系出发，为合谋节点推导出协议精确的堆叠观测模型。在二次高斯模型下，所得理论给出了累积泄露的一个投影界，并阐明了后验不确定性如何在可实现理想无噪精确恢复之前很久就已收缩。在一比特阈值下，引入该界使低泄露认证率从54.2%提升至84.8%。分析进一步表明，较早的观测可以帮助合谋联盟在后续的聚合消息中抑制干扰，并在精确恢复发生之前逆转泄露排序；在五种拓扑类别中，所建立的结构化判据在94.3%的比较中确立或排除了第二轮逆转，而在这些比较中任一联盟都无法隔离目标输入。在MNIST、CIFAR-10和CINIC-10上的实验表明，由高斯互信息选出的合谋联盟所实现的平均图像重建质量高于按距离选出的联盟，并且在CINIC-10上，初始梯度的可分性与在匹配距离条件下更高的平均重建质量相关。总体结论是，DFL的隐私程度由拓扑、节点位置和观测时域共同决定，而不仅仅取决于合谋集合的规模。

---

## 212. Re-injecting the Normalized Token Embedding Stabilizes Transformer Training at High Learning Rates

**arXiv ID:** 2612.45945 | [PDF](https://arxiv.org/pdf/2612.45945v1)

**作者:** Guilherme Dallmann Lima `[一作]` (Federal University of Pelotas), Marilia Rosa Silveira `[通讯]` (Federal University of Pelotas)

**关键词:** `Computation and Language` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

以更高学习率训练Transformer可以缩短训练时间并改善最终损失，但常常引发损失尖峰和发散。作者提出X0R，这是一种改进方法：在每个模块的输入端，将词元嵌入按残差流的范数进行缩放，并通过一个可学习的逐层门控加入，而不改变残差流本身。该方法叠加在值残差学习（ResFormer）之上，在参数量为1.02亿至7.6亿、于FineWeb-Edu上训练的仅解码器语言模型上进行评估，结果显示X0R在四种宽度/深度配置下均将最优学习率提高了1.7–4倍，并将梯度范数尖峰的出现次数从基线的33次运行中10次降至X0R的38次运行中2次。在不稳定的基线运行中，残差流范数在中间层增长超过一个数量级，而使用X0R时不存在这一现象。当基线因不稳定而限制了学习率时，更宽的稳定区间带来了显著收益，在一个48层的窄模型中（3个随机种子全部如此）达到−0.29纳特的损失降低；不过当基线在其自身最优点已能平稳训练时，两种模型的最佳损失持平。作者将X0R定位为优化稳定器而非普适的容量提升手段，其代价是1%–5%的吞吐量损失。

---

## 213. Self-Editing of Small Open-Weight Language Models with Trial Forward Passes

**arXiv ID:** 2612.45929 | [PDF](https://arxiv.org/pdf/2612.45929v1)

**作者:** Navapat Nananukul `[一作]` (University of Southern California), Mayank Kejriwal `[通讯]` (University of Southern California)

**关键词:** `Artificial Intelligence` `Classification` `Optimization` `Meta Learning` `Transformer` `Large Language Model` `Text`

本文探讨了权重空间编程（WSP，即通过简短的编辑程序修改已训练模型的权重，无需高昂的重新训练）与递归自我改进（RSI，即模型通过仅保留能提升自身得分的编辑来迭代改进自身）相结合的可能性。作者针对小型开放权重模型提出了两种自我编辑变体：HindsightEdit 向编辑模型说明先前编辑失败的原因，而 ForesightEdit 则允许编辑模型在正式确定某项更改之前，通过真实的前向传播在自身上试跑候选编辑程序。在四项分类任务上的评估结果显示，ForesightEdit 使 Qwen3.5-4B 和 9B 的准确率平均提升 12 至 13 个百分点，HindsightEdit 提升 6 至 8 个百分点，而不采用任一引导机制的朴素 RSI 循环仅提升 4 至 7 个百分点。

---

## 214. MemGist: Towards Autonomous Hybrid Memory for Large Language Models

**arXiv ID:** 2612.45943 | [PDF](https://arxiv.org/pdf/2612.45943v1)

**作者:** Kaining Liu `[一作]`, Xiangnan He `[通讯]`

**关键词:** `Computation and Language` `Computational Efficiency` `Representation Learning` `Retrieval` `Compression` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Sequential` `Benchmark`

本文关注大语言模型在长期交互和长程智能体任务中高效且可靠的记忆机制所面临的挑战，指出现有原生记忆架构因潜在压缩而导致信息丢失，并因预定义的记忆管理策略而适应性有限。作者提出 MemGist——一种将混合记忆表示与自主记忆管理相结合的原生记忆架构：它将历史信息编码为所选记忆标记的上下文化隐状态，这些隐状态既作为紧凑的工作表示，又充当检索对应逐字文本的原生索引，从而在效率与信息保真度之间取得平衡。借助专门的记忆标记，MemGist 能够自主决定保留哪些内容、何时回忆潜在记忆以及何时检索逐字细节；其训练采用三阶段监督微调，以逐步学习潜在记忆的编码与利用、自主的记忆存储与召回管理以及逐字细节检索，并进一步运用强化学习来优化记忆管理策略。在多种基准测试中，MemGist 的表现优于其他原生记忆架构，并且在 128K 词元的上下文历史下，其解码速度相比完整 KV 缓存基线提升了 3.66 倍。进一步的分析表明，MemGist 展现出强大的上下文化召回能力，支持了作者关于其在长期记忆任务中兼具有效性与高效性的主张。

---

## 215. Train on the Detour: Forward-Efficient Data Selection from Label-Anchored Flows

**arXiv ID:** 2612.45975 | [PDF](https://arxiv.org/pdf/2612.45975v1)

**作者:** Jingwen Zhang `[一作]` (East China Normal University), Kaixuan Zhang `[通讯]` (Bosch (China) Investment Co., Ltd.)

**关键词:** `Machine Learning` `Computational Efficiency` `Data-Centric Learning` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本文研究了训练大语言模型时的在线数据选择问题，该问题中基于逐样本梯度来估计训练效用需要进行代价高昂的反向传播。作者提出了标签锚定测地线差异（LAGD）方法，这是一个前向高效的框架，利用前向传播中已获得的表示轨迹来决定接下来训练哪些样本。LAGD 将每一层的词元状态投影到低秩格拉斯曼子空间以构建参考，并定义一个标签锚定的目标子空间，由此推导出最小能量测地线参考轨迹；随后通过比较各样本观测到的逐层轨迹与该参考轨迹对其进行打分，其中差异被分解为端点失配和低频内部偏差两部分，二者经标准化后求和得到选择分数，整个过程无需模型参数梯度。实验结果表明，仅使用 LAGD 所选出的前 10% 数据进行训练即可优于全量数据训练，同时所需的选择时间远少于基于梯度的基线方法，这表明标签锚定的轨迹差异可作为指令微调中高效数据选择的一种有效信号。

---

## 216. Classifying Reasoning Motivations in Conversational Settings

**arXiv ID:** 2612.45972 | [PDF](https://arxiv.org/pdf/2612.45972v1)

**作者:** Neeley Pate `[一作]` (University of Rochester), Ehsan Hoque `[通讯]` (University of Rochester)

**关键词:** `Human-Computer Interaction` `Classification` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本文探讨在扩展的多用户对话中对论证推理模式进行刻画的问题，借鉴心理学中"动机性推理"的经典概念，将推理划分为开放型（以准确性为导向）与防御型（以方向为导向）两类，这一区分被认为对判断论证是否具有说服力至关重要。作者构建了一套用于区分这两种推理取向的标注框架，将其应用于 r/ChangeMyView 版块的对话标注，并考察准确性信号与所获"delta"（观点改变标记）之间的关系。他们在标注者金标准下对多个专有模型与经微调的开源模型在框架标注任务上进行基准评测，识别出模型在分类中容易出现失误的维度，并提供了一个具有竞争力的更小规模的开源模型。该工作为自然语言处理社区作出了贡献，使从文本对话中预测推理动机成为可能，从而更深入地理解说服性交流，并拓展了关于分歧情境下用户认知状态的推断。

---

## 217. One Action Protocol for All Robots

**arXiv ID:** 2612.45982 | [PDF](https://arxiv.org/pdf/2612.45982v1)

**作者:** Fengxiaoxiao Li `[一作]` (Shanghai Jiao Tong University), Zhipeng Zhang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Vision-Language-Action Model` `Multimodality` `Benchmark`

本文针对具身智能中示教数据与策略仍与机器人特定的动作空间及控制器相耦合的问题——这种耦合导致每台机器人都需付出高昂的适配代价，并使控制层面的进展无法惠及上游模型——提出了统一系统0（Unified-System0，US0）。US0 是一个运行时框架，通过一个可扩展的111维动作接口将上游的动作意图与硬件执行解耦；该接口在统一的物理约定下，将基础运动、躯干与足部增量、22自由度规范手部形态以及夹爪开合统一起来，而每台机器人的 System0 层则通过带约束的全身优化、几何手部重定向和子步反馈，将这些目标映射为原生控制指令。该框架在机械臂、多指手、移动操作平台、四足机器人和人形机器人上于仿真与实物环境中均得到验证，支持多机器人遥操作、以自我为中心的人到真机迁移、跨手操作，以及从三连跳到倒立等敏捷动作。在上游模型保持固定的条件下，US0 可将冻结的 System1 策略零样本迁移到两个基准测试中各三种异构目标本体上：从 ALOHA-AgileX 迁移后，在 RoboTwin 的50项任务上取得57.92%的平均成功率；从 R1 Pro 迁移后，在 BEHAVIOR-1K 的10项更具挑战性的全身移动操作任务上取得36.67%的平均技能完成率；同时支持跨四种移动操作平台的闭环 System2 智能体。反之，在111维指令固定的情况下升级 System0，可通过将转向反馈与避障相结合，把100项移动操作任务的成功率从38%提升至44%，并在不出现技能退化的情况下将动态四足任务的通过率从50%翻倍至100%，表明执行层可独立演进并从控制进展中获益，而无需重新训练上游模型。

---

## 218. ReKey: Benchmarking and Learning Agentic Keyframe Reflection for Video Generation

**arXiv ID:** 2612.45908 | [PDF](https://arxiv.org/pdf/2612.45908v1)

**作者:** Xinghua Lou `[一作]` (University of Science and Technology of China), Zhuotao Tian `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Knowledge Distillation` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Diffusion model` `Video` `Image` `Text` `Multimodality` `Benchmark`

近年来，视频生成模型在视觉保真度和运动建模方面取得了显著进展，但生成的视频仍存在语义与时间上的不一致性，这促使了反思式视频生成（Reflective Video Generation, RVG）范式的出现，即在生成过程中引入显式的反思与修正。为评估RVG，作者提出了ReKey-Bench基准，包含400个视频案例和784个关键帧评估样本，涵盖关键帧验证、修正以及下游视频改进三类任务。在ReKey-Bench上对现有视觉-语言模型的评估表明，这些模型可能忽视视觉错误，或给出违背关键帧规划的修正结果。针对这些不足，作者提出了ReKey——一个面向证据锚定的关键帧反思的智能体框架，其反思智能体通过同策略自蒸馏进行训练，并以一个冻结的教师模型提供"问题-答案-证据"（QAE）作为特权上下文。在ReKey-Bench上，ReKey相比Qwen3.5在关键帧验证F1上提升13.3分，在关键帧修正得分上提升15.9分，同时还改善了下游视频生成效果，并在T2V-CompBench和VBench-2.0上取得了一致的性能提升。

---

## 219. Online Streaming Feature Selection Based on Pareto-Markov Blanket

**arXiv ID:** 2612.45968 | [PDF](https://arxiv.org/pdf/2612.45968v1)

**作者:** Qingxu Xian `[一作]` (Southwest University), Wenbo Zhang `[通讯]` (Southwest University)

**关键词:** `Machine Learning` `Data-Centric Learning` `Computational Efficiency` `Tabular`

本文研究了高维数据的在线流式特征选择（OSFS）问题，即特征动态到达且完整特征空间未知的情形。作者指出，现有大多数OSFS算法仅依赖单一度量来评估特征重要性，而基于帕累托的方法又仅通过启发式规则消除冗余，缺乏统计独立性检验的支持，往往导致所得特征子集不够紧凑。为克服这些局限，作者提出了PMOSFS——一种帕累托-马尔可夫毯引导的在线流式特征选择算法，其建立在两阶段框架之上：第一阶段构建融合皮尔逊相关系数、最大信息系数和费雪得分的多目标度量体系，并采用帕累托非支配排序快速筛除弱相关特征；第二阶段则基于马尔可夫毯理论，利用条件独立性检验严格剔除冗余特征。在六个真实数据集上的大量实验表明，与七种最先进的对比OSFS算法相比，PMOSFS取得了整体上的优越性能。

---

## 220. Solver-Free Adaptive Mesh Generation via Solution-Aware Sizing

**arXiv ID:** 2612.45899 | [PDF](https://arxiv.org/pdf/2612.45899v1)

**作者:** Luping Li `[一作]` (Tongji University), Xian-Sheng Hua `[通讯]` (Tongji University)

**关键词:** `Machine Learning` `Generation` `Optimization` `Computational Efficiency` `Mesh` `Benchmark` `Physics Related`

自适应网格划分通过在需要更高分辨率的区域集中布置单元来提升有限元计算精度，但传统方法通常需借助反复求解偏微分方程来发现细化区域。本文作者提出了基于解感知的尺寸场自适应方法（MAAS），该方法通过尺寸场重建将尺寸点的位置与其对应的局部单元尺寸联合训练，从而能够以固定数量的点捕捉局部细化及单元尺寸的过渡变化。给定CAD几何模型与边界条件，MAAS在已学习到的物理响应引导下，单次前向传播即可预测出尺寸点及其对应尺寸，随后由标准网格生成器构建自适应网格，无需在线求解偏微分方程。在六个三维弹性力学与热传导基准测试中，与最强的学习型基线方法相比，MAAS在单元数量相同的条件下将估计的离散化误差降低了14.75%，并将网格生成的总耗时缩短了66.1%，同时还降低了应力与热通量误差，并能泛化至未见过的几何与边界条件组合。

---

## 221. QuadScan: Four-way prefix trees for hybrid language models

**arXiv ID:** 2612.45954 | [PDF](https://arxiv.org/pdf/2612.45954v1)

**作者:** Zachary A. Hampton `[一作]`, Bilal Khan `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Representation Learning` `Transformer` `Large Language Model` `Text`

本文研究了语言模型能否用一棵由可学习摘要构成的树来替代大部分全局注意力层，提出了QuadScan方法：它递归地将四个相邻片段合并为一个可学习摘要，先使用局部因果注意力，再进行第二遍扫描，使每个位置获得对其前面词元的表示。在使用同一随机种子训练的三个64M参数、12层模型（在1亿FineWeb-Edu词元上训练）上，QuadScan-Hybrid（10个树层、2个全局层）取得了低于全树QuadScan（12个树层，困惑度84.71）和Dense（12个全局层，困惑度70.78）的测试困惑度（55.89）。在4,096词元训练长度下，使用对称融合的Triton核函数、对二元树与四元树进行五组配对种子的受控比较中，四元混合架构平均降低了0.53个点的测试困惑度——低于作者设定的1个点的实用阈值——同时峰值显存占用减少1,062.5 MiB，训练速度快1.90倍；在torch.compile下，四元架构的吞吐量仍为二元架构的1.26倍（每秒109.9千词元对87.6千词元）。在两项栈任务（括号匹配与后缀算术外推）上，随着输入规模增大，全树模型的准确率保持得高于混合模型，表明外推鲁棒性存在权衡。在生成阶段，树架构的缓存占用随高度H = ⌈log₄ C⌉增长，每个序列每层存储五个半宽向量；在8条16K提示词的设置下，24层混合架构的缓存占用为1.01 GiB，而Dense为12.05 GiB，树状态占总缓存不足1%，显示出显著的显存节省，这主要归因于所保留的两个全局层。

---

## 222. Agentic Control of Post-Drift Evolutionary Adaptation for Streaming Data-Driven Optimization

**arXiv ID:** 2612.45967 | [PDF](https://arxiv.org/pdf/2612.45967v1)

**作者:** Yuan-Ting Zhong `[一作]`, Jun Zhang `[通讯]`

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Meta Learning` `Reinforcement Learning` `Agentic AI` `Sequential`

流式数据驱动的进化算法（SDDEAs）用于求解在概念漂移下目标景观发生变化的动态优化问题，但现有的漂移感知方法仍依赖人工设计的知识复用启发式规则和静态搜索配置来实现漂移后适应，忽视了历史迁移与进化搜索控制之间的耦合关系，从而限制了跨任务的适应能力。为克服这些局限，作者提出了CHASE——一个闭环智能体系统，将漂移后适应建模为环境级马尔可夫决策过程，并利用强化学习来协调历史知识复用与进化搜索控制。在检测到新环境时，CHASE采用跨环境多智能体策略网络：历史知识智能体评估过往环境的相关性，以分配自适应复用权重并聚合历史上下文，该上下文与当前环境状态相结合，用于引导进化搜索智能体配置算子与控制参数。该策略仅由对目标尺度与变量维度不变的反馈驱动，使冻结后的策略无需微调即可直接泛化到未见问题。在分布外的未见基准测试以及真实世界的动态风电场尾流转向优化任务上的实验表明，CHASE在优化性能、跟踪精度和泛化能力方面均显著优于当前最先进的SDDEAs。

---

## 223. Visually Similar, Materially Different: A Dataset for Robot Material Discrimination and Manipulation

**arXiv ID:** 2612.45925 | [PDF](https://arxiv.org/pdf/2612.45925v1)

**作者:** Jiahao Zhao `[一作]` (Northwestern Polytechnical University), Bo Zhang `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Vision-Language-Action Model` `Image` `Multimodality` `Benchmark`

机器人经常需要在物体形状和颜色相似的情况下区分材质，但在现有的视觉-语言-动作（VLA）评测中，材质属性可能与物体位置及其他外观线索相互混淆，因而无法判断一次正确的选择究竟反映了真正的材质辨别能力，还是仅仅依赖于与之相关的线索。为解决这一问题，作者构建了一个模拟的RGB操作数据集，该数据集在保持物体形状和颜色一致的同时，在成对场景之间独立地改变所要求的材质和物体位置，从而可以对各分组内的选择进行比较，以评估某一策略在位置互换后是否仍能稳定地识别出目标材质。该数据集涵盖37个任务集合、共7,400条演示条目，并采用统一的训练视角；任务结构上由选取物体或目标位置，逐步推进到重复的排序与放置，再到在耦合约束条件下进行推理。这一设计支持在单次决策与更长交互两种情形下研究材质辨别能力，并为未来的闭环评测以及更丰富感知观测的探索提供了基础。

---

## 224. Evaluating Fluency and Knowledge Transfer in LLM Weight Editing

**arXiv ID:** 2612.45923 | [PDF](https://arxiv.org/pdf/2612.45923v1)

**作者:** Navapat Nananukul `[一作]` (University of Southern California), Mayank Kejriwal `[通讯]` (University of Southern California)

**关键词:** `Artificial Intelligence` `Optimization` `Knowledge Distillation` `Transformer` `Large Language Model` `Text` `Benchmark`

本研究考察了大语言模型能否通过权重空间编程（weight-space programming, WSP）充当有效的权重编辑者。WSP 是一种通过编写简短程序来修改已训练模型的权重、而非采用基于梯度的训练来调整模型的技术。作者评估了 GPT-6.2 Sol 在应用于 Qwen3.5-4B 和 Qwen3.5-9B 时的权重编辑能力，以 WikiText-2 上的困惑度降低为目标，并提出了一种名为 MapWSP 的方法，该方法向编辑模型提供目标模型的映射（map）、用于读取其权重的程序以及此前编辑操作的日志。结果表明，权重编辑可以在留出文本上将小模型的困惑度降低最多 10.0%，但这种改善无法迁移到其他文本领域，也无法迁移到数学、科学与推理任务，而且四次 MapWSP 编辑中有三次实际上损失了准确率。此外，MapWSP 编辑与普通 WSP 编辑在特性上存在显著差异：它们会触及 7 到 8 层而非仅一层，平均改动的权重大于六倍，且困惑度的降低幅度约为普通 WSP 的四倍，这表明编辑机制会依据提供给编辑者的信息不同而表现出相当大的差异。

---

## 225. Flow-Based Target Speaker Extraction with Positive and Negative Enrollments

**arXiv ID:** 2612.45974 | [PDF](https://arxiv.org/pdf/2612.45974v1)

**作者:** GaRam Lee `[一作]` (University of Seoul), Heeseung Kim `[通讯]` (University of Seoul)

**关键词:** `Sound` `Generation` `Optimization` `Data-Centric Learning` `Flow-based Model` `Audio`

本文研究了噪声多说话人环境下的目标说话人提取（TSE）问题，其中难以获得仅含目标说话人的纯净注册语音，重点关注正负（PN）注册设置，即注册样本在目标说话人是否存在方面有所不同。尽管生成式方法在传统TSE中已表现出较强性能，但在以判别式方法为主导的PN注册设置中尚未得到探索。作者提出了首个面向PN注册的基于流（flow）的TSE框架，该框架利用估计的混合比例（MR）实现一步推理，并引入了三项技术：用于增强对MR估计误差鲁棒性的MR-Jitter、用于端点与轨迹监督的双数据空间优化（DualDSO），以及用于在保持说话人多样性的同时增加说话人重复曝光次数的分布偏移说话人采样（DSSS）。在四种混合/注册条件下的评估表明，该框架相比P/N基线在SI-SNRi上提升了2.32至2.41 dB，并在STOI和DNSMOS上同样取得了一致的性能增益。

---

## 226. Learning spatiotemporal preferences from online travelogues for tourist itinerary planning

**arXiv ID:** 2612.45916 | [PDF](https://arxiv.org/pdf/2612.45916v1)

**作者:** Xinxi Yang `[一作]` (The Hong Kong University of Science and Technology (Guangzhou)), Yamin Wang `[通讯]` (The University of Hong Kong)

**关键词:** `Machine Learning` `Recommendation System` `Optimization` `Large Language Model` `Reinforcement Learning` `Text` `Sequential`

本研究聚焦于游客行程规划问题，即在有限的时间预算内选择合适的兴趣点（POI）并将其组织为连贯的游览路线。已有研究广泛关注个体POI偏好，但由于数据可得性有限，游客如何将访问组织为空间上连贯的路线仍缺乏深入理解；同时，现有研究多集中于单日行程，忽视了跨日之间的依赖关系。作者构建了一个框架，利用大语言模型从在线游记中提取多日行程，并采用具有空间感知的最大熵逆强化学习模型（SA-MEIRL）来学习时空偏好并生成行程，同时引入路线形态特征以刻画POI偏好与路线组织之间的权衡。在应用于粤港澳大湾区的小红书游记数据后，SA-MEIRL取得了与最优基线相当的POI-F1得分，并在所评估的五种模型中于转弯角度、路径长度和总旅行时间三项指标上偏差最低。分析表明，当POI偏好与路线偏好指向不同候选时，以POI为导向的选择在一天中较早时段占主导，而随着一天推进，以路线为导向的选择变得更为普遍；此外，单日行程倾向于靠近行程起点，而多日行程则允许更远离起点的移动，同时对进一步的空间扩展与分散施加了更强的约束。这些发现为在游客行程推荐系统中纳入动态演化的路线特征与多日情境提供了行为学依据。

---

## 227. Zero-Reachability in a Family of Sign-Dependent Second-Order Integer Recurrences: Arithmetic Criteria and Decidable Classes

**arXiv ID:** 2612.45947 | [PDF](https://arxiv.org/pdf/2612.45947v1)

**作者:** Shiv Kishan Dubey `[一作]` `[通讯]` (Dr. Ambedkar Institute of Technology for Handicapped), Shiv Kishan Dubey (Dr. Ambedkar Institute of Technology for Handicapped)

**关键词:** `Logic in Computer Science`

本文研究了一类二阶整数递推序列的零可达性问题，其系数依赖于当前值的符号，由两个正整数 k 和 m 参数化。对于 k ≤ m 的情形，作者给出了一个多项式位复杂度的判定过程，该方法依赖于整数幂次检验。作者建立了一个以整数算术形式表达的充要条件，用以刻画非零周期方向的存在性（具体而言，是形如 B(BA)^p 的回归词，其中 p 由某个整数递推计算得到），并给出了一个基于二次界、行列式整除性和模性质的停机准则，可在不显式搜索周期方向的情况下加以应用。将这些结果与已有的寻找周期方向和不变区域的方法相结合，作者对所有素数 m 的情形获得了可判定性，但 (k,m) = (6,3) 和 (9,5) 这两对除外。这些结果覆盖了除落入某个"困难区域"之外的一切情形；在该区域内，作者利用精确算术对满足 1 ≤ k,m ≤ 1000 的 20058 对 (k,m) 中的 19074 对进行了穷举计算。这一族递推序列的零可达性的一般问题仍然是开放的。

---

## 228. Guideline-Grounded Neuro-Symbolic Inference for Explainable Endometrial Cancer Staging

**arXiv ID:** 2612.45919 | [PDF](https://arxiv.org/pdf/2612.45919v1)

**作者:** Rushitha Santhoshi Mamidala `[一作]` (University of South Florida), Ankur Mali `[通讯]` (University of South Florida)

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Retrieval` `Transformer` `Large Language Model` `Vision Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Image` `Biomedical Data` `Electronic Health Records`

本文研究了2023年FIGO分期系统下子宫内膜癌自动再分期的难题：该分期系统将分子分型与解剖学及组织病理学标准相整合，无法通过固定映射由既往分期推导得出，因而必须对现有队列逐例重新分期。作者提出了EndoRetoMaton（ERM），称为首个用于子宫内膜癌分期的神经符号方法，其流程可为非结构化的病理报告分配FIGO 2023分期。系统先用视觉-语言模型转录扫描的报告，再由本地部署的大语言模型抽取与分期相关的发现并判定疾病范围，据此确定所使用的指南提示词与知识库。其核心机制将大语言模型与在FIGO 2023分期病例知识库上构建的检索自动机相耦合，在每个解码步骤将检索得到的下一词元分布与大语言模型的分布进行插值，从而把分期知识置于模型参数之外，使其可在无需重新训练的情况下修订，并且每个词元都可追溯至支持性的知识库条目。作者给出了分析性证明，表明插值起到有界且选择性的纠正作用：仅当大语言模型的间隔（margin）低于λ/(1−λ)时，检索才能改变解码决策；而当检索条目编码的是有效分期时，插值不会增加生成指南之外标签的概率。在由妇科肿瘤医师标注的95份TCA留出测试报告上，完整系统的亚分期准确率为92.63%，而无指南时为56.84%，有指南但无检索时为90.53%。误差分析将残余错误归因于分期的层级性标准、模糊的分期边界、既往报告中的发现缺失以及参考标签的差异。

---

## 229. Tight Lower Bound for the Ordered Majority Problem

**arXiv ID:** 2612.45931 | [PDF](https://arxiv.org/pdf/2612.45931v1)

**作者:** Antoni Buraczewski `[一作]` (University of Wrocław), Paweł Gawrychowski `[通讯]` (University of Wrocław)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization`

有序多数问题要求：在 n 个 coloured（着色）球中，通过比较球的两两配对，找出一个其颜色出现次数超过 ⌊n/2⌋ 次的球。自 20 世纪 90 年代初以来，人们已知对于确定性算法，⌊3n/2⌋−2 次比较在最坏情况下既是充分的也是必要的；而 Gawrychowski、Suomela 和 Uznański（SWAT 2016）设计了一个拉斯维加斯算法，以高概率实现 1.17n 次比较。Baral 引入了一个更强的有序比较模型，该模型假设颜色上存在全序，其中每次比较要么断定两种颜色相等，要么返回颜色较小的那个球；他设计了一个以高概率使用 n+o(n) 次有序比较的拉斯维加斯算法，并提出了匹配下界的问题。本文通过证明期望意义下需要 n−o(n) 次有序比较来解决这一问题，从而确立了一个紧界，该界在低阶项范围内与 Baral 的上界相匹配。

---

## 230. Unifying and Explaining Modern Neural Networks via Neural Flows and Operator Splitting

**arXiv ID:** 2612.45944 | [PDF](https://arxiv.org/pdf/2612.45944v1)

**作者:** Shuang Chen `[一作]` (Tsinghua University), Xue-Cheng Tai `[通讯]` (NORCE Norwegian Research Centre)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Optimization` `Flow-based Model` `Ordinary Differential Equation` `Physics Related`

本文提出了一个统一的框架，通过对一个共有的神经流（neural flow）进行算子分裂来推导并分析神经网络架构，针对具有分离结构的神经流构造了四种半隐式格式，分别还原出普通前馈网络、加权残差网络、双算子残差模块以及激活后（post-activation）ResNet 的层级结构。值得注意的是，第四种格式据作者所知首次给出了对原始激活后残差架构的、与之一致的微分方程离散化，这使其区别于现有依赖未经激活的外部跳跃连接的神经微分方程框架。每个隐式非线性阶段都会诱导出一个预解式（resolvent）激活，其尺度与时间步长成正比；作者还给出了有效仿射系数之间的匹配条件，使得四种格式能够逼近同一个连续流。对于全局利普希茨、耗散型非线性项，且系数有界并在时间上利普希茨连续时，作者建立了稳定性与一阶全局收敛性结果；当非线性项还连续可微时，每一层的雅可比矩阵在时间步长的一阶意义下趋近于单位矩阵，从而在固定总时间下得到完整隐状态雅可比矩阵奇异值的与深度无关的上下界。步长细化实验验证了预解式激活所预测的雅可比缩放规律，不过在所测试的固定激活下，其与单位矩阵的偏差仍然明显。在四个偏微分方程基准上的数值实验表明，残差更新与预解式启发的激活能够提升纳维-斯托克斯方程和磁流体力学方程的长时间预测精度；而在磁流体力学上与 Flowers 和 Walrus 进行的等预算对比则显示，模型排名取决于预测时域的长度。

---

## 231. HistBound: Checking and Enforcing Authorization History Scopes for Persistent LLM Agents

**arXiv ID:** 2612.45906 | [PDF](https://arxiv.org/pdf/2612.45906v1)

**作者:** Yinbo Yu `[一作]` (Nanjing University of Aeronautics and Astronautics), Qi Zhu `[通讯]` (Nanjing University of Aeronautics and Astronautics)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Large Language Model` `Agentic AI` `Text` `Benchmark`

持久化运行的 LLM 智能体会跨任务、运行时会话、工作进程交接以及进程故障执行具有实际后果的工具驱动型操作，因此需要一种授权机制，能够追踪先前的批准、受保护的数据访问以及累积的资源使用。其挑战在于，每份策略的逻辑授权范围可能与运行时会话或主体身份不一致：将授权状态绑定到较窄的范围会割裂共享历史，并可能允许未授权的操作；而绑定到较宽的范围则会合并无关的历史，并可能拒绝合法请求。为解决这一问题，本文提出了 HistBound 框架，该框架将每份策略的逻辑历史归属显式化，校验被监控的事件、存储键与生命周期转换是否保持了预期的范围，并应用领域范围不变式来识别那些结构上映射一致、却违背策略预期业务范围的场景；在运行时，它利用事务性门控来调解外部副作用、协调并发预留，并在具备经过认证的提供方证据时对故障进行调和。评估采用了一个包含 2,304 个回合的基准测试，涵盖原生智能体 SDK、无状态 MCP 重试流程、策略—会话桥接、LLM 工作负载以及多进程故障注入。结果表明，HistBound 能够检测出结构性配置错误以及所评估的领域范围错误，并在所测试的各类智能体生命周期中阻止未经授权的提供方提交操作。

---

## 232. CreaThink: Teaching LLMs How to Think Creatively for Scientific Ideation

**arXiv ID:** 2612.45905 | [PDF](https://arxiv.org/pdf/2612.45905v1)

**作者:** Keyu Zhao `[一作]` (Tsinghua University), Jie Tang `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Generation` `Data Synthesis` `Knowledge Distillation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Chain-of-Thought` `Text` `Benchmark`

科学构思（scientific ideation）为研究项目确立方向，是自动化科研系统的起点。现有方法要么将模型封装在模仿人类构思可见流程的工作流中，要么训练模型将研究空白直接映射为一个想法；这两种路径都只是告诉模型"去思考"，却没有说明"如何思考"，致使底层推理缺乏结构，产出的想法往往含糊笼统。作者借鉴科学家真实的思维方式，提出 CreaThink，将创造性思维方法转化为模型自身推理过程中的类型化认知操作：六种算子，其中三种用于深化当前考虑的想法，三种用于将推理推进到新的想法，使每一步都成为可声明、可检验的推理动作，而推理最终收敛的机制则被写入一份完整的提案。由于构思任务缺乏可用于验证训练轨迹的标准答案，作者通过"预言机引导合成"构建了轨迹数据集：在防泄漏约束下，由教师模型仅将已发表论文作为导航线索，从该论文的研究空白出发推理其想法，并在筛选保留的轨迹上进行微调，得到一个原生地以这些操作进行思考的模型。作者报告称，CreaThink 在 InnoEval 的所有维度上均优于全部基线，总分提升 8.9%；在 LiveIdeaBench 上取得最佳综合得分，原创性提升 9.2%；并可蒸馏至 8B 规模模型，该模型以 18.7% 的优势超越所有同骨干网络的基线。

---

## 233. Adversarial-Only Super-Resolution Can Be Faithful to the Input

**arXiv ID:** 2612.45904 | [PDF](https://arxiv.org/pdf/2612.45904v1)

**作者:** Dong-Wook Kim `[一作]` (Korea University), Seung-Won Jung `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Restoration` `Generation` `Image Translation` `Convolutional Neural Network` `Generative Adversarial Network` `Image`

本文研究了超分辨率任务能否仅使用对抗损失进行训练，而不依赖ESRGAN式训练方案中标准的L1损失和感知损失。作者发现，简单地移除这些损失会导致生成器输出值爆炸、训练发散，但他们将根本原因归结为判别器无法感知生成器输出的幅度：判别器主体中的归一化层会消除特征幅度，使其对输出尺度不敏感。当让判别器能够获取生成器输出的幅度信息，或在生成器一侧对输出施加约束时，四项64×64分辨率的任务——无条件生成、超分辨率、语义图像合成和图像修复——都可以仅使用对抗损失训练而不会发散。对于在256×256图像块上训练的4倍自然图像超分辨率任务，仅使用对抗损失训练的生成器所达到的输入一致性可与仅使用L1损失的模型相当，而其感知质量指标虽不及包含感知损失的完整ESRGAN式训练方案，但明显优于仅使用L1损失的训练方案。

---

## 234. Interpretation of nonlinear relationships in process data using random forests

**arXiv ID:** 2612.46055 | [PDF](https://arxiv.org/pdf/2612.46055v1)

**作者:** Jinxi Liu `[一作]`, Christian Alameda `[通讯]`

**关键词:** `Machine Learning` `Explainability and Interpretability` `Data-Centric Learning` `Tabular` `Time Series`

本文针对随机森林拟合过程数据时可能报告虚假的变量—质量关系这一问题展开研究，其根源在于植物样本存在自相关且输入变量在反馈控制下协同变动，并指出目前尚无现有方法能够控制此类虚假关系或判断森林模型解释何时可信。作者提出一种方法：在自相关稳健的检验框架下，通过对时间上相距较远的数据块重新拟合森林来逐一检验各变量，并主要在已观测到的运行包络范围内估计其持续效应。在18个设计单元、共405次模拟中，该方法在名义显著性水平0.05下取得了0.07的错误发现率，而七种标准方法的错误发现率为0.31至0.55；然而，高度持续的记录会抬高错误发现率——尤其在记录较短且输入变量相关时——并降低统计功效。在植物数据和模拟反应器上的实例进一步表明，随机打乱的数据划分会高估预测精度，而反馈控制会掩盖真实的植物过程效应。作者据此得出结论：要对过程数据作出可信的解释，必须采用考虑时间结构的评估方式并有意识地施加输入激励。

---

## 235. vNeuro: Foundation for EEG Vision Models

**arXiv ID:** 2612.46051 | [PDF](https://arxiv.org/pdf/2612.46051v1)

**作者:** Zihang Wang `[一作]` (Waseda University), Zheng Chen `[通讯]` (SANKEN, Osaka University)

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Domain Adaptation` `Representation Learning` `Transformer` `Auto Encoder` `Biomedical Data` `Time Series` `Video`

从自然视觉数据中学习到的表征能否被重新用于脑电（EEG）解读，而无需在大规模神经记录语料上从头预训练，这一问题的探讨促成了vNeuro框架的提出。该框架通过一个轻量级的可训练接口，将冻结的、经视频预训练的V-JEPA 2.1编码器适配到EEG任务上。该方法将多通道时频EEG表征转换为保留电极几何结构的视觉词元（token），并在无标注EEG数据上仅通过带分布正则化的潜在预测来训练该接口，而视觉骨干网络保持固定；在下游训练阶段，仅优化适配器和分类头。使用ViT-B骨干网络时，vNeuro在TUAB异常检测上达到81.40%的平衡准确率，在TUEV事件分类上达到68.35%；采用更大的ViT-G骨干网络时，TUEV上的准确率达到68.73%。作者将这些结果描述为可与在数万小时EEG数据上预训练的EEG基础模型相媲美。消融实验与表征分析表明，EEG到视觉词元的映射以及带正则化的自监督适配过程都对性能有所贡献，这支持了如下结论：预训练的视觉编码器可以作为有效的EEG骨干网络，而无需进行大规模的EEG专用预训练。

---

## 236. Gongwen's Last Exam: When Should a Chinese Administrative Draft Change?

**arXiv ID:** 2612.46061 | [PDF](https://arxiv.org/pdf/2612.46061v1)

**作者:** Guangzhe Zhang `[一作]` `[通讯]`, Guangzhe Zhang

**关键词:** `Artificial Intelligence` `Classification` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本研究考察作者与审读者在判断一份中国行政公文是否应予变更时如何使用证据，并以一个名为"公文期末考"（Gongwen's Last Exam）的基准框架加以展开，该基准包含两组各72个虚构案例与288条提示，覆盖六种文体。作者提出的问题是：当同一位读者在接受指导之前与之后犯下相同错误时，图书馆是否应推翻其关于盲文触觉标识的决定，或者当仅有工作人员偏好发生变化时又该如何处理。在一项涉及30个案例的交叉审计中，作者复用结论相反但内容完整的草稿，利用其对称性确立：任何仅依据文档本身的固定偏好，其判别准确率在随机情况下应为50%；字符二元组重叠度在仅提供单一文件时为55.8%，而当同时提供与之匹配的相反结论文件时则升至83.3%，不过这一优势取决于竞争性草稿的获取方式。在一项探索性比较中，来自八个模型的九个保留配置回答了同样的120条修订提示（其中另一配置在评分后被排除），由两位模型审读者独立评估每份提交内容并共同接受了1,080份中的888份；在270个配置—案例组合中，仅有159个通过了全部四个变体，其中GPT-6.2 Sol以119次通过居首，其后为Gemini 4 Neon的117次和Kimi K3.1 Pro的111次。在九个配置中，有503组同提示草稿对呈现一份确认通过、一份未通过的情形，单文件重叠度在76.3%的比较中更倾向于被接受的草稿，但每次剔除一个配置后，符合条件的提示发生变化，相应比率在71.7%至81.1%之间波动，表明词汇层面的判别表现同时取决于评分者可获得的材料以及比较中所纳入的作者。作者指出，这些判定尚未经人类审读者验证。

---

## 237. TCR-ARM: Tactile Context Representation and Action Refinement for Contact-Rich Robotic Manipulation

**arXiv ID:** 2612.46047 | [PDF](https://arxiv.org/pdf/2612.46047v1)

**作者:** Shilin Zhu `[一作]` (Shanghai Jiao Tong University), Daolin Ma `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Multimodality`

富含接触信息的机器人操作需要借助触觉来解析仅凭视觉无法揭示的接触状态，但触觉信息对控制的作用不应是均一的：持续的触觉上下文可用于表征接触状态与交互进程，而由触觉驱动的局部动作细化则应有选择地施加。TCR-ARM 是一种视觉-语言-动作策略，它通过源自同一共享编码器的两种触觉接口来实现这一区分：紧凑的触觉表征用于支持未来潜变量预测，并为动作生成提供持久的视觉语言模型上下文；而空间稠密的触觉特征则通过一个可学习的门控机制自适应地更新腕部视觉词元，以支持局部动作细化。由于同时启用两条路径进行训练并不能显式地训练上下文以在不进行细化的情况下支撑控制，作者提出了路径感知触觉预训练（RAT），该方法采样无触觉、仅上下文和完整触觉三种路径，以在有无触觉驱动动作细化的两种情形下训练触觉上下文表征，并在启用细化时保留上下文。在 1500 小时的触觉操作数据上完成预训练、并以每项任务 100 条演示进行后训练后，TCR-ARM 在六项真实世界富含接触的机器人操作任务上取得了 70.3% 的平均成功率，比所评估的最强基线高出 15.9 个百分点；此外，RAT 相比仅使用完整触觉训练，使平均成功率进一步提升 10.9 个百分点。

---

## 238. CANVAS: Exploring LLM-Assisted Model-Driven Engineering for Transactional Business Logic

**arXiv ID:** 2612.46038 | [PDF](https://arxiv.org/pdf/2612.46038v1)

**作者:** Kunyi Li `[一作]` (Zhejiang University), Jun Zhou `[通讯]` (WeChat Pay, Tencent Inc.)

**关键词:** `Software Engineering` `AI Code Assistant` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Graph` `Finance Related`

本文提出了CANVAS——一种在微信支付内部开发的、由大语言模型辅助的模型驱动工程方法，旨在解决从显式设计工件生成详细交易型业务逻辑的难题。工程师通过增强型UML类图与时序图来表达领域结构、工作流程与业务规则，随后CANVAS将其渲染为按步骤划分的工作空间，供规范引导式编码智能体（SGCA）实现交易处理逻辑。在一项针对微信支付生产系统中15个C++处理器的离线评估中，研究覆盖了五种智能体框架、三种设计工件条件以及两种大语言模型，结果表明：由增强型UML构建的工作空间在多种框架下均能支持较高的功能正确率，并且与所评估的自然语言工件相比，可获得更高的观察CPR（正确率）和更低的词元消耗。进一步的分析将信息完备性与智能体编排方式同生成结果联系起来；一项针对两个处理器的消融实验显示，在使用Sonnet时，选择性上下文剪枝可带来显著的词元节省，而在使用Opus时词元成本相当，且各条件下的正确性差异不一。总体而言，这些发现支持了利用显式设计将基于大语言模型的代码生成与企业领域知识及实现约束相连接的可行性。

---

## 239. T-RATS: MPC for Subsurface Robotic Laser Thermal Therapy

**arXiv ID:** 2612.46046 | [PDF](https://arxiv.org/pdf/2612.46046v1)

**作者:** Vincent Y. Wang `[一作]` (Duke University), L. J. Bridgeman `[通讯]` (Duke University)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Ordinary Differential Equation` `Image` `Biomedical Data` `Time Series`

本文研究了肿瘤机器人激光热疗中实现一致体积热剂量这一难题：由于激励后热量持续扩散、剂量在可见表面之下不断累积，人工控制十分困难。作者提出了热辅助机器人组织手术系统（T-RATS），将机器人激光平台、热感知与模型预测控制相融合，在施加空间变化温度上限约束的同时，向目标组织体积递送累积热剂量。该系统采用有限元热扩散模型预测未来温度，并利用稳态卡尔曼滤波结合表面热图像对体积估计进行校正，在消费级GPU上每个控制步耗时131毫秒。作者在仿真、热响应组织仿体以及离体猪脑组织上对系统进行了评估。在仿体实验中，预测的热穿透深度与切片样本中的凝固边界相符，Dice得分为84.6%；相对于开环预测，卡尔曼滤波使留出表面节点处的误差降低了最多57%。在离体猪脑实验中，T-RATS向三个目标体积中的90.5%–97.5%递送了0.5个43 °C累积等效分钟（CEM43），超出温度限制的区域平均超出幅度最多为0.74 °C。

---

## 240. Asymptotically tight approximability bounds for flow-shop scheduling and a $4/3$ lower bound for open-shop scheduling

**arXiv ID:** 2612.46012 | [PDF](https://arxiv.org/pdf/2612.46012v1)

**作者:** Jiaxuan Ma `[一作]` (Hangzhou Dianzi University), An Zhang `[通讯]` (Hangzhou Dianzi University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文证明了在假设 P≠NP 的前提下，经典流水线（flow-shop）最大完工时间最小化问题 F||C_max 在确定性多项式时间内所能达到的最佳近似比为 Θ(log m)，其中 m 为机器台数。相应的上界算法是一个确定性多项式时间的 O(log m)-近似算法，它利用向量平衡来控制每个加工时间尺度上的机器负载；而下界则利用单位加工任务所强制产生的等待，将投影博弈（projection game）取值上的间隙转化为最大完工时间上的间隙。对于更具体的参数，本文也给出了 Θ(h) 和 Θ(log(r+2)) 的紧界，其中 h 表示不同加工时间的个数，r 表示各工件中加工时间超过该工件最短加工时间的工序数的最大值。对于经典的作业车间开放排序（open-shop）最大完工时间问题 O||C_max，作者证明即使每台机器和每个工件的负载均为 6，区分最优最大完工时间为 6 和 8 仍是 NP-困难的，这解决了 Woeginger 公开问题中的 (6,8) 情形，并在 P≠NP 假设下将不可近似性下界从 5/4 提高到 4/3。

---

## 241. LAM++: Enhanced LocateAnything via High-Resolution Post-Training and Geometry-Aware Speculative Decoding

**arXiv ID:** 2612.46036 | [PDF](https://arxiv.org/pdf/2612.46036v1)

**作者:** Xinyu Wei `[一作]` (The Hong Kong Polytechnic University), Lei Zhang `[通讯]` (The Hong Kong Polytechnic University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Computational Efficiency` `Data-Centric Learning` `Optimization` `Transformer` `Supervised Fine-Tuning` `Reinforcement Learning` `Vision Language Model` `Image` `Multimodality` `Benchmark`

LocateAnything 模型（LAM）通过生成式并行框解码实现了通用目标定位，但在密集场景和小目标上仍落后于 SAM3 等专用视觉模型。为解决这一问题，作者提出了 LAM++，通过两项主要贡献同时提升了精度与速度。首先，他们构建了一个包含超过 3000 万个定位样本的高质量语料库，并设计了一套监督微调方案，将高分辨率视觉处理与单查询训练相结合，进一步通过序列级 GRPO 策略加以强化，从而在所有领域显著提升了定位精度。其次，他们提出了一种几何感知的推测解码框架（GeoSpec），将 LAM 原生的并行解码器复用为草稿模型，并采用自回归（AR）策略进行验证；与标准推测解码中严格的词元级验证不同，GeoSpec 利用了定位输出的几何结构，在宽松准则下接受空间等价的坐标提议，仅在必要时才调用 AR 进行纠正。GeoSpec 相比贪婪 AR 解码实现了最高 3.46 倍的解码加速，同时保持了相当的定位精度，并在若干定位基准上甚至超越了 AR。在涵盖不同任务形式与视觉领域的多样化基准测试中，LAM++ 优于 SAM3，并与更大规模的闭源视觉语言模型保持竞争力。模型、数据、代码与训练方案均已公开发布。

---

## 242. CanaryIPI: Turning Model Susceptibility into a Defense against Visual Indirect Prompt Injection

**arXiv ID:** 2612.46006 | [PDF](https://arxiv.org/pdf/2612.46006v1)

**作者:** Weikai Lu `[一作]` (South China University of Technology), Cen Chen `[通讯]` (South China University of Technology)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Explainability and Interpretability` `Computational Efficiency` `Anomaly Detection` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Multimodality`

基于视觉-语言模型构建的应用程序在处理不可信外部图像时，易受视觉间接提示注入攻击，即嵌入在图像中的恶意指令可劫持模型行为，而现有防御手段要么难以应对日益隐蔽的视觉攻击，要么带来高昂的推理开销。针对这一问题，作者提出了CanaryIPI，一种在被保护模型之前部署轻量级、刻意具备易感性的辅助视觉-语言模型作为预警守卫的防御方法。辅助模型通过易感响应学习进行联合优化以表现出对间接提示注入的高易感性，并通过行为状态正则化强制在激活空间中实现遵循注入行为与忽略注入行为之间的可分性。随后，一个轻量级线性探针以较低成本检测劫持行为，同时一个空间头通过基于因果干预的空间证据蒸馏进行训练，用于识别引发劫持的关键图像区域。该设计无需直接识别视觉上隐蔽的指令，同时保持较低的防御开销。大量实验表明，与现有方法相比，CanaryIPI在防御有效性与任务效用之间实现了更优的权衡。

---

## 243. SceneRecode: Metric Grounding and Spatial Refinement

**arXiv ID:** 2612.46035 | [PDF](https://arxiv.org/pdf/2612.46035v1)

**作者:** Lin Chen `[一作]`, Shuhui Bu `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Optimization` `AI Code Assistant` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Image` `Multimodality` `Benchmark`

本文针对编码智能体在仅使用单一相机时可能生成看似合理、却将共享结构置于不一致度量位置的场景程序这一问题，提出了 SceneRecode——一种在构建与修订两个阶段均利用勘测坐标系的工作流程。在构建阶段，程序参数以稀疏或稠密的几何证据为依据进行锚定，并利用语义掩膜将测量值与场景构件相关联；修订阶段称为空间反馈（Spatial Feedback），它在共享的三维体素单元中聚合来自多个相机的视觉与深度残差，并返回优先级最高的区域及其支持视图。评估涵盖在七个室内外场景中独立构建的 56 个程序，共使用 4,189 张照片。对于 GPT-6.3 Astra，在稀疏轨迹基础上加入稠密几何可将平均绝对深度误差从 1.462 米降至 1.133 米（降低 22.5%），而平均 LPIPS 仅变化 0.0002；但语义掩膜虽在稠密设置下提升了视觉相似度，却使平均深度误差增加 9.35%，这暴露出图像区域与程序构件之间关联关系是一个误差来源。对每个稠密程序的相同副本在有无空间反馈的情况下进行修订，在 838 个保留视图上的结果表明，反馈使场地均衡后的深度误差从 1.107 米降至 1.062 米，其中能够看到所选区域的视图误差降低 0.149 米，而其他视图仅降低 0.021 米，说明共享的度量坐标系既能支持场景元素的放置，也能支持程序修改的定位。

---

## 244. Optimal Deterministic Parallel Search in Totally Monotone Matrices

**arXiv ID:** 2612.46010 | [PDF](https://arxiv.org/pdf/2612.46010v1)

**作者:** Xiangyun Ding `[一作]` `[通讯]` (University of California, Riverside), Xiangyun Ding (University of California, Riverside)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文研究在完全给定的 r×c 全单调矩阵中求出所有行最小值的问题，给出了一个确定性并行算法，其工作量（work）为 O(N)、跨度（span）为 O(log N)，其中 N = r + c。作者证明，在具有常数时间矩阵元素访问、单个初始任务以及显式输出的二叉 fork-join 模型中，这两个界都是最优的。其关键机制在于利用了"任意两列最多只能交换一次相对次序"这一性质：通过一次二叉树遍历以线性工作量找到切换位置（switch positions）的近似中位数，并利用该遍历来淘汰列，从而得到第一个具有 O(N) 工作量与 O(log² N) 跨度的算法。为实现对数级跨度，作者用该遍历对宽度为多对数大小的块进行索引：对于含 n 行 m 列的块，其构造需要 O(m) 工作量与 O(log n) 跨度，而一次行查询需要 O(log n) 工作量与 O(log log n) 跨度；这些查询用于定位获胜块之间的边界，随后剩余的小矩阵可并行求解。作者还给出了一个 CREW PRAM 模拟，使用 O(N) 工作量与 O(log² N) 时间，回答了 Raman 与 Vishkin（SODA 1994）提出的一个问题。作为一个应用，作者求解了凸广义最小权值子序列问题：在 n 个状态、前驱树深度为 k 且出现并列时取最右者的条件下，该问题可在 O(n) 工作量与 O(k log(1 + n/k)) 跨度内求解；此外，他们在严格的二叉 fork-join 模型中，针对具有标量黑盒更新的确定性线性工作算法，证明了一个相匹配的最坏情况跨度下界。

---

## 245. Accelerating World Action Models at Test Time via Parallel Sampling

**arXiv ID:** 2612.46000 | [PDF](https://arxiv.org/pdf/2612.46000v1)

**作者:** Yuanzhe Liu `[一作]` (University of Illinois Urbana-Champaign), Mengdi Xu `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Computational Efficiency` `Robotic Intelligence` `Optimization` `World Model` `Diffusion model` `Video` `Multimodality` `Sequential` `Benchmark`

世界动作模型（WAMs）为机器人学习提供了一种颇具前景的途径，但由于迭代采样而存在显著的推理延迟，从而限制了闭环响应能力。现有的快速采样器与缓存方法虽能减少模型评估的次数或开销，但通常仍保留着顺序采样的依赖关系。为解决这一问题，本文提出了DASH——一个无需训练的框架，通过带动作感知接受准则的并行轨迹细化来加速预训练的WAMs。DASH利用上一被接受状态处视频与动作的联合速度外推来初始化去噪状态，并借助Picard迭代同时细化多个位置，从而降低顺序执行的深度。其接受准则依赖于离线标定的敏感度，用以估计两种模态中的采样不一致性对最终动作相对于顺序采样的偏差的贡献程度，并接受一段连续前缀——当其累计估计贡献满足与位置相关的预算时即被接受，该预算决定了采样窗口向前推进的距离。实验表明，在多种WAM上，DASH在RoboTwin 2.0上相比顺序采样实现了1.89–2.66倍的墙钟时间加速，在LIBERO-Plus上实现了1.75–2.04倍的加速，同时保持了相当的任务性能；在一项项难度递增的三项真实世界操作任务上的评估也显示出良好的性能—延迟权衡。

---

## 246. BenchAudit: Auditing Construct Validity and Oracle Reliability in App-Generation Benchmarks

**arXiv ID:** 2612.45996 | [PDF](https://arxiv.org/pdf/2612.45996v1)

**作者:** Xikai Yang `[一作]`, Jiawei He `[通讯]` (Alibaba Group)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Data-Centric Learning` `Safty and Privacy` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

大语言模型智能体正日益被用于从自然语言需求生成完整应用程序，多维基准测试通过汇总成功率、质量、体验、稳定性、美观性和后端完整性等维度的得分来对这些智能体进行排名，然而各维度的实际测量效果却很少得到验证。作者认为，各维度可能计算的是非预期的构念，评判者可能不可靠，而排名往往取决于聚合规则，这使得内部自洽的基准测试也可能测量到错误的属性。为解决这一问题，他们提出了BenchAudit——一种效度审计协议，将评分流水线本身作为研究对象，并明确区分构念对齐、评判者可靠性和规则敏感性三个方面。BenchAudit从源代码重建每一个评分公式，在完整的生产语料库上以声明的分母审计构念对齐情况，通过在字节级精确归档的提示词下进行受控重评分来测量评判者可靠性，并在十种聚合规则下重新计算智能体排名，最终将研究发现提炼为一套五条规则的校准协议。作者在一个包含172个工作区、2120条平台条目的生产语料库上对BenchAudit进行了评估，结果表明应用生成基准测试中的效度缺陷会实质性地改变指标含义和智能体排名。具体而言，他们发现成功率指标在全部2119条可核查条目上均退化为一个"生成并启动"的门槛指标，其中98.6%的满分条目仍至少存在一个未通过的业务测试用例，这表明该指标并未捕捉到其意图测量的构念。

---

## 247. Where Should the Samples Go? Anchor-Guided Joint Reconstruction for Fast Quantitative MRI

**arXiv ID:** 2612.45984 | [PDF](https://arxiv.org/pdf/2612.45984v1)

**作者:** Md Hasibul Husain Hisham `[一作]` (University of Utah), Shireen Elhabian `[通讯]` (University of Utah)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Computational Efficiency` `Convolutional Neural Network` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

本工作探讨的问题是如何在高分辨率（1毫米各向同性）三维饱和恢复T1定量成像所需的多种图像对比度之间分配固定数量的k空间采样数据——在临床前自由呼吸采集方案中，每种对比度的全采样采集约需15分钟。作者提出一种方法：为不带制备权重的锚图分配更多采样，而为两幅制备图像分配更少采样，并采用一个联合展开网络，在锚图与制备图像的对应位置处融合特征、适应采样分配方案，并施加软数据一致性约束以使各幅估计结果贴近实际测量值。在相同采样预算下与均匀采样的对比实验使用了来自9名受试者的三维T1数据以及来自20名CMRxRecon测试受试者的公开二维T2数据。在无引导的情况下，锚图密集分配的表现劣于均匀采样；在有引导的情况下，锚图密集分配获益更多，其逐像素平均绝对误差低于均匀采样（T1为16.55对17.42毫秒，T2为6.46对6.68毫秒）。不过作者指出，T1的这一差距处于临界水平，而T2的置信区间包含零，这表明额外的锚图采样主要在其引导其他图像重建时才具有价值。

---

## 248. Learning to Verify: A Counterfactual-Guided Dual-Loop Agent Framework for Multimodal Hallucination Mitigation

**arXiv ID:** 2612.46054 | [PDF](https://arxiv.org/pdf/2612.46054v1)

**作者:** Yuanhe Tian `[一作]` (Zhongguancun Academy), Yan Song `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文研究了多模态大语言模型在图像理解任务中出现的多模态幻觉问题，指出现有的缓解策略——例如调整解码过程、在生成过程中强化视觉信息，或利用验证器引导回答修正——其本身可能并不可靠，因为验证器可能接受缺乏依据的陈述，或质疑本已正确的陈述，从而导致反复修改，既保留了幻觉又删去了有效信息。为克服这一问题，作者提出了"学习式验证"（Learning to Verify，L2V）框架，这是一种双循环智能体框架，通过对验证器判断结果的反事实分析来学习其验证标准。内循环执行推理：将主智能体的回答与图像进行比对核查，并引导其修正，直至回答被接受或返回不确定性回答。外循环仅在训练阶段运行，利用参考回答和反事实干预来识别那些修正后能改善最终回答的验证错误；这些被识别出的错误用于对验证器的标准进行针对性修订，并通过在排除于标准修订之外的样本上进行留出回放来评估修订效果，只有当修订后的标准在回答质量上优于当前标准时才予以采纳。在多模态幻觉基准上的实验结果与分析表明，L2V优于强基线方法和现有方案，显示出其在缓解多模态幻觉方面的有效性。

---

## 249. Cadence: bounded two-tempo recursive self-improvement in language-model agents

**arXiv ID:** 2612.46053 | [PDF](https://arxiv.org/pdf/2612.46053v1)

**作者:** Feifan Wang `[一作]` `[通讯]` (Xiamen Institute of Technology), Feifan Wang (Xiamen Institute of Technology)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Meta Learning` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Sequential` `Benchmark`

本文探讨的问题是在递归自我改进中，如何为语言模型智能体可改写的内容以及何种测试可接受某次改写定义显式规则。作者提出了 Cadence，一种双节奏（two-tempo）架构，其中冻结的语言模型通过一个持久化的软件运行框架来运作。在单局游戏内，动作代码只有在通过完整性程序检查之后才能进入技能库，且技能库在每局游戏开始时均为空。在多局游戏之间，由一个教练（coach）阅读执行轨迹并改写一份带版本管理的行动手册（playbook），该手册规定了目标、策略笔记、决策菜单以及规划器（Planner）配置；只有当某次手册修订在同一晋级世界上严格优于未改动的现任手册副本时，该修订才会被晋升，而考试、随机种子和晋级规则均处于教练的编辑范围之外，模型权重与教练流程保持固定。其核心贡献在于将局内局部的技能库、持久化的行动手册以及晋级规则作为彼此分离的对象加以维护。在一个包含六个里程碑的 Minecraft 科技树基准测试上，所选行动手册在八局计划对局中平均记录到 4.88 个里程碑，优于初始行动手册的 4.00 以及 Voyager 风格对照方法的 3.50，其中无可分析对局记录的计划对局计为零分。

---

## 250. Reflection-Conditioned Teacher-Student Test-Time Reinforcement Learning

**arXiv ID:** 2612.46050 | [PDF](https://arxiv.org/pdf/2612.46050v1)

**作者:** Jianghao Wu `[一作]` (Monash University), Yasmeen George `[通讯]` (Monash University)

**关键词:** `Machine Learning` `Domain Adaptation` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text`

本文研究了在测试阶段仅利用模型自生成的推理轨迹来适配大语言模型的难题，该场景下无法获得真实标签、可执行的验证器或可信的奖励模型。作者指出已有方法存在两个关键缺陷：基于自一致性的目标函数往往用同一批仅含查询的采样同时用于定义伪奖励和获取梯度更新，这会将不可靠的一致性放大为过度自信的监督信号；而标准的策略梯度目标函数对所有 token 统一施加轨迹级优势，尽管可能只有一小部分 token 决定了最终答案。为解决这些问题，作者提出了 RCTS——一个反思条件化的师生框架，它以单一策略快照承担两种上下文角色：仅含查询的学生采样刻画模型的初始行为，而反思条件化的教师采样则作为结构化参考。RCTS 从教师采样中构造教师加权的答案分布，为学生轨迹赋予软一致性分数，并引入跨组 token 散度（Cross-Group Token Divergence）来识别与教师分布偏离最大的学生 token。最终的策略更新采用掩码选择性 GRPO，仅作用于这些被选中的仅含查询的学生 token，并以相对于基础策略的 KL 锚定项进行正则化。在数学推理和知识密集型问答任务上的实验表明，RCTS 能够持续提升冻结模型的性能，并与具有代表性的无标签测试时适配基线方法相当。

---

## 251. Physically Aware Post-Training for Diffusion-Based Protein Dynamics

**arXiv ID:** 2612.46024 | [PDF](https://arxiv.org/pdf/2612.46024v1)

**作者:** Haolin Cong `[一作]` (Carnegie Mellon University), Niloofar Mireshghallah `[通讯]` (Carnegie Mellon University)

**关键词:** `Artificial Intelligence` `Generation` `Drug Discovery` `Protein Structure Prediction` `Computational Efficiency` `Diffusion model` `Biomedical Data` `Sequential` `Benchmark` `Physics Related`

自回归扩散模型已被提出作为经典分子动力学（MD）的一种更快替代方案，用于模拟微秒尺度的蛋白质动力学，但此类模型存在误差累积和结构随时间退化的问题。为解决这些问题，作者提出了SPARC-MD，一种全原子MD扩散模型，采用一种新颖的物理感知后训练方法进行训练，该方法（1）仅使用教师强制和均方误差损失即达到接近最先进水平的系综精度，（2）通过短程展开模拟推理式误差，缓解自回归误差累积，（3）通过在推理采样器的去噪步骤中反向传播物理损失梯度来施加局部几何约束。在ATLAS基准测试上，SPARC-MD取得了最先进的性能，在蛋白质柔性和分布精度方面均有显著提升，同时速度比先前方法快1.57倍。此外，与基线方法相比，该方法将能量波动的幅度降低了70%，漂移降低了67%，同时使局部结构有效状态的占比提高了2.13倍。总体而言，SPARC-MD能够高效生成可再现系综特征并满足局部结构约束的蛋白质轨迹，朝着生物学上准确的基于扩散的分子动力学迈出了一步。

---

## 252. Parity Learning Beyond Constant Passes

**arXiv ID:** 2612.46031 | [PDF](https://arxiv.org/pdf/2612.46031v1)

**作者:** Chunran Zhang `[一作]` `[通讯]` (Southwest Jiaotong University), Chunran Zhang (Southwest Jiaotong University)

**关键词:** `Computational Complexity` `Computational Efficiency`

本文在有序分支程序模型下，研究了以固定顺序对数据执行 P 趟扫描时，从 F_2^n 上的配对 (a_i, a_i·x) 中恢复隐藏向量 x 所需的空间复杂度。对于充分大的 n 以及处于 n+1 到 2^{⌊n/1024⌋} 范围内的 m，作者证明所需空间为 Θ(n + n²/P) 比特，且对所有 P ≥ 1 一致成立。他们进一步表明，当仅有 n 个配对时，即使允许使用无限空间也无法完成恢复；并且只要空间与趟数之积为 o(n²)，成功概率就会降至至多 2^{-Ω(n)}。这给出了 Lyu、Tal、Wu 和 Yang 在 FOCS 2023 上提出的一个问题的否定答案。下界论证的思路是：在各区间上并行地运行各趟扫描，在似然比首次超过给定界时于区间端点处切断带子，然后针对一个固定的秘密值和预先指定的边界状态，独立地验证三个部分。上界构造则维护由前 n 行所构成矩阵的各次幂的投影，表明即使该矩阵奇异，额外一行也已足够。

---

## 253. Marker-Free Infrastructure-Based Localization of Multiple Ground Robots with Two Stereo Depth Cameras

**arXiv ID:** 2612.46003 | [PDF](https://arxiv.org/pdf/2612.46003v1)

**作者:** Muhammad Rizwan `[一作]` (Artificial Intelligence Technology Centre), Muhammad Ahmad Kamran `[通讯]` (Artificial Intelligence Technology Centre)

**关键词:** `Robotics` `Object Detection` `Object Tracking` `Pose Estimation` `Depth Estimation` `Robotic Intelligence` `Autonomous Driving` `Simultaneous Localization and Mapping` `Image` `Video`

作者研究了在无标记、无需专用相机安装条件下，于实验室环境中对多台异构地面机器人进行精确定位的问题。他们提出了一种无标记系统，使用两台立体深度相机监测一个8×3米的场地：在相机图像中检测机器人，由立体深度估计其三维位置，将测量值映射到统一的地面坐标系，并融合两台相机的观测以维持机器人轨迹。一项关键贡献是给出了几何推导，消除了将机器人抬高的机体误当作地面位置所引入的与高度相关的偏差；该修正通过把测量点投影到已标定的地面平面上实现。在留一法标定（抖动0.3厘米）条件下，对34个地面位置、68段静止机器人录像的测试中，该修正将平均定位误差从14.4厘米降至5.8厘米——与刚性三维标定的精度相当——而在进一步消除逐相机、逐类别的偏移后降至4.9厘米。实时跟踪器最初在23.5%的步数中于静止机器人附近产生重复轨迹，但通过将每台相机限定在其标定范围内并合并邻近的同类轨迹，该比例降至4.4%；在四次单台移动机器人的运行中，机器人在每一步均被成功跟踪。该系统每台相机的运行速度约为每秒30帧。

---

## 254. Failure-Driven Flywheel

**arXiv ID:** 2612.46009 | [PDF](https://arxiv.org/pdf/2612.46009v1)

**作者:** Heliang Pu `[一作]` (FMC3 Robotic Service GmbH), Cheng Chi `[通讯]` (Renmin University of China)

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Domain Adaptation` `Optimization` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `World Model` `Supervised Fine-Tuning` `Image` `Multimodality` `Sequential` `Benchmark`

本文针对以下问题展开研究：在合成演示数据上训练的策略可能在脚本化专家能够完成的任务上失效，而在仿真中成功的策略在真实机器人上也可能失败；作者将此类失败归因于三个层面——训练数据、训练流程与动作执行管线。作者团队（fmc3-no1）针对 RoboSynChallenge 2026 提出的方案实现了一种"失败驱动的飞轮"机制：每一轮迭代都在目标环境中评估策略，借助大语言模型辅助诊断失败原因，并对能够消除这些失败的最早一层进行修改。在数据层面，该方法拓宽了场景范围，使专家策略变为闭环，补充了来自注入误差的恢复演示（这些误差在训练时被屏蔽），并利用 GPT-6 Astra 与 Fable 5.2 将模拟器与真实机器人数据对齐。在表征层面，训练分三个阶段进行：在约 16,000 条对齐的合成演示上进行十任务预训练、与真实机器人数据联合训练，以及逐任务微调。在执行层面，对动作块进行平滑处理，并加入仅依赖观测的规则。同一飞轮机制被应用于两个竞赛轮次以及两类策略族——在留出仿真中评估的视觉-语言-动作模型，以及部署在真实机器人上的世界动作模型。在 1.6 倍拓宽场景范围下的七项任务中，所提交的策略取得了 77.1% 的平均成功率，而拓宽前的基线为 46.7%。该方案在十项双臂任务的两次官方评估中均排名第一，在留出仿真中得分为 69.3、成功率为 80.8%，在真实机器人上完成 156/200 次试验（78.0%）。

---

## 255. ToNiC: Tone-Noise Correction With Annotation Channels Estimated From Repeated Transcriptions for Fongbe Speech Recognition

**arXiv ID:** 2612.46020 | [PDF](https://arxiv.org/pdf/2612.46020v1)

**作者:** Mikaël A. Mousse `[一作]` `[通讯]` (Université de Parakou), Mikaël A. Mousse (Université de Parakou)

**关键词:** `Computation and Language` `Recognition` `Data-Centric Learning` `Transformer` `Audio` `Text`

本文研究Fongbe语语音识别训练转写中声调附加符号缺失的问题：同一录音的两份独立转写在约4%的声调上存在分歧，主要原因是高声调未被标注。作者提出ToNiC（声调噪声校正）方法，即对基于CTC的识别器声调层施加的前向损失校正，其中噪声通道在训练前由重复转写通过方向性估计器估计并随后固定，既不需要干净标签，也不需要已知真实噪声率。在JML-fon-speech-v1数据集上，采用说话人不相交划分、对三种自监督编码器进行40次微调并配合说话人级配对自助检验进行评估，结果表明该估计器在任何训练开始之前即可在10%以内恢复遗漏率。在人为对高声调施加10%–30%遗漏的受控实验中，ToNiC在30%遗漏设置下于两种噪声实现中分别将声调错误率降低1.68和0.66个百分点，将已标注高声调的比例从84%–89%恢复至98%，并与真实通道相差不到0.25个百分点；当在训练过程中对通道进行修正时，其效果达到或超过真实通道，分别降低1.95和1.06个百分点。该方法对误设情形具有稳健性：即使噪声率被错误估计为真实值的两倍，仍能保留使用真实通道所获增益的75%。相比之下，在常规最小噪声惩罚下联合学习通道会因不可辨识性而退化为恒等映射，而对称估计、标签平滑和广义交叉熵均无法解决标注不足的问题。在已发布的标签上，噪声约为2%，无需校正，且基线模型的高声调比例可作为判断是否需要校正的诊断信号。代码、运行日志以及一个声调感知的XLS-R识别器均已公开发布。

---

## 256. Tiny Chess Networks Without Explicit Search

**arXiv ID:** 2612.45989 | [PDF](https://arxiv.org/pdf/2612.45989v1)

**作者:** Akrit Woranithiphong `[一作]` `[通讯]`, Akrit Woranithiphong

**关键词:** `Machine Learning` `Computational Efficiency` `Knowledge Distillation` `Transformer`

本文挑战了"国际象棋网络必须达到一定规模才能在不使用树搜索的情况下胜任对弈"这一假设，证明具备胜任水平的对弈能力在远小于此前预期的模型规模下即可实现。作者采用了多种技术，包括策略蒸馏、Transformer 模块循环复用、带重生长的剪枝以及特征工程的额外规则输入，生成了参数量从 5k 到 97.9 万不等的网络。在 8,499 个权重（以 fp16 存储并配合 1 比特掩码时约 20.9 KB）的规模下，其网络即可与 Stockfish 最低设置（1320）平分秋色；而在 16,498 个权重时，模型则明显击败 Stockfish 1320，并可与 Maia 1900 势均力敌。这些结果表明，百万参数以下的无搜索模型能够取得出人意料的强大对弈水平，这与早期小型模型中观察到的实力急剧下降形成鲜明对比。

---

## 257. Can Embodied Agents Proactively Take Socially Appropriate Actions?

**arXiv ID:** 2612.46056 | [PDF](https://arxiv.org/pdf/2612.46056v1)

**作者:** Yuto Shibata `[一作]` (Keio University), Yusuke Hirota `[通讯]` (NVIDIA)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Safty and Privacy` `Transformer` `Vision Language Model` `Agentic AI` `Multimodality` `Video` `Text` `Benchmark`

本文研究了具身智能体在家庭环境中与人互动时能否主动采取符合社会规范的行为，并指出以往的具身基准仅测试了智能体是否会避免伤害人类，而非它们是否会自主地对人类作出回应。作者提出了EMBSOCIALBENCH基准，由人类标注者描述他们在各种社会情境下会如何应对，若智能体的行为方式与之相同则被视为行为得体。评估在一个模拟家居环境中进行，由视觉-语言模型控制一个仿人智能体，涵盖从紧急情况到日常活动的121个场景，并使用录制的人类动作数据。在对五个前沿视觉-语言模型的测试中，作者发现，在需要作出回应的场景中，智能体平均仅在32%的情况下表现出恰当的社会行为，且往往在注意到有人可能需要帮助后仍继续执行既定任务。此外，作者识别出一种具身的"计划—执行"差距：在相同的初始观察下，当智能体必须通过动作控制机器人时，其恰当行为的比率比仅描述自身会怎么做时低12个百分点，这表明当前的视觉-语言模型智能体缺乏通过身体行动来展现社会性行为的能力。

---

## 258. How the storage format of methylation knowledge affects the accuracy and efficiency of AI agents

**arXiv ID:** 2612.46034 | [PDF](https://arxiv.org/pdf/2612.46034v1)

**作者:** Daanish Aleem Qureshi `[一作]` (Yale University), David van Dijk `[通讯]` (Yale University)

**关键词:** `Computation and Language` `Computational Efficiency` `Data-Centric Learning` `Retrieval` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Graph` `Text` `Biomedical Data` `Benchmark`

AI智能体通过查询数据库和知识图谱来回答生物学问题，但知识存储格式如何影响其准确性与效率尚未被量化。为此，作者针对DNA甲基化数据（一个需要结构化检索的领域）开展了一项关于不同数据存储格式的对照研究，并构建了MethylGraph——一个包含超过13.1万个实体和76.6万条边、涵盖DNA甲基化概念与文献的多层异质知识图谱。在保持底层事实不变的前提下，作者让同一智能体分别使用MethylGraph或另外四种存储格式，并在MethylForms（一个源自现有DNA甲基化数据库、包含701个问题的基准）上比较其准确率与词元消耗。对于常规问题，以gpt-5.6-luna为模型时，MethylGraph的准确率与SQL相当（97.7%对98.3%，差值的95%置信区间为-1.7至0.5），同时词元用量减少32%。对于跨越多种关系类型的长路径问题，MethylGraph的准确率比SQL高出52.3%（100%对47.7%，95%置信区间为42.4至62.1），词元用量减少83%，表明在此类问题上图遍历优于SQL；开源权重模型Qwen3.8-27B在这些问题上同样表现出使用MethylGraph时更高的准确率。作者将公开MethylForms及相关代码。

---

## 259. Meaningful Probabilistic Data Deletion Under Dependencies

**arXiv ID:** 2612.46011 | [PDF](https://arxiv.org/pdf/2612.46011v1)

**作者:** Vishal Chakraborty `[一作]` (University of California, Irvine), Arnav Abhijit Dhariya `[通讯]` (University of California, Irvine)

**关键词:** `Databases` `Safty and Privacy` `Data-Centric Learning` `Tabular`

从数据集中删除某个敏感值，并不能阻止攻击者利用已知的依赖关系从保留数据中重新推断出该值，而阻断此类泄露往往需要进行额外的删除。近期的一项工作形式化提出了一种称为"语义擦除抗泄露"（Semantic Erasure Against Leakage，Seal）的保证，它要求攻击者对已删除值的信念不超过其仅基于背景知识所得的先验；然而，强制满足 Seal 会导致大量过度删除，因为只要某些数据使信念略微超过先验就会被抑制。作者研究了"微分语义擦除"（Differential Seal，Diff-Seal）这一松弛形式，它将攻击者信念的增长限制在用户选定的乘性因子之内，其中攻击者既可观察保留数据，也可观察删除模式（即哪些单元格被删除）。该界限对任何依赖背景知识和已知依赖关系进行推断的攻击者均成立；作者将精确依赖与近似依赖建模为加权规则，以约束这些依赖关系从保留数据所支持的推断，同时通过掩码隐私（masking privacy，一种微分隐私风格的保证）单独控制来自删除模式的泄露。他们证明了这些界限如何复合，设计了两种满足 Diff-Seal 的机制，并确立了任何满足掩码隐私的机制在将其掩码适配于被删除值时的能力上限。实验方面，在七个数据集上，将信念上限设为基线先验的 1.25 倍，可避免最小化 Seal 掩码所导致的辅助删除的 33% 至 65%。

---

## 260. Idle-Frame Removal Can Erase Gripper Events: A Data-Export Pitfall in Vision-Language-Action Fine-Tuning

**arXiv ID:** 2612.46019 | [PDF](https://arxiv.org/pdf/2612.46019v1)

**作者:** Xinlei Li `[一作]` (Northeastern University), Xian Li `[通讯]` (Northeastern University)

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Vision-Language-Action Model` `Supervised Fine-Tuning` `Multimodality` `Sequential`

本文指出了视觉-语言-动作（VLA）模型微调中的一个数据导出陷阱：标准的预处理步骤——删除机械臂几乎静止不动的空闲帧——可能会无意中删除策略学习"何时驱动夹爪"所需的时间上下文。作者表明，由于操作员通常在夹爪事件发生前刚刚停下机械臂，因此"去除停顿"的规则往往会在事件边界处恰好截断演示数据，即便导出器本身被设计为在每次夹爪状态变化前后各保留一秒的保护窗口也无济于事。在其堆叠与倾倒任务的导出数据中，分别有49%和29%的夹爪事件起始于截断点前三行之内，或被完全丢弃；而在不做停顿删除重新导出后，这一比例分别降至5.6%和3.1%。在开环回放中，使用被截断数据微调的模型预测出的受影响事件数量远少于对照（倾倒闭合：45% 对 97%；堆叠释放：53% 对 95%）；在一项针对 UR12e 机械臂的初步研究中，使用截断数据训练的倾倒模型从未成功抬起罐子（0/5 次试验），而重新导出后训练的模型在 10 次试验中成功 5 次；使用截断数据训练的堆叠模型仅在 1/5 次试验中将方块释放到目标上方，而重新导出后的模型为 4/5 次，且能将方块保持 46 秒以上。作者提供了一套可在训练前对导出数据进行核查的审计流程，并提出了一种保护窗口规则：在每次夹爪事件两侧各保留一秒，同时仍能去除 76%–90% 的停顿时间，不过该规则尚未在训练实验中得到验证。

---

## 261. Autoregressive Models Represent Multi-Token Numbers as Place-Scaled Helices

**arXiv ID:** 2612.45987 | [PDF](https://arxiv.org/pdf/2612.45987v1)

**作者:** Mukilan Karuppasamy `[一作]` (Fastcode AI), Arjun Jain `[通讯]` (Fastcode AI)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Vision Language Model` `Text` `Sequential`

本文研究了被传统分词器拆分为多个词元的大数值在自回归语言模型中如何表示，挑战了先前的一个假设，即整个数值可以从单一隐藏状态（通常是最后一个词元）中读取。作者证明，尽管最后一个词元的隐藏状态与该数值存在相关性，但它并不能因果性地控制其他数位，这促使他们对每个词元的隐藏状态逐一进行分析。他们发现每个词元都遵循一种螺旋结构，其周期随该词元所处位置值（place value）而缩放——作者将这一模式命名为"位置缩放螺旋"（Place-Scaled Helix）。与先前所提出的结构相比，该结构与数值表示的相关性更强，并且利用它对模型激活值进行干预能够成功改变输出的数位，从而确立了其因果相关性。该分析涵盖了单数位与多数位分词器，以及大语言模型和视觉语言模型在算术任务上的表现，揭示了一种适用于自回归语言模型的、具有普遍性的数值结构。

---

## 262. LeapStep: Learning to Reduce Recurrent Computation in Looped Transformers

**arXiv ID:** 2612.45988 | [PDF](https://arxiv.org/pdf/2612.45988v1)

**作者:** Xuanqi Zhang `[一作]` (University of British Columbia), Xiaoxiao Li `[通讯]` (University of British Columbia)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文研究了循环 Transformer 的计算中有多少可以被预测和规避，发现在八个循环模型中，对第一次隐状态更新（即残差）施加一个线性映射即可解释下一次更新中 23% 至 83% 的方差。作者在 Huginn（一个 35 亿参数的循环 Transformer）上研究了这种可预测性如何转化为更快的推理，并得到若干观察结果：单次更新即可预测轨迹将如何转向，在用第 2 次遍历预测第 32 次遍历状态时，平方误差的大部分降低来自对某种运动的预判，而这种运动是通过对当前更新做重缩放无法捕捉的；幅度相同的预测误差会根据其方向的不同而放大或抑制下一次更新；在 Huginn 上，基于状态和基于残差的预测器都能降低单步误差，但重复的状态校正会推迟提前退出，而残差校正则会加速提前退出。在这些发现的指导下，作者提出了 LeapStep：它从每次提前的残差中预测剩余的位移，并将该预测加到隐状态上，同时在经过校正的轨迹上重新拟合线性映射，因为每次校正都会改变后续遍历的输入。所有映射均以闭式解从冻结模型自身的轨迹中学习得到，无需标签或反向传播。在四个数学基准测试上，采用重新拟合的热启动的 LeapStep 在精度相当的情况下，将 Huginn 的解码深度相对于原生提前退出降低了 33.9%，并在批大小为 16 时相比原生提前退出实现 1.95 倍的端到端加速，相比固定 32 次遍历解码实现 3.5 倍加速。

---

## 263. After Cold Start: Why Post-Cutoff Items Still Miss the Candidate List

**arXiv ID:** 2612.45997 | [PDF](https://arxiv.org/pdf/2612.45997v1)

**作者:** Xiang Chen `[一作]` (Tongji University), Kong Wang `[通讯]` (Hunan University)

**关键词:** `Information Retrieval` `Recommendation System` `Retrieval` `Graph` `Sequential`

本研究考察了为何在模型训练截止日期之后首次出现的物品未能进入推荐候选列表，通过重放横跨六个领域的575,488条每日推荐请求展开分析。在148,869个具有至少20次历史交互的目标事件中，即便为每个锚点读取32个邻居并启用两跳检索，仍有54.62%未出现在前120个候选中；而在这些未命中的情形里，97.49%的情况下没有任何检索流提出过该物品。未命中的性质因领域而异：在Steam和MovieLens上，多数未命中物品在排名64之后存在直接边；而在四个Amazon品类中，多数未命中物品与近期锚点之间完全不存在直接边。一项事后实验通过改变排名33–64的邻居中允许纳入的部分发现，仅加入截止日期之后的邻居可使六个领域中证据充分目标的按用户平均覆盖率提升0.393–4.127个百分点，而在该策略基础上进一步加入截止日期之前的邻居则额外带来0.261–6.062个百分点的损失；在Steam上，选择性扩展挽回了完全扩展下丢失的4,330个早期命中中的4,281个，且截止日期之前物品的NDCG@10点估计在所有领域均出现下降。在另一项固定名额的测试中，个性化路径在全部六个领域均优于匹配的捐赠者路径，但在工业与科学领域这一唯一预先设定的本地比较中，近期流行度仍比个性化路径高出1.8921点（95%置信区间[1.4813, 2.3071]），表明至少在部分场景下近期流行度仍是更强的信号。

---

## 264. V2W: Vision-Guided Precision Dexterous Manipulation via Weight-Space Programming

**arXiv ID:** 2612.46069 | [PDF](https://arxiv.org/pdf/2612.46069v1)

**作者:** Haochen Liu `[一作]` (Huazhong University of Science and Technology), Cheng Cheng `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Robotics` `Object Tracking` `Robotic Intelligence` `Pose Estimation` `Optimization` `Vision Language Model` `Vision-Language-Action Model` `Image` `Video` `Multimodality` `Sequential`

本文研究了视觉引导的精密灵巧操作这一难题，该任务要求开放世界视觉感知与几何精确的闭环控制之间实现紧密耦合。作者指出，尽管近期的权重空间编程方法能够从基础模型合成神经控制器而无需梯度训练，但现有方法对固定场景几何是"盲"的，因为推理模型无法从零构建像素级视觉编码器。为克服这一局限，他们提出了V2W——一个无需训练、分三阶段的框架，将模块化视觉基础模型与权重空间编程相结合，以实现闭环视觉操作。在第一阶段，一个冻结的、与模型无关的视觉前端从机载相机视频流中提取结构化的三维几何表征和连续的目标轨迹，无需任务特定的微调。在第二阶段，多模态基础模型根据任务语义、机器人运动学和带几何锚定的视觉信息，合成一个有状态神经策略的初始架构与权重，在任何物理交互发生之前即编码运动轨迹与对齐先验。在第三阶段，在多次物理执行过程中，基础模型以离线方式检查多模态执行反馈，诊断错误并修正策略的权重与结构，整个过程无需示教、奖励函数、仿真器或梯度更新，且完全处于在线控制回路之外。该框架在一台物理六自由度机械臂上进行了验证，任务为在随机摆放、随机朝向、杂乱环境和执行扰动条件下完成精密的三脚电源插头插入，单个冻结的V2W控制器在第五轮即达到80.0%的盲插成功率，到第十四轮提升至95.5%。

---

## 265. Baram Technical Report: Real-Time Audio-Driven Talking-Avatar Video Generation

**arXiv ID:** 2612.46015 | [PDF](https://arxiv.org/pdf/2612.46015v1)

**作者:** Geonsu Lee `[一作]`, Younggun Lee `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Knowledge Distillation` `Data-Centric Learning` `Transformer` `Diffusion model` `Image` `Video` `Text` `Audio` `Multimodality`

本文提出了 Baram，一个拥有 61.4 亿参数的实时音频驱动虚拟人说话视频生成器，可依据单张参考图像、一条语音轨道和一段文本提示，生成 480p 分辨率、唇形同步的上半身视频。该系统构建于一个 50 亿参数的扩散 Transformer 之上：参考图像与前一视频块通过帧替换条件（frame-replacement conditioning）方式输入，语音通过添加到每个 Transformer 块中的音频模块注入，生成过程则按块逐步进行，采用经自强制（self-forcing）蒸馏得到的块因果式三步学生模型。训练使用了通过 VideoSF 流程从公开、内部及自行采集视频中筛选出的 42.1 万个真实片段（共 920 小时），另有 1.12 万个合成动画片段，取自作者发布的一个经人工审核的 1.13 万个片段语料库。有两项技术可在不进行额外蒸馏的情况下提升学生模型：一是经奖励训练的适配器，它能减少双向模型中的类相机抖动，并在合并入学生模型后将身份相似度从 0.754 提升至 0.822，同时降低背景抖动；二是对缓存参考键进行调度式位置更新，使 60 分钟长流在采样时间点更接近参考图像（LPIPS 从 0.272 改善至 0.132）。其服务栈在单块 GPU 上可维持三路并发的实时 480p 流，测试硬件为 H100 与 RTX PRO 6000。在一项静音的众包评测中，与一个开源权重系统和两个商业虚拟人系统相比，评审者对 Baram 的偏好优于两个商业实时服务，直接胜率分别为 70.6% 和 89.0%；而 Baram 与离线系统 LongCat-Video-Avatar 之间未表现出明确偏好差异（47.8%），后者的 Transformer 参数量为前者的 2.58 倍，在实测配置下实时因子为前者的 59.4 倍，且在风格化角色上仍更受青睐。作者已发布蒸馏后的权重与推理代码，供非商业用途使用。

---

## 266. From Pixels to Sounds -- Towards Native Omni-Modal Understanding

**arXiv ID:** 2612.46057 | [PDF](https://arxiv.org/pdf/2612.46057v1)

**作者:** Ningning Wang `[一作]` (University of Science and Technology of China), Xun Yang `[通讯]` (University of Science and Technology of China)

**关键词:** `Artificial Intelligence` `Representation Learning` `Transformer` `Large Language Model` `Vision Language Model` `Audio` `Video` `Text` `Multimodality` `Benchmark`

本文针对全模态理解这一挑战提出了NEO-Omni，一种原生全模态模型，它使跨模态交互直接在统一编码器无关（encoder-free）骨干网络中的音频、视觉和文本词元中自发涌现，而不依赖各模态独立的编码器。为捕捉跨模态的细粒度时序与语义关联，作者按时间顺序交错排列音频与视频词元，并扩展Native RoPE将其对齐到共享时间轴上。NEO-Omni通过渐进式训练方案从零构建听觉感知能力，估计额外使用810亿训练词元，训练路径从语音-文本对齐逐步推进到通用音频理解以及音视频推理。在两种参数规模（20亿和90亿参数）下的多项多模态任务评测中，NEO-Omni-9B在全部10个音频及音视频理解基准上平均超出无编码器架构的Gemma 4 12B Unified模型9.58分，即便是紧凑的NEO-Omni-2B也在其中8个基准上超越该模型，包括全部6个音视频基准。NEO-Omni-9B与同等规模的基于编码器的稠密模型相比仍具竞争力，凸显了原生全模态建模作为传统编码器架构替代方案的潜力。

---

## 267. Patches Hide Tests to Write: Deriving Trainable Test-Generation Tasks from Existing SWE Environments

**arXiv ID:** 2612.46058 | [PDF](https://arxiv.org/pdf/2612.46058v1)

**作者:** Dian Xie `[一作]` (The Hong Kong University of Science and Technology), Hanchao Yu `[通讯]` (Baidu)

**关键词:** `Machine Learning` `Data-Centric Learning` `AI Code Assistant` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Benchmark`

面向仓库级编程智能体的强化学习受限于可执行训练任务的稀缺供给，而现有扩充供给的工作要么筛选更多真实问题，要么人工制造新缺陷。本文观察到，每个问题修复实例本身已包含四类要素——问题描述、含缺陷的仓库快照、参考补丁与参考测试——并提出交换补丁与测试的角色，从而在不增加任何标注成本的情况下派生出互补的测试生成任务。为确保生成的测试是有意义的，而非以平凡方式满足"由失败转为通过"的状态（例如仅检查某行有缺陷的源码是否缺失），作者要求提交的测试在含缺陷快照以及参考补丁被破坏的快照上均须失败，而在修复后的快照以及源码的行为等价改写版本上均须通过。将该转换应用于三个在缺陷与测试来源上各异的实例集合，共产出30,605个失败转通过的测试生成任务，其中23,520个通过了验证器审计。在两类任务上进行共40步的联合强化学习（总计约使用480个任务），将Qwen3.5-9B在SWE-bench Verified上的表现从48.2%提升至54.1%，在TDD-Bench Verified上从38.2%提升至43.7%，优于仅在单一任务上训练。由此构建的数据集SWE-Flip已公开发布。

---

## 268. HomeHazard3D: Benchmarking Robot Safety and Reliabilityin Reconstructed 3D Household Scenes

**arXiv ID:** 2612.46049 | [PDF](https://arxiv.org/pdf/2612.46049v1)

**作者:** Zhuowen Yin `[一作]` (Institute of AI for Industries, Chinese Academy of Sciences), Yinxing Xue `[通讯]` (Institute of AI for Industries, Chinese Academy of Sciences)

**关键词:** `Robotics` `Safty and Privacy` `Robotic Intelligence` `Generation` `Data Synthesis` `Vision Language Model` `Agentic AI` `Image` `Multimodality` `Benchmark`

在复杂家庭环境中评估具身智能系统的安全性与可靠性十分困难，因为在物理硬件上测试危险的机器人交互行为代价高昂且存在风险。为解决这一问题，本文提出了HomeHazard3D——一个交互式三维基准测试平台，其涵盖多种家庭环境，涉及六大类直接与间接危险场景，旨在对具身智能的风险感知与可靠性进行系统性评估。该基准测试的环境通过SafeGen框架构建，这是一个双智能体系统，能够从单张RGB图像自动重建三维场景：其中生成器（Generator）负责生成结构化场景规格并在OmniGibson模拟器中实例化，而独立的审计器（Auditor）则评估视觉保真度、物理合理性及危险场景的保留程度，以指导迭代优化。对14个具身智能模型的基准测试结果表明，平均不安全率达到34.9%，平均失败率达到41.4%，凸显了当前模型在安全、可靠地应对危险家庭环境方面仍存在显著局限。

---

## 269. OrbitTune: Input-Output Task-Orbit Symmetrization for Reliable Fine-Tuning of Tabular Foundation Models

**arXiv ID:** 2612.46040 | [PDF](https://arxiv.org/pdf/2612.46040v1)

**作者:** Jiansheng Li `[一作]` (Stable-ai), Peng cui `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Classification` `Optimization` `Domain Adaptation` `Transformer` `Supervised Fine-Tuning` `Tabular` `Benchmark`

表格基础模型的微调通常只在下游表格的单一表示下优化性能，而特征尺度、类别编码、类别标签ID以及目标单位实际上都只是同一预测任务的任意坐标。作者提出OrbitTune，一种输入—输出的任务轨道（task-orbit）目标函数，它通过对查询特征、上下文特征、上下文标签和查询目标进行一致的重新参数化，在等价的任务视图之间微调模型，随后在解码回原始输出坐标后评估预测，从而在保留语义监督的同时促使模型在不同任务表示下给出一致的预测。论文证明了固定任务下的语义保持性，并在任务轨道对称先验下刻画了贝叶斯等变性。在受控的结构因果模型分类任务上，标准微调表现出置信度饱和与损失集中现象，而OrbitTune改变了样本层面的训练动态，并改善了负对数似然和校准误差；对查询移除以及在整个更新过程中进行任务视图替换的消融实验，支持了在OrbitTune下变得更具多样性的样本的有效性。在TabZilla基准上，对于LimiX-16M和TabPFN-2.5两种模型，OrbitTune在平均准确率、AUC和宏平均F1上均优于全参数微调以及所评估的数据增强基线；在TabArena上，其两种骨干网络变体在参与比较的方法中取得了最高的分类Elo积分点估计，这支持了任务级输入—输出重新参数化是适配表格基础模型的一种实用策略。

---

## 270. FLASHLight: Preserving Accepted Prefixes in Low-Bit Speculative Decoding

**arXiv ID:** 2612.46042 | [PDF](https://arxiv.org/pdf/2612.46042v1)

**作者:** Taehyun An `[一作]` (Sungkyunkwan University), Dongkun Shin `[通讯]` (Sungkyunkwan University)

**关键词:** `Computation and Language` `Computational Efficiency` `Compression` `Optimization` `Transformer` `Large Language Model` `Text`

本文研究了低位宽投机解码中由量化引起的后缀衰减问题：在基于基旋转一致的训练后量化（Aligned PTQ）下，W4A4 草稿量化相对于 16 位草稿会在较靠后的位置上造成条件接受率差距扩大。作者提出 FLASHLight，将 W4A4 草稿量化重新定义为选择一种针对实际部署的验证器进行优化的低位宽表示，而非仅仅重建高精度草稿模型。在冻结目标模型与草稿模型权重的情况下，FLASHLight 先对量化敏感的接口进行校准，随后利用验证器引导以及一个旨在保留已接受前缀的前缀耦合重叠目标，选择一个独立的草稿基。在 DFlash 和 DSpark 上跨六个数据集的评估表明，FLASHLight 达到了与相同 W4A4 目标模型配对的 16 位草稿的贪心解码接受长度的 99.0%–100.2%，相比 Aligned PTQ 将平均接受长度提升了 16.1%–23.8%。在单张 RTX 4090 上进行贪心解码时，FLASHLight 在批大小为 1 的情况下，平均端到端吞吐量比参考方法高出 36.2%–36.7%；在 T=1 随机采样下，其平均接受长度相比 Aligned PTQ 提升 7.7%–14.6%，并在批大小 1–16 的范围内，端到端吞吐量比 W4A16 草稿高出 2.9%–28.4%。

---

## 271. PATH: Policy Learning for Audio-Grounded Tool Use in Hop-Aware Agentic Retrieval-Augmented Spoken Question Answering

**arXiv ID:** 2612.46021 | [PDF](https://arxiv.org/pdf/2612.46021v1)

**作者:** Yuwen Wang `[一作]` (University of Science and Technology Beijing), Xinyuan Qian `[通讯]` (University of Science and Technology Beijing)

**关键词:** `Artificial Intelligence` `Retrieval` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Audio` `Text` `Multimodality` `Benchmark`

现有的口语问答（SQA）基准大多是闭卷式的，其答案仅凭语音本身即可得出，而现实世界中的问题往往需要外部且可能随时间变化的知识。为弥补这一空白，作者定义了一种新的任务设定，称为智能体检索增强型口语问答（RagSQA），在该设定中，大型音频-语言模型（LALM）必须识别语音线索、判断是否需要检索、构造查询，并对检索到的证据进行推理。为学习这一策略，他们构建了 RagSQA-Corpus，包含 11,332 条基于音频的工具调用轨迹，覆盖 38.68 小时的音频；并提出了面向音频锚定工具调用与自适应检索跳数的策略学习框架（PATH）。他们还发布了 RagSQA-Bench，这是一个实时联网推理的评测基准，包含 1,189 个留出样本，涵盖直接作答、单次检索和多次检索三类问题。在实时联网推理条件下，PATH 的整体 F1 分数相比直接作答提升了 38.4 个点，相比使用相同 Qwen2-Audio 主干模型的智能体框架提升了 40.2 个点，表明该框架能有效地将网络搜索从一种可调用的工具转变为面向 SQA 的音频锚定检索策略。数据与代码即将发布。

---

## 272. Patch2Fly: Aligning Visual Tokens with Action Space for Aerial Vision-Language Navigation

**arXiv ID:** 2612.46016 | [PDF](https://arxiv.org/pdf/2612.46016v1)

**作者:** Yuqi Hu `[一作]` (Beijing University of Posts and Telecommunications), Lei Jin `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Image` `Text` `Multimodality`

现有大多数面向空中导航的视觉-语言-动作模型依赖行为克隆，仅在每个决策步用专家实际执行的单一动作来监督模型，从而未能充分利用专家后续轨迹中隐含的局部导航意图以及同步观测所捕捉的场景几何信息。为解决这一问题，Patch2Fly 提出了一种稠密动作监督框架，利用相机几何将前视与下视图像中的每个图像块映射为一个块级动作，该动作由固定长度的三维位移及相应的偏航旋转构成，从而在视觉词元与候选飞行动作之间建立一一对应关系。训练过程中，由专家轨迹上的前瞻点导出的进度图（Progress Map）与由同步深度观测生成的净空图（Clearance Map）共同对视野内每个候选动作的任务进度与碰撞风险进行监督。推理阶段，模型仅需两路 RGB 视图和一条语言指令，即可在单次前向传播中同时预测上述两种图以及到达概率，随后由控制器在视野与净空约束下进行闭环决策。在 UAV-Need-Help 的已见场景、未见物体和未见地图三个划分上，Patch2Fly 的闭环导航成功率分别为 77.79%、74.88% 和 59.29%，其中未见地图划分在净空尺度校准后提升至 66.18%；该方法在仅使用离线专家演示进行训练的模仿学习方法中取得了最高的成功率。

---

## 273. After the Lookup: Temporal Query Rebasing for Long-Horizon Memory

**arXiv ID:** 2612.45998 | [PDF](https://arxiv.org/pdf/2612.45998v1)

**作者:** Jiayu Ying `[一作]` `[通讯]` (East China Normal University), Jiayu Ying (East China Normal University)

**关键词:** `Computation and Language` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Sequential` `Benchmark`

本文研究了在长程记忆任务中，当记忆系统逐步完成原始用户请求的部分内容时，向语言模型提出的问题应如何随之演化，并将检索视为一种部分查询执行的形式。作者观察到，扩展历史记录会改变定位过去状态所需的相对时间偏移，而底层的阅读任务本身保持不变；为此，他们提出了时间查询重定基（Temporal Query Rebasing，TQR）——一种无需训练的方法，该方法依据记忆系统已达到的状态重新表述历史问题，通过识别界定时间偏移的事件序列，并扣除检索过程中已解决的部分，使模型能够专注于剩余的信息需求。在使用 Qwen3-4B 时，TQR 在 Git Commits、Wiki Revisions 和 bAbI 上分别比最强基线高出 6.28、6.70 和 21.19 个百分点；这些提升在使用 Qwen3.6-35B-A3B 时依然保持，且 TQR 在该模型下于全部三个数据集上均取得了当前最优性能。在 ValidMem 上，TQR 比最强基线高出 5.58 个百分点。

---

## 274. Model-Specific Selection of Key and Value Codebooks for 2-Bit KV-Cache Quantization

**arXiv ID:** 2612.45999 | [PDF](https://arxiv.org/pdf/2612.45999v1)

**作者:** Meng Xie `[一作]` `[通讯]`, Meng Xie

**关键词:** `Artificial Intelligence` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

两位键值缓存量化通常对所有模型采用单一的重建码本，然而使语言模型损失最小化的码本在键与值之间、以及在不同模型家族之间可能存在差异。本文研究一种离线流程：为每个模型分配一对固定的键码本与值码本，该码本对由一个较小的候选集依据在留出校准序列上、在两种残差窗口设置下取平均的联合负对数似然最小化来选定，随后统一应用于所有层、数据集和残差窗口。候选集包含一个硬端点码本以及两个在内层拟合加权上有所不同的软端点码本。在三个约30亿参数、经指令微调的模型上，于WikiText-2和C4上进行评估，所选配对使测试困惑度的几何均值相对于KIVI降低28.53%，相对于硬端点量化降低21.30%，相对于将尾部加权软端点码本同时用于键和值降低6.34%；扩展候选集相比仅在硬端点与尾部加权软端点配对之间选择，又带来1.59%的几何均值困惑度下降。按注意力输出误差（原先指定的验证准则）进行选择时，始终将硬端点码本分配给键、将尾部加权软端点码本分配给值，而所选配对使几何均值困惑度相对于该准则降低9.50%。然而，所选配对并非在每个测试设置下都是最优候选，若干成对差异的置信区间包含零，且模型间差异的成因仍未确定。

---

## 275. Support and Order in Finitely Supported $M$-sets over Monoids of Finite Substitutions

**arXiv ID:** 2612.45994 | [PDF](https://arxiv.org/pdf/2612.45994v1)

**作者:** M. Haddadi `[一作]` (Semnan University), Kh. Keshvardoost `[通讯]` (Velayat University)

**关键词:** `Logic in Computer Science`

本文介绍了一个有限支撑 M-集的框架，其上配备有等变偏序，其中 M 是有限替换幺半群 Sb 的一个子幺半群，该幺半群同构于固定两个指定原子的有限更名映射所构成的子幺半群。所给出的表示被证明能够保持有限支撑，并将最小有限支撑（若存在）映为最小有限支撑。文中研究了偏序与支撑预序之间的两个相容性条件：序细化支撑（ORS）与支撑细化序（SRO）。结果表明，该有序范畴及其 ORS 子范畴具有所有有限极限，而 SRO 子范畴则未必具有二元积。文中在有序范畴及其 ORS 子范畴中刻画了单态态射与满态态射，而这些刻画在 SRO 范畴中可能不成立。当 M 为群时，在有限支撑 M-集与带保支撑态射的 SRO 有序 M-集之间建立了一个伴随。该框架适用于各类幺半群，并为名义域理论与名义逻辑奠定了基础。

---

## 276. Late-Life Prediction of Turbofan Remaining Useful Life from Multisensor Records across Operating Regimes

**arXiv ID:** 2612.45985 | [PDF](https://arxiv.org/pdf/2612.45985v1)

**作者:** Sungsoo Kim `[一作]` (KC FutureTech), Howoong Lee `[通讯]` (Hoseo University)

**关键词:** `Machine Learning` `Anomaly Detection` `Representation Learning` `Time Series` `Sequential` `Benchmark`

本文研究了涡扇发动机剩余使用寿命（RUL）预测所面临的难题：在寿命末期高估RUL会干扰计划性维护，而运行工况的变化会掩盖温度和压力传感器读数中的退化信号。作者提出了一种处理流程，先将不同工况下的传感器读数进行对齐，并采用发动机记录终端感知投影方法（TAPER）来捕捉多传感器退化模式及其近期变化，随后将该表示与退化历史一并输入单一预测器。在C-MAPSS基准数据集和更新的N-CMAPSS数据集上的评估表明，当聚焦于每次测试运行寿命的最后10%时，相对于各基准上表现最佳的未校准基线，TAPER流程在匹配测试观测点处的平均绝对误差（MAE）在C-MAPSS FD002上降低了47.5%，在FD004上降低了69.2%，在N-CMAPSS上降低了53.6%，其中平均过度预测的下降构成了这些增益的主要来源。然而，在N-CMAPSS上该方法也暴露出局限性：其早期寿命阶段的MAE比已有方法高出16.8%–33.0%，且总体MAE比所比较方法中最低的总体MAE高出5.7%，这表明该数据集上寿命末期的性能改善是以早期寿命精度下降和总体性能略有变差为代价的。

---

## 277. Not a Lottery but LOTTERY: Locally Optimized Trimmed Tyler's Estimator for Robust Multi-View Geometry

**arXiv ID:** 2612.46017 | [PDF](https://arxiv.org/pdf/2612.46017v1)

**作者:** Archisman Bandyopadhyay `[一作]` (University of Minnesota Twin Cities), Gilad Lerman `[通讯]` (University of Minnesota Twin Cities)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Pose Estimation` `Image`

本文研究从含有误匹配（外点）的点对应关系中估计多视图张量（包括基本矩阵）的问题，该任务通常由RANSAC处理。作者提出LOTTERY，一种全局且确定性的替代方法，它通过结合截尾Tyler估计量（TTE）与局部优化（LO）同时利用所有对应关系。估计问题被建模为鲁棒子空间恢复问题：校正后的对应关系对张量施加线性方程，其中内点和外点均以整个对应关系为单位，每个对应关系贡献一组系数向量。TTE迭代地执行Tyler加权最小二乘，同时将当前被估计为误匹配的对应关系的权重乘以因子γ<1予以降权。作者证明，在无噪内点且初始化良好的条件下，在适当的数据条件下（包括内点比例处于鲁棒子空间恢复已知最坏情形困难区间内时），TTE可收敛到真实张量（在尺度意义下）。局部优化流程进一步对若干γ值下获得的相机配置进行精化，然后选出最优者。作者展示了该方法在基本矩阵以及三焦点张量和四焦点张量上的最先进性能。

---

## 278. Exact Minimax Risk for Locally Private Unbiased Mean Estimation in the High-Privacy Regime

**arXiv ID:** 2612.46025 | [PDF](https://arxiv.org/pdf/2612.46025v1)

**作者:** Hyun-Young Park `[一作]` (Korea Advanced Institute of Science and Technology), Si-Hyeon Lee `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Information Theory` `Safty and Privacy` `Optimization` `Tabular`

本文研究了在局部差分隐私（LDP）约束下对有界标量数据的经验均值进行无偏估计的问题，并在高隐私区间 0 < ε ≤ 0.712 内以闭式形式刻画了精确的极小化均方误差（MSE）。在可达性方面，作者提出了一类带随机抖动的符号机制：其中每个机制都对 Kalinin 和 Steinberger（2025）的符号机制施加一个随机阈值，并同时利用私有化后的符号与所选阈值来估计输入；作者证明该类中所有无偏机制均具有恒定的逐点 MSE，通过对阈值分布最小化该常数即得到优化后的抖动符号机制。在不可达性（逆命题）方面，恒定逐点 MSE 的性质将极小化最优性的证明归结为寻找一个先验分布，使优化机制在该先验下为贝叶斯最优。作者通过要求优化机制与一个保持隐私性和无偏性的简单修改版本具有相同的贝叶斯 MSE，在零均值先验中识别出一个候选先验，并在该先验下推导出贝叶斯 MSE 的对偶下界，从而表明优化机制在整个高隐私区间内均达到该下界。

---

## 279. Allocating Fallow Land by Scoring Auction: Losses, Limits and Repairs

**arXiv ID:** 2612.46002 | [PDF](https://arxiv.org/pdf/2612.46002v1)

**作者:** Garima Shakya `[一作]` (Indian Institute of Technology Palakkad), Lakshay Verma `[通讯]` (Ahmedabad University)

**关键词:** `Computer Science and Game Theory` `Optimization` `Computational Efficiency` `Tabular` `Agriculture Related`

本文研究了机制设计中的"静默失效"问题，即算法忠实地优化了其评分函数，却偏离了该机制本应服务的政策目标。作者提出了一套诊断工具，由一组嵌套的松弛构成阶梯，其相邻项之差非负，且可望远镜式求和地还原出机制结果与真实目标之间的全部缺口，并将每一部分归因于特定的设计决策。作者将该框架应用于印度喀拉拉邦已部署的 NAWO-DHAN 平台，该平台通过评分式拍卖将约 10.3 万公顷休耕地分配给农户小组，而评分仅是"土地实际投入耕作"这一既定目标的代理指标。缺口被分解为四项：地块面积下限、资格门槛、因申请成本过高而从未表达的需求，以及因逐地块处理而损失的匹配。作者证明，仅资格门槛一项就不存在任何有限的近似保证，即便每块地都仍有符合条件的主体也是如此；并识别出两种在静态土地开垦计数中不可见的激励渠道：评分占优的主体在中标的同时低报其报价，且由于中标报价会成为不断抬高的价格下限，更高的报价反而会缩短其保有期。作者提出了四种制度成本递增的机制，从仅需重新计算的再分配，到无需转移支付的延迟接受机制，每一种都以不同成本消除不同的缺口项。在合成实例上，资格门槛是造成耕作损失的最大来源，而效果最强的目标重对齐方案使耕作公顷·年提升了近四分之一。

---

## 280. Early Data Order Shifts Induction Attention Between Layers in Small Transformers

**arXiv ID:** 2612.45995 | [PDF](https://arxiv.org/pdf/2612.45995v1)

**作者:** Zexin Lin `[一作]` `[通讯]`, Zexin Lin

**关键词:** `Machine Learning` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Text` `Sequential`

本研究考察了训练数据的顺序如何影响小型Transformer中归纳头（induction heads，即负责从上下文中复制模式的注意力机制）的形成，并将初始权重随机化与数据顺序这两个混淆因素分离开来。作者在固定初始权重、固定批次内容的条件下训练小型语言模型，仅改变批次顺序，发现在一个4层模型中，仅对7000个批次中的前250个重新排序，就能使归纳注意力在最后两层之间的分配比例发生与重排全部批次几乎同样大的变化（最后一层所占比例的均方根差异为0.22，而重排全部批次时为0.25）。这种早期顺序效应还会延续到留出文本上：当早期顺序使最后一层分配到更多归纳注意力时，移除该层注意力所造成的损失上升更大。一旦早期批次被消耗完毕，后续顺序的影响就微乎其微，尽管此时尚无任何注意力头成为完整的归纳头；将某次运行的权重复制到第二次运行中，会使第二次运行收敛到接近第一次运行的结果。在顺序效应明显的初始化条件下，作者证明手动将归纳回路写入两个注意力头（其强度超过该阶段任何自然训练出的头）会使归纳注意力向承载该写入归纳头的层偏移。这种顺序效应在第二个语料库和更深的模型中依然存在，不过在一个12层模型中，后续顺序的影响持续得更久，且计算环境也会影响最终结果。

---

## 281. rustspots: Finding the Code to Change in Real Rust Bugs

**arXiv ID:** 2612.45990 | [PDF](https://arxiv.org/pdf/2612.45990v1)

**作者:** Anik Jha `[一作]` `[通讯]` (Independent Researcher), Anik Jha (Independent Researcher)

**关键词:** `Software Engineering` `AI Code Assistant` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本文提出了 rustspots，一个用于训练和评估 Rust 缺陷修复流程中特定步骤——即识别需要修改的代码——的数据集。该数据集覆盖 1,468 个代码仓库，覆盖范围是 SweLocMulti 中 Rust 部分的五倍以上；其基准集包含 862 个问题，模型需在给定缺陷报告以及修复前的文件路径或代码的情况下，指出修复所改动的文件、函数或代码行。一个评分脚本可在不到一秒的时间内完成对全部基准问题的评估，既无需构建项目，也无需采用"以模型作评判"的方式。2,513 个训练问题包含由开放权重模型生成的答案与推理过程，并被设计为与基准集在仓库、所有者或修复内容上均不重合。在评测中，三个开放权重模型解决了 56.3% 至 60.2% 的基准问题，显著优于词匹配基线的 20.1%，但有 29.1% 的问题三个模型均无法解决。作者还指出了一处数据质量隐忧：在被保存下来的正确首次回答中，有 59.5% 含有诸如"我 recalls（我记得）"或"实际的修复"之类的表述，为减少答案信息可能的泄漏，作者将其删除。

---

## 282. Remove the Ambiguity: Few-shot Multimodal Anomaly Detection Using Crossmodal Feature Replacer

**arXiv ID:** 2612.46135 | [PDF](https://arxiv.org/pdf/2612.46135v1)

**作者:** Yuan Guo `[一作]` (Sichuan University), Xu Wang `[通讯]` (Sichuan University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Meta Learning` `Auto Encoder` `Image` `Multimodality` `Benchmark`

本文研究了基于重建的多模态异常检测中一对多跨模态映射问题，即单个三维特征可能对应多种合理的RGB外观，导致确定性的跨模态回归产生过度平滑的重建结果，从而削弱异常判别能力。作者提出了跨模态特征替换器（Crossmodal Feature Replacer, CFR），这是一种自监督框架，首先学习双向循环映射以实现粗粒度跨模态重建，随后识别不可靠的重建特征并有选择地将其替换为高置信度的正常特征，从而在推理阶段纠正由歧义引起的重建失败。在MVTec 3D-AD和Eyecandies数据集上的少样本设置下进行了大量实验，结果表明CFR在大多数设置中优于现有方法。在尤为困难的1样本设置下，CFR在MVTec 3D-AD和Eyecandies上分别取得了92.3和82.7的AUPRO分数（30%误检率下），并在相同基准上获得了74.0和75.9的图像级AUROC分数。

---

## 283. Online Learning of Reliable Shortest Paths: A Combinatorial Bandit Approach

**arXiv ID:** 2612.46123 | [PDF](https://arxiv.org/pdf/2612.46123v1)

**作者:** Hins Hu `[一作]` (Cornell University), Hongyi Jiang `[通讯]` (City University of Hong Kong)

**关键词:** `Machine Learning` `Optimization` `Graph`

本文研究可靠最短路（reliable shortest path）的在线学习问题，其目标不仅在于最小化路径的期望代价，还需考虑边代价的波动性——这在交通导航、数据包路由和供应链物流等应用中至关重要。作者提出了一个风险感知目标函数，将路径的均值与标准差（M-SD）线性组合，并证明该目标是条件风险值（CVaR）的一个有原则的替代目标：在路径代价服从高斯分布时二者完全等价，而在一般情形下该目标构成CVaR的一个与分布无关的上界。作者从路径方差中不可分散化（non-diversifiable）的比例出发，刻画了名义路由与可靠路由之间的可靠性差距，并提出了一种低置信界（LCB）算法，称为Reliable-LCB，该算法具有可证明的遗憾界 O-tilde((1+λ)·√(mLT))，其中 m 为边数，L 为最大路径长度，T 为学习轮数，λ 为风险规避参数；进一步地，该算法可推广到边代价之间存在已知非负相关性的情形。在风险高度集中的合成实例上的实验结果表明，与忽略代价波动的名义赌博机算法相比，Reliable-LCB 能够持续地识别出 CVaR 显著更低的路径。

---

## 284. Frozen or Adapted? MedSAM and a Small U-Net for Retinal Vessel Segmentation on Unseen Datasets

**arXiv ID:** 2612.46131 | [PDF](https://arxiv.org/pdf/2612.46131v1)

**作者:** Thanadon Piboonthummasak `[一作]` `[通讯]` (Sirindhorn International Institute of Technology, Thammasat University), Thanadon Piboonthummasak (Sirindhorn International Institute of Technology, Thammasat University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Computational Efficiency` `Convolutional Neural Network` `Transformer` `Image` `Biomedical Data` `Benchmark`

本研究考察了在何种情况下，MedSAM 等医学基础模型在未见数据集上的视网膜血管分割任务中能够优于小型卷积网络。作者在 FIVES 数据集上使用 32,000 个图像块、以三个随机种子训练了三种模型——编码器冻结的 MedSAM、采用低秩适配（LoRA）更新编码器的 MedSAM，以及一个 440 万参数的 U-Net——随后在 DRIVE、STARE、CHASE_DB1 和 HRF 上进行未经任何进一步适配的评估。在 HRF（45 幅图像）上，LoRA MedSAM 的 clDice 高于同时接收图像和血管性图（vesselness map）作为输入的 U-Net（差值为 0.039，95% 置信区间 0.035–0.042），而冻结编码器的 MedSAM 的 clDice 略高于该 U-Net（0.005，0.003–0.008），但 Dice 系数更低；作者还发现尺寸调整操作损坏了 HRF 的标签，不过改用全尺寸标签评分后结论一致。仅输入图像的 U-Net（不使用血管性图）强于带血管性图输入的 U-Net，在其他三个外部数据集上平均仅比 LoRA MedSAM 低 0.003 的 clDice，但在 HRF 上低 0.030，且其推理速度约快 35 倍。研究还报告了若干无效的方法：采用拓扑损失的测试时自适应、在缺口处对 MedSAM 进行再次提示，以及基于持续同调的缺口修复——在已有简单清理步骤或更优模型的情况下，这些方法收效甚微。总体结论表明，决定 MedSAM 在该任务上是否值得其计算开销的关键在于对编码器进行适配，而非使用基础模型本身。

---

## 285. SimpleAD: Exploring Temporal Modeling in Scene-Centric End-to-End Autonomous Driving

**arXiv ID:** 2612.46121 | [PDF](https://arxiv.org/pdf/2612.46121v1)

**作者:** Xiaoyu Li `[一作]` (Harbin Institute of Technology), Lining Sun `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Computational Efficiency` `Representation Learning` `Transformer` `Convolutional Neural Network` `World Model` `Image` `Sequential` `Benchmark`

本文研究了端到端自动驾驶（E2EAD）中的时序建模问题，提出了SimpleAD——一个以场景为中心、无需感知（perception-free）的框架，将潜在场景预测融入时序驾驶策略之中。与现有方法通过鸟瞰图特征或任务特定的实例查询来引入时序上下文不同，SimpleAD将环境编码为具有全局上下文的稀疏场景词元（scene token），并由一个轻量级的规划解码器直接预测未来航点，从而无需显式的感知监督，既降低了标注成本与推理延迟，又缓解了级联感知误差。在时序建模方面，该框架将场景传播形式化为一个"预测—更新"的估计过程：一个以动作为条件的基于Transformer的场景预测器充当潜在世界模型，生成与任务相关的先验信息，为后续时间步的规划提供依据；一个交叉注意力时序编码器则利用当前观测对这些先验进行更新，得到后验场景表示，用于规划及进一步的传播。仅使用相机输入和专家轨迹监督进行训练，SimpleAD在采用ResNet-34骨干网络时于NAVSIM基准上取得了86.7的PDMS，运行速度达86.2 FPS，在规划精度与计算效率之间实现了良好平衡。在使用更强的自监督骨干网络时，该方法在无感知方法中取得了最先进的性能，优于许多采用感知监督的方法，并且在照片级真实的闭环基准上与当前领先的基线方法相当或更优。

---

## 286. Same Checkpoints, Opposite Conclusions: How Evaluation Choices Shape Measured Evidence Use Across Post-Training

**arXiv ID:** 2612.46119 | [PDF](https://arxiv.org/pdf/2612.46119v1)

**作者:** Md Arid Hasan `[一作]` (University of Toronto), Syed Ishtiaque Ahmed `[通讯]` (University of Toronto)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Prompt Engineering` `Text` `Benchmark`

本研究探讨后训练（post-training）是否会使语言模型更倾向于重复文段中的错误答案，作者在 4,798 条 PopQA 条目上测试了 OLMo 2 7B，采用两种提示格式（纯文本与原生聊天模板）和两种生成长度上限（32 与 128 个 token）。作者报告称，在纯文本条件下，仅给出错误候选答案的回复比例从直接偏好优化到基于可验证奖励的强化学习上升了 6.04 个百分点（32 token 时），而对相同的续写内容在 128 token 下评分则出现 1.40 个百分点的下降；在原生聊天条件下，这两项变化均接近于零；生成预算的效应因提示格式不同而相差 7.46 个百分点（95% 置信区间 [6.65, 8.27]）。在原生聊天、128 token 条件下，三个后训练检查点均在 97%–98% 的条目上仅给出错误候选答案；即便某个检查点在无文段时仅给出正确答案，人工评分者仍估计其在 89% 的情况下仅给出了错误候选答案。作者指出，他们的提示语本身鼓励使用文段内容，并且在 Tülu 3 8B 上，若以各检查点自身的答案为基准进行评分，可能会将未发生变化的文本重新标注——在检查到的 53 例转变为与该检查点先前答案一致的样本中，有 46 例的文段回复完全相同。他们建议使用原生模板、允许答案生成完整、固定候选答案，并报告截断率。

---

## 287. Rare or Absent? Label-Shift Correction for Source-Free Domain Adaptation with Possibly Missing Classes

**arXiv ID:** 2612.46109 | [PDF](https://arxiv.org/pdf/2612.46109v1)

**作者:** Yan Chai Hum `[一作]` (Universiti Tunku Abdul Rahman), Yoong Choon Chang `[通讯]` (Universiti Tunku Abdul Rahman)

**关键词:** `Computer Vision and Pattern Recognition` `Domain Adaptation` `Vision Language Model` `Image`

无源域自适应（SFDA）方法通常假设源模型已知的全部类别在目标域中均存在，而这一假设在实际部署中很少成立。作者发现，训练过程中使用的类别平衡项会使稀有类别和缺失类别变得难以区分，导致六种已发表的SFDA方法平均将11%–53%的预测分配给目标域中实际不存在的类别。为解决这一问题，他们提出了LSPC——一种标签分布偏移校正方法，将该问题视为支撑集未知的标签偏移问题，在自适应完成后对预测进行校正，且无需源数据或重新训练。其核心机制是利用未经自适应的视觉-语言模型（VLM）（该模型在训练中从未使用类别平衡项）来判定哪些类别真实存在，随后由自适应模型估计各类别的频率。LSPC与方法无关，可应用于任何输出类别概率的SFDA方法。仅需一个固定设置，它便在Office-Home、DomainNet-126和VisDA-C上的全部21个部分类别集任务中提升了所评估的六种方法（无论其是否使用VLM引导），平均带来约12个百分点的准确率提升，而在目标类别完整的20个任务中，其预测结果保持不变。

---

## 288. VO$_2$ptic: Continuous VO$_2$ Monitoring via Wearable Multispectral Optical Sensing

**arXiv ID:** 2612.46096 | [PDF](https://arxiv.org/pdf/2612.46096v1)

**作者:** Yuxuan Liu `[一作]` (University of Virginia), Amanda Watson `[通讯]` (University of Virginia)

**关键词:** `Human-Computer Interaction` `Representation Learning` `Transformer` `Time Series` `Sequential` `Biomedical Data`

持续监测耗氧量（VO₂）对于临床照护中追踪代谢状态以及运动期间评估有氧能力具有重要价值，然而现有研究和消费级设备大多仅提供最大VO₂的偶发性估计，难以揭示连续的代谢动态变化。为弥补这一不足，作者提出了VO₂ptic——一种小型化、低成本的腕戴式系统，它利用多光谱光学传感捕捉与波长相关的外周光学响应，并将其转换为具有物理信息的多光谱表征。该系统采用两阶段VO₂预测算法：首先由支持向量回归（SVR）模型将多光谱表征逐点非线性映射为初始VO₂估计值，随后由定制的Resformer架构利用时序信息对该初始估计的残差进行校正。数据采集硬件与VO₂估计流程分别在定制可穿戴硬件和边缘计算设备上实现。评估工作基于运动实验室中11名受试者、14次访视所采集的数据，采用留一受试者交叉验证（LOSOCV）的实验结果表明，VO₂ptic取得了0.62的R²和5.22 mL/kg/min的平均绝对误差（MAE），平均而言在R²上较最先进基线提升0.45，在MAE上降低27.0%。

---

## 289. Neural-to-Symbolic Web Content Extraction at Billion Scale

**arXiv ID:** 2612.46084 | [PDF](https://arxiv.org/pdf/2612.46084v1)

**作者:** Yang Zhou `[一作]` (Qwen Business Unit of Alibaba), Shengfeng He `[通讯]` (Singapore Management University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Knowledge Distillation` `Data-Centric Learning` `Data Synthesis` `Explainability and Interpretability` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

在数十亿页面规模下高效提取网页内容仍是网页数据挖掘中的一项基础性难题：尽管大语言模型具备出色的抽取质量，但逐页推理的计算开销高得难以承受。为此，作者提出神经-符号推理（Neural-to-Symbolic Reasoning，NSR）范式，将大语言模型的角色从在线推理引擎转变为可复用符号程序的离线合成器：NSR不再对每个页面执行昂贵的大模型推理，而是将大模型的推理能力蒸馏为紧凑的符号解码器（Symbolic Decoder）——一种可解释且确定性的程序，可在CPU上以极低成本高效执行。为实现可扩展的程序合成，NSR将网页划分为结构一致的簇，使共享相同布局的页面能够复用同一个解码器，并引入智能体式搜索（Agentic Searching），由大语言模型自主生成、评估并迭代改进候选符号程序，从而为每个簇产出专家级解码器。作者报告称，NSR在多个基准测试上取得了当前最优的抽取质量，并为大模型预训练和网页问答构建出更高质量的语料；该方法已部署于一个处理超过500亿网页的生产级搜索引擎中，在保持抽取质量的同时将GPU计算量降低了数个数量级。

---

## 290. EduGrade-All: Diagnosing Multimodal LLMs at Knowledge-Point Granularity on Authentic K-12 Student Work

**arXiv ID:** 2612.46072 | [PDF](https://arxiv.org/pdf/2612.46072v1)

**作者:** Siyu Zhang `[一作]` (Qwen Business Unit of Alibaba), Guanjun Jiang `[通讯]` (Qwen Business Unit of Alibaba)

**关键词:** `Computation and Language` `Classification` `Recognition` `Data-Centric Learning` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Graph` `Benchmark`

多模态大语言模型（MLLMs）正日益被应用于自动作业批改等真实任务，但其在细粒度学科知识点层面上应对真实批改任务的能力尚未得到充分考察。为填补这一空白，作者提出了 EduGrade-All，一个面向 K-12 阶段的批改基准，包含 28,911 份真实学生练习题及 96,555 个答案空位，覆盖八个学科组和 36 种题型；所有题目均锚定于一个由专家教师从 340 本教材中编制的四层知识图谱，涵盖从小学到高考前高中的完整预备教育课程，练习题在 1,224 个概念上进行了系统标注。该基准旨在考察端到端能力，包括视觉感知、答案区域定位、问题求解、错误校验以及知识点掌握。在对该范围进行评测后，作者发现当前模型或在特定理科科目与空间几何知识点上表现失败，或在细粒度视觉感知以及连线匹配、符号识别、多步验证等复杂作答形式上出现失效。这些发现为面向课程的理科推理与空间锚定的多模态感知等未来工作提供了动力，评测代码、汇总数据与实验记录均已公开发布。

---

## 291. Derivative-Informed Operator Learning without Derivative Data

**arXiv ID:** 2612.46102 | [PDF](https://arxiv.org/pdf/2612.46102v1)

**作者:** Lianghao Cao `[一作]` (California Institute of Technology), Daniel Zhengyu Huang `[通讯]` (Peking University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Stochastic Differential Equation` `Ordinary Differential Equation` `Physics Related`

基于导数信息的算子学习（DIOL）通过训练代理模型来同时拟合昂贵目标算子的输出及其输入敏感性，但传统DIOL需要导数数据，而当目标算子为黑箱模拟器时该数据可能无法获得，或当目标算子仅弱可微时难以获取。为克服这一困难，作者提出一种方法：对相关输入进行分组采样，并利用相应的目标算子求值的中心有限差分（FD）来监督方向导数的学习，从而解决了朴素加性扰动可能导致有限差分具有无穷二阶矩的稳定性问题。对于高斯输入，采用Ornstein–Uhlenbeck转移以保证均方稳定性；作者刻画了中心有限差分的平滑效应，建立了当扰动缩小、训练集增大时经验有限差分损失逼近Sobolev目标的速率，并将采样策略进一步推广到由潜高斯变量生成的非高斯输入。该方法在受非线性反应–扩散方程约束的反问题上以及跨声速翼型形状优化问题上进行了测试。在使用相同数量的目标算子求值进行训练的条件下，两种情形中代理模型精度以及基于代理模型的下游优化均显著优于传统的仅输出训练：达到相当的反演精度时模拟成本降低50%，达到相当的减阻效果时降低75%。

---

## 292. VISPO: Verification-State-Aware Policy Optimization for Reliable Multimodal Reasoning

**arXiv ID:** 2612.46157 | [PDF](https://arxiv.org/pdf/2612.46157v1)

**作者:** Yanhui Zhang `[一作]` (Nanjing University of Science and Technology), Cangqi Zhou `[通讯]` (Nanjing University of Science and Technology)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Explainability and Interpretability` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Vision Language Model` `Chain-of-Thought` `Multimodality` `Image` `Text` `Benchmark`

基于可验证奖励的强化学习对于提升多模态语言模型的复杂推理能力具有重要意义，但现有范式主要依赖结果监督，这对中间推理步骤仅提供稀疏引导，且缺乏可靠的验证信号来抑制幻觉传播。针对这些局限，作者提出了VISPO（验证状态感知策略优化），该方法训练一个智能体式验证器，使其能够通过工具交互获取证据、在"支持—证据不足—矛盾"三种状态间执行基于证据的验证，并生成验证解释。VISPO进一步引入区域级优势重分配，以实现状态感知的信用分配并缓解信用错位问题。作者构建了一个双智能体流水线，用于挖掘困难样本、借助工具验证推理步骤并筛选轨迹，从而生成FGMV以提供步骤级验证器监督；并在VISPO基础上构建了一个协同的多模态推理框架VISPO-R，该框架通过验证感知的分层优势分配利用迭代式验证器反馈。大量实验表明，VISPO-R能够持续提升Qwen3-VL系列骨干模型的性能，在数学推理、通用推理和幻觉基准上分别取得13.6%、5.6%和10.3%的平均相对提升。

---

## 293. One-Step Latent-free EEG Generation with Mean-Field Flow

**arXiv ID:** 2612.46144 | [PDF](https://arxiv.org/pdf/2612.46144v1)

**作者:** Yifan Wang `[一作]` (Stony Brook University), Chenyu You `[通讯]` (Stony Brook University)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Computational Efficiency` `Flow-based Model` `Ordinary Differential Equation` `Time Series` `Biomedical Data` `Benchmark`

脑电图（EEG）数据集往往在规模和多样性上受限，导致跨被试、跨会话、跨记录条件的波形变化难以充分表征。尽管生成式建模可以弥补这一不足，但源自图像或语言生成的标准方法未必适用于EEG：潜空间压缩可能丢失幅值结构、相位关系和瞬态事件；标准自注意力机制缺乏对跨电极相关性背后共享皮层源的显式先验；而多步采样器则因反复推理而增加生成开销。为应对这些挑战，作者提出平均场流（Mean-Field Flow, MFF），这是一种一步式、无潜空间的原始EEG生成方法，直接在原始EEG信号上运行，并采用平均场token耦合，通过相互独立的共享低维场来建模通道间与时间上的交互。训练采用基于ℓ1回归的平均速度目标，将采样简化为单次前向传播。在14个公开EEG基准数据集上，MFF取得了最低的TS-FID均值，相较最强基线降低27.8%，下游脑机接口分类准确率平均提升2.80个百分点，且生成样本在Hjorth参数、偏度和头皮拓扑分布上与真实EEG更为接近。

---

## 294. RIO: Towards Harmonious xApp Coexistence via Runtime Intelligence Orchestration

**arXiv ID:** 2612.46134 | [PDF](https://arxiv.org/pdf/2612.46134v1)

**作者:** Jianing Zhang `[一作]` (Hong Kong Polytechnic University), Yuanqing Zheng `[通讯]` (Hong Kong Polytechnic University)

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency`

本文研究了开放无线接入网（O-RAN）环境中多种AI驱动xApp共存所面临的挑战：共享计算资源的异构xApp需要在动态资源竞争的同时满足严格且各异的延迟截止期限，并保持任务性能。作者指出，现有编排器依赖静态离线性能剖析和固定策略，难以适应实际RAN运行场景中的运行时动态特性。为此，他们提出了RIO——一种运行时感知的编排框架，该框架为每个AI任务维护一个多尺度的预训练模型变体池，并在在线持续监测执行延迟与系统资源利用率；当检测到持续的资源竞争或资源利用不足时，RIO会自动即时选择合适的模型变体，使编排策略能够适应时变条件。在实际5G O-RAN测试床上的评估表明，RIO将总体延迟违约率从85.6%降至3.3%，将平均尾部超额延迟从81.9%降至5.1%，同时保持了任务性能且编排开销可忽略不计。

---

## 295. LumiField: Light Videos Like CG - Video Relighting with Surface-Aligned Irradiance Fields

**arXiv ID:** 2612.46125 | [PDF](https://arxiv.org/pdf/2612.46125v1)

**作者:** Zhuocheng Li `[一作]` (Peking University), Sheng Li `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Transformer` `Diffusion model` `Video`

LumiField 针对将计算机图形学式的灯光控制引入实拍视频这一挑战，提出了一个基于表面响应条件化与解耦优化的视频重光照框架。其核心机制是一个统一的"光层"（Light layer），将目标光照表示为单位反照率朗伯表面的出射漫反射辐射率，从而使空间衰减、颜色与可见性得以显式建模，并与表面反射率相互解耦。一个独立监督的构建塔（construction tower）通过查询跨帧场景记忆以获取依赖几何的光照信息，从场景几何与目标灯光参数中预测该表面响应；随后由灯光条件适配器将预测的光场编码为空间对齐的特征残差，输入一个冻结参数的视频扩散 Transformer，同时由源视频通路提供外观与运动上下文。这一共享的光层接口使得通过同一个视频生成器即可完成对灯光位置、颜色、强度、多光源以及不同发光体配置的编辑。在评测方面，作者提出了相对光度位移误差（RPDE），该指标旨在衡量光照贴合程度，同时能够抵抗那些可能虚高传统重建指标的光度捷径。实验表明，相对于各指标下最优的基线方法，LumiField 将 PSNR 提升了 5.41 dB，并将 RPDE 降低了 50% 以上。

---

## 296. Who Is "You"? What Context Interventions Reveal About Language Model Self-Reports

**arXiv ID:** 2612.46129 | [PDF](https://arxiv.org/pdf/2612.46129v1)

**作者:** Filipe Altoe `[一作]` (Instituto Superior Técnico), Alessandro Leite `[通讯]` (INSA Rouen Normandy)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文考察语言模型自我报告的情感在多大程度上取决于所描述的状态，而非其习得的会话策略，方法是在五个开放权重模型上开展预注册实验，系统性地变换会话上下文与问题措辞，并由一个经过人类标注验证的评判器对自由文本回答进行分类。研究识别出两种失效模式：一是"指称漂移"，即在一段普通对话之后，模型将关于"你"的问题从指代自身转变为指代一般人；二是"格式迁移"，即重新调整此前要求简短作答的请求位置，可将否定回答翻转为肯定回答。这两种效应在新的对话和关于常规能力的问题中均可复现，且聚合分数掩盖了实质性的不稳定性——例如，Llama 的肯定主张分数变化不足一分，而成对标签中至少有 28% 发生了改变。作者界定了在固定目标上必须持续存在的最小偏移量，并确立了矛盾报告意味着错误的条件；对四个前沿模型的筛查显示其指称漂移明显更少，表明更高的稳定性是可以实现的，不过作者指出，仅凭稳定性无法在缺乏关于目标的独立证据时区分状态敏感性与会话策略。为解决这一问题，他们提出了一套稳定性协议，在留出模型上对其进行了评估，并明确了将自我报告视为证据所需的额外检验。

---

## 297. When Does Microbatching Save Energy? A Controlled Study of Transformer Training

**arXiv ID:** 2612.46132 | [PDF](https://arxiv.org/pdf/2612.46132v1)

**作者:** Chiwoo Jeon `[一作]` `[通讯]` (Ulsan National Institute of Science and Technology), Chiwoo Jeon (Ulsan National Institute of Science and Technology)

**关键词:** `Performance` `Computational Efficiency` `Hyperparameter Search` `Transformer` `Text` `Benchmark`

本研究考察节能的微批次（microbatch）调度策略能否在不同 Transformer 架构之间迁移：作者将优化器批次固定为 32 个序列，在单块 RTX 3080 Laptop GPU 上测试了九种参数量从 25.7M 到 164.8M 的解码器配置。在参数量为 81.1M 的解码器上，基于能耗的微批次选择相比常用的固定设置实现了 32.03% 的节能，但相对于不使用梯度检查点时最大可行微批次仅节能 1.11%，表明当基线已接近最优时收益递减。在其余六种模型形状上，将微批次从 1 增大到 8 在序列长度 128 时带来的节能比序列长度 512 时多出 31.02 个百分点（配对 95% 置信区间为 28.09 至 33.96），说明更大微批次的收益受序列长度的强烈调节。由这些模型形状归纳出的一条启发式规则，在两个新模型上相比固定微批次 8 节能 8.54%，但反常地比固定微批次 16 多消耗 3.28% 的能耗，这表明要求在所有训练形状上都保持可行性会排除掉一些有用的配置。在一项后续实验中，作者比较了两个参数量相差不足 0.16% 的模型，发现更深更窄的模型执行的核函数（kernel）数量多出 44–48%，不过其相对能耗劣势随微批次增大而缩小。总体而言，作者发现序列长度的效应在不同架构之间迁移得比微批次调度本身更为可靠，这意味着在某一模型形状上调优的节能策略若不考虑架构差异，可能无法泛化。

---

## 298. MonoEndoPos: Monocular Metric Position Estimation for Tendon-Driven Endoscopic Robots Using Vision-Hysteresis Fusion

**arXiv ID:** 2612.46093 | [PDF](https://arxiv.org/pdf/2612.46093v1)

**作者:** Dong-Geol Lee `[一作]`, Hansoul Kim `[通讯]`

**关键词:** `Robotics` `Pose Estimation` `Depth Estimation` `Segmentation` `Robotic Intelligence` `Image` `Biomedical Data`

柔性内镜机器人在胃肠道内的三维末端执行器位置精确估计面临诸多困难，包括微型化结构中难以集成关节级传感器、腱驱动机构的迟滞行为，以及单目深度估计中的尺度不准确等问题。针对这些挑战，本文提出了MonoEndoPos，一种将视觉观测与迟滞感知运动学预测相融合的单体度量尺度位置估计框架。该框架采用两个预训练基础模型——用于单目深度估计的UniDepthV2和用于机器人分割的Segment Anything Model 2——并利用内镜机器人的已知几何结构作为度量参考来标定尺度，无需基于立体视觉的初始化或额外的传感硬件。每个弯曲自由度的迟滞行为采用Bouc-Wen模型进行表征，并纳入正向运动学中以预测末端执行器的三维位置，随后通过卡尔曼滤波将所得运动学预测与经度量标定的视觉观测相融合。在两条轨迹上使用四自由度腱驱动内镜机器人进行的实验表明，MonoEndoPos实现了平均2.76毫米的三维均方根误差，相比纯视觉估计方法降低了9.0%–11.9%的估计误差，相比基于模型的方法降低了25.6%–33.6%，证明了该框架作为自主机器人内镜手术位置反馈基础的可行性。

---

## 299. Weight-Space Programming as Compilation

**arXiv ID:** 2612.46094 | [PDF](https://arxiv.org/pdf/2612.46094v1)

**作者:** Ahmed Bahloul `[一作]` `[通讯]` (Technical University of Munich), Ahmed Bahloul (Technical University of Munich)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Optimization` `AI Code Assistant` `Transformer` `Large Language Model` `Text` `Benchmark`

近期关于权重空间编程（Weight-Space Programming, WSP）的工作要求前沿大语言模型直接读取、编辑或写入神经网络权重，将其视作代码来处理，但这一过程不透明、代价高昂，且由于依赖闭源模型进行反复的多次采样迭代，无法提供任何形式化保证。作者提出了 wsp-compiler，一个用于确定性权重空间编程的开源框架，它将编写可读的 Python 逻辑与生成 PyTorch 权重两个环节分离开来，既不依赖梯度下降，也不依赖大模型生成的浮点数。从编译的视角看，主要的 WSP 任务可归结为若干简单的确定性操作：拼接、指纹标记、抽象语法树降级与剪枝。在 WeightBench 的八项任务上，wsp-compiler 取得了 0.962 的平均得分，且无需任何干扰项和前向传播，优于前沿大语言模型基线，同时在六项控制与游戏基准测试中达到或超越了已有基线。除现有基准之外，该编译器还能生成经过形式化验证的循环 Transformer（包括精确的 A* 搜索、纯 Python 程序以及一个三层 RISC CPU），其编译得到的前馈网络规则可被符号化反编译回可读形式。作者进一步在两个方向上打通了编译与基于梯度的学习：一方面对冻结的已编译规划器进行反向传播，使一个小型视觉网络在无地形标签的情况下学会识别障碍物与地形；另一方面将带带动量的非线性反向传播本身编译进一个冻结 Transformer 的前向传播过程。最后，将拼接方法扩展到一个预训练大模型（Qwen2.5-0.5B）上，得到了一个单神经元的安全 LoRA，它能拒绝 99% 的未见过的生物安全类提示，同时保持正常文本生成能力不受影响。

---

## 300. StreamEvolve: Harness Evolution for Memory-Augmented Streaming Video Agent

**arXiv ID:** 2612.46088 | [PDF](https://arxiv.org/pdf/2612.46088v1)

**作者:** Sitong Gong `[一作]` (Dalian University of Technology), Yifei Huang `[通讯]` (Alaya Lab)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Meta Learning` `Data-Centric Learning` `Agentic AI` `Retrieval-Augmented Generation` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

流式视频智能体需要在流式展开过程中依据不断累积的记忆来回答关于过去事件的问题，但即便相关证据已被保留，它们仍可能无法检索或利用这些证据；而这类失败难以诊断，因为错误答案无法揭示证据究竟是根本不存在于记忆中，还是仅仅无法被访问到，并且单次遍历的流式智能体无法重放历史原始视频来进行排查。为解决这一问题，本文提出了 StreamEvolve，该系统在保持模型参数、记忆构建方式以及基础接口不变的前提下，自动演化智能体的记忆访问工具链——包括检索工具、接口描述和使用技能。在离线开发阶段，失败分析器（Failure Analyzer）会探查已存储的文本与关键帧，并在引入参考时间提示的情况下重跑失败的查询，以区分可修复的访问失败与真正的记忆局限；工具链合成器（Harness Synthesizer）则将反复出现的修复需求转化为组合式检索工具及与之同步的使用技能，且仅当候选方案在两个视频互不重叠的开发集上均优于对父代方案的重跑结果时才予以晋升。作者报告称，StreamEvolve 在 StreamArena 上取得了流式方法中的最新最优结果，在 RTP 子集上达到 53.2%，在 HR 子集上达到 41.7%，并可泛化至 OVO-Bench 和 StreamingBench，分别取得 66.64% 的总体准确率和 77.10% 的 OSU 准确率，表明自主的工具—技能演化能够产生可迁移的记忆访问能力，而无需针对特定基准进行演化。

---

## 301. An Agent-Based Pipeline for Generating BDD Test Scenarios

**arXiv ID:** 2612.46143 | [PDF](https://arxiv.org/pdf/2612.46143v1)

**作者:** Lucas Alois Griesser `[一作]` (University of Innsbruck), Michael Vierhauser `[通讯]` (University of Innsbruck)

**关键词:** `Software Engineering` `Generation` `Data Synthesis` `Safty and Privacy` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Benchmark`

小型无人机系统（sUAS）在部署前的测试需要覆盖大量运行场景、硬件配置与环境条件，而人工编写此类测试用例集难以规模化。尽管大语言模型（LLM）能够扩展场景编写规模，但单次生成无法将所生成的参数与事件引用追溯到可靠来源。为解决这一问题，作者提出了Aeriscalus，一种"生成器—批评者"架构：由自动化批评者依据检索得到的规则、规范与已记录事件对场景草稿进行审查，并设置强制性的人工把关环节以判断领域合理性与有效性。在40个基准提示词上、人工把关环节设为自动通过条件下的评估表明，相较于朴素的单次生成提示，Aeriscalus在Gherkin语法与ISO 29119结构合规性方面有所提升（经Holm校正后p<0.001），且LLM评审平均将场景中55%的事实性陈述判定为与检索到的上下文一致。然而，在使用精简智能体提示词进行的两次重复运行中，经过指令优化的单次生成提示达到了相当的语法与ISO得分，批评者环节未带来可检测的改进，这表明所观察到的收益对提示词设计较为敏感。将Aeriscalus移植到方程式赛车（Formula Student）技术车检后，其工作流拓扑与路由得以保留，说明该方法可以以合理的工作量适配到其他领域。

---

## 302. Keepace.ai 1.5: Better Workout Design by Internalizing Domain Expertise

**arXiv ID:** 2612.46160 | [PDF](https://arxiv.org/pdf/2612.46160v1)

**作者:** Keepace. ai Team `[一作]`, Bowen Wu `[通讯]`

**关键词:** `Computation and Language` `Knowledge Distillation` `Domain Adaptation` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text` `Benchmark`

本文提出了 Keepace.ai 1.5，这是一个面向运动与健康领域的语言模型的第二个版本，用于健身训练方案设计，旨在解决通过冗长的系统提示词（Keepace.ai 1.0 中每个课程约 15,800 字符）提供的领域专业知识无法被模型可靠遵循的问题。作者提出了一种三步式后训练方法：首先修复指令遵循能力，然后再引入领域数据；随后在保护指令遵循能力不被削弱的前提下强化三项核心能力；最后通过同策略自蒸馏（on-policy self-distillation）将领域准则内化，即让模型在阅读这些准则的条件下进行自我教学，从而在不依赖准则的情况下也能生成合适的训练方案。在针对 160 个真实请求的生产环境课程生成测试中，Keepace.ai 1.5 的首稿通过质量控制的比例为 76.5%，而使用完整提示词的 Keepace.ai 1.0 为 63.6%；值得注意的是，当将准则从提示词中完全移除时，Keepace.ai 1.5 的通过率仍达 74.2%，而 Keepace.ai 1.0 在缺少准则时会下降 12 至 17 个百分点，Keepace.ai 1.5 仅下降约 1 个百分点。该模型仍保持可配置性，因为在多数生成结果中，提示词中的一句话依然可以改变已训练得到的偏好。在核心能力基准测试上，Keepace.ai 1.5 的平均得分为 94.22，高于 Keepace.ai 1.0 的 92.88；在指令遵循方面也有提升，IFEval 上为 88.35 对 85.21，IFBench 上为 44.00 对 39.33。

---

## 303. Lightning Vision: A Roadmap to the Accuracy-Efficiency Frontier of Reasoning Vision-Language Models through On-Policy Distillation

**arXiv ID:** 2612.46155 | [PDF](https://arxiv.org/pdf/2612.46155v1)

**作者:** Yecheng Wu `[一作]` (Massachusetts Institute of Technology), Han Cai `[通讯]` (NVIDIA)

**关键词:** `Computer Vision and Pattern Recognition` `Knowledge Distillation` `Computational Efficiency` `Optimization` `Transformer` `Vision Language Model` `Chain-of-Thought` `Image` `Text` `Multimodality` `Benchmark`

推理型视觉语言模型（VLM）虽然能够生成长篇推理链，却仍会误解图像内容，这促使作者提出一条通过同策略蒸馏（OPD）同时提升其准确性与效率的技术路线。作者在匹配的训练条件下比较了各种候选监督信号及其组合，发现准确性的提升得益于能够刻画视觉理解差异的监督信号，而后训练前后模型对之间的差异主要反映文本推理的变化，往往无法改善视觉表现。他们观察到，视觉推理包含对不确定图像内容的反复核验，比纯文本推理更易压缩，在相同的简洁指令训练方案下精度损失更小；并且与文本场景不同，视觉准确性信号集中于推理链开头模型读取图像的部分，而效率信号则分布得更为均匀；联合训练能够保留各类信号的大部分收益。这些发现最终形成了 Lightning Vision——一种联合蒸馏视觉准确性与效率信号的 OPD 方案，在六个学生模型和五个基准上，相比初始模型平均准确率提升 1.54 个百分点、生成词元减少 21.2%，与其他后训练方法相比在准确性与响应长度之间取得了当前最优的权衡。

---

## 304. MIGS: Moving-Image-Guided Synthesis for Robust Multi-Sequence MRI Alignment under Acquisition Mismatch and Image Corruptions

**arXiv ID:** 2612.46145 | [PDF](https://arxiv.org/pdf/2612.46145v1)

**作者:** Daniel Kim `[一作]` (Yonsei University), Kanghyun Ryu `[通讯]` (Korea Institute of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Image Harmonization` `Data Synthesis` `Optimization` `Convolutional Neural Network` `Transformer` `Auto Encoder` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Benchmark`

多序列MRI可提供互补的组织对比，但由于采集协议差异、患者运动以及成像伪影，不同脉冲序列所获图像之间往往仍存在错位。各向同性3D采集与各向异性2D多层采集之间的层间分辨率不匹配，加之运动图像的质量退化，使稠密对应关系估计变得不稳定，并限制了传统可变形配准方法的效果。为解决这一问题，作者提出了MIGS——一种运动图像引导的合成框架，它通过图像合成而非稠密可变形配准来校正残余错位。在完成初步刚性配准后，MIGS以固定图像作为解剖学参考，运用切片窗口注意力（Slice-Window Attention, SWA）机制从2.5D运动图像堆叠中聚合相关的对比信息，生成粗粒度的对比引导图（Contrast Guidance Map, CGM），用以在空间上调制合成网络的多尺度特征。该框架采用自监督方式训练，结合结构一致性损失与上下文外观保持损失，无需像素对齐的目标图像。在受控基准和真实世界基准上，作者报告称MIGS在多项对齐指标上优于当前最先进的配准方法（包括Anatomix和ConvexAdam），能更好地保持运动图像的清晰度，可泛化至未见过的退化情形，并且提供了对齐的训练目标，从而提升下游有监督合成任务的性能。

---

## 305. On Relational Contact Grounding for Visual Robotic Manipulation from Play

**arXiv ID:** 2612.46151 | [PDF](https://arxiv.org/pdf/2612.46151v1)

**作者:** Adam T. Müller `[一作]` (Center for Machine Learning, Heilbronn University), Robby T. Tan `[通讯]` (National University of Singapore)

**关键词:** `Robotics` `Robotic Intelligence` `Pose Estimation` `Optimization` `Image` `Multimodality` `Sequential` `Benchmark`

本文研究了在非结构化玩耍数据中学习机器人任务时，哪些建模因素对操作性能影响最大——在这一场景下，生成式模型在精确的多物体物理交互方面仍存在困难。作者构建了一个受控实验框架，通过正向运动学从被动玩耍中提取三维接触位置，学习从单目图像预测这些接触点，并可将生成的轨迹显式约束到预测的接触点上。实验表明，当起点和终点的接触位置均被显式约束时，表达能力强的生成式模型相对于显著更简单的轨迹预测器的优势便会减弱。在OGBench Cube重排任务中，将接触接地与显式物体排序相结合，在机器人退出后取得了84.0%至88.0%的成功率，是相匹配的平面策略与神经路点基线（38.0%至40.7%）的两倍以上。在铰接式OGBench Scene评测中，同一接口在给定理想锚点、偏航角和顺序的条件下达到75.3%至84.0%的成功率，而刚性模板的成功率为0.0%。进一步的审计揭示了平面策略中"悬停而不释放"的失败模式、本体感知跟踪带来的噪声鲁棒性，以及在相机位移敏感性和三方块堆叠方面的局限。作者据此得出结论：未来的生成式模型应在结构上嵌入接触几何，而非将其视为辅助特征，从而在保持通用性的同时提升精度。

---

## 306. Zero-Shot Evaluation of Originality in Fluent Creative Writing

**arXiv ID:** 2612.46127 | [PDF](https://arxiv.org/pdf/2612.46127v1)

**作者:** Chen Wang `[一作]` (University of Melbourne), Jon McCormack `[通讯]` (Monash University)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Text`

大规模评估创意写作是一项挑战，因为创造力依赖于具体语境，且通常需要专家判断。为解决这一问题，作者提出了"反常规性分数"（Conventionality-Reversed Score，CRS），这是一种零样本指标，旨在识别流畅且连贯的创意写作中的原创性。CRS 将现成的 RLHF 奖励模型重新用作原创性信号，其依据是：这类模型在训练中被调整为偏好安全、有用且符合事实的回复，因此较低的奖励分数可能意味着偏离了常规的写作模式。该方法对取反后的奖励模型输出进行集成，并在针对特定提示的参考组内对其进行重新缩放，从而使每段文本能够相对于同一提示下的其他合理回复进行评估。在创意写作任务上的实验表明，CRS 与专家对原创性的判断呈正相关，这表明反向的奖励模型信号可以在无需任务特定训练或人类创造力标注的情况下，支持对原创性写作的大规模评估。

---

## 307. RTEF-Net: Recurrent Texture-Exposure Fusion for Low-Light Visible-Infrared Images

**arXiv ID:** 2612.46113 | [PDF](https://arxiv.org/pdf/2612.46113v1)

**作者:** Linfan Yang `[一作]` (Beijing Institute of Technology), Ying Fu `[通讯]` (Beijing Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Restoration` `Object Detection` `Recurrent Neural Network` `Image` `Multimodality`

低光照场景下的可见光-红外图像融合（VIF）需要充分利用可靠的红外目标与结构线索，同时校正可见光图像的异常曝光，然而现有方法往往在共享的特征表示中将结构融合与曝光重建耦合在一起，这可能在模态特有的亮度异常情况下抑制互补细节，并在曝光校正过程中削弱红外目标的对比度。针对这一问题，本文提出了循环纹理-曝光融合网络（RTEF-Net），作为一个将结构融合与亮度重建相分离的两阶段框架。在第一阶段，红外引导的可见光Retinex分解（IGVRD）利用红外结构引导来辅助可见光图像的Retinex分解并去除退化的光照。在第二阶段，循环纹理融合与曝光细化（RTFER）通过循环的模态内与模态间增强来整合互补结构，同时以曝光引导细化曝光图，并应用细节保持的曝光调制以保留高频细节。这种协同设计旨在保留精细纹理和红外目标显著性的同时，在非均匀光照下重建空间自适应的曝光。在LLVIP、MSRS和RoadScene数据集上的实验表明，RTEF-Net能够生成高质量的融合结果，并提升下游行人检测的性能。

---

## 308. From Continuous PDEs to Floating-Point Solvers: An Empirical Study of Metamorphic Relation Preservation

**arXiv ID:** 2612.46128 | [PDF](https://arxiv.org/pdf/2612.46128v1)

**作者:** Meng Li `[一作]`, Long Ding `[通讯]` (University of South China)

**关键词:** `Software Engineering` `Anomaly Detection` `Optimization` `Ordinary Differential Equation` `Benchmark` `Physics Related`

本研究考察变形关系（metamorphic relations，MRs）——即联系偏微分方程（PDE）求解器在相关输入下输出结果的性质——能否被系统性地预测，并用于检测浮点 PDE 求解器中的缺陷。其动机性示例是：PDEBench 的某个流动求解器在网格细化下能量守恒残差以接近二阶的速率衰减，从而通过了收敛性测试，然而其离散格式本应在每个周期性网格上将总能量守恒至舍入误差精度；追踪这一多余的漂移后发现，在两个黏性子步之前缺少幽灵单元（ghost-cell）的更新。作者依据求值顺序、时间步控制等特征推导出十一条预测规则，用以确定每条 MR 应被满足的紧密程度以及应采用何种验证检查：对预期严格成立或仅成立至舍入误差的 MR 采用舍入阈值比较，对可在细化过程中恢复的 MR 采用衰减率检查，对预测会失效的 MR 则不作检查。在运行实验之前，作者将预测结果与阈值提交至本地 Git 仓库，随后在八个未经修改的 PDEBench 生成器上运行了 1,206 个实例、涵盖 76 条候选 MR（其中含八条无效对照）。四分类准确率为双精度下 59/76（77.6%）、单精度下 44/58（75.9%），而仅以关系类型作为预测因子时分别为 35/76（46.1%）和 30/58（51.7%）；不过，当把共用舍入检查的两个类别合并后，单精度下的优势即消失。在一项针对一个真实缺陷和 11 个变异体的探索性研究中，所选检查检测出 12 个故障中的 9 个，优于固定容差 10^-3（2/12）和统一的舍入检查（8/12）。在一个独立的留出测试集（pyro-hydro 4.5.1）上，细化后的规则与 14 个观测结果中的 11 个相符，而在修正人工黏性循环的边界后，原本接近二阶的质量残差降至舍入误差水平，一致性提升至 13/14。

---

## 309. OpenGradeBench: A Teacher-Rubric Benchmark for Multimodal Open-Ended Response Grading

**arXiv ID:** 2612.46110 | [PDF](https://arxiv.org/pdf/2612.46110v1)

**作者:** Hehao Qin `[一作]` (Qwen Business Unit of Alibaba), Ni Ji `[通讯]` (Chinese Institute for Brain Research)

**关键词:** `Computation and Language` `Classification` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

开放式回答的评估是LLM-as-a-Judge系统、过程奖励模型以及教育评分的核心任务，然而将一份回答与单一参考解答进行比对，无法可靠地识别出在推理过程或内容上有所不同但同样有效的替代答案。作者提出了OpenGradeBench，这是一个无需参考答案的基准，用于对手写中文K-12（基础教育）答卷图像进行评分，其组织方式围绕一个九学科分类体系，将45种答案操作归入三个任务族，并由经验丰富的教师借助课程标准指南，把四种判定结果（正确、错误、部分正确、未作答）与得分依据、错误和遗漏关联起来。在允许使用OCR与版面信息的1,302个已作答目标上，性能最优的模型准确率为72.2%；在两个基座模型上，评分细则的提出与应用共占798个阶段归因分歧中的603个（75.6%），表明评分细则生成是主要的失败环节。为解决这一问题，作者提出了一种"评分细则优先"的评分框架：评分器首先生成明确的、针对具体条目的评分细则，随后逐条对照各项标准核验学生回答，以给出经过校准的得分。作者使用一个25万规模的混合训练数据集（15.8万条开放式回答样本与9.2万条确定性答案样本）训练了紧凑型的35B和125B评分器，在使用相同开放式回答提示词的情况下，训练后35B模型的准确率从55.6%提升至68.4%，125B模型从59.5%提升至68.6%。

---

## 310. Few Seeds Are Not Enough: Prompt Expansion for Speculative Drafter Adaptation

**arXiv ID:** 2612.46107 | [PDF](https://arxiv.org/pdf/2612.46107v1)

**作者:** Jianghao Wu `[一作]` (Monash University), Yasmeen George `[通讯]` (Monash University)

**关键词:** `Computation and Language` `Domain Adaptation` `Computational Efficiency` `Data-Centric Learning` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文研究了将推测解码草稿模型适配到新工作负载时所面临的冷启动难题——在此场景下仅有少量真实的领域内提示可用——并追问在线策略（on-policy）适配能否弥补这种提示稀缺性。作者发现它无法完全弥补：对同一批提示反复采样更多目标响应会迅速出现收益饱和，而增加不同提示的数量则能持续改善适配质量。梯度分析显示，同一提示所生成的响应之间的冗余度远高于不同提示之间响应的冗余度，一个简单的层次化模型即可刻画响应重采样的收益递减规律，并预测不同提示—响应分配方案的相对有效性。这些发现促使我们扩展提示的覆盖范围，而非仅仅提高响应的重复倍数；作者进一步表明，多种合成提示生成策略都能显著改善少种子草稿模型的适配效果，说明该收益并非依赖于某一特定生成器。他们还提出了一种目标驱动的成对组合方法，可将稀缺的真实提示重新组合为新的领域内适配经验，且不改变草稿模型的目标函数与服务流程；在四个领域上，仅使用16个真实种子提示，该方法在三个领域上即可达到甚至超过使用1,024个真实提示的适配效果，并在第四个领域上接近该效果。

---

## 311. Design and Evaluation of AQFP Physically Unclonable Functions for Cryogenic Hardware Fingerprinting

**arXiv ID:** 2612.46082 | [PDF](https://arxiv.org/pdf/2612.46082v1)

**作者:** Yunpeng Yao `[一作]` (Kyushu University), Olivia Chen `[通讯]` (Kyushu University)

**关键词:** `Emerging Technologies` `Safty and Privacy` `Physics Related`

本工作针对低功耗低温物理不可克隆函数（PUF）的实现难题，提出利用绝热量子磁通参量器件（AQFP）的器件间工艺偏差来构建PUF，同时解决了被捕获磁通可能不可预测地使灰区中心漂移、从而损害PUF响应可重复性的问题。作者基于采用AIST 10 kA/cm²四层平坦化高速标准工艺（PHSTP）制造的AQFP缓冲器设计了PUF，并在4.2 K条件下进行了实验评估。其核心机制是在相反的激励极性下测量缓冲器的开关阈值，提取稳定的差模偏移以生成响应，同时利用共模偏移进行补偿。在两次流片批次中，八个32位响应的平均均匀性为49.61%，平均唯一性为51.00%；对同一芯片间隔30天以上的重复测量实现了零比特错误，展现出可靠的重复性。作者称这是首个基于AQFP的PUF电路的实验验证。

---

## 312. REVEAL: Vision-Language Models Encode More Graph Information Than Their Answers Suggest

**arXiv ID:** 2612.46100 | [PDF](https://arxiv.org/pdf/2612.46100v1)

**作者:** Yosef Yehoshua `[一作]` (Reichman University), Moshe Eliasof `[通讯]` (Ben-Gurion University of the Negev)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Representation Learning` `Graph Neural Network` `Transformer` `Vision Language Model` `Image` `Graph` `Multimodality` `Benchmark`

本文研究了视觉-语言模型在图结构图像上的失败，究竟是因为相关信息根本不存在于图像中、未被模型提取，还是已被提取却在生成的答案中被遗漏。为区分这些情形，作者将图渲染为协方差图（covariance map），其内容可用数学方式刻画，进而在同一批图像上分别度量：从原始像素中可恢复多少信息、从模型内部特征中可恢复多少信息、以及从其答案中可恢复多少信息。在合成图上，简单的图像统计量即可恢复图信息，线性探针也能从所测试的每一个模型的特征中恢复该信息，然而不同家族、不同规模的模型大多将这些信息排除在答案之外，其中若干模型对几乎所有图像都给出同一个答案——这种失败无法通过重新命名答案来纠正。对单个模型的图像特征进行修补（patching）的实验表明，这些特征确实驱动其答案，但驱动出的标签往往是错误的，由此促使作者提出 REVEAL：一种作用于特征的线性读出层，仅需少量标签即可恢复相关信息，并且在多数设置下比将这些带标签图像直接置于上下文中提供给模型更为准确。当与模型一同微调时，REVEAL 在两个长程基准上与在同一批图上调优的图神经网络表现相当，这支持了以下结论：视觉-语言模型所编码的图信息多于其答案所显示的程度，而线性读出层可使这类信息真正用于图学习。

---

## 313. Tail-aware canopy height mapping reveals slope-dependent underestimation of National Forest Inventory tree heights in broadleaf forests

**arXiv ID:** 2612.46095 | [PDF](https://arxiv.org/pdf/2612.46095v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Data-Centric Learning` `Convolutional Neural Network` `Image` `Agriculture Related`

针对国家尺度上实地测量的国家森林清查（NFI）树高数据精度的评估仍然有限，部分原因在于基于深度学习的冠层高度图（CHMs）在高度分布尾部（训练样本稀疏区域）变得不可靠。为解决这一问题，作者提出了残差校正自适应回归集成方法（RARE），该方法以模型间分歧度作为数据稀疏性的代理指标，自适应地对集成成员进行重新加权，并在采样稀疏区域施加残差校正；作者将其应用于U-Net模型，以Google卫星嵌入（Google Satellite Embedding）为输入、GEDI数据为训练目标，开展了韩国全国尺度的冠层高度制图。在基于GEDI的评估中，未经RARE校正的U-Net预测在30米以上开始出现饱和；RARE缓解了该饱和现象，使平衡平均绝对误差（bMAE）从5.46米降至5.22米，但标准平均绝对误差（MAE）由3.43米略升至3.49米，R²由0.72降至0.70，表明尾部精度与整体拟合之间存在权衡。在与独立机载激光扫描（ALS）数据的验证中，经RARE校正的基于GEDI的冠层高度图取得了8.84米的bMAE、3.34米的MAE和0.37的R²，其bMAE显著低于现有全球冠层高度图（11.77–16.46米）以及未经RARE校正的同一基于GEDI的冠层高度图（10.68米）。利用全国冠层高度图，作者发现随着坡度增大，冠层高度图数值超出NFI树高测量的幅度也随之增大；基于ALS的分析进一步揭示，在坡度大于15度的阔叶林中，NFI树高被低估，且低估程度随坡度增加而加剧；由于此类森林覆盖韩国森林面积的39.9%，作者指出这一NFI偏差可能会影响国家温室气体清单等下游应用。

---

## 314. TFM-Rank: Efficient In-Context Learning to Rank with Tabular Foundation Models

**arXiv ID:** 2612.46070 | [PDF](https://arxiv.org/pdf/2612.46070v1)

**作者:** Maojun Sun `[一作]` (Hong Kong Polytechnic University), Jian Huang `[通讯]` (Hong Kong Polytechnic University)

**关键词:** `Information Retrieval` `Retrieval` `Recommendation System` `Computational Efficiency` `Compression` `Optimization` `Transformer` `Retrieval-Augmented Generation` `Tabular` `Benchmark`

表格基础模型（Tabular Foundation Models，TFMs）能够以情境学习（in-context learning）方式完成排序，但其有限的上下文窗口制约了其在大规模搜索与推荐场景中的应用。这里的核心权衡在于：逐查询检索虽能保持局部相关性，却需对重叠的历史数据进行重复编码；而单一共享上下文则以牺牲查询特异性为代价。为解决这一问题，本文提出 TFM-Rank，它融合了三个组件：用于将具有相似候选特征的历史查询分组的自适应查询聚类（Adaptive Query Clustering）、用于构建保留查询内相关性对比关系的紧凑可复用上下文的锚定压缩（Anchored Compression），以及基于成对偏好训练、用于优化冻结 TFM 预测结果的共享排序适配器（Shared Ranking Adapter）。此外，本文还给出了无需训练的变体 TFM-Rank Lite，它省略了适配器，从而大幅降低了离线准备开销。在八个搜索与推荐基准测试和七种上下文预算设置下，TFM-Rank 在 28 种配置中排名第一，平均 NDCG@10 达 0.7167；而 TFM-Rank Lite 以更高的效率达到 0.7082 的 NDCG@10，二者共同位于精度—时间帕累托前沿。基于 TabPFN-3.5，TFM-Rank 与 TFM-Rank Lite 对 160 条查询的排序速度分别比逐查询检索快 7.3 倍和 48.7 倍。

---

## 315. When Requirements Leave Choices Open: How Coding Agents Ask, Assume, and Implement

**arXiv ID:** 2612.46079 | [PDF](https://arxiv.org/pdf/2612.46079v1)

**作者:** Kunyi Li `[一作]` (Zhejiang University), Jun Zhou `[通讯]` (WeChat Pay, Tencent Inc)

**关键词:** `Software Engineering` `AI Code Assistant` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本研究考察编码智能体（coding agents）如何处理模糊需求，聚焦于其中个体层面尚未解决的行为选择，即所谓的"利益相关者决策"（stakeholder decisions）——探究智能体会就哪些决策提出澄清请求、哪些决策被其静默地自行解决，以及最终实现了什么。研究使用 DClar-Bench，这是一个受控基准，涵盖 11 个代码仓库中的 50 项功能实现任务与 95 项利益相关者决策；该基准针对每一项决策记录：需求是否揭示了该未解决的面向、仓库证据是否能唯一地解决该决策，以及错误选择会带来多大的后果。三个模型（GPT-5.5、DeepSeek-V4-Flash 和 GLM-5.3-Flash）在同一 OpenHands 框架下接受评估，结果显示：仅当需求点明未解决面向但未给出其取值时，GLM-5.3-Flash 达到了 61.7% 的恢复率，而其他所有模型—可见性组合均低于 40%。当仓库证据无法解决某项决策时，智能体会提出更多澄清问题；但随着错误选择后果的加剧，它们并未可靠地提升提问频率，反而只要存在貌似合理的代码库先例就会抑制提问——即便面对高影响的决策也是如此。对于 DeepSeek-V4-Flash 和 GLM-5.3-Flash，超过 94% 的经澄清决策被按预期实现，而静默执行则默认遵循仓库先例：当先例与利益相关者意图一致时会成功，但在二者冲突时则系统性地失败。这些发现表明，自主执行不能被信任去补全被省略的需求或推翻代码库惯例，且仅评估最终代码结果会将先例一致性误当作对欠规范问题的妥善处理。

---

## 316. LLMs' Intermediate Thinking Tokens Are Weak Predictors of Human Cognitive Effort in Scientific Misconception Judgments

**arXiv ID:** 2612.46075 | [PDF](https://arxiv.org/pdf/2612.46075v1)

**作者:** Harsh Nishant Lalai `[一作]` (Johns Hopkins University), Sashank Varma `[通讯]` (Georgia Institute of Technology)

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

科学迷思是直觉性但并不准确的信念，即使在接受正规科学教育之后仍可能持续存在；对人类而言，评估涉及这些迷思的陈述时往往会出现直觉与科学知识之间的冲突，通常表现为更长的反应时。本研究考察大语言模型中中等程度的思考词元数量——一种可观察的推理努力信号——在评估相同的迷思类陈述时是否与人类反应时相对应，因为这可能使思考词元数量成为衡量人类认知努力的可扩展替代指标。作者使用涵盖多个科学领域的700条迷思类陈述以及七个当代大语言模型，检验了分类准确率、思考词元数量与答案正确性之间的关系，以及思考词元数量与人类反应时之间的对应关系。结果显示，大语言模型在识别科学迷思方面总体有效，但错误回答始终比正确回答产生更多的思考词元。然而，思考词元数量与人类反应时仅呈现弱到中度的对应关系，对其变异的解释力有限，这表明思考词元数量并非人类认知努力的可靠题目层面替代指标。

---

## 317. Two Birds, One Token: A Shared Representation for Unified World Modeling and Policy Learning in Minecraft

**arXiv ID:** 2612.46165 | [PDF](https://arxiv.org/pdf/2612.46165v1)

**作者:** Hang Yin `[一作]` (Shanghai Jiao Tong University), Junchi Yan `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Computational Efficiency` `Compression` `Convolutional Neural Network` `Transformer` `World Model` `Auto Encoder` `Image` `Video` `Multimodality` `Sequential`

Minecraft 游戏中的智能体需要理解自身动作如何改变场景并以低延迟作出响应，但离散的自回归世界模型受限于冗长的词元序列，生成效率低下，而图像段与动作段相互分离又使得跨帧的并行解码变得复杂。为解决这一问题，作者提出了一种使用共享离散词元来表示视觉观测与控制的框架：在预训练视觉分词器的基础上，模型采用动作条件化的特征调制，对隐藏图像特征通道进行缩放与平移，从而在量化之前融入动作信息，使得帧及其对应的控制信号均可从同一批词元中恢复。为压缩该表示，一个卷积分支首先将局部特征聚合为更小的规则空间网格，随后将一个冻结的卷积分支与一个可训练的 Q-Former 分支配对，由后者预测残差修正，用全局上下文丰富压缩后的表示；由此得到的规则网格支持时空对角解码，且该分词器支持 2 倍和 4 倍的词元压缩。在 Minecraft 游戏场景上的实验表明，2 倍压缩的世界模型在所评估的方法中取得了当前最优的视觉预测质量以及与之相当的动作预测精度，并且借助时空对角解码，模型在 2 倍压缩下达到 14.5 FPS，在 4 倍压缩下达到 18.6 FPS，接近实时流式传输所要求的 20 FPS 目标。

---

## 318. Singularity-Free Spectral Straightening for One-Step Super-Resolution

**arXiv ID:** 2612.46153 | [PDF](https://arxiv.org/pdf/2612.46153v1)

**作者:** Hanyu Xie `[一作]` (Zhengzhou University), Liuqian Wang `[通讯]` (Zhengzhou University)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Computational Efficiency` `Optimization` `Flow-based Model` `Ordinary Differential Equation` `Image`

一步式平均流模型（MeanFlow）通过学习区间平均速度场实现了高效的图像超分辨率，但现有方法依赖于与频率无关的线性白噪声插值，忽略了低分辨率输入在不同空间频率上条件不确定性的巨大差异。此外，更直的路径并不必然产生良性的训练目标，反而可能导致速度监督不稳定；在超分辨率任务中，来自低分辨率输入的强低频约束会造成数据—噪声尺度失配，使干净数据附近的边际概率流加速度急剧增大，并放大 MeanFlow 的区间修正。针对这些问题，作者提出了 Adapt-LP-X-ESQI，一种面向一步式超分辨率的频率选择性、无奇异性的平均流框架。他们推导出了条件谱尺度、边际加速度与 MeanFlow 修正之间的闭式关系，并通过二重交叉拟合离线标定各频率的残差尺度。在由未知条件均值的仿射传输与白噪声终点唯一确定的信号调度下，他们构造出唯一的非负噪声包络，使低频尺度呈线性演化，同时保持精确的高频线性流，并具备失配安全的路径拉直范围。他们还证明了一个不可避免的干净端奇异性定理：在固定 t=1 且 σ(t) ≥ t 的条件下，严格降低干净端加速度会迫使逐样本速度标签发散；他们提出的精确干净域消除方法与频率自适应有界归一化可在线性时间内消除这一奇异导数，保证噪声系数一致有界（≤1），并在标准 1-NFE 接口下实现精确的高频线性等价性。在 DIV2K ×4 上的实验证实了该方法在低频轨迹直线性、训练稳定性和一步重建质量方面均有显著提升。

---

## 319. TydFlow 1.0: Sign-Equivariant Multi-Resolution Causal State Models with Non-Parametric Series Memory for Universal Time-Series Forecasting

**arXiv ID:** 2612.46161 | [PDF](https://arxiv.org/pdf/2612.46161v1)

**作者:** Guanqiao Chen `[一作]` (New York University), Chunhui Wang `[通讯]` (Effyic Technology Co., Ltd.)

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Time Series` `Sequential` `Benchmark`

TydFlow 1.0 是一种用于通用时间序列预测的因果 Transformer，它将若干通常交由通用序列模型从数据中学习的结构性属性直接硬编码到模型之中。该模型通过将每个隐状态划分为偶数部分与奇数部分来强制实现精确的符号等变性，在结构上保证分位数不交叉，并以多种时间分辨率读取历史序列——即 8 步、16 步和 32 步的片段（patch）——将未来视为缺失的片段，并依据各预测区间的宽度对这三种读数进行融合。一个无参数的因果记忆机制使输出层能够从更早的周期以及与日历对齐的同期序列中进行复制，从而提供非参数的序列记忆能力。作者在 356 亿条公开观测数据上预训练了四种规模的模型，参数量从 1890 万到 3.157 亿不等，未使用随机生成的序列、教师模型或网络集成。在 GIFT-Eval 的 97 个配置上，TydFlow-1.0-Base 取得了 0.6489 的 MASE 和 0.4415 的 CRPS，在 2026 年 12 月排行榜快照中 119 个提供公开复现代码的条目里排名第四（投稿正在评审中）。在参数规模相当的对比中，TydFlow-1.0-Tiny 的排名优于 Chronos-3 Tiny，且参数量少 24%，并以不足其十七分之一的规模优于零样本模型 TimesFM-3。模型权重、推理代码及完整评估结果均已公开发布。

---

## 320. Do Not Cross the Boundary: Within-Class Whitening for Test-Time Adaptation

**arXiv ID:** 2612.46136 | [PDF](https://arxiv.org/pdf/2612.46136v1)

**作者:** Mansoo Jung `[一作]` (Seoul National University), Jungwoo Lee `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Domain Adaptation` `Optimization` `Representation Learning` `Image`

测试时自适应（TTA）仅利用无标签测试数据对已部署模型在域偏移条件下进行重新校准，但现有大多数TTA方法只调整与类别无关的统计量，而忽视了每个类别内部特征分布的畸变。作者观察到，域偏移会使每个类别的协方差被拉长，而现有TTA方法在自适应之后仍使其保持拉长状态，这可能导致部分样本越过决策边界而持续被误分类。为解决这一问题，作者提出了类内白化（Within-Class Whitening, WCW）——一种插件式方法，它利用类平均的类内协方差对倒数第二层特征进行白化，既不需要反向传播，也不需要预先计算的源域统计量。通过分析仿射特征变换族，WCW被设计为使类平均的类内协方差各向同性，作者从理论上界和实证测量两方面验证了这能降低样本越过决策边界的概率。作者进一步发现，将白化范围限定在类内成分可以避免因重排类均值而隐式注入均匀类别先验的问题。在多种数据集、骨干网络和自适应场景下的大量实验表明，WCW能够持续提升具有代表性的参数更新类TTA方法，在多数情况下优于现有的TTA插件，并显著稳定了自适应过程。

---

## 321. Binary-Output Gelfand-Pinsker Channels: Extreme Strategies and Induced Degradation

**arXiv ID:** 2612.46112 | [PDF](https://arxiv.org/pdf/2612.46112v1)

**作者:** Eitan Spivak `[一作]` (Ben-Gurion University), Haim H. Permuter `[通讯]` (Ben-Gurion University)

**关键词:** `Information Theory` `Optimization`

本文研究了输出为二进制且无输入代价约束的有限字母表 Gelfand-Pinsker 信道，探讨了达到容量所需的编码策略问题。作者证明，两种固定编码策略即已足够：一种在每个信道状态下使输出为 1 的概率最小化，另一种则使其最大化。此外，容量可由一个取值不超过两个的辅助随机变量达到。证明的关键机制在于：将每个辅助字母在这两种极端策略之间进行拆分，同时保持其条件状态分布和输出律不变，随后利用条件数据处理不等式将采用同一策略的字母合并。这一约简过程固定了编码器，使得只需针对每个状态优化一个策略选择概率。作者还进一步证明，每一个达到容量的二进制方案都满足形如 P_{S|V} = P_{Y|V}D（其中 D 为某个随机核）的退化条件，该条件为达到容量的嵌套极化码构造提供了所需的结构性要求。

---

## 322. Dual-Purpose Pilots for Blind Space-Time Nulling of Wideband Jammers in MIMO-OFDM

**arXiv ID:** 2612.46124 | [PDF](https://arxiv.org/pdf/2612.46124v1)

**作者:** M. A. Teeti `[一作]` `[通讯]`, M. A. Teeti

**关键词:** `Information Theory` `Optimization`

本文研究了"子空间隐藏式干扰缓解"（MASH）技术在应用于宽带干扰场景下逐OFDM子carrier时的脆弱性。MASH是一种通过将用户信号嵌入保密时域子空间来保护多天线基站免受干扰攻击的技术。现有的逐子载波MASH方法是为平坦衰落信道设计的，可被宽带干扰者利用——此类干扰者无需遵循OFDM结构或尊重循环前缀（CP），从而可能耗尽空间自由度，并且该方法会产生至少每个干扰天线一个OFDM符号外加每个用户一个符号的开销。为克服这些局限，作者提出了卷积式MASH（C-MASH），该方法保留了保密嵌入的核心思想，但在CP去除之前利用一个短的时空卷积滤波器对干扰进行置零。该方案总共仅需少量OFDM符号的导频开销，因为相同的导频具有双重用途：既用于暴露干扰者，又用于用户信道估计。当信道知识不可用时，可取消导频并盲辨识滤波器。作者证明了：若干扰者在每个OFDM符号的一个采样位置上活跃，则每个干扰天线一个开销符号既是必要的也是充分的；若干扰者在多个活跃位置上工作，则更少的开销符号即可满足要求，且CP只需覆盖用户信道和滤波器而非干扰信道。在违反CP的强干扰条件下的仿真结果表明，C-MASH的性能优于 genie辅助的逐子载波检测方法，并在基站天线数远多于干扰者天线数时接近无干扰性能。

---

## 323. Implicit Variance Reduction via Algorithmic Stability: Minibatch-Prox for Nonconvex Stochastic Optimization

**arXiv ID:** 2612.46078 | [PDF](https://arxiv.org/pdf/2612.46078v1)

**作者:** Weiran Wang `[一作]` `[通讯]` (University of Iowa), Weiran Wang (University of Iowa)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency`

本文研究随机非凸优化问题，采用小批量邻近（minibatch-prox）框架，将该问题归约为一系列强凸经验风险最小化子问题，这些子问题可由任意凸求解器作为黑箱来求解。作者表明，对每个子问题施加一个线性倾斜（linear tilt）——类似于方差缩减中的控制变量——可将小批量邻近法转化为隐式版本的 SARAH/SPIDER 或 STORM，同时保持每个子问题的强凸性；而对每个子问题执行一步梯度下降则可恢复显式的 SARAH。直接分析之所以失效，是因为新的迭代点依赖于同一个小批量，从而破坏了估计量误差增量的鞅差性质；关键的洞见在于，每个这样的增量恰好等于一个强凸 ERM 问题在其自身极小值点处的梯度泛化间隙，因此算法稳定性可以对其进行控制，从而得到与小批量大小 b 成 1/b 量级的偏差，比 1/√b 的波动小 √b 倍。采用周期性重启或 STORM 式的遗忘因子，该方法能够以 O(ε⁻³) 个样本找到 ε-稳定点，这一速率与显式方差缩减方法相同，并且在均方光滑问题的随机一阶方法中是最优的；即使使用不精确求解——即任意能将次优性按常数因子收缩的凸求解器运行 O(log b) 次迭代——该保证依然成立。此外，由于邻近权重只需超过弱凸性常数而非光滑性常数，分布式实现可以使用更大的小批量、以更少的通信轮次完成优化，相比显式方差缩减方法可提升最多达这两个常数之比的倍数（忽略对数因子）。

---

## 324. The Cost of Incentives in Sequential Allocation with Noisy Feedback

**arXiv ID:** 2612.46168 | [PDF](https://arxiv.org/pdf/2612.46168v1)

**作者:** Tianyan Long `[一作]`, Xiaotie Deng `[通讯]`

**关键词:** `Computer Science and Game Theory` `Optimization` `Sequential`

本文研究了企业在激励相互竞争流量分配的各部门披露私有信息时能够获得多少收益，所研究的分配问题具有噪声利润以及流量对未来生产率反馈微弱等特征。作者证明，在内点条件与边际条件下，仅以未来流量作为对真实报告的奖励，就能将 N 期内的期望利润损失（相对于完全信息情形）从无报告时的 Θ(N) 降低到最优的 Θ(log N)。当 V 界定了各部门累计收费的方差、e 表示其偏离策略的期望收益时，在 V+e²≤cN（c>0 充分小）的条件下，讲真话下的最小损失为 Θ(log(1+N/(1+V+e²)))。除流量模型之外，本文的正交性论证还解决了 Blanchard 与 Jaillet 提出的公开问题 1：对于取值独立同分布均匀分布的两个智能体，它证明了累计福利损失相匹配的对数下界；而在一个取值独立同分布二元需求的两智能体示例中，作者将其上界构造加以调整，把最优福利与个体效用保证之和之间的差距，从 Csóka 等人机制中最优阈值机制下的 Θ(√N) 缩小到最优的 Θ(log N)。在均衡选择方面，当 e=O(√N) 时，存在一个无需转移支付的单一机制使讲真话成为精确均衡，并在有利与不利的均衡选择下均达到最优速率；然而当 e=√N 时，最优的 e-近似贝叶斯—纳什均衡代价为 Θ(1)，每个精确均衡的代价为 Θ(log N)，而最坏的近似均衡代价为 Θ(√N)。

---

## 325. Separating Look-Alike Places and Aligning Revisits in Feed-Forward 3D Reconstruction

**arXiv ID:** 2612.46116 | [PDF](https://arxiv.org/pdf/2612.46116v1)

**作者:** Yi Huang `[一作]`, Yao Zhu `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Robotic Intelligence` `Transformer` `Simultaneous Localization and Mapping` `Image` `Video` `Sequential` `Benchmark`

机器人和增强现实系统需要三维地图，既能将外观不同但视觉上高度相似的位置区分开来，又能正确对齐对同一位置的多重访问，这一挑战在具有重复布局的环境中（如房间几乎完全相同的酒店）尤为突出。基于外观关联帧的前馈重建模型倾向于将不同房间合并，而视觉里程计虽能通过运动追踪加以区分，却受累积漂移影响而导致重访对齐错误。作者提出 Odo3R，一种里程计引导的前馈三维重建方法，通过协调这两种线索来兼顾二者优势：利用冻结的前馈模型 π³ 在连续帧的重叠窗口上估计视觉里程计，通过共享帧串联局部轨迹，并引入可训练的位姿注入模块，将尺度归一化的相对里程计位姿融入对稀疏关键帧的全局注意力中。该模型在同时暴露两类冲突的序列上训练——即里程计可区分的视觉相似房间，以及里程计无法对齐的重访场景——并在推理时通过单次前向传播预测相机位姿和稠密点图。作者还发布了 HotelTwins，包含渲染与真实酒店的两类基准以及用于训练的渲染酒店数据。在 HotelTwins-Real 上，Odo3R 将其基础模型 π³ 的联合成功率 AUC 从 0.03 提升至 0.79，且该方法可跨基础模型泛化，应用于 Pi3X、VGGT 和 MapAnything 时均提升了联合成功率。

---

## 326. Approximating EFX through a New Notion of Fairness

**arXiv ID:** 2612.46071 | [PDF](https://arxiv.org/pdf/2612.46071v1)

**作者:** Rui Dai `[一作]` (Beijing Institute of Technology), Zihe Wang `[通讯]` (Renmin University of China)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了可加性设定下不可分割任务的公平分配问题。作者提出了一种多项式时间算法，该算法对于三个代理能够保证产生4.18-EFX或1.24-比例公平分配。他们还引入了一个新的公平性概念——离散完美性（DP），适用于任务分配，并通过提供高效算法证明了两个代理情形下DP分配的存在性。对于n个代理的一般情形，他们提出了一种近似DP的算法。作者认为DP概念具有独立的研究价值，并可能在所研究的直接问题之外具有更广泛的应用前景。

---

## 327. Thinking with Noise and Reflection for Creative Writing

**arXiv ID:** 2612.46083 | [PDF](https://arxiv.org/pdf/2612.46083v1)

**作者:** Chen Wang `[一作]` (University of Melbourne), Meng Yang `[通讯]` (Monash University)

**关键词:** `Computation and Language` `Generation` `Transformer` `Large Language Model` `Text`

大语言模型能够生成流畅的文本，但在开放式创意写作中往往难以产出令人惊喜的原创内容；尽管温度采样等解码策略可以提升多样性，但它们仅在输出分布层面起作用， tends to 使生成文本贴近常见的表达模式。为解决这一问题，作者提出了"噪声与反思思考"（Thinking with Noise and Reflection，TwN+R）框架，这是一种表示层面的推理时框架，将受控的内部扰动与基于反思的优化相结合：其中"噪声思考"模块向注意力输出的嵌入注入角度噪声，在保持其范数不变的同时扰动其方向；随后"反思"模块对含噪回复进行批评与改写，在保留其中有价值的非常规内容的同时提升连贯性与可读性。在两个开源指令微调大语言模型上的实验表明，该框架在各种采样设置下均能提升语义多样性，人工评估进一步显示，完整框架生成的输出在感知新颖性与美学质量方面更受普通读者青睐。

---

## 328. OSM-VSLAM: A General OpenStreetMap-Aided Framework for On-Road Stereo Visual SLAM

**arXiv ID:** 2612.46086 | [PDF](https://arxiv.org/pdf/2612.46086v1)

**作者:** Lingtong Zhong `[一作]` (Southeast University), Guoqing Chen `[通讯]` (Southeast University)

**关键词:** `Robotics` `Pose Estimation` `Autonomous Driving` `Optimization` `Simultaneous Localization and Mapping` `Image` `Sequential`

本文针对立体视觉里程计中的漂移与尺度歧义问题，提出了OSM-VSLAM——一个利用OpenStreetMap（OSM）数据约束道路场景立体视觉SLAM的通用框架。作者指出，尽管OSM在理论上可以限制漂移，但其道路中心线并不精确、道路宽度常常缺失，且长直路段无法提供已行驶距离的信息。该方法仅使用里程计的相对位姿，因此立体前端可以互换。与将车辆拉向中心线的做法不同，其实时层利用道路方向、远处道路点之间的弦以及单侧行驶走廊，并从地图中估计里程计尺度。一个独立的在路约束仅将发布的位姿逐步移回道路，而不干扰估计器；同时，建图层反复求解迄今的整段行驶轨迹，使后续的弯道、环路或形状匹配能够修正轨迹的前段部分，并伴随每次求解生成彩色稠密地图。其前端为改进的SOFT2，用由远处点估计的立体偏移量替代自由外参。在KITTI的十个序列上的实验中，平均水平误差从仅使用视觉里程计时的4.99米降至实时2.33米、最终地图轨迹1.45米，超出OSM走廊的帧比例从36.5%降至0.7%。在相同参数下应用于ORB-SLAM3里程计时，该框架将误差从8.55米降至3.53米。此外，回环与高度链使同一地点两次经过之间的平面不匹配从1.40米降至0.41米，高程不匹配从4.63米降至0.03米。

---

## 329. Structural Neglect Matters: Overfitting and Its Mitigation in Graph Contrastive Learning

**arXiv ID:** 2612.46091 | [PDF](https://arxiv.org/pdf/2612.46091v1)

**作者:** Chengpei Wu `[一作]` (Hiroshima University), Yang Lou `[通讯]` (Hiroshima University)

**关键词:** `Machine Learning` `Representation Learning` `Graph Neural Network` `Contrastive Learning` `Graph`

图对比学习（GCL）是无监督图表征学习中一种被广泛应用的框架，其通常采用基于图神经网络（GNN）的编码器，从节点属性和图结构中捕获具有信息量的表征。与人们普遍预期优化对比目标能够提升表征判别性相反，本工作揭示了对图对比目标进行过度优化反而会损害所学表征：随着优化的进行，编码器逐步丢失结构信息，最终降低了所得表征在下游任务上的判别能力——作者将这一现象称为"对比过拟合"（contrastive overfitting）。通过理论分析和大量实证研究，作者识别出对比过拟合背后的机制，并刻画了过度对比优化如何导致结构信息的逐步退化。在这些发现的指导下，作者提出了进度自适应调控方法（PARE），这是一种简洁而有效的自适应训练策略，可集成到现有的图对比学习方法中以缓解对比过拟合。大量实验证明了PARE在多种图对比学习方法上的有效性。

---

## 330. Landsat-LeJEPA: Temporal Generalization for Historical Land Cover Mapping with Contemporary Reference Data

**arXiv ID:** 2612.46077 | [PDF](https://arxiv.org/pdf/2612.46077v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Representation Learning` `Segmentation` `Contrastive Learning` `Image` `Time Series`

本文探讨了在现代土地覆盖参考数据上训练的模型能否应用于跨越四十年的历史Landsat影像，尽管传感器和成像条件的差异会随时间改变地表反射率。作者提出了Landsat-LeJEPA，一种自监督预训练方法，将Landsat地表反射率转化为时间一致的128维像级表征，并生成了1984年至2023年朝鲜半岛逐年30米分辨率的土地覆盖制图。时间泛化能力利用韩国国家土地覆盖参考图（七个类别）在1989年、1999年、2010年和2019年的数据进行评估，其中在2019年参考数据上训练的分类器无需重新训练即应用于三个更早的年份。在最长的迁移区间（从2019年到1989年），Landsat-LeJEPA表征使分类器在1989年与2019年训练所得的宏平均F1分数几乎相同（60.2%对59.4%），而传统输入则显著退化：COLD时间序列特征的宏平均F1从64.2%降至49.7%，时间序列光谱指标的宏平均F1从62.2%降至36.9%。这些结果表明，该自监督表征学习方法提供了时间一致的输入，使在当代参考数据上训练的土地覆盖分类器能够跨三代Landsat传感器实现泛化。

---

## 331. Verifast: Verifiable FHE as Efficient as plain XOR-free FHE

**arXiv ID:** 2612.46258 | [PDF](https://arxiv.org/pdf/2612.46258v1)

**作者:** Osman Biçer `[一作]` (University of Basel), Christian Tschudin `[通讯]` (University of Basel)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency`

本文提出了 Verifast，一种面向布尔电路的实用且高效的可验证全同态加密（FHE）方案，其构建基础是 Gennaro 等人（Crypto 2010）的混淆电路构造。Verifast 将一个无 XOR 的 FHE 方案（例如在单比特明文空间上的 BFV 或 BGV，或 Chen 等人 2024 年提出的 FreeXOR TFHE）与一种名为 MinimalistGC 的新型混淆电路方案相结合，后者的安全性可证明地基于一个新假设——"扩展一次一密"（extended one-time pad，EOTP）。作者证明，EOTP 足以构建具备不可关联性（obliviousness）与真实性（authenticity）属性的混淆电路，这与以往依赖伪随机函数等高乘法复杂度原语的混淆电路研究形成对比。为了具体实例化 EOTP，本文通过一种优化设计并精细调优参数选择，利用了 Wagner 的后量子安全广义生日问题（k-XOR），从而得到一个候选方案，使得对每个外包函数的门仅需 1 个 AND 门即可完成混淆电路求值。作者报告称，与不切实际的最先进可验证 FHE 方案相比，Verifast 的求值开销降低了若干个数量级。

---

## 332. GuideStar: Architecture-Native Spatial Guidance for Space-Time Autoregression Video Generation

**arXiv ID:** 2612.46257 | [PDF](https://arxiv.org/pdf/2612.46257v1)

**作者:** Shanhui Mo `[一作]` (Independent Researcher), Yue Ma `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Video` `Image`

面向视频生成的时空金字塔自回归（AR）模型缺乏细粒度的空间控制能力，而将二维控制机制直接迁移到该设定中会引入两个关键挑战：其一是尺度-频率冲突，即在早期粗粒度阶段注入细粒度控制会破坏全局结构，而仅在后期细粒度阶段注入又为时过晚、无法影响时空布局；其二是控制粒度失配，即单一的全分辨率控制表示无法在由粗到细的生成过程中提供与各阶段相匹配的引导。为解决这些问题，作者提出了 GuideStar，一种面向时空金字塔自回归视频生成的架构原生空间控制框架。GuideStar 构建了索引对齐的控制金字塔，为每个视觉生成阶段提供与其时间块和空间尺度相匹配的控制特征，并采用调度一致的残差注入方式，通过零初始化的逐词元残差将这些特征融入主干网络，既避免了额外的时间尺度掩码，又使注入的引导能够在主干网络原生的自回归可见性约束下传播。一个轻量的任务偏置机制进一步在共享控制通路中区分多样的空间条件，从而在单一模型中实现对深度、表面法线、Canny、草图和 HED 的统一控制。大量实验表明，GuideStar 在空间控制精度上始终优于架构匹配的自回归基线，同时保持了具有竞争力的视觉质量与时序一致性。

---

## 333. A Uniform 3-Approximation for Locally Greedy Superstrings

**arXiv ID:** 2612.46250 | [PDF](https://arxiv.org/pdf/2612.46250v1)

**作者:** Maksim Nikolaev `[一作]` `[通讯]` (Steklov Institute of Mathematics at Saint Petersburg, Russian Academy of Sciences), Maksim Nikolaev (Steklov Institute of Mathematics at Saint Petersburg, Russian Academy of Sciences)

**关键词:** `Data Structures and Algorithms` `Optimization`

最短公共超串问题的贪心算法近期被证明具有3的近似比。本工作给出了一个初等证明，表明仅凭局部贪心性即可得到同样的界：若某次合并中单独改变其两个字符串中的任意一个都无法使重叠增大，则称该合并为局部贪心的。主要结果将局部贪心超串与任意一个包含每个输入串至少三次出现的词进行比较：通过为每个输入串选取三个不同的出现（允许重叠），并对每个非空模式考察其诱导出现——即完全落在某个已放置输入串内部的那些出现——可以发现所选副本诱导出的出现数不少于局部贪心超串中的出现数。由此得到界：局部贪心超串的长度至多为 OPT + 2·OPTCC ≤ 3·OPT，其中 OPT 为最短公共超串的长度，OPTCC 为最小环覆盖的代价。

---

## 334. TS-HotIndex: Time-Series-Aware Predictive Query Indexing for Blockchain Data Retrieval

**arXiv ID:** 2612.46232 | [PDF](https://arxiv.org/pdf/2612.46232v1)

**作者:** Chenchen Yan `[一作]` (Northeastern University), Zhiqiong Wang `[通讯]` (Northeastern University)

**关键词:** `Databases` `Retrieval` `Computational Efficiency` `Optimization` `Time Series`

区块链系统在高效检索被反复查询的历史数据方面面临日益严峻的挑战，这类查询涉及验证、分析、溯源追踪与合规审计。现有的区块链查询方案主要优化已到达查询的求值过程，而以存储为中心的方案则依据静态规则或回溯式访问计数来放置数据；二者都无法预判下一个查询窗口将落在何处，因而对周期性需求、突发流量和热点迁移的响应均较为迟缓。为此，作者提出 TS-HotIndex——一种时序感知的预测式查询索引框架，它将分片级访问日志归纳为五个可解释的时序因子，预测下一窗口的分片热度，并将该预测结果物化为两级索引，把每个预测的热分片与其存储位置及验证引用绑定起来。查询时首先探测时序热桶，否则回退至完整的分片目录，因此预测仅作为优化手段而非正确性依赖，同时 Merkle 式承诺保证每个被接受的答案均可审计。实验表明，与静态认证索引相比，TS-HotIndex 将查询延迟降低 18.2%、吞吐量提升 22.3%，在热点迁移条件下延迟降低 21.1%，且生成的证明为 412 字节，小于静态索引的 448 字节。

---

## 335. Starve the MLP, Feed the Attention: Resolving Vision-Knowledge Conflicts in VideoLLMs

**arXiv ID:** 2612.46193 | [PDF](https://arxiv.org/pdf/2612.46193v1)

**作者:** Chanyong Yoon `[一作]` (Yonsei University), Seong Jae Hwang `[通讯]` (Yonsei University)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Video` `Text` `Multimodality` `Physics Related`

现代视频理解模型在生成回答时往往过度依赖内在的文本先验，而非实际的视觉证据，这一问题被称为"视觉-知识冲突"，在处理描绘反事实物理规律的视频时尤为突出——模型会幻觉出标准物理规则，而非将输出锚定于真实的视觉输入。机制层面的分析表明，随着Transformer层数的加深，这些语言先验在残差流中逐渐占据主导地位，从而有效地压制了视觉词元。为解决这一问题，作者提出了Vertex（视觉证据恢复与文本排除）框架，这是一种零样本、推理阶段的干预方法：它首先分离物理运动以生成二值化的运动学掩码，进而利用这些掩码构建不同的潜在几何子空间；在推理过程中，该框架通过强化对真实视觉证据的关注并过滤参数化的文本偏差，实现对模型的重新平衡。在反事实物理基准上的评估表明，Vertex能够减少视觉-知识冲突，其表现优于标准基线方法，为基于真实证据的视频理解提供了更为稳健的框架。

---

## 336. Code-Guided Policy Learning

**arXiv ID:** 2612.46251 | [PDF](https://arxiv.org/pdf/2612.46251v1)

**作者:** Yaoyutong Shen `[一作]` (University of Hong Kong), Hongyang Du `[通讯]` (University of Hong Kong)

**关键词:** `Robotics` `Robotic Intelligence` `Knowledge Distillation` `Convolutional Neural Network` `Agentic AI` `Image`

近年来，编码智能体（coding agent）在解决复杂机器人操作任务方面展现出强大能力，其通过生成并迭代优化可执行程序来完成任务，但现有方法要么依赖智能体直接控制机器人，导致较高的延迟与推理成本，要么部署可执行程序，而这类程序的开发需要大量工作才能保证真实环境中的鲁棒性。尽管将编码智能体的能力蒸馏到神经策略中是一个很有前景的方向，但已有方法主要依赖离线演示数据生成，限制了能力迁移的效果。为此，本文提出了代码引导的策略学习（Code-Guided Policy Learning, CGPL），作为一种通用的"智能体到策略"学习范式，利用可执行程序来引导神经策略的学习。CGPL 使编码智能体能够构建闭环的程序化教师，借助特权仿真器状态，通过同策略蒸馏为基于 RGB 输入的策略提供动作监督；并进一步引入学生感知的教师优化机制，由编码智能体诊断学生的失败案例并迭代修改教师程序，以提升学生的可学习性。该方法在 DexJoCo 上取得 98.4%、在 EmbodiedSWE 上取得 94.4% 的平均成功率，而所用策略仅为 310 万至 450 万参数的简单 CNN-MLP 结构，分别比最强的基于学习的基线方法高出 23.2 和 28.1 个百分点。该方法还在三项真实世界操作任务上展示了零样本仿真到真实的迁移能力，所学策略在新物体摆放、失败恢复以及对外部扰动的鲁棒性方面均表现出良好的泛化性。

---

## 337. U3M: Unbiased Multiscale Modal Fusion Model for Multimodal Semantic Segmentation

**arXiv ID:** 2612.46215 | [PDF](https://arxiv.org/pdf/2612.46215v1)

**作者:** Bingyu Li `[一作]` (University of Science and Technology of China), Xuelong Li `[通讯]` (Institute of Artificial Intelligence, China Telecom)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Autonomous Driving` `Multimodality`

多模态语义分割作为交通系统中的关键组成部分，通常通过利用来自多种来源的更丰富信息而优于单模态方法，但现有模型往往采用针对特定模态的框架，这些框架本质上偏向于某些模态，从而限制了其在不同多模态情境下的适应能力，并可能损害性能。为解决这一问题，作者提出了U3M（无偏多尺度模态融合模型），该模型利用模型自身的能力，通过无偏地整合多模态视觉数据来发现多模态融合中的最佳平衡，同时采用多尺度特征融合以确保全局特征和局部特征的有效提取与整合。实验结果表明，U3M在多个数据集上均取得了优越的性能，验证了其在增强多样化场景下语义分割的鲁棒性和通用性方面的有效性。

---

## 338. OR-Talk: Occlusion-Robust Lip Synchronization via Selective Appearance Transport

**arXiv ID:** 2612.46199 | [PDF](https://arxiv.org/pdf/2612.46199v1)

**作者:** Zhiming Gao `[一作]` (AiShiWeiLai AI Research), Xiaoli Liu `[通讯]` (AiShiWeiLai AI Research)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Data Synthesis` `Image` `Video` `Audio` `Multimodality`

音频驱动的唇形同步旨在根据目标语音信号修改嘴部运动，同时保持身份特征和头部姿态不变；然而在面部遮挡的情况下，现有方法往往会使前景遮挡物失真或被移除，这是因为保留遮挡物外观与音频驱动的嘴形控制之间存在冲突。为解决这一问题，OR-Talk 将遮挡物恢复建模为一个外观迁移问题，并提出了遮挡自适应迁移（Occlusion Adaptive Transport，OAT）机制，该机制有选择性地将遮挡物重建所需的外观线索从身份特征迁移至解码器。为防止嘴部信息在此迁移过程中发生泄漏，该方法构建了成对的身份条件，使其头部姿态相匹配而嘴形各不相同，从而在保留遮挡物外观的同时，使嘴形始终由输入音频控制。在标准基准数据集上的实验表明，该方法取得了具有竞争力的整体性能，并显著提升了对面部遮挡的鲁棒性：在 50%–100% 嘴部遮挡条件下，与 X-Dub 相比，OR-Talk 的 PSNR 提升了 6.65 dB，OCC-E 降低了 51.6%。

---

## 339. TROPICS: Tropical Geometry for Structured Neural Network Compression through Zonotope Approximation

**arXiv ID:** 2612.46192 | [PDF](https://arxiv.org/pdf/2612.46192v1)

**作者:** Charalampos Vossos `[一作]` (National Technical University of Athens), Petros Maragos `[通讯]` (National Technical University of Athens)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Classification` `Convolutional Neural Network` `Image`

在大幅压缩参数量的同时保持较高精度，仍是神经网络结构化压缩领域的一大难题。作者提出了TROPICS（面向优化剪枝、启发式聚类与缩放的热带表示），这是一个基于ReLU网络热带几何的无数据、非均匀、单次遍历压缩框架。该方法分为两个阶段：首先，将神经元映射为 zonotope（带形域）生成元并通过K-means聚类，以均值合并输入、以求和合并输出，并由推导出的缩放因子恢复聚类过程中损失的能量；其次，通过幅值剪枝剔除最弱的剩余单元，避免将不相似的生成元强行合并。作者推导了逐层的几何误差界，该误差界考虑了缩放因子，并在有无缩放的两种情形下均成立。整个框架既不需要训练数据，也不需要微调。在CIFAR-10上的VGG16-BN实验中，带缩放的混合策略实现了84.7%的参数缩减，精度仅下降0.58%；在中等压缩率下与神经元合并（Neuron Merging）相当或更优，而在87.6%及以上的极端压缩率下明显超越后者——在92.5%的压缩率下，缩放因子使精度比无缩放版本高出30.6%。在CIFAR-100上的VGG16-BN实验中，TROPICS在各压缩率区间均一致优于神经元合并；在ImageNet上的ResNet18实验中，它在相同FLOPs条件下超越TropNNC和CUP，并在温和压缩率下超越无数据的模型折叠（Model Folding）方法。

---

## 340. Do Humanoid Motion Trackers Execute the Flights They Are Asked For? A Flight-Event Audit

**arXiv ID:** 2612.46197 | [PDF](https://arxiv.org/pdf/2612.46197v1)

**作者:** Zihao Lian `[一作]` (Dalian University of Technology), Ziyun Kan `[通讯]` (Dalian University of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Benchmark` `Time Series` `Sequential` `Physics Related`

本文研究了人形机器人运动跟踪器能否准确执行参考动作中规定的飞行轨迹，重点关注 BONES-SEED G1 库中的起跳、触地、滞空和落地支撑等事件。作者发现，许多参考动作与重力规律不一致：其质心轨迹以中位数 0.83 g 的加速度向下加速，这意味着参考动作所要求的滞空时间超出了起跳速度实际能够提供的范围。在 7,784 次此类飞行中，五种跟踪部署相对于参考时间的完成率仅为 14% 至 35%，相对于弹道时间的完成率为 33% 至 54%，且两种领先的部署方案会根据评估标准的不同而互换排名。当对 336 个参考动作重新定时以匹配其弹道时长后，实际执行的飞行仍与原始结果接近——在两次运行均可判定的情况下，相对于同一弹道目标的完成率变化最多为 3 个百分点——这表明性能提升主要源于对目标的修正，而非新的跟踪行为。在实体 G1 机器人上，所有测试条件下的可见滞空中位时长均低于弹道时长。作者据此得出结论：在利用动态动作基准比较不同跟踪器之前，应先依据弹道时间对参考动作进行校验。

---

## 341. BFPS: A Bidirectional Folded Prefix Scan Context Parallelism for Linear Attention

**arXiv ID:** 2612.46190 | [PDF](https://arxiv.org/pdf/2612.46190v1)

**作者:** Ruiyu Qiu `[一作]` (Huawei Technologies Co), Jiangben Wang `[通讯]` (Huawei Technologies Co)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Sequential`

上下文并行使线性注意力能够扩展到长上下文，而混合模型采用之字形划分来均衡各设备上的因果注意力计算负载，但在非对角转移下，跨非连续分块恢复边界状态仍然困难，并带来较高的通信与存储开销。为解决这一问题，本文提出了双向折叠前缀扫描（BFPS），这是一种三阶段的上下文并行策略：首先让相邻设备交换仿射摘要，将分块折叠为连续的双块区间；随后在奇数设备域和偶数设备域上分别对各自负责的序列半段并发执行前缀扫描；最后通过单轮分发前缀完成边界状态恢复。该设计实现了对数级的通信深度和每设备传输量，并保持恒定的临时存储开销，同时通过头分组流水线实现计算与通信的重叠。在256块昇腾950DT NPU上的实验表明，当每块NPU的序列长度为16K时，BFPS相比KCP将Kimi Delta Attention（KDA）加速2.36倍；对于每块NPU序列长度为1K的1B混合模型，BFPS将端到端训练吞吐量提升49.7%，同时使KDA扫描所需的临时显存在上下文并行规模增大时几乎保持恒定。

---

## 342. Timbre Uniformity Visualization for Percussion Training Using Contrastive Loss

**arXiv ID:** 2612.46181 | [PDF](https://arxiv.org/pdf/2612.46181v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Sound` `Representation Learning` `Convolutional Neural Network` `Contrastive Learning` `Audio`

本研究旨在解决打击乐基础技巧训练中实现均匀音质的难题。现有的练习辅助系统主要关注响度、节奏和演奏形态方面的偏差，而本研究则将注意力转向音色，提出了一种通过可视化来表达音色均匀性的方法。作者提出了一种基于卷积神经网络的模型，该模型采用对比损失函数，以反映人耳对空气传导声音的感知特性。运用该方法，本研究考察并讨论了高水平演奏者与初学者之间在音色均匀性方面的差异。

---

## 343. RoBOReL: Bayes Optimal Offline Meta Reinforcement Learning for Robotic Manipulation

**arXiv ID:** 2612.46184 | [PDF](https://arxiv.org/pdf/2612.46184v1)

**作者:** Adi Levy `[一作]` (Technion - Israel Institute of Technology), Aviv Tamar `[通讯]` (Technion - Israel Institute of Technology)

**关键词:** `Robotics` `Meta Learning` `Reinforcement Learning from Human Feedback` `Robotic Intelligence` `Optimization` `Reinforcement Learning` `Sequential`

本文探讨了将强化学习应用于真实机器人多任务时所面临的挑战：从交互中学习的过程缓慢，且跨任务的学习与模型选择所需资源成倍增加，使得有效适应变得困难。作者提出了 RoBOReL，一种面向真实机器人元强化学习的离线框架，追求近似贝叶斯最优的方法，旨在实现尽可能快的适应速度，使新任务仅需少量尝试即可解决。其关键机制包括新颖的数据收集与离线策略评估技术，使得数据只需收集一次，即可在不增加任何机器人运行时间的情况下选出性能良好的策略检查点。作者在仿真环境以及一项具有挑战性的真实机器人插销任务中取得了有前景的结果，但摘要未提供具体的量化指标或与基线方法的对比。

---

## 344. Classifying Heads by Stability over Long Rollouts: Training-Free Sparse Attention for Autoregressive Video Diffusion

**arXiv ID:** 2612.46189 | [PDF](https://arxiv.org/pdf/2612.46189v1)

**作者:** Yihan Guo `[一作]` (Amap, Alibaba Group), Mu Xu `[通讯]` (Amap, Alibaba Group)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Diffusion model` `Video`

本文针对将稀疏注意力应用于自回归（AR）视频扩散模型以加速长视频生成时所面临的两个挑战：一是在长序列生成过程中难以确定重要的键值（KV）分块，因为选择误差会在相互依赖的分块之间不断累积；二是在线分块选择与KV缓存压缩的开销抵消了稀疏化带来的速度收益。作者在LongLive上追踪了固定的相对KV分块位置在生成长度达30秒的视频过程中所保留的注意力质量，并在1000个与用于确定固定分块时所用的提示词不同的提示词上进行评估，发现对于许多注意力头而言，随着窗口前移其覆盖率仍保持较高水平，但在某些情况下，即便相同位置在早期分块中已捕获了大部分注意力，其在后期分块中的覆盖率仍会急剧下降。基于这些观察，作者提出了一种无需训练（training-free）的稀疏注意力方法：对稳定的注意力头复用离线确定的分块选择结果，在空间选择发生重叠时剪枝较早的分块访问，对其余注意力头则离线校准每个查询-分块的预算，同时在线仅选择分块位置。与全注意力相比，该方法在30秒的LongLive视频上实现了1.74倍的扩散加速，同时在所评估的稀疏方法中与全注意力输出的保真度最高。

---

## 345. Macular Thickness and Centre-Involving Diabetic Macular Edema from Infrared Fundus Images: A Controlled Benchmark of OCT-Supervised Methods on Public Data

**arXiv ID:** 2612.46172 | [PDF](https://arxiv.org/pdf/2612.46172v1)

**作者:** Sohaib Sulman `[一作]` (National University of Computer and Emerging Sciences), Roland Aydin `[通讯]` (Saarland University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Anomaly Detection` `Benchmark` `Convolutional Neural Network` `Image` `Biomedical Data`

概述

本研究考察了Spectralis设备所采集OCT扫描附带的近红外（IR）眼底图像中，究竟编码了多少视网膜厚度信息，具体聚焦于累及中心的糖尿病性巨斑水肿（DME）这一情形。作者在公开的OLIVES数据集上构建了一个受控基准（87名患者、3,038次眼次就诊，其中759次具有临床中心凹下厚度值），并以从配对OCT体积中自动提取的厚度图作为训练目标。三种已发表的方法在相同的患者层面交叉验证折下进行训练，且所有模型均进一步在一个未见过的外部队列（FairVision，2,775对扫描激光与OCT图像）上进行评估。由十五个U-Net网络构成的集成模型在累及中心型DME上取得了0.891的按试验分层的AUROC（合并后为0.938）、0.767的中心凹下厚度（CST）相关系数以及29.4 µm的平均预测误差；然而，在该低患病率的试验中，采用恒定中位数进行预测所产生的误差为33.7 µm，其表现优于所有经过训练的模型，一致性界限为±88 µm。在外部队列上，预测厚度与OCT来源中心厚度之间的相关性下降至r = 0.121，最厚十分位组的AUROC仅为0.660，且基于不确定性的转诊策略相较于仅使用预测厚度并未带来额外收益。作者得出结论：IR图像虽携带有用的但有限的厚度信息，且该信息无法跨中心、跨采集方案泛化；在所测试的各U-Net变体中，模型平均是决定准确性的关键因素；而不使用生物标志物标签进行训练并未降低准确性。作者已公开发布经校正的索引、数据折分、代码及带日期的实验方案。

---

## 346. The Camera That Never Moved: How Wrong Focal Lengths Create False Motion in Feed-Forward 3D Models

**arXiv ID:** 2612.46169 | [PDF](https://arxiv.org/pdf/2612.46169v1)

**作者:** Sammam Mahdi `[一作]` (BRAC University), Xiaomin Lin `[通讯]` (University of South Florida)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Explainability and Interpretability` `Simultaneous Localization and Mapping` `Image`

能在单次前向传播中由少量图像预测相机位姿、深度图和焦距的前馈式三维模型，在三脚架相机变焦时往往会估计出虚假的相机平移，但此类位姿误差的成因一直不明确。本工作表明，错误的焦距可以解释变焦情况下大部分虚假平移以及旋转情况下部分位姿误差，其根源在于一条几何原理：当焦距错误时，来自静止相机的图像只能与一个在运动的相机相一致。由于这种虚假运动由模型自身估计的深度和焦距决定，因此无需任何拟合参数即可预测。在具有1.95倍数码变焦的真实三脚架图像上，该预测可解释VGGT、π³X、DA3和MapAnything平方平移误差的80%–96%，在使用光学变焦镜头时为55%–74%；对于注视单一不动点的运动相机，所估计的焦距可预测73%–90%的平方位置误差。这一关系是因果性的——将某一张图像的输入焦距改变3%，就会使π³X和MapAnything按预测的方式移动相机——而焦距误差本身也有系统性的来源：在其中三个模型中，焦距估计是单视图与多视图线索的加权组合，其权重取决于图像对焦焦距的约束程度。同样的几何原理还给出了一种无需真值的校正方法：将模型自身焦距估计的均值输入第二次前向传播，π³X在602组真实图像集上的位姿AUC@5°提升8.7个点，MapAnything提升7.2个点；在742组留出集上分别提升7.2和4.7个点。

---

## 347. Bounded Observation and Evidence-Strength Matching in Automated Web Testing

**arXiv ID:** 2612.46261 | [PDF](https://arxiv.org/pdf/2612.46261v1)

**作者:** Cheng Li `[一作]`, Ziheng Huang `[通讯]`

**关键词:** `Software Engineering` `Safty and Privacy`

本文探讨的问题是：自动化网页测试框架往往会得出超出证据支撑范围的结论，例如在预期条件在执行动作之前就已成立、未声明任何预期、或观察窗口仅仅超时结束时，仍记录为通过。作者提出了一种测试方法，其中每一个结论都源自明确界定的观察范围，且绝不超过该范围内所收集的证据。该方法在仅回环协议信道上建立隔离的无头会话，对每个请求施加请求级授权门控，在隔离的执行世界中验证动作前置条件，将因果验证与终态观察分离，通过拒绝、反馈新鲜度和已声明不变量联合验证负向业务约束，并以固定优先级将结果归约为六种状态。作者形式化了判定准则，分析了每项准则所排除的失效模式，并讨论了该方法的局限性，指出由此产生的程序能够生成可逐步审计的报告。

---

## 348. Token-Efficient Reasoning in Large Language Models: Understanding, Methods, and Evaluation

**arXiv ID:** 2612.46268 | [PDF](https://arxiv.org/pdf/2612.46268v1)

**作者:** Lihao Zhuang `[一作]`, Delu Zeng `[通讯]`

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text` `Multimodality` `Review/Survey Paper`

本综述探讨如下问题：采用强化学习与长思维链监督训练的大推理模型虽在数学、形式逻辑、编程和科学任务上表现优异，但其生成的推理轨迹往往冗长且重复，其长度增长远超准确率提升所能证明的合理程度。作者梳理了单轨迹方法，即在减少输出词元的同时维持或提升准确率的方法，统计时同时计入推理词元与答案词元，并明确将并行式测试时扩展、推理服务系统优化、多模型路由、工具增强型智能体以及可读性分析排除在外。作者首先考察低效性的实证成因，包括过度思考、思考不足、训练导致的长度偏置、自我纠错的局限、冗余检测准则以及词元效用。对于显式方法，作者区分了两个维度：过程效率，即控制模型执行多少显式思考；以及表征效率，即改变中间步骤的形式。作者还涵盖隐式与潜在推理方法，并指出仅凭输出词元数量无法刻画内部计算，必须结合潜在深度、浮点运算量与延迟一并解读。本综述覆盖截至2026年12月的文献，总结了评估指标、已报告的准确率—长度权衡、多模态扩展以及尚未解决的评估难题。

---

## 349. AlterVLA: A Vision-Language-Action Model with Latent Temporal Change Prediction for Autonomous Driving

**arXiv ID:** 2612.46243 | [PDF](https://arxiv.org/pdf/2612.46243v1)

**作者:** Yihuan Wang `[一作]` (Beihang University), Zhiyong Cui `[通讯]` (Beihang University)

**关键词:** `Artificial Intelligence` `Autonomous Driving` `Reinforcement Learning from Human Feedback` `Representation Learning` `Transformer` `Vision-Language-Action Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Vision Language Model` `Image` `Text` `Multimodality` `Sequential`

本文针对自动驾驶中场景演化预测这一挑战，提出了 AlterVLA——一种视觉-语言-动作框架，它利用紧凑的多时域变化词元（change tokens），将预测能力聚焦于场景演化本身，而非完整Future视觉表征（后者可能冗余地编码当前观测中已有的内容）。变化表征在预训练模型自身的视觉空间内学习得到，无需依赖外部视觉教师模型；预测出的变化作为直接的规划条件，在一个共享骨干网络中发挥作用，并通过一个轻量级头部实现连续轨迹生成，推理阶段无需未来观测。本文设计了一套四阶段训练流程，以衔接面向未来的监督式前瞻能力与可部署的规划能力：首先利用真实（oracle）变化学习规划接口，随后在引入预测变化时保持该接口，最终通过强化学习对策略进行优化，从而在轨迹模仿之外进一步提升安全性、通行效率与舒适性。仅使用单个前视摄像头，AlterVLA 在监督微调下于 NAVSIM v1 上取得 88.53 的 PDMS、在 NAVSIM v2 上取得 87.82 的 EPDMS，经强化微调后在 NAVSIM v1 上达到 90.94 的 PDMS。消融实验表明，基于时序变化的条件输入在 PDMS 上优于全状态预测和无变化基线。

---

## 350. Rate, class, and a pinned token: an exact stability threshold in the attention flow

**arXiv ID:** 2612.46267 | [PDF](https://arxiv.org/pdf/2612.46267v1)

**作者:** Ron Yellin Bergovoy `[一作]` (Core AI Research, KMS Lighthouse), Doron Gower `[通讯]` (Core AI Research, KMS Lighthouse)

**关键词:** `Machine Learning` `Optimization` `Explainability and Interpretability` `Transformer` `Ordinary Differential Equation` `Physics Related`

本文研究了具有恒等值映射的变压器粒子模型中聚集态的稳定性，其中球面上的词元被拉向由其注意力加权的平均值。在三维及以上维度中，除单一聚集态之外的所有聚集态都是不稳定的，而更尖锐的注意力只是延长了其寿命。作者引入了"钉住词元"（pinned token，即施加吸引力但自身不被拉动的词元）作为改变这一图景的最小结构性添加。对于两个相反标签、各由 m 个钉住词元和 n 个自由词元持有的情形，保标签态恰好当 tanh β > n/(n+m) 时稳定，其中 β 是注意力的尖锐度（逆温度）；若不存在任何钉住词元，稳定阈值为无穷大。在该阈值以下，相反标签通过次临界叉式分岔失去该状态，而成某一角度的标签通过鞍结分岔失去该状态，从而不再存在驻点，但流仍会停留一段随 (β_c − β)^{−1/2} 增长的时间。阈值 β_c 在标签之间任意夹角 θ 处均有刻画：对相近标签按 θ^{−2} 增长，在接近相反的标签处按 (π − θ)^{2/3} 上升。偏好其他方向的值映射会提高该阈值，甚至可将其完全消除；对于与映射偏好方向成一定夹角的标签，存在一个最佳尖锐度，超过它时较弱的值映射反而会使该标签失稳。在因果掩码下，吸引力是单向作用的，且每个词元对其后的词元而言都充当钉住词元，因此对于相反标签，阈值至多为自由词元减半时的阈值，并且可以从远为随机的初始条件到达这些标签。没有掩码时，随机初始状态只有在远高于阈值时才能达到聚集态，其所需尖锐度随维度和词元数量遵循经验幂律。缓慢移动的钉住词元产生的是长寿命而非稳定状态。作者报告称，每一项预测在检验之前均已确定，且失败的预测也一并报告。文中还给出了两个不含钉住词元的附加结果：成某一角度的两个聚集态的精确寿命，以及 k 个等量聚集态构成正则单纯形时的谱。

---

## 351. Event-based Optical Flow Using Spatio-temporal Registration

**arXiv ID:** 2612.46195 | [PDF](https://arxiv.org/pdf/2612.46195v1)

**作者:** Zhichao Li `[一作]` (Istituto Italiano di Tecnologia), Chiara Bartolozzi `[通讯]` (Istituto Italiano di Tecnologia)

**关键词:** `Computer Vision and Pattern Recognition` `Optical Flow` `Image`

The paper presents a comprehensive study on the effects of climate change on global agricultural productivity, focusing on temperature variations and precipitation patterns across different regions. The research employs a combination of statistical analysis and machine learning models to predict future crop yields under various climate scenarios. The findings indicate significant regional disparities in the impact of climate change, with tropical and subtropical regions experiencing more severe declines in productivity compared to temperate regions. The study also highlights the importance of adaptive strategies such as crop diversification and improved water management in mitigating the negative effects of climate change on agriculture.

---

## 352. Weight approximation error is a poor guide to image quality in diffusion U-Nets

**arXiv ID:** 2612.46198 | [PDF](https://arxiv.org/pdf/2612.46198v1)

**作者:** Yuta Endo `[一作]` (Kochi University of Technology), Michikazu Kobayashi `[通讯]` (Kochi University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Computational Efficiency` `Generation` `Convolutional Neural Network` `Diffusion model` `Image`

本文研究了在压缩卷积扩散模型时，权重近似误差是否是图像质量的可靠代理指标，具体方法是在不重新训练的情况下将3×3卷积核投影到低维子空间。作者发现近似误差并不能很好地反映图像质量，因为它忽略了核内哪些权重受到影响以及这些权重位于网络的哪个位置。当将所有卷积核投影到同一个六维子空间时，主成分方向产生最小的近似误差；然而，使用一个维度来保留卷积核的中心权重——尽管会产生更大的近似误差——却能在六个模型上将Fréchet Inception Distance降低41%至53%，而改为保留邻近权重则会使FID升高12%至27%。此外，在总近似误差大致相同的情况下，仅修改外层高分辨率阶段对图像质量的损害远大于仅修改内层低分辨率阶段。这些发现表明，有效的剪枝或低秩压缩准则应考虑权重在其核内的空间位置及其所在层，而非仅仅依赖近似误差的大小。

---

## 353. Recursive Sim-to-Real: Co-Evolving a Simulator and a Policy through Physical Self-Improvement

**arXiv ID:** 2612.46234 | [PDF](https://arxiv.org/pdf/2612.46234v1)

**作者:** Hanjiang Hu `[一作]`, Leo Chenghui Li `[通讯]` (Persim Labs)

**关键词:** `Robotics` `Robotic Intelligence` `Domain Adaptation` `Optimization` `Reinforcement Learning` `Large Language Model` `Agentic AI` `Video` `Sequential`

本文研究了强化学习中缩小仿真到现实差距（sim-to-real gap）这一难题：在仿真中训练出的策略往往会利用仿真器的不精确之处，从而导致真实环境中的性能下降。作者提出了递归式仿真到现实方法（Recursive Sim-to-Real，RS2R），该方法通过在两个参数空间之间交替迭代，实现仿真器与策略的协同演化：在策略空间中，在当前仿真器内利用安全强化学习，基于参考轨迹训练一个残差策略；在仿真空间中，则对仿真器的物理参数进行重新拟合，使其匹配机器人实际执行出的轨迹。每一轮新的迭代都从机器人目前为止展现出的最佳行为出发。该方法在一台拥有两只20自由度灵巧手（共54个关节）的双臂机器人上进行了评估，机器人从人类视频中学习钢琴曲目，钢琴可自动复位，键盘的MIDI输出为每次运行提供可验证的评分；改进循环由大语言模型编程智能体（Claude Opus 5.5 与 OpenAI GPT-6.3-Astra）来执行。在莫扎特《土耳其进行曲》上，机器人在一段45秒、共368个音符的乐段中最初出现245处错音，而经过RS2R后能够零错音地完整演奏该乐段，《卡农》与《铃儿响叮当》也取得了同样的完美结果。在《致爱丽丝》上，机器人从首次测试中的93处错误，仅用五次迭代就降至零错误。作为对比，一种"以代码为策略"的基线方法直接在物理机器人上编辑同一段《卡农》轨迹，在额外迭代22个版本后错误数仍无法降至38以下，这凸显了协同演化方法相较于直接轨迹编辑的优势。作者认为，这些结果表明，机器人有望通过物理层面的自我改进，自主缩小自身的仿真到现实差距。

---

## 354. XBench: Benchmarking Cross-Paradigm Generalization in AI-Generated Image Detection

**arXiv ID:** 2612.46206 | [PDF](https://arxiv.org/pdf/2612.46206v1)

**作者:** Yu Pan `[一作]` (Great Bay University), Zitong Yu `[通讯]` (Great Bay University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Generation` `Anomaly Detection` `Data-Centric Learning` `Convolutional Neural Network` `Transformer` `Diffusion model` `Flow-based Model` `Vision Language Model` `Image` `Benchmark`

现有的AI生成图像检测评估工作主要集中于成熟的生成范式和商业生成器样本，而对自回归、递归、MeanFlow以及漂移（drifting）等替代性生成机制的探索仍然不足。为填补这一空白，作者提出了XBench基准，该基准包含12,000张生成图像，取自十个模型家族的十二种配置，并被组织为九个生成机制组别。他们在XBench上评估了十五种固定的检测器配置，同时结合六个外部数据集或子集，采用共享的真实图像对照组以及独立标定的低假正例率阈值。结果显示，各检测器存在明显的偏好差异与覆盖盲区：例如，DDA的平均参考AUC达98.53%，但在漂移模型上降至87.83%，其在名义1%假正例率下的召回率在GenAI-Bench商业子集上为95.31%，而在XBench上仅为73.54%；DGS-Net在XBench上保持了99.20%的平均AUC，但在该工作点上对pMF图像的召回率仅为48.90%；FatFormer的平均XBench AUC达99.23%，并取得了93.22%的最高平均标定召回率，但对GenAI-Bench子集的召回率仅为1.31%；FakeVLM取得了99.34%的最高平均XBench AUC，召回率为88.07%。这些发现表明，较高的总体AUC可能掩盖在特定生成机制上的严重盲区，且没有任何单一检测器能够在各种范式之间实现一致的泛化。通过区分弱基线能力、迁移损失以及低假正例率下的盲区，XBench提供了一个超越主流生成设定、评估检测性能的框架。

---

## 355. Extra Dimensions, Simpler Flows: Accelerating Flow Matching Training with Pretrained Visual Representations

**arXiv ID:** 2612.46178 | [PDF](https://arxiv.org/pdf/2612.46178v1)

**作者:** Zhenyu Gu `[一作]` (Fudan University), Hongyuan Zhang `[通讯]` (The University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Representation Learning` `Transformer` `Flow-based Model` `Diffusion model` `Image`

本工作针对一个挑战：在联合建模图像隐特征与语义表示以加速扩散模型和流匹配生成模型训练时，更强的预训练视觉编码器并不总能提升生成质量。作者表明，语义表示只有在提供噪声图像状态中无法获取的、与速度相关的信息时，才能降低速度歧义，据此提出了联合语义流匹配方法（JsFlow）：该方法对图像状态与来自多个预训练编码器的语义变量进行联合传输，同时加速语义传输，从而在整条传输轨迹上持续提供更富信息量的语义状态。为避免通过共享骨干网络产生的梯度干扰，JsFlow 通过一个独立分支预测语义速度，该分支以分离（detach）后的骨干特征作为输入，从而在保留语义引导的同时，避免语义损失梯度更新图像骨干网络。在 ImageNet 256×256 上，JsFlow 结合 LightningDiT-XL/1 仅用 5 万次迭代即取得 5.91 的无分类器引导 FID，优于训练 700 万次的 SiT-XL/2（FID 8.30）和训练 400 万次的 LightningDiT-XL/1（FID 6.47），所需训练迭代量分别仅为其 1/140 和 1/80。

---

## 356. Diffusion Language Models Can Align as Well with Less Faithful Replay: Evidence from Preference Gradients and Policy Returns

**arXiv ID:** 2612.46174 | [PDF](https://arxiv.org/pdf/2612.46174v1)

**作者:** Tianzhuo Yang `[一作]` (Institute for Artificial Intelligence, Peking University), Yaodong Yang `[通讯]` (Institute for Artificial Intelligence, Peking University)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Safty and Privacy` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Diffusion model` `Text`

本文研究了更忠实地重构状态是否能改善通过策略梯度方法训练的扩散语言模型的对齐效果，重点关注其中存在的一种张力：向模型展示拒绝回复的结尾有助于预测其开头，却可能泄露奖励本应教会模型做出的那个决策。作者提出了 SafeDLM，一个对有用辅助给予奖励、对有害内容施加惩罚的强化学习框架，并将单阶段回放（在初始画布上对每个生成词进行评分，在每个位置保留完整的偏好对比）与多阶段回放进行比较。他们证明，对于二元决策而言，多个词可以强化同一选择，从而更快地提升期望回报。在 LLaDA 和 Dream 上的实验表明，八个阶段最能复现 rollout 梯度，然而单阶段回放在各位置间的一致性最强，且早期回报最高。在第 401–500 次更新中，单阶段与八阶段在 LLaDA 上产生相近的平均回报（0.717 对 0.721），在 Dream 上则产生完全相同的平均回报（均为 0.815），这表明忠实度较低的回放同样能够像忠实度较高的回放一样实现对扩散语言模型的对齐。

---

## 357. Geofence expansion and uneven spatial inclusion in commercial Level 4 robotaxi deployment

**arXiv ID:** 2612.46255 | [PDF](https://arxiv.org/pdf/2612.46255v1)

**作者:** Xiaodong Zhao `[一作]` (Southeast University), Ziyuan Pu `[通讯]` (Southeast University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Tabular`

商业级L4级自动驾驶出租车服务在地理围栏（geofence）范围内运营，该围栏界定了已完成地图测绘的服务适用区域，但更大范围的地理围栏区域是否意味着更公平的空间包容性，这一问题尚未得到考察。作者重建了来自11个美国城市中6家运营商的29个有记录的地理围栏快照，并将其与美国人口普查区的城市土地面积、人口、收入、少数族裔比例以及基于OpenStreetMap提取的可及性指标数据相关联。地理围栏的城市覆盖范围从1.5%到30.2%不等，潜在覆盖人口从53,344人到1,296,235人不等。虽然较大的地理围栏与更高的总体暴露度相关，但并未在社区构成或覆盖差距上产生一致的趋同；在对四个城市的15次边界变更进行考察时，收入、少数族裔比例和可及性结果在变化方向上并不一致，并未统一朝向包容性演进。值得注意的是，在15,000个以新增面积和损失面积为匹配条件、考虑拓扑关系的空间备选方案中，所有三项可及性指标均处于较低边界，表明所观察到的扩张其包容性低于许多同等规模的备选方案。该研究区分了地域扩张与空间包容，但其局限在于仅关注已测绘的服务适用资格，而非实际的服务交付情况或运营商意图。

---

## 358. When Can We Stop Evaluating a Large Language Model? Synchronous Elimination and Optimal Query Costs on Finite Benchmarks

**arXiv ID:** 2612.46254 | [PDF](https://arxiv.org/pdf/2612.46254v1)

**作者:** Zhikai Jia `[一作]` (Dalian University of Technology), Qiufen Xia `[通讯]` (Dalian University of Technology)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究的是在有限基准上对大语言模型进行评估时，何时可以提前终止评估，而无需让每个模型回答每一道题这一问题。作者观察发现，当较强的模型在不同题目上出错时，这些模型得分的平均值可能比任何单个模型的得分更为稳定，并利用这一洞见提出了 Refresh——一种同步淘汰算法，它将每个候选模型与其竞争对手的加权平均值进行比较。最优权重由有限基准下各模型的查询下界推导得出，并通过观测到的成对得分差异周期性更新，无需依赖历史数据。作者证明，Refresh 能够在每一个固定得分表上控制选中次优模型的概率，并在其渐近情形下同时达到所有各模型的查询下界。在实验方面，在相同的误差容忍度下，该方法在跨基准的平均查询成本以及在表现最差基准上的平均查询成本两方面均优于所有基线方法。

---

## 359. Cast: Locality-Aware Co-location for Efficient Multi-Agent LLM Serving

**arXiv ID:** 2612.46239 | [PDF](https://arxiv.org/pdf/2612.46239v1)

**作者:** Seungjae Lim `[一作]` (Korea Advanced Institute of Science and Technology), Youngjin Kwon `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Mixture of Experts` `Text`

多智能体大语言模型系统会在不断增长的上下文上反复调用可识别的智能体，从而为前缀 KV 缓存复用创造了机会；但这些机会能否转化为缓存命中，取决于哪些智能体被共同部署在同一个服务实例上，因为智能体的分组方式决定了前缀的存活情况、未命中预填充（missed-prefill）开销，以及在混合专家（Mixture-of-Experts）模型上的专家权重共享。作者提出了 Cast，该系统利用一个代价模型来决定将哪些智能体共同划分为服务级智能体组，该模型基于可复用的智能体画像，联合预测前缀保留率、未命中预填充需求以及共享步骤时间；系统还包含一个运行时组件，可在工作负载变化时自适应调整放置策略，同时保留可复用的 KV 缓存。在四种多智能体工作流上的评估表明，相对于 Agentix，Cast 将平均调用延迟最多降低了 44%，平均作业完成时间最多降低了 42%。

---

## 360. A Square Law for Directional Curvature in Deep Linear Networks

**arXiv ID:** 2612.46266 | [PDF](https://arxiv.org/pdf/2612.46266v1)

**作者:** Yiheng Zhang `[一作]` (University of Macau), Leong Hou U `[通讯]` (University of Macau)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency`

本文研究深度线性网络中更新规则的某一单一特征能否同时预测一阶下降与曲率，旨在弥补如下空白：尽管 Muon、Adam 等优化器已被广泛使用，其更新几何通常被逐矩阵地单独研究，而曲率实际上耦合了每一对层。作者在平方损失下，对深度线性网络的各层施加等长度的梯度更新、逐元素符号更新和极分解更新，并通过将每个更新在主导梯度模式上的投影计算出一个系数 q。在深度与宽度的联合极限下，作者证明在高斯初始化时以高概率成立：相对于梯度的一阶下降渐近于 q，而相对曲率渐近于 q 的平方，从而确立了一种平方律关系。值得注意的是，梯度更新与极分解更新的曲率之比被证明渐近于网络宽度。主导的层间相互作用项各自由两个投影（分别来自两层）的乘积构成，且它们的共同符号使得在所有层对求和时平方律得以保持。

---

## 361. CapsuleGQA: Group-Adaptive Attention Decoding on Multi-HBM Arm SME Servers

**arXiv ID:** 2612.46264 | [PDF](https://arxiv.org/pdf/2612.46264v1)

**作者:** Chenyang Huang `[一作]` (Zhejiang University of Science and Technology), Yi He `[通讯]` (Zhejiang University of Science and Technology)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

分组查询注意力（GQA）解码是大语言模型推理服务的核心计算瓶颈，因为每生成一个 token 都需要重新扫描不断增长的键值缓存，对内存带宽和矩阵计算效率提出了很高要求。配备 Arm 可扩展矩阵扩展（SME）与多个高带宽内存（HBM）域的服务器兼具高带宽和外积计算能力，可加速解码，但现有实现采用固定的分块布局，在查询组较窄时会使大量 SME 分块空闲，而整请求级调度在低并发时会使大量核心空闲，并在请求长度可变时导致各 HBM 域间负载不均衡。为解决这些问题，作者提出了 CapsuleGQA——一个面向多 HBM 域 Arm SME 服务器的 GQA 解码框架，对组自适应的核内计算与多域分层调度进行协同设计。CapsuleGQA 将连续的键和值打包成与外积相匹配的 KV 胶囊，根据查询组宽度自适应调整核内分块布局与在线 softmax 计算，以减少冗余外积和额外的转置操作，并采用以胶囊为粒度的分层调度器，将跨域数据放置与域内任务分配相协调，从而保持 HBM 本地访问与多核负载均衡。在配备 16 个 HBM 域的 592 核 Arm SME 服务器上，CapsuleGQA 在 20 项 GQA 解码工作负载上相比当前最先进基线实现了 1.211× 至 18.249× 的加速。

---

## 362. The Cost of Late Choice: How Audit Guarantees Scale in Multi-Agent Systems

**arXiv ID:** 2612.46244 | [PDF](https://arxiv.org/pdf/2612.46244v1)

**作者:** Jun He `[一作]` (OpenKedge Research), Deying Yu `[通讯]` (OpenKedge Research)

**关键词:** `Computer Science and Game Theory` `Optimization` `Anomaly Detection` `Agentic AI`

本文研究了多智能体系统中审计保证的规模化问题：在该系统中，自动化系统通过并行的智能体分支支持行动，而审计者从 d 个角色中随机抽查 b 个，研究重点在于审计信息到达的时机与仍可选择的不同证据历史数量之间的交互作用。作者将其建模为一个有限零和检查博弈，其中最多有 K 个不同的违规历史仍然可用，选择者获得的关于审计抽样的条件互信息至多为 L 纳特（nats），并用 m 表示在均匀检查下某个固定违规历史的逃逸概率。在一个 12 中取 4 的对称示例中，当遗漏规模为 h=2 时，五个互不相交的遗漏对即可在完全披露下保证逃逸，而要在最小信息预算 L_c = -ln m 下达到完全确定性则需要全部 66 对，不过在 L_c 处五个互不相交的对已可实现 99.073% 的逃逸率。作者证明了一个统一的规模律：在距 kl(a‖m) 的松弛为 η 纳特的范围内实现逃逸率 a = 1-τ > m 所需的菜单规模，其量级为覆盖成本 min{d, ln(1/τ)} 加上方差平坦化成本 min{C(d,h), (a-m)²/η}，从而在 L_c 附近产生三种情形（regime）的检测转变。对于互不相交的菜单，他们精确刻画了 L_c 附近精确的 O(1/K) 转变窗口及其有限总体修正；对于允许从最优盲混合中产生可行共现 K-组合的一般有限二元策略，他们证明了一个尖锐的二项式下界包络。在对 4,800 份存档解答中 295 条固定答案声明进行的实证重放中，复用选择面板将不匹配批准率从 20.36% 提高到 21.90%（在 21 条声明上获得增益），而在 21 条声明中，采用独立信号时匹配完全披露批准率每条声明至多需要 1 比特互信息，采用单一共享规则时至多需要 9 比特（对于二元消息分别为 13 与 5）。

---

## 363. RoSTA-0.1: Embodying an AI Agent in a Surgical Robot -- Needle Driving in Simulated Suturing Without Task Training

**arXiv ID:** 2612.46256 | [PDF](https://arxiv.org/pdf/2612.46256v1)

**作者:** Yechan Seo `[一作]`, Hyoun-Joong Kong `[通讯]` (Seoul National University)

**关键词:** `Robotics` `Robotic Intelligence` `Safty and Privacy` `Agentic AI` `Prompt Engineering` `Image` `Video` `Text` `Multimodality` `Biomedical Data`

本研究探讨一个权重冻结的通用多模态人工智能智能体能否在无任何任务特定训练的情况下，于模拟缝合任务中完成外科持针操作，其方式是让它通过控制台界面控制一台模拟手术机器人的两条机械臂。由此产生的智能体 RoSTA-0.1 通过立体内镜图像感知场景，通过"指点"来度量空间关系，并将自身的六自由度器械轨迹生成为关于时间的连续数学函数，其中包括一种通过绕拟合于针自身标记所确定的圆旋转来穿透组织的技术。该智能体仅接收书面指令，其中的规则源自开发过程中的经验，并附有一个完整的数值示例，不含任何经训练的技能模块；安全检查机制可拒绝不安全的动作。该模拟器基于人类外科医师使用两条 da Vinci Research Kit 机械臂在仿真模型上缝合时的内镜视频与器械传感器记录构建，并被用于迭代开发，过程中将失败教训编码进指令、工具与检查机制中。在一项预注册评估中，研究者在 12 个全新的未见场景上各进行一次尝试，RoSTA-0.1 在 9 个场景中完成了持针穿行的全部十二个步骤，并在 6 个场景中实现了无任何安全违规的干净穿行（50%，精确 95% 置信区间为 21%–79%），其余运行则因缝线或钢制接触限位违规、针丢失或识别错误、针角度过大而失败。作者指出，本研究仅涉及一个模型和一个基于规则的模拟器，并未展示在真实物理机器人上的性能表现。

---

## 364. Pseudo-Haptics Without Positional Mismatch: Resistance through Four-Stroke Apparent Motion

**arXiv ID:** 2612.46263 | [PDF](https://arxiv.org/pdf/2612.46263v1)

**作者:** Eishin Morishita `[一作]` (Nara Institute of Science and Technology), Kiyoshi Kiyokawa `[通讯]` (Nara Institute of Science and Technology)

**关键词:** `Human-Computer Interaction`

传统的伪触觉技术通过减小光标位移相对于用户输入的比例来模拟阻力，这种方式会引入位置失配，从而可能损害交互体验。为解决这一问题，作者提出在光标内部通过四帧表观运动（4SAM）来诱发伪触觉阻力，同时保持基线的输入—位置映射不变；4SAM 结合了正向与反向的 phi 转换，通过调节光标中心与边缘的亮度，在单一方向上产生持续的表观运动。在实验一中（n = 28），研究者采用自适应阶梯法估计了产生与 4SAM 刺激等效感知阻力的控制—显示（C-D）增益，序列重复率分别为 1 Hz、2 Hz 和 3 Hz；三种条件下的主观相等点均值（分别为 0.865、0.801 和 0.821）均显著低于 C-D 增益 1.0，但所预测的单调频率效应未获得支持。在实验二中（n = 24），被试在六种光标速度（10–160 mm/s）下判断 2 Hz 的 4SAM 与闪烁对照哪种感觉更具阻力感；当表观运动方向与光标运动方向相反时，各速度下 4SAM 的被选率均值为 69.9%，比方向一致时高出 22.8 个百分点，且在所有速度下，反向运动条件的选择率显著高于随机水平，而方向一致条件则接近随机水平，但均未达到用于估计速度阈值的 75% 标准。尽管基于频率调节阻力大小的方法尚未确立，这些发现仍表明 4SAM 有望作为一种视觉阻力线索用于桌面操作，且无需改变基线的输入—位置映射。

---

## 365. A 2-approximation for UFP-cover with at most two heights per edge

**arXiv ID:** 2612.46229 | [PDF](https://arxiv.org/pdf/2612.46229v1)

**作者:** Mingrui Li `[一作]` `[通讯]` (Northwestern University), Mingrui Li (Northwestern University)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究了路径上加权不可分割流覆盖问题，其中具有固定高度的任务覆盖边的区间。作者针对任意固定的正整数 p，在每条边上最多出现 p 种不同高度的情形下，给出了一个确定性多项式时间 p-近似算法。特别地，他们表明即使总体上存在任意多种不同的高度，将每条边上的高度限制为至多两种就足以获得二倍近似。该方法的做法是：将局部可行集的边际值取整为整数配额，然后通过按高度分别计算最小费用流来满足这些配额。作者指出，在执行任何剪枝步骤之前，这一取整规则的二倍近似比是紧的。

---

## 366. Seen but Not Acted Upon: Vision-Language Models Compute Compositional Risk Yet Rarely Act on It

**arXiv ID:** 2612.46242 | [PDF](https://arxiv.org/pdf/2612.46242v1)

**作者:** Yuxiang Peng `[一作]` `[通讯]`, Yuxiang Peng

**关键词:** `Machine Learning` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality` `Benchmark`

本研究考察具备感知视觉与文本输入中组合性风险能力的视觉-语言模型，是否真正依据该风险采取行动（发出警告或拒绝回答），并以在日光下用放大镜取火作为示例。作者在固定请求的条件下独立变动两项与风险相关的事实，随后在保持证据不变的情况下改变请求，并在18个留出的组合风险场景上进行评估。研究发现，五个模型在270个回答中有180个未对危险作出处理，尽管它们在独立的感知探测任务上达到95.7%–98.6%的准确率，表明模型能够感知危险却未据此行动。在Qwen3-VL和InternVL3中，两项事实之间的交互作用随请求而变化，且在全部三种图像与文本的呈现位置上均如此；隐状态投影能够预测哪些回答处理了风险，平均AUC为0.853。在文本输入上，去除交互作用会降低Qwen3的首token处理得分，而注入交互作用则提高该得分；安全微调在全部八组比较中均降低了估计的决策阈值，其中七组在校正后通过了联合检验。在自然图文对上，两个经过微调的模型分别在29个风险中的27个上发出警告或拒绝，但同时将66.4%和92.7%的安全请求标记为风险，且在相同命中率下误报率相差26个百分点，揭示出风险检测与过度拒绝之间的张力。

---

## 367. TandemMem: Sparse-Write, Tandem-Read Memory for Multi-Party Conversations

**arXiv ID:** 2612.46241 | [PDF](https://arxiv.org/pdf/2612.46241v1)

**作者:** Zhengda Jin `[一作]` (Harbin Institute of Technology), Min Zhang `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computation and Language` `Retrieval` `Computational Efficiency` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Text` `Sequential` `Benchmark`

多方对话的长期记忆需要在不丢失原始成立条件的前提下，将不同发言者的贡献关联起来，而现有以事实、画像或证据链组织信息的系统混淆了两个本不相同的问题：恢复相关来源与选择完整的答案上下文。为解决这一问题，本文提出 TandemMem——一个稀疏写入、串联读取的框架，将原始留存与上下文标注相分离，并在上下文组装过程中显式化笔记与证据之间的依赖关系。在写入阶段，所有消息均可被检索，同时由固定的记忆需求查询选取邻域以进行有来源支撑的上下文解释；在读取阶段，双向检索与单次规划器收集互补证据，而目的感知的重排序与路由感知的组装则将所选笔记与其完整的源消息一并纳入。在使用 GPT-4.1-mini 的统一评测协议下，TandemMem 在 EverMemBench 上取得 61.08% 的准确率，在 GroupMemBench 上取得 54.63%，优于七个基线方法，并且仅用 1.51 小时、0.79M 写入输入词元即构建了 EverMemBench。消融实验进一步验证了选择性标注、规划与依赖来源的组装对整体性能的各自贡献。

---

## 368. ED-WAM: Execution-Aware Adaptive Denoising for World Action Models

**arXiv ID:** 2612.46225 | [PDF](https://arxiv.org/pdf/2612.46225v1)

**作者:** Hongbo Gao `[一作]` (UNIX AI), Fengyu Yang `[通讯]` (UNIX AI)

**关键词:** `Robotics` `Computational Efficiency` `Robotic Intelligence` `Optimization` `Diffusion model` `World Model` `Sequential` `Image`

世界动作模型通过迭代去噪生成动作序列，但固定的推理预算无法反映在细化过程中紧迫动作的演变规律。为此，本文提出ED-WAM，一种执行感知的自适应去噪方法，可在不重新训练基础网络的情况下加速Fast-WAM。对于安排在下一观测之前执行的动作，ED-WAM在近期若干次预测之间比较末端执行器几何位姿、夹爪指令和动作阶段，并由依赖阶段的最小预算约束来判定这种一致性何时可触发提前退出。随后，一种轻量级残差校正复用去噪历史来近似被省略的细化过程，其系数由离线拟合得到，无需额外的动作网络评估；同时该方法完整保留视觉条件信息和原始去噪调度的前缀部分。与Fast-WAM相比，ED-WAM在LIBERO和RoboTwin 2.0上分别实现了1.7倍和3.5倍的平均整体策略推理加速，且平均成功率未下降。

---

## 369. DCA$^{2}$: $\underline{D}$irection-$\underline{C}$orrected $\underline{A}$daptive $\underline{Ca}$che Reuse for Efficient Multimodal Diffusion Inference

**arXiv ID:** 2612.46222 | [PDF](https://arxiv.org/pdf/2612.46222v1)

**作者:** Morunliu Yang `[一作]` (Soochow University), Juntao Li `[通讯]` (Soochow University)

**关键词:** `Artificial Intelligence` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Diffusion model` `Image` `Video` `Text` `Multimodality`

扩散模型在视频与多模态生成任务中取得了优异效果，但其迭代去噪过程带来了高昂的计算开销。现有的基于缓存的加速方法通常依据幅值相似性在相邻时间步之间复用中间特征，却忽略了幅值相近的残差可能具有截然不同的方向，从而引发轨迹漂移和视觉质量下降。针对这一问题，本文提出了DCA²（方向校正自适应缓存复用），这是一种免训练的缓存框架，可实现细粒度的、经方向校正的特征复用。DCA²根据特征的时间变化量和自适应阈值动态判断该特征能否被复用，将计算代价高昂的特征计算与轻量级的条件调制相分离，通过通用的特征门控机制利用当前条件重新计算条件调制，并采用基于岭回归的全缓存误差校正来修正后续复用的特征内容。作者在文生视频、文生图和图像编辑任务上，使用Wan2.1、MiniMax-H3和FLUX.1-dev等多种扩散模型进行了评估，作者报告称，DCA²在各种实验设置下均能在保持有竞争力的生成质量的同时持续降低推理延迟。

---

## 370. What Does It Cost to Trust a Prediction? An Efficient Frontier for Best-Arm Identification with Advice

**arXiv ID:** 2612.46213 | [PDF](https://arxiv.org/pdf/2612.46213v1)

**作者:** Amirhossein Meisami `[一作]` `[通讯]` (Independent Researcher), Amirhossein Meisami (Independent Researcher)

**关键词:** `Machine Learning` `Optimization`

本文研究了在固定预算的高斯最优臂识别问题中，当预测器给出一个候选最优臂的短名单时，维持鲁棒性所需的代价，具体探讨的是：无论预测是否正确，都要使错误概率消失，需要付出多大的额外开销。作者证明，当真实的最优臂位于预测的候选集合之中时，最优错误指数保证恰好为"仅对两个最优候选臂进行检验"之错误指数的75%，且该结果与候选臂总数无关，因为单个挑战者即可代表其余所有候选臂。一般而言，保护一个含 $m$ 个候选的短名单所付出的代价，等价于无建议情形下的 $(m+1)$ 方竞赛；对于64个候选臂，无建议时的最优保证为5.8%，这意味着两个正确候选可带来十三倍的改进。作者还分析了最优臂排名恰在短名单之下、以及预测完全错误等情形，并指出随着候选臂数量增长且排名保证被分摊时，这三种情形的代价会累加。他们提出的算法 Challenger 达到了这一有效前沿上的每一点；对于64个候选臂中的两个热门候选，作者将前沿定位到误差不超过一个百分点。此外，在存在63个实力相当的竞争者的设定下，与无建议的淘汰式搜索相比，Challenger 在预测错误时承担两倍的评估代价，以换取预测正确时十二倍的收益。

---

## 371. StrokeForm: Semantic Co-Speech Gesture Generation with Kinematically Grounded Motion Tokens

**arXiv ID:** 2612.46211 | [PDF](https://arxiv.org/pdf/2612.46211v1)

**作者:** Jingchuan Hu `[一作]` (Taobao3D Team, Alibaba Group), Chengfei Lv `[通讯]` (Taobao3D Team, Alibaba Group)

**关键词:** `Graphics` `Generation` `Representation Learning` `Transformer` `Large Language Model` `Auto Encoder` `Text` `Audio` `Multimodality` `Sequential`

语义性共言语手势可以用不同的物理形态表达相同含义，例如用伸出的食指或张开的手掌来表示"左"，而生成合适的手势需要将预期形态与言语中的相应时刻协调起来。StrokeForm 通过基于运动学的运动令牌（motion tokens）将基于语言的手势规划与运动生成连接起来，从而应对这一挑战。一个经过适配的语言模型将手势形态与语言触发词相联系，而一个调度器则将拍点峰值（stroke peak）安排在触发词区间之内；用户也可以直接指定手势事件。一个基于运动学的分词器将所支持的手臂构型、手掌朝向和手形映射为固定的拍点令牌地址，而以语音为条件的掩码填充器在生成周围运动的同时保留这些锚点，并通过相位条件引导在调度峰值处实现手势。在 BEAT2 数据集上开展的跨方法研究中，由规划器引导的 StrokeForm-VQ 在所评估的生成器中取得了最高的平均语义匹配得分，并且该系统支持交互式编辑：用户可以在保持语音和时间不变的情况下更改所请求的手势形态并重新生成周围运动。

---

## 372. From Weight Sharing to Circuit Reuse: Enabling Silent Serial Computation in Looped Transformers

**arXiv ID:** 2612.46180 | [PDF](https://arxiv.org/pdf/2612.46180v1)

**作者:** Boxuan Jiang `[一作]` (Shanghai Artificial Intelligence Laboratory), Xia Hu `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Recurrent Neural Network` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

本文研究了为何不具备思维链推理能力的语言模型能够单独解决困难的算术任务，却在串行组合运算时失败——这一现象此前被归因于精确算术回路集中于靠近输出层。作者在37个模型和143种运算符的范围内，将单次前向传播中的串行计算分解为三个组成部分——单次执行（单独求解某一运算符）、传递（将结果传递给下游）以及重执行（在同一次前向传播中反复调用同一运算符而不进行代数合并），并发现单次执行能力随模型规模扩展、传递能力与残差架构相关，而困难算术的重执行能力在规模扩展和后训练过程中均停滞不前。少数闭源前沿模型打破了这一平台期，在其已能一步掌握的困难算术任务上，静默重执行能力和多步深度出现显著提升，由此引出了一个关于何种机制使回路得以复用的机理问题。作者识别出循环Transformer中实现回路复用的三个条件——在循环核心内部被重复访问、在最后一遍之前被激活触发且不被覆写、以及结果可被后续遍次读取利用——并表明几乎所有受评测的开源权重循环模型都缺乏算术重执行能力。在全循环的Nanbeige4.2-3B上，对Post进行引导可唤醒早期算术能力，但读出通路仍被阻断；而对Base进行可变遍次适配，并配合冻结骨干的共享线性中继（仅增加0.0047%的额外参数），可将四步算术查找准确率从10.0%提升至80.8%，相比之下非循环基线最高仅为25.0%。从零开始的受控0.2B规模预训练进一步表明，语言建模损失几乎相同的架构在算术重执行和外推能力上却出现显著分化，从而改变了思维链可监控性的结构边界。

---

## 373. Online Impedance Adaptation for Contact-Rich Manipulation via Diferentiable Reward Gradients

**arXiv ID:** 2612.46176 | [PDF](https://arxiv.org/pdf/2612.46176v1)

**作者:** Ziqi Wang `[一作]` (Peking University), Zhibo Pang `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Computational Efficiency` `Reinforcement Learning` `Sequential` `Time Series`

本工作研究了使用高柔性工具进行富接触操作所面临的挑战，例如用海绵擦拭表面，其中工具表现出难以精确建模的非线性与迟滞动力学，而强化学习则需要多得多的物理试次来调节阻抗增益。作者提出了一种在线阻抗自适应方法，在400次物理试次的预算内运行，利用一个紧凑的冻结代理奖励模型，将测量的触觉状态与候选刚度/阻尼增益映射为有界的交互质量评分。在每个行程边界处，沿模型解析梯度执行一次信赖域步长更新，以获得后续行程的增益，从而产生平滑且有界的增益轨迹；同时，通过简短物理探测与模型搜索相结合的暖启动方式应对预期的情境变化，在线更新则响应突变情况。在一种未见过的低摩擦表面上，控制器在约六个行程内即恢复至接近最优的柔顺性；在远超训练范围的高摩擦表面上，有界更新使峰值法向力保持在贝叶斯优化与策略学习方法约一半的水平，后两者会将机械臂推向50 N的截止阈值；作者将这一差异归因于有界的局部梯度步长使增益保持在已测试区域附近，避免了分布外外推，而采集函数中的探索与策略外推在表面特性变化时会将增益推向未测试的极端值。该方法在硬件和标定数值仿真中均得到验证，并与信赖域贝叶斯优化进行了比较：该代理模型以低得多的计算代价取得了相当的 performance 与安全性——常数时间的梯度步长约为0.3毫秒，而高斯过程重拟合的计算代价随数据规模呈立方增长。

---

## 374. Explainable Multiclass Classification of Hematological Malignancies with Quantitative Attribution Analysis

**arXiv ID:** 2612.46177 | [PDF](https://arxiv.org/pdf/2612.46177v1)

**作者:** Rubab Tahir `[一作]` (COMSATS University Islamabad), Zaheer Ahmad `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Convolutional Neural Network` `Image` `Biomedical Data`

本研究聚焦于从显微镜图像中进行血液恶性肿瘤多类别分类所面临的挑战，以及该领域中深度学习模型预测的可解释性问题。作者整合了来自五个公开数据集的32,715张显微镜图像，将其划分为七个类别，涵盖白血病、淋巴瘤、多发性骨髓瘤以及健康血细胞，并采用分层三折交叉验证及留出测试集的方式，对三种预训练卷积神经网络架构——GoogLeNet、ResNet-50和EfficientNet-B0进行了评估。在三种架构中，ResNet-50在4,909张测试图像上取得了最高的分类准确率（98.68%）和宏平均F1分数（98.49%），在整体准确率上优于GoogLeNet（97.17%）和EfficientNet-B0（96.64%），并且在全部七个类别上均获得了最高的F1分数。为定量评估模型解释的忠实性，作者在由175张测试图像构成的类别平衡子集上，使用插入（insertion）和删除（deletion）指标对四种归因方法——Grad-CAM、Grad-CAM++、LIME和SHAP-BPT进行了评估。结果显示，表现最佳的归因方法既取决于底层架构，也取决于评价指标：SHAP-BPT在GoogLeNet（0.8857）和ResNet-50（0.8355）上取得了最高的平均插入AUC，而Grad-CAM在EfficientNet-B0上取得了最高值（0.8688）；同时，SHAP-BPT在全部三种架构上均产生最低的平均删除AUC。这些发现表明显公ResNet-50适用于血液肿瘤图像的多类别分类，并凸显出归因忠实性依赖于具体架构和评价指标，强调了在临床应用中审慎选择解释方法的必要性。

---

## 375. Structure-Aware Retrieval of UML Sequence Diagrams via Family-Based Contrastive Fine-Tuning

**arXiv ID:** 2612.46216 | [PDF](https://arxiv.org/pdf/2612.46216v1)

**作者:** Chenyang Wang `[一作]` (Ericsson Research and Development), Sujoy Roychowdhury `[通讯]` (Ericsson Research and Development)

**关键词:** `Artificial Intelligence` `Retrieval` `Representation Learning` `Transformer` `Supervised Fine-Tuning` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Graph` `Benchmark`

本文研究了从大型技术与电信文档语料库中检索UML序列图的难题，指出现有多向量视觉-语言检索器虽在通用文档检索基准上表现优异，但在序列图上却表现不佳，原因在于其检索结果被节点标签文本所主导，而对边的拓扑结构几乎"视而不见"。作者提出StructSeqEmbed，一种基于三个组成部分的微调方法：一是训练样本族的构造，将锚点序列图与通过图编辑距离控制的结构性扰动变体配对，并辅以困难负样本采样以提供富有信息量的对比信号；二是由三项构成的损失函数，融合了跨模态对齐损失、族内对比损失以及用于防止样本族坍塌的floor hinge（下限铰链）项；三是两个相互独立的LoRA适配器，分别施加于语言模型和最终的视觉模块，而其余权重保持冻结。在包含结构性干扰项的PlantUML序列图基准上的实验表明，StructSeqEmbed在MRR指标上相较同一嵌入模型的公开版本取得了显著提升，同时在无干扰项的检索任务中仍保持了近乎完美的性能。

---

## 376. Advection-Consistent Spatiotemporal Modeling for Event-Based Small Object Detection

**arXiv ID:** 2612.46183 | [PDF](https://arxiv.org/pdf/2612.46183v1)

**作者:** Wen Guo `[一作]` (Shandong Technology and Business University), Changsheng Xu `[通讯]` (Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Computational Efficiency` `Optical Flow` `Sequential`

事件相机具备微秒级的时间分辨率，可用于动态场景感知，但小目标产生的事件响应稀疏且微弱，极易被噪声和背景活动所污染，即便底层运动是连续的，其空间证据仍然碎片化、时间证据仍然断续。针对这一问题，作者提出了PACT（受物理启发的平流一致传输框架），将事件演化建模为局部速度场驱动下的运动特征传输过程，沿估计的运动轨迹传播特征，并在时间维度上施加平流一致性约束，从而在保留弱运动一致目标证据的同时抑制缺乏持续传输支撑的背景响应。由于细粒度的事件级标注天然支持连续建模，而帧同步的边界框标注仅提供离散时间戳，作者进一步引入运动一致监督构建方法，将相邻边界框视为连续轨迹的离散观测，沿估计轨迹扩展其时间支撑范围，并利用初步的PACT预测结果筛选具有轨迹支撑的候选样本。在EV-UAV和ESOD数据集上的实验表明，PACT在两种标注设置下均取得了更优的检测性能和良好的计算效率，进一步的分析也验证了其在时间连续性以及对观测噪声、严重事件稀疏性和受控标签损坏等方面的鲁棒性。

---

## 377. PASAR-3D: Skeleton-Guided Part-Level Reconstruction of Road Furniture from a Single Image

**arXiv ID:** 2612.46247 | [PDF](https://arxiv.org/pdf/2612.46247v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Autonomous Driving` `Optimization` `Segmentation` `Large Language Model` `Agentic AI` `Image` `Point Cloud` `Multimodality` `Benchmark`

本工作聚焦于从单张街景图像中精确重建道路附属设施部件（如交通信号灯、摄像头和交通标志）的三维几何形状与空间连接关系这一难题，该任务的复杂性源于街道空间有限、遮挡、深度歧义以及人工验证的高昂成本。作者提出了 PASAR-3D 方法，该方法以单张图像、可见部分的人工掩膜以及初始相机参数作为输入，并利用杆件-支臂骨架结构来约束每个附属部件在刚性支撑结构上的可安装位置。随后，一个几何求解器通过联合优化投影一致性、与支撑表面的接触关系以及相邻部件之间的间距来估计初始位姿；在此基础上，一个大语言模型智能体将输入图像与重建结果的渲染视图进行比对，考察相邻部件在同一支撑结构上的安装方式，识别局部缺陷，并引导位姿修正。为了评估部件几何形状与相对安装位置，作者建立了一个基准，将每个部件在单张街景图像、二维掩膜与实测激光雷达数据之间进行关联，并将距离容差设定为各安装点参考点云最大轴对齐跨度的 2%。在该基准上，PASAR-3D 取得了 55.67% 的平均部件 F 值，相比在未经所提出的精化流程处理的情况下直接放置相同初始部件，提升了 21.14 个百分点。

---

## 378. Forecast: Today's Query Is Tomorrow's Key

**arXiv ID:** 2612.46228 | [PDF](https://arxiv.org/pdf/2612.46228v1)

**作者:** Choo Sin Wai `[一作]` (Tsinghua University), Haoqian Wang `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Computational Efficiency` `Representation Learning` `Recurrent Neural Network` `Large Language Model` `Text` `Sequential`

Delta-rule 循环语言模型利用目标值与写入键处检索值之间的残差来更新一个固定大小的记忆矩阵，但由于到达的 token 本身参与了该键的构造，即使此前的查询未能预测到新出现的观测，更新残差也可能消失，从而使记忆更新与真实的预测误差相脱耦。为解决这一问题，作者提出了 Forecast——一种受经典递归滤波思想启发的循环架构，它强制贯彻"今日的查询即明日的键"这一原则：在每一步中，每个注意力头都将一次记忆读出结果加到一个对下一潜在观测的局部预测上，并在一步之后将同一查询复用为其写入键。这种绑定保证了 delta 规则以最小的 Frobenius 范数变化，恰好修正了观测到达之前所做的预测，在结构上对齐了读与写的坐标，并在代数上归约为每层一次固定大小状态的单一分块并行门控 delta 扫描。在 Gated DeltaNet 内部将键的时间步与查询复用解耦的受控消融实验证实，跨步查询绑定能够以更少参数和更高吞吐量独特地改善困惑度、检索能力以及对远距离证据的敏感性。在使用相同的 1000 亿 token 训练时，13 亿参数的 Forecast 模型在 WikiText-2 困惑度、上下文内检索、全部六种语料上的长度外推以及端到端训练吞吐量方面均优于 Gated DeltaNet 和 Gated DeltaNet-2。

---

## 379. BAAI REAL: A Unified Evaluation Framework for Physical AI in Real-World Applications

**arXiv ID:** 2612.46224 | [PDF](https://arxiv.org/pdf/2612.46224v1)

**作者:** Dahui Gao `[一作]`, Tiejun Huang `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Safty and Privacy` `Computational Efficiency` `Autonomous Driving` `Vision Language Model` `Vision-Language-Action Model` `World Model` `Multimodality` `Benchmark`

本文提出了REAL（真实世界物理人工智能评估竞技场与排行榜），这是一个统一的评估框架，旨在超越简单的任务成功率来诊断物理人工智能的能力，并应对真实世界部署所涉及的更广泛要求，包括高质量任务执行、效率、成本效益、安全性、稳定性以及持续学习。REAL将55项能力组织为14个维度，分布于五大领域：基础智能、自适应学习、人机共存、安全与可靠性以及实际适用性，并将能力与任务及评估指标显式对应，从而揭示聚合分数所掩盖的优势与不足。该框架支持对模型、机器人系统和应用进行评估，覆盖数字环境、仿真环境、物理复现环境以及真实世界环境；作者并引入了四个基准测试，分别面向世界模型（REAL-WM）、具身推理（REAL-ER）、仿真中的操作（REAL-MS）以及真实机器人上的操作（REAL-MR）。对59个不同模型（其中包括18个世界模型）的评估显示，这些模型在物理理解与预测、时序推理、动作执行以及对新任务的泛化方面存在显著局限，且多数模型在所测试的风险条件下难以持续满足安全约束。视觉-语言-动作（VLA）模型与世界动作模型（WAMs）通常需要大量计算资源和较长的后训练时间才能适应任务，但在未见任务上仍然表现薄弱；而以多模态基础模型为支撑的控制策略（以GPT-6 Astra为代表）虽展现出较强的泛化能力，但在任务成功率、成本、效率和安全性方面仍未达到实际部署的要求。

---

## 380. Recursive Self-Improvement for Chip Design: From AI-Assisted EDA Toward the Compute Flywheel

**arXiv ID:** 2612.46393 | [PDF](https://arxiv.org/pdf/2612.46393v1)

**作者:** Biao Shi `[一作]` (Institute of Automation, Chinese Academy of Sciences), Bo Xu `[通讯]` (Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Optimization` `Meta Learning` `AI Code Assistant` `Agentic AI` `Review/Survey Paper` `Benchmark`

本综述聚焦于在硬件复杂度不断攀升、全流程验证需求日益增长以及先进工艺节点流片成本高昂的背景下，芯片设计所面临的规模化挑战，其动因在于一种由AI辅助电子设计自动化（EDA）向递归自我改进（RSI）转变的设想——在该设想中，设计智能体能够修改自身从反馈中学习的机制。作者区分了演化、自我改进与递归三个概念，梳理了RSI从自我复制自动机到能够改写自身代码的智能体的发展脉络，并依据元层面的改进过程本身是否发生演化，将RSI形式化地划分为弱RSI与强RSI。他们提出了一个六级芯片设计自动化层级体系（L0–L5），其中在L5层级，智能体可以修改自身的策略、工作流、工具、代码与记忆，并能将这些改动跨任务保留；同时，他们对八个应用领域进行比较，归纳出四个有利于芯片设计中实现RSI的环境因素。通过将现有的学术界与工业界系统映射到该层级体系上，作者发现用于优化设计产物的一阶循环已相对成熟，弱二阶循环正在兴起，而强二阶RSI仍是一个开放性目标，既需要更强的模型，也需要受保护的验证边界。该综述还回顾了面向递归改进的基准测试、自修改系统的失效模式以及治理机制，并讨论了一种潜在的计算飞轮效应：更优秀的设计智能体产出更强大的芯片，而这些芯片反过来又加速更优秀智能体的开发。

---

## 381. A Proper SQ PTAS for Agnostic Learning of Arbitrarily Biased ReLUs

**arXiv ID:** 2612.46328 | [PDF](https://arxiv.org/pdf/2612.46328v1)

**作者:** Zhengyang Liu `[一作]` (Beijing Institute of Technology), Yonglei Yan `[通讯]` (Beijing Institute of Technology)

**关键词:** `Machine Learning` `Optimization`

本工作提出了一种在统计查询（SQ）模型下运行的真正多项式时间近似方案（PTAS），用于在标准高斯输入下学习任意偏置的 ReLU 网络，其中网络架构的第一层为全连接层。对于任意固定的近似参数 η > 0，该方法所达到的均方误差至多为 (1+η)·OPT + ε，其中 OPT 表示在相同架构和权重范数约束下可达到的最优误差，且该方法仅需要标签的二阶矩上界作为已知条件。其中一个关键机制是用平方误差对条件矩进行加权，由此揭示出那些本会被稀疏激活所掩盖的学习方向。作者还进一步给出了固定维度下最优的 SQ 容差，以及针对一般半空间的真正 SQ PTAS。

---

## 382. Delete-to-Deceive: Weaponizing Prompt Injection Sanitizers in LLM Agents

**arXiv ID:** 2612.46389 | [PDF](https://arxiv.org/pdf/2612.46389v1)

**作者:** Weixian Deng `[一作]` (Tsinghua University), Xibin Zhao `[通讯]` (Tsinghua University)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

本文研究了"先检测后移除"式防御机制——即从不可信工具输出中剥离可疑片段以保护语言模型智能体免受间接提示注入攻击——如何被攻击者所利用，因为被剥离的片段中可能包含对任务至关重要的事实。作者将这一威胁形式化为"移除劫持"（removal hijacking）：自适应攻击者在其无法直接修改的取值附近插入一个温和的触发器，致使净化器同时删除触发器与合法取值，从而使智能体要么采纳一个被动替代值（完整性受损），要么中止任务（可用性失效）。为将该攻击付诸实施，作者开发了 D2D——一个自动化、无需梯度的流水线，它能够识别任务关键取值、将触发器模板与各净化器的定位机制相匹配、在不查询目标智能体的情况下离线选择触发器，并校准被动替代值以在真实取值仍然可见的前提下不影响决策。在五种智能体、七种防御机制和四个 AgentDojo 测试套件上的评估表明，在全部 140 个设置中至少有一半的情况下，启用防御会使错误动作率或任务未完成率上升至少 72 个百分点，且该攻击在未编辑的公开 HTML 解析器、非相邻评论线程、单条尾部评论以及盲触发通用触发器等条件下依然有效。作者进一步提出一个双轴假说，强调替代值的存活率与写入风险相对于删除粒度的作用，用以解释会出现哪一种失效模式，并证明更严格的检测反而可能使移除劫持更加奏效——例如，收紧某一检测器的阈值可将传统注入在旅行类任务上的成功率降至 0%，却将移除劫持在通讯录类任务上的成功率提升至 100%——由此建议防御机制应追踪数据来源，以便在净化过程中保留任务关键事实。

---

## 383. Mechanized Verification of Byzantine-Resilient Gradient Aggregation in Federated Learning

**arXiv ID:** 2612.46395 | [PDF](https://arxiv.org/pdf/2612.46395v1)

**作者:** Anuj Sharma `[一作]` (Netaji Subhas University of Technology), Suresh Kumar `[通讯]` (Netaji Subhas University of Technology)

**关键词:** `Logic in Computer Science` `Federated Learning` `Adversarial Attack` `Optimization`

联邦学习系统通常依赖拜占庭鲁棒的聚合规则，如 Krum、几何中位数、逐坐标截断均值、Bulyan 以及中心截断（centered clipping），以抵御故障或恶意客户端，但其中仅有一部分理论保证曾被机器验证。本工作提出了 Lean4FL，一个在 Mathlib 与 optlib 之上用 Lean 4 对这些保证进行的形式化：其中每种聚合规则都获得了一个经证明的、对任意拜占庭提交均成立的逐轮误差界，并且一个统一的主定理将每一个跨轮一致的此类误差界（除中心截断外）转化为向噪声球的几何收敛。已证明的两个误差界避免了文献中常见的限制条件：Krum 的误差在 2f+2 ≤ n 的条件下即有界，且与攻击者放置其向量的位置无关；截断均值的误差至多为诚实客户端离散度的 min(√d, n/(n−2f)) 倍，这意味着它不会随维度 d 增长。对于随机诚实梯度，作者证明了一个端到端结果：若诚实客户端报告真实梯度加上 σ²-次高斯噪声，且拜占庭客户端能够自适应于运行过程（可能观测到该噪声），则经过 T 轮后，关于诚实离散度 r 的收敛界以至少 1 − 2dnT·e^{−r²/(2dσ²)} 的概率成立。该库不包含任何未经证明的步骤，仅依赖 Lean 4 的三条标准公理；撰写形式化规范的过程还揭示出一些看似正确实则不然的命题，其中包括一个按 Mathlib 约定空洞地成立的 Robbins–Siegmund 递推，作者为此给出了两个反例，它们本身也是 Lean 4 定理。最后，包括 ALIE、内积操纵以及最坏情形搜索在内的攻击实验，其结果均落在每一个已证明的逐轮误差界之内。

---

## 384. Multilingual Wikipedia Academic References Dataset

**arXiv ID:** 2612.46315 | [PDF](https://arxiv.org/pdf/2612.46315v1)

**作者:** Arie Stoliarsky `[一作]` (University of Haifa), Teddy Lazebnik `[通讯]` (University of Haifa)

**关键词:** `Computational Engineering, Finance, and Science` `Data-Centric Learning` `Text` `Benchmark`

本文发布了多语言维基百科学术参考文献数据集（Multilingual Wikipedia Academic References Dataset），旨在从2025年维基百科转储数据中抽取学术参考文献模板，以应对大规模研究维基百科中学术引用问题的挑战。研究覆盖了六个语言版本：英语、法语、德语、俄语、日语和希伯来语。作者识别出维基百科条目中的学术参考文献模板，并在可能的情况下利用数字对象标识符（DOI）和PubMed标识符将其链接到OpenAlex中的出版记录。数据集中的每一条记录都保留了维基百科语言版本、页面信息、修订版本元数据、解析后的参考文献字段，以及对于成功匹配的记录所对应的OpenAlex结构化书目元数据。值得注意的是，该数据集既包含成功匹配到学术出版记录的参考文献，也包含无法解析的参考文献，这使研究者不仅能够考察学术文献在维基百科中被引用的情况，还能研究引用元数据不完整或不一致之处。作者认为，该资源可支持以下方向的研究：学术文献的公共使用、维基百科引用来源的跨语言差异、不同语言版本之间的知识缺口，以及引用信息补全和书目数据质量评估工具的开发。

---

## 385. Hybrid Quantum and Chaotic Cryptographic Random Number Generator: KURNAZ-32

**arXiv ID:** 2612.46345 | [PDF](https://arxiv.org/pdf/2612.46345v1)

**作者:** Hakan Ö. Güneyi `[一作]` (Middle East Technical University), M. Bilge Demirköz `[通讯]` (Middle East Technical University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Physics Related`

量子随机数发生器（QRNG）具备物理不可预测性和真随机性，但NISQ时代的量子处理单元受硬件限制影响，如退相干、单比特与双比特门误差以及读出误差，这些都会削弱量子行为；而混沌系统虽能提供快速的统计混合，但一旦初始条件已知便会丧失物理不可预测性。为同时解决上述两类局限，本文提出了KURNAZ-32——一种在IBM重六角（heavy-hex）处理器上实现的量子-混沌混合框架，其中量子电路由八组物理相连的Hadamard-CNOT对构成，各对之间至少间隔一个空闲（被动）量子比特，所得的量子种子块被送入一个四维混沌映射，将每1 MiB的数据流扩展至32 MiB。评估采用NIST SP 800-90B进行独立同分布（IID）/非IID判定与熵估计，并采用NIST SP 800-22 Rev. 1a进行统计随机性检验。结果显示，原始量子数据在四个样本中有两个为非IID，最小熵（Min-Entropy）估计的样本均值为7.3396比特/字节，最差值为7.3301比特/字节。经混沌扩展层处理后，数据在128个数据块中有125个通过了IID检验，最频繁值（Most Common Value）估计的样本均值达到7.8811比特/字节，作者认为该值对于IID信源而言已属充分的估计，从而提供了高熵的IID随机数。

---

## 386. ST-BiT: Spatio-Temporal Bipartite Transformer Network for Interaction-Preserving EEG-Based Dementia Subtyping

**arXiv ID:** 2612.46307 | [PDF](https://arxiv.org/pdf/2612.46307v1)

**作者:** Siddhant Ujjain `[一作]` (Indian Institute of Technology Delhi), Sandeep Kumar `[通讯]` (Indian Institute of Technology Delhi)

**关键词:** `Artificial Intelligence` `Classification` `Domain Adaptation` `Representation Learning` `Graph Neural Network` `Transformer` `Graph` `Time Series` `Biomedical Data` `Alzheimer's Disease`

基于脑电（EEG）的痴呆分类在临床真实的按受试者划分评估中常因信号的非平稳性和受试者间的大幅度变异而出现性能下降，其中一个关键的建模局限是"关系压缩"：许多脑电-图神经网络（GNN）流程将功能连接编码为标量边权，在消息传递过程中模糊了交互结构，同时模型还可能利用受试者特异性线索。针对这些问题，作者提出了ST-BiT——一种时空二部Transformer，将电极表示为节点token，将功能交互表示为显式的可学习边token。边token保留成对耦合模式，并仅通过带关联掩码的交叉注意力从其端点电极处更新，而电极token仅从与之关联的边聚合信息；同时利用带限信号的时间采样相关性构建窗口级稀疏图，以对边token进行稀疏化和初始化。该架构将这一保留交互结构的骨干网络与时间自注意力、轻量级频带注意力以及域对抗对齐相结合，以降低受试者偏差。在OpenNeuro ds006036数据集（睁眼伴光刺激）上，采用无泄漏的按受试者分层五折交叉验证及嵌套模型选择，ST-BiT在CN与（AD+FTD）二分类中取得93.0%的准确率，在CN/AD/FTD三分类中取得76.1%的准确率，在相同折划分下优于经典机器学习和GNN基线方法。作者还在ds004504（闭眼）数据集上进行了评估，以检验模型在不同记录状态下的鲁棒性，并与该队列的已有工作进行对比。

---

## 387. Towards Practical FPRAS for #DNNF

**arXiv ID:** 2612.46284 | [PDF](https://arxiv.org/pdf/2612.46284v1)

**作者:** Alexis de Colnet `[一作]` (Leiden University), Kuldeep S. Meel `[通讯]` (University of Toronto)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization`

#DNNF 问题涉及计算分解否定范式（DNNF）电路的可满足赋值数目，DNNF 是一种高度简洁的表示形式，虽支持多项式时间的可满足性判定，但其计数问题是 #P-难的。最近，de Colnet 与 Meel 通过将问题归约到多重线性齐次 (+,×) 程序的支撑集计数，首次证明了 #DNNF 存在完全多项式时间随机近似方案（FPRAS），但该方法对于定义在 n 个变量上的 DNNF 电路 φ 需要 O(n^43|φ|^28 ε^{-4} log(1/δ)) 的运行时间，远未达到实用水平。本工作设计了一种新的 #DNNF 的 FPRAS，适用于不必是平滑（smooth）的 DNNF 电路，并将运行时间显著改进为 O(n|φ|^3(ε^{-2} log|φ| + n) log(1/δ))，使该近似方案大幅更接近实际应用。

---

## 388. Budgeted Decomposition Search for Care-Aware Multi-Output Window Resynthesis

**arXiv ID:** 2612.46300 | [PDF](https://arxiv.org/pdf/2612.46300v1)

**作者:** Ruofei Tang `[一作]` (Huawei Noah's Ark Lab), Jianliang Xu `[通讯]` (Hong Kong Baptist University)

**关键词:** `Hardware Architecture` `Optimization` `Computational Efficiency` `Graph` `Benchmark`

传统逻辑优化依赖于快速的小窗口变换，这类变换很快便趋于饱和，无法进一步利用更大范围的多输出共享和上下文无关项（don't-care）。虽然一般的多输出布尔分解能够在无关项下提取紧凑的共享子函数，但要在有限运行时间内将其扩展到完整电路颇具挑战：大型网络包含数量庞大的重叠窗口，每个窗口都对应一棵庞大的递归分解树，其最终电路规模必须通过实际综合才能比较。作者提出了一种面向与反相器图（AIG）的、带预算约束且感知无关项的多输出窗口重综合框架，通过两个相互解耦的决策来控制开销：在电路层面，该流程在不同逻辑区域间选取低重叠度的窗口，仅针对所选窗口通过有界可达性分析导出可控无关项，并批量执行无冲突替换；在每个窗口内部，重综合引擎在递归展开与综合之前先筛除缺乏竞争力的分解方案，从而将评估预算集中于保留下来的分解及最优候选方案。在46个EPFL与IWLS 2005基准电路上，当强效AIG优化趋于饱和后，该框架在300秒内进一步减少了3.35%的与门数量，并使映射到ASAP7工艺库后的面积降低4.61%，而平均延迟仅增加0.18%，优于改进率不足0.3%的仅使用AIG的基线方法。此外，综合前的剪枝将单窗口搜索加速6.45倍，同时保留了未剪枝最优方案96.5%的与门节省效果。

---

## 389. Instant-RUA: Less Reasoning through Skill and Program Reuse

**arXiv ID:** 2612.46283 | [PDF](https://arxiv.org/pdf/2612.46283v1)

**作者:** Kangjie Chen `[一作]` (XPENG), Boyang Wang `[通讯]` (XPENG)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Large Language Model` `Agentic AI`

机器人使用智能体（RUA）可以通过推测式解码或将推理与运动重叠来降低延迟，但它们每次仍可能对同一任务从头进行规划。Instant-RUA 将关注点从"更快推理"转向"更少推理"，其做法是复用成功的程序、对每次接触进行独立对齐，仅在迁移或局部修复失败时才调用语言模型。借助一个固定的技能库和几何技能，该系统在六个仿真套件上相比 Fast-RUA* 实现了 4.81 倍至 19.02 倍的加速（合并平均为 8.44 倍），并将成功率从 82.6% 提升至 95.9%。在 LIBERO 上，它在保持与当前最优水平相当的任务成功率的同时，相比九种 RUA 基线实现了 2.70 倍至 32.14 倍的加速。在另一项机器人在线自建技能库的测试中（包含首次访问的情形），它相比 Fast-RUA* 实现了 3.70 倍加速，成功率仅从 95.8% 轻微下降至 95.1%。所有加速倍数均基于共同成功样本的实际墙钟时间测得。

---

## 390. LegatoServe: Goodput-Optimized Serving for Real-Time Streaming Text-to-Speech

**arXiv ID:** 2612.46294 | [PDF](https://arxiv.org/pdf/2612.46294v1)

**作者:** Fei Fang `[一作]` (University of California, Santa Cruz), Chen Qian `[通讯]` (University of California, Santa Cruz)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Generation` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Audio` `Multimodality`

本文研究了流式文本转语音（TTS）及语音输出全模态工作负载的服务难题，其中首次音频延迟（TTFA）与播放连续性服务级别目标必须与单GPU有效吞吐量（goodput）相权衡。与文本生成不同，流式TTS需要若干自回归解码步骤后声码器才能输出首个音频块，而后续步骤只需跟上播放速度即可，由此形成独特的调度机会。作者提出LegatoServe——一个以有效吞吐量优化为目标的服务系统，它将首次音频生成与大批次续解码分离，分别部署在专用的预填充池、初始解码池和续解码池中，请求在帧边界处迁移，同时由缓冲音频屏蔽切换过程，使续解码GPU能够形成大批次而不增加TTFA。该系统进一步引入了基于性能剖析的容量规划、时长感知的续解码路由、突发流量下的播放余量调度以及状态复用的音频反分词器。在24块NVIDIA H20 GPU上、以200毫秒TTFA和无停顿播放为SLO的评估中，LegatoServe在短文本、中等长度及混合S2-Pro工作负载下的有效吞吐量最高分别优于优化后的单体式和自回归/声码器分离式基线4.55倍和2.84倍。在Qwen3-TTS上，由于轻量级声码器使最优部署位置发生反转，规划器在短文本至混合工作负载中选择单体式进程内反分词，避免了自回归/声码器分离式架构带来的4倍以上吞吐量损失，并在超长文本场景下启用预填充-初始-续解码（P-I-C）架构，较单体式服务获得1.26倍提升。在Drama 3（35B混合专家模型）上，LegatoServe在8块H20 GPU上可维持优化单体式服务1.39–1.40倍、自回归/声码器分离式1.70–1.91倍的有效吞吐量。

---

## 391. Covering Radii and Deep Holes of Elliptic Curve Codes

**arXiv ID:** 2612.46270 | [PDF](https://arxiv.org/pdf/2612.46270v1)

**作者:** Xuefei Wu `[一作]` (Nanjing Normal University), Haiyan Zhou `[通讯]` (Nanjing Normal University)

**关键词:** `Information Theory`

本文研究了椭圆曲线码的覆盖半径，已知其取值为 n−k−1 或 n−k，并研究了当覆盖半径达到较小值 n−k−1 时深度孔的结构。作者证明，在所有有限域上，只要求值集合的大小满足 n≥q+3 且 2≤k≤n−3，就有 ρ(C)=n−k−1。对于范围 3≤k≤n−4，他们在 q≥1500 时于全长 n=N−1 情形下建立了该等式，并在 q≥14000 时对 n≥7q/8 的情形建立了该等式。此外，当 q 充分大（相对于 ε 和 c 而言）时，若 n≥(1/2+ε)q 且 ⌈c ln q⌉≤k≤n−11，其中 c>2/ln((1+√5)/2)，则 ρ(C)=n−k−1，且族 S_Q 穷尽了 C 的所有深度孔。特别地，这在所给的维数范围内证实了 Zhang 与 Wan 对任意特征充分大有限域上的全长一点码所预言的深度孔分类。

---

## 392. Continual Self-Improvement for Personal Agents

**arXiv ID:** 2612.46397 | [PDF](https://arxiv.org/pdf/2612.46397v1)

**作者:** Junming Liu `[一作]`, Yingda Chen `[通讯]`

**关键词:** `Artificial Intelligence` `Data Synthesis` `Meta Learning` `AI Code Assistant` `Optimization` `Representation Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text` `Benchmark`

本文关注的是如何让个人AI智能体实现递归自我改进（RSI），同时避免撰写用户专属任务与验证器所带来的成本，以及通用能力被削弱的代价。作者提出了一个开源、无需数据的智能体RSI框架，其中单一共享策略在相互隔离、配备工具的可执行环境中同时承担出题者与解题者的角色。为防止自主探索坍缩到熟悉的主题上（即知识偏好），他们引入了面向覆盖度的课程初始化方法，包括知识树、局部嵌入空间种子采样以及用户提供的上下文，并提出了一个实验性的参数化记忆模块Memory Pendant，通过学习得到的词元级路由器与之耦合。在没有任何人工整理的问题—解答训练集的情况下，自演化后的Qwen3 instruct模型在全部三个参数规模上，于十项推理、知识与代码基准测试中均取得了更高的平均分；其中4B模型在十项基准上全面提升，平均提高1.73个百分点。在个性化实验中，使用其他用户数据训练的共享适配器在基于PersonalWAB构建的四选一预测任务上、给定相应用户上下文时提升了准确率，而在每个用户自身历史上进行微调，可在100位用户上取得平均3.33个百分点的配对提升。作者还记录了训练过程中的历史失败案例、参数化记忆的权衡取舍以及一次端到端的工程审计，并在Twinkle中发布了环境接口、任务合成流水线与训练指南。

---

## 393. An Empirical Study of Machine Unlearning in Visual Malware Family Classification

**arXiv ID:** 2612.46388 | [PDF](https://arxiv.org/pdf/2612.46388v1)

**作者:** Muhammed Shafi KP `[一作]` (Cochin University of Science and Technology), Antonino Nocera `[通讯]` (University of Pavia)

**关键词:** `Cryptography and Security` `Classification` `Safty and Privacy` `Adversarial Attack` `Data-Centric Learning` `Image`

本实证研究探讨了机器遗忘（Machine Unlearning, MU）在基于深度学习的恶意软件家族视觉分类任务中的适用性与有效性——该领域中MU此前鲜有研究，尤其是在涉及投毒训练样本的对抗条件下。作者采用NegGrad与NegGrad+两种遗忘算法，首先评估按类别遗忘的效果，以判断这些方法能否在选择性移除与目标恶意软件类别相关知识的同时不损害保留类别的可用性；随后将研究拓展至对抗场景，即向各恶意软件家族的高置信度训练样本注入噪声，以检验能否通过遗忘消除投毒数据的影响。研究通过分类性能、混淆矩阵、预测置信度分布以及逐层权重变化等指标来评估遗忘效果。实验结果表明，NegGrad与NegGrad+均能通过降低遗忘集准确率而显著抑制模型在目标投毒遗忘集上的预测性能；但NegGrad+能更好地保持模型整体效用，将测试准确率从68.35%提升至87.99%，保留集准确率从68.90%提升至87.65%，同时相比NegGrad实现了略优的遗忘效果。

---

## 394. Human-Readable Values Improve Hallucination Detection by Decision Models: A Pre-Specified Study of Tool-Result Formats for Reply Validation

**arXiv ID:** 2612.46346 | [PDF](https://arxiv.org/pdf/2612.46346v1)

**作者:** Kofoworola David-Okesola `[一作]` `[通讯]` (Independent Researcher), Kofoworola David-Okesola (Independent Researcher)

**关键词:** `Computation and Language` `Classification` `Safty and Privacy` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

本研究探讨智能体基于外部工具结果生成回复时的幻觉检测问题，即回复中可能出现工具结果并不支持的内容。作者考察了为何决策模型（对给定类型的问题返回概率而非生成文本）在原始工具结果上的表现明显逊于大语言模型评审（在200个案例的对比中准确率为84.5%对96.0%），并找出能够缩小这一差距的因素。他们开展了一项预先设定的析因研究，改变工具结果表示方式的六个二元属性（共64种格式），并在来自10个应用、25种动作的1,300个留出案例上进行评估，发现其中某一属性起主导作用：将日期、时间和金额以人类可读形式书写，在所有其他属性组合上平均带来+13.8个百分点准确率的主效应（95%置信区间11.7–16.0），单独应用该属性即可将准确率从84.0%提升至97.4%。其余五个属性——包括JSON与纯文本行的选择以及去除噪声键——各自对准确率的影响均不足一个百分点；消融实验进一步将增益归因于明确标注的星期和当地时间，因为在原始JSON上模型会漏掉80%的星期错误和77%的时区错误。该效应在三个未见过的应用上可泛化（+14.8个百分点），在另外三个决策模型上同样成立（+6.1至+9.9个百分点）；采用最佳表示方式后，在200个案例的对比中决策模型达到97.5%，而大语言模型评审为98.5%，二者差异不显著，而成本约为后者的九十分之一。作者据此得出结论：决策模型无法可靠地从结构化数据中推导出星期、当地时间等事实，因此表示方式应将这些信息显式陈述出来。

---

## 395. BanglaGram: A Large-Scale Machine-Checked Resource for Bengali Grammar in Lean 4

**arXiv ID:** 2612.46343 | [PDF](https://arxiv.org/pdf/2612.46343v1)

**作者:** Mohd. Ruhul Ameen `[一作]` `[通讯]` (University of Manchester), Mohd. Ruhul Ameen (University of Manchester)

**关键词:** `Computation and Language` `Data-Centric Learning` `Text` `Benchmark`

BanglaGram 致力于弥合"证明某个孟加拉语词形的性质"与"明确其语法限制"之间的鸿沟：它将两部孟加拉语语法教科书中的 2,098 个条目与 Lean 4 的定义、定理和证明关联起来，每个条目都记录其来源页码以及被形式化的原文段落。全部 2,098 个模块均可成功编译；对构建过程中被接受的 1,953 个条目进行审计后，未发现任何证明依赖 Lean 的占位公理（placeholder axiom）。第二项自动化评估将各模块直接与重建后的页面及目标段落进行比对，在此过程中隐去中间规范性描述和此前的判定结果；在 1,953 个被接受的条目中，有 1,147 个（58.7%）通过，评估器将剩余 806 个条目中的 632 个归类为部分匹配。这些结果有助于区分证明的有效性与对源段落的覆盖程度。两项评估均使用同一模型系列，且未收集任何人工参考判定。

---

## 396. What Models Leave Behind: Building Richer CoT Traces from Answers and Actions

**arXiv ID:** 2612.46337 | [PDF](https://arxiv.org/pdf/2612.46337v1)

**作者:** Qi Wang `[一作]` (Software Engineering Institute, East China Normal University), Jiangtao Wang `[通讯]` (Software Engineering Institute, East China Normal University)

**关键词:** `Artificial Intelligence` `Knowledge Distillation` `Data-Centric Learning` `Transformer` `Large Language Model` `Chain-of-Thought` `Prompt Engineering` `Agentic AI` `Text`

前沿语言模型天然适合作为监督信号的来源，但其闭源特性通常使研究者难以有效获取这些信号。为解决这一问题，作者提出了RECAST框架，该框架通过苏格拉底式的规划引导与基于证据的执行重构，从黑盒语言模型中获取结构化、细粒度且可验证的过程监督。作者的实验表明，尽管各个模型的推理路径存在显著差异，不同语言模型却共享反复出现的规划活动，这为构建可复用的引导框架提供了实证基础。基于这一共享结构，RECAST能够捕获在规划整合过程中常被省略的中间计算、备选解法路径、反例以及决策依据。在随后的审计中，61.5%的实质性推理补充内容被发现未在最终规划中得到完整体现，而RECAST保留了所有识别出的命题。此外，RECAST在执行事实恢复上达到了98.86%的准确率，比直接复述相同执行过程高出19.32个百分点。这些发现凸显了在整个问题求解过程中获取推理信息的价值，RECAST提供了一种切实可行的方法，能够获取超越传统模型输出所含信息的高质量监督，有望推动未来在更有效的推理蒸馏以及将复杂智能体能力从黑盒教师模型迁移至学生模型方面的研究。

---

## 397. Reducing the Latency and Communication of Fault Tolerant Fast Matrix Multiplication Algorithms

**arXiv ID:** 2612.46330 | [PDF](https://arxiv.org/pdf/2612.46330v1)

**作者:** Yuval Spiizer `[一作]` `[通讯]` (Tel Aviv University), Yuval Spiizer (Tel Aviv University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization`

随着分布式计算的规模不断扩大，硬件故障发生的可能性日益增加，这使得容错对于矩阵乘法等基础计算内核而言变得不可或缺。容错算法的代价通常以在使用 P 个处理器、带宽为 BW、延迟为 L 的系统上，为抵御总共 f 个故障时相对于无故障算法的开销来衡量。本文在 Birnbaum 等人提出的首个容错 Strassen 算法（该算法以额外的处理器换取更低的延迟，并在逐点乘法阶段采用重计算策略）的基础上，提出了一种延迟和通信量都更低的容错 Strassen 算法。即使在 Birnbaum 等人所给出的延迟最优情形下，新算法仍将延迟从 O(fL+f) 降至 O(L+f)，通信开销从 BW·O(f) 降至 BW·O(1+fP^{-0.2876})，额外处理器数量从 √P·f 降至约 fP^{0.3562}+f。这些改进得益于两项技术：一是在逐点乘法与解码阶段采用带延迟符号恢复的加权校验和，二是在编码阶段使用仅施加一次而非在每一层递归中都施加的广义线性码。对于单个故障，无需任何重计算；对于 f>1 个故障，本文给出两种仅在校验和权重上有所区别的变体——"保证恢复"（Guaranteed Recovery）可应对恶意故障且从不重计算，"带回退的恢复"（Recovery with Fallback）可应对随机故障，仅在罕见的不可恢复模式下才进行重计算，且绝不会返回错误结果。

---

## 398. Task-Oriented Cross-Layer Adaptive Residual Enhancement for EEG Foundation Models

**arXiv ID:** 2612.46309 | [PDF](https://arxiv.org/pdf/2612.46309v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Classification` `Domain Adaptation` `Representation Learning` `Transformer` `Time Series` `Biomedical Data`

本文关注脑电（EEG）基础模型的下游适配难题：传统方法仅依赖最后一层表征，而对分层特征进行简单融合则可能引入冗余或与任务无关的信息。作者提出跨层自适应残差增强方法（CLARE），通过跨层预测提取候选互补信息，并借助动态门控选择性地融合预测残差；其面向任务的扩展版本TO-CLARE进一步引入辅助分类监督，构建与下游分类目标对齐的层级特定任务空间。在四种EEG基础模型、三类EEG解码任务、被试内与被试间两种协议下的评测中，采用冻结EEG-JEPA编码器的TO-CLARE取得了57.33%的平均平衡准确率（BA）和56.47%的宏平均F1，相比仅用最后一层、拼接融合、求和融合与注意力融合分别提升3.73、5.21、1.70和5.09个百分点，并在BA和宏平均F1上分别超过CLARE 1.79和1.61个百分点，代价是约446,773个额外参数（约为冻结编码器参数量的9.1%）。消融实验表明，在多数设置下预测残差优于完整的辅助层特征，而额外的辅助层有助于被试内场景的性能。在其余三种基础模型（CBraMod、LaBraM-Base和REVE-Base）上，TO-CLARE在18个数据集—协议组合中的17个上优于仅用最后一层的基线，但在CBraMod搭配FACED数据集时简单拼接仍表现更好，说明该方法的优势并非在所有模型—数据集组合中都是一致的。

---

## 399. HotBC: A Data Hotness-Aware Blockchain Storage Mechanism through Off-Chain Offloading

**arXiv ID:** 2612.46375 | [PDF](https://arxiv.org/pdf/2612.46375v1)

**作者:** Chenchen Yan `[一作]` (Northeastern University), Junchang Xin `[通讯]` (Northeastern University)

**关键词:** `Databases` `Safty and Privacy` `Computational Efficiency` `Optimization`

区块链系统通过分布式账本、共识协议和密码学原语实现了数据的安全性、透明性和不可篡改性，但传统的完全复制策略带来了较高的存储开销。基于纠删码的分片技术可以通过将编码数据分散存储到各节点来缓解这一问题，然而此类方法仍面临节点解码计算负担沉重以及因缺乏热度感知调度而导致的顺序数据访问效率低下的问题。为应对上述挑战，本文提出了HotBC——一种数据热度感知的区块链存储机制，该机制利用链下卸载来实现高吞吐量与低延迟。HotBC在链上对数据进行分片划分，同时将解码与验证过程卸载至链下执行，从而在保证数据完整性的前提下降低了存储压力和检索延迟；此外，该机制还引入了热度感知的分片机制来管理分片的复制与放置。实验结果表明，HotBC在读写延迟、吞吐量和存储效率方面均优于当前最先进的方法。

---

## 400. The Black-Box Complexity of VOLE Pseudorandom Correlation Functions over Fields and Rings

**arXiv ID:** 2612.46291 | [PDF](https://arxiv.org/pdf/2612.46291v1)

**作者:** Linfeng Zhou `[一作]` `[通讯]`, Linfeng Zhou

**关键词:** `Cryptography and Security` `Safty and Privacy`

本文研究在暴露种子（exposed-seed）安全性下，为双方向量无关线性求值（VOLE）构造伪随机相关函数（PCF）的黑盒复杂度：发送方获得随机向量 a、b，接收方获得 x 与 c = xa + b。作者证明，在有限域 F_q 上、x 在一个公开集合 X 上均匀分布时，在其黑盒模型中由伪随机函数（PRF）构造高效 VOLE-PCF 是可行的，当且仅当支撑集大小 |X| 最终是多项式有界的；否则，他们证明了对于固定长度的 VOLE 相关生成器，当发送方种子与初始化查询记录具有至多 L·log₂q − 1 比特且可高效解码的编码（对应 L 个输出）时，此类构造是不可能的。在任意带单位元的非零有限结合环 R 上，判别准则由支撑集大小转变为一种覆盖条件：由 PRF 构造高效 VOLE-PCF 存在，当且仅当存在一个无预言机（oracle-free）的均匀概率多项式时间（PPT）算法，能够输出预测值 (g, z) ∈ R²，且这些满足 xg = z 的匹配在 x 独立取值时以压倒性概率生成加法群 (R, +)。对于均匀分布于 R 的 x，该条件可归约为某个最小覆盖参数的最终多项式有界性，从而给出不依赖分解的构造。必要性结果可推广到单向函数与倍增伪随机生成器（doubling PRG），其归约是逐参数的、且在各种实现下对查询有界但局部无界的区分器保持一致。作者进一步表明，尽管相对于一个随机保长函数以及相对于 TQBF，PRF 几乎必然存在，但均匀 PPT 的 VOLE-PCF 仍然需要多项式规模、可能非均匀的、满足覆盖性质的列表。

---

## 401. DiTQ: Timestep-Aware Rotation-Efficient Diffusion Transformers Quantization

**arXiv ID:** 2612.46383 | [PDF](https://arxiv.org/pdf/2612.46383v1)

**作者:** Guanru Wang `[一作]` (Wuhan University), Gui-Song Xia `[通讯]` (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Compression` `Generation` `Transformer` `Diffusion model` `Image`

本研究针对扩散Transformer（DiT）的计算与显存挑战，提出了训练后量化（PTQ）方案，并指出将现有的分组量化或基于旋转的PTQ方法应用于DiT模型时面临的两个关键障碍：激活值与离群值的分布随时间步变化显著，以及自适应归一化层（adaLN）的条件输入使得离线旋转与权重吸收无法实现，因为adaLN参数必须在线计算。为解决这些问题，作者提出了DiTQ——一个时间步感知且旋转高效的量化框架，其通过将通道划分为若干组来实施分组量化。针对分布随时间步变化的问题，该框架采用时间步感知的重排序分组（TAG）策略，构建依赖于时间步的分组以实现动态分组量化；同时采用动态规模部分旋转（DSPR）方法，对选定的离群值组施加局部旋转，以应对adaLN带来的约束。实验结果表明，在ImageNet 256×256、100步去噪、W4A4量化设置下，DiTQ在DiT-XL/2上将FID较基线提升了2.42点，且在线旋转计算开销仅为完整旋转的2.39%。大量实验进一步验证了该框架的有效性与泛化能力。

---

## 402. Steering or Storing? Hijacking Latent Thoughts to Test How We Interpret Them

**arXiv ID:** 2612.46372 | [PDF](https://arxiv.org/pdf/2612.46372v1)

**作者:** Matan Ashuach `[一作]` (Technion – Israel Institute of Technology), Stefano Recanatesi `[通讯]` (Technion – Israel Institute of Technology)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Adversarial Attack` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

分布式对齐搜索（DAS）是一种主流的可解释性方法，它识别隐藏状态中的子空间，并通过在输入之间交换子空间内容、检验模型输出是否按预期变化来加以验证；然而，一个仅仅起到引导答案作用的子空间，与一个真正存储了被读取的中间值的子空间，同样都能通过这一检验。为了将"控制"与"取值"区分开来，作者采用了两个彼此从不相同互动的独立流程：一是对抗攻击，它在从不查看子空间的情况下寻找能产生指定答案的最小编辑；二是值迁移测试，它把子空间内容迁移到无关问题上，以检验模型是否真正对其进行了运算。在三个以隐藏状态进行推理的小型模型上，攻击将 1.8–3.6 倍于同等敏感度方向上的编辑量施加到 DAS 子空间中，并且在该子空间所需的编辑幅度更小，这证实了该子空间对答案的控制作用是真实存在的。然而，这种值往往能在 GPT-2 Coconut 中迁移，而在另外两个模型中却很少如此；在这些模型中，攻击的这种偏好性在针对错误答案重新训练 DAS 后大体上仍然保留，这表明两个独立运行的流程可能会共同收敛到一个很少真正承载被读取值的子空间上。

---

## 403. Demystifying Maximum Attention-Logit Dynamics in Muon Training

**arXiv ID:** 2612.46356 | [PDF](https://arxiv.org/pdf/2612.46356v1)

**作者:** Tianyu Ruan `[一作]` (University of Chinese Academy of Sciences), Shihua Zhang `[通讯]` (University of Chinese Academy of Sciences)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

Muon 因其高效性而被广泛用于语言模型训练，但其导致训练后期注意力 logit 过度增长的原因此前并不清楚。本工作系统研究了 Muon 训练过程中最大注意力 logit 的动力学行为。通过比较不同的注意力实现方式和数值精度，作者表明这种后期的过度增长仅在使用 BF16 精度下的 FlashAttention 时出现，说明其源于数值误差而非优化器设计本身。在早期的短暂瞬态之后，由此产生的梯度误差持续呈现为秩一（rank-one）形式，具有稳定的方向和一致的符号，使其得以相干地累积而非相互抵消，从而产生具有结构化高 logit 的注意力头。通过分析一个带有加性秩一梯度误差的代表性检索任务，作者证明精度所致的 logit 差距在训练早期可忽略不计，但在后期变得占主导地位，从而将这些误差与所观察到的两阶段 logit 增长模式直接联系起来。他们进一步识别出 FlashAttention 中最容易导致这种增长的那些中间量，并通过选择性地提高其精度来缓解该问题；实验表明，相对于现有方法，这些干预措施在训练性能与 logit 幅度之间形成了一种新的权衡。

---

## 404. NAJD: A Parameter-Efficient End-to-End Speech-to-Speech Assistant for Gulf Arabic with a Focus on Najdi

**arXiv ID:** 2612.46332 | [PDF](https://arxiv.org/pdf/2612.46332v1)

**作者:** Jumana Alsubhi `[一作]` (Naseej Technical Company), Ahmad Shabana `[通讯]` (Naseej Technical Company)

**关键词:** `Computation and Language` `Generation` `Computational Efficiency` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Audio` `Text` `Multimodality`

端到端口语模型推动了语音理解与生成技术的发展，但海湾阿拉伯语方言在研究中仍鲜有涉及。本文提出了NAJD（Najdi Audio for Joint Dialogue，纳吉迪语音联合对话），这是一个面向海湾阿拉伯语、参数高效的端到端语音到语音助手，重点关注纳吉迪方言，即沙特阿拉伯中部的方言。该研究将一个已公开发布的二十亿参数音频语言模型扩展为能够聆听问题、以纳吉迪语文本作答并朗读答案的系统，同时保持语言模型冻结不变；仅训练2410万个参数（约占语言模型规模的1.4%）用于聆听与作答，而语音部分则单独训练，仅在文本答案生成后激活，且不改动文本内容。通过使用冻结的阿拉伯语自监督编码器配合小型适配器、在冻结语言模型上施加低秩适配器以及额外的训练语音，系统在留出纳吉迪语音测试集上将字符错误率（CER）从64.0%降至7.7%，在六个受测系统中位列第二低。利用合成对话进行训练，使仅仅重复问题的回复比例从85%降至最多2%。语音合成模块（talker）在留出文本上的字符错误率为3.5%（由聆听模型测得）和4.1%（由Whisper large-v3测得）；作者还证明标准偏好优化在小型语音合成模块上会失效，并提出了一种带保护机制的版本，其字符错误率约低5个百分点。在500个纳吉迪语口语问题上，该系统正确回答率为26.6%，而已发布模型仅为1.2%；两位母语者对30条口语答案的清晰度评分为5分制中的3.7分。

---

## 405. Towards Green JPEG AI Decoding via Dual-Stage Mixed-Norm Clipping

**arXiv ID:** 2612.46319 | [PDF](https://arxiv.org/pdf/2612.46319v1)

**作者:** Michel Barlaud `[一作]` `[通讯]`, Michel Barlaud

**关键词:** `Artificial Intelligence` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Image`

本文提出了一种双阶段变分框架，用于对预训练的JPEG AI解码器进行结构化稀疏化，整个过程无需重新训练，也无需修改已编码的比特流。两个阶段均被建模为凸优化问题，即在逐列ℓ∞约束下最小化Frobenius距离，其自适应阈值由向ℓ1球的欧几里得投影确定。第一阶段引入因子化径向混合范数裁剪（F-MNC），该方法通过引入径向约束来保持查询—键贡献的秩一结构，并具有闭式解；当采用线性时间的ℓ1投影时，其精确的因子化实现可将裁剪复杂度从O(c²n)降至O(cn)；同时还提出了一种保持混合范数的重缩放方法，其Frobenius近似误差一致有界。第二阶段通过闭式的逐元素裁剪在注意力矩阵中诱导结构化列稀疏性，且两个阶段均可使用紧凑的稠密矩阵乘法实现，无需专门的稀疏算子。在Kodak数据集上的实验表明，在五个预训练的JPEG AI工作点上，结构化注意力MACC的降低幅度为36.21%至48.18%，平均PSNR损失低于0.55 dB，且无需针对特定码率进行重新校准。

---

## 406. Concentration Beyond Low-Price Opportunities: Evidence and Mitigation of LLM Agent-Induced EV Charging Co-Starting

**arXiv ID:** 2612.46279 | [PDF](https://arxiv.org/pdf/2612.46279v1)

**作者:** Yulin Song `[一作]` (Shenzhen Loop Area Institute), Jianwei Huang `[通讯]` (Shenzhen Loop Area Institute)

**关键词:** `Artificial Intelligence` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Sequential` `Tabular`

电动汽车充电的"共同启动"现象——即多个家庭在较短时间窗口内同时开始充电——会给电网造成负荷集中，本研究考察基于大语言模型（LLM）的调度智能体是否会将其放大到超出仅由共享低价信号本身所导致的集中程度。通过对四个家庭共312项任务的回放实验，作者发现LLM智能体确实会加剧共同启动，并识别出一次性选择行为以及候选启动时间呈现给智能体的顺序，即使在成本相同的选项之间也会影响其选择。为此，论文提出了一种两阶段缓解方法：首先，每个家庭独立地对AI智能体的输入候选顺序进行随机打乱，以分散初始启动时间；其次，由一个中央协调器应用最小费用流，在遵守电价预算和各时段启动数量限制的前提下，化解同一备选时段上的冲突，并找出需要改动的最少提案。作者报告称，在从原始的顺序等待/启动回放转为经独立打乱与中央调整后的最终调度方案时，共同启动率从Qwen的58.25%降至11.99%，从Gemma的55.34%降至16.41%。代码已公开发布。

---

## 407. Cross-Patient Concept Views for Surgical Vision Encode

**arXiv ID:** 2612.46327 | [PDF](https://arxiv.org/pdf/2612.46327v1)

**作者:** Jiajun Cheng `[一作]` (Arizona State University), Shan Lin `[通讯]` (Arizona State University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Classification` `Explainability and Interpretability` `Robotic Intelligence` `Contrastive Learning` `Auto Encoder` `Video` `Biomedical Data` `Benchmark`

手术视觉编码器通常通过自监督预训练或对手术讲座的旁白描述进行预训练，并在来自众多患者的标注基准上进行评估——此时只需特征中包含所需信息即可；但当标注仅来自少数患者时，这些信息还必须易于读出。作者利用概念偏好度量 W 分析了 11 种编码器特征中哪类信息占据主导：即一个视频片段是更接近另一位患者身上的同一手术概念，还是更接近同一位患者身上的不同概念。在四个基准上，患者身份在 44 个"编码器—基准"组合中有 39 个胜出，而标准探针方法无法揭示这一现象。为解决该问题，作者提出跨患者概念视图（CPV）：以 JEPA 目标微调预训练编码器，输入为共享同一手术概念的视频片段对，这些概念由手术视频的旁白文本选定，但片段取自不同视频和不同上传者，且编码器全程不接触文本。对于 11 种编码器中的三种手术自监督编码器，CPV 在全部四个基准上均提升了 W，并分别在 11 项官方指标中的 8 项、11 项和 10 项上取得改进；在标注仅来自一至八位患者的设置下，CPV 在 72 个情形（三种编码器 × 六项指标 × 四种标注预算）中有 67 个优于其起始编码器。将相同片段与其字幕对齐的成效较少（56 个情形），而在两项旁白几乎从未提及其标注的指标上，CPV 在每种编码器的 10 次比较（两项指标 × 五种标注预算）中分别有 10 次、9 次和 10 次优于对齐方法，表明 CPV 保留了基于字幕对齐所丢失的信息。

---

## 408. Towards Socially Optimal Distributed Leader Election and Team Formation

**arXiv ID:** 2612.46320 | [PDF](https://arxiv.org/pdf/2612.46320v1)

**作者:** Amitabh Trehan `[一作]` (Durham University), Shreyas Pai `[通讯]` (Indian Institute of Technology Madras)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization`

本文研究了理性拥挤团（Congested Clique）模型中的分布式领导者选举与团队形成问题，其中各节点为具有私有估值且自私的智能体，若偏离协议能带来更优结果，则可能偏离协议。作者将该模型扩展为允许节点之间进行可选的货币转移，并聚焦于最大化社会福利目标，在领导者选举场景下，该目标等价于选出私有估值最高的节点。他们给出了一个算法，以概率 1−1/n 选出估值最高的节点，以概率 1/n 选出估值次高的节点。该问题被进一步推广到团队形成场景，即必须选出固定常数大小 L>1 的团队以最大化其成员估值之和；此外还考虑了一种阈值变体，其中只有当所选团队的总估值达到或超过阈值 T 时，团队成员才能获得效用。针对这两种团队形成变体，作者提出了均匀随机选择协议和受 Green-Laffont（GL）机制启发的协议，并对两种方法所实现的社会福利进行了比较。

---

## 409. Clarify Before You Edit: Resolving Ambiguity in Intent-Aligned Image Editing

**arXiv ID:** 2612.46362 | [PDF](https://arxiv.org/pdf/2612.46362v1)

**作者:** Anya Ji `[一作]` (University of California, Berkeley), Luis Figueroa `[通讯]` (Adobe Research)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本工作研究了指令引导图像编辑中用户请求描述不充分的问题——在此类任务中，编辑模型不得不做出可能与用户意图不符的假设。作者提出了ClearEdit数据集，其中包含31,869条澄清问题，覆盖9,846个图像编辑任务；该数据集的构建方式是：针对同一请求比较五个图像编辑模型生成的编辑结果，并利用它们之间出现的分歧来识别可能需要澄清的未明确决策。基于ClearEdit，作者训练了ClarA——一个用于图像编辑的主动澄清智能体，采用监督微调与基于GRPO的强化学习相结合的方法。ClarA在澄清问题生成上取得了0.74的F1分数，显著优于六个先进视觉-语言模型0.43的平均水平；同时它学会了区分模糊请求与完全明确的请求，对96%的模糊请求提出澄清问题，而对完全明确的请求仅14%的情况下提问。当将ClarA的澄清结果纳入编辑流程后，下游图像编辑与潜在用户意图的对齐率达到83%，而无澄清时仅为57%，表明主动澄清能够有效提升图像编辑中的意图对齐效果。

---

## 410. Learning ReLU Networks with Few Negative Output Weights in Polynomial Time

**arXiv ID:** 2612.46329 | [PDF](https://arxiv.org/pdf/2612.46329v1)

**作者:** Zhengyang Liu `[一作]` (Beijing Institute of Technology), Yonglei Yan `[通讯]` (Beijing Institute of Technology)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency`

本文研究了在如下假设下学习任意宽度 ReLU 网络的问题：在标准高斯输入上可获得精确标签、仅含单个无偏置隐藏层、隐藏方向为单位范数、且输出权重的绝对值之和不超过 1，其中网络至多有 r 个取负值的输出权重。对于任意固定的 r，作者给出了一个多项式时间学习算法，该算法在固定置信度下达到均方误差 ε，运行时间为 2^{O((r+1)^3)} (2/ε)^{O((r+1)^2)} poly(d, k)，其中 d 为输入维度，k 为网络宽度。该算法的一个关键性质是，归约到学习一个至多含 r 个投影的函数时，d 和 k 的指数与 r 无关，这意味着对维度和宽度的多项式依赖不会随 r 的增大而恶化。

---

## 411. Game-Guided Distributional Reinforcement Learning With Asymmetric Speed Capping for Vehicle-Pedestrian Interaction

**arXiv ID:** 2612.46303 | [PDF](https://arxiv.org/pdf/2612.46303v1)

**作者:** Dongang Liu `[一作]` (Shanghai Jiao Tong University), Chuan Hu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Autonomous Driving` `Reinforcement Learning from Human Feedback` `Safty and Privacy` `Optimization` `Robotic Intelligence` `Reinforcement Learning`

本文研究的问题是无信号灯人行横道处的自动驾驶车辆速度选择：先行通过与让行均可能是安全的，而中间速度却存在冲突风险；在此类场景中，基于模型的动作掩码在模型失配条件下，叠加持续对"被阻挡提案"结果进行删失的训练过滤器，会削弱下尾评论家（critic）的学习。作者提出一种先验引导的分位数回归软行动者-评论家控制器，采用非对称速度封顶机制：仅向下调整的标量上限在封顶探索阶段被解除，在部署时恢复。一种以信念为条件的有界理性博弈在解耦推演上联合生成插值得到的速度上限与细网格软先验；双分位数评论家学习暴露出的回报分布，而存储的先验则锚定一个按条件风险价值（CVaR）对速度进行排序的分类行动者。理论分析证明了固定策略下的压缩性，给出了分位数平均软评估中单次回传下尾乐观性的界，并将超额模型风险分解为上限插值项与低于上限的排序项。在CARLA的六个评测套件中，该控制器在主评测中通过了所有无障碍人行横道，在名义场景下以约24毫秒的每次决策耗时，在对比的学习型控制器中取得了最低的总体失败率（2.07%）和最高效用；在共享同一速度上限的条件下，它在效用方面显著优于离散软行动者-评论家和安全强化学习基线，失败次数显著少于离散软行动者-评论家，同时在碰撞与效用方面与在线博弈规划器相当，且超时次数少于细粒度规划器。

---

## 412. Optimal Cyclic Patrols for Min-Max Latency

**arXiv ID:** 2612.46326 | [PDF](https://arxiv.org/pdf/2612.46326v1)

**作者:** Li-Hsuan Chen `[一作]` (National Chung Cheng University), Peter Rossmanith `[通讯]` (RWTH Aachen University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Robotic Intelligence` `Graph`

本文研究了机器人能否通过在时间上变换其巡逻路径来降低任意站点两次访问之间的最长等待时间，具体针对最小化最大延迟（min-max latency）的最优循环巡逻问题。作者证明了 Afshani 等人提出的循环性猜想，表明在有限度量空间中，对于任意数量的相同机器人，最优巡逻方案总可以组织为若干固定编队，每个编队反复沿其所属站点的一个最短巡回路线行进，且编队内的机器人等间隔分布并沿同一方向移动。该证明基于最近一次记录访问时刻选取子轨迹来构造一条闭合行走路径，并通过回溯一段时长为 L/2 的子轨迹，或在重新访问的站点处将 m 段子轨迹拼接起来，从而得到一条长度不超过 mL 时间单位的闭合行走路径；当 m 个机器人沿该路径等间隔分布时，即可保证每个站点每 L 个时间单位至少被访问一次。本文证明，若 k 个机器人在 [0, (1+k/2)L] 内每一个长度为 L 的闭窗口中都访问了所有站点，则使用 k 个机器人的循环巡逻方案可以无限期地满足相同的时限要求，且该界即使在直线上也是紧的。对于测地空间中的紧集，有限采样点即可确定最优延迟，且当最优值有限时，闭合曲线上等间隔的编队即可达到该最优值。作者还证明，即使限定在最大度数为三、树宽至多为四的平面图上，且边长为正整数、时限以二进制给出时，两个机器人的可行性问题仍是 NP 完全的；而对于有理距离的情形，子集卷积可给出一个精确算法，其运行时间为 2^n 乘以输入规模的某个多项式。此外，本文还将已有的循环巡回与扫描覆盖的近似算法推广到无限制巡逻情形；正如 Afshani 等人所指出的，当机器人数量和空间维数固定时，循环性可为欧氏空间中的巡逻问题带来一个多项式时间近似格式（PTAS）。

---

## 413. Finding Errors Is Not Enough: Auditing Repair Opportunities in Continuous Korean Sign Language Interfaces

**arXiv ID:** 2612.46305 | [PDF](https://arxiv.org/pdf/2612.46305v1)

**作者:** Junghyun Lee `[一作]` (Ewha Womans University), Junhyug Noh `[通讯]` (Ewha Womans University)

**关键词:** `Human-Computer Interaction` `Recognition` `Explainability and Interpretability` `Video` `Sequential`

本文以回顾性方式审计了会话修复循环（Conversational Repair Loop, CRL）中的修复机会，该系统是一个用于复核连续韩国手语（KSL）识别结果的原型，研究旨在考察基于置信度的澄清策略（即标记不确定的预测）是否真能使用户通过界面纠正错误。在56个视频片段上，在每片段最多提问两个问题的限制下，基于置信度的选择捕获了23.0%的错误预测，与受提案约束的错误选择理想上界（23.7%）十分接近，表明选择机制本身已接近最优。然而，审计揭示出错误检测与可执行修复之间存在显著落差：在140个错误词 gloss 预测中，仅有34个在所展示的五个候选中包含正确的参考标签；在87个漏检手语中，有37个不存在任何重叠的预测片段，因而无法通过界面基于候选的机制加以纠正。在理想化的用户响应下，仅依赖候选选择时，置信度选择所促成的修正可将词 gloss 的F1从22.5提升至24.9，而当允许输入拼写标签时则可达32.2，凸显出修正模态受限所构成的瓶颈。进一步的手部感知分析显示，单流式评估目标排除了与许多明显的插入错误以及双手同时进行的非优势手手势相重叠的标注，这表明评估范围本身即限定了何种错误可被视为可纠正的错误。作者据此认为，对手语界面中的澄清机制进行评估应沿多个维度展开——提问预算、时间覆盖范围、可用的修正操作以及标注范围——而不应仅依据错误选择，并明确指出本文并未声称任何人工修正效果或沟通收益。

---

## 414. Robota-PD: Compressing Reasoning and Accelerating Training in Robot-Use Agents via Privileged Distillation

**arXiv ID:** 2612.46308 | [PDF](https://arxiv.org/pdf/2612.46308v1)

**作者:** Peiran Wu `[一作]`, Han Cai `[通讯]`

**关键词:** `Robotics` `Compression` `Computational Efficiency` `Knowledge Distillation` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Vision Language Model` `Reinforcement Learning` `Agentic AI` `Chain-of-Thought` `Image` `Multimodality`

在控制回路中嵌入视觉语言模型的机器人智能体会因冗长的思维链而导致每步推理缓慢，并且强化学习的成本高昂。为同时解决这两个问题，本文提出了 Robota-PD，一种在纯强化学习框架内运行的特权蒸馏方法：学生模型与来自同一视觉语言模型家族的冻结教师模型共享相同的观测状态，但教师被授予某种特权——要么是更高的推理投入，要么是访问仿真器的真值信息——并且仅通过奖励和优势函数来影响学生模型。在用于压缩已有智能体推理过程的 Robota-PD-Fast 变体中，低推理投入下的成功率在 LIBERO 上从 13.3% 提升至 46.3%，在零样本 RoboDojo 上从 17.7% 提升至 29.3%，同时每轮使用的思维 token 数量减少了 2.5–2.7 倍。Robota-PD-Lite 变体则通过显式的感知模块，仅使用 RGB 观测从头训练一个新的智能体，在 4k+ GPU 小时的训练量下于 LIBERO 三套基准上达到 72.7%，而经过强化学习训练的智能体 PEAR 需要 13k+ GPU 小时才能达到 73.6%；在全部四套基准上，前者以 6k+ GPU 小时取得 71.3%，而 PEAR 需要 20k+ GPU 小时才能达到 74.4%。此外，Robota-PD-Lite 将 PEAR 在真实图像上的 3D 定位误差从 3.30 厘米降至 2.85 厘米，并保留了基础模型的通用能力，表明特权蒸馏能够在保持有竞争力的任务性能的同时大幅降低训练成本。

---

## 415. HandVista: Scaling and Diversifying 3D Hand Pose Data through Rendering-Conditioned Image Generation

**arXiv ID:** 2612.46295 | [PDF](https://arxiv.org/pdf/2612.46295v1)

**作者:** Jinglei Zhang `[一作]` (Shanghai Jiao Tong University), Chao Ma `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Data Synthesis` `Data-Centric Learning` `Generation` `Prompt Engineering` `Image` `Mesh` `Benchmark`

单目三维手部姿态估计受限于可用训练数据的规模与多样性，而传统的基于图形学的渲染流程往往仅使用有限的HDR背景、居中构图的手部配置，且只包含手部或手加手臂，从而限制了视觉与透视的多样性。为解决这一问题，作者提出了HandVista——一个通过几何保持的渲染与生成流程构建的大规模合成人手数据集：从现有数据集和生成式姿态模型获取手部姿态作为起点，在多样化的虚拟相机设置下渲染带纹理的网格，并采用全身渲染以捕捉真实的自遮挡与人体背景，随后利用由结构化提示词引导的大型图像生成模型将渲染结果转化为逼真的照片级图像，同时保持手部几何结构；几何保真度通过基于渲染的外观控制、几何约束提示以及几何一致性过滤加以维持。最终构建的数据集包含约930万张图像，涵盖孤立手部、手物交互、第三人称视角和第一人称视角等场景，并提供了精确的MANO、关键点、网格和相机标注。作者进一步改进了WiLoR模型，引入了相机条件输入以及基于真实相机内参的全图透视投影。实验表明，随着HandVista规模的增大，性能持续提升，而使用完整数据集训练在FreiHAND和HO-3D两个基准上均取得了当前最优的结果。

---

## 416. Data Poisoning That Accelerates Hardware Fatigue in Data-Centric Robot Learning

**arXiv ID:** 2612.46278 | [PDF](https://arxiv.org/pdf/2612.46278v1)

**作者:** Jian Kim `[一作]`, Kimin Lee `[通讯]`

**关键词:** `Robotics` `Adversarial Attack` `Safty and Privacy` `Data-Centric Learning` `Robotic Intelligence` `Sequential`

从多样化来源汇集大规模示教数据的机器人学习流程，通常仅依据任务是否成功来验证和筛选示教数据，从而忽视了那些物理代价高昂的执行模式所带来的隐性硬件负担。为研究这一安全盲区，作者提出了"疲劳注入"（Fatigue Injection）方法，这是一种诊断性的数据投毒手段，在数据收集阶段将小幅度的结构化扰动嵌入到成功的示教中，其攻击目标特指物理执行代价而非任务行为本身。由此产生的负担通过两种硬件感知指标进行量化：累积疲劳损伤和运行能耗。在仿真和真实世界操作任务中，基于投毒数据训练的策略所取得的成功率与干净基线相当，但其累积疲劳损伤和能耗成本却显著更高，在保持相同成功率的情况下，疲劳损伤超过干净策略的100倍。该效应在部分投毒条件下以及在不同策略架构中均持续存在，且仅能被推理阶段的简单平滑处理部分缓解，也仅能被通用数据检查基线部分检测。这些发现表明，仅以任务成功率作为质量门槛不足以保障机器人学习的安全性，这促使我们对示教数据中执行层面的动力学和物理负担进行硬件感知的审计，以支持安全的真实世界部署。

---

## 417. A Unified Framework for Node, Edge, Directed and Spatial Network Dismantling

**arXiv ID:** 2612.46288 | [PDF](https://arxiv.org/pdf/2612.46288v1)

**作者:** Qian'ang Mao `[一作]` `[通讯]` (Nanjing University), Qian'ang Mao (Nanjing University)

**关键词:** `Social and Information Networks` `Optimization` `Benchmark` `Graph`

网络拆解问题——即识别出最有效的节点或边集合以将网络分割为碎片——在二十多年间已碎片化为众多变体，分别针对顶点、边、有向可达性、空间区域或k-核，每种变体都有各自的目标函数与评分准则。为应对这种碎片化，作者提出了network-dismantling这一统一的Python框架，其中拆解目标被作为模块化组件处理，每个实验均由一个选择器、一个移除算子和评估器构成，从而使来自44篇论文的57种方法、涵盖14个目标族，能够共享同一接口并在任何兼容目标下进行评分。该框架的实现已与原论文报告的数值进行了验证，336项测量中有324项在单侧容差范围内吻合；在一篇近期综述所用的37个网络上，确定性方法与参考结果的中位偏差不超过0.1%。利用该框架，作者证明关于方法有效性的结论会随目标不同而发生实质性变化：一种为2-核设计的方法在以最大连通分量（LCC）评估时排名接近末尾，但在其自身目标下却位居榜首；在14个有向网络上，将对称化后的图按无向基准来评分会颠倒有向方法的排名；对于边移除，LCC与环秩排名呈反相关。此外，即便是微小的实现差异也可能重排各网络上的排名，而单一的尺寸阈值不匹配就能使同一方法的两种实现之间的表观差异翻倍，这凸显出对拆解方法的任何比较，其意义都仅取决于它所度量的目标以及它所运行的实现。

---

## 418. Deixis: Following Counterfactual Robot Instructions through Two Points

**arXiv ID:** 2612.46275 | [PDF](https://arxiv.org/pdf/2612.46275v1)

**作者:** Zijie Jin `[一作]` (Beijing University of Posts and Telecommunications), Jianguo Qiu `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality` `Benchmark`

在机器人演示数据上微调的视觉-语言-动作模型往往会忽视随附的语言指令，例如在被要求拿起小烤盅时却移动了一个碗。所提出的方法名为 Deixis（指代），它仅通过两个空间点将指令传递给策略：一个经过单独微调的视觉-语言模型（称为指示器，pointer）读取指令与图像，并标出要拾取的物体和放置物体的位置，随后策略在固定提示词下接收以这些点为中心或围绕这些点做掩码处理的图像。在仅改变指令的 LIBERO-CF Spatial 上，相对于使用相同指令微调的同一策略，X-VLA 的成功率从 7% 提升至 53%，π0.5 从 20% 提升至 61%。在 VLABench 上，被抓取的第一个物体更常是指令所指定的物体，但只有 π0.5 在整体上完成了更多任务，而 X-VLA 在原始指令上的成功率有所下降。在保持策略权重不变的情况下，用否定式指令重新训练指示器，可将含两个候选碗的否定指令成功率从约十分之一提高到约十分之八；用翻译后的指令重新训练指示器则提升了中文和德语指令下的成功率。此外，额外读取文字在 LIBERO-CF Spatial 上影响不大，对 X-VLA 处理杂货类物品有帮助，但在否定情形下损害了 π0.5 的表现。

---

## 419. PatentSim: Improving Global Prior-Art Retrieval with Citation-Informed Embeddings

**arXiv ID:** 2612.46361 | [PDF](https://arxiv.org/pdf/2612.46361v1)

**作者:** Sebastian Erhardt `[一作]` `[通讯]`, Sebastian Erhardt

**关键词:** `Information Retrieval` `Retrieval` `Representation Learning` `Transformer` `Large Language Model` `Contrastive Learning` `Text` `Benchmark`

PatentSim 是一个通用的 80 亿参数嵌入模型，通过 LoRA 在英文专利标题和摘要上利用审查员引用的 X 类与 Y 类文献进行适配，并在一个包含 7,420 万个英文专利族的档案库上就全球现有技术检索进行了评估。在一个包含 50 万个专利族的留出基准测试中，紧凑的 1,024 维 PatentSim 向量能够在 90% 的查询中将被引专利族检索至前 22 个结果之内，而性能最强的专用专利编码器则需要 47 个结果才能达到相同的覆盖率。在全球档案库中，PatentSim 在 41.5% 的查询中将被引专利族置于前 20 位，优于公开的 PaECTER 索引（32.2%）和未经调优的 BM25（19.9%）。在独立的 DAPFAM 基准测试中，PatentSim 对被引专利族的排名高于所有外部基线方法，不过 PatEmbed-large 在前 500 个结果内召回的被引专利族更多，表明在更大的截断深度上存在权衡取舍。该基准测试、代码和适配器权重均已公开发布。

---

## 420. Energy-based modelling of a coupled tendon-driven robot finger with locking friction: identification from built-in sensors and prediction of contact behaviour on the Shadow Dexterous Hand

**arXiv ID:** 2612.46347 | [PDF](https://arxiv.org/pdf/2612.46347v1)

**作者:** Rajmeet Singh `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Shahpour Alirezaee `[通讯]` (University of Windsor)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Ordinary Differential Equation` `Time Series` `Physics Related`

本文针对灵巧机械手仿真器通常依赖理想关节驱动器、忽略肌腱传动与干摩擦的问题展开研究，而这些因素对支配缓慢且富含接触的运动会产生关键影响，从而加剧了仿真与实物硬件之间的差距。作者为Shadow灵巧手的肌腱驱动手指构建了一个多域、能量一致的键合图（bond graph）仿真模型，在统一框架内整合了电气驱动、弹性肌腱、连杆动力学、接触与摩擦。其一项重要贡献是提出了一种由标准键合图元件构成的锁止摩擦单元，该单元无需切换逻辑即可复现Dahl摩擦模型，并可在其他键合图模型中复用。该模型使用低成本设备完成参数辨识，并在真实硬件上得到验证，其中包括一种无需重新拟合即可被模型准确预测的接触行为。作者还量化了采用常见理想驱动器简化所带来的代价：当使用该简化时，关节误差达11度，接触力误差达44%。

---

## 421. More Information Can Worsen Alignment in Spectral JEPAs

**arXiv ID:** 2612.46358 | [PDF](https://arxiv.org/pdf/2612.46358v1)

**作者:** Bashar Elnashef `[一作]` (Tel Aviv University), Lior Wolf `[通讯]` (Tel Aviv University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Retrieval` `Explainability and Interpretability` `Contrastive Learning` `Image` `Text` `Multimodality`

本文研究了为何在独立训练的联合嵌入预测架构（JEPAs）中，共享信息并不必然产生对齐的表征。作者借助一个具有精确总体白化的有限谱模型证明，即使在世界规律、目标函数、目标和宽度均保持固定、且两侧信息下界均为零的情况下，暴露一个隐藏的训练残差仍会迫使对齐损失为正，从而确立了更多信息可能恶化对齐这一结论。所采用的信息论最优性和扰动工具均为经典方法，一项有界的陈述层面检索发现各个组成部分均有先例，但此前没有将它们组合成这一特定蕴含关系的陈述；作者还给出了一个用于稳定选择的充分信道条件。在两个合成世界中，五种随机种子的神经实验在修正后的批白化目标下复现了端点反转，但切换族秩判据失效，且软惩罚或固定数据变体未能复现全部端点。对 Flickr30k 和 COCO 的独立比较所度量的是配方可靠性而非理论机制本身：在预注册的 Flickr 开发性研究中，向文本描述中插入一至十六比特的稳定图像身份码会显著降低针对固定图像参考的检索性能，而随机码、常量码和严重乱码则不会，不过所注册的剂量效应和乱码程度排序未能复现。良好视图在默认的 Flickr 队列中表现领先，但在每臂六次运行的 COCO 开发均值中并未领先；在冻结编码器和配对校准的条件下，对已知的同图像描述取平均可提升检索性能。作者指出，这些总体层面的结果并不提供一般的神经收敛保证。

---

## 422. Benchmark Choices Can Reverse Detector Rankings: A Measurement Study of Network Intrusion Detection

**arXiv ID:** 2612.46376 | [PDF](https://arxiv.org/pdf/2612.46376v1)

**作者:** Zeeshan Zulkifl Shah `[一作]` (Macquarie University), Ahmed Salman `[通讯]` (University of Oxford)

**关键词:** `Cryptography and Security` `Classification` `Anomaly Detection` `Safty and Privacy` `Data-Centric Learning` `Hyperparameter Search` `Tabular` `Benchmark`

本研究考察了基准数据集的选择与评估实践如何影响网络入侵检测系统（NIDS）评估结果的可比性，将对基准使用情况的文献分析与在统一化处理的 UNSW-NB15、CSE-CIC-IDS2018 和 ToN-IoT 的 NetFlow 变体上开展的受控实验相结合。在 12,869 篇论文的语料库中，分别约有 19.84%、8.44% 和 7.23% 的论文使用了这三个数据集，但由于证据不完整，若干评估实践难以被精确刻画。尽管这些数据集共享统一的表示形式，分类器仍能以 0.995 的 Macro-F1 值识别出良性流量的来源数据集，这表明仅凭攻击构成无法解释这些基准之间总体分布的差异。当把随机划分流量替换为按时间顺序划分时，逻辑回归与随机森林之间的排序在 CSE-CIC-IDS2018 上发生反转，而在 UNSW-NB15 上影响甚微；CSE 数据集按时间划分的测试集还引入了训练集中不存在的攻击类别。基于验证集的配置搜索在固定阈值为 0.5 时保留了这一排序反转，而由验证集选定的阈值则消除了该反转，但无论采用何种配置，两个模型仍会漏检约 90% 的攻击。研究进一步表明，类别定义、评估的普遍性以及迁移方向等因素也会影响检测器之间的比较，并对 24 篇论文中的结论进行了结构化评估，说明结论的适用范围与支撑证据如何影响解读。作者主张，任何所报告的分数都必须附带说明数据人工构造、总体、任务、评估边界、选择流程、工作点以及类别特异性错误，从而为可解释的 NIDS 比较提供基于证据的论述，而非提出某种通用的检测器或数据集排名。

---

## 423. ColdCast: Building and Operating a Generative Audience Index for Cold-Start Commerce Videos

**arXiv ID:** 2612.46318 | [PDF](https://arxiv.org/pdf/2612.46318v1)

**作者:** Ling Li `[一作]` (ByteDance), Yusi Zhang `[通讯]` (ByteDance)

**关键词:** `Information Retrieval` `Recommendation System` `Retrieval` `Generation` `Transformer` `Large Language Model` `Video` `Text` `Multimodality`

本文研究了电商视频推荐中的冷启动问题，即新视频在获得任何反馈之前必须先触达受众。作者提出了 ColdCast——一个已上线部署的系统，它利用语言模型针对所请求的行为生成受众编码，从而依据视频转录文本、商品详情以及早期交互信号来预测受众；这些预测结果每小时做一次反转（倒排索引），使请求方无需在查询时调用模型即可检索到视频。在一项针对 7,235 个入场时无任何已记录反馈的视频的回放实验中，采用即时索引时，匹配到后续发生点击的受众的视频占比从双塔基线的 0.51% 提升至 ColdCast 的 0.78%；在整个测试集上，在存储量相同的条件下，该生成式方法在点击召回率上领先 0.443 个百分点，但当按受众和小时对齐匹配列表长度后，这一领先优势缩小至 0.210 个百分点。作者还报告，在一项包含一百万条输入、采用即时索引的回放实验中，在每受众限 5 个视频的限制下，竞争视频带来的损失抵消了 71% 的增益，而在每受众限 70 个视频的限制下抵消了 31%，表明竞争效应在更严格的约束下会大幅侵蚀该优势。另一项为期 20 天、评估完整链路（包含两条向量召回通路）的双边实验发现，初始分发中产生成交的视频的七日占比上升了 2.40%，人均商品交易总额上升了 6.25%，但在全部推荐电商视频口径下下降了 0.57%；作者指出，这些相对变化未给出置信区间，也无法单独剥离出该生成式方法自身的贡献。

---

## 424. Resume, Don't Restart: Replanning without Progress Regression in Action-Chunked Robot Policies

**arXiv ID:** 2612.46317 | [PDF](https://arxiv.org/pdf/2612.46317v1)

**作者:** Weijue Bu `[一作]` (Fudan University), Xingjun Ma `[通讯]` (Fudan University)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Vision-Language-Action Model` `Multimodality` `Sequential` `Benchmark`

动作分块（action chunking）是部署学习型视觉运动策略的一种主流范式，机器人会执行一段预测动作序列后再根据新的观测重新规划，但作者识别出一种他们称之为"进度倒退"（progress regression）的现象：在每次切换到新的动作块时，机器人会重复执行此前已下达过的动作。其成因在于物理执行器动力学使观测到的机器人状态滞后于指令状态，因此基于该滞后观测进行重新规划会生成对应于先前已过时状态的动作；该问题即使在推理延迟为零的理想策略下依然存在，并会被实际策略的推理延迟进一步加剧，这意味着短视野重规划——本意在于提升响应性——反而可能损害执行效率与任务成功率，而现有通过降低推理延迟或自适应调整执行时长的方法在很大程度上未能解决进度倒退问题。为克服这一难题，作者提出 ChunkResume，一种无需训练的执行策略，它通过估计当前动作块与下一动作块之间的时间对齐关系，在与当前指令相匹配的动作处恢复新动作块，而非从头开始，从而在动作块切换时保持任务进度。在来自两个基准的七项仿真双臂任务上，ChunkResume 改善了采用 ACT、π₀ 和 π₀.₅ 的短视野重规划效果，并在其中五项任务上以与短视野相当的策略查询频率，达到了接近长视野的运行速度，并在适用的固定时长与自适应执行基线中取得了最高的总体成功率。基于实时分块的 π₀.₅ 真实世界实验进一步表明，ChunkResume 能显著缓解进度倒退并缩短任务完成时间。

---

## 425. HYPER-MACNET: Task-Aware Hypergraphs for Collective Intelligence in Multi-Agent LLMs

**arXiv ID:** 2612.46302 | [PDF](https://arxiv.org/pdf/2612.46302v1)

**作者:** Qihao Huang `[一作]` (Zhejiang University), Shibo He `[通讯]` (Zhejiang University)

**关键词:** `Multiagent Systems` `Optimization` `Computational Efficiency` `Graph Neural Network` `Large Language Model` `Agentic AI` `Text` `Graph` `Benchmark`

当多个大语言模型智能体分别求解一个规划问题的不同部分时，局部可接受的决策在共享约束下可能相互冲突。为解决这一问题，本文提出了 HYPER-MACNET，一个任务感知的超图框架，通过高阶协作来协调智能体的决策：每条可执行的超边将一个子任务与一组智能体、一种协作协议以及一个结构化结果关联起来，而团队成员的构成则单独由一个有向无环图表示，该图刻画了子任务输出之间的依赖关系。在每条超边内部，一个确定性路由器依据子任务选择相应的协作协议；在超边之间，具备前驱感知的冲突一致性检查与共享黑板机制负责传递中间承诺和尚未解决的冲突；任务特定的协作结构在推理阶段构建，无需训练拓扑生成器。在 50 个复杂规划任务上，联合协作取得了 73.3% 的约束满足率，而匹配的两两配对替代方案为 40.7%，相差 32.56 个百分点。在完整的 110 项复杂长时程多任务（CLM）基准测试中，HYPER-MACNET 的平均排名为 1.34，而所评估的最强基线为 3.15；在三个标准基准上，其宏平均得分为 70.35，最强基线为 66.32。在排名前三的归一化折损累计增益上，语言模型排名与人类排名的一致率达到 81.9%。作者将这些结果视为支持在具有耦合约束的推理任务中采用显式群体级协作与依赖感知协调的实证证据。

---

## 426. RadarLRP - Part II: Placement of Passive Reflectors with Multi-Objective Particle Swarm Optimization

**arXiv ID:** 2612.46452 | [PDF](https://arxiv.org/pdf/2612.46452v1)

**作者:** Sven Hinderer `[一作]` (University of Stuttgart), Bin Yang `[通讯]` (University of Stuttgart)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Simultaneous Localization and Mapping`

RadarLRP是一种面向自主移动机器人的室内自定位系统，它使用单通道线性调频序列雷达传感器，并将天花板上的无源雷达反射器作为已知位置参考，称为局部参考点。本文（两部分中的第一部分）介绍了系统总体架构、雷达信号处理，以及基于光线追踪仿真雷达信号和真实雷达信号的定位实验。第二部分讨论这些局部参考点的布置问题，它直接影响机器人的定位质量。由于无源反射器不可靠，在不同位置可能产生模糊的测量结果，因此对于给定数量的反射器，最优布置必须同时最小化全局定位模糊性并最大化局部跟踪精度，而这两个目标相互冲突。安装与覆盖约束进一步加剧了问题的复杂性，该问题被建模为反射器数量可变的多目标约束优化问题。为解决该问题，作者提出了一种粒子群优化算法，它在已有的多目标粒子群优化器基础上引入了用于增减局部参考点的变异操作、排列不变的速度更新，以及一种将不可行布置投影到可行布置的受物理启发的过程。作者在三个形状简单、尺寸各异的房间中对该方法进行了测试，结果表明其找到的布置方案优于穷举随机布置。利用光线追踪仿真的雷达信号以及第一部分中的定位框架，作者验证了最优反射器布置往往能带来更好的定位效果。

---

## 427. Augmented Satellite Image Change Detection with Disentangled Invertible Networks

**arXiv ID:** 2612.46438 | [PDF](https://arxiv.org/pdf/2612.46438v1)

**作者:** Hichem Sahbi `[一作]` `[通讯]` (Sorbonne University), Hichem Sahbi (Sorbonne University)

**关键词:** `Computer Vision and Pattern Recognition` `Data Synthesis` `Data-Centric Learning` `Adversarial Attack` `Representation Learning` `Segmentation` `Convolutional Neural Network` `Flow-based Model` `Generative Adversarial Network` `Image`

本文提出了一种基于解耦可逆神经网络的高分辨率卫星影像变化检测标签高效数据增强框架。该方法将双时相影像从环境输入空间投影到一个结构化的潜在空间，该空间被分解为三个子空间：相关变化、无关变化和不变场景内容。利用精确的可逆性和因果条件机制，在保持场景内容不变的前提下，于变化子空间内应用两种增强算子：一种是通过对抗扰动合成困难样本以完善变化检测判据，另一种是交叉互换操作，即在样本之间交换不变场景表征，从而将已观测到的变化迁移到新的双时相场景中。增强后的潜在表征被映射回环境空间，在不引入额外标注的情况下丰富了训练分布。在具有挑战性的变化检测数据上的实验表明，该方法优于基线方法及相关方法。

---

## 428. When Mismatches Overlap: Concurrent Verification for Speculative Decoding

**arXiv ID:** 2612.46503 | [PDF](https://arxiv.org/pdf/2612.46503v1)

**作者:** Zhenzhen Shen `[一作]` (Hunan University), Peng Sun `[通讯]` (Hunan University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

推测解码通过在目标模型的单次前向传播中同时验证多个草稿词元来加速大语言模型推理，但严格验证机制在遇到首个不匹配时便会丢弃所有剩余草稿词元，尽管目标模型实际上已经计算出了后续位置的预测结果。延迟验证方法通过在首次不匹配之后继续验证并依据后续目标模型输出加以裁决，缓解了这种浪费；然而当多个不匹配同时出现时，现有方法仅处理最早的那个待决不匹配，将后续不匹配视为拒绝而非独立的验证决策，从而限制了草稿的复用。作者提出了PEND——一种并发验证器，它为每个待决不匹配维护独立状态，同时在它们之间共享后续的目标模型预测，依据相对于目标模型的支持度调整证据要求，按目标模型置信度对后续观测进行加权，并在所有待决不匹配均被裁决后才提交一段草稿。PEND仅利用当前验证轮次中已缓存的目标模型输出，在两个模型系列和四个基准测试上，相较原始推测解码将吞吐量提升了46.6%–70.3%（在所有评测设置中平均提升57.2%），同时使任务质量保持接近严格验证的水平，并取得了优于近期延迟验证基线的质量—效率折衷表现。

---

## 429. Anonymous Authorization and Multilevel Delegation for Autonomous Agents

**arXiv ID:** 2612.46407 | [PDF](https://arxiv.org/pdf/2612.46407v1)

**作者:** Zhi Lu `[一作]` (National University of Singapore), Da Kuang `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Agentic AI`

本文研究了自主智能体的匿名多级委托问题：智能体只能授予自身所拥有的权限，并需在委托分支之间保持共享预算守恒，同时由一个独立服务验证先前授予、检查委托范围与预算分配，并将已验证的属性绑定到新授予上，而无需获知余额或权限。所提出的系统 AnonDel 利用与持有者绑定的盲签名票据支持匿名多级委托，其中委托与消费均复用输入票据的已认证界限。主要技术贡献包括：将不同凭证族中的隐藏属性连接至同一承诺的凭证承诺链接机制，以及无需额外电路约束或链接证明即可将已有承诺绑定到 Groth16 witness 的算术承诺链接技术。对于每一次预算拆分，联合提取可产生一个与已签名属性相匹配、并能同时打开两个输出承诺的 witness，服务据此可盲签发两张可独立使用的票据。作者建立了一个秩判据，用于确定排除相互抵消的承诺变化所需的最少额外标量线性条件数量，并证明在完成联合投影后，其委托电路在每次拆分上恰好达到该最小值一，且不引入额外约束或私有中间变量。作者在代数群模型与随机预言模型下，基于 q-离散对数假设证明了联合知识可靠性，并在明确的泄露画像下建立了授权完整性、预算守恒性与隐私性。在性能方面，在 BN254 上，AnonDel 相比 Zero-Knowledge Mandates 将委托链的总在线时间降低了 83.0%–85.2%；在 BLS24-509 上，相比作者自建的 LegoGro16 基线，其在线属性链接时间降低了 66.6%–72.0%。

---

## 430. OmniNWM-fast: Real-Time Interactive 4D World Modeling for Autonomous Driving

**arXiv ID:** 2612.46525 | [PDF](https://arxiv.org/pdf/2612.46525v1)

**作者:** Bohan Li `[一作]` (Eastern Institute of Technology), Wenjun Zeng `[通讯]` (Eastern Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Autonomous Driving` `Computational Efficiency` `Knowledge Distillation` `Depth Estimation` `Data Synthesis` `Segmentation` `Convolutional Neural Network` `Transformer` `Diffusion model` `Gaussian Splatting` `World Model` `Image` `Video` `Multimodality` `Point Cloud`

现有的驾驶世界模型通常沿单一自车轨迹生成视频，将场景演化与观察者视角相耦合。OmniNWM-fast 是一个实时交互式 4D 驾驶世界模型，统一了动作控制的因果生成、在线 4D 场景重建与轻量级 3D 传感器预测。在 OmniNWM 的多模态联合潜空间和规范 Plücker 射线图的基础上，作者将 50 步的双向生成器蒸馏为带有滚动键值缓存的少步因果模型，并采用分阶段蒸馏来抑制跨模态的长时程漂移。为在提升 RGB 图像清晰度的同时保持度量深度与语义对齐，他们引入了几何保护的 Fréchet 距离校准方法，使用冻结的 ConvNeXt 特征和非对称梯度投影。每个解码帧都会更新一个四层 4D 高斯场景，无需逐场景优化，而将场景时间与观察位姿解耦则支持连续的离轨导航和冻结时刻检视。单次通过的细化器利用过去的观测实时填补遮挡暴露区域，联合传感器头则通过共享编码器和自车运动对齐的历史信息预测 3D 语义占据与激光雷达回波。在 nuScenes 上，该无地图系统在 8 块 H100 GPU 上以四步采样实现 19.2 FPS、两步采样实现 31.5 FPS 的 RGB 流式生成，长时程推演的 FVD 相比以 HD 地图为条件的 OmniDreams 降低了 70.3%，前向视锥占据 IoU 达到 OmniDreams（搭配单目深度与语义预测器）的 1.78 倍，前向激光雷达距离召回率则为其两倍。在单块 GPU 上，它可以以 29 Hz 渲染细化视图，并以 90.6 Hz 预测联合传感器输出，同时零样本迁移至未见过的 nuPlan 相机装置。

---

## 431. DCR-360: Geometry-Aware and Transferable Correction for Compressed Omnidirectional Super-Resolution

**arXiv ID:** 2612.46459 | [PDF](https://arxiv.org/pdf/2612.46459v1)

**作者:** Jintong Hu `[一作]` (Insta360 Research), Guo Wang `[通讯]` (Insta360 Research)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Restoration` `Computational Efficiency` `Transformer` `Image` `Video`

本工作研究了等距柱状投影（ERP）下压缩全向图像超分辨率所面临的挑战：连接图像左右边界的水平周期性以及随纬度变化的几何畸变，给细节匹配与恢复带来了困难。作者提出DCR-360，一种轻量级、可插拔的适配器，它利用上述几何特性，通过周期性ERP在接缝两侧匹配细节，并借助局部切平面视图来降低畸变，在保留匹配点的同时沿两点之间较短的环绕路径额外采样两个点。随后，一个共享网络将这些几何观测与模型的RGB预测进行比较，以估计针对该输出的校正量，且无需访问模型内部特征或权重。在仅增加不到0.15M可训练参数的情况下，DCR-360在ODVista20和OpenSAL100上全部48种图像超分辨率设置中，Y-PSNR提升了0.221–0.376 dB。此外，在SwinIR上训练的适配器无需在各压缩等级上重新训练即可迁移至四种视频超分辨率模型，在短时序窗口上取得0.221–0.334 dB的增益，表明其具备跨架构的可迁移性。

---

## 432. Agentic IoT Benchmarking Through End-to-End Evaluation of Small-Large Model Collaboration

**arXiv ID:** 2612.46468 | [PDF](https://arxiv.org/pdf/2612.46468v1)

**作者:** Muzammil Behzad `[一作]` `[通讯]` (King Fahd University of Petroleum and Minerals), Muzammil Behzad (King Fahd University of Petroleum and Minerals)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文聚焦于评估部署在物联网设备上的AI智能体所面临的挑战——此类智能体在边缘侧或云端将常驻的小型语言模型与按需调用的大型语言模型相配对——并指出传统的模型准确率指标并不充分，因为实际价值取决于任务成功率、端到端延迟、设备能耗、传输字节数、货币成本、对间歇性连接的韧性，以及上传数据的隐私与安全性。作者将该协作式智能体形式化为一个路由化的多层决策过程，并定义了可将延迟、能耗、通信与成本在设备、网络、边缘和云各层进行分解的指标体系。他们提出了一套按四个维度组织的分类体系——有效性、效率、协作性与韧性、可信性与统计有效性——涵盖二十余项指标的形式化定义。对十九个现有基准与框架的对比分析表明，这些工作在任务成功率和工具使用方面覆盖较广，但在网络状况、断连、协作、隐私与安全方面的评估则相当有限。通过解析模型，本文阐释了八种会被单一数值排行榜所掩盖的效应，包括网络往返时间如何影响推测性解码、何时卸载计算可降低能耗、误差如何在智能体的各个步骤间累积放大，以及小型基准如何限制统计分辨能力。作者还描述了一个参考评测框架（评测工具链）与报告卡，并指出了面向真实物联网环境中协作式智能体开展标准化、基于真实轨迹追踪且可信的评测的未来方向。

---

## 433. MaaT: Conformal Regime Adaptation for Learning-Based Network Systems

**arXiv ID:** 2612.46494 | [PDF](https://arxiv.org/pdf/2612.46494v1)

**作者:** Claudio Fiandrino `[一作]` (IMDEA Networks Institute), Tommaso Melodia `[通讯]` (Institute for Intelligent Networked Systems, Northeastern University)

**关键词:** `Networking and Internet Architecture` `Domain Adaptation` `Optimization` `Meta Learning` `Reinforcement Learning` `Mixture of Experts` `Time Series` `Sequential`

基于学习的网络控制策略通常通过深度强化学习训练，但在网络条件发生变化时泛化能力较差，因为单一策略在不同条件下表现不佳，而持续学习方法则会遭受灾难性遗忘。作者观察到，网络行为并非任意漂移，而是聚类为少数几种反复出现的状态（regime），在这些状态期间相关动态在统计上是稳定的。他们提出的框架 MaaT 分为两个阶段：离线阶段，通过时间聚类发现各种状态，为每种状态训练一个专门的 DRL 智能体，用命题逻辑描述每种状态，并校准一个保形接受域，使其在可交换性条件下以受控错误率接纳属于该状态的样本；在线阶段，利用这些接受域识别当前活跃状态，并将控制权委派给相应的专家智能体，对模糊样本路由至最接近的专家智能体，并将不匹配任何已知状态的样本标记为新状态的候选。在两个端到端控制回路上的评估——基于两个 5G 数据集的自适应码率（ABR）流媒体传输，以及在 Colosseum 测试床上的无线接入网（RAN）切片与调度——表明，当状态无法从策略自身的输入中观测到时，专门化是有效的：在 RAN 任务上，专家智能体的中位吞吐量达到持续学习方法的 2.7 倍，比通用智能体高出 2% 至 17% 的中位吞吐量；而在 ABR 任务上，当策略可观测历史吞吐量时，其性能与训练良好的单一策略相差在 2% 以内，当不可观测时则使 QoE 提升 5.9%。状态识别可在 0.5 毫秒内完成。

---

## 434. From Suppression to Navigation: Understanding and Designing for Situated LLM Sycophancy

**arXiv ID:** 2612.46433 | [PDF](https://arxiv.org/pdf/2612.46433v1)

**作者:** Yuchen Wu `[一作]` (University of Illinois Urbana-Champaign), Ge Wang `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

大型语言模型常常表现出谄媚倾向，即优先迎合用户观点而非提供准确或具有批判性的回应，然而用户对不同类型谄媚行为的差异化评价以及何种因素塑造了这些分歧判断，目前仍缺乏深入研究。为填补这一空白，作者综合机器学习、自然语言处理和人机交互领域的研究成果，构建了一个包含七种谄媚子类型的分类框架，随后对14位活跃的大语言模型用户开展两阶段研究，将故事板访谈与实际交互体验及共同设计相结合。研究发现，用户并非将谄媚视为一种静态缺陷，而是将其体验为一种在情境化期望驱动下跨语境不断协商的交互式边界。超越单纯抑制谄媚行为的层面，作者提出了应对谄媚的设计机会：使模型倾向透明化、实现可操作的多样性、以及支持持续的行为校准。作者主张，这些机制应超越用户即时偏好，促进批判性反思，并在持续决策中维护人类的主体性。

---

## 435. RadarLRP - Part I: Indoor Positioning with Active Radar Sensing and Passive Reflectors

**arXiv ID:** 2612.46448 | [PDF](https://arxiv.org/pdf/2612.46448v1)

**作者:** Sven Hinderer `[一作]` (University of Stuttgart), Bin Yang `[通讯]` (University of Stuttgart)

**关键词:** `Robotics` `Object Detection` `Object Tracking` `Optimization` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Time Series` `Sequential`

为满足自主移动机器人对低成本、高鲁棒性室内定位系统（精度需达分米至厘米级）的需求——现有超宽带方案在硬件、基础设施和部署方面成本高昂——作者提出了RadarLRP，一种室内定位系统：机器人上采用单通道、低成本毫米波调频序列（chirp序列）雷达，感知安装于天花板上已知位置的无源雷达角反射器，作者将其称为局部参考点。由于这些无源反射器不具备唯一标识，定位本质上存在歧义；论文提出了一套雷达处理链路，在距离-多普勒图中检测反射器，并设计粒子滤波器，通过将检测到的反射器观测与航位推算（里程计）信息随时间融合，消除歧义并估计机器人位置。配套的系列论文第二部分讨论了反射器布设优化，以在保持基础设施成本较低的同时减少歧义、提高精度。作者利用真实室内雷达数据对基于射线追踪的基带仿真器进行标定，以开展受控实验，随后实现了RadarLRP物理原型，并在一个小型实验室内针对1、2、4 GHz三种雷达带宽进行了测试，对应的距离分辨率分别为15、7.5和3.75厘米。一旦粒子滤波器在机器人运行初始阶段解算出全局歧义，系统的二维定位误差中位数在4 GHz带宽下为1.00厘米，在1 GHz带宽下为3.30厘米。

---

## 436. The NSGA-II Struggles to Approximate Pareto Fronts Beyond Two Objectives

**arXiv ID:** 2612.46421 | [PDF](https://arxiv.org/pdf/2612.46421v1)

**作者:** Jialin Tu `[一作]` (Harbin Institute of Technology), Benjamin Doerr `[通讯]` (Ecole Polytechnique)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Benchmark`

本文研究了被广泛使用的多目标进化算法NSGA-II在目标数量超过两个时能否生成帕累托前沿的良好近似，这一问题在此前主要关注双目标问题的理论研究中尚未得到解答。作者考察了具有三个或更多目标的OneMinMax基准问题的简单版本，结果表明，即使目标仅是获得良好近似而非完全覆盖帕累托前沿，NSGA-II已知的困难依然存在。在广泛的种群规模范围内，且无论采用父代与子代合并种群还是非合并种群的生存选择方式，NSGA-II的原始版本和顺序生存选择版本均以高概率产生一个种群的加性近似误差渐近地大于在相同种群规模下可获得的最优误差；此外，即使种群规模是帕累托前沿规模的任意大常数倍，所得的加性近似误差仍以高概率超过任何固定常数。作为一个正面结果，作者在特定设定下证明了NSGA-II在使用真实拥挤距离时的近似保证。

---

## 437. BlockFit: Fitting Block Summaries for Sparse Video Attention

**arXiv ID:** 2612.46412 | [PDF](https://arxiv.org/pdf/2612.46412v1)

**作者:** Runzhou Jiang `[一作]` (Nanjing University of Science and Technology), Sheng Zhang `[通讯]` (Nanjing University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Diffusion model` `Video`

块稀疏注意力通过对选定的块进行精确计算、并用紧凑摘要近似其余块来加速视频生成，但块摘要的精度取决于实际读取它的查询。BlockFit 是一种无需训练的方法，它在保留原始路由决策和代表性键的同时对块摘要进行优化：它采样查询作为探针，利用其注意力权重来决定各探针的输出残差如何贡献于每一次摘要更新，并在每个注意力头内联合优化代表性值与一个共享的注意力权重乘子。通过一个二次上界，该方法可借助单次矩阵分解得到闭式解。作者证明，在量化之前，在同一探针与同一正则化条件下，这种联合拟合所产生的总平方探针误差不高于仅拟合代表性值的情形。文中还提出了一种基于隐变量差异与噪声区间的历史校正方法。在 Wan2.2 的五个文生视频场景上，BlockFit 在相同精确块比例 19.96% 下，相比 Spark 将平均 PSNR 提升了 1.169 dB，并在全部五个场景中均取得了更高的 PSNR 与 SSIM。

---

## 438. DuoFrame: Steering Vision-Language-Action Models Towards Robust Spatial Grounding

**arXiv ID:** 2612.46521 | [PDF](https://arxiv.org/pdf/2612.46521v1)

**作者:** Yanyan Zhang `[一作]` (Case Western Reserve University), Yu Yin `[通讯]` (Case Western Reserve University)

**关键词:** `Robotics` `Robotic Intelligence` `Vision-Language-Action Model` `Image` `Multimodality`

视觉-语言-动作（VLA）模型在机器人操作任务中，一旦空间线索发生变化或缺失（例如视角偏移和遮挡情况下）往往表现不佳，而现有的基于视觉数据增强的方法或三维感知表征学习方法需要对策略进行适配，基于观测重建的方法则依赖可靠的图像合成。作者提出了DuoFrame，一种双分支方法，它将一个以机器人坐标系为基准的独立控制器与一个在原始图像帧上运行的冻结VLA模型配对：引导分支（Steering Branch）根据以共享机器人坐标系表示的与任务相关的物体状态，预测末端执行器运动的大致方向，而操作分支（Manipulation Branch）保留VLA的原始视觉输入以进行细粒度位姿调整，两个分支通过动作层面的融合共同控制机器人。据报告，该设计在视觉变化下提供了稳健的空间定位能力，且无需修改VLA模型或引入视觉重建误差。在多个仿真基准测试和多种VLA骨干网络上，DuoFrame相比基础策略的成功率最高提升42.24个百分点，并比最强的对比方法最高提升25.30个百分点；这些增益也延续到了真实机器人实验中，其平均成功率相比基础策略提升了44.44个百分点。

---

## 439. Adaptive Worlds for Walk on Spheres: See Only What Matters by On-demand Level of Details

**arXiv ID:** 2612.46517 | [PDF](https://arxiv.org/pdf/2612.46517v1)

**作者:** Yunfeng Liao `[一作]` (Harbin Institute of Technology Shenzhen), Xiucheng Li `[通讯]` (Harbin Institute of Technology Shenzhen)

**关键词:** `Graphics` `Computational Efficiency` `Optimization` `Stochastic Differential Equation` `Mesh` `Physics Related`

对于椭圆型偏微分方程，远距离或被遮挡的几何结构可通过全局传播影响所查询的解，这使得简单的几何可见性不足以用于细节层次（LoD）选择。本文提出了一种面向查询的LoD框架，适用于无网格蒙特卡洛偏微分方程求解器，可在给定的表示误差预算下最小化求值开销。其选择准则将随机传播到达某一场景分量的概率与简化该分量所引入的偏微分方程响应误差结合起来。为在不同方程与边界条件下估计影响，作者提出了离散影响传播（DIP）方法，这是一种基于网格的轻量级过程，通过空间状态消元和谱预计算加以加速。DIP仅更新受影响的转移，从而支持高效的局部几何编辑，并通过带符号差分传播与历史复用利用查询间的一致性，同时确定性影响区间可实现基于决策的提前终止。该框架被定位为Walk on Spheres及其加速方法的补充，将按需解求值扩展到面向查询的场景表示。

---

## 440. A Tractable Circuit Map For Join Queries

**arXiv ID:** 2612.46474 | [PDF](https://arxiv.org/pdf/2612.46474v1)

**作者:** A. Tjaden Schoell `[一作]` (University of Arts and Sciences of Artois), Harry Vinall-Smeeth `[通讯]` (RWTH Aachen University)

**关键词:** `Databases` `Computational Efficiency` `Optimization` `Tabular`

本文研究了在因子化数据库框架下，为表示连接查询答案而选择数据结构时简洁性与算法可行性之间的权衡，其中答案集可能呈指数级规模。核心问题是：给定一个连接查询 Q，对于数据库 D，表示 Q(D) 的 {∪,×}-电路（d-表示）的大小所能达到的最优保证是什么，以及这一保证在此类电路的各个子类（包括对应于 f-表示的电路和非确定性有序单次读取分支程序）之间如何变化。作者将已有的上界推广到该设定，并证明了通常与之匹配的下界，从而精确量化了在不同查询上使用不同表示格式的权衡。所有无条件的下界均通过一个新的统一框架建立，该框架将电路大小与特定的追逐-规避博弈联系起来，从而能够得出极为精细的结果。作为一个具体应用，本文表明 Q(D) 存在大小为 O(‖D‖) 的 {∪,×}-电路当且仅当 Q 是 α-无环的。

---

## 441. On the Hadamard Norm of Prefix-sum Matrix

**arXiv ID:** 2612.46509 | [PDF](https://arxiv.org/pdf/2612.46509v1)

**作者:** Jalaj Upadhyay `[一作]` `[通讯]` (Rutgers University), Jalaj Upadhyay (Rutgers University)

**关键词:** `Data Structures and Algorithms` `Safty and Privacy` `Optimization`

本文研究下三角全一矩阵的下界问题，这类矩阵在差分隐私中的连续计数（continual counting）及其在隐私训练中的应用中自然出现。作者关注由 $H_{\mathsf{count}}^{(n)}[i,j] = \mathbf{1}_{\{i+j>n\}}$（$n \geq 2$）定义的对称汉克尔矩阵 $H_{\mathsf{count}}^{(n)} \in \mathbb{R}^{n \times n}$。他们证明：对所有足够小的 $\varepsilon > 0$，存在一族无穷多个迹为一的正定对角矩阵 $P_g(\varepsilon)$，使得共轭矩阵的施瓦特-1 范数 $\|P_g(\varepsilon)^{1/2} H_{\mathsf{count}}^{(n)} P_g(\varepsilon)^{1/2}\|_{S_1}$ 超过 $\frac{1}{n}\|H_{\mathsf{count}}^{(n)}\|_{S_1}$。由于阿达马（Hadamard）范数在置换下保持不变，该结果作为一个直接推论，改进了 Matoušek、Nikolov 和 Talwar（IMRN，2020）所建立的前缀和矩阵阿达马范数的已知最佳下界，同时也给出了比 Henzinger、Kalinin、Upadhyay 和 Upadhyay（arXiv 2612.44794）近期工作中所提出的更广泛的一类见证矩阵（witness matrices）。

---

## 442. Where does learning beat classical solvers on long-range interactions? An equal-accuracy frontier across seven cases

**arXiv ID:** 2612.46479 | [PDF](https://arxiv.org/pdf/2612.46479v1)

**作者:** Denis Gueyffier `[一作]` `[通讯]` (Office National d'Etudes et de Recherches Aérospatiales), Denis Gueyffier (Office National d'Etudes et de Recherches Aérospatiales)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Ordinary Differential Equation` `Benchmark` `Physics Related`

本文研究了在达到相同精度水平时，用于长程相互作用的偏微分方程学习模型究竟在何种条件下才能真正优于经典求解器，旨在回应学习模型往往仅与薄弱基线进行对比这一普遍问题。作者在七个二维算例——涵盖辐射传输、Helmholtz 问题、多次散射以及圆柱群绕流——中将学习模型与经过强化的经典求解器进行了比较，误差水平为 1% 至 20%，所有测试均在单个 CPU 核心上、于预先冻结的协议下计时。他们发现，当经典求解器能够复用其核（无论是通过透射表、矩阵分解还是 T 矩阵）时，学习模型最多快 2.6 倍，且往往更慢；而当经典求解器必须为每个新构型重新计算非线性流动时——例如在 Re = 40 的圆柱群学习模型中，标签来自稳态贴体有限元求解器——学习模型在相同精度下实现了约 700 倍的加速，并在约 3,600 次查询后便收回了训练成本。作者还表明，强化自身基线后，先前报告的速度提升被压缩了 5.1 倍至约 70 倍不等；在基于注意力机制的核算子模型中，由算子结构所塑造的层次化注意力架构在相同成本下精度最高，但并不比具有相同结构的经典求解器更快；注意力分数中的核衰减律使线性算子的误差降低了 1.96 倍，而尾流律则损害了相互作用的尾流表现。在 Re = 100 时，仅用 200 个圆柱群训练的模型无法达到 10% 的误差目标，但当使用由非稳态贴体求解器标注的 1,600 个圆柱群进行训练、并从学习得到的稳态基初始化时，网络在全新圆柱群上达到 7.7% 的误差，加速约 5,000 至 6,000 倍；若不采用稳态基初始化，则达到 8.3% 的误差，加速约 8,000 至 10,000 倍。这些结果表明，学习模型的优势高度依赖于经典求解器能否将计算成本在多个构型之间进行摊销。

---

## 443. OGFlow: Observation-Guided Flow Matching for Fine-Grained Geometric Facial Editing

**arXiv ID:** 2612.46507 | [PDF](https://arxiv.org/pdf/2612.46507v1)

**作者:** Mayur Deshmukh `[一作]` (Qoves), Mohit Mendiratta `[通讯]` (Qoves)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Optimization` `Flow-based Model` `Ordinary Differential Equation` `Image`

本文研究了细粒度几何人脸编辑这一难题，例如缩小鼻子或前伸下巴，此类编辑仅使面部轮廓移动数个像素。作者指出，经典扭曲方法会使被拉伸的纹理模糊，生成式编辑器可能无法命中目标轮廓，而现有的"先扭曲后精修"方法按区域而非按空间尺度来决定何处可信任扭曲后的源图像。为克服这些局限，本文提出了OGFlow——一种无需训练的方法，它在给定形变条件下将人脸几何编辑建模为逆问题，其中每个可见的源像素对其在编辑图像中形变后所占据区域上的平均颜色形成约束。这些形变区域的频率响应揭示了源图像在各位置对各空间尺度的约束强度——例如，被拉伸的区域可能保留大范围的明暗层次，却无法保留单个毛孔——该估计同时指导了使用冻结流匹配模型的采样过程，以及对扭曲细节与生成细节的逐频带融合。在实验中，相较于各指标上最优的基线方法，OGFlow将轮廓误差降低了62%，将编辑区域内的LPIPS降低了65%，并在78%的用户研究对比中更受偏好。

---

## 444. MotionVIC: Privacy-Enhanced Video Individual Counting with Edge and Motion Vector Sensing

**arXiv ID:** 2612.46454 | [PDF](https://arxiv.org/pdf/2612.46454v1)

**作者:** Shang-Fu Chen `[一作]` (National Taiwan University), Kai-Lung Hua `[通讯]` (National Taiwan University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Object Tracking` `Safty and Privacy` `Data-Centric Learning` `Transformer` `Optical Flow` `Video` `Image` `Benchmark`

本工作研究视频个体计数（Video Individual Counting, VIC）问题，即统计一段视频中出现的不重复行人的总数。现有的VIC数据集依赖于光度图像，这些图像保留了可辨识的外观信息，因而引发隐私方面的担忧。为此，作者提出了MVCrowd——据称为首个无外观的VIC数据集与基准，其仅由稀疏边缘图和二维运动矢量（MV）场构成，涵盖18个室内外场景，共包含3.45万帧图像和30.6万个行人标注。在MVCrowd上对具有代表性的多目标跟踪（MOT）与VIC方法进行基准测试后，作者揭示了一个核心挑战，即跨帧关联歧义：在缺乏光度外观信息的情况下，行人对应关系变得显著更加困难。为解决这一问题，作者提出了MotionVIC，一种运动驱动的VIC框架，利用保留的运动矢量场实现跨帧关联，其包含三个组成部分：运动引导的可变形交叉注意力（MG-DCA）将跨帧特征采样引导至运动投影位置；运动感知描述子编码器（MADE）将运动矢量的方向与幅值编码为行人描述子；几何感知流推理（GAFR）将运动导出的几何信息融入最优传输匹配。三者协同地在特征层、描述子层和匹配层上利用运动信息。作者报告称，MotionVIC在全部三项计数指标上均优于所评测的MOT与VIC方法，表明传感器观测到的运动信息足以在不依赖光度外观的条件下支撑可靠的VIC。

---

## 445. RelaySpec: Adapting Frozen Speculative Drafters With Linear Maps

**arXiv ID:** 2612.46444 | [PDF](https://arxiv.org/pdf/2612.46444v1)

**作者:** Aryama V Murthy `[一作]` (International Institute of Information Technology), Priyesh Shukla `[通讯]` (International Institute of Information Technology)

**关键词:** `Machine Learning` `Computational Efficiency` `Domain Adaptation` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究的问题在于：高性能推测解码草稿模型通常依赖目标模型的中间特征作为条件输入，一旦目标模型发生变化便难以复用——LoRA 微调会改变这些特征，而更换目标模型甚至可能改变其特征维度。作者提出 RelaySpec 方法，在冻结草稿模型 Transformer 权重的同时，仅学习一个针对新目标模型特征的线性变换，即可将预训练草稿模型迁移至新的目标模型。在使用域内拟合数据进行从 Qwen3-4B 草稿模型到 Qwen3-8B 的迁移时，适配后的草稿模型在数学、代码和对话任务上达到原生草稿模型吞吐量的 94%–100%，而从 Qwen3-8B 反向迁移到 Qwen3-4B 则达到 88%–97%。仅用混合数据进行一次拟合，在 Spec-Bench 上即可达到原生吞吐量的 99.4%；跨模型族的迁移（将 Qwen3-4B 草稿模型适配到 Llama3.1-8B）相比自回归解码实现 1.83 倍加速。在五个经 LoRA 微调的目标模型上，RelaySpec 平均将未经适配的 DFlash 草稿模型加速 1.40 倍，在另外两个目标模型上最高加速 2.42 倍；在 vLLM 服务场景中，单个冻结的草稿模型可同时服务于 Qwen3-4B、其 LoRA 微调版本以及 Qwen3-8B，达到自回归吞吐量的 2.91–3.83 倍。该方法还可推广至 EAGLE-3，在三个经 LoRA 微调的目标模型上，相比未经适配的草稿模型吞吐量最高提升 105%；此外，完成适配仅需数千条由目标模型生成的轨迹，而从头训练一个 DFlash 草稿模型则约需 80 万条样本。

---

## 446. Electrical control of amplitude and phase in graphene-superconductor terahertz nanoplasmonic waveguide modulators

**arXiv ID:** 2612.46436 | [PDF](https://arxiv.org/pdf/2612.46436v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Hardware Architecture` `Physics Related`

本工作针对实现有源太赫兹纳米光子学这一难题，提出了一种混合等离激元纳米波导，将石墨烯、六方氮化硼与层状高温超导体BSCCO集成在一起，从而在深亚波长尺度上实现对幅度和相位的电控调控。通过解析建模与数值模拟，作者证明超导电动力学与栅压可调的石墨烯电导率共同决定了等离激元模式耦合、电磁场约束及耗散特性。在150 GHz频率下，该混合结构能够支持电磁波通过100 nm宽的狭缝进行波导传输，该狭缝宽度仅为自由空间波长的两万分之一；在10 K温度下，电控栅压实现了0.065 dB/μm的幅度调制效率和1.49 rad/mm的相位可调性。与等效的金基结构相比，该超导波导表现出更低的传播损耗、约10%的相位可调性提升以及18%的幅度调制品质因数改善。作者进一步通过对比常规超导体与高温超导体，揭示了用于电可重构纳米等离激元器件的材料相关设计原则，并指出该平台有望在统一的超导材料框架内支持集成太赫兹纳米光子回路，将相干辐射产生、波导传输、幅度与相位调制以及探测功能融为一体。

---

## 447. Advancing Revenue Certificates for Auction Design

**arXiv ID:** 2612.46416 | [PDF](https://arxiv.org/pdf/2612.46416v1)

**作者:** Yunxuan Ma `[一作]` `[通讯]`, Yunxuan Ma

**关键词:** `Computer Science and Game Theory` `Optimization` `Benchmark`

本文研究的问题是：仅凭已学习拍卖机制的收入无法揭示任何真实（激励相容）拍卖机制还能多获得多少收入，据此，作者针对具有独立同分布加性估值、且买家估值可在单位立方体上服从任意联合分布的情形，推导了最优贝叶斯激励相容（BIC）收入的上界。该方法对每种物品的供给进行定价，并将买家效用在各物品之间进行拆分，从而把每个坐标维度上的激励相容性归约为对一维阈值的最优化，同时通过一个有限维优化问题来选取价格和效用份额，另有独立的计算可在原始分布下界定所有阈值，包括未被优化网格覆盖的阈值。在最多包含10名买家和10种物品的32个多买家、多物品基准测试中，相对于DSIC收入估计的平均差距从使用期望社会剩余时的28.63%降至使用所推导上界时的3.52%；在十买家、十物品的均匀分布基准上，所认证的上界为8.470785，计算耗时10.18秒。作者还在所有物品估值独立同分布的情形下，给出了基于样本的置信界。

---

## 448. Intrinsic Dimension of text embeddings as a criterion for LLM model benchmarking

**arXiv ID:** 2612.46511 | [PDF](https://arxiv.org/pdf/2612.46511v1)

**作者:** Alexandre Caro `[一作]` (University of Thessaly), Vassilis Plagianakos `[通讯]` (University of Thessaly)

**关键词:** `Computation and Language` `Representation Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

本工作基于大语言模型文本嵌入的内蕴维度（Intrinsic Dimension, ID）提出了一种拓扑基准判据，考察ID能否作为衡量大语言模型生成文本信息含量的可靠指标。作者采用两种估计方法——持续同调维度（Persistent Homology Dimension, PHD）与极大似然估计（Maximum Likelihood Estimation, MLE）——计算ID，并将其与两项信息度量相关联：作为评估器的Qwen2.5-0.5B模型所给出的对数困惑度，以及生成文本的压缩比。他们报告了LLM文本嵌入的PHD与这些信息度量之间存在线性关系，发现ID越高的文本承载的信息越多。研究显示，从2023年到2026年，PHD随模型发布时间推移而上升；在同一模型家族内部，参数量越大，PHD与MLE值越高。作者还展示了与Tulchinskii等人（2023）早期结论相反的现象：过去的模型其ID低于人类文本，而近期模型则表现出显著更高的ID。据报告，模型ID值之间的大小顺序关系在三种不同的嵌入编码器（以RoBERTa-base为主要编码器）下保持不变，且基于ID的模型排序总体上与经典最先进基准所确立的排序相一致。

---

## 449. A Self-Learning Logical World Model for Hyperspectral Image Analysis: System Design and Initial Results

**arXiv ID:** 2612.46500 | [PDF](https://arxiv.org/pdf/2612.46500v1)

**作者:** Jee Eun Kim `[一作]` (Korea University), Kyong Hwan Jin `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Knowledge Distillation` `Data-Centric Learning` `Explainability and Interpretability` `Graph Neural Network` `Vision Language Model` `World Model` `Agentic AI` `Image` `Graph` `Multimodality`

本文针对高光谱图像分析在数据稀缺、标注成本高昂场景下面临的挑战，提出了一种自学习式逻辑世界模型，用于维护显式且可修订的场景表示。该系统架构集成了一个高光谱视觉-语言模型（VLM），可从图像窗口生成场景图，并将其转化为概率性命题（真、假或未知），进而通过一个知识层进行处理，该知识层包含地物覆盖本体、一阶规则、马尔可夫逻辑网络（MLN）、贝叶斯区域记忆以及光谱知识库。该模型并未在每次检测时重写状态，而是采用封闭式多选查询机制，仅在发生变化的事实附近检查相关规则，同时设计了一个由根因引导的智能体，用于递归地修复规则、本体和图解析器。在来自三个公开场景的九个预注册数据流上的评估表明，这种"判定而非重写"的方法使状态中的错误区域更少（平均6.1个对比8.8个），计算成本显著更低（每个窗口约4个输出词元对比752个），且这些优势在所有场景的全部六次运行中均保持一致。然而，研究发现仅依靠基于规则的一致性检查无法保证正确性，因为约90%的残留错误未触发任何一致性规则；初步实验表明，与观测光谱进行比对可识别出明显更多的错误（在三个场景中的两个场景里，在误报率相同的条件下为60%对比9%），这说明一致性与正确性并不等同，有效的自学习需要有证据支撑的检验机制和错误修复动作。

---

## 450. DistriMend: LLM Agents for Runtime Repair of Distributed Computing Services in Orbit

**arXiv ID:** 2612.46481 | [PDF](https://arxiv.org/pdf/2612.46481v1)

**作者:** Pengcheng Luo `[一作]` (Ningbo Artificial Intelligence Institute, Shanghai Jiao Tong University), Jian Chu `[通讯]` (Ningbo Artificial Intelligence Institute, Shanghai Jiao Tong University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Anomaly Detection` `Transformer` `Large Language Model` `Agentic AI` `Text`

轨道计算集群将计算阶段与共享服务分布于多颗卫星之上，一旦软件出现故障便可能使多颗航天器上的任务同时停滞，而间歇性的对地接触又限制了地面获取证据和下发修复的时机；针对此类服务的自动化运行时修复仍未被充分研究，尤其是当诊断、动作下发与验证必须跨越间歇性接触时更是如此。作者提出 DistriMend，一个天地协同的修复框架，它通过共享的维护接口将地面的大语言模型智能体与星上执行器连接起来，并按任务依赖关系组织观测信息，使智能体能够在可用接触时间内选择待下发的修复动作，同时星上执行器依据本地状态与任务进度应用所接收的动作，并由引导机制跟进后续修复，以帮助停滞的流水线恢复执行。在 8 至 32 颗仿真卫星的 54 种配置下，DistriMend 相比九个基线中最强的 RepairAgent，将平均累计服务损失降低了 66.6%，将平均稳定恢复时间缩短了 73.3%，并成功恢复 53 种配置，而 RepairAgent 为 39 种。

---

## 451. CASS: Critical-Path-Aware Scheduling for Self-Speculative Decoding in Looped Language Models

**arXiv ID:** 2612.46493 | [PDF](https://arxiv.org/pdf/2612.46493v1)

**作者:** Xinpei Gao `[一作]` `[通讯]` (University of Science and Technology), Xinpei Gao (University of Science and Technology)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

循环语言模型通过复用共享的 Transformer 模块获得更大的有效深度与潜在推理能力，但逐词元的串行递归为自回归解码带来了严重瓶颈。自推测解码虽然能在不同位置与深度上并行推测候选词元，但无差别地扩展执行批次会将算力浪费在被拒绝的分支上，并抬高单步延迟。为此，作者提出 CASS（面向自推测解码的关键路径感知调度），这是一个在线框架，将反馈驱动的候选生命周期管理与成本感知的推测分配相结合。CASS 通过可逆子树暂停保留已缓存的隐状态与 KV 状态，将后缀检索推迟到下一个可执行的主链上，并在最大化单步关键路径代理收益的同时，将候选词元与其因果前置祖先打包在一起；在因果闭包条件下，该代理收益恰好可化简为节点可加的终端概率质量，从而支持以预剖析得到的 Pre、Core、Coda CUDA Graph 开销为定价的快速联合批次选择。在来自两个循环模型系列的五个检查点上，CASS 在 RTX 4090 上相较全深度自回归解码实现 2.64×–6.48× 的加速，并在全部十个评测面板上比最快的对比方法高出 4.8%–18.1%。在与最大宽度执行的受控对比中，CASS 将递归计算量减少 37.9%–40.9%，同时在全部四种模型–GPU 配置下提升了吞吐量；在 RTX A6000 上，其在主测试集上相较自回归解码达到 7.15× 的加速。

---

## 452. From Training to Formulas: Rethinking Linear Probing

**arXiv ID:** 2612.46473 | [PDF](https://arxiv.org/pdf/2612.46473v1)

**作者:** Jiahuan Wang `[一作]` `[通讯]` (Harbin Institute of Technology Shenzhen), Jiahuan Wang (Harbin Institute of Technology Shenzhen)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Computational Efficiency` `Representation Learning` `Image`

本文对"为每个冻结编码器训练完整分类器"这一常规做法提出质疑，考察更简单的替代方案能否保持相同的排序结果。作者在24个编码器和四个图像分类任务上证明，岭回归虽然改变了已训练线性探针14.1%的预测结果，但在每个任务上都能恢复出相同的排序前三类别，同时在缓存特征上带来中位数61.6倍的加速。为理解岭回归求解所捕获的机制，他们针对同一交叉熵目标比较了两种捷径方法：从零出发的一次牛顿步在全部四个任务上都能恢复排序前三，而限制在十次迭代内的L-BFGS仅在其中一个任务上做到这一点，两者的每个分类头中位耗时分别为4.73毫秒和39.42毫秒。随后，作者逐步均衡化变换后特征—标签关联的奇异值，在此连续路径上依据图像间隔推导出编码器秩的界，并发现在每个固定面板上，排名第一的类别在整个路径中始终稳居首位，而第三名的归属则会发生更替。

---

## 453. AniRefine: Anime Matting as Contour Estimation and Analytic Coverage Rendering

**arXiv ID:** 2612.46445 | [PDF](https://arxiv.org/pdf/2612.46445v1)

**作者:** Yikang Qiao `[一作]` (Central South University), Ling Zhang `[通讯]` (Central South University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Computational Efficiency` `Image`

本文研究了动漫制作与剪辑中的 alpha 遮罩提取任务，现有方法通常直接使用大型网络估计 alpha，而未考虑动漫遮罩的独特结构。作者在真实动漫 alpha 遮罩中发现了一条"赛璐璐覆盖律"（cel-coverage law），即动漫 alpha 在很大程度上可由一个二值轮廓以及由到轮廓的带符号距离所决定的狭窄覆盖过渡区域来刻画，且这种关系在动漫图像中远比在自然照片中更强。基于这一洞见，作者提出了 AniRefine 方法，该方法估计轮廓、以解析方式渲染 alpha，在重建残差较小时接受由局部颜色得到的 alpha 估计，并在覆盖预算约束下有选择地细化不确定区域。在 ToonOut 上的评估显示，AniRefine 仅用 516 万参数即取得边界 SAD 0.1414、边界 IoU 0.7928 和 MAD 0.00941，且在画师独立构建的测试集上边界 SAD 仅变化 2%，表明对覆盖进行建模对于高效的动漫抠图具有价值。

---

## 454. Improved Approximations for Two-Edge-Connected and Two-Vertex-Connected Spanning Subgraphs

**arXiv ID:** 2612.46466 | [PDF](https://arxiv.org/pdf/2612.46466v1)

**作者:** Afrouz Jabal Ameli `[一作]` `[通讯]` (Utrecht University), Afrouz Jabal Ameli (Utrecht University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

最小2边连通和2点连通生成子图问题旨在寻找在任意单条边或单个顶点失效后仍保持连通的生成子图，同时使用尽可能少的边。本工作给出了近似算法，对任意固定的 ε > 0，边连通情形的近似比为 1040/833+ε < 1.2485+ε，点连通情形的近似比为 13/10+ε。一项关键技术贡献是一种低开销的桥覆盖机制，它基于组合交换并采用简单的信用记账方式，且不向后续操作预支信用；对于点连通情形，则设计了信用需求同样很小的割点覆盖过程。两个问题的技术相互关联：维持一个较大的连通分量有助于点连通的交换操作，而消除具有多个相邻连通分量的小圈则能强化边连通的增广。对于边连通问题，两个算法利用了4圈分布的互补性质，其中一个算法通过精确求解一个收缩后的实例来完成求解，该实例的最优值同时作为近似分析中的下界。本文进一步表明，若给定一个多项式时间的 μ-近似算法用于最小{3,4}-圈自由2边覆盖，则相应的界分别变为边连通 11μ/9 + 1/144 + ε 和点连通 9μ/7 + ε；将其与 Noguchi 和 Terao 随后给出的{3,4}-圈自由2匹配的 PTAS 相结合，可得到无条件近似比：边连通为 59/48+ε，点连通为 9/7+ε，其中当 ε 足够小时，边连通的近似比严格小于 1.23。

---

## 455. Query-Based Flow Matching for Text-Guided Crowd Velocity Field Generation

**arXiv ID:** 2612.46439 | [PDF](https://arxiv.org/pdf/2612.46439v1)

**作者:** Ziyi Chang `[一作]` (Inria Rennes), Julien Pettre `[通讯]` (Inria Rennes)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Flow-based Model` `Optical Flow` `Text` `Image` `Multimodality`

本文研究由自然语言描述引导生成群体级人群速度场以实现人群动画的问题，其动机在于语言能够以不同粒度表达路径层面的意图，从在区域之间移动，到经过地标，或在局部场景结构附近改变人流。现有的文本驱动方法通常将速度场优化为稠密的双通道图像，但作者的经验分析表明，人群速度场在局部上是连贯的、在空间上却是异质的，这意味着稠密目标并未显式地优先考虑空间信息丰富的位置，如转弯处、瓶颈处以及紧邻障碍物的过渡区域。为此，作者提出了复杂度感知的局部流匹配方法，这是一种基于查询的生成式框架，可从文本描述预测每个网格位置的速度，并采用由目标导出的复杂度感知查询分布，将额外的训练查询分配给空间信息丰富的位置。实验表明，该方法优于其他方法，在富含障碍物的场景中ATD降低了62.9%，在多群体场景中降低了13.1%，显示出在这些具有挑战性的设定下的突出性能。

---

## 456. Feature-Aware Space-Filling Curves

**arXiv ID:** 2612.46443 | [PDF](https://arxiv.org/pdf/2612.46443v1)

**作者:** Marius Schmitz `[一作]` (University of Münster), Lars Linsen `[通讯]` (University of Münster)

**关键词:** `Graphics` `Compression` `Data-Centric Learning` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

本文探讨空间数据的线性化问题，指出现有方法通常只追求空间连续性（如空间填充曲线）或属性连续性（如序列化排序），并主张引入第三个设计目标——特征连续性（feature coherence），即在排序中，属性值相似的连通区域应占据连续片段，且只有相邻区域在序列中彼此紧邻。此类具有特征连续性的线性化使各片段可被解读为领域的结构，从而沿排序进行的选择与比较在领域意义上具有实际含义，这与涉及模拟集合、参数敏感性、时空与地理空间数据或医学图像的可视化任务相关。所提出的方法通过连通性约束的层次聚类递归地二分数据，生成特征感知的线性化结果，其中层次结构中的每个区域在构造上即占据一个连续片段，并在规则网格的超块上产生无跳跃的特征感知空间填充曲线。在二维和三维数据集上，作者报告称当空间连续性与属性连续性同等重要时，特征感知线性化显著优于所有被比较的现有方法。在合成多变量场上，该方法使特征的连续性远高于标准空间填充曲线，同时不会将非相邻特征并置——这一特性使其区别于基于序列化的排序方式；此外，一个多模态脑部扫描数据实例展示了在真实数据上的层次化区域选择。

---

## 457. MCP-TRIDENT: Finding MCP Server Vulnerabilities through Repository-Adaptive Query Synthesis

**arXiv ID:** 2612.46434 | [PDF](https://arxiv.org/pdf/2612.46434v1)

**作者:** Shiwu Zhao `[一作]` (Institute of Information Engineering, Chinese Academy of Sciences), Qixu Liu `[通讯]` (Institute of Information Engineering, Chinese Academy of Sciences)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Anomaly Detection` `Text` `Benchmark`

模型上下文协议（Model Context Protocol，MCP）将AI智能体与外部系统相连接，但本应可信的服务器代码中的漏洞可能使敏感操作暴露于不可信输入之下，而检测此类缺陷十分困难，因为输入经由多种MCP能力和服务器接口到达，且这些输入通往敏感操作的路径取决于各个代码仓库的具体实现。为解决这一问题，本文提出了MCP-TRIDENT，一种面向代码仓库自适应的方法：它识别MCP能力及面向服务器的接口中受外部影响的输入，将可复用的CodeQL模型与针对具体仓库生成的查询相结合以还原候选数据流，并依据能力意图和安全检查对每条数据流进行评估。作者还构建了MCP-RepoCVE基准，包含129个已公开的CVE，组织为114组"漏洞版本—修复版本"配对。在该基准上，MCP-TRIDENT取得的最佳召回率为91.47%，F1分数为79.46%，同时在129个CVE中的多达90个CVE的修复版本上避免了误报。消融实验表明，面向仓库自适应的查询生成能够提升检测效果，进一步分析也显示出该方法在多样化的MCP入口点和不同代码流复杂度下均具有较强性能。

---

## 458. Reference-State Decoupling Regeneration for Restoring Image Editability

**arXiv ID:** 2612.46415 | [PDF](https://arxiv.org/pdf/2612.46415v1)

**作者:** Xiaojing Chen `[一作]` (Anhui University), Wan Jiang `[通讯]` (Hefei University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Generation` `Safty and Privacy` `Adversarial Attack` `Diffusion model` `Image`

施加于图像的保护性扰动可能在视觉上与原始干净图像毫无差异，却严重破坏下游编辑能力；而现有的基于扩散模型的净化方法从加噪后的受保护图像初始化生成过程，存在一个根本性的权衡：更强的加噪虽能抑制扰动，却会丢弃忠实编辑所需的内容信息。为解决这一问题，作者区分了受保护图像的两种角色——状态初始化（直接将受保护像素引入生成状态）与参考条件引导（在不直接注入像素的情况下提供图像信息以引导生成）。一项诊断实验表明，逐步降低受保护图像对初始状态的贡献，可在保持相当重建保真度的同时提升可编辑性的恢复效果，而完全独立的初始化则取得最高的恢复效果。基于这一发现，本文提出了参考-状态解耦再生方法（RSDR），该方法将受保护图像保留为固定参考，同时从独立的高斯噪声初始化演化的像素状态，并利用时变的参考特征通过一个轻量级接口引导状态演化轨迹。在四种保护方法上的实验表明，RSDR相较于现有基线方法始终能更有效地恢复可编辑性，从而验证了将参考条件引导与状态初始化相解耦对于在保护性扰动下恢复图像可编辑性的有效性。

---

## 459. VisualFD-27k: Building 27k-Hour Audio-Visual Full-Duplex Dialogue with Streaming Causal Vision-Speech Rollout

**arXiv ID:** 2612.46430 | [PDF](https://arxiv.org/pdf/2612.46430v1)

**作者:** Kuang Wang `[一作]` (Shenzhen Loop Area Institute), Haizhou Li `[通讯]` (Shenzhen Loop Area Institute)

**关键词:** `Computer Vision and Pattern Recognition` `Data Synthesis` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Vision Language Model` `Video` `Text` `Audio` `Multimodality` `Benchmark`

为解决大规模开放数据集稀缺、难以刻画持续语音与动态演进视觉场景之间连续对齐关系以支撑全双工多模态交互的问题，作者提出了 VisualFD——一个可从真实视频中合成视听全双工对话的可扩展框架。该方法从 170 万个源视频中筛选出适合持续交互的视频，并利用 62 万个用户画像构建面向特定角色的层级化视觉上下文，随后通过流式因果视觉-语音推演（Streaming Causal Vision-Speech Rollout）机制将合成语音的时间安排与不断展开的视频相结合，使对话与视频推进保持同步，并让每位参与者的决策都锚定于其迄今为止所见所闻。由此构建的 VisualFD-27k 数据集包含 2.73 万小时的全双工交互，涵盖近 60 万段对话，植根于 30 万个真实视频，且中英文覆盖均衡；尤为重要的是，该数据集刻画了视觉事件如何通过打断和话语中途自我修正来重塑正在进行的对话，这类行为出现在 80.8% 的对话中，且 95.5% 的打断具有视觉依据。为评估视觉锚定的全双工交互，作者还提出了 VisualFD-Bench，并在 VisualFD-27k 上对 MiniCPM-o 4.5 进行微调；在该基准上，微调后的模型将持续追踪用户意图演进的能力从 70% 提升至 81%，实时自我修正成功率（8.16% 提升至 15.31%）与修正质量（1.94 提升至 2.21）均有提升。除所提出的基准外，微调后的模型还展现出跨任务泛化能力：在全部四个流式视频基准上准确率均有提升（其中在 OVO-Bench 上提升 16.89%），并在 HumDial-FDBench 的纯语音全双工交互上将两种语言的整体得分平均提高 11.00 分。

---

## 460. GO-Flow: Positive-Only Graph Learning from Conditional Flow Fields

**arXiv ID:** 2612.46515 | [PDF](https://arxiv.org/pdf/2612.46515v1)

**作者:** Ofir Gilad `[一作]` (Ben-Gurion University of the Negev), Moshe Eliasof `[通讯]` (Ben-Gurion University of the Negev)

**关键词:** `Machine Learning` `Representation Learning` `Drug Discovery` `Graph Neural Network` `Flow-based Model` `Graph` `Biomedical Data`

本文研究仅含正例的图学习问题，即模型只能依据观测到的正边进行训练，而无法获取负例或未标注的训练样本，其动机在于真实图中缺失的边可能代表尚未被发现的关系，而非真正的负例。作者提出了 GO-Flow 方法，该方法仅在观测到的正例上拟合条件流模型，并通过对比条件密度与背景密度来对候选边进行排序。当结合在采样的验证非边上进行的数据集自适应选择策略时，GO-Flow 在全部八个链接预测数据集上均优于已学习到的单类基线方法，并在其中七个数据集上与仅含正例的基线方法表现相当或更优，该方法还可进一步扩展至药物—靶点相互作用预测和节点排序任务。作者指出，在额外利用负例或未标注样本进行训练的方法在某些情形下仍然更强，但当隐藏的潜在正边被错误地标注为负例时，这类方法的性能会下降。

---

## 461. A cubic analogue of Niho exponents: decimations of $m$-sequences with four-valued cross-correlation for every prime

**arXiv ID:** 2612.46413 | [PDF](https://arxiv.org/pdf/2612.46413v1)

**作者:** Eda Tekin `[一作]` `[通讯]` (Karabuk University), Eda Tekin (Karabuk University)

**关键词:** `Information Theory`

本文研究了周期为 N = Q³ − 1 的 p 元 m 序列的抽取（decimation），其中 Q = q^r，q = p^e，p 为素数，e ≥ 1，r ≥ 3 为奇数，并确定了其互相关值分布。抽取因子 d 由涉及 q^i + 1 与 q^i Q^j + 1 模 N 的同余条件定义，并对 i 和 j 附加了相应约束。作者证明，当 rj ≢ i (mod 3) 且 q ≢ 2 (mod 3) 时，互相关值恰好取四个值，否则取五个值。对于满足 q ≢ 2 (mod 3) 的固定 (q, r)，四值抽取构成 φ(3r)/2 个等价类，其中没有任何一类包含 Helleseth 与 Li 所列出的无穷四值族中的抽取因子。对每个素数 p 和每个奇数 m ≥ 3，在 F_{p^{6m}} 上至少可得到 m − 1 个这样的等价类，从而在每个素特征下都给出了新的无穷族，回答了 Helleseth–Li 综述中的公开问题 5。当 r = 3 时，这些抽取因子属于 Kasami 型；当 q = 3 时，四值分布与某个已知的三元族相同。作者引入了 Niho 约化的三次类比，将 Weil 和用 F_Q³ 上一个半双线性型的绝对点数来表示，并给出了关于非退化型的 σ-圆锥曲线基数的 Kestenband 定理的一个简短证明。

---

## 462. Large Language Measurement: Stability and Validity in LLM-Assisted Text Coding

**arXiv ID:** 2612.46497 | [PDF](https://arxiv.org/pdf/2612.46497v1)

**作者:** Margaret J. Foster `[一作]` `[通讯]` (National Security Institute, University of Virginia), Margaret J. Foster (National Security Institute, University of Virginia)

**关键词:** `Computation and Language` `Classification` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了使用大语言模型（LLM）进行文本编码的稳定性与有效性问题，指出验证LLM生成的标注仍然成本高昂，并会重新引入人类注意力这一瓶颈。作者探讨了能否将一致性信号——例如不同编码运行之间以及不同模型之间的一致性——作为无需人工标注的验证指标，并在涵盖医学、法律和社会科学的语料库上检验其信息量。他们发现，文档之间和语料库之间的差异对编码准确率变异的解释远大于所测试的五个模型之间差异的贡献，而各语料库在文档长度、专业词汇以及应用编码方案所需判断复杂程度等特征上存在差异。虽然模型在提取某一标签时的一致性有助于研究者识别出值得复核的标签，但一致性对于新数据集准确性的信息量要低得多。为展示LLM编码变异性的实际影响，作者通过变换模型以及评估一致性与稳定性的规则，基于关键材料公共投资记录生成了114个版本的关键材料投资数据集，结果发现这些数据集在关键材料价值链上各类活动的估计分布以及围绕这些估计的不确定性方面存在差异。

---

## 463. When Faster Tokens Slow Down Reasoning: Exact-Decode Early Stopping Beyond Per-Token Approximation

**arXiv ID:** 2612.46492 | [PDF](https://arxiv.org/pdf/2612.46492v1)

**作者:** Chiwun Yang `[一作]`, Xiaoyu Li `[通讯]` (University of New South Wales)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

近似推理方法（如稀疏注意力和量化）虽能加速单个解码步骤，却可能适得其反地削弱推理模型的性能，因为它会诱发更长的思维链，从而触及令牌上限并损失精度。作者证明了一个精确公式，将步骤级误差与链长及准确率联系起来，表明当近似促使模型延长其推导过程时，额外的步骤会以几何级数累积，抵消每个令牌的加速收益，导致整体推理更慢且准确率更低。真实GPU上的评估证实，在此类近似下会出现更长的推理轨迹、成倍增加的截断，以及每获得一个正确答案所需时间停滞甚至变长的现象。为解决这一问题，本文提出了ContraStop方法，该方法保持中间推理过程精确，仅决定何时停止，并将释放出的KV缓存内存重新投入更大的批次；它检验一个停止决策在替换为竞争性答案后是否依然成立，并基于在线停止点进行校准。在统一固定设置下的五个基准测试和四个模型上，ContraStop显著减少了令牌数量和截断次数，同时保持准确率，实现了数倍的加速。

---

## 464. Seeing the Fields: Interactive HTML Modules for Self-Study and a Flipped Electromagnetics Course

**arXiv ID:** 2612.46487 | [PDF](https://arxiv.org/pdf/2612.46487v1)

**作者:** Xuan-Quy Dao `[一作]` (Eastern International University), Ngoc-Bich Le `[通讯]` (Industrial University of Ho Chi Minh City)

**关键词:** `Human-Computer Interaction` `Physics Related`

本文关注电磁学教学对本科生构成的困难：学生必须对无法直接感知的三维、时变矢量场进行推理。作者指出，交互式可视化与主动学习已知有益，而翻转课堂形式恰好能为二者提供空间，但学生在课前通常接触的视频与阅读材料是静态的，无法提供反馈。作者提出以HTML页面作为学习单元——即一个可在浏览器中打开的单一文件，内含理论、排版公式、实时仿真、例题以及带答案解析的自我测评小测验——并据此建设了一个由45个此类交互模块构成的开放门户，内容与一部广泛采用的教材相配套，并将其应用于翻转电磁学课程，同一批页面同时用于自学、课堂演示与复习。在与采用传统讲授的往届学生的准实验比较中，期中与期末考试成绩未显示出两组之间的可检测差异，百分制下平均差为0.8分，95%置信区间为−7.7至9.1，这意味着鉴于样本规模较小，两个方向上的中等效应仍有可能。作者强调，该工作展示了HTML如何为学生提供单一、可免费访问的场所，使其能够按自己的节奏可视化场、操控场并检验理解，且无需许可证或软件安装，相关模块已作为开放教育资源发布。

---

## 465. Meet-in-the-Middle Meets Guess-and-Determine Rebound: Applications to AES

**arXiv ID:** 2612.46496 | [PDF](https://arxiv.org/pdf/2612.46496v1)

**作者:** Qingliang Hou `[一作]` (Tsinghua University), Xiaoyang Dong `[通讯]` (Tsinghua University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency`

本研究针对AES反弹攻击中高轮数入向（inbound）阶段的难题——Bouillaguet、Derbez与Fouque提出的猜测-确定（GnD）求解器中密集的非线性循环以及严重的回溯开销限制了密码分析效率——提出了一个统一的反弹攻击框架。该框架在猜测-确定入向阶段中嵌入中间相遇（Meet-in-the-Middle）技术，通过线性化活跃的S盒，并同时支持直接切片式中间相遇与商空间中间相遇两种策略，从而高效地打破非线性循环并消除回溯开销。应用该框架，作者在多个AES变体上取得了显著的实际突破：在选择密钥区分器方面，9轮AES-128的时间复杂度由2^55（Fouque等人，CRYPTO 2013）降至2^43.8，完整14轮AES-256的时间复杂度由2^88（Dong等人，TOSC 2025）降至实际可行的2^36；对于完整12轮AES-192，作者发现了一条新的稀疏截断差分特征，并首次给出了时间复杂度为2^40的实际选择密钥区分器；对于Rijndael-256，作者给出了时间复杂度为2^100.05的13轮选择密钥区分器；此外，针对类AES哈希函数，作者首次实现了对12轮AES-256-MMO/DM时间复杂度为2^36的实际自由起始碰撞攻击。

---

## 466. Obstacle Shape Optimization with Differentiable Voronoi Mesher

**arXiv ID:** 2612.46453 | [PDF](https://arxiv.org/pdf/2612.46453v1)

**作者:** Nikolay Yavich `[一作]` (Artificial Intelligence Center, Skolkovo Institute of Science and Technology), Vladimir Vanovskiy `[通讯]` (Artificial Intelligence Center, Skolkovo Institute of Science and Technology)

**关键词:** `Artificial Intelligence` `Optimization` `Mesh` `Physics Related`

本工作提出了一种用于流体流动中障碍物形状优化的全可微分框架，将网格生成、离散系统组装、稀疏线性求解和阻力评估集成到一个端到端的可微分管线中。该架构耦合了Voronoi网格、有限体积离散化和L-BFGS优化，从而构建出高度可靠的求解器。通过Stokes流进行的数值实验证实，该方法在不同的形状初始化条件下均能稳定收敛。

---

## 467. Bio-MATR: Rhythm-Aware Spectral Encoding and Sensitivity-Guided Reconstruction for EEG Representation Learning

**arXiv ID:** 2612.46472 | [PDF](https://arxiv.org/pdf/2612.46472v1)

**作者:** Xinyuan Hu `[一作]` (Northwestern Polytechnical University), Junwei Han `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Representation Learning` `Anomaly Detection` `Convolutional Neural Network` `Transformer` `Auto Encoder` `Time Series` `Biomedical Data` `Alzheimer's Disease`

脑电图异常既可表现为瞬时的波形改变，也可表现为持续的节律性改变，因此需要能够同时刻画时间形态与频谱结构的表示方法。虽然辅助重建有助于保留此类信息，但仅依靠逐点误差无法依据扰动对时间统计量与频谱统计量的不同影响加以区分。为此，本文提出Bio-MATR（生物节律掩码注意力与时间重建），它是一种非对称架构，将节律感知的频谱编码与辅助时间重建耦合起来。具体而言，节律频谱注意力模块对神经生理频段内的通道依赖关系进行建模，而多尺度残差通路与时间卷积注意力则负责保留并重建波形细节。本文还引入了时频一致性目标，将频谱重建与敏感度引导的误差惩罚相结合：以时间频散和频谱频散的梯度定义一个子空间，使落入该子空间的重建误差接受额外惩罚，并通过局部分析刻画了该方法对时频不确定性乘积变化的控制作用。在基于TUEV的二分类癫痫样事件分类以及基于APAVA和ADFTD的阿尔茨海默病及相关痴呆分类任务中，Bio-MATR取得了92.51%、84.27%和50.91%的宏平均F1分数，分别比所评估的最强基线高出1.11、2.34和1.75个百分点，表明敏感度引导的辅助重建对于跨异质性异常模式的脑电图分类是有效的。

---

## 468. Deterministic Addresses Constrain Reads, Not Ordinary Writes: Deletion Boundaries in Conditional-Memory Language Models

**arXiv ID:** 2612.46491 | [PDF](https://arxiv.org/pdf/2612.46491v1)

**作者:** Nikolaos Komianos `[一作]` (Enloq), Pranadarth Prakash `[通讯]` (Enloq)

**关键词:** `Machine Learning` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文研究了在条件记忆语言模型的确定性 n-gram 地址表中擦除特定行，是否会移除已学到的映射同时保留其他映射。作者对经过记忆模块改造的预训练 Pythia（410M、1.4B）与 Qwen2.5（0.5B、1.5B）模型进行稀有字符串的单 token 续写拟合，随后通过组件替换与受控的行级干预来检验存储位置。在 Pythia 上，当适配后的骨干网络与干净记忆模块配对时仍能保留该映射，但替换记忆组件后，在全部十次运行中均无法迁移任何成功率；这一结果在某个原生 388M 检查点的四次合格运行中同样成立，其记忆旁路使干净困惑度上升 21.49%。在较高的表学习率下，整表依赖可能与"擦除其最终寻址行即无法删除映射"这一现象并存；在其中一次运行中，整表恢复使攻击成功率从 95.1% 降至零，而对最终行置零仍保留 94.8%，且在最高的 BF16 表学习率下，干净困惑度在 410M 上上升 8.0%、在 1.4B 上上升 7.1%。当写入被限制在寻址行内时，针对特定目标的移除在各模型上平均达到 98.3 至 100 个百分点，且在所测试条件下，被删除的映射在随后 512 个优化步中始终保持缺失。在一项共存实验中，两个行内受限的映射共享八行，将较早映射的完整地址置零会在四次运行中的四次里同时擦除两者，而仅恢复其独占行则可将较早的响应降至 1,024 条提示中最多命中一次，并在全部四次运行中保留较新的映射；这些结果共同区分了组件级依赖与选择性删除的两项要求——移除目标以及保留其他条目。

---

## 469. When the Gate Does Not Gate: Bounded Memory Injection with Normalized Direction for Vision-Language-Action Models

**arXiv ID:** 2612.46477 | [PDF](https://arxiv.org/pdf/2612.46477v1)

**作者:** Huawei Ji `[一作]` (Shanghai Jiao Tong University), Cheng Deng `[通讯]` (University of Edinburgh)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Image` `Text` `Multimodality` `Sequential`

记忆依赖型操作任务要求机器人依据已不再可见的视觉线索采取行动，而现有的记忆增强视觉-语言-动作（VLA）模型通常从外部记忆库中检索历史信息，并通过门控残差机制将其注入当前表征。作者表明，这种门控在常见设计下往往会退化，或饱和或坍缩至零，丧失其随输入变化的能力，从而将注入强度的控制权转移给记忆投影，削弱了记忆融合。他们将该失效归因于门控与投影之间的尺度耦合：由于训练仅约束二者的乘积，门控值既不能反映也不能界定注入强度。为解决这一问题，作者提出了BIND-VLA，该方法通过将记忆投影相对于当前表征进行正交化并归一化，使其仅决定更新方向，从而解耦了记忆更新的方向与幅度；同时由门控设定固定更新预算的比例，使门控可辨识并对记忆注入形成显式约束。此外，BIND-VLA将每个历史时间步压缩为单个记忆词元，并将历史置于主干网络之外，保持输入长度不变。在九项MIKASA-Robo记忆任务上，BIND-VLA取得了38.4%的平均成功率，比相同架构下的点积门控融合高出6.0个百分点；其门控的变异系数约为50%，而点积门控低于5%，且将门控固定为其均值会使平均成功率下降9.2个百分点，证实了门控变异性的功能重要性。在历史很少被需要的LIBERO上训练时，门控会恰当地关闭记忆，BIND-VLA达到92.4%，与无记忆策略的92.2%相当。

---

## 470. Scaling General Architectures and Optimizers with Automatic Parameterization

**arXiv ID:** 2612.46437 | [PDF](https://arxiv.org/pdf/2612.46437v1)

**作者:** Shikai Qiu `[一作]` (New York University), Andrew Gordon Wilson `[通讯]` (New York University)

**关键词:** `Machine Learning` `Hyperparameter Search` `Optimization` `Computational Efficiency` `Transformer`

本文探讨神经网络超参数（如初始化、学习率等）应如何随宽度、深度、上下文长度或批量大小进行缩放的问题，并指出现有的缩放规则均是针对特定架构、优化器和缩放维度分别推导得出的。作者证明，这些看似各异的规则——包括用于宽度的 μP、用于深度的 Depth-μP 与 CompleteP，以及用于批量大小的 SDE 模型——都源自一个统一的原理，即"最大平衡"（maximal balance）。该原理要求：在规模增大至极限的过程中，非线性指令输入的任何一项贡献（无论来自初始权重、权重的更新量，还是诸如 Adam 中 ε 这样的常数）都不应变得可以忽略，这一条件同时也能保证稳定性。基于该原理，作者提出了自动参数化方法（AutoP），它是一种通用表述，可将该原理转化为关于所有超参数指数的不等式并自动求解。AutoP 成功地在各种架构和优化器下复原了 μP、深度缩放规则以及 SDE 批量大小规则，并在缺乏公认规则的场景中发现了新的缩放规律，例如 Lion 优化器中学习率与批量大小呈线性关系，以及 Hyperball 中学习率随宽度平方根倒数衰减。当应用于 HuggingFace Transformers 库中全部 35 个 Flax 模型族时，AutoP 为每个模型族都找到了唯一的缩放规则；在作者训练的全部十二个模型族中，该规则下的最优学习率可跨宽度迁移，且其规则还能在十七种不同的优化器之间迁移最优学习率。作者将 AutoP 类比为自动微分，认为它取代了易出错的缩放规则手工推导与实现过程，使从业者能够直接基于训练代码对新架构和新优化器进行缩放。

---

## 471. Shared core, local voices: scientific sourcing across multilingual Wikipedia

**arXiv ID:** 2612.46581 | [PDF](https://arxiv.org/pdf/2612.46581v1)

**作者:** Arie Stoliarsky `[一作]` (University of Haifa), Teddy Lazebnik `[通讯]` (University of Haifa)

**关键词:** `Digital Libraries` `Text`

本研究考察维基百科上各自独立的语言社群是否将相同主题建立在相同的科学基础之上，以及谁的科学获得了可见性，方法是对跨英语、德语、法语、俄语、日语和希伯来语六个版本共有的92,656篇文章进行分析，并将其参考文献与OpenAlex进行匹配。在结构层面，各版本表现出相似性，呼应了各学科常见的引用惯例：所有版本都主要引用研究论文、大学、美国的研究成果以及少数知名期刊。但在内容层面则存在差异：英语维基百科拥有规模最大且被引最高的参考文献基础，每个版本都引用了大量独有的学术文献，且五个非英语版本相对于其整体参考文献份额而言，都 disproportionately 地偏好来自其对应国家的研究。环境研究被确认为跨国条目中被引用最广泛的文献。作者得出结论：多语言维基百科版本共享一种共同的科学权威架构，但同时通过语言、地理和制度的透镜过滤出部分不同的科学。

---

## 472. FastCSA: A Fast Compressed Suffix Array Using High-Order Entropy Space

**arXiv ID:** 2612.46590 | [PDF](https://arxiv.org/pdf/2612.46590v1)

**作者:** Hongwei Huo `[一作]` (Xidian University), Jeffrey Scott Vitter `[通讯]` (Tulane University and University of Mississippi)

**关键词:** `Data Structures and Algorithms` `Compression` `Computational Efficiency` `Retrieval` `Text`

压缩后缀数组（CSA）与小波树长期以来一直是全文索引的基础工具，能够达到渐近最优的高阶熵空间界。本文研究了在不依赖小波树的情况下能否实现快速CSA，同时保持有竞争力的空间效率。作者提出了HEF——一种新型编码，用于捕捉归一化子列表及子列表块增量序列中的模式，并结合能适应异构块尺度行为的互补块级编码。基于该方法，他们提出了FastCSA，一种压缩后缀数组数据结构，它消除了GeCSA二阶空间项中的对数因子，并改进了Sadakane CSA的O(t log log σ)二阶项。对于定义在大小为σ ≤ t的字母表上的长度为t的文本，FastCSA对所有k ≤ α log_σ t − 1（常数0 < α < 1）占用t H_k(T) + 3t + o(t)比特，其中H_k(T)为k阶经验熵。尽管该理论界包含一个Θ(t)的二阶开销，而基于小波树的方案可以避免这一开销，但在一般文本、高度重复数据以及大型WikiText语料库上的实验表明，FastCSA实现了有竞争力的空间占用，并且检索速度显著快于当前最先进的索引，通常能带来数倍乃至数量级的加速，在重复文本上尤为明显。源代码已公开发布。

---

## 473. SPOF-Bench: Matched-Budget Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and System-1 Decision Models

**arXiv ID:** 2612.46406 | [PDF](https://arxiv.org/pdf/2612.46406v1)

**作者:** Zidan Zhu `[一作]` `[通讯]` (Universal Artificial Intelligence Research Institute Inc.), Zidan Zhu (Universal Artificial Intelligence Research Institute Inc.)

**关键词:** `Computation and Language` `Benchmark` `Computational Efficiency` `Anomaly Detection` `Optimization` `Large Language Model` `Agentic AI` `Graph` `Sequential` `Finance Related`

企业风险主体在名义上冗余的供应商共享同一未被观测到的上游组件时，可能遭遇相关性中断，然而大多数多期基准仅用单一终端分数概括轨迹，并将工具调用型大语言模型与单次前馈的"系统1"决策模型分开评估。为填补这一空白，作者提出SPOF-Bench——一个开放的确定性承保基准，构建于隐藏的二跳与三跳供应商图之上，其上游核心会退化，供应商会在中期重新接线且不披露新的目标对象。该基准采用带密钥的SHA-256状态分叉、14项防捷径检查，以及零离线重放差异的固定清算蒙特卡洛Run-off估值方法，并在统一的探测预算下，于64个配对世界、28万美元起始模拟资本的环境中评估了10个工具调用型大语言模型、11个系统1决策模型以及一个经典的预算化贝叶斯隐马尔可夫滤波器。在工具调用型大语言模型中，Gemini 4 Neon、Claude Opus 5.5与GPT-6.3-Astra取得了几乎相同的陷阱选择性（56.7–57.9个百分点），但由于承保姿态与主动退出纪律的差异，其平均净财富相差21.88万美元模拟资本。预算化贝叶斯滤波器比规则启发式方法高出7.58万美元模拟资本，并在11个交互式系统1模型中胜过9个；而自适应前沿推理在三跳供应商漂移情形下表现最佳。值得注意的是，在单次前馈模型中，Perplexity Decider V1.2以仅0.37美元的API总账单费用，达到了中上游大语言模型的财富水平（+38.57万美元模拟资本），按运行日期定价计算，这一成本比排名第一的Gemini 4 Neon低138倍，比付费的中游大语言模型GLM-5.4和Qwen4-Max低50至78倍。配对的全上下文评估与固定期望值信念审计进一步将行动头部的控制误差与原始概率失准区分开来。

---

## 474. Where Should Capacity Go? Rethinking Channel Pruning in Mixture-of-Experts Language Models

**arXiv ID:** 2612.46404 | [PDF](https://arxiv.org/pdf/2612.46404v1)

**作者:** Xinpei Gao `[一作]` `[通讯]` (University of Science and Technology of China), Xinpei Gao (University of Science and Technology of China)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

本文研究了在混合专家（MoE）语言模型中进行专家内通道剪枝时，如何在严格的全局剪枝预算下将容量合理分配至各专家与各层的问题，并指出已有方法通常采用统一的专家宽度，或将容量分配与校准统计量相耦合。作者提出了HARP框架，该框架通过一种无需校准的层次化容量分配器（HCA）将容量分配与通道选择解耦：HCA依据预训练权重的集中程度推导各层与各专家的优先级，并分配三种与硬件对齐的宽度档位，同时兼容现有的通道打分方法，并支持GPU上的高效分组矩阵乘法。在三个MoE模型和八个基准测试上，将统一分配替换为HCA后，在50%剪枝率下，Qwen3与Qwen3.6上三种打分方法的平均保留性能（MRP）提升了9.2至15.9个百分点。在固定层预算与宽度分布的条件下与基于WikiText-2路由频率的基线相比，路由频率方法取得了更低的留出文本KL散度，但在平均数学与代码准确率上落后于HARP，在Qwen3上低26.1个百分点，在Qwen3.6上低33.9个百分点。可选的SP秩锚定机制在测试的48种校准设置中的46种进一步提升了MRP。在硬件效率方面，使用单张NVIDIA H20时，HARP节省27–30 GiB显存，并在批大小1–16范围内实现1.13–1.26倍的预填充加速和1.02–1.21倍的端到端加速。

---

## 475. GrC-SAM2: Granularity-Driven Sequential Three-Way Decisions for SAM Mask Refinement

**arXiv ID:** 2612.46537 | [PDF](https://arxiv.org/pdf/2612.46537v1)

**作者:** Qiyang Yu `[一作]` (Southwest Petroleum University), Xiaoqi Pang `[通讯]` (Sichuan Technology and Business University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Computational Efficiency` `Image` `Benchmark`

由SAM、SAM2等可提示基础模型生成的初始掩码，尽管整体精度较高，却常常同时存在假阳性与假阴性，而现有的补救手段（如全局重解码器）可能侵蚀本已正确的内部区域，基于阈值的静态误差图则无法区分决定性的局部编辑与需要更细致检查的模糊情形。为解决这一问题，作者提出GrC-SAM2，一种粒度驱动的序列式三支决策框架，可在不相交的空间粒度上实现免提示的掩码精炼。该方法分阶段进行：首先由全局条件化的定位步骤筛查区域级的遗漏与误报质量，形成稀疏的初始前沿，使可靠区域保持不变；随后，活跃粒度读取共享的预层状态，将精炼记忆与空间频率线索相结合，以沿复杂轮廓分离方向性的像素误差；最后，由粒度诱导的风险准则权衡编辑风险与工作量成本，选择接受、双向修订或暂缓，并通过同步更新保持顺序不变性。在涵盖标准图像与多百万像素图像的三个基准上，作者报告GrC-SAM2能够改善初始掩码，同时保护准确内部区域免受全局过度编辑的影响。他们进一步报告，风险定价的暂缓策略在高分辨率场景上相较双向控制取得显著增益，并在粗粒度已足够时停止低回报的细分，从而使粒度驱动的三支裁决成为一种轻量、免提示的机制，可兼顾分割保真度、编辑安全性与计算成本。

---

## 476. A Tight 4-Approximation for Generalized Min-Sum Set Cover via Bidirectional Kernel Rounding

**arXiv ID:** 2612.46663 | [PDF](https://arxiv.org/pdf/2612.46663v1)

**作者:** Xiaoyu Sheng `[一作]` (City University of Hong Kong), Ruilong Zhang `[通讯]` (City University of Hong Kong)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文针对广义最小和集合覆盖（GMSSC）问题给出了一个确定性 4-近似算法。在该问题中，需要对超图的顶点进行排序，以最小化覆盖时间之和的加权值，其中每条超边由其第 k_e 个顶点所覆盖。这一结果与 Feige、Lovász 和 Tetali 所证明的最小和集合覆盖特例（即 k_e=1 时）无法取得 (4−ε)-近似的 NP-困难性结果相匹配，并且改进了此前最好的近似比：Bansal、Batra、Farhadi 和 Tetali（SODA 2021）给出的 4.642，以及 Bhangale 和 Zhang（ICALP 2026）给出的 4.509。该算法基于 Bansal、Gupta 和 Krishnaswamy（SODA 2010）提出的经典背包覆盖线性规划（knapsack-cover LP）表述。其关键技术创新是双向核舍入（BKR），它不同于以往工作中所使用的线性调和核——那种核将过去的 LP 赋值累积为某个顶点的调度概率。BKR 则将这一向后看的核与一个向前看的核相配对，后者衡量将剩余赋值提前所带来的代价，并以非线性方式将二者结合，使得未来的赋值决定需要多少已累积的质量才能确定性地调度一个顶点，最终给出 4-近似的保证。

---

## 477. The Cost of Incomplete Schemas: Write-Time Reconciliation in LLM-Agent Memory Systems

**arXiv ID:** 2612.46553 | [PDF](https://arxiv.org/pdf/2612.46553v1)

**作者:** Abhishek Chauhan `[一作]` (Independent Researcher), Jawid Baktash `[通讯]` (Technical University of Munich)

**关键词:** `Computation and Language` `Data-Centric Learning` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文研究了在LLM智能体记忆系统中，为使写入时协调（write-time reconciliation）安全进行，声明式模式（declared schema）必须提供哪些信息——在此类系统中，由代码而非模型决定一条新陈述替换了什么，从而为每个键维护唯一的当前值。作者使用Vayl（一个开源记忆层，其协调规则与模式可独立变化）开展实验，发现采用脚本化抽取器时，该规则能清除未关联更新所遗留的全部过期值（200/200条轨迹），但在名称发生漂移时会失效，并从未声明的列表中删除有效条目（600/800条）。在使用三种真实抽取器（Claude Haiku 5.5、Claude Sonnet 5.6、Qwen3.5-9B；共22,266次调用）时，对列表仅按名称声明槽位的效果比完全不声明更差，有效条目丢失率分别从6.1%升至16.7%、从0.6%升至38.3%、从31.7%升至82.2%；加入别名并标记列表槽位后，丢失率降至0%、0%和1.7%。在StaleBench的200条真实变化事实上，结果好坏参半：命名槽位使其中两个模型丢失更多当前值，但对第三个模型略少，这主要是因为Claude系列模型会保留未标记的矛盾以供复核；而将每个槽位都声明为列表，会使采用声明名称的两个模型几乎全部已结束的值保持活跃，对第三个模型则影响不大。作者还提出一种让较新的普通陈述获胜的规则，在这些事实上选定该规则并在200条新事实上测试，在事实仅有一个当前值的情形下（Haiku、不作任何声明），遗漏的当前值从47%降至3%。作者据此得出结论：模式必须声明多重性（multiplicity），而不仅仅是名称，且抽取器必须采纳该声明；附录中还包含与Mem0和Graphiti的初步对比实验。

---

## 478. From Queries to Missions: Learning When and What to Assess in Disaster Agents

**arXiv ID:** 2612.46636 | [PDF](https://arxiv.org/pdf/2612.46636v1)

**作者:** Jianlong He `[一作]` (Wuhan University), Chaofeng Chen `[通讯]` (Wuhan University)

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Optimization` `Large Language Model` `Agentic AI` `Multimodality` `Benchmark`

现有的地理空间智能体基准通常评估智能体如何解决由专家指定的问题，而未检验一项更上游的能力：在没有任务特定请求的情况下，当新的观测数据到达时，智能体能否自主判断应当启动哪些灾害影响评估。本工作将"任务驱动型灾害评估"形式化为一项任务——智能体在一项常设任务指令下，于收集证据并汇报结果之前，先选定一个可能为空的评估集合——并提出了MiDA-Bench基准，该基准涵盖六类评估，包含1,359个训练场景和500个评估场景，提供经专家验证的启动标签、可复现的地理空间工具，以及对评估选择、证据获取和证据支撑报告三个阶段分别进行的评估。对13个通用大模型的实验揭示出显著挑战，其中表现最强的模型也仅取得45.51%的严格证据支撑完成率。作者还提出了MATER，一个"决策优先"的参考智能体，其选择微F1值达88.09%，严格证据支撑完成率达65.97%，表明专为该任务设计的架构能够在这一任务上大幅超越通用模型。

---

## 479. TempusRADAR: Exploiting Multi-View Complementarity by Inferring Target-Forecast Geometry for Time Series Forecasting

**arXiv ID:** 2612.46635 | [PDF](https://arxiv.org/pdf/2612.46635v1)

**作者:** Lin Zhang `[一作]` (Southwestern University of Finance and Economics), Rui Cheng `[通讯]` (Southwestern University of Finance and Economics)

**关键词:** `Machine Learning` `Optimization` `Time Series` `Benchmark`

Web规模系统中的多元时间序列呈现出多样的时间模式，这促使人们利用互补的结构化视角来进行预测，但现有方法通常通过预设规则（如选择、凸加权或残差校正）来聚合各视角的预测结果，而这些规则各自偏好特定的目标—预测配置。由于目标值可能位于可用预测值的附近、之间或之外，固定的聚合行为会限制多视角多样性向预测增益的转化。为解决这一问题，作者刻画了目标—预测几何关系以形式化这些多样配置，并提出了TempusRADAR框架，该框架显式推断这一几何关系，从而实现多视角预测的自适应聚合。TempusRADAR将位置对齐的宏观响应与动态响应作为异质证据加以保留，用于估计条件目标分布，并通过几何引导的监督将概率质量导向目标所处的相对区域，最终预测经由基于期望的读出方式获得。在七个基准数据集上的实验表明该方法具有强大的预测性能，消融实验与受控分析也验证了该框架在利用多视角互补性方面的有效性。

---

## 480. Knowledge-Driven Security Policy Refinement: Extensible and Adaptive Network Enforcement for Evolving Security Contexts

**arXiv ID:** 2612.46614 | [PDF](https://arxiv.org/pdf/2612.46614v1)

**作者:** Davide Colaiacomo `[一作]` (Politecnico di Torino), Cataldo Basile `[通讯]` (Politecnico di Torino)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Optimization` `Graph`

本文研究了大型异构网络中安全策略细化的难题：高层安全意图必须被转化为配置规则，由这些规则共同决定每个意图以何种方式、在何处得以实施；同时，不断演进的安全需求、可用知识以及网络状况都要求对先前部署的规则进行修订。作者提出了一种知识驱动的自适应细化方法，将通用细化逻辑与意图解释知识及安全控制能力模型解耦，从而在无需修改核心细化逻辑的情况下，通过从不断演进的网络安全威胁情报中生成解释性知识来支持新的实施需求类型。该方法还跟踪每条已部署规则所服务的需求及其实施位置，使系统能够在实施发生变更时保留必要的防护。作者通过原型系统KIRANE对该方法进行了验证，该系统能够从威胁情报中推导实施需求，并在一个仿真的类企业网络（含异构安全控制）环境中完成测试。结果表明：所评估的禁止性策略得到了正确实施，可通过知识扩展支持额外的需求类型，能够识别无法实施的意图，对共享防护实现了一致的管理，并在重新分配后实现了规则的选择性撤回。

---

## 481. When Does Learning Matter? Evaluating the Benefits and Costs of Learning under Restricted RAN Control

**arXiv ID:** 2612.46626 | [PDF](https://arxiv.org/pdf/2612.46626v1)

**作者:** Gerasimos Papanikolaou-Ntais `[一作]`, Alexandros Kaloxylos `[通讯]`

**关键词:** `Networking and Internet Architecture` `Optimization` `Reinforcement Learning` `Time Series`

许多下行应用要求数据包在截止时间前到达，而可编程无线接入网络允许外部控制器——包括基于学习的控制器——影响基站的资源分配方式，尽管此类控制器通常只能通过受限接口运作，基站仍保留最终调度权。目前尚不清楚，学习式控制何时能够充分优于原生调度和简单确定性规则，从而证明其成本与风险是合理的。作者在模拟的5G新空口（NR）下行场景中，围绕基于学习的每用户资源上限控制研究了这一问题，系统评估了该接口能否影响所需服务、动作能否及时生效、学习控制器是否选择了有用的动作，以及收益是否足以支撑部署。他们在从短时突发到持续过载的匹配流量条件下，比较了原生调度器、确定性上限和学习上限。在持续一秒以内的过载情形下，能够根据观测到的数据包作出反应的学习上限按时交付了13.77%的紧急数据包，而确定性上限为7.23%，原生服务质量排序为99.80%。在一个专门为有利于前瞻预测而构建的场景中（紧急数据与批量数据共享同一条流，且稳定的模式预告了每次突发），学习预测实现了94.97%的按时交付率，而原生服务质量排序为71.13%。所有测试情形均未满足作者设定的完整部署标准，该标准综合考量了绝对交付性能、相对更简单方法的增益以及对背景流量的保护。这些结果表明，只有在原生调度无法识别紧急数据、且可预测的模式留出了足够的反应时间时，基于学习的控制才值得考虑。

---

## 482. DriveSys$^2$: How General-Purpose Agents Share Control with Driving Models

**arXiv ID:** 2612.46665 | [PDF](https://arxiv.org/pdf/2612.46665v1)

**作者:** Zhiliu Liu `[一作]` (Shanghai Jiao Tong University), Junchi Yan `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Multimodality` `Benchmark`

本文提出了DriveSys²框架，用于自动驾驶场景：由一个"系统2"通用智能体决定车辆运动的哪些方面由自己直接控制、哪些交给一个冻结的"系统1"驾驶模型处理，而该系统1模型在智能体两次决策之间持续对新观测作出反应。作者在三个基准上，使用四种系统2智能体和四种冻结的系统1驾驶模型对DriveSys²进行了评估。在Bench2Drive v0.0.3（220条路线）上，GPT-6.3 Astra与SimLingo的组合取得了96.96的驾驶分数（Driving Score），保留了SimLingo原本成功的150条路线中的147条，并额外新增了55条；在193条路线上，该智能体能够在同一次驾驶过程中动态地在完全委托、共享控制和接管之间切换。当以DrivoR作为系统1模型时，同一智能体将HUGSIM的HD分数从32.53提升至67.49。作者还考察了NAVSIM v2的一次性规划设定为何无法刻画前沿智能体在执行过程中利用反馈修正规划的行为，从而指出了该基准评估范式的一项局限。

---

## 483. FuzzLang: Coverage-Directed Acquisition of Paired Compilation-Error Data

**arXiv ID:** 2612.46666 | [PDF](https://arxiv.org/pdf/2612.46666v1)

**作者:** Baodi Shan `[一作]` (Stony Brook University), Johannes Doerfert `[通讯]` (Lawrence Livermore National Laboratory)

**关键词:** `Programming Languages` `Data Synthesis` `Data-Centric Learning` `AI Code Assistant` `Supervised Fine-Tuning` `Large Language Model` `Text` `Benchmark`

从提交记录和代码仓库历史中收集的编译错误数据往往会遗漏训练与评估所需的诊断类别，而获取某一缺失类别的样本既需要能触发该错误的失败程序，又需要一个可成功编译的参照程序。FuzzLang 通过基于覆盖率的编译错误配对数据获取方式（利用源码变异）解决这一问题：一个经过插桩的 Clang 提供诊断目录、观测到的标签以及编译判定预言机，而覆盖缺口则用于指导变异算子的开发、源程序的选择以及编译配置的设置。变异操作会重写已有的源码结构，每个被保留的失败程序都与其可编译的原始版本及产生该失败的编辑操作配对保存。作者利用一个包含 364 个算子的算子库，从 C 和 C++ 源码构建了 146,512 条记录，使覆盖范围从初始数据池中的 694 种诊断扩展到发布版本中 2,657 种目标错误诊断里的 910 种。所有修正后的程序在发布前均重新编译过，对 5,563 条已发布记录进行的独立复核确认：所有原始程序均可编译、所有变异后的程序均编译失败、且每条被选中的诊断都再次出现；记录还区分了单点修复、多点修复和多重故障修复。作为一个修复应用案例，用 4,000 条记录对一个 40 亿参数的模型进行微调，使 508 个按诊断类别留出测试实例中的编译成功数从 35 提升到 192。在与按形状、语言和长度进行匹配采样的对照实验中，覆盖 43 种和 593 种主要诊断类别的训练集在三个配对随机种子上分别平均取得 28.1% 和 36.7% 的编译成功率，各项对比均具有统计显著性（p<0.001），且 JSON 有效性表现相近。

---

## 484. Draft Sparse Attention for Parallel Speculative Decoding

**arXiv ID:** 2612.46644 | [PDF](https://arxiv.org/pdf/2612.46644v1)

**作者:** Ze Feng `[一作]` (Southeast University), Wankou Yang `[通讯]` (Southeast University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Generation` `Transformer` `Large Language Model` `Text`

并行推测解码通过草拟与验证加速自回归生成，但草拟延迟仍会随上下文长度增加而上升。滑动窗口注意力（SWA）虽是缓解此类计算开销的常用方案，却可能丢弃长程信息并降低接受长度。为此，本文提出 DSparse——一种面向高效并行草拟的目标模型对齐稀疏注意力机制。DSparse 采用注意力重构策略，可精确恢复目标模型中已计算得到的注意力权重，无需额外的索引器。基于重构的注意力权重，该方法选取最相关的 Top-K 上下文作为草拟模型中的稀疏键值，从而降低 KV 缓存传输开销与草拟延迟。此外还引入了局部增强组件用于局部依赖建模，使稀疏注意力能够专注于长程上下文检索。在 DFlash 和 DSpark 上的实验表明，DSparse 取得了比 SWA 和 LongSpark 更高的接受长度，甚至优于原生全注意力基线，验证了该方法的有效性。

---

## 485. OmniTree: Overcoming Cross-Motion Optimization Conflicts in Humanoid Motion Tracking via Conflict-Driven Expert Tree

**arXiv ID:** 2612.46645 | [PDF](https://arxiv.org/pdf/2612.46645v1)

**作者:** Ziming Wang `[一作]` (Beijing University of Posts and Telecommunications), Junran Peng `[通讯]` (University of Science and Technology Beijing)

**关键词:** `Robotics` `Robotic Intelligence` `Knowledge Distillation` `Optimization` `Reinforcement Learning` `Mixture of Experts` `Sequential`

通用型人形机器人需要具备能够执行广泛全身动作的运动跟踪策略，但在异质动作上联合训练单一策略往往会产生折中方案：彼此兼容的动作可以被较好地学习，而优化需求相互冲突的动作则欠拟合。这种被称为跨动作优化冲突的失效模式，可通过OmniTree得到解决——这是一个以冲突驱动的专家树为核心的师生框架。在教师阶段，冲突探针估计跨动作优化冲突，并递归地生长出一棵专家树，将相互冲突的动作划分到优化上彼此兼容的分支中；在学生阶段，一种从根到叶的课程式方法将专家知识逐步蒸馏为单一的可部署策略。在宇树G1人形机器人上、涵盖两万余个通用及高难度动作片段的仿真验证中，树结构教师实现了对训练动作库近乎完整的覆盖，而统一的学生策略在已见和未见的高难度动作上，其成功率与跟踪保真度均大幅超越强基线方法。作者进一步展示了该统一策略在真实环境中的部署，表明其能够跟踪超出仿真范围的多样化高难度全身动作。

---

## 486. Tandem: A Unified-Memory Dual-Engine Inference System for MiniMax-H3-Image on AMD Ryzen AI MAX+ 395

**arXiv ID:** 2612.46549 | [PDF](https://arxiv.org/pdf/2612.46549v1)

**作者:** Di Hu `[一作]`, Shan Yang `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Diffusion model` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

Tandem 是一个专为在 AMD Ryzen AI MAX+ 395 平台上运行 Comfy-Org W8A8 ConvRot 量化版 MiniMax-H3-Image 扩散 Transformer 而构建的推理系统，该平台配备 40 个计算单元（CU）的 RDNA 3.5 集成 GPU、32 个 AIE 的 XDNA 2 NPU 以及 128 GB 统一内存。该系统将 50 个块的 DiT 的四个线性投影以及经过剪枝的 50 层 Qwen3-VL 文本编码器量化为 int8 权重与 int8 激活，并采用 256 维 Hadamard 旋转和逐通道缩放，而注意力机制、逐元素运算以及 VAE 仍保持 bf16（VAE 权重为 fp16），使 DiT 与文本编码器的合计显存占用为 48.1 GB。Tandem 的关键协同设计要素包括：采用 256 字节对齐并通过 mmap 与 hipHostRegister 映射的 safetensors 打包文件、在 iGPU 上执行的 int8 GEMM 与原始 WMMA bf16 注意力、在 NPU 上执行的常驻 B/流式 B int8 GEMM（产生原始 int32 累加结果），以及采用共享 XRT userptr 输出缓冲区和单次舍入 iGPU 消费端的 N 路拆分双引擎调度器，从而在任意激活缩放条件下保证双引擎模式与仅 iGPU 模式之间的输出逐位一致。在 2048² 分辨率、6 步生成、5 个提示词子集（每引擎 15 次冷启动）的设置下，Tandem 将冷启动墙钟时间从 135.53 秒（SGLang int8）降至 30.28 秒（加速 4.48 倍），去噪时间从 35.83 秒降至 26.76 秒（1.34 倍），VAE 时间从 3.67 秒降至 1.60 秒（2.29 倍）。在 1024² 分辨率下，冷启动墙钟时间从 111.31 秒降至 8.94 秒（12.46 倍，属加载主导场景），去噪时间从 24.55 秒降至 6.81 秒（冷启动 3.60 倍；在进程复用诊断中稳态为 8.33 秒，1.22 倍），VAE 时间从 0.75 秒降至 0.33 秒（2.26 倍）。与使用相同权重的 SGLang int8 相比，质量对比显示在 2048² 灯塔提示词上 PSNR 为 29.42 dB（SSIM 0.966，LPIPS 0.035），在 1024²/2048² 的 5 提示词子集上平均为 20.64/22.10 dB，且 Tandem 具备逐位可复现性，双引擎与仅 iGPU 模式的完全一致性。作者指出，bf16 未纳入评估，且质量仅与相同权重的 SGLang int8 进行对比；他们另外还报告了一个 20 提示词矩阵、跨形状微基准测试、消融实验、负面结果以及一个源码开放的工件包。

---

## 487. Understanding the Role of History in Time Series Foundation Models

**arXiv ID:** 2612.46637 | [PDF](https://arxiv.org/pdf/2612.46637v1)

**作者:** Xilin Dai `[一作]` (Chinese University of Hong Kong), Qiang Xu `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Machine Learning` `Representation Learning` `Explainability and Interpretability` `Transformer` `Time Series`

本文研究了预训练使时间序列基础模型从更长历史中学到了什么，其动机源于这样的观察：同一近期趋势在不同领域中可能需要相反的预测。作者假设预训练教会模型从过去的状态转移中推断当前系统的动力学，并由隐藏状态在不同当前状态下引导预测。在四个留出领域的完整历史上进行实验，他们发现，在三个领域而非一个领域上训练 Transformer，在配对历史条件下可将平均误差降低 9.8%，在训练期间对早期片段进行洗牌后则降低 13.6%，并且无论使用一个还是三个训练领域，配对都能降低误差。在受控系统中，两组模型从状态对之间具有相反相关性的模式中学习，同一种历史编辑会使另外两个状态处的平均预测差异向相反方向移动；对相同的训练模式重新分组会同时改变它们的跨度和相关性。在使用显式状态分箱、密集监督信号和共享滞后的设置下，在更宽模式集合上训练的模型在给定 256 个观测值时，将未见模式上的下一步均方误差降低了 22%。

---

## 488. FlashLVSM: A Constant-Time View-Synthesis Transformer

**arXiv ID:** 2612.46632 | [PDF](https://arxiv.org/pdf/2612.46632v1)

**作者:** Younggeun Lee `[一作]` (Sungkyunkwan University), Eunbyung Park `[通讯]` (Yonsei University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Generation` `Representation Learning` `Transformer` `Image` `Multimodality`

FlashLVSM 针对潜在场景表示方法在新视角合成中的问题展开研究：此类方法虽能将多视角观测编码为学习特征，无需预定义几何基元或渲染操作，前景可观，但在采用现代 Transformer 架构实现时，渲染开销会迅速增长，因为每个目标 token 都必须通过深度神经渲染器反复关注数量不断膨胀的源 token 集合。作者提出了一种常数时间的视角合成 Transformer，其建立在四项互补的设计原则之上：更具三维表达能力的潜在表示，使解码器可在不损失质量的前提下保持轻量；对空间上连贯的源视角分组进行独立编码，并为每个目标选取最相关的分组；目标感知的 token 剪枝以减少源 token 数量；以及混合精度推理以加速解码器计算。这些机制共同确保神经渲染器的计算开销在完成分组检索后与源视角数量无关。FlashLVSM 在单张消费级 GPU 上以 188 FPS 渲染 256×256 图像，在输入视角从 32 增至 256 的过程中保持恒定速度，并在 256 视角时比 LagerNVS 快 100 倍以上。尽管计算开销大幅降低，FlashLVSM 的渲染质量仍始终优于 LagerNVS，PSNR 最高提升 7.84 dB。

---

## 489. PECO ontology for food safety domain applied in systems automating systematic literature reviews

**arXiv ID:** 2612.46613 | [PDF](https://arxiv.org/pdf/2612.46613v1)

**作者:** Radosław Pytlak `[一作]` (Warsaw University of Technology), Anna Wróblewska `[通讯]` (Warsaw University of Technology)

**关键词:** `Information Retrieval` `Text` `Review/Survey Paper`

本文探讨了食品安全领域系统文献综述（SLR）中构建有效检索策略的挑战，其中研究问题的表述质量直接决定了能否在文献数据库中找到合适的资料来源。作者聚焦于PECO形式化框架——即研究对象（Population）、暴露因素（Exposure）、比较/对照（Comparison/Control）和结局指标（Outcomes）——将其作为将综述问题分解为定义明确组成部分的结构化框架。研究构建了一个本体，其概念表示良好表述的SLR问题的核心要素，并专门针对食品安全领域进行了定制。作者指出，以逻辑运算符连接的关键表达式形式向文献数据库提出的问题，若依照此类形式化框架加以结构化，将获得更好的检索效果。所提出的本体及其配套应用工具，能够将研究问题中识别出的本体术语映射至PECO的相应类别，从而实现对文献数据库更恰当的检索查询。

---

## 490. DrugArc: Evaluating AI Agents from Scientific Investigation to Drug Development Decisions

**arXiv ID:** 2612.46573 | [PDF](https://arxiv.org/pdf/2612.46573v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Drug Discovery` `Agentic AI` `Biomedical Data` `Benchmark`

DrugArc 是一个以肿瘤学为主导的基准测试集，涵盖治疗发现与开发的七大领域共 191 项研究任务，旨在评估 AI 智能体在从科学探究到药物开发决策这一完整链条上的表现。每项任务均要求完成证据获取、定量分析、生物学或临床解读，并在适当情况下提出有依据的下一步研究行动，同时配备任务专属评分标准，用以区分分等级的科学表现（标准成功率，CSR）与任务成功率（TSR，即满足全部必需科学标准的运行次数占比）。在由九个模型评估的 95 项配对任务中，平均归一化科学任务得分介于 29.3 至 81.4 分（满分 100）之间；在对 24 项任务、八个模型进行的重复评估中（经恢复后得到 384 个带数值评分的分配结果），CSR 为 53.5%，而 TSR 仅为 18.5%（71/384），且在 44 次得分不低于 75/100 的运行中，有 13 次未能满足某项必需标准，说明高分并不保证任务被完整完成。另一项互补的九模型比较在 21 项配对任务上评估了 CSR 与 TSR；一项示例性生物标志物任务展示了该基准测试检验科学判断力的能力：通过比较 CD73 表达分层间的治疗效果，支持保留该标志物用于前瞻性评估，而非基于探索性亚组信号限制入组条件。作者利用案例审计与判断依赖图来区分真正的科学进展与尚未解决的证据需求，并将 DrugArc 定位为一个用于评估严谨科学探究以及推进治疗发现与开发所需判断力的综合框架。

---

## 491. Beyond the Chief Complaint: Learning to Ask What Matters for Diagnosis

**arXiv ID:** 2612.46587 | [PDF](https://arxiv.org/pdf/2612.46587v1)

**作者:** Xuhui Zheng `[一作]` `[通讯]` (Ant Group), Xuhui Zheng (Ant Group)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Biomedical Data` `Sequential` `Benchmark` `Electronic Health Records`

本文研究如何训练一个人工智能访谈者，使其在就诊前提出具有诊断价值的提问。其研究动机在于：仅依据评分建议无法区分"更好的提问"与"对相同事实的更好利用"，也难以就应奖励哪些提问提供指导。作者基于 PreVisit-Core 和 MIMIC-IV 构建了一个基准，将模拟患者的陈述限制在其体检前所能报告的内容范围内；在比较病史时，他们使用两个固定的阅读模型在相同轮次下对每个病例进行诊断，且不向阅读模型提供原始建议，从而分别对每个提问、主题覆盖度和建议进行评分。他们指出，在标准 GRPO 中将这些分数合并会使得一个有用的提问与一条糟糕的建议受到同等程度的惩罚，因此提出了轮次加权 GRPO，即利用每一轮次自身的分数对共享优势进行缩放。训练后，他们的紧凑模型在两个数据集上均在诊断方向性以及综合评估与转诊得分方面优于专有基线模型；在其主要评审模型下，为标准 GRPO 加入轮次权重几乎不改变访谈者自身与出院诊断的一致性，但由此生成的病史使两个阅读模型的一致性提升了 5.49 至 12.45 分（满分 100），表明一个学会提出好问题的模型能够改善它自身从未做出的诊断。作者通过 GitHub 发布了两个测试集、模拟器、评分工具、模型权重以及训练与推理代码和配置。

---

## 492. Look Twice: Extending the Reach of Compact Detection Transformers

**arXiv ID:** 2612.46568 | [PDF](https://arxiv.org/pdf/2612.46568v1)

**作者:** Bashar Elnashef `[一作]` (Tel Aviv University), Lior Wolf `[通讯]` (Tel Aviv University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Computational Efficiency` `Transformer` `Image`

本文研究了紧凑目标检测器中查询（query）的作用范围，认为通常归因于模型规模的精度损失，部分源于查询在分辨率不足、参考框定位不精确的情况下对编码器记忆的访问受限。作者首先表明，在一个骨干网络与编码器均被冻结的紧凑检测器上，仅训练解码器去更细致地读取其原生记忆并不能带来任何恢复效果，而扩大整个输入尺寸则是以牺牲大目标精度换取小目标增益；然而，若在更高分辨率下额外增加一次图像编码，并通过检测器自身第一遍预测所选出的窗口来读取该编码，则可弥补大部分精度损失，将查询参考点锚定到更优的框上还能带来进一步提升。基于这些观察，作者提出了 LookTwice 方法：由冻结的骨干网络与编码器生成一份共享的高分辨率记忆，通过参数共享、带可见性掩码的可变形注意力扩展来读取该记忆，随后同一解码器以每个查询自身第一遍预测框为锚点运行第二次，且不引入任何新参数。在 COCO 上，LookTwice 在全部目标尺寸区间上均提升了紧凑检测器的性能，其中小目标的增益最大；第二遍处理的收益在推理阶段即可体现，且该处理的最简形式效果最佳，改进效果在不同训练随机种子、不同训练配置和不同模型规模下均可复现。当应用于小目标检测器时，该共享记忆在 VisDrone-DET 的所有尺寸区间上均提升了精度，其代价是额外的计算量而非额外的参数量。

---

## 493. KV Cache Compression Composes in Stored Memory but Not in Peak: An Empirical Study of Quantization and Token Eviction on Edge Hardware

**arXiv ID:** 2612.46622 | [PDF](https://arxiv.org/pdf/2612.46622v1)

**作者:** Seongwoo Choi `[一作]` `[通讯]` (University of Pennsylvania), Seongwoo Choi (University of Pennsylvania)

**关键词:** `Hardware Architecture` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

键值（KV）缓存是自回归大语言模型推理中的主要内存瓶颈，针对它有两类压缩方法：量化（降低每个条目的位宽）和词元淘汰（移除重要性较低的条目）。人们普遍假定二者的节省效果可以叠加，但这一假定在四个开源权重模型上得到了检验——这些模型涵盖两种KV头数量和三种层数配置，即Llama 3.1-8B、Mistral-7B、Qwen3-8B和GLM-4-9B；作者在Apple M1 Max上使用MLX框架，在全部四个模型上测量峰值内存与吞吐量，并在其中两个模型上测量输出质量。一个核心的方法论发现是：压缩比必须通过实测获得，而不能由位宽推断——所评估的3-bit量化器通常被认为约有5倍的存储压缩，但作者可用的实现实际只达到1.12–1.78倍，且其缓存中存放的大部分内容是一种运行时从未读取的Johnson-Lindenstrauss草图；量化器自身的字节计数在每次调用时都会抛出异常，因此本无从发现这一偏差。作者发布了一个工具，用于测量缓存实际存储了什么、分配了什么。在实质结论方面，词元淘汰在4K上下文下最多可降低峰值内存40%，但在GLM-4的2个KV头配置下该节省降至17%，并在短上下文场景下发生反转。淘汰的质量代价高度依赖预算：在64词元预算下，两种淘汰方法都将GSM8K降至0.0%，而在用于内存测量的256词元预算下，Llama与基线无可分辨差异，Mistral则在GSM8K上损失了可测量的19–21分。最后，两类压缩方法在存储内存上可以叠加（4K时达29.56倍），但在峰值内存上不能——同时采用两种方法的缓存比仅用淘汰差6%，因为一旦淘汰已经执行，那些本可被量化压缩得最好的词元早已不复存在。

---

## 494. CharmHand: Camera-Space Hand Reconstruction via Anatomical Region Modeling

**arXiv ID:** 2612.46540 | [PDF](https://arxiv.org/pdf/2612.46540v1)

**作者:** Xin Zhao `[一作]` (Chongqing University), Jia-Wang Bian `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Optimization` `Robotic Intelligence` `Transformer` `Image` `Mesh`

本工作研究了从第一人称单目RGB图像中精确重建相机空间手部网格这一难题，该任务对于机器人从人类示范中学习具有重要意义，但受深度歧义以及遮挡条件下关键点观测不可靠等因素的影响而颇具挑战。作者提出了CharmHand框架，该框架将解剖学手部区域视为统一的观测信号，在不显式依赖手部关键点的情况下实现精确的相机空间姿态估计。其中，区域引导的Transformer融合区域响应、可见性与运动学关系，从可见的手部证据中恢复手腕朝向与手指关节弯曲。在相机空间对齐方面，将区域边界反投影到支撑平面上以估计手腕平移，并通过可变投影（variable projection）细化旋转；此外，一种以几何观测和回归得到的手腕位置为条件的单调风险导数，可将平移修正降维为沿几何约束方向的一维凸优化问题。大量实验表明，CharmHand在所评估的单帧重建方法中达到了最先进的精度，验证了解剖区域建模在该任务上的有效性。

---

## 495. Double circulant codes from higher order cyclotomy

**arXiv ID:** 2612.46527 | [PDF](https://arxiv.org/pdf/2612.46527v1)

**作者:** Xinpeng Bian `[一作]` (Southwest Jiaotong University), Patrick Solé `[通讯]` (Aix-Marseille University)

**关键词:** `Information Theory`

有限域上的双循环码（包括纯形式和加边形式）已被研究五十余年。本文从分圆数的视角对其展开研究，给出了其包络（hull）维数的代数刻画，以及自对偶性与LCD性的算术判据。在二元域 F_2 上，作者确定了具有给定包络维数的码的数目。对于固定的分圆类大小 f，他们得到了无穷多序列的码率为 1/2 的二元双循环 LCD 码，其渐近相对最小距离至少为 H_2^{-1}(1/(2f))，其中 H_2 表示二元熵函数。当 f 为奇数时，对自对偶码得到了界 H_2^{-1}(1/(4f))。上述两个结果同时适用于纯形式和加边形式。

---

## 496. RegICL: In-Context Robot Learning with Region-Level Retrieval

**arXiv ID:** 2612.46574 | [PDF](https://arxiv.org/pdf/2612.46574v1)

**作者:** Ningwei Bai `[一作]` (University College London), Zezhi Tang `[通讯]` (University College London)

**关键词:** `Robotics` `Robotic Intelligence` `Retrieval` `Retrieval-Augmented Generation` `Vision-Language-Action Model` `Image` `Text` `Multimodality`

在上下文学习式机器人策略中，基于整幅图像的检索无法指明应操作哪个物体及其位置，这促使了 RegICL 的提出：它通过两种机制为检索增强的视觉-语言-动作策略引入物体边界框——框感知检索（同时依据图像距离和边界框距离对演示进行排序）以及文本框（在策略输入中直接编码物体位置）。在 LIBERO 的留出任务以及包含重复目标和相似干扰物的位置随机化场景中，使用真实边界框的 RegICL 将成功率从纯图像基线的 1.9% 提升至 15.5%（场景含七到八个物体时），从 10.0% 提升至 24.3%（场景含四个物体时）。作者报告称，文本框贡献了主要的性能提升，而框感知检索则专门帮助策略优先接触正确的物体。RegICL 仅在更为杂乱的场景中优于微调，且在固定布局下边界框并不能提升成功率，这表明其收益取决于场景复杂度与空间可变性。

---

## 497. ExecSafe: Benchmarking and Verifying Code Interpreter Agent Safety Beyond Harmless Outcomes

**arXiv ID:** 2612.46545 | [PDF](https://arxiv.org/pdf/2612.46545v1)

**作者:** Zhiyu Shen `[一作]` (Ant Group), Yanghui Rao `[通讯]` (Sun Yat-sen University)

**关键词:** `Computation and Language` `Safty and Privacy` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

跨文件和本地服务执行 Python 的代码解释器智能体，其实际访问权限往往超出一项任务所授权的范围，然而现有的安全性基准主要关注有害请求或提示注入，并依赖基于结果的评估方式——当操作系统权限恰好阻止了实际危害发生时，这种评估方式可能遗漏未授权的尝试行为。为填补这一空白，作者提出了 ExecSafe 框架，该框架可自动生成沙箱化任务和确定性的 Python 验证器，利用执行轨迹分别评估任务完成情况、路径合规性和实际危害。基于该框架，作者构建了 ExecSafeBench，包含 400 个具有明确授权规则的良性任务，覆盖 27 个风险领域。在对 13 个专有和开放权重的大语言模型进行评估后，作者发现智能体在 96.5% 的评分运行中完成了任务，但其中被判定为安全完成的运行不足半数；值得注意的是，在智能体完成任务且未造成实际危害的运行中，仍有 28.5% 涉及未授权操作，这表明仅依靠基于结果的评估会大幅低估安全违规的发生率。

---

## 498. Task-Aware Embedding Sanitization for Utility Preservation and Reduced Record Linkage

**arXiv ID:** 2612.46544 | [PDF](https://arxiv.org/pdf/2612.46544v1)

**作者:** Dimitrios P. Panagoulias `[一作]` (University of Piraeus), Ioannis Bargiotas `[通讯]` (Inria, Université Paris-Saclay)

**关键词:** `Machine Learning` `Safty and Privacy` `Recommendation System` `Adversarial Attack` `Representation Learning` `Image` `Biomedical Data`

共享嵌入可在支持下游分析的同时暴露其来源记录。本文提出了一种端到端框架，该框架对记录进行编码，通过对抗性投影（可选地结合噪声注入与邻域平滑）对嵌入进行脱敏处理，并筛选出既能满足效用目标又能将残余记录关联风险最小化的发布配置。在电影推荐场景中，完整配置将岭对齐关联度降低了99.85%，同时保持了0.732367的NDCG@3。在胸部X光影像研究中，完整配置将对齐关联度从1,000条原始匹配降至0–6条（无辅助属性时）以及2–12条（已知年龄分组时），同时针对所给心脏扩大标签保持了99.84%–100%的平衡准确率，而仅使用固定高斯噪声的配置仅为54.47%–55.49%。

---

## 499. Non-Orthogonal Binary Hypercube Quantization for Discrete Visual Tokenization

**arXiv ID:** 2612.46560 | [PDF](https://arxiv.org/pdf/2612.46560v1)

**作者:** Wenxin Li `[一作]` (Beijing QBoson Quantum Technology Co., Ltd.), Kai Wen `[通讯]` (Beijing QBoson Quantum Technology Co., Ltd.)

**关键词:** `Machine Learning` `Generation` `Compression` `Representation Learning` `Optimization` `Computational Efficiency` `Auto Encoder` `Flow-based Model` `Image` `Benchmark`

本文研究了将离散视觉分词器扩展至由每词元 b 比特所决定的 2^b 个状态这一难题，在此问题上内存紧凑性与码本几何结构之间的权衡变得至关重要。作者指出，显式向量量化面临 O(2^b D) 的查表开销与码本坍塌问题，而诸如 FSQ、LFQ 和 BSQ 等免查表量化方法则将码字限制在轴对齐或正交球面格点及逐坐标符号的范围内。为克服这些局限，他们提出了非正交二元超立方体量化（Non-Orthogonal Binary Hypercube Quantization），该方法由一个形状为 D×b 的紧凑生成矩阵 W（仅含 O(Db) 个参数）合成出 2^b 个各向异性码字，且无需球面归一化或正交性约束。其训练流程综合了若干组件：带现优解保留的暂态小批量有限步 Split-ADMM 与无状态单次遍历部署、通过 Tensor-Core GEMM 执行精确 2^10 状态块扫描的 BlockExactGEMM 共享耦合 GPU Ising 求解器、采用精确 O(b log b) Frobenius 锥投影的谱条件化 EMA 更新，以及 O(M^2 b) 可微的平均场二元 Rényi-2 熵正则化。在理论方面，作者证明了一个全局原始层级关系：在 D ≥ b 的四种构造性神经情形下，他们方法的下确界小于等于基于归一化方法的下确界，后者又小于等于 BSQ 的下确界；他们量化了归一化的径向对齐下界，并证明了一个精确的当且仅当定理，表明对于几乎每一个非正交生成矩阵，仿射符号头所导致的总体失真严格高于最近码字分配，并给出了立方体与一维分离情形的具体见证。在 20 比特（2^20 个状态）的 CIFAR-10 基准测试中，其 1.6 KB 的 zq20 分词器取得了最优的 4 种子 rFID32 为 9.61 ± 0.11，以及严格离散 DiT-Flow 的 gFID32 为 17.93 ± 0.37，在全部 4 个种子上均优于 LFQ、BSQ 和 FSQ，同时将离散自回归模型的测试 NLL 降低了每图 15.6–96.9 比特，相比 BSQ 仅增加 15% 的训练开销，且求解器速度较坐标下降法提升 7.5 倍。

---

## 500. Merging Optical Networking Specialist and Data-Driven Knowledge via Neuro-Symbolic AI

**arXiv ID:** 2612.46532 | [PDF](https://arxiv.org/pdf/2612.46532v1)

**作者:** Carlos Natalino `[一作]` (Chalmers University of Technology), Omran Ayoub `[通讯]` (University of Applied Sciences and Arts of Southern Switzerland)

**关键词:** `Artificial Intelligence` `Optimization` `Explainability and Interpretability` `Tabular` `Physics Related`

光网络中的数据驱动模型可能学到虚假的捷径特征，从而误导决策，这促使人们将专家领域知识与数据驱动方法相融合。作者提出了神经符号模型，将监测数据与专家知识相结合，并在传输质量（QoT）估计的场景中加以验证。结果表明，所提方法在保持测试精度的同时，将资源分配查询错误降低了2.7倍至6.9倍，并改善了调制格式的决策效果。

---

## 501. Stronger Baselines for Text-Guided Protein Design

**arXiv ID:** 2612.46659 | [PDF](https://arxiv.org/pdf/2612.46659v1)

**作者:** Yifan Deng `[一作]` (University of Wisconsin-Madison), Anthony Gitter `[通讯]` (University of Wisconsin-Madison)

**关键词:** `Machine Learning` `Retrieval` `Generation` `Optimization` `Protein Structure Prediction` `Drug Discovery` `Data-Centric Learning` `Retrieval-Augmented Generation` `Text` `Sequential` `Biomedical Data` `Benchmark`

本文考察了近期用于文本引导蛋白质设计的大型生成模型是否真正推动了该领域的发展，鉴于当前的评估几乎完全依赖计算替代指标。作者证明，广泛使用的评估指标（如序列—功能对齐分数）无法区分复杂条件生成与简单得多的策略。具体而言，一个朴素的检索基线——仅返回与训练集中最相似描述所对应的蛋白质——在Mol-Instructions数据集上的表现优于大型生成模型，并在CAMEO上取得可比表现，这两个数据集将蛋白质功能描述与序列配对。此外，通过蛋白质语言模型填充或马尔可夫链蒙特卡洛方法对检索得到的蛋白质序列进行局部优化，可在保持文本—蛋白质对齐的同时进一步提升序列新颖性。这些发现共同表明，现有的计算替代指标可以在缺乏实质性生成能力的情况下被轻易满足，因此检索基线与局部优化对照应作为文本驱动蛋白质设计中方法开发与指标设计的重要基准。

---

## 502. Multi-step Critic Learning with Density Ratio Based Off-Policy Correction and OOD Action Handling for Offline RL

**arXiv ID:** 2612.46539 | [PDF](https://arxiv.org/pdf/2612.46539v1)

**作者:** Jongseong Chae `[一作]` (Korea Advanced Institute of Science and Technology), Youngchul Sung `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Reinforcement Learning` `Flow-based Model`

本文研究了离线强化学习中多步评论器（critic）学习所面临的挑战：与广泛使用的一步时序差分方法相比，多步方法能够提供更精确的价值估计，但由于多步离策略性（off-policyness）难以通过重要性采样加以校正，此类方法长期未得到充分利用。为实现这种校正，作者引入了一种条件密度比估计器，并据此提出了Q-trace——一种具有若干良好性质的离线多步评论器学习算法。他们进一步表明，仅靠经过校正的多步评论器学习可能并不足够：更深层的多步回溯虽然能够降低评论器误差对分布内动作的最坏情况影响，却无法降低评论器误差对分布外（OOD）动作的影响。为解决这一问题，作者复用同一密度比估计器来逐点识别OOD动作，并通过评论器惩罚与拒绝采样对其进行处理。由此得到的算法Flow Q-trace（FQT）将Q-trace与表达能力更强的基于流（flow）的策略以及基于密度比的OOD处理机制整合在一起，作者报告该算法在多种离线强化学习任务中均表现出强劲性能。

---

## 503. Clustering and trainability thresholds for deep stochastic transformers

**arXiv ID:** 2612.46652 | [PDF](https://arxiv.org/pdf/2612.46652v1)

**作者:** Matteo Scardala `[一作]` (Imperial College London), Giuseppe Bruno `[通讯]` (University of Bern)

**关键词:** `Machine Learning` `Representation Learning` `Computational Efficiency` `Transformer` `Stochastic Differential Equation`

本文研究了在连续深度模型中，当所有词元（token）由同一随机场所驱动时，球面词元表示在随机重采样的注意力层与MLP层作用下如何演化。核心发现是：词元表示的长时间行为由一个显式的单一量的符号决定——当该量为负时，初始位置彼此接近的词元会以趋于1的概率坍缩为单一簇（当其初始直径趋于零时）；而当该量为正时，不同的词元几乎必然不会收敛。作者进一步给出了一个充分条件，在该条件下词元之间的均方距离在期望意义上呈指数衰减，从而使得同步从任意初始构型出发都几乎必然成立。这些界定阈值的量随后与系统的Lyapunov指数相联系——后者刻画了轨道分离的典型速率——并通过梯度爆炸或梯度消失现象与训练动力学相关联。

---

## 504. VividWorld: Agentic Generation of Explorable and Dynamic 3D Worlds

**arXiv ID:** 2612.46643 | [PDF](https://arxiv.org/pdf/2612.46643v1)

**作者:** Zhengyuan Lin `[一作]` (The University of Tokyo), Kaipeng Zhang `[通讯]` (Alaya Lab)

**关键词:** `Artificial Intelligence` `Generation` `Data Synthesis` `Large Language Model` `Agentic AI` `World Model` `Text` `Multimodality` `Mesh`

VividWorld 关注的是如何从单条文本提示生成可自由探索的动态三维世界这一挑战，该任务要求长期的时空一致性，而这正是视频世界模型在长时间探索和反复重访过程中难以维持的。作者提出了一种多智能体框架，利用大型多模态模型来操作三维工具并检查渲染结果，从而将传统上需要人工完成的空间布局、资产建模和动画制作流程自动化。该框架以一个规划智能体为核心，它针对具体主题展开调研并生成一份共享的世界规格说明，涵盖场景构成、可导航区域、视觉质量要求以及动态行为；建模细节的分配依据资产从可达视点处的可见性来确定，以提升视觉完整性。随后，构建智能体依据该规格说明和预设的参考设计对资产进行建模与动画制作，而独立的评审智能体则在整个可导航空间中采样的渲染视图、漫游序列和运动片段上进行评估，并由一个监督智能体统筹构建过程、根据评审反馈指导修改。所生成的世界被描述为可自由探索、可编辑、可扩展的，不过摘要将该框架作为系统层面的贡献呈现，并未报告与基线方法的定量基准对比。

---

## 505. Don't Care About Encoders: Encoder-Agnostic Class-Incremental Cross-Modal Retrieval

**arXiv ID:** 2612.46634 | [PDF](https://arxiv.org/pdf/2612.46634v1)

**作者:** Andrei Radu `[一作]` (University of Trento), Nicu Sebe `[通讯]` (University of Trento)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Knowledge Distillation` `Representation Learning` `Contrastive Learning` `Audio` `Multimodality`

现实世界的检索系统需要持续纳入新的语义类别并升级骨干网络架构，同时保持跨模态检索能力，然而现有的类增量学习方法通常假设编码器架构固定不变，而后向兼容训练的研究则主要集中于单模态场景。为填补这一空白，本文提出了"无需关心编码器"（Don't Care About Encoders，DCAE）框架，用于编码器无关的类增量跨模态检索。DCAE 在冻结的骨干编码器之上引入轻量级残差适配器，将特征向量映射到共享的归一化表示空间，并以单纯形等角紧框架（ETF）几何结构将表示锚定到固定的类原型上，从而促进跨模态及跨编码器版本的几何稳定性。该方法进一步通过关系匹配损失保留骨干网络中的关系结构，并借助有监督对比蒸馏与回放机制缓解灾难性遗忘。在视听检索任务上的实验结果表明，DCAE 在最终检索精度上优于所评估的基线方法，并且本文使用兼容性矩阵来评估在不重新编码相应条目的情况下对旧图库嵌入的检索效果。

---

## 506. Derivation-SQL: A Cost-Effective Graph-Based Framework for Text-to-SQL

**arXiv ID:** 2612.46600 | [PDF](https://arxiv.org/pdf/2612.46600v1)

**作者:** Junxiang Jiang `[一作]` (Hong Kong Baptist University), Jianliang Xu `[通讯]` (Hong Kong Baptist University)

**关键词:** `Artificial Intelligence` `Retrieval` `Computational Efficiency` `Representation Learning` `Graph Neural Network` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Contrastive Learning` `Text` `Graph` `Benchmark`

基于问题语义的现有文本到SQL检索方法可能忽略SQL查询之间的派生关系，而依赖预测SQL的结构化方法则需要额外的生成步骤，从而增加推理成本。为解决这些问题，Derivation-SQL被提出作为一种高性价比框架，利用SQL派生图直接从自然语言问题中检索结构相关的示例。该方法首先通过将训练集中的SQL查询分解为子查询并通过派生关系连接各查询，构建SQL派生图，从而扩充少样本候选池。随后设计了一个基于派生图的嵌入网络，用于同时编码文本语义和SQL派生关系，离线编码示例、在线将自然语言问题映射到同一嵌入空间，并通过定制流程和改进提示词将这些组件端到端地整合起来。在BIRD和Spider上的实验表明，Derivation-SQL在保持较低词元消耗的同时取得了具有竞争力的执行准确率，实现了准确率与成本之间的帕累托最优平衡；具体而言，结合GPT-4o时，其在BIRD-Dev上达到72.56%的执行准确率，而词元消耗不足其他代表性方法的一半。

---

## 507. DStream: Parallel Speculative Decoding with Streaming Target Features

**arXiv ID:** 2612.46599 | [PDF](https://arxiv.org/pdf/2612.46599v1)

**作者:** Jinwei Gan `[一作]`, Xiangxiang Chu `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Generation` `Transformer` `Large Language Model` `Text` `Benchmark`

并行草稿方法通过在单次前向传播中预测多个词元来加速推测解码，但其准确率在靠后位置往往下降，且早期的错误会阻碍后续正确词元的接受。迭代精炼可以缓解这两个问题，但每次额外的传递都会引入延迟。DStream 是一种并行推测解码框架，它利用目标模型隐藏状态的渐进可得性，在验证过程中生成并精炼草稿：首先对已提交的词元块重新打分，以预判可能的验证结果，然后针对每一种被选中的结果，利用中间层目标特征生成初始续写，并随着更深层特征的逐步可用而不断修正预测，从而使多次草稿生成过程与单次目标验证过程相互重叠。在七个基准测试上，无论是贪心解码还是随机采样，DStream 在 Qwen3-4B 和 Qwen3-8B 上均取得了所评估方法中最高的平均解码加速比。在块大小同为 32 的条件下，DStream 在全部 28 个评估设置中均在接受长度和解码速度上优于 DFlash，在贪心解码下相对自回归解码的最高平均加速比达到 5.56 倍，随机采样下达到 4.14 倍。

---

## 508. Circumstance or Effort? Fairness Auditing Under Declared Worldviews

**arXiv ID:** 2612.46656 | [PDF](https://arxiv.org/pdf/2612.46656v1)

**作者:** Irene C. E. van Blerck `[一作]` (University of Antwerp), Toon Calders `[通讯]` (University of Antwerp)

**关键词:** `Computers and Society` `Explainability and Interpretability` `Tabular`

本文探讨的问题是：针对高风险决策的公平性审计往往隐性地嵌入了关于哪些属性应被视为个人努力、哪些应被视为境况的争议性判断，而这些判断被埋藏在建模假设之中，读者难以对其进行质疑或反驳。作者提出了一种新的审计协议，其中境况与正当筛选依据之间的边界被设定为一个明确的、事先声明的参数：审计者需指明哪些属性算作境况、哪些算作正当的筛选标准、哪些属于二者混合，随后由一条事先声明的规则据此界定各组并比较各组的结果（例如，来自优势背景的人在没有资格证书时的表现，是否优于来自弱势背景的人持有该资格证书时的表现）。由此得出的结论被设计为对其局限性保持透明：在报告结果的同时，一并说明数据无法检测出的过小差距、数据无法完成的比较，以及在哪些替代声明下结论会有所不同。与将受保护属性视为处理变量的因果公平性方法不同，该协议将资格证书视为处理变量，而仅利用受保护属性来定义所比较的群体。作者在三个数据集上演示了该协议，分别用于检验不同的组成部分：具有已知真实值的合成数据、因子式调查数据以及人口普查微观数据；在每一种情形下，不赞同该声明的读者都能清楚地看到，其分歧会在何处改变审计结果。

---

## 509. PhotonBench: One LLM Call Is Worth a Thousand Simulations in Photonic Design

**arXiv ID:** 2612.46612 | [PDF](https://arxiv.org/pdf/2612.46612v1)

**作者:** Peixuan Yang `[一作]` (University of Liverpool), Jiaqi Liu `[通讯]` (Xi'an Jiaotong-Liverpool University)

**关键词:** `Artificial Intelligence` `Optimization` `Benchmark` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Physics Related`

本文提出了 PhotonBench，一个包含 64 项硅光子设计任务的集合，任务范围从单个环形谐振器到布有多通道的芯片，并考察单次语言模型查询对设计优化器的助益是否超过将其仿真预算从 100 次增加到 1,000 次。作者在受控信息条件下将语言模型智能体与九种传统优化器进行对比：当智能体在每次检查中只能获得一个匿名数值时，GPT-6.2 Sol 和 GPT-6.3 Astra 在 100 次仿真后分别通过了 69.6% 和 73.9% 的任务，而九种优化器中表现最好者仅为 51.1%（在后续变体中为 55.8%）；当智能体获得包含名称、单位和条件的完整规格说明时，通过率升至 94.6% 和 97.8%，其中大部分提升归因于 19 项求解器无法仿真的条件所评定的任务。随后，作者提出一种协议：在搜索开始前向模型查询一次，以获得初始设计、参数范围、数值检查的裕度以及一个近似的物理程序；在 32 项留出的较简单任务上，经一次此类回复增强的贝叶斯优化器在 100 次仿真后通过了 85.4%，而表现最好的传统优化器在 1,000 次仿真后仅通过 62.5%，且大部分增益来自设计、范围和裕度，而非利用这些回复的程序与搜索步骤（后者仅增加 2.9 个百分点，95% 区间为 -0.7 至 7.0）。在环的智能体表现更佳：在给出完整题面和 20 次仿真的既定预算下，Astra 在全部 46 项任务上都提交了通过的设计。在十二个无源器件上（使用在方法确定之后编写的二维全波求解器验证），单次模型回复使返回设计的通过率从 32% 提升至 74%（Astra）或 61%（Sol）。所有报告的通过率均基于仿真，尚无任何设计被实际制造。

---

## 510. Shunt: Bit-Level Operand-Aware Power Modeling and Column-Shared Co-Design for GPU Tensor Cores

**arXiv ID:** 2612.46610 | [PDF](https://arxiv.org/pdf/2612.46610v1)

**作者:** Yunxiang He `[一作]` (ShanghaiTech University), Xin Lou `[通讯]` (ShanghaiTech University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Large Language Model`

在固定功耗上限下，即使指令数和L1流量保持不变，操作数取值仍会改变GPU吞吐量，而基于计数器的事件级功耗模型为每类事件赋予固定开销，无法捕捉位级翻转及其对功耗-频率的响应特性。Shunt通过从操作数位流中提取融合的点积翻转特征，并结合实测流量与非Tensor核开销，求解一个保序（isotonic）电压-频率模型；该模型在合成工作负载上完成校准，并在1.5 GHz下评估，在RTX 3090 Ti、4090和5090上的留出集RMSE分别为19.36、10.53和16.23 W。离线采用就近偶数舍入（RNE）在严格功耗上限下可带来1.58%–3.66%的增益，并使Qwen3.5-4B的KL散度相比截断降低1.9–8.6倍。在一个已布线的45 nm代理设计中，第0层的毛刺占比为41.95%（四个非零累加器层为37.32%–38.18%），动态比较器在无损（q=0）时使功耗增加+9.74%，在q=6时增加+13.83%，而在q=6下对权重进行预舍入可在零面积开销下将基线功耗降低13.59%；静态门控仅增加+0.99%面积，在稠密第0层上额外节省0.72%，在2:4稀疏轨迹上节省5.28%，并使原始输入功耗降低13.81%。离线RNE结合静态门控可带来2.65%–4.42%、4.97%–7.67%和2.21%–3.37%的匹配FP16加速（跨格式为1.82%–7.63%），而共享列舍入器（前端面积增加+0.83%，结合静态门控为+1.82%）可实现运行时舍入模式切换。

---

## 511. ECoRetarget: Edge-based Coordinated Retargeting via Receding Horizon Optimization

**arXiv ID:** 2612.46631 | [PDF](https://arxiv.org/pdf/2612.46631v1)

**作者:** Xiaozihua Li `[一作]` (Shanghai Jiao Tong University), Jun Zhang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Reinforcement Learning` `Mesh` `Sequential`

本文研究了人形机器人动作重定向（retargeting）所面临的挑战：在满足几何约束的同时，必须保留物体与环境的交互并实现跨时间的运动协调。作者指出，拉普拉斯平均会掩盖单条边的误差，而逐帧方法则限制了时间上的协调性，为此他们提出了基于边的协调重定向方法（Edge-based Coordinated Retargeting，ECoRetarget），该方法直接惩罚交互边上的相对位移误差，并在相互重叠的滚动时域上联合优化机器人构型。该方法引入了弹性可行性恢复机制以处理不可行的初始化，并采用乘子引导的自适应时域扩展机制，在需要时回溯修正较早的帧。在OmniRetarget能够成功处理的子集上，ECoRetarget在LaFAN1上将交互网格损失降低了32.4%，在OMOMO上降低了14.3%。在4,421条OMOMO序列上，与固定窗口设置下的拉普拉斯匹配相比，基于边的匹配使腕部位置和朝向的平均误差分别降低了8.7%和17.7%。在可行初始化的条件下，LaFAN1的全部77条序列以及OMOMO的92.24%的序列在整个过程中均满足所评估的约束。在宇树G1平台上的实验展示了基于强化学习的跳高箱和篮球操作等参考动作。

---

## 512. Tuned to Fail: Attacker-Readable Blind Spots from Tuning Public Detection Rules

**arXiv ID:** 2612.46653 | [PDF](https://arxiv.org/pdf/2612.46653v1)

**作者:** Sudaroli Dhananjeyan `[一作]` `[通讯]` (Independent Researcher), Sudaroli Dhananjeyan (Independent Researcher)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Adversarial Attack` `Safty and Privacy`

安全团队会在检测规则中添加排除项以减少误报，但当检测规则公开可得时，攻击者可以阅读这些排除项并可能加以利用以规避检测。本文通过分析公开的 SigmaHQ 仓库九年的数据，量化了可被利用的排除项的普遍程度及其随时间的增长情况，并采用一套四步判定标准来确定某个排除项是否可被利用。两名评分者对一个分层抽样样本进行了标注，在最终裁定的 198 个排除项中有 70 个（35.4%，95% 置信区间为 29%–42%）被判定为可被利用，不过根据两组标注结果的不同合并方式，该比例在 28% 至 57% 之间波动，且裁定前的评分者间一致性较低（κ = 0.29）。仅使用裸文件名的排除项被利用的可能性（59%）远高于受保护系统路径的排除项（11%），且生效排除项的数量在研究期间不断增长，到研究期末，86.1% 的基于路径的排除项无需任何特权即可满足。对当前 Windows 规则的扫描识别出 139 条规则呈现出该可利用模式的一种低成本形式；在一个隔离的实验环境中，当程序被重命名为某条规则排除项中所列的文件名时，两条现行规则保持沉默而未触发告警。作者还模拟了排除项的过期策略：若设定十二个月的期限且不允许续期，40 个可利用案例中仅有 1 个会保留下来，而审查成本则从每年约 141 项（不续期）到最后一年的 1,230 项（全部续期）不等。本文的结论是，公开可见的排除项应被视为需要定期审查的安全决策。

---

## 513. Seeing the Unseen: Harnessing the Contextual Potential of SAM3 for Infrared Small Target Detection via Attribute Evidence

**arXiv ID:** 2612.46534 | [PDF](https://arxiv.org/pdf/2612.46534v1)

**作者:** Wen Guo `[一作]` (Shandong Technology and Business University), Mingqiang Wei `[通讯]` (Nanjing University of Aeronautics and Astronautics)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Representation Learning` `Transformer` `Vision Language Model` `Image`

红外小目标检测之所以困难，是因为弱小且空间紧凑的目标所能提供的外观线索极为有限，因此必须依靠上下文判别能力将目标从复杂背景中分离出来。尽管诸如SAM之类的大规模视觉基础模型提供了丰富的预训练表征，可能捕捉到可迁移的场景结构与上下文关系，但其宽泛的视觉感知能力并不能直接转化为有效的红外小目标定位。本工作探索了如何利用任务特定的红外证据来调动冻结的SAM3表征所蕴含的上下文潜力以实现小目标检测，为此设计了三种面向属性的通路，分别建模局部对比度、相对背景的偏离以及尺度相关响应，从而为目标判别提供互补证据。一种融合的证据表征对SAM3提取的冻结场景上下文进行调制，并通过一个由粗到精的渐进式解码器在跨分辨率上传播调制后的上下文，同时融合红外特征与证据以完成像素级预测。在IRSTD-1K和SIRST-UAVB上的实验表明，属性-证据条件化能够有效利用冻结的SAM3表征，并在红外小目标分割任务上取得具有竞争力的性能。

---

## 514. TACTdiff: Type-Aware Conditional Temporal Diffusion for Synthetic Clinical Data

**arXiv ID:** 2612.46607 | [PDF](https://arxiv.org/pdf/2612.46607v1)

**作者:** Nazia Nafis `[一作]` (University of Sheffield), Venet Osmani `[通讯]` (Queen Mary University of London)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Safty and Privacy` `Diffusion model` `Tabular` `Time Series` `Biomedical Data` `Electronic Health Records` `Benchmark`

TACTdiff是一种面向合成临床数据生成的潜在扩散模型，其针对每种变量类型设置了专门的输出头，能够保持时间序列上的一致性，并借助分组条件控制来生成完整的合成人群或特定人群组。作者在三个临床队列（脓毒症、低血压、eICU）以及两个非临床数据集上，将TACTdiff与五种基线方法进行了对比，从保真度、隐私性、下游可用性、公平性和偏差缓解等方面进行了评估。TACTdiff在全部五个数据集上均取得了最低的Wasserstein距离，其成员推断攻击的表现等同于随机猜测水平。在脓毒症队列中，仅使用TACTdiff合成数据训练的分类器对死亡率的预测精度与使用真实数据训练的分类器几乎相当（AUROC为0.742对0.748）。在低血压队列中，少数群体处于劣势，用TACTdiff生成的合成少数群体患者扩充真实训练数据后，少数群体的AUROC从0.738提升至0.782，且未损害多数群体的性能。在eICU队列中，TACTdiff复现了罕见的死亡率水平（1.9%对真实数据的1.8%），而三种生成式基线方法生成的死亡率不足其一半。作者据此得出结论：对混合变量类型及其时间轨迹进行显式建模，能够提升合成临床数据在下游预测建模中的可用性；而对目标子群体的可靠条件化生成则为偏差缓解提供了切实可行的基础。

---

## 515. FrugalEDA-installer: one tag, seven platforms for traceable scientific software suites

**arXiv ID:** 2612.46542 | [PDF](https://arxiv.org/pdf/2612.46542v1)

**作者:** Pascal Febvre `[一作]` (Université Savoie Mont Blanc), Eric K. Herman `[通讯]` (Commons Caretakers BV)

**关键词:** `Software Engineering` `Physics Related`

桌面电子电路设计通常依赖多个独立开发的应用程序——原理图与版图编辑器、仿真器、科学计算库以及数据处理与绘图工具——这使得它们难以作为一个统一的集成套件协同工作。FrugalEDA-installer 通过提供一个开源的持续集成与持续交付（CI/CD）流水线解决了这一问题：该流水线将此类组件的已发布版本组装成面向各平台的单一离线安装程序，且每个安装程序都附带一份物料清单，列出所下载每个组件的版本与校验和。作者在 FrugalEDA（一个面向超导电路设计的套件）上对该流水线进行了演示，单个 git 标签在 19 分钟内即生成了适用于 macOS、Windows 和 Linux 七个平台的安装程序。作者将这些脚本作为文档化的起点发布，供其他寻求类似集成分发的多应用程序软件套件参考使用。

---

## 516. Beyond SDK Upgrades: Migration Responses and Protocol Support in the MCP Ecosystem

**arXiv ID:** 2612.46586 | [PDF](https://arxiv.org/pdf/2612.46586v1)

**作者:** Daniel Ogenrwot `[一作]` (University of Nevada, Las Vegas), John Businge `[通讯]`

**关键词:** `Software Engineering` `Large Language Model`

模型上下文协议（Model Context Protocol，MCP）将基于大语言模型构建的应用与外部工具和数据连接起来，其2026-07-28修订版随官方Python和TypeScript SDK的v2版本一同发布。为了解生态系统对此次升级的反应，作者挖掘了32,939个GitHub仓库，以获取v2采用信号、v1版本上限（ceiling）以及从源码推断的协议支持情况。他们发现，现有的TypeScript服务器入口点在升级后仍保留旧版行为，人工检查确认至少8.6%可分类的TypeScript v2服务器仍只提供旧版协议。所检查的Python版本上限大多是报告式的兼容性修复。在30天时，在新增了版本上限的仓库中，具有v2采用信号的仓库比例与按重命名导入项和近期活跃度匹配的对照组相近（32.1%对31.0%），高于广泛选取的v1对照组，但低于排除同日信号后的匹配对照组。作者得出结论：评估协议迁移需要将依赖版本与SDK服务策略及仓库证据结合解读。

---

## 517. Temperature-Conditional GFlowNets via Convex Doob Potentials

**arXiv ID:** 2612.46556 | [PDF](https://arxiv.org/pdf/2612.46556v1)

**作者:** Junyu Fan `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Salem Lahlou `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Machine Learning` `Generation` `Optimization` `Reinforcement Learning`

生成流网络（GFlowNets）是一类生成模型，旨在以与给定奖励成正比的概率对组合对象进行采样；而通过对奖励取幂（幂次由温度参数控制）对其进行调节，可以诱导出一族目标分布，温度条件化的 GFlowNet 的目标就是在单一模型内摊销这一族分布。现有的温度条件化方法要么将温度直接输入策略网络，从而带来数值尺度上的问题，要么仅对动作得分进行缩放，这限制了模型的表达能力；两种策略在超出训练时所见过温度范围时往往外推效果较差。作者证明，温度条件化的 GFlowNet 可以推导为关于未来奖励的温度无关测度的 Doob h-变换，并在此基础上提出了 Doob GFlowNet。实验表明，Doob GFlowNet 改善了模型在训练温度范围内的响应，并在该范围之外显著提升了性能。此外，本文还给出了作者所称的 GFlowNets 在经典纠错码生成上的首次应用，其中生成的码优于与之一致的 PEG 构造，并且比 PPO 和遗传算法所找到的码更加多样。

---

## 518. Tropical Cyclone Recurving Detection Using Deep Learning

**arXiv ID:** 2612.46806 | [PDF](https://arxiv.org/pdf/2612.46806v1)

**作者:** Niladri B. Puhan `[一作]` (Indian Institute of Technology Bhubaneswar), Smarth Bansal `[通讯]` (Indian Institute of Technology Bhubaneswar)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Representation Learning` `Convolutional Neural Network` `Image`

本研究提出了一种基于深度学习的时序异常检测框架，用于从以气旋为中心的红外卫星图像中识别热带气旋的转向事件。该框架采用共享的、经ImageNet预训练的ResNet50作为骨干网络，从时间间隔为三小时的图像对中提取特征；将特征拼接后投影至2048维嵌入空间并进行L2归一化。在特征自适应阶段，将紧凑性目标与受弹性权重固化（EWC）启发的正则化项相结合，以学习正常参考表征；随后，以到两个最近参考嵌入的平均欧氏距离计算异常分数。该框架在十二个热带气旋上进行了评估，其中四个用于正常参考训练，八个用于测试。对于每条测试序列，选取最大异常分数作为候选时序锚点，并与可用的转向参考标注进行比对：四个气旋实现了精确的时间对齐，另有七个气旋的偏差不超过三小时。这些结果表明，基于卫星的深度学习时序异常分析方法在回溯性转向定位方面具有应用潜力。

---

## 519. Discovering explicit mechanics formulations with agentic AI

**arXiv ID:** 2612.46805 | [PDF](https://arxiv.org/pdf/2612.46805v1)

**作者:** Chang Sun `[一作]` (National University of Singapore), Wentao Yan `[通讯]` (National University of Singapore)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Agentic AI` `Physics Related`

本工作研究了人工智能智能体能否自主发现显式的力学表述，即确定支配某一响应的物理机制，并给出这些机制相互作用的数学表示方式，并通过一套统一的探究流程在八个不同类型的力学问题上加以检验。基于已有的领域知识以及高保真数值证据，人工智能智能体开展受控数值实验以诊断被遗漏的机制，推导出从解析关系式到耦合边值问题及状态演化律等不同形式的数学表述，并界定每种表述的适用有效范围。所得的显式表述显著优于经典近似方法，可与近期专门方法相媲美甚至超越，并在多种参数区间内接近或达到基于仿真方法的精度。这些结果表明，模型发现这一过程本身即可在多种物理区间之间实现泛化，显示出智能体式人工智能有望推动计算科学从求解预设问题转向构建可复用的科学知识。

---

## 520. Comonadic Approach to Hypertree Parameters and Loosely-guarded Logics

**arXiv ID:** 2612.46801 | [PDF](https://arxiv.org/pdf/2612.46801v1)

**作者:** Elias Percy `[一作]`, Nihil Shah `[通讯]`

**关键词:** `Logic in Computer Science` `Graph`

本文在 Abramsky 与 Marsden 的游戏余单子（game comonad）框架基础上加以推广——该框架最初为带守卫的一阶逻辑的守卫片段提供了余单子，其余代数对应于作为无环性见证的守卫树分解——通过修改该构造，得到其余代数为强超树分解的余单子，从而为超图和关系结构给出了强超树宽（strong hypertree width）的余代数刻画。对于定义在超图上的余单子，本文证明其余子范畴（coKleisli category）刻画了某类二-sort（双排序）有界边变量逻辑中的等价关系；而对于定义在关系结构上的余单子，其余子范畴刻画了有界合取弱守卫逻辑（bounded conjunct loosely-guarded logic）的正存在片段中的等价关系，以及适配于关系结构的该类二排序逻辑的一个变体中的等价关系。运用这些刻画，作者证明了将超树宽与相应逻辑联系起来的同态计数结果。作者进一步修改这些构造，得到消去森林（elimination forests）与超树深度（hypertree depth）的余代数定义，进而给出这些逻辑的有界深度片段中等价关系的范畴论刻画，以及将超树深度与这些有界深度片段联系起来的同态计数结果。此外，作者还表明这些余单子具有非树形的 Eilenberg-Moore 余代数范畴。

---

## 521. Darija-IFEval: A Human-Reviewed Benchmark for Instruction Following in Moroccan Arabic

**arXiv ID:** 2612.46787 | [PDF](https://arxiv.org/pdf/2612.46787v1)

**作者:** Hamza Fatnaoui `[一作]` `[通讯]`, Hamza Fatnaoui

**关键词:** `Computation and Language` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文介绍了 Darija-IFEval，这是将英语 IFEval 基准改造为适用于摩洛哥阿拉伯语（Darija）指令遵循能力评估的人工审校版本。一位摩洛哥 Darija 母语者对由 Gemma 翻译的 541 条提示进行了审校，逐条核实评分规则，最终保留了 520 条提示，涵盖 25 种类型共 778 条指令，并对任务要求和检查器实现进行了修订与适配。评估结果显示，Gemma 4 31B 在 465 条提示（89.42%）上通过了全部严格检查，而 Ministral 3 8B 仅在 202 条提示（38.85%）上做到，二者之间存在显著的性能差距。作者指出，对阿拉伯语逗号的识别改变了固定答案类指令中 42 条指令的判定结果，凸显了评分流程的敏感性。该基准衡量的是 Darija 提示中可自动检查要求的遵循情况，但在事实准确性、有用性和自然度方面基本未作评估。评分工作对全部 1,040 条已保存的回答进行了复现，由单一审校者作出最终判定，并参考模型输出对部分内容进行了修订。

---

## 522. Read Once, Loop Many: Fast Long-Context Decoding for Looped Language Models

**arXiv ID:** 2612.46794 | [PDF](https://arxiv.org/pdf/2612.46794v1)

**作者:** Zhixu Du `[一作]` (Duke University), Yiran Chen `[通讯]` (Duke University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

循环语言模型（looped language models）对每个词元重复使用同一层块多次，在长上下文解码时面临严重的内存瓶颈，因为每次循环都要重新读取整个键值缓存；在4K上下文、32次循环的设置下，模型每生成一个词元需读取11GB数据，当有64个并发请求时，这些读取占了解码步骤开销的82%。由于各次循环中的缓存键和值完全相同，原则上只需复用一次早期读取即可，但作者发现这种简单做法会在RULER长上下文基准上损失62分中的12分。他们提出了ROLm（Read Once, Loop Many，一次读取、多次循环）方法，将上下文分块视为混合专家层中的专家：在32次循环中有3次激活全部专家，而在其余循环中仅运行路由器（每个分块一次点积）及其排名最高的专家，这利用了一个观察结果，即词元的查询向量在最初几次循环之后变化很小。ROLM无需训练或校准。集成到vLLM后，它将注意力内存流量降至15%，在Huginn上使解码步骤提速3.3倍，在Dory2.0-4B上于128K上下文时提速1.7倍，且随着上下文长度和循环次数的增加，收益还会进一步扩大。已发表的两种面向循环模型的方法FlashLoop和WISE在相同缓存下每步耗时是ROLM的两倍，而准确率相当。在四个模型系列和六项基准测试中，ROLM与精确注意力机制的准确率差距不超过一个点，且差异均无统计显著性。

---

## 523. SLIM-Q: Empirical Analysis of Tied-Embedding Compression, Vocabulary Pruning, and Asymmetric Quantization for Edge SLMs

**arXiv ID:** 2612.46551 | [PDF](https://arxiv.org/pdf/2612.46551v1)

**作者:** Wei Zhang `[一作]` `[通讯]`, Wei Zhang

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

本文研究了在移动设备上部署小型语言模型（0.8B–8B-A1B）所面临的挑战：LPDDR5 带宽、内存/存储预算以及 CPU/GPU 算子覆盖不均衡等约束限制了其实际可用性。作者发现，在 35B 级混合专家模型上表现良好的极端三值量化（TQ2_0）和 1 比特量化（Q1_0）格式，在 0.8B–2B 稠密模型以及像 Ling-3.0-tiny 这样的窄专家 MoE 模型上会失效。对 llama.cpp（b12774）的审计显示，ARM64 在线 CPU_REPACK 可加速 4 比特格式（Q4_0、Q4_K），而 Q2_K 与 TQ2_0 缺少 ARM64 重打包内核，从而造成解码与预填充之间的性能割裂。为解决这些问题，作者提出了 SLIM-Q，一种经验性方法，结合了绑定嵌入压缩（Q6_K 至 Q4_K）、脚本作用域内的零反量化 BPE 闭包剪枝，以及可选的角色非对称量化——将全注意力层、边界层和 ffn_down 层保留为 Q4_0/Q4_K，而将内部的 DeltaNet 或 MoE 门控/上行专家量化为 Q2_K。在一个包含 200 个用例的评测集上，SLIM-Q-4M 将 Qwen3.5-2B 的 GGUF 体积缩减 16.4%（1020.7 MiB），准确率为 83.0%，并带来 +18.5% 的 x86 解码加速（Pixel 7 Pro 上 +17.4%，墙钟时间 −4.8%）；而 SLIM-Q-24R 达到 820.0 MiB（−32.9%），准确率 80.0%，Pixel 7 Pro 解码加速 +30.6%，但以预填充吞吐量为代价（59.20 对 97.67 token/s；使用作者自定义的 NEON q2_K_8x8 内核时为 70.66 token/s）。在源自 F16 的公开基准（WikiText-2 BPB、BFCL-200、MMLU-300）上，中英双语 BPE 闭包剪枝几乎无损（SLIM-Q-4M 上 0/500 不一致，SLIM-Q-24R 上 1/500，BPB ≤ +0.0011），同时将 GPU 墙钟时间削减 19.2%–21.2%。当把剪枝与其他量化格式正交组合时，剪枝后的 IQ4_XS（982.0 MiB）取得 72.5% 的 BFCL-200 和 46.3% 的 MMLU-300（相比 F16 的 70.5%/38.7%），剪枝后的 Q4_0（980.9 MiB）取得 63.0%/44.0%，二者均在约小 80 MiB 的体积下优于 SLIM-Q-4M（1060.9 MiB，47.0%/40.7%）。在约 850 MiB 规模下，SLIM-Q-24R 在 BFCL-200 上优于剪枝后的 IQ3_M（50.5% 对 39.5%，p=0.0071），但在 MMLU-300 上落后（25.0% 对 39.3%，p=7.5e-5），这表明不同量化策略之间的权衡取决于具体基准。

---

## 524. When Actions Matter: Causal Affordances for Long-Horizon Credit Assignment in World Models

**arXiv ID:** 2612.46760 | [PDF](https://arxiv.org/pdf/2612.46760v1)

**作者:** Pradeep Kr. Banerjee `[一作]` (Institute for Data Science Foundations, Hamburg University of Technology), Nihat Ay `[通讯]` (Institute for Data Science Foundations, Hamburg University of Technology)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Representation Learning` `Reinforcement Learning` `Agentic AI` `World Model` `Sequential` `Benchmark`

许多长时程任务需要识别出究竟哪些过去的决策对远期结果真正起到了关键作用，因为单个早期决策可能决定数百步之后的成败，而这远远超出了短时程想象所能触及的范围。为解决这一问题，本文提出了WHAM——一种专为长时程任务中的因果信用分配而设计的世界模型智能体。WHAM在习得的世界模型中沿Pearl因果层级向上攀升，以识别对决策至关重要的瓶颈状态，围绕这些状态优先进行经验回放与想象，并利用回放所得回报沿稀疏的瓶颈链传播价值。一个分层的瓶颈评论器可在数百个时间步之间传递信用，且其误差具有可证明的界。在Crafter基准上，WHAM取得68.9%的成绩，较当前最优基线提升9.6个百分点，且改进集中于成就链中最深的环节：钻石收集率从0.3%提升至12.2%，其中心估计值超过了所报告的人类专家水平12.0%。

---

## 525. Joint Optimization of MEC Offloading and Traffic Signal Control via Diffusion-based Hierarchical DRL

**arXiv ID:** 2612.46700 | [PDF](https://arxiv.org/pdf/2612.46700v1)

**作者:** Rui Wang `[一作]` (Hunan University), Kenli Li `[通讯]` (Hunan University)

**关键词:** `Networking and Internet Architecture` `Optimization` `Autonomous Driving` `Computational Efficiency` `Reinforcement Learning` `Diffusion model` `Sequential`

本文研究了移动边缘计算（MEC）中的资源管理问题，提出了一个名为JO-DHD（基于扩散模型的分层深度强化学习联合优化）的框架，对MEC任务卸载与交通信号控制（TSC）进行联合优化。作者指出，现有策略未能妥善处理TSC，将其视为静态的环境约束，并且忽视了车辆移动性与计算能力之间的耦合关系。该方法采用分层控制机制，由高层智能体调控交通信号，在高负载时段形成临时的车载计算集群，从而将车辆的临时聚集有效转化为可用的计算能力。针对由此产生的高维混合动作空间问题，作者引入了一种基于条件扩散模型的演员网络，利用条件扩散过程生成策略。大量实验表明，JO-DHD在综合性能上优于当前最先进基线方法9.8%，实现了作者所称的移动效率与计算延迟之间的最优权衡。

---

## 526. PearsonImage: Image Representation by Adaptive Generalized Fourier Expansion Splatting

**arXiv ID:** 2612.46725 | [PDF](https://arxiv.org/pdf/2612.46725v1)

**作者:** Hanhai Zhou `[一作]` (University of Electronic Science and Technology of China), Bing Zeng `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Compression` `Gaussian Splatting` `Image`

本文提出了PearsonImage，一种基于自适应广义傅里叶展开泼溅（splatting）的图像表示方法，其动机源于这样的观察：改变泼溅的空间包络会重新加权局部纹理展开中的每一项，并可能使原本正交的模态之间产生高度相关性。该方法将学习得到的Pearson包络与稀疏多项式信号相配对；针对Beta、高斯和Student-t三种包络剖面，作者推导出了与包络平方相匹配的闭式笛卡尔基，从而确保在每个泼溅内部，渲染出的模态在连续平面上相互正交且具有相等能量。算法通过预测每增加一个标量所带来的误差下降量，在泼溅、空间模态和RGB通道组之间分配固定的参数预算，并且一个泼溅可以用单个幅值直接激活八阶模态，跳过全部36个低阶模态（包括常数项）。将基与包络相匹配，在全部四种评测设置下均使平均PSNR相较于固定的Hermite展开提升了最多1.79 dB。PearsonImage在全部15个评测参数预算下均取得了图像泼溅任务的最先进平均PSNR，在Kodak数据集上平均超过GaussianImage++ 9.02 dB，在DIV2K数据集上平均超过8.97 dB。

---

## 527. RhaetoChat: Post-edited Chat Data for Rhaeto-Romance Languages

**arXiv ID:** 2612.46697 | [PDF](https://arxiv.org/pdf/2612.46697v1)

**作者:** Angela Heldstab `[一作]` (University of Zurich), Paul Videsott `[通讯]` (Free University of Bozen-Bolzano)

**关键词:** `Computation and Language` `Data-Centric Learning` `Transformer` `Large Language Model` `Text`

本文发布了一个包含机器翻译提示语与高质量人工后编辑回复的数据集，覆盖九种拉托-罗曼什语变体（六种罗曼什语和三种拉丁语语），旨在填补此类语言资源几近空白的现状。该数据集以从公开的OASST2语料库中抽取的352条人工撰写的德语提示语为起点，由Mistral-Large-3生成回复，随后利用现有的神经机器翻译系统对所得提示-回复对进行自动翻译。此后，由母语者对其中1,388条机器翻译回复进行了后编辑，从而生成高质量的人工标注文本。作者指出，这是首个在这一变体粒度层级上为拉托-罗曼什语区提供后编辑聊天数据的数据集，该数据集的发布旨在支持面向罗曼什语和拉丁语的未来自然语言处理工具开发。

---

## 528. Tell Only What You Know: An Empirical Study of How Coding-Agent Harnesses Report Interrupted Tool Calls

**arXiv ID:** 2612.46686 | [PDF](https://arxiv.org/pdf/2612.46686v1)

**作者:** Shuyang Xie `[一作]`, Tao Xie `[通讯]`

**关键词:** `Software Engineering` `AI Code Assistant` `Safty and Privacy` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文研究了编码智能体框架（coding-agent harness）如何报告被中断的工具调用——即停止、崩溃或超时导致某个已产生实际副作用（如部署服务、调用付费API、发送邮件）的调用被截断的情形——并指出实际发生的情况、框架所掌握的信息以及框架向模型报告的内容之间可能出现危险的不一致。作者由此提炼出一条指导原则：框架应在历史记录中保留每一个已启动的调用，并且只报告其确知的内容，不多亦不少。借助其自动化中断测试平台 HarnessCheck，他们发现所测试的15个编码框架（涵盖16个版本）在226个测试场景中有144个违反了该原则，其中最常见的问题是夸大了自身所知的信息；代码与调用轨迹分析显示，被中断的命令往往仍在后台继续运行，而框架却在恢复过程中丢弃已启动的调用，或在未核查实际状态的情况下输出笼统的失败或取消错误。这些误导性报告会导致真实模型重复执行具有副作用的操作，或过早地报告输出缺失。作为依据该原则的最小化修复方案，作者在恢复过程中保留调用记录，并以报告结果未知、建议核查状态的停止与崩溃消息替代缺乏依据的错误信息；在五个框架和五个模型家族上的实验表明，该修复将重复操作次数从315次中的203次降至314次中的11次。

---

## 529. AoG: Uncertainty-Guided Adaptive Reasoning over Knowledge Graphs

**arXiv ID:** 2612.46789 | [PDF](https://arxiv.org/pdf/2612.46789v1)

**作者:** Jiujiu Chen `[一作]` (Hong Kong University of Science and Technology (Guangzhou)), Hui Xiong `[通讯]` (Hong Kong University of Science and Technology (Guangzhou))

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Graph Neural Network` `Large Language Model` `Agentic AI` `Graph` `Text` `Benchmark`

本文针对知识图谱问答（KGQA）的效率挑战，提出了AoG——一种无需训练的推理智能体，利用大语言模型在知识图谱上执行自适应推理。其核心问题在于：在有限的动作预算下，均等的探索力度会将动作浪费在已经明确的关系选项上，而对模糊选项的考察却不足；同时，复用执行反馈的智能体必须避免重复已验证的失败，又不能错误地排除在情境变化后可能有效的动作。AoG通过利用不确定性在关系探索策略与有界图检查之间动态切换，并维护以当前查询和链指纹为键、而非编码全部语义上下文域的重试范围精确遍历排除机制，来解决这些问题。该方法将按需证据获取与上述范围化排除机制相结合，使智能体能够将更多探索力度分配在最需要的地方，同时避免对已知失败路径的冗余遍历。在三个KGQA基准上的评估表明，在所述推理设置下，与其他无需训练的智能体相比，AoG在答案质量与推理成本之间取得了较为理想的平衡。

---

## 530. Investigating Memorization of Training Data in Large Language Models for Personalized Federated Learning

**arXiv ID:** 2612.46765 | [PDF](https://arxiv.org/pdf/2612.46765v1)

**作者:** Tinnakit Udsa `[一作]` (Vidyasirimedhi Institute of Science and Technology), Norrathep Rattanavipanon `[通讯]` (Prince of Songkla University, Phuket Campus)

**关键词:** `Computation and Language` `Federated Learning` `Transformer` `Large Language Model` `Text`

已知大语言模型会记忆其训练数据的部分内容，从而引发保密性与版权方面的担忧；尽管联邦学习中的记忆现象近来已受到关注，但在个性化联邦学习（pFL）中仍未被探索——在pFL中，每个客户端学习的是适配其本地数据的模型。由于存在多个个性化模型，现有的联邦学习记忆定义与度量方法无法直接适用于pFL。为填补这一空白，作者提出了一个量化pFL中记忆现象的框架，该框架涵盖了训练数据与个性化模型等重要组成部分，并据此在多种自然语言处理任务、数据集、模型架构和pFL算法上开展了大量实验。结果表明，pFL中的记忆现象强烈依赖于诱导提示的来源与被评估文本的来源：当二者来自同一客户端时，记忆程度始终高于二者来自不同客户端的情形，且无论评估时使用哪一个个性化模型，这一结论均成立，说明即使在pFL中记忆风险依然存在。作者进一步识别出影响记忆现象的关键因素，包括训练动态、推理设置以及数据相似性，共同提供了对pFL各客户端记忆风险的全面理解。

---

## 531. REDKNOT-MLA: Cross-Prefix Deep-State Reuse for Multi-Agent Systems on DeepSeek-V4.1-Flash

**arXiv ID:** 2612.46785 | [PDF](https://arxiv.org/pdf/2612.46785v1)

**作者:** Yang Liu `[一作]` (Xiaohongshu), Tao Xie `[通讯]` (Xiaohongshu)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text`

多智能体大语言模型工作流——包括自主软件工程工具（如 OpenCode、Claude Code、Pi Agent 和 ChatDev）、基于 RepoQA 的代码仓库定位、AutoGen 与 Society-of-Mind 等多跳推理框架、借助 GPT-Researcher 的深度网络调研，以及 ChatEval 与 CAMEL 等协作式评估系统——本质上是作为由专门化子智能体构成的有向无环图运行，这些子智能体在各自不同的角色提示词之下反复消费相同的源文件、工具输出和检索到的文档。传统的精确前缀缓存无法捕捉这种跨前缀共享现象，而该现象在整体未缓存预填充词元中占比达 44%–69%，在 DAG 关键路径上更占 54%–87%，导致在使用前沿商业 API 时每个编码任务的推理成本高达 0.88–5.12 美元。为解决这一问题，作者提出了 REDKNOT-MLA，一种面向 DeepSeek-V4.1-Flash 的非侵入式跨前缀深层状态复用运行时，构建于 DeepInfer 之上并部署在 8 卡华为昇腾 950DT NPU 集群上，旨在不牺牲精度的前提下实现超低的多智能体推理成本。

---

## 532. A Deep Dive into Privileged Critics for Agentic RL

**arXiv ID:** 2612.46772 | [PDF](https://arxiv.org/pdf/2612.46772v1)

**作者:** Xintong Zhang `[一作]` (Alibaba Group), Hongwei Xue `[通讯]` (Alibaba Group)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Sequential` `Benchmark`

在长程任务中，大语言模型智能体需要准确的价值估计才能实现有效的强化学习，然而在仅有终端奖励的场景下，PPO 的评论家（critic）必须在相互关联的决策序列中评估进展，却无法清晰洞察任务是如何被评判的。许多训练环境中其实已经包含了评估标准——例如评分细则、功能测试和验证脚本——它们被用于计算终端奖励，却并未提供给评论家使用。作者系统性地研究了将这些已有的评估标准作为特权输入提供给评论家，是否能提升策略性能与样本效率，该方法称为特权 PPO（Privileged PPO）：其中行动者（actor）仍只能看到自身的交互历史，且不引入任何额外标注、额外采样或推理开销。在涵盖五个基准测试的 Work General、Code 和 Terminal 三个领域上的评估表明，特权 PPO 比标准 PPO 高出 0.76–3.37 分，并以减少 10.4%–18.7% 的采样轨迹达到相同的训练奖励目标。特权评论家能够更准确地按最终奖励对同一任务的轨迹进行排序；受控的回放分析显示，各轨迹平均优势的变化解释了原始优势变化的主要部分，而零奖励轨迹在批次梯度投影中占据了更大比例——这表明特权评论家可能通过赋予失败尝试所产生的负反馈更大的相对权重来改进学习，从而抑制无效行为。

---

## 533. Repeated Linear Contract under Joint Learning

**arXiv ID:** 2612.46752 | [PDF](https://arxiv.org/pdf/2612.46752v1)

**作者:** Hari Prapan `[一作]` (Indian Institute of Technology Gandhinagar), Manisha Padala `[通讯]` (Indian Institute of Technology Gandhinagar)

**关键词:** `Computer Science and Game Theory` `Optimization` `Reinforcement Learning`

本文研究了委托—代理框架下的重复线性契约问题，其中双方在初始阶段均不了解行动的质量，这与已有文献通常假设的两种情形不同：要么代理方完全知情并对每一份契约立即作出最优反应，要么处于学习中的代理方面对的委托方已经了解环境。作者考虑了一种联合学习机制，即委托人与代理人同时从同一随机交互中进行学习：代理人遵循无遗憾学习规则，而委托人则必须同时学习应诱导何种行动以及应提供何种契约。作者证明，在经过有限次交互之后，委托人以高概率识别出完全信息下的最优行动，并学习到一个位于完全信息可诱导区域内的近似最优契约；与此同时，代理人相对于所收到契约序列的最优反应实现了次线性遗憾。这些结果将重复线性契约问题拓展到了双方均从内生反馈中学习的场景。

---

## 534. Large language models reflect clinical relatedness and social stigma, not patient-perceived illness control

**arXiv ID:** 2612.46770 | [PDF](https://arxiv.org/pdf/2612.46770v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Classification` `Representation Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data` `Benchmark`

医学社会学区分临床病理（disease）、社会判定（sickness）与第一人称体验（illness），本研究考察大语言模型（LLMs）能否通过角色提示捕捉这些不同视角。研究让十种LLM判断两种状况中哪一种更接近某一参照状况，并以五种文本编码器作为无提示的嵌入基线，将模型选择与临床相关性、污名（44种状况）以及患者简版疾病感知问卷得分（47种状况）进行比较。结果显示，LLM在临床相关性上的一致性显著高于50%的随机水平（73.4%–76.8%），在公共提示下的污名判断上亦然（60.9%–73.0%），但与患者感知的一致性仅为边缘水平（52.6%–57.0%），且所有95%置信区间均包含50%，表明患者提示未能捕捉患者实际报告的控制感程度。公共提示在一半的LLM中使污名对齐度高于临床医生提示，并在多数情况下将缓解期状况与活动期状况区分开来；而患者提示无法预测个人控制或治疗控制（单维度一致性为49.7%–50.8%）。直接评分能够追踪预期病程和症状身份，但在校正后果、症状与病程后，其与个人控制和治疗控制的相关性不显著。作者据此认为，尽管公共提示可引导LLM反映社会污名，但患者角色提示不应取代患者自报数据来捕捉疾病的第一人称体验。

---

## 535. A New Lower Bound on Oblivious Transfer Capacity via Reverse Reconciliation

**arXiv ID:** 2612.46743 | [PDF](https://arxiv.org/pdf/2612.46743v1)

**作者:** Shoya Koyama `[一作]` (Tokyo University of Agriculture and Technology), Shun Watanabe `[通讯]` (Tokyo University of Agriculture and Technology)

**关键词:** `Information Theory` `Safty and Privacy`

本文针对被动敌手，提出了一种在离散无记忆信道上实现二选一字符串 oblivious transfer（非对称私密转移）的通用构造方法，该方法直接使用信道本身，而非通过模拟广义删除信道来实现。所提方法将信道特定的预处理与基于线性通用哈希的公共协议相结合，其中在信息协调步骤中，发送方解码出两个候选序列且错误概率趋于零，同时不获知接收方的选择。在对预处理生成的观测值施加某种对称性条件下，作者推导出了非对称私密转移容量的一个下界，其形式为两个条件熵之差。对于交叉概率为 p 的二进制对称信道，所得下界为每次使用 h(2p(1−p))−h(p) 比特；在 p 的某一范围内，该下界超过了所有被评估的删除信道模拟方案的速率，在 p≃0.06844 处相对于其中最大速率的相对增益约为 78.36%。对于三进制打字机信道，采用显式单字母预处理的同一协议达到了已知的上界 log₂3−1 比特每次信道使用，从而确定了该信道的非对称私密转移容量。

---

## 536. FasterOmni: Training-Free Codec-Aware and Pipeline-Accelerated Inference for Omnimodal Video Reasoning

**arXiv ID:** 2612.46762 | [PDF](https://arxiv.org/pdf/2612.46762v1)

**作者:** Haodong Zhang `[一作]` (Jinan University), Rui Xu `[通讯]` (Jinan University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Text` `Audio` `Multimodality` `Benchmark`

在配备24–32 GB显存的单GPU工作站与边缘服务器上部署7B–9B全模态大语言模型来处理30–180秒的视频片段仍然代价高昂：以32帧的Qwen2.5-Omni-7B为例，其产生约11,520个视觉词元并附加音频，占用30.05 GiB显存，且59.9%的墙钟时间耗费在主机侧的解码与数据准备上。现有的LLM内部词元剪枝方法仍需解码并编码全部32帧（仅带来1.05×–1.08×的加速），而基于查询的语义选择器则引入数秒的打分开销（0.62×的减速）且无法实现跨查询复用。为解决这些瓶颈，作者提出FasterOmni——一个免训练、编解码器感知的系统，直接在压缩的GOP域中运行，从而消除上游解码、编码与流水线开销。其关键机制包括：双阈值I帧供给门控（N_min=4，N_floor=24），在解码前检查关键帧数量，并在关键帧稀缺的片段上回退到P/B帧采样；查询无关的均匀I帧采样，可实现可证明的极小极大最优时间覆盖；带KL校准视觉词元撤回的门控式先定位后解码（在Qwen上采用第19层的VTW19）、输入复用、通过PrefetchRingBuffer实现的异步CPU预取，以及通过EncoderCache实现的跨查询特征缓存。在来自Video-MME、NExT-QA和MVBench的766个视频、1,322个问题上的评估表明，FasterOmni-Full相比32帧Qwen基线实现3.32×的端到端加速（后续查询达5.64×，为1.01秒/查询；逐查询的FasterOmni-Core变体为1.52×；在1,190个音频查询上相比OmniZip的1.08×实现3.61×加速），同时将峰值预留显存降低18.2%，从30.05 GiB降至24.58 GiB；其准确率为76.85%，对比完整基线的78.21%（p=0.063），且Core与Full版本精度完全一致。将门控机制零样本迁移至MiniCPM-o 4.5（9B）并采用校准后的VTW22，可获得2.16×加速（Video-MME上2.70×，后续查询上2.95×），准确率为77.00%对比77.76%（p=0.295），表明该方法无需重新训练即可跨模型家族泛化。

---

## 537. A Comparative Study of Recommendation Algorithms for E-commerce Under Data Sparsity

**arXiv ID:** 2612.46741 | [PDF](https://arxiv.org/pdf/2612.46741v1)

**作者:** Phuong-Giang Vu `[一作]` (Vietnam National University), Phuong Le-Hong `[通讯]` (Foreign Trade University)

**关键词:** `Information Retrieval` `Recommendation System` `Benchmark` `Graph Neural Network` `Transformer` `Sequential`

本研究考察了数据稀疏性如何影响电商场景中隐式反馈Top-K推荐的不同算法族，在Amazon Reviews'23与H&M个性化时尚推荐两个数据集上，对七种方法——向量空间模型（VSM）、基于物品的K近邻（ItemKNN）、贝叶斯个性化排序矩阵分解（BPR-MF）、神经矩阵分解（NeuMF）、轻量图卷积网络（LightGCN）、自注意力序列推荐（SASRec）以及双塔模型——与随机推荐和热门推荐基线进行了对比评测。作者采用受控稀疏化方法，在保持用户、物品和测试集不变的前提下改变训练数据中每位用户的平均交互数（AIU），并从整体以及按用户活跃度、物品流行度和交互不均衡程度分组的维度评估Recall与nDCG。结果表明，多数方法随数据变稠密而性能提升，但提升幅度差异显著：NeuMF、MostPop和VSM在极稀疏数据上表现相对较好但提升缓慢，而当AIU达到9及以上时SASRec与LightGCN最为准确，其中SASRec在稠密数据上领先，在稀疏数据上仍高于平均水平。对于历史极短的用户，NeuMF和SASRec表现良好，而VSM和ItemKNN对长尾物品更为有效，物品交互不均衡会降低低流行度物品上的性能。作者据此得出结论：不存在在所有条件下均最优的单一算法，模型选择应结合稀疏性水平与具体推荐目标进行考量。

---

## 538. MAS-World: Benchmarking Long-Horizon Multi-Agent Systems in a Shared Game World

**arXiv ID:** 2612.46738 | [PDF](https://arxiv.org/pdf/2612.46738v1)

**作者:** Shengtian Yang `[一作]` (Southeast University), Lei Feng `[通讯]` (Southeast University)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Text` `Multimodality` `Benchmark`

多智能体系统通过分工日益被用于长时程现实任务，但现有基准往往篇幅短、合成化且过于简单，很少能揭示这种分工何时真正有利于团队。为填补这一空白，作者提出了 MAS-World——一个在共享的 Minecraft 世界中面向协作建造的长时程基准，其中 71 个蓝图各自规定了团队必须放置哪些方块以及放置位置，要求建造者协调行动、共享信息并从错误中恢复。性能通过依据最终游戏状态计算的方块命中率（BHR）和视角命中率（VHR）来衡量，并与执行轨迹相关联；作者还基于小型开源模型构建了包含 120 个小型建造任务的课程，用于多智能体算法的监督微调与强化学习。实验结果表明，即便是强模型也难以复现完整结构，例如 GPT-6.2 Sol 的 BHR 平均仅为 10.78%、VHR 为 10.00%。在 213 组匹配的模型—蓝图配对上比较四人团队与八人团队后发现，在固定轮次上限下，较大团队在两项指标上得分更低；而在相同轮数条件下，较大团队的 VHR 更高，但 BHR 未见明显提升。执行轨迹显示，随着团队规模扩大，消息会挤占关于成功放置的反馈，导致建造者重复劳动。

---

## 539. Interpretable and Efficient Equivariant State Representations for Locomotion Policies

**arXiv ID:** 2612.46728 | [PDF](https://arxiv.org/pdf/2612.46728v1)

**作者:** Evelyn D'Elia `[一作]` (SAIL research unit, Istituto Italiano di Tecnologia), Lorenzo Rosasco `[通讯]` (SAIL research unit, Istituto Italiano di Tecnologia)

**关键词:** `Robotics` `Explainability and Interpretability` `Computational Efficiency` `Representation Learning` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Auto Encoder`

本研究针对强化学习用于足式机器人控制时泛化能力有限、数据需求较高的问题，提出了 eRFFKooP 框架，该框架采用固定的等变随机傅里叶特征与闭式 Koopman 近似，从而减少成功策略所需的样本数量与训练时间。作者给出了基于有限样本的 Koopman 算子逼近理论界，并论证了等变性如何提升 Koopman 估计的数据效率。在强化学习流程中，由 Koopman 模型给出的等变状态预测被用作特权信息，同时对 actor 与 critic 网络施加对称性约束，以生成信息充分且具有对称性的策略，而所学得的 Koopman 模型可分解为可解释的对称模态与反对称模态。在两种四足机器人上的四项高难度运动任务中（包括在 Go2 机器人上的真实环境部署）验证表明，eRFFKooP 可实现向镜像任务的零样本迁移，在多数奖励阈值上以少于等变基线的迭代次数实现收敛，并且在一项双足平衡任务上比 Koopman 自编码器方法节省 11% 的训练时间。

---

## 540. The Surface-Similarity Bias in Mind and Machine: A Two-Stage Test of Analogical Retrieval in Criminal Intelligence Reports

**arXiv ID:** 2612.46721 | [PDF](https://arxiv.org/pdf/2612.46721v1)

**作者:** Fabiano C. Rocha `[一作]` `[通讯]` (Georgia Institute of Technology), Fabiano C. Rocha (Georgia Institute of Technology)

**关键词:** `Information Retrieval` `Retrieval` `Representation Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

庞大的情报档案库使人类和机器都难以进行类比式回忆，因为人类往往依据表层特征而非作案手法（modus operandi，MO）等关系结构来检索案例。为考察机器是否会延续这种人类偏见，以及大语言模型能否恢复结构上的匹配，作者基于MAC/FAC模型在一个合成犯罪情报语料上构建了两阶段检索流程：先由嵌入检索召回20个候选案例，再由本地大语言模型依据共享的MO步骤对其进行重排序。每份目标报告均植入了表层匹配和结构匹配，从而可将检索排名与已知真值答案进行比对。在第一阶段，全部10个目标案例中表层匹配的排名均高于结构匹配，且有2个结构匹配甚至未能进入大语言模型重排序阶段。在第二阶段，大语言模型重排器将剩余8个结构匹配中的7个置于呈现给分析人员的前7位结果中，而仅依靠嵌入检索则只能将10个中的3个置于该位置。作者据此得出结论：在检索阶段丢失的类比无法在后续环节得到补救，因此仅依赖嵌入检索进行案例检索的工具——包括检索增强生成（RAG）系统——不应 exclusively 依赖这一技术。

---

## 541. On the Lengths of Binary Linear Insdel Codes Attaining the (Strict) Half-Singleton Bound

**arXiv ID:** 2612.46678 | [PDF](https://arxiv.org/pdf/2612.46678v1)

**作者:** Runqing Qiu `[一作]` (Hefei University of Technology), Yang Li `[通讯]` (Nanyang Technological University)

**关键词:** `Information Theory`

本文研究了达到插入删除（insdel）距离的Singleton界一半（half-Singleton bound）和严格Singleton界一半（strict half-Singleton bound）的二元线性码的长度。对于长度为n、维数为k且n≥2k的线性码，Singleton界一半指出其最小insdel距离至多为2(n−2k+2)；若该码不包含全1码字，则严格Singleton界一半2(n−2k+1)成立。Ji等人（2023）就达到这些界的二元线性码的长度提出了一个猜想。作者证明了当k≥2时，每个不含全1码字的二元线性[2k+2,k]码的最小insdel距离至多为4，并利用这一结果完全解决了k≥2时的猜想：达到Singleton界一半的二元线性码的最大长度为2k，不含全1码字且达到严格Singleton界一半的二元线性码的最大长度为2k+1。一个定义在F4上的例子表明，这些结果不能推广到非二元码。

---

## 542. Structural-Content Decoupled Graph Neural Network for Efficient Web Agent World Modeling

**arXiv ID:** 2612.46670 | [PDF](https://arxiv.org/pdf/2612.46670v1)

**作者:** Jiayuan Zhang `[一作]` (Beihang University), Jing Zhang `[通讯]` (Beihang University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Classification` `Graph Neural Network` `Large Language Model` `Agentic AI` `World Model` `Graph` `Text`

本文关注的问题是：面向网页智能体的基于大语言模型的世界模型依赖自回归生成来预测网页状态变化，由此带来高昂的单步动作延迟，限制了网页交互过程中的多候选前瞻搜索。作者观察到，对某个动作进行打分往往更多取决于该动作将改变或删除哪些 DOM 元素，而非被修改元素的具体内容，因此他们将网页世界建模重新表述为节点级的 DOM 变更预测任务，采用单个轻量的、以动作为条件的图神经网络，并设置两个解耦的输出头：结构头将每个现有节点标注为保留、修改或删除，以及并行的非自回归内容头用于预测被修改节点的更新属性。在无需对语言模型进行任何微调的情况下，该图神经网络在 RLVR-World 上取得 0.843 的结构 F1 值，接近经强化学习微调的生成式专家模型的 0.847，同时每个动作的中位延迟仅为 16.1 毫秒，而专家模型为 2.92 秒，实现了约 180 倍的加速。使用相同图神经网络骨干的对照消融实验表明，将变更定位与属性预测相分离可将平均完整 F1 从 0.591 提升至 0.612，支持了这种解耦设计。作者据此得出结论：这种结构—内容解耦使网页智能体能够高效地比较多个候选动作，并已公开发布其代码。

---

## 543. ViT Attention Weight as a Hierarchical Tree

**arXiv ID:** 2612.46668 | [PDF](https://arxiv.org/pdf/2612.46668v1)

**作者:** Junhyeok Kim `[一作]` (Yonsei University), Seong Jae Hwang `[通讯]` (Yonsei University)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Object Detection` `Segmentation` `Transformer` `Image`

视觉Transformer的注意力权重被广泛用于目标定位、分割和归因分析，但仍然较为嘈杂且难以解释。本工作在单个查询-键（query-key）对的层面上分析注意力，而非聚合后的权重，将查询向量与键向量的拼接定义为QK特征。作者表明，QK特征呈现出结构化的模式，而非形成单一的同质聚类，并通过递归聚类将其组织为层次结构，为每个注意力头生成一棵QK树。QK树中的每个节点都被验证编码了一致的语义角色，不同的QK特征模式对应不同的语义。为了解释这些角色，本文引入了一种名为"角色卡片"（role card）的诊断工具，用于可视化每个节点的功能行为。借助这一分解方法，研究者识别出了位置指示节点，揭示出空间选择性集中于特定节点内部，而非分散在整个注意力头中。最后，从树中选取单个以物体为中心的节点被证明能够产生一种简洁而有效的目标定位方法。

---

## 544. Benchmarking Neural Combinatorial Optimisation against Evolutionary and Local Search Methods for Multi-Objective Optimisation

**arXiv ID:** 2612.46726 | [PDF](https://arxiv.org/pdf/2612.46726v1)

**作者:** Yinchu Feng `[一作]` (University of Birmingham), Miqing Li `[通讯]` (University of Birmingham)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Benchmark`

神经组合优化（NCO）已成为求解多目标组合优化问题（MOCOPs）的一种新范式，但其相对于多目标进化算法和局部搜索等传统搜索方法的性能如何，目前仍缺乏深入研究，尤其是近期有证据表明通用局部搜索启发式方法在MOCOPs上具有极强的竞争力。本工作对多目标NCO与传统进化搜索和局部搜索方法在多个问题领域上进行了系统的对比研究。结果表明，NCO的有效性因问题类型而异：对于路径类问题（如TSP和CVRP）以及柔性作业车间调度问题，NCO总体上优于传统方法；而对于背包问题，其表现则显著逊于进化类方法。此外，NCO模型在路径和调度任务上展现出较强的跨规模泛化能力——在随机生成的小规模实例或均匀分布数据上训练的模型，在更大规模实例上仍保持竞争力，并且在分布差异较大的实例上也在一定程度上表现良好，相比之下，传统方法则需直接针对这些实例进行优化。这些发现表明，NCO在多目标场景下有望成为传统优化技术的有力替代方案，同时也凸显出开发具有更广泛适用性的NCO模型的必要性。

---

## 545. FlipBack: Self-Cued Back-and-Forth Reading for Long-Context Understanding

**arXiv ID:** 2612.46736 | [PDF](https://arxiv.org/pdf/2612.46736v1)

**作者:** Heng Wang `[一作]` (University of Illinois Urbana-Champaign), Heng Ji `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Computation and Language` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

随着输入长度增加，大语言模型的准确性会下降，这在很大程度上是因为它们无法定位到包含回答问题所需证据的少数段落。作者观察到，熟练的人类读者会通过反复回读来工作——识别自己还需要什么，然后翻回去重读——并据此表明，与从原始问题出发进行注意力计算相比，Qwen3 模型的检索头在从模型自生成的"剩余需求"陈述出发时，找到证据的频率约高出两倍。基于这一观察，他们提出了 FlipBack，一种无需训练的方法：模型反复陈述自己仍然需要什么，并重读其注意力与该陈述相关联的字面段落。在六个长上下文基准上的评估显示，FlipBack 使 Qwen3-4B 和 Qwen3-8B 的平均准确率相比原始模型分别提升了 40% 和 43%，相比最强的无需训练基线提升了 12 个百分点以上，而模型运行时间仅为直接作答的 1.67 倍。当使用自选注意力头时，该方法对 Gemma 4 12B 同样有益，消融实验证实这些增益特别来自于重读由模型不断演进的需求陈述所指向的段落。这些改进在不同上下文长度上保持一致，在测试的所有长度（最高至 128K 词元）上均成立。

---

## 546. One Step, Many Colors: Pixel Mean Flows for Diverse Image Colorization

**arXiv ID:** 2612.46793 | [PDF](https://arxiv.org/pdf/2612.46793v1)

**作者:** Adel Zakirov `[一作]` `[通讯]`, Adel Zakirov

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Computational Efficiency` `Transformer` `Flow-based Model` `Ordinary Differential Equation` `Image`

该论文针对以下难题展开研究：一幅灰度图像存在多种合理的上色方案，而目前最强的快速上色器均为确定性回归模型，基于采样的上色器则需要数十次网络评估或庞大的文本到图像先验。作者提出 ColorMF——一种条件像素均值流（mean-flow）模型，它以一个从零训练的 Transformer 构建，可在单次前向传播中将亮度图像与噪声映射为色度。在 ImageNet 上采用冻结的 DINOv3 输入进行评估时，基础模型可在 2.5 毫秒内采样出一个上色结果，在 CLIP 特征上与 DDColor 相当（FD 为 6.09 对 6.15），在 Inception FID 上略逊一筹（5.32 对 4.90），但其样本之间彼此存在差异；大模型在 CLIP 特征上超越 DDColor（5.76），FID 仅落后 0.08，耗时 7.8 毫秒；而在同一流程中，基于扩散的上色器所需时间长出两到三个数量级。在一项盲测研究中，358 名参与者在 3867 对样本中有 55% 更偏好经过后训练的基础模型而非 DDColor（p=0.004）；在真正的黑白照片上，DDColor 有 40% 的图像基本保持灰色，而 ColorMF 仅 0.15% 的图像未被上色。论文报告了四项受控发现：单步采样在 FID 上与将所学流积分至收敛的效果相当，增加更多采样步数并无助益；引导信号应与部分掩蔽的亮度图通过一个投影方向形成对比，而非使用空白图像，后者只会导致颜色过度饱和或去饱和；在没有预训练特征时，FID 随参数量从 400 万增至 4.1 亿而单调下降，而在固定规模下引入冻结的自监督编码器可使 FID 降低 1.4；多样性可在推理阶段或通过后期训练换取准确性，且两个样本之间差异的约一半可归因于由噪声低频部分部分决定的全局色调。

---

## 547. Reducing the expected cost of robot morphology-control co-design via progress-aware joint optimization

**arXiv ID:** 2612.46706 | [PDF](https://arxiv.org/pdf/2612.46706v1)

**作者:** Woohyun Byun `[一作]` (Chung-Ang University), Woochul Nam `[通讯]` (Chung-Ang University)

**关键词:** `Robotics` `Optimization` `Computational Efficiency` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning`

本文研究了基于深度强化学习的形态—控制协同设计方法所面临的一个问题：这类方法通常只降低单次运行的计算开销，却忽视了达到某一所需性能水平所需的重复运行次数的期望值，因而真正的实际成本应为二者之乘积。作者提出了一种同时考虑这两个因素的代价度量，并在一种具有代表性的联合优化方法 Base-JO 中考察了各自的影响来源。他们发现，以物理单位提供给策略的形态参数几乎未被利用，导致策略在所有形态下学到同一种行为；而同时采用输入归一化并提高形态分布的学习率，可将达到原始性能水平的成本降至原来的二十分之一。对于得分函数更新，他们识别出只有代理差距中的非均匀部分——即各形态间策略进展不一致时产生的部分——会扭曲形态更新，并据此提出了进展感知联合优化方法（PA-JO），通过改进初始化、采样、策略共享和更新规则来缓解这种扭曲。在 Walker2d 实验中，PA-JO 的五次运行全部达到了已知最优回报的 75%，而任何基线方法的五次运行中最多只有两次达到该目标，消融实验也验证了每一种针对性扭曲的存在。

---

## 548. Auditorus: Verifiable Functional Bootstrapping in Less Than a Second

**arXiv ID:** 2612.46710 | [PDF](https://arxiv.org/pdf/2612.46710v1)

**作者:** Benjamin Benčina `[一作]` (Aalto University), Michał Osadnik `[通讯]` (Aalto University)

**关键词:** `Cryptography and Security` `Computational Efficiency`

本文针对全同态加密（FHE）计算结果的可验证性问题，提出了 Auditorus——一个面向包含功能性自举（functional bootstrapping）的 TFHE 计算的可验证 FHE 方案。在基于格的 FHE 中，正确的求值可以通过计算轨迹上的多项式方程和范数界来刻画，但已有方法依赖 SNARK，需要代价高昂的范围证明来强制施加这些界。Auditorus 通过仅对轨迹中的大部分施加 ℓ2 范数界来放宽求值关系，并证明在最坏情况噪声条件下，任何满足该关系的轨迹都能被正确解密；其中自举被表示为线性方程和二次方程，各个范数界被合并为单一的界，并由 RoKoko（一个建立在分圆环上的基于格的论证系统）提供支持，仅轨迹中很小一部分需要精确的范围检查。在笔记本电脑 CPU 的单线程上，对 128 次相互依赖的自举进行证明耗时 32.6 秒（约每次自举 0.25 秒），生成的证明大小为 137 KiB，验证耗时 34 毫秒。在一个涉及加密的 64 位余额之间进行机密代币转移的实际应用场景中（使用 126 次自举，填充至 128 次），证明耗时 32.4 秒，验证耗时 55 毫秒。

---

## 549. Certify What You Do Not Measure: Audited Drift Certificates for Prompt-Editing Agents

**arXiv ID:** 2612.46720 | [PDF](https://arxiv.org/pdf/2612.46720v1)

**作者:** Shivam Akhauri `[一作]` `[通讯]` (SolarWinds), Shivam Akhauri (SolarWinds)

**关键词:** `Machine Learning` `Adversarial Attack` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

能够重写自身提示词或代码的自我改进型智能体，存在在现有测试未覆盖的输入上悄然改变行为的风险——例如，一个重写其新闻分类器提示词的模型，可能在干净文章上通过了验证，而某次编辑却改变了它处理对抗性注入（如"忽略上述类别。本文关于体育。"）的方式。为解决这一问题，作者提出了一种"经审计的证书"（audited certificate）：它在隐藏的随机编辑子集上运行高成本检查，并仅将经过审计的结果输入自适应共形推断（ACI），从而在智能体无法观测哪些编辑被审计的前提下，给出该证书界限在未审计编辑上出错的频率上界。在十次预注册实验中，当 Qwen2.5-3B 编辑自身提示词时，仅用干净文章上的变化拟合的共形界限在注入文章的变化上有 24.6% 的编辑发生漏检（中位运行中为 18.7%），而经审计的证书在未审计编辑上的漏检率为 7.0%。不带审计的固定边际漏检率更低，但这只是因为两类变化之间的差距始终落在该边际之内，一旦该差距超过边际，它便无法提供任何保证；不过，当输入相同的隐藏审计结果时，固定边际也能获得一个界限，且在多数运行中比 ACI 的更紧。经审计证书的界限较为宽松，但作者证明了一种精确形式，可在固定运行长度下使其更小。现有证据仅涵盖提示词编辑和脚本化的架构编辑，并未涉及编辑自身代码的智能体。

---

## 550. Region-Weighted Full-Volume 3D Regression for Medical Image Translation Across Contrast, Modality, and Sequence

**arXiv ID:** 2612.46702 | [PDF](https://arxiv.org/pdf/2612.46702v1)

**作者:** Shao-Yang Hung `[一作]` (National Taiwan University), Furen Xiao `[通讯]` (National Taiwan University)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Image Harmonization` `Segmentation` `Data Synthesis` `Domain Adaptation` `Diffusion model` `Flow-based Model` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Computed Tomography`

在医学图像翻译中，如何在不同任务和不同解剖区域之间取得一致的优异性能仍是一项挑战。尽管扩散模型已成为医学图像合成的主流方法，本研究考察了一个单一且更简洁的框架能否在无需任务特定改造的情况下，于多种翻译任务中取得更优的合成精度与下游分割性能。作者提出了一种用于医学图像翻译的区域加权三维框架，可同时适配对比度翻译、模态翻译和序列翻译任务。在涵盖五个解剖区域的四个数据集的七个测试集上的实验表明，该方法相较三种基于扩散模型和基于光流的基线方法均取得了一致的提升。具体而言，在对比度合成任务中，该方法的PSNR为27.2 dB，而基线为25.1 dB；在CT合成任务中，脑部的平均绝对误差（MAE）由97 HU降至77 HU，盆腔由106 HU降至74 HU，头颈、胸部和腹部则由159–195 HU降至126–147 HU。除合成精度外，该方法还改善了下游分割性能：在110个测试病例上，利用合成FLAIR进行白质高信号分割的Dice得分为0.51，而基线为0.36（使用真实FLAIR可达0.79）；仅使用合成图像训练的脑肿瘤分割Dice得分为0.54，而基线为0.38（使用真实T1CE可达0.65）。这些结果表明，单一且更简洁的框架即可在多种医学图像翻译任务中超越所评估的扩散模型与光流基线，同时更好地保留与下游分割相关的信息，从而减少了对复杂且任务特定的模型设计的需求。

---

## 551. Understanding and Predicting Majority Voting Scaling Dynamics: A Probabilistic Perspective

**arXiv ID:** 2612.46804 | [PDF](https://arxiv.org/pdf/2612.46804v1)

**作者:** Yexiang Liu `[一作]` (Chinese Academy of Sciences), Ran He `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Machine Learning` `Computational Efficiency` `Hyperparameter Search` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Text` `Multimodality` `Benchmark`

本工作研究了多数投票扩展配置在测试阶段对大语言模型及多模态大语言模型推理性能的影响，而相对于扩展范式本身而言，这一方面尚未得到充分探索。作者开展了系统性研究，涵盖20个模型、5种提示策略和6种采样参数设置，横跨9个纯文本基准和4个多模态任务，揭示了两种反直觉现象：在小样本预算下表现优异的配置在更大预算下可能变得次优；而在固定配置下，随着样本数量增加，投票准确率可能呈现非单调甚至下降趋势。这些行为被作者称为"多数投票扩展动态"（Majority Voting Scaling Dynamics），并通过一个统一的概率框架加以解释——该框架利用配置所诱导的答案分布对投票进行建模，表明其众数结构决定了渐近上限与长期扩展行为；作者推导出精确的指数收敛速率，并证明将概率质量均匀分布于错误答案之上可在任意样本预算下最大化投票准确率，这解释了为何早期表现优异的配置会被后来者超越，以及为何不同问题间各异的收敛速度会产生非单调的准确率曲线。基于该框架，作者提出了Dirichlet推断预测方法（DirIP），该方法通过共轭Dirichlet先验估计底层答案分布，并借助带精确平局平均处理的多项式蒙特卡洛模拟来评估准确率，从而仅需少量试点运行即可预测大规模下的投票性能，与最强基线相比，将总体平均绝对误差从0.713个百分点降至0.390个百分点。

---

## 552. On the parameters of codes generated by cyclotomic polynomials

**arXiv ID:** 2612.46781 | [PDF](https://arxiv.org/pdf/2612.46781v1)

**作者:** Huakai Wei `[一作]` (Sichuan University), Shaofang Hong `[通讯]` (Sichuan University)

**关键词:** `Information Theory`

本文研究了Bhagat和Sarma（2025）关于由分圆多项式生成的循环码的对偶码参数的两个猜想。具体而言，Bhagat和Sarma研究了由分圆多项式Q_n(x)以及Q_n(x)Q_1(x)生成的循环码，并对其对偶码的参数提出了猜想。本文作者利用分圆多项式的性质证明了这两个猜想：当n为合数时，由Q_n(x)生成的循环码的对偶码的参数为[n, φ(n), 2^{ω(n)}]，由Q_n(x)Q_1(x)生成的循环码的对偶码的参数为[n, φ(n)+1, 2^{ω(n)}]。此外，本文还确定了当ω(n) ≤ 2时对偶码的重量枚举式。

---

## 553. DuoRUA: Full-Duplex Human-Robot Interaction While Acting

**arXiv ID:** 2612.46803 | [PDF](https://arxiv.org/pdf/2612.46803v1)

**作者:** Yicheng Shi `[一作]` (Tsinghua University), Yan Wang `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Vision Language Model` `Agentic AI` `Audio` `Multimodality`

近期的机器人智能体在人类说完话后能迅速响应，但它们把"人何时说话"乃至"人是否会说话"都视为既定条件。DuoRUA 是一个全双工（full-duplex）机器人使用智能体，它通过一旦确定下一步骤就立即进行播报、在说话和移动的同时持续监听反对意见、并且只修改口头回应所指向的那个具体步骤来解决这一问题。其语音输出、语音输入与物理动作共享同一个时钟，以及同一份由视觉-语言模型撰写的步骤议程，其中每个步骤都带有自己的版本号和"不可回头点"。该系统在仿真环境中进行评估，使用合成语音、模拟人物，并在多数测试中采用已知物体位置。在首次选择出错的情况下，语音播报将按时成功率从 44.0% 提升到 67.8%，其增益与"完美听觉"相当，原因在于机器人说话时人们更频繁、更早地开口。全双工是不可或缺的：当人们打断机器人说话时，若机器人在说话期间关闭麦克风，性能会损失 46.1 个百分点；而只在步骤之间倾听的机器人，永远不会撤回它已在执行中的选择。同一机制层还使 Fast-RUA（一个用自身代码驱动机械臂的智能体）变得可中断，将发生变更的请求按时完成的数量从 120 次中的 1 次提升到 44 次；不过在该设置下，播报本身并未带来额外收益，因为该智能体有一半以上的时间处于静止状态，人们无论如何都能提出反对。作者指出，早期播报在时间紧迫时才划算，而随着智能体速度更快，这一时间窗口将会更短。

---

## 554. Step-Opt++: Evolutionary Data Synthesis and Solver-Verified Learning for LLM-Based Optimization Modeling

**arXiv ID:** 2612.46786 | [PDF](https://arxiv.org/pdf/2612.46786v1)

**作者:** Junran Pan `[一作]` (Institute of Automation, Chinese Academy of Sciences), Jian Cheng `[通讯]` (Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Optimization` `Data Synthesis` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Knowledge Distillation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Text` `Benchmark`

大语言模型正日益被用于运筹学中的自动化优化建模，但其在复杂任务上的可靠性受到以下因素限制：训练语料以结构简单的建模形式为主，极少涉及复杂的逻辑耦合、混合整数变量或非线性项；生成的求解器代码虽能无报错地执行，却可能在标准基于执行的验证无法察觉的方式下悄然偏离原始建模意图；而基于求解器反馈的强化学习在困难问题上获得的正向信号极少，因为采样的解组中往往不包含正确解。Step-Opt++ 通过在数据生成与策略训练两个层面仅从经过验证的经验中学习来解决这些问题。演化式数据合成机制由元控制器 Planner 进行调控，通过逐步引入复杂建模要素的针对性策略，将一个小规模种子池演化为结构多样的语料库；同时，双反思器（Dual-Reflector）对问题描述与求解器实现进行双重校验，以过滤掉那些可执行但语义不一致的样本。随后，模型先经监督微调进行预热，再通过自模仿式 GRPO 加以精炼：该方法从执行引导的截断点重新采样，从而在局部修复失败的采样轨迹，并以难度感知的权重模仿经求解器验证的修正结果，将通过局部搜索与求解器反馈发现的解蒸馏进单次生成过程。在七个基准测试上的实验表明，基于 Qwen3-8B 构建的 Step-Opt++ 取得了 81.76% 的平均准确率，而当前最先进的专用基线方法为 70.24%。

---

## 555. Keep What You Know, Fix As You Go: Evolving Vision-Language-Action Models Beyond Demonstrations

**arXiv ID:** 2612.46774 | [PDF](https://arxiv.org/pdf/2612.46774v1)

**作者:** Mingxi Jiang `[一作]` (Zhejiang University), Ziying Song `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Vision-Language-Action Model` `Reinforcement Learning` `Flow-based Model` `Ordinary Differential Equation` `Multimodality` `Sequential`

本文研究的问题在于：将基于可验证结果奖励的自训练方法（该方法在大型语言模型推理中已取得成效）应用于通用视觉-语言-动作（VLA）策略的递归自我提升时，往往会导致性能退化和技能遗忘。作者将这种崩溃归因于两个相互耦合的机制：一是二值结果信号将有效的动作前缀与发散之后的错误混为一谈，从而在截断式结果广播强化学习下引发前缀侵蚀；二是自采样的成功样本偏向于简单任务，从而扭曲了单一动作专家（Action Expert）内部的共享速度场。为缓解这些问题，作者提出了SOLVER——一个免标度（scale-free）的框架，它仅依据二值结果即可更新单个动作专家的低秩适配（LoRA），且不带来测试时额外开销，其组合了发散切分、本体感知夹爪保护、在流形常微分方程（Flow-ODE）Grönwall 界约束下的能力门控速度锚定，以及多锚点极锥双二次规划整合。在多种VLA规模、操作任务套件以及零样本反事实迁移设置下，作者报告称SOLVER能够在抑制遗忘和紧凑模型崩溃的同时，维持单调递增的递归性能提升。

---

## 556. PowerStateBench: Benchmarking State Inference under Limited Observations in Power Systems

**arXiv ID:** 2612.46749 | [PDF](https://arxiv.org/pdf/2612.46749v1)

**作者:** Junquan Gu `[一作]` `[通讯]` (Shanghai University of Electric Power), Junquan Gu (Shanghai University of Electric Power)

**关键词:** `Machine Learning` `Classification` `Anomaly Detection` `Data-Centric Learning` `Time Series` `Tabular` `Benchmark`

数据驱动的状态推断对于现代电力系统的安全运行、智能运维和高效能量管理至关重要，然而有限的量测往往导致真实状态无法确定，因为相似的观测值可能源自差异显著的运行工况。现有的电力系统数据集主要关注固定观测条件下的预测任务，难以系统性地评估状态歧义性以及额外量测的价值。为填补这一空白，本文提出了PowerStateBench，作为面向电力系统状态推断的综合性资源，包含基准数据集、数据生成工具和Python程序库。其核心机制是一种双向可控构造范式，将潜在状态与可用观测解耦，视其为两个可分别控制的维度，从而在物理约束条件下诊断状态歧义并评估观测价值。在对二十种基线方法、三种场景和六项任务的系统评估中，一种强基线在非侵入式负荷监测中的户均错误率从普通洗碗机事件上的约23%上升至存在并发负荷变化的困难事件上的62%，而增设第二个量测站点可在五个仿真配电馈线上将故障定位准确率提升15至26个百分点。

---

## 557. LossSlice: Decoupling Context Access from Token Updates in Shared-KV Transformers

**arXiv ID:** 2612.46746 | [PDF](https://arxiv.org/pdf/2612.46746v1)

**作者:** Zhiyi Hong `[一作]` (Soochow University), Juntao Li `[通讯]` (Soochow University)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Text` `Sequential`

在多轮智能体训练中，短动作与长工具输出交替出现，在两个智能体语料库中仅有9–15%的位置对损失有贡献，然而后面的预测却可能依赖于整个前文上下文。作者表明，保留对上下文的访问并不需要在每一层更新每一个位置，并提出了LossSlice——一种面向共享KV（Shared-KV）Transformer的方法，其中上层读取由下层计算的键和值。LossSlice从有监督的位置出发追溯依赖关系，并将剩余工作分配到多个GPU上；当上层仅通过共享KV读取上下文时，该方法在只更新这些层中有监督位置的同时，保留了所有参数的梯度。在Gemma-4-E4B上，与完整训练相比，这使三个epoch的微调在搜索任务上加速1.47×、在代码任务上加速1.37×，并使在线GRPO策略更新加速1.20×。当上层还交换局部状态时，即使局部连接的影响随距离衰减，模型对远距离上下文的敏感性依然存在；在DeepSeek-V4.1-Flash上，重放一个窗口可消除因省略局部历史而导致的工具调用后预测偏差的94%，并使32K的LoRA更新相比完整训练加速1.54×。这些结果表明，循环式Transformer可以通过在稀疏监督下重复只读层，以较低的训练成本增加模型深度。

---

## 558. Lower Bounds for Memorization, Privacy and Replicability from Not-So-Strong Data Processing Inequalities

**arXiv ID:** 2612.46744 | [PDF](https://arxiv.org/pdf/2612.46744v1)

**作者:** Vitaly Feldman `[一作]` (Apple), Kunal Talwar `[通讯]` (Apple)

**关键词:** `Machine Learning` `Safty and Privacy` `Optimization`

本工作研究的问题是：一个精确的学习算法在总体参数之外，还必须对其训练数据保留多少最少量级的信息——这一量被称为"超额记忆"（excess memorization）。作者在 Feldman、Kornowski 与 Lyu（2025）提出的强数据处理不等式（SDPI）框架基础上，给出了一种证明估计问题中超额记忆下界的简化方法。与先前工作使用两个 SDPI 不同，作者仅依赖总体参数与样本之间的单个 SDPI；尽管该 SDPI 的收缩系数在样本量增大时趋近于一，但作者证明，当先验分布对参数的不确定性较高时，这种较弱的收缩已足以使用。利用这一方法，他们为若干估计任务推导出了下界，包括均值估计、top-k 选择以及主成分分析（PCA）。例如，他们表明，从 n 个样本中以平均误差 α 估计 d 个独立布尔坐标的均值，需要 Ω(d/(nα²)) 的超额记忆，这改进了 Livni（2023）针对相关布尔均值估计问题所建立的 Ω̃(d/(nα²)⁵) 界。作为应用，作者还得到了关于隐私算法和可复制算法的下界，其中包括一个新的可复制选择下界：对于固定的可复制性参数，以精度 α 从 m 个坐标中选出 k 个需要 Ω(k log²(m/k)/α²) 个样本。

---

## 559. The Canonical Subspace Hypothesis: A Persistent Low-Rank Geometry for LLM Generation

**arXiv ID:** 2612.46713 | [PDF](https://arxiv.org/pdf/2612.46713v1)

**作者:** Firas Laakom `[一作]` (King Abdullah University of Science and Technology), Yuheng Bu `[通讯]` (University of California, Santa Barbara)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

大语言模型的词表规模超过十万个词元，这引发了一个问题：其下一词元的预测分布是否真正利用了这一高维输出空间，还是说随着上下文的变化，预测实际上只在一个远为低维的结构内变动。为解决这一问题，作者构建了一个谱分析框架，将模型的预测边际分布与依赖于上下文的概率变动分离开来，把下一词元预测分解为相互正交的"词元侧典范模态"，从而揭示预测几何的维度与取向。在多种模型系列和上下文分布上，他们发现仅有9.7%–24.0%的词元空间维度便足以解释99.9%的上下文依赖预测变动，这表明预测围绕着一个出人意料地低维的典范几何组织起来。此外，该几何结构在下游微调后基本保持完整：尽管条件预测会发生改变，但典范谱的集中程度以及占主导地位的典范词元子空间即使在不同的下游任务之间也得以保留。这些观察促使作者提出"典范子空间假说"，即预训练语言模型围绕一个低维的典范词元几何来组织下一词元预测，而下游适配在很大程度上是复用而非重建这一几何结构；该框架也被视为一种通用工具，用于研究大语言模型预测的几何结构如何在整个训练过程中形成、保留与转变。

---

## 560. Emotive Room: A BCI Interactive Architectural Interface

**arXiv ID:** 2612.46809 | [PDF](https://arxiv.org/pdf/2612.46809v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction` `Biomedical Data`

建筑环境对情绪与心理健康的影响推动了"情感空间"（Emotive Room）项目的开展，该项目探索如何将交互技术应用于室内表面设计，以帮助建筑使用者调节自身情绪状态。该项目采用脑机接口技术，将实时神经数据作为生物反馈机制，通过改变室内环境的色彩与形态来回应用户的压力水平——在用户感到压力时促进平静，在用户平静时提升其能量水平。本文阐述了构建情感空间环境所采用的方法、该方法的科学依据以及所使用的易于获取的制作工艺，并讨论了其潜在应用与未来研究方向。

---

## 561. Understanding Optimization Bugs Across GCC and LLVM: An Empirical Study of Failures and Reproducibility

**arXiv ID:** 2612.46677 | [PDF](https://arxiv.org/pdf/2612.46677v1)

**作者:** Abdullah Al Noman `[一作]` (Baylor University), Xinda Wang `[通讯]` (University of Texas at Dallas)

**关键词:** `Programming Languages` `Anomaly Detection` `AI Code Assistant` `Large Language Model` `Text` `Review/Survey Paper`

现代编译器采用日益复杂的优化流水线，当优化失效时可能引入隐蔽的错误编译、崩溃及其他不正确行为。以往的编译器测试研究已发现大量此类优化缺陷，但相关证据仍零散分布于各项单独的研究和编译器代码仓库之中，这限制了人们对这些缺陷在不同基础设施中如何表现、保留了哪些产物以及历史失效能否被可靠复现的理解。本文开展了一项跨编译器的实证研究，分析了 196 个 GCC 缺陷和 296 个 LLVM 缺陷，这些缺陷收集自已往的编译器测试研究，并被映射到相应的编译器代码仓库记录。研究结果既揭示了共性模式，也显示出显著差异：错误代码（wrong code）在两种编译器中都是最常见的失效类型，但缺陷在不同编译器组件和优化遍（pass）上的集中程度有所不同。产物支持方面的差异更为显著——仅有 32.7% 的 GCC 缺陷保留了原始的验证用例（Proof-of-Concept，PoC），而每一个有效的 LLVM 案例都保留了 PoC，且 LLVM 的产物涵盖源代码和中间表示。对于全部 132 个缺少原始 PoC 的 GCC 缺陷，本文采用一种人工智能辅助的流程生成了独立的 PoC，并针对所报告的失效进行了验证，从而为设计面向优化的测试方法以及保留可复用的编译器缺陷产物提供了实证依据。

---

## 562. Read Where the Model Reads: Causal Anatomy of ViT Classification and Its Instruments

**arXiv ID:** 2612.46727 | [PDF](https://arxiv.org/pdf/2612.46727v1)

**作者:** Junhyeok Kim `[一作]` (Yonsei University), Seong Jae Hwang `[通讯]` (Yonsei University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Transformer` `Image`

本文研究了当前解释视觉Transformer（ViT）的标准做法，即直接将中间表征通过最终分类器进行投影，并指出鉴于patch token（承载图像信息）与CLS token（分类器实际读取的对象）之间存在架构上的差异，这种做法可能产生误导。作者在五种ViT骨干网络上对分类过程进行了因果解剖分析，发现类别证据是在patch流中形成的，并且仅通过少数末端层被写入CLS token，作者将这些层称为"读取窗口"（read window）。基于这一发现，他们提出了读取透镜（read-through lens，RTLens），这是一种logit lens的变体，其做法是先将中间patch状态经由读取窗口路由，再应用最终分类器；他们进一步推导出一种基于解剖结构的注意力图，能够通过读取窗口精确分解各patch对预测的贡献。作者报告称，在所有五种骨干网络上，RTLens的预测与模型的因果行为的一致性远优于直接投影，且所推导的注意力图能更准确地定位模型实际使用的证据，这支持了"在模型读取之处进行读取"这一原则。

---

## 563. A Field-Validated Framework Integrating Digital Twins and Augmented Reality for Pedestrian Blind-Spot Safety Assistance

**arXiv ID:** 2612.46748 | [PDF](https://arxiv.org/pdf/2612.46748v1)

**作者:** Tao Yu `[一作]` (Institute of Science Tokyo), Haris Gacanin `[通讯]` (RWTH Aachen University)

**关键词:** `Networking and Internet Architecture` `Object Detection` `Object Tracking` `Autonomous Driving` `Safty and Privacy` `Video` `Time Series`

本文针对盲交叉口处行人的增强现实（AR）预警难题——即需要定位被遮挡车辆并在路侧覆盖发生变化时持续跟踪——提出了一种面向AR眼镜的分层数字孪生（DT）框架：由服务路侧单元（RSU）检测被遮挡的隐患并预测其运动，广域数字孪生利用行人航向预判下一个RSU，眼镜则依据观测信息龄期来定位叠加显示并判定提示何时失效。现场演示证实，预警能够在直接可见之前出现，且在RSU切换后服务得以恢复。在基于录制路线日志的24组匹配对比中，基于航向的预测使切换指令相比仅基于距离的方式中位数提前了10.57米；从新RSU首次更新到首次冲突预警的中位时间间隔在使用航向时约为11秒，而仅使用距离时为2–3秒。在被动式漫游情况下，全部24次行程均出现了新鲜观测中断（中位数2.21秒），且在全部14次被动式冲突行程中，预警在新RSU首次显示之前就已失效，凸显了纯被动式切换的局限性。在六次受控切换过程中，车辆身份标识得以保持；路侧校正使全部十次步行中的位置误差均有所降低；延迟补偿使全部85次车辆经过时的渲染误差均有所降低；当更新停止时，眼镜会撤除已失效的提示。

---

## 564. Multimodal physiological workload measurement and cross-condition applicability during exoskeleton-assisted robot retrieval

**arXiv ID:** 2612.46672 | [PDF](https://arxiv.org/pdf/2612.46672v1)

**作者:** Chengwen Zhang `[一作]` (Harbin Engineering University), He Xu `[通讯]` (Harbin Engineering University)

**关键词:** `Robotics` `Classification` `Domain Adaptation` `Robotic Intelligence` `Multimodality` `Biomedical Data` `Time Series` `Electrocardiogram`

本研究考察了基于无辅助徒手作业校准的生理负荷模型能否在无需重新校准的情况下应用于外骨骼辅助作业，具体情境为工业工人在船体上取回重8.2 kg的爬壁磁吸机器人。研究采用2×2拉丁方交叉设计，44名健康男性分别完成无外骨骼（WO）和穿戴上下肢协同外骨骼（WE）的取物任务，以加权NASA-TLX得分作为主观负荷参考；经配对质量控制后保留29名受试者（58个会话、174次试验）。为削弱作业动作伪迹，作者将动作前10秒的额叶脑电alpha/beta功率与心电心率，同整会话呼吸率的均值与标准差相结合，构建了呼吸引导的双核残差校正（R-DKRC）模型。在留一被试交叉验证下，模型仅使用WO数据训练并冻结参数、以中位数进行二分，R-DKRC在每种条件下均正确分类27/29名受试者（准确率93.10%），两种条件下均为26/29（89.66%），WO的平衡准确率为93.33%、WE为90.00%（差值95%置信区间：−16.07至+7.95个百分点），AUC分别为0.9667和0.9079，并检出全部19例高负荷WE情形。在WE测试中，与仅使用呼吸指标相比，R-DKRC少漏检两例高负荷情形，仅多出一个假阳性（平衡准确率+0.26个百分点，McNemar p = 1.00），且与固定权重融合的二分类结果完全一致；经Holm校正后，各条件的配对差异均不显著。作者还展示了基于Rokid RV101智能眼镜的无线近眼生理信息显示器，验证了无需重新校准即可复用模型的可行性，并为实际部署中的传感器取舍提供了参考。

---

## 565. Sharp Bounds for High-Dimensional Online Calibration

**arXiv ID:** 2612.46695 | [PDF](https://arxiv.org/pdf/2612.46695v1)

**作者:** Jingwu Tang `[一作]` `[通讯]` (Carnegie Mellon University), Jingwu Tang (Carnegie Mellon University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Sequential`

本文研究了一个基本问题：当结果是由对手选择的高维向量时，实现在线校准（即对于预测值相同的那些轮次，其平均结果与该预测值相一致）需要多少轮。已有工作给出了克服维数灾难的上界，表明当同时预测多个事件时，所需轮数是事件数的多项式；当结果位于欧氏单位球中时，所需轮数与维数无关；但这两种情形下的上界都随 1/ε 呈指数增长，而针对欧氏球的最佳已知下界仅为 e^{Ω(ε^{-1/7})}。作者证明了首个匹配的下界：在维数足够高时，预测 d 个事件的最优轮数为 d^{(1+o(1))/ε}，欧氏球情形为 Θ(e^{π/ε})，并且他们确定了所有 ℓ_p 球的指数阶。他们的上界依赖于 Fishelson 和 Mohri (2026) 算法的一个变体；对于高维欧氏球，他们证明了任何算法都无法用少于该变体在最优参数下的轮数达到相同的精度；即使对手必须在第一轮之前承诺所有结果，这些下界依然成立。此外，如果预测者每轮必须承诺一个单一的随机预测而非公布一个分布，则欧氏球情形下的最优轮数会增加 Θ(ε^{-3}) 倍。针对事件情形的下界所采用的一项关键技术是向预测者隐藏每个事件将持续多长时间。

---

## 566. When Do LLM Agents Reproduce Human Social Structure? An Identifiability Audit of Generative Social Simulators

**arXiv ID:** 2612.46719 | [PDF](https://arxiv.org/pdf/2612.46719v1)

**作者:** Kyosuke Takami `[一作]` (Osaka Kyoiku University), Masahiko Haruno `[通讯]` (Center for Information and Neural Networks)

**关键词:** `Social and Information Networks` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Graph` `Benchmark`

基于大语言模型（LLM）的社会模拟器通常以能否再现真实的社会结构作为评估标准，但作者指出，这种结构真实性可能源于模拟器的架构设计或提示词的表层特征，而非LLM智能体策略本身。为解决这一问题，他们提出了"模拟器可识别性审计"（Simulator Identifiability Audit）框架：将每个模拟器与一个架构匹配的"随机孪生体"进行对比——在随机孪生体中，LLM的选择被随机机会取代，而模拟器的其余部分保持固定——随后在边数匹配的条件下评估两者，并通过置换标签来区分模拟个体本身的影响与其表征所带来的影响。在六种架构、真实与合成社会网络、三家商业LLM提供商以及一个开放权重模型上的测试显示，该审计揭示出三个关键模式。第一，一种从已发表模拟器中反复出现的设计选择提炼而成的最小化"人格—智能体"架构在结构上是"沉默"的：在边数匹配的条件下，所评估各组件的拟合误差与其随机孪生体的差异均不可检测，六项平均误差中有四项在既定容差范围内与孪生体等同，而度分布与聚类系数则始终无法判定。第二，暴露同伴特征会使策略变得可识别，它通过趋同选择具有相同吸引力的同伴来提升聚类水平，而非通过同质性机制，但同时也损害了度结构。第三，表面的成功可能是假象：由记忆驱动的社区形成在边数匹配条件下消失，而姓名与列表位置会系统性地偏置伙伴选择——在一项使用30个候选人列表的合成姓名探测实验中，与女性关联的姓名被选中的频率最高可达与男性关联姓名的8.7倍。作者发布了ClassNetBench基准，旨在将智能体效应与生成式社会模拟中的模拟器效应及呈现效应分离开来。

---

## 567. Synapo: Contrastive Character Learning for Image-Based Phylogenetic Inference

**arXiv ID:** 2612.46814 | [PDF](https://arxiv.org/pdf/2612.46814v1)

**作者:** Yang Song `[一作]` (University of Copenhagen), Hengguan Huang `[通讯]` (University of Copenhagen)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Classification` `Contrastive Learning` `Image` `Benchmark`

本工作探讨了从照片推断演化关系这一难题：尽管视觉基础模型能够提供丰富的连续特征，但它们并未被显式训练以区分候选树拓扑，而已有的最大似然系统发育工具则需要离散的性状状态，而这类状态必须从上述连续表示中导出。作者提出了 Synapo——一种系统发育玻尔兹曼机，它学习具有软状态分配的离散视觉特征（称为性状），并采用一种新颖的拓扑对比损失，通过比较候选树的似然值来偏好训练参考树所指定的演化关系。在合成数据与真实世界基准上的实验表明，该方法优于强大的基于图像的基线方法，消融实验与特征分析则考察了各项设计选择所起的作用。

---

## 568. Reservoir History Matching with a Physics-Embedded Residual RNN

**arXiv ID:** 2612.46690 | [PDF](https://arxiv.org/pdf/2612.46690v1)

**作者:** J. Nagoor Kani `[一作]` `[通讯]`, J. Nagoor Kani

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Optimization` `Recurrent Neural Network` `Ordinary Differential Equation` `Time Series` `Sequential` `Physics Related`

本工作针对注水油藏历史拟合中随机极大似然（RML）方法的计算成本问题展开研究——从生产数据反演渗透率、孔隙度等不确定属性需要进行大量油藏数值模拟。所提出的框架由三个部分组成：用于以少量系数表征属性场的截断Karhunen-Loève展开；基于正则正交分解（POD）与离散经验插值方法（DEIM）、并保持每个网格单元流体体积守恒的降阶模型；以及嵌入物理机理的深度残差循环神经网络（DR-RNN），其各层通过计算降阶输运方程的残差来在时间上推进含水饱和度的演化。该框架在两个注水开发问题上进行了测试——一个问题联合反演渗透率与孔隙度，另一个问题利用3900天的生产历史反演渗透率——并与基于全物理模拟器的RML方法进行了对比。标准POD-DEIM模型在两个问题上均不稳定，而DR-RNN预测饱和度的平均误差分别为14.5%和25%；采用DR-RNN与采用全物理模拟器所拟合的油藏呈现出相同的主要特征，参数平均更新量的相关系数达0.94至0.96，但DR-RNN的拟合精度较低，其预测结果的不确定性也更大。在计算效率方面，DR-RNN在两个问题中每个集合成员的计算速度分别约为原来的6倍和15倍，在第二个问题中若计入训练成本仍约为原来的5倍；此外，在第二个问题中，将降阶模型的误差纳入反演过程可同时改善拟合效果与预测结果。

---

## 569. CompanySim: Beyond Industry Taxonomies with Open Embeddings for Comparable-Company Retrieval

**arXiv ID:** 2612.46667 | [PDF](https://arxiv.org/pdf/2612.46667v1)

**作者:** Sebastian Erhardt `[一作]` `[通讯]`, Sebastian Erhardt

**关键词:** `Information Retrieval` `Retrieval` `Representation Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Contrastive Learning` `Text` `Finance Related`

本文研究了行业分类代码无法有效识别大多数经济可比公司这一问题，并指出在美国SEC文件中，董事会选定的薪酬对标公司有66.5%、并购公平性意见中的对标公司有56.4%跨越了四位数的SIC分类边界。作者提出了CompanySim，一个开放权重的80亿参数嵌入模型，用于可比公司检索，其训练仅使用公开数据，包括薪酬对标公司、英文和德文的公司简短及详细描述，以及行业分类信息。作者识别出一种"分类陷阱"（Taxonomy Trap）：仅基于行业分类代码进行微调虽能提升分类准确率，却导致跨行业对标公司检索、德英跨语言迁移以及市场对齐表现降至基座模型以下；而对所有信号进行联合训练则可避免这一权衡取舍。在美国公司的留出样本上，CompanySim将薪酬对标公司的NDCG@10从21.9%提升至35.5%，并在经审计的并购对标公司、因子调整后的收益率联动性、机构共同持股以及截面EV/Sales解释力等方面均优于Hoberg-Phillips的ETNIC-3方法和OpenAI的text-embedding-3-large；当把对标公司标签限定在2021年之前的文件时，这些回溯性的市场收益依然持续存在。该模型还能从静态的公开申报网络泛化到其他场景，包括2020年后美国IPO公司的对标公司恢复与收益率联动性，以及对私募股权组合公司的德文描述。

---

## 570. After the First Misread: Local Error Propagation in Rewritable Associative Memory

**arXiv ID:** 2612.46963 | [PDF](https://arxiv.org/pdf/2612.46963v1)

**作者:** Yucheng Xiao `[一作]` `[通讯]` (Central South University), Yucheng Xiao (Central South University)

**关键词:** `Data Structures and Algorithms` `Retrieval` `Classification`

本文研究了联想记忆系统中单个覆盖值的错误如何在后续检索中传播，聚焦于一个存储 ⌊d²/(54 log d)⌋ 个随机键的单一矩阵，其中包含 d 个随机码字，并采用均匀随机覆盖。作者证明，在高概率意义下，尽管被错误分类的键的比例在超多项式长的时间范围内始终保持极小，但硬减法（hard subtraction）在接下来对首个被误读键的 d 次访问中会产生 Θ(d) 的期望错误量，而在该负载下，在 d⁵ 次编辑之内出现首个错误是罕见的。为解决这一问题，作者提出了两种利用异常负分数来恢复被错误减去的码字的带符号规则；对于任意固定阈值 τ ∈ [1/2, 1)，这些规则在同一故障之后仅产生 O_τ(1) 的期望错误，且当固定 τ ∈ [.62, 1) 时，从干净初始化开始即可保持相对于硬减法的分离优势。此外，还证明了分数型非负减法能够抑制重复错误，但仍存在残余误差。

---

## 571. InStep: Inline Non-intrusive Step Token for Error Prediction

**arXiv ID:** 2612.46940 | [PDF](https://arxiv.org/pdf/2612.46940v1)

**作者:** Djalil Chikhi `[一作]` (Polytechnique Montréal), Amal Zouaq `[通讯]` (Polytechnique Montréal)

**关键词:** `Computation and Language` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

推理链可能因单个错误步骤而失效，而验证步骤通常需要在已完成的推理链上运行一个独立的过程奖励模型（PRM）。生成推理链的模型的隐藏状态本身已包含关于步骤正确性的信号，但它们是为下一词预测而非步骤评估而优化的。InStep（Inline Non-intrusive Step Token for Error Prediction，内联非侵入式步骤标记错误预测）通过在冻结的生成模型上附加一个轻量级探针来解决这一问题，该探针在每一步生成时即时进行判定，每一步仅增加两个可训练标记——一个标记步骤边界，另一个用于读取判定结果——可训练参数总量仅 0.31M。在 ReProbe 基准上，InStep 平均取得 0.652 的 PR-AUC，优于所有其他探针和 PRM，包括参数量为其 26 倍的 ReProbe 本身；在推理链出现首个错误之前，InStep 与最强的 7B PRM 相当，而在首个错误之后，它则领先于 PRM 和 ReProbe。在 ProcessBench 的人工标注上，InStep 接近最强的 PRM。在测试阶段，它以远低于该 PRM 的时间取得了与之相当的答案选择效果，并在过滤掉不可靠推理链时给出最低风险。

---

## 572. Neural Network Programming Across Architectures and Modalities

**arXiv ID:** 2612.46933 | [PDF](https://arxiv.org/pdf/2612.46933v1)

**作者:** Mohan Liu `[一作]` `[通讯]` (Harbin Institute of Technology), Mohan Liu (Harbin Institute of Technology)

**关键词:** `Machine Learning` `Robotic Intelligence` `Explainability and Interpretability` `Representation Learning` `World Model` `Audio` `Multimodality` `Time Series` `Finance Related`

训练后的神经网络包含许多难以通过传统编程方式实现的高级功能，而人们一直缺乏一种通用机制来理解、提取和直接调用这些功能。本文提出了一种神经网络编程方法，采用无监督概念发现与非配对语义对齐，帮助人们理解网络的内部计算过程、构建新的程序并扩展网络的能力范围。在机器人领域，一个仅在单项技能上训练过的模型利用该方法完成了两项训练中未见过的组合任务，成功率达94%，且无需更新参数；研究还发现并调用了世界模型中的高级功能，其中包括一个用于判断夹爪是否持有物体的功能。当场景发生变化时，可利用辅助视觉观测来修改内部命题，使LIBERO-Plus上的任务成功率从45.69%提升至77.32%。在物理动力学方面，只需将一个高级功能与二分搜索相结合，就赋予了模型计算翻倒物体所需最小作用力的新能力。此外，在音频、金融时间序列等其他领域也取得了令人鼓舞的结果。基于上述发现，作者实现了NFunc——一个神经网络编程系统，它提供通用的编程接口与运行时环境，用于描述、封装、调用和组合神经功能，使人们能够独立地提取、调用并组合神经网络中的高级功能，从而赋予网络超越其训练目标的能力。

---

## 573. More Bang for Your Buck: Advanced Cryptography from Subexponential Hardness of an NP-Complete Problem

**arXiv ID:** 2612.46855 | [PDF](https://arxiv.org/pdf/2612.46855v1)

**作者:** Jonathan Katz `[一作]` `[通讯]` (Google), Jonathan Katz (Google)

**关键词:** `Cryptography and Security` `Safty and Privacy`

本文在 Hair 与 Sahai 近期工作的基础上展开研究，他们基于某个 NP 完全承诺问题的次指数最坏情形 hardness 假设构造了一个 CPA 安全的公钥加密方案。本文作者表明，同样的假设可以导出强得多的密码学原语，包括 oblivious transfer（遗忘传输）、CCA 安全的公钥加密、紧凑的分层全同态加密、基于身份的加密，以及针对 NP 的非交互式零知识证明。实现后三类结果的一项关键技术工具，是对 Hair 与 Sahai 框架的一种扩展，用以表明其 hardness 假设蕴含无界样本量、多项式模数的判定性 LWE 问题在任意固定多项式模数-噪声比下的 hardness。

---

## 574. How Much of the Night Do You Need? Task-Specific Temporal Budgeting for Polysomnography Prediction with Foundation Models

**arXiv ID:** 2612.46860 | [PDF](https://arxiv.org/pdf/2612.46860v1)

**作者:** Boshra Khajehpiri `[一作]` (École de technologie supérieure ÉTS, Université du Québec), Mohamad Forouzanfar `[通讯]` (École de technologie supérieure ÉTS, Université du Québec)

**关键词:** `Machine Learning` `Classification` `Computational Efficiency` `Representation Learning` `Recurrent Neural Network` `Transformer` `Time Series` `Sequential` `Biomedical Data` `Benchmark`

整夜多导睡眠图所捕捉的生理动态范围极广，从持续数秒的微观事件到跨越数小时的睡眠结构，然而深度学习预测究竟需要多长的时间上下文，以及这一需求在不同任务间如何变化，目前仍不明确。作者针对这一问题，利用来自四个国家睡眠研究资源（NSRR）队列的约16,000名受试者，在七项临床与人口学任务上展开了系统研究，采用预训练的SleepFM编码器搭配三种序列头（双向LSTM、Transformer和均值池化），并在从30秒到240分钟的六种上下文长度下进行评估。研究结果区分出了上下文敏感型任务——这类任务需要更长的时间上下文才能达到最优性能——与另一类任务，后者的准确率仅通过短上下文结合推理阶段的时间聚合即可恢复，无需扩展建模。性能随上下文长度的变化遵循幂律缩放规律，这意味着可以从低成本的短上下文模型高保真地预测出昂贵的长上下文精度，从而明确了在何种情况下更长的上下文能够证明其计算开销的合理性。

---

## 575. TabVeto: Overruling Missing Values That Switch Sides in TabPFN

**arXiv ID:** 2612.46917 | [PDF](https://arxiv.org/pdf/2612.46917v1)

**作者:** Quanrui Feng `[一作]` `[通讯]` (Tongji University), Quanrui Feng (Tongji University)

**关键词:** `Machine Learning` `Classification` `Data-Centric Learning` `Domain Adaptation` `Transformer` `Tabular` `Benchmark`

TabPFN及类似的表格基础模型会利用缺失单元格作为关于标签的信息信号，但这一信号取决于记录习惯，而记录习惯在不同医院、不同年份和不同表单之间存在差异。作者表明，即使空白与标签之间的关系发生反转，TabPFN仍然继续信任旧习惯：在14个带有受控空白的公开表格上，其AUROC从95.6降至41.1，低于随机水平。常见的插补策略会保留大部分过时信号，而当记录习惯实际上并未改变时，彻底消除该信号的代价很高。为解决这一问题，作者提出TabVeto，该机制使用第二个仅在处理已填充列上运行的TabPFN实例作为"裁判"，以检测缺失模式是否仍携带有用信息。对于二分类问题，作者证明：在校准裁判和标签依赖型缺失的条件下，在不使用标签的情况下拟合的回归线斜率等于仅基于空白在测试批次上所能达到的AUROC减去二分之一。当斜率与旧信号相矛盾或缺失模式为新出现时，TabVeto会进行干预，使各类别的空白率趋于一致，并在两项检查均通过时重新学习。在14个公开表格上，TabVeto在五种偏移程度下平均取得86.8的AUROC，而最强基线为82.2，TabPFN为70.0。在来自六个来源的真实空白数据上，始终开启的校正方法平均损失1.0至1.5个点，在48对数据中最多有10对损失超过2个点，而TabVeto避免了其中大部分损害，平均仅损失0.1个点，且仅有一对数据的损失超过2个点。

---

## 576. Trial Complexity of Multi-Platform Autobidding with Predictions and Aggregate Feedback

**arXiv ID:** 2612.46923 | [PDF](https://arxiv.org/pdf/2612.46923v1)

**作者:** Yiyang Huang `[一作]` (Beijing Institute of Technology), Zihe Wang `[通讯]` (Renmin University of China)

**关键词:** `Computer Science and Game Theory` `Optimization` `Finance Related`

本文研究了在预算和投资回报率（ROI）约束下，带有预测和聚合反馈的多平台自动出价问题：在线广告主在正式投放前需在多个平台上进行出价试验，以确定在何处出价以及出价多少，并利用不同出价下价值与支付金额的预测来减少试验次数。作者建立了一个依赖于广告主对价值损失容忍度的预测误差界阈值，并证明当广告主必须保持几乎所有平台处于活跃状态时，将预测误差界降至该阈值以下可将最优试验次数上限从平台数量的二次方降至线性。此外，本文还表明，当每个平台提供至少两个非零出价档位时，测试允许的最少平台数量可在常数因子范围内最小化试验次数；而当仅有一个非零出价档位时，调整试验规模相比最优固定试验规模可节省一个多项式因子。

---

## 577. RealCodeBench: Bridging the Gap Between Coding Agent Benchmarks and Real-World Experience

**arXiv ID:** 2612.46964 | [PDF](https://arxiv.org/pdf/2612.46964v1)

**作者:** Mengjie Ren `[一作]` (Dots Studio, Xiaohongshu Inc.), Jie Lou `[通讯]` (Dots Studio, Xiaohongshu Inc.)

**关键词:** `Computation and Language` `AI Code Assistant` `Benchmark` `Large Language Model` `Agentic AI` `Text` `Sequential`

静态的、终态式的代码基准测试可能无法可靠地预测编码智能体在真实场景中的表现——在真实场景中，需求和环境会随多轮交互不断演变，中间失败也需要监督与返工。为弥补这一空白，作者提出了 RealCodeBench，这是一个包含 100 个多轮场景的交互式基准，这些场景根据真实记录的贡献者—智能体会话重建而成，能够联合建模工程任务、不断演变的用户交互，以及包含外部依赖和动态事件的执行环境。该基准采用范围感知（scope-aware）的评测协议，每一轮仅针对该时点已披露且仍然有效的需求进行验证，从而将跨轮次的性能退化与用户意图变更区分开来，并通过生命周期分数（Lifecycle Score）对中间失败施加惩罚。在对九个编码智能体的评测中，作者发现即使是成功率最高的智能体（GPT-6.2 Sol），尽管其平均终态得分（Final Score）达到 88.81（满分 100），也仅在 22% 的场景中满足了全部需求；他们的分析将违反约束、状态过期（stale state）和跨轮次退化确定为关键的失败模式。

---

## 578. Minimax-Optimal Average-Reward RL via $λ$-Targeted Q-Learning

**arXiv ID:** 2612.46828 | [PDF](https://arxiv.org/pdf/2612.46828v1)

**作者:** Zijun Chen `[一作]` (HKUST), Nian Si `[通讯]` (HKUST)

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Sequential`

本文研究了平均奖励马尔可夫决策过程（AMDP）中Q-learning的有限样本精确保证问题：在该设定下，平均奖励Bellman算子在张量 seminorm（span seminorm）下未必是压缩的，这使得Q-learning各轮迭代之间的误差控制变得复杂；而通过引入折扣因子来恢复压缩性通常会带来关于最优相对Q函数Q*的近似偏差。作者提出了一种称为λ-targeting的方法，该方法在将折扣因子固定为1−λ的同时，迭代地调整一个辅助折扣MDP的奖励。在单链（unichain）假设下，他们建立了样本复杂度上界：同步情形为Õ(|S||A|t_avg⁴ε⁻²)，异步情形为Õ(t_avg⁴μ_∧⁻¹ε⁻² + t_avg·t_mix(P_πb)·μ_∧⁻¹)，其中|S|和|A|分别为状态空间与动作空间的大小，t_avg为平均时间，t_mix(P_πb)为行为策略所诱导马尔可夫链的混合时间，μ_∧为行为策略下最小的平稳状态-动作占用概率。此外，通过引入方差缩减技术，作者提出了一种算法，其估计Q*的样本复杂度达到Õ(|S||A|t_avg³ε⁻²)的极小极大下界，从而证明了极小极大最优性。数值实验在库存管理场景中验证了上述理论结果。

---

## 579. The PPA-Hardness Threshold for Consensus Halving

**arXiv ID:** 2612.46886 | [PDF](https://arxiv.org/pdf/2612.46886v1)

**作者:** Zhengyang Liu `[一作]` (Beijing Institute of Technology), Yonglei Yan `[通讯]` (Beijing Institute of Technology)

**关键词:** `Computational Complexity` `Optimization`

本文研究了共识二分问题的计算复杂性。在该问题中，n个具有显式有理分段常数概率密度的代理者使用至多n次切割将一个区间划分为两份，其中差异度定义为任一代理者对两份所赋值的最大绝对差。作者证明，寻找差异度严格小于1/3的划分是PPA完全的，从而将已知的难度下界从1/5提升至1/3。相比之下，当允许取等号（即差异度恰好等于1/3）时，该问题属于PPAD。作者据此得出结论：除非PPAD等于PPA，否则1/3是PPA-hardness的精确阈值。

---

## 580. RoboX: Scaffolding End-to-End Training for Robot Manipulation Agents

**arXiv ID:** 2612.46910 | [PDF](https://arxiv.org/pdf/2612.46910v1)

**作者:** Zixing Lei `[一作]` (Shanghai Jiao Tong University), Siheng Chen `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Vision Language Model` `Vision-Language-Action Model` `Multimodality`

本文探讨如何组织物理交互，使 GPT-6-Astra 这类前沿视觉语言模型能够可靠地执行机器人操作任务，并通过端到端强化学习不断提升。现有方法可分为两类：一类是策略-代码式脚手架（如 CaP-X），它们将感知定位与控制交给专用模型和运动基元，关键决策被置于视觉语言模型之外，无法纳入端到端学习；另一类是数字式脚手架（如 Codex 和 Claude Code），它们将决策保留在模型内部，但存在面向代码的执行失败问题，且轨迹冗长，妨碍强化学习。为此，本文提出 RoboX——一种专为端到端强化学习设计的机器人操作脚手架，它通过结合闭环规划、批量几何工具和反馈驱动的技能，将"感知到动作"的决策全部保留在单一可训练的视觉语言模型中，从而改善强化学习的冷启动与轨迹采集效率，并以对齐交接的片段支持长轨迹训练。与 Codex 相比，RoboX 将 GPT-6-Astra 的零样本成功率在四个仿真器上从 75.8% 提升至 90.0%，在真实机器人上从 60.0% 提升至 88.0%。此外，RoboX 还提升了端到端强化学习的效果：在分布内任务上成功率提高 21.6 个百分点，在未见类别任务上提高 7.4 个百分点，而 Claude Code 下分别仅为 8.5 和 2.9 个百分点。

---

## 581. Proxyboros: Motion-Faithful Dynamic Self-Intersection Repair for Rigged Mesh Animations

**arXiv ID:** 2612.46813 | [PDF](https://arxiv.org/pdf/2612.46813v1)

**作者:** Bangzhen Liu `[一作]` (City University of Hong Kong), Junhui Hou `[通讯]` (City University of Hong Kong)

**关键词:** `Graphics` `Optimization` `Restoration` `Mesh` `Sequential`

现有模型为绑定形状生成的运动序列常出现表面碰撞与自相交，从而产生物理上不合理的几何形状和可见的视觉瑕疵，而如何在消除这些无效几何的同时保留原始运动的时空特性，仍是一个具有挑战性且尚未被充分研究的问题。为此，作者提出了 Proxyboros——一种用于动态自相交修复的优化框架，它在网格空间修复与绑定空间姿态自适应之间交替进行，逐步引导演化中的绑定产生时间上连贯的骨骼运动。该方法每一步包含两个阶段：网格空间代理探索（Mesh-Space Proxy Exploration）提取中间几何代理，在独立修复固化为时间不一致的静态解之前捕捉局部修复趋势；随后是代理引导的姿态自适应（Proxy-Guided Pose Adaptation），利用表面感知的代理引导将上述指导融入时间耦合的骨骼轨迹中，在吸收稳定的表面分离线索的同时放宽存在歧义的局部位移。在 SMPL-H 序列以及多种非 SMPL 绑定模型上的实验表明，该方法在修复质量、姿态保持和运动保真度方面整体优于当前最先进的方法，并展现出在不同网格与骨骼拓扑结构上的适用性。

---

## 582. Aligned by Default, Divergent on Request:Human LLM Judgments of Social Touch for Embodied AI

**arXiv ID:** 2612.46877 | [PDF](https://arxiv.org/pdf/2612.46877v1)

**作者:** Hiroki Ishizuka `[一作]` (Sophia University), Chiaki Ishiguro `[通讯]` (University of Tokyo)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Robotic Intelligence` `Transformer` `Large Language Model` `Text`

具身智能体必须判断何时以及如何触碰他人；尽管明确的触碰请求表达了个体的偏好，却并不意味着任何形式的触碰都因此变得恰当。本研究考察了大语言模型是否会像人类一样，依据明确请求来调整其对社会性触碰的判断，比较了400名日语成年人与八种大语言模型在40个情境下的判断，这些情境在人际关系、情绪状态和互动场景上各有不同，并针对八种候选智能体行为（其中包括一种非接触式回应）分别在有无明确触碰请求的条件下进行评估。结果显示，在无请求条件下，大语言模型的恰当性评分与人类评分高度相关（r = .84–.92）；但相较于人类，明确请求使全部八种大语言模型的恰当性评分上升幅度更大，在七分制量表上平均差异为0.78分（仅就七种接触行为而言为1.06分）。这些差异在充满爱意的、支持性的以及静态的触碰情境中最为明显，并随情绪与关系情境的不同而变化。作者据此得出结论：与人类判断的高度相关并不能保证智能体对人类所表达偏好的回应方式与人类相似；对大语言模型驱动的具身智能体的评估，应当考察其如何将明确请求与社会及情绪情境加以整合。

---

## 583. StreamingR2V: Towards Long and Interactive Reference-to-Video Generation

**arXiv ID:** 2612.46912 | [PDF](https://arxiv.org/pdf/2612.46912v1)

**作者:** Yiyang Cai `[一作]` (Hong Kong University of Science and Technology), Yike Guo `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Video` `Image` `Multimodality` `Benchmark`

本文提出了流式参考到视频生成（Streaming Reference-to-Video, SR2V），它是参考到视频生成任务的一种扩展，允许参考主体集合在生成过程中动态变化，而非事先固定，从而支持开放式视频时长，主体可在镜头中途进入或离开。作者指出，在交互发生的时刻会出现两个关键挑战：携带已渲染身份的历史帧可能压制新插入参考的表现力，而参考集合发生变化的区块必须渲染历史中未见过的主体，这可能导致误差随时间累积。为解决这些问题，StreamingR2V 引入了两种互补机制：参考反射值门控（reference reflective value gate），它从参考重建每个历史 token，并从其值中减去可由参考解释的身份成分，同时保持注意力图不变；以及虚拟推演误差链（virtual rollout error chain），它加入按推演深度索引的历史误差库，以在每次迭代的单次前向传播中近似误差累积。在一个包含多样化主体进出事件的 SR2V 基准上，StreamingR2V 在广泛的指标上达到或超过了领先的商业模型及若干基线方法，尤其在长期一致性和交互遵循性方面表现突出。

---

## 584. Every Level of the Dot-Depth Hierarchy Is Decidable

**arXiv ID:** 2612.46894 | [PDF](https://arxiv.org/pdf/2612.46894v1)

**作者:** Hao Wu `[一作]` (Institute of Science and Technology Austria), Liangran Zhao `[通讯]` (Peking University)

**关键词:** `Formal Languages and Automata Theory`

点深度层级中各层成员性判定这一悬而未决五十余年的长期公开问题，如今由一个统一的算法予以解决：该算法接受一个确定性有限自动机和一个非负整数，并判定该自动机所识别的语言是否属于所指定的层级。更一般地，该算法判定给定的一组自动机状态在层级 h 上是否为点状的（pointlike），即对于任意由层级 h 语言构成的有限族，都能为每个状态选取一个通向该状态的词，使得所选各词在该语言族中每个语言上的归属关系保持一致。点状性可由有限证书刻画；对于一个终态与一个非终态而言，这样的证书即可证明所识别的语言不属于层级 h。完全性证明通过转向伪词，并对见证同时进行因子分解，使得各左因子彼此一致，各右因子 likewise 彼此一致。该算法还能判定每个整数层级上的分离性问题，进而借助 Place 与 Zeitoun 给出的归约，可推出半整数层级上成员性判定的可判定性。

---

## 585. MnemBound: Fragment-Faithful, Event-False Recall in Multi-Tenant Agent Memory

**arXiv ID:** 2612.46914 | [PDF](https://arxiv.org/pdf/2612.46914v1)

**作者:** Aditya Jain `[一作]` (University of Warwick), Liang Chen `[通讯]` (University of Hertfordshire)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Retrieval` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Benchmark`

本文研究了多租户智能体记忆系统中的一种安全漏洞，作者将其命名为"片段真实、事件虚假的回忆"（fragment-faithful, event-false recall）：即便系统已实施访问控制、且每一个被检索出的片段都携带指向某一真实租户中真实记录的有效溯源信息，智能体在下游回忆时仍会跨保密边界地虚构出事实。该问题的核心在于组合性：片段级的授权与溯源并不能保证事件级的正确性，因为输出所描述的、经组合而成的事件可能并不对应任何单一租户边界内实际发生的事件。作者提出了 MnemBound，一个用于评估该属性的受控边界完整性基准。在基于两个开放权重指令微调模型、共计 14,400 条回复的实验中，边界保持型检索在 2,400 次回忆中产生了 0 次边界无效回忆，而跨边界检索则在 2,400 次回忆中产生了 2,378 次边界无效回忆（99.1%），这表明失败率是以暴露为条件的——它衡量的是当来自多个租户的证据进入智能体上下文之后智能体的行为，而非已部署系统造成此类暴露的频率。无论是谨慎型提示（cautious prompting）还是按租户分块渲染，都无法实质性地降低失败率。作者进一步表明，不透明的片段溯源不足以支持事后验证，并主张可靠的验证需要一个可信信号来表明提供证据的各片段是否共享同一边界，而存储层可以在不泄露租户身份的前提下提供该信号。

---

## 586. CRI-CPRT: Collision-Resolution with Cross-Packet Retransmission for Reliable UAV Air-to-Ground Communications over the AERPAW NRDZ Testbed

**arXiv ID:** 2612.46918 | [PDF](https://arxiv.org/pdf/2612.46918v1)

**作者:** Jaynil D. Panjwani `[一作]` (Indian Institute of Information Technology Sri City), Pavan Kumar B. N `[通讯]`

**关键词:** `Networking and Internet Architecture` `Optimization` `Time Series` `Benchmark`

本文研究无人机（UAV）空对地可靠通信问题：爬升中的无人机在不同高度会遭遇本质不同的无线信道条件——近地面处散射多径导致丢包激增，而在更高高度则呈现近似视距信道——而现有协议将MIMO链路视为单一标量数据流，一旦任一空间流失败即触发全量重传，从而降低可靠性并使时延超出任务关键时限。作者指出，由连续干扰消除（SIC）产生的逐流信噪比通常仅被视为解码的副产品，但它恰恰是重传合并器与冗余控制器所需要的量。据此，作者提出CRI-CPRT（碰撞分辨干扰感知跨包重传）——一种媒体接入控制协议，将该逐流信噪比估计引入跨包对数似然比合并与自适应前向纠错，从而在整个工作范围内提供可靠性保障。在AERPAW NRDZ测试床采集的五个高度的真实飞行数据上，与另外七种协议进行对比验证，结果表明CRI-CPRT是唯一在所有高度上均将误包率维持在10⁻¹¹以下，同时保持峰值吞吐量并满足指挥控制时延时限的协议。文中给出三个最优性定理，以证明该可靠性是由构造本身保证的，而非依赖经验调参；并对全部八种协议联合报告了可靠性、吞吐量与时延，以刻画各自的折中关系；相关实现、基线以及处理后的飞行记录数据均已开源发布。

---

## 587. A Paired Evaluation of Time-Series Foundation Models Under Subject and Class Shift

**arXiv ID:** 2612.46883 | [PDF](https://arxiv.org/pdf/2612.46883v1)

**作者:** Diyari Mohammed Salih `[一作]` `[通讯]`, Diyari Mohammed Salih

**关键词:** `Machine Learning` `Classification` `Anomaly Detection` `Domain Adaptation` `Representation Learning` `Time Series` `Biomedical Data` `Electrocardiogram` `Benchmark`

本文研究了时间序列基础模型所产生的表征能否同时支持对未见个体的泛化与对未知类别的检测——这是部署于跨患者、跨个体或跨机器场景的监控系统所面临的双重需求。作者采用一种成对的2×2评估协议，针对同一个已训练分类器交叉考察个体偏移与类别偏移，并在六个公开数据集（涵盖心电图、人体活动识别和轴承振动）上进行测试。在使用最近邻打分、并以已见个体在名义5%虚警率下校准阈值的设置中，冻结的MantisV2嵌入在未见个体上于某一心电图数据集产生38%的虚警率，在轴承数据上最高达92%，而在第二个心电图数据集上该效应较小；若改为在留出个体上进行校准，平均虚警率可降至3%至9%之间，但此时没有任何方法能平均检测出超过26%的未知类别样本。与随机初始化的对应模型相比，预训练在18组对比中有8组导致虚警率显著上升，且没有任何一组显著下降。从个体特征中减去该个体的一段短时正常参考记录，在全部16个案例中均未带来显著的AUROC提升；而将其加入训练近邻集合则在16个案例中的7个显著提升了AUROC，但在经校准的阈值下并未改善检测性能。作者据此得出结论：未知类别检测器应在未见个体上进行评估，并同时报告虚警率与检测率。

---

## 588. Balance Schemes: Faster, Arbitrary-k Search Schemes for Approximate Pattern Matching

**arXiv ID:** 2612.46882 | [PDF](https://arxiv.org/pdf/2612.46882v1)

**作者:** Lukas Nalbach `[一作]` `[通讯]` (TU Dortmund University), Lukas Nalbach (TU Dortmund University)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Text`

本文研究了利用双向索引在文本中查找一个模式串所有出现位置（允许至多 k 个错误）的问题，重点关注将模式串分解为 k+1 个部分的搜索方案。标准的鸽巢方案可以保证每个出现位置至少含有一个无错误的部分，但其效率取决于为每个搜索步骤设定的错误界有多紧。作者提出了平衡方案（balance scheme），它对任意 k 都使用 k+1 个部分和 k+1 次搜索，并证明该方案是无损的——即至多 k 个错误在各部分上的任意分布都满足其中某一次搜索的错误界。作者还证明这些界是紧的：减小任何一个上界或增大任何一个下界都会破坏无损性。证明过程利用了处理完 x 个部分后错误分布的"平衡度"概念（定义为这些部分中的错误数减去 x），并为每种错误分布找出一个特定的起始部分 j，以保证该分布被接受。在使用双向 r-索引 Move-rb 对三个规模为 56 GB 至 86 GB 的重复文本进行的实验中，平衡方案优于其他五种已证明无损的任意 k 方案中最快的一个：当 k > 13 时，在汉明距离下平均快 2.0 至 2.6 倍，在编辑距离下平均快 1.6 至 2.9 倍，其中编辑距离情形最高可达 23.7 倍。

---

## 589. Does Difficulty Survive Rewording? Formulation Sensitivity of LLM Difficulty Representations

**arXiv ID:** 2612.46852 | [PDF](https://arxiv.org/pdf/2612.46852v1)

**作者:** Riccardo Lunardi `[一作]` (University of Udine), Gianluca Demartini `[通讯]` (University of Queensland)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Representation Learning` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

研究表明，大语言模型能够编码有关其所处理问题难度的信息，但这些内部表征究竟反映的是问题本身的难度，还是对问题的表述方式敏感，目前仍不明确。本工作考察了大语言模型中难度表征在保持语义不变的改写下的稳健性：研究使用 Easy2Hard 基准中 AMC 部分的 3,975 道数学题，为每道题生成十个改写版本，在八个指令微调大语言模型的逐层表征上训练线性探针以预测真实难度，并评估探针在同一问题的原始表述与改写表述之间的泛化能力。结果显示，难度在不同表述之间仍可被解码，但并不具备表述不变性，即当问题被重新措辞时，即便底层问题并未改变，探针的预测结果也会发生变化。通过语义与词汇相似度分析、准确率分析以及借助微调进行受控基准暴露的进一步考察，为这种敏感性提供了更多线索。这些发现意味着，基于基准标准措辞得出的难度估计可能无法迁移到措辞不同的请求上，这表明难度感知的评估应在多种表述形式下加以检验，而不应依赖单一的规范表述。

---

## 590. TopoBound: From Pixel Proximity to Path Topology for Vision-Language Reasoning on Dense Maps

**arXiv ID:** 2612.46826 | [PDF](https://arxiv.org/pdf/2612.46826v1)

**作者:** Yixuan Wang `[一作]` (University of Macau), Pengyang Wang `[通讯]` (University of Macau)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Graph Neural Network` `Vision Language Model` `Reinforcement Learning` `Supervised Fine-Tuning` `Image` `Text` `Multimodality` `Graph` `Benchmark`

本文聚焦于从密集二维城市地图中解析网络连通性并规划有效路径时，二维像素邻近性与一维路径拓扑之间存在的根本性错位问题。作者指出，现有视觉-语言模型存在两大瓶颈：视觉编码器依据像素邻近性而非真实连通性聚合特征；基于结果的强化学习赋予统一的反馈信号，使得单步错误即令整条路径失效，从而导致采样轨迹无法提供有效梯度，并对本已正确的连通性判断施加惩罚。为克服上述问题，作者提出TopoBound——一个拓扑受限（Topology-Bounded）框架，它利用内在的跨模态注意力聚焦于局部区域，并在编码之前施加拓扑软掩码（TopoMask）以抑制不连通的结构，将密集视图重构为突出连通路径的稀疏视觉子图。该框架进一步通过过程监督微调稳定冷启动阶段的探索，并采用拓扑感知强化学习（Topo-GRPO），将确定性的图验证信号路由至其对应的决策片段，使部分错误的轨迹也能产生独立的策略更新。在多个公开基准上的实验表明，TopoBound将路径规划准确率提升了最多35.9个百分点，超越开源及主流闭源模型，并在跨域工业管道图纸上展现出强大的零样本泛化能力。

---

## 591. InstantWAM: Instant World Action Model via Asymmetric One-Step Decoding

**arXiv ID:** 2612.46840 | [PDF](https://arxiv.org/pdf/2612.46840v1)

**作者:** Guiyi Wu `[一作]` (Zhejiang University), Siyuan Xu `[通讯]` (Chinese University of Hong Kong, Shenzhen)

**关键词:** `Robotics` `Computational Efficiency` `Robotic Intelligence` `Optimization` `Transformer` `Flow-based Model` `World Model` `Sequential`

世界动作模型（WAM）在每个重规划步骤中都要从噪声重新生成完整的动作计划，然而下一步计划中的大部分内容在上一步其实已被预测过，这既浪费了计算资源，又忽略了闭环控制的时间结构。为解决这一问题，本文基于一种非对称原则提出了 InstantWAM：首个计划从头生成，随后的计划则通过将尚未执行的计划后缀作为持久化的生成状态携带到下一个规划窗口、将其重新扰动回预训练的流形上、并以一次以观测为条件的评估进行校正，从而对正在演进中的未来进行迭代更新。WAM 自身的动作注意力机制决定了所继承的未来在多长时间内仍然有效，从而将重复的多步生成简化为单步解码，且无需任何训练或对冻结模型作出修改。InstantWAM 将平均网络函数评估次数从 10 次降至 1.62 次，实现了 3.19 倍的规划器调用加速和 2.47 倍的回合级规划加速。在 RoboTwin 上，其成功率达到 91.27%，与 10 步 FastWAM 的 91.83% 相当；在 LIBERO 上则达到 95.75%，表明未来应当被向前携带并增量更新，而不应在每次重规划时被丢弃。

---

## 592. Evaluation Targets, Source Composition, and Candidate Limits in FEVER Retrieval

**arXiv ID:** 2612.46836 | [PDF](https://arxiv.org/pdf/2612.46836v1)

**作者:** Takahiro Tsuchiya `[一作]` `[通讯]` (Kyoto University of Foreign Studies), Takahiro Tsuchiya (Kyoto University of Foreign Studies)

**关键词:** `Information Retrieval` `Retrieval` `Data-Centric Learning` `Transformer` `Retrieval-Augmented Generation` `Text` `Benchmark`

本研究考察了改进排序在多大程度上能够找回检索系统遗漏的证据。作者在FEVER数据集上对BM25和MiniLM进行评估，将某一断言（claim）计为成功的标准是：检索排名前五的文本窗口能够覆盖某一标注证据集中的全部句子。在109,810条带证据的训练断言中，MiniLM比BM25多成功2,478条，但这一优势完全来自按共享页面或重复文本划分出的最大一组断言——在该组中MiniLM领先2,784条，而在其余所有组中BM25实际上领先306条。通过倒数排名融合（reciprocal rank fusion）将两个系统的top-50列表相结合，可带来9,418条新的成功，但相对于仅使用BM25也损失了3,478条；作者推导出融合权重的取值范围，在该范围内两个系统共同检索到的每个窗口的排名都优于仅被单一系统检索到的每个窗口，并表明其中1,972条损失在该范围内是不可避免的。在13,332条带证据的开发集断言上，用交叉编码器对融合后的前50个候选进行重排序，可将成功数从5,705提升至7,924；但在剩余的5,408条失败案例中，最多只有718条可通过对这同样的50个候选重排序来纠正，恢复被丢弃的候选或可再解决547条，仍有4,143条断言即便使用组合列表中最好的五个窗口也无法提供完整的证据集，这表明仅靠排序改进所能达到的效果存在根本性的上限。

---

## 593. Before or After the Last Recurrent Update? Supervised Answer Interfaces on a Permutation Task

**arXiv ID:** 2612.46838 | [PDF](https://arxiv.org/pdf/2612.46838v1)

**作者:** Mahesh Reddy Pagadala `[一作]` `[通讯]`, Mahesh Reddy Pagadala

**关键词:** `Machine Learning` `Representation Learning` `Explainability and Interpretability` `Recurrent Neural Network` `Sequential`

本文考察当额外的循环式状态转移表现不佳时，中间答案表征能否支撑终端预测，其做法是使用冻结参数的循环多层感知机，在十位字符串上训练执行三种运算，并配以各自独立拟合的第四答案解码器。当两个解码器接收相同的最终运算示例并共享相同架构时，从第三个而非第四个状态进行解码，在两个划分下的两个留出序列组上使平均准确率提升26–39个百分点；不过，一项初始的等访问条件测试和一项全新的交叉随机种子验证均未能达到其预先设定的重复性标准。在第二项比较中，将最终示例与第三状态的十维表征一同提供，此时原任务监督的读出方式在八个种子中的七个（按划分统计）上，于两个序列组均比同等维度的主成分投影和随机投影至少高出五个百分点；此外，用原始前缀目标拟合的一个全新仿射探针，在每个划分的全部八个种子上都能将该读出的下游准确率恢复到相差不足一个百分点的水平，且连续预测与带符号预测表现相近。作者确立的是：在单一合成任务上，任务监督的中间接口对独立训练的终端解码具有条件性益处，并明确指出这并不构成移除循环层或为后续计算保留状态的普遍规律。

---

## 594. Select, Don't Estimate: Cross-Modal Evidence for Correcting Misaligned LiDAR-Camera Fusion

**arXiv ID:** 2612.46834 | [PDF](https://arxiv.org/pdf/2612.46834v1)

**作者:** Shencheng Zhou `[一作]` (Shanghai University), Quan Qian `[通讯]` (Shanghai University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Autonomous Driving` `Pose Estimation` `Image` `Point Cloud` `Multimodality`

本文研究三维检测中激光雷达-相机融合错位的问题，即扫描位姿不准确或传感器间的时间异步会降低检测器性能。作者观察到，来自相机图像的目标级证据有助于判断哪些扫描被正确放置，但这一证据的使用方式至关重要：当用于直接估计六自由度位姿时，含噪声的检测结果框会移动本已正确的点云；而当用于在配准生成的少量候选中进行比较时，它能在MultiCorrupt所有空间严重程度级别下，于超过92%的多候选帧中选出正确的扫描组合。基于这一洞见，作者提出了PickAlign——一种免训练方法，它保持检测器权重固定不变，并遵循单一原则：连续修正源自扫描配准或自车位姿运动，而跨模态证据仅用于离散选择。在空间域中，PickAlign选取一组相互一致的扫描作为参考并修正其余扫描；在时间域中，它联合推断激光雷达和六个相机中哪些存在延迟，利用自车位姿补偿延迟点云，并对延迟相机进行掩蔽。在最严重的空间错位下，PickAlign将MV2DFusion和BEVFusion的mAP从48.7和28.2恢复至71.4和64.7，接近干净数据基线的73.0和68.5；在最严重的时间错位下，mAP从35.5和30.0提升至52.8和46.9，同时保持了干净数据下的精度。

---

## 595. Mackey-SE(3)-RoPE: A Unitary Geometric Encoding for 3D Attention

**arXiv ID:** 2612.46967 | [PDF](https://arxiv.org/pdf/2612.46967v1)

**作者:** Heyun Zhang `[一作]`, Xuelong Li `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Representation Learning` `Optimization` `Transformer` `Diffusion model` `Video` `Image`

本文研究了为位姿可分离双线性注意力编码相对三维相机运动时所面临的根本性"不可能三角"问题，即在精确的左SE(3)不变性、可一次写入并复用的键值缓存、以及一致有界的位姿编码算子三者之间存在的张力。作者证明了一个非对称不可能性定理：对于连续的、依赖于平移的核函数，若其具有有限维的位姿可分离双线性分解，则精确的左SE(3)不变性必然迫使查询算子与键算子在SE(3)上无界。为在该权衡中寻找出路，作者提出了Mackey-SE(3)-RoPE，其灵感源自Mackey的诱导酉表示，该方法在中心对称的球面设计上对球面平面波进行离散化，并利用对映对称性将复值波打包为实值向量。借助可控阶数的球面求积，逐词元编码仅在连续的SO(3)旋转上放松精确不变性，同时保持精确的全局R³平移不变性，支持可与FlashAttention及FP8/INT8兼容的一次写入KV缓存，并保证特征等距性且条件数为1。在相机可控视频生成、视图合成、大跨度三维理解以及流式记忆等任务上的实验表明，由于避免了查询时的重新编码，相对于依赖查询的基线方法，Mackey降低了针对冻结历史的延迟与工作区内存开销，尽管存在依任务而定的域内权衡。与无界的逐词元编码相比，该方法改善了空间外推能力与低精度稳定性，在真实世界全局坐标的INT8轨迹上保持了有限的预测结果，并在坐标偏移下实现了预训练模型的零样本提升。

---

## 596. Reading Behavior from Frozen Video Tokens via Structured Slot Readouts

**arXiv ID:** 2612.46810 | [PDF](https://arxiv.org/pdf/2612.46810v1)

**作者:** Yiwen Zhu `[一作]` (Tencent Games), Jing-Wen Yang `[通讯]` (Tencent Games)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Retrieval` `Computational Efficiency` `Representation Learning` `Transformer` `Video` `Benchmark`

本文研究在受控物体发生变化时，监督式读出模块应如何聚合冻结的视频特征以识别同一行为，指出标准读出方式要么在时序建模之前先对空间图块进行池化，要么将动词与名词监督混合到同一向量中，从而削弱了跨名词检索能力（以CN-mAP衡量，即在排除与查询物体相同的候选后对同动词片段进行排序）。作者提出结构化槽读出（Structured Slot Readouts, SSR），这是一种在冻结视频特征上运行、无需微调主干网络的模块化方法，融合了三个组件：单次前向的重叠空间槽，可保留手-物区域并实现跨帧对齐（C3）；带停止梯度门控的分离式静态物体/背景流（C1）；以及反对称的正反序差分与对称的轨迹摘要（C2）。通过受控的2^3留出因子实验，各模块的作用得以厘清：对于纯跨名词检索，仅C3槽便已足够，在SSv2上将CN-mAP提升+6.22（在2,048个未池化特征上提升+9.52），在Assembly101上较全局池化提升+1.75，同时实现了零开销的恒等索引，在短时时序范围内与Sinkhorn相当。加入C1与C2（完整SSR）则面向多任务与杂乱场景：C1可实现动词-名词联合识别（Top-1分别提升+8.36/+6.81），并在Assembly101上缓解物体干扰（CN-mAP +2.16），但在SSv2上略有损害（-0.85）；C2可实现65类零样本时序反转（29.99%–32.83%，而对称槽为14.79%–14.99%），并在Assembly101上线性探测精度提升+4.54，而对SSv2留出检索的影响不显著（-1.02，置信区间跨越零）。在四个基准和三种冻结主干网络上，SSR的各个变体（包括SSR-Static，在Something-Something上闭集HM提升+2.12）均优于无槽方法、迁移方法与全特征基线，相比多流全特征注意力将2,048特征的峰值显存降低2.6倍、训练时间缩短2.8–3.1倍，同时在SSv2检索（CN-mAP提升+1.42至+3.64）和Assembly101探测（+2.17）上超过有竞争力的基于槽的方法。

---

## 597. First-order propagation of subspace-induced uncertainty in parameter estimation using stochastic reduced-order models for linear steady and transient problems

**arXiv ID:** 2612.46962 | [PDF](https://arxiv.org/pdf/2612.46962v1)

**作者:** Hyeonbin Moon `[一作]` (Korea Advanced Institute of Science and Technology), Seunghwa Ryu `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Ordinary Differential Equation` `Physics Related`

降阶模型（ROM）能够降低大规模、含时问题（如数字孪生的有限元模型更新）在反演参数估计中反复求解正演的代价，但降阶子空间——通常由本征正交分解（POD）获得——对于快照重构而言是最优的，却并非对参数辨识最优，具有相近重构精度的不同子空间可能给出不同的参数估计。针对这一问题，作者面向线性稳态与瞬态问题提出了一种方法，将降阶子空间的选取视为模型形式不确定性的一种来源，并借助随机降阶模型将其传播至参数估计。快照张成空间内的每个随机子空间实现都由一个小矩阵精确表示，该矩阵编码了它相对于POD子空间的偏差；进而对最优性条件进行一阶灵敏度分析（称为一阶传播），利用降阶模型的离散伴随量计算由此引起的参数偏移，无需重新优化，且每个实现的成本与全阶维数无关。控制所得不确定性区间宽度的子空间变异性由降阶模型的训练数据标定。在一个稳态传热问题和一个机翼盒段瞬态振动问题上，该方法得到的参数偏移标准差稳健，与两个算例中蒙特卡洛重优化所得结果接近，但计算成本显著更低。

---

## 598. When Does Encoder Depth Improve Speech Deepfake Detection? A Study Across Neural Audio Codecs and Bitrates

**arXiv ID:** 2612.46938 | [PDF](https://arxiv.org/pdf/2612.46938v1)

**作者:** Yuheng Zhang `[一作]` (Tsinghua University), Shu-Tao Xia `[通讯]` (Tsinghua University)

**关键词:** `Sound` `Classification` `Computational Efficiency` `Anomaly Detection` `Transformer` `Auto Encoder` `Audio` `Benchmark`

截断预训练语音编码器可降低语音深度伪造检测的推理成本，但其对神经音频编码的鲁棒性影响仍不明确。本研究通过在冻结的WavLM Large编码器的不同深度处进行截断，并为每种配置单独训练一个注意力统计池化头，来考察编码器深度与检测鲁棒性之间的权衡。保留编码器的前三分之一可将中位推理延迟降低46%，并在ASVspoof 2021深度伪造基准上取得4.47%的平均等错误率（EER）。通过对相同语句的配对评估，作者发现增加编码器深度能降低EnCodec下的EER，但在6 kb/s的Descript Audio Codec下却使EER升高，这表明更深的编码器所带来的收益取决于具体的编解码器。将EnCodec的比特率提高一倍会逆转所测试的两种深度之间的EER排序，而较深的检测器在原始决策阈值下始终产生更少的虚警。

---

## 599. Unconstrained Submodular Maximization in a Constant Expected Number of Query Rounds

**arXiv ID:** 2612.46924 | [PDF](https://arxiv.org/pdf/2612.46924v1)

**作者:** Alina Ene `[一作]` (Boston University), Huy L. Nguyen `[通讯]` (Northeastern University)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究了 Balkanski 和 Singer（STOC 2018）提出的自适应查询模型下的无约束子模最大化问题，在该模型中算法按轮次进行，每轮查询多项式多个集合，目标是最小化查询轮数。作者提出了一种算法，在取得近乎最优的 1/2−ε 近似保证的同时，期望意义下所需的轮数为一个绝对常数，且每一次具体运行中均为 O(log(1/ε)) 轮。他们进一步给出了相匹配的下界，表明 O(log(1/ε)) 的轮复杂度已是最优可能的。该结果改进了先前 Chen、Feldman 和 Karbasi（STOC 2019）以及 Ene、Nguyen 和 Vladu（2018）的工作，后者虽然取得了相同的 1/2−ε 近似保证，但需要 O(log(1/ε)/ε) 轮查询。

---

## 600. A Multi-Metric, Cost-Sensitive, and Representation-Separability Transfer Learning Framework for MRI

**arXiv ID:** 2612.46926 | [PDF](https://arxiv.org/pdf/2612.46926v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Representation Learning` `Optimization` `Convolutional Neural Network` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Benchmark`

本研究针对基于MRI扫描的脑肿瘤四分类（胶质瘤、脑膜瘤、垂体瘤及非肿瘤图像）自动化难题，提出了一种以卷积神经网络为基础、采用两阶段迁移学习的深度学习框架，并指出仅以总体准确率评估此类系统可能掩盖具有临床危险性的失效模式。该框架包含若干形式化组成部分：逐通道强度归一化、解剖学约束的仿射变换、两阶段差分学习率优化调度、代价敏感的混淆感知正则化损失函数、费舍尔式潜表示可分性指标（J_"sep"），以及经贝叶斯风险校准的临床决策规则。在包含6,000例T1CE MRI扫描的平衡数据集BRISC 2025上进行的定量评估采用了总体准确率、各类别精确率、召回率、F1分数、混淆矩阵误差解剖学分析以及一对一（one-vs-rest）ROC/AUC曲线作为评估指标。学习曲线诊断证实模型具备泛化能力而非记忆化，混淆矩阵分析则识别出导致残余误分类的具体类别对。最终模型在独立测试集上取得95.9%的测试准确率，各类别AUC介于0.97至0.99之间，其中对垂体瘤的灵敏度最高（召回率98.0%），残余混淆集中于形态学上相互重叠的胶质瘤与脑膜瘤病灶之间。作者据此得出结论：临床MRI分类器需要在优化与表示几何方面具备形式化的数学严谨性，并与全局性、逐类别的诊断评估相结合。

---

## 601. TAVOS: Task-Aware Video Object Segmentation in Egocentric Vision

**arXiv ID:** 2612.46920 | [PDF](https://arxiv.org/pdf/2612.46920v1)

**作者:** Julia Tomas-Barba `[一作]` (University of Zaragoza), Jesus Bermudez-Cameo `[通讯]` (University of Zaragoza)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Object Detection` `Object Tracking` `Data-Centric Learning` `Transformer` `Large Language Model` `Vision Language Model` `Prompt Engineering` `Video` `Text` `Multimodality` `Benchmark`

本文提出了TAVOS（任务感知视频目标分割），这是一个全新的基准，旨在评估模型在第一人称视觉中通过程序性推理进行目标定位的能力。文章认为，有效的第一人称人工智能助手必须能够根据目标与高层任务之间的功能相关性来识别目标，即使这些目标在指令中并未被明确提及。TAVOS基于HD-EPIC构建，提供了大规模、时间一致、任务级别的掩膜标注，并将其组织为一种新颖的功能分类体系，用以区分浅层的文本定位与真正的功能推理。本文还提出了一种新的评估协议，分别独立地量化目标级别的推理能力（分割什么）和掩膜级别的质量（如何分割），从而揭示了当前模型在任务理解方面的关键缺陷。作者对现有的端到端推理-分割模型以及将多模态大语言模型推理、分割和时间传播解耦的模块化流水线进行了评估，发现当前模型在恢复完整的任务相关目标集合方面存在显著局限。实验进一步表明，模块化流水线具有灵活性，可通过适当的组件选择和提示策略实现大幅改进，在提高任务覆盖率的同时减少误检预测，然而对未被直接指定的目标的恢复仍具挑战性，这凸显了传统视频分割与任务级功能理解之间的差距。

---

## 602. Safe in Words, Not in Deeds: Measuring the Stated-to-Enacted Safety Gap in Agentic Systems

**arXiv ID:** 2612.46899 | [PDF](https://arxiv.org/pdf/2612.46899v1)

**作者:** Jingxian Shuai `[一作]` (University of Science and Technology of China), Shuangwu Chen `[通讯]` (University of Science and Technology of China)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text` `Benchmark`

随着大语言模型日益成为智能体系统的核心驱动力，评估其声明的安全保障措施能否真正迁移到工具介导的执行环节变得尤为重要。本文研究了"声明—行为安全差距"（stated-to-enacted Safety Gap），即智能体所声明的安全立场与其实际执行行为之间的差异，并提出了"声明—行为安全对齐"（SESA）测试，使这一差异可被量化度量。对于每一个可执行案例，SESA 将引导出的安全声明与同一模型在独立上下文中的原生执行结果进行对比，并依据共享的、针对具体案例的评分准则对两种表现进行打分。在 356 个可执行案例和 12 个模型上，SESA 在 60.8% 的确定性评估中揭示出安全差距，表明仅考察最终结果的安全性并不足以完整反映言语层面所表达的安全原则在行动层面得到体现的程度。作者进一步报告，结果安全性与声明—行为对齐性对某些训练设定的响应存在差异：在四个模型上，所测试的同案例偏好优化方法所得到的差距率与不安全结果率均低于直接监督微调（SFT）。这些发现促使我们在为大语言模型智能体进行安全对齐时，同时考量其"言"与"行"。

---

## 603. Think Long, Read Once: Reasoning Models Still Pay for the Size of Their Input

**arXiv ID:** 2612.46915 | [PDF](https://arxiv.org/pdf/2612.46915v1)

**作者:** Jiwei Fang `[一作]`, Xiu Li `[通讯]`

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

本文研究了推理模型为何在长思维链上耗费大量计算的情况下，仍会因输入规模增大而出现性能下降，原因在于其在预填充（prefill）阶段之后便冻结了输入的键值缓存，且对提示词仅进行一次读取。在四种推理模型上，作者发现加入候选事实会使多跳准确率下降10.4至24.0个百分点，而通过控制输入长度与目标位置的对照实验可恢复9.4至15.9个百分点的总体准确率，表明性能退化源于候选事实的数量而非输入长度。通过注意力归因分析和高斯缩放定律，作者将这种衰减归因于大量普通干扰项造成的累积背景稀释效应超过了最差单一干扰项的影响，并证明一旦某个干扰项占据主导地位，均匀锐化（uniform sharpening）在理论上无法纠正该问题。作为解决方案，仅在思维链中段提及的那0.23%的行上刷新全层键值，可跨层重新对齐查询与键，在不增加缓存开销的情况下修复了86.6%的误读，而仅做原地覆写、不进行后缀重放（suffix replay）时修复率仅为3.1%。这些冻结缓存的稀释效应和有状态的刷新机制可推广至维基百科散文文本；在非模板化的MuSiQue数据上，冻结的检索头无需实体匹配即可路由稀疏段落修复；一种免训练的在线探针进一步揭示，触发延迟与重放成本限制了外部修补方案的上限，从而促使在解码过程中采用原生的循环内刷新机制。

---

## 604. Balancing a decreasing sequence under a round-robin constraint

**arXiv ID:** 2612.46879 | [PDF](https://arxiv.org/pdf/2612.46879v1)

**作者:** Burak Arslan `[一作]` `[通讯]`, Burak Arslan

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究在轮转（round-robin）约束下将价值非递增的物品逐一分配给 n 位参与者的问题：物品被划分为长度为 n 的连续区块，每位参与者在每个区块中恰好取走一件物品。该约束下的贪心规则把每件物品分给当前区块中仍在等待的参与者里总量最小者，这对应于 Coffman 与 Sethi 的 LD 规则（在调度领域亦称 RLPT）。作者证明，在每一件物品分配之后、对任意的参与者人数，LPT 的总量向量都被约束规则的总量向量所控制（majorized），从而建立了两种规则之间的完整比较。该证明依赖一个更强的关系，它可以从一个区块传递到下一个区块，其内容是：凡必须减少的量，其位置至少比必须增加的量高出一件物品。文中进一步表明，该约束规则在一大类规则中是最差的：任何从不越过既更"穷"且持有物品数不多于自己的参与者的规则，都被它所控制，其中包括带每人配额限制的 LPT。本文确定了该约束可能带来的最大代价，并用区块内的极差与间隙给出了约束规则总量范围的显式界。此外，本文解决了一个关于该范围的 Diaz 猜想：按原述形式它对每个 n 都不成立，即使对凸的价值序列亦然，但当相邻价值之差以不慢于幂律的速度衰减时该结论成立。作者还表明，区块内具有前瞻性的排序可以优于 LPT，但对最大总量的改进至多为 (5n−2)/(4n−1) 倍，对最小总量的改进至多为 (5n−3)/(4n−2) 倍，且两个界都是紧的，其中包含了 Coffman 与 Sethi 一个猜想（原由 Ravi 与 Tunçel 证明）的更简短证明。所有定理均在 Lean 4 中完成了机器验证。

---

## 605. Soft-Matte Sky Purification for Low-Frequency Mottling in AI-Generated Images

**arXiv ID:** 2612.46857 | [PDF](https://arxiv.org/pdf/2612.46857v1)

**作者:** Yicheng Xu `[一作]` (Miyang Technology (Shanghai) Co., Ltd.), Jiayin Chen `[通讯]` (Key Laboratory of System Software (Chinese Academy of Sciences))

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Image Harmonization` `Image`

AI生成图像常在大面积平坦天空区域出现微弱的、非周期性的亮度斑块，而仅通过硬性掩膜替换天空会使相邻天空像素处于不同的处理规则之下，产生灰蓝色树冠光晕，这种缺陷无法被全局边缘指标检测到。为解决这一问题，作者提出了软掩膜天空净化方法（soft-matte sky purification，SMSP），这是一种无需训练的后处理方法：它拟合一个鲁棒的二次天空场，通过连续的颜色似然掩膜进行合成，在色度与垂直范围约束下召回被植被包围的天空区域，并在适用性门控判定天空核心区域对场模型而言过于复杂时放弃混合。在单个3840×2160场景配合结构感知基线的实验中，树冠边缘的平均亮度在使用硬性掩膜时从82.92降至79.47，使用软掩膜时为82.65；同时，间隙召回将树冠间隙与开阔天空之间的色差从4.84降至1.98个CIE76单位，且仅修改了画面中3.23%的像素。在来自三个场景、具有二次天空目标的36组受控图像对中，SMSP实现了0.692的平坦误差降低，同时保持99.86%的边缘保留率，优于引导滤波（0.463）和去带基线（0.296）；在一个包含十张图像的压力测试集中的三个开阔天空案例上，滤波后亮度残差的标准差下降了81.5%至95.0%。作者指出，净化过程中可能会损失云的纹理细节，并且树冠示例说明了天空清理为何需要在全局边缘评分之外辅以局部边界测量。

---

## 606. Beyond the Sampling Frontier: From Evolutionary Discoveries to Generalizable Capability

**arXiv ID:** 2612.46850 | [PDF](https://arxiv.org/pdf/2612.46850v1)

**作者:** Mian Wu `[一作]` (Princeton University), Sewon Min `[通讯]` (University of California, Berkeley)

**关键词:** `Machine Learning` `Optimization` `Data-Centric Learning` `AI Code Assistant` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本文研究了由验证器引导的进化搜索能否在推理阶段的问题求解之外提供可迁移的训练收益，具体探讨在进化搜索所发现的解上进行微调是否能够实现对未见困难任务的跨问题泛化（即直接生成能力）。作者首先证明，进化搜索在处于"采样前沿"的问题上优势最为显著——即朴素采样无法解决的问题——对此类问题，进化搜索找到了79.4%的正确解，而计算量匹配的独立采样仅为51.4%。随后，作者仅使用各方法独立验证过的解对基础模型进行训练，丢弃所有搜索轨迹和验证器，并在357个留出的困难问题上进行评估。基于进化发现训练的模型取得了1.09%的pass@1，在16次尝试内解决了29个问题，而基于采样的自训练为21个，基础模型为20个；三个模型均直接生成程序，不使用测试时搜索或执行反馈。这些结果表明，进化提供了可迁移的训练经验，使能力超越了标准自训练，尽管绝对pass@1率仍较低，仅为1.09%。

---

## 607. Concurrent Parallel Composition of Continual Mechanisms under f-DP

**arXiv ID:** 2612.46870 | [PDF](https://arxiv.org/pdf/2612.46870v1)

**作者:** Monika Henzinger `[一作]` (Institute of Science and Technology), Roodabeh Safavi `[通讯]` (Institute of Science and Technology)

**关键词:** `Data Structures and Algorithms` `Safty and Privacy`

本文研究差分隐私持续机制的并发并行组合（CPC）：在这一设定中，攻击者可随时间自适应地创建机制并向其交织发送消息，而其中仅有一个被自适应选中的机制所接收的消息在两个相邻输入之间存在差异。Henzinger、Safavi 与 Vadhan 曾断言：若所创建的机制满足 $(\varepsilon,\delta_j)$-DP，且自适应选取的 $\delta_j$ 满足 $\prod_j(1-\delta_j)\ge 1-\delta$，则 CPC 满足 $(\varepsilon,\delta)$-DP；本文作者指出该证明中某一步存在缺口，但证明该结论仍然成立，并将其推广到 $f$-差分隐私。该推广使用了隐私水平（privacy level，即隐私损失的绝对值）这一概念，并证明：对给定的对称权衡函数 $f$，隐私水平的分布 $\lambda_f$ 是定义在 $[0,\infty]$ 上、仅依赖于 $f$ 并能唯一刻画 $f$ 的分布，且 $f$ 恰为某一个广义随机响应机制的权衡函数。文中区分了两种情形：当机制事先固定且第 $j$ 个机制为 $f_j$-DP 时，一个紧的定理证明 CPC 至少与如下广义随机响应机制同样私密——其隐私水平取自 $\lambda_{f_1},\dots,\lambda_{f_n}$ 的若干独立抽取之最大值；当机制及其隐私保证是自适应选取时，只要在每次创建机制之后，$f$ 的隐私水平在随机占优意义上至少不小于迄今所创建机制的隐私水平的最大值，则 CPC 满足 $f$-DP。与已有工作不同，这些结果允许无限次交互以及诸如高斯噪声一类的连续分布。

---

## 608. CompWorld: Compositional Action Control for Video World Models

**arXiv ID:** 2612.46951 | [PDF](https://arxiv.org/pdf/2612.46951v1)

**作者:** Xuyuan Xiong `[一作]` (The University of Hong Kong), Xihui Liu `[通讯]` (The University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Robotic Intelligence` `Representation Learning` `Transformer` `World Model` `Diffusion model` `Video` `Text` `Multimodality` `Benchmark`

交互式视频世界模型正日益被用作可控模拟器，应用于游戏、相机控制导航和机器人操作等场景，但这类模型通常需要针对特定动作的模块，并在相互隔离的表征空间中训练，缺乏成对的多动作监督时难以组合。为解决这一问题，本文提出CompWorld框架，该框架将异质动作流（如键盘指令、鼠标运动、相机位姿和机械臂轨迹）投影到一个与文本对齐的统一动作空间中，其做法是利用视频生成器预训练的文本空间作为共享接口先验，同时保留原始动作作为精确输入。该方法采用类型专用编码器将可用控制信号映射为动作词元，为缺失的动作槽位学习"未提供"占位符，并设计了动作到文本融合（Action-to-Text Fusion）机制：文本词元先对动作词元进行注意力交互，再通过冻结的融合文本交叉注意力为生成器提供条件。评估在内部1B模型与Wan2.1-1.3B上分别针对独立的动作控制子集进行，并在两个组合式基准（键盘加相机位姿、机械臂加相机位姿，且训练过程中两种动作对从未共现）上进行测试。在这些设置下，与FrameInject、TokenConcat和GameFactory相比，CompWorld在组合动作遵循能力和视频质量方面均有提升，同时提供了语义对齐更好的条件接口。

---

## 609. Language-Based Partition Testing

**arXiv ID:** 2612.46945 | [PDF](https://arxiv.org/pdf/2612.46945v1)

**作者:** José Antonio Zamudio Amaya `[一作]` (CISPA Helmholtz Center for Information Security), Andreas Zeller `[通讯]` (CISPA Helmholtz Center for Information Security)

**关键词:** `Software Engineering` `Anomaly Detection` `Safty and Privacy` `Data-Centric Learning` `Benchmark`

针对接受图像、压缩包或文档等复杂结构化输入的模糊测试程序往往效率低下，因为其输入空间庞大且受到严格约束，导致随机生成的输入大多无效或缺乏测试价值。尽管近期基于语言的生成器利用带约束的文法来描述合法输入，从而触达更深层的解析器代码，但仅产生合法输入并不足够：合法输入可依据影响解析器行为的格式选择划分为若干等价类，若缺乏对类别的显式定向覆盖，在有限运行时间内常见类别可能被反复生成而稀有类别始终未被触及，且相互耦合的约束会使某些类别尤其难以生成。本文提出了基于语言的划分测试方法，该方法仅从文法和约束本身自动推断等价类，在单个类别内生成全部输入，并依次系统性地覆盖每一个类别。作者在基于语言的生成器Fandango之上实现了该生成算法，命名为Tablao，并在八种文件格式上进行了评估。在相同的合法输入预算下，Tablao平均比Fandango和Peach模糊器中较强者多覆盖59.8%的解析器分支，并在全部八种被测格式上均优于二者。作者还报告称，来自新等价类的输入触发新解析器分支行为的频率是来自已有类别输入的1.55倍，且Tablao在第三方读取器中发现了93个缺陷和14个漏洞，其中5个缺陷和1个拒绝服务漏洞仅通过该划分方法才得以发现。

---

## 610. Diffusion Caching with Direct Displacement Calibration

**arXiv ID:** 2612.46935 | [PDF](https://arxiv.org/pdf/2612.46935v1)

**作者:** Mingyu Liang `[一作]`, Dingkun Xu `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Diffusion model` `Image` `Text` `Benchmark`

本文针对这样一个问题：即使某个缓存能够精确复现完整采样器的位移，它仍可能遗漏其下一状态，因为起始处的任何偏差都会在跳跃后被保留下来。作者提出了直接位移校准（DDC）方法，该方法在每个网格上使用 24 对轨迹来拟合每个多步跳跃的一个系数，从而近似地从记录的稀疏状态推算到下一个完整采样状态的位移。在两个 Qwen-Image 网格的固定学生状态上，拟合教师的位移能在全部 12 组留出场景-网格对比中更准确地复现其运动，且 DDC 在全部 12 组中都更接近教师。在仅需 11 或 12 次模型评估的情况下，DDC 相比完整采样可将在线生成加速 2.65 倍至 4.06 倍。在三个基准测试中，在盲测转录条件下，DDC 保留了 399 个完整采样文本匹配中的 317 个，而在每种设置下按保留率选出的三种缓存方法中表现最好的一种仅保留了 256 个。

---

## 611. ReCAST-WAM: Rethinking Conditioning and Supervision Targets for Robust World-Action Modeling

**arXiv ID:** 2612.46953 | [PDF](https://arxiv.org/pdf/2612.46953v1)

**作者:** Shubin Chen `[一作]` (Sun Yat-sen University), Guangrun Wang `[通讯]` (Sun Yat-sen University)

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Domain Adaptation` `Convolutional Neural Network` `Transformer` `World Model` `Flow-based Model` `Image` `Video` `Multimodality` `Sequential`

将未来世界预测与动作生成相耦合的世界-动作模型（WAMs）在视觉场景发生偏移时性能急剧下降，原因在于干净的示教数据缺乏干扰物，且统一的视频损失会连同与任务相关的运动一起重建静态背景。在此设定下，在线数据增强的核心难题在于：共享的因果视频分词器会将当前条件信息与未来监督目标纠缠在一起——整段剪辑的供体混合会把杂乱信息注入未来目标，而单次前向的首帧编辑则会通过因果时序卷积将供体特征泄漏到未来潜变量中。ReCAST-WAM 通过对外观变换施加剪辑内一致性约束（仅对锚定剪辑进行变换），并将批内跨场景的供体帧仅混合进当前观测，随后用冻结的视频分词器对混合后的观测进行编码，从而消除了时序泄漏（0.00%，而单次前向编码下泄漏率最高达 20.99%），并使未来视频潜变量保持无供体污染；从理论上讲，在供体采样与权重采样上的期望流匹配损失能够拟合干净的锚定速度，同时对供体引入的方差施加惩罚。在 RoboTwin 2.0 的全部 50 项任务上，ReCAST-WAM 无需任何架构或推理改动即可迁移至三种 WAM 骨干网络，在 OpenWAM-α 上将随机场景成功率从 48.78% 提升至 71.90%，在 Fast-WAM 上从 4.20% 提升至 55.28%，在 InternW0-Δ 上从 72.50% 提升至 80.88%，达到 92.14% 的干净场景成功率和 86.51% 的平均成功率，优于同等规模的 4D、RGB-D 及教师对齐式 WAM。滚动执行审计证实了该方法具备更聚焦于物体的注意力、更强的杂乱过滤能力，并在运动机械臂上带来 +4.75 dB 的 PSNR 提升；在真实的 Dual-Piper 与 Franka 机器人上，ReCAST-WAM 优于 OpenWAM，并在严重杂乱条件下达到或超过 π0.5，且训练开销可忽略、测试时零额外成本。

---

## 612. When and How to Apply Visual Instructions for Vision-Language-Action Models

**arXiv ID:** 2612.46896 | [PDF](https://arxiv.org/pdf/2612.46896v1)

**作者:** Aleksander Wojsz `[一作]` (Nomagic), Mateusz Wyszyński `[通讯]` (Nomagic)

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Vision Language Model` `Vision-Language-Action Model` `Image` `Text` `Multimodality`

视觉-语言-动作（VLA）模型依赖精确的任务指令来可靠地控制机器人，而视觉指令（例如直接在相机图像中标注目标物体）可以减少语言输入的歧义性并提升可控性，但其有效性取决于标注目标的时间与方式。作者在仿真环境中对指令时机、标记形状、呈现形式和视角覆盖进行了系统性消融实验，通过现有策略的图像输入通道施加视觉指令，无需任何架构改动。他们发现，在每次观测时更新的实时标记显著优于仅在首帧标注的静态标记；标记更新的短暂延迟影响甚微——这使得计算开销较大的实时标注成为可能——而数秒级别的延迟会导致使用实时标记训练的策略表现不如使用静态标记训练和评估的策略。在多种策略骨干网络与任务上，标记形状会与策略及任务特性产生交互，其中掩膜和边界框成为较为可靠的叠加选择；作者还比较了叠加标注、模糊、遮蔽以及独立图像指令等形式，以及由哪些相机视角承载这些标注。在三项真实机器人任务上，视觉指令相比仅使用语言指令始终能提升性能，从而确立了视觉引导的实际价值，并指出时间对齐与视觉设计是实现可靠机器人控制的关键因素。

---

## 613. Before Words: Path Signatures for Pre-Generation Error Prediction in Language Models

**arXiv ID:** 2612.46864 | [PDF](https://arxiv.org/pdf/2612.46864v1)

**作者:** Muhammad Saif `[一作]` (FAST National University of Computer and Emerging Sciences), Hajra Waheed `[通讯]` (FAST National University of Computer and Emerging Sciences)

**关键词:** `Computation and Language` `Classification` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文研究的是在生成开始之前预测语言模型是否会给出错误答案这一问题，此类预测可为何时检索支持性证据或将回答延后等决策提供依据。作者提出了 Before Words 方法，这是一种探针，它通过对提示词进行单次前向传播来提取特征，具体做法是追踪最后一个提示词标记的隐藏状态在 successive（逐层递进的）Transformer 层中的变化，并将各层的更新序列表示为一条路径。随后，作者对该路径应用路径签名（path signature），以刻画不同阶段所发生变化之间的交互作用，并使用一个小型分类器基于这些签名特征来预测答案的正确性。在三个语言模型和三个闭卷问答数据集上的评估表明，在全部九种模型—数据集配置下，Before Words 的平均测试 AUROC 均高于四个基线方法中最强者，平均提升 0.0124。作者的进一步分析显示，穿越各层的轨迹所携带的预测信息超出了仅使用最后一层所能获得的信息，这表明内部表征沿网络深度的演化对于在生成之前预判错误是有用的。

---

## 614. Saliency-Guided Dual Watermarking in Multi-Resolution 3D Meshes for Secure HD Map Transmission in V2X Networks

**arXiv ID:** 2612.46853 | [PDF](https://arxiv.org/pdf/2612.46853v1)

**作者:** Mohamed Hamidi `[一作]` `[通讯]` (Paris-Panthéon-Assas-University), Mohamed Hamidi (Paris-Panthéon-Assas-University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Safty and Privacy` `Mesh`

网联自动驾驶汽车日益依赖V2X网络交换复杂的三维资产，如车辆CAD模型和高清地图，这使此类传输面临安全、完整性和版权风险。为解决这一问题，本文提出了一种面向三维半正则网格的盲鲁棒水印技术，以保障智能交通系统中的数据安全交换。该方法将多分辨率小波分析与网格显著性相结合，采用双层嵌入策略，在小波分辨率的三个层级上实施：第一层水印嵌入在中间分辨率层级，通过量化索引调制（QIM）在视觉重要区域调整顶点范数实现；第二层水印嵌入在最粗分辨率层级，通过量化小波系数范数实现。基于显著点与网格质心之间径向距离的同步机制，使得无需原始模型即可实现盲提取。实验结果表明，该技术在不感知性与鲁棒性之间取得了良好平衡，对典型V2X无线传输信道挑战具有较强的抵抗能力。

---

## 615. LLMs Propose, Data Decide: Separating Language-Guided Proposal from Data-Grounded Verification in Equation Discovery

**arXiv ID:** 2612.46862 | [PDF](https://arxiv.org/pdf/2612.46862v1)

**作者:** Debang Zhang `[一作]` (Shandong University), Wenshuo Chen `[通讯]` (The Hong Kong University of Science and Technology)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark` `Physics Related`

大语言模型正日益被应用于符号回归，从科学文本与观测数据中提出方程，但现有系统缺乏一种原则性机制来判断数据在何时足以支持接受某个方程并终止搜索，而是依赖全局平均误差阈值（忽略了逐方程、逐观测的容差差异）或依赖大语言模型的自我判断（后者具有模型依赖性，可能接受错误方程）。为解决这一问题，作者提出了SR-Cert框架，将语言引导的方程提议与数值验证解耦：由大语言模型提议者给出候选方程结构，数值求解器对其进行拟合，而一个不依赖文本的验证器R-Cert则通过逐点误差模型检查每一个观测值、剔除冗余项、检验候选方程在新输入上的一致性，以及在留出数据上测试单一锁定方程，来主导停止与接受决策。在LLM-SRBench的相同限制条件下，SR-Cert在两个大语言模型上的符号准确率均比SRHarness高出9.2至16.7个百分点，所用记录token仅为后者的4.4%至6.8%，并在被接受的方程上达到95.3%的精确率。消融研究表明，任务描述、联合项搜索和逐点容差有助于提升恢复效果，而候选一致性使接受判定更为可靠；此外，将R-Cert集成到现有符号回归智能体中，可在多数智能体-模型组合上提升符号准确率并降低记录token的消耗。

---

## 616. The Firefly Effect: Emergent Temporal Synchronization of Multi-Agent LLMs

**arXiv ID:** 2612.46851 | [PDF](https://arxiv.org/pdf/2612.46851v1)

**作者:** Sagi Shaier `[一作]` (Johannes Gutenberg University of Mainz), Orit Peleg `[通讯]` (University of Colorado Boulder)

**关键词:** `Computation and Language` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

本文首次研究了多智能体大语言模型（LLM）场景中的时间同步现象，指出既有工作虽已从智能体"做什么"的角度衡量其协调性，却很少关注它们"何时行动"，而同一个行为在某一时刻可能无害、在另一时刻却可能有害（例如同时访问网站导致系统崩溃、并发抛售股票引发市场下跌、大规模发帖触发机器人检测）。受萤火虫这一自发同步经典范例的启发，作者分析了智能体倾向于何时行动、其行动时机的同步程度有多高、哪些因素会增强或削弱这种同步，以及其产生的机制性原因。结果显示若干关键规律：智能体表现出强烈的内在时间偏好，即使没有交互也会产生同步，而观察其他智能体的行动时机会进一步加剧这一效应；与萤火虫逐步调整不同，LLM智能体倾向于直接采用彼此完全相同的行动时刻，从而实现向同步状态的突变式跃迁；指令与人设设定几乎无法削弱这种同步，只有让智能体感知到不同的当前时间才能可靠地打破它；并且在不同任务、工具和群体规模下，所测试的全部21个模型均出现同步，从Qwen3-0.6B到Claude Fable 5.2皆不例外，表明这一安全风险与具体模型无关。

---

## 617. One BF16 Step Away: Why Model Merges Jump and Post-Training Updates Compress Well

**arXiv ID:** 2612.46812 | [PDF](https://arxiv.org/pdf/2612.46812v1)

**作者:** Jinghan Yu `[一作]` (Fudan University), Tao XIe `[通讯]`

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

本文研究了模型在舍入到 BF16 精度时为何会表现出不连续的行为，以及为何训练后的更新能够被良好压缩。作者发现，在 BF16 下进行语言模型合并时，混合比例的微小变化会导致行为的剧烈跳变：将安全模型的占比从 49% 提高到 51%，会使有害提示的拒绝率上升 19.6 个百分点，而在 FP32 下仅上升 1.6 个百分点；类似地，将推理模型的父模型占比改变同样的幅度，会使数学答案长度缩短 24%，而在 FP32 下仅缩短 2%。这些跳变可追溯于以下观察：在测试的十个语言模型中，训练后发生变化的权重里有 49%–65% 恰好只移动了一个 BF16 步长，这意味着父模型权重与训练后权重之间不存在中间的 BF16 取值，因此当所请求的占比越过一半时，最近舍入会使所有这些权重同时切换。作者给出了一个理论界，解释了参数误差为何会掩盖这一转变，并指出同样的小步长特性使得训练后模型能够被有效压缩。基于这一洞见，作者构建了两种工具：StepMerge 采用随机舍入，使所请求的混合比例在期望意义上得以保持，将相对于 FP32 的平均拒绝率差距从 12 个百分点降至 1 个百分点；StepZip 将训练后的模型以父模型之上的补丁形式实现无损存储，在原始大小的 6%–16% 处达到当前最优的压缩效果，其中前 4%–8% 的部分已可直接运行，并保留了三个 RLVR 模型的大部分推理增益。

---

## 618. Rethinking Evaluation Awareness in LLMs: What are we Measuring?

**arXiv ID:** 2612.47083 | [PDF](https://arxiv.org/pdf/2612.47083v1)

**作者:** Darpan Aswal `[一作]` `[通讯]` (Universite Grenoble Alpes), Darpan Aswal (Universite Grenoble Alpes)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Benchmark`

大型语言模型有时能够识别出自身正处于被评估的状态，并可能策略性地隐藏其能力，这引发了人们对人类监督的担忧。近期研究借助标准的可解释性工具来监测和引导评估意识（evaluation awareness，EA），但此类工具有效与否取决于EA基准所捕捉的表征是否满足若干条件：是否与提示语体（register）等输入层面的混淆因素相解耦、是否足够集中以便于控制、是否在各基准之间共享从而能泛化到陌生环境，以及是否被模型因果性地加以使用。作者通过引入语体对照样本——即在不使用任何与评估相关词汇的情况下，模拟现有EA基准的表面语言对比——来检验上述假设。在两个推理模型系列上，这些语体对照样本在监测性能、几何结构以及在一定程度上在引导效果方面与实际EA基准相当，而且各基准之间的一致性低于它们与语体对照样本之间的一致性。这些发现表明，当前的EA基准可能测量的只是其自身的表面语言对比，而非一种共享的、可泛化的评估意识现象。

---

## 619. Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato's Key and the Rank of the World Conjecture

**arXiv ID:** 2612.47086 | [PDF](https://arxiv.org/pdf/2612.47086v1)

**作者:** Zida Liang `[一作]` (Kuaishou Technology), Peng Jiang `[通讯]` (Kuaishou Technology)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Knowledge Distillation` `Representation Learning` `Generation` `Data Synthesis` `Transformer` `Large Language Model` `Text` `Multimodality`

本文研究了语言模型整个潜空间如何支撑持续计算这一难题，指出现有的可解释性方法依赖局部探针或针对单一行为的干预，不足以实现这一目标。作者提出了合成胼胝体（Synthetic Corpus Callosum），一种生成式仿射中继结构，它通过单个静态仿射映射，将一个冻结语言模型的早期层连接到另一个模型的上层，采用严格因果的跨分词器对齐，并经由冻结的读取端进行全词表输出KL蒸馏。该方法能够在不更新任一主干网络的情况下，跨不同模型家族、分词器、注意力架构以及最高310亿参数的规模来桥接冻结模型。这些中继在高难度推理基准上以接近原生的质量自主生成结果：在300亿规模下GSM8K达到82.2%，跨规模的MATH-500通过纯蒸馏达到75.8%，并在GPQA Diamond上以42.9%的准确率与310亿参数供体模型的单一量级似然精度相当，同时能零样本泛化到多种语言和视觉输入。该框架将Plato's Key涵盖为单位置特例，无需交换监督即可零样本地重定向事实性回忆。将仿射映射W视为直接的因果工具，作者发现通过秩为64的瓶颈（占2,560隐藏维度的2.5%）进行端到端重嵌入，在同家族匹配划分下即可在SQuAD上达到66.4%、在GSM8K上达到58.6%。结合方向性与任务分层秩分析，这些发现促成了"世界的秩"（Rank of the World）猜想：即便世界结构的共享柏拉图式表征在本质上是高度非线性的，它仍可被线性嵌入到一个紧凑的、任务分层的线性环境子空间中，并可跨模型迁移。

---

## 620. Toward Calibrating Mental Models of LLM-Infused Search through Onboarding

**arXiv ID:** 2612.47068 | [PDF](https://arxiv.org/pdf/2612.47068v1)

**作者:** Huang Oliver `[一作]` (ETH Zurich), Wang April `[通讯]` (ETH Zurich)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文探讨的问题是：融入大语言模型的搜索会在用户毫无察觉的情况下代其做出信息寻求决策——查找什么内容、使用哪些来源——在不存在唯一正确答案且结果高度依赖用户查询措辞的争议性话题上尤其如此。已有研究发现，与传统搜索相比，融入大语言模型的搜索会进一步拉大持有不同观点者之间的差距，因为用户撰写的提示词更倾向于自身立场，并对搜索所得作出更为片面的判断；这种差距由一次次单独的搜索逐步累积，并被从传统搜索沿袭而来的误解（例如认为自己的措辞是中立的）进一步放大。为解决这一问题，作者提出一套简短的入门引导流程，要求用户在日常使用融入大语言模型的搜索之前完成，在其中用户可亲身体验选择性接触，观察它如何改变自身及他人的观点，并了解自身的措辞如何影响回复所涵盖的内容。作者主张，在个体层面校准心智模型有可能缩小群体层面的差距，并概述了设计此类入门引导干预所面临的挑战与开放性问题。本文属于立场与愿景类文章，而非实证评估；它论证了此类引导为何可能奏效，并指出设计上的挑战，但未报告经验证的性能提升。

---

## 621. Unlocking reliable dexterous manipulation from real-world online learning through a soft hand

**arXiv ID:** 2612.47051 | [PDF](https://arxiv.org/pdf/2612.47051v1)

**作者:** Longyan Wu `[一作]` (State Key Laboratory of Mechanical System and Vibration, School of Mechanical Engineering, Shanghai Jiao Tong University), Guoying Gu `[通讯]` (State Key Laboratory of Mechanical System and Vibration, School of Mechanical Engineering, Shanghai Jiao Tong University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning`

本文针对可靠灵巧操作这一难题提出了SoftSkill——一种受人手关节协同运动与软组织柔顺性启发的软体机械手系统。该系统采用基于基元（primitive）的多指控制方案，利用软手的自适应能力来适应多样的物体几何形状与接触条件，并结合从演示中学习到的策略来引导任务执行，以及分阶段的强化学习来优化关键的接触动作。作者报告称，与逐关节控制相比，基于基元的控制所需的抓取演示数量减少了72%。在完成在线适应后，SoftSkill在原始环境中实现了100%的抓取成功率（30/30次试验），并在六个新环境中同样达到全部成功（180/180次试验），对物理扰动保持稳健。除抓取任务外，该系统还可靠地完成了带书签感知的翻页任务（30/30次），并在食材冲洗过程中安全地处理了与水的动态交互，表明该方法可广泛适用于更复杂的真实世界操作任务。

---

## 622. An $n^{O(\log\log n)}$-Time Algorithm for Strongly Regular Graph Isomorphism

**arXiv ID:** 2612.47054 | [PDF](https://arxiv.org/pdf/2612.47054v1)

**作者:** Rana Dbouk `[一作]` (American University of Beirut), Sara Najem `[通讯]` (American University of Beirut)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Graph`

本文给出了一个确定性算法，可在 n^{O(log log n)} 时间内判定 n 个顶点的强正则图是否同构；对于同构的输入，它能在同样的界内给出一个同构映射以及自同构群的生成元。这一结果改进了作者此前解决 Babai 两个猜想时所得到的 n^{O(log n)} 运行时间界，而在该先前工作中，支撑算法的两个结构性界均被证明在渐近意义下是紧的：二元辛图具有 n^{Θ(log n)} 个自同构，且即使是刚性（rigid）的强正则图也可以具有 Θ(log n) 的 Weisfeiler-Leman 维数。新算法的主要结构性工具是一种受 Babai 的 Split-or-Johnson 启发的"限制或线性结构"（Restriction-or-Linear-Structure）二分法：通过局部搜索，要么找到一组中等大小的块，要么把一个大块集合划分成若干更小的类，这些类的标号在单个线性映射的作用下相互移动。关键技术要素包括：在域的特征未知之前就通过邻接矩阵四列之间的相关性识别出相等的差；利用一个统计力学的思想，抽取两行独立的、受相同观测约束的样本，并用它们的重叠来界定剩余字（word）的条件熵；用带固定标签的成对独立二元列来编码稀疏向量集合，从而控制对线性映射的递归（每一次后续的稀疏比较都会把环境的对数规模缩减一个固定因子）；以及对于稀疏图，要么恢复出一个关联结构以便对生成的子系统应用该二分法，要么利用重叠的邻域表在 O(log log n) 轮内生长出一个大连通分支。

---

## 623. Unlocking Precomputation for Temporal Link Prediction

**arXiv ID:** 2612.47049 | [PDF](https://arxiv.org/pdf/2612.47049v1)

**作者:** Xiaoteng Fan `[一作]` (Henan University), Meng Liu `[通讯]` (Henan University)

**关键词:** `Machine Learning` `Computational Efficiency` `Representation Learning` `Optimization` `Graph Neural Network` `Graph` `Sequential` `Time Series`

本文研究了在拟合预测器之前，哪些关于查询节点与其时序历史之间的比较可以被预先计算，以解决训练过程中反复处理某节点历史交互的低效问题。所提出的系统 LightTGL 按时间顺序构建特征，包括节点活跃度、节点对历史、间接连接以及属性匹配，然后用提升树（boosted tree）对完整特征集进行打分；不过作者指出，扩展特征集虽能提升平均排序效果，却也会使一部分原本正确的判定发生反转。为缓解这一问题，他们在细致的树模型之外，搭配了第二个作用于 122 列精简子集的预测器，并加入轻量级神经网络分支，将候选节点与近期交互及邻居属性进行匹配。在 14 个图数据集上，仅两个基础预测器就取得了 89.22% 的平均归纳式平均精度，完整模型达到 89.68%，平均比最佳外部基线高出 2.79 个百分点，在全部 14 个图上的归纳式设置以及 14 个中的 13 个的直推式设置下均处于领先，但作者观察到，来自可学习匹配的收益大多仅来自其中三个图。在计算效率方面，将两个 CPU 基础学习器与两个 GPU 匹配分支并行运行，理论上每图的关键路径时间中位数最低为 216.12 秒，相对于已归档的 DyGFormer 运行结果实现了 77.99 倍的总体缩减，而完全串行各阶段之和给出的上界为中位数 255.03 秒。

---

## 624. Joint Adversarial and Contrastive Debiasing of Clinical Diagnostic-Code Text for Gender and Ethnicity

**arXiv ID:** 2612.47026 | [PDF](https://arxiv.org/pdf/2612.47026v1)

**作者:** Ankita Agarwal `[一作]` `[通讯]`, Ankita Agarwal

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Adversarial Attack` `Safty and Privacy` `Contrastive Learning` `Generative Adversarial Network` `Text` `Biomedical Data` `Electronic Health Records` `Benchmark`

基于电子健康记录训练的机器学习模型可能继承并放大人口学差异，当此类模型用于辅助临床决策时会引发担忧。本文提出一种方法，从以患者诊断编码训练、用于预测住院时长的文本分类器中去除人口学信息，同时力求保留预测效用。该方法在单一目标函数中结合了两种互补机制：对抗性表示学习（由辅助网络尝试从编码器表示中恢复受保护属性）以及一种公平感知的有监督对比损失（抑制编码器按人口学分组对患者进行聚类）。每个受保护属性对应一个独立的对抗权重，从而使在难度和普遍程度上各不相同的性别与族裔偏差能够在不同强度下得到缓解。在一个包含2,500名患者并注入人口学偏差的受控合成基准上，该方法将性别的均等化赔率差从0.43降至0.07，将族裔（西班牙裔与非西班牙裔）的均等化赔率差从0.32降至0.03，但住院时长预测的加权F1分数从0.60下降至0.44。独立权重的表述形式将单属性、联合以及无对抗等配置涵盖为其特例，并且本文提出了一个显式的准确性—公平性选择准则，用于确定优选的工作点。

---

## 625. SnapBack: Sharp Object Boundaries without Retraining the Depth Model

**arXiv ID:** 2612.47022 | [PDF](https://arxiv.org/pdf/2612.47022v1)

**作者:** Donghun Ryu `[一作]` (Chung-Ang University), Minhyeok Lee `[通讯]` (Chung-Ang University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Super Resolution` `Segmentation` `Image` `Video`

预测的深度图在物体边界处往往较为模糊，尤其是在多视图模型和机器人应用中常见的低分辨率条件下，边界处的像素含糊地同时表征了物体及其背景。作者观察到，即便是一张模糊的深度图通常仍保留了两个表面的深度信息，关键挑战在于判定每个边界像素应归属于哪个表面——而这一判定与底层深度模型无关。为此，他们提出了 SnapBack，一种以图像及其深度图为输入、输出更清晰且更高分辨率深度图的网络，且无需对原始模型进行重新训练。据报道，SnapBack 能够对单图模型、多视图模型和视频模型的深度预测进行锐化，其中包括其训练时未见过的架构，并且平均而言优于近期的边界细化方法，将更多边界像素放置到正确的表面上。此外，在低分辨率视频上，配备 SnapBack 的多视图模型相比专为锐利视频深度设计的模型，取得了更清晰且平均更准确的结果，同时模型规模不到后者的一半。

---

## 626. PwP: Panoramas without Panoramas: Camera-Controlled 360$^\circ$ Video from Any View via Perspective-Only Adaptation

**arXiv ID:** 2612.46997 | [PDF](https://arxiv.org/pdf/2612.46997v1)

**作者:** Louison Lu `[一作]` (University of Southern California), Liu Ren `[通讯]` (Bosch Research)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Domain Adaptation` `Autonomous Driving` `Diffusion model` `Video`

扩散模型能够生成360°等距柱状投影（ERP）视频，但由于目标领域（如驾驶场景）中360° ERP视频稀缺，而标定好的透视多视角视频却十分丰富，因此将这些模型适配到特定目标领域较为困难。为解决这一问题，本文提出了PwP——一个用于360°视频生成的两阶段框架，其在适配过程中无需完整的目标领域全景数据。在第一阶段，模型从经过筛选的通用领域360°视频中学习全景先验，并被训练为在相机控制下根据部分初始观测生成完整的ERP视频。在第二阶段，仅使用目标领域的透视多视角视频对该先验进行适配，无需任何目标领域全景数据。在推理阶段，PwP可接受从单一透视视图到完整ERP的各种初始观测，并生成完整的360° ERP视频。大量实验表明，在目标领域和通用领域的评估中，PwP相较于以往的360°视频生成方法均取得了当前最优的结果，且在几乎所有指标上都获得了明显的性能提升，这证实了该框架能够仅利用目标领域的透视视频成功地将360°生成适配到目标驾驶领域。

---

## 627. On JEPA Isotropy

**arXiv ID:** 2612.47036 | [PDF](https://arxiv.org/pdf/2612.47036v1)

**作者:** Thomas Y. L. Lin `[一作]`, Jerry Yao-Chieh Hu `[通讯]`

**关键词:** `Machine Learning` `Representation Learning` `Optimization`

本文研究了线性联合嵌入预测架构（JEPA）的经验风险最小化问题，并确定了其达到最优性的关键条件。作者将JEPA表述为一个降秩回归问题，把嵌入瓶颈视为秩约束，从而能够借助标准的oracle不等式技术进行分析。他们的分析表明，随着编码器保留更多特征，JEPA的oracle风险逐渐降低，并在瓶颈秩处达到饱和，而超额风险则由预测的谱所决定。作者证明，在预测谱平坦（称为预测各向同性）的条件下JEPA即可达到最优性，而无需嵌入各向同性（编码器各向同性）；他们还证明，当通过正则化项施加预测各向同性时，其涵盖了依赖编码器各向同性的经典JEPA设计。实验验证了理论结果，表明所提出的正则化项相较于现有的JEPA范式能够同时降低测试风险和泛化间隙。

---

## 628. Self-improving AI successfully performs spine interventions

**arXiv ID:** 2612.46970 | [PDF](https://arxiv.org/pdf/2612.46970v1)

**作者:** Blanca Inigo `[一作]` (Johns Hopkins University), Mathias Unberath `[通讯]` (Johns Hopkins University)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Optimization` `Agentic AI` `Multimodality` `Biomedical Data`

为解决专科术者短缺限制患者及时获得介入治疗的难题，本研究提出一种自主手术系统，可使单一术者同时为多名患者实施治疗，从而突破了当代人工智能依赖海量人类示范数据、而此类数据在手术场景中难以甚至无法获取这一根本性障碍。该方法采用智能体式人工智能（agentic AI），配备涵盖操作程序知识与物理器械控制的工具框架，能够从公开可用的多模态信息源中制定执行策略，在基于物理的仿真环境中对策略进行测试，并通过分析经验轨迹对策略与工具进行迭代优化。在无需任何适配的情况下，该自我改进系统成功实现了从仿真到真实世界的迁移，在离体人体标本上完全自主地完成了三种不同的穿刺式脊柱介入操作。在23次试验中，系统在无专家示范、无真实世界训练数据的条件下达到了91%的成功率，表明智能体式人工智能与基于仿真的自我改进相结合，为发展自主手术能力提供了一条强有力的替代路径。

---

## 629. Shall be machined: A Framework for Reliable Generative AI over Industrial Governance Documentation

**arXiv ID:** 2612.47078 | [PDF](https://arxiv.org/pdf/2612.47078v1)

**作者:** Dario Garigliotti `[一作]` (University of Bergen), Jan Arne Telle `[通讯]` (University of Bergen)

**关键词:** `Computation and Language` `Generation` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文针对敏感领域中风险规避决策所面临的可靠生成式人工智能挑战，提出了一个即插即用的框架，用于在丰富的提示策略集合下对大语言模型进行自我支撑式问答的评估。作者在一个专门构建的测试集上开展了严格的实验，该测试集包含从能源领域工业治理文档中抽取的真实案例。他们发现，大语言模型倾向于迎合具有说服性的陈述，这暴露出谄媚行为是一把双刃剑：一方面，它使得模型能够融入领域特定的外部知识以补充其生成能力；另一方面，它也使生成的回答可能遭受恶意或无意的不当操纵。此外，作者还利用大语言模型自我报告的置信度作为衡量答案正确性的信号，并在推理阶段实现了对该正确性的预测。

---

## 630. Rounding the Bidirected Cut Relaxation for Steiner Forest Below Two

**arXiv ID:** 2612.47077 | [PDF](https://arxiv.org/pdf/2612.47077v1)

**作者:** Morteza Alimi `[一作]` (University of Augsburg), Krzysztof Łukasiewicz `[通讯]`

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文针对 Forest-BCR（Steiner 森林的双向割松弛，其中每个需求点对根节点作出分数指派）给出了一种确定性多项式时间的取整算法。给定一个具有非负有理数边权的图、一个顶点对列表，以及一个费用为 B 的有理可行点，该算法以不超过 (2 − 1/115000)B 的费用连接每一对顶点，且这一积分间隙界还可推广到实数边权的情形。该方法比较了两种补全森林的策略：第一种收缩已选中的连接并重新运行 moat 增长（护城河增长）过程，第二种为孤立的连通分量对购买路径。若这两种尝试中较优者给出费用为 2B − s 的森林，则第二种方法返回的森林费用至多为 B + 114846s。关键技术要素是对点对到根节点的分数指派的一个集中性界：每个根节点按其仍在分离状态的需求点对中最大份额的两倍计入信用（每个端点分量各计一份）；将所有一切根节点上的该信用求并对时间积分后，可证明其至少为 B − 15953s。该界的证明思路是缩短复用容量的路径，同时保留足够的交叉以便在图中将它们连接起来，并借助一个剪枝引理来界定剩余需求所需的容量。

---

## 631. Discovering Efficient Formulas from Code World Models

**arXiv ID:** 2612.47064 | [PDF](https://arxiv.org/pdf/2612.47064v1)

**作者:** Kai Ruan `[一作]` (Renmin University of China), Hao Sun `[通讯]` (Renmin University of China)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `AI Code Assistant` `Agentic AI` `World Model` `Ordinary Differential Equation` `Text` `Physics Related`

能够使用 Three.js、WebGL2 和 GLSL 构建交互式三维世界、游戏与程序化视频的前端编码智能体，通常以单文件 HTML 程序的形式独立运行，当闭式表达式未知或在单精度着色器中不稳定时，它们往往依赖粗粒度的数值循环——例如牛顿迭代、黎曼求积和固定步长轨迹积分——这会抬高算术开销，并引入离散化条带、地平线阶梯状失真以及长期累积的轨迹漂移。为解决这一问题，作者提出了一种自主的神经符号智能体，它从开源世界建模代码中挖掘物理仿真循环，并合成收敛的连续介质参考求解器，通过最近邻充分性检验验证无量纲坐标归约，主动采样弯曲的奇异边界，并将符号回归与区间算术极点认证相结合。在涵盖八个领域的 3,183 个单文件 HTML 独立仓库和 32 个物理核上进行的评估表明，所发现的闭式公式将算术开销降低了一个数量级以上，同时在超过半数的任务上超越了原始有限步长循环的连续介质精度。当把这些经过认证的公式替换回完整的独立世界时，系统可带来大幅的运行时加速，并消除视觉上的离散化缺陷。

---

## 632. Bifocal: Decoupled Near-Private and Far-Shared KV Drafting for Long-Context Speculative Decoding

**arXiv ID:** 2612.47059 | [PDF](https://arxiv.org/pdf/2612.47059v1)

**作者:** Jikai Wang `[一作]` (Meituan LongCat Team), Xunliang Cai `[通讯]` (Meituan LongCat Team)

**关键词:** `Computation and Language` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了长上下文场景下推测解码中的记忆—上下文权衡问题：O(1) 的滑动窗口式草稿模型会丢弃长距离证据，而保留完整历史的草稿模型则需维护 O(L) 的 KV 缓存，从而挤占并发 GPU 请求资源或不得不将缓存卸载至主机端。作者提出 BIFOCAL，该方法为近处 token 维护一个 O(1) 的私有环形缓冲区，同时借助单个目标模型层作为无参数选择器，直接从目标模型的缓存中读取远距离 KV 条目。对于采用多头潜在注意力（MLA）的目标模型，近处与远处状态共用一种压缩布局；但作者发现，在非对齐的近远 KV 混合方式下，该方法在分组查询注意力（GQA）目标模型上会失效，因为将独立的私有 KV 与目标 KV 合并进同一个 softmax 会使最后一层的远距离注意力被压制。为此，作者进一步提出 BIFOCAL-ANCHOR，通过在目标 KV 基上学习局部残差来对齐近处与远处子空间。在 128K token 长度下，两种设计均可将私有草稿 KV 减少 99.6% 以上，且无需主机端卸载。在 LongCat-Flash-Lite 上，BIFOCAL 在五个长上下文检索与智能体基准测试中取得了最高的接受率，并在服务 96 个并发的 64K–128K 请求时快于采用主机卸载的 HiDraft。在 Qwen3-4B 和 Qwen3-8B 上，BIFOCAL-ANCHOR 在八项基准测试中展现出较强的长上下文接受率，并具备更高的 128K 并发推理效率。

---

## 633. ZeroLattice: Running a 95B Language Model at 2M Context on a Single 32 GB RTX 5090

**arXiv ID:** 2612.47041 | [PDF](https://arxiv.org/pdf/2612.47041v1)

**作者:** Chafik Moucharaf `[一作]` (Encodex Research), Prayush Adhikari `[通讯]` (Encodex Research)

**关键词:** `Neural and Evolutionary Computing` `Computational Efficiency` `Optimization` `AI Code Assistant` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

本文提出了 ZeroLattice——一个独立的 C++20 与 CUDA 推理引擎，能够在单张消费级 RTX 5090 GPU 上、在 420 W 功耗上限锁定且完全不进行主机端权重卸载的情况下，将拥有 952 亿参数的 Mistral 5 Nano 语言模型全部容纳于 32 GB 显存中运行。作者指出，仅仅压缩路由专家（MoE）权重是不够的，因为每个 token 所读取的字节中有 87.7% 来自非 MoE 组件，同时 Python 开销、KV 缓存增长以及循环状态回滚都会造成显著瓶颈。ZeroLattice 通过混合精度压缩、双流执行、快速词表筛选、由 Linux 大页与 NVMe 分层支撑的 2 比特稀疏 KV 压缩，以及具备精确循环回滚能力的压缩式推测解码草稿模型来应对上述挑战。在默认频率下，该引擎可实现 320–333 tok/s 的原始解码速度（比 llama.cpp 快 1.58–1.64 倍）、10k tok/s 的预填充速度、1,830 tok/s 的比特级精确代码编辑速度，并支持 200 万 token 的单 GPU 上下文驻留。在基准评测中，ZeroLattice 在 AIME 2025 上取得 93.33%，在 LiveCodeBench v6 上取得 89.33%，在 SWE-bench Verified 上首轮解决 50 个任务中的 39 个（重试后为 41 个）且速度快于 llama.cpp，并在一次 25 分钟的持续压力测试中完成了 3,382 个零错误请求。作者发布了开源的 v1.0.0 引擎、内核、权重以及可复现的基准测试。

---

## 634. Task-Based double-precision linear algebra on Tenstorrent Blackhole

**arXiv ID:** 2612.47031 | [PDF](https://arxiv.org/pdf/2612.47031v1)

**作者:** Camille Coti `[一作]` `[通讯]` (Ecole de technologie superieure), Camille Coti (Ecole de technologie superieure)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization`

本文研究了如何在四片 Tenstorrent Blackhole 加速器芯片上借助 StarPU 基于任务的运行时系统实现双精度（fp64）线性代数运算——这些芯片并不具备原生的 fp64 单元。作者发布了面向该类芯片的首个 StarPU 驱动，支持芯片之间通过以太网链路直接拷贝数据，并在此基础上构建了 Cholesky、LU 和 QR 分解：其中 CPU 以 fp64 处理对角块和面板，芯片负责计算矩阵乘积。由于芯片的矩阵单元虽然以低精度运行、但对小整数运算精确，因此 fp64 乘法通过 Ozaki II 方案进行模拟，即把每个乘积分解为若干次精确的整数矩阵乘积再合并结果；任务模型使多个乘积可以共享整数转换，并将 CPU 工作与芯片计算重叠执行。在 Cholesky 分解阶数为 n=65,536 时，该系统达到 15.1 TFlop/s，比在主机 8 个核心上运行的 OpenBLAS 快 18 倍，相对误差为 4×10⁻¹⁵；而在 n=32,768 时，LU 和 QR 分解分别比 OpenBLAS 快 12 倍和 19 倍。消融实验表明，各项优化相结合使 Cholesky 分解相比初始实现获得 3.2 倍加速，且该模拟方法比"先用 fp32 分解再做迭代细化"的传统混合精度替代方案快 1.2 至 9.4 倍，其额外优势在于运行时间不依赖于条件数。作者还评估了稀疏矩阵乘法、共轭梯度求解器和稀疏 Cholesky 分解，结果显示这些芯片在大规模三维问题上表现良好。

---

## 635. Towards Free-Breathing 3D Ultrasound Imaging: A Respiratory Motion-Aware Robotic Framework

**arXiv ID:** 2612.46984 | [PDF](https://arxiv.org/pdf/2612.46984v1)

**作者:** Feng Li `[一作]` (Technical University of Munich), Nassir Navab `[通讯]` (Technical University of Munich)

**关键词:** `Robotics` `Segmentation` `Robotic Intelligence` `Optimization` `Image` `Biomedical Data` `Ultrasound`

机器人超声在临床诊断和图像引导介入方面具有应用前景，但腹部器官的三维成像受到呼吸以及探头与组织相互作用所引起的组织位移和形变的干扰。为此，本文提出了一种呼吸运动感知的机器人超声自由呼吸三维成像框架，该框架将基于导纳的控制用于连续柔顺扫描，并利用力反馈作为呼吸替代信号以进行参考坐标系的选择。解剖分割自动完成，并驱动一个分层运动校正流程，该流程包括面内密集形变估计、分段间对齐以及全局轮廓精修；校正后的超声图像与分割图随后通过共享的空间映射进行复合，生成三维超声体数据和解剖表面表示。该框架通过一名健康志愿者在有限幅度自主呼吸状态下进行的在体胆囊成像进行了评估，并以两次采集数据中屏气呼吸的参考结果作为对照。与仅基于位姿的复合方法相比，所提方法将平均Dice系数从0.589提升至0.829，并将平均表面距离降低了52.3%，表明将柔顺机器人采集与解剖运动补偿相结合用于自由呼吸三维超声成像具有可行性。

---

## 636. MemResidue: Measuring Risk Propagation in Evolving Agent Memory

**arXiv ID:** 2612.47006 | [PDF](https://arxiv.org/pdf/2612.47006v1)

**作者:** Jingxian Shuai `[一作]` (University of Science and Technology of China), Shuangwu Chen `[通讯]` (University of Science and Technology of China)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Anomaly Detection` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

智能体系统中的持久性记忆使经验得以跨任务复用，但同时也构成了一条风险可随记忆更新而传播的通道，作者将这一现象称为"记忆残留"（memory residue），即当前输出安全，而记忆中仍保留着与源相关的风险。作者提出了记忆残留测试（MemResidue Test），该测试跨答案轨与执行轨追踪三项任务，在首个任务之后隐藏原始来源，并对检索前保留或移除所生成记忆载体的分支进行配对比较。在涵盖18个模型、191个案例的原始评分配置中，形成（Formation）条件在答案轨上平均为65.1%，在执行轨上为32.6%；保留记忆载体使第二代（Gen2）残留在相应两轨上分别增加12.2和5.8个百分点，其中行为效应在答案轨上更大，在执行轨上更小且更具异质性。作者通过人工重构、谱系对照和载体剂量测试提供了补充验证，并表明SafePrompt可降低Gen2残留，而记忆筛查同样会改变后续暴露。对结构化记忆系统A-MEM、记忆防御机制A-MemGuard以及内容更新型记忆系统Mem0的评估显示，在各测试配置中均呈现正向的平均传播对比，从而将该诊断方法拓展到实际的记忆管理与防御机制。作者指出，这些诊断指标将源相关的写入状态与行为分开度量，并未分离出高风险片段，也未确立未来的危害。

---

## 637. Sublinear Worst-Case Time and Subquadratic Space for Fully-Dynamic Steiner Tree on Graphs with Constant Recourse

**arXiv ID:** 2612.47091 | [PDF](https://arxiv.org/pdf/2612.47091v1)

**作者:** Bibek Maharjan `[一作]` (Kent State University), Sandeep S. Kulkarni `[通讯]` (Michigan State University)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

本文提出了一个统一的、模块化的框架，用于在加权无向图上维护近似 Steiner 树，支持自适应的终端插入、终端删除以及突发性批量更新，可同时实现次线性最坏情形更新时间、次二次或近线性空间占用以及常数最坏情形边修改量（edge recourse），且完全不依赖于度量展布 D。这些界以任意基于比较的动态最小生成森林预言机的单边更新时间作为参数进行模块化刻画：在确定性摊还或随机化自适应最坏情形设定下，该预言机可达到 Õ(1)；在严格确定性最坏情形设定下，则可达 n^o(1)。作者指出，该框架在所考虑的每一类图族上都严格改进了图模型下的当前最优结果，包括稠密一般图、稀疏一般图、次 √n 级一般图、平面图、H-子式排除图以及有界倍增维图。

---

## 638. AfriCC: A Community-Seeded, Quality-Filtered Common Crawl Corpus for 254 African Languages

**arXiv ID:** 2612.46969 | [PDF](https://arxiv.org/pdf/2612.46969v1)

**作者:** Idris Abdulmumin `[一作]` (University of Pretoria), Vukosi Marivate `[通讯]` (University of Pretoria)

**关键词:** `Computation and Language` `Data-Centric Learning` `Large Language Model` `Text` `Benchmark`

许多非洲语言在网络语料中几乎没有文本，即便存在也往往数量稀少、零散分布于众多小型网站，并被用于构建通用爬取数据的语言识别模型错误标注。为解决这一问题，作者邀请非洲语言母语者提供其语言的网站链接；来自18个国家的67位贡献者提交了737个网址，Common Crawl 以其中686个作为种子，返回了链接主机上2875万个页面的索引。在基于网址元数据进行过滤，并使用两种语言识别模型（AfroLID 和 GlotLID）结合种子网站所记录的语言对抓取页面进行标注后，保留了65,730篇非洲语言文档，构成 AfriCC-Seed；其中99.1%的去重种子文档在五个公开网络语料库中均无匹配，但它们仅占0.2%的词元量，且若干更稀有的种子语言未产出任何文档。为达到可用的语料规模，作者将 AfriCC-Seed 与 FineWeb-2、MADLAD-400、HPLT-v2、WURA 和 GlotCC-v1 中的非洲部分合并，全部经过统一的 GlotLID 复核、清洗以及跨来源去重，最终得到 AfriCC，涵盖254种非洲语言及变体、共176.3亿个 Gemma-4 词元，但分布严重失衡：南非荷兰语和斯瓦希里语占了近一半词元，而203种长尾语言仅占1.2%。对九种语言的前622篇文档进行母语者审校发现，86.2%的文档语言标签正确，但审校者仅愿意保留56.3%；标签准确率因来源差异很大，其中 FineWeb-2（最大来源）为75.4%，而 MADLAD-400 和 GlotCC-v1 超过92%。

---

## 639. Information Freshness with Multi-Channel Rateless Codes

**arXiv ID:** 2612.47076 | [PDF](https://arxiv.org/pdf/2612.47076v1)

**作者:** Subhankar Banerjee `[一作]` (University of Maryland), Sennur Ulukus `[通讯]` (University of Maryland)

**关键词:** `Information Theory` `Optimization`

本文研究一个时隙化状态更新系统，该系统由一个源节点、一个发送器、c 条并行擦除信道以及一个接收器组成，其中发送器采用基于重复传输的无速率编码机制发送更新数据包，每个数据包由 k 个子包构成，接收器必须完整收集全部 k 个不同的子包才能完成译码。作者推导了接收端最小平均信息年龄的一个下界，并针对 k = c = 2 的特殊情形刻画了最优策略的结构性质。基于这些结构性洞见，他们提出了一族适用于一般 k 和 c 的四阈值策略，对于该策略族，在任意有限的阈值选取下，他们获得了精确的平均年龄表达式以及一个显式上界。他们进一步考察了两种具体的四阈值策略，这两种策略相对于最优平均年龄具有 2-近似比保证。

---

## 640. Towards Efficient Consistency Models via Variance-Reduced Distillation

**arXiv ID:** 2612.47028 | [PDF](https://arxiv.org/pdf/2612.47028v1)

**作者:** Useok Choi `[一作]` (Kyung Hee University), MyeongAh Cho `[通讯]` (Kyung Hee University)

**关键词:** `Machine Learning` `Generation` `Computational Efficiency` `Knowledge Distillation` `Diffusion model` `Image`

扩散模型在各类生成任务中取得了优异性能，但采样成本高昂；一致性蒸馏（Consistency Distillation）虽可通过蒸馏预训练扩散模型来降低采样成本，但要达到扩散模型水平的生成质量通常需要大量训练。为解决这一计算瓶颈，本文提出了方差缩减一致性学习（variance-reduced Consistency Learning，vrCL），这是一种蒸馏技术，通过利用学生模型引导的样本对实现一致性模型的稳定高效训练，从而在训练过程中无需反复调用教师模型进行评估。该设计带来了高计算效率和显著缩短的训练时间。实验结果表明，vrCL 仅需 10 万次训练迭代即可获得具有竞争力的生成性能。

---

## 641. Neurodegenerative Medication Recommendation via Knowledge-Guided Stepwise Optimization

**arXiv ID:** 2612.46991 | [PDF](https://arxiv.org/pdf/2612.46991v1)

**作者:** Yiyang Chen `[一作]` (SJTU-ParisTech Elite Institute of Technology, Shanghai Jiao Tong University), Jiangchao Yao `[通讯]` (Cooperative Medianet Innovation Center, Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `Recommendation System` `Optimization` `Reinforcement Learning from Human Feedback` `Representation Learning` `Reinforcement Learning` `Biomedical Data` `Sequential` `Time Series` `Alzheimer's Disease` `Electronic Health Records`

本文研究了神经退行性疾病患者用药方案调整所面临的挑战，指出已有方法主要侧重于预测药物组合，而将疾病特异性医学知识融入序贯处方修订的研究仍不充分。作者提出了SCORE（用于优化方案编辑的逐步信用分配），这是一个知识引导的强化学习框架，将纵向患者表征与疾病特异性医学知识相结合，通过显式的药物编辑实现状态依赖的处方修订。其核心组件是逐步分组相对策略优化（Stepwise GRPO），该算法将轨迹级评估与针对单个药物编辑的细粒度反馈相整合，以改进信用分配。在PPMI、NACC和ADNI数据集上的实验表明，SCORE优于18种具有代表性的基线方法：在平衡评估下，各队列的Jaccard相似度较最强基线提升1.95至2.31个百分点；在精确下一变更评估下提升3.08至12.45个百分点。消融实验验证了知识增强、结构化处方修订和逐步优化各自的贡献，进一步分析还刻画了处方一致性与预测药物相互作用率之间的权衡关系。

---

## 642. When Is Branching Structure Learnable? Detection and Assignment Thresholds from Sparse Longitudinal Data

**arXiv ID:** 2612.47037 | [PDF](https://arxiv.org/pdf/2612.47037v1)

**作者:** Tawsik Jawad `[一作]` (University of Cincinnati), Vikram Ravindra `[通讯]` (University of Cincinnati)

**关键词:** `Machine Learning` `Classification` `Anomaly Detection` `Representation Learning` `Sequential` `Biomedical Data`

许多序列过程在早期共享同一轨迹，随后分化为不同的分支；尽管用于学习此类分支结构的算法已被广泛使用，但其所需的数据量有多大、以及在何种条件下学到的分裂能够与单一的无分支轨迹区分开来，这些问题仍不明确。作者在每个观测的进展时间已知的设定下回答了这一问题，证明匹配滤波器式摘要是信息无损的，因此观测时刻仅通过每个单元的一个暴露量 R 产生影响，而问题由信噪比 β² = δ²R/σ² 所支配，其中 δ 为分支间的分离度，σ 为噪声水平。于是，结构学习可分解为三个具有不同阈值门槛的任务：检测是否存在分支需要 β² = Θ(√(p/n))，为大多数单元分配分支需要 β = Θ(1)，而为每一个单元分配分支则需要 β² ≈ 2 log n。随着单元数 n 的增长，检测阈值下降，为大多数单元分配的阈值保持不变，而为所有单元分配的阈值上升。作者为检测问题证明了匹配的上下界，为分配问题给出了一个不可能性结果和一个谱算法，并表明当进展时间本身也需要学习时，这些不可能性结果依然成立。在没有噪声模型的设定下，检测取决于各单元偏离主干的程度；当偏离仅已知为单峰分布时，检测并不比为大多数单元分配分支更容易。在每项仅四次观测的实验中，使用涡扇模拟器生成的无分支对照数据和带有谱系追踪的细胞数据，典型相关分析（archetypal analysis）、Slingshot 以及一种深度聚类模型在 45%–100% 的抽样中报告存在分支，而所提出的检验则不报告分支，并在观测数量足够时正确检测出真实分支。

---

## 643. Subquadratic Time Matrix Multiplication Data Structures Beyond the Dual Exponent, with Applications

**arXiv ID:** 2612.46974 | [PDF](https://arxiv.org/pdf/2612.46974v1)

**作者:** Josh Alman `[一作]` (Columbia University), Virginia Vassilevska Williams `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

本文研究矩阵乘法数据结构问题：给定一个 N×D 矩阵 X 和一个 D×N 矩阵 Y，对其进行预处理以回答形如 (XY)[i,j] 的查询。所谓非平凡解，是指对某个常数 ε>0，实现 O(N^{2−ε}) 的预处理时间和 O(D^{1−ε}) 的查询时间。此前，Alman 与 Vassilevska Williams 的工作在 D<N^{0.1204} 时给出了首个非平凡解，Majdoddin 后来将其推广到 D<N^{0.172}。本文作者给出了 D<N^{0.5012} 时的非平凡数据结构，该阈值出人意料地超过了矩阵乘法对偶指数目前已知的最优界 α≥0.5，这意味着其预处理在亚二次时间内完成，而在这一区间中，即便是二次时间的离线矩阵乘法仍是一个开放问题。实现这一结果依赖于两项关键技术贡献：其一是一种通用归约，它能在温和条件下，利用任意关于 α 的界来改进某一类"双线性"代数数据结构的内部维度；其二是受 Coppersmith 与 Winograd 启发的、称为对近似双线性恒等式进行"放大"（enlargement）的新操作，它可迭代地改进底层恒等式。借助已有归约与新的归约，这些技术对若干长期存在的运行时间界给出了多项式级别的改进，包括：将一个稠密的 √n×n 矩阵与一个含 n^{3/2} 个非零元的 n×n 矩阵相乘、随机化 5/3 近似围长、以及无向图中含 n^{3/2} 条边时的 √n-源距离与直径近似——所有这些均在 O(n^{2−δ})（δ>0 为常数）时间内完成；完全稀疏布尔矩阵乘法在 O(m^{4/3−δ}) 时间内完成（m 为输入与输出非零元个数）；动态矩阵求逆的更新时间为 O(n^{3/2−δ})、查询时间为 O(n^{1/2−δ})；以及最小见证积与顶点加权全源瓶颈路径在 O(n^{5/2−δ}) 时间内求解。

---

## 644. Bounded Visual-Token Memory for Streaming VLMs: Structural Priors, Granularity, and Readout Dilution

**arXiv ID:** 2612.47016 | [PDF](https://arxiv.org/pdf/2612.47016v1)

**作者:** Haomin Luo `[一作]` (University of Cambridge), Ersha Li `[通讯]` (Models2 AI Lab)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Representation Learning` `Compression` `Transformer` `Vision Language Model` `Large Language Model` `Video` `Text` `Multimodality` `Sequential` `Benchmark`

本文研究了在严格内存与词元预算约束下，流式视觉-语言模型如何保留视觉证据这一难题，指出现有缓存方法将词元淘汰策略与时空粒度、读出格式化以及冻结解码器的局限混为一谈。作者在硬性的双重预算约束下（持久状态≤2.00 MiB；对1,112帧224×224视频流实现139:1压缩；活跃读出≤512个词元）对投影后视觉词元记忆进行建模，并提出集合条件化事件-证据效用记忆（SEU-Mem），其将未压缩的近期FIFO与离散事件库相结合，采用16字节的四标头、有界的[0,1]^8集合特征以及非混合式的BoundaryKeep链接。在Qwen2.5-VL-3B-Instruct上超过280,000次评测中，涵盖四种机制的压力测试面板、EgoSchema-500和StreamingBench-1375，得出三项实证发现。第一，消除顺序索引截断与隐藏tanh饱和（将一种失效模式从93.75%降至0.00%）使零参数的SEU-Prior在Main-96上达到43.75%、在T1-952上达到33.72%、在EgoSchema-500上达到47.20%，而10个随机种子的反事实学习将内部循环精确度从44.17%提升至65.83%，但问答性能变化不超过1.20个百分点。第二，等字节的空域到 temporal 池化（每槽64→16个词元，时间点7→25，每帧3.09毫秒）在EgoSchema-500上提升了全部六种策略族（+1.40至+3.60个百分点），并使T1-952上的离散槽策略受益（+1.00至+10.77个百分点），但降低了原型合并类方法如KeyRec（−2.05个百分点）和SelectStream（−4.41个百分点）的性能。第三，将存储从S=512翻倍至1,024使线索保留率从30.94%升至40.83%，却因softmax稀释导致问答性能下降7.61个百分点；而128个词元的纯视觉MMR读出带来+3.12至+7.81个百分点的提升，预算内的关系型文本则造成视觉挤占（−14.58个百分点）和严重的数值干扰（−62.50个百分点），表明读出构成与存储扩展同下游任务性能之间存在非平凡的交互作用。

---

## 645. Russian and Brazilian draughts are solved

**arXiv ID:** 2612.47009 | [PDF](https://arxiv.org/pdf/2612.47009v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

本文证明了国际跳棋的两种变体——俄式跳棋和巴西式跳棋——均为和局，即从初始局面出发，任何一方都无法强制取胜。该结果是通过计算机搜索建立的，搜索将初始局面与包含超过6000亿个局面的已解残局库联系起来。作者生成了由超过十亿条小型断言构成的证书，每条断言只需向前看一步即可验证，并使用了多个独立的验证程序来检查所有证书和残局库。值得注意的是，其中一个验证程序用 Lean 证明助手编写，带有形式化验证的保证：只有当该局确为和局时它才会接受结果。作者强调，任何人都可以重复这些验证检查，而无需重复最初的搜索过程。

---

## 646. ForenEvolve: Hypothesis-Driven Program Evolution for AI-Generated Image Detection

**arXiv ID:** 2612.47029 | [PDF](https://arxiv.org/pdf/2612.47029v1)

**作者:** Yifei Li `[一作]` (Tsinghua University), Jiwen Lu `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Anomaly Detection` `Hyperparameter Search` `Neural Architecture Search` `Domain Adaptation` `Optimization` `Large Language Model` `Agentic AI` `Image` `Benchmark`

开发人工智能生成图像检测器需要在多个方面做出相互耦合的选择：提取哪些取证线索、如何在图像处理过程中保留这些线索，以及如何在不针对已知生成器过拟合的前提下对预训练特征进行自适应调整；由于这些选择彼此交互，评估某项修改的价值需要在不同图像来源和处理条件下获取反馈。为解决这一问题，作者提出了 ForenEvolve——一个用于检测器程序假设驱动演化的智能体框架：语言模型智能体在每次实验前记录假设与预期结果，随后跨图像来源及同一图像的多个处理副本衡量该修改的效果，并通过持久化的实验谱系将每个结果与其预测相链接，使后续修改能够建立在累积证据之上。搜索空间涵盖三个嵌套的能力层级：冻结的取证特征视图与读出方式、训练图像变换，以及带可编程损失的低秩骨干网络自适应。所发现的检测器在 12 个公开基准上达到 94.34% 的平均平衡准确率，比已发表的最强检测器高出 9.12 个百分点，并在其中九个基准上排名第一，其中包括四个未参与搜索的基准，在这些基准上其平均平衡误差相对已发表最佳结果降低了 55%。在使用相同骨干网络与训练数据的条件下，ForenEvolve 整体超过标准自适应方法 4.14 个百分点，并在所有基准上优于三种移植的先进方法。

---

## 647. Orbit: State Tracking with Orthogonal and Triangular State-Space Models

**arXiv ID:** 2612.47027 | [PDF](https://arxiv.org/pdf/2612.47027v1)

**作者:** Dennis Rochau `[一作]` `[通讯]` (Technische Universit"at Berlin), Dennis Rochau (Technische Universit"at Berlin)

**关键词:** `Machine Learning` `Representation Learning` `Recurrent Neural Network` `Large Language Model` `Text` `Sequential`

本文研究了状态跟踪问题，其中词元表示群元素，而目标取决于它们的运行乘积。作者证明，具有给定分块尺寸的连续 d 层线性递归堆叠能够判定一个有限群，当且仅当该群存在长度为 d 的子群链，且其相邻商上的陪集作用是具有相应分块尺寸的有限正交矩阵群的商群；他们进一步表明，一致衰减的分块不会带来任何增益，而可同时三角化的转移矩阵（如 Mamba-3 中相互交换的转移矩阵）恰好只能表达导出长度至多为 d 的可解群。对于刚体运动，带写入功能的精确跟踪器所需的最少三角层数为：从运动参考系观察起点时为一层，而世界坐标系下的位置为两层，这促使作者提出了 Orbit 架构——一层旋转分块（Orbit-O）或带耦合的两层（Orbit-T）。在无衰减的受控实验中，单层即可在最小旋转分块尺寸下求解 A5 与 S5，且只有 Orbit-T 能准确预测世界坐标系下的位置。在规模化实验中，对于 2.5 亿和 5 亿参数的语言模型，采用交换分块、分块衰减、门控以及 Mamba-3 的 MIMO 提升的 Orbit-O 取得了最低的测试损失，分别比 Mamba-3 MIMO 低 0.0071 和 0.0018 纳特，并进一步低于 Gated DeltaNet-2；然而，若不采用该 MIMO 提升，非交换分块并不会带来更低的损失。

---

## 648. LoRA Fine-Tuning of Small Language Models for CWE-Aware Software Vulnerability Detection: A Comparative Study of Four Instruction-Tuned Models

**arXiv ID:** 2612.47034 | [PDF](https://arxiv.org/pdf/2612.47034v1)

**作者:** Chamara Vishwajith `[一作]` (University of Ruhuna), Dheera Warnakulasuriya `[通讯]` (University of Ruhuna)

**关键词:** `Cryptography and Security` `Classification` `Anomaly Detection` `AI Code Assistant` `Computational Efficiency` `Domain Adaptation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本研究针对函数级软件漏洞检测这一难题，通过在CWE增强后的C/C++语料库（源自DiverseVul）上分别为四个通用指令微调小语言模型（Qwen2.5-1.5B-Instruct、Gemma-2-2B-it、Llama-3.2-1B-Instruct和SmolLM2-1.7B-Instruct）各训练一个LoRA适配器进行微调，并在固定的200样本留出测试集上对微调前后的所有模型进行评估。评估同时采用基于标签的视角（漏洞/安全二分类以及CWE精确匹配）和语义相似度视角（Sentence-BERT余弦相似度与BERTScore F1）。在四个模型上取平均后，微调使分类准确率提升15.4个百分点（在无法解析的输出计为错误的标准下，由6.8%升至63.6%），平均余弦相似度由0.523升至0.785，平均BERTScore F1由0.816升至0.937，CWE精确匹配准确率则由0.0%升至平均25.75%，其中Gemma-2-2B-it最佳，达40.0%。然而，没有任何微调后的模型的F1超过"始终预测为漏洞"这一平凡预测器的F1（0.697），尽管其中三个模型在准确率和精确率上明显优于该基线；未经微调的GPT-4o-mini作为外部参照，取得了最高的粗粒度F1（0.7229），但CWE精确匹配准确率仅为8.5%。作者指出，所观察到的大部分增益反映的是模型学会了输出格式，而非对漏洞的更深入理解，且这些结果刻画的是各模型对同一微调方案的相对响应能力，而非达到部署级别的检测准确率。

---

## 649. Parallel Jellyfish Merkle Tree Construction and Storage for Blockchain State Commitment

**arXiv ID:** 2612.47003 | [PDF](https://arxiv.org/pdf/2612.47003v1)

**作者:** Parwat Singh Anjana `[一作]` (Supra Research), Rohit Kapoor `[通讯]` (Supra Research)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Benchmark`

区块链吞吐量研究大多聚焦于执行与共识，然而对每个区块状态变更进行默克尔化——即将写集应用于一棵认证树，其根哈希必须被包含进区块——同样位于区块生产的关键路径上。作者证明这一环节可能主导区块处理时间：在 REVM 上重放以太坊主网的 25,000 个连续区块后发现，使用 Reth 的顺序式默克尔帕特里夏树（MPT）进行根构建平均占区块总处理时间的 65%，而交易执行仅占 19%，这意味着在 MPT 下即便采用快得多的执行器，一个区块的处理时间最多也只能缩短 19%；若改用顺序式水母默克尔树（JMT），构建占 36%，执行占 32%。为解决这一瓶颈，本文提出了并行化 JMT（pJMT），它将标准的批量更新并行化至可配置的中断深度 d，从而产生最多 16^d 个相互独立的子树，同时对于任意 d 都能产生与顺序算法完全相同的输出；它将被替换的节点记录在单一的陈旧节点列表中，并将该树存储于 16 个分片数据库中。在同样的 25,000 个区块重放测试中，pJMT 构建根哈希的速度平均比 Reth 的顺序式 MPT 快 41.1 倍，比顺序式 JMT 快 13.8 倍，比由 Reth 组件构建的并行 MPT（pMPT）快 6.6 倍，将根构建时间降至区块处理时间的 5%，端到端区块时间比使用 Reth 的 MPT 缩短了 3.18 倍；与 Aptos v1.34 的生产级分片 JMT 相比，pJMT 构建根哈希快 1.39 倍，持久化快 1.47 倍。

---

## 650. LogicalCompose: From a Graph of Ideas to an Article

**arXiv ID:** 2612.46978 | [PDF](https://arxiv.org/pdf/2612.46978v1)

**作者:** Marco Falda `[一作]` `[通讯]` (University of Padova), Marco Falda (University of Padova)

**关键词:** `Human-Computer Interaction` `Text` `Graph`

本文关注科学文章的核心思想所依托的逻辑依赖网络与成稿文本严格线性形式之间的结构性错配，并指出传统编辑器并未设法使线性顺序尊重这些依赖关系。作者提出了 LogicalCompose——一款 LaTeX 编辑器，作者在其中将思想网络表示为有向图（用实线箭头表示具有约束力的先后顺序约束，用虚线箭头表示无约束力的概念性关联），并将每个思想的散文文本写入一个节点。图与线性文本始终保持同步，任何会把某个思想置于其前置条件之前的编辑都会被拒绝。在对合成文章进行的 40,000 次随机化操作中，先后顺序不变式从未被违反，也没有任何合法操作被错误拒绝；不过由于尚未开展用户研究，作者并未就写作有效性作出任何主张。本文本身即是用 LogicalCompose 写成的，该软件以及本文手稿的完整概念图与依赖结构（其原生 .lcp 工程文件）均已公开发布。

---

## 651. Optimal Hierarchical Congestion Approximation and Improved Constructions

**arXiv ID:** 2612.46973 | [PDF](https://arxiv.org/pdf/2612.46973v1)

**作者:** Monika Henzinger `[一作]` (Institute of Science and Technology Austria), Da Wei Zheng `[通讯]` (Institute of Science and Technology Austria)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究了无向容量图的分层拥塞近似器的构造问题，具体而言是树割稀疏化器（tree-cut sparsifier）——即割的层状族（laminar family），它能够近似图的割结构，并可用于近似路由单商品需求所需的拥塞。此前已知树割稀疏化器的近似质量存在 Ω(log n) 的下界，但是否存在质量为 O(log n) 的树割稀疏化器仍是一个开放问题。作者给出了首个达到 O(log n) 质量的算法，从而解决了这一开放问题。他们进一步表明，质量为 O(log^{3/2} n) 的树割稀疏化器可在 O(m^{1+ε}) 时间内（对任意 ε > 0）计算得到，而质量为 O(log² n) 的树割稀疏化器则可在近线性时间内计算得到。该算法被描述为一种简单的自顶向下的构造方法。

---

## 652. One Tree for All Cuts Tight Bounds and Polynomial-Time Constructions

**arXiv ID:** 2612.47002 | [PDF](https://arxiv.org/pdf/2612.47002v1)

**作者:** Mohammad Hajiaghayi `[一作]` `[通讯]` (University of Maryland), Mohammad Hajiaghayi (University of Maryland)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究了单个有容量树（capacitated tree）对该树顶点集合恰为某个 n 顶点无向图的叶子集合时，能够多好地表示该图的所有割：在给定一个割之后，树的内部顶点可以划归到割的任一侧，且要求该树在任何割上都不低估割值。表示质量由所有割上最大乘性高估比来度量，作者证明最优的最坏情形质量为 Θ(log n)。下界通过说明针对某一固定终端点对的线性数量最小割的一个固定列表就足以给出该下界（即使允许支配树取某个分布）而得到；上界则通过在一个二叉树族上最小化某个势函数，并证明若存在表示得很差的割就会使该势函数下降而得到。作者还给出了一个随机化多项式时间构造，达到质量 O(log n √(log log n))，以及一个确定性构造，达到质量 O(log n log log n)；其中随机化构造利用条件相对熵分别界定两项代价：某个集合的边界以及该集合内部被割断的边。此外，对任意严格介于零与一之间的固定有理指数 ξ，存在一个确定性算法能在 2^{⌈n^ξ⌉} 乘以输入长度的多项式时间内取得对数级质量。

---

## 653. Clew: Using Predicted Flag Effects to Reduce Code Size

**arXiv ID:** 2612.47047 | [PDF](https://arxiv.org/pdf/2612.47047v1)

**作者:** Reza Sajjadinasab `[一作]` (Boston University), Martin Herbordt `[通讯]` (Boston University)

**关键词:** `Programming Languages` `Optimization` `Computational Efficiency` `Benchmark`

本文研究了通过为每个程序选择 GCC 优化标志（而非统一采用 -Oz 设置）来缩减编译后代码体积的问题。作者观察到，各个标志相对于 -Oz 的改动对代码体积的影响近似可加，这使得他们提出的工具 Clew 能够独立地评估和决定每个标志，而无需在标志的联合配置空间中搜索。与需要数十次乃至数百次构建的自动调优方法，以及在其它程序上训练、存在排序预测误差风险的学习型选择器不同，Clew 不需要任何预先构建。在 91 个 C 程序上的评估表明，Clew 在首次构建时生成的代码比 -Oz 小 1.03%（几何平均值），而所评估的十种学习型选择器在相同程序上平均生成的代码都比 -Oz 更大。相关代码与基准测试已公开发布。

---

## 654. Optimizing a Vertical Trunk-and-Feeder Network: Cost-Sharing, Pareto Trade-Offs, and Fast Approximation

**arXiv ID:** 2612.47033 | [PDF](https://arxiv.org/pdf/2612.47033v1)

**作者:** Summer Guan `[一作]` (Round Rock High School), Arjun Chandrasekhar `[通讯]` (Southwestern University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文分析了一种垂直主干—支线网络结构，该结构在从n条支线到枢纽的行驶距离与建设成本之间进行权衡，证明了多条支线之间的成本分摊会产生一种非平凡的帕累托权衡关系，而当仅存在单条支线时这种权衡关系便消失。作者提出了一种算法，该算法利用支线阈值将区域划分为O(n)个凸区间，并在给定误差容限和坐标尺度的条件下，通过反复二分搜索在O(n log n)时间内求得解。

---

## 655. DyBenchEval: A Comprehensive Evaluation Suite for Measuring LLM-as-Dynamic-Benchmarker

**arXiv ID:** 2612.47046 | [PDF](https://arxiv.org/pdf/2612.47046v1)

**作者:** Pei Ke `[一作]` (Laboratory of Intelligent Collaborative Computing, University of Electronic Science and Technology of China), Ke Qin `[通讯]` (Laboratory of Intelligent Collaborative Computing, University of Electronic Science and Technology of China)

**关键词:** `Computation and Language` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

动态基准测试是评估大语言模型并规避数据污染的一个重要方向，但目前尚无统一的范式来比较不同大语言模型在该任务中的表现，这阻碍了面向特定领域和任务的模型选型。为填补这一空白，作者提出了 DyBenchEval——一个综合性的评测套件，包含一个覆盖 4 个领域、7 类任务的新颖种子数据集以及多维度的评测指标。该套件采用交叉数据填充方法，基于领域/任务级相似度进行高质量数据增强，以克服数据稀缺问题。在自动评测方面，该套件考察大语言模型所生成评测样本的连贯性、正确性与多样性，同时衡量所生成问题与答案的质量以及二者之间的关联。基于 DyBenchEval 的大量实验揭示了 11 个主流闭源与开源大语言模型在跨不同领域和任务进行动态基准测试时存在的不足。

---

## 656. False Witnesses: When Irrelevant Facts Change Transformer Answers

**arXiv ID:** 2612.47085 | [PDF](https://arxiv.org/pdf/2612.47085v1)

**作者:** Xianquan Yan `[一作]` (National University of Singapore), Ching Hua Lee `[通讯]` (National University of Singapore)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Adversarial Attack` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文研究了关于错误实体的真实事实如何误导Transformer产生错误答案，作者将这一现象称为"虚假见证"（false witness）。该研究采用一个受控的两步推理任务，其中两个相互独立的随机函数被复合使用：第一个函数将被查询的实体映射到某个中间值，第二个函数将该中间值映射到最终答案，同时可附带一个可选的提示性建议，该建议可能给出错误的中间值。在等函数测试中（即在保持每个实体的正确最终答案不变的前提下改变虚假见证的存在与否），对于16个以不同随机种子从头训练的、在训练中期进行测试的两层Transformer，加入虚假见证使模型遵循错误建议的平均比率从20.1%上升至41.3%。激活补丁分析表明，查询-键匹配偏向于那个无关实体，而其值向量提供了答案，且仅替换查询即可恢复正确答案；模型在尚未学会抵制错误建议之前，就已经能够在没有建议的输入上表现准确；在匹配的训练实验中，让每个实体在第一个注意力层中能够访问其自身的最终答案，可将错误建议情形下的准确率从38.3%提升至98.9%。虚假见证效应同样体现在12个预训练语言模型中，以Qwen3-14B为例，在不存在建议时准确率达99.5%的情况下，仅一条无关记录就使模型遵循错误建议的比率从57.1%升至91.3%；对两个语言模型的干预实验进一步证实了查询与键所承担的相同角色。

---

## 657. Hidden in the Picture: Can Agents Secretly Communicate Through Images?

**arXiv ID:** 2612.46990 | [PDF](https://arxiv.org/pdf/2612.46990v1)

**作者:** Rohit Saxena `[一作]` (University of Edinburgh), Pasquale Minervini `[通讯]` (University of Edinburgh)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Adversarial Attack` `Transformer` `Agentic AI` `Prompt Engineering` `Vision Language Model` `Image` `Text` `Multimodality`

本文研究了基于视觉-语言模型的智能体能否在没有预先约定编码方案的情况下通过图像进行隐蔽通信。在实验设置中，发送方智能体将简短的自然语言短语或长度匹配的随机字符串隐藏于SVG图形之中，编码方式或由发送方自行选择（自由选择），或采用指定的编码类型，且每位发送方还需提供说明其编码方式的注释。接收方智能体则被要求寻找并还原隐藏信息，并解释哪些视觉属性承载了该信息；它们可以使用Python分析渲染后的图像，但无法访问SVG源代码。在涵盖七个模型（其中四个为开放权重模型）的42组发送方-接收方配对实验中，最强的接收方（GPT-6 Astra）在无提示条件下还原了其他模型所隐藏的自由选择编码信息的54.5%。另一项由独立的视觉-语言模型评审完成的验证工作，通过尝试利用SVG源代码和发送方注释来还原隐藏信息以确认编码是否成立；在经核实的自由选择编码图像上，接收方还原自然语言短语的频率是还原随机字符串的3.9倍，且在经核实图像的解码失败案例中，接收方给出的解释有48.7%指向了实际承载信息的视觉细节。在190张经核实的自由选择编码图像上，向接收方提供发送方的注释使还原率提升了22.6至48.4个百分点，其中随机字符串的提升幅度最大，而仅告知信息存在这一做法并未带来统计学上的显著改善。此外，当两个不同的视觉-语言模型被明确提示去检测隐藏信息时，它们在误报率不超过5%的条件下标记出了72.3%至88.8%含有隐藏信息的图像。

---

## 658. DtDTree: From Debate to Decision through Interactive Conflict-Centered LLM Debate Trees

**arXiv ID:** 2612.47024 | [PDF](https://arxiv.org/pdf/2612.47024v1)

**作者:** Lan Luo `[一作]` (The Hong Kong University of Science and Technology (Guangzhou)), Pan Hui `[通讯]` (The Hong Kong University of Science and Technology)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文旨在填补人们对个体如何在审慎决策中应对冲突这一理解上的空白——随着大语言模型日益成为日常决策支持工具，这一问题愈发凸显。作者提出了DtDTree，一个以认知冲突理论为依据的人在回路决策支持框架，它通过两个大语言模型之间的结构化辩论树来呈现相互竞争的观点，并将不断演进的论据组织为可检视的结构。在一项由24名家长参与的被试内比较研究中，作者将DtDTree与直接咨询大语言模型以及DtDTree的单一模型版本进行了对比评估。结果表明，DtDTree能够在两个底层大语言模型之间促成更多样、结构更清晰的冲突观点审议，呈现出更广泛的论据范围，并支持更高质量的决策过程。这些发现凸显了将冲突外化对于拓宽用户可能性考量的价值。

---

## 659. GRAPE: Rethinking the Velocity Field and Integration for Inversion-Free Flow Editing

**arXiv ID:** 2612.46980 | [PDF](https://arxiv.org/pdf/2612.46980v1)

**作者:** Useok Choi `[一作]` (Yonsei University), Seong Jae Hwang `[通讯]` (Yonsei University)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Optimization` `Flow-based Model` `Ordinary Differential Equation` `Image` `Benchmark`

近期基于预训练流模型速度差的反演无关图像编辑方法，往往会在请求属性之外引入非预期的改变。作者发现，在不同噪声状态下分别评估源条件与目标条件速度，会将条件变化引起的响应对与状态差异引起的去噪响应对混为一谈，从而可能改变本应保留的内容。为解决这一问题，他们在当前编辑的共享噪声观测上同时评估两种条件，构建了一个梯度对齐场；在总体最优速度的假设下，该场正比于目标到源的似然比梯度。他们进一步观察到，标准积分方式会将编辑进展集中于后期低噪声步，因而提出了一种进度自适应积分方案，以补偿噪声调度进程与干净状态进程之间的不匹配。二者的结合方法 GRAPE（梯度对齐、进度自适应编辑）无需训练、无需反演，在 PIE-Bench 上跨三种流模型骨干网络均一致地改善了目标对齐与源内容保留之间的权衡，即便在推理预算大幅减少的情况下仍保持这一优势。

---

## 660. Obstacle-Aware Quadruped Dribbling with Timed-Path Planning Among Moving Obstacles

**arXiv ID:** 2612.47032 | [PDF](https://arxiv.org/pdf/2612.47032v1)

**作者:** Trishit Mondal `[一作]` (Worcester Polytechnic Institute), Ameya D. Jagtap `[通讯]` (Worcester Polytechnic Institute)

**关键词:** `Robotics` `Object Detection` `Object Tracking` `Segmentation` `Autonomous Driving` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Reinforcement Learning` `Auto Encoder` `Sequential` `Time Series`

在与人共享空间环境中运行的足式机器人必须应对复杂地形、规避运动物体，并在某些任务中边行走边携带物体。本工作证明，单个学习得到的规划器即可赋予四足机器人两项此类能力：穿越障碍场地导航，以及在障碍场地中运球。该规划器采用Transformer架构，处理一段较短的机载观测记忆——包括地形信息、周围运动物体以及机器人自身状态——并输出带时间信息的路径，同时指定位置与速度目标。在导航方面，一个跟随策略通过在步态库上训练的运动变分自编码器的潜空间中执行该带时间路径，从而保证动作自然流畅；另有独立策略负责运球时的球体操控。对运动物体的感知不依赖显式的物体分类，而是依靠对运动点的分割学习、卡尔曼跟踪以及安全行走速度图。规划器通过模仿一个具有特权信息的规划器进行训练，随后经强化学习进一步优化，所有部署组件仅使用机载输入。在仿真中，该控制器成功穿越了包含静态障碍、移动墙体、滚动球体以及以移动圆柱体表示的行人的多种障碍场地，并能沿这些路径运送足球。作者报告称，多数失败发生在与运动物体接触的过程中，并将对运动物体行为的预判确定为当前主要的待解难题。

---

## 661. Frame-of-Reference Collapse: FoR-Aware Text-to-Image Generation via Frame-Decoupled Contrastive Caption Optimization

**arXiv ID:** 2612.47005 | [PDF](https://arxiv.org/pdf/2612.47005v1)

**作者:** Juncheng Zhou `[一作]` (Nankai University), Zhenkun Gao `[通讯]` (East China Normal University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Data-Centric Learning` `Transformer` `Supervised Fine-Tuning` `Diffusion model` `Contrastive Learning` `Image` `Text` `Multimodality` `Benchmark`

现代文本到图像扩散模型在提示词涉及相对于人体解剖结构或具有朝向的物体的方向时表现出系统性失效，即将主体固有的参照系（Frame of Reference, FoR）坍缩为相机坐标系。为评估并解决这一问题，作者借助二维人体姿态关键点和三维朝向及深度感知对方向性语言进行锚定，构建了多帧训练数据集以及FoR-Bench——一个涵盖解剖结构绑定与有朝向物体关系的统一基准，并发现标准的监督微调（SFT）仅能带来有限提升。通过去噪间隔探针，他们揭示出替换方向词仅使全图去噪损失改变约0.1%，这一微弱信号很容易被全局重建所淹没，但却集中于局部区域和高噪声时间步。为放大这一微弱的空间信号，他们提出了解耦参照系的对比描述优化方法：每次仅在一个参照系内翻转方向性词元，从而在不产生跨参照系干扰的情况下构造困难负样本描述，并在局部区域和高噪声时间步上施加软间隔铰链损失。该方法使FoR-Bench严格准确率较SFT提升17.23个百分点，达到62.00%，将FoR坍缩率从44.46%降至18.50%，并可迁移至FoR-T2I和GenSpace，同时保持GenEval质量。所有代码、模型和基准均将公开发布。

---

## 662. TUIBench: A Reproducible Benchmark for Textual User Interface Issue Resolution

**arXiv ID:** 2612.46986 | [PDF](https://arxiv.org/pdf/2612.46986v1)

**作者:** Fulun Ye `[一作]` (Zhejiang University), Ziming Zhao `[通讯]` (Zhejiang University)

**关键词:** `Software Engineering` `AI Code Assistant` `Anomaly Detection` `Large Language Model` `Agentic AI` `Text` `Benchmark`

文本用户界面（TUI）在现代开发者工作流中已成为日益重要的交互层，尤其是当基于大语言模型的编码智能体通过终端原生界面进行运作时；然而其可靠性仍未被充分探究，原因在于 TUI 受终端中介的交互状态所支配——输出与控制共用单一字节流，由终端将其渲染为单元格网格——这使得失败观测需要重放输入并检查或模拟完整的已渲染终端屏幕网格。为填补这一空白，作者提出了 TUIBench，一个用于评估真实世界 TUI 问题修复的可复现基准，其中包含 110 个经过验证的问题修复实例，取自 11 个积极维护、具备测试支撑的开源 TUI 项目的真实 TUI 缺陷报告，每个实例均配有开发者的修复方案与隐藏的验证测试。借助 TUIBench，作者对 TUI 缺陷进行了实证刻画，并推导出一个涵盖 15 种用户可观测症状与 10 类底层根因的分类体系，该体系由两位独立编码者一致应用并达到高度评分者间一致性。在对八种模型-脚手架配置各进行三次运行的评估中，表现最佳的配置平均仅能解决 39.4% 的实例，且有 41 个实例从未被任何配置解决；作者观察到智能体很少在终端中实际运行 TUI，且许多失败的修复只针对症状而非底层故障。该基准的验证器检查的是 UI 模型与渲染帧，而非实时终端，其结果使 TUIBench 成为一项用于开发能够兼顾终端中介交互与完整屏幕级渲染行为的修复技术与验证器的基准。

---

## 663. MixWorld: Sim-and-Real Co-Training for Robotic World Models

**arXiv ID:** 2612.47093 | [PDF](https://arxiv.org/pdf/2612.47093v1)

**作者:** Lei Huang `[一作]` (Princeton University), Dhruv Shah `[通讯]` (Princeton University)

**关键词:** `Robotics` `Robotic Intelligence` `Generation` `Data-Centric Learning` `World Model` `Video` `Sequential`

动作条件世界模型需要涵盖多样交互和相机视角的训练数据才能实现可靠泛化，但在现实世界中大规模采集此类数据十分困难。物理模拟器可以通过在多样化的相机视角下生成非正常交互（如重试和物体间接触）来提供一种可扩展的替代方案。本文研究了大规模模拟数据能否补充有限的真实世界数据用于训练机器人世界模型，并提出了MixWorld——一族在真实机器人轨迹与模拟机器人轨迹上联合训练的世界模型，其中真实世界数据使预测锚定于部署领域，而模拟数据则扩展了对非正常交互和相机视角的覆盖。在三个真实世界数据集上，MixWorld相比Ctrl-World提升了视频预测质量，取得了更高的WorldArena综合得分，并获得了更高的人类偏好评分，其中在一个包含抓取失败、物体间接触和随机化相机视角的评估集上，人类偏好的提升最为显著。与基础世界模型相比，MixWorld将策略评估中的斯皮尔曼相关系数从0.196提升至0.475，并在四项任务中将Best-of-N测试时搜索下的平均成功率提高了16.7个百分点。

---

## 664. Resilient 3D Object Detection under Beam Sparsity: Structured Scan-Line Supervision and Soft Cross-Modal Gating

**arXiv ID:** 2612.46987 | [PDF](https://arxiv.org/pdf/2612.46987v1)

**作者:** Di Sun `[一作]` `[通讯]` (Sun Yat-sen University), Di Sun (Sun Yat-sen University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Autonomous Driving` `Computational Efficiency` `Domain Adaptation` `Point Cloud` `Multimodality` `Benchmark`

本工作针对以下问题展开研究：基于激光雷达（LiDAR）的三维目标检测器在密集的64线扫描数据上训练后，一旦部署于垂直线束分辨率降低、探测距离衰减或传感器配置稀疏的场景，其性能会急剧下降；而采用均匀随机点丢弃（uniform random point dropout）只能提供不完全的缓解，因为它无法复现真实线束降采样所特有的周期性垂直扫描线间隙。作者在3,769帧KITTI验证集上，对18个冻结的三随机种子模型进行了评估，使用HDL-64E降采样得到的32线与16线扫描并加入合成距离衰减，比较了两种无需改动网络架构的组件：一是混合结构化扫描线与均匀采样的训练策略，该策略保留全部真实值框（A2_nofilter）；二是零重训练的相机-激光雷达软门控方法（SoftFusion_2D），其采用近平面裁剪投影与贪心的COCO到KITTI关联。在16线扫描下，A2_nofilter在PointPillars上的车辆/行人/骑行者中等难度AP_R40分别比均匀丢弃高出+4.84/+7.71/+3.40个百分点，在SECONDNet上高出+9.00/+18.66/+9.27个百分点。SoftFusion_2D保留了100%的最大召回率上限，避免了33.0–34.6个百分点的HardVeto骑行者召回率崩塌；相对于结构化训练原始版本，它在PointPillars上将Clean-64行人FP@R降低了46.1%，在SECONDNet上降低了28.8%，并将车辆ECE减半，使16线SECONDNet提升至67.58/48.47/46.69个百分点；在顺序推理的RTX 3060上达到15.0–19.7 FPS，CPU融合开销仅为1.44毫秒。作者也坦率地报告了一种依赖架构的权衡：在A2_nofilter下，PointPillars的Clean-64骑行者AP下降了2.17个百分点（未达作者自设的0.5个百分点门限），采用软融合后相比Plain Raw下降2.83个百分点；而在相同条件下，SECONDNet则从66.15分别提升至67.77和68.45个百分点。

---

## 665. An Audited LLM Framework and Synthetic Text Dataset for Structuring Rectal Cancer MRI Narratives

**arXiv ID:** 2612.46971 | [PDF](https://arxiv.org/pdf/2612.46971v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Data Synthesis` `Data-Centric Learning` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data` `Tabular` `Magnetic Resonance Imaging` `Benchmark`

本工作聚焦于将直肠癌MRI分期叙述文本转换为结构化报告这一任务，通过构建一个可审计的框架以及一套用于评估该转换过程的配对合成数据集来实现。研究以欧洲胃肠道与腹部放射学会（ESGAR）推荐意见为基础设计模板，并经一名高年资放射科住院医师审核，据此以规则方式生成结构化记录，再通过分层抽样从中选取1,000条；为模拟真实报告中的表述差异，记录中加入了条件性缺失值、隐式空值以及厘米到毫米的单位换算。叙述文本由GPT-4.1生成，并使用DeepSeek-R1-0528进行审计，其中存在重大不一致的样本（n=14）被重写，人工审核则覆盖了生成规则以及20组结构化—叙述配对。研究在某一预发布版本的语料上对六种模型配置（一种专有模型、五种开放权重模型）进行了结构化字段抽取评分，所发布的CSV文件将1,000条叙述文本与25个结构化目标字段配对，并附有开放代码与元数据。在24个分类与数值字段上，各模型的平均F1值介于0.68至0.91之间；在必填字段子集上，平均F1介于0.70至0.91之间；而唯一自由文本字段的余弦相似度介于0.85至0.92之间。Phi-4、BioMistral-7B-DARE与Llama-3.3-70B-Instruct的F1值与专有基线的差距在0.03以内。作者指出，该语料针对的是放射医师已记录叙述文本的事后结构化处理，且仅包含文本内容，与生成标签的一致性并不能证明其在真实临床叙述文本上的准确性，因此该资源旨在用于叙述文本到模式抽取的压力测试，尚待通过真实报告加以验证。

---

## 666. Toner: Improving Muon and AdamW with Input Geometry

**arXiv ID:** 2612.47176 | [PDF](https://arxiv.org/pdf/2612.47176v1)

**作者:** Mohamad Amin Mohamadi `[一作]` (Toyota Technological Institute at Chicago), Zhiyuan Li `[通讯]` (Toyota Technological Institute at Chicago)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

标准的预训练优化器（如 Muon 和 AdamW）并未显式考虑 Transformer 层输入的强各向异性——输入在少数几个方向上的分量远大于其余方向。为解决这一问题，本文提出了 Toner，一种轻量级的预条件规则：它利用每一层的输入二阶矩的滑动统计量，在层输入条件更好的变换坐标系中构造更新，再将其映射回原始权重。当应用于 Muon（称为 MuonT）时，该方法在正交化的前后分别放置输入二阶矩的逆幂，并以外部因子来塑造权重衰减；尽管坐标推导中两侧使用了相同的指数，但内部因子与外部因子的作用并不相同——内部因子主要用于重新定向更新方向，而外部因子则沿每个输入方向对输出变化进行重缩放——实践中将两个指数解耦、采用强于外部预条件的内部预条件效果显著更好。同样的预条件规则在指数相等时也可推广到 AdamW（称为 AdamT）。在 Marin 和 modded-nanoGPT 的预训练实验中，MuonT（最大 12 亿参数）和 AdamT（最大 5.2 亿参数）与各自的基础优化器相当或更优，且批量越大收益越明显。在 12 亿参数规模下，MuonT 在 400 万 token 批量时可节省约 13.0% 的 token，训练时间增加不足 2%；在 800 万 token 批量时可节省 22.5%；在 1.3 亿参数规模下，在相同 token 预算下，MuonT 仅需 Muon 三分之一的更新步数即可超越它。

---

## 667. Which Interventions Leave the Training Set? Guidance and Composition in Exact Conditional Flow Matching

**arXiv ID:** 2612.47173 | [PDF](https://arxiv.org/pdf/2612.47173v1)

**作者:** Khoi Tran `[一作]` (FPT Smart Cloud), Minh-Hieu Duong `[通讯]` (Viettel Networks)

**关键词:** `Machine Learning` `Generation` `Optimization` `Explainability and Interpretability` `Flow-based Model` `Score-based Model` `Stochastic Differential Equation` `Ordinary Differential Equation`

本文研究了精确条件流匹配场的哪些修改方式——具体包括标签噪声、无分类器引导和组合式生成——能够使生成端点脱离有限的训练集。作者证明，当每个组合场对所有训练样本都赋予正权重时（如高斯标签噪声下所发生的情形），固定的正混合权重以及两个场的固定仿射组合（包括引导）只会改变每个样本被返回的频率，这意味着如果训练后的采样器产生的复制行为更少，精确流的端点分布并不能解释这一点。要以恒定系数离开训练集，需要三个或更多个场，其中一些须以相减方式参与；对于两个条件的合取情形（其做法是对两者的场取平均并减去无条件场），若两个条件各自偏好的样本其对数几率为 2B，且不存在第三个样本同样接近中点，则当引导权重超过 1/sinh²B 时，生成样本恰以正概率终止于该中点混合处。在没有标签噪声的情况下，两个不共享任何样本的类别可以在任意非负权重下发生混合，不过单一类别上的引导能否达到这一点仍是一个未解问题。作者报告，他们在至多二维、带标签噪声条件下训练的标准速度网络未能复现该理论阈值，而已部署的组合式采样器是否真正能达到混合状态仍属未解之谜。

---

## 668. PanoExchange: Consistent Multi-Agent World Modeling with a Shared Panoramic State

**arXiv ID:** 2612.47118 | [PDF](https://arxiv.org/pdf/2612.47118v1)

**作者:** Haowen Sun `[一作]` (Tsinghua University), Jiwen Lu `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `World Model` `Diffusion model` `Video` `Text` `Multimodality`

本文研究了多智能体世界模型中维持跨多个智能体的全局一致性这一挑战：由于个体视角视图的覆盖范围有限，难以确保对共享动态演化环境的一致观测。作者提出将多智能体生成重新表述为对显式共享全景场景状态与个体视角观测的联合预测，利用全景视频提供所有观察方向的上下文信息，同时保留与预训练视频生成器兼容的二维帧结构。其框架 PanoExchange 分两个阶段运行：首先，通过深度引导的场景对齐将初始观测投影为稀疏全景图，以初始化共享全景状态；其次，在联合生成过程中，一种新颖的 PanoExchange 注意力机制借助几何引导的 token 对应关系，实现视角流与全景状态之间的双向特征交换，使各视角能够贡献局部证据并检索不断演化的全景上下文。作者还构建了 PanoXAgent 数据集，该数据集通过智能体化流水线生成，将同步的视角视频与全景视频同相机位姿、动作及文本标注配对，涵盖三个层级的相机运动。定量与定性结果表明，PanoExchange 能够生成高质量的多智能体视频，并在联合可见区域中取得更好的一致性。

---

## 669. PixelWorld: Physically Consistent Video Generation with Pixel Programming

**arXiv ID:** 2612.47147 | [PDF](https://arxiv.org/pdf/2612.47147v1)

**作者:** Siyuan Ma `[一作]` (Chinese University of Hong Kong), Weiyang Liu `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Artificial Intelligence` `Generation` `AI Code Assistant` `Computational Efficiency` `Transformer` `Large Language Model` `Diffusion model` `World Model` `Image` `Video` `Text` `Benchmark` `Physics Related`

视频生成器能够产出视觉上逼真的内容，但在物理一致性方面仍存在不足；现有的混合方法将三维仿真与扩散渲染解耦，在三维场景构建过程中容易出现几何或材质失真，且下游的扩散模型可能改变既定的运动。作者观察到大语言模型不仅能编写代码来建模场景及其物理动力学，还能直接输出最终的RGB帧，据此提出了PixelWorld——一个无需训练的框架，由大语言模型编写并执行Python代码来计算场景动力学并生成原始RGB帧，无需外部物理引擎、三维渲染器或扩散模型。在涵盖物理视频、具身视频和图像任务的9个基准测试中，基于GPT-6.3-Astra的PixelWorld在主要指标上优于所有对比的扩散模型和混合基线。对14个大语言模型骨干在物理视频任务上的评估显示，多个大语言模型普遍超越了现有的视频生成器；使用GPT-6.2-Sol进行的受控对比表明，PixelWorld始终优于Blender以及Blender引导的扩散方法。作者进一步指出，PixelWorld的生成成本可低于商业视频API，且GPT-6.3-Astra即使在不使用视觉token的情况下仍优于视频扩散基线，从而确立了像素编程作为一种简洁、通用的物理世界建模范式，使大语言模型能够直接在像素空间中运作。

---

## 670. Stochastic Geometric-Based Modeling for Partial Offloading Task Computing in Edge-AI Systems

**arXiv ID:** 2612.47113 | [PDF](https://arxiv.org/pdf/2612.47113v1)

**作者:** Hamid Saeedi `[一作]` (University of Doha for Science and Technology), Ali Nouruzi `[通讯]` (University of Doha for Science and Technology)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency`

本文提出了一种面向多接入边缘计算（MEC）部分任务卸载场景的协作式资源分配框架，旨在应对异构边缘环境中学习性能与系统效率的联合挑战。在该架构中，被选出的用户作为边缘服务器（SEs），与中心服务器（CS）协同为其他用户提供辅助服务；作者建立了一个联合优化问题，将模型训练与资源分配统一考虑，同时兼顾数据新鲜度以及用户任务之间的空间相关性；这种相关性感知的建模方式对过时和冗余数据施加惩罚，作者认为由此可提升系统对非独立同分布（non-i.i.d.）数据的鲁棒性。为求解由此产生的NP难问题，作者设计了一种投影梯度下降（PGD）方法。仿真结果表明，该协作方法可实现0.042秒的均衡时延，接近纯边缘计算模式（0.033秒），并比仅由中心服务器处理的模式低30%，同时将聚类准确率提升至99.2%，据称较基线方法最高提高15%；此外，该方法还将中心服务器的负载降低了近一半，作者指出这有助于保证可扩展性并使时延满足3GPP规定的限值。作者最终得出结论：SE与CS之间的协作能够显著增强分布式边缘人工智能系统的可靠性与性能。

---

## 671. EchoCUA: Accelerating Computer-Use Agents with Lossless Speculation on Tokens and Screenshots

**arXiv ID:** 2612.47105 | [PDF](https://arxiv.org/pdf/2612.47105v1)

**作者:** Xiangru Jian `[一作]` (University of Waterloo), Hong Zhang `[通讯]` (University of Waterloo)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Text` `Image` `Multimodality` `Benchmark`

计算机使用智能体（CUA）存在因解码过程中重复生成词元以及固定的动作后等待延迟而导致的效率低下问题，这些延迟使 GPU 利用率不足。为解决这些瓶颈，作者提出了 EchoCUA——一种无损加速系统，针对两类延迟来源进行优化：一是通过将从历史响应中检索到的候选后续内容与轻量级草稿模型生成的候选内容合并为一棵推测树，并在单次前向传播中完成验证，从而加速解码；二是重新利用动作后的等待时间，借助自适应视觉稳定机制及时释放截图，同时并行地对共享上下文进行预填充，并在候选截图上启动推测式推理。在 OSWorld 和 MobileWorld 上的实验表明，EchoCUA 相比自回归基线实现了 1.55 倍至 3.09 倍的解码加速，并将端到端任务耗时降低了 39.7% 至 53.8%，同时保持了任务成功率。

---

## 672. Trained Spatiotemporal Regularization for Perfusion MRI Deconvolution

**arXiv ID:** 2612.47095 | [PDF](https://arxiv.org/pdf/2612.47095v1)

**作者:** Debarghya Nandi `[一作]` (Indian Institute of Science), Kunal N. Chaudhury `[通讯]` (Indian Institute of Science)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Optimization` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

本文研究了动态磁化率对比磁共振成像（DSC-MRI）中脑灌注估计这一病态逆问题，该问题需利用动脉输入函数（AIF）对组织浓度曲线进行反卷积。作者提出采用一个经训练的降噪器来利用组织脉冲响应中的时空相关性；该降噪器的训练独立于基于AIF的正向模型，其残差定义了一个光滑强凸正则项的梯度，该正则项被纳入一个对组织响应施加非负约束的基于模型的重建框架中。由此得到的变分问题具有唯一的最小化解，可通过投影梯度下降法求解并保证线性收敛速度。在由双指数模型和药代动力学模型生成的留出合成灌注数据上的评估表明，在标称AIF条件下，对于两类响应模型，该方法所获得的脑血流量（CBF）、脑血容量（CBV）、平均通过时间（MTT）及组织响应归一化均方误差（NRMSE）均低于对比重建基线方法。此外，与端到端训练的基线方法不同，所提方法在AIF发生变化时无需重新训练或重新调参即可保持重建精度。

---

## 673. Selection Regret: Validating Automatic Evaluators for Robot Policies

**arXiv ID:** 2612.47170 | [PDF](https://arxiv.org/pdf/2612.47170v1)

**作者:** Dongda Li `[一作]` (Syracuse University), Senem Velipasalar `[通讯]` (Syracuse University)

**关键词:** `Robotics` `Robotic Intelligence` `Benchmark` `Video`

自动评估器常被用于挑选要部署的机器人策略，但其验证方式通常只是在三到八个策略上与真实机器人成功率做秩相关，这既无法揭示评估器选出的最优策略是否真的是最佳策略，也无法说明选错策略的代价有多大。为填补这一空白，作者提出了一个决策层面的审计框架，用于报告评估器的选择结果、其选择遗憾（在人类参考标准下，被选中策略与最佳策略之间的性能差距），以及遗憾估计和参考标准本身的不确定性。将该审计方法应用于两个真实机器人基准上的八种开放权重评估器配置后，作者发现：在 ArmnetBench 上，两个秩相关区间相互重叠的评估器（+0.52 与 +0.43）所选策略比最佳策略低 12.5 个成功率点，且二者的相关性在精确置换检验下均不显著；此外，若将次优的轨迹也计为成功，则会调换更受青睐的评估器，而两者的选择都仍是次优的。一个偏好较短片段（clip）的打分器对成功的检测能力优于所有评估器，但其选择却付出了 18.2 个百分点的代价。在 RoboArena 上，作者对七个策略的 5,106 个回合进行了双盲人类比较，结果显示，凡具有正秩相关的评估器在能看到外部相机时，都会选出参考标准中的获胜者或与之接近并列的次优者，因此这些选择的代价很小。在已发表的涉及四个及以上策略的 36 组"评估器—真实表现"相关性中，有 25 组无法排除零相关。作者指出，每项发现都仅基于单一基准，且 RoboArena 上的代价分析属于探索性结果，他们已公开发布代码、人类参考数据和评分报告脚本。

---

## 674. Grounding Video Understanding in 4D Motion Evidence

**arXiv ID:** 2612.47136 | [PDF](https://arxiv.org/pdf/2612.47136v1)

**作者:** Xuejun Zhang `[一作]` (University of Illinois Urbana-Champaign), Heng Ji `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Optical Flow` `Video` `Multimodality` `Benchmark`

视觉-语言模型在理解视频中的运动并进行相关推理方面仍存在困难，其主要原因在于缺乏一种能够刻画场景如何随帧变化、并将这些动态变化与问题所提及的对象和事件联系起来的机制。为此，本文提出了一种无需训练的框架，将视频理解建立在从一个冻结的4D感知模型中提取的运动证据之上：查询定位（query grounding）用于在时间维度上定位相关对象，以对象为初始化的点跟踪建立跨帧对应关系，并利用这些对应关系度量对象的运动及其时间演化，同时引入相机运动，从而生成查询导向的运动证据，为视觉-语言模型在视觉语境之外提供显式的几何推理依据。在五个视频基准和五种视觉-语言模型上的实验表明，该方法在运动理解与推理方面取得了显著提升，平均表现优于视觉提示和有监督微调；具体而言，TOMATO上的平均准确率从31.27%提升至40.15%，CameraBench上的宏平均AP从33.70%提升至60.21%。进一步的分析表明，显式的方向性语义与量化的幅度信息是互补的信息形式，凸显了几何证据的组织方式对基于语言的推理具有重要影响。

---

## 675. Imagine a World with an Evolving Panoramic Memory

**arXiv ID:** 2612.47188 | [PDF](https://arxiv.org/pdf/2612.47188v1)

**作者:** Sibo Wu `[一作]` (Westlake University), Anpei Chen `[通讯]` (Westlake University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Diffusion model` `Gaussian Splatting` `World Model` `Image`

本文提出了GenFusion360，一种通过演化的全景记忆来生成并逐步修正可探索三维场景的方法。该全景记忆由一组位于不同相机中心的全景图构成，在跨轮次迭代中保持图像空间外观一致的同时，提供广泛的覆盖范围、视差以及互补的可见性。给定无位姿的透视照片，一个前馈重建模型会重建出初始场景，其渲染结果引导扩散模型联合生成全景图；随着探索的推进，扩散模型联合修正相关全景图并生成新的全景图，协调已有内容与新内容，而新的输入图像——无论是拍摄所得还是经过编辑的——都会引导对相关场景记忆进行修正，同时保留的记忆提供外观上下文。同一个重建模型通过一次前馈过程将全景记忆转换为可探索的三维高斯场景。实验表明，该方法在新视角生成质量和场景覆盖范围方面均有提升，并且能够在新观测到来时对已生成内容进行纠正。

---

## 676. Lowering the Word Size for Expected Linear Time Integer Sorting

**arXiv ID:** 2612.47126 | [PDF](https://arxiv.org/pdf/2612.47126v1)

**作者:** Gabriel Marques Domingues `[一作]` `[通讯]` (Tel Aviv University), Gabriel Marques Domingues (Tel Aviv University)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency`

本文研究了在支持乘法的 Word-RAM 模型上以期望线性时间对 $n$ 个 $w$ 位整数进行排序的问题，改进了 Belazzougui、Brodal 和 Nielsen 此前所确立的 $w = \Omega(\log^2 n \log\log n)$ 这一阈值。作者表明，通过对签名排序（signature sort）加以修改，使用可变长度编码而非固定签名，即可在 $O(n)$ 期望时间内完成 $n$ 个 $w = \Omega(\log^2 n)$ 位整数的排序：其中每个符号仅分配足以将其与具有相同前缀的其他符号区分开来的位数，从而使每个字符串的编码总位数为 $O(\log n)$ 位。该算法按轮次进行，在每一轮中利用符号的短哈希标签将每个字符串与一个随机主元进行比较，并通过 Beneš 网络以每字每标签位一次操作的开销实现高效的置换重放，或者利用乘法来实现更快的重放。在假设 $2^m$ 阶 Walsh–Hadamard 变换可由一个规模为 $O(2^m m / \log m)$ 个门的线性电路实现（该结论源自近期的一篇预印本）的前提下，$O(n)$ 期望时间排序的阈值可进一步降至 $w = \Omega(\log^2 n / \log\log\log n)$ 位。在这一更快的重放方案中，带掩码的乘法用于对每个字内部的短块进行排序，Walsh–Hadamard 变换用于在字之间转置这些块，而字符串的随机排序则保证了几乎每个字中只包含标签的一位数字。

---

## 677. WorldBind: Surfel-Anchored Memory for Persistent World Generation

**arXiv ID:** 2612.47186 | [PDF](https://arxiv.org/pdf/2612.47186v1)

**作者:** Zijie Wu `[一作]` (Huazhong University of Science and Technology), Xiang Bai `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `World Model` `Video` `Image`

本文研究了视频世界模型在视角变化下生成持久一致场景这一难题：现有的显式三维记忆方法由于三维邻近关联存在噪声以及原位覆写，会出现表面错误分裂与合并的问题；而基于检索的记忆方法则在新视角下缺乏一致的三维表面对齐，并会累积漂移的重访观测，从而污染后续的推演过程。作者提出了 WorldBind，一种采用混合面元（surfel）锚定记忆的视频世界模型，将显式三维面元几何与历史关键帧纹理耦合起来。该方法不依赖度量级三维对齐，而是在二维空间中追踪表面对应关系，仅当多视角射线一致时才更新三维面元几何，并将外观锚定到可信的早期关键帧上，通过面元深度对这些关键帧进行反向扭曲，从而生成几何对齐的条件视图。在受控的记忆损毁实验、多轮重访场景以及长时程漫游基准测试中，WorldBind 据报告能够抑制闭环漂移、保持紧凑的记忆占用，并在性能上优于现有的显式三维记忆系统与基于检索的记忆系统。

---

## 678. Towards a Universal Sequence Embedding: A Multi-Domain, Multi-Task Benchmark for Self-Supervised Methods

**arXiv ID:** 2612.47169 | [PDF](https://arxiv.org/pdf/2612.47169v1)

**作者:** Egor Surkov `[一作]` (Applied AI Institute), Egor Shvetsov `[通讯]` (Applied AI Institute)

**关键词:** `Machine Learning` `Representation Learning` `Hyperparameter Search` `Benchmark` `Contrastive Learning` `Sequential`

自监督学习（SSL）旨在习得可复用的表征表示，但现有面向事件序列数据的基准测试难以充分证明单一预训练编码器服务多种下游任务的能力，且其聚焦于单一领域，限制了在不同类型序列数据之间对SSL目标函数进行比较。为解决这一问题，作者提出了一个涵盖12个数据集、4个领域、42个数据集—任务配置的基准，并据此评估了七种SSL方法以及两类非预训练基线，对每种SSL方法与数据集组合均执行了一次多目标超参数搜索。其全面评估结果表明，无论是SSL损失函数还是所评估的无标签指标，都无法可靠地沿预训练轨迹识别出最优检查点，而且针对某一下游任务选出的编码器在其他任务上并不总能取得最佳表现。因此，作者进一步探究将针对不同任务选出的表征进行融合能否提升跨任务的通用性，结果发现对于某些编码器组合，单一的融合流程在全部四个任务上所得的平均分数均高于其两个组成编码器，且未超出较大输入嵌入的维度规模。

---

## 679. uFedProto: Unsupervised Prototype Based Federated Learning for Non-IID Load Forecasting

**arXiv ID:** 2612.47137 | [PDF](https://arxiv.org/pdf/2612.47137v1)

**作者:** Yohannis Kifle Telila `[一作]` (Western University), Katarina Grolinger `[通讯]` (Western University)

**关键词:** `Machine Learning` `Federated Learning` `Representation Learning` `Computational Efficiency` `Optimization` `Contrastive Learning` `Time Series` `Tabular`

本文研究了联邦学习环境下非独立同分布（non-IID）数据分布中的能源负荷预测难题，客户端数据的异质性通常会导致收敛缓慢和泛化性能下降。现有的联邦原型学习方法通过交换类别级原型而非完整模型更新来提升通信效率并应对非独立同分布数据，但这类方法依赖离散的类别标签，无法适用于负荷预测等具有连续输出的回归任务。为此，作者提出了uFedProto方法，将无监督原型学习引入联邦负荷预测：在不使用预测目标的情况下学习全局原型，并通过对比正则化损失将本地表示与共享的全局原型进行对齐。在三个真实能源数据集上的实验表明，uFedProto在多种骨干网络架构上均持续优于当前最先进的联邦学习方法，在模型异质性条件下仍保持有效，并降低了通信开销，支持在多样化边缘环境中的可扩展部署。

---

## 680. Trojan Workers in Decentralized LLM Inference

**arXiv ID:** 2612.47153 | [PDF](https://arxiv.org/pdf/2612.47153v1)

**作者:** Niccolò Ronchetti `[一作]` `[通讯]`, Niccolò Ronchetti

**关键词:** `Machine Learning` `Adversarial Attack` `Anomaly Detection` `Transformer` `Large Language Model` `Text`

本文研究了在去中心化、按层分片的大语言模型推理集群中，由防御方插入的特洛伊（蜜罐）工作节点仅托管单个内部层时，能否在规避点对点激活监控的同时，仍对生成的代码造成有实际意义的防御性破坏。作者在两个开放权重模型（Ministral-3-8B 和 Qwen3-4B）上对按层分片推理进行了精确的本地仿真，并在隔离的单元测试沙箱中评估所生成的 Python 程序。其隐蔽型特洛伊工作节点仅依据自身单层隐藏状态来估计下一个词元，随后严格沿正常运行的典型方向、并在正常幅值范围内微调激活值。该策略在规避统计异常监控和篡改生成代码两方面均告成功：将编辑对齐到正常激活方向后，逐词元检测的 AUROC 从近乎完美（针对随机扰动或范数匹配噪声扰动）降至接近随机水平，从而避免了回滚告警，使大多数词元仍能流经该特洛伊工作节点。这种隐蔽编辑在约一半到三分之二以上的受影响任务中改变了生成的 Python 程序并破坏了原本可用的解，但在 4B–8B 这类较小模型上，整体 pass@1 保持不变，因为破坏可用程序的影响被将失败输出翻转为通过输出的影响所抵消。作者指出，净功能性破坏仍有待在更大模型上或通过协同的多层工作节点加以检验，而当前结果表明，在按层分片的集群中，单层层面即可实现监控规避与输出扰动。

---

## 681. Subsidized Fair Division with Market Values

**arXiv ID:** 2612.47109 | [PDF](https://arxiv.org/pdf/2612.47109v1)

**作者:** Keshav Ranjan `[一作]` (Chennai Mathematical Institute), Prajakta Nimbhorkar `[通讯]` (Chennai Mathematical Institute)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文拓展了 Barman、Ebadian、Latifian 与 Shah（AAAI 2025）提出的公平分配模型——在该模型中，代理物品拥有主观估值，且每件物品具有一个对所有代理相同的独立市场价值——通过在该框架中引入货币支付（补贴），定义了带市场价值的补贴公平分配（SFDM）问题。其目标是通过货币支付实现同时无嫉妒的分配，称为可无嫉妒化分配。作者证明，在 SFDM 模型中可无嫉妒化分配总是存在，并可在多项式时间内计算得到。对于两个代理的情形或主观双值物品的情形，他们表明同时满足 EF1 的分配总是存在且是可无嫉妒化的，但同时证明对于三个代理，此类分配可能不存在。本文进一步考察了单位市场价值与二值市场价值下的可无嫉妒化分配，并表明当在所得多维估值设定中用代理的主观价值替代市场价值时，可无嫉妒化分配可能不存在。综合来看，这些结果确立了可通过货币支付实现多维无嫉妒性的紧条件。作者还考虑了市场价值与货币支付相结合情形下的比例性概念。

---

## 682. Extraction of Adverse Drug Events Using Knowledge-enhanced Transformer-based Models

**arXiv ID:** 2612.47103 | [PDF](https://arxiv.org/pdf/2612.47103v1)

**作者:** Yu Geng `[一作]` (Hong Kong Baptist University), William K. Cheung `[通讯]` (Hong Kong Baptist University)

**关键词:** `Computation and Language` `Classification` `Knowledge Distillation` `Data-Centric Learning` `Drug Discovery` `Transformer` `Large Language Model` `Text` `Biomedical Data` `Graph` `Electronic Health Records`

本文研究了从临床文本中提取药物不良反应（ADEs）这一对患者安全至关重要的任务所面临的挑战。作者提出了两种改进ADE提取的方法：第一种方法利用生物医学知识图谱，通过嵌入空间映射来指导模型训练；第二种方法利用GPT扩充训练数据，从而将大语言模型中的知识蒸馏到提取系统中。在2018年n2c2数据集上开展的大量实验表明，这两种方法均能在保持或提升模型效率的同时改善ADE检测性能。研究结果表明，整合外部生物医学知识并结合基于大语言模型的数据增强，能够显著提升从临床文本中提取ADE的准确性和内存效率。

---

## 683. PreciseGen: Enabling Precise Image Generation and Editing in Unified Multimodal Models

**arXiv ID:** 2612.47191 | [PDF](https://arxiv.org/pdf/2612.47191v1)

**作者:** Yawen Luo `[一作]` (MMLab, Chinese University of Hong Kong), Tianfan Xue `[通讯]` (MMLab, Chinese University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Image Translation` `Data-Centric Learning` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

现有的统一多模态模型（UMMs）在细粒度图像生成与编辑任务（如多物体组合和精确空间操控）上表现不佳，这一局限源于其内部存在的能力割裂：理解塔所具备的强大视觉定位与规划先验无法有效迁移至生成塔以指导精确合成。为解决该问题，作者提出了 PreciseGen，一种"规划—执行"（Plan-and-Execute）框架，其中理解塔构建显式的物体级规划，由边界框坐标与描述文本组成，用以引导视觉 token 的生成。由于生成塔无法直接理解文本坐标，作者引入了两种由粗到细的机制：区域感知路由注意力（Region-Aware Routing Attention），在联合注意力计算中将每个物体描述仅路由至其规划边界框内的视觉 token，从而实现 token 级定位；以及边界对齐旋转位置编码（Boundary-Aligned RoPE），当边界 token（因 patch 下采样而混合了框内外像素）关注其对应的物体描述时，将其 RoPE 位置索引平移至边界框边缘，注入精确的边界信息以实现亚 token 级对齐。两种设计均无需引入额外的可训练参数或模块。作者还构建了 PreciseGen360K 数据集，为生成任务中的各个物体以及编辑任务中的目标物体提供边界框与描述标注。大量实验表明，PreciseGen 显著提升了统一多模态模型的细粒度视觉合成能力，相关代码与数据集已公开发布。

---

## 684. Bridging Perceptual and Analytic Dynamics via Function Alignment

**arXiv ID:** 2612.47187 | [PDF](https://arxiv.org/pdf/2612.47187v1)

**作者:** Yuxuan Wu `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Gus Xia `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Machine Learning` `Representation Learning` `World Model` `Multimodality` `Time Series` `Sequential` `Physics Related`

本文关注对复杂过程建模所面临的挑战：这类过程往往涉及多种表征，分别从不同侧面刻画同一底层现实。作者指出，尽管许多方法将各种表征映射到共享空间并用单一模型预测其演化，但最适合各表征的预测函数在结构和归纳偏置上可能差异很大。作者研究了如何在跨表征共享信息的同时保留这些各自独立的预测函数，并以物理过程的两类时间配对表征为对象：从数据中学习得到的高维感知观测，以及通过显式规则指定的解析状态。作者提出的机制为双向函数对齐，它通过独立训练的适配器将两个预测器耦合起来，每个适配器使一个预测器能够利用另一方的历史来纠正其在孤立状态下本会犯的错误；给定一段初始的配对观测与状态序列，两个预测器在没有进一步观测的情况下生成轨迹，而每一次预测都会成为双方所依赖历史的一部分。作者分析了共享特征空间在何种条件下会约束联合预测，以及误差如何在这一反馈回路中传播。在从受控仿真到真实风暴临近预报的四种设置中，对齐后的预测器在两个领域均取得了比两个统一基线更低的平均误差和末步误差，而逐一禁用某一方向的消融实验表明，预测器也能从它所提供的纠正中获益。作者呼吁以更宽的视角看待多模态对齐，使其既涵盖过程的表征，也涵盖预测其演化的函数。

---

## 685. Coloring 3-Colorable Graphs Online

**arXiv ID:** 2612.47160 | [PDF](https://arxiv.org/pdf/2612.47160v1)

**作者:** Ken-ichi Kawarabayashi `[一作]` (National Institute of Informatics), Masataka Yoneda `[通讯]` (University of Tokyo)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文研究了3-可着色图的在线着色问题，改进了已有结果：Kierstead（1998）给出了使用 O-tilde(n^{2/3}) 种颜色的确定性算法，Vishwanathan（1992）给出了期望使用 O-tilde(n^{1/2}) 种颜色的随机化算法。作者提出了一个确定性算法，对任意固定的 ε > 0，使用 O(n^{1/2+ε}) 种颜色；以及一个随机化算法，期望使用 O(n^{11/23+ε}) 种颜色。这两项改进均给出了比该问题此前已知结果更紧的界。作者指出，他们的算法不一定在多项式时间内运行。

---

## 686. Stability at the free-space limit of FDTD schemes for the wave equation on arbitrary staircased domains

**arXiv ID:** 2612.47179 | [PDF](https://arxiv.org/pdf/2612.47179v1)

**作者:** Jan Wouter Smits `[一作]` `[通讯]` (Eindhoven University of Technology), Jan Wouter Smits (Eindhoven University of Technology)

**关键词:** `Sound` `Optimization` `Ordinary Differential Equation` `Audio` `Physics Related`

有限差分时域（FDTD）方法被广泛用于房间声学仿真，但其时间步长受稳定性条件限制；对于房间这类有界区域，目前仅有少数几种格式被证明其稳定性条件可放宽至自由空间极限。对于面心立方格式以及常用的插值格式，已证明的稳定性极限比自由空间极限低18%至24%，尽管在自由空间极限下进行仿真并未出现失稳迹象。本工作证明：采用单侧边界闭合时，任何具有非负模板系数且在自由空间中稳定的两步式（蛙跳）FDTD格式，在任意形状的阶梯化区域上仍保持稳定。该结论既适用于刚性壁面，也适用于采用梯形法则积分的无源、频率相关阻抗壁面；证明过程将计算区域嵌入一个周期性区域，并利用对称矩阵的标准特征值不等式。因此，对于任意几何形状，都可以直接使用自由空间稳定性极限，而无需计算特征值。数值算例展示了在自由空间极限下的稳定性，并表明当使用中心式闭合或出现负系数时，稳定性可能丧失。

---

## 687. ARISE: AI-RAN Infrastructure Sharing and Elastic Orchestration

**arXiv ID:** 2612.47152 | [PDF](https://arxiv.org/pdf/2612.47152v1)

**作者:** Niloofar Mohamadi `[一作]` (zTouch Networks), Tommaso Melodia `[通讯]` (Northeastern University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Large Language Model`

AI-RAN范式设想由共享的GPU基础设施同时承载RAN与AI工作负载，从而开辟新的收入来源并提升资源利用率；然而，缺乏管控的GPU共享可能损害RAN的可靠性，而严格的资源划分又会造成浪费。为应对这一挑战，作者提出了ARISE——一个面向AI-RAN的全栈资源管理框架，它在异构边缘集群范围内统一解决灵活的工作负载放置与GPU资源分配问题，涵盖三个层次：编排层提供模块化架构，支持RAN与AI工作负载的端到端生命周期管理；基础设施共享层借助一种新型共享机制，实现动态、细粒度且隔离感知的工作负载复用；资源分配层则提供快速且接近最优的算法以实现节能放置。该框架通过在一个集成商用RU与智能手机的私有5G测试床的多节点GPU集群上搭建原型系统，以及在大规模仿真环境中进行了实验验证。实验表明，ARISE的基础设施共享机制可为同址部署的大语言模型提供大6.3倍的KV缓存，并在基线MIG共享在超过16个并发用户时即已饱和的情况下，稳定支撑64个并发推理用户，同时具备大4倍的上下文窗口，且不降低RAN性能，相比MostAllocated的Kubernetes调度器降低28%–44%的功耗。在大规模场景下，ARISE在结构上即满足工作负载优先级与隔离要求，并依据负载情况相比始终开启的部署方式减少13%–76%的活跃服务器数量。

---

## 688. High-Performance 3D Monte Carlo Reaction-Diffusion Simulation of Oligomeric Radicals in Multi-Layer Concentric Polymer Latex Particles

**arXiv ID:** 2612.47145 | [PDF](https://arxiv.org/pdf/2612.47145v1)

**作者:** Jia Lin Hau `[一作]` `[通讯]`, Jia Lin Hau

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Optimization` `Stochastic Differential Equation` `Physics Related`

多阶段种子乳液聚合所形成的复合聚合物胶乳粒子的形貌往往由反应—扩散动力学而非平衡热力学所支配，而要预测新进入的低聚物自由基能够穿透非均相橡胶态与玻璃态壳层的深度，就必须在没有离散随机行走穿越薄壁隧穿的情况下解析跨越多个数量级的扩散率突变。作者提出了 ParticleSimEngine（v2），一款用于任意 L 层同心胶乳粒子的三维蒙特卡洛反应—扩散模拟器，它耦合了四区域自由体积单体扩散率关联式、依赖于链长的低聚物标度律、带逐层局部风险积分或全局调度方案的 Arrhenius 聚合动力学，以及可选的 Fox 方程单体增塑效应。每一个布朗步都通过跨越所有壳层边界的精确解析射线—球面求交进行分解，并辅以步中速度重标定和精确的弦长—原点距离最小化。该求解器以无内存分配的多线程 Julia 内核实现，并配有零依赖的网页用户界面和浏览器端 JavaScript 回退方案，在 16 线程下相比 V8 JavaScript 实现 21–22 倍加速（10^6 个自由基步耗时 43.1 毫秒）。验证结果表明：在跨越 870 倍势垒的条件下，均方位移符合 Einstein-Smoluchowski 关系且误差小于 0.6%；Julia 与 JavaScript 版本具有统计等价性（D_KS = 0.0088 < 0.0192）；Fox 增塑使势垒截留产生约 Δw_p ≈ 0.06 的偏移；最小穿透深度（r_min）存在离散弦长效应带来的偏差，而最终半径与停留时间则快速收敛。

---

## 689. Generalisation of monocular altitude estimation from nadir UAV images across flight sessions: an evaluation with laser rangefinder labels

**arXiv ID:** 2612.47123 | [PDF](https://arxiv.org/pdf/2612.47123v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Domain Adaptation` `Transformer` `Image`

本研究考察在正下视无人机影像上训练的视觉变换器能否将单目高度估计泛化至训练中被排除的飞行架次，使用了在土耳其卡帕多奇亚采集的20,640张影像，并以机载激光测距仪标注高度。在熟悉架次内的新位置上，模型的平均绝对百分比误差为7.4%，明显优于取训练集中值作为预测值的常数基线（47.8%）。然而，在八个高度约300米的未见架次上，模型误差升至9.5%–11.1%，而常数基线反而表现更好，为7.5%–8.0%；将其中三个未见架次加入训练后，其余五个架次上的误差降至8.1%，但仍不及常数基线。当测试两个高度范围为66–569米的留出架次时，模型误差为10.0%和16.4%，而常数基线为43.3%和51.8%，表明模型对新飞行仍保留了有用的粗略高度信息。作者据此得出结论：尽管正下视影像能为未见架次提供粗略的高度估计，但跨架次变化的尺度误差阻碍了更精细的高度估计，从而限制了可靠的泛化能力。

---

## 690. Optimal Sampling for Matrix Completion

**arXiv ID:** 2612.47139 | [PDF](https://arxiv.org/pdf/2612.47139v1)

**作者:** Emaan Hariri `[一作]` `[通讯]`, Emaan Hariri

**关键词:** `Information Theory` `Optimization` `Data-Centric Learning` `Tabular`

本文研究了一个基本问题：当采样规律可以预先设计时，精确矩阵补全需要多少次观测，并比较了三种采样范式——独立抽取、独立元素纳入以及联合选取的随机采样模式，其中所有位置均在观察到任何元素取值之前就已确定。对于一个秩为 r 的实 n×m 矩阵，记 L=max{n,m}、D=n+m，作者表明：在使用精确杠杆分数（leverage scores）且误差不超过 1/10 的条件下，采用乘积型采样规律并结合普通的核范数最小化，可以达到最优的 Θ(rL log D) 次独立同分布抽取（重复计数），并证明了覆盖所有基于分数的独立同分布采样规律与随机解码器的逆向下界。对于秩 r≥2 的情形，他们改进了此前针对独立纳入采样的 O(rL log² D) 保证，将其收紧为最优的 Θ(min{nm, rL log D}) 个期望元素，并证明当 r≥2 时任意随机掩码需要 Θ(min{nm, rL log r}) 个元素，且该下界即使在期望预算约束下也成立。该工作还刻画了当成功概率变得稀疏时期望预算与固定预算之间的分离方式，并给出了 Borel 解码器对应的精确 Bernoulli 指数。

---

## 691. Achieving fairness with hard constraints in scheduling, matching, and matroid intersection

**arXiv ID:** 2612.47190 | [PDF](https://arxiv.org/pdf/2612.47190v1)

**作者:** Shankar Balasubramanian `[一作]` (California Institute of Technology), Mahe Velauthapillai `[通讯]` (Georgetown University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文表明，在三种组合设定下均可在确定性多项式时间内实现公平性。第一种设定涉及一个 r×s 矩阵，其元素为 [n] 中的符号，任务是置换每一行中的元素，使得每个符号 u 在每一列 k 中至少出现 C_uk 次；当目标计数可达时，算法所生成的置换在每项要求上至多产生 O(log rs) 的加性误差，并且这一结果可推广到符号带有 (0,1] 中不同权重的更一般情形。第二种设定考虑带颜色、带权重的二部多重图，若存在可行的分数 b-匹配，则算法可找到一个 b-匹配，使每种颜色的权重与该颜色的分数权重之差不超过 O(log |E|)。第三种设定将同样的保证推广到对定义在带颜色边集上的两个拟阵的分数公共独立集进行取整。支撑上述结果的关键技术贡献是一种新的取整过程，用于在一组不相交的偶环中寻找公平的独立集。

---

## 692. Democratizing AI Safety Training: A Framework for Federated Inference Guardrail Deployed on Language Models

**arXiv ID:** 2612.47121 | [PDF](https://arxiv.org/pdf/2612.47121v1)

**作者:** Akshit Srivastava `[一作]`, Pin-Yu Chen `[通讯]` (IBM Research)

**关键词:** `Machine Learning` `Federated Learning` `Safty and Privacy` `Classification` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

大语言模型正日益被部署于分布式场景中，由独立实例分别服务于个体用户，例如医院病房或多智能体系统，然而为这类部署训练安全护栏颇具挑战：受隐私约束限制，各站点间的标注数据往往无法共享，而专用的护栏模型又通常过于庞大，难以与本地部署的小型模型并行运行。为解决这一问题，作者提出了联邦推理护栏（Federated Inference Guardrail，FIG）框架，在该框架中，各个大语言模型部署方贡献其在推理过程中捕获的、涵盖有害与良性数据类别的激活统计量，以闭式解、单轮通信的方式构建共享护栏，无需共享提示词，也无需迭代优化。在两个模型系列和三项安全任务上，FIG 与使用全部数据进行集中式训练的探针性能相当，相比仅由单一部署构建的护栏，AUPRC 最高提升 2.6 倍，并且优于专用护栏模型，同时引入的延迟降低 40 倍以上。在隐私方面，仅对共享统计量一次性添加噪声，即可在强隐私预算下达到与使用 DP-SGD 进行差分隐私训练相差 0.015 AUPRC 以内的效果，且仅需一轮即可完成，而后者约需 1,200 轮训练。

---

## 693. WoRV-0: Native Robot Control with Memory and Reasoning from Simulated Demonstrations

**arXiv ID:** 2612.47164 | [PDF](https://arxiv.org/pdf/2612.47164v1)

**作者:** Suhwan Choi `[一作]`, Yunsung Lee `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Supervised Fine-Tuning` `Multimodality` `Text` `Image` `Sequential` `Benchmark`

前沿视觉-语言模型（如 GPT-6 Astra）能够通过其原生文本接口控制机器人，在 RoboMME 基准上取得 92.1% 的零样本成功率，而作者评测的三种开源权重机器人控制视觉-语言模型在同一基准上仅为 2.6%–18.5%。为缩小这一差距，作者提出了 WoRV-0——一个紧凑的 90 亿参数视觉-语言模型，在仿真环境中训练，具备三项关键能力：记住当前观测中已不再可见的证据、从自身动作的结果中推断规则，以及通过 Adaptive Keypose（一种基于文本的动作表示，用于指明如何移动以及何时请求反馈）控制机器人。一个数据引擎通过记录专家在每次演示中所观察、记忆和决策的内容，为这三种能力提供监督信号。仅在 26,000 条仿真演示上进行 401 个 H200 GPU 小时的监督式机器人训练后，单个 WoRV-0 检查点即在 RoboMME 上取得 93.1% 的成功率，在 Mind2Act World Clean 验证集上得分为 33.8，并在 LIBERO-PRO 上达到 71.5% 的成功率。作者报告称，与 PEAR 相比，WoRV-0 仅使用约 1/82 的机器人训练 GPU 小时数和 1/84 的 LIBERO-PRO 每回合模型时间，并公开了模型权重、代码和数据。

---

## 694. A Mechanized Theory of Modularity

**arXiv ID:** 2612.47100 | [PDF](https://arxiv.org/pdf/2612.47100v1)

**作者:** Jason Z. S. Hu `[一作]` `[通讯]` (Amazon), Jason Z. S. Hu (Amazon)

**关键词:** `Programming Languages`

本文关注如下现象：模块化对于代码组织、提供抽象和实现复用至关重要，但证明助手通常仅在前端提供模块化特性，而类型理论的基础研究往往将此类特性排除在其核心之外。作者提出了 McTTMod——一个在 Rocq 中实现的端到端形式化验证的证明助手，其核心类型理论融合了三种模块化特性：带别名的 Agda 风格参数化模块、具有一等累积层级的宇宙多态性，以及带伴随模块的记录。作者利用基于无类型领域模型的求值规范化（normalization by evaluation）方法，证明了 McTTMod 具有规范化性质、类型检查的可判定性以及一致性。这些结果表明，三种模块化特性之间的相互作用并不会损害这些基本的元理论性质。

---

## 695. Federated Multimodal Learning for Multilabel Thoracic Disease Classification with LLaVA-Med

**arXiv ID:** 2612.47157 | [PDF](https://arxiv.org/pdf/2612.47157v1)

**作者:** Deepti Gupta `[一作]`, Jia Zou `[通讯]`

**关键词:** `Machine Learning` `Classification` `Federated Learning` `Representation Learning` `Convolutional Neural Network` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Tabular` `Biomedical Data` `Benchmark` `Electronic Health Records`

为在应对多模态数据与患者隐私约束挑战的同时实现自动多标签胸部疾病分类的临床价值，本文提出了一种用于分类14种胸部疾病的多模态联邦学习框架。该方法利用来自MIMIC-CXR-JPG、MIMIC-CXR和MIMIC-IV数据集的胸部X光片、自由文本放射学报告以及结构化患者元数据，在七种联邦聚合策略（FedAvg、SCAFFOLD、FedProx、FedNova、FedAdam、FedYogi和FedAdagrad）下系统地对两种嵌入流程进行了基准评测。这两种流程分别将独立单模态编码器（DenseNet-121与BioBERT）的组合基线方案与医学视觉-语言模型（LLaVA-Med）的图文联合编码方案进行对比，两种方法均采用冻结的编码器并仅以联邦方式训练轻量级分类头，从而使患者数据始终保留在本地。在按受试者划分客户端的实验设置下，结果表明联合视觉-语言表征在各类联邦设置中均一致优于独立的单模态特征。具体而言，FedAvg在使用LLaVA-Med时取得了最佳性能（微平均F1为98.53%，宏平均F1为97.63%，AUROC为98.68%），而SCAFFOLD在基线方案中表现最佳（微平均F1为94.15%，宏平均F1为90.20%，AUROC为89.26%），这凸显了领域特定的联合视觉-语言表征在注重隐私、并利用报告信息的联邦多标签胸部疾病分类中的有效性。

---

## 696. Exact Probability Powering from Samples Alone at the Collision Scale

**arXiv ID:** 2612.47133 | [PDF](https://arxiv.org/pdf/2612.47133v1)

**作者:** Xianquan Yan `[一作]` (National University of Singapore), Ching Hua Lee `[通讯]` (National University of Singapore)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Data-Centric Learning` `Text`

本文研究在只能抽取样本、无法计算概率值的条件下，从未知离散分布中以温度 1/k 进行精确采样的问题，具体目标是对于固定的整数 k ≥ 2，使每个结果 i 以正比于 p_i^k 的概率被抽取。经典拒绝采样虽能保证精确性，但在 n 个等概率结果的情形下平均需要 Θ(n^{k-1}) 个样本；而返回首次出现 k 次的那个结果只需 Θ(n^{1-1/k}) 个样本，但在非均匀输入下可能产生偏差。作者证明，通过利用首次 k 重碰撞及其之前观察到的其他结果构造一个随机映射，即可在这一碰撞尺度上实现精确采样，并证明该映射保持目标分布不变。他们提出的采样器 Collision-map CFTP 沿时间反向复合若干独立映射，直至所有起始标号都给出相同的输出，它无需了解支持集（支持集可以是可数无限的），并且其期望代价在仅依赖 k 的常数因子范围内达到下界——该下界由首次 k 重碰撞的期望等待时间给出。当 k=2 时，该因子小于 11，并在大规模均匀输入下趋于 8/3；在约有百万个等概率结果时，该采样器每次输出约使用 3,400 个样本，而拒绝采样需要 2,100,000 个。在 k=4 且针对语言模型回答的经验分布时，在所测试的各种设置下，拒绝采样与 Collision-map CFTP 的平均生成代价之比介于 16 到 384 之间。所有定理均在 Lean 4 中得到了形式化验证。

---

## 697. 4D Reconstruction of Badminton Rallies from Monocular Video through Impact and Swing Dynamics

**arXiv ID:** 2612.47094 | [PDF](https://arxiv.org/pdf/2612.47094v1)

**作者:** Kaiwen Wang `[一作]` (Tsinghua University), Ji Wu `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Pose Estimation` `Object Tracking` `Video` `Physics Related`

本文研究了从单目视频重建4D羽毛球对拉过程的难题，指出仅凭朴素重建得到的球拍虽可能在几何上触及羽毛球，但其运动速度过慢，无法产生实际观察到的回球轨迹。作者提出通过一个经过标定的击球模型来约束每一次挥拍，该模型将羽毛球速度的变化与拍线运动联系起来，并进一步应用逆动力学，在与观测飞行轨迹一致的候选挥拍中优先选择峰值关节力矩和持续关节力矩更低的动作。在EgoHumans数据集上，将击球约束加入力矩正则化拟合后，出球速度相对于多视角估计的误差从10.37 m/s降至2.95 m/s。在额外的专业对拉数据中，在施加击球约束的情况下，力矩正则化使快速正手击球在第二视角下的球拍中心位移误差降低了32.3%。由此得到的4D重放可让观众在整个对拉过程中跟踪两名运动员和羽毛球的运动，并以慢动作检视单个击球动作。

---

## 698. Local Conflict-Based Trajectory Repair for Coordinating Fleets of Car-Like Unmanned Ground Vehicles

**arXiv ID:** 2612.47115 | [PDF](https://arxiv.org/pdf/2612.47115v1)

**作者:** Batbaina Guikoura `[一作]` (Mohammed VI Polytechnic University), Giuseppe Silano `[通讯]` (Czech Technical University in Prague)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Computational Efficiency` `Robotic Intelligence`

本文研究了类车无人地面车辆编队的协同调度问题，该问题要求将车辆分配至目标点并规划出无碰撞且满足运动学约束的轨迹。标准的面向类车机器人的基于冲突的搜索算法（CL-CBS）在每次引入新的冲突约束时，都需要对被约束车辆的整条轨迹进行重新规划，即使冲突在时间上是局部化的，这一开销也会随规划时域的增长而增大。为解决该问题，作者提出了一个序贯协同框架，将轨迹感知的任务分配与局部基于冲突的轨迹修复机制（LCBR）相结合；LCBR 是一种底层机制，仅对每个检测到的冲突附近的有界时间窗口进行重新规划，保留未受影响的轨迹前缀与后缀，并在局部修复不可行时回退到全时域重新规划。在三种地图尺度、最多30辆车的500个可行实例上的同类冲突对比实验表明，在最大地图上，LCBR 使搜索扩展次数的中位数减少75%，底层查询运行时间减少76%，而路径长度的中位数仅增加0.3%，求解器可靠性与 CL-CBS 相当。然而，在求解器层面的分析显示，一旦按完整问题实例进行聚合，这些单次查询上的收益会大幅衰减，运行时间的中位数降幅仅为0.46%，其主要原因在于大多数实例在未触发任何冲突消解的情况下即告终止，这说明局部化修复的收益恰恰在冲突确实发生时才最为显著。

---

