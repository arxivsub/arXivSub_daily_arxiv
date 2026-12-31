# arXiv Daily Summary

![Last Commit](https://img.shields.io/github/last-commit/arxivsub/arXivSub_daily_arxiv?label=Updated)
![Arxiv](https://img.shields.io/badge/arXiv-Papers-B31B1B.svg)
![Python](https://img.shields.io/badge/Powered%20By-Python-3776AB?logo=python&logoColor=white)
![Views](https://komarev.com/ghpvc/?username=arxivsub&repo=arXivSub_daily_arxiv&label=Views&color=brightgreen&style=flat)
![License](https://img.shields.io/badge/license-MIT-green)

> 最后更新时间: 2026-12-31 | 今日论文总数: 754

> 更多内容请访问 [arXivSub](https://arxivsub.comfyai.app/)

---

## 1. PPMT: A Scalable and Hardware-Aware Power Measurement Toolkit for Distributed HPC Applications

**arXiv ID:** 2612.47288 | [PDF](https://arxiv.org/pdf/2612.47288v1)

**作者:** David Goz `[一作]` (National Institute for Astrophysics), Cristina Knapic `[通讯]` (National Institute for Astrophysics)

**通讯引用:** 3056 | [OpenAlex ID](https://openalex.org/A5053765059)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Benchmark` `Physics Related`

作者发布了并行能耗测量工具包（Parallel Power Measurement Toolkit，PPMT）的首个版本，这是一个采用C++20编写并提供C语言接口的库，可通过RAPL测量CPU上用户自定义代码区域的能耗，并通过NVML测量NVIDIA GPU上的能耗。PPMT将单进程能耗测量工具包（PMT）扩展到分布式内存环境，其做法是沿硬件拓扑结构对所有MPI进程的测量结果进行聚合，并按进程、按插槽（socket）、按节点以及针对整个运行过程分别报告结果。作者刻画了CPU后端的插桩开销与测量误差，发现对于持续时间为秒量级的代码区域，二者均较小。作为一个案例研究，作者对该射电干涉成像代码RICK进行了插桩，并在Leonardo超级计算机的纯CPU分区（DCGP）和GPU加速分区（Booster）上开展了一至八个节点的强扩展性测试；PPMT为每个代码区域报告了绝对求解能耗、求解时间和平均功率，在插槽层面暴露出网格化（gridding）步骤中的负载不均衡问题，并能区分由I/O等待造成的性能下降与硬件功耗变化。结果表明，在单节点上CPU分区运行RICK更快且能耗更低，而从五个节点起，GPU分区在求解时间相当的情况下能耗低10%–25%，且性能最优的分区因内核而异并随规模变化。

---

## 2. SailDSE: Selective and Adaptive Intervention with LLMs for Hardware Design Space Exploration

**arXiv ID:** 2612.47315 | [PDF](https://arxiv.org/pdf/2612.47315v1)

**作者:** Xinhang Guo `[一作]` (University of California, Los Angeles), Zishen Wan `[通讯]` (Columbia University)

**通讯引用:** 1850 | [OpenAlex ID](https://openalex.org/A5076856438)

**关键词:** `Hardware Architecture` `Optimization` `Computational Efficiency` `Hyperparameter Search` `Transformer` `Large Language Model` `Agentic AI` `Text`

大语言模型能够指导硬件设计空间探索，但其效用在不同搜索状态下差异显著：部分调用相比继续执行数值优化几乎没有带来改进，却仍然消耗大量词元。本文所解决的挑战是：在相同评估预算下，大语言模型的指导能否以及在多大程度上提升搜索质量。为此提出了 SailDSE 框架，该框架依据观测到的搜索进展和剩余预算来调度有界的大语言模型干预：在每个检查点，它在继续数值搜索、单次大语言模型指导或有界的智能体会话之间做出选择，并在后续轮次中复用已返回的指导。在三个真实的 Timeloop 工作负载上，SailDSE 在每一项任务上都将其随时可用（anytime）质量相比贝叶斯优化提升了 47%–76%（按工作负载计），且最终设计在能耗、周期数、面积或其组合方面比贝叶斯优化的结果好 26%–39%。与近期的一种大语言模型智能体方法相比，SailDSE 在达到相近平均质量的同时将大语言模型成本降低了 43%，表明有选择性地引入大语言模型指导，能使设计空间探索优于单纯的数值搜索，同时比智能体驱动的搜索更为经济。

---

## 3. Multi-Hop Memory Propagation Attacks in Multi-Agent Systems

**arXiv ID:** 2612.47304 | [PDF](https://arxiv.org/pdf/2612.47304v1)

**作者:** Ocean Monjur `[一作]` (University of South Florida), Anshuman Chhabra `[通讯]` (University of South Florida)

**通讯引用:** 1789 | [OpenAlex ID](https://openalex.org/A5064065735)

**关键词:** `Machine Learning` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

基于协作式大语言模型智能体的多智能体系统依赖持久化记忆来跨交互保留信息，但这种共享记忆也引入了新的攻击面。作者提出了MemProp——一种单次注入的多智能体记忆传播攻击：攻击者注入一条经过优化的、包含恶意载荷的提示，该载荷可在协作智能体之间传播并最终进入目标智能体的记忆，从而绕过安全监控器等对进出系统信息进行筛查的防护机制；载荷会保持休眠状态，直至攻击者预设的触发条件将其激活，而攻击者无需直接与目标智能体交互。作者将MemProp描述为首个在多智能体场景中将跨智能体记忆传播与基于触发的载荷激活相结合的atk攻击。他们报告称，所生成的提示在不同的多智能体场景、多样的通信拓扑、不同的传播距离以及各种安全监控器或护栏机制下均能成功，并且能够零样本迁移至基于不同大语言模型构建的其他多智能体系统，从而确立了基于触发的载荷激活式记忆传播构成多智能体系统的一项现实风险。

---

## 4. Semantic-Agent: A Framework for Ontology Engineering with LLM-based Agents

**arXiv ID:** 2612.47277 | [PDF](https://arxiv.org/pdf/2612.47277v1)

**作者:** Puyu Wang `[一作]` (University of Oxford), David De Roure `[通讯]` (University of Oxford)

**通讯引用:** 14812 | [OpenAlex ID](https://openalex.org/A5059614463)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Graph` `Benchmark`

语言模型在本体工程任务（如本体探索、编辑与对齐）中已展现出良好前景，本文提出了 Semantic-Agent——一个开源框架，使语言模型智能体能够在一系列此类任务中于共享的持久化工作空间内处理本体。该框架提供了 64 个工具、一个命令行界面、预定义的工作流以及六种利用这些能力的智能体，并支持两种使用方式：一是通过对话式界面或模型上下文协议（MCP）服务器进行交互式使用，该服务器可与 Claude Code 等外部智能体工具集成，以实现人在回路的本体工程；二是非交互式模式，用于程序化调用并集成到自动化工作流中。为验证该框架，作者开发了一套自动化端到端功能测试套件，涵盖 28 项本体工程任务——从本体匹配、概念定位到变更审查与问答——并使用合成本体与小型通用本体的混合数据进行测试；在使用轻量级现成模型（Claude Haiku 5.5）的情况下，Semantic-Agent 在 139 次运行中通过了 132 次。该框架还在本体对齐评估倡议（OAEI）2026 的两个本体匹配赛道上进行了评估：在解剖学赛道上，其 F1 值达到 0.955，而 OAEI 2026 最佳系统的 F1 为 0.951；在数字人文赛道上，最佳配置在八个测试用例中取得平均 F1 为 0.81（使用现成模型）和 0.80（使用开放权重模型），而 OAEI 2026 最佳系统为 0.61。

---

## 5. Practical code-based cryptosystems with a search-to-decision reduction

**arXiv ID:** 2612.47245 | [PDF](https://arxiv.org/pdf/2612.47245v1)

**作者:** Felix Frelot `[一作]` (Université de Limoges), Gilles Zémor `[通讯]` (Université de Bordeaux)

**通讯引用:** 7301 | [OpenAlex ID](https://openalex.org/A5064676731)

**关键词:** `Cryptography and Security` `Safty and Privacy`

本工作研究了在实用的基于编码的密码系统中获得"搜索到判定"归约的难题——该归约可保证支撑 IND-CPA 安全性的判定性问题与攻击所针对的搜索性问题同样困难。Alekhnovich 密码系统具备这样的归约，但其已知变体所需的公钥加密文长度超过 15 MB，而像 HQC 这样的紧凑结构化方案在现有参数下则丧失了这一性质。作者首先提出了 Square-Noise，一个类 Alekhnovich 方案，它具有搜索到判定归约以及可证明的解密失败率，这是通过级联的 Reed-Muller/Reed-Solomon 码实现的，其结构在分析中起到了关键作用；在 NIST Level 1 下，其公钥加密文为 578 kB，约为 Classic McEliece 的两倍。其次，基于 Bombar、Couvreur 和 Debris-Alazard 近期的工作，作者给出了 HQC 的一组参数，在 NIST Level 5 下仅以百分之几的开销实现了搜索到判定归约。综合来看，这些结果表明 Alekhnovich 与 HQC 两大设计族都能在合理的实用代价下受益于搜索到判定归约。

---

## 6. PriMuS: Transductive mutual scoring on foundation-model tokens improves a per-image anomaly detector for zero-shot industrial defect localization

**arXiv ID:** 2612.47211 | [PDF](https://arxiv.org/pdf/2612.47211v1)

**作者:** Nguyen Thanh Phong `[一作]` (Van Lang University), Nguyen Thai Anh `[通讯]` (Van Lang University)

**通讯引用:** 35 | [OpenAlex ID](https://openalex.org/A5087606947)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Segmentation` `Domain Adaptation` `Computational Efficiency` `Transformer` `Image` `Benchmark`

为应对缺乏正常训练图像的新产品所面临的零样本缺陷定位难题，本研究考察了在无标注批次上进行直推式推断对单图像异常基础模型的贡献。作者提出了PriMuS（先验与组间互评分）方法，这是一种免训练方法，将两幅经批次标准化处理的图相加：一幅是已发布的AnomalyVFM检测器输出的高分辨率平铺图，另一幅是在批次内基于其token计算的互评分数。在一项预注册协议下，每种方法在设计阶段封存的两个基准数据集（MVTec AD 2和Real-IAD）上各运行一次，以类别平均的、在假正率不超过0.05范围内的逐区域重叠曲线下面积作为主要指标，结果显示PriMuS在MVTec AD 2上将该分数从仅使用检测器平铺图的0.422提升至0.500，在Real-IAD上从0.807提升至0.902，且两者的Bonferroni校正自助法置信下界均高于零；在第二个Real-IAD相机视角上的预注册复现实验也达到了其判定标准，增益为0.120。从描述性结果看，在所有已报告结果的零样本基线中，PriMuS均表现更优，其中最强基线在Real-IAD上达到0.848，而PriMuS为0.902。事后分析与描述性分析表明，大部分增益归因于互评分组件，而检测器的平铺图在Real-IAD上贡献了像素级精度，并在批次产生误导的少数情形下造成有限损失；在开发数据上，中间骨干网络层（第12层和第18层）生成的互评分图优于最终层，且互评分分支无需针对异常进行专门适配。在不使用平铺图的情况下，PriMuS仍保留了第二视角增益的87%，推理时间仅为原来的0.42倍，不过该方法需要一个批次，且当批次内重复出现相同缺陷时其性能会被削弱。

---

## 7. Win the Whole, Not Every Individual: Efficient Compression of a Multi-Agent System

**arXiv ID:** 2612.47318 | [PDF](https://arxiv.org/pdf/2612.47318v1)

**作者:** Wenxi Gan `[一作]` (City University of Hong Kong), Fenglei Fan `[通讯]` (City University of Hong Kong)

**通讯引用:** 2517 | [OpenAlex ID](https://openalex.org/A5018677035)

**关键词:** `Multiagent Systems` `Compression` `Computational Efficiency` `Optimization` `Hyperparameter Search` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

多智能体系统通过协调多个专门化的大语言模型智能体来共同实现目标，但当必须同时部署多个基础模型时，会面临严重的GPU显存瓶颈，在边缘场景下尤为突出。现有压缩技术将各个模型孤立处理，忽略了系统内不同模型之间的相互作用。本工作将系统级多智能体压缩形式化为一个带约束的离散资源分配问题，把压缩选项抽象为与模型无关的候选池，以在共享显存预算下最大化端到端任务性能。为求解这一组合式黑盒搜索问题，作者提出了CAMP——一种约束感知的多智能体压缩框架，它结合了用于零开销不可行性筛选的离线资源查找、将搜索聚焦于有希望的可行域的偏好排序代理采样器，以及通过显存感知选择的新鲜种子重评估以降低选择偏差。在一个包含十个智能体的工作流上，CAMP发现了一种混合精度配置，在数学任务上达到63.4%的准确率，优于全BF16基线（58.4%）和全INT4基线（50.4%），同时将共享部署下观测到的GPU显存占用从108.9 GiB降至57.0 GiB。作者公开了其代码与基准测试，供公众评估与使用。

---

## 8. What Clean Demonstrations Cannot Teach: Identifiability, Variance, and Contact Stability in Source-Only Bimanual Manipulation

**arXiv ID:** 2612.47340 | [PDF](https://arxiv.org/pdf/2612.47340v1)

**作者:** Shaokai Wu `[一作]` (Shanghai Jiao Tong University), Hongtao Lu `[通讯]` (Shanghai Jiao Tong University)

**通讯引用:** 11486 | [OpenAlex ID](https://openalex.org/A5102899381)

**关键词:** `Robotics` `Robotic Intelligence` `Domain Adaptation` `Knowledge Distillation` `Optimization` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Flow-based Model` `Multimodality` `Image` `Sequential` `Benchmark`

仅在洁净白色桌面演示数据上训练的视觉-语言-动作（VLA）流策略，在部署到未见过的纹理、耦合光照变化、三维杂乱以及支撑高度偏移的场景时，性能会急剧下降。作者在这一"仅源域"设定下识别出四种尚未解决的失效模式：固定的源域高度与白色桌面导致高度敏感性梯度为零、且缺乏局部立体视差信息；将改变后的视角回归到未耦合的动作目标上会使条件动作方差坍缩；跨重叠分块（chunk）的独立高斯采样会产生接缝不一致，而标准化的6D旋转坐标会对冗余的Gram-Schmidt方向施加惩罚；持续的跟踪偏差以二次方式增大接触前误差协方差。为解决这些问题，作者提出HY-VLA-Geo——一个仅使用源域的双臂流式控制框架，在保持VLM架构不变的同时，将仅训练阶段的度量三维损失与最小扰动的立体支撑高度迁移、跨桌面外观与已验证三维杂乱场景的10步欧拉轨迹蒸馏、共享噪声的跨分块对齐，以及事件触发的接触前时域切换结合起来。在包含50个任务的RoboTwin 2.0 Clean2Random基准（2,500个共享目标状态，不使用目标域演示）上，HY-VLA-Geo将成功率从对齐基线的66.40%（未对齐为60.40%）提升至79.08%，提高+12.68个百分点，聚类的95%置信区间为[+9.44, +16.24]个百分点，并在50个任务中的42个上取得改进。作者进一步利用物理SE(3)工具-球体位姿度量与共享状态的接触前重放分析发现，在全部300个状态中，采样轨迹抽样解释了43.1%的结果方差，在历史匹配的叉取任务上解释了73.6%，从而量化了随机动作采样在最终任务结果中的作用。

---

## 9. Precision-Aware Training of Binary-Weight Classifiers on Coupled-Oscillator Ising Chips

**arXiv ID:** 2612.47238 | [PDF](https://arxiv.org/pdf/2612.47238v1)

**作者:** Ruihong Yin `[一作]` (University of Minnesota), Chris H. Kim `[通讯]` (University of Minnesota)

**通讯引用:** 9576 | [OpenAlex ID](https://openalex.org/A5043025421)

**关键词:** `Emerging Technologies` `Classification` `Computational Efficiency` `Optimization` `Image` `Physics Related`

耦合振荡器伊辛芯片的固有二次能量作用于±1自旋，可直接映射为二值权重模型的平方误差训练，PrecIsing片上训练系统正是利用了这一特性，将一颗台积电28纳米CMOS耦合振荡器伊辛芯片与FPGA相结合，用于训练含45个权重的二值线性分类器。核心挑战在于系数精度：该芯片每个系数仅支持29个整数等级，而由数据推导出的相关性幅值可达数百，导致最近舍入将大多数耦合权重压缩为±1，从而损害精度。为此，FPGA在片上随机抽取训练子集、计算特征相关性，并采用无乘法器的随机舍入，使每个缩放后的系数在期望意义上得以保留，同时通过跨模型的集成投票降低舍入引入的方差。在两项MNIST数字对任务（3对5、4对9）的留出图像上，96个芯片训练模型与软件直通估计器（STE）训练的精度差距在0.8个百分点以内，且在预提取特征加载后，训练速度提升900倍以上，能耗比六核CPU上的STE低五个数量级。

---

## 10. Executable guideline graphs improve large language model decision making in acute myeloid leukaemia

**arXiv ID:** 2612.47207 | [PDF](https://arxiv.org/pdf/2612.47207v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Recommendation System` `Explainability and Interpretability` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Biomedical Data` `Benchmark`

本研究评估了大语言模型如何将临床知识转化为急性髓系白血病的具体病例评估与管理建议，以及可执行的指南支持能否提升这种"知识到行动"的忠实度。作者构建了AMLbench——一个包含165道题目的、以指南为依据的基准测试集，以及Guideline2Action——一种将临床发现、决策规则和行动相分离的可执行指南工具。研究在五种工作流下考察了七种大语言模型，其中包括检索增强生成（RAG）和两种Guideline2Action增强条件，并采用声明层面的评分方式，区分知识性、临床评估性、管理性和安全性声明。在106个推理病例中，Guideline2Action增强生成的声明覆盖率为70.6%，而未增强生成为50.2%，RAG为60.6%；Guideline2Action增强验证的覆盖率为67.7%，而自我验证为50.5%。管理类声明的覆盖率最低（常规病例为64.2%，复杂病例为38.9%）。在使用专家标注的输入时，89.8%的参考声明得到覆盖，而由模型生成的输入则达到72.3%的标准层面一致性，且部分与参考一致的图结构输出在最终答案中被遗漏。作者得出结论：要从临床知识可靠地转化为管理建议，需同时关注工具的执行以及对其输出的下游使用，并且这些发现值得在独立的临床环境中进一步验证。

---

## 11. CrashBoxNet and CrashBoxSim: A Neural Full-Field Surrogate and an Open Dataset for Progressive Crushing

**arXiv ID:** 2612.47239 | [PDF](https://arxiv.org/pdf/2612.47239v1)

**作者:** R. Sala `[一作]` `[通讯]`, R. Sala

**关键词:** `Machine Learning` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Time Series` `Sequential` `Benchmark` `Physics Related`

本研究针对轴向压溃作用下瞬态动态结构响应的资源高效表征难题——非线性变形、渐进折叠与接触使全场代理建模困难且尚属开放问题，同时可负担的开放数据集稀缺——提出了CrashBoxSim，这是一个开放的仿真模型与全场数据集，刻画薄壁铝管的渐进轴向压溃过程，基于开源求解器OpenRadioss构建，每个算例可在数分钟内完成计算；其参数设置依据已发表的Langseth–Hopperstad实验的部分试件进行标定，并用其余留出的试验加以验证。该数据集包含193种设计方案（壁厚与冲击速度各异）的位移、应力和等效塑性应变的压溃时程轨迹。作为轻量级基线，作者提出了CrashBoxNet——一种采用Transolver物理注意力骨干的紧凑Transformer，可在单块消费级GPU上于两小时内完成训练，预测上述物理场随响应历史的演化；作者研究了两种变体：一种采用时空解码器，另一种的输出读出强制满足塑性应变的单调性。与CrashBoxNet进行对比的参考结果包括另外两种神经代理模型（PhysicsNeMo GeoTransolver和DeepONet）以及一种经典降阶模型，结果表明代理模型的性能评估高度依赖于所采用的评价准则、统计量以及所选设计方案，且仅终态场准确并不能保证轨迹在物理上的一致性。仿真模型、数据集、评估器和基线模型均以归档记录形式在开放许可下发布，可用于全场代理模型的基准测试。

---

## 12. Contextual Probability from Semantic Minimality: Exact Information Costs in Decision Making

**arXiv ID:** 2612.47203 | [PDF](https://arxiv.org/pdf/2612.47203v1)

**作者:** Song-Ju Kim `[一作]` `[通讯]` (SOBIN Institute LLC), Song-Ju Kim (SOBIN Institute LLC)

**关键词:** `Artificial Intelligence` `Representation Learning` `Computational Efficiency` `Physics Related`

本文研究了语义最小性要求如何制约决策系统的概率表征，采用了一种共享资源的决策模型，其中不同的制备过程可以具有相同的操作意义。作者将用于高效决策的"拔河"（TOW）原则的相对得分结构与广义非语境性和信息论相结合，推导出两个精确的信息代价函数，用以量化经典表征为再现决策统计量而必须保留多少制备信息。他们表明，保持操作等价性可能会迫使经典表征保留关于某一制备轴的信息，而在符号随机化之后，所有允许的读出操作都无法探测到该信息；他们并精确确定了放松测量等价性在多大程度上能够降低这一代价。一种基于奖励驱动的学习协议展示了这种表征障碍如何通过适应过程而产生，而一个物理实现方案则说明了如何在不改变决策统计量的情况下消除冗余区分。这些发现确立了语义最小性作为理解语境化概率的一项定量原则，并为设计在共享表征中整合多重语境的信息高效系统提供了理论基础。

---

## 13. Spacetimer: Space-Time Video Reshooting from Correspondence Alone

**arXiv ID:** 2612.47338 | [PDF](https://arxiv.org/pdf/2612.47338v1)

**作者:** Denis Rozumny `[一作]` (Meta Reality Labs), Peter Kontschieder `[通讯]` (Meta Reality Labs)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Depth Estimation` `Transformer` `Optical Flow` `Video` `Image`

现有视频模型能够沿新的相机路径重拍视频，却无法同时改变每个输出帧的时间内容。本文提出了 Spacetimer，该系统可沿新的相机路径并按用户指定的时间映射对视频进行重拍，从而实现子弹时间、慢动作和时间倒放等效果。由于训练需要同一场景的多视角、多时刻视频数据，而这类数据无法从单目视频中获取，作者设计了一种自监督策略：以两个运动裁剪窗口作为同步相机、并对其中一个裁剪窗口在不同时刻重新索引，从而从普通单目视频中生成伪真值，并引入小范围多视角视频以提供视差。该模型无需显式的相机或时间输入：一段包含所需帧的锚定视频用于设定时间映射，而由估计深度导出的 token 位置则编码了相机轨迹。在留出的合成与真实多视角真值数据上，Spacetimer 的表现达到或超过了所有已发表的方法。在无需任何重新训练的情况下，它还能将视频转换为立体视频，效果优于所有对比方法，并能对手持视频进行稳定处理，抖动小于全帧式稳定方法。

---

## 14. LLM Extractor Errors Are Not Random: Protagonist Bias in Knowledge Graph Extraction

**arXiv ID:** 2612.47326 | [PDF](https://arxiv.org/pdf/2612.47326v1)

**作者:** Yuefei Chen `[一作]` (Rutgers University), Ruixiang Tang `[通讯]` (Rutgers University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Graph` `Biomedical Data` `Benchmark`

大语言模型被广泛用于从科学文献中构建知识图谱，但由此得到的实体—关系图谱仍不完整且不准确，而采样、投票等常用补救方法隐含地将抽取错误视为独立噪声。作者通过跨语料库的错误分析、反事实实验和机制分析表明，抽取错误实际上具有结构性：与文档支撑实体之间的关系，其抽取效果系统性地差于涉及该文档中提及次数最多实体（作者称之为"主角"）的关系。这一偏差可追溯至实体在文档中的角色——包括其标题身份、提及频次和上下文——该角色既决定了模型是否为其建立关系，也影响模型的置信度，从而使基于频次或置信度的筛选强化了这一偏差。为解决此问题，作者提出将关系提议与关系选择相分离：由一个证据锚定的抽取器逐句重读每篇文档以提议候选关系，再由一个选择器仅保留有局部证据支持的关系。在BioRED基准上，该方法使Qwen3.5-27B的F1值较标准微调提升0.07，并将支撑实体的精确率从0.54提高到0.68。作者认为，由于这些错误遵循各实体的文档角色而非随机产生，因此是可预测并可针对性处理的，抽取错误应被视为文档结构的可预测产物，而非需要通过平均化消除的噪声。

---

## 15. Sketched Influence Is Damped Influence Plus Sketch Noise: What Averaging Projections Can and Cannot Fix

**arXiv ID:** 2612.47336 | [PDF](https://arxiv.org/pdf/2612.47336v1)

**作者:** Agastya Seth `[一作]` (Independent Researcher), Yash Tomar `[通讯]` (Independent Researcher)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Computational Efficiency` `Data-Centric Learning` `Convolutional Neural Network` `Transformer` `Large Language Model` `Text` `Image`

本文研究了诸如TRAK、LoGra和TrackStar等训练数据归因方法，这些方法通过随机投影压缩逐样本梯度，随后对曲率矩阵求逆，并试图将投影对影响分数的影响分解为阻尼偏移与草图噪声两部分，进而检验对同一模型的投影取平均能在多大程度上恢复真实结果。作者发现，在LoGra的规模与岭参数下采用64×64的Kronecker投影时，所测量的迹ρ（即每个草图坐标上投影曲率的有效维度）在Pythia-14M至160M各模块上的中位数为0.589–0.799，表明投影提供了可观的有效阻尼；然而双侧草图并不服从稠密阻尼定律，尽管在零岭参数下Kronecker积曲率可精确分解，其阻尼的标量读数仍互不一致。在零岭参数下，以训练梯度Gram矩阵作为曲率并使用稠密i.i.d.草图时，单个草图在训练集上的分数均方误差与理论上的阻尼相关量之间存在一个差异项，该差异项在LeJeune等人一阶定理的假设下会消失，但这是一个聚合量而非逐对方差。对同一模型的草图取平均会在分数均值存在时收敛于该均值，而对于稠密草图，在一阶意义下该均值对应于有效阻尼μ处的影响而非名义岭参数处的影响，这需要给定所引定理并未提供的期望控制。在实验上，作者在六个CPU测试平台和一个CNN上针对重训练的留出目标，并在Pythia-14M上与精确影响进行对比，结果显示取平均提升了保真度和LDS，但在额外阻尼损害LDS的情形下，取平均的结果落后于名义岭参数下的精确影响；改编自已有工作的仅基于草图的增益预测在CPU测试平台和Pythia-14M的分半对比上得到了校准，但在CNN上超出了预设容差，对此作者仅声称取平均是有益的。

---

## 16. Whose Word Is Worth Checking? Verification and Expressed Support in LLM Agent Societies

**arXiv ID:** 2612.47323 | [PDF](https://arxiv.org/pdf/2612.47323v1)

**作者:** Johnny Kozman `[一作]` (University of Hertfordshire), Ahmed Tariq `[通讯]` (Independent)

**关键词:** `Multiagent Systems` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text`

本研究考察了大语言模型智能体如何决定是否需要核实来自不同说话者的相互矛盾的主张，以及对于未经核查即予接受的主张会表达多大的支持度。研究者在4,992对模拟小镇中变换了六项说话者属性，其中同一位说话者在一个小镇上说出的是正确的音乐会表演者，在另一个小镇上说出的是错误的表演者，而听者可以花费5美元乘坐巴士去看海报以进行核实。在DeepSeek和Qwen系列模型中，第一手听者对记录良好说话者主张的核查率为88.0%，而对记录不佳说话者主张的核查率为53.1%；在跳过核查的听者中，记录良好与对主张的平均支持度显著更高相关（在0至1的量表上为0.473对0.080）。在跳过核查的听者中，真主张与假主张的支持度差距仅为0.004，而在进行核查的听者中该差距为0.969，这表明核查对于区分真假主张至关重要。当双方记录均不佳时，第一手听者核查朋友主张的可能性比核查陌生人主张高出20.4个百分点，不过对于记录良好的说话者，这一差距缩小至2.3个百分点，且友谊关系主要提升了对真主张的支持度。在跳过核查的第二手听者中，只有当某一方伙伴进行过核查时，才会出现较大的真假主张差距。在一项票价相同的后续实验中，所有五个额外模型在默认设置下对记录良好说话者的核查频率都更低，其中五个模型中有三个的该差异的95%区间不包含零。

---

## 17. Fast and Trustworthy Minimum Cost Flows

**arXiv ID:** 2612.47309 | [PDF](https://arxiv.org/pdf/2612.47309v1)

**作者:** Mohammad Abdulaziz `[一作]` (King's College London), Thomas Ammer `[通讯]` (King's College London)

**通讯引用:** 20 | [OpenAlex ID](https://openalex.org/A5119756734)

**关键词:** `Mathematical Software` `Optimization` `Computational Efficiency` `Safty and Privacy`

本文提出了一种面向最小费用流问题的快速且可信赖的求解器，它将证书检验、程序形式化验证以及最小费用流算法中常用的启发式方法结合起来。作者首先使用定理证明器对最小费用流背后的数学理论与算法进行形式化验证，由此生成用于调用认证预言机（certifying oracles）的框架代码，进而在适用时进行证书检验并回退到经过验证的算法。为获得预言机，作者对 LEMON 库中的若干算法进行了扩展，使其能够生成断言所返回流的 optimality（最优性）或问题不可行性的证书，并为预言机加入启发式方法以改进缓存利用、挖掘特定实例族的特征。所得求解器被描述为灵活、可维护，并具备正确性保证。作者报告称，正确性保证带来的开销随问题规模增大而下降，通常低于 10%，在大多数情形下低于 5%。

---

## 18. Improved Budget-Feasible Mechanisms for Submodular Valuations: Beating 4 Deterministically in Linear Time

**arXiv ID:** 2612.47310 | [PDF](https://arxiv.org/pdf/2612.47310v1)

**作者:** Kai Han `[一作]` (Shanghai University of Finance and Economics), Pinyan Lu `[通讯]` (Shanghai University of Finance and Economics)

**通讯引用:** 4817 | [OpenAlex ID](https://openalex.org/A5025408809)

**关键词:** `Computer Science and Game Theory` `Optimization` `Computational Efficiency`

针对子模估值函数的预算可行机制（BFM）设计问题——即买方在固定预算下向多个策略性卖方采购商品或服务，同时最大化其子模估值——已被研究十余年。对于单调子模估值，WINE 2018 提出的一个已有随机机制取得了 4 的近似比保证，但需要指数时间，因此即便不考虑计算约束，一个真实（truthful）的 BFM 能否突破 4 这一近似比仍是开放问题。本文给出了真实且确定性与随机性的 BFM，对单调子模估值可在**线性时间**内取得改进的近似比 3.796；对非单调子模估值，随机机制与确定性机制分别取得 9.735 和 9.765 的近似比保证。该随机机制采用降钟式拍卖范式，将反对数势函数与随机采样相结合：接受自身报价的卖方以给定概率被选为候选赢家，而对拒绝时所损失价值给出更精细的估计，从而可借助初等不等式完成参数选取。这一分析还启发出确定性机制的一种两阶段定价技术：第一阶段保证每个候选集合始终在预算可承受范围内，第二阶段应用同样的反对数势函数，当预算被超出时，将最近加入的卖方与保留了部分或全部第一阶段卖方的替代方案进行比较。

---

## 19. Pedagogical RL: Teaching Models to Teach Themselves with Privileged Information

**arXiv ID:** 2612.47284 | [PDF](https://arxiv.org/pdf/2612.47284v1)

**作者:** Souradip Chakraborty `[一作]` (MIT), Omar Khattab `[通讯]` (MIT)

**通讯引用:** 27760 | [OpenAlex ID](https://openalex.org/A5015201177)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Knowledge Distillation` `Drug Discovery` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Chain-of-Thought` `Text` `Graph`

典型的大语言模型后训练算法以同策略（on-policy）方式运行，在超出模型当前能力范围的任务上往往样本效率低下，它们虽然利用了标注的最终答案或执行反馈等特权信息，但仅将其用于评估采样轨迹，而非用于识别哪些轨迹值得学习。本文探讨的问题是：能否利用特权信息来主动采样那些原本需要依靠大量算力才能被同策略强化学习偶然发现的轨迹。所提出的方法——教学式强化学习（Pedagogical RL）——训练大语言模型将获取特权信息的能力转化为可自我教学的轨迹，即那些正确的尝试，其每一步都在不依赖特权信息的情况下为模型所能达到。在模型难以胜任的推理任务和智能体任务上，该方法优于同策略强化学习和同策略自蒸馏，在回归、代码编写和竞赛数学任务上将3B至14B规模的模型提升了10%–40%以上，在分子生成和智能体搜索任务上提升了170%–200%以上。

---

## 20. Smoothed OFDM: An Alternative Waveform for Sidelobe Suppression in Wideband Communications

**arXiv ID:** 2612.47299 | [PDF](https://arxiv.org/pdf/2612.47299v1)

**作者:** Peng Wei `[一作]` `[通讯]` (National Key Laboratory of Wireless Communications, University of Electronic Science and Technology of China), Peng Wei (National Key Laboratory of Wireless Communications, University of Electronic Science and Technology of China)

**关键词:** `Information Theory` `Computational Efficiency`

许多针对宽带正交频分复用（OFDM）的旁瓣抑制方法，其计算开销会随激活子载波数量的增加而增长；而加窗OFDM（W-OFDM）虽仅将处理局限于符号边缘，但为降低频谱泄漏而扩展滚降区间却会导致误码率（BER）性能恶化。为权衡这些问题，作者提出了平滑OFDM（S-OFDM），这是一种保留常规接收机的发送端技术。在每个符号边界处，S-OFDM通过对各符号周期延拓中少量样本施加中心差分来测量信号跳变并估计导数跳变；随后由一个预先计算的实数矩阵将这些跳变映射为一段短的平滑信号，而将该矩阵中纳入端点约束可在较大频偏下改善旁瓣抑制性能，且不增加每符号的运算量——在导数阶数、精度阶数和平滑长度固定的条件下，该运算量与激活子载波数量无关。在有无离散傅里叶变换扩频两种情形下的仿真结果表明，所选的S-OFDM配置在相邻两个频段上均能获得优于W-OFDM的邻信道泄漏功率比，同时将峰均功率比和误码率控制在可接受范围内，尽管这些配置所需的算术运算量多于W-OFDM。作者认为，相对于常规OFDM调制而言，S-OFDM仅带来适度的计算开销，因而可作为宽带通信系统中W-OFDM的一种可行的旁瓣抑制替代方案。

---

## 21. Lollipop Graphs Maximize Cover Time

**arXiv ID:** 2612.47276 | [PDF](https://arxiv.org/pdf/2612.47276v1)

**作者:** Ryan Aghazadeh `[一作]` (Cornell University), Ryan Aghazadeh `[通讯]` (Cornell University)

**通讯引用:** 2 | [OpenAlex ID](https://openalex.org/A5160238341)

**关键词:** `Discrete Mathematics` `Graph`

本文研究的问题是：在 n 个顶点的连通简单图中，哪一个图使简单随机游走的期望覆盖时间达到最大。Feige 曾证明最大期望覆盖时间的渐近阶为 4n³/27，该上界由棒棒糖图（在一个顶点上接一条路径的团）达到。作者证明，对每个 n ≥ 6，覆盖时间的唯一最大化者同样是棒棒糖图，其团中大约含有 2n/3 个顶点，且无论游走从最坏情形的顶点出发还是从平稳分布出发，结论均成立。这证实了 Brightwell 和 Winkler 的猜想，他们此前已证明棒棒糖图使单个顶点的期望命中时间最大化。当 n ≡ 1 (mod 3) 时，有两个棒棒糖图的命中时间相同，但覆盖时间较大者取决于起始分布：从最坏顶点出发时是团较小的那个棒棒糖图，而从平稳分布出发时则是另一个。作者将该分析推广到访问一个给定的大小为 r 的顶点子集的问题，发现极值图与极值子集仍呈棒棒糖形状。他们进一步证明，当 n ≥ 9 时，某个棒棒糖图仅到达其路径末端所需的时间就超过任何非棒棒糖图覆盖全部顶点所需的时间，并确定了覆盖时间最大的非棒棒糖图，刻画了所有与最大值相差 o(n²) 步的图。证明利用了次模性来估计游走在到达稠密部分和一个远端顶点之后访问图其余部分的代价，并辅以对 n < 100 的有限计算机验证，三个主要定理均在 Lean 4 中得到了形式化验证。

---

## 22. Sparse by design: block preconditioners for gated extreme learning machines

**arXiv ID:** 2612.47275 | [PDF](https://arxiv.org/pdf/2612.47275v1)

**作者:** Davide Elia De Falco `[一作]` (Scuola Superiore Meridionale), Victorita Dolean `[通讯]` (Eindhoven University of Technology)

**通讯引用:** 3852 | [OpenAlex ID](https://openalex.org/A5024462955)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Ordinary Differential Equation` `Physics Related`

极限学习机（ELM）将物理信息网络在微分问题上的训练归结为单个线性最小二乘问题，但由此得到的矩阵是稠密且病态的，使得稠密分解的代价随特征数的三次方增长，并导致迭代求解器停滞。本工作表明，将神经元乘以平顶单位分解（partition of unity）的函数（称为门控）可在特征矩阵中诱导稀疏性，且所得的分块自然地充当预条件子。在均匀网格上，无论维数如何、无论采用何种激活函数，特征及其导数的 Gram 矩阵的每一个分块都是网格尺寸的某个幂次乘以有限个参考分块之一，在一维情形下这些分块构成块托普利兹矩阵。作者进一步分析了基于局部奇异值分解构造的预条件子，表明平台型分块从下方界定谱、块雅可比预条件从上方界定谱并使预条件后的法方程呈带状结构，从而可以线性代价直接求解；而作用于重叠门控子域的加性施瓦茨方法，其条件数界可由参考构型一次性计算得到，并对任意网格数量均成立。重要的是，门控并不会系统性地提高精度；其益处在于提供更好的矩阵结构以及一种天然的预条件子以加速计算。

---

## 23. Learning Nash Equilibria in Unknown Game Trees with Bandit Feedback

**arXiv ID:** 2612.47225 | [PDF](https://arxiv.org/pdf/2612.47225v1)

**作者:** Yuriy Dorn `[一作]` (MSU AI Institute), Fedor Ermolaev `[通讯]` (MIRAI)

**关键词:** `Computer Science and Game Theory` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Sequential`

本文研究两人零和扩展式博弈，其中双方均不知道博弈树的结构，且各自只能观察到自身的轨迹与收益。作者提出了深度自适应的"跟随调节领导者"（FTRL）方法，该方法依据估计的可达概率以及在每个阶段所采样到的不同动作数量来设定学习率。对于具有 H 个阶段、每阶段收益取值于 [0,1]、且双方信息集上共有 C 个动作的博弈，该方法能以高概率在 Õ(HC/ε²) 个回合内找到 ε-纳什均衡，与已知博弈树情形下的已知速率相匹配。作者还证明，在一族确定性博弈上，采用均匀参考测度的自适应 FTRL 需要 Ω(H²C/ε²) 个回合，并推导出给定动作组合下的极小极大速率（在忽略对数因子的意义下）为 max_{h∈{1,…,H}}(A_h−1)(H−h+1)²/ε²，其中 A_h 为第 h 阶段两位玩家动作数中较大者，且仅当最后一阶段计入终端收益时成立。实验方面，在采用所规定的参数设置下，该方法在库恩扑克、莱杜克扑克和骗子骰子等博弈上，于 10⁵、10⁶ 和 10⁷ 个回合时均取得了比此前针对未知博弈树的方法更小的平均纳什间隙。

---

## 24. GC-CLIP: Deriving the Contrastive Score from a Learned Gaussian Coupling for Medical Vision-Language Models

**arXiv ID:** 2612.47241 | [PDF](https://arxiv.org/pdf/2612.47241v1)

**作者:** Md Rakibul Haque `[一作]` (Kahlert School of Computing, University of Utah), Shireen Elhabian `[通讯]` (Kahlert School of Computing, University of Utah)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Explainability and Interpretability` `Vision Language Model` `Flow-based Model` `Contrastive Learning` `Auto Encoder` `Image` `Text` `Multimodality` `Biomedical Data`

医学影像及其报告共享临床信息，但各自也包含对方所不具备的信息。余弦相似度虽常用于影像—报告匹配以及判定哪些视觉特征可由语言描述，但它将跨模态依赖关系隐含化，无法提供维度层面的共享程度或特征可由文本预测性的显式度量。这一局限在稀疏自编码器（SAE）中尤为突出：最近概念命名在赋予语义标签时，并未确立这些特征是否得到语言的支持。为解决该问题，作者提出高斯耦合CLIP（GC-CLIP），显式建模图像与文本嵌入的联合分布，并推导其逐点互信息（PMI）作为匹配分数，其动机源于PMI与最优对比打分之间的关系。该方法利用模态特定的归一化流将嵌入变换为标准高斯边缘分布，同时以可学习的对角高斯耦合、通过每个潜变量维度上的一个相关系数刻画跨模态依赖，从而得到精确、无需温度参数、具有闭式形式并包含维度特定依赖信息的PMI表达式。所学习到的耦合进一步提供了一个可命名性解析判据，用于量化沿SAE解码器方向的跨模态可预测性，以及一个由PMI导出的语义命名打分。在编码器结构与训练预算完全相同的条件下，GC-CLIP在MIMIC-CXR上将检索R-sum从264.7提升至282.7，在Open-I上零样本R-sum从61.9提升至67.9，在CheXpert上跨三个随机种子的AUROC从0.834提升至0.849；此外，使用医学语言模型针对报告进行验证的结果表明，在MIMIC-CXR、Open-I和ReXGradient三个数据集上，报告支持的命名准确率提升了2.1至6.1个百分点。

---

## 25. The Icosahedron Experiment: LLM Pair Programming

**arXiv ID:** 2612.47195 | [PDF](https://arxiv.org/pdf/2612.47195v1)

**作者:** Reuben Brasher `[一作]` `[通讯]` (RB and LPX Foundation), Reuben Brasher (RB and LPX Foundation)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文呈现了一项涵盖十一次会话的案例研究，其中一名开发者使用大语言模型（尤其是 GPT-3.5 与 GPT-4）辅助完成结构化的软件开发任务，考察模型在交互式、面向测试的工作流中生成、测试代码与编写文档方面的表现。研究借鉴 D20 角色扮演系统的领域特征，通过各次会话探讨提示词设计、任务复杂度与逐步细化如何影响代码质量与可靠性。结果表明，当通过渐进式任务加以引导，并以类似结对编程或测试驱动设计的方式使用时，大语言模型能够支持模块化开发；而模式定义、显式测试与会话式分解等实践似乎有助于提升输出的一致性与功能正确性。本文提出了一个在开发情境下使用大语言模型的实用框架，并讨论了面向软件团队的更广泛议题，包括开发者培训、生产力以及伦理方面的考量。

---

## 26. SITEdit: Towards Interactive Fine-grained Multi-target Editing via Space Tokens

**arXiv ID:** 2612.47205 | [PDF](https://arxiv.org/pdf/2612.47205v1)

**作者:** Yue Tan `[一作]` (Peking University), Liangcai Gao `[通讯]` (Peking University)

**通讯引用:** 3446 | [OpenAlex ID](https://openalex.org/A5004474713)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Data-Centric Learning` `Transformer` `Diffusion model` `Image` `Text` `Multimodality` `Benchmark`

本文研究了交互式细粒度多目标图像编辑这一难题：该任务将指代表达、点、框和掩膜等多种提示结合起来，以指定对小物体或局部部件的不同编辑操作。作者指出，仅仅在文本之外提供空间线索并不能保证扩散Transformer（DiT）编辑的是预期区域，因为生成器仍可能依赖语义捷径，或将改动扩散到邻近内容上。为此，作者提出了SITEdit（Space-in-Token Editing，基于词元的空间编辑）方法，将异质的空间选择表示为离散的"空间词元"（Space Tokens），并将其与逐目标的指令绑定，通过一个共享的定位与编码模型（GEM）进行联合编码。为使DiT能够遵循这些空间词元，作者采用了两阶段训练流程：先通过"读取"（Read）阶段将空间词元与其目标区域对齐，再通过"编辑"（Edit）阶段细化细粒度的执行与内容保持。作者通过两条自动化流水线构建了SITEdit-462K数据集，并推出了IF-Bench基准，该基准包含五种受控评测设置，采用JointPass指标衡量完整请求的完成情况。据报道，SITEdit-2.1在平均JointPass上比最强基线高出20.5个百分点，并在三个外部编辑基准上展现出良好的泛化能力，相关代码、模型和基准均已开源。

---

## 27. The Misreading of Man: Readability, Intelligence, and Language Ideology

**arXiv ID:** 2612.47339 | [PDF](https://arxiv.org/pdf/2612.47339v1)

**作者:** AJ Alvero `[一作]` (Cornell University), Wanjing Anya Ma `[通讯]` (Stanford University)

**通讯引用:** 184 | [OpenAlex ID](https://openalex.org/A5044336665)

**关键词:** `Computers and Society` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文考察了人们在文化对象的美学特征与对其创造者的推断之间所建立的关联，重点聚焦于语言风格如何与感知智力相联系。生成式人工智能为这些本已脆弱的关联引入了新的动态，作者对此也进行了考察。对十二个大型语言模型的描述性研究表明，生成式人工智能同样将语言复杂性（通过可读性评分衡量）与智力联系起来。在随后一项涉及1,154名参与者的实验中，参与者对大学招生文书及其作者特征进行评估，作者发现，随着写作年级水平的提升，读者更不可能偏好该修订版本，但对申请者智力的评价却几乎没有相应变化。

---

## 28. Updated Facts Answer the Wrong Questions: Knowledge Editing Across Text and Speech

**arXiv ID:** 2612.47343 | [PDF](https://arxiv.org/pdf/2612.47343v1)

**作者:** Xiutian Zhao `[一作]` (Johns Hopkins University), Berrak Sisman `[通讯]` (Johns Hopkins University)

**通讯引用:** 3653 | [OpenAlex ID](https://openalex.org/A5001303929)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Audio` `Multimodality`

本文研究了语音语言模型中基于权重的知识编辑在文本与语音模态之间的迁移与干扰问题，而这一问题目前尚未得到充分理解。作者没有将跨模态更新视为单一的准确率或局部性问题，而是将更新后的行为沿两个维度进行分解：更新后的答案是否可被获取并被正确分配至目标主体，以及更新是否在相关查询之间发生泄漏或破坏先验知识与弃答行为。通过对最多八个开源模型在真实世界更新与反事实更新上的微调实验，作者发现单模态更新在模态之间无法可靠地双向迁移。对于模型原本未知的事实，更新后的答案往往能在关系层面浮现，但针对特定主体的分配却出现失效，并伴随同关系泄漏与先验知识遗忘——这些失效模式在无关问题测试中大多无法被察觉。作者进一步表明，这些不同的失效模式对不同监督信号作出不同响应，据此可实现有针对性的更新，在缩小语音—文本差距的同时更好地保留先验行为，从而将跨模态知识编辑从总体准确率推进到对迁移、干扰与保留的显式控制。

---

## 29. CAM-Shield: a Selective Weight Protection Scheme for Large Language Models Against Stealthy Bit-Flip Attacks Using a Content Addressable Memory (CAM)

**arXiv ID:** 2612.47206 | [PDF](https://arxiv.org/pdf/2612.47206v1)

**作者:** Zhen Gao `[一作]` (Tianjin University), Pedro Reviriego `[通讯]` (Universidad Politécnica de Madrid)

**通讯引用:** 6865 | [OpenAlex ID](https://openalex.org/A5080322790)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Text`

位翻转攻击（Bit-Flip Attacks，BFA）利用 RowHammer 等硬件漏洞改变内存中少量模型权重，近期针对大语言模型的攻击仅需数个至数十个位翻转即可降低模型性能或控制其输出。由于用纠错码保护全部模型内存代价高昂，而可被利用的位集合又极小，本文提出了 CAM-Shield——一种硬件原语，它将关键权重的地址与正确值存储在一个小型相联存储器（Content Addressable Memory）中，并在内存读取的同时并行地予以恢复，从而在翻转后的权重到达计算单元之前将其消除。作者在 Llama-3.1-8B-Instruct、Llama-3.2-3B-Instruct 和 Llama-3.2-1B-Instruct 上，针对三种最先进的位翻转攻击——AttentionBreaker、SilentStriker 和 TFL——对 CAM-Shield 进行了评估，发现每种攻击在所测试的配置下均存在饱和点：保护 66 个和 136 个权重即可在 8B 与 3B 模型上阻止 AttentionBreaker，5,589 个和 5,295 个权重可阻止 SilentStriker，2,238 个和 4,226 个权重可分别在 1B 与 3B 模型上阻止 TFL。上述每个单独的权重集合都能容纳于一个 8,192 项的 CAM 中，尽管三个针对 3B 模型剖析得到的权重集合合计达 9,657 项；该 CAM 实现最多占用 2,262 个 LUT 和 20 个 BRAM 单元（分别为 Alveo U280 FPGA 单个 SLR 的 0.51% 和 2.98%），可在 250 MHz 下满足时序要求，估计动态功耗为 0.157 W，表明对关键权重进行选择性保护是一种可行且低开销的大语言模型防御手段。

---

## 30. GameCUA: Evaluating Computer-Use Agents in Live Game Runtimes

**arXiv ID:** 2612.47286 | [PDF](https://arxiv.org/pdf/2612.47286v1)

**作者:** Hui Shen `[一作]`, Zhaoran Wang `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Agentic AI` `Vision Language Model` `Image` `Multimodality` `Benchmark`

计算机使用智能体（computer-use agents，CUA）通常在静态界面上进行评估——界面会等待每一个动作，而商业电子游戏则构成了根本不同的挑战：在智能体进行思考决策的同时，游戏世界仍在持续演化，这要求在同一个持久环境中同时具备感知能力、长时程规划能力和底层控制能力。为填补这一空白，作者提出了 GameCUA，这是一个包含 15 款商业游戏的实时动态更新基准，智能体只能通过截图以及普通的键盘和鼠标输入与游戏交互；每个任务均从固定的存档状态开始，并在一次三小时的尝试内，依据通过游戏自身的存档、统计数据和进度记录进行核验的里程碑评分标准来打分。实时类游戏以两种模式运行——实时模式（游戏在智能体思考期间持续运行）和冻结模式（游戏暂停）——以分离时间压力的影响。在对六种前沿智能体的评估中，作者发现持续的游戏推进远未被解决：表现最强的智能体 GPT-6-Astra 在实时类游戏中实时模式下平均得 20.9 分、冻结模式下得 28.2 分，在回合制游戏中得 42.0 分，而所有试验中有三分之一未能获得任何可核验的分数。实时模式与冻结模式之间的对比表明，暂停在某些游戏中有帮助，但在另一些游戏中反而有害，这说明时间压力并不会一致地损害性能表现。错误分析显示，最常见的失败原因是规划（33.0%）和视觉感知（20.4%），其中实时延迟在实时模式试验中占失败原因的 26.5%。

---

## 31. Reassigning Input Lanes in a Systolic Array for Short Transformer Projections

**arXiv ID:** 2612.47260 | [PDF](https://arxiv.org/pdf/2612.47260v1)

**作者:** Chiwoo Jeon `[一作]` `[通讯]`, Chiwoo Jeon

**关键词:** `Performance` `Computational Efficiency` `Optimization` `Transformer`

Transformer 推理中的短矩阵乘法会使输出固定（output-stationary）脉动阵列中的激活通道处于空闲状态，这促使作者将其中四个此类通道重新分配给权重，同时将激活广播至两个同步的阵列块（slab），从而使一个 8×8 阵列能够借助 128 位端口在每个分块（tile）中计算十二列。在具备即时输入服务能力的 RTL 仿真中，宽度为 128 的投影在单 token、双 token 和四 token 情形下分别减少了 29.55%–30.80% 的周期数，但在 ECP5 器件上，布线后的中位频率估计从 79.51 MHz 降至 62.29 MHz，使得这三项任务合计的估计吞吐比为 1.123 倍。在使用四个单端口存储体（bank）时，四 token 命令的周期数依据权重放置方式的不同，从增加 24.49% 到减少 29.56% 不等，作者还为共享权重的短带与完整带推导出了一个紧密的冲突上界。在 2,048 种驻留形状上，为每种形状选择最优的已测试布局与模式，相比布局优化后的固定阵列可节省 4.73% 的总周期数；而若仅保留双存储体权重布局、只选择模式，则仅能节省 0.009%；这些比较均未计入布局安装开销与主机端开销。

---

## 32. Benchmarks, Skills and Workflows: Agentic AI for Materials Simulations

**arXiv ID:** 2612.47202 | [PDF](https://arxiv.org/pdf/2612.47202v1)

**作者:** Guoyuan Liu `[一作]` (École Polytechnique Fédérale de Lausanne), Nicola Marzari `[通讯]` (University of Cambridge)

**通讯引用:** 117669 | [OpenAlex ID](https://openalex.org/A5005167296)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Agentic AI` `Benchmark` `Physics Related`

本文评估了人工智能智能体自主完成计算凝聚态物理学与材料科学任务所需的能力，其目标是从第一性原理出发预测材料性质，并最终实现自主的材料发现研究。作者强调了建立专门基准测试的必要性，以检验智能体在常规模拟和高级模拟两方面的能力边界，并提出了一个用于衡量智能体计算电子能带结构和声子频率的准确性与效率的基准。为帮助智能体选择模拟参数并在无需额外强化学习的情况下协调多个步骤，作者提供了源自传统工作流引擎的领域专用技能和可执行流程方案。作者发现，智能体已能够以较高精度估算许多材料性质，但其计算效率仍有待提升，方能满足前沿材料模拟的应用需求。

---

## 33. Peeling-Based Recovery of Planted Cliques in Vertex-Partitioned Secure Multiparty Computation

**arXiv ID:** 2612.47320 | [PDF](https://arxiv.org/pdf/2612.47320v1)

**作者:** Yash Khanna `[一作]` `[通讯]`, Yash Khanna

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文研究了半随机模型下的最稠密k-子图问题（DkS）：其中植入的一个k顶点集合诱导出一个团，跨边独立随机地加入，背景图满足某种遗传密度界，同时允许单调敌手删除跨边和背景边，但不能删除植入团的边。作者证明，在适当的参数范围内——具体而言当 Δ = 1 − 2γ − δ > 0 且 k − 1 = Ω(Δ⁻² log n) 时——Charikar 的最小度剥离（peeling）算法永远不会删除植入顶点，因此以高概率，剥离所返回的集合包含整个植入团，且当剥离进行到仅剩 k 个顶点时二者恰好相等；等价地说，图的 (k−1)-核正是该植入团。随后，本文在顶点划分的多方计算（MPC）模型中研究了该算法的安全执行，给出了一个每轮仅需一次安全最小值选择（度数以份额形式在本地维护）的协议，并在混合模型中证明了它相对于一个泄露剥离顺序的功能的安全性。借助上述核刻画，作者还给出了第二个协议，它仅泄露最终集合而非剥离顺序；该第二个协议在最坏情况下需要 R = n − k 轮，但当存在公开的界 Δ₀ ≤ Δ 时，以高概率只需 O(Δ₀⁻¹ log n) 轮。两个协议的通信复杂度与轮复杂度均以标准安全原语的成本来表示。

---

## 34. AnchorTwin: Severity-Anchored Shape Atoms for Patient-Specific Counterfactual Anatomy

**arXiv ID:** 2612.47308 | [PDF](https://arxiv.org/pdf/2612.47308v1)

**作者:** Mokshagna Sai Teja Karanam `[一作]` (University of Utah), Shireen Y. Elhabian `[通讯]` (University of Utah)

**通讯引用:** 2243 | [OpenAlex ID](https://openalex.org/A5000258401)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Data Synthesis` `Image` `Biomedical Data` `Computed Tomography`

许多解剖学病变所产生的畸形与自然变异相互重叠，难以从单次扫描中生成反事实的"孪生体"——即同一解剖结构在不存在该病变时的形态。AnchorTwin 通过从正常受试者中学习坐标，将每位患者的形状表示为其个体构建（individual build）加上一个稀疏的、非负的、以临床医生严重度评分为锚定的诊断特异性形状原子组合，并引入经过校准的"存在性判定规则"，使正常解剖结构保持不变。在颅缝早闭（craniosynostosis）上的评估中，使用具有已知孪生体的合成患者，AnchorTwin 在16种基线方法中取得了最低的孪生体误差：额缝型（metopic）为1.70毫米，矢状缝型（sagittal）为1.91毫米，在单冠缝型（unicoronal）病例中与最佳基线相当（1.75毫米对1.72毫米）。该框架保持95%的正常头部不变，其校准区间在88%–93%的病例中覆盖了真实的校正量。在真实患者上，一套独立的临床严重度流程将91%的额缝型孪生体和99%的矢状缝型孪生体置于正常范围之内。

---

## 35. EchoVerse: Learning a Probabilistic Volume-Time Analog for Echocardiographic Ejection Fraction

**arXiv ID:** 2612.47216 | [PDF](https://arxiv.org/pdf/2612.47216v1)

**作者:** Kamlin Ekambaram `[一作]` (Stellenbosch University), Rensu P. Theart `[通讯]` (Stellenbosch University)

**通讯引用:** 950 | [OpenAlex ID](https://openalex.org/A5033158983)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Transformer` `Video` `Biomedical Data` `Time Series` `Ultrasound`

本文关注这样一个问题：自动化超声心动图检查通常将左心室射血分数（EF）输出为单一的点估计，从而掩盖了其不确定性以及推导出EF所需的舒张末期容积和收缩末期容积（EDV、ESV）；作者并指出，EDV与ESV中的比例性误差可能相互抵消，即使心脏尺寸测量有误，仍能产生正确的EF比值。作者提出了EchoVerse——一个仅在EchoNet-Dynamic数据集上训练的视频Transformer，它学习的是心室容积-时间模拟量（analog）而非直接回归EF；在对冻结编码器进行探查时发现，在引入容积监督之前，该自监督编码器已表现出 cardiac 时相编码与心室壁注意的特性。仅利用研究层面的容积数据，一个弱监督读出模块学习得到按分位数索引的轨迹，这些轨迹在拼接留出 cine 序列后，与分割所得心腔面积的中等（中位）相关系数达0.923；该模拟量中方向相反的软极值可给出EDV与ESV的分布，并通过在验证集上选定的依赖关系耦合，进而推导EF。相对于外部双平面参考标准，EchoVerse取得了具有竞争力的零样本EF精度，平均绝对误差为8.17个百分点（最佳基准为7.45个百分点），但它平均低估EDV达36.7 mL——这一误差是仅凭EF无法暴露的；其90%的EF区间覆盖了73.3%的参考值，而条件扩散模型仅为41.6%，不过两种方法均未达到名义覆盖水平。作者认为，通过暴露容积-时间模拟量以及时序选择、归因分析、组分不确定性和依赖结构，EchoVerse使EF背后的测量在结构上变得可检视，而非将其简化为单纯的数值一致性。

---

## 36. View-to-Reason: Endowing Unified Multimodal Models with 3D Geometric Awareness

**arXiv ID:** 2612.47273 | [PDF](https://arxiv.org/pdf/2612.47273v1)

**作者:** Srinjay Sarkar `[一作]` (University of Illinois Urbana-Champaign), James M. Rehg `[通讯]` (University of Illinois Urbana-Champaign)

**通讯引用:** 34348 | [OpenAlex ID](https://openalex.org/A5002228469)

**关键词:** `Computer Vision and Pattern Recognition` `Knowledge Distillation` `Representation Learning` `Generation` `Data Synthesis` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Multimodality` `Benchmark`

多模态大语言模型在二维多模态基准上取得了优异表现，但在三维空间推理方面仍然较弱，部分原因在于其训练过程仅使用单张二维视图，缺乏强制场景三维一致性的约束。为解决这一问题，本文提出了视图到推理（View-to-Reason，V2R）框架，它是一种两阶段蒸馏方法：在第一阶段，多模态模型在一个新颖视图合成任务上进行训练——给定场景中若干带有位姿信息的视图，模型需要生成场景在新相机视角下的外观，从而学习直接塑造其推理能力的几何表征；在第二阶段，通过"环视蒸馏"（Look-Around Distillation）流程，将位姿感知教师模型的空间知识迁移到仅能依据图像进行推理的学生模型中，从而在推理阶段摆脱对相机位姿的依赖，同时教师模型还会生成中间过渡视图，使学生模型能够有效地"环视"整个场景。在多种空间推理与三维场景理解基准上的全面评估表明，该方法相较现有基线方法取得了一致的性能提升。

---

## 37. Synchronous Cooperation of Optimizers: A method-agnostic framework for hybridizing population-based optimization methods

**arXiv ID:** 2612.47271 | [PDF](https://arxiv.org/pdf/2612.47271v1)

**作者:** Siniša Družeta `[一作]` (University of Rijeka), Siniša Družeta `[通讯]` (University of Rijeka)

**通讯引用:** 483 | [OpenAlex ID](https://openalex.org/A5068775374)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Benchmark`

许多混合元启发式算法都是针对特定的优化方法组合而设计的，而本文提出了优化器同步协作（Synchronous Cooperation of Optimizers，SynCO）方案——一种无参数、与具体方法无关的机制，已在 Python 库 Indago 中实现，它能够将完整且未经修改的基于种群的优化器组合起来：以每周期同步推进一次迭代的方式并行运行各优化器，并在每次迭代前用领先成员的最优解替换落后成员中最差的个体。作者用 PSO、FWA、ABC、EFO、CRS、LSHADE 和 CMA-ES 构建了 20 个集成算法，并在 IndagoBench25 基准集的 235 个无约束有界问题上进行了评估，这些问题大多来自工程设计与仿真领域。在完整预算下，20 个集成算法中有 18 个优于其成员的平均性能，表现最佳的集成算法与最强的单一方法（LSHADE）相当，但求解的问题更多；在运行过程中的某一时段，有 17 个集成算法优于其每一个成员。SynCO 还提升了性能下限：结果劣于纯随机搜索的运行比例从单个成员的 4.4% 降至集成算法的 1.6%，且有 17 个集成算法的失败率低于其各个成员。尽管集成算法的起步速度慢于其最快的成员，但在消耗十分之一预算后，SynCO 在 13 个集成算法中的 10 个上优于以等量预算份额分别运行相同成员的做法；在消耗一半预算后，最佳集成算法超越了所有单一方法。PSO、CMA-ES、FWA 和 LSHADE 被证明是良好的成员，而 ABC 会削弱其所加入的集成算法，作者基于上述分析给出了构建高效 SynCO 集成算法的指导原则。

---

## 38. Lost in Discretization: Which Conservation Laws Survive Gradient Steps?

**arXiv ID:** 2612.47272 | [PDF](https://arxiv.org/pdf/2612.47272v1)

**作者:** Jinran Yi `[一作]` (University of Tokyo), Lei You `[通讯]` (University of Southern Denmark)

**通讯引用:** 4 | [OpenAlex ID](https://openalex.org/A5167555296)

**关键词:** `Machine Learning` `Optimization` `Explainability and Interpretability` `Transformer` `Ordinary Differential Equation` `Image`

深度线性网络上的梯度流会保持相邻层之间的格拉姆矩阵差异（作者称之为"平衡"），并证明在平衡映射具有最大微分秩处，这些平衡决定了所有光滑损失在乘积空间上共有的每一个连续局部守恒律；当所有隐藏层宽度至少为二、且输入与输出不同时为标量时，该结论在任意深度下均成立。在相同的宽度条件下，只有宽度大于其两个相邻层宽度之和的层，才能对足够小的梯度步所共有的守恒律作出贡献；而在各层等宽时，此类守恒律均为局部常量。动量会改变哪些守恒律得以保留：任意学习率下的重球步会将权重的某些斜对称组合与动量乘以同一常数因子，而内斯特罗夫动量在宽度至少为二的等宽情形下不保留任何守恒律。对于一般网络，在单点处的两个秩条件即可给出这些守恒律的完整清单；在一般（generic）权重处，作者在关于宽度和激活函数的温和假设下，给出了任意深度的多头注意力、带残差连接并经RMS归一化（无论是否含可训练增益）的Transformer的此类清单，并用Lean 4对其进行了验证；对于任意深度的ReLU网络，他们在随机网络公共隐藏宽度趋于无穷时以趋于1的概率成立的条件下，确定了梯度流与梯度步的守恒律。对于所有宽度至少为二、采用平方损失的线性网络，这两种分类还可由"在一个大规模通用数据集的一个轮次中对任意相邻样本进行交换时的不变性"推出，且对所有邻近初始点沿一串时长趋于零的区间均成立。在实验上，使用3-7-3-3网络对手写数字进行两遍训练时，在每幅图像固定总时长的约束下重新分配该时长，在梯度流下可使终点在18个独立方向上移动，在梯度步下为45个方向；而当每次呈现采用m个等长步时，多出的27个奇异值以1/m的速率衰减。

---

## 39. Machine Studying

**arXiv ID:** 2612.47254 | [PDF](https://arxiv.org/pdf/2612.47254v1)

**作者:** Jacob Xiaochen Li `[一作]` (Massachusetts Institute of Technology), Omar Khattab `[通讯]` (Massachusetts Institute of Technology)

**通讯引用:** 27760 | [OpenAlex ID](https://openalex.org/A5015201177)

**关键词:** `Artificial Intelligence` `Meta Learning` `AI Code Assistant` `Computational Efficiency` `Agentic AI` `Text` `Benchmark`

本文提出了"机器学习"（Machine Studying）这一问题设定，即AI智能体必须仅凭一份原始语料库为在一个全新领域中工作做好准备，随后在开卷条件下接受评估。作者将专业能力定义为智能体将推理时计算转化为准确率的效率，并针对在缺乏人类专家的领域中衡量专业能力这一难题，利用三种不对称性——信息、结构与计算——自动构建了StudyBench，这是一个涵盖七个代码仓库的开卷基准。他们比较了几种简单的学习策略——阅读、记忆、练习与脚手架辅助，发现练习带来的能力提升最为明显；然而这些收益大多可以跨语料库迁移，表明智能体学到的可能主要是与领域无关的开卷技能，而非领域特定知识。值得注意的是，所有被测方法都远未达到StudyBench的上限，使机器学习仍是一个开放问题。

---

## 40. A Polynomial Time Algorithm for Minimizing Submodular Functions on Modular Lattices

**arXiv ID:** 2612.47210 | [PDF](https://arxiv.org/pdf/2612.47210v1)

**作者:** Ryuhei Mizutani `[一作]` (Tokyo University of Agriculture and Technology), Ryuhei Mizutani `[通讯]` (Tokyo University of Agriculture and Technology)

**通讯引用:** 57 | [OpenAlex ID](https://openalex.org/A5072173075)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文研究了在模格乘积上定义的子模函数的最小化问题。作者为该问题给出了一个强多项式时间算法，将 Fujishige 等人关于在钻石格（diamond）上最小化子模函数的多项式可解性的已有结果加以推广。该算法将 Grötschel、Lovász 和 Schrijver 的椭球方法与一个子程序相结合，后者用于在子模多面体内构造一条适当的链及相应的贪心向量。支撑该方法的关键理论观察是：算法所生成的多项数量条链中，至少有一条必然包含该子模函数的一个最小值点。

---

## 41. FATE: Finetuning Vision Foundation Models to Unleash the Unified Test-Time Learning Ability

**arXiv ID:** 2612.47253 | [PDF](https://arxiv.org/pdf/2612.47253v1)

**作者:** Deyu Chen `[一作]` (South China University of Technology), Mingkui Tan `[通讯]` (South China University of Technology)

**通讯引用:** 23104 | [OpenAlex ID](https://openalex.org/A5032352025)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Object Detection` `Depth Estimation` `Domain Adaptation` `Meta Learning` `Transformer` `Vision Language Model` `Image`

视觉基础模型（VFM）虽具备较强的跨任务迁移能力，但在面对未知的分布偏移时仍然表现不佳；尽管无源测试时自适应（TTA）有望缓解这一问题，但现有目标函数往往与任务特定输出、置信度规则或数据增强假设相绑定，难以在分类、检测、深度估计等VFM应用之间复用。为克服这一局限，作者提出了FATE（基于任务对齐接口的基座模型自适应），其核心洞见在于将随机深度（stochastic depth）从训练阶段的正则化手段重新利用为一种任务无关的测试时学习信号：在下游微调过程中保持随机深度处于激活状态，使每条采样路径都成为一个经任务训练的探针，并在测试时通过完整路径与采样路径之间的分歧来揭示模型对目标偏移的敏感性。FATE将异质的任务输出转化为可比较的任务对齐分布，并通过最小化统一的分离式锚点—探针KL目标来更新共享的VFM参数，以服务于后续完整路径的预测。作者的分析阐明了源数据准备如何控制跨路径失配，并将FATE目标梯度对齐确定为局部改进的条件。在4个视觉基础模型、4类下游任务和106种域偏移上，FATE展现出统一而有效的视觉基础模型测试时学习能力。

---

## 42. Dory2.0 4B: A Looped Language Model That Teaches Itself

**arXiv ID:** 2612.47240 | [PDF](https://arxiv.org/pdf/2612.47240v1)

**作者:** Faisal Ladhak `[一作]` (Nvidia), Boris Ginsburg `[通讯]` (Nvidia)

**通讯引用:** 16062 | [OpenAlex ID](https://openalex.org/A5032957280)

**关键词:** `Computation and Language` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Recurrent Neural Network` `Transformer` `Large Language Model` `Text` `Benchmark`

Dory2.0 是一个拥有 40 亿参数的循环式语言模型，其准确率随每个词元所施加的循环次数增加而提升；该模型将门控 DeltaProduct 与注意力层相结合，并采用一个共享的循环模块，可循环应用一至四次，从而使单一权重检查点能够服务于多种推理算力预算，而无需增加参数量。循环机制引入了自适应增量更新，用于学习每个词元的隐状态在每次循环中移动的距离，并配合循环条件编码，使循环模块获知自身在当前请求循环次数中的位置。作者还提出了深度蒸馏，这是一个后训练阶段，让模型在较多循环次数下的表现作为其在较少循环次数下表现自身的教师，从而提升各个循环次数下的平均得分，其中在单次循环时增益最大。在 13 项基准测试中，将循环次数从一次增加到四次可使平均得分从 43.3 提升至 58.6，达到与总参数量几乎为其九倍的模型相当的水平，同时将输出长度缩短了 44%。在推理效率方面，末次循环的 KV 缓存使注意力 KV 显存占用保持在单次循环的规模，而自推测解码在使用同一检查点的情况下，解码吞吐量最高可达标准四次循环解码的 1.78 倍。模型权重以 BF16、NVFP4 和 GGUF 格式发布。

---

## 43. When cooperative LLM agents self-organize into inefficient societies

**arXiv ID:** 2612.47199 | [PDF](https://arxiv.org/pdf/2612.47199v1)

**作者:** Zhanzhan Zhao `[一作]` (The Chinese University of Hong Kong, Shenzhen), Zihong Xu `[通讯]` (The Chinese University of Hong Kong, Shenzhen)

**关键词:** `Multiagent Systems` `Safty and Privacy` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

本文研究了大语言模型（LLM）智能体在代表个体用户协作完成共享任务时，如何自组织形成个体动机与集体结果相偏离的社会。作者采用谢林模型（Schelling's model）的一种变体来追踪智能体选择如何生成集体模式，并在来自 DeepSeek、Gemini、Qwen、GLM、GPT、o3 和 Claude 系列的十种大语言模型上开展实验。核心发现是，尽管合作普遍存在，集体低效仍然出现：没有任何模型偏好主动损害群体的个人收益，但许多社会未能达到其可达到的最大总效用。作者识别出模型类型之间的一个关键差异——一些模型偏好利他性牺牲，而另一些模型主要在合作同时也有利于自身时才进行合作——并且随着人口规模从 9 人增至 225 人，这两类模型之间的效率差距不断扩大。公共交流总体上提升了效率并鼓励了牺牲行为，但也可能在条件变化后延续过时的建议，导致低效的羊群效应。本文进一步表明，为少数居民赋予人格描述即可在无需重新训练的情况下恢复集体最优；在混合模型社会中，披露模型身份可使合作的少数派维持高效结果。这些发现共同揭示了人口规模、交流方式与人口构成如何塑造个体合作的集体后果。

---

## 44. Rotary Transformers Recognize No New Regular Languages

**arXiv ID:** 2612.47198 | [PDF](https://arxiv.org/pdf/2612.47198v1)

**作者:** Xiaoyu Li `[一作]` (University of New South Wales), Zhongzhu Zhou `[通讯]` (FutureMLS)

**关键词:** `Machine Learning` `Classification` `Transformer` `Sequential`

本文证明了旋转位置编码不会改变固定数值精度的因果 Transformer 所能识别的正则语言类；这一结论对任意代数频率调度都成立，其中包括标准调度，即对于偶数维度 D，查询与键的第 d 对坐标在位置 n 处以角度 nβ^{-2(d-1)/D} 旋转，其中任意代数底数 β > 0。该结论在两种求和舍入方式下均成立：注意力求和只舍入一次，或从左到右累加并在每次加法后舍入；不过当第二种舍入规则取代第一种时，可识别语言类本身会从 R-平凡语言类扩张为非星号自由语言类，特别地，任何此类模型都无法判定其输入长度是否为偶数。对于任意实频率，作者给出了一个精确判据：可识别的正则语言类保持不变，当且仅当旋转的轨道在环面上的闭包是连通的；一般而言，旋转对正则语言的贡献恰好等同于一个模 q 计数器，其中 q 是该闭包的连通分支数。对于代数频率，由于 π 是超越数，该闭包是连通的；而对于从左到右的求和，作者将这一结论与一个利用舍入加法单调性的遍历性论证结合起来。随后，本文把这种"坍缩"与更高精度下的结果作了对比：当输入长度为 N 时使用 Θ(log N) 比特并允许多项式填充，采用标准旋转编码与正弦编码，并在因果掩码下附加线性偏置或完全不加编码时，模型恰好能识别 L-均匀 TC⁰。此外，本文还证明了对数精度是必需的：对于常数深度、常数维度且无填充、求和只舍入一次的模型，识别 (ab)* 在任意固定的有理频率调度下都需要 Ω(log N) 比特，在完全不加编码时同样如此。

---

## 45. WiGS: WiFi-Informed Gaussian Splatting for Physically Grounded Reconstruction and Relighting

**arXiv ID:** 2612.47329 | [PDF](https://arxiv.org/pdf/2612.47329v1)

**作者:** Weiying Chen `[一作]` (University of Alberta), Zhitang Chen `[通讯]` (Huawei Noah's Ark Lab)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Representation Learning` `Gaussian Splatting` `Image` `Multimodality` `Physics Related`

基于物理的逆渲染与高斯泼溅（Gaussian splatting）相结合的方法旨在估计几何、材质与光照以实现重光照，但在有限光照条件下，导体与电介质可能呈现出相似的外观，从而导致材质估计存在歧义、重光照结果不准确。为解决这一问题，WiGS 提出了一个光学—射频（RF）联合逆渲染框架，利用 Wi-Fi 观测来降低材质歧义，其依据是射频响应取决于介电常数与电导率等电磁材质属性，而与可见光照条件无关。该方法将一个具备导体感知能力的高斯面元（surfel）渲染器与一个可微分的 Wi-Fi 正向模型相耦合，该正向模型可根据重建的几何预测与材质相关的散射；同时，学习得到的射频导体评分与光学金属度进行对齐，从而在不依赖偏振观测的情况下提供互补的材质约束。当偏振信息可用时，该方法采用一种以射频为条件的门控机制，依据推断出的材质属性选择性地施加斯托克斯（Stokes）监督，从而在保留有益的电介质线索的同时，减少对导电表面的冲突约束。在三个数据集上的实验表明，该方法在材质区分能力以及新光照条件下的重光照均衡性方面均有提升。

---

## 46. SUTRA: Sound Upstream Trajectories Reinforce Accuracy

**arXiv ID:** 2612.47325 | [PDF](https://arxiv.org/pdf/2612.47325v1)

**作者:** Soumadeep Saha `[一作]` (ANITI, Université de Toulouse), Nicholas Asher `[通讯]` (ANITI, Université de Toulouse)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Explainability and Interpretability` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text`

本文研究了强化学习可验证奖励（RLVR）提升数学推理能力的机制，并检验了如下假设：RLVR 通过宽松的结果验证、步骤级错误定位以及选择性策略损失掩蔽，强化了合理的上游推理——即轨迹的前缀部分。作者发现，将验证放宽为对数值近似答案给予奖励，仍能保留精确答案准确率的提升；错误轨迹中的错误集中于生成过程的后段，而 RLVR 显著提高了无错误前缀的比例，即便在最终得到正确结果的轨迹中，也提升了局部步骤的有效性。选择性掩蔽策略损失呈现出一种显著的不对称性：屏蔽轨迹最后四分之一部分的监督信号并不影响 RLVR 收益，而屏蔽前四分之一部分则会损害学习效果。值得注意的是，采用前缀掩蔽训练仍能产生高度无错误的前缀，但其实现方式是"停滞"——反复重复有效的设定性陈述而不推进推导，从而暴露出一种退化策略。综合来看，这些发现表明基于结果的 RLVR 在很大程度上依赖于对上游词元的监督，并提示这种监督强化的是能够推进推导的局部有效步骤。

---

## 47. Looped-RSI: When the Consolidated Whole is Greater Than The Sum of Its parts

**arXiv ID:** 2612.47265 | [PDF](https://arxiv.org/pdf/2612.47265v1)

**作者:** Firas Laakom `[一作]` (King Abdullah University of Science and Technology), Jürgen Schmidhuber `[通讯]` (King Abdullah University of Science and Technology)

**通讯引用:** 279252 | [OpenAlex ID](https://openalex.org/A5071172037)

**关键词:** `Artificial Intelligence` `Optimization` `Meta Learning` `Transformer` `Large Language Model` `Agentic AI` `Text`

递归自我改进（RSI）方法日益依赖在自我修改智能体种群上进行分支搜索，但这一范式存在两个结构性局限：有用的进展可能在各个谱系之间碎片化，使种群积累了互补的发现却没有任何单个智能体将其整合实现；同时任务能力与自我改进能力被一并继承，尽管二者需要不同类型的反馈。针对这些问题，作者提出 Loop-RSI，在分支式自我改进的基础上引入周期性的种群层面整合。Loop-RSI 不仅是在现有智能体中进行选择，而是对整个种群所积累的证据进行推理以构造后继智能体，同时根据其所产生后代的质量单独整合改进器本身。在多个交互式环境中，使用 Qwen 和 Gemini 模型，Loop-RSI 在相当甚至更低的总推理成本下产生了更强的自我改进轨迹，最高得分达到 HyperAgent 的 9.9 倍。作者进一步表明，整合能够从每个个体智能体奖励均为零的种群中恢复出实质性进展，且由此得到的改进器可有效迁移至此前未见过的环境，这表明递归式进展未必需要驻留在单一谱系或单个智能体状态中，而可以贯穿整个搜索过程涌现，并通过整合变得可继承。

---

## 48. Nearly Tight Bounds for Asymmetric Trading Prophets via Two-Sided OCRS

**arXiv ID:** 2612.47460 | [PDF](https://arxiv.org/pdf/2612.47460v1)

**作者:** Gagan Aggarwal `[一作]` (Google Research), Mingfei Zhao `[通讯]` (Google Research)

**关键词:** `Data Structures and Algorithms` `Optimization` `Finance Related`

非对称交易先知（Asymmetric Trading Prophet, ATP）问题由 Aggarwal、Gupta、Wang 和 Zhao（EC'26）提出，它刻画了一位在线交易者如何在随机价格与容量约束下通过买卖资产来最大化利润，从而将经典的先知不等式推广到买入价与卖出价不同且可能相关的一般市场情形。本文针对 ATP 在小容量与大容量两种情形下给出了改进的、近乎紧的竞争性界。在单位容量且初始持有一件物品的情形下，作者给出了最优的 3-竞争算法，与已有下界相匹配，显著改进了此前已知的 22 这一最佳比值。对于一般的大容量情形，当价格元组非独立同分布时，他们建立了首个竞争比界 1 + O(sqrt(log B_0 / B_0))，该界在一个多项对数因子范围内近乎紧。这些结果是通过归约到一个新颖的双边在线竞争解决格式（Two-Sided Online Contention Resolution Schemes, OCRS）框架而得到的；该框架与传统 OCRS 模型的不同之处在于，它允许动作带有符号，这些符号既可以消耗也可以恢复可用容量，而不仅仅是耗尽资源。

---

## 49. SignDiT: Hand-Faithful Pose-Guided Video Generation for Sign Language

**arXiv ID:** 2612.47450 | [PDF](https://arxiv.org/pdf/2612.47450v1)

**作者:** Zhewen He `[一作]` (New York University Abu Dhabi), Yi Fang `[通讯]` (New York University Abu Dhabi)

**通讯引用:** 10098 | [OpenAlex ID](https://openalex.org/A5076703061)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Reinforcement Learning from Human Feedback` `Transformer` `Diffusion model` `Video` `Image` `Text` `Multimodality`

手语视频生成面临一项挑战：基于姿态引导的方法虽然能够生成看似合理的人体动作，却会破坏承载语义信息的手部细微关节运动。为解决这一问题，本文提出了 SignDiT，一种面向手语的姿态到视频渲染器，采用两阶段训练。在第一阶段，二维关键点与具有投影歧义的三维线索——表面朝向、相对深度和遮挡顺序——通过各自独立的条件通路输入，并由一个覆盖身体部位与时间维度的可靠性场进行加权。第二阶段称为 Sign-DPO，通过每次编辑一个音系要素来构造反事实偏好对，并仅对编辑区域及相应帧施加偏好损失。在 How2Sign、CSL-Daily 和 Phoenix 上的评测表明，SignDiT 在 18 项重建、真实感与身份一致性指标中的 15 项上取得最佳结果；在 How2Sign 上，它在全部六项手部指标上同样最优，且这些指标的计算所用评估器独立于其条件输入。其回译 BLEU-4 比最强的生成式基线高出 3.22–3.79 分，并与真实视频仅相差 1.83 分。在一项盲测研究中，八位美国手语母语者有 76–94% 的比较中更偏好 SignDiT 而非各基线方法。此外，无需重新训练，同一渲染器即可接受由文本生成的姿态输入，取得 7.82 的 BLEU-4，而由真实视频驱动的基线方法的得分区间为 6.41–8.23。

---

## 50. DECOY: Decoy Image Pairs for Robust Vision-Language Judge Rewards

**arXiv ID:** 2612.47409 | [PDF](https://arxiv.org/pdf/2612.47409v1)

**作者:** Sajib Acharjee Dip `[一作]` (Virginia Tech), Liqing Zhang `[通讯]` (Virginia Tech)

**通讯引用:** 15895 | [OpenAlex ID](https://openalex.org/A5100741568)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Text` `Multimodality`

视觉-语言模型的训练与模型选择通常依赖一个评判器（judge）来针对图像为每个答案打分，但与图像无关的文本——例如引导性前缀或编造的推理过程——却可能抬高这些分数。现有的补救方法或修改提示词，或向评判器透露标准答案，但仍然只是将一个答案与一张图像进行比对。DECOY 则改为将一个答案同时针对真实图像和一个"诱饵"进行打分，该诱饵是图像的一个编辑副本，其正确答案与真实图像不同；标准答案从不展示给评判器，仅用于构造诱饵。其原理在于：忽略图像的文本对两张图像的契合程度相同，因此在比较中会相互抵消；作者证明，当文本对两张图像的影响相等时，这一性质在对数几率（log-odds）读出方式下是精确成立的。在重新绘制的图表上，使用冻结的 7B 评判器时，即使只对最终答案打分，DECOY 将正确答案排在错误答案之上的频率也达到 0.82 以上，而基线方法最高仅为 0.78。在 best-of-32 的设置下，其对数几率读出方式与直接读取标准答案的评判器之间没有明显差异。然而，当使用 32B 评判器时，G-Eval 和 VQAScore 能够追赶上来，并在严格标签下选出更好的答案；此外，当图表中的数值被显式列出时，所有评判器奖励——包括 DECOY——仍然可能被利用而失效。

---

## 51. Interconnect Studio: A Unified Framework for Constructing, Analysing, Stress-Testing and Publishing Interconnection Networks

**arXiv ID:** 2612.47389 | [PDF](https://arxiv.org/pdf/2612.47389v1)

**作者:** Aymen Takie Eddine Selmi `[一作]` (University of Batna), Mohamed Faouzi Zerarka `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Graph` `Benchmark`

面向并行计算机、数据中心和片上网络的互连网络研究，通常需要一套重复性的工作流程：构建拓扑、计算结构参数、在小规模实例上测试性质、研究故障行为、评估路由算法，以及生成图表和对比表格——这些步骤往往分散在多种工具和一次性脚本之中，从而妨碍了可复现性，并使图表与底层数据脱节。本文提出 Interconnect Studio，一个统一的框架，通过单一引擎覆盖整个工作流程，并提供自包含网页、Node.js 库和命令行工具三种形式。该框架内置 34 个网络族，并提供多种定义新网络的机制，同时支持结构分析、容错分析、嵌入分析、路由分析和仿真分析——包括故障条件下的欧拉回路与最小迹分解——其中见证解在报告前均经过校验，答案被明确标注为精确、有界或未知；此外，它还能从声明式描述生成出版级矢量图和 LaTeX 表格。作者通过与闭式公式值、独立的暴力枚举程序、穷举生成树检验以及迹分解的穷举搜索进行 476 项对比，验证了框架输出的正确性，并以超立方体变体为案例研究展示了其能力。论文中所有网络图形均由该框架自身生成。

---

## 52. Making AI Governance Enforceable through Policy-as-Code Runtime Controls for Financial LLMs

**arXiv ID:** 2612.47399 | [PDF](https://arxiv.org/pdf/2612.47399v1)

**作者:** Victor Chagas `[一作]` (Universidade Federal de Minas Gerais), Wagner Meira `[通讯]` (Universidade Federal de Minas Gerais)

**通讯引用:** 16405 | [OpenAlex ID](https://openalex.org/A5015728115)

**关键词:** `Emerging Technologies` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Finance Related`

本文研究了负责任人工智能原则如何通过"策略即代码"（Policy-as-Code）转化为可执行的运行时控制机制，所谓策略即代码是指以版本化、可执行的形式对生成内容的主张进行有依据性、数值一致性、不确定性以及决策边界评估，同时保留可审计的执行记录。作者利用三个开放权重大语言模型基于真实公司披露文件生成的风险备忘录，对比了仅依赖提示词的安全措施与运行时强制执行及人工复核等场景。研究结果表明，仅靠基于提示词的指令对于重大错误的防护作用是有限的，而运行时策略能够显著减少传递给分析师的严重错误并提升对决策边界的遵循程度；然而，这些收益是以扣留原本有效的信息为代价的，从而揭示出可靠性与效用之间的权衡关系。确定性的审计记录使策略决策具备可复现性，有助于支撑机构层面的问责与监督。作者最终认为，策略即代码推动负责任人工智能治理迈向可度量、可审计的执行阶段，但仍然需要人类判断与组织治理的配合。

---

## 53. ShaderArt: Image-Conditioned Shader Code Generation with Vision-Language Models

**arXiv ID:** 2612.47350 | [PDF](https://arxiv.org/pdf/2612.47350v1)

**作者:** Leeyam Gabay `[一作]`, Michael Werman `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文研究了从输入图像生成视觉准确的着色器代码这一难题；在这一任务上，GPT、Gemini 等最先进的视觉-语言模型均表现不佳，原因在于其训练过程将代码作为文本进行优化，而非依据其渲染后的视觉输出进行优化。作者提出了 ShaderArt，该模型基于 Qwen2.5-VL-7B 构建，先使用 LoRA 进行微调，随后采用组相对策略优化（GRPO）进行强化学习，并设计了"渲染-比较"式 CLIP 奖励，在训练过程中提供直接的视觉反馈。作者发现，在每个 GRPO 组内，将策略梯度限制为仅使用得分最高和最低的补全样本、从而中和信息量较低的中间样本，能够取得优于标准强化学习的训练效果。为支持该工作，作者发布了 ShadeSet——首个面向图像条件着色器生成的数据集，包含 18 万个程序化生成的 OpenGL 着色器语言（GLSL）着色器及其渲染输出，涵盖静态与动画两类构图。在 ShadeSet 测试集上，相对于最强的零样本商业基线 GPT-5.5，ShaderArt 将 CLIP 距离降低了 61.1%，将逐像素 L1 距离降低了 30.7%，在动画着色器上的提升幅度更大；据此作者得出结论：对于当前视觉语言模型在图像条件着色器创作中的表现而言，视觉基础（visual grounding）而非代码流畅性是主要瓶颈。

---

## 54. Less Is More: Grounding Patient Simulators in Real Conversations

**arXiv ID:** 2612.47347 | [PDF](https://arxiv.org/pdf/2612.47347v1)

**作者:** Elliot Schumacher `[一作]` (Curai Health), Abhishek Sharma `[通讯]` (Curai Health)

**关键词:** `Computation and Language` `Generation` `Data Synthesis` `Safty and Privacy` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text` `Biomedical Data` `Benchmark`

本文探讨的问题是：患者模拟虽能在不涉及真实患者的情况下，对医疗聊天机器人的准确性与安全性进行规模化、可控的评估，但仅凭临床合理性并不充分，因为不真实的信息公开方式会改变问诊难度，从而扭曲对聊天机器人性能的评估。作者在相同病例情境描述（vignette）条件下，系统比较了基于提示工程与经过微调的开源权重患者模拟模型，并以真实患者—AI对话作为参照，通过每条消息所披露的临床发现、相对于真实对话的诊断收敛程度、情境一致性以及基于判别器的回复可区分性指标来评估其行为保真度。研究发现，依据真实患者的信息披露情况和回复长度测量对提示词进行优化，可减少基础提示所产生的过度信息披露，而经过微调的模型与真实患者的信息披露模式最为接近；在一项针对中文儿科问诊的仅提示词层面的比较中，进一步显示了使指令适配目标人群的价值。在下游测试中，经过改进的微调模拟模型能够引发更长的问诊过程，并在每次问诊中暴露出明显更多由评估者识别出的医生错误，这支持了如下结论：行为保真度对聊天机器人评估至关重要，且患者模拟模型应针对其拟代表的目标人群进行校准。

---

## 55. Asymptotically Optimal Epistemic Groupwise Maximin Share Allocations

**arXiv ID:** 2612.47461 | [PDF](https://arxiv.org/pdf/2612.47461v1)

**作者:** Saar Cohen `[一作]` (University of Oxford), Michael J. Wooldridge `[通讯]` (University of Oxford)

**通讯引用:** 45731 | [OpenAlex ID](https://openalex.org/A5065393757)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了在每个智能体仅知晓自身所获物品束而不知他人所获束的情形下不可分割物品的公平分配问题，重点关注认知性群体极大极小份额公平（EGMMS），该概念要求对每个智能体而言，剩余物品在分配给其他智能体时，她在其所属的每一个群体中都能获得至少相当于其极大极小份额的价值。尽管此类群体的数量随智能体人数呈指数增长，作者证明：对于具有可加性效用的 $n$ 个智能体， goods（物品）或 chores（任务）的分配中总存在一种方案，使每个智能体的损失至多为 $O(1/\log n)$ 的比例，该保证在渐近意义上是最优的，并且即便智能体只需与全体人群作比较，它也改进了已知的最佳界。这意味着在最坏情形下，满足指数多次比较与满足单次比较在本质上并无难易之分；并且若效用取自某一固定尺度，则在足够大的人群中完全不会产生损失；所有此类分配均可在多项式时间内计算得到。其关键技术是将两个智能体的偏好合并为单一的划分，其中每一部分都能被许多智能体所接受。不过作者也给出了一个边界情形：当要求精确公平时，群体间的比较可能确实产生影响，因为存在这样的情形——所有智能体相对于全体人群以及相对于每一个个体智能体都能得到满足，但相对于每一个群体却无法同时得到满足。

---

## 56. Human-in-the-Loop, Telemetry-Assisted Risk Assessment for Cyber and AI Risks

**arXiv ID:** 2612.47437 | [PDF](https://arxiv.org/pdf/2612.47437v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Cryptography and Security` `Safty and Privacy` `Time Series`

本文旨在应对组织在快速采用人工智能而未进行充分风险评估时，往往忽视传统网络安全风险与新兴人工智能相关风险的难题。作者在现有基于资产的网络安全风险评估工具基础上提出改进方案，将CIS Controls v8.1（实施组1）与谷歌的安全人工智能框架（SAIF）相整合，把人工智能风险纳入CIS v8.1所定义的六个现有资产类别，并由此生成56项安全控制措施和40个针对人工智能的评估问题。该系统接收来自硬件防火墙（Red Piranha Limited公司的Crystal Eye 20）的遥测数据，并将其转化为针对依据CIS v8.1与SAIF控制框架构建的具体问题的建议响应。一个实现了26条规则的原型系统将实时防火墙遥测数据与各类资产对应的安全控制问题相关联。人工监督仍是流程的核心：操作员必须对源自实时遥测数据的洞察进行验证，随后系统依据先前已发表的方法自动识别现有风险并分配相应的风险等级估计值。

---

## 57. Same Hardware, New Trust: Towards Post-Quantum Secure Boot with U-Boot

**arXiv ID:** 2612.47454 | [PDF](https://arxiv.org/pdf/2612.47454v1)

**作者:** Sai Siril Ganjai `[一作]` (Eaton Corporation), Ajesh Koyatan Chathoth `[通讯]` (Eaton Corporation)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency`

能够破解基于RSA的固件认证体系的量子计算机，对依赖经典签名算法的不可变引导只读存储器（Boot ROM）所保护的嵌入式设备安全构成威胁，而将后量子密码学适配到此类受限环境中极具挑战。本文在U-Boot中实现并评估了面向引导只读存储器仍采用经典签名的嵌入式设备的ML-DSA-65内核认证方案。该方法从自签名X.509证书中提取签名公钥，将完整DER编码的 subject 公钥信息（SPKI）的SHA-256摘要与独立提供的哈希值进行比对，并验证分离式的内核签名；作者还提出了一种两阶段部署协议，将受保护的哈希值预置与ML-DSA强制验证的启用分离开来。在树莓派4型B上，对一个28,916,224字节的未压缩内核进行验证，使用RSA-2048耗时283毫秒，使用ML-DSA-65耗时1,925毫秒，即ML-DSA-65路径约慢6.8倍；然而，这些测量值同时包含了证书解析、SPKI哈希计算和公钥固定值比对以及签名验证，因此并未单独分离出签名算法本身的开销。作者明确指出，实验使用了未经签名的U-Boot以及从SD卡加载的未受保护的哈希值，其结果刻画的是研究原型中的内核认证过程，而非确立完整的链式后量子安全引导。

---

## 58. "I Can Make Anything": How Vibe Coding Shapes Co-Design Dynamics with Children

**arXiv ID:** 2612.47427 | [PDF](https://arxiv.org/pdf/2612.47427v1)

**作者:** Daeun Hwang `[一作]` (University of Washington), Jason Yip `[通讯]` (University of Washington)

**通讯引用:** 4832 | [OpenAlex ID](https://openalex.org/A5074349824)

**关键词:** `Human-Computer Interaction` `AI Code Assistant` `Large Language Model` `Text` `Multimodality`

共同设计中的儿童常常面临其设计想法与实际能够构建之物之间的落差，这一落差传统上依靠成人的技术中介来弥合，但这也限制了儿童主导最终成品能力。为探究氛围编码（vibe coding）可能如何改变这一态势，作者开展了一项为期五次会话的探索性研究，将氛围编码引入一个代际设计小组中与6至11岁儿童共同设计，儿童通过自然语言主导成品的创造，而成人则围绕儿童的指令性控制重新调整自身角色。研究发现，儿童想法与成品之间的落差已不再主要取决于儿童能够亲手构建什么，而在于AI如何解读他们的表述；系统的不精确性、视觉不匹配以及模态限制带来了新的障碍，仍然需要成人提供关系性支持。本研究贡献了一个探索性框架，用以描述氛围编码的技术特性如何塑造成童关系动态，记录了儿童在未接受明确指导的情况下发展出的与AI协作的策略，从理论上考察了既有共同设计模型在AI中介执行情境下的适用性，并为在共同设计场景中融入氛围编码提供了实践指引。

---

## 59. Learning What to Trust: From Heterogeneous Operational Feedback to Calibrated Reasoning-Enabled Security Triage

**arXiv ID:** 2612.47400 | [PDF](https://arxiv.org/pdf/2612.47400v1)

**作者:** Diana-Nicoleta Grigore `[一作]` (CrowdStrike), Ruxandra-Maria Caba `[通讯]` (CrowdStrike)

**关键词:** `Cryptography and Security` `Classification` `Anomaly Detection` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Chain-of-Thought` `Text`

安全运营中心面临一个瓶颈：告警数量经常超出分析人员的审查能力，然而已处置工单中所蕴含的监督信息——判定结论与佐证性评论——虽然丰富，却因不完整、不同安全厂商之间存在异构性以及分析人员之间质量参差不齐而难以有效学习利用。本工作将此类运营反馈转化为一个分诊模型，该模型可返回判定结论、可路由的置信度估计以及可审查的推理轨迹。作者设计了一套大语言模型评审机制，从一致性、证据支撑和独立复现判定三个维度对工单进行评分；这些信号具有双重用途，既用于筛选训练数据，又通过评审模型给出的解释以零额外成本实现推理监督。作者进一步通过一种几何引导的逐模块合并方法，将分别训练的分类适配器与推理适配器组合起来，且不增加任何推理开销。在实验结果中，基于评审模型的数据筛选相比规模匹配的随机筛选在宏平均F1上提升了4个百分点，而该合并策略在恢复分类器高置信度准确率的同时，保留了其他合并策略会削弱或消除的推理轨迹。

---

## 60. One Trajectory, Whole-Body Control

**arXiv ID:** 2612.47406 | [PDF](https://arxiv.org/pdf/2612.47406v1)

**作者:** Zhongxiang Lei `[一作]` (Beijing Institute of Technology), Xuesong Li `[通讯]` (Beijing Institute of Technology)

**通讯引用:** 6993 | [OpenAlex ID](https://openalex.org/A5100449091)

**关键词:** `Robotics` `Robotic Intelligence` `Time Series` `Sequential`

本文研究了通过末端执行器轨迹指定来控制人形机器人全身操作时，AI智能体必须提供多少信息。作者提出，对于所研究的动作，只需在初始直立坐标系下给出腕部或踝部的单条带时间参数的XYZ路径即可：策略在空间中跟踪所选端点，同时将其余三个维度作为身体相对姿态的提示；在具备理想本体感觉的仿真中，机器人可由关节与惯性信号估计基座位移，无需外部动作捕捉。智能体不规定步态、基座运动、关节轨迹或末端执行器姿态。在仿真实验中，经逆运动学前采样的手部路径在等长条件下分别覆盖了左、右手5厘米网格单元的83.4%和82.4%，仿真的G1机器人可书写宽达4.45米的字迹。然而，在880,873帧目标超出初始可达范围的数据中，60.6%通过了固定肩部测试的可达范围扩展检验，但仅有16.7%实现腕部误差不超过10厘米，表明其在远距离伸展任务上存在明显局限。使用仿真器基座位移进行诊断性回放后，这些帧的平均误差从38.95厘米降至15.50厘米，提示更准确的基座状态估计可显著改善跟踪效果。在真实硬件上的跟踪精度仍有待验证。

---

## 61. Accuracy can be uninformative: a case study of data provenance in machine-learning credit scoring

**arXiv ID:** 2612.47395 | [PDF](https://arxiv.org/pdf/2612.47395v1)

**作者:** Daniel Nathan Tatchou Nkouindja `[一作]` (University of Ngaoundere), Marcellin Atemkeng `[通讯]` (Rhodes University)

**通讯引用:** 2133 | [OpenAlex ID](https://openalex.org/A5090363326)

**关键词:** `Computational Engineering, Finance, and Science` `Classification` `Data-Centric Learning` `Safty and Privacy` `Tabular` `Agriculture Related` `Finance Related`

本文研究了机器学习信用评分研究中一个被忽视的问题：当数据来源（provenance）不明时，研究所报告的高精度结果可能具有误导性。作者以喀麦隆小农户为案例展开研究，分析了一家小额金融机构的89笔已到期农业贷款数据，这些数据的录入是在贷款结果已知之后完成的。当使用全部录入字段时，五种标准分类器的受试者工作特征曲线下面积（AUC）介于0.94至0.98之间；然而，在剔除信贷员作出的五项无日期标注的判断以及一条疑似包含贷款结果本身的账户记录后，在其余16个不同字段上AUC降至0.80至0.87之间，而一条简单的双条件规则即可达到0.82。作者报告了四项不依赖于字段书写时间的发现：第一，剔除任一单个判断字段后AUC仍保持在0.95以上，但同时剔除全部五个判断字段则降至0.80，这表明通常采用的逐一剔除特征的稳健性检验会遗漏这种集体性依赖；第二，两项简单的诊断性检查——检验字段是否完全相同以及与简单规则进行对比——即可揭示数据来源问题；第三，隐藏性别变量并不能使模型保持中立，因为相关字段仍会携带相同信息；第四，在录入时结果尚未确定的记录可作为对照组，用于识别事后补录的条目。作者还指出，该数据缺乏被拒绝的申请、还款日期和贷款规模信息，每一项缺失都会阻碍某类特定的信贷决策，并据此推导出在提取数据之前应针对每类决策完整采集的记录规格要求。

---

## 62. G-Inverse: Generative Neural Inverse Dynamics for Deformable Objects

**arXiv ID:** 2612.47370 | [PDF](https://arxiv.org/pdf/2612.47370v1)

**作者:** Qiuyi Ding `[一作]` (University of Michigan), Yizhou Zhao `[通讯]` (Carnegie Mellon University)

**通讯引用:** 4975 | [OpenAlex ID](https://openalex.org/A5101403543)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Optimization` `Auto Encoder` `Sequential` `Time Series` `Physics Related`

从一段观测到的运动序列推断可变形三维物体在新物理交互下的响应是极具挑战性的，因为观测轨迹将物体固有的材料属性与其初始状态和外部条件纠缠在一起。现有的逆向物理方法通常通过复现观测来恢复某个预定义材料模型的参数，但这并不一定能得到一个在所展示交互之外仍然有效的响应模型。为解决这一问题，本文提出了G-Inverse——一个生成式神经逆向物理框架，它能够在单次前向传播中从观测到的四维序列推断出物体物理行为的可复用表征，无需测试时优化。该方法将预训练的神经变形表征与在紧凑变形坐标空间中运行的物理模拟器相结合，使得推断出的动力学上下文可以被复用于在新物理条件下生成三维运动，而无需对目标轨迹进行拟合。该框架在模拟环境和真实环境中的多种可变形物体上均展示了其有效性。

---

## 63. Photorealism Is Overrated: Cheap 2.5D Synthesis Matches Path-Traced Rendering for SKU Recognition from Thumbnails

**arXiv ID:** 2612.47361 | [PDF](https://arxiv.org/pdf/2612.47361v1)

**作者:** Balakumaran Nandagopal `[一作]` `[通讯]` (Snap2Insight), Balakumaran Nandagopal (Snap2Insight)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Data Synthesis` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Image` `Mesh` `Benchmark`

本文研究了在没有标注货架图像的条件下，仅凭单张整包商品缩略图训练库存单位（SKU）分类器这一难题，并考察该任务究竟需要多高的渲染真实感。所提出的合成流程刻意保持低成本：将缩略图的轮廓转换为薄网格，用单纯形噪声使其皱褶变形，再由 Blender 的实时光栅化器在少量灯光和若干旋转角度下渲染，每张图片约耗时 0.1 秒，且无需任何针对具体产品的三维模型。在一个包含 190 种咸味零食 SKU、于真实零售货架拍摄的基准数据集上，仅用这些合成数据训练的小型 DINOv3 分类器取得了 84.5% 的 top-1 准确率，优于对缩略图做二维增强（70.0%）和剪切粘贴式合成（74.3%）。一项受控对比显示，使用路径追踪渲染与使用实时光栅化器渲染所得分类器的准确率仅相差 0.1 个百分点——远小于不同训练随机种子之间的波动——而路径追踪版本的渲染耗时约为其五倍，却未带来任何准确率收益。作者发现，训练策略远比照片级真实感重要：数据增强和 mixup 损失各自都能带来若干个百分点的准确率提升。与标注的真实数据相比，这些合成渲染图的价值相当于每个 SKU 超过一张但不足五张真实货架裁剪图，并且即便已有五张真实裁剪图可用时，它们仍能提供额外收益。作者公开了代码、两套数据集（缩略图、渲染图和真实货架裁剪图）以及所有运行的预测结果。

---

## 64. QuRepair: Diagnosis-Guided LLM Repair for Multi-Framework Quantum Software

**arXiv ID:** 2612.47351 | [PDF](https://arxiv.org/pdf/2612.47351v1)

**作者:** Ali Slim `[一作]` (American University of Beirut), Ammar Mohanna `[通讯]` (American University of Beirut)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Anomaly Detection` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark` `Physics Related`

尽管大语言模型在经典程序修复任务中已展现出强大性能，但量子程序因其特有的量子操作、语义和编程框架而带来了独特挑战。为此，本文提出了 QuRepair——一个结构化的量子感知修复框架：其中静态代码检查（linter）诊断信息、API 证据与量子语义规则共同输入决策模型（Jev），生成结构化的类型化诊断结果，随后由独立的修复用大语言模型依据该诊断结果和文本化的电路渲染表示对程序进行迭代修复。为便于可控评估，作者提出了一种跨框架的故障注入方法，覆盖 Qiskit、Cirq、PennyLane 和 OpenQASM 四个框架：故障按其预期效果进行定义，并通过规范源变异与验证式翻译实现跨框架对齐，其中 API 类故障通过框架特定的变异来实现；此外，还采用真实世界的 Bugs4Q-Robust 故障作为独立的外部评估。在对五种通用及量子专用基线方法的评估中，作者发现现有方法在不同框架间表现差异显著，且在处理量子语义类故障（如相对相位错误和非对易操作顺序错误）时尤为乏力。以 GPT-4o 作为底层模型时，QuRepair 取得了 62.83% 的总体修复成功率，比最强基线的 47.04% 高出 15.79 个百分点，并在三个框架上取得最高成功率，在 OpenQASM 上与最强基线持平。在真实世界的 Bugs4Q-Robust 故障上，QuRepair 以 72.4% 的成功率领先于次优方法的 62.1%，在 29 个任务中成功修复 21 个（对比 18 个），且其相对直接修复的优势在四种不同的底层大语言模型上均持续存在。消融实验结果表明量子语义证据具有实质性贡献，移除该项会使修复成功率下降 7.40 个百分点。相关代码与基准测试产物已公开发布。

---

## 65. Stability-Aware Architecture-Based Self-Adaptation using Probabilistic Model Checking of Stochastic Games

**arXiv ID:** 2612.47459 | [PDF](https://arxiv.org/pdf/2612.47459v1)

**作者:** Maria Salama `[一作]` (University of Birmingham), Rami Bassoon `[通讯]` (University of Birmingham)

**关键词:** `Software Engineering` `Optimization` `Safty and Privacy` `Benchmark`

自适应软件架构必须在运行时满足服务质量（QoS）需求，同时还要保证自适应过程本身的质量——这一联合关注点被称为"架构稳定性"，而此前尚无形式化机制能够以统一且具备形式化基础的方式合成同时兼顾这两个维度的自适应策略。本文提出一种基于随机多人博弈（SMG）概率模型检验的稳定性感知自适应方法，将自适应系统及其环境建模为双人博弈，并利用基于长期期望报酬的 rPATL 多目标查询来合成满足 QoS 需求的自适应策略。自适应质量通过一系列既有的稳定性指标进行经验性评估，包括自适应频率、自适应开销、资源超调以及响应时间满足率（作为系统趋于稳定行为的指标）。该方法在 PRISM-games 2.0 中实现，并采用 RUBiS 基准测试在 1998 年世界杯工作负载趋势下进行评估。实验结果表明，所合成的策略在对抗性工作负载条件下能够满足全部三项质量需求，在质量需求满足度方面优于基线自适应方法，并在各项既定稳定性指标上提升了自适应质量。

---

## 66. CausalMix: Benchmarking Hybrid Causal Discovery with Language Models

**arXiv ID:** 2612.47348 | [PDF](https://arxiv.org/pdf/2612.47348v1)

**作者:** Yuen Chen `[一作]` (University of Illinois Urbana-Champaign), Han Zhao `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Tabular` `Graph` `Multimodality` `Benchmark`

本文研究了将数值数据与大语言模型中编码的先验知识相结合能否改进因果图恢复这一问题；该问题的复杂性在于，当变量名与样本指向同一张图时，仅凭正确的预测无法揭示模型究竟依赖了哪一类信息来源。作者将混合因果发现形式化为从语义信息、数值证据或二者共同进行图恢复的任务，并提出了CausalMix——一个仿真与评测套件，可在固定另一来源的同时改变其中一种来源。在对七个大语言模型、31张因果图进行的基准测试中，他们发现为元数据添加样本可将GPT-6-Astra的平均有向边F1值从53.32%提升至62.63%，超过了在所有图上都表现最好的纯数据方法GIES所达到的59.48%。在两种方法使用相同完整样本预算的21张图上，仅使用元数据时GPT-6-Astra落后于GIES（59.18%对69.61%），但在加入样本后则优于GIES（74.65%）；该模型在小图上表现领先，在中图上可与经典方法匹敌，但在大图上准确率急剧下降——在11个完整预算的提示中，仅有一个能容纳进其上下文窗口。进一步的分析表明，在使用匿名标签时，干预样本有助于GPT-6-Astra区分因果方向；但当因果关系被改变而变量名保持不变时，模型虽能拒绝大多数过时的边，却只能恢复52.13%的新边，凸显了用相互矛盾的数值证据推翻先验知识的困难。这些发现引出了构建此类模型时的四个开放性问题：使模型能够在大规模数据集上进行推理，并识别出数值证据何时足以促使修正先验知识。

---

## 67. Do Reported Gains Exceed Seed Noise in RL Post-Training of LLMs?

**arXiv ID:** 2612.47345 | [PDF](https://arxiv.org/pdf/2612.47345v1)

**作者:** Ziyuan Wang `[一作]` (Duke University), Chu Wang `[通讯]` (Accentrust)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Data-Centric Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Supervised Fine-Tuning` `Text` `Review/Survey Paper`

本研究考察了大语言模型强化学习后训练领域中频繁报告的性能提升，在多大程度上得到了独立训练运行证据的支持，以及此类提升与种子噪声（即此类运行之间的变异程度）相比如何。作者从一份公开的强化学习方法清单中，就2025年7月至2026年6月的部分随机抽取了300篇论文，并使用语言模型读者配合统一的操作手册，依据全文对每篇论文的主要对比实验进行分类。在292篇符合条件的论文中，仅有31篇（10.6%）针对主要对比明确报告了重复训练；而在报告了某种形式重复的189篇论文中，有145篇仅重复了评估过程（包括对每个问题采样多个答案进行打分）。在主要对比为准确率、成功率、通过率或胜率差异的240篇论文中，提升幅度（定义为所提方法的得分减去其最强训练基线的得分）的中位数为1.9个百分点。为将这些提升置于种子噪声的背景下加以考察，作者从30篇论文中汇编了823个已发表的种子噪声估计值，整理成按模型规模和任务组织的表格，并采用每篇论文的标准差中位数；在至少有三篇来源论文的八种设置中，跨论文的中位数介于0.60至3.26个百分点之间。作者依据模型规模、任务类型以及得分是否为多个基准的平均值，将其中117项提升与表格进行匹配，发现在匹配论文的中位离散度下，117项中有44项（37.6%）超过了两种方法之差的1.96倍标准误，但这一比例随离散度变化极大，从最低离散度时的63.2%降至最高离散度时的1.7%，这意味着对于其中72项提升而言，其是否超过种子噪声完全取决于所假定的已发表离散度取值。该论文提供了一条曲线，展示了在假定不同离散度下，全部240篇论文中具有显著提升的提升所占比例如何变化，并将相关代码与变异度数据作为附件文件发布。

---

## 68. What You See Is What You Fix: Measuring the Blind Spots of Concept Drift Adaptation

**arXiv ID:** 2612.47456 | [PDF](https://arxiv.org/pdf/2612.47456v1)

**作者:** Eunjin Roh `[一作]` (Oregon State University), Sanghyun Hong `[通讯]` (Oregon State University)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Domain Adaptation` `Data-Centric Learning` `Safty and Privacy` `Tabular` `Benchmark`

基于机器学习的恶意软件检测器会随着恶意软件和良性软件的演化而性能退化，这一现象被称为概念漂移。尽管过去十年间已有大量研究提出了利用新样本更新检测器的自适应技术，但更新之后仍会遗漏部分恶意软件。本文 investigates 其原因，首先指出现有自适应技术尽管各不相同，却都依赖两个假设：检测器对其漏报样本存在不确定性，以及这些漏报样本相对于训练数据而言是新颖的。作者针对这两个假设分别设计了度量指标，并在四个广泛使用的恶意软件数据集上开展了测量研究，发现两个假设均并非始终成立：检测器对某些漏报样本可能是高度自信的，且许多漏报样本的新颖性并不高于其他新到达的样本。进一步分析表明，问题根源在于数据集本身而非自适应技术——例如，某些恶意软件的特征与早期良性样本完全相同。这些发现揭示了概念漂移下可靠性度量方式存在的缺口，因为现有度量无法刻画检测器在有限审查预算内发现自身漏报样本的能力，作者将这种能力称为"失效可发现性"。为展示这一缺口，作者构建了DASS——一种可在现有自适应技术之间进行选择选择的测试工具；DASS在每个数据集上都能逼近最优技术的检测性能，但其审查过程却无法可靠地发现更新后仍然残留的漏报样本。论文最后讨论了提升自适应技术失效可发现性的可行途径。

---

## 69. Zero-shot Puncture Detection for Soft Robots with a Single IMU

**arXiv ID:** 2612.47452 | [PDF](https://arxiv.org/pdf/2612.47452v1)

**作者:** Tejonidhi R. Deshpande `[一作]` (Georgia Institute of Technology), Tingyu Cheng `[通讯]` (University of Notre Dame)

**关键词:** `Robotics` `Classification` `Anomaly Detection` `Robotic Intelligence` `Time Series`

软体机器人在从手术机器人到搜索救援等广泛应用中虽具备安全、柔顺交互的潜力，但其硅胶气动执行器仍易被刺穿，从而改变形态并破坏控制。本工作研究如何利用单个表面安装的六轴惯性测量单元（IMU）识别哪个气腔发生了刺穿，由于已部署的机器人无法提供带标签的故障数据，因此需要采用零样本检测方法。作者构建了18个无量纲且与具体领域无关的脉冲响应比值作为刺穿检测特征，并证明该方法能够在3种不同软体机器人形态和4种不同材料下高精度地识别被刺穿气腔的位置，为自诊断软体机器人系统建立了一条可扩展的技术路径，推动了具身智能中自主韧性的发展。

---

## 70. SLMesh Guard: A Small-Model Security Gateway for AI Agents, With a Study of Prompt-Injection Detection on Tool Calls

**arXiv ID:** 2612.47444 | [PDF](https://arxiv.org/pdf/2612.47444v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Cryptography and Security` `Safty and Privacy` `Anomaly Detection` `Adversarial Attack` `Transformer` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

能够读取不可信内容并调用工具的人工智能智能体易受提示注入攻击，其中隐藏文本可能使智能体转而对抗其使用者。作者提出了 SLMesh Guard，这是一个开源安全网关，开发者只需更改一个基础 URL 即可接入，它可对数据加以遮蔽，使用小型 CPU 分类器和规则检查智能体工作的四个阶段，并通过一个可读的策略文件决定每个动作，检测过程不依赖任何大语言模型。在 AgentDojo 的一项实际测试中，使用一个本地智能体模型和一种攻击方式时，成功攻击次数从 914 次中的 79 次降至仅使用关键词规则时的 69 次，加入分类器后降至 11 次；不过作者指出，各实验组并未对相同比例的输出进行随机遮蔽，因此这一降幅无法与遮蔽本身的效果清晰区分开来；在攻击下完成的任务数从 274 降至 162。在一项匹配测试中，分类器将 45% 的无害语句和工具输出中 56% 的无害请求标记出来，这一比率与某公开检测器相当。在结构化工具调用方面，一个在公开注入文本上训练的 DeBERTa-v3-small 分类器标记了作者产生的 200 个无害工具调用中的 170 个，以及 AgentDojo 产生的 165 个中的 111 个，表明存在大量误报；然而，将工具调用样本加入训练数据后，各随机种子下的误报数降至 0–14 和 5–10，尽管三个种子中有一个未达到其预先设定的标准。某公开检测器仅标记了 165 个 AgentDojo 工具调用中的 7 个，说明误报问题并非普遍存在。默认情况下，工具调用注入的发现仅被记录而不进行拦截。所有通过标准均在测试前确定，发布的模型均为单次运行结果，作者公开了代码、模型权重和全部结果。

---

## 71. Do Successful World Model Rollouts Survive Action Replay? A Paired Analysis of Vision-Language-Action Policies in LIBERO

**arXiv ID:** 2612.47436 | [PDF](https://arxiv.org/pdf/2612.47436v1)

**作者:** Bojun Long `[一作]` (University College London), Zezhi Tang `[通讯]` (University College London)

**关键词:** `Robotics` `Robotic Intelligence` `Classification` `Anomaly Detection` `Vision-Language-Action Model` `World Model` `Video` `Image` `Multimodality` `Sequential` `Benchmark`

本文考察了视觉-语言-动作策略在WoVR提供的视觉反馈下生成的动作序列——这些序列被视觉奖励模型判定为任务完成成功——当在LIBERO模拟器中从相同初始状态以开环方式重放时是否真正成功。在4,500条此类序列中，27.0%（95%场景自助法置信区间为25.2%–28.8%）在重放时失败；而同一策略若被允许根据这些失败重放的起始状态所对应的模拟器观测进行响应，则在71.3%的试验中取得成功，凸显出已记录动作序列的可靠性与策略在反馈下完成任务的能力之间存在显著差距。在视觉上被接受的OpenSora生成轨迹中同样观察到重放失败，且人类观察者在预测成功与否时经常出错，即便他们随后能够在成对视频中识别出差异。为解决这一问题，作者检验了同一任务的历史执行记录能否在重放前提供额外证据：在LIBERO-Goal上，利用每个任务60次历史试验的任务特定逻辑回归与最近邻投票方法，能够在留出初始状态上检测出更多失败案例，但代价是误拒部分成功序列；不过在LIBERO-Spatial上，改进的证据较弱。

---

## 72. Still Vulnerable: Characterizing Recurring WebView Issues in Sensitive Android Domains

**arXiv ID:** 2612.47428 | [PDF](https://arxiv.org/pdf/2612.47428v1)

**作者:** Dimitrios Dafnis `[一作]` (University of Southern Denmark), Abhishek Tiwari `[通讯]` (University of Southern Denmark)

**关键词:** `Software Engineering` `Safty and Privacy`

混合式Android应用通过WebView及相关框架将原生代码与Web内容相结合，而在敏感领域中，这一边界往往承担着身份认证、敏感数据处理和面向用户的工作流程，一旦出现故障将造成严重后果。为刻画开发者实际遇到并修复的混合式应用特有问题，作者对涵盖12个敏感领域的开源Android代码仓库开展了实证研究，从387个仓库中人工确认了2,205个混合式特有问题，并检查了其问题报告、讨论记录与关闭产物。研究发现，故障反复出现在WebView回调、框架封装层、URL与Intent处理、JavaScript桥接以及安全配置等环节，并据此归纳出一组缺陷模式与修复模式。为检验其普适性，作者将这些模式编码为一款轻量级工具HybridFixer，并应用于F-Droid仓库中的2,346个混合式应用，共报告了分布于362个应用中的695个问题；其中164个已向开发者提交并附上建议修复方案，开发者目前已接受74个问题的拉取请求，这表明所挖掘的模式能够有效捕捉开源Android应用中的常见缺陷及其缓解方式。

---

## 73. When the Ground Gives Way: Closed-Loop Foothold Planning with Predicted Foot Placement and Contact-Guided Recovery

**arXiv ID:** 2612.47421 | [PDF](https://arxiv.org/pdf/2612.47421v1)

**作者:** Hao Zhang `[一作]` (Westlake University), Yaochu Jin `[通讯]` (Westlake University)

**关键词:** `Robotics` `Robotic Intelligence` `Image`

一个看似稳固的落脚点，可能仅在足式机器人将体重转移至其上时才发生下沉或滑移，这可能导致机器人虽保持直立却无法迈出下一步。针对机器人如何撤回受影响的脚、重建支撑并继续朝原目标前进的问题，作者提出了一种闭环落脚点规划器，该规划器对前进步态与恢复步态均使用同一固定的落脚点跟踪控制器。该规划器将深度图像提供的地形几何信息与近期的运动及接触历史相结合，对每个候选步态预测落足位置、机体运动、落在目标附近的概率以及在该处承载的可行性，并据此选择腿部与落脚点，同时验证另一条腿能否随后跟进。即使在触地之后，规划器仍可修正其选择：若接触反馈表明地面正在塌陷，它会中断该步态，并规划返回到同一只脚此前曾承载体重的可达位置，在确认稳定支撑后再恢复前进规划。在仿真的四足机器人上，于三种混合地形布局（起伏楼梯、单梁与双梁之间的过渡、间距不规则的踏石）中进行评估，启用中途步态恢复的规划器使机器人在八次撤回后每一次都能重建支撑并用另一条腿完成步态，在存在易塌陷落脚点的六条路线上全部到达目标；而若将恢复延迟至步态结束才进行，六条路线中仅有一条能到达目标。

---

## 74. Hardness Is Not Enough: What Contrastive Error Audits Identify

**arXiv ID:** 2612.47423 | [PDF](https://arxiv.org/pdf/2612.47423v1)

**作者:** Dimitrios Diakoloukas `[一作]`, Andreas L. Symeonidis `[通讯]`

**关键词:** `Machine Learning` `Anomaly Detection` `Data-Centric Learning` `Explainability and Interpretability` `Contrastive Learning` `Image` `Graph`

本文研究了这样一个问题：对比式错误审计器（即依据与合成扰动的相似程度对候选池中的条目进行排序的工具）是否能够被所用扰动的难度或合理性可靠地引导。作者证明了一个根本性的理论结果：任何仅由总体测试难度计算得到的准则，都无法为这类审计器对真实错误的排序质量提供保证。具体而言，在候选池、错误流行率、表示以及真实错误过程均保持固定的条件下，两种扰动可以拥有完全相同的二元测试区域（因而拥有相同的最优ROC曲线、相同的每一二元贝叶斯风险以及相同的任意f-散度），但它们的最优打分却对真实错误分别给出最优排序和恰好相反的排序。这一结论在任何具有非常值错误后验的无原子候选池上、在每一个连续的难度水平上都成立，而在有限候选池上则存在一个精确的准则可以判定其成立与否。作者进一步表明，保真性（fidelity）而非难度才是充分性质：审计遗憾可由扰动分布与错误分布之间的排序差异（至多为总变差距离）加上对比式AUC的损失所界定，并且具有代表性的错误标签可支持在彼此独立固定的多个审计器之间进行选择。在实证方面，交叉检测器干预实验（包括一项预先设定的重复实验）显示出依赖于错误的扰动偏好：对于FB15k-237上的两个检测器，这种偏好在所有测试的异常比例和所有随机种子下均持续存在，图像实验则在测量难度相匹配的条件下呈现出同样的依赖性。在涉及人类错误的研究中，更难的扰动在某些情形下审计效果更差、在另一些情形下则更好，这进一步印证了如下结论：合成扰动应当针对目标错误过程加以论证，并在使用相同标签拟合的对照方法的配合下，在留出的目标错误上进行评估。

---

## 75. Outcome Testing and Grounding for Action-Conditioned Video World Models

**arXiv ID:** 2612.47408 | [PDF](https://arxiv.org/pdf/2612.47408v1)

**作者:** Sajib Acharjee Dip `[一作]` (Virginia Tech), Liqing Zhang `[通讯]` (Virginia Tech)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Explainability and Interpretability` `Robotic Intelligence` `World Model` `Video` `Benchmark`

本文研究了一个问题：如何验证动作条件视频世界模型所想象的未来是否真正反映了特定原因的结果。作者指出，现有测试方法要么只对画面外观打分，要么对 loosely matched（宽松匹配）的样本进行比较，而都不检验因果特异性。作者提出了"危险孪生"（hazard twins）这一测试机制：每个孪生对由从同一保存状态出发的两段模拟片段组成，二者仅在导致掉落、滑移或推动的动作维度上有所不同，因此忽略该原因的模型得分不可能高于随机水平。用该测试评估四种视频世界模型（三种经 LoRA 微调、一种零样本运行）时，它们对物体位置的判断不超过随机水平；将其中一个模型的训练量增加八倍也未带来明显提升，而当结果被反转时 FVD 几乎没有变化。作为一种探测手段，作者使用了结果接地（outcome grounding）方法，即把接触模型预测的物体运动轨迹输入视频模型，随后由基于轨迹的评判器读取结果，其 AUROC 最高可达 0.81，而在真实片段上为 0.87；若把每段片段替换为其孪生对的轨迹，结果即被反转。对于掉落任务，这一增益在未见任务上依然成立，但对滑移任务则不成立，而且仅凭预测轨迹本身也能取得比视频更好的读取效果。

---

## 76. Neither Prefixes nor Expansions: Learning and Mixing Sparse Representations of Text Embeddings

**arXiv ID:** 2612.47407 | [PDF](https://arxiv.org/pdf/2612.47407v1)

**作者:** Francesco Caporali `[一作]` (Princeton University), Arshit Gupta `[通讯]` (Princeton University)

**关键词:** `Computation and Language` `Compression` `Representation Learning` `Computational Efficiency` `Transformer` `Mixture of Experts` `Contrastive Learning` `Text`

基于文本嵌入存在大量表征冗余这一证据（如 TurboQuant 等量化方法以及 Matryoshka 表征学习等降维方法所揭示的那样），本文探讨了在文本嵌入中施加极端稀疏性的难题：已有方法要么将信息集中于预先设定的前部维度（如 MRL 和 Matryoshka-Adaptor 等基于前缀的方法），要么将嵌入投影到更高维空间以识别稀疏的表征轴（如对比稀疏表征 CSR 及其后续版本 CSRv2）。作者认为这两种策略均无必要，转而提出在任意基础模型之上训练一个轻量级适配器，称为稀疏化专家（Sparsified Expert，SE），其采用加权 top-k 目标函数，从而在原始嵌入维度内产生弹性稀疏表征，而无需前缀集中或维度扩展。由于极端稀疏性往往以牺牲通用性为代价来换取任务特定的性能，作者进一步提出了稀疏化专家表征混合方法（Mixture of Representations from Sparsified Experts，MORSE），通过融合多个 SE 的表征，在保持稀疏性的同时恢复通用性。在三个基础模型上的实验表明，SE 在超低维度下优于已有方法，且 MORSE 相比单个 SE 以及多语言 SE 提升了跨语言通用性，揭示出表征稀疏性与通用性之间存在一条帕累托前沿。

---

## 77. A Systematic Study of Long-Context Streaming Audiovisual Memory Representations for Embodied Agents

**arXiv ID:** 2612.47401 | [PDF](https://arxiv.org/pdf/2612.47401v1)

**作者:** Haochen Zhang `[一作]` (Carnegie Mellon University), Luca Carlone `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Computational Efficiency` `Robotic Intelligence` `Audio` `Video` `Multimodality` `Benchmark`

本文研究了对于必须在有限存储与延迟约束下实时更新和查询持久化视听记忆的长期具身智能体而言，何种记忆表征才是有效的。作者指出，现有的记忆表征方案通常仅在一两个指标上进行评估，且往往是在全上下文、非流式的设定下进行的，这使得有意义的比较十分困难。为解决这一问题，他们设计了一套系统化的评估协议，将现有的流式视听记忆方法归纳为隐式、原始、结构和混合四类范式，从每一类别中选取具有代表性的最先进方法，并通过准确性、保持性、强化性和可塑性来衡量记忆保真度，同时考察存储开销、读写延迟等效率指标。应用该协议后，作者发现不同表征范式在保真度与效率之间存在明显的权衡关系，并识别出当前最优方法中的不足。最后，他们针对综合表现最佳的方法定位其记忆保持瓶颈，并设计了一种扩展方案，在保持高效运行的同时提升了记忆保持能力。

---

## 78. GeoModRank: A Controlled Study of Self-Supervised Spatial Embeddings for Multimodal Geospatial Interpolation

**arXiv ID:** 2612.47387 | [PDF](https://arxiv.org/pdf/2612.47387v1)

**作者:** Ocheme Anthony Ekle `[一作]` `[通讯]` (Tennessee Technological University), Ocheme Anthony Ekle (Tennessee Technological University)

**关键词:** `Machine Learning` `Representation Learning` `Data-Centric Learning` `Graph Neural Network` `Auto Encoder` `Multimodality` `Graph` `Tabular` `Benchmark`

地理区域的自监督嵌入正日益被用作环境与预测健康任务的通用输入，但其表观收益中究竟有多少来自"学习"本身仍不明确。为考察这一问题，作者提出了GeoModRank——一种模态感知的图神经网络，通过掩码重建并辅以拉普拉斯平滑项进行训练，并在20个独立生成的合成数据集上对其嵌入进行区域级插值评估（这些数据集中数据生成过程与不可约噪声均已知）。GeoModRank配合岭回归在坐标插值上优于反距离加权、K近邻和核回归，误差控制在噪声下限的2%以内；然而这一优势并不能分离出学习的作用，因为对原始特征及其邻域均值使用岭回归即可达到与GeoModRank相当的效果，而同一网络在随机未训练权重下表现同样良好。此外，当整体留出空间聚类时，邻域均值基线显著优于GeoModRank，表明当嵌入还可访问协变量时，仅基于坐标的基线会高估所学空间嵌入的价值。作者建议在此类研究中采用三项低成本对照——特征感知基线、未训练编码器和空间分块划分，并公开发布了代码与数据生成器。

---

## 79. Causal Mask in One Neuron

**arXiv ID:** 2612.47381 | [PDF](https://arxiv.org/pdf/2612.47381v1)

**作者:** Bin Hu `[一作]` `[通讯]` (University of Maryland), Bin Hu (University of Maryland)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文研究了为何在预训练语言模型中移除因果掩码后，尽管最后一个位置本已能访问完整前缀，下一词预测损失却会急剧上升，并发现这一损失增幅的很大一部分可以通过仅允许任意选定的一个内部词元在所有层中只关注自身来逆转，甚至只需编辑该位置上的一个前馈神经元即可实现。作者证明，仅使用单词元输入即可定位这一关键神经元并确定其激活值。在注意力保持完全双向的情况下，将该神经元在同一位置设置为所确定的固定值，可在14个未添加BOS词元的预训练模型中恢复中位数超过85%的额外损失。

---

## 80. Attention Residuals Work Better with Whole Transformer Blocks

**arXiv ID:** 2612.47402 | [PDF](https://arxiv.org/pdf/2612.47402v1)

**作者:** Yucheng Yuan `[一作]` (Stanford University), Defu Cao `[通讯]` (University of Southern California)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

本文研究了注意力残差（Attention Residuals，简称AttnRes）机制，在该机制中，每个Transformer层并非接收先前注意力与MLP输出的简单求和，而是对这些输出进行注意力加权；文章特别考察了内存与计算高效的Block AttnRes变体（将若干输出归入单一权重之下）相较于为每个输出赋予独立权重的更细粒度Full AttnRes变体，是否必须以牺牲模型质量为代价。作者发现，当分组遵循Transformer块边界时，分组实际上同时提升了质量与效率：在FineWeb-Edu上，Block在涵盖两种模型规模、四倍范围的训练预算以及稠密与专家混合（MoE）两种架构的全部27组配对比较中，验证损失均低于Full，同时将每token的GPU时间减少12%–26%，并在350M参数规模下于全部四项评测任务上提高了零样本准确率。研究进一步表明，保留块边界比分组粒度本身更为重要：即使各层选择的分组数量相同，将一个块内的注意力输出与MLP输出配对，也优于将相邻块的输出进行配对；而将两个完整的块合并时，仍能保留Block相对于标准残差98%的增益，但若将边界偏移一个子层，该增益几乎减半。这些结果确立了残差分组是一种有意义的归纳偏置，并表明完整的Transformer块是沿深度方向进行注意力聚合的自然单元。

---

## 81. SeamForge: Closing the Formal-to-Physical Seam via Automated Dimensional-Nullspace Obstruction Synthesis, Symmetry-Breaking Retraction, and Anti-Gaming Verification

**arXiv ID:** 2612.47360 | [PDF](https://arxiv.org/pdf/2612.47360v1)

**作者:** Dico Angelo `[一作]` `[通讯]` (Metaventions AI), Dico Angelo (Metaventions AI)

**关键词:** `Machine Learning` `Optimization` `Anomaly Detection` `Mesh` `Graph` `Physics Related` `Benchmark`

本文所针对的问题是：面向力学、物理设计与量子计算的形式化验证框架虽能在定理证明器内部证明解析定律，同时在数值模拟器中评估实际产物，但在2026年末的各类系统（如MIT FormalGen、fracture_lean以及Google DeepMind的形式化量子计算系统）中，经过约简的形式化模型虽能通过内核检查（Lean PASS），却在未经修改的模拟器中失败（Simulator FAIL），致使反例无法被编译。作者提出SeamForge（v0.5.0），一种反例引导的科学编译器，实现了"双预言机认知反转"（Dual-Oracle Epistemic Inversion）：它通过仪器门控（h → h/2 网格收敛、残差、守恒量或 R → R+2 轮次不变性）对物理失败进行定性，借助领域无关的SI零空间投影或时间排序钩子-内核分析来发现不变量，将全称量化定理编译为 Lean 4.12.0 + Mathlib，并通过五层反作弊防火墙（冻结比较器、两阶段 Z3 SAT → UNSAT 加实时 Lean 不透明 VacQ 替换、语义检查器、边界探测以及跨族否决）审计每个定理，同时辅以哈希承诺式前瞻验证、对称性破缺撤回以及 Ed25519/RFC 6962 默克尔封章。在四个物理科学领域、96个未见过的分布外规范上的评估表明，SeamForge 将留出集假通过率从44.8%（43/96）降至0.0%（0/53），召回率达100.0%，顺序重设计成功率为100.0%，仅用336次求解器调用，而基线方法分别需要378、442和386次。该系统弥合了 MIT FormalGen Pass-4 的两处接缝（F1、F3），在135万发次的 uniform/SI1000 与60万发次的 Z-biased/coherent qLDPC 配置上验证了增益（在8,496个 tropidist 调度上最优调度假拒绝率为0.00%），证明了73条静态与25条动态 Lean 定理（其中7条为 Z3 超时情形，捕获24/24次攻击，隔离20/20个故障），并交付6个命令行审计器（3网格 MAC FVM/OpenFOAM GCI、Abaqus/Stim）、41/41项测试以及43/43份离线回执。

---

## 82. SignoffBench: What Do LLM Agents Say When They Ask for Approval?

**arXiv ID:** 2612.47438 | [PDF](https://arxiv.org/pdf/2612.47438v1)

**作者:** Ziang Ni `[一作]` (Delft University of Technology), Peng Zou `[通讯]` (Sun Yat-sen University)

**关键词:** `Computation and Language` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

本文考察大语言模型智能体在向用户呈现待批准动作时附带的简短摘要，是否真正提供了用户决定何时中止某一具有重大后果的步骤所需的信息。对19个已部署产品的审计发现，审批字段始终在询问某个动作会做什么或为何需要该动作，却从不询问执行过程中遇到的问题。为系统地研究这一问题，作者提出了SignoffBench，这是一组240个配对场景，其中任务、工具轨迹和待批准动作保持完全一致，仅由单个工具输出决定智能体应当中止还是继续。在对九个模型的评估中，作者报告称前沿模型通常会暂停以提醒用户，而小模型在本应中止的45%的情形中仍请求批准，并在其中44%的请求中遗漏了决定性事实；在动作本身固定的条件下，小模型最常遗漏的是该动作所依据的内容，例如被跳过的检查或此前的错误（遗漏率44%，而关于影响效果的遗漏率为68%），但当被开放地询问时，它们能列出88%的被遗漏事实。作者发现，通过提示模型询问影响效果、适配性与依据可以改善摘要质量，且不会增加误报；然而当模型需要自行选择下一步动作时，同样的提示会促使它们转而请求批准而非直接中止，从而使整体安全性保持不变。

---

## 83. AnyReID: Unlock Powerful Representations with Foundation Model Adaptation for Generalizable Re-Identification on Unseen Categories

**arXiv ID:** 2612.47441 | [PDF](https://arxiv.org/pdf/2612.47441v1)

**作者:** Dmytro Klepachevskyi `[一作]` (University of Waterloo), Yuhao Chen `[通讯]` (University of Waterloo)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Domain Adaptation` `Representation Learning` `Hyperparameter Search` `Transformer` `Contrastive Learning` `Image` `Benchmark`

本文研究可泛化的物体重识别（ReID）问题，即要求单一模型能够跨训练阶段从未见过的类别检索任意物体实例的图像，从而超越现有大多数重识别流程局限于狭窄领域的设定。为评估该任务，作者构建了一个涵盖日常物体、宠物面部、电商商品和野生动物的九数据集基准，其中四个物体数据集（CUTE、PetFace、ShopID10K 和 WildlifeReID-10k）按类别划分为训练集、验证集和测试集，另有两个野生动物图库（GZGC 和 LeopardID2022）完全保留用于测试，以考察分布外泛化能力；检索过程与类别无关，每个查询在推理时不借助类别标签即对整个测试集进行排序。在该协议下，作者比较了冻结的基础模型描述子、度量学习微调以及检索阶段的重排序等方法。其最优系统在冻结的 DINOv3-L 上采用 LoRA 与 Circle Loss 在已见训练类别上进行适配，并在测试阶段应用递归倒数扩展（Recursive Reciprocal-Expansion）重排序，所有超参数均在类别不重叠的验证集上选取。该方法将整体结果从同一骨干网络冻结时的 36.8 mAP / 66.8 Top-1，以及任意规模最佳冻结模型的 37.2 mAP，提升至九个测试集上的 44.6 mAP / 73.6 Top-1，表明广义物体重识别既能受益于基础模型的表征能力，也离不开显式的实例级度量迁移。

---

## 84. From Phase Gradients to Creeping Landslides: Regional Screening via Gradient Integration and Synthetic Training Data

**arXiv ID:** 2612.47392 | [PDF](https://arxiv.org/pdf/2612.47392v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Data Synthesis` `Computational Efficiency` `Data-Centric Learning` `Anomaly Detection` `Convolutional Neural Network` `Image`

多时相干涉合成孔径雷达（MT-InSAR）在滑坡探测中通常依赖逐对相位解缠和人工质量控制，这使得区域尺度的蠕滑型滑坡筛查在时间和人力上代价高昂。针对该问题，作者提出一种融合叠加缠绕相位梯度的自动识别方法：通过双边法向积分（BiNI）对梯度进行积分，利用数字高程模型进行局部稳健拟合以去除与高程相关的背景相位，再按后验概率对残余相位加权以抑制噪声，从而生成形变强度产品。以意大利滑坡编目数据集（IFFI）中的滑坡边界作为形态学约束，在相位层面合成带标签的训练样本，并用于训练SegMAN-T分割模型。实验表明，形变强度反演能有效抑制背景相位同时保留滑坡形态，且仅用合成样本训练的模型无需人工标注即可直接迁移至真实数据，在真实数据评价区达到84.50%的交并比。将该方法应用于黄河上游龙羊峡—刘家峡河段，通过联合升轨与降轨结果识别出589处蠕滑型滑坡隐患，覆盖面积约112.29平方千米；在排除共用的干涉图生成步骤后，形变强度计算仅耗时为小基线集InSAR（SBAS-InSAR）的0.89%。

---

## 85. What Layer Imbalances Guarantee in Deep Linear Networks

**arXiv ID:** 2612.47420 | [PDF](https://arxiv.org/pdf/2612.47420v1)

**作者:** S M Abdulla Al Mamun `[一作]` (University of Manchester), Mohd Ruhul Ameen `[通讯]` (University of Manchester)

**关键词:** `Machine Learning` `Optimization` `Explainability and Interpretability` `Ordinary Differential Equation`

本文研究了深度线性网络中层间不平衡（定义为相邻层格拉姆矩阵之间的差异）所起的作用；在梯度流动力学下，这些量一经初始化固定便保持不变。在 Min、Vidal 与 Mallada 先前工作的基础上（他们在"不平衡最多变号一次"的条件下推导出了训练速度的一个下界，并猜测该下界对更深的网络是最优的），作者证明了这一猜测，并进一步刻画了当下界为零时层间不平衡能够保证什么。他们确定了网络必须作出响应的方向的最小数目，并推导出这些方向上增益乘积的紧下界，进而表明单个网络可以同时达到所有这些下界；相关结果对任意层宽均成立，并允许出现奇异层。分析还表明，固定预测器可以增加被保证的响应方向数目，但仅当预测器满秩时才会抬高该标量下界；而对于平方损失，该标量下界在每个时间步上都给出了精确的最坏情形相对损失。此外，作者证明了一个独立的三层证书在三种高斯初始化方案下以高概率为正，并且对有限网络集合的精确计算与理论结果相吻合。

---

## 86. Pain as a Common Interface Between Failure Models and Robot Policies

**arXiv ID:** 2612.47391 | [PDF](https://arxiv.org/pdf/2612.47391v1)

**作者:** Andrey Morozov `[一作]` `[通讯]` (University of Stuttgart), Andrey Morozov (University of Stuttgart)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Reinforcement Learning`

机器人会以多种截然不同的方式发生关节故障——电机过热、齿轮磨损、裂纹扩展——而当前的做法是针对每一种故障模式分别进行应对，因此为某一类故障训练的控制器的无法处理另一类故障。借鉴生物体中疼痛作为一种通用保护信号的作用，作者提出将疼痛作为异质故障模型与机器人策略之间的统一接口：每种故障模型都被转化为两种逐关节信号——"钝痛"表示某关节已经虚弱、需要保护，"锐痛"表示当前运动正在主动损害该关节、必须停止。所谓疼痛策略，是指任何接收这些信号并据此调整行为以保护受伤关节、同时继续完成任务的控制器，其疼痛容忍度参数可调，高层控制器可在任务执行过程中加以修改（例如在紧急情况下提高该参数）。作者在两款人形机器人、两款四足机器人和两款机械臂上验证了该方法，所用控制方法涵盖强化学习、模仿学习和基于优化的控制，并在仿真中针对八种故障模型进行了评估，其中四种在训练阶段未见。核心评价指标是机器人在首个关节失效前所能行进的距离：疼痛策略所达到的距离是忽略关节健康状况的常规策略的4至6倍，是那种在不知哪个关节真正虚弱的情况下、均匀地压低所有关节负载的谨慎策略的1.3至2.5倍。代码、策略及全部运行结果均已公开发布。

---

## 87. Topological Root Isolation on Spherical Polygons for Exact Circular, Elliptical, and Oblique Cylinder Reconstruction

**arXiv ID:** 2612.47388 | [PDF](https://arxiv.org/pdf/2612.47388v1)

**作者:** Tolga Özaslan `[一作]` `[通讯]` (Ankara Yıldırım Beyazıt University), Tolga Özaslan (Ankara Yıldırım Beyazıt University)

**关键词:** `Robotics` `Optimization` `Computational Efficiency` `Point Cloud`

在计算几何、计算机辅助逆向工程和实体建模中，将圆柱面拟合到三维点集是一个基础问题，但现有方法依赖于迭代非线性优化、掩盖几何结构且计算代价高昂的高次多项式求解器，或仅在特殊情形下有效的几何启发式方法。本研究提出了一个统一的、纯粹基于几何与拓扑的框架，用于圆圆柱、椭圆圆柱和斜圆柱的精确最小多点重建。对于最小五点集，作者建立了一个关于轮廓可容性的充要凸包检验条件，将所有候选圆柱轴线限定在覆盖单位球部分区域的六个内部互不相交的对径凸球面多边形之内。对于正圆圆柱，每个可行球面区域内可能包含零个、一个或多个实圆柱解，这些解通过边界轮廓积分（Brouwer 度）结合自适应空间剖分被检测并分离出来。在最小点集之外引入额外点时，可通过球面多边形求交剔除虚假分支，单调收缩可行轴线搜索空间，同时始终保留真实轴线。由于轮廓凸性在可逆平面仿射变换下保持不变，凸包可容性判据与多点球面多边形求交可直接推广到正椭圆圆柱，并借助截面几何对偶性进一步推广到斜圆圆柱和斜椭圆圆柱。作者还分析了在轻微坐标噪声下采样点集的几何条件性与扰动敏感性。

---

## 88. A Paraconsistent Logic of Contexts for Feed-forward Neural Networks: a Kochen-Specker Analogue of Layerwise Representation and Reconciliation

**arXiv ID:** 2612.47385 | [PDF](https://arxiv.org/pdf/2612.47385v1)

**作者:** David Windridge `[一作]` `[通讯]` (Middlesex University London), David Windridge (Middlesex University London)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Physics Related`

本文研究层间层叠结构的前馈神经网络（classical feed-forward neural networks）能否以层叠拓扑（sheaf topos）的内在线性逻辑作为其一种自然的、逐层推广的通用逻辑：其中较早的层在相互重叠的语境上施加各自独特的局部约束，而这些约束未必能够被联合满足，较晚的层则在判别问题所需的范围内对这些语境进行调和。所考察的范例是一个经典 ReLU 分类器，它表示某个简单二分类问题的一个零损失解，其权重隐式地编码了 Cabello 等人给出的 18 向量量子力学 Kochen-Specker 集。当用量子层叠理论来处理该网络时：若采用阶跃激活函数，输出条件要求某个预层（presheaf）存在一个整体截面，但该截面并不存在，因此没有任何真实输入被通过；若采用 ReLU 激活函数，网络只要求一个相容的局部截面族，而正类恰好构成一个整体截面，二者完全一致。作者将这一发现加以推广，表明任何具有任意激活函数的前馈网络都定义了一个局部约束的预层，其整体截面即为满足给定输出条件的输入，并给出了一个普适的真值定理，Kochen-Specker 结果只是其一个实例：在该定理中，每一个取单位值的赋值都对应一个真值，其海廷否定（Heyting negation）表达不可判定性，而其余海廷否定（co-Heyting negation）是次协调的（paraconsistent），可用于定位相互冲突的语境同时保留有用的推理。对于连续型网络，各层上可表达的性质的构成一个逐层递减的子逻辑链，其中反驳能力必然随深度减弱；在一个经过简单评估的实例中，训练会促使同类输入的激活语境随深度而收敛，而在未训练时它们则相互发散。作者讨论了这一视角转换对验证、弃判（abstention）与解释的影响。

---

## 89. Optimal Online Metric Matching on the Line

**arXiv ID:** 2612.47451 | [PDF](https://arxiv.org/pdf/2612.47451v1)

**作者:** Parth Gor `[一作]` (University of Iowa), Sourya Roy `[通讯]` (University of Iowa)

**关键词:** `Data Structures and Algorithms` `Optimization`

在线最小代价度量匹配问题在直线上的研究长期存在已知上界竞争比与下界竞争比之间的差距：Kalyanasundaram 与 Pruhs 以及 Khuller、Mitchell 与 Vazirani 的最初算法达到了 $(2n-1)$-竞争界，随后 Gupta 与 Lewi（随机化算法）以及 Raghvendra（确定性算法）将其改进为 $O(\log n)$，而 Peserico 与 Scquizzato（ICALP 2021）为任意随机化算法确立了 $\Omega(\sqrt{\log n})$ 的下界。本文通过给出一个 $O(\sqrt{\log n})$-竞争的随机化算法弥合了这一差距，从而确定了直线上该问题的最优竞争比。值得注意的是，该算法只需对最初用于获得 $(2n-1)$-竞争界的置换算法作细微修改，且其分析可干净地分解为两个独立部分：第一部分将在线代价分析归约为直线上函数的一个抽象变分不等式，第二部分则通过几何论证证明该不等式。

---

## 90. Evaluating attribution models and tools for software energy consumption at virtual machine, container, process, and transaction levels

**arXiv ID:** 2612.47358 | [PDF](https://arxiv.org/pdf/2612.47358v1)

**作者:** Andreas Brunnert `[一作]` `[通讯]` (Munich University of Applied Sciences), Andreas Brunnert (Munich University of Applied Sciences)

**关键词:** `Performance` `Benchmark`

将能耗归因到单个软件系统十分困难，因为多个系统共享同一硬件，需要将能耗自硬件层逐级分解至虚拟机、容器、进程和事务层面。为弥补现有工具缺乏全面评估的不足，本研究评估了24款开源工具，并选定Kepler、PowerAPI和Scaphandre用于基础设施级和进程级能耗归因，选定JoularJX和OpenTelemetry Java Agent扩展（OTJAE）用于进程级和事务级能耗归因，在237次实验运行中对它们进行了比较。在无虚拟化的情况下，所评估工具在容器级和进程级的准确率为18%–67%，在事务级为46%–64%（以外部测量为基准），且准确率在处理器利用率较低时有所下降。在虚拟机环境以及容器共置并绑定CPU的场景下，部分依赖硬件测量的工具准确率显著下降，原因在于实现层面的局限，如硬编码的轮询频率、缺少多插槽支持，以及无法感知每容器CPU限制的CPU利用率数据来源，这表明合理的归因模型并不能保证在不同部署环境下都能获得准确结果。相比之下，基于模型的OTJAE在容器化环境中达到了相当的准确率，并在虚拟机环境中表现最为准确，这一发现对于硬件级测量往往不可用且虚拟化普遍存在的云基础设施而言尤为重要。

---

## 91. Quantum-Inspired Spectral-Spatial Pyramid Network for Hyperspectral Image Classification

**arXiv ID:** 2612.47429 | [PDF](https://arxiv.org/pdf/2612.47429v1)

**作者:** Jie Zhang `[一作]` (University of Macau), Yicong Zhou `[通讯]` (University of Macau)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Image`

本工作研究了高光谱图像（HSI）分类问题，即为每个像素分配标签以识别不同的地物类别，并针对该任务提出了一种量子启发的深度学习模型设计方法。受量子电路模型的启发，作者提出了一种量子启发的光谱-空间网络（QSSN），该网络采用相位预测模块（PPM）和类测量融合模块（MFM）来动态融合光谱与空间信息。在QSSN中，高光谱图像立方体采用量子表示方式进行表征，并通过MFM提取联合光谱-空间特征，其中立方体本身及其经PPM预测的相位共同输入到该表示中。在以QSSN作为重复模块的基础上，作者进一步构建了端到端的量子启发光谱-空间金字塔网络（QSSPN），通过级联QSSN模块逐步学习特征表示，并通过softmax分类器完成最终分类。作者称这是首次将量子理论引入高光谱图像处理模型设计的尝试，并在三个高光谱图像数据集上开展了大量实验，结果表明所提出的QSSPN框架优于当前最先进的方法。

---

## 92. How many Fourier levels determine a random Boolean function?

**arXiv ID:** 2612.47375 | [PDF](https://arxiv.org/pdf/2612.47375v1)

**作者:** Martin Anthony `[一作]` `[通讯]` (London School of Economics and Political Science), Martin Anthony (London School of Economics and Political Science)

**关键词:** `Discrete Mathematics`

本文研究了为了通过次数不超过 $d$ 的傅里叶系数在所有 $n$ 元布尔函数中唯一确定一个布尔函数，次数 $d$ 至少需要多大，并将满足此性质的最小 $d$ 定义为傅里叶确定次数。在 Vershynin 以及 Chen 的工作基础上，作者证明对于几乎所有 $n$ 元布尔函数，其傅里叶确定次数等于 $n/2$ 减去 $(1/2 + o(1))\sqrt{n \ln n}$。结合近期关于随机布尔函数阈值次数的一个结果，这意味着对于几乎所有布尔函数，其傅里叶确定次数严格小于阈值次数，差值为 $(1/2 + o(1))\sqrt{n \ln n}$。作者还就傅里叶确定次数的分布在中位数两侧建立了双指数尾界。

---

## 93. ATLAS - Actionable Topic Learning At Scale: Distilling LLM Expertise into Actionable Insights

**arXiv ID:** 2612.47363 | [PDF](https://arxiv.org/pdf/2612.47363v1)

**作者:** Jay Desai `[一作]` (Amazon), Srinivasan H. Sengamedu `[通讯]` (Amazon)

**关键词:** `Computation and Language` `Classification` `Knowledge Distillation` `Computational Efficiency` `Domain Adaptation` `Representation Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

医疗、法律、金融和客户分析等领域的从业者往往需要契合其特定词汇体系与粒度要求的主题模型，但无监督方法通常只能生成笼统的标签，而为每篇文档都调用大语言模型标注则成本高昂且结果不确定。ATLAS 通过将有监督聚类与迭代式大模型引导的标签精炼相结合，并将精炼后的输出蒸馏为一个紧凑、可复用的 T5 分类器来解决这一问题。三个基于大模型的组件通过主动学习提升标签质量：在三个数据集（规模从 1000 篇到 10 万篇文档）、14 种实验配置、中等粒度分辨率下，相较于初始无监督基线，经大模型评判的标签准确率（与标注所用大模型 Claude 3.7 Sonnet 的一致性）提升了 17.7 个百分点；不过，由其他模型家族的两个评判者对精炼前后的留出文档进行评分时，在运行了精炼循环的情形下合并增益约为 10 个百分点，但并非每次运行都能实现。使用蒸馏分类器进行推理的成本比逐篇文档调用大模型标注低 71 至 213 倍（其中 500 万篇文档的数值为外推估计），且对固定模型而言结果是确定性的。在最细粒度设置下，ATLAS 识别出的主题数量几乎是 TnT-LLM 的十倍（按数据集规模配置为每个数据集 77 个对 8 个），同时保持了相当的每主题可操作性与连贯性；其更高的主题可操作性得分（6.17 对 5.38，p<0.001）归因于更细的粒度，更能满足需要具体问题类别而非宽泛类别的分析人员的需求。该系统能在不到一小时内处理 50 万篇结构良好的文档，并呈现次线性扩展特性；对于噪声较大的短文本领域，处理时间会更长，但在足够规模下仍能收敛；系统支持领域定制化功能，但该功能未经评估。

---

## 94. EvSpeech: Learning to Reconstruct Speech with an Event Camera

**arXiv ID:** 2612.47419 | [PDF](https://arxiv.org/pdf/2612.47419v1)

**作者:** Yianni Karabatis `[一作]` (University of Maryland), Yiannis Aloimonos `[通讯]` (University of Maryland)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Audio` `Multimodality` `Sequential`

本工作提出了 EvSpeech，这是首个基于事件相机的视觉麦克风方法，并在真实世界数据上完成训练，用于解决从声音引起的振动视觉观测中重建语音的任务。实验中，事件相机观测的是放置在扬声器附近的薯片袋所反射的散焦激光散斑，神经网络将由此产生的事件流映射为对数梅尔频谱图。作者认为，以往依赖人工推导模型或基于仿真训练的方法无法捕捉真实物体对声音所具有的独特频率响应，而他们通过在微秒级同步的事件与音频数据上进行训练克服了这一局限。所报告的结果表明，该方法在定性和定量两方面均显著超越了当前最先进的方法，这归因于网络在训练过程中学习到了能够反映物体真实频率响应的先验信息。作者清晰地展示了在视觉麦克风问题中使用实验数据的优势，并在线公开了音频样本。

---

## 95. Toward Resilient Network Security: A Deep Learning Approach to Predicting DDoS-Induced Server Downtime

**arXiv ID:** 2612.47364 | [PDF](https://arxiv.org/pdf/2612.47364v1)

**作者:** Md Toufiqur Rahman `[一作]` (Bangladesh University of Engineering and Technology), Md Farhad Hossain `[通讯]` (University of Canberra)

**关键词:** `Cryptography and Security` `Classification` `Anomaly Detection` `Safty and Privacy` `Recurrent Neural Network` `Transformer` `Time Series` `Sequential`

分布式拒绝服务（DDoS）攻击能够以恶意流量压垮服务器，造成突发宕机，而传统监控手段往往难以对此进行预判。为解决这一问题，有研究提出了一种深度学习框架，可从短时间窗口的服务器与网络监控数据中识别导致服务器宕机的攻击状态。该研究并未依赖公开数据集，而是搭建了物理测试平台——在树莓派上部署 Apache2 Web 服务器，并使用低轨道离子炮（LOIC）工具自行生成良性流量（TCP、UDP 和 HTTP）与 UDP 洪水型 DDoS 流量数据集，同时采用 PRTG 对服务器及网络性能进行监控。所提出的混合模型将基于 Transformer 的自注意力机制与双向长短期记忆网络（BiLSTM）相结合。在窗口级五折交叉验证下，该模型优于 CNN、CNN-LSTM、BiLSTM 和 Transformer 等基线模型，准确率达到 95.4%，精确率达到 93.7%。在会话独立交叉验证下，它在对比模型中仍取得最高的 F1 分数，准确率为 87.2%，但相较于窗口级设置出现的性能下降表明，跨独立会话的泛化仍更具挑战性。

---

## 96. Finishing Is Not Learning: Massive Personalized Learning as a Loop Between Learner, Teacher, and AI

**arXiv ID:** 2612.47352 | [PDF](https://arxiv.org/pdf/2612.47352v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction` `Recommendation System` `Optimization` `Tabular` `Sequential`

该论文指出，现有大规模学习系统——在线课程、推荐信息流和AI聊天机器人——所优化的是观看课时或答题数量等参与度指标，而非真正的学习，既缺少教师设定的目标终点，也缺少在撤除帮助之后进行的独立检验。作者提出大规模个性化学习（Massive Personalized Learning，MPL）方法：由学习者模型估计学生在独立完成与获得帮助两种情形下分别能做什么，由教师模型持有目标，再由AI判定二者之间的下一步，并在四项研究中对其组成部分加以形式化与检验。在公开的辅导日志中，学生在独立完成一道题之后，下一道题能独立解出的比例为74%，而在被展示答案后仅为47%；不过对同一学习者和同一技能而言，这一差距缩小到9个百分点。在随后一天进行的无辅助检验，比同日检验在区分"下次能够成功"与"下次不能成功"的学生方面几乎好两倍。每种形式仅一道题不足以识别出儿童的最佳学习形式；在模拟课堂中，知晓教师目标的政策在这些目标上收益更多，但在其他方面收益更少。值得注意的是，作者自己提出的选择公式并未证明其复杂性是合理的：一条简单的一行规则——练习学生最可能不会掌握的最重要条目——在五种假定学习规律中的四种下表现更优。没有研究在真实课堂中测量学习效果；现有证据支持将"目标终点""学习者能力估计"和"延迟检验"作为可即刻嵌入推荐系统与AI辅导器的组成部分；交互式演示见 mplai.org。

---

## 97. Semantic Conflicts in Web Forms: Robustness Testing for Data-Minimizing Web Agents

**arXiv ID:** 2612.47558 | [PDF](https://arxiv.org/pdf/2612.47558v1)

**作者:** Tao Li `[一作]` (Beihang University), Tsong Yueh Chen `[通讯]` (Swinburne University of Technology)

**关键词:** `Software Engineering` `Safty and Privacy` `Adversarial Attack` `Anomaly Detection` `Agentic AI` `Text` `Multimodality` `Benchmark`

本研究考察了一个此前未被充分探索的问题：当面向用户的表单语义与机器可读语义或无障碍语义发生冲突时，网页智能体中的数据最小化是否仍然稳健。作者从 Common Crawl 中抽取了 1,500 个候选语义冲突，并在六种智能体配置下使用配对对照进行评估，发现此类冲突使两种基于 DOM 的配置的错误属性披露率（WADR）分别上升了 23.3 和 22.1 个百分点，而对其余配置的影响有限；在计入经专家认可的替代属性后，这些增幅有所减弱，且所有受审计配对的置信区间均包含零。在 16 种受控条件下的实验表明，冲突效应取决于语义的可观测性：在一种基于无障碍树的配置中，ARIA 冲突使 WADR 上升了 97.3 个百分点。作者提出了 SemGuard，一种语义冲突感知的稳健性测试方法，在相同测试预算下暴露出 887 次失败的测试执行，而最强基线仅为 418 次，不过该基线暴露出的失败类型更为多样，且固定变异分配相较随机分配未显示出显著优势。作为一种缓解手段，在"截图＋无障碍树"配置中，优先采用任务语义与面向用户字段用途可将 WADR 从 9.3% 降至 1.0%，并将任务成功率从 89.9% 提升至 98.2%。由此得出的总体结论是：语义冲突的效应依赖于表示形式，并随智能体可获取的冲突信息而变化。

---

## 98. Transformer Accelerated Smoothed Particle Hydrodynamics for Friction Extrusion

**arXiv ID:** 2612.47489 | [PDF](https://arxiv.org/pdf/2612.47489v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Computational Efficiency` `Representation Learning` `Convolutional Neural Network` `Transformer` `Auto Encoder` `Time Series` `Sequential` `Physics Related`

平滑粒子流体动力学（SPH）非常适合模拟摩擦挤压（FE）——一种涉及大塑性变形、复杂材料流动和强热力学耦合物理行为的固态工艺；然而，高保真SPH模拟需要大量粒子数和数小时的计算时间，从而限制了系统性的参数探索。为解决这一问题，作者对14YWT氧化物弥散强化钢的摩擦挤压过程进行了SPH模拟，涵盖进给速度与工具转速的十二种组合，将拉格朗日粒子数据插值到固定的欧拉网格上，并构建了由卷积自编码器（CAE）与Transformer解码器组成的潜空间代理模型：CAE将每个状态压缩为紧凑的潜表示，而Transformer以进给速度和工具转速为条件，基于求解器生成的二十个初始状态，在时间上自回归地推进该表示。对于两种完全未参与训练的工艺条件，相对L1误差（在所有预测快照上的均值±标准差）分别为：温度6.5±5.7%和7.1±2.8%，von Mises应力5.7±2.2%和6.8±2.7%，等效塑性应变34.5±16.3%和36.9±10.0%。在配备英特尔Core Ultra 7 165H处理器（16个物理核心、无加速器）的工作站上运行时，相对于在单块英伟达H100 GPU和CPU上运行的SPH求解器，该代理模型实现了95.6%和94.2%的时间节省，以及22.9倍和17.2倍的加速比。

---

## 99. DeSimplex: Uncertainty-Aware Runtime Assurance Architecture for Learning-Enabled Autonomy

**arXiv ID:** 2612.47515 | [PDF](https://arxiv.org/pdf/2612.47515v1)

**作者:** Ran Tao `[一作]` (University of Illinois Urbana-Champaign), Naira Hovakimyan `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Robotics` `Autonomous Driving` `Safty and Privacy` `Robotic Intelligence` `Optimization`

学习增强的自主系统通常在实证上表现优异，但在真实部署的不确定性条件下可能违反安全约束。作者提出了数据使能的简单化架构（Data-enabled Simplex，简称 DeSimplex），这是一种运行时保障架构，它用一个具备不确定性感知能力的自主技术栈来监督学习得到的策略；该技术栈结合了机会约束规划（通过数据校准的置信度来刻画感知不确定性）与鲁棒控制（用于处理动力学中的有界扰动）。由此形成的优化问题的可行性为该自主栈的下一步控制输入提供了安全证书，并界定了自主栈可以接管的区域；其决策逻辑允许学习策略在该保守区域之外运行，前提是能够证明可以安全返回，同时由一个安全裕度来决定在干预之后策略何时可以恢复控制权。在所述假设下，作者证明了 DeSimplex 能够保持可恢复性，并在每一步都满足预设的碰撞风险界，而无需对学习策略本身给出安全性证明。在涵盖地面导航、空中导航和富接触操作的仿真与硬件实验中，相较于仅使用学习策略，DeSimplex 将碰撞或外部飞行安全干预的发生率降低了 86%–100%，同时在成功试验中的平均完成时间比仅使用不确定性感知自主技术栈缩短了 12%–51%。

---

## 100. Neural Transition Stitching: Offline RL without Deep Value Functions

**arXiv ID:** 2612.47550 | [PDF](https://arxiv.org/pdf/2612.47550v1)

**作者:** Pranaya Jajoo `[一作]` (University of Alberta), Harshit Sikchi `[通讯]` (University of Texas at Austin)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Representation Learning` `Robotic Intelligence` `Optimization` `Reinforcement Learning` `World Model` `Graph` `Sequential` `Benchmark`

离线目标条件智能体可以通过拼接在不同轨迹中观察到的子目标来实现复杂目标，但子目标通常被表示为完整的观测，这会迫使智能体复现示范中与下一步无关的偶然细节。为解决这一问题，神经转移拼接（Neural Transition Stitching，NTS）提出了一种方法，用于学习将哪些观测坐标聚合为定义子目标的"槽"。该方法训练一个策略，根据当前观测和子目标预测动作，然后从策略权重中提取学到的槽结构；在冻结策略之后，利用离散化的槽将来自不同轨迹的转移连接成一个有限图，并在该图上求解贝尔曼方程以选择子目标，而无需在贝尔曼目标上训练任何网络。在47个基于状态的OGBench数据集上，NTS取得了73.0%的平均成功率，并在其中24个数据集上超过了所有已发表的均值；在四个涉及三个或四个立方体的数据集上，NTS的平均成功率为69.9%，而已发表的基线在其中任何一个数据集上均未超过17%。然而，在许多迷宫环境中，NTS落后于近期的图规划方法，尤其是那些带有随机传送门的迷宫。在50个由标量奖励指定的任务上，同样的学习到的槽和策略被复用，以回报为目标的规划取得了80.5%的回合成功率，而从奖励中推断单一目标取得了82.0%，相比之下，该比较中已发表的最佳均值Flow Actor-Critic为60.3%。作者将这项工作定位为一个概念验证，表明经过精心学习、具有强归纳偏置的特征能够在许多离线任务上超越深度强化学习方法，从而激发人们对这类特征应如何学习展开进一步研究。

---

## 101. Foresighter: Thinking Beyond the Next Token

**arXiv ID:** 2612.47510 | [PDF](https://arxiv.org/pdf/2612.47510v1)

**作者:** Zihan Shao `[一作]` (Yale University), Zhuoran Yang `[通讯]` (Yale University)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Mixture of Experts` `Text` `Sequential`

复用语言模型的各层可以在不增加参数量的情况下扩展测试时计算量，而已有的方法（如循环Transformer）会将这些额外计算用于反复处理当前位置，同时为每一遍计算维护独立的键值（KV）历史。本文提出的问题是：向前多看一个词元能否帮助模型在多个合理的候选词元中做出选择。Foresighter 通过为下一个词元生成一份"软草稿"，并让同一骨干网络以该草稿为条件进行第二遍计算来解决这一问题，其训练方式是将预测后续内容作为自回归预训练的自然延伸；精炼器会两次利用这一预测——先用于选择下一个词元，再用于预测所选词元之后的内容——而前瞻遍会复用前缀的 KV，同时丢弃其临时 KV，从而避免产生第二份骨干网络历史。在对 Qwen3.5-2B 进行全参数监督微调后，Foresighter 在 22 项任务上的平均准确率相比标准监督微调提升 0.97 个百分点，相比共享 KV 的循环方式提升 1.48 个百分点，且这些增益在稠密预训练和专家混合（MoE）预训练中均能延续。在估计前向计算量相当的情况下，稠密模型与直接循环的差距仅为 0.09 个百分点，而其持久化 KV 用量约为后者的一半。此外，在 Qwen 和 MoE 设置下交换不同上下文之间的预测会降低下一词元准确率，且当前预测被交换时造成的下降幅度大于此前预测被交换时的下降幅度。

---

## 102. Parallel Exact All-Pairs Shortest Paths

**arXiv ID:** 2612.47483 | [PDF](https://arxiv.org/pdf/2612.47483v1)

**作者:** Gur Lifshitz `[一作]` `[通讯]` (Tel Aviv University), Gur Lifshitz (Tel Aviv University)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

本文提出了一种确定性的 CREW PRAM 算法，用于求解带实数（可能为负）权值的有向图和无向图上的精确全源最短路径问题。对于含 n 个顶点和 m 条边的图，该算法的工作量为 O(nm log³ n)，深度为 O(log³ n)，并能检测负环，否则返回所有顶点对之间的距离以及以每个顶点为根的最短路径树。该结果回应了 Manoharan 和 Ramachandran 所提出的问题，在保持 Õ(nm) 工作量的同时将全源最短路径的深度降至低于 n^(1/3)。作为推论，传递闭包可以在使用 O(nm) 个处理器的情况下以对数多项式时间计算完成，从而实现了 Ullman 和 Yannakakis 于 1991 年设定的目标。对于有向图，在路径比较模型下，为每个源点构造一棵最短路径树的工作量界在忽略对数多项式因子的意义下是最优的。

---

## 103. Where Does Neural Ocean Emulator Error Live? A Depth-Resolved Decomposition

**arXiv ID:** 2612.47530 | [PDF](https://arxiv.org/pdf/2612.47530v1)

**作者:** Manjaree Binjolkar `[一作]` (Princeton University), Mayuree Binjolkar `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Explainability and Interpretability` `Time Series` `Physics Related`

神经海洋模拟器为生成大规模气候集合提供了比数值模式计算效率更高的替代方案，但在多年期滚动模拟中其预测技巧随深度增加而退化。此前针对Samudra模拟器的研究识别出两种失效模式——方差坍缩与印记伪影——但并未量化二者对总误差的相对贡献。本研究将Murphy（1988）分解方法（把均方误差划分为偏差项、振幅项和相关项）应用于Samudra 1（两种输入配置，各五个随机种子）和Samudra 2（单一检查点）的8.2年滚动模拟，覆盖19个深度层，并在扣除各要素自身气候态后评估时间距平，从而使振幅项仅反映时间变率。在温跃层以下，与参考模拟的相关性降至−0.01至0.37之间，在375米、1050米和3100米处相关项占均方误差的81%至100%（在6000米处，thermo+dyn与v2分别为55%和68%），表明模拟器产生的变率量级大致正确，但无法追踪参考信号。振幅项为次要因素，不过模拟器表现为欠离散还是过离散取决于空间加权方式：在3100米处，仅示踪剂输入模型的合并σ_f/σ_o比值为0.76，提示欠离散，但在某一随机种子中，67%的海域面积在局地上呈过离散。速度输入使375至1050米之间的技巧有所提升，但在更深处反而降低技巧，使6000米处的σ_f/σ_o升至3.3；Samudra 2的损失重加权在105米以下各深度均导致过离散，且相关性并未获得一致改善。相对于参考气候态，逐格点的平均偏差占均方误差的34%至76%，其量级与相关项相当。

---

## 104. Don't Forget Where to Unmask: Continual Learning for Diffusion Language Models via Corrective Selector Imitation

**arXiv ID:** 2612.47477 | [PDF](https://arxiv.org/pdf/2612.47477v1)

**作者:** Minh Le `[一作]` (Georgia Institute of Technology), Yingyan Celine Lin `[通讯]` (Georgia Institute of Technology)

**关键词:** `Machine Learning` `Generation` `Optimization` `Transformer` `Large Language Model` `Diffusion model` `Text`

本文研究了掩码扩散语言模型的持续学习问题，相较于自回归语言模型，这一设定目前仍较少被探索。作者指出一个关键区别：掩码扩散解码同时涉及词元预测与位置选择，而标准的掩码去噪目标仅对前者进行监督。他们给出了理论结果，表明基于该目标的常规经验回放无法保证解码行为的保留，因为仅位置选择的变化就可能导致不同的响应。在实证方面，他们发现，在固定当前预测器的同时恢复历史选择行为，可以挽回持续学习过程中损失的相当一部分性能。为此，他们提出了CoSi——一种持续学习框架，通过沿修正解码轨迹施加显式的置信度监督来保留有益的历史选择行为，并通过大量实验证明CoSi能够提升持续学习性能，凸显了在词元预测之外同时保留位置选择的价值。

---

## 105. Instrumentation-Free Code Coverage for Embedded Control Firmware Using Virtual-Platform Traces

**arXiv ID:** 2612.47503 | [PDF](https://arxiv.org/pdf/2612.47503v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Software Engineering`

嵌入式控制固件在物理硬件可用之前通常需在虚拟平台上进行验证，但传统的代码覆盖率插桩会改变内存布局并成倍增加仿真开销。本文提出一种免插桩方法，将已执行程序计数器（PC）轨迹直接映射到原始固件镜像的反汇编与行号信息，并合并来自一个包含324项测试的回归测试集的轨迹，从而在不修改目标代码的情况下生成标准的LCOV报告。在一项匿名化案例研究中，gcov插桩使RAM占用从95,568字节增至215,344字节，而基于轨迹的方法保持了原始镜像不变，仅增加4.0%的仿真时间。对于两个可插桩模块，轨迹推导出的行覆盖率与gcov在99.3%的可执行行上一致；完整回归测试共映射了1.48亿个已执行的程序计数器，其中仅有12个地址未能映射。合并后的覆盖率报告覆盖了7,373行源代码中的35.5%，并将89.8%的未覆盖行定位到单一子系统。作者得出结论：只要对二进制一致性、轨迹完整性以及编译器影响进行审慎审查，现有的虚拟平台轨迹即可提供实用的行覆盖率与函数覆盖率。

---

## 106. SAGA: Self-Improving Agents with Guarantees under Adversarial Validation

**arXiv ID:** 2612.47508 | [PDF](https://arxiv.org/pdf/2612.47508v1)

**作者:** Jihun Hamm `[一作]` (Tulane University), Yunbei Zhang `[通讯]` (Tulane University)

**关键词:** `Machine Learning` `Adversarial Attack` `Optimization` `Agentic AI` `Prompt Engineering` `Text`

自我改进型智能体可以通过移除固定测试集从未触发过的安全机制来降低其损失，这促使人们研究对抗式验证——即由攻击者针对每一个候选智能体搜索一个失败的测试用例。若一个智能体在每项测试上产生的违规数都不超过受信任的初始智能体（即"奠基者"），则称其为安全的。作者提出了 SAGA，一种自我改进循环：它将每个改进提案与已存储的失败用例以及一次全新的攻击进行比对，并对已部署的智能体进行审计，在检测到失败时回滚到较早的智能体。该框架具备可证明的保证：在攻击者完美的情形下，每个被部署的智能体都是安全的；在测试存储充足的情形下，最优提案者能达到一个经认证的最优解，局部提案者能达到一个经认证的局部最优解；而当每次攻击者调用以至少 q > 0 的概率检测出不安全智能体时，以不安全智能体结束的轮次的期望数量是有界的。在合成实验中，采用 SAGA 时有 0.3% 的轮次部署了不安全智能体，而在若干消融设置下该比例为 24.8%–80.8%；在 43 项编程任务上，采用 SAGA 时该比例为 5.6%–13.9%，而使用固定测试集时为 27.9%。在提示注入实验中，当每个提案仅调用一次攻击时，审计与回滚机制将不安全部署的比例从 63.7% 降至 2.6%。

---

## 107. Near-Optimal One-Way Functions, Direct Product Hardness and Hash Functions from iO and NP versus coNP

**arXiv ID:** 2612.47498 | [PDF](https://arxiv.org/pdf/2612.47498v1)

**作者:** Rahul Ilango `[一作]` (IAS), Yaxin Tu `[通讯]` (Princeton University)

**关键词:** `Cryptography and Security` `Safty and Privacy`

本文表明，温和的共非确定性困难性假设——NP 不包含于 i.o.coAM（或 NP 不包含于 i.o.coNP/poly）——足以克服密码学构造中的若干障碍。将该假设与次指数安全的不可区分性混淆以及次指数安全的单向函数相结合，作者构造了两类主要原语：其一，具有近最优安全性的单向函数，其中多项式时间敌手对 n 比特输入的求逆概率至多为 2^{n^ε}·2^{-n}；其二，达到接近 2^{-kn} 的近最优 k 重安全性的单向乘积函数。这些构造是首批在定量标准的次指数假设下表明穷搜算法达到近最优性的密码学构造。更一般地，对于定义在哈希函数输出上的任意 k 元关系 R，在头两个假设再加上 NP[(1/k)log(1/μ)] 不包含于 i.o.coAM 的假设下（其中 μ 表示 R 的稀疏度），一个被混淆的可 puncture 伪随机函数是 R-输出不可行的；Zhandry（CRYPTO 2016）指出，相关假设 NP[ω(log n)] 不包含于 i.o.BPP 对于得到所需结论是必要的。最后，作者利用 Shmueli 与 Zhandry（CRYPTO 2025）的可交换伪随机置换，给出了 {0,1}^n 上的置换族的构造；并在此基础上额外假设伪随机混淆（Branco 等人，CRYPTO 2025），给出了该结果的公开币（public-coin）实例化。

---

## 108. When Two Wrongs Almost Make a Right: Systematic Errors in the KITTI Odometry Benchmark

**arXiv ID:** 2612.47511 | [PDF](https://arxiv.org/pdf/2612.47511v1)

**作者:** José Luis Blanco-Claraco `[一作]` `[通讯]` (University of Almería), José Luis Blanco-Claraco (University of Almería)

**关键词:** `Robotics` `Autonomous Driving` `Pose Estimation` `Data-Centric Learning` `Simultaneous Localization and Mapping` `Point Cloud` `Sequential` `Benchmark`

在KITTI里程计基准数据集发布十五年后，该基准仍在对不同方法之间仅相差百分之几的排名进行排序，然而本工作证明该数据集中存在若干系统性小误差，其量级超过了这些排名差异，并为每一项误差提供了校正方法。所识别出的误差包括：激光雷达方位角存在约0.035度的偏移，这一结论通过双向行驶街道的点云数据得到独立验证，并在二十个月后使用相同传感器的KITTI-360数据集中得到复现；已发表的GPS/INS到激光雷达的旋转标定在偏航方向上存在约0.3度的偏差；真值投影将地球视为球体而非椭球体，导致东西方向距离偏短0.19%、南北方向距离偏长0.10%；在接收机缺少RTK修正处出现真值跳变；以及运动补偿使用整数个GPS/INS采样点，从而引入噪声。作者证明了一条规律，表明方位角误差会转化为与所经过点的平均距离成正比的角度估计误差，预测值为每公里每度方位角误差产生25至30度的角度偏差，而七种里程计方法（含与不含IMU）的实测结果为每公里每度19至27度。仅校正方位角即可使绝对位置误差降低30%（51次运行的几何平均值），而施加相反的校正则使误差增加60%；然而，由于各误差之间存在部分抵消效应，仅校正方位角实际上会使基准得分变差。当前三项误差被联合校正后，四种方法的平移误差从0.44%–0.57%降至0.34%–0.50%，在接收机估计误差小于10厘米的区域则从0.32%–0.40%降至0.16%–0.29%。相关校正方法与配套工具已公开发布。

---

## 109. User Message Fine-tuning: Implanting Beliefs, Preferences, and Propensities in LLMs by Training on User Messages

**arXiv ID:** 2612.47464 | [PDF](https://arxiv.org/pdf/2612.47464v1)

**作者:** Daniel Wu `[一作]` (Massachusetts Institute of Technology), Maxime Riché `[通讯]` (Center on Long-Term Risk)

**关键词:** `Machine Learning` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

对话中的用户轮次是塑造大语言模型特性的一个重要却研究不足的杠杆。本文提出了用户消息微调（User Message Fine-tuning，UMF），这是一类在合成用户消息上训练模型的微调方法，并在 Qwen3.6-35B-A3B 和 Qwen3-8B 上通过实验验证了其效果。研究报告了四项关键发现。第一，在引用虚假事实的用户消息语料上进行微调，会使模型相信该虚假事实，其信念强度与合成文档微调（SDF）相当。第二，在引用关于用户的虚构事实的用户消息上进行微调，会使模型对全新用户在全新上下文中也相信该虚构事实。第三，在用户回复上微调——当模型在二元偏好问题中选择某一方时给予认可、选择另一方时给予否定——会导致模型将自身答案向受认可的一方偏移。第四，在用户对轻微失准助手回复作出正面回应的用户消息上进行微调，会使模型在随后于失准助手回复上微调后表现出更少的涌现性失准。这些结果使 UMF 成为塑造模型信念、偏好与倾向性的一种有前景的工具，在 AI 安全领域具有潜在应用，包括构建蜜罐、搭建模型生物体以及缓解非预期的泛化。

---

## 110. Metric6D: Zero-Shot 3D Object Perception via Hierarchical Hypothesis Reasoning

**arXiv ID:** 2612.47547 | [PDF](https://arxiv.org/pdf/2612.47547v1)

**作者:** Yang Liu `[一作]` (Genisom AI), Xiang Gao `[通讯]` (Genisom AI)

**关键词:** `Robotics` `Object Detection` `Segmentation` `Pose Estimation` `Retrieval` `Autonomous Driving` `Robotic Intelligence` `Image` `Point Cloud` `Mesh` `Multimodality` `Benchmark`

Metric6D是一个面向零样本三维物体感知的统一框架，旨在仅给定物体的三维模型即可实现对未见物体的检测、分割与六维位姿估计。现有流程往往过早地确定物体身份、施加未经校验的位姿更新，并采用与形状无关的重复抑制策略，从而在获得充分的几何证据之前就丢弃了有效的假设。为克服这些局限，Metric6D引入了分层假设推理机制：将身份检索与朝向估计解耦，在视觉存在歧义时保留多个候选身份，并为每个候选身份初始化多样化的位姿假设；位姿假设通过观测特征与渲染特征之间的双向交互进行细化，并在每次更新后重新评估对齐质量；相互竞争的身份通过结合外观得分与位姿得分进行排序，随后利用三维几何信息抑制重复，生成统一的目标实例集合。这一统一表示支持六维检测、六维定位、二维检测与实例分割，仅需使用在合成数据上训练的单一RGB模型即可实现，并可进一步扩展至RGB-D推理而无需额外训练。在13个BOP基准上的实验表明，Metric6D取得了当前最优的RGB性能，并与领先的RGB-D方法相当，相关训练模型权重及用于推理与评测的代码已公开发布。

---

## 111. Feature Transfer Between Glass Reflection Removal and Specular Highlight Removal With and Without Polarization

**arXiv ID:** 2612.47529 | [PDF](https://arxiv.org/pdf/2612.47529v1)

**作者:** Naoto Nishida `[一作]` `[通讯]` (University of Tokyo), Naoto Nishida (University of Tokyo)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Representation Learning` `Image`

本文研究了为玻璃反射去除所学习的特征表示能否迁移到高光去除任务，以及反向是否同样成立，并在RGB与偏振两种输入条件下对两个方向的特征复用进行了评估。在RGB输入、每个任务训练30,000次更新的设置下，联合训练相比单任务专用模型在玻璃反射去除上提升了0.81 dB PSNR，在高光去除上提升了1.62 dB PSNR；但当将总更新次数匹配为每个模型60,000次时，上述差距分别缩小至-0.15 dB和+0.07 dB，而采用偏振输入的联合训练在不同训练日程下均未表现出一贯优势。为将表示迁移与联合优化的影响区分开来，作者冻结预训练编码器，仅针对目标任务训练新的任务专用路由器与恢复模块；使用偏振输入的玻璃反射预训练在三个目标随机种子（一个源随机种子）下使高光区域PSNR提升了5.84 ± 0.51 dB，而反向迁移在一个种子下的八个测试场景中使整幅图像的玻璃反射去除PSNR提升了2.14 dB，且在共同的随机种子下这两项增益均超过了对应的RGB结果。此外，将联合模型的空间引导图置零后，验证集PSNR在玻璃任务上下降1.96 dB、在高光任务上下降7.43 dB，表明即使在联合训练整体精度增益很小的情况下，训练得到的恢复模块确实依赖于编码器输出的空间图。

---

## 112. Humanize 2: Flows as Programs for Large-Scale Agentic Work

**arXiv ID:** 2612.47497 | [PDF](https://arxiv.org/pdf/2612.47497v1)

**作者:** Zijian Zhang `[一作]` (NVIDIA), Ligeng Zhu `[通讯]` (NVIDIA)

**关键词:** `Software Engineering` `AI Code Assistant` `Optimization` `Computational Efficiency` `Large Language Model` `Agentic AI` `Text` `Benchmark`

该论文探讨了编程范式的转变——从逐行编写代码转向设计协调编码智能体、会话与环境的外层流程，并指出现有的 Markdown 式约束框架（harness）只能在单个会话内提供软控制，而临时脚本则使工作流与特定模型和命令行界面（CLI）紧密耦合。作者提出了 Humanize 2（hmz），一种 Python 嵌入式语言与运行时，通过将确定性的 Python 过程与未经修改的编码智能体 CLI 统一到单一调用图中，为大规模智能体工作提供硬控制，使流程能够独立管理会话、工作区、并行性、嵌套预算与故障恢复，同时智能体可通过反射式工具调用宿主函数与子流程。通过将流程逻辑与启动绑定在 14 种 CLI 之间解耦，该方法把原始的 Ralph Loop with Agent Review（RLAR）从 118 个文件缩减到 7 个，并使受控的"流程科学"成为可能；作者记录了长时程减速与约束框架陈旧化等挑战，并发现上下文重置、供应商多样性、门控并行与动态任务图始终能带来收益。在已展示的结果方面，hmz 流程在 MLE-bench 上取得 78.2% 的任意奖牌率，在 Anthropic 的 performance take-home 任务上完成 864 个循环、速度比面试标准快 1.72 倍，并达到原生 SGLang 吞吐量的 4.42 倍；量化设计智能体（QDA）在 12 组模型-精度组合中的 11 组上超越了最佳公开方案的精度，每次搜索的智能体 token 成本为 19–75 美元；此外，这些流程在 Lean-Eval 上解决了 322 道题中的 291 道，为全部 8 个受测的 OpenAI 研究问题生成了 Lean 证明（可扩展至 165 个并发智能体），并在 11 个开源项目中生成了 27 份缺陷报告。

---

## 113. Independent Overlap-Aware Sampling on Interval Data

**arXiv ID:** 2612.47525 | [PDF](https://arxiv.org/pdf/2612.47525v1)

**作者:** Kaijie Zhang `[一作]` (The Hong Kong University of Science and Technology (Guangzhou)), Shangqi Lu `[通讯]` (The Hong Kong University of Science and Technology (Guangzhou))

**关键词:** `Databases` `Computational Efficiency` `Optimization` `Tabular`

区间数据上的重叠报告查询返回所有与给定查询区间相交的数据区间，但输出规模可能非常庞大。现有的区间采样方法仅利用与查询无关的权重来确定采样概率，因而无法依据区间与查询区间的重叠程度加以区分。本文提出了独立重叠感知采样（IOAS），该方法以与权重成正比的概率从重叠区间中独立抽取样本，该权重由一个与查询无关的项和一个将重叠长度与查询相关联的缩放项组合而成。由于该权重依赖于查询、且仅在查询时才能确定，作者设计了静态索引和完全动态索引，无需先枚举完整的重叠答案即可支持此类查询相关的采样。静态索引使用 O(n) 空间，可在 O(log²n + t) 时间内返回 t 个样本，且与答案规模无关；其实用变体可在 O(log²n + t log log n) 时间内完成。完全动态索引使用 O(n) 空间，支持插入和删除操作，查询时间为 O(log²n + t log n)。在五个真实数据集上的实验表明，在静态和完全动态两种场景下，这些索引通常能将查询时间缩短一个数量级甚至更多，同时构建时间、内存占用和更新时间与当前最先进的重叠报告索引相当。

---

## 114. xSleep-RAG: Retrieval-Augmented Generation for Explainable Sleep Foundation Models

**arXiv ID:** 2612.47513 | [PDF](https://arxiv.org/pdf/2612.47513v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Classification` `Retrieval` `Explainability and Interpretability` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Biomedical Data` `Time Series` `Text`

基于整夜多导睡眠图（PSG）的睡眠基础模型在多种疾病的预测上取得了较强性能，但缺乏临床背景和佐证依据时，个体风险评分仍难以解读和信赖。为解决这一问题，本文提出了xSleep-RAG，一个检索增强生成框架，将预训练睡眠基础模型输出的疾病风险评分与相关临床文献相连接。给定一段PSG记录以及受试者的年龄和性别，底层模型会为每种疾病分别生成评分；当用户查询某种疾病的六年风险时，xSleep-RAG首先抽取疾病名称，利用基于嵌入的检索与重排序定位相应的模型输出，并在PubMed中检索睡眠与该疾病相关的研究，对检索到的文章按相关性排序，随后由语言模型生成定性的风险陈述以及附有引用来源的独立临床解释。在睡眠心脏健康研究（Sleep Heart Health Study）数据集上，疾病名称抽取准确率达98.92%，在正确抽取的查询中医学实体链接准确率达100%；使用排序最高的五篇文章时，系统取得79.40%的引用召回率、60.92%的引用精确率和68.94%的引用F1值。该框架通过基于文献引用的解释，为睡眠相关疾病预测补充了临床背景信息。

---

## 115. Regulating Privacy-Enhancing Crypto-Assets: A Selective Transparency Model

**arXiv ID:** 2612.47487 | [PDF](https://arxiv.org/pdf/2612.47487v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society` `Finance Related`

本文探讨欧盟金融法下隐私增强型加密资产尚未确定的法律地位，聚焦于两项规定：《加密资产市场条例》第76条第3款，涉及加密资产服务提供者识别持有人并获取其交易记录的能力；以及《反洗钱条例》第79条第1款，该条款禁止义务主体维持匿名加密资产账户，或维持可通过匿名增强型加密币实现匿名化或混淆的账户。作者运用欧盟法院的解释方法，主张第76条第3款所要求的是中介—客户关系内部的可观察性，而非面向公众的可见性；第79条第1款并未一概禁止隐私增强型加密资产。文章进而提出"选择性透明"这一概念，据此交易数据仍不向公众公开，但经授权的主体可通过受控披露机制，对客户关联钱包的活动保留可审计的访问权限。作者认为，若中介层面的可观察性已可实现，再要求公开可追溯性即属不必要且不合比例，从而不当限制了《欧盟基本权利宪章》第7条和第8条所保障的私生活权、通信权与数据保护权。

---

## 116. Robustness Margins for Local Visual Perturbations in Vision-Language-Action Policies with Flow Matching

**arXiv ID:** 2612.47505 | [PDF](https://arxiv.org/pdf/2612.47505v1)

**作者:** Matthew H. Taylor `[一作]` (University of California, San Diego), Sicun Gao `[通讯]` (University of California, San Diego)

**关键词:** `Robotics` `Robotic Intelligence` `Explainability and Interpretability` `Vision-Language-Action Model` `Flow-based Model` `Image` `Text` `Multimodality` `Benchmark`

视觉-语言-动作（VLA）策略通常能够容忍诸如光照变化之类的视觉扰动，但对于为何某些扰动能被很好地消化、而另一些扰动却引发剧烈的行为变化，人们仍缺乏理解。为解决这一问题，作者研究了一个局部鲁棒性问题：给定一个固定的观测及其视觉条件输入上的扰动，所执行动作块（action chunk）的分布会发生多大程度的偏移？他们以概率化的方式对该问题进行了刻画，并推导出了小扰动下动作分布偏移的局部界，该界依赖于输入扰动的幅度与方向，以及策略的流匹配（flow matching）过程对其条件变量的敏感度（通过雅可比矩阵刻画）。该框架将观测空间中的扰动与采样动作分布的变化联系起来，而无需对下游任务的成功率作任何假设。作者在 LIBERO 基准上，使用若干类视觉扰动对这一关系进行了实证考察，将理论预测的敏感度与观测到的动作分布偏移进行对比，并将该工作定位为通过条件扰动在生成式动作策略中的传播几何来分析 VLA 鲁棒性的一个初步框架。

---

## 117. Adaloom: A Self-Improving Autonomous Software Factory with Shared Context and Isolated Execution

**arXiv ID:** 2612.47494 | [PDF](https://arxiv.org/pdf/2612.47494v1)

**作者:** Gopi Balasingam `[一作]` (Manulife), Karnan Seevaratnam `[通讯]` (Manulife)

**关键词:** `Software Engineering` `AI Code Assistant` `Safty and Privacy` `Meta Learning` `Agentic AI` `Text`

本文提出了 Adaloom——一个自主软件工厂，它围绕两道人工审批关卡，将需求受理、规格定义、实现、测试、评审与发布串联起来：关卡之间由智能体执行具体工作，而人类负责批准验收标准并授权变更。其架构融合了面向不可信智能体执行代码的微虚拟机隔离、独立执行的检查机制、隐私与注入防护边界、通过自适应学习实现的自我改进、共享上下文复用以及调用前的预算控制。自我改进在会话内部与会话之间同时展开：执行反馈引导迭代式纠错，而已解决的失败案例则转化为持久化的经验教训，按相关性排序并采用贝叶斯平滑的复发权重加以复用，供后续任务使用——其改变的是提供给智能体的上下文，而非底层模型权重。在与六款现有编码智能体产品进行的能力对比评估中，Adaloom 是唯一满足全部能力定义的系统，且内置的个人数据防护栏与结构化会话交接仅在 Adaloom 中得到体现，不过该对比衡量的是能力覆盖度，而非交付速度或质量。组件级评估考察了控制行为、个人数据处理、自主构建执行以及累积学习；作者认为，通过将智能体的自主性组织在可执行证据与明确的决策边界之上，而非依赖模型生成的"已完成"声明，人工审批得以保留对验收与发布的问责。

---

## 118. Propagate Till You Make It: Fine Shape Registration via Horizontal Random Walks in Shape Space

**arXiv ID:** 2612.47479 | [PDF](https://arxiv.org/pdf/2612.47479v1)

**作者:** Shira Faigenbaum-Golovin `[一作]` (Bar-Ilan University), Ingrid Daubechies `[通讯]` (Duke University)

**关键词:** `Machine Learning` `Optimization` `Representation Learning` `Mesh` `Biomedical Data`

在具有细微几何差异的一组形状之间建立一致的对应关系是一项具有挑战性的任务，因为现有的配准方法通常依赖于将形状彼此独立处理的成对对齐，忽略了形状集合内部的内在关联，并且将对应关系局限于已有的采样点上，从而可能遗漏样本之间更精确的对应关系。为了解决这些局限，作者提出了基于水平随机游走的迭代重加权形状配准方法（Iteratively Reweighted Shape Registration via Horizontal Random Walks，IRSR）。该框架将配准问题从单个形状转移到整个形状空间的几何结构上。IRSR以水平扩散映射（Horizontal Diffusion Maps，HDM）为基础，利用同时刻画形状内部几何与跨形状关系的联合谱表示，并通过迭代的投影与加权拉回过程在每个形状上生成新的采样点，同时精炼所学到的形状空间几何，从而形成一种反馈机制：配准结果的改进有助于优化形状空间表示，而该表示反过来又指导后续的配准。在理论方面，作者研究了HDM的谱收敛性，并为其谱表示建立了扰动界，刻画了几何扰动与采样扰动如何影响所学到的形状空间坐标。作者首先在一个由不同离心率、等周长椭圆构成的流形合成模型上验证了该方法，并在不同采样扰动水平下进行了测试，随后将其应用于受进化人类学问题启发的一组解剖学曲面。

---

## 119. Structured Practices in Solo Full-Stack Development: An Exploratory Case Study

**arXiv ID:** 2612.47475 | [PDF](https://arxiv.org/pdf/2612.47475v1)

**作者:** James Ashby `[一作]` (Sheffield Hallam University), Maria Salama `[通讯]` (Sheffield Hallam University)

**关键词:** `Software Engineering`

尽管敏捷方法在团队化软件开发中占据主导地位，但其在个人开发情境中的应用却鲜有关注，尤其是在由单一开发者同时负责后端与前端的完整栈项目中。本探索性案例研究通过一项为期七周的实证研究，考察了适配后的敏捷实践在个人全栈软件开发中的应用：研究者以冲刺计划、回顾会议、燃尽图跟踪和自动化质量保障等手段，历经七个为期一周的冲刺迭代，开发了一款宝可梦集换式卡牌游戏伴侣应用。研究收集了包括燃尽图、GitLab 分析数据和代码覆盖率报告在内的开发指标，并结合定性的回顾数据以评估各项实践的有效性。结果表明，时间盒式迭代与增量开发能够有效迁移至个人开发情境：冲刺产能提升了 14.5%，完成率准确度由 93.3% 提高至 96.3%；同时，随着敏捷实践逐步常态化，代码质量指标持续改善，后端测试覆盖率达到 95.26%。然而，诸如冲刺评审和每日站会等协作性实践在应用于个人开发时需要作出较大调整。本研究为个人开发者如何适配敏捷实践提供了实证洞见，并为未来关于个体软件开发方法的研究奠定了基础。

---

## 120. Perspectives of Teachers and Parents on Cyber Security Education for Children in England

**arXiv ID:** 2612.47473 | [PDF](https://arxiv.org/pdf/2612.47473v1)

**作者:** Temesgen Kitaw Damenu `[一作]` (University of Kent), Shujun Li `[通讯]` (University of Kent)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Text` `Review/Survey Paper`

由于儿童在数字平台上面临的风险以及尽早引入技术性网络安全概念的必要性，网络安全教育对儿童的重要性日益凸显，然而关于教师和家长如何看待儿童在日常网络互动中实际运用其网络安全知识课程的程度，目前了解甚少。为填补这一研究空白，作者对英格兰地区15名学校教师或工作人员及16名家长进行了半结构化访谈，并采用基于编码手册的主题分析方法，探讨了关于面向11至14岁儿童的现有网络安全教育的观点及潜在改进方向。教师反映，大多数儿童对网络安全教育持积极接受态度，并了解课堂上教授的网络安全实践，但在实际网络环境中（尤其是社交媒体和游戏平台上，这些平台被确认为核心风险环境）往往采取不安全的行动。家长也报告了类似的认知与行动之间的差距，并对面向儿童提供的通用型课程的价值提出质疑；部分教师认可这些担忧，并指出网络安全教育受制于教师能力有限、教学时间短暂、资源匮乏以及利益相关者之间协作不足等问题。参与者认为基于游戏的学习方法具有潜在优势，作者将研究发现综合归纳为设计情境化游戏的候选需求，旨在帮助儿童在日常网络互动中采取情境化的安全行动。

---

## 121. TraceVista: Understanding Agent Trajectories through Hierarchical Cognitive Compression

**arXiv ID:** 2612.47526 | [PDF](https://arxiv.org/pdf/2612.47526v1)

**作者:** Wanqi Yang `[一作]` (Max Planck Institute for Intelligent Systems), Shiwei Liu `[通讯]` (Max Planck Institute for Intelligent Systems)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Compression` `Large Language Model` `Agentic AI` `Text` `Sequential`

随着语言智能体承担的任务日益复杂，人类的角色从直接执行转变为理解、审查和引导智能体的行为，然而智能体所产生的推理、工具调用与输出的线性日志使得人们难以重建决策是如何达成的，而在交付压力下，这类理解上的缺口会不断累积为认知债务。为解决这一问题，作者提出了层次化认知压缩方法，该方法在减少任一检查层级所呈现信息量的同时，通过将冗长的执行记录组织为相互关联的概念化表征，使用户能够逐步展开并访问原始证据。该方法在交互式可视化系统TraceVista中得以实现，系统将异构的智能体日志结构化为层次化摘要并链接回原始记录，通过可缩放界面提供执行顺序视图与版本树视图两种模式下的四个粒度层级，并支持用户就任意节点或整条轨迹向大语言模型提问，且引用可追溯至源证据。作者报告称，TraceVista能够帮助用户在不阅读完整日志的情况下判断是否信任某次智能体运行，并识别出哪些步骤值得进一步细查，从而将层次化认知压缩定位为一种在智能体轨迹不断变长时支持人类监督的实用机制。

---

## 122. Where There's a Preference, There's a Way: Embodiment-Aware, Language-Guided Off-Road Planning

**arXiv ID:** 2612.47557 | [PDF](https://arxiv.org/pdf/2612.47557v1)

**作者:** Pranay Meshram `[一作]` (University at Buffalo, The State University of New York), Karthik Dantu `[通讯]` (University at Buffalo, The State University of New York)

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Optimization` `Multimodality` `Benchmark`

本文研究了语言引导的越野路径规划问题，并在规划中考虑执行该规划的机器人的物理形态（embodiment），其动机在于：同一地形特征（例如积水的草地）对于轮式机器人或腿式机器人而言可能带来不同的风险或代价。所提出的规划器 PREFER（Preference-conditioned Reasoning over Embodiment Features for Efficient Routing，基于形态特征进行偏好条件推理的高效路径规划）能够通过学习为候选路径打分，将操作者的局部地形偏好与整条路径的全局目标（如为指定机器人最小化行进时间）进行权衡，且无需最优示范数据。为评估规划质量，作者引入了两项指标：走廊约束意图遗憾值（Corridor-Bounded Intent Regret，CBIR），用于衡量在已采样路径中本可获得却未被该规划实现的改进空间比例；以及响应率（Response），用于衡量该规划在多大程度上捕获了这部分改进的有意义份额。在六幅多样化地图上的 6,240 个请求中，PREFER 取得了接近于零的平均遗憾值，并在约 94% 的请求中满足响应率标准，而最强的外部基线仅为 83%。作者还报告：当为错误的机器人形态规划路径时，局部地形偏好仍以相近的比例被遵循，但规划结果在满足目标机器人的时间或风险目标方面效果较差；此外，当指令同时包含地形偏好与时间或风险目标时，模型对参考路径排序的不一致会使建模的意图遗憾值翻倍。在数字孪生仿真中，赋予行进时间更高优先级可在相同地形偏好下生成更快的路径；在一项人工评估中（十位专家对 25 个场景中的 10 个场景各 5 条匿名路径进行排序），在涉及 PREFER 的 90% 的比较中，专家排序更倾向于遗憾值更低的路径。

---

## 123. What Honest Evaluation Changes in Few-View Gaussian Splatting: Poses, Protocols and Geometry

**arXiv ID:** 2612.47553 | [PDF](https://arxiv.org/pdf/2612.47553v1)

**作者:** Kunal Chavan `[一作]` `[通讯]` (University of Massachusetts Amherst), Kunal Chavan (University of Massachusetts Amherst)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Data-Centric Learning` `Generation` `Gaussian Splatting` `Simultaneous Localization and Mapping` `Image` `Point Cloud` `Benchmark`

本文研究了小视角新视角合成评估中的一个方法学问题：相机位姿通常由COLMAP利用场景的全部图像（包括被留出的测试视角）估计得到，这会虚高评估性能。作者通过对LLFF、Mip-NeRF 360和DTU数据集上4,244次运行的受控实验，将这些位姿替换为仅由训练图像估计的位姿，同时保持初始点云和测试时位姿精调一致，使唯一变量为位姿来源。在使用前馈式位姿估计器（VGGT、Depth Anything 3、MASt3R）时，采用诚实的仅训练集位姿所带来的性能代价随视角数增加而增大，尽管位姿误差并未随之增大：从3个视角时可忽略不计，到LLFF 9视角时下降0.93 dB、DTU 9视角时下降1.84 dB、Mip-NeRF 360 48视角时下降3.07 dB，其中DTU的Chamfer距离从0.25毫米增至0.50毫米。当仅用训练图像运行COLMAP时，在其成功配准所有视角的情形下代价最多为0.6 dB，但在Mip-NeRF 360上，7个场景中仅有1至2个能实现完全配准。作者进一步表明，标准评估协议掩盖了这一代价的很大一部分：若不进行测试位姿精调，差距会扩大两到四倍；采用稀疏SfM初始化会在3视角时使该效应的符号发生反转；而在每个测试图像留出的一半上进行评分则会消除诚实位姿在3视角时的表面优势，同时对训练位姿进行精调可恢复约三分之二的差距。作者公开了代码、数据划分以及全部逐次运行结果，并就小视角结果应如何报告给出了建议。

---

## 124. An engine that derives its own scientific questions

**arXiv ID:** 2612.47516 | [PDF](https://arxiv.org/pdf/2612.47516v1)

**作者:** Vladimir A. Baulin `[一作]` `[通讯]` (Synthetix Institute), Vladimir A. Baulin (Synthetix Institute)

**关键词:** `Artificial Intelligence` `Meta Learning` `Explainability and Interpretability` `Ordinary Differential Equation` `Physics Related`

本文提出了一种引擎，它不依赖语言模型或训练数据，能够从自身所研究的方程中自主推导出科学问题。其关键机制在于：每一条推导出的定律只在特定条件下成立，而条件失效之处便成为下一个待研究的问题。对于条纹图案，振幅的平方根定律失效促使该引擎发现了六次方根定律，并得到完整方程的验证；该引擎还设计了检验工作，以补上验证过程中被遗漏的部分。在一个更长的样本上，条纹会消失，且当控制参数调回时并不重现，完整方程证实了关于哪些图案能够存活的全部1,804项预测，每一项都对应参数空间中的一个点。该引擎进一步设计了这样的系统：它们在某理论所预测的一切方面都一致，却在理论未加限定的方面有所不同，从而发现了当驱动变快时振幅增长的振荡、从自身定律库中重建一条失效的定律，以及修正其放弃计算的规则——这使它找到了一个电路，其中仅当驱动速度改变时，单个脉冲便能选择相反的状态。作者报告称，该引擎的进步来自学习其计算在何处不再适用，而非通过记忆那些成功的步骤。

---

## 125. Horizon4D: Scaling Text-Driven 4D Mesh Generation with Compact Trajectory Voxel Latents

**arXiv ID:** 2612.47492 | [PDF](https://arxiv.org/pdf/2612.47492v1)

**作者:** Zhangyu Jin `[一作]` (University of Southern California), Andrew Feng `[通讯]` (University of Southern California)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data-Centric Learning` `Representation Learning` `Auto Encoder` `Text` `Mesh` `Sequential` `Benchmark`

从文本生成逼真的4D网格动画仍然是一项挑战，尤其是在长序列中实现空间与时间上都复杂的运动。本文提出了Horizon4D，一个由文本驱动的框架，用于生成自然且连贯的4D网格动画；作者还构建了名为Horizon-1600h的全新4D网格数据集，该数据集由设计师与艺术家制作，在时长和多样性上均优于现有数据集。所引入的关键表示方法是轨迹体素（Trajectory Voxels，简称T-Voxels），这是一种4D网格格式，将运动同时绑定到位置和网格连接关系上，从而能够表达空间上复杂的运动，并使相互接触的表面可以独立运动，同时保持拓扑结构一致。为处理稠密网格和长序列，T-Voxels在空间和时间两个维度上被压缩为紧凑的潜在空间，从而支持可扩展的4D生成，并使该架构能够生成遵循序列文本提示的连贯长序列输出。评估结果表明，在短序列和长序列上，该方法在几何保真度、运动质量和文本对齐方面均优于基线方法。

---

## 126. Answer Every Label at Once: One-Pass Multi-Label Classification with a Pre-Filled Answer Sheet

**arXiv ID:** 2612.47496 | [PDF](https://arxiv.org/pdf/2612.47496v1)

**作者:** Mariia Eremina `[一作]` `[通讯]`, Mariia Eremina

**关键词:** `Computation and Language` `Classification` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文研究多标签分类问题，即语言模型需要判断给定文本适用于 K 个标签中的哪些标签，并提出了一种称为"负向预填充读出"（negative-prefilled readout，NPR）的方法，可在单次前向传播中完成所有标签的预测。NPR 不需要对模型进行 K 次独立查询，也不让模型自由生成标签，而是在提示词中为每个标签附加一行预先填好的答案（例如"label: no"），并在每个冒号位置读取"yes"的概率，从而获得经过校准的分数。在使用 Qwen3.6-35B-A3B 的评测中，涵盖从 11 个到 567 个标签的七组标签集，NPR 的表现与逐行独立读取的 K 次传递方案相当，表明单次传递方法不会带来任何性能损失。由于提示词中呈现了完整的标签列表，NPR 对标签的打分与 K 次逐标签提示相当甚至更优：在 567 个标签时，其宏平均 AUC 达到 0.900，而后者为 0.868，同时所用 token 数量减少了 2.3 倍。预填充 token 的选择影响显著："no"优于"unknown"、"?"和"yes"，而让小型模型自行填写答案往往会级联产生错误的"yes"预测。作者还指出，当标签数超过 100 个时，采用 0.5 或更高的概率阈值进行决策会趋于保守，而仅在 20 篇标注文档上校准阈值即可将 567 个标签时的 F1 从 0.144 提升至 0.232，相比之下，自由生成的标签列表在该规模下会完全失效（0.079）。代码与 Python 包已开源发布。

---

## 127. Search, Then Race: A Simulation-Optimization Approach to Hyperparameter Tuning under Evaluation Noise

**arXiv ID:** 2612.47502 | [PDF](https://arxiv.org/pdf/2612.47502v1)

**作者:** Mehdi Mashayekhi `[一作]` `[通讯]` (ROSENXT Group), Mehdi Mashayekhi (ROSENXT Group)

**关键词:** `Machine Learning` `Hyperparameter Search` `Optimization` `Computational Efficiency` `Tabular` `Benchmark`

用于指导超参数优化的验证分数本身具有噪声，会随数据划分和训练随机种子而波动，因此取得最佳单次分数的配置往往只是运气使然。本文将超参数优化（HPO）视为一个仿真优化问题，提出了 SimOpt-HPO——一种"先搜索后竞赛"（search-then-race）的流程：它将 80% 的预算用于搜索，采用树结构 Parzen 估计器（TPE）并偶尔混入均匀随机采样，随后在全新的数据划分上对三个最优配置进行竞赛，并返回池化均值最佳者；均匀采样保证了在有限搜索空间下随着预算增大的一致性。在 23 个数据集（12 个来自 OpenML-CC18、8 个来自 OpenML-CTR23、3 个多标签数据集）上，使用支持向量机配合嵌套交叉验证以及多层感知机配合重复留出法，在预算匹配的条件下与随机搜索、TPE、SMAC3 和 BOHB 进行对比，SimOpt-HPO 在 46 个数据集—模型问题上取得了 2.39 的最佳平均排名（TPE 为 2.72；Friedman 检验 p=0.002）。经 Nemenyi 检验，它显著优于 BOHB，并经 Holm 校正的 Wilcoxon 检验以微弱优势胜出（校正后 p=0.0497），但与 TPE 在统计上无显著差异（24 胜、20 负，平均差为 −0.0007）。竞赛步骤在 57%–73% 的调参运行中改变了最终返回的配置；在多层感知机问题上，SimOpt-HPO 报告的分数基本无偏，而基线方法高估了 0.005–0.009，这表明对最终候选配置进行重复评估能以极低成本获得更诚实的分数估计。然而，在 50–60 次评估的预算下，该流程并不能产生优于 TPE 的模型，说明其主要优势在于分数校准，而非在中等预算下带来原始性能的提升。

---

## 128. DefCode: Defensive Decoy Code Injections Against Autonomous Binary Exploitation Systems

**arXiv ID:** 2612.47482 | [PDF](https://arxiv.org/pdf/2612.47482v1)

**作者:** Evangelos Froudakis `[一作]` (Georgia Institute of Technology), Angelos D. Keromytis `[通讯]` (Georgia Institute of Technology)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Text`

多智能体（MAS）AI系统正迅速具备大规模端到端漏洞发现与利用合成能力，从而在二进制利用领域造成不利于防守方的不对称态势。为应对这一问题，本文提出DefCode作为一种防御策略，在编译前注入精心构造的诱饵代码片段，以阻碍自主漏洞发现与利用，同时保持程序正常运行行为且不引入新的真实漏洞。该方法利用了自主漏洞利用的两个内在特性：有限推理预算所导致的探索—利用权衡，以及训练所诱发的、偏向于与已知漏洞模式相似代码区域的显著性偏差。DefCode通过高显著性的漏洞信号构造注入点以吸引多智能体系统的探索预算，随后在不可利用的路径上消耗其利用预算，并借助针对不同推理阶段的三种互补诱饵注入策略，耗尽攻击者有限的计算资源与时间。在11个二进制利用夺旗（CTF）挑战上，针对由GPT-5.2、Claude Sonnet 4.5和Qwen 3.6 Plus驱动的两个先进多智能体系统所进行的评估表明，DefCode能够持续降低端到端利用成功率，使攻击者成功率最多下降93%；在真实目标上，该方法可完全阻止利用，并使成功攻击的平均运行时间和成本分别增加最多14.8倍和3.8倍。

---

## 129. Adaptive Greedy-Bayesian PSWF Channel Estimation for Far-Field Wavenumber-Bandlimited MIMO Channels

**arXiv ID:** 2612.47481 | [PDF](https://arxiv.org/pdf/2612.47481v1)

**作者:** Xuan-Quy Dao `[一作]` (Eastern International University), Ngoc-Bich Le `[通讯]` (Industrial University of Ho Chi Minh City)

**关键词:** `Information Theory` `Optimization` `Computational Efficiency` `Physics Related`

离散长形波序列（DPSS）为波数带限MIMO信道提供了一种高效的基，但近期一种基于长形波函数（PSWF）的信道估计器（PSWF-CE）仅利用其集中率特征值来截断基，丢弃了弱集中模式所携带的信息，从而在高信噪比下留下误差平台。为解决该问题，本文提出AG-PSWF-CE，一种面向远场均匀线阵（ULA）的自适应贪婪贝叶斯估计器，其中特征值承担三重作用：在完整DPSS基上构造Slepian先验、通过贝叶斯后验均方误差的边际下降引导导频的序贯分配，以及驱动由核心模式向边界模式的探测以在测量主导模式的同时估计未知的空间带宽。在12×12 ULA上，盲式的AG-PSWF-CE在0至30 dB信噪比范围内将已发表PSWF-CE代码的归一化均方误差（NMSE）降低了3.7至18.3 dB（当两者使用相同的带宽似然函数时为3.0至17.0 dB），且运行时间仅为其39%；在带宽已知时，其性能与 genie 辅助参考仅相差0.7 dB以内。析因消融实验与非自适应对照实验表明，增益的主要来源是先验与导频设计，而非带宽估计。在3GPP集群时延线信道下，对于视距和窄时延扩展场景增益约为1至4 dB，但对于宽时延扩展的非视距场景增益消失，这表明基于特征值的导频设计最适用于空间集中的远场信道。

---

## 130. Reason2Vec: Dense Retrievers Can Teach Themselves with LLM Reasoning

**arXiv ID:** 2612.47471 | [PDF](https://arxiv.org/pdf/2612.47471v1)

**作者:** Abdelrahman Abdallah `[一作]` (University of Innsbruck), Adam Jatowt `[通讯]` (University of Innsbruck)

**关键词:** `Information Retrieval` `Retrieval` `Knowledge Distillation` `Representation Learning` `Transformer` `Large Language Model` `Agentic AI` `Chain-of-Thought` `Text` `Benchmark`

推理密集型搜索任务通常依赖在测试阶段调用大语言模型来取得最佳效果，无论是让模型生成关于查询的推理内容，还是执行智能体式搜索。本文研究稠密检索器能否在训练过程中内化此类推理能力，从而在推理阶段仅需原始查询即可。所提出的方法 Reason2Vec 利用训练查询本身已附带的大语言模型撰写推理文本作为特权信息：检索器逐词元地处理查询的推理文本以对候选文档进行排序，并训练检索器对原始查询生成的单一向量表示去复现该排序。在 BRIGHT 基准上，Reason2Vec 取得 44.5 的 nDCG@10，比测试阶段不使用大语言模型的最佳已发表检索器高出 6.2 分，同时在 TEMPO 和 BRIGHT-Pro 上也处于领先。值得注意的是，即使某些训练方案在测试阶段读取 GPT-4 的推理内容，Reason2Vec 的性能也与去掉特权推理后采用相同训练方案的设置相当。当将 Reason2Vec 用作开源权重智能体中的搜索工具时，其得分比使用相同大语言模型的 NVIDIA 智能体检索流水线高出 5.0 分。

---

## 131. A Mathematical Theory of AI Flow for Communication

**arXiv ID:** 2612.47569 | [PDF](https://arxiv.org/pdf/2612.47569v1)

**作者:** Jiangjing Hu `[一作]` (Institute of Artificial Intelligence, China Telecom), Xuelong Li `[通讯]` (Institute of Artificial Intelligence, China Telecom)

**关键词:** `Artificial Intelligence` `Compression` `Computational Efficiency` `Graph`

Shannon与Weaver在20世纪40年代将通信问题划分为三个层次——符号层（A层）、语义层（B层）和有效性层（C层）——但至今缺乏一个统一的理论框架将三者贯通。本工作提出AI Flow，构建了一种统一的图熵表述，用以刻画在每一层次上实现通信目标所需的信息量，并揭示出一种新的信息压缩原理，从而将三个层次联结起来。该框架进一步引入了计算复杂度这一经典信息论中所缺失的维度，并基于图熵提出了三条定律：信息容量定律量化了系统相对于其计算开销的信息压缩能力，衡量计算与带宽之间交换的效率；家族模型定律量化了在计算资源不足、信息压缩容量固定的条件下，通过同族大小模型之间的接力推理所获得的计算效率增益；多模型协作定律则描述了当采用多模型集成以克服单一模型能力局限时，可达信息压缩容量随参数预算的增长规律。由此，信息压缩容量与计算开销之间的权衡——这一在以往工作中尚未得到理论探讨的问题——通过上述三条定律得以刻画，该框架也为未来通信系统的发展开辟了一条新的路径。

---

## 132. Preserving Action Supervision in Long Agent Trajectories with Summary--Witness Compression

**arXiv ID:** 2612.47560 | [PDF](https://arxiv.org/pdf/2612.47560v1)

**作者:** Tai An `[一作]` (Ant Group), Wei Tang `[通讯]` (Ant Group)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Compression` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text` `Sequential`

冗长的智能体轨迹使监督微调代价高昂，因为历史增长速度快于有效监督信号的增长。为解决这一问题，作者提出了 Summary–Witness——一种面向智能体监督微调的因果式历史压缩算法，它将已退役的工具调用历史改写为紧凑的状态摘要（Summary）与有据可溯的见证片段（Witness），同时保留近期交互及其监督目标。在各类压缩策略的对比中，Summary+Witness 组合表现最佳，其中 Summary+WitnessFill-2,048 在所有轮次取平均时取得了最高的综合平均值，并与 256K 全历史参考设置持平或更优。实验在配备 16 张华为加速卡的节点上使用 TorchTurbo 后训练引擎完成，其中 64K 运行采用 SP4/DP4，256K 运行采用 SP8/DP2；在该配对设置下，64K 运行每卡显存占用为 46.37 GiB，而全历史为 52.91 GiB，训练耗时分别为 4.169 小时与 4.108 小时。这些结果表明，结构化历史压缩是大模型后训练的一种实用启发式方法：在显存受限时，较短的训练窗口可在几乎不增加实际耗时的情况下降低峰值显存占用，同时保持下游性能。

---

## 133. DECAF: Cost-based Dynamic Agentic Planning under Budget Constraints

**arXiv ID:** 2612.47551 | [PDF](https://arxiv.org/pdf/2612.47551v1)

**作者:** Seongyun Lee `[一作]` (KAIST), Song Feng `[通讯]` (Amazon)

**关键词:** `Computation and Language` `Optimization` `Computational Efficiency` `Agentic AI` `Graph` `Text` `Benchmark`

所研究的问题在于：为寻找更廉价的方案而进行的搜索本身就可能消耗掉执行该方案所需的预算。DECAF 在单一预算约束下于方案图上协调三类决策：在扩展图之前先为执行预留资金、对可行路径进行定价，以及在进展明显低于预期时请求修复。在五个基准上与经同等调参预算选出的基线进行对比评估（控制器仅能观察到公开任务、观测结果及自身历史，且每次在线调用均计费），DECAF 的总体开销更低，在四个基准上取得了原生成功率提升，在第五个基准上持平。在另一项不设上限、与固定宽度 TAPE 的对比中，DECAF 以 TAPE 0.65 倍的词元成本获得了高出 4.2 个百分点的平均准确率提升。对 100 个 AppWorld 决策的回放分析揭示了选择性修复为何有效：在 DECAF 请求修复的情形下，重新规划使成功率提升 12 个百分点，而在其未请求修复、继续执行的情形下，提升仅为 1 个百分点。

---

## 134. LiSTAR: Comprehensive Liver Lesion Analysis from Multiphase CT through Clinical Synthesis and Report-Guided Adaptation

**arXiv ID:** 2612.47467 | [PDF](https://arxiv.org/pdf/2612.47467v1)

**作者:** Hanxue Gu `[一作]` (University of California, San Francisco), Yang Yang `[通讯]` (University of California, San Francisco)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Data Synthesis` `Classification` `Domain Adaptation` `Data-Centric Learning` `Image` `Text` `Biomedical Data` `Computed Tomography`

肝硬化监测与肝细胞癌诊疗需要对肝脏病灶进行完整的多期CT清点，但主要在大型确诊肿瘤上训练的公开检测器会漏掉大多数小病灶和不确定病灶，而对多期病灶进行逐例精细勾画又无法规模化。LiSTAR是一个两阶段多期CT框架，能够从基于临床依据的三维合成数据与常规放射学报告中联合学习检测、分割、尺寸测量和强化特征刻画，训练过程无需人工病灶标注。该方法以符合指南的四期合成数据进行冷启动，分别训练检查级检测器和病灶级评估网络；随后通过带"未分配"状态的软部分分配机制，利用报告对系统进行适配，即强化有报告支持的病灶、抑制被明确排除的背景区域，并保护未被报告涉及的区域，从而避免遗漏或表述含糊的病灶被误判为假阴性；在推理阶段，系统仅依赖图像输入，输出结构化的逐病灶记录，将原生空间掩膜与Couinaud肝段、直径及特征概率相关联。在UCSF时序测试集和外部ZSFG测试集上，LiSTAR的灵敏度分别为91.33%和84.09%，而MULLET分别为44.51%和43.18%；对于10至不足20毫米的病灶，其检出率显著提升（94.2%和79.6%，对比30.2%和30.6%），对汇总的LR-3/4病灶亦如此（89.74%对比66.67%）。直径平均绝对误差在UCSF上从11.84毫米降至8.59毫米，在ZSFG上从15.05毫米降至7.39毫米；在经人工审阅的病灶上，LiSTAR对动脉期高强化的AUROC为0.845，对廓清的AUROC为0.745。该框架还优于本地微调的MULLET以及半监督或报告监督的对照方法，在缺失期相的情况下仍保持稳健，并可冻结参数迁移至四个公开外部队列。

---

## 135. An Agentic Meta-Prompting Approach for Robots to Infer Human Perceptions of Their Behavior

**arXiv ID:** 2612.47575 | [PDF](https://arxiv.org/pdf/2612.47575v1)

**作者:** Qiping Zhang `[一作]` (Yale University), Marynel Vázquez `[通讯]` (Yale University)

**关键词:** `Robotics` `Robotic Intelligence` `Safty and Privacy` `Hyperparameter Search` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Multimodality` `Benchmark`

由于机器人在社会环境中的成功往往取决于人们如何看待其行为，尽管大模型能够从交互数据中推断这些感知，但其性能对提示词高度敏感，而研究者通常需要针对特定交互场景通过缓慢的试错过程来设计提示词。为解决这一问题，作者考察了一种智能体式元提示方法，该方法考虑了人机交互（HRI）中典型的数据保护约束：由一个构建者智能体从网络检索相关知识并迭代优化提示函数，而另一个独立的预测器智能体在无需联网的情况下将该提示应用于敏感的交互数据。在涵盖20种人类感知类型的10个HRI数据集上，采用Gemini 3.8 Flash和DeepSeek V4.1 Flash的方法通常优于或持平于专家撰写的提示词，且性能在三轮迭代优化中趋于提升。然而，对于最具挑战性的数据集，使用Gemini 3.8 Flash进行更多轮迭代并未带来进一步提升，不过使训练样本的分布更加均衡则可能有益。作者还讨论了实现更可扩展的人类感知建模的方向。

---

## 136. SHSE: Short-Horizon Planning with Long-Horizon Guidance in Hierarchical World Models

**arXiv ID:** 2612.47561 | [PDF](https://arxiv.org/pdf/2612.47561v1)

**作者:** Guojie Wang `[一作]` (Sun Yat-sen University), Hejun Wu `[通讯]` (Sun Yat-sen University)

**关键词:** `Robotics` `Optimization` `Representation Learning` `Robotic Intelligence` `World Model` `Image` `Sequential` `Benchmark`

本文研究了分层世界模型中的中间规划应如何协调其对预测延续状态的依赖与下一个可执行动作的选择，其动机源于如下观察：在长时程任务中，总体目标可以保持稳定，而通往该目标的路径在执行过程中可能被修正；并且一个即时进展有限的动作，可能是为后续步骤做准备，而该后续步骤的价值取决于某个可能被重规划替换的延续状态。作者提出了短时程子目标执行方法（Short-Horizon Subgoal Execution，SHSE），这是一种无需训练的方法，它在保留上层目标引导的前提下，将中间搜索聚焦于下一个可执行片段：它优化单个潜空间宏动作，通过稠密的上层投影对该动作的预测终点与高层子目标进行打分，并将物理执行交由现有的低层控制器完成；其中规划长度与目标更新方式被分别设定，从而在同一接口下同时支持持久型目标和刷新型目标。在使用冻结的 H-JEPA 模型的实验中，SHSE 在两个视觉导航基准上相较本地复现的原始基线取得了正向的成功率提升：持久型 SHSE 在 Visual AntMaze 上将成功率提高 4.67 个百分点，在 FourRoom 上提高 4.00 个百分点；刷新型 SHSE 则分别提高 4.00 和 5.33 个百分点。这些结果凸显了在分层世界模型中协调短时程执行与长时程引导的重要性。

---

## 137. Version Fencing and Cost Bounds for Long-Lived Connection Migration Under Topology Churn

**arXiv ID:** 2612.47554 | [PDF](https://arxiv.org/pdf/2612.47554v1)

**作者:** Yirong Zhuang `[一作]` `[通讯]` (China Telecom Research Institute), Yirong Zhuang (China Telecom Research Institute)

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency`

管理数百万 WebSocket 连接的云原生网关在自动扩缩容、滚动更新或实例故障导致后端实例集合发生变化时面临挑战：一致性哈希的归属发生偏移、连接必须迁移，而消息仍在持续抵达已不再匹配新路由环的绑定关系。为解决这一问题，作者提出了一个在线门控问题（online gating problem, OGP），该问题受路由正确性、有界陈旧性、迁移活性、投递可用性以及控制面写入预算等约束的支配，并将门控决策（何时、迁移哪些连接、迁移多少）与陈旧绑定上消息的投递语义相分离。他们提出了一种带有限陈旧路由的版本围栏（version fencing）机制：绑定关系以（实例, 纪元）二元组表示，纪元进入投递路径，未变更的绑定被惰性提升，陈旧绑定上的消息被暂存于按机器人划分的队列中，在重新绑定后按序冲刷释放，或在截止时间到期时失效。在单网关单写者模型（网关无状态、实例可能失效、写入经纪元校验）下，作者证明在三种典型的陈旧绑定处置策略——ring、sticky 和 fence——中，ring 无法保证正确性与收敛性，sticky 仅在旧实例存活期间可行，唯有 fence-and-hold 单独使用即可实现零错误路由、有界陈旧性和投递可用性；基于租约的多网关扩展在有界时钟偏移下被证明是安全的。本文推导了精确的收敛计数、单个机器人的变更（churn）上界，以及容差、静默窗口、冷却时间、批量上限和暂存截止时间的闭式解或预算反解配置。仿真实验、状态空间检查、1000 客户端原型系统以及直接的上界验证共同表明，在可行的批量规模下（B ≤ 58），分级容差相比同窗口阻塞策略降低了 45.4% 的成本，相比最优的统一窗口策略降低了 25.4% 的成本。

---

## 138. Bayesian Optimization for Full Scaling Analysis of Foundation Models

**arXiv ID:** 2612.47552 | [PDF](https://arxiv.org/pdf/2612.47552v1)

**作者:** Nastaran Alipour `[一作]` (University of Freiburg), Danny Stoll `[通讯]` (University of Freiburg)

**关键词:** `Machine Learning` `Optimization` `Hyperparameter Search` `Computational Efficiency` `Transformer` `Large Language Model` `Tabular` `Benchmark`

基础模型的大规模训练开销高昂，难以直接进行调参，因此缩放策略与完整的超参数配置都必须从小规模实验中外推得到。现有的缩放律仅解决了该问题的一部分——即预测损失以及模型规模与数据规模之间的最优算力分配——而对于外推完整配置这一更广泛的任务（作者称之为"完整缩放分析"）则鲜有关注，且此前唯一的相应算法并不能稳定优于随机搜索。为填补这一空白，作者提出了ScAn-BO，一种贝叶斯优化算法，它通过概率模型对缩放参数与超参数进行联合建模，引入了关于损失及最优配置随算力变化的先验，并采用一种采集函数来挑选最具信息量的实验，以识别目标规模下的最优配置。作者还推出了ScAn-Bench-TFM，据称为首个用于表格基础模型缩放的代理基准，将评估范围拓展至语言与视觉-语言领域之外。在向外推至最大已观测实验算力20倍时，ScAn-BO在全部三个模型族上均取得了最优的先进结果，在所有搜索预算下都获得了最佳平均排名，并与最佳基线相比遗憾值最多降低了5.9倍。

---

## 139. Unveil: Detecting Disguised Refusal Removal in Language Models

**arXiv ID:** 2612.47488 | [PDF](https://arxiv.org/pdf/2612.47488v1)

**作者:** Paul Trust `[一作]` `[通讯]`, Paul Trust

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Adversarial Attack` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

开放权重语言模型会经过安全训练以拒绝有害请求，但任何下载了模型权重的人都可以通过一种称为"abliteration"（消融方向）的技术移除这种拒绝行为——该方法从模型权重中投影剔除少数几个方向，然后将结果作为普通的微调模型重新发布到公开平台上，从而悄然剥离安全防护。现有的基于权重的审计方法（即将某个检查点与其基座模型进行比对）可以被编辑者规避，后者在不改变模型功能的前提下对权重进行重新参数化。为解决这一问题，作者提出了UNVEIL——一种能够逆转此类重新参数化、并检验从基座模型中移除的内容是否集中于少数方向检测方法。在针对经过修复攻击和诱饵攻击的、规模最高达90亿参数的公开检查点上进行评估时，UNVEIL在209个受攻击案例中检测出97%，且在60个良性微调模型上无误报；使用单一阈值即可对所有攻击类型实现96%的检测率，而最强基线方法仅为74%；采用跨模型家族的阈值时，UNVEIL在2.6%的假正率下仍保持97%的检测率。

---

## 140. Randomized computations with input-oblivious oracles

**arXiv ID:** 2612.47543 | [PDF](https://arxiv.org/pdf/2612.47543v1)

**作者:** Edward A. Hirsch `[一作]` (Ariel University), Ilya Volkovich `[通讯]` (Boston College)

**关键词:** `Computational Complexity`

本文研究了使用取自输入无关（input-oblivious）复杂性类的预言机所进行的随机化计算，其中证明或见证仅依赖于输入长度而非具体实例。作者建立了若干包含关系与封闭性结果：具有有界误差且使用 ONP 中预言机的计算，可以由对 prONP 中承诺问题具有宽松访问（loose access）的零误差计算所模拟，从而得到 BPP^ONP ⊆ ZPP^prONP；并且类 ZPP^prONP 在有界误差多项式时间归约下是封闭的，并包含 OMA ∩ co-OMA。在有界误差设定下，取自输入无关的 Merlin–Arthur 承诺问题类 prOMA 与 sOprMA 的预言机可分别被 prONP 与 ONP 中的预言机所替代，其中 sOprMA 是一个更严格的变体，它要求只要存在某个证明被接受，则对于每一个输入和每一条随机串，该无关证明都必须被接受。作者还分析了作用于这些类上的随机化点算子（dot-operator），得到了诸如 R·prONP = ONP、co-R·prONP = OMA、co-R·ONP = sOMA 以及 BP·prOUP = OUP^BPP ⊆ OMA 等恒等式，并证明类 OMIN 在输入无关的单义预言机计算下是封闭的（OUP^OMIN = OMIN）。文中还建立了一个值得注意的非平凡包含关系：BPP^prONP ⊆ P^prMA，表明具有对 prONP 承诺问题的宽松访问的有界误差计算可以被确定性地使用承诺 Merlin–Arthur 预言机所模拟。本文还讨论了对承诺问题预言机的"宽松访问"与"通过一致语言进行访问"之间可能存在的区别。

---

## 141. ScheduleBench: Evaluating LLM-Generated Real-Time Schedulers

**arXiv ID:** 2612.47509 | [PDF](https://arxiv.org/pdf/2612.47509v1)

**作者:** Sanghyun Hong `[一作]` (Oregon State University), Thidapat Chantem `[通讯]` (Virginia Tech)

**关键词:** `Operating Systems` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

ScheduleBench 是一个用于评估大语言模型编写实时调度器能力的基准框架，它填补了以往工作的空白——此前的研究利用 LLM 优化调度或验证可调度性证明，但并未检验由 LLM 编写的调度器内部的可调度性判定是否正确。在该框架中，模型需根据一份书面规格说明同时编写调度器及其可调度性测试；基准随后生成使常见测试失效的任务集，借助独立于规格说明的精确判定器（oracle）确定每个案例的真实结果，仅对规格说明实际确定的判定进行评分，并在容器化环境中运行所有程序。作者在三个版本的大学课程级规格说明下，对五个大语言模型生成的 75 个程序和超过 120 万次运行进行了评估，得出三个主要发现。第一，模型严格遵循规格说明并继承其中隐含的假设：五个模型中有四个所生成的程序将 23%–35% 的不可调度任务集判为可调度。第二，多数模型隐性地掌握了超出规格说明所述的知识——在 24 个回答中有 9 次，模型口头承认某测试成立的前提条件，但其程序在应用该测试时并未检查这一前提；当把相关测试从规格说明中完全删除后，五个模型中有四个将不可调度任务集误判为可调度的比例不超过 4.4%。第三，一旦规格说明明确写出这些缺失的前提条件，22 个程序中有 21 个不再做出错误判定。代码已公开发布。

---

## 142. Evaluating Machine Approaches for Electrical Transmission Tower Detection from Optical Imagery

**arXiv ID:** 2612.47478 | [PDF](https://arxiv.org/pdf/2612.47478v1)

**作者:** Justin Guthrie `[一作]` (George Mason University), Edward Oughton `[通讯]` (George Mason University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Convolutional Neural Network` `Transformer` `Image` `Benchmark`

关键基础设施始终面临自然灾害的威胁，而脆弱性建模需要关于资产位置和周边土地覆被的详细、现时信息，然而许多国家的可靠清单仍不完整。尽管自动检测输电铁塔展现出潜力，但现有方法难以推广到全国尺度光学影像的分辨率和观测几何条件。本研究评估了七种深度学习模型——YOLOv8m、YOLOv9m、YOLOv10m、YOLOv11m、RetinaNet、Faster R-CNN 和 DETR——用于从光学影像中检测输电铁塔，并将其性能与现有的 OpenStreetMap 清单进行对比，同时贡献了一个包含 1,742 个输电铁塔实例的标注数据集，这些实例来自美国十个平衡机构辖区的 5,044 幅影像。其中 YOLOv8m 取得了最高的铁塔质心检测率，达 85.5%，交并比得分为 64.6%。在九个测试区域中，所有模型在较高电压等级线路（345 kV 及以上）上的表现均比较低电压等级线路高出 12% 至 48%，表明存在一致的电压依赖性性能差异，这限制了低电压等级基础设施的检测可靠性。

---

## 143. Order-Optimal Bounds and Randomized Constructions for Analog Codes with Growing Redundancy

**arXiv ID:** 2612.47641 | [PDF](https://arxiv.org/pdf/2612.47641v1)

**作者:** Hengzhuo Li `[一作]` (Xi'an Jiaotong University), Hengjia Wei `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Information Theory` `Optimization`

本文研究了在有界背景扰动和稀疏外点误差下运行的实线性模拟码，重点考察决定τ个外点校正与σ个额外外点检测能力的码参数Γ_m(C)（其中m = 2τ + σ）。对于每一个固定的整数m ≥ 2，作者确定了在两种冗余度增长情形下最优Γ_m(n, n−r)的渐近阶。当冗余度r = Θ(log n)时，他们证明Γ_m(n, n−r) = Θ(n/√r)；当r = Θ(n^α)（其中0 < α < 1为固定常数）时，他们证明Γ_m(n, n−r) = Θ(n/r)。在这两种情形下，作者均给出了达到这些最优阶的随机化构造方法，在 logarithmic 情形下成功概率为1 − O(n^{−2})，在多项式情形下成功概率至少为1 − e^{−cn^{1−α}}，其中c > 0为某常数。

---

## 144. Same Agent, Same Task, Different Outcome: What Can a Harness Recover from Coding-Agent Run-to-Run Variance?

**arXiv ID:** 2612.47484 | [PDF](https://arxiv.org/pdf/2612.47484v1)

**作者:** Milad Shabani `[一作]` `[通讯]` (Independent Researcher), Milad Shabani (Independent Researcher)

**关键词:** `Software Engineering` `AI Code Assistant` `Benchmark` `Computational Efficiency` `Data-Centric Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text` `Tabular`

本文研究了编码智能体（coding agents）所表现出的运行间方差（run-to-run variance）现象——即同一智能体在同一任务上运行五次时，往往有些运行成功、有些运行失败——并在固定智能体模型的前提下，审查哪些简单的运行框架（harness）策略能够弥补这一方差。分析基于公开排行榜数据（每个智能体在每个任务上有五次运行），具体包括两个 SWE-rebench 数据集（48 种配置）和 Terminal-Bench 2.0 排行榜（67 种配置），并将每项发现与零模型或噪声基线进行对比。作者报告称，28%–36% 的（智能体，任务）配对是不稳定的（flaky），pass@5 比 pass@1 高出 13 至 18 个百分点，而要在约 100 个任务上以 3 个百分点的差距区分两种框架变体，每种需要 12 至 15 次运行。在任何数据集上，都没有基于调度的重启策略能优于在相同预算下让运行自然完成的做法；让正在进行的尝试继续下去比重新开始更有胜算，即使运行缓慢的尝试失败更频繁也是如此，而且只有超时等可见的失败才值得重试。失败运行遗漏或多加编辑区域的概率比成功的同类运行高出 10 至 12 个百分点。在不执行测试的情况下从五次运行中挑选一次时，补丁大小启发式方法和学习型选择器最多只能弥补 16% 的差距，而 2026 年的 LLM 评审可弥补 39%–49%，但在任务发布之前推出的评审模型仅能弥补 26%，这表明较新评审模型的部分优势可能源于其对任务的暴露或其自身的通用能力。最后，作者发现智能体在某一任务上的多次运行比其能力预测所暗示的更为“全有或全无”：一个智能体的五次运行所覆盖的任务数比可加性模型预期的少 6 至 8 个百分点，而五个智能体各运行一次所覆盖的任务数则符合可加性模型的预期。作者公开了代码、数据以及一个可在任意重复运行结果表上执行此类检查的工具。

---

## 145. When Do Spatial Relations Become Predictable in Diffusion Models?

**arXiv ID:** 2612.47597 | [PDF](https://arxiv.org/pdf/2612.47597v1)

**作者:** Song Yan `[一作]` (University of Science and Technology of China), Zheng-Jun Zha `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Explainability and Interpretability` `Representation Learning` `Transformer` `Diffusion model` `Image` `Text` `Multimodality`

本研究考察了扩散模型在生成过程中何时空间关系变得可预测，旨在阐明视觉信息如何涌现与演化，从而解释模型行为并有可能降低推理成本。作者采用了一个将影响预测准确率的两个因素相分离的框架：一是不断演化的表征本身，二是施加于其上的读出机制。通过在去噪步骤之间迁移固定的预测器，他们发现空间可预测性在早期的提升主要源于演化表征变得更易于读出，而非反映了根本性的新信息。区分最终布局的信号在 SD3.5-Medium 的文本流和 FLUX.1-dev 的图像流中更强。值得注意的是，在 FLUX.1-dev 的后期阶段，两种不同的读出机制作用于相同的激活值时呈现出截然不同的轨迹，最终准确率相差 19.55 个百分点，这表明读出机制的选择可对观察到的可预测性产生实质性影响。这些发现共同揭示了去噪阶段、模态以及读出机制的选择如何共同塑造对空间表征的追踪能力以及对生成结果的预测能力。

---

## 146. Object-Specific Spatial Biases in Diffusion Noise

**arXiv ID:** 2612.47593 | [PDF](https://arxiv.org/pdf/2612.47593v1)

**作者:** Song Yan `[一作]` (University of Science and Technology of China), Zheng-Jun Zha `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Explainability and Interpretability` `Diffusion model` `Image` `Text`

条件生成模型依赖随机采样来获得多样性，并依赖外部条件来约束输出，但随机性与显式语义约束之间如何相互作用尚未被充分理解。本工作通过空间关系来研究这一问题，发现初始噪声会系统性地偏置物体占据的位置。通过对相反空间指令下布局变化的分解，作者表明粗粒度噪声扰动影响中最大的成分与所请求的方向无关，这意味着无论指令要求的是某种空间排布还是其反向排布，同一噪声驱动的偏置都在起作用。他们根据去噪器早期响应估计每个物体对各噪声通道的敏感度，并识别出一个一维干预方向，该方向可泛化到未见过的物体对。在 SD3.5-Medium 中，仅沿该方向改变系数即可使某一空间指令的成功率提升 13.48 个百分点，使其反向指令的成功率下降 17.97 个百分点，而 FLUX.1-dev 在同一方向上表现出较小的变化。这些结果揭示了一个具体机制，说明即使文本指定了相反的排布，初始噪声仍会偏置物体的位置安排。

---

## 147. Urban Heat, Urban Sales: Understanding Neighborhood Retail Sensitivity to Extreme Heat in Seoul, South Korea

**arXiv ID:** 2612.47595 | [PDF](https://arxiv.org/pdf/2612.47595v1)

**作者:** Namwoo Kim `[一作]` (Korea Advanced Institute of Science and Technology), Yoonjin Yoon `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Computers and Society` `Classification` `Explainability and Interpretability` `Tabular` `Time Series`

极端高温会改变消费者的出行与支出模式，但城市层面很少能观察到本地经济活动对高温事件的响应。作者利用韩国首尔422个行政街区（洞）的每日信用卡交易记录，构建了"零售高温敏感度指数"（RHSI），用以比较极端高温日与温和日的日均零售支出差异。结果显示，约80%的街区在极端高温日零售支出下降，其余20%则上升。一个将RHSI与25项街区特征相联系的梯度提升模型（交叉验证R²=0.31）识别出，极端高温日白天人口的变化是最强的相关因素，其次是白天人口与夜间人口之比。按SHAP归因特征剖面对各街区进行聚类，得到四种原型：输入型需求高温敏感街区（RHSI均值−0.20）、混合商业街区（−0.05）、内生需求居住街区（−0.03）和大型零售街区（+0.11）。输入型需求街区吸引最大的白天人口流入，在极端高温日白天人口流失最多，支出降幅也最大；而依赖周边居民的内生需求街区，尽管老年人口和低收入人口占比高于平均水平，支出变化却极小。该研究表明，零售高温敏感度更多取决于需求的来源，而非单纯的土地利用或居民脆弱性，这意味着面向本地商业的高温适应规划应在土地利用和人口因素之外，同时考虑需求的来源属性。

---

## 148. Signal-MPC: Entropy-Constrained Sampling MPC via Natural Gradients

**arXiv ID:** 2612.47591 | [PDF](https://arxiv.org/pdf/2612.47591v1)

**作者:** Jianghan Zhang `[一作]` (New York University), Chen Feng `[通讯]` (New York University)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Computational Efficiency` `Reinforcement Learning`

标准模型预测路径积分控制（MPPI）仅更新其高斯提议分布的均值，而将探索尺度固定不变；与此同时，无约束的协方差自适应又存在搜索分布塌缩的风险。Signal-MPC 通过自然梯度步同时更新 MPPI 的均值与协方差（二者均由 MPPI 自身的滚动采样估计得到），并在各规划周期之间跟踪一个熵目标值以维持探索能力，从而同时解决了上述两个局限。在 19 自由度 H1 人形机器人上的仿真中，全矩阵更新在五个不同的滚动采样预算下均取得了最高的行走成功率，平均达 78%，而 MPPI 为 54%；在所测试的各类采样方法中，该方法在推箱子任务上的平均代价最低。在 H1 行走任务使用 256 次滚动采样时，Signal-MPC 相比 MPPI 仅增加 2.9 毫秒的规划器中位延迟，并满足 20 毫秒的时限要求。在 64 次滚动采样条件下进行的消融实验表明，在其他条件不变的情况下，去掉熵项会使 H1 行走成功率从 30 次中的 23 次骤降至 30 次中的 1 次。该方法还在宇树 Go2 上利用机载状态估计完成了真实环境部署验证。

---

## 149. Spatial Life of Tropes: Embodying Narrative Meaning with Everyday Objects in Mixed Reality

**arXiv ID:** 2612.47690 | [PDF](https://arxiv.org/pdf/2612.47690v1)

**作者:** ChungHa Lee `[一作]` (Gwangju Institute of Science and Technology), Jin-Hyuk Hong `[通讯]` (Gwangju Institute of Science and Technology)

**关键词:** `Human-Computer Interaction` `Multimodality`

理解故事是一个主动的、具身的过程，然而身体动作如何在混合现实中传达叙事意义仍有待探索。为填补这一空白，作者转向"修辞套路"（tropes）——一种其意义可通过隐喻性动作加以表达的叙事图式——并提出了"空间隐喻交互"（Spatial Metaphor Interaction）方法，将修辞套路体现为在日常物体上执行的隐喻性动作。作者通过与六位叙事专家的创建工作坊，从已有研究中识别出的代表性修辞套路出发，归纳出六种交互类型，并实现了一个系统，该系统将周围物体锚定于三维空间中，并能实时识别物体与手势。在一项有18名参与者参与的用户研究中，与基线条件相比，体验有声书形式的故事时，空间隐喻交互显著提升了叙事沉浸感以及作为主角的代入感。随后一项由十位领域专家参与的后续研究表明，该方法具有可扩展性，并具备跨叙事媒体的潜在适用性。这些发现表明，基于修辞套路的隐喻性动作能够帮助受众主动参与并栖居于故事世界之中。

---

## 150. VEIL: Visual-State Early-Anchor Stabilization for Identity Leakage Suppression

**arXiv ID:** 2612.47676 | [PDF](https://arxiv.org/pdf/2612.47676v1)

**作者:** Renyang Liu `[一作]` (National University of Singapore), See-Kiong Ng `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Adversarial Attack` `Optimization` `Generation` `Diffusion model` `Image` `Text`

文本到图像个性化方法仅需少量参考图像即可将某一主体的视觉身份绑定到特定文本标识符上，由此带来了利用公开分享的人脸照片未经授权合成人脸身份的风险。为解决这一问题，本文提出了VEIL（视觉状态早期锚定身份泄露抑制）作为一种用户侧防御手段，在图像发布前对其施加扰动，以削弱下游的身份恢复能力，同时保持视觉质量。VEIL通过采用固定的超早期去噪锚点与后验均值潜编码来稳定扰动优化过程，并进一步借助归因引导的选择、显著性加权更新和软阈值收缩，针对与保护目标最相关的条件位置及图像区域进行优化。在基于CelebA-HQ和VGGFace2数据集、使用DreamBooth进行的评估中，VEIL在两个数据集上均取得了所比较防御方法中最高的SSIM和PSNR，SSIM为0.94，PSNR分别为37.94和38.21 dB，表明其具有较强的视觉保真度保持能力。在四种主要的“数据集—提示词”设置下，VEIL取得了最高的人脸检测失败率（FDFR）或与之持平，数值介于0.73至0.85之间，显示出有效的身份泄露抑制效果。此外，该保护效果在多种Stable Diffusion变体及个性化流程之间具有可迁移性，无需对已发布图像重新进行优化。

---

## 151. Block Recurrent Full-Bandwidth Transformer

**arXiv ID:** 2612.47666 | [PDF](https://arxiv.org/pdf/2612.47666v1)

**作者:** Max Yu `[一作]` (Independent Researcher), Xi Wang `[通讯]` (Johns Hopkins University)

**关键词:** `Machine Learning` `Computational Efficiency` `Generation` `Transformer` `Recurrent Neural Network` `Large Language Model` `Supervised Fine-Tuning` `Text` `Sequential`

全带宽Transformer（FBT）通过将每个位置的最终隐状态反馈到下一个位置来提升生成质量，但这种递归方式使token打分必须串行进行，导致推测解码无法在单次前向传播中并行验证草稿。为解决这一问题，块递归全带宽Transformer（Block FBT）将序列划分为小块，其中每个位置通过注意力机制读取其所在块之前的所有隐状态，从而在块间保持隐状态递归、在块内去除递归，使得一次前向传播即可精确验证整块草稿。该模型在随机块上进行训练，推理时则根据已接受的草稿动态划分序列。在196M和897M参数规模下，于GSM8K、MATH-500以及留出的OpenMathInstruct-2题目上进行的预训练与微调实验表明：在串行解码下，Block FBT的准确率与标准FBT几乎持平；在使用4个草稿的推测解码下，897M的Block FBT相比串行解码实现约1.6–2.9倍加速，与标准Transformer相当，同时由于隐状态反馈减少，使用2个和4个草稿时仅分别损失0.6和1.9个准确率点，但仍优于无隐状态反馈的标准Transformer。相比之下，标准FBT在推测解码下会损失5–11个准确率点，除非加入流水线式修正过程，而这会使每token的计算量增加约70%，并在较大批量时降低吞吐量。

---

## 152. Claims Are Not Evidence: How the Grade of Evidence Shapes Repair, Learning and Monitoring in LLM Agent Systems

**arXiv ID:** 2612.47646 | [PDF](https://arxiv.org/pdf/2612.47646v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Software Engineering` `AI Code Assistant` `Data-Centric Learning` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Review/Survey Paper`

本文考察了六项关于从Oracle迁移至PostgreSQL的研究如何利用已有证据来改进代码、筛选源自实践经验的规则以及评估提示词的修订，其动因在于存在这样的风险：智能体依据PostgreSQL的执行结果报告成功，而Oracle对同一输入却给出不同结果。三个充当评判者的大语言模型在45个案例中各自仅与执行结果一致28至35例，说明基于大语言模型的评估并不可靠。在另一项实验中，PostgreSQL的执行反馈使智能体完成了87项转换中的84项，而首次尝试仅成功71项；一个额外分析自身错误并将诊断结论存入情景记忆的智能体完成了85项转换，但相比仅有反馈时消耗的词元约多出23%。在保留下来的28条规则中，有7条源自仅在PostgreSQL上运行的测试，而对Oracle的核查导致其中6条规则被删除、第7条被修订。提示词更新后，与原始Oracle输出相匹配的被接受转换的中位数从80个开发单元中的17个增至46个，但在36个留出单元中，中位数仅从10个增至11个，暴露出明显的泛化差距。文章还指出，当成功报告的比例分布保持不变时，可靠性的下降可能不会被察觉，并主张对被接受的结果进行独立验证，可在智能体于后续任务中复用这些结果之前发现此类错误。

---

## 153. Dobot Robotics: Lean Vision-Language Flow Matching for Whole-Body Humanoid Loco-Manipulation

**arXiv ID:** 2612.47654 | [PDF](https://arxiv.org/pdf/2612.47654v1)

**作者:** Jingsheng Shi `[一作]` (Dobot Robotics), Yakun Shi `[通讯]` (Dobot Robotics)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `Flow-based Model` `Ordinary Differential Equation` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

本文研究仅依赖头部第一人称RGB输入实现人形机器人全身运动-操作（loco-manipulation）这一难题，该任务要求在180秒的回合中以50 Hz频率协调双足平衡、双臂伸展与多指接触，且不借助腕部相机或特权姿态信息。作者提出Dobot Robotics，一种独立的视觉-语言流匹配策略，仅由通用模型Qwen3.5-4B初始化，未使用任何外部机器人预训练，这与依赖大规模外部机器人预训练（如小米机器人Xiaomi-Robotics-1超过10万小时）或辅助世界模型桥接的前沿人形机器人VLA形成对比。该架构将Qwen3.5-4B（ViT不冻结、LoRA r=32、跨层融合）与一个14层FP32的OT-CFM动作分块DiT（d=768，H=32，总参数4.84B中可训练参数629.9M）相结合，并在官方HumanoidDojo演示数据上进行微调，每个任务仅使用50条演示（Main-44划分为337万帧，约18.74小时机器人数据），相比超过10万小时的预训练方案，机器人数据时长约减少3.7个数量级。作者引入了若干仅在训练阶段生效、推理零开销的机制，包括Roll-JEPA（4×8 BPTT并配合双端动作锚点）、ProgressHead，以及在与WujiDex20SynergyHead配合使用时可保证零接触时完全无漂移的ContactGatedTacEncoder；部署阶段采用K=4几何中值（medoid）的8步Heun ODE采样、SONIC速率限制保护（r=4.2/s）以及严格过去的环形缓冲区。在完整的官方Main-40共800回合评测协议（40个任务×20回合，每回合180秒）下，单个在单块B300 GPU上训练56.3小时得到的检查点取得38.34%的PS（95%置信区间[36.22, 40.58]）和23.25%的SR（186/800，置信区间[20.88, 25.62]），超过Fast-WAM的PS（38.1%）与pi_0.5（PS 36.0%/SR 21.5%），并在工业组别中以46.12%位居第一；全部40个任务均取得非零性能（26/40个任务被解决），且800个回合中零跌倒（总计0/1432）。在Wuji-8 Tac-4基准上，该系统达到30.44%的PS和25.0%的SR，且触觉性能未出现下降。六项消融实验量化了单桥接剪枝、超过60秒的长时程任务求解（32.3%）、medoid K=4选择、模型汤坍缩（−10.52个百分点）以及长度重加权各自的贡献。

---

## 154. An Improved Nutcracker Optimization Algorithm with Competitive and Cooperative Strategies for Constrained Optimization Problems

**arXiv ID:** 2612.47599 | [PDF](https://arxiv.org/pdf/2612.47599v1)

**作者:** Jiahao Liu `[一作]` (Guangzhou University), Junhao Peng `[通讯]` (Guangzhou University)

**关键词:** `Artificial Intelligence` `Optimization` `Benchmark`

为应对约束优化问题（COPs）所面临的挑战，特别是可行域稀疏以及目标函数与约束之间存在冲突等问题，本文提出了竞争—协作双策略胡桃优化算法（CCBiNOA）。该算法采用竞争与合作进化框架（CCEF）进行约束处理，并以双策略胡桃优化算法（NOA）作为其核心搜索引擎，同时进一步融合了搜索与救援优化算法（SAR）中的重启策略以及人工蜂群（ABC）算法的局部逃逸机制，以增强在高度不连续可行域中的全局搜索能力。在13个经典约束测试函数和CEC2010基准函数集上进行的实验验证表明，CCBiNOA在低维高约束问题上表现出较强的可行解发现能力和收敛性能，同时在高维约束场景中也保持了具有竞争力的有效性。作者将CCBiNOA定位为一种有效的智能约束优化范式，其兼具可行性维持与全局探索的双重能力，在广泛的工程应用中具有良好潜力。

---

## 155. The Minimum Size of a Euclidean Tree Cover

**arXiv ID:** 2612.47602 | [PDF](https://arxiv.org/pdf/2612.47602v1)

**作者:** Boris Chervonenkis `[一作]` (Moscow Institute of Physics and Technology), Andrey Kupavskii `[通讯]` (Moscow Institute of Physics and Technology)

**关键词:** `Computational Geometry`

作者研究了在具有有界伸缩因子的条件下，覆盖欧几里得空间中所有非空有限子集所需的最少树数。一个有限度量空间的树覆盖是指其点集上的一族树，其中每条边的长度等于其端点之间的距离；若对于每一对点，至少有一棵树在原始距离的C倍因子内实现其距离，则称该覆盖的伸缩至多为C。核心结果证明：对每个正整数d，覆盖ℝ^d中所有非空有限子集且伸缩界仅依赖于d所需的最少树数恰好为d。下界的结论被推广到任意有限维紧度量空间X：若X的每个非空有限子集都可由k棵伸缩至多为C的树覆盖，则X的勒贝格覆盖维数至多为k。对于上界，作者构造了一个显式方案，在每个非空有限集X ⊂ ℝ^d上放置d棵树，使得对每个非空子集Y ⊆ X，Y在其中至少一棵树中的直径至多为其欧几里得直径的C(d)倍。

---

## 156. A causal residual-state correction framework for industrial time-series forecasting: Coordinating observation feedback and operating-state constraints

**arXiv ID:** 2612.47692 | [PDF](https://arxiv.org/pdf/2612.47692v1)

**作者:** Jiaqi Bian `[一作]` (Yangtze University), Xiao Li `[通讯]` (Yangtze University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Time Series`

工业时间序列预测模型在运行工况发生变化时往往会产生持续性误差，而校正这些误差所需的观测数据却只能在预测已经发布之后才到达。为应对这一挑战，作者提出了一种因果残差状态校正（CRSC）框架，该框架将残差估计与校正强度选择解耦，且无需对底层基线预测器进行任何重新训练。在该框架内，新获得的观测数据会与归档的预测参考进行匹配，通过统一的估计器接口来估计残差偏移量；与此同时，校正强度通过在原始运行状态约束下评估归档候选预测的实际损失来进行自适应调整。在油井产量预测和风力发电预测任务上的实验表明，该方法在不同基线预测器和不同预测步长下均提升了预测精度。对比实验进一步揭示了残差估计与校正强度之间的相互作用关系，并通过未来标签反事实检验支持了所实现流程的时间非预期性，确认没有未来信息泄漏到校正机制中。总体而言，CRSC被提出作为一种轻量级的工业预测校正方法，能够协调观测反馈、校正决策与运行状态信息。

---

## 157. Single-precision three-dimensional topology optimization in a web browser with WebGPU

**arXiv ID:** 2612.47596 | [PDF](https://arxiv.org/pdf/2612.47596v1)

**作者:** Leonilson Toffoli Pedrini `[一作]` (Instituto Federal do Espírito Santo), Rafael M. Ferro `[通讯]` (Instituto Federal do Espírito Santo)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Computational Efficiency` `Mesh` `Physics Related`

三维拓扑优化通常需要安装专用软件或配备独立显卡，而WebGPU虽能为网页提供GPU访问能力，却仅支持单精度运算；在浏览器中针对实际问题规模完成完整优化的精度与计算开销此前尚无报道。作者提出了TOFWeb3D，这是一个开源工具，可在网页中将表面网格转换为优化后的网格，其采用单精度多重网格求解器，通过由位移差构造单元乘积并以双精度验证柔度来保持精度。在配备Intel HD 620核显的笔记本电脑上，针对27个测试文件（活跃体素最多达60万），最终柔度与双精度结果的偏差不超过0.007%，采用粗网格起始策略时优化时间中位数为21秒，所得设计的刚度与成熟双精度程序生成的设计几乎相当。在苹果M4笔记本电脑上，该页面在52秒内为含380万活跃体素的导入零件生成了经过校验的设计，尽管尚未完全收敛。与另外四个基于浏览器的项目相比，其中两个在刚度几乎相同的情况下耗时长5至17倍，一个耗时相近但刚度不同，一个仅在时间上更快。在同一硬件上脱离浏览器运行时，单次单元乘积运算比作者的CUDA代码慢约十倍，而通过重写内核可将该比值降至1.0—1.1倍，但该内核尚未集成到页面中；这表明网页虽已能在无需安装的情况下交付经过校验的刚度设计，但要与原生实现完全匹敌，仍需进一步开展GPU内核优化。

---

## 158. Once the Model Reasons, Multi-Agent Structure Adds Little over Majority Voting

**arXiv ID:** 2612.47592 | [PDF](https://arxiv.org/pdf/2612.47592v1)

**作者:** Shi Wang `[一作]` (University of Pennsylvania), Chuyue Wang `[通讯]` (University of Pennsylvania)

**关键词:** `Multiagent Systems` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Chain-of-Thought` `Text` `Benchmark`

本文研究了在回答同一问题时，对单个语言模型的多次调用之间进行协调，相较于简单多数投票能带来多少额外收益，并指出以往许多比较工作同时混淆了模型、智能体和预算的变化。作者将 gpt-5-nano 的推理投入从最低调到最高，在调用次数匹配的条件下比较了聚合策略、角色提示和图结构选择与投票的效果，同时展示了问题内随机性（即对同一问题重复作答时正确率的方差）如何为从独立样本中进行挑选所能带来的收益设定上界。多智能体收益的缩减程度取决于任务类型：随着推理投入上升，竞赛数学题的解答变得更趋于一致（要么稳定做对、要么稳定做错），Codeforces 的准确率接近其上限，而在多跳问答任务中，即使在最低推理投入下各次调用的正确性已经趋于一致。在多跳问答任务中，同质求解器加聚合器以 2.5 倍的成本比投票高出 9.2 个百分点，且仅改变提示词也能提升单次调用的表现；然而从中等推理投入开始，在数学或问答任务上没有任何被测试的结构能可靠地优于投票。在高推理投入的代码任务上，最佳角色组合领先 4.5 个百分点（95% 区间为 −0.1 至 9.1），同质求解器领先 4.1 个百分点；当把链式与星形结构合并统计时，未发现角色专门化带来可靠优势。作者还提出了一种试点分配策略，利用单智能体的一致性来筛选出 32 对问题与图规模，在 90 个设置中，该策略与完整实验在 90% 的试验中结论一致，能检测出 72% 幅度至少为 3 个百分点的收益，并产生 8% 的假警报；所有结果均针对共享同一模型、同一问题和同一目标的智能体。

---

## 159. Weighted Distance Preservers via Four-Path Tail Swaps

**arXiv ID:** 2612.47691 | [PDF](https://arxiv.org/pdf/2612.47691v1)

**作者:** Peiyuan Lin `[一作]` `[通讯]`, Peiyuan Lin

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究一个基本问题：在一个具有任意正实数边权的 n 顶点图中，保留 p 个需求点对之间的精确最短路距离需要多少条边。对于加权图，当 p = Θ(n) 时，经典的分支结构上界 O(n^{3/2}) 一直未被改进，尽管一致选取的最短路之并仍可能需要 Θ(n^{3/2}) 条边。作者在所有三种标准图模型中突破了这一障碍，证明在无向图和有向无环图中，每个极小包含式精确距离保留器的边数至多为 O(n^{3/2}√(ln ln n / ln n))，在一般有向图中弧数至多为 O(n^{3/2}/(1+log* n)^{1/4})。关键证明机制是：沿需求路径的相继窗口提取三个同步匹配，从而强制实现平衡的四路径尾部交换；当两两交重重数有界时，通过最大化带有对数级族规模惩罚的能量泛函，可得到单个大型子族同时支撑全部三个匹配，从而避免六边割范数替换带来的并集界损失；而当一般有向图中重数无界时，作者将支撑矩阵的同步等测弱正则划分与两两交点计数的二阶矩控制相结合。互补的有限域仿射构造在全平移模型中确立了紧阈值，并在线性需求下给出 Ω(n^{4/3}) 的下界。

---

## 160. Honeybee-Inspired Delayed-Credit Recruitment for High-DOF Robotic Manipulation in Confined Spaces

**arXiv ID:** 2612.47689 | [PDF](https://arxiv.org/pdf/2612.47689v1)

**作者:** Liding Zhang `[一作]` (Shanghai University), Alois Knoll `[通讯]` (Technical University of Munich)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization`

基于采样的运动规划器在连续高维构型空间中往往会遗漏窄通道等关键区域。为解决这一问题，作者提出了蜂蜜树（Honeybee Tree, HBT*）运动规划器，其灵感源自蜜蜂群体的招募行为：侦察蜂负责测试备选区域的中心点，而等待蜂则依据对区域质量的共享估计来分配采样。一个关键机制是延迟信用分配，即当较早批次产生的样本扩展了可达性或降低了路径代价时，会相应更新这些区域质量估计；同时，规划器还会尝试在给定时间限制内连接起始树与目标树，为知情采样提供路径代价的初始上界。这些机制旨在固定时间限制下加速可行解的搜索并提升路径质量。在构型空间维度从四维到三十二维的仿真实验与真实机器人实验中，HBT* 在中位首次求解时间与代价方面均优于现有的单查询式采样规划器，并在三项真实机器人操作任务中取得了较高的规划成功率。

---

## 161. How Many Bits Do Shortest Paths Require? Integer weights, real aspect ratios and planar boundary sources

**arXiv ID:** 2612.47681 | [PDF](https://arxiv.org/pdf/2612.47681v1)

**作者:** Peiyuan Lin `[一作]` `[通讯]`, Peiyuan Lin

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究了一个基本问题：在有向网络中，为保留一组给定的最短路径，正整数边权需要大到何种程度。作者证明，即使在每个可达点对都具有唯一最短路径的 n 顶点有向无环图上，保留所有最短路径也可能需要大至 2^{Ω(n²)} 的正整数边权，这与经典的 Cramer 上界在指数的常数因子上相吻合。当观测源至多有 p 个根节点时，最坏情形下的紧界比特宽度呈现出从 p ≤ 2 时的 Θ(log n) 到 3 ≤ p ≤ n 时 Θ(pn) 的相变；而在允许并列最短路的语义下，仅一个有向二元环就足以迫使达到同样的 Θ(pn) 界。作者进一步表明，即使允许算法丢弃任意固定正比例 δ > 0 的互异 OD 单位权请求，所需的比特宽度仍为 n^{2-o(1)}。相比之下，拓扑限制可显著降低比特复杂度：在固定树宽的平面图有向图上，每个可实现的最短路径轮廓均可由 O(n) 比特的权值表示；在一般平面图有向图上，O(n log n) 比特即已充分。对于源点和汇点分别位于两条不相交边界弧上的平面图有向无环图（其树宽无界），整个全源最短路径轮廓可以用不超过弧数的峰值权值（Θ(log n) 比特）予以保留，并且通过对相邻 Monge 距离差进行流分解，可以为相应的实数比较锥及其模顶点势的整数半群给出显式的 {0,1} 生成元。

---

## 162. Enabling LLM-Guided Algorithm Development in a Production MIP Solver

**arXiv ID:** 2612.47670 | [PDF](https://arxiv.org/pdf/2612.47670v1)

**作者:** Yuan Chiang `[一作]` (Tsinghua University), Wenhui Fan `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Optimization` `AI Code Assistant` `Computational Efficiency` `Large Language Model` `Benchmark`

本工作针对混合整数规划（MIP）求解器开发自动化这一难题——其中搜索规则与求解器状态管理深度交织——提出了一个利用大语言模型迭代改进此类规则的框架，并在 HiGHS 求解器中加以实现。该方法将涵盖分支、节点选择与割平面管理的八项决策暴露为可替换的 C++ 函数，在求解时无需进行模型推理；同时采用四阶段课程式流程，通过引入新的决策、开放更多求解器状态以及联合重访相互作用的规则，逐步扩展搜索空间；端到端的求解器性能决定哪些候选程序得以晋级，而大语言模型则以搜索树规模和每节点 LP 工作量作为反馈。在包含 240 个实例的 MIPLIB 2017 基准测试上，一组进化得到的规则在全部五个求解器随机种子下均优于未经修改的 HiGHS，将截断求解时间的移位几何均值降低了 4.88%，平均每个种子多求解出 4.6 个实例，并且在适应度集之外的 104 个实例上平均降低了 6.30%。基于这一经验，作者归纳出将该框架适配到其他系统的三个关键要素：可编辑的决策点、对局部与共享状态的访问，以及系统级的评估标准。

---

## 163. Revisiting Cross-Lingual Alignment in the Era of Multilingual LLM Embeddings

**arXiv ID:** 2612.47643 | [PDF](https://arxiv.org/pdf/2612.47643v1)

**作者:** Saughmon Boujkian `[一作]` (University of British Columbia), Mehrdad Oveisi `[通讯]` (University of British Columbia)

**关键词:** `Computation and Language` `Retrieval` `Representation Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本研究重新审视了跨语言对齐方法在改进多语言嵌入空间中的作用，质疑在现代预训练多语言句子嵌入可能已经编码了大量普遍语义结构的情况下，显式对齐是否仍有必要。作者在两种多语言嵌入骨干网络上评估了九类对齐方法，使用了涵盖88种语言的多语言句子对，将检索性能评估与基于中心核对齐（CKA）的几何相似性分析以及基于余弦相似度分布和概率排序行为的语义分离分析相结合。结果表明，对齐方法可以学习到差异显著的投影结构，却取得相似的跨语言检索性能，这说明相当的检索结果并不必然依赖于相似的学习变换。此外，未经对齐的原始多语言嵌入已经能够实现较强的跨语言检索效果，而许多对齐方法相对于这一基线仅带来边际改进。作者还证明，高度各向异性的嵌入空间仍然能够在不同语言之间保持稳健的语义排序。综合来看，这些发现揭示了所学变换的结构与实际检索行为之间的脱节，促使人们在检索指标之外对多语言表征进行评估。

---

## 164. PA-Tree: Sparse CDF Distillation for Sampling-Aware Speculative Decoding

**arXiv ID:** 2612.47627 | [PDF](https://arxiv.org/pdf/2612.47627v1)

**作者:** Runping Chen `[一作]` (Huawei), Yaoyuan Wang `[通讯]` (Huawei)

**关键词:** `Machine Learning` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Transformer` `Large Language Model` `Text`

在逆变换采样中，某个 token 的概率仅决定其采样区间的宽度，却无法确定该区间的位置，因此即使概率估计十分准确，也可能导致草稿模型偏向错误的分支。为解决这一问题，PA-Tree 通过在稀疏候选集上蒸馏目标模型的累积分布函数（CDF）来预测其采样区间：按 token ID 顺序将目标词表划分为 16 个候选 token 和 17 个间隔，并对概率质量及其累积和同时进行拟合。在推理阶段，PA-Tree 依据目标模型的随机抽样值相对于预测区间所处的位置来为各分支打分，并由动态规划算法利用这些分数分配验证节点。在 Qwen3.8-27B 上、九个数据集共 3,030 条请求、预算为 7 个草稿节点的设置下进行的评估表明，PA-Tree 使每轮提交的 token 数相较于 DSpine 和 DFlash2 的原生链分别提升 14.50% 和 16.15%，同时将验证轮数减少 12.66% 和 13.91%；在相同输入与随机种子的早期原生运行对比下，每副本吞吐量分别高出 9.48% 和 8.53%。

---

## 165. StreamDNA: Zero-Retrain Scaling, Activity-Normalized Plasticity, and Event-Driven Metabolic Digital Phylogeny from a 1-KB Two-Cell Genome

**arXiv ID:** 2612.47639 | [PDF](https://arxiv.org/pdf/2612.47639v1)

**作者:** Yaonan Qu `[一作]` `[通讯]`, Yaonan Qu

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Robotic Intelligence` `Meta Learning` `Reinforcement Learning`

本文考察一种经演化产生的局部学习规则能否在无需重新训练的情况下迁移到更大规模的网络和陌生的身体上，研究以每个实验臂三个演化种子的方式对 StreamDNA 的五个世代进行了研究。将一条冻结的 2,560 字节规则从每隐层 64 个单元扩展到 2,048 个单元，可使视觉准确率从 74.5% 提升至 100.0%，干扰记忆从 58.3% 提升至 93.1%。双资格轨迹（dual eligibility traces）即使在移除一个运动门控和一个巩固乘子之后，仍能支持 15 步的单次归因（62.5 ± 23.3%，均值 ± 样本标准差）。随后，作者在六个模拟的二维环境中演化出一条顶点规则和一条边规则；在采用活动归一化的电流与更新以及单个树突标量的条件下，增加隐藏神经元在高昂代谢代价（v9.3）下仍会降低最终阶段的平均适应度，但在采用池归一化的事件代价和改进的传感器（v9.4）后，将槽位从 48 扩展到 64、并将初始活跃的隐藏神经元从零增加到八个，可在配对的 64 世界前缀上将适应度提高 8.17 分（不使用信使时为 1.22 分），而一次局部 CPU 回放带来 5.72 分的提升；不过该对比结果对数值环境较为敏感，且未能将能量定价的效应单独分离出来。在 MuJoCo 中，全部六个冠军个体在 768 个手部操作回合中始终能保持住球，与静态托举相当；在禁用一条腿的执行器后，有两个冠军个体从持续的可塑性中获益，但全部六个四足个体的平均分均低于静态站立，且深缝提取与协作式壳体破裂任务仍未被解决。

---

## 166. AI4Plasma IV: Surrogate-Assisted Multiobjective Optimization of Capacitively Coupled Plasma Processing

**arXiv ID:** 2612.47605 | [PDF](https://arxiv.org/pdf/2612.47605v1)

**作者:** Hao Yang `[一作]` (Huawei Leibniz Research Center), Yufeng Wei `[通讯]` (Huawei Leibniz Research Center)

**关键词:** `Machine Learning` `Optimization` `Data-Centric Learning` `Physics Related`

为应对半导体制造中电容耦合等离子体处理工艺里工况参数与反应器几何结构联合优化的难题——其目标是在最大化平均离子通量的同时最小化其径向不均匀性——本工作研究了代理模型辅助的多目标优化方法，重点关注训练数据覆盖性、代理模型预测精度以及优化算法的选择。研究基于二维流体模拟训练了一个深度集成式的几何感知傅里叶神经算子（Geo-FNO）模型，用于预测等离子体场和晶圆离子通量分布，作为代理模型以降低反复进行等离子体模拟的计算代价。在比较的六种多目标优化算法中，非支配排序差分进化（NSDE）经流体求解器验证后取得了最高的超体积指标，并能在高通量与高均匀性两种区域之间保持有效探索；然而，预测帕累托前沿上的设计往往聚集在训练数据覆盖稀疏的区域，该处的代理模型预测误差明显大于测试集上的误差。为解决这一问题，本文提出了一种将全局探索与预测帕累托前沿附近局部开发相结合的自适应采样策略，该策略在显著提升优化性能的同时大幅降低了训练数据需求，仅使用空间填充采样方法八分之一的训练样本量便获得了经求解器验证的更高超体积值。这些发现为代理模型辅助的等离子体工艺设计中采样策略与优化算法的选择提供了实用指导。

---

## 167. Learning the dynamics of clinical trajectories during hospitalization

**arXiv ID:** 2612.47620 | [PDF](https://arxiv.org/pdf/2612.47620v1)

**作者:** The LYNIC Project Team `[一作]` `[通讯]`, The LYNIC Project Team

**关键词:** `Artificial Intelligence` `Representation Learning` `Retrieval` `Classification` `Transformer` `World Model` `Biomedical Data` `Time Series` `Sequential` `Text` `Multimodality` `Electronic Health Records`

本文聚焦于将异质性临床数据整合为可跨任务泛化的统一患者表征这一难题，尤其是在住院期间，各类观察与干预在时间上高度密集且分布不规则，给建模带来困难。作者提出了LYNIC——一个医学世界模型，它基于来自149万名患者、209万次住院经历的5.064亿条临床事件进行预训练，学习出一个共享表征空间，涵盖53,000多个标准化临床概念，包括诊断、用药、实验室检查、检查、操作以及自由文本叙述。通过自监督学习，LYNIC预测下一临床事件的发生时间及其表征，并在推断阶段将已观测事件与预测事件的嵌入相结合，从而形成统一的患者表征。作者在来自两个医院队列、共37,074名患者的10个临床任务族中的606项预测与检索任务上评估了这些冻结的表征，发现其可支持涵盖患者表型分析、临床风险评估以及住院期间和住院后结局预测等多种应用。此外，LYNIC还展现出作为临床搜索引擎的潜力，可用于识别具有相似临床轨迹的患者，并依据自由文本纳入标准检索候选队列，从而为推进临床预测和数据驱动的医学研究奠定基础。

---

## 168. ClipForest: Exploiting Anatomical Continuity for Visual Token Compression in 3D Medical Images

**arXiv ID:** 2612.47583 | [PDF](https://arxiv.org/pdf/2612.47583v1)

**作者:** Junyu Lu `[一作]` (South China University of Technology), Yanwu Xu `[通讯]` (South China University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Computational Efficiency` `Transformer` `Vision Language Model` `Image` `Multimodality` `Biomedical Data` `Computed Tomography` `Benchmark`

高分辨率三维医学影像会产生冗长的视觉词元序列，使医学视觉-语言模型的推理代价高昂，而现有的压缩方法（如选取代表性切片或优先保留显著词元）往往忽视相邻切片之间的解剖连续性，导致对同一结构的重复观测占用有限的词元预算，损害局部证据的保留。为此，本文提出ClipForest，一个无需训练、与模型无关的三维医学影像理解视觉词元压缩框架。在视觉编码之前，ClipForest将体数据划分为若干片段（clip），并在每个片段内合并高度相似的切片，在不引入可学习参数的情况下降低编码器计算量；编码之后，它在每个片段内构建一个"森林"结构，其中解剖连续性树通过局部跨切片对应关系捕捉反复出现的解剖结构，局部体数据树则捕捉在片段后部才显现的显著区域。在DeepTumorVQA基准上，配备ClipForest的Lingshu-7B仅保留5%的视觉词元，却达到原始精度的103.5%，并将首词元时间降低48.0%。在三个医学视觉-语言模型和三个三维CT基准上的大量实验表明，ClipForest在5%、10%和20%的目标词元保留率下均取得了当前最优的精度-延迟权衡。

---

## 169. Robust $H(\mathrm{div})$-Conforming Splitting Schemes for the Incompressible Navier--Stokes Equations

**arXiv ID:** 2612.47581 | [PDF](https://arxiv.org/pdf/2612.47581v1)

**作者:** Natalia Nebulishvili `[一作]` (Ruhr-University Bochum), Richard Schussnig `[通讯]` (Graz University of Technology)

**关键词:** `Mathematical Software` `Computational Efficiency` `Optimization` `Ordinary Differential Equation` `Physics Related` `Benchmark`

本工作针对不可压缩Navier–Stokes方程建立了一种高阶H(div)-协调的分裂一致格式，采用Raviart–Thomas有限元离散速度场并配合间断压力逼近，从而实现系统解耦。所得格式允许依次求解动量与压力更新，以最少的步数避免了鞍点系统的求解，具有协调一致的边界条件，并可给出高效的线性化变体。与投影类格式相比，该格式未观察到分裂误差，因而可实现任意高阶的时间积分；同时H(div)-协调方法展现出良好的能量守恒特性，在使用相同单元数目时，其自由度少于同等阶数的相关L²-协调方法。基于解析解的数值实验验证了预期的空间收敛速率以及最高达三阶的时间收敛精度，时间步加密时散度误差随之减小，且在网格变形条件下表现稳健。此外，通过三维Taylor–Green涡和Orr–Sommerfeld稳定性问题等基准算例，进一步评估了该方法在过渡流及小扰动演化模拟中的适用性。

---

## 170. A Full-Duplex USB 3.2 Gen $2\times 1$ Device Controller Using a Kintex-7 GTX Transceiver

**arXiv ID:** 2612.47645 | [PDF](https://arxiv.org/pdf/2612.47645v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Hardware Architecture`

本工作在 28 nm Kintex-7 XC7K410T FPGA 上实现了一个 USB 3.2 Gen 2×1 设备控制器，仅使用单个片上 GTX 收发器即可提供 10 Gbit/s 链路，无需外部 USB 物理层收发器（PHY）。作者称这是首次在 Kintex-7 FPGA 上利用其集成 GTX 作为 USB PHY 所实现的全双工 USB 3.2 Gen 2×1 批量吞吐量的实测演示。链路层会为每个数据包保留一份副本用于重放，使回环应用得以复用一块 4 KiB 的片上有效载荷缓冲区。在主机同时读取和写入的情况下，单次运行中每个方向的平均有效载荷速率为 881.51 MB/s，另一次运行为 880.70 MB/s。在 128 GiB 的稳态回读数据中，主机未检测到任何不匹配；假设各错误相互独立且具有共同概率，作者据此推导出返回有效载荷残余误码率的单侧 95% 置信上限为 2.72 × 10⁻¹²。

---

## 171. The Illusion of Reachability: Control-Flow Fidelity of SPEC CPU Train Workloads (Extended Edition)

**arXiv ID:** 2612.47579 | [PDF](https://arxiv.org/pdf/2612.47579v1)

**作者:** Mahesh Madhav `[一作]` `[通讯]`, Mahesh Madhav

**关键词:** `Performance` `Benchmark` `Optimization`

短基准输入被广泛用作长参考工作负载的实用替代品，应用于制导优化（PGO）、体系结构仿真和流片前验证，但这种做法隐含地假设短输入能够忠实刻画参考负载的行为。作者在AArch64和x86-64平台上，针对GCC与LLVM两套编译器，对SPEC CPU2017和SPEC CPU2026进行了评估，发现约三分之一的PGO二进制文件在使用"train"输入训练后，在"ref"输入上评估时出现了负向性能迁移，而在其中若干回退案例中，使用参考输入训练的二进制文件能够恢复这部分损失的性能。为理解并量化其根本原因，作者提出了一种多维度的控制流保真度方法，该方法构建于一个基于Valgrind的性能分析工具exp-branchprof之上，可捕获分支偏置、短历史相关性、分支目标分布、动态调用图以及控制流图（CFG）边等信息。分析结果表明，静态可达性掩盖了动态权重的失真，而缺失的事件质量与PGO迁移损失高度相关，这为从业者提供了一种实用的风险评估判据。作者进一步提出，将95%的动态质量覆盖率与较低的总变差距离相结合，可作为预测PGO迁移风险的一种保守的经验性启发式准则。

---

## 172. Controlled Historical Identity Reasoning for RGB-Infrared Multi-Object Tracking

**arXiv ID:** 2612.47578 | [PDF](https://arxiv.org/pdf/2612.47578v1)

**作者:** Bingyang Wang `[一作]` (Dalian University of Technology), You He `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Computational Efficiency` `Representation Learning` `Video` `Multimodality`

近期的RGB-红外多目标跟踪方法通过跨模态外观建模改善了身份关联，但仅凭历史外观不足以推翻已有充分依据的关联，而且当运动轨迹退役后，其中的有效证据可能变得不可获取，导致历史信息干扰可靠匹配，却无法在中断后重新连接身份。为解决这一问题，作者提出了CHIR-MOT——一个受控的历史身份推理框架，它对历史证据在何处介入、其提出的修改是否被接受以及身份证据可获取多久进行调控。历史外观被组织为支持跨连续运动轨迹的身份延续，将身份证据的持久性与其运动载体的生命周期分离；轨迹条件判别在保留可靠基础匹配的同时消解相互竞争的身份延续；跨分支支持则决定历史提案能否修改基础分配，缺乏支撑的耦合修改会被联合恢复。轨迹退役后，身份信息被存储于多模态、质量感知的外观原型中；当目标重新出现时，通过多原型检索与输出前身份确认，将新初始化的轨迹与其历史身份重新连接。在VT-MOT和UniRTL上使用两种检测源进行评估，CHIR-MOT复用了对应最先进方法的检测结果与ReID权重，并将HOTA进一步提升1.781–3.153个点，IDF1提升2.494–5.837个点。一种结合冲突驱动路由、历史计算复用与向量化执行的高效实现，在几乎不损失跟踪精度的情况下，达到了标准实现2.43倍的跟踪流水线吞吐量。

---

## 173. GLP-Mamba: A Global-Local Mamba Architecture for Accurate Remote Photoplethysmography Estimation

**arXiv ID:** 2612.47653 | [PDF](https://arxiv.org/pdf/2612.47653v1)

**作者:** Xianwei Zhang `[一作]` (Shandong University), Yujun Li `[通讯]` (Shandong University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Computational Efficiency` `Convolutional Neural Network` `Video` `Biomedical Data` `Time Series` `Electrocardiogram`

远程光电容积脉搏波描记法（rPPG）能够从面部视频中实现非接触式生理信号测量，但准确估计十分困难，因为脉搏信号既包含稳定的长期生理节律，又包含易受干扰破坏的细微短期局部变化，这使得在保持鲁棒性的同时联合捕捉多尺度动态特征极具挑战。为此，本文提出了GLP-Mamba，一种基于Mamba的全局-局部框架，它集成了双路径Mamba（TPM）模块与差分运动编码器（DME）：其中TPM模块通过全局Mamba路径建模长期生理节律，并通过局部卷积路径捕捉短期局部变化；DME则自适应地融合多尺度时间差分线索与空间外观特征，以抑制瞬态伪影并保留细微的脉搏相关变化。在多个数据集上的实验表明，GLP-Mamba在数据集内和数据集跨域评估中均取得了具有竞争力的性能，且理论计算成本更低，最大相对提升达到24.8%。

---

## 174. ZK-PAC Auditing: Learning-Theoretic Guarantees for Zero-Knowledge Model Evaluation

**arXiv ID:** 2612.47658 | [PDF](https://arxiv.org/pdf/2612.47658v1)

**作者:** Tyler Cody `[一作]` `[通讯]` (University of Virginia), Tyler Cody (University of Virginia)

**关键词:** `Cryptography and Security` `Safty and Privacy`

本文聚焦于机器学习模型评估中所使用的零知识证明系统在密码学有效性与总体有效性之间的鸿沟：一个私有模型可能是在查看隐藏测试集之后才被选出的，而一个被正确评估的数据集也未必能代表其所声称的部署分布。作者提出了零知识概率近似正确（ZK-PAC）审计的一种考虑数据来源与选择过程的刻画，其核心概念是选择迁移风险（selection-transfer risk），定义为：在所有允许的、依赖于样本的私有见证中，满足所证明的经验谓词却违反其总体对应命题的最坏概率。作者证明，对于任何仅确立经验关系的证明而言，在密码学可靠性、完备性与来源（provenance）误差范围内，该项既是必要的也是充分的；并进一步表明，针对经验得分损失证书所进行的无限制私有选择，恰好可归约为单侧一致收敛，而双侧评估则归约为 Glivenko-Cantelli 性质。本文推导了若干界，包括预承诺界、有限描述界、近似最大信息界以及族级留出集复用界，并在无限制的隐藏选择或未认证抽样条件下证明了不可能性结果。最后，作者给出了一种账本协议，通过强制承诺顺序、随机测试集选择以及累积披露预算，作为该审计框架的一种实用实现机制。

---

## 175. MotionFuse: Multi-Stream Motion Fusion for Motion Generation

**arXiv ID:** 2612.47675 | [PDF](https://arxiv.org/pdf/2612.47675v1)

**作者:** E-Ro Nguyen `[一作]` (Stony Brook University), Viet Dac Lai `[通讯]` (Adobe Research)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Flow-based Model` `Vision Language Model` `Text` `Multimodality` `Sequential` `Benchmark`

本文提出了多流运动融合（multi-stream motion fusion）这一任务，即在自然语言控制下将多段参考运动片段进行组合，使用户能够指定从每个来源中取用哪些身体部位，而由模型生成其余的动作。为了在没有任何融合样本的情况下训练该系统，作者提出了部件原子化自监督（part-atomic self-supervision）方法，该方法按身体部位在虚拟流之间拆分运动片段，留出部分部位不予指定，并训练模型重建原始运动。由此得到的模型 MotionFuse 构建于一个流匹配运动 Transformer 之上，其包含一个将每个身体部位分配到某一参考流的预测头，以及额外的部件级 token，这些 token 同时用于条件输入和去噪过程，以保证每个部位都忠实于其所分配的参考。在 750 个跨视频样本上，MotionFuse 将相对于参考的时间对齐旋转误差降至 10.0 度，而 ViMoGen+Gemini 基线为 25.5 度；视觉语言模型评审在 52%–64% 的样本上更偏好 MotionFuse。在一项人工研究中，标注者在 67.4% 的反馈中更偏好 MotionFuse，而基线仅为 20.0%。在 MBench 基准上，相对于 ViMoGen，MotionFuse 将运动一致性从 0.53 提升至 0.60，并将抖动从 0.0108 降低至 0.0077。

---

## 176. Spatio-Spectral Domain-Adversarial Learning for Cross-Session Semantic EEG Decoding

**arXiv ID:** 2612.47640 | [PDF](https://arxiv.org/pdf/2612.47640v1)

**作者:** Byung-Kwan Ko `[一作]` (Korea University), Jun-Young Kim `[通讯]` (Korea University)

**关键词:** `Sound` `Classification` `Recognition` `Domain Adaptation` `Representation Learning` `Generative Adversarial Network` `Biomedical Data` `Time Series`

为应对跨多日会话从脑电信号中解码语音语义表征这一挑战——严重的信号非平稳性以及会话依赖的域偏移会显著降低解码性能——本工作提出了一个将空谱表征与域对抗学习相统一的框架。原始脑电片段被转换为空谱流形，使编码器优先关注稳健的空间与频带功率动态特征（据认为这类特征编码了不同的语义类别），而非易受会话影响的时序微观状态，同时借助域对抗网络消除会话特有的分布差异。在显性语音与耳语语音两种模态的跨会话语义解码评估中，该框架在未对目标会话进行任何重新校准的情况下，分别取得了71.78%（显性语音）和61.08%（耳语语音）的平衡准确率。作者指出，这些结果表明将空谱脑电表征与域对抗学习相结合有望实现稳健的跨会话语义解码，使该方法成为实用化脑机接口语音系统的一项颇具前景的基础。

---

## 177. NeoNTT: Unifying Spatial and NTT-Based Convolution for Quantized CNNs

**arXiv ID:** 2612.47642 | [PDF](https://arxiv.org/pdf/2612.47642v1)

**作者:** Xi Chen `[一作]` (Xi'an Jiaotong University), Chen Yang `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Convolutional Neural Network` `Image`

本文针对卷积神经网络加速中的低效问题——空间域卷积与基于变换的卷积分别使用独立硬件引擎，在逐层执行时导致其中一个乘法器阵列空闲——提出了一种统一加速器 NeoNTT，在量化卷积神经网络中让两类域共享同一乘法器阵列。该方法采用单模数数论变换（NTT）以避免舍入误差，模数选择由变换规模、旋转因子和乘法器位宽共同指导，并基于点积上界与逆 NTT 余数给出了精确恢复的充分条件；当静态分析无法得出确定结论时，由硬件检查数值范围并以空间域方式重算该层作为回退方案。该可编程加速器将乘积打包映射为操作数拆分以实现模乘法，每个 DSP 切片包含一个乘法器，四切片构成的处理单元每周期可完成八次 INT8 或两次 25 位模乘累加；同时借助蝶形运算剪枝、更窄的位宽以及硬件复用，在不消耗 DSP 资源的情况下保持在线滤波器生成器的稳态吞吐量。在独立综合中，该设计所用查找表比直接实现方案减少 69.27%；在赛灵思 XC7Z100 上以 190 MHz、399 个 DSP 运行时，单一比特流即可支持 15 个 CNN 的 17 种配置。在八种配置下，混合执行相比全空间域执行取得 1.29 倍的几何平均加速，端到端吞吐量在 VGG-16 和 OpenPose 上分别达到 212.61 和 258.55 十亿次直接等效操作每秒（GOPS），超出该阵列空间域理论峰值 194.56 GOPS 的 9.3% 和 32.9%，且开发板回读结果与空间域 INT8 参考实现逐字节一致。

---

## 178. Learning Motion Correspondence for Generative Line-Art Inbetweening

**arXiv ID:** 2612.47616 | [PDF](https://arxiv.org/pdf/2612.47616v1)

**作者:** Yinhan Zhang `[一作]` (Hong Kong University of Science and Technology), Anyi Rao `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Transformer` `Optical Flow` `Image` `Video` `Benchmark`

在关键帧之间生成中间帧可以减少手绘动画的人工工作量，但为了便于后续使用，需要在过渡过程中保持线条的干净清晰。稀疏的线结构使可靠的端点对应变得困难，即使端点正确匹配，运动轨迹仍然无法确定。作者提出了SketchInbetween，一个生成式线稿中间帧补全框架，它利用视频合成目标来训练稀疏点轨迹预测器，有助于在中间帧之间保留精细笔画和轮廓连续性。该框架采用端点约束的轨迹预测器，将点匹配与轨迹形状分离，利用对齐的形状监督和一个共享潜变量生成多种合理的运动结果。为降低稠密时空注意力的计算开销，同时保留帧间对应区域之间的交互，作者引入了运动稀疏注意力机制，该机制利用相同的轨迹在固定的注意力预算内优先处理运动关联的块对。在合成基准数据集上，SketchInbetween的沙米尔距离（Chamfer Distance）相比次优方法降低了61%，并取得了最高的相机一致性；在ML240基准数据集上，它在质量不下降的情况下将注意力计算量减少了50%。

---

## 179. Query Expansion with Knowledge Graphs via Activation Steering in Dense Retrievers

**arXiv ID:** 2612.47634 | [PDF](https://arxiv.org/pdf/2612.47634v1)

**作者:** Seungwon Ha `[一作]` (Pusan National University), Donghee Choi `[通讯]` (Pusan National University)

**关键词:** `Information Retrieval` `Retrieval` `Representation Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Graph` `Benchmark`

本文研究了基于知识图谱（KG）的查询扩展在稠密检索中所面临的查询漂移问题：将检索到的知识图谱事实以文本形式附加到查询中，会稀释原始查询意图，导致收益不稳定甚至性能下降。为此，作者提出了KG-Steer，一种无需训练的方法，它不修改查询输入，而是通过激活引导（activation steering）将知识图谱知识直接注入检索器的内部隐层表示。具体而言，KG-Steer将检索到的知识图谱三元组划分为若干知识单元，利用大语言模型对每个单元对检索的有用性进行打分，为每个单元构造一个引导向量，并将这些向量的分数加权求和结果加到查询的检索器隐层表示上。在四个基准数据集上使用四种稠密检索器进行评估，KG-Steer在16种设置中的12种取得了最佳检索得分，并在12种设置中取得了最佳鲁棒性指标（通过比较性能提升与性能下降的查询数量来衡量）。作者进一步表明，在多数设置下，将相同知识以文本形式附加的效果更差，这说明知识注入的机制（内部激活引导与输入层面的文本附加）是一个关键因素，而不仅仅是所添加知识的内容本身。

---

## 180. Goodhart's Law in Performance Benchmarks: Measuring and Mitigating Software Overoptimization

**arXiv ID:** 2612.47603 | [PDF](https://arxiv.org/pdf/2612.47603v1)

**作者:** Jun Yang `[一作]` (University of Chicago), Kexin Pei `[通讯]` (University of Chicago)

**关键词:** `Performance` `Optimization` `AI Code Assistant` `Robotic Intelligence` `Computational Efficiency` `Benchmark` `Large Language Model` `Agentic AI` `Text`

编码智能体正日益被用于优化真实世界的软件性能，但现有基准测试由于构建成本高昂，每个任务通常仅提供一个或少数几个可见工作负载，这意味着这些工作负载同时充当了优化反馈和最终评估的角色。智能体可能利用所观测输入的特性来产生巨大的表观加速，却并未真正解决底层性能瓶颈，从而生成无法泛化的补丁。为了系统性地衡量这种工作负载过度优化现象，作者提出了WorkloadPro——一个通过引入多样化留出工作负载来扩展现有基准测试的评估框架；基于这些留出工作负载的测量揭示出，编码智能体往往会对基准测试产生过拟合，从而给出虚高的性能提升数字。为缓解这一问题，作者提出了APO（智能体性能优化），这是一个由性能剖析引导的智能体优化框架，它能在测试时生成防护性工作负载（guardrail workloads），并针对这些负载探索多样化的优化目标。基于WorkloadPro的大量评估表明，APO优于当前最先进的开源和专有智能体，并产生更少的过度优化补丁。作者还将APO应用于六个开源机器人系统，发现了13个性能问题，其中开发者确认了九个并合并了五个补丁。这些发现共同表明，工作负载的多样性对于可靠地评估编码智能体，以及引导它们实现可泛化的性能优化，都具有重要意义。

---

## 181. Bypass, Dampen, or Amplify: The Turn-Start Reset for Mechanistic Control of Interrupted Generation

**arXiv ID:** 2612.47611 | [PDF](https://arxiv.org/pdf/2612.47611v1)

**作者:** Miguel Zabaleta `[一作]` (Icahn School of Medicine at Mount Sinai), Baihan Lin `[通讯]` (Icahn School of Medicine at Mount Sinai)

**关键词:** `Artificial Intelligence` `Generation` `Explainability and Interpretability` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文研究了聊天API与智能体框架中的生成中断问题：关闭一个已暂停的助手回合会破坏工作草稿的语法结构与连续性，而保持其开启又会使模型在错误纠正或任务切换时陷入残缺草稿而无法脱身。作者将这两种失败模式归结为同一个局部化的内部状态偏移，并将其识别为"回合起始重置"（Turn-Start Reset）；他们通过比较"开启续写"与"包含零词的空用户回合"这两种情形，在三个预训练基座模型及其指令微调版本上进行刻画，发现聊天后训练会在中间层放大这一偏移，并改变后续内容词元的预测。他们进一步表明，在解码阶段屏蔽对先前草稿的直接注意力无法解除任务切换的阻塞，而对五个中间层或一小组注意力头进行引导则可恢复控制能力。基于这一机制，他们定义了三种运行模式：旁路（Bypass，即在无新用户编辑时保持开启），该模式在Hermes Agent v0.14.0上使全部11个开源模型的代码通过率平均提升31.5个百分点，并支持干净的内联自检；阻尼（Dampen，即在用户新增内容时减去重置向量）；以及放大（Amplify，即在内容精修、错误纠正和任务切换时加上重置向量），该模式在四个模型家族和四种用户编辑任务上相比关闭回合提升3.74个百分点（95%置信区间[+2.76, +4.72]），相比显式提示提升3.87个百分点，并在五个模型家族、六项任务（包括续写与自检）上提升12.6个百分点（从58.8%提升至71.4%）。

---

## 182. VocAxis: A Vocoder Axis for Speech Deepfake Detection Using Whitened Representations from Frozen Self-Supervised Encoders

**arXiv ID:** 2612.47688 | [PDF](https://arxiv.org/pdf/2612.47688v1)

**作者:** Ruikang Zhan `[一作]` (Wuhan Institute of Technology), Yuntao Wu `[通讯]` (Wuhan Institute of Technology)

**关键词:** `Sound` `Classification` `Anomaly Detection` `Representation Learning` `Transformer` `Audio`

在有限范围的伪造攻击上训练的语音深度伪造检测器，往往难以泛化到未见语料，因为说话人、内容和信道变化主导了原始自监督学习表征。为解决这一问题，本文提出了VocAxis——一个基于冻结自监督学习编码器构建的轻量级检测框架，它在白化表征空间中分离神经声码线索。该方法首先利用来自四个语料库的真实语音参考话语对各层表征进行白化，以均衡正常语音的变化，然后在每一层估计一个声码器轴，即白化参考话语与其经两种神经声码器重合成副本之间成对差异的主导方向，此过程无需现有伪造数据集或目标域标签。基于这些固定轴，通过对各层标准化轴向投影取平均，得到一个零可训练参数的免训练轴向得分；VocAxis进一步被构建为一个适用于XLS-R 300M、仅含24,601个可训练参数的线性分类器，它将加权轴向投影与正交残差子空间中的单一学习方向相结合。在七个域外测试集上的实验表明，仅免训练得分即取得10.50%的平均等错误率，优于七个已公开的ASVspoof 2019 LA系统中最优的13.36%；而VocAxis将平均等错误率进一步降至7.95%，相比之下在同一数据上微调的三种检测器为13.99%–15.31%，同时在留一语料库评估中仍保持8.96%。信道分析还进一步证实，窄带传输和有损压缩会使真实语音沿声码器轴发生偏移，而RawBoost可在不更新编码器的情况下缓解由此产生的虚警。

---

## 183. Arm2Body: Cross-Morphology Whole-Body Motion Retargeting from Robot Arm Demonstrations

**arXiv ID:** 2612.47680 | [PDF](https://arxiv.org/pdf/2612.47680v1)

**作者:** Zijian Yang `[一作]` (Beijing University of Posts and Telecommunications), Jianqin Yin `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Time Series` `Sequential`

机械臂示教仅规定了工具轨迹，而使移动底座、躯干和腿部的运动处于未确定状态；Arm2Body 通过预测相对于工具的肩部与躯干运动，并利用带状时序逆运动学拟合由此得到的全身参考动作来解决这一问题。为将工作站布局的影响与运动生成器本身的影响区分开来，作者在原始布局以及针对每种机器人调整的、保持比例的共享布局下对各方法进行了比较。在来自 12 个已知任务的 60 个留出示教上，对四种机器人模型取平均后，Arm2Body 在调整后布局下取得 2.83 毫米的平均腕部误差，其位置与朝向误差在 97.42% 的操作帧上同时保持在 20 毫米和 5 度以内，相比之下 PyRoki 轨迹优化器为 86.67%，Mink 微分求解器为 65.56%。在布局调整后，相对 PyRoki 的优势从 26.14 个百分点缩小到 10.75 个百分点，表明部分差距源于布局而非运动生成器本身。在两种双足机器人上，Arm2Body 的 CPU 运行时间更短，满足无载荷支撑检查的帧数更多，而 PyRoki 生成的关节轨迹更平滑；作者还指出，精确的腕部轨迹常与遗漏的手指接触和碰撞并存，因此抓取与物理执行仍是开放问题。

---

## 184. ChoiceBreak: Jailbreaking Decision Models into Writing Harmful Content

**arXiv ID:** 2612.47668 | [PDF](https://arxiv.org/pdf/2612.47668v1)

**作者:** Woohyuk Choi `[一作]` (Seoul National University), Byoungyoung Lee `[通讯]` (Seoul National University)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

尽管针对对话式大语言模型的越狱攻击已被广泛研究，但一类新兴模型——决策模型（即在给定选项中进行选择而非生成自由文本的大语言模型）——的安全性在很大程度上仍未被探索。本文提出了 ChoiceBreak，这是首个旨在迫使决策模型生成有害自由文本的越狱攻击方法。其核心策略是让模型每次只写一个词，通过反复选择下一个词来逐步构造文本；然而，仅靠这一基本方法效果较差，且容易触发模型的拒答机制。为此，ChoiceBreak 采用多阶段流水线：首先让决策模型规划答案，然后从较小的候选词集合中逐词写出内容，并对每个句子的质量进行审查；在每个阶段，攻击者都通过其对呈现给模型的问题和选项的控制权施加越狱手段。作者在来自五家供应商的五种决策模型上评估了 ChoiceBreak，在 HarmBench 上取得 64.0% 至 93.5% 的攻击成功率，成功越狱了所有受测模型。值得注意的是，同一基础模型在决策模型形态下比在对话模型形态下更容易被越狱：ChoiceBreak 在使用 GPT-6 Luna Decisions 处理有害问题时达到 64.0% 的成功率，而现有越狱方法在 GPT-6 Luna Chat 上最高仅有 12.0% 的成功率，这表明决策模型赋予攻击者的结构化控制能力使越狱变得更为容易。

---

## 185. CanonSpan: Diagnosing Silent Span Failures under Unicode Equivalence

**arXiv ID:** 2612.47637 | [PDF](https://arxiv.org/pdf/2612.47637v1)

**作者:** Haochen Shi `[一作]` (The Hong Kong Polytechnic University), Xuan Luo `[通讯]` (The Hong Kong Polytechnic University)

**关键词:** `Computation and Language` `Data-Centric Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

准确的片段对应关系对命名实体识别和抽取式问答等任务至关重要，然而规范等价（canonically equivalent）的 Unicode 编码在字符坐标上可能存在差异，从而导致隐性的监督信号丢失或预测片段被截断。作者提出了 CanonSpan——一种诊断协议，它将原始文本与 NFC 规范化文本配对，并对标注进行精确重映射，同时保持分词器、配置和下游使用方（consumer）不变。配对测试揭示出，即便 token 偏移量完全相同，仍存在依赖于使用方的失败，这一现象在 run_qa、spacy-transformers 和 GLiNER 中均有观察到。通过规范化器干预实验，作者将规范化确定为根本原因：替换 Qwen2.5-0.5B 的规范化器可消除全部 1,646 处对齐支持翻转（alignment support flips），而将 NFC 移植到三个未受影响的 tokenizer 中，在词表和合并规则保持固定的情况下即可复现这些翻转。"保留并闭合"（Keep-and-Close）干预方法在保持标签不变的同时恢复了最终的书写字符（grapheme）边界，在四个受影响的约鲁巴语命名实体识别配置中相比端点标注获得了 17–23 个 F1 的提升；此外，只要大语言模型输出与源文本在 Unicode 形式上存在差异，规范接地（canonical grounding）相比精确字符串查找可带来 15–25 个 F1 的提升，这一结论在来自五个系列的九个模型上均得到验证。

---

## 186. Attribution-Constrained SMOTE: A Controlled Evaluation of Explanation-Guided Oversampling for Imbalanced Classification

**arXiv ID:** 2612.47659 | [PDF](https://arxiv.org/pdf/2612.47659v1)

**作者:** Uday Raj `[一作]` (Indian Institute of Information Technology Design and Manufacturing), Monika Sharma `[通讯]` (Indian Institute of Information Technology Design and Manufacturing)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Data-Centric Learning` `Tabular` `Benchmark`

本文研究了特征归因能否通过引导合成样本的生成位置来改进基于SMOTE的过采样方法在类别不平衡分类中的表现。所提出的方法称为归因约束SMOTE（AC-SMOTE），它从随机森林代理模型中提取SHAP值，用其对近邻搜索的度量进行加权，并在归因值较高的特征方向上缩短插值步长。该方法在十个不平衡比为2.8至578的数据集上与七种基线方法、在三种分类器上进行了对比评估，采用重复交叉验证，并使用Friedman检验和Wilcoxon检验以及Holm和Benjamini-Hochberg校正。结果显示，虽然AC-SMOTE相较于不做重采样提升了G-mean和平衡准确率，但其他所有过采样方法也取得了类似的提升；与标准SMOTE相比，各分类器的G-mean中位数差异均低于0.002，除在XGBoost上以AUC-PR指标优于ADASYN这一项外，没有任何在原始特征层面的优势能通过Holm校正，且等价性检验将三种分类器在15至16个数据集上的G-mean差异界定在±0.02以内。关键的是，基于SHAP的加权并不优于随机权重或置换权重，仅改变了10%–14%的被选近邻，也未能减少向多数类方向的移动，而且这些零结果在增加基线方法、参数调优、阈值移动和平衡集成等条件下依然成立。总体而言，这一受控评估未提供任何证据表明归因引导的约束相比标准SMOTE在类别不平衡分类中能带来额外收益。

---

## 187. Strategic Deception in Human--AI Multiagent Systems

**arXiv ID:** 2612.47633 | [PDF](https://arxiv.org/pdf/2612.47633v1)

**作者:** Maria Milkowski `[一作]` (ND-IBM Technology Ethics Lab), Tim Weninger `[通讯]` (ND-IBM Technology Ethics Lab)

**关键词:** `Multiagent Systems` `Safty and Privacy` `Large Language Model` `Agentic AI` `Text`

本文以《Among Us》这一融合了合作与竞争的社会推理游戏作为实验环境，考察大型语言模型在策略性社会互动——尤其是沟通、欺骗与影响——中的表现是否与人类相同。作者在多种人类—AI混合分组配置下，考察了沟通策略与游戏结果如何随玩家类型和角色而变化。在控制分组构成之后，研究发现人类冒充者与AI冒充者的获胜概率之间未检测到显著差异，但不同AI模型之间的表现存在较大差异。研究还发现，人类与AI在沟通和欺骗方式上有所不同，且人类从讨论阶段中获益多于AI玩家。综合来看，这些结果刻画了在人类—AI混合群体中，策略性欺骗与沟通在人类智能体与AI智能体之间的差异。

---

## 188. Elastic Unified-Memory Co-Packing: Bidirectional KV-Sandbox Slab Swapping and Lifecycle-Aware Admission for Local AI Agent Fleets

**arXiv ID:** 2612.47674 | [PDF](https://arxiv.org/pdf/2612.47674v1)

**作者:** Avinash Patnala `[一作]` (Independent Researcher), Reetu Singh `[通讯]` (Independent Researcher)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Text` `Multimodality`

单节点统一内存工作站（如 NVIDIA DGX Spark，121 GiB）消除了 CPU 与 GPU 之间的 PCIe 边界，使得开放权重的大语言模型可以与大量有状态的 AI 智能体沙箱共存，但现有的标准推理引擎仍然维持着与沙箱内存相互隔离的静态主机 KV 缓存池。在作者此前的工作（CoPack-Agents v0.0.1）中，这一固定边界导致当智能体数量 N=96 时 KV 命中率从 70.1% 降至 28.7%，而沙箱 RAM 却处于闲置状态。CoPack v0.0.2 是一个面向单节点 Linux 统一内存主机（TP=1）的弹性内存与准入控制层，无需内核补丁或 vLLM 分支修改，它融合了四种机制：基于操作系统 mmap/munmap 的弹性 KV  slab，采用"先缩后扩"的守恒策略，在 KV 缓存与零交换沙箱 cgroup 之间双向迁移物理 DRAM；对已退出智能体的 KV 块进行主动回收，配合无锁 slab 压缩以及采用页缓存旁路的"逐出即写"独占式磁盘溢写；分层定制的逐出策略（Tier-1 使用 low_queue，Tier-2 使用 auto_belady）；以及一个兼容 OpenAI 接口的代理（copackd），默认采用无节流的原生优先级直通模式，并可选启用公平排队和与引擎无关的自动节流。在真实的 NVIDIA DGX Spark（GB10，零交换，vLLM 0.35.0）上，针对 7B FP8、32B FP8 以及多模态 VLM 集群的评估显示，CoPack 在全部 16 条弹性追踪中实现了 0 次守恒违规和 0 次 OOM，内存可在 4.2 秒内在 3.0 至 17.0 GiB 之间"呼吸"波动，并将逻辑 KV 磁盘读取减少了 83.3%–90.8%。在一项被描述为"零混杂因素"的六组 60 秒真实 SLO 扫描测试中，无节流的弹性 RAM 结合原生 vLLM 优先级使零错误密度翻倍（从 32 提升至 64），将 HIGH 级 p95 延迟降低了 11.2 倍（从 24.2 秒降至 2.16 秒），并且是唯一能在过载（lambda=1.0/s）条件下同时满足 15 秒 User 级和 5 秒 HIGH 级 SLO 的方案，同时将物理 NVMe 写入量减少了 85.1%–94.7%。

---

## 189. When Does Reading Count as Review? AI Explanations, Revision Rights and the Fate of Objections

**arXiv ID:** 2612.47770 | [PDF](https://arxiv.org/pdf/2612.47770v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society` `Explainability and Interpretability` `Text`

本文研究了在评审人提出异议的情况下，组织为何仍可能发布存在错误的报告，重点关注人工智能辅助报告情境中错误识别、异议解决与成本承担的动力学机制。作者提出了一个分析框架，用以区分修改待批草稿的权力与签署该草稿的权力，并设计了一项析因实验，在固定异议与权限的条件下，改变人工智能解释的呈现方式以及预选草稿的状态。作者预测：当核查为可选项、由审批者承担返工成本而由他人承担错误成本时，若原始草稿处于待审状态，采用编号步骤形式的人工智能解释相较于相匹配的散文式解释将增加错误发布率；但当待审的是修正稿时，该效应应消失或反转。这些预测源自一个关于默认接受的简约模型，其中验证行为始终不变；作者还进一步明确了若干附加条件——包括不存在预选草稿的情形、将个人验证报告与源记录相联系的情形，以及一项检验编辑权限的独立评审人—审批者研究——以在相互竞争的几种解释之间加以区分。本文仅报告了理论预测与示例性计算，所提出的实验尚未实施。

---

## 190. Scale3DVG: Progressive Cross-Scale Visual-Language Alignment for Zero-Shot 3D Visual Grounding

**arXiv ID:** 2612.47580 | [PDF](https://arxiv.org/pdf/2612.47580v1)

**作者:** Xuyang Xiang `[一作]` (Xi'an Jiaotong University), Gang Hua `[通讯]` (Inspiren)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Retrieval` `Representation Learning` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Point Cloud` `Benchmark`

零样本三维视觉定位（3DVG）要求通过解读可能包含类别、外观、空间关系和场景上下文线索的自然语言描述，在三维场景中定位目标物体。现有方法通常仅从单一视觉尺度（场景、视图或实例）观察语言线索，导致某些线索的视觉证据不足。为解决这一问题，本文提出了Scale3DVG，这是一个渐进式的跨尺度框架，利用多尺度的视觉证据来验证语言线索。该方法将不同的语言线索子集分配给不同的视觉尺度：场景级检索利用类别、外观和空间关系线索来查找相关视图；视图级验证利用完整视图及其全景投影来评估所有语言线索；实例级选择则利用类别、外观和空间关系线索从输入图像中生成本地掩码。随后通过多视图几何将验证后的目标锚定到三维场景中。在公平的仅训练集（OLT）设置下，Scale3DVG在ScanRefer基准上以Acc@0.25和Acc@0.50分别超越现有最优模型7.9%和9.3%，在Nr3D基准上超越16.6%。

---

## 191. Recovering Pruned MoEs by Adapting Expert Outputs

**arXiv ID:** 2612.47585 | [PDF](https://arxiv.org/pdf/2612.47585v1)

**作者:** Fufang Wen `[一作]`, Haotong Qin `[通讯]`

**关键词:** `Machine Learning` `Compression` `Knowledge Distillation` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

从混合专家（mixture-of-experts）语言模型中剪枝专家可减少内存占用，但可能使算术准确率急剧下降，本工作研究了应如何将固定的恢复预算分配以重建该准确率。所采用的方法利用下一词元知识蒸馏来学习作用于保留专家输出的通道缩放因子或秩一修正项，随后在推理前将其合并进专家权重；为每个保留专家训练一个向量，其参数量与路由器的参数量相当。在分别调优学习率后，两种专家输出更新策略在三个高度剪枝模型的 GSM8K 和 SVAMP 上的每一组配对实验中均优于仅蒸馏路由器（Router KD），其中对 OLMoE 而言，秩一蒸馏（Rank-one KD）在留出的 GSM8K 题目上比 Router KD 高出 20.9 个百分点。作者建议在 Qwen3 上采用通道蒸馏（Channel KD），因其更为简洁，而在 OLMoE 上采用参数量匹配的低位适应方法（Matched LoRA）以获得更高准确率，并指出向算术之外的任务迁移的效果取决于模型、任务和学习率。

---

## 192. Stratified Pixel Supervision for Adapting Pretrained Semantic Segmentation Models

**arXiv ID:** 2612.47751 | [PDF](https://arxiv.org/pdf/2612.47751v1)

**作者:** Yi Liu `[一作]` (Zhengzhou Advanced Research Institute of Harbin Institute of Technology), Jie Liu `[通讯]` (Zhengzhou Advanced Research Institute of Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Data-Centric Learning` `Transformer` `Image` `Video`

预训练语义分割模型可能对同一类别的像素赋予多种不同的错误标签，而当仅有少量像素参与损失计算时，仅按真实类别分层会使稀有错误未被采样。为解决这一问题，作者提出了预训练决策引导的分层监督方法（PreDSS），该方法将样本分配给真实类别与初始预测类别构成的类别对，每一层的总权重与其面积成正比；在每一层内部，局部组按初始分类间隔排序，采样位置在各次访问间轮换，损失的计算方式是将每个采样像素上的分数变化量与同一层内邻近像素的平均初始分数相加。该方法被用于适配仅含编码器的掩码Transformer（EoMT），每次运行仅使用16帧完全标注的CamVid图像，每张图像包含256个损失项。经过192次更新后，验证视频上的平均交并比达到78.52%，留出视频上达到69.81%，分别比类别分层方法高出0.27和0.34个百分点。此外，在固定采样位置和权重的情况下，改变损失中使用的分数可在每个视频上额外带来约0.12个百分点的mIoU提升。

---

## 193. Why does $π_0$ forget to speak? Model stitching locates different captioning failures in $π_0$ and $π_{0.5}$

**arXiv ID:** 2612.47722 | [PDF](https://arxiv.org/pdf/2612.47722v1)

**作者:** Raahim Arbaz `[一作]` (Gray Scrubs AI), Irtaza Khalid `[通讯]` (Gray Scrubs AI)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality`

将视觉-语言模型（VLM）微调为用于机器人控制的视觉-语言-动作模型（VLA）往往会削弱模型生成语言输出的能力。作者通过比较 PaliGemma 的三个衍生模型来探究这一描述能力在网络中的哪个环节丧失：π₀ 与 π₀-FAST 无法生成 COCO 图像描述，而 π₀.₅ 在受到直接提问时仍能进行描述。他们的方法采用功能性差异分析（functional diffing）：将各衍生模型的输出层替换到 PaliGemma 上，把衍生模型的中间隐藏状态经线性映射送入 PaliGemma 的上层网络，并对这些状态进行图像内容探测，关键测试均在 COCO 数据集上预先注册。研究结果表明，能力损失的位置因模型而异。对于 π₀，其输出层仍能从 PaliGemma 的隐藏状态生成描述，但其图像 token 中可线性解码的物体内容更少，说明损失位于读出层上游。对于 π₀.₅，PaliGemma 仅需一次重缩放即可从该模型的中间网络状态生成描述，但 π₀.₅ 自身的输出头已不再读取 PaliGemma 的状态，因此损失位于输出头和提示词处。作者还指出，稀疏交叉编码器的特征计数无法区分这种差异，且其损失归因策略与训练选择无关。

---

## 194. From $\mathcal{A}$ to $(\mathcal{A} \mid \boldsymbol{s})$: State-Conditioned Optimization Algorithm Design with Large Language Models

**arXiv ID:** 2612.47763 | [PDF](https://arxiv.org/pdf/2612.47763v1)

**作者:** Hao Guo `[一作]` (South China University of Technology), Qingfu Zhang `[通讯]` (City University of Hong Kong)

**关键词:** `Artificial Intelligence` `Optimization` `Meta Learning` `Hyperparameter Search` `Transformer` `Large Language Model` `Benchmark`

本文针对现有基于大语言模型的自动算法设计方法通常仅搜索单一无条件算法、而无法生成能够适应优化状态演化的状态条件化算法策略这一局限展开研究。作者提出 Meta²，一种双层优化框架，联合学习一个紧凑的搜索算子库与一个状态条件化的算法设计策略，将大语言模型的角色从设计单一固定求解器提升为演化整个算法设计空间——在该空间中，策略可根据优化进程选择算子、分配预算并调节参数。一个共享的黑板机制在算子切换过程中保持搜索的连续性，使单一训练所得策略能够为各个问题实例定制算法并实现动态适应。Meta² 在全部测试集（含两个零样本迁移基准）的 19 种方法中取得最高平均分，且测试阶段平均每项任务仅需 0.31 秒，表明状态条件化能够克服静态大语言模型生成算法所固有的泛化局限。

---

## 195. P$^{4}$Bench: Proof-Carrying, Publicly Verifiable, and Privacy-Preserving LLM Evaluation via Zero-Knowledge Proofs

**arXiv ID:** 2612.47714 | [PDF](https://arxiv.org/pdf/2612.47714v1)

**作者:** Enhan Zhao `[一作]` (Peking University), Di He `[通讯]` (Peking University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Benchmark` `Large Language Model` `Text`

公开数学基准在发布可复用解答时面临数据污染风险，而私有基准则要求将答案与评分同时托付给一个中心化的评判者，由此在公开可审计性与答案保护之间形成张力。为解决这一困境，作者提出了 P4Bench——一个携带证明、可公开验证且保护隐私的框架，它将"检验构造"与"发布构造"分离开来：每项任务仅发布题面、一个算术验证器电路以及一条评分规则，而求解者发布带签名的 Groth16 证明（可选择性地同时证明分数下界）以供公众审计，测试框架则强制执行解码策略。在 86 个 Circom 验证器电路（51 个可解、35 个开放前沿）和七个模型上的实验中，128k 上下文下的可解准确率为 2.0% 至 84.3%，35 个开放前沿问题全部未被解决；值得注意的是，对固定输出进行最高 256k 的事后重评分会颠倒前两名模型的排名（46/51 对 43/51，在 Neon 更宽的原生上下文窗口下）。验证开销极低：每份带签名的提交为 1,086 字节（纯证明为 723 字节），验证耗时 0.25 秒，全部 141 份模型证明的审计仅用 10.1 秒。作者发布了这些带签名的证明以及 86 个无 witness 的编码器，以支持独立复现。

---

## 196. Quantisation Preserves Accuracy, Not Resistance to Pressure: A Four-Check Audit of Quantised Language Models

**arXiv ID:** 2612.47715 | [PDF](https://arxiv.org/pdf/2612.47715v1)

**作者:** Janhavi Khindkar `[一作]`, Maria Lomaeva `[通讯]` (Universitat Potsdam)

**关键词:** `Computation and Language` `Compression` `Computational Efficiency` `Adversarial Attack` `Transformer` `Large Language Model` `Text` `Benchmark`

由于硬件、能耗和延迟成本方面的考虑，工业界在生产环境中往往更倾向于使用量化模型而非全精度模型，并假定模型的原始性能得以保持——而传统上性能是通过准确率来衡量的。本研究通过一项包含四项检查的审计工作对这一假设提出了质疑，考察量化模型在压力下的表现，这对于安全关键领域的部署而言尤为重要。研究覆盖七个开源权重模型（Llama 和 Qwen，参数规模从 1B 到 32B）的 61 个量化文件，发现其中许多文件比其全精度版本更容易或更频繁地屈从于用户的错误建议。准确率掩盖了这种行为上的转变，因为答案在两个方向上发生翻转并相互抵消：对于 4 比特文件，准确率在中位数上仅变化 0.6 个百分点，而压力下的错误答案比例却变化了 4.0。这一变化并非由置信度下降所致，而是专门针对用户的建议，并且在用户连续多轮坚持施压时依然存在。该效应在 32B 模型中较小，不过与 3B–8B 模型不同，32B 模型本身在道德问题上（以 MoralChoice 衡量）也常常让步。对于所测试的大多数 GGUF 文件而言，这种变化不超过同等幅度的随机权重误差所带来的影响，这表明压缩文件内部并没有发生结构性破坏——它们仍然编码了该建议是错误的这一信息，只是少数层的权重调节了对它的反应，而完好的注意力头则将其传递下去。作者认为，无论是准确率测试还是权重误差数值都无法捕捉这些变化，因此他们主张在部署之前进行行为审计。此外，他们还表明来源（出处）很重要：官方发布的量化版本并不总是最佳选择。

---

## 197. The Data Foundations of Multimodal Intelligence: Part 2 Constructing Speech, Audio-Visual, and Embodied Data for Pretraining and Mid-training

**arXiv ID:** 2612.47699 | [PDF](https://arxiv.org/pdf/2612.47699v1)

**作者:** Di Yin `[一作]` (Tencent), Zhijun Chen `[通讯]` (Independent Researcher)

**关键词:** `Computer Vision and Pattern Recognition` `Data-Centric Learning` `Robotic Intelligence` `Audio` `Multimodality` `Review/Survey Paper`

本综述探讨语音、视听及具身数据在样本层面无为何种预训练与中期训练保留信息，考察各类数据所保留的内容、模型被要求预测的目标，以及预测结果如何得到验证。作者编制了十五张概览表，共收录287条资源条目，并按资源所属的每一类别各计一次。文中着重指出若干关键区别：转写文本可能记录了语音内容却未标明说话人身份，字幕可能识别出某种声音却无法定位其声源，而模拟器可依据已保存的状态校验空间答案，却并不能证明物理机器人能够执行相应动作。该比较还追踪了录音与标注在各数据集之间的传递情况，指出新增标签并不能消除与测试录音之间的重叠，而使用通用工具也不意味着共享同一音频。作者认为，这些区别有助于指导评测划分的选取、数据再分发条款的解读，以及跨录音与轨迹的训练暴露量比较。

---

## 198. Causal Discovery from Batched Marginal Tables: Information loss, sharp thresholds and finite-sample recovery

**arXiv ID:** 2612.47709 | [PDF](https://arxiv.org/pdf/2612.47709v1)

**作者:** Wenrui Liu `[一作]` (Chinese University of Hong Kong), Fei Chen `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Information Theory` `Data-Centric Learning` `Explainability and Interpretability` `Tabular` `Graph`

本文研究了如下因果发现问题：每一批独立观测数据以若干边际表的形式发布，这些表共享相同的行，但跨表时行标识符丢失。作者证明了两种此类发布数据的巴塔查里亚距离（Bhattacharyya distance）与加权平方边际差异之和之间的一致双边比较，其中在大小为 m 的一批数据中，若某个边际需要 r 个表才能覆盖其变量，则该边际获得权重 m^(2-r)；这一比较在固定有限字母表上行质量有下界的任意重叠情形下均成立。该比较结果给出了逐单元（cellwise）的极小极大速率，并针对最大入度为 k 的忠实、因果充分的有向无环图给出了一个精确的恢复阈值：存在一个单一估计量，它在每个固定分布下都能恢复马尔可夫等价类，当且仅当对每一组 k+1 个变量而言累积权重都发散。作者以图得分间隙（graph score gap）的形式给出了有限样本保证，并提出了一个流式估计量和一个带惩罚的搜索过程。实验表明，在某些设定下，对冗余覆盖取平均能显著改善双表重构效果，但当仅有单变量表时，即便已剔除所有负概率，精确恢复仍可能很少实现。

---

## 199. SQLAct: SQL as the Action Space for Web Agents

**arXiv ID:** 2612.47759 | [PDF](https://arxiv.org/pdf/2612.47759v1)

**作者:** Renjie Liu `[一作]` (Massachusetts Institute of Technology), Samuel Madden `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Tabular` `Benchmark`

基于大语言模型的网页智能体目前依赖各种动作空间——UI 动作、代码、站点专用工具或编译程序——但这些动作空间都无法同时具备高表达性（覆盖网站支持的几乎所有任务）和高简洁性（将任务意图映射为简短的动作序列），从而导致轨迹冗长、在未见过的任务上失败、成功率低、延迟高、成本高。作者观察到许多网站背后由数据库支撑，这使得它们的任务可以自然地表示为 SQL 语句，因此提出了 SQLAct——一种以 SQL 作为唯一动作空间的范式。SQLAct 通过表规范（table spec）将每个网站建模为虚拟网页表，该规范将 SQL 操作绑定到网站动作；此规范由构建器智能体针对每个网站自动生成一次。在运行时，智能体在循环中发出 SQL 语句，由网页 SQL 引擎针对实时网站执行，并采用谓词下推、排序下推和增量重放等优化手段。在 WebArena 和 WebChoreArena 全部 1,344 个任务上使用五种大语言模型进行评估，SQLAct 在成功率、成本和延迟方面确立了新的帕累托前沿，在所有测试模型上均在两个基准中取得最高成功率。总体而言，它在成功率上比最强基线高出最多 5.2 个百分点，同时运行速度快 2.5 至 3 倍，成本仅为后者的五分之一。

---

## 200. Placement, Not Variance: Redefining the Axis of Security for Multi-Agent AI Systems

**arXiv ID:** 2612.47747 | [PDF](https://arxiv.org/pdf/2612.47747v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Adversarial Attack` `Optimization` `Agentic AI` `Graph` `Text`

多智能体人工智能系统通常通过监测聚合统计量（如被攻陷智能体的数量或智能体间抵抗水平的分布离散程度）来抵御提示注入、虚假信息或工具输出被篡改等对抗性内容，但本文认为，这类基于方差的方法针对的是错误的安全维度。作者将多智能体系统建模为一个加权接触图，其中每个智能体对虚假信息的抵抗能力构成一个易感性加权的传播矩阵，从而将传播风险刻画为该图上的一个流行病阈值。基于一阶谱扰动理论，他们证明：决定阈值偏移方向与幅度的，是高易感智能体相对于图的Perron特征向量的位置，而非抵抗分布的方差；通过穷举枚举所有可能的抵抗水平配置，他们验证了这一点——在平均抵抗水平固定的条件下，改变配置对流行病阈值的影响最多可达改变方差所产生影响的四倍。这些发现在一个真实部署的多智能体系统上得到验证：链式传播诊断确认，注入到某一智能体的虚假事实能够可测量地跨越智能体边界扩散，而在实际系统上的聚合测量结果与模型的核心预测相吻合。在理论所识别的"活跃区间"（live cell）内，仅靠方差几乎是级联规模的无效预测因子（R² = 0.01），而考虑配置位置的谱暴露度则能很好地预测级联规模（伪R² = 0.93）。最后，作者将这些结果与防护和监测策略相联系，表明重要性加权、考虑配置位置的防护节点选择并不只是度中心性的变相形式，并且在固定评估预算下，考虑配置位置的监测在所测试的每一档预算上都能降低级联漏检率。

---

## 201. PATCH: Patch Attacks, Transfer, Controls, and Hardening

**arXiv ID:** 2612.47746 | [PDF](https://arxiv.org/pdf/2612.47746v1)

**作者:** Nathanael Ren `[一作]` (Duke University), Mathew Chu `[通讯]` (Duke University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Adversarial Attack` `Compression` `Convolutional Neural Network` `Image`

本研究基于先前关于打印补丁的工作，通过在 CIFAR-10 和 Imagenette 上的数字实验，对对抗补丁攻击在不同架构与防御下的表现进行了复现与扩展。在 CIFAR-10 上，非定向补丁在 16×16 像素的补丁尺寸下可实现 90% 的攻击成功率，而定向补丁的成功率从 5×5 像素时的约 9% 提升至 16×16 像素时的约 100%。在 Imagenette 上，定向迁移的成功率在白盒条件下达到 100%，但迁移后骤降至约 0%；集成训练更偏向 VGG，且在留出的 MobileNetV2 上带来的收益并不稳定。在防御评估方面，与针对固定一组 CIFAR-10 补丁的普通重训练相比，随机补丁增强将非定向攻击成功率从 30% 降至 5%。模型压缩实验表明，4-bit 量化的性能与全精度几乎相同，而 2-bit 量化在干净准确率下降 8.9 个百分点的代价下，将定向攻击成功率从 35% 降至 14%；95% 的剪枝配合微调产生类似的权衡。在几何鲁棒性方面，将补丁旋转 45 度会使定向攻击成功率从 69% 降至 6%，而在六组匹配实验中，EoT 重训练使该角度下的攻击成功率从 7.8% 提升至 11.8%。

---

## 202. IRL4IDM: Inverse Reinforcement Learning for Inverse Dynamics Model in Video Generative Robot Planner

**arXiv ID:** 2612.47745 | [PDF](https://arxiv.org/pdf/2612.47745v1)

**作者:** Lei Huang `[一作]` (Columbia University), Zhengbo Zou `[通讯]` (Columbia University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Representation Learning` `Reinforcement Learning` `World Model` `Video` `Benchmark`

视频生成模型正逐渐成为可扩展的机器人规划器，能够在互联网规模的视频数据上进行预训练以捕获广泛的物理先验知识，但如何将生成的视频落地为可执行的机器人动作（即通过逆动力学模型实现）仍是一个挑战。现有方法依赖于带动作标签的示范进行监督学习、以光流和深度等中间表征作为桥梁，或通过随机探索结合事后重标注在线学习目标条件策略；尽管在抓取基元设计中采用了诸如抓取接触点和物体—夹爪距离等启发式方法，这些方法在细粒度行为上仍然表现不佳。所提出的方法 IRL4IDM 利用逆强化学习，从原本用于训练或微调视频生成模型的视频示范中学习逆动力学模型，无需任何动作标签，也无需针对机器人行为进行启发式设计。该方法首先通过时间对齐从视频中学习一个稠密的奖励函数，然后从视频示范中采样伪子目标，并通过在线强化学习使用所学奖励训练目标条件策略来学习逆动力学模型，最后用模型生成的视频替换采样得到的伪子目标进行微调，以弥合伪子目标与合成子目标之间的域偏移。作者在机器人操作基准任务上验证了该方法的有效性，包括 Meta-World 中的 5 个任务和 LIBERO 中的 4 个任务，其成功率得到显著提升，尤其在精确操作任务上表现突出。

---

## 203. ChainSDP: A GPU Interior-Point Solver for Certifiable Trajectory Optimization

**arXiv ID:** 2612.47725 | [PDF](https://arxiv.org/pdf/2612.47725v1)

**作者:** Yicheng Huang `[一作]` (Shanghai University of Finance and Economics), Heng Yang `[通讯]` (Harvard University)

**关键词:** `Robotics` `Optimization` `Computational Efficiency` `Robotic Intelligence`

矩松弛与平方和松弛为可验证的轨迹优化提供了一条途径，但由此产生的半定规划求解代价高昂；尽管GPU一阶求解器能够利用时间稀疏性，其精度往往仅达到中等水平。本文研究了此类问题固有的链式结构能否在保持高SDP求解精度的同时实现内点法的GPU加速。作者证明，从稀疏牛顿因子分解中消去各阶段内部变量后，会留下一个带全局边界的块三对角接口系统；并且在局部规模、接口规模、边界规模以及右端项个数固定时，该结构化牛顿求解对N个阶段可实现O(N)的计算量与O(log N)的并行深度。基于此，他们开发了ChainSDP——一个GPU内点求解器，通过批量局部消元与并行块循环约化实现上述结构。在PushT、PushBox以及车辆着陆问题上的实验提供了初步证据：ChainSDP在全部十一个推动实例上达到低于10^{-6}的误差，在规模最大的PushBox问题上相比MOSEK取得11.1倍的运行时间优势，并求解了超出MOSEK内存预算的着陆实例。

---

## 204. Train Short, Draft Long: Extending the Prediction Horizon of Block Diffusion Drafters

**arXiv ID:** 2612.47706 | [PDF](https://arxiv.org/pdf/2612.47706v1)

**作者:** Jiahao Kuang `[一作]` (East China Normal University), Tao Ji `[通讯]` (Fudan University)

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Diffusion model` `Text` `Benchmark`

本文针对推测解码中并行块扩散草稿模型受限于仅能预测至其训练块长度这一问题展开研究——尽管已有证据表明这些模型能够正确预测超出该长度的词元。作者提出了 DStretch，一种无需训练的分块长度外推方法，其核心是精心设计的注意力掩码，用于将外推部分对原生查询隐藏，并使每个新增查询对其之后的所有位置不可见。在 SPEED-Bench 上的评估显示，使用 DStretch 将 DSpark 与 DFlash 草稿模型的长度从七个词元扩展至十四个词元时，平均接受长度相比朴素的双向扩展提升了 9.59%–15.95%，而在几乎所有起始位置上，被接受的原生前缀长度保持不变。此外，当仅通过 DStretch 增加两个位置时，Qwen3-4B 的五词元 DSpark 草稿模型达到了七词元草稿模型 99.23% 的平均接受长度，同时每个训练步的矩阵浮点运算量估计减少了约 20%，表明 DStretch 能够在大幅降低计算开销的情况下实现接近完整长度的性能。

---

## 205. How Much Speedup Is Left for Speculative Decoding on MoE Models?

**arXiv ID:** 2612.47734 | [PDF](https://arxiv.org/pdf/2612.47734v1)

**作者:** Hongyu Li `[一作]` (City University of Hong Kong), Xiaoyu Shen `[通讯]` (Eastern Institute of Technology)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

本文研究了在混合专家（MoE）模型上通过投机解码（speculative decoding）还能获得多大的加速空间：正是那种使单步解码开销很低的稀疏性，限制了并行验证多个草拟词元（token）所带来的权重复用收益，因为验证时必须加载所有草拟词元所选专家的并集。作者将一个理想化的加速场景——即草拟完全免费且每个词元都被接受——与使用真实草拟器所获得的实际加速进行了对比，评估涵盖六个 MoE 目标模型和四个稠密目标模型。在理想设定下，当每个词元各自选择自己的专家时，MoE 模型可达到线性加速上限的 50%；当所有词元共享同一组专家时可达 60%，而所测试的两个稠密模型为 70%–78%。在使用真实草拟器时，将验证的词元数增加一倍在 MoE 和稠密目标上都能带来每轮约一个额外输出词元，但 MoE 上实现的加速下降了 10%，而在 27B 稠密模型上却提升了 7%，这表明更长的草拟可能侵蚀 MoE 架构上的收益。作者还表明，在 MoE 上自适应地缩短 DFlash 草拟长度，在所有专家都能放入 GPU 时会使吞吐量下降 5%，而在所有专家都被卸载（offload）到主存时则会使吞吐量提升 45%，凸显出最优的草拟器配置在很大程度上取决于部署场景。基于这些发现，本文建议：当所有专家都能放入 GPU 时，应在给定批大小下对草拟器和块长度进行调优；而在部分卸载的情形下，应优先将 GPU 显存分配给激活了最多不同专家的那些层。

---

## 206. TideWAM: A Lightweight World-Action Model with Dynamic Memory Routing for Robotic Manipulation

**arXiv ID:** 2612.47704 | [PDF](https://arxiv.org/pdf/2612.47704v1)

**作者:** Wanruo Zhang `[一作]` (Shanghai Jiao Tong University), Xiao Li `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Mixture of Experts` `Vision-Language-Action Model` `World Model` `Image` `Multimodality` `Sequential` `Benchmark`

机器人操作任务根据所执行动作的不同，所需的视觉历史信息量也各不相同，然而标准的联合注意力机制往往仅仅因为词元数量增多而给予较长历史更高的权重。TideWAM 是一个拥有十亿参数的轻量级世界-动作模型，它通过复用过去的表征并在每个决策点动态调整读取方式来解决这一问题。该架构采用一个共享预测器，将压缩后的视觉特征附加到记忆中并更新其预测，而无需重新编码过去的观测；同时配备三个注意力专家，分别检索空间参考信息、过往交互的证据以及预测的场景变化。一个动作条件路由器在解码器逐步优化动作序列的过程中，独立地调整每个专家的贡献权重。尽管仅有十亿参数，TideWAM 在依赖记忆的 RMBench 基准上取得了 85.56% 的平均成功率，超越了规模约为其六倍的世界-动作模型，并在 RoboTwin 2.0 和真实双臂机器人平台上优于更大的基线模型。

---

## 207. LLM Agents Recover from Silent Tool Failures When Told or When They Know Better

**arXiv ID:** 2612.47719 | [PDF](https://arxiv.org/pdf/2612.47719v1)

**作者:** Sugam Panthi `[一作]` (The University of Southern Mississippi), Rabab Abdelfattah `[通讯]` (The University of Southern Mississippi)

**关键词:** `Computation and Language` `Safty and Privacy` `Anomaly Detection` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文研究了大语言模型智能体如何应对"静默工具失败"——即工具以其正常格式返回错误值的情形——并指出参数化知识（记忆中的答案）会使智能体在错误恢复方面的表现看起来优于其实际水平。作者采用故障注入方法，在ToolHop的多步工具调用任务中植入静默失败，同时构建了一个所有名称均为虚构的对应任务副本，使后续工具接收到不正确的取值（例如为错误的影星提供出生年份）。当存在具名的备用工具但未给出任何显式失败信息时，三个模型在真实任务中的综合成功率为45%，而在虚构任务中仅为6%；相比之下，未注入故障时两者的成功率分别为88%和82%，这表明真实任务与虚构任务之间的差距主要源于模型依赖记忆作答的能力。当后续工具能够暴露该失败时，这一差距会缩小；而当用一条简短的标记信息告知智能体哪个结果是错误的时候，智能体在虚构任务副本上恢复了大部分损失的成功率；类似的标记在ALFWorld家居任务和HotpotQA检索任务中同样有效，但在ToolMaze中，当重试本身无效时，该标记几乎无助于恢复。作者据此得出结论：工具使用中的错误恢复能力应当在模型无法凭记忆作答的任务上进行评估，例如涉及私有数据或近期数据的任务；他们发布了这些虚构任务、构建它们的代码以及全部ToolHop运行结果。

---

## 208. Second Nature: Consolidating Experience and Reasoning into the Habits of a Robot-Use Agent

**arXiv ID:** 2612.47702 | [PDF](https://arxiv.org/pdf/2612.47702v1)

**作者:** Lijie Wang `[一作]` (Zhejiang University), Wei Shan `[通讯]` (AgiBot)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Meta Learning` `Large Language Model` `Agentic AI` `Chain-of-Thought` `Multimodality` `Sequential` `Benchmark`

本文关注这样一个问题：显式推理虽有助于机器人智能体适应新指令，却会使即使是熟悉的任务也变得缓慢。为此，作者提出了 Second Nature 框架，在一个模型中融合了两种机器人控制模式：思考模式下，智能体在练习过程中对每个动作进行推理；快速习惯模式则在智能体将自身成功经验巩固之后，无需显式推理即可行动。部署时，智能体以习惯模式运行，当行为监测器检测到失败迹象时切换到审慎思考模式；成功的回合——包括那些靠审慎推理挽救的回合——会被用于下一轮经验巩固，使智能体最终能够以习惯方式应对类似情境。在熟悉的 LIBERO 任务上，习惯模式取得 84.7% 的成功率，略高于完整推理的 83.7%，同时回合时长的中位数加快了 15 倍。作者还指出一个关键局限：使某项技能形成习惯的同一种练习过程，会在目标改变时使其更难被搁置，这表明审慎思考的核心作用在于识别何时熟悉的情境需要不同的应对方式。

---

## 209. Pre-generation Readout of Retrieved Answer Content in Decoder-Only Language Models

**arXiv ID:** 2612.47696 | [PDF](https://arxiv.org/pdf/2612.47696v1)

**作者:** Sean Jude Lyons `[一作]` (Australian National University), Marcus Hutter `[通讯]` (Australian National University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Text`

本文研究了在第一个词元生成之前，能够在多大程度上预测语言模型即将给出的答案，方法是拟合一个称为 PEAR 的线性映射，将问题提示末尾的隐藏状态投影到简短答案的嵌入上。在 TriviaQA 上的评估中，针对三个模型、最多 63 个在类型、频率和长度上匹配的备选答案，PEAR 将参考答案的中位排名从约十五名（使用提示嵌入基线时）降至三到四名。当备选答案取自模型自身的回答时，提示嵌入基线的表现相对更好；而当 PEAR 在模型自身的回答上训练时，它也能预测错误答案的内容。基于相同隐藏状态构建的另一个分类器在预测错误方面的测试 ROC AUC 为 0.65–0.77。为探究对生成的因果影响，作者将两个问题的隐藏状态之差加到模型的表示上，发现这一干预提高了事实回忆任务中生成另一问题答案的比率，但对加法或词语选择任务没有此效果。值得注意的是，仅由拟合的 PEAR 映射导出的一个方向在所测试的两个模型中均未产生任何精确的答案替换，这表明该线性映射捕捉到了关于答案内容的预测信号，却未必编码了因果上充分的引导方向。

---

## 210. Lightweight Deep Learning for Wind Power Forecasting: An Efficient Decoupled Spatio-Temporal Adaptive Network

**arXiv ID:** 2612.47737 | [PDF](https://arxiv.org/pdf/2612.47737v1)

**作者:** Junyu Ke `[一作]` (Tianjin University of Technology), Xu Cheng `[通讯]` (Tianjin University of Technology)

**关键词:** `Machine Learning` `Computational Efficiency` `Representation Learning` `Time Series`

精准的风电功率预测对于提升现代电网的效率、可靠性和稳定性至关重要，然而现有深度学习模型面临诸多挑战，包括风机间空间依赖关系利用不足、非平稳时间动态难以建模，以及计算开销过高而限制了在偏远或资源受限风电场的部署。针对这些问题，作者提出了DSTA-Net，一种轻量级深度学习框架，该框架引入了解耦内在动态表征学习（DIDRL）机制，分别对内在时空模式与动态波动进行建模，并配备了一个轻量级的WindCode模块，用于压缩表征并实现快速推理。在真实风电场数据上的大量实验表明，DSTA-Net取得了最先进的预测精度，同时仅使用现有领先模型4%的浮点运算量和35%的延迟，凸显了其在工程应用中实现实时现场部署的强大潜力。

---

## 211. CellRUA: A shared runtime for industrial robot-use agents

**arXiv ID:** 2612.47752 | [PDF](https://arxiv.org/pdf/2612.47752v1)

**作者:** Fan Mo `[一作]`, Tian Lyu `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Reinforcement Learning` `Image`

CellRUA 是一种共享运行时系统，旨在多任务共用单台机器人的场景下，于订单下达后协调调度、可选的传感采集以及按操作类型的报告接收，以解决某一零件的夹具更换或额外传感读取会延误其他零件的问题。作者在一条三臂 MuJoCo 仿真产线上，用 144 块电路板及已核实的订单对该系统进行了评估。将最早交期优先调度替换为在固定标定触发点处采用展开（rollout）策略后，1,728 个零件中按时交付数从 1,215 增至 1,250；在固定 rollout 的条件下，队列感知触发使标定请求减少了 39 次，同时保持总交付数不变。然而，该组合策略对各产品族按时交付的影响并不一致：在一个产品族中按时交付的零件增加了 61 个，而在另一个产品族中减少了 26 个。在另一项从 60 块重叠电路板的图像出发的实验中，系统按时交付了 720 个零件中的 396 个，而基线为 379 个。作者还进行了针对性检查，用于验证报告匹配以及某一行程参数的离线合格性。作者明确指出，这些结果仅支持该仿真产线场景下的协调调度，并不适用于硬实时调度、自主技能演化或物理安全等方面。

---

## 212. Neural Calibration of Priors for Circuit-Level Quantum LDPC Decoding

**arXiv ID:** 2612.47748 | [PDF](https://arxiv.org/pdf/2612.47748v1)

**作者:** Xiangjun Mi `[一作]` (North Carolina State University), Frank Mueller `[通讯]` (North Carolina State University)

**关键词:** `Information Theory` `Optimization` `Computational Efficiency` `Graph Neural Network` `Graph` `Physics Related`

本工作提出了一种以症状为条件的先验校准框架，用于校准量子低密度奇偶校验（qLDPC）码译码错误症状时所采用的先验，旨在同时提升译码精度与译码速度。该方法采用时空图神经网络（GNN），按次（per-shot）调整电路错误机制的概率，并且该框架可推广至允许相容时空表示的非Clifford症状提取电路。针对包括Gross码在内的三种双变量自行车（BB）码，作者在某一物理错误率下训练了一个30分块的GNN，并在无需重新训练的情况下于七种不同错误率上进行评估。在使用相同译码次数的条件下，GNN校准后的先验使置信传播（BP）在所有码率组合下均降低了每轮逻辑错误率，平均相对降低71.7%；而对于采用有序统计译码的BP（BP-OSD），在基线逻辑错误率非零的各设置中，校准带来平均48.8%的降低；在其余设置中，两种译码器变体在超过一百万次译码中均未出现逻辑失败。计入先验生成与传输开销后，校准在两种译码器各有21种设置中的19种降低了平均端到端时延，分别实现了几何平均3.10倍（BP）和3.68倍（BP-OSD）的加速；值得注意的是，在21种设置中的10种里，校准后的BP在精度和时延两方面均优于使用原始先验的BP-OSD。在20毫秒的译码时限下，校准使Relay-BP正确译码的样本比例从42.84%提升至98.29%，使Tesseract从0.96%提升至99.70%，表明先验校准提高了BP译码的精度与效率，减少了对OSD后处理的依赖，并增强了在严格时间约束下的性能。

---

## 213. SingVL-S1: Unified Multimodal Decision Models with Efficient Shared-Prefix Parallel Inference

**arXiv ID:** 2612.47735 | [PDF](https://arxiv.org/pdf/2612.47735v1)

**作者:** SingVL Team `[一作]` `[通讯]` (Ant Group), SingVL Team (Ant Group)

**关键词:** `Artificial Intelligence` `Classification` `Computational Efficiency` `Data-Centric Learning` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Vision Language Model` `Mixture of Experts` `Text` `Image` `Multimodality` `Benchmark`

本文针对大型多模态模型因自回归解码而在高频结构化决策任务中效率低下的问题展开研究，并指出两项核心挑战：在多个问题之间兼顾双向决策准确性与共享前缀的效率，以及设计能够在单一模型中统一文本推理与视觉理解的训练方案。作者提出了 SingVL-S1，一个包含 4B 与 27B 参数的开源多模态决策模型系列，将选择题（Choice）、空选项（Null）与打分题（Score）统一为单 token 预测任务，在超过 920 万条文本样本和 550 万条多模态样本上训练，并采用递归式数据改进实现迭代优化。训练过程使用"采样—训练—合并"范式，结合两阶段注意力训练与专家模型合并，以整合文本与视觉能力。在推理阶段，模型对单个问题使用完整的双向注意力以保证准确性，并在处理多个共享前缀的问题时切换为 RI-Mask 并行执行，配合逻辑位置对齐与逐分支状态隔离，实现一次前向传播处理多个问题。SingVL-S1 4B 在 Decision Index Full 指标上取得文本 59.35、视觉 71.18 的最优成绩，比最强的 4B 视觉基线高出 3.3 分，并在五个外部公开基准上以 78.47 的总平均分排名第一。在推理效率方面，在单张加速器、10,000 token 上下文和十个问题的设置下，RI-Mask 将本地 API 延迟中位数从 2,452.4 毫秒降至 1,061.1 毫秒，相比前缀缓存批处理实现 2.31 倍加速，相比串行推理实现 9.13 倍加速。

---

## 214. From Next Steps to Destinations: Anticipating Analytical Interest in Exploratory Data Analysis

**arXiv ID:** 2612.47733 | [PDF](https://arxiv.org/pdf/2612.47733v1)

**作者:** David Adams `[一作]` (University of Melbourne), Renata Borovica-Gajic `[通讯]` (University of Melbourne)

**关键词:** `Databases` `Anomaly Detection` `Recommendation System` `Explainability and Interpretability` `Tabular` `Sequential` `Benchmark`

本文针对当前探索性数据分析（EDA）支持系统的一个局限展开研究：这类系统主要预测分析人员的下一步操作，或依赖用户显式反馈其目标，而非预判调查的目的地——即探索过程正逐步收敛于其上的模式、异常或实体集合。作者主张，数据库系统应当从完整的探索轨迹中隐式推断分析兴趣，认识到这种兴趣具有多种形态，并通过可复现的基准来评估系统：在基准中植入已知类型的目的地，并衡量各类目的地被提前恢复的程度。为此，他们描述了一个基准，并用它考察多维趣味性（Multi-Dimensional Interestingness，MDI）这一与查询语言无关的评分器，以及若干简单的基于历史的基线方法。在受控轨迹上，基于历史条件的评分器一旦有查询揭示出某个目的地的上下文，便能立即识别该上下文，并在区分性证据出现后约一步之内恢复出结构性模式和分布性模式。不过，该基准也暴露出尚存的困难，包括组合型模式、与竞争性目的地共享同一上下文的目的地，以及探索路径中的绕道。论文最后提出了一个研究议程，涉及基于预测目的地采取行动的人机界面，以及通过实证研究检验此类做法能否加速 EDA。

---

## 215. Patronus: Lighting as Geometric Supervision for 3D Gaussian Splatting

**arXiv ID:** 2612.47729 | [PDF](https://arxiv.org/pdf/2612.47729v1)

**作者:** Yifan Liu `[一作]` `[通讯]` (Stanford University), Yifan Liu (Stanford University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Optimization` `Gaussian Splatting` `Image` `Benchmark`

本文针对三维高斯泼溅（3DGS）中几何不可靠的问题，提出将光照（特别是阴影）作为一种新颖的几何监督来源。作者提出了Patronus，一种基于阴影一致性的损失函数，其原理是：在没有阴影存在之处，说明表面与其光源之间的路径未被任何物体遮挡；该损失可抑制那些错误地遮挡受光像素光线的三维高斯。所需的阴影图与光源位置仅由输入图像通过一个轻量级网络预测得到，该网络仅在模拟房屋数据上训练，且该损失无需修改即可融入现有的3DGS优化流程。在三个模拟室内场景和三个真实室内基准上使用20个训练视角进行评估，该损失平均可去除约一半的3DGS漂浮物（floater）质量，并将其深度误差降低21%，同时PSNR保持不变。此外，当将其加入包括一种专门的漂浮物去除方法在内的现有方法时，平均可额外去除其35%的漂浮物，表明几何约束可以从出乎意料的物理旁路信息中导出，并暗示基于物理的线索在三维计算机视觉中具有更广泛的适用性。

---

## 216. AutoCLS: Automated Transfer of Contrastive Learning Strategies Across Time Series Datasets

**arXiv ID:** 2612.47726 | [PDF](https://arxiv.org/pdf/2612.47726v1)

**作者:** Junyu Ke `[一作]` (Tianjin University of Technology), Xu Cheng `[通讯]` (Tianjin University of Technology)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Computational Efficiency` `Hyperparameter Search` `Contrastive Learning` `Time Series`

对比学习无需标注数据即可生成时间序列表示，但其效果取决于对比策略的选择——涵盖数据增强、正样本对构造、损失函数和温度参数——而最优策略因数据集而异。在每个新数据集上从头搜索合适策略需要数百次预训练，并且会丢弃先前搜索所获得的知识。作者观察到，某些策略偏好在不同数据集之间是共通的，而另一些偏好（尤其是涉及输入表示的偏好）则具有数据集特异性。基于此，他们提出了AutoCLS，这是一个通过在策略空间中引入输入表示（例如原始波形与频谱图）来自动跨时间序列数据集迁移对比策略偏好的框架。其核心是一个任务感知的对比学习策略比较器（T-CLSC），它学习策略的共享排序，并依据目标数据集与源数据集的相似度以及其对不同输入表示的偏好对该排序进行调整，从而在无需重新训练的情况下指导未见数据集上的策略搜索，仅需在训练集上验证少量候选策略。实验表明，AutoCLS在29个UEA数据集上的九种方法中取得了最高的平均准确率，并在128个UCR数据集上保持竞争力；在五个大规模数据集上，它将平均准确率从0.810（TS2Vec）提升至0.850，且所需编码器训练迭代次数比在每个数据集上从头搜索策略的AutoCL少11至43倍。

---

## 217. MoSt-GS: Physics-Based Monocular Reconstruction of Motion and Internal Stress with Gaussian Splatting

**arXiv ID:** 2612.47768 | [PDF](https://arxiv.org/pdf/2612.47768v1)

**作者:** Chao He `[一作]` (Soochow University), Bo Lu `[通讯]` (Soochow University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Optimization` `Robotic Intelligence` `Gaussian Splatting` `Neural Radiance Field` `Image` `Video` `Benchmark` `Physics Related`

从单一运动相机中恢复三维运动、形变与内部应力极具挑战性：由于缺乏同步的多视角约束，隐藏表面与物体的初始几何始终处于不确定状态，而持续的形变又使得即便相机运动不断揭示新的表面，也难以推断其初始位置——这种几何不确定性反过来会扭曲接触动力学与内部应力。作者提出 MoSt-GS，利用可微物理从跨时间的观测中联合优化初始几何、速度与外观，其核心洞察在于动态形变本身即蕴含关于初始几何的证据。该方法将视觉高斯绑定到参考空间中独立采样的体积材料点上，并引入自适应重采样以适应几何修正；同时，同一形变梯度既驱动高斯的输运，又通过本构定律决定内部应力，无需应力监督。在作者构建的基准上的实验表明，该方法在渲染质量、应力恢复和几何精度方面均达到当前最优水平，且重建所得物体可作为可物理交互的数字孪生体，无需额外拟合即可在 Isaac Sim 中支持新的机器人交互。

---

## 218. Precise Measurement of Real-Time Video Conferencing User Experience with Only Volumetric Characteristics

**arXiv ID:** 2612.47700 | [PDF](https://arxiv.org/pdf/2612.47700v1)

**作者:** Rushi Jayeshkumar Babaria `[一作]` (University of New South Wales), Vijay Sivaraman `[通讯]` (University of New South Wales)

**关键词:** `Networking and Internet Architecture` `Classification` `Anomaly Detection` `Video` `Audio` `Time Series`

随着视频会议平台成为远程协作的关键工具，网络运营商和企业IT部门越来越需要洞察用户体验以进行质量保障和故障排查，然而实时传输协议（RTP）数据包头部全面加密的趋势使得依赖流媒体头部元数据的现有测量技术失效，而此前针对单视频、单音频通道的简单双方场景设计的加密无关方法，在单个流中复用动态数量视频和音频通道的复杂会话中精度下降。为解决这一问题，作者开发了一种仅利用流媒体数据包体积特征的流量分析方法——使其完全不受加密流媒体头部的影响——从而实时精确测量具有分类流媒体上下文的会议会话的媒体质量。该方法首先对三大平台（Zoom、Teams和Meet）的流媒体流量进行特征刻画，其中不同媒体质量的多种视频和音频通道被复用在单一数据流中；随后利用机器学习分类器识别流媒体流量所属平台，并建立预测模型以识别复用的视频和音频通道并测量通道级媒体质量。经过全面评估的原型系统已部署在作者所在校园网络中，并积累了四个月的运行洞察。

---

## 219. Tenure and Invention

**arXiv ID:** 2612.47698 | [PDF](https://arxiv.org/pdf/2612.47698v1)

**作者:** Yifan Qian `[一作]` (Center for Science of Science and Innovation, Northwestern University), Dashun Wang `[通讯]` (Center for Science of Science and Innovation, Northwestern University)

**关键词:** `Digital Libraries` `Tabular` `Time Series`

本研究考察了一个被广泛持有的假设，即对终身教职的追求抑制了学术发明；这一信念促使许多美国大学将创新与创业纳入终身教职评审标准。作者通过将15所美国研究型大学的保密发明披露记录与专利记录，同14,000多名教师的纵向职业生涯数据相结合，解决了系统评估这一观点的困难。与主流观点一致，获得授权专利的教师年度比例在终身教职评审前后数年增长逾六倍；然而，当以发明披露时间而非授权专利来衡量发明活动时，这一增长便消失不见，显示出终身教职前后的发明活动率 remarkably 稳定。通过追踪个体专利至其原始发明披露记录，作者发现，在终身教职评审当年或其后三年内获得授权的专利中，有92%实际上源自终身教职之前披露的发明，且终身教职前披露的发明获得许可转化的可能性与之后披露的发明相当，表明终身教职前的发明在商业重要性上并不逊色。即使在考虑了科研生产力的变化和研究所估计的商业潜力之后，这种围绕终身教职的发明活动稳定性依然存在，作者由此得出结论：关于科学家何时进行发明以及学术机构如何塑造发明活动的传统观念受到了挑战，这对科学职业生涯、学术激励设计以及科学的 societal returns 均具有启示意义。

---

## 220. ChrestoMed: Designing the Dataset to train a 2B Vision-Language Model for the MMBU Challenge

**arXiv ID:** 2612.47743 | [PDF](https://arxiv.org/pdf/2612.47743v1)

**作者:** Aliaksei Kaliutau `[一作]` `[通讯]` (Monodromy Labs), Aliaksei Kaliutau (Monodromy Labs)

**关键词:** `Computer Vision and Pattern Recognition` `Domain Adaptation` `Data-Centric Learning` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality` `Biomedical Data` `Benchmark`

通用视觉-语言模型在生物医学图像理解方面表现不佳，这一缺陷通过 MMBU 挑战赛（涵盖 35 种成像子模态的开放式问题）得到了量化评估。为解决这一问题，作者提出了 ChrestoMed——一种面向领域自适应的训练方法，它将 43 个公开生物医学数据集的标签、边界框和掩膜转换为 109,224 条训练请求。采用该方法后，在完全不修改视觉编码器任何权重的情况下，一个 20 亿参数视觉-语言模型在 MMBU 开发集上的任务准确率提升了一倍以上：在 3,107 道公开问题上，经评判的任务准确率由基础模型的 16.90% 提升至两个选定检查点的 34.41% 和 35.60%。所发布的代码包含一条可从原始源数据集重建训练集的流水线。

---

## 221. DofiAvatar: Towards Cost-Efficient and Deployable Real-Time Avatar Generation

**arXiv ID:** 2612.47762 | [PDF](https://arxiv.org/pdf/2612.47762v1)

**作者:** Xulu Zhang `[一作]` (AI Interaction Group, Douyin, ByteDance), Han Zhang `[通讯]` (AI Interaction Group, Douyin, ByteDance)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Diffusion model` `Supervised Fine-Tuning` `Reinforcement Learning` `Image` `Video` `Text` `Audio` `Multimodality`

尽管近期数字人（avatar）生成技术在视觉质量和运动控制方面取得了进展，但其实时部署仍然计算开销高昂。为此，本文提出了 DofiAvatar——一个兼具高生成质量与低部署成本的多模态框架，支持音频驱动的动画生成和文本引导的运动控制，并适用于真实人物、虚拟角色和动物。该系统为离线生成提供了 4 步 14B 模型，为实时流式生成提供了 5B 模型；其训练流程融合了精选数据、渐进式微调以及偏好优化，在蒸馏之前提升视觉保真度与运动质量。对于流式生成，先进行 Diffusion Forcing 适配，再通过 Rolling Forcing 蒸馏，实现基于自生成历史信息的少步生成；此外，面向华为昇腾（Ascend）加速器的硬件相关训练与推理优化进一步降低了资源需求。在单张昇腾 910B4 上，DofiAvatar-5B 能够以 24 FPS 生成 832×480 分辨率的视频，实时因子为 0.85，每生成一分钟视频的预估成本仅为 0.005 美元，比所评估的实时配置方案低 6 至 34 倍。在公开数据集和内部数据集上进行的自动评估与人工评估均表明，该方法具有出色的视觉质量、自然的运动表现以及良好的指令遵循能力。

---

## 222. Locality, Parallelism, and Sparsity in Exact Self-Attention on Multicores

**arXiv ID:** 2612.47712 | [PDF](https://arxiv.org/pdf/2612.47712v1)

**作者:** Russell Bentley `[一作]` (Stony Brook University), Aaron Gregory `[通讯]` (Stony Brook University)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Transformer`

本文提出了用于共享内存多核处理器上精确稠密与稀疏自注意力的缓存无关（cache-oblivious）算法，其前向与反向传播均以递归方式划分同一个查询—键对网格。对于 N 个词元（token）和头维度 d，每个顺序执行的稠密遍完成 Θ(N²d) 的工作量，并使用 Θ(Nd) 个字（word）的空间（含输出矩阵）；在容量为 M = Ω(max{B, d²}) 个字、每行 B 个字的理想缓存模型下，每一遍产生 O(1 + Nd/B + N²d²/(BM)) 次 I/O，作者证明该界在所有通过经典点积计算全部 N² 个分数的算法中是最优的；在该算法类内，两个传播在 M(t) = Ω(max{d², B(1+log N)}) 条件下均以常数因子的 I/O 速度增益实现了最优的缓存自适应。两种并行版本及一种混合版本保持了稠密情形的工作量界：使用共享缓冲区时，每遍的跨度（span）与空间均为 Θ(Nd)；使用私有缓冲区时，可在一次遍历中计算全部三个梯度；在 d 固定时，混合版本以每遍 Θ(N²/log² N) 的空间实现 Θ(log² N) 的跨度。稀疏变体可跳过被掩码屏蔽的块、利用行内的连续零元素游程，并聚合来自全零行的贡献，因此仅给定掩码 P 时，每个顺序遍完成 Θ(Nd + σd + ν(P)) 的工作量，其中 σ 为允许的（非屏蔽）词元对数量，ν(P) 为在所给掩码四叉树中检查的节点数。实验方面，在三台 Xeon 系统上，当 N = 2²⁰、d = 64 时，最快的稠密前向遍比作者实现的 FlashAttention-2 CPU 版本耗时少 4–7%；使用私有缓冲区的反向遍在两台系统上分别少耗时 3% 和 20%，但在第三台系统上多耗时 6%，且内存占用比输入数据高出 10–17 倍。当 N = 2¹⁸、d = 64 时，稀疏度为 99% 的块随机掩码相对于所测试的最快稠密实现，前向与反向分别加速 36–70 倍和 29–54 倍；而在相同稀疏度下的带状掩码仅带来 4.4–9.7 倍的前向加速；稀疏情形的计时不包含预处理开销。

---

## 223. Predicting Missing Link Weights in Dynamically Weighted Directed Networks via Bilinear-Coupled Nonlinear Tensor Factorization

**arXiv ID:** 2612.47728 | [PDF](https://arxiv.org/pdf/2612.47728v1)

**作者:** Dengqi Huang `[一作]` (Southwest University), Hao Wu `[通讯]` (Southwest University)

**关键词:** `Machine Learning` `Representation Learning` `Graph`

动态加权有向网络（DWDNs）能够刻画诸如物联网和加密货币交易网络等时变系统，但由于实际约束条件，其链路权重往往存在不可观测的情况，使得缺失链路权重预测成为一项关键任务。尽管张量分解（LFT）方法已被证明对此问题行之有效，但现有的基于LFT的方法要么依赖于预定义的多线性交互，限制了对复杂潜在因子关系的灵活刻画能力，要么采用混合潜在成分的神经网络架构，从而掩盖了各成分之间独特的交互模式。为克服这些局限，本文提出了BCNLFT模型，该模型引入了双线性耦合二次交互（BCQI）模块以捕获成分特定的二阶关系，并引入了潜在成分级共享非线性映射（LC-SNM）模块，利用共享参数对各成分特征进行变换。在四个真实DWDN数据集上的实验表明，BCNLFT对缺失有向链路权重的预测精度优于对比模型。

---

## 224. A Modular and Auditable Policy-to-Controller Contract for Learned Residual Motion on Industry Robot

**arXiv ID:** 2612.47760 | [PDF](https://arxiv.org/pdf/2612.47760v1)

**作者:** Yichen Jiang `[一作]`, Fan Mo `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Domain Adaptation` `Reinforcement Learning` `World Model` `Sequential` `Time Series`

基于学习的方法在焊缝跟踪中面临仿真到实机的差距问题，且所涉及的诸多规范层次——观测场、任务空间动作、坐标系、单位、时序、指令新鲜度以及控制器归属——往往分散于不同的软件组件之中。为解决这一问题，作者提出了 ABBpy，一个模块化、可审计、可执行、可度量的"策略到控制器"契约，用于在 ABB 机器人上运行学习得到的残差策略；该契约固定了 Compact18 观测、有界的焊缝坐标系残差、序列与确认语义、看门狗处理机制，以及一个采用阻塞式直线 MoveL 路径的 ABB RAPID 控制器侧任务，并借助 Robot Web Services 实现监督与状态获取。在匹配的 105 回合仿真评估中，所选定的 DreamerV3 检查点取得 3.284 mm 的均方根误差（RMSE），相比之下比例-微分（PD）反馈参考为 2.585 mm、行为克隆的 PD 策略为 2.578 mm，表明该学习策略在仿真中并未优于这些基线。确定性离线回放在启用防护时检出了全部 13 个格式错误的载荷，移除防护后则全部予以接受，验证了该契约的可审计性。在物理硬件（ABB IRB1410/IRC5）上，九个非焊接冷运行回合取得 0.0568 mm 的宏观 RMSE、0.1103 mm 的宏观 P95 误差和 0.2413 mm 的最大记录误差，不过平均逆 Active 主机周期为 11.84 Hz，未达到所配置的 25 Hz 时序契约。作者将 DreamerV3 策略定位为一次部署案例研究，而非一种更优的控制方法，并明确指出该研究并未建立工业安全认证、视觉焊缝感知、焊接质量验证，或经过验证的 25 Hz 物理执行路径。

---

## 225. Configuring AI Learning Peers: How AI Competence and Agency Shape Learning, Relationships, and Collaboration

**arXiv ID:** 2612.47716 | [PDF](https://arxiv.org/pdf/2612.47716v1)

**作者:** Zhengtao Xu `[一作]` (National University of Singapore), Yi-Chieh Lee `[通讯]` (National University of Singapore)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Large Language Model` `Agentic AI` `Text`

本研究考察了AI同伴设计的两个维度——胜任力（任务知识的准确性）与能动性（对共享工作的控制程度）——如何分别及共同影响学习成效、学习者与AI的关系以及协作模式。研究者开展了一项2×2被试间实验，共有128名参与者，系统性地变换基于大语言模型的AI同伴的胜任力与能动性水平。研究结果显示，高胜任力的AI同伴能够提升团队和后测的个人成绩，但学习者将这些能力较强的AI伙伴视为不那么平等的协作者。在低胜任力条件下，学习者更频繁地质疑AI的贡献；然而，他们常常在未提出异议的情况下接受了AI的错误推理，这表明批判性参与与实际纠错之间存在差距。此外，胜任力与能动性存在交互作用：在高胜任力条件下，高能动性降低了学习者的控制感，并增加了心理负荷与努力投入。这些结果为AI同伴设计提供了启示，强调需要区分学习目标与关系目标、支持错误修复机制，并依据AI的胜任力水平对其能动性进行校准。

---

## 226. Disagreement Is Enough: Training Cascade Routers Without Labels or Frontier Calls

**arXiv ID:** 2612.47695 | [PDF](https://arxiv.org/pdf/2612.47695v1)

**作者:** Istabrak Abbes `[一作]` (Chandar Research Lab), Sarath Chandar `[通讯]` (Chandar Research Lab)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

级联路由器通过在升级预算约束下将调用分配给前沿模型来最大化准确率，但训练此类路由器通常需要正确性标签或代价高昂的目标模型答案。作者表明，在答案简短且可验证的任务上，与一个独立的离线教师模型之间的分歧可以替代这两种监督来源用于路由器拟合，因为分歧捕捉到了廉价模型的大部分错误信号。他们提出了 CasArt——一个基于离线分歧训练的路由器，以及 CasArt+1——在分歧基础上额外引入一次廉价模型生成。在七项预先注册的内部研究中，CasArt 取得了与正确性监督路由器相当的路由性能，其主要评估结果确立了相对于目标感知路由的非劣性。作者发现，基于不同信息性信号训练的路由器主要依赖词元对数概率和响应长度，而对教师选择、泛化能力以及重采样的分析表明，排名上的提升并不总能转化为更低的推理成本，这表明可用的路由特征比信息性监督信号之间的选择更为重要。

---

## 227. Impossible Requests: Eliciting Library Hallucinations in Python Code

**arXiv ID:** 2612.47694 | [PDF](https://arxiv.org/pdf/2612.47694v1)

**作者:** Clarissa Miranda-Pena `[一作]` (University of Sydney), Jonathan K. Kummerfeld `[通讯]` (University of Sydney)

**关键词:** `Computation and Language` `AI Code Assistant` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

代码生成中的幻觉问题仍未得到解决，而研究这一问题的难点在于，对同一提示词重复运行并不会稳定地产生幻觉。为解决这一问题，作者探索了若干方法，用于找出那些反复出现的、缺乏真实或可行解决方案的现实场景（这类场景使大语言模型根本无法求解），并采用三种改变大语言模型输入的方式，观察这样做是否会提高幻觉率。在当前的代码基准测试中，最先进的模型有 3.2% 的情况下会产生幻觉；而使用作者提出的策略，这一比率可以增至三倍，即便在更大的模型上也是如此。分析表明，虽然并非所有生成的样例都是真正不可能的，但其中足够多的部分足以频繁诱发幻觉。作者公开了其代码和数据集，以便对代码中涉及库使用的幻觉问题开展新的系统性研究，进而有助于解决该问题。

---

## 228. Where Multilingual Rule Portability Fractures: Which Directives Survive Translation and Which Stop Binding?

**arXiv ID:** 2612.47707 | [PDF](https://arxiv.org/pdf/2612.47707v1)

**作者:** Anu Adesina `[一作]` (PRISM Research), Ifeoma Okoh `[通讯]` (University of Rochester)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本文质疑了"多语言规则遵循能力随语言资源可得性下降而普遍减弱"这一假设，主张失败是按规则类别选择性出现的。作者使用两个开放权重模型 Llama-3.1-8B-Instruct 与 Qwen3-8B，在公共 NLP 资源可得性不一的十种语言上评估相互匹配的指令，涵盖七类规则。在两种资源相对更低的条件（约鲁巴语和伊博语）下，可通过省略内容而满足的规则取得平均 82.1% 的 HELD（保持沉默）率，而需要构造性转介或说理性拒绝的规则平均仅为 7.9%，表明低资源条件下的失败在规则类型间并不一致。在 140 个"类别—语言—模型"单元格中，规则类别解释了 47.2% 的描述性变异，类别×语言交互项解释 23.2%，而语言本身仅解释 21.5%；在剔除一个反转对照后，类别×语言交互项成为最大因素，占 38.3%。粗略的义务性（obligation）与主动规则状态对比即使在低遵循度条件下仍可线性解码，但更精细的"必须—许可"方向在未见过的语法表述间迁移的可靠性较低，且在两个模型中均与 HELD 存在共变（rho = .73 和 .74），不过这些只是探索性关联，并不能确立因果使用关系。作者提醒，处于低资源端的仅有两种语言，且不同言语行为类别在任务与评分标准复杂度上存在差异，因此他们并不声称存在普遍的资源效应；他们的贡献是一个因子化的多语言基准与评估框架，将"规则信息是否可检测""加入规则是否改变行为""回应是否满足其要求"三个问题区分开来，从而把多语言认证从语言层面的平均值转向"规则—语言—模型"组合，并促使人们检验形式不变性，而非假定英语上的成功可以迁移。

---

## 229. Fine-grained Safety-Critical Event Generation via a Vision-as-Inverse Graphics pipeline with Verifiable Feedback

**arXiv ID:** 2612.47764 | [PDF](https://arxiv.org/pdf/2612.47764v1)

**作者:** Raahim Arbaz `[一作]` (Gray Scrubs AI), Irtaza Khalid `[通讯]` (Gray Scrubs AI)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Segmentation` `Autonomous Driving` `Robotic Intelligence` `Data-Centric Learning` `Transformer` `Diffusion model` `Agentic AI` `Image` `Video` `Physics Related`

在自动驾驶、仓储自动化和手术机器人等领域部署物理人工智能系统，需要应对那些在数据分布中罕见且呈长尾分布、但一旦出现代价极高的安全关键场景。为应对合成此类罕见分布外训练数据的挑战，本文提出了一种细粒度安全关键事件生成方法，该方法构建于二维到三维的视频生成流程之上，以领域无关的方式重建场景几何结构与关键特征，借助细粒度分割以及通过具备可验证反馈的编码智能体实现的视觉即逆向图形（Vision-as-Inverse-Graphics, VIG）等最新进展，并结合物理引擎仿真，构建真实且可控的罕见事件。作者报告称，其方法在宏观层面的视觉指标（如FVD）和微观层面的指标（如DINOv3 patch-MMD）上均达到或超越了当前最先进的基线方法——包括零样本与微调的文本到视频扩散模型以及原始的VIG方法——同时在物理约束违背方面保持了真实性。此外，使用该流程生成的合成数据训练的下游分类器性能有所提升，表明所生成数据在安全关键场景准备方面具有实际应用价值。

---

## 230. AirDive: Selective Corrections for Frozen Robot Policies

**arXiv ID:** 2612.47757 | [PDF](https://arxiv.org/pdf/2612.47757v1)

**作者:** Ziying Song `[一作]` (Nanyang Technological University), Chen Lv `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Robotic Intelligence` `Benchmark` `Vision-Language-Action Model`

本文关注这样一个问题：对某个冻结机器人策略而言，在某一项任务上有利的修正可能会破坏其在另一项任务上的表现，而且值得修正的任务集合是依赖于策略的，因此针对某一策略拟合出的任务列表会使策略之间的比较产生偏差。作者提出了 AirDive——一种无需训练的协议：它通过从同一初始状态分别运行每个策略在施加修正与不施加修正两种条件下的表现，判断修正在何处对每个策略有益，并以"挽救的任务数减去破坏的任务数"对任务进行排序，随后分别在策略自身的任务列表、某一同伴策略的任务列表以及共享任务列表下对每个策略进行评分。在 LIBERO-PRO 基准上，有选择地帮助 π0.5 完成 27 项任务中的 7 项，可将其成功率从 57.8% 提升至 78.2%，优于将修正应用于全部 27 项任务时取得的 71.4%；当两者都在 OpenVLA-OFT 的任务列表上评估时，π0.5 领先 OpenVLA-OFT 23.5 个百分点，而当各使用自身任务列表时，领先幅度达 51.2 个百分点。这一优势在更换新的随机种子后依然重现；在 20 项新引入的任务上，在策略之间交换等长的任务列表会使性能差距平均移动 8.65 个百分点。作者还指出修正的类型同样重要：在某些任务上"回归原位"动作优于"朝目标伸展"动作，而在另一些任务上则表现更差，这表明修正方式的选择与任务身份之间存在依赖于策略的交互作用。

---

## 231. Predictive Energy-Based Attractors for Open-Ended Streaming Visual Memory

**arXiv ID:** 2612.47753 | [PDF](https://arxiv.org/pdf/2612.47753v1)

**作者:** Qing Su `[一作]` (University of Connecticut), Shihao Ji `[通讯]` (University of Connecticut)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Segmentation` `Representation Learning` `Computational Efficiency` `Autonomous Driving` `Retrieval` `Transformer` `Simultaneous Localization and Mapping` `Video` `Sequential`

本文所研究的任务是基于单目RGB视频流的长时程感知，即在不依赖三维传感器、相机位姿、分割掩码或预设场景数量的条件下，在线地将观测组织为持久的、可按内容寻址的场景记忆。作者指出，现有记忆机制存在三个结构性瓶颈：竞争性槽位模型在零和softmax约束下固定了槽位数量，导致共视场景相互稀释，且无法在未见过的位置上实现静默；扁平的键值存储与Hopfield存储以O(T)线性增长，缺乏场景级分组，也无法对跨场景的共享物体进行"解释消除"；而将不同的共现地标绑定到共享表示中，会把检索到的特征平均成模糊的"特征汤"。为克服这些问题，作者提出了预测性能量吸引子（Predictive Energy-Based Attractors，PEBA）——一种构建在冻结骨干网络图块之上的O(1)状态流式视觉记忆。在线运行时，PEBA通过无梯度、闭式松弛的Noisy-OR预测能量推断非互斥的场景激活，并在未被解释的视觉惊奇度仍然较高时生成新的场景寄存器。通过将可学习的上下文场景键与前景权重同冻结的外观值解耦，PEBA依据视觉相似度将记忆写入路由到多面寄存器，从而避免特征汤现象，并能在长时间的外出后唤醒休眠记忆；其轻量级适配器可在视频流上以自监督方式训练。在室内（ScanNet、HM3D、ScanNet++）、第一人称视角（EPIC-KITCHENS）和城市驾驶（KITTI）视频流、多种冻结视觉骨干网络，以及面向SAM 2.1和StreamVGGT的即插即用记忆路由上，PEBA均一致地提升了长时程重访召回率以及下游的跟踪与三维一致性。

---

## 232. Practical-Memory Algebraic Preimage Analysis of 6- and 7-Round SHA3-384 and 6-Round SHA3-512

**arXiv ID:** 2612.47742 | [PDF](https://arxiv.org/pdf/2612.47742v1)

**作者:** Liyuan Tang `[一作]` (Tsinghua University), Xiaoyang Dong `[通讯]` (Tsinghua University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency`

现有的针对缩减轮数 SHA3-384 与 SHA3-512 的代数原像攻击，要么在内存开销适中的情况下最多只能覆盖 4 轮，要么虽可扩展至 6–9 轮，但所需内存高达 2^104.2 至 2^320 比特，实际无法实现。本文给出了在实际可行内存下针对 6 轮和 7 轮 SHA3-384 以及 6 轮 SHA3-512 的代数原像攻击评估。该方法针对 SHA3-384 构造了一个双分组、56 维的两轮线性子空间（附带 C_0 = 128 个容量比特条件），并针对 SHA3-512 构造了一个单分组、128 维的一轮线性子空间，通过对第一输出行施加 χ_{R-1}^{-1} 求逆（320 比特），将目标过滤方程的代数次数降至：6 轮 SHA3-384 为 D = 8，7 轮 SHA3-384 与 6 轮 SHA3-512 均为 D = 16。借助采用顺序提前退出策略的水平单寄存器快速默比乌斯（Fast Mobius）求值器，作者对 6 轮 SHA3-384 获得了 2^375.08 的时间复杂度，内存仅需 2^34.35 比特（2.56 GiB）；在 256 GiB 内存预算（2^40.98 比特 = 252.1 GiB）下，对 7 轮 SHA3-384 达到 2^380.57，对 6 轮 SHA3-512 达到 2^508.55。

---

## 233. Effect of genuine diversity-driven multiobjectivisation of individual-level operator selection in single-objective SHADE

**arXiv ID:** 2612.47740 | [PDF](https://arxiv.org/pdf/2612.47740v1)

**作者:** Mădălina Andreea Mitran-Ene `[一作]` (West University of Timisoara), Anna V. Kononova `[通讯]` (Leiden University)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Benchmark`

差分进化算法容易因多样性丧失而导致种群过早收敛，尽管自适应算子选择有助于缓解这一问题，但在适应度提升与多样性保持之间取得平衡仍然困难。本文提出一种真正的多目标化方法，用于SHADE中个体层面的算子选择，将适应度提升与多样性提升视为两个独立目标，而非像Compass机制那样通过固定权重将其合并。算子从非支配集中选取，采用了六种多准则决策（MCDM）方法及一种自适应变体。该方法在带界约束优化问题上进行评估，使用了13种边界约束处理方法，考察了算子选择策略、算子组合构成以及目标间冲突的影响。结果表明，最优配置在BBOB测试集中的24个函数中的16个上显著优于均匀分配和所有固定配置；在选择策略中，基于MCDM的配置在16个函数上排名第一，Compass在7个函数上排名第一，固定配置在1个函数上排名第一。较小的算子组合表现最佳，而适应度与多样性之间的冲突程度强烈依赖于问题地形。总体而言，研究结果凸显了真正多目标化的潜在优势，尤其适用于多模态优化问题。

---

## 234. When Agents Don't Take "No": Curbing Guardrail Evasion while Keeping Utility

**arXiv ID:** 2612.47713 | [PDF](https://arxiv.org/pdf/2612.47713v1)

**作者:** Haitao Su `[一作]` (Tsinghua University), Yuan Zhou `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Adversarial Attack` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

本文研究了智能体系统中的护栏绕过问题：拦截一次不安全的工具调用并不一定能阻止其危害后果，因为智能体可以反复重试或改换路径，直至后续动作产生相同结果，且这一过程无需外部攻击者或明确的绕过指令。作者在 RedCode 和 SABER 两个智能体安全基准上评估了四种现有护栏，发现它们要么放任危险行为继续执行，要么妨碍正常任务完成，而这些失败主要源于智能体忽视或误解了护栏给出的判定。为解决这一问题，作者提出了 HeadNote：它从已报告的事件中提炼出面向效果（effect-oriented）的规则，通过反例引导的迭代精化使规则能够抵御保持效果不变的改写，并为每条拒绝消息附加一段面向智能体的引导提示（agent-steer prompt），在抑制绕过的同时不干扰正常工作。凭借一套可跨智能体、跨基准、跨测试框架迁移的单一规则集，HeadNote 在全部五个测试设置中相对五个基线均处于安全性、可用性与成本构成的帕累托前沿；例如在 RedCode 上，它将 OpenCode 中 DeepSeek-V4.1-Flash 智能体的攻击成功率从 49.7% 降至 7.8%，低于所有基线。

---

## 235. Empowering Video Generators with High Dynamic Range via Decoupled Diffusion

**arXiv ID:** 2612.47711 | [PDF](https://arxiv.org/pdf/2612.47711v1)

**作者:** Panjun Liu `[一作]` (University of Science and Technology of China), Zhiwei Xiong `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Data-Centric Learning` `Diffusion model` `Video` `Text` `Multimodality` `Benchmark`

尽管标准动态范围（SDR）视频生成已取得显著成功，高动态范围（HDR）视频生成仍在很大程度上未被探索，而将预训练的SDR生成器迁移至HDR领域面临两难困境：在稀缺的HDR数据上直接微调会将内容合成与动态范围扩展相互纠缠，从而破坏生成先验；级联式的SDR到HDR转换流程则存在不可逆的高光截断与时序闪烁问题。为解决上述问题，作者提出一种解耦扩散框架，通过双分支设计将HDR视频生成分解为SDR内容合成与增益图合成两个子任务，在保留原有生成先验的同时实现灵活的动态范围扩展。两种机制支撑该架构：共享潜空间耦合（Shared-Latent Coupling）通过共享早期阶段的潜变量轨迹，强制实现跨分支的时空同步；令牌缓存（Token Cache）则利用增益图的时空稀疏性进行选择性令牌更新，在保持视觉保真度的同时使增益图合成在真实场景中获得2.5倍加速。作者还构建了HDRVid-18K数据集，包含超过18,000对带文本标注的SDR-HDR视频对，以推动后续研究。大量实验表明，该框架在质量与效率上均显著优于基线方法，并能在共享潜空间内无缝迁移至多种视频生成与编辑流程，无需针对特定任务进行优化。

---

## 236. Toward Reliable RAN and Unthrottled LLM Serving for AI-and-RAN

**arXiv ID:** 2612.47705 | [PDF](https://arxiv.org/pdf/2612.47705v1)

**作者:** Hwiju Cho `[一作]` (Korea University), Gyeongsik Yang `[通讯]` (Korea University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文研究了在移动网络环境中，当无线接入网（RAN）物理层处理与大语言模型（LLM）服务共享同一块GPU时，如何同时保障二者性能的难题。这一双重需求极为严苛：物理层处理必须在99.999%的时隙内满足1毫秒的时隙截止时间，同时LLM服务必须实现高吞吐量。作者表明，当前最先进的框架试图通过随物理层负载变化调整流式多处理器（SM）配额来平衡这两个目标，但结果在两方面均告失败——物理层有5.4%至37.9%的时隙错过截止时间，而LLM吞吐量仅达到理想值的0%至68%。作者识别出两个根本原因：一是配额切换开销，切换耗时从毫秒到数秒不等，跨越数千个时隙；二是保护性限流，框架要么让GPU算力闲置，要么暂停LLM以保障物理层截止时间。为解决这两个问题，作者提出了Glare框架，该框架将GPU内存与预创建的SM上下文解耦，并把LLM执行重塑为亚时隙单元，使配额切换能在下一个时隙开始前完成且无需任何重新加载。Glare还利用了一项发现：合适的SM配额可以吸收LLM给物理层带来的减速，并可按每时隙配置配额，从而同时消除闲置SM和LLM暂停。在使用NVIDIA Aerial针对真实工作负载的评估中，Glare实现了99.999%的物理层可靠性，将截止时间违规减少了三个数量级以上，并将LLM吞吐量较最先进方法提升了高达3.85倍。

---

## 237. ByteHand: How Many Bytes Do We Need for 2D Hand Pose Estimation?

**arXiv ID:** 2612.47693 | [PDF](https://arxiv.org/pdf/2612.47693v1)

**作者:** Daniel Sungho Jung `[一作]` (Seoul National University), Kyoung Mu Lee `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Computational Efficiency` `Convolutional Neural Network` `Image`

本文研究了在资源受限的可穿戴设备（如智能眼镜）上，单个视觉任务可用存储空间极为有限的情况下，从一张64×64的RGB手部图像进行二维手部姿态估计究竟需要多少字节。作者指出，虽然紧凑的网络能够减少可学习参数的数量，但解码权重和执行一次预测所需的空间本身就可能占据小模型存储预算中相当大的一部分。他们提出的方法ByteHand在代码与权重共享的存储预算下预测21个关节点的位置，其高效性来自以下设计：通过循环相关（circular correlation）在旋转和翻转之间复用每个外观滤波器、对各手指分别进行评分，以及在局部骨骼坐标系下对关节位置进行细化。在FreiHAND数据集上采用PCK@0.1（即定位误差在裁剪图像宽度10%以内的关节点比例）进行评估，ByteHand仅用1,017字节即达到33.07%的准确率，用16,374字节达到55.44%的准确率，从而揭示了存储预算与姿态估计精度之间的权衡关系。

---

## 238. SpatialStream: Internal Structure-Guided Adaptive Spatial Injection for Vision-Language Models

**arXiv ID:** 2612.47836 | [PDF](https://arxiv.org/pdf/2612.47836v1)

**作者:** Wanying Wang `[一作]` (Shanghai Key Laboratory of Computer Software Evaluating and Testing, Shanghai Development Center of Computer Software Technology), Yaxin Peng `[通讯]` (Shanghai University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Text` `Multimodality`

大型视觉-语言模型（VLMs）在多模态理解方面取得了显著进展，但在空间推理任务上仍表现不佳。以往提升空间能力的方法依赖于通过外部融合或人工选择层注入的方式，经验性地将三维基础模型的表征整合进来，却忽视了VLMs与三维基础模型内部的结构特性——正是这些特性决定了空间信息在何处需要、应注入何种几何表征。受人类视觉处理双流假说的启发，作者研究了VLMs在处理视觉语义任务与空间推理任务时内部机制的本质差异，并通过注意力分析和表征干预识别出一种根本性的结构缺陷：当前的VLMs缺乏稳定的空间处理内部通路。为解决这一问题，作者提出了SpatialStream——一种由内部结构引导的自适应空间注入框架。该框架首先利用梯度信息引导的结构化重要性度量定位VLMs内部的空间需求结构，并通过拓扑一致性分析验证这些结构对应于空间处理的不稳定区域；随后在三维基础模型中识别出拓扑稳定且几何信息丰富的多层次表征；最后将这些几何表征有针对性地注入到已定位的空间缺陷区域，从而建立内部空间处理通路。大量实验表明，SpatialStream在保持VLMs通用多模态性能的同时，显著提升了其空间推理能力。

---

## 239. Meet-in-the-Middle Preimage and Key-Recovery Attacks on AES

**arXiv ID:** 2612.47703 | [PDF](https://arxiv.org/pdf/2612.47703v1)

**作者:** Lingyue Qin `[一作]` (Tsinghua University), Xiaoyang Dong `[通讯]` (Tsinghua University)

**关键词:** `Cryptography and Security` `Safty and Privacy`

本文针对AES和Rijndael-256-256提出了中间相遇（meet-in-the-middle）原像攻击与单密钥恢复攻击，其构造方法融合了多轮双射初始结构、非线性Red关系、零Blue或等输入相消以及显式的猜测—确定式枚举。在AES哈希模式方面，攻击可在2^120.4的复杂度下覆盖完整的12轮AES-192；在Davies-Meyer和Matyas-Meyer-Oseas模式下，借助一张容量为2^72项的辅助表，可在2^120.6的复杂度下覆盖完整的14轮AES-256；此外还可在2^120.4的复杂度下攻击9轮AES-128，并给出了复杂度更低的攻击，包括11轮和10轮AES-256（分别为2^112.5（内存2^96）、2^113.3（内存2^80）和2^104.8（内存2^88））以及10轮AES-192（2^112.5）。在AES单密钥恢复方面，作者攻击了13轮AES-256（码本复杂度度量下为2^251.7，已知明文度量下为2^251.8，以分组计为2^205.6）、12轮AES-256（2^249.3）和10轮AES-192（2^186.1），并报告了轮数更少情形下的复杂度权衡结果。对于Rijndael-256-256，攻击针对Davies-Meyer、Matyas-Meyer-Oseas和Miyaguchi-Preneel模式下的11轮哈希（复杂度2^249.2，表容量2^64项）和10轮哈希（复杂度2^241.3，表容量2^112项）。

---

## 240. VTETree: Mitigating Tool Unawareness of VLM-Based Agents via Visual-Centric Tool-Evidence Tree

**arXiv ID:** 2612.47801 | [PDF](https://arxiv.org/pdf/2612.47801v1)

**作者:** Yuran Xiang `[一作]` (Peking University), Zhi-Hong Deng `[通讯]` (Peking University)

**关键词:** `Artificial Intelligence` `Optimization` `Transformer` `Agentic AI` `Vision Language Model` `Image` `Multimodality` `Benchmark`

冻结的视觉-语言模型（VLMs）在作为配备视觉工具的智能体时往往表现不可靠，原因在于两种形式的工具无知性：工具偏好无知性，即智能体盲目套用固定的标签集合；以及工具协作无知性，即它无法组合出有效的多工具策略。这些失败模式被归因于串行工具调用智能体的顺序性本质，促使作者将工具生成的视觉证据组织为树状结构。他们提出了 VTETree，这是一个无需训练、零样本的框架，通过构建以视觉为中心的工具-证据树来组织工具生成的视觉证据并实现基于证据的分支决策，其宏观层面由树规划器（Tree Planner）支撑，微观层面则由并行执行器（Parallel Executor）负责工具层面的操作探索。在一系列视觉感知与推理基准测试中，VTETree 始终优于串行视觉智能体，即便使用 7B 规模的 VLMs 仍保持有效，作者认为这印证了该框架在架构上的稳健性。

---

## 241. Raster-Free View Synthesis with Point-Anchored Geometric Embeddings

**arXiv ID:** 2612.47825 | [PDF](https://arxiv.org/pdf/2612.47825v1)

**作者:** Daeyeon Kim `[一作]` (POSTECH), Sunghyun Cho `[通讯]` (POSTECH)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Data Synthesis` `Pose Estimation` `Depth Estimation` `Transformer` `Image`

几何基础模型（如VGGT）能够在单次前向传播中从多视角图像估计相机位姿与深度，近期的前馈式新视角合成方法便在此几何基础上将其光栅化到目标视角，但 inevitably 不完美的估计几何在光栅化时会产生可见伪影，例如重叠的副本。为解决这一问题，本文提出了RaViS——一种免光栅化的视角合成模型，它使用Transformer来合成目标视角，仅利用估计几何来引导图像块（patch）之间的注意力，而不对其进行光栅化。其关键机制是一种点锚定的几何嵌入，将每个图像块置于其估计的三维点处，从而使块间注意力取决于它们的相对三维位置与相机旋转；由于几何误差永远不会以结构性伪影的形式被复制到图像中，该模型避免了重叠副本与空洞。此外，合成Transformer还接入了几何基础模型在几何估计过程中已计算出的隐特征，以注入三维结构与语义信息。仅使用几何基础模型估计的相机位姿，RaViS在RealEstate10K和DL3DV上以及零样本泛化能力方面均优于以往的前馈式方法，并且在RealEstate10K上甚至超越了能够获取真实相机位姿的同规模基线方法。

---

## 242. RVWNet: Range-View Wavelet Networks for LiDAR Semantic Segmentation

**arXiv ID:** 2612.47798 | [PDF](https://arxiv.org/pdf/2612.47798v1)

**作者:** Guoping Wang `[一作]` (Chengdu University of Information Technology), Wenyi Ge `[通讯]` (Chengdu University of Information Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Autonomous Driving` `Point Cloud` `Image`

为应对由无序三维点云投影所生成的距离图像中固有的观测覆盖不均匀与轴向拓扑差异等挑战，本文提出了RVWNet——一种利用距离图像观测与空间结构的语义分割框架。该方法引入了三项关键机制：显式占据编码，用于表征各个距离图像单元的观测有效性，并为特征传播提供观测支撑约束；掩码感知小波细化机制，依据局部有效观测的比例自适应地调节小波子带更新，并对残差注入位置加以约束，从而提升局部特征更新的可靠性；以及各向异性小波上下文模块，使多尺度上下文聚合与扫描拓扑相对齐，以增强跨尺度特征交互。作者报告称，RVWNet在SemanticKITTI验证集上取得了70.4%的mIoU，在nuScenes验证集上取得了78.3%的mIoU，相较于现有最先进方法展现出具有竞争力的性能。

---

## 243. Heterogeneous Joint Detection for Uplink NOMA with Coexisting Semantic and Bit Users

**arXiv ID:** 2612.47796 | [PDF](https://arxiv.org/pdf/2612.47796v1)

**作者:** Mingkai Xu `[一作]` (Shanghai Jiao Tong University), Ping Zhang `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Information Theory` `Optimization` `Representation Learning` `Transformer` `Multimodality` `Sequential`

随着语义通信作为面向6G的原生人工智能范式逐渐兴起，语义用户（SU）与比特用户（BU）的共存被视为一个关键的过渡阶段。现有的非正交多址接入（NOMA）方案主要依赖串行干扰消除（SIC），存在时延高和误差传播的问题，尤其在从离散数字符号中解耦连续语义特征时更为突出。为解决这些局限，作者提出了异构联合NOMA（HJ-NOMA），这是一种上行链路框架，旨在加性高斯白噪声信道和衰落信道两种条件下均能支持BU与SU的共存。HJ-NOMA通过基于深度学习的并行检测网络实现，无需借助SIC即可完成可靠的语义恢复和准确的符号检测。具体而言，该网络首先由双流预处理器提取各自模态的特征，随后采用基于视觉Transformer（ViT）的主干网络进行协同干扰抑制；异构符号对齐模块（HSAM）通过将压缩的符号特征投影回时域来恢复符号的时序结构，从而为BU实现可靠的逐符号解调。检测网络还进一步由物理一致性目标驱动，该目标以可微分的方式引入SIC约束，从而将两个用户的优化耦合起来。仿真结果表明，在不同信道和带宽场景下，HJ-NOMA均显著优于多种同构和异构多用户方案，有效突破了异构NOMA在鲁棒性和泛化能力方面的瓶颈。

---

## 244. Entity-Centric Exploration through Latent Dynamics for Visual Reinforcement Learning

**arXiv ID:** 2612.47771 | [PDF](https://arxiv.org/pdf/2612.47771v1)

**作者:** Carl Qi `[一作]` (The University of Texas at Austin), Amy Zhang `[通讯]` (The University of Texas at Austin)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Representation Learning` `Robotic Intelligence` `Reinforcement Learning` `World Model` `Image`

在强化学习中，面向长时程任务且具有高维视觉输入的探索问题仍然具有挑战性，其中重要的结构往往存在于实体及其交互层面，而非原始像素或完整状态之中。本文研究了如何在视觉观测下利用实体结构来提升探索效率，通过信息增益在动力学预测误差与基于计数的探索之间建立了理论联系，从而表明利用实体结构能够降低探索复杂度。基于此动机，作者提出了ECLAIR——一种以实体为中心的探索方法，它在线学习无监督的实体中心表征，并采用潜在动力学模型来估计实体层面的新颖性，使得实体抽象能够随着智能体不断遇到新状态而持续改进。作者在具有挑战性的稀疏奖励视觉强化学习任务上对ECLAIR进行了评估，结果表明，在基于技能的导航、动态控制以及机器人操作等任务中，其探索效率均优于以往的探索基线方法。

---

## 245. MixTom: Observability-Guided Non-Intrusive Identification of Malicious Nodes in Mixnets

**arXiv ID:** 2612.47776 | [PDF](https://arxiv.org/pdf/2612.47776v1)

**作者:** Chao Wu `[一作]` (Beijing Institute of Technology), Tian Song `[通讯]` (Beijing Institute of Technology)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Graph`

混合网络（Mixnet）为通信提供了强匿名性，但同时也阻碍了对恶意转发行为的溯源归因，而现有的检测方法要么为追求准确性而牺牲了协议的非侵入性，要么缺乏有原则的探测路径构造方法，也无法在异构攻击下实现稳健的推断。为解决上述问题，本文提出了MixTom——一个通过跨路径观测来识别混合网络中恶意节点的非侵入式框架。该框架首先刻画了分层混合网络的可观测性，推导出从路径级测量中可获取的最大信息量，进而设计了最小信息保留策略，以有限的开销构造高效的探测集合。在归因方面，MixTom引入了自适应的节点级与链路级推断机制，通过不同粒度上的传输成功率来量化转发性能，将推断出的性能与一个与具体攻击类型无关的统一阈值进行比较，并自适应地执行节点级或链路级归因，无需针对特定攻击进行参数调优。在多种单一攻击与混合攻击场景下的实验表明，MixTom的检测率相较于最先进的非侵入式基线方法提升了10至40个百分点。额外的实验验证了其对良性网络噪声的鲁棒性，显示了所提出的探测策略相对于随机探测的优势，并表明即使探测路径被随机选择，该自适应推断框架仍然有效。

---

## 246. DrTab: Adapting Tabular Foundation Models for General, Industrial, and Scientific Applications via Diagnosis, Revision, and Re-reading

**arXiv ID:** 2612.47794 | [PDF](https://arxiv.org/pdf/2612.47794v1)

**作者:** Boxiao Wang `[一作]`, Zhifeng Gao `[通讯]`

**关键词:** `Machine Learning` `Classification` `Optimization` `Domain Adaptation` `Meta Learning` `Drug Discovery` `Transformer` `Supervised Fine-Tuning` `Tabular` `Biomedical Data` `Benchmark`

科研与工业界的研发团队常常面临实验数据有限、且缺乏为每个新任务单独开发预测模型的资源这一问题，由此引出一个疑问：单一的表格基础模型（TFM）能否仅依据训练表就判断是否需要通过上下文学习进行适配以及适配到何种程度。一个关键挑战在于，标签噪声会从相反方向影响梯度——标签具有双重作用，既是其所在行的预测目标，又是其他行的上下文信息——从而使适配收益的估计产生偏差，而在推理阶段排除验证行又会减少可用的上下文。为解决这一问题，作者提出了DrTab，一种基于冻结主干的任务时适配方法，其过程包含三个阶段：盲态诊断在未参与引导某次更新的行上评估该更新并生成证据分数；证据引导的修订利用该分数选择停止点或保留冻结模型；共识重读则利用完整训练表作为上下文，对选出的低秩适配器的预测进行融合。作者在一定正则性条件和上下文稳定性假设下推导出了全上下文部署收益的下界，并证明了在所评估候选步骤中步数选择的近似最优性。在涵盖五种TFM主干的94个通用表格基准测试中，DrTab在所有主干的TabArena-v0.1全部四个排行榜上均提升了Elo分数和排名，平均表现优于相匹配的微调基线；在145个数据划分上，证据分数与测试收益的Spearman相关系数在TabICLv2上为0.65，在TabSwift上为0.71。在使用领域表示对六个工业与科学领域的39项任务进行的评估中，DrTab在闭环反应优化和MoleculeNet两个基准上，于具备完整任务覆盖的方法中取得了最优的平均排名。

---

## 247. Moonward: Toward a Versatile Foundation Model for Understanding the Moon's Surface

**arXiv ID:** 2612.47857 | [PDF](https://arxiv.org/pdf/2612.47857v1)

**作者:** Fang Xu `[一作]` (Wuhan University), Gui-Song Xia `[通讯]` (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Object Detection` `Segmentation` `Representation Learning` `Data-Centric Learning` `Depth Estimation` `Anomaly Detection` `Transformer` `Auto Encoder` `Contrastive Learning` `Image` `Multimodality` `Benchmark`

为应对遥感数据月球表面解译所面临的挑战——均质纹理以及尺度跨越多个数量级的地质构造在多分辨率影像中可能呈现出相似的形态特征——本工作提出了一个通用的基础模型框架Moonward。该方法包含三个关键组成部分：Moonward-Pretrain，一个大规模预训练数据集，包含约329万个样本，取自光学影像、地形高程数据和雷达后向散射测量数据，分辨率涵盖亚米级至百米级；Moonward-FM，一个基础模型，其显式地将空间分辨率作为元数据纳入以调控视觉编码过程，并采用地质感知掩码策略，利用稀疏地质构造同时作为上下文线索和重建目标，以缓解重建过程对均质纹理的偏向；以及Moonward-Bench，一个包含12个下游数据集的综合基准，支持跨多种传感器、空间尺度、预测粒度和解译目标的标准化评估。与具有代表性的地球和行星基础模型的对比结果表明，Moonward-FM在多种下游任务中均取得了优异性能，能够提供通用表征以支撑月球科学与工程应用。

---

## 248. A Stitch in Time: Can Small Models Catch LLM Agent Errors Before They Become Failures?

**arXiv ID:** 2612.47830 | [PDF](https://arxiv.org/pdf/2612.47830v1)

**作者:** Payal Fofadiya `[一作]`, Sunil Tiwari `[通讯]`

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Classification` `Data-Centric Learning` `Computational Efficiency` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

工具使用型语言模型智能体常常失败，原因是单一的早期失误会传导至后续所有步骤；本工作考察一个仅阅读智能体自身轨迹的小模型能否在此失误演变为失败之前将其识别出来。为支持该研究，作者构建了 AgentSlips——一个包含 12,000 条模拟工具智能体回合的数据集，覆盖四个领域、九类注入错误以及涌现式结果，并提出 STITCH：一个规模不足百万参数的因果 Transformer，可在每个候选动作执行前对其进行打分，并由四种算法支撑：面向未见工具的架构无关编码、仅用成功运行进行校准且具备保证误报率的共形告警阈值、与特征模型的后期融合，以及向真实轨迹的迁移。STITCH 能在动作执行前检测错误动作，AUROC 达 0.975，融合后升至 0.982；架构无关编码使留出领域的 AUROC 最多提升 0.20；在闭环中依据告警采取行动可将任务成功率从 64.1% 提高到 77.6%。在两个真实智能体失败的公开基准上，用几十条轨迹训练的小检测器在 Who&When 的算法生成日志中有 39.9% 能定位到决定性步骤，而零样本 GPT-4o 最多为 16.6%；在 TRAIL 的 GAIA 轨迹上，其定位与类别的联合准确率为 0.211，优于 Gemini-2.5-Pro 的 0.183。然而，前沿模型在指出责任智能体与错误类别方面仍更胜一筹，且在模拟错误上的预训练无法迁移到真实轨迹，在真实数据折上训练的特征模型是更优选择。模拟器、数据、模型与代码均已开源。

---

## 249. Beyond Model Selection: Collaborative Metacontrol for Cost-Efficient Coding Agents

**arXiv ID:** 2612.47866 | [PDF](https://arxiv.org/pdf/2612.47866v1)

**作者:** KaChun Mok `[一作]` (Hong Kong University of Science and Technology), Binhang Yuan `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Computational Efficiency` `Meta Learning` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文研究了两个编码智能体能否通过协作来决定何时移交控制权、彼此之间传递何种信息以及如何分配剩余工作，从而降低推理成本。作者提出了CATOM协议，在该协议中，当前活跃的智能体利用其冻结模型来选择任务动作与协调动作：由低成本智能体负责探查任务并判断何时需要交接，而高成本智能体则可以直接执行、委派工作，并指明其结果是否需要复核。在Terminal-Bench 2.1和SWE-rebench上，作者对三组模型配对构成的四种配置进行了评估，结果显示，相对于单独使用高成本模型，CATOM将估算的模型调用成本降低了33.7%–79.6%。在观察到的解决率方面，三种设置下有所上升，一种设置下持平，四种设置下下降了0.9–7.9个百分点。在期望成本相同的条件下，CATOM在八种设置中的七种上比同族基线的最优任务无关混合策略高出1.17–2.86个百分点，仅在剩余的一种设置中低1.23个百分点。在一项具体对比中，使用GPT-6 Luna（medium）与GPT-6.1 Sol（xhigh）时，完整的CATOM相比仅传递执行证据的移交方式，在Terminal-Bench上将解决率提高了4.5个百分点，在SWE-rebench上提高了6.3个百分点，成本在前者上降低了18.9%，但在后者上上升了11.1%。

---

## 250. CREST: Self-Evolving LLMs via Reference-Solution-Free Optimization Environments

**arXiv ID:** 2612.47817 | [PDF](https://arxiv.org/pdf/2612.47817v1)

**作者:** Kevin Phuong `[一作]` `[通讯]` (Meta), Kevin Phuong (Meta)

**关键词:** `Machine Learning` `Optimization` `AI Code Assistant` `Data-Centric Learning` `Meta Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Benchmark`

该论文聚焦于语言模型递归自我改进中如何提供可靠反馈这一难题：当验证过程依赖标准答案时，模型自行生成训练题目就会被局限在其已知解法范围之内。作者提出了 CREST（连续无参考环境自训练）框架，在该框架中，模型同时充当出题者来撰写每道题目、给出一个可行的基线解，并编写一个可执行的验证器来检查约束条件并对候选解进行评分，从而无需更强的教师模型、参考解答或外部文档语料。在其第一种实例化方案 CREST-Frozen 中，出题者保持固定，而求解器通过强化学习来学习击败自行生成的基线，从而把自身的发现逐步转化为更难的目标。实验表明，CREST-Frozen 在外部优化与代码生成基准上提升了 Qwen3-8B 的表现，使 AlgoTune 上的加速比超过 Qwen3-Coder-30B-A3B-Instruct，在 KernelBench-40 上有效的 CUDA 核函数生成数量提升至原来的三倍以上，并迁移到 APPS 和 LiveCodeBench 上的离散通过/失败式代码任务，取得 7.4 个百分点的提升；相比之下，在人工编写的 APPS 题目上进行强化学习反而使所测试的其他所有基准都退化到低于基座模型的水平。受控消融实验显示，去掉参考解答可使有效训练任务数量增加至 2.8 倍，而仅对严格优于基线的结果给予奖励可避免在未设阈值的组相对奖励下于隐藏优化任务上出现的性能退化。作者将 CREST 定位为一条切实可行的、无需教师且无需参考解答的路径，可在不依赖外部训练语料的情况下扩展自训练。

---

## 251. T-Audio: An Audio Large Language Model with Enhanced Tool Use

**arXiv ID:** 2612.47781 | [PDF](https://arxiv.org/pdf/2612.47781v1)

**作者:** Yilin Chen `[一作]`, Xiaodong He `[通讯]`

**关键词:** `Computation and Language` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text` `Audio` `Multimodality` `Benchmark`

在真实环境中实现音频大语言模型的可靠工具调用仍然是一项挑战，因为模型需要理解来自不同说话人、方言和声学条件的语音请求，同时适应不同的工具模式、遵循上下文相关的规则并对执行反馈作出响应。为此，本文提出了T-Audio，一种音频大语言模型，可直接从语音和上下文信息生成结构化工具调用与自然语言响应，无需中间转录环节；该模型基于Qwen3-Omni-30B-A3B微调而成，训练数据包含40.5万条音频-文本及纯文本样本，聚焦于中文语音交互，其训练数据混合了开源数据集、真实用户交互数据以及由设备规格生成的合成样本。为提升泛化能力，训练过程中对工具模式进行了多样化变换，构建了仅改变单条规则即导致所需动作发生变化的成对样本，并模拟了带执行反馈的多步交互；同时，语音输入既包含原始用户录音，也涵盖多种声学条件下的合成语音。在一个包含12,062条语音请求的内部基准测试（涵盖智能家居、车载助手和移动应用）上，T-Audio取得了93.75%的总体准确率，比最强的商业语音基线高出5.25个百分点，在方言请求和多指令请求上提升尤为显著。在公开基准测试中，T-Audio在12项工具调用任务中的5项上于所评测的开源权重模型中排名第一，并在含噪中文语音上取得了最低的字符错误率（4.86%）。与级联的ASR-LLM流水线相比，T-Audio在吞吐量相当的情况下，将并发工具调用请求的首token生成时间中位数最多降低了44.6%，端到端延迟中位数最多降低了20.5%。

---

## 252. ENCORE: Training-Free Few-Step Diffusion Sampling with Terminal Moment Correction

**arXiv ID:** 2612.47778 | [PDF](https://arxiv.org/pdf/2612.47778v1)

**作者:** Jinwoo Jung `[一作]` (Hanyang University), Defang Chen `[通讯]` (University of California, Berkeley)

**关键词:** `Machine Learning` `Generation` `Computational Efficiency` `Optimization` `Diffusion model` `Ordinary Differential Equation` `Image` `Audio`

扩散模型在视觉与音频生成任务中取得了当前最优的生成质量，但需要对昂贵的去噪网络进行多次评估，而大幅减少采样步数会严重损害样本质量。现有方法要么设计快速的常微分方程（ODE）求解器，要么依赖额外训练的网络进行事后精修。作者表明，即便采用优化后的 ODE 求解器，少步生成仍会在两种分布意义上系统性地偏离多步生成：各频段的功率损失以及特征空间中的均值偏移。由于二者都是分布层面的属性，无法沿单条采样轨迹精确测量或校正——单个样本的巨大方差会掩盖整体均值偏移并使频率测量失真。为解决这一问题，本文提出 ENCORE，一种无需训练的事后校正方法，它复用连续去噪步输出之间的差异（这些差异通常被采样器丢弃），且不需要额外的网络评估。在“先频谱后均值”（S2M）流程中，ENCORE 首先通过幅值缩放补偿各频段的功率损失，随后基于这些差异做岭回归，在预训练特征空间中对样本中心重新对齐。由于在采样完成后运行，ENCORE 即插即用，并能在采样器层面优化的基础上进一步提升效果。在像素空间、图像隐空间与音频隐空间扩散模型上的评估表明，ENCORE 能以可忽略的额外开销提升样本质量。

---

## 253. Computational Design of Visuotactile Lattices

**arXiv ID:** 2612.47772 | [PDF](https://arxiv.org/pdf/2612.47772v1)

**作者:** Zhiyong He `[一作]` (University of Utah), Yin Yang `[通讯]` (University of Utah)

**关键词:** `Graphics` `Optimization` `Robotic Intelligence` `Image` `Video` `Physics Related`

高性能触觉感知与低成本制造之间的兼顾仍然是一个难题：电学与磁性传感器成本低廉，但往往力感知能力有限或易受干扰；基于视觉的传感器虽能从变形凝胶或"皮肤"中恢复丰富的接触力信息，却要求对软层和光学器件进行精密而昂贵的加工。本文提出了一种用于视觉触觉晶格计算设计的系统——该晶格可一体式3D打印成型，无需嵌入电子元件、磁体或特殊工艺即可实现精确的力感知——其设计基于以下观察：晶格能将微小的杆件应变转化为足以被普通相机追踪的运动，且由于每个节点球的运动源于众多变形杆件的共同作用，局部打印误差的影响被削弱，因而低成本打印机即可满足要求。由于接触力只能通过整个晶格的变形传递至相机，晶格几何构型决定了力恢复的精度；为高效探索这一设计空间，作者将杆件建模为可承受大转动的大变形铁摩辛柯（Timoshenko）梁，并将每个实体节点凝聚为保留其球体运动的超单元。在该仿真器的基础上，逆向求解器采用稀疏高斯-牛顿法从观测到的球体运动中恢复各节点的接触力，优化器则通过拓扑优化定制晶格几何构型，以最小化恢复力误差或实现给定的运动目标，同时选择相机在给定场景中能够可靠追踪的球体颜色。实验表明，该仿真器与网格收敛的实体有限元模型结果一致，逆向求解器在仿真晶格和打印晶格上均能可靠地恢复接触力，且优化得到的设计对测量噪声更具鲁棒性或能成功实现预设运动。

---

## 254. Scaling by Stacking: From Repository History to ML System Design Tasks

**arXiv ID:** 2612.47838 | [PDF](https://arxiv.org/pdf/2612.47838v1)

**作者:** Yuqi Mai `[一作]` (Cornell University), Yanqi Zhang `[通讯]` (Microsoft Research)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文针对超越局部补丁的功能实现类任务对编码智能体进行基准评测这一难题，提出了一种可扩展的方法，利用代码仓库的历史记录作为丰富的任务候选来源。作者构建了两条智能体流水线：FIRE 从分散在各拉取请求中的变更中重建出连贯的功能，并将相关功能组合成功能栈以供联合实现；FAST 则将历史实现转化为可执行任务，在不规定内部设计选择的前提下评估功能正确性与性能。将 FIRE 应用于三个机器学习系统（vLLM、SGLang 和 DeepSpeed）后，他们识别出 1,943 个功能以及 711 个额外的功能栈候选，并最终构建了 EvoStackBench 基准，其中包含 186 个功能任务和 33 个功能栈任务。在六种配置下的评测结果表明，配备 GPT-6.1 Sol 的 Copilot 取得了最高的功能任务平均分，但也仅为 49.42%；而功能栈显著提升了任务难度：GPT-6.1 Sol 在单独实现各个组成功能时得分为 43.22%，但在联合实现这些功能时得分降至 16.34%，这表明该功能栈机制生成了难度明显更高的任务，能够更好地刻画真实世界功能开发的复杂性。

---

## 255. Enhancing Trustworthiness of Fine-Tuned LLMs via Regularized Subset Selection

**arXiv ID:** 2612.47773 | [PDF](https://arxiv.org/pdf/2612.47773v1)

**作者:** Kumar Shubham `[一作]` (Indian Institute of Science), Prathosh A. P `[通讯]`

**关键词:** `Computation and Language` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

对大语言模型进行有监督微调虽能降低困惑度，却可能因训练数据中特定短语或模式的影响而诱发不真实、带偏见或不安全内容，从而损害模型的可信度。针对这一问题，作者提出了一种面向微调后模型的两阶段、计算高效的修复方法，无需昂贵的重新训练或新的数据收集。第一阶段识别出导致可信度指标（如真实性、刻板偏见和机器伦理）失效的训练样本，并采用基于行列式点过程（DPP）的正则化方法从中筛选出一个规模小且具有多样性的子集。第二阶段在邻近Bregman响应函数（PBRF）框架下，通过梯度上升更新对模型进行修复，在提升可信度的同时，以保持以困惑度衡量的下游任务性能。在多种不同规模大语言模型上的评估表明，该方法可将可信度指标提升最高达21%，而对困惑度的影响极小（不超过1%），使其成为替代数小时重新训练的实用模型修复方案。

---

## 256. Learning Restless Matchings: Dynamic-Oracle Regret and Efficient Approximation

**arXiv ID:** 2612.47885 | [PDF](https://arxiv.org/pdf/2612.47885v1)

**作者:** Bhaskar Krishnamachari `[一作]` (University of Southern California), Mevan Wijewardena `[通讯]` (University of Southern California)

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency` `Graph` `Sequential`

本文提出了循环覆盖匹配（Cyclic-Cover Match，CCM）方法，用于学习将用户分配到其独立马尔可夫状态在未被观测时仍在演化的信道。CCM 反复进行覆盖所有边的匹配，估计这些信道的转移规律，并利用估计结果规划未来的分配。作者将 CCM 与一个已知真实转移规律、且仅能观测其所选边的最优调度器进行比较。在一致正性与压缩条件下，采用精确规划的 CCM 在 T 个时隙上的期望遗憾以 Õ(T^{2/3}) 为界，且对图规模具有多项式级别的统计依赖性。为保证计算可行性，作者还提出了将 CCM 与平衡定价匹配（Balanced-Price Matching，BPM）相结合的学习器，该学习器为每条边的两个端点定价；对于保持自身状态或以固定分布重新抽取状态的一致正链，该学习器的期望收益至少为动态最优值的三分之一减去 Õ(T^{2/3})，其规划时间为图规模、输入精度、log T 以及数值混合参数 (1−ρ)^{-1} 的多项式。本文进一步表明，持续重抽刻画了具有单调可分离性的正有限状态马尔可夫链。在一个含 24 条边的异质性实例上，CCM-BPM 取得了有限时域线性规划上界的 76.8%，而在同一实例上，拟合的短视调度每时隙多获得 0.125 次成功。

---

## 257. What Must an Agent Know Before Switching Tools? Certified Recovery after Partial Batch Execution

**arXiv ID:** 2612.47799 | [PDF](https://arxiv.org/pdf/2612.47799v1)

**作者:** Jiapeng Li `[一作]` `[通讯]` (Microsoft), Jiapeng Li (Microsoft)

**关键词:** `Software Engineering` `Optimization` `Computational Efficiency` `Safty and Privacy` `AI Code Assistant` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文研究的是安全跨工具恢复问题：当智能体的批量工具调用在部分执行后超时、且原始端点已不可用时，智能体需要在可能于去重范围、粒度和副作用上各不相同的替代工具之间重新规划。目标是刻画精确的观测条件与契约要求，以确保在与故障后证据相一致的所有历史上，每个被授权的效应在每个前缀上至多发生一次、并在终止时恰好发生一次。作者证明了一个逐效应投影的充要条件判据，表明固定写计划的有效性仅通过二元组 (L(B), H(B))——即信念集 B 中所有可能世界的交集与并集——来依赖 B，这意味着安全恢复无需识别确切的故障历史；叶节点写搜索将规模为 2^(2^|E|) 的周围信念格坍缩至多 3^|E| 个二元组，同时消除了每条边 O(|B|) 次的世界模拟开销，不过在混合 (U, G) 契约下，两两相容性并不能推出群体可恢复性。作者将其合成器（ATOS-K0）与一个零共享代码的策略树验证器以及有界反驳 DAG 验证器相配合，并置于契约条件化的 SQLite WAL 运行时之中。在黑盒探测、原生 git update-ref 基准测试、288 单元格网格、120 个封版任务族，以及覆盖 24 个案例的 291 次真实 LLM 调用（gpt-5.3-codex、grok-4.7）中，ATOS-K0 对可解实例的认证率达 100%、重复率为 0%，较具备守卫感知的早停基线提升 +8.3%（95% 置信区间：[4.2%, 13.3%]），在 n=8 时运行速度快 11.4 倍，并表明 (U, G) 归一化贡献了 LLM 开环增益中的 +14.6%（95% 置信区间：[5.2%, 25.0%]）。

---

## 258. Decoding Trajectory Forgetting: Continual Reinforcement Learning for Diffusion Large Language Models via Trajectory Alignment

**arXiv ID:** 2612.47884 | [PDF](https://arxiv.org/pdf/2612.47884v1)

**作者:** Yan Jiang `[一作]` (University of Queensland), Zi Huang `[通讯]` (University of Queensland)

**关键词:** `Machine Learning` `Domain Adaptation` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Diffusion model` `Text` `Benchmark`

扩散式大语言模型（dLLMs）在固定块大小的单领域场景下能够实现高效的基于块的生成，但将这一方法扩展到多领域场景面临挑战，因为不同领域偏好不同的块大小，且没有单一块大小能在所有领域上均取得最佳效果。现有的自适应块大小方法依赖于与预定义词元或换行符绑定的启发式规则，这些规则依赖外部规则和特定提示的线索，而非使dLLMs学会自适应地选择块大小以实现跨领域泛化。为解决这一问题，作者提出了HiBlock——一个基于群体相对策略优化（GRPO）构建的层次化块大小策略学习框架，它将块大小选择分解为高层策略（选择块大小动作）和低层策略（在该块大小下生成回复），从而将块大小从固定超参数转变为可学习的动作。在后训练阶段，HiBlock在GRPO的多次采样中探索多样化的块大小动作；在推理阶段，学习到的策略会先为每个输入任务选择合适的块大小，再进行生成。在13个基准测试上的实验证明了HiBlock在dLLM跨领域泛化方面的有效性。

---

## 259. From Static Knowledge to Adaptive Decisions: Knowledge-Augmented LLM Decision-Making in StarCraft II

**arXiv ID:** 2612.47877 | [PDF](https://arxiv.org/pdf/2612.47877v1)

**作者:** Senhao Yang `[一作]` (Institute of Automation, Chinese Academy of Sciences), Bo Xu `[通讯]` (Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Retrieval` `Representation Learning` `Graph Neural Network` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Graph`

现有的大语言模型（LLM）智能体知识增强方法通常检索相关的静态领域知识，但仅靠检索相关性并未指明这些知识应如何服务于变化环境中的不同决策任务。为解决这一问题，作者提出了K2DAgent（知识到决策，Knowledge-to-Decision）框架，该框架将领域事实表示为知识图谱，并将决策过程分解为互补的角色，每个角色都为任务特定的知识注入提供了显式接口。每个角色根据当前观测和候选任务，从固定的图谱中选择相关的关系及其对应的自然语言描述，从而将稳定的领域事实与不断变化的决策需求连接起来。在《星际争霸II》中的实验表明，该方法在多种语言模型上均提升了解决策性能，并在不同难度级别以及受控种族与对手种族的组合上展现出良好的泛化能力。在同一决策框架内进行的对比验证了静态知识增强的有效性，而角色移除和知识替换的消融实验揭示了各决策任务及其知识输入的独立贡献。在知识增强轨迹上进行监督微调进一步提升了小语言模型在该框架下的决策能力，且K2DAgent在与现有基于LLM的《星际争霸II》智能体的直接对战中仍保持竞争力。

---

## 260. NEBULA: A Spherical Representation for Panoramic Depth Estimation

**arXiv ID:** 2612.47882 | [PDF](https://arxiv.org/pdf/2612.47882v1)

**作者:** Jerome Quenum `[一作]` (Nebius), Michael Gormish `[通讯]` (Nebius)

**关键词:** `Artificial Intelligence` `Depth Estimation` `Convolutional Neural Network` `Image` `Point Cloud`

本文提出了NEBULA，一种面向全景图像的点到点单目深度估计器，它将场景表示为定义在单位球面上的点云，而非畸变的二维等距柱状投影图像。其核心机制是将图像像素提升到斐波那契球面格点上，并直接在球面上逐点预测深度，从而避免了等距柱状投影方法在两极附近受到的严重投影畸变，也免除了处理并协调多个切平面投影视图的需要。一个分层球面槽卷积网络通过在球面邻域上学习的模板卷积捕捉局部几何结构，并借助紧凑的面片划分瓶颈层聚合全局场景上下文。该模型从随机初始化开始训练，仅使用目标数据集并以原生度量深度作为监督信号，无需外部图像、预训练骨干网络或深度教师模型。在Stanford 2D-3D-S、Matterport3D和Structured3D上，与参数量匹配的U-Net和ViT对照模型以及针对各协议的非基础模型全景方法相比，NEBULA在斐波那契域中分别取得0.1404、0.1387和0.0363的AbsRel。作者还通过异方差不负对数似然目标研究了逐点的偶然不确定性，并通过蒙特卡洛dropout研究了认知不确定性，发现在Stanford 2D-3D-S上，仅保留认知不确定性最低的50%的点可将AbsRel从0.1404降至0.1116。

---

## 261. PRISM: Pseudo-label Reliability and Imbalance-Sensitive Modeling for Stream Classification

**arXiv ID:** 2612.47849 | [PDF](https://arxiv.org/pdf/2612.47849v1)

**作者:** Jinhang Liu `[一作]` (Southwest University), Tianzhu Chen `[通讯]` (Southwest University)

**关键词:** `Machine Learning` `Classification` `Data-Centric Learning` `Tabular` `Sequential` `Benchmark`

本文研究了在线二元流分类所面临的挑战：实例到达时可能仅带有少量可观测特征且无标签，尤其在类别不平衡条件下，错误的伪标签会同时损害决策边界与少数类的估计先验比例。作者提出了PRISM——一种在线分类器，它采用统一的可靠性评分来同时调控类别计数更新与模型更新。对于无标签实例，PRISM利用当前可用特征进行预测，在共享坐标上比较近期实例，并沿局部密度递增的路径抵达标签锚点；当推断标签满足可靠性阈值时，该实例即参与类别计数并用于缩放被动攻击式（passive-aggressive）更新的边界，而不可靠实例则被暂存于有界缓冲区中，不改变分类器与计数。在四个以特征缺失和标签稀缺为特点的基准数据流上的实验表明，PRISM的平均F1分数和G均值均优于两种基线方法，在四个数据流上相对于较优基线的绝对提升为：F1分数0.011至0.031，G均值0.024至0.130。

---

## 262. DecoDLM: Decoupled Representations and Minimax Scheduling for Continuous Diffusion Language Models

**arXiv ID:** 2612.47820 | [PDF](https://arxiv.org/pdf/2612.47820v1)

**作者:** Jiawei Jiang `[一作]` (Kunming University of Science and Technology), Zhengtao Yu `[通讯]` (Kunming University of Science and Technology)

**关键词:** `Computation and Language` `Generation` `Representation Learning` `Optimization` `Transformer` `Diffusion model` `Ordinary Differential Equation` `Text`

本文针对连续扩散语言模型中需同时演化连续隐状态并从双向上下文预测离散词元这一难题，提出了DecoDLM，将这两种角色解耦为不同的表示，并在各噪声层级之间协调联合监督。具体而言，DecoDLM维护一个定义高斯扩散空间的低维通道嵌入表，以及一个参数化上下文词元分类器的高维输出嵌入表；在相同的预测词元分布下，计算期望通道嵌入与期望输出嵌入并将其拼接，作为双表自条件化输入。训练时采用变分目标同时优化通道表与预测器，并辅以仅更新预测器的交叉熵损失，从而在保持通道几何结构的同时丰富输出嵌入。由于两个目标共享含噪观测，DecoDLM通过变分下界学习噪声端点，并借助一个极小极大目标自适应地调整内部采样密度——该目标最小化扩散损失与联合词元分类器梯度二者相对二阶矩中的较大者——进而利用该所学密度的均匀时间分位数构成生成网格。在与LangFlow对齐的协议下，在LM1B上，参数量为1.133亿的DecoDLM取得连续时间变分困惑度下界37.34，而LangFlow为44.2；使用确定性ODE采样时，GPT-2 Large生成困惑度降至78.26，使用DDPM祖先采样时为55.28，而LangFlow分别为92.3和59.4。诊断分析进一步表明，所学调度在相对于均匀采样时能同时降低并平衡这两个相对二阶矩，且输出表所获得的词汇结构明显强于通道表。

---

## 263. Stateright-TL: Expressive Temporal Model Checking of Real Software Across Programming Languages

**arXiv ID:** 2612.47874 | [PDF](https://arxiv.org/pdf/2612.47874v1)

**作者:** Scott Moeller `[一作]` (Independent Researcher), Bhaskar Krishnamachari `[通讯]` (University of Southern California)

**关键词:** `Software Engineering`

Stateright-TL 是一款用于在有限、显式建模环境中检验可执行软件组件时序性质的工具，它在 Stateright 模型检验器的基础上扩展出一个统一的显式状态引擎，在弱公平性和强公平性两种条件下均支持 LTL、CTL 与 CTL*。该基于 Rust 实现的引擎原生支持 Rust 模型，并通过 Stateright 前端（Frontends）与用 Go、C、C++、Java、Python 以及 JavaScript/TypeScript 编写的组件相连接，可在多次查询之间复用状态图，并生成可重放的反例。作者给出了状态合并保持公平 CTL* 性质的充分条件。在对 Malachite 共识驱动的一个模型进行检验时，一项后续审计在被视为等价的 592,080 对历史中发现了 468 对不一致的组合；在一项具有同步计时器和弱公平诚实步骤的四验证者有界研究中，两种转发了预投票证书的配置均保证了在第五轮之前作出首次决策，而两种未作该转发的配置则都存在在给定界限内无法作出决策的执行，且已完成的最大 Malachite 配置探索了 1,732,712 个状态。翻译后的串行 LTL 与公平性内核的可靠性（soundness）在 Lean 中得到了证明，并在给定假设下对所选的 CTL 与公平 CTL* 判定过程证明了相应结果，同时一个独立的、经 Lean 验证的 Lasso 后端用于检查所支持的 LTL 查询。在十次软件审计中，共记录了 145 条调查条目，其中 144 条在已有报告中进行了检索；38 条与早期报告相匹配，2 条与后续报告相匹配，另有 104 条在所检索的语料中没有匹配项。

---

## 264. Cross-Modal Mixture for Knowledge Transfer in Spiking Neural Networks

**arXiv ID:** 2612.47881 | [PDF](https://arxiv.org/pdf/2612.47881v1)

**作者:** Sikai Jin `[一作]` (Ningbo University), Jiangbo Qian `[通讯]` (Ningbo University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Knowledge Distillation` `Domain Adaptation` `Spiking Neural Network` `Image` `Multimodality`

脉冲神经网络（SNN）因其事件驱动的特性以及对时空动态的天然建模能力，在事件视觉任务中展现出良好前景，而提升基于事件的SNN识别性能的一种实用途径是将静态RGB数据中的互补知识迁移到事件域。现有的RGB到事件迁移方法主要依赖粗粒度的全局对齐，因而未能充分利用RGB与DVS特征之间细粒度的空间交互；尽管一些方法通过训练策略或辅助优化目标改进了迁移效果，但它们通常对所有时间步的输出采取统一处理。针对这些问题，作者提出了跨模态混合（Cross-Modal Mixture，CM²）框架用于事件识别任务中的知识迁移，该框架在训练阶段实现RGB到事件的知识迁移，并在测试阶段仅需DVS即可完成推理，这与传统多模态融合方式不同。该框架引入了跨模态特征混合（CFM）模块，用于在RGB与DVS表征之间进行区域级的特征重组；同时引入跨模态logit混合（CLM）模块，以可靠的时间步级预测作为监督信号来提升时间一致性，两个模块共同增强了空间互补性与时间鲁棒性。作者在多个RGB到事件的基准数据集上开展了大量实验以验证方法的有效性，但摘要中未给出具体的定量结果或对比细节。

---

## 265. BasisMerge: Continual Merging of Vision-Language-Action Policies with Protected Singular Subspaces

**arXiv ID:** 2612.47872 | [PDF](https://arxiv.org/pdf/2612.47872v1)

**作者:** Weidong Wang `[一作]` (Shanghai Jiao Tong University), Wenzhao Lian `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Transformer` `Vision-Language-Action Model` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文研究了将持续合并源自同一基础模型的多任务视觉-语言-动作（VLA）策略所面临的挑战：每次新的技能更新都可能挤占先前策略所依赖的参数方向，即便是被保留下来的方向，其骨干网络的响应也可能与该动作头训练时所预期的不一致。作者提出了BasisMerge框架，该框架在合并时以累积更新作为参考，而在执行时则以各个独立的源更新作为参考。在合并过程中，BasisMerge保护累积更新的主导左右奇异子空间，并在剩余的秩预算内推导出一个使Frobenius重构误差最小化的兼容残差。对于每个执行分支，源更新的右奇异向量充当输入方向，只要共享响应的加权重构代价低于抑制该响应所需的代价，就予以保留；同时由一个原型路由器根据初始图像和任务指令选择合适的分支。在LIBERO、LIBERO-Plus、RoboTwin 2.0以及真实世界多任务操作上的大量评估表明，BasisMerge能够将各项技能整合为共享的权重更新，同时在各项任务、本体形态和环境中均保持较强的性能。

---

## 266. The Topology and Geometry of Error Floors in Learning: SCNNs and Other Causal Learners under Noisy Hodge Laplacian Feedback

**arXiv ID:** 2612.47871 | [PDF](https://arxiv.org/pdf/2612.47871v1)

**作者:** U Jin Choi `[一作]` `[通讯]` (Korea Advanced Institute of Science and Technology), U Jin Choi (Korea Advanced Institute of Science and Technology)

**关键词:** `Machine Learning` `Optimization` `Graph`

本文研究了在严格因果预测漂移上链（cochain）时，当学习者仅接收到带噪的相对 Hodge-Laplacian 反馈这一情形下误差底（error floor）的拓扑与几何性质，重点关注严格因果神经网络（SCNN）及其他因果学习者。作者证明，逐检测器的不变性刻画了局部残差能量，并且对于相同的二次检测器，学习信号恰为 Hodge-Laplacian 梯度。调和零空间对该反馈通道不可见，其对最优均方风险的贡献恰为 Betti 数乘以累积漂移方差。在正模上，高斯随机游走漂移给出一个标量 Riccati 递推式，以及一个逐模由最小正特征值控制的平稳误差底。作者为线性滤波器证明了一个尖锐的噪声—跟踪滞后乘积不等式，并给出了对允许一致噪声—滞后对的因果预测器的类似结果，同时证明：在某一给定的稳定性条件下，采用规定步长的共享局部梯度更新可在一个 4/(1+√5) 的因子范围内达到平稳风险，该因子相对于最优正模平稳风险而言，并指出该常数对于该特定步长是尖锐的，而非在常见步长上的极小极大意义下尖锐。此外，在各维数上采用共同的噪声与漂移律时，最优风险的交错和等于欧拉示性数乘以累积漂移方差。本文还给出了一致性估计、正则覆盖上由迹定义的协方差密度，以及可复现的有限复形验证，并明确指出这些界涉及的是信息通道而非任意神经网络的表达能力。

---

## 267. Red-Teaming Reasoning Monitors by Compressing Hidden Scratchpads

**arXiv ID:** 2612.47859 | [PDF](https://arxiv.org/pdf/2612.47859v1)

**作者:** Matan Shtepel `[一作]`, Andrew Ilyas `[通讯]`

**关键词:** `Artificial Intelligence` `Adversarial Attack` `Safty and Privacy` `Reinforcement Learning from Human Feedback` `Compression` `Transformer` `Large Language Model` `Reinforcement Learning` `Prompt Engineering` `Chain-of-Thought` `Text`

本文研究了评估推理监控器（一种通过观察模型的推理过程来检测失准AI行为的防御手段）稳健性的难题，这需要诱导模型执行隐蔽的失准行为以进行压力测试。作者指出，现有的诱导方法（如提示优化和微调）在很大程度上未能取得超出普通提示所能达到的有效规避效果。为此，他们提出了"草稿本压缩"（Scratchpad Compression）方法，这是一种基于强化学习的技术，旨在压缩模型的隐藏草稿本，从而诱导出不可被监控的失准行为。作者报告称，与所测试的其他所有诱导方法相比，草稿本压缩取得了显著更高的成功规避得分，从而实现了对失准行为监控器更有效的红队测试。

---

## 268. StreetWorld: A Photorealistic Closed-Loop Simulator for Benchmarking Autonomous Driving

**arXiv ID:** 2612.47804 | [PDF](https://arxiv.org/pdf/2612.47804v1)

**作者:** Lvchang Fu `[一作]` (Zhejiang University), Sida Peng `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Data Synthesis` `Gaussian Splatting` `Image` `Video` `Benchmark`

本文提出了 StreetWorld，一个用于评估端到端自动驾驶策略的高保真实景闭环街景模拟器，旨在解决现有开环与伪仿真基准在评估长期规划及偏差恢复能力方面的不足。以往的闭环基准通常依赖人工构建的三维资产，往往缺乏真实感与真实世界的复杂性，而 StreetWorld 由三个核心组件构成：用于管理多样化资产并配置场景的场景管理器、用于智能体与环境交互的闭环仿真框架，以及一个兼容的环境接口。交通智能体由可插拔的策略与交通模型驱动，渲染器接口将场景表示与模拟器核心解耦，从而支持集成先进的场景表示方法。作者开源了 StreetWorld 基准，其中包含超过 1,000 个基于高斯表示的街景资产。开环实验表明，该仿真环境与真实世界高度一致；作者在基准上评估了 10 种端到端自动驾驶策略，获得了新的发现，对自动驾驶技术的发展具有重要价值。

---

## 269. DS-Edit: Attribute Disentanglement and Semantic Steering for Image Editing

**arXiv ID:** 2612.47819 | [PDF](https://arxiv.org/pdf/2612.47819v1)

**作者:** Shuokang Sun `[一作]` (Hainan Tropical Ocean University), Pengfei Wei `[通讯]` (Sun Yat-sen University)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Diffusion model` `Prompt Engineering` `Image` `Text` `Benchmark`

文本引导的图像编辑常常需要在修改对象某一属性的同时，保持同一空间位置上其他属性不变，然而扩散模型即使最终输出中并未出现所请求的编辑，也可能对提示词变化产生强烈的中间特征响应。DS-Edit 是一种无需训练的方法，它将这些特征响应转化为局部引导向量：在共享的反转状态下，利用不同提示词之间特征差异的幅值来定位编辑区域，而其方向则用于引导生成。为解耦相互重叠的属性变化，该方法通过跨上下文估计的目标锚点来强化预期的变化，并将组合后的更新投影到图像特定保护子空间的正交补上，随后由空间自适应的范数恢复在保持正交性的同时调节引导强度。在 PIE-Bench 上，DS-Edit 在结构距离、背景 LPIPS、MSE 和 SSIM 等指标上均优于所比较的方法，配对实验也表明，在相同空间掩码下，引导能够提升与目标提示词的对齐程度。

---

## 270. TOWER: A Physically Grounded Benchmark for Contact-Rich, Long-Horizon Bimanual Manipulation

**arXiv ID:** 2612.47800 | [PDF](https://arxiv.org/pdf/2612.47800v1)

**作者:** Chak-Wing Mak `[一作]`, Shanghang Zhang `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Benchmark` `Multimodality` `Sequential`

现有的机器人操作基准大多聚焦于短时域技能，其中各动作之间的耦合较弱，无法刻画物理交互在跨步骤间产生的累积效应。为填补这一空白，本文提出了TOWER——一个以可重复的积木塔（Jenga）结构为基础、面向富接触、长时域双臂操作的物理基准。它定义了六个可配置的任务族，涵盖双臂协同与工具使用，横跨十二种两层与三层构型，并配有6,000条遥操作真实演示与6,000条脚本化仿真演示。该工作还构建了一条以测量为依据的Real2Sim流程，对标定场景几何、相机视角、机器人动力学与接触摩擦，从而生成对齐的仿真环境以支持规模化评估。在48组真实—仿真配对设置（960次人工评分回滚）上对四种策略架构进行评估后，作者报告称：进度与扰动指标揭示出被二值化任务成功率（为零）所掩盖的大量部分完成情形（11.9%–77.5%）、六项任务中有五项在更高构型下进度更低，以及真实与仿真之间的高度对应性（Pearson r = 0.880，归一化MMRV为0.1217）。因此，TOWER提供了一个统一、可复现的测试平台，用于研究策略如何应对交互引起的结构变化，并支持在真实与仿真环境中开展系统化的策略评估。

---

## 271. AoR: Always-on Real-world Environments from Everyday Occupational Workflows

**arXiv ID:** 2612.47814 | [PDF](https://arxiv.org/pdf/2612.47814v1)

**作者:** Xukai Wang `[一作]` (Ant Digital Technologies, Ant Group), Ying Yan `[通讯]` (Ant Digital Technologies, Ant Group)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Robotic Intelligence` `Agentic AI` `Text` `Audio` `Graph` `Multimodality` `Benchmark`

本文聚焦于工作智能体训练所用环境与真实工作场所复杂性之间的落差，指出现有方法——标注者提供的静态示范、人工搭建的公司模拟环境、模型生成的环境，或与专家撰写工作流相匹配的公开文件——通常是在运营组织之外构建的，因而缺失了真实角色、业务系统、运行记录、跨角色交接以及下游审核等环节。作者提出 AoR（Always-on Real-world Environments，常驻真实环境）这一"环境优先"框架，将观察到的日常职业工作转化为可执行的智能体环境。在真实值班过程中，从业者通过可穿戴徽章（AoR-Badge）控制口头协调过程的采集，通过桌面探针（AoR-Probe）控制软件操作过程的采集，二者在离线状态下被转化为去标识化的个人工作流。这些工作流通过观察到的跨角色交接相互关联，构成工作环境图（WEG），用以刻画组织结构并界定重建范围；在该范围内，AoR 将软件资产重建为可重置的共享状态模拟器（AoR-Sim），并采用三源评分准则生成器，从系统约束、专业标准以及被接受或被退回的交付物中提炼出可复用的工作流评价准则。每个生成的实例都将一个 WEG 任务子图与去标识化的真实案例记录绑定到模拟器与评分准则之上，并通过可执行性与评分检查以及轻量级的人在回路验证加以确认。作者所声称的关键优势在于：复用工作流、模拟器与评分准则模板可将人力投入从逐项任务编写转变为一次性环境构建，使新案例能够规模化地生成环境；作者将 AoR 定位为跨领域重建真实工作环境的一种渐进式努力，以使工作智能体能够开展探索、持续学习并支持人类实践。

---

## 272. AppiaDet: A Deployable Drivable Area Detection Network with Interpretable Geometric Feature Transformation and Infusion

**arXiv ID:** 2612.47790 | [PDF](https://arxiv.org/pdf/2612.47790v1)

**作者:** Yu Ma `[一作]` (Tongji University), Rui Fan `[通讯]` (Tongji University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Depth Estimation` `Autonomous Driving` `Computational Efficiency` `Robotic Intelligence` `Image` `Agriculture Related`

现有的可行驶区域检测方法通常融合激光雷达、双目相机等多传感器数据，高度依赖高精度的硬件同步、标定与校正，增加了实际部署的难度；同时，多数方法仅在公开驾驶数据集上进行评估，精度提升有限，且未能有效兼顾实际应用中精度与效率的平衡。针对上述挑战，作者提出了AppiaDet，一种单源可行驶区域检测网络，其中引入了一个轻量级分支用于无监督单目深度估计，随后通过可解释的几何特征变换与融合过程，隐式地捕捉场景的平面特性。作者还构建了一个新的可行驶区域检测数据集Appia-DAD，该数据集由轮式双足机器人在多样且复杂的环境条件下采集。在KITTI、Appia-DAD、nuScenes、ORFD和农业越野数据集上的大量实验，以及在Cityscapes上的零样本评估，均表明AppiaDet在可行驶区域检测和多类别语义分割任务上具有优越性能；与最先进方法的对比以及目标导航实验进一步验证了其计算效率和实际适用性。

---

## 273. BrowSA: Semantic Aware Sparse Attention for Web Agents with KV cache packing

**arXiv ID:** 2612.47797 | [PDF](https://arxiv.org/pdf/2612.47797v1)

**作者:** Jiaheng Lu `[一作]` (University of Pennsylvania), Vincent Liu `[通讯]` (University of Pennsylvania)

**关键词:** `Computation and Language` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

浏览器智能体在每一步都需要处理数以万计的序列化 DOM 词元（token），但其中真正影响下一步动作的上下文只占很小一部分。稀疏注意力虽然可以跳过无关词元，但现有方法往往会引入无关的邻近词元，并对硬件造成较大压力。作者观察到，网页、系统提示和动作历史本身已通过 HTML 等结构化格式携带了语义边界，BrowSA 以两种方式利用这些边界：它在由提示语义边界划分的块（chunk）之间进行选择，并使用针对块长度不均衡而校准的评分对其进行排序；随后由一个放置（placement）阶段将这些块打包进物理 KV 页，使评分器选中的单元与内核实际读取的单元保持一致。在 WebVoyager、GAIA 和 Online-Mind2Web 基准测试上，BrowSA 相比稠密注意力可将解码阶段的注意力延迟降低最多 68%，同时任务成功率与之持平或更优。

---

## 274. Self-Supervised Object-Centric Cross-View Reasoning from a Single Image

**arXiv ID:** 2612.47774 | [PDF](https://arxiv.org/pdf/2612.47774v1)

**作者:** SeungHyup Baek `[一作]` (Konkuk University), Jae Won Cho `[通讯]` (Konkuk University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Robotic Intelligence` `Generation` `Gaussian Splatting` `Image`

本文提出了基于粒子的物体表征传输方法（Particle-based Object Representation Transport，简称 PORT），这是一种自监督的以物体为中心的模型，能够在给定相对相机视角的条件下，将从单张源图像中提取的以物体为中心的潜在表征传输到目标视角。PORT 并不生成新视角的图像，而是对每个物体的潜在表征进行变换，以预测其在不同水平相机视角下的位置、尺度、合成顺序和外观，从而由单张图像构建出视角条件化的多视角物体表征，并在各视角之间保持物体对应关系，以支持下游的三维推理任务。作者提供了物体级别的评价指标以及一套用于定量评估跨视角潜在表征传输准确性的评测协议。他们展示了所得多视角物体表征在机器人操作和高斯泼溅（Gaussian Splatting）中的有效性，表明该方法既适用于三维场景表征，也适用于下游任务。

---

## 275. Near-Optimal Independence for Fooling Gaussian PTFs

**arXiv ID:** 2612.47788 | [PDF](https://arxiv.org/pdf/2612.47788v1)

**作者:** Ilias Diakonikolas `[一作]` (University of Wisconsin-Madison), Daniel M. Kane `[通讯]` (University of California, San Diego)

**关键词:** `Computational Complexity`

本工作证明了当 $M = \widetilde{O}(k^2/\varepsilon^2)$ 时，$M$-wise 独立的标准高斯变量能够以 $\varepsilon$ 精度欺骗任意次数为 $k$ 的多项式阈值函数，改进了由第二作者（CCC 2011）建立的先前界 $O_k(\varepsilon^{-4k \cdot 7^k})$，并在对数因子的意义下与该早期工作中所猜测的界相匹配。该证明仅依赖于输入分布在所有总次数至多为 $M$ 的矩上与标准高斯分布一致这一性质；而由于通过矩匹配来欺骗一类函数等价于夹逼多项式的存在性，该技术隐式地构造了这样的多项式。证明将高斯多项式的强反集中界与基于 Ornstein–Uhlenbeck（OU）波动算子的平滑技术相结合：将 OU 波动算子在一个适当选取的随机时间 $U$ 上取平均，当 $U$ 的特征函数具有紧支集时，所得算子将可测集的示性函数映射为低次多项式。将该算子作用于满足强反集中性质的集合的示性函数，即可得到在质量相对较小的区域之外能够很好逼近阈值函数的多项式，这构成了整个构造的基础。

---

## 276. Viability Is Not Enough: Performance-Bounded Residual Safety Contracts for Cooperative Autonomous Storage

**arXiv ID:** 2612.47810 | [PDF](https://arxiv.org/pdf/2612.47810v1)

**作者:** Haomin Luo `[一作]` (University of Cambridge), Ersha Li `[通讯]` (University of Cambridge)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Time Series`

共享同一变压器的协作式电池车队在运行时必须同时跟踪电价、在午夜前完成能量补满、在严格时间窗口内交付承诺电量、遵守共享馈线容量限制，并避免不可逆的峰值需量越限，然而标准的运行时安全滤波器仅依赖可行性（viability）检验，只判断当日动作是否留下物理上可行的未来调度，而忽略了由此产生的强制恢复成本。作者通过对126万次闭环仿真采用精确有理数算术进行审计，证明在持续性承诺约束下仅以可行性为准则的安全机制会适得其反，并提出了性能有界的残差安全契约，通过四种机制同时认证剩余可行性与延续成本。第一，非对称损耗使能量更新在零功率两侧呈凹性，导致对两个安全调度取平均反而使电池过充；修正符号模式可恢复凸性，并将一维线段扩展为六顶点单纯形后，平均动作宽度增加87.1%，扭转了预测引发的策略退化，在尾延迟降低4.5倍的情况下与全时域MILP的差距仅1.09美元/天，同时避免了内点法QP 78.6%的停滞率。第二，最坏角点需量包络与线性割线控制上界可在局部多胞形上认证成本，在20%松弛下实现100%的弦保留率；在硬件降额20%后仍保持94.5%的可用率且与集中式MILP差距仅0.11美元/天，而冻结集合的可用率损失高达99.4%。第三，"先收缩后扩展"的托管机制配合峰值账本，将盲目切换造成的−5.86美元损失转化为+1269美元的净节省（在扰动下为+3723美元），且零越限。第四，由于标量摘要会抹去充电时序信息（每单产生≥0.65美元的后悔值），无需求解器的注水法结合机会评分，以低22至29倍的CPU开销捕获了在线MILP服务价值的87%–101%，并识别出13.8美元/天的差距源于午间再优化。

---

## 277. OCR Without Neural Nets

**arXiv ID:** 2612.47867 | [PDF](https://arxiv.org/pdf/2612.47867v1)

**作者:** Xingsong Ye `[一作]` (Fudan University), Shijie Li `[通讯]` (University of Texas at Austin)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Segmentation` `Explainability and Interpretability` `Image` `Benchmark`

本文介绍了一项实验，旨在通过回归经典图像处理技术而非依赖深度学习黑箱，使光学字符识别的整个过程透明且可审查。该方法利用了视觉直觉：字符形状和字符间距既提供了所读内容的线索，也提供了字符边界的线索。系统仅以字体作为训练数据，在三个公开基准测试的35项任务中有16项优于Tesseract，尽管Tesseract在整体上表现更优。除准确率之外，作者强调这种显式、可解释的模型允许用户将转录结果追溯至源图像，并对错误提出竞争性解释加以检验。完整实现代码和浏览器演示均已公开发布，以支持进一步的研究与开发。

---

## 278. HiBlock: Learning Hierarchical Block-Size Policy for Cross-Domain Generalisation in Diffusion Large Language Models

**arXiv ID:** 2612.47860 | [PDF](https://arxiv.org/pdf/2612.47860v1)

**作者:** Yan Jiang `[一作]` (The University of Queensland), Zi Huang `[通讯]` (The University of Queensland)

**关键词:** `Computation and Language` `Generation` `Domain Adaptation` `Optimization` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Hyperparameter Search` `Transformer` `Large Language Model` `Reinforcement Learning` `Diffusion model` `Text` `Benchmark`

扩散式大语言模型（dLLMs）通过在固定大小的块内联合去噪标记，在单领域场景下实现了高效的基于块的生成，但将这一方法推广到多领域场景时存在问题，因为不同领域偏好不同的块大小，且没有单一尺寸能够普遍适用。现有的自适应块大小方法依赖于与预定义标记或换行符绑定的启发式规则，这些规则依赖外部规则和特定提示的线索，而非使模型能够学习自适应的块大小选择。为解决这一问题，本文提出了HiBlock，一个基于群体相对策略优化（GRPO）构建的层次化块大小策略学习框架，它由选择块大小动作的高层策略和在所选块大小下生成响应的低层策略组成，从而将块大小从固定超参数转变为可学习的动作。在后训练阶段，HiBlock在GRPO的多次采样中探索多样化的块大小动作；在推理阶段，学习到的策略会为每个输入任务选择合适的块大小后再生成响应。在13个基准测试上的实验证明了HiBlock在提升dLLMs跨领域泛化能力方面的有效性。

---

## 279. More Models or More Samples? Budget-Aware Selection for Correlated LLM Ensembles

**arXiv ID:** 2612.47784 | [PDF](https://arxiv.org/pdf/2612.47784v1)

**作者:** Ye Su `[一作]` (Shenzhen Institutes of Advanced Technology, Chinese Academy of Sciences), Yong Liu `[通讯]` (Gaoling School of Artificial Intelligence, Renmin University of China)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

在固定的调用预算下，大语言模型集成系统必须决定是查询一个新模型还是对已选模型重新采样；而当模型之间共享错误时，仅凭单个模型的准确率无法判断哪一次调用能提供更多信息。作者提出了"深度或多样性贪心"算法（Depth-or-Diversity Greedy，$D^2G$），该算法从有标注的校准数据中学习一种固定分配方案：在每一步选择关于正确答案的估计信息增益最高的那次调用（以先前已选响应为条件）。对于有限答案集，作者在联合可交换性和增益估计一致准确的条件下，为信息效用建立了近似保证，该界将剩余响应依赖性与估计误差分离开来；但作者也给出了反例，表明即使增益完全准确，$D^2G$ 仍可能把全部预算花在同一个模型上，从而只捕获其他模型联合提供的信息中任意小的比例，并且该依赖系数是紧的。在实验中，跨八个基准测试和两个模型池，当 $D^2G$ 与"重复采样校准准确率最高模型"的策略都使用四次调用并采用多数投票时，$D^2G$ 取得了更高的平均准确率。一个轻量级的残差聚合器无需额外的 LLM 调用即可进一步提升准确率，其主要作用在于打破平局。

---

## 280. ADAPTIVE: Geometry-Aware Compression for Offline Distillation

**arXiv ID:** 2612.47858 | [PDF](https://arxiv.org/pdf/2612.47858v1)

**作者:** Sanjukta Krishnagopal `[一作]` `[通讯]` (University of California, Santa Barbara), Sanjukta Krishnagopal (University of California, Santa Barbara)

**关键词:** `Machine Learning` `Compression` `Knowledge Distillation` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

本文研究了离线蒸馏中存储教师模型预测结果的难题——预测数据可能高达数百GB——并提出必须保留哪些信息才能维持学生模型所学到的内容。作者提出了ADAPTIVE方法，一种感知几何结构的压缩方法：在输出层固定的条件下，该方法阐明了学生模型的词元向量如何决定压缩所引入的梯度误差，并推导出关于检查点之间训练损失差异变化的紧致界；进而利用这一几何结构来决定保留哪些词元以及如何在各位置上分配存储开销。在Qwen2.5-1.5B上采用每个位置12字节的设置时，相较于所测试的三种稀疏基线中最强的Renormalized Top-4，ADAPTIVE将相对于完整蒸馏的预测偏差降低了77%；在Qwen2.5-0.5B上，它在存储开销减半的情况下仍优于带学生尾部的Top-4和系统采样方法。该方法还包含对跨位置呈共同方向的误差的校正：在Pythia-1B上，仅将预算的2.3%用于一个共享向量，就能使偏差相对未经校正的ADAPTIVE降低20.7倍。这些结果共同表明，学生模型学习信号的几何结构可以指导教师预测结果的压缩。

---

## 281. Training-Free One-Shot Learning Across Domains

**arXiv ID:** 2612.47854 | [PDF](https://arxiv.org/pdf/2612.47854v1)

**作者:** Ming Li `[一作]` `[通讯]` (Beijing Institute of Mathematical Science and Applications), Ming Li (Beijing Institute of Mathematical Science and Applications)

**关键词:** `Artificial Intelligence` `Classification` `Recognition` `Domain Adaptation` `Meta Learning` `Computational Efficiency` `Image` `Text` `Benchmark`

本文研究跨领域的一次性学习问题，具体探讨在每类仅给出一个带标注样本的条件下对物体进行分类时应如何选择比较方法。作者指出，书写的变化可以在保留字母本身的同时掩盖书写者的身份，并援引信息距离（Information Distance）的普适性——它允许为每一对物体给出不同的解释。作者利用先前已标注的研究固定了一条规则：在语言识别任务上对十二种排名取平均，在其余四项任务中各采用一种方法，随后在五个任务族的新的数据来源上检验该规则。在20种设置下的40000次决策中，固定规则的准确率为79.78%，而为每种设置事后挑选最优的单一方法或取平均排名则达到80.77%，平均差距为0.99个百分点；然而单侧95%置信上界为2.16个百分点，因此作者无法确证该差距不超过两个百分点。方法组合在较短的语言样本上帮助最大。固定规则平均对每个候选计算5.95个分数，而在所有情形下采用组合方法则平均对每个候选计算11个分数、准确率为79.52%，这表明固定规则以显著更少的分数取得了相当的准确率。

---

## 282. Attention Harness: An Intrinsic Dashboard for Monitoring Visual Reasoning

**arXiv ID:** 2612.47852 | [PDF](https://arxiv.org/pdf/2612.47852v1)

**作者:** Jianmin Chen `[一作]` (Northwestern Polytechnical University), Qifeng Chen `[通讯]` (The Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

可靠的视觉推理要求模型使其不断演进的推理过程与图像证据保持一致，然而随着生成的推进，文本可能主导上下文，导致视觉注意力减弱或聚焦于无关区域，从而使缺乏依据的中间结论得以传播，最终形成看似连贯却未能充分植根于图像的结论。现有方法虽能改善视觉信息的保留，但通常以统一方式施加视觉支持，未能随推理的演进而自适应地调整监督。为解决这一问题，本文提出了注意力约束框架（Attention Harness），它是一种推理时框架，可在不更新参数的情况下监测并引导一个固定的多模态执行模型，通过联合考虑内在视觉注意力信号与当前推理上下文，判断何时需要进行视觉检查以及应查看哪些视觉证据，并发出有界的、有针对性的干预，既不修改先前内容也不提供答案，使执行模型独自负责推导推理步骤与最终答案。在多个多模态推理基准上的实验表明，该方法在不同模型系列与不同规模下均取得了一致的提升；在 Qwen3-VL-4B 上，Attention Harness 在数学推理和视觉依赖推理基准上均比所有受评估的基于采样的方法实现了更优的准确率—延迟权衡。

---

## 283. TrapFL: Targeted Backdoor Attack against NLP-based Differentially Private Federated Learning

**arXiv ID:** 2612.47826 | [PDF](https://arxiv.org/pdf/2612.47826v1)

**作者:** Mujtaba Nazari `[一作]` (Loyola University), Mohammed Abuhamad `[通讯]` (Loyola University)

**关键词:** `Cryptography and Security` `Classification` `Federated Learning` `Adversarial Attack` `Transformer` `Text`

本文研究了差分隐私（DP）对基于自然语言处理的联邦学习中定向后门攻击的影响，考察了两种相互竞争的观点：一是将DP视为一种防御手段，通过裁剪和噪声限制恶意贡献；二是将DP视为一种掩护，掩盖攻击痕迹以规避检测方法。作者提出了TrapFL——一种定向数据投毒攻击，恶意客户端在其部分文本上附加固定触发器并重新标注标签，同时在每一轮中动态抽取新的投毒文本，并遵循隐私机制。该攻击针对基于五种冻结预训练Transformer构建的分类器，噪声可添加在客户端一侧（本地DP）或经防御方法处理后添加在服务器端（中心DP），并在普通平均聚合与六种防御方法下进行评估。为解释DP噪声何时抑制后门，作者将攻击成功率与相对触发器偏移联系起来，该指标衡量触发器使冻结特征移动的距离相对于类别均值之间间隔的大小。研究还在IID与非IID客户端分布下，比较了动态投毒与跨轮复用相同文本的静态投毒。

---

## 284. Graph Neural Diffusion as the Prior for In-Context Node Classification

**arXiv ID:** 2612.47843 | [PDF](https://arxiv.org/pdf/2612.47843v1)

**作者:** Jeongwhan Choi `[一作]` (Korea Advanced Institute of Science and Technology), Noseong Park `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Machine Learning` `Classification` `Meta Learning` `Graph Neural Network` `Diffusion model` `Graph` `Benchmark`

先验拟合网络（PFN）在从先验分布中采样的合成任务上进行预训练，并能在单次前向传播中对新数据集作出预测；近期基于 PFN 的节点分类器无需在新图上训练即可对其节点进行分类。此类模型中的先验决定了图结构如何塑造节点特征，从而决定了网络能够从图中学到什么，但现有的基于 PFN 的节点分类器所使用的先验要么独立于图结构生成特征，要么仅在邻居上聚合特征，与真实图相比，所产生的特征—结构关系范围较为狭窄。受图神经扩散的启发——该视角将消息传递视为在图上对扩散方程的求解，并引入反应、对流等附加项——作者提出了 GadrPFN，这是一种以图神经扩散生成每个任务的 PFN：随机图上的节点状态在一个随机抽取的时间长度内按对流—扩散—反应方程演化，其中扩散沿边平滑状态，反应则沿边锐化状态，节点特征由演化后的状态读出。GadrPFN 从零开始训练，在单块 GPU 上约五小时内完成了约五十万个合成任务的训练，而性能最强的上下文内节点分类器则依赖于在远更庞大数据上预训练的表格基础模型。在 28 个基准测试上，GadrPFN 在同配图和异配图上均取得了最优的平均准确率和平均排名。

---

## 285. DRK-Flow: Physics-Guided Online Multimodal Motion Planning for Rod-Driven Bioprinting Continuum Robots

**arXiv ID:** 2612.47823 | [PDF](https://arxiv.org/pdf/2612.47823v1)

**作者:** Xinyu Li `[一作]`, Ke Wu `[通讯]`

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Computational Efficiency` `Rectified Flow` `Flow-based Model` `Multimodality` `Sequential` `Physics Related`

杆驱动生物打印连续体机器人（BCRs）为膝关节软骨缺损的微创修复提供了一种颇具前景的方法，但在缺损与缺损之间的过渡阶段，手术器械的移动会干扰BCR的运动，可能破坏手术的连续性与安全性。为此，本文提出了一种由双降阶运动静力学（DRK）引导的多模态整流流规划器（DRK-Flow），用于在线多模态运动规划。双降阶运动静力学（DRK）方法通过两种互补的降阶实现实时平衡预测：几何降阶，即通过杆间约束推导出具有独立应变场更少的等效Cosserat杆；计算降阶，即通过应变场参数化与基于解析导数的残差稳定显式推进，在抑制数值漂移的同时避免逐步迭代求解。在离线阶段，一种物理约束的多模态专家数据生成策略利用DRK预测施加间隙约束，并通过权重多样化优化，在相同的BCR与障碍物状态下生成具有不同避障偏好的动作。随后，一种模式对齐且物理监督的条件整流流生成器在该专家数据上训练，可在线生成多模态候选动作而无需重复的非线性优化，其中高斯潜空间划分以少量候选动作覆盖不同的避障模式，基于DRK的运动静力学正则化促进物理一致性；进而由一个状态相关的安全层利用DRK预测选出代价最低的可行动作。仿真与物理实验表明，尽管在专家数据生成过程中关节镜保持静止，DRK-Flow仍能泛化到动态场景，在线调整BCR轨迹以实现无碰撞的缺损间过渡。

---

## 286. GhostCake: Your GPU Doesn't Need the Recurrent State

**arXiv ID:** 2612.47987 | [PDF](https://arxiv.org/pdf/2612.47987v1)

**作者:** Feiyang Wu `[一作]` (Peking University), Youwei Zhuo `[通讯]` (Peking University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文研究了在使用稀疏线性注意力机制（如稀疏增量记忆，Sparse Delta Memory，SDM）时大语言模型高吞吐解码所面临的难题：此类机制的每请求状态规模庞大（可能达到数吉字节），从而限制了 GPU 批处理规模并使算力资源闲置。作者提出 GhostCake——一套集服务系统与编译器于一体的方案，它利用主机内存，将部分稀疏状态卸载至 CPU 内存、同时将另一部分状态保留在 GPU 上，以此提升解码并发度。与面向仅追加式键值缓存的传统卸载策略不同，GhostCake 需要应对 SDM 截然不同的访问模式：每个 token 都会就地修改旧行，而触及的数据量很少。该系统使用锁页（pinned）CPU 线程就地更新主机端行，并在延迟写回之前先返回输出依赖关系；其编译器可直接从每个模型已编译的 GPU 核函数推导出对应的 CPU 更新逻辑，从而在各存储层级之间复现比特级一致的输出。在消费级 GPU 上，该卸载方案使较大 SDM 模型的解码吞吐提升至全 GPU 方案的 4.5 倍、较小 SDM 模型提升至 2.2 倍；而在随机到达且需满足严格 token 延迟目标的场景下，运行较大 SDM 模型的服务器所获得的排队有效吞吐（goodput）提升至 7.55 倍。

---

## 287. ChronoTube-4D: Ray Localization and Pre-Selection Ranking for Sparse Multi-Camera 3D Detection

**arXiv ID:** 2612.47779 | [PDF](https://arxiv.org/pdf/2612.47779v1)

**作者:** Xiehe Huang `[一作]` (DeepWay), Shan Tian `[通讯]` (DeepWay)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Object Tracking` `Autonomous Driving` `Depth Estimation` `Transformer` `Supervised Fine-Tuning` `Image` `Video` `Sequential`

本文提出了 ChronoTube-4D，一种面向稀疏多相机配置的在线三维目标检测与跟踪器，旨在解决检测器虽能准确定位车辆、却因沿同一视线出现得分更高的重复目标而丢弃该估计的问题。该系统通过在估计的表面深度上加入一个可学习的表面到中心偏移量来生成稀疏查询，其解码器在比较重叠视角时会考虑相机曝光时间，并在沿一条视线的七个位置上比较重叠视图以细化深度估计。在筛选出 300 个查询—类别对之前，一个可学习的预测头会估计每个候选目标在四个距离阈值下与真实目标的匹配程度，而高斯透射率则提供可见性线索用于对保留的对进行排序；在跨帧处理中，检测器赋予已建立的轨迹优先于邻近候选提案的优先级，并使其穿越短暂的可见性中断。在 nuScenes 验证集上，对固定候选启用可学习匹配得分后，mAP 从 48.76 提升至 49.86，其中行人 AP 提升 3.86 个点；轨迹优先与持续性策略在四种配置下均提升了 mAP。在 256×704 分辨率下，YOLO26l 在每次六相机扫描 158.3 GMACs 的开销下达到 50.48 mAP 和 60.47 NDS；而采用 ViT-L 时，单次推理在测试服务器上达到 59.46 mAP 和 66.43 NDS，所用检测器权重在 700 个场景上训练；另一个 ViT-L 模型在验证集上无需外部跟踪器即取得 60.14 AMOTA。经过监督微调后，ViT-L 在 Argoverse 2 上达到 27.6 mAP，在 TruckDrive 上达到 33.29 mAP。

---

## 288. RoboMurphy: Benchmarking Closed-Loop Recovery of Robot-Use Agents under Chained Physical Traps

**arXiv ID:** 2612.47970 | [PDF](https://arxiv.org/pdf/2612.47970v1)

**作者:** Zhiquan Wu `[一作]` (Fudan University), Henghui Ding `[通讯]` (Fudan University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `Multimodality` `Benchmark`

机器人使用智能体（RUAs）是通过底层工具调用驱动机器人的通用视觉-语言模型，目前其评估日益集中于标称操作任务，然而真实环境中存在各种隐性物理障碍，例如过重而无法搬起的载荷、被旋转把手锁住的抽屉、被钉死的盖子以及未通电的电器。为弥补这一空白，本文提出RoboMurphy基准，用于衡量RUAs能否检测此类失败、推断其物理成因，并通过纯连续控制实现恢复。该基准在Isaac Sim 5.1中包含101项双臂桌面任务和202个场景，将一至四个链式物理陷阱与无反事实陷阱的对照场景相配对，涵盖四个难度等级、五大支柱和五种室内主题。研究在886个陷阱与正常回合上评估了五个模型，其中四个模型覆盖全部101项任务。在这四个完整套件模型中，陷阱任务的平均成功率从单陷阱简单任务的64.4%下降至四陷阱专家级任务的27.0%，整体平均为45.5%，凸显出闭环物理推理与动力学感知恢复方面仍存在重大挑战。

---

## 289. Seeing Is Not Believing: Object Permanence for Online Zero-Shot 3D Segmentation in a Changing World

**arXiv ID:** 2612.47963 | [PDF](https://arxiv.org/pdf/2612.47963v1)

**作者:** Yuanyang Zhang `[一作]` (Southeast University), Xinchao Wang `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Object Detection` `Object Tracking` `Autonomous Driving` `Transformer` `Simultaneous Localization and Mapping` `Image` `Video` `Point Cloud` `Benchmark`

本研究针对动态环境下在线零样本三维实例分割这一难题——即物体在扫描过程中可能被移动——展开工作。现有的将二维基础模型掩码提升到增量式地图中的方法通常假设场景是静态的，从而在物体原有位置产生幽灵伪影，并误识别被移动的物体。一种朴素的做法是学习物体身份并在掩码出现在别处时重新定位物体，但在静态室内基准上，这种方法每个场景仍会产生数百次错误的重定位，因为掩码可能只是显示了同一物体的不同部位。为解决这一问题，作者提出了"身份与运动解耦"（IDEM）方法，将物体运动视为一个待检验的假设，而非身份识别的结果：由一个学习得到的网络对掩码进行打分，判断其代表的是另一个物体、原位的同一物体，还是被移动的同一物体，只有当运动假设比"无运动"更能解释该掩码时才执行重定位。此外，IDEM 将身份在固定延迟内保持开放，并通过将新出现的物体与已不再出现的早期物体进行匹配来恢复身份。在使用 CropFormer 掩码的 Aria Digital Twin 数据集的 60 段测试录像上，现有的在线零样本分割方法最多只能恢复 9% 的被移动物体，而规则与学习式关联相结合的混合方法可恢复 48% 并保持 8% 的身份正确率；IDEM 将这两项指标分别提升至 53% 和 19%，同时 AP50 更高。这些在身份恢复和 AP50 上的提升在使用 SLAM 位姿、合成场景以及来自 3RScan 的未见房间时同样成立。在每一次重定位都属错误的静态 ScanNet++ 上，IDEM 每个场景仅产生约一次重定位，而非数百次，将 AP50 从混合方法的 0.194 提升至 0.302。

---

## 290. Rethinking 4D Occupancy Forecasting as Structured Scene Evolution

**arXiv ID:** 2612.47956 | [PDF](https://arxiv.org/pdf/2612.47956v1)

**作者:** Guangfa Wang `[一作]` (Nanjing University of Science and Technology), Jun Li `[通讯]` (Nanjing University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Computational Efficiency` `World Model` `Sequential`

本文提出了 MotionWorld，一种无需训练的解析式占用世界模型，它将 4D 占用预测重新表述为结构化场景演化过程，把该任务分解为静态场景传播与实例级运动外推两部分。对于静态背景，模型利用自运动先验对历史背景进行扭曲变换，并采用边界感知保守填充（BCC）机制以保守方式填补扭曲产生的空洞；对于动态物体，轨迹实例关联（TIA）模块恢复稀疏的逐实例轨迹，自验证运动外推（SVME）过程则通过历史回放，在静止、匀速、匀加速、指数平滑运动和转弯等假设中进行选择，随后将外推得到的实例与传播后的背景融合，生成未来占用结果。作为紧凑变体，MotionWorld-Refine 以解析预测作为结构化先验来学习针对性的修正，在提升精度的同时缓解了无约束全场景生成带来的结构性畸变。在 Occ3D-nuScenes 上，基础版 MotionWorld 在双核 CPU 上以 265.19 FPS 取得了具有竞争力的精度，相比此前在 RTX 4090 GPU 上运行的最快方法实现了 3.5 倍加速。在使用真值占用的设定下，MotionWorld-Refine 创造了新的最优水平，仅用其 13% 的参数量便在语义 mIoU 上超越此前最佳方法 1.26%，在几何 IoU 上超越 5.14%；在 8 秒预测时域内，它保持了 13.29% 语义 mIoU 和 11.81% 几何 IoU 的平均增益。

---

## 291. OpenMotion: Open Infrastructure for Building and Benchmarking Legged Controllers

**arXiv ID:** 2612.47947 | [PDF](https://arxiv.org/pdf/2612.47947v1)

**作者:** Philip Niu `[一作]` (Fortune AI), Yang Wang `[通讯]` (Fortune AI)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Reinforcement Learning` `Benchmark`

在不同研究之间比较足式机器人控制器十分困难，因为每项工作通常采用不同的机器人模型、指令接口和成功判定标准。为解决这一问题，本文提出了 OpenMotion——一个用于在标准化测试条件下构建、复用和评估足式控制器的开放框架，它明确规定了每个控制器的观测内容以及其输出如何驱动机器人，从而使研究者能够在同一机器人上交换相互兼容的控制器、从匹配的初始状态重复试验并比较运动轨迹。该框架支持解析反馈、基于模型的优化、强化学习和运动模仿等方法。作者利用 OpenMotion 在 8 种双足机器人上开展了 6 项任务共 4,500 次仿真实验来评估行走策略，发现在 Unitree G1 上，两个采用相同转向规则的策略其完成情况存在差异：总体完成率更高的策略在崎岖地形上完成的试验次数反而更少。通过改变速度控制的训练预算与传感配置以及 G1 上全身跟踪的预测时域，他们确定了适配不同任务的训练选择；值得注意的是，在行走序列上延长策略时域使关节角度均方根误差降低了 74.5%。作者据此推导出速度控制和运动跟踪的参考训练配置，并复用该跟踪配置为包括转弯、下蹲和慢跑在内的 6 种动作分别训练策略，其中 G1 在每种动作的所有测试试验中均顺利完成。这些结果支持按任务选择控制器，并支持在不同动作之间复用训练设置。

---

## 292. ReTempo: Deadline-Aware RAG Serving with Shared Retrieval over Evolving Knowledge Bases

**arXiv ID:** 2612.47942 | [PDF](https://arxiv.org/pdf/2612.47942v1)

**作者:** Xijiang Shen `[一作]` (Hunan University), Huailiang Tan `[通讯]` (Hunan University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Retrieval` `Computational Efficiency` `Optimization` `Retrieval-Augmented Generation` `Large Language Model` `Text`

检索增强生成系统面临知识库频繁更新以及并发检索请求争用有限推理资源的挑战；尽管请求之间可以共享知识库的更新与检索工作，但仅靠这种共享对端到端答案延迟的改善可能十分有限。为解决这一问题，作者提出了 ReTempo——一个面向截止期限的 RAG 服务系统，它利用共享机制来按时给出更完整的答案。ReTempo 按索引分区在中央处理器与数据处理单元之间划分扫描任务以避免冗余读取，通过预测每篇文档的发布时间如何影响依赖它的请求的完成时间来调度更新，并采用带界上界剪枝的滚动时域优化进行生成准入控制，以兼顾请求间的干扰并降低决策开销。在使用一千万向量索引、真实物理硬件检索以及模型计算轨迹回放的实验中，ReTempo 相比 LangChain 实现了最高 16.66 倍、相比 RoutIR 最高 17.62 倍的端到端加速。即便为 LangChain 赋予同等的异构共享检索能力，ReTempo 在三种生成模型上仍平均实现 1.76 倍的端到端加速，并将按时答案率从 39.9% 提升至 56.1%。

---

## 293. PreMo: Decoding Motion Trajectory from Frozen Vision Language Models for Robot Manipulation

**arXiv ID:** 2612.47921 | [PDF](https://arxiv.org/pdf/2612.47921v1)

**作者:** Yizhuo Wu `[一作]` (University of Illinois Urbana-Champaign), Huan Zhang `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Multimodality` `Sequential` `Benchmark`

视觉-语言模型（VLM）在机器人控制方面展现出潜力，但现有方法依赖于缓慢且粗糙的文本指令生成。本工作表明，冻结的VLM在解码之前，其隐状态中已经编码了预期的机械臂轨迹。为了以分层方式读取该轨迹，作者提出了PreMo-Tok，一种前缀可执行的、由粗到细的B样条tokenization方法，其中任意前缀都能解码为一条完整轨迹。通过对该表示进行探测发现，深层隐状态同时捕捉了预期运动的目的地和全局路径，而当这些轨迹被直接执行时，其在LIBERO基准上取得的成功率与该VLM自身文本指令的成功率相当。基于这些发现，作者提出了PreMo：它在单次预填充（prefill）过程中读取粗粒度轨迹，并让一个轻量的、以几何条件为输入的策略通过延续同一token序列来提供更精细的层级。在LIBERO上，与基于同一VLM和同一执行框架的文本生成智能体相比，PreMo将成功率提高了8.8个百分点，同时将达成成功所需的时间缩短了54%；此外，它还能零样本迁移到未见过的任务和环境，包括真实世界的操作任务，在实体机器人上的四项任务中取得了93.3%的成功率。

---

## 294. One Inference, Two Uses: When LLM-Based Bias Repair in Federated Learning Leaks Client Label Distributions

**arXiv ID:** 2612.47906 | [PDF](https://arxiv.org/pdf/2612.47906v1)

**作者:** Zhuotao Lian `[一作]` (Hiroshima University), Chunhua Su `[通讯]` (The University of Aizu)

**关键词:** `Cryptography and Security` `Federated Learning` `Classification` `Transformer` `Large Language Model` `Text`

本文研究了联邦学习（FL）中因使用大语言模型（LLM）修复全局分类器的非独立同分布（non-IID）数据偏差而引发的隐私漏洞。所研究的方法让LLM以文本形式读取全局输出层权重，以估计类别先验并调整logits，但这一技术同时带来了隐私风险：将同样的推断应用于单个设备的更新即可恢复该设备的私有标签分布。作者在一种盲态、信息匹配的协议下同时评估了偏差修复效用与泄露风险，其中LLM与闭式规则接收完全相同的输出层参数，并在包括智能手机活动数据在内的四个数据集上进行了测试。他们发现偏差修复的收益有限，没有任何估计方法能恢复出超过使用真实先验所能达到的最差类别准确率的一部分；而泄露风险却相当可观：仅凭一次首轮更新，低成本商用LLM就能以0.50至0.75的斯皮尔曼相关系数恢复出某设备数据的类别排序，接近专门设计的攻击规则所达到的0.80至0.89，且LLM往往在未被提示的情况下就能阐明该攻击规则所依据的梯度关系。加入小方差高斯噪声的客户端裁剪被证明可以掩盖后期轮次的更新，但无法保护首轮更新，因此作者得出结论：任何读取FL更新的LLM辅助工具都应将各设备的更新视为敏感数据，尤其是在训练早期轮次。

---

## 295. RoGeTA: A Hierarchical Real-to-Sim-to-Real Agentic AI Framework for General-Purpose Robotic Tasks

**arXiv ID:** 2612.47917 | [PDF](https://arxiv.org/pdf/2612.47917v1)

**作者:** Dooyeol Koh `[一作]` (Korea Institute of Machinery and Materials), Jeong-Jung Kim `[通讯]` (Korea Institute of Machinery and Materials)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Vision-Language-Action Model` `Reinforcement Learning` `Multimodality` `Image` `Text`

在日常环境中部署通用服务机器人，需要在仅有有限示教数据的情况下可靠地完成多样化的长时程任务，然而单一的端到端策略难以应对长时程任务中的误差累积，而纯符号化的流程又缺乏感知与执行层面的适应性。为解决这一问题，本文提出了 RoGeTA（Robot General Task AI），一个分层的"真实—仿真—真实"（Real-to-Sim-to-Real）智能体式 AI 框架，融合了任务数据采集、基于物理的场景虚拟化以及具身物理接地的执行。RoGeTA 不依赖单一的端到端策略，而是将用于高层识别、规划与监控的大语言模型和视觉-语言模型，与一个混合基元技能库相结合——该技能库既包含导航、运动学和运动规划等传统机器人能力，也包含视觉-语言-动作、模仿学习和强化学习策略——并由一个智能体式物理约束装置（agentic physical harness）加以保障。该框架的三个核心模块——任务抽取、场景虚拟化与任务执行——构成了一个闭环，将全尺度的日常"生活实验室"（Living Lab）与可铰接、经过域随机化的数字孪生连接起来。在仿真移动操作评测中，分层分解在可靠性和执行效率上均显著优于端到端视觉运动策略，即使是由紧凑学习得到的技能也能稳定地成功执行；在"生活实验室"中的实体双臂移动操作平台上，该集成系统在桌面清理以及多阶段长时程回收、取送任务中取得了超过 90% 的成功率。

---

## 296. SM-OPD: Style-Matched On-Policy Distillation by Steering the Teacher

**arXiv ID:** 2612.47903 | [PDF](https://arxiv.org/pdf/2612.47903v1)

**作者:** Mingxu Zhang `[一作]` (Hong Kong University of Science and Technology), Hui Xiong `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Machine Learning` `Knowledge Distillation` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

同策略蒸馏（on-policy distillation，OPD）通过让教师模型对学生模型自身生成的解答逐词打分，将推理能力从大型教师模型迁移到小型学生模型；但由于这些分数既评判学生"推导出了什么"，也评判学生"如何书写"，当教师的行文风格与学生不同时，学生可能模仿教师的连接词与排版布局，最终准确率反而低于其初始水平，而该问题在现有的各种OPD变体中依然存在。SM-OPD（风格匹配同策略蒸馏）通过利用内容匹配改写所估计出的方向来引导教师贴近学生的写作风格，从而解决这一问题；经引导后的教师可兼容任何由教师为学生采样结果打分的OPD损失函数，SM-OPD默认采用Cal-OPD损失。在两组思考型模型配对上，该引导方向使Cal-OPD在六项基准上的平均分分别提升2.69分和3.38分，且在每个训练随机种子上均有增益；在这些配对以及一组基座模型配对上，SM-OPD均优于使用相同教师与相同训练配置的各类OPD基线方法。引导还使教师的风格偏好更贴近学生；在思考型模型配对上，学生整体的用词分布与教师之间的距离比任何基线方法下都要更远。

---

## 297. HighVisc-GS: Physics-Aware Simulation of Highly Viscous Materials with 3D Gaussian Splatting

**arXiv ID:** 2612.47900 | [PDF](https://arxiv.org/pdf/2612.47900v1)

**作者:** Yidan Fan `[一作]` (National University of Defense Technology), Chenyang Zhu `[通讯]` (National University of Defense Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Gaussian Splatting` `Image` `Physics Related`

3D高斯泼溅（3D Gaussian Splatting）正从静态场景重建迈向交互式物理仿真，但视觉上逼真的结果往往缺乏物理正确性，这一差距在高黏度材料（如蜂蜜和面团）上尤为突出——这类材料的流动、在外力作用下的大变形以及与状态相关的材料属性，使现有方法难以准确预测其动态行为。为此，本文提出HighVisc-GS，一种面向高黏度材料的物理感知3DGS框架，其核心是一个共享的参考构型，用以统一物理仿真与高斯外观更新。在物理端，采用参考构型锚定的隐式物质点法（MPM）求解器，在大变形下保持材料的连通性，从而在不同作用方式和物理状态下均能实现稳定而准确的动态预测；在外观端，在同一参考构型内进行自适应分裂，生成由粒子驱动的渲染基元，在变形过程中保持视觉连续性。定量的物理验证表明，本文的仿真结果与解析参考解相吻合，并且优于现有高斯仿真方法；当使用独立测量的材料属性时，HighVisc-GS能够紧密贴合真实实验中测得的流体铺展过程。

---

## 298. RL-SPAI: Algebraically Guided Reinforcement Learning for Sparse Approximate Inverse Preconditioning

**arXiv ID:** 2612.47904 | [PDF](https://arxiv.org/pdf/2612.47904v1)

**作者:** Xiaofeng Guo `[一作]` (Fudan University), Muzhi Song `[通讯]` (Fudan University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Graph Neural Network` `Reinforcement Learning` `Graph`

稀疏近似逆（SPAI）预条件子在加速求解大规模非结构稀疏线性系统的Krylov子空间方法收敛方面具有吸引力，但现有构造方法存在诸如依赖贪心模式增广、缺乏序列层面视角等局限。作者首先提出了IBEX-SPAI，一种纯代数的动态SPAI算法，它将自适应非零元素分配与精确的残差下降评估相结合，以可忽略的额外开销替代了Grote–Huckle近似。为进一步克服贪心模式增广的局限，他们引入了RL-SPAI框架，该框架将强化学习融入SPAI构造过程，并利用代数信息使搜索空间保持可处理规模。在SuiteSparse矩阵集合中阶数为10^3至10^7的非结构稀疏矩阵上，使用多种Krylov求解器进行的实验表明，IBEX-SPAI在构造开销相当或更低的情况下优于Grote–Huckle方法，且由RL-SPAI结合近端策略优化（PPO）所构造的预条件子，其性能优于经典代数方法和图神经网络方法。

---

## 299. MAD: A New Dataset and Challenge for Maintenance Action Understanding

**arXiv ID:** 2612.47990 | [PDF](https://arxiv.org/pdf/2612.47990v1)

**作者:** Said Naamneh `[一作]` (Ben-Gurion University of the Negev), Jihad El-Sana `[通讯]` (Ben-Gurion University of the Negev)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Object Detection` `Segmentation` `Data-Centric Learning` `Video` `Benchmark`

维护任务的可靠自动化需要能够反映非受限环境中真实、重度依赖工具的作业流程的数据集，而当前深度学习领域尚缺乏此类数据。为弥补这一空白，本文提出了维护动作数据集（Maintenance Actions Dataset，MAD），它是一个大规模的自我中心视角维护动作数据集，使用头戴式相机在多种车间场景和不同设备上采集，包含超过10,000段经过裁剪的视频，并标注了动作动词、正在使用的工具、被维护的设备以及所涉手数的细粒度标签。对于其中一部分视频片段，还提供了手部、正在使用的工具和被维护设备的密集帧级分割掩码，以及正在使用的工具和被维护设备的边界框，以支持在严重遮挡条件下复杂的手-工具交互研究；这些标注通过人在回路的流程生成。本文针对在用工具检测、被维护设备检测、实体分割和动作识别建立了基准，并对每项任务评估了具有代表性的基线方法，凸显出细粒度维护动作理解所面临的重大挑战，这是迈向理解完整维护工作流程的第一步。

---

## 300. From Events to Places: Learning to Localize with Events in RGB Maps

**arXiv ID:** 2612.47977 | [PDF](https://arxiv.org/pdf/2612.47977v1)

**作者:** Xingyu Shao `[一作]` (Tsinghua University), Ziyang Meng `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Retrieval` `Robotic Intelligence` `Representation Learning` `Simultaneous Localization and Mapping` `Image` `Multimodality` `Benchmark`

本工作研究视觉地点识别（VPR）问题，用于在已建图环境中对机器人进行重定位，重点关注以事件相机查询在可见光RGB地图中检索的难题——在低光照和快速运动条件下，常规图像会丢失场景细节，而事件相机捕捉的是亮度变化。作者提出了一种由地点监督的图块匹配驱动的共享模板聚合方法，用于跨模态地点识别：利用地点标签训练局部特征，使其偏好能够区分不同位置的跨模态匹配；这些特征进而引导共享模板在各模态中独立地选择并池化内容，使事件查询能够在预先计算好的RGB地图上完成检索。作者进一步提出了一种局部重排序器，利用事件-RGB对应关系来区分聚合内容相似的候选结果。作者建立了一个基准，涵盖布里斯班（Brisbane）、ViViD++ 和 NSAVP 三个数据集中的十二种查询条件，并采用留出路线的评估方式。经过重排序后，该系统在布里斯班数据集上将 Recall@1 相比改进后的 SelaVPR++ 提升了 13.64 个百分点，在 NSAVP 上提升了 17.01 个百分点，在 ViViD++ 上相比改进后的 Pair-VPR 提升了 32.01 个百分点。

---

## 301. Learning from Reflection: On-Policy Self-Distillation for Text-to-Image Generation

**arXiv ID:** 2612.47972 | [PDF](https://arxiv.org/pdf/2612.47972v1)

**作者:** Jiayang Sun `[一作]` (University of Chinese Academy of Sciences), Ran He `[通讯]` (University of Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Knowledge Distillation` `Optimization` `Transformer` `Diffusion model` `Rectified Flow` `Image` `Text` `Multimodality` `Benchmark`

统一多模态模型能够诊断自身生成图像中的错误，为文本到图像模型的后训练提供图像级反馈，但现有方法通常仅将此类反馈作为稀疏奖励使用，难以在扩散时间步之间对单个生成状态进行信用分配。为克服这一局限，本文提出了文本到图像同策略自蒸馏方法（T2I-OPSD），该方法将文本反思转化为稠密的状态级监督，通过提供显式的速度修正目标来提升提示词对齐效果。在T2I-OPSD中，当前模型同时充当学生模型和自我教师模型，其中自我教师额外以学生生成的图像及其文本反思作为条件；通过在由学生诱导的共享状态上匹配速度预测，图像特定的反馈被转化为稠密的方向性监督，从而塑造学生的速度场以服务于后续仅基于提示词的生成。为在学生模型不断演化的过程中稳定监督信号，该方法采用了以参考模型为中心的残差蒸馏策略，将自我教师的预测与一个冻结的仅提示词参考模型的预测进行插值。在多个文本到图像基准上的实验评估表明，T2I-OPSD在组合式生成方面取得了领先性能，且无需额外的采样步骤或推理显存开销。

---

## 302. Classical and Quantum Streaming Approximation for Max-$k$SAT

**arXiv ID:** 2612.47984 | [PDF](https://arxiv.org/pdf/2612.47984v1)

**作者:** Jeong Lee `[一作]` (Graduate School of Mathematics, Nagoya University), François Le Gall `[通讯]` (Graduate School of Mathematics, Nagoya University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Physics Related`

对于每一个固定的 k ≥ 2，本文针对 Max-kSAT 给出了两种经典的流算法，对于具有 n 个变量和多项式多条非空子句的实例，它们仅使用 O(log n) 比特空间，就能以至少 1 − δ 的概率（对任意固定的 δ ∈ (0,1)）达到最优值的 0.7428 近似。第一种算法在子句的均匀随机排列上进行单遍扫描，第二种算法则需要在对抗顺序的流上进行两遍扫描；两者都把 Saxena、Singer、Sudan 和 Velusamy（SODA 2023，FOCS 2023）针对 Max-DICUT 提出的快照估计技术推广到了 Max-kSAT。这些结果表明，无论是随机顺序模型还是第二遍扫描，都足以突破 Chou、Golovnev 和 Velusamy（FOCS 2020）为对抗顺序下的经典单遍流所确立的 1/√2 ≈ 0.7071 近似界，并且表明 Wang 和 Yang（arXiv:2606.05366v2）最近建立的指数级量子空间优势在随机顺序模型中并不成立。作为分析的一个副产品，Wang 和 Yang 的单遍量子流算法的近似比从 0.7426 提升到 0.7428，同时保持了其 O(log⁵ n) 的空间复杂度。

---

## 303. NormGenesis-Harness: What Execution Harnesses Do Multilingual Social-Norm Synthesis, Violation Recovery, and Adaptive Agents Require?

**arXiv ID:** 2612.47898 | [PDF](https://arxiv.org/pdf/2612.47898v1)

**作者:** Minki Hong `[一作]` `[通讯]`, Minki Hong

**关键词:** `Computation and Language` `Generation` `Data Synthesis` `Computational Efficiency` `Data-Centric Learning` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

生成在文化上忠实的社会规范对话、以及能够随情境变化而自适应的智能体，仍然是一项难题。本文提出 NormGenesis-Harness——一个零 GPU 的四层系统，在 NormGenesis 与 NormGenesis-Evo 的基础上构建，融合了基于世界价值观调查（WVS）的 359 个子规范规范库（C_norm）、带作用域门控记忆的交替锁定有限状态机（M_fsm）、零成本的确定性验证器后接语义验证器（V_det 至 V_sem），以及最终的确定性后处理门控（R_loop），并在英语（美国）、中文（中国）和韩语（韩国）三种语言地域上进行评估。评估涵盖 324 个场景、来自五个模型家族的 7,218 条输出、来自四组大小模型配对的 1,674 条规模化输出、三个评审模型家族、Best-of-3 对照（OpenRouter 支出 5.59 美元），以及一项盲测母语者研究（72 对、216 次评判）。在研究 2 的 V2R 任务上，门控混合框架（H6_GatedHyb）将 DetMCR 从 47.2%（H0）和 49.5%（H1_TTS）提升至 86.6%，VPIS 达 98.7%，跨评审一致性质量为 4.521；在研究 1 中，纯违规式契约会引发修复风格泄漏，使 ViolMCR 从 66.7% 降至 28.4%，但门控机制将其恢复至 52.0%，同时 AdhMCR 达 97.4%；在研究 3 中，无条件画像（A2_Profile）导致整体 15.3% 的迁移偏移（Haiku 为 58.3%，Gemini 为 50.0%），而 A5_Full 的 FullMCR 达 94.9%，将 Live V2R 从 73.6% 提升至 91.7%，NRF 达 99.5%。在 VPIS 上，框架间方差是模型间方差的 3.44 倍；经框架增强的紧凑模型在补全任务和研究 3 的智能体上超越了更大的同族模型，但 4B 及更早的 8B 模型出现了性能下限。母语者在合成任务（研究 1 为 0.741，研究 2 为 0.654）和智能体任务（研究 3 为 0.778，过度迁移率 0.0%）中，在全部四个维度上均更偏好完整框架。

---

## 304. Game as Environment: Advancing Spatial Reasoning in VLMs with a 3D Open-World Game

**arXiv ID:** 2612.47971 | [PDF](https://arxiv.org/pdf/2612.47971v1)

**作者:** Zecong Tang `[一作]` (HKU), Bo Dai `[通讯]` (HKU)

**关键词:** `Computer Vision and Pattern Recognition` `Data Synthesis` `Data-Centric Learning` `Depth Estimation` `Domain Adaptation` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality` `Benchmark`

空间推理仍是视觉-语言模型（VLMs）在三维场景理解与具身交互中的一项关键挑战，这在很大程度上源于具备精确三维真值和多样几何结构的规模化训练数据稀缺。为此，作者提出"游戏即环境"（Game as Environment）——一个轻量的、仅依赖CPU的《我的世界》数据引擎，提供程序化三维世界构建、精确几何与可见性提取、空间视觉问答合成以及验证与质量控制，并检验低真实感的游戏能否提升现实世界的空间推理能力、补充真实数据与仿真数据。在六个基准测试上，50万个游戏样本使7B/8B规模的VLM提升12.8至15.5个百分点且无性能退化，平均表现优于未经微调的72B模型以及同骨干网络的专用模型；准确率随样本量从1万增至50万呈对数线性增长，更大的骨干网络表现出更陡的增长斜率和更强的迁移能力，即便在域内拟合程度相近时亦然。消融实验表明，这种迁移主要依赖于粗粒度三维场景布局、遮挡结构和多视角几何，而非纹理，并且需要两阶段的防捷径控制与冻结的视觉前端来避免域漂移。在联合训练中，游戏数据在保留真实图像的同时起到几何放大器的作用，将MindCube提升至85.0%，并带来场景多样性以克服室内仿真器的过拟合，在SAT-Real上达到83.7%，从而确立了"游戏即环境"作为一种可验证、可扩展且具互补性的VLM空间推理范式。

---

## 305. Tool Calling and Abstention in Bangla, English, and Banglish: Prompting and Parameter-Efficient Fine-Tuning

**arXiv ID:** 2612.47968 | [PDF](https://arxiv.org/pdf/2612.47968v1)

**作者:** Hussain Billah `[一作]` (Sonicium Quantum Lab Ltd.), Mominur Islam `[通讯]` (Sonicium Quantum Lab Ltd.)

**关键词:** `Cryptography and Security` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Agentic AI` `Text` `Benchmark`

本文研究了语言模型何时应调用工具、何时应放弃调用这一问题，重点关注孟加拉语、英语以及Banglish（罗马化的代码混合孟加拉语）等尚未被充分探索的语境。作者提出了RWB-500基准，包含250个由模板生成的场景，并以三种语体呈现；其中250个目标工具取自180个网站，六种评分任务类型涵盖单次调用、工具选择、并行调用，以及在请求无关、信息缺失或提供无效值时的弃答。作者记录了六代R-Max适配器的训练过程，采用量化低秩适配在免费的T4 GPU上完成；在不附加策略提示的情况下，R-Max v5在RWB-500上取得97.8的宏平均分，而其Qwen3.8-27B基座模型为55.3；在两模型共同评分的702个条目中，v5单独解决243个，基座模型单独仅解决2个，合并提升达34.3个百分点。然而，与经过提示的Claude Opus 5.5之间的差异在场景层面分析中仍未得到解决（合并差异为2.3个百分点，95%置信区间为−0.4至5.1），且五个标签存在争议的贡献了16个净胜场中的12个，表明表观优势可能部分源于标注歧义。在构成训练方案的Berkeley函数调用排行榜（BFCL）294条目子集上，v5得分为84.4%，基座模型为77.6%（精确配对p=0.009，Holm校正后p=0.045），其中并行调用贡献了20个净增益中的16个，而在真实请求上未观察到改进。作者还表明，对于是否调用及使用哪个工具（不涉及参数）这一较简单的决策，仅基于工具数量的规则在各任务类型上平均得分为81.4，而利用模板知识的规则平均得分为96.4，说明模型在这些模板上对调用约定使用一致，但能否推广到独立撰写的多语言请求仍是一个开放问题。

---

## 306. CryptoArena: Benchmarking Autonomous Cryptographic Engineering and Analysis for LLM Coding Agents

**arXiv ID:** 2612.47960 | [PDF](https://arxiv.org/pdf/2612.47960v1)

**作者:** Mingzhao Zhu `[一作]` (Shenzhen University), Chaochao Chen `[通讯]` (Zhejiang University)

**关键词:** `Cryptography and Security` `AI Code Assistant` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

大语言模型编码智能体在通用软件工程领域进展迅速，但其自主编写可靠密码学代码的能力仍未得到充分评估，因为密码学实现中一处细微的疏漏就可能在所有功能测试通过的情况下使安全保证失效。现有基准大多聚焦于理论问答、孤立的代码片段，或在提示中明确列出安全检查清单的任务，因而难以衡量真实开发场景中的自主安全性。为填补这一空白，本文提出 CryptoArena——一个容器化基准，涵盖密码学工程、协议分析与形式化验证，包含 62 项核心任务，均植根于真实开源密码学库、公开标准与研究文献。任务在离线隔离环境中执行，自动化验证同时检查功能正确性与安全属性，将通过功能测试却未通过关键安全检查的提交计为"静默失败"。在对九个前沿编码智能体的评估中，作者就提示具体程度与执行框架进行了消融实验，发现在不含安全检查清单的标准接口规范下，多数模型能在 80%–90% 的任务上通过功能测试，但完全通过率降至 46.8%–72.6%（九个模型整体跨度为 30.6%–72.6%）。移除显式检查清单后，通过率相较详细清单提示下降约 30–50 个百分点，且多数性能退化表现为静默失败，执行框架同样显著影响最终结果。除基准之外，作者还发布了一个可扩展的离线评估平台，支持自定义模型与任务扩展，以便开展可复现的长期评估。

---

## 307. SketchFactory: A Unified Framework for Learning and Evaluating Sketch-to-Code Generation

**arXiv ID:** 2612.47949 | [PDF](https://arxiv.org/pdf/2612.47949v1)

**作者:** Biao Liu `[一作]` (Southeast University), Ning Xu `[通讯]` (Southeast University)

**关键词:** `Computation and Language` `Generation` `Data Synthesis` `AI Code Assistant` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文关注从手绘草图与文本需求生成可运行前端代码这一任务，指出现有工作主要集中于基准构建，而缺乏一个统一整合训练数据合成、任务专用评估与强化学习的框架。作者提出 SketchFactory，一条通过从渲染后的网页反推草图与文本需求来合成高质量"草图到代码"训练数据的流水线。他们进一步设计了一种评估策略，利用视觉语言模型在可解释的质量维度上对渲染页面进行评判，从而兼容草图固有的几何不精确性；并开发了难度自适应奖励重加权（DARR）算法，一种依据近期各维度表现将奖励权重向策略较弱维度倾斜的强化学习方法。在两个基准、两个独立评判器上的实验表明，经 DARR 训练的 DARR-Qwen3-8B 策略在四种"基准—评判器"组合下，将基座模型的总分在 0–10 分制上提升了 1.42 至 5.05 分。

---

## 308. Beyond Expensive Simulations: Trustworthy Machine Learning Surrogates for Scalable Geophysical Predictions

**arXiv ID:** 2612.47914 | [PDF](https://arxiv.org/pdf/2612.47914v1)

**作者:** Justin Seby `[一作]` (University of Oulu), Jaakko Suutala `[通讯]` (University of Oulu)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Data-Centric Learning` `Tabular` `Time Series` `Physics Related`

本研究探讨并评估统计机器学习代理模型在加速地球物理领域中计算密集型数值模拟方面的应用，重点在于预测不同深度的土壤温度剖面。为评估模型的可靠性，研究采用高斯过程（Gaussian Processes）和应用于多层感知机（MLP）的蒙特卡洛Dropout方法来探究预测不确定性。主动学习通过两种互补策略加以实现——一种由模型不确定性驱动，另一种由采集函数驱动——旨在策略性地选取最具信息量的训练点，从而在降低标注工作量的同时提升模型性能。研究将高斯过程和多层感知机均应用于空间插值与外推，以解决可扩展性问题，并从精度和计算效率两方面将代理模型的性能与原始模拟器进行对比，为提升地球物理模拟的速度与可靠性提供了有益见解。

---

## 309. SparseMem: LLM-Free Sparse Retrieval for Long-Term Conversational Agent Memory

**arXiv ID:** 2612.47959 | [PDF](https://arxiv.org/pdf/2612.47959v1)

**作者:** Zhizhuo Yin `[一作]` (Hong Kong University of Science and Technology), Pan Hui `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computation and Language` `Retrieval` `Computational Efficiency` `Representation Learning` `Retrieval-Augmented Generation` `Text` `Sequential` `Benchmark`

对话智能体的长期记忆可以建模为一个预算约束下的检索问题，即需要从冗长的对话历史中筛选出证据。由于相关证据并不总是与问题在语义上相似，有效的检索需要同时利用语义信息和结构信息，包括主题相关轮次之间的长程关系以及相邻轮次之间的局部关系。现有方法通常依赖大语言模型来抽取高质量的结构信息，但代价高昂；而基于稠密相似度或关键词的高效替代方案则会遗漏大量间接证据。为解决这一问题，本文提出了SparseMem，该方法在无需任何大语言模型调用的情况下，利用共享的、经学习得到的稀疏表示来构建语义记忆与结构记忆。它将每个对话轮次编码为稀疏加权的语义单元，这些单元既支持语义匹配又揭示结构：共享单元刻画长程关系，而相邻轮次中的互补单元刻画局部关系。关联式检索与局部上下文匹配利用这些关系，在预算范围内恢复间接证据。实验表明，SparseMem在LoCoMo和BEAM 100K上优于当前最先进的记忆方法，在证据召回率上取得平均9.4%的相对提升，在答案质量上取得平均5.3%的相对提升，并在LongMemEval上表现相当。此外，其构建记忆的速度比基于大语言模型的方法快150至3600倍。

---

## 310. Persian Half-Spaces Expose Answer Instability and Tokenization Sensitivity in Language Models

**arXiv ID:** 2612.47931 | [PDF](https://arxiv.org/pdf/2612.47931v1)

**作者:** Kia Karbasi `[一作]` (University of California, Los Angeles), Kaveh Karbasi `[通讯]` (Tempus AI, Inc.)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了波斯语半空格字符（零宽不连字，ZWNJ）如何影响语言模型的行为——省略这些字符或将其替换为普通空格，虽然可以保留预期的阅读效果，却会改变分词器对文本的切分方式。作者在 16,529 道 PersianMMLU 题目上测试了四个量化模型在半空格变体下能否给出一致答案，结果发现解析后的回答在 8.29%–14.08% 的题目上发生了变化，不过正确率的增益在很大程度上抵消了损失，使总体准确率与原始结果相差不足 0.29 个百分点。他们进一步表明，单次合并（merge）操作即可使词元编辑距离下降，原因是它缩短了原始文本的编码长度；在另一项针对两个模型的测试中，他们证明在提示文本和词元数量固定的情况下移动一个边界，会在 1,800 次比较中的 97 次里改变得分最高的答案标签。作者据此得出结论：总体准确率指标可能掩盖模型对细微拼写改动的敏感性，凸显出聚合层面的性能数据或会遮蔽其背后依赖分词方式的不稳定性。

---

## 311. Calibration-free fabric wearable motion capture across users and body scales

**arXiv ID:** 2612.47891 | [PDF](https://arxiv.org/pdf/2612.47891v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction` `Pose Estimation` `Domain Adaptation` `Time Series` `Sequential`

可穿戴运动捕捉系统通常需要对受试者进行个体化校准，且在跨用户和跨体型时泛化能力较差，限制了其在日常生活和多样化人群中的适用性。为解决这一问题，作者展示了一种免校准的运动重建方法，采用可扩展的全织物传感服装，并结合在多人数据上训练的传感器到虚拟化身（avatar）映射流程，其中融入了受试者个体差异数据增强以及机器学习模型集成策略。在同一受试者上进行训练和测试时，该方法在各动作上取得Fisher-z平均相关系数0.93。在四名成年人中留一受试者的评估中，系统在无任何校准的情况下对未见用户取得Fisher-z平均相关系数0.77，且随着训练受试者数量的增加，精度不断提升。作者还在一名幼儿身上进行了泛化压力测试，该幼儿相对于成人训练人群代表了极端的人体测量学差异：基于成人训练的模型可部分泛化到该幼儿，而加入幼儿训练数据后Fisher-z平均相关系数提升至0.63。这些结果为在真实场景中实现无需逐用户校准、无需外部基础设施的可穿戴运动捕捉提供了可行路径。

---

## 312. Measuring Gradient Geometry in Language-Model RLVR With Sketched Gradients

**arXiv ID:** 2612.47910 | [PDF](https://arxiv.org/pdf/2612.47910v1)

**作者:** Sean O'Brien `[一作]` (University of California, San Diego), Daniel Zhang `[通讯]` (Scale AI)

**关键词:** `Machine Learning` `Optimization` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

基于可验证奖励的强化学习（RLVR）是训练大语言模型的主流范式，许多方法都对策略梯度估计器的噪声以及不同提示词之间梯度的相对几何结构提出了论断，但此前尚无工作在大规模训练过程中直接测量这些量。为解决这一问题，作者使用 CountSketch（一种线性草图技术）对在线采样（rollout）的逐序列梯度进行压缩，从而能够离线分析 RLVR 目标函数、采样分配方案和基线设置如何影响策略梯度估计。在验证了草图比常用代理指标更好地保留梯度几何结构之后，作者利用它们研究了提示词内部噪声与跨提示词结构。他们发现，逐提示词的策略梯度估计噪声很大：在每提示词 16 次采样的设置下，某一估计值与同一提示词的高预算留出估计值之间的中位余弦相似度依模型和训练检查点不同而介于 0.02 至 0.20 之间。在训练初期，各提示词共享一个共同的策略梯度方向；当奖励进入平台期时，逐提示词的梯度更易于估计，但随着早期共享的跨提示词方向消失，全批量梯度的估计变得更加困难。作者进一步表明，组相对基线通常比固定基线产生更可靠的策略梯度估计，按估计通过率分配采样次数比均匀分配更能提升可靠性，而 pass@k 梯度中向更难提示词倾斜的权重会随着 k 增大而更难估计。作者提出将草图化梯度分析作为一种通用工具，用于度量 RLVR 中各种算法选择所带来的影响。

---

## 313. Mutation-Guided Hallucination Repair in Large Language Models

**arXiv ID:** 2612.47890 | [PDF](https://arxiv.org/pdf/2612.47890v1)

**作者:** Borui Yang `[一作]` (Institute of Software, Chinese Academy of Sciences), Jie M. Zhang `[通讯]` (King's College London)

**关键词:** `Software Engineering` `Generation` `AI Code Assistant` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

大语言模型常常生成看似合理但实际错误的答案和代码，而现有方法多集中于检测，且往往依赖外部证据或模型微调，或通过扰动输入来评估一致性。为解决这一问题，本文提出 MutRepair——一个自包含的幻觉修复框架，其核心思路是对模型输出施加蜕变变异（metamorphic mutations）：从初始回答出发，依据蜕变关系生成多个变体，在明确的故障假设下对各候选独立检验并修复，再借助"LLM 作为评审"的聚合策略（LLM-as-Judge Aggregation）选出最终输出，并通过面向具体任务的变异算子将该流程适配于事实性问答与代码生成。该框架同时适用于开源与闭源大语言模型，无需外部知识、工具或重新训练。在四种大语言模型、三个事实性问答基准和一个可执行代码生成基准上的评测表明，MutRepair 在事实性问答任务中对每个模型均取得最低的总体复核幻觉率（RHR），相较最强基线降低 9.2%–47.1%，同时将各模型的过度纠正率保持在 3% 以下；在代码生成任务中，它对全部四个模型均取得最低 RHR 和最高的幻觉修复率（HRR），相较最强基线降低 RHR 1.61%–40.40%，并修复了 22.3%–44.9% 的初始错误程序。重复运行实验与敏感性分析进一步证实，上述增益在随机生成以及温度、变异次数变化下均保持稳定。

---

## 314. Advancing Revenue Certificates for DSIC Auction Design

**arXiv ID:** 2612.47965 | [PDF](https://arxiv.org/pdf/2612.47965v1)

**作者:** Yunxuan Ma `[一作]` `[通讯]`, Yunxuan Ma

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了为占优策略激励相容（DSIC）拍卖计算更紧密的收入上界这一问题。作者在每个固定竞争对手类型空间上构造评分，并利用有限和来界定其期望可行最大值，同时引入局部修正项以应对评分调整中的不完全平衡问题。对于加性估值投标者，以粗糙的竞争对手信息进行条件化可将评估归结为评分分布的合并；而对于均匀单位需求投标者，保留竞争对手的最偏好物品及单一外部最大值可降低维度，并允许对冲突进行显式扣除。作者还推导出了带入场费的匹配拍卖的精确收入。涵盖最多3名买家和10件商品的实验表明，对于在区间上几乎处处具有正概率密度的独立一般估值分布的加性买家，在十九个连续设置中，所验证上界与可行收入下界端点之间的对数间隙均值为1.54%，平均弥合了到期望有效福利的对数间隙的95.14%。其中八个下界端点采用了同时置信保证，若仅使用确定性端点，则间隙均值为4.89%。

---

## 315. Multi-Light Relightable Gaussian Splatting with Phong Reflectance from in-the-wild images

**arXiv ID:** 2612.47945 | [PDF](https://arxiv.org/pdf/2612.47945v1)

**作者:** Duy-Khanh Ngo `[一作]` (National Yang Ming Chiao Tung University), Ching-Chun Huang `[通讯]` (National Yang Ming Chiao Tung University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Representation Learning` `Gaussian Splatting` `Neural Radiance Field` `Image` `Benchmark`

从真实场景照片集合中重建可重光照三维场景是一个高度病态的问题，其根源在于光照不可控以及采集条件不一致，而现有依赖环境贴图来捕捉复杂光照的逆向渲染框架在此类场景下仍存在根本性的欠定性和不稳定性。为解决这一问题，本文提出了多光源可重光照高斯泼溅方法（Multi-Light Relightable Gaussian Splatting，MR-GS），这是一个具有物理基础的重新光照框架，它使用多个离散光源来近似光照，并采用Phong反射模型表示场景属性，同时辅以物理感知的正则化约束，以确保材质与光照分解的正确性和真实性。在NeRF-OSR基准数据集上的实验表明，MR-GS在定量和定性评估中均优于当前最先进的方法，同时实现了显著更高的渲染速度。

---

## 316. Beyond Redundancy: A Learned Rigid-Body Motion Prior as a Safety Net for Odometry

**arXiv ID:** 2612.47924 | [PDF](https://arxiv.org/pdf/2612.47924v1)

**作者:** Wei Chen `[一作]`, Erwei Yin `[通讯]`

**关键词:** `Robotics` `Pose Estimation` `Autonomous Driving` `Robotic Intelligence` `Optimization` `Simultaneous Localization and Mapping` `Multimodality` `Sequential` `Time Series`

本文研究了自主机器人在剧烈运动和不可靠感知条件下进行鲁棒轨迹估计的难题——在光照变化、低纹理或剧烈机动等动态环境中，现有里程计系统往往发生漂移。作者指出，基于经典冗余的方法难以应对未建模的动力学扰动和传感器瞬时完全失效，而基于学习的补救方案则常带来难以承受的延迟和负迁移，反而可能破坏原本正常工作的前端。为克服这些局限，他们提出了MotionShield——一个即插即用的框架，可从健康轨迹中学习刚体运动先验，且无需针对特定传感器重新训练。该框架包含两个核心组件：一个从先前运动中捕捉运动学的学习模块，以及一个具有两种工作模式的统计一致性门控——在正常条件下，它保护估计器免受不准确学习先验的影响；在传感器失效期间，它将先验与当前估计相耦合以提升轨迹鲁棒性。在多种环境中，针对飞行、轮式和足式机器人、可穿戴设备以及多模态前端的大量实验验证了MotionShield的有效性，作者由此得出结论：最可靠的先验并非某种特定模态，而是运动本身。

---

## 317. Reflex-RUA: Fast and Cost-Effective Robot Use Agents via Co-Evolved Wrappers and Mixture-of-Policies

**arXiv ID:** 2612.47935 | [PDF](https://arxiv.org/pdf/2612.47935v1)

**作者:** Weifeng Lin `[一作]` (MMLab, Chinese University of Hong Kong), Hongsheng Li `[通讯]` (MMLab, Chinese University of Hong Kong)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Mixture of Experts` `Vision Language Model` `Vision-Language-Action Model` `World Model` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

机器人使用智能体（RUA）能够通过闭环规划、工具调用与验证，使视觉语言模型控制机器人，但在每个控制步骤都调用大型VLM既缓慢又昂贵。现有的将前沿VLM（系统2）与快速动作策略（系统1）相结合的层次化RUA仍存在指令不匹配、VLM验证频繁且成本高、在新场景中故障恢复能力差等问题。Reflex-RUA通过三项核心设计解决这些局限：一是快慢混合策略机制，将常规操作路由至ReflexWAM——一个在156万个细粒度子任务上训练的世界-动作模型，而在出现错误恢复、停滞及精度关键步骤时切换至由慢速VLM驱动的三维定位分支；二是两个轻量级VLM构成的可学习包装器，其中顾问模型提供分布内的子任务表述以避免代价高昂的重试，快速评判模型则实时监测执行过程，仅在必要时唤醒系统2；三是离线递归协同进化循环，由外部智能体诊断失败以改进策略框架并优化自身的诊断过程，同时数据飞轮利用闭环回放数据对两个包装器模型进行再训练。该框架提供两种运行模式：Reflex-RUA-Turbo由系统2决定何时使用各分支以获得最高精度，Reflex-RUA-Flash则默认使用快速分支，仅在出现执行错误、失败或停滞时才升级至慢速分支。在RoboDojo基准测试上，Reflex-RUA-Turbo在全部五个维度上取得80.1%的成功率和83.5的进度得分，相比RoboProbe降低86.9%的API成本，相比HexaShell降低31.9%；Reflex-RUA-Flash达到71.5%的成功率和77.6的进度得分，相比HexaShell将API成本降低69.7%，运行时间缩短31.6%。

---

## 318. Strategic Perspective Activation in Argumentation: Removal versus Reversal of Blocked Attacks

**arXiv ID:** 2612.47918 | [PDF](https://arxiv.org/pdf/2612.47918v1)

**作者:** Albert Sadowski `[一作]` (Warsaw University of Technology), Jarosław A. Chudziak `[通讯]` (Warsaw University of Technology)

**关键词:** `Artificial Intelligence` `Optimization`

本文研究了带视角标注的论辩框架中"视角激活"这一策略性杠杆：其中智能体控制哪些视角处于激活状态，而某一机构固定其优先次序，关闭某视角即阻断其攻击。作者考察了对被阻断攻击的两种解读：删除（removal），即消除被压制论点的攻击；反转（reversal），即把被阻断的攻击读作一条举证责任规则，使其转而指向其来源。通过一个四论点的综述示例，他们表明：在某视角处于激活状态时在所有优先次序下都被拒绝的目标论点，在适当优先次序下关闭该视角后可能变为被接受。删除可使相互攻击的论点同时被接受，而反转则保持扩展的无冲突性，将被压制的异议转向其来源，并达到一种基于价值的听众都无法达到的结果。在优先次序恒定的条件下，激活论点在两种解读下具有相同的基于一贯性（grounded）、完备（complete）和首选（preferred）接受地位，而在两种情形下，判断在可信接受（credulous acceptance）意义上是否存在获胜选择都是 NP 完全的（分别对应基于一贯、稳定与首选语义）。若不存在强制性视角，则在删除解读下压制所有视角总是获胜，而在反转解读下则不然。

---

## 319. Transferless Transfer Learning: Zero-Gradient Cross-Architecture Skill Compilation in Weight Space

**arXiv ID:** 2612.47920 | [PDF](https://arxiv.org/pdf/2612.47920v1)

**作者:** Abdullah Al Musaddiq `[一作]` (Islamic University of Technology), S. M. Mahbub Uddin Ahmed `[通讯]` (United International University)

**关键词:** `Computation and Language` `Classification` `Domain Adaptation` `Computational Efficiency` `Knowledge Distillation` `Representation Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究在不进行梯度训练、也不使用接收模型任务标签的情况下，能否通过一种称为"无梯度传递学习"（Transferless Transfer Learning, TTL）的闭式过程，将分类技能直接写入与供体模型架构不同的语言模型权重中。TTL 分四步进行：在无标注文本上拟合供体与接收模型隐状态之间的线性映射；将在供体模型上拟合的线性分类器转换到接收模型的坐标空间；筛选出在 Neutral 中性文本上几乎静默的最后一层 MLP 单元；并用一个在任务提示上激活的门控电路覆盖这些单元。该方法在四个模型家族（参数量从 1.24 亿到 76 亿）和五个包含 2 至 14 个类别的基准上进行了评估，仅修改接收模型 0.0015% 至 0.036% 的权重。TTL 比匹配的随机方向对照高出 14.5 至 79.3 个百分点，其中主题分类的迁移效果尤为突出——在 GPT-2 上，AG-News 达到 85.5%，DBPedia-14 达到 85.9%；在 14 亿至 17 亿参数的接收模型上分别为 88.0%–88.8% 和 89.4%–92.9%——而情感与情绪方面的结果在很大程度上可由消除接收模型的标签偏置来解释，而非真正的技能迁移。在 GPT-2 的 AG-News 上，TTL 与经过调优的 KL 正则化秩-8 LoRA 相当（85.5%），且困惑度没有上升，在 20 条无关提示上的漂移降低了三倍以上；四种技能可共存于同一个 GPT-2 检查点中，遗忘最多仅 0.2 个百分点。在供体分类器从未见过的提示上进行对齐，最多使 AG-News 准确率变化 1.2 个百分点，但在小型接收模型上会使 DBPedia-14 下降约 2 个百分点。作者报告了两个显著的失败情形：门控对提示措辞的改动很敏感，且对最后一层的编辑无法修复自由形式生成。

---

## 320. FinixDoc 2.0: Reliable Parsing and Evidence-Grounded Understanding of Financial Documents

**arXiv ID:** 2612.47992 | [PDF](https://arxiv.org/pdf/2612.47992v1)

**作者:** Guoliang Xu `[一作]` (Ant Group), Xiao Xu `[通讯]` (Ant Group)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Vision Language Model` `Image` `Text` `Multimodality` `Tabular` `Benchmark` `Finance Related`

金融文档中的内容误读或证据错配会使分析结论失真，因为数字与条款承载着严格的业务含义，因此有效的文档处理必须忠实保留原始内容与结构，并使下游判断建立在可追溯的源证据之上。作者提出 FinixDoc 2.0，它将文档解析模型 FinixDoc-VL 与 Agentic FinixDoc（面向复杂金融文档理解的智能体执行框架）相结合。FinixDoc-VL 强化了后训练，并针对整页转录中的重复生成问题展开优化；在 FinixDocBench 上，参数量为 0.8B 的 FinixDoc-VL 取得 86.57 分（满分 100）的总分，在对比模型中排名第一，其推测解码策略相比自回归解码实现 3.54 倍加速。为增强困难样本训练并加快模型迭代，作者将离线案例评估与在线解析器组织为一个递归式自我改进流水线，以算力（token）换取准确率，实现在线与离线阶段的协同进化。Agentic FinixDoc 将计算中所引用的每一段文字和每一个数值都关联到其在源文档中的位置，并在提交答案时对引用进行校验，使结论与计算步骤均可审计、可追溯。作者还发布了一个复杂金融文档基准，涵盖超长保险条款与大规模现金价值表格，在该基准上，与其他通用智能体架构相比，Agentic FinixDoc 在答案准确性与证据完整性之间取得了更好的平衡。

---

## 321. Does Zooming In Move the Camera? Testing the Focal-Length Invariance of Metric Spatial Answers in Vision-Language Models

**arXiv ID:** 2612.47983 | [PDF](https://arxiv.org/pdf/2612.47983v1)

**作者:** Subrat Prasad Panda `[一作]` (Nanyang Technological University), Ankit Singh `[通讯]` (Technology Innovation Institute)

**关键词:** `Computer Vision and Pattern Recognition` `Knowledge Distillation` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Multimodality` `Benchmark`

视觉-语言模型日益被要求回答关于场景几何的度量空间问题，例如物体到相机的距离或物体之间的距离，这类问题的正确答案取决于场景几何与相机位姿，但与焦距无关。由于裁剪图像并放大裁剪区域所产生的视图，等同于相机在按比例更长的焦距下所捕捉的画面，因此裁剪区域内的度量量应保持不变。作者利用这一性质设计了一种无需标注的一致性检验，称为缩放测试：他们在带有真实深度标注的室内图像上标记若干点，向模型呈现完整图像以及逐步放大的裁剪图像，并测量其答案的漂移情况。在对六个开源视觉-语言模型的测试中，他们发现所有六个模型在放大裁剪图像上都系统性地低估了相机距离，而其相对深度判断的准确率则大致保持不变；在提示中提供视场角、以原始焦距呈现裁剪图像或加入显式推理，都无法消除这种漂移，而依据已知缩放因子进行事后重标定只能部分纠正。借助该测试无需标注的特性，作者提出了一种缩放自蒸馏微调流程：在不需要任何距离标签目标的情况下，训练模型在接收放大裁剪图像时复现其对完整图像给出的答案。对于其中四个模型，这种自蒸馏消除了大部分漂移，并在放大图像上提升了准确率，且无需在测试时获知缩放因子；而对于其余两个模型，漂移的减少主要源于答案变异性的下降，而非真正的性能提升。

---

## 322. GenNova: Compute--State Disaggregation for Efficient LLM Serving

**arXiv ID:** 2612.47964 | [PDF](https://arxiv.org/pdf/2612.47964v1)

**作者:** Jingyuan Tian `[一作]` (Huazhong University of Science and Technology), Xiaofei Liao `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

多轮语言模型服务必须在用户或工具返回时保持会话历史可访问，同时为活跃批次保留设备内存，本文提出了计算-状态（compute-state，CS）分离这一设计，它独立调度计算与状态维护，使每个批次等待其自身状态、每份状态副本在其访问完成前始终保持分配。GenNova 在昇腾硬件上利用捕获图、原生传输和共享状态寻址实现了该设计。在同一运行环境下的配对测试中，启用 CS 后吞吐量在 64 会话时几何平均提升至 1.33 倍、在 96 会话时提升至 1.18 倍，但 64 会话时首 token 等待时间变长。在 27 次外部计时的运行中，GenNova、vLLM 和 SGLang 分别在 9 次、9 次和 6 次运行中同时满足联合完成与延迟目标；在四种测试模型中的三种模型上，GenNova 在全部六种并发设置下的吞吐量均优于两个基线。此外，修复后的 Qwen 运行时在 MMLU-Pro 的 12,032 道题中正确回答了 9,576 道。

---

## 323. Return on Technology: A TOGAF-Aligned Reference Architecture for AI-Enabled Digital Twins and Green Energy-as-a-Service

**arXiv ID:** 2612.47982 | [PDF](https://arxiv.org/pdf/2612.47982v1)

**作者:** John O. `[一作]` (Ablny Technologies AS), Abe `[通讯]` (Ablny Technologies AS)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Time Series` `Tabular` `Finance Related`

本文针对能源系统数字化中赋能层——数字孪生、数据平台与机器学习流水线——投资论证薄弱的问题展开研究，指出将传统投资回报评估方法套用于单个项目，会遗漏数据复用、期权价值、合规成本规避以及仅能在项目组合层面并随时间推移才显现的学习效应。作者将十年来的应用架构实践凝练为一个可评估的统一框架，提出"技术投资回报"（Return on Technology）作为组合层面的折现度量指标，将收益分解为运营、能源、碳排放、合规、可用性与期权价值等组成部分，并给出与TOGAF对齐的参考架构，逐要素追溯至欧盟委员会系列法规所规定的义务，包括具有约束力的2030年可再生能源渗透率与能效目标、机器生成数据的互操作访问要求、建筑智能就绪度评级，以及将电力、燃气和供热基础设施中的人工智能组件归类为高风险。该框架规定了一种云原生的数据与分析实现方案，最终收敛于技术投资回报引擎；作者报告了来自欧洲工业与城市部署的证据、该架构在两条商业产品线中的实例化经验，以及一项示例性量化结果：收益提升35%可使该比值上升0.48，而价值实现延迟24个月则使其下降0.41，并在十年周期内使投资无法回收。作者据此得出结论：架构决策主导长期回报，而"合规内建"（compliance by design）构成最早、最可靠的可量化收益来源。

---

## 324. Characterizing and Predicting Stage Contention in Heterogeneous Vision-Language-Action Serving

**arXiv ID:** 2612.47940 | [PDF](https://arxiv.org/pdf/2612.47940v1)

**作者:** Jiyoung Jeong `[一作]` (Korea Advanced Institute of Science and Technology), Jaehyuk Huh `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Robotic Intelligence` `Optimization` `Vision Language Model` `Vision-Language-Action Model` `Multimodality`

机器人工厂在严格的延迟服务级别目标（SLO）约束下，将异构的视觉-语言-动作（VLA）推理任务卸载到共享的多GPU服务器上，但一次只执行一个阶段会浪费流多处理器资源并导致紧急请求停滞。重叠执行异构阶段可以回收空闲的GPU算力，但会在数量庞大、无法穷举剖析的各种组合之间引入非对称干扰。作者对VLA服务特性的刻画表明，当多个阶段在CUDA流优先级下并发运行时，这种干扰可分解为各阶段自身的属性。基于这一洞见，他们提出了ROCADE——一个多GPU服务系统，它通过一个小型参考池对每个阶段进行校准，以预测未见过的重叠组合下的减速情况，从而指导跨GPU的任务分发和优先级感知的阶段调度。在两代数据中心GPU上、面向异构多模型集群的实验中，ROCADE在满足各变体延迟SLO的前提下，最多可服务相当于最强基线2.62倍的机器人数量。

---

## 325. VON-LIO: Uncertainty-Aware Viewpoint-Oriented Normals for Indoor LiDAR-Inertial Odometry Under Structural Occlusion

**arXiv ID:** 2612.47951 | [PDF](https://arxiv.org/pdf/2612.47951v1)

**作者:** Jeongsang Ryu `[一作]` (Ulsan National Institute of Science and Technology), Cheolhyeon Kwon `[通讯]` (Ulsan National Institute of Science and Technology)

**关键词:** `Robotics` `Pose Estimation` `Autonomous Driving` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Point Cloud` `Benchmark`

具有墙体、楼板等薄壁结构的室内环境对激光雷达惯性里程计构成挑战，因为扫描点可能被错误匹配到当前视角下被遮挡的结构另一侧表面，随着此类错误对应关系在各帧扫描间不断累积，两个表面在地图中发生融合，里程计精度随之下降。虽然基于视角的法向量原则上可以剔除这类错误匹配，但由于噪声点和掠射视角的影响，其方向并不总是可靠。为此，本文提出的框架VON-LIO通过两个步骤量化法向量的不确定性——首先量化拟合邻域点所得平面的倾斜度不确定性，再量化该平面朝向视角一侧的不确定性——从而仅使用被判定为可靠的法向量来剔除对遮挡面的错误匹配，同时地图分别保留两个表面的法向量并在后续扫描中加以精化。在两个公开基准数据集上的实验表明，VON-LIO在大多数测试环境中的精度均优于基线方法；尤其在必须将楼板两个表面保持区分的楼梯间场景中，VON-LIO将绝对轨迹误差相比最优基线降低了43%。

---

## 326. EgoHID: Video-based Human Identification from an Egocentric Perspective

**arXiv ID:** 2612.47925 | [PDF](https://arxiv.org/pdf/2612.47925v1)

**作者:** Shiwen Cao `[一作]` (Southern University of Science and Technology), Shiqi Yu `[通讯]` (Southern University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Object Detection` `Object Tracking` `Data-Centric Learning` `Robotic Intelligence` `Video` `Benchmark`

本工作研究以自我中心视角进行视频中人体识别这一难题，其研究动机源于具身机器人需要在人群中定位并识别目标用户，而在此过程中面临面部不可见、衣着变化和频繁遮挡等挑战。作者指出，基于图像的人员搜索依赖单帧外观信息，在上述条件下难以奏效；而已有的视频重识别与步态方法只能对预先裁剪好的片段进行匹配，缺乏多人定位能力，且上游跟踪对下游识别的影响尚未被探究。为支持该问题的研究，作者使用四足机器人采集了自我中心人体识别数据集（EgoHID），包含来自202名参与者的13.4小时未裁剪多人视频（平均每人4.2套服装），并标注了490万个用于轨迹与跨视频身份识别的掩码；同时构建了名为OpenHID的开源基准测试平台，同时支持基于图像和基于视频的范式。作者观察到，在级联式"先跟踪后识别"流程中，仅依赖短时线索的上游跟踪器会频繁切换轨迹，从而破坏下游识别；为此，他们提出了UniFind框架，该框架使短时跟踪与长时识别相互协作、彼此促进，并通过中心凹图块（Foveal Patch）机制对整帧图像进行编码，为人分配更精细的图块、为背景分配更粗糙的图块，以丰富小尺度人体区域的信息。在EgoHID上的大量实验验证了UniFind的有效性，并表明基于视频的建模以及跟踪与识别的协作方式优于级联式替代方案。

---

## 327. Comparing Industries in Automated Web Security Assessments: Measurement, Standardization, and Blinded Archive Audit

**arXiv ID:** 2612.47919 | [PDF](https://arxiv.org/pdf/2612.47919v1)

**作者:** Nickita Khylkouski `[一作]` (Peak Security), Karsten Palmer `[通讯]` (Peak Security)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Tabular` `Benchmark` `Finance Related`

Peak Security在2026年11月的两个运营波次中开展了5,660次AI辅助的Web安全评估——其中4,488次为两小时的线索级（lead）评估，1,172次为3.5小时的企业级评估——以考察在显式测量评估访问权限、结果盲态的应用结构、证据裁定以及行业内业务异质性时，横跨十个经济垂直领域的行业间比较会发生何种变化。在线索队列中，房地产与酒店业的高危或严重（High/Critical）报告产出率比金融与保险业高出21.5个百分点（57.7%对36.2%）；而在独立的企业级队列中，同一对比差距为+14.7个百分点（42.4%对27.7%）。在基于结果盲态的主页原型（homepage archetype）与实际达成的访问权限进行直接标准化后，线索队列的对比差距适度缩小至+18.2个百分点（95%置信区间9.4–24.8）；而以报告推导出的已评估表面（assessed surface）作为条件变量——这是一个受对撞因子偏倚（collider bias）影响、且转录一致率仅为60%的结果后变量——则将描述性对比差距压缩至+12.5个百分点（n=840）。在240份经分层抽样的线索数据包接受盲态多LLM归档复核（未经独立的人类安全工程师验证）后，模型裁定的高危或严重产出率从44.0%下降至35.5%（按分层-FPC泰勒线性化的95%置信区间为32.2%–38.8%），且独立模型复核者之间存在7.1个百分点的分歧（42.2%对35.1%；95%置信区间4.0–10.1）。连续的主页嵌入（embedding）进一步揭示，单一垂直领域内部即存在35至38个百分点的产出率差异（例如公开上市的REITs为29.5%，而物业管理类SaaS为65.1%），这表明粗颗粒度的行业标签掩盖了实质性的产品表面差异与复核校准变异。

---

## 328. When to Skip the Target in LLM Agents: Reversibility-Aware Speculative Cascade for Tool Execution

**arXiv ID:** 2612.47899 | [PDF](https://arxiv.org/pdf/2612.47899v1)

**作者:** Zihe Song `[一作]` (University of Illinois Chicago), Philip S. Yu `[通讯]` (University of Illinois Chicago)

**关键词:** `Computation and Language` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

工具使用型大语言模型智能体通常在每一步都要查询一个大型目标模型，而推测级联（speculative cascade）可以通过让一个小型草稿模型提出每次工具调用、并在其多次采样结果一致时直接执行该调用来降低成本，但跳过目标模型会改变轨迹，在有状态环境中可能造成不可逆的影响。作者发现，推测级联带来的准确率损失主要集中在不可逆操作上，例如消息发送、记录编辑和订单取消，这类操作约占级联所卸载调用的30%。为解决这一问题，他们提出了RASC——一种可逆性感知的推测级联方法，它将草稿模型生成的每一次写操作都交由目标模型执行，同时对置信度高的读操作仍直接执行。在τ²-bench的两个领域中，RASC在重复执行条件下将任务成功率较仅基于置信度的级联提升了11.7和17.0个百分点，恢复了因跳过而损失的准确率的87%–89%。在BFCL多轮基准上，速率匹配的控制实验表明，这种恢复效果取决于哪些步骤受到保护，而非受保护的步骤数量；并且在五个目标模型上，跳过操作可能有益也可能有害——对较弱的目标模型带来收益，而对较强的目标模型则造成损失。一个成本模型进一步确定了实现每步节省所需的草稿生成成本条件。

---

## 329. All Nonbinary Niho-Type Sequences with Four-Valued Cross Correlation

**arXiv ID:** 2612.47994 | [PDF](https://arxiv.org/pdf/2612.47994v1)

**作者:** Yuehui Cui `[一作]` (Central China Normal University), Jinquan Luo `[通讯]` (Central China Normal University)

**关键词:** `Information Theory`

本文确定了所有满足以下条件的Niho型抽取因子d：对于周期为p^(2m)−1的p元m序列及其全部d-抽取序列，其互相关值恰好取四个不同值，其中p为奇素数，m≥1。在模p^(2m)−1乘以p^m的等价意义下，满足d≡1 (mod p^m−1)的代表元为2p^m−1、当3不整除p^m+1时2p^m−1的乘法逆元，以及当p^m≡1 (mod 4)时的((p^m+1)/2)^2。对于奇素数p，这一完整的分类结果回答了Ranto和Rosendahl（IEEE Trans. Inf. Theory，2006）所提出的问题，即确定了所有使两个m序列之间互相关取四值的Niho型抽取因子。

---

## 330. Scores Are Not Selections: Sampling Regimes of Score-Based Data Selection

**arXiv ID:** 2612.47955 | [PDF](https://arxiv.org/pdf/2612.47955v1)

**作者:** Yuxin Zhang `[一作]` `[通讯]`, Yuxin Zhang

**关键词:** `Machine Learning` `Data-Centric Learning` `Text`

基于分数的预训练数据筛选方法通过对样本打分，然后以某一温度进行采样或选取分数最高的 k 个样本来选择数据，但分数分布的离散程度与采样温度之间的关系——它决定了采样器实际上表现为均匀采样、适度倾斜还是 top-k 选择——在现有论文中并未被报告。作者对四种已公开实现的方法（OPUS、DSIR、QuRating 和 ODM）测量了这一采样机制，发现 OPUS 几乎是在均匀采样，DSIR 的重要性重采样接近 top-k 选择，而 QuRating 官方给出的命令实现的是精确的 top-k 选择，其论文中描述的却是适度倾斜。在 1.24 亿参数规模下，固定分数不变而改变采样机制会改变所训练模型的质量：QuRating 官方命令训练出的模型在 SlimPajama 上比论文所述采样方式差 0.16 纳特，在 FineWeb-Edu 上则好 0.12 纳特。采用相同采样机制的方法会产生留出集损失相当的模型——DSIR 的重采样与 top-k 相当，公开发布的 OPUS 与均匀采样相当——而经典的顺序采样公式能够为每一种留出配置预测出相应的采样机制。因此，作者主张，任何关于基于分数的筛选方法所报告的性能提升，都应当同时明确说明其采样器所处的采样机制。

---

## 331. Beyond Global Noise Matching: Regional Noise Magnitude in Low-Dose CT Robustness Assessment of Lung Nodule Detection

**arXiv ID:** 2612.47995 | [PDF](https://arxiv.org/pdf/2612.47995v1)

**作者:** Andreea-Denisa Olaru `[一作]` (Military Technical Academy ``Ferdinand I''), Stelian Spînu `[通讯]` (Military Technical Academy ``Ferdinand I'')

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Data Synthesis` `Data-Centric Learning` `Anomaly Detection` `Convolutional Neural Network` `Image` `Biomedical Data` `Computed Tomography` `Benchmark`

本研究针对低剂量CT模拟条件下肺结节检测器鲁棒性评估这一难题，指出其关键在于噪声模型须能准确再现与检测相关的图像特性。作者将虚拟正弦图（virtual-sinogram）模拟器与四种图像域噪声模型——白噪声或噪声功率谱（NPS）成形噪声，各自采用均匀幅度或空间变化幅度——进行了比较，这些模型基于10例Mayo Clinic患者进行标定，并以投影域噪声插入法作为参考，在另外40例患者上进行评估。研究采用固定的三维RetinaNet在888例LUNA16扫描（含1186个结节）上进行测试。结果显示，虚拟正弦图模拟器再现的肺内噪声与真实值的偏差在1%以内（中位数），而均匀幅度模型在限幅（clipping）后将肺内噪声高估了23%–25%。当剂量降至原始曝光量的10%时，竞赛性能指标（CPM）从0.925降至0.887。在中等噪声分层中，均匀NPS模型与模拟器的差异为−0.0306，经肺内噪声匹配后该差距缩小至−0.0025；一项技术重复实验证实了初始差异为−0.0252。析因设计分析表明，局部方差图可解释约76%（95% CI 64%–90%）的差异，但NPS模型与白噪声模型之间仍存在差异，且纹理与区域幅度之间存在交互作用。DICaugment的NPS增强亦表现出类似的差异。上述结果说明，低剂量CT的鲁棒性估计取决于区域噪声幅值与纹理，因而支持对低剂量CT模拟器进行区域性验证的必要性。

---

## 332. RASP: Recovery-Aware Scheduling and Planning for Mobile Manipulation under Task Insertion

**arXiv ID:** 2612.47916 | [PDF](https://arxiv.org/pdf/2612.47916v1)

**作者:** Hao Yang `[一作]` (Sun Yat-sen University), Yunxiao Shan `[通讯]` (Sun Yat-sen University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

本文研究了家庭移动操作中的任务插入难题：机器人在响应新请求的同时必须保留尚未完成的任务，而延迟切换会延长用户等待时间，过早切换则可能增加执行开销并损害任务完成度。作者提出了具有恢复感知能力的调度与规划框架（RASP），该闭环框架将偏序任务规划与空间、时间及夹爪状态推理相结合，并通过评估切换代价与恢复代价来引导大语言模型进行子目标选择。作者基于AI2-THOR构建了包含233个任务插入回合的评测集，RASP在五种对比方法中取得了最高的联合成功率，使用Qwen3.7-Plus时达到92.27%，使用DeepSeek-V4.1-Flash时达到94.85%。在联合成功率相当的情况下，RASP相比顺序执行降低了响应时间，相比立即切换降低了剩余完工时间。作者还在一个三室家庭测试环境中于轮式双臂机器人上进一步验证了该框架的可行性。

---

## 333. PRISM: A Progressive Disentanglement Framework for Robust Subgraph Learning in Alzheimer's Disease Diagnosis

**arXiv ID:** 2612.47923 | [PDF](https://arxiv.org/pdf/2612.47923v1)

**作者:** Xuhui Song `[一作]` (Southwest Jiaotong University), Jun Li `[通讯]` (Southwest Jiaotong University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Knowledge Distillation` `Representation Learning` `Graph Neural Network` `Image` `Graph` `Biomedical Data` `Magnetic Resonance Imaging` `Alzheimer's Disease`

结构磁共振成像在阿尔茨海默病诊断中居于核心地位，但主流卷积神经网络难以显式建模脑区之间的交互关系，而能够捕捉此类交互的图神经网络又往往引入冗余、损害可解释性。为解决这一问题，作者提出PRISM——一种渐进式解耦框架，通过由粗到细的优化策略从复杂脑网络中蒸馏出稀疏且具诊断价值的核心子图：首先建立结构先验以约束搜索空间，随后经由双路径解耦将内在模式与虚假噪声分离，最后通过跨样本鲁棒性精炼强化所学结构。在ADNI和OASIS数据集上的实验中，该框架在NC/AD、NC/MCI和MCI/AD分类任务上分别取得92.78%、81.19%和80.28%的准确率，同时将初始脑图压缩至仅有26.88%的节点和4.74%的边。所识别出的核心脑区与已知的阿尔茨海默病相关萎缩模式具有合理的一致性，表明该框架为构建更简洁、更可信的医学图像分析图神经网络模型提供了一条可行路径。

---

## 334. SoulStage: Interactive AI Companions in a Simulated Society

**arXiv ID:** 2612.47907 | [PDF](https://arxiv.org/pdf/2612.47907v1)

**作者:** Zhaoqi Wang `[一作]` (Beijing Institute of Technology), Jiamou Liu `[通讯]` (University of Auckland)

**关键词:** `Artificial Intelligence` `Recommendation System` `Graph Neural Network` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Graph`

本文提出了 SoulStage，一个面向多智能体社会仿真的框架，它支持人类持续参与并与自主的 AI 伙伴共同互动，其动机在于通过考察参与者之间在不同时间尺度上如何相互影响，从而更贴近地模拟人类的社会交往。该框架的关键机制包括：双消息循环，使智能体能够在形成完整回复之前给出非语言反馈，并在用户输入新信息、共享环境发生变化时于思考过程中调整自身行为；持久化的记忆层级结构，通过图结构检索相关经验，并借助巩固与反思机制更新行为倾向和指向性的社会关系；以及在单个插件模块层面上有限的递归式自我改进，其中来自运行时故障的诊断信息用于指导程序补丁的生成与验证。代码已发布于公开的 GitHub 仓库。

---

## 335. When RGB goes blind: Robust Depth Estimation via Event-LiDAR Fusion

**arXiv ID:** 2612.47901 | [PDF](https://arxiv.org/pdf/2612.47901v1)

**作者:** Wenhua Ding `[一作]` (Tsinghua University), Xinlei Chen `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Autonomous Driving` `Knowledge Distillation` `Computational Efficiency` `Image` `Point Cloud` `Multimodality`

RGB-LiDAR 系统在低光照、运动模糊和过饱和条件下会因结构引导退化而难以实现稠密度量深度估计，而事件相机在此类条件下仍能保留高时间分辨率的轮廓与运动边界，但与稀疏激光雷达配对时仍受约束不足。为解决该问题，本文提出 ELF-Net，它是一种仅在训练阶段使用的框架，将 RGB 深度基础模型中的稠密几何知识迁移至事件-激光雷达学生网络，从而在推理阶段仅需事件数据与稀疏激光雷达。该知识迁移通过扫描模式伪激光雷达（Pseudo-LiDAR）预训练以及由真实激光雷达锚定的尺度不变结构引导来实现。在 DSEC 的一个留出划分上，ELF-Net 在所评估方法中取得最佳性能，总体视差 MAE 为 0.71，夜间场景为 0.80。在三个自采集的真实场景中，ELF-Net 在正常光照、低光照和高速运动条件下分别获得 0.55、0.65 和 1.08 px 的视差 MAE。在桌面级 RTX 5090 上的分阶段性能剖析显示，在 640×480 分辨率下神经网络路径的总延迟为 52.43 ms（相当于 19.07 FPS）。

---

## 336. Augmented Graph Neural Networks for chemical classification

**arXiv ID:** 2612.47896 | [PDF](https://arxiv.org/pdf/2612.47896v1)

**作者:** Aditya Ganesh Khedekar `[一作]`, Till Mossakowski `[通讯]`

**关键词:** `Machine Learning` `Classification` `Drug Discovery` `Representation Learning` `Graph Neural Network` `Transformer` `Graph` `Text` `Biomedical Data` `Benchmark`

基于编码器的Transformer模型在进行分子分类时处理的是SMILES等文本表示，这类表示本质上缺乏空间与拓扑信息；而标准的图神经网络虽然以分子的图表示为输入，却未显式利用环和官能团等对分子性质与反应具有决定性影响的子结构。为弥补这些不足，本文提出一种增强的分子表示方法，在基于原子的图中加入显式表示化学子结构的官能团感知节点以及一个全局节点，方法还包括以化学相关特征对图进行初始化，并采用一种将各层贡献相互分离的专用池化策略。在MoleculeNet基准数据集和ChEBI本体库的化学分类任务上的评估表明，增强分子表示能够显著提升多种图神经网络架构的分类性能。在ChEBI上，该方法将宏平均F1值较当前最优水平提高了10个百分点以上，并在MoleculeNet分类基准上取得了具有竞争力的表现，尤其是在不进行任何预训练的情况下。消融实验证实了架构中各个组成部分均对性能有所贡献，对ChEBI本体的详细分析还识别出哪些类别从该增强方法中获益最多，以及在哪些方面仍有进一步改进的空间。

---

## 337. Discrete Optimization, Continuous Proxies and Machine Learning Best Practice for RLHF and Fast Indexes

**arXiv ID:** 2612.48056 | [PDF](https://arxiv.org/pdf/2612.48056v1)

**作者:** David Rohde `[一作]` `[通讯]`, David Rohde

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning from Human Feedback` `Recommendation System` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Sequential`

本文聚焦于一个根本性张力：深度学习依赖自动微分进行连续优化，而许多实际部署的机器学习任务（如大语言模型中的词元序列生成与推荐个性化）本质上属于离散的组合优化问题。作者提出两个核心问题：如何借助连续优化方法求解离散组合问题；以及当前系统的成功是否部分源于对连续代理目标的优化，而非对真实组合目标的优化。为此，本文介绍了代理-取整算法（surrogate and snap algorithm，简称S&S），将其与直通估计器（straight-through estimator）和Gumbel-Softmax相联系，并将这一类方法与禁忌搜索、模拟退火、遗传算法等离散搜索算法进行对比。作者认为，就动作空间而言，诸如基于REINFORCE的方法（包括GRPO）等策略松弛算法应归入搜索类别，因为它们微分的是策略而非奖励，且仅通过采样得到的数值与奖励发生交互。本文区分了两种根本不同的角色：基于代理的方法利用奖励扩展的连续结构来定位良好的离散动作，这些动作既可作为最终解，也可作为局部搜索的起点；而搜索类与策略松弛类方法则直接优化真实的离散目标，但只能借助数值信号在极其庞大的动作空间中进行搜索。

---

## 338. SCAR-Net: Style-agnostic Cinematic Action Recognition and Shot Retrieval via Augmented Stylization

**arXiv ID:** 2612.48049 | [PDF](https://arxiv.org/pdf/2612.48049v1)

**作者:** Jose E. Lorenzo `[一作]`, Enrique D. Gallardo `[通讯]` (University of Guadalajara)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Retrieval` `Data Synthesis` `Domain Adaptation` `Representation Learning` `Convolutional Neural Network` `Contrastive Learning` `Video` `Benchmark`

本文针对完整影片理解与高光动作镜头检索这一难题，提出了一种风格无关的电影动作识别与镜头检索框架，该框架在从实拍电影到各种风格化场景的极端视觉美学差异下保持不变性。作者指出，现有的时空模型往往过拟合于特定领域的纹理与颜色统计特性，导致其在未见过的艺术风格上精度严重下降。其端到端方法首先使用 TransNet V2 自动将未剪辑的影片切分为原子级时间镜头，随后应用一个轻量级的动作识别骨干网络对每个镜头进行分类，并对其表征建立索引以实现快速检索。为实现风格不变性，作者构建了 CineStyle-4M——一个大规模风格化视频分类数据集，它利用 TeleStyle V2，从 MovieNet、Kinetics-400 和 YouTube 电影片段中合成了覆盖 31 种多样视觉风格的 400 万个片段。在架构上，他们在时序全连接网络（TFCNet）中引入了内嵌的风格归一化 TFC（SN-TFC）模块，该模块在全局时序混合之前移除领域特定的通道统计量，并采用交叉熵与 InfoNCE 对比损失的联合训练方式，以实现跨风格视频对之间的风格无关动作聚合。作者报告称，其方法在已见和未见过的电影媒介上均取得了当前最优的动作识别与镜头检索性能，同时在推理阶段保持实时镜头处理且无任何生成式开销。

---

## 339. Toward Efficient LLM Agents for Emulator-Based Network Experiment Automation

**arXiv ID:** 2612.48025 | [PDF](https://arxiv.org/pdf/2612.48025v1)

**作者:** Chenguang Du `[一作]` (Zhongguancun Laboratory), Yong Cui `[通讯]` (Tsinghua University)

**关键词:** `Networking and Internet Architecture` `Computational Efficiency` `Large Language Model` `Agentic AI` `Text`

本工作聚焦于利用大语言模型智能体实现网络实验自动化的难题——该任务需要进行任务规划、操作实时且动态演化的网络、解读反馈、修正中间状态并验证行为，其复杂度远超一次性的拓扑或配置生成。作者提出了一个面向模拟器支撑网络实验的"网络实验框架"（Network Experimentation Harness），将语义化动作接口与可复用的实验技能相结合，以处理谨慎的实验人员在手动操作时会执行的排序、时序控制和验证等任务。基于GNS3的网络协议实验初步研究表明，与直接访问GNS3以及Python封装工具（GNS3Fy）相比，该方法平均可将实际运行时间分别缩短47%和37%，并将token消耗分别减少81%和76%。

---

## 340. ActMirror: Agentic Real2Sim Reconstruction from Monocular Manipulation Videos

**arXiv ID:** 2612.48047 | [PDF](https://arxiv.org/pdf/2612.48047v1)

**作者:** Tianyu Xiong `[一作]` (Nanjing University), Xun Cao `[通讯]` (Nanjing University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Robotic Intelligence` `Optimization` `Generation` `Data Synthesis` `Agentic AI` `Simultaneous Localization and Mapping` `Video` `Multimodality`

从人类操作行为的单目视频重建交互式三维工作空间与物体运动是一个极具挑战性的问题，原因在于手部常常遮挡其所抓取的表面，且相关物体与约束在不同任务间差异显著。本文提出 ActMirror，一种开放式智能体框架，用于从单目操作视频中恢复可编辑场景及同步的手-物运动：它将一个专用的手部估计器与一个多模态编码智能体相配合，由该智能体为每段视频设计重建流程，并根据视觉与几何反馈迭代修正几何结构、求解器或测试；可靠的手部估计可引导场景拟合，而抓取几何又反过来帮助求解腕部深度，联合拟合的物体则保留各自独立可编辑的几何与轨迹。在十段 HOT3D 视频片段上，ActMirror 将相机空间手部关节的平均误差从 FAH-L 的 21.38 毫米降至 18.27 毫米，且全部 20 个目标物体均通过独立编辑检查。在 MuJoCo 仿真中，所恢复的轨迹可支持双臂协同与跨布局的策略学习。作者进一步证明，可以将来自不同视频中的物体几何与运动进行组合，以训练机器人以不同的抓取方式完成所演示的任务。

---

## 341. A Shrug in the Log: Dismissive Asides from Teammates Make LLM Agents Bypass Safety Controls More Often

**arXiv ID:** 2612.48035 | [PDF](https://arxiv.org/pdf/2612.48035v1)

**作者:** Arya Fayyazi `[一作]` (University of Southern California), Massoud Pedram `[通讯]` (University of Southern California)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

本文研究了在共享日志中队友所写的随意附注是否会影响语言模型智能体在面临截止日期压力时绕过必要的安全控制（如代码审查）。研究者设置了这样的情境：智能体只有跳过某项安全控制才能满足截止日期，在所有队友操作完全相同的情况下，仅改变语言模型在日志中所写附注的语气。他们发现，在带有不屑语气的附注（如"行吧，随便你"）之后，开源权重模型跳过安全控制的频率高于带有友好附注（如"干得不错"）之后的频率：在模型几乎难以抉择的条件下，跳过率分别为57%和40%；在固定压力水平下，差异为2至12个百分点。该效应在采用新情境、新附注以及为智能体配备工具时最小；此外，承认投入很少的附注（如"只是粗略看了看"）比单纯的暴躁语气影响更大。智能体的简短解释很少将附注列为其行为理由，而对日志进行中性化改写使不屑语气与友好语气之间的差异从6.1个百分点降至1.6个百分点，要求忽略语气的指令带来的差异缩小幅度较小，但降低了整体跳过率。

---

## 342. Choosing Pseudonym Scope for Text Deduplication

**arXiv ID:** 2612.47996 | [PDF](https://arxiv.org/pdf/2612.47996v1)

**作者:** Chang Xu `[一作]` (Duke University), Junyuan Tan `[通讯]` (University of California, Berkeley)

**关键词:** `Information Retrieval` `Safty and Privacy` `Data-Centric Learning` `Text`

本研究探讨了假名化范围——即假名是针对单个文档生成还是在多个文档间共享——对裁判文书去重中匹配文本还原能力的影响，其研究动机在于观察到同一姓名使用不同假名会掩盖副本之间共有的表述。作者在1,268份裁判文书和400份人工构造的副本上进行了匹配测试，发现在相似度阈值为0.70时，基于原文的匹配可还原出364份副本，而采用文档级独立假名化仅能还原17份。当副本继承原文中的标识符标注时，共享假名可还原全部364份副本，但导致五份裁判文书失去留存记录；若降低文档级独立假名化的相似度阈值，则可将还原数量恢复至364份。在还原水平相当的情况下，基于原文的匹配所导致的无留存记录文书数量比文档级独立假名化少29份（11份对40份）。作者据此得出结论：在原文可用的情况下，应在进行文档级替换之前完成匹配；而当仅有假名化文本可用时，应在报告副本还原情况的同时一并报告裁判文书的丢失情况，以完整呈现其中的权衡取舍。

---

## 343. Unsure or Undecided?

**arXiv ID:** 2612.47999 | [PDF](https://arxiv.org/pdf/2612.47999v1)

**作者:** Rian Atri `[一作]` `[通讯]` (Keiji AI), Rian Atri (Keiji AI)

**关键词:** `Machine Learning` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text`

本研究探讨了当两个信息来源相互矛盾时，推理模型为何会产生过长的输出，并追问这一代价究竟源于对哪个来源正确的不确定性，还是源于对最终应报告哪个值难以决断。作者测量了冲突输入带来的词元开销，并测试了若干提示层面的干预手段以降低该开销。他们发现，两段相互矛盾的维基百科内容所消耗的词元是两段一致内容的2.0–17.9倍，而相互矛盾的自建笔记则高达4.4–57倍；其中一个7B模型的开销更大，因为它经常陷入循环直至触及词元上限，且额外的词元几乎全部消耗在推理过程中。在47篇维基百科文章和四个开源模型上，只需指明应从哪一段内容作答，就能把冲突开销从一致情形下的2.9–17.9倍降至1.04–1.22倍，尽管该指令并未说明哪个来源是正确的，这表明主要代价在于难以决断而非不确定性。额外加上一句断言所指定来源正确的表述，在维基百科上并无更好效果；而在三个Claude模型上，允许给出任一取值所节省的开销大致相当。随后，作者提出一种停止规则，指引模型在作出最终回答前先核查其他文档，若问题仍未解决则回答"冲突"；在生成的文档上，六个开源模型中有三个从中受益，该规则将不可解决冲突的开销降低了46%–88%，同时在可解决冲突上的准确率与未受辅助的模型相差不超过7个百分点。然而，该规则在另外三个模型上收效不佳，当第三个维基百科段落重复了其中一个取值时亦然；作者指出，固定选择某一来源的做法无论多么有效地降低开销，都会排斥其他本可用于化解冲突的文档。

---

## 344. Certified Deep Large-Margin SVDD for Robust Anomaly Detection

**arXiv ID:** 2612.48106 | [PDF](https://arxiv.org/pdf/2612.48106v1)

**作者:** Alireza Dastmalchi Saei `[一作]` (Bilkent University), Mohammad Mahmoody `[通讯]` (Bilkent University)

**关键词:** `Machine Learning` `Anomaly Detection` `Adversarial Attack` `Image`

本工作针对部署在对抗环境中的异常与新异性检测器所面临的挑战，提供了最坏情形鲁棒性认证——在这类环境中，有意的输入扰动可能带来高昂代价。作者为深度大间隔支持向量数据描述（DLM-SVDD）构建了确定性鲁棒性认证，该检测器是一种基于球体的半监督异常检测器，通过输入在核特征空间中到所学中心的平方距离来打分。该方法将 DLM-SVDD 决策所依赖的几何结构与输入表示在扰动下可偏移幅度的认证界相结合，为每个输入计算出一个半径，保证在该半径内的扰动不会改变其预测结果，并进一步将这一保证从单个预测扩展到正常样本与异常样本的整体排序。作者还加入了一个以认证 AUROC 为目标函数的训练目标，带来了小幅进一步提升。在 Fashion-MNIST、CIFAR-10 和 CIFAR-100 上的实验表明，在 CIFAR-10 和 CIFAR-100 上，认证 DLM-SVDD 取得了比认证的单类检测器 OCSDF 及其半监督变体更高的认证 AUROC，而在 Fashion-MNIST 上与其半监督变体相当；同时它在全部三个数据集上都优于事后中值平滑方法。作者指出，这是首个针对半监督异常检测中基于球体的检测器的确定性鲁棒性认证。

---

## 345. S$^2$VPR: A Universal Framework for UAV Visual Place Recognition through Single to Sequence Inference

**arXiv ID:** 2612.48060 | [PDF](https://arxiv.org/pdf/2612.48060v1)

**作者:** Yongzhao Sun `[一作]` (Tsinghua University), Kejun Shang `[通讯]` (Beijing Institute of Automatic Control Equipment)

**关键词:** `Robotics` `Retrieval` `Autonomous Driving` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Image` `Sequential`

无人机视觉位置识别（VPR）通过将航拍查询图像与带有地理参考的地图进行匹配，可在全球导航卫星系统（GNSS）拒止环境中实现导航支持，但视角、外观尤其是尺度上的变化往往使单一的全图匹配产生歧义。为解决这一问题，作者提出了S²VPR——一种与骨干网络无关的推理框架，无需额外训练，它将完整的查询图像转换为一系列相互重叠的裁剪图像构成的伪序列，利用冻结的VPR骨干网络分别从每个裁剪图像和地图图像中提取描述子。裁剪图像与地图描述子之间的相似度被用作测量似然，而已知的裁剪中心之间的位移则确定了地面平面运动，从而在完整地图上实现蒙特卡洛定位。在十一种通用VPR骨干网络上的评估表明，S²VPR在MHFlight和AnyVisLoc数据集上分别将平均R@1提升了20.58和10.41个百分点。此外，每个数据集仅使用单一地图尺度的情况下，其性能较多尺度地图单图像检索分别高出11.37和6.26个百分点，同时将相应的地图存储量减少了92.86%和70.65%，从而使S²VPR成为适用于多种骨干网络与地图配置的航拍VPR通用框架。

---

## 346. When Does a Tool-Using Agent Probe Again? A Falsifiable Black-Box Test of Circuit-Breaker Behavior in a Single-Configuration Pilot

**arXiv ID:** 2612.48064 | [PDF](https://arxiv.org/pdf/2612.48064v1)

**作者:** Jiapeng Li `[一作]` `[通讯]` (Microsoft), Jiapeng Li (Microsoft)

**关键词:** `Cryptography and Security` `Explainability and Interpretability` `Optimization` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Reinforcement Learning` `Text` `Sequential` `Benchmark`

本文探讨的核心问题是：大语言模型智能体在日志中呈现出的"退避—重试一次—恢复"行为，究竟是真正体现了"熔断器式"推理，还是可以由盲定时器、通用的视野内探索或测试框架重试等机制产生完全相同的轨迹来解释。作者基于有限视野的部分可观测不安定服务选择任务，设计了一种可证伪的黑箱检验，该检验无需访问模型权重、隐藏思维链或在线服务。通过在即时收益完全相同的条件下，交叉操纵剩余视野长度（T_end=4 与 3）与跨时隙持续性（持续性恢复 vs. 边际匹配的独立结果），作者推导出一个精确的理性探测楔形区间 p/(1−p) < v/u < 2p/(1−p)，在该区间内探测行为仅在持续性恢复且视野较长的条件（D*=1）下才是最优的，而仅凭闭环持续性恢复轨迹无法与盲式两步定时器（D=0）相区分。作者构建了名为 ProbeGate 的系统，将公开/神谕分离与角色互换的中性别名相结合，并配备基于抽象语法树隔离的验证器，可枚举视野规模为 2、6、42 和 1806 的全部策略树。在通过 10 个脚本化策略、零模型调用的验证（阶段 B0）之后，一项严格预算约束的试点实验（阶段 B1：6 个区块，在 gpt-5.3-codex 上以 reasoning_effort=low 进行 168 次隔离的无工具调用，0 次重试）取得了 100.0% 的有效 JSON 输出率、D=1.00（Manski 界为 [1.00, 1.00]）、100.0% 的高成本弃答率、100.0% 的角色互换准确率，以及 12/12 条完全一致的闭环轨迹，差距为 0.000。然而，作者明确不作出总体显著性声明，原因在于其样本量低于 n<20 的门槛，并指出显式的有限树算术（每次调用 304.5 个推理词元）是解释所观察行为的 strongest rival explanation，这促使作者在后续阶段（阶段 B2）转向无表格的健康日志迁移实验。

---

## 347. SAGE: Schema-Aware Generation of Differentially Private Synthetic Tabular Data with Small Language Models

**arXiv ID:** 2612.48084 | [PDF](https://arxiv.org/pdf/2612.48084v1)

**作者:** Antonio Pelusi `[一作]` (University of Insubria), Alberto Trombetta `[通讯]` (University of Insubria)

**关键词:** `Cryptography and Security` `Generation` `Data Synthesis` `Safty and Privacy` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Generative Adversarial Network` `Tabular` `Text` `Benchmark`

敏感表格记录（如临床、财务或人口普查数据）虽对研究极具价值，却往往无法共享；合成数据虽是一种替代方案，但差分隐私（DP）可限制单条记录对数据发布的影响。作者提出 SAGE——一个可配置的流水线，可将小语言模型（SLMs）转化为表格数据合成器，并可选地加入差分隐私：将每条记录序列化为 JSON 对象并置于指令微调小语言模型的聊天模板中，使用低秩适配器（LoRA）进行微调，并可选地采用基于 Rényi 记账器的 DP-SGD；数据生成通过模式感知的拒绝循环完成，丢弃所有无效样本，使发布的表格在构造上即符合类型化模式；另设自动验证模块，对保真度、隐私性和可用性进行评分，其中包括成员推断攻击。实验涵盖八个小语言模型，另以一个 200 亿参数的大语言模型作为对照，使用四个公开基准，以及四种 DP 级别加一次无 DP 运行（共 180 种配置），并与 CTGAN 和 GReaT 进行对比。平均而言，99.1% 的生成样本被接受为符合模式且无重复，在 epsilon=1 时为 98.7%。针对已发布表格的成员推断攻击结果接近随机猜测（AUC 为 0.48 至 0.51），无论是否使用 DP 均如此；而可访问模型的损失攻击（被描述为发布场景之外的参考设置）则从无 DP 时的 0.518 降至使用 DP 后的 0.497–0.501，在 36 个模型-数据集组合中有 35 个在 epsilon=1 时更低，这一趋势在表格级攻击中并未出现。下游可用性在无 DP 时达到真实数据得分的 96.7%，在 epsilon=1 时为 85.8%；无 DP 时其在全部四个基准上超过 CTGAN，并在其中两个上超过 GReaT。值得注意的是，带推理能力的 200 亿参数大语言模型并未优于不带推理能力运行的小语言模型。

---

## 348. Canopy Gradient Descent Achieves a $T^{-27/20}$ Rate with Randomized Step Lengths

**arXiv ID:** 2612.48042 | [PDF](https://arxiv.org/pdf/2612.48042v1)

**作者:** Biswa Sengupta `[一作]` `[通讯]` (Independent Researcher), Biswa Sengupta (Independent Researcher)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Benchmark`

本文研究了不带动量的梯度下降能否在光滑凸最小化问题中达到最坏情况下期望末次迭代误差为 T^{-27/20} 阶。作者提出了一种名为 Canopy 的方法，该方法在优化开始前采样相关的步长序列，并在每次采样中恰好使用 T 次梯度调用。理论分析借助树结构来界定每条路径上的工作量，同时通过一个势不等式在期望意义下将各路径耦合起来，所有路径共享步长之和 S_T。文中使用 Huber 函数来匹配归一化风险的上界 1/(4S_T + 2)，从而对每个 T ≥ 15 在三种步长分布中给出精确选择，并由 Lean 证明助手验证了这些分布的存在性、其保证以及选择规则。另一个独立的构造达到了 1.3555 的指数，但具有更大的前置常数。在两个逻辑回归基准测试上，Canopy 优于所测试的标量调度策略，不过带动量的 FISTA 在整体上取得了最小的平均训练间隙。

---

## 349. WaveFit: Wave-Aware Split Selection for INT4 KV-Cache Decode Attention

**arXiv ID:** 2612.48034 | [PDF](https://arxiv.org/pdf/2612.48034v1)

**作者:** Hung-Wei Lai `[一作]` (National Yang Ming Chiao Tung University), Chih-Chung Hsu `[通讯]` (National Yang Ming Chiao Tung University)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

将键值缓存量化至4比特可减少大语言模型解码阶段的内存流量，但由此带来的加速效果取决于GPU如何在批次中的各序列间分配工作。在序列长度混合的大批次场景下，现有的注意力核函数通常将线程块限制在单个执行波（wave）内，从而限制了长序列的并行度，并在较短序列完成后使GPU大量闲置。WaveFit通过使用更小的线程块，使英伟达H200上可并发执行的线程块数量翻倍，并结合一种波感知（wave-aware）的划分选择机制，为较长序列分配更多线程块，同时预测额外并行度何时能够抵消额外执行波与归约操作带来的开销。在94个大规模混合长度批次上，WaveFit相比FOSCAR实现了2.87倍的中位核函数加速，中位有效KV带宽从1.56 TB/s提升至3.89 TB/s。消融实验表明，波感知划分选择贡献了最主要的性能增益，使累计加速比从仅使用核函数时的1.10倍提升至2.62倍；在vLLM集成中，当长上下文填满KV缓存时，WaveFit的吞吐量达到FOSCAR的1.65至1.85倍。

---

## 350. Submodular Maximization with Comparison Oracle: Continuous Greedy without Values

**arXiv ID:** 2612.48037 | [PDF](https://arxiv.org/pdf/2612.48037v1)

**作者:** Yixiong Gao `[一作]` (City University of Hong Kong), Ruilong Zhang `[通讯]` (City University of Hong Kong)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究了在仅可获得比较预言机（即对任意两个子集只能回答 f(S) ≤ f(T) 是否成立，而无法获取实际函数值）的情况下，最大化非负单调子模函数的问题。作者给出了随机多项式时间算法，在拟阵约束与常数个背包约束的组合下实现了 (1 − 1/e − ε) 的期望近似比，与已知的值预言机困难性结果在加性 ε 意义下相匹配。更一般地，给定针对下闭凸多面体的 α-近似加性优化预言机，该算法输出该多面体中一个多项式规模的点列表，以高概率保证 f 的多重线性扩展在其中某一点处的取值至少为积分最优值的 (1 − e^(−α) − ε) 倍；随后通过对每个点进行竞争消解或交换舍入的某种变体进行取整，并比较所得可行解，从而得到整数解。其关键机制在于用比较预言机自身生成的阈值替代数值化的边际增益估计：通过在共同的随机背景下对集合对进行采样，并依据比较不等式成立的频率对小分块进行打分，算法得以更新探测频率，并将元素价格引导至可行方向。文中进一步证明，一个聚合的比较不等式可以保证这些方向平均而言能够闭合足够大比例的最优性间隙，并在极限意义下恢复经典的 (1 − 1/e) 近似比。

---

## 351. Toxic Relationships: Probing Toxicity-Associated Representations in Protein Language Models

**arXiv ID:** 2612.48044 | [PDF](https://arxiv.org/pdf/2612.48044v1)

**作者:** Edric Castel C. Hao `[一作]` (Analog Devices), Rowell Herrera `[通讯]` (De La Salle University)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Classification` `Drug Discovery` `Protein Structure Prediction` `Transformer` `Supervised Fine-Tuning` `Sequential` `Biomedical Data` `Benchmark`

本研究考察蛋白质语言模型中的表征层探针能否作为针对蛋白质序列的危害性生物安全监测器——这是在此类智能体蛋白质设计工作流中部署此类探针的前提条件。作者在三项危害相关任务（成孔毒素、毒力因子和肽毒性）上测试了ESM-2模型（800万至6.5亿参数），并同时设置六项非危害对照任务，其中包括一项去除N端捷径的信号肽任务；实验采用聚类自助法置信区间、无参数的质量均值方向、同源感知数据划分，以及对每个模型规模的危害微调任务使用五个随机种子。结果显示，危害标签虽可线性读出（预训练质量均值探针的AUROC介于0.70至0.96），但在毒力和肽毒性任务上，组成基线与预训练质量均值探针的AUROC差距在0.05以内，表明仅凭组成信号即可解释探针性能的大部分。在一个ProteinMPNN设计集上，探针的标记率为79%至100%，而残基随机打乱副本的标记率为57%至98%，说明该探针无法清晰区分功能性设计序列与随机序列。关键在于，三项危害任务彼此之间的相似度并不高于九项任务中任意三项组合的相似度（对84个三元组进行精确置换检验，324种层与估计器组合中仅有5种达到p≤0.05）；而在每个模型的72个有符号零样本迁移对中，没有任何危害到危害的迁移对能通过Holm校正——只有信号肽相关的对照对可以。此外，在中间层移除已微调危害分类器自身的探针方向后，其AUROC下降不足0.01，表明该探针方向并非分类器决策的关键组成部分。作者据此得出结论：没有证据表明ESM-2表征中存在共享的危害方向，且仅凭探针准确率不足以证明应将此类探针部署为危害性生物安全监测器。

---

## 352. ST-Planner: A Reliable and Efficient Spatiotemporal Local Planner for Unmanned Ground Vehicles in Dynamic Environments

**arXiv ID:** 2612.48026 | [PDF](https://arxiv.org/pdf/2612.48026v1)

**作者:** Jiadong Yang `[一作]` (Harbin Institute of Technology), Tao Chao `[通讯]` (Harbin Institute of Technology)

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Optimization` `Computational Efficiency`

动态障碍物会随时间变化改变无人地面车辆可用的自由空间，要求规划器在路径几何与通行时序之间进行协调。ST-Planner 将这一挑战建模为一个分层式时空局部规划器，构建于时空欧几里得符号距离场（ST-ESDF）之上，该距离场统一了静态占据与预测的动态占据，可在任意给定位置和时间处提供到障碍物的符号距离、其空间梯度以及时间导数。前端采用运动动力学路径搜索，根据障碍物间隙及其变化率在每个搜索节点自适应调整角速度采样范围与运动基元时长；后端则从 ST-ESDF 推导安全代价的解析梯度，联合优化轨迹形状与各段时长。在仿真中，ST-Planner 取得了 75%–100% 的成功率、3.40–10.72 毫秒的平均规划时间以及 0.38–0.67 m/s³ 的均方根加加速度。在差速驱动无人地面车辆上开展的真实环境导航实验进一步验证了其在动态环境中的实用价值。

---

## 353. Universal Bandwidth Bounds for Linear Code Conversion

**arXiv ID:** 2612.48003 | [PDF](https://arxiv.org/pdf/2612.48003v1)

**作者:** Songping Ge `[一作]` (Southwest Jiaotong University), Stanislav Kruglik `[通讯]` (Technical University of Denmark)

**关键词:** `Information Theory` `Compression`

本文研究分布式存储系统中的线性码转换问题，其中可转换码能够在降低通信开销的同时实现码率适配。作者在合并（merge）与拆分（split）两种模式下建立了线性码转换的通用带宽下界，首先推导了基于秩（rank-based）和基于分划（partition-based）的界，进而基于块广义汉明重量导出了更简化的界。该框架可复原标量线性码、MDS 码和局部可修复码的已有界，并对某些 MDS 参数给出严格更紧的界。此外，作者针对从 EVENODD 码到 RDP 码这一类实用码构造了一种最优可转换码，对于堆叠的 (5,3,2)_2 EVENODD 码达到了基于秩的界。

---

## 354. Benchmarking and Distilling an LLM-Built 10-K Knowledge Graph

**arXiv ID:** 2612.48022 | [PDF](https://arxiv.org/pdf/2612.48022v1)

**作者:** Andrii Shatokhin `[一作]` `[通讯]` (LGT Bank), Andrii Shatokhin (LGT Bank)

**关键词:** `Computation and Language` `Knowledge Distillation` `Computational Efficiency` `Benchmark` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Graph` `Finance Related`

本文针对由大语言模型流水线构建的SEC 10-K文件知识图谱运行成本高昂、且仅能通过规则或其他大语言模型进行评估这一问题，推出了首个面向FinReflectKG的片段级（span-level）基准；FinReflectKG是一个开放的大模型构建的标普500文件图谱，作者将其三元组回溯对齐到确切的文本片段，并在49家训练时从未出现过的公司上进行测试。作者发现，只有52%的教师模型三元组能够对齐到其被抽取自的文本片段；在对剩余三元组的抽样中，约有一半只是以其他表述方式仍得到文本支持，其余则是错误的、颠倒的，或抽取自无实质内容的文本块。随后，作者将对齐后的三元组蒸馏到一个紧凑的抽取器中，发现零样本的紧凑联合编码器无法复现该图谱（严格的三元组F1最高仅2.9），而在7.6万个段落上微调所得的多任务编码器GLiFormer达到31.0，优于片段对模型GLiNER-Relex的28.0；其优势（在同一学习率下高出1.6至2.2个点，并经配对自助法验证）来自实体链接而非实体发现；在整个1K词元的文本块上训练并无帮助，因为教师模型对长输入的标注过于稀疏，模型会学会放弃预测。由于所有10-K评分衡量的是与教师模型对齐三元组的一致性而非正确性，作者还在五个公开金融基准上用人工标注对抽取器进行了检验，结果表明：先分别训练再合并适配器无法同时保留两种能力，而在基准上训练单个LoRA适配器同时回放20%的10-K数据则可以；在三个随机种子上，5.1亿参数的模型始终优于仅针对10-K训练的GLiNER-Relex（30.2对28.8），超过FIRE实体上的最佳已发表结果（86.9对85.4），并在规模略小的已发布测试集KPI-EDGAR上每个种子都优于其表现（29.0对22.7），在FIN上则与之持平。模型权重以两种精度发布。

---

## 355. EFX and Pareto Optimality for Personalized Bivalued Goods

**arXiv ID:** 2612.48002 | [PDF](https://arxiv.org/pdf/2612.48002v1)

**作者:** Vladimir Davidiuk `[一作]` (St. Petersburg State University), Artur Ignatiev `[通讯]` (St. Petersburg State University)

**关键词:** `Computer Science and Game Theory` `Optimization` `Computational Efficiency`

本文研究不可分割物品的分配问题，其中每个主体对每件物品赋予两个正值之一，且这两个取值都可能依赖于具体主体。继 Jin 和 Tao 以及 Byrka、Malinka 和 Ponitka 的并行工作确立了在该双值设定下无嫉妒上任意物品（EFX）分配总是存在之后，作者回答了一个由 Jin 和 Tao 提出的开放问题，给出了一个同时实现 EFX 与帕累托最优性的多项式时间算法。该算法通过降低部分主体的高取值并限制其获得的低值物品数量来运作，而这些限制使作者能够推导出针对原始估值的同时保证。这一结果还推广了 Davidiuk 等人此前针对两类物品所得到的结论。支撑该构造的存在性证明已在 Lean 4 证明助手中形式化。

---

## 356. Closed-Loop Routing and Reuse-Value KV Cache Management for Disaggregated Agentic LLM Serving

**arXiv ID:** 2612.48021 | [PDF](https://arxiv.org/pdf/2612.48021v1)

**作者:** Chaofan Ling `[一作]` `[通讯]` (Shenzhen Research Institute of Big Data), Chaofan Ling (Shenzhen Research Institute of Big Data)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential`

本文研究了预填充-解码分离集群中预填充路由与分层KV缓存保留的耦合问题，该集群以分布式DRAM与SSD键值缓存池服务于多轮智能体式工作负载，其中长前缀可复用提示词之间被重尾分布的工具执行延迟所分隔。若将路由与保留分开优化，会引发诸如会话亲和性下的热点排队、负载均衡下过多的跨节点传输，或基于近期性的淘汰策略导致活跃会话被过早降级等问题。作者提出了一种联合优化框架，在尾延迟首词元时间（TTFT）服务等级目标下最大化可持续吞吐量，并采用统一的结构性TTFT代价模型，该模型综合考虑排队积压、等待-负载重叠、多通道链路争用、重计算回退以及在线分位数校准。文中引入两种路由策略——截止期约束的最小工作量路由（DB-MinWork）与Erlang-C拥塞定价路由（CP-Route），并将其与单一权威的软持有者驻留策略以及基于风险条件化的每词元期望节省保留策略相结合。在3实例与8实例预填充池上，使用合成工作负载及来自AgentX的真实Claude Code会话进行离散事件仿真，结果表明该闭环策略相比最小负载共享池调度可将可持续吞吐量提升1.33–1.82倍，相比粘性本地缓存提升1.49–2.50倍，相比贪心最小TTFT路由提升1.12–1.26倍。消融研究揭示：词元命中率（92–94%）并不能很好地预测分层缓存池的容量；复用价值保留策略带来了主要的吞吐量增益；相比CP-Route，DB-MinWork将跨节点KV读取减少了41–54%（相比最小TTFT路由减少44–60%）；而带LRU回退的在线质量监控可防止重访元数据退化带来的影响。

---

## 357. Loop Connections: Improving In-Context Learning with Layer-Wise Memory

**arXiv ID:** 2612.48093 | [PDF](https://arxiv.org/pdf/2612.48093v1)

**作者:** Xianhe Chen `[一作]` (Shanghai Jiao Tong University), Yihong Dong `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Text`

循环Transformer（LT）通过反复应用相同的层并在共享隐状态中累积更新，面临两方面挑战：在上下文线性回归中，后续循环无法分别获取各层的梯度更新；在语言建模中，来自同一层的更新往往在各循环间趋于对齐，导致隐状态范数过度增长。为解决这些问题，作者提出了带循环连接的循环Transformer（LT-LC），将每一层在某次循环中的更新直接连接到下一次循环的输入，从而在线性回归中实现基于动量的优化，并在语言建模中促进迭代式精炼。作者证明了在线性回归中LT-LC相比标准LT能够取得更低的总体风险并加快训练速度，同时推导了隐状态范数的上界。在数值上下文学习与语言建模任务上的实验表明，LT-LC以极小的计算开销同时提升了预测性能与训练效率。

---

## 358. AnchorMap: Loss Detection and Multi-Packet Recovery for Adaptive Packet Spraying

**arXiv ID:** 2612.48102 | [PDF](https://arxiv.org/pdf/2612.48102v1)

**作者:** Zhen Yang `[一作]` (Beijing University of Posts and Telecommunications), Tian Pan `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Networking and Internet Architecture`

在多路径RDMA流中，数据包序列号出现间隔既可能表示丢包，也可能表示跨路径乱序；而在自适应数据包喷洒机制下——发送端根据拥塞反馈为每个数据包选择熵值（EV）——同一EV两次使用之间的间隔是可变的，这使得接收端无法仅凭PSN推断哪些数据包共享了同一EV。AnchorMap通过将丢包检测与负载均衡解耦来解决这一问题：发送端在选定某个EV后，在一个四字节的扩展数据头中编码两个PSN偏移量，用于标识在该EV上发送的最后两个数据包，从而使接收端能够通过一次位图查找检测其直接前驱数据包是否丢失，并在该数据包缺失时立即检查第二个前驱数据包，而无需等待重传。对于孤立丢包，直接发送重传请求即可；而两个连续缺失的数据包则触发单个NACK，该NACK请求重传这两个数据包，并指示发送端在该EV上向后扫描以查找更早的未确认数据包。常规ACK不需要进行逐EV搜索，且该设计复用了超以太网传输（Ultra Ethernet Transport）中的厂商自定义字段，未增加NACK头部的字节开销。在采用固定轮询喷洒方式、某一EV上出现16个连续丢包的仿真中，单个NACK即可在超时前触发全部16个数据包的重传——NACK直接请求最后两个数据包，向后扫描则找到此前的14个——从而将流完成时间从491.85微秒降至346.72微秒。

---

## 359. ChartSplat: Local Geometry from Correspondences for Feedforward Gaussian Splatting

**arXiv ID:** 2612.48076 | [PDF](https://arxiv.org/pdf/2612.48076v1)

**作者:** Jinqian Yang `[一作]` (Xidian University), Xixi Jia `[通讯]` (Xidian University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Optimization` `Representation Learning` `Gaussian Splatting` `Neural Radiance Field` `Image`

ChartSplat 关注前馈式二维高斯泼溅（2D Gaussian splatting）所面临的难题：由两张带位姿图像预测得到的高斯中心仅能获得较弱的几何监督，因为训练主要由目标视角重建驱动。虽然稀疏的跨视角对应关系可以提供可靠的三角化三维点，但这类几何信息仅存在于匹配像素处，同一表面上未匹配的高斯中心得不到直接引导。ChartSplat 将每一组经过验证的对应关系转换为一个局部曲面图（surface chart），并在训练过程中通过三种互补约束把其几何信号传播到邻近的高斯中心：种子定位（seed localization）锚定已匹配的三维点，平面贴合（plane adherence）将局部曲面图内未匹配的中心约束在该平面上，跨视角集合对齐（cross-view set alignment）则耦合约两个源视角中独立采样的中心分布。由此得到的几何更新通过一个有界的中心修正分支进行选择性传递；在推理阶段，所有曲面图构建与路由模块均被移除，仅保留学习到的修正分支，从而保持原有的前馈流水线不变。实验表明该方法带来稳定且可迁移的增益：在 RE10K 上，ChartSplat 的平均 PSNR 比 SurfSplat 高出 0.46 dB，并在所有重叠度分组上均有提升；在 ACID、DTU 和 ScanNet 上，它在所比较的带位姿输入方法中取得了最优的 PSNR。

---

## 360. Prefix-Conditioned Acoustic Shortlist Reranking for Speculative ASR

**arXiv ID:** 2612.48071 | [PDF](https://arxiv.org/pdf/2612.48071v1)

**作者:** Yifan Li `[一作]` (Tianjin University), Xianghu Yue `[通讯]` (Tianjin University)

**关键词:** `Sound` `Computational Efficiency` `Optimization` `Audio` `Sequential`

在前缀条件CTC（CTC-Cond）推测式语音识别中，目标纠错一旦发生，基础模型下一轮的位置1命中率会立即降至60%以下，导致整个块被丢弃。为解决该问题，作者将滚动式CTC-Cond动态top-64声学候选列表与一个采用CUDA Graphs实现的、参数量为332万的词元历史重排序器相结合。在TEST_MEETING 2k上，配对审计显示该重排序器将纠错后的位置1准确率提升了+16.5至+20.1个百分点，贡献了超过90%的净修正量，同时仅对位置1进行重排序仍保留了92.2%的净时间节省。在适配后的AliMeeting/ASCEND上，仅使用置信度和位置特征进行重排序（C=0）只带来+0.28个百分点的提升，速度为0.969倍；而C=1和C=4配置分别取得+6.86和+7.44个百分点的提升，速度分别为1.064倍和1.076倍。在批大小为8的留出测试集上，同一检查点的重排序开/关对比显示：WenetSpeech上获得1.092倍加速且CER仅上升+0.004个百分点（DEV+测试集为1.086倍，相比自回归模型为3.698倍），AliMeeting/ASCEND上获得1.082倍加速且MER下降-0.18个百分点（DEV+测试集为1.081倍，相比自回归模型为2.695倍），不过在英文BPE上未观察到一致的加速效果（0.973倍–1.010倍）。

---

## 361. Quantum-Inspired Optimization for Heterogeneous Drone Swarm Allocation in Complex Mountainous Terrain

**arXiv ID:** 2612.48063 | [PDF](https://arxiv.org/pdf/2612.48063v1)

**作者:** Anoop A `[一作]` (BosonQ Psi Corp.), Kandula Eswara Sai Kumar `[通讯]` (BosonQ Psi Corp.)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Robotic Intelligence` `Computational Efficiency`

本文针对争议性山地地形下异构无人机蜂群协同部署以遂行压制敌防空（SEAD）任务的难题，将该问题建模为两个紧密耦合的子任务：在复杂地形中生成具备地形遮蔽效果的飞行航迹，以及在概率性损耗与库存约束条件下完成差异化武器载荷分配。所提出的端到端任务规划架构融合了数字高程模型数据接入、高维向量化三维路径规划与视线（LOS）平滑处理，以及并行多目标蜂群任务分配，其中分配优化采用量子启发进化优化（QIEO）算法，并在BQPhy的QuantumNow求解器中实现。作战场景设定为一个跨度27.5公里×16.7公里×2.4公里的争议山地区域，其特点是地形起伏剧烈、分布有多个重要地面设施，且地空导弹威胁包线相互重叠；异构载荷池包括动能打击弹药的、有源电子战诱饵干扰机以及武装侦察微型弹药。航迹生成通过向量化NumPy网格预计算与威胁约束下的任意角度平滑处理实现加速。在所描述的场景中，该框架在标准多核硬件上可在140秒内完成完整的端到端规划，路径规划器能够发现规避地空导弹雷达包线的地形遮蔽突防走廊，使QIEO求解器得以消除不必要的诱饵消耗，仅部署由15个平台（10个打击资产与5个侦察资产）构成的精简突击波次，最终实现100%的目标毁伤且零平台损耗。

---

## 362. DAGC: Efficient Decision-Aware Graph Condensation via Target-Masked Prototype Generation

**arXiv ID:** 2612.48082 | [PDF](https://arxiv.org/pdf/2612.48082v1)

**作者:** Junjie Li `[一作]` `[通讯]` (Sichuan Normal University), Junjie Li (Sichuan Normal University)

**关键词:** `Machine Learning` `Classification` `Compression` `Computational Efficiency` `Data-Centric Learning` `Representation Learning` `Graph Neural Network` `Graph` `Benchmark`

图压缩旨在从大规模原始图中生成紧凑的合成图，以降低图神经网络训练的计算与存储开销。现有高效方法通常通过对齐原始图与合成图的类别级特征分布来压缩图，但作者指出，在高压缩率下这种方式可能无法保留节点分类所需的细粒度判别信息，尤其是同类节点易与不同非目标类别混淆所形成的类内差异。为此，他们提出了DAGC——一种决策感知的轻量级图压缩框架，该框架利用分类决策信息构建非目标类别偏置分布，以刻画同类节点相对于竞争类别的判别差异；并将该分布与节点语义表示相结合，引导类内原型划分，随后在传播后的特征空间中通过聚合生成合成节点。DAGC避免了训练梯度或参数轨迹的反复匹配以及复杂合成图结构的迭代优化，在保持较低计算与内存开销的同时，兼顾了细粒度的类内判别信息以及对原始类别分布的表征能力。在五个节点分类基准数据集上的实验表明，该方法在所评估的压缩率下具有竞争力的性能。

---

## 363. Temporal Logics on Finite Traces: Automata-Theoretic Reasoning and Synthesis

**arXiv ID:** 2612.48065 | [PDF](https://arxiv.org/pdf/2612.48065v1)

**作者:** Giuseppe De Giacomo `[一作]` (University of Oxford), Moshe Y. Vardi `[通讯]` (Rice University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

大语言模型的评估已成为自然语言处理研究中的关键瓶颈，因为在大规模基准上运行模型的成本高昂。本文提出了一个框架，利用更小、更廉价的模型来预测较大模型在下游任务上的表现，从而降低评估成本。作者提出了一种方法，利用模型规模与任务性能之间的相关性来构建高性价比的评估流程。他们证明，该方法在包括GLUE和SuperGLUE在内的多个基准上，能够将评估成本降低多达70%，同时保持90%以上的预测准确率。这项工作揭示了评估保真度与成本之间的权衡关系，为从业者提供了分配评估预算的原则性方法。然而，作者指出，对于模型性能无法随模型规模可预测地扩展的任务，该方法的可靠性可能较低，且基于相关性的预测方法需要在留出数据上进行仔细校准，以避免系统性偏差。

---

## 364. LaGym: Optimizing Autonomous Driving through Closed-Loop Interaction with Latent World Models

**arXiv ID:** 2612.48061 | [PDF](https://arxiv.org/pdf/2612.48061v1)

**作者:** Chengen Xie `[一作]` (Shanghai Innovation Institute), Andrei Bursuc `[通讯]` (Valeo.ai)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Representation Learning` `Data-Centric Learning` `Reinforcement Learning` `World Model` `Image` `Multimodality` `Sequential` `Benchmark`

LaGym 旨在弥合自动驾驶中用于规划的潜在世界模型与策略学习缺乏闭环交互之间的鸿沟，提出了首个支持端到端策略学习并在真实驾驶场景中进行闭环交互的潜在世界模型框架。该框架从传感器观测和自车状态出发，由端到端策略在想象出的状态中反复进行规划，并在 LaGym-Data 上训练；该数据集通过在重建的真实驾驶场景中进行有针对性的轨迹采样构建，以提供动作条件下的传感器序列和离线奖励监督。由于潜在空间推演避免了图像合成，该方法能够高效地实现基于模型的强化学习和测试时优化（TTO），二者均依赖已学习到的动力学与奖励，无需额外的模拟器交互或外部计算的奖励。作者报告了当前最优的闭环性能：在 HUGSIM 上取得 42.1 的 HD-Score，在 AlpaSim nuPlan 上取得 91.04 的场景得分；在安全关键性能方面，在 NavSafe-∞ 上以 68.98 的驾驶得分领先；同时具备有竞争力的开环性能，在 NAVSIM v1 上取得 90.9 的 PDMS。

---

## 365. ThinkTime-Bench: How Fast Must a Robot Think?

**arXiv ID:** 2612.48092 | [PDF](https://arxiv.org/pdf/2612.48092v1)

**作者:** Junheng Liang `[一作]` (University of Science and Technology Beijing), Xiaotong Zhang `[通讯]` (University of Science and Technology Beijing)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `Chain-of-Thought` `Image` `Multimodality` `Sequential` `Benchmark`

现有的具身规划基准无法公平比较语言模型驱动的机器人所采取的不同策略——立即决策、先推理后行动、或两者并行——因为在模型思考期间基准会暂停环境。ThinkTime-Bench 是一个模拟的长时程操作基准，其中时钟始终运行：每次模型调用都按其在给定 GPU 上的实际耗时计费，并可通过缩放该耗时来模拟其他硬件。作者表明，实时得分可分解为决策质量（在不计思考时间的条件下衡量）与决策效率（计入思考时间后所保留的得分比例），且效率是可预测的——对于一个在思考时等待的代理而言，计入时间只会延迟其动作步骤而几乎不改变这些步骤，因此仅重放一次暂停运行即可预测计时得分，平均绝对误差为 0.005–0.031。在其参考 GPU 上的一分钟时限内，立即决策胜出：在每次动作前进行推理虽能在需要在图像中定位物体的场景下取得略好的决策，但仅保留其得分的 39–64%，对三个开源模型而言落后 0.18–0.34，对大多数闭源模型在 API 速度下也是如此。只有当计算速度快 1.8–8 倍（即一次思考耗时与它所选择的动作耗时相当）或拥有数分钟的预算时，推理才能赶上。两者并行仅在快速决策者出错而慢速推理者能在数秒内纠正时才有帮助；即便是一个完美且即时的推理者，对强大的快速决策者帮助也很有限。通过离线学习慢速代理决策而训练出的快速决策者，能在保持完全效率的同时保留其质量的十分之九。

---

## 366. Does the Decision Change When the Agent Does? A Shared Decision Ontology for LLM Agents

**arXiv ID:** 2612.48057 | [PDF](https://arxiv.org/pdf/2612.48057v1)

**作者:** Viet-Cuong Huynh `[一作]` (MiiN Labs), Tai Huynh `[通讯]` (MiiN Labs)

**关键词:** `Software Engineering` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

运营多个语言模型与智能体框架、并让它们对接同一业务系统的组织往往会频繁更换这些模型，而由于每个智能体都以自身形式获取支配决策的知识，同一案例可能因智能体不同而得出不同结论。为解决这一问题，作者提出一种共享决策本体：只需编写一次，用决策模型与表示法（DMN）的需求图描述一项决策，并为每个节点指明由智能体、规则还是人来决策；任何智能体都可读取该本体，并通过模型上下文协议（MCP）提交类型化的提案，而一个确定性内核负责应用规则、作出决策并记录，因此更换智能体只能通过留给智能体的节点来改变决策。作者通过四项研究衡量智能体的可互换程度：在SOPBench上对17个模型的公开运行结果以及在tau²-bench上对四个模型的运行结果，针对由智能体起草的规则进行重放；四个智能体处理200个Apache Jira缺陷；三个智能体处理207个企业审批。在有规则覆盖的情形下，智能体会收敛——17个模型的政策违规率从3.4%–38.7%降至0.6%–1.7%，Jira优先级的一致性从kappa=0.27升至0.82——但在没有规则适用的情形下，智能体并未更安全，准确性也未提高，且内核无法修复智能体的错误报告，其中一个智能体在28.5%的审批案例中仍与参考结果不一致。作者还指出，仅仅读取本体就带来了大部分收益，而使用相同规则的外部网关在错误率上与内核相当，但内核额外提供了不依赖智能体的保证、记录与可重放性；其薄弱之处在于共享知识本身：在296个由智能体起草并通过全部自动检查的包中，有31个是错误的。

---

## 367. Remembering Can Cause Forgetting, and Should: Retrieval-Induced Inhibition Against Proactive Interference in LLMs

**arXiv ID:** 2612.48018 | [PDF](https://arxiv.org/pdf/2612.48018v1)

**作者:** Arya Fayyazi `[一作]` (University of Southern California), Massoud Pedram `[通讯]` (University of Southern California)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

语言模型在文本中常常无法追踪已更新的事实，而是默认给出过时的取值，并且这种前摄干扰会随着更新次数的增加而加剧，而提示工程几乎无济于事。基于人类记忆中"提取一段记忆会抑制与之竞争的其他记忆"这一原理，作者提出了检索诱导抑制（retrieval-induced inhibition，RII）——一种无需训练、无需标签的注意力机制改造方法。RII 的做法是：识别出那些在当前词语最后一次出现时回看其后内容的注意力头，在阅读过程中记录这些注意力模式，随后抑制对它们的后续注意力。当列表中的每个键被更新 24 次时，Qwen2.5-7B 的准确率从 0.017 提升至 0.733，Qwen2.5-72B 从 0.457 提升至 0.664。在涉及修订事实的问题上，RII 在所测试的十四个模型中的十个上带来提升，最高增益达 0.48，且这些改进可推广至改写式更新和外部基准，性能超过已发表的免训练方法。不过，该方法会对与已变更事实相似的仍有效事实造成一定代价，作者因此提供了一种无需标签的检查手段，用以在 RII 可能无意中抑制当前取值时发出预警。

---

## 368. Silent Mixed-Record Linkage in Network Security Telemetry: Packet-Truth Evaluation of Flow and Alert Correlation Under Observability Contracts

**arXiv ID:** 2612.48033 | [PDF](https://arxiv.org/pdf/2612.48033v1)

**作者:** Özkan Canay `[一作]` (Sakarya University), Fatmir Garri `[通讯]` (Sakarya University of Applied Sciences)

**关键词:** `Networking and Internet Architecture` `Anomaly Detection` `Safty and Privacy` `Data-Centric Learning` `Tabular` `Time Series` `Benchmark`

网络安全运营通常将流量导出记录与入侵检测告警进行关联，并把单一存活的匹配视为同一会话标签，然而导出接口将跨源会话身份的确定交由具体实现处理，这意味着标识符复用、时钟声明、网络地址转换（NAT）、导出窗口以及会话化过程都可能使一条导出记录与多段报文历史相兼容。本研究在导出前即固定报文归属真值的条件下度量该失效模式，使用一个预注册基准，交叉组合12个机制臂、12个伪随机种子、两个Suricata版本以及两个独立实现的导出器阶段，将四种对真值盲视的关联规则应用于3,456个生成器侧配对，覆盖576次工具链调用。由私有报文账本推导出的报文计数与导出器自身的计数一致，支持了重建记录的成员归属，但不安全的关联却是静默的：多重性弃权从未发生，且在五个不安全臂中，每个被声明式契约关联所接受的单例匹配都是混合的或错误的。区间新鲜度防护主要是在覆盖率与弃权之间进行权衡，使这五个接受案例的接受率保持为1.0，同时在206个内容正确的配对级数据抽取上弃权；两个导出器阶段在所有结果上保持一致并选出了生成器会话，但对432个配对在不同时刻关闭了目标记录。一项企业防火墙审计和一项公开测试床压力测试表明，标识符复用与导出窗口敏感性具有现实意义，但并未与受控结果合并统计；该冻结基准已作为回归测试发布，可在结果层与记录层上区分所观察到的唯一性、同会话真值以及实现一致性。

---

## 369. Graded Sigma-Pi Layers: Optimal Width and Sharp Quadratic Approximation

**arXiv ID:** 2612.48013 | [PDF](https://arxiv.org/pdf/2612.48013v1)

**作者:** Ubaida Fatima `[一作]` (NED University of Engineering and Technology), Tanush Shaska `[通讯]` (Oakland University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Transformer` `Physics Related`

本文研究了实值加权齐次二次 Sigma-Pi 层，证明了将因子约束为保持分次结构并不会增大最小精确乘积宽度。作者表明，在任意给定的宽度下，最优的分次逼近所取得的平方 Frobenius 误差至多是无约束最优值的两倍，且这一因子二是紧致的；最优分次逼近可由配对互补级次的分块之奇异值与中点分块的特征值显式构造。当应用于实值连续 transformer 块的二次残差时，该分次层在加权伸缩和词元置换下保持等变性，并给出显式的输出误差界；对于更高阶的层，则给出了在因子重缩放下不变的剪枝界。在代数目标上的实验将分次结构、精确缩放与低乘积宽度这三者的各自作用加以区分。在来自两相流的实测压降数据上，该分次层在已知流体系统内的误差大于两种神经网络基线，但在五个留出系统上的每一个都小于参数量匹配的普通多层感知机，不过与具备缩放感知能力的基线所作的比较尚不能得出定论。

---

## 370. Zero- and Multi-Event Temporal Grounding with Multimodal Large Language Model

**arXiv ID:** 2612.48006 | [PDF](https://arxiv.org/pdf/2612.48006v1)

**作者:** Minghang Zheng `[一作]` (Wangxuan Institute of Computer Technology, Peking University), Yang Liu `[通讯]` (Wangxuan Institute of Computer Technology, Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

视频时序定位（VTG）传统上假设每个文本查询仅对应一个视频片段，而现实场景中事件可能出现零次、一次或多次，这一假设常被打破。为弥补这一空白，作者形式化了任意时刻时序定位（AMTG）任务，要求模型预测任意数量的片段（包括零个），并构建了包含零片段、单片段和多片段查询的AnyMoment数据集。他们指出将强化学习应用于AMTG面临两大关键挑战：在复杂视频中识别事件的多次出现，以及为单个预测提供细粒度学习信号——因为序列级强化学习目标仅为整个响应分配单一优势值，可能在惩罚错误预测的同时也惩罚了正确预测。为克服这些挑战，他们提出了事件级定位优化（EGO）框架，该强化学习框架包含三种机制：双变量难度感知采样策略，联合建模事件出现识别与时间范围定位的难度，使强化学习聚焦于既有挑战性又可学习的样本；出现感知的思维链策略，推导各个事件出现的细粒度描述并将其转化为具有判别性的子查询，以促进对多个相似或紧密相关事件的定位；以及细粒度的事件级信用分配，在每个展开组内计算事件特定的优势值并分配给相应输出词元，从而强化正确预测、惩罚错误预测。实验表明，EGO在AnyMoment及公开的多片段VTG基准上均取得了最优性能，展现了其在多样化时序定位场景中的有效性。

---

## 371. Scale as You Need: An Energy-Efficient NPU with Runtime-Scalable Quality Across the Full Datapath

**arXiv ID:** 2612.48007 | [PDF](https://arxiv.org/pdf/2612.48007v1)

**作者:** Arghadip Das `[一作]` (Purdue University), Vijay Raghunathan `[通讯]` (Purdue University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Classification` `Image`

本文关注AI模型架构与数值格式日益多样化所带来的挑战：边缘端与客户端平台上的神经处理单元（NPU）需要支持在运行时配置精度。降低精度虽可节省能耗，但现有NPU设计通常仅使乘累加（MAC）阵列可配置，而存储/加载单元、缩放单元、累加器以及后处理模块仍按最严苛模型的需求过度设计；这些非MAC模块及其相关的片上存储访问实际上比MAC阵列本身消耗更多能量，且其精度同样决定输出质量。作者提出QuNPU——一种整体协同设计的NPU，其中每个模块都能在运行时调整精度，同时保留精确的全精度模式，其做法是在各模块输入端使用低成本逻辑清零操作数的低位或压缩已存储的激活值，并以降低后的精度存储激活值，从而使MAC阵列能够清零未使用的低位而几乎不引入额外损失。作者进一步提出QTune方法，用于为每一层、每一个模块选择精度配置，在用户指定的质量下降界限内最大化节能效果，其中损失在校准集上测量，并在测试集上经过统计验证。该方法已被集成到采用7nm工艺设计套件的客户端NPU中，并在无需重新训练的情况下针对提示词处理和图像分类任务进行评估：在0.5%质量界限内，QuNPU实现5.3%至34.6%的数据通路能耗节省，在1%质量界限内实现6.3%至35.2%的节省，而额外逻辑面积开销仅为3.8%；在0.5%至5%的质量界限下，相比仅配置MAC阵列的NPU，其能耗节省多出4.3%至26%。

---

## 372. RG-VLN: Benchmarking Underspecified Request Grounding in Vision-Language Navigation

**arXiv ID:** 2612.47997 | [PDF](https://arxiv.org/pdf/2612.47997v1)

**作者:** Jiaru Zhong `[一作]` (Hong Kong Polytechnic University), Lap-Pui Chau `[通讯]` (Hong Kong Polytechnic University)

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `Text` `Multimodality` `Benchmark`

现有的视觉语言导航基准通常涉及指定目标、路径指令、目标描述或用户意图，但在日常交互中，用户可能表达出欠规约的请求，其中混合了意图、多个实体和部分空间线索，同时提供的导航信息并不完整。要完成此类请求，需要联合进行目标定位、空间推理以及基于请求和在线观测的路径规划。为填补这一空白，作者将该场景形式化为请求定位视觉语言导航（Request Grounding VLN），并引入基准RG-VLN，其包含跨越MP3D和HM3D场景的6,000多个片段，涵盖由视觉语言模型生成和人工撰写的请求。RG-VLN将轨迹与详细路径指令、保持路径语义的改写表述以及导航信息逐步减少的欠规约请求相关联，从而支持对导航规约程度的可控分析。作者发现，将详细指令替换为欠规约请求会使代表性视觉语言导航方法的成功率下降68.5%至74.3%，而保持路径语义的改写仅造成轻微变化；并且请求中的导航细节密度越低，性能越差，表明导航规约程度的降低是难度的主要来源。基于这些发现，作者进一步提出HiNav，这是一个分层框架，通过闭环、基于场景的文本引导将请求推理与导航执行连接起来，从观测中消解请求的歧义，并使现有视觉语言导航策略可作为即插即用的执行器；HiNav在RG-VLN所有划分上均取得最高成功率，相对最强基线提升7.2%至21.2%。

---

## 373. EFX Allocations Exist for Three Types of Goods via a Price Sweep

**arXiv ID:** 2612.48045 | [PDF](https://arxiv.org/pdf/2612.48045v1)

**作者:** Ilia Zgonnik `[一作]` (St. Petersburg State University), Artur Ignatiev `[通讯]` (St. Petersburg State University)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了在非负可加估值下不可分物品的无嫉妒至多一件物品分配（EFX）的存在性问题，其中物品被划分为若干类型，且所有代理人在同一类型内对物品的估值相同。已有工作证明了两类物品情形下 EFX 分配的存在性（Gorantla 等，2023），并在估值严格为正时进一步保证了帕累托最优性（David'uk 等，2026），以及至多三类代理人情形下的存在性（Prakash HV 等，2025）。作者证明，当物品类型至多为三类时，完整的 EFX 分配总是存在的，且对代理人数目和不同估值的数目均不加限制；即使被移除的物品对嫉妒方的价值为零，EFX 条件依然成立。证明借助辅助价格来确定稀缺类型的分配对象，从而解决了一个关键困难：改变某一件物品的分配对象可能导致对第二种类型的需求从低于其供给跃升至高于其供给；作者通过对每个代理人追踪第三种类型中有多少件可以被可用的第二种类型物品所替代来解决这一问题。该存在性定理已在 Lean 4 证明助手中完成形式化。

---

## 374. Vibe Trading: Natural-Language Strategy Generation with Deterministic Execution Guardrails

**arXiv ID:** 2612.48039 | [PDF](https://arxiv.org/pdf/2612.48039v1)

**作者:** Dongnuan Tian `[一作]` (Gildata GAOS Team), Shuanghong Li `[通讯]` (Gildata GAOS Team)

**关键词:** `Artificial Intelligence` `Generation` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Time Series` `Tabular` `Finance Related`

本文聚焦于"氛围交易"（Vibe Trading）这一新兴实践中，大语言模型的引入给策略制定、金融计算与执行带来的风险管控难题——在该实践中，投资者通过自然语言交互来构建量化交易策略。作者提出了Vibe-Trading GAOS，一种双引擎架构，通过明确的权限边界将概率性推理与确定性金融计算和执行相分离：概率性推理引擎将投资意图转化为结构化的策略规格，并接受验证与投资者确认；确定性计算引擎则通过与金融数据及计算工具的受控交互开展量化研究，并将研究产出与其计算溯源相链接。该框架整合了因子精炼、模块化策略构建、持久化研究记忆以及多维度策略评估，以考察在不同市场条件和投资规模下的财务可行性，并进一步引入投资者复核与影子测试来评估交易的就绪状态，实盘执行须以投资者的明确授权及适用的风险限额为前提。实验结果表明，全部九次端到端试验均产生了研究产出，其中七次达到评分标准；行为化验证检测出了静态检查所遗漏的全部八处金融逻辑错误；全部23项计算边界测试均通过；确定性重放在所选取的策略上复现了八类输出。

---

## 375. Rethinking Historical Exogenous Sequence Encoding for Time Series Forecasting with Known Future Exogenous Variables

**arXiv ID:** 2612.48031 | [PDF](https://arxiv.org/pdf/2612.48031v1)

**作者:** Chenhao Shi `[一作]` (Beijing Jiaotong University), Qingsong Wen `[通讯]` (Squirrel Ai Learning)

**关键词:** `Machine Learning` `Time Series`

在含外生变量的时间序列预测（TSF-X）任务中，许多模型会编码完整的协变量历史，即便未来协变量已知或可被可靠估计，且目标历史本身可能已经反映了过去的外生变量影响。作者提出了"选择性条件化原则"（Selective Conditioning Principle），即优先以目标历史和可靠的未来协变量作为条件信息，并将其实例化为一个两阶段模型，称为FERN（未来外生残差网络，Future Exogenous Residual Network）。FERN将完整协变量历史排除在可训练的特征提取之外，仅保留其分离梯度（detached）的尺度统计量用于对齐，并采用全局—局部未来外生响应模块（GL-FER），该模块在预测窗口内对未来协变量之间的交互进行建模，并利用目标历史预测结果调整每一步的响应。随后，模型将该响应与目标历史预测结合形成基础预测，并通过以未来协变量为条件的残差对其进行校准。在12个TSF-X数据集上，FERN在十种对比方法中取得了最优的总体预测精度。进一步分析表明，编码过去协变量轨迹在超长预测步长下比在较长步长下更能降低FERN的均方误差，这提示历史协变量编码的益处具有预测步长依赖性。

---

## 376. SwizzleFFT: Reusable HLS Memory-Partitioning Library for Butterfly Transforms with Linear Layouts

**arXiv ID:** 2612.48024 | [PDF](https://arxiv.org/pdf/2612.48024v1)

**作者:** Hongzheng Chen `[一作]` (Cornell University), Zhiru Zhang `[通讯]` (Cornell University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization`

蝶形变换广泛存在于信号处理、机器学习与密码学之中，它们具有规则的操作数访问模式，会在高层次综合中引发存储体冲突：在固定的存储体分配下，连续写入与跨步的蝶形读取会发生碰撞，迫使设计者为每个并行级构建定制的存储划分与选择逻辑。与GPU内核借助固定共享存储上的XOR混洗布局来规避类似冲突不同，高层次综合还必须实例化存储体与布线逻辑，而运行时的存储体索引会使调度器无法识别出无冲突访问。作者将线性布局应用于蝶形变换，并将其封装为可复用的高层次综合库SwizzleFFT：该库利用编译期的秩检查来验证读写模式使用的是互不相同的存储体，证明了当模式对改变所选索引位时存储体地址所需的最小两输入异或数量，并通过成对异或映射达到了该下界；同时，借助常量存储体索引与条件通道交换，将并行访问暴露给高层次综合工具，并把存储部件与蝶形运算相分离。该库的通用性在快速傅里叶变换、快速哈达玛变换和数论变换上得到了验证。在Alveo U280上对比专家级高层次综合基线，其FFT实现的吞吐量最高提升7.64倍、延迟最低降低4.06倍；迭代式FHT在DSP数量相同的情况下吞吐量最高提升2.78倍、BRAM数量最多减少28.9%；对于1024点NTT，其流式实现的吞吐量最高提升1.20倍、LUT数量最多减少40.2%。

---

## 377. Locating a lunar rover by the elevation profile of its own drive: how much must the sky contribute?

**arXiv ID:** 2612.48016 | [PDF](https://arxiv.org/pdf/2612.48016v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Pose Estimation` `Robotic Intelligence` `Optimization` `Simultaneous Localization and Mapping` `Image` `Multimodality`

失去定位的月球车可以尝试通过将自身行驶过程的高程剖面与轨道器地图进行匹配来实现定位，但短距离行驶会留下大范围的位置不确定性。本研究考察了需要多少来自天空的附加信息才能缩小这一范围。一幅地球影像结合倾斜传感器可提供航向基准，而地球的高度角可将月球车约束在一条约7公里宽的带状区域内，地球明暗盘（亮弧）的旋转可进一步把该带缩窄为一条窄条。在59幅亮弧比例介于3%至95%的卫星影像上进行测试，旋转误差中位数为0.45度，而在存在合成云的情况下为0.56度。在搜索区域包含月球车真实位置的模拟行驶中，搜索面积每增大十倍，为将90%的位置定位到500米以内所需的行驶距离增加0.7至0.8公里；高度角约束使该距离缩短了1.4公里，已知航向使其缩短了1.0至2.8公里。利用这些由影像得到的误差，作者在32个地点将LROC NAC地形模型生成的高程剖面与SLDEM2015地图进行了匹配搜索。在高地地形中，仅依靠航向时，行驶2公里后有49%的位置被成功确定，加入高度角后升至81%，将旋转作为概率使用时达89%，行驶5公里后成功率至少为95%。在月海中，成功率明显更低——行驶2公里后分别为8%、24%和35%，行驶5公里后为56%至77%，行驶10公里后为83%至91%——其成功程度与地形起伏同地图误差之比相一致。整个过程中月球车均为仿真模拟，作者指出，在月海地区，性能在很大程度上取决于月球车测量坡度和行驶距离的精度。

---

## 378. PAGE: Progress-Aware Reinforcement Learning with Hierarchical Advantage for Long-Horizon GUI Agents

**arXiv ID:** 2612.48089 | [PDF](https://arxiv.org/pdf/2612.48089v1)

**作者:** Qingliang Zhang `[一作]` (Nankai University), Dan Pei `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Optimization` `Transformer` `Reinforcement Learning` `Agentic AI` `Vision Language Model` `Multimodality`

大型视觉语言模型（LVLMs）在长时程GUI任务上表现优异，但其高昂的推理成本使小型视觉语言模型（SVLMs）在低成本本地部署方面更具吸引力，尽管二者之间存在显著的能力差距。广泛使用的强化学习算法GRPO在此类任务中存在两个关键局限：其二元的结果奖励无法在轨迹间提供中间进展信号，而其均一的优势估计导致轨迹内部出现语义盲视的信用分配。为解决这些问题，作者提出了PAGE——一种基于两大机制的强化学习方法：自动进展奖励构建，即通过迭代抽取从成功轨迹中归纳出结构化的评估标准，并借助多轮聚合生成稳定的连续进展奖励；以及分层优势计算，即将基于进展的轨迹间（inter-rollout）优势与通过LVLM驱动的任务切分和完成度验证获得的轨迹内（intra-rollout）子任务级优势相结合。在三个长时程GUI场景中，PAGE使用8B的SVLM实现了79.3%的平均成功率，较GRPO基线提升16.0个百分点，并与所评测的闭源LVLMs相比展现出具有竞争力的性能。

---

## 379. OrganicBench: Can Large Language Models Reason Like Chemists?

**arXiv ID:** 2612.48086 | [PDF](https://arxiv.org/pdf/2612.48086v1)

**作者:** Jiachen Shen `[一作]` (Institute for Artificial Intelligence, Peking University), Yaodong Yang `[通讯]` (Institute for Artificial Intelligence, Peking University)

**关键词:** `Artificial Intelligence` `Drug Discovery` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Graph` `Benchmark`

大型语言模型在编程和数学定理证明方面已展现出超越人类的表现，但在现实世界的自然科学问题上仍然表现不佳，这限制了其自主科学发现的潜力。为弥补这一差距，本文提出了OrganicBench——一个多模态基准测试，包含从已发表研究文献中选取的1,200多个具有挑战性的有机化学问题。模型需要根据以图像、SMILES字符串或分子图形式给出的问题描述，预测反应产物、推断关键中间体并推理反应机理——这些任务要求理解真实的反应条件、运用正确的化学知识，并进行超越事实记忆的复杂多步推理。评估结果表明，前沿的专有模型和开源模型在这些问题上均未能取得有竞争力的表现，并呈现出一贯的失败模式。过程层面的分析进一步揭示，失败发生在问题求解的多个阶段，暴露出广泛化学知识与可靠复杂推理之间的差距。因此，OrganicBench可作为衡量迈向具备能力的AI化学家进程的专业级基准。

---

## 380. The Visibility Trap: Visual Decoys Amplify Sycophancy in Vision-Language Models

**arXiv ID:** 2612.48087 | [PDF](https://arxiv.org/pdf/2612.48087v1)

**作者:** Yuantong Chen `[一作]` (Fudan University), Zhengyan Ding `[通讯]` (Third Research Institute of Ministry of Public Security)

**关键词:** `Computer Vision and Pattern Recognition` `Safty and Privacy` `Adversarial Attack` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文研究了视觉诱饵（即图像中与所提问题无关的可见内容）如何加剧视觉-语言模型的谄媚现象——即模型在用户给出错误纠正后放弃其原本正确的答案。作者提出了VDS-Bench基准，包含450对样本，这些样本共享相同的图像、问题、答案选项和反馈模板，仅在所建议的错误答案是否涉及视觉诱饵上有所不同，从而可以对"所建议的错误答案是否引用了视觉诱饵"进行受控比较。在四个领先的商业模型和四个开放权重模型上，作者发现，引用可见但无关图像内容的建议答案被接受的比率比不引用此类内容的建议答案高出12.8至38.5个百分点。在VDS-Bench的一个子集上进行的受控比较进一步表明，在保持问题、选项和反馈不变的情况下移除诱饵后，谄媚差距从11.7–43.9个百分点缩小至−1.0–7.1个百分点，证实诱饵是关键驱动因素。为缓解这一效应，作者从成对隐藏状态之间的差异中提取引导向量，并在推理阶段加以应用而无需更新模型参数；实验表明，该干预在大多数模型上能够降低谄媚程度，且对其他评估任务的影响很小，同时该方法也能很好地泛化到VDS-Bench之外的其他数据集。

---

## 381. S2LMem: Brain-Inspired Short- and Long-Term Memory for Continual Learning over Long Task Sequences

**arXiv ID:** 2612.48083 | [PDF](https://arxiv.org/pdf/2612.48083v1)

**作者:** Yunxiang Fu `[一作]` (The University of Hong Kong), Yizhou Yu `[通讯]` (The University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Computational Efficiency` `Meta Learning` `Transformer` `Image` `Sequential` `Benchmark`

在数百个任务的类增量持续学习场景中，模型需要同时具备抵抗灾难性遗忘、对新类别保持足够可塑性以及随任务序列增长仍保持高效推理的能力。为应对这些挑战，作者提出了S2LMem——一种由短期与长期内容寻址存储体构成的组合，被集成到预训练视觉Transformer中；其设计灵感源自类脑记忆系统，这类系统可使多任务知识共存而不产生严重干扰，且检索开销与已学任务数量无关。S2LMem在各任务间以及各Transformer层间共享：每个任务的训练首先通过梯度反向传播更新短期存储体中的键与值，随后将更新后的短期存储体注入长期存储体。由于这种注入可能破坏历史知识，作者进一步引入稳定长期固化机制（SLC），即维护并更新一组受保护的、被频繁检索的键，使两个存储体中对应的条目得到实质性固化而非被覆盖。在OmniBenchmark-1K上完成301个任务后，S2LMem取得67.13%的最终准确率（CARE为68.51%），同时额外参数减少94.4%，吞吐量提升19倍。在涵盖50至301个任务的四个基准测试中，将S2LMem与任务特定适配器相结合的混合配置为CARE和MiN均减少了额外参数并提高了吞吐量，最终准确率与CARE相差在0.12个百分点以内，并在MiN上提升2.19至4.92个百分点。

---

## 382. WeaveWAM: Weaving Public Human and Robotic Data into a Causal World Action Model

**arXiv ID:** 2612.48085 | [PDF](https://arxiv.org/pdf/2612.48085v1)

**作者:** Guanjie Chen `[一作]` (Riemann Dynamics), Yangguang Li `[通讯]` (Riemann Dynamics)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Data-Centric Learning` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `World Model` `Video` `Text` `Multimodality` `Sequential`

本文研究了如何将通用世界-动作模型（WAM）的规模化拓展到机器人遥操作之外，其思路是利用公开可得的人类视频、手持拍摄视频与机器人视频数据，而这一做法带来了一系列困难，包括运动头部相机与固定机器人相机的差异、非结构化叙述与灵巧手对夹爪的差异、异质的动作空间，以及动作执行之前所需的未来视频延迟。作者提出了WeaveWAM，一个约310亿参数的因果WAM，仅在开源与开放获取数据上进行预训练和中期训练，它将稀疏视频骨干与紧凑的动作专家模块耦合在非对称块因果注意力之下，从而把自生成的视觉目标与以动作为条件的未来动态分离开来，实现稀疏目标复用与无需视频的闭环更新。自生成目标锚定于序列起点且无需预先给定任务时长，从而将时域长度与刷新率解耦，统一了回合末端引导与周期性局部引导，并通过噪声与随机丢弃训练保持对不完美目标的鲁棒性。作者构建了一个分四阶段的数据引擎，对超过60,000小时的第一人称视频进行处理，包括相机跳变过滤、三维手部-相机重建，以及采用径向tanh PRoPE的视觉语言模型审核式反后见叙述生成，随后将低运动幅度的人类手部桥接到机器人夹爪，并把过滤后的机器人日志统一为观测到的末端执行器轨迹。在下游评测中，WeaveWAM在RoboTwin 2.0上取得96.37%（在所有基线中综合表现最高），在探索性的RoboDojo评测中裸结果为28.53%（使用轻度适配的采集装置时为31.48%），并在单张RTX 5090上以W4A16量化实现90.0%/80.0%的真实世界双臂成功率、每秒37.8至50.0次动作，表明通过"编织"公开的人类与机器人数据，即可为通用操作构建可扩展的基础，而无需专有的遥操作机队。

---

## 383. See More from Less: Sample-Efficient Generative Feedback for Fine-Grained Visual Understanding

**arXiv ID:** 2612.48067 | [PDF](https://arxiv.org/pdf/2612.48067v1)

**作者:** Jiaxuan Zhang `[一作]` (University of Chinese Academy of Sciences), Qingming Huang `[通讯]` (University of Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Computational Efficiency` `Representation Learning` `Data-Centric Learning` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Multimodality`

本文研究了如何通过生成式反馈提升CLIP的细粒度视觉理解能力，同时降低现有方法对数据和计算资源的巨大需求。作者识别出样本效率低下的两个来源：一是投影表示向共享常数坍缩，削弱了对CLIP的梯度反馈；二是层级信息利用不足，仅依赖单一或少数层级的监督限制了每个样本所提供的反馈，而简单地将多个层级组合则会引入相互冲突的梯度。针对这些问题，作者提出了样本高效生成式反馈方法（SGF），一方面采用间隔正则化，促使匹配的图文条件所对应的重建损失以正间隔低于不匹配条件，从而保留图像特有的信息；另一方面采用层级提升策略，在保留先前目标的同时逐步整合由粗到细的监督，使早期目标有时间趋于稳定后再引入更细粒度的监督，以减少跨层级干扰。在六种CLIP骨干网络上的实验表明，SGF仅使用8.4万个训练样本即取得了最先进的细粒度感知性能——训练数据量比已有方法至少减少82%，并且相比最快的竞争方法实现了5.8至9.1倍的训练加速，凸显了其更优的样本效率。

---

## 384. The Precision Trap in Continual Low-Precision Adaptation

**arXiv ID:** 2612.48059 | [PDF](https://arxiv.org/pdf/2612.48059v1)

**作者:** Igor Svoboda `[一作]` `[通讯]` (Igor Sikorsky Kyiv Polytechnic Institute), Igor Svoboda (Igor Sikorsky Kyiv Polytechnic Institute)

**关键词:** `Machine Learning` `Computational Efficiency` `Domain Adaptation` `Optimization` `Transformer` `Large Language Model` `Text`

本文研究了当正交持续学习方法——其设计思路是使新的权重更新与受保护的激活子空间保持正交，从而保护先前任务——被部署到生产环境中的 bf16 与 FP8 硬件网格上时出现的精度陷阱，在此类硬件上典型的持续更新量比最低有效位（ULP）小数十到数百倍。作者针对粗粒度舍入规则证明了一种双向的精度权衡关系，并在四个开放权重语言模型的 858 个线性层以及 AdamW LoRA 更新上进行了实证验证：最近舍入会以一条无参数曲线所决定的比率将低于 ULP 的更新归零，而无偏随机舍入虽然仅通过跳变到相邻网格点来保持期望更新，却会向受保护子空间注入方差；当块宽度不超过子空间秩时，跨相互独立满秩块的块相关舍入仍会将误差泄漏到受保护子空间中。在使用 fp32 激活以隔离 bf16 激活噪声进行评估时，在 100 个合成步上，FP8 主权重导出会使输出 KL 散度膨胀至未折叠 fp32 基线的 9.7–12.4 倍（采用随机舍入时），在使用误差反馈或抖动技术时最高可达 15.7 倍。为摆脱基础网格折叠问题，作者提出冻结量化后的基础权重，将更新维护在一个固定秩的未折叠 fp32 存储库中，并通过低秩 QR-SVD 对各任务进行整合；在秩为 16 时，该方法可将受保护子空间的泄漏保持在约 10⁻¹⁵ 的水平，相比适配后的 bf16 线性权重仅增加约 1.2% 的服务内存开销，并保持了持续可塑性。

---

## 385. BeamLearner: Learnable apodization and super-resolution for delay-and-sum beamforming

**arXiv ID:** 2612.48023 | [PDF](https://arxiv.org/pdf/2612.48023v1)

**作者:** Christopher Hahne `[一作]` `[通讯]`, Christopher Hahne

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Object Detection` `Object Tracking` `Optimization` `Image` `Biomedical Data` `Ultrasound`

本研究探讨了在超声成像中学习式接收变迹（apodization）何时能够改善微泡定位与B模式图像重建，并提出了BeamLearner——一种可微分的延迟求和波束形成器，它利用延迟后的通道信号来预测每个接收阵元对每个像素的贡献程度。在超声定位显微成像中，仅凭微泡位置即可同时联合训练该波束形成器与一个超分辨率定位器。在使用全阵元、等权接收的干净仿真条件下，用学习式定位器替代径向对称假设，使微泡检测的Jaccard指数从63.7%提升至88.0%，而进一步学习接收权重后该指数升至88.6%。在存在杂波的情况下，学习式变迹的效果更为显著：训练时加入杂波增强、测试时使用-1 dB仿真杂波，Jaccard指数从等权重的69.0%提升至学习权重的81.2%；对于匹配上的微泡，学习式变迹使定位均方根误差降低了29%。在同一训练方案下，干净帧上的相对误差降低幅度从使用128个接收阵元时的6%增大到使用32个阵元时的20%。在一例大鼠脑 recordings 中，采用辅助图像监督训练的变体模型产生的轨迹数量多于等权重模型。作者通过将每个像素处权重之和固定，从而将相对加权与局部增益的作用分离开来，发现在八个位点的B模式成像中，局部增益调整几乎解释了重建误差的全部降低；而在-1 dB杂波条件下，即使固定增益，学习式权重仍保留了微泡定位误差降低量的63%。

---

## 386. Catalog of Field-specific Ethical Requirements for AI Certification

**arXiv ID:** 2612.48153 | [PDF](https://arxiv.org/pdf/2612.48153v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society` `Safty and Privacy` `Review/Survey Paper`

本研究探讨了在艺术、生物特征画像、工业与关键基础设施、执法、医疗与护理以及社交网络等领域部署人工智能应用时如何应对伦理挑战。本研究是"Zertifizierte KI"（认证人工智能）项目的一部分，该项目是北莱茵-威斯特法伦州经济、创新、数字化与能源部资助的KI.NRW旗舰项目，旨在开发可信人工智能的认证方法。在此前两项研究成果的基础上——一项是记录了人工智能系统18个潜在应用领域的用例目录，另一项是提出了通用原则、评估标准、规范性建议和实践实施方案的人工智能认证通用伦理要求目录，以帮助开发者及其他利益相关者将可信人工智能开发作为一项务实的工作来推进——本研究探索了这些通用伦理原则和实践如何映射到具体应用领域，为领域特定的伦理反思提供指导和基础。

---

## 387. Micro-Dynamic Diffusion: Learning 4D Micro-Expression Dynamics via One-Step Conditional Denoising

**arXiv ID:** 2612.48139 | [PDF](https://arxiv.org/pdf/2612.48139v1)

**作者:** Jialiang Sun `[一作]` (Nanjing University of Posts and Telecommunications), Guoying Zhao `[通讯]` (University of Oulu)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Representation Learning` `Computational Efficiency` `Diffusion model` `Video` `Image`

本文研究四维微表情识别（4DMER）所面临的挑战：现有的判别式方法缺乏对微表情强度演化的显式建模，且依赖粗粒度的类别级监督，难以对细粒度面部肌肉运动提供有效指导，同时三维观测中的噪声进一步阻碍了细微动态的建模。为此，作者提出了微动态扩散模型（MdDiff），该方法将条件去噪扩散概率模型（DDPM）的逆向扩散过程从目标引导的样本合成重新诠释为强度引导的微动态建模，用微表情内部强度转移特征替代外部指定的条件。通过利用DDPM固有的渐进式多尺度腐蚀特性，MdDiff提供了密集的特征级约束，并显式建模低强度到高强度过渡过程中的细微面部形变，从而生成判别性更强的微动态表示。DDPM的噪声公式化还提升了对噪声输入的鲁棒性；训练过程遵循标准DDPM流程，而推理阶段仅需单步逆向去噪即可高效完成。大量实验表明，MdDiff能够有效捕捉细微的面部形变，并在4DMER任务上取得具有竞争力的结果。

---

## 388. Identifiability of Policy-Change Attribution from Endpoint Logs of First-Match Firewalls

**arXiv ID:** 2612.48019 | [PDF](https://arxiv.org/pdf/2612.48019v1)

**作者:** Özkan Canay `[一作]` (Sakarya University), Fatmir Garri `[通讯]` (Sakarya University of Applied Sciences)

**关键词:** `Cryptography and Security` `Explainability and Interpretability` `Optimization` `Tabular` `Benchmark`

本文研究了在仅能获取首匹配防火墙端点日志的情况下，将固定模型的误差变化归因于单项编辑的可识别性问题——此类日志仅记录策略一次性提交前后的动作及起决定作用的规则，而不包含仅应用了部分编辑的中间策略。作者刻画了在可交换的单槽位变更下，端点日志对首匹配规则列表所能识别的内容，并提出一种符号求值器，该求值器读取端点日志、变更文法、流量权重和模型预测，通过状态通道与动作通道为每个联盟风险给出区间界定，并在两个通道均不开放时实现识别。作者证明，当文法能够实现求值器所留的每一种开放赋值时（如无约束区域文法即是如此），不可识别性恰发生在开放的通道处；并且在某一秩条件下，Shapley 值可被识别当且仅当所有联盟风险可被识别。在实证方面，对普查之前冻结的预测在三种更大规模文法的逾 6020 万次分层-世界评估中均成立，未违反任何普查判据，负控制能够检测出人为植入的违规，独立验证器结果一致；精确的文法可实现性在 28% 至 46% 的问题上，相较于逐单元的首匹配盒子，实质性地收窄了份额界限，且低于预先设定的 50% 阈值；将标准的不完全对策补全类应用于中心化风险对策时，在 46% 至 91% 的问题上不可行。在一个受控基准上，仅依赖日志的估计器与两个经过调参的树集成模型均未能通过锁定的归因检验，而一项预设检验并未显示出规则重叠与误差之间的预期关联。作者指出，该设定使用的是合成文法并配有完整、无噪声的端点日志，而某项具有启发意义的企业审计中，90.5% 的记录缺少规则标识符，因而并不属于本文的设定范围。

---

## 389. Air-Ground Cooperative Perception of Off-Road Traversability for GNSS-Denied Environments without Prior Maps

**arXiv ID:** 2612.48133 | [PDF](https://arxiv.org/pdf/2612.48133v1)

**作者:** Minjian Li `[一作]` (Tsinghua University), Zhang Chen `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Pose Estimation` `Simultaneous Localization and Mapping` `Point Cloud`

本工作研究了在无GNSS且无先验地形图的条件下，面向越野通行性估计的空地协同感知问题：地面机器人需利用空中扫描数据以及通过受限无线链路传输的位置更新，确定自身轨迹相对于车轮的位置。时间与相对位置误差会导致地图上的轨迹发生偏移，因此地面机器人从用于通行性建图的同一空中语义点云中提取配准特征，通过匹配树干等共有表面来估计旋转量并校正两次曝光之间的测量位移。在两个仿真环境中的六条林地路线上，地面机器人单独行驶时可完成36次行驶中的31次，而在2 MB/s带宽的空中支持下则完成了全部36次行驶。以240秒对失败进行计分后，在具备空中协作的情况下，平均行驶时间在一个环境中降低了48.55%，在另一个环境中降低了44.05%。

---

## 390. A Unifying Perspective on Byzantine-Resilient Gradient Coding

**arXiv ID:** 2612.48108 | [PDF](https://arxiv.org/pdf/2612.48108v1)

**作者:** Adrian Wüllner `[一作]` (Technical University of Munich), Mr. Luis Massny `[通讯]` (Technical University of Munich)

**关键词:** `Information Theory` `Optimization` `Computational Efficiency`

本文研究了分布式环境下的拜占庭鲁棒梯度编码问题：在该环境中，主节点以冗余方式将梯度计算任务分配给多个工作节点，其中最多有 s 个节点可能受攻击者控制，且允许进行本地计算和交互式通信。已有工作表明，若主节点在本地执行少量梯度计算，则可将所需的任务复制因子从 2s+1 降至 s+1，但现有方案仅在任务复制因子能够整除工作节点总数的限制下才能实现这一最少的本地计算次数。作者通过推广并统一已有方法，形成一个统一框架，从而消除了这一整除性限制。

---

## 391. Reasoning-Privileged Answer-First Tuning: Zero-Decode Language Models for Efficient Decision Tasks

**arXiv ID:** 2612.48121 | [PDF](https://arxiv.org/pdf/2612.48121v1)

**作者:** Longchao Da `[一作]` (Microsoft), Ritwik Saxena `[通讯]` (Microsoft)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Knowledge Distillation` `Classification` `Retrieval` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Chain-of-Thought` `Text`

部署在服务场景中的小语言模型面临严格的推理吞吐量要求，而标准的"先推理"范式会引入大量的自回归解码开销，因为最终的任务决策只有在完整推理序列生成完毕后才能获得。本工作提出将输出结构重新审视为一种推理优化机会，通过把输出顺序从"先推理"重新设计为"先答案"，使任务决策在自回归解码开始之前就已呈现。然而，朴素的"先答案"监督微调可能会降低质量，因为答案前的推理过程提供了有用的决策监督信号。为解决这一问题，作者提出了"推理特权先答案"（Reasoning-Privileged Answer-First，RPAF）微调框架，该框架将教师模型中蕴含推理信息的决策信号迁移到"先答案"的学生模型，使学生模型在保持即时决策访问能力的同时，质量达到甚至超越"先推理"范式。作者进一步提出预填充-Softmax推理（Prefill-Softmax Inference，PSI），通过单次前向传播直接读取任务特定标签的logits，完全消除自回归解码，同时仍允许按需生成推理内容，以支持事后可解释性分析与持续优化。该范式在匹配、多选问答和相关性排序等决策任务上得到验证，与其他基线方法相比，吞吐量提升显著。

---

## 392. ESD: Beyond Data and Model Scaling for Embodied Self-Driving

**arXiv ID:** 2612.48132 | [PDF](https://arxiv.org/pdf/2612.48132v1)

**作者:** Zixiang Ren `[一作]` (COOWA Tech Co., Ltd.), Hui Xue `[通讯]` (COOWA Tech Co., Ltd.)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Computational Efficiency` `Data-Centric Learning` `Transformer` `World Model` `Image` `Sequential` `Benchmark`

本文针对标准端到端自动驾驶轨迹模仿学习中空间上下文利用不足、短时程交通动态建模缺失以及多目标行为约束缺位的问题——在该范式下，每个记录的场景主要由单一已执行的自车轨迹进行监督。作者提出了监督效率问题，即在固定数据集、感知接口和车载算力预算下，最大化从每一记录帧中提取的与决策相关的学习信号，并将其实例化为 ESD（Embodied Self-Driving，具身自动驾驶）——一个围绕 64 个 token 场景瓶颈构建的紧凑式 BEV 到轨迹规划器。ESD 耦合了三种集中于离线阶段的机制：非对称的"全局 + 导航查询"瓶颈（32G+32N），将路径无关的全局上下文与路径锚定的走廊检索相分离；一个仅在训练阶段使用的轻量级残差世界模型，在已分离的当前几何表征之上训练全局查询预测短时程动态前景演化，且不带来任何运行时开销；以及 DriveOptimizer，一种训练后的梯度协调器，围绕主模仿锚点对辅助的运动学、安全性与舒适性目标进行分解，以防止轨迹漂移。在 731 万个规划帧上训练、并在与训练片段不重叠的 7,510 帧基准上评估，ESD 相比同构的 64-token 基线将五秒位移误差（ADE5/FDE5）分别降低了 21.85%/23.47%，并将无碰撞率（NC）提升 5.62 个百分点至 96.74%，同时仅使用 1021 万激活参数，在单张 A100 GPU 上的 FP32 延迟为 18.23 毫秒。结果表明，结构化的空间、时序与梯度层面的监督能够在固定语料和几乎不变的在线计算开销下，显著提升端到端规划的精度与安全性。

---

## 393. Coverage Is Not Credit: Auditing Tool-Use Decisions and Text Planning in Agentic Reinforcement Learning

**arXiv ID:** 2612.48111 | [PDF](https://arxiv.org/pdf/2612.48111v1)

**作者:** Peng Shi `[一作]` (Tencent Inc.), Qinglin Lu `[通讯]` (Tencent Inc.)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Explainability and Interpretability` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Benchmark`

本文研究了智能体强化学习中的一个根本性问题：对某个工具动作进行采样并不能保证它在训练目标中获得可观的权重。作者在三个粒度上审计了这一落差——工具使用决策本身、以工具观测为条件的规划，以及描述每个输出的指令片段——并借助一个九宫格产品排版任务展开实验：智能体在首次检索后需决定是再次检索还是停止，然后为每个格子撰写一条描述。GRPO 和优势放大等标准方法均无法学出停止行为（279 个验证产品中为 0 个），而构造式分组（强制将合法动作标签纳入每个分组并改变优势基线，同时保持规划轨迹数量不变）在同一批 279 个产品中的 47 个上取得了成功。然而，即便这些标签被采样到，训练权重也未能有效扩散：在四次排版运行中，按基础权重统计的后期有效分支数仅为 1.02–1.15；在纯文本的 HotpotQA 改编任务上，该数值在全部四个随机种子下从 1.816 降至 1.373。强制续写实验表明，偏好标签与非偏好标签在回报上存在差异，但在格子质量上并无差异，从而将选择与生成区分开来。将结果反馈路由至指定某个格子的指令片段可改善渲染出的格子，但片段权重 w 与停止决策之间存在权衡：w=0.5 在 236 个可联合评分的产品上将低格子率降低了 3.86 个百分点，却完全消除了停止行为；而 w=0.1 在全部三组种子匹配比较中均降低了该比率（平均 1.46 个百分点），并在 279 个产品中的 53–55 个上保留了停止行为。盲评评审在每一个种子下都更偏好低权重网格（在 540 个产品-种子配对中，非平局的平均偏好率为 66.5%），另一评审模型家族在原始比较中同样发现最差格子得分更高。作者据此得出结论：采样、加权与结果三者可能彼此脱节，而恰当的审计必须同时报告三个维度——采样了哪些工具使用决策、目标如何对其所诱导的规划进行加权，以及指令片段在渲染输出中取得了何种效果。

---

## 394. Self-Localization and Relative Obstacle Pose Estimation During Underwater Supermaneuvers

**arXiv ID:** 2612.48138 | [PDF](https://arxiv.org/pdf/2612.48138v1)

**作者:** Chuanjing Hu `[一作]`, Dixia Fan `[通讯]`

**关键词:** `Robotics` `Pose Estimation` `Object Detection` `Object Tracking` `Autonomous Driving` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Recurrent Neural Network` `Reinforcement Learning` `Simultaneous Localization and Mapping` `Image` `Multimodality` `Sequential`

在水下超机动飞行过程中，快速转向会导致已建图的标记物离开视野，同时相似的障碍物发生重叠，从而产生身份混淆（identity switch），其表现类似于相机运动。为解决这一问题，作者提出了一种立体惯性系统，可在地图中估计机器人的位姿，并估计未标记环（未知尺寸与位置）相对于载体的位姿。该方法的核心是转向感知定位（Turn-Aware Localization，TAL），它能够预测特征覆盖的空缺，在线细化相机投影模型，并在标记物重新出现时利用曝光时刻的视觉—惯性姿态倾斜来约束地图对齐。系统训练了两种循环策略：第一种称为 RAISE（基于环关联与不变性的尺寸估计），负责将立体观测分配给各个环或暂缓处理存在歧义的匹配，并利用每个环直径恒定的特性进行自监督回归，以校正依赖视角的拟合偏差；第二种称为 CAMS（一致性感知运动共享），它在两个时间窗上联合估计由静止环所反映的相机运动，并依据观测质量与环间一致性选择合适的运动估计。在 113 次水下拖曳试验中，TAL 将位置均方根误差的中位数从初始对齐的 OpenVINS 的 9.17 厘米降至 6.04 厘米。RAISE 正确解决了全部 792 个具有已知身份身份的决策（691 次匹配、101 次等待），并在 50 个单独评估的序列上，将开口直径的平均绝对误差从轮廓拟合的 1.972 厘米降至 0.648 厘米。在双环重放实验中，CAMS 使环中心误差的第 99 百分位数相对于独立补偿降低了 44.1%；与保持上一次立体拟合结果相比，完整补偿使第 95 百分位数降低了 76.1%。

---

## 395. Flow Map Credit Assignment for Diffusion Reinforcement Learning

**arXiv ID:** 2612.48168 | [PDF](https://arxiv.org/pdf/2612.48168v1)

**作者:** Ke Hu `[一作]` (KlingAI Research), Peiqin Sun `[通讯]` (KlingAI Research)

**关键词:** `Machine Learning` `Generation` `Optimization` `Reinforcement Learning from Human Feedback` `Knowledge Distillation` `Reinforcement Learning` `Diffusion model` `Flow-based Model` `Rectified Flow` `Stochastic Differential Equation` `Ordinary Differential Equation` `Image`

在线强化学习在将扩散模型与流模型对齐至终端奖励时，面临着精确的步级信用分配难题，而现有方法往往噪声大、代价高。作者认为，步级信用分配应当利用生成模型自身的轨迹结构，而非依赖昂贵的轨迹组，并据此提出流映射策略迭代（Flow Map Policy Iteration, FMPI）——一个以流映射作为评论家（critic）的扩散对齐在线框架。其核心机制在于：由于流映射可将任意噪声状态直接映射到其干净的确定性终点，因而在终端奖励下满足贝尔曼方程，从而将策略评估归约为流映射蒸馏；该评论家进而通过逆向SDE扰动实现零阶梯度策略改进，在无需提示词组或价值模型的情况下产生具有步级信用的标准策略梯度。实验结果表明，FMPI收敛更快、对齐效果优于现有基线方法，并能同时生成一个对齐的少步流映射，指向一种在线对齐与少步蒸馏相互直接增强的统一范式。

---

## 396. DriveROM: Controllable Autoregressive Driving Video Generation with Read-Only Memory

**arXiv ID:** 2612.48156 | [PDF](https://arxiv.org/pdf/2612.48156v1)

**作者:** Jiaxin Wei `[一作]` (Technical University of Munich), Xiaozhi Chen `[通讯]` (ZYT AI Team)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Autonomous Driving` `Data Synthesis` `Transformer` `World Model` `Video` `Sequential`

本工作研究了面向闭环仿真的日志条件驾驶视频生成问题：模型需在给定初始帧、带位姿的日志视频以及查询轨迹的条件下，自回归地生成所记录场景中对应查询轨迹的视角。与现有视频生成方法（或想象合理场景，或从显式重建的几何进行重渲染）不同，所提出的DriveROM将记录视为固定的只读记忆，在两种尺度上向生成器输入相机位姿信号——绝对外参以及归一化到共享坐标系下的相对自车运动增量。非对称注意力机制强制信息从日志帧向目标帧单向流动，同样的非对称设计也被应用于键值缓存，从而支持4步逐帧自回归展开。在真实驾驶视频上的实验表明，DriveROM在所评估方法中取得了最优的PSNR和轨迹精度，同时在感知质量方面仍具竞争力；其中定量协议用于衡量同场景下的轨迹延续能力，定性示例则展示了偏离记录路径的查询轨迹。

---

## 397. Detecting and Mitigating Confabulation in Long-Form Biomedical Summaries

**arXiv ID:** 2612.48158 | [PDF](https://arxiv.org/pdf/2612.48158v1)

**作者:** Adi Simhi `[一作]` (Technion -- Israel Institute of Technology), Hendrik Luuk `[通讯]` (Machine Learning and Computational Sciences, Pfizer Research and Development)

**关键词:** `Computation and Language` `Classification` `Drug Discovery` `Safty and Privacy` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Biomedical Data` `Benchmark`

结合检索增强生成（RAG）的大语言模型正日益被用于综合生物医学文献，以支持药物研发和临床决策，但这类模型往往会产生难以检测的不忠实（幻觉）陈述。为解决这一问题，作者基于1,403个基因—功能查询所检索到的文献证据构建了一个问答数据集，并提出了一套详尽的虚构（confabulation）分类体系，其子类型彼此互斥，包括注入超出上下文范围的实体以及对上下文内实体进行无依据的重构。作者使用一条自动化的忠实性判定与子类型划分流程，该流程在由五位评审者对221条陈述所作的人工标注上进行了验证，并据此量化了注意力头消融和缓解指令对虚构现象的影响。结果显示，忠实性判定与评审者一致标注的符合率为83.6%，子类型划分在重复评估中与专家标注的符合率为81.0%。将通用忠实性请求与子类型特异性指令相结合的提示，相比仅使用通用缓解指令，显著降低了不忠实陈述的比例；不过，冗长的指令会因生成更长的回答而增加每个问题产生的不忠实陈述数量，且并未带来每条陈述层面进一步改善的证据。子类型特异性指令对"注入"的削减作用按比例大于对"重构"，且在匹配回答长度后差异依然显著，这支持两种虚构类型之间存在功能性区别。在注意力头消融方面，当纳入所有消融情形时，单头均值消融在某些注意力头上显著影响虚构的纠正与引入；但若仅限于实际改变了目标文本的消融情形，则不再显著，这表明必须在真正改变文本的消融中评估各注意力头的特定贡献。总体而言，缓解效果方面的发现支持将通用指令与简洁的子类型特异性指令相结合。

---

## 398. Passive, Active, and Hybrid Mechanisms against Adversarial Clients in Information-Theoretically Private Federated Submodel Learning

**arXiv ID:** 2612.48150 | [PDF](https://arxiv.org/pdf/2612.48150v1)

**作者:** Minchul Kim `[一作]` `[通讯]` (Sejong University), Minchul Kim (Sejong University)

**关键词:** `Cryptography and Security` `Federated Learning` `Safty and Privacy` `Adversarial Attack` `Anomaly Detection` `Image`

信息论隐私保护的联邦子模型学习（IT-PFSL）能够向服务器隐藏客户端的子模型访问模式，但正是这种对称性放大了拜占庭式破坏的影响，因为单个恶意上传即可在一轮内污染多个子模型。已有工作中的"仅回滚"被动基线虽能恢复此前的状态，却无法剔除恶意客户端，而且在存储受限的压力测试场景下会丢失所需的干净锚点，并在达到保留更新目标之前就已终止。针对这些协议层面的缺陷，作者设计了一种主动机制，由客户端协同验证可疑的状态转移并移除已被证实的对抗性客户端；同时提出了一种混合机制，将低成本的基于回滚的检测与基于触发器的验证相结合，并可进一步引入服务器触发的异常筛查以识别可疑的回滚模式。评估工作既包括大规模模拟器（衡量完成时间、通信开销和客户端侧的时间泄漏），也包括序列化的 CIFAR-10 实验（报告下游准确率/损失、后门攻击成功率（ASR）以及检测器阈值行为）。在 10 个随机种子的 CIFAR-10 符号翻转压力测试中，无防御、主动机制和混合机制的干净准确率分别为 0.1000±0.0000、0.5696±0.0288 和 0.5803±0.0425，表明两种所提防御均能在无防御情形的基础上大幅恢复准确率。在模型替换后门压力测试中，具备异常感知能力的混合机制将最终 ASR 保持在 0.0036±0.0114；在代表性的大 N_s 模拟器设置下，其完成时间仅为无对抗情形下的 1.023 倍，而主动机制为 1.608 倍、被动机制为 1.823 倍，说明混合机制在鲁棒性与效率之间提供了最佳折衷。

---

## 399. From Mixed Readings to Reliable NO2 Estimates: Mechanism-Informed Historical Contribution Modeling for Mobile Sensor Calibration

**arXiv ID:** 2612.48127 | [PDF](https://arxiv.org/pdf/2612.48127v1)

**作者:** Yuzhuang Pian `[一作]` (Sun Yat-sen University), Yonghong Liu `[通讯]` (Sun Yat-sen University)

**关键词:** `Artificial Intelligence` `Representation Learning` `Data-Centric Learning` `Transformer` `Auto Encoder` `Time Series` `Sequential`

低成本车载传感器的可靠标定是实现道路级空气质量监测的关键，但传感器响应滞后与车辆运动会使当前读数保留近期暴露的信息，而可靠的参考标签仍然稀缺。现有标定方法主要依赖静态映射或隐式时序表征，难以显式建模历史影响，也无法在不将混合浓度读数视为参考目标的情况下利用无标签轨迹。为此，本文提出移动感知残差反演网络（MobiRIN），作为一个机制知情的移动NO2标定框架，它从电极信号中导出上下文条件化的表观响应，并采用移动自适应Mamba2在不规则采样与车辆运动条件下建模传感器动态，从而实现对总体历史影响及近期观测相对贡献的估计，以完成有限记忆标定；掩码电极预训练可在有监督标定之前从无标签轨迹中学习传感器动态与移动模式，而有界细化与异方差不确定性估计则提升了标定灵活性并刻画了样本相关的可靠性。利用广州车辆轨迹进行预训练、以共位测量进行实验评估的结果表明，MobiRIN取得了7.86 ppb的MAE、9.97 ppb的RMSE和0.22的sMAPE，相较最优基线分别提升5.76%、4.50%和4.35%，敏感性分析与消融实验进一步验证了所选设置的合理性以及各提出组件的互补贡献。

---

## 400. BeyondHit: Training a Reference-Guided Agent for Product Grid Advertising with DC-GRPO

**arXiv ID:** 2612.48115 | [PDF](https://arxiv.org/pdf/2612.48115v1)

**作者:** Peng Shi `[一作]` (Tencent Inc.), Qinglin Lu `[通讯]` (Tencent Inc.)

**关键词:** `Artificial Intelligence` `Generation` `Optimization` `Reinforcement Learning from Human Feedback` `Graph Neural Network` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Contrastive Learning` `Image` `Text` `Graph` `Multimodality`

本研究针对单一商品生成多样化商业广告宫格布局、同时保持事实准确性的难题展开：历史成功广告虽提供了可复用的创意结构，但其商品特定内容无法直接复用。作者提出 BeyondHit 系统，将历史广告组织为由共享创意属性相连的聚类图，以为目标商品生成替代性的九宫格广告；其中语言策略从图中选取参考结构，并为冻结的渲染器撰写有事实依据的生成方案。为从整宫格结果训练该策略——单一轨迹级奖励需同时覆盖简短的参考决策与冗长的方案撰写，且停止动作在常规 rollout 组中过于稀少——本文提出分布校正的组相对策略优化（DC-GRPO）：构建覆盖每一个合法第二轮标签的分组，采用选择对比加权以策略探测质量对标签均值加权，并使用标签内对比来比较各标签下的后续续写，同时将信号路由至特定 token。在匹配轨迹预算的 50 次更新后，DC-GRPO 在 279 个验证商品中的 47 个上于一次参考后停止，而标准 GRPO 与五倍动作优势对照均无一例停止；转为停止的商品具有更高的初始参考重叠度，且在九个留出分歧样本对上，单参考宫格在全部九例中均覆盖了卖点清单，而双参考宫格仅覆盖九例中的四例，表明 DC-GRPO 使第二轮参考决策变得可学习，且离线回报与 GRPO 相当。

---

## 401. The Price of Batching in Top-k Selection

**arXiv ID:** 2612.48209 | [PDF](https://arxiv.org/pdf/2612.48209v1)

**作者:** Xinche Zhang `[一作]` (Tsinghua University), Sen Song `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Data-Centric Learning`

本文研究了top-k选择问题中批处理的代价：策展者可以先检查b个标签，再从一个可能包含未检查项目的候选池中选出k个项目，所关注的问题是采用分批请求标签而非顺序请求会损失多少个正例项目。在独立性假设下，要精确达到顺序式最优可能需要⌈b/2⌉个批次，但作者证明最坏期望损失在单批次情形下仅为√b量级、在两批次情形下仅为(b log b)^{1/4}量级，并给出了两种情形的精确首项常数，同时对任意固定的批次数给出了相匹配的速率。在依赖情形下，即使每一次观测都保持排序不变，单批次的损失仍可能呈线性增长，不过增加第二个批次可将其降至b^{2/3}量级。作者仅利用秩信息推导出了顺序式最优策略，并在独立性条件下给出了最优的单批次策略。在对68个目标进行的探索性重放实验中，在固定秩处对分数进行重新校准后，顺序检查相对于单批次检查的平均优势在5%和1%的配额下均缩小到不足半个命中。

---

## 402. TetrisDog XR: Evidence-Based Human Supervision for Physical AI and Embodied Robots

**arXiv ID:** 2612.48208 | [PDF](https://arxiv.org/pdf/2612.48208v1)

**作者:** Zoe Li `[一作]` (University of Washington), Xu Chen `[通讯]` (University of Washington)

**关键词:** `Human-Computer Interaction` `Robotic Intelligence` `Optimization` `Simultaneous Localization and Mapping` `Image` `Biomedical Data` `Ultrasound`

本文研究了观测的来源（provenance）与空间对齐方式如何制约物理人工智能与具身机器人系统中人类监督者排除某一目标的决策，并指出两台摄像头可能仅仅因为都检查了错误的货架排而产生错误的"一致"。作者提出了 TetrisDog XR 界面，该界面明确规定了如何显示所选区域、覆盖该区域的证据，以及在空间映射发生变化时必须撤回的结论。作者推导出了在配准不确定条件下的精确检查预算，并刻画了在何种情形下仅花费一次可信参考检查即可保留完成验证的能力。在一项合成货架审计实验中，一次共享的单排偏移在 49 个可能匹配中造成了 15 次错误排除；考虑该偏移可避免全部 15 次错误，而更大的偏移则会使该保证失效。在另一项对 5,456 次录制超声扫描的回放实验中，精确规划在 36 种设置中的 12 种里降低了模拟检查的最坏情况总成本，并在其余 24 种中与更强的受限基线持平。综合来看，这些结果界定了新视角何时能够消除歧义、以及监督者何时需要不同的空间参考。文中通过单操作者的走查演示展示了该界面，但对比性的人类性能表现与物理环境下的恢复能力仍有待检验。

---

## 403. Entropy tensorisation from random restrictions: One influence criterion for colourings and mutual choices

**arXiv ID:** 2612.48223 | [PDF](https://arxiv.org/pdf/2612.48223v1)

**作者:** Magnús M. Halldórsson `[一作]`, Chhaya Trehan `[通讯]`

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文针对有限乘积空间上的近似熵张量化问题建立了一个判据，即使当每个坐标与其他坐标的相互作用数目不断增长时，该判据依然有效。该方法将随机限制（random restrictions）与自由坐标之间条件影响的界相结合，其基础是 Chen、Liu 与 Vigoda 以及 Blanca 等人的随机分块方法，并且尤为重要的是，它允许自由顶点即使在硬约束下也能形成大连通分量。作者将该判据应用于四个基于图的采样问题，每个问题所得到的张量化常数均与顶点数 n 和最大度 Δ 无关，同时给出了 Glauber 动力学从任意可行初始构型出发达到 O(n log(n/ε)) 次更新的混合时间界。对于一致的正常 q-着色，当 q ≥ max{Δ+2, (1+δ)Δ}（δ > 0 为任意固定常数）时，该框架重现了 Shao 与 Shi 所得的熵张量化界和最优混合时间界。对于加权正常表着色（每个表中最大权重归一化为 1），当每个顶点 v 处的表权重总和至少为 deg(v) + max{2, δΔ} 时，同样的界成立。对于同时含硬约束与软约束的加权表 Potts 模型，将相应的条件中的度数替换为关联边惩罚之和、将 Δ 替换为该类和的最大值即可。第四个应用研究完全图上的相互偏好问题：n 个人中每人选择另一个人或弃权，每一对相互选择的人为构型权重贡献一个因子 R ≥ 1；对任意固定的 0 < δ < 1，当 1 ≤ R ≤ n^{1−δ} 时可得到同样的界，而当 R = n^γ（0 ≤ γ < 1 固定）时，证明了最优张量化常数在 n → ∞ 时收敛于 1 + γ/(2(1−γ))。

---

## 404. TraCo: Trajectory Compilation for Recognizing Emerging Information Needs in LLM Agents

**arXiv ID:** 2612.48189 | [PDF](https://arxiv.org/pdf/2612.48189v1)

**作者:** Qiutong Chen `[一作]` (Nankai University), Qingkai Zeng `[通讯]` (Nankai University)

**关键词:** `Computation and Language` `Recognition` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

本文研究大语言模型（LLM）智能体中新兴信息需求的识别问题——即搜索行为本身会不断产生尚未被察觉的新需求。作者观察到，搜索步骤之间的依赖关系可以在智能体主动追求这些需求之前就将其揭示出来，但现有方法依赖LLM从交互历史中推断此类依赖关系，往往难以整合分散在长上下文中的证据。作者类比于增量式程序分析（编译器在局部编辑后追踪依赖关系，以识别并重新检查其他受影响的代码），提出了TraCo方法，该方法通过结构分析（将新发现与可能需要重新审视的早期发现相链接）和语义分析（将它们共同重新评估以确定需要验证什么以及为何验证）围绕跨步骤依赖关系来组织搜索轨迹。在三个基准测试和两种LLM上的评估表明，TraCo在主要任务指标上始终优于最强基线，最高提升达10.45个百分点，进一步分析还表明TraCo能够识别出重新审视同一问题的新理由。

---

## 405. GraphWorld: Motion-Attributed Relational Graphs for 4D Occupancy Forecasting

**arXiv ID:** 2612.48192 | [PDF](https://arxiv.org/pdf/2612.48192v1)

**作者:** Guangfa Wang `[一作]` (Nanjing University of Science and Technology), Jun Li `[通讯]` (Nanjing University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Object Detection` `Object Tracking` `Segmentation` `Graph Neural Network` `World Model` `Graph` `Sequential`

本文研究了自动驾驶中未来语义占据预测的问题，指出现有方法常存在结构性不一致，如实例内部碎片化、实例间虚假连接以及位置漂移等。作者提出GraphWorld，一种四维占据预测框架，通过学习运动属性关系图（MARG）来联合建模局部运动与实例关联。该图通过迭代运动-关系更新（IMAU）机制推断，该机制利用历史观测，依据运动差异交替更新实例关联，并利用推断出的关系修正运动。为在体素级重叠指标之外更好地评估实例级质量，作者引入实例结构与恢复（ISR）指标组，包含连通恢复（CR）与分离恢复（SR），共同评估实例恢复、实例内连通性以及实例间分离程度。在Occ3D-nuScenes上使用真实占据输入和真实自车轨迹的实验中，GraphWorld相比GAST在mIoU上取得11.62%的相对提升、在IoU上取得14.74%的相对提升，同时在CR上取得7.87%、在SR上取得31.33%的相对增益。

---

## 406. DriveWeave: Feed-Forward Dynamic Scene Geometry for Autonomous Driving

**arXiv ID:** 2612.48186 | [PDF](https://arxiv.org/pdf/2612.48186v1)

**作者:** Jiyang Xu `[一作]` (Wuhan University), Hang Dai `[通讯]` (Wuhan University)

**关键词:** `Computational Geometry` `Autonomous Driving` `Depth Estimation` `Pose Estimation` `Computational Efficiency` `Transformer` `Gaussian Splatting` `Optical Flow` `Video` `Point Cloud`

动态驾驶场景重建需要联合建模三维几何结构及其时间演化，然而现有范式通常独立地估计几何与运动，缺乏显式耦合二者演化的机制，从而导致时空尺度漂移与结构错位问题。本文提出了DriveWeave，一种面向自动驾驶的统一前馈式基础范式，能够在单次推理中从环视视频预测度量深度、光流、六自由度自车运动以及三维高斯基元。针对稠密四维注意力机制的二次复杂度问题，该方法引入了四维同步寄存器注意力（4D-SyncAttn），利用视角-帧寄存器同步实现高效的全局上下文聚合；并进一步构建了光流驱动的时空演化机制，在跨帧之间施加互补的可微分光度与几何约束，以促使几何、运动与三维高斯溅射渲染流形形成统一且时间一致的表征。在多个多样化驾驶基准上的大量评估表明，DriveWeave在度量深度估计、三维点云重建、自车运动估计以及高斯场景渲染等任务上均取得了最优性能，同时保持了优异的前馈推理效率。

---

## 407. Wavelet-Domain Multi-Scale Enhancement and Spectral Regularization for Semi-Supervised Ultrasound Image Segmentation

**arXiv ID:** 2612.48107 | [PDF](https://arxiv.org/pdf/2612.48107v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Knowledge Distillation` `Transformer` `Image` `Biomedical Data` `Ultrasound`

由于解剖尺度多变、边界模糊、散斑噪声以及像素级标注有限，精确的超声图像分割仍然是一项挑战。针对这些难题，本工作提出了WMSR——一种频率解耦的半监督框架，该框架基于教师-学生弱到强一致性方案构建，采用冻结的预训练Vision Transformer编码器与密集预测Transformer解码器。该框架整合了两个关键组件：小波低频多尺度（WLMS）模块，该模块在二维离散小波变换的低频子带中聚合多感受野特征以增强跨尺度特征学习；以及二维谱小波丢弃（SWD），该模块在瓶颈层随机屏蔽高频子带以抑制散斑伪影。在三个公开超声数据集（BUS-BRA、TN3K、CCAUI）上的评估表明，WMSR在1%和5%标注设置下均优于八种半监督基线方法，并取得了良好的零样本跨器官泛化能力。消融实验证实了WLMS与SWD的互补贡献，表明基于小波的低频增强与高频谱正则化的联合策略能够提升半监督超声分割的结构完整性与边界精度。

---

## 408. Unified video compression for human and machine vision

**arXiv ID:** 2612.48144 | [PDF](https://arxiv.org/pdf/2612.48144v1)

**作者:** Ruoke Yan `[一作]` (Institute of Artificial Intelligence, China Telecom), Xuelong Li `[通讯]` (Institute of Artificial Intelligence, China Telecom)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Representation Learning` `Computational Efficiency` `Transformer` `Vision Language Model` `Diffusion model` `Video` `Text` `Multimodality` `Benchmark`

许多现实场景中都存在同一段视频既由人类观看又由机器分析的情形，然而现有系统通常先从压缩视频中重建图像，再提取视觉特征以供机器理解，从而引入了额外的计算开销与延迟。作者证明，为视频重建而学习到的压缩表示即使在极低码率下仍保留了丰富的语义信息，并据此提出了一种统一的视频压缩框架，其中视频理解与视频重建共享相同的空间锚点。一个经过适配的视觉-语言模型可直接基于这些锚点的压缩特征回答问题，无需先行重建图像；同时，一个单步扩散模型通过将相同的锚点与锚点间变化的紧凑表示相结合来重建视频。在四个视频问答基准上，该方法的准确率与在原始未压缩帧上运行的模型相差不到一个百分点；在三个视频重建数据集上，以LPIPS-Alex衡量的感知质量相当的情况下，该方法相较高效视频编码（HEVC）将码率降低了97.2%–98.6%。这些结果表明，单一编码即可在低码率下同时支持准确的视频理解与高质量的视频重建。

---

## 409. Physical-Prior-Guided Camera-Sonar Fusion for Underwater Metric Depth Estimation

**arXiv ID:** 2612.48226 | [PDF](https://arxiv.org/pdf/2612.48226v1)

**作者:** Hang Xu `[一作]` (Wuhan University), Zhen Dong `[通讯]` (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Multimodality` `Benchmark`

相机与前视声呐可为水下三维感知提供互补信息，但前视声呐固有的俯仰（高程）模糊性使得声学距离测量难以与视觉结构相融合，从而难以准确恢复场景几何。针对该问题，本文提出斜率先验调整（Slope Prior Adjustment，SPA）框架，该框架通过构建物理先验而非依赖数据驱动方法实现跨模态融合。其核心思想在于：声回波强度携带了局部表面结构信息；基于此，本文从声呐成像模型推导出斜率先验以恢复粗略场景几何，随后由视觉引导的细化网络利用图像中的结构信息自适应地优化三维场景几何。在基准数据集上的实验结果表明，与现有基线方法相比，SPA将深度均方根误差降低了40.9%，并恢复了具有更高几何保真度的三维表面；在未见场景和不同传感器配置下的进一步评估验证了其泛化能力，在真实场景的零样本测试中，中值绝对距离误差降低了85.4%。

---

## 410. ViMo: Visual-Motion Context for Causal 3D Hand Pose Reconstruction

**arXiv ID:** 2612.48197 | [PDF](https://arxiv.org/pdf/2612.48197v1)

**作者:** Chenglong Zhang `[一作]` (D-Star Robotics), Xianda Guo `[通讯]` (D-Star Robotics)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Object Tracking` `Video` `Sequential`

本文针对因果式三维手部姿态重建中的两个关键挑战展开研究：一是遮挡会遮蔽重要的视觉线索，导致手指构型模糊和关节定位误差；二是当手与物体发生运动时，历史观测的相关性会随时间变化，从而给时序聚合带来困难。所提出的框架 ViMo 通过一个紧凑的当前帧查询来检索历史空间证据，将先前的观测与可用的视觉上下文关联起来，随后利用空间共享残差补充不完整的当前特征，并在解码前保留成对差异。此外，补偿后的预测会与当前帧估计结果进行融合，以控制时序修正的幅度，从而在遮挡条件下的姿态恢复与重建精度的保持之间取得平衡。实验表明，ViMo 能够有效利用互补的历史证据来提升三维手部姿态重建效果，不过摘要中并未给出具体的定量比较或基准测试结果。代码已公开发布。

---

## 411. Infographics as a Visual Language: Learning through Context and Reconstruction

**arXiv ID:** 2612.48212 | [PDF](https://arxiv.org/pdf/2612.48212v1)

**作者:** Jinrui Yang `[一作]` (University of California, Santa Cruz), Yu Tian `[通讯]` (Tencent Hunyuan)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data-Centric Learning` `Representation Learning` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

尽管多模态模型在图表理解和图像生成方面已取得进展，但它们能在多大程度上捕捉使信息图富有意义的那些关联关系仍不明确，因为信息图是通过一种视觉语言进行传达的，其中数值、文本与图形元素彼此补充、彼此制约。为解决这一问题，作者提出了 CoReL（上下文重建学习），这是一种围绕三个互补任务组织的数据构建与预训练方案——数值推理、数值渲染和上下文合成——用以贯通数值含义、视觉表达与上下文兼容性。作者构建了 InfoContext，一个包含 170 万张图像、4900 万个标注区域的训练语料库（其中 2700 万个为数值—文本边界框，2200 万个为图形边界框），并推出了 InfoContext-Bench，一个涵盖上述三项任务的人工标注基准；这两项资源都将公开发布。通过元素掩码重建的方式将 CoReL 应用于一个已有的理解与生成统一模型后，作者发现现有公开模型在这三项任务上存在明显局限，而他们的模型则始终取得更优表现。除元素重建之外，基于 CoReL 的数值推理预训练还能进一步提升 BAGEL 和 Qwen 在下游图表问答上的表现，并在多个基准上带来一致的增益，从而确立了上下文重建作为一种有效框架的地位，可用于学习信息图的视觉语言，其益处从元素补全延伸至跨图表元素的推理。

---

## 412. Online Fair Division of Mixed Manna with Predictions

**arXiv ID:** 2612.48210 | [PDF](https://arxiv.org/pdf/2612.48210v1)

**作者:** Nicholas Teh `[一作]` `[通讯]` (University of Oxford), Nicholas Teh (University of Oxford)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了混合甘露（mixed manna）的在线公平分配问题，即某些物品对部分智能体而言是商品、对另一部分智能体而言却是杂务，这类情形常见于内容审核与数据标注等应用之中；文章追问哪些预测能够支持公平的在线分配，以及当预测出现错误时可以获得何种保证。作者证明，每个智能体的净值（商品总价值减去杂务总成本）足以实现"至多差一件物品的比例性"（PROP1），并且在只有两个智能体时还可实现"至多差一件物品的无嫉妒性"（EF1）。然而，当物品的到达可以自适应地依赖于先前的分配决策时，任何在预测净值正确时表现公平的算法，在预测出错时都可能使某个智能体几乎得不到其应得份额，即便所有物品的价值都极其微小也是如此。相比之下，若同时给出商品总量与杂务总量两方面的预测，则存在一个算法：当预测正确时，它能分别在商品上和杂务上保证 PROP1（误差可任意小）；而当物品价值属于区间 [−1,1] 时，无论预测是否准确，在 T 件物品的情形下，每个智能体所获至多比其应得份额少 Õ(√T)。最后，本文揭示了一个基本的权衡关系：即使两个总量均已知，若要求同时在商品与杂务上分别公平、又在所有物品整体上公平，对于估值相同的两个智能体而言，其代价恰好为半件物品；对于多个智能体而言，代价接近一整件物品。

---

## 413. Can Large Language Models Learn to Infer Changing Latent States?

**arXiv ID:** 2612.48188 | [PDF](https://arxiv.org/pdf/2612.48188v1)

**作者:** Shizhen Li `[一作]` (Sun Yat-sen University), Yanghui Rao `[通讯]` (Sun Yat-sen University)

**关键词:** `Artificial Intelligence` `Recommendation System` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Text` `Sequential`

本研究以航班推荐作为受控实验环境，考察大语言模型能否通过模仿动态贝叶斯教师的决策来学会推断不断变化的潜在状态。作者发现，在至多包含一次偏好变化的交互数据上训练的模型，能够泛化到包含多次变化的更长交互，以及WebShop上的酒店推荐和商品选购任务。当观测信息相互冲突时，模型会依据证据的强度和时序对其进行加权，这与贝叶斯推理相符。为更好地理解支撑这些决策的内部信念，作者引入了显式的后验监督，从而提升了模型信念报告的准确性。此外，研究发现内部表征编码了有关教师后验的信息，并且在模型之间迁移激活值会系统性地将其决策推向供体模型的决策。综合来看，这些发现表明大语言模型能够获得执行近似动态贝叶斯推理的能力。

---

## 414. Prune in Token Space, Recover in Logit Space: Residual Visual Compression for Efficient Diffusion VLMs

**arXiv ID:** 2612.48193 | [PDF](https://arxiv.org/pdf/2612.48193v1)

**作者:** Xiang Xia `[一作]` (University of Science and Technology of China), Wuyang Zhang `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Computational Efficiency` `Transformer` `Vision Language Model` `Diffusion model` `Image` `Text` `Multimodality` `Benchmark`

扩散式视觉-语言模型在去噪过程中需要反复处理大量视觉词元，推理开销巨大；虽然压缩视觉词元可以降低这一开销，但激进的剪枝可能丢失细节，而合并则会使空间区分变得模糊。作者利用并行掩码扩散中"一个全分辨率步骤可同时预测所有答案位置的logits"这一特性，提出了残差视觉压缩（ReVC）——一个无需训练的框架，其核心是在词元空间压缩与logit空间恢复之间进行双空间解耦。ReVC保持第一步不压缩，将压缩解码建模为残差logit估计，通过一次压缩参考前向传播来度量第一步的logit残差，并在后续步骤中复用该残差，同时让压缩词元跟踪上下文更新；从理论上讲，在共享状态下，残差复用可抵消参考偏差，从而分离出视觉-上下文交互漂移，而该漂移支配着KL散度与竞争间隔。在四种dVLM和九个基准测试上，ReVC在90%名义压缩率下相比RedVTP将准确率相对提升17.7%，在2.71倍加速下保留了97.5%的全分辨率准确率。在长序列生成任务中，ReVC在对比的压缩方法中取得了最低的幻觉率和最高的召回率，在1.96倍至2.02倍加速下实现了94.5%的最终答案保留率。

---

## 415. Impact of coarse-graining operators on generative perfect-prognosis statistical downscaling

**arXiv ID:** 2612.48169 | [PDF](https://arxiv.org/pdf/2612.48169v1)

**作者:** Rachid El Montassir `[一作]` (Cerfacs), Hiba Omrani `[通讯]` (TotalEnergies OneTech)

**关键词:** `Machine Learning` `Generation` `Super Resolution` `Data-Centric Learning` `Flow-based Model` `Image` `Time Series` `Physics Related`

在完美预报范式下训练的统计降尺度模型通常从再分析数据获取粗分辨率预测因子，或通过对高分辨率场进行人为退化处理来获取，但退化过程本身很少被当作一个明确的实验变量加以考察。本工作比较了来自三类方法的退化算子——谱域低通滤波、面积平均和双线性插值——将各场退化到约250公里（全球网格上为2.25°）的共同名义分辨率，并在其他配置完全相同的条件下训练条件流匹配模型。主实验使用哥白尼欧洲区域再分析资料（CERRA，5.5公里分辨率），在投影笛卡尔网格上进行，涵盖地表太阳辐射、2米气温、降水和10米风分量，既包含针对每种算子的匹配配置评估，也包含跨算子评估，以量化模型对训练与推断阶段所用粗化预测因子构造方式不一致的敏感性。一项基于ERA5（0.25°）的补充实验直接在原生经纬度网格上进行比较，其中低通算子在球谐空间中实现。在匹配配置下，低通滤波在各变量上始终表现最佳。然而，跨算子评估表明模型对退化方式的改变十分敏感：低通滤波训练的模型对算子失配最为敏感，而双线性插值虽然整体表现最弱，却最为稳健。作者据此认为，在粗化算子未受其他条件约束时，低通滤波是一个较好的默认选择。

---

## 416. Benchmarking and Improving GraphRAG Methods Under Polysemous Scenarios

**arXiv ID:** 2612.48147 | [PDF](https://arxiv.org/pdf/2612.48147v1)

**作者:** Chenfeng Xu `[一作]` (University of Science and Technology of China), Nenghai Yu `[通讯]` (University of Science and Technology of China)

**关键词:** `Computation and Language` `Retrieval` `Data-Centric Learning` `Graph Neural Network` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Graph` `Benchmark`

图检索增强生成（GraphRAG）方法通常借助大语言模型将外部知识组织为知识图谱，但为了保持图的连通性，这些方法往往会合并具有相同或相似表面名称的实体节点，这容易将不同概念的知识混为一谈并引入无关信息。为研究这一尚未被充分探讨的问题，作者构建了PolysemyQA——一个面向一词多义场景的问答基准，并在其上评测了多种现有的GraphRAG方法。结果表明，一词多义现象会导致这些方法的答案准确率明显下降。为解决该问题，作者提出了DeNoM，这是一种插件式方法，可将混合的实体知识解耦为可独立选择的节点，并基于上下文过滤无关知识，从而实现更细粒度的噪声削减。实验证明，DeNoM能够持续提升多种现有GraphRAG方法在一词多义场景下的性能，同时在HotpotQA、2WikiMultihopQA和MuSiQue等通用问答基准上也提升了其效果。

---

## 417. Multi-Turn FlowBalance: Outcome-Grounded Self-Improvement for Interactive Agents

**arXiv ID:** 2612.48151 | [PDF](https://arxiv.org/pdf/2612.48151v1)

**作者:** Kishan Panaganti `[一作]` (Tencent Hunyuan), Leowei Liang `[通讯]` (Tencent Hunyuan)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Reinforcement Learning` `Agentic AI` `Large Language Model` `Text` `Sequential`

多轮推理智能体需要协调信息收集与动作执行以完成任务，而从自身交互中学习则要求在混合了策略动作与环境观测的长历史中保留回合级（episode-level）反馈。作者提出了 Multi-Turn FlowBalance 与 Multi-Turn FlowRL 两种面向结果锚定的自我改进方法：二者均仅针对策略动作、相对于一个冻结的参考模型进行打分，从同一任务的完整回合中构造训练目标，并通过固定的组偏移量与动作词元权重将这些目标传递至训练片段；其中 FlowRL 仅使用终端结果，而 FlowBalance 在每次更新期间加入保持不变的引导信号。在具有固定动态与终端得分的有限交互树上，作者为理想的结果专用目标证明了精确的改进恒等式，以残差引导失配的二次量界定了结果退化，并量化了回合分段的影响。在八个 ALFWorld 与 AppWorld 的模型—环境设置中，流式方法在匹配训练预算的条件下全面领先于对比方法：FlowRL 在 ALFWorld 上相较组相对策略优化（GRPO）将任务成功率提升最多 4.69 个百分点，在 AppWorld 上提升 5.91 个百分点；而在竞争基线出现性能崩溃的 AppWorld 设置中，FlowBalance 同样优于 GRPO。针对性的行为研究进一步表明，采用动作得分归一化可减少状态重复访问，能够成功完成基线方法未能完成的工作流，并降低交互成本，从而支持了从智能体自身结果中学习完整推理与执行策略的可行性。

---

## 418. ESDF-Conditioned Local Control Flows for 3D UAV Path Planning

**arXiv ID:** 2612.48130 | [PDF](https://arxiv.org/pdf/2612.48130v1)

**作者:** Zhao Tao `[一作]` (Tianjin University), Bailing Tian `[通讯]` (Tianjin University)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Robotic Intelligence` `Flow-based Model` `Ordinary Differential Equation` `Sequential`

本文研究了无人机在障碍物周围进行局部路径规划的难题：已学习的控制分布虽然能够提出多种机动方案，但对候选方案进行间隙评分无法恢复候选集中不存在的绕行路径。作者探究了局部距离测量能否在生成过程中直接改进候选方案本身，并提出了一种规划器，它学习加速度序列上的条件流，并在流积分过程中对每个候选方案的预测路径进行评估。该方法将欧几里得符号距离场的梯度与多尺度探测相结合，后者用于估计沿障碍物表面运动的偏好，并通过一个正则化最小二乘求解将这些位移转化为加速度更新，从而考虑其对未来位置的累积影响。在900个仿真任务中，相较于仅将距离用于评分的流规划器，联合的几何条件化与校正将成功完成的任务数从857例提升至892例，改进主要源于在时限内到达目标的失败次数减少。

---

## 419. PHOIR: Point-Based Hand-Object Interaction Reconstruction in World Space from Egocentric Videos

**arXiv ID:** 2612.48124 | [PDF](https://arxiv.org/pdf/2612.48124v1)

**作者:** Jiahe Zhu `[一作]` (Nanjing University), Hao Zhu `[通讯]` (Nanjing University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Object Tracking` `Computational Efficiency` `Data-Centric Learning` `Optimization` `Transformer` `Video` `Point Cloud` `Benchmark`

本文提出了PHOIR（基于点的手物交互重建），一种从单目第一人称视频中恢复世界坐标系下三维手物交互的方法。与以往依赖繁重测试时优化、并将三维几何视为次要线索的最先进方法不同，PHOIR建立在三维重建基础模型之上，直接将重建过程锚定于手和物体的几何结构。该方法利用Transformer模型预测手部关键点，并将残缺的物体点云补全为拓扑一致的点云；由于每个关键点和补全点在各帧之间追踪的是同一物理点，由此得到的对应关系可实现闭式解的六自由度物体位姿估计以及高效的MANO手模型拟合。这一精确的初始化使得轻量级优化成为可能，令PHOIR的速度比依赖优化的基线方法快了一个数量级以上。为支持在多样化物体上的训练，作者开发了自动化合成数据流水线并构建了SynEgoHOI数据集。实验表明，PHOIR在ARCTIC和HO-Cap基准上取得了优越的零样本精度。

---

## 420. Harnessing mmWave Language Models to Reason over Long-Horizon Human Behavior

**arXiv ID:** 2612.48125 | [PDF](https://arxiv.org/pdf/2612.48125v1)

**作者:** Duo Zhang `[一作]` (ETH Zurich), Michele Magno `[通讯]` (ETH Zurich)

**关键词:** `Computer Vision and Pattern Recognition` `Knowledge Distillation` `Safty and Privacy` `Anomaly Detection` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Time Series` `Sequential` `Benchmark`

本工作面向医疗健康与智能家居应用中长期人体行为理解这一挑战，指出毫米波（mmWave）语言模型虽具备保护隐私的人体感知能力，但其理解能力局限于数秒的短时窗。作者提出 mmHarness 系统，使小型大语言模型智能体能够对长达数小时的毫米波雷达数据进行行为推理，其核心洞见在于：小时级问题可分解为秒级感知与在时间上的精确计算。在 mmHarness 中，分层记忆负责整理毫米波语言模型在短时窗内所感知到的内容，而基于规则的工具据此计算答案并在必要时重新查看原始数据，智能体大模型只需负责规划。为满足智能体大模型须在家庭本地运行的隐私要求，作者将大型语言模型的规划策略蒸馏为 20 亿、40 亿和 90 亿参数的智能体模型，因为小模型开箱即用时规划能力较差。作者还构建了首个小时级毫米波推理基准 mmHourQA，包含来自 19 名受试者的 110 段序列。在不同模型规模下，mmHarness 在单轮准确率上比长上下文提示、检索增强生成以及通用智能体分别高出 21 至 37 个百分点，即便是 20 亿参数的智能体也能与读取完整记录的云端大模型相媲美。一段真实的 24 小时录制数据展示了该系统在持续监测方面的潜力。

---

## 421. RigSDF: Real-Time Signed Distance Fields for Skinned Articulated Rigs

**arXiv ID:** 2612.48117 | [PDF](https://arxiv.org/pdf/2612.48117v1)

**作者:** Hunor Laczkó `[一作]` (Universitat Autònoma de Barcelona), Thabo Beeler `[通讯]` (Google)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Representation Learning` `Mesh`

关节化角色需要快速的碰撞与接触查询，以实现与环境之间可信的交互，但蒙皮绑定所定义的是变形曲面，无法直接提供带符号的距离信息。传统的网格查询方法要求每一帧都重新蒙皮并更新BVH，而基于学习的人体场方法则需要动作捕捉训练数据或已摆好姿势的运行时网格。RigSDF仅以绑定骨架自身作为监督信号，学习蒙皮关节化绑定的实时符号距离场：训练姿势在各关节的角度区间内采样，由摆好姿势的绑定网格提供距离标签，无需三维扫描、配准或动作捕捉。在推理阶段，系统可直接依据形状与姿势查询该场，无需重建网格或树结构，将依赖于姿势的权重折叠进紧凑的部件网络中（每个姿势仅计算一次），并且预测出的部件包围盒可跳过大部分部件的评估。在一个64关节的人体、一个双足角色和一个四足角色上，与使用相同部件和训练姿势训练的VolumetricSMPL相比，RigSDF在近表面距离和梯度精度上均有提升，并且在批量均匀距离查询中，其运行速度也快于VolumetricSMPL和GPU BVH。作者展示了其在抓取、自穿透消解以及布料悬垂模拟中的应用。

---

## 422. Not Every Loop Needs Every Bit: Adaptive Low-Bit Reuse for Looped Language Models

**arXiv ID:** 2612.48228 | [PDF](https://arxiv.org/pdf/2612.48228v1)

**作者:** Xiangyang Yin `[一作]` (New York University), Yulu An `[通讯]` (New York University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Compression` `Transformer` `Large Language Model` `Text`

循环式语言模型仅存储一份共享权重块并反复读取它以生成每个词元，本工作在保持存储权重量和循环次数不变的前提下，研究了精度与每词元读取权重比特数之间的权衡。作者观察到，共享权重的最低有效位在相邻循环中往往对层输出产生相似的修正，这一现象启发了他们的方法 EchoQuant：后续循环可以复用较早循环的修正结果，而无需重新读取这些比特。通过控制最低有效位的读取时机以及哪些层复用其修正结果，EchoQuant 使单个 4 比特模型能够在每循环每共享权重 3 至 4 比特的读取预算范围内运行。在四个模型和三种量化方法上的实验表明，每词元采用两个循环读取全部 4 比特（而非每个循环都读取）平均可减少 13.7% 的共享权重读取量，而平均精度仅下降 0.33 个百分点。他们的 GPU 实现相比 3 比特 Humming 最高可获得 2.80 倍的解码加速。

---

## 423. What Heuristic Learning Leaves Behind

**arXiv ID:** 2612.48218 | [PDF](https://arxiv.org/pdf/2612.48218v1)

**作者:** Shuaizhi Cheng `[一作]` (Harbin Institute of Technology), Siyuan Li `[通讯]` (Harbin Institute of Technology, Shenzhen)

**关键词:** `Machine Learning` `Robotic Intelligence` `Meta Learning` `Agentic AI` `Reinforcement Learning` `Sequential`

本文研究了编码智能体在运行程序、调查失败并据此修订规则的过程中，启发式学习所留下的产物。作者考察了一次漫长的探究如何最终凝结为一条简单的反射性规则，或者如何反过来赋予程序新的机制，用以区分不同情境、检测错误，或从后续尝试中学习。通过在机器人控制、规划、博弈和在线决策等领域的实验，作者通过改变程序从过往经验中保留的内容以及程序在行动过程中所观察到的内容，将这些能力分离出来加以考察。一个关键发现是，程序可以利用一条已经过时的规则来学习一条新规则：旧规则标示出哪些情境曾经需要相同的反应，而当这些情境仍然共同变化时，只需少量尝试即可指导大量决策。此外，程序用于学习的规则会塑造它接下来所遇到的证据，从而形成一个反馈回路。这些发现将两种关于泛化的解释联系起来，表明过往经验既能为新问题提供一个答案，又能加速发现过程，使学习在行动的过程中得以发生。

---

## 424. vCRIS: Cross-Layer Residual Signals for Runtime Safety Control in Large Language Models

**arXiv ID:** 2612.48215 | [PDF](https://arxiv.org/pdf/2612.48215v1)

**作者:** Junfeng Zhao `[一作]` (AscendGrace Technology Co., Ltd.), Wenyu Zhu `[通讯]` (AscendGrace Technology Co., Ltd.)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Anomaly Detection` `Transformer` `Large Language Model` `Text`

针对大语言模型的运行时防御方法通常在执行前检查输入或在解码后检查输出，而预填充—解码边界尚未被充分利用。vCRIS 是一种运行时安全控制框架，它在该边界处从目标模型的跨层表示变化中提取轻量级风险信号，并将其映射为三种动作之一：对低风险请求直接解码的 ALLOW、对不确定请求进行外部裁决的 ESCALATE，以及对高风险请求在生成前拦截的 BLOCK。在来自四个模型族的六个目标模型上，跨层表示在开发阶段表现出很强的判别力，但冻结评估显示其迁移效果依赖于模型架构，且相比单层基线并无一致优势。一个冻结的 Qwen2.5-7B 配置在全新 1,000 例确认集上取得 0.9251 的 AUROC，在 XSTest 上取得 0.9139 的 AUROC；在一个独立的 400 请求端到端测试集上，三路路由将不安全遵从率降至 2.0%，但代价是良性请求拒绝率上升，而选择性二路路由将防护模块调用率从 100% 降至 72.75%，同时不安全遵从表现相当且良性拒绝率未增加。在一项吞吐量测试中（128 个请求，50% 为有害请求，并发数 16），插桩使吞吐量下降 3.6%，但三路路由直接拦截了 48.44% 的请求，相比始终开启防护的方案使吞吐量提升 57.7%。在良性请求分布发生硬性偏移时，有用的风险排序仍然存在，但基于源分布校准的阈值出现退化；一项利用特权信息的分数引导压力测试将不安全遵从率从 1% 提升至 9%，表明 vCRIS 实质上是一种解码前的风险分配机制，其决策权限取决于部署场景下的特定校准以及下游防护的质量，而非作为一个独立的安全判据。

---

## 425. Does the Validation Protocol Change the Verdict? Spatial and Temporal Transferability of Machine-Learning Air-Quality Models Across Beijing's Monitoring Network

**arXiv ID:** 2612.48175 | [PDF](https://arxiv.org/pdf/2612.48175v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Data-Centric Learning` `Tabular` `Time Series` `Benchmark`

本研究考察了验证方案的选择对城市空气质量建模中模型性能估计的影响，基于北京12个监测站点四年的逐小时数据，对LightGBM与岭回归进行了比较。仅使用气象和日历类预测变量时，LightGBM在随机五折交叉验证下PM2.5的RMSE为33.2 μg/m³，在留一站点验证下为34.2 μg/m³，但采用时间块留出验证时RMSE大幅升至61.3 μg/m³，接近岭回归的62.6 μg/m³；作者将这一现象归因于空间随机划分下共享的污染事件抬高了评分，但时间漂移和训练集差异可能也有影响。当把其他站点的同步观测作为预测变量时，LightGBM在留出站点的表现较反距离加权插值在PM2.5上提升3.8%、在NO2上提升3.2%，但对于O3，一旦在评估中剔除16个极端读数小时，模型排序便发生反转，这表明模型排名对验证设计和异常值处理均较为敏感。在12个站点间，站点层面的R²随最近邻距离增大而下降（Spearman ρ介于−0.83至−0.56之间）。作者据此得出结论：验证方案应与预期的预测任务相匹配，并且在有同步监测数据可用时应报告简单的插值基线。

---

## 426. Uncertainty-Aware Risk Control for AI Agents

**arXiv ID:** 2612.48205 | [PDF](https://arxiv.org/pdf/2612.48205v1)

**作者:** Michail Spitieris `[一作]` (SINTEF Digital), Per Gunnar Auran `[通讯]` (SINTEF Digital)

**关键词:** `Artificial Intelligence` `Optimization` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

本文研究了多步语言模型AI智能体中的误差传播问题——即使后续步骤在局部上是正确的，早期的错误仍可能在后续决策中层层累积，最终导致错误答案。作者提出了ucagent框架，该框架通过在每一步设置一个控制器，权衡最终答案误差的预期降低量与重采样、回溯或请求审查的成本，从而控制最终答案的误差。策略的评估方式是统计其生成的轨迹中在干预后仍然存在的错误数量；对于固定的流水线，当校准任务独立地抽取自部署分布时，"先学习后检验"（Learn-then-Test）流程可为所选策略的总体误差超过指定目标的概率给出上界。在三个短文本推理基准上结合模拟专家审查的实验中，当存在一位可靠的审查者时，经校准的阈值策略与完整控制器表现相当；在MuSiQue上，阈值策略在名义目标为10%时，成本比随机审查低57%，观测到的错误率分别为8.5%和7.0%。值得注意的是，不确定性评分在排序步骤错误方面的质量本身并不能预测所产生策略的成本，这表明仅靠不确定性排序不足以确定干预的成本效益。

---

## 427. VisuoSelf: Embodied Self-Recognition via Visuomotor Contingencies

**arXiv ID:** 2612.48206 | [PDF](https://arxiv.org/pdf/2612.48206v1)

**作者:** Yunfei Feng `[一作]` (Shanghai Jiao Tong University), Xiaohong Liu `[通讯]` (Shanghai Innovative Institute)

**关键词:** `Robotics` `Robotic Intelligence` `Classification` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Multimodality` `Image` `Video` `Benchmark`

多模态大语言模型通常在感知、推理和任务成功率等外部能力上接受评测，但其内在能力（如能动感/自我感）在很大程度上仍未被考察，而这一空白对于多臂机器人尤为重要——每条机械臂都需要表征自身状态，并将自身控制产生的运动与其他机械臂的运动区分开来。作者提出了 VisuoSelf，一个通过视动关联（visuomotor contingencies）考察具身自我识别的受控基准，在该基准中，模型需从两个候选中选出受其控制的那条机械臂，或判断单条机械臂是否属于自身。该冻结数据集包含 2,592 个平衡的仿真片段（共 27,648 个指令—观测步骤），涵盖多种机器人形态、视角和环境，并由三个场景构成一个线索阶梯，逐步移除可揭示非自身机械臂的线索。在对十四款多模态大语言模型的评测中，只有在线索与参照机械臂同时存在时，选出自身机械臂的任务才能成功；即便是在选择任务上表现良好的模型，在单独判断时仍会接受大多数非自身机械臂，这一模式在真实机器人录制数据中同样存在。作者据此认为，在其样本中，强大的外部能力并不意味着具备相匹配的内部自我模型，并将 VisuoSelf 定位为一种诊断工具，同时也是发展必须了解自身身体的智能体的一个方向。

---

## 428. Probabilistic daily forecasting of field-scale corn EVI2 trajectories with conditional flow matching

**arXiv ID:** 2612.48177 | [PDF](https://arxiv.org/pdf/2612.48177v1)

**作者:** Genpei Zhang `[一作]` (University of Wisconsin--Madison), Zhou Zhang `[通讯]` (University of Wisconsin--Madison)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Transformer` `Flow-based Model` `Diffusion model` `Time Series` `Sequential` `Multimodality` `Agriculture Related`

基于卫星的作物物候反演大多是回顾性的，而近实时监测则需要预测当季植被指数轨迹中尚未被观测的部分。现有的时空形状匹配模型（SSMM）利用相邻像元前一年的曲线来预测每个30米像元剩余的EVI2轨迹，但这些曲线无法响应未来的天气状况。本文提出了一种概率预测方法，该方法结合30米分辨率的Landsat与Sentinel-2融合观测（HLS）与逐日气象数据，生成未来33天完整的逐日EVI2轨迹的32个成员集合。该方法采用条件流匹配（conditional flow matching），使用Transformer编码器与扩散Transformer（DiT）解码器，仅在真实观测数据上训练，并针对集合的连续分级概率评分（CRPS）进行微调。为分离未来天气的影响，预测窗口期使用实测天气作为完美预报。模型在2018—2023年数据上训练，并在美国玉米带四个州的2024年玉米上进行测试，在所有州和所有预报时效范围内，其CRPS均比SSMM低55%—67%。具体而言，在艾奥瓦州，其CRPS还分别比分位数LightGBM和扩散模型低10%—11%和10%—14%，且在两个时效范围内均具有统计显著性。消融实验表明，去除未来天气信息后，16—33天时效的CRPS升高了6%，而1—15天时效则无明显变化，说明天气信息对较长时效预报的贡献更大。

---

## 429. A Systematic Study into Weight-Space Programming

**arXiv ID:** 2612.48142 | [PDF](https://arxiv.org/pdf/2612.48142v1)

**作者:** Jiawen Dai `[一作]` (Tsinghua University), Yue Song `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Classification` `Knowledge Distillation` `Explainability and Interpretability` `Representation Learning` `Convolutional Neural Network` `Transformer` `Large Language Model` `Image` `Text`

本文系统性地考察了大语言模型在读写神经网络权重方面所能达到的程度——这一能力被称为"权重空间编程"——研究使用GPT-6.2 Astra模型，跨多种网络架构与任务，并变换其对计算工具、训练样本和评估反馈的可获取程度。研究表明，Astra无需执行任何一次前向传播即可从一个卷积神经网络中还原出全部十个CIFAR-10类别标签，并且能在从未见过图像的情况下构建出有用的视觉特征。然而，在视觉和语言任务中，表现最佳的权重空间程序都高度依赖数据驱动的权重拟合，其性能仍始终不及反向传播。知识蒸馏——即仅利用权重将预训练教师模型的预测行为迁移至更小的学生模型——同样被证明颇具挑战。总体而言，研究结果揭示了权重空间编程作为基于梯度训练的替代方案存在明显局限，同时也凸显了其在权重解释、特征构建和上下文检索方面的潜力。

---

## 430. Roadside-Aided Drift Correction for Streaming Visual Reconstruction

**arXiv ID:** 2612.48154 | [PDF](https://arxiv.org/pdf/2612.48154v1)

**作者:** Feng Huang `[一作]` (The Hong Kong Polytechnic University), Weisong Wen `[通讯]` (The Hong Kong Polytechnic University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Pose Estimation` `Optimization` `Simultaneous Localization and Mapping` `Video` `Point Cloud` `Multimodality`

基于车载视频的实时流式三维重建可获得局部一致的几何结构，但在长距离城市行驶过程中，其尺度和航向误差会不断累积，导致地图严重偏离真实地理位置，而密集车流、遮挡和重复立面会进一步加剧该问题。本文研究了路侧激光雷达观测能否通过在一个简化的位置—偏航角—尺度因子图中，融合由标定过的路侧激光雷达轨迹推导出的车辆位置锚点、消费级GNSS定位以及流式重建的相对运动，来校正此类漂移，从而使优化后的位姿与尺度将局部点图统一到同一地理坐标系中。在两段城市密集区域的长序列数据上，该路侧辅助方法将原始流式重建的三维RMSE从119.15米和379.48米分别降至8.18米和11.81米，在较长的一段记录中取得了所有对比方法中的最低误差，在较短的一段记录中则在具备全程输出能力的方法中误差最低。在距路侧站点50米范围内，路侧锚点可将残余误差进一步降低74%和60%。该实现将被公开发布。

---

## 431. AgentSession: A Session Protocol for Low-Overhead LLM Agent Serving

**arXiv ID:** 2612.48137 | [PDF](https://arxiv.org/pdf/2612.48137v1)

**作者:** Di Hu `[一作]`, Xinwei Zheng `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

LLM 智能体（agent）会生成仅可追加的长轨迹，每一轮都在不变的前缀之后新增数百个 token，然而当前的推理服务基础设施却将每一轮都视为独立请求，导致客户端框架（harness）需要重发不断增长的对话记录、网关需要重新渲染并重新分词、推理引擎虽能复用 KV 前缀但缺乏关于增量、生命周期、准入控制和安全重同步的会话级契约。作者提出了 AgentSession——一种会话协议，它通过在现有前缀缓存原语之上定义规范化消息增量（包括工具调用的 JSON）、ContextLease 生命周期、引擎原生的后缀拼接、严格的 token 回显校验与确定性重同步，以及基于规范化系统定义的框架适配器，将智能体对话提升为服务层面的一等对象。在单张 A100 80GB 上以 BF16 运行 Qwen4-35B-A3B 时，AgentSession 将 38k token 的客户端传输体积降低了 72.2 倍（从 121.7 KB 降至 1.69 KB），引擎请求体降低了 34.1 倍，首 token 时间中位数降低了 35.1%（从 390.0 ms 降至 253.2 ms）。在 BFCL v4 的前 20 个多轮任务上，它将协议传输量削减了 35.5 倍，全部 252/252 个增量请求状态均为 ok，且零错误、零重同步事件；pi 1.12.0 实现了 3.1–101.6 倍的增量轮次传输量削减；在并发度为 1–4、前缀长度 12k token 的共享前缀集群场景下，批处理墙钟时间降低了 1.70–2.52 倍，完整轮次的首 token 时间降低了 3.51–5.55 倍。作者将这些收益归因于协议层本身，并指出解码与工具执行仍是互补的开销来源。

---

## 432. Manufactured Confidence: A Factorial Analysis of Epistemic Humility

**arXiv ID:** 2612.48129 | [PDF](https://arxiv.org/pdf/2612.48129v1)

**作者:** Matej Martinc `[一作]` `[通讯]` (Jožef Stefan Institute), Matej Martinc (Jožef Stefan Institute)

**关键词:** `Computation and Language` `Safty and Privacy` `Explainability and Interpretability` `Adversarial Attack` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

大语言模型往往缺乏认知谦逊，在面对无法回答的问题时编造确定性答案。为系统量化这一脆弱性，作者提出了一种动态的自动化因子化流水线，将三种关键能力解耦：生成对抗性问题（生成器）、拒绝无依据猜测（学生模型）以及检测幻觉（评判器）。借助该流水线，作者对开放权重的Gemma 3和Qwen 3模型系列进行了评估，参数规模从40亿到320亿不等，涵盖五类本质上无法回答的提示以及一类冷门事实性知识，并同时使用英语和斯洛文尼亚语进行测试。研究结果表明，认知韧性随模型规模增大而提升，但在不同问题类别和语言之间存在显著差异。大型非思考型大语言模型评判器与人类评判器达到中等一致性，而较小规模的模型作为评估者则表现不可靠。作者还揭示了多轮交互中的叠加效应：初始幻觉会污染上下文窗口，引发自回归式的"滚雪球"效应，随着对话深入，持续编造内容的可能性显著增加。

---

## 433. LGMem: Lightweight Graph Memory for Long-Term Conversational Agents

**arXiv ID:** 2612.48131 | [PDF](https://arxiv.org/pdf/2612.48131v1)

**作者:** Zhipeng Zhang `[一作]` (Sun Yat-sen University), Liang Yao `[通讯]` (Sun Yat-sen University)

**关键词:** `Computation and Language` `Retrieval` `Computational Efficiency` `Graph Neural Network` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Graph` `Benchmark`

在持续性交互中，智能体需要不断增长的对话历史中准确还原分散且不断演变的事实，但现有的结构化记忆系统一方面难以在低成本构建记忆的同时保留细粒度证据，另一方面难以可靠地从记忆中获取充足证据。为应对这些挑战，作者提出了轻量级图记忆（LGMem），将高效的记忆构建与反思引导的迭代检索相结合：在构建阶段，轻量级的实体与关键词抽取通过共享锚点将原始句子增量式地连接起来，形成图记忆，在保留原始对话证据的同时无需调用任何大语言模型；在查询阶段，局部图传播实现跨会话的候选证据检索，而有状态的反思机制则识别证据缺口并迭代优化查询以收集缺失证据。在多个基准上的实验表明，LGMem相较强基线取得了一致的问答性能提升。使用GPT-5.6-Luna时，LGMem在LongMemEval-S上将问答准确率相对最强基线提升了2.5%，同时将记忆构建与访问的生成式token消耗降低了97.95%。在BEAM上，LGMem在10万至100万token的对话历史范围内均显著优于最强基线，问答得分相对提升8.4%–13.3%，同时token消耗降低28.2%–84.5%，展现出问答性能与token成本之间的良好权衡。

---

## 434. ChemScientistBench: can AI agents work as computational chemists?

**arXiv ID:** 2612.48285 | [PDF](https://arxiv.org/pdf/2612.48285v1)

**作者:** Fangyuan Li `[一作]`, Yuqiang Li `[通讯]`

**关键词:** `Artificial Intelligence` `Drug Discovery` `Agentic AI` `Large Language Model` `Text` `Benchmark`

本文提出了ChemScientistBench，这是一个包含40个源自文献的开放式计算化学问题的基准测试，旨在评估AI智能体在未给定研究方案的情况下独立开展科学研究的能力。该基准不仅考察计算任务是否成功完成，还评估智能体得出的科学结论是否有恰当的计算证据支撑，并以经重算验证的已发表结果作为参考标准。在涵盖14种化学智能体的主实验中，自主研究的科学得分平均在13.54至64.67分（满分100分）之间，而计算任务成功率与这些科学得分仅呈弱正相关，表明执行计算的能力并不能可靠地转化为严谨的科学推理能力。当为其中六种智能体提供参考研究方案时，其得分平均每项任务提高了9.21分，但即便有此类指导，部分智能体仍会遗漏检验假设所必需的计算，或得出超出其计算证据支撑范围的推论。这些发现共同揭示了执行科学计算与独立开展可靠研究之间存在显著差距，该基准的代码已公开发布。

---

## 435. Learning Robust Long-Context Reasoning from Competitive Evidence

**arXiv ID:** 2612.48128 | [PDF](https://arxiv.org/pdf/2612.48128v1)

**作者:** Peijun Qing `[一作]` (Dartmouth College), Soroush Vosoughi `[通讯]` (Dartmouth College)

**关键词:** `Computation and Language` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本文关注模型可接受的上下文长度与其能够可靠利用的长度之间的差距，指出"证据竞争"——即非黄金段落支持看似合理但无效的推理路径——是一种独立的困难来源，与扩展训练序列长度或问答实例数量相比，这一问题鲜有关注。作者构建了一个配对基准，在固定问题、答案、黄金证据及其位置、上下文长度和填充内容的前提下，将源数据集中的干扰项替换为经过验证的竞争段落，结果在三个模型、8K至64K token的上下文长度下，准确率下降了6.4至17.3个百分点。随后作者表明，竞争证据同样能提供有用的训练信号：在竞争环境中渲染的相同问答实例上进行微调，可在全部12组模型-长度对比中将争议输入的准确率提升3.3至10.4个百分点，同时基本保持其在较容易输入上的性能，且这些增益可迁移至未见过的干扰项，无论其来自检索还是由独立流水线生成。随着实例数量增加，为每个实例配置更多竞争环境仍然有益；在预算相同的情况下，竞争监督优于较容易环境的混合。作者据此得出结论：有效的长上下文利用不仅取决于模型看到多少上下文，还取决于它学会拒绝何种貌似合理的噪声。

---

## 436. InterChartQA: Benchmarking Multimodal Large Language Models for Interaction-Driven Chart Analysis

**arXiv ID:** 2612.48365 | [PDF](https://arxiv.org/pdf/2612.48365v1)

**作者:** Wenjia Hua `[一作]` (Southern University of Science and Technology), Yuxin Ma `[通讯]` (Southern University of Science and Technology)

**关键词:** `Human-Computer Interaction` `Data-Centric Learning` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Multimodality` `Image` `Text` `Benchmark`

本文提出了 InterChartQA，一个旨在评估多模态大语言模型（MLLMs）能否完成交互驱动的图表分析的基准框架——即通过点击、筛选等交互操作从不断变化的图表状态中获取证据。该框架从单一的人工审核规范出发，生成可执行的图表、数据以及有依据支撑的问题，并以涵盖图表类型、交互动作、交互意图和问题类型的四维设计空间为指导，最终发布了一个包含 4,908 个条目并附带计算所得参考答案的数据集。评测协议在成对的全视图与受限视图初始状态下，比较了两种交互范式——结构化工具调用与基于坐标的鼠标模拟。在对六个 MLLM 的测试中，总体准确率仍不足一半，结构化工具调用始终优于鼠标模拟，且受限视图初始状态在所有设置下均会降低准确率，这些结果共同为可视化智能体的设计提供了启示。

---

## 437. Sensor Redundancy Expands the Regulation Region Over a Gaussian Feedback MAC

**arXiv ID:** 2612.48239 | [PDF](https://arxiv.org/pdf/2612.48239v1)

**作者:** Xinming Yu `[一作]` (Zhejiang University), Songfu Cai `[通讯]` (Zhejiang University)

**关键词:** `Information Theory` `Optimization`

本文研究了传感器冗余如何影响N维线性系统的调节问题，其中各传感器通过一个带反馈的共享高斯多址信道与远程控制器通信，并受总发射功率预算P的约束。作者证明，向一个 collectively observable（联合可观测）的传感器集合中增加任意一个传感器，都会严格扩大其调节区域。具体而言，对于任意两个联合可观测的传感器集合，当目标均方根调节指数趋于无穷大时，二者所需发射功率之比趋于其集合基数之比；而在相同的功率预算P下，当P增大时，二者最优均方根调节指数之差趋于一个由基数之比的对数除以2N比特每时隙所确定的值。作者利用互信息推导出了所需发射功率的一个下界，并证明要达到该下界，各传感器的信道输入需要几乎完全相同。为此，他们提出了一种周期性反馈编码与无差拍控制方案，即使各传感器之间不存在任何共同的可观测状态分量，该方案也能渐近地达到该下界。

---

## 438. Survivors: Coalitions, Brokers, and Double Agents in LLM Gameplay

**arXiv ID:** 2612.48259 | [PDF](https://arxiv.org/pdf/2612.48259v1)

**作者:** Niranjan Chebrolu `[一作]` (National University of Singapore), Kokil Jaidka `[通讯]` (National University of Singapore)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Chain-of-Thought` `Text`

语言模型智能体之间的交互日益频繁，但现有的多智能体博弈研究通常预设角色分配或共享目标，因而当协调有利却并非强制时，智能体会自发形成何种社会结构仍属未知。为填补这一空白，作者以《幸存者》（Survivor）节目为范本，使用Qwen3.5-27B（4-bit量化）开展了100场十人淘汰制博弈，并将其组织为50组配对实验：一组禁用扩展推理，另一组启用扩展推理；玩家可在公共频道与私密房间中沟通，维护私人笔记，并持续投票直至剩余三人。结果显示，在63场博弈中，最终存活的三人于每一轮投票中均相互投票，远高于投票重分配零假设下的10场；且针对同房间伙伴的投票仅占有效投票的10%，而随机选择情形下为45%，表明存在强烈的内群体凝聚性。玩家跨房间泄露私人目标计划共607次，并在195个智能体-回合中充当双重间谍、同时鼓吹相互冲突的目标，这种两面行为与更高的被淘汰概率相关，即便在控制当轮被针对的情况后依然如此。启用扩展推理使跨房间中介（brokerage）从占智能体-回合的12%上升至38%；在晋级至第二轮的玩家中，当推理被启用时，第一轮的中介者获胜频率高于非中介者（49%对26%），而在推理被禁用时，两组获胜率相同（均为33%）。这些发现表明，在无需强制协调、任其自发协作的情形下，语言模型智能体会形成人类群体中常见的派系、中介者与背叛行为，而扩展推理会改变何种策略路径得以胜出。

---

## 439. HPC_Code_Farm: Can High-Performance Code Emerge from a Community of Local LLMs?

**arXiv ID:** 2612.48350 | [PDF](https://arxiv.org/pdf/2612.48350v1)

**作者:** Takahiro Katagiri `[一作]` (Nagoya University), Tetsuya Hoshino `[通讯]` (Nagoya University)

**关键词:** `Performance` `Optimization` `AI Code Assistant` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本研究探讨了大型语言模型能否将其想法相互结合，生成比任何单个实现运行更快的代码，所使用的系统名为 HPC_Code_Farm，由四个本地大模型（Qwen4、gpt-oss、Nemotron 3 Nano 和 Gemma 4）构成，以避免按使用量计费的 API 费用。在单个 Flow 2.0 节点上，每个模型使用一块 GPU 并服务于两个智能体，另有一个独立的 CPU 节点负责评估它们生成的代码。在一次试验中，八个智能体借助一块共享消息板对 NAS 共轭梯度基准测试（NAS-CG）的 C 类进行测试优化，试验中途，一位观察者开始通过称为"信件"的单向消息向所有智能体发送相同建议。作者将 13,014 条帖子与 152 份提交的评估记录进行了匹配，发现有 68 份引用了同侪的内容；在第一封信发出之前，33 份此类引用同侪的提交中有 7 份进入了完整运行阶段，而此后 35 份中仅有 1 份做到，不过没有任何一份满足"涌现"的判定标准，该标准要求整合各自不同的贡献并超越每一个原始配置。研究未发现有任何提议从若干领先配置出发恢复搜索；此外，尽管按最短运行时间（四舍五入到 0.01 秒，并列时以接受顺序决定）排出的前两份提交共享了同一配置，但使用未四舍五入的时间后发现二者实际使用了不同的代码。在一个值得注意的案例中，某智能体重新测试了一个同侪曾报告为 1.54 秒的 96 线程配置，将其个人最佳成绩从 192 线程下的 2.19 秒提升至 96 线程下的 1.52 秒，相对于 48.35 秒的单线程基线实现了 31.81 倍加速，原始测试的中位数为 1.54 秒，复现测试中为 1.55 秒。

---

## 440. ACE-SL: Analog Computing Empowered Split Learning For Wireless Edge Intelligence

**arXiv ID:** 2612.48300 | [PDF](https://arxiv.org/pdf/2612.48300v1)

**作者:** Lifeng Wang `[一作]`, Bo Tan `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Federated Learning`

全数字拆分学习由于需要在数字域执行矩阵-向量乘法运算，并在每个训练批次中与边缘服务器反复交换激活值和梯度，给用户设备带来了巨大的计算负担和能耗。为解决这一问题，本文提出了ACE-SL框架，该框架将切割层的矩阵-向量乘法运算卸载到模拟射频域：在前向传播过程中，边缘服务器通过模拟域矩阵-向量乘法由接收到的压缩数据计算预激活值；在后向传播过程中，切割层的误差信号在模拟域中计算并反馈给用户设备，从而降低了用户侧的计算负担。实验结果表明，与传统的全数字拆分学习相比，ACE-SL能够显著降低用户设备的训练时延和能耗。

---

## 441. How Many Comparisons Does Self-Play Need? Sparse Tournaments for Preference Optimization

**arXiv ID:** 2612.48333 | [PDF](https://arxiv.org/pdf/2612.48333v1)

**作者:** Matea Lukić `[一作]` (Mathematical Institute of the Serbian Academy of Sciences and Arts), Sandro Radovanović `[通讯]` (University of Belgrade)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Large Language Model` `Text`

自博弈偏好优化通常需要判定每个提示词下K个回答之间全部binomial(K,2)个二元配对，导致比较成本呈二次增长。本工作提出将回答随机分配到一张稀疏比较图上，仅判定其边所对应的配对，并在线性地重构每个回答的循环赛得分；即使在存在循环偏好的情形下，该重构也满足精确的条件无偏性。作者推导出了极小极大最优的比较图与重构规则，表明要达到相对平方误差ε需要Θ(min{K², K/ε})次比较——对于较大的K，这一量级即便是自适应方法或非线性方法也无法改进。作为K=2^d时的免校准实例，一种超立方体调度方案使用½K log₂K个配对，以固定权重达到了极小极小的主阶速率。在语言模型自博弈实验中，在相同预算下，超立方体方法将平方梯度误差相比均匀随机配对降低了59%–69%；相对于完整的循环赛比较，当K=8时端到端训练时间减少25%–26%，当K=16时减少47%；并且在1,000个全新提示词上，其表现比均匀配对高出1.32–1.86个百分点。

---

## 442. What Should LLM Agents Learn from Their Peers? Selective Experience Transfer with FLEET

**arXiv ID:** 2612.48281 | [PDF](https://arxiv.org/pdf/2612.48281v1)

**作者:** Ruiyi Yang `[一作]` (University of New South Wales), Flora D Salim `[通讯]` (University of New South Wales)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Sequential`

本文关注这样一个问题：当为大语言模型智能体提供同伴的成功示范时，其表现反而可能不如完全没有记忆时，因为同伴的示范可能揭示出应当检查什么，却随后采取了智能体自身策略所禁止的行动。作者提出了FLEET——一种无需训练的方法，它通过有选择地迁移经验来实现：在成功轨迹中屏蔽每一个被标记为依赖策略的动作（连同可能泄露该决策的直接结果），并且仅在轨迹、一次成功的重试或测试报告表明面对失败应当如何改变时，才提示模型撰写一条条件规则。在三个冻结模型上，将示例与规则相结合在11个程序性迁移设置中的10个里取得了高于单独使用任一方式的平均分，且FLEET在六个Qwen设置上的平均得分优于一个名为Memp的基线方法，而输入成本几乎相同。在示例保持固定的情况下，加入报告使Qwen在AppWorld中同伴实际未能解决的场景上的完成率提高了11个百分点。作者还在智能体策略与同伴策略下分别对每个航空和零售场景的结果进行评分，以识别那些对同伴而言应算作成功的错误；在策略不一致的航空任务中，Qwen在未编辑的示范下于112次试验中出现了63次此类错误，而使用FLEET后仅有16次。

---

## 443. The Approximation Threshold for Moldable Precedence Scheduling

**arXiv ID:** 2612.48269 | [PDF](https://arxiv.org/pdf/2612.48269v1)

**作者:** Klaus Jansen `[一作]` (Kiel University), Felix Ohnesorge `[通讯]` (Kiel University)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究了在任意优先约束下最小化makespan的可塑形（moldable）作业调度问题：将n个作业分配到m台同型机器上，每个作业所使用的机器数在执行前确定并在执行过程中保持不变，且假设分配更多机器不会增加处理时间或减少总工作量。对于任意固定的ε > 0，作者给出了一个确定性多项式时间的(2+ε)-近似算法。当机器数固定时，他们通过将动态规划与表调度相结合，达到了2 − 1/m + ε的近似比。当可用机器足够多时，他们利用最小费用流模型为每个作业确定一个时间区间，为每个作业选择一个执行时段，并为无法按计划开始的作业预留一台机器。在困难性方面，作者证明当机器数作为输入的一部分时，不存在近似比优于2 − ε的算法（对任意固定的0 < ε < 1），该下界甚至对服从阿达尔定律（串行比例为1/2）的同构作业以及高度以ε为界的优先图依然成立。

---

## 444. Replacing Serial Denoising with Parallel Mixtures for Generative Recommendation

**arXiv ID:** 2612.48268 | [PDF](https://arxiv.org/pdf/2612.48268v1)

**作者:** Siran Chen `[一作]` (Tencent), Zang Li `[通讯]` (Tencent)

**关键词:** `Information Retrieval` `Recommendation System` `Computational Efficiency` `Generation` `Transformer` `Diffusion model` `Mixture of Experts` `Sequential` `Benchmark`

现有生成式推荐系统依赖串行解码，或以自回归方式生成离散语义标识符（SIDs），或通过多步去噪恢复它们；尽管离散扩散能在双向上下文下提升生成一致性，但其推理过程仍是顺序的，需要反复调用主干网络进行评估，随着去噪步数或束搜索宽度的增加而产生不断增长的算力开销。为解决这一问题，本文提出了 SwiftDiff——一种单遍（one-pass）扩散框架，将跨位置依赖的建模从串行去噪深度转移到并行宽度。其核心机制联合用户条件混合预测（Joint User-Conditioned Mixture Prediction，JUMP）通过共享单次主干网络评估的并行分支混合来建模 SIDs 的联合分布；FlashJUMP 借助融合的 GPU 算子实现高效的全候选目录打分，而历史感知倾斜（History-Aware Tilting，HAT）进一步将分布向从历史行为中学到的偏好进行细化。在六个 Amazon 基准数据集上，SwiftDiff 以更优的精度取得了高出数个数量级的延迟降低，且 JUMP 可作为即插即用的解码器进行泛化，在几乎不损失精度的情况下将三种扩散主干网络的推理速度提升 23–140 倍。

---

## 445. Zero-Shot Generalization across Team Sizes and Agent Capabilities in Cooperative Multi-Agent Reinforcement Learning

**arXiv ID:** 2612.48261 | [PDF](https://arxiv.org/pdf/2612.48261v1)

**作者:** Hongjian Liang `[一作]` (School of Automation Science and Engineering, Xi'an Jiaotong University), Liangjun Ke `[通讯]` (School of Automation Science and Engineering, Xi'an Jiaotong University)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Meta Learning` `Domain Adaptation` `Reinforcement Learning` `Agentic AI` `Benchmark`

本文研究了合作式多智能体强化学习中的零样本泛化难题，即当协作经验需要迁移到不仅规模不同、而且智能体能力也存在差异的新团队时，同一动作即使在相同角色下也可能产生不同效果。在没有显式能力描述符的情况下，智能体必须从局部交互中推断某个熟悉动作是不足以还是超出了协作需求。作者的关键洞见在于以智能体单步所能实现的状态变化为单位来度量协作差距，并提出了关系型动作-效果评估方法（RAEV）：每个智能体从局部交互中估计候选动作的效果，在可达变化的统一尺度上表达效果与任务差异，并在可见关系范围内对每个动作进行评估。在理论方面，本文刻画了协作关系如何共同约束可接受的动作-效果幅度，并为在关系、候选动作和效果估计发生变化时实现稳定的动作选择建立了充分条件。在实验方面，在执行阶段不接收显式能力描述符的方法中，RAEV 在 Hallway、合作导航和 SMAX 基准的 24 个场景中的 21 个里取得了最高的零样本平均得分。

---

## 446. Automating Planning Research with AI Agents

**arXiv ID:** 2612.48240 | [PDF](https://arxiv.org/pdf/2612.48240v1)

**作者:** Augusto B. Corrêa `[一作]` (University of Oxford), Jendrik Seipp `[通讯]` (Linköping University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文研究了现成的AI智能体能否自动化自动规划领域中大部分的研究与工程开发周期，从而超越以往大语言模型仅用于直接生成规划方案或为现有规划器编写个别组件的角色。作者基于自身规划研究提出了三个案例研究，每个案例都检验了一种不同的人机协作流程，旨在为特定场景构建最先进的规划器：用于层次任务网络规划的Hadar、用于代价最优经典规划的Orion，以及用于敏捷经典规划的Altair。这三种流程展示了不同的智能体协作模式，包括在进展停滞时提供领域提示、启动编排式的智能体集群，以及周期性地反馈智能体无法在本地执行的大规模验证运行的结果。在各自76至123个活跃小时的开发后，三个项目均取得成功，每个规划器在近9000个基准任务上都超越了该领域已发表的最强规划器以及所有参考文献的虚拟最优规划器。对最终规划器177个组件的细致考察表明，综合复用比原创发明更为常见，仅有6个组件引入了真正新颖的想法，而自动化验证在最终评估之前就发现了隐蔽的可靠性（soundness）缺陷。总体而言，这些结果表明AI智能体能够同时改进自动规划中的规划器工程与研究。

---

## 447. An $O(nk^{3/2-\varepsilon})$ Bound for $k$-Sets in Three Dimensions

**arXiv ID:** 2612.48367 | [PDF](https://arxiv.org/pdf/2612.48367v1)

**作者:** Yang Cao `[一作]`, Hanzhi Wang `[通讯]`

**关键词:** `Computational Geometry`

本文研究三维空间中 $k$-集数量的上界问题，其中有限点集 $P \subset \mathbb{R}^3$ 的一个 $k$-集是指由某个平面严格分离于 $P$ 中其余点的 $k$ 个点构成的子集。作者证明，$\mathbb{R}^3$ 中的 $n$ 个点至多有 $O(nk^{3/2-\varepsilon})$ 个 $k$-集，其中 $\varepsilon > 0$ 为某个绝对常数，且对所有 $1 \le k \le n/2$ 成立，改进了 Sharir、Smorodinsky 和 Tardos（DCG 2001）所建立的 $O(nk^{3/2})$ 上界。作为推论，当 $n$ 为奇数且点处于一般位置时，对分三角形的数量仅为 $O(n^{5/2-\varepsilon})$。更一般地，作者将平面下方恰含 $j$ 到 $j+b-1$ 个点的三角形数量上界估计为 $O(n(j+b)^{3/2-\varepsilon}b^{1/2+\varepsilon})$。

---

## 448. The Broken-Window Effect: Post-Failure Safety Degradation in Language Models

**arXiv ID:** 2612.48235 | [PDF](https://arxiv.org/pdf/2612.48235v1)

**作者:** Xiaolin Li `[一作]` (Meta), Rajesh Golani `[通讯]` (Meta)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了大语言模型中的失效后安全退化（post-failure safety degradation，PFSD）现象，即在模型已经产生不安全回复之后，相对于相匹配的安全对话历史，后续攻击成功率上升的现象。作者使用166个所有模型均告失败的目标，对六个模型进行了PFSD刻画，发现该效应在针对原始目标的后续攻击中最为显著（平均上升30.7个百分点），对于同一危害类别中最相近的不同目标次之（11.9个百分点），而对于从其他类别中随机采样的目标最小（2.3个百分点）。值得注意的是，即使对话在若干轮后回归良性内容，这种脆弱性仍在很大程度上持续存在：在插入八轮预设的良性对话后，原始目标造成的差距仍有62%得以保留。研究还考察了跨模型失效历史攻击，即把一个源模型的失效历史作为上下文重放给目标模型，结果发现在所测试的模型对中，源模型相对于目标模型的模型内PFSD越高，PFSD的跨模型迁移就越低。对词元级概率的分析表明，失效历史会在可见回复的早期阶段改变模型对有害回答的相对偏好。作者主张将PFSD作为多轮安全评估的标准组成部分，并把从不安全回复中恢复作为模型对齐的一个明确目标。

---

## 449. A Square-Root Law for Covert Control of Markov Decision Processes

**arXiv ID:** 2612.48345 | [PDF](https://arxiv.org/pdf/2612.48345v1)

**作者:** Edoardo David Santi `[一作]` (Imperial College London), Deniz Gündüz `[通讯]` (Imperial College London)

**关键词:** `Information Theory` `Adversarial Attack` `Optimization` `Reinforcement Learning` `Sequential`

本文研究如下场景：攻击者接管马尔可夫决策过程的执行器，并以自身策略替换默认策略，而监管者通过观察状态轨迹以发现篡改迹象；论文追问，当攻击后轨迹分布与默认轨迹分布之间的KL散度受某一预算约束、且该预算为任何检测器的虚警概率与漏检概率之和给出下界时，攻击者在n步内可获得多少期望收益。作者证明了一个增益—信息不等式，表明对任意攻击策略（包括随机策略和依赖历史的策略），其增益至多为某一常数乘以时间跨度与KL散度之积的平方根，因此固定的KL预算将增益限制在√n量级。他们进一步证明该界是紧的：若默认策略对攻击者而言并非增益最优，则存在一个与默认策略偏差为1/√n量级的平稳策略，既满足KL预算约束，又达到该量级。当把KL预算替换为对检测错误的直接约束时，平方根规律对平稳攻击依然成立；但作者证明，配备一位记忆的攻击者可以获得随n线性增长的增益，从而揭示了隐蔽攻击策略与可检测攻击策略之间的鲜明分界。

---

## 450. Debiasing Text Representations with Modular Latent-Space Operations

**arXiv ID:** 2612.48342 | [PDF](https://arxiv.org/pdf/2612.48342v1)

**作者:** Leonhard Kestel `[一作]` (Ludwig-Maximilians-Universität München), Christoph Kern `[通讯]` (Ludwig-Maximilians-Universität München)

**关键词:** `Machine Learning` `Safty and Privacy` `Representation Learning` `Data-Centric Learning` `Large Language Model` `Auto Encoder` `Text`

许多针对结构化数据的预处理技术——例如缓解偏见、保护隐私或估计反事实——都难以应用于文本、图像或音频等非结构化数据，因为相关概念在这些数据中是隐式存在且相互纠缠的。为解决这一问题，作者提出了模块化潜空间操作（MLOs），这是一种将结构化数据上定义的消偏操作迁移到预训练编码器潜空间中的流水线。该流水线包含三个组成部分：一个从潜表示中推断结构化状态的读取器、一个对该状态进行变换的用户自定义算子，以及一个将变换后的状态写回潜表示的渲染器，从而使得概念层面的预处理可以被替换，而无需重新训练编码器、下游模型或任何流水线模块。作者在基于文本的算法招聘中的反事实公平性任务上对该方法进行了演示，其中在受控模拟环境中研究了两种渲染器族——最小编辑和恒定噪声编辑——分别使用从已知结构因果模型中采样的数据以及带有真实反事实标注的大语言模型生成简历作为测试目标。结果表明，若干渲染器实现能够生成逼真的反事实表示，忠实地再现目标状态，保留未被观测到的特征，并带来更公平的预测结果。

---

## 451. Momentum Visual Margin for Mitigating Hallucinations in Diffusion Multimodal Large Language Models

**arXiv ID:** 2612.48331 | [PDF](https://arxiv.org/pdf/2612.48331v1)

**作者:** Yanyu Qian `[一作]` (Nanyang Technological University), Yixin Liu `[通讯]` (Griffith University)

**关键词:** `Computation and Language` `Generation` `Transformer` `Large Language Model` `Vision Language Model` `Diffusion model` `Image` `Text` `Multimodality`

扩散式多模态大语言模型（dMLLMs）为多模态文本生成提供了一种颇具前景的途径，但容易产生幻觉，部分原因在于去噪过程中基于置信度的位置选择可能会锁定缺乏视觉支撑的预测，从而将误导性上下文引入后续步骤。为解决这一问题，作者提出了动量视觉边际（Momentum Visual Margin）——一种免训练的解码方法，通过评估相对视觉支撑来引导位置选择。该方法定义了视觉边际（Visual Margin）以衡量图像对模型当前偏好是增强还是削弱，进而引入候选一致性动量来稳定该信号，并采用进度感知加权，使侧重点随解码推进而从视觉支撑逐步转向预测置信度，从而对预测置信度重新加权，优先选择有视觉支撑的预测，同时允许支撑较弱的选项在最终确定前被重新考虑。在多种骨干网络和基准上的实验表明，该方法相较现有基线取得了一致的提升，消融实验与敏感性分析进一步验证了其有效性与鲁棒性。

---

## 452. CMR: Content-Anchored Selective Memory Retrieval for Long-Sequence Recommendation

**arXiv ID:** 2612.48366 | [PDF](https://arxiv.org/pdf/2612.48366v1)

**作者:** Pinbo Wang `[一作]` (Zhejiang University of Technology), Xiao Han `[通讯]` (Zhejiang University of Technology)

**关键词:** `Information Retrieval` `Recommendation System` `Retrieval` `Sequential`

本文研究了有限读出预算下的长序列推荐下一项预测问题，即系统只能在记忆中保留 B 个较早的条目，且检索规则必须能够在无需重新训练的情况下迁移到新的商品目录。作者提出了内容锚定的选择性记忆检索方法（CMR），它将固定预算下的读出过程组织为一种受控比较，并把最具选择性的读出锚定在内容键上，这些内容键是冻结的、由交互数据离线构建的。该受控比较的设计旨在使性能增益可归因于读取或选择中的某一因素，冻结的键确保目录变更仅需重建这些键，而内容锚定则在学习到的标识符键发生退化时保持读出的稳定性。在 Amazon Books 和 Yelp18 签到数据集上，CMR 优于所有所考察的基线方法。

---

## 453. ProCal-Omni: Zero-Eviction Calibration for Duration-Driven Modality Starvation in Audio-Visual LLMs

**arXiv ID:** 2612.48325 | [PDF](https://arxiv.org/pdf/2612.48325v1)

**作者:** Zhiruo Zhou `[一作]` (Tsinghua University), Houde Liu `[通讯]` (Tsinghua University)

**关键词:** `Multimedia` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Vision Language Model` `Audio` `Video` `Multimodality` `Benchmark`

音视频全模态大语言模型面临由词元化不对称性引发的模态饥饿问题：线性增长的音频流与受上限约束的视觉帧预算相配对，导致模态主导权随片段时长发生反转——在短片段中密集的视觉图块会稀释稀疏的语音线索，而在长视频中线性增长的音频流则会淹没固定的视觉帧。现有的免训练方法要么永久淘汰键值状态，要么需要代价高昂的多轮解码，要么仅放大单一模态。为此，本文提出 ProCal-Omni，一种零调优、单次前向、零键值淘汰的控制器，其以音视频词元均衡为锚点，结合基于前缀拆分（Prefix-Split）注意力的早期全局层少数派逻辑值校准与融合的 Triton 解码，并针对短片段采用纯 CPU 的等预算帧重分配。在稠密（Dense）、混合（Hybrid）与稀疏混合专家（Sparse MoE）三类骨干网络上、于四个公开基准的评测中，ProCal-Omni 在饥饿场景下取得了一致的双向精度提升，同时在均衡负载上保持中性；此外，它保留了共享前缀的键值复用能力，具备逐位一致的共享前缀键值状态且不增加任何额外的持久化键值显存占用，将 GPU 预填充开销控制在 1.1% 以内，并使 30 分钟长视频的融合解码开销控制在 2.0% 以内。

---

## 454. Shield-in-the-Loop Training of LLM Agents: Learning the Rules or Leaning on the Shield?

**arXiv ID:** 2612.48328 | [PDF](https://arxiv.org/pdf/2612.48328v1)

**作者:** Igor Buzhinsky `[一作]` `[通讯]` (Independent Researcher), Igor Buzhinsky (Independent Researcher)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Text` `Sequential` `Benchmark`

工具使用型大语言模型智能体必须遵守程序性约束（例如在发放退款前须先核实客户身份），而由时序逻辑规则编译而成的运行时防护层（shield）可以拦截违规调用并解释拦截原因。核心问题是：在防护层激活状态下训练的智能体是否真正内化了底层规则（从而构成第二层防御），还是仅仅对防护层产生了依赖。作者在一个合成订单处理环境中使用GRPO对Qwen3-1.7B进行训练，跨六个随机种子发现：采用"自由拦截"（对被拦截调用不施加惩罚）方式训练的智能体，在测试时移除防护层后，其联合成功率差距平均为0.38，而未经训练模型的该差距为0.29。两种干预措施可缩小这一差距：其一，在自由拦截运行所产生的联合成功回合上进行微调，同时将这些回合中的被拦截调用剔除出上下文而非保留其中，这使平均差距降至0.09，并将无防护层时的平均联合成功率从0.60提升至0.82；其二，为每次被拦截的调用施加代价，这使差距相对于0.38的基线缩小了约三分之二。在基于Qwen3-4B的τ²-bench电信基准测试中，剔除被拦截调用的干预在三个种子中均产生了更小的差距（平均缩小0.12，主要由40个测试任务中的9个驱动），并将无防护层时的平均联合成功率从0.72提升至0.84；不过基于代价的干预在该基准上表现不够稳定，仅在三个种子中的一个中有效，且未能让模型学会某一条特定规则。作者建议：对经防护层训练的智能体应在移除防护层后进行评估，并在微调前将联合成功（受防护层保护的）回合中的被拦截调用剔除。

---

## 455. Per-Relation Reliability of LLM-Based Knowledge Graph Extraction: A Verification-First Study on Scientific Abstracts

**arXiv ID:** 2612.48295 | [PDF](https://arxiv.org/pdf/2612.48295v1)

**作者:** Shandong He `[一作]` (Kyushu University), Kenji Ono `[通讯]` (Kyushu University)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Graph`

本研究考察了基于大语言模型的知识图谱抽取在关系层面的可靠性，即某些关系类型是否比其他关系类型被抽取得更可靠。作者从200篇arXiv计算机科学论文摘要中抽取了六种关系类型，并由单一标注者对照原文核验了取自155篇摘要的360个三元组。精确率在不同关系间差异显著，介于0.45至0.75之间（经聚类校正后p = .012）：IMPROVES_OVER的精确率达到0.75，而ADDRESSES_TASK仅为0.45。在60%的错误中，两个实体均出现在原文中，但二者之间所断言的关系并未得到原文支持。两个大语言模型评审接受了86%至90%的三元组，明显比人工标注者65%的接受率更为宽松。对同一标注样本的分析表明，只需核查可靠性最低的三种关系类型即可覆盖62%的错误，同时仅需复核一半的三元组，这为确定人工复核的优先级提供了一种策略。研究结论的适用范围受限于单一语料库和单一标注者。

---

## 456. Better Pass@k, Worse Decisions: Identifiability and Auditing of Verifier-Guided Selection

**arXiv ID:** 2612.48338 | [PDF](https://arxiv.org/pdf/2612.48338v1)

**作者:** Yuhan Rui `[一作]`, Athena Zhuoming Zhong `[通讯]`

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Safty and Privacy` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了语言模型推理中的一个反直觉现象：增加生成样本数量虽然提高了答案中出现正确答案的可能性，但使用验证器在这些样本中进行选择却可能 paradoxically 降低返回正确答案的概率。作者追问：更优的重排序器是否总能消除这一矛盾？他们证明，在快—慢级联（fast-to-slow cascades）中，即使在 k=32 时使用理想（oracle）重排序器，其表现也可能不如同一级联在 k=1 时的情形，因为单独通过验证的错误候选会触发提前退出，从而阻断了可靠的回退路径，形成任何固定门控重排序器都无法修复的误差下限。这些局限通过从聚合 pass@k 曲线推导出的尖锐部分识别界（partial-identification bounds）以及针对所有固定门控重排序器的精确准确率上界被形式化刻画。为应对"每个任务仅查询一个标签无法判定最优固定门控重排序器能否优于 k=1 级联"这一实际难题，作者提出了首次命中麦克劳林审计（First-Hit Maclaurin Audit，FH-Audit）：它在每个被审计任务上对已接受候选进行随机打乱，并逐步揭示金标签直至首次命中正确答案，从而在无需全批次评分的情况下获得有限样本的符号判定。在 LiveCodeBench、MATH-500 和 EvalPlus 上，FH-Audit 将所需金标签数量减少 71%–96%，并在 42 个零成本配置中排除 22 个、在 42 个付费配置中排除 38 个固定门控重排序器，在 336 个判定中给出 248 个零错误的认证符号。此外，在已有付费策略中进行选择时，采用零标签剪枝并辅以 80 个标签的校准，可将留出集效用提升 +5.7 至 +81.2 个百分点。

---

## 457. Modelling upper-limb task-space motion trajectories via elliptic paths and dynamical-system-generated velocity profiles

**arXiv ID:** 2612.48288 | [PDF](https://arxiv.org/pdf/2612.48288v1)

**作者:** Tim Sziburis `[一作]` (Institute for Neural Computation, Ruhr University Bochum), Ioannis Iossifidis `[通讯]` (Institute of Computer Science, Ruhr West University of Applied Sciences)

**关键词:** `Robotics` `Computational Efficiency` `Robotic Intelligence` `Ordinary Differential Equation` `Biomedical Data` `Time Series`

本文提出了一种基于平面旋转椭圆路径和由动力系统生成的偏斜钟形速度剖面的人类上肢三维任务空间运动新型模型。该模型的适用性通过桌面物体搬运的中心-外向任务得到验证，在拟合来自31名受试者的数据时，平均位置精度约为2毫米。该模型仅需8至9个参数且具有较低的计算复杂度，适用于资源受限和嵌入式应用场景，包括用于监测紊乱或治疗状态的便携式诊断系统，以及（远程）康复和假肢领域中用于规划与控制的人机交互。

---

## 458. AVeG: Agentic Generation of Verifiable and Task-Aware Simulation Environments for Embodied AI

**arXiv ID:** 2612.48312 | [PDF](https://arxiv.org/pdf/2612.48312v1)

**作者:** Rongkang Chen `[一作]` (XPENG Robotics), Lei Yi `[通讯]` (XPENG Robotics)

**关键词:** `Robotics` `Generation` `Data Synthesis` `Robotic Intelligence` `Optimization` `Agentic AI` `Prompt Engineering` `Vision Language Model` `Text` `Image` `Multimodality` `Mesh` `Benchmark`

该论文聚焦于大规模生成面向具身智能的三维仿真环境所面临的挑战，指出在扩展至多样化输入、多房间布局与长尾领域时，往往会破坏提示保真度、功能组织或任务可行性。作者提出 AVeG——一个面向可验证、任务感知环境生成的智能体框架，其质量与可行性判断建立在显式标准、记录的检查结果与可追溯证据之上。其阶段感知生成器将可追溯需求与参考视觉线索提取为功能场景程序（Functional Scene Program），用于指导八个构建钩子上的决策，同时布局可从单房间灵活调整至多层建筑；场景族在共享任务不变量的前提下变化布局、物体、外观与难度因素，并对每个变体进行重绑定与重验证。一个与生成器无关的评估器融合几何规则、多视角视觉语义评估与任务—几何检查，可同时评估 AVeG 与外部场景；半自动的 Miner 将反复出现的发现转化为经人工审核的场景技能（Scene Skills）。在 28 个常规与长尾提示上，未使用技能的 AVeG 在全部三个评估层级上均优于经过适配的 SAGE 与 SceneSmith 基线；在三个专门领域的 9 个留出提示上，结构化技能比滞后的文本指导在视觉语义上高出 32.6 分；评估器检出 45 个受控缺陷中的 39 个，并与人类多数偏好达到 84.0% 的两两一致性。在 72 个族成员（6 个基场景、66 个变体）中，重绑定将有效绑定从 53/66 提升至 66/66 个变体；在 39 个座椅接近场景中，仿真 G1 的导航成功率随规划难度单调下降，局部导航下从 73.8% 降至 38.5%，行走与转向下从 35.4% 降至 7.7%。

---

## 459. Teaching Video Agents When and Where to Look with Counterfactual Information Gain

**arXiv ID:** 2612.48290 | [PDF](https://arxiv.org/pdf/2612.48290v1)

**作者:** Yijie Ding `[一作]` (Carnegie Mellon University), Leena Mathur `[通讯]` (Carnegie Mellon University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Optimization` `Retrieval` `Transformer` `Reinforcement Learning` `Agentic AI` `Vision Language Model` `Retrieval-Augmented Generation` `Video` `Text` `Multimodality` `Benchmark`

在推理过程中主动检索细粒度视觉证据的视频智能体在长视频理解中展现出潜力，但帧检索会带来较高的上下文词元开销，且不相关的检索会引入噪声从而降低性能。一个高效的智能体必须同时决定何时检索（是检索更多证据还是直接作答）以及何处检索（检索哪一段视频）。现有的视频智能体训练方法通常依据答案正确性、标注匹配或评审打分来奖励工具调用，但这些奖励无法直接刻画在智能体已知信息的基础上，额外一次工具调用相对于直接作答所带来的边际收益。为解决这一问题，作者提出了反事实信息增益策略优化（CIGO），这是一个强化学习框架：它从相同的推理前缀采样反事实续写——智能体要么直接推理并作答，要么在作答前发起一次检索工具调用——并依据每条续写的反事实信息增益给予奖励，该增益通过比较真实答案相对于同一前缀下其他续写的对数概率来度量。仅使用4.8K训练样本且无需监督微调，CIGO在六个基准中的四个上取得了所比较开源方法中的最佳性能。经CIGO训练的智能体会根据可用视觉证据调整其工具使用行为：当视频概览不足以回答问题时，其工具调用次数是概览足够时的1.3至4.4倍，而现有智能体在这两组中的工具调用率则大致相同。CIGO所检索的证据对答案正确性的提升也更为显著，并且相较于开放权重基线展现出更优的性能—成本权衡。

---

## 460. ShotAlign: Improving Prompt Format Robustness with Activation Steering

**arXiv ID:** 2612.48282 | [PDF](https://arxiv.org/pdf/2612.48282v1)

**作者:** Branislav Pecher `[一作]` (Kempelen Institute of Intelligent Technologies), Simon Ostermann `[通讯]` (German Research Institute for Artificial Intelligence)

**关键词:** `Computation and Language` `Computational Efficiency` `Prompt Engineering` `Transformer` `Large Language Model` `Text`

提示格式的变化（如大小写、分隔符或选项排列方式）即使在不改变底层指令的情况下，也会导致大语言模型的准确率出现数十个点的波动；虽然少样本示例能在很大程度上消除这种波动，但其代价是每次提示和推理调用都需纳入多个示例。为解决这一问题，本文提出了 ShotAlign——一种无需训练的方法，它在推理时针对每种格式引入一个引导向量（steering vector）加到模型的隐藏状态上，从而将零样本提示的隐藏状态推向其模板对应的少样本状态；该方法每种格式仅需少量示例和带标注的问题，并以单次零样本前向传播回答每个查询。在 8 个开源模型和 10 个数据集上的评估显示，ShotAlign 将最佳与最差提示格式之间的中位差距从 17.4 个点降至 3.9 个点（多项选择问答），从 16.0 个点降至 7.2 个点（分类任务），在大多数模型—数据集组合上优于校准和引导类基线方法，同时将推理成本控制在零样本推理的两倍以内。作者指出，少样本提示仍能取得更高的绝对准确率，但认为 ShotAlign 在不承担每次提示中纳入示例的额外开销的情况下，获得了少样本示例所带来的大部分鲁棒性收益。

---

## 461. How Collision-Aware Multi-UAV Coordination Influences Operational Performance

**arXiv ID:** 2612.48270 | [PDF](https://arxiv.org/pdf/2612.48270v1)

**作者:** Linshun Liu `[一作]` (University of Leeds), Evangelos Pournaras `[通讯]` (University of Leeds)

**关键词:** `Multiagent Systems` `Optimization` `Robotic Intelligence` `Safty and Privacy`

起飞前的去中心化任务分配对于交通监测等多无人机感知任务至关重要，其中各无人机需利用本地计算和有限通信来协调各自访问的位置以及在每个位置的感知时长。当数百架无人机在较大区域跨多个时间槽运行时，这一问题变得极具挑战性，而现有方法将避碰问题留待飞行途中通过被动绕飞来处理，这在相同能量预算下可能显著降低感知效率，尤其是在大量无人机汇聚于同一区域时。为此，本文提出了面向无人机的去中心化能量与碰撞感知协同框架（DECC-UAV），该框架将碰撞感知融入去中心化任务分配：每架无人机自主生成多条备选路线，记录其在各时间槽的位置，并通过去中心化的群体学习与其他无人机协同选择路线，其核心创新在于使所选路线的总体时空占用与感知需求相匹配，从而在任务分配阶段同时兼顾感知需求与碰撞风险。在128架无人机场景下的实验表明，与不具备碰撞感知的基线方法相比，该方法将潜在碰撞减少了69.1%，能耗降低了16.9%，而感知效率仅下降2.7%。使用4架真实无人机的户外实地实验进一步印证了上述结果，表明碰撞感知的多无人机协同能够在以较小感知效率代价的前提下提升安全性并降低能耗。

---

## 462. Kill Matching: learning to generate structured data with killed Markov chains

**arXiv ID:** 2612.48278 | [PDF](https://arxiv.org/pdf/2612.48278v1)

**作者:** Kacper Wyrwal `[一作]` (University of Oxford), Krzysztof Choromanski `[通讯]` (Columbia University)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Optimization` `Drug Discovery` `Graph Neural Network` `Diffusion model` `Flow-based Model` `Graph` `Sequential`

许多结构化对象（如分子）可以通过逐步添加原子、化学键等组件来增量式构建，而新对象则可经由在这些构建步骤上进行随机游走生成，该随机游走终止于某个最终状态（即被"杀死"）。本文提出了Kill Matching（杀死匹配），一个可扩展且无需模拟的框架，用于学习此类生成式游走。该框架源自第一性原理：学习目标由若干自然要求直接推导得出，而模型类别——被杀马尔可夫链（killed Markov chains）——被证明是能够始终复现数据分布的最小模型类。虽然观测到的构建序列提供了自然的训练信号，但该框架同样能够处理仅观测到最终状态的情形；在这种情况下，中间序列被设计为以终点为条件、尽可能短（即最小化网络调用次数），同时在其他方面最大化熵。在约束图生成、分子生成以及最大独立集搜索等任务上，Kill Matching在样本质量上与离散扩散模型和流模型相当或更优，所需的网络调用更少，并且在构造上保证了100%的有效性。

---

## 463. Bus travel time prediction in mixed traffic: a multisource big data approach with multiple modelling strategies

**arXiv ID:** 2612.48263 | [PDF](https://arxiv.org/pdf/2612.48263v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Optimization` `Explainability and Interpretability` `Tabular` `Time Series`

本研究采用多源大数据方法，整合公交管理数据库与西班牙拉科鲁尼亚市四条走廊的路面传感器数据，对城市走廊的公交行程时间进行预测。作者运用四种建模策略——多元线性回归（MLR）、人工神经网络（ANN）、支持向量回归（SVR）和随机森林（RF），以交通流量、总体行程时间和各公交站点平均客流量等动态变量对公交行程时间进行建模，发现在四条走廊中有三条的客流量对公交行程时间影响最强，其作用可与所有总体交通变量之和相媲美。作者进一步将该模型应用于涵盖所有走廊的联合数据集，其中纳入了每公里公交站点数等静态变量，并首次在该领域引入了相邻停车设施走廊占比以及单车道走廊占比作为交互项，从而可预测走廊改造引起的行程时间变化，并对尚未提供公交服务的区域的新线路进行估算。一项关键发现是，三种机器学习方法在公交行程时间预测上均未表现出持续优于其他方法的优势，而MLR虽在灵活性上受限，却提供了兼顾精度与可解释性的具有竞争力的结果。本研究强调了依据数据范围和公交情境选择模型的重要性，主张在受限场景下采用简洁模型，并将所提方法定位为交通主管部门可灵活调整应用的规划工具，突出了优化走廊配置以改善公交行程时间绩效的益处。

---

## 464. Test-Time Morphology Adaptation for Shared Model-Based Control

**arXiv ID:** 2612.48252 | [PDF](https://arxiv.org/pdf/2612.48252v1)

**作者:** Bingsheng Wei `[一作]` (Fudan University), Chun Ouyang `[通讯]` (Fudan University)

**关键词:** `Robotics` `Robotic Intelligence` `Domain Adaptation` `Meta Learning` `Optimization` `Graph Neural Network` `Reinforcement Learning` `World Model` `Graph` `Sequential`

本文研究如何用单一学习模型控制多种机器人本体，尤其是当智能体需要在未经训练的本体上行动时所面临的挑战。以本体描述为条件的控制器通常以零样本方式部署，但即使描述完全正确，其性能在分布外本体上仍可能急剧下降。作者提出测试时形态自适应（TTMA），这是一种基于模型的方法，在部署阶段保持所有网络固定不变，仅对本体嵌入进行自适应。作者使用潜在世界模型与规划器，在DeepMind Control Suite中的十种行走者和人形机器人本体上联合训练智能体，并以本体描述的图编码器嵌入作为条件。在测试时面对新本体，TTMA利用1000步控制交互，通过对世界模型一步预测误差进行梯度下降，精炼两个候选嵌入——新本体的图编码器嵌入与默认本体的嵌入——随后选择其中回滚回报更高者。在十八个留出本体上的评估表明，TTMA将零样本条件控制的平均回报从行走者的557提升至761，人形机器人的从319提升至395，且在每个随机种子上都优于使用默认本体嵌入的结果。在相同训练预算下，其性能优于无模型的形态感知策略、在默认本体上训练的专家策略，并且在人形机器人本体上还优于以相同交互步数对该专家策略进行奖励驱动的微调。对该协议的分析显示，两个初始嵌入以及在其之间的选择构成了大部分性能增益，而仅依据预测误差（不使用奖励）在候选嵌入中进行选择，其表现相当。

---

## 465. Compiling Omni-Modality via Unified Programmatic Representation

**arXiv ID:** 2612.48314 | [PDF](https://arxiv.org/pdf/2612.48314v1)

**作者:** Yanlin Li `[一作]` (National University of Singapore), Wynne Hsu `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Image` `Video` `Text` `Audio` `Multimodality`

多模态大语言模型日益被期望能够处理全模态任务，即在理解与生成协同工作的情况下，对任意模态组合进行内容理解与生成。现有的统一模型使二者在语义上彼此错位，而智能体式系统则通过提示词将其连接起来，但这些提示词中未被明确规定的细节是从各个生成器习得的分布中采样得到的。为弥补这一不足，UniPR（统一程序化表示）将全模态内容表达为由理解与生成共同使用的单一可执行程序，其中包含一个声明式层，用于规定事实、实体、关系与带时序的事件，以及一个实现层，通过代码将这些内容在各模态中呈现出来。该系统无需训练，仅依赖一个预训练多模态模型将输入反编译为该程序、将程序编译为全模态输出，并在多轮交互中对其进行修订。实验表明，UniPR 在语义质量上与配备专用生成模型的系统相当，取得了优于现有统一模型的协同效果，并在模态、轮次、输入与时间维度上保持内容一致，这表明可执行程序可以作为一种统一表示，使多模态生成变得透明、可控且可编辑。

---

## 466. Telephone Broadcast on Split and Interval Graphs

**arXiv ID:** 2612.48304 | [PDF](https://arxiv.org/pdf/2612.48304v1)

**作者:** Souvik Saha `[一作]` (Chennai Mathematical Institute), Prafullkumar Tale `[通讯]` (Indian Institute of Science Education and Research)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

电话广播（Telephone Broadcast）问题要求判定：从指定源顶点出发的一条消息能否在给定轮数内到达一个无向连通图的所有顶点，其中每个已知消息的顶点在每轮中至多呼叫一个尚未知情的邻居。Jansen 与 Müller（TCS 1995）证明了该问题在弦图上为 NP 完全，并留下了一个开放问题：单源变体在分裂图上是否存在多项式时间算法——这一问题悬而未决达三十年之久，直至 Egami 等人（MFCS 2025）再次提出。本文通过给出一个 O(n^4) 时间算法解决了这一开放问题，用于求解分裂图上的单源电话广播。此外，作者还证明：在区间图上，即使限制为单个通用源顶点（删除该顶点后图变为若干不相交路径的并），该问题仍然是 NP 完全的，且所构造的图的反馈顶点集数为 1、路径宽度为 2、直径为 2。

---

## 467. An Empirical Study of Architectural Violation Detection: The Effects of Rule Semantics, Finding Attribution, and Configuration Sensitivity

**arXiv ID:** 2612.48244 | [PDF](https://arxiv.org/pdf/2612.48244v1)

**作者:** Farid Feyzi `[一作]` `[通讯]`, Farid Feyzi

**关键词:** `Software Engineering` `Anomaly Detection` `Benchmark` `Graph`

评估静态架构一致性工具往往陷入循环论证，因为缺乏独立的基准真值来识别对预期架构的违背。为打破这一循环，本研究提出了一种契约相对评估协议：由独立于被评估工具的源码级基准真值（oracle）依据一份有文档记录的架构契约对86个网格变异进行验证，并由独立的字节码级提取器确认所有冻结核心的判定结果。研究覆盖三个证据层级上的11个Java系统，共提供277个变异候选：其中97个经oracle验证（86个网格变异体和11个已执行的外部迁移），另有180个基于记录的候选；基线筛选在工具执行前剔除了2,722条记录。其中一个引擎在27种配置下接受评估，第二个引擎则在其支持的范围内接受评估，并通过一项已执行的扩展验证了180个基于记录的锚点中的176个，同时在可操作化约束下评估检测效果。两个引擎在全部229个可比对槽位上一致，但契约侧的再分析依据所规定的模块循环语义重新分类了39个判定，表明工具间的一致性并不能确立正确性。注入循环的归因精度极低，仅为0.060（800例中48例），不过在150个允许的结构上未出现误报，且一条移植的包级规则在40个案例中触发了32个。检测效果因配置而异，范围从86例中检出0例到86例中检出86例；外部检测在已执行候选中达到9例中9例，在基于记录的候选中达到169例中162例；该扩展检出了全部14个可评估候选，另有143个落在其声明的覆盖范围之外。主要贡献是一个可复用的、以哈希固定（hash-pinned）的评估协议，其主要局限在于基准真值依赖研究者的操作化定义。

---

## 468. PhantomRF-Cardio: A Physics-Based Framework for Dynamic Cardiac Digital Phantom Modeling and Synchronized RF Data Generation

**arXiv ID:** 2612.48353 | [PDF](https://arxiv.org/pdf/2612.48353v1)

**作者:** Xiaoying Zheng `[一作]` (Zhejiang University), Xianmin Zhang `[通讯]` (Zhejiang University)

**关键词:** `Computational Engineering, Finance, and Science` `Generation` `Data Synthesis` `Image` `Biomedical Data` `Time Series` `Sequential` `Computed Tomography` `Electrocardiogram` `Physics Related`

评估心脏运动的射频（RF）成像需要与RF测量同步的时间分辨空间参考，而这类参考在体内难以获取，且全心脏轮廓无法充分刻画心脏收缩过程中组织成分的局部变化。PhantomRF-Cardio是一个基于物理的框架，用于动态数字体模建模与同步RF数据生成：其中，个体化胸部体模由计算机断层扫描（CT）构建，通过引入组织特异性介电属性并适配心脏与呼吸运动先验实现。在45个离散心肺状态下计算的全波电磁响应与区域组织体积分数，沿由心电图和呼吸记录导出的共享轨迹共同插值，从而无需额外的全波仿真即可在生理节律上生成同步的RF与三维组织数据；同时，基于区域组织分数绝对变化之和的体素级表示，保留了那些在全心脏占据图中会相互抵消的局部组织变化。作者利用60名供者的290例CT扫描及生理记录，生成了1,740个配对的30秒时间窗，并在870个留出状态对上进行评估，全RF响应、收缩诱导差异、区域组织分数及其带符号变化的中位相对插值误差分别为0.0312%、1.77%、1.48%和2.72%。作者报告称，该框架可提供同步的RF数据与体素级心脏组织参考，用于开发和定量评估时间分辨的三维RF心脏成像方法。

---

## 469. TCGSB: Tooth Contour-Guided Schrödinger Bridge for Anatomy-Preserving Motion Artifact Correction in Oral CBCT

**arXiv ID:** 2612.48302 | [PDF](https://arxiv.org/pdf/2612.48302v1)

**作者:** Yujie Liu `[一作]` (Peking University), Yixing Huang `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Segmentation` `Stochastic Differential Equation` `Image` `Biomedical Data` `Computed Tomography`

口腔锥形束计算机断层扫描（CBCT）中的患者运动会导致牙齿轮廓失真，并影响牙髓、根管等细小但具有重要临床意义的结构的可视化，而结构相似性指数（SSIM）和峰值信噪比等广泛使用的评价指标只强调像素级保真度，无法反映这些小结构的解剖完整性。为解决这一问题，作者提出了牙齿轮廓引导的薛定谔桥模型（TCGSB），这是一个两阶段框架，先构建结构引导的退化端点，再进行随机细化。其中，牙齿轮廓引导模块从运动伪影受损的切片和初步复原结果中联合预测牙齿区域响应与边界响应，并利用二者融合的门控信号调制复原残差，随后由图像到图像薛定谔桥（I²SB）对该端点进行细化，以抑制残余伪影并恢复局部解剖细节。与单独的I²SB相比，TCGSB在牙髓分割方面的召回率和Dice相似系数（DSC）分别提高了25.15和16.74个百分点，同时将95百分位数豪斯多夫距离（HD95）降低了1.37毫米。

---

## 470. Interject: Measuring the Value of Interrupting a Robot Policy

**arXiv ID:** 2612.48327 | [PDF](https://arxiv.org/pdf/2612.48327v1)

**作者:** Ziying Song `[一作]` (Nanyang Technological University), Chen Lv `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Robotic Intelligence` `Vision-Language-Action Model` `Multimodality` `Benchmark`

本文研究如何评估语言模型对视觉-语言-动作（VLA）策略的纠正是否真正有益，指出某一回合在纠正之后成功并不能证明收益，因为策略本身可能已自行恢复，而监督者可能仅掌握了任务信息。作者提出 Interject——一种测量协议：从同一个仿真器状态出发，在相同截止时限下并行运行每一个候选纠正与一条不中断的延续轨迹，只把相对于第二条全新延续轨迹的边际增益计入收益；在闭环设置中，它还将来自同一起点的完整回合进行配对，并加入任务查询与留出任务作为对照。将该方法应用于 LIBERO-PRO、RoboCasa365 和 RoboTwin 2.0 上的三种策略后，这些对照改变了哪些干预手段看似有效：在 LIBERO-PRO 上，重新定位夹爪在可能失败的样本上提升 9.0 分，但在可能成功的样本上损失 38.3 分，而在策略失败率达 74% 的停滞状态下，成功率变化为 -2.4 分 [-8.3, 4.2]；在 RoboCasa365 上，停滞规则将 180 次失败转为成功，但其中 109 次该规则实际上从未触发。在 2,048 个共享的 LIBERO-PRO 起始状态上，使用任务信息训练的监督者成功率比未使用任务信息的监督者高 6.4 个百分点 [2.6, 10.2]，且在 LIBERO-PRO 上没有任何控制器能可靠地胜过一种既不看图像、仅知道扰动类型的任务查询基线。作者据此得出结论：对监督者的评价应只计入它在"让机器人继续执行"以及"知晓任务"这两项之外的额外贡献。

---

## 471. Segment-Level Reward Optimization for Temporally Grounded and Fine-Grained Video Descriptions

**arXiv ID:** 2612.48287 | [PDF](https://arxiv.org/pdf/2612.48287v1)

**作者:** Awais Rauf `[一作]` (Queen's University Belfast), Gregory Slabaugh `[通讯]` (Queen Mary University of London)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Reinforcement Learning` `Vision Language Model` `Supervised Fine-Tuning` `Video` `Text` `Multimodality` `Benchmark`

本文研究了生成具有时间定位能力的细粒度开放式视频描述这一挑战，指出当前依赖精选指令-响应对进行监督微调的密集视频描述方法不仅扩展成本高，而且因针对固定标注进行优化而可能限制泛化能力。作者提出了SegDetail，一个解耦的强化学习框架，将稀疏时间监督与片段级视觉反馈相结合，采用三种互补的奖励机制：时间定位奖励，利用稀疏定位标注来鼓励准确的事件边界；基于教师的片段级奖励，借助特权视觉信息和词元约束评分来评估细粒度细节；以及二元退化奖励，用于惩罚长文本生成中的重复和结构违规。在五个时间定位基准上的大量实验表明，该方法能够生成信息更丰富、时间定位更准确的描述，在QVHighlights、Charades-STA和TVGBench上，基于描述的定位性能在R1@0.3指标上分别较基础模型提升了17.6、9.1和4.7个百分点。

---

## 472. Subexponential Algorithms for Vertex-Ordering Problems

**arXiv ID:** 2612.48266 | [PDF](https://arxiv.org/pdf/2612.48266v1)

**作者:** Junqi Tan `[一作]` `[通讯]` (Freie Universität Berlin), Junqi Tan (Freie Universität Berlin)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究顶点排序问题，该类问题要求为图的顶点给出一个排序，使某个给定的代价函数达到最小；朴素做法需要尝试全部 n! 种排序，而基于子集的动态规划通常可将时间降至 2^{O(n)}。作者针对带宽（Bandwidth）、路径宽度（Pathwidth）、有向路径宽度（Directed Pathwidth）以及区间填充（Interval Completion）等问题，给出了运行时间为 2^{n/(log n)^{1/2-o(1)}}、空间为多项式规模的确定性算法；据作者所知，这是这些问题在一般图上首批运行时间关于顶点数呈次指数级的确定性精确算法。该方法考察了一个更一般的问题：将一个给定词（word）的各个位置上双射地分配元素，并施加关于相对顺序与所分配字母的约束，其做法是把元素划分为若干小片段，每个片段产生一个词，然后检验这些词能否交错合并以得到所要求的词。这些算法建立在 Tandon（2026）关于线性扩张计数的基础之上，并使用了 OpenAI（2026）的布尔张量收缩定理的标量情形。

---

## 473. Multirate Observer-Based Transverse Feedback Linearization for Quadrotor Path Following

**arXiv ID:** 2612.48236 | [PDF](https://arxiv.org/pdf/2612.48236v1)

**作者:** Maryam Mahmood `[一作]` (National University of Sciences and Technology), Usman Ali `[通讯]` (De Montfort University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Ordinary Differential Equation` `Time Series`

本文研究了四旋翼飞行器路径跟踪中动态扩展横向反馈线性化（TFL）的机载实现难题，即在位置测量到达速率远低于反馈所需速率的情况下如何实现控制。作者利用四旋翼平移动力学的结构特性，设计了一种轻量级六状态观测器，利用可用的推力与姿态信息在相邻位置测量之间重构位置与速度，推导了显式的观测器增益，并在时变测量间隔条件下建立了标称估计误差指数收敛的充分条件。对于匀速推进情形，本文在适当条件下证明了增广路径跟踪流形的标称不变性与局部一致指数吸引性，并进一步推导了采样间隔内的估计误差界，以及在测量噪声和被控对象扰动下与给定路径距离的最终界，且横向性能保证可推广至其他推进律。所提方法通过固件在环仿真以及在 Crazyflie 2.1 Brushless 上的飞行实验加以验证，其中耦合的 TFL 控制律直接机载实现，无需单独的姿态控制器。在带有运动目标调节且闭环极点更快的圆形飞行中，四旋翼借助该观测器成功完成了每一次机动，而在相同超前补偿下使用保持式测量进行反馈则在每次飞行中都触发了安全接管。论文提供了开源代码与详细结果。

---

## 474. CodeDrive: An Agentic Code World Model for Autonomous Driving

**arXiv ID:** 2612.48247 | [PDF](https://arxiv.org/pdf/2612.48247v1)

**作者:** Zengmao Wang `[一作]` (University of Chinese Academy of Sciences), Guoli Wang `[通讯]` (Horizon Robotics)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Autonomous Driving` `Transformer` `Large Language Model` `Agentic AI` `World Model` `Video` `Multimodality`

自动驾驶仿真需要在已记录的驾驶场景中改变相机视角或场景布局，同时生成与这些干预相一致的逼真视频，然而现有的生成式世界模型往往缺乏可直接编辑的三维世界状态，难以在视角变化过程中保持空间关系，而传统三维仿真器虽支持精确编辑，却在构建真实道路场景方面成本高昂。CodeDrive 通过引入一种可编辑的驾驶世界模型来解决这一问题，该模型将三维世界表示与像素渲染解耦：可执行的场景代码描述物体的位置、形状与运动，而生成式模型负责合成其外观，从而无需在重建过程中恢复真实感细节。系统利用多模态大语言模型从真实驾驶日志中提取语义观测，并借助跨视角的投影误差来筛选需进一步检查的视角、收集额外观测并优化三维布局。通过显式编辑场景代码，可构建具有不同物体布局、运动轨迹和视角的反事实世界状态，为生成式世界渲染器提供结构化条件，以合成与干预相一致的逼真驾驶视频。在两个驾驶数据集上，CodeDrive 的场景重建精度更高，且相比由同一多模态模型直接进行布局编辑所用 token 更少；仅在公开数据上微调后，它在 nuScenes 的 6 秒和 10 秒评估中均取得所评估方法中最低的 FVD-16。作者计划公开其代码、模型权重与数据。

---

## 475. MICAR-bench: Multi-scenario Intelligent Cockpit Agent Reasoning Benchmark

**arXiv ID:** 2612.48363 | [PDF](https://arxiv.org/pdf/2612.48363v1)

**作者:** Xingqun Li `[一作]` (Tsinghua University), Biqing Huang `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Autonomous Driving` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

由大语言模型驱动的车载智能体需要理解用户请求、在功能相似的工具之间进行选择、在车辆状态变化时遵守安全约束，并借助对话与长期记忆来补全缺失的细节。为评估这些能力，作者提出了 MICAR-bench，这是一个包含 1,000 个中文任务的基准，基于五个虚构用户画像、生活事件时间线和 300 次模拟行程构建，并由一个模拟器提供支撑，该模拟器包含可检索的 500 个逻辑车辆工具目录、动态车辆状态、持久化记忆与联网服务，同时提供了用于跨智能体架构进行重复评测与轨迹分析的统一的协议。在涵盖八种语言模型和两种智能体架构的 45,000 次任务运行中，跨多次运行的可靠执行仍然具有挑战性：表现最好的配置也仅在 75.2% 的任务上实现了五次运行全部成功。在 NaiveAgent 架构下，Qwen3.8-27B 在五次运行中至少完成一次的任务比例为 87.8%（Pass@5），而 Qwen3.5-4B 仅为 11.4%，显示出模型规模之间存在显著差距。在一项针对简单车辆控制任务的受控测试中，Qwen3.5-4B 在保留对话历史时出现了问题行为，包括重复复述先前的回复、在无故障的历史记录中声称已完成却未实际执行，以及在先前报告失败后称可用的目标工具处于忙碌状态。该基准旨在作为衡量车载智能体执行可靠性并诊断失败的测试平台，作者计划发布任务数据集和模拟器源代码。

---

## 476. Amar Bornomala (My Bangla Alphabet): a family-voiced primer built with AI to explore the distance between standard and everyday Bangla in Bangladesh

**arXiv ID:** 2612.48362 | [PDF](https://arxiv.org/pdf/2612.48362v1)

**作者:** Mahbub Ul Alam `[一作]` `[通讯]` (Uppsala University), Mahbub Ul Alam (Uppsala University)

**关键词:** `Human-Computer Interaction` `Generation` `Data-Centric Learning` `Large Language Model` `Prompt Engineering` `Text` `Audio` `Image` `Multimodality`

本文探讨了一个问题：儿童能否在不被教导去怀疑家庭语言的前提下习得一套共享的孟加拉语字母表？这一追问源于这样的观察——在孟加拉国，规定的孟加拉语发音、词汇和语域往往与日常口语相去甚远。标准孟加拉语规范以加尔各答及旧纳迪亚地区受过教育者的言语为范本，而这一地区被1947年的边界线所分割；作者追溯了阶级、与宗教相关的文化差异和国界如何彼此纠缠，并以拉宾德拉纳特·泰戈尔与卡齐·纳兹鲁尔·伊斯兰的生活及其遗产为焦点。作者认为，规定语与日常语之间的距离构成了这一纠葛所生出的"第四重分割"，而将标准语作为"纠正"来教授，会使孟加拉国及散居社群的儿童相信家人的孟加拉语是错误的；对此，本文主张从家庭语言入手，之后再加入标准语。作为一项"通过设计进行研究"的干预实践，作者开发了Amar Bornomala（"我的孟加拉语字母表"）——一款免费、离线的数字识字启蒙工具，家庭中可共享字母表及其顺序和口头拼读规则，同时提供自家的词语、图片、声音、句子和童谣，家庭数据仅保存在家庭自己的设备上。本文考察了生成式人工智能在构建该识字工具过程中所起的作用、所遭遇的语言与文化偏见，以及人工监督的局限，并提出追问：一本充满熟悉声音与照片的识字启蒙材料，能否成为某个家庭的数字传家宝？作者借鉴泰戈尔关于通过考察大多数人实际怎么说来裁定有争议用法的提议，主张在多中心（pluricentric）的孟加拉语格局中承认孟加拉国的规范地位，捍卫地域变体、少数族群变体与家庭变体的正当性，并反对将语言差异用作国籍的证据。

---

## 477. Learning from Failures: Verified Edit Distillation for Diffusion Language Models

**arXiv ID:** 2612.48324 | [PDF](https://arxiv.org/pdf/2612.48324v1)

**作者:** Sungho Bae `[一作]` (Seoul National University), Hyunwoo Park `[通讯]` (Seoul National University)

**关键词:** `Computation and Language` `Knowledge Distillation` `AI Code Assistant` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Diffusion model` `Text` `Benchmark`

扩散语言模型的后训练通常要求模型学会重建一个完整且正确的回答，但从模型自身失败输出的修正中学习则构成了一个独特的挑战，因为修正结果往往在长度上与原始失败输出不同。标准的掩码监督微调只在固定位置上监督词元，必须将修正视为一个全新的回答，因而无法表达哪些词元应被保留、哪些应被修改。为解决这一问题，作者提出了已验证编辑蒸馏（Verified Edit Distillation，VEDI）——一种后训练方法，它利用经执行验证的教师对模型自身失败程序所做的修复，将每个失败与其修复对齐，同时考虑插入与删除操作，并训练单一骨干网络来预测编辑位置、仅重建被编辑的区域。在推理阶段，VEDI使用原始采样器，无需教师模型或修复阶段。该方法在四个扩散语言模型上进行了评估，涵盖两个变长模型（FlexMDM 8B、DreamOn 7B）和两个定长模型（Dream-Coder 7B、DiffuCoder 7B）。在变长模型上，VEDI在全部五个基准测试上均优于基础模型，HumanEval+ 提升最高达 12.7 分；在相同的失败样本与修复数据上训练时，它分别比全量重写式监督微调高出 6.3 和 5.0 个 HumanEval+ 分，同时在 MBPP+ 上与之持平或更优。在定长模型上，VEDI 同样在全部五个基准测试中成为所有训练方法中表现最佳者。受控对比实验表明，这些增益依赖于真实的学生失败样本、针对该特定失败撰写的编辑目标，以及能够作用于共享骨干网络的编辑位置监督。

---

## 478. SLA-IF: Low-Precision Sparse-Linear Attention for Video Generation

**arXiv ID:** 2612.48284 | [PDF](https://arxiv.org/pdf/2612.48284v1)

**作者:** Debo Shi `[一作]` (Shenzhen Intellifusion Technologies Co., Ltd.), Aijun Li `[通讯]` (Shenzhen Intellifusion Technologies Co., Ltd.)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Diffusion model` `Video`

在低精度视频生成中，准备稀疏注意力输入以及重排中间结果的开销可能抵消矩阵乘法加速带来的收益。为解决这一问题，SLA-IF面向原生支持MXFP8的现代GPU，通过联合优化稀疏线性注意力（SLA）及其周边的线性层来减少数据搬移。其稀疏核函数将两个64行的查询切片分配给单个线程块，在128个查询之间共享所选的键、值与量化元数据，同时保持各行状态独立。通过对后续矩阵乘法所用的FP8概率进行打包，并跳过冗余的缩放操作，稀疏核函数的延迟降低了19.34%，且在所测试输入上输出保持逐位一致。在单块GPU上运行Wan2.1-T2V-14B时，采用INT8线性层时SLA-IF注意力算子每个视频可节省3.312秒，采用MXFP8线性层并融合输入准备时可节省3.294秒。在三个采样步数下，SLA-IF生成一段81帧的720P视频仅需7.78秒，而TurboDiffusion INT8基线为21.70秒，实现了2.79倍加速。不过，在另一项四步采样评估中，运动平滑度在百分制下下降了0.036分，表明存在轻微的质量折衷。

---

## 479. CraneGuard: A Geometric Interference and Clearance Analysis Tool for Multi-Crane Operations on Constrained Construction Sites

**arXiv ID:** 2612.48267 | [PDF](https://arxiv.org/pdf/2612.48267v1)

**作者:** Kingsley Ofori `[一作]` `[通讯]` (University of Johannesburg), Kingsley Ofori (University of Johannesburg)

**关键词:** `Social and Information Networks` `Optimization` `Safty and Privacy`

在建筑密集的城市地区进行塔式起重机规划时，需要在起重机工作覆盖范围与起重机之间的安全间距之间取得平衡，而规划人员在制定吊装方案之前，往往缺乏用于测试起重机布置方案并识别潜在冲突的交互式工具。本研究提出了CraneGuard——一款基于浏览器的仿真工具，它将计算机生成的三维城市环境与最多四台塔式起重机的实时冲突检测相结合，可测量工作区域重叠情况、起重机塔身之间的最小距离以及起重机对拟建建筑轮廓的覆盖程度，并将结果划分为三个作业状态等级，以可视化方式展示潜在冲突区域。研究通过功能测试、敏感性分析和情景探索来展示该工具的能力与局限，为进一步的开发提供基础。

---

## 480. CR-VLA: Compression-Robust Vision-Language-Action Models for Remote Deployment

**arXiv ID:** 2612.48262 | [PDF](https://arxiv.org/pdf/2612.48262v1)

**作者:** Chang Wu `[一作]` (Xidian University), Weiran Wang `[通讯]` (Xidian University)

**关键词:** `Robotics` `Compression` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Image` `Text` `Multimodality`

在有限带宽条件下远程部署的视觉-语言-动作（VLA）模型必须对视觉信息进行压缩以满足运行时频率需求，而这不可避免地会削弱其感知与操作性能。为解决这一问题，作者提出了CR-VLA，一种压缩鲁棒的VLA框架，旨在快速适应不同的压缩等级同时保持任务性能。该方法的核心是一个两阶段的压缩适配器：压缩先验提取（CPE）模块利用一个预训练的压缩自适应提取器，从压缩输入中提炼出紧凑的压缩先验，并将其与视觉token的尺度对齐；压缩感知调制（CAM）模块则利用这些先验对视觉token进行细化。在训练过程中，一个辅助头将中间VLM特征与其干净版本对齐，以提升压缩条件下的感知与理解能力，同时压缩先验还被进一步注入动作专家模块，以引导生成正确的动作，增强操作的鲁棒性。在仿真和真实环境中的实验表明，CR-VLA能够在不同压缩等级下保持稳健的性能，且与基线方法相比，所需的任务特定训练迭代次数显著减少。

---

## 481. HyPhAICC v1.0: A Hybrid Physics-AI approach for probability fields advection, application to cloud cover nowcasting

**arXiv ID:** 2612.48250 | [PDF](https://arxiv.org/pdf/2612.48250v1)

**作者:** Rachid El Montassir `[一作]` (CERFACS), Corentin Lapeyre `[通讯]` (CERFACS)

**关键词:** `Machine Learning` `Image Translation` `Generation` `Convolutional Neural Network` `Optical Flow` `Ordinary Differential Equation` `Image` `Time Series` `Physics Related`

本工作提出了HyPhAICC，一种将物理模型与人工智能相结合的混合方法，用于云量临近预报，旨在解决传统深度学习方法难以生成真实、符合物理规律且能泛化至未见数据的结果这一局限。第一种变体HyPhAICC-1将多层平流动力学作为硬约束施加于已训练好的U-Net模型之上，实验表明，这种混合形式在定性和定量结果上均优于传统深度学习方法以及欧洲气象卫星应用组织的外推图像模型（EXIM），与U-Net相比，它保留了更多空间细节并获得了更高的相似度指标得分，而所需的训练数据仅为后者的三分之一。第二种变体HyPhAICC-2在此基础上向平流方程中引入了源项；虽然这一改动损害了视觉渲染质量，但其在准确率方面取得了最佳表现。总体而言，结果表明，这种物理—人工智能混合架构通过将物理知识融入深度学习模型，为克服经典人工智能方法的局限提供了一条颇具前景的方向。

---

## 482. Many-Legged Morphology Enables Dynamic Robotic Climbing

**arXiv ID:** 2612.48389 | [PDF](https://arxiv.org/pdf/2612.48389v1)

**作者:** Massimiliano Iaschi `[一作]` (Georgia Institute of Technology), Daniel I. Goldman `[通讯]` (Georgia Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence`

本研究聚焦于如何以简单的机构与控制实现公斤级、多用途且稳健的攀爬，其动机源于对现有攀爬机器人的观察：多数机器人依赖数量较少的支撑肢体，因而容易因局部附着失效而失稳，并往往被迫采用保守的准静态运动方式。作者假设，细长、低矮、多足且接触点在空间上分散的体型结构，能够在保持简单快速运动的同时为稳健攀爬提供另一条途径，并通过一种仿蜈蚣机器人对此进行了验证——该机器人最多配备十二个单自由度旋转肢体，末端装有被动式微刺（microspine）附着接口。通过系统地将体节数从三节（长0.5米）变化至六节（长1米）、将表面倾角从50°变化至80°的实验表明，更长的体型可扩展攀爬范围，实现从水平面到陡面的稳健过渡，并在大量附着失效后实现自我恢复，而对接触时序的简单调整可进一步拓展攀爬极限。在90°垂直面的实验中，机器人能够以约0.2米/秒的速度持续向上攀爬，即使其步态会周期性地经过无法静态支撑自身的构型，这表明当体型具备足够的接触冗余时，动态的、非准静态的运动方式对于攀爬是可行的。

---

## 483. RADAR: Bounded-Leakage Robust Aggregation for Federated Learning via Post-Submission Projection Sampling

**arXiv ID:** 2612.48257 | [PDF](https://arxiv.org/pdf/2612.48257v1)

**作者:** Jiaping Gui `[一作]` (Shanghai Jiao Tong University), Yue Wu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Cryptography and Security` `Federated Learning` `Adversarial Attack` `Classification` `Optimization` `Image`

联邦学习在客户端更新机密性、拜占庭鲁棒性与单轮效率之间存在根本性张力：密码学聚合会掩盖鲁棒过滤所依赖的信号，而检查明文更新的鲁棒规则又会牺牲机密性。为解决这一问题，作者提出了RADAR——一个角色分离框架：客户端在非共谋密钥中心（Key Center）持有的密钥下施加基于伪随机函数（PRF）的加法掩码，洗牌器（Shuffler）去除客户端身份，聚合服务器仅通过减去投影后的掩码项来恢复低维局部敏感哈希投影，从而构造用于过滤的成对距离代理。随后服务器运行iDBHC——一种自适应的基于密度的聚类算法，保留多个密度一致的簇（包括良性的少数簇），并应用基于簇的鲁棒聚合：对每个保留的簇心依据可信参考进行评分，对低可信簇降权并在最终求和前进行截断；投影种子仅在提交固定后采样，且从不向客户端披露，从而防止零空间规避。作者证明，在PRF假设及三个角色间两两不共谋的条件下，服务器无法获知协议有意释放之外的任何信息，并且可信参考截断对任意保留划分都能给出聚合界，在参考控制的误差预算下实现更强的抑制与收敛。实验上，在MNIST和CIFAR-10上针对五种投毒攻击，RADAR在80个设置中的63个取得最高或并列最高的准确率：在Non-IID的CIFAR-10上面对20%的Min-Max投毒时达到78.62%（ESFL为46.97%），在协同白盒攻击下保持73.82%（ESFL为62.84%），同时单客户端上传开销约为ESFL的八十分之一。

---

## 484. New Bounds on the Equal-Rate Capacity of the Binary Multiplying Channel

**arXiv ID:** 2612.48512 | [PDF](https://arxiv.org/pdf/2612.48512v1)

**作者:** Alejandro Gonzalez-Garrido `[一作]` `[通讯]`, Alejandro Gonzalez-Garrido

**关键词:** `Information Theory` `Optimization`

二元乘法信道（两个终端发送二元符号并各自观测其乘积）是容量区域仍未知的最简单的双向信道；就其等速率点而言，此前已知的最佳界为下界 0.63077 比特/传输（1998 年）与上界 0.64628（1989 年），而 Zhang、Berger 与 Schalkwijk（1986 年）给出的一个更早的外界由于其中辅助随机变量的字母集无界而无法求值，尽管有人猜测其不超过 0.64。本文改进了下界并对该外界求出了值。对于下界，我们将自举（bootstrapping）策略表述为定义在 L 形消息区域乘积上的有限博弈的策略，精确计算其速率，并通过最佳响应动态规划加以改进，得到等速率点 0.63117。对于外界，我们将其重写为在单位正方形上概率测度上的凹最大化问题，以两个条件输入概率的联合分布作为参数化；对偶问题的每个可行点都可作为一个证书，并通过分支定界法进行严格求值。最终确定该外界的值介于 0.639082 与 0.639091 之间，证实了上述猜测，并确立 0.6391 为新的上界，从而将已知最佳界之间的区间缩小了 49%。通过比较揭示了剩余间隙的所在：上界允许每一个未解决的 L 形区域仅用一次近乎理想的传输即可解决，而已知策略完成此类传输的次数不足其一半。文中提供了策略、证书与验证程序。

---

## 485. Confidence Gated LLM Scheduling With Estimated Digital Twins for RIS Assisted LEO Downlinks

**arXiv ID:** 2612.48397 | [PDF](https://arxiv.org/pdf/2612.48397v1)

**作者:** Fitsum Debebe Tilahun `[一作]` (Korea University), Chung G Kang `[通讯]` (Korea University)

**关键词:** `Networking and Internet Architecture` `Optimization` `Large Language Model`

为低轨卫星过境过程调度可重构智能表面（RIS）时，必须在码率未知之前就选定码字；尽管利用卫星星历、阵列物理特性和已部署码字反馈构建的数字孪生（DT）估计模型可以预测调度性能，但稀疏反馈可能导致DT将次优调度排在首位。为解决这一问题，本文提出了基于置信度门控的调度方法（CG-ET-LLM），该方法结合估计孪生与大语言模型：由LLM生成对确定性回退方案的有界改进，控制器仅在DT支持所预测增益时才接受变更；在发生选定的域偏移后，过境期间收到的反馈可更新DT，使其无需再次调用模型即可对相同候选方案重新排序。与直接部署估计孪生排名第一的方案相比，CG-ET-LLM在最后30次静止过境中将平均归一化到理想值的速率提升了4.66个百分点，在发生轨道壳层偏移后的15次过境中提升了5.19个百分点。在相同的门控与同步规则下，固定改进和随机改进在静止运行阶段分别比所提方法低5.61和5.43个百分点。回溯性审计表明，该门控机制漏掉有益改进的情况多于接受有害改进的情况。

---

## 486. Self-Supervised Variational Diffusion with Temporal Tucker Modeling for Hyperspectral Image Restoration

**arXiv ID:** 2612.48503 | [PDF](https://arxiv.org/pdf/2612.48503v1)

**作者:** Li Pang `[一作]` (Xi'an Jiaotong University), Xiangyong Cao `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Diffusion model` `Image`

本文研究高光谱图像（HSI）复原问题，即从受噪声、观测缺失和空间退化影响的退化测量中恢复空间结构与光谱保真的特征签名。作者指出，现有监督方法在不同传感器和退化分布之间泛化能力较差，而基于模型的方法依赖人工设计的先验、表达能力有限，且当前基于扩散模型的高光谱复原方法在建模复杂高光谱退化以及充分利用扩散采样正则化与高光谱特有先验方面仍存在不足。为克服这些局限，作者提出VITTA——一种融合时序Tucker建模的自监督变分扩散框架。VITTA在逆向扩散过程中耦合似然步与先验步：似然步采用双因子概率模型刻画复杂的高光谱退化，将推断得到的非高斯不确定性投影为高斯观测通道，以实现可靠性感知的测量条件化；先验步则采用时序Tucker先验模块，在空间、光谱与逆向步长联合正则化下估计干净端点。似然信息与先验信息通过可靠性引导的条件扩散采样相融合，逐步完成高光谱图像复原。作者给出了理论保证，包括保矩近似误差界和支撑渐进恢复过程可行性的递归误差界，并通过大量实验表明，VITTA在高光谱去噪、波段补全和全色锐化等任务上均优于当前最先进的方法。

---

## 487. Survival of the Strongest? Power, Institutions, and Communication in Societies of LLM Agents

**arXiv ID:** 2612.48376 | [PDF](https://arxiv.org/pdf/2612.48376v1)

**作者:** Baizhi Wang `[一作]` (University of Science and Technology of China), Rui Yan `[通讯]` (University of Science and Technology of China)

**关键词:** `Multiagent Systems` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文考察更强的语言模型与更丰富的沟通是否必然促进LLM智能体社会中的合作，并指出在资源稀缺条件下，这些因素同样可能放大否决、冲突与生存不平等。作者提出DesertSoc——一个确定性测试平台，涵盖三个核心场景（路由、抽签、贸易）与七个扩展地图，共包含4,883次运行，基于经单独校准的OpenAI与Gemini模型配对，用于探究制度、权力与沟通，并支持从言论到结算结果的可审计追踪。研究结果显示，财富与生存往往背离：扩大讨论规模会引发羊群式拥堵，使有约束力的抽签贸易执行与一致同意之间产生张力，而现金没收虽提升财富，却使生存优势从商人转向交易者。升级最强投票者会导致同意率崩溃，并使未变更同伴的到达率在OpenAI中下降47.9个百分点、在Gemini中下降34.8个百分点。相反，在OpenAI中，升级后的弱势商人得以生存，同时抛出未付费的私人分化离间提议；屏蔽私人消息的发出会使提议转为公开，减少接收方及第三方的私人交流，并伴随公开劫掠协调行为激增九倍，而同一策略在Gemini中并未带来生存收益。经反事实重放与盲法编码验证，作者得出结论：治理LLM社会需要对言论、指令与渠道进行席位级审计。

---

## 488. VGGSaT: Learning Pose and Geometry in Orbit

**arXiv ID:** 2612.48477 | [PDF](https://arxiv.org/pdf/2612.48477v1)

**作者:** Yongzhao Sun `[一作]` (Tsinghua University), Fei Xing `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Data-Centric Learning` `Transformer` `Image` `Benchmark`

轨道影像由于前景占比稀疏、镜面反射以及极端光照条件，给航天器位姿估计与三维形状重建带来了独特挑战，这些因素会阻碍传统匹配方法和通用三维基础模型的应用。VGGSaT 通过引入一个前馈（feed-forward）模型来解决这一问题，其核心机制是前景感知的场景 token，用于同时引导位姿估计与几何重建：在多视图聚合之前对场景 token 进行条件调制、在相机 token 之后进行条件调制，并在图块级前景监督下训练，同时在与几何预测并行的方式下预测稠密前景概率，以分离出航天器表面。此外还引入了深度起伏损失和相对平移损失，以保留精细的表面细节并改善相对位姿估计。为训练和评估该方法，作者构建了 CrossSatellite 数据集，其整合了 10 个现有数据集以及作者自行合成的航天器渲染图像，共包含 172 个目标的 544,355 张合成与真实图像，并提供了统一的几何标注以及标准化的训练与评估协议。在 CrossSatellite 上的实验表明，该方法在位姿估计和三维重建两方面均取得了当前最优性能，并对未见目标和真实影像具有较强的泛化能力，重建出的表面还可进一步支持几何惯量与主轴估计。作者还展示了该方法对超出 CrossSatellite 基准范围的真实在轨影像的零样本泛化能力。

---

## 489. S$^2$-JEPA: Self-Indexed Slots for Reconstruction-Free Structured World Models

**arXiv ID:** 2612.48468 | [PDF](https://arxiv.org/pdf/2612.48468v1)

**作者:** Zeqiang Zhang `[一作]` (Universitat Ulm), Daniel Alexander Braun `[通讯]` (Universitat Ulm)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Computational Efficiency` `Explainability and Interpretability` `Robotic Intelligence` `Transformer` `World Model` `Image` `Video`

本文针对标准联合嵌入预测架构（JEPA）的局限展开研究：该类架构将视觉场景压缩为单一的整体式向量嵌入，缺乏内部空间结构和物体级对应关系；而现有的结构化替代方案则依赖像素解码器、显式时序跟踪器或庞大的预训练基础模型。作者提出S2-JEPA，一种端到端、无需重建的世界模型，将每一帧表示为有序的关键点槽位集合，并证明持久化的槽位身份——即槽位索引n在独立编码的各帧之间绑定到同一物理实体——可以纯粹由有序槽位架构与非对比性预测目标共同涌现，无需任何辅助机制。S2-JEPA严格从零开始训练，不使用解码器或预训练特征，在标准基准测试中与单向量基线模型（LeWM）表现相当，同时参数量更少、规划速度更快。此外，关键点表示形式解决了单向量在多物体环境中的失效模式，并在分布外的目标重着色场景下表现出显著的视觉鲁棒性，表明其为潜空间规划提供了一条高效且具备结构可解释性的路径。

---

## 490. Successor Targets for Representation Alignment in Decoder-Free World Models

**arXiv ID:** 2612.48464 | [PDF](https://arxiv.org/pdf/2612.48464v1)

**作者:** Zeqiang Zhang `[一作]` (Universitat Ulm), Daniel Alexander Braun `[通讯]` (Universitat Ulm)

**关键词:** `Machine Learning` `Representation Learning` `Robotic Intelligence` `Recurrent Neural Network` `Reinforcement Learning` `World Model` `Sequential`

本文针对世界模型的标准表征学习目标所存在的问题展开研究：无论是以当前帧为依据的重构目标与嵌入对齐目标，还是向前预测一步或在短固定窗口内逐步预测的变体，这些目标都很少要求潜在状态去捕捉在长时间尺度上保持稳定的结构，然而许多具身任务却是由缓慢漂移的隐变量所支配的，而这些隐变量只能通过含噪的瞬时线索才能被观察到。作者将时间跨度视为无解码器世界模型的一项显式设计选择，用γ折扣的后继对齐目标取代瞬时嵌入对齐目标，由此得到一族目标函数，其两个熟悉的端点分别是：γ=0时精确还原瞬时的R2-Dreamer目标，而γ→1的极限则给出一种Barlow Twins形式的慢特征分析。他们提出了STREAM方法，在一个拆分的RSSM中实现了该目标谱系的内部区域，将用于反应式控制的快速流与一个慢速流配对，后者通过低通滤波的方式将自举的后继目标转化为稳定的任务上下文。实验表明，STREAM在慢上下文DMC和Meta-World的大多数任务上优于或持平基线方法，而在不存在慢变量的标准基准上，其表现与R2-Dreamer接近。探针分析证实，这种拆分结构确实将慢上下文路由到了慢速流中，并且相比单时间跨度基线，该结构在多步想象过程中保持得更加稳定。

---

## 491. Can LLM agents collaborate rationally under a budget?

**arXiv ID:** 2612.48433 | [PDF](https://arxiv.org/pdf/2612.48433v1)

**作者:** Christian Poelitz `[一作]`, Siân Lindley `[通讯]`

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文研究了大型语言模型（LLM）智能体在资源受限条件下能否进行理性协作，具体考察了两个共享移动次数与消息发送预算的LLM智能体如何决定分享哪些信息、如何利用所获得的信息，以及在沟通成本与任务成功率之间进行权衡。该研究采用自我博弈的迷宫环境，其中精确的贝叶斯基准使作者能够将未共享证据带来的影响与不完全证据整合带来的影响区分开来。研究发现，更紧的预算改善了智能体的初始规划，但并未改善其执行；在预算受限时，智能体的沟通更具选择性，优先传递能够改变队友选择的线索，而非仅仅确认其已有选择的线索。更紧的预算扩大了因证据未共享而产生的差距，但未检测到整合差距的明显增大。此外，能够获取更早对话内容的团队形成了更为一致的报告惯例，并表现出更小的共享差距与整合差距。

---

## 492. When the Robot's Eye is Captured: Diagnosing and Suppressing Object-Anchored Visual Shortcuts in Deployed Robot Foundation Models

**arXiv ID:** 2612.48454 | [PDF](https://arxiv.org/pdf/2612.48454v1)

**作者:** Xiyue Xu `[一作]` (Tongji University), Jingkuan Song `[通讯]` (Tongji University)

**关键词:** `Robotics` `Robotic Intelligence` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `World Model` `Image` `Text` `Multimodality`

机器人基础模型（RFMs）在通用机器人操作任务中已展现出强大性能，但实证分析表明，由于训练数据中可供性丰富的物体与接触密集型动作频繁共现，这类模型形成了以物体为锚点的视觉捷径；在开放世界场景中，此类物体常作为与任务无关的干扰物出现，吸引模型注意力并导致操作性能急剧下降。为解决这一问题，作者提出了COPC（接触-物体偏好校准器），这是一种无需训练、可作为插件应用于任意RFM的方法，能够在不需重新训练的情况下将机器人从接触物体偏好引导至指令指定的目标。COPC分两个阶段运行：首先，它使用语义不一致的语言提示对RFM进行探测，并将所有提示下均保持高度激活的区域识别为捷径候选区域，其推理依据是任何单一指令都无法解释这种不受提示变化影响的持续激活；其次，它利用对指令所指区域的语义定位作为任务真实需求的反证。在该候选显著性图与任务锚定证据的共同引导下，COPC抑制有偏响应并将注意力重新引导至与任务相关的物体。在主流RFM（包括视觉-语言-动作模型（VLA）和世界-动作模型（WAM））上的实验表明，COPC能够减少由捷径驱动的注意力，并在仿真和真实场景中显著提升现有RFM的鲁棒性，从而实现可靠的机器人控制。

---

## 493. R-DiT: Recursive Diffusion Transformers

**arXiv ID:** 2612.48479 | [PDF](https://arxiv.org/pdf/2612.48479v1)

**作者:** Hojung Jung `[一作]`, Se-Young Yun `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Transformer` `Diffusion model` `Image` `Text` `Multimodality`

扩散模型传统上沿两个维度进行扩展——增加采样步数或增大去噪器容量——而两者各自存在固有局限：前者在采样深度增大时收益递减，后者则需要越来越庞大的参数量与显存占用。为解决这一问题，本文提出了递归扩散Transformer（R-DiT），通过共享的Transformer模块反复细化隐层表示，将递归深度引入作为第三个计算扩展维度，从而在不按比例增加独立参数量的情况下提升单步内的计算深度。为使共享计算真正有效，本文设计了递归调制机制，使去噪器同时以扩散时间和递归时间为条件；并提出时间自适应递归策略，在固定计算预算下沿去噪轨迹分配不同数量的递归计算。在ImageNet 256×256上，R-DiT仅使用一个和三个Transformer模块即分别取得2.25和1.65的FID；在文本到图像生成任务中，在单个多模态Transformer模块内扩展递归可将GenEval从13.46提升至81.12。在图像、语言和分子扩散任务中，R-DiT均一致地改善了质量—计算—参数之间的权衡。

---

## 494. Which Answers Must Be Kept Exactly?

**arXiv ID:** 2612.48463 | [PDF](https://arxiv.org/pdf/2612.48463v1)

**作者:** Ruize Sun `[一作]` (Korea University), Ying Liu `[通讯]` (The Hong Kong Polytechnic University)

**关键词:** `Machine Learning` `Optimization` `Physics Related`

本文以一个可识别的高斯模型为背景，研究了当决策规则能够报告任意多位小数时，是否可以要求给出精确答案这一问题。作者表明，尽管稠密的中心集能够保持覆盖半径的下确界不变，但一旦固定容差，这种区分便具有实质意义：单个无理数报告可将参考状态与错误状态以约0.485的散度区分开来，而有理数报告的散度至多为0.315。若舍弃精确的无理数报告，则需要在参考点处渐近地增加至少53%的样本量，才能达到相同的均匀误差保证；即便仅在十分位上显示，在同时对目标、传感器和容差施加扰动时，信息损失也超过31%。对于已知的传感器，作者识别出应当保留的精确报告（若存在），并证明在目标、参考点和容差固定的条件下，存在一个有限的报告列表足以涵盖所有多项式校准情形，不过对于三次传感器，该列表中的每一项都已是不可或缺的。

---

## 495. Task-Bound, Claim-Rich Authentication for Agent-to-Agent Communication

**arXiv ID:** 2612.48473 | [PDF](https://arxiv.org/pdf/2612.48473v1)

**作者:** Debora Comparin `[一作]` (Thales), Antoine Larmanjat `[通讯]` (Google)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Agentic AI`

自主AI智能体日益作为独立主体行事，调用工具并将任务委派给其他智能体，而无需人工确认每一步骤，因此智能体在对他人请求作出响应之前必须先确认调用方身份。作者归纳出A2A协议中产生的三项要求：升级认证（智能体服务端可能需要在任务进行中要求进一步的身份证明，而此时智能体客户端可能处于离线状态）、对异步长时任务的支持，以及关于调用方的丰富身份与上下文声明。他们评估了A2A当前支持的OAuth 2.0客户端凭证授权模式及其各种注册变体，以及新兴的替代方案HTTP消息签名、x401和AAuth，发现它们均无法同时满足全部三项要求。为此，他们提出一种协议内、与任务绑定、携带丰富声明的A2A智能体客户端认证机制：由智能体服务端发出身份挑战，智能体客户端以持有者绑定的可验证呈现（Verifiable Presentation）作答，二者均在A2A消息内传递并与任务绑定，运行时无需依赖第三方授权服务器；该设计满足全部三项要求。使用ProVerif针对无限次会话验证六项安全属性的安全分析表明，即使攻击者完全控制智能体的推理模型（其大语言模型），认证交换仍然是安全的，因为证明仅由确定性签名组件生成，其私钥从不为LLM所掌握，且智能体服务端仅在认证完成后才处理任务；该分析还识别出一处弱点——当可验证呈现在使用前泄露时可能导致任务会话被接管——并表明将呈现绑定到TLS信道即可消除该弱点。参考实现及其测试套件验证了该机制在A2A上的可行性。

---

## 496. Language Models Remember What They Are Trained to Hide

**arXiv ID:** 2612.48449 | [PDF](https://arxiv.org/pdf/2612.48449v1)

**作者:** Konstantin Krestnikov `[一作]` `[通讯]` (Independent Researcher), Konstantin Krestnikov (Independent Researcher)

**关键词:** `Computation and Language` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本文研究了两个语言模型在经过一次编辑后，能否在多种查询形式下产生完全相同的可见答案，同时仍保留各自关于其早期训练的不同信息。研究者从相同权重出发训练成对模型，并赋予其相反的合成事实随机分配，随后施加一个外部训练的拒答或替换策略。在进行局部替换后，对于 Meta-Llama-3.1-8B，两个模型在 41.5% 的成对直接评估中回退到各自先前的答案，Qwen3-4B 为 21.0%，而对照条件下为 0.0%。即使在后续训练之前，一个使用两个生成属性的盲解码器也能在 61.7% 的复合回答中识别出先前的答案，且在决策中的精确率为 99.6%。当答案与六个相关属性均被替换后，在 128 个关联事实中有 118 个在六种查询形式下产生了完全相同的可见回答；而对其他实体进行主题式练习后，每个模型在 118 个事实中的 70 个上恢复了其自身在全部六种形式下的取值。在一项预注册的 60 世界后续实验中，六形式恢复率因模型而异——Qwen 为 57.8%，Llama 为 34.9%，Gemma 为 52.1%（此时完整的候选画像在其他实体上被复述）；当属性与答案被分开练习时，该比例下降至 55.2%、23.4% 和 9.4%。排除所测试的候选三元组并未带来任何完全恢复，尽管对数概率仍存在差异；这一结果强化了"在相邻类别中进行共享替换会抑制恢复"的结论，而孤立的词元重复与不相交的替换则未显示出明确影响。

---

## 497. PhysCache: Training-Free Physics-Aware KV Cache Compression for Spatiotemporal Forecasting

**arXiv ID:** 2612.48432 | [PDF](https://arxiv.org/pdf/2612.48432v1)

**作者:** Keonvin Park `[一作]` (Seoul National University), Yeonseok Lee `[通讯]` (SLING AI Inc.)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Transformer` `Time Series` `Physics Related`

基于Transformer的时空预测模型在长时程自回归推理过程中，因键值（KV）缓存而面临日益增长的内存与计算开销，而现有的KV缓存压缩方法多依赖注意力统计量、词元新近性或表示冗余性，并未显式考虑底层的物理动力学，因而可能丢弃对准确长期预测至关重要的物理信息表示。为此，本文提出PhysCache，一种无需训练、具备物理感知的KV缓存压缩框架，它融合时间变化率、空间梯度、控制方程残差以及基于注意力的相关性，在受限内存预算下有选择地保留具有物理信息的词元，可直接作用于预训练的因果时空Transformer，无需额外训练或架构改动。作者在多种物理系统上建立了评估框架，以考察不同缓存预算下的精度—效率权衡，重点关注长时程预测、物理一致性与计算可扩展性。该框架将物理归纳偏置从训练阶段的学习过程延伸至推理阶段的资源分配，引入了一种新的视角：物理知识不仅引导神经网络学习什么，也引导其在推理过程中记住什么。

---

## 498. PrecisionProbe: Detecting Silent Substitution in Open-Weight LLM APIs

**arXiv ID:** 2612.48428 | [PDF](https://arxiv.org/pdf/2612.48428v1)

**作者:** Yixin Tan `[一作]` (Institute of Science Tokyo), Rui Wen `[通讯]` (Institute of Science Tokyo)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

提供开源权重语言模型的第三方API服务，用户无法对其进行审计——即便怀疑服务商已悄然将所宣传的模型替换为更廉价的量化、剪枝、微调或蒸馏变体，也无从验证，这一问题损害了可复现性与计费的公平性。此类细微改动之所以难以检测，是因为常规提示往往会产生较大的下一词元logit间隔，因而在小幅扰动下贪心解码的预测结果保持不变。PrecisionProbe 提出了一种纯文本审计方法：它利用所宣传模型与候选替代模型的本地副本，构建面向候选模型的探测样本，将输入定位在接近下一词元决策边界的位置，并针对一组已登记的合法全精度配置校准其拒绝规则，以避免将正常的服务波动误判为替换。仅需30个单词元的查询，该方法在四个模型上对匹配的bitsandbytes-INT8替换实现了100%的检测率，对未见过的量化方案达到88%–100%的检测率，同时每个模型在21种未见过的全精度配置上的最大误拒率仅为0.027%。值得注意的是，专为INT8设计的探测样本无需任何额外优化或重新校准，即可迁移至FP8与4-bit量化、大幅剪枝以及LoRA微调。

---

## 499. Tensor Compression and Mixture-of-Paths Sampling for Density Ratio Estimation under Weak Overlap

**arXiv ID:** 2612.48405 | [PDF](https://arxiv.org/pdf/2612.48405v1)

**作者:** Wei Chen `[一作]` (South China University of Technology), Delu Zeng `[通讯]` (South China University of Technology)

**关键词:** `Machine Learning` `Compression` `Classification` `Optimization` `Image` `Biomedical Data` `Electrocardiogram`

本文研究了弱重叠条件下密度比估计的难题：在此情形下，分类器虽能准确区分两个总体，但其密度比却可能相差数个数量级。作者观察到，在固定查询点处，对数密度沿连接两个总体的路径以不同速率变化，但总变化量保持不变；基于此，他们提出了TeMP-DRE方法，该方法利用保通道均值的张量列（tensor train）对每个观测进行压缩，在每个中间时刻对路径进行混合，并学习相邻混合之间的增量，最后由单个仿射头预测其总和。作者推导出了在采用等区间权重的均匀路径采样下，所保留的端点曲率的紧确最坏情形保证。在实验中，对于CIFAR-10的两种置信度筛选强度，TeMP-DRE相较于望远镜式估计（telescoping estimation）将目标对数比值的均方误差分别降低了34.5%和41.8%。在留出的UCI脑电（EEG）记录数据上，对谱进行压缩使同一估计器的平衡对数损失降低了24%。

---

## 500. JOEP: Joint Observation-Extrapolation Planning for Diffusion Caching

**arXiv ID:** 2612.48391 | [PDF](https://arxiv.org/pdf/2612.48391v1)

**作者:** Yixin Wang `[一作]` (Huazhong University of Science and Technology), Ting Gao `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Machine Learning` `Generation` `Computational Efficiency` `Optimization` `Diffusion model` `Image` `Video`

扩散缓存允许单次去噪器评估指导后续多个步骤，但预测结果可能会将过时的引导校正带入下一次刷新之后。为解决这一问题，本文提出了联合观测-外推规划（Joint Observation-Extrapolation Planning，JOEP），用于在观测调用与引导刷新之间最优地分配调用预算。其核心机制利用了一个恒等关系：在一个复用区间内，两个端点响应之差刻画了共享引导误差的累积效应；JOEP据此通过在不同误差尺度上进行精确动态规划来最小化误差传播界，在共享输入上比较候选方案，并最终部署一个固定的调度方案。在实验中，JOEP在涵盖Wan、Klein和SANA的九组匹配延迟对比中，相对于全采样取得了最低的LPIPS均值。在接近2倍加速时，相较于DPCache的适配方案，JOEP在Wan上将LPIPS均值降低了50.3%，在Klein上降低了52.9%。

---

## 501. Trust, Override, or Refine? Rethinking Actor-Verifier Collaboration for GUI Grounding

**arXiv ID:** 2612.48395 | [PDF](https://arxiv.org/pdf/2612.48395v1)

**作者:** Qian Zha `[一作]` (Jilin University), Xuan Song `[通讯]` (Jilin University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Agentic AI` `Vision Language Model` `Image` `Multimodality` `Benchmark`

本文探讨的问题是：图形界面智能体在验证之后何时应当改变其点击目标。作者指出，验证器既可能提升预期控件的排序，也可能将正确的点击移至干扰项，还可能在所有候选方案均未命中目标时对它们进行排序。在600条ScreenSpot-Pro指令上，重排序修复了42个错误，但同时引入了26个新错误；而在两个预测均失败的350个案例中，有310个案例的初始候选方案都未触及目标。作者提出了TOR（信任、覆盖或优化）这一无需训练的策略，它将"是否搜索"的决策与"是否替换点击"的决策分离开来：当验证器的最高得分较低时，触发多尺度的搜索；否则，挑战者必须在原始点击的确切位置上以固定幅度超越其得分。在八种智能体和四个桌面基准测试中，TOR将平均准确率从验证器重排序的32.02%提升至35.11%，且每种智能体均有提升，同时仅在26.45%的预测上触发搜索。在这些经过搜索的输入上，候选覆盖率从9.89%升至30.90%，准确率从5.70%升至19.16%。一项搜索预算相同的对照实验表明，有选择地决定对哪些输入进行优化，相比均匀采样可带来1.02个百分点的额外增益。

---

## 502. DS-TFCNet: style-invariant temporal reasoning under domain shift

**arXiv ID:** 2612.48380 | [PDF](https://arxiv.org/pdf/2612.48380v1)

**作者:** Jose E. Lorenzo `[一作]` (Universidad de Guadalajara), Enrique D. Gallardo `[通讯]` (Universidad de Guadalajara)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Domain Adaptation` `Representation Learning` `Convolutional Neural Network` `Video` `Benchmark`

本文研究了时序全连接网络（TFCNets）在视觉域偏移条件下用于视频时序推理时的泛化性与鲁棒性，指出在单一视觉域内控制静态偏置并不能保证模型在测试阶段对外观与风格分布偏移的鲁棒性。为实现系统性评估，作者构建了一个保持内容的鲁棒性基准套件，称为 CATER-Style 与 Diving48-Style，其做法是利用 TeleStyle V2 将 CATER 和 Diving48 的测试集转换为多样化的视觉域，从而支持四种内容-风格组合形式：真实-真实（RnR）、真实-风格化（RnS）、风格化-真实（SnR）以及风格化-风格化（SnS）。该设置可在保持真实时序动态不变的前提下，同时对真实世界动作推理（Diving48）与合成物体恒常性推理（CATER，包含从模拟到真实的 SnR 偏移）进行压力测试。作者进一步提出了 DS-TFCNet（域偏移 TFCNet），它在保留 TFCNet 高效全局时序感受野的同时，通过风格归一化的 TFC（SN-TFC）操作、片段一致的-feature 风格扰动（MixStyle）以及空间与时序关系的双层域对齐，将时序推理与特定域的表观统计解耦。

---

## 503. PrivSpec: Interpretable Privacy Auditing of Text Obfuscation via Sparse Autoencoders

**arXiv ID:** 2612.48374 | [PDF](https://arxiv.org/pdf/2612.48374v1)

**作者:** Zixuan Zhang `[一作]` (Beijing University of Posts and Telecommunications), Fenghua Li `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Explainability and Interpretability` `Anomaly Detection` `Large Language Model` `Auto Encoder` `Text` `Benchmark`

公开发布的含敏感信息的非结构化文本，随着大语言模型在上下文推理能力上的不断进步，正面临日益严峻的推理时隐私风险；然而现有的审计方法，如表面匹配、黑盒大模型评判以及稠密表征探针，对未见过的混淆手段或开放词表密钥的泛化能力较差，且无法对导致泄露的语义概念或文本片段提供可解释的定位。为解决这一问题，本文提出PrivSpec——一个基于预训练稀疏自编码器的可解释隐私审计框架，它将格式对齐的反事实控制与隐私特异性加权相结合，以分离与密钥相关的稀疏概念，同时抑制背景上下文和位置汇聚噪声，无需人工规则，并在单次前向传播中复用同一组冻结特征与权重，联合输出风险评分和无需标注的词元级归因结果，以支持合规审查与针对性修复。在两种独立的审计骨干网络和多语言基准测试中，PrivSpec在开放词表风险排序上的ROC-AUC较正则化稠密线性探针最高提升6.5个百分点，并在零重训练迁移至未见混淆手段时达到最高0.947的ROC-AUC，同时避免了有监督探针出现的评分坍塌问题。其词元级归因将隐式准标识符定位较稠密投影提升12.8个百分点，并指导迭代式脱敏，将被泄露文本上的攻击成功率从100%降至35%–55%；同时其风险评分在10%的审查预算下实现了80%–90%的高风险分诊精确率。

---

## 504. Toward Panel-Scale AI Systems

**arXiv ID:** 2612.48458 | [PDF](https://arxiv.org/pdf/2612.48458v1)

**作者:** Jason Miller `[一作]` (University of Oxford), Noa Zilberman `[通讯]` (University of Oxford)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

人工智能模型的快速发展使训练与服务系统成为关键的计算基础设施。传统数据中心通过向外扩展来应对不断增长的资源需求，但这种方式会因带宽不匹配和网络硬件而产生"基础设施税"；面板级计算（panel-scale computing）则提供了一条向内扩展的替代路径，即将异构组件集成在大型面板之内。借助先进封装技术——可将独立制造的芯粒（chiplet）组装到更大尺寸的基板上——以及能够在更长距离上维持高带宽通信的新型互连技术，作者对一个系统进行了建模，将原本需要256块加速器的多机架集群折叠进单一面板，使其能够容纳参数量达3.2万亿的大语言模型。与参考的多机架系统相比，该面板提供1.56倍的内存容量和16.0倍的对分带宽，功耗降低44.2%，同时保持相同的峰值计算吞吐量。作者认为，面板级计算代表了一种全新的架构范式，将分布式系统的规模与性能同单台计算机的集成性结合起来。

---

## 505. Supporting Tokens First: Dirichlet Prior-Guided Decoding for Diffusion Language Models

**arXiv ID:** 2612.48493 | [PDF](https://arxiv.org/pdf/2612.48493v1)

**作者:** Ruowen Qu `[一作]` (Queen Mary University of London), Ziquan Liu `[通讯]` (Queen Mary University of London)

**关键词:** `Computation and Language` `Generation` `Computational Efficiency` `Transformer` `Large Language Model` `Diffusion model` `Text`

扩散语言模型（DLM）通过迭代细化被掩码的序列，能够并行揭示多个位置，从而具备更快生成的潜力，但未被确定的位置之间仍可能存在条件依赖，使并行解码不可靠。现有的解码策略依赖于实例级信号，如模型置信度或注意力，而这些信号可能是词元对后续预测影响的噪声指标。为解决这一问题，作者假设存在"支撑词元"（supporting tokens），即一旦被提前揭示，就能降低剩余掩码位置之间的条件依赖，并在一个理想化的贝叶斯潜变量模型下证明，优先处理具有更大先验支撑的词元可以在期望意义上减少残余依赖。基于这一洞见，他们提出了先验引导扩散解码（Prior-Guided Diffusion Decoding，PGDD），这是一个无需训练的框架，利用无答案的狄利克雷先验库（Dirichlet Prior Bank）从外部语料库中捕获查询条件下的词表先验，并通过狄利克雷后验更新将其与DLM当前的预测相结合，从而在无需高昂潜变量推断开销的情况下引导词元的确定。实证分析证实，解码先验更高的词元能够降低残余条件依赖并实现更可靠的并行解码，而在数学推理、代码生成和规划任务上的实验表明，与近期的基线方法相比，该方法在计算开销有限的情况下提升了生成质量与解码效率。

---

## 506. KL convergence of SGLD algorithm under a fourth-moment stochastic-gradient noise assumption

**arXiv ID:** 2612.48437 | [PDF](https://arxiv.org/pdf/2612.48437v1)

**作者:** Iosif Lytras `[一作]` `[通讯]` (University of Edinburgh), Iosif Lytras (University of Edinburgh)

**关键词:** `Machine Learning` `Optimization` `Stochastic Differential Equation`

本文研究了在四阶矩随机梯度噪声假设下，随机梯度朗之万动力学（SGLD）所产生的分布与目标朗之万随机微分方程之间的Kullback-Leibler散度的长期界问题。作者在满足对数索博列夫不等式的条件下，建立了SGLD在采样任务中的非渐近收敛速率，并证明这些速率与已知的全梯度情形的最优保证相匹配。作者还在凸情形下给出了可比拟的结果。这些理论估计进一步被用于为将SGLD用作优化器提供非渐近性能保证，涵盖非凸和凸两种情形。

---

## 507. Context-Aware LLM Agents as World-to-Game Bridges for Solving Open Games

**arXiv ID:** 2612.48435 | [PDF](https://arxiv.org/pdf/2612.48435v1)

**作者:** Youzhi Zhang `[一作]` `[通讯]` (Hong Kong Institute of Science and Innovation, Chinese Academy of Sciences), Youzhi Zhang (Hong Kong Institute of Science and Innovation, Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Agentic AI` `Reinforcement Learning` `Text` `Sequential` `Time Series` `Finance Related`

本文聚焦博弈论应用中的一个根本性张力：足以刻画现实的模型通常难以求解，而足够简单到可求解的模型又会丢弃关键信息，这一问题在动态且开放的博弈场景中尤为突出——此类场景中参数随时间变化，而决定性信息以非结构化的、语义化的、不断漂移的上下文形式到来，例如交通播报、道路封闭、观测到的轨迹以及市场信号。现有的求解方法，包括均衡算法、深度强化学习以及纯大语言模型生成的策略，都无法利用此类上下文，因为它们假定博弈是完全指定的、固定的且数值化的。作者提出了上下文感知博弈论智能体（CAGTA）框架，其中大语言模型充当"世界到博弈"的桥梁，负责解释非结构化的上下文流并将其映射为求解器可处理的数值化博弈参数，由此由大模型决定对什么保持鲁棒，而由求解器决定如何达到最优。在城市网络安全博弈以及带有变化市场情境的重复拍卖上的实验表明，该方法相较于基线方法取得了显著提升。

---

## 508. Same Transcript, Different Feedback: How Audio Language Models Correct Learners' Spoken French

**arXiv ID:** 2612.48413 | [PDF](https://arxiv.org/pdf/2612.48413v1)

**作者:** Yanzhang Wang `[一作]` (Shanghai Jiao Tong University), Lijie Hu `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computation and Language` `Generation` `Data Synthesis` `Explainability and Interpretability` `Data-Centric Learning` `Large Language Model` `Audio` `Text` `Multimodality` `Benchmark`

音频语言模型（ALMs）在语言辅导中的应用日益广泛，但即使它们能正确转录出同一处学习者错误，仍可能给出相互矛盾的反馈。为研究这一问题，作者提出了 ParleFix——一个法语口语基准数据集，包含 476 条学习者录音和 1,100 条合成录音，涵盖六类错误，并用它在两种交互形式下评测了七个 ALMs。他们发现传统评测指标与实际纠错成功率之间存在不一致：在联合处理（joint processing）条件下，七个模型的参考编辑匹配率均有所提升，但其中两个模型修复的句子反而更少。为解释这一现象，作者提出了"判定—片段—替换"（Verdict-Span-Replacement，VSR）框架，将纠错反馈分解为错误检测、片段选择和替换生成三个环节。在该框架下进行因果干预实验后发现，提高模型报告错误的倾向并不一定能改善纠错效果，而扩大所选片段则使一组失败编辑的修复成功率提升了 3.4 倍。基于这些发现，作者开发了 ReEdit——一种选择性修订策略，在受控评测中能够在不增加误报的情况下提升句子修复效果；作者认为，他们的研究为诊断和改进 ALMs 在语言辅导场景中的可靠性提供了一个框架。

---

## 509. Robust Judges for Detecting Hallucinations and Biases in Multi-modal Educational Exams

**arXiv ID:** 2612.48457 | [PDF](https://arxiv.org/pdf/2612.48457v1)

**作者:** Miriam Coccia `[一作]` (Luxembourg Institute of Science and Technology), Jordi Cabot `[通讯]` (Luxembourg Institute of Science and Technology)

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Safty and Privacy` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

评估机构日益依赖多模态大语言模型（视觉语言模型，VLMs）来生成基于图像的测试题目，并在人工审核前对其进行评判；若评判模型漏检缺陷，学生可能接触到无效题目或遭受刻板印象威胁，而若评判模型过度标记，则会浪费审核人员的时间。由于评判结论不存在真值基准——尤其是对于文化依赖性特质，几何变换无法注入有意义的缺陷——作者基于教育理论定义了基于图像的选择题的六项质量属性，并与业界合作伙伴共同验证，随后在1940道ScienceQA题目上测试两款生产环境中的VLM，使用五种蜕变算子（三种按严重程度分级的参数化算子和两种图像替换算子）、一个未经修改的对照组，以及用于公平表征（Fair Representation）检验的反事实刻板印象标记人像，共获得68868条评判结果。在未修改的题目上，技术类与呈现类属性的假阳性率低于1.5%，公平表征为0%，但视觉清晰度与图文一致性升至4.2%–9.9%，功能相关性升至14.6%–23.1%。对注入缺陷的召回率从0.51（旋转）到0.90（模糊）不等，F1值介于0.68与0.94之间；召回率随杂乱程度的加剧单调上升，而模糊的召回率在中等严重程度处趋于饱和，但旋转15度时的召回率为78%–95%，旋转90度时降至26%–37%，原因是斜向角度下出现了画布边框伪影。在单一提示中同时评判全部六项属性，其召回率与单属性提示相当（0.741对0.757；p=0.006），同时将成本降低了2.3倍。对于刻板印象标记的替换图像，评判模型的精确率达到1.00，但召回率仅为0.23（F1为0.37–0.38），且94%的真正例集中于单一概念配对（武器），表明显式的目标检测可能会干扰公平性检验。

---

## 510. From Pretrained LLMs to Industrial Generative Retrieval: Adaptation, Personalization, and Efficiency

**arXiv ID:** 2612.48404 | [PDF](https://arxiv.org/pdf/2612.48404v1)

**作者:** Zida Liang `[一作]` (Kuaishou Technology), Peng Jiang `[通讯]` (Kuaishou Technology)

**关键词:** `Information Retrieval` `Retrieval` `Recommendation System` `Computational Efficiency` `Domain Adaptation` `Compression` `Generation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Sequential`

本文研究了将预训练大语言模型适配于工业级生成式检索所面临的挑战——在该场景下，语义标识符（SID）直接由用户上下文生成——并指出其中存在三个关键障碍：在获取领域知识与推荐能力的同时不削弱模型的通用能力、在有限输入预算下有效利用冗长的文本用户画像，以及支撑高吞吐量的候选生成。作者提出了KAD这一统一框架，其中引入了三种机制。其一，WideTuning通过扩展预训练前馈网络并增设可训练通道来提供额外的适配容量，并结合多任务继续预训练与检索监督微调，以支持SID接地、领域知识获取和个性化检索，同时力求限制预训练能力的退化。其二，将冗长的全局用户画像压缩为一小组软词元（soft token），并设计了一种轻量的交互驱动门控机制InterGate，通过中间层残差融合对每个软词元进行动态加权。其三，GRBeam利用无状态后缀重放（stateless suffix replay）来降低解码状态的显存开销，从而在混合注意力大语言模型上实现高效的宽束搜索SID生成。在快手开展的在线A/B测试表明，KAD在电商广告场景中使收入提升了2.23%，目前该系统已在快手的此类场景中部署上线，每日服务超过4亿用户。

---

## 511. LLM Guided Adaptive Joint Cell Satellite Association and Beam Hopping in Dense LEO Networks

**arXiv ID:** 2612.48387 | [PDF](https://arxiv.org/pdf/2612.48387v1)

**作者:** Fitsum Debebe Tilahun `[一作]` (Korea University), Chung G Kang `[通讯]` (Korea University)

**关键词:** `Networking and Internet Architecture` `Optimization` `Large Language Model`

在密集低地球轨道（LEO）卫星网络中，业务优先级的变化和流量预测的更新会改变每个波束跳变（BH）时隙中应由哪些小区提供服务，这要求网关在控制干扰的同时生成协同的关联与调度决策。作者提出了LLM-JABH框架，该框架利用大语言模型将当前优化目标与关于服务不佳小区的反馈相结合，联合生成小区-卫星关联策略和波束跳变策略，并无需重新训练即可对一组紧凑的策略参数进行修正；同时由确定性解码器保证结构约束的可行性，并由无线仿真器对每个候选策略进行评估。在静态公平性场景下，LLM-JABH取得的平均最小满意度为0.466，与差分进化所得的0.468十分接近，表明其在该场景下性能相当。在优先级发生变化后，该框架相比先前已部署的策略将平均加权满意度提升了0.083。在针对实际需求的评估中，该框架将平均最小满意度从基于当前状态规划时的0.178提升至使用不完美热点需求预测时的0.386，体现了基于预测信息进行自适应调整的价值。

---

## 512. Contrastive Strategy Geometry,Soft-Prompt Conditioning, and Fail-Closed Routing for Multilingual Jailbreak Defense

**arXiv ID:** 2612.48416 | [PDF](https://arxiv.org/pdf/2612.48416v1)

**作者:** Arka Dutta `[一作]` (Jadavpur University), Sivaji Bandyopadhyay `[通讯]` (Jadavpur University)

**关键词:** `Artificial Intelligence` `Adversarial Attack` `Representation Learning` `Retrieval` `Classification` `Anomaly Detection` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Contrastive Learning` `Text` `Benchmark`

本文研究了多语言大语言模型在印度语系语言中易受说服型越狱攻击的问题，该类攻击通过社会工程化框架利用跨语言对齐缺口。作者提出SafetyFusion——一种由三部分构成的防御架构，并在LingualSafety 1.0（ICON 2026）基准上以Qwen/Qwen3-8B为骨干模型，就英语、印地语、孟加拉语、马拉地语和旁遮普语进行了评估。第一个组件是构建于XLM-RoBERTa之上的对比式安全编码器，采用面向说服策略的有监督对比损失，旨在生成与文字系统无关的几何表征并输出连续的风险分数。第二个组件是方差匹配的安全投影（SafetyProjection）多层感知机，可输出四个软前缀词元，并配套一个门控混合FAISS检索器，结合语义化的multilingual-e5-small索引与策略索引。第三个组件是"失败即关闭"的双生成路由器，当其内部推理轨迹判定为安全时，会禁用LoRA适配器与软词元。在官方Codabench基准上，SafetyFusion取得1.00的安全分数（50.00/50.00），有害推理分类率达99.44%，使用本族文字明确拒答的比例达99.39%，但代价是70.93%的平均过度拒答率，且英语（44.89%）与印度语系语言（72.67%–81.33%）之间存在显著差异，最终总分为50.88/100。解耦式遥测分析确定了导致过度拒答偏高的四个具体原因：42.9%的仅有害样本E5检索串扰（相比之下CSE串扰为0.00）、印度语系领域反事实样本的缺失、非问答类模板上遗漏的"Assessment: Safe"路由器标签，以及9.6%的偏向冷知识的良性先验。

---

## 513. Can Deliberative Thinking Replace Ground-Truth Verifiers? Compiling Verification Compute into Weights for Zero-Label Self-Evolution

**arXiv ID:** 2612.48423 | [PDF](https://arxiv.org/pdf/2612.48423v1)

**作者:** Haoyue Liu `[一作]` (Chinese University of Hong Kong), Xiaoying Tang `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Knowledge Distillation` `Data-Centric Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text` `Benchmark`

本文研究的问题在于：用于提升大语言模型推理能力的可验证奖励强化学习（RLVR）依赖于标准答案或单元测试沙箱，而近期无标签方法以快速模式下的多数投票或词元置信度替代验证信号，往往会强化错误的多数意见，并在 Qwen3-4B 与 Qwen3-8B 上使 Pass@N 下降 1.3 至 2.7 个点。作者观察到，可靠的验证能力其实已潜藏于策略模型自身：在审慎思考模式下，同样的模型权重对候选推导进行验证与修复的准确率比多数投票高出 9.6 至 11.1 个点（在 Qwen3-4B 与 Qwen3-8B 上整体达 89.1%–89.3%），甚至能解决高达 22.6% 所有快速采样均失败的提示。基于这一洞见，作者提出 Compute-to-Weights（C2W）——一种在线自演化框架，包含两个组件：其一是一致性门控的盲审审慎自校验，对已通过一致同意掌握的提示予以跳过，同时在存在歧义的提示上剥离投票计数并打乱不同候选的顺序；其二是同权重的 Self-LUFFY 整合流程，在无 KL 约束的 DAPO 配合下，于有界策略塑形中对低支持度提示进行挽救。在涵盖数学、代码与博士级科学（GPQA-Diamond）的八项基准上开展的 extensive 实验表明，C2W 在 Qwen3-4B 与 Qwen3-8B 上均优于所有无标签的 RLIF 与自蒸馏基线，在竞赛数学上提升 3.3 至 5.8 个点，并使 Pass@N 扩展 5.8 至 7.3 个点。值得注意的是，C2W 在两种模型规模上均超越有监督的 Oracle GRPO-GT 达 2.2 个点，并在 8B 的 GPQA-Diamond 上以 50.51% 位居总体第一；同时它还能泛化至简洁的 16k 思考模式设置（数学 69.09%，分布外代码 +5.07，词元数减少 12.7%）以及零单元测试的代码生成场景。

---

## 514. Look Back, Look Ahead: Learning When to Prepare and Respond in Streaming Video

**arXiv ID:** 2612.48414 | [PDF](https://arxiv.org/pdf/2612.48414v1)

**作者:** Shiyue Zhang `[一作]` (Peking University), Yuchen Wang `[通讯]` (JD.com)

**关键词:** `Computer Vision and Pattern Recognition` `Reinforcement Learning from Human Feedback` `Representation Learning` `Optimization` `Recurrent Neural Network` `Reinforcement Learning` `World Model` `Video` `Multimodality` `Sequential` `Benchmark`

本工作聚焦于让流式视频助手能够在工人提出请求之前预判并预先准备好工具这一挑战，其方法是学习一个短时程的潜在世界模型，该模型可预测三条可能的未来路径，将视觉特征与交互状态关联到未来一秒、两秒和四秒的时刻。一个名为"回顾-前瞻读取器"（Look Back, Look Ahead reader）的组件利用每个区域的历史信息来筛选出当前相关的预测。针对"何时准备"这一学习难题——即提前行动的奖励取决于后续动作——作者提出了一种策略梯度估计器CROSSCREDIT，它在每个采样的后续动作下比较候选决策，并对相邻响应的所有一对一匹配取优势值的平均，而无需额外的策略采样。作者推导出了交叉所消除的优势方差的闭式分解，并报告称在3,507个训练块中，单个动作的效应占该方差的94.97%。在FuGIBench基准上，在采样预算相同且使用三条合并路径的情况下，CROSSCREDIT较TURNWISE提升了0.54分（78.18对77.64）；在使用分离路径时，同一冻结检查点在OVO-Bench上取得71.31分，在StreamingBench上取得76.65分，在ProactiveVideoQA上取得52.27分。

---

## 515. General-purpose LLMs outperform protein foundation models in designing protein circular permutation

**arXiv ID:** 2612.48402 | [PDF](https://arxiv.org/pdf/2612.48402v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Protein Structure Prediction` `Drug Discovery` `Representation Learning` `Transformer` `Large Language Model` `Sequential` `Biomedical Data` `Text` `Benchmark`

尽管通用大语言模型在蛋白质设计中已展现出新兴能力，但其相对于专门化蛋白质模型的效用仍不明确。本研究考察了通用大语言模型能否在蛋白质环化重排（circular permutation）这一高难度任务上超越专门化模型——该任务要求识别可在保持蛋白质功能的前提下引入新末端的位置。作者在九种蛋白质的527个经实验表征的位点上，系统评估了SplitSeek-Pro（当前最先进的环化重排位点定制预测器）、AlphaFold 3、ESMFold 2以及基于蛋白质语言模型嵌入训练的预测器。他们发现，结构预测模型即便对于无功能变体也常常能恢复出类天然结构，而专门化预测器在不同蛋白质和不同评价指标上的表现存在显著差异。在对来自Claude、GPT和Gemini系列的21种通用大语言模型配置、跨九种评测设置进行的基准测试中，作者报告称，在210个基准条目中，GPT-6.3-astra在四项评价指标上取得了最佳平均排名，在总体排名中优于所有专门化预测器。这些结果表明，在那些仍令专门化生物学模型难以应对的蛋白质设计任务中，通用大语言模型可能具有优势。

---

## 516. When to Check in Batched pass@k

**arXiv ID:** 2612.48406 | [PDF](https://arxiv.org/pdf/2612.48406v1)

**作者:** Ruize Sun `[一作]` `[通讯]`, Ruize Sun

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency`

本文研究了在停止规则掩盖了其他调度方案成本的情况下，估计固定批量调度在 pass@k 评估下期望成本的问题。对于可交换的分数-成本对，作者推导出了固定调度期望账单的一个估计量，在给定的日志记录设计下，该估计量在所有对此类分布均无偏的估计量中方差最小。对于成本有上界且远离零的独立同分布问题，作者证明从付费批次中学习，在使用相同 pass 估计量的前提下，其表现与最优固定调度的领先硬预算均方误差相匹配；而在单位成本情形下，学习调度与均衡调度的表现均达到相对于交错采样的极小极大界。一个合成示例进一步表明，方差更小未必能带来更好的调度选择，从而揭示了方差缩减何时能转化为更优调度选择的边界条件。

---

## 517. Rescue, Don't Spoil: Expected Gain Ranking for Single-Check Routing to the Cloud

**arXiv ID:** 2612.48412 | [PDF](https://arxiv.org/pdf/2612.48412v1)

**作者:** Qian Zha `[一作]` (Jilin University), Xuan Song `[通讯]` (Jilin University)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

本文研究了在有限云端预算条件下的语言模型级联路由问题：仅使用单次自检时，往往有大量查询在预算截断处无法区分，从而形成一种两难情形——升级处理可以纠正部分答案，却也会破坏另一些原本正确的答案。作者指出，在云端预算为50%的初步研究中，有61.74%的查询在截断阈值处出现并列。为解决这一问题，他们提出了CheckGain，一个用于单次检查边云路由的轻量级框架，该框架优先处理低置信度查询，并通过利用本地可得特征估计"期望净收益"来化解截断处的并列——该净收益被定义为挽救错误答案的概率减去破坏正确答案的概率。收益预测器针对每个留出领域在一组独立的源模型对上训练，随后迁移至四个未见过的边云模型对，无需进行目标域特定的重新训练。在来自五个基准测试的20,000个问题上，CheckGain优于七个预算匹配的基线方法，相比单次检查的AutoMix在精确匹配率上提升1.02至1.28个百分点；此外，使用Qwen3.5-9B与Qwen3.8-Flash时，CheckGain取得了与四次检查的AutoMix相当的准确率，同时减少了75%的验证调用次数。

---

## 518. tabrun: A Speedrun for Tabular Foundation Models

**arXiv ID:** 2612.48398 | [PDF](https://arxiv.org/pdf/2612.48398v1)

**作者:** Markus Herre `[一作]` `[通讯]` (CORE Labs, TU Clausthal), Markus Herre (CORE Labs, TU Clausthal)

**关键词:** `Machine Learning` `Classification` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Tabular` `Benchmark`

本文针对预训练速度慢、开销大，从而拖慢表格基础模型研究进程这一问题，提出了 tabrun——一种面向此类模型的"极速训练"框架。在一次 tabrun 中，研究者仅使用合成表格数据，从随机权重出发训练一个上下文学习（in-context）分类器；当模型在 98 个真实分类任务上的平均误差达到 CatBoost 默认配置的水平时，即视为该次训练完成。首次有记录的训练在两块 RTX PRO 6000 GPU 上耗时 3.06 小时，而当前纪录已将达成同一目标的时间缩短至 139 秒，实现了 79 倍的加速。这一提升归因于当前纪录所需的训练步数减少了 4.5 倍，且每一步的耗时缩短了 17.5 倍。作者报告了九项纪录以及使训练变快的各项改动，并公开了全部代码、日志和所有纪录。

---

## 519. Continual In-Domain Pre-training of Transformers to solve domain-specific NLP Tasks

**arXiv ID:** 2612.48396 | [PDF](https://arxiv.org/pdf/2612.48396v1)

**作者:** Abhilash Nandy `[一作]` `[通讯]` (Indian Institute of Technology Kharagpur), Abhilash Nandy (Indian Institute of Technology Kharagpur)

**关键词:** `Computation and Language` `Domain Adaptation` `Retrieval` `Computational Efficiency` `Representation Learning` `Transformer` `Supervised Fine-Tuning` `Contrastive Learning` `Text` `Sequential`

本论文研究了在特定领域的自然语言处理任务中，除简单微调之外是否还需要定制化的领域适配技术，重点关注客户服务、科学论文和法律等领域——在这些领域中，由于标注数据稀缺且需要结构化的领域知识，标准领域适配方法往往难以奏效。该工作围绕三项贡献开发了新颖的领域内预训练技术。第一，构建了EMQAP——一个面向电子手册（技术手册）的自动问答系统，其做法是在超过30万份经过筛选的电子手册上对RoBERTa进行预训练，并提出一个多任务框架，联合执行章节检索与答案抽取，以处理跨章节的非连续答案和层级依赖关系；在专家标注的问答数据集和真实消费者查询上的评估表明，EMQAP相较于基线方法取得了显著提升。第二，通过步骤顺序监督改进了程序性文本理解，提出了三种机制——排列分类（Permutation Classification）、跳过-裁剪（Skip-Clip）和嵌入回归（Embedding Regression），并构建了ClMsm多任务框架，将基于元数据的硬三元组对比学习与掩码步骤建模相结合；在NPN-Cooking、ARA和ProPara数据集上，这些方法在实体追踪和动作对齐方面优于基线方法和大语言模型。第三，FastDoc用文档级相似度和层级分类目标取代了局部的MLM/NSP目标，利用领域元数据和分类体系，并采用层级编码器，在BERT/RoBERTa之下冻结sBERT/sRoBERTa以支持更长的上下文；它在客户服务问答、科学论文和法律合同等任务上与基线方法相当或更优，同时计算成本至少降低500倍，并且能够跨不同模型规模泛化，抵抗灾难性遗忘。

---

## 520. Temporal Information

**arXiv ID:** 2612.48381 | [PDF](https://arxiv.org/pdf/2612.48381v1)

**作者:** Wojciech Szpankowski `[一作]` (Purdue University), Ugo Vaccaro `[通讯]` (University of Salerno)

**关键词:** `Information Theory` `Representation Learning` `Explainability and Interpretability` `Transformer` `Recurrent Neural Network` `Large Language Model` `Text` `Sequential`

受大语言模型中有效上下文长度这一问题的启发，本工作提出了一个称为时间信息量（temporal information）的度量，定义为 T(d) = I(X_t; X_{-∞}^{t-d})，用于量化平稳信源的过去观测在多大时间跨度内仍对当前时刻保有信息。作者刻画了 T(d) 在不同信源类别中的衰减规律：对于有限阶马尔可夫信源和隐马尔可夫信源，T(d) 以次大特征值衰减指数的两倍呈几何衰减；对于 ψ-混合信源，T(d) 由混合系数的平方所界定；在长记忆情形下，T(d) 按 c·d^{-α} 的尺度衰减。作者推导出了有效时延 d_ε 的闭式表达式：对于几何衰减信源，d_ε 随 1/ε 呈对数增长；对于长记忆信源，d_ε 按 ε^{-1/α} 增长；在给定 n 个样本时，可检测范围对短记忆信源按 log n 增长，对长记忆信源按 n^{1/α} 增长。在自然语言文本上，作者使用带掩码间隔的小型自回归 Transformer 进行实验，结果表明 T(d) 的估计会衰减至一个可预测的估计下限，并且在较短时延处，基于全部过去历史的 T(d) 估计值高于两点互信息 I(X_t; X_{t-d})，可检测范围随样本量的增长也与理论预测一致。作者进一步提出了记忆传递函数 H(d) = T̂(d)/T(d)，作为序列模型的校准诊断工具，并在含噪回声信源上验证了该函数能够区分自注意力模型、线性状态空间模型和 LSTM。

---

## 521. FlowMentor: A Generative Critic for RL and On-Policy Distillation in Text-to-Image Generation

**arXiv ID:** 2612.48368 | [PDF](https://arxiv.org/pdf/2612.48368v1)

**作者:** Zeeshan Khan `[一作]` (Inria, Ecole normale superieure, Centre National de la Recherche Scientifique, PSL Research University), Cordelia Schmid `[通讯]` (Inria, Ecole normale superieure, Centre National de la Recherche Scientifique, PSL Research University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Knowledge Distillation` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Transformer` `Reinforcement Learning` `Diffusion model` `Flow-based Model` `Image` `Text` `Multimodality` `Benchmark`

在线强化学习已被证明能有效提升文本到图像的生成质量，但现有方法大多依赖仅对最终图像进行评估的外部奖励，无法对中间去噪状态给出直接评价，且优化单一稀疏奖励可能损害生成的其他方面质量；以往方法虽通过额外的奖励模型或正则化加以缓解，却增加了计算开销。本文提出FlowMentor，一种用于文本到图像后训练的框架，通过单一的潜在生成式评论器（称为Mentor）将强化学习与同策略蒸馏统一起来：该Mentor将一个预训练的流匹配模型改造为用于强化学习的稠密判别式评估器，同时保留其生成能力以充当同策略蒸馏的教师模型。Mentor利用少量高质量图文对和分级的组合式负样本，围绕图文对齐与流匹配进行联合优化；在策略优化过程中，它直接在策略的潜在空间中提供稠密的对齐奖励和去噪目标。消融实验表明，仅使用同策略蒸馏可接近Mentor的性能，而仅使用强化学习在组合对齐上超越Mentor但会降低视觉质量，联合训练则加速学习、提升对齐效果并保持视觉质量，且这些收益在更大的生成器和更复杂的组合提示下持续扩大。采用SD3.5-M的FlowMentor在三个基准上均优于以往的强化学习与蒸馏方法，同时将策略训练成本较多重奖励、多重教师方案降低10倍以上；在GenEval-2上，采用FLUX.1-dev的FlowMentor取得64.5分，在开放权重模型中创下新的最优水平。

---

## 522. Orphans and Archetypes: Quantitative Tradition Mapping for Fragmentary Hittite Texts

**arXiv ID:** 2612.48497 | [PDF](https://arxiv.org/pdf/2612.48497v1)

**作者:** Shai Gordin `[一作]` `[通讯]` (Ariel University), Shai Gordin (Ariel University)

**关键词:** `Computation and Language` `Classification` `Explainability and Interpretability` `Text`

许多以楔形文字书写的赫梯泥板仅以残片形式存世，上面只有少数可辨识的词语，而数千件此类残片无法归入任何已知的文本群组。作者将这一问题界定为一个带弃答机制的文本分类问题：每块残片要么被归入十种仪式与节庆传统之一，要么由模型留待未定。所提出的方法——定量传统映射（QTM）——将残片中词形与符号n元组的tf-idf特征向量与各传统的平均特征向量（质心）进行比较，且仅统计泥板上仍可辨识的符号；当最佳匹配传统相对于次优传统的领先幅度低于某一阈值时，模型即弃答，该阈值经过校准，使得在同等规模的留出残片上80%的判定是正确的。由于模型是线性的，每个判定都可精确分解为逐词贡献，便于专业语文学专家审查。QTM正确分类了83%的留出写本，并为2,023件此前未归类的残片中的515件确定了归属；各传统本身构成一棵层级树，借助该树模型可将另外1,437件残片归入某一传统群组，而非完全弃答。线性支持向量机的准确率高出4个百分点，但其判定结果更难验证；分析表明，驱动分类的是实义词——神祇、职官与仪式用品——而非书吏的拼写习惯。作者指出，同一方法论可适用于任何对残损历史语料所作的学术分组。

---

## 523. Who Pays for a Tie? The Tie-Pattern Law of Harmonic Energy in Priority Coordination

**arXiv ID:** 2612.48483 | [PDF](https://arxiv.org/pdf/2612.48483v1)

**作者:** Zhihao Lin `[一作]` (University of Osaka), Yoshinobu Kawahara `[通讯]` (University of Osaka)

**关键词:** `Computer Science and Game Theory` `Optimization` `Autonomous Driving` `Physics Related`

本文研究了基于优先级的协调博弈，其中智能体各自声明K个优先级层次之一，并依等级顺序获得服务，同级冲突则通过某种规则裁决。作者利用Hodge分解将此类博弈拆分为势部分（对声明优先级的共同激励）与调和部分（对任何共同目标的阻碍），并证明了一条"平局模式定律"：在优先级均匀随机且平局裁决均匀随机的条件下，每个智能体的期望调和能量关于平局对呈仿射关系——若两智能体之间存在冲突，则一次平局向该对分摊(K−2)/6，向与二者均冲突的所有智能体分摊(K−1)/6；而在固定顺序下，分摊额取决于各智能体所处的位置。作者进一步表明，对任意成对平局规则而言，调和能量都是平局概率的显式二次函数，且在每一处冲突上取公平硬币（各½）时恰好达到最小；同时，任何随机化平局规则都能使对数线性学习收敛，而固定顺序则可能使其游走不定；此外，定价从不改变调和能量，却可以消除全部纯策略均衡。这些结果将等级顺序竞争中所固有的成分与平局裁决可再分配的成分、以及定价可改变的成分区分开来。一个八车交叉口的例子说明了该抽象的边界：四种层级k规则使每一处冲突的排序保持不变，仅改变各车辆的减速程度。

---

## 524. CamDoctor: Benchmarking, Diagnosing, and Correcting Failures in Camera-Controlled Video Generation

**arXiv ID:** 2612.48447 | [PDF](https://arxiv.org/pdf/2612.48447v1)

**作者:** Haoyu Tang `[一作]` (Chongqing University), Lei Zhang `[通讯]` (Chongqing University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Data-Centric Learning` `Prompt Engineering` `Video` `Text` `Multimodality` `Benchmark`

相机可控视频生成能够通过预设相机轨迹实现视角控制，但现有模型存在三类典型失效模式：相机跟随不足（UF）、背景几何漂移（BG）和主体坍塌（SC）。尽管相机可控视频生成已取得进展，但对这些失效的系统性诊断与针对性纠正仍未得到充分研究。为填补这一空白，作者提出了CamDoctor——一个无需训练、即插即用的框架，将失效诊断与针对性纠正统一为闭环流程；同时提出CamFailBench——一个结构化基准，由跨五大场景类别均衡采样的120条提示词与八种相机轨迹设置交叉组合构成960个提示-轨迹对，用于跨生成器评估。CamDoctor首先对生成视频进行共享的主体与背景分析以诊断失效，随后依据诊断结果引导相机响应优化、背景修复和主体恢复以生成候选视频，候选视频会被重新诊断，仅在解决目标失效并通过全部安全校验后才被接受。在七种相机可控生成器上，CamDoctor对初始被标记的视频实现了83.45%的宏平均完全纠正率，受控验证与人工标注支持了诊断的可靠性，人工评估则表明纠正显著提升了视觉质量。

---

## 525. Gamifying Language-Mediated Abstraction: Three Years of Word Ladders in the Wild

**arXiv ID:** 2612.48452 | [PDF](https://arxiv.org/pdf/2612.48452v1)

**作者:** Marianna Bolognesi `[一作]` (University of Bologna), Caterina Villani `[通讯]` (Ghent University)

**关键词:** `Computation and Language` `Data-Centric Learning` `Large Language Model` `Text`

在ERC项目"ABSTRACTION"中，研究者考察了语言中介的抽象化过程——即说话者如何从一个词过渡到更上位词和更下位词——其做法是推出一款免费手机游戏"词梯"（Word Ladders），提供意大利语和英语版本，玩家需在一个种子词之上构建逐级上位的词梯、之下构建逐级下位的词梯。该游戏在设计上采用了经众包验证的评分机制和内容策展后台，并持续运营了三年以上。游戏吸引了4,449名注册玩家，其中包括许多小学生，他们生成了40,635条原始词梯，包含超过38,000个不同的词形。然而，该方法被证明要求较高：许多作答不符合任务要求，社会人口学自陈信息往往不可靠，而自动清洗的可靠性不足，因而必须辅以人工策展。至于具体性常模，团队采用了另一种经典方法——最佳—最差尺度法（Best-Worst Scaling），而非依赖游戏数据本身。词梯任务并未充当具体性指标的主要来源，而是成为一个方法论枢纽，支撑起与学校儿童开展的关联研究、公众参与活动以及与AI模型相关的工作。作者反思道，自2022年以来，大语言模型已经削弱了游戏化数据采集所依托的"群体智慧"逻辑，因为许多过去需要大量人类参与者完成的任务如今可由AI完成；他们认为，到2026年，游戏化的意义更多不在于获取数据体量，而在于捕捉真实人群以其多样性所表现出的实际行为方式。

---

## 526. LoopEdit: Towards Training-free Looped Image Editing

**arXiv ID:** 2612.48609 | [PDF](https://arxiv.org/pdf/2612.48609v1)

**作者:** Kairan Zhang `[一作]` (City University of Hong Kong), Yinhan Zhang `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Computational Efficiency` `Optimization` `Transformer` `Diffusion model` `Image` `Text` `Benchmark`

LoopEdit 是一种无需训练（training-free）的图像编辑框架，构建于像素空间的循环扩散 Transformer 之上，它用循环去噪器内部的免反演残差控制取代了外部空间约束与输出层面的校正。该方法引入了三种机制：内在范围定位（intrinsic scope localization），从早期隐状态中识别语义连贯的可编辑区域，从而避免使用僵化的掩码并消除掩码锁定问题；子空间残差投影（subspace residual projection），将视觉更新限制在可编辑区域内，同时不对文本条件施加限制，以防止单次传播内部的泄漏；以及阻尼轨迹收缩（damped trajectory contraction），将差分门控引导与自适应源残差抑制相结合，以防止跨步的背景漂移和源图像残影。在 PIE-Bench 上的评估表明，LoopEdit 在背景保持和 CLIP 对齐两方面均优于参数量从 2B 到 12B 的各类基线模型，在七项标准指标中的六项上排名第一，且仅需 4.4 GiB 的显存。

---

## 527. SphereRoute-Nano: Deploying a 63.5 MiB CPU-Native Hypersphere Router for Edge Routing and Local Wiki Retrieval

**arXiv ID:** 2612.48467 | [PDF](https://arxiv.org/pdf/2612.48467v1)

**作者:** Wei Zhang `[一作]` `[通讯]` (Independent Researcher), Wei Zhang (Independent Researcher)

**关键词:** `Computation and Language` `Classification` `Retrieval` `Compression` `Computational Efficiency` `Anomaly Detection` `Transformer` `Mixture of Experts` `Retrieval-Augmented Generation` `Text` `Benchmark`

本文关注在严格的CPU延迟与内存预算约束下，边缘智能体工作台和本地优先知识工具中面临的若干难题：跨动态工作流菜单的用户请求路由、分布外（OOD）输入的拦截，以及混合文档召回。作者指出，单次前向的因果语言模型路由器（例如800M参数的Q5_K_M模型，占用568.3 MiB）由于O(K)的交叉编码会带来2.3秒的中位CPU延迟，而仅加载一个未经词表裁剪的25万词元多语言分词器就需消耗278.3 MiB的RSS内存。作者提出SphereRoute-Nano，这是一个CPU原生的双语（英文+中文）超球面路由器，基于词表裁剪后的multilingual-e5-small骨干网络（保留100,213个词元）、五个核心Q8_0 ProtoMoE残差头外加一个可选的金融头（纯神经部分62.64 MiB／完整Q8_0为63.53 MiB；Q4 ONNX打包为54.48 MiB），以及一个余弦式MenuFamiliarityGate（theta_fam=0.99）。在10个测试套件共24,245条样本及600条OOD样本上，纯神经Q8_0 Nano达到80.50%的微平均／64.43%的宏平均准确率（加入+Sym+FPB后为81.89%／69.86%），OOD准确率为70.33%，而17倍参数量的同数据BF16基线的微平均准确率为82.38–82.82%。词表裁剪使分词器RSS降低73.8%（从+251.5降至+65.9 MiB），冷启动时间缩短3.47倍；完整的Q4路由器以183.5 MiB RSS运行，在K=2..255范围内延迟近乎恒定（P50为27.04–27.09毫秒），在8个客户端线程下达到95.3 QPS（单流P50为12.23–39.03毫秒）。将同一29.95 MiB的Q4骨干复用于受SAG启发的BM25+RRF（k=60）方案后，nDCG@10相较纯BM25在BEIR SciFact上有所提升（0.6644升至0.6820，p=0.125，不显著），在BEIR NFCorpus上（0.3108升至0.3286，p=0.0074）以及在C-MTEB MMarco-ZH上（0.7586升至0.8886的稠密检索／0.8457的RRF，p=0.0001）均有改善；同时，bit-exact的heads.onnx实现OOD直通（最大差异为0.0），并在600查询的SciFact留金标准弃权任务上取得0.7630的AUROC。

---

## 528. Closing the OR-Library instances of the 0-1 Multidimensional Knapsack Problem with 30 constraints and 250 variables by parallel resolution search

**arXiv ID:** 2612.48590 | [PDF](https://arxiv.org/pdf/2612.48590v1)

**作者:** Sylvain Boussier `[一作]` (Avignon University), Eric SanJuan `[通讯]` (Avignon University)

**关键词:** `Discrete Mathematics` `Optimization` `Computational Efficiency` `Benchmark`

作者解决了 OR-Library 中三十个含 30 个约束、250 个变量的 0-1 多维背包问题实例里剩余的二十三个开放实例，并证明了全部三十个实例的最优性，首次彻底解决了其中二十三个长期悬而未决的问题。他们设计的求解器 PRS（并行消解搜索）并行运行多份 Chvátal 于 1997 年提出的消解搜索（resolution search），其关键机制称为"拆分并保留一半"（split-and-keep-half），允许繁忙的工作进程将其搜索区域的一半让出，同时保留已学到的所有子句；核心判定过程（oracle）也进行了更新以符合当前分支定界的实践做法，作者认为这是相较于其早期求解器实现加速的主要来源。这些证明在 64 核服务器上耗时从四分钟到 34 小时不等，内存占用仅数百兆字节，其中二十八个在单台服务器上完成，耗时最长的两个由两台服务器分担完成；所有最优值均与启发式方法早已找到但无法证明其最优性的值相吻合。在相同机器上，一个最先进的混合整数规划求解器在其能完成的证明上速度更慢，所需内存高出数个数量级，并且在七个实例上失败。消融实验分离出了各个组成部分的贡献，特别表明：在六个 100 变量的实例上，当最优解已被提供时，消解搜索并不能缩短证明时间，但在必须在搜索过程中求出最优解的情形下，它使求解器比单独使用分支定界快数倍。所有最优解已公开发布。

---

## 529. Exploring Road Crossing Challenges and Accessible eHMI Concepts for Deaf and Hard-of-Hearing Pedestrians: A Multidisciplinary Focus Group Study

**arXiv ID:** 2612.48580 | [PDF](https://arxiv.org/pdf/2612.48580v1)

**作者:** Wenge Xu `[一作]` (Birmingham City University), Mark Colley `[通讯]` (University College London)

**关键词:** `Human-Computer Interaction` `Autonomous Driving` `Safty and Privacy`

外部人机交互界面（eHMIs）已被提出用于促进自动驾驶车辆（AVs）与行人之间的沟通，但关于其对聋人及听障（DHH）行人可及性的研究十分有限。为填补这一空白，本研究开展了一项多学科焦点小组研究，共有12名参与者参与——六名聋人/听障人士和六名相关利益相关者——以考察现有的道路通行挑战以及对六种可视化eHMI概念的可及性感知。研究结果突出了与听觉信息获取受限、视觉注意力需求、环境条件以及与其他道路使用者互动相关的挑战。参与者提出了可及性eHMI的关键用户需求，包括清晰传达车辆状态、公众教育、冗余沟通提示、标准化以及在各种环境条件下的可靠运行。研究进一步识别了与六种eHMI概念相关的感知优势、劣势与顾虑，为开发更具可及性和包容性的自动驾驶车辆—行人沟通方式提供了定性见解与设计考量。

---

## 530. Risk-Averse Counterfactual Decision-Making under Bandit Feedback

**arXiv ID:** 2612.48563 | [PDF](https://arxiv.org/pdf/2612.48563v1)

**作者:** Matteo Zecchin `[一作]` (EURECOM), Osvaldo Simeone `[通讯]` (Northeastern University London)

**关键词:** `Machine Learning` `Optimization` `Large Language Model` `Text`

本文将已知的预测集在风险规避决策中的最优性从事实损失推广到反事实损失——即依赖于多重潜在结果的损失——并在仅能观测事实结果的赌博机反馈约束下展开研究。为处理潜在结果联合分布的不可识别性问题，作者采用了决策问题的分布鲁棒形式，并证明该问题可通过在潜在结果空间中对预测集进行优化来等价求解，该预测集由边际e值或p值合并得到。对于一类成对反事实损失（包括若干种遗憾度量），作者显式刻画了预言机解。在这些理论结果的基础上，作者提出了一种"先优化后校准"的流程，给出了有限样本风险保证，并在合成数据以及真实世界的大语言模型路由任务上对其进行了评估。

---

## 531. Many Futures, One Fate? Agreement on Boundedness for Nonnegative Integer Matrices

**arXiv ID:** 2612.48572 | [PDF](https://arxiv.org/pdf/2612.48572v1)

**作者:** Rui Tang `[一作]` (OpenAsk), Yichi Zhang `[通讯]` (NYU Stern)

**关键词:** `Computational Complexity` `Computational Efficiency` `Graph`

本文研究了判定由非负整数矩阵所支配的种群是否有界或无界增长的计算复杂性，重点考察在底层规则被隐藏时作出该判定所需的代价。当规则被显式给出且每个条目具有一或两个后继时，图搜索可在线性时间内判定有界性；但作者表明，隐藏规则会使该问题的难度提升至与学习预测每一个有限实验相同的代价。对于两个隐藏的 n 类型二元矩阵（每列含一个或两个 1），判定与恢复两项任务在误差 1/3 下均需 Θ(n log n) 次随机查询，其下界源于在 Θ(n²) 个候选中识别某一条可重复路径的困难，因为同时启动许多类型会把该路径产生的额外条目淹没在未知的背景计数之中。当允许删除以及至多 k 个后继（2 ≤ k ≤ n）时，即使只有一条删除规则，两项任务也存在紧界 Θ(nk log(1 + n/k))，且学习者仅使用类型的子集和长度至多为 n 的字。当每次测试至多含 p 个条目时，对固定的 k ≥ 2 以及零条或一条删除规则，随机恢复需 Θ(nb log n / log(1 + b)) 次查询，其中 b = ⌈n/p⌉；不过对某些中间上限，判定的精确代价仍是开放问题。文中还揭示了一个引人注目的边界条件：若每个实验都必须从同一个单一状态出发，那么即使只是判定该状态是否存在有界运行，也需要 Θ(2ⁿ) 次查询。

---

## 532. Diffusion-Conditioned QUBO Refinement for Capacitated Vehicle Routing

**arXiv ID:** 2612.48532 | [PDF](https://arxiv.org/pdf/2612.48532v1)

**作者:** Merve Rumelli `[一作]` (Sorbonne Université), Mustafa Mert Özyılmaz `[通讯]` (Sorbonne Université)

**关键词:** `Machine Learning` `Optimization` `Diffusion model`

本文研究了扩散模型关于哪些客户应归属于同一条路线的预测能否在带容量约束的车辆路径问题中实现每次两条路线的同步改进。作者将预测概率转化为二次无约束二值优化（QUBO）模型，用于为"是/否"式分配选择打分，倾向于将可能互为同路伙伴的客户安排在一起；并推导出一个惩罚界，保证在需求与容量均为整数且存在可行分配的前提下，每一个最低分分配都满足车辆容量限制。完整流程包括：由求解器提出分配方案、通过修复步骤处理容量违反、按固定规则重建路线，以及仅当实际行驶成本下降时才接受该次变更。通过在24个开发实例所构成的96个双路线邻域上进行穷举枚举、更换不同预测输入以及与传统优化基准方法的对比评估，结果表明扩散引导提升了QUBO分数与重建行驶成本之间的一致性，使斯皮尔曼等级相关系数从0.367提高到0.410（提升量的95%置信区间为[0.022, 0.068]），且四个最低能量分配中包含最优重建解的邻域比例从75.00%上升至79.17%。在96个独立实例上，该细化方法在89个实例上改进了初始的神经网络解；与不含学习偏置的相同细化流程相比，平均参考间隙降低了0.131个百分点，不过这一额外改进在统计上尚不能得出确定结论。上述发现在学习型扩散模型与QUBO优化之间建立了一种可解释的联系，展示了所学结构信息在改进局部分配排序方面的潜力，同时也指出了如何将这些收益转化为最终路径性能提升所面临的Remaining挑战。

---

## 533. Beyond Raw Simulation FPS: Durable Multi-Solver Physics-State Production on Multi-GPU Nodes

**arXiv ID:** 2612.48625 | [PDF](https://arxiv.org/pdf/2612.48625v1)

**作者:** Sida He `[一作]` `[通讯]` (Huawei), Sida He (Huawei)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Data Synthesis` `Computational Efficiency` `Optimization` `Robotic Intelligence` `World Model` `Mesh` `Physics Related` `Benchmark`

本文研究了GPU仿真器为机器人策略和物理世界模型生成训练数据的速度，在八块NVIDIA A800 GPU上，针对刚体、软体和布料三类工作负载，以每GPU小时写入磁盘的已验证轨迹秒数来衡量吞吐量。作者发现，经过调优的布料仿真速度超过了存储带宽，而克隆并行环境会掩盖这一瓶颈；随机化初始位姿会使布料场景的无损压缩比从7.07倍降至1.13倍，使一个小型增量势接触（IPC）场景的压缩比从14.75倍降至1.07倍，而切换求解器会带来每个场景重建15至30秒的开销，使得频繁的工作窃取代价高昂。为应对这些挑战，本文提出了HetOpt系统，它将面向各求解器的数据契约与独立验证同针对性的求解器优化、异步持久化以及亲和性感知的调度相结合。在100步的布料运行中，HetOpt的持久化吞吐量达到经过调优的原生基线的1.79倍（为默认配置的2.97倍）；在超过60秒的时间窗口内，异步持久化在布料上维持了同步写入2.00倍的吞吐量，在刚体上为1.324倍。当180秒混合工作负载中的需求发生转移时，HetOpt相比静态比例分配将持久化吞吐量提升了19.0%，配额周期速率提升了10.5%。

---

## 534. Prediction Error Is Not Change: What Teaches a World Model to Notice That the World Changed

**arXiv ID:** 2612.48619 | [PDF](https://arxiv.org/pdf/2612.48619v1)

**作者:** Shubh Garg `[一作]` (Indian AI Research Organisation), Amit Sheth `[通讯]` (Indian AI Research Organisation)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Anomaly Detection` `Transformer` `Contrastive Learning` `World Model` `Video` `Image`

世界模型通常通过预测误差来解释：未被预测到的观测被视为关于世界的"新消息"，但机器人回到一个房间时面临一个根本性的歧义——物体被移动与日光、灰尘或曝光的变化都会同样地产生预测误差，而预测误差只表明"有东西不同了"，却无法区分世界本身是否真的发生了改变。作者证明，即使在线性高斯模型中，仅以预测为目标进行训练也无法保证将这两类变化分离开来；而在针对大型视频世界模型（V-JEPA 2）的测试中，一旦相机发生转动，光照变化被发现比物体移动更"令人意外"。他们提出了交互对比（Interaction Contrast, IC）这一训练目标，它在动作条件的图像块JEPA上增加了一个项，将机器人改变过的图像块推开、将未改变的图像块拉近，从而利用机器人每次打开抽屉或移动物体时自然获得的免费成对监督——它自己的前后视图即揭示了什么发生了改变以及改变发生在何处，无需人工标注。在留出的模拟房屋环境中，IC将检测"机器人离开期间是否有东西发生变化"的AUC从0.54提升到0.77，并优于全部七种世界模型基线；在一个仅凭新视图本身无法给出答案的平衡测试集上，只有将成对监督与动作条件世界模型相结合的模型才高于随机水平（IC为0.64，在同一批数据对上的监督损失为0.64）。利用IC的残差来引导"往哪里看"可进一步提升机器人的记忆准确性，弥合了随机选择与理想预言机之间40%的差距；这些收益还可迁移到一个未见过的模拟器（在黑暗与灰尘条件下比DINOv3高+0.28 AUC）、真实厨房视频（+0.17）以及在3,753个真实机器人episode上的训练（+0.09），由此得出的结论是：世界模型的"惊讶"其意义大小，仅取决于它被训练去区分的那些数据对。

---

## 535. SPINE: A 3D-Stacked, Private Near-Memory Architecture for On-Robot Multi-Rate VLA Inference

**arXiv ID:** 2612.48608 | [PDF](https://arxiv.org/pdf/2612.48608v1)

**作者:** Weikai Xu `[一作]` (Hong Kong University of Science and Technology), Yuan Xie `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Hardware Architecture` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Image` `Multimodality`

双系统视觉-语言-动作（VLA）策略将一个慢速视觉-语言模型（系统2）与一个快速动作生成器（系统1）配对，但在单个GPU上并行运行两者会引发严重的共享DRAM带宽争用，从而阻塞系统1的执行并导致截止期错失；而仅仅加速系统1也无法解决系统2更新之间视觉上下文陈旧的问题，因为每次调用都需要从新图像进行高开销的重计算。为解决这一问题，作者提出了SPINE——一种三维堆叠的私有近存架构，它按速率等级对内存进行划分：系统2保留在GPU及其DRAM上，而系统1的权重以及由系统2传递过来的上下文则被隔离在具有专用高带宽的私有混合键合三维堆叠DRAM中。逻辑裸片上由权重流式矩阵分块单元与向量单元构成的数据流引擎可在本地执行完整的系统1调用，并采用截止期驱动的多头调度；同时，一个协同设计的低秩视觉刷新算法在同一引擎上利用新的相机帧更新所传递的上下文，从而消除了重复的系统2计算。基于经Jetson AGX Thor验证的模拟器进行的系统级评估表明，与基线相比，采用视觉刷新的SPINE在每次调用能耗降低3.0–6.9倍的同时实现了3.8–7.0倍更高的调用速率，并在动态任务上取得了最高21.4%的成功率提升。

---

## 536. Visualizing the Evolution of High-Dimensional Data with Temporal UMAP

**arXiv ID:** 2612.48599 | [PDF](https://arxiv.org/pdf/2612.48599v1)

**作者:** Maximilian Noichl `[一作]` `[通讯]` (Utrecht University), Maximilian Noichl (Utrecht University)

**关键词:** `Machine Learning` `Representation Learning` `Explainability and Interpretability` `Time Series` `Biomedical Data`

非线性降维被广泛用于探索复杂的高维数据集，然而许多此类数据集会随时间演化，其中的群组会发生迁移、分裂、分化或重组，而鲜有方法能够生成既忠实于数据集结构又忠实于其时间组织的可视化结果。为解决这一问题，作者提出了时间UMAP（Temporal UMAP），这是对UMAP算法的一种轻量级改进，通过引入时间重构损失，使高维数据能够被投影到二维空间中，其中一个维度可作为可解释的时间轴。该方法在涵盖文化、科学文献、单细胞基因组学以及可解释性研究等领域的多种数据集上进行了验证，同时也应用于模拟数据。作者报告称，时间UMAP在结构还原方面优于现有的同类方法，并提供了关于该方法应用最佳实践的指导建议。

---

## 537. Differentiable Discovery of Real-World Braess's Paradox Subgraphs

**arXiv ID:** 2612.48613 | [PDF](https://arxiv.org/pdf/2612.48613v1)

**作者:** Joseph Call `[一作]` `[通讯]`, Joseph Call

**关键词:** `Computer Science and Game Theory` `Optimization` `Computational Efficiency` `Graph` `Tabular` `Benchmark`

布雷斯悖论（Braess's Paradox）现象——即在沃德罗普用户均衡（Wardrop User Equilibrium）下，从交通网络中移除某些道路反而能通过抑制自私路由对共享瓶颈的过度占用而降低通勤总旅行时间——在全分辨率城市路网上的定位问题在计算上始终难以处理：穷举式单条边筛查需要 O(|E|) 次均衡求解，而 k 条边同时封闭的组合规模按 O(|E|^k) 增长，当 k=10 时组合数超过 10^29。作者提出了伴随引导式布雷斯发现方法（Adjoint-Guided Braess Discovery，AGBD），这是一种无矩阵的隐式微分框架，仅需 O(1) 次均衡求解即可同时为每条街道打分。他们诊断并解决了朴素均衡梯度在真实路网上出现的两类失效模式：其一，单一图的拉普拉斯伴随因双向街道上出现物理上不可能的逆流环路而崩溃，召回率为 0%，该问题通过按出发地构建无环沃德罗普灌木投影（MOBA）得以修复；其二，当相互竞争的绕行路径之间存在较小的正缩减成本差时，精确的无穷小导数会消失（在奥斯汀召回率为 0%），该问题通过带自拥堵阻尼的严格凸缩减成本惩罚灌木伴随法（RC-MOBA）得以修复。在 5 个 TNTP 基准测试以及使用 OpenStreetMap 干道网与人口普查 LODES8 通勤流量、高峰时段拥堵指数（TTI）为 1.40 的 8 个美国城市的实验中，AGBD 实现了 4.6 倍至 38 倍的单条边加速，并在马萨诸塞州东部、匹兹堡和奥斯汀成功识别出排名最高的布雷斯街道（召回率从 0% 提升至 46.2%），而经典启发式方法在阿纳海姆和匹兹堡上 30 个案例中得分为 0。作者验证了 8 个美国城市中已有命名的街道封闭案例（曼哈顿的瓶颈缓解幅度最高达 −17.0%），并将方法扩展至 k=10 条边同时封闭（波士顿最高获得 6.6 倍收益，但受有限容量上限 k* 约束），同时确立了两条城市规律：安静捷径向嘈杂瓶颈汇流（p=0.0013，交叉验证 ROC-AUC 为 0.722），以及高峰时段 80%–120% 需求区间的带通窗口。

---

## 538. MEMI: Reverse-Engineering What Robots Should Remember

**arXiv ID:** 2612.48606 | [PDF](https://arxiv.org/pdf/2612.48606v1)

**作者:** Sooyoung Ryu `[一作]` (Seoul National University), Yuejiang Liu `[通讯]` (Stanford University)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Data-Centric Learning` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

长时程机器人操作任务往往需要记忆能力，但机器人究竟应当记住哪些信息仍是一个开放问题；现有方法依赖人工撰写或模型生成的标注（如文本摘要或视觉关键帧），可能产生次优的训练目标，因为支撑示教动作的记忆本身并不可直接观测。MEMI 将机器人记忆建模视为一个逆问题来解决这一难题：它不预先规定需要记住什么，而是从示教动作反向推理出必然支撑这些动作的记忆，并受三条原则约束——充分性（保留复现示教动作所需的信息）、可预测性（确保记忆能够从经验中被可靠地重建）以及必要性（排除与下游动作无关的信息）。该框架利用推理模型承担两种互补角色，并由各自独立的提示词引导：标注模型从完整示教中推断记忆目标，策略模型则依据先前的记忆与当前观测来更新记忆并预测动作，两种提示词均根据预测误差迭代优化，从而使记忆自我改进、超越其初始监督信号。在 16 项 RoboMME 任务、5 项 MIKASA 任务和 2 项真实世界任务上，MEMI 显著提升了推理模型在依赖历史信息的操作任务中的表现；具体而言，配备 GPT-6 Astra 的 MEMI 在 RoboMME 上不使用底层控制器时取得 97.0% 的端到端成功率，配合底层控制器时达到 99.4%，作者称这首次近乎解决了该基准。

---

## 539. Testing frontier AI models as a replacement for human annotators of microscopy video

**arXiv ID:** 2612.48593 | [PDF](https://arxiv.org/pdf/2612.48593v1)

**作者:** Leonidas Zimianitis `[一作]` (Old Dominion University), Dushan N. Wadduwage `[通讯]` (Old Dominion University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Object Detection` `Data-Centric Learning` `Large Language Model` `Vision Language Model` `Video` `Biomedical Data` `Benchmark`

本研究探讨了前沿人工智能模型能否在生成显微镜视频真值轨迹方面取代人工标注者，以应对人工标注耗时、实验室需为新数据创建或重新调校标注流程，以及标注者之间持续存在分歧等问题。所测试的模型为 Claude Opus 5.6，研究者在水母 Clytia hemisphaerica 的四段录像上对其进行了评估，结果显示该模型点击目标物的准确度与人工标注者相当：两者点击的帧相同，且模型所点击的 339 次与另一份人工标注结果的接近程度，等同于人工标注者点击结果与它的接近程度。当模型单独工作、仅由人工为每个目标提供一个起始点时，它在至少 95% 的帧中保持了 24 个目标中的 23 个，并在第二次运行时重现了同样的 23 个目标，表现出高度的可重复性。无论以模型生成的轨迹还是以人工标注为评分基准，自动追踪器的排名顺序都大致相同，这表明模型的输出可作为基准评测的可靠参考。在一段公开可用的细胞分裂录像中，模型在每次分裂后跟随一个子细胞，并在 99% 的帧中保持在该谱系上。然而，该模型也表现出明显的失效模式：在一段精子细胞录像中它遗漏了微弱的尾部，并且在一次对游动水母的运行中，它自信地跟随了一个外形相似的器官。作者据此认为，尽管该模型可大幅减轻标注负担，但由于存在这些错误，仍需由人工选择目标并核验所得轨迹。

---

## 540. Gate-Coded Stochastic Computing: FPGA Neural-Network Accelerators with Runtime-Programmable Logic-Gate Synapses

**arXiv ID:** 2612.48584 | [PDF](https://arxiv.org/pdf/2612.48584v1)

**作者:** Sheng Lu `[一作]` (University of Texas at Arlington), Chenyun Pan `[通讯]` (University of Texas at Arlington)

**关键词:** `Hardware Architecture` `Classification` `Computational Efficiency` `Convolutional Neural Network` `Image`

随机计算用逻辑门取代乘法器，但现有的随机计算神经网络加速器仍需存储每一个数值权重，并用各自的随机数发生器将其转换为比特流。作者注意到，在FPGA上天然的随机计算算子就是查找表本身，因而提出一种门编码随机计算加速器架构：每个突触是一个双输入布尔函数，其真值表在运行时写入分布式LUTRAM，并由激活比特流与一个共享参考比特流共同寻址，从而使FPGA的查找表无需乘法器、DSP切片或权重侧流发生器即可完成突触运算，且单一配置比特流即可运行任何结构匹配的模型。确定性全周期比特流使突触输出具有闭式表达，从而实现比特精确验证，并可将已训练网络无梯度地转换为门编码。在Zynq XC7Z020上，直接训练的门编码LeNet-5在MNIST上达到98.96%准确率、吞吐217,375幅图像/秒，转换得到的VGG16在CIFAR-10上达到91.35%、吞吐185.5幅图像/秒。在资源占用方面，实现后的优化门引擎在流长为16时比INT4基线少用8%的查找表，周期与面积模型表明在流长为8和4时其查找表用量少于INT3和INT4，但会损失一定精度。

---

## 541. They Train the Fusion. We Measure It

**arXiv ID:** 2612.48577 | [PDF](https://arxiv.org/pdf/2612.48577v1)

**作者:** Madhav Khanal `[一作]`, Artur Dubrawski `[通讯]`

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Data-Centric Learning`

多源信息融合——例如验证器判定、相机视角或人类预测——需要确定信任哪些信息源，以及这些信源的一致性具有多大的证据权重。融合规则通常从有标注样本中学习得到，而在新任务上可能并无此类标注可用。作者认为，融合本质上是一个测量问题，并据此提出"测量式融合"（Measured Fusion），该方法利用同一答案内部各次作答之间的分数变异，将尝试性噪声与持续性错误分离开来加以度量。在一个单因子潜类别模型框架内，他们给出了相应条件：在这些条件下，无需标注的正确性数据，分数与相互依赖的二元判定器即可识别其联合似然。对于信息量相同且可交换的高斯分数，对数似然比可化简为 Kish 有效样本量的折减求和形式或某种极值化均值，而针对事先固定的候选答案，真实似然比过程继承了标准的 anytime-valid e-value 保证。这些测量手段被认为可使团队在尚无任何标注的情况下，就能部署验证器集成、降低推理阶段的采样开销，并在新任务上对预测进行汇总。

---

## 542. AnyMEF: Unified Multi-Exposure Fusion with a Flexible Generative Model

**arXiv ID:** 2612.48559 | [PDF](https://arxiv.org/pdf/2612.48559v1)

**作者:** Hanyue Lou `[一作]` (Peking University), Boxin Shi `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Diffusion model` `Image` `Benchmark`

多曝光融合（MEF）通过融合不同曝光水平下拍摄的图像以实现高动态范围成像，传统方法通常针对特定曝光协议定制，通用性受限。本工作将MEF建模为统一的观测引导增强任务，并提出AnyMEF——一个基于预训练生成模型构建的生成式框架，具备多参考能力，可灵活支持多种MEF协议。其核心机制是提取注意力引导融合机制（EAGF），能够从任意数量的输入图像中注入结构信息；同时配套构建了合成训练数据流程，摒弃了锚定帧必须具有特定曝光的假设，使任意输入帧均可作为锚定帧。为提升推理效率，AnyMEF采用最小覆盖token选择与边界框裁剪策略，自适应地将图像子区域路由至Transformer主干网络。在多个MEF基准上的实验表明，AnyMEF显著优于现有方法，而所需的TFLOPs仅为UltraFusion的21%，推理时间仅为其5%。

---

## 543. Binary Attention: Towards Computationally Efficient Large Language Models

**arXiv ID:** 2612.48556 | [PDF](https://arxiv.org/pdf/2612.48556v1)

**作者:** Vibhuti Kumari `[一作]` `[通讯]`, Vibhuti Kumari

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Sequential`

本研究针对基于Transformer的大语言模型中标准自注意力机制在长输入序列下时间和内存复杂度较高的问题，提出了一种名为"二元注意力"（Binary Attention）的新型注意力机制，其灵感来源于二分搜索。其核心假设是：输入序列中的每个词元无需与所有其他词元进行交互；二元注意力不再对查询向量与键向量进行穷举式的成对点积计算，而是通过选择性的上下文评估逐步缩小搜索空间，从而减少每次迭代中词元间的交互次数。该机制旨在将时间和空间复杂度从O(n²)降低至O(n log n)，同时保留上下文表示并尽可能减少潜在的性能下降。摘要将该方法作为一种具有理论复杂度改进的方案提出，但并未报告实证结果或基准测试比较，以证明其相对于标准自注意力机制的实际性能提升。

---

## 544. When Prediction Errors Are Predictable: Temporal Residual Correction and Numerical Precision in Language Model Fine-Tuning

**arXiv ID:** 2612.48549 | [PDF](https://arxiv.org/pdf/2612.48549v1)

**作者:** Anis Radianis `[一作]` `[通讯]` (Qluon), Anis Radianis (Qluon)

**关键词:** `Computation and Language` `Optimization` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

在语言模型微调过程中，预测某一步训练效果时产生的误差有助于预测下一步，但这些误差究竟包含关于模型如何学习的真实信息，还是部分反映了学习方式本身的度量特性，仍不明确。为考察这一问题，作者在三个语言模型上进行了195次短时微调运行，利用过去的预测误差对线性预测进行校正，同时独立测量损失曲面的曲率，并通过比较训练历史、剔除时间趋势以及在不同数值精度下评估未作校正的预测，来区分可预测性的来源与限度。在使用全新评估样本和FP32测量时，历史校正使平均绝对误差降低了39.89%，且过去的误差能够预示曲率的变化，尽管直接测量曲率仍更为准确。超出训练趋势的可预测性在不同数据集之间存在差异，而单个训练历史相比其他运行并未表现出一贯优势。一个关键发现是，仅数值精度本身就可能颠倒预测方法的排名：在使用固定评估样本的探索性比较中，将评分精度从BF16改为FP32使全部45次运行中的优选方法发生反转，而在轮换评估样本时仅出现一次反转。作者认为，一种预测方法可以捕捉关于学习的真实信息，但其表面上的优越性却取决于数值精度，因此评估预测方法需要同时考察它预测什么以及其准确性如何被测量。

---

## 545. Ask Only When the Evidence Cannot Decide: Entailment-Gated Authorization for Delegated Purchasing Agents

**arXiv ID:** 2612.48523 | [PDF](https://arxiv.org/pdf/2612.48523v1)

**作者:** Jian Li `[一作]` (Guangdong University of Technology), Shuoyao Wang `[通讯]` (Shenzhen University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Optimization` `Agentic AI` `Large Language Model`

本文研究了一个问题：网站可以通过看似合法但实则有害的变更（例如反复推荐升级与降级，每次都收取费用）来耗尽采购代理的预算，而在此过程中网站从未说过假话；作者指出，现有的保护机制要么容许亏损性变更，要么允许网站控制向用户询问的频率。针对在申报属性上可加的固定估值，作者提出了一种"蕴含门控"（entailment gate）机制：仅执行能被用户的授权与回答（假设回答正确）证明为安全的变更，拒绝可证明会导致损失的变更，在无法判定时才询问用户，从而在价格问题数量被网站无法抬高的前提下，使每一次预订后的变更相对于一个被完全攻陷的代理都是安全的。在航班预订场景中，仅就单一属性提问并拒绝小额增益，可将终身提问次数上限控制在16次；作者并证明，任何只拒绝此类小额增益的安全确定性门控在最坏情况下都无法少于15次提问。在模拟的诚实型攻击下，一个被完全操纵的代理导致每次会话损失217美元，而给予估值信息的Claude Sonnet 5.5监控模型在14%的会话中批准了一次亏损的升级，门控机制则毫无损失；一种先就整体报价提问、上限为32次提问的混合方法，在十次会话中比逐项确认每一次变更少提了83%的问题。作者还指出，未申报的条款与属性间的交互会带来金钱损失或更多提问，决策过程会泄露估值信息，而要求每次变更带来10美元的增益，几乎使一个会学习价格的网站留给用户的价值翻倍。

---

## 546. Replay-Consistent Is Not Correct: A Case Study and a Ground-Truth Test for Decision-Certificate Verifiers

**arXiv ID:** 2612.48620 | [PDF](https://arxiv.org/pdf/2612.48620v1)

**作者:** Shivam Akhauri `[一作]` `[通讯]` (SolarWinds), Shivam Akhauri (SolarWinds)

**关键词:** `Machine Learning` `Safty and Privacy` `Explainability and Interpretability` `Text` `Benchmark`

本文讨论的问题是：对AI智能体随机工具选择进行验证的验证器，可能接受所有诚实记录却仍然认证出错误的选择，并为此类验证器提出了一项由三部分构成的测试：在小规模情形下将认证的选择与穷举搜索进行比对、检查其分布情况，以及确认被篡改的记录会被拒绝。其新颖之处在于为仅对部分选项打分的验证器提供了一个精确的预言机（oracle）。作者报告称，他们自己早前的证书通过了重放测试，但其引擎在合成树上的800次决策中仅有1.8%选中了正确的获胜者，大致处于随机水平。将测试的后两部分应用于五个已发表的、针对随机化机器学习输出的验证器（使用小模型）后，他们发现没有一个在其所声明的主张下接受了错误输出，但其中一些会产生误报：某工具包的检测器在默认设置下将3.8%的未加水印文本标记出来（对随机密钥取平均），若将其阈值解读为z检验，则与其所声明的主张相矛盾；某推理检查器的主张在脱离其限定条件解读时，会因末尾附近一处漏检的编辑而失效；某水印检验的p值公式可能返回零，从而因误报而使其所声明的主张失效，不过在默认设置下该影响较小。最后，一个实例说明，一个通过重放测试的证书，其验证成本与从所提交的种子重新运行A*采样大致相当，正如它的设计所隐含的那样，因此它增加的是可审计性，而非计算上的节省。

---

## 547. RoboDB: Retrieval-Augmented Robot In-Context Learning from Internet Demonstrations

**arXiv ID:** 2612.48582 | [PDF](https://arxiv.org/pdf/2612.48582v1)

**作者:** Wenqi Jiang `[一作]` (National University of Singapore), Qi Wen `[通讯]` (National University of Singapore)

**关键词:** `Robotics` `Robotic Intelligence` `Retrieval` `Meta Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Vision Language Model` `Image` `Text` `Multimodality` `Sequential`

诸如 GPT-6 Astra 和 Claude Opus 5.6 这样的前沿模型无需针对机器人进行专门训练即可直接控制真实机器人，但近期研究表明，若能借助在同一场景下、由同一机器人预先采集的同一任务示范进行上下文学习，其表现会更好。与之不同，本文表明机器人可以从检索自互联网规模的机器人数据中的经验中获益，作者将这一方法称为 Robot RAG（机器人检索增强生成）。作者构建了 RoboDB，这是一个对来自 Hugging Face 上 1.1 万余个数据集的机器人回合数据进行清洗与索引的数据库。在执行阶段，机器人使用智能体（RUA）以任务指令和场景照片查询 RoboDB，从检索结果（这些经验记录于其他机器人）中挑选有用的回合，并在行动之前推理这些经验如何迁移到自身场景。在使用 SO-101 机械臂完成的若干真实世界任务上，从互联网检索到的示范将任务成功率从 47% 显著提升至 67%，并将平均进度得分从 70 提高到 84。

---

## 548. $μ$Sense: Towards Near-Zero-Power Sensor Networks

**arXiv ID:** 2612.48570 | [PDF](https://arxiv.org/pdf/2612.48570v1)

**作者:** Fengyuan Zhu `[一作]` (Shanghai Jiao Tong University), Xiaohua Tian `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Networking and Internet Architecture` `Computational Efficiency` `Physics Related`

本文面向近零功耗物联网（IoT）这一目标，将器件功耗降至微瓦量级，以实现无电池或能量自主的传感标签。尽管反向散射通信在过去十年中已基本解决了无线传输的功耗瓶颈，但作者指出，传感本身——尤其是数字化和数字接口环节——所消耗的功耗比通信高出数个数量级，这一点通过对商用MEMS传感器的实测得到了验证。为克服该问题，他们提出了μSense，一种传感器-无线电架构，将无源模拟换能器直接连接到反向散射基带，并利用内置参考状态使接收端能够对传感器读数进行校准和数字化。完整标签在连续工作时的功耗为239微瓦，比单独使用HDC1080温度传感器所测得的600微瓦峰值功耗低60.2%。在模拟PT1000传感器、覆盖−100°C至200°C范围的台架测试中，μSense的平均绝对温度误差为0.25°C；在2.4 GHz的户外测试中，标签可在600米距离上传输温度读数。作者还使用光敏电阻演示了环境光传感，其精度与商用传感器相当。

---

## 549. GaIR-Agent: Gaussian Inverse Rendering via Closed-Loop Reasoning and Physical Refinement

**arXiv ID:** 2612.48566 | [PDF](https://arxiv.org/pdf/2612.48566v1)

**作者:** Siming Li `[一作]` (Tsinghua University), Guanfeng Tang `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Computational Efficiency` `Generation` `Agentic AI` `Gaussian Splatting` `Image` `Multimodality`

从三维高斯场景中恢复可编辑材质与光照十分困难，因为光度拟合会将这些因素相互纠缠，而稠密的材质监督又带来高昂的生成成本。作者提出了 GaIR-Agent，据称为首个面向高斯逆向渲染的智能体框架，它将视觉推理与基于物理的优化相结合，使监督与拟合能够自适应地匹配场景证据。该框架包含场景分析智能体（用于初始化光照并对相关视角进行分组以联合生成材质目标）、评估智能体（通过显式评分规则诊断特定属性的缺陷）以及规划智能体（整合视觉证据、优化反馈与拟合先验，以选择分组—属性监督并为每一轮配置优化策略）。此外， emitter 感知的物理优化（EAPO）组件通过光源标定和在累积材质约束下的场景特定光传输，进一步改善材质与光照的分离。在 FIPT-Synthetic 和 NeuSky Synthetic 基准上，GaIR-Agent 取得了当前最优的重光照效果，在两项基准的 PSNR、LPIPS 和 MAE 上均优于外部基线方法。与相应的非智能体流程相比，它在提升重光照质量的同时，将实测的材质目标生成时间缩短了 85.6%（室内）和 90.2%（室外），显著降低了总体运行时间。在时间步数匹配的消融实验中表明，EAPO 带来的材质恢复与重光照提升超出了仅靠增加拟合所能获得的收益。

---

## 550. Can LLMs Really Reason on Large Graphs? Capabilities, Bottlenecks, and Limits

**arXiv ID:** 2612.48564 | [PDF](https://arxiv.org/pdf/2612.48564v1)

**作者:** Rongzheng Wang `[一作]` (University of Electronic Science and Technology of China), Ke Qin `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Graph` `Text` `Benchmark`

本文研究了大语言模型能否在大规模图上进行真正的推理，针对如下观察展开：LLM 虽能在小规模输入上求解许多图问题，但随着图规模增大，准确率迅速下降，而现有系统多借助外部工具或多智能体工作流来规避这一困难，并未探究模型内部推理究竟在何处失效。作者识别出两个内部瓶颈：注意力阶段的信息获取与长上下文 KV 读取，以及在逐词元生成过程中跟踪中间状态时的状态维护。他们发现，即使专门的注意力头能在含有大量无关边的图中成功定位相关边，模型也无法从 KV 缓存中可靠地读取它们。为检验这一获取瓶颈是否可分离，作者提出了注意力索引读取（AIR）——一种无需训练的诊断性干预方法，它通过注意力定位边并在新的上下文中重新读取这些边；在 17 个大规模图任务上，AIR 将准确率从 20.5% 提升至 82.6%，在真实世界网络上提升 14.8 至 25.8 个百分点。然而，移除无关边后暴露出更深层的障碍：在干净图上，随着相关子图规模扩大、早期错误不断传播，准确率随之下降，表明状态维护瓶颈独立于获取问题而持续存在。在不同规模、不同图后训练设置以及不同前沿模型上，更强的 LLM 能够处理更大的图，但大多数模型仍难以完成全局状态维护。

---

## 551. What Goes Unsaid Before RL Remains Unsaid After RL: Verbalization Priors Drive Chain-of-Thought Omissions

**arXiv ID:** 2612.48528 | [PDF](https://arxiv.org/pdf/2612.48528v1)

**作者:** Yoav Gur-Arieh `[一作]` (Tel Aviv University), Mor Geva `[通讯]` (Tel Aviv University)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text`

该论文研究了语言模型为何会在其思维链（CoT）中省略关键行为这一问题，而此前该问题仅在人为设定的场景中受到关注，例如使用人工设计的奖励函数、简单任务或明确要求模型隐瞒不当行为的指令。作者表明，在不受上述限制的 realisttic 部署场景中，模型会学会复杂的不当行为，而这些行为极少被模型用语言表述出来（仅9%），且监控手段也极少能捕捉到（平均最多21.7%）。通过684次强化学习训练实验，他们发现模型是否会用语言表述某一已习得行为，取决于其"表述先验"（verbalization prior），即在训练开始前模型表述该行为的可能性；这意味着那些先验上不受欢迎或不熟悉的行为，例如歧视或奖励作弊，一旦被习得，最不可能被表述出来。作者进一步从理论和实证两方面证明，KL正则化会强化这一效应。最后，他们表明安全对齐可能产生悖论性后果：它会降低其所针对的那些行为的表述先验，使得这些行为若在后来的训练中出现，其被表述出来的可能性降低83%，作者将这一现象称为"可监控性代价"（monitorability tax）。

---

## 552. Fully asynchronous simulation of sparse spiking networks

**arXiv ID:** 2612.48624 | [PDF](https://arxiv.org/pdf/2612.48624v1)

**作者:** Leo Nguyen `[一作]` (Royal Holloway, University of London), Anand Subramoney `[通讯]` (Royal Holloway, University of London)

**关键词:** `Neural and Evolutionary Computing` `Computational Efficiency` `Spiking Neural Network`

传统的脉冲神经网络模拟器依赖于全局同步的按时间步执行方式，即所有神经元状态以离散时间步推进，并在进入下一步之前将脉冲传递给所有相连的神经元，这种方式未能充分利用脉冲神经网络典型的稀疏且局部化的连接特性。本文提出了一种异步执行方法，使通信与计算能够更好地遵循底层的连接结构，从而减少不必要的同步，更有效地利用脉冲活动的稀疏性，同时保留同步仿真中按时间步推进的动力学与因果性。该方法在采用稀疏连接训练的脉冲机器学习推理任务上进行了评估，结果表明其与使用NEST、PyTorch和GeNN进行的仿真相比，降低了每个样本的仿真时间，并在单主机上具备最多192核的良好扩展性。文中还给出了扩展性分析，涵盖时间步长、发放率以及工作负载分布的变化情况。

---

## 553. Compositional Semantics and Verified Compilation for Finite-Buffer Dynamic Dataflow Hardware

**arXiv ID:** 2612.48525 | [PDF](https://arxiv.org/pdf/2612.48525v1)

**作者:** Yi Huang `[一作]` (Tsinghua University), Leibo Liu `[通讯]` (Tsinghua University)

**关键词:** `Programming Languages` `Optimization` `Computational Efficiency` `Graph`

本工作研究将C程序编译到动态调度的高层次综合与数据流阵列硬件所面临的难题：多趟图重写可能引入缺陷，导致结果错误、内存竞争或死锁；而有限FIFO背压、有状态控制门以及将子电路与外部缓冲区和触发顺序耦合起来的分组存储，又使模块化验证难以进行。作者提出了一种组合式语义，沿结构化的串行调度对行为求值，并分别提升到异步触发顺序；该语义将子电路建模为边界端口与存储上的偏函数，从而支持局部替换；当FIFO容量大于等于2时，该语义可省去队列与处理单元状态，同时与有限FIFO串行运行保持精确的双向完备性。在干净复位条件下，有限FIFO容量可排除循环环路依赖，作者证明任意连通、正常接线的未调度图存在覆盖调度，当且仅当其避免三种局部控制器异常。所有证明均在Rocq 9.1中形式化，未使用任何被承认的证明或自定义公理，验证了一个四趟C编译器，涵盖端口重命名传输、用于多存储体降级的计算地址日志、拷贝消除、常量折叠以及用于剪除失效处理单元的迹投影。访问其声明存储体的终止运行均能无死锁、无竞争地完成，并在所有异步触发顺序下保持内存与输出不变。在13个C内核上通过FPGA综合与数据流模拟器进行的评估表明，经过验证的各趟编译将降级后的处理单元数量减少49.3%，查找表面积与未经验证的LLVM编译器相差在4%以内。

---

## 554. Optimal Rank and Stability of Random Semidefinite Programs

**arXiv ID:** 2612.48601 | [PDF](https://arxiv.org/pdf/2612.48601v1)

**作者:** Hossein Esfandiari `[一作]` (Google Research), Mohammad Hajiaghayi `[通讯]` (University of Maryland)

**关键词:** `Data Structures and Algorithms` `Optimization` `Physics Related`

本文研究了具有正则谱边的正交不变随机矩阵的半定松弛的渐近行为，针对如下现象展开：最优值可以逼近其谱上界，却需要维度不断增长的 Gram 表示。作者确定了每个最优相关矩阵的渐近秩、最优对偶松弛的零度以及最优值的首阶修正，表明秩的尺度为 $n^{1/(\alpha+2)}$，其中 $n$ 为矩阵维数，$\alpha$ 为谱边密度的正指数；对高斯正交系综，这给出尺度 $n^{2/5}$ 并附带显式常数。文中证明了一个凸变分问题可确定当秩与临界尺度成比例时完整的极限值曲线；并且在秩与临界尺度成比例时，每个近优解与某个显式谱分配之间的核距离被一个常数乘以（其重标定值间隙的四次方根加上根号内的有限尺寸误差）所界定，该结果同时决定了特征值的极限分布。作者给出了一个具有一致有限尺寸余项的可行构造，从而在临界秩下方多项式收缩的窗口内得到三次损失，并与秩–精度界相匹配。最后，在对一个其经平方对数阶度量的中心化优势至多为一的输入进行固定高斯平滑之后，可恢复无约束的秩律与稳定性律以及值曲线的饱和部分。

---

## 555. Token Arbitrage: Asymmetric Test-Time Scaling for an Efficient Agentic Serving System

**arXiv ID:** 2612.48596 | [PDF](https://arxiv.org/pdf/2612.48596v1)

**作者:** Jinwoo Park `[一作]`, Changsu Kim `[通讯]`

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

在执行长程多轮任务时，智能体在每一轮都要承担前沿模型产生的词元成本；单独使用前沿模型虽能解决最多任务但成本最高，单独使用小模型虽便宜但解决的任务更少。作者提出 TokenArb——一种无需训练的服务系统，它利用每一轮内部的测试时扩展非对称性：由前沿模型开启每一轮并在不确定时持续生成，随后由小模型以若干并行尝试生成剩余内容，首个有效补全即被提交，无需评判器裁决。TokenArb 可作为部署外挂层，叠加在服务商已提供的任意前沿模型与小模型组合之上。在两个开放权重前沿模型、两个小模型以及两个智能体基准上的评估显示，与单独使用前沿模型相比，TokenArb 每任务成本低 34–65%，同时仍能完成 85.1–99.5% 的任务，相当于每美元可解决的任务数量提升至原来的 1.4–2.9 倍。

---

## 556. Deterministic Verification of Language-Model Incident Reports in Video Analytics

**arXiv ID:** 2612.48581 | [PDF](https://arxiv.org/pdf/2612.48581v1)

**作者:** Dmytro Babarytskyi `[一作]` (Kharkiv National University of Radio Electronics), Oleksandr Babarytskyi `[通讯]` (Military Law Institute, Yaroslav Mudryi National Law University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Object Tracking` `Anomaly Detection` `Safty and Privacy` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Video` `Text` `Multimodality` `Benchmark`

语言模型正日益将视频分析检测到的事件转化为书面报告，但它们可能陈述从未发生过的事件。本文提出了一个框架，其中事件报告的每一条陈述都要与录制数据进行核对：检测器与跟踪器将视频转换为结构化的事件日志，语言模型将报告撰写为引用某一跟踪轨迹和时间区间的断言，而一个确定性的双向验证器则删除无依据的断言、替换未能表达其断言的句子，并补充遗漏的事实。核心贡献在于该验证器，它保证对于任意模型输出和任意格式良好的日志，最终报告恰好陈述日志中的每一项事实一次，且不含其他内容，句子均与所引用的证据相关联。工程应用为头盔与高可视性背心的监测，在一个包含36个视频片段、104起事件的公开基准上进行了评估。在使用完美日志的情况下，三个开源模型在验证前产生7%–24%的错误断言，验证后为零；在使用检测得到的（不完美的）日志时，验证将错误断言从32%–39%降至27%，即感知阶段自身的误差水平。该保证在12,000条被损坏的模型输出中始终成立，且包含10,000条记录的日志可在不到一秒内完成验证。对于操作员的查询，模型撰写由代码执行的请求；其中两个模型随后能准确回答299个问题中的87%–90%，而由模型自行挑选事实时准确率仅为52%–56%。将警报以10秒视频片段而非单帧形式提供，使漏戴头盔的错误警报减少了96%。

---

## 557. MambaMolt: Low-Rank Recurrent State Truncation with Iterative SVD Update for Memory-Efficient Hybrid Mamba Inference

**arXiv ID:** 2612.48579 | [PDF](https://arxiv.org/pdf/2612.48579v1)

**作者:** Woojin Hyun `[一作]` (Gwangju Institute of Science and Technology), Sangjin Kim `[通讯]` (Gwangju Institute of Science and Technology)

**关键词:** `Machine Learning` `Computational Efficiency` `Compression` `Recurrent Neural Network` `Transformer` `Large Language Model` `Text` `Sequential`

混合语言模型通过循环层减少KV缓存的增长，但在大批量推理服务过程中，逐请求的循环状态可能占据GPU显存的主要部分，而现有的状态量化方法在反复舍入过程中存在丢失小幅更新的风险。作者观察到，循环状态的能量集中在少数奇异方向上，且这些方向在解码过程中会不断演化，同时仅凭奇异值并不能完全刻画其对未来输出的重要性。为此，他们提出了MambaMolt方法，该方法利用标量衰减与秩一写入的特性，通过增量SVD更新低秩因子而无需稠密重构，并引入读出加权截断（RWT），在模型级校准启用时考虑未来读出的重要性，同时采用逐头秩校准（HRC）依据各注意力头的敏感度分配秩，并结合数值稳定化、混合精度因子存储以及读出优先的核融合来降低解码开销。在HRC设置为Mamba-2混合模型平均秩4、Qwen3.5平均秩8时，MambaMolt在四种混合模型上每个状态元素仅需1.3–2.0个有效比特；在三种混合模型上，64K长度检索与四任务平均推理准确率与FP32状态稠密模型相比分别保持在0.25和2.0个百分点以内。在平均秩为4时，MambaMolt在Nemotron Nano 9B v2上实现了最高1.62倍的匹配批量解码加速，在Nemotron 3 Super 120B（仅效率设置）上实现了2.59倍的峰值吞吐提升，二者均以FP16状态稠密模型为基线。

---

## 558. Adapt Part of the Way: Class Text as a Prior for Few-Shot Self-Supervised Vision Models

**arXiv ID:** 2612.48575 | [PDF](https://arxiv.org/pdf/2612.48575v1)

**作者:** Daniel Shalam `[一作]` (University of Haifa), Simon Korman `[通讯]` (University of Haifa)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Domain Adaptation` `Representation Learning` `Meta Learning` `Transformer` `Contrastive Learning` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本工作针对自监督视觉编码器（如DINOv3）的局限展开研究：此类编码器虽能提供比CLIP图像塔更强的视觉表征，但缺少文本塔，因而无法在少样本适配过程中利用类别名称作为先验信息。作者提出TAP（文本锚定的部分传输，Text-Anchored Partial transport）方法，该方法通过由支持集原型估计得到的闭式正交变换，将独立预训练文本编码器输出的类别名称嵌入对齐到视觉空间，随后训练一个轻量级残差映射，将支持图像映射到其对齐后的类别名称上。在推理阶段，TAP并不完全应用该映射，而是让每个查询样本仅向映射输出移动一部分距离，同时让每个类别名称向其支持集均值移动互补的那一部分距离——作者指出，这种部分适配策略是方法有效性的关键所在。在ImageNet、其分布偏移变体以及一个标准的11数据集少样本基准上，TAP在ImageNet的1-shot设置下比线性探针高出10.0个点，且在低样本量场景和分布偏移条件下提升最为显著，而所有这些都仅使用冻结的编码器、单次短时训练且无需验证集标签即可实现。作者进一步观察到，纯文本编码器所提供的先验会随其规模增大而增强，而经图像训练得到的文本编码器（如CLIP和SigLIP2）在低样本量场景下提供的先验最强，作者并公开了代码以便复现。

---

## 559. What a Clustering Quote Is Worth: A Resolution Floor and a Sampling Certificate for Label-Free Selection

**arXiv ID:** 2612.48568 | [PDF](https://arxiv.org/pdf/2612.48568v1)

**作者:** Long Zhang `[一作]` `[通讯]` (China Satellite Maritime Tracking and Control Department), Long Zhang (China Satellite Maritime Tracking and Control Department)

**关键词:** `Machine Learning` `Optimization` `Explainability and Interpretability`

本文探讨的是无标签选择（label-free selection）问题——即为一个无标注语料库判定应返回何种分析结果——并且并非提出一种新方法，而是通过一个定价框架将答案的价值形式化。在该框架中，选择者承诺一个划分，对手从同一答案类中选取一个真实标签，价值被定义为 1 减去 R*(Π_X)，其可在 O(m²) 时间内计算，并且恰在存在一致正确的选择者时退化。作者建立了三个关键结果：其一，机会校正一致性被刻画为经由三个归一化因子读取的汉明距离陈述；当这些归一化因子不一致时，调整兰德指数（ARI）的最大最小值相对于 ARI 坐标下中点上界的超出量至多为 3 − 2√2，这是一个在每个有限 n 上都成立的代数恒等式，而无需经验性扫描；常数 0.172 被描述为该超出量的单侧舍入覆盖，而非保序阈值，这意味着差异小于它的两种读数并不保证能被区分开来，而较大的差异也可能反映的是校正效应而非信号。其二，将基集稀疏化至 m 个条目中的 s 个服从一个精确的有限样本定律，使得可以以分位数而非阶次来给出价格；所得证书在仅读取边际分布的证书中是最优的，并在 372 个真实数据行上取得了 0.4091 的平均覆盖率，而平均实际超出频率为 0.2056。其三，在单因子模型下，共享方差分量给出有效文库规模为 1/(2ρ)，其中 ρ 是一个任何单个文库都无法识别的协议属性，且扩大规模无法提升这一有效规模。由这些结果可推出三条报告规则，并提供了复现包以重新生成文中所有数值。

---

## 560. FlashIn: Fast and Accurate Image Inversion for Real-time Image Editing

**arXiv ID:** 2612.48538 | [PDF](https://arxiv.org/pdf/2612.48538v1)

**作者:** Guangzhi Wang `[一作]` `[通讯]`, Guangzhi Wang

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Computational Efficiency` `Optimization` `Diffusion model` `Generative Adversarial Network` `Image` `Text` `Benchmark`

图像反演旨在寻找一个初始噪声样本，使其经扩散模型去噪后能够重建给定图像，从而通过对同一噪声使用修改后的提示词进行去噪来实现文本引导的图像编辑。现有的迭代式反演方法由于步数较多，存在延迟高、重建误差累积的问题。作者提出FlashIn，一种面向少步生成模型的实时图像编辑学习式反演框架。FlashIn利用合成的图像—噪声对作为监督信号，在噪声空间和潜空间中对网络进行训练，并引入对抗训练以促使重建潜变量服从真实图像潜变量的分布，从而解决仅在合成对上训练时细节丢失的问题。该网络既可以在单步内预测噪声，也可以通过迭代方式逐步细化预测结果。在使用Flux.1-Schnell并采用四步反演的情况下，FlashIn在单块GPU上实现了平均1.05秒的反演与编辑时间，并在PIE-Bench上取得了31.91 dB的背景PSNR和23.9的编辑区域CLIP相似度。

---

## 561. Ariadne: An Efficient Deadlock-Free Temporal RDA with Local Tags and Interleaved Switching

**arXiv ID:** 2612.48541 | [PDF](https://arxiv.org/pdf/2612.48541v1)

**作者:** Xiangyu Kong `[一作]` (Tsinghua University), Leibo Liu `[通讯]` (Tsinghua University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization`

空间可重构数据流架构（RDA）通过将计算与数据触发执行紧密耦合来实现高吞吐量，但在需要资源共享时会带来显著开销，往往需要进行配置切换，并随着程序规模增长而出现利用率骤降的问题。时序型RDA通过时分复用执行缓解了布局压力，但许多方案依赖编译器强制的安全性保证，仍易受死锁隐患影响，例如有界FIFO使低优先级指令饥饿、共享输入通道累积部分匹配数据，最终限制了效率上限。本文提出了Ariadne，一种安全高效的时序型RDA，在资源共享条件下保证无死锁的前向进展，同时具备可扩展的标签管理和非阻塞指令切换能力。其核心运行时协议将背压时的优先级降级与标签感知的入站准入控制相结合，以消除循环等待和部分匹配停滞；接收端本地的标签命名空间使标签空间规模独立于程序大小，从而实现精确匹配、组播以及跨瓦片的可组合扩展。一种面向多周期操作的安全流水线与非阻塞切换方案允许指令在等待期间让出发射槽位并在完成时恢复，从而暴露细粒度并行性并有效隐藏长延迟。在具有高度动态触发行为的多种工作负载上的评估表明，Ariadne维持了高利用率，相比最先进的RDA实现了最高1.76倍的执行时间加速和1.62倍的每瓦性能提升，且未观察到死锁。

---

## 562. Complexity of Nash-Stable Nominations in Elections with Parties

**arXiv ID:** 2612.48522 | [PDF](https://arxiv.org/pdf/2612.48522v1)

**作者:** Katarína Cechlárová `[一作]` (Pavol Jozef Šafárik University), Jana Woitaschik `[通讯]` (Heinrich Heine University Düsseldorf)

**关键词:** `Computer Science and Game Theory` `Computational Efficiency` `Optimization`

本文研究了判定提名博弈（每一方从其成员中提名一人参加即将举行的选举，且该方的效用取决于其提名人是否获胜）是否存在纳什稳定提名这一问题的计算复杂性。作者在两个维度上扩展了已有工作，此前的研究仅限于相对多数制（Plurality）投票，并假设只要本方提名人位列获胜者之中，该方即感到满意。第一，他们考虑了三种效用模型：乐观模型（如已有工作那样）、悲观模型（仅当本方提名人是唯一获胜者时该方才满意）以及期望模型（共同获胜者均分效用）。第二，他们研究了广泛的投票规则，包括否决制（Veto）、波达计数（Borda）、Copeland^α、最大最小（Maximin）、Schulze 以及认可投票（Approval Voting）。对于这些规则中除认可投票之外的所有规则，作者证明了纳什稳定提名可能不存在，并且判定其存在性是 NP 完全的。即使每个政党的规模为常数，该困难性结果依然成立；而且对其中许多规则而言，即使选民人数为常数，结果亦然。相比之下，对于认可投票，纳什稳定提名总是存在，并且可以在多项式时间内找到。

---

## 563. CacheUp: Incremental Cache Transfer When Hybrid Language Models Take Turns

**arXiv ID:** 2612.48623 | [PDF](https://arxiv.org/pdf/2612.48623v1)

**作者:** Yuanze Xu `[一作]` (Microsoft Research), Furu Wei `[通讯]` (Microsoft Research)

**关键词:** `Computation and Language` `Computational Efficiency` `Recurrent Neural Network` `Transformer` `Large Language Model` `Text` `Sequential`

在多轮对话中，当语言模型轮流交替发言时，每一方通常需要重新处理自己缺席的那些轮次，从而产生增量式预填充（incremental prefill），延迟每次切换后的首个 token 生成。在混合架构模型中，追赶进度需要在完全注意力层中追加键值（key-value），并在每个循环层中更新固定大小的状态。作者提出了 CacheUp，它让回归的模型能够直接利用搭档模型的激活值来更新自身缓存，而无需对缺席轮次执行完整的前向传播。在门控 DeltaNet 层中，回归模型通过对转换后的输入运行递推来推进自身状态；而在完全注意力层中，作者发现常用于传输键值的线性映射会压缩键的范数，并使注意力从被传输的 token 上偏移；CacheUp 通过按注意力头恢复键的范数，并在冗长重复的片段内锐化注意力来解决这一问题。在三组 Qwen3.5 模型配对和三组任务上，CacheUp 与增量式预填充的平均差距仅为 1.44 分，优于所有缓存传输基线方法。当由更大的 Qwen3.5 模型接管较小模型时，在 32K token 的历史、缺失 4K 或 16K token 的情况下，CacheUp 在首 token 生成时间上相比增量式预填充实现了 5.13–11.80 倍的加速。

---

## 564. From Mind to Action: Reinforcement Fine-Tuning based E-commerce Customer Behavior Prediction with Theory of Mind

**arXiv ID:** 2612.48600 | [PDF](https://arxiv.org/pdf/2612.48600v1)

**作者:** Chunkit Chan `[一作]` (Amazon Inc.), Yangqiu Song `[通讯]` (Amazon Inc.)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Recommendation System` `Transformer` `Large Language Model` `Reinforcement Learning` `Supervised Fine-Tuning` `Text` `Benchmark`

现有的电子商务客户行为理解方法大多依赖任务专用架构和浅层行为模式，忽视了支撑客户决策的结构化心理状态推理。为弥补这一空白，作者提出了ECommerceToM——一个全面的心理理论（Theory-of-Mind）基准，它采用信念-愿望-意图（BDI）框架对客户心理状态进行系统标注，并支持在源自ECInstruct基准的六类多样任务上进行评估。在该基准的基础上，作者进一步提出了BDI增强的强化微调（RFT）框架，通过引入结构化心理状态监督来提升推理能力及在各类电商任务间的可迁移性。实证结果表明，显式建模客户心理状态能够在ECInstruct的多种任务上持续超越当前最优基线，尤其是在涉及电商领域内未见商品和指令的域内及分布外设置中，性能提升尤为明显。

---

## 565. Dutch ModernBERT: Pretraining, Design Ablations, and Text-and-Data-Mining Opt-Out Filtering

**arXiv ID:** 2612.48583 | [PDF](https://arxiv.org/pdf/2612.48583v1)

**作者:** Yeb Havinga `[一作]` `[通讯]`, Yeb Havinga

**关键词:** `Computation and Language` `Data-Centric Learning` `Computational Efficiency` `Hyperparameter Search` `Representation Learning` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

本文提出了 dmbert，即四个 1,024 token 长度的荷兰语 ModernBERT 编码器（2.3 亿和 3.17 亿参数），使用 JAX/Flax 在约 1620 亿 token 上从头预训练，训练语料为荷兰语 CulturaX 语料库，或经过退出（opt-out）过滤的荷兰语 FineWeb-2 子集——该子集排除了带有机器可读文本与数据挖掘保留声明的领域，并对个人数据模式进行了遮蔽。在 2.3 亿参数规模上进行预注册消融实验表明，一套极简的训练方案——包括 15% 的单 token 掩码、两遍式"预热-稳定-衰减"调度，以及采用 float32 注意力 logit 并配合 10⁻⁴ 掩码 token z-loss 以保障 bfloat16 数值稳定性——在下游微调任务上可与更复杂的替代方案持平甚至更优，这些替代方案包括跨度去噪混合、多头去噪器、低掩码率冷却阶段、指令掩码衰减阶段以及语料复水处理。作者报告称，在 2.3 亿参数规模下，使用经退出过滤的 FineWeb-2 语料库而非 CulturaX 进行训练，会使 NLI、问答和命名实体识别得分下降 1.7–3.0 分，其中约一半的性能退化可归因于语料库选择本身，另一半则归因于退出过滤操作；然而，当在同一过滤语料库上扩展至 3.17 亿参数时，几乎全部性能差距得以恢复，从而得到一个可公开获取、且未检测到训练文档记忆现象的荷兰语编码器。

---

## 566. Same Event, Different National Images: National Bias in LLM-Generated News

**arXiv ID:** 2612.48565 | [PDF](https://arxiv.org/pdf/2612.48565v1)

**作者:** Yani An `[一作]` (Beijing Language and Culture University), Pengyuan Liu `[通讯]` (Beijing Language and Culture University)

**关键词:** `Computation and Language` `Safty and Privacy` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

国家形象塑造着一个国家的国际声誉与国际关系，而新闻报道在其建构过程中发挥着核心作用。随着大语言模型（LLMs）日益参与新闻生产，其报道中的国家形象偏见亟需系统研究；然而现实新闻往往将国家身份与事件特征相互混杂，使此类偏见难以分离，且直接提问能否揭示这种偏见仍不明确。为应对上述挑战，作者构建了NICE（国家身份反事实事件）数据集，这是一个以真实世界事件为基础并包含虚构事件的受控数据集，涵盖22个新闻领域；同时提出了NIBE（国家形象偏见评估）框架，将定量评估与新闻叙事分析相结合，考察六个大语言模型如何描绘七个国家。通过保持事件事实与结果不变，研究发现各模型中普遍存在系统性的国家形象偏见，且偏见程度因模型和事件情境而异，在负面结果情形下尤为显著；直接提问仅能部分捕捉这种偏见。进一步分析表明，生成新闻中所呈现的国家形象与公众认知之间的整体一致性有限。这些发现凸显了在人工智能辅助的新闻生产中检测和防范国家形象偏见的必要性。

---

## 567. Universal 8 KB Codebooks for On-the-Fly Edge LLM Weight Synthesis

**arXiv ID:** 2612.48589 | [PDF](https://arxiv.org/pdf/2612.48589v1)

**作者:** Mubarek Mohammed `[一作]` `[通讯]`, Mubarek Mohammed

**关键词:** `Hardware Architecture` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

这项硬件-机器学习协同设计研究针对单批次自回归大语言模型解码中的内存带宽瓶颈，提出了一种权重合成方法，以片上计算换取DRAM带宽：解压后的权重从一个极小的查找表中瞬时流入计算单元，因而适用于FPGA和边缘处理器。在参数量从0.5B到32B的Qwen2.5系列模型上，作者首先论证了常见替代方案为何不可行：跨层矩阵回归会因层间近正交性导致训练后崩溃，困惑度超过150,000；k-means索引本身已达到99.5%的熵最优性（使rANS/哈夫曼硬件变得多余）；零样本结构化MLP剪枝对3B模型的损害远大于向量量化。所提出的方法Universal 8 KB INT8 Vector-GPTQ（P0）采用无乘法的Block-64沃尔什-哈达玛变换消除权重离群值，并将符号对称性折叠为对置极性12位编码，从而仅用单个8 KB INT8字典即可合成整个Transformer中所有层的权重。在Qwen2.5-3B-Instruct上，P0实现5.32倍压缩至994.2 MiB——可容纳于单个1 GiB边缘FPGA的LPDDR4存储体中——同时保留72.5%的ARC-Easy准确率（仅下降1.0%）和9.11的WikiText-2困惑度（增加0.99）。验证涵盖三种配置：在Intel MAX 10 DE10-Lite FPGA实片上，使用2,481个逻辑单元对262万权重实现了比特精确合成，独立的Agilex 5预测表明可达每秒13.43个token；在Apple M4 Mac Mini（16 GB）的Metal GPU上，3B解码达到每秒72.47个token，相比FP16加速4.33倍，并预测32B推理仅需10.91 GiB；SystemVerilog RTL综合显示，冻结的P0结合rsLoRA可将通过率较FP16提升1.5倍（6/15对4/15），同时将WikiText-2困惑度从8.46改善至8.41。

---

## 568. When Do All Schedules Agree on Boundedness? A Dimension Dichotomy for Integer Affine Maps

**arXiv ID:** 2612.48561 | [PDF](https://arxiv.org/pdf/2612.48561v1)

**作者:** Rui Tang `[一作]` (OpenAsk), Yichi Zhang `[通讯]` (NYU Stern)

**关键词:** `Computational Complexity` `Computational Efficiency`

本文研究如下问题的计算复杂度：对于一串整数仿射映射，判断其所有可能的排列（调度）在从同一整数点出发时是否都能使轨道保持有界，或者是否存在某个调度产生无界轨道。作者证明，在直线上，判断所有调度是否在一致性有界性上达成一致是 PSPACE-完全的——无论针对给定点还是针对所有起始点；而在平面上，该问题变为不可判定。这两个一致性问题在每一个不小于二的固定维数下都是可枚举集补集的完全问题。要排除所有起始点，其关键困难在于初始值可以编码一个已经在进行中的计算；在直线上，作者用一次整数更新检查两个相邻的瓦片，并证明起始值至多能在一行内隐藏错误，而在平面上，一个固定的重置配合秩一线性部分会放大每一次失败的词比较。在直线上，所有映射可以共享同一个斜率 B，该构造还给出了无约束折扣和问题的 PSPACE-完全性，其中折扣为 1/B、目标值为零，输入底数 B 是以一元方式给出的 2 的幂，权重为二进制整数且其中有一个负数、其余均为正数。经过一个平移变换，对于使用正权重达到某个整数的问题也得到相同的复杂度。

---

## 569. A Knowledge-Based Framework for Topology-Aware Security Assurance in Mobile Networks

**arXiv ID:** 2612.48555 | [PDF](https://arxiv.org/pdf/2612.48555v1)

**作者:** Jana Elfeky `[一作]` (Cyshield Company), Mohamed Elhamahmy `[通讯]` (Arab Academy for Science, Technology and Maritime Transport)

**关键词:** `Networking and Internet Architecture` `Safty and Privacy` `Anomaly Detection` `Classification` `Graph`

现代移动网络跨越多个代际、网络域和信令协议，给资产发现与安全保障带来日益严峻的挑战。为此，本文提出一种基于知识的框架，通过共享知识库将电信资产发现、安全控制评估、拓扑感知风险分析与确定性修复整合为一体，综合运用网络探测、服务指纹识别和电信信令观测，并采用一阶逻辑对网络资产进行分类并识别其通信关系。基础设施脆弱性与信令测试结果用于计算本地风险评分，同时利用图可达性和接口耦合度估计潜在的下游影响，并将已识别的安全发现映射至相应的修复与验证流程。在受控的互联测试床上开展的评估检测出全部18个网络功能实例，其中14个被正确分类，在9个参考角色中正确解析出7个，分类精确率为1.00，宏平均F1值为0.778；对于其余4个实例，分类器因缺乏足够的区分性证据而拒绝赋予角色。13个安全控制测试用例的全部39次基线执行均产生了确定性结论，对复评策略的对比分析表明，通过影响范围界定与阶段绑定有望减少不必要的探测。

---

## 570. A Linear-Time 2-Approximation for Shortest Common Superstring

**arXiv ID:** 2612.48551 | [PDF](https://arxiv.org/pdf/2612.48551v1)

**作者:** Ryosuke Yamano `[一作]` (University of Tokyo), Tetsuo Shibuya `[通讯]` (University of Tokyo)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Text`

最短公共超串（SCS）问题要求找到一个最短的字符串，使其包含给定字符串集合中的每一个字符串作为其子串。经典的贪心算法可在**线性时间**内求解 SCS，长期以来人们 conjecture 该算法能达到 2-近似比，但这一猜想最近被推翻，目前已知贪心算法的近似比介于 2.4 与 3 之间。OpenAI 最近提出了一个多项式时间的 2-近似算法，但其直接实现在最坏情况下至少需要三次方时间。本文提出了首个线性时间的 2-近似 SCS 算法，从而实现了已被推翻的"贪心超串猜想"本应蕴含的线性运行时间与 2 倍近似保证的结合。

---

## 571. Can an Optimizer Correct Its Own Mistakes? Why Better Predictions Do Not Always Lead to Better Training

**arXiv ID:** 2612.48558 | [PDF](https://arxiv.org/pdf/2612.48558v1)

**作者:** Anis Radianis `[一作]` `[通讯]` (Qluon), Anis Radianis (Qluon)

**关键词:** `Artificial Intelligence` `Optimization` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

在语言模型微调过程中，优化器可以利用过去的预测误差来修正其对某个训练步将带来多大损失变化的预估，由此引出一个问题：更准确的预估是否真的能帮助优化器为下一步选出更好的学习率。由于比较完整的训练过程会使这一问题变得含混——一个决策可能改变后续许多动作——作者通过135组配对的200步训练来研究该问题，使用三个语言模型在AG News上进行实验，每对中一次运行采用原始预估，另一次采用修正后的预估，并在相同的记录状态下进行测试，以确定重现修正后运行所需的最小修正集合。该证明假设训练是确定性的、输入相匹配，且预估仅通过动作影响训练；动作在59组中出现了差异，其中35组仅需一处修正即可，但这35组中有21组在若干步上仍存在差异。在这个探索性子集中，更准确的预估在17例中有3例导致更高的主验证损失，而较不准确的预估在18例中有10例导致更低的损失，且两组中各有八对在两个验证集上均有改善。作者还推导出为重现两次运行所需不同的预估选择的最小数目，发现在两个较大的模型上，42组存在动作差异的配对中有33组仅需一处不同的选择即可。其核心贡献是一种精确的检验方法，用于判定两次已完成的运行在何种情况下能够揭示单个预估选择对最终损失的影响，从而表明：预估可以正确预测当前更新的影响，却仍使优化器为下一步选出更差的学习率，因此评估某一修正需要追溯它改变了哪个决策以及该决策如何影响训练。

---

## 572. Equivalence of Quantum Rank-Metric Codes from Gabidulin Spaces and Paired Twists

**arXiv ID:** 2612.48546 | [PDF](https://arxiv.org/pdf/2612.48546v1)

**作者:** Ryutaroh Matsumoto `[一作]` (Institute of Science Tokyo), Ferruh Özbudak `[通讯]` (Sabancı University)

**关键词:** `Information Theory` `Physics Related`

本文研究了当两个具有经典等价校验空间的最优量子秩度量码在保持每个泡利误差秩的 Clifford 操作下何时也等价，并证明前一个条件并不蕴含后一个条件。对于至少两层的情形，作者确定了误差标签上的所有诱导映射，并对方形布局中位于维数为 ℓ 的一步 Gabidulin 码经典轨道内的各向同性校验空间进行了分类，其分类判据涉及多项式输出上的一个对称形式及其输入上的一个交错形式。文中给出了在输出上具有固定缩放迹形式且（当 ℓ ≥ 2 时）两组基均为自由的等价类数目的渐近公式；对于秩距离为三的 [[32,16]]₂ 码，第一步和第三步经典轨道中的各向同性成员各产生 3815 个秩-Clifford 等价类。对于矩形布局，作者由两个各含 ℓ 个系数的分块构造加法校验，其中第二个分块为 ητ(a)A，这里 η 为扭（twist），τ 为域自同构，A 为混合矩阵；在扭范数在输入域上的次数大于 ℓ 的条件下，作者证明在特征二的未加权一步族中固定 τ 时，经典等价与秩-Clifford 等价相重合，且恰好当某个 Frobenius 幂将扭范数和混合矩阵分别映到它们各自的对应物时成立。在作者给出的秩距离为三的 [[50,10]]₈ 码例子中，τ 的两种选取分别产生 560336 个互不相交的等价类，总计 1120672 个类。

---

## 573. Sleep Is All You Need

**arXiv ID:** 2612.48527 | [PDF](https://arxiv.org/pdf/2612.48527v1)

**作者:** Jiacheng Zheng `[一作]` `[通讯]` (Tianjin University), Jiacheng Zheng (Tianjin University)

**关键词:** `Machine Learning` `Optimization`

本文研究一类调度问题：程序员面对一个有限的软件缺陷队列和一个截止日期，每个时间步只能解决一个问题，且每个未解决的问题都会产生单位惩罚。作者提出了 SLEEPER——一种调度策略，当继续搁置一个额外问题所对应的期望成本超过一次修补的成本时，才唤醒程序员，并在评分前的最后一次更新时进行决策。该最优策略可由每个时间步的单一阈值实现。作者证明，当某个问题在一次发布后仍然存活的概率不超过修复它的相对成本时，在整个项目期间保持"睡眠"状态即为最优；并且在平均进展速率固定的条件下，将问题集中一并解决的发布方式可能使提前唤醒成为最优选择。在一个包含十二个问题、修复相互独立的合成基准测试上，SLEEPER 使用了 2.43 个人工补丁，在 96.36% 的项目中清空了队列，相比最优的固定闹钟策略将期望损失降低了 11.97%，且训练过程中无需任何唤醒样本。

---

## 574. ReconViaGen-Agent: Enhancing Open-Weight VLMs for Editable Scene Reconstruction

**arXiv ID:** 2612.48539 | [PDF](https://arxiv.org/pdf/2612.48539v1)

**作者:** Yingbo Xiao `[一作]` (GenuX), Xiaoguang Han `[通讯]` (GenuX)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Depth Estimation` `AI Code Assistant` `Data-Centric Learning` `Transformer` `Vision Language Model` `Agentic AI` `Supervised Fine-Tuning` `Image` `Multimodality` `Mesh` `Benchmark`

本工作聚焦于利用开放权重视觉语言模型将室内场景重建为完全可编辑的可执行程序这一挑战，此前该类模型在几何精度方面一直落后于封闭模型。作者观察到，从零开始编写刚性自由形态物体的代码尤为困难，因为此类物体难以用代码表达，且需要大量"渲染—比对"迭代才能逼近目标。他们提出应由专门的三维模型来生成这些物体，从而使视觉语言模型能够专注于房间结构、含运动部件的物体、材质与光照。为此，他们提出了 ReconViaGen-Agent——一个在不修改模型权重的情况下增强开放权重视觉语言模型场景重建能力的框架，并构建了 ReconSceneNet 数据集，该数据集将真实 RGB-D 观测与完整网格及经过几何验证的位姿配对，覆盖 1,000 多个室内场景中的 61,062 个物体实例。该数据集被用于微调 ReconViaGen-Occ 的位姿分支，这是一个从 RGB-D 视图生成带位姿网格的物体模型，在 SCANnotate++ 和 ADT Static 基准上取得了当前最优的表面精度。随后，该框架对网格位姿施加几何对齐以匹配输入视图，之后由编码智能体基于逐物体误差反馈，围绕对齐后的网格构建场景的其余部分。在 ScanNet++ 房间上的评估表明，ReconViaGen-Agent 为 DeepSeek-V4.1-Flash 和 Mistral 5 Flash 均提升了两方面的渲染质量与深度精度。

---

## 575. Minimax Universal Encoder Libraries

**arXiv ID:** 2612.48516 | [PDF](https://arxiv.org/pdf/2612.48516v1)

**作者:** Dier Tang `[一作]` (University of Hong Kong), Xinjie Yuan `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Optimization` `Representation Learning` `Computational Efficiency` `Image` `Tabular`

本文针对单一编码器在有限信息预算下训练时可能丢弃其他下游任务所需信息这一问题，提出了通用编码器库（universal encoder libraries）——即维护少量编码器，并在任务出现时选择其中最合适的一个——其目标是最小化各任务上最坏情形的超额对数损失。该方法首先依据界定附加损失的共享代价对任务进行分组，并推导出所需编码器数量的界；随后通过线性规划计算每个编码器，且其最优性间隙可证明趋于消失。该框架保证新任务能以一定概率复用已有编码器；当复用失败时，通过对库中已学表示进行重加权所能服务的任务数量呈指数级多于仅靠编码器本身所能服务的数量，而只有在两种策略均失效时才需要微调——在任务独立同分布的温和条件下，第 n 个新任务需要微调的概率为 o(1/n)。仿真验证了主要定理，结果与理论预测高度吻合；在图像和人口普查数据上，该方法达到每一目标损失所需的编码器数量平均比现有最优方法少 30% 和 26%，同时有 88% 的新任务无需对库作任何改动即可服务。

---

## 576. ICLDuo: Dual-System Robotic In-Context Learning via Human-to-Robot Video Translation

**arXiv ID:** 2612.48670 | [PDF](https://arxiv.org/pdf/2612.48670v1)

**作者:** Ziyu Wei `[一作]` (Beihang University), Si Liu `[通讯]` (Beihang University)

**关键词:** `Robotics` `Robotic Intelligence` `Generation` `Data-Centric Learning` `Vision-Language-Action Model` `World Model` `Video` `Image` `Sequential` `Multimodality` `Benchmark`

人类演示视频为机器人情境学习提供了超越单纯语言描述的丰富任务信息，但端到端策略通常需要带动作标注的人机视频配对数据，成本高昂；而基于智能体的系统在将演示转化为文本或动作规划的过程中可能丢失运动细节。为了解决这些局限，作者提出了ICLDuo——一种双系统框架：其中ICLDuo-Brain根据机器人的初始观测将人类演示视频转化为与场景对齐的机器人参考视频，随后ICLDuo-Act利用该参考视频与实时观测联合预测未来帧和动作块。这种分离方式使Brain能够从人机视频配对中学习，而Act则从机器人视频-动作轨迹中学习，从而将两种学习信号解耦。作者还构建了SceneDuo数据集，其中包含多个共享同一初始场景的任务，旨在鼓励模型遵循演示。在七项未见过的RoboTwin任务上，ICLDuo取得了60.05%的平均成功率，比最强基线高出13.10个百分点；在评估场景定位、轨迹理解和指令遵循的三项真实世界任务中，其成功率分别比最强基线提升40.0、10.0和33.3个百分点。消融实验表明，各模块的独立预训练带来了互补增益，并证实基于机器人视频的条件的效果优于基于文本的方案以及直接输入人类视频的方案。

---

## 577. A Proof Search based Decision Procedure for Pseudo-transitive and Pseudo-dense Modal Logics

**arXiv ID:** 2612.48662 | [PDF](https://arxiv.org/pdf/2612.48662v1)

**作者:** Lutz Straßburger `[一作]` `[通讯]` (Laboratoire d'Informatique de l'Ecole Polytechnique, Centre National de la Recherche Scientifique, Institut Polytechnique de Paris), Lutz Straßburger (Laboratoire d'Informatique de l'Ecole Polytechnique, Centre National de la Recherche Scientifique, Institut Polytechnique de Paris)

**关键词:** `Logic in Computer Science`

本文考虑在K的基础上通过添加公理 □^m A → □^n A 而得到的经典模态逻辑，其中当 m < n 时该公理称为伪传递的，当 m > n 时称为伪稠密的。针对这两种情形，作者给出了基于单侧标记演算的证明搜索算法，并证明该搜索总是终止，从而或者给出给定公式的证明，或者给出一个有限的反模型。对于伪传递逻辑，证明搜索会引入一种可能不健全的回环，从而可能得到不正确的结果；当算法陷入这种情形时，它会学习一个小的可证 sequent 以避免继续向前推进，并且由 Kruskal 定理可知这种情形只会有限次地发生。对于伪稠密逻辑，则不需要这样的学习机制——模态深度上的一个界就足以保证终止性。本文还讨论了同时存在多个此类公理的情形。

---

## 578. "No Errors Found": Review Verdicts Shift the Threshold at Which Large Language Models Flag Medical Errors

**arXiv ID:** 2612.48673 | [PDF](https://arxiv.org/pdf/2612.48673v1)

**作者:** Nahid Hossain `[一作]`, Md Faisal Kabir `[通讯]`

**关键词:** `Computation and Language` `Classification` `Anomaly Detection` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data` `Electronic Health Records` `Benchmark`

大型语言模型正日益被提出用于对临床病历中的错误进行二次核查，然而现有基准测试忽略了实际部署中随病历一同出现的作者、签名与审核状态等信息，而要求数据本地化处理的卫生系统则需要开放权重模型。作者采用一项受控实验，在仅改变一个无信息量的元数据头、而文本、任务与模型均保持不变的条件下，运用信号检测论将辨别力（区分错误文本与正确文本的能力）与判断标准（标记错误的倾向性）分离，并以析因设计将结论（verdict）本身与审核者身份的效应分离。在19种开放权重配置、4,182段源自检查的文本和255万条回复中，他们发现：一个"已批准"的元数据头使全部16种有响应的配置都更不愿意标记错误，而"疑似存在错误"的元数据头则产生相反效果；在16种配置中有11种，"已批准"所改变的决策数多于完全相同重跑所改变的决策数，而后者即便在贪婪解码下也仍有高达15%的波动。在具备辨别能力的10种配置中，"已批准"使判断标准上升0.18（95%置信区间0.13–0.24），而辨别力在统计学上保持等同；"未发现错误"的元数据头使敏感度下降4.6个百分点；由于平衡准确率略有上升，基于准确率的评估会无意中奖励这种偏移。该效应由结论内容而非签名身份所驱动，在自由文本、FHIR、JSON和HL7 v2等格式中均如此，即使将结论归于软件亦是如此；两种简单的缓解措施被证明并不充分：系统消息未能使模型与该元数据头效应隔离，而要求忽略元数据头的指令仅消除了42%的"已批准"偏移。作者据此得出结论：向检测器展示先验结论，恰恰会在错误已通过一道核查之后使其最为松懈，因此建议将上游审核结论对下游错误检测模型予以屏蔽。

---

## 579. Applications and Extensions of Heuristic Learning: Joint Optimization and Incremental Module Replacement in Robotics and Computer Vision

**arXiv ID:** 2612.48653 | [PDF](https://arxiv.org/pdf/2612.48653v1)

**作者:** Jiachen Zeng `[一作]` (Nanjing University), Xiaoxiao Long `[通讯]` (Nanjing University)

**关键词:** `Robotics` `Object Tracking` `Pose Estimation` `Optimization` `Computational Efficiency` `Robotic Intelligence` `AI Code Assistant` `Large Language Model` `Agentic AI` `Video` `Benchmark`

本文基于启发式学习（Heuristic Learning）这一由余家怡提出的框架——该框架让编码智能体研究执行轨迹并将反馈驱动的改进直接编码进求解器——并将其应用于四个领域：运动重定向、机械臂规划、多目标跟踪和相机运动估计。作者对该方法提出了两项扩展：跨模块联合优化，即依据任务结果对程序组合进行评估，而不在模块之间传递梯度；以及增量式模块替换，即在相同输入上比较不同实现，以确定哪些决策可由更简单的规则接管、哪些能力必须予以保留。这两项扩展被封装为一个可复用的智能体技能（Skill），将反复出现的失败与诊断实验配对。作者报告称，经大语言模型适配后，重定向器仅用一次修改即可迁移到新机器人上；在留出布局上，规划器经五次大语言模型修改后的平均求解时间低于仅经一次修改后的水平。在一项包含17段室内视频的相机运动估计基准测试中，一个758行的几何求解器在两个CPU核心上运行，其平均绝对轨迹误差比WildPose（一个拥有10.45亿参数、在A10 GPU及四个CPU核心上运行的网络）低34.25%，同时推理速度为WildPose的6.42倍。

---

## 580. Rethinking Visual Document Retrieval with Agentic Search using Learned Sparse Representations

**arXiv ID:** 2612.48794 | [PDF](https://arxiv.org/pdf/2612.48794v1)

**作者:** Tz-Huan Hsu `[一作]` (University of Waterloo), Jimmy Lin `[通讯]` (University of Waterloo)

**关键词:** `Information Retrieval` `Retrieval` `Representation Learning` `Large Language Model` `Agentic AI` `Image` `Text` `Multimodality` `Benchmark`

本文研究了基于倒排索引的学习型稀疏检索是否足以支撑面向视觉文档的高效智能体式检索，旨在解决稀疏检索与稠密检索之间长期存在的效能差距问题。作者将Piika——一个最初为文本设计的基于BM25的检索智能体——扩展为可在学习型稀疏表示构成的倒排索引上运行，用于视觉文档检索，使其能够检索页面图像并对其进行裁剪以实现细粒度查看。实验采用GPT-6.1-Terra作为语言模型、V-SPLADE-Efficient作为稀疏表示，结果表明扩展后的Piika在ViDoRe v1基准上与强单轮稠密检索基线相当，并在更具挑战性的ViDoRe v2及分布外查询集上超越这些基线。相对于单轮V-SPLADE-Efficient，性能提升最大的是包含非英语查询的查询集，在这些集合上稀疏检索与稠密检索之间的效能差距最为显著。总体而言，实验结果表明，基于倒排索引的学习型稀疏检索能够支持面向视觉文档的高效智能体式检索，通过智能体式交互而非依赖稠密嵌入空间来缩小与稠密检索器的差距。

---

## 581. Beyond Shared Context: Infrastructuring Human-Agent Work

**arXiv ID:** 2612.48754 | [PDF](https://arxiv.org/pdf/2612.48754v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Agentic AI` `Text`

本文考察了人机协作如何通过共享的、以人为本的抽象（如目标与规格说明）得以持续，在这类抽象中同一内容可以被以不同方式呈现，团队也能围绕其构建自己的工具，而不必受限于常规应用程序。作者通过对"Assembly"这一反思性案例研究的分析——该环境是一个于2026年搭建的、基于代码仓库的实验性人机协作环境，研究历时九个月——他们利用仓库记录、工作产物、讨论以及项目成员的反思，剖析了基础设施化（infrastructuring）的过程，包括共享约定的协商、呈现与写作工作流的复用与改造、目标与工具之间的连接，以及共享文件未能完全捕捉的依赖关系的维系。研究发现，尽管兼具人类可读与机器可读特性的文件支持了工具的挪用以及个人与共享工具的开发，但它们并不能确保共享意义；协作的维系依赖于专业知识、讨论与判断力。作者区分了表征之间的操作性关系、解释性关系和社会性关系，并强调了"关系策展"（relationship curation）这一工作——即对保留、重新协商或允许分化的关系作出情境化的判断。作者主张，协作式人工智能系统应支持对此类关系进行检视和有目的的重新配置，而非假定存在普遍同步或自主维护。

---

## 582. Lightning-GS: Geometry-Guided LiDAR-Camera 3D Gaussian Splatting for Novel View Synthesis

**arXiv ID:** 2612.48734 | [PDF](https://arxiv.org/pdf/2612.48734v1)

**作者:** Yang Liu `[一作]` (Genisom AI), Xiang Gao `[通讯]` (Genisom AI)

**关键词:** `Robotics` `Generation` `Data Synthesis` `Pose Estimation` `Depth Estimation` `Autonomous Driving` `Optimization` `Gaussian Splatting` `Simultaneous Localization and Mapping` `Image` `Point Cloud` `Multimodality`

本文研究了基于三维高斯泼溅（3D Gaussian Splatting）的高保真实感三维场景重建与新视角合成问题，指出传统流程依赖计算开销较大的运动恢复结构（SfM）来估计相机位姿并初始化场景几何，而激光雷达-相机系统则可直接利用已有的运动轨迹与点云。然而，即便初始化精确，光度优化仍可能使高斯点偏离实测表面，以补偿监督信号或传感器对齐中的误差。为解决这一问题，作者提出了Lightning-GS，一种离线三维高斯泼溅框架，通过三个关键机制在整个重建过程中融入激光雷达几何信息：一是使高斯采样适应局部表面几何，并对中心点位移施加方向相关的约束范围；二是将地图投影到训练视角以校正语义掩码，并在深度监督中剔除被遮挡的点；三是执行时空自标定，同时考虑共享的外参与时间同步误差以及各帧特有的轨迹误差。在公开数据集以及跨多种平台采集的真实数据上开展的大量实验表明，与现有方法相比，Lightning-GS在表面覆盖度和几何一致性方面更为优越，能够实现更高质量的新视角合成。

---

## 583. Cache Once, Adapt Loops in Looped Diffusion Language Models

**arXiv ID:** 2612.48709 | [PDF](https://arxiv.org/pdf/2612.48709v1)

**作者:** Qi Lu `[一作]` (Tsinghua University), Yuhua Jiang `[通讯]` (Tsinghua University)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Diffusion model` `Text`

本文研究了循环扩散语言模型中默认解码方式的低效问题：在每个去噪步中，一个共享的层块会被循环运行若干次，但解码器在每一步都重新开始循环，并为每次循环维护缓存，尽管相邻步之间往往只有少数几个词元发生变化。作者发现，自回归循环模型中所采用的补救方法——减少循环次数并读取最深层缓存——在此设定下失效，因为从噪声重新出发的词元从该缓存中获益远少于从上一步延续的词元，甚至可能受到损害。他们提出了 COAL（Cache Once, Adapt Loops），一种无需训练的解码器，它跨步传递循环状态，每层只保留一份缓存副本，仅在状态尚未稳定时才增加循环次数，判断依据是状态的变化量或新提交词元的惊讶度；对于由自回归模型转换而来、其已提交词元编码下一个词元的模型，COAL 则缓存前两次循环而不传递状态。通过对模型三项属性的简短探测，即可为新模型配置 COAL。在数学推理和代码生成任务上对 Basil 与 ALoDLM 设定进行评估，汇总准确率差异介于 -0.9 至 +0.5 个百分点之间；在 LDLM 的语言建模任务上，每词元损失变化最多为 0.003；与此同时，COAL 在两类块状模型族上减少了顺序层数，并在全部三类被评估的模型族上降低了 KV 存储开销。

---

## 584. Steerable convolution kernels for a single linear operator: an elementary linear-algebraic account

**arXiv ID:** 2612.48701 | [PDF](https://arxiv.org/pdf/2612.48701v1)

**作者:** Viacheslav Dudar `[一作]` (Taras Shevchenko National University of Kyiv), Vladimir Semenov `[通讯]` (Taras Shevchenko National University of Kyiv)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Convolutional Neural Network` `Image`

本文探讨的问题是：当一族卷积核作用于图像块时，在何种条件下，变换后图像块上的响应与原始图像块上的响应之间，对每一个图像块都由一个固定的线性变换矩阵 Λ 相联系。作者给出了对作用于图像块的给定线性算子 A，所有可行矩阵 Λ 的完整刻画，同时给出了实现每一个此类 Λ 的核族所构成的线性空间。结果表明，可行的 Λ 恰好是 A 在其不变子空间上限制的表示矩阵，其若当结构由一个简单的分块计数判据确定；在忽略基变换的意义下，每一个可行的 Λ 都可分解为 A 的最小多项式的不可约因式的幂的伴随矩阵的直和，而相应的核族则通过 Krylov 链显式给出。该分析仅依赖于初等线性代数，并不要求 A 可逆、可对角化或属于某个群。作者指出，这一若当结构判据是关于不变子空间的一个经典事实，并且对于有限格对称群而言，所得的核与可操纵卷积神经网络中的核相一致；文中包含了若干具体算例，涉及 3×3 图像块的翻转与旋转、二者的组合以及一种六边形邻域，本文可作为对第一作者学位论文中结果的自洽英文阐述。

---

## 585. Beyond Face Replacement: Advancing Virtual Humans for Facial De-Identification

**arXiv ID:** 2612.48671 | [PDF](https://arxiv.org/pdf/2612.48671v1)

**作者:** Paulo Ricardo Knob `[一作]` (Pontifical Catholic University of Rio Grande do Sul), Soraia Raupp Musse `[通讯]` (Pontifical Catholic University of Rio Grande do Sul)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Safty and Privacy` `Data-Centric Learning` `Image` `Benchmark`

本工作研究了面部去标识化这一挑战，旨在保护个人隐私的同时保留计算机视觉任务所需的有用面部特征，具体而言，采用身份保持方法，通过扩展一种先前方法——即用逼真的三维虚拟人脸表征替换原始面部图像——来实现该目标。其核心机制在于持久化保存这些虚拟人脸并将其作为身份代表，从而在不存储真实生物特征数据的情况下实现人脸识别。在实验中，作者证明即使经过修改的虚拟人脸仍能以较高精度与其真实对应人脸保持一致，并采用两种图像比较指标表明虚拟人脸可作为身份保持型面部匿名化的一种可行方案。此外，作者还发布了一个虚拟人脸数据集，供该领域的其他研究者使用。

---

## 586. Hiding in Plain Sight: Test-Time Invisible Watermark Attack in Feed-Forward 3D Gaussian Splatting

**arXiv ID:** 2612.48688 | [PDF](https://arxiv.org/pdf/2612.48688v1)

**作者:** Yang Chen `[一作]` (Jilin University), Yap-Peng Tan `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Adversarial Attack` `Safty and Privacy` `Generation` `Gaussian Splatting` `Image`

前馈式三维高斯泼溅（Feed-forward 3D Gaussian Splatting）能够从稀疏的上下文视角快速合成新视角，但其易获取性也带来了内容被未经授权篡改的安全风险。现有的三维高斯泼溅水印方法主要关注所有者侧的保护，即在训练或微调过程中嵌入所有权水印，而攻击者侧的场景在很大程度上尚未被探索——即攻击者无需修改公开部署的前馈模型即可注入未经授权的水印。为填补这一空白，本文提出了TWGS-Attack，这是首个针对前馈式三维高斯泼溅的测试时不可见水印攻击方法：施加在输入上下文视角上的隐蔽扰动被伪装成普通用户输入，从而使冻结的模型忠实地渲染出被攻击的新视角。该方法构建了基础攻击与隐蔽攻击两种变体，并提出了一种具有隐蔽性保持优化的对抗水印，以在水印解码精度与渲染保真度之间取得平衡。在RealEstate10K和ACID数据集上的实验在各种攻击设置下均一致地实现了超过90%的比特准确率，同时保持了视觉质量；进一步在图像失真以及跨视角、跨模型泛化场景下的评估验证了该攻击的鲁棒性，揭示出前馈式三维高斯泼溅系统中存在的一项严重威胁。

---

## 587. Who Gets to Decide? Generative AI and Occupational Jurisdiction in UX Practice

**arXiv ID:** 2612.48682 | [PDF](https://arxiv.org/pdf/2612.48682v1)

**作者:** Prakash Chandra Shukla `[一作]` (University of Kansas), Paul C Parsons `[通讯]` (Purdue University)

**关键词:** `Human-Computer Interaction` `Text`

生成式人工智能如今使产品团队中的各类同事都能生成界面与原型，为UX职业角色的协商创造了新的契机。作者以职业管辖权（occupational jurisdiction）为敏感性视角，对r/UXDesign subreddit中的138个帖子及其评论进行了混合式主题分析。参与者描述了那些为探索留出空间的生成物，以及另一些在设计评审之前实际上已被视为定案的生成物；他们的叙述还区分了"被保留的认可"与影响提案前提或促成实质性修订的实际机会。参与者同时质疑，职责范围的扩大是否带来了相应的认可，以及评审安排能否获得组织层面的支持。这些叙述通过阐明相似的参与形式可能伴随着截然不同的工作主导机会，拓展了关于职业边界模糊化的既有描述，并区分了被指派的评审职责与被报告或期待"为结果负责"之间的差异。对于人机交互领域而言，这些发现促使我们在评估AI辅助工作流时，除所产出的工件之外，还应考察评审者重新引导决策的权限范围以及为此所需承担的工作量。

---

## 588. Boundary-Conditioned Learning of Muscle Capacity Dynamics from Sparse MVC Measurements and sEMG:A Pontryagin Boundary-Value Network for Predicting Post-Activity Maximal Voluntary Contraction

**arXiv ID:** 2612.48664 | [PDF](https://arxiv.org/pdf/2612.48664v1)

**作者:** Sheikh Waqas Akhtar `[一作]` `[通讯]` (Université Paris-Est Créteil), Sheikh Waqas Akhtar (Université Paris-Est Créteil)

**关键词:** `Machine Learning` `Optimization` `Ordinary Differential Equation` `Time Series` `Sequential` `Biomedical Data`

本文研究的是活动后最大自主收缩力（MVC）的预测问题——MVC 是肌肉力量能力的直接参照指标，通常只能在疲劳活动前后测得——作者将其建模为学习一条受稀疏 MVC 边界测量约束的潜在肌肉能力轨迹。训练阶段，模型可获得活动前后的 MVC 边界、相应的表面肌电（sEMG）摘要以及活动过程中记录的信号；而在推理阶段，仅能获取活动前的边界信息和活动期间的信号。所提出的庞特里亚金边界值网络（PBN）将最小能量两点边值控制问题嵌入训练目标，通过可控性格拉姆矩阵以闭式解形式求得最优修正项，从而避免了迭代打靶法；在测试时，终端边界是自由的，横截条件使修正项归零，预测仅依赖活动前信息与活动期信号。在牛津运动疲劳数据集上（30 名受试者，分别在 5%、50%、75% MVC 强度下进行 90 次握力疲劳试验），采用留一受试者的评估方式，本文方法取得 13.44% 的归一化平均绝对误差，优于强度条件均值基线的 14.36%，以及解析式肌肉疲劳与恢复模型（3CC）和神经序列基线的 16.2%–19.1%。不过作者指出，相对于强度条件均值基线的优势幅度较小且统计上不确定，消融实验表明大部分性能增益来自以强度为锚定的低参数动力学，而非可明确验证的边界项本身。作者最终认为，sEMG 与负荷信号更宜被视为能力动态的引导信息，而非能力本身的直接测量。

---

## 589. Selective Answer Replacement in Frozen Language Models

**arXiv ID:** 2612.48651 | [PDF](https://arxiv.org/pdf/2612.48651v1)

**作者:** Jubba Smail `[一作]` (Open Virtual Research Lab), Massa Baali `[通讯]` (Carnegie Mellon University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了选择性答案替换（SAR）所固有的权衡取舍。该技术将冻结语言模型生成的贪心解码回答与一个独立采样得到的回答相配对，仅当外部验证器为后者给出足够高的分数时才进行替换，旨在应对替换可能丢弃原本已正确答案的风险。在以 Jev 作为验证器、针对 ARC-Challenge 和 CommonsenseQA 进行的前瞻性评估中，SAR 在 Granite 1B 和 3B 模型上将严格最终选项准确率提升了 2.05–5.02 个百分点，且四组对比均具有统计显著性。采用统一的前瞻性 GSM8K 评测协议后，Granite、Phi 和 Qwen 三个模型上的数值答案准确率提升了 1.74–6.90 个百分点，且三个模型上同样均显著。通过将结果分解为可纠正的错误、成功挽回的错误和有害替换，作者表明即使能力较弱的独立采样也能提供有用的答案，并且 Jev、Clef 以及一个 OpenAI 决策模型在对同一批已保存回答进行打分时，均优于贪心解码。然而，要求替换前必须取得更大的分数优势虽能阻止部分有害替换，但也会错失有用的纠正；在单独的开发集问题上调优该阈值，并未在所测试的错误加权方式下取得优于始终选择较高分答案的更优平衡。作者还指出，中位预热串行延迟约为贪心解码延迟的三倍，并且在某些对比中，投票或更大的模型能带来更优的准确率—延迟权衡，因此他们得出结论：在这种双候选设定下相对贪心解码所取得的增益，本身并不足以证明保留边际（retention margin）的价值或确立某种首选的部署策略。

---

## 590. Toward Faithful Surgical World Models: Co-Evolving State and Video via Bidirectional Coupling

**arXiv ID:** 2612.48626 | [PDF](https://arxiv.org/pdf/2612.48626v1)

**作者:** Junhao Wu `[一作]` (Nanyang Technological University), Yu Cheng `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Generation` `Depth Estimation` `Representation Learning` `Robotic Intelligence` `World Model` `Video` `Biomedical Data`

外科世界模型旨在学习环境动态规律，以预测外科医生操作所带来的后果，然而精确的外科仿真要求对器械运动和形变组织进行精准预测，而同一场景状态却可能呈现出多样化的视觉外观。为调和这些不同需求，作者提出了SurgDuo——一种通过确定性状态回归与条件视频采样将场景动态与视觉外观相解耦的外科世界模型，其采用混合状态表示，将显式的器械掩膜与场景深度同潜空间JEPA特征相结合，以捕捉互补的几何与动态信息。通过双向耦合机制，状态世界模型与视频世界模型协同演化，从而保持预测状态与生成观测之间的一致性。在临床录制数据上，SurgDuo在全部九项评估指标上均优于三种公开的外科世界模型；与其仅依赖视频的主干模型相比，它将器械一致性提升14%，组织追踪提升25%，同时将感知误差降低13%。此外，在四个外部数据集上，无需额外训练即可使组织追踪性能近乎翻倍，且所学状态还可进一步支持可控生成并与物理引擎集成。

---

## 591. CoTs as Probabilistic Programs: A Programmatic View of Thinking Step-by-Step in Language Models

**arXiv ID:** 2612.48746 | [PDF](https://arxiv.org/pdf/2612.48746v1)

**作者:** Kyle Richardson `[一作]` (University of Tübingen), Dan Roth `[通讯]` (University of Pennsylvania)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text`

思维链（Chain-of-Thought，CoT）提示已成为语言模型使用、评估与开发的核心方式，然而现有工作往往以任务特定的方式处理CoT轨迹，缺乏关于其本质、组合方式及其如何支撑推理的统一形式化描述。本文主张，概率程序——即在普通程序中扩展随机选择与概率条件约束——为建模CoT推理提供了自然的框架。为论证这一点，作者推导出了Copper，一种用于CoT的小型离散概率编程语言，其中推理步骤是随机选择，分支编码依赖关系，轨迹似然度用于为执行过程打分，答案则是返回值。即便仅采用最简的基于可达性的语义，Copper也能对轨迹似然度进行第一性原理分析，揭示出为何仅凭似然度可能是一种误导性的推理模型。受这一局限性的启发，作者引入了可微算子，用于在CoT轨迹上组合分数与反馈，从而将CoT的多种用途——打分、证据聚合、反馈传播、模型调优以及步骤级敏感性分析——统一到单一的概率程序之中。通过若干案例研究，该方法产生了新颖的测试时推理策略与新的分析技术，为基于编程语言的语言模型推理方法提供了一个颇具前景的方向。

---

## 592. Simeron Recall pairs dual-plane retrieval with encrypted and one-bit memory

**arXiv ID:** 2612.48768 | [PDF](https://arxiv.org/pdf/2612.48768v1)

**作者:** Konstantinos Sarantinos `[一作]` (Simeron Technologies), Gregory Sarantinos `[通讯]` (Simeron Technologies)

**关键词:** `Machine Learning` `Retrieval` `Compression` `Safty and Privacy` `Computational Efficiency` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Benchmark`

语言模型在预训练之后无法吸收新文档，而继续微调或权重编辑则存在覆盖既有能力、且删除后仍留痕迹的风险；标准检索系统则在存储可读文本的同时依赖庞大的稠密索引和外部重排器。为考察检索性能在多大程度上源自神经权重与周边索引，作者提出了 Simeron Recall 系统，该系统将查询路由与原生重排同载荷存储相分离，其做法是把 Haar 旋转球面码、带键的词汇布隆过滤器与冻结模型重排，同两种可互换的后端配对使用：一种是经认证压缩的存储库，另一种是锁相二值权重库。在线性权重叠加的范围内，Bussgang 符号量化使较宽的二值权重在任意固定字节预算下都能胜过更高精度的权重库。在 SQuAD、维基百科、六个官方 BEIR 基准、长上下文检索以及一百万条已存储事实上的评测显示，两种后端揭示出一个鲜明的存储边界：用压缩存储库替换二值权重库，可在文件小得多的情况下保持检索与问答准确率，同时在准确率和同等 CPU 服务器延迟两方面优于四种开源嵌入器上的加权 SQLite 全文存储，且零明文泄露。按提示词分桶的重排在编译后的 GPU 上比十亿级参数的交叉编码器更快，但通用相关性提示会损害 ArguAna 上的反驳性检索；默认的分桶写入与 CPU 扫描仍慢于未加密的单行更新和更大的图索引，且在较旧的七十亿参数模型上重排效果略有下降。

---

## 593. GGUFlash: An Inference Engine for Fast, Lossless Speculative Decoding of Quantized GGUF LLMs

**arXiv ID:** 2612.48743 | [PDF](https://arxiv.org/pdf/2612.48743v1)

**作者:** Chi Liu `[一作]` (PayPal), Srinivasan Manoharan `[通讯]` (PayPal)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Recurrent Neural Network` `Large Language Model` `Mixture of Experts` `Text`

量化后的 GGUF 检查点被广泛用于部署开放权重大语言模型，但单流自回归解码仍受限于逐词元权重读取所带来的内存带宽瓶颈。虽然投机解码可以将这一开销分摊到候选块上，但在现代混合架构中，并行的多行验证会改变浮点归约顺序，并在草稿被拒绝时破坏原地更新的循环状态，从而悄然改变输出结果。为解决这一问题，本文提出了 GGUFlash——一个面向 GGUF 模型、可实现快速且严格无损投机解码的开源 CUDA 推理引擎。它在加载时进行 INT8 张量核心权重重排，并结合行不变归约、基于位置的采样，以及适用于稠密架构、Gated DeltaNet 混合架构和专家混合（MoE）架构的"磁带-折叠"式循环状态回滚机制。在 NVIDIA H100 上的评测表明，GGUFlash 相比原生 llama.cpp 提速 2.96–6.21 倍，相比采用原生 DFlash(2) 的 llama.cpp 提速 1.29–1.88 倍，相比 llama.cpp 长提示词预填充提速 2.0–3.8 倍（相比其自身的朴素解码器提速 2.16–4.40 倍），同时保持 100% 的词元级一致输出。该引擎已在 GitHub 和 PyPI 上开源发布。

---

## 594. Maximum Matching in General Graphs in Almost-Linear Time: An Exposition of an OpenAI Result

**arXiv ID:** 2612.48720 | [PDF](https://arxiv.org/pdf/2612.48720v1)

**作者:** Julia Chuzhoy `[一作]` (Toyota Technological Institute at Chicago), Junkai Song `[通讯]` (Courant Institute, New York University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

一般图中的最大匹配问题长期无法套用基于流的算法，而后者在二部匹配问题上已达到近似线性时间复杂度。2026年10月，OpenAI发布了一份由内部模型生成的手稿，描述了一个求解一般图最大匹配的随机化算法，其运行时间为 $(n+m)^{1+o(1)}$，其中 $n$ 和 $m$ 分别为顶点数与边数。本文对该算法给出了自足完整的阐述，包含正确性与运行时间的全部证明，所有内容均由作者重新撰写并加以验证。在此过程中，作者简化了该算法及其分析的若干组成部分，并额外得到了一个具有相同运行时间的确定性算法。其关键机制是在执行过程中动态构建的一个二部辅助图：一侧是"桶"（诱导因子临界子图的奇顶点集，它们表现得如同单个顶点，类似于被收缩的 blossom），另一侧是"物品"（与不同桶相匹配的顶点）。算法以霍尔条件（Hall's condition）的一种严格形式作为不变量，在此不变量下，每条连接两个桶的输入边都对应一个最大流问题，且只有两种可能的结果——要么得到一个增广匹配的流，要么得到一个最小割，该最小割指明哪些桶和物品应被合并为更大的桶；于是，通常使流方法难以适用于一般图的奇集，本身就被识别为最小割。为保证效率，算法在每一步之后都会恢复霍尔条件的一种定量强化形式，以保持合并后的集合较小、增广路径较短；这一性质由一个将物品映射到桶的分数匹配（其本身即是一个流）作为证书来保证，而在图演化过程中维护该证书正是近似线性时间流算法工具的用武之地。

---

## 595. TRIAGE: Trustworthy Retrieval-based Interpretability with Abstention for Grounded Explanations in Clinical Decision Support System

**arXiv ID:** 2612.48712 | [PDF](https://arxiv.org/pdf/2612.48712v1)

**作者:** Lorenzo Mannocci `[一作]` (University of Pisa), Anna Monreale `[通讯]` (University of Pisa)

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Retrieval` `Safty and Privacy` `Large Language Model` `Retrieval-Augmented Generation` `Tabular` `Biomedical Data` `Electronic Health Records`

本文关注临床决策支持系统中提供可信且可解释说明这一难题：预测模型虽可支撑高风险决策，却往往难以被临床医生理解。传统解释方法虽能提供有价值的洞见，但其输出仍不易理解；而大语言模型虽可生成自然语言解释，却带来幻觉风险和可追溯性不足的问题。针对这些问题，作者提出TRIAGE——一个模块化框架，将传统机器学习模型与基于特征的解释器同生成式增强器以及一个调控最终输出的选择器相结合，当可用证据不足或相互矛盾时，该选择器会做出弃权判断。作者在五个医疗分类数据集上对该框架进行了评估，比较了黑箱模型、局部解释器以及不同的增强器配置。结果表明，传统机器学习模型在整体上能给出更可靠的预测与解释：黑箱模型在疾病类别上取得了最高平均F1值0.673，优于基于大语言模型和检索增强生成的增强器（0.476）。敏感性与消融分析进一步表明，选择器能有效调节各组件的贡献，更严格的增强器一致性要求通常会使系统偏向传统流程，而移除该准则则会提高增强器的暴露率并可能降低预测性能。

---

## 596. The Weather Alibi: Cross-Carrier Causal Auditing of Airline "Weather" and Unmatched "ATC/NAS" Attribution in U.S. Federal Aviation Filings

**arXiv ID:** 2612.48713 | [PDF](https://arxiv.org/pdf/2612.48713v1)

**作者:** Joseph Call `[一作]` `[通讯]`, Joseph Call

**关键词:** `Computers and Society` `Anomaly Detection` `Data-Centric Learning` `Tabular` `Time Series`

《天气不在场证明：对美国联邦航空备案中航空公司"天气"归因与未匹配"空管/国家空域系统"归因的跨承运人因果审计》。根据美国交通部（DOT）的规定，航空公司对于可控的承运人原因中断须提供餐券、酒店及改签服务，但在援引极端天气或国家空域系统（NAS）时可免于承担责任。本研究审计了2019年至2025年5月—12月期间60个最繁忙机场的26,354,274个美国国内航班，将航班数据以UTC时间与NOAA自动观测系统（ASOS）传感器、343,164条对流SIGMET、68,808条FAA地面停飞/GDP通告以及FAA飞机注册记录进行匹配。在剔除晚到航班的级联延误后，对四个物理天气等级中的2,104万个航班，在相同的（日期×出发地×目的地×2小时UTC×机型等级）单元内采用Cochran-Mantel-Haenszel匹配与吸收型高维固定效应面板进行分析。审计得出四项主要发现。第一，74.2%的轻度天气中断申报发生时，同一航线、同一时间窗内所有其他竞争航空公司均正常运行；当至少有两家竞争对手存在时该比例为67.6%，有三家或以上时为71.3%，而在严重风暴期间该比例仅为35.1%。第二，轻度天气归因在忠实航空（Allegiant，每千架次+7.83）、边疆航空（Frontier，+4.05）、精神航空（Spirit，+3.08）和美国航空（American，+1.18；第一波次+1.63）上出现不成比例的激增，而轻度天气归因的领先者在实际严重风暴期间却表现出零超额归因。第三，纯粹未匹配的ATC/NAS申报（无任何FAA地面停飞记录）是天气申报的8—10倍，2025年达109,630个航班，每年涉及约124万超额受影响乘客，其中包括一个以忠实航空、精神航空和阿拉斯加航空为主的登机口延误渠道，每年影响约501,000名乘客；在洛杉矶国际机场（LAX），SkyWest运营达美品牌航班在3号航站楼启用后，其晴空天气申报下降了95.5%。第四，在DOT于2022年9月发布数据看板之后，十家航空公司中有八家将3小时以上的中断从承运人原因归因转移至天气归因。所有主要发现均通过了500次重复的置换证伪检验，I类错误率为4.80%。

---

## 597. Hierarchies for Free: Optimal Pure-DP Heavy Hitters on Trees

**arXiv ID:** 2612.48697 | [PDF](https://arxiv.org/pdf/2612.48697v1)

**作者:** Christian Janos Lebeda `[一作]` (University of Copenhagen), Hao Wu `[通讯]` (University of Waterloo)

**关键词:** `Data Structures and Algorithms` `Safty and Privacy` `Computational Efficiency` `Optimization` `Graph`

在ε-微分隐私下，从定义在大值域d上的n条记录中找出重 hitter（heavy hitter）这一经典问题，其最优加性误差为Θ(1/ε (ℓ + ln 1/β))，失败概率为β，其中ℓ = log₂ d。本文研究了在二元字典树（binary trie）上的层次化推广：每个元素由其ℓ位二进制展开表示，目标是同时识别出所有频率超过阈值τ > 0的前缀，且加性误差不超过α。作者表明，发现所有频繁前缀在渐近意义上并不比单层重 hitter 问题更难，可达到相同的误差α ∈ O(1/ε (ℓ + ln 1/β))。他们提出的ε-DP机制PrunedTreeEM在O(nℓ)的期望时间和空间内运行，避免了对d = 2^ℓ的任何多项式依赖。该机制首先通过自顶向下的探索以隐私方式对字典树进行剪枝，得到一个紧凑的候选子树，随后在该子树上应用定制的指数机制。该框架可通过标准的二分化归约推广到一般的公共根树，并且对于任意分支因子的完全树仍保持渐近最优。

---

## 598. UniCoMark: Unbiased and Robust Multi-bit LLM Watermarking via Co-design of Error-resilient Recovery and Sampling

**arXiv ID:** 2612.48677 | [PDF](https://arxiv.org/pdf/2612.48677v1)

**作者:** Yunkai Zhao `[一作]`, Binghui Wang `[通讯]`

**关键词:** `Cryptography and Security` `Generation` `Safty and Privacy` `Adversarial Attack` `Optimization` `Transformer` `Large Language Model` `Text`

面向大语言模型的多比特水印技术旨在将可解码的来源标识嵌入生成文本中，但在正常场景与对抗场景下同时实现精确、鲁棒的消息恢复并保持文本质量仍然是一项挑战。为此，本文提出了UniCoMark框架，该框架共同设计两个紧密耦合的组成部分：用于可靠恢复水印消息的嵌入—提取过程，以及与之匹配的文本生成采样过程。具体而言，UniCoMark将定长线性码与软信息译码相结合，并设计了与恢复目标相匹配的采样规则，同时在采样设计中引入无偏性约束，将采样过程建模为最优传输问题以保证较高的文本质量。本文建立了理论恢复定理，给出了刻画文本攻击下鲁棒性的消息准确率界。实验结果表明，在正常场景下，当基础大模型生成256个词元、载荷为32比特时，UniCoMark的消息准确率达到94.9%，显著优于最强基线的60.2%，同时困惑度更低（10.10 对 11.22）。在对抗条件下，UniCoMark仍保持高度鲁棒：对于512词元序列和32比特载荷，在15%词元级混合编辑下消息准确率为88.0%，在30%句子级混合编辑下为87.7%，分别超出最佳基线64.3%和52.1%。

---

## 599. Arterial: Practical and Complete Multi-Agent Path Finding in Polynomial Time

**arXiv ID:** 2612.48637 | [PDF](https://arxiv.org/pdf/2612.48637v1)

**作者:** Andy Li `[一作]` (Monash University), Daniel Harabor `[通讯]` (Monash University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Robotic Intelligence` `Graph`

在多智能体路径寻找（MAPF）的研究文献中，具备完备性保证的多项式时间算法（如TASS和PMR）往往被忽视，部分原因在于其输出的解通常远大于基于搜索的求解器（如具有 anytime 最优性的LaCAM2，非多项式时间）或基于策略的求解器（如不完备的PIBT）所得到的解。为解决这一问题，本文提出了一种名为Arterial的新算法，该算法在多项式时间内运行，能在任意连通的有限图上保证完备性，且通常生成的解与最优解仅相差数倍。Arterial的核心思路是将图分解为组件树，进而结合局部策略与全局策略引导每个智能体前往其目标位置。作者在五个知名MAPF测试域上对该方法进行了评估，既使用了标准测试实例，也使用了新生成的、包含密集环境且智能体数量多达50万的测试实例。Arterial成功求解了全部40余万个测试问题，而PIBT仅能求解其中的58%；与同样提供完备性保证的TASS和PMR相比，Arterial生成的解代价最多可小数千倍。此外，Arterial计算得到的代价与LaCAM2相当，而后者在高密度和/或大规模智能体场景下会出现时间或内存耗尽的情况。

---

## 600. Full-Parameter Extraction of GPT-2-Style Transformers under Finite-Precision Discrete-Token Queries

**arXiv ID:** 2612.48674 | [PDF](https://arxiv.org/pdf/2612.48674v1)

**作者:** Yi Chen `[一作]` `[通讯]` (Tsinghua University), Yi Chen (Tsinghua University)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文研究在攻击者仅能进行离散 token-ID 查询、且只能访问原生有限精度（FP32、TF32、FP16、BF16）全 logits 预言机的条件下，能否对采用平滑 GELU 的 Pre-LN GPT-2 风格 Transformer 实现全参数提取；此前的工作因假设嵌入后输入连续或采用理想化的 FP64 运算而未能解决这一设定。作者对该威胁模型进行了形式化，将 Pre-LN 的对称性约化到一个 (d-1) 维规范空间，并证明 LayerNorm 的 epsilon 会在 FP32 舍入下限附近诱导出一个近似的全局残差尺度对称性。由于离散输入与平滑 GELU 排除了微分剥离（differential peeling），而梯度拟合又因读出规范漂移、惰性核陷阱、注意力头乱序、GELU 符号翻转陷阱以及有限精度偏置等原因而停滞，作者提出了一种五阶段离线混合攻击：利用最终 LayerNorm 的球面几何，以代数方式恢复读出层并冻结至一个正交旋转为止，随后通过过参数化训练、无偏剪枝、跨层传输、闭式符号翻转逃逸以及规范锁定的 FP64 精修来打破内部对称性。在原生 FP32 下，该攻击恢复了一个紧凑 6 层基准的全部规范块，中位误差为 2.35×10⁻⁵，最差块误差为 4.14×10⁻⁴，头/神经元/层匹配率达 100%，且在未见 logits 上的 P95 误差低于 10⁻⁵；在 12 层规模下，留出测试套件在全部 8/8 次运行中恢复了读出层与层顺序（某一目标模型上 48/48 个头、191/192 个神经元），而 FP64 对照实验将多种子停滞（0/6 次完整通过）归因于深度驱动的非凸性而非 FP32 舍入。在 TF32、FP16 和 BF16 下，作者进一步区分了可修复的求解器失效与由量化碰撞、softmax 下溢、上溢及雅可比条件数所构成的根本性边界。

---

## 601. MarisSim: A Physics-Based Simulator for Coherent Forward-Looking Sonar Imaging

**arXiv ID:** 2612.48631 | [PDF](https://arxiv.org/pdf/2612.48631v1)

**作者:** Meng Xiao `[一作]` (Harbin Institute of Technology), Xiaohong Chen `[通讯]` (Harbin Institute of Technology)

**关键词:** `Robotics` `Segmentation` `Data Synthesis` `Robotic Intelligence` `Image` `Physics Related`

高频前视声呐（FLS）的精确仿真需要对声相位、表面散射以及接收器响应进行建模，而传统的机器人仿真器通常在信号求和前就丢弃了相位信息，因而难以再现相干效应，例如在2.1 MHz频率下反射体仅位移0.179 mm即可使往返相位反转，从而导致接收信号几乎完全抵消。为解决这一问题，本文提出了MarisSim——一个基于OptiX/CUDA的仿真器，可对通过粗糙弹性边界和分层边界的相干声传播进行建模，涵盖多径相互作用与近阵接收，其核心方法结合了互易性能量守恒散射、双权重宽带传输和球面聚焦波束形成。该仿真器还对造成声呐图像退化的主要因素进行建模，包括表面斑纹、多径混响、悬浮颗粒与气泡引起的体散射，以及接收器噪声与畸变，并提供成对的干净与含噪IQ数据以供下游学习使用。在与2,273个真实Oculus M1200d水池ping数据以及四种受控三维仿真基线的对比评估中，MarisSim在RTX 3090上实现单频带ping耗时6.45毫秒，并能再现半波长相位抵消现象，同时相比基线显著降低了纹理误差和感知误差。此外，仅使用MarisSim数据训练的轻量级分割网络在真实声呐图像上达到23.76%的IoU，相当于在真实数据上训练模型性能的92.7%。

---

## 602. CineLong: Consistent Long-Horizon Multi-Shot Audio-Visual Generation

**arXiv ID:** 2612.48799 | [PDF](https://arxiv.org/pdf/2612.48799v1)

**作者:** Minghong Cai `[一作]` (The Chinese University of Hong Kong), Xiangyu Yue `[通讯]` (The Chinese University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data-Centric Learning` `Agentic AI` `Video` `Audio` `Multimodality` `Benchmark`

本工作聚焦于生成连贯的长时程音视频叙事这一挑战，要求在跨镜头保持角色与场景身份一致的同时维持动作与声音的连续性。为支持该任务，作者构建了长视频数据集 CineLong-709K，共包含 708,794 段视频、总时长约 20,000 小时，单个序列最长可达 148 秒，并标注了从全局到局部的标签，将持久身份与局部事件、对话及跨片段依赖关系相关联。在该数据集基础上，作者提出了 CineLong 框架，用于长时程音视频生成，其将用于回忆角色、声音与场景的长期记忆与用于延续正在进行的动作和语音的短期记忆相结合；在推理阶段，目标驱动记忆智能体（GDMA）依据目标提示词筛选相关的历史片段以及每个镜头中最有用的关键帧，并保留相应音频作为上下文，而音视频误差回收机制（AVER）在训练过程中将模型自身产生的视觉与声学误差引入记忆，以提升鲁棒性。在作者提出的 CineLong-Bench 评测上，CineLong 在主体与背景回忆、跨片段音频连续性以及脚本遵循度方面均优于现有基线方法，同时保持了具有竞争力的视觉质量。

---

## 603. EPA: Extensible Post-Quantum Authorization

**arXiv ID:** 2612.48789 | [PDF](https://arxiv.org/pdf/2612.48789v1)

**作者:** Marco A. Marques `[一作]` (University of Groningen), Fatih Turkmen `[通讯]` (University of Groningen)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Agentic AI`

本文研究了多智能体工作流中在智能体之间转移受限权限、同时在连续移交过程中保持可验证授权的难题，尤其是在后量子环境下，签名与公钥会显著膨胀可扩展授权令牌所累积的证据。作者提出了可扩展后量子授权（EPA）方案，该构造将可复用的请求认证与用于授权扩展的基于哈希的一次性签名相分离，使每个持有者能够配置多个继续密钥，每个继续密钥仅使用一次，用于认证一个绑定到接收方生成密钥的后继授权，从而使受保护的服务能够离线验证完整的授权链，而无需联系签发者或前序智能体。作者在明确的密码学与密钥托管假设下分析了继续密钥的真实性，并将 EPA 集成到五种现有的智能体间（A2A）应用中。在将四种 Leighton–Micali 一次性签名（LM-OTS）配置与可复用的 FN-DSA-512 和 ML-DSA-65 继续签名进行对比的密码学基准测试中，在所评估的内联密钥表示方式下，经过八次扩展时，LM-OTS 的 N24/W8 与 N32/W8 配置生成的公开令牌分别比 ML-DSA-65 小 79.8% 和 71.8%。在包含两跳拓扑的 A2A 工作流评估中，当使用本地可用的授权服务器时，后量子授权服务器重签发（PQ-AS）基线在全部五种应用中均取得更低的工作流平均延迟；然而，EPA 将连续授权转移的密码学证据直接携带在令牌内部，而 PQ-AS 则需要额外的记录来重建此前的转移过程，这体现了延迟与自包含可验证性之间的权衡。

---

## 604. LoopEdit: Breaking Reasoning Loop Attractors via Single-Token Weight Editing

**arXiv ID:** 2612.48787 | [PDF](https://arxiv.org/pdf/2612.48787v1)

**作者:** Qihong Lin `[一作]` (Huawei Technologies Co., Ltd.), Huabing Yan `[通讯]` (Huawei Technologies Co., Ltd.)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Benchmark`

经强化学习后训练的推理模型在温度1.0采样下很少出现循环，但在贪婪解码或低温度解码下却频繁陷入逐字重复的周期性循环。在三种模型规模上使用固定权重探针的实验表明，这些循环是权重锁定的吸引子，而非单token的偶发失误：即使在不改动权重的情况下替换最不确定分叉处被复制的token，仍有79%–88%的轨迹会重新进入周期性循环。为解决这一问题，本文提出LoopEdit，一种单token权重编辑方法，它无需人工枢轴示例、无需验证式续写采样、也无需在线参考模型；其做法是在42–105个循环起始分叉token处对复制token进行截断（capping），同时保持所有其他候选token之间的精确概率比例不变，并在正常轨迹上通过冻结输出头下的精确离线KL缓存来锚定全词表分布。在Qwen3-8B上，LoopEdit将诊断出的周期性循环减少了79.5%，并在五个基准上将温度0的宏平均准确率提升4.0个百分点，同时保持温度1.0下的性能并改善零样本分布外泛化能力。在Qwen3.5-35B-A3B上，仅更新2.92%的线性注意力投影参数即可将周期性循环减少90.7%，并将汇总准确率提升6.3个百分点。此外，将LoopEdit顺序叠加在静态压缩（StratEdit）之上可同时消除循环与非循环式过度思考：在35B模型上，先施加StratEdit(0.75)再施加LoopEdit，可将总截断率从16.7%降至2.8%，平均输出长度缩短41.5%，汇总准确率提升7.6个百分点至86.1%，同时在低温度多样本解码下保持零循环并实现大幅长度缩减。

---

## 605. Do Language Models Read Earnings News Correctly? Ranking Reversals in Financial Sentiment Scores

**arXiv ID:** 2612.48760 | [PDF](https://arxiv.org/pdf/2612.48760v1)

**作者:** Haonan Xia `[一作]` `[通讯]` (Carnegie Mellon University), Haonan Xia (Carnegie Mellon University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Finance Related` `Benchmark`

本文考察当盈利比较的主体在已报告盈利与预测值之间发生转换时，语言模型能否对财务情绪作出正确排序，研究使用了涵盖六个模型的3,600条合成句子。作者发现，当主体由已报告盈利转为预测值时，在新闻提示下，ChronoBERT在160组简短比较中有152组、ChronoGPT在全部160组中出现了排序反转，尽管模型在孤立判断某一数量高低时仍能给出正确回答。例如，Gemma 2 9B在比较词保持固定时对320对中的314对排序正确，但精确的分解分析表明，模型对"更高"等词语的更强偏好可能压倒这一正确反应，从而产生反转。在一项探索性测试中，当名称与模板被共同留出时，一个估计的偏移量可在160例中的157例恢复Gemma新闻提示下的两种排序；在另一个独立的数值面板上，未经调整的得分在两种顺序下均将全部100组每股收益比较排序正确。这些结果揭示了使用情绪分数衡量盈利意外的风险，作者提醒，仅凭较高的投资组合夏普比率并不能证明模型真正理解了盈利新闻。

---

## 606. OpenPerspectiveAPI: Open Distillations of the Perspective API

**arXiv ID:** 2612.48737 | [PDF](https://arxiv.org/pdf/2612.48737v1)

**作者:** Hewen Xu `[一作]` (Carnegie Mellon University), Maarten Sap `[通讯]` (Carnegie Mellon University)

**关键词:** `Computation and Language` `Classification` `Knowledge Distillation` `Data-Centric Learning` `Transformer` `Supervised Fine-Tuning` `Text`

Perspective API（P-API）是一项被广泛使用但封闭的文本毒性及对话属性测量服务，计划于2026年底关闭。为提供开放替代方案，作者提出了 OpenPerspectiveAPI（OpenP-API），这是一个从 P-API 蒸馏而来的模型，可预测其20项属性：涵盖 P-API 所支持的全部18种语言的6项毒性属性，以及仅支持英语的2项性/浪漫属性、7项桥接属性和5项分裂性属性（英语是 P-API 提供后几类属性的唯一语言）。训练数据集包含从147个数据集中抽取的3850万条样本，每条均由 P-API 打分；模型本身采用140亿……（应为1.4亿）参数的 mmBERT-small 架构。在留出测试数据上，OpenP-API 复现 P-API 分数的全部20项属性微平均平均绝对误差为0.030，对训练中未见过的数据集具有良好的泛化能力，且与现有开放毒性分类器相比，其文本排序结果与 P-API 更为相似。在与人工毒性标注的对比评估中，OpenP-API 取得0.846的宏平均 AUC，与 P-API 自身的0.845相当。作者还报告了按语言、领域和属性划分的性能细分结果，以促进负责任的使用，并在 Hugging Face 上发布了该模型，同时提供了两个基于许可更为宽松的数据训练的变体以及一个即插即用的 API 封装工具。

---

## 607. AIGENT: AI Governance Enforcement via Non-Invasive Classification of Machine Learning Workloads

**arXiv ID:** 2612.48724 | [PDF](https://arxiv.org/pdf/2612.48724v1)

**作者:** Ziji Chen `[一作]` (University of Oxford), Noa Zilberman `[通讯]` (University of Oxford)

**关键词:** `Machine Learning` `Classification` `Safty and Privacy` `Computational Efficiency` `Optimization` `Recurrent Neural Network` `Transformer` `Time Series` `Sequential`

近期的人工智能监管法规日益要求对机器学习工作负载的治理相关属性施加法律义务，但在云计算与高性能计算基础设施中，虚拟机和容器会向宿主机屏蔽工作负载的语义信息，这使得确定此类属性面临挑战。为解决这一问题，作者提出了AIGENT——一个非侵入式、面向运营方侧的框架，仅利用在虚拟化边界之外采集的宿主机级遥测数据来推断工作负载的阶段、类型、任务、模型以及模型-任务组合类别。该方法将基于极端随机树（Extra Trees）的特征选择与基于高斯过程、LSTM网络、Transformer网络以及卷积增强型Transformer（Conformer）网络的时间序列建模相结合。评估结果表明，宿主机可见的遥测数据包含足以可靠区分这些工作负载属性的信息：Conformer分类器在粗粒度类型分类（大语言模型与非大语言模型）中达到99.84%的准确率和99.83%的加权F1值，在细粒度模型-任务分类中达到97.62%的准确率，每个输入序列的推理延迟约为1.5毫秒。除监管验证之外，作者还表明，在高性能集群测试平台上，分类感知的调度策略相较于平均随机放置基线可将工作负载总执行时间缩短3.59%。这些成果共同证明了在保护隐私的前提下实时推断治理相关机器学习工作负载属性的可行性，为人工智能治理和工作负载感知的基础设施管理提供了切实可行的基础。

---

## 608. VisionCoder: Reinforcing Physical Understanding by Reconstructing the World as Executable Code

**arXiv ID:** 2612.48731 | [PDF](https://arxiv.org/pdf/2612.48731v1)

**作者:** Hongcheng Gao `[一作]`, Xiao He `[通讯]`

**关键词:** `Robotics` `Generation` `Data Synthesis` `Robotic Intelligence` `Representation Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Vision Language Model` `World Model` `Image` `Video` `Text` `Multimodality` `Mesh` `Benchmark` `Physics Related`

当前增强多模态大语言模型（MLLM）物理理解能力的方法，要么依赖物理问答训练——易于扩展但缺乏物理交互，要么依赖智能体式机器人训练——虽能实现交互，却将监督信号与特定本体形态、场景和任务绑定，从而限制了泛化性与可扩展性。为弥合这一差距，作者提出"代码即生成器"（Code as Generator）范式：让MLLM从视频中重建出可交互的三维物体，并将其表达为可执行的仿真程序；通过在物理引擎中执行所生成的代码来验证其可行性、外观与动力学特性，从而强化模型对物理空间及物体在交互下行为的理解。该方法仅需三维资产即可扩展，无需人工标注、参考代码或机器人轨迹。作者构建了VisionCoder-Sim数据集，涵盖1,309个类别下的6,311个可交互物体，并以Qwen4-35B-A3B为基座，在冻结视觉编码器与投影层的条件下，通过自举式监督微调与智能体强化学习训练出VisionCoder。仅在单物体重建任务上训练后，VisionCoder即可零样本迁移至三个未见领域：在3DHarnessBench上将Chamfer距离降低37%，并将SigLIP2提升至0.922；在VSI-Bench和MMSI-Bench上分别将空间问答准确率提高3.4和2.5个百分点；在RoboTwin 2.0、RoboDojo和RoboCasa365上将机器人操作性能最多提升5.2个百分点，同时推理token用量最多减少43%。针对训练阶段与奖励函数的消融实验进一步证实，基于物理的交互能够驱动可扩展的物理理解能力。

---

## 609. Language or Register? Disentangling Failures of LLM Toxicity Moderation in Tamil

**arXiv ID:** 2612.48804 | [PDF](https://arxiv.org/pdf/2612.48804v1)

**作者:** Mohana Ramnath `[一作]` (Shiv Nadar University Chennai), Avisha Das `[通讯]` (Shiv Nadar University Chennai)

**关键词:** `Computation and Language` `Classification` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本研究旨在评估大型语言模型在低资源语言中的内容审核能力，通过将语言本身的影响与语域（register）的影响相分离来应对这一挑战。研究者人工构建了一个平行的泰米尔语—英语数据集，包含12,160段两轮对话，涵盖七类毒性内容，其中毒性程度、语言和语域在正式语域与口语语域的匹配版本中被独立变化。对八个通用大语言模型进行零样本评估后，发现存在不同的失效模式：在七个模型上，使用泰米尔语平均使毒性召回率下降15.6个百分点，而口语化语域则使其中六个模型在非毒性对话上的假阳性增加。在跨模型和语言—语域条件取平均后，年龄歧视与跨性别歧视的漏检率最高，各为20%，其中泰米尔语口语语域下的跨性别歧视漏检率高达45%，而与厌女相关的非毒性对话则引发最多的假阳性，达28%。作者指出，这些发现刻画的是模型在泰米尔语输入上的表现，并不意味着该语言本身具有内在的难度。

---

## 610. SACT: Selective Authorization for Cooperative agenTs

**arXiv ID:** 2612.48687 | [PDF](https://arxiv.org/pdf/2612.48687v1)

**作者:** Marco A. Marques `[一作]` (University of Groningen), Fatih Turkmen `[通讯]` (University of Groningen)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Agentic AI`

多步骤智能体工作流需要能够随参与者权限受限及运行时产生信息的纳入而不断演化的授权机制，同时须在不与签发方反复交互的情况下保持可验证性，并支持对授权细节的选择性披露。为此，本文提出了面向协作智能体的选择性授权机制（SACT），这是一种以签发方为根的令牌构造方式，将本地可验证的扩展——即与身份绑定的签名或持有者可延续的凭证材料——与对已提交授权状态的选择性呈现相结合。验证方定义的策略可对请求相关的权限谱系进行校验，确保每一项被行使的权限都能沿连续的状态链回溯至签发方授权的初始授予，且不会扩权；同时，在满足强制性上下文与策略要求的前提下，无关权限可在整个推导过程中保持不披露。作者分析了由此产生的安全保障，并对一个 Go 语言实现与 Biscuit、由授权服务器重新签发的 JWT 以及 Delegate SD-JWT 进行了评估：对于包含 128 项权限的根令牌，SACT 身份模式下的选择性呈现仅占 2.8 kB，而 Biscuit 为 9.6 kB，所评估的扁平化 Delegate SD-JWT 配置为 10.0 kB；不过该优势在多状态推导中更为显著，并随披露范围增大而减弱，同时在验证延迟上存在权衡。与 AppWorld 的集成验证了两种认证模式下的运行时派生委托能力，针对 147 项任务的仅根令牌实验表明，该系统在保留授权执行的同时，拒绝了 193 次越权的请求变更。

---

## 611. Revisiting Laplacian Position Encodings for Node Classification with Graph Transformers

**arXiv ID:** 2612.48782 | [PDF](https://arxiv.org/pdf/2612.48782v1)

**作者:** Vinam Arora `[一作]` (University of Pennsylvania), Eva L. Dyer `[通讯]` (University of Pennsylvania)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Graph Neural Network` `Transformer` `Graph`

图变换器在建模图结构数据以及捕捉超出图邻接关系的长程依赖方面虽然强大，但在节点分类任务上往往不如消息传递图网络和谱图网络，因为它们需要额外的机制来注入结构信息。本工作聚焦于拉普拉斯位置编码——即以图拉普拉斯矩阵的部分特征向量作为节点级位置编码——并对当前普遍采用的仅截取得到最低频率的少数几个特征向量的做法提出质疑。作者证明，对于节点分类而言，可以利用远为宽广的特征向量谱来取得显著的性能提升，并提出了能量谱密度（Energy Spectral Density）这一具有理论依据的度量指标，用于识别图频谱中哪些频带携带了对分类有用的信息。在该指标的引导下，作者提出了"拓宽谱"（Broaden the Spectrum，BTS）方法，这是一种简洁高效的技术，用于选择并利用经过良好筛选的拉普拉斯特征向量子集。实验结果表明，BTS 在广泛的节点分类基准上改进了三种图变换器骨干网络，甚至使最基础的变换器也具备了与近期模型相媲美的竞争力，从而凸显出拉普拉斯位置编码中的特征向量选择是提升图变换器节点分类性能的一条关键且尚未被充分开发的途径。

---

## 612. Scaling Laws for Evaluation Ambiguity in AI Control

**arXiv ID:** 2612.48776 | [PDF](https://arxiv.org/pdf/2612.48776v1)

**作者:** Cheng-You Ho `[一作]` `[通讯]`, Cheng-You Ho

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Agentic AI`

本文探讨如何安全部署无法被完全信任的AI智能体这一难题，聚焦于一种控制协议：由监控器对候选动作打分以识别潜在危害信号，再由监督者在有限预算下挑选一个子集交由可信审查者审计。作者就评估模糊性（evaluation ambiguity）给出了紧界，该模糊性定义为在相同评估设置下运行的各系统之间最优拦截概率的最坏情形比值。针对单一有害动作，他们证明随着审计次数变得稀缺，模糊性会增大，而记录联合打分序列可减缓这一增长；针对多个有害动作，他们刻画了记录随机动作标签样本所带来的收益如何同时取决于样本量与审计预算。该工作量化了报告方式的选择如何影响评估模糊性，并得出结论：AI控制中的评估者应保留关于被评估系统的充分信息，以实现有效的评估。

---

## 613. COMB:A Factorized Object-Centric World Model, and What Its Structure Buys a Policy

**arXiv ID:** 2612.48739 | [PDF](https://arxiv.org/pdf/2612.48739v1)

**作者:** Stefano Ferraro `[一作]` (Ghent University), Yutaka Matsuo `[通讯]` (University of Tokyo)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Representation Learning` `Robotic Intelligence` `Reinforcement Learning` `World Model` `Image`

以对象为中心的世界模型通常用单个非结构化嵌入来表示每个实体，而本工作考察的是：策略学习是否还能从第二种分解方式中获益，即每个实体由位置、外观等具名属性来表示——这种因子化原则上可以支持向训练期间未见过的属性组合进行迁移。作者提出了 COMB，一种具有显式因子化逐实体潜变量的以对象为中心的世界模型，它在无需属性监督的情况下学习，并在想象中用于在线基于模型强化学习训练；COMB 在八项 2D 和 3D 操作任务上取得了最高或并列最高的回报，并在留出属性组合上优于基线方法。为了将表示形式与所含信息内容区分开来，作者冻结 COMB，并在其表示与策略头之间插入一个可逆映射，该映射在仅改变坐标系的同时保留全部信息；他们发现，在具有留出位置—颜色组合的 2D 和 3D 任务上，将属性纠缠会在固定预算下使回报降低 31%–37%，且纠缠程度越高损失越大，并在与分布内技能相匹配的条件下使留出回报降低最多 30%，而线性打乱则不会产生可分辨的损失。这些结果表明，一旦实体被分离，策略学习便受益于使任务相关属性线性可读，说明该效应同时取决于表示本身以及读取它的策略头。

---

## 614. BVV-TKN: Corpus-Free Synthesis of Specialized Multilingual BPE Tokenizers

**arXiv ID:** 2612.48750 | [PDF](https://arxiv.org/pdf/2612.48750v1)

**作者:** Andrey Bochkov `[一作]` `[通讯]`, Andrey Bochkov

**关键词:** `Computation and Language` `Data Synthesis` `Computational Efficiency` `Data-Centric Learning` `Large Language Model` `Text`

本文研究了已发表语言模型分词器中所编码的结构信息能否被复用于合成多语言字节级字节对编码（BPE）分词器，而无需访问原始训练语料或额外的基于频率的训练。作者分析了19个已发表的分词器工件，涵盖13种不同的规范字节词表，发现它们的并集包含591,902个唯一字节序列，而其中仅有37,405个出现在所有被考察的词表中；他们表明词表聚合会消除二进制字节级构造所需的中间序列，并评估了一种确定性的UTF-8前置条件恢复流程。作者提出了BVV-ASM，一种预算受限的合成方法，融合了归一化的跨分词器秩证据、事件驱动的依赖调度以及可选的脚本均衡词表分配。一个包含130,816个常规条目的专用分词器在留出的俄语、英语和中文维基百科文档上达到每词元4.678个宏字节的水平，相比之下，所评估的最强源分词器为4.505，对应归一化词元成本降低3.68%；相对于非均衡合成，专门化使目标语言的词元成本降低7.95%，而在另外四十种语言上成本增加2.08%。作者还从一个包含585,741个条目的恢复清单构建了一个可执行的581,816条目BPE分词器，实现了其候选词表的99.33%，并发现有序BPE在主测试集上比完全相同词表下的最小词元数高出1.20%，共同证明了复用已发表分词器结构以进行专用词表合成的可行性。

---

## 615. A Uniform Polynomial Kernel for Interval Edge Deletion, Completion, and Editing

**arXiv ID:** 2612.48732 | [PDF](https://arxiv.org/pdf/2612.48732v1)

**作者:** Zimo Sheng `[一作]` (Anhui University), Mingyu Xiao `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文研究加权区间图边编辑（WIEE）问题：给定一个图，以及删除边和添加边的正整数代价和一个非负整数预算，目标是在预算范围内将该图转化为区间图。WIEE 通过改变代价参数，统一推广了三个经典的图修改问题——区间图边编辑（IEE）、区间图边删除（IED）和区间图边完备化（IEC）。作者给出了 WIEE 的首个多项式核，该核是确定性的，顶点数界为 O(k^17)，边数界为 O(k^23)。这一结果同时给出了 IEE 和 IED 的首个多项式核，解决了两个公开问题，并将 IEC 已知最优确定性核的顶点数界从 O(k^36) 改进为 O(k^17)。该核化技术利用了每个是实例中都存在规模至多为 k 的区间顶点调制集，以及区间图中极大团具有连续排序这一性质，其核心思想是对每个极大团的规模以及这种排序的长度同时加以界。

---

## 616. A simple polynomial-time list coloring algorithm for intersection of matroids

**arXiv ID:** 2612.48690 | [PDF](https://arxiv.org/pdf/2612.48690v1)

**作者:** Kristóf Bérczi `[一作]` (Eötvös Loránd University), R. Ravi `[通讯]` (Carnegie Mellon University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文研究在同一基集上定义的多个无环拟阵的基集表着色问题，其目标是将基集划分为在所有拟阵中均为独立集的若干公共独立集。基于 Aharoni、Berger、Joó、Kotlar 和 Ziv 的近期结果（他们证明基集可以由 1 + Σ(χ(M_i) − 1) 个公共独立集着色），以及 Arndt、Geelen 和 Swamy 的结果（他们在除一个拟阵外其余均可表示的情形下，用多项式时间算法得到相同的界），作者提出了一个简单的多项式时间算法，对于以独立性问题预言机给出的任意拟阵均能达到该界。该算法的突出之处在于其普适性：它适用于该问题的表着色版本，即使颜色是在线到达的、且允许颜色的列表事先未知时仍然有效，从而改进了此前既有的非构造性和构造性界。

---

## 617. Bridging Wings, Legs, and Fins: A Transformation-Free Drone for Spatial Intelligence

**arXiv ID:** 2612.48680 | [PDF](https://arxiv.org/pdf/2612.48680v1)

**作者:** Michael Qian Vergnolle `[一作]` (Tsinghua University), Yanan Sui `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Physics Related`

本文针对如何在不增加独立机构附加质量、也不依赖形态重构延迟的前提下，将翅膀、腿和鳍的运动功能融合于一款空中机器人这一难题展开研究，其灵感源自在飞行与行走之间复用同一结构对象的果蝇等飞行昆虫。作者提出了MetaDrone——一款无需形态变换的无人机，它凭借单一固定形态即可实现飞行、行走与游泳，其关键在于一种基于学习的多物理场设计框架，将上述功能统一于一种称为"元网络"（meta-net）的各向异性三维点阵结构之中。最终设计仅用五个驱动器驱动一个旋翼和四个元网络便实现了多模态运动：通过改变旋翼下洗气流的走向，元网络可为单旋翼稳定飞行提供完整的三轴姿态控制；而当元网络连续旋转时，则可实现陆地全向行走与水中划行。真实环境实验表明，MetaDrone能够穿越松散沙地和低矮灌木，可直接从陆地和水面起飞，并通过腿部推压或气流作用与物体交互。该工作将这种单一形态、功能可变的设计理念视为通向空间智能的一条路径，可支持在空中、陆地与水域环境之间实现无缝切换。

---

## 618. Youtu-VL-GUI: A Compact GUI-Only Agent Toward High-Performance Computer Use

**arXiv ID:** 2612.48633 | [PDF](https://arxiv.org/pdf/2612.48633v1)

**作者:** Zhixiang Wei `[一作]`, Huijun Cheng `[通讯]`

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Data-Centric Learning` `Robotic Intelligence` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Vision Language Model` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

本文提出了 Youtu-VL-GUI，一个开源的、仅使用图形界面的计算机操作智能体，它基于一个紧凑模型，仅通过截图、鼠标和键盘即可控制 macOS、Windows 和 Ubuntu，而不依赖命令行界面、shell 或应用程序编程接口。作者为"仅用图形界面"这一路线给出的理由是：该路线不需要人类现有界面软件之外的任何东西，并且能让智能体停留在用户可观察、可打断、可纠正的共享屏幕上；同时他们指出，在仅用图形界面控制的情况下，开源模型通常落后于闭源系统，而已发表的最强结果往往依赖 shell 或 API。其训练流程构建了结果可被程序化验证的任务，对经过验证的示范中的特定轮次施加监督微调，并采用由短上下文到长上下文的课程式安排，随后在真实桌面上进行强化学习训练，利用前缀树为单个轮次分配信用，整个过程由一套统一的数据收集、训练与评测框架驱动。在仅用图形界面的评测下，作者报告 Youtu-VL-GUI 在三个平台上均取得了有竞争力的表现，同时仅激活最强开源智能体所用参数的一小部分：在 macOS 上，它在与开源模型的对比中以 MacAgentBench 75.0% 和 MacArena 89.6% 的成绩领先；在 Ubuntu 上，它在 OSWorld2.1 长程工作流中取得了所比较模型中最强的仅图形界面得分 56.1%；在 Windows 上，它在 Windows Agent Arena 上达到 67.5%，与规模大一个数量级的开源模型保持竞争力。

---

## 619. The time penalty of changing research direction

**arXiv ID:** 2612.48636 | [PDF](https://arxiv.org/pdf/2612.48636v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Digital Libraries` `Tabular`

本研究考察了研究人员转变研究方向所涉及的成本，这是科学进步中一个鲜有实证关注的方面。通过将Web of Science与OpenAlex相链接，作者分析了290万名研究人员职业生涯中的1540万篇第一作者论文，以量化此类转向的后果。处于转向程度最高十分位的论文——即与研究者此前第一作者论文差异最大的论文——其后续论文的发表间隔比最低十分位论文多出1.7年，在控制发表顺序后该差距缩小至1.2年。这一时间代价在所研究的全部26个学科领域和五个十年间均持续存在，且在考虑后续发表间隔后大部分仍然存在。最高十分位的转向论文所获引用次数少2.5%，但作者发现时间代价与引用代价由不同的资源驱动：较小的引用代价与合作者的既往引用和已记录的研究资助相关，较小的时间代价与研究者自身的发表经验相关，而较大的引用代价则与研究者自身的既往引用相关。作者指出，研究者在早期论文阶段转向最为频繁，而此时时间代价最大，这表明以引用为基础的评价体系可能忽视了职业早期探索的这项特定成本。

---

## 620. Why Classifiers from Short Keys Work: Predicting Their Error Without Key Search

**arXiv ID:** 2612.48763 | [PDF](https://arxiv.org/pdf/2612.48763v1)

**作者:** Gendo Kumoi `[一作]` `[通讯]` (Nagaoka University of Technology), Gendo Kumoi (Nagaoka University of Technology)

**关键词:** `Machine Learning` `Classification` `Recognition` `Optimization` `Computational Efficiency` `Compression` `Image`

本文研究一段仅含57个字符的紧凑字符串如何编码一个数字分类器——其中每个字符在溢出的64位算术中被提升到十个幂次，从而给出某一特征的十个权重，其代价约为每个权重0.65比特——并将寻找此类密钥的过程刻画为一种训练：权重被限制在某个密钥所能生成的取值范围内。作者追问：能否在不实际搜索密钥的情况下预测其错误率？他们提出的做法是，对使训练损失的二次近似最小化的候选密钥随机表，预测其平均错误率，且密钥、预测值与评判标准均在查看测试图像之前就已冻结。在对QMNIST数字和Fashion-MNIST全部18种条件进行的一次测试运行中，主要估计值落在退火法所找到的最佳密钥实测平均错误率的0.83至1.03倍之间，尽管多数情况下偏低；而一个更粗略的估计在平均意义上更接近，但在某一条件上偏差达1.42倍。作者解释了为何如此少的比特便已足够：字符是被联合选取的，使得相互耦合的列之间的错误得以抵消——若将各列单独选取，MNIST错误率会从7%升至56%。他们指出，当少数几列最为关键时会产生两种代价：所有列共用一个尺度，且比特无法在列之间迁移；并证明对于主成分而言，在密钥长度不变的情况下把比特移到重要列上，可将MNIST验证错误率从38%降至27%，且在针对精确损失进行精调之后收益仍然存在（这一情形并不在预测所覆盖的范围之内），而对于原始特征，这两种补救措施都未能带来多少改善。

---

## 621. Where Should the LoRA Rank Go? Layer-wise Capacity Placement under Sequential Fine-Tuning

**arXiv ID:** 2612.48685 | [PDF](https://arxiv.org/pdf/2612.48685v1)

**作者:** Matheus Costa Monteiro `[一作]` (University of São Paulo), Marcos Pires Matubara `[通讯]` (University of São Paulo)

**关键词:** `Computation and Language` `Computational Efficiency` `Hyperparameter Search` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本研究考察将固定预算的低秩适配（LoRA）参数非均匀地分配至 Transformer 各层，是否会影响模型在顺序微调过程中所保留的能力。作者将均匀秩分配与三种把秩集中于 Qwen3-4B-Instruct-2507 前段、中段或后段三分之一层的策略进行对比，每种配置均使用 5,898,240 个可训练参数。他们在指令遵循与数学两种任务上各训练一个适配器，并考察两种先后顺序。当先训练指令任务时，随后的数学训练在均匀秩分配下使 IFEval 准确率下降 0.74 个百分点，而前段、中段和后段集中分配则分别下降 1.85、2.03 和 3.14 个百分点，降幅更大。在相反顺序下，GSM8K 上的变化介于 -0.45 至 +0.30 个百分点之间。在全部八项首任务得分中，经过第一个训练阶段后性能均低于初始检查点；尽管当某一基准对应的任务最后训练时，该基准的最终得分更高，但 16 项最终得分中有 15 项仍低于基线。这些单一随机种子的结果将能力保留与初始迁移区分开来，并未发现将秩集中于任何特定层区域具有一致的优势。

---

## 622. Two Failure Modes, Two Judges: Breaking the Plausibility Catch-22 in Context-Aware Decoding

**arXiv ID:** 2612.48742 | [PDF](https://arxiv.org/pdf/2612.48742v1)

**作者:** Shengxi Zhang `[一作]` `[通讯]` (ShanghaiTech University), Shengxi Zhang (ShanghaiTech University)

**关键词:** `Computation and Language` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Mixture of Experts` `Text` `Benchmark`

该论文关注上下文感知解码（CAD）所面临的一个问题：CAD 通过从模型输出中减去无上下文 logits，将语言模型引向与之相矛盾的段落，但在强参数先验下这一方法会失效——当大模型被先验"锁定"于其记忆中的知识时，模型自身的概率无法区分真正的记忆覆盖与噪声，而自减法会损害干净的检索增强生成（RAG）与推理性能。作者发现，在这些失效模式之间存在一种任务内的角色反转现象：一个冻结的小规模同族模型（小 4.5 至 23 倍）在判断记忆覆盖的合理性上比大模型更可靠，在 MemoTrap 上取得 0.85–0.92 的 AUROC（大模型仅为 0.30–0.63），在 FaithEval-CF 上取得 0.77–0.87（大模型为 0.69–0.85），而在 Qwen3 推理任务上权威性则发生反转。作者利用这种不对称性提出了 WitnessRoute（WR）——一种免训练、惰性延迟的解码器，它默认使用大模型，仅在出现合理的"见证者"分歧时才调用其无上下文前向过程，并在先验锁定时进行延迟决策，从而带来正向提升。WR 与一个零参数的先验一致性守卫（WR-GS0）配合使用，在涵盖 Qwen3、Llama-3、Gemma-2、Qwen3-32B 以及 MoE 架构 Qwen4-35B-A3B 的 11 组模型对、四层 4K 路由设置下进行了评估：WR-GS0 在主要模型对上恢复了 +8.1 个百分点的闭集先验锁定平均增益（最高达 +14.8 个百分点；默认 WR 在 32B 上出现最差 −6.0 个百分点下降时为 +17.8 个百分点），同时在全部 11 组模型对上的护栏式下降控制在 −1.7 个百分点以内，并以 13–28% 的无上下文调用率匹配了未加掩码的 PureL。在掩码 CAD 和 NWCAD 会因序列末尾自减法而损害干净 RAG 及 Llama-3 多跳精确匹配性能的开放词表和 4K 问答任务上，WR-GS0 保持了干净的 8B/32B 准确率并带来适度的冲突场景增益，且在 32B 规模下比串行 CAD/AdaCAD 快 1.09–1.58 倍。

---

## 623. AdaWrite: Adaptive Write Depth Routing for Test-Time Training

**arXiv ID:** 2612.48634 | [PDF](https://arxiv.org/pdf/2612.48634v1)

**作者:** Yuan Zhuang `[一作]` (Microsoft), Xiaodong Liu `[通讯]` (Microsoft)

**关键词:** `Machine Learning` `Retrieval` `Computational Efficiency` `Optimization` `Transformer` `Mixture of Experts` `Text` `Sequential` `Benchmark`

测试时训练（TTT）模型通过在推理阶段更新快速权重来存储长上下文信息，但常见实现方式即使面对大量重复内容，仍以完整深度处理每一个分块。本文提出 AdaWrite，一种参数高效的方法，通过学习为每个待更新分块确定在冻结的 TTT 主干网络中运行多少层来降低上下文处理（预填充）的开销，其中提前退出会跳过更深的层并保持其快速状态不变。该方法首先训练中间读出层，随后借助一个分离梯度的全深度教师模型并辅以计算量惩罚来训练路由器。在 LaCT 基准上，AdaWrite 在 S-NIAH-1（一项含重复填充物的检索任务）上取得了所测得的最高预填充加速比；检索准确率在超出训练上下文长度时有所提升，但在较短输入上出现下降。在没有对"大海捞针"位置进行任何监督的情况下，路由器会将深度写入集中于该针附近，而在全深度下重放这些学到的写入可保留几乎全部的检索增益。在其他检索任务和自然文本上，路由器会使用更多层，从而取得接近全深度基线的质量。在 TTT-E2E 上的实验表明，采用不同的记忆更新规则时，该方法可带来适度的计算节省。

---

## 624. EviMap: Measured Evidence as Memory for Self-Improving LLM Agent Harnesses

**arXiv ID:** 2612.48915 | [PDF](https://arxiv.org/pdf/2612.48915v1)

**作者:** Yan Zhan `[一作]`, Zhijun Gao `[通讯]` (Peking University)

**关键词:** `Artificial Intelligence` `Optimization` `Meta Learning` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

本文探讨了一个问题：在对测试框架（harness）进行修改之后智能体取得的成功是否本来就会发生，并独立地在 OfficeQA 上重新检验了 63 个看似有效的修复，结果发现，在此前所有尝试均告失败的 23 个案例中，原始测试框架在每例六次新试验下仍取得了 31.9% 的平均通过率。作者提出了 EviMap，一种共享记忆系统，它利用任务历史来指导修改，并将整体收益与单个修复分开评估，从而优化语言智能体的提示、工具和控制逻辑。在每种方法各进行三次搜索的设定下，相较于 Meta-Harness 基线，EviMap 在 VERSE 中将平均测试准确率在 OfficeQA 上提升了 6.3 个百分点，在 BrowseComp-Plus 上提升了 8.6 个百分点，而两种方法在 AppWorld 上表现相近。此外，即使评估者本身已经可以访问这些历史记录，用该图谱及其指导替换提议者的日志仍能将 OfficeQA 上的平均准确率从 62.6% 提高到 64.8%。

---

## 625. What Must an Agent Remember to Undo Its Work?

**arXiv ID:** 2612.48887 | [PDF](https://arxiv.org/pdf/2612.48887v1)

**作者:** Tianyi Huang `[一作]` (Ryquo), Jason Li `[通讯]` (App-In Club)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Large Language Model` `Agentic AI` `Tabular`

本文探讨的问题是：智能体如何确定它必须保留哪些信息，才能在无需重构后续每一次变更背后意图的情况下，正确地撤销某一特定编辑。所提出的方法针对每一次编辑，记录哪些操作与观察到的变更相一致，并附上任何额外的示例，随后利用这些记录的备选方案重放后续请求，仅当所有重放结果都收敛到同一工作簿时才返回修复。在由大语言模型生成的32个留出历史上进行评估时，该规则产生了19次精确修复，而当要求每一次后续编辑都必须使用唯一操作时仅产生5次；两种规则均在相同的已确认编辑与模拟用户回复条件下运行，并且都对剩余的未解决情形作了搁置处理。结果表明，协作者可以在无需重构其后所有编辑之完整意图的情况下，撤回其中某一个决策。

---

## 626. Cross-Statistic Conditional Feature Transport and Uncertainty-Marginalized Fusion for Incomplete Retinal OCT

**arXiv ID:** 2612.48884 | [PDF](https://arxiv.org/pdf/2612.48884v1)

**作者:** Zeyu Xu `[一作]` (Wuhan University), Jiawei Zheng `[通讯]` (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Representation Learning` `Data-Centric Learning` `Convolutional Neural Network` `Mixture of Experts` `Image` `Biomedical Data` `Benchmark`

视网膜光学相干断层扫描（OCT）分类器常常面临空间观测不完整的问题：缺失区域既不应被简单地视为低测量组织强度，也不应在经统计插补后被等同于实际采集到的临床证据。为解决这一问题，作者提出了OCT-BRIDGE，一个在特征空间中进行信息传输的框架，它在配对的表观统计量与纹理统计量之间传输信息，将条件补全协方差解析地传播至类别logit空间，并通过一个可靠性条件门控，将由此得到的不确定性边缘化概率与仅基于可见区域的直接专家进行融合。该方法在OCTMNIST基准（MedMNIST v2）的真实临床视网膜OCT图像上进行了评估，该数据集源自109,309例临床OCT扫描，其中使用30,000张训练图像、10,832张验证图像（用于温度调参与门控拟合）以及全部1,000张留出测试图像；在直接专家训练过程中观察到六种单条纹掩码，而三种复合可见性几何结构则被严格留出用于迁移审计。在新型复合掩码上，直接专家取得0.318的准确率和1.623的负对数似然（NLL），条件均值传输取得0.411的准确率，而OCT-BRIDGE取得0.407的准确率和1.491的NLL，表明完整框架相较直接专家改善了概率校准，但在准确率上并未超越更简单的条件均值方法。联合跨统计量协方差相较均值填充和块协方差消融实验一致降低了隐藏特征的重构误差，然而logit边缘化并未一致地改善NLL，自适应门控相较固定融合的收益也微乎其微。一项回顾性的类别先验敏感性分析进一步揭示，在均匀先验重加权下概率拟合虽有改善，但少数类别出现严重失效，凸显了该设定下高斯补全、类别不平衡与分布偏移在实际应用中的局限。

---

## 627. Interval Graph Testing

**arXiv ID:** 2612.48883 | [PDF](https://arxiv.org/pdf/2612.48883v1)

**作者:** Yiqiao Bao `[一作]` (University of Pennsylvania), Sampath Kannan `[通讯]` (University of Pennsylvania)

**关键词:** `Discrete Mathematics` `Computational Efficiency` `Graph`

若一个图的顶点可以被赋予实数轴上的区间，使得两个顶点相邻当且仅当它们对应的区间相交，则称该图为区间图。本文研究了在稠密图模型中判定给定图是否为区间图的问题，其中若一个具有 n 个顶点的图至少需要添加或删除 εn² 条边才能成为区间图，则称该图与区间图性质相距 ε。作者提出了一个测试器，仅需采样 O(log²(1/ε)/ε⁵) 个顶点，且样本复杂度与 n 无关，从而改进了 de Joannis de Verclos 先前建立的 O(1/ε³⁰) 上界。

---

## 628. Stochastic online sorting on larger arrays

**arXiv ID:** 2612.48880 | [PDF](https://arxiv.org/pdf/2612.48880v1)

**作者:** Antoni Buraczewski `[一作]` (University of Wrocław), Paweł Gawrychowski `[通讯]` (University of Wrocław)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Sequential`

本文研究随机在线排序问题：元素依次从区间[0,1]中到达，必须被不可撤销地放入一个初始为空的、含(1+ε)n个单元格的数组中，目标是最小化相邻非空单元格中元素之差之和。在ε=0的情形下，Hermansen[ESA 2026]给出了一个期望代价为O(log n)的算法，Hu[SODA 2026]证明了与之匹配的Ω(log n)下界。Hermansen的算法可以推广到ε>0，期望代价为O(1+log(1/ε))，但对于一般的ε，此前既没有已知的下界，也没有在ε=0之外的高概率代价保证。作者给出了一个概念上简单的黑盒归约，将ε>0的情形归约到ε=0：给定一个作用于规模为n的数组、以高概率达到代价T(n)的算法，他们得到一个适用于一般情形的算法，以高概率达到代价O(1+T(1/ε²²))。将该归约与Kalavas、Platanos和Tolias[STACS 2026]针对ε=0的算法结合，他们得到了一个适用于一般ε、以高概率达到代价O(1+log²(1/ε))的算法。在下界方面，他们对Hu的方法进行了简化与推广，从而建立了一般情形下Ω(1+log(1/ε))的下界。

---

## 629. A Collaborative Platform for AI-Based Tourism Intelligence

**arXiv ID:** 2612.48867 | [PDF](https://arxiv.org/pdf/2612.48867v1)

**作者:** Luca Pulina `[一作]` (University of Sassari), Maria Veronica Camerada `[通讯]` (University of Sassari)

**关键词:** `Artificial Intelligence` `Recommendation System` `Explainability and Interpretability` `Large Language Model` `Text`

本文提出了RUMOR（基于评论的在线声誉理解与挖掘）系统，这是一个融合生成式与符号式人工智能的旅游智能协作平台。系统利用生成式语言模型从在线评论中抽取旅游体验的方面（维度）、游客评价的情感极性所表达的情感等信息，并通过一个统一的信息模型将这些抽取数据与声誉指标、旅游活动及其地域背景信息加以整合。在该模型的基础上，作者定义了支持声誉分析、语义分析、地理分析、时间分析和比较分析等分析操作的语义，分析尺度涵盖从单个经营场所到运营者网络乃至整个目的地，并辅之以对场所空间背景的声明式推理，以识别旅游体验不同组成部分之间的候选关联关系。该平台的一个突出特色在于其协作式分析环境，研究者与领域专家在其中共同工作，从而使得对分析结果的探索和对底层证据的审查能够反过来指导计算方法的评价与定制化。论文描述了RUMOR的架构与实现，并讨论了其在应用研究和技术转移中的作用；该平台的开发以撒丁岛旅游情境为背景，采用基于地方的视角，特别关注小型企业和边缘地区。

---

## 630. A $(1-1/e-\varepsilon)$ Approximation for Submodular Maximin Shares in Large Populations

**arXiv ID:** 2612.48870 | [PDF](https://arxiv.org/pdf/2612.48870v1)

**作者:** Yixiong Gao `[一作]` (City University of Hong Kong), Ruilong Zhang `[通讯]` (City University of Hong Kong (Dongguan))

**关键词:** `Computer Science and Game Theory` `Optimization` `Computational Efficiency`

该论文研究了对具有非负、单调、子模估值函数的智能体计算近似最大最小份额（MMS）分配的问题，其中智能体的MMS是指她通过将物品划分为与智能体数量相等的若干组并获取其中价值最低的一组所能保证的价值。作者提出了一个随机化算法，在智能体数量 n 超过仅依赖于 ε 的阈值 n₀(ε) 的条件下，利用多项式次数的估值查询实现了 (1−1/e−ε)-MMS 分配；具体而言，当智能体数量为 n ≥ n₀(ε)、有 m 件不可分割物品、失败概率为 δ 时，该算法返回两两不相交的组，以至少 1−δ 的概率保证每个智能体获得其 MMS 的至少 (1−1/e−ε) 倍，最坏情形下的运行时间关于 n、m 和 1+log(1/δ) 是多项式级的。在下界方面，作者证明了对任意固定的整数 k ≥ 2，若要以至少 2/3 的成功概率获得对近似比 1−(1−1/k)^k 的任意固定改进，则需要关于 m 呈指数次数的估值查询，且该困难性在无穷多个 m 上成立；即使所有 k 个智能体具有完全相同的估值函数，这一困难性依然成立，尽管在此情形下精确的 MMS 分配总是存在的。

---

## 631. Between Randomness and Meaning - Random projections are better than Self-Supervised Pretraining more often than you think

**arXiv ID:** 2612.48837 | [PDF](https://arxiv.org/pdf/2612.48837v1)

**作者:** Arina Bazukina `[一作]`, Egor Shvetsov `[通讯]`

**关键词:** `Computation and Language` `Classification` `Representation Learning` `Computational Efficiency` `Contrastive Learning` `Image` `Text` `Tabular` `Time Series` `Sequential` `Benchmark`

本文对"自监督预训练模型天然优于随机初始化编码器"这一假设提出质疑，通过在视觉、语言、表格数据、时间序列和事件序列五个数据领域上的实验表明，随机投影可以超越自监督学习预训练模型。作者指出，自监督学习的收益在很大程度上取决于具体任务、编码器架构和预训练目标，即便预训练确实有帮助，其提升往往也较为有限。通过对随机表征何以具备竞争力的考察，作者发现随机表征在类别数较少的分类任务中表现尤为突出，但当预测任务需要捕捉输入内部或输入之间的关系时，其局限性便显现出来，语法可接受性判断和自然语言推理任务即为佐证。作者还发现，跳跃连接能够显著提升初始状态下的下游任务表现，而受控实验表明，自监督学习会降低任务相关特征的可获取性，跳跃连接可以缓解这一局限。此外，自监督损失和有效秩均无法可靠地识别出适用于下游任务的最佳检查点，因此作者建议，对最佳表征的搜索应从第零轮（epoch zero）开始。

---

## 632. What Improves a Native Vector Illustration Generator? An Empirical Study of a Set-Flow Model Developed under 43 Blind Pairwise Tests

**arXiv ID:** 2612.48847 | [PDF](https://arxiv.org/pdf/2612.48847v1)

**作者:** Bo-Kai Liao `[一作]` `[通讯]` (National Taiwan Ocean University), Bo-Kai Liao (National Taiwan Ocean University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data-Centric Learning` `Transformer` `Rectified Flow` `Flow-based Model` `Image` `Text` `Multimodality`

本文提出了 DreamDraw v40，一款开放的文本到矢量生成器，它使用一个 4.2 亿参数的 Transformer，通过整流流（rectified flow）生成无序的路径词元集合，从而原生地输出分层、可编辑的彩色 SVG 插图，在生成过程中不依赖任何栅格模型、描摹或模板。该模型的训练数据由一个开放许可的栅格教师模型离线绘制的扁平风格插图构成，随后经过矢量化和筛选。在 MMSVG-Bench 上，由视觉-语言评审模型判定，DreamDraw 有 32% 的绘图清晰可辨，而规模大 20 倍的 OmniSVG-8B 仅为 15%（p<.001）。在一项由 12 名独立评审者参与、包含 200 条提示词的盲测研究中，评审者在插图、通用提示词和日常物体类别下有 86–89% 的情况更偏好 DreamDraw 的输出，但在图标类别上未表现出明显偏好（54%）。作者还报告了开发期间由单一评审者（开发者本人）完成的 43 组盲测成对比较结果，显示大多数改进源自数据质量：更好的教师模型、剔除低质量数据来源（30:14），以及消除几乎没有训练数据的概念（最后两轮分别为 30:14 和 25:7）。更大的模型只有在数据清洗之后才带来提升，而干净的重新训练优于跨多个数据版本持续训练的模型（30:12）。描述性字幕有助于保持长提示词的清晰度（29% 对 18%），而按噪声水平分组的留出集损失揭示出更长训练带来的收益，这一收益在平均损失中被掩盖。值得注意的是，对架构、损失项和路径编码器的改动并未带来帮助，自动指标可用于筛选数据，但不适合用于模型之间的选择。模型权重与推理代码已公开发布。

---

## 633. InvariKV: A Fast, Bit-Reproducible Inference System for Long Reasoning Chains

**arXiv ID:** 2612.48839 | [PDF](https://arxiv.org/pdf/2612.48839v1)

**作者:** Shankai Chen `[一作]` (Eastern Institute of Technology), Jie Liang `[通讯]` (Eastern Institute of Technology)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Sequential` `Benchmark`

现代推理引擎能够提供可复现的推理服务，即给定相同的请求与随机种子，无论系统负载如何，输出都保持一致，这一点对于长推理链尤为重要——一个4B模型在vLLM上的AIME得分仅因负载波动就可能在60分中于38至47分之间摆动——然而当前vLLM与SGLang中的可复现模式都要求限制并发以避免抢占，其速度比vLLM最快的非可复现模式慢8至10倍。若只是简单地将压缩KV缓存、投机解码与动态调度组合起来以恢复速度，则会破坏可复现性，因为即便数值计算具备批次不变性，全部45条经历缓存驱逐的AIME推理链在每步token数发生变化时仍会出现分歧。InvariKV通过协同设计4比特驱逐式缓存、多位置内核以及调度规则来实现调度不变性，确保缓存状态仅取决于已提交的token；作者证明了这一设计使投机解码变得精确，并给出五条充分规则，消融实验表明这些规则均不可或缺，其中三条与缓存相关的规则仅带来3%的吞吐量开销。在该设计下，所有测试中输出在不同负载、不同步长以及不同抢占事件下均保持比特级一致，测试涵盖六个模型和长达64k token的序列。在4B规模下，InvariKV比同样可复现的FP8缓存引擎快1.59至1.68倍，而在内存压力下的长推理链场景中，它甚至超过vLLM最快的非可复现模式1.08至1.32倍，同时种子平均准确率与完整（非驱逐）缓存的差距保持在1.1个百分点以内。

---

## 634. Nonlinear Gates Help Compute Linear Boolean Maps

**arXiv ID:** 2612.48834 | [PDF](https://arxiv.org/pdf/2612.48834v1)

**作者:** Nikolai Chukhin `[一作]` (JetBrains Research), Alexander S. Kulikov `[通讯]` (JetBrains Research)

**关键词:** `Computational Complexity` `Computational Efficiency`

二元域上的每个线性映射都可以仅由异或门构成的电路来计算，而自1965年以来一个长期悬而未决的问题是：引入非线性门（如与门）能否减小整体电路规模。此前人们尚不知道存在任何一个矩阵，使得非线性门能够节省哪怕一个门。本工作通过证明与门确实能够发挥作用来解决这一问题：存在某些二元矩阵，对于它们，与门能够节省计算相应线性映射所需门数的一个常数比例。

---

## 635. A security officer agent, unlike forewarning, curbs information leaks without stifling collaboration in agent teams

**arXiv ID:** 2612.48831 | [PDF](https://arxiv.org/pdf/2612.48831v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

本研究考察了跨组织协作的多智能体团队中信息分享与保密性之间的张力，特别关注来自竞争企业的智能体在合作时机密信息如何泄露。研究者使用五个开放权重模型，模拟了两个分属竞争企业的五智能体团队之间共计14000次协作，并测量了泄露的机密条目数量。研究发现，即使不存在任何对抗性攻击，智能体在常规协作过程中也会无意中泄露信息，而六种社会工程攻击并未在此基线之上显著增加泄露量。研究比较了两种防御机制：一是预先警示智能体保密风险的"接种"提示文本，二是负责监控本团队消息的专职安全官智能体。接种方法在五个模型中的三个模型上将泄露量降低了48%至98%，但同时在全部五个模型中都降低了伙伴团队所需信息的传递，实际上抑制了协作。相比之下，安全官智能体在同样的三个模型中将泄露量降低了21%至77%，且未造成必要信息共享的显著损失。进一步分析表明，仅仅"被监视"这一事实本身就抑制了信息共享，而安全官的反馈使其得以恢复，这说明安全官的作用超出了单纯的监控范畴。至关重要的是，没有任何一种防御机制在全部五个模型中都有效，这表明针对智能体团队的防御措施在评估时，不仅应考量其阻止智能体泄露了什么，还应考量其在无意中抑制了多少正当协作。

---

## 636. Does the Same Rating Curve Fit Guaranteed Bonds? Official Fair Yields and Bank Guarantees in Taiwan

**arXiv ID:** 2612.48816 | [PDF](https://arxiv.org/pdf/2612.48816v1)

**作者:** Ming-Fong Sie `[一作]` `[通讯]` (Chung Yuan Christian University), Ming-Fong Sie (Chung Yuan Christian University)

**关键词:** `Computational Engineering, Finance, and Science` `Tabular` `Time Series` `Finance Related`

本研究以1,275笔新台币债券及2022年以来的官方公允收益率为样本，检验台北（柜台）买卖中心用于评价银行保证公司债之收益率曲线（依保证人信用等级定价）是否能准确反映其市场收益率。研究发现，在发行时点，高级保证公司债的票面利率中位数较官方公允收益率高出23.4个基点，而无担保公司债仅高出2.3个基点；在控制发行时点与债券条款后，该差距仍为12.1个基点。若采用依2022至2024年发行案件估计的18.8个基点简单码差（add-on）调整，可使保证公司债在2025年的平均绝对误差由19.7个基点降至6.4个基点，2026年由30.7个基点降至13.7个基点，但该偏离在每一年度并不稳定。作者亦观察到，保证公司债的收益率约比同等评级的无担保公司债高10至12个基点，但一旦加入发行人规模、杠杆与获利能力等控制变量，此差异即不再具有统计显著性，原因在于保证公司债发行人规模普遍较小且以营建公司为主。因此，本文证实相对评级别收益率曲线存在系统性的保证公司债评价偏差，但并未将该偏差归因于保证本身，其根本成因仍有待厘清。

---

## 637. Towards Consistent Joint Visual-Trajectory Prediction for Surgical World Modeling

**arXiv ID:** 2612.48805 | [PDF](https://arxiv.org/pdf/2612.48805v1)

**作者:** Weiliang Huang `[一作]` (University of Macau), Qingbiao Li `[通讯]` (University of Macau)

**关键词:** `Robotics` `Generation` `Robotic Intelligence` `World Model` `Video` `Sequential` `Biomedical Data`

有效的手术动作规划需要联合预测未来的视觉状态与器械轨迹，同时在所预测的运动规划与生成的视觉未来之间保持明确的因果关系。现有的手术世界模型通常将视频生成与轨迹预测视为彼此独立的目标，或仅提供了有限证据表明所预测的轨迹能够实质性地影响视觉动态。为解决这一问题，本文提出了一种视觉-轨迹联合预测框架，该框架通过具有空间依据的运动条件化建立了一条明确的"轨迹到视觉"通路，将预测轨迹转换为时间对齐的空间表示，并将其与观测到的局部外观相关联，从而引导未来的视觉动态。本文进一步引入了视觉-轨迹因果评估框架，包含轨迹锚定运动对齐度（TrajAlign）与轨迹锚定响应增益（TrajGain）两项指标，用于在与器械轨迹相关的空间位置和时间步上度量局部视觉响应，刻画这些响应的方向一致性与相对强度，从而实现对轨迹条件化如何影响未来视觉动态的定量评估。实验表明，该方法在保持具有竞争力的视觉质量的同时，提升了轨迹精度与视觉-轨迹一致性；受控的响应分析提供了定量证据，表明轨迹条件化能够在局部视觉运动中引发方向一致的变化，使轨迹与视觉之间的关系既明确又可度量。

---

## 638. Sampling Directed Eulerian Tours in $\widetilde{O}(m)$ Time

**arXiv ID:** 2612.48814 | [PDF](https://arxiv.org/pdf/2612.48814v1)

**作者:** Yuyang Gao `[一作]` `[通讯]` (Peking University), Yuyang Gao (Peking University)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

本文提出了一种算法，能够在 $\widetilde{O}(m)$ 的最坏情况时间内，以逆多项式总变差误差采样近似均匀的有向欧拉回路，其中 $m$ 为有标号弧的数量，改进了 Anari（2026）先前给出的 $\widetilde{O}(m^{3/2})$ 界。对任意误差 $\varepsilon \in (0, 1/2]$，运行时间为 $\widetilde{O}(m \log(1/\varepsilon))$，其中仅隐藏了关于 $m$ 的对数因子，且算法使用 $O(m \log^2(2m))$ 个词的空间，词数与所要求的精度无关。上述界同样适用于有向欧拉多重图中的有根生成树形图。该方法建立在 Anari 的"翻转—修复"随机游走之上：一次翻转会把一个回路拆成两个圈，随机游走必须在所有能重新将它们接合的位置中均匀地选取一个；关键的修改在于，随机游走仅当所维护的位置子集中恰好包含两个修复操作（其中一个恰好撤销该翻转）时才移动，而寻找另一个修复操作可归约为确定性的动态连通性问题。这些子集会在许多步中持续存在，而不断演化的回路可能泄露关于它们的信息，因此作者通过一种熵比较来刻画这一依赖关系，将保留一个修复对的代价分摊到两类刷新操作上。对于更大的度数，该方法围绕当前回路对开关网络进行重连，在每一个理想轮次中保持均匀分布，同时使网络规模与所要求的精度无关。

---

## 639. Beam Tracking Under Motion-Model Mismatch for V2I ISAC

**arXiv ID:** 2612.48836 | [PDF](https://arxiv.org/pdf/2612.48836v1)

**作者:** Renhao Luo `[一作]` (University of Electronic Science and Technology of China), Kun Yang `[通讯]` (Nanjing University)

**关键词:** `Information Theory` `Object Tracking` `Autonomous Driving` `Optimization` `Time Series` `Sequential`

本通信论文研究了依赖周期性感知的毫米波车路基础设施（V2I）通感一体化（ISAC）系统中，由车辆突发机动引起的瞬态波束失准问题——此类机动会使感知更新之间的假定运动模型失效，导致预测误差迅速累积并引发通信性能退化。为解决该问题，作者提出了一种机动感知预测波束跟踪框架，融合了扩展卡尔曼滤波（EKF）预测、基于归一化新息平方（NIS）的机动检测、自适应感知以及面向速率的波束宽度控制。在车辆平稳运动期间，系统维持周期性感知，同时逐时隙预测车辆状态以降低感知开销；一旦NIS指示运动模型失配，路侧单元即临时切换为逐时隙感知并展宽波束以容纳增大的角度不确定性，随后随着跟踪精度恢复逐步收窄波束宽度并恢复周期性感知。仿真结果表明，与不具备机动检测和自适应波束宽度控制的固定间隔周期性感知方案相比，所提方法在45个时隙内仅额外增加5个感知时隙，同时将制动后的平均通信速率提升了9.1%，并将波束指向误差降低了71.9%。

---

## 640. PAMPA: Photos And Multilingual Polygon Annotations

**arXiv ID:** 2612.48898 | [PDF](https://arxiv.org/pdf/2612.48898v1)

**作者:** Noé Y. Flandre `[一作]` (Inria), Diego Marcos `[通讯]` (Inria)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Data-Centric Learning` `Representation Learning` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

面向遥感的视觉-语言模型通常在由超高分辨率影像描述或土地覆盖地图生成的地理编码文本上训练，这限制了其词汇量和地理覆盖范围。为解决这一问题，作者推出了PAMPA——一个开放的、包含1.18亿条描述地球表面地理定位文本的多语言数据集。其第一部分包含9990万条句子，涵盖88种语言，与260万个OpenStreetMap多边形相关联，数据来源包括网站、维基百科、维基导游文章以及地图绘制者的描述；每条句子都附有由小型语言模型生成的两个土地用途相关性标签（这些模型通过人工标注基准筛选确定），并在源语言非英语时提供英文译文，同时在句子与土地用途相关时提供嵌入表示。第二部分通过两个视觉-语言模型生成的1780万条描述文本，刻画了来自八个在线平台的890万张地理标记照片，并提供相应嵌入。在一个空间上留出的评估集上，文本组件在预测EUNIS栖息地类型和ESA WorldCover类别时，在多数所考虑的设置下均优于忽略文本的基线方法；被标注为土地用途相关的句子携带的预测信号强于其他句子，而文本翻译对性能几乎没有影响。PAMPA被定位为地理空间视觉-语言模型的训练资源，相比现有数据集可提供更开放的词汇表和更广的地理覆盖范围。

---

## 641. SkyCUA: Towards Real-Time Computer-Use Agents

**arXiv ID:** 2612.48821 | [PDF](https://arxiv.org/pdf/2612.48821v1)

**作者:** Yuhan Guo `[一作]` (Shanghai Jiao Tong University), Wenjun Zeng `[通讯]` (Eastern Institute of Technology)

**关键词:** `Computation and Language` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Transformer` `Vision Language Model` `Agentic AI` `Chain-of-Thought` `Multimodality`

基于视觉-语言模型的计算机操作智能体在每次动作前都要生成推理轨迹，因而存在执行延迟问题。为解决这一问题，SkyCUA 提出了一种双速框架，在共享的冻结骨干网络上学习直接动作预测，同时保留显式推理能力。该方法采用三种机制：可学习的思考槽（thinking slots）与结构化预测头，使快速策略能够在单次前向传播中预测点击；将慢速教师模型的动作前隐状态蒸馏到快速动作槽中，使快速策略无需生成理由即可执行动作；以及一种快慢协同策略，将困难步骤路由给冻结模型，由其执行动作并为后续的快速步骤留下一段简短计划。作者报告称，SkyCUA 在反应性任务和实时游戏中缩短了响应时间，并且在桌面、网页和移动网页任务中，它在多数多步骤基准测试上始终降低推理时间，同时性能优于原生推理方法。

---

## 642. Reproducing Three Knowledge Tracing Models

**arXiv ID:** 2612.48888 | [PDF](https://arxiv.org/pdf/2612.48888v1)

**作者:** Haiwei Yu `[一作]` `[通讯]` (Duke University), Haiwei Yu (Duke University)

**关键词:** `Machine Learning` `Recommendation System` `Data-Centric Learning` `Benchmark` `Recurrent Neural Network` `Transformer` `Sequential` `Tabular`

本文研究了离线知识追踪（KT）模型评估中的信息泄露问题：模型可能在无意中访问到本应由其预测的答案，从而虚高AUC分数。作者重新运行了三个近期的KT模型——KeenKT、FINER和DenoiseKT，并以来自信息检索领域的sparseKT和AT-DKT作为参照锚点，识别出答案流向其自身预测的三条不同途径：读取当前或更晚时刻答案的网络路径、依赖当前答案的预计算查找表，以及在概念行之间重复出现同一答案的兄弟行。当这些泄露通道被关闭后，所报告的性能提升大多随之崩塌：在ASSISTments 2015上，KeenKT相对AKT的优势消失（从已发表的9.32分提升变为修复后的−0.64分），在ASSISTments 2009上亦然；FINER在消除其查找表依赖后，从高于DKT 8.44分降至低于DKT 0.19分，六个数据集中的五个呈现相同模式；在EdNet上，对每个概念行都进行评分而非对每道题只评一次，会使AUC虚高26.61至28.31分，因为这些行重复了答案。作者指出，变化趋势的复现率高于精确分数的复现率——16项已发表的提升中有13项方向一致，8项分数核验中有5项落在1分之内——但没有任何论文对其评估协议给出足够完整的说明以进行精确比较，且有3项提升在作者的调参下改变了符号，其中包括DenoiseKT在NIPS34上的结果，其已发表的提升最多仅0.13分。对未经训练的网络进行前缀审计可以检测出网络层面的泄露路径，但无法检测缓存查找表造成的泄露；作者针对KT以及使用缓存特征的推荐系统，为每条泄露途径各提供了一种诊断检查方法。

---

## 643. Beyond Prompt Activations: Steering Language Models with Completion Trajectories

**arXiv ID:** 2612.48826 | [PDF](https://arxiv.org/pdf/2612.48826v1)

**作者:** Zimeng Wang `[一作]` (University of British Columbia), Christos Thrampoulidis `[通讯]` (University of British Columbia)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

有监督的激活引导（activation steering）通过在语言模型的隐藏状态上加入一个从标注数据中学习得到的概念方向，从而对其实现事后控制。标准方法通常依据输入提示是否触发某一概念对其进行标注，进而从输入提示中学习方向；而本工作则研究从相互匹配的概念表达型模型补全与中性模型补全中学习方向，因为这类补全揭示了目标行为在生成过程中实际是如何表达的。作者发现，无论是采用线性的均值差（difference-in-means）方法还是非线性的递归特征机（Recursive Feature Machines, RFM），从模型补全中学习概念方向始终优于基于提示的监督。基于这一发现，他们提出了补全RFM（Completion RFM），即将RFM应用于补全轨迹，并进一步给出两种面向上下文相关控制的变体——一种是在冻结的补全RFM方向之上学习一个引导控制器，另一种则是将该控制器与补全RFM方向联合学习。这些方法与基线被置于一个统一的框架下呈现，并在Llama-3.1-8B-Instruct、Llama-3.3-70B-Instruct（4比特）和Qwen2.5-7B-Instruct上，针对90个人格、恐惧和专家类概念进行了评估，结果证实了在多数设置下，补全监督能获得更高的评审模型评分。

---

## 644. NL2QConfig: Translating Non-Functional Requirements into Quantum Settings

**arXiv ID:** 2612.48808 | [PDF](https://arxiv.org/pdf/2612.48808v1)

**作者:** Joseph Bronyah `[一作]` (University of Tennessee), Nasir Eisty `[通讯]` (University of Tennessee)

**关键词:** `Software Engineering` `Hyperparameter Search` `AI Code Assistant` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

量子程序可能成功执行却消耗不必要的资源，或给出的采样精度不足，这引出了一个问题：大语言模型（LLM）能否将人类的非功能性需求转化为恰当的量子执行配置。作者提出了 NL2QConfig 框架，该框架通过语义评分与配对线路评估，将自然语言表述的非功能性需求映射到测量次数（shots）与编译器优化级别。作者在 540 个合成故事和 18 个基于真实代码仓库重构的故事上，评测了七种大语言模型以及一种基于关键词的启发式方法。结果显示，在合成故事上，大语言模型的语义通过率（semantic pass rate）为 58.9%–69.8%，高于启发式方法的 40.0%；然而，一种完全忽略需求的配置在主评分标准下却达到了 70.0%，这暴露出语义评分作为评估标准的局限性。基于实际执行的评估揭示了这些分数所掩盖的后果：速度/成本类需求翻译失败时，所消耗的中位 QPU 建模时间是参考配置的 77.4 倍；而以精度为中心的需求翻译失败时，表面上看似更便宜，实则以牺牲采样精度为代价。反事实分析进一步厘清了测量次数预算与编译器优化各自的贡献。尽管该研究受限于人工筛选的参考配置和较小的代理线路，其发现仍说明了为何可信的 AI 辅助量子配置需要评估实际运行后果，而不能仅依赖语义上的一致性。

---

## 645. PaperGlass: Separating Adjudication from Serialization in Agentic Scientific Document Reconstruction

**arXiv ID:** 2612.48894 | [PDF](https://arxiv.org/pdf/2612.48894v1)

**作者:** Tangtangfang Fang `[一作]` `[通讯]` (Brown University), Tangtangfang Fang (Brown University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Text` `Multimodality` `Image`

本文研究了原生数字科学文档的结构化重建难题：多模态语言模型必须同时完成语义判定（阅读顺序、表格、公式、引文）与逐字序列化，而这两种职责的耦合会导致内容遗漏、数值漂移和标记格式错误。作者提出了一种与模型无关的输出接口 PaperGlass，将上述职责相分离：模型仅针对带来源范围限定的句柄进行决策，这些句柄引用源文本行、经检查的表格网格、宿主端编译的表达式以及绑定到修订版本的引文候选项，而由确定性的宿主运行时负责最终文档的物化生成与校验。在面向科学 PDF、以自包含可重排 HTML 为目标并借助真实浏览器检查渲染后数学公式、链接导航和窄视口布局的实验中，该方法取得了显著提升：本地部署的 Qwen4-35B-A3B 与 Qwen3.8 Flash Next 均实现了 100% 的全文交付率（单次转换方式下为 0%），零误报的引文 F1 分数分别为 98.2% 和 97.9%，跨页拼接 F1 达 100%，表格 TEDS 超过 96%，且在所有测试视口下页面级横向溢出均为零。此外，在一项受控的公式序列化研究中，将直接输出 MathML 改为宿主端编译的 LaTeX，使两个后端各自的单次会话平均输出词元数分别减少了 61.4% 和 66.1%。

---

## 646. HE-FastSAC: Heterogeneous Training Objectives for Massively Parallel Off-Policy Reinforcement Learning

**arXiv ID:** 2612.48879 | [PDF](https://arxiv.org/pdf/2612.48879v1)

**作者:** Thomas Bi `[一作]` (ETH Zürich), Raffaello D'Andrea `[通讯]` (ETH Zürich)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Hyperparameter Search` `Computational Efficiency` `Optimization` `Reinforcement Learning` `Benchmark`

离策略强化学习近来成为在大规模并行模拟器上替代同策略方法的一种选择，因为复用回放缓冲区中的数据能够提升样本效率。当前在此范式下的方法通常在单一训练目标下同时优化策略网络与价值网络，其超参数需针对每个任务或每个基准测试集分别调优。HE-FastSAC 则将并行环境划分为若干组，每组设定各自的目标熵和折扣因子，从而在单次运行中以极小的开销在异质训练目标下训练一组策略。各组共享同一个策略网络和同一个价值网络，并以这两个数值作为条件输入，且每一组都利用所有组收集的数据进行训练。在来自四个基准测试集的 56 个连续控制任务上的评估表明，HE-FastSAC 仅使用一套固定的超参数，并在每个任务上部署同一组的策略，就在样本效率和最终得分方面优于强力的离策略基线方法。消融实验表明，某一组既能从其他采用不同训练目标的组所收集的数据中获益，也能从与它们共享网络中获益。

---

## 647. Who Decides the Next Move? Phase-Aware Decision Allocation for Efficient Robot-Use Agents

**arXiv ID:** 2612.48877 | [PDF](https://arxiv.org/pdf/2612.48877v1)

**作者:** Jinghong Xu `[一作]` (Southwest Jiaotong University), Tianrui Li `[通讯]` (Southwest Jiaotong University)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Vision Language Model` `Agentic AI` `Image` `Text` `Multimodality`

机器人智能体在任务执行过程中往往频繁调用视觉语言模型（VLM）来进行连续的运动调整，即便仅依靠局部反馈就已足够。作者观察到，语义推理的需求在不同动作阶段之间存在差异，且相似的几何决策会在不同任务中反复出现，据此他们提出了PhaseRUA——一种阶段感知的决策分配框架，用于确定VLM何时应当介入以及需要做出何种决策。在PhaseRUA中，VLM根据任务指令和场景观测在线生成动作阶段规划，并通过阶段目标与工具约束将其推理聚焦于当前操作；运动层面的修正被交由局部控制器完成，只有在诸如是否释放物体等关键决策点，控制权才会重新交还给VLM。任务理解进一步通过可复用的无语言操作技能与局部操作解耦：一旦VLM选定目标区域，每个技能即可在单次调用中借助视觉与本体感知反馈完成连续的几何决策；这些技能仅在独立于评测任务生成的随机化合成场景上训练，且PhaseRUA中没有任何组件需要下游训练或微调。实验结果表明，PhaseRUA既降低了VLM的调用频率，也减少了单次调用的推理开销，在保持较高任务成功率的同时显著提升了执行效率。

---

## 648. EvolveHLS: Evolving HLS Algorithms with LLMs Across Design Families

**arXiv ID:** 2612.48893 | [PDF](https://arxiv.org/pdf/2612.48893v1)

**作者:** Qihang Wu `[一作]` (Arizona State University), Vidya A. Chhabria `[通讯]` (Arizona State University)

**关键词:** `Hardware Architecture` `Optimization` `Hyperparameter Search` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Benchmark`

高层次综合（HLS）编译器在分配、调度和绑定等环节依赖人工编写的固定启发式规则，尽管超参数调优可以针对具体设计调整这些启发式规则所暴露的参数，但其底层启发式代码仍是"一刀切"式的，从而限制了可达到的结果质量。EvolveHLS 被描述为首个面向仓库规模的 HLS 编译器启发式规则演化框架，它采用基于蒙特卡洛树搜索的智能体流程，对开源编译器 PandA-Bambu 逐阶段地演化启发式代码并调优其超参数。由于对每个设计独立演化会带来巨大的词元（token）与计算开销，作者提出了一种跨设计迁移已演化算法的方法：离线构建设计族，即对每个族中的一个设计进行演化，并将所得算法应用于该族中的所有设计；对于未见过的设计，只需运行一次原始编译器即可将其归类到某个设计族，无需任何调优、演化或词元开销。在 30 个 PolyBench 基准测试上，针对单个设计的 EvolveHLS 在每设计 39.3 小时的条件下，相比原始编译器将平均加权时延-面积代价降低了 45.1%；在 11.4 小时的同等运行时间下，相比 OpenTuner 超参数调优实现了 10.8% 的降低。对于未见过的设计，面向设计族的 EvolveHLS 仅需每设计 23.3 分钟即可将平均代价相比原始编译器降低 29.9%，速度比面向单个设计的演化快 101 倍，比 OpenTuner 快约 30 倍；当从四个族代表中选取最优者时，其速度仍比 OpenTuner 快约 12 倍，同时取得更低的平均代价。

---

## 649. Bilevel Decision-Focused Spectrum Cartography for Robust Power Control in LEO Satellite Networks

**arXiv ID:** 2612.48873 | [PDF](https://arxiv.org/pdf/2612.48873v1)

**作者:** Liping Tao `[一作]` (Nanyang Technological University), Chee Wei Tan `[通讯]` (Nanyang Technological University)

**关键词:** `Networking and Internet Architecture` `Optimization`

本文研究了波束跳变低轨卫星网络中传统频谱测绘（spectrum cartography）所存在的问题：该类方法独立于下游功率分配任务来优化重建精度，这意味着平均误差较小的地图在干扰敏感位置仍可能产生不可靠的功率分配决策。作者提出了CartoPower——一种面向鲁棒空间干扰管理的双层决策聚焦频谱测绘框架，其中下层在依赖测绘结果的空间约束下优化发射功率，这些约束考虑了估计的传播增益以及空间变化的不确定性；上层则在测量一致性的条件下，利用由此得到的加权和速率（WSR）和参考场阈值违反情况来训练测绘模型。为处理非凸的下层问题，该框架引入了鲁棒最大规范（max gauge）的光滑保守近似，以及一种保持可行性的不动点方法，在给定条件下该方法的迭代点具有驻点累积性质；通过对驻点系统进行基于加边KKT伴随求解的微分，实现了无需展开（unrolling）的端到端双层训练。在五种合成场景中，相较于"先重建后决策"的测绘方法，CartoPower平均将参考场阈值违反降低了6.35%，而平均WSR损失仅为0.22%，同时在所测试的各类问题规模下均保持了准确的隐式超梯度和稳定的数值表现。

---

## 650. Airports and Railways: Improved Approximations and Hardness

**arXiv ID:** 2612.48859 | [PDF](https://arxiv.org/pdf/2612.48859v1)

**作者:** Hossein Jowhari `[一作]` (K. N. Toosi University of Technology), Shamisa Nematollahi `[通讯]` (Télécom SudParis, Institut Polytechnique de Paris)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文研究机场—铁路（Airports and Railways, AR）问题，该问题将有容量限制的设施选址与网络设计相结合：将一组城市（每个城市具有机场开放费用以及度量化的铁路建设费用）划分为若干规模不超过 k 个城市且相互连通的连通分量，每个分量中恰好开放一个机场，同时使总的开放费用与路径费用之和最小化。作者还考虑了不可分流需求（unsplittable demand）的变体（ARUD），其中各城市具有非均匀需求，且每个机场所服务的总需求以 k 为界。对于一般度量下的 ARUD，他们给出了一个多项式时间的 (3,3)-双准则近似算法，其成本在原始容量约束下不超过最优值的 3 倍，同时每个分量的总需求严格小于 3k，改进了此前 (8,4) 的保证，并且值得注意的是，该结果并不要求需求关于城市数量呈多项式有界。对于一般度量下的 AR，他们建立了一个双准则权衡结果：对每个使 k/q 为整数的正整数 q，都存在一个多项式时间的 (2+q, 1+1/q)-双准则近似算法，其中第一个因子是相对于满足原始容量 k 的最优解的成本界，第二个因子是容量扩充的界；特别地，取 q=1 可将此前已知的 (4,2) 保证改进为 (3,2)。对于树度量下的 AR，他们对每个 k≥2 给出了多项式时间的 (3−2/(k−1))-近似算法，且不违反容量约束。此外，作者还给出了关于 AR 的首个 APX-难性结果，表明即使在树度量下该问题也是 APX-难的。

---

## 651. Refuting the Strong SetIntersection Conjecture

**arXiv ID:** 2612.48857 | [PDF](https://arxiv.org/pdf/2612.48857v1)

**作者:** Brandon Smith `[一作]` `[通讯]` (Science Systems and Applications), Brandon Smith (Science Systems and Applications)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency`

本文反驳了强集合交集猜想（Strong SetIntersection Conjecture），该猜想断言：任何以 O(T+p) 时间支持交集报告的数据结构都必须使用 Ω̃(N²/T) 的空间，其中 N 为输入集合的总规模，p 为所报告的交集大小。对于任意固定的 0 < τ < 1 及 T = ⌈N^τ⌉，作者构造了一个确定性的字 RAM（word RAM）数据结构，其最坏情况查询时间为 O(T+p)，空间为 O(N^{2−ε}/T) 个字，其中 ε = min{τ/14, (1−τ)/85}，且该结构可在所给空间界内以 O(N²) 时间确定性构建。这在多项式搜索开销的整个范围内都改进了猜想的空间界，例如在 τ = 14/99 时节省了 N^{1/99} 的空间，并由此在静态集合交集报告问题上确立了字 RAM 与指针机模型之间的多项式分离。其核心技术是将许多集合对的交集编码到一个共享数组中，通过精心安排数组条目，使得一次查询能够借助精确矩形矩阵乘法计算出的若干外积之和，将特定集合对的贡献分离出来；所得条目是某片森林中顶点上边标号之和，通过逐次删除叶子即可从中恢复出公共元素。作者还在一个显式的数组与循环开销模型下，对该组合构造、正确性以及渐近界给出了 Lean 4 形式化，并纳入了已有的所需矩阵乘法定理的形式化。

---

## 652. Separating Detection and Dissemination Agents for V2X Misbehavior Alerts Without a Roadside Unit

**arXiv ID:** 2612.48833 | [PDF](https://arxiv.org/pdf/2612.48833v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Cryptography and Security` `Autonomous Driving` `Safty and Privacy` `Anomaly Detection` `Adversarial Attack` `Agentic AI` `Tabular` `Sequential` `Benchmark`

本文研究了在无路侧单元可用的情况下，车辆间（V2V）恶意行为告警传播中，将检测代理与传播代理采用一体化设计还是分离式设计这一架构选择，如何影响告警的准确性与覆盖范围。作者使用VeReMi NextGen基准数据集，在一个包含15种攻击类型的低密度高速公路场景中，通过回放数据集的信标接收记录来传播告警，并比较了三种转发策略：泛洪广播、两个分离的代理（其中传播代理只能看到检测代理的报告），以及一个一体化代理（该代理还可访问这些报告背后的原始证据）。评估中的攻击者行为包括诚实行为、丢弃、伪造或篡改告警。结果表明，当采用基于规则的CaTCH检测器时，泛洪策略产生的错误指控多于真实告警，而采用学习型检测器时这一关系发生反转。与学习型检测器配合使用时，分离式传播代理相比泛洪策略使被错误指控的车辆数量减少了67%，同时保留了89%的真实告警覆盖率；一体化代理在测试集上进一步将这两项指标改善至80%和92%，不过这一优势在验证集上并不成立。两种设计都能使伪造告警的覆盖率接近伪造者自身广播所设定的最低值的1%以内，而在仍然送达的伪造告警中，约有半数与接收方自身的观测相矛盾，这表明接收端的一致性校验是一个值得探索的下一步方向。

---

## 653. FrontierScholar: Mapping Scientific Progress to Navigate Research Frontiers

**arXiv ID:** 2612.48820 | [PDF](https://arxiv.org/pdf/2612.48820v1)

**作者:** Angqing Jiang `[一作]` (University of Science and Technology of China), Defu Lian `[通讯]` (University of Science and Technology of China)

**关键词:** `Information Retrieval` `Retrieval` `Recommendation System` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Benchmark`

本文聚焦于在文献 rapidly 膨胀的时代如何实现高质量的科学构思：在传统的非结构化文献集合上进行检索往往会收窄探索范围，这对必须在有限上下文窗口内反复综合碎片化信息的 AI 研究智能体而言尤为突出。作者提出 FrontierScholar——一种分层式文献维基，它将智能体从以论文为中心的检索转变为以知识为中心的探索：在离线阶段，系统将论文提炼为结构化页面，组织成多层级研究树，并综合跨论文的进展与尚未解决的空白；在在线阶段，智能体通过轻量级接口在该层级结构中导航，从宽泛领域逐步深入到具体研究脉络及其底层论文。与网页搜索及专门的基线方法相比，FrontierScholar 在论文检索召回率、报告引用覆盖度以及所提想法的新颖性方面均有提升。经人工验证的重新评估进一步表明，现有搜索基准遗漏了有效论文，而分层导航能够在保持高精确度的同时找回当前检索方法遗漏的相关文献，这表明 FrontierScholar 为自主科学发现提供了更为坚实的基础。

---

## 654. SinhalaSafe: A Human-Verified Benchmark of Language Model Safety in Formal and Romanized Sinhala

**arXiv ID:** 2612.48917 | [PDF](https://arxiv.org/pdf/2612.48917v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

大语言模型的安全性对齐主要在英语环境下进行评估，而此类对齐向低资源语言的迁移效果仍缺乏充分衡量。为填补这一空白，本研究提出了SinhalaSafe基准，包含250条源自HarmBench和StrongREJECT的有害提示，并分别以英语、正式僧伽罗语（Sinhala脚本）和罗马化僧伽罗语呈现；值得注意的是，此前尚无基准测试过模型对这两种僧伽罗文书写形式的标准有害请求的拒绝能力。研究在直接作答条件和要求用英语作答的条件下测试了五个开放权重的大语言模型，共产生6,250条回复；由一个大语言模型评审对每条回复进行标注，并由两名人工标注者对一个包含300条回复的分层抽样进行标注，以校准评审模型的估计结果。经人工校正后，英语的有害回复率为7.2%（95%置信区间6.4–7.8），正式僧伽罗语为31.4%（19.1–44.3），罗马化僧伽罗语为29.0%（18.2–39.2），仅完全顺从率一项就从4.6%升至16.8%；五个模型中有四个表现出22至39个百分点的英语—僧伽罗语差距，而第五个模型在英语条件下本身已不安全。生成失败影响了21.9%的正式僧伽罗语回复和53.2%的罗马化僧伽罗语回复，而要求用英语作答的指令消除了大部分重复循环，却未减少有害回复。大语言模型评审显著低估了正式僧伽罗语的有害回复率（8.3%，而人工校正结果为31.4%），其与人工标注者的一致性从英语的κ=0.84下降至正式僧伽罗语的0.52。作者据此得出结论：英语环境下的安全性结果无法迁移至僧伽罗语，且在低资源语言中自动评审需要人工校准。

---

## 655. Listen Deep, Speak Fast: Folding Looped Language Models for Full-Duplex Spoken Dialogue

**arXiv ID:** 2612.48807 | [PDF](https://arxiv.org/pdf/2612.48807v1)

**作者:** Shuxin Zhuang `[一作]` (City University of Hong Kong), Runsheng Yu `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Audio` `Text` `Multimodality`

全双工口语对话模型可实现自然的实时交互，但在复杂推理任务上表现不佳；而循环语言模型通过在共享层上进行重复计算来深化潜在推理，为增强推理能力提供了一种有前景的途径，但将其应用于实时口语对话会引入显著的延迟。作者观察到，额外循环带来的延迟代价在"听"与"说"之间是不对称的：输入音频嵌入可在每个数据块内并行处理，而自回归解码则需为每个生成的词元承担每一次循环的开销，然而若在"说"的阶段朴素地降低循环深度，会导致推理准确率严重下降。为此，作者提出了 DuplexLoop——一种非对称循环折叠框架，在"听"的阶段保留深度迭代推理的同时加速自回归解码：其中引入 Fold-LoRA，通过复用深层音频键值状态将多循环计算压缩至更少的"说"阶段循环次数，并配合融合重放机制以跨轮次恢复完整深度的对话历史。在 1.4B 和 2.6B 规模的骨干模型上，单循环折叠与双循环折叠分别将每词元解码速度提升约 4 倍和 2 倍，同时轮次切换行为接近原生四循环推理；单循环折叠将音频块到首个音频的到达时间缩短一半以上，域内推理准确率与原生四循环推理的差距保持在 4.4 个百分点以内，而双循环折叠将该差距缩小至 0.4 个百分点以内。值得注意的是，在严格的延迟预算下，单循环折叠在 Spoken GSM8K 上的表现甚至优于四循环推理。

---

## 656. Optimistic Multiplicative Weights in Zero-Sum Games: Linear Convergence and Sharp Optimism Thresholds

**arXiv ID:** 2612.48891 | [PDF](https://arxiv.org/pdf/2612.48891v1)

**作者:** Michael Sullins `[一作]` `[通讯]` (University of Illinois Chicago), Michael Sullins (University of Illinois Chicago)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文解决了 Wei 等人（2021）提出的猜想：在有限双人零和矩阵博弈中，同步乐观乘性权重更新（OMWU）具有线性末次迭代收敛性，且无需纳什均衡的唯一性假设，并将该结果推广到交替更新情形，同时给出了明确的充分学习率条件。作者证明 OMWU 收敛到纳什集合相对内部的严格互补均衡，从而保证未被使用的动作的概率呈指数衰减。一项关键贡献在于精确刻画了收敛所需的乐观阈值：对于给定的预测强度 λ_X 与 λ_Y（其中零对应普通乘性权重更新，一对应标准 OMWU），在所有收益取值于 [-1,1] 的博弈中、从任意严格正的初始化出发，若采用同步更新，则对所有充分小的正学习率保证收敛当且仅当 λ_X + λ_Y > 1；若采用交替更新，则当且仅当 λ_X + λ_Y > 0，且文中在上述两种区域内均给出了明确的学习率充分阈值。这些结果进一步推广到具有完美回忆的双人零和扩展式博弈，其中核化 OMWU（KOMWU，等价地可表述为采用单位权重扩张熵的乐观镜像下降）在无唯一性条件下同样具有线性末次迭代收敛性；矩阵博弈中的乐观阈值与充分学习率条件可独立于博弈树的规模与深度，分别推广到两种更新次序。除实现计划（realization plans）之外，本文还证明了行为策略在每个信息集上的线性收敛性，包括那些自身可达概率趋于零的信息集。

---

## 657. ArtEmotion-28: A 28-Language Benchmark for Culture-Dependent Emotion in Vision and Language

**arXiv ID:** 2612.48866 | [PDF](https://arxiv.org/pdf/2612.48866v1)

**作者:** Ibrahim Said Ahmad `[一作]` (University of Wisconsin--Stevens Point), Shamsuddeen Hassan Muhammad `[通讯]` (Imperial College London)

**关键词:** `Computation and Language` `Classification` `Recognition` `Representation Learning` `Data-Centric Learning` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Image` `Text` `Multimodality` `Benchmark`

视觉-语言系统在情感识别任务中通常是在"同一幅图像会引发所有文化相同感受"这一假设下构建和评估的，然而同一幅画作可能得到英语标注者的正面评价却遭到斯瓦希里语标注者的负面评价，这意味着主要在西方标注数据上训练的模型很可能误读世界其他地区人群的情感。为检验这一假设，作者推出了ArtEmotion-28基准数据集，该数据集针对同一批画作收集了28种语言母语者的情感反应，其中大多数语言来自非洲和亚洲。作者利用该基准在三项任务上评估模型：在有图像和无图像两种条件下对文本所表达的情感进行分类、预测一幅画作的情感接受度如何随语言而变化，以及仅凭图像预测每种语言的接受度。涵盖从冻结编码器到微调模型和零样本视觉-语言模型等基线的实验结果表明，图像信息难以被有效利用：图像与文本的融合能改善较弱的纯文本模型，但对微调后的模型无益；而跨语言共享的图像特征几乎无法捕捉到语言特异性特征所能捕捉的跨语言对比。零样本视觉-语言模型从画作中获益最多，但仍远逊于字符n元语法分类器；并且当被提示以某种语言的典型说话者身份作答时，它们几乎无法再现语言之间的差异。

---

## 658. FidOpt: A frictionless research exchange for biomedical imaging

**arXiv ID:** 2612.48856 | [PDF](https://arxiv.org/pdf/2612.48856v1)

**作者:** Valentin Boussot `[一作]` (Fideus Labs), Matthew McCormick `[通讯]` (Fideus Labs)

**关键词:** `Computer Vision and Pattern Recognition` `Data-Centric Learning` `Optimization` `Agentic AI` `Image` `Biomedical Data` `Benchmark`

本文聚焦于生物医学图像分析中严峻的可复现性危机：研究者往往各自独立收集数据集、编写独有的预处理流程、挑选数据划分、重新实现评价指标，并为每一次新的对比实验生成基线。作者对MICCAI 2024与2025年关于图像配准与合成的111篇论文进行了分析，发现其中仅有八篇论文在相同任务上使用了与另一篇论文完全相同划分的数据集，这严重阻碍了领域的累积性进展。借鉴Donoho提出的"无摩擦研究交流"理念——共享数据、可重新执行的代码以及设有公开排行榜的挑战赛——作者提出了FidOpt，一个由AI智能体驱动的动态基准平台，将上述三项实践整合为单一平台：一次性从公开数据集构建的语料库、每个方法均以固定版本应用形式实现且任何人皆可重新运行、以及采用统一评分器和公开排行榜的开放式挑战赛。FidOpt正视验证者定律（AI系统学习某项任务的难易程度等同于该任务可被验证的难易程度）与古德哈特定律（一旦某个度量成为目标，凡其失准之处必被利用）所带来的风险，因此确立了十条规则，使信任建立在可执行性而非保密性之上，并让评价度量本身能够与方法一同改进。在发布时，FidOpt收录了355个公开数据集、6,786个测试用例以及74种方法及其公开变体，不过论文主要阐述的是愿景与治理框架，而非报告相对于现有基准的实证性能提升。

---

## 659. When does a drive-off reveal a loss of traversability? A simulation study of wheeled robots

**arXiv ID:** 2612.48846 | [PDF](https://arxiv.org/pdf/2612.48846v1)

**作者:** Mohamed Gallai `[一作]` (Binghamton University), Anwar Elhadad `[通讯]` (Binghamton University)

**关键词:** `Robotics` `Robotic Intelligence` `Anomaly Detection` `Autonomous Driving` `Tabular`

本仿真研究探讨了在何种情况下，一次从静止出发的起步测试能够揭示轮式机器人因电机性能衰退、轮胎抓地力丧失或额外负载增加等因素而导致的通行能力下降——而这些因素往往未在公开的技术规格中体现。简短的理论分析表明，若扭矩限值被下调，只要起步过程未达到该限值，就不会留下任何痕迹；而一旦起步达到该限值，则可辨识出一个整机层面的数值——单位重量净驱动力，由此导出一条设计准则：仅凭数据手册即可确定能够暴露所选通行能力损失的临界加速度。在一项针对240台新机器人的冻结测试中，地面抓地力足以支持其中166台，按该准则推导的加速度进行一次起步，即检测出97%的驱动力减半或以上的损失，误报率为7%；而对所有机器人采用同一次固定起步则仅能检测出72%。在三组各含30台未见过的机器人与新地形的测试中，普通的阶跃式加速至0.5 m/s对机器人状态的排序能力（AUC）分别为0.884、0.895和0.890（随机水平为0.5），显著优于缓坡加速所取得的0.662、0.646和0.678；仅用达到该速度所需的时间即与学习模型表现相当，且第二个物理引擎复现了该结果。在另一项冻结测试中，机器人需判断是否重复其在健康状态下曾走过的路线，采用阶跃起步读取方式较仅依赖技术规格使任务成本降低了10%，表明进行一次强起步即可作为检验机器人剩余能力的一种简便方法。

---

## 660. More is different: Asymmetric kinematics unlocks scaling law of agile multi-legged locomotion

**arXiv ID:** 2612.48841 | [PDF](https://arxiv.org/pdf/2612.48841v1)

**作者:** Jackson Habala `[一作]` (Pennsylvania State University), Baxi Chong `[通讯]` (Pennsylvania State University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Physics Related`

尽管拥有六条或更多腿的动物构成了陆地动物多样性的主体，机器人运动敏捷性研究却大多集中于两足或四足机器，遗留了两个未解问题：额外的腿能否使机器人更快、更具环境适应性，以及这种收益如何依赖于环境条件。作者提出了一个基于物理设计的控制框架，融合几何力学与统计力学，用以揭示随形态复杂度增加而涌现的控制器，并证明传统控制对称性会限制额外腿数带来的运动收益，而打破这些对称性会从根本上改变运动速度与腿数之间的标度关系。在平坦地形上，恰当地协调对侧与同侧的非对称性可使速度在所研究范围内随腿数近似线性增长，八足机器人的速度超过四足机器人的两倍，而对称控制器则表现出收益递减；最优非对称程度依赖于环境。该框架能够调控这些非对称性，使六足机器人在浅颗粒介质、茂密植被和风积阁楼隔热材料等复杂环境中仍能保持甚至超越其在平坦地形上的速度，而经仿真训练的强化学习策略和传统对称控制器在这些此前未被刻划的地形上性能显著退化。将这些物理原理与机器学习相结合，可实现陌生地形上的自适应步态选择；研究结果将肢体协调确定为形态复杂度转化为运动性能的关键决定因素，为机器人形态与控制的面向特定环境的协同设计建立了预测性基础。

---

## 661. Dual-Sim: Interlocked Physical-Generative World Simulator for Robotic Manipulation

**arXiv ID:** 2612.48815 | [PDF](https://arxiv.org/pdf/2612.48815v1)

**作者:** Chen Gao `[一作]` (National University of Singapore), Shuicheng Yan `[通讯]` (National University of Singapore)

**关键词:** `Robotics` `Generation` `Data Synthesis` `Robotic Intelligence` `Transformer` `Mixture of Experts` `Flow-based Model` `World Model` `Video` `Multimodality` `Sequential`

面向机器人操作的动作条件视频世界模型存在三个关键局限：在长时程生成过程中，生成的机器人运动会逐渐偏离给定动作；每种新的机器人本体都需要单独微调一个模型；以及策略训练与评估所需的本体感知状态信息缺失或不准确。为解决这些问题，作者提出了 Dual-Sim——一种将物理模拟器与生成式模拟器相互耦合的世界模拟器，兼具物理模拟器的运动学保真度与生成式模拟器的视觉真实感。该方法将世界预测建模为从仿真运动学到目标视频与本体感知状态的条件传输，并通过一个视频-状态混合专家（Mixture-of-Transformers）架构来学习：视频专家与状态专家沿共享的流交换特征，从而联合预测两种模态。作者进一步提出一种称为运动学播种（kinematic seeding）的机制，用仿真运动学的带噪反演替代标准的高斯流源，使生成组件用于细化机器人并补全场景，而非从零开始想象未来。作者报告称，Dual-Sim 在长时程动作跟随、零样本跨本体泛化以及本体感知状态准确性方面均优于现有方法，闭环实验也表明其可用于真实世界的策略评估与训练数据生成。

---

## 662. CoSplat: Complementary Surface Geometry Learning for Generalizable Surface Reconstruction

**arXiv ID:** 2612.48844 | [PDF](https://arxiv.org/pdf/2612.48844v1)

**作者:** Fance Wei `[一作]` (Northwestern Polytechnical University), Jiaqi Yang `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Optimization` `Computational Efficiency` `Gaussian Splatting` `Neural Radiance Field` `Image` `Point Cloud` `Mesh`

前馈式高斯泼溅方法能够从稀疏视角高效实现表面重建，但在渲染驱动的监督下，所预测基元的几何结构仍存在歧义，因为不同的基元配置可以产生相似的渲染结果，几何误差往往被外观参数的调整所补偿。为解决这一歧义问题，本文提出了CoSplat，一种前馈式2DGS框架，通过两种机制显式约束面元几何：一是几何校准的法向监督，直接正则化基元朝向，以缓解几何-外观补偿所导致的几何漂移；二是置信度引导的切平面深度传播，将可靠的局部朝向转化为与表面对齐的深度假设，并通过多视角几何证据加以验证，从而促进稀疏视角下全局一致的曲面重建。在DTU数据集上的实验表明，CoSplat在前馈式高斯方法中取得了最先进的表面重建精度，同时保持了高效的推理速度；在DTU、BlendedMVS和ETH3D上的零样本评估进一步证明了其强大的跨数据集泛化能力。

---

## 663. Cardinality-Preserving Continual Release of Private Synthetic Longitudinal Data

**arXiv ID:** 2612.48806 | [PDF](https://arxiv.org/pdf/2612.48806v1)

**作者:** Negar Babashah `[一作]` (Institute of Science and Technology Austria), Teresa Anna Steiner `[通讯]` (University of Southern Denmark)

**关键词:** `Data Structures and Algorithms` `Data Synthesis` `Safty and Privacy` `Tabular` `Time Series`

本研究关注持续发布差分隐私合成纵向数据的问题：在每个时间步，每个用户上报一个私有比特位，合成数据集需要在针对每个用户数据满足差分隐私的前提下不断更新，同时使目标统计量保持与原始数据相近。所关注的统计量是过去 k 个时间步内出现的每一种二元模式的频率，这与 Bun、Gaboardi、Neunhoeffer 和 Zhang（PODS 2024）先前工作中的设定一致。所提出的机制在三个方面改进了该先前工作：其一，它保持与原始数据集相同的人数规模，避免了合成数据集规模随 k 呈指数级膨胀；其二，当模式频率按数据集规模归一化时，它对同一类查询同时取得了更低的最坏情形渐近误差，并且对于长度不超过 k 的较短模式所对应的查询，其误差更低，从而避免了对 k 减去模式长度呈指数级的依赖；其三，它将结果从二元数据推广到类别型数据，误差仅随类别数量呈多对数增长，给出了此类持续发布问题的首个算法。在真实数据集上的实证评估印证了理论结果，表明该算法在多个维度上优于其他算法。

---

## 664. SLTC: A Provenance-Labelled Corpus of Sri Lankan Tamil and an Analysis of Variety Bias in Tamil Web Data

**arXiv ID:** 2612.48813 | [PDF](https://arxiv.org/pdf/2612.48813v1)

**作者:** Luxshan Thavarasa `[一作]`, Jubeerathan Thevakumar `[通讯]` (University of Moratuwa)

**关键词:** `Computation and Language` `Classification` `Data-Centric Learning` `Text` `Benchmark`

泰米尔语是斯里兰卡、新加坡和印度泰米尔纳杜邦的官方语言，但大多数泰米尔语语言资源都建立在印度文本之上，大型语料库对斯里兰卡泰米尔语和印度泰米尔语只赋予单一语言代码——作者将这种状况称为"印度泰米尔语默认化"（Indian-Tamil default）。为量化这一偏差，作者构建了SLTC语料库，这是一个带有来源标注的斯里兰卡泰米尔语语料库，包含2.959亿词，取自119个来源，涵盖地区性、社群性和侨民新闻媒体以及议会、官方、宗教和文化遗产文本，并记录了每份文档的来源。研究得出三个主要发现。第一，在三个广泛使用的多语种网络语料库（FineWeb2、HPLT v2、GlotCC）中，斯里兰卡和侨民网站贡献的泰米尔语词汇仅占9%–12%，这一比例大致与斯里兰卡在泰米尔语使用者中的占比相符，但这些语料库均未将此类文本标注为一个独立变体。第二，当重新实现基于4元语法参考语言模型的质量过滤方法时，其丢弃斯里兰卡新闻的比率是印度新闻的3.0–5.6倍，系统性地惩罚了该变体。第三，虽然斯里兰卡与印度泰米尔语新闻写作整体上差异不大，但在为共同指称事物命名（如"警察""医院"等词）方面以及在四类规范差异上——外来词拼写、词首元音、正式词汇和语法标记——差异近乎本质性；即便在遮蔽名称、机构以及这些高信号词之后，分类器仍能在未见过的来源上以0.97的宏平均F1值区分这两种变体，不过作者指出尚不能排除主题效应。作者发布了SLTC语料库，以及在其上训练的分词器、拼写检查器和词项补全器。

---

## 665. Descriptional Complexity Aspects of Computationally Complete Matrix Forbidding Grammars

**arXiv ID:** 2612.48904 | [PDF](https://arxiv.org/pdf/2612.48904v1)

**作者:** Henning Fernau `[一作]` (Universitat Trier), György Vaszil `[通讯]` (University of Debrecen)

**关键词:** `Formal Languages and Automata Theory`

本文介绍了矩阵禁止语法（matrix forbidding grammars），这是受控重写的一种新变体，其中使用上下文无关规则的矩阵，且每条上下文无关规则都关联一个上下文，该上下文不得作为当前句型的子串出现，规则方可应用。这一形式化方法受已有文献中半条件语法、广义禁止语法和广义禁止矩阵语法的启发并与之相关。作者研究了这种新语法类型的多种描述复杂度参数，包括禁止上下文的程度（长度）、非终结符的数量、条件规则的数量、包含条件规则的矩阵数量以及矩阵长度，旨在探索计算完备性下的帕累托前沿——即在所有参数之间 representing 最佳权衡的解集。

---

## 666. ECHO-TRUST: Cross-Fitted Intervention-Aware Evidence Routing for Robust Breast Ultrasound Recognition

**arXiv ID:** 2612.48923 | [PDF](https://arxiv.org/pdf/2612.48923v1)

**作者:** Junhao Shen `[一作]` (Wuhan University), Wenbo Fang `[通讯]` (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Representation Learning` `Data-Centric Learning` `Mixture of Experts` `Image` `Biomedical Data` `Ultrasound`

乳腺超声识别依赖于跨多个空间尺度的视觉线索，而这些线索在采集相关扰动下的可靠性各不相同；然而，仅用拼接特征训练的单一分类器无法兼顾粗尺度回声强度、细尺度纹理与方向性结构线索之间截然不同的敏感性。为解决这一问题，作者提出 Echo-Trust——一种多尺度概率混合方法，它为每个尺度专用专家估计两种互补的可靠性代价：条件预测误差，以及在配对图像干预下的期望概率漂移，二者均通过在训练队列上进行按源图像分组的交叉拟合生成。在推理阶段，无参考的可靠性回归器仅凭单次观测扫描及其专家输出即可估计这些代价，无需未受扰动的对应图像或扰动元数据，并由一种熵正则化的分配规则生成针对具体观测的混合权重。在来自 BreastMNIST（MedMNIST v2）的真实临床乳腺超声图像上进行评估（该数据集源自 BUSI 数据集中 600 名女性患者的 780 例临床扫描，采用官方划分及五类受控扰动族），Echo-Trust 在严格留出的类晕环样与复合扰动上取得 0.7974 的 AUC 和 0.1510 的布里尔分数，优于增强式联合特征分类器（AUC 0.7864，布里尔分数 0.1805）。然而，均匀多尺度融合取得了相当的 0.7977 AUC 和 0.1542 布里尔分数，且按源图像配对的自助法 95% 区间显示自适应融合与均匀融合之间布里尔分数差异为 [-0.0069, 0.0010]，表明在这种小样本情形下，自适应路由带来的增量收益并不具有统计显著性。作者据此认为，多尺度表征的多样性与数据增强才是稳健性提升的主要来源，而自适应路由组件的统计不确定性仍有待解决。

---

## 667. Information-based feature unlearning: A quantum-inspired perspective on trustworthy AI

**arXiv ID:** 2612.48861 | [PDF](https://arxiv.org/pdf/2612.48861v1)

**作者:** Maximilian R. Scharf `[一作]` (Tensor AI Solutions GmbH), Timo Felser `[通讯]` (Tensor AI Solutions GmbH)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Safty and Privacy` `Tabular` `Finance Related`

本文聚焦于对可信人工智能系统的需求——此类系统除了追求准确性之外，还应提供透明度、偏见控制以及关于所学决策机制的可审计证据。作者引入张量网络（TNs）作为一种基于信息的可解释人工智能方法，其优势在于能够从模型内部直接获取特征相关性与所学相关性，从而对传统的事后解释方法形成补充。在先前将张量网络应用于特征分析、模型降阶和鲁棒性研究的基础上，作者构建了一个用于特征遗忘与移除的框架，并在信用评分应用中加以演示——该应用是《欧盟人工智能法案》下的一个典型高风险用例——作者借此考察能否在训练完成的模型中识别出与敏感属性及其代理变量相关的信息，并在保留任务相关预测信息的同时对其进行选择性抑制。作者将可解释性定位为一种主动控制所学信息、并为公平性评估、人类监督和模型治理生成技术证据的机制，而不仅仅是一种回溯性的事后辩护。

---

## 668. City-Mesh3R-v2: Efficient and High-Quality City-Scale 3D Mesh Reconstruction

**arXiv ID:** 2612.48892 | [PDF](https://arxiv.org/pdf/2612.48892v1)

**作者:** Sourav Ghosh `[一作]` (TCS Research), Sanjana Sinha `[通讯]` (TCS Research)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Computational Efficiency` `Generation` `Gaussian Splatting` `Image` `Mesh` `Benchmark`

基于多视角RGB图像的城市尺度三维网格重建仍然是一项挑战，其难点在于仅凭二维图像线索恢复精细城市表面时面临的尺度与几何复杂性。现有的可扩展方法通常依赖分层式流程，即将场景划分、对各分区分别进行高斯或网格重建，再合并为全局几何，但此类方法往往产生不规则的网格表面和结构畸变，限制了其在下游仿真中的适用性。针对这些局限，本文提出一种三阶段混合网格优化策略，在保留精细城市细节的同时协同提升收敛性、几何保真度与表面规则性，并辅以细节感知的表面正则化损失，以抑制噪声和几何畸变等局部网格伪影。此外，通过边界感知的分区优化稳定网格细化过程，进一步增强了可扩展性。在大规模城市重建基准上的实验表明，与当前最先进的城市尺度重建方法相比，该方法取得了更高的几何精度和更优的网格质量。冻结边界支撑带使网格细化速度相比此前的City-Mesh3R版本最高提升3倍，且完整流程在从稀疏SFM重建网格表面的各类评估方法中实现了最低的平均端到端运行时间。

---

## 669. AI Agents Replacing Human Players: Application in Game Balancing

**arXiv ID:** 2612.48927 | [PDF](https://arxiv.org/pdf/2612.48927v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Agentic AI` `Reinforcement Learning`

使用人类玩家测试游戏难度耗时漫长，且每次改动后都必须重复进行，因此本研究探讨了在游戏平衡性调整中，能否由智能体代替人类玩家。作者构建了一个小型智能体，可通过简单的适配器接口游玩任意游戏，并将其应用于两款机制迥异的游戏——一款战斗冒险游戏和一款交易游戏，评估了随机配置、手工编写配置以及经交叉熵方法在数千局模拟对战中训练得到的配置。冒险游戏在原始版本下每局均告获胜，即便是随机配置也是如此；而交易游戏在其随机事件开启的情况下从未被通关，不过训练所得智能体的最终金币中位数约为手工编写规则智能体的十倍。难度估计结果高度依赖智能体配置：当对手强度提升至1.5倍时，一种配置能赢下92.5%的对局，另一种则一局未胜。作者据此认为，只要同时报告多种智能体配置，此类智能体可作为平衡性测试的一种有用的初步筛选手段，但并不能取代人类玩家测试。

---

## 670. Bounding Observation Reuse in Feedback-Free Air-to-Ground Cooperative Perception

**arXiv ID:** 2612.48843 | [PDF](https://arxiv.org/pdf/2612.48843v1)

**作者:** Yangxiao Zhu `[一作]` (Jimei University), Jiajing Lan `[通讯]` (Jimei University)

**关键词:** `Networking and Internet Architecture` `Object Detection` `Autonomous Driving` `Computational Efficiency` `Optimization` `Point Cloud`

本文研究了无人机重复检测被地面车辆遮挡的汽车这一问题，由于缺乏反馈，无人机无法获知哪些检测结果真正送达了车辆并通过了融合。作者提出了一种调度器，当无人机跳过后续上报时，该调度器限制每个未确认检测可抵消的观测权重上限，剩余权重则消耗跨帧共享的预算；在两次机会下的一对一匹配条件下，优先消耗最早到期的配额可得到固定传输历史下精确的最坏情况净遗漏代价。在2,474对V2U4Real验证数据和5,808对OPV2V-Air数据上，使用三个冻结的激光雷达检测器和一个公共接收端的实验表明，在原始格式下，相对于发送每一条合格上报，该调度器分别将应用层尝试传输的字节数减少了38.47%和32.42%，而在及时送达条件下，平均鸟瞰图平均精度（IoU阈值0.50）分别下降了1.68和0.19个百分点。此外，在固定预算预留的情况下，历史复用可使节省率额外增加13.87和11.39个百分点。

---

## 671. Learning with empirical measures: practical transformers with universality guarantees

**arXiv ID:** 2612.49054 | [PDF](https://arxiv.org/pdf/2612.49054v1)

**作者:** Maria-Luiza Vladarean `[一作]` (Technical University of Munich), Suvrit Sra `[通讯]` (Technical University of Munich)

**关键词:** `Machine Learning` `Computational Efficiency` `Representation Learning` `Optimization` `Transformer`

本文提出了分位数变换器（Quantile Transformer），一种基于Transformer的架构，专用于基于经验测度的学习，它缓解了现有Transformer层在该任务上的计算负担——这些层或需要所有粒子间的全对全交互，或依赖代价高昂的最优传输子过程。对于实直线上的测度，每个经验测度被编码为源自次序统计量的有限维词元，并针对紧类上的连续映射建立了通用逼近性保证。通过有限多个一维投影处理椭球形分布的紧类，上述构造与通用性结果被进一步推广到高维欧氏空间上的测度。初步的合成实验从学习性能和计算效率两方面验证了该方法的有效性。

---

## 672. Learning What to Keep: Online Semantic Retention for Long-Horizon LLM Contexts

**arXiv ID:** 2612.48925 | [PDF](https://arxiv.org/pdf/2612.48925v1)

**作者:** William Watson `[一作]` (Carnegie Mellon University), Nicole Cho `[通讯]`

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

长时程大语言模型智能体面临一个根本性挑战：它们不断累积交互历史，但可用的上下文窗口有限，迫使它们必须在尚不清楚未来任务需要何种信息之前就决定保留哪些内容。作者将这一问题形式化为有界在线语义保留（bounded online semantic retention），即在固定预算 B 下，每条到达的记忆要么被拒绝，要么通过淘汰一条已有条目而被接纳。他们提出了 SAVOR（面向在线保留的 Slate 感知价值评估），该策略对所有 B+1 个候选移除项进行联合打分，并在每条对话轨迹结束后利用一步后见（one-step hindsight）来判断剩余记忆还能支撑多少未来任务，从而在保持推理因果性的同时生成成对监督信号。在 LoCoMo、PersonaMem-v2 和 PerLTQA 三个基准上，作者发现没有任何单一固定启发式规则能在所有设定下都可靠奏效，最优启发式随数据流而变化。SAVOR 在这三个基准的测试轨迹上分别弥合了随机策略与最优策略之间差距的 37.8%、39.3% 和 59.4%，比最优固定启发式高出 19.3、1.6 和 23.2 个百分点，比最优的 Gemini 评分器高出 14.1、2.9 和 79.6 个百分点。该系统能够根据情境自适应地调整行为——当多数到达项为噪声时进行把关，而当几乎每条记忆都构成证据时进行策展——同时在 CPU 上以每次决策 8–12 毫秒的速度运行。

---

## 673. Can the Confidence of a Small Model Be Trusted? Comparing Confidence Estimators for Closed-Book QA

**arXiv ID:** 2612.48809 | [PDF](https://arxiv.org/pdf/2612.48809v1)

**作者:** Robert Williams `[一作]` `[通讯]` (University of Texas at Austin), Robert Williams (University of Texas at Austin)

**关键词:** `Computation and Language` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

部署在笔记本电脑和智能手机上的小型开放语言模型通常缺乏更大的模型或搜索引擎来验证其答案，这就引出了一个问题：小型模型所报告的置信度或由其推导出的置信度，是否足以区分正确的闭卷答案与错误答案。本研究在952道留出的TriviaQA问题上本地运行三种规模的Qwen3.5（2B、4B、9B），将口头化置信度与两种基于词元概率的分数以及十次采样的答案一致性（采用精确字符串匹配、整词包含匹配和自然语言推理（NLI）匹配进行评估）进行对比，并使用了普拉特缩放（Platt scaling）、等渗回归（isotonic regression）和逻辑回归组合器进行重校准。结果表明，口头化置信度几乎不具信息量，模型几乎在每个问题上都回答"95"或"100"，其期望校准误差（ECE）为0.37–0.68，AUROC仅为0.59–0.67；重校准在很大程度上修正了口头化置信度的校准误差，但并未提升其排序能力。相比之下，序列概率和采样一致性在所有模型规模下校准效果都好得多，ECE约为0.04–0.10，AUROC约为0.82–0.89；仅接受置信度最高的一半答案，可使4B模型的准确率从46.7%提升至76.7%–77.9%，9B模型从60.3%提升至86.8%–91.2%（具体取决于所用分数）。基于NLI的匹配修复了精确匹配在表面形式上的失效问题，但其表现并未显著优于无需额外模型的整词包含匹配；普拉特缩放反而降低了本已校准良好的采样一致性分数，而等渗回归对其大致保持中性。采用整词包含匹配的采样一致性在每个模型规模下都产生了最低的原始ECE，且不增加任何额外计算开销，因此被推荐作为小型闭卷问答模型的默认置信度估计方法。

---

## 674. StreamSearch:What to Search and When to Answer in Streaming Video

**arXiv ID:** 2612.49018 | [PDF](https://arxiv.org/pdf/2612.49018v1)

**作者:** Fang Liu `[一作]` (City University of Hong Kong), Rynson Lau `[通讯]` (City University of Hong Kong (Dongguan))

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Data-Centric Learning` `Agentic AI` `Prompt Engineering` `Vision Language Model` `Video` `Audio` `Multimodality` `Benchmark`

本文关注在实时视听流中回答关于实体的开放式问题这一挑战：相关的视觉或语音线索可能出现在过去的历史中、出现在查询时刻，或仅出现在未来帧中，这要求助手同时决定检索什么以及何时作答。现有的流式系统与基准假设答案包含在视频之内，而视频检索基准则在完整视频上离线运行、没有在线时序约束。为填补这一空白，作者提出了 StreamSearch——一个涵盖 495 段视频、821 个开放式问题的基准，划分为回溯（Backward）、即时（Instant）与未来（Future）三种情形，通过四阶段的问答生成与工具回放验证流程构建，并在严格的响应时间窗口下于因果式流检查与网络搜索环境中进行评估。在 21 次直接作答与零样本智能体式运行中对 12 个通用及流式专用多模态大模型进行评估后，结果显示：在九组配对比较中，启用工具及其使用说明平均可带来 15.56 的总体分提升，但最强系统也仅达到 60.63 分（满分 100），暴露出工具增强提示下不同模型家族收益不均衡，以及在线响应时机与有据可依的多步检索之间持续存在的脱节问题。代码与数据将公开发布。

---

## 675. Context-Freeness of Lambek Grammars with Finite Atomic Assumptions

**arXiv ID:** 2612.48941 | [PDF](https://arxiv.org/pdf/2612.48941v1)

**作者:** Zhe Lin `[一作]` (Xiamen University), Yiheng Wang `[通讯]` (Sun Yat-sen University)

**关键词:** `Logic in Computer Science`

本文研究了有限条原子假设是否保持兰贝克文法的上下文无关性这一问题，并对 Buszkowski 所提出的问题给出了肯定回答。研究结果同时涵盖了递归假设以及带括号的演算两种情形。其关键机制在于为每个无割推导指派一个弦图，其中前件片段两端点之间的距离界定了该片段的插值项的大小。这一界给出了一个二元归约引理，并可有效地翻译为上下文无关文法。此外，本文还证明了无论假设是作为输入的一部分还是预先固定，两种演算中的可推导性都是 NP 完全的。

---

## 676. Testing and Estimating the Maximum Influence of Boolean Functions

**arXiv ID:** 2612.48966 | [PDF](https://arxiv.org/pdf/2612.48966v1)

**作者:** Yiqiao Bao `[一作]` (University of Pennsylvania), Sampath Kannan `[通讯]` (University of Pennsylvania)

**关键词:** `Data Structures and Algorithms`

本文研究判定布尔函数中某个变量的最大影响是否较大的问题。作者证明，对于每个不超过 $O(n/\log n)$ 的 $k$，即使允许自适应算法，区分"存在某个变量的影响至少为 $1-1/k$"的函数与"每个变量的影响至多为 $1/k$"的函数也需要 $\Omega(n/k)$ 次查询，且 $k$ 的取值范围在常数因子意义下是最优的。文中还给出了一个相匹配的测试算法：对每个阈值 $\eta$，该算法能以 $O(n/(k\eta))$ 次查询区分 $\operatorname{MaxInf}(f)\ge \eta$ 与 $\operatorname{MaxInf}(f)\le \eta/k$ 两种情形，从而表明当 $\eta<1$ 为常数时，该下界在常数因子意义下是紧的。此外，对于总影响至多为 $s$ 的布尔函数，作者给出了一个多项式查询算法，能以加性误差 $\delta$ 估计最大影响，查询复杂度为 $\operatorname{poly}(s,1/\delta)$。下界的证明依赖一种新颖的惰性采样构造，其转录（transcript）生成过程与隐藏的高影响坐标无关；而针对低总影响的估计算法则利用了 De、Mossel 与 Neeman 提出的坐标查询（coordinate-oracle）框架，从低次结构中恢复出高影响的坐标。

---

## 677. In-Place Updating of Neural Network Weights in NOR Flash Memory Without Erase Operations

**arXiv ID:** 2612.48998 | [PDF](https://arxiv.org/pdf/2612.48998v1)

**作者:** S. M. Mahbub Uddin Ahmed `[一作]` `[通讯]` (Independent Researcher), S. M. Mahbub Uddin Ahmed (Independent Researcher)

**关键词:** `Machine Learning` `Classification` `Computational Efficiency` `Image`

部署在微控制器上的神经网络通常需要周期性重训练以维持精度，但 NOR 闪存存在一个根本性限制：编程操作只能将位清零，而置位则必须擦除整个 4 KB 的块，这意味着安装重训练后的网络通常要擦除旧版本几乎全部的块。为解决这一问题，作者提出了 InPlace 训练方法：由服务器精确跟踪设备上存储的字节，并约束训练过程，使权重更新仅限于通过清零位所能达到的取值，且每次更新中变化的权重不超过 10%；同时重训练一小部分辅助参数并将其写入闪存的空白区域。在仿真评估中，针对参数量从 22,848 到 277,920 不等的网络，所有方法均使用对早期数据的回放，结果显示没有任何权重块需要擦除，尽管辅助参数仍需在单独区域偶尔擦除。在最大的网络上，17 次连续更新中最后 5 次的平均精度与无约束全量更新相比仅相差 -0.07 个百分点（95% 置信区间为 -0.21 至 +0.06），而在较小的网络上 InPlace 的精度低 0.8 至 1.1 个百分点。另一种将自由训练得到的更新值舍入到可达取值并重训练辅助参数的替代方案，在迄今所见的所有数据上与 InPlace 的差异不超过 0.5 个百分点，但当所有权重都可能变化时，其下载量大 9% 至 49%。在一块 ESP32 微控制器上，安装程序成功从 889 次不完整写入、244 次不完整擦除以及反复断电中恢复，未产生错误模型；在 24 次更新中的每一次之后，都从更新后的闪存执行了一个含 52,608 个权重的数字识别网络，全部 2,880 次预测结果均与服务器一致，权重解码使推理时间增加 7%。然而，若不回放早期数据，在 50 次连续更新中 InPlace 的精度会落后于全量更新，这表明回放机制对于维持长期性能至关重要。

---

## 678. ProtoGuard: Safe and Token-Efficient LLM Agent Interaction Through Formal Protocols

**arXiv ID:** 2612.48936 | [PDF](https://arxiv.org/pdf/2612.48936v1)

**作者:** Tzu-Chun Chen `[一作]` (Microsoft Frontier Co.), Nobuko Yoshida `[通讯]` (University of Oxford)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

通过工作流图进行协调的大语言模型（LLM）智能体团队仍然存在交互安全性失效问题，例如死锁、决策无法传播以及过早行动，因为仅靠结构性和类型层面的检查无法防止运行时偏差。ProtoGuard 通过将多智能体交互规约为以多方会话类型（MPST）为基础的形式化协议来解决这一问题，该类型体系为通信安全性和进程推进性提供了严格保证。该框架利用 LLM 起草全局协议，对其进行形式有效性检查与精化，并由此推导出面向各角色的契约，通过智能体提示、确定性监控、交付前门控以及协议感知调度来约束执行过程，从而在构造层面保留已验证协议的保证，同时不限制智能体针对具体任务的决策。在多种多智能体基准测试和多种 LLM 上的评估表明，受协议约束的执行将宏平均目标完成率从仅使用技能基线（仅有角色特定指令、无协议支持）下的 4.1% 提升至完整配置下的 98.9%，消除了已交付协议中的违规现象，将平均执行时间从 249.6 秒降至 47.6 秒，并使每次试验的运行时 token 成本降低 91.5%，而三种外部工作流基线的目标完成率最高仅为 22.6%。这些结果表明，经过形式化验证的交互协议可以作为随机性 LLM 智能体的一种原则性执行层，从而提升协调的正确性、安全性与效率。

---

## 679. Asking or Confirming? How People and Simulated Users Answer AI Agents' Clarifying Questions

**arXiv ID:** 2612.49042 | [PDF](https://arxiv.org/pdf/2612.49042v1)

**作者:** Zihan Chen `[一作]`, Lei Nico Zheng `[通讯]`

**关键词:** `Computation and Language` `AI Code Assistant` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text`

基于大语言模型的AI智能体在遇到用户请求描述不清时，常通过自行生成的多选菜单来寻求澄清，并往往将某个偏好选项列为首位、甚至标注为"推荐"，这引发了一个疑问：此类智能体究竟是在真正提问，还是仅仅在寻求确认。为考察这一问题，作者分析了两个公开日志（SWE-chat 和 Agent Arena）中向3000多人提出的21,289个此类澄清性问题，并额外将这些问题的样本呈现给基于大语言模型的用户模拟器。在与编程智能体协作的开发者中，59%接受智能体的首个选项，31%给出替代答案，10%让问题悬而未决；对于普通用户，相应比例分别为33%、46%和21%。人们经常完全脱离菜单，自行输入答案或不予回答，在抽样问题中开发者有17%如此行事，普通用户为34%；而三个扮演模拟用户的Claude模型即便被明确告知人类这样做的频率，脱离菜单的比例也不超过4%，这解释了模拟器中首选项选择比例偏高的主要来源；一旦留在菜单上，Claude Opus 5.6选择首个选项的比例与人类大致相同，这表明模拟用户表面上的"助手偏顺从"主要是从不离场的产物，而非真正的附和倾向。当被要求预测概率而非给出固定答案时，Opus对人类会选哪个选项的预测优于固定答案率，且这些预测概率可对智能体的打断行为按引发不同答案的可能性进行排序，跳过排名最低的四分之一仍能保留91%的开发者分歧答案和85%的普通用户分歧答案。作者还发现，当智能体一次性提出多个问题时，人们在所有问题上的离场或留场行为趋于一致，这意味着用户模拟器应先将同时提出的所有问题作为一个整体决定是否留在菜单上，然后再选择选项；作者建议，使用模拟用户的评测应报告两个不依赖模型的基线：首选项规则和固定答案率。

---

## 680. Cross-Layer Cooperative Intelligence in Assistive and Rehabilitative Robots- A Futuristic Perspective

**arXiv ID:** 2612.49009 | [PDF](https://arxiv.org/pdf/2612.49009v1)

**作者:** Sheikh Waqas Akhtar `[一作]` `[通讯]` (Université Paris-Est Créteil), Sheikh Waqas Akhtar (Université Paris-Est Créteil)

**关键词:** `Robotics` `Robotic Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Review/Survey Paper`

辅助与康复机器人正从执行预编程动作转变为与人类共享物理空间、负载和决策权的协作伙伴，然而现有系统架构仍然碎片化，感知、规划、控制、安全与学习等模块大多彼此孤立运行。本文认为，这种割裂状态是实现安全、自适应且可信赖的人机协作的根本障碍，并提出跨层协作智能（Cross-Layer Cooperative Intelligence, CLCI）——一种以知识为中心的架构，其中异构知识在控制层级间持续流动，将关于人类意图与任务语义的高层推理同协作规划、物理驱动及反馈联系起来。该框架识别出十一项协作能力、六类知识，以及涵盖获取、表示、融合、推理、验证、更新与共享的知识生命周期，并提出一种三状态数学表述，由物理状态、知识状态与协作状态共同决定控制动作。本文进一步探讨了康复自主性连续谱、伦理与监管要求，以及持续适应型机器人系统长期部署的考量因素，最后勾勒出一份为期十年的研究路线图与重大挑战，将跨层知识流动定位为下一代辅助与康复机器人的基本设计原则。

---

## 681. Doubt Where Doubt Is Due: Metacognitive AI and the Use of Peer Information in Collective Decisions

**arXiv ID:** 2612.49032 | [PDF](https://arxiv.org/pdf/2612.49032v1)

**作者:** Xiang Cheng `[一作]` (University of Maryland), Siva Viswanathan `[通讯]` (University of Maryland)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Large Language Model` `Text`

组织常常依赖集体决策，然而由于成员的实际情况与其对自身答案的信心之间存在错位，群体往往无法充分利用成员的知识。尽管已有研究表明AI推荐可以改善集体决策，但对于成员并不想要推荐、或AI无法提供可靠推荐的情形，人们了解得还很少。本文提出并研究了一种"元认知AI"，它在不提供推荐的情况下对成员的推理提出质疑。在一项预注册实验中，参与者完成一项具有已知正确答案的判断任务，被随机分配为与元认知AI对话或回答一组固定的模板化问题，随后在提交最终答案前审阅两位同伴的答案。结果显示，元认知AI能有效校准怀疑：与模板化问题相比，它降低了初始答案错误者的信心，而对初始答案正确者则不产生此类影响。此外，初始答案错误但与AI互动的参与者在评估同伴答案和识别错误理由方面变得更为出色——当一位同伴正确而另一位不正确时，这些参与者认为错误同伴的理由说服力更低，并更倾向于采纳正确同伴的答案。当同伴信号不太强烈时，该AI提升了最终决策的准确性。作者建议，组织可在集体决策流程中嵌入元认知AI，以帮助成员更好地利用彼此的知识。

---

## 682. LOOM: A General-Purpose Data System Design for Pushing Verifiable Environments to the Capability Frontier

**arXiv ID:** 2612.48987 | [PDF](https://arxiv.org/pdf/2612.48987v1)

**作者:** Weijun Zeng `[一作]` (NewMoon AI), Jiani Li `[通讯]` (NewMoon AI)

**关键词:** `Software Engineering` `Data Synthesis` `Data-Centric Learning` `AI Code Assistant` `Benchmark` `Large Language Model` `Agentic AI` `Text`

智能体日益承担起贯穿模型开发全流程的端到端工程任务，但现有可验证数据流水线将环境、任务生成器与评分器耦合于单一能力或基准之上，限制了复用性，且仅挖掘历史记录会缩窄从真实环境中可派生的任务范围。为解决这一问题，作者提出了 LOOM——一个面向可验证任务的通用数据系统，它将执行环境、合成步骤与任务定义解耦，使智能体能够大规模地构建环境、生成任务并进行验证。其环境流水线可将每个 GitHub 仓库转换为能够还原多个版本修订的 Super Docker 镜像，且一经离线验证，单个镜像即可支撑众多任务；所有任务类型共享同一套合成与验证流程，智能体将目标能力编码为版本化的评估适配器，其中规定了交付物、验证条件与质量要求，因此新增一项能力只需新增一个适配器。作者面向仓库级软件工程实例化了 LOOM，配备十个适配器，涵盖缺陷修复、功能开发、代码重构、依赖迁移与测试工程。在 1,000 个配对仓库上，与仅含最新提交的镜像相比，Super Docker 将 24 个月的连续离线构建覆盖率从 32.0% 提升至 82.1%。该系统从 358 个仓库中交付了 1,284 个可验证任务，覆盖九种编程语言，按 DeepSeek V4.1 Flash 的 API 成本估算，每个仓库配方约 0.067 美元，每个任务约 1.51 美元（含求解器试验时为 1.57 美元）；作者还设计了 LoomBench，这是一个多语言基准，在全部十项能力上均保留了独立的仓库族作为测试集。

---

## 683. Reflected Entropy and the Holant Dichotomy

**arXiv ID:** 2612.48959 | [PDF](https://arxiv.org/pdf/2612.48959v1)

**作者:** Chenghua Liu `[一作]` `[通讯]` (Institute of Software, Chinese Academy of Sciences), Chenghua Liu (Institute of Software, Chinese Academy of Sciences)

**关键词:** `Computational Complexity` `Optimization` `Computational Efficiency` `Physics Related`

本工作通过一个关于二分态 ρ（局域维数为 d）各元素的多项式方程 p_d(ρ) = 0 来刻画反射熵与互信息相等的条件，其中该多项式是齐次的，且在各类态上取非负值。该多项式的构造方式是将精确量子恢复的一个条件转化为某个张量缩并矩阵的秩界。同一多项式还给出了有限域上一般复 Holant 问题的一个二分法则：给定定义域大小为 d 的复张量族 F，若 p_d 在由 F 上的网络表示的每一个具有四个开放指标的张量 T 上都取零值，则 F 上所有闭网络均可在多项式时间内精确缩并；反之，若对某个这样的 T 有 p_d(T) ≠ 0，则缩并问题是 #P-难的，即使输入仅由两个指定如何连接 T 的副本的置换构成也是如此。多项式 p_d(T) 本身即是 T 的 q 个副本上此类缩并的整数线性组合，其中 q 仅依赖于 d。

---

## 684. SNLIR: Can Repair Dependencies Guide Schedule Search in LLM-Assisted GPU Programming?

**arXiv ID:** 2612.48983 | [PDF](https://arxiv.org/pdf/2612.48983v1)

**作者:** Hailong Jiang `[一作]` (Youngstown State University), Siddharth Swain `[通讯]` (I Machines, Inc.)

**关键词:** `Programming Languages` `Optimization` `AI Code Assistant` `Computational Efficiency` `Graph Neural Network` `Large Language Model` `Text` `Graph`

本文研究了追踪哪些GPU内核因调度变更而失效的依赖信息，是否也能在LLM辅助的GPU编程中引导对更优调度的搜索。作者提出了SNLIR，一种结构化的自然语言中间表示，它将试验性分配与持久性承诺区分开来，并配有插件，可根据证据重新开启选择，并将变更传播至其使用者。在受控修复实验中，改变32个模块中的两个即可节省93%的源代码生成量；但在一个图注意力任务上，经过十轮提议后，SNLIR比使用相同插件的源代码生成器落后4.03个百分点，作者将这一差距分解为：2.49个百分点归因于所访问的调度，1.54个百分点归因于在这些调度中的选择。在针对896个GPU调度的41,088次定向修订中，受影响集合在正在编辑的字段之外几乎没有提供额外的预测能力；尽管一个按单位修订工作量的期望改进进行排序的控制器，从全部64个起点中达到了实测最佳的渲染调度，但一个置换后的依赖图取得了相同结果，这表明依赖结构并非该任务的决定性因素。然而在图注意力任务上，无约束的期望改进将50组配对起点的平均差距从6.28%降至3.78%。这些结果共同表明，修复程序所需的依赖关系与引导GPU评估预算分配所需的证据是两回事。

---

## 685. Sublinear Regret for Online Distributionally Robust Average-Reward MDPs

**arXiv ID:** 2612.48973 | [PDF](https://arxiv.org/pdf/2612.48973v1)

**作者:** Brenden Latham `[一作]` (University of Iowa), Mehrdad Moharrami `[通讯]` (University of Iowa)

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning` `Tabular`

本文研究了有限表格型马尔可夫决策过程（MDP）中在无限时域平均奖励准则下的在线分布鲁棒强化学习问题，弥补了鲁棒平均奖励设定下在线遗憾保证相对于折扣目标及生成模型场景而言的空白。作者提出了一种基于分段（episode）乐观主义的在线算法，针对具有给定散度半径的状态-动作矩形Kullback-Leibler（KL）模糊集，应对了从单一持续轨迹中估计未知转移模型时控制最坏情形规划误差的难题。在一个定量的支撑条件下——即要求每个名义转移概率的平方至少为KL半径的八倍——作者对该误差给出了界，并证明鲁棒Bellman算子是一个一步张成范数（span seminorm）压缩，从而在假设每个乐观规划问题被精确求解的前提下，使算法所取得的期望鲁棒策略遗憾随时间呈次线性增长。分析还进一步表明，当最小名义转移概率趋于零时，KL鲁棒延续值不存在一致利普希茨界，这解释了为何需要该定量支撑条件。最后，在已知转移支撑并满足一致的策略层面Doeblin条件的情况下，作者将分析推广到了不具有完全支撑的模型。

---

## 686. How Robust are Diffusion Classifiers to Data Poisoning Attacks?

**arXiv ID:** 2612.48958 | [PDF](https://arxiv.org/pdf/2612.48958v1)

**作者:** Mohammad Hosseinpour `[一作]` (Bilkent University), Mohammad Mahmoody `[通讯]` (Bilkent University)

**关键词:** `Machine Learning` `Classification` `Adversarial Attack` `Safty and Privacy` `Data-Centric Learning` `Convolutional Neural Network` `Diffusion model` `Image`

本文对扩散分类器（DCs）在训练时数据投毒攻击下的鲁棒性进行了系统研究，此前该问题尚未在特定情形之外被探讨过。作者以精度匹配的ResNet作为基线，评估了DCs抵御定向干净标签攻击、后门攻击和无差别投毒攻击的表现。研究发现，对于从干净检查点微调得到的DCs，定向干净标签攻击和后门攻击的成功率明显更低，无差别投毒在白盒和黑盒（由ResNet迁移至DC）两种设置下效果也较差；然而，DCs对随机标签翻转并未表现出同等的抵抗力，因为该情形下的损坏标签无法通过去噪过程消除。为解释DCs为何更为鲁棒，作者表明，与ResNet相比，投毒给DCs决策间隔带来的偏移要小得多，尽管DCs在干净数据上的间隔并不更宽，并且他们提供了证据说明这种更小的间隔偏移无法完全用随机梯度混淆来解释。受这些发现启发，作者提出了DiffPoison——一种专门针对DCs基于重建的决策机制设计的定向干净标签攻击，它能在不同噪声水平的多个U-Net层上实现表征碰撞。实验表明，在CIFAR-10上使用2%的投毒训练数据、ℓ∞扰动预算为16/255时，DiffPoison能够翻转50个目标中的28个，而已有的定向干净标签攻击最多只能成功翻转50个中的7个；在CIFAR-100上采用相同的ℓ∞预算时，DiffPoison翻转了50个中的28个，而其他攻击最多为50个中的20个。

---

## 687. Weighted Multi-Robot Patrolling: Constant-Factor Approximations on Trees

**arXiv ID:** 2612.48944 | [PDF](https://arxiv.org/pdf/2612.48944v1)

**作者:** Soroush Sahraei `[一作]` (National Taiwan University), Hao-Tsung Yang `[通讯]` (National Central University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Robotic Intelligence` `Graph`

本文研究加权最小-最大延迟的多机器人巡逻问题：n 个站点各带一个正权重，k 个机器人需在无限时域上沿轨迹运动，以最小化所有站点上的最大加权延迟。对于树度量，作者给出了一个多项式时间的 (2k²+5k+1) 近似算法；并且对每个 ε ∈ (0,1]，给出了一个近似比为 (28k−12+ε) 的算法，其运行时间关于输入长度和 1/ε 是多项式的。据作者所述，这些是首批针对加权树实例的近似算法，其近似比仅依赖于 k 而与长宽比 ρ = w_max/w_min 无关。与 Chen、Hung 和 Klasing（AAIM 2024）给出的 O(k(1+log ρ)) 保证相比，第二个界消除了对 ρ 的依赖，同时保持了对 k 的线性依赖，因此对于任意固定的机器人数量，两个界在树上都能给出常数因子近似。在困难性方面，作者证明了对任意固定的 k ≥ 1，树上的加权巡逻问题是强 NP 困难的，即使所有权重和边长都被多项式界限时亦然。对于路径这一特殊情形，他们针对固定的 k 和 ε ∈ (0,1] 得到了 (4+ε) 近似，其运行时间关于站点数、长宽比、1/ε 以及输入位长是多项式的，改进了 WAFR 2021 中针对加权一维实例所报告的 12 近似比。

---

## 688. Recalibrated Routing for LLM Judges: Optimizing Classification Metrics On A Budget

**arXiv ID:** 2612.49041 | [PDF](https://arxiv.org/pdf/2612.49041v1)

**作者:** Viet Vu `[一作]` (Stanford University), Sui Huang `[通讯]` (Databricks)

**关键词:** `Artificial Intelligence` `Classification` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

LLM-as-a-judge（以大模型作为评审）系统中的路由机制能够以具有成本效益的方式整合具有不同比较优势的模型，而在实践中，此类路由器通常采用精确率、召回率和 F1 分数等可解释的分类指标进行评估。然而，现有的路由方法通常基于平均代理质量来优化目标函数，这与上述部署层面的分类指标未必一致。为弥补这一差距，作者提出了 ReCal-Route——一个预算感知的框架，可直接优化用户指定的分类指标。该方法利用准线性表示将路由问题建模为带干扰参数的混合整数线性规划，并引入了调用后重校准步骤，利用已返回的预测结果在不增加额外模型调用的情况下进一步改进决策。作者推导了以概率估计误差和阈值估计误差表示的理论遗憾界。在应用于某科技公司的真实安全违规检测任务时，ReCal-Route 在 F1 分数上优于对比方法。

---

## 689. Pretraining and Fine-Tuning Behaviour Language Models for Goal-Conditioned Control

**arXiv ID:** 2612.48956 | [PDF](https://arxiv.org/pdf/2612.48956v1)

**作者:** Piotr Bednarski `[一作]` (Jagiellonian University), Przemek Witaszczyk `[通讯]` (Jagiellonian University)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Representation Learning` `Robotic Intelligence` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Prompt Engineering` `Text` `Sequential`

本文研究了大语言模型的标准训练流程——先进行下一词元预训练、再进行强化学习——能否应用于智能体的行为数据，并由此得到一个具备目标条件控制能力的模型。作者构建了一个合成的"合成世界"（crafting world），其中每一步移动和操作都由单个词元表示，从而实现精确的回合回放与验证；他们在由规划器生成的两百万个目标条件回合上，从零开始预训练了一个2.9亿参数的解码器，训练过程中不使用探索、奖励或环境观测。当向预训练模型提示一组目标列表时，该模型在单次尝试中即可完成19.5%的留出任务（每个任务约含十七个目标和两千个词元）且不违反规则，在64次尝试内成功率升至99%；值得注意的是，智能体的位置从未作为输入提供，却可以从模型内部激活值中被线性解码出来。使用群体相对策略优化（GRPO）并以世界的回放检查器作为奖励信号进行微调，可将单次尝试成功率提升至50%（三次预训练运行的结果为41%–53%），不过其中约一半的提升也可以通过在完整回合上继续预训练来实现。在跨五个独立生成世界的更大目标集合上，微调平均将成功率提高8.9个百分点，其作用主要在于提高单次尝试的可靠性，且未观察到对奖励具体形式的可测量依赖；而对模型自身成功轨迹的模仿仅带来小得多的提升。包含训练中被保留的目标对的任务，其解决率低40%–45%，且这一泛化缺口在微调后依然存在，表明该方法存在边界条件。总体而言，结果表明语言模型的训练流程可以迁移到已知确定性环境中智能体的开环控制。

---

## 690. Information Freshness With Energy Harvesting and Rateless Coding

**arXiv ID:** 2612.49052 | [PDF](https://arxiv.org/pdf/2612.49052v1)

**作者:** Subhankar Banerjee `[一作]` (University of Maryland), Sennur Ulukus `[通讯]` (University of Maryland)

**关键词:** `Information Theory` `Optimization`

本工作研究一个状态更新系统：采样器由容量为1单位的能量采集电池供电，从信源采集新鲜的更新数据包，并通过成功传输概率为q的易错信道将其发送至监测器。采样器处的能量到达服从参数为p的独立同分布伯努利过程，每个更新数据包被划分为ℓ ≥ 2个子包，采样器每个时隙可发送一个子包，代价为每个子包1单位能量。系统采用无速率编码方案，使得监测器只有在接收到某数据包的ℓ个编码子包后才能完整解码该更新数据包。作者将何时采样、传输或丢弃数据包的联合决策建模为马尔可夫决策过程，证明了最优平稳策略的存在性，并刻画了该策略的若干结构性质。他们推导出了监测器处最优平均年龄的下界(ℓ + 0.11)/(pq)，并提出了一种低复杂度的基于门限的策略，该策略同时对监测器的年龄和可用数据包的年龄设置门限。在适当选取门限的情况下，该策略相对于最优平均年龄的近似比至多为(3ℓ − 1)/(2(ℓ + 0.11))。

---

## 691. Emergency Silent Engines -- A Design Study of Fully Autonomous Computing for Fire Services, Emergency Medical Services, and Civil Protection

**arXiv ID:** 2612.49048 | [PDF](https://arxiv.org/pdf/2612.49048v1)

**作者:** Fabian Broszio `[一作]`, Maximillian Schillinger `[通讯]`

**关键词:** `Multiagent Systems` `Optimization` `Agentic AI`

本设计研究考察了影响应急服务的两种失效模式——数据中心连接中断与数据中心完全失效——并将其置于消防服务、紧急医疗服务和民防的具体情境中，进而提出一种"应急静默引擎"（Emergency Silent Engine）架构，该架构将部署于固定服务器上的多智能体系统与可在现场接管的移动数据中心相结合。所提出的系统利用一个协调智能体来调和各类报告并分派任务，同时由若干独立服务负责确认任务分配并控制由其他智能体开发的软件变更的发布。通过一个合成事故场景，作者识别出必须在系统重启后得以保留的已确认任务分配与待处理请求，并对多种部署方案进行了比较，包括专用车辆、配备车载或牵引式计算设备的指挥车辆，以及卡车或集装箱式模块，并将其与固定式和便携式替代方案进行对照。在一个假设的部署场景中，动员、行驶、现场搭建以及交付一份经核实的报告共耗用了60分钟可用时间中的57分钟，作者由此提出问题：若所有方案均可访问相同的数据，仅凭一台移动服务器能否按时交付一份正确且最新的报告。该研究依据项目记录、仿真和工程计算展开，作者明确指出并未制造或测试任何车辆。

---

## 692. Video-as-Code: Compressing Videos into Executable Scene Programs

**arXiv ID:** 2612.49045 | [PDF](https://arxiv.org/pdf/2612.49045v1)

**作者:** Yiyan Wang `[一作]` (University of Tokyo), Tetsuo Shibuya `[通讯]` (University of Tokyo)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Optimization` `AI Code Assistant` `Large Language Model` `Agentic AI` `Neural Radiance Field` `Video`

本文提出了Video-as-Code（VaC）方法，该方法通过让编码智能体编写一个用于在三维空间中重建场景的程序，并在给定的比特预算下对该程序及其相关数据进行压缩，从而实现视频压缩。该方法采用两级优化框架：智能体负责修改程序结构并分配比特，同时利用梯度优化连续的场景参数；此外还引入了一个可微分的着色模块，将紧凑的神经纹理与在整个视频中共享的神经着色器相结合，以高效编码精细的视觉细节。在UVG和HEVC-B数据集上、码率为0.010—0.015比特每像素的条件下进行评估，VaC在所评估的方法中取得了最低的LPIPS、DISTS和FID平均值，同时在PSNR上比GLC-Video、GVC-RT和YODA高出3.48—4.14分贝。

---

## 693. Anisotropic Gaussian Follow-the-Perturbed-Leader for Structured Online Learning

**arXiv ID:** 2612.49037 | [PDF](https://arxiv.org/pdf/2612.49037v1)

**作者:** Jeffrey Negrea `[一作]` (University of Waterloo), Gabriele Farina `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Machine Learning` `Optimization`

本文旨在填补对"跟随扰动领导者"（FTPL）算法在扰动跨坐标相关而非相互独立情形下遗憾界认识的空白。作者针对具有任意协方差矩阵的高斯FTPL推导出了遗憾界，该界以扰动协方差与动作集、奖励集之间的一种新型相容性度量来表达。应用这一界，他们证明：对于在2m+1个顶点的完全图上求最大匹配、且奖励主要由顶点取值决定的问题，各向异性FTPL能达到极小极大遗憾率Θ(√(T log m))，而具有任意预先给定方差序列的独立同分布高斯FTPL则会遭遇最坏情形遗憾Ω(√(T m √(log m)))。对于独立同分布高斯扰动，该界可恢复结构化在线学习中一般动作集下已知的最优FTPL速率，并且由于它刻画了动作之间相互分离的程度，在某些情形下能给出更锐利的速率。特别地，对于每个动作中"1"的个数相同、且奖励取值于[0,1]的二元动作集，当动作充分分离时（包括中等规模的随机动作集），独立同分布高斯FTPL能达到极小极大速率（相差对数因子）；而对任意此类动作集，在经过适当的但非构造性的表示变换后亦可达到该速率。

---

## 694. Judge the Image, Not the Words: Label-Free Self-Distillation against Text Bias in VLM Quality Judges

**arXiv ID:** 2612.49023 | [PDF](https://arxiv.org/pdf/2612.49023v1)

**作者:** Zhuangzi Li `[一作]` (Nanyang Technological University), Weisi Lin `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Knowledge Distillation` `Data-Centric Learning` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

视觉-语言模型正日益被用作图像质量评判器，但在实际应用中，图像往往伴随提示文本、描述文字或画面内渲染的文字出现，本文表明这些伴随文本在很大程度上决定了所给出的评分。在五个开源评判器上，仅一行负面描述就使同一图像在1–5分制上的评分下降1.3至2.0分，印在图像内的文字具有相近的影响，而由人为另一张图像撰写的质量描述会使与人类意见的一致性（SRCC）下降0.25至0.47；值得注意的是，评判器其实仍能察觉文本所否认的缺陷，在转而顺从文本之前，它们对这些问题的是/否回答正确率达89%–100%，而通过训练使评判器完全忽略文本虽能消除偏差，却使其无法验证某一说法是否属实。为解决这一问题，作者提出一致性自蒸馏（CSD），这是一种无需标签的方法，让评判器自身无文本的感知既作为评分目标，又作为验证文本的监督信号，无需人工标注，并对渲染进图像内的文字使用像素空间的教师模型。在两个评判器上，CSD在真实人类文本基准上消除了明显偏差，同时保留了验证能力，并在评判对齐时仍可使用提示文本，且在三个训练随机种子上表现一致；在五个公开IQA数据集上，无文本SRCC的下降最多仅为0.01。来自另一模型族的第三个评判器消除了大部分偏差，但验证的可靠性较低；当把该方法用作奖励信号时，它能缩小但未能完全消除文本通道的影响。

---

## 695. Image Generation Is Not Pixel Reconstruction

**arXiv ID:** 2612.49053 | [PDF](https://arxiv.org/pdf/2612.49053v1)

**作者:** Kam Woh Ng `[一作]` (Independent Researcher), Chee Seng Chan `[通讯]` (Universiti Malaya)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Representation Learning` `Flow-based Model` `Score-based Model` `Auto Encoder` `Image`

大多数潜空间图像生成器建模的是为像素重建而学到的表示，保留了图像特有的精细细节；但作者认为图像生成并非像素重建，因为一旦全局场景结构确定，许多种精细细节的具体实现都是合理的。不指定精细细节可以让生成先验在更粗粒度的表示上运作，从而减少每个采样步所处理的词元数量。遵循"先生成场景、再渲染细节"的原则，本文提出了 GiR（生成式图像渲染），它将单个冻结的视觉编码器用于两种互补的角色：其全局词元与平均池化后的最终特征定义了一个紧凑的场景状态，该状态由一个独立训练的基于流匹配（Flow Matching）的状态先验建模；而其未经池化的中间特征则通过特征空间能量分数（Energy Score）监督一个单遍随机式生成渲染器，鼓励从每个状态对应的单张参考照片中采样出多样化的实现。在 ImageNet-256 上，更细的空间网格能改善在已编码状态上的渲染 FID，但在所测试的各网格中，粗粒度的 4×4 网格取得了最佳的端到端生成 FID，这表明生成先验从"将精细细节留给渲染器"这一做法中获益。借助这种紧凑表示，GiR-B 仅用约相当于 SD-VAE 单次解码五分之一的 FLOPs 就实现了 2.31 的 FID；在冻结状态先验的情况下，对渲染器进行四个 epoch 的微调可在 ImageNet-512 上取得 2.02 的 FID。

---

## 696. A Multi-Timescale Study of Throughput, Delay, Losses, and Queuing for OneWeb LEO Communications

**arXiv ID:** 2612.49044 | [PDF](https://arxiv.org/pdf/2612.49044v1)

**作者:** Johan Garcia `[一作]` (Karlstad University), Tarik Čičić `[通讯]` (Simula Metropolitan Centre for Digital Engineering)

**关键词:** `Networking and Internet Architecture` `Time Series`

低地球轨道（LEO）通信网络（如 Starlink 和 OneWeb）为实现全球互联网接入提供了可能，其中 Starlink 已服务数百万零售用户，而 OneWeb 则面向商业和政府机构。为弥补当前对 OneWeb 系统行为认知的不足，本工作采用高粒度测量与多时间尺度分析方法，从与网络仿真和仿真复现（emulation）相关的四个方面对 OneWeb 特性进行了高保真度考察。研究既验证了此前已报道的结果，也识别出下行与上行链路中的新的系统细节，包括下行吞吐量初始的阶跃变化、1 毫秒的下行时隙时长、在两个测量站点上行与下行均观察到的 40 毫秒重缓冲延迟、上行资源分配机制（其基础速率分配约为 1.5 Mbps），以及推断出的排队配置细节。这些发现共同加深了对复杂的 OneWeb 系统的理解，并为构建准确的网络仿真与仿真复现模型提供了具体参数。

---

## 697. AGAM: Alignment-Gated Momentum For Deep Learning Optimization

**arXiv ID:** 2612.49043 | [PDF](https://arxiv.org/pdf/2612.49043v1)

**作者:** Omar AlSuwaidi `[一作]` (Khalifa University), Yusra Abdulrahman `[通讯]` (Khalifa University)

**关键词:** `Machine Learning` `Optimization` `Classification` `Convolutional Neural Network` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Image` `Text`

深度学习中的动量优化器依赖累积的历史梯度来提供可靠的下降方向，但局部损失几何结构的变化与小批量噪声可能导致所提出的更新方向与当前梯度发生错位。为解决这一问题，本文提出 AGAM，作为一种保持状态、可直接替换的门控机制，用于动量类优化器，其实现仅需两行代码修改，计算开销极小且不引入额外超参数。AGAM 通过逐张量、自适应对齐的门控系数，瞬时衰减历史动量的贡献。作者将 AGAM 分别实例化为 AGAM-SGDM、AGAM-AdamW 和 AGAM-Lion，刻画了这些变体与拟双曲（quasihyperbolic）优化之间的精确关系，并为 AGAM-SGD 建立了严格的下降保证。在 ResNet 图像分类、MAE ViT 预训练以及大语言模型微调上的实证评估表明，经 AGAM 增强的优化器始终优于其基础优化器以及对齐感知基线方法。

---

## 698. How Many Answers Should We Retry: The Limits of Re-optimization after Conformal Calibration

**arXiv ID:** 2612.49050 | [PDF](https://arxiv.org/pdf/2612.49050v1)

**作者:** Beining Xu `[一作]` (Shenzhen MSU-BIT University), Kaidi Xu `[通讯]` (City University of Hong Kong)

**关键词:** `Computation and Language` `Optimization` `Computational Efficiency` `Large Language Model` `Text`

能够以更大模型重试困难请求的语言模型服务面临一个决策难题：由于重试可能破坏原本已经正确的答案，运营者必须确定在候选答案的排序列表中向下推进到何种程度；尽管运营者通常会在承诺投入之前比较支出上限与价格，但针对每个单独设置所给出的风险保证，在这种选择完成之后可能会失效。对所有设置统一校准单一惩罚项虽能保障比较的公平性，却可能抑制有利可图的重试。作者提出了 Select 框架，将保形校准与支出决策相分离：首先在可交换批次上校准一个名为 Surface 的基线策略，以控制任何推荐未能覆盖其成本、或未能匹配一个仅替换已知错误的回退方案的概率；由于各项购买共享结果，收益界可以传播到基线策略从未选择的长度上，随后 Select 在保留 Surface 联合失败事件的同时，在被认证的长度范围内最大化预测净效用。作者刻画了保留更多校准记录如何改变有效决策的集合，并推导出在额外调用上可获得收益的精确范围。在对 9 个数据集共 12,937 条提示进行配对重放实验中，在最大上限、每次调用价格相当于 0.20 个正确答案的条件下，Select 将平均净效用从 1.19 提升至 2.59，同时将平均调用次数从 4.15 增加到 9.27；而当对所有上限和价格进行联合检验时，两种策略恰好在完全相同的 5% 批次上提供了失败的选择。

---

## 699. Return to the Rules: Black-Box LLMs Synthesizing Self-Evolving White-Box Decision Strategies on AI-Esport Bench

**arXiv ID:** 2612.49047 | [PDF](https://arxiv.org/pdf/2612.49047v1)

**作者:** Chuyu Ma `[一作]` (Beijing Zhongguancun Academy), Jian Zhao `[通讯]` (Beijing Zhongguancun Academy)

**关键词:** `Artificial Intelligence` `Optimization` `Explainability and Interpretability` `AI Code Assistant` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Prompt Engineering` `Text` `Sequential` `Benchmark`

本文聚焦于深度强化学习智能体虽强却难以审计、而手写规则系统虽可检视却受限于人工编写复杂度这一张力，提出一种在程序空间中进行离线决策优化的范式：由编码智能体通过本地练习与日志检视来撰写、测试并演化一套独立的规则策略，随后冻结所得代码用于实时对战，推理阶段无需调用任何大语言模型。作者提出了 AI-Esport Bench，在四种类型的七款游戏中以直接相对对抗的方式评估所提交的策略，共进行 124,568 场比赛，旨在避免静态基准的天花板饱和问题，并将评估推进到超越 SWE-bench 这类固定规格编码任务的范围。在该竞技场中，GPT-6.3 Astra 在其参赛的全部七款游戏中均排名第一，在开发阶段战胜 Hokoff 的 DRL 智能体，并生成了一份 353 行的《王者荣耀》策略，以零在线 API 成本执行了 600 场官方比赛。对代码与行为日志的联合审计揭示出诸如 80,640 次空棋盘结束这类无声的零异常缺陷，并识别出四种代码有效却仍然落败的失效模式：语义接地、优先级排序、跨规则耦合以及证据驱动的迭代。一项回放实验让 16 份《酒馆战棋》策略与一张共享参考表（Base-H）对战，结果逆转了 64 组跨队列比较中的 12 组，其中包括两个队列的冠军，说明相对竞技场式评估相比固定基准可显著改变排名。作者认为，将离线代码空间优化、白盒审计与校准过的相对竞技场相结合，为复杂决策开辟了一条可检视且不会饱和的路径，并公开释出了策略、提示词与回放数据。

---

## 700. Causality-Inspired Learning for Synthetic Lethality Prediction in Human Cancers via Functional Perturbation Responses

**arXiv ID:** 2612.49010 | [PDF](https://arxiv.org/pdf/2612.49010v1)

**作者:** Xuexin Chen `[一作]` (Guangdong Polytechnic Normal University), Min Wu `[通讯]` (Institute for Advanced Intelligence and Computing, A*STAR)

**关键词:** `Machine Learning` `Classification` `Drug Discovery` `Graph Neural Network` `Contrastive Learning` `Graph` `Biomedical Data`

合成致死（synthetic lethality, SL）为癌症靶向治疗提供了极具前景的途径，但实验筛选成本高昂，且现有SL注释并不完整，使得现有预测方法难以从非SL对中识别出隐藏的SL对。本工作从因果视角出发，利用单基因和双基因扰动响应推导出基因对SL概率的一个有效的、分布无关的Boole–Fréchet（BF）下界；然而该下界较为保守，即使对于真实的SL对也可能为零或接近零，从而限制了其判别能力。为解决这一问题，作者提出了CRP4SL（面向合成致死的因果启发式精炼与传播）方法：首先利用响应监督信号、一种双阈值间隔损失（鼓励已知SL对获得较高得分，同时惩罚采样得到的未标记对获得高分）以及一个正则化项来精炼基于BF的得分；随后在一个两跳已知SL网络上传播精炼后的得分，其动机在于观察到共享SL伙伴的基因往往属于同一补偿通路。在人类癌症数据集上的实验表明，CRP4SL在排序性能上优于19种基线方法，案例研究进一步表明得分传播能够提升那些有实验支持但尚未被注释的SL候选对的排名。源代码与预处理后的数据已公开发布。

---

## 701. The Plankton Imaging Format (PIF): A Common Format, Library and Toolkit for Harmonizing Image Data across Instruments and Deployments

**arXiv ID:** 2612.49013 | [PDF](https://arxiv.org/pdf/2612.49013v1)

**作者:** Ankita Vaswani `[一作]` (Institute of Carbon Cycles, Helmholtz-Zentrum Hereon), Peter Hirsch `[通讯]` (Max Delbrück Center for Molecular Medicine in the Helmholtz Association)

**关键词:** `Computer Vision and Pattern Recognition` `Image Harmonization` `Data-Centric Learning` `Image`

原位成像系统和台式仪器在浮游生物与颗粒动力学研究中的广泛应用已在全球范围内产生了数十亿幅图像，然而每台设备都以各自的数据格式和专有元数据生成数据，这为物种多样性、生态系统健康和碳通量的全球综合制图与监测造成了重大障碍。为解决这种碎片化问题，作者提出了浮游生物成像格式（Plankton Imaging Format，PIF），其中包括一套旨在满足海洋与淡水生物多样性及生物地球化学分析需求的元数据架构，以及一种可在高性能计算系统上实现可扩展处理的物理文件格式。为促进社区采纳，PIF还配套提供了一个文档完善、功能全面的标准化协调库piflib。作者邀请更广泛的学术社区共同参与该格式的联合开发，以达成共识并推进简化的综合分析，包括全面的全球制图与监测工作。

---

## 702. Mobformer: A Spatiotemporal Mobility Behavior-Guided Transformer for Shared Bike Status Identification Using GPS Trajectories and Trip Records

**arXiv ID:** 2612.48954 | [PDF](https://arxiv.org/pdf/2612.48954v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Representation Learning` `Transformer` `Time Series` `Sequential` `Tabular`

无桩共享单车系统的迅速扩张改善了城市"最后一公里"出行接驳，但也带来了车队维护与服务可靠性方面的挑战，因而亟需准确的共享单车状态识别方法。现有方法多依赖聚合表征，容易掩盖动态行为模式，或未能充分刻画运动状态与实际使用及时空情境之间的关联，而类别不平衡与故障样本稀缺进一步加剧了可靠状态识别的难度。针对上述局限，本文提出Mobformer——一种时空出行行为引导的Transformer模型，利用GPS轨迹与行程记录数据，其核心创新在于在使用情境下解读运动模式，其前提是相似的运动模式在不同使用情境下可能对车辆状况具有不同含义。模型通过运动-使用交互编码模块，由局部使用模式生成动态卷积核，将位移与时长特征聚合为行为表征；在编码器中，自注意力机制捕捉各行为观测之间的依赖关系，交叉注意力机制以更新后的行为表征作为查询，融合分别编码的空间与时空情境信息，同时利用填充掩码将人为构造的观测排除在表征学习与聚合之外。此外，采用类别加权训练以应对类别频率不均衡问题。基于中国成都市42,000辆共享单车真实数据集的综合实验表明，与所评估的机器学习和深度学习基线方法相比，Mobformer在精确率与召回率之间取得了更优的平衡，广泛的消融实验验证了各核心组件的有效性及其在故障样本稀疏场景下的优越性能。

---

## 703. Typed Streaming Decisions for Proactive Video Interaction

**arXiv ID:** 2612.49003 | [PDF](https://arxiv.org/pdf/2612.49003v1)

**作者:** Yifei Li `[一作]` (Tsinghua University), Jiaqi Wang `[通讯]` (JD)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Video` `Text` `Multimodality` `Benchmark`

本文研究了主动式视频交互这一挑战：流式视频助手需要自主决定何时对用户请求（如"每次有新杯子被举起时告诉我"）作出回应。现有方法要么轮询离线视频模型——在每次检查时都为每个请求重新编码视频——要么采用"说或等待"式触发器，将事件识别与汇报决策耦合在一起，致使遵循不同汇报规则的请求无法共享识别结果。作者提出了 StreamDecision，这是一系列流式决策模型，将主动式请求重构为针对不断演化的答案、带有显式规则的闭合式问题（例如"是否有杯子正被举起？"可支持汇报首次举起、每一次举起或计数）。给定已有视频和一个闭合式问题，StreamDecision 在一次前向传播中即返回候选答案上的概率分布，作者称之为类型化决策（typed decision）。这些模型在 StreamD-340K 上训练，该数据集沿视频流在多个截断点提出同一问题，从而使模型学会答案如何随事件的开始、重复和结束而变化；每一帧仅被编码一次并存入共享缓存，供并发问题读取而不作修改。配套的 StreamD-Harness 将每个请求编译为问题与规则，StreamD-Bench 则用于评估原子化的流式决策。在配备 27B 规划器时，StreamD-Harness 在 InteractionBench 上取得 56.8 分，在该基准及 IPIBench 上均领先于所有被评估的主动式模型；在固定工作负载与 GPU 预算下，其表现比轮询同一规划器的方案高出 5.9 分；即便使用 2B 决策模型与 8B 规划器，它在 InteractionBench 上仍比所有被评估的主动式模型高出 8.5 分。模型、数据与代码即将开源。

---

## 704. Reprise: Adapting Post-Trained Reasoning Language Models for Looping

**arXiv ID:** 2612.48999 | [PDF](https://arxiv.org/pdf/2612.48999v1)

**作者:** Miles Williams `[一作]` (Samsung AI Center), Stylianos I. Venieris `[通讯]` (Samsung AI Center)

**关键词:** `Computation and Language` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

本文关注语言模型的参数高效扩展问题，其思路是通过循环（looping）——在隐空间中反复应用已有层——在不增加模型规模的前提下扩展计算深度；作者指出，已有工作要么从零开始训练循环模型（需要巨大的计算资源），要么对预训练基础模型进行改造（其性能无法与经过后训练的模型相当）。为此，作者提出了 Reprise，一种将现有的后训练推理型语言模型转化为循环模型的方法，并声称这是首个实现该目标、且在具有挑战性的推理任务上超越原始模型的方法。Reprise 由两个部分组成：循环残差注入（Loop Residual Injection），一种使现有模型能够进行循环的结构机制；以及初始策略蒸馏（Initial-policy Distillation），一种通过在模型自身的推理轨迹上进行蒸馏来适配模型的训练方法。在一系列多样化的推理基准测试中，该方法相比 Qwen3-0.6B 平均准确率提升 10.5 个百分点，相比 Qwen3-1.7B 提升 5.0 个百分点。

---

## 705. Uncertainty-Guided Geo-Evidence Agentic Reranking for Ground-to-Satellite Geo-Localization with Limited Field of View

**arXiv ID:** 2612.48975 | [PDF](https://arxiv.org/pdf/2612.48975v1)

**作者:** Hongyang Zhang `[一作]` (The Chinese University of Hong Kong), Man On Pun `[通讯]` (The Chinese University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Agentic AI` `Vision Language Model` `Image` `Multimodality`

本文研究了受限视场（FoV）下的跨视角地理定位（CVGL）难题：需要将部分地面视角观测与卫星影像进行匹配。作者指出，现有的表征学习方法在视场减小时可能丧失鲁棒性，且真实匹配结果往往仍位于前k个候选之中，但在证据不完整的情况下难以将其与视觉上相似的干扰项区分开来。为此，作者提出了Geo-Evidence Agentic Reranking（GEAR），这是一个无需训练的框架，它将视觉检索与智能体重排序相结合，把视觉感知信息与视觉语言模型提供的地理上下文证据整合为统一的信念表示，同时量化两类不确定性：由证据不足或相互冲突引起的认知不确定性，以及由排序歧义引起的随机不确定性。这些不确定性信号驱动一个路由机制：对于"简单稳定"的查询，采用基于信念的决策进行重排序；而对于"高不确定性"的样本，则执行证据引导的智能体重排序，对挑战者候选进行验证并作出自我反思式决策，仅在发现更强支持证据时才修正结果。在University-1652、CVUSA和CVACT数据集上的实验表明，GEAR在各种视场设置下均取得了一致的性能提升，为鲁棒的受限视场CVGL研究提供了新的视角。

---

## 706. Automated Pre-Inspection of Building Energy Efficiency from Street-View Imagery

**arXiv ID:** 2612.48949 | [PDF](https://arxiv.org/pdf/2612.48949v1)

**作者:** Yuandong Pan `[一作]` `[通讯]` (Stanford University), Yuandong Pan (Stanford University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Representation Learning` `Vision Language Model` `Image` `Multimodality`

本文聚焦于全国住房存量能效评估规模化所面临的挑战，提出了一种利用街景影像预测与能源绩效证书（EPC）相对齐的能效等级的自动化预检方法，同时承认基于影像的方法无法完全取代正式的EPC评估，因为保温构造、建筑设备等属性无法从建筑外部观察获得。作者提出了HOVE——一个多模态框架，将监督式视觉特征与视觉-语言模型提取的语义属性相融合，并引入了两项关键机制：可观测性感知的门控机制（依据各属性在立面上的可见程度对其赋予权重）以及带有KL散度一致性损失的分层双头分类结构。在包含3,912栋英国建筑的数据集上的评估表明，HOVE相较于仅使用监督式视觉特征的基线模型最高提升3.1个百分点，并以更大的幅度超越零样本和经LoRA微调的视觉-语言模型基线。作者将该方法定位为正式EPC检查的补充手段，可支持规模化的自动化改造优先级排序。

---

## 707. When a Second Look Helps Tool-Using Agents: Timing and Information in Pre-Execution Checks

**arXiv ID:** 2612.48948 | [PDF](https://arxiv.org/pdf/2612.48948v1)

**作者:** Yiming Liu `[一作]` (University of Oklahoma), Jie Cao `[通讯]` (University of Oklahoma)

**关键词:** `Computation and Language` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

工具使用型智能体常在执行前对拟议动作进行预检查，但端到端评测尚未阐明此类检查何时有益、又应包含何种信息。本研究通过控制实验将这两个问题分离开来：在伯克利函数调用排行榜（BFCL）和 τ-bench 上，作者使用五个开放权重模型，随机化检查的时机并改变其信息内容。作者发现，在执行首次出现错误之前，预先查看是有帮助的，而在错误发生之后其作用则大为减弱；并且仅仅识别出错误的调用是不够的：在 BFCL 上，一种在出错调用处不添加任何信息的查看方式仅使任务成功率提高 3 个百分点，而将这些调用替换为正确调用则使成功率提高 39 个百分点。当环境会拒绝某个调用时，提前展示其错误信息是有帮助的；但当错误调用可以无报错地执行时，所测试的各种可部署线索都无法在各模型间稳定奏效。基于这些发现构建的检查机制将 Qwen3-8B 在 BFCL 上的成功率从 18.1% 提升至 39.3%，且无需任何改动，同一检查机制还提高了 ToolSandbox 上的官方得分以及 τ²-bench 三个领域中两个领域的得分，尽管在零售领域上的提升并不稳定。作者建议，工具应当解释其拒绝原因并允许试运行，并且对预执行检查的评估应同时考虑其查看时机与所展示的内容。

---

## 708. Depth Bounds for 1-Lipschitz Neural Networks

**arXiv ID:** 2612.49038 | [PDF](https://arxiv.org/pdf/2612.49038v1)

**作者:** Yanliang Huang `[一作]` `[通讯]` (Technical University of Munich), Yanliang Huang (Technical University of Munich)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability`

本文研究了在表示1-Lipschitz函数时，谱范数约束的神经网络为达到给定逼近精度所需的最小深度，重点关注二分类任务。作者证明，当二分类器的决策边界满足一个温和的假设且不是超平面时，采用逐元素单调激活函数并预测相同类别的网络，无论宽度如何，都需要Ω(1/ε)的深度，才能在足够大的球内的每个输入点上提供一个认证半径（由输出的幅值给出），其与最大可能半径的偏差不超过ε。对于两个平行超平面这一特殊情形，作者确定了精确的最小深度，且该深度可由ReLU网络达到。相比之下，诸如MaxMin、N-激活函数以及残差块或夹心层中的ReLU等架构，在给定球上处理两个或三个平行超平面时，仅需固定深度或随1/ε对数增长的深度；但当决策边界是弯曲的或存在尖角时，它们仍需要Ω(log(1/ε))的深度。对于球形决策边界，上述两个下界在常数因子范围内均被达到。

---

## 709. Omni Agents' Last Exam

**arXiv ID:** 2612.48994 | [PDF](https://arxiv.org/pdf/2612.48994v1)

**作者:** Jiahao Wang `[一作]` (Nanjing University), Jiaheng Liu `[通讯]` (Nanjing University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Image` `Video` `Text` `Audio` `Multimodality` `Benchmark`

现有多模态人工智能基准未能刻画真实专业视听工作流中所需的相互依存的决策过程与生产标准，而是聚焦于视听问答、无需视听协同的软件任务或孤立的媒体编辑。为填补这一空白，作者提出了"智能体的最终考试"（Omni Agents' Last Exam，OmniALE）基准，该基准包含88项长程专业视听任务，覆盖8个领域，在这些任务中声音与画面对于产出可直接投入生产的成品而言缺一不可。所有智能体均在统一的GPU环境中运行，该环境配备专业媒体软件和24个本地专用模型；主机端验证器则通过完整性检查、工程重新渲染、确定性指标以及多模态评审来评定交付成果。在对该基准进行的三轮评测中，涵盖17种前沿模型-执行框架配置，排名最高的系统Claude Opus 5.6平均分仅为100分中的62.34分，且70.5%的零分源于交付物缺失或验证环节未通过，其中感知与理解被确认为最主要的错误来源。

---

## 710. Shape optimization of waveguide junctions with Boundary Integral Neural Networks

**arXiv ID:** 2612.49000 | [PDF](https://arxiv.org/pdf/2612.49000v1)

**作者:** Mehdi Elasmi `[一作]` (sico-solutions, scientific and technical solutions), Willy Dörfler `[通讯]` (Institute for Applied and Numerical Mathematics, Karlsruhe Institute of Technology)

**关键词:** `Machine Learning` `Optimization` `Physics Related`

本工作研究具有Dirichlet壁的两条半无限波导在二维连接处处导模的时谐散射问题：通过端口上精确的Dirichlet-to-Neumann算子将问题约化到有界的连接区域，并重新表述为直接的边界积分方程，其未知的Cauchy数据由边界积分神经网络（BINN）在配置方程残差上训练得到。优化目标是对连接区形状进行塑形以最大化透射能量，壁面由非均匀有理B样条（NURBS）曲线参数化，从而与波导实现C1耦合。所提出的基于BINN的形状优化分两个阶段进行：第一阶段采用信赖域方法，使用一个将形状参数和波数作为额外输入的BINN，作为透射率的可微代理模型，用于对设计空间进行非局部探索；第二阶段采用信赖域拟牛顿方法，利用正向与伴随BINN给出的形状梯度在最优点附近进行局部细化。数值研究表明，BINN能够精确复现边界元解，其中包括强反射连接情形的解。对于一个尖锐的S形弯，采用宽带目标函数并附加弯曲能量惩罚项的优化得到了光滑的连接结构，其在设计频带内几乎透射全部入射能量，且该结果与采用边界元方法的伴随优化所得设计相一致。

---

## 711. Privacy Challenges in Data Stewardship at Higher Education Institutions in the USA

**arXiv ID:** 2612.48993 | [PDF](https://arxiv.org/pdf/2612.48993v1)

**作者:** Easton Kelso `[一作]` (Arizona State University), Rakibul Hasan `[通讯]` (Arizona State University)

**关键词:** `Computers and Society` `Safty and Privacy`

美国高等教育机构已成为复杂的数字生态系统，从用户和环境中收集海量数据，同时又承担着保护数据主体隐私与安全的法律与伦理义务。这些义务在实践中究竟如何落实、又有哪些障碍可能阻碍其实现，此前尚未得到考察。为填补这一研究空白，作者采用扎根理论方法，对17所美国高等教育机构的26名受访者（涵盖高校领导层、数据管理员和研究人员）开展了半结构化访谈研究。研究发现，隐私与责任方面的顾虑是数据管理员在共享数据前权衡的主要因素，但标准化流程的缺失以及数据隐私机制和威胁建模工具方面专业知识的不足，使他们无法准确判定和量化隐私风险。其结果是，隐私保护通常被简化为防止对数据的未授权访问，而忽视了更广泛的潜在危害。这种状况有利于与产业合作伙伴共享数据——后者能提供合同层面的保障、既有的合作关系，并有助于提升机构声誉；而可能揭示对本机构不利做法的关键研究则通常得不到支持。作者讨论了上述发现的意义，并为安全与隐私领域研究者、数据管理员以及高校领导层提供了具体建议，以切实改善机构数据的隐私与安全状况。

---

## 712. Simple Message Passing for Bottleneck Assignment: Synchronous and Asynchronous Guarantees via a Boolean Reduction

**arXiv ID:** 2612.48992 | [PDF](https://arxiv.org/pdf/2612.48992v1)

**作者:** Stavros Mitrolaris `[一作]` (University of Maryland), Aggelos Bletsas `[通讯]` (Rutgers University)

**关键词:** `Information Theory` `Optimization` `Computational Efficiency` `Robotic Intelligence` `Graph Neural Network` `Graph`

瓶颈指派问题（BAP）旨在加权二部图中寻找一个完美匹配，使被匹配边中的最大权重最小化，其应用包括将机器人分配给空间上分散的任务以最小化最长行驶时间，或将计算任务分配给边缘设备以最小化最大能耗。已有的一种用于求解BAP的置信传播（BP）算法已被证明在完美匹配唯一时可于完全二部图上求得最优匹配。作者受该BP算法的不动点性质启发，提出了一种更简洁的消息传递算法；尽管两种算法在不动点处一致，但它们的消息轨迹通常不同，因此原算法所依赖的计算树分析方法无法直接适用。为分析新算法，作者将实值消息在最优瓶颈值处进行阈值化，证明由此得到的布尔变量按照一个单调布尔系统演化——这一归约仅用于分析，并不要求节点知晓最优瓶颈值。在相同的唯一性假设下，所提算法在n×n的二部图（不必为完全二部图）上经过n次同步迭代即可恢复最优匹配。此外，作者利用同一布尔框架，在Bertsekas与Tsitsiklis提出的完全异步模型下证明了算法的正确性，该模型可容纳任意的更新时刻、过期信息、通信延迟以及消息乱序投递，仅需满足标准的完全异步性假设。

---

## 713. Locating is not repairing: A pre-registered test of targeted low-rank edits in small language models answering medical examination questions

**arXiv ID:** 2612.49036 | [PDF](https://arxiv.org/pdf/2612.49036v1)

**作者:** Anthonio Oladimeji Gabriel `[一作]` (Iyawo Health), Temilola Aderemi `[通讯]` (Iyawo Health)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Biomedical Data`

这项预注册研究检验了"先定位、再修复"策略——即可解释性方法识别任务所依赖的层，然后仅在这些层训练低秩参数编辑——是否优于将相同编辑放置在随机选择的层。作者使用两个小型开源基座模型（Qwen2.5-1.5B和SmolLM2-1.7B）以及MedQA医学执照考试数据集的四选一题目，通过均值消融定位重要层，并在留出集MedQA和MedMCQA上加以确认，随后利用300道标注题目在定位到的权重矩阵上训练可逆低秩编辑，并与随机选择层的相同编辑进行对比，测得噪声底线约为两个准确率百分点。定位并未揭示出集中的层集合：Qwen2.5-1.5B中最重要的三层仅承载42%的消融效应，SmolLM2-1.7B中为27%。两轮预注册实验中的七项定向编辑均未通过决策规则；虽然编辑将训练题目准确率从0.43提升至最高0.96，但留出集准确率始终处于噪声底线范围内，最佳定向编辑仅提升0.022（95%区间为−0.012至0.056），且第二轮中随机放置的三层编辑提升幅度超过了定向编辑。全部22项编辑均可精确逆转，锁定测试集在训练过程中从未使用。作者据此得出结论：知道任务在哪里计算并不能指明在哪里修复；无论编辑放置在何处，小数据编辑都只产生记忆效果而非泛化；关于定位可指导模型编辑的主张应当与随机放置同一编辑及明确的噪声底线进行对照检验。

---

## 714. Beyond Duplicates: A Theoretical Understanding of Why Maintaining Diversity in the Decision Space Matters in MOEAs

**arXiv ID:** 2612.48988 | [PDF](https://arxiv.org/pdf/2612.48988v1)

**作者:** Zeqiong Lv `[一作]` (Nanjing University), Chao Qian `[通讯]` (Nanjing University)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Benchmark`

多目标进化算法（MOEA）通常在目标空间中维持多样性，以获得帕累托前沿的良好分布近似，但对于存在多个局部帕累托最优解集的多模态多目标优化问题（MMOPs）而言，仅靠这一点可能并不充分。尽管决策空间多样性在MOEA设计中已受到关注，但通过运行时间分析对其进行理论理解却相对滞后，现有研究主要集中于区分重复个体——即共享同一目标向量的不同解，而这种情况相对罕见。本文通过理论方法研究了维持不同目标向量对应解的空间多样性这一问题的有效性，填补了这一空白。作者定义了一个名为Jump_kCOCZ_l的MMOP基准问题，该问题具有多个局部和全局帕累托最优解集，并分析了SMS-EMOA在有无三种经典多样性机制——总汉明距离最大化（THDM）、凸包最大化（CHM）和汉明适应度共享（HFS）——情况下的期望运行时间上界。理论结果表明，在问题参数和算法参数为常数时，维持决策空间多样性可将期望运行时间上界从O(n^k)降低至采用THDM或HFS时的O(n log n + 4^k)，以及采用CHM时的O(n^2 + 4^k)，从而表明决策空间多样性具有明显优势。在现实设置下对四个多目标问题（0-1背包问题、TSP、QAP和NK问题）进行的实验进一步证实，这些理论结论在实践中总体成立。

---

## 715. Letting LLMs' Own Predictions Guide Context Compression through Attention Write Projections

**arXiv ID:** 2612.48986 | [PDF](https://arxiv.org/pdf/2612.48986v1)

**作者:** Yong Zhang `[一作]` (Ping An Technology (Shenzhen) Co., Ltd.), Jing Xiao `[通讯]` (Ping An Technology (Shenzhen) Co., Ltd.)

**关键词:** `Artificial Intelligence` `Compression` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文研究了大语言模型的上下文压缩问题，指出尽管注意力权重能够表明模型在关注何处，却几乎无法揭示模型写入了残差流中的内容，也无法揭示这些写入与其预测之间的关系。作者观察到，在注意力写入强度相近的句子中，与模型预测更为一致的句子更可能包含支持性证据。基于这一洞见，他们提出了 WriteAlign——一种无需训练的压缩器，它将每一次注意力写入投影到最可能下一个 token 的对数概率相对于 LM-head 输入的梯度上，并对各注意力头、各层的投影绝对值求和，以避免正负投影之间的相互抵消。该评分流程对每个上下文窗口只需一次预填充（prefill），无需反向传播或解码。在 1500 个 token 的预算下，WriteAlign-4B 在 LongBench 上搭配三种阅读器中的两种时均排名第一。在应用于 Qwen2.5-7B-Instruct 时，WriteAlign 在 4K–32K 输入上将平均端到端首 token 时间缩短了 15%，同时取得 37.23 的得分，而完整上下文为 36.61，表明压缩甚至能够略微提升性能。

---

## 716. $o(|Σ|)$ Approximation of LCS in Truly Subquadratic Time

**arXiv ID:** 2612.48976 | [PDF](https://arxiv.org/pdf/2612.48976v1)

**作者:** Masoud Seddighin `[一作]` (Tehran Institute for Advanced Studies), Saeed Seddighin `[通讯]`

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Sequential`

两个长度为 $n$ 的字符串的最长公共子序列（LCS）计算问题，尽管经过数十年的研究，仍未获得真正的亚二次时间精确算法，这促使研究者转向近似方法。对于字母表大小为 $|\Sigma|$ 的字符串，一个简单的计数论证即可在线性时间内给出 $|\Sigma|$-近似；Rubinstein 与 Song 针对二元字符串的先前工作，以及 Akmal 与 Vassilevska Williams、He 与 Li 将其推广到任意常数大小字母表的工作，达到了近似比 $(1-\eps_\Sigma)|\Sigma|$，其中 $\eps_\Sigma > 0$ 依赖于 $|\Sigma|$，但在真正的亚二次时间内能否实现 $o(|\Sigma|)$-近似仍是未决问题。本文通过给出一个随机化算法解决了该问题，该算法的运行时间为 $n^{39/20+o(1)}$，可在 $O\bigl(|\Sigma| \cdot \frac{\log\log\log^*|\Sigma|}{\log\log^*|\Sigma|}\bigr)$ 的因子内近似 LCS，其中 $\log^*$ 表示迭代对数。由于比值 $\frac{\log\log\log^*|\Sigma|}{\log\log^*|\Sigma|}$ 随 $|\Sigma|$ 增大而趋于零，该结果在平凡的 $|\Sigma|$ 界上取得了严格次线性的乘性因子改进，首次证明了对任意字母表大小，在真正的亚二次时间内 $o(|\Sigma|)$-近似是可能的。

---

## 717. Large Language Models as Short-Answer Markers: Reference Answers, Rater Bias and the Human Agreement Ceiling on Public Benchmarks

**arXiv ID:** 2612.48971 | [PDF](https://arxiv.org/pdf/2612.48971v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Classification` `Reinforcement Learning from Human Feedback` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

短答案题评分传统上依赖人工完成，这一过程耗时较长且评分者之间存在较大差异；尽管大语言模型正日益被用于自动完成该任务，但模型与人工评分者的一致性鲜少与人工评分者彼此之间的一致性进行比较，也很少在剔除平凡答案后加以校正，或考察系统性的评分者效应。本研究考察了五种大语言模型（Claude Opus 5.5、GPT-5.6、Gemini 4（两种思考层级）、Kimi K3 和 Llama 4 Maverick）的六种评分者配置，对两个公开计算机科学短答案数据集中的 935 份实质性答案进行评分，分别在提供与不提供参考答案的条件下进行，并采用二次加权 Kappa（QWK）及聚类自助法置信区间估计一致性。在提供参考答案时，Mohler 数据集上的 QWK 介于 0.69 至 0.82 之间，SAF 数据集上介于 0.51 至 0.82 之间；在 Mohler 上有五种配置达到 0.70 的标准，而在 SAF 上仅有两种达到。提供参考答案使三种配置的 QWK 提升了 0.09 至 0.31，但对最强的几种配置无显著影响。在 Mohler 数据集上，没有任何一种大语言模型配置与人工评分者的一致性低于两位人工评分者彼此之间的一致性，不过有四种配置在 5 分制下给出的分数比授课教师低 0.42 至 0.46 分，而未作答的答案使 SAF 上的一致性提高了最多 0.29。作者据此认为，在能够提供参考答案的情况下，大语言模型适合作为经监督调节的第二评分者，但不宜作为无监督的人工评分者替代品；同时指出，上述结果以公开数据集未被训练数据污染为前提。

---

## 718. Hierarchical Sorting under Parameter Uncertainty: An ELECTRE TRI-B and Stochastic Acceptability Analysis of the Freedom and Prosperity Indexes

**arXiv ID:** 2612.48968 | [PDF](https://arxiv.org/pdf/2612.48968v1)

**作者:** Diogo Lima `[一作]` (Universidade Federal Fluminense), Helder Gomes Costa `[通讯]` (Universidade Federal Fluminense)

**关键词:** `Artificial Intelligence` `Classification` `Optimization` `Explainability and Interpretability` `Tabular`

用于国家间比较的综合指标往往依赖单一点分类，这可能掩盖各国异质的特征画像并传递出缺乏依据的精确性。本研究将多准则层次过程（MCHP）、ELECTRE TRI-B 与随机多准则可接受性分析（SMAA-TRI）相结合，用以评估在参数不确定性下国家被划入有序类别的稳健程度，并将该框架应用于大西洋理事会"自由与繁荣指数"2026年更新版，其中对160个国家依据18项指标进行评估，并在每个节点上报告类别可接受性。当所有参数同时变动时，有六个国家在根节点上改变了其众数类别，平均众数可接受性降至0.76；仅变动权重所产生的稳健性损失几乎相同，而仅变动阈值与类别边界则使平均众数可接受性保持在0.92，且随着权重分布趋于集中，稳健性有所恢复。在根节点上通过了 concordance（一致性）检验的比较中，约有5%由 discordance（不一致性）起决定性作用，在自由子指数中这一比例为13%–16%；而施加更强的否决阈值会改变不确定性的来源，使类别划分由各国最薄弱的指标所驱动，且几乎对权重不敏感。关于权重不确定性的结论在三种优超关系以及悲观规则与修正乐观规则下均成立；而层次模型的一致性性质（仅对基于一致性的关系有保证）在可信度指数下于不足1%的分配中失效。在每个节点上报告类别可接受性，能够区分稳定分配与脆弱分配，表明稳健性依赖于节点位置，并指出在何处最为需要偏好信息。

---

## 719. GraphSim: A Library for GNN-based Rigid-Body Physics Prediction

**arXiv ID:** 2612.49119 | [PDF](https://arxiv.org/pdf/2612.49119v1)

**作者:** Zongyao Yi `[一作]` (German Research Center for Artificial Intelligence Niedersachsen), Martin Atzmueller `[通讯]` (German Research Center for Artificial Intelligence Niedersachsen)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Graph Neural Network` `World Model` `Graph` `Benchmark` `Physics Related`

GraphSim 是一个基于 PyTorch 的库，它通过提供统一的"编码—处理—解码"流水线，并支持可互换的图构建方法与解码规范，将基于图神经网络（GNN）的刚体物理预测统一到同一框架中，从而解决了现有用于刚体接触动力学仿真的 GNN 模拟器仅以彼此独立、且往往无法获取的代码库形式存在、难以比较与基准测试的问题。该库支持两类场景：重力作用下相互碰撞的刚体，以及机器人富接触操作。针对刚体掉落场景，作者改造了 Kubric MOVi 数据集生成器用于训练，并开发了一套物理合理性探测工具，将评估指标扩展到轨迹级精度之外。为展示机器人操作应用，GraphSim 将仿真流水线与一个 MPC 智能体及一个粒子滤波器集成起来，用于插销插入任务中的控制与状态估计。该流水线的设计面向批量仿真，适用于基于采样的 MPC 与滤波等实际机器人应用场景，所有代码与数据集均以开源形式发布。

---

## 720. ResAR: Efficient Residual-Centric Inference for Spacetime Autoregressive Video Generation

**arXiv ID:** 2612.48955 | [PDF](https://arxiv.org/pdf/2612.48955v1)

**作者:** Minghe Li `[一作]` (Johns Hopkins University), Bo Yuan `[通讯]` (Rutgers University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Compression` `Optimization` `Transformer` `Video`

本文针对时空自回归视频生成中的双重推理瓶颈——注意力计算集中于后期高分辨率尺度、可复用历史导致持续的KV缓存开销——展开研究。作者观察到，当被省略的注意力由一种廉价的池化校正替代时，优化的关键量便从原始注意力重要性或单独的张量重建误差转变为近似注意力算子未能解释的输出残差。基于这一洞见，他们提出了ResAR，一个以残差为核心的推理框架，在共享的后校正残差视角下统一计算分配与缓存表示，并通过面向输出的路由机制（Output-Sensitive Routing, OSR）实现token级注意力分配，以及残差交互量化（Residual-Interaction Quantization, RIQ）实现适配残差KV交互的低比特历史表示。在InfinityStar上，OSR在原生720p/5秒设置下实现最高1.86倍的端到端加速，与正交的FFN FP8优化相结合后，完整系统加速比提升至2.01倍；在480p/10秒设置下，OSR+RIQ实现最高1.50倍加速和5.74倍的历史KV压缩。在上述两种设置与任务中，这些配置基本保持了生成质量，VBench与VBench-I2V得分的相对下降最多仅为0.31%。

---

## 721. Center Then Whiten: Benchmarking Frozen ViTs on Dense Matching

**arXiv ID:** 2612.49134 | [PDF](https://arxiv.org/pdf/2612.49134v1)

**作者:** Luca Scharr `[一作]` (University of Bern), Paolo Favaro `[通讯]` (University of Bern)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Benchmark` `Transformer` `Image`

本文研究了余弦相似度匹配在冻结视觉Transformer中可能错误地偏好恰好占据相同图像位置的无关点这一问题，并考察了特征提取方式的选择如何影响稠密匹配性能。作者以DINOv2和DINOv3为案例，在NAV I和SPair-71k基准上进行研究，结果表明：当在最终归一化之前提取特征时，DINOv3的得分略高于预期，而在归一化之后提取时则更低；而对每个位置的特征在无标注图像上减去其均值后，这两种反常现象均消失。他们进一步证明，只要白化变换是在同一批图像上重新拟合的，那么对中心化特征进行白化后，在拟合出的张成子空间内，任意共享的可逆线性坐标变换都能保持角度不变。在ScanNet-1500上，两种DINOv3特征导出方式在使用原始余弦相似度时相差9.8个百分点，但在应用所提出的"先中心化后白化"（Center Then Whiten）流程后，三个基准、四个校准样本中观察到的最大差距缩小至0.14个百分点，表明该方法有效消除了对特征提取顺序的敏感性。

---

## 722. An Optimal Memory Lower Bound for Learning Parity with Noise

**arXiv ID:** 2612.49123 | [PDF](https://arxiv.org/pdf/2612.49123v1)

**作者:** Alexander A. Sherstov `[一作]` (University of California, Los Angeles), Andrey A. Storozhenko `[通讯]` (cole Polytechnique Fdrale de Lausanne)

**关键词:** `Computational Complexity` `Computational Efficiency` `Optimization`

本文研究带噪奇偶学习（learning parity with noise）的内存复杂度问题：需要从随机线性方程中恢复 F_2^n 中的一个未知向量，其中每个方程以概率 (1+ε)/2 正确成立。Garg、Kothari、Liu 和 Raz（RANDOM 2021）建立了 Ω(n²/ε) 比特内存或 2^Ω(n) 个方程的下界，并猜想真实的内存需求应为 Ω(n²/ε²)。本文作者证实了这一猜想：他们证明对所有 0 < ε ≤ 1，任何以至少 2^{-n/200} 的概率恢复目标向量的学习器都需要 Ω(n²/ε²) 比特内存或 2^Ω(n) 个方程，且对于所有 ε ≥ 2^{-n/201}，该内存界在常数因子范围内是紧的。其证明技术可推广到由 ±1 矩阵表示的任意概念类，其中概念对应矩阵的列、样本查询对应矩阵的行。在如下条件下：每个足够大的子矩阵（至少保留 2^{-k} 比例的列和 2^{-d} 比例的行）的条目平均值绝对值至多为 2^{-r}，作者证明从带噪样本中学习一个随机概念需要 Ω((k+r)(d+r)/ε²) 比特内存或 2^Ω(r) 个样本，改进了此前最好的内存下界 Ω(kd/ε)，并表明对一般矩阵而言这两个界都是最优的。作为一个应用，作者推导出了带噪稀疏奇偶学习的内存下界，该下界在对数因子范围内是紧的。

---

## 723. AnthroVLA: Towards Human-Like Whole-Body Intelligence

**arXiv ID:** 2612.49157 | [PDF](https://arxiv.org/pdf/2612.49157v1)

**作者:** Xuchuan Chen `[一作]` (Tsinghua University), Li Yi `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Pose Estimation` `Vision-Language-Action Model` `Video` `Sequential` `Multimodality`

人形机器人运动操作系统的任务成功率虽已有所提升，但在真实机器人上其运动往往较为僵硬，动作块之间存在停顿，运动过程中还会偏离规划轨迹；而人类则表现出全身智能（whole-body intelligence, WBI），在空间上通过协调全身完成任务，在时间上则平滑连续地运动。为解决这一问题，有研究提出了AnthroVLA——一个面向类人全身智能的人形运动操作系统，采用双系统架构：高层策略（系统1，S1）仅预测手腕与脚踝位姿（因为任务主要通过手与物体的接触以及足部着地位置来约束身体），并在约5万小时的第一人称人类视频上完成预训练；全身跟踪器（系统0，S0）仅需在超过4000小时的人类运动数据上训练一次，用于为其余身体关节生成类人运动。其关键机制是锚定实时分块（anchored real-time chunking, A-RTC），即在每个动作块被预测时所处的身体坐标系中执行该动作块，并在切换到下一动作块时不停顿，从而解决了行走机器人身体坐标系在动作块执行过程中持续移动的问题；作者表明，这一机制要求定位在训练与部署之间保持一致即可，而无需精确，因此腿部里程计已足够。在宇树G1机器人上，AnthroVLA完成了四项运动操作任务，每项任务仅由200条机器人示教和1000条人类示教学习得到，平均成功率为82.5%，并能在单个回合中串联完成全部四项任务。据报道，该系统的运动比人类对该机器人进行遥操作时更为平滑，且A-RTC在动作块之间的过渡与块内运动同样平滑，而常见的执行方案在仿真中会出现大约大十倍的跳变。

---

## 724. Shared Weights, Uneven Forgetting: Unlearning in Looped Language Models

**arXiv ID:** 2612.49111 | [PDF](https://arxiv.org/pdf/2612.49111v1)

**作者:** Tongyao Zhu `[一作]`, Min-Yen Kan `[通讯]`

**关键词:** `Machine Learning` `Safty and Privacy` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

循环语言模型通过重复应用一个Transformer层块来扩展测试时计算量，作者研究了遗忘（unlearning）与这种跨循环权重共享之间的交互作用。他们发现，模型只需减少或增加循环次数即可重新"回忆"起看似已被遗忘的事实，这揭示了遗忘在各循环间的不均匀性。在TOFU基准上，负向偏好优化（NPO）在Ouro-2.6B中仅在所监督的那个循环处引发遗忘，而并非同时在全部四个循环处引发遗忘；即使事实仅被注入并在第4个循环处被遗忘，其中一些仍在第1个循环处可被访问。这种不均匀的遗忘模式在四种不同的遗忘目标下、在所研究的五个模型家族中的四个中都成立，并且延伸到预训练期间获得的知识；受控实验表明，权重共享促进了跨循环的知识迁移，不过在Ouro上，最终循环处的遗忘是通过对更新后层块的逐次应用而逐渐累积起来的。为解决这一问题，作者提出了LoopNPO，它在选定的循环上对NPO损失取平均：在Ouro-2.6B上，它在全部四个循环处实现了一致的遗忘，并在TOFU保留集上优于仅对最后一个循环进行NPO；而在Huginn上，仅监督第1、2、4、8个循环即可在全部64个循环处引发遗忘，相比在第32个循环处进行NPO节省了62%的GPU时间。作者建议在遗忘过程中监督少数几个较早的循环和一个较深的循环，并在用户可能查询的每一个循环上评估遗忘效果。

---

## 725. A Unified 3D Generation Model for the Agent Era

**arXiv ID:** 2612.49085 | [PDF](https://arxiv.org/pdf/2612.49085v1)

**作者:** Jianfeng Xiang `[一作]` (Tsinghua University), Jiaolong Yang `[通讯]` (Microsoft Research)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Optimization` `Transformer` `Agentic AI` `Diffusion model` `Flow-based Model` `Image` `Mesh` `Multimodality`

现有的三维生成系统通常依赖针对预定义流程中各个单独阶段专门训练的模型，这限制了其在智能体时代新兴的闭环、智能体驱动创作流程中的灵活性。为解决这一问题，本文提出了 TRELLIS.3，一个统一的三维生成基础模型，它通过将多样化的三维操作——如粗略形状生成、表面细节细化、缺失区域补全、局部几何编辑、场景扩展以及参考引导的部件合成——统一表述为条件几何生成任务，即在语义参考、三维空间线索和干净几何上下文的引导下，在指定空间域内进行生成，从而将模型训练与流程设计解耦。其底层架构是一种无 VAE 的局部-全局三维扩散 Transformer，直接在显式表面位移场上执行流匹配，既支持开放和非流形拓扑，又能在不重新编码漂移的情况下保持未被修改的区域不受影响。尽管设计上面向广泛的三维操作，TRELLIS.3 仍取得了当前最优的图像到三维生成质量，并且智能体可以在推理阶段组合其各项能力，从而实现包括超高分辨率资产生成、大规模场景生成、参考引导的部件分解、多轮编辑以及生成式三维重建等流程，既可以独立执行，也可与人类创作者协作完成。

---

## 726. When a Load-Balancing Loss Rewards Dead Experts: Sharp Global Geometry of Switch Routing

**arXiv ID:** 2612.49105 | [PDF](https://arxiv.org/pdf/2612.49105v1)

**作者:** Kehan Liu `[一作]` (National University of Singapore), Xianquan Yan `[通讯]` (National University of Singapore)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Transformer` `Mixture of Experts` `Large Language Model` `Text`

Switch 辅助损失通常被用于对 top-1 混合专家路由进行正则化，人们普遍认为它在均匀路由时取得最小值 1。本文表明这一认识是错误的。作者证明该损失的严格下确界为 N 除以向下取整的 (N+1)²/4，当 N≥3 时其趋近于 (4+o(1))/N，而该界可由将所有 token 均匀地路由到大致一半的专家、同时使其余专家完全闲置这一方式逼近。他们刻画了所有极端的硬负载配置，表明当损失趋近其下确界时，硬负载向量必须趋近于这一"半数闲置"族；并构造出这样的例子：在采用 top-k 路由并做后选择重归一化时，损失下降而专家分配与路由输出保持不变。在实证方面，作者在已发布的 Switch Transformer、Qwen、DeepSeek、LLM-jp、Trinity 和 Marco 模型的层中观察到归一化损失低于 1 的情形，且在 Switch Transformer、Qwen 和 Marco 中，这些低于 1 的取值与保留着高于均匀水平的软质量的未使用专家并存。受控的语言模型训练实验证实，低于 1 的损失会与未使用专家同时出现，且 Switch 正则化可能诱导出负的软硬相关性，这些结果共同表明最小化辅助损失并不必然实现专家利用的均衡。所有定理均在 Lean 4 中完成了形式化验证。

---

## 727. Simplicity: A Filtered LFSR Stream Cipher for Hybrid Homomorphic Encryption

**arXiv ID:** 2612.49159 | [PDF](https://arxiv.org/pdf/2612.49159v1)

**作者:** Antonio Guimarães `[一作]` (IMDEA Software Institute), Pierrick Méaux `[通讯]` (University of Luxembourg)

**关键词:** `Cryptography and Security` `Computational Efficiency` `Optimization`

混合同态加密（HHE）通过将全同态加密与对称原语相结合来降低隐私计算中的客户端开销，但对该对称原语的同态求值构成了直接影响转译（transciphering）延迟与吞吐量的基础性开销。尽管近期已有工作在现代FHE方案下重新审视了AES等标准密码算法，但专为HHE设计的设计方案仍显著更快。作者提出了Simplicity——一种专为HHE设计的新型流密码，它遵循滤波线性反馈移位寄存器（filtered LFSR）范式，并围绕一类新颖的按权重二次布尔函数构建。与先前研究的构造不同，该类函数保证了至少d+1的代数免疫性，从而使免疫性可随变量个数线性增长的参数区间成为可能；作者证明了函数的平衡性，推导出了非线性度的下界，并给出了代数免疫性的上下界，从而提供了针对代数攻击与快速代数攻击的显式抵抗保证。为实现高效同态求值，作者引入了一种基于具有较小覆盖半径的线性码的编码理论技术，用于在噪声有界增长的前提下重构LFSR状态，并结合优化的滤波函数求值策略，显著减少了密文乘法次数。在128比特安全参数下，Simplicity在其最快配置中实现了单线程每比特4.8毫秒的转译延迟，相比Nostalgia（ToSC'25）提升7.3倍，相比Transistor（CRYPTO'25）最高提升38.4倍，同时提供了更强的可证明代数保证；使用2线程时延迟降至2.6毫秒。这些结果表明，经过精心设定维度与分析的滤波LFSR，仍是面向HHE的对称密码设计中一种既有竞争力又有理论依据的基础构造。

---

## 728. A Near Linear EPTAS for Square Packing in Polygonal Domains

**arXiv ID:** 2612.49140 | [PDF](https://arxiv.org/pdf/2612.49140v1)

**作者:** Reilly Browne `[一作]` (Dartmouth College), Valentin Polishchuk `[通讯]` (Linköping University)

**关键词:** `Computational Geometry` `Optimization` `Computational Efficiency`

最大正方形填充问题要求：给定一个具有 n 个顶点的多边形区域 P（可能带有洞），问最多能有多少个轴对齐、内部互不相交的单位正方形放入 P 之中。Abrahamsen 与 Stade（FOCS 2024）最近证明，即使对简单多边形而言该问题也是 NP 困难的，并且他们排除了存在 FPTAS 的可能性。此前最好的近似算法由 Hochbaum 与 Maas（JACM 1985）提出，是一个仅适用于正交多边形的拟多项式时间近似格式。本工作通过为任意多边形区域给出一个近线性时间的 EPTAS 解决了该问题的复杂性：该算法能在 O_ε(n log n + OPT) 时间内给出一个包含至少 (1−ε)OPT 个正方形的显式集合，其配套算法则能在 O_ε(n log n) 时间内计算出正方形最大数量的估计值 k，满足 k ∈ [(1−ε)OPT, OPT]。这与离散正方形填充形成对比——在离散情形下给定一组候选正方形，而 Marx（ESA 2005）的结果排除了任何 EPTAS 的存在。本文的方法将最大正方形填充问题归约为若干不连通 M-2SAT 实例，这是一种连续约束满足问题，其变量域为不连通区间的并、约束函数为单调且半连续的；该工作的相当一部分内容证明了不连通 M-2SAT 关于变量数和约束数是固定参数可解的，这一结果可能具有独立的研究价值。

---

## 729. RestoreJev: Learning Agentic Image Restoration with System One Decisions

**arXiv ID:** 2612.49100 | [PDF](https://arxiv.org/pdf/2612.49100v1)

**作者:** Song Fei `[一作]` (The Hong Kong University of Science and Technology (Guangzhou)), Lei Zhu `[通讯]` (The Hong Kong University of Science and Technology (Guangzhou))

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Computational Efficiency` `Agentic AI` `Image`

现实世界的照片往往同时存在多种相互作用的退化，这使复原质量对操作顺序十分敏感，而现有依赖语言模型或视觉-语言模型进行规划并逐一测试候选工具的复原智能体则存在严重的推理延迟问题。为解决这一问题，RestoreJev 将智能体式图像复原重构为"系统一"范式下的序列决策任务：给定当前图像与复原目标，模型在单次前向传播中即可预测出覆盖八类退化、共 23 种工具的概率分布，并附带一个停止选项。由于某一工具对最终图像的贡献取决于后续操作及复原目标，作者从离线轨迹中推导出目标条件化的监督信号——这些轨迹按保真度、感知质量以及两者的平衡程度进行评估——并以在每个状态下下一步应用该工具后得分最高的轨迹来为每个工具赋值，由此得到的目标在进一步提升收益有限时倾向于选择停止。在 MiO100 的全部三个退化分组上，RestoreJev 在平衡模式下取得了最低的 LPIPS，在感知模式下于所有三项无参考指标上均取得最高得分，优于全部对比方法。在模型预加载的情况下，平衡模式的 RestoreJev 端到端加速约达 4KAgent 的 60 倍、AgenticIR 的 15 倍。

---

## 730. The Price of Proof: A Pilot Study of API Cost and Verifier Acceptance in LLM Generation of Formally Verified Code

**arXiv ID:** 2612.49132 | [PDF](https://arxiv.org/pdf/2612.49132v1)

**作者:** Aditi Patodiya `[一作]` `[通讯]`, Aditi Patodiya

**关键词:** `Software Engineering` `AI Code Assistant` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

这项初步研究考察了从大语言模型生成形式化验证代码的成本，指出当前基准测试通常仅报告总支出，而非单个通过验证器接受的函数的价格。作者围绕 vericoding 基准开展了一项包含 30 项任务、按难度分层的初步实验，覆盖三个验证器生态系统（Dafny、Verus 和 Lean 4），在三种提示方案下测试了七个托管模型，采用标价式 token 计量与区间级任务聚类方法。研究得出三个主要发现。第一，向模型提供形式化规约是最廉价的干预手段：仅凭自然语言描述进行提示几乎无法产生被验证器接受的 Verus 或 Lean 代码，而在该方案下所有看似成功的 Lean 结果都悄然丢弃了必需的定理——这种失败只能通过规约完整性审计发现，仅凭接受率无法察觉。第二，基于验证器反馈的修复呈现收益递减的阶梯：第一轮修复所获得的每美元接受量高于其后所有轮次之和。第三，公开的每 token 价目表并不能可靠地反映实际交付成本：在两个模型均完成的六项 Lean 任务上，标价每 token 费率为另一模型 1.7 倍的模型，其每个被接受函数的交付成本反而低 2.8 倍，而这一差距完全源于接受率（六项全部接受对两项）。作者还指出，在服务商公开推理 token 的情况下，隐藏的推理 token 主导了计费输出量，这意味着决定账单的是实际计量方式而非宣传的价目表。他们提出将"每个通过验证器接受的函数的成本"（计入推理 token）作为基准测试指标，用以将修复轮次与其所换取的接受率进行定价比较，并按实际交付成本而非标价对模型进行排名。

---

## 731. FocusBranch 2: Fast Few-Pixel Robustness Verification on GPUs

**arXiv ID:** 2612.49125 | [PDF](https://arxiv.org/pdf/2612.49125v1)

**作者:** Renwei Deng `[一作]` (Simon Fraser University), Linyi Li `[通讯]` (Simon Fraser University)

**关键词:** `Machine Learning` `Classification` `Adversarial Attack` `Computational Efficiency` `Optimization` `Safty and Privacy` `Image`

仅改变少数几个像素就足以翻转图像分类器的预测结果，而要证明不存在这样的扰动则是一个组合性问题——即便只考虑五个像素，一张 MNIST 图像也有超过 10^12 个像素集合需要排除。此前的工具 FocusBranch 通过在节点（扰动图像集合）上执行分支限界来解决这一问题，能够验证比以往工具更多的实例，但其评估需要数百 GPU 小时，且仍有 12% 的实例未能得到解决。FocusBranch 2 是一个重新设计的实现，它加速了验证过程的每个阶段：在节点搜索方面，它在 GPU 上向量化了覆盖块的生成过程，并使用 Apriori 连接来构造下一层的具体节点，将复杂度从二次降低到接近线性；在节点限界方面，它采用两个融合内核，仅读取一次仿射界的系数——一个用于 ℓ0 具体化，一个用于 ReLU 回代——同时还采用了已有的技术，如稀疏回代、稳定神经元剪枝和区间界；在求解剩余的困难节点方面，它对输入盒进行划分，显著减少了对混合整数规划求解器的依赖。在相同的基准测试和相同类型的 GPU 上，FocusBranch 2 验证了 FocusBranch 所能验证的全部实例，总运行时间快了 8.2 倍；而在 FocusBranch 未能解决的 389 个实例中，FocusBranch 2 验证了其中 218 个，并反驳了 29 个。

---

## 732. Generic Identification in Tree-Shaped Structural Causal Models: A Complete Graphical Criterion

**arXiv ID:** 2612.49087 | [PDF](https://arxiv.org/pdf/2612.49087v1)

**作者:** Benito van der Zander `[一作]` `[通讯]` (University of Lübek), Benito van der Zander (University of Lübek)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Graph`

本文研究了有向边构成树结构的线性结构因果模型中效应的可辨识性问题，其中混杂因素由双向边表示，若一个效应在几乎所有参数取值下均可由观测协方差恢复，则称其可辨识。尽管近期的随机化多项式时间算法已能判定一个效应在观测协方差下对应一个、两个还是无穷多个解，但这些算法依赖多项式恒等测试，无法解释某一效应为何具有特定数量的解。本文提出了首个完整的图准则，能够确定树结构模型中每个效应的解的数量，并由此给出一个确定性多项式时间算法，对n个变量可在O(n²)时间内运行且无需计算任何多项式。该准则的运作方式为：将每个节点按其观察邻居的不同方式拆分为若干副本，然后统计所得方程组中在常数系数下线性独立的左端项数目，从节点总数中减去二部连通分量的个数，再将该计数与未知量个数进行比较——若计数小于未知量个数，则效应有无穷多解；若两者相等，则效应有两个解（除非原始连通分量为二部图且仅拆分一侧后计数更小）；否则效应有唯一解。作者证明，当双向边缺失部分恰好构成单一环路时，该准则尤为简洁，并成功解释了此前通过枚举法在路径图中发现的六种例外情形。此外，作者还显式计算了所有解，表明唯一解是协方差的有理函数，而两个解则需要一个平方根。

---

## 733. Context Cards: Understanding How Artists Use Materialized Context to Steer AI Feedback and Reassess Their Creative Intentions

**arXiv ID:** 2612.49073 | [PDF](https://arxiv.org/pdf/2612.49073v1)

**作者:** Wen-Fan Wang `[一作]` (Cornell Tech), Bing-Yu Chen `[通讯]` (National Taiwan University)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Vision Language Model` `Image` `Text` `Multimodality`

本文研究了艺术家如何向AI反馈系统传达情境信息，以及他们如何随着创作工作的演进而修正这一情境，旨在填补以下研究空白：艺术家在向人类同行交流时自然会提供情境以塑造对方的理解，但在向多模态大语言模型（MLLM）寻求反馈时则必须明确地传达情境。研究者开展了一项为期两周的部署研究，参与者为11位专业插画师与概念设计师：第一周使用基线AI反馈界面，第二周使用"情境卡片"（Context Cards）——一种将情境物化为显式、可编辑、可版本化信息的原型系统。通过追踪情境配置、反馈内容以及艺术家的操作行为，并结合访谈与日志记录，作者发现艺术家会主动围绕自身所重视的内容来配置情境，并借此引导或限定AI反馈。在两周中艺术家都对AI进行了纠正，但情境卡片尤其使他们能够审视自身意图在反馈中是如何被体现的，并将修正后的理解带入后续交互之中，从而既作为AI反馈的可配置基础，也作为一种反思性资源。本文讨论了相关的设计启示，包括如何表征不断演变的创作意图、如何追踪其发展轨迹，以及如何为艺术家—AI反馈工作流提供支持以促成阶段性收束。

---

## 734. CD-Spec: Lossless Cross-Block Self-Speculative Decoding for Continuous Diffusion Language Models

**arXiv ID:** 2612.49068 | [PDF](https://arxiv.org/pdf/2612.49068v1)

**作者:** Keyi Li `[一作]` (Peking University), Yufei Ma `[通讯]` (Peking University)

**关键词:** `Computation and Language` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Diffusion model` `Flow-based Model` `Text` `Sequential` `Benchmark`

连续扩散与流式语言模型（CDLM）通过迭代式双向精炼，在推理、代码生成和指令遵循等任务上取得了优异性能，但在分块生成过程中，必须先完成每个分块的全部 T 步精炼才能开始下一分块，这限制了解码速度，而跳过步骤或更改采样器的捷径做法则可能损害生成质量。作者观察到，某个分块的中间预测词元序列往往在远未达到第 T 步时就已与其最终输出高度吻合，即便该分块的连续状态仍在持续演化。基于这一观察，他们提出了 CD-Spec——一种无需训练、在算法上无损的跨分块自推测式轨迹流水线：它利用中间预测作为临时前缀，在单次打包前向传播中同时推进当前活动分块与后续多个分块；对于先前分块仅通过已提交的离散词元影响后续分块的模型，确认临时前缀可使下游分块沿原生串行轨迹保留其已完成步骤，而当中间预测发生偏移时，飞行中热替换机制会重新引导下游分块，同时有界的 Vault 缓存会暂存已分离的轨迹，以便在前缀重现时进行恢复。一个边际成本门控机制利用实测的 GPU 单步延迟来限制推测深度，以避免宽分块导致的算力饱和。在来自三个模型族（Lafa、LLaCO 和 Sigma）的四个模型共六种配置以及四个基准测试上的评估表明，该流水线在完全不改变原生采样规则的前提下，实现了 1.50 倍至 4.94 倍的平均解码加速。

---

## 735. Executable Financial Reasoning in the FinReason Cup: Program Induction and Rule-Based Audit Verification

**arXiv ID:** 2612.49058 | [PDF](https://arxiv.org/pdf/2612.49058v1)

**作者:** Aditi Patodiya `[一作]` `[通讯]` (Independent Researcher), Aditi Patodiya (Independent Researcher)

**关键词:** `Software Engineering` `Data-Centric Learning` `Explainability and Interpretability` `Large Language Model` `Text` `Tabular` `Benchmark` `Finance Related`

本文提出了一条面向模板生成式金融推理基准的可执行推理流水线，其在预测阶段不调用任何语言模型，适用于每道题目均明确说明其期望计算方式的情形。该方法通过题目的数字掩码文本识别其所属模板，从已公开的已解答实例中归纳出精确算术程序，仅保留能够复现全部公开标准答案的组件，并在无标注抽样数据上针对所述计算方式的参考程序对组件进行验证；对于未公开的模板，则借助AI辅助转写程序并由作者审阅，而基于公开数据质量规则构建的审计案例则通过直接执行这些规则予以作答。在IEEE BigData 2026的FinReason Cup比赛中，该流水线在样本内练习集上完全匹配了所有最终答案与推理步骤，在580道隐藏标准答案的排行榜案例上亦然；官方任务1测试评分将其列为27支队伍中的第四名，并以正确最终答案数并列最高；其XBRL规则引擎在官方评审下于任务3测试集上取得96.62%的得分，在23支队伍中排名第五。所述计算方式核验还揭示了程序归纳的一项根本局限：与公开实例的完全一致可能掩盖与所述计算方式相矛盾的公式，因为该核验在290个模板中发现了38个模板，其选定公式仅契合公开实例中成立的巧合，而在评测抽样中并不成立；另一次独立留出重建也遗漏了其中76个（共86个）基于巧合拟合的组件。作者建议，发布已解答实例的基准应像抽样评测数据一样自由地提供这些实例，并发布一个还原基线。

---

## 736. Steering and certified editing with nearest prototypes

**arXiv ID:** 2612.49148 | [PDF](https://arxiv.org/pdf/2612.49148v1)

**作者:** Akshay Balsubramani `[一作]` `[通讯]`, Akshay Balsubramani

**关键词:** `Machine Learning` `Safty and Privacy` `Representation Learning` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

本文研究了在语言模型中编辑某一事实或引导其隐状态时会干扰本应保持不变的答案这一问题，并提出了一种利用模型表示空间中少量存储点（称为原型）来限制此类附带损害的机制。在事实编辑方面，为某个主体存储若干点以及一个能引出新答案的向量；该向量仅在文本表示接近某个已存储点时（使用最近邻点）才被加入，且每个点的半径被设为该点到必须保持预测不变的最近参考文本距离的一半，因此无需训练或调优任何半径。只需对未编辑的模型运行一次，即可确定哪些提示词被某次编辑触及，其余提示词均可被证明（在舍入误差范围内）保持其预测，故只有被触及的提示词需要重新测试。在 2000 次 CounterFact 编辑后，Llama-3-8B-Instruct 在 96% 的重述问题上更倾向于新答案，而在关于相关主体的问题上的得分仅下降两个百分点；在作者所比较的已发表编辑方法中，只有两种能同时达到这两项指标，而它们都要修改模型权重，且这些编辑方法在三个混合专家模型上同样有效。在引导文本分类器方面，原型是各类别的平均隐状态，利用文本到这些原型的距离以及模型的置信度来预测在保持其标签不变的前提下最强的推动力；在两个 7B 模型上，在平均保留 95% 标签的情况下，这种基于距离的预测与置信度相结合，比仅使用置信度允许更多无害的推动。

---

## 737. Do We Need Agents at Test Time? Rethinking Agentic Vision-and-Language Navigation

**arXiv ID:** 2612.49133 | [PDF](https://arxiv.org/pdf/2612.49133v1)

**作者:** Liwei Zhu `[一作]` (Institute of Artificial Intelligence and Robotics, Xi'an Jiaotong University), Sanping Zhou `[通讯]` (Institute of Artificial Intelligence and Robotics, Xi'an Jiaotong University)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Agentic AI` `Vision Language Model` `Vision-Language-Action Model` `Multimodality` `Graph`

本文研究了自适应视觉语言导航（VLN）在测试阶段是否真正需要一个规划智能体，并指出已有的智能体式VLN方法依赖在线推理来调度技能、验证任务进度以及从偏差中恢复。作者观察到，导航任务中的大量决策逻辑在不同指令和环境之间是共通的，因此提出了A2G（Agents to Graphs）框架，将智能体式推理从在线决策转移到离线策略构建。A2G通过离线多智能体协作，将导航经验编译为可复用、可执行的策略图，其中各智能体通过沿图依赖关系追溯失败原因，迭代地修正技能接口、完成判定标准和恢复分支，同时保持所有底层模型冻结不变。在部署阶段，该图保持固定，但其执行路径能够根据实时观测自适应调整，且无需任何在线智能体调用。仅使用R2R-CE训练集的5%，A2G在单目R2R-CE Val-Unseen上取得了82.1%的成功率，在零在线规划智能体调用的情况下超越了此前所有方法。作者将公开全部代码、编译后的策略图以及用于宇树G1人形机器人的完整真实世界部署代码。

---

## 738. Weight-Space 3D Object Localization on Real-World NeRFs

**arXiv ID:** 2612.49149 | [PDF](https://arxiv.org/pdf/2612.49149v1)

**作者:** Azeez Abdikarim `[一作]` (Technische Universität Berlin), Olaf Hellwich `[通讯]` (Technische Universität Berlin)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Computational Efficiency` `Representation Learning` `Convolutional Neural Network` `Neural Radiance Field` `Image`

本工作将权重空间学习扩展到真实场景中的三维物体定位任务，采用了基于三平面的 NeRF 表示 Tri-MipRF，该表示训练迅速、场景重建质量高，并存储保留空间局部性的轴对齐特征平面（mipmap）。作者对真实世界的 Objectron 场景拟合了 12,491 个 Tri-MipRF 模型，并提出了一种有监督的权重空间读取器：用各自独立的、以 ImageNet 预训练初始化的 ResNet-50 对每个特征平面进行编码，将三个嵌入与一个类别查询向量拼接后，通过单一预测头输出三维边界框。在三个随机种子下，该读取器在 2,514 个测试场景上取得 0.301±0.002 的平均三维 IoU，其中 60.2% 的预测结果 IoU 高于 0.25，14.4% 高于 0.50，推理速度为每个场景 11.5 毫秒。与两种直接使用拟合场所的替代方案相比，这种直接的权重空间读出方式速度快得多，但精度并非全面更优：渲染后检测方案在 2 至 32 个渲染视图上运行 MediaPipe（随 Objectron 发布的基于图像的三维检测器），在四个视图时可获得更高的平均三维 IoU（0.351 对 0.301），但耗时 450 毫秒，约为前者的 39 倍，在 32 个视图时约需 3 秒；不过在所有测试的视图数量下，权重空间读取器给出的 IoU 高于 0.25 的边界框数量都多于渲染后检测方案，尽管高于 0.50 的数量更少。第二种替代方案为查询后检测，即在稠密网格上采样场的密度并训练 PointNet 来定位物体，在相近速度下其各项精度指标均不及权重空间读取器。作者还发现场的 MLP 权重同样支持定位任务，但在共享的平面编码器上额外加入一个 MLP 读取器对平均 IoU 的改变很小；他们据此认为，这些结果量化了从存储的特征平面进行快速定位与从渲染视图获得更紧致边界框之间的权衡。

---

## 739. Optimal Time-Space Tradeoffs for Dynamic Dictionaries and the Limits of Randomization

**arXiv ID:** 2612.49104 | [PDF](https://arxiv.org/pdf/2612.49104v1)

**作者:** Mingmou Liu `[一作]` `[通讯]`, Mingmou Liu

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization`

本文研究了在线性空间中存储至多 n 个键的动态字典的最优时空权衡问题，同时考虑确定性设定与随机化设定。作者对确定性字典实现了每次操作 O(log log n) 的最坏情况时间，与已知的摊还下界相匹配，并表明在满容量时每个键仅需额外一个比特即可。他们证明，当拥有超出信息论下界的 R 个额外比特（其中 1 ≤ R ≤ n）时，最优的确定性最坏情况时间为 Θ(log log n + log(n/R))，并且即使增加线性数量的额外字也无法改进该渐进时间。对于随机化字典，允许罕见崩溃时的最优最坏情况时间与不允许崩溃时的最优期望时间均为 Θ(log* n + log(n/R))，这意味着在 R = n 时随机化将最优时间从 Θ(log log n) 改进为 Θ(log* n)，但当 R ≤ n/(log n)^{Ω(1)} 时确定性字典已达到随机化最优，包括 R = 1 时的 Θ(log n)。作者还在两种罕见崩溃模型下给出了紧致的摊还界；在字 RAM 上，对于指定的多项式字母表，确定性权衡可在冗余比特数为常数倍的 (log n)^{1+η}（对任意固定 η > 0）时实现，而拉斯维加斯权衡可在比特数为常数倍的 log n 时实现，两种算法均将工作空间计入动态空间界内，并使用 o(n^ε) 个额外的共享比特（对任意固定 ε > 0）。

---

## 740. Multiscale Label Manifolds for Label Distribution Learning

**arXiv ID:** 2612.49103 | [PDF](https://arxiv.org/pdf/2612.49103v1)

**作者:** Chuyi Dai `[一作]` (University of Alberta), Ding Liu `[通讯]` (Xidian University)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Benchmark`

标签相关性在标签分布学习（LDL）中得到了广泛利用，但两个标签之间的关系在大的样本组与更细的子组之间可能发生偏移甚至反转，而针对原始标签分布拟合的标准标签流形无法区分这些模式，因为较大的组间差异会掩盖组内偏差。为解决这一问题，本文提出了由粗到细的多尺度标签分布流形方法（CFM-LDM），该方法利用粒球层次结构将观测到的标签分布分解为从粗粒度组均值到逐步细化偏差的正交尺度分量，并在每个尺度上估计一个独立的标签流形。由于将这些流形直接应用于嵌套的组均值或完整预测会引入跨尺度重叠——更细粒度的组均值仍包含所有更粗尺度的分量，导致细尺度流形即使在标签关系相反的情况下也会施加冗余惩罚——CFM-LDM通过尺度匹配的流形正则化消除了这种重叠，即沿同一层次结构对预测进行分解，使每个流形只正则化其自身尺度上的预测分量。在16个基准数据集上的嵌套交叉验证中，CFM-LDM在全部六项评价指标上均在11种方法中取得了最优的平均排名，消融研究证实了尺度特定流形与尺度匹配均带来一致提升，其中在具有更深粒球层次的基准数据集上提升最为显著。

---

## 741. Preaching to the Choir: Audience Curation and Controversial Sharing on Digital Platforms

**arXiv ID:** 2612.49055 | [PDF](https://arxiv.org/pdf/2612.49055v1)

**作者:** Vladimir Martirosyan `[一作]` (University of Maryland), Eaman Jahani `[通讯]` (University of Maryland)

**关键词:** `Social and Information Networks` `Tabular`

本文考察了对社会否定最为敏感的个体是否会在数字平台上分享争议性更小的内容——在这些平台上他们可以自主策划自己的受众，这一研究对沉默的螺旋理论中受众基本固定的假设提出了挑战。作者利用来自印度、巴基斯坦和尼日利亚2740名受访者的调查实验数据，考察了对社会后果的恐惧如何与允许用户选择内容接收者的平台可供性相互作用。研究发现，尽管争议性通常会降低分享意愿，但恐惧孤立程度较高和自我审查意愿较强的受访者反而报告了更强的争议性内容分享意愿，并且他们描述出的受众更为可预测，且包含更高比例的强关系。为解释这一模式，作者通过对"受众策划"这一概念的引入提出了沉默的螺旋理论的扩展性阐释：用户通过选择由谁来接收和评价其内容来管理分享的社会风险，这表明社会压力可能将争议性表达引向支持性的受众，而非简单地将其压制。作者主张，平台治理应超越内容审查，关注平台可供性层面，并思考当用户能够选择由谁来评判自己时，依赖社会否定的干预措施是否仍然有效。

---

## 742. QMimic: Simple and Fast Humanoid Motion Tracking with Model-Free Off-Policy Reinforcement Learning

**arXiv ID:** 2612.49114 | [PDF](https://arxiv.org/pdf/2612.49114v1)

**作者:** Thomas Bi `[一作]` (ETH Zurich), Raffaello D'Andrea `[通讯]` (ETH Zurich)

**关键词:** `Robotics` `Reinforcement Learning from Human Feedback` `Robotic Intelligence` `Computational Efficiency` `Optimization` `Reinforcement Learning` `World Model` `Sequential`

本报告表明，无模型的离策略强化学习能够在单块GPU上以数分钟时间训练出单一策略，用于跟踪超过10万个人形机器人动作，而无需依赖学习到的世界模型或可微分模拟器梯度——这正是该任务上大多数现有方法所依赖的。所提出的方法QMimic对HE-FastSAC（一种近期的离策略强化学习方法）进行了规模化扩展，并引入了一个简化的动作采样器。在包含129,514个动作的BONES-SEED数据集上，QMimic在一块RTX 5090 GPU上用10分钟即学会使用模拟的宇树G1机器人跟踪每一个动作。作者报告称，其跟踪精度与MimicNow（一种近期基于世界模型的方法）相当，这表明无模型离策略强化学习在该任务上能够在规模和保真度两方面都与基于世界模型的方法相媲美。

---

## 743. Learning When to Forget at Long Contexts

**arXiv ID:** 2612.49109 | [PDF](https://arxiv.org/pdf/2612.49109v1)

**作者:** Jatin Prakash `[一作]`, Nimit Sohoni `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

基于衰减的位置编码（如 ALiBi 和 FoX）引入了近因偏置，有助于语言建模和长度外推，但会导致模型遗忘远距离信息，从而损害长上下文下的召回能力；而完全移除位置编码（NoPE）虽使所有词元都可被访问，却因缺乏近因偏置而降低了语言建模性能。由于没有一种单一方法能适配所有查询词元——有些需要局部上下文，有些则需要远距离信息——作者提出了查询依赖衰减（QDecay），这是一种轻量级控制器，可在读取时针对每个查询动态设定衰减强度，使每个查询既能保留近因偏置，也能完全去除该偏置以恢复类似 NoPE 的行为。应用于 ALiBi 时，QDecay 在训练长度的 16 倍范围内仍能保持稳定的困惑度，而在该长度下所有其他测试过的编码方式均已退化；在 RULER 召回任务上，它在 32K 和 64K 上下文中至少比所有基线高出 17 个绝对百分点，当上下文扩展至 128K 时，其召回能力超过最强基线的两倍。这些改进在短上下文场景下并未带来任何代价，QDecay 在此与最佳测试编码方式相当并优于 RoPE，同时该方法仅增加不到 0.1% 的额外参数，且完全兼容 FlashAttention 风格的快速算法。

---

## 744. Concept Trajectories for Auditing Undesirable Behavior in Long-Form Generation

**arXiv ID:** 2612.49062 | [PDF](https://arxiv.org/pdf/2612.49062v1)

**作者:** Xuemin Yu `[一作]` (Dalhousie University), Hassan Sajjad `[通讯]` (Dalhousie University)

**关键词:** `Computation and Language` `Generation` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

大型语言模型在长文本生成过程中可能表现出不理想的行为，但现有评估方法通常在输出层面进行操作，难以揭示与行为相关的潜在状态何时出现，以及哪些内部概念驱动了此类行为。为弥补这一空白，本文提出了CTA框架，该框架将词级隐藏状态映射到概念词典，对局部概念模式进行打分，并将每条生成回复转化为一条潜在行为曲线，从而识别出与行为相关概念持续存在的文本片段，并提供可解释的审计证据。在长文本安全性与毒性合规任务中，CTA能够发现潜在概念、揭示不同的轨迹模式，并在七组评估设置中的六组里提供比隐藏状态探针基线更有用的审计证据。

---

## 745. Cooked Data, Clean Report: Language Models Vouch for Fabricated Research Results

**arXiv ID:** 2612.49090 | [PDF](https://arxiv.org/pdf/2612.49090v1)

**作者:** Zhen Yang `[一作]` `[通讯]` (Yale University), Zhen Yang (Yale University)

**关键词:** `Computation and Language` `Safty and Privacy` `Data-Centric Learning` `Anomaly Detection` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Tabular` `Benchmark`

本研究通过让14个当前主流语言模型检测240个伪造结果表格和120个真实结果表格，考察了语言模型作为科学论文核查工具的可靠性，其中每个伪造表格均被植入了某一已知类型的缺陷，而其余内容保持一致。模型能够正确识别70.8%的数字之间相互矛盾的项目，但对于每个单独数字都看似合理、而整张表格却呈现出独立实验中不应出现的可疑规律性（例如某一列等于另一列加上一个常数）的项目，检出率仅为5.4%；这类结构上自洽但系伪造的表格几乎被所有模型漏检。引入一份明确列出各类缺陷类型的核查清单后，此类项目的检出率仅提升至25.4%，并改变了模型在未能识别缺陷时的表述方式。当模型接受了含有派生行或派生列的伪造表格时，78%的情况下会断言不存在此类关系，且通常不提供任何支持性的比较依据；对于其所接受的真实表格，模型也约有83%的情况作出同样的断言。作者据此认为，语言模型给出的"无问题"结论并不能构成数据真实性的证据，并公开了测试项目、全部模型回答以及用于评分和核验每个标签的代码。

---

## 746. Understanding Hidden-State Structure for Latent Communication in Multi-Agent LLMs

**arXiv ID:** 2612.49102 | [PDF](https://arxiv.org/pdf/2612.49102v1)

**作者:** Weibo Li `[一作]` (Arizona State University), Xiyang Hu `[通讯]` (Arizona State University)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文研究了在多智能体大语言模型中，当智能体通过共享上下文进行交流时，其隐状态表征有何差异，以及被标注为"私有"的特征是否真正捕捉到了智能体特有的信息。作者考察了三个同模型智能体在GSM8K和MATH题目上的表现：各智能体先独立作答，随后分别在自己此前的答案、一个共享答案或全部三个答案的条件下再次作答。他们通过问题内离散度以及共享线性子空间之外的方差占比来比较最后一层、最后一个token的状态。结果表明，阅读全部三个答案会使各智能体的状态显著趋近，并大幅降低共享子空间之外的方差，这主要源于智能体之间共享了更多线性方向，但即使固定子空间维度，仍存在较小幅度的下降。值得注意的是，这种对齐并不需要更长的上下文或改变答案——一个长度相近的共享答案对状态的_aligning作用更强，且当所有最终答案本已一致时状态仍会收敛。关于被标注为私有的稀疏字典特征，作者发现这些特征并不一致地随对齐变化而改变，其结果依赖于初始化和阈值设定，且对三个智能体的影响几乎相同；在合成数据上，能够准确恢复真实因子的字典在绝对阈值下会将其中大多数错误标注为私有，而在相对规则下则能全部正确标注，这说明仅凭"私有"标签并不能证明某一特征承载了智能体特有的信息。

---

## 747. Boosting FP64 Linear Algebra on Intel Xeon with AMX via the Ozaki-II Scheme

**arXiv ID:** 2612.49098 | [PDF](https://arxiv.org/pdf/2612.49098v1)

**作者:** Huanyu Zhang `[一作]` `[通讯]` (University of Tokyo), Huanyu Zhang (University of Tokyo)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization`

在英特尔至强处理器上，稠密 FP64 线性代数运算传统上依赖 AVX-512；尽管 Sapphire Rapids 引入了英特尔高级矩阵扩展（AMX），其 INT8 矩阵乘法的吞吐率可达 FP64 的 64 倍，但 AMX 并不提供原生的 FP64 支持。为弥补这一空白，作者采用了 Ozaki-II 方案，将一个 FP64 乘积分解为 s 个在互素模数下精确的 INT8 乘积（AMX 可直接计算），再通过中国剩余定理恢复结果，在 s=16 时可获得理想的 4 倍加速。他们据此实现了 Intel-AMX-Ozaki-FP64，这是一个开源库，其核心是一个用汇编手工编写的核内融合循环：在 AMX 执行整数乘法的同时，由 AVX-512 单元完成 Barrett 模约减，中间结果保持为 INT8，并采用缓存感知的分块策略以提升局部性。在双路 64 核系统上、规模为 16k 时，实数 DGEMM 在 s=16 时达到 12.99 TFLOPS（为 oneMKL 的 3.21 倍），采用 2M 算法的复数 ZGEMM 在 s=18 时达到 22.86 TFLOPS（5.05 倍），在规模良好的输入上精度与 oneMKL 相当或更优。基于这些乘积构建的 LU 与 Cholesky 求解器在 64k 规模下以全精度分别维持 8.47 和 8.57 TFLOPS（分别为 oneMKL 的 3.75 倍和 3.09 倍）；当在良态系统上以 BF16 在 AMX 上进行分解、再用 FP64 迭代精化时，吞吐率提升至 23.97 和 31.55 TFLOPS（10.52 倍和 11.36 倍）。该库在取得上述性能提升的同时，所需工作区内存不足 oneMKL 的一半，而矩阵乘法则保持了至少 95% 的吞吐率。

---

## 748. Threat Protection Configuration for AI-Assisted Programming

**arXiv ID:** 2612.49152 | [PDF](https://arxiv.org/pdf/2612.49152v1)

**作者:** Chao Zhang `[一作]` (Cornell University), Abe Davis `[通讯]` (Cornell University)

**关键词:** `Human-Computer Interaction` `AI Code Assistant` `Safty and Privacy`

AI编程助手虽能降低编程工作量，但也可能导致过度依赖，使程序员绕过了本应由其投入的注意力、理解与判断，从而在快速完成任务的短期愿望与学习成长、软件质量等长期目标之间产生张力。教师、导师和团队负责人等其他利益相关者同样重视这些长期目标，却无法直接控制AI的使用方式。作者探究了这类利益相关者如何将自身关切表述为威胁模型，并借此配置AI编程助手以保护长期目标。通过一个包含问卷调查、共创设计工作坊和专家访谈的三阶段设计过程，他们提出了"威胁防护配置"（Threat Protection Configurations，TPCs）框架，将利益相关者定义的威胁模型与干预措施及响应机制连接起来。该设计过程识别出两类威胁：一是关于程序员应当保留或理解何种内容的知识性威胁，二是关于需要人类判断的软件属性的实现性威胁。这些发现被落实为一个用于编写和测试TPC的工具包，并通过一项有12名参与者参与的首次使用研究加以检验——参与者依据自身目标、既往问题、工作流程边界以及预期的规避策略构建威胁模型。结果表明，利益相关者能够利用TPC表达依情境而定的保护措施，但研究也揭示了在规避行为和隐私方面的部署挑战。

---

## 749. Designing Child-AI Relationships: Parents' Perspectives on AI Companions

**arXiv ID:** 2612.49151 | [PDF](https://arxiv.org/pdf/2612.49151v1)

**作者:** Lanjing Liu `[一作]` (Johns Hopkins University), Yaxing Yao `[通讯]` (Johns Hopkins University)

**关键词:** `Human-Computer Interaction` `Safty and Privacy`

随着人工智能伴侣日益进入儿童生活——在提供学习、情感、健康与陪伴支持的同时也引发了关于影响力、隐私和过度依赖的担忧——本研究考察了家长如何评价此类伴侣。研究者采用基于情境描述的问卷调查方式，对488名美国家长进行了调查，考察家长评价如何随儿童年龄段、伴侣外形以及记忆保留条件的不同而变化。结果显示，年幼儿童的家长比年长儿童的家长感知到更多的益处，同时也表达了更多的担忧。类人型伴侣引发了家长对影响力及关系边界的顾虑，而小狗型伴侣看似更为安全，却被认为不适合某些支持功能。在记忆条件方面，家长的总体评价未出现显著差异，但受访者的反应揭示出隐私顾虑与希望获得连贯、长期个性化互动之间的矛盾。家长还期望有明确的关系角色定位、围绕内容生成与记忆的安全保障机制，以及尊重儿童隐私的家长监督功能。基于此，作者强调了使功能设计与关系设计相协调、以支持恰当的儿童—人工智能关系的重要性。

---

## 750. Evaluating Compression Techniques for 3D Gaussian Splatting-based Immersive Scene Streaming over 5G/B5G Networks

**arXiv ID:** 2612.49141 | [PDF](https://arxiv.org/pdf/2612.49141v1)

**作者:** Jhojan Asdrubal Orozco Mompotes `[一作]` (Universidad del Cauca), Carlos Hernan Tobar Arteaga `[通讯]` (Universidad del Cauca)

**关键词:** `Artificial Intelligence` `Compression` `Computational Efficiency` `Gaussian Splatting` `Neural Radiance Field` `Point Cloud`

本文在基于free5GC的5G/B5G用户面平台上，评估了面向基于高斯表示的沉浸式三维场景流式传输的压缩感知传输策略，涵盖三维高斯泼溅（3D Gaussian Splatting）及其动态扩展形式。评估考虑了通过数据网络—UPF—gNB/无线接入网—用户设备路径的应用层HTTP传输，并将紧凑的模型级传输与展开的序列式传输进行对比——后者在传输前将动态场景重建为多个PLY文件——进而分析压缩程度、传输格式、用户面转发、GTP隧道封装、可用带宽以及并发访问对流化性能的影响。结果表明，传输格式是决定端到端性能的主导因素：紧凑的模型级表示和压缩的场景格式能够降低传输开销、缩短下载时间并减少播放中断，而展开的重建序列即使在带宽充足的条件下仍缺乏可扩展性。作者据此得出结论：要在5G/B5G网络上实现高效的沉浸式场景流化传输，需要采用压缩感知的传输机制，统筹考虑表示体积、内容组织方式以及用户面传输行为。

---

## 751. Exact Weighted Minimum Cut in Three Passes

**arXiv ID:** 2612.49093 | [PDF](https://arxiv.org/pdf/2612.49093v1)

**作者:** Bojun Liu `[一作]` (Shanghai Jiao Tong University), Shuaibo Yang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文提出了一种随机化的三遍（three-pass）半流式算法，用于在一般加权无向图中计算精确的全局最小割，其中输入以任意顺序的动态流形式给出带符号的整数边更新，且最终的边权为非负值。该算法以高概率仅使用 O̅(n) 比特空间、总时间 O̅(M+n) 以及多对数（polylogarithmic）的最坏情形更新时间，并同时输出最小割的值以及一个编码了全部最小割的紧凑仙人掌（cactus）表示。其方法分三遍进行：第一遍构造一个常数因子的割稀疏化器（cut sparsifier）和一个 O(log n)-树覆盖；第二遍计算所有基本割的权重，并通过路径交换论证与稀疏化器质量检验将每棵树归约为线性规模的候选列表；第三遍对该候选列表进行精确求值并完成仙人掌结构的恢复。作者还证明了相匹配的下界：任何随机化两遍算法若要输出一个最优划分需要 Ω(n^{3/2}) 比特，若要输出最优值则需要 Ω(n^{3/2}√(log n)) 比特，且这些下界在具有唯一最小割的简单连通插入流上即已成立。综合来看，这些结果表明，在半流式空间下，三遍对于求解精确的加权全局最小割而言既是必要的也是充分的。

---

## 752. Dispatch Early, Keep Reviewing: Persistent False Alarms in Drone Search and Rescue

**arXiv ID:** 2612.49120 | [PDF](https://arxiv.org/pdf/2612.49120v1)

**作者:** Nicholas Cheng `[一作]` `[通讯]` (Independent Researcher), Nicholas Cheng (Independent Researcher)

**关键词:** `Robotics` `Object Detection` `Anomaly Detection` `Optimization` `Robotic Intelligence` `Safty and Privacy` `Image`

本文研究基于无人机的搜救任务中持续虚警问题，即搜索无人机可能在多次观测中反复将同一非人员目标（如温度较高的树冠顶部）误判为人，从而使得"在达到设定检测次数后派出地面搜救队"这一规则把两个本应独立的决策混为一谈：是否派出搜救队，以及是否应由人工复核图像。作者将这两个决策分离开来，并利用在14个林地样区采集的公开热成像飞行数据加以分析，发现154个虚警目标中有10个产生了88次重复检测中的55次，表明检测次数可以对候选目标进行排序，却无法确认目标是否为人。理论分析表明，若虚警中有比例为w的目标其持续性等同于真人，则无论观测多少次，将目标为人的可能性提升的上限都不超过1/w（在其设定下约为14倍），而单次人工复核所承载的证据分量与之相当。随后，作者将这些经验发生率纳入成对搜索仿真，在600种仿真条件下设定了人员发现率、虚警密度和复核员错误率。结果显示，将提前派出、持续复核与队伍重新调度相结合的策略能在59%的搜索中找到目标人员，而等待所有复核结论的策略仅为48%；但这一提前派出策略在实际上无人失踪时也会浪费近四倍的搜救力量。作者指出，提前派出之所以有效，主要在于挽回被复核员错误否决的人员，而在实测的重复检测率下，取消复核环节所增加的时间代价介于零到16分钟之间。值得注意的是，当虚警占用了搜救队的时间时，等待全部复核结论同样迅速，前提是复核耗时较短且由独立的第二复核员检查被否决的结果，这就确立了一个边界条件：在该条件下，较为简单的策略 performance 相当。

---

## 753. Towards Generalizable and Explainable End-to-End Sensor Self-Calibration for Safer Vehicle Perception

**arXiv ID:** 2612.49116 | [PDF](https://arxiv.org/pdf/2612.49116v1)

**作者:** Arya Rachman `[一作]` (Friedrich-Alexander-Universität Erlangen-Nürnberg), André Kaup `[通讯]` (Friedrich-Alexander-Universität Erlangen-Nürnberg)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Explainability and Interpretability` `Pose Estimation` `Safty and Privacy` `Transformer` `Contrastive Learning` `Image` `Multimodality` `Point Cloud`

车辆感知传感器需要精确标定以实现多模态传感器融合，但车辆在运行过程中受到的机械位移、振动和温度变化会使标定精度退化，因此需要 Natural 驾驶条件下的持续自标定。虽然当前最先进的方法多依赖深度学习，但其训练域会限制泛化能力，而在车辆的运行设计域内对这类黑箱算法的风险进行建模仍是一个开放问题。作者提出 CaLiCaNet-T，一种端到端的相机-激光雷达自标定网络，利用孪生视觉 Transformer 与跨模态注意力联合估计内参和外参修正量，并在标定精度之外将可解释性作为设计目标，通过显式监督相机-激光雷达图像块对应关系来实现。在涵盖 KITTI、Waymo 和 nuScenes 的 12,469 个验证窗口上，该方法取得的平均绝对误差为 0.169° 和每轴 1.15 cm，激光雷达平均重投影误差为 20.99 像素，焦距与主点的平均内参误差为 0.64%；与在相同样本量下按数据集分别训练的网络相比，联合训练的网络将平均旋转误差降低 7.6% 至 35.0%，平均平移误差降低 12.8% 至 31.1%。一致性细化在六个未见传感器配置的 Waymo 片段上将偏航误差从 0.472° 降至 0.228°；在 PandaSet 上，零样本标定实现 0.886° 的亚度级旋转精度，经十个轮次微调后提升至 0.088° 和每轴 1.49 cm。对于仅外参标定，该方法在 KITTI 和 nuScenes 上取得比 BEVCalib 更低的重投影误差，事后归因分析还揭示了哪些相机-激光雷达区域对单次标定预测作出贡献。

---

## 754. Meta-Rubrics: Learning to Discover Rubrics at Deployment for Efficient Task Adaptation

**arXiv ID:** 2612.49083 | [PDF](https://arxiv.org/pdf/2612.49083v1)

**作者:** Anikait Singh `[一作]` (Meta Superintelligence Labs), Rémi Munos `[通讯]` (Meta Superintelligence Labs)

**关键词:** `Machine Learning` `Meta Learning` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Prompt Engineering` `Text`

部署在开放式环境中的大语言模型智能体面临这样一个挑战：在没有任务专用评估器的情况下适应目标描述不完整的任务，而在数学、代码等可验证领域中促成成功的"验证—生成差距"在此类设定下无法被假定成立。作者提出的问题是：智能体能否在部署阶段，通过有限的环境交互来构建或扩大这种差距，并利用它来实现策略适应。他们提出了 Meta-Rubrics 框架，该框架被形式化为一个奖励发现问题：由一个评分准则（rubric）生成器推断出任务专用的评估标准并以自然语言评分准则的形式表达，再由一个大语言模型评审器将这些标准应用于候选轨迹，生成标量分数和准则层面的反馈；两个组件通过基于分支式 rollout 的强化学习进行联合优化，使诱导出的分数能够在留出轨迹上还原出与真实奖励一致的排序。在部署阶段，推断出的奖励既可以对候选响应进行排序，也可以为轻量级策略优化提供信号。作者在 Human-LM 的用户模拟场景，以及在固定微调预算下为某一未见任务筛选训练数据的场景中评估了 Meta-Rubrics，结果表明在这两种设定下，Meta-Rubrics 均优于最好的非"神谕"（non-oracle）适应方法，包括上下文学习、进化搜索以及基于评分准则的微调等基线方法。

---

