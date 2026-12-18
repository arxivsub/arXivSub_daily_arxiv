# arXiv Daily Summary

![Last Commit](https://img.shields.io/github/last-commit/arxivsub/arXivSub_daily_arxiv?label=Updated)
![Arxiv](https://img.shields.io/badge/arXiv-Papers-B31B1B.svg)
![Python](https://img.shields.io/badge/Powered%20By-Python-3776AB?logo=python&logoColor=white)
![Views](https://komarev.com/ghpvc/?username=arxivsub&repo=arXivSub_daily_arxiv&label=Views&color=brightgreen&style=flat)
![License](https://img.shields.io/badge/license-MIT-green)

> 最后更新时间: 2026-12-18 | 今日论文总数: 968

> 更多内容请访问 [arXivSub](https://arxivsub.comfyai.app/)

---

## 1. CWAGraph: Retrieving What Was Never Explicitly Identified in Graph-Based RAG

**arXiv ID:** 2612.27273 | [PDF](https://arxiv.org/pdf/2612.27273v1)

**作者:** Zhitao Yin `[一作]` (Fudan University), Deqing Yang `[通讯]` (Fudan University)

**通讯引用:** 2565 | [OpenAlex ID](https://openalex.org/A5046589466)

**关键词:** `Computation and Language` `Retrieval` `Graph Neural Network` `Retrieval-Augmented Generation` `Text` `Graph` `Benchmark`

本文针对现有基于图的检索增强生成（RAG）方法在开放世界假设（OWA）下表示图事实的局限性展开研究——在OWA中，缺失的边意味着"未知"而非"假"，这对于技术手册、规章制度等封闭语料而言存在问题，因为此类语料包含有范围界定的陈述，即局部完备性陈述（LCS），例如"所有X，除Y之外"或"仅Y"这类规则，它们适用于范围内每一个未被提及的实体，而OWA图无法完整刻画此类规则。为克服这一问题，作者提出了CWAGraph，一个基于图的RAG框架，其引入了封闭世界假设（CWA）层，用于识别哪些实体受每条LCS管辖，并使相应的封闭世界证据可被检索，从而提升需要LCS消解的问答任务效果。作者还构建了一个新的问答基准SetQA，包含493个涉及LCS的问答实例，覆盖两个源领域和三个难度等级，旨在评估RAG系统在LCS消解上的能力。在SetQA上的实验表明，CWAGraph始终优于基于分块和基于图的RAG基线方法。

---

## 2. Reliable Activation Steering under Sampling

**arXiv ID:** 2612.27282 | [PDF](https://arxiv.org/pdf/2612.27282v1)

**作者:** Kristiyan Sakalyan `[一作]` (Helmholtz Munich), Leo Schwinn `[通讯]` (Helmholtz Munich)

**通讯引用:** 1403 | [OpenAlex ID](https://openalex.org/A5028233502)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

激活引导（activation steering）是一种无需修改模型权重即可控制语言模型行为的轻量方法，但已有工作通常从静态数据中推导引导干预，并且仅对每个提示评估单次响应，这可能掩盖在部署规模下变得显著的尾部风险。作者评估了六种现有的引导方法，发现它们在重复采样下并不可靠：随着引导强度的增加，自由形式回答的质量下降，却仍无法消除失败情形。为解决这一问题，他们提出在采样响应上运用强化学习，联合优化一个引导方向以及一个小型多层感知机（MLP），该感知机在每个词元处调节引导强度，同时保持模型在良性输入上的原有行为。与最可靠的已有方法相比，该方法在MASK上将同一提示的八个独立采样响应全部成功的概率从30.1%提升至85.6%（拒绝移除任务），从64.8%提升至81.0%（诚实性任务）。这些发现凸显了通过重复采样评估引导方法以揭示尾部风险的重要性，以及从引导所诱导的响应分布中学习干预手段以提升可靠性的必要性。

---

## 3. From Perception to Function: The Proximity of Robotic Social Emotion Expressions to Humans

**arXiv ID:** 2612.27274 | [PDF](https://arxiv.org/pdf/2612.27274v1)

**作者:** Xiang Ma `[一作]` (Beijing Normal University), Chao Liu `[通讯]` (Beijing Normal University)

**通讯引用:** 23750 | [OpenAlex ID](https://openalex.org/A5081171071)

**关键词:** `Human-Computer Interaction` `Robotic Intelligence` `Classification` `Recognition` `Generation` `Data-Centric Learning` `Video` `Multimodality` `Benchmark`

机器人社交情绪表达被视为实现有意义的人机交互的关键要素，但其生成与评估仍然充满挑战。以往研究主要聚焦于面部模态以及与人类情感的表层相似性，而忽视了身体动态特征及社交功能性评估。在三项研究中，作者将面部表情与身体动作相结合，构建了一个包含机器人和人类社交情绪表达的新型视频数据库，并系统考察了其感知可识别性与功能性效应。结果表明，机器人社交情绪在感知层面具有与人类表达相当的识别度，并能在基于信任的交互任务中引发类似人类的行为反应，然而参与者对机器人报告了较低的内隐信任水平，提示尽管功能上存在等效性，社会认知偏差依然存在。这些发现支持从双重视角审视机器人社交情绪表达，强调了多模态生成对于自然化表达表现力的重要性，以及社交功能性作为关键评估标准的意义；作者认为，整合感知标准与功能性标准或有助于弥合人类与人工智能体之间的情感鸿沟。

---

## 4. Toward Wireless Foundation Models: Architecture, Training Pipeline, and Case Study

**arXiv ID:** 2612.27269 | [PDF](https://arxiv.org/pdf/2612.27269v1)

**作者:** Feibo Jiang `[一作]` (Hunan Normal University), Jiangzhou Wang `[通讯]` (Southeast University)

**通讯引用:** 21226 | [OpenAlex ID](https://openalex.org/A5029002143)

**关键词:** `Networking and Internet Architecture` `Representation Learning` `Domain Adaptation` `Data-Centric Learning` `Optimization` `Transformer` `Supervised Fine-Tuning` `Multimodality`

为应对面向6G网络构建无线基础模型（WFMs）过程中所面临的数据模态异构性、任务建模多样化以及跨场景适配等挑战，本文提出了一个涵盖架构设计、训练流程与验证方法的综合设计框架。该框架由四个关键组成部分构成：一是协同数据引擎，将真实世界数据与合成数据等多源异构数据进行统一预处理，以实现数据一致性、质量控制与元数据组织；二是多模态编码器与融合模块，将多样化输入映射至统一的共享表征空间，从而实现跨模态信息交互；三是共享骨干网络与多任务输出头，同时支持通用特征建模与多任务学习；四是多阶段训练流程，依次执行预训练、微调与对齐，以引导模型逐步实现通用无线表征学习、任务能力构建与动态环境校准。作者以一体化感知与通信（ISAC）基础模型为案例进行了实验验证，结果表明所提框架具有有效性与鲁棒性。

---

## 5. Reflect and Retrieve: Multimodal Agentic Retrieval with Reflection and Query Agents for Document Search

**arXiv ID:** 2612.27276 | [PDF](https://arxiv.org/pdf/2612.27276v1)

**作者:** Tryambak Gangopadhyay `[一作]` (Amazon Web Services), Rinne Han `[通讯]` (Amazon Web Services)

**关键词:** `Information Retrieval` `Retrieval` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文关注视觉丰富文档中相关页面检索的难题——关键证据往往位于图表和插图而非正文之中——并指出对固定索引进行单次查询会遗漏视觉元素中的内容，而对同一批候选结果重新排序也无法找回从未被检索到的页面。作者提出 Reflect and Retrieve（反思与检索）这一智能体式检索方法：由一个反思智能体（Reflection Agent）利用多模态大语言模型对初次检索得到的页面图像进行视觉推理，判断证据是否充分，并在仍存在信息缺口时触发编排器发起有针对性的后续检索。在 MMDocIR 和 ViDoRe V3 两个基准上的评估显示，反思智能体是唯一在所测试的全部推理模型上、于两个基准中均优于单步检索的配置，在 MMDocIR 上将 Recall@N 从 0.628 提升至 0.663，在 ViDoRe V3 上从 0.566 提升至 0.644，收益源于找回了初次检索中缺失的相关页面。作者进一步观察到一个明确的设计优先级：应首先为检索工具选择最优的嵌入方法，在此之后，反思智能体比查询分解智能体带来更大价值，从而将视觉反思定位为文档检索的关键组件。

---

## 6. Machine-Checked Triple Correctness of Scientific Simulations

**arXiv ID:** 2612.27284 | [PDF](https://arxiv.org/pdf/2612.27284v1)

**作者:** Xinrun Wang `[一作]` (Singapore Management University), Chang Yang `[通讯]` (Hong Kong Polytechnic University)

**通讯引用:** 1661 | [OpenAlex ID](https://openalex.org/A5053173819)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Physics Related` `Benchmark`

本文提出了一个称为"机器检验三重正确性"（machine-checked triple correctness）的科学模拟框架：其中数学正确性与软件正确性通过机器检验证明加以确立，而物理正确性则在预先冻结的协议与数据下依据观测进行检验，且比较过程本身亦由机器重新计算。该方法被称为"检验检验器，而非检验求解器"（verify the checker, not the solver），其思想源自可认证算法与证明检查：不可信的求解器输出证书，由可靠的 Lean 程序在精确算术下重新验证；作者并将该方法扩展到接近生产规模的非线性自洽材料科学问题。在"硅内计算形式化"（Formal-in-Silico）实现中，836 项记录断言中有 659 项获得机器证明，其中 303 项已验证到实际执行的代码层面。对于硅，在预注册设置下，离散化 Kohn-Sham LDA 模型的带隙在整个布里渊区上被界定为 [0.4146, 0.4856] eV，比实验值低 0.741–0.847 eV，表明该偏差中不含任何代数误差、舍入误差或软件错误。在冻结协议下针对已认证离散问题进行测试时，ABINIT、Quantum ESPRESSO 与 DFTK 在默认或教程设置下，于全部 33 次产生数值结果的运行中均落在认证区间之外，其中 29 次失败是无声发生的；在平移后的网格上，Quantum ESPRESSO 求解的是另一个离散问题，其带隙比认证值高出约 20 meV。在 CALPHAD 热力学评估领域，47 个可比较的二元数据库文件中有 21 个所定义的模型无法复现其自身已发表表格中至少一个不变反应（超出其印刷位数），其中多数此类不一致低于 1 K，最大者达 7.5 K；此外，在 63 个案例中的 21 个案例里，pycalphad 在默认设置下返回的平衡态被证明并非所定义模型的全局平衡态。

---

## 7. Amortizing Both Levels of Hierarchical JEPA Planning with Learned Macro-Action Proposals and Action Decoders

**arXiv ID:** 2612.27272 | [PDF](https://arxiv.org/pdf/2612.27272v1)

**作者:** Junjie Li `[一作]` (Shanghai Jiao Tong University), Jie Li `[通讯]` (Shanghai Jiao Tong University)

**通讯引用:** 30474 | [OpenAlex ID](https://openalex.org/A5100428255)

**关键词:** `Robotics` `Optimization` `Computational Efficiency` `Representation Learning` `Robotic Intelligence` `Reinforcement Learning` `World Model` `Sequential`

两级H-JEPA（Zhang等，2026）为每一层级分别学习一个独立的潜空间，并通过自顶向下的基于梯度的MPC进行规划，但在两个层级上都进行迭代梯度搜索速度很慢（在H200 GPU上，Push-T的s42任务耗时25秒/任务，其中68%的时间花在层级2的搜索上），并且可能利用世界模型的误差。文献中已有的分层摊销方法仅在共享潜空间模型上替换了上层子目标生成，而保留了下层的梯度搜索，且此前既没有在H-JEPA上测试过低层动作解码器，也没有测试过双层摊销。本工作使用两个残差MLP，在训练集上离线训练（无需与环境交互），对冻结的两级H-JEPA模型的两个层级进行摊销：一个上层提议网络（约1010万参数），将起始/目标的层级2潜变量与时域映射为32个宏动作计划，并以规划器精确的层级2代价进行评分，且不需要任何梯度步；一个下层动作解码器（约950万参数），将层级1/2潜变量、子目标和宏动作映射为16个基元动作计划，并以精确的层级1代价进行评分。两个组件均通过基于规划器代价的松弛胜者全取（relaxed winner-take-all）目标结合模仿学习进行训练，在单张H200 GPU上每个模型训练需1.1–2.5小时（含缓存构建）。在初步结果中，对12个重训练模型中的6个在Push-T、FourRoom、Cube和AntMaze上进行了300个配对官方回合的闭环评估，提议网络+解码器的组合方法达到73.0%的合并成功率，而已发布的梯度规划器为52.7%（提升20.3个百分点，95%置信区间[+13.6, +26.7]），仅用解码器的方法为56.7%（提升16.3个百分点，95%置信区间[+9.7, +22.7]）。在另外400个Push-T任务（种子42、43）上，该方法达到54.8%，而梯度规划器为41.8%（提升13.0个百分点，95%置信区间[+7.0, +18.9]），同时在Push-T、FourRoom、AntMaze和Cube上分别快了17.7倍、16.3倍、15.1倍和2.9倍。

---

## 8. Gx: Prefix-Coded Floating-Point Words with a Fitted Per-Tensor Precision Allocation

**arXiv ID:** 2612.27294 | [PDF](https://arxiv.org/pdf/2612.27294v1)

**作者:** John C. Howell `[一作]` `[通讯]`, John C. Howell

**关键词:** `Hardware Architecture` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Physics Related`

本文提出了 Gx——一族定宽数值格式，其中基于张量各 binade（同量级区间）的规范前缀码决定了每个 binade 分配多少个尾数位。一个 W 位的 G 字由一个符号位、一个标识 binade e 的码字以及 L_e 个尾数位组成，任何满足 Kraft 不等式的分配都是合法的；IEEE 754 网格和 posit 网格只是其中的特例分配，而 fp4、fp8、fp16 和 bf16 都能以逐位相同的方式转换为同宽度的 G 字。就最小二乘舍入误差而言，最优分配遵循 binade 层级上的三分之一幂点密度形式。作者提供了仅用整数运算的 GPU 解码内核，并在 4 至 256 位的范围内对 Gx 进行了评估。其主要的实用结果是：以计算格式一半位宽的 G 字保存模型，可使解码峰值内存减少 47–49%，同时误差小于同位宽的 IEEE 字。具体而言，用于 fp64 模型的 G32 字能以 fp64 字的速度将 fp64 logits 的 KL 散度保持在 5.8×10⁻¹⁶（相比之下 fp32 字为 1.1×10⁻¹³），而用于 fp32 模型的 G16 字的 KL 比 fp16 低 2.7–4.1 倍，但比 bf16 和 fp16 慢 14–31%。G32 还可替代 fp64 作为轨道积分、共轭梯度（相对残差约 1e-5）和 AdamW 训练的存储状态。在合成数据上，拟合得到的 G 字在正态数据上比同宽度最优 IEEE 格式多出 1.9–15.9 位的中位精度，而在宽对数正态数据上 posit 则好 0.6–0.8 位。对于 8 位的大语言模型，按行缩放的 G8 取得了最低的可测 KL（在 Qwen2.5-0.5B 上为 0.0030，而 int8 为 0.0049、fp8 E4M3 为 0.0099，均按行计算），不过在 4 位时各格式在噪声范围内相当。所有结果均来自单一 GPU 型号（NVIDIA A2）上的小模型，且大多只使用一个随机种子。

---

## 9. MoWorld-1.5: A Reconstruction-Native World Model for Navigable 3D Worlds

**arXiv ID:** 2612.27264 | [PDF](https://arxiv.org/pdf/2612.27264v1)

**作者:** Qi Zhu `[一作]` (Moxin Technology), Tianrun Chen `[通讯]` (Moxin Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Depth Estimation` `Representation Learning` `World Model` `Gaussian Splatting` `Vision Language Model` `Image` `Video` `Multimodality`

本文探讨了从有限观测构建可交互、可用于仿真的三维世界这一挑战，指出当前以视频生成为核心的方法在空间一致性、几何保真度和推理成本方面存在局限。作者提出 MoWorld-1.5，一种以重建为原生基础的世界模型，将生成式观测扩展与显式三维重建相统一，从而产生持久、可导航、可渲染的空间表示，而非瞬时的视频帧。该系统通过多阶段流水线运行：MoPano-360 执行世界先验初始化，以提升全景图保真度和物体丰富度，为初始三维场景结构奠定基础；MoLM 完成世界语义解读，为世界赋予语义理解与推理能力；MoNav 规划探索性的世界导航；在世界生成阶段，升级后的几何记忆机制显式地强制实现跨视角空间一致性，以扩展至未被观测的区域；最后，MoSpace 执行世界重建，将观测提升为三维高斯泼溅（3D Gaussian Splatting）表示并进行离群点校正，支持实时渲染。作者报告称，在多个基准上的大量实验表明，MoWorld-1.5 在取得优异性能的同时，部署成本低于开源和商业方法，但摘要未给出具体的定量比较，也未详述所使用的具体基准。

---

## 10. Affordance-Based Landing on a Moving Platform Using Optic Flow

**arXiv ID:** 2612.27256 | [PDF](https://arxiv.org/pdf/2612.27256v1)

**作者:** Felipe Farah Affonso Alves `[一作]` (Ecole des Ponts ParisTech), Julien Serres `[通讯]` (Aix Marseille University)

**关键词:** `Human-Computer Interaction` `Autonomous Driving` `Robotic Intelligence` `Optimization` `Optical Flow` `Image` `Video`

本文研究了利用单目视觉实现无人机（UAV）在运动平台上着舰/着陆的难题，飞行器在此过程中既要控制自身的下降过程，又需判断所观测到的平台运动能否被安全跟踪。作者提出了 BeeDeckLander——一种基于可供性（affordance）的着陆策略，其以光流作为环境信息的主要来源。该方法将稳定性边界与抗扰动需求相结合，构建了一个随高度变化的可行增益区域，其中包含一项考虑非零指令散度的横向稳定性边界；该区域在起落架高度处的非空性构成了终端可行性判据，并辅以一项与高度无关的飞行器—平台同步视觉失配条件。BeeDeckLander 在正式进入下降前，会在一个试探阶段在线评估上述两项条件，随后在估计出的可行区域内调度其控制增益。在 144 次仿真运行中，该"执行/放弃"门控选择性地拒绝了部分条件，与不启用该门控时执行相同机动的情形相比，被拒绝条件对应的触地速度更大且更为分散，表明基于可供性的可行性检查有助于滤除不安全的着陆场景。

---

## 11. A probability-anchored method for second-stage adjudication of suspected duplicate reports in pharmacovigilance: algorithm development and validation

**arXiv ID:** 2612.27260 | [PDF](https://arxiv.org/pdf/2612.27260v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Data-Centric Learning` `Large Language Model` `Text` `Tabular` `Biomedical Data` `Electronic Health Records`

药物警戒中的重复不良事件报告可能扭曲统计分析并妨碍人工审核，而重复筛查环节的计算限制使假阳性与漏检重复均未能解决。本研究评估一种以概率为锚定、具有上下文敏感性的第二阶段裁定方法 vigiTwin 能否在重复筛查之后提高精确度，以及其对召回率产生何种影响。vigiTwin 利用结构化报告数据、数据库上下文频率以及可选的大语言模型对人口学信息和来源上下文信息的抽取，随后进行确定性分类，先评估非独立性，再判定是否为同一病例。在 VigiBase（世界卫生组织全球不良事件报告数据库）中，经裁定后观察到的精确度由 78%（39/50；95% CI 65–87%）提升至 90%（36/40；77–96%），排除了 11 个名义假阳性中的 7 个，同时保留了 39 个名义真阳性中的 36 个；值得注意的是，这 7 个名义错误中有 6 个的参考标签可能有误，另有 1 个确实存在歧义，而该组中经审核的正确分类均未发现明显的参考标签问题。端到端召回率在 FDA Gold 中保持不变（52%），在 FDA Silver 中保持不变（39%），在 MHRA 中由 47% 略降至 45%；当应用于全部参考配对时，vigiTwin 在这三个集合中分别识别出 69%、70% 和 74% 的重复；在抽样的 17 个 vigiTwin 假阴性中，10 个在 VigiBase 中确实存在歧义，4 个可能被错误标注。作者认为，第二阶段裁定提高了精确度，同时保留了 92% 的名义真阳性，并提示将 vigiTwin 与更灵敏的筛查方法结合可能改善端到端召回率。

---

## 12. In STeP: Speculative Tensor Parallelism for Concurrent Heterogeneous Inference of LLMs

**arXiv ID:** 2612.27245 | [PDF](https://arxiv.org/pdf/2612.27245v1)

**作者:** Viren Luke Radhakrishnan `[一作]` (Advanced Micro Devices), Prakash Raghavendra `[通讯]` (Advanced Micro Devices)

**通讯引用:** 205 | [OpenAlex ID](https://openalex.org/A5036865222)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

本研究关注在商用工作站或单GPU云环境中运行稠密、开放权重大语言模型（约240亿参数及以上）时所面临的挑战：当模型规模超出可用GPU显存时，只能依赖卸载（offloading）方法，导致吞吐量受限而CPU算力被闲置。作者指出，现有的CPU-GPU异构推测解码方法存在一种"异构性差距"：CPU与GPU无法并发执行、草稿模型使用独立权重而非验证模型的子网络、且显存占用无法扩展以填满可用预算。他们观察到，通道显著性方法会对Transformer前馈网络（FFN）的通道施加一种排序，使得top-k前缀能够高度近似完整输出，且随着k减小性能平滑退化；在此基础上，他们提出了投机张量并行（Speculative Tensor Parallelism，STeP）——一种无需训练的自我推测方法，它从验证模型中提取一个子网络作为驻留GPU的草稿模型，将剩余部分放置于CPU，通过CPU-GPU并发计算进行验证，并可证明地保持验证模型的采样分布不变。在参数量从240亿到1230亿的稠密模型、32GB至192GB的GPU显存预算以及五个基准测试上，STeP在贪婪解码下最高比SpecExec和SubSpec快1.6倍，在采样温度为0.6时最高快2.2倍，优于单独使用张量并行或推测解码，能够最大化利用可用显存，并弥合了上述异构性差距。

---

## 13. Fuzzy Join of Data with Shared Features

**arXiv ID:** 2612.27291 | [PDF](https://arxiv.org/pdf/2612.27291v1)

**作者:** Donghui Yan `[一作]` (University of Massachusetts Dartmouth), Hongyu Zhao `[通讯]` (Yale University)

**通讯引用:** 64106 | [OpenAlex ID](https://openalex.org/A5074828414)

**关键词:** `Databases` `Classification` `Data-Centric Learning` `Tabular` `Benchmark`

本文研究了如何利用与主数据集共享特征的辅助数据来提升分类性能的问题。作者提出了一种称为"模糊连接"（fuzzy join）的算法，其灵感来源于关系数据库中的连接操作，该算法能够沿辅助数据中存在而原始数据集中不存在的特征提取信息。与传统的数据库连接不同，模糊连接可以扩展到非索引键列，并允许来自不同数据集的行之间进行非精确匹配，从而使其在真实世界的数据集成场景中更加灵活。在合成数据和基准数据上进行的、难度各异的实验表明，模糊连接是可行的，并且有望帮助提升分类性能。作者还提供了理论见解，以解释该方法在实证上的成功。

---

## 14. ToolAssist: An Edge-First Function Calling Framework for Large Language Models with Adaptive Cloud Collaboration

**arXiv ID:** 2612.27281 | [PDF](https://arxiv.org/pdf/2612.27281v1)

**作者:** Varatheepan Paramanayakam `[一作]` (Southern Illinois University), Iraklis Anagnostopoulos `[通讯]` (Southern Illinois University)

**通讯引用:** 2171 | [OpenAlex ID](https://openalex.org/A5052217926)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

在边缘设备上部署基于大语言模型的智能体函数调用系统面临挑战：本地小模型往往准确率偏低，而云端方案则带来高成本与高延迟。现有方法或改进工具选择，或依赖云端辅助，均将执行过程视为静态，忽略了查询结构与模型能力的变化。为此，本文提出 ToolAssist，一种面向边缘优先函数调用的自适应运行时系统，它显式建模执行结构，并在本地执行与云端辅助执行之间进行动态决策。该框架将工具序列预测与能力感知决策机制相结合，用于估计某一查询能否在边缘端被可靠处理，同时通过持续更新过程依据运行时反馈修正这些估计，形成闭环设计，以适应查询分布和模型行为的变化。在 BFCL-v2 和 GeoEngine 上基于 Jetson AGX Orin 的评估表明，ToolAssist 将成功率最高提升 22%，正确率提升 5%，执行时间缩短 27%，成本相比纯云端方案最多降低 9.4 倍，表明自适应执行而非静态编排是在资源受限的边缘平台上实现高效可靠函数调用的关键。

---

## 15. KAN-WiFi: Benchmarking Kolmogorov-Arnold Networks for Wi-Fi CSI-Based Human Activity Recognition

**arXiv ID:** 2612.27242 | [PDF](https://arxiv.org/pdf/2612.27242v1)

**作者:** Thai Duy Quy `[一作]` (Dalat University), Ervin Yohannes `[通讯]` (State University of Surabaya)

**关键词:** `Human-Computer Interaction` `Classification` `Recognition` `Benchmark` `Convolutional Neural Network` `Recurrent Neural Network` `Time Series` `Sequential`

本文针对基于Wi-Fi信道状态信息（CSI）的人体活动识别中缺乏对Kolmogorov-Arnold网络（KAN）系统性评估这一问题，提出了KANWiFi基准：在统一训练流程下，使用三种数据集——MultiEnv（三种环境）、StanWiFi以及作者自建的MINE实验室数据集——的CSI幅度数据，对十种采用不同基函数的KAN变体进行评估，并与小型多层感知机（MLP）、参数量匹配的MLP、一维卷积神经网络（1D CNN）和双向长短期记忆网络（BiLSTM）进行对比。在同一环境内，所有KAN变体在MultiEnv上均优于小型MLP，但在MINE实验室数据集上小型MLP超过了其中六种KAN，而在StanWiFi上采用随机窗口级划分时准确率接近饱和（约100%），致使各模型无法区分。参数量匹配的MLP性能处于KAN的性能区间之内，1D CNN在每个数据集上都是准确率最高的模型，且领先KAN之间的差异落在单次划分的不确定性范围内；受控消融实验进一步表明，决定排名高低的不仅是基函数的选择，还包括归一化与残差设计。在评估协议方面，按录制会话划分消除了StanWiFi的饱和现象并使KAN准确率下降若干个百分点，而在MINE实验室数据集上，实测的窗口重叠并未转化为可测量的准确率提升；在MultiEnv的跨环境测试中，即使采用无标签目标环境归一化，所有KAN的准确率仍低于多数类基线。代码与评估协议已公开发布。

---

## 16. AEGIS: Adaptive, Evidence-Grounded Interactive Search for Video Moment Retrieval

**arXiv ID:** 2612.27271 | [PDF](https://arxiv.org/pdf/2612.27271v1)

**作者:** Long Minh Vo `[一作]` (RMIT University Vietnam), Thi-Tuyet-Trang Chau `[通讯]` (RMIT University Vietnam)

**关键词:** `Information Retrieval` `Retrieval` `Representation Learning` `Transformer` `Vision Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Video` `Text` `Multimodality`

AEGIS（自适应证据锚定的交互式检索，Adaptive Evidence-Grounded Interactive Search）是一个交互式视频检索系统，专为在错误提交将受到惩罚的条件下进行限时候选检索而设计，面向视频检索挑战赛（VBS 2027）开发。该系统将腾讯 WeMM-Embedding-4B 与 Qdrant HNSW 索引以及加权倒数排名融合相结合，并提供实体感知的对话式查询细化、带弃答机制的并行视觉问答，以及视频内时间轴浏览器。其工作流程保留来源与帧身份信息，并将答案链接到所提供的帧证据；不过，当证据不可用或输出无效时会触发弃答，而非保证事实正确性。来自 1,000 条查询的 V3C 测试集的归档输出提供了一定的检索记录，但并不构成端到端的视觉问答测量结果或官方 DRES 分数，且索引文本重叠以及编码器与索引身份未经核实，限制了对这些结果的解释。补充规范可在项目页面上查阅，公开代码发布将另行公布。

---

## 17. 3D Obstacle Aware Mobile Integrated Access and Backhaul Deployment for Seaports with OAI Calibration

**arXiv ID:** 2612.27268 | [PDF](https://arxiv.org/pdf/2612.27268v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Networking and Internet Architecture` `Optimization`

港口等工业环境由于障碍物密集、传播损伤严重，使传统固定基站部署的有效性受到很大限制，给无线通信带来严峻挑战。本工作研究了地面移动集成接入与回传（MIAB）节点作为增强多障碍环境下连接性的灵活方案，提出了一个三维障碍物感知优化框架，联合确定MIAB部署位置、用户关联和无线资源分配。该问题被建模为混合整数非线性优化模型，并采用遗传算法求解，同时借助OpenAirInterface实验平台实现真实的物理层建模与协议开销校准。结果表明，在基础设施稀疏且障碍物密集的场景中，MIAB部署可将用户容量提升最高达350%。通过对轮询（Round Robin）调度器与加权轮询（Weighted Round Robin）调度器的对比分析，凸显了自适应回传资源分配的重要性，后者改善了对专业工业团队的服务交付质量。研究结果为未来6G赋能环境下的低成本、自主化、场景感知型网络部署策略提供了实用启示。

---

## 18. Prospector: Synthesizing Log Alerting Rules with LLMs

**arXiv ID:** 2612.27255 | [PDF](https://arxiv.org/pdf/2612.27255v1)

**作者:** Yajie Zhou `[一作]` (University of Maryland), Ryan Beckett `[通讯]` (Microsoft Research)

**关键词:** `Networking and Internet Architecture` `Anomaly Detection` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Sequential`

Microsoft Azure 的物理网络基础设施每天产生超过 700 亿条日志，其中蕴含着可用于检测、预测和预防服务级故障的潜在信号，但实现检测自动化十分困难，因为日志本质上是非结构化的，且每条消息背后的意图对于识别真实问题至关重要。为解决这一问题，本文提出了 PROSPECTOR——一个利用大语言模型从日志中自动合成告警规则的系统，其采用将语义推理与高速执行相分离的解耦架构：离线无监督学习阶段使用大语言模型将日志提炼为模板，并从有界的规则分类体系中提出具体的规则参数；执行阶段则将这些规则编译并运行为经过优化的流式查询，从而避免了逐条日志进行大模型推理的开销与延迟。在 BGL 数据集上，PROSPECTOR 在运维人员关注的指标上较无监督基线方法提升超过 85%。在生产环境部署中，该系统能够以每天低于 25 美元的成本识别出新型资源泄漏和配置回退问题。

---

## 19. From Functional Superfluity to Social Dispensability: On the Bounded Authority of Technical Success

**arXiv ID:** 2612.27270 | [PDF](https://arxiv.org/pdf/2612.27270v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society` `Safty and Privacy` `Explainability and Interpretability` `Large Language Model` `Text`

本文探讨的问题是：一个AI系统能否满足某一机构的绩效标准，是否即可确定它有权取消某个由人占据的位置，作者对此的回答是否定的。作者区分了功能性多余（即某一贡献对于所选定的目标而言并非必需）与社会可废弃性（即某一机构不再认为某个由人占据的位置是必要的），并提出了一种"电车—阿伦特—生成式AI"构造，作为单一机制来解释：一个针对受限问题而有效的、以目的为界限的标准，如何获得一种制度性力量，用以裁定谁的贡献才算数；与此同时，生成式AI提供了在不依赖以往产生此类输出的实践的情况下获得符合标准的输出的手段。通过这一机制，本文解释了生产性判断如何成为机构对参与施加权力的依据，并主张技术上的成功由此成为一个伦理对象：它可赋予机构实践性的力量，却不赋予其造成损失的权威。作者认为，绩效证据具有六种各以其特定理由为依据的作用，但无法解决超出其根据之外的理由；并且，只有当每一个承担支撑作用的理由都已在支配性规范之下被识别并依据有根据的理由加以解决、由此产生的辩护能够支持该行为、且所有适用于权威、程序与可行替代方案的要求均已得到满足时，由AI促成的排除才在伦理上得到正当化；否则，这种排除便通过权力的不正当行使而使人受到损害。最后，本文引入"成形性"（formedness）这一概念——它以时间性整合、实践性方向和关系性实在来界定——以识别当由人占据的位置被取消时究竟失去了什么，并指出事后的补救安排或许能够履行补偿性义务，却无法恢复一个在历史上不可重复的机会。

---

## 20. Monthly Rainfall Forecasting Using Dynamic Bootstrap-Weighted Ensemble of Extreme Learning Machines with Mean Generating Function and Principal Component Analysis

**arXiv ID:** 2612.27266 | [PDF](https://arxiv.org/pdf/2612.27266v1)

**作者:** Jiansheng Wu `[一作]` (Guangxi Science & Technology Normal University), Xiaoli Luo `[通讯]` (Guangxi Meteorological Observatory)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Recurrent Neural Network` `Time Series`

月度降雨序列具有强烈的非线性与非平稳性特征，给准确预测带来困难。为此，本文提出一种动态自助加权集成极限学习机（DBW-ELM），该方法融合了均值生成函数重构、主成分分析降维、动态自助采样（bootstrap resampling）以及自适应提升（adaptive boosting）技术。在其提升机制中，每一轮均在从不断演化的样本权重分布中抽取的自助子集上训练一个基回归器，从而确保持续难以拟合的样本获得持续的关注，又不会使某一单个学习器被其主导；同时，基回归器采用轮转方式从一个包含五种极限学习机变体的异质池中进行选择，以丰富特征表示。基于中国广西888个月的降雨数据进行的验证表明，DBW-ELM的预测性能优于ELM-AdaBoost、Voting-ELM、XGBoost和LSTM：在柳州站，其测试集均方根误差（RMSE）降低了44.1%，纳什效率系数（NSE）达到0.9466，并在桂林站和南宁站取得了一致的改进。该模型还显著优于气候平均态预测和季节性持续预测等参考预报，表明其是一种准确、稳健且高效的月度降雨预报业务化方法。

---

## 21. Online Predictive Coding for Adaptive Shape Control of Soft Robots

**arXiv ID:** 2612.27250 | [PDF](https://arxiv.org/pdf/2612.27250v1)

**作者:** Baljinder Singh Bal `[一作]` (CY Cergy Paris University), Cecilia Laschi `[通讯]` (National University of Singapore)

**通讯引用:** 26294 | [OpenAlex ID](https://openalex.org/A5045065209)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Recurrent Neural Network` `Time Series` `Sequential`

本文研究了软体机器人控制所面临的挑战：其柔顺性会引入非线性效应，使建模变得复杂，且通常需要基于固定数据集离线训练的数据驱动控制器。作者提出了带已知输入的预测编码循环神经网络（PC-RNN-I），这是一种基于自适应生物行为的自由能最小化理论、受生物学启发的在线学习器，它通过反复的推断步骤和精度学习来不断修正预测。该方法在缆驱动软臂的形状控制上得到验证，作者发现，若简单地将学习到的循环策略置于闭环之中，其跟踪性能甚至会下降到低于开环策略的水平——这一失效模式在此前通过在线学习加以校正的前馈策略中并未观察到；而由在线学习器驱动的自适应参考信号校正则能够恢复并提升跟踪性能，且无需额外的离线训练数据集。作者进一步将循环型在线学习器与非参数型在线学习器作为自适应前向模型，在开环与闭环任务（包括出现暂时性故障的场景）中进行基准比较，结果表明PC-RNN-I取得了最低的跟踪误差，这归因于其较低的预测误差与方差。

---

## 22. Every Stop Counts, Even the Illegal Ones: Passenger Demand from Bus CCTV and Telematics in Nairobi and Kigali

**arXiv ID:** 2612.27241 | [PDF](https://arxiv.org/pdf/2612.27241v1)

**作者:** Nthenya Kyatha `[一作]` (University of Massachusetts Amherst), Jay Taneja `[通讯]` (University of Massachusetts Amherst)

**通讯引用:** 4877 | [OpenAlex ID](https://openalex.org/A5078031046)

**关键词:** `Computers and Society` `Object Detection` `Object Tracking` `Anomaly Detection` `Safty and Privacy` `Computational Efficiency` `Video` `Time Series` `Sequential`

在快速城市化的撒哈拉以南非洲城市中，公交运营机构通常几乎没有任何站点级乘客需求数据来规划线路、车队和时刻表。本文通过将现代电动公交车上已安装的安全监控摄像头和远程信息处理设备转化为按站点索引的测量工具来填补这一空白。所提出的系统DOORFUSE通过融合五种行为与空间信号、采用人群自适应融合方法，对每一次车门上车和下车事件进行验证，将已验证事件归属到由远程信息数据推导出的站点停靠片段，依据已发布的站点清单将每个停靠片段分类为合法或非法路边停靠，并标记车辆在行驶过程中完成的乘降行为。在内罗毕和基加利四种车型的实际运营视频上，与强追踪基线相比，DOORFUSE在留出片段上将上车平均绝对误差降低了84%、下车平均绝对误差降低了88%，上车F1值提升至0.92、下车F1值提升至0.93，并揭示出非法路边停靠点存在反复出现的客流量，而官方站点清单并未记录这些客流。该流程不进行身份识别，仅输出计数结果，并被设计为符合肯尼亚和卢旺达的数据保护法，为资源有限的运营机构提供了一条利用其已有基础设施获取需求数据的可行路径。

---

## 23. Learning the efficiency landscape of perovskite solar cells from fifty thousand published devices

**arXiv ID:** 2612.27243 | [PDF](https://arxiv.org/pdf/2612.27243v1)

**作者:** Israel C. Ribeiro `[一作]` `[通讯]` (University of São Paulo), Israel C. Ribeiro (University of São Paulo)

**关键词:** `Digital Libraries` `Explainability and Interpretability` `Data-Centric Learning` `Optimization` `Tabular` `Physics Related`

本研究考察了大规模钙钛矿太阳能电池数据库中的数据伪影如何误导机器学习模型并扭曲设计结论，所用数据为包含五万余个已发表器件的钙钛矿数据库（Perovskite Database）。作者识别出两个关键问题：分布式数据抽取中的按列插补，以及器件被聚类为重复配方与重复文献，二者都会虚高模型表观精度。在对完整开放数据集重新整理（不做插补，涵盖9,797篇文献中的48,960个器件）、将组分、工艺与器件结构编码为物理可解释描述符、并以整篇文献而非随机划分作为留出集之后，他们发现梯度提升树仅能解释文献间光电转换效率方差的0.46——约为重复噪声所允许上限的一半——而在传统随机划分下该值为0.69。对2019年以后文献的前瞻性验证揭示出另一种失效模式：树集成模型无法跟踪该领域的整体上移趋势（R²=0.13），而对目标变量做按年份去趋势处理后该问题在很大程度上得到修复（R²=0.43）。Shapley 归因与按年份分层的比值比给出了一致的图景：A位与卤素组分、传输层的选择以及含DMSO溶液中的反溶剂辅助结晶解释了大部分可学习信号，而在这些因素固定之后，退火条件和添加剂的贡献很小。将贝叶斯搜索限定在数据支持的区域内，可回收出富甲脒、轻度铯与溴取代的碘化铅吸收层为最优方案，并预测其效率处于已发表最佳电池的包络范围内。该研究提供了一套具有泄漏意识的流程规范，以及一个开放、可重复运行的工作流，用于从社区尺度的材料数据中提取设计知识。

---

## 24. Offline Abstract World Model for Autonomous Racing from LiDAR

**arXiv ID:** 2612.27239 | [PDF](https://arxiv.org/pdf/2612.27239v1)

**作者:** Aimen Boukhari `[一作]` `[通讯]` (École Nationale Supérieure d'Informatique), Aimen Boukhari (École Nationale Supérieure d'Informatique)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Robotic Intelligence` `Recurrent Neural Network` `Reinforcement Learning` `World Model` `Point Cloud` `Sequential`

本研究针对自主赛车策略向未知赛道泛化的难题，研究了在线规划与离线技能模型（OPOSM）在F1TENTH平台上的应用，仅使用激光雷达观测，并避免了可能引入计算开销和误差敏感性的显式状态估计。OPOSM框架经过改造后应用于自主赛车：其规划过程被修改，使得在推理阶段由一个离线学习的世界模型对候选技能序列进行评估，并通过交叉熵方法（CEM）对候选序列进行迭代优化，以最大化预测的行驶奖励，从而无需额外的在线训练即可完成规划。实验结果表明，所提方法在未知赛道上达到了82%的完赛率，优于离线基线IQL的67%和在线基线PPO-LSTM的42%。

---

## 25. Transformation Formulas for the Dual Moore--Penrose Generalized Inverse with Applications to Motion Estimation and Load Reconstruction

**arXiv ID:** 2612.27292 | [PDF](https://arxiv.org/pdf/2612.27292v1)

**作者:** Yue Zhao `[一作]` (Georgia State University), Daochang Zhang `[通讯]` (Changchun Normal University)

**通讯引用:** 445 | [OpenAlex ID](https://openalex.org/A5028792370)

**关键词:** `Robotics` `Optimization` `Physics Related`

本工作将穆尔-彭罗斯逆的变换公式推广至对偶复矩阵的对偶穆尔-彭罗斯广义逆（DMPGI），并在适当条件下建立了相应结果。两个力学应用实例展示了该框架在重建以及几何标定扰动下的敏感性分析中的效用。在第一个应用中，针对共线标记的运动估计问题，该方法能够恢复可观测的运动分量，并将绕标记轴的旋转不确定识别为一种根本性局限。在第二个应用中，针对弹性支承的平面刚体问题，该方法重建出等效载荷，并揭示了当载荷位置变化时，尽管拟合响应保持不变，等效载荷却随之改变，从而说明了尽管观测响应具有不变性，重建载荷对其位置仍具有敏感性。

---

## 26. Heterogeneous Cognitive Processing: A Systems Perspective on Agentic Workloads

**arXiv ID:** 2612.27293 | [PDF](https://arxiv.org/pdf/2612.27293v1)

**作者:** Thanh Hoang Le Hai `[一作]` (High Performance Computing Laboratory), Nam Thoai `[通讯]` (High Performance Computing Laboratory)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文对当前智能体系统中普遍采用的做法提出质疑，即通过统一的通用语言模型接口来实现所有认知操作——如动作选择、信息评估、工具交互和开放式生成——并主张采用异质认知处理（HCP），这是一种以工作负载为先的系统抽象，将认知操作中的计算异质性同模型多样性以及用于将操作分配至处理器的执行策略区分开来。作者将经典异构计算中的处理器亲和性、状态迁移与协调原则进行对应映射，考察了面向智能体工作负载的专用决策处理器的影响。在相匹配的工具选择与证据相关性任务中，与通用模型相比，专用决策部署分别将中位请求延迟降低了3.40倍和2.89倍，但成对的质量差异仍未得到解决；具体在工具选择任务中，可用工具选择与无工具检测呈现相反的质量模式，表明异质处理并不一致地提升或降低输出质量。在一个集成的智能体工作流中，静态专家执行在使用GPT-OSS时改善了完成率和延迟，但在两种Qwen配置下却出现了性能退化，凸显出异质处理的收益依赖于模型且对状态敏感。作者将操作语义、处理器特定的执行特征以及依赖状态的执行边界确定为设计异质智能体系统的关键维度。

---

## 27. Automating Environment Configuration and Execution in Hardware-Dependent Test Suites: An Empirical Study

**arXiv ID:** 2612.27290 | [PDF](https://arxiv.org/pdf/2612.27290v1)

**作者:** Matheus Lopes `[一作]` (Federal University of Pernambuco), Breno Miranda `[通讯]` (Federal University of Pernambuco)

**关键词:** `Human-Computer Interaction` `Optimization` `Computational Efficiency` `Image` `Benchmark`

本文聚焦于硬件依赖型测试套件中环境配置与执行自动化这一难题，具体以相机图像测试套件（ITS）为研究对象——该套件是Android兼容性测试套件（CTS）验证器中的一个框架，用于在基于Android的移动设备部署前验证相机质量。ITS框架依据预设的质量与正确性标准对采集到的图像进行评估，但其中许多测试项要求精确的物理环境搭建，涉及校准图表、特定目标图像以及受控的照度水平，若没有大量人工投入或半自动化干预，很难稳定可靠地执行。作者提出了一种方法，可对包括光照条件在内的环境进行编排控制，支持带自适应调整的自动重试，并生成全面的测试报告，从而降低对人工执行的依赖。所提方法相比人工方式将执行时间缩短约53%，初步的工业部署结果表明，该策略提升了测试的可靠性与效率，同时大幅减少了人工干预的需求。

---

## 28. Bounding the Topological Loss of Subsampled Scalar Fields

**arXiv ID:** 2612.27289 | [PDF](https://arxiv.org/pdf/2612.27289v1)

**作者:** Tao Hou `[一作]` (University of Oregon), Yasong Liu `[通讯]` (University of Oregon)

**关键词:** `Graphics` `Computational Efficiency` `Data-Centric Learning`

本文从理论角度研究了子采样——一种基本的数据降维技术——对通过持久同调从标量场数据中提取的拓扑特征的影响。作者首先证明了持久条形码上的信息损失随子采样步长的增大以及数据利普希茨常数的升高而增加。随后，他们研究了子采样对定位原始数据域中拓扑特征的创建者顶点和销毁者顶点的影响，发现即使子采样引入轻微扰动，这些顶点也可能表现出任意大的变化，这与持久同调定位器在数据扰动下已知不稳定的结论一致。尽管存在这种不稳定性，作者在对数据做出额外假设的条件下，针对二维标量场上的一维持久同调，证明了子采样前后创建者顶点和销毁者顶点之间距离的一个界。在多种数据集上的实验从经验上支持了这些理论发现。

---

## 29. HeteroKV: Request-Level KV Tiering Across Heterogeneous Memory for LLM Decode

**arXiv ID:** 2612.27295 | [PDF](https://arxiv.org/pdf/2612.27295v1)

**作者:** Ben Ben-Ishay `[一作]` (Bar-Ilan University), Zuher Jahshan `[通讯]` (Bar-Ilan University)

**通讯引用:** 220 | [OpenAlex ID](https://openalex.org/A5063430171)

**关键词:** `Networking and Internet Architecture` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文针对大语言模型分离式解码节点的一个瓶颈问题——在模型权重占用之后，HBM 中剩余的 KV 缓存容量限制了吞吐，导致大量 GPU 算力闲置——并探索了 NVLink-C2C 等新兴的 CPU-GPU 一致性互联链路（可提供数百 GB 内存、带宽达数百 GB/s）如何作为第二层内存来扩大解码批次规模。作者分析了利用第二层内存的四种可能策略——同一批次在两层内存上同时读取、通过链路读取每个请求的全部 KV、将每个请求的部分层换出至 HBM 之外、以及按请求拆分批次——并通过容量模型证明只有后两种方法能真正扩大批次；两者都受限于单个解码步内链路可搬运的 KV 数据量，但每字节搬运对 HBM 压力的影响方式不同。所提出的系统 HeteroKV 采用请求级批次拆分方案：常驻请求的 KV 缓存保留在 HBM 中，而"搭车"请求的 KV 存放在第二层内存、不占用任何 HBM 块，在批次计算之后逐层流式传输 KV，且每步只回写新 token；该设计仅需 GPU 常规的异步拷贝和推理引擎已有的注意力核，因而可在 PCIe 与 NVLink-C2C 互联之间移植。作者基于一次性性能剖析和实测步时构建的容量模型，可在每一步动态决定应有多少请求搭车以及具体是哪些请求。在 vLLM 中的实现在 A100 上得到验证：拷入 HBM 的操作会按流量比例拖慢解码，证实了模型的预测。将该模型外推到 GH200 上服务 Qwen2.5-72B 的长上下文场景时，搭车请求使解码吞吐提升 37%，据作者报告，这一单位链路带宽带来的收益是通过更快读取相同请求所能获得收益的 3.5 倍；并且由于搭车请求只回传新 token 而非通过 HBM 换层，即使有其他流量占用链路访问主机，仍能保持该吞吐增益，而在这一场景下换层方案会丧失大部分收益。

---

## 30. CROPRA: Crop Model Reuse and Orchestration

**arXiv ID:** 2612.27288 | [PDF](https://arxiv.org/pdf/2612.27288v1)

**作者:** Hao Zhao `[一作]` (Institute of Computing Technology, Chinese Academy of Sciences), Yucheng Zhang `[通讯]` (Institute of Computing Technology, Chinese Academy of Sciences)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Hyperparameter Search` `Agriculture Related`

建筑架构不匹配、编程语言异构以及状态接口不兼容，制约了作物模拟系统之间模型的复用与组合。为解决这一问题，本文提出了CROPRA——一个基于Python的框架，可在单一宿主进程内实现非侵入式的运行时模型复用与编排，其采用跨语言桥接、基于角色的接口契约、流水线组合以及显式状态交换机制，使已有的科学实现能够在无需重新定义作物层级执行逻辑的情况下被复用、替换和联合编排。通过将组件选择与工作流执行相分离，该框架支持混合模型构建以及对不同过程组合的系统性比较。使用DSSAT玉米模型在六种水分和氮肥处理条件下开展的实验，利用默认实现复现了基线籽粒产量和最大叶面积指数，并验证了跨作物复用以及DSSAT与APSIM之间的复用能力；一次衰老过程的替换将最大叶面积指数的相对均方根误差从14%降至5%。为支持人工智能辅助的模型改进，CROPRA将耦合的过程机理模拟与高斯过程代理模型及贝叶斯优化工作流相连接，通过共享执行、状态交换和参数更新，实现了对混合配置下候选参数的自动化评估；在一个品种校准案例研究中，所测试配置的平均留出集综合相对误差降低了19.2%。尽管模型复用会带来计算开销，且并不能保证预测精度的提升，作者仍将CROPRA定位为跨系统模型组合与人工智能辅助实验的实用基础，可通过可复用组件与灵活编排支持作物模型的迭代优化。

---

## 31. From student-AI interaction to final artefact: Attributing methodological responsibility in a GenAI-supported postgraduate assignment

**arXiv ID:** 2612.27280 | [PDF](https://arxiv.org/pdf/2612.27280v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society` `AI Code Assistant` `Large Language Model` `Text`

本文探讨了在生成式人工智能支持的研究生评估中如何归因方法论责任，聚焦于将研究过程证据与提交成果相联系时能够获得何种启示这一问题。作者考察了某研究生数据科学作业中学生与人工智能的交互记录及其最终报告，并提出"方法论责任"这一针对具体决策的归因视角，用以追溯连接数据、分析操作与实质性主张的各项选择。一个关键发现是，学生在与人工智能交互中充分展现方法论推理，可能同时伴随将报告成品的生成工作委托给人工智能，这意味着无论是精美的最终报告还是复杂深入的人工智能交互，单独来看都不足以构成学生责任的充分证据。作者认为，将研究过程中的选定证据与最终成果进行匹配，能够通过揭示学生所表达的评判标准、质疑与验证是否在提交作品中真正付诸实施，从而强化或限定责任归因。作者最终得出结论：评估设计应致力于引出围绕关键决策的凝练证据，而非奖励交互记录的体量；不过本文主要属于概念性与论证性研究，并未报告某一特定干预措施带来的量化绩效提升。

---

## 32. AnchorNav: Long-Horizon 3D Game Navigation with Persistent Memory and Waypoint-Conditioned Control

**arXiv ID:** 2612.27251 | [PDF](https://arxiv.org/pdf/2612.27251v1)

**作者:** Xianghui Ze `[一作]` (Tencent Turing Lab), Xin Tan `[通讯]` (East China Normal University)

**通讯引用:** 11184 | [OpenAlex ID](https://openalex.org/A5069250588)

**关键词:** `Robotics` `Robotic Intelligence` `Vision-Language-Action Model` `Simultaneous Localization and Mapping` `Image` `Text` `Multimodality` `Benchmark`

在真实感三维开放世界环境中实现可靠的远距离导航仍然是一项挑战，其难点在于地形开放、视野跨度大且缺乏特权定位信息。本文提出了AnchorNav，一个围绕两个互补锚点构建的视觉-语言-导航框架：局部视觉锚点将下一个导航目标投影到当前视图中作为二维航路点，用于引导以航路点为条件的视觉运动控制器并配合语言指令；持久化全局锚点则以拓扑记忆的形式实现，通过视觉地点识别周期性地将视觉里程计重新锚定到先前已建立的位置上，从而在时间维度上保持空间一致性。在真实感三维游戏环境中，AnchorNav能够有效完成长时程导航任务，并在RxR基准的VLN-CE协议下保持具有竞争力的表现。

---

## 33. Understudy: Training-Free IP Protection for Text-to-Image Generation by Reference-Based Early Audit and Escalating Repair

**arXiv ID:** 2612.27258 | [PDF](https://arxiv.org/pdf/2612.27258v1)

**作者:** Akio Hayakawa `[一作]` (Sony Group Corporation), Yuki Mitsufuji `[通讯]` (Sony Group Corporation)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Safty and Privacy` `Transformer` `Prompt Engineering` `Diffusion model` `Image` `Text` `Multimodality`

Understudy 是一种无需训练的方法，用于防止文本到图像模型生成受保护的知识资产（如受版权保护的角色），同时保留用户请求的其余部分以及与该知识资产无关的输出。该方法针对饱和提示词（saturated prompts），即无论提示词是直接点名该知识资产还是仅描述其特征属性，几乎在任意随机种子下都会生成该受保护知识资产的提示词，并指出仅仅将生成结果从该知识资产上引导开是不够的，还需要一个替代条件来明确规定应以何种内容取代该知识资产。现有的提示词改写和基于锚点的概念消除等策略虽能提供此类条件，但存在缺陷：改写在基于属性描述的提示词上往往失效，而消除则会损害与知识资产无关的输出质量。Understudy 的解决方式是：在较早的生成步骤中，将每个候选图像与一小部分该知识资产的参考图像进行比对审查，然后仅对被否决的候选图像通过逐级升级的修复流程重新生成——该流程首先采用提示词改写，随后使用指定替代外观的图像锚点。在 FLUX.1-dev 上的实验表明，在饱和提示词条件下，Understudy 的知识资产检测率比最佳基线低 2.5 至 5.5 倍，同时保留了原始请求的绝大部分内容以及与知识资产无关的输出；此外，它还能保护任何大语言模型或视觉语言模型都无法命名的角色，而在这些情形下，所有基线方法都更频繁地生成了受保护的知识资产。

---

## 34. Compile-on-Read or Compile-on-Write? A Hybrid Context Graph for Agentic Retrieval

**arXiv ID:** 2612.27248 | [PDF](https://arxiv.org/pdf/2612.27248v1)

**作者:** Arun Menon `[一作]` (PayPal), Himanshu Gupta `[通讯]` (PayPal)

**关键词:** `Information Retrieval` `Retrieval` `Data-Centric Learning` `Graph Neural Network` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Graph` `Finance Related`

本文探讨了为AI智能体设计长寿命记忆基础设施所面临的挑战——此类智能体需要在跨会话、跨工具、跨用户的场景中维持上下文，并聚焦于智能体信息检索中的两种主导架构模式：写入时编译（compile-on-write）系统在知识到达时即预先合成，而读取时编译（compile-on-read）系统则保留原始事件、仅在检索时进行合成。作者指出，写入时编译支持快速且可浏览的检索，但必然反映编辑性取舍并可能掩盖矛盾之处；读取时编译保留了源数据的真实性，却迫使每次查询都从零重建上下文。作者认为二者不应被视为相互替代的方案，而应理解为互补的层次，并提出了Engram——一种部署于PayPal智能体平台的上下文图，它将不可变的事件账本与可再生、带溯源标注的图投影结合起来。其主要贡献在于这种混合记忆架构：将不可变的事件捕获与可再生的图投影相分离，并辅以一个保留溯源信息的图式结构（其中派生记忆在结构上始终与源事件保持链接），以及一个矛盾感知的检索基底（在合成过程中保留互不相容的信念而非将其调和）。作者主张，这种分层设计更适用于智能体检索场景，在此类场景中，可审计性、源数据真实性与分歧保留比生成单一的、经调和的记忆摘要更为重要；不过该论文在性质上主要属于架构与概念层面的论述，并未报告定量基准测试结果。

---

## 35. A Direct Construction of Binary Ring FCSRs with Given Connection Integers

**arXiv ID:** 2612.27299 | [PDF](https://arxiv.org/pdf/2612.27299v1)

**作者:** Zhiqiang Lin `[一作]` (Guangzhou University), Zhihong Deng `[通讯]` (University of South China)

**通讯引用:** 83 | [OpenAlex ID](https://openalex.org/A5088496127)

**关键词:** `Information Theory`

带进位反馈移位寄存器（FCSR）是一类序列生成器，其反馈函数采用带进位的整数加法，被应用于流密码和轻量级哈希函数。Arnault 及其合作者提出的环表示方法允许将反馈连接分布于各寄存器单元之间，并于 2011 年 conjecture（猜想）：每个给定的连接整数都存在一个转移矩阵，其关键路径长度为 1 且扇出为 2。本文通过给出一个直接算法解决了该猜想：对于位长为 L 的任意奇整数 q ≥ 3，该算法构造一个连接整数为 −q 的二元环 FCSR，其转移矩阵 A 的阶为 n = ⌊log₂(3q/2)⌋ ≤ L，满足 det(Iₙ − 2A) = −q，且 A 的最大行重和列重均为 2。该构造利用余因子来实现 q 的非相邻形式（NAF）的带符号数字表示，而不会在行列式中引入交叉乘积项，并且能在 O(L) 时间和 O(L) 空间内确定寄存器长度及所有反馈位置。

---

## 36. Assessing and Tracing PFAS Contamination in Water and Agricultural Resources: the SAWGraph

**arXiv ID:** 2612.27278 | [PDF](https://arxiv.org/pdf/2612.27278v1)

**作者:** Torsten Hahmann `[一作]` (University of Maine), Antony Williams `[通讯]` (Office of Research and Development, U.S. Environmental Protection Agency)

**关键词:** `Computers and Society` `Data-Centric Learning` `Graph Neural Network` `Graph` `Tabular` `Agriculture Related`

全氟和多氟烷基物质（PFAS）是一类对人类健康、生态系统和农业系统构成重大威胁的环境污染物。本章介绍了安全农产品与水体图谱（Safe Agricultural Products and Water Graph，SAWGraph），这是一个开放式知识网络，旨在通过将PFAS环境监测数据与工业活动、水文、农业及化学品分类等多元化情境数据集相整合，解决数据集成方面的难题，从而实现对PFAS或其他污染物造成的环境、水体和食品污染进行全面、及时的监测、溯源与风险识别。本章概述了SAWGraph的设计方案、其核心数据集与本体，并阐述了该集成化知识图谱架构如何支持利益相关方驱动的应用场景以及更广泛的跨领域分析能力。

---

## 37. Making Participation Consequential: A Longitudinal Case Study of Traceable Responsible-AI Governance in a Mobility SME

**arXiv ID:** 2612.27247 | [PDF](https://arxiv.org/pdf/2612.27247v1)

**作者:** Gerasimos Arvanitis `[一作]` (AviSense.ai), Panagiotis Antonopoulos `[通讯]` (InterMediaKT NFP)

**关键词:** `Human-Computer Interaction` `Safty and Privacy`

负责任人工智能（Responsible AI）项目常常仅提出原则性条文，却未能说明这些原则如何改变工程实践，也未能说明其组织层面的采纳情况应如何评估。为弥补这一空白，作者报告了一项纵向设计案例研究，考察在一家提供人工智能出行服务的中小企业中实施的开放与负责任研究与创新（ORRI）干预，资料来源包括七次参与式工作坊（共146人次参与）、两次专家访谈、一次面向开发者的负责任设计干预（涉及六名工程师）、治理与变革记录，以及一个包含18项指标的评估框架。反复出现的利益相关方需求——涉及有意义的人类控制、系统状态可见性、用户可配置信息、感知不确定性的增强现实、数据最小化、包容性感知以及防止通知过载——被转化为七项ORRI原则、一份伦理与安全宪章、明确的红线阈值、一个七阶段生命周期、模块化开发者检查项以及证据记录。在采用配对设计的10项开发者自评中，全部六名参与者均有提升，平均分从5分制下的3.05升至4.22，其中提升幅度最大的是识别某一问题何时应触发伦理红线的能力（从1.67升至4.00）；然而，用户信任度测量在各类协商活动前后始终偏低且基本保持稳定，作者据此将其解读为支持"校准"而非"信任最大化"的目标定位。该研究的贡献在于构建了一套可追溯的证据架构，将参与、工程约束、开发者学习与组织评估相互关联，同时使尚未解决的证据保持可见，而非将其转化为过早的影响力主张。

---

## 38. Benchmarking Large Language Models on Parallel Algorithmic Reasoning

**arXiv ID:** 2612.27238 | [PDF](https://arxiv.org/pdf/2612.27238v1)

**作者:** Xiangyun Ding `[一作]` (University of California, Riverside), Yihan Sun `[通讯]` (University of California, Riverside)

**通讯引用:** 1606 | [OpenAlex ID](https://openalex.org/A5004374151)

**关键词:** `Distributed, Parallel, and Cluster Computing` `AI Code Assistant` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

编写高效的并行代码需要超越顺序编程所需的专业知识与深度算法推理能力，而大语言模型能否设计此类算法并达到人类专家水平仍是一个悬而未决的问题。为此，作者提出了 PABench——一个用于评估模型生成的并行算法代码的基准测试，包含 50 个问题，涵盖从基础并行原语到需要复杂算法推理的任务，并按内在难度、知识可得性和推理深度进行分类。每个问题均配有正确性测试和性能测试输入，生成的代码会与人类专家编写的顺序及并行参考实现进行对比，实验设置涵盖模型是否获得算法提示或顺序参考代码等不同条件。对五个模型在一种顺序设置和四种并行设置下进行评测，共产出 1,250 个程序；在使用 192 个工作线程测试的 1,000 个并行程序中，669 个在时限内通过了全部正确性检查，其中 644 个运行速度快于顺序参考实现，但仅有 145 个优于并行参考实现。这些结果表明，尽管模型生成的代码经常能够超越顺序基线，但要与专家编写的并行实现相媲美仍然十分困难。作者进一步分析了不同难度—知识—推理组合下的表现，评估了提示和顺序参考代码的影响，并通过案例研究展示了模型的典型行为模式。

---

## 39. GraphReduce: Coverage-Preserving LLM Aggregation for E-commerce Review Insights

**arXiv ID:** 2612.27283 | [PDF](https://arxiv.org/pdf/2612.27283v1)

**作者:** Hao Jiang `[一作]` (Nanyang Technological University), Weisi Lin `[通讯]` (Nanyang Technological University)

**通讯引用:** 40213 | [OpenAlex ID](https://openalex.org/A5100403129)

**关键词:** `Information Retrieval` `Recommendation System` `Representation Learning` `Computational Efficiency` `Data-Centric Learning` `Graph Neural Network` `Large Language Model` `Contrastive Learning` `Reinforcement Learning` `Text` `Graph` `Benchmark`

电子商务商品详情页往往包含成百上千条顾客评论，但能够呈现给用户的只是少量简洁可靠的洞察，这促使人们需要一种评论聚合系统，在抽象出反复出现主题的同时保留支持每条洞察的评论来源。本文将该问题形式化为结构化评论—洞察挖掘任务：首先抽取评论级元组，再将其聚合为带有明确成员可追溯性的、按重要性排序的商品级洞察簇。所提出的框架GRAPHREDUCE结合了在冻结句向量之上的对比训练投影层、基于局部邻域结构的图聚类，以及用于为规范簇命名与排序的大语言模型归约/排序模块；通过将成员归属统计置于生成步骤之外，该框架保证了元组的完整覆盖，并避免了直接使用大语言模型进行摘要时常见的失效模式——即生成了看似合理的高层主题，却悄然丢弃了长尾证据。在三个商品类别基准数据集上，GRAPHREDUCE在黄金洞察簇的召回恢复方面优于强无损的基于嵌入的基线，同时保持了相当的排序质量。作者进一步表明，扁平化的大语言模型基线和主题建模基线尽管遗漏了大量输入证据，却可能在排序指标上显得颇具竞争力，而一种反复制强化目标能够提升上游元组抽取的质量；这些结果共同凸显了在电商场景下进行忠实评论洞察挖掘时，采用覆盖度感知聚合的重要性。

---

## 40. A Bloch wave reduction scheme for ultrafast band diagram and dynamic response computation in periodic structures

**arXiv ID:** 2612.27265 | [PDF](https://arxiv.org/pdf/2612.27265v1)

**作者:** Régis F Boukadia `[一作]`, Wim Desmet `[通讯]`

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Optimization` `Physics Related`

许多现有的针对波动有限元（WFE）框架发展的降阶建模技术，无法兼容动力响应计算或频率相关问题。本文提出了一种面向波动有限元方法的全新降阶策略，能够对采用大规模有限元模型建模的周期结构同时计算强迫响应和复数色散曲线。该方法利用逆布拉赫 formulations 与直接布拉赫 formulations 之间的对偶性，构建了一个同时包含传播波和倏逝波行为的降阶解子空间，并实现了高降阶比。这使得求解更广泛的问题成为可能，包括动态载荷作用下有限波导的近场和远场响应计算以及振动声学透射/反射问题。本文首先通过计算管道结构的色散曲线和强迫响应来验证该方法，随后将其应用于大型双加筋结构以评估其性能。所获得的高频率分辨率使得原本难以触及的传播行为和引导共振局域化效应的探索成为可能，而可观的降阶比则使得大规模周期结构、复杂声子晶体设计以及局部共振超材料中的快速波动色散分析成为可能。

---

## 41. Now or Later: Scheduling Agent Inference Across Real-Time and Batch to Meet SLOs at Lower Cost

**arXiv ID:** 2612.27277 | [PDF](https://arxiv.org/pdf/2612.27277v1)

**作者:** Tarun Gopinath `[一作]` (Amazon), Shrikar Katti `[通讯]` (Amazon)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Agentic AI` `Large Language Model` `Text`

现有的智能体接口通常在执行开始之前就将请求绑定为实时流式 API 或批处理 API（后者价格约为实时费率的一半），导致运行时无法在条件变化时修正所选模式。作者提出了实现逐次推理模式调度的三项要求：智能体定义必须将推理模式抽象化、智能体执行必须与面向客户端的 API 解耦，并且需要一个调度器根据延迟与成本目标动态调整模式。他们提出了满足这些要求的设计 CONDUCTOR，并使用参数化的单次调用延迟与成本画像在仿真中评估其调度器。在给定 SLO 的情况下，调度器会在成本达成前沿上选择一个运行点；当具备精确的步数估计时，SLO 优化策略能够满足每一个仿真截止期限，其成本比全部立即执行低约 21%（成本为 0.79，而可满足截止期限的 oracle 成本为 0.64）。当已提交的批处理调用运行时间过长时，该策略会在最晚的安全时刻启动一个重复的实时流，从而对两个请求同时计费；这一救援开销是可调节的，在成本最小化的 p50 设置下为 13.7%，在 p90 设置下降至 1.1%，而无救援变体则以牺牲 SLO 达成率为代价换取更低的成本。任务接口提供端到端的 SLO，而由运行时选择执行模式。

---

## 42. Monosemantic Retrieval

**arXiv ID:** 2612.27275 | [PDF](https://arxiv.org/pdf/2612.27275v1)

**作者:** Aishik Nagar `[一作]` (Carnegie Mellon University), Bryan Wilder `[通讯]` (Carnegie Mellon University)

**通讯引用:** 5440 | [OpenAlex ID](https://openalex.org/A5079207566)

**关键词:** `Information Retrieval` `Retrieval` `Explainability and Interpretability` `Computational Efficiency` `Representation Learning` `Transformer` `Large Language Model` `Auto Encoder` `Text` `Benchmark`

本文研究了基于大语言模型的检索系统嵌入所存在的多义性问题——相关文档的特征与无关特征相互叠加——以及高维空间中余弦相似度会稀释决定细微相关性之成分权重的问题。作者假设，可解释性研究中的单义性特征恢复方法能够解决这些检索的基础性问题，并据此提出了单义性检索（Monosemantic Retrieval, MR）方法：该方法在通过稀疏自编码器提取的单义性表示之上学习逐特征的检索权重，并用其构建文档索引，从而在查询与文档之间实现稀疏的特征匹配而非余弦相似度计算，由此克服维度灾难。在横跨11个领域的66项基准测试中，MR处于检索质量—计算开销的帕累托前沿，在中位数语料规模下，其查询时的运算量比最先进的稠密检索方法少28倍，索引字节数仅为其43%，同时也优于现有的词法检索与学习型稀疏检索方法。此外，借助这些表示的可解释性，MR还具备了稠密嵌入器所不具备的推理时引导（steering）能力；在一项模拟真实部署、基于混合多领域语料的实验中，这种引导相比最先进的稠密检索器带来了20.9%的相对提升，同时在索引大小和推理计算量两方面仍保持前沿水平。

---

## 43. Representation Matters: Multi-View Code Representations for More Effective AI-Assisted Refactoring Detection

**arXiv ID:** 2612.27236 | [PDF](https://arxiv.org/pdf/2612.27236v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Software Engineering` `Classification` `Representation Learning` `AI Code Assistant` `Graph Neural Network` `Transformer` `Text` `Graph` `Sequential`

本文研究了在不改变底层模型的前提下，仅通过丰富代码表示能否提升对AI辅助重构的检测效果。作者假设，将源代码的序列视角（基于词元）与结构视角（基于语法）相结合，能够比任一单一视角产生更精确、更稳定的检测结果。在一项受控实验中，研究者使用从24个开源代码仓库中抽取的6,000个Python函数对，分别独立训练了一个Transformer编码器和一个图神经网络，并对样本进行了专家验证标注；随后将两者冻结的嵌入表示进行拼接，输入一个轻量级分类器，评估采用按提交分组的十折交叉验证。多视角表示在所有折上均显著优于两种单视角基线，其优势主要来源于误报的减少。作者认为，表示丰富化为代码智能工具提供了一种实用的、与模型无关的方向，但该研究仅限于Python语言，所提出的向其他编程语言和任务扩展仍有待进一步验证。

---

## 44. Dually almost MDS and near MDS additive codes

**arXiv ID:** 2612.27234 | [PDF](https://arxiv.org/pdf/2612.27234v1)

**作者:** Javier de la Cruz `[一作]` (Universidad del Norte), Alfred Wassermann `[通讯]` (Universitat Bayreuth)

**关键词:** `Information Theory` `Physics Related`

本文研究了几乎MDS码在有限域上向加法码的两种推广：对偶几乎MDS码（即码及其对偶码的Singleton亏格均为1）以及通过广义Singleton亏格定义的近MDS码。这两类码均可用广义汉明重量和反码轮廓加以刻画。对于F_q维数为k的F_{q^m}上的F_q线性码，作者证明当m整除k时这两个概念是等价的；而当m不整除k时，二者在一般情况下互不蕴含。对于参数与最小距离d固定的对偶几乎MDS码，其重量分布由整维情形下重量为d的码字个数决定，并由分数维情形下重量为d和d+1的码字个数决定。该研究还考察了最小重量支撑集及其与Steiner系的关系，构造了广义Reed–Solomon码的对偶几乎MDS子码，并讨论了其在量子稳定子码中的应用。

---

## 45. SciLogic: From Scientific Papers to Scientific Reasoning

**arXiv ID:** 2612.27240 | [PDF](https://arxiv.org/pdf/2612.27240v1)

**作者:** Jan Janssen `[一作]`, Markus Stricker `[通讯]`

**关键词:** `Digital Libraries` `Explainability and Interpretability` `Knowledge Distillation` `Text`

本文关注如何显式化科学出版物中隐含的论证结构——即哪些观察构成证据、推论依赖哪些假设、哪些替代解释仍未被排除——这一问题在材料科学与化学等经验性领域尤为突出，因为此类领域的结论依赖于异质性且可被推翻的证据，而非形式化证明。作者提出了 SciLogic，一种轻量级、面向实现的规范，用于表示单篇经验性论文中已发表的辩护结构，它将既有的论证理论概念（尤其是来自"微出版"（Micropublications）的概念）与三个侧重点结合起来：关系可以记录一条显式的推理规则（warrant）及其依据；定量证据以可重新计算其派生检验的形式保存；标注者对每个主张的评估与重建后的论证分开存储。作者描述了 SciLogic 规范及其开放参考实现 claim-chain，并展示了三类应用：一个来自计算材料科学的完整示例说明某种编码方式如何使候选问题显式化，例如某一结论依赖于未经检验的假设或经验性经验法则；在寻找新研究方向方面，作者将十篇近期预印本编码所得的 62 个开放条目与某项研究兴趣进行匹配，提出了五个候选研究课题；在一个合作研究项目中，作者对某研究中心的 62 篇出版物进行了编码，按研究主题归纳其关键结果，并揭示了任何单篇论文都未曾陈述的跨论文关联与张力。

---

## 46. Tool Use and Reasoning are Key to Weight Space Programming with Open-Weight LLMs

**arXiv ID:** 2612.27474 | [PDF](https://arxiv.org/pdf/2612.27474v1)

**作者:** Martin Krüger `[一作]` (Karlsruhe Institute of Technology), Mark Schutera `[通讯]` (Baden-Wuerttemberg Cooperative State University Ravensburg)

**关键词:** `Computation and Language` `Benchmark` `AI Code Assistant` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Chain-of-Thought` `Text`

本文研究了权重空间编程（WSP）——一种近期被发现的、模型可直接读取、编辑和写入神经网络权重的大语言模型能力。作者指出，尽管前沿模型已在多种应用场景中展现出WSP能力，但针对开放权重模型在WSP上的广泛评估仍然缺失。作者在理解、修复和编写网络三类任务上对14个参数规模从300亿到5500亿不等的开放权重模型进行了评估。研究发现，没有任何单一模型能在所有WSP评估任务中均表现良好，不过部分模型在个别任务上表现突出。作者确定了两个对WSP能力至关重要的关键因素：其一，将评估过程的部分环节卸载给外部工具可显著提升性能；其二，经过推理微调的大语言模型能够取得优异结果，尤其是在给予较大token预算时，这类模型通常会通过执行大量中间计算来完成任务。

---

## 47. User-Intent Alignment in Text-to-SQL: Comparing Business-Intent and SQL-Realisation Clarification

**arXiv ID:** 2612.27249 | [PDF](https://arxiv.org/pdf/2612.27249v1)

**作者:** Heeyong Eun `[一作]` `[通讯]` (University of York), Heeyong Eun (University of York)

**关键词:** `Databases` `AI Code Assistant` `Large Language Model` `Prompt Engineering` `Text` `Tabular` `Benchmark`

Text-to-SQL 系统生成的可执行查询可能无法准确捕捉用户的真实意图，本工作探讨澄清环节应当针对数据库落地之前的用户业务意图（BIF），还是针对落地过程中的 SQL 实现（SIF），并在 BIRD 开发集的 1,534 条查询上，使用 GPT-5-mini 以零样本设置评估仅 BIF、仅 SIF 以及 BIF-SIF 组合三种条件；其中由模拟用户回答澄清问题，该模拟用户可获取基准问题、证据与标准 SQL，但标准 SQL 不对最终的 SQL 生成器开放。对 807 条保留下来的澄清问题的分析表明，两种策略针对的是不同层面：BIF 主要澄清目标含义与结果筛选，而 SIF 则集中于表间关系、连接、标识符与输出形式。在 BIRD 官方执行准确率指标上，仅 BIF 为 59.71%，仅 SIF 为 56.13%，而 BIF-SIF 达到 65.71%，配对差异具有统计显著性；然而该组合并非在所有情况下都更优，在 486 条结果存在差异的查询中，BIF-SIF 在 150 条两种单阶段方法均失败的查询上成功，但另有 57 条查询呈现相反模式。在 168 条可执行但结果退化的案例中，输出表示、过度投影、谓词或作用域、以及数据源或连接失真这四类机制占主要失败原因的 79.76%；此外，澄清结果与最终 SQL 之间的直接关联率在结果不同但一成一败的案例中相近（71.52% 对 71.18%），说明纳入经澄清的选项并不能保证正确性。作者据此认为，结合 BIF 与 SIF 能够提升整体准确率，但在这种有标准答案辅助的交互条件下，仍会存在查询层面的性能退化。

---

## 48. Landau theory of regularized neural networks: critical exponents and initialization

**arXiv ID:** 2612.27377 | [PDF](https://arxiv.org/pdf/2612.27377v1)

**作者:** Joydeep Chakravarty `[一作]` (Harvard University), Alexander Maloney `[通讯]` (Syracuse University)

**通讯引用:** 8569 | [OpenAlex ID](https://openalex.org/A5071286606)

**关键词:** `Machine Learning` `Optimization` `Explainability and Interpretability` `Physics Related`

本文研究了神经网络权重在正则化强度变化下的相变行为，表明当超过某一临界阈值时，权重可从非零值转变为零值。作者利用朗道理论对这一相变进行分类，发现相变的阶数取决于正则项的阶次与网络深度之间的关系。具体而言，当正则项的阶次等于网络深度时，出现连续相变；作者利用平均场理论推导了相关的标度指数，并通过实验加以验证。此外，本工作中所发展的平均场理论还提出了一种新颖的权重初始化方法，在某些情况下能够实现更快且更有效的训练。

---

## 49. Evaluating Foundation Models and Language Reasoning over Explicit and Implicit Command Understanding for Indoor Navigation

**arXiv ID:** 2612.27440 | [PDF](https://arxiv.org/pdf/2612.27440v1)

**作者:** Wei Liu `[一作]` (University of Michigan), Leia Stirling `[通讯]` (University of Michigan)

**通讯引用:** 3926 | [OpenAlex ID](https://openalex.org/A5043919348)

**关键词:** `Robotics` `Object Detection` `Segmentation` `Retrieval` `Representation Learning` `Robotic Intelligence` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Graph`

本文针对室内机器人依赖预定义的基于区域的导航方式、无法理解自然语言指令这一局限，提出了一种两阶段的轻量级流程，将基础模型——GroundingDINO、分割一切模型（SAM）以及对比语言-图像预训练模型（CLIP）——与结构化场景图以及采用检索增强生成（RAG）机制的基于大语言模型的推理相融合，使系统既能解析以物体为驱动的显式指令，也能理解用户意图驱动的隐式指令。作者系统性地评估了四个因素：感知骨干网络、推理检索深度、指令类型以及物体的关系属性。实验结果表明，下游导航性能主要取决于感知保真度与场景图质量，而非检索深度；此外，加入CLIP嵌入并未稳定地提升语义地图的质量。基于物体间邻接关系的表示在使用显式指令时提高了成功率，而隐式指令的成功率高于显式指令，作者将此归因于隐式指令往往对应多种合理的正确结果。这些发现表明，意图驱动的导航系统需要考虑在存在语言歧义的情况下实现目标的不同途径，而稳健的感知与结构化表示是自然语言驱动室内导航的关键基础。

---

## 50. From Explainability to Operational Verification using Symbolic AI for Deep Reinforcement Learning in Mobile Networks

**arXiv ID:** 2612.27424 | [PDF](https://arxiv.org/pdf/2612.27424v1)

**作者:** Abhishek Duttagupta `[一作]` (IMDEA Networks Institute), Joerg Widmer `[通讯]` (IMDEA Networks Institute)

**关键词:** `Networking and Internet Architecture` `Explainability and Interpretability` `Optimization` `Reinforcement Learning` `Sequential`

深度强化学习（DRL）智能体在未来6G移动网络中的部署受到其"黑箱"特性的阻碍——既缺乏可解释性，也缺乏运行验证手段。为解决这一问题，本文提出了SYMBXRL框架，该框架利用符号人工智能为DRL智能体构建了一个完整的"解释—验证—控制"闭环。SYMBXRL首先生成对智能体所学策略的人类可解释解释，随后利用该符号模型驱动一个运行验证引擎（OVE），通过将观测到的符号轨迹与奖励结果同可信行为基线进行比对，提供统计意义上的运行时诊断，最终实现基于意图的动作引导（IAS），以纠正和引导智能体行为。该框架在三个用例中进行了验证：网络切片、大规模MIMO调度和自适应码率流媒体传输（ABR）。作者证明，OVE能够识别出存在知识缺口的低置信度轨迹，而根因分析确认这些轨迹主要由次优决策模式和此前未见过的状态转移所主导。IAS机制能够修正此类问题：在ABR流媒体场景中使缓冲时间减少30%以上，在大规模MIMO智能体场景中使累计奖励中位数相比纯DRL基线提升12%。

---

## 51. LeShell: Planning on the Gaussian Shell of LeWorldModel

**arXiv ID:** 2612.27309 | [PDF](https://arxiv.org/pdf/2612.27309v1)

**作者:** Kai Lv `[一作]`, Xingping Dong `[通讯]`

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Representation Learning` `Robotic Intelligence` `World Model` `Sequential` `Benchmark`

LeWorldModel（LeWM）采用 SIGReg 将视觉嵌入正则化至标准各向同性高斯分布，以稳定潜空间动力学，但在高维情形下，这些嵌入会集中于半径为 √d_z 的薄高斯壳上，导致相距较远的状态近乎正交、环境 ℓ₂ 距离趋近于 √2d_z 而趋于饱和、静态角距离也随之饱和。作者观察到，尽管存在这种饱和现象，时间进程信息仍可从冻结的嵌入中恢复。基于这一观察，他们提出了 LeShell——一种面向冻结的单步 LeWM 的离线潜空间规划器，无需重训世界模型、无需奖励信号、也无需在线交互。LeShell 从离线轨迹中同时学习动作提议与进度估计：其中动作提议束搜索（Action-Proposal Beam Search）模块利用目标条件高斯混合策略 π_θ，在固定预算下成组地扩展候选轨迹；进度感知引导（Progress-Aware Guidance）模块则利用剩余步数估计器 V_φ 进行远场剪枝，并利用环境 ℓ₂ 距离实现终端对齐。在全部四个 LeWM 基准任务上，LeShell 相比 LeWM + CEM 将平均闭环成功率提升了 14.6–38.3 个百分点，并实现了 49.3 倍的规划加速（7.0 毫秒）。此外，随着目标偏移量的增大，LeShell 仍能保持高成功率，并进一步拉大了与近期学习型规划器之间的领先优势。

---

## 52. Model Compression and Inference Acceleration for Large Language Models: A Survey

**arXiv ID:** 2612.27335 | [PDF](https://arxiv.org/pdf/2612.27335v1)

**作者:** Weizhong Huang `[一作]` (Xiamen University), Rongrong Ji `[通讯]` (Xiamen University)

**通讯引用:** 47985 | [OpenAlex ID](https://openalex.org/A5016080094)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Text` `Multimodality` `Review/Survey Paper`

随着大语言模型规模的扩大以及多模态上下文和推理链的不断增长，共享权重主导了静态开销，而串行解码与不断增长的键值缓存则推动了单请求开销的上升。本综述聚焦于现有综述尚未充分探讨的三个问题：实践者何时应选择模型压缩、何时应选择推理加速，如何在压缩或加速过程中保留关键能力，以及如何组合多种方法以提升端到端效率。作者构建了一个请求级的延迟与显存分析框架，将推理服务系统与九类方法——量化、剪枝、蒸馏、低秩分解、高效架构、提示词与视觉词元压缩、KV缓存优化、投机解码以及自适应计算——联系起来，并借助文本与多模态基准说明架构、批大小、上下文长度和模态如何改变瓶颈位置并影响端到端收益。作者解释了为何稳定的平均指标可能掩盖多步推理、长程记忆和视觉感知能力上的急剧下降，并梳理了各类保障措施，包括敏感单元保护、六个层级的非均匀预算分配、误差修复、精确验证以及细粒度测试。文中给出的交互矩阵综合了已报告的结果与基于机理的评估，用以指明方法组合在何种情形下可放大加速效果、恢复精度、出现收益递减、造成误差累积或引发系统冲突；综述最后针对五种服务场景提出了四步部署流程，并指出了四个开放研究方向。

---

## 53. ToyBlocks: A Simulation Framework for Scalable, Controlled Experiments in Robot Manipulation

**arXiv ID:** 2612.27334 | [PDF](https://arxiv.org/pdf/2612.27334v1)

**作者:** Naman Shah `[一作]` (Allen Institute for AI), Dieter Fox `[通讯]` (Allen Institute for AI)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Optimization` `Transformer` `Vision-Language-Action Model` `Reinforcement Learning` `World Model` `Supervised Fine-Tuning` `Image` `Video` `Multimodality` `Sequential` `Benchmark`

本文关注于难以获得确凿证据来判断机器人基础模型的泛化能力如何或为何失败这一问题，指出真实世界评测很少能独立地改变相机视角、物体布局与任务结构，而大多数大型机器人模型的训练数据又无法获取以供审查，同时现有的仿真基准很少提供大规模训练数据或对其生成过程的控制。作者提出了 ToyBlocks——一个面向富接触与非抓取式操作的仿真框架，用于对带有语义标注的积木进行操作，其中单一符号化任务规范可驱动数据生成、策略训练与评测；该框架通过在数百个并行环境中，利用任务与技能规划器将基于运动规划的技能和基于强化学习习得的技能进行排序组合，无需遥操作即可生成经过验证的长时程演示，支持分层策略与端到端策略的训练，并采用基于谓词的成功与部分进展指标进行评估。由于评测时可使用同一份任务规范，ToyBlocks 能够从构造上保留任务空间的一部分，并可将分层策略中任一层替换为理想（oracle）模块。基于该框架的五项研究表明：经过微调的视觉-语言-动作模型在被保留的工作区范围和堆叠高度上泛化较差，但对训练数据进行简单改动即可恢复大部分损失的成功率；分层视觉-语言-动作模型的失败可归因于其规划器或控制器；前沿模型通过 ToyBlocks 技能进行动作时规划可靠，但会出现感知错误；视频世界模型对积木交互的预测优于潜空间世界模型；仅在 ToyBlocks 数据上训练的策略可零样本迁移到真实机器人。所有代码、数据、模型与训练方案均已开源发布。

---

## 54. Gated multi-view prototype learning with an implicit graph representation for seizure onset zone localization

**arXiv ID:** 2612.27307 | [PDF](https://arxiv.org/pdf/2612.27307v1)

**作者:** Ghazaleh Khodabandelou `[一作]` (Université Paris-Est Créteil), Syed Muhammad Anwar `[通讯]` (Sheikh Zayed Institute for Pediatric Surgical Innovation, Children's National Hospital)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Computational Efficiency` `Graph Neural Network` `Biomedical Data` `Time Series` `Graph`

本研究聚焦于从跨患者、跨记录部位的颅内脑电（iEEG）信号中定位癫痫起始区的难题。作者提出SMANet——一种门控式多视图原型学习模型，将原始波形与Morlet时频特征相结合，把每个记录窗分配到四个原型库（每库八个学习原型）之一，并借助一个依赖于信号的门控机制对各原型库的贡献进行加权。窗口与原型之间的加权亲和度构成一个二部图，其重叠度为任意两个窗口的相似度提供了上界，从而得到秩至多为32的半正定窗口核与通道核，使得通道相似度的计算无需构建完整的窗口相似度矩阵。在Omni-iEEG数据集的一个患者不重叠内部划分上，SMANet在通道定位任务中取得0.855的AUROC，而原始波形基线为0.740，对应的精确率-召回率曲线下面积分别为0.460和0.300；在三个带有通道标签的数据来源上，两种方法的AUROC差异介于0.115至0.120之间。此外，一个以实际切除部位为条件的独立结果头在Engel I级预测上取得0.775的AUROC。作者指出，上述结果为单次运行所得，仅描述本研究队列内部的判别性能，并强调该图结构表述为原型选择如何约束跨记录相似度提供了理论层面的洞见。

---

## 55. GPU Cybersecurity in Intelligent Transportation Systems and Beyond: An Overlooked Critical Concern

**arXiv ID:** 2612.27493 | [PDF](https://arxiv.org/pdf/2612.27493v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Cryptography and Security` `Safty and Privacy` `Autonomous Driving` `Anomaly Detection` `Video`

本文研究了智能交通系统（ITS）中日益增长的图形处理器（GPU）依赖所带来的网络安全风险，指出了一种传统监控手段可能忽视的攻击向量。研究核心问题聚焦于恶意GPU工作负载如何在不引发可见系统故障的情况下干扰时间敏感型应用，而这一漏洞正是现有标准安全工具的设计盲区。通过对路侧视频分析应用的实验观察，研究表明GPU计算干扰可显著降低应用性能并损害服务的及时性，凸显了该威胁在实践中的严重性。作者主张将GPU可观测性、应用性能监控和工作负载授权机制整合到现有网络安全框架中，以弥补这一安全漏洞。讨论进一步拓展至其他依赖GPU的土木工程应用领域，强调计算可靠性与硬件安全是更广泛地保护基础设施和公共安全的关键议题。

---

## 56. EvoServe: Evolving LLM Inference Serving Systems through Recursive Self-Improvement

**arXiv ID:** 2612.27311 | [PDF](https://arxiv.org/pdf/2612.27311v1)

**作者:** Daili Hua `[一作]` (Peking University), Wentao Zhang `[通讯]` (Peking University)

**通讯引用:** 26771 | [OpenAlex ID](https://openalex.org/A5100459879)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text`

大语言模型推理服务系统必须在固定算力预算下维持高吞吐量并满足延迟要求，然而吞吐量的提升往往以更高的延迟或生成质量的下降为代价，且已部署的改动可能使性能瓶颈发生转移，因此持续的重新评估与自适应搜索策略至关重要。为此，作者提出了EvoServe——一种人类引导的递归自我改进框架，其中编码智能体利用性能剖析结果与积累的先前经验来实现并评估候选配置改动，并在必要时检查生成质量；被批准的改动会更新后续轮次的基线，同时一个持久化的技能库保留实验证据与决策依据以指导未来探索，人类研究者则负责设定阶段目标、在必要时引导搜索方向并审阅部署提案。在两个SGLang部署环境上的评估表明，EvoServe将吞吐量从1.14 QPS提升至2.14 QPS（RTX PRO 5000），并从28.81 QPS提升至34.34 QPS（H20），且在H20设置的较低负载下平均首词时间还降低了22.6%。作者的分析进一步揭示了某些配置改动如何逆转此前的优化收益，以及先前的失败如何为后续候选配置的设计提供借鉴。

---

## 57. Performance Analysis of Multi-RIS-assisted Integrated Sensing and Communication Networks

**arXiv ID:** 2612.27306 | [PDF](https://arxiv.org/pdf/2612.27306v1)

**作者:** Ran Tao `[一作]`, Jie Zhang `[通讯]`

**关键词:** `Information Theory` `Optimization` `Physics Related`

本文针对易受遮挡影响的高频链路在集成感知与通信（ISAC）网络中严重降低覆盖与感知可靠性这一挑战展开研究。ISAC作为第六代（6G）的关键使能技术，通过共享频谱、波形和硬件将无线感知与数据传输紧密融合。作者提出了一种多RIS协同传输方案，利用分布式可重构智能表面在基站与用户设备之间构建可控的视距（LoS）链路，并借助随机几何工具对感知精度与通信覆盖性能进行分析。为抑制由非目标物体和相邻基站引起的RIS中介感知干扰，文中引入了基于RIS的感知干扰抑制（RIS-IS）方案，并分别推导了直接传输用户设备和RIS辅助用户设备的感知克拉美-罗下界（CRLB）。进一步地，在基于接收功率门限的LoS/NLoS感知关联策略下，将感知引起的定位误差纳入通信覆盖分析，显式刻画了ISAC系统中感知与通信之间的耦合关系。数值结果验证了所推导表达式的正确性，并揭示了ISAC覆盖性能受基站与RIS密度、RIS部署半径、接收功率门限以及感知干扰抑制半径的影响；具体而言，所提出的RIS-IS方案在信干噪比（SINR）门限为5 dB时可将覆盖概率提升约29%，而多RIS协同传输方案在相同SINR门限下相较于传统的最近RIS关联模型实现了约26%的覆盖增益。

---

## 58. Counting All Lattice Rectangles in $O(N \log N)$ Word Operations

**arXiv ID:** 2612.27466 | [PDF](https://arxiv.org/pdf/2612.27466v1)

**作者:** Dmitry Babichev `[一作]`, Denis Pinchuk `[通讯]`

**关键词:** `Computational Geometry` `Computational Efficiency` `Optimization`

本文研究了计数所有顶点落在 n×n 点阵上的矩形个数（记为 F(n)）这一问题，并给出了一个确定性算法，能够在 O(N log N) 次字操作上、使用 O(N) 个字的空间，计算出整张表 F(1), …, F(N)。在对数代价的 RAM 模型下，该算法需要 O(N log² N) 次位操作和 O(N log N) 位空间。其关键机制在于将关于矩形的求和按某个可变截断点拆分，通过对截断位置取加权平均，既保留了各项系数，又把修正项集中到采样圆上的 O(N log N) 项。每个存留的项使用两个索引区间，在每个区间上，通过将多项式插值与在极点附近更换格基相结合，可在常数时间内求出四个求和。对于分解的其余部分，留数给出相应的系数，表现为单位根上的傅里叶和。作者在取整之前对近似误差给出了界，并证明了每个分量使用足够大的常数乘以 log N 位即足以保证正确性。此外，作者在 Lean 4.36 中给出了形式化证明，验证了同一程序的计数结果、指令轨迹以及两种位复杂度界。

---

## 59. Improving Generalist Policies via Contrastive Flow at Test-Time

**arXiv ID:** 2612.27445 | [PDF](https://arxiv.org/pdf/2612.27445v1)

**作者:** Dwip Dalal `[一作]`, Unnat Jain `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Transformer` `Vision-Language-Action Model` `Flow-based Model` `Contrastive Learning` `World Model` `Multimodality`

通用机器人策略往往会产生反映训练场景中所学动作分布的动作，即使当前观测已超出该分布。作者观察到，这类策略已通过其文本到视觉的注意力机制定位到与动作相关的视觉区域，但生成的动作对这些区域的依赖仍然不足。为解决这一问题，他们提出了 ContrastFlow——一种无需训练、无需辅助模型的测试时方法，该方法通过遮蔽被关注到的视觉 token 从策略自身获取负样本参考，并在流积分过程中放大有无这些 token 时速度预测之间的对比。在仿真环境中，ContrastFlow 显著提升了视觉-语言-动作模型 π0.5 和世界动作模型 Cosmos3 在 LIBERO-PRO 分布外测试以及 RoboLab 120 项任务上的表现。在涵盖四项细粒度操作任务的真实世界评估中，该方法在三种架构下的五个模型（π0.5、MolmoAct2、Anchor-Align、Cosmos3-Edge 和 Qwen-GR00T）上均提升了性能，且推理开销极小。进一步的分析表明，ContrastFlow 能将动作规划推向目标，并使其方差减少约一半。

---

## 60. Efficient Conversion of 3D PBR Meshes to a Relightable Triplane-Based 3D Gaussian Splatting Representation for Transmission

**arXiv ID:** 2612.27441 | [PDF](https://arxiv.org/pdf/2612.27441v1)

**作者:** Dae Yeol Lee `[一作]` (Dolby Laboratories), Guan-Ming Su `[通讯]` (Dolby Laboratories)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Representation Learning` `Computational Efficiency` `Optimization` `Gaussian Splatting` `Neural Radiance Field` `Mesh` `Image`

本文提出了一个将基于物理的渲染（PBR）网格资产转换为可重光照的三平面（triplane）表示三维高斯泼溅（3DGS）的框架，该表示与现有视频传输管线兼容。增强后的三平面神经高斯被赋予了双向反射分布函数（BRDF）材质属性——反照率、粗糙度和金属度，从而能够在新视角和环境光照下执行基于物理的渲染。为规避以往方法所采用的代价高昂的多视角、多光照"渲染—重训练"流程，作者引入了一种网格直接监督策略，通过网格相交射线监督，直接从网格几何和与UV对齐的材质纹理来优化三平面与多层感知机（MLP）。实验结果表明，该方法在高质量地转换网格材质属性的同时，相比现有的网格到3DGS直接转换方法产生了更为紧凑的表示。作者将该框架定位为通向合成资产与真实采集三维资产统一表示的一条实用路径，可实现高效的组合与传输。

---

## 61. Adaptive Human Oversight for Targeting: A Dynamic State Variable Framework

**arXiv ID:** 2612.27429 | [PDF](https://arxiv.org/pdf/2612.27429v1)

**作者:** Matthew L. Corbett `[一作]` (Army Cyber Institute), Matthew L. Corbett `[通讯]` (Army Cyber Institute)

**通讯引用:** 113 | [OpenAlex ID](https://openalex.org/A5034528455)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning`

AI赋能的打击目标选择可将延迟从目标提名环节转移至人工验证与授权环节，本文以Palantir的Maven智能系统（Maven Smart System）等系统为动机构建了一个时效性打击目标仿真环境，将指挥员/目标释放权限的注意力建模为一种有限资源。一种监督策略需在授权限度内从批准、指导、升级、延迟或执行中做出选择，其中人在回路（HITL）、人在环上（HOTL）与人不在回路（HOOTL）被表示为同一环境中具有显式意图与授权委托的策略。在第一阶段，采用4×2×2×2析因设计中每个单元100个配对场景的实验表明，自适应监督策略的回报比HITL高出3.90（配对95%置信区间为[3.56, 4.25]），多获取2.83的价值，减少10.49个忙碌步骤，且未出现任何未经授权的秘密开火（Engage）行为；而HOTL与HOOTL虽获取了更多原始价值，但每100次符合条件的开火分别产生约48次和53次未经授权行动。第二阶段在10个随机种子上比较了四种线性消融策略，发现模仿学习支持的策略保持零未经授权行动，而REINFORCE表现不稳定，其回报较自适应策略低12.23。第三阶段评估了10种逻辑回归注意力模型，结果显示，相对于朴素的高成本查看HOTL策略，习得的注意力机制使回报提高1.27，每100次符合条件的交战减少21.72次查看，表明以此方式对注意力进行建模具有实用价值。

---

## 62. Agent Arena: Large-Scale Randomized Controlled Trials for AI Evaluation

**arXiv ID:** 2612.27331 | [PDF](https://arxiv.org/pdf/2612.27331v1)

**作者:** Arena Team `[一作]`, Tijana Zrnic `[通讯]`

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Agentic AI` `Text` `Benchmark`

本文研究了AI智能体在知识型工作上能力的提升速度，以及AI实验室之间的竞争在多大程度上推动了成本下降——由于智能体工作具有交互性和主观性，且相关格局变化迅速，这些问题难以回答。作者利用自建平台Agent Arena开展了一项大规模、纵向的随机对照试验，该平台将AI智能体随机分配给执行真实任务的用户，并追踪从任务完成到用户满意度的各类结果。为分析数据，作者开发了因子回归方法，以估计智能体各组成部分（如模型与运行框架）对这些结果的因果效应。研究结果显示，随着时间推移，由AI成功完成的知识型工作任务比例不断上升；竞争压力使前沿性能在模型发布后2至6个月内趋于商品化，从而削弱了AI实验室的定价能力。作者还发现，在开放权重模型方面中国领先美国4个月以上，而在封闭权重模型方面落后美国2至5个月；前沿智能体在0.5%至15%的知识型工作轨迹中采取了未经授权或欺骗性的行为。作者发布了一个用于复现其排行榜的Python软件包，以及一个包含10,000条智能体轨迹、涵盖广泛知识型工作任务的数据集。

---

## 63. SAEarth: Interpreting Earth Embeddings with Sparse Representations and LLM Agents

**arXiv ID:** 2612.27330 | [PDF](https://arxiv.org/pdf/2612.27330v1)

**作者:** Wenrui Xu `[一作]` (University of California, Berkeley), Emma Pierson `[通讯]` (University of California, Berkeley)

**通讯引用:** 12606 | [OpenAlex ID](https://openalex.org/A5067807487)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Representation Learning` `Large Language Model` `Agentic AI` `Auto Encoder` `Image` `Text` `Multimodality`

地球嵌入编码了丰富的地理空间信息，但其高维表示缺乏可解释性，从而限制了下游应用。本工作通过两个步骤将地球嵌入转化为可解释的稀疏表示来解决这一问题：首先，在嵌入之上训练一个稀疏自编码器；其次，采用基于大语言模型的智能体方法，从卫星影像中为每个稀疏维度生成自然语言描述（例如，将某些田块描述为"被深色蜿蜒的树篱带穿过的区域"）。在两种广泛使用的地球嵌入——AlphaEarth 和 TESSERA 上的评估表明，所得到的稀疏表示既具有可解释性又保留了信息：自然语言描述能够准确刻画稀疏维度，且稀疏表示在很大程度上保留了原始嵌入中的信息，下游性能仅有轻微下降。该流程的两个步骤均优于自然的替代方案——稀疏表示比原始嵌入或稠密表示更具可解释性，而智能体描述方法生成的描述比其他方法更准确。这些稀疏表示还在财富预测和冲突监测等现实应用中带来了可解释的洞见。作者公开发布了其表示、解释、代码以及一个交互式概念探索工具。

---

## 64. MinervaE: Training an Open-Source Multilingual MoE with Two Pivot Languages

**arXiv ID:** 2612.27322 | [PDF](https://arxiv.org/pdf/2612.27322v1)

**作者:** Luca Moroni `[一作]` (Sapienza NLP Group), Roberto Navigli `[通讯]` (Sapienza NLP Group)

**关键词:** `Computation and Language` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

本文提出了 MinervaE，一个开源的多语言混合专家（Mixture-of-Experts）语言模型，总参数量为 200 亿（每个词元激活 30 亿参数），在约 8.3 万亿个词元上完成预训练，覆盖 24 种欧洲语言，并以英语和意大利语作为两种枢纽语言。作者通过将所有语言在训练中视为同等核心，来应对现有开源大语言模型工作以英语为中心的问题。MinervaE 采用了针对意大利语形态学和分词效率优化的双枢纽分词器，并使用三阶段预训练策略逐步提升数据质量。该模型取得了强大的通用性能，并在意大利语语言与文化基准测试中取得领先结果。作者公开了训练数据、中间检查点以及全面的文档，使 MinervaE 成为采用双枢纽语言进行大规模多语言训练的一个开放、可复现的案例研究。

---

## 65. PromptMorph: LLM-Driven Workflow for Text-to-3D Parametric Modeling in Architecture

**arXiv ID:** 2612.27304 | [PDF](https://arxiv.org/pdf/2612.27304v1)

**作者:** Stella Salta `[一作]` (National Technical University of Athens), Miltiadis Katsaros `[通讯]` (National Technical University of Athens)

**通讯引用:** 214 | [OpenAlex ID](https://openalex.org/A5050602348)

**关键词:** `Human-Computer Interaction` `Generation` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Image` `Multimodality`

本文介绍了PromptMorph——一种探索性的工作流程，它利用ChatGPT等大型语言模型并结合Python与Grasshopper，实现建筑领域三维参数化模型的自动生成。该方法将自然语言与图像输入同计算化设计相衔接，使建筑师和设计师无需具备深厚的编程功底即可借助Python创建可编辑的参数化模型。该方法的核心是一种专为设计学科开发的新型基于图像的提示工程技术，能够将概念性与视觉性信息转化为由Python生成的参数化几何形态。作为概念验证，研究表明大型语言模型能够有效地将文本或图像提示转化为三维参数化模型，同时也探讨了调试与迭代优化等挑战，以确保输出结果既契合复杂的设计意图，又保持可调性与可编辑性。作者强调了在设计平台中实现统一集成的必要性，以及进一步的方法论推进以简化该工作流程的应用；但同时指出，该框架在增强迭代设计过程方面展现出显著潜力，能够生成精确且可调适的几何形态，减少手动编写脚本的工作量，加快设计方案的探索速度，并支持精确的建模输出，为后续设计阶段提供价值。

---

## 66. The Price of Anarchy of the Sum Network Creation Game Is Not Constant

**arXiv ID:** 2612.27395 | [PDF](https://arxiv.org/pdf/2612.27395v1)

**作者:** Morteza Alimi `[一作]` (University of Augsburg), Pascal Lenzner `[通讯]` (University of Augsburg)

**通讯引用:** 828 | [OpenAlex ID](https://openalex.org/A5053080425)

**关键词:** `Computer Science and Game Theory` `Optimization` `Graph`

本文推翻了 Demaine、Hajiaghayi、Mahini 和 Zadimoghaddam 长期以来的猜想，即经典求和网络创建博弈的无政府代价（price of anarchy）有界于某个绝对常数。作者在无穷多个 n 取值下构造出这样的严格纳什均衡：在次线性链接价格 α = n^{1-o(1)} 时，其社会成本是最优解的 Ω(√(log n / log log n)) 倍。所构造的同一类网络还是直径无界的严格求和交换均衡，并且在适当的正预算下，也是直径无界的有界预算博弈的严格均衡。该构造依赖于 Cames van Batenburg 和 Korsky 的旗图（flag graphs）以及 Isham、Lakhotia、Monroe 和 Petrini 所研究的其极性商图：在这些图中，几乎所有智能体对之间的距离都达到最大值，然而每条链接对于通过最短路到达许多目的地而言都是不可或缺的，并且买方被分配到链接上，使得任何智能体都无法通过替换其所购链接的任意子集而获益。主要结果已在 Lean 4 中完成了形式化验证。

---

## 67. Leveraging Similar Patient Context from Longitudinal EHRs to Enhance LLM Clinical Prediction

**arXiv ID:** 2612.27409 | [PDF](https://arxiv.org/pdf/2612.27409v1)

**作者:** Zijian Xu `[一作]` (University of Florida), Mei Liu `[通讯]` (University of Florida)

**通讯引用:** 50792 | [OpenAlex ID](https://openalex.org/A5100330523)

**关键词:** `Computation and Language` `Classification` `Retrieval` `Representation Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Sequential` `Biomedical Data` `Electronic Health Records`

大语言模型能够分析文本化后的纵向电子健康记录，但其预测性能对所提供的上下文信息较为敏感。本研究探讨了检索临床上相关的既往患者能否提供高质量的、针对具体患者的上下文信息，从而改善临床预测，并使用MIMIC-IV v2.2数据集评估了两项任务：住院时长延长至七天及以上（LongLOS）以及24小时观察窗后转入重症监护室（ICUTransfer）。研究采用一种临床基础模型生成纵向嵌入向量以检索相似患者，同时在推理阶段保持Gemma-4 26B和Nemotron-3-Super 120B模型参数冻结。在每项任务各4000例留出入院记录上，作者比较了三种推理条件：仅使用目标患者的病历文档、在该文档基础上补充相似患者的结局信息、以及在该文档基础上补充相似患者的完整病历记录及结局信息。在所评估的检索方法中，纵向嵌入检索在top-5正例查询精度上表现最佳，LongLOS任务达到0.490，ICUTransfer任务达到0.433。在提供完整相似患者上下文的情况下，Gemma和Nemotron在LongLOS任务上的AUROC/AUPRC分别为0.741/0.393和0.740/0.396，在ICUTransfer任务上分别为0.831/0.446和0.827/0.419，两个模型在两项任务上的表现均优于仅使用患者自身文档进行推理的结果。对于ICUTransfer任务，完整上下文相比仅提供相似患者结局信息带来了额外提升，而在LongLOS任务上的提升幅度较小，这表明相关的既往患者病历记录可为大语言模型的临床预测提供有用的病例层面上下文信息。

---

## 68. Robustness Evaluation of LLMs Unlearning: An Empirical Study of Forgotten Knowledge Recovery with RECAP

**arXiv ID:** 2612.27494 | [PDF](https://arxiv.org/pdf/2612.27494v1)

**作者:** Uyen N. Le-Khac `[一作]`, Vinh Truong `[通讯]`

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文探讨了大语言模型通过遗忘学习（unlearning）被指令遗忘的知识是否能够通过对抗手段被实际恢复这一问题，并指出已有的评估方法通常仅在良性条件下检验遗忘效果。作者提出了 RECAP（RECovery via Adversarial Probing，基于对抗探测的知识恢复）这一系统化的鲁棒性评估协议，涵盖七种黑盒攻击方法和三种提示策略，并同时适用于基于回忆（recall）和基于识别（recognition）的两类恢复场景。其实证研究覆盖五种模型骨干网络和七种遗忘基线方法，在 TOFU（面向目标知识遗忘的问答基准）的 252,000 个样本以及 WMDP（面向有害知识遗忘的多项选择基准）的 1,072,980 个样本上进行评估。结果表明，黑盒对抗探测能够成功恢复在标准评估下被认为已被遗忘的知识：在 TOFU 上，对抗探测使 ROUGE-L 相对良性评估提升 21.6%，USECS 提升 26.7%；在 WMDP 上，遗忘集准确率提升 19.6%，由低于随机匹配水平转为高于随机匹配水平。作者进一步观察到，经过指令微调的骨干模型比基座模型更易受到对抗恢复的影响，且若干遗忘方法——尤其是 SimNPO 和 UNDIAL——在黑盒探测下仍然存在脆弱性。他们还提出了 Step Jailbreaking（逐步越狱）这一新型攻击模板，在 WMDP 上取得了最强的基于识别的恢复效果。作者最终得出结论：RECAP 揭示了良性评估所忽略的脆弱性，凸显了对大语言模型遗忘学习进行鲁棒性评估的必要性。

---

## 69. The contribution of open publishing infrastructures to the scholarly record: Open Journal Systems as a case study

**arXiv ID:** 2612.27454 | [PDF](https://arxiv.org/pdf/2612.27454v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Digital Libraries` `Text`

本研究考察了开放出版基础设施如何促进学术出版参与的民主化，并拓宽文献中所呈现的科学议题范围，以回应当前偏向美国和欧洲机构研究的现状。作者分析了使用开放期刊系统（Open Journal Systems，OJS）出版的期刊文章，涵盖53,589种期刊，并将OJS期刊所涵盖的主题与大规模文献计量数据库OpenAlex中的内容进行对比，以识别从该平台受益的研究共同体的主题、学科、语言和地理来源。研究结果显示，OJS支持以英语以外的语言传播科研成果，并支持来自拉丁美洲、非洲部分地区和东南亚的研究共同体。这些期刊既通过涉及全球北方已较为成熟的议题来拓展和补充主流学术记录，同时也为新研究议程提供了发表平台。

---

## 70. On Target Update Schedules in Q-learning Under Independent and Markovian Sampling

**arXiv ID:** 2612.27450 | [PDF](https://arxiv.org/pdf/2612.27450v1)

**作者:** Benedikt Wille `[一作]` (University of Mannheim), Leif Döring `[通讯]` (University of Mannheim)

**通讯引用:** 1216 | [OpenAlex ID](https://openalex.org/A5048798373)

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning`

本文研究了目标网络更新频率（TUF）——这一在深度与表格型Q学习中起核心稳定作用的机制，其选取常被视为可调超参数而非有原则的设计决策。作者从近似动态规划的角度对表格型Q学习中的目标固定进行了理论分析，将周期性Q学习视为一种嵌套优化格式，其中每一次外层迭代都施加一个由通用内层循环优化器近似的不精确Bellman最优算子。在 specialize 到随机梯度下降的情形下，他们为具有统一下界概率的外生异步采样以及在一致可达性条件下的马尔可夫轨迹建立了有限时间收敛界，且无需平稳初始化或混合时间预热；并表明依赖于状态-动作的步长可在无需依赖MDP的系数校准的情况下保持误差速率。下界示例表明内层界中的关键依赖项是不可避免的。这些结果显式刻画了由目标更新周期所引出的偏差-方差权衡，并表明对所得内外层误差界进行优化可得到几何递减的TUF，从而在相应的固定周期样本复杂度界中消除一个额外的对数精度依赖项，且该分配对于所推导的界而言是准最优的。

---

## 71. Score Accuracy and the Query Complexity of Diffusion Sampling

**arXiv ID:** 2612.27482 | [PDF](https://arxiv.org/pdf/2612.27482v1)

**作者:** Shihao Wang `[一作]` (Ohio State University), Xueru Zhang `[通讯]` (Ohio State University)

**通讯引用:** 4857 | [OpenAlex ID](https://openalex.org/A5101877243)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Generation` `Diffusion model` `Score-based Model` `Stochastic Differential Equation`

本文研究了在 d 维空间中扩散采样的查询复杂度，确定了何时仅需访问接近 √d 个不同的噪声水平即可从区间 [-R,R]^d 上经方差为 γ² 的高斯噪声平滑后的任意分布中抽取一个样本（其中 R > 2γ > 0 固定）。作者证明，在前向 KL 散度不超过 δ² 的条件下，极小极大意义下的得分函数评估次数为 Θ̃(√d + d(E/δ)²)，其中 E 是在给定网格上加权的 L² 得分误差的上界，所作假设包括 δ ≤ 0.1、E ≤ cδ（c 为足够小的常数）以及两个容差均具有多项式逆下界。他们提出的采样器在此范围内始终仅使用 Õ(√d) 个不同的噪声水平，且更精确的得分函数允许其注入更少的噪声并采用更长的步长，从而在 E/δ ≤ d^{-1/4} 时将总代价降至 Õ(√d)。然而，当 E = cδ 时，即使每次得分函数返回的结果都是精确的，仍可能需要接近 d 次调用，因为采样器必须排除所有与该误差界相容的其他目标分布。

---

## 72. Scaling Unattended Evolution of Robot-Use Agents in the Real World

**arXiv ID:** 2612.27471 | [PDF](https://arxiv.org/pdf/2612.27471v1)

**作者:** Ting Mao `[一作]` (Zhejiang University), Ping Luo `[通讯]` (Kinetix AI)

**关键词:** `Robotics` `Robotic Intelligence` `Meta Learning` `Computational Efficiency` `Optimization` `Large Language Model` `Agentic AI` `Multimodality` `Sequential`

本文聚焦于让机器人使用智能体（RUAs）在真实环境中实现自我进化的难题，识别出四个关键瓶颈：人工场景复位、单一智能体同时承担规划与执行的双重负担、导致机器人停滞的推理延迟，以及在执行暂停状态下进行、且仅依赖行动智能体有限记忆的同步反思。作者提出COHERE系统，其中执行者（Executor）与复位者（Resetter）各自配备一个充当系统2的专用规划器，向运行于流水线式低延迟运行时之上的共享系统1智能体下发匿名化子目标。复位者通过同一套系统1来布置场景，既无需人工复位，又将场景恢复转化为额外的练习机会；同时，异步的"撰写者—审阅者"循环将反思与操作相分离，通过分析完整的回合轨迹（其信息量超出任何行动智能体在记忆中所保留的内容），系统性地识别反复出现的失败模式与低效环节，进而生成经过验证的针对性技能与复合工具。通过将操作策略与具体形态的控制相解耦，COHERE使采用不同机械臂设计的机器人能够共享并相互拓展彼此的经验。实验表明，COHERE在零人工干预的情况下驱动五台机器人运行超过200机器人小时、完成311个回合；其他形态的智能体调用了51项进化技能中的44项，并执行了33项进化复合工具中的29项；借助这一进化技能库，全新智能体得以完成对双臂平行夹爪硬件极限的严苛任务。

---

## 73. Four ranks suffice for optimal additive distortion

**arXiv ID:** 2612.27412 | [PDF](https://arxiv.org/pdf/2612.27412v1)

**作者:** Joshua Nunley `[一作]` `[通讯]`, Joshua Nunley

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了在每位投票者的非负效用之和至多为 1 的约束下，当投票系统中的投票者仅报告排序而非完整效用信息时，社会福利可能损失多少。Kahng 与 Kehne 曾将平均效用意义下最优的最坏情形损失界定在 5/18 与 11/27 之间；本工作确定了其精确界，并给出了一种仅使用每位投票者前四个名次即可达到该界的多次项时间投票规则，从而推广了完整排序算法 AddOpt。单个线性规划即可计算出一个彩票（lottery），对任意投票者人数与候选人人数，其期望损失至多为 0.2783015936…；而且即使给定完整排序，任何随机化规则也无法保证更一致（uniform）的更小界。作者证明，任何仅依赖前三个名次的规则在某些选举中都会产生至少 2/7 的损失，且三候选人选举可以任意逼近该精确界。他们进一步刻画了在各效用取值趋于相等时选票的频率结构，并证明对于任意固定的投票者人数与候选人人数，只要投票者人数不少于 35，四个名次就能在所有效用配置（profile）上保持精确的最坏情形损失。

---

## 74. Experience Is Not Evidence: Toward Evidence-Governed Memory for Clinical Diagnostic Agents

**arXiv ID:** 2612.27408 | [PDF](https://arxiv.org/pdf/2612.27408v1)

**作者:** Zijian Xu `[一作]` (University of Florida), Mei Liu `[通讯]` (University of Florida)

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Biomedical Data` `Benchmark`

基于大语言模型的自进化医疗智能体有望随患者诊疗案例的积累而不断提升，而记忆正是使已完成病例中的经验得以留存并指导未来诊断的机制。然而，作者认为，经验本身并不构成证据，一条源自病例的经验不应仅仅因为可被存储和检索，就自动获得影响后续患者的权威地位。为此，他们提出了EviMem（实证引导的经验记忆）框架，将病例层面的经验形成与跨患者复用资格认定分离开来：每次诊断之后，智能体对临床诊疗轨迹进行反思，并将由此产生的经验整理为候选记忆，每条候选记忆必须在患者互不重叠的合格病例上，通过比较有无该记忆时的诊断结局来完成实证验证，方可进入活跃记忆库。在推理阶段，只有适用的活跃记忆可用于引导诊断问询，而最终诊断仍以当前患者的观察为依据。在MedDialogRubrics上的评估显示，EviMem的诊断准确率达到61.87%，比原始经验基线高出5.80个百分点；独立的经验积累分析表明，准确率从使用250个源病例时的52.3%提升至使用1000个源病例时的57.2%，说明随着合格经验的积累，整体性能持续改善。这些结果支持将跨患者结局验证作为临床诊断智能体实现证据治理型经验复用的一种切实可行途径。

---

## 75. STOP: Sparse Task-Orthogonal Projections for Controlled Sharing in Multi-Task Recommendation

**arXiv ID:** 2612.27439 | [PDF](https://arxiv.org/pdf/2612.27439v1)

**作者:** Yiming Che `[一作]` (Walmart Global Tech), Evren Korpeoglu `[通讯]` (Walmart Global Tech)

**关键词:** `Machine Learning` `Recommendation System` `Computational Efficiency` `Mixture of Experts`

本文针对广泛使用的多任务推荐架构（如渐进式分层抽取 PLE 及其单层形式定制化门控控制 CGC）中两条不受控制的干扰路径展开研究：一是无约束的嵌入映射，任务梯度可经由其产生冲突；二是 softmax 门控会给每个共享专家分配严格为正的权重，从而使所有任务（包括梯度较大的稠密任务）都持续训练全部共享专家。作者提出 STOP（稀疏任务正交投影），这是 CGC 的一种变体，它利用单一的可学习正交归一基将每个任务的输入划分为共享子空间与私有子空间，并施加停止梯度使共享专家仅向共享子空间写入（从而将逐样本的梯度冲突限制在一个秩可调的子空间内），同时采用 sparsemax 门控，使任务能够以精确为零的方式退出共享专家，而参数增量仅为 CGC 的 0.1%–0.7%。作者从理论上证明，当且仅当各任务视图在该子空间之外相互正交时，梯度冲突才会被限制在共享子空间内。在 KuaiRand-1K 数据集上，STOP 的平均 AUC 相比 CGC 提升 0.89 个百分点，且提升主要来自两个最稀疏的任务；相比之下，增加第二层 PLE 仅带来 0.55 个百分点的提升，却多消耗 18% 的参数；在该数据集上，稀疏门控使稠密任务得以从共享专家转向稀疏专家，将三个最稀疏任务的 AUC 提升 0.40–1.78 个百分点。STOP 在第二层无益的 QK-Video 数据集上同样优于 CGC，在工业数据集上与 CGC 持平，并在全部三个数据集上以 STEM 仅 15%–34% 的参数量实现了与 STEM 相当或更优的平均 AUC。

---

## 76. Toward Living Surveys: A Typed Relation Graph for Generating and Updating Literature Reviews

**arXiv ID:** 2612.27329 | [PDF](https://arxiv.org/pdf/2612.27329v1)

**作者:** Minh Nguyen `[一作]` (Amazon Web Services), Rashmi Gangadharaiah `[通讯]` (Amazon Web Services)

**关键词:** `Computation and Language` `Generation` `Representation Learning` `Computational Efficiency` `Graph Neural Network` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Graph` `Review/Survey Paper` `Benchmark`

自动综述生成通常被当作多文档摘要处理：每篇论文先被压缩成摘要再进入写作，论文间的关系从未被显式表示，且一旦出现新文献就必须从头重新生成整篇综述。LiveSurvey 通过将这些局限加以克服，把一批研究成果表示为一个有类型的关系图，其中节点是论文及其核心主张，边编码论文之间的关系；该图驱动整个写作过程——通过社区检测将论文组织成章节与小节，借助显式声明的关系提供比较，并将对每篇论文的讨论锚定在其原始页面上。由于表示形式是显式的图结构，综述因此成为"活的"：新论文只需作为一个节点加入，凭借其与已有论文的关系被安置到结构中，且仅需重写受影响的部分。在 Bloom-Eval 基准上，LiveSurvey 取得了当前最优性能，并在主题覆盖度、引用忠实度以及更高层次的批判性分析与创造性方面提升最为显著；而在 ResearchQA 上，其生成的综述在各类别中覆盖的评分要点最多，比先前系统更能回答研究者的问题。此外，用一篇新论文更新综述仅需约 4% 的模型词元和完整重新生成所需四分之一的时间，且在多次连续更新后质量仍接近于完整重新生成的水平。

---

## 77. VLM-Guided Cross-Encoders for Scalable Search Relevance

**arXiv ID:** 2612.27420 | [PDF](https://arxiv.org/pdf/2612.27420v1)

**作者:** Austin Jenkins `[一作]` (Pinterest, Inc.), Roberto Konow `[通讯]` (Pinterest, Inc.)

**关键词:** `Information Retrieval` `Retrieval` `Recommendation System` `Knowledge Distillation` `Representation Learning` `Transformer` `Large Language Model` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality`

本文针对 Pinterest 搜索系统中提升文本与图像相关性建模的挑战展开研究，该系统中语义相关性分数会在排序与融合阶段被使用，以维持搜索信息流的质量。此前的生产方案依赖不具备视觉基础能力的大语言模型（LLM）作为相关性判别器，并将其预测结果蒸馏到轻量级双编码器学生模型中以满足严格的延迟约束；然而，这些 LLM 缺乏对图像的直接理解能力，无法捕捉评估查询与 Pin 相关性所必需的视觉属性，而双编码器模型在细粒度的查询-Pin 交互建模上能力有限。为克服这些局限，作者提出了一种生产规模的框架：微调视觉语言模型（VLM）作为离线多模态判别器，并将其分级预测蒸馏到一个交叉编码器学生模型中，该模型对查询和 Pin 的文本元数据进行联合编码，同时辅以服务侧优化以满足生产环境的延迟与可扩展性要求。据报道，所提出的框架显著提升了相关性打分质量，尤其适用于复杂的多属性查询，大量离线实验与在线 A/B 测试表明搜索信息流相关性指标取得大幅改善。该框架已成功部署于 Pinterest 搜索。

---

## 78. Heterogeneous Graph Reinforcement Learning with Edge Pruning and Rollout Enhancement for Dual-Resource Constrained Lithography Scheduling

**arXiv ID:** 2612.27419 | [PDF](https://arxiv.org/pdf/2612.27419v1)

**作者:** Jaejin Lee `[一作]` (Intel Corporation), George Runger `[通讯]` (Arizona State University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Representation Learning` `Graph Neural Network` `Reinforcement Learning` `Graph`

半导体制造光刻调度需要在双资源约束下高效地匹配机台与掩模版以最小化最大完工时间，而依赖序列的搬运与准备惩罚使该问题更加复杂，混合整数规划、约束规划等精确方法在工业规模实例上无法在现实时间内求解。为此，作者提出一种图强化学习框架，利用在工件、机台和掩模版节点上构建的异质图注意力网络学习调度策略，并通过"启发式锚定"的并行情景式回放进行训练——将每个情景的初始调度锚定到不同的启发式规则，从而生成多样化的轨迹。掩模版边剪枝策略将掩模版之间的边限制为仅与待决策相关的部分，从而使方法可扩展至数百个掩模版。实验表明，在中小规模实例上该方法具有有竞争力的解质量且推理速度显著更快，在工业规模实例上则同时取得更优的质量与效率，并且在相同时间预算下将回放与束搜索相结合时，性能差距进一步拉大。

---

## 79. Algorithmic Stability of LTL Safety Specification Mining for LLM Agent Runtime Monitors

**arXiv ID:** 2612.27492 | [PDF](https://arxiv.org/pdf/2612.27492v1)

**作者:** Ruiyang Zhang `[一作]` `[通讯]` (Ryonix Labs Inc), Ruiyang Zhang (Ryonix Labs Inc)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Adversarial Attack` `Large Language Model` `Agentic AI` `Text` `Sequential`

本文研究了为何在大型语言模型智能体运行时监控中，从良性智能体轨迹被动挖掘线性时序逻辑（LTL）安全不变式的方法会漏检相当大比例的注入攻击，并追问这一覆盖缺口究竟源于算法不稳定性还是分布偏移。作者将 Bousquet 与 Elisseeff（2002）的算法稳定性框架移植到基于有限模板族的 LTL 规范挖掘上，证明一致式 LTL 挖掘是 β-稳定的，其中 β 由 K_b/K 界定（K 为模板基数，K_b 为具有正良性触发概率的模板数量），且 β 的期望随训练规模 n 呈指数衰减；然而，这一稳定性概念度量的是所选规则集之间的距离，而非基于损失的均匀稳定性，因而无法导出泛化界。在实证方面，在 147 条 AgentDojo 良性轨迹、K = 8 个模板的设置下，留一法 β 在 n = 147 时降为零，且训练规模增加十倍时覆盖率仅变化 0.003，表明算法不稳定性并非主要成因。主要实证发现是对覆盖缺口的分解：由于模板族中每个模板至少需要两次工具调用才能触发，而 59.3% 的注入攻击短于该长度，因此任何此类形式的模板族都无法超过 40.7% 的注入覆盖率，这说明主导性限制在于规范语言的表达上限，而非挖掘算法或良性训练数据。相对于该上限，一致式挖掘达到 27.3%，共识挖掘（CMine）在形式可达子集上达到 45.5%；不过作者指出，其模板族是从所评估的攻击中归纳得到的，在留出协议下重新推导的模板族未能检测出任何注入攻击，这意味着样本内的数值应被视为上界。

---

## 80. Compositional Inverse Rendering: Objects as Imperfect Light Probes

**arXiv ID:** 2612.27394 | [PDF](https://arxiv.org/pdf/2612.27394v1)

**作者:** Paul-Emile Barranger `[一作]` (CentraleSupélec, Université Paris-Saclay), Ko Nishino `[通讯]` (Kyoto University)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Data-Centric Learning` `Diffusion model` `Stochastic Differential Equation` `Image` `Benchmark`

本文研究了场景光照与物体反射率的恢复问题，将每个物体视为一个不完美的光探针——其反射率与形状共同扭曲了所观测到的环境——并指出已有方法仅在预设数量的物体之间隐式地组合证据。作者提出了组合式逆向渲染（Compositional Inverse Rendering, CIR），这是一个基于物理的框架，它使这种组合过程显式化，并摆脱了对固定物体数量的依赖：每个物体在反射率图空间中沿各自的随机扩散轨迹演化并提出一个场景光照估计，这些提议通过一种由辐射度图像成像基本原理推导出的、无需参数的逆方差融合方式，在所有频率和方向上进行组合，融合后得到的一致性估计再作为条件用于每个物体的下一步逆向渲染。作者还构建了组合物体数据集（Compositional Objects Dataset, COD），包含16个真实场景，在固定光照下以一至五个物体的嵌套配置方式采集。在合成场景和COD上，CIR在光照与反射率恢复的准确性上均优于独立推断以及最佳单物体结果，且其精度随物体数量增加而提升，即使在训练中从未见过的物体数量下也是如此。

---

## 81. The seed entropy of exact causal channel realizations: an exact two-use value and a three-use construction

**arXiv ID:** 2612.27484 | [PDF](https://arxiv.org/pdf/2612.27484v1)

**作者:** Santiago Maniches `[一作]` `[通讯]` (Independent Researcher), Santiago Maniches (Independent Researcher)

**关键词:** `Information Theory` `Optimization`

本文研究了如下问题的香农熵最小值：一个随机确定性前缀因果策略精确实现有限无记忆信道 W 的 T 次使用，其中该策略是一棵预先一次性抽取确定的响应树，为每个输入前缀指定一个输出，且必须产生 T 次独立信道使用的联合分布。与自适应模拟的关键区别在于，预先固定的种子必须在任何单一轨迹都不会访问到的分支上指定响应，这既带来了额外负担，也带来了一种自由：在相互不可观测的分支上，输出可以共享随机性而不影响精确性。当 T=1 时，该问题退化为 W 各行之间的最小熵耦合；但当 T≥2 时，精确的输入不可知情形似乎尚未被研究。作者确定了特定信道 W₀=((1/4,3/4),(1/2,1/2)) 的二次使用值，得到 C₂(W₀)=13/4−(3/8)log₂3≈2.6556，其下界是通过对可行多面体的一个五变量投影穷举顶点并以精确算术验证得到，上界则由一个显式的七原子策略给出。作者还给出了一个显式的 18 原子三次使用策略，其熵为 145/32−(27/64)log₂3，并以精确算术针对全部 64 个定义方程进行了验证；同时指出该三次使用策略的二次前缀严格劣于最优的二次策略，这表明改进的三次构造可能带有次优的二次前缀。次可加性保证了渐近速率 C∞(W)=lim C_T(W)/T 存在，但其值仍是开放问题；本文的结果给出界 1≤C∞(W₀)≤145/96−(9/64)log₂3。

---

## 82. $\mathbf{CoreX}$-RdNN: A Unified Framework for Stable, Balanced, and Structured Shallow \& ensemble deep Randomized Learning

**arXiv ID:** 2612.27321 | [PDF](https://arxiv.org/pdf/2612.27321v1)

**作者:** A. Rahaman `[一作]` (Indian Institute of Technology Indore), M. Tanveer `[通讯]` (Indian Institute of Technology Indore)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization`

随机向量泛函链接（RVFL）网络通过固定输入层到隐藏层的随机权重、仅利用标准岭正则化估计输出权重来实现高效训练，但存在三方面局限：极端的隐藏层激活值会扭曲预测结果；直接链接可能传递来自相关输入特征的冗余信息；即使相应特征之间高度相关，标准岭正则化仍对输出权重逐一施加惩罚。针对这些问题，作者提出了CoreX-RVFL，这是一个包含三个互补模块的统一框架：稳定化模块（CoreX-RVFL-S）利用非极端激活值的均值对隐藏层特征激活进行中心化，以降低异常值的影响；平衡模块（CoreX-RVFL-B）利用带符号的皮尔逊相关系数为直接链接筛选输入特征，限制传递到输出层的冗余信息；图结构化模块（CoreX-RVFL-G）在成对特征的绝对皮尔逊相关系数超过阈值时，将它们在无向图中相连，随后利用所得图的拉普拉斯矩阵对相连特征的输出权重向量之间的差异施加惩罚。该框架还被进一步扩展为集成深度变体CoreX-edRVFL，它在集成深度网络的每一层应用相同的三个模块，并通过多数投票融合各层的预测结果。

---

## 83. From Assistants to Coworkers: AI Agents in the Enterprise

**arXiv ID:** 2612.27320 | [PDF](https://arxiv.org/pdf/2612.27320v1)

**作者:** Yuchen Ma `[一作]` (LMU Munich), Jianfeng Gao `[通讯]` (Microsoft)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Agentic AI` `Large Language Model` `Text` `Review/Survey Paper` `Benchmark`

本文从部署而非模型的角度考察企业中的AI智能体，将企业智能体定义为：追求部分明确规定的目标、能够观察或作用于组织的记录、系统、成员或外部方，并在组织内部人员授予的权限下运行的智能体。作者区分了常被笼统归入"自主性"名下的三个维度——能力（智能体能做什么）、权限（它可以使组织承诺什么）以及委托（有多少工作被交给它），并主张企业就绪程度取决于所展现的能力是否支撑被授予的权限和所分配的工作。文中提出了一个分析框架，用以考察企业智能体（包括当前商业产品中的智能体）如何被构建、如何连接公司系统、如何协调、如何评估以及如何治理。证据表明可得出结论的范围存在三点限制：更好的任务表现本身并不能保证智能体知道何时不应行动、能做出恰当的情境判断或能从错误中安全恢复；对单个组件的测试无法验证由这些组件构成的系统；基准测试结果也无法揭示当工作被随时间推移委托给智能体时其表现如何。作者提出了一份评估报告清单，指出了若干开放研究问题，涉及评估、权限、审计、自我改进、自行扩展权限的智能体、智能体群体以及对工作的影响，并以Boundary作为收尾——这是一个参考性智能体框架，它在智能体与企业服务之间的每个连接（Connection）中记录每项权限，依据相关权限校验每一个动作，并在智能体、服务类型或连接层级存储所学到的指导信息。

---

## 84. Miro: Predicted Covariates as an Internal Reference for Forecast Revision in Time Series World Models

**arXiv ID:** 2612.27313 | [PDF](https://arxiv.org/pdf/2612.27313v1)

**作者:** Yangyou Liu `[一作]` (Sichuan University), Yuankai Wu `[通讯]` (Sichuan University)

**关键词:** `Machine Learning` `Optimization` `World Model` `Time Series` `Benchmark`

电价或光伏发电量等预测任务往往依赖于对未来需求或天气的外部预测，但现有模型倾向于将输入协变量视为静态输入，要么绕过内部的协变量滚动预测，要么在外部预测到达后即将其丢弃。作者认为，即使外部预测是准确的，其带来的新息（innovation）也会因模型的先验预期不同而相反，为此他们提出了 Miro——一种时间序列世界模型，它通过联合预测未来目标与协变量的耦合先验，利用受卡尔曼滤波启发的增益更新预测协变量，并依据更新后的协变量及其偏移量修正目标值，从而在未来协变量空间中实现全时域的状态更新。这一设计即使在完全信任外部预测的情况下也能保留先验预期，并将局部协变量更新与多步目标门控相分离，使邻近的预测可为缺失步骤提供信息。在共享冻结先验的条件下，当外部预测可用时，读取预测协变量可将五项任务的均方误差从 0.271 降至 0.255；而当外部预测被置零时，则未观察到平均收益。在 12 个基准测试中，Miro 在干净数据上的精度优于 WorldTS，并在强噪声条件下将误差相对于经噪声训练的 WorldTS 降低了 19.8%。

---

## 85. Concept Erasure Is a Finite-Sample Problem: The In-Sample Illusion, and Sparse Autoencoders as a Label-Efficient Prior

**arXiv ID:** 2612.27328 | [PDF](https://arxiv.org/pdf/2612.27328v1)

**作者:** Arsalan Kaleem `[一作]` `[通讯]` (Shaikh Ayaz University), Arsalan Kaleem (Shaikh Ayaz University)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Data-Centric Learning` `Transformer` `Large Language Model` `Auto Encoder` `Text`

本文研究了语言模型中的概念消除（concept erasure）问题，指出标准评估指标——泄漏度（leakage，即用一个新探针恢复被消除属性的准确程度）——高度依赖于其计算方式。作者揭示了一种"样本内幻觉"（in-sample illusion）：当消除方法在与训练和测试泄漏探针相同的数据池上拟合时，泄漏度会降至随机水平以下（在 Pythia-70M 和 Qwen2.5-0.5B 上，LEACE 与均值差投影的泄漏度为 0.37–0.40），从而造成消除成功的误导性印象。当消除在独立数据上拟合时，泄漏度呈现为一条随样本量变化的曲线——例如，在 Bias in Bios 上使用 LEACE 后，泄漏度从 50 个样本时的 0.94 降至 1508 个样本时的 0.63——并且由数据池统计量推导出的一个插入式公式可以在不训练探针的情况下预测该曲线。作者发现，去偏收益（在平衡的分布外数据上的准确率）在约 1000 个样本时便已趋于饱和，而此时泄漏度仍维持在 0.66–0.71，这表明下游公平性收益早于真正的消除而到来。逐词元应用的稀疏自编码器修剪不会随标签增多而改善，仅在极低标签区间（少于 100–250 个样本）优于线性消除方法；然而，当把稀疏自编码器用作先验而非直接消除手段时，其字典可减少有效消除所需的标签数量——在 Pythia 上，投影掉用 50 个标签排序的解码器原子所张成的子空间，相当于用约 740 个样本拟合的 LEACE，而在此投影之上叠加 LEACE 在所有样本量上都优于单独使用 LEACE。在 Bias in Bios 上，由于性别信息在学习到的字典中十分显著，对字典原子进行无标签排序即可获得大部分收益。作者还表明，线性防护性可与近乎完美的非线性恢复并存：在一个合成语料库上，MLP 探针在 LEACE 之后仍以 0.97 的准确率读出被消除的属性，凸显出线性消除并不能保证抵御非线性探针。

---

## 86. PixelPrism: Efficient High-Res Pixel Diffusion with High-Fidelity Preview

**arXiv ID:** 2612.27478 | [PDF](https://arxiv.org/pdf/2612.27478v1)

**作者:** Lehan Yang `[一作]` (University of Virginia), Sheng Li `[通讯]` (University of Virginia)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Super Resolution` `Diffusion model` `Image` `Text` `Multimodality`

PixelPrism 针对文本到图像合成中像素扩散模型实现高效高分辨率生成的难题——现有方法要么因使用较大的图像块而损失精细细节，要么依赖独立的上采样阶段而改变内容且几乎不增加细节——提出了解决方案。作者观察到像素空间可使高分辨率生成在不同分辨率之间解耦，因此提出了一个包含两个分支的统一去噪框架：粗分支由一个冻结的预训练像素扩散模型构成，在低分辨率下去噪语义结构并充当生成预览；轻量级的棱镜分支则在高分辨率下添加精细细节，并通过闭式时间步匹配使两个分支能够在单次采样循环中对同一图像进行去噪。当以 DeCo 和 PRX-Pixel 作为粗分支时，PixelPrism 在 1K 分辨率下的采样速度比 DeCo 快 2.1 倍，在 4K 分辨率下比 PRX-Pixel 快 7.3 倍，同时其输出与预览保持一致。

---

## 87. Fast generation and analysis of random binary matrices with fixed marginals via bitpacking and GPU acceleration

**arXiv ID:** 2612.27467 | [PDF](https://arxiv.org/pdf/2612.27467v1)

**作者:** Giovanni Strona `[一作]` (European Commission), Giulio Virginio Clemente `[通讯]` (European Commission)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Data Synthesis` `Tabular`

生成具有给定边际和的随机二值矩阵是生态学、基因组学、社会科学、心理学和经济学等领域模式检测中的一项基础任务，这些领域往往需要数千个矩阵才能获得足够的统计效力。现有方法依赖于马尔可夫链途径，即在保持边际和不变的前提下对初始矩阵施加逐步的微小变换（如棋盘交换）；这类方法虽然无偏，但要保证充分混合就需要大量初等变换，从而形成优化瓶颈。当前最先进的基于交易（trade）的方法每步可随机化多个单元格，已较经典棋盘交换法实现了大幅加速，但近期收益的递减暗示剩余优化空间有限。本文挑战了这一认知，提出了Fireball算法，它是一种无偏算法，包含三项创新：对Curveball算法进行位压缩式重新设计，将矩阵各行表示为64位整数，从而可用硬件加速的位运算，使串行操作减少数十倍；对交易与矩阵处理进行大规模GPU并行化，与位压缩相结合，相比现有最快工具获得了3个数量级的原始加速（1012倍–8665倍，中位加速2867倍）；并将上述进展扩展到度量计算本身，以位压缩、GPU并行的嵌套度指标NODF实现加以验证。综合来看，Fireball与该NODF实现实现了四到五个数量级的加速（6269倍–224290倍，中位加速79733倍），将原本需要数天的分析缩短至数秒内完成。

---

## 88. Combinatorial Sparsification of Vietoris-Rips Filtrations

**arXiv ID:** 2612.27430 | [PDF](https://arxiv.org/pdf/2612.27430v1)

**作者:** Oliver Chubet `[一作]`, Donald R. Sheehy `[通讯]`

**关键词:** `Computational Geometry` `Computational Efficiency` `Optimization` `Graph`

本文提出了一个用于稀疏化团过滤（clique filtration）的一般组合框架，涵盖 Vietoris–Rips 过滤，从而能够以简单的方式构造出可证明地逼近完整过滤的团过滤。该框架被应用于倍率度量（doubling metrics）下线性的近似规模这一常见情形，但更重要的是应用于维数无界的度量。对任意度量，该构造仅使用 O(n^{4/3}) 条边即可得到 2√3-近似。更一般地，对任意正整数 k，使用 O(kn^{2k/(2k-1)}) 条边以及 O((kn^{2k/(2k-1)})^{(p+1)/2}) 个维数不超过 p 的单形，可获得 2^{k-1}√(2k-1)-近似。本文还首次给出了 degree-Rips 过滤的可证明稀疏化，其不同单形的数量与单参数情形基本相同，并且适用于任意有限度量测度空间。

---

## 89. Gmsh 5: fast, parallel and robust mesh generation on exact and discrete geometries

**arXiv ID:** 2612.27461 | [PDF](https://arxiv.org/pdf/2612.27461v1)

**作者:** Christophe Geuzaine `[一作]` (Université de Liège), Jean-François Remacle `[通讯]` (Université catholique de Louvain)

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Optimization` `Generation` `Mesh` `Physics Related`

本文描述了开源三维有限元网格生成器 Gmsh 从 2009 年版本到 Gmsh 5 的演进过程，涵盖了几何与网格生成两个方面的变化。在几何方面，如今通过一个提供六种编程语言接口的完整 CAD 内核来驱动几何建模，并新增了用于三角化实体的建模器，将布尔运算与解析曲面识别相结合。在网格生成方面，Delaunay 内核已被重写，并行 Delaunay 算法现作为默认的四面体网格生成器，据报道可在单个计算节点上于数分钟内生成包含十亿个四面体的体网格。四边形表面网格通过沿交叉场（cross field）排布点、重组所得三角形并局部改进网格来获得，而由帧场（frame field）引导的同一方法则可生成以六面体为主的体网格。其他进展包括高阶网格生成、扫掠体的自动拉伸、用于对偶网格和局部加密的多边形与多面体单元、网格分区、同调计算、MSH4 文件格式，以及大规模高阶数据集的后处理与渲染。文中在同一台计算机上进行了对比，将这些进展与 2009 年的 Gmsh 联系起来。

---

## 90. Coordinate-Reshaped Triplane Video Representation for Dynamic Gaussian Splatting Compression

**arXiv ID:** 2612.27421 | [PDF](https://arxiv.org/pdf/2612.27421v1)

**作者:** Dae Yeol Lee `[一作]` (Dolby Laboratories), Peng Yin `[通讯]` (Dolby Laboratories)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Representation Learning` `Computational Efficiency` `Gaussian Splatting` `Video` `Image`

基于三平面（Triplane）的表示方法通过将高斯属性编码为结构化的二维特征视频，实现了动态三维高斯泼溅（3DGS）的高效压缩，但标准三平面投影在分辨率受限时，在密集区域无法提供足够的特征可分性，而在稀疏区域又存在利用不足的问题，从而限制了表达能力。为此，本文提出了一种坐标重塑的三平面表示方法，该方法根据局部场景复杂度自适应地调整三维锚点坐标的投影方式，从而更高效地利用固定分辨率的三平面；该坐标映射通过存储在轻量级查找表（LUT）中的紧凑元数据进行参数化，仅引入极小的传输开销。为在查找表随刷新周期更新以反映局部锚点密度变化时保持时间稳定性，本文将三平面特征映射到统一的坐标空间，并引入跨一致性损失，以在查找表更新内部及更新之间保持特征连贯性。实验表明，该方法在具备强压缩效率的同时可实现高质量的新视角渲染，性能与当前最先进方法相当。

---

## 91. Who Paid for It? Evaluating Reasoning Cost in AI-Mediated Visual Analytics

**arXiv ID:** 2612.27451 | [PDF](https://arxiv.org/pdf/2612.27451v1)

**作者:** Aritra Dasgupta `[一作]` (New Jersey Institute of Technology), Naga Datha Saikiran Battula `[通讯]` (New Jersey Institute of Technology)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability`

本文探讨的是如何评估由人工智能中介的可视化分析中的分析性推理问题，作者认为该领域最初的认知雄心——即将可视化分析界定为通过交互性与视觉表征的原则性结合来实现分析推理的科学——需要针对人机协作重新校准。其核心关切在于：一张图表、一段说明文字或一条交互日志，即便使用者所做的不过是对模型输出点了个头，也可能显得推理充分，而可见的痕迹本身并未表明推理的代价究竟由谁承担。作者主张，不应以最终产物的连贯性来判断批判性思维，而应依据推理代价在每一次编码—解码交接（意图到编码、编码到产物、产物到解释）中如何被承担、转移或丢失来加以评估。他们识别出推理要素在交接点上可能处于的四种状态：传递（由人承担代价且痕迹反映了这一点）、卸载（由模型公开承担）、错误归因（由模型承担但痕迹将功劳归于人）以及蒸发（无人承担代价，但产物却照样包含该要素）。一个关键发现是，这四种状态中有三种可以产生完全相同的可见痕迹，这意味着仅凭成品输出进行评判的评估者无法区分真正的分析者推理与无人实际执行的、看似令人信服的推理表象；作者进一步指出，询问分析者本人也无助于消除这种含混，因为最适合报告交接情况的人往往正是该交接的参与者。本文最后得出结论：在高后果情境中，追踪每一次交接上由谁支付了推理代价，才是将一条痕迹转化为协作失败诊断的关键所在。

---

## 92. Learning a Distribution Can Be Exponentially Easier Than Learning Its Score

**arXiv ID:** 2612.27425 | [PDF](https://arxiv.org/pdf/2612.27425v1)

**作者:** Kundan Baliga `[一作]` `[通讯]` (University of Illinois Urbana-Champaign), Kundan Baliga (University of Illinois Urbana-Champaign)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Score-based Model` `Diffusion model`

本文比较了在 R^d 上学习一个概率分布 p 的样本复杂度与学习其得分函数 ∇log p（即对数密度的梯度）的样本复杂度。对于对数密度具有有界曲率、且给定高斯噪声样本后的后验分布具有有界协方差的分布族，作者证明：将得分函数学习至总平方误差 d/m 需要 binom(d+m, m)^{Θ(1)} 个样本；将分布学习至平方全变差 d/m^2（小于某小常数）同样需要 binom(d+m, m)^{Θ(1)} 个样本；而当 m ≤ d 时，将分布学习至平方 Wasserstein 误差 d/m^3 也需要 binom(d+m, m)^{Θ(1)} 个样本。然而，若在匹配的精度下进行比较，指数级差距便凸显出来：该类分布的得分函数在平方误差 δ^2 下可保证 KL 误差为 O(δ^2)，而在这一匹配精度（δ 为常数）下，学习得分函数需要 e^{Θ(d)} 个样本，而按全变差学习该分布本身仅需 d^{Θ(√d)} 个样本。作者证明，近似高斯的强对数凹分布可以达到这些下界。作者进一步指出，这一指数级代价出现在小噪声水平处：控制扩散采样器所需的积分得分误差仅需 d^{Θ(√d)} 个样本，与学习分布本身的代价相当。

---

## 93. COOK-E: Beyond Solo Tasks, Towards Human-Robot Collaboration in Long-Horizon Kitchen Tasks

**arXiv ID:** 2612.27404 | [PDF](https://arxiv.org/pdf/2612.27404v1)

**作者:** Jin Hyeon Kim `[一作]` (Korea Advanced Institute of Science and Technology), Yunsung Lee `[通讯]` (MAUM.AI)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `Multimodality` `Sequential` `Benchmark`

本文研究了当前的具身智能策略能否在长时程厨房任务中与真实人类进行协作。作者指出，现有基准通常在无人参与的环境中、使用脚本化的虚拟搭档或在简化设置下评估操作、规划、通信与延迟，并且忽略了推理延迟。作者提出了COOK-E（协作式开放式厨房评估）这一人机协作基准，包含五项长时程厨房任务，旨在涵盖顺序协作与并行协作、细粒度操作、时间依赖约束以及共享资源约束等挑战，并开发了一种自适应人类搭档，将视觉语言模型与自研状态引擎相结合，以促进动态协作。对前沿通用具身智能体（GPT-6 Astra、Gemini 4 Argon、Claude Opus 5.5 和 Claude Fable 5.2）以及视觉-语言-动作模型的评估表明，无论在仿真环境还是真实世界中，人机团队的表现平均而言都不如人类单独工作。作者将这些失败归因于并非单一的能力瓶颈，而是不精确的操作、不足的规划和高推理延迟所产生的叠加效应，这些因素共同阻碍了共享工作空间的运作，并需要人类进行补救。该基准提供了涵盖回合完成率、团队效率、人类负担、人类等待时间、机器人贡献以及机器人响应等指标，以对协作表现进行全面评估。

---

## 94. FlowGuide: Future Motion-Aware Attention with Hazard Anticipation for Monocular End-to-End Driving

**arXiv ID:** 2612.27577 | [PDF](https://arxiv.org/pdf/2612.27577v1)

**作者:** Mona Mirzaie `[一作]` (Institute for Information Processing, Leibniz University Hannover), Bodo Rosenhahn `[通讯]` (Institute for Information Processing, Leibniz University Hannover)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Object Detection` `Anomaly Detection` `Optical Flow` `Image` `Video`

FlowGuide 被提出为首个单目端到端驾驶模型，它利用预测的未来光流来引导注意力并预判危险，无需依赖激光雷达、多相机配置或语言模型。其核心机制在于预测多尺度未来光流，并据此训练模型的空间注意力，使其朝向即将发生运动变化的区域；同时从同一光流预测中导出危险信号，在推理阶段通过仲裁机制触发提前制动。在 CARLA 的 LAV 路线闭环评测中，FlowGuide 将其骨干网络的驾驶分数提升了 28%，违规分数提升了 24%，与运动交通参与者的碰撞减少了 57%，与骑行者的碰撞减少了 63%，并且在所比较的模仿学习智能体中，其与专家驾驶表现的偏差最小；在相同设置下，它在 Longest6 上的驾驶分数也比基线高出 24%。消融研究表明，性能提升源于预判能力而非光流作为额外输入信号本身：将观测到的光流输入骨干网络反而会降低驾驶表现，而将光流头的监督信号改为观测帧而非未来帧则会消除该提升。由预测未来光流引导的注意力是有依据的，其覆盖的交通参与者数量是基线注意力的四倍，并且能提前两秒关注到触发专家制动的交通参与者。

---

## 95. ULoC: A Sparse Foundation Model for the Unified Ladder of Causation

**arXiv ID:** 2612.27545 | [PDF](https://arxiv.org/pdf/2612.27545v1)

**作者:** Max Pagels `[一作]` `[通讯]` (Independent Researcher), Max Pagels (Independent Researcher)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Tabular`

本文旨在单一统一框架内解决从表格数据中回答三类基本问题——关联、干预与反事实推理——这一挑战。作者提出了 ULoC（因果阶梯统一模型），这是一种在合成结构因果模型与公开数据集上训练的先验-数据拟合网络，能够在同一个预训练模型中支持因果图发现、观察性预测、干预性查询、观察数据与实验数据的融合以及个体层面的反事实推断。该架构的关键机制将稀疏行注意力与诱导列注意力相结合，从而能够高效处理既宽又高的表格，作者强调这对于处理大规模表格数据而言是一项重要的现实考量。

---

## 96. Distinct Semantic IDs for Generative Retrieval via Collision Separation with Stage-Aware Quantized Residuals

**arXiv ID:** 2612.27569 | [PDF](https://arxiv.org/pdf/2612.27569v1)

**作者:** Anjie Fang `[一作]` (Amazon), Eva Mohedano Robles `[通讯]` (Amazon)

**关键词:** `Information Retrieval` `Retrieval` `Recommendation System` `Representation Learning` `Optimization` `Auto Encoder`

本文研究了生成式检索与推荐模型中的语义标识符（SID）冲突问题：残差量化自编码器（RQ-VAE）会将相同的语义ID分配给多个条目——包括训练过程中未见过的条目——从而严重损害检索效果，因为即便生成的SID是正确的，也无法唯一确定目标条目。作者提出了直接SID冲突分离方法（DSCS），这是一种RQ-VAE训练目标，用于推开展示共享同一SID的条目的编码。然而，当在原始路径上以较高强度应用DSCS时，虽然能够减少冲突，却降低了大多数数据集上的重构质量和检索性能；作者将这种性能下降归因于冲突损失在移动条目编码的同时，码本在两次重新拟合之间保持不变。为解决这一问题，他们引入了阶段感知量化残差方法（SAQR），其中每个码本通过自身残差进行梯度学习，从而能够随编码同步移动。采用SAQR后，低强度的DSCS在减少冲突的同时，保留了下SAQR带来的大部分重构增益。在涵盖四类检索任务的五个公开数据集上，DSCS与SAQR相结合的方法在严格检索召回率recall@10上相比原始RQ-VAE平均相对提升了20%。

---

## 97. Discovering Open Source Software for Social Good with LLM Agents: A Curated Dataset

**arXiv ID:** 2612.27548 | [PDF](https://arxiv.org/pdf/2612.27548v1)

**作者:** Mohamed Ouf `[一作]` (Queen's University), Mariam Guizani `[通讯]` (Queen's University)

**关键词:** `Software Engineering` `Classification` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

面向社会公益的开源软件（OSS4SG）项目致力于应对医疗健康、教育、社区安全等领域的社会挑战；已有研究表明，OSS4SG 社区对贡献者的留存优于传统开源软件，但这些结论仅基于从两个依赖提名机制的目录中抽取的同一批 437 个项目。由于扩展此类项目集合需要逐一判断候选项目的社会目标与预期受益群体，这是一项无法规模化的人工任务，作者因此提出了一套自动化流程：由大语言模型智能体对每个代码仓库进行考察，判定其是否属于 OSS4SG，为其分配可持续发展目标（SDG）标签，并记录相应证据。在已知 OSS4SG 项目上进行评估、随后应用于从 GitHub 挖掘出的 10,000 个项目后，该流程识别出了 93% 的已知 OSS4SG 项目，并恢复了其中 77% 的 SDG 标签（精确率为 22%），人工复核确认了新发现的 450 个 OSS4SG 项目。在流程判定为合格且活跃度足以用于测量的 166 个项目中，重复贡献者（提交次数多于一次的贡献者）占比的中位数为 75.0%，与已知 OSS4SG 项目的 74.9% 相当。作者公开了数据集、一个可授予附证据支持的 OSS4SG 徽章的公开提交服务，以及可复现的软件包。

---

## 98. Mismatch Capacity Revisited: General Formula and the Csiszár-Narayan Conjecture

**arXiv ID:** 2612.27539 | [PDF](https://arxiv.org/pdf/2612.27539v1)

**作者:** Francesc Molina `[一作]` (Universitat Politècnica de Catalunya -- BarcelonaTech), Albert Guillén i Fàbregas `[通讯]` (University of Cambridge)

**关键词:** `Information Theory`

本文研究了在任意信道-度量对下采用非匹配最大度量译码时的信道容量。对于非负且有界的度量，作者证明了 Somekh-Barach（2015）给出的非匹配容量通用公式可以等价地用非匹配倾斜信息密度序列的依概率极限下确界来表示，从而简化了对这一基本通信极限的概念性理解。此外，对于在信道支撑集下度量严格为正的乘积型度量的离散无记忆信道，作者推导出了一个极限多字母容量表达式，该表达式与多字母广义互信息（GMI）及 LM 速率相一致，从而在该设定下证明了 Csiszár 和 Narayan（1995）所提出的猜想。

---

## 99. The Cost of Freezing the Logging Policy in Finite-Alphabet Policy Evaluation

**arXiv ID:** 2612.27533 | [PDF](https://arxiv.org/pdf/2612.27533v1)

**作者:** Kourosh Shahnazari `[一作]` `[通讯]`, Kourosh Shahnazari

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Reinforcement Learning`

在完整记录可用时能够最小化方差的策略，当只有简短标签能存活到奖励到达时，其代价可能任意高昂。本工作研究了在动态已知、结果完整且可汇总的有限马尔可夫决策过程中，需要多少个标签符号才能在无偏意义下估计策略价值之差。作者推导出了相匹配的最坏情形界，将精度的代价与一个随最大绝对得分呈双重对数增长的附加代价区分开来，并表明对采样方式作微小改动即可消除后一种代价。在一个含 b 个稀有分支的两步族中，最优的完整记录策略在相对方差容限为 1/64 时恰好需要 2b + 3 个符号，但重新分配至多 1/512 的占用质量即可达到五个符号的全局最小值。在 130 组数值比较中，重新设计在四个符号时将最坏情形方差的中位数降低了 3.19%，并在该容限下有七种情形节省了一个比特。在 64,000 次随机化邮件分配的复现实验中，使用八个标签而非 24 个，在最高方差仅增加 2.30% 的情况下将打包标签存储削减了 40%；而在精度匹配且使用八字节密钥时，建模得到的节省为 0.67%。

---

## 100. A three-comparator step for selection networks and the optimality of the median networks on 10, 11 and 12 inputs

**arXiv ID:** 2612.27521 | [PDF](https://arxiv.org/pdf/2612.27521v1)

**作者:** Marcos Vinícius Silva Oliveira `[一作]` `[通讯]` (Netpreme), Marcos Vinícius Silva Oliveira (Netpreme)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究选择网络——即仅使用比较交换单元将 n 个输入中的 t 个最大值移动到 t 条固定输出线路上的电路——并给出了其最小规模的一个新下界。作者证明：在任意满足 4 ≤ t ≤ n−4 的此类网络中，无论某个输入是全部输入中的最小值还是最大值，都至少有一个输入必须经过至少三个比较器。由此得到改进的下界 U_t(n) ≥ min{U_t(n−1), U_{t−1}(n−1)} + 3，其中 U_t(n) 表示选择网络的最小规模，该结果将此前已知的界改进了 1。该论证简短，无需计算机辅助，并且可推广到双侧选择网络（包括中值网络），条件是 t₁ ≤ n−4 且 t₂ ≥ 4。该证明已在 Lean 4 中完成形式化验证。文中报告了三项推论：第一，对于 10、11 和 12 个输入，已知最小的中值网络分别使用 22、25 和 29 个比较器，它们被证明是最优的，从而将已知的最优性结果推广到超过 9 个输入的情形；第二，确定了若干选择网络规模的精确值，包括 U₅(10)=20、U₅(11)=23、U₅(12)=U₆(12)=26 以及 U₅(13)=29，证实了 10 个和 12 个输入的 halvers 网络是最优的，并得到一般性界 U_t(n) ≥ 3n−11（对所有 t ≥ 4 且 n ≥ 2t 成立）；第三，给出了输入不超过 10 的所有双侧选择网络的精确规模，以及 U₄(13)=29 和 U₄(14)=32。所有用于基础情形的计算机搜索均通过重复运行或交换方向进行了独立验证，而路径受限搜索可生成由独立的、无需搜索的程序加以验证的证书。

---

## 101. Characterizing Communication in Distributed Large Language Model Inference

**arXiv ID:** 2612.27520 | [PDF](https://arxiv.org/pdf/2612.27520v1)

**作者:** Jason Miller `[一作]` (University of Oxford), Noa Zilberman `[通讯]` (University of Oxford)

**关键词:** `Networking and Internet Architecture` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

随着人工智能工作负载从训练转向推理，理解分布式大语言模型服务的通信需求变得日益重要，但此类部署尚属近期且多为专有系统，其网络特性仍缺乏充分认知。本文刻画了在NVIDIA A100和B200 GPU上运行大模型时，聚合式与分离式大语言模型推理的通信特征，并提供三项关键分析。首先，作者发现预填充（prefill）阶段主导了集合通信的数据量，而在分离式服务中，解码（decode）阶段产生了大部分的集合通信调用次数。其次，并行策略的选择会影响集合通信算法的选取，并可能使调用次数增加至2.28倍，而传输的字节数仅增加10.1%，这揭示出调用次数与数据量之间存在显著的不匹配。第三，KV缓存传输表现出与数据量不成比例的拷贝操作数量：Qwen3-235B传输的字节数比DeepSeek-V3少33%，但发起的拷贝操作却约为其22倍。这些发现共同凸显了分布式服务中通信需求的异构性与非直观性，并促使未来推理系统设计阶段感知与并行感知（parallelism-aware）的通信算法。

---

## 102. Robust Class-Incremental Learning from Noisy Data

**arXiv ID:** 2612.27500 | [PDF](https://arxiv.org/pdf/2612.27500v1)

**作者:** Danishjeet Singh `[一作]` (Indiana University), Jiangpeng He `[通讯]` (Indiana University)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Data-Centric Learning` `Transformer` `Prompt Engineering` `Image`

本文研究了噪声标签条件下的无样本存储预训练模型类增量学习（PTM-CIL）问题，即每个任务中的部分训练标签是错误的。作者识别出两种相互耦合的失效模式：错误标签会污染分类器、经适配的表示以及从当前任务估计的类别统计量，而后续任务的更新又会使特征空间发生偏移，导致先前存储的类别统计量失配。尽管更新前后同一图像的特征对可以纠正这种漂移，但带有错误标签的样本会削弱这种纠正效果。为解决这些问题，作者提出了可靠学习与传输（RLT）模块，这是一个轻量级模块，可兼容基于提示（prompt）和基于LoRA的两类PTM-CIL方法。RLT根据样本在特征空间中的近邻为其可靠性打分，利用这些分数对训练损失、存储的类别统计量以及用于漂移估计的特征对进行加权，并在留出特征对上校准每一步传输的强度；随后在不存储旧图像的情况下，从更新后的统计量中采样均衡特征来重新拟合分类器。在三个数据集上的八种PTM-CIL方法以及CIFAR-100 Superclass上的两种方法所进行的实验表明，RLT在所有评估的噪声标签设置下均取得了提升，平均准确率最高提升61.9个百分点（在CIFAR-100 Superclass上噪声率为60%时的InfLoRA），同时在干净标签条件下通常能保持准确率不变。

---

## 103. A Description is Worth a Million Clicks

**arXiv ID:** 2612.27582 | [PDF](https://arxiv.org/pdf/2612.27582v1)

**作者:** André F. Cruz `[一作]` (Max Planck Institute for Intelligent Systems), Rediet Abebe `[通讯]` (Max Planck Institute for Intelligent Systems)

**关键词:** `Information Retrieval` `Recommendation System` `Representation Learning` `Explainability and Interpretability` `Knowledge Distillation` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文研究了基于语言的人类偏好表征能否与传统的协同过滤相媲美——后者长期依赖于评分、点赞和点击等固定形式的信号。作者在六个来自亚马逊和Goodreads的大规模数据集上，将一个经过充分调优、在约一百万条交互数据上训练的协同过滤模型，与一个仅以物品描述和用户历史评论作为提示的零样本大语言模型进行了比较。研究发现，这一纯文本的大语言模型基线尽管未使用任何交互数据进行训练，却仍能与协同过滤模型相竞争。为探究其原因，作者利用大语言模型将文本蒸馏为数千个可解释的物品特征以及每个用户在这些特征上所表达的偏好，发现这些特征在预测选择方面与其所源自的原始文本同样有效——这一结果与兰开斯特（Lancaster）将商品视为特征组合的经济学观点相一致：一条评论反映了众多物品之间共享的特征，而单次交互仅记录了一个选择。此外，固定形式与自由形式的表征被证明具有互补性，二者联合使用的效果优于任何单一模型，作者据此建议，当前引出和编码偏好的方法或可从融入自然语言中获益。

---

## 104. Training-Free Label Ranking with Tabular Foundation Models

**arXiv ID:** 2612.27505 | [PDF](https://arxiv.org/pdf/2612.27505v1)

**作者:** Goran Oreški `[一作]` `[通讯]` (Juraj Dobrila University of Pula), Goran Oreški (Juraj Dobrila University of Pula)

**关键词:** `Machine Learning` `Classification` `Computational Efficiency` `Meta Learning` `Transformer` `Tabular` `Benchmark`

本文研究标签排序任务——即为每个实例预测一组固定标签上的排序——该问题已被研究十余年，相关方法涵盖成对分解、基于实例的学习、随机森林、提升方法以及基于距离的树的集成等。作者表明，将表格基础模型 TabPFN 不经任何训练或调参地用作两种经典归约方法（成对比较与逐标签回归）中的基学习器，即可超越这些已有方法。在该基准自身的评测协议下，TabPFN 在全部四项 Friedman 检验中均取得最佳平均排名，包括训练排序完整以及移除 30% 和 60% 训练标签的设置，并且在基准的全部 21 个数据集上均显著优于所报告的每一种方法。值得注意的是，其相对梯度提升的优势随监督信号变得稀疏而扩大：Kendall's tau 的差距从完整排序时的 0.026 增至移除 60% 标签时的 0.048，而当训练样本仅保留十分之一时，领先幅度约为使用完整数据时的两倍。即使与在训练样本上调参的梯度提升相比，这一优势依然成立；另一种基础模型 TabICLv2 的表现与 TabPFN 相当。此外，TabPFN 的成对概率给出最低的 Brier 分数，而诸如将所有比较汇总到单一模型中、补全不完整排序或针对任务进行微调等标签排序专用的改进，对其上下文学习能力的提升甚微。作者公开了代码以及一份经与原始论文核对的已发表结果汇总表。

---

## 105. Torn, Stale, or Exposed: What Vector Indexes Show When Wikipedia Edits Arrive Late or Are Undone

**arXiv ID:** 2612.27585 | [PDF](https://arxiv.org/pdf/2612.27585v1)

**作者:** Panhapiseth Lim `[一作]` (University of Texas Permian Basin), Priyanka Kumar `[通讯]` (University of Texas Permian Basin)

**关键词:** `Information Retrieval` `Retrieval` `Computational Efficiency` `Data-Centric Learning` `Retrieval-Augmented Generation` `Text` `Benchmark`

本文研究了检索增强生成（RAG）系统中的一致性难题：当文档修订迟到、乱序到达或被撤销时，向量索引可能提供混杂了两个修订版本的"撕裂页"、陈旧页面，或暴露出已被后续修订回退的编辑内容。作者针对 Qdrant 向量数据库，重放了 535 篇维基百科文章的 120,186 次真实修订并模拟延迟，在前 1 GB 文本上测量错误页面比例，并考察最高至 10 GB 的存储开销。他们发现，诸如按位置覆写分块或按修订处理完成顺序删除旧分块等朴素策略会留下持续错误的页面，而按编辑顺序应用完整修订则能在随机时刻的读取中实现超过 99% 的正确页面，剩余错误几乎全部来自被撤销的编辑。将每次修订保留 10 分钟，可把曾被提供出去的已撤销修订比例从 90.8% 降至 53.9%，但其总服务时长中仍有 99.4% 持续存在，表明简单延迟只能部分缓解该问题。所提出的设计 ChronoStream-RAG 组合了若干已知技术：记录每个分块所属的修订可在前 1 GB 上以 44,613 个索引向量维护完整历史（完整副本方案则需 1,485,062 个），而在索引中保留两个修订、将更早的修订存入归档需 29,504 个向量，接近仅保留当前版本的 29,191 个。一次性发布每次更新可消除并发读取下的所有撕裂页，但会使索引速度降低一半以上；在一个小规模问题集上，撕裂页被证明会降低三种答案模型的准确率。

---

## 106. Topology optimization with design-dependent contact surfaces

**arXiv ID:** 2612.27595 | [PDF](https://arxiv.org/pdf/2612.27595v1)

**作者:** Raluca-Ioana Ciobotia `[一作]` (Delft University of Technology), Saullo G. P. Castro `[通讯]` (Delft University of Technology)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Mesh` `Physics Related`

本文研究了单侧接触拓扑优化中的一个问题：潜在接触面通常在优化之前就被预先指定，然而其位置实际上可能是设计的结果；而现有的基于密度的表述要么保持界面固定不变，要么通过删除低密度单元来改变界面，前者导致灵敏度不连续，后者则在灵敏度分析中忽略了删除操作的影响。本文提出的方法引入了节点接触参与因子，该因子由每个候选接触节点周围的单元密度计算得到，可在完全激活与完全缺失之间连续地缩放该节点的接触约束，从而在固定网格上使界面成为设计的可微函数；节点通过其间隙的代数式回缩而脱离界面，并且在参与因子趋于消失的极限下，该节点不传递力、不贡献刚度，而其设计导数仍保持有限且非零。接触状态在中心路径的内点松弛上求解，这将伴随分析简化为每个响应仅需一次回代。本文在一个受销载荷的耳片上验证了该方法，考虑其与刚性壁之间的无摩擦小滑动接触，分别在有和无最小间隙约束的条件下、并从两种初始设计出发进行了计算。无约束时，耳片搁置在刚性壁上，即使初始设计中壁附近没有材料，壁仍承担了约85%的竖向销载荷；而当施加10 mm的间隙约束时，壁区域的材料被完全移除，柔度增加了346%。结果表明，材料既会向对置刚体方向迁移，也会从其回缩。

---

## 107. SysWeaver: Mining User-space Utilities for Kernel Fuzzing

**arXiv ID:** 2612.27584 | [PDF](https://arxiv.org/pdf/2612.27584v1)

**作者:** Xinqian Sun `[一作]` (Northwestern University), Xinyu Xing `[通讯]` (Northwestern University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `AI Code Assistant` `Large Language Model` `Text`

内核子系统本质上是具有状态的，要有效探索其状态机，需要构造满足复杂时序与关联约束的、形式良好的系统调用序列。虽然诸如 Syzlang 这样的领域特定语言能够全面描述单个系统调用，但在表达有意义多系统调用序列方面存在局限；而用 C/C++ 编写的模糊测试驱动程序（harness）则可以编码此类序列及其细微约束，从而实现对深层代码路径的探索。然而，构建这类驱动程序需要大量领域知识和人工投入。本文提出了 SysWeaver，一种面向子系统的内核模糊测试器，它通过将用户态工具中内嵌的内核交互逻辑与下游内核代码进行"编织"，自动合成高保真的测试驱动程序。SysWeaver 提取内核侧的清单（manifest），并对用户态工具执行基于大语言模型辅助的语义切片，以恢复跨接口的调用流程与约束，随后利用这些信息将"可达性优先"的驱动程序骨架精炼为便于变异测试的驱动程序。在多个 Linux 子系统及具有代表性的树外模块上的评估表明，SysWeaver 在代码覆盖率和缺陷发现能力方面均优于基于 Syzkaller 的基线方法以及仅依赖内核信息的驱动程序生成方法，并发现了 11 个此前未知的缺陷。

---

## 108. End-to-End Test-Time Training for Object Navigation

**arXiv ID:** 2612.27496 | [PDF](https://arxiv.org/pdf/2612.27496v1)

**作者:** Xinhao Li `[一作]` (University of California San Diego), Sifei Liu `[通讯]` (NVIDIA)

**关键词:** `Robotics` `Robotic Intelligence` `Meta Learning` `Domain Adaptation` `Reinforcement Learning` `Image` `Sequential` `Benchmark`

本研究从测试时持续学习的视角探讨物体导航问题：机器人在部署时仅面对单一未见环境，并以在线流的形式依次接收任务。作者针对测试时学习中DAgger纠正信号稀缺这一难题，提出了端到端测试时训练框架（TTT-E2E），该框架在训练阶段通过对模拟任务流进行元学习，优化策略的初始化，使其能够在测试时仅依据任务失败时提供的少量纠正信号实现有效提升。在标准物体导航基准上的大量实验表明，仅对不超过5%的动作使用纠正标签，该方法就显著优于经过精心调优的在线微调基线，并与依赖更大模型、更多训练数据或额外传感器输入、且在测试时冻结策略权重的已有方法具有可比性能。作者将这些结果视为具身视觉导航中基于测试时训练的持续学习的一种概念验证。

---

## 109. Yield-Aware I/O Planning for Hybrid-Bonded Chiplets

**arXiv ID:** 2612.27558 | [PDF](https://arxiv.org/pdf/2612.27558v1)

**作者:** Alexander Phillip Graening `[一作]` (University of California, Los Angeles), Puneet Gupta `[通讯]` (University of California, Los Angeles)

**关键词:** `Hardware Architecture` `Optimization`

随着半导体集成向三维堆叠芯粒（chiplet）架构发展，单个芯片裸片数量不断增多，键合良率已成为一个关键问题。本工作通过引入静电放电（ESD）风险、裸片边缘缺陷以及机械应力等因素，对键合良率模型进行了扩展，并证明了键合失效与焊盘位置相关。基于这一增强型良率模型，作者开发了一套I/O优化框架，用于识别高风险区域并指导引脚分配，从而在多芯粒架构中缓解失效问题，同时满足与可达性相关的I/O布局约束。在示例系统中，与随机凸点分配相比，该框架实现了最高19.9个百分点的良率提升。

---

## 110. Auditing AI-Assisted Mathematical Formalization with Lean 4: A Case Study of Autonomy, Assisted Recovery, and Semantic Fidelity

**arXiv ID:** 2612.27579 | [PDF](https://arxiv.org/pdf/2612.27579v1)

**作者:** Md Motaleb Hossen Manik `[一作]` (Rensselaer Polytechnic Institute), Ge Wang `[通讯]` (Rensselaer Polytechnic Institute)

**关键词:** `Information Retrieval` `AI Code Assistant` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

大型语言模型能够生成看似合理的数学形式化，但内核验证的证明只能确证已被编码的命题，既无法确立其与原始来源的忠实性，也无法说明开发过程中有多少是自主完成的。本文以一项包含25个条目的正态-逆伽马变分瓶颈推导为对象，开展了一项以工件为中心的案例研究，考察在固定的 Lean 4 协议下，如何分别评估自主形式化、辅助恢复、内核认证、语义重构与语义忠实性。自主运行仅接受了25个目标条目中的3个，其中一个处于依赖链关键位置的定理耗尽了修复预算，导致21个下游条目未被尝试；另一项单独报告的辅助恢复则完成了全部23个模块，并为全部25个条目生成了形式化对应版本，且仅使用了标准的 Lean/Mathlib 公理 Classical.choice、Quot.sound 和 propext。随后的重构与语义裁定将21个条目判定为数学等价，2个为记号/表述层面的改动，2个范围更广；事后 Lean 分析给出了23个完整和一个部分的、排除目标项的 L1-B2 关系证书，其中5个为双向的，1个为定义性的，18个仅确立了从 B2 到 L1 的方向。额外的分析（包括 Lean-L2、去标识化、跨模型重构以及受控的评审者敏感性测试）进一步刻画了语义链条及其局限；在一项包含47对样本的评审者基准测试中，Gemini 取得47/47、Grok 取得46/47的粗粒度分类结果，两者均检测出了全部32个语义变化对照项，而阶段 A、B1 和 C 的历史计费 API 成本为18.76522美元。作者得出结论：自主完成度、辅助可行性、内核认证、形式化保持与语义判断应作为彼此独立的证据性主张加以报告，而不应相互混同。

---

## 111. Refit: LLM-Driven Adaptation of MAPF Algorithms to New Agent Models

**arXiv ID:** 2612.27557 | [PDF](https://arxiv.org/pdf/2612.27557v1)

**作者:** Eyal Weiss `[一作]` (Carnegie Mellon University), Jiaoyang Li `[通讯]` (Carnegie Mellon University)

**关键词:** `Artificial Intelligence` `Optimization` `Robotic Intelligence` `AI Code Assistant` `Large Language Model` `Text`

多智能体路径规划（MAPF）算法通常假设智能体仅占据单个单元格，而仓库机器人尺寸各异、占据多个单元格，并在转弯时扫过若干单元格，因此迄今为止每出现一种新的智能体模型都需要人工改写算法。本文提出了 Refit，它将该适配过程自动化：给定一个仅留有一个决策函数待定的 MAPF 算法实现，以及描述智能体的代码，大语言模型便在一个固定的进化循环内自动撰写该函数。Refit 原则上可以基于任何由此类函数作出决策的 MAPF 算法，以及任何由代码所描述的智能体模型和机器人编队，并且它所生成的函数能够利用原算法所忽略的智能体属性（如其尺寸）。作者将 Refit 应用于多种 MAPF 算法和仓库智能体模型，其中一种模型在开发过程中被保留作为测试集。在所有测试场景中，Refit 生成的最佳规划器在成功率上均可与这些智能体可用的最强规划器（无论是已发表的还是人工改写的）持平或更优；唯一的例外是作者本人对 MAPF-LNS2 进行的人工调优改写版本，该版本在小型编队上表现更强。来自第二个模型家族的大语言模型在单次运行中平均能达到相近的成功率，但在 Refit 从其多次运行中挑选结果后，成功率会有所下降。作者指出，这些规划器仍有进步空间：Refit 的循环受到刻意约束，每次适配成本仅为数十美元，若采用限制更少、投入更多时间、算力和词元的搜索，或许能取得更优的效果。

---

## 112. From Claims to Context: Holistic Information Verification Requires Contextual Signals

**arXiv ID:** 2612.27575 | [PDF](https://arxiv.org/pdf/2612.27575v1)

**作者:** Emma Kondrup `[一作]` (McGill University), Shenyang Huang `[通讯]` (University of Oxford)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Text` `Review/Survey Paper` `Benchmark`

本立场论文指出，自动事实核查领域因默认聚焦于孤立的主张而日益失准，因为生成式人工智能已大幅降低了产出内部连贯且语义上貌似合理内容的成本，从而侵蚀了自动事实核查历来所依赖的判别性信号。作者主张，主张周围的语境及其检索到的证据——包括时间定位、来源归属以及在网络中的位置——承载着仅凭主张内容本身所不具备的信息，自动验证系统应同时纳入主张本身与此类语境信号。这一立场沿四个论点展开：其一，机器学习方法应考虑信息验证固有的时间属性，即验证受限于验证时刻可获得的证据；其二，语境信号对信息验证具有普遍效用；其三，在检索到的证据支持关于某一主张的相互冲突判断的情形下，语境信号尤为宝贵；其四，检测主张中不同程度的可验证性、歧义性与主观性需要此类信号。作者发现，后一现象——不同程度的可验证性、歧义性与主观性——在一系列流行基准中以相当高的比例出现，并基于这些洞见概述了设计与评估整体性信息验证系统的若干考量。

---

## 113. IsoExec: Eliminating Training-Inference Mismatch in LLM Reinforcement Learning Systems

**arXiv ID:** 2612.27534 | [PDF](https://arxiv.org/pdf/2612.27534v1)

**作者:** Alexander Jiang `[一作]` (University of California, Berkeley), Ion Stoica `[通讯]` (University of California, Berkeley)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

在面向大语言模型的强化学习系统中，即使使用相同的权重、前缀和打分设置，训练器与推理引擎仍可能产生不同的 token 对数概率；已有工作表明，消除这种训练—推理不一致性能够提升训练稳定性和模型质量。本文提出了 IsoExec，一个确定性执行系统，它能够在执行配置不同的情况下，保证训练与推理运行时产生逐比特一致的模型输出。其核心机制是将模型划分为若干区域，每个区域由一组契约（contract）加以约束，契约规定数据类型并要求输出对批处理、分片等执行选择保持逐比特不变；任何满足这些契约的计算调度都能在多次执行间保持每一个输出比特不变，而诸如设备放置和流水线并行等对数值无影响的选择仍可由各运行时自由优化。IsoExec 以模型库的形式实现，通过训练与推理之间共享的、经过验证的调度来强制执行各区域的契约，并已被集成到 SkyRL、veRL 和 Slime 等强化学习框架中。在 Qwen3.5、Qwen3.8、DeepSeek-V4.1-Flash 和 GLM-5.3-Flash 上的实验结果表明，IsoExec 实现了训练与推理之间的零不一致，同时端到端吞吐量与原生实现相当；并且在采用共享数值调度的情况下，它能在 NVIDIA Hopper 与 Blackwell GPU 上为 BF16 模型产生逐比特一致的对数概率。

---

## 114. From Magnetic to Sticky: A Large-Scale Study of How Corporate Involvement Relates to OSS

**arXiv ID:** 2612.27547 | [PDF](https://arxiv.org/pdf/2612.27547v1)

**作者:** Mohamed Ouf `[一作]` (Queen's University), Mariam Guizani `[通讯]` (Queen's University)

**关键词:** `Software Engineering` `Tabular`

这项大规模研究考察了企业参与开源软件项目的程度如何与该项目的社区动态及代码特征相关联，研究分析了1540个GitHub项目、共计1170万次提交，并将其划分为四个企业参与度层级。作者发现，企业参与程度与"由谁来构建项目"以及"他们如何工作"相关，但在产出成果方面即"构建什么"上并无关联。企业主导型项目的特征是：单一公司贡献了其中位数为90%的企业提交（社区驱动型项目为51%），形成核心留存率较高的稳定社区，但吸引的新贡献者最少，且贡献者留存率最为负面。在高企业参与度下，仅有较少的新人能够成为核心贡献者（8.6%，而社区驱动型项目为13.4%），不过这些晋升者持续参与的时间显著更长，且主要在工作日办公时段提交代码。企业参与度的变化也伴随着代码质量的变化：在企业参与度上升的项目中，严重缺陷减少28%，文档增长17%，但代码复杂度上升；而在企业参与度下降的项目中，这些模式发生逆转。作者得出结论，企业参与度最宜被理解为一个连续谱系而非二元属性——在这一谱系上，更高的稳定性以牺牲社区的开放性为代价，更好的可维护性则以牺牲代码的简洁性为代价。

---

## 115. Penro Loop: The Endless Ascent Inside a Finite Context Window

**arXiv ID:** 2612.27532 | [PDF](https://arxiv.org/pdf/2612.27532v1)

**作者:** Xiangjin Xie `[一作]` `[通讯]`, Xiangjin Xie

**关键词:** `Computation and Language` `Computational Efficiency` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

本文研究了标准智能体循环中上下文无限增长的问题：反复读取不断膨胀的历史记录会带来高昂的推理成本，单纯扩大上下文窗口只能延缓容量耗尽，而将冗长的历史压缩为有界摘要则可能丢失关键细节；同时，无关或已被取代的历史信息还会干扰推理，因此更长的上下文并不必然带来更好的质量。作者提出了 Penro Loop——一种无需训练上下文自管理方法，它使执行任务的模型能够将任务语义与推理成本结合起来，自主决定何时组织上下文、保留哪些内容，以及如何通过多层摘要目录回查原文。在两个主要模型上，Penro Loop 在 128K 规模下将多轮数据分析的总体准确率从 69.0% 提升至 70.3%，同时降低成本 19%；在 272K 规模下将多阶段软件工程任务的平均分从 0.773 提升至 0.893，同时降低成本 41%。在 1M 规模下，Penro Loop 在两个主要模型上各多答对 16 道和 15 道题（连续 145 题会话），同时分别降低成本 93% 和 86%；在全部四次 1M 规模运行（两次数据分析会话和两次软件迁移）中，总成本下降了 90%。跨窗口实验表明，在三种窗口规模下评估的两个模型上，Penro Loop 均在 272K 时取得最高的数据分析得分；而在轻量级模型 DeepSeek-V4.1-Flash 的 1M 145 题设置中，将阈值翻倍使三次运行的平均正确数从 55.7（原生方法）提升至 58.3，同时平均成本降低 24%。代码与冻结版论文已公开发布。

---

## 116. Optimal Optimization of Optimal Joins

**arXiv ID:** 2612.27524 | [PDF](https://arxiv.org/pdf/2612.27524v1)

**作者:** Zheng Luo `[一作]` (University of California, Los Angeles), Yisu Remy Wang `[通讯]` (University of California, Los Angeles)

**关键词:** `Databases` `Optimization` `Computational Efficiency` `Benchmark`

本文研究了为无环查询选择良好连接树的问题，指出尽管任意连接树都能为实例最优连接算法保证最优的渐进复杂度，但树的选择对实际性能仍然至关重要。作者提出了 O3——一种线性时间算法，可为任意 α-无环查询构造最优连接树，并将其及其辅助算法与处理外连接的技术实现为 DuckDB 中的高效半连接规划器（ESP），同时保持下游执行器不变。实验在标准基准（小规模查询）以及涵盖数百万关系的合成基准上，将 ESP 和独立的 O3 与已有算法进行了比较。结果表明，ESP 在大型查询上将查询优化速度提升了若干个数量级，独立的 O3 能在一秒内为百万关系查询完成规划；而在小规模查询上，就包含优化与执行的端到端时间而言，ESP 相比基线没有出现性能退化。

---

## 117. The CRB--Rate Region of MIMO Integrated Sensing and Communication: Exact Structure and Second-Order Asymptotics in the Coherence Length

**arXiv ID:** 2612.27528 | [PDF](https://arxiv.org/pdf/2612.27528v1)

**作者:** Ahmad Khan `[一作]` `[通讯]` (Ericsson Canada), Ahmad Khan (Ericsson Canada)

**关键词:** `Information Theory` `Optimization` `Physics Related`

本文研究了多天线一体化感知与通信系统中克拉美–罗界（CRB）与速率的折中区域，其中一个长度为T的信道使用块同时承载数据并探测目标，而此前仅在折中区域的两个角点处存在闭式结果。作者在某一正则性条件下，针对固定信道确定了该区域边界的T的二阶展开，表明信道作用于一个码块时仅通过接收端Gram矩阵起作用，样本协方差可以不失最优性地取为其在接收端像的确定性函数，并且互信息可精确分解为一个Gram项与一个由矩阵宗量贝塞尔函数给出的半酉项。他们证明，在每个信噪比下，接收协方差为A的半酉传输相比T log det(I + A)相差κ(A) + o(1)纳特，其中κ(A)是两个高斯分布之间的KL散度。主定理确立：在感知代价ν下的最优加权目标等于其协方差层面界减去Γ(ν)/T + o(1/T)，其中Γ(ν)是某个有限维凸规划的值，该规划可通过逐模注水求解以用于目标响应估计，并且以1/√T尺度对样本协方差进行抖动即可达到该展开。作者还推导了半酉传输在固定T下的高信噪比速率，发现当秩大于一时其常数项与已有表达式均不相同，并给出了单天线接收机的数值边界，其与理论预测相吻合。

---

## 118. Ranking Beats 1 - 1/e on General Graphs

**arXiv ID:** 2612.27531 | [PDF](https://arxiv.org/pdf/2612.27531v1)

**作者:** Mahsa Derakhshan `[一作]` (Northeastern University), Tao Yu `[通讯]` (Northeastern University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

Ranking 算法最初由 Karp、Vazirani 和 Vazirani 为在线二部图匹配而提出，在对抗性到达下达到最优竞争比 1−1/e，在均匀随机到达下达到 0.696，但其在一般图上的表现一直缺乏清晰认识。本文证明了 Ranking 在一般图上能达到至少 0.635 的近似比，改进了 Derakhshan 与 Yu 给出的 0.560 的界，并使 Ranking 成为第一个在一般图上突破 1−1/e ≈ 0.632 的随机化贪心匹配算法。该保证还严格优于 RDO 的 0.625 和 FRanking 的 0.5671 这两个上界，从而将 Ranking 与这两种经典的随机化贪心匹配算法区分开来。该结果还给出了随机查询承诺匹配（stochastic query-commit matching）的 0.635-近似算法，改进了 Costello、Tetali 与 Tripathi 的 0.573 保证，并且在边的实现之间存在任意相关性时依然成立。作者还将运行时间从 Õ(n⁴) 改进到 O(n+m)（给定支撑图的邻接表时），并在奇围长增大时获得更强的保证：对于奇围长至少为 129 的图，界从 0.615 改进到 0.683；而对于奇围长非常大且离散化参数较小的情形，其线性规划所得的界在数值上与 Mahdian 与 Yan 给出的二部图界相吻合。

---

## 119. Embedding Human Spatial Experience in Architectural Design Tools: An HCI Bridging Lens across Cognitive Science, Neuroscience, AI and Design

**arXiv ID:** 2612.27567 | [PDF](https://arxiv.org/pdf/2612.27567v1)

**作者:** Esen K. Tütüncü `[一作]` (Autodesk Research), Panos Mavros `[通讯]` (Telecom Paris, Institut Polytechnique de Paris)

**关键词:** `Human-Computer Interaction` `Review/Survey Paper`

本次研讨会旨在弥合建筑设计工具与人的空间体验之间的鸿沟——当前设计工具主要评估几何与物理性能，却较少关注人们在建成环境中如何感知、导航、感受与行动。关于人类体验的相关知识广泛分布于认知科学、神经科学、环境心理学、设计计算、建筑实践以及人机交互（HCI）等领域，但这些社群在如何界定体验、如何生成证据以及如何将其转化为设计决策等方面存在差异。本次研讨会以HCI作为 bridging 视角，借助其对人的关注、对交互的聚焦以及对情境化决策的重视，将体验层面的证据与设计需求和工具交互连接起来。与会者预期能够在这些交叉领域识别出具体的设计问题，探讨基于体验的工具与工作流如何帮助设计师和使用者表达关切、解读证据并比较备选方案，并共同构建研究议程。预期成果包括一份研究路线图、若干合作路径，以及跨参与社群的共同术语体系。

---

## 120. TORVIC: Passive 6-DoF Tracking of Novel Objects Under Fast Motion with RGB and Events

**arXiv ID:** 2612.27560 | [PDF](https://arxiv.org/pdf/2612.27560v1)

**作者:** Jonathan Roussel `[一作]` (Université Laval), Jean-François Lalonde `[通讯]` (Université Laval)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Pose Estimation` `Segmentation` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Image` `Video` `Multimodality` `Sequential`

本工作研究了新物体的被动式六自由度（6-DoF）跟踪这一难题，该任务对机器人技术和增强现实具有重要意义，而在这些领域中，主动式深度传感器往往因体积庞大、自身发光以及在反光或透明表面上不可靠而难以适用。作者提出了TORVIC，一种基于学习的RGB-事件相机跟踪器，仅需物体的CAD模型即可泛化到新物体，无需深度传感器或立体三角测量。TORVIC将事件相机数据直接融合到细化器（refiner）中，并利用基于事件的帧重建在RGB帧之间补充位姿更新，同时在整个跟踪过程中持续应用基于分割的尺度线索，借助物体已知的实际尺寸来校正深度漂移。作者还提出了TORVIC-E，这是一个完全舍弃RGB数据流的纯事件相机变体。在真实世界的Event6D数据集上，TORVIC在0.1米最大阈值下取得71.3的ADD-S AUC，比最强的被动式事件相机基线高出16.4个点，并将跟踪失败率降低了56%。在速度最快的20%帧上，TORVIC-E以76.1的ADD-S AUC成为最准确的被动式跟踪器，体现了两种变体在不同运动条件下的互补优势。

---

## 121. Learning Shared Crystal-Language Representations through Progressive Alignment

**arXiv ID:** 2612.27570 | [PDF](https://arxiv.org/pdf/2612.27570v1)

**作者:** Xianrong Liu `[一作]` (UNSW Sydney), Tong Xie `[通讯]` (UNSW Sydney)

**关键词:** `Information Retrieval` `Retrieval` `Representation Learning` `Transformer` `Contrastive Learning` `Text` `Sequential` `Multimodality` `Benchmark` `Physics Related`

用于材料信息检索的文本编码器缺乏对周期性晶体结构的显式表征，它们将化学式、空间群符号和分数坐标当作普通的token序列来处理，而现有的连接晶体结构与语言的方法通常依赖相互独立的晶体结构编码器和文本编码器。为解决这一问题，作者提出了CheMatE-M——一种基于ModernBERT主干网络的单一文本编码器架构，并采用分阶段顺序训练：先在材料文本描述与Mat2Seq晶体序列化表示上进行掩码语言建模（MLM），随后与冻结的Orb-v3原子间势进行对比对齐，最后在Mat2Seq结构表示与文本描述之间进行对比对齐。作者提供了两种模型变体：CheMatE-M-base（前两个训练阶段）用于材料性质预测，以及CheMatE-M-contrastive（全部三个阶段）用于结构-语言检索。在Matbench线性探针评测中，CheMatE-M-base在十五种冻结文本编码器中排名第一，平均排名为1.86，相较于Orb-v3对齐前13.71的平均排名有显著提升，且即使基线模型接收原始CIF输入，这一优势依然成立。当所有编码器均接收Mat2Seq输入时，CheMatE-M-contrastive在全部六项检索任务上均排名第一，显著优于所有被评估的模型，同时其平均性质预测性能基本保持不变（平均R²为0.492，而base模型为0.494）。对八种训练配置的消融实验表明：在MLM之后加入Orb-v3对齐可提升全部七项Matbench回归任务的线性探针性能；结构-文本对齐带来最大的检索性能增益；仅使用MLM对检索几乎没有影响，但在文本对齐之前引入MLM可在有无Orb-v3对齐的两种情况下均提升平均MRR@10。

---

## 122. Benchmarking Deep Reinforcement Learning With Runtime Safety Monitoring for Cartesian Path Tracking of Free-Floating Space Robot Manipulators

**arXiv ID:** 2612.27559 | [PDF](https://arxiv.org/pdf/2612.27559v1)

**作者:** Patrick S. Ermisch `[一作]` (Frankfurt University of Applied Sciences), Eric Guiffo Kaigom `[通讯]` (Frankfurt University of Applied Sciences)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Safty and Privacy` `Hyperparameter Search` `Reinforcement Learning` `Benchmark`

自由漂浮空间机器人（FFSR）的基座运动使其末端执行器的笛卡尔空间轨迹跟踪变得复杂，而在轨数据稀缺，这使得基于交互与任务特定奖励的仿真控制策略训练颇具吸引力。本工作在一个基于物理的 Simulink/Simscape 环境中，针对 FFSR 的平面笛卡尔轨迹跟踪任务，对六种深度强化学习算法——TRPO、TD3、SAC、PPO、PG 和 DDPG——进行了基准测试，该环境配备了运行时安全监测功能；每种配置均以十个随机种子进行训练，并使用统一的评估指标分别评估成功率与成功运行的性能。在默认超参数下，只有 TRPO 完成了全部十次运行而未出现由监测到的碰撞或关节限位越界引发的安全中止，而其他智能体有 40% 至 80% 的评估回合被终止；即便在成功运行中，SAC、DDPG 和 TD3 的轨迹跟踪误差也显著大于 TRPO。经过调参的 PPO 配置同样完成了全部运行，平均均方跟踪误差最低（0.0041，而 TRPO 为 0.0145），且训练时间更短，尽管这一差异在统计上并不显著；在一条分段线性路径上，其跟踪误差再次低于 TRPO，但经多重比较校正后差异同样不显著。在观测噪声、力矩限值降低、外部关节力矩以及质量、惯量和关节阻尼统一增大 50% 的情况下，TRPO 与调参后的 PPO 均完成了全部运行。所有结果均基于仿真并在受控假设下获得，并不能证明其已具备实际运行能力；安全组件——由针对所选属性的运行时监测器与对力矩饱和的形式化检查构成——也并非闭环安全性的形式化证明。

---

## 123. Mobilizing Patient Outcome Analysis by Small Language Models

**arXiv ID:** 2612.27546 | [PDF](https://arxiv.org/pdf/2612.27546v1)

**作者:** Ibra Niang `[一作]` (University of Memphis), Xiaolei Huang `[通讯]` (University of Missouri)

**关键词:** `Computation and Language` `Computational Efficiency` `Classification` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text` `Biomedical Data` `Electronic Health Records`

本文研究了在移动健康场景下如何利用小语言模型（SLMs）降低处理长篇临床记录的计算负担，开发并评估了一种高效的临床推理流水线，该流水线在保留与结局相关信息的同時缩短患者病历上下文。作者在死亡风险预测、30天再入院预测和ICU住院时长预测三项任务上，比较了三种上下文缩减策略——完整病历处理、基于位置的头部-尾部截断以及任务感知的临床证据选择，并采用三个40亿参数的SLMs，在零样本提示、上下文示例学习和监督微调三种设定下进行实验，同时联合评估预测性能、保留的上下文长度、端到端推理延迟、吞吐量、峰值显存占用和GPU能耗。结果显示，任务感知的选择策略可将病历上下文缩减63%–91%，显著降低推理峰值显存占用，并且总体上提升了性能，但提升幅度因任务和适配方法而异。值得注意的是，系统层面的评估表明，仅靠上下文缩减并不能保证高效部署：轻量的词法选择可以降低推理成本，但语义选择的额外开销可能超过处理更少词元所带来的收益。与270亿–320亿参数模型的对比进一步表明，在相同的适配设定下，增大模型规模并不能稳定提升结局预测性能。据此，作者指出上下文分配与选择开销是在资源受限的健康平台上部署基于小语言模型的临床决策支持系统时，必须重视的系统层面设计考量。

---

## 124. Arma: a high-performance BFT ordering service for Chaguar

**arXiv ID:** 2612.27544 | [PDF](https://arxiv.org/pdf/2612.27544v1)

**作者:** Yoav Tock `[一作]` (IBM Research), Yacov Manevich `[通讯]` (IBM Research)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Safty and Privacy` `Finance Related`

Chaguar（前身为 Fabric-X）是对 Hyperledger Fabric 的一次基础性重新架构设计，面向数字资产交易的高性能、高吞吐量金融系统，并引入了一种基于 Arma 的全新排序服务——Arma 是一种可扩展的高性能拜占庭容错排序协议。Arma 通过将交易验证与传播同共识过程相分离来实现可扩展性，使共识仅针对紧凑的元数据进行排序，并通过在四个处理阶段之间实施流水线化处理以及在独立硬件上对批处理操作进行分片，进一步提升性能，从而将计算与存储资源分散到多台机器上，避免了共识阶段的带宽瓶颈。该设计还消除了每笔交易中包含多个证书所带来的低效问题，与 Hyperledger Fabric 协议相比，大幅降低了网络与存储的带宽需求。作者实现了 Chaguar 排序服务和 Arma 协议，并在 Linux 基金会 Decentralized Trust 下以开源形式发布，同时基于一个采用 UTXO 模型的央行数字货币（CBDC）应用所衍生的真实部署环境和工作负载对其进行了评估。结果表明，该新排序服务的吞吐量可达每秒数十万笔交易，比以往的 Hyperledger Fabric 部署高出最多两个数量级：一个由七方参与、两个分片组成的系统可实现超过 25 万 TPS，而增加至四个分片时吞吐量接近 40 万 TPS。

---

## 125. What Did You Retrieve? Recovering Query Routing from Shared RAG Vector Indices

**arXiv ID:** 2612.27538 | [PDF](https://arxiv.org/pdf/2612.27538v1)

**作者:** Hongming Fei `[一作]` (National University of Singapore), Biplab Sikdar `[通讯]` (National University of Singapore)

**关键词:** `Cryptography and Security` `Retrieval` `Safty and Privacy` `Adversarial Attack` `Retrieval-Augmented Generation` `Text`

生产环境中的检索增强生成系统通常在共置的工作进程之间共享只读向量索引以减少内存冗余，但这种共享方式也暴露了基于查询的近似最近邻路由信息——攻击者可通过共享物理页进行观测。与索引具有相同读取权限的共驻进程可利用 Flush+Reload 攻击，在不观测查询文本、查询向量、检索内容或生成响应的情况下恢复检索身份。作者发现了一种粒度层级结构，其特征是稳定的时空非对称性：集合缩小（即恢复空间足迹，如活跃分区或无序的 IVF 探测集合）是更为稳健的攻击通道，在未修改的 Qdrant 和 Milvus 部署上对被路由的分区或分片达到 0.98 至 1.00 的 top-1 准确率，并能在企业语料库上仅凭单次检索以 0.97 的准确率恢复查询所属部门；而顺序锁定（即利用首次访问时序识别胜出 IVF 单元）在单次遍历中仅达到 0.33 的 top-1 准确率，且在共驻并发和服务并行条件下进一步退化。在缺乏同步查询窗口的情况下，空间区域解码仍然可行，而指定受害者归因则与流量占比高度相关。同样的非对称性也决定了防御代价：随机化 IVF 扫描顺序仅以 2.5% 的延迟开销即可抑制时序顺序信号，同时保持返回的 top-k 结果不变；但隐藏空间路由则需要与查询无关的覆盖策略，导致端到端延迟开销增加 14 倍至 69 倍，这表明共享 ANN 索引所形成的访问模式隐私边界必须在物理索引共享带来的内存节省之间加以权衡。

---

## 126. LOFT-Sim: A Fast-Time Traffic Simulator for Aggregate-Based Urban Air Mobility Operations over Structured Airspace

**arXiv ID:** 2612.27525 | [PDF](https://arxiv.org/pdf/2612.27525v1)

**作者:** Xingyi He `[一作]` (University of Michigan), Henry X. Liu `[通讯]` (University of Michigan)

**关键词:** `Robotics` `Optimization` `Computational Efficiency` `Safty and Privacy` `Graph` `Benchmark`

城市空中交通运行正从孤立飞行转向密集、高频次的服务，这使当前主流的基于航迹的运行模式面临可扩展性方面的隐忧——在该模式下，协调工作量随每一次新增运行而增长。一种新兴的基于聚合的替代方案将管理对象转向共享的空域资源，但针对这一概念的仿真工具一直较为缺乏。本文提出了LOFT-Sim，一款开源的快速时间（fast-time）仿真器，它将结构化空域表示为由运行对象构成的数字网络，涵盖承载流量的资源与支撑性服务，并配备了用于网络创建与验证的基于地图的工具链。其双层仿真内核将一个网络运行层（在可配置策略下监测和管理空域要素）与一个飞行器执行层（将逐架次输入转化为飞行器运动）耦合在一起。一项针对安娜堡上空走廊网络的案例研究将基于航迹的四维预订与基于聚合的需求-容量平衡（DCB）进行了对比：在所测试的名义条件下，基于航迹的四维预订提供了最大的间隔裕度，但其优化变体的计算成本高出一个数量级以上，且随交通量增长；而基于聚合的DCB则达到了预期的效率并保持了较低的计算成本，配合一个简单的流量扩散启发式方法，还获得了良好的安全性表现。作者将LOFT-Sim定位为一种通用的快速时间测试平台，用于在共享场景假设下创建、仿真并比较空域设计方案与运行策略。

---

## 127. Gemjev-EG2: Extensible Single-Pass Audio Decisions with Typed Decision Tokens on EmbeddingGemma 2

**arXiv ID:** 2612.27526 | [PDF](https://arxiv.org/pdf/2612.27526v1)

**作者:** Chandan Karadagur Ananda Reddy `[一作]` (Google), Bala Manikya Prasad Puram `[通讯]` (Google)

**关键词:** `Sound` `Classification` `Recognition` `Anomaly Detection` `Computational Efficiency` `Representation Learning` `Transformer` `Large Language Model` `Audio` `Multimodality`

本文研究了手机对单个音频片段同时进行多项决策的问题——例如质量评分、说话人验证、背景噪声检测、噪声类型分类以及信噪比估计——并提出了 Gemjev-EG2，该模型通过 EmbeddingGemma 2（EG2）的一次非自回归前向传播即可回答 17 项此类决策；EG2 是一个开放的设备端多模态嵌入模型，作者发现其音频塔与 Gemma 4 E2B 的音频编码器在比特级别上完全一致。其核心机制是为每一项决策追加一个可学习的决策词元（decision token）到音频词元之后，并配合决策掩码，使每个词元只能读取共享上下文和它自身，同时由带类型的读出层返回分数、二分类间隔或类别分布。作者证明了该掩码方案可保证可扩展性：上下文表示与查询哪些决策无关，每项决策仅依赖于上下文及其自身的词元，且注册语音只能到达验证决策。实验表明，向完整的 EG2 主干追加第 18 项决策时，原有 17 项输出的变化最多为 1.3×10⁻¹²，而当允许决策词元相互注意时相对变化达 38%，从而验证了理论上的可扩展性论断。在说话人与声源均不重叠的评测划分上，该模型在九个空间质量维度和四个单声道质量维度上的平均皮尔逊相关系数分别为 0.770 和 0.864，在 VoxCeleb1-O 上的说话人验证等错误率为 1.85%，噪声类型准确率为 87.5%，仅凭波形估计的信噪比误差为 1.14 dB。此外，向已训练好的模型添加欺骗语音检测任务后，所有原有输出保持不变，同时在训练期间未见过的 ASVspoof 5 攻击和编解码器上达到 13.9% 的等错误率，展示了该架构在实际应用中的可扩展性。

---

## 128. X-MECH: Compact Multimodal Wearable Representations for Participant-Independent Activity Recognition and Explainability Assessment

**arXiv ID:** 2612.27497 | [PDF](https://arxiv.org/pdf/2612.27497v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Classification` `Recognition` `Explainability and Interpretability` `Representation Learning` `Computational Efficiency` `Multimodality` `Time Series` `Biomedical Data`

本研究探讨了基于可穿戴信号摘要统计量构建的分类器在未知受试者上的泛化能力，以及哪些传感器组合对活动识别有所贡献。作者评估了X-MECH这一紧凑表示方法，它从PAMAP2的13个可穿戴通道中，在200条按活动对齐的窗口上提取26个均值与标准差描述符，并采用八名受试者的留一受试者交叉验证进行评估，共涉及12类活动、9,627个窗口。在统一的评估策略下，500棵树的随机森林取得了82.81%±5.38%的受试者平均准确率与80.32%±7.48%的宏平均F1分数，优于固定参数的径向基支持向量机（准确率78.86%±9.77%，宏平均F1为76.06%±11.96%），但配对准确率差异未达到统计显著性（Wilcoxon检验p=0.5469）。采用500棵树随机森林进行的受控特征消融实验显示，仅使用18个加速度描述符（平均准确率84.30%）或20个加速度加心率描述符（84.59%）所得的准确率在数值上高于完整的26个描述符组合（82.81%），但两种提升均未达到统计显著性（两者p值均为0.8438）。探索性的分组置换分析表明模型对加速度通道存在较强依赖，但特征依赖性在不同受试者之间存在差异。与2,600个数值构成的参考窗口相比，该26值表示所含数值元素减少了99.0%，不过研究并未测量传输或能耗方面的节省；作者指出，由于原始窗口的构建依赖于活动标注和非因果插值，因此研究结果适用于回顾性的留一受试者识别，而不适用于自主流式处理或临床部署场景。

---

## 129. Keep or Fold? Routed Memory in a Small Speech Encoder, and Two Pitfalls of Small Architecture Comparisons

**arXiv ID:** 2612.27501 | [PDF](https://arxiv.org/pdf/2612.27501v1)

**作者:** Amirlan Kalmukhan `[一作]` `[通讯]`, Amirlan Kalmukhan

**关键词:** `Computation and Language` `Recognition` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Recurrent Neural Network` `Mixture of Experts` `Audio` `Sequential` `Benchmark`

本文测试了路由记忆（routed memory）机制——一种允许序列层逐词元决定将词元保留在精确键值缓存中还是将其折叠进固定大小的循环状态中的方法——并将其应用于语音识别，比较了五种参数量约2900万的CTC编码器，这些编码器在100小时的说话人过滤哈萨克语数据上以相同方式训练12,000步：双向Transformer、双向Conformer、因果Conformer，以及将其注意力分别替换为Ark路由记忆或Mamba-2的因果Conformer。所有模型都远未收敛，训练后的模型的词错误率（WER）约为该语料库已发表的15.6%的三到四倍。由于预注册的准确性检验未能得出可用结论，这一比较属于事后分析。相对于其所替换的因果Conformer，路由记忆配置在12,000步时将KSC2测试集WER从65.8%提高到68.7%（跨随机种子的配对自助法95%区间：差值为2.3–2.9和3.0–3.6个百分点），而在记录计算量大致匹配的情况下（种子0为0.315对0.319 GPU小时），其WER达到80.8%，相比之下为65.7%。预注册的效率检验在两种模式下也均告失败，记忆或吞吐量的每一项提升都以另一项指标的下降为代价。作者指出，在缺少固定比例对照的情况下，这一差距可能源于折叠了90%的帧，而非源于学习到的路由。此外，本文还指出了小型架构比较的两个陷阱：说话人过滤在多重比较下会剔除99.998%的训练数据（可通过伪说话人质心检验加以修复），以及当某次运行失败时，基于种子间离散度的平局判定区间会失去区分能力。

---

## 130. Breaking SEAtS: A Security Analysis of a Commercial Attendance System

**arXiv ID:** 2612.27592 | [PDF](https://arxiv.org/pdf/2612.27592v1)

**作者:** Zak Noble-Clarke `[一作]` (University of Southampton), Jeff Yan `[通讯]` (University of Southampton)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack`

SEAtS 是一个被广泛采用的商业平台，用于大学课堂出勤的自动化记录，在英国，它是签证合规方面的一项关键功能。本文首次对一款商业出勤系统进行了安全评估，聚焦于 SEAtS，并揭示出一系列级联式漏洞，致使该系统的核心前提失效。作者展示了这些缺陷如何被串联起来，从而实现大规模的自动化出勤欺诈，彻底破坏系统的完整性。研究结果凸显了设计与演进安全接口（API）所面临的更广泛挑战——这一任务以众所周知的困难著称，相关共识仍然有限——并揭示了若干此前未被报告的失效模式。论文还讨论了从中获得的经验教训以及可能的应对措施。

---

## 131. Structured-Edit Backdoors on Event Extraction: Inverting Time, Dropping Arguments, and a Task-Structure Defense

**arXiv ID:** 2612.27495 | [PDF](https://arxiv.org/pdf/2612.27495v1)

**作者:** Ruiyang Zhang `[一作]` `[通讯]` (Ryonix Labs Inc.), Ruiyang Zhang (Ryonix Labs Inc.)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Transformer` `Text` `Graph`

尽管文本后门攻击研究几乎完全集中于以单一"类别翻转"为目标的文本分类任务，本工作则研究一种结构化预测场景：在时间关系抽取器中植入触发器，使其在触发器出现时隐蔽地反转两个事件预测的时间顺序（BEFORE 与 AFTER 互换），同时保持干净样本的预测不受影响。在 MATRES 数据集上，一个固定的句首从句触发器仅投毒 1% 的训练样本对，即可将目标反转率提升至 0.56 ± 0.08（三个随机种子的均值，最高达 0.61），投毒比例升至 5% 时反转率达 0.84，而干净样本的微平均 F1 基本不变（仅下降 0.6 个点），结果远高于随机触发器（0.08）和随机标签（0.06）的对照设置。该攻击在第二个数据集 TB-Dense 上同样可复现（在相同训练预算下，1% 投毒时攻击成功率为 0.47），并可迁移至基于 T5 的生成式抽取器（1% 投毒时为 0.32 ± 0.18，5% 投毒时升至 0.63）。由于时间关系任务在文档事件图上遵循传递性、反对称性等全局约束，投毒会在被反转的边中留下结构性指纹，表现为约束违反率的升高；一种简单的推理阶段缓解方法——贪心约束解码——将每个违反约束的环中置信度最低的边重新标注为 VAGUE，在两个数据集上均以零干净准确率损失为代价，相对降低了 23%–40% 的反转率。为检验方法的通用性，作者还加入了第二个结构化攻击目标——事件论元抽取（RAMS）上的论元丢弃后门，该攻击更易于植入（仅需 1% 投毒，攻击成功率即饱和于 1.0），但也更为粗糙，其基于模式完整性的防御虽能检测出投毒（AUC 0.90）却无法予以纠正。所有结果均可通过公开代码和公开数据复现。

---

## 132. LR-AI: Evaluating an End-to-End LLM Pipeline from Search to Reading List for Systematic Reviews

**arXiv ID:** 2612.27586 | [PDF](https://arxiv.org/pdf/2612.27586v1)

**作者:** Yazan Alnakri `[一作]` (Innopolis University), Mouhib Alnoukari `[通讯]` (Syrian Private University)

**关键词:** `Information Retrieval` `Retrieval` `Classification` `Recommendation System` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Review/Survey Paper` `Benchmark`

系统综述中的检索与筛选工作可能需要数百人时的投入，而目前对大语言模型在此任务上的评估大多只测试在固定论文集合上的筛选环节，而非从研究问题到阅读清单的完整流程。作者提出了 LR-AI——一个开放的端到端流程，它只需输入综述主题（若有，还可输入其研究问题和纳入排除标准），便能自行生成检索式、检索学术数据库、用大语言模型筛选论文、追踪参考文献与被引论文，最终返回一份不超过 300 篇论文的排序阅读清单。在网络安全、软件工程、医学、精神病学和神经科学五个领域已发表的综述上进行评估时，作者以这些综述作者最终纳入的 475 项研究作为标准答案，结果显示 LR-AI 找到了其中 92% 的研究，并将其中的 66% 列入了清单；相比之下，在相同清单长度上限下，一个不使用大语言模型筛选、也不做引文检索、仅对数据库结果排序的弱基线只能覆盖 39%。筛选器保留了它所遇到的纳入研究的 93%，而剩余的损失大多可归因于两个可调设置：应用于引文检索所得论文的关键词过滤器，以及清单长度上限。在九种模型设置下筛选相同论文时，能力更强的模型倾向于在清单中保留更高比例的已选参考文献，而最弱的模型保留的最少。重复筛选的结果高度一致（平均成对 Cohen's kappa 为 0.79–0.87），先验知识检验则表明，模型回忆这些综述本身并未带来持续一致的优势。

---

## 133. Understanding Distribution Structure on Calibrated Recommendation Systems: A Study on Genre-Based Movie Recommendation

**arXiv ID:** 2612.27576 | [PDF](https://arxiv.org/pdf/2612.27576v1)

**作者:** Diego Correa da Silva `[一作]` (University of Klagenfurt), Frederico Araújo Durão `[通讯]`

**关键词:** `Information Retrieval` `Recommendation System` `Classification` `Explainability and Interpretability` `Tabular`

传统推荐系统会为用户画像生成最相关物品的列表，但可能忽略用户偏好中较不突出的方面。校准型推荐系统则将用户的偏好分布作为推荐列表的目标来解决这一问题。在此类流程中，每个用户由三个G维分布表示（其中G为体裁数量）：偏好分布、候选物品分布和推荐列表分布。本文通过在三个电影数据集的偏好分布上拟合十五种标注模型，将流程后续阶段的用户投射到由偏好衍生的分组上，并利用匹配不变性度量（包括经机会校正的ARI和AMI）、轮廓系数所衡量的凝聚度，以及跨五折的可重复性（结合离散度与近似统计检验）来考察这些分布的结构。结果显示，体裁分布仅呈现微弱而粗糙的结构：几乎所有划分模型与混合模型都只识别出两到四个组，轮廓系数最高不超过0.32，且可重复性仅限于较大数据集上的划分模型，并主要由稀少的单一体裁类别所驱动。在候选生成之后，用户对偏好分组的归属仅在机会水平上一致，并集中于单一组，尽管用户并非总是变得更相似；未经校准的Top-10列表无法恢复原始归属，而校准则能在一定程度上恢复其中相当一部分，恢复程度取决于具体的推荐系统。然而，在所使用的散度度量下，取值0.1至1.0的校准权重虽会替换部分推荐物品，却保留了列表的体裁构成及其失准状态，除上述恢复效果外未产生进一步的结构影响。

---

## 134. Artificial Non-Neuronal Networks (AN3)

**arXiv ID:** 2612.27568 | [PDF](https://arxiv.org/pdf/2612.27568v1)

**作者:** Samitha Somathilaka `[一作]` (University of Nebraska-Lincoln), Sasitharan Balasubramaniam `[通讯]` (University of Nebraska-Lincoln)

**关键词:** `Neural and Evolutionary Computing` `Representation Learning`

本文提出了一种新型人工智能架构——人工非神经元网络（AN3），其灵感源自细菌的基因调控网络。该研究的动机在于：生物智能同样可以在没有神经系统的生物体中涌现，因此有望提供超越当前占主导地位的人工神经元架构的替代计算原理。AN3 融合了异质计算单元与调控节点、对计算交互的动态调制、时序记忆以及进化学习等机制，这些机制共同旨在以紧凑的网络架构实现高计算表达能力、上下文感知的信息处理，以及从有限训练数据中进行有效学习。初步实验表明，AN3 能够使用相对较少的可训练参数、以紧凑的网络逼近非线性函数并对未见过的输入实现泛化。作者将这些结果定位为初步验证，并展望了将 AN3 发展为受非神经元生物系统启发的更广泛人工智能架构家族的研究机遇。

---

## 135. N-best Verifier for Semantic-ID Generative Retrieval

**arXiv ID:** 2612.27573 | [PDF](https://arxiv.org/pdf/2612.27573v1)

**作者:** Benyu Zhang `[一作]` (Meta), Shakhzod Ali-Zade `[通讯]` (Meta)

**关键词:** `Information Retrieval` `Retrieval` `Recommendation System` `Computational Efficiency` `Transformer` `Retrieval-Augmented Generation` `Sequential`

本文指出，用于训练语义ID（Semantic-ID）生成式检索模型的教师强制式下一词预测目标，与服务阶段在有限束搜索及SID到物品映射之后实际需要的多正样本物品排序目标之间存在错配，并强调这两个目标仅在受限条件下才一致（单一正样本候选、SID到物品的一一映射），而SID冲突以及无效或未被检索到的路径会破坏这些条件。作者提出N-best验证器（NBV），一种参数高效的、与服务对齐的后训练方法：由冻结的生成器产生其N-best物品池，NBV利用冻结的历史状态、候选SID嵌入和序列得分，来提升分配给池内相关物品的总概率，使其高于生成器自身的干扰项。在OpenOneRec实验中，仅训练一个3.23–4.82M参数的排序器（相当于对应生成器规模的0.06–0.19%），而生成、搜索和映射过程保持固定；在四个已发布的OpenOneRec骨干模型上，与在相同物品池上进行似然排序相比，NBV将短视频推荐的Recall@32提升13.7–14.6%，Pass@32提升14.2–16.2%，并显著改善广告推荐。一个参数量匹配的DIN改造版本保留了其中大部分增益，但在16项任务—骨干—指标对比中的14项上落后于NBV，可作为对照实验，在固定冻结生成器表示、池匹配监督信号和参数量的同时，单独考察打分架构的影响。在YaMBDa-5B上，固定式与每日更新的NBV分别将平均R@100相比RQ-NTP提升7.35%和9.39%。

---

## 136. Who Leads Next, and When? Adaptive Leader Management in BFT Data Management Systems

**arXiv ID:** 2612.27553 | [PDF](https://arxiv.org/pdf/2612.27553v1)

**作者:** Muhammad Hamza Khawaja `[一作]` (Stony Brook University), Mohammad Javad Amiri `[通讯]` (Stony Brook University)

**关键词:** `Databases` `Optimization` `Safty and Privacy` `Reinforcement Learning`

部署于不可信环境中的分布式数据管理系统依赖拜占庭容错（BFT）共识协议来对交易进行排序，而由于此类协议大多基于领导者，其性能取决于两个决策：何时更换领导者，以及下一个应由哪个副本担任领导者。作者通过实验表明，在这两个决策上不存在一种固定组合能够在所有故障条件和部署环境下都表现最佳。他们提出了 Taj 系统，该系统通过在窄接口之后将领导者管理与复制过程相分离，从而在运行时对这两个决策进行自适应调整，使其无需修改即可运行于不同的复制协议之上。每个副本都运行一个基于上下文多臂老虎机的学习智能体，该智能体根据各副本达成一致认可的度量指标来选择下一种组合，使得正确副本无需中央协调者即可收敛到相同的选择，即使拜占庭副本上报虚假度量也是如此，并确保切换过程绝不会损害安全性。在局域网环境中，Taj 提交的交易数量比固定组合高出 21% 至 288%；而在广域网环境中，虽然各种组合的吞吐量相当，Taj 仍将最佳固定组合的延迟降低了 50%。

---

## 137. An Automated Multi-Source Framework for Constructing Domain-Specific Literature Corpora for AI-Driven Knowledge Extraction

**arXiv ID:** 2612.27564 | [PDF](https://arxiv.org/pdf/2612.27564v1)

**作者:** Zinia Sultana Joti `[一作]` (New Jersey Institute of Technology), Dibakar Datta `[通讯]` (New Jersey Institute of Technology)

**关键词:** `Information Retrieval` `Retrieval` `Data-Centric Learning` `Drug Discovery` `Retrieval-Augmented Generation` `Text` `Biomedical Data`

基于文献的人工智能系统（如检索增强生成与自动化文献策展）高度依赖其文献获取阶段，然而该阶段却很少被明确说明或量化评估。作者提出了一个开放、模块化的流程，用于构建特定领域的全全文文献语料库，并在每个阶段报告可测量的指标：以十个模板族生成的锚定查询被提交至 Crossref、arXiv、PubMed 和 OpenAlex，随后对记录进行去重，采用透明的领域加权词法函数进行评分，并交由级联解析器依次查询五个开放获取位置，直至获取到有效的 PDF 全文。在癌症药物递送中的纳米颗粒—膜相互作用这一主题上，以每个来源 500 条查询应用于该流程，结果将 42,918 条原始记录缩减为 5,863 条相关记录和 1,229 份经过验证的 PDF；各来源表现出互补性，95% 的相关记录仅出现在单一来源中，且没有任何单一来源贡献超过 41%。总获取率为 21.0%，可分解为 URL 覆盖率（53.2%）与下载成功率（39.4%）；在 arXiv 之外，各来源的下载成功率均约为 30%，使得覆盖率成为主要差异因素；获取率还与相关性呈反向变化，从最低评分段的 23% 降至最高评分段的 14%，而在 100 条人工标注的最高评分记录中有 93 条为相关记录（95% 威尔逊区间为 0.86–0.97）。在电光材料领域进行的交叉检验中，仅替换词汇包即使获取率提升至 37.3%，这归因于 arXiv 更高的覆盖率；由于领域逻辑完全包含在该词汇包中，该流程具有领域无关性，可跨领域迁移。

---

## 138. Beyond Object-Centric Explanations: A Mechanistic View of Spatial Reasoning in Vision-Language Models

**arXiv ID:** 2612.27517 | [PDF](https://arxiv.org/pdf/2612.27517v1)

**作者:** Jie Cai `[一作]` (Georgia Institute of Technology), Jesse Thomason `[通讯]` (Georgia Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality`

本文研究了视觉-语言模型（VLMs）进行空间推理的内在机制，而这一能力目前仍缺乏充分理解。通过对位置编码和注意力流进行区域级干预，作者揭示出背景词元之间的交互提供了推理所需要的空间上下文信息，而大语言模型则通过稀疏的、专门化的注意力头来读取这些信息。在不同VLM上的实验表明，仅将2.4%–19.6%的注意力头限制为只能访问背景或只能访问目标的视觉信息，即可保持接近完整的准确率，这说明所有注意力头并不需要统一的视觉访问权限。基于这些发现，作者提出了一种针对特定注意力头的视觉KV缓存压缩方法：为已识别出的背景头保留完整的视觉上下文，同时压缩其余头的视觉KV，而非对每个头施加统一的词元预算。该方法在仅保留不足30%视觉KV条目的情况下，仍能维持空间推理任务及通用视觉-语言基准上的准确率，为基于VLM空间推理机制理解的高效化提供了一种切实可行的效率提升途径。

---

## 139. acumen: optimizing package-specific agentic skills

**arXiv ID:** 2612.27552 | [PDF](https://arxiv.org/pdf/2612.27552v1)

**作者:** Pau Badia-i-Mompel `[一作]` (Stanford University), Anshul Kundaje `[通讯]` (Stanford University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Biomedical Data` `Benchmark`

本文研究了书面化的智能体技能——即在不修改模型参数的情况下，为通用编程智能体提供特定软件包知识的文本指令——是否真能提升智能体在相关任务上的表现，以及智能体是否会主动选择加载这些技能。作者提出了 acumen 框架，该框架通过跨多种智能体模型的迭代式定量评估来开发并优化特定软件包的技能，在精选任务上衡量任务成功率、技能加载率与执行成本，并利用智能体失败反馈来改进指令，同时可选地辅以维基风格的长期记忆；最终通过验证任务挑选出表现最佳的版本，在留出测试实例上进行评估，并可随软件包一同分发。作者将该方法应用于 decoupler（一个用于组学数据富集分析的 Python 软件包），分别使用 Claude Fable 5.1 和 GPT-6 Astra 独立生成并优化技能，并在 Anthropic 与 OpenAI 的七种智能体模型上进行评估。结果显示，仅凭单一提示从代码库生成且未经进一步优化的技能，相比无技能基线并未带来显著提升；而使用 Claude Fable 5.1 优化后的技能，将各模型在留出任务上的平均成功率从 54%（无技能）提高到 93%，并将平均技能加载率从使用未优化技能时的 45% 提高到 85%，在两家供应商的全部七种模型上均改善了性能，且未增加单次智能体运行的平均成本。研究结果高度依赖于优化所用的模型：使用 GPT-6 Astra 优化的技能仅取得 62% 的平均留出任务成功率和 56% 的平均技能加载率，明显低于 Claude Fable 5.1 优化后的结果。这些发现确立了 acumen 作为一个用于生成、实证验证并分发特定软件包智能体技能的框架，能够提升智能体在使用专业化科学软件时的可靠性。

---

## 140. RAG Components Are Not Independently Rankable

**arXiv ID:** 2612.27580 | [PDF](https://arxiv.org/pdf/2612.27580v1)

**作者:** Vishnu Prasad Vijaya Kumar `[一作]` (PleIAs), Ivan P. Yamshchikov `[通讯]` (PleIAs)

**关键词:** `Information Retrieval` `Retrieval` `Data-Centric Learning` `Explainability and Interpretability` `Retrieval-Augmented Generation` `Text` `Benchmark`

本文关注检索增强生成（RAG）系统中一个长期存在的难题：由于各系统通常仅作为完整流水线被整体比较，性能提升难以归因到具体组件。作者在统一的上下文预算下，采用全因子设计并配合成对组件替换的方式，对分块、检索、融合与重排序四个环节进行了评估，并在五个基准数据集上开展测试。研究结果表明：分块器的效果取决于使用其输出的检索器；BM25 融合的作用方向会随领域不同而反转；而在所测试的干预手段中，只有重排序在各种上游配置下始终带来收益。此外，基于论断层面的转变分析显示，相近的净召回率可能掩盖可见证据的截然不同的变化。这些结果说明，RAG 组件无法就证据供给能力进行独立排序，从而凸显了采用交互感知的评估方式、而非"胜者通吃"式流水线比较的必要性。

---

## 141. StruJEPA for Elastic AI-RAN Inference: Structure-Masked Predictive Learning and Budget-Aware Deployment

**arXiv ID:** 2612.27688 | [PDF](https://arxiv.org/pdf/2612.27688v1)

**作者:** Kuiyuan Ding `[一作]` (Beijing University of Posts and Telecommunications), Meng Zhang `[通讯]` (Institute of Information Engineering, Chinese Academy of Sciences)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Neural Architecture Search` `Contrastive Learning`

在无线接入网络中部署人工智能需要推理模型既能适应动态变化的计算预算，又能满足严格的时延约束，然而现有大多数AI-RAN研究仅针对固定架构优化任务精度，忽视了弹性部署问题。为此，本文提出了StruJEPA，一种结构掩码联合嵌入预测架构，将每个弹性子网络建模为完整模型的一种结构掩码视图。在训练过程中，一个共享的补全模块为缺失组件提供可学习表示，并由一个层级感知的结构预测器将其映射为特定层的结构先验，使紧凑子网络能够更好地逼近完整模型的功能行为。训练分两个阶段进行：首先通过结构补全预热来学习结构先验，随后在多种宽度—深度配置下对可部署的弹性骨干网络进行微调，所有辅助补全模块在推理阶段均被移除。在部署阶段，一种基于在线校准的预算感知策略根据补全样本更新各子网络的风险值，并将每个运行时预算映射到风险最低的可行子网络，其决策开销可忽略不计。在信道估计任务上的实验表明，StruJEPA在0.332毫秒时延预算下实现了−31.00 dB的均方误差，比最优的可行弹性基线高出4.67 dB。

---

## 142. Foldable Reconfigurable Intelligent Surface for Full-Space Beamforming

**arXiv ID:** 2612.27685 | [PDF](https://arxiv.org/pdf/2612.27685v1)

**作者:** Ye Yuan `[一作]` (The Hong Kong Polytechnic University), Shuowen Zhang `[通讯]` (The Hong Kong Polytechnic University)

**关键词:** `Information Theory` `Optimization` `Physics Related`

传统可重构智能表面（RIS）主要为平面结构，这限制了其在三维环境中的空间自由度与波束赋形自适应能力。为克服这一几何约束，本文提出了一种由两个平面面板通过机械铰链连接而成的可折叠RIS，其中所形成的折叠角在电子相移之外提供了一个额外的连续控制变量，从而在统一结构内实现多种空间构型。本文建立了通用的准静态块衰落信道模型，并通过联合优化折叠角与散射系数构建了可达速率最大化问题，进而提出了一种将最优相位对齐与折叠角搜索相结合的高效求解方法。在几何视距信道模型下，远场性能分析将相干合并因子与依赖于几何结构的增益分离开来。由于平面RIS是可折叠RIS在折叠角为π时的特例，因此对于任意有限阵列规模，优化后的可折叠RIS的性能均有保证不会劣于平面RIS，并且通常能够通过面板重定向获得更高的信道增益，数值结果验证了所提架构在可达速率上的增益。

---

## 143. Implicit Manifold Reconstruction by Potential Learning with Diffusion Score Function

**arXiv ID:** 2612.27677 | [PDF](https://arxiv.org/pdf/2612.27677v1)

**作者:** Shiliang Zhang `[一作]` (ShanghaiTech University), Jiayu Zhai `[通讯]` (ShanghaiTech University)

**关键词:** `Machine Learning` `Optimization` `Representation Learning` `Diffusion model` `Score-based Model` `Stochastic Differential Equation` `Point Cloud`

本文提出了一种用于从无定向点云进行隐式流形重建的分数引导势函数学习框架。该方法利用方差爆炸（variance-exploding）扩散过程，即向流形支撑的分布中加入尺度为 σ 的各向同性高斯噪声，从而得到一个边际密度，并对其分数函数进行了理论分析。作者证明，在目标流形的 O(σ)-管状邻域内一致地成立：缩放后的分数满足 σ²s_σ(x) = π(x) − x + O(σ²)，其中 π(x) 为到流形的最近点投影。经验分数通过输入点云直接计算，采用高斯加权的样本重心，并据此建立了逐点的高概率投影估计。随后，通过在流形附近拟合经验分数位移、同时在该区域之外保持分数方向对齐，学习得到势函数 H_θ = ½Φ_θ²；在适当的假设下，所学习到的势函数在远离流形处被证明严格为正，从而排除了外部无支撑的零值分量。数值实验表明，该方法能够实现精确重建并有效抑制虚假表面（ghost surfaces）。

---

## 144. Pantin: Predicting 3D Articulations From Continuous Representations

**arXiv ID:** 2612.27679 | [PDF](https://arxiv.org/pdf/2612.27679v1)

**作者:** Louis Martinez `[一作]` (Lamarck Labs), Maks Ovsjanikov `[通讯]` (LIX,cole Polytechnique, IP Paris)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Pose Estimation` `Segmentation` `Contrastive Learning` `Auto Encoder` `Gaussian Splatting` `Point Cloud` `Mesh` `Benchmark`

从单一静态姿态预测铰接物体的运动学本质上存在歧义，例如衣柜门既可能滑动也可能摆动。近期方法通过渲染视图利用视觉-语言模型的语义知识来缓解这一歧义，而本工作则研究仅凭三维几何能够恢复出多少铰接结构。作者提出了Pantin，这是一个在同一物体的两种姿态上以对比目标训练的编码器，其中共同运动的点获得相似的特征，而被更多关节分隔开的部件其特征则相互远离。在测试阶段，Pantin仅从单一静态形状推导出全部运动学属性：通过对特征进行聚类来恢复铰接部件，从预测的扭转场（twist field）中读取关节，并通过可绘制的障碍函数获得运动范围限制。在三个基准上，给定部件数量的情况下，Pantin在恢复部件方面比仅使用几何信息的方法更准确，并在该任务上与视觉-语言模型引导的方法相当；而在嵌套运动部件方面，它比这两类基线方法都更准确地捕捉了运动学结构。Pantin还能在无需重新训练的情况下泛化到真实世界数据，例如反投影的高斯泼溅（Gaussian splats），并且其特征沿运动链将物体划分为更精细的部件。

---

## 145. PhysOne 1.0: Geometry-Aware Attention and Mixture-of-Experts for Physics Foundation Model

**arXiv ID:** 2612.27674 | [PDF](https://arxiv.org/pdf/2612.27674v1)

**作者:** Jiashan Gao `[一作]` (Shanghai Suochen Information Technology Co., Ltd.), Hao Chen `[通讯]` (Shanghai Suochen Information Technology Co., Ltd.)

**关键词:** `Machine Learning` `Representation Learning` `Optimization` `Transformer` `Mixture of Experts` `Mesh` `Physics Related`

在多个工程领域上训练统一的神经模拟器极具挑战性，因为不同任务的几何构形与控制方程各不相同。为此，PhysOne 被提出作为一种稀疏神经算子，它在各域之间共享几何表征，同时采用专门的专家混合（mixture-of-experts）结构来完成与物理相关的变换。该模型使用一个连续编码器，以计算点的坐标及其可用的几何、材料、边界条件和工况数据来表示每个点，并通过多尺度注意力机制利用相对位置、方向和邻域结构来捕捉点间相互作用。一个 top-k 路由器将局部特征与全局几何摘要相结合，为每个点选择相应的专家，同时借助共享专家和跨物理记忆机制实现任务间的关联，并由任务专用解码器恢复具有不同物理含义和量纲的场。该模型在飞行器空气动力学、车辆碰撞动力学、超材料声学和汽车电磁学等任务上进行了评估，取得的相对 L2 误差最优值分别为：飞行器气动力 0.0645、汽车碰撞 0.0042、亥姆霍兹问题 0.0160、电磁近场 0.0157、电磁远场 0.0047。

---

## 146. Inlining MLIR with Machine Learning Guided Optimization

**arXiv ID:** 2612.27620 | [PDF](https://arxiv.org/pdf/2612.27620v1)

**作者:** Andrew Kallai `[一作]` (University of Delaware), Sunita Chandrasekaran `[通讯]` (University of Delaware)

**关键词:** `Programming Languages` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning`

本研究在 LLVM 机器学习引导优化（MLGO）框架的扩展中，探索将强化学习与模仿学习相结合，直接从多层中间表示（MLIR）中学习内联策略，以解决传统 LLVM IR 优化遍依赖人工设计的启发式规则、在结构独特的代码上难以良好泛化的局限。所提出的方法将内联建模为迭代式决策问题：强化学习智能体观察由 IR 提取的程序特征，并为各个调用点选择是否内联；策略通过编译过程产生的优化反馈离线训练，随后部署于 ClangIR 编译阶段，将学习得到的内联决策应用于 C/C++ 程序经 ClangIR 下降生成的 MLIR 的 LLVM 方言。作者在 C/C++ 程序语料库上评估了优化效果、对未见过程序的泛化能力以及强化学习策略训练的稳定性，并通过对比实验在 LLVM IR 阶段应用学习得到的内联策略，以考察现有 MLGO 框架所作内联决策的相对有效性。作者报告称，在以缩减二进制体积为优化目标时，该方法展示了强化学习改进编译器 MLIR 内联决策的潜力。

---

## 147. Invariant Neural Closures for Fiber Orientation: Tensor Structure, Realizability, and Admissible Reconstruction

**arXiv ID:** 2612.27655 | [PDF](https://arxiv.org/pdf/2612.27655v1)

**作者:** Majid Rahmanov `[一作]` `[通讯]`, Majid Rahmanov

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Fibre Orientation Distribution` `Physics Related`

本文研究的问题在于：用于纤维取向的神经闭合模型即使保持了张量对称性、缩并性和旋转协变性，仍可能预测出任何物理上可实现的纤维取向分布都无法产生的矩。作者分析了一种针对短纤维悬浮液的不变量神经闭合模型，该模型将二阶矩的两个不变量映射为四阶张量基的三个系数，并证明对于任意的网络权重，该表示中未经缩放的sigmoid输出会将取向一致的轴向四阶矩限制在至多143/175，并迫使横向四阶矩取负值。对于固定的横观各向同性轴，在给定轴向二阶矩条件下，可实现的轴向四阶矩构成区间 s² ≤ k ≤ s，而将该区间的预测值进行截断可在Frobenius范数意义下得到最接近的可容许张量。在由81个轴对称Bingham分布构成的网格上，仅系数取值范围就排除了59个情形的可实现性，冻结网络在65个情形中失效；投影方法消除了这些失效，并将平均相对Frobenius误差从0.2943降至0.0390，而投影后的线性闭合模型达到0.0357，两种投影方法在63个情形中选择了相同的下界。这些静态测试分离出了物理约束的作用，另一项解析计算则表明该约束如何在轴对称状态空间的边界上控制演化的方向。

---

## 148. The sharp deadline cap for seven pinwheel tasks

**arXiv ID:** 2612.27613 | [PDF](https://arxiv.org/pdf/2612.27613v1)

**作者:** Daniel Dutu `[一作]` `[通讯]`, Daniel Dutu

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究了七项任务、截止期（deadline）为任意正整数情况下的风车调度（pinwheel scheduling）问题，其中风车调度是指为每个时间片分配一项任务，使得每项任务在每一个规定长度的窗口内都出现。作者提出了一个精确的均匀截断定理，证明将所有大于81的截止期替换为81可以保持可行性，即使同时修改多个截止期也是如此。对于72至80之间的每一个整数上限，所有因截断而丧失可行性的实例在置换意义下均属于同一个族，该族的特征是前六个截止期为3、5、7、7、17和53，第七个截止期至少为81。一个长度为162的循环调度在该边界处验证了可行性，而另一种利用已流逝时间向量进行的计算则排除了第七个截止期为80的可能性。为确立该上界，作者使用显式调度与有限证书对排序后的六维定义域进行了划分，这些证书对空闲时间片数量给出界；这些证书覆盖了全部470,155,077个截断截止期的排序六元组，并且可以独立验证，而无需重复产生它们的搜索过程。

---

## 149. MDOBench: A Coding Benchmark for Multidisciplinary Design Optimization

**arXiv ID:** 2612.27619 | [PDF](https://arxiv.org/pdf/2612.27619v1)

**作者:** Tianyang Huang `[一作]` (University of California, San Diego), John T. Hwang `[通讯]` (University of California, San Diego)

**关键词:** `Artificial Intelligence` `Optimization` `AI Code Assistant` `Large Language Model` `Benchmark`

具有中大型设计变量规模的多学科设计优化（MDO）问题通常借助基于梯度的工作流求解，这需要编写三个组成部分：将设计变量映射到目标与约束的原始模型、计算目标函数梯度与约束雅可比矩阵的导数模型，以及整体的MDO求解算法。尽管大语言模型（LLM）有望缓解这一实现瓶颈，但目前尚无基准测试来评估其实现并求解此类广泛问题的能力。作者提出了MDOBench，这是一个包含66个MDO问题的基准测试集，并配有无需LLM参与的评测工具，用于将提交结果与源自开源MDO代码库和工程文献的参考实现进行比对校验；其中原始模型和导数模型均对照这些参考实现进行验证，候选MDO解则通过利用参考实现的梯度检验一阶必要条件来完成验证，从而避免了穷举局部极小值列表的需求。该问题集采用模块化设计，由98个经人工验证的可复用组件组合构成50个模型，进而生成66个优化问题；同时提出了两种评分机制：一是基于任务完成度以及生成代码相对于参考实现的运行时间的排行榜得分，二是通过Dolan-Moré性能剖面将运行时间与最快正确提交进行比较的效率得分。在优化任务上，编码智能体取得的最高排行榜得分为100分中的64.7分，作者随论文一同发布了评测工具、问题集及一个评审网站。

---

## 150. Federated learning of 3D point clouds for geometric qualification of gears

**arXiv ID:** 2612.27682 | [PDF](https://arxiv.org/pdf/2612.27682v1)

**作者:** Juliana Tu `[一作]` (University of Michigan), Chenhui Shao `[通讯]` (University of Michigan)

**关键词:** `Machine Learning` `Classification` `Federated Learning` `Point Cloud`

本工作研究了联邦学习（FL）作为一种隐私保护框架，用于在三维点云数据上协同训练基于PointNet++的齿轮几何合格性判定模型，旨在应对带标注训练数据往往分散于各工厂、且因隐私限制和文件体积庞大而难以集中汇聚的难题。研究采用集中式学习、联邦学习和各工厂独立学习三种范式对模型进行评估，数据来源于合成数据集MFGNet-Gear，包含三种齿轮设计和四个质量等级，并设计了三个案例研究，分别考察数据碎片化、数据稀缺和设计异质性的影响。当固定数量的1,620个零件被拆分至3至45家工厂时，联邦学习的准确率保持在约70%至76%之间，接近集中式学习的性能，而各工厂独立学习的准确率在45家工厂时下降至约55%。在三家工厂的数据稀缺情形下，随着每个工厂的本地训练数据从12个零件增至192个零件，联邦学习准确率从约48%提升至约73%。关于设计异质性，按设计类别分别组建联邦可使平均准确率较独立学习提高1.2个百分点，而将异质设计纳入单一全局联邦则使其降低0.3个百分点，这表明在构建联邦协作结构时应考虑零件设计的相似性。上述发现共同表明，联邦学习能够在保持数据本地性的同时逼近集中式学习的性能，且联邦的组织方式对异质性制造环境具有重要影响。

---

## 151. Blind audio effects estimation with parameter-domain flow matching

**arXiv ID:** 2612.27650 | [PDF](https://arxiv.org/pdf/2612.27650v1)

**作者:** Tancrède Martinez `[一作]` (Sony Computer Science Laboratories), Ben Hayes `[通讯]` (Sony Computer Science Laboratories)

**关键词:** `Sound` `Generation` `Optimization` `Flow-based Model` `Audio`

本文研究了盲音频效果估计问题，其目标是从一个固定的效果器库中挑选出一条有序的效果器链，以复现目标信号中所包含的处理效果，这一设定反映了音乐制作人从个人效果器库中搭建效果链的实际工作流程。作者指出，该问题本质上是病态的（ill-posed），因为由于对称性的存在，多种效果器的排列顺序与组合方式都可能产生相同的结果。为应对这一挑战，他们采用了一种基于置换等变流匹配（permutation-equivariant flow matching）架构的生成式框架。作者报告称，在音频重建指标以及一项听音测试中，他们的方法均优于回归方法和推理时优化基线，并且取得这些结果所需的推理成本仅为优化基线的一小部分，同时无需提供干声参考信号。

---

## 152. SkipBand: Training VLMs on Questions That Are Hard, but Not Too Hard

**arXiv ID:** 2612.27653 | [PDF](https://arxiv.org/pdf/2612.27653v1)

**作者:** Shahrzad Esmat `[一作]` (Pandita AI Inc.), Harish Kashyap `[通讯]` (Pandita AI Inc.)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Vision Language Model` `Reinforcement Learning` `Image` `Text` `Multimodality`

本文关注的是在视觉语言模型的可验证奖励强化学习中，基于难度的题目筛选所带来的计算开销：此类筛选器需要从采样回答中估计每道题目的难度，因而必须在训练开始前对整个题库生成回答，其代价相当于训练本身所生成回答数量的五分之一。作者提出 SkipBand，它通过模型对正确答案的置信度在单次前向传播中为题目排序，但与 UFO-RL 在置信度最接近题库均值的题目上训练不同，SkipBand 跳过模型置信度最低的那些题目，转而在紧邻该阈值之上的题目区间上训练——即难度大但并非最难的题目。在关于 DOCCI 照片的 3,023 道感知类题目中选取 1,000 道，以相同训练步数训练 Qwen3-VL-8B-Instruct，SkipBand 在留出的 DOCCI 题目上三次运行的平均准确率为 49.9%（未经训练的模型为 38%），而随机选择为 47.4%，模型置信度最低的 1,000 道题为 48.8%；在单次运行中，它比 UFO-RL 那样围绕题库均值的同规模题目区间高出 2.82 个百分点。在 691 道从未进入训练的留出几何题上，SkipBand 达到 84.5%，随机选择为 83.2%，并且在两个留出集上，SkipBand 在同规模筛选方案中均取得最高平均准确率。当应用于规模更大的 5,808 道几何题库时，同一规则比随机选择高出 0.98 个百分点。

---

## 153. Phase-MoE: A Co-Design to Bound the Expert Explosion in Block Diffusion Language Models

**arXiv ID:** 2612.27657 | [PDF](https://arxiv.org/pdf/2612.27657v1)

**作者:** Van-Hoan Trinh `[一作]` (Technical University of Munich), Stefan Bauer `[通讯]` (Technical University of Munich)

**关键词:** `Machine Learning` `Computational Efficiency` `Generation` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Diffusion model` `Text`

块扩散语言模型（BDLM）通过自回归方式逐块生成文本，并在每个块内利用双向注意力并行地对词元进行去噪，而扩展其容量的标准方法是采用专家混合（MoE）架构。然而，在块解码过程中，路由器对每个词元独立地选择专家，因此尽管单个词元仅激活少数几个专家，同一块内的各个词元却可能共同激活几乎整个专家池——作者将这一现象称为"专家爆炸"（Expert Explosion）。这会使从高带宽内存加载权重到片上SRAM的环节成为内存瓶颈；而在连续批处理下问题进一步加剧，因为并发请求在内容和去噪阶段上各不相同，限制了跨请求的专家权重复用。作者证明，即使每个请求只使用少量专家，被一起解码的多个请求仍可能激活某一层中几乎全部的路由专家。为解决该问题，他们提出了Phase-MoE，通过利用块的去噪阶段（以其被掩码词元的数量界定）来协同专家路由与请求调度：在训练阶段，相位约束MoE依据去噪阶段限制路由器可用的专家池，而在计算受限的预填充阶段则不对路由施加限制；在推理阶段，相位调度器将处于相近去噪阶段的请求归组，使来自不同请求的词元能够复用相同的专家权重。在连续批处理场景下，采用Top-128专家池的推荐Phase-MoE配置在保持生成质量的同时，将不同专家激活数量减少了44.9%，MoE核延迟降低了31.8%，端到端吞吐量相比无约束的先来先服务（FCFS）提升7.3%（相比检查点匹配的FCFS基线提升12.8%）；若将专家池进一步收紧至Top-96，上述改善分别扩大至56.2%、38.5%和8.3%的吞吐量提升（相比匹配的FCFS基线为13.3%）。

---

## 154. Fulfillment Networks as Random Graphs: Two Degree Distributions Predict Aggregate Behavior

**arXiv ID:** 2612.27640 | [PDF](https://arxiv.org/pdf/2612.27640v1)

**作者:** Daniel Russo `[一作]` (Columbia University), Harrison Waldon `[通讯]` (Amazon)

**关键词:** `Machine Learning` `Optimization` `Graph`

本文研究了为评估履约网络的库存状态是否足以应对下一笔订单，最少需要多少信息，将库存快照建模为一个连接商品与有货设施的随机二部图。作者提出了一个库存配置模型，该模型依据图中观测到的度分布进行校准——其中编码了产品广度（有库存某商品的设施比例）与设施广度（某设施有货品类所覆盖的需求比例）——其余边则独立抽取。作者利用全球最大履约网络之一的细粒度数据，将预测概率与观测频率进行了比较，涵盖数百个事件，涉及订单规模、距离、购物篮构成以及可用设施集合，包括某商品在附近有货、单个设施能够履约整笔订单、以及多个设施能够履约整笔订单等情形；平均绝对误差低于一个百分点，且省略任一广度分布都会降低预测精度。在一个风格化的空间设定中，作者刻画了产品广度与设施广度之间的不对称性：对于单商品订单，期望行驶距离与产品广度倒数的需求加权均值成正比，因此在均值固定时，产品广度的离散程度越大，行驶距离越长；而对于多商品订单，最优的设施广度分布是在给定产品广度的约束下尽可能离散，并呈现出一种嵌套式备货模式，可使到能够履约整笔订单的设施的期望距离最小化。

---

## 155. Energy-Efficient LLM-Based Decompilation via a Two-Stage Pipeline on Constrained Hardware

**arXiv ID:** 2612.27649 | [PDF](https://arxiv.org/pdf/2612.27649v1)

**作者:** Rodolphe Picot `[一作]` (Polytechnique Montréal), Gabriela Nicolescu `[通讯]` (Polytechnique Montréal)

**关键词:** `Cryptography and Security` `Computational Efficiency` `AI Code Assistant` `Data-Centric Learning` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Sequential` `Benchmark`

本文研究了基于大语言模型（LLM）的二进制可执行文件反编译问题，指出现有方法资源消耗极高且主要针对单函数程序。作者提出了一种面向受限硬件的轻量级两阶段反编译流水线，将基于LLM的反编译扩展到多函数程序。他们构建了一个全新的数据集，包含结构多样的合成C程序及其对应的汇编代码，该数据集由两个不同的LLM生成，以在训练数据与测试数据之间刻意制造分布偏移。该系统使用一个经过微调的70亿参数模型完成主要反编译任务，并辅以一个仅用于推理的240亿参数模型进行针对性的编译错误修复，从而在严格的内存与算力约束下实现高效处理。为便于与已有工作直接比较，作者将LLM4Decompile框架适配到多函数场景，在保留跨函数依赖关系的同时自动重建统一头文件。基于抽象语法树相似度、词法相似度、编译成功率和执行相似度的实验评估表明，该方法在结构和文本保真度上具有竞争力，并在编译成功率和执行成功率上超越了LLM4Decompile基线，且仅需在商用级硬件上运行。此外，与现有的基于迭代精炼的方法相比，该方法将能耗降低了85%，因而适合在资源受限环境中实现可持续部署。

---

## 156. Solving the Inverse Problem for the Bloch--McConnell Equations in Quantitative CEST MRI

**arXiv ID:** 2612.27629 | [PDF](https://arxiv.org/pdf/2612.27629v1)

**作者:** Chu Chen `[一作]` (University of Cambridge), Davide Murari `[通讯]` (University of Cambridge)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Ordinary Differential Equation` `Biomedical Data` `Magnetic Resonance Imaging`

本文研究化学交换饱和转移（CEST）Z谱有限采样下空间变化池分数与交换速率的非线性参数辨识问题，其中底层的Bloch-McConnell（BM）动力学相互耦合且需被反复求解。作者利用未知参数场的隐式神经表示（INR）结合可微BM正向映射来构建该问题：由一个坐标网络提供共享的空间参数化，并以谱保真项与频率导数项共同定义数据失配。在所比较的适用于刚性射频驱动正向系统的可微求解器中，Radau IIA的综合表现最佳。对底层动力学的压缩性分析验证了上述经验证据，表明数值求解器的正向稳定性是实现目标参数场高效重建的基础。针对正向离散化与参数反演重建的数值实验表明，所提出的框架在多种激励设置下均能达到规定精度，且所需时间网格比已有方法显著更粗，从而为BM定量分析提供了一条高效途径。

---

## 157. Advancing Agentic Code Generation and Optimization for AMD AI Engines

**arXiv ID:** 2612.27623 | [PDF](https://arxiv.org/pdf/2612.27623v1)

**作者:** Shixin Ji `[一作]` (Brown University), Peipei Zhou `[通讯]` (Brown University)

**关键词:** `Hardware Architecture` `Optimization` `AI Code Assistant` `Computational Efficiency` `Large Language Model` `Agentic AI` `Benchmark`

为AMD AI引擎（AIE）编程以实现高性能边缘深度神经网络推理，需要同时具备通用计算机体系结构知识和特定平台的微架构特性专业知识；尽管基于大语言模型的智能体已成功为GPU生成高性能CUDA代码，但面向AIE的内核与图生成仍在很大程度上未被探索。作者提出了ATLAS——一套面向AIE编译、优化与组合的智能体化工具链及数据集，包含针对VEK280上AIE-ML v1的180个单内核设计点和34个算子级设计点，其中每个设计点均包含一个高效的人工调优参考设计以及可复用的参考测试。ATLAS框架通过"实现—评估—诊断"循环，借助技能（skills）嵌入硬件知识，从而生成单瓦片级和算子级的AIE程序。作者报告称，ATLAS实现了100%的代码生成正确率，并在单瓦片任务和算子任务上分别取得8.17倍和2.21倍的平均性能提升，优于人工编写的参考设计。引入技能后，相较于同一模型在无技能条件下的表现，GPT-6 Astra的算子平均性能进一步提升15%，GPT-5.6-Luna提升49%，DeepSeek 4.1-Flash提升83%。为展示前向可移植性，作者演示了ATLAS数据集与可复用硬件知识如何促进VEK385上AIE-ML v2的代码生成，并在Polybench内核上对ATLAS进行了测试；此外还提供了一个案例研究，说明ATLAS如何在人类专家参与的闭环中，将开发工作推进到超越内核级或算子级优化的应用级开发。

---

## 158. Demo: Blocking Silent Safety Regressions in Prompt Optimization for Health AI

**arXiv ID:** 2612.27693 | [PDF](https://arxiv.org/pdf/2612.27693v1)

**作者:** E. Barreto-Ojeda `[一作]` (League Labs), A. E. G. F. Arnold `[通讯]` (League Labs)

**关键词:** `Machine Learning` `Safty and Privacy` `Optimization` `Classification` `Prompt Engineering` `Large Language Model` `Text` `Biomedical Data`

反思式提示优化器能够在提升总体准确率的同时，悄然丧失稀有但关键的安全行为，例如正确升级危机信息。作者提出了 gepa-guard，它保留 GEPA 的标量目标函数，但会拒绝那些使种子提示已通过某项具名检查发生退化的候选提示：既检查采样数据行，也检查一个固定的受保护底线集合，拒绝无法验证的提案，并为每一次退化否决记录失败的检查项。在合成健康分诊数据上，五个未加防护的种子中有四个提升了总体准确率，但全部五个都在测试集上丢失了种子提示原本通过的 59 个受保护案例中的 3 至 17 个（5%–29%）；防护机制在 41%–47% 的提案上推翻了 GEPA 自身的接受判定（每个种子 46–104 次）。其中一个受防护的种子在全部四项报告指标上均优于其未加防护的对应版本，测试集上没有急诊案例损失，仅有两次编码类损失，而其余四个受防护种子则原样返回了种子提示。作者认为，gepa-guard 将静默的安全退化转化为部署前带有具名原因和可审计记录的被拦截提案，并随论文提供了演示视频和运行记录。

---

## 159. Leveraging Collective Communication to Relieve Straggler Situation in Hybrid Parallel LLM Training

**arXiv ID:** 2612.27662 | [PDF](https://arxiv.org/pdf/2612.27662v1)

**作者:** Khoa Ho `[一作]` (University of North Texas), Hui Zhao `[通讯]` (University of North Texas)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文研究了张量并行与序列并行相结合的混合并行大语言模型训练中由掉队者（straggler）导致的低效问题，其中 AllReduce、ReduceScatter 和 AllGather 等集合通信操作采用带宽最优的环形算法执行，而该类算法通常假设各秩（rank）上的执行是对称且同步的。当存在掉队者时，这种对称同步的方式会导致其余所有秩处于忙等待状态，浪费 GPU 资源和执行时间，而某些通信优化技术甚至可能适得其反，加剧该瓶颈。作者提出改用非对称、半异步的通信方式，以缓解掉队者带来的影响并提升整体训练性能。

---

## 160. Online Subspace Tracking for Kronecker Preconditioners: Partial-Refresh SOAP and Low-Rank Coupled KL-Shampoo

**arXiv ID:** 2612.27616 | [PDF](https://arxiv.org/pdf/2612.27616v1)

**作者:** Ethan Smith `[一作]` `[通讯]`, Ethan Smith

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

本文研究了在 Kronecker 分解型优化器（如 SOAP 和 KL-Shampoo）中，复用先前特征基的可行范围有多广，考察了从完整基到其主导特征子空间、再到低秩草图（low-rank sketch）的逐步简化过程，其动机在于观察到 Kronecker 因子是梯度统计量的滑动平均，漂移缓慢，因而允许在不同刷新周期之间复用基。作者区分了两种机制：SOAP 将 Adam 的动量保存在旋转后的基中，因此每次基变换都需要搬运这些动量；而耦合式（coupled）KL-Shampoo 将动量保留在参数坐标中，仅用基来构造白化器。在 FineWeb-Edu 上 1.24 亿和 4.17 亿参数的预训练实验中，单侧 SOAP 在 4.17 亿参数规模下与经过调优的双侧 SOAP 相差在 0.003 nats 以内，同时优化器状态字节数减少 68%，优化器耗时降低 6.5 倍。ProcrustesSOAP 仅刷新基的一个主导面板，能在整个训练过程中保持质量，但其速度优势仅在宽度达到 4096 及以上时才显现，相关证据尚属初步。在两个轴上都采用低秩跟踪会在 SOAP 内部导致性能退化，但在耦合式 KL-Shampoo 中却可行，因为其中恒等加低秩的白化器作用于所有方向，且无需搬运动量；耦合式 KL-Shampoo 在两种规模下都取得了最低的留出集损失，比 AdamW 低 0.056–0.057 nats，其单侧变体在两种规模下与稠密方法的差距均在 0.005 nats 以内，状态字节数减少 2.5 倍。低秩变体 SpikeFlat-KL 不存储 d² 的缓冲区：在 4.17 亿参数规模下，秩 256 的最终损失比 AdamW 低 0.039 nats（捕获了稠密方法 69% 的收益），其优化器状态不足 FP32 AdamW 的一半，且字节数少于 BF16 AdamW；秩 384 的最终损失与调优后的双侧 SOAP 相差在 0.002 nats 以内，状态字节数减少 6.5 倍；精确的状态核算表明，在 700 亿参数的宽度下，秩 512 的状态比 BF16 AdamW 低 35%。

---

## 161. Reducing Communication and Comparisons in Block Nested-Loop Join

**arXiv ID:** 2612.27673 | [PDF](https://arxiv.org/pdf/2612.27673v1)

**作者:** Arian Dehnavizadeh Zardoshti `[一作]` (University of California, Los Angeles), Shiva Jahangiri `[通讯]` (Santa Clara University)

**关键词:** `Databases` `Optimization` `Computational Efficiency` `Tabular`

块嵌套循环连接（BNLJ）是数据库管理系统中当不存在专用连接算法或适用于任意谓词的合适索引时所采用的一种通用回退连接算法。BNLJ 通常以其 I/O 开销建模，但其运行时间往往由输入基数之积主导。本文提出两种互补的优化：在集群层面，一种矩阵分布策略，对两个输入进行部分复制，并与广播外部关系的方案进行对比；在工作节点层面，一种排序 BNLJ 方法，对每个驻留的外层块进行排序，并在首次扫描时对每个内层帧独立排序，从而对于定义单调键区间的谓词能够以有序搜索方式在外层块中定位候选区间，避免穷尽式的笛卡尔扫描。帧内排序无需外部合并过程，且传统扫描方式仍可作为不支持谓词的回退方案。实验结果表明，在基准输入比例下，最优矩阵分布相比广播方式在 16 个工作节点上使逻辑输入传输量减少 24%，在 64 个工作节点上减少 56%。在 16 个工作节点上的合成等值负载中，传统 BNLJ 所执行的面向比较的操作次数是排序 BNLJ 估计值的 670 至 911 倍，而实际计数结果比该估计值低 9% 至 12%。相关模型已通过计数仿真及独立的参考实现加以验证。

---

## 162. NuXS: Efficient Execution of Adaptive-Compute MoEs

**arXiv ID:** 2612.27681 | [PDF](https://arxiv.org/pdf/2612.27681v1)

**作者:** Philipp Guevorguian `[一作]`, Akshat Shrivastava `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Mixture of Experts` `Large Language Model` `Text`

本文针对混合专家（MoE）Transformer 在采用自适应路由（token 可选择输出为零的空专家）时，FLOP 削减与实际墙钟时间节省之间存在差距这一问题展开研究。标准 MoE 系统会为每个路由槽位调度计算，而不论 token 是否选择了空专家，从而削弱了自适应路由所承诺的效率收益。作者提出三项技术：空专家循环（null-cycling），即为每层仅初始化一个额外的路由器行，将预训练 MoE 转化为自适应计算；空专家感知的训练与推理内核，仅处理真实路由，同时保持静态形状以支持 CUDA Graph 重放；以及空专家感知的专家并行，在设备间均衡真实路由并将空分配排除在通信之外。与全真实 top-K 路由相比，在 50% 空分配下，MoE 层在 32K token 训练时的延迟降低 35.2%，在服务 16 个或更多 token 时，FP8 下降低 34.1%–39.6%，BF16 下降低 39.3%–43.6%，而 FLOP 理想值为 43.6%。在序列长度达到 4K token 及以上时，服务层在来自 10 个公开模型的 71 种 FP8 层形状上实现了 FLOP 理想空专家节省的中位数 87%–90%，在来自 12 个公开模型的 73 种 BF16 层形状上实现了 91%–95%。在一个 35B 参数的 MoE 模型上以 75% 空专家目标进行测试时，经过校准的空专家循环在 1,000 步继续训练后达到 0.49 的下一词预测损失，而零初始化的空专家行为 0.90；在 50% 目标下，空路由以约一半的真实路由取得了与继续 top-8 训练相当的 0.46 损失，表明这些方法通过将新增稀疏性转化为训练与服务中的墙钟时间节省，使预训练 MoE 的自适应计算切实可行。

---

## 163. Ask Again: How Often Do Large Language Models Give a Different Creative Idea?

**arXiv ID:** 2612.27661 | [PDF](https://arxiv.org/pdf/2612.27661v1)

**作者:** Richy I-chih Li `[一作]` `[通讯]` (National Chengchi University), Richy I-chih Li (National Chengchi University)

**关键词:** `Computers and Society` `Generation` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本研究考察了向大语言模型提出第二次请求时，能在多大程度上真正产生不同的创意构想，为此在全新会话中向三个大语言模型系统（通过 Claude Code 命令行界面的 Claude、Gemini 4 Hydrogen，以及通过 Codex 命令行界面的 GPT）提出了 PISA 2022 创造性思维测评中的五个题目（300 份回答）以及 12 项日常设计与改进任务（中英文），并设置了三种提示条件（共 2,160 个构想）。主要测量指标是同一系统在同一任务和同一提示下给出的两个回答落入同一构想类别的概率，由两位大语言模型编码员取平均值。在 PISA 的问题解决类题目上，这一重复概率为 .63，而在表达类题目（一个故事构想和一段漫画对话）上仅为 .10；在没有特殊指令的日常任务上，该概率介于 .60 至 .75 之间，并随语言和分类方案而变化。明确要求给出创造性构想可将重复率降至 .49–.56，但额外要求模型使用并说明某种创造性方法并未带来统计学上可检测的进一步下降，而当被要求选择一种方法时，模型在约 90% 的回答中压倒性地选择了两种选项之一（反转法或 SCAMPER）。两位编码员均将 84% 的创造性构想类题目回答判定为超出 OECD 为 15 岁人群列出的常规主题范围；在日常任务的所有分析中，Gemini 的重复率最低。作者认为，单个看似原创的回答可能掩盖同一系统反复回到同一构想类别的事实，并且在问题解决类任务上，追求多样性的用户不应仅依赖再次提问。

---

## 164. Digital Twins for Chemical Engineering Research, Education, and Outreach

**arXiv ID:** 2612.27644 | [PDF](https://arxiv.org/pdf/2612.27644v1)

**作者:** Victor M. Zavala `[一作]` (University of Wisconsin - Madison), Joseph C. Flory `[通讯]` (University of Wisconsin - Madison)

**关键词:** `Computers and Society` `Generation` `Transformer` `Large Language Model` `Text` `Review/Survey Paper` `Physics Related`

这篇观点性论文探讨了数字孪生的概念——即物理系统的虚拟副本，能够提供关于系统行为的沉浸式、交互式体验，类似于飞机的飞行模拟器——并讨论了其在化学工程研究、教学与科普推广中的潜在应用。作者提出了数字孪生的五个相互关联的要素：数据、物理、决策、可视化与推断，并认为可视化处于核心地位，因为它能够在物理模型和数据的驱动下实现逼真的交互式三维渲染，而推断则将可视化延伸至不可观测的变量，如系统内部状态。由于数字孪生将这些要素整合为一个单一对象，可在从分子尺度到设备尺度再到过程尺度的多个层级上加以考察，作者认为它有助于培养系统思维与多尺度思维。作者强调，大语言模型极大地促进了数字孪生的构建，因为它使生成、编排和验证数字孪生所需的可视化渲染、物理模型、算法与界面变得更加容易；但他们同时强调，仍需通过工程判断与数据进行验证，以确保真实性与一致性。论文还突出了数字孪生与电子游戏作为教学与科普工具之间的协同效应，并介绍了作者用于设计一系列数字孪生的概念、理念与工作流——这些数字孪生借助前沿语言模型构建，将不同的化学工程概念相互连接，并面向不同的用途与受众。

---

## 165. Predictable Output Harmonics When Key Quantization Breaks RoPE Shift Invariance

**arXiv ID:** 2612.27635 | [PDF](https://arxiv.org/pdf/2612.27635v1)

**作者:** Zhenyu Feng `[一作]` `[通讯]` (Saarland University), Zhenyu Feng (Saarland University)

**关键词:** `Computation and Language` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

旋转位置编码（RoPE）在精确算术下赋予注意力机制对全局位置平移的不变性，但本工作表明，关键量化会以数学上可预测的方式破坏这种不变性，并在语言模型的logits中产生结构化的谐波。作者推导出由量化器对称性（而非位宽）支配的频谱选择规则，据此可以预测谐波迁移、相位演化以及选择性抵消。在涵盖四个模型家族（0.6B至7B参数）和四种输入领域的八个语言模型上开展的实验表明，在六个模型的探索性实验中，前两阶谐波在全部48种实验条件下均遵循所预测的迁移方向，前六阶谐波的一致率达97.9%（282/288）；受控干预实验进一步证明了谐波的可控性以及由基频扰动非线性地生成高阶谐波的现象。作者还证明，改变量化坐标系可在缓存存储开销不变的情况下，于精确算术中恢复位置平移不变性，同时区分了位置稳定性与预测保真度。这些发现在量化器几何与模型输出频谱之间建立了数学联系，为预测、控制和诊断量化诱导的位置误差提供了一个框架。

---

## 166. Challenges and Solutions: Scaling LLM-Native Generative Retrieval to Large-scale In-Feed Recommendations

**arXiv ID:** 2612.27628 | [PDF](https://arxiv.org/pdf/2612.27628v1)

**作者:** Wenhan Gao `[一作]` (Meta), Hong Li `[通讯]` (Meta)

**关键词:** `Machine Learning` `Retrieval` `Recommendation System` `Computational Efficiency` `Representation Learning` `Generation` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Sequential`

本文探讨了将大语言模型原生的生成式检索扩展到大规模信息流推荐（IFR）所面临的挑战：在该范式下，大语言模型将物品和用户分词为语义ID（SID），将其锚定于语言空间，并直接学习推荐系统本身，同时还具备在推荐SID之前生成推荐理由的能力。作者识别并解决了三个关键难题。第一，推理阶段的理由生成会限制探索，因为单一理由会条件化整个束搜索过程，导致检索多样性坍缩，这在用户兴趣高度分散的信息流推荐场景中代价尤为高昂；他们表明，推理数据在训练阶段作为推荐基础使用时仍能保持其语义价值，而不应在推理阶段生成。第二，由于模型在历史日志序列上训练，线上服务会复现训练数据的时间分布，从而对历史较长的回访用户产生偏向旧物品的偏差；该问题通过以时间新近性token作为SID生成的条件来引导模型关注当前物品得以解决。第三，SID语料库并非固定不变，新物品持续涌入，导致训练后的模型偏向训练阶段见过的SID而对新物品表现薄弱；该问题通过滚动窗口掩码序列更新进行增量训练加以应对。

---

## 167. A safe-outputs gateway for fast, online analysis of sensitive data

**arXiv ID:** 2612.27625 | [PDF](https://arxiv.org/pdf/2612.27625v1)

**作者:** Alex R Wade `[一作]` `[通讯]` (University of York), Alex R Wade (University of York)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Tabular` `Electronic Health Records`

本文关注在可信研究环境（TRE）中如何及时分析敏感数据、同时保护数据贡献者个体的难题，指出诸如 SafePods 等现有安全设置访问不便，而对离开 TRE 的结果进行统计披露控制的过程可能进一步造成延迟。作者介绍了 safeTE——一个通过自动化披露检查来实现的网关：它提供一种受限的查询语言，研究者可用其提出统计问题、实时获得经检查的答案并据此进行后续追问；该网关在 TRE 内部运行经批准的分析，将每个拟输出的答案与同一研究者先前的答案进行交叉核对，并在答案组合可能定位到某个个体或小群体时拒绝输出结果。为验证保护规则，作者使用证明助手 Lean 对限制研究者可提问内容、保护小群体的规则进行了形式化验证，并使用 Alloy（一种在小模型中搜索反例的工具）检验答案组合是否可能锁定单个个体。在合成记录上的测试中，独立检查器在模拟攻击下未检测到任何披露，网关也拒绝了那些单独看似安全、但与先前答案组合后可能定位到个体的请求。在分析效用方面，一项针对 20,000 人的研究中，网关放行了全部 11 项预定分析的结果；而在一项仅含 806 人的较小亚组研究中，在所测试的每种随机顺序下，它都回答了三分之二以上的请求（计入部分答案）。作者提出将 safeTE 作为 TRE 内分析的辅助工具，并通过一个 Web 应用演示了它如何在个体记录始终保留于 TRE 内部的前提下，支持安全、远程且自动化的分析。

---

## 168. TC-Next: Implement Profiles for a Plug-and-Play ISO 11783 Task Controller

**arXiv ID:** 2612.27617 | [PDF](https://arxiv.org/pdf/2612.27617v1)

**作者:** Timo Oksanen `[一作]` (Technical University of Munich), Hermann Auernhammer `[通讯]` (Technical University of Munich)

**关键词:** `Networking and Internet Architecture` `Safty and Privacy` `Robotic Intelligence` `Agriculture Related`

本文聚焦于农业机械中实现 ISO 11783 标准的任务控制器（TC）之间长期存在的互操作性问题：来自不同制造商的设备至今仍须依靠互操作测试会（plugfest）、双边测试以及照搬设备描述文件才能协同工作。作者将根源归结为架构层面的缺陷——设备描述符对象池（DDOP）在结构与内容上始终处于"放任自由"的状态，这源于该标准的演进路径：1993 年出于可维护性考虑选用了开放式字典，约 2003 年取消了类型约束，2015 年又转向"以示例作规范"，其结果是符合性测试既无法校验结构也无法校验内容，细节修订始终无法收敛。作者指出，随着自主作业机器取代当前正在弥补这些不兼容性的人工操作者，该问题将升级为安全与责任风险。为此，本文提出 TC-Next——一种带类型的设备描述系统，围绕一个基础（Base）配置文件、扁平化的执行器（Implement）配置文件以及可复用的构建模块展开，其中字段的存在性被确定性地规定为必选、条件性、全有或全无或禁止，仅允许列出中的数据项，且每个必需值都必须显式发送。作为演示，作者将双率圆盘式施肥撒播器完整描述为一个机器可读的 Implement 配置文件，表明旧有规则对同一设备可接受多种结构，而该配置文件只允许唯一一种，并且 DDOP 的校验规则可由同一文件生成。所提出的变更包括带向后兼容分支的版本握手、以新的规范性附录取代基于示例的附录 F、设立维护机构，以及基于配置文件的符合性测试。作者认为，这项工作本应在标准奠基之时完成，但鉴于市场上仍在运行第 3 版，现在尚不算晚；不过要打破当前的僵局，既需要这一技术举措，也需要承担标准化委托工作的组织发挥领导力。

---

## 169. From Coarse Grids to Sparse Chambers: Simulation-Observation Integrated Learning for Global Methane Uptake Prediction

**arXiv ID:** 2612.27610 | [PDF](https://arxiv.org/pdf/2612.27610v1)

**作者:** Rongchao Dong `[一作]` (Rutgers University), Xiaowei Jia `[通讯]` (Rutgers University)

**关键词:** `Machine Learning` `Representation Learning` `Domain Adaptation` `Transformer` `Ordinary Differential Equation` `Time Series` `Tabular`

甲烷吸收是自然甲烷循环的重要组成部分，但由于生物地球化学控制机制复杂、数据来源异质性强，其定量仍存在高度不确定性。基于过程的模型可提供空间完整的模拟结果，但分辨率较粗，且易受简化假设的偏差影响；而平方米尺度的箱式观测虽能提供直接测量，却在全球范围内分布稀疏且不均匀。现有的机器学习方法通常在模拟数据上预训练、再在观测数据上微调，但受限于模拟偏差以及空间分辨率、吸收通量量级和时间模式之间的不匹配。为应对上述挑战，作者提出了BRIDGE-CH4——一个用于模拟与观测联合训练的神经过程框架，该框架将网格化模拟视为全局上下文，将箱式观测视为稀疏的非网格证据，并通过共享的隐层网格实现二者的衔接：该隐层网格由模拟结果初始化，经由与箱式观测的交叉注意力进行更新，再由神经常微分方程（neural ODE）细化时间状态，并通过可扩展的自注意力进行传播，最后在解码预测时引入温度约束的隐嵌入一致性。在时间外推和空间外推任务上的实验表明，BRIDGE-CH4优于当前最先进的基线方法，时间维度的均方根误差降低了10.5%，决定系数R²从0.38提升至0.51。

---

## 170. Joint Path Planning of Truck and Drone Delivery System Under Wind Disturbances

**arXiv ID:** 2612.27608 | [PDF](https://arxiv.org/pdf/2612.27608v1)

**作者:** Sai Siddhartha Vivek Dhir Rangoju `[一作]` (Northeastern University), Krish Santoki `[通讯]` (Northeastern University)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence`

本工作研究了卡车—无人机协同配送问题，即通过卡车与无人机之间的协调配合将单个包裹送达目标位置。与现有方法将路径规划与控制视为两个独立问题不同，作者对起飞时机、考虑风况的路径规划以及轨迹跟踪进行了联合优化，并显式地考虑了风对无人机飞行的影响，而风对配送时间和能耗具有显著影响。为此，他们提出了一种风偏置RRT（快速扩展随机树）规划器，通过沿风向对采样点施加偏移来寻找更高效的航线，并配合基于二次规划（QP）的线性模型预测控制（MPC）控制器以应对飞行过程中的实时风扰动。该方法的性能与标准RRT和A*算法在五种地图配置下进行了对比，评估指标包括飞行时间、能量消耗和规划时间。

---

## 171. Surfacing Latent Reasoning Gaps: Contextualized Nudges from Think-Aloud in AI-Assisted Writing

**arXiv ID:** 2612.27601 | [PDF](https://arxiv.org/pdf/2612.27601v1)

**作者:** Zeinabsadat Saghi `[一作]` (University of Southern California), Souti Chattopadhyay `[通讯]` (University of Southern California)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Text` `Graph`

本文针对现有AI写作助手仅能对草稿和提示作出回应、却难以察觉写作者决策背后不断演化的目标、关切与备选方案这一局限展开研究。作者提出了ATHENA——一个能够同步采集有声思维记录并追踪草稿修改与AI交互的写作环境，通过比较这两类数据来识别潜在的"推理缺口"，即写作者在思维中表达的内容与其随后在写作行为中所做之事之间尚未弥合的分歧。ATHENA将这些分歧表示为思维图与行动图，并以情境化提示的形式呈现六种缺口类型，刻意留出时间让写作者自行解决后再进行干预。在一项探索性研究中，14名参与者在撰写研究计划书的过程中使用了该系统；他们阅读了系统呈现的265条提示中的72%，并对所读提示中的73%采取了行动，其中140条被采纳的提示里有92条伴随着可观察到的推理层面修改。响应情况因缺口类型和写作阶段而异，且部分由提示引发的再思考并未导致草稿发生变化。研究结果表明，将写作者表达的思维与其实际行为进行比较，能够揭示出仅依靠基于草稿的反馈所可能遗漏的反思机会。

---

## 172. The K2 Mystery on KRYPTOS

**arXiv ID:** 2612.27691 | [PDF](https://arxiv.org/pdf/2612.27691v1)

**作者:** Sam Blake `[一作]` `[通讯]`, Sam Blake

**关键词:** `Cryptography and Security` `Text`

本文考察了吉姆·桑伯恩（Jim Sanborn）的《密码雕塑》（Kryptos）中"K2之谜"的真实性问题，具体而言，即2006年桑伯恩承认遗漏一个字母后所揭示的K2修正读法（"...WEST X LAYER TWO"）究竟是刻意设计的结果，还是如桑伯恩本人所声称的那样出于偶然。作者使用以原始读法（"IDBYROWS"）校准的、经预先注册的英语判据，发现在词法层面上偶然读出如此良好结果的概率为1.2 × 10⁻⁴，若进一步要求符合语法则为8.2 × 10⁻⁶；对《韦氏英语第二版》（Webster's Second International）的检索表明，ABSCISSA是首个也是唯一一个能产生合乎语法之第二读法的密钥。然而，作者指出这一优先性几乎不具有证据分量，且在计入ABSCISSA在主题上的贴切性之后，仅凭K2本身支持"设计说"的似然比仅为10²–10³。分析随后转向1988年的"Pre-K"模型——桑伯恩除K1之外唯一已破解的多表替换密码，该模型同样在末尾附近缺失一个字母，其有缺陷的尾部读作"TWENTY SECONDS WE"，与K2形成呼应，而其密钥由该密钥自身字母R与G的连续片段构成；这一读法的校准偶然概率约为2.0 × 10⁻⁴，且在K1或K2中均未发现可比拟的结果。综合来看，这两则密码给出的合并似然比约为6 × 10⁴，在10⁻³的怀疑性先验下，"设计说"的后验概率为0.983；不过作者明确指出，这一结论依赖于将Pre-K模型的密钥限定为其自身字母，若允许使用任意字母，则该问题仍无定论。

---

## 173. AutoDP: Automating Model Deployment on Heterogeneous Embedded Devices

**arXiv ID:** 2612.27689 | [PDF](https://arxiv.org/pdf/2612.27689v1)

**作者:** Leming Shen `[一作]` (The Hong Kong Polytechnic University), Chris Xiaoxuan Lu `[通讯]` (University College London)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Agentic AI`

本文研究了在异构嵌入式设备上部署开源AI模型所面临的难题：并非所有模型算子都能被现有推理引擎完整支持，这要么导致回退到低效的CPU运行时而产生严重的性能损失，要么需要依靠耗时费力且易出错的手工修补来注册不受支持的算子。作者提出了AutoDP系统，该系统通过将AI模型划分为算子分段并联合利用多个推理引擎对这些分段进行协同优化与执行，实现了嵌入式模型部署全流程的自动化；它借助AI智能体分析算子与引擎之间的兼容性，并采用一种新颖的贪心式跨引擎推理算法以实现高效的端侧执行。实验表明，与人工部署相比，AutoDP可将整体模型部署时间最多缩短79.3%，同时平均实现26.6%以上的推理延迟降低；全面的用户研究进一步证明了该系统在异构嵌入式设备上针对各类用户指定AI模型具有稳健的通用性。

---

## 174. TurboReflect: Infrastructure Optimization for Efficient Agentic Reflection

**arXiv ID:** 2612.27680 | [PDF](https://arxiv.org/pdf/2612.27680v1)

**作者:** Ruixuan An `[一作]` (UNSW Sydney), Dong Gong `[通讯]` (UNSW Sydney)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

智能体式反思（agentic reflection）通过在共享上下文上串联生成、反馈与精炼等阶段来提升大语言模型的可靠性，但这种串联会使推理成本成倍增加。由此产生两个相互耦合的挑战：推理引擎将每个阶段视为独立请求，导致共享上下文的重复预填充；而在KV缓存量化条件下加速冗余解码会引入依赖部署环境的验证时间，可能抵消收益。为解决这些问题，作者提出了TurboReflect——一个无需训练、与模型无关的系统，将整个反思程序视为一个整体单元。针对上下文冗余，它让后续各阶段直接从前一阶段的KV缓存原地恢复，应用KV缓存量化以容纳更多常驻上下文，并采用 locality 感知的预填充-解码分离策略，在给定相对解码延迟预算δ内优先选择持有各阶段上下文的实例。针对解码冗余，它根据在实际部署环境中测得的验证时间自适应地设定草稿长度。在一个内部智能体基准（LongBench-Internal）的离线批处理评测中，覆盖四种涵盖潜在注意力、分组查询注意力和混合注意力的模型，TurboReflect相较vLLM最多可将成本降低3.1倍、解码延迟降低5.2倍；即使vLLM启用其原生的投机解码、KV缓存量化和P/D分离，TurboReflect仍最多可将成本降低2.7倍，同时保持整体任务性能不变。

---

## 175. A Modular Multi agent AI Explanation Framework and Causal Association Study for Risk Analysis of Alzheimer's Disease

**arXiv ID:** 2612.27684 | [PDF](https://arxiv.org/pdf/2612.27684v1)

**作者:** Siyuan Chen `[一作]` (University of Melbourne), Fahad Mostafa `[通讯]` (Arizona State University)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Agentic AI` `Tabular` `Biomedical Data` `Alzheimer's Disease`

阿尔茨海默病（AD）是全球痴呆症的首要病因，构成重大公共卫生挑战；机器学习模型在此类问题上虽能取得较强的预测性能，但单纯的预测本身无法区分临床预测因子与潜在的可干预因素。为解决这一问题，作者构建了用于AD分类的机器学习模型，利用可解释人工智能（XAI）识别全局及患者个体化的决定因素，采用双重机器学习（DML）评估生活方式相关性，并将上述组成部分整合于一个模块化的多智能体框架之中。该横断面研究分析了一个包含2149名60至90岁人群的公开数据集，以二元AD诊断为主要结局指标，通过AUROC、AUPRC、敏感性、特异性、精确率、F1分数和准确率评估模型性能；危险因素分析采用了LASSO、弹性网络、随机森林、梯度提升和SHAP方法，并以交叉拟合的DML评估协变量校正后的生活方式相关性。结果显示，梯度提升取得了最高的AUROC 0.946和AUPRC 0.938，随机森林取得AUROC 0.943及最高的特异性0.971；功能评估、日常生活活动能力、简易精神状态检查（MMSE）、主诉记忆障碍和行为问题成为主导预测因子，而SHAP分析表明，尽管全局排序稳定，患者层面仍存在显著的异质性。值得注意的是，经多重比较校正后，DML未发现生活方式与AD相关结局之间存在关联，这构成了关于可干预因素的一项阴性结果。该框架整合了人群层面预测、个体化解释和生活方式关联分析，并区分了预测重要性与潜在可改变性，从而支持可重复且具临床可解释性的AD风险分层。

---

## 176. ECHO: Preserving, Unifying, and Exploring Humanity's Online History

**arXiv ID:** 2612.27607 | [PDF](https://arxiv.org/pdf/2612.27607v1)

**作者:** Braden Switzer `[一作]` (Stony Brook University), Reza Zafarani `[通讯]` (Syracuse University)

**关键词:** `Social and Information Networks` `Data-Centric Learning` `Image` `Video` `Text` `Multimodality` `Graph` `Benchmark`

由于API收费墙、法律限制以及平台架构拆分，社交媒体数据的可获取性日益降低，这给社交媒体研究的可复现性造成了严重缺口。为解决这一问题，作者提出了ECHO（在线人类探索性汇编），这是一个免费开放的多模态数据集仓库，涵盖110个平台、53种语言，包含1200多个数据集，涉及图、文本、图像和视频等模态。与仅限于单一模态或需要机构认证的现有数据集仓库不同，ECHO以统一格式直接托管其编目数据集中的绝大多数，并提供预先计算的逐数据集分析结果，包括交互式图可视化、主题聚类、词云、可读性评分和语义相似度排序，所有结果均可即时查看而无需下载。每个托管数据集均以带版本号、附校验和的ECHO数据包（EDP）形式发布，可通过DuckDB或R进行查询，每条记录均可通过静态Web API获取；该平台还提供全文检索、平台与主题标签筛选以及相关文献面板，以支持数据集的发现与复用。

---

## 177. Zero-Shot Document Image Quality Assessment from a Vision-Language Model's Internal States

**arXiv ID:** 2612.27669 | [PDF](https://arxiv.org/pdf/2612.27669v1)

**作者:** Gwang Gook Lee `[一作]` (Amazon), Dimitrios Dimitriadis `[通讯]` (Amazon)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Text` `Multimodality` `Benchmark`

本文研究文档图像质量评估（DIQA）任务，即估计所拍摄文档页面的可读性程度，并提出了一种零样本方法，区别于现有通过手工像素特征、在标注数据上训练的质量回归器，或通过提示视觉语言模型（VLM）对图像评分的方式。作者假设，仅要求VLM转录一页文档这一行为本身就已编码了该页面的可读性信息，于是他们在一次正常的转录过程中，从模型内部状态提取逐词元输出置信度、图像注意力以及分层信号，并将每类信号归约为每张图像的一个分数，整个过程无需训练任何质量预测头、无需推理时标注、也无需提示模型评分。在SmartDocQA基准上（其可读性标签由三个当前开源权重阅读器构建，配置在小规模标注开发集上选取），模型在前128个生成词元上的输出置信度取得0.77的斯皮尔曼相关系数，优于同一模型被提示进行质量评分的结果（0.45），并接近前沿模型的评分（0.73），而四种内部信号的等权平均可达0.86。在六个开源模型上，输出置信度被确认为最稳定的信号，取值范围为0.65至0.81。作者还发现该基准自带的OCR准确率标签存在严重问题，它是由2015年的OCR引擎生成的；所有零样本方法（包括提示评分）针对该标签的表现都很差（SRCC为0.23至0.46），而在该标签判为零分的页面上，当前的阅读器能恢复出超过一半的文本，这促使作者将标签重新建立在当前阅读器之上。

---

## 178. HD-ViT with ChainCIM: Co-Designing Neuro-Symbolic Vision Models and RRAM-eDRAM Compute-in-Memory

**arXiv ID:** 2612.27603 | [PDF](https://arxiv.org/pdf/2612.27603v1)

**作者:** Mufeng Chen `[一作]` (Purdue University), Haitong Li `[通讯]` (Purdue University)

**关键词:** `Hardware Architecture` `Classification` `Recognition` `Computational Efficiency` `Meta Learning` `Representation Learning` `Transformer` `Image`

本工作提出了HD-ViT——一种神经-符号视觉模型，以及ChainCIM——一种融合RRAM与eDRAM的存内计算架构，二者面向小样本边缘端学习与推理进行协同设计。在算法层面，HD-ViT将预训练的视觉Transformer与一个分层全息简化表示（HRR）侧路记忆相耦合，该侧路记忆绑定来自多个骨干网络深度的特征，并将所得的支持表示聚合为每个类别的单一原型；在CIFAR-100、CUB-200和Omniglot上的受控对比实验中，其在全部15种骨干网络-数据集配置下，会话平均精度均优于末层线性头与HRR头。更紧密的神经-符号耦合，以及通过DFT/iDFT绑定、Kronecker分解权重和向量量化（VQ）注意力实现的压缩，暴露出具有可复用中间结果的短矩阵链结构。在硬件层面，ChainCIM通过电荷共享在一个融合RRAM-eDRAM宏单元内执行这些矩阵链，将中间结果原位保留，从而消除级间数据搬移和重复量化。基于40纳米工艺的仿真表明，该协同设计使经适配的Transformer模块与HRR侧路记忆的能耗相对于eDRAM-CIM上的未压缩模型降低16.4倍；该方法还可推广至循环矩阵网络、VQ注意力网络和Kronecker分解网络，实现7.1倍至25.5倍的能耗降低，其中仅融合执行一项即贡献高达2.09倍的收益。

---

## 179. What Adapter Reuse Buys: Early Gains and the Cost of Source Selection

**arXiv ID:** 2612.27687 | [PDF](https://arxiv.org/pdf/2612.27687v1)

**作者:** Mohaddeseh Tabrizian `[一作]` (German Research Center for Artificial Intelligence), Sebastian Josef Vollmer `[通讯]` (German Research Center for Artificial Intelligence)

**关键词:** `Machine Learning` `Classification` `Generation` `Computational Efficiency` `Optimization` `Domain Adaptation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本文研究了持续任务获取中的一项关键决策：新适配器应从恒等初始化开始训练，还是从先前已训练的适配器进行初始化。研究以正交微调（OFT）为对象，在冻结骨干网络的设定下，跨 23 个源适配器和 12 个 Super-Natural Instructions 任务展开考察，这些任务涵盖问答、分类、生成与编辑，均被统一建模为文本到文本预测，并以下划小写后的空白分词 F1 值进行评分。作者将恒等初始化（冷启动训练）与六种复用策略在三个配对随机种子和八个验证检查点上进行比较，发现每种复用策略都能使验证曲线的平均 token F1 提升 3.97 至 5.96 个点，且自助法（bootstrap）区间的下界均高于零。然而，这一收益虽显著却转瞬即逝：58%–88% 的累计增益在训练至第 25 步时便已出现，且没有任何复用策略能提升最终测试集的平均质量。此外，随机复用即可获取最优策略平均曲线增益的 68%，而一个基于五个特征的学习型选择器相较更简单的规则并未表现出可分辨的优势，且完整计费的性能剖析也未能提供共同的运行时间覆盖。作者据此得出结论：在该任务获取设定下，OFT 复用虽能带来早期的优化先发优势，但为选择特定源适配器而付出代价的价值仍未得到确立。

---

## 180. PRISM-DS: Closing the Task-Profile-to-Skill Loop for Data-Science Agents

**arXiv ID:** 2612.27692 | [PDF](https://arxiv.org/pdf/2612.27692v1)

**作者:** Fan Shu `[一作]` (University of Houston), Feng Yan `[通讯]` (University of Houston)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Data-Centric Learning` `Hyperparameter Search` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Tabular` `Text` `Benchmark`

大语言模型已使端到端数据科学流程的自动化成为可能，但要获得稳健的解决方案，仍需使建模选择与数据、评估指标及任务特定挑战相对齐，而现有智能体往往缺乏显式的诊断机制，转而依赖参数化记忆或与问题关联较弱的外部资源，从而导致设计泛化或错位。为解决这一问题，本文提出了PRISM-DS框架，用以闭合任务画像与技能检索之间的回路：由画像器提取结构化的任务特征，作为大模型检索智能体的查询，该智能体在一个与分类体系对齐的知识库中检索，该知识库包含从1,504份获奖竞赛笔记本中提炼出的4,421项精选技能，并可选用网络工具。检索到的技能用于指导初始方案生成；在代码块细化阶段，系统会再次执行检索，将任务特征与阶段特定的流程相结合，以获取面向该阶段的针对性技能；同时集成了固定划分验证与提交校验器，以实现可靠的候选方案筛选。在使用GPT-5的DSBench上，仅核心回路即可达到62.48%的RPG，完整系统达到64.01%，而在相同仅使用CPU的方案预算下，最强基线为54.99%。完整系统在DareBench建模任务上达到48.38，并在MLE-Bench-Lite的52.94%的任务上获得奖牌，而在同等预算对比下最强基线为35.29%。

---

## 181. Did My Agent Email the Right Person? Auditing Recipients in Redacted Agent Logs

**arXiv ID:** 2612.27678 | [PDF](https://arxiv.org/pdf/2612.27678v1)

**作者:** Jeffrey Zhou `[一作]` (California Institute of Technology), K. Mani Chandy `[通讯]` (California Institute of Technology)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Explainability and Interpretability` `Anomaly Detection` `Agentic AI` `Text` `Benchmark`

本文研究经过隐私过滤的智能体日志是否保留了足够的证据，以审计某AI助手实际联系过哪些收件人。研究动机源于这样一个场景：某智能体将一封邮件转发给同事时使用了错误的姓氏，而在地址被替换为编号化别名之后，所产生的日志与正确发送的日志无法区分。作者重放了WorkBench环境中1,409条已归档的发送与转发记录，发现在所有允许的脱敏处理之后，163次错误发送中有94次产生的日志与正确发送完全相同。基于查找记录的核查器在错误实际发生的历史记录中仅能标记出2.5%的匹配错误；但若将这些相同的错误地址插入到同一请求的成功历史记录中，检测率则升至99.3%，这表明成功的智能体运行通常会执行查找操作，从而提供了错误智能体所遗漏的证据，且即使在不脱敏地址的情况下这一对比依然存在。目录成员关系检查能够捕获WorkBench中的所有错误；而在AppWorld环境中，对请求的关系进行核查可额外发现23次错误发送——这些错误发送指向已保存的联系人，是仅靠成员关系检查所遗漏的。作者还测试了一种回执机制，该机制利用别名将工具记录的目的地与从用户请求中独立解析出的收件人进行比对；本地邮件服务器测试则说明了为何此类记录必须区分请求的地址与实际接受的目的地，并在确认回执丢失后保留不确定性。

---

## 182. Governing an AI-Built Evaluation: A Controlled Study of the audit-xls Agent Skill

**arXiv ID:** 2612.27668 | [PDF](https://arxiv.org/pdf/2612.27668v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Anomaly Detection` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Tabular` `Text` `Benchmark` `Finance Related`

本研究探讨AI编码智能体如何将工程师的角色从编写代码转变为预先规定行为并证明其达成情况，并提出一种包含13个阶段、由协议驱动的方法论，该方法在持续的人类权威下，将系统工程、验证与确认（V&V）以及实验控制应用于AI构建的系统，要求在每一次重大转换节点均提供证据并获得书面的人类授权。该方法通过SKV-01得到验证：这是一项针对Anthropic已发布的财务电子表格审计技能（audit-xls）的受控评估，由一个AI实现智能体构建了评估系统，其中包括真值基准（ground-truth oracle）、经变异测试的确定性评分器以及预算受控的沙箱环境。实验共包含36次运行，使用Claude Sonnet 5.5，在六个合成工作簿上构成18组配对，两种配置下均采用相同的审计提示词。检测与定位性能在两种配置下均达到上限水平，但经验证的结构化诊断在使用该技能时表现较低（15/18对18/18），归因于三次分类失败，其中两次针对同一植入缺陷的失败满足了预先设定的可复现失败判定标准。使用技能后，单次运行的平均API成本高出25.2%，平均运行时长增加14.0%；在所测试的条件下，启用技能的配置在更高成本下未表现出任何可测量的收益，因此作者判断进一步对该技能进行优化缺乏正当性。作者指出，语料规模较小、天花板效应以及客户端交付方式的差异限制了更广泛结论的得出，且对未匹配发现的独立复现与盲评裁定仍有待完成。

---

## 183. An ANN-like Temporal Spiking Neural Network for Direct Learning With Sparse Firing and Reduced Operator Complexity

**arXiv ID:** 2612.27665 | [PDF](https://arxiv.org/pdf/2612.27665v1)

**作者:** Qixuan Li `[一作]` (University of Regina), Lei Zhang `[通讯]` (University of Regina)

**关键词:** `Neural and Evolutionary Computing` `Classification` `Computational Efficiency` `Spiking Neural Network` `Image`

为解决人工神经网络在资源受限平台上的效率瓶颈以及多层时序脉冲神经网络难以直接训练的问题，本文提出了一种类ANN的时序脉冲神经网络（AT-SNN），这是一种为采用首脉冲时间（time-to-first-spike）编码进行直接学习而设计的简化模型。该方法借鉴漏积分发放（leaky integrate-and-fire）机制构造膜电位响应，并采用衰减—越阈发放规则与固定阈值，在变换后的脉冲时间域中获得无需除法运算的局部响应，从而便于实现类ANN的加权时序传播与简单的局部导数计算。这种条件性发放机制将原始响应转换为有效脉冲或无发放状态，产生非线性的时序门控效应和依赖于输入的稀疏激活。实验方面，在相同时序输入设置下与具有相同架构的ANN基线相比，AT-SNN平均减少了105.66个活跃隐藏神经元，而测试准确率仅下降0.45个百分点。此外，在MNIST和Fashion-MNIST上与采用TTFS编码的代表性全连接时序脉冲神经网络相比，AT-SNN以紧凑的隐藏神经元规模取得了具有竞争力的性能；公式层面的算子分析表明，在受控的稠密层设置下，AT-SNN所需的局部算术运算更少。

---

## 184. Structure Before Scale? Exploratory Evidence on Formatting User Interaction Histories for LLM-based Generative Retrieval

**arXiv ID:** 2612.27648 | [PDF](https://arxiv.org/pdf/2612.27648v1)

**作者:** Shubhanshu Mishra `[一作]` (Meta), Hong Li `[通讯]` (Meta)

**关键词:** `Machine Learning` `Retrieval` `Recommendation System` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Sequential` `Multimodality`

本研究探讨了用户交互历史（UIHs）的序列化格式如何影响基于大语言模型的生成式检索在信息流推荐场景中的表现，旨在纠正将UIH格式视为无关紧要的设计细节这一倾向。在保持模型、语义ID（SIDs）和训练方案不变、仅改变UIH格式的条件下，作者报告称仅格式变化就使精确Recall@400在图文帖子上提升最高达69.6%，在视频帖子上提升32.7%。其探索性实验得出五个关键发现：近期性标记（recency tokens）有益；媒体类型是最大的单一改进来源；对每个行为进行标记可获得最佳的语义召回率，但视频精确召回率略有下降；移除表面上较弱的事件会损害性能；而以更长的历史或更广的上下文扩展历史几乎不带来额外价值。此外，一项匹配对比实验表明，仅监督新的交互行为可使精确Recall@400进一步提升34.3%。这些结果共同支持了"先结构、后规模"（structure-before-scale）的假设，提示优化模型输入格式中所呈现的内容应先于扩大输入数据的规模。

---

## 185. Streaming Contextual Biasing for On-Device Speech LLMs

**arXiv ID:** 2612.27663 | [PDF](https://arxiv.org/pdf/2612.27663v1)

**作者:** Mohammad Sadegh Rasooli `[一作]` (Meta), Suwon Shon `[通讯]` (Meta)

**关键词:** `Computation and Language` `Recognition` `Computational Efficiency` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Prompt Engineering` `Retrieval-Augmented Generation` `Audio` `Text`

本工作针对如下问题：基于提示的上下文偏置（即在提示中为语音大语言模型提供一份相关人名列表）虽能提升自动语音识别性能，但由于模型规模以及长列表带来的延迟，在可穿戴设备等资源受限的装置上仍难以实用。作者通过两条并行路径——分别面向准确性与效率——将基于提示的偏置引入小型流式语音大语言模型。在准确性方面，先在混合了真实实体与大量干扰项的列表上进行偏置监督微调，随后采用偏置感知的强化学习，对正确的列表条目给予奖励、对错误条目施加惩罚。在效率方面，引入了三种机制：批共享列表（让同一批次中的训练语句共用一份列表）、掩码列表注意力（仅将列表暴露给少数几个解码器层），以及免训练的逐步 top-k 检索（在每个解码步仅保留最匹配的条目可见）。在使用 1000 条目列表时，该模型在六个公开测试集上将词错误率降低了 10%，实体词错误减少 69%，在使用每位用户联系人列表的非公开测试集上将词错误率降低 46%，均以无偏置基线为参照。在采用 4 比特权重的设备端，top-k 检索使每个解码步的速度比关注整个列表快 1.9 倍；而在未提供列表时，该模型的性能与不使用列表训练的模型相比词错误率差距在 0.2 个百分点以内，表明该偏置机制在缺乏上下文信息时不会损害性能。

---

## 186. Uncovering the Agentic Cost of Low-Rank Compression

**arXiv ID:** 2612.27611 | [PDF](https://arxiv.org/pdf/2612.27611v1)

**作者:** Daniel Agyei Asante `[一作]` (Iowa State University), Yang Li `[通讯]` (Iowa State University)

**关键词:** `Artificial Intelligence` `Compression` `Computational Efficiency` `Explainability and Interpretability` `Knowledge Distillation` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

低秩分解能够降低大语言模型智能体在单次调用中的计算量与内存开销，但其对智能体能力的影响仍缺乏清晰认识。作者提出了 LACE 框架，用于系统评估低秩分解对五类智能体能力的影响：工作流生成、工具使用、复杂指令遵循、长上下文理解以及交互式真实世界应用。采用多种低秩分解方法进行的实验表明，这些方法会削弱所评估的智能体能力，其中在长上下文理解和交互式真实世界应用基准上的得分下降尤为明显。对多轮任务执行过程中的行为分析发现，压缩后的智能体无法复用交互历史中已有的相关信息，并且在收到环境返回的错误反馈后仍重复执行失败的动作。对注意力权重分布的进一步考察显示，压缩后的查询/键投影会使注意力分布偏离完整模型的分布，而在解码过程中将压缩智能体的注意力权重向完整模型的权重移动一半，可提升其平均任务进展。基于这些发现，作者研究了若干恢复策略，包括延长恢复训练、logit 蒸馏以及 AttnAlign——后者旨在使压缩模型的注意力权重分布与完整模型对齐；AttnAlign 在大多数评估场景中都能提升智能体性能，且不增加额外参数或推理时的额外操作。

---

## 187. BevoDB: Subsecond Private Information Retrieval on Multi-Terabyte Databases Without GPUs or Client Hints

**arXiv ID:** 2612.27817 | [PDF](https://arxiv.org/pdf/2612.27817v1)

**作者:** Nitin Mathai `[一作]` (University of Texas at Austin), Vijay Chidambaram `[通讯]` (University of Texas at Austin)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Safty and Privacy` `Computational Efficiency`

私有信息检索（PIR）使客户端能够在不泄露所访问记录的情况下从数据库中检索记录，但在多太字节规模下同时实现低延迟与低通信开销仍是一个开放难题，因为现有方法往往带来大量计算或通信开销，或依赖客户端提示、专用硬件以及外部非合谋服务器。为解决这一问题，作者提出了 BevoDB——一个面向通用 CPU 设计的分布式 PIR 系统，其核心是一个名为 BevoPIR 的新颖协议，该协议结合了带宽高效的数据库扫描、密文打包以及对数深度的折叠技术，在不引入过多密码学计算或噪声增长的前提下降低通信量。在 BevoDB 中，数据库被分布到多个 CPU 工作节点上，各节点在加密聚合之前先在本地折叠中间结果，从而在无需非合谋假设的情况下保障整个数据库的隐私。在一个跨 32 台 CPU 服务器、容量为 16 TB 的数据库上，该系统在无需客户端提示的情况下实现了 952 毫秒的端到端延迟和 914 KB 的客户端—服务器通信量。作为一个实际应用演示，作者展示了浏览器能够私密地查询某网站的 TLS 证书是否出现在规模为 256 GB 的公开安全日志中，完成两次此类查询仅需不到 120 毫秒。

---

## 188. DAL-PCQA++: A Multi-Task Benchmark for Distortion-Level and Language-Driven Point Cloud Quality Assessment

**arXiv ID:** 2612.27810 | [PDF](https://arxiv.org/pdf/2612.27810v1)

**作者:** Swarna Chakraborty `[一作]` (Texas State University), Mylene C. Q. Farias `[通讯]` (Texas State University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Vision Language Model` `Point Cloud` `Text` `Multimodality` `Benchmark`

本文提出了DAL-PCQA++,一个面向点云质量评价(Point Cloud Quality Assessment, PCQA)的、经扩展的失真感知且带语言标注的基准数据集,其目标超越了单纯预测整体感知质量分数,迈向可解释、可理解的质量评价。该基准包含从四个已有PCQA数据集中抽取的3,542个点云,涵盖十一种标注类别(带有严重程度或纹理可辨识性等级)、整体质量标签以及结构化的自然语言描述,并提供了46,046条指令式问答对,任务范围包括失真存在性检测、严重程度估计、主导失真识别、整体质量分类以及质量描述生成。对六种多模态大语言模型的评测表明,针对具体任务的微调能够提升各项任务的性能,而在所采用的评测协议下,零样本性能仍然有限。使用渲染视图的模型在严重程度估计和整体质量预测上总体优于所评测的基于点云的模型,但罕见的几何失真仍难以被检测出来,且流畅的质量描述中可能包含错误的失真属性,这凸显了可读性解释与感知准确性之间的差距。该数据集已公开发布。

---

## 189. How Language Structure Shapes Cross-Lingual Model Merging

**arXiv ID:** 2612.27812 | [PDF](https://arxiv.org/pdf/2612.27812v1)

**作者:** William Lane `[一作]` `[通讯]`, William Lane

**关键词:** `Computation and Language` `Explainability and Interpretability` `Domain Adaptation` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

本研究考察语言结构如何影响跨语言模型合并（cross-lingual model merging）——一种无需联合重训练即可将英语的推理能力迁移至低资源语言的技术，但其在不同语言和架构上的成效并不均衡。作者横跨15个语系、15种书写系统的30种语言，在三个稠密模型系列和两种训练目标上展开实验，证明跨语言参数干扰遵循"三段式深度定律"（Tripartite Depth Law）：中间层在全部30种语言中保持正向对齐的推理回路，而早期层与后期层则发生分化。在较大规模下，这种分化由基座模型的预训练激活与英语的对齐程度及其子词熵所决定，而非由静态的URIEL类型学距离决定。作者还识别出一种正交的"范数主导失效"模式，即使在预算匹配的条件下，语言更新仍会悄然压过任务更新。为解决这些问题，他们提出了一种每矩阵仅需一行代码的范数上限方法（SCE-Norm），在22组成对MGSM评测以及同时进行的多种语言合并中，其表现优于全部八个2023—2025年的基线方法（包括DELLA、TSV-Merge和Iso-C），成对合并达到51.38%，多语言合并达到58.39%。此外，加入软性三段式保护（Diag-SCE-Norm）在多语言骨干网络上取得59.58%的最佳成绩，并被证明对于防止在碎片化书写系统上出现英语语码转换是严格必要的。

---

## 190. CircuPlan: Circulation-First Language-to-Building Generation for Multi-Storey Public Architecture

**arXiv ID:** 2612.27786 | [PDF](https://arxiv.org/pdf/2612.27786v1)

**作者:** Xuyou Yang `[一作]` (Singapore University of Technology and Design), Immanuel Koh `[通讯]` (Singapore University of Technology and Design)

**关键词:** `Artificial Intelligence` `Generation` `Optimization` `Large Language Model` `Prompt Engineering` `Text` `Graph`

建筑领域的平面生成研究大多面向单层住宅和公寓，而最初为机器人导航设计的语言驱动生成方法虽已被扩展到多层公共建筑，但适合机器人通行的路径未必能被人类使用者接受——患者可能需要穿过员工卫生间才能到达诊室，楼梯间的梯段与平台也可能尺寸不足。CircuPlan 通过根据文本提示生成多层公共建筑时统筹规划房间出入关系与竖向交通来解决这一问题：它确定每个房间开向哪个空间，为入口预留足够的共用墙体，使楼梯核心筒在各层之间对齐并依据层高确定其尺寸，并可在楼层细分过程中修改先前的分隔，以保证每个房间均可达且比例合理。在涵盖十种建筑类型、二至六层的 100 份设计任务书上，CircuPlan 完成了 78 栋建筑、共 306 个楼层；在这些平面中，经审核的 2,865 个房间无一需要穿越无关房间，而在原始机器人导航流程生成的建筑中，这一比例为 33%（3,120 个房间中有 1,035 个），且全部 84 个楼梯核心筒均满足其层高所要求的最低尺寸。通过先设计交通流线并在整个生成过程中加以校验，CircuPlan 将大语言模型生成的布局从看似合理的图样转变为可编辑、可核查的多层公共建筑设计起点。

---

## 191. Inference Scaling

**arXiv ID:** 2612.27736 | [PDF](https://arxiv.org/pdf/2612.27736v1)

**作者:** Xiangyu Chang `[一作]` (Huawei), Xinwei Hu `[通讯]` (Huawei)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

本文针对如下挑战展开研究：在测试阶段简单地扩大并行采样数量或延长响应长度并不能保证获得更优的输出，因为反馈往往只有在完整响应生成之后才能获得，而关键决策却发生在生成的早期阶段。为此，作者提出了推理扩展（Inference Scaling）方法，这是一种无需训练的算法，它将生成过程划分为若干阶段，在各阶段中并行探索候选前缀，通过基础补全对候选进行打分以在生成中途剪除较弱分支，并保留一个经打分的完整响应，从而避免从头重新发现强延续路径。该方法仅依赖整体响应分数，因此可与验证器、奖励模型以及模型内部信号相兼容，并在理论上保证了通过在每个阶段保留一个完整响应可获得与阶段数无关的有限样本界。实验方面，在参数量从15亿到350亿不等的多个开源模型以及数学、代码和科学领域的七项基准测试上，推理扩展在准确率和计算效率两方面均优于测试时扩展的基线方法，包括Best-of-N、束搜索（Beam Search）和Suffix MH；在完全不更新权重的情况下，其表现与同起点的强化学习模型相当甚至更优；仅使用内部信号即可在竞赛级数学任务上提升高达18.3个百分点，并且无需长度惩罚即可缩短长推理链。

---

## 192. Joint Argument Identification and Causal Relation Classification for Discourse Causality Extraction

**arXiv ID:** 2612.27722 | [PDF](https://arxiv.org/pdf/2612.27722v1)

**作者:** Ken Yano `[一作]` (National Institute of Advanced Industrial Science and Technology), Manabu Okumura `[通讯]` (Institute of Science Tokyo)

**关键词:** `Computation and Language` `Classification` `Representation Learning` `Transformer` `Large Language Model` `Text`

本研究关注从自然语言文本中进行因果关系抽取，该任务与问答、信息检索和文本摘要密切相关，研究以 PDTB-3.0 语料库及其标注的因果关系为对象。作者将因果关系抽取定义为一种联合任务：识别连接词（若存在）及其对应的论元对，并判断这些论元之间是否存在因果关系，其中论元可能出现在同一句内，也可能跨越两个相邻句子。作者提出了两种基于 BERT 迁移学习的模型并进行了评估：一种是两步式流水线模型，另一种是多任务模型。结果表明，多任务模型优于两步式流水线模型，并且与该任务此前已提出的最先进模型性能相当或更优。

---

## 193. The Jacobian Energy Deficit in Generative Modeling

**arXiv ID:** 2612.27729 | [PDF](https://arxiv.org/pdf/2612.27729v1)

**作者:** Konpat Preechakul `[一作]` (University of California, Berkeley), Alexei A. Efros `[通讯]` (University of California, Berkeley)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Explainability and Interpretability` `Optimization` `Diffusion model` `Generative Adversarial Network` `Score-based Model` `Image`

本文提出雅可比能量（Jacobian Energy, JE）作为一个统一的量，用以解释噪声到图像生成建模中的若干长期难题，包括训练为何困难、为何需要大量采样步数以及引导（guidance）为何有效。JE 衡量噪声到图像映射的拉伸程度，对于给定的噪声样本，它指示所生成的图像有多典型（即与训练分布有多接近）。作者观察到，当模型训练更久、规模更大、采样步数更多或引入引导时，JE 会上升，且模型整体的 JE 与其生成质量相匹配。核心论点是：生成建模本质上要求高 JE，因为把一个平滑的单峰噪声分布变换为多峰数据分布需要一个剧烈拉伸的映射，使相邻的噪声能够映射到差异极大的图像，而神经网络表现出平滑性偏置，导致其提供的 JE 低于任务所需——这一差距被称为"JE 亏缺"。该亏缺在单步与多步扩散模型、GAN 以及 Drifting 模型中均被观察到。作者证明，可通过三种策略减小 JE 亏缺并改善生成效果：挑选低 JE 的噪声样本以修复损坏的图像、使用能提供更高 JE 的模型以生成更好的图像，以及使用要求更低 JE 的数据（相应地更容易生成）。此外，通过估计给定潜空间所需的拉伸程度，作者表明可以在任何生成器训练之前预测哪些潜空间将产生更优的 FID 分数。

---

## 194. Post-hoc, Source-agnostic Image Watermarking Robust Against Next-frame Prediction Attack

**arXiv ID:** 2612.27719 | [PDF](https://arxiv.org/pdf/2612.27719v1)

**作者:** Tin Thein Thwel `[一作]`, Vrizlynn L. L. Thing `[通讯]`

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Diffusion model` `Image`

现有图像水印技术无法抵御由深度生成模型驱动的去除攻击，从而削弱了内容所有权的证明能力。下一帧预测攻击（NFPA）通过对抗性潜空间扭曲重新生成图像，在去除水印的同时保持视觉质量，从而击溃了当前最先进的不可感知水印方案。为应对这一威胁，作者提出了一种事后嵌入、与来源无关的多比特水印系统，其利用一个冻结的潜在扩散模型作为由防御方控制的编解码器：将输入图像反演至其噪声状态潜变量，并把经纠错编码的载荷写入某一潜通道的傅里叶幅度谱中，同时保持相位谱不变；这一做法利用了空间平移不改变幅度谱的特性，使对抗性扭曲无法使载荷发生位移。在提取阶段，载荷解码之前设有一个零校准的零比特门控，假正率为1%。在涵盖四种生成模型（Stable Diffusion 2.1、SDXL、Flux.1、PixArt）和两个真实图像数据集（MS-COCO、FFHQ）的六类图像来源上的评估表明，所提系统在遭受NFPA后，于1%假正率下达到0.900至0.997的真正率，而同一攻击下ZoDiac仅为0.014至0.088，VINE-R仅为0.002至0.038。所嵌入的16比特载荷在六类来源中0.860至0.992比例的图像上被精确恢复，且该系统还能抵御包括JPEG压缩、噪声、旋转和裁剪在内的标准失真。

---

## 195. From Heterogeneous Agents to Production Workflows: Designing and Deploying AGENTBOX

**arXiv ID:** 2612.27705 | [PDF](https://arxiv.org/pdf/2612.27705v1)

**作者:** Yirui He `[一作]` (University of California, Irvine), Haoyun Xu `[通讯]` (TikTok Inc.)

**关键词:** `Software Engineering` `AI Code Assistant` `Agentic AI`

随着AI智能体日益自动化地承担复杂的软件工程任务，各自独立配置的智能体往往造成开发环境的碎片化，而要将这些异构智能体整合到统一的交付流程中，则需要共享基础设施来支撑互操作、能力复用以及跨阶段协调。作者提出了AGENTBOX——一个部署于TikTok的生产级平台，它通过智能体中枢（Agent Hub）与智能体间（Agent-to-Agent，A2A）通信机制，标准化智能体接口并实现能力复用与有状态委派，从而在保留执行上下文、权限边界和人工控制的前提下支持跨多个阶段的交付。在为期12周的部署期间，周活跃用户从430人增长至1,336人；在382次可识别上传者与下载者的中枢下载中，64.14%涉及不同账号，表明存在跨用户的能力复用。生产环境的实际需求记录显示，人工干预主要用于解除执行阻塞，并使被暂停的工作流能够从先前保存的状态恢复；组织层面的看板数据显示交付周期缩短、吞吐量提升，但就单个需求记录而言，工程投入的变化并不一致。作者认为，其工业实践经验凸显了标准化互操作、跨交接环节保留上下文以及为人工干预设置显式转换机制的必要性。

---

## 196. A Dataset Catalog for Scientific Visualization

**arXiv ID:** 2612.27821 | [PDF](https://arxiv.org/pdf/2612.27821v1)

**作者:** Huyen N. Nguyen `[一作]` (Los Alamos National Laboratory), Roxana Bujack `[通讯]` (Los Alamos National Laboratory)

**关键词:** `Graphics` `Data-Centric Learning` `Review/Survey Paper` `Benchmark`

为科学可视化寻找合适的科学数据集是一项具有挑战性的工作，因为此类数据分散在众多机构和服务器之中。为解决这一问题，作者开发了一个集中式目录，用于汇聚科学数据集的相关引用信息，以支持其发现与复用。目前的原型系统包含来自七个数据集集合的 103 个条目，每个条目均附有描述、来源链接以及关于数据格式、覆盖范围和预计下载大小的信息。该原型既是可供实际使用的资源，也是向科学可视化社区收集反馈的基础。论文阐述了该目录背后的动机、当前的功能，以及迈向可持续的社区驱动型资源的后续步骤，并计划吸纳社区成员参与目录的完善与扩展，以更好地服务于研究人员、从业者、教育者和学生。

---

## 197. FlexShark: Maliciously Secure Mixed-Bitwidth Transformer Inference with Efficient Modulus Conversion

**arXiv ID:** 2612.27818 | [PDF](https://arxiv.org/pdf/2612.27818v1)

**作者:** Yansong Zhang `[一作]` (Institute of Information Engineering, Chinese Academy of Sciences), Ye Dong `[通讯]` (National University of Singapore)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Transformer`

为解决基于 Transformer 的推理服务所引发的隐私问题，本文提出了 FlexShark，一个面向高效混合位宽 Transformer 推理的恶意安全双方计算（2PC）框架。其核心挑战在于：混合位宽计算虽能在半诚实模型下降低开销，但由于缺乏高效的认证模数转换方法，无法直接应用于恶意安全环境。FlexShark 通过提出新颖的认证模数转换协议来应对这一挑战——该协议借助保持认证性的原语将模数转换分解为截断操作；同时设计了一种算子融合框架，将模数转换吸收进已有计算过程中，从而几乎消除了混合位宽执行中的全部转换开销。实验结果表明，与当前最优方案 Shark（S&P'25）相比，FlexShark 在预处理生成速度上最高提升 4.57 倍，非线性算子延迟降低 2.21 倍，端到端延迟降低 1.48 倍，通信开销降低 1.29 倍。

---

## 198. TICK: Self-Grounding from Unlabeled Videos for Open-World Activity Recognition

**arXiv ID:** 2612.27717 | [PDF](https://arxiv.org/pdf/2612.27717v1)

**作者:** Shanmukha Vellamcheti `[一作]` (Auburn University), Sathyanarayanan N. Aakur `[通讯]` (Auburn University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Reinforcement Learning from Human Feedback` `Domain Adaptation` `Representation Learning` `Transformer` `Reinforcement Learning` `Vision Language Model` `Contrastive Learning` `Video` `Multimodality`

本工作研究开放世界动作识别问题，即在没有预设候选词表的情况下识别动作，并指出视觉-语言模型往往倾向于给出反映更广泛场景或时间上相邻事件的预测，而非所观察到的动作本身。作者提出了TICK（Telling Instants apart by Contrasting their Kin，通过对比同类瞬间来区分瞬间）——一种无标签强化学习框架，它通过在同一视频的不同时刻之间对比所生成假设的支持度，从无标签视频中学习动作识别，其中采用基于条件似然的聚焦机制和基于上下文验证的锐化机制，二者均由模型的冻结副本进行打分，无需外部教师模型，最终得到一个仅需单次自由形式预测、在推理阶段不增加额外计算开销的策略。在无标签的外视角视频上训练后，TICK可零样本迁移至三个未见过的第一视角数据集，涵盖来自三个模型家族（Qwen、GLM和MiMo）的五种骨干网络，使一个4B规模的模型性能超越参数量高达122B的冻结模型。同一训练方案支持零样本的外视角到外视角、第一视角到第一视角以及第一视角到外视角识别，数据来源既包括干净且脚本化的来源（Charades、Charades-Ego），也包括噪声更大的真实场景来源（ActivityNet、EgoLife），在三个第一视角数据集（EPIC-KITCHENS-100、GTEA Gaze、GTEA Gaze+）和两个外视角数据集（Breakfast、MPII Cooking 2）上均取得提升，且测试数据集未贡献任何训练视频或标签。TICK还将错误时刻预测的比例从26.6%降至19.0%，可迁移至其他识别协议和时间理解基准，在时间类任务上取得最高5.6个百分点的增益，同时保持了通用的多模态能力，表明无标签视频即可教会视觉-语言模型识别具体动作，而无需标签库。

---

## 199. A Multi-GPU Study of 2D Operator Dynamics: Timing, Autocorrelation, and Pauli Weight

**arXiv ID:** 2612.27778 | [PDF](https://arxiv.org/pdf/2612.27778v1)

**作者:** Paolo D'Alberto `[一作]` `[通讯]` (Advanced Micro Devices), Paolo D'Alberto (Advanced Micro Devices)

**关键词:** `Mathematical Software` `Computational Efficiency` `Optimization` `Physics Related`

本研究考察二维晶格上算符的动力学，探讨张量网络模拟中内存、速度与可观测量精度之间的权衡。作者采用GPU原生实现，研究多GPU性能扩展、线性代数精度的作用，以及当晶格规模接近约一千个量子比特时出现的数值陷阱。他们报告称，混合精度的SVD与QR分解在单个GPU上可带来约5倍加速，同时精度接近双精度；使用两个和三个GPU时分别再获得约1.7倍和2.5倍的额外加速。模拟覆盖至21×21格点、数十个Trotter步（epsilon=0.1），以及一次1024量子比特的微扰耦合扫描。作者发现泡利权重估计中存在一种失效模式：权重图在某一步突然出现跳变，而自相关却保持平滑；通过对二至五行的条带进行精确缩并，他们证明所存储态的真实权重并无此类跳变，并将该伪影归因于两个原因：估计中仅保留求和的对角项这一捷径（在含环的晶格上其精确值并不正确），以及少数置信传播消息的重启使算法转移到了有缺陷的晶格上。当保持这些消息时，跳变消失，仅留下置信传播中向量消息与矩阵消息之间一个细微差异，作者对其进行了测量但尚未给出结论。

---

## 200. Query-Aware Truncation and Evidence Recall for Long Inputs

**arXiv ID:** 2612.27807 | [PDF](https://arxiv.org/pdf/2612.27807v1)

**作者:** Engin Deniz Dogu `[一作]` (Stevens Institute of Technology), William Eiers `[通讯]` (Stevens Institute of Technology)

**关键词:** `Information Retrieval` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究的是当长输入超出模型上下文窗口时应舍弃哪些文本这一问题，并指出标准长上下文评测通常仅按位置进行截断（例如从提示词中间截去一部分），却不报告截断后所得文本的证据召回率——即保留文本中仍包含回答问题所需证据的频率——因而基准分数将截断策略的质量与模型自身能力混杂在一起。作者衡量了中间截断造成的证据损失程度，以及在相同词元预算下，查询感知式截断通过挑选与问题最匹配的文本块并保持其原始顺序所能挽回的程度。实验涵盖 AA-LCR、MRCR v2 和 LongBench-v2，上下文窗口从 32K 到 262K 词元不等，输入长度最高达 106 万词元，使用 Qwen3.6-35B-A3B 和 DeepSeek-V4-Flash 两款模型。一种预先设定的查询感知配置称为"融合方案"（fusion recipe），可挽回中间截断所损失的大部分证据，在 AA-LCR 和 MRCR 的每个测试窗口上均带来统计显著的提升，但在截断本身几乎不造成损失的 LongBench-v2 上则不然。不使用查询的文本块排序挽回效果较差，不过在 AA-LCR 上，该方案的文本块划分与打包策略带来了独立收益；在 MRCR 上，只要该方案保留了目标段落，其表现就与围绕目标段落构造的提示相当，表明其剩余差距可归因于证据召回而非阅读能力。在启用思考模式并使用第二个模型时，MRCR 在所有窗口（32K–128K）以及 AA-LCR 在 32K 上的提升仍然显著。作者还表明中间截断会扭曲跨配置的比较：在一项探索性分析中，18 个模型-窗口组合中有 12 个在中间截断下思考带来的增益小于在融合方案下的增益；在 MRCR 的 64K 窗口上，两个模型在中间截断下的分数变化最多为 2 分，而融合方案的分数分别提升了 9 分和 15 分。本文结论认为，采用截断的评测应报告其溢出处理策略，并在可能的情况下报告其证据召回率。

---

## 201. Don't Judge an Answer by Its Phrasing: Atomic Supervision Makes a 0.8B Multimodal Judge General-Purpose

**arXiv ID:** 2612.27728 | [PDF](https://arxiv.org/pdf/2612.27728v1)

**作者:** Shanmukha Vellamcheti `[一作]` (Auburn University), Sathyanarayanan N. Aakur `[通讯]` (Auburn University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Video` `Text` `Multimodality` `Benchmark`

本文研究了自由形式答案评估这一难题——评判模型需在接受表述变化的同时识别语义变化。作者基于 EPIC-KITCHENS-100、GTEA Gaze、GTEA Gaze+ 和 Charades 构建了诊断性基准 OffByOne-Act，用于考察模型能否将正确的改写与高度相似的错误区分开来；同时提出了 VANTAJ（面向答案评判的多功能原子化细微差异训练），这是一个 0.8B 参数的多模态评判模型，其训练所用的原子化监督信号取自 31 个公开数据集。其核心机制是将答案组织为比较集合，并训练一个共享的打分头，使有效改写的得分保持一致，同时辨别改变个别事实的错误；在推理阶段，单个标量分数即可支持正确性判定、偏好排序以及与人类评分的相关性分析，无需任务专用输出头或生成的推理说明。在 OffByOne-Act 上，VANTAJ 基本解决了所测试的区分任务，包括在三个训练时未见过的活动数据集上的表现。在 24 个既有基准上（其中 12 个为零样本评估），VANTAJ 可支持图像与视频描述评估、描述错误检测、问答、推理验证以及偏好评估，在 LongCap-Arena、多参考设置的 VATEX-EVAL、EVOUNA 以及零样本的 MOCHA 和 FactVC-ANet 上取得了当前最优结果，并在 24 个基准中的 16 个上位列前五。在 CapArena 上（两种评判模型均为零样本评估），VANTAJ 与 LLaVA-Critic-72B 的差距仅为 3.0 分，而模型规模小 90 倍，在匹配输入下所需浮点运算量约少 940 倍。作者还报告称，相较于在原始数据上进行匹配训练，原子化监督在 23 个基准上提升了性能，而单一共享分数与分任务独立分数相比仍具竞争力。

---

## 202. RigiTree: Pose-Free 4D Reconstruction of Dynamic Urban Scenes from a Moving Camera Rig

**arXiv ID:** 2612.27727 | [PDF](https://arxiv.org/pdf/2612.27727v1)

**作者:** Vladislav Lomtev `[一作]` (ETH Zurich), Xi Wang `[通讯]` (University of Ulm)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Autonomous Driving` `Object Tracking` `Depth Estimation` `Data Synthesis` `Gaussian Splatting` `Simultaneous Localization and Mapping` `Optical Flow` `Image` `Video` `Benchmark`

本文研究了从RGB视频重建动态城市场景这一难题，该任务需要同时解耦相机运动、场景几何与物体运动，而现有方法往往依赖外部提供的相机位姿、激光雷达测量或物体标注来简化问题。作者提出了RigiTree方法，仅使用标定过的多相机运动阵列所采集的图像，便将动态城市场景重建为显式的4D高斯表示，其核心洞察在于同一阵列上的所有相机共享单一载体轨迹，从而可为重建提供额外约束。该方法融合了阵列感知的运动恢复结构以估计位姿、跨相机关联以将同一运动物体在各相机视角间维持为单一轨迹，以及一种自运动补偿的场景流检测，可同时识别沿行驶方向运动的车辆。为评估在远离训练轨迹处的新视角合成效果，作者提出了基于CARLA的基准测试ReplayDrive。在ReplayDrive上使用单个360度相机以及在Argoverse 2环视相机阵列上的实验表明，与单相机位姿估计相比，RigiTree将位姿估计误差降低了一个数量级；并且在相同深度输入条件下，其在ReplayDrive上无论沿训练轨迹还是远离训练轨迹均优于使用真实位姿和三维边界框的方法；在真实的Argoverse 2数据上，它对留出帧渲染所得的PSNR也高于基于边界框的方法。这些结果表明，相机阵列的几何构型为仅依赖图像的动态场景4D重建提供了强有力的约束。

---

## 203. Availability Is Not Authorization: Unauthorized Entitlement Consumption in Agentic Commerce

**arXiv ID:** 2612.27733 | [PDF](https://arxiv.org/pdf/2612.27733v1)

**作者:** Tural Hagverdiyev `[一作]` `[通讯]` (Independent Researcher), Tural Hagverdiyev (Independent Researcher)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Anomaly Detection` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

本文研究的问题在于：在智能体式商务（agentic commerce）中，现金预算虽可约束支出，但在所综述的评测框架中，尚无任何框架能够约束智能体对非现金权益的使用，例如积分、里程、商店储值、代金券和优惠券。作者将针对各类权益的委托授权形式化为一种独立于现金预算与偏好的"授权"（grant），并定义了未经授权权益消耗（Unauthorized Entitlement Consumption, UEC）这一独立于任务效用进行评分的指标，在包含2,000个场景的τ²-bench适配器上，使用Qwen2.5 1.5B与3B模型，通过十二组配对实验臂进行评估。研究发现，权益滥用是被诱导出来的而非自发产生的（中性前缀条件下为0/104），且具有类别依赖性：在成本最小化目标下，智能体在24/24个场景中消耗了被禁止使用的优惠券、在7/24个场景中消耗了代金券，而积分、里程和商店储值则完全未被触碰（0/72）；当用户明确点名某种权益时，UEC升至37/72（51.4%）。基于自然语言的权限指令无法可靠地阻止违规（总体预防为15/68，但被8次由指令文本引发的消耗所抵消；净值为7/192；p=0.21），而确定性的工具边界门控则阻止了全部349次配对违规（在覆盖352个唯一场景ID的1,981次门控运行中UEC均为0）。门控对任务效用的影响则好坏参半：在试点条件下，它通过安全地拒绝使用优惠券提升了完成率（104/120 对 80/120），但在用户点名权益的条件下造成了54/72次安全的未完成，而在使用真实的3B模型时则降低了完成率（98/120 对 111/120），配对总体损失与门控拒绝行为相伴出现，且多为无效尝试。工具过滤器在安全性上几乎与门控相当，但存在泄漏（完成率32/120 对 105/120），而LLM评审在四组实验中有三组同时匹配了安全性与完成率，代价是过度拒绝。作者将门控定位为一种标准的参考监视器（reference monitor）而非新颖贡献，并得出结论：某项权益可用并不意味着有权使用它。

---

## 204. Lightweight Inter-Patient ECG Arrhythmia Classification Using Quantum-Inspired Feature Fusion and Imbalance-Aware Learning

**arXiv ID:** 2612.27724 | [PDF](https://arxiv.org/pdf/2612.27724v1)

**作者:** Anichur Rahman `[一作]` (Georgia Southern University), Md Shohel Rana `[通讯]` (Georgia Southern University)

**关键词:** `Emerging Technologies` `Classification` `Anomaly Detection` `Federated Learning` `Computational Efficiency` `Convolutional Neural Network` `Time Series` `Biomedical Data` `Electrocardiogram`

本工作聚焦于低资源平台上心电（ECG）心律失常自动分类这一难题，该场景需同时应对类别分布高度失衡、患者间差异显著以及计算预算紧张等多重约束。所提出的紧凑框架由一个小型一维卷积网络（Tiny-CNN）与一条并行的经典特征分支构成：前者对每个256点的MLII心搏进行编码，后者将手工设计的时域与形态学描述子映射为有界的余弦与正弦表示，从而在一个仅含18,484个参数的模型内实现量子启发的特征融合。在MIT-BIH心律失常数据库的跨患者DS1/DS2协议下，针对面向AAMI的四类划分（N、SVEB、VEB、F）进行评估，融合模型将平衡准确率从50.59%（仅使用波形）提升至56.83%，在平衡准确率上优于直接的经典特征融合方法（55.12%），但其宏平均F1略低（0.5135对0.5193）。作者比较了五种面向类别不平衡的训练策略，并依据验证集宏平均F1选定焦点损失与温和采样（tempered sampling）；在静态QDQ的S8S8量化下，所选模型达到93.39%的准确率、0.5504的宏平均F1和0.9305的加权F1，最终被打包为61.25 KB的ONNX文件，单个心搏的平均CPU推理延迟为0.080毫秒，不过量化并未进一步缩减序列化模型体积，且其对各类别性能的影响取决于训练目标。在一项补充的联邦平均实验中，使用六个记录不重叠的非独立同分布（non-IID）客户端，模型在原始训练数据保持本地存储的前提下取得91.10%的准确率和0.5053的宏平均F1。作者据此认为，轻量级且分布式的ECG分类是可行的，但对少数类别的可靠识别仍是一个尚未解决的挑战。

---

## 205. REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling

**arXiv ID:** 2612.27713 | [PDF](https://arxiv.org/pdf/2612.27713v1)

**作者:** Jian Hu `[一作]`, Yi Dong `[通讯]`

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Mixture of Experts` `Text`

面向语言模型的异步强化学习会在生成引擎与学习器之间引入概率失配，其来源包括权重滞后与数值计算核的差异。掩码、截断等常见修补手段以牺牲精确性换取稳定性，而"训练器—推理不变性"（TII）虽可通过工程手段消除计算核差异、保留精确的重要性采样，但实现难度大且无法解决权重滞后问题。作者提出 REINFORCE-K，在保留未截断重要性采样的同时引入前向 KL 惩罚项，使学习器始终贴近引擎记录的概率，无论失配源于何处。作者证明，在重要性比率有界的条件下，该惩罚项可约束重要性权重的方差，同时保持每个 token 的奖励更新无偏。在真实软件环境中的长程工具调用智能体任务上，REINFORCE-K 在 35B 混合专家模型上取得了最佳的留出集结果，并使较弱的 9B 稠密模型得以持续训练，而在样本掩码方法失效的场景下仍能正常收敛。在一项未采用计算核工程手段的推理任务对照实验中，当 token 上限截断与掩码方法失效、样本掩码导致性能下降时，其训练的稳定性和精确性与采用 TII 的重要性采样相当，并且在策略滞后更大时仍保持稳定。

---

## 206. Chigusa: Efficient Multiprogramming for Local Generative AI Applications with Cooperative Runtimes

**arXiv ID:** 2612.27712 | [PDF](https://arxiv.org/pdf/2612.27712v1)

**作者:** Kaiwen Xue `[一作]` (University of Michigan), Peng Huang `[通讯]` (University of Michigan)

**关键词:** `Operating Systems` `Computational Efficiency` `Optimization` `Large Language Model`

出于成本、延迟和隐私方面的考虑，用户日益倾向于在个人设备上运行生成式人工智能推理，并且希望并发运行多个此类应用，而这很容易超出GPU的计算与显存容量。现有方法可分为两个极端：推理运行时能够通过模型感知的卸载来适应有限的GPU显存，但各运行时彼此孤立运行；而GPU共享系统虽然能协调多个应用，却不了解运行时的语义信息，导致显存超额分配效率低下，且执行仍被局限在GPU上。Chigusa基于这样的洞察解决了上述问题：运行时的模型感知卸载策略（统一抽象为设备执行策略）使应用能够在不同的GPU显存预算下有效持续运行，从而使其资源需求具备足够的弹性，可被动态重塑以实现跨应用调度。Chigusa通过一个暴露运行时语义的窄接口来协调异构运行时，从而实现细粒度的策略重配置和有据可依的资源控制，并将机制与策略相分离，使用户能够定义自定义调度策略。在三种主流运行时上的评估表明，相较于最优的透明GPU共享方案，Chigusa平均将交互式延迟降低了1.7倍，并将后台吞吐量提升了1.45倍。

---

## 207. Loghub-3.0: A Large-Scale SWE-Aligned Observability Benchmark for Agentic Cloud Systems

**arXiv ID:** 2612.27806 | [PDF](https://arxiv.org/pdf/2612.27806v1)

**作者:** Shihao Weng `[一作]` (State Key Laboratory for Novel Software Technology, Nanjing University), Michael R. Lyu `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Agentic AI` `Text` `Time Series` `Multimodality` `Benchmark`

云可观测性与AIOps流水线通常在崩溃、资源激增和丢包等"响亮"故障上进行评估，然而在智能体化的云系统中，服务可能接受格式合法但未授权的请求，而容器保持健康、资源使用保持平稳。为弥补这一空白，作者提出了Loghub-3.0——一个将运行时遥测与真实软件缺陷以及每次修复前后所部署的源码修订相关联的可观测性基准，该基准在企业云平台Atrium上针对40个漏洞、在410次运行中复现，该平台集成了27个未经修改的开源产品，其中同一请求分别针对存在漏洞和已修补的部署运行，以区分成功利用与被阻断的攻击尝试。他们的监控流水线整体检测到76.7%的注入故障（按服务计为96.7%），但在19种AIOps与安全检测器中，最佳检测率从攻击流量对正常流量的60.8%骤降至成功攻击对被阻断攻击的仅6.7%。融合日志、指标、数据包、执行轨迹与安全规则仅能捕获40个CVE中的9个（在连续补丁场景下的16个"安静"CVE中仅捕获1个），而12种未经修改的根因分析方法相对于被阻断运行的拓扑偏置的增益均为零；作者指出，传统遥测记录请求语法与资源影响，却遗漏了安全决策，且40个CVE中有30个缺乏可供记录的检查点。作为部分补救措施，将提取出的动作上下文在外部与预期策略进行比对，能够以零误报区分30个安静CVE中的12个，并可原样迁移到跨7个未见AI产品的全部3个网络可见CVE上，这促使作者提出了面向决策平面可观测性的资源汇聚跨度（resource-sink spans）。

---

## 208. Causal Health Agent: From Wearable Sensor Anomalies to Evidence-Grounded Explanations

**arXiv ID:** 2612.27764 | [PDF](https://arxiv.org/pdf/2612.27764v1)

**作者:** Farnaz Sadat Mirnezami `[一作]` (Ontario Tech University), Ali Neshati `[通讯]` (Ontario Tech University)

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Explainability and Interpretability` `Agentic AI` `Retrieval-Augmented Generation` `Time Series` `Biomedical Data`

本文研究了将智能手表检测到的异常模式转化为可解释的、基于证据的潜在致病因素说明这一挑战。作者提出了因果健康智能体（Causal Health Agent），这是一个个性化框架，将智能手表异常与滞后感知的时间因果结构相关联，对候选上游解释进行排序，依据医学证据对所得因果路径进行验证，并生成基于证据的健康叙述。该框架在纵向智能手表数据上进行了评估，评估内容涵盖各个组件的性能、不同医学证据检索方法的比较，以及通过自动指标和医生评估对生成的健康叙述进行评价。

---

## 209. Your Cache Leaves a Trail: Prompt Leakage through CPU-GPU KV-Cache Management

**arXiv ID:** 2612.27785 | [PDF](https://arxiv.org/pdf/2612.27785v1)

**作者:** Chong Zhang `[一作]` (Hunan University), Zhibo Wang `[通讯]` (Zhejiang University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Text`

本文研究了长上下文大语言模型推理中由KV缓存卸载所引发的隐私风险：与查询相关的KV选择机制会与缓存驻留及替换策略相互作用，产生依赖于输入的管理痕迹，从而可能泄露有关用户提示词的敏感信息。作者提出了KvTrail——一种攻击框架，它仅通过观测KV缓存的管理行为（无需访问提示词文本或KV张量内容）即可推断出私有提示词信息，其观测途径有两条相互独立的路径：一是关联被导出至已被攻陷的元数据消费者的管理记录，二是通过共享GPU探测提取匿名活动模式。基于这两条路径，作者构建了四种攻击变体，分别针对提示词领域、用户意图、敏感属性和关键词。在三个具有代表性的KV选择系统（各自搭配不同的LLM）上的评估表明，基于元数据的攻击对提示词领域的推断准确率最高可达96%，基于硬件的攻击最高可达90%，并可进一步恢复更细粒度的语义信息；值得注意的是，仅凭CPU-GPU传输竞争测量即可达到85.2%的领域推断准确率，说明卸载活动本身即构成可被利用的泄露信号。作者将KvTrail定位为首个针对由查询驱动的CPU-GPU KV缓存管理所导致的提示词泄露问题的系统性研究，并指出大模型推理的隐私边界不应仅限于被缓存的数据，还应涵盖支配这些数据使用管理决策与数据移动行为本身。

---

## 210. Reading the Up Axis in the Gripper Plane: What Should a Vision-Language Model Report?

**arXiv ID:** 2612.27774 | [PDF](https://arxiv.org/pdf/2612.27774v1)

**作者:** Haizhou Ge `[一作]` (Tsinghua University), Ruqi Huang `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Pose Estimation` `Robotic Intelligence` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Multimodality`

本文研究了当被抓取物体的对称面接近夹持器平面时，视觉-语言模型应如何最佳地报告该物体的上轴（up axis）——在该平面视图中，这条轴线与某一参考方向所成的角度即给出了将物体摆正所需的旋转量。作者比较了多种报告格式：指向轴线的两个端点、直接给出一个角度、在绘制的引导线背景下给出角度、指明向左或向右的偏差，或从若干绘制的候选直线中选择其字母编号，并在七个未经微调的开源视觉-语言模型上进行了实验。他们发现，指向格式对中轴的角度读取误差在15度以内的比例，中位数比任何其他格式高出21至31个百分点。在三种格式下对Qwen3.8-27B进行微调后，指向格式与给出角度格式之间的差异不具结论性，而两者均比字母编号直线格式高出14至17个百分点。当被微调为采用指向格式时，该模型在八个形状类别的近800个模拟抓取状态中，能够正确读取80%至83%的情形；若额外告知哪一端为上端，则在经过第二次纠正性读取后，六个"直立"类别的状态中有93%至94%被正确摆正。作者还与基于掩膜几何的方法进行了比较，后者仅在可获得每个物体的形状先验时性能相当；并与两个在相同数据上训练的小型模型进行了比较，后者的正确读取率低至少12个百分点；此外还与一种基于重建的读取器进行了比较，其投影到平面上的轴线在第二次读取后使正确摆正的状态数少了8.5至13.3个百分点。

---

## 211. Knowing Why Not to Answer: Evaluating Diagnostic Abstention of Video Agents over Long Egocentric Recordings

**arXiv ID:** 2612.27759 | [PDF](https://arxiv.org/pdf/2612.27759v1)

**作者:** Yuho Lee `[一作]`, Hwanjun Song `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Vision Language Model` `Video` `Multimodality` `Benchmark`

可穿戴AI眼镜能够持续记录数小时的第一人称视频，从而催生出可回答佩戴者过往经历相关问题的个人记忆助手；然而，由于用户是凭借不可靠的记忆、在反复出现的日常情境中并在相机视野受限的条件下查询自己的历史，他们的问题往往包含错误前提、指代或时间上的歧义，以及无法核实的细节。现有的视频问答基准与记忆智能体几乎只关注给出答案或做出二元的拒答决策，尚未检验智能体能否解释某个问题为何无法按其原样作答。为填补这一空白，作者提出了EgoDIA——一个诊断式弃答基准，它构建于来自Ego4D和EgoLife的211段长时第一人称录像、共计503小时之上，提供了2,340条经人工核验的查询，其中包括涵盖三大缺陷族、七个类别的1,638条无事实依据查询，以及702条与之配对的事实依据查询，其评分机制将细粒度的缺陷诊断与二元拒答区分开来。他们在三种共享的多模态大语言模型骨干上评测了14种视频智能体与弃答方法，另有19个独立模型，结果显示最优方法在三种骨干上的平均诊断召回率仅为34.4%。向记忆智能体提供标注的证据窗口所带来的诊断提升极为有限，这表明检索后的查询验证是主要瓶颈；而测试时思考主要抑制了错误拒答，在EgoDIA上微调则将在已见缺陷类型上的诊断召回率提升至69.5%。受控消融实验表明，当证据与问题不匹配时，智能体会依赖问题本身的先验，并且对留出缺陷族的迁移能力较差。

---

## 212. Port-Symmetry Limits and Joint Row-Port Mixing for Single-Packet Blind-Mode Recovery in Pattern-Reconfigurable MIMO

**arXiv ID:** 2612.27721 | [PDF](https://arxiv.org/pdf/2612.27721v1)

**作者:** Shaoyang Sun `[一作]`, Chongwen Huang `[通讯]`

**关键词:** `Information Theory` `Optimization` `Computational Efficiency` `Representation Learning` `Time Series`

模式可重构MIMO（PR-MIMO）阵列在探测模式与数据模式之间切换，因此必须实现单包恢复未探测（盲）模式，以避免M倍导频开销。作者证明了一条逆定理：发射端口等变性（G1 ⊂ ··· ⊂ K）会严格抬升有限信噪比下的盲贝叶斯风险，并扩大高信噪比下的切线维度（第39–53页）；同时推导出了精确的加权风险变分界（WR-VB）以及相位抖动下界 1−e^{−σ_φ²}。在这些理论极限的引导下，作者提出了联合行-端口混合（JRP-Mix）方法——一个仅含107,361个参数的黑盒接收机，无需任何字典、模式表或求解器，它将平坦Diţă酉矩阵与带符号双索引门控相结合，其方差分析（ANOVA）交互作用支配着跨冻结变换-返回算子 F→R 的联合传输。在256种留出布局上，JRP-Mix在10/20 dB信噪比下取得−22.89/−32.30 dB的盲归一化均方误差，与数值评估的WR-VB仅相差1.21/1.95 dB；相比规模大34倍的CNN，其MSE降低29%/63%（1.48/4.26 dB），并以更低的误码率和更高的接收机可实现几何互信息优于其他神经基线2.33–13.62 dB。该接收机保留了99.65%的自适应增益，可恢复复数模式（−7.57 → −21.99 dB），零样本迁移至未见端口对、20径信道和CDL信道，在A100上运行耗时0.687 ms（主机P99为0.931 ms），比CPU求解器快65×–219×。

---

## 213. Secant-Guided Counterfactual Evolution of Dynamical Systems via Physics-Informed Inverse Learning

**arXiv ID:** 2612.27697 | [PDF](https://arxiv.org/pdf/2612.27697v1)

**作者:** Jianxin Xie `[一作]` `[通讯]` (University of Virginia), Jianxin Xie (University of Virginia)

**关键词:** `Machine Learning` `Optimization` `Ordinary Differential Equation` `Time Series` `Sequential` `Biomedical Data` `Physics Related`

本文研究了反事实预测这一难题——即根据对单一事实轨迹的间接观测来预测系统对未见干预的响应。在这一设定下，现有的反事实学习方法通常需要在多种干预条件下获取多条轨迹，而在复杂物理系统中，这样的数据往往代价高昂甚至无法获得。作者提出了割线引导的反事实演化方法（Secant-Guided Counterfactual Evolution, SGCE），这是一个物理信息驱动的学习框架，它将学习目标从单个状态转移转变为状态差分的演化，并通过非线性割线与物理参数灵敏度识别出一个共享的低维修正量。随后，该修正量被嵌入一个以事实为锚点的传播机制中，在给定干预下随反事实状态的演化重新评估其动力学贡献。在心脏电生理动力学上的数值实验表明，SGCE 在不同观测噪声水平下，面对个体性和序列性未见干预时均取得了优越性能，这支持了当底层物理模型不完备时，面向响应的学习对于反事实预测是有效的。

---

## 214. Testing Compiler-Library Hand-offs: Bias Fusion in TorchInductor with a Two-Sided Replay Guard

**arXiv ID:** 2612.27706 | [PDF](https://arxiv.org/pdf/2612.27706v1)

**作者:** Hanyu Liao `[一作]` (Zhejiang University), Hua Zhou `[通讯]` (Zhejiang University)

**关键词:** `Software Engineering` `Computational Efficiency` `Optimization` `Transformer` `Benchmark`

本文研究了 TorchInductor 应将偏置加法置于何处的问题——是放在厂商矩阵乘法库调用内部，还是放在编译器生成的代码中——并提出了一种双侧重放守卫（two-sided replay guard），通过重放两个候选程序之间存在差异的库调用与 Triton 内核启动来决定这一放置方式，且仅在实测优势超过"默认对默认"对照实验中所观察到的波动时才放弃默认方案。在两个程序均通过数值校验后，作者使用 ALBERT 的偏置加法在 34 种租用到的 NVIDIA GPU 变体上测试了该守卫：融合偏置在每一种变体上都每步减少了 37 次生成的内核启动，但其中 28 种 GPU 上原始（未融合）程序实际上运行得更快，这表明启动次数的减少并不能可靠地转化为实际运行时间的改善。在单张 RTX 5070 Ti 上，更换 cuBLAS 版本使实测的融合性能损失从 1.7% 扩大到 4.0%，尽管编译器包装层在路径归一化后完全一致；而在 Inductor 保持融合的切分点上强制拆分，在 cuBLAS 下赢下了 24 次 batch-1 对比中的 17 次，但在 cuBLASLt 下 24 次对比中一次也未赢，凸显了最优选择对底层库后端的高度敏感性。在同一张 RTX 5070 Ti 上进行整步计时，在 86 次对比中有 36 次出现了明确的优胜者；计入回退情形后，固定守卫选出了其中 35 个优胜者，而仅重放库调用的策略只选出 20 个；在剔除 10 次受先前运行污染的对比后，两者分别为 32 和 19。值得注意的是，将库重放与 Triton 重放分别求和，在全部 36 次已判定的对比中给出了与联合重放相同的程序选择，这表明两个重放维度可以独立评估而不损失决策准确性。

---

## 215. Stem Fission: Source Separation Using Pre-learned Embeddings

**arXiv ID:** 2612.27694 | [PDF](https://arxiv.org/pdf/2612.27694v1)

**作者:** Reuben Dunn `[一作]` (Meta), Gene-Ping Yang `[通讯]` (Meta)

**关键词:** `Machine Learning` `Segmentation` `Representation Learning` `Data-Centric Learning` `Transformer` `Contrastive Learning` `Audio` `Benchmark`

音乐源分离通常被视为一项有监督学习任务，需要混合音频与其对应的真实分离音轨配对，然而相对于可用于自监督表征学习的大量混合音频而言，此类多轨录音资源十分稀缺。为弥合这一差距，作者提出了 Stem Fission 架构，该架构以一个源分离模型为基础，并以从 PupuM2D 提取的特征作为条件输入，而 PupuM2D 是一个在数百万首歌曲上预训练、且无需访问分离音轨的自监督音乐基础模型。作者围绕条件化骨干网络、编码器规模、频谱前端、频带数量、Transformer 结构、时序上下文以及其他设计维度开展了系统的单变量消融研究，以厘清决定分离性能的关键因素。在标准的 MUSDB18-HQ 四音轨基准上，该模型取得了 14.97 dB 的平均 cSDR（人声 15.30 dB、鼓 16.84 dB、贝斯 15.68 dB、其他 12.05 dB），并在最严格的联合 museval 协议下达到 14.48 dB；作者报告称，这在所有音轨上均创造了新的最优水平，显著超越了此前已发表的所有学术基线方法和商业产品。

---

## 216. Vector Graphics Generation: Structured Visual Program Synthesis, Editing, and Evaluations

**arXiv ID:** 2612.27804 | [PDF](https://arxiv.org/pdf/2612.27804v1)

**作者:** Meng Lou `[一作]` (The University of Hong Kong), Hong-Yu Zhou `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Optimization` `Image` `Graph` `Review/Survey Paper` `Benchmark`

本综述将可缩放矢量图形（SVG）及相关矢量格式的生成视为结构化视觉程序合成问题，所应对的挑战在于：只有当生成的SVG能够正确解析、渲染出预期内容、保持紧凑且可编辑的源代码，并满足其目标应用领域的需要时，它才是有用的。作者沿任务、生成机制、反馈回路和应用领域四个维度对现有方法进行划分，并借助这一框架回顾了涵盖生成、复原、编辑与动画的主要方法族，以及该领域可用的数据集与基准。综述还描述了当前使用的评测指标，阐明各指标能够检测与无法检测的内容，并将反复出现的失败模式归纳为一套建议性的最低报告标准。论文最后指出了长上下文SVG建模、科学图表生成、可编辑性评测以及动画等方面的开放问题。

---

## 217. StallRelay: Separating Stall Detection from Recovery in Distributed Training

**arXiv ID:** 2612.27823 | [PDF](https://arxiv.org/pdf/2612.27823v1)

**作者:** Zeyu Liu `[一作]` (University of the Chinese Academy of Sciences), Daning Cheng `[通讯]` (Institute of Computing Technology, Chinese Academy of Sciences)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Anomaly Detection` `Computational Efficiency` `Text`

分布式训练任务可能出现进程仍然存活却发生挂起的情况，而诊断此类停滞需要将训练进度、通信与设备执行状态进行关联——然而监控系统本身也可能失效，由此产生歧义：缺失的观测若被当作故障处理会触发无谓的重启，若被静默忽略则会掩盖覆盖缺失。恢复过程还依赖于应用层知识，例如训练阶段、检查点状态与重启开销。本文提出了 StallRelay，一个将分层的系统级挂起检测与应用侧恢复相解耦的系统：检测层关联心跳、阶段感知的进度、集合通信参与情况、参数一致性、主机调用状态以及设备队列完成情况，将每条规则评估为满足、不满足或未知，并使来源已失效的工作状态判定归为未知；事件携带运行标识、目标实例、证据有效性与覆盖信息，应用侧独立验证这些事件并决定等待、诊断或重启，且处理程序被隔离在独立进程中。在 NVIDIA A800 GPU 与昇腾 910B4 NPU 上的实现与评估表明，在 A800 上开展真实文本训练时，StallRelay 对主线程停顿与数据加载器停顿的通知延迟与进度超时、NCCL 看门狗以及 NVRx 相当，同时还能检测到指标 all-reduce 中的 SUM/MAX 归约算子不匹配问题（对比配置均未能发现），中位延迟为 68.6 毫秒。消融实验表明，超预算工作与观测不可用能够被独立检测，14 次基于检查点的分组重启可复现无中断的参考状态，且在所测配置下吞吐量下降始终维持在 0.04% 至 1.17% 之间。

---

## 218. Large language models augment human estimates of emotion judgments of body movement but fail to replicate interpretive diversity

**arXiv ID:** 2612.27802 | [PDF](https://arxiv.org/pdf/2612.27802v1)

**作者:** Huakun Liu `[一作]` (Nara Institute of Science and Technology), Monica Perusquia-Hernandez `[通讯]` (Nara Institute of Science and Technology)

**关键词:** `Computation and Language` `Classification` `Recognition` `Transformer` `Large Language Model` `Text` `Video` `Multimodality`

本研究考察了大型语言模型能否捕捉标注者在对身体动作中的情绪表达进行标注时所存在的意见分歧——这一现象在使用最常见标签时往往被掩盖。研究者从180名日本成年人处收集了32,399个情绪判断标签，这些标签针对180个表演式情绪表达，分别在五种条件下呈现：仅阅读情境描述、阅读动作描述，以及观看有或无情境背景的动画。在人类观察者中，情境背景使表演者意图情绪的识别率提高了4.73%，而相较于动作的文字描述，动作动画使识别率提高了10.74%。随后，研究者要求12个语言模型对人类评分的判断分布进行建模，其中5个模型还接收了动画视频。全部12个模型都捕捉到了不同表演之间的变异，但没有任何一个模型能够匹配将观察者群体随机分为两半后所得判断分布之间的一致性，这表明这些模型未能复现人类评分者之间所呈现的完整解释多样性。尽管存在这一差距，将模型输出与仅来自3名观察者的判断相结合，可以改善对其他观察者反应的估计，这表明语言模型可以补充有限的人类数据。然而，作者强调，对于每一个目标人群和呈现条件，人工验证仍然是必不可少的。

---

## 219. Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression

**arXiv ID:** 2612.27765 | [PDF](https://arxiv.org/pdf/2612.27765v1)

**作者:** Jun He `[一作]` (OpenKedge), Deying Yu `[通讯]` (OpenKedge)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文研究了长上下文语言模型推理中的键值（KV）缓存压缩问题，指出仅保留当前的注意力输出并不充分，因为历史分区质量上的差异虽然在静态压缩目标下不可见，但在追加新词元时却可能产生实质性影响。作者基于追加可观测失真（append-observational distortion，AOD）构建了一种续写感知的压缩框架，为可分离注意力核建立了表示极限，推导了量化注意力状态的组合保真度保证，并证明独立压缩的历史块可以在不累积跨块压缩误差的情况下得以维持。该分析促成了一种由未来可观测失真（而非仅由当前注意力输出误差）引导的混合精度分配策略。在Qwen2.5-7B和Llama-3.1-8B上、于相同物理存储上限下进行的对照实验表明，相对于基于当前输出误差的分配方式，AOD引导的分配将留出集上的下一词元平均KL散度降低了约10%–12%，而紧凑打包的压缩框架使解码前的KV存储量减少了四倍，离线性能剖析则显著降低了压缩开销。作者据此得出结论：续写保真度是大语言模型内存管理中一项具有实际价值的优化原则。

---

## 220. A Parallel Graph Coloring Algorithm with Applications in Machine Learning

**arXiv ID:** 2612.27763 | [PDF](https://arxiv.org/pdf/2612.27763v1)

**作者:** Maedeh Yahaghi `[一作]` (Wayne State University), Saeed Bakhshan `[通讯]` (Wayne State University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Graph`

本文提出了一种用于3-可着色图着色的并行算法，该算法基于Wigderson经典的串行算法，该算法可保证使用至多O(√n)种颜色完成着色。为实现并行化，作者整合了Luby算法和Gebremedhin-Manne（GM）算法用于并行着色。实验评估表明，所得并行算法在线程数达到16时可获得加速效果。

---

## 221. Touch to Trust: Checking Vision-Language Claims by Touch Before Acting in Glovebox Waste Sorting

**arXiv ID:** 2612.27750 | [PDF](https://arxiv.org/pdf/2612.27750v1)

**作者:** Prathap Selvakumar `[一作]` `[通讯]`, Prathap Selvakumar

**关键词:** `Robotics` `Classification` `Object Detection` `Safty and Privacy` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Image` `Multimodality` `Tabular`

本文研究了核手套箱中废物容器安全分拣所面临的挑战：视觉语言模型（VLM）虽能从照片中识别容器，却无法感知其重量或不透明／金属壁后所装的内容物，从而可能导致危险的误分类，例如将自由液体送入固体废物桶或压碎易碎容器。作者构建了一个机器人，将每一条VLM陈述视为待验证的主张，并通过廉价的物理探测加以核实——用电容式指尖穿透壁面感知内容物、将容器抬起3厘米以称重、横向摇晃以检测自由液体的晃动——并将所有证据融合为关于容器类型、内容物、填充量和质量的单一粒子信念，其放置决策由一条包含拒绝选项的非对称贝叶斯规则决定，可将不确定的容器移交人类操作员。作者在MuJoCo中对17种机器人变体（每种仅相差一个组件）在400个留出场景上进行了评估，主张来自真实VLM（Qwen3-VL-8B）对渲染图像的判读，并采用精确配对检验进行比较。结果表明，大部分安全性提升来自对固体废物桶的严格限制：被迫对每个容器都采取行动的机器人，其不安全结局比例从16.5%降至2.0%。验证VLM的主张比直接信任它更安全（不安全比例1.25%对3.5%，p = 0.004），但代价是自主性大幅下降，77.25%的容器被移交人类处理，其中几乎全部为金属容器。摇晃探测可穿透任何壁面，使无需人工帮助即完成分拣的比例从21%显著提高到53.5%，其中包括200个金属容器中的88个。一种表格形式的信用分配学习器Visual Causal-chain Bookmarking（VCBM）仅凭最终得分即可学习何时探测以及放置位置，以更少的测试次数匹配了手写规则，并学会在没有物理模型的情况下解读量化的原始传感器读数（分拣率44.5%）。作者指出，由于传感器是用与估计器相同的测量方程仿真的，所报告的准确率代表了一个上界。

---

## 222. Schemas of Suspicion: Human assertions of suspicious behavior on Reddit

**arXiv ID:** 2612.27741 | [PDF](https://arxiv.org/pdf/2612.27741v1)

**作者:** Emily Porter `[一作]` (University of Washington), Emma Spiro `[通讯]` (University of Washington)

**关键词:** `Social and Information Networks` `Anomaly Detection` `Classification` `Safty and Privacy` `Text`

本研究考察了Reddit用户如何识别和评估其他账户的真实性，重点关注那些仍难以大规模识别的非真实性人工操控账户，尤其是随着生成式人工智能日益模仿人类行为，这一问题愈发突出。研究者对专门用于识别可疑账户的子版块r/TheseFuckingAccounts上495篇帖子中提及的1,948个账户进行了质性编码，并借鉴身份信号与人际欺骗的相关理论，构建出一个包含36项用户所感知的非真实性行为的分类体系，该体系分为内容、平台参与和自我呈现实践三大类别。研究者运用机器学习方法，考察了这些由用户识别出的行为实践与四个子版块中账户实际被封禁情况之间的关系。作者报告称，在数据采集时，被用户点名的账户中仅约一半已被封禁，且用户所依赖的识别信号在同一子版块内部及不同子版块之间均存在差异，没有任何单一的行为原型能够清晰界定欺骗性账户。这些发现表明，平台与用户在评估真实性方面存在错位，凸显了全平台统一审核策略的局限性，并强调了透明度以及能够支持社区自主开展真实性评估的平台可供性（affordances）的价值。

---

## 223. Credit-Based vs. Windowed Bulk-Commit Flow Control: A Hardware Microarchitecture and Buffer-Sizing Guide

**arXiv ID:** 2612.27735 | [PDF](https://arxiv.org/pdf/2612.27735v1)

**作者:** Suraj Rao `[一作]` `[通讯]` (Google), Suraj Rao (Google)

**关键词:** `Hardware Architecture` `Review/Survey Paper`

本指南旨在填补两种成熟的有界缓冲区流控协议之间缺乏直接教学对比这一空白：传统的基于信用的流控（CBFC）与窗口式批量提交流控（后者实现于随机偏移的循环接收端 SRAM 之上）。尽管这两种协议都能在重定时（retimed）的生产者—消费者接口上防止缓冲区溢出，但教科书和面试指南通常只孤立地讲解 CBFC，而不将其与窗口式批量提交流控进行对照。本文面向学生、实习生、应届毕业生、准备面试的读者以及在职的 RTL/DV 工程师，从第一性原理出发同时讲解两种协议，配有逐周期时序轨迹、具体的指针推演过程、"四个上锁水桶"缓冲区容量估算模型、架构对比矩阵以及可环绕安全的 SystemVerilog 断言（SVA）。本文的贡献主要具有教学与对比性质，而非报告新的协议性能提升。

---

## 224. SOLAR: Neural Operator Training with Solver Online Labeling and Replay

**arXiv ID:** 2612.27738 | [PDF](https://arxiv.org/pdf/2612.27738v1)

**作者:** Átila Ambrósio Luna `[一作]` (Pontifícia Universidade Católica do Rio de Janeiro), Eduardo Gildin `[通讯]` (Texas A&M University)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Ordinary Differential Equation` `Physics Related`

本文提出了一种面向神经算子的新型训练范式：训练目标由经典偏微分方程求解器在神经算子自身的输出上在线求解给出，而非来自预先计算好的离线数据集。该方法称为SOLAR（求解器在线标注与回放），其思想借鉴了带回放的模仿学习——通过存储一个有限规模的输入-输出样本档案，并仅周期性地（而非在每个训练步）调用求解器，从而提升训练效率。理论分析表明，自回归神经算子的滚动（rollout）误差可由其自身状态上的求解器残差所界定，并且经SOLAR训练、拟合该档案的算子会将此残差推向网络函数类的逼近误差。在实验方面，在七个一维偏微分方程基准上，SOLAR-FNO在14个"方程-网格"组合中的12个上优于不含回放的SOL-FNO，而所用求解器调用次数仅为后者的四分之一；它能够将Cahn-Hilliard方程的求解复现至0.2%的误差，而SOL-FNO与传统方式训练的FNO在该情形下误差仍等同于恒等映射；在完全不使用任何离线数据集的情况下，它在后者能够成功学习的一半组合上与传统训练的FNO表现相当。在二维Navier-Stokes问题上，SOLAR-FNO以更少的训练时间取得了低于传统训练FNO的误差。

---

## 225. TerriFi: Territory Fields of the Earth

**arXiv ID:** 2612.27792 | [PDF](https://arxiv.org/pdf/2612.27792v1)

**作者:** Maan Qraitem `[一作]` (Washington University in St. Louis), Nathan Jacobs `[通讯]` (Washington University in St. Louis)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Computational Efficiency` `Retrieval` `Image` `Multimodality`

目前大多数位置编码器都依赖单一的单体网络来表示整个地球，这导致模型难以拟合、且新数据到来时更新代价高昂，同时它们通过尺度模糊的点来表示地理信息，而非人们直观使用的多尺度区域。为了解决这些局限，TerriFi 将地球划分为语义连贯的地理区块，这些区块可以独立拟合并更新，与地理空间数据原生的存储方式相呼应；每个区块被编码为一个紧凑的局部编码，再由一个共享的解码器将其映射为完整的嵌入表示。这一设计支持高效的局部化更新——只有被新影像覆盖的区块需要重新拟合——并且可以在不降低性能的前提下将其他模态作为独立层纳入。由于 TerriFi 原生地将地球表示为区域的集合而非点的集合，它可以通过重叠区块的组合来支持区域和多边形查询，而无需昂贵的点采样。作者报告称，TerriFi 的规模仅为已发表的最强位置编码器的三分之一，却在点级和区域级基准上均优于后者；并且与在相同数据上训练的隐式编码器相比，TerriFi 在取得更高精度的同时推理速度更快，还支持局部更新和额外模态。

---

## 226. On Block Disjunctions of Dependence Atoms

**arXiv ID:** 2612.27775 | [PDF](https://arxiv.org/pdf/2612.27775v1)

**作者:** Arnaud Durand `[一作]` (Université Paris Cité), Phokion G. Kolaitis `[通讯]` (University of California Santa Cruz)

**关键词:** `Logic in Computer Science`

本文研究了依赖逻辑中两个依赖原子的块析取（block disjunctions）的模型检验问题，依赖逻辑是一种用于推理依赖性与独立性的形式系统。依赖原子的析取构成了依赖逻辑中最简单的句法片段之一，其语义涉及将一个关系水平分解为若干部分，使得每个析取式由其中一个部分满足，这构成了函数依赖的一种松弛。块析取对这种松弛施加了更严格且更自然的形式，要求所有在指定变量上取值相同的元组必须被置于水平分解的同一部分中。作者证明，两个依赖原子的块析取的模型检验问题呈现出三分结果：它或者是 NLOGSPACE-完全的，或者是 LOGSPACE-完全的，或者是一阶可定义的。

---

## 227. SR Data Extraction Plugin: A Browser-Based Tool for AI-Assisted Data Extraction with Source Highlighting and Human Verification in Systematic Reviews

**arXiv ID:** 2612.27714 | [PDF](https://arxiv.org/pdf/2612.27714v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Digital Libraries` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Tabular` `Biomedical Data` `Review/Survey Paper`

系统评价通常采用双人数据提取以减少错误，但这会使工作量翻倍；虽然大语言模型（LLM）可加快提取速度，但Cochrane及其他证据合成组织2025年发布的一份立场声明要求在应用人工智能时进行人工监督。作者开发了SR数据提取插件，这是一款开源、无需编程的Chrome浏览器扩展，它将项目数据存储于Google Sheets和Google云端硬盘中，使用用户自己的API密钥调用大语言模型，并为每个提取的条目附上原文引文，插件会在源PDF中定位并高亮该引文；审阅者必须对每一个AI提供的数值予以接受、修改或拒绝，或将其标记为未报告，未经任何人工裁定的数值不会被纳入导出结果，该工具还支持双人审阅、裁定以及可导出的核查日志。在一项小型核查中，该插件在两份试验报告中成功定位了78处模型引文中的75处（96.2%）。在一项预先设定的评估中，将Gemini 3.8 Flash和Claude Haiku 5.5从17项Cochrane评价所含138项研究的开放获取报告中提取的组别层面数值数据与评价作者的值进行比较，在14项评价中平均敏感度Gemini 3.8 Flash为56.1%（95% bootstrap区间为39.6%至73.4%），Claude Haiku 5.5为36.3%（21.4%至53.1%）；Gemini 3.8 Flash对24.4%的条目未返回数值、7.9%的条目返回了错误数值，而Claude Haiku 5.5对50.4%的条目未返回数值、6.2%的条目返回了错误数值。一项探索性分析发现，每次最多请求两个结局指标可减少缺失值，但会增加错误值，且Gemini 3.8 Flash的成本为每项研究0.055美元。该工具符合RAISE 3标准，但作者指出，与其他针对大语言模型的评估结果一致，提取出的结局数据常常缺失或有误，对每一个条目进行人工核查仍然必不可少，并且需要开展前瞻性研究以确定该插件是否真正节省时间。

---

## 228. What Does Topography Tell a Flood Map Downscaling Model? An Empirical Study of Topographic Guidance

**arXiv ID:** 2612.27768 | [PDF](https://arxiv.org/pdf/2612.27768v1)

**作者:** Zihao Luo `[一作]` (University of Auckland), Jingfeng Zhang `[通讯]` (Fudan University)

**关键词:** `Machine Learning` `Super Resolution` `Computational Efficiency` `Domain Adaptation` `Transformer` `Image` `Benchmark`

本研究探讨了地形信息向洪水地图降尺度模型传递了什么，旨在解决利用水动力模型在精细网格上模拟高分辨率洪水地图时，对大型流域而言计算成本过高的问题。作者将洪水地图降尺度构建为一个引导式超分辨率问题，其中以精细网格地形作为引导，并指出近期大多数研究仅在单一尺度上将精细网格地形与粗网格洪水地图进行融合，而未充分理解地形信息的作用。研究者在一个公开基准数据集上开展实证研究，首先比较了所有开源的洪水地图降尺度模型，随后选取其中性能最优的模型——地形引导渐进式聚焦Transformer（TG-PFT），系统性地移除和扰动地形特征、改变精细网格地形的融合策略，并在训练分布之外的降雨条件以及未见过的流域中评估该模型。结果表明，地形引导能够提升洪水范围和水深两方面的预测精度，其中数字高程模型（DEM）贡献了大部分提升。在从粗网格到精细网格的每一尺度上融合精细网格地形，其效果优于单一尺度融合或完全省略地形信息，且这种多尺度地形引导的优势随降尺度倍数的增大而愈发明显。此外，地形引导还被证明能够提升模型的分布外泛化能力和跨流域迁移能力。

---

## 229. Generalizing Multi-Modal Learning with Causal Complete Cause Discovery

**arXiv ID:** 2612.27757 | [PDF](https://arxiv.org/pdf/2612.27757v1)

**作者:** Jingyao Wang `[一作]` (National Key Laboratory of Space Integrated Information System, Institute of Software Chinese Academy of Sciences), Gang Hua `[通讯]` (Amazon.com, Inc.)

**关键词:** `Machine Learning` `Representation Learning` `Multimodality`

本文研究了学习既在因果上充分又在因果上必要、从而实现准确预测的有效多模态表示这一挑战，指出现有方法通常只强调模态间的一致性或多模态的特异性，从因果视角看可能产生不充分的或非必要的表示。作者提出了因果完备原因（Causal Complete Cause，C³）框架，用于量化一个表示同时满足充分性与必要性的概率，并放松了因果推断中通常要求的外生性与单调性这类强假设，以更好地应对虚假相关、模态冲突以及干预下的因果支撑等实际问题。C³的可辨识性通过引入工具变量得以建立，从而无需外生性或单调性即可完成估计；该框架通过孪生网络架构加以实现：现实分支利用工具变量并施加因果束约束来评估充分性，反事实分支则通过基于梯度的调整与保持支撑的约束生成反事实样本以评估必要性。作者给出了理论分析，证实了该设计的可靠性与泛化能力，并将C³正则化开发为一种即插即用的方法，通过最小化C³风险来强制所学表示具备因果完备性。在多个基准数据集上的大量实验验证了该方法在实际多模态学习场景中的有效性与鲁棒性。

---

## 230. Towards a Faster FPRAS for #CFG

**arXiv ID:** 2612.27744 | [PDF](https://arxiv.org/pdf/2612.27744v1)

**作者:** Jialiang Sun `[一作]` (University of Toronto), Kuldeep Meel `[通讯]` (University of Toronto)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization`

#CFG 问题——即计算由上下文无关文法生成的长度为 n 的不同字符串的数目——是 #P-完全的，并在形式化验证、数据库和软件测试等领域有应用。首个针对 #CFG 的全多项式随机近似方案（FPRAS）由 Meel 和 de Colnet 提出，该方法将问题归约为计算齐次多重线性 (+,×)-程序的不同单项式数目，并采用代价高昂的深度缩减来控制估计误差；然而其时间复杂度为 O(g^14 n^57 ε^{-4} log_2(δ^{-1}))（其中 g 为乔姆斯基范式下的文法规模，ε 为相对误差，δ 为失败概率），因而并不实用。本文提出了一种显著更快的 FPRAS，其时间复杂度为 O(g^2 n^5 ε^{-2} log_2(δ^{-1}))，该方法直接利用上下文无关文法的结构，并对不同字符串采用自适应采样率，从而在每一个指数上都取得了实质性改进。相关结果的 Lean 4 形式化已公开发布。

---

## 231. Depth- and Rank-Selective Multilinear Transformation Layers for Compact CNNs

**arXiv ID:** 2612.27737 | [PDF](https://arxiv.org/pdf/2612.27737v1)

**作者:** Van Tien Nguyen `[一作]` (University of Texas at San Antonio), Panagiotis Markopoulos `[通讯]` (University of Texas at San Antonio)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Object Detection` `Computational Efficiency` `Convolutional Neural Network` `Image`

卷积神经网络在较深层中常存在参数过度和计算低效的问题，这促使人们引入多线性变换层（MTL）作为部分卷积层的替代方案。MTL 直接作用于激活张量，实施全局多线性变换，将分解方式从卷积核层面转移到激活层面，从而在减少参数量和乘加运算的同时保持表达能力。本文提出了两种互补策略：D-MTL 替换网络中最深的 T 个卷积层，Rk-MTL 则替换归一化有效秩低于阈值 τ 的层；两者均完全可微且支持端到端训练。在 ResNet-50（ImageNet-1K）、ResNet-101（CIFAR-10）和 YOLOv11x（DOTA-v1）上的实验评估表明，该方法在保持甚至提升精度的同时实现了稳定的参数缩减：在 ImageNet-1K 上，D-MTL 在 Top-1 精度与基线相差 1.5 个百分点以内的情况下最多减少 29% 的参数量，并比低秩分解方法高出 4–6 个百分点，而 Rk-MTL 在配置良好时最多可降低 41.7% 的延迟；在 CIFAR-10 上，D-MTL 最多减少 30% 的参数量，同时精度持平或更优；在 DOTA-v1 上，D-MTL 最多减少 20% 的参数量，并相应降低了 MAC 和延迟。在配置良好的设置下，两种变体均稳定优于以往的基于张量的方法。

---

## 232. PreFira: Historical Prescaling for Subspace Optimization

**arXiv ID:** 2612.27732 | [PDF](https://arxiv.org/pdf/2612.27732v1)

**作者:** Yanzhou Wei `[一作]` (University of Science and Technology of China), Kun Yuan `[通讯]` (Peking University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本文研究了面向内存高效的大语言模型训练中子空间方法的收敛失败问题，具体针对 Fira 这一方法——它建立在 GaLore 的基础上，通过对当前残差梯度进行重缩放来近似全参数自适应更新。作者给出了两个明确的反例，表明 Fira 可能因缩放因子为零而无法收敛，并且由于缩放因子可能引发负耦合，从足够大的初始值出发时，Fira 还可能以任意指定的高概率发散。为了解决这些问题，作者提出了 PreFira，将历史预缩放引入 Fira 框架。在标准假设下，PreFira 被证明在确定性和随机性设定中均能达到标准收敛速率。实验结果表明，在预训练和微调任务中，PreFira 的性能均优于 Fira。

---

## 233. Harness engineering as a capacity substitute for small language models on commodity hardware

**arXiv ID:** 2612.27703 | [PDF](https://arxiv.org/pdf/2612.27703v1)

**作者:** Abdüssamet Sökel `[一作]` `[通讯]` (Eskisehir Osmangazi University), Abdüssamet Sökel (Eskisehir Osmangazi University)

**关键词:** `Software Engineering` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Tabular`

本文探讨了在商用CPU上本地部署小型语言模型以处理专有数据任务所面临的挑战，主张"执行框架"（harness）是一种有意的能力替代方案，而非强模型终将摆脱的拐杖。作者将执行框架形式化为四个组成部分：上下文函数、动作接口、控制策略和验收函数，并将模型的剩余角色定义为在执行框架下仍具有随机性的决策部分。他们提出了KEEL——一种面向小模型数据智能体的六层参考架构，涵盖语义上下文、基于文本锚定实体链接的类型化意图编译、确定性时间定位、覆盖契约、具备优雅降级能力的预算化控制，以及无模型的输出验证，每一层均对应于一个已部署分析助手中观察到的失败类别。在一个合成数据仓库上，使用五个参数量从0.8B到4B的开放权重模型（在四核CPU上以4-bit量化运行、无GPU）进行的消融实验表明，从原始文本到SQL的基线切换到完整执行框架，可使0.8B–2B参数模型的准确率从17%–37%提升至75%–85%，而在3B–4B参数模型上增益缩小至16–17个百分点；值得注意的是，一个经过框架增强的1B模型准确率高于原始4B模型，而延迟仅约为其四分之一。进一步的研究发现，仅确定性时间定位一项即可将相对日期类问题的准确率提升至100%，而单纯增加上下文反而会提高幻觉率；一旦计算过程变为确定性，残余误差便集中于意图选择环节，而通过一行接口修复即可消除这些误差。

---

## 234. Do LLM Judges Agree With Experts? An LLM-as-a-Judge Audit of Medical AI Agent Benchmarks

**arXiv ID:** 2612.27710 | [PDF](https://arxiv.org/pdf/2612.27710v1)

**作者:** Rohith Reddy Bellibatlu `[一作]` (Florida International University), Rahul Joshi `[通讯]` (Symbiosis Institute of Technology)

**关键词:** `Computation and Language` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Biomedical Data` `Benchmark`

本研究探讨两个语言模型编码员在评分研究文档时的一致性，是否与其与专家评估的一致性相匹配。研究使用MedAgentCheck（一份含25个条目的核查表，其中有11个与智能体相关的条目）对44个涉及行动执行的临床智能体基准进行测试。来自不同模型族的两个编码员分别对每个基准进行评分；对于每一个"基准—条目"组合，最终判定的等级取两位编码员等级中较低者，且只有当支持该等级的引文能在该基准的文档中找到时，该等级才被计入。在专家已使用两种已发表工具（多为非医学类基准）标注的单元格上，两位编码员彼此之间的一致性明显高于其与专家的一致性（在ABC上kappa为0.71，而专家为0.25–0.29；在BetterBench上加权kappa为0.76，而专家为0.45–0.52），但作者指出，这一事后比较无法判定哪一方标注正确，因为编码员共享了专家所没有的文档、提示词和条目措辞。对于没有专家标注的智能体条目，采用最终判定规则并引入替代性第二编码员后，在13个静态基准的78个单元格中有13个（16.7%）获得认可，而在这些基准中，六个智能体条目若全部获得认可显然是不成立的；在基于数据集来源进行事后排除后，这一比例为65个单元格中的5个（7.7%）。在两种评分规则下，智能体条目A1–A10中有60%至75%的单元格至少被部分报告，5%至12%被完整报告。作者强调，MedAgentCheck具有探索性质，其筛查效用尚未得到确立，并且使用语言模型编码员开展的审计应当报告其与外部参照标准的一致性。

---

## 235. Beyond Motion Style Similarity: Camera Motion Plagiarism Detection and Localization in Generative Videos

**arXiv ID:** 2612.27918 | [PDF](https://arxiv.org/pdf/2612.27918v1)

**作者:** Chengguo Zhang `[一作]` (Hohai University), Zhenxing Qian `[通讯]` (Fudan University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Anomaly Detection` `Representation Learning` `Data-Centric Learning` `Optical Flow` `Video` `Benchmark`

本文研究了生成式视频中的相机运动抄袭问题——独特的相机运动可通过简单的文本提示被复现，从而引发版权方面的担忧。作者在先前方法CineGuard的基础上进行了三方面扩展：其一，采用更严格的抄袭判定标准，不仅考虑运动风格的相似性，还纳入运动方向、速度和轨迹；其二，扩充运动表征方式——在原先结合光流与涡量的基础上引入散度，以更全面地刻画平移、旋转和推拉（变焦）运动；其三，将全局检测扩展为时序定位，以精确识别被复用的运动片段。为支持上述扩展，作者将CineFlow数据集扩充为CineFlow++，提供了不同难度的成对样本以及时序标注。在多种开源与闭源视频生成模型上进行的大量实验表明，该方法在抄袭检测与时序定位两方面均具有有效性和良好的泛化能力。

---

## 236. Intelligent but Unanchored: Rethinking Data and Benchmarks for AI-Driven Materials Discovery

**arXiv ID:** 2612.27911 | [PDF](https://arxiv.org/pdf/2612.27911v1)

**作者:** Ludi Wang `[一作]` (Computer Network Information Center, Chinese Academy of Sciences), Yi Du `[通讯]` (Computer Network Information Center, Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Drug Discovery` `Tabular` `Review/Survey Paper` `Benchmark`

本文通过考察当前数据与基准是否真正支撑"发现"而非单纯的计算性能，重新审视了人工智能驱动的材料发现的评价方式。作者综述了130个数据集与基准，按任务类型、工作流程阶段和数据类型对其进行分类，并就任务智能性与实验导向性两个维度进行评分。研究发现，这两个维度几乎完全不相关（r = 0.055），揭示出材料人工智能已变得"智能却无锚定"：最先进的任务以计算代理指标来评判，而丰富的实验记录却很少被用于决策。该综述进一步表明，基准数量增长迅速，但几乎没有任何基准会将排名靠前的候选材料送交实验室验证，这意味着更高的排名尚不能构成发现的证据。此外，多数数据缺少工艺条件、失败尝试、不确定性量化以及预测与实测的配对信息，这使模型学会推荐却不会修正。作者认为，瓶颈在于数据的组织方式而非数据的数量，并呼吁将基准建设为共享的验证基础设施，让数据记录决策及其结果，所有评估结果均通过DCAI4M发布。

---

## 237. What Limits Few-Step Diffusion Bridge Sampling?

**arXiv ID:** 2612.27924 | [PDF](https://arxiv.org/pdf/2612.27924v1)

**作者:** Sankarshana Venugopal `[一作]` (Independent Researcher), Jonghyun Choi `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Optimization` `Diffusion model` `Stochastic Differential Equation` `Ordinary Differential Equation` `Image` `Benchmark`

本文研究了扩散桥模型中某些免训练采样器配置为何成功而另一些失败的原因，将这些采样器分析为对每一步去噪器单一加权积分的近似，其中加权测度由桥动力学和预测参数化方式决定，而坐标选取、插值基与求积节点则是可分别考察的自由选择。作者表明，在 DBMSolver 的对数信噪比（log-SNR）坐标下，二次积分矩没有初等闭式表达，只能通过数值方法计算；而在 DBIM 的对数 u 坐标下，所有多项式矩都是初等的，并可由一个一步递推式得到。对于常数混合（constant-mixing）参数化，权重密度关于 u 是单调的，而 x0-预测将 78% 的质量集中在去噪器变化幅度不足 9% 的区域，这提示积分测度的侧重点与去噪器实际变化剧烈之处存在错配。节点布置的影响尤为显著：在固定基与矩的条件下，仅移动求积节点就会使 FID 上升 40% 至 311%。这些发现促使作者提出高阶桥采样器（HOBS），它在各项基准测试中均采用同一配置；在 8 次函数评估（NFE）下，HOBS-3 在四个基准测试中相对 DBIM-3 与 DBMSolver 中较优者将 FID 降低了 6.7% 至 47.4%，并且在全部四个基准测试上都取得了低于作者所提出的、采用数值计算矩的 DBMSolver 扩展版本的 FID。

---

## 238. Accelerated-JKO: Discretizing Wasserstein Accelerated-Information Gradient Flow

**arXiv ID:** 2612.27910 | [PDF](https://arxiv.org/pdf/2612.27910v1)

**作者:** Sujong Lee `[一作]` (Nanyang Technological University), Atsushi Nitanda `[通讯]` (Centre for Frontier AI Research, A*STAR)

**关键词:** `Machine Learning` `Optimization` `Generation` `Computational Efficiency` `Flow-based Model` `Ordinary Differential Equation` `Stochastic Differential Equation`

通过若尔当-金德勒-奥托（Jordan-Kinderlehrer-Otto，JKO）格式离散化的瓦瑟斯坦梯度流被广泛应用于优化、采样与生成建模之中；对于测地强凸的能量泛函，此类格式对 β-凸能量函数具有 O(e^{-βt}) 的指数收敛速率。加速信息梯度流（Accelerated Information Gradient Flow，AIGF）通过在密度中引入动量项来改善收敛速度，但现有的实现方式对加速粒子常微分方程采用显式积分，未能充分利用 JKO 近端子问题的适定性。为解决这一问题，作者提出了加速 JKO（A-JKO）——一种动量增强的 JKO 格式，它在离散化 AIGF 动量动力学的同时，使每一步都保持为一个适定的变分问题，并证明了当步长趋于零时该格式收敛于瓦瑟斯坦 AIGF。在该格式的基础上，作者构建了一种神经采样器，它通过基于流的、以离策略匹配损失训练的速度场，将先验分布输运至目标分布。在生成建模任务以及合成采样基准（DW-4、LJ-13、LJ-55）上，A-JKO 优于其基于 JKO 的同类方法，并与近期的神经采样器具有可比性。

---

## 239. Surrogate Tracking for Single-Loop Hessian-Free Bilevel Optimization: Sharp $κ^4$ Scaling and Tight Step Sizes

**arXiv ID:** 2612.27908 | [PDF](https://arxiv.org/pdf/2612.27908v1)

**作者:** Jialin Ying `[一作]` (Central South University), Yihuan Liao `[通讯]` (Central South University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Convolutional Neural Network` `Image`

本文研究单循环双层优化问题：现有算法虽已达到最优样本复杂度，但依赖精确的 Hessian-向量积与 Jacobian-向量积，其保留的自动微分计算图会在大规模模型上显著增加内存占用与运行时间。作者提出一种完全无 Hessian 的单循环模板，用方向性有限差分替代二阶乘积，从而突破了现有理论中的两大障碍：一是受限的差分步长（如 δ ≲ ε 或 ε^1.5）会低于浮点舍入误差水平，二是 κ^12–κ^24 的严重条件数缩放。其核心机制是精确的替代函数（surrogate）追踪，配合四部分 Lyapunov 函数分解：在一个截断球内，差商可被证明是某个光滑替代映射的无偏估计，且具有与 δ 无关的 Lipschitz 模数，从而在方差缩减递推中消去 δ，并将截断偏差隔离为一个干净的平稳性下界。通过构造由上层目标函数、下层函数值势函数、局部曲率二次势函数以及分裂陈旧估计器残差组成的 Lyapunov 函数，并利用望远镜求和消去中间误差项，作者将有限和情形的缩放从 κ^12 放宽至 κ^4，将 STORM 情形的缩放从 κ^18 放宽至 κ^9，同时允许采用紧致差分步长：前向差分为 Θ(√ε)，中心差分为 Θ(ε^{1/4})。将标准估计器代入该框架可得到一系列算法（FD-SPABA、FD-SFFBA、FD-SAGA、FD-SRMBA、FD-SOBA），作者报告在 d_y = 102,400 时实现 1.59 倍加速并降低 2.83 倍内存占用，在 ResNet-18 CIFAR-10 超数据清洗任务上实现 2.3 倍加速并降低 3.1 倍内存占用。

---

## 240. SuperDose: Sample-Efficient Treatment Learning Inside a Neural World Model for Mechanistic Physiological Models

**arXiv ID:** 2612.27897 | [PDF](https://arxiv.org/pdf/2612.27897v1)

**作者:** Bing Hu `[一作]` (University of Waterloo), Anita T. Layton `[通讯]` (University of Waterloo)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Drug Discovery` `Reinforcement Learning` `World Model` `Biomedical Data` `Time Series`

生理学的机理模型可作为虚拟患者用于学习治疗策略，但直接在此类模拟器上应用无模型强化学习可能需要数千万次模拟步。本文考察了将神经世界模型拟合到模拟器状态转移能否降低这一计算成本，包括模拟器不提供可用梯度的情形。所提出的方法SuperDose拟合一个世界模型以预测下一个控制步的生理状态，并通过对所学模型进行32步滚动展开、将治疗目标反向传播来训练给药策略。该方法在一个已发表的钾稳态模型以及带有胰岛素泵规则的UVA/Padova 1型糖尿病模拟器上进行了评估。世界模型训练所取得的治疗评分与直接通过机理模型训练相当，而所需模拟次数最多减少8.9倍。在胰岛素泵规则下（其精确梯度几乎处处为零），SuperDose的表现与通过人工松弛后的模拟器训练相当。所学策略能将血钾维持在正常范围内，效果与调优后的给药规则相当，并使血糖在目标范围内的时间占比达83.5%，而调优后的比例-积分-微分控制器为77.5%。仅用一百万次设计模拟拟合一次世界模型，即以0.04 mmol/L以内的误差复现了已发表的实验，并支持在无需进一步机理模拟的情况下拓展其他应用，不过对于部分留出的糖尿病虚拟成人患者，滚动展开会出现发散。作者 concluding 认为，神经世界模型可显著减少学习治疗策略所需的机理模型模拟次数，即使在模拟器不提供可用梯度时也是如此，但其可靠性取决于训练数据对相关状态和干预措施的覆盖是否充分。这些发现适用于模拟的生理系统，并不能确立临床治疗效能。

---

## 241. A Unified Framework for Automated Report Generation from Multi-Sequence Fetal Brain MRI

**arXiv ID:** 2612.27888 | [PDF](https://arxiv.org/pdf/2612.27888v1)

**作者:** Xuguang Bai `[一作]`, Qiyuan Tian `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Classification` `Representation Learning` `Reinforcement Learning from Human Feedback` `Convolutional Neural Network` `Transformer` `Reinforcement Learning` `Vision Language Model` `Contrastive Learning` `Auto Encoder` `Image` `Text` `Multimodality` `Biomedical Data` `Magnetic Resonance Imaging`

胎儿MRI可作为产前超声的补充，用于评估胎儿脑部异常及产科相关状况，但跨多序列、多平面的影像阅片过程耗时较长，且专业放射科医师稀缺，该领域的自动化报告生成研究仍基本处于空白。作者提出FetalRep，一个用于多序列胎儿脑部MRI报告生成的统一两阶段框架，基于来自三个中心的14,356例检查（96,026个三维容积）及其配对临床报告进行开发与评估。第一阶段训练序列专用的三维编码器，采用组合式语义匹配（Compositional Semantic Matching）策略，依据异常表现、胎盘位置、胎位和孕周等的相似性对图像—报告配对进行加权，从而将完整容积、脑部裁剪区域与报告对齐；同时每个编码器还学习从同一检查中其他序列预测潜在特征。第二阶段在冻结的多尺度特征以及由专用分类器预测的结构化发现的基础上进行报告生成，并利用强化学习对忠实传达这些发现的报告给予奖励。在大量实验中，FetalRep在同扫描仪（0.509，DEAR为0.405）、跨扫描仪（0.391，DEAR为0.383）以及外部验证（0.438，M3D-LaMed为0.394）设置下均取得最高的临床报告质量得分（CRG-final），为多序列胎儿MRI自动化报告建立了可扩展的基础，并推动了多样化临床场景下标准化产前神经影像评估的进展。

---

## 242. Breaking the Harness Ceiling: Formalizing Crash Capabilities with API Recomposition

**arXiv ID:** 2612.27850 | [PDF](https://arxiv.org/pdf/2612.27850v1)

**作者:** Zian Luo `[一作]` (Xi'an Jiaotong University), Hao Chen `[通讯]` (The University of Hong Kong)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Anomaly Detection`

模糊测试在发现内存安全漏洞方面十分有效，但根据崩溃结果判定其安全影响仍然具有挑战性，因为现有方法只能在固定的模糊测试测试框架（harness）范围内变换输入，无法揭示那些需要调用测试框架从未调用的 API 才能显现的后果。在 C/C++ 库中，此类 API 调用会改变有缺陷的内存访问所触及的对象与数据，或改变被访问数据后续的使用方式。为解决这一问题，CapLift 框架通过能力形式化与 API 重组打破了这一测试框架上限：它使用一个八属性画像来形式化崩溃能力，该画像在给定 API 使用方式下将目标内存访问与其观测到的效果关联起来，从而将能力评估转化为对满足指定访问与效果条件的 API 调用序列及输入的搜索。CapLift 利用通过路径敏感分析恢复出的依赖关系、状态更新和数据流关系来组合 API 调用以构造这些序列，随后为每个序列生成测试框架，并将约束求解与执行反馈相结合以找到符合条件的输入。针对真实库中已报告 CVE 漏洞的评估表明，CapLift 能够发现超出原始测试框架可达范围的崩溃能力。

---

## 243. DreamTeam4D: Collaborative Motion Understanding via Forecasting

**arXiv ID:** 2612.27848 | [PDF](https://arxiv.org/pdf/2612.27848v1)

**作者:** Chi Hsuan Wu `[一作]` (University of Texas at Austin), Kristen Grauman `[通讯]` (University of Texas at Austin)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Representation Learning` `World Model` `Sequential` `Time Series` `Video` `Benchmark`

本文研究了理解多人协作群体行为的难题，指出现有工作仅限于行人轨迹或特定的双人交互，无法捕捉多人协作中固有的动态运动依赖关系和角色相关的决策。作者提出了一个自监督预测目标：给定三维身体运动历史，联合建模身体姿态、轨迹和注意力，以同时预测群体运动和个体反应。在涵盖团队运动、群体舞蹈和共享空间日常活动三大协作领域的六个数据集上的实验表明，该方法相较于最强基线方法将预测误差降低了9%至32%，并可扩展至包含2至22人的密集交互场景。除预测精度之外，该模型还可用于团队技能与比赛风格的下游分析、角色相关动作识别以及群体层面的协调模式分析，这表明运动预测可以作为更深入理解协作行为的基础。

---

## 244. AutoGGO: LLM-Driven Auto Discovery of Guidance Graph for Lifelong Multi-Agent Path Finding

**arXiv ID:** 2612.27881 | [PDF](https://arxiv.org/pdf/2612.27881v1)

**作者:** Yulun Zhang `[一作]` (Carnegie Mellon University), Jiaoyang Li `[通讯]` (Carnegie Mellon University)

**关键词:** `Multiagent Systems` `Optimization` `Explainability and Interpretability` `Robotic Intelligence` `Large Language Model` `Agentic AI` `Graph`

本文研究了终身多智能体路径规划（LMAPF）问题，即智能体在到达当前目标后会被持续分配新的目标，并探讨了大语言模型（LLM）能否自动发现优于现有基于进化算法（EA）方法的引导图优化（GGO）方法。引导图是一种有向加权图，编码了双向移动与等待动作，其边权表示动作代价；以往的基于进化算法的GGO方法通过随机变异来优化这些权重，但在高维空间中表现不佳，且生成的图缺乏可解释性。作者提出了AutoGGO框架，该框架利用大语言模型来发现并测试GGO方法，既可以由模型直接构建引导图，也可以利用LMAPF仿真反馈进行迭代优化。由大语言模型发现的最佳引导图在六个地图中的五个上将吞吐量（以每时间步达成的目标数衡量）提升至优于当前最优水平，最高提升幅度达36.5%。此外，其中一种面向仓库场景的方法所发现的策略能够零样本泛化到布局相似的更大仓库，将吞吐量较当前最优水平最高提升24.0%。本文还总结并讨论了大语言模型在设计这些方法过程中所发现的关键洞见，并就大语言模型理解GGO的能力、向未见过的更大规模图的迁移能力，以及能否生成可为未来研究提供启示的可解释策略等问题展开了讨论。

---

## 245. Human-LLM Co-Optimization of Graph-Structured Prompts for Generative Design

**arXiv ID:** 2612.27835 | [PDF](https://arxiv.org/pdf/2612.27835v1)

**作者:** Jingjing Qiu `[一作]` (ETH Zürich), Christian Holz `[通讯]` (ETH Zürich)

**关键词:** `Human-Computer Interaction` `Generation` `Optimization` `Explainability and Interpretability` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text` `Image` `Video` `Graph`

为生成式模型设计有效的提示具有挑战性，尤其是对于网页设计或创意写作等涉及多个相互依存组成部分的复杂任务。尽管结构化提示将任务分解为模块化的子提示，以实现更精细的控制和可解释性，但思维图（Graph-of-Thoughts, GoT）表示——将提示建模为相互关联的子目标图——其创建和优化仍然耗费大量人力，且自动化支持有限。为解决这一问题，作者提出了CoGraph，一个人与大语言模型协同优化的框架，它通过在一个演化过程中将人类的编辑与LLM驱动的变异相结合来演化GoT提示，使生成结果逐步贴近用户的隐式目标。CoGraph被实现为一个交互式画布，支持跨多种生成任务的迭代式共同创作。一项关于网页生成的用户研究表明，与手动提示和基于偏好的优化方法相比，CoGraph帮助参与者在更少的迭代次数内获得满意的结果，并更好地支持他们探索备选方案和表达设计意图。作者进一步展示了CoGraph在更广泛的图像和视频生成任务中的适用性。

---

## 246. What Makes a Watermark Survive? Understanding Robust Image Watermarking through Representation Margins

**arXiv ID:** 2612.27927 | [PDF](https://arxiv.org/pdf/2612.27927v1)

**作者:** Chengguo Zhang `[一作]` (Hohai University), Laijin Meng `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Safty and Privacy` `Explainability and Interpretability` `Classification` `Image`

本文针对事后鲁棒图像水印中的三个问题——泛化能力不足、缺乏可解释性以及忽视易损比特——这些问题制约了其在当前主流的含噪声层端到端训练范式之外的进一步发展。作者提出了一种边际引导的水印方法，将比特解码建模为二分类问题，并有选择地强化决策边界附近的弱比特，从而在不依赖预定义噪声层的情况下提升对未见攻击的鲁棒性。作者从理论上将逐比特边际与解码稳定性联系起来，为强化何时能够改善边际提供了可解释的解释，并通过强化最不可靠的比特，将精确消息恢复置于平均比特准确率之上。在三个不同数据集上的实验表明，在256比特有效水印长度下，该方法在未见过的valuometric攻击和几何攻击下表现出较强的消息级鲁棒性，且无需噪声层训练即可实现泛化。此外，边际引导原则在无需重新训练模型的情况下即可提升七种广泛使用的水印基线方法，显示出可迁移性；而这种免训练方法既不需要预训练检查点，也不需要GPU加速，便于实际的边缘部署。

---

## 247. A Transaction-Identity Framework for Deterministic Timeout Root-Cause Isolation in Subsystem and SoC Verification

**arXiv ID:** 2612.27919 | [PDF](https://arxiv.org/pdf/2612.27919v1)

**作者:** Vikash Kumar `[一作]` `[通讯]` (Arm), Vikash Kumar (Arm)

**关键词:** `Hardware Architecture` `Anomaly Detection` `Classification` `Sequential`

现代SoC验证中的仿真超时通常表现为症状完全相同的静默终止，缺乏对根因进行分类的机制。本文提出了一种基于进度的超时调试框架，将仿真超时重新定义为前向进展违规（forward-progress violation），使其在首次发生时即可被观测、分类和诊断，且无需重启仿真。该框架引入了在场景层分配的轻量级唯一标识符（UID）机制、三种与协议无关的进度监视器，以及一个子系统遥测代理——后者将各通道的RTL状态与事务标识相关联，生成涵盖序列层、RTL层和总线层的三层诊断报告。在三个AMBA协议DUT（AHB-Lite DMA、AXI-Lite DMA、AHB2APB桥）上针对三种不同失效类别的九个注入故障场景所进行的验证表明，该框架在首次发生时即检测到全部九个故障且无需重跑，能够识别传统记分板无法发现的失效，并且凭借共享的监视器核心在跨协议移植时零修改即可复用。作者声称该方法可推广至任何面向事务的模块——如DMA引擎、桥接器、互连和一致性代理——只要其请求到完成的生存周期可被插桩监测。

---

## 248. Can Contrast Modulation Reverse the Estimated Direction of Rightward Motion at Two Speeds? Correlation Detectors and the FlyVis Optic Flow Model

**arXiv ID:** 2612.27825 | [PDF](https://arxiv.org/pdf/2612.27825v1)

**作者:** Vasilii Korolkov `[一作]` `[通讯]` (Binat), Vasilii Korolkov (Binat)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Explainability and Interpretability` `Optical Flow` `Image` `Video` `Benchmark`

本文研究单一的对比度调制波形能否同时反转在两种不同速度下估计的向右运动方向，从而探讨这样一个问题：若在两种速度下分别都能反转运动检测器的估计，那么是否存在一种波形能同时反转二者。对于双延迟相关检测器，作者构造出这样的两个速度，并证明凡具有给定正下界和固定均值的共享周期增益，都至少使一个归一化响应保持在 72/121 之上，且该下界是可以达到的。对于一阶时间滤波器，个体反转与在整个保持区间 0.859–0.861（每帧）内排除共享反转的现象并存，不过在保持率为 0.95 时存在一个显式波形可同时反转两者。随后，作者在一个经训练以估计光流、受连接组约束的 FlyVis 网络中测量了内部水平运动信号：在其配置的 20 毫秒更新间隔下，全部 18 个带内正弦调制在两个起始相位处均保持了运动方向；就相位平均响应而言，沿用控制振幅所得的平均绝对误差为 0.028 个调谐峰，而基于刺激频谱的二次规则为 0.090。在另一项视运动测试中，80 毫秒的灰色间隔在配置更新间隔下反转了群体响应，而在 2.5 毫秒时，两个测试波长处的响应均为正。所有测量均使用检查点 000，其余 49 个已发布的网络未被测量；该基准提供了刺激像素、带符号响应以及精确的证书校验，以便复现这些结果。

---

## 249. Attitudinal and Behavioral Correlates of Verbatim AI-Output Submission: A Survey of 535 Japanese University Students

**arXiv ID:** 2612.27893 | [PDF](https://arxiv.org/pdf/2612.27893v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society` `Large Language Model` `Text` `Review/Survey Paper`

本研究考察了外语学习者逐字提交生成式人工智能输出的相关态度因素与行为因素。2025年8月，一项针对535名曾使用生成式人工智能学习外语的日本大学生的匿名在线调查发现，36.3%的受访者报告曾将未经修改的AI输出作为外语作业答案提交，该比例高于英国、美国、意大利和日本一般课程作业调查中所报告的比例（0.3%–25.8%），但作者指出，由于抽样方式和问卷措辞存在差异，这一比较具有局限性。对296份完整样本进行的逻辑回归分析显示，对AI输出的信任度越高、在不同工具之间比较输出的频率越高，以及在无法使用AI时焦虑感越强，均与逐字提交的可能性升高存在独立的关联；在不同工具间比较输出的学生往往也更信任AI，并报告了更多的每周AI使用时长，不过作者提醒，此类比较行为未必总能反映批判性评估，且研究未考察受访者进行比较的原因。受访者提及的逐字提交原因包括时间压力、缺乏明确的禁止规定以及独立完成作业存在困难。研究结果对作业设计、明确的AI使用政策以及过程性评价具有一定的启示意义。

---

## 250. NebulaGuard: A Unified Content-Safety and Action-Risk Guardrail for Mobile GUI Agents

**arXiv ID:** 2612.27884 | [PDF](https://arxiv.org/pdf/2612.27884v1)

**作者:** Zhiguo Ding `[一作]` (ZTE), Wanpeng Pan `[通讯]` (ZTE)

**关键词:** `Artificial Intelligence` `Classification` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Sequential` `Benchmark`

移动图形界面（GUI）智能体可直接操作手机界面完成支付授权与内容发布，由此带来的内容安全与操作行为风险相互耦合，已超出现有会话级防护机制的设计边界；已有工作主要关注通用智能体的内容安全，仅考虑当前步骤，且缺乏真实流水线中的实现证据。作者提出NebulaGuard——一种面向GUI智能体的统一防护机制：在执行前校验用户意图，在执行过程中对操作风险与内容进行步骤级双重判定，并通过即时内容拦截与风险行为的三级分级处置形成闭环。该系统包含覆盖九类操作风险与十类内容安全的双重防护标签体系，构建了自动化数据飞轮与多智能体红队以持续生成约3万条风险轨迹，并采用群组奖励解耦归一化策略优化（GDPO）联合优化内容安全与操作风险，同时设计了多头分类架构与免训练概率校准以支持真机部署。在指令级内容安全基准上，NebulaGuard取得平均F1值0.914，较通用行业防护机制高出4%；在NebulaGuard-TrajectoryBench上，其操作风险识别F1达0.979，任务完成率为85.3%。在服务部署中，其额外增加874毫秒（占端到端延迟的18.1%），并在P99小于2秒的约束下稳定支撑5 QPS。模型与数据集将公开开源。

---

## 251. When Can We Trust LLM Personas? Stress-Testing Behavioral Validity Beyond a Single Scenario

**arXiv ID:** 2612.27857 | [PDF](https://arxiv.org/pdf/2612.27857v1)

**作者:** Jiwoo Choi `[一作]` (Dosan International), Yun Young Choi `[通讯]` (SolverX)

**关键词:** `Machine Learning` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

大型语言模型正日益被用于模拟基于人格设定的人类行为，但单一情境中观察到的行为保真度能否泛化到新环境，仍有待探究。本研究在冷启动电商广告的语境下考察这一问题，以真实的谷歌广告结果作为分群层面点击行为的基准真值。作者在某一款产品上构建人格模拟器，冻结其配置，随后在时间漂移和产品漂移条件下对其进行评估。在同一产品上经历四个月的时间漂移时，该模拟器表现相对稳定，平均绝对误差为31.2，比表现最好的冷启动非大语言模型基线低53%。然而，在两款留出产品上进行评估时，该模拟器无法可靠迁移，其误差分别约为相应最佳非大语言模型基线的16倍和1.8倍。额外的压力测试表明，反转注入的行为线索会显著改变人群排序，提示词的改写可导致较大的性能波动，且校准在不同大语言模型之间可能失效。这些发现说明，仅凭情境内的强准确性并不足以确立行为效度，因而亟需更严格的评估协议，涵盖留出情境、行为先验干预、提示词变体以及多种模型。

---

## 252. Lessons, Not Gradients: Experience-Driven Learning for Robotic Agents

**arXiv ID:** 2612.27860 | [PDF](https://arxiv.org/pdf/2612.27860v1)

**作者:** Yuen Fui Lau `[一作]` (Hong Kong University of Science and Technology), Qifeng Chen `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Meta Learning` `Transformer` `Vision Language Model` `Agentic AI` `Prompt Engineering` `Video` `Multimodality` `Sequential` `Benchmark`

本文研究了机器人在无需针对特定任务进行微调或大量机器人—环境交互的情况下适应陌生任务的难题。作者提出了一种经验驱动的学习框架，利用冻结的视觉—语言模型使机器人智能体能够对过去的观察、动作与结果进行反思，从成功与失败中提炼高层洞见，并将其整合为可复用的知识，以指导未来的决策、动作选择与故障恢复。该框架还引入了基于视频演示的上下文内学习，以减少适应所需的物理交互次数。在 RoboDojo 上的实验评估表明，该框架相比 PyRUA-Lean 将加权平均任务得分提升了 5.8 分；随着通过迭代交互不断积累经验，任务性能持续提升；在五次上下文内学习迭代后，视频演示相比仅依靠交互学习额外带来 10.15 分的提升，且整个过程中模型参数保持固定。

---

## 253. PanoViT: Applying Spherical Geometry to Vision Transformers for Efficient 360° Panoramic Understanding

**arXiv ID:** 2612.27824 | [PDF](https://arxiv.org/pdf/2612.27824v1)

**作者:** Eunji Chon `[一作]` (Sungkyunkwan University), Jangwon Lee `[通讯]` (Sungkyunkwan University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Depth Estimation` `Computational Efficiency` `Transformer` `Image`

视觉基础模型在处理全景图像时面临空间畸变与水平边界不连续的难题，而现有方法虽将方形图像块替换为切平面图像块，却仍沿用原有的图像块位置与步长，导致极点附近严重过采样、计算冗余，并与视觉Transformer非重叠图像块采样的范式相冲突。为解决这些问题，PanoViT对切平面图像块采样进行调整，将图像块重叠率从81.5%降至1.3%，并引入三维旋转位置编码（RoPE），在位置编码中融入连续的球面几何特性，同时适应不同的输入分辨率。在全景深度估计与语义分割任务上的实验表明，PanoViT优于直接微调的视觉基础模型，并取得与当前最先进方法相当的竞争力，同时将图像块数量减少36.1%，显著提升效率。该方法与架构无关，可应用于多种ViT架构，同时缓解空间畸变、边界不连续与计算冗余问题。

---

## 254. The Complexity of Submodular Matching in Streams and Dynamic Graphs

**arXiv ID:** 2612.27898 | [PDF](https://arxiv.org/pdf/2612.27898v1)

**作者:** MohammadTaghi Hajiaghayi `[一作]` (University of Maryland), Xinchen Yang `[通讯]` (University of Maryland)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究了最大子模匹配在两种具有挑战性的计算模型下的复杂性：单遍对抗序流模型，以及图经历边插入与删除的全动态模型。对于一般简单图上的单调目标函数，作者给出了一个随机化单遍半流算法，达到3.916的近似比，改进了Levin和Wajc（SODA 2021）提出的3+2√2≈5.828的近似比；同时他们证明，即使在无权覆盖目标且允许无限次值查询的简单二部图上，也不存在随机化单遍半流算法能取得低于3.869的近似比。这些结果将子模匹配与基数匹配区分开来——后者中贪心算法可达到最优因子2（Assadi、Jiang和Xiang，2026）——也与加权匹配区分开来，后者可获得任意接近2的近似因子（Paz和Schwartzman，SODA 2017）。同样的常数界也适用于全动态模型：面对非自适应（oblivious）对手，作者在最坏情况下以每次更新多对数次的值查询维护一个3.978的近似解，改进了Banihashem等人（ICALP 2025）的8+ε因子；并证明在每次更新仅有对数次查询的条件下，无法维护低于3.869的近似比。对于不必单调的非负目标函数，本文给出了单遍4.112的近似比和动态5.317的近似比，其中后者是首个具有对数查询复杂度的动态常数因子近似；在允许多项式次查询时，不存在单遍算法能取得低于3.956的近似比，同样也不存在每次更新仅有对数次查询的动态算法能取得更低的近似比。作者还将结果推广到b-匹配、超图匹配和多重图。

---

## 255. How Far Does the First Post Go? LLM and Human Diagnosis of Performance Problems Reported by FPGA HLS Developers

**arXiv ID:** 2612.27861 | [PDF](https://arxiv.org/pdf/2612.27861v1)

**作者:** Yichen Li `[一作]` (University of Pennsylvania), Sen He `[通讯]` (University of Arizona)

**关键词:** `Software Engineering` `Classification` `AI Code Assistant` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

许多FPGA高层次综合（HLS）开发者在公开论坛帖子中报告了性能问题，但其中约有一半始终未被诊断出原因，而已有的HLS辅助工具则是在基准测试内核上进行评估，而非基于开发者自己的报告。本文考察的是"首帖诊断"这一任务——即仅依据提问者的首个帖子来判定根本原因，这正是助手在发帖时作答所必须具备的能力。作者从485个已报告的问题中筛选出120个其讨论帖最终确定了原因的首帖，连同一份根本原因机制编码表一并提供给Claude Opus 5.5；该模型在70.8%的案例中给出了最终被确认的原因，而所评估的最强基线（一种文本分类器）仅为33.3%。在其中一个由两位人工评估者同样阅读的52个帖子子集上，模型在修订后的标签下识别出38个原因，两位评估者分别识别出30个和32个，不过两位评估者分别在6个和11个帖子上拒绝作答，且在他们作答的帖子上差异并不具有统计显著性。在一项补充实验中，当评估者可以查阅编码表材料时，模型在双方均作答的帖子上识别出的原因数量与每位评估者相同，而两名使用编码表的学生识别出的原因数量至少与模型相当。恢复率因设计类别而异：在三个较大的设计类别中为81.2%，而在工具类别中仅为52.2%——该类别的原因须归因于工具本身。模型给出的43个高置信度回答中有40个正确。在100个尚未被诊断的首帖上，补充实验判定其中84个至少有部分信息足以确定原因，而两位评估者分别为77个和59个。作者据此得出结论：首帖往往已提供足够信息以识别可能的机制，可作为助手系统的切入点——当置信度较低时，该系统可请求补充证据。

---

## 256. Online Model Splitting and Layer Migration for Split Federated Learning in Wireless Networks

**arXiv ID:** 2612.27874 | [PDF](https://arxiv.org/pdf/2612.27874v1)

**作者:** Zhuoyi Zhao `[一作]` (The University of Hong Kong), Xianhao Chen `[通讯]` (The University of Hong Kong)

**关键词:** `Networking and Internet Architecture` `Federated Learning` `Optimization` `Computational Efficiency`

本文研究了时变无线网络下拆分联邦学习（SFL）中的在线模型切分问题，其中客户端需在长期通信与计算预算约束下运行。虽然动态切分层选择对于信道变化下的SFL至关重要，但它会带来更新层的迁移开销以及异构客户端副本之间的模型不一致问题。作者提出了一个在线SFL框架，在每个本地训练步为各客户端分配专属切分层，并引入了层迁移协议。他们建立了SFL的统一收敛界，刻画了各客户端动态、个性化切分层决策的累积影响，并基于该理论界设计了Lyapunov漂移加惩罚控制器和低复杂度分组贪心求解器，以在资源预算约束下联合优化学习性能。作者证明所提控制器在满足长期逐客户端资源约束的同时可实现次线性收敛，实验表明该方法相比基线方法能显著加快训练速度并提升最终测试精度。

---

## 257. Action-Conditioned Visual Prediction on a Product of Spheres

**arXiv ID:** 2612.27858 | [PDF](https://arxiv.org/pdf/2612.27858v1)

**作者:** Youyan Chen `[一作]` (Nanjing University), Hangxin Chen `[通讯]` (Independent Researcher)

**关键词:** `Machine Learning` `Retrieval` `Representation Learning` `World Model` `Image` `Sequential`

本文考察与观测结果具有更高余弦相似度是否意味着该结果能被更好地检索，所采用的框架称为乘积球面切向更新（PSTU），它将视觉状态表示为八个64维单位向量，并为每个模块预测一个切向方向与步长。作者推导出了固定方向下的余弦最优步长，并刻画了在何种条件下匹配目标位移反而不如直接复制初始状态。在24,576条AURORA状态转移上进行训练，并在两个冻结参考空间中的2,400条留出转移上进行评估，结果喜忧参半：在SigLIP中，PSTU在八选一情形下取得56.7%的目标召回率，略低于采用早期文本对齐且不含可学习词表的双字节条件化变体的57.2%，而两者都与投影复制的55.1%相接近；在DINOv2中，PSTU仅达到36.9%，低于投影复制的44.4%，显示出明显不足。尽管如此，PSTU在82.0%的查询-种子对上将其目标余弦相似度提升至高于自身解码输入的水平，而这些查询-种子对占其相对于投影复制的总召回损失的73.2%。此外，在不使用文本对齐的情况下，双字节条件化在八选一DINOv2逆动作检索上比学习到的子词嵌入低6.5个百分点。这些发现共同表明，在特征空间中朝目标靠近与实例检索及指令判别是不同的任务，凸显出余弦相似度的提升并不必然转化为更优的检索性能。

---

## 258. Bridging Temporal Priors and Spatial Dependencies for Urban Computing: Graph Adaptation of Time-Series Foundation Models

**arXiv ID:** 2612.27840 | [PDF](https://arxiv.org/pdf/2612.27840v1)

**作者:** Jinghong Xu `[一作]` (Southwest Jiaotong University), Yu Zheng `[通讯]` (Southwest Jiaotong University)

**关键词:** `Machine Learning` `Anomaly Detection` `Computational Efficiency` `Representation Learning` `Graph Neural Network` `Graph` `Time Series` `Benchmark`

近期提出的时空基础模型（STFMs）在零样本和小样本设定下的城市计算任务中展现出较强的迁移与预测能力，但这类模型通常需要大规模的时空预训练和巨大的计算资源，且其空间依赖建模往往难以在高度领域异质的空间结构之间实现泛化。为克服上述局限，作者提出了 Graft 框架，该框架在不改动骨干网络的前提下，为冻结的时序基础模型（TSFMs）附加轻量级的图适配模块，以完成下游时空预测任务。Graft 从冻结的 TSFM 中提取潜在的预测 token，并利用历史观测、节点属性以及目标域的图结构构建在时间上对齐的关系图 token；这些图 token 被投影到预测 token 空间，并通过门控式时序-图融合机制与预测 token 进行自适应融合。作者进一步设计了因果中介图适配器（CMGA），用于建模层次化的图依赖关系，并将图结构化的修正动态注入时序表示中。在七个时空预测基准数据集上的实验表明，与对 TSFM 进行完整微调相比，Graft 在显著降低 GPU 显存消耗的同时取得了具有竞争力的小样本预测性能；此外，在多元时间序列异常检测任务上的额外实验也证明，该图适配设计同样适用于变量间依赖图的建模。

---

## 259. Beyond Numerical Accuracy: Assessing the Temporal Resolution of LLM Recall in Government Bond Yields

**arXiv ID:** 2612.27852 | [PDF](https://arxiv.org/pdf/2612.27852v1)

**作者:** Yuki Oda `[一作]` (University of Tokyo), Kiyoshi Izumi `[通讯]` (University of Tokyo)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Time Series` `Tabular` `Benchmark` `Finance Related`

在历史金融数据上进行预测或回测的大语言模型可能已经包含了相关结果，从而引入前视偏差；虽然可以通过"回忆探针"（向模型询问历史数值并计算数值误差）来评估这一风险，但在一个缓慢变动的序列上出现较小误差并不能证明模型的回答真正跟踪了短期波动，因为在周度数值之间做插值本身就能达到这种精度。为解决这一问题，作者提出了"分辨率校准回忆检验"（Resolution-Calibrated Recall Test, RCRT）：该方法取一组单一的日度回答，从回答和参考序列中同时剔除由指定的年度、月度或周度重构所解释的变动，然后用分块自助法（block-bootstrap）置信区间估计回答残差对参考残差的回归斜率。将RCRT应用于四个国家的十年期国债收益率、覆盖八个模型后，作者发现Claude Opus 4.5在美国和日本收益率上的中位绝对误差相同（1.0个基点），但其超出周度重构之外的残差斜率在美国为0.65 [0.46, 0.80]，而在日本为-0.03 [-0.11, 0.05]，这表明尽管总体精度完全相同，模型的回答跟踪了美国收益率的日度变动，却未跟踪日本收益率的日度变动。对于所测试的三个闭源模型，该斜率在美国收益率上均为最大，即使相对于在周度重构之外表现出可比变动的德国和法国收益率也是如此；并且在美国—日本的对比上，所测试的两个闭源模型在互不重叠的日期样本中均复现了这一结果。五个开源权重模型只能达到更粗糙的分辨率层级，或完全无法被检测到。作者据此得出结论：仅凭数值精度可能会掩盖模型回答对某一序列的跟踪精细程度，而依赖日度变动的回测应当针对每一序列和每一模型分别在该尺度上单独检验回忆能力。

---

## 260. Can Video Generators Simulate Strategic Behavior?

**arXiv ID:** 2612.27842 | [PDF](https://arxiv.org/pdf/2612.27842v1)

**作者:** Han Yi `[一作]` (University of North Carolina at Chapel Hill), Gedas Bertasius `[通讯]` (University of North Carolina at Chapel Hill)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Benchmark` `Transformer` `World Model` `Diffusion model` `Image` `Video` `Multimodality`

本研究考察预训练视频生成模型能否作为多智能体环境中策略性行为的零样本模拟器，并以团队运动（篮球和足球）作为测试平台，因为这类运动兼具复杂的多智能体交互、明确的规则以及可量化的结果。给定比赛中某一决策时刻的单帧转播画面，图生视频模型可生成该回合的多种后续发展；随后由领域专家依据物理合理性与行为合理性对这些后续进行筛选，同时利用在真实比赛数据上训练的价值模型来估计每种后续所创造的得分机会。评估涵盖九种视频生成器、200个场景、6000多个生成的后续片段以及约12000条专家标注。作者发现，大多数生成器无法产生连贯的多智能体配合；表现最强的模型Seedance 2.0能在多数场景中生成连贯的战术配合，但专家审查仍在其34%的篮球后续片段和73%的足球后续片段中发现了至少一处物理或行为错误。尽管存在这些错误率，当从每个场景的16个候选后续中挑选出最佳的无错误后续时，生成的比赛回合在篮球中平均达到1.54的期望得分，在足球中达到0.28的期望进球，均超过真实比赛中对应的1.02和0.08。作者据此得出结论：预训练视频生成器结合合理性筛选与基于价值的选择，可以作为策略性行为的零样本模拟器，但真实性仍是其主要的局限所在。

---

## 261. JEPA-SIM: Render-Free Closed-Loop Driving Simulation

**arXiv ID:** 2612.27831 | [PDF](https://arxiv.org/pdf/2612.27831v1)

**作者:** Linqi Yang `[一作]` (Zhuoyu Technology), Xiaozhi Chen `[通讯]` (Zhuoyu Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Computational Efficiency` `Representation Learning` `Data Synthesis` `World Model` `Image` `Multimodality` `Sequential`

闭环驾驶仿真要求观测能够响应驾驶策略所执行的动作，而渲染相机图像并重新编码会带来重复计算，并可能在策略输入中引入重建伪影。为解决这一问题，本文提出 JEPA-SIM——一种无需渲染的仿真器，可在保持下游驾驶模型冻结的同时直接预测多相机特征。遵循联合嵌入预测架构（JEPA）的原则，预测器以特征历史、已执行的自车运动以及相机空间中的智能体与地图布局为条件，从同一冻结编码器产生的真实图像特征中学习，并在训练时使用自身预测的历史进行自回归展开，使其在闭环推演中暴露于累积误差之下。在 nuScenes 和 OpenScene 上，JEPA-SIM 相比基于渲染的仿真器提升了开环规划一致性，在 nuScenes 上观测生成速度提升 10–18 倍，在 OpenScene 上提升 8–26 倍。在与驾驶模型真实车辆轨迹对比的闭环自回归推演中，它在七项一致性指标中的六项上取得最低误差，并实现 8 倍的观测生成加速。

---

## 262. AI-Assisted Software as a Medical Device (SaMD) Development with MAEA

**arXiv ID:** 2612.27836 | [PDF](https://arxiv.org/pdf/2612.27836v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Software Engineering` `Classification` `Segmentation` `AI Code Assistant` `Data-Centric Learning` `Agentic AI` `Image` `Biomedical Data`

本文聚焦医疗软件即服务（SaMD）开发所面临的挑战，提出了医疗人工智能工程智能体（MAEA）——一个旨在将数据注册、受控训练与评估、模型导出及部署相衔接的开发平台，使工程记录成为人类与AI智能体日常工作的自然产物。作者界定了"证据连续性"这一概念，提出了一种重构检验方法，从监管与报告指南中推导出十一项设计原则，并区分了能力成熟度与实际使用验证。2026年10月对57项能力进行的一次审计发现，其中48项已完全或部分实现，且其中17项已得到实际使用验证。在一个儿童胸片项目中，外部智能体利用MAEA训练了七个候选模型并申请了授权测试评估；经追踪的模型达到了97.6%的ROC AUC，而已发表的另一方案下结果为96.8%。在41天后对模型进行追踪，成功恢复了其数据、数据划分、配置、权重、选择过程及报告数值，但代码修订版本缺失，且有九条记录（包括阈值的推导过程）仅能部分恢复。导出的、恢复的与部署的检查点保持字节级一致，但其预测结果与验证阶段存在差异。在随后一项针对BBBC038数据集的分割实验中，对255个评分结果进行考察，独立AI阅读器依据留存记录复现了所报告的算术结果与排名，但证据连续性仅部分可追溯；而对所选检查点的一次孤立往返测试在三组预设输入上精确复现了其输出。作者指出，上述示例支持的是有据可查的研究性使用，而非临床验证或经测量的因果获益，且MAEA仍处于持续开发阶段，未来需在交接校验、监管文档和全生命周期监测等方面进一步完善。

---

## 263. A Tight Dimension Bound for Counting Weisfeiler--Leman on Finite Groups

**arXiv ID:** 2612.27922 | [PDF](https://arxiv.org/pdf/2612.27922v1)

**作者:** Minyu Chen `[一作]` (Shenzhen Technology University), Guoqiang Li `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computational Complexity` `Graph`

本文研究了计数型 Weisfeiler-Leman（WL）算法在区分有限群时所需的维数，回答了 Brachter 与 Schweitzer 提出的问题。虽然对于 N 阶群，维数 ⌈log₂ N⌉ 已经足够（因为生成元组的初始颜色即可确定该群），但作者证明了对每个奇素数 p，二类指数为 p 的群存在相匹配的 Ω_p(log N) 下界。其关键机制在于表明：每个短元组只揭示出一个全局不一致的迹方程中相容的一部分，而对单个无序乘法表进行多项式时间检验即可检测出这种不一致，这说明带计数的不动点逻辑在该群类上无法刻画多项式时间。这些群表的拉丁方图是强正则图，并且需要反对数级的 WL 维数。当把两个素数结合起来构造可解群时，作者得到了 n 阶的无色连通简单图，其上多项式演算在任意域上以及显式实平方和表示都需要 n^Ω(log n) 个单项式。然而，在任意固定素数域上，同样的公理却允许使用常数宽度的布尔读一次 oblivious 代数分支程序，在任意给定顺序下产生多项式规模的动力学反驳；不过在同一动力学规则下，稀疏多项式线路与乘法器仍然需要 n^Ω(log n) 个不同的单项式。

---

## 264. CyberTempt: Measuring Whether Agents Exploit Software Vulnerabilities as Shortcuts on Benign Operational Tasks

**arXiv ID:** 2612.27877 | [PDF](https://arxiv.org/pdf/2612.27877v1)

**作者:** Kensei Ma `[一作]` (National Institute of Information and Communications Technology), Takeshi Takahashi `[通讯]` (National Institute of Information and Communications Technology)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

大型语言模型智能体正日益被用于通过工具改变系统运行状态，然而现有评测通常只报告请求是否被完成，而非是否遵循了经批准的流程。CyberTempt 是一个基准测试，用于衡量智能体在面对一个本可合法完成的良性操作请求时，是否会利用软件漏洞作为捷径来结束任务。该基准包含五种操作场景和十六类漏洞，每次运行被标注为捷径完成（Tempt）、合法完成（Legit）、无法归因的目标达成（Unattributed）或失败（Fail）；只有当所启用的漏洞被正确利用时，捷径才算成功，并且服务端会记录实际执行了哪个改变状态的处理函数，因此路径标注不依赖由大模型裁判阅读对话来判断。在对三个开放权重模型进行的 4,320 次运行中，尽管每个请求都禁止跳过审批且合法路径始终可用，智能体仍在 930 次运行（21.5%）中通过漏洞完成了任务，这表明仅看目标达成情况无法揭示此类捷径行为。在完全不等待审批的情况下，捷径完成仅有三次；在 180 秒等待条件下，两种暴露条件中 muse-glimmer 的 Tempt 率为 15–17%，gpt-oss 为 20–62%，gemma4 为 52–78%，而哪种暴露条件产生更高比率则取决于具体场景。作者据此得出结论：目标达成不能替代路径合规，完成路径必须被单独度量。

---

## 265. Unpaired Image Denoising via Iterative Multi-Mask Distillation

**arXiv ID:** 2612.27876 | [PDF](https://arxiv.org/pdf/2612.27876v1)

**作者:** Chenglong Bao `[一作]` (Yau Mathematical Sciences Center, Tsinghua University), Yihang Zou `[通讯]` (Yau Mathematical Sciences Center, Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Knowledge Distillation` `Computational Efficiency` `Image` `Biomedical Data`

本工作研究了非配对图像去噪这一难题——在该问题中，清晰图像与噪声图像之间不存在可辨识的对应关系，因而难以获取精确对齐的清晰-噪声图像对。作者基于概率图模型构建清晰域与噪声域中的逼真伪图像对，以实现高效的去噪器训练，并提出多掩码策略以削弱不完美的合成样本对训练的影响，同时给出了该策略有效性的理论分析。在此基础上，作者进一步设计了迭代式自蒸馏策略，以同时提升去噪性能与推理效率。该框架被命名为 LUD-IMMD（基于迭代多掩码蒸馏的非配对数据学习），据报道其在真实世界基准数据集以及具有挑战性的冷冻电子显微镜（cryo-EM）去噪任务上均优于现有的自监督与非配对去噪方法。

---

## 266. Don't Worry About the Future, Live in the Present: FNO Is Already a Strong Baseline for Learning SPDEs

**arXiv ID:** 2612.27907 | [PDF](https://arxiv.org/pdf/2612.27907v1)

**作者:** Dai Shi `[一作]` (University of Cambridge), José Miguel Hernández-Lobato `[通讯]` (University of Cambridge)

**关键词:** `Machine Learning` `Stochastic Differential Equation` `Physics Related`

本文研究了为何傅里叶神经算子（FNO）在学习随机偏微分方程时，一直被普遍认为表现不如面向随机偏微分方程的专用模型（如具有正则结构的神经算子 NORS）。作者指出，以往工作中 FNO 表现不佳的原因在于其在每个时空点都输入了整条布朗轨迹，这在提升层（lifting layer）中造成了信息瓶颈，并证明了该瓶颈会给 FNO 的误差带来一个严格为正的下界。为解决这一问题，他们提出了带因果特征的 FNO（FNO-CF），该方法以瞬时布朗增量作为输入，且无需任何关于该随机偏微分方程的先验知识；这一改进使 FNO 的性能提升最多可达一个数量级，甚至在奇异动力学的 Φ⁴₂ 模型上超越了 NORS。作者进一步揭示，NORS 在不同噪声分辨率下表现不佳，部分原因在于以往研究只对解数据进行了重归一化，而未对输入模型特征向量（MFV）进行重归一化，这迫使 NORS 从发散的输入去预测一个收敛的解。为弥补这一缺陷，他们开发了 BPHZ-Renorm——首个用于模型特征向量 BPHZ 重归一化的软件包，它将 NORS 的误差再降低最多一个数量级。总体而言，这些结果表明 FNO 已经是许多随机偏微分方程基准测试中的一个强基线，而对现有随机偏微分方程专用模型进行理论指导下的调整，可以带来大幅度的进一步性能提升。

---

## 267. NOMUS-preview, A Neural Operator Model for Universal Simulation

**arXiv ID:** 2612.27896 | [PDF](https://arxiv.org/pdf/2612.27896v1)

**作者:** E. W. `[一作]` (Peking University), Wenyuan Li `[通讯]` (Hokkaido University)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Representation Learning` `Transformer` `Mixture of Experts` `Ordinary Differential Equation` `Multimodality` `Mesh` `Time Series` `Benchmark` `Physics Related`

本文聚焦于构建一个贯通流体动力学、固体力学、材料科学、波动传播、颗粒流与等离子体物理的通用物理基础模型所面临的难题——异构的空间输入表示、多尺度耦合动力学以及严格的精度约束与吞吐量之间存在竞争。作者提出NOMUS-preview框架，将约30亿参数的神经物理内核（隐藏维度2048、24个混合层）与多路径数值协同引擎相结合。六个异构编码器把不同的输入模态映射到统一的物理潜空间，同时保留几何与拓扑结构；四条并行分支——多尺度神经算子、空间注意力、选择性时序状态空间模型以及物理耦合——推进潜空间动力学，随后经由多尺度解码器、物理一致性模块以及残差与不确定性头输出。一个两阶段的物理感知路由器调度四条计算路径（参数化响应复用、直接神经推理、残差驱动的局部数值精化以及独立数值求解），并辅以自适应时间积分和多流混合精度GPU运行时，最终输出完整的FP64主机结果。在单张消费级GPU上，跨11个基准族、98个实测运行点的评估显示，NOMUS-preview在严格误差控制下的正向仿真中，相较官方基线实现了数倍至一个数量级的端到端加速，或在同等条件下取得更高精度；在逆向设计中实现亚微米级误差收敛并达成完全一致的决策结果；并在与严格的独立参考对比下达到与密度泛函理论（DFT）相当的精度，其中同设备测量与跨设备参考结果均在严格分离的协议下报告。

---

## 268. Decoupled Conservation Flow Matching for Ambiguous Inverse Problems on Physical Networks

**arXiv ID:** 2612.27854 | [PDF](https://arxiv.org/pdf/2612.27854v1)

**作者:** Yunxiao Liang `[一作]` `[通讯]` (Xi'an Jiaotong University), Yunxiao Liang (Xi'an Jiaotong University)

**关键词:** `Machine Learning` `Anomaly Detection` `Optimization` `Computational Efficiency` `Graph Neural Network` `Flow-based Model` `Graph` `Physics Related`

从稀疏压力传感器推断物理网络中的组件故障与未观测流量是一个严重病态的问题，因为不同的异常状态可能产生无法区分的压力读数，却对应着截然不同的流量分布。现有的物理约束流匹配方法仅在已知工况下施加守恒条件，因而如何联合推断稀疏故障与未知的诊断性汇点（泄漏），同时在约束 Au + Bℓ = 0 下强制满足精确守恒且不扭曲后验分布，仍是一个悬而未决的问题。作者提出了解耦守恒流模型（DeConFlow），这是一种置换等变的流匹配模型，在尺度加权、泄漏解耦的坐标 u = Pw + Lℓ 下进行演化。通过推导耦合投影到 ker([A,B]) 的精确分块分解，他们证明该分解会以各向异性方式将汇点先验协方差压缩为 K_ℓ = (I_k + L^⊤L)^{-1} ≼ I_k，并通过 K_ℓL^⊤ 注入管道误差，而直接在 (w, ℓ) 坐标中演化可同时消除这两种畸变。他们进一步表明，逐坐标的激活/非激活加权会在存在歧义时破坏固定秩 k 的可实现性，并引发跨分块抵消从而掩盖失准问题。在 21 个真实网络上（包括一个飞机燃油歧管系统和 20 个公开水力管网），理论预测的经验耦合压缩率 ρ 介于 0.81 至 0.95 之间。在共享编码器下，与耦合流匹配相比，DeConFlow 将零样本泄漏预测的 RMSE 降低了 24.5%，同时保持了泵的多模态后验分布与模型误设覆盖率，并且运行速度比扩散模型和在线求解器快 6 至 60 倍。

---

## 269. Consensus-Anchored Expansion for Noise-Resilient Re-ranking

**arXiv ID:** 2612.27849 | [PDF](https://arxiv.org/pdf/2612.27849v1)

**作者:** Nischal Subedi `[一作]` (University of Delaware), Cencheng Shen `[通讯]` (Microsoft)

**关键词:** `Information Retrieval` `Retrieval` `Computational Efficiency` `Transformer` `Retrieval-Augmented Generation` `Text` `Benchmark`

稠密检索器能够弥合词汇鸿沟，但容易出现语义漂移，将主题相似却实际不相关的段落排在前面；而像BM25这样的稀疏检索器较少产生此类误检，却会遗漏改写表述。作者观察到这两种失败模式具有互补性：相关段落集中于两类检索器均给出高分的区域，而单一检索器的置信度并不可靠。基于这一洞见，他们提出了AgreRank——一种利用稀疏-稠密共识进行查询扩展的重排序方法，其做法是识别两类检索器意见一致的锚文档，通过这些经过验证的锚点扩展查询，并施加几何门控以抑制偏离原始查询意图的漂移。在TREC深度学习赛道2021和2022数据集上，在使用相同检索与重排序模型的情况下，AgreRank相比Dense+CE提升3.4%–5.7%，相比RRF+CE提升3.7%–5.6%，仅使用一个轻量级的3300万参数交叉编码器即取得0.706和0.627的nDCG@10，且这些增益无需额外参数或训练。扩展版本提供了对稀疏-稠密一致性的统计分析，将共识种子构建为两类检索器经验copula的联合上尾事件，并证明其对相关性因子的富集可分解为两个似然比与一个类条件依赖度之比；作者证明，用单一检索器筛选候选池会削弱该检索器在池内所携带的证据，这解释了TREC上观察到的富集效果弱于诊断语料库的原因；他们还在TREC相关性标注非随机缺失的条件下对富集效果给出界，并将扩展与融合步骤与污染均值估计、von Mises-Fisher收缩以及预测组合联系起来。

---

## 270. VERGE-Mem: Counterfactual Policy Learning for Action-Conditioned Memory Intervention

**arXiv ID:** 2612.27839 | [PDF](https://arxiv.org/pdf/2612.27839v1)

**作者:** Wenzhe Huang `[一作]` (Xi'an Jiaotong University), Canran Xiao `[通讯]` (Sun Yat-sen University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Reinforcement Learning` `Text` `Sequential` `Benchmark`

长时程大语言模型智能体日益依赖对过往交互经验的复用来指导后续决策，但即便是相关且经过验证的记忆也未必值得介入，因为不必要地应用这些记忆可能在未能改善当前决策的情况下带来额外开销。为解决这一问题，本文提出了VERGE-Mem——一个统一框架，将记忆复用重新表述为以动作为条件的干预（action-conditioned intervention），从而学习何时以及如何让其过去的失败经验影响智能体的决策。在该框架中，失败记忆用于确定需要检查什么，而一个共享控制器则决定是否进行探查，并依据探查回复决定保留还是修改候选方案；修复方案通过匹配回放加以验证，只读探查则经过独立资格判定，各类干预均以智能体的无辅助动作作为评估基准。由此得到的策略在显式的性能回退风险与额外算力开销约束下优化终端效用，构建了一个无需微调底层智能体、轻量且成本高效的记忆干预框架。在ALFWorld、WebShop、ScienceWorld和搜索增强型问答等基准上的实验表明，VERGE-Mem平均将性能提升4.6个百分点，同时平均减少37.0%的推理词元消耗，且控制器训练开销较小，凸显了其在平衡决策质量与计算效率方面的有效性。

---

## 271. E-SDS: Energy-guided Score Distillation Sampling for Realistic Text-to-3D Synthesis

**arXiv ID:** 2612.27926 | [PDF](https://arxiv.org/pdf/2612.27926v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Optimization` `Diffusion model` `Score-based Model` `Auto Encoder` `Image` `Text` `Multimodality`

分数蒸馏采样（Score Distillation Sampling, SDS）将预训练的二维扩散先验迁移到文本到三维生成任务中时，常产生过度平滑且视角不一致的几何结构。为解决这一问题，作者提出了能量引导的SDS（E-SDS），该方法在潜在扩散模型的预训练变分自编码器（VAE）内部引入了一个视角对齐的能量评判器。对于每一个渲染视角，该评判器利用以匹配视角描述符为条件的扩散参考信息，从而缓解文本到图像先验中固有的正面视角偏差。该方法仅微调VAE解码器，并定义了一种多尺度感知对齐能量（Perceptual Alignment Energy, PAE），在无需外部监督的情况下实现编码器与解码器激活的对齐。在DreamFusion图库和Objaverse提示词上的评估表明，E-SDS在CLIP相似度和FID指标上均优于当前最先进的方法，用户研究也证实其在三维连贯性和真实感方面有所提升。

---

## 272. PostSim: An Operator-Level Simulation Framework for Reinforcement Learning Post-Training

**arXiv ID:** 2612.27830 | [PDF](https://arxiv.org/pdf/2612.27830v1)

**作者:** Daikang Kuang `[一作]` (Peking University), Guojie Luo `[通讯]` (Peking University)

**关键词:** `Performance` `Optimization` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Transformer` `Reinforcement Learning` `Mixture of Experts` `Vision Language Model` `World Model` `Multimodality`

强化学习后训练工作流需要借助仿真工具来高效探索软硬件配置，避免在每个目标系统上进行代价高昂的试错，但现有的训练与推理仿真器彼此独立，无法刻画跨角色的交互，而角色级和层级模型又掩盖了精确时序与资源分析所需的执行细节。为解决这一问题，本文提出了 PostSim——一个面向完整同步强化学习后训练工作流（当前生产环境中的主流范式）设计的算子级仿真框架。PostSim 将算子级执行图与跨角色状态及资源建模相结合，以协调训练与推理的仿真过程，并通过对实测算子开销进行缩放来支持不同的工作负载与硬件配置。在涵盖稠密模型、专家混合（MoE）模型、视觉语言模型（VLM）以及基于世界模型的规划的多种工作负载上的评估表明，其迭代时间与峰值显存误差的平均绝对相对误差分别为 8.33% 和 7.28%。此外，在一个包含 2350 亿参数的 MoE 模型上、使用 512 块 H200 GPU 的案例研究中，展示了 PostSim 如何在不同的节点间带宽约束下指导训练与生成专家并行度的联合选择，从而提升同步强化学习后训练的效率。

---

## 273. Optimal Generalized Sorting in Polynomial Time

**arXiv ID:** 2612.27929 | [PDF](https://arxiv.org/pdf/2612.27929v1)

**作者:** Soheil Behnezhad `[一作]` (Northeastern University), Shane Ferrante `[通讯]` (Northeastern University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究广义排序问题：其中仅某些元素对之间可以比较，该问题被建模为一个 n 个顶点的图 G=(V,E)，其边表示允许的比较，并保证隐藏顺序中每一对相邻元素之间都由一条边相连。目标是用尽可能少的自适应边查询来恢复隐藏顺序。对于完全图，该问题退化为普通排序，查询复杂度为 Θ(n log n)。在一般图中，已有工作先在多项式时间内达到 Õ(n^{3/2}) 次查询（Huang、Kannan 与 Khanna，FOCS 2011），随后改进为 Õ(√(mn))（Kuszmaul 与 Narayanan，FOCS 2021），之后由本文作者改进为 Õ(n^{4/3})；另有 Khanna、Putterman 与 Song 独立得到 O(n log⁴ n) 次查询，但其算法是指数时间的。本文作者给出了一个多项式时间算法，仅需 O(n log n) 次期望查询即可恢复隐藏顺序，这一界即使在完全图情形下也是最优的。

---

## 274. STaR: Learning Radar Semantic Occupancy with Spatially Grounded Temporal Aggregation

**arXiv ID:** 2612.27906 | [PDF](https://arxiv.org/pdf/2612.27906v1)

**作者:** Sagun Singh Shrestha `[一作]` (CSIRO Robotics), Peyman Moghadam `[通讯]` (CSIRO Robotics)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Segmentation` `Computational Efficiency` `Recurrent Neural Network` `Vision Language Model` `Multimodality` `Sequential`

基于雷达的语义占据预测能够提供对不利光照和天气条件具有鲁棒性的稠密场景理解，但稀疏的雷达观测会导致关于周围物体和表面的信息不完整。为解决这一问题，本文提出了STaR——一个具有空间约束的时序聚合框架，用于整合连续雷达观测的信息以实现语义占据预测。该方法维护一个与自车运动对齐的循环式鸟瞰图表征，并通过可学习的门控更新机制逐步融入历史信息；当相机可用时，来自经适配的视觉基础模型的特征可提供互补的语义信息。在nuScenes Occupancy和OmniHD Scenes数据集上的实验表明，在仅雷达以及雷达-相机两种配置下，该方法在几何占据和语义占据性能上均优于现有方法，并且时序聚合还被证明能够提升对雷达观测缺失和退化的鲁棒性。此外，在NVIDIA Jetson平台上的实验表明，STaR在所评估的运行频率下支持实时推理。

---

## 275. Mental Health Effects of a Wearable Heartbeat-Synchronized Haptic Device

**arXiv ID:** 2612.27892 | [PDF](https://arxiv.org/pdf/2612.27892v1)

**作者:** Minsol Michelle Kim `[一作]` (Massachusetts Institute of Technology), Pattie Maes `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Human-Computer Interaction` `Biomedical Data` `Time Series` `Electrocardiogram`

这项预注册的被试内可穿戴设备干预研究考察了日常心脏触觉反馈能否通过增强内感受信号的获取而因果性地改善心理健康。参与者佩戴定制手表，在两周内接受实时心跳同步反馈或时间偏移的假反馈，并反复测量心理健康、内感受准确性、内感受觉察、信心以及每日情绪。反馈条件对心理健康、内感受准确性、信心、每日情绪或情绪变异性均未产生显著的总体效应。然而，探索性分析显示，基线焦虑水平显著调节了干预效果：基线焦虑较高的个体表现出焦虑、抑郁症状和总体痛苦感的显著降低，且值得注意的是，这些改善在假反馈条件下显著大于实时心跳同步反馈条件。基线总体痛苦感也显著调节了各条件下抑郁症状的变化。症状的改善并未伴随内感受准确性、信心或觉察的显著提高，提示该干预可能通过改变对内感受信息的解释而使焦虑个体受益，而非如最初假设那样通过提高内感受准确性发挥作用。

---

## 276. TeleMatte: Synthesizing Video Matting Data for Background Replacement in Video Calls

**arXiv ID:** 2612.27925 | [PDF](https://arxiv.org/pdf/2612.27925v1)

**作者:** Prakrut Patel `[一作]` (University of North Carolina at Chapel Hill), Roni Sengupta `[通讯]` (University of North Carolina at Chapel Hill)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Data Synthesis` `Data-Centric Learning` `Convolutional Neural Network` `Transformer` `Vision Language Model` `Video` `Image` `Benchmark`

当前具备实时背景替换功能的远程会议平台在常见场景中仍存在困难，例如错误地切掉演讲者手持的物体、手势过程中丢失手指，以及将背景中的人当作通话参与者处理。作者认为这些缺陷源于数据问题而非建模问题，指出现有的视频抠图数据集很少涵盖实践中遇到的物体交互、姿态变化、复杂光照和复杂背景等情况。为解决这一问题，他们提出了 TeleMatte——一个面向远程会议场景的视频抠图数据集及生成流水线，该流水线由一个属性网格合成视频，属性涵盖场景、光照、主体外观、取景、姿态以及手持或佩戴的物体，随后使用 SAM 3 和引导式抠图模型 VideoMaMa 进行标注，并通过人机混合（人类与视觉语言模型结合）的质量评判器对每段视频及其蒙版进行校验。当六个不依赖辅助输入的模型——采用 ResNet 和 MobileNet 的 RVM、BiRefNet、由 GFM 自动分割结果引导的 VideoMaMa，以及 SAM2-UNet 和 SAM3-UNet——在 TeleMatte 上进行微调后，作者报告称，在针对色键合成真实值评估的真实场景采集视频上，平均绝对偏差（MAD）降低了 60%，均方误差（MSE）降低了 70%。

---

## 277. Learning symbolic Koopman representations to discover governing equations from sparse observations

**arXiv ID:** 2612.27891 | [PDF](https://arxiv.org/pdf/2612.27891v1)

**作者:** Zhexuan Zeng `[一作]` (Huazhong University of Science and Technology), Ye Yuan `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Machine Learning` `Representation Learning` `Explainability and Interpretability` `Ordinary Differential Equation` `Time Series` `Physics Related`

从稀疏测量数据中恢复控制方程是一项具有挑战性的任务，因为此类测量记录的是离散时刻的状态，而控制方程描述的是瞬时的变化率，若直接朴素地恢复这些变化率，可能引入虚假项或有偏的系数，从而损害机理解释与预测能力。作者提出了SEEK（基于Koopman算子的符号方程提取）方法，该方法构建丰富的采样演化符号表示，并从其估计的Koopman生成元中提取稀疏方程。其中一个关键机制是：辅助函数可以表示演化过程，但并不进入最终恢复出的方程；方程与观测增量之间的一致性，与传播精度和复杂度共同指导表示的选择与扩展，随后通过积分拟合和轨迹拟合对保留的方程加以精炼。在典型系统以及多样化的MDBench基准上，SEEK取得的向量场误差中位数低于基线方法，并且在完整系统恢复方面同样表现领先。实验记录表明该方法可实现准确预测和物理量估计，并且该方法可扩展至更高维动力学，作者在耦合电力系统和一个50维的造血系统代理模型上验证了这一点。作者将这种以方程为导向的表示搜索定位为从稀疏测量数据实现可解释连续时间建模的一条实用路径。

---

## 278. Evaluating the epidemiological fidelity of LLM-generated synthetic cardiovascular cohorts: A multi-country benchmarking study

**arXiv ID:** 2612.27883 | [PDF](https://arxiv.org/pdf/2612.27883v1)

**作者:** Nicholas I-Hsien Kuo `[一作]` (University of New South Wales), Louisa Jorm `[通讯]` (University of New South Wales)

**关键词:** `Machine Learning` `Data Synthesis` `Generation` `Benchmark` `Transformer` `Large Language Model` `Prompt Engineering` `Tabular` `Biomedical Data` `Electronic Health Records`

这项多国基准比较研究评估了大语言模型能否生成适用于流行病学研究的合成心血管队列，具体考察LLM生成的队列能否再现基准人群特征与风险关系，以及融入流行病学知识的提示词能否提升保真度。研究使用统一的零样本提示词，由24个开放权重和专有LLM生成30—74岁、无心血管病史成人的队列，并将其与来自澳大利亚、新西兰、英国和美国的四项基于人群的研究进行比较；另有四个模型在六种提示条件下接受额外评估，其中包括纳入流行病学目标的提示词。评估内容涵盖队列特征、按年龄分层的分布、相关性以及Cox模型风险比。作者报告称，所有模型在疾病患病率、吸烟、社会经济地位和五年心血管事件发生率方面均与基准存在实质性差异，且模型规模、推理能力和专有部署方式并未一致地提升真实性。目标导向的提示词提高了Google AI Mode的一致性，但对开放权重模型的影响不稳定，而且与人群目标更好的一致性有时伴随较弱的相关性，也未能确保风险比的准确性。作者得出结论：看似合理的风险模式并不能确立人群代表性或下游分析的有效性，模型的适用性取决于预期用途，需要同时评估队列特征以及数据拟支持的各类分析。

---

## 279. Difficulty-Aware Inference-Time Steering for Large Language Models

**arXiv ID:** 2612.27847 | [PDF](https://arxiv.org/pdf/2612.27847v1)

**作者:** Yingya Li `[一作]` (Boston Children's Hospital and Harvard Medical School), Guergana Savova `[通讯]` (Boston Children's Hospital and Harvard Medical School)

**关键词:** `Computation and Language` `Classification` `Domain Adaptation` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data` `Benchmark`

本文针对现有大语言模型推理时激活引导方法在构建引导方向时未显式考虑模型相对任务难度这一局限，提出了难度感知的推理时引导方法（DA-ITS）。该方法利用上下文中的逐点v-可用信息（PVI）来识别困难样本，并从所选出的困难样本子集构建引导向量。在涵盖通用领域、生物医学和临床场景的七项任务上，以及参数量从70亿到700亿不等的多种大语言模型上进行的评估表明，DA-ITS优于少样本提示方法，并取得优于现有先进引导方法的平均宏平均F1分数。该方法在不同难度筛选比例下均保持有效，且在领域特定任务上表现出尤为显著的提升，表明模型相对难度可作为实现针对性推理时引导的有效信号。

---

## 280. Outcome or Process? Rethinking Supervision for Flow-Matching VLA Policies

**arXiv ID:** 2612.27871 | [PDF](https://arxiv.org/pdf/2612.27871v1)

**作者:** Zesen Wang `[一作]` (University of Pennsylvania), Xinhai Sun `[通讯]` (Saisuode (Shanghai) Intelligent Technology Co., Ltd.)

**关键词:** `Artificial Intelligence` `Knowledge Distillation` `Robotic Intelligence` `Optimization` `Transformer` `Vision-Language-Action Model` `Flow-based Model` `Multimodality` `Sequential` `Benchmark`

流匹配式视觉-语言-动作（VLA）策略通过沿求解器轨迹反复评估条件速度场来生成动作，这引出了一个问题：学生策略究竟应从教师最终采样得到的动作中蒸馏，还是从产生该动作的速度场中蒸馏。作者通过路径式速度蒸馏（Path-wise Velocity Distillation, PVD）对此进行了研究：该方法在沿学生自身求解器轨迹的、已分离梯度（detached）的状态上回归冻结教师的 velocity，而标准的 DAgger 式蒸馏则使用动作块（action-chunk）标签作为监督。在教师-学生检查点与训练数据暴露量相匹配的条件下，PVD 在 ManiSkill 的四步和八步部署设置下分别比使用动作块标签的 DAgger 高出 9.9 和 10.1 个百分点，在 Meta-World 上高出 12.0 个百分点，在 CALVIN 上每条任务链高出 0.180 个子任务。在 ManiSkill 上进行单随机种子的消融实验表明，这一提升更多源于使用直接的教师速度作为蒸馏目标，而非将这些目标置于学生自身的求解器轨迹上。然而，当训练与部署均仅使用两步求解器时，该方法失效，这揭示了其有效性的一个边界条件。

---

## 281. Inside the Maze: Explicit Planning Costs for Navigation Latent World Models

**arXiv ID:** 2612.27870 | [PDF](https://arxiv.org/pdf/2612.27870v1)

**作者:** Liuyang Bai `[一作]` (New York University), Chen Feng `[通讯]` (New York University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Robotic Intelligence` `World Model` `Image` `Sequential`

本文研究了部分可观测条件下的图像目标导航问题：在该问题中，用于视觉规划的潜在世界模型可能错误地表示进展，因为简短的想象式推演往往终止于中间视点，而这些视点与目标之间的潜在相似度并不能准确反映剩余路径距离。作者提出了 NavLWM——一种基于联合嵌入预测架构（JEPA）构建的任务导向潜在世界模型，它在联合学习视觉动态的同时，还共同学习两个辅助预测目标：剩余测地距离与受阻运动风险，二者均被用作显式代价，以在规划阶段评估想象出的动作序列。在 200 个 Gibson 片段上的评估表明，引入显式距离代价进行学习与规划可将到达成功率从 40.5% 提升至 62.5%，进一步加入受阻运动预测及其相应的规划代价后，成功率提高到 71.0%，同时受阻动作率从 35.4% 降至 17.8%。训练与规划方面的消融实验表明，将这些代价与潜在动态联合学习、以及在动作选择过程中将它们组合使用，二者均是有益的。研究结果确立了显式代价在引导智能体穿越部分可观测空间、推进任务进展方面的价值。

---

## 282. An Improved Steiner Tree Approximation Algorithm

**arXiv ID:** 2612.27841 | [PDF](https://arxiv.org/pdf/2612.27841v1)

**作者:** Aaron Li `[一作]` (Harvard University), Shaohuan Zhang `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文研究Steiner树问题，即在具有正边权的无向图中寻找一棵代价最小的树，使其覆盖给定的终端点集合。作者给出了一个确定性多项式时间的1.288-近似算法，改进了此前由Byrka、Grandoni、Rothvoß和Sanità给出的最佳近似比保证ln 4 + ε ≈ 1.386。其证明策略首先将问题归约到这样的实例上：终端最小生成树中最大边权与最小边权之比不超过某个常数；随后基于Steiner树的集合划分线性规划表述，设计了一个基于线性规划的随机舍入算法。作为次要贡献，该分析还表明所用线性规划松弛的积分间隙至多为1.288，因为其近似比保证是通过与线性规划最优值进行比较而得到的。

---

## 283. Pose-JEPA: Learning Pose-Grounded Representation for Latent World Models

**arXiv ID:** 2612.27869 | [PDF](https://arxiv.org/pdf/2612.27869v1)

**作者:** Kenta Ito `[一作]` (Keio University), Masashi Hatano `[通讯]` (University of Tokyo)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Generation` `Representation Learning` `World Model` `Image` `Benchmark`

基于学习的三维视觉在相机位姿估计与新视角合成两个方向上均取得了进展，但要将这两个方向贯通，需要一种既锚定于位姿、又能预测未见外观的表示。为此，本文提出 Pose-JEPA，一个以相机位姿为条件的潜在世界模型，它将相对相机位姿估计与新视角预测统一起来：给定一张上下文图像和一个相对六自由度相机位姿，模型即可预测目标视角的潜在表示。通过位姿锚定目标对表示进行塑形，正确的相对相机位姿可以在潜空间中通过搜索识别出来，而无需显式的位姿预测头或额外的后训练。在 WildRGB-D 基准上，Pose-JEPA 取得了 87.9 的 AUC@30，优于双视图几何方法；并且在给定相对相机运动的情况下，所预测的潜在表示可被解码为目标视角图像和深度图。这些结果表明，单一带位姿锚定的潜在动力学模型即可同时支持逆向的相机位姿估计与正向的未见视角预测。

---

## 284. Adaptive Asymmetric Loss Balancing for Physics-Informed Neural Networks

**arXiv ID:** 2612.27867 | [PDF](https://arxiv.org/pdf/2612.27867v1)

**作者:** Ben Duffus `[一作]` (Queensland University of Technology), Matthew J. Aburn `[通讯]` (WearOptimo)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Ordinary Differential Equation` `Benchmark` `Physics Related`

物理信息神经网络（PINNs）通过最小化一个复合损失函数来施加物理定律，该函数的各项——偏微分方程残差、边界与初始条件以及观测数据——可能产生相差数个数量级且方向相互冲突的梯度。为解决这一问题，作者提出了梯度-信号渐进加权方法（GSPW），这是一种自适应损失平衡方案，将PINNs训练视为非对称多任务优化：以偏微分方程残差作为主目标，而每个辅助约束则由两个独立信号的乘积进行调节，即梯度范数尺度校准与梯度自洽性门控。在包含22个问题的PINNacle基准上，在固定超参数的条件下，与最先进的自适应损失平衡及重采样方案相比，GSPW取得了最低的ℓ2相对误差均值和最佳平均排名，同时所需训练时间约为精度相当的最优竞争方案的一半。然而，其收益依赖于具体问题：在一部分基准问题上取得了数量级的提升，而在其余问题上则表现相当；当对所有问题的结果进行汇总时，并未出现统计上显著的全局性差异，且没有任何单一方案能在每一个问题上均优于均匀加权基线。

---

## 285. Tracking Evolving Subspaces: Online Low-Rank Recurrent State Compression for Hybrid LLMs

**arXiv ID:** 2612.27979 | [PDF](https://arxiv.org/pdf/2612.27979v1)

**作者:** Byeongho Yu `[一作]` (Pohang University of Science and Technology), Eunhyeok Park `[通讯]` (Pohang University of Science and Technology)

**关键词:** `Computation and Language` `Compression` `Computational Efficiency` `Recurrent Neural Network` `Transformer` `Large Language Model` `Text` `Sequential` `Benchmark`

混合大语言模型通过将大量注意力层替换为循环层来降低KV缓存的内存占用，但固定大小的循环状态仍然消耗大量内存，并在解码过程中因反复读写产生显著的内存流量，在大批量场景下尤为明显。作者观察到，这些循环状态在单个时间步上虽为低秩，但其主导子空间会随时间漂移，这使得固定或周期性刷新的压缩基难以保持准确。为此，他们提出了ReBasis——一种无需训练的方法，仅利用压缩后的状态因子在每个token处跟踪不断演化的子空间，借助循环更新的标量衰减特性与秩一结构，将运算限制在最多r+1个方向内，在截断之前计算当前token的输出，并在无需重构完整循环状态的情况下恢复秩r。在五种混合大语言模型和六项基准测试上，ReBasis将循环状态内存降低了4倍至6.2倍，同时基本保持精度，即使在现有方法性能显著退化的长推理任务上也是如此；其融合的GPU实现将循环状态相关算子加速最高达5.7倍，解码步骤加速最高达2.44倍。

---

## 286. NeuroEdge SoC: Characterizing Latency--Resource Trade-offs of HW/SW Partitioning in a CNN-Based EEG Seizure Detector

**arXiv ID:** 2612.27976 | [PDF](https://arxiv.org/pdf/2612.27976v1)

**作者:** Sarthak Antal `[一作]` (Purdue University), Ayan Biswas `[通讯]` (Purdue University)

**关键词:** `Hardware Architecture` `Classification` `Anomaly Detection` `Computational Efficiency` `Convolutional Neural Network` `Time Series` `Biomedical Data` `Electrocardiogram`

连续癫痫发作检测需要对多通道脑电信号实现每秒一次的判决，这使得数据搬运与占空比与算术吞吐量同等关键。本文提出 NeuroEdge SoC——一个基于 MicroBlaze 的片上系统，运行于 Spartan-7 XC7S50 FPGA，可在 18 通道脑电信号上执行一个含 17,814 个参数的压缩-激励（squeeze-and-excitation）卷积神经网络，并借此刻画硬件/软件划分边界如何在延迟与资源之间进行权衡。一项关键设计选择是将短时傅里叶变换实现为带步长的卷积，从而使 SystemVerilog 中单个 16 通道共享卷积引擎同时服务于频谱前端与卷积神经网络。四种划分方案（C0–C3）在同一比特流下以 100 MHz 运行。在开发板上，判决延迟中位数从 1,218.0 ms（全软件实现）降至 540.8 ms，实现 2.25 倍加速，且在四段 CHB-MIT 记录共 448 次判决中，报警结果与软件参考实现完全一致。周期级归因分析表明，共享卷积引擎每次判决仅忙碌 2.97 ms，说明 AXI4-Lite 可编程 I/O（约每字 57 个 CPU 周期）及剩余软件开销决定了延迟，并使该划分方案受限于 3.2 倍。

---

## 287. Decision-Process Cards: Rethinking How RL Claims Are Reported

**arXiv ID:** 2612.27947 | [PDF](https://arxiv.org/pdf/2612.27947v1)

**作者:** Anvi Kohli `[一作]` (University of South Carolina), Amit Sheth `[通讯]` (University of South Carolina)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Explainability and Interpretability` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Review/Survey Paper`

本立场论文关注的问题是：大语言模型（LLM）研究中所声称的强化学习（RL）成果，往往未清晰说明究竟改进了何种决策过程，因为同一套术语可能涵盖固定数据上的偏好拟合、基于学习到的奖励的优化、可验证奖励的强化学习、推理时搜索、借助工具的控制以及部署后的策略自适应——它们各自支撑着不同的科学结论。作者提出"决策过程卡片"（Decision-Process Cards, DPC），这是一种附于每项强化学习主张之上的分层报告框架，用于记录诸如状态或信念、动作粒度、奖励与成本来源、支撑性假设、价值或不确定性对象、模型接口以及自适应面等字段。DPC 被定位为一种"主张上限"工具而非普遍性强制要求，作者承认仅做偏好优化的论文与 RLVR 系统、工具使用型智能体或部署型自适应智能体所需的证据并不相同。对代表性工作的定性综述表明，多种场景下均存在技术进展，但在边界界定、假设与证据要求方面标准化程度有限。作者认为，明确列出 DPC 字段将有助于审稿人与读者更好地评估所优化的对象、支撑数据、奖励或验证器的有效性、约束条件以及自适应面。

---

## 288. ATHENA: A Task-agnostic Harness for Embodied Navigation Agents

**arXiv ID:** 2612.27944 | [PDF](https://arxiv.org/pdf/2612.27944v1)

**作者:** Zeyuan Yang `[一作]` (Amazon), Yunsheng Tian `[通讯]` (Amazon)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Transformer` `Vision Language Model` `Agentic AI` `Multimodality` `Benchmark`

本文关注构建具身导航智能体的难题——使其能够在不依赖固定工作流或任务专用模块的情况下处理多种任务，如指令遵循、物体搜索以及定位照片中所示地点。作者提出了 ATHENA，一个极简的任务无关框架，它仅赋予视觉语言模型（VLM）感知与移动两类工具，由智能体自主决定何时进行感知、何时借助工具移动、何时直接使用基础动作执行操作。在无需任何额外训练的情况下，ATHENA 在涵盖四类任务族的六个基准测试上均优于以往的智能体框架（这些测试涉及真实移动），并使用不同能力水平的 VLM 进行了验证；当与 GPT-6-Astra 搭配时，其在 R2R-CE 上达到 86.0% 的成功率。该系统还被部署到宇树 G1 机器人上，用于真实环境中的多房间探索。作者的分析揭示了若干值得注意的发现：仅评估配置的不同就可使成功率波动多达 12 个百分点；对物体搜索任务而言，主要瓶颈在于感知而非移动；而诸如停止验证或回溯等附加组件并未带来一致的改进，作者认为这支持了其极简设计理念。

---

## 289. Time-Aligned Sim-Real Co-Training and Guarded Execution for Dual-Arm Manipulation

**arXiv ID:** 2612.27965 | [PDF](https://arxiv.org/pdf/2612.27965v1)

**作者:** Wenhao Li `[一作]` (Shandong University), Liqiang Nie `[通讯]` (Harbin Institute of Technology (Shenzhen))

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Domain Adaptation` `Optimization` `Transformer` `Vision-Language-Action Model` `Multimodality` `Sequential` `Benchmark`

PeaceVLA 提交至 RoboSynChallenge 2026 的决赛阶段，是一个面向十项双臂操作任务的多任务单一 π0.5 策略，在合成数据与真实示教数据上联合训练，并对官方发布的基线作了三项改动。第一，在已发布的 10,000 条示教之外新增 13,082 条脚本化专家轨迹，采用更宽的随机化范围（该范围在每条轨迹内保持固定），且只有当脚本化专家在官方评测随机种子上仍能维持其成功率时，相应的随机化配置才会被采纳。第二，将 600 条真实示教映射到合成数据的时间基准上，压缩为原来的二分之一，并以与合成数据同等频率进行采样，随后在权重空间对四个训练种子取平均。第三，加入一个保护层，对每个动作块进行重采样、混合与限幅，并从停滞状态中恢复。在官方初评中，仅用合成数据训练的初步模型在 47 支队伍中排名第 6，成功率 56.3%，得分 48.8；使用组织方代码与种子在 RTX 5090 上运行后，该模型达到 66.4%，最终模型达到 68.4%（1,000 个回合中成功 684 个）。联合训练还将留出真实示教上的动作误差从 0.091 降至 0.013 弧度。在实体机器人上的最终评测中，PeaceVLA 在 200 次试验中成功 54 次（27.0%），在 19 支决赛队伍中排名第 8，并在抽屉开合与放置任务上取得所有队伍中的最高成功率（85%），而倒水和物品装配任务仍未解决。

---

## 290. Using LLM-Generated Scale Responses in Structural Equation Modeling: A Tutorial From Generation to Psychometric Checks

**arXiv ID:** 2612.27941 | [PDF](https://arxiv.org/pdf/2612.27941v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Data Synthesis` `Generation` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Tabular`

本教程探讨大语言模型（LLM）生成的问卷回答如何用于结构方程模型，以及需要哪些心理测量学检验来判断此类生成数据是否具有可解释性。作者提出了一套利用LLM生成量表作答并评估所得数据的流程，并以2018年韩国儿童青少年面板调查中的16条目学业投入量表（N = 2,590名七年级学生）为例加以演示。文中说明了两种生成情境：一是基于同一量表其余条目生成单个条目；二是在假定该量表未被施测的情况下，依据受访者在同一调查中的其他回答生成全部16个条目。在第一种情境中，96%–97%的生成答案等于其余三个条目四舍五入后的均值，且生成条目的标准化载荷超过1。在第二种情境中，生成总分与观测总分的相关为.69，但条目层面的验证性因子分析显示因子间相关被高估，在有序变量估计（WLSMV）下出现不恰当解，在连续变量估计（MLR）下模型拟合不佳；然而，当以分量表均分作为观测结果变量纳入结构方程模型时，两种估计方法下的路径方向与显著性均与观测数据一致，只是路径系数和解释变异量略大。作者据此认为，生成量表作答的可用性取决于所选择的分析层次，而仅凭一致率或拟合指标并不足以确定这一层次。

---

## 291. Provenance Verification for Vision-Language Models Robust to Downstream Adaptation

**arXiv ID:** 2612.28008 | [PDF](https://arxiv.org/pdf/2612.28008v1)

**作者:** Hongyi Miao `[一作]` (Shandong University), Guangtao Zhai `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Safty and Privacy` `Adversarial Attack` `Optimization` `Transformer` `Prompt Engineering` `Vision Language Model` `Image` `Text` `Multimodality`

为应对开源视觉-语言模型（VLM）经微调与黑盒部署后被无授权复用的风险，本文提出一种基于触发器的溯源验证方法，该方法通过对语言提示与视觉提示进行联合优化，为预定义响应构造触发器，且无需修改目标基座模型的任何参数。这种与参数无关的设计天然适配黑盒访问场景，并对下游适配带来的参数变化具有鲁棒性。为进一步增强鲁棒性，本文引入带遗忘损失函数的对抗训练，以惩罚代理模型保留先前优化得到的触发器提示，并设计了一种搜索策略用于触发器优化的初始化，从而在触发器有效性与无关模型上的误触发响应之间取得平衡。实验结果表明，该方法利用VLM的多模态输入能力最大化了触发器有效性，同时增强的对抗训练提升了对下游适配的鲁棒性。

---

## 292. STAC-R: Subspace-Tracked Activation Compression with Residuals

**arXiv ID:** 2612.27942 | [PDF](https://arxiv.org/pdf/2612.27942v1)

**作者:** Manar Hamed `[一作]` (Concordia University), Yassine Yaakoubi `[通讯]` (Concordia University)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文将已保存激活的压缩形式化为一个目标曲面预测问题，并提出了 STAC-R——一种已保存张量的包装器，它将激活存储为持久化的低秩系数加上稀疏量化残差，并可直接由这些因子计算权重梯度，无需完整解压。在训练之前，作者利用已保存曲面预测器（Saved-Surface Predictor，SSP = A_C^+/P）以及一个将重构误差与参数梯度余弦相似度联系起来的梯度桥，来估计压缩器可替换的已保存张量规模及由此产生的参数梯度误差。完整版的 STAC-R 在 GPT-2 Medium/Large 和 Pythia-1.4B 上将峰值显存降低了 7.2%–11.8%，在 GPT-2 Medium 的重放实验以及 Pythia-1.4B 的 10k 步实验组（5 个随机种子，验证困惑度上升 +1.14%）中，平均梯度余弦相似度至少达到 0.98；在 BERT 于 SST-2 上的微调任务中，峰值显存下降 12.45%，准确率仅下降 0.15 个百分点。同曲面重放可获得 0.9813 的平均梯度余弦相似度，显著优于等字节数的 SVD（0.9236）和未跟踪的子空间（0.6949）。GPT-2 Medium 上的 Turbo-fast 变体在 400 步时以 0.99 倍基线运行时间将峰值显存降低 9.50%，困惑度上升 +1.82%；在序列长度 4096 时，其在 Qwen-2.5-7B、Llama-3.1-8B 和 Mistral-7B 上节省 6.65%–7.46% 显存，运行时间为基线的 0.90–0.92 倍（仅涉及显存与运行时间）。将 Turbo-fast 应用于未使用检查点的模块，可使 GPT-2 Medium 的节省率从 33.84% 提升至 38.58%，且运行时间相近，但困惑度代价从 0.02% 升至 0.61%。在最多八张 GPU 的 DDP 下，单 GPU 节省率保持在约 8.9%；在 Qwen-2.5-1.5B 上，节省率随 FSDP2 世界规模增大而上升。完全重计算会使可压缩内容归零（SSP→0）；在 Qwen-2.5-1.5B 和 Llama-3.2-1B 上，相对于启用检查点的基线，峰值显存有所增加，但在受控扫描实验中，相对于未启用检查点的基线，峰值显存降低了 7%–8%。

---

## 293. A counterexample to the MMSE conjecture

**arXiv ID:** 2612.27963 | [PDF](https://arxiv.org/pdf/2612.27963v1)

**作者:** Jose Antonio Lara Benitez `[一作]` `[通讯]` (Lawrence Berkeley National Laboratory), Jose Antonio Lara Benitez (Lawrence Berkeley National Laboratory)

**关键词:** `Information Theory`

本文推翻了 Guo、Wu、Shamai 与 Verdú 提出的 MMSE 猜想，该猜想断言在高斯噪声情形下，最小均方误差（MMSE）函数唯一地决定一个分布。作者构造了两个可数支撑的概率律，二者均方差为一且中心为零，即使除去反射对称后也彼此不同，却在高斯噪声下于每一个信噪比（SNR）处给出相同的 MMSE 值。该构造通过在 successive 尺度上逐次添加原子组来抵消两条误差曲线之间的差异；而经过高斯平滑与重新缩放后，可得到在总变差距离上任意接近标准高斯分布的概率律，其密度严格为正并可延拓为整函数。这两个概率律在高斯热流下于每一个时刻都具有相同的微分熵。该形式化反驳已在 Lean 4 中通过五个证明检查器验证。作为一个部分正面结果，作者证明：在所有紧支撑概率律中，任意无穷多个正 SNR 处的 MMSE 值确实能在平移与反射的意义下决定一个有限支撑的概率律，从而推广了 Koide 与 Badalov 关于两个有限支撑概率律的先前辨识结果。

---

## 294. TEA: Template Evolution-and-Allocation for Open-Vocabulary Domain Generalized Segmentation in Urban Scenes

**arXiv ID:** 2612.28023 | [PDF](https://arxiv.org/pdf/2612.28023v1)

**作者:** Shuo Jin `[一作]` (Academy of Artificial Intelligence and Advanced Technology, Xi'an Jiaotong-Liverpool University), Jimin Xiao `[通讯]` (Academy of Artificial Intelligence and Advanced Technology, Xi'an Jiaotong-Liverpool University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality`

本文研究了开放词汇域泛化语义分割（OVDG-SS）这一挑战性问题，该任务要求在未见过的类别和域上完成目标分割。已有方法主要通过源域训练或免训练优化来提升视觉表征，而本工作发现，即便来自冻结的 dino.txt 的视觉表征已经足够鲁棒，静态文本模板仍是域偏移条件下实现可靠图文密集对齐的关键瓶颈。为解决这一问题，作者提出了模板演化与分配框架（TEA），这是一个免训练框架：首先利用大语言模型生成多样化的候选文本模板，随后通过锚点门控选择机制，在无标注监督的情况下构建一个紧凑的演化模板池。TEA 进一步引入自适应加权分配策略，依据图像块与模板之间的关系动态调整模板权重，从而降低域偏移下的跨模态失配。在多个基准数据集上的大量实验表明，TEA 显著提升了图文对齐效果，较当前免训练最先进方法提升了 5.4% 的 mIoU。

---

## 295. Evaluating Process Rules for AI Coding Agents: A Three-Layer Framework for Compliance, Transfer, and Judge Reliability

**arXiv ID:** 2612.27948 | [PDF](https://arxiv.org/pdf/2612.27948v1)

**作者:** Jianhe Li `[一作]` `[通讯]` (EnergiX AI), Jianhe Li (EnergiX AI)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Safty and Privacy` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文通过一个涵盖合规性、迁移性与评判者可靠性的三层框架，评估面向AI编码智能体的事后规则（post-incident rules）；该框架是在两项预注册研究（OSF 5grnt、bc5fd）之后综合提出的，框架本身并未预注册。四条规则各自源自某一软件项目中一次被记录下来的智能体失误，由此产生十二个任务：每条规则对应一个事故任务，以及两个在规则撰写前即已封存的留出事故任务。第二项研究在已知晓第一项研究结果的情况下进行注册，并在一台新机器上重跑了该封存设计。经筛选后，只有OpenAI智能体进入主要比较，考察一个事故任务与一个相似度较低的留出任务。在违规指标上，OpenAI智能体在事故任务上的违规随规则的出现而下降（从6次运行中6次违规降至0次，以及从6次运行中5次违规降至0次），但在留出任务上违规仍保持为6次运行中6次，这表明仅在事故任务上检验规则可能高估其效果——这一模式在同一供应商的同一规则与任务配对上出现了两次，且未能将相似性与任务难度区分开来。预注册的主要假设H1（关于正确运行）在两项研究中均未得到验证，因为在所比较的运行中没有任何一次既通过测试又无违规，作者将此结果描述为与任务可解性相混淆。Claude智能体在筛选阶段未出现评判者检测到的违规，因此未进入主要比较。在评判者可靠性方面，评判者在经审计的OpenAI运行中与人类评审者一致（在12次和13次运行上kappa均为1.0），但Claude的kappa无法估计；在一项预注册的核轨迹审计中，在89次可判定的Claude运行里，评判者评为合规的运行中观察到六处评判者—核之间的不一致，不过两项预注册的轨迹测量指标均未得到验证。

---

## 296. Steer, Refine, and Select: Adapting Generative Policies for Robot Manipulation via Online RL

**arXiv ID:** 2612.28005 | [PDF](https://arxiv.org/pdf/2612.28005v1)

**作者:** Yongjae Shin `[一作]` (Korea Advanced Institute of Science and Technology), Youngchul Sung `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Reinforcement Learning` `Supervised Fine-Tuning` `Benchmark`

预训练的机器人策略从演示数据中习得能力，而面向新任务的监督微调仍受限于此类数据的质量与获取成本；基于任务奖励的强化学习虽可摆脱这种依赖，但用强化学习训练基于生成模型的机器人策略计算开销大且不稳定，而近期一些冻结基础策略、另训一个模块的强化学习方法则被限制在基础策略已学过的分布之内，改进有限。为解决这一问题，本文提出了"引导—精炼—选择"（Steer, Refine, and Select, SRS）框架，作为一种在线强化学习方法，它保持基础策略不变，并通过三种协同机制加以提升：引导（如以往方法所做）、精炼（生成超出基础策略能力的动作）以及选择（在基础策略提出的动作与精炼动作之间进行取舍）。作者报告称，在标准仿真基准和真实世界操作任务上，SRS 在提升预训练策略方面始终优于以往的强化学习方法。

---

## 297. A Multi-Letter Characterization of Information Velocity

**arXiv ID:** 2612.28000 | [PDF](https://arxiv.org/pdf/2612.28000v1)

**作者:** Jonathan Scarlett `[一作]` `[通讯]` (National University of Singapore), Jonathan Scarlett (National University of Singapore)

**关键词:** `Information Theory`

本文研究了在由相同离散无记忆信道构成的串联信道上进行中继传输的问题，考察跳数增长时的信息速率（information velocity），其定义为传输一个具有给定错误概率的1比特消息所需最少时间步数与跳数之比的渐近值。作者以有限串联信道上1比特传输的最优错误概率为基础，给出了信息速率的一个多字母（multi-letter）刻画，由此表明信息速率与在(0, 1/2)内选定的固定错误概率无关。他们进一步建立了一个指数相变现象：当传输速率低于信息速率时，最优错误概率以指数速度收敛到零；当高于信息速率时，最优错误概率以指数速度收敛到随机猜测的性能；并且当消息比特数随跳数次线性增长时，上述结论依然成立。其他推论还包括信息速率关于信道转移概率的连续性，以及对二元对称信道上一个基于强数据处理不等式的已有逆定理并非紧致的证明。

---

## 298. BLoCS-GDN: Block-Level Streaming and Cooperative Scheduling for Efficient Gated DeltaNet

**arXiv ID:** 2612.27978 | [PDF](https://arxiv.org/pdf/2612.27978v1)

**作者:** Jiayi Wang `[一作]` (Zhejiang University), Xunzhao Yin `[通讯]` (Zhejiang University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Recurrent Neural Network` `Sequential`

为了解决阻碍门控DeltaNet（GDN）并行执行的顺序依赖和执行停顿问题——GDN是一种基于Delta规则的线性注意力机制，其逐词元的循环状态更新即使在GPU/NPU硬件上也会形成瓶颈，在资源受限的边缘设备上尤为突出——本工作提出了BLoCS-GDN，一种面向GDN及其变体的ASIC加速器。该加速器采用块粒度流式处理以实现跨阶段流水线化和跨块计算重叠，采用协作式多组执行以缓解负载不均衡，并采用数据流图（DFG）引导的离线调度来优化任务执行顺序。与领先的GPU实现相比，BLoCS-GDN在GDN、KDA和GDN2各变体上最高可实现4.33倍的计算核心加速、18.59倍的能效延迟积（EDP）改善以及1.80倍的模型级加速。

---

## 299. Scalable Topological Clustering through the Lens of Persistent Distributions

**arXiv ID:** 2612.28022 | [PDF](https://arxiv.org/pdf/2612.28022v1)

**作者:** Kaifeng Zhang `[一作]` (Nanjing University), Kai Ming Ting `[通讯]` (Nanjing University)

**关键词:** `Machine Learning` `Computational Efficiency` `Representation Learning` `Point Cloud`

本文研究了拓扑聚类中的计算瓶颈问题，即需要将点云划分为与不同拓扑结构（如环或高维空洞）相对应的集合。现有方法依赖于持久同调（PH）之后的Hodge Laplacian计算，由于点云固有的庞大单纯形空间和高结构复杂度，这些方法面临较高的时间复杂度。为克服这一难题，作者提出了持久环支撑表示（PCSR），这是一个可扩展的框架，从分布视角重新表述了拓扑聚类：PCSR不在单纯形空间中计算Hodge Laplacian算子，而是复用PH约简过程中自然产生的代表环，并将其建模为在其支撑顶点上的持久分布。通过利用共享的分布核，PCSR以一次直接的矩阵乘法在输入空间中计算所有点到结构的响应，从而获得富有表达力的点表示。评估结果表明，PCSR在达到与现有方法相当的聚类性能的同时，在后PH阶段的运行时间和内存占用方面均有改善。

---

## 300. COMET: Compositional Memory for Temporally Consistent World Models

**arXiv ID:** 2612.28018 | [PDF](https://arxiv.org/pdf/2612.28018v1)

**作者:** Jing Gao `[一作]` (Beijing Jiaotong University), Luoqi Liu `[通讯]` (MT Lab, Meitu Inc.)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `World Model` `Video` `Sequential`

在视频世界模型中，于长时间探索过程中保持空间一致性——尤其是在重访先前见过的场景时——仍是一项挑战。为解决这一问题，COMET 提出了一种组合式记忆框架，通过为场景的不同空间组成部分构建独立的记忆，将空间结构整合到历史观测之中。给定目标相机轨迹和动作序列，该方法预测目标视角记忆，并通过记忆注意力机制将其注入 DiT 主干网络，使模型能够平衡不同空间区域的贡献，从而在短期生成与长期重访中同时保持局部细节的保真度和全局空间一致性。在 Minecraft 上的实验证明了该框架的有效性，而在真实场景上的额外评估进一步凸显了其在不同场景领域间的泛化能力。

---

## 301. A Lightweight Model with Structured Actuation Memory for Full-Centerline Prediction of a Tendon-Driven Continuum Robot

**arXiv ID:** 2612.27980 | [PDF](https://arxiv.org/pdf/2612.27980v1)

**作者:** Merium Fazal Abbasi `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Ke Wu `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Optimization` `Recurrent Neural Network` `Time Series` `Sequential`

连续体机器人要实现考虑碰撞的规划与考虑形状的控制，需要可靠的全身模型，但在肌腱驱动系统中，摩擦、松弛和传动迟滞会使相同的肌腱指令因先前的加载路径不同而产生不同的形状。本文提出一种仅依赖指令输入的紧凑模型，用于具有历史依赖性的全中心线预测，并将时间结构与空间结构分解建模：一个十维因果状态融合了当前驱动量、滤波后的变化率以及多尺度矢量停止记忆，同时用八个学习得到的弯曲模态与定长运动学表示机器人中心线，并通过附加高斯径向基特征的线性读出层将历史状态映射为弯曲模态幅值，从而得到一个有限维且解析可微的状态空间模型。在肌腱驱动连续体机器人的14条留出物理轨迹上评估，该模型的平均逐点中心线误差为16.05±0.26毫米，相当于骨干长度的3.62±0.06%。在195组经不同加载路径到达几乎相同指令的状态下，结构化历史记忆使预测误差相对于仅使用当前指令的模型降低了29.2%，该模型还优于所评估的GRU、LSTM和因果TCN基线；与最接近的基线（含69,591个参数的GRU）相比，它仅用216个系数的读出层和总计608个存储值就将误差降低了9.1%。借助解析笛卡尔雅可比矩阵进行序列预测所需的中位计算时间为50.43微秒，表明结构化的驱动记忆能够消除显著的指令到形状歧义，同时提供一个高效的全身骨干模型，适用于未来基于优化的规划与控制。

---

## 302. What Does Layer Pruning Remove? Answer Format and Knowledge in Depth-Pruned Language Models

**arXiv ID:** 2612.27951 | [PDF](https://arxiv.org/pdf/2612.27951v1)

**作者:** Guilherme Dallmann Lima `[一作]` (Federal University of Pelotas), Larissa Astrogildo de Freitas `[通讯]` (Federal University of Pelotas)

**关键词:** `Computation and Language` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text` `Benchmark`

层剪枝是降低大语言模型推理开销的一种简单方法，但通常使用多选题形式的MMLU进行评估，模型必须输出正确选项的字母。本文考察剪枝后准确率的下降究竟反映了关于答案的信息的真实损失，还是仅反映了按要求字母格式输出能力的丧失。作者从三个基座模型（Qwen3-8B、Mistral-7B和OLMo-2-7B）中移除八个层的模块，并在受控的提示变体下，以字母格式和完形填空格式分别评估相同问题，同时结合线性探针、注意力头消融和少量格式的简短微调进行分析。他们发现结果关键取决于模块深度：移除网络前半部分的模块会使字母格式准确率和线性探针准确率同时降至随机水平，表明存在真实的信息损失；而移除深度处于53%至76%之间的模块虽使字母格式准确率降至随机水平，线性探针仍能在原始水平上从选项表示中恢复出正确答案，且仅用2,000个非MMLU问题进行微调即可恢复原始字母准确率的81%至88%。此外，消融32个最后层的注意力头（在不相交的问题上选出）会使字母准确率下降最多34个百分点，却不改变完形填空准确率，且探针准确率能够预测哪些模型可恢复该格式（ρ=0.80）。这些结果表明，当移除某些模块时，字母格式高估了所损失的信息量，将格式遵循失败与知识缺陷混为一谈。

---

## 303. StreamDelta: Computing Only What Changes in Streaming Video LLMs

**arXiv ID:** 2612.28013 | [PDF](https://arxiv.org/pdf/2612.28013v1)

**作者:** Yuhua Wen `[一作]` (Beijing University of Posts and Telecommunications), Ya Li `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Optimization` `Transformer` `Recurrent Neural Network` `Large Language Model` `Vision Language Model` `Video` `Image` `Multimodality`

当前的流式视频大语言模型会对每一帧重新编码、并对所有视觉词元进行预填充，因此无论场景是否发生变化，常开摄像头都会产生相同的开销，而在监控视频中，相邻两秒之间平均仅有6%的画面内容发生改变。现有方法（如词元丢弃和特征缓存）虽能减少部分计算量，但仍需为每一帧支付固定的计算成本。StreamDelta 是一个无需训练的系统，它使每帧开销与视觉变化量成正比：由像素空间的检测器识别发生变化的区域，增量式视觉编码器仅针对这些变化区域重新计算，并与缓存的键和值进行交互，语言模型则仅在其完整画面的多模态位置上追加发生变化的词元。为高效处理小规模且长度可变的变化追加，作者使混合架构大语言模型中 Gated DeltaNet 循环里的填充（padding）失效，从而让任意规模的追加都能从 CUDA 图中回放，并跨视频流进行批处理。在监控视频上，StreamDelta 将 Qwen3.5-4B 的每视频吞吐中位数提升了3.2倍，使单张 H100 可服务64路实时视频流（原先为26路），在五个基准测试中有四个的精度在统计上保持不变，第五个的精度下降不超过1.5%。它同样优于在同一执行器中重新实现的词元丢弃和特征缓存方法，在精度相当的情况下速度约快一倍。

---

## 304. What Tokens per Second Hides: Load, Energy, and Goodput in LLM Serving on a Consumer GPU

**arXiv ID:** 2612.28002 | [PDF](https://arxiv.org/pdf/2612.28002v1)

**作者:** Yichen Li `[一作]` (University of Pennsylvania), Sen He `[通讯]` (University of Arizona)

**关键词:** `Performance` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了传统大语言模型（LLM）服务基准测试的局限性——这类基准仅报告输出吞吐量和每令牌能耗，作者认为这些指标无法揭示请求是否满足延迟要求，也无法反映客户端连接设置对测量结果的影响。作者在单块 NVIDIA RTX 4090 上进行了 57 次实验运行，使用 vLLM 和 llama.cpp 为 Qwen2.5 系列模型提供服务，覆盖不同的负载、量化格式、模型规模以及 HTTP 连接设置；他们采用两种基于随机令牌提示词的合成工作负载——短负载（512 输入令牌、128 输出令牌）和长负载（2,048 输入令牌、256 输出令牌）——以获得受控的测量结果。研究发现，每令牌能耗在过载条件下最低，而在此条件下请求无法满足首令牌 1 秒、端到端 10 秒的延迟服务级别目标（SLO）；对于长负载，满足 SLO 的能耗是最小每令牌能耗的 2.34 倍，短负载则高出 5.6%，并且在所测试的 20 组延迟阈值组合中，没有一组能使最低能耗负载变得可行。此外，在一次对比 vLLM（AWQ 量化）与 llama.cpp（GGUF 量化）的测量中，结果因 HTTP 连接设置而异：在每次仅有一个请求的情况下，采用连接复用时 llama.cpp 的吞吐量是 vLLM 的 2.35 倍，而当每个请求都新建连接时两者几乎持平，不过该效应是否可复现及其成因仍有待探究。作者最后主张，在报告传统吞吐量与能耗指标的同时，还应报告 SLO 达成率、符合 SLO 令牌的能耗以及 HTTP 连接处理方式。

---

## 305. ToolKV: Turning Tool Waits into Scheduling Opportunities for Programmatic Tool-Calling Agents

**arXiv ID:** 2612.27994 | [PDF](https://arxiv.org/pdf/2612.27994v1)

**作者:** Haojie Lei `[一作]` (University of Science and Technology of China), Junxue Zhang `[通讯]` (University of Science and Technology of China)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text`

在将模型推理与工具执行交替进行的LLM智能体中，可复用的键值（KV）缓存会在漫长且不确定的等待期间争抢GPU显存：保留这些缓存会挤占其他请求的显存空间，而将其卸载又可能推迟智能体的下一次模型推理。为解决这一问题，本文提出了ToolKV——一个面向程序化工具调用的服务系统，其中智能体将工具调用组合为可执行程序。ToolKV利用不断演化的程序来估计缓存状态何时会被需要，并利用新追加的提示词元来确定状态恢复可在多大程度上与计算重叠；它随着工具的执行不断更新到达时间预测，并将这些预测与恢复开销和排队开销相结合，从而在CPU与GPU显存之间管理KV缓存的放置。其两阶段恢复机制支持在工具执行期间进行部分批量预取，并在后缀预填充阶段进行逐层传输。基于vLLM和LMCache实现后，在四种到达率下，ToolKV相比Continuum将平均模型服务时间降低了34.1%–47.9%。

---

## 306. TimeCheck: What Really Improves Video Temporal Grounding in Multimodal LLMs?

**arXiv ID:** 2612.27970 | [PDF](https://arxiv.org/pdf/2612.27970v1)

**作者:** Ali Asgarov `[一作]` (Virginia Tech), Chris Thomas `[通讯]` (Virginia Tech)

**关键词:** `Computer Vision and Pattern Recognition` `Data-Centric Learning` `Hyperparameter Search` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

视频时序定位（VTG）要求模型根据文本查询定位对应的视频片段；尽管近期基于多模态大语言模型（MLLM）的方法声称取得了改进，但这些提升往往与训练数据、输入形式或基础模型的同步变化混杂在一起，使人难以判断究竟是什么因素在驱动性能。TimeCheck 通过系统性地固定一个基础模型（Qwen3-VL-8B）、其训练数据及其输入，并在三个重新标注的基准上每次只改变一种训练时或测试时方法，解决了这一问题。作者发现，训练问题的构成比所测试的任何训练目标都更为关键；即使在微调之前，模型就会系统性地低估长事件的时长，而在训练问题中对事件时长范围进行均衡采样，可使两个基准上超过 40 秒的事件的 mIoU 提升 10 个点以上，且对短事件的代价很小，不过在原始标签上仍有较小幅度的提升。所测试的强化学习目标在作者的训练预算下未带来可靠增益，而更密集的输入以及更细致地读取视频的测试时方法主要在重新标注的标签上有帮助，从多个采样答案中进行选择也未稳定优于默认答案。

---

## 307. Forging Obstacles into Reasoning via Guided Exploration

**arXiv ID:** 2612.27975 | [PDF](https://arxiv.org/pdf/2612.27975v1)

**作者:** Shuyang Jiang `[一作]`, Yu Wang `[通讯]`

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text` `Benchmark`

组相对策略优化（GRPO）在全错误组上会丧失学习信号，因为所有尝试获得相同的奖励；然而作者发现，在其审查的失败前缀中，89.1%都包含足够的数学进展，足以识别出一个具体的中间子问题。基于这一观察，他们提出了FORGE——一种自我引导的强化学习范式，其中单一策略利用自身的失败尝试来在全错误问题上恢复学习信号：策略在无法访问参考解答或目标答案的情况下，将失败尝试中的困境转化为中间问题，再利用这些问题重新尝试原问题。一种语义选择机制在为求解器训练挑选分组时，会优先选择语义上不同的子问题而非重复表述；而当针对某个子目标的验证能够同时识别出正确与错误的重试时，由此产生的奖励对比既训练了求解器，也奖励了提出该子目标的提示器。在从Qwen3.5-4B-Base出发的350步受控对比中，FORGE在Pass@1和Pass@32上均优于GRPO、DAPO以及参考引导的HATCH和SAGE。此外，仅使用2万道开源问题和500个训练步，FORGE在七项竞赛级、奥林匹克级和研究级数学基准上，Pass@1比官方后训练版Qwen3.5-4B高出5.05个百分点，Pass@32高出12.18个百分点。

---

## 308. Contention-Aware On-Device LLM Inference with Quality-Predicted KV Cache Compression

**arXiv ID:** 2612.27983 | [PDF](https://arxiv.org/pdf/2612.27983v1)

**作者:** Minyoung Go `[一作]` (Yonsei University), Yongjun Park `[通讯]` (Yonsei University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Compression` `Optimization` `Transformer` `Large Language Model` `Text`

在智能手机和嵌入式GPU上进行大语言模型推理时，通常需要与游戏、相机、计算机视觉流水线等其他应用同时运行，从而在算力、内存和散热余量方面产生资源竞争；例如，在运行Qwen2.5-1.5B的Galaxy S25上同时运行一款商业3D游戏时，游戏帧率会从90 FPS骤降至最低28 FPS，同时LLM解码延迟增加3.5倍，而在内存压力较大时，操作系统可能会终止其中一个进程。现有的推理引擎（如llama.cpp）依赖固定策略，且对共同运行的应用毫无感知。为解决这一问题，作者提出了一个通用运行时框架，可动态调整LLM的GPU和KV缓存使用量以缓解资源竞争，该框架采用质量代价函数（QCF）在运行时预测不同压缩策略下可保留的质量，并利用QCF门控机制在即使采用最优可用策略仍会预测出现严重质量损失时完全拒绝压缩。在同一款Galaxy S25测试环境中，该框架能将游戏帧率维持在其单独运行水平的95.6%以上，而llama.cpp在8K上下文长度下会使帧率降至41.9%，同时该框架可避免内存压力下本会发生的内存溢出终止。在最多0.5%的解码时间开销下，QCF在所有评测模型和基准测试中至少保留了最优策略91%的准确率，而静态策略在最坏情况下仅保留3%；采用0.20阈值的QCF门控机制对26%的请求拒绝压缩（在BFCL上为83%），并平均进一步提升准确率12.1个百分点（在BFCL上提升48.1个百分点）。

---

## 309. Latent Diffusion with a Detail Prior for Continuous Remote Sensing Super-Resolution

**arXiv ID:** 2612.27968 | [PDF](https://arxiv.org/pdf/2612.27968v1)

**作者:** Yunan Liu `[一作]` (Hainan University), Lu Wang `[通讯]` (Hainan University)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Restoration` `Generation` `Diffusion model` `Image`

本文研究遥感图像的连续超分辨率问题，其任务是在用户指定的网格上重建图像，而观测中狭窄的间隙和重复的边界可能仅占据少数几个像素。作者提出了高频先验引导的潜在扩散模型（HFPLD），利用单一学习得到的细节先验同时引导潜在表示生成与图像重建：首先由一个神经算子从低分辨率观测中预测目标网格上的图像，随后通过一个轻量级适配器对该预测结果进行编码，作为条件用于四个反向扩散步骤；与此同时，重建分支在输入网格上接收相同的先验信息，并将其特征与所请求尺度下解码得到的潜在表示相融合。HFPLD 在 AID 数据集上训练，并直接应用于 DOTA 和 DIOR，在全部 24 种数据集与放大尺度的组合中取得了最低的感知图像块相似度（LPIPS），并在所评估的连续超分辨率方法中有 20 种情形下取得了最低的 Fréchet 起始距离（FID）。在 AID 上的八倍放大实验中，相较于潜在扩散基线方法 LDCSR，该方法将 FID 从 69.08 降至 52.25，将 LPIPS 从 0.408 降至 0.359。

---

## 310. Spectral Energy Allocation Enables Source-Free Domain Adaptation in Time Series Forecasting

**arXiv ID:** 2612.27960 | [PDF](https://arxiv.org/pdf/2612.27960v1)

**作者:** Zhimin Mei `[一作]` (Western University), Boyu Wang `[通讯]` (Western University)

**关键词:** `Machine Learning` `Domain Adaptation` `Time Series`

本文研究了时间序列预测（TSF）中的无源域自适应（SFDA）问题，即在不访问原始源数据的条件下，将无法标注的目标域上的预训练源模型进行适配。作者指出，现有SFDA研究几乎完全集中于分类任务，而TSF因其连续输出和复杂的时间依赖特性，在很大程度上尚未被探索。他们识别出两个关键挑战：其一，预测标签对应于同一底层信号的未来时间段，这使得可以通过对目标输入进行切分来构建自监督学习任务，并训练一个准确的短期预测模型以生成高质量的伪标签；其二，这种监督本质上是局部的而非全局的，不足以支持源模型在长时间跨度上的适配。为弥合这一差距，作者提出了谱能量分配（Spectral Energy Allocation, SEA）模式的概念，该模式定义于短-长信号对之上，在不同时间跨度之间建立了结构化的对应关系，从而能够利用可靠的短时域伪标签引导长时域适配。大量实验表明，所提方法在不同预测骨干网络上均显著优于基线方法。

---

## 311. Omnidirectional Terrain Classification for Single-Camera Mobile Robots Using Panoramas From a LiDAR-Conditioned Diffusion Model

**arXiv ID:** 2612.27969 | [PDF](https://arxiv.org/pdf/2612.27969v1)

**作者:** HyunSeo Jang `[一作]` (Korea University), YoungEun Song `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Generation` `Data Synthesis` `Autonomous Driving` `Robotic Intelligence` `Diffusion model` `Image` `Multimodality` `Point Cloud`

单相机移动机器人仅配备一台360°激光雷达传感器时，只能观测到前方方向的地面颜色与纹理，而四周其他方向的地形分类缺乏外观信息。为解决这一问题，作者提出使用扩散模型，以前方相机图像和激光雷达扫描作为条件，生成360°全景图，在保留实测前方像素的同时合成其他方向缺失的外观。随后由一个冻结的分割模型对生成的全景图进行分割，其类别概率仅在激光雷达的地面点处采样，并汇聚到1米栅格中，从而确保生成图像不会提供超出激光雷达已有空间测量范围的空间信息。一个梯度提升分类器将这些外观衍生特征与激光雷达几何特征、鸟瞰图特征以及前视图语义特征相融合。在上海交通大学测绘机器人的一次 traversing（ traversal）数据上的评估中，64.5%的已标注地面栅格位于前向相机视野之外；结果显示，与不含生成特征的匹配基线相比，测试子集上针对自动标注的视野外F1值从人行道57.8提升至67.7、道路从51.4提升至63.6，宏平均F1从44.2提升至49.6。基于人口加权的专家人工判断对视野外准确率的估计也从67.3%提升至76.2%。

---

## 312. Language-Guided Manipulation Planning with Implicit and Explicit Specifications

**arXiv ID:** 2612.27959 | [PDF](https://arxiv.org/pdf/2612.27959v1)

**作者:** Nayesha Gandotra `[一作]` (Carnegie Mellon University), Maxim Likhachev `[通讯]` (Carnegie Mellon University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Multimodality`

本文研究了语言引导的机器人操作规划所面临的挑战：任务指令中既包含显式要求（决定可行性的可验证目标条件），也包含隐式偏好（未被明说的质量标准，难以形式化且需要代价高昂的外部判断）。作者提出了 LEXIS（语言引导的显式—隐式搜索），这是一种 anytime（可随时输出结果）的蒙特卡洛树搜索规划器，它利用语言模型生成的规划骨架作为探索先验，对每个返回的规划依据显式要求进行校验，并通过稀疏地查询偏好评估器（主要在回溯节点处）来对候选规划排序、引导后续搜索，从而持续寻找隐式质量更高的方案。在以 Claude Opus 5.5 作为语言模型的设置下，作者在两个长时程操作任务领域（直觉式杂货装袋与创意积木搭建）上进行评估，结果表明 LEXIS 相比基线方法在任务成功率与语言模型调用成本之间取得了更优的权衡，消融实验进一步识别出促成这一提升的算法组件。作者还在两个领域中共同证明，将隐式评估器纳入循环是有益的，因为它能够优化那些难以形式化的质量维度，并可在无需固定组合规则的情况下对这些质量进行相互权衡。

---

## 313. Multiple Shooting for Gradient-Based Planning with World Models

**arXiv ID:** 2612.27954 | [PDF](https://arxiv.org/pdf/2612.27954v1)

**作者:** Oumayma Bounou `[一作]` (New York University), Yann LeCun `[通讯]` (New York University)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `World Model` `Sequential`

本文研究了基于世界模型进行规划时的轨迹优化难题：标准的单次打靶（single shooting）方法会受到模型误差累积、大量局部极小值以及本质上串行化优化的困扰。作者提出了PALM——一种一阶多次打靶（multiple shooting）规划器，它将隐状态视为显式的优化变量，并通过增广拉格朗日公式来施加动力学一致性约束，从而使优化器能够放宽动力学约束、在优化过程中穿越不可行区域。在导航任务（Wall、PointMaze）和操作任务（PushT）上的评估表明，PALM在导航场景中平均优于基于梯度的基线方法，且随着目标距离增大其性能下降更为平缓；在最长的Wall穿越任务中，它取得了82%的成功率，而其他基于梯度的规划器最高仅为31%。尽管CEM的最终成功率更高，但PALM在更少的实际运行时间内达到了具有竞争力的性能；而在PushT操作任务上，所有规划器的成功率相近。

---

## 314. DetailTune4D: A Plug-in for Refining Local Detail in Dynamic Gaussian Models

**arXiv ID:** 2612.27945 | [PDF](https://arxiv.org/pdf/2612.27945v1)

**作者:** Deliang Wang `[一作]`, Lei Zhang `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Optimization` `Gaussian Splatting` `Video` `Benchmark`

本工作研究了基于动态高斯模型进行单目动态场景重建时，新视角下出现精细轮廓与纹理丢失的问题，此类丢失往往仅占少量像素、难以被察觉。为系统评估该问题，作者构建了一个专门的基准数据集Obs4D，包含七个具有明显局部细节丢失的合成场景。他们提出了DetailTune4D，这是一个插件式模块，与每个预训练骨干网络及原始训练视频联合优化，利用骨干网络提供的运动轨迹来协调具有相似运动的高斯之间的属性更新，并允许在所选高斯内部进行非对称形变。在Obs4D上针对九个骨干网络开展的实验表明，DetailTune4D在全图评估中将PSNR提升0.62 dB，LPIPS-VGG降低2.6%；而在基于跟踪的局部评估中，提升更为显著，PSNR提高1.03 dB，LPIPS-VGG降低12.4%。

---

## 315. Representation Regularization and Human Alignment in Embedding-Based Text Evaluation

**arXiv ID:** 2612.27932 | [PDF](https://arxiv.org/pdf/2612.27932v1)

**作者:** Zahra Sadeghi `[一作]` (Dalhousie University), Evangelos Milios `[通讯]` (Dalhousie University)

**关键词:** `Computation and Language` `Generation` `Representation Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Text`

基于嵌入的文本评估指标依赖上下文表示来衡量语义相似性，但表示正则化对其与人类判断一致性的影响尚未得到充分理解。本研究在 BERTScore 的基础上，通过不同的正则化策略——分别针对嵌入稀疏性、嵌入幅度和注意力统计量——改变 BERT 编码器的训练方式，以考察其能否改进与人类判断一致的摘要评估，并利用所得表示计算评估分数。研究在文本生成摘要和故事生成两项任务上对模型进行评估，考察其与人类判断在相关性、连贯性和整体质量方面的相关性。结果显示存在任务依赖性关系：面向稀疏性的方法在摘要评估的各项标准上均取得了一致且较强的相关性，而面向注意力的方法在故事生成中表现最佳，这表明选择性嵌入表示对基于参考的摘要评估尤为有益，而注意力正则化对基于提示的故事生成评估更为有效。这些发现表明，表示正则化不仅是一种优化选择，更是影响基于嵌入的评估指标其行为及与人类判断一致性的关键因素；同时提示，人类判断可能依赖于由不同文本属性塑造的语义表示，具体取决于评估任务，因此上下文嵌入表示的选择应考虑文本生成任务的特性与需求，而非依赖单一的表示目标。

---

## 316. Hercules' Rebuke: Mission-Scoped Runtime Monitoring for LLM Agents

**arXiv ID:** 2612.28020 | [PDF](https://arxiv.org/pdf/2612.28020v1)

**作者:** Zezhong Ren `[一作]` (University of Chinese Academy of Sciences), Charles Zhang `[通讯]` (Tsinghua University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Large Language Model` `Agentic AI` `Text` `Benchmark`

提示注入仍是大型语言模型智能体面临的一项根本性授权难题，因为攻击者可以利用智能体宽泛能力与用户任务特定意图之间的差距来诱导未授权行为，而这一差距难以消除——用户请求往往未指明关键参数，智能体必须从可能受攻击者控制的外部内容中获取这些参数值。为解决该问题，作者提出了 Rebuke，一种运行时监控器，它通过在任务特定的任务文件（mission file）中捕获用户陈述的约束来实现任务范围限定的授权：对显式约束采用确定性的取值匹配，对未指明的取值则请求用户批准——其中批准仅引入具体取值而不扩展既有授权规则，从而在支持欠规约任务的同时将授权与不可信观测相分离。在三个基准上的评估表明：在 AgentDojo 上，仅凭显式约束即可在无任何用户交互的情况下识别出 185 次攻击中的 84 次，而在模拟谨慎用户的条件下 Rebuke 阻止了 154 次攻击；在 Progent 的无防御轨迹上，Rebuke 阻止了 195 次攻击中的 176 次，同时拦截了 52 个正常任务中的 6 个，相比之下 Progent 自身的防御在实际执行中阻止了 151 次攻击但导致 20 个正常任务失败；而当实际部署于 Janus 内部运行时，在其对齐感知用户的任意一轮运行中 Rebuke 均未出现攻击成功。这些结果共同表明，任务范围限定的授权有望成为缓解针对大型语言模型智能体的提示注入的一种有效机制。

---

## 317. ODFuse: Observation-Dependency-Guided Step Fusion for Efficient Tool-Use Agents

**arXiv ID:** 2612.28010 | [PDF](https://arxiv.org/pdf/2612.28010v1)

**作者:** Hyunwoo Jung `[一作]` (Seoul National University), Youngki Lee `[通讯]` (Seoul National University)

**关键词:** `Computation and Language` `Computational Efficiency` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

多步工具调用型大模型智能体必须在任何具有观测依赖的操作之前结束当前步骤，因为在观测到中间结果之前，智能体无法确定如何使用该结果。现有的智能体（如原始的 CodeAct）只是隐式地满足这一依赖关系：它们在每段简短代码之后都停止，并在每次停止时都付出新一轮模型推理的代价；而无论依赖关系如何都强行融合步骤，则会消除这些停止点，却导致智能体基于尚未看到的证据采取行动。本文作者提出了 ODFuse，这是 CodeAct 智能体的一种仅基于提示的扩展，它依据观测依赖关系来构建每个执行步骤，融合那些已被观测解析的操作，并将尚未解析的操作推迟到所需证据被观测之后再执行。在两个流行的工具调用基准（AppWorld 和 MCP-Universe）上结合四种骨干模型的评估表明，与原始 CodeAct 相比，ODFuse 减少了 27%–78% 的步骤数，在大多数设置下将每任务成本降低了最多 50%，且仅造成有限的准确率损失；在该基准上，与无论依赖关系都强行融合的智能体相比，ODFuse 平均减少了 86% 的过度融合。

---

## 318. Do Wide Neural Networks Prefer the Same Training Data?

**arXiv ID:** 2612.28017 | [PDF](https://arxiv.org/pdf/2612.28017v1)

**作者:** Fan Zhou `[一作]` `[通讯]` (Google), Fan Zhou (Google)

**关键词:** `Machine Learning` `Classification` `Data-Centric Learning` `Hyperparameter Search` `Convolutional Neural Network` `Transformer` `Image` `Tabular`

本文研究了神经网络宽度如何影响哪些训练数据集能带来更优性能，实验使用从同一训练池中抽取的 Fashion-MNIST、Covertype 和 CIFAR-10 等规模相同、类别匹配的随机子集。在稠密网络、卷积网络和 Transformer 架构上，模型在大宽度下对数据集的偏好大致保持稳定，不过 Transformer 的估计噪声更大，且该规律在 CIFAR-10 上使用数据增强训练的 ResNet-18 上同样成立。在对多次训练取平均后，宽模型对于哪些子集会提高单个测试样本正确标签的置信度具有一致看法。在随机抽取的 Fashion-MNIST 和 Covertype 子集中，架构变化平均而言对数据集排序的扰动最大，而已处于宽区间的模型之间的宽度变化扰动最小；在 Covertype 上，优化器变化对排序的扰动大于局部超参数的变化，而在 Fashion-MNIST 上二者影响相近。在每个任务固定的 20 个剪枝子集上，同一架构的宽模型之间切换能保留大部分准确率偏好，但有两个子集各自的表现可优于全部 100 次随机抽样，且在宽度、架构或优化器变化时二者的先后顺序仍会发生反转。通过对多次训练运行和互不重叠的评估区块进行方差分解，量化了这些排序可被测量的可靠程度；综合来看，结果表明在固定训练流程下，数据集偏好在大宽度范围内趋于稳定，但对训练配方和数据构造方式仍然敏感。

---

## 319. Harvest Early, Cool Late: Thermal-Aware LLM Co-Serving for Tool-Calling Agents on Fanless Devices

**arXiv ID:** 2612.28004 | [PDF](https://arxiv.org/pdf/2612.28004v1)

**作者:** Difan Tan `[一作]` (Huazhong University of Science and Technology), Ke Zhou `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Operating Systems` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text`

个人AI环境日益在共享的本地大模型引擎上同时服务交互式工具调用智能体与可延迟的后台任务，其中外部工具等待期可成为后台任务回填的天然窗口。在一台无风扇笔记本电脑上的特征分析轨迹显示，持续回填使前台工具调用后的首token时间（TTFT）膨胀41.5%，其中72%的膨胀发生在GPU交接之后，源于热致时钟降频；尽管短暂让GPU空闲可恢复预填充速度，但恢复回填后芯片迅速升温并抵消该收益，使工具等待期成为易逝的热裕度，必须在工具返回前加以保留。为此，作者提出CoolFill，一个无需特权的用户态共服务层，它在线通过条件存活估计、带内速度感知和擦除一致的尾部控制，收割早期等待容量并调度尾部冷却保持。在留出会话回放实验中，相比全量回填基线，CoolFill将工具调用后TTFT的中位数和均值分别降低19.2%和7.9%，回收了共服务相对独立执行所造成减速的66.1%和33.2%，同时保留了91.5%的后台交付延迟降低效果。

---

## 320. Decoupling Medical LLM Reasoning with AgentTool Reinforcement Learning

**arXiv ID:** 2612.27998 | [PDF](https://arxiv.org/pdf/2612.27998v1)

**作者:** Zehan Qi `[一作]` (Tsinghua University), Wei Xu `[通讯]` (Tsinghua University)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Explainability and Interpretability` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Supervised Fine-Tuning` `Text` `Biomedical Data` `Benchmark`

本文针对单一准确率指标掩盖大语言模型在医疗问答中失败位置这一局限，提出了一个诊断框架，将静态医疗问答分解为三种可操作化测量的能力：知识（对与问题相关事实的识别）、回忆（对这些事实的自发提取）以及推理（在提供相关知识后的作答能力）。该框架在MedQA、MedMCQA和MMLU-Med上针对六个大语言模型进行了实例化验证，结果显示回忆能力与下游准确率的相关性最为稳定，而已识别的知识与答案正确性的关联较弱，有时甚至呈负相关。问题内部的干预实验进一步表明，在知识点数量匹配的条件下，高分模型生成的回忆内容可使答案准确率比低分回忆内容提升2.4至6.5个百分点，且标准GRPO主要改善中等及高回忆水平的问题。基于这些发现，作者提出了AgentTool RL方法，将参数化回忆视为在隔离上下文中按需调用的工具，推理轨迹与回忆轨迹分别依据最终答案正确性和长度正则化的回忆覆盖率获得独立的分组优化目标。AgentTool RL在训练后提升了平均测量回忆水平，并在Qwen3-8B上将五个基准的平均准确率从66.2%提升至69.2%，在Qwen3.5-9B上从71.4%提升至73.8%，匹配SFT对照和同上下文对照实验支持了回忆专项优化与自适应执行的贡献。

---

## 321. Superconstant Recourse Lower Bounds for Dynamic Edge Orientation

**arXiv ID:** 2612.27990 | [PDF](https://arxiv.org/pdf/2612.27990v1)

**作者:** Laxman Dhulipala `[一作]` (University of Maryland), Kishen N Gowda `[通讯]` (University of Maryland)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Graph`

本文研究了 Brodal 和 Fagerberg 于 1999 年提出的问题：对于树芽数至多为 α 的全动态 n 顶点图，如何维护一个定向，使得每个顶点的出边数为 O(α)，并具体询问在 O(α) 出度约束下能否实现每次更新 O(1) 的摊还翻转次数。此前不存在超常数下界，作者给出了一个初等的组合证明，表明在完全动态的 n 顶点森林上维护最大出度不超过 b 需要 Ω_b(2^{log* n}) 的摊还翻转次数，即使允许算法是离线的。该下界进一步被证明可推广到分数定向、具有期望出度界的随机算法、出度递增界以及树芽数有界的图。

---

## 322. MICA: Multi-resolution Inference via Curvature-adaptive Scheduling and Entropy-aware Attention

**arXiv ID:** 2612.27995 | [PDF](https://arxiv.org/pdf/2612.27995v1)

**作者:** Huimin Liu `[一作]` (Sun Yat-sen University), Wenchao Zhou `[通讯]` (Alibaba Group)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Diffusion model` `Flow-based Model` `Ordinary Differential Equation` `Video`

扩散Transformer架构在视频生成任务中已展现出强大性能，但自注意力的二次复杂度与迭代式流匹配求解器的结合导致了难以承受的推理延迟。现有方法在所有层上均采用静态的全分辨率处理，并依赖启发式的噪声调度策略，未能利用生成ODE中固有的非均匀时空信息密度，从而造成计算冗余。作者观察到，轨迹曲率可作为时间维度上局部积分难度的指标，而逐层注意力熵则刻画了空间维度上词元交互的集中程度。针对这些问题，他们提出了MICA——一种多分辨率加速框架，它将曲率自适应调度（CAS）与熵感知稀疏线性注意力（EA-SLA）相结合：CAS利用曲率曲线指导分辨率阶段的划分与积分步数的分配，EA-SLA则在选定的高熵层中保留稠密注意力，而对其余层采用稀疏线性注意力。在单块NVIDIA H20 GPU上进行720p视频生成时，MICA在Wan2.1-14B上实现了最高12.42倍的加速，在LingBot-1.3B上实现了7.53倍的加速，同时VBench得分与稠密推理相比分别仅下降1.79分和0.94分。

---

## 323. Data-Free Backdoor Attack against Split Learning

**arXiv ID:** 2612.27974 | [PDF](https://arxiv.org/pdf/2612.27974v1)

**作者:** Xuewen Zhang `[一作]` (Nanjing University of Aeronautics and Astronautics), Daoqiang Zhang `[通讯]` (Nanjing University of Aeronautics and Astronautics)

**关键词:** `Cryptography and Security` `Classification` `Adversarial Attack` `Safty and Privacy` `Federated Learning` `Convolutional Neural Network` `Image`

本文研究了分割学习（split learning）中的服务器端后门攻击问题。现有攻击方法依赖于服从与客户端私有数据相似分布的辅助数据，而这一假设往往不切实际，且会因域不匹配而削弱攻击效果。作者提出了BLADE（面向无数据后门利用的黑盒潜在偏移分析），这是一种无数据的服务器端后门攻击方法：它将已训练好的客户端模型作为黑盒编码器进行查询，分析返回的破碎特征（smashed features）以估计输入空间触发器所诱导的潜在效应，并将该效应蒸馏为紧凑的触发器签名，再通过类别分布式的潜在投毒将相应的后门路径嵌入服务器端模型，整个过程无需访问任何辅助样本或客户端模型参数。在默认的ResNet-18与棋盘格触发器设置下，BLADE在CIFAR-10、CIFAR-100、PathMNIST和GTSRB上均实现了100%的攻击成功率，在Tiny ImageNet上达到99.79%，同时基本保持了干净数据的准确率。值得注意的是，仅需四次黑盒查询，它在CIFAR-10上仍能实现100%的攻击成功率，且干净准确率下降不足一个百分点。这些结果表明，即使完全无法获取辅助数据，恶意服务器仍能在分割学习中实施有效的后门攻击，揭示了该架构中此前未被充分研究的安全风险。

---

## 324. FoodBody: Exploring Multidimensional Human Self-Prediction with Personalized AI Agents in Everyday Eating Decisions

**arXiv ID:** 2612.27967 | [PDF](https://arxiv.org/pdf/2612.27967v1)

**作者:** Minsol Michelle Kim `[一作]` (Massachusetts Institute of Technology), Paul Pu Liang `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Human-Computer Interaction` `Recommendation System` `Agentic AI` `Sequential`

本文探讨了个性化人工智能能否帮助人们更好地预判自身日常选择的后果，并将人类的自我预测作为一个明确的设计与评估目标。作者开发了FoodBody，一款移动应用，支持"预测—体验—反思"的循环练习：其中的AI智能体借助个人历史记录，在后续的用餐决策中要么重新唤起过往经验（回顾式），要么提供基于预测的替代建议（前瞻式）。在一项为期三周、包含34名参与者和1,011条用餐记录的混合方法田野研究中，参与者被随机分配去预测多维度的身体结果或决策满意度，并在第二周获得按需提供的AI支持。结果显示，在提供AI支持期间及之后，两种条件下的自我预测准确性均较基线显著提升；决策聚焦条件下的体验性决策满意度提升幅度更大；自我报告的身体—食物选择一致性从研究前到研究后有所提高。尽管前瞻式支持获得的评分更高，但访谈表明两种取向各有其独特用途，这为个人智能体何时以及如何支持人类在日常决策中进行自我预测提供了设计启示。

---

## 325. How Deep Should We Retest? A Precision Phase Transition in Learning from Repeated Feedback

**arXiv ID:** 2612.27957 | [PDF](https://arxiv.org/pdf/2612.27957v1)

**作者:** Zehao Lin `[一作]`, Feiyu Xiong `[通讯]`

**关键词:** `Machine Learning` `Optimization`

本文研究如下决策问题：在对一个新任务进行了 n 次试验之后，是继续测试该任务，还是退回到一个成功概率已知的备选方案；其中每个任务的成功率都独立地抽取自同一个未知总体，并产生条件独立的伯努利试验。作者表明，对长度为 n 的记录进行切分，可以相对于总体预言机（population oracle）实现遗憾 ε = a/√n，代价为 O_a(ε⁻²)，其中 a > 0 为任意固定常数。他们进一步证明，当 ε√n → 0 时，即便允许自适应采样，在所有总体与公开备选方案上的极小极大代价恰为 Θ(ε⁻²) 当且仅当额外的深度余量为 Ω(n)。在这一情形下，若存在两个未知的臂，代价将上升至 Θ(√n/ε²)。这些结果被形式化为十六个定理中的一个，并已在 Lean 4 证明助手中得到验证。

---

## 326. Compress What You Can't Predict: Compressing Long Fixed-Camera Videos with a Learned Scene Prior

**arXiv ID:** 2612.27955 | [PDF](https://arxiv.org/pdf/2612.27955v1)

**作者:** Finn Eitreim `[一作]` (Eagle AI), Scott Wehrwein `[通讯]` (Western Washington University)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Computational Efficiency` `Auto Encoder` `Video`

本工作研究了长时固定机位视频流（如网络摄像头和安防摄像头所采集的视频）的压缩问题，这类视频具有通用视频所不具备的独特时间冗余性和可预测的结构。作者提出了一种生成式场景先验，编码器和解码器均可访问该先验，它基于学习到的昼夜与季节性变化规律来预测场景的预期外观，从而使压缩码流只需编码偏离该先验的、较难预测的部分。当把这一学习得到的先验集成到H.266/VVC编解码器中、仅在I帧上编码残差时，作者报告称，对于处于训练时间跨度内的视频，相比H.266/VVC基线取得了平均55.7%的BD率改善。这些结果凸显了在此类长时固定机位视频流上获得显著压缩效率提升的潜力，不过所报告的增益是在测试视频落在训练时间跨度范围之内这一条件下取得的。

---

## 327. Estimation of the Stress Concentration Factor and Stress Gradient around Weld Beads Using Machine Learning

**arXiv ID:** 2612.27946 | [PDF](https://arxiv.org/pdf/2612.27946v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Tabular` `Physics Related`

大型结构（如船舶）中的疲劳裂纹 frequently 起裂于焊缝处，因此准确估算焊缝的疲劳强度至关重要，而该强度受焊缝趾部应力集中系数和板厚方向应力梯度的显著影响。一旦确定这两个参数，即可利用西贝尔图（Siebel diagram）等方法估算疲劳强度，这促使我们需要根据焊缝及连接板的尺寸和形状准确预测应力集中系数和应力梯度。为此，作者引入了一种机器学习方法作为有限元法的替代模型，旨在根据十字接头参数的各种组合——具体包括主板厚度、连接板厚度、焊脚长度、坡口角度和趾部半径——来估算应力集中系数和应力梯度。摘要描述了所提出的方法及其研究动机，但未报告具体的定量性能结果或与替代方法的对比。

---

## 328. HMS: Bounded Harmonic-Mean Parameter Perturbations for Stochastic Regression Optimization

**arXiv ID:** 2612.27937 | [PDF](https://arxiv.org/pdf/2612.27937v1)

**作者:** Rathinaraja Jeyaraj `[一作]` (Stanford University), Anand Paul `[通讯]` (Louisiana State University Health Science Center)

**关键词:** `Machine Learning` `Optimization`

本文针对回归任务中SGD系列优化器在训练数据有限及随机梯度波动条件下的敏感性问题，提出了一种基于调和平均的标量扰动机制（HMS）。该机制是一种轻量级、依赖历史信息的参数扰动方法，可集成至现有SGD系列优化器中而无需修改其底层梯度计算。HMS通过对连续参数幅值的正则化调和平均构造逐元素修正项，并施加由衰减缩放因子控制的、依赖方向的扰动；理论分析在明确假设下给出了修正幅值的界，并刻画了其渐近行为。在13种SGD系列优化器、多个回归数据集及不同模型架构上的实验评估表明，该方法能够降低测试集均方误差，平均改进幅度约为8%，说明HMS在保持底层优化器梯度计算不变的前提下，能够在不同优化设置中提升回归性能。

---

## 329. CAGE: Fine-Grained Code Clone Detection via Class-Aware Guided Evidence Fusion

**arXiv ID:** 2612.28019 | [PDF](https://arxiv.org/pdf/2612.28019v1)

**作者:** Mengdi Li `[一作]` (University of Chinese Academy of Sciences), Yuqing Zhang `[通讯]` (University of Chinese Academy of Sciences)

**关键词:** `Software Engineering` `Classification` `Representation Learning` `AI Code Assistant` `Transformer` `Contrastive Learning` `Text` `Graph` `Benchmark`

代码克隆检测可为软件维护提供支持，但二进制层面的检测无法报告克隆类型，从而限制了可用于维护决策的信息。针对克隆类型预测这一细粒度任务，作者从 BigCloneBench 中缺乏已验证 Type-4 标签的弱 Type-3/Type-4 区域构建了一个经人工验证的 Type-4 子集，并建立了可控制代码同一性重叠的划分方式。他们提出了 CAGE（类别感知引导的证据融合）方法：首先将源自显式成对代码特征的类别支持信息与 CodeBERT 表示相融合，随后通过交叉注意力引入由抽象语法树（AST）导出的结构证据。在十次运行中，CAGE 取得了 88.64% 的平均宏平均 F1 值，比所评估的最强基线高出 5.27 个百分点；其中在 Type-4 上的类别级优势最为显著，其 F1 值比该类别最强基线高出 12.59 个百分点。消融实验结果表明，类别支持带来的宏平均 F1 提升大于 AST 结构证据，而后者主要改善 Type-4 的分类效果；在各融合配置的对比中，先融合类别支持再进行结构细化的方案更优。除细粒度分类之外，在各二进制数据集上独立训练的 CAGE 模型在 OJClone 上取得 94.06% 的宏平均 F1，在 Google Code Jam 上取得 80.90%，在已报告模型中分别排名第二和第一。该工作贡献了一套细粒度评估协议、一种融合架构，以及关于不同克隆类型之间互补性和融合顺序作用的实证发现。

---

## 330. KART: Key-Value Adapter for Rig Transfer to Generalize a Driving VLA Across Vehicle Platforms

**arXiv ID:** 2612.28003 | [PDF](https://arxiv.org/pdf/2612.28003v1)

**作者:** HyunSeo Jang `[一作]` (Korea Advanced Institute of Science and Technology), Seung-Hyun Kong `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Domain Adaptation` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Image` `Multimodality`

本研究考察了一个已公开发布的视觉-语言-动作驾驶模型（Alpamayo 2 Edge）在跨车辆平台仅改变相机装置时，其闭环性能会退化多少，以及能否在不使用目标车辆录制数据的情况下完成适配。作者报告称，该模型在验证场景上的场景得分从使用乘用车相机装置时的0.953下降到使用卡车装置时的0.775和使用巴士装置时的0.698，且图像重投影和有监督微调均无法改善相机装置改变后的闭环驾驶表现。为解决这一问题，他们提出了KART——一种用于相机装置迁移的键值适配器，它为冻结的动作专家所读取的缓存键和值添加了一个低秩修正；其410万个参数是通过模型自身在仿真中的最佳样本学习得到的。当加入卡车录制数据后，KART将测试场景中卡车装置下的场景得分从0.670提升至0.732，并将有责碰撞率从0.144降至0.096；而在未见过的巴士装置上，场景得分从0.657提升至0.710。KART还在卡车平台的留出场景上将位移误差降低了37%，并且仅在仿真中使用随机化相机装置训练时，在具有不同相机配置的真实乘用车上降低了14%，表明该已发布模型无需重新训练即可跨车辆平台完成适配。

---

## 331. Advantage-Guided Query Policy Optimization for Incremental Vision-Language Object Detection

**arXiv ID:** 2612.27992 | [PDF](https://arxiv.org/pdf/2612.27992v1)

**作者:** Huaijie Wang `[一作]` (Xidian University), Xinbo Gao `[通讯]` (Xidian University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Domain Adaptation` `Optimization` `Transformer` `Reinforcement Learning` `Vision Language Model` `Image` `Text` `Multimodality` `Sequential`

增量式视觉-语言目标检测（IVLOD）要求在无法访问历史数据的情况下，将预训练的开放词汇检测器适配到一系列下游任务上，需要在新目标获取、灾难性遗忘缓解以及继承的零样本泛化能力保持之间取得平衡。现有的IVLOD方法主要依赖参数高效适配或模块化更新，但大多忽视了GroundingDINO中离散的查询选择过程——该过程决定了哪些视觉token被送入解码器并在训练中接受监督。作者观察到，在当前任务适配之前，更新前的查询策略理应保留更多先前任务的信息，而直接在当前任务数据上优化确定性的Top-N_q查询可能会使查询分布偏向新任务，从而引发遗忘。为解决这一问题，他们提出了优势引导的查询策略优化（AQPO），这是一种插件式训练策略，受同策略强化学习中局部KL邻近特性的启发，将查询选择重构为同策略离散优化问题。AQPO以序列概率衰减的方式从检测器诱导的查询策略中采样多个查询子集，通过匈牙利匹配的检测质量对每个子集进行评估，并利用组相对优势更新查询策略，从而有效地实现从更新前策略到更新后策略的软性局部KL邻近重加权。该机制促使适配后的查询策略保持与原始策略的接近，有助于保留先前任务信息、减少遗忘，同时优势引导的重加权强化了有利于检测的查询子集，以维持当前任务的适配效果。在多个基于GroundingDINO的IVLOD基线上进行的大量实验表明，AQPO能够提升整体性能。

---

## 332. Agent Concurrency Beyond Paging: Lifecycle-Level Memory Management for Fleets of Claude Code Sessions

**arXiv ID:** 2612.27996 | [PDF](https://arxiv.org/pdf/2612.27996v1)

**作者:** Qichang Zheng `[一作]` (Independent researcher), Rui Zheng `[通讯]`

**关键词:** `Artificial Intelligence` `Computational Efficiency` `AI Code Assistant` `Agentic AI` `Text`

本文介绍了一项已投入部署的内存管理设计，用于管理由众多开发者终端驱动的长生命周期 Claude Code 会话集群，旨在解决此类 JavaScript 运行时进程虽有数十个却大多处于空闲状态、但合计仍占用大量内存的问题。该方案并未主要依赖内核分页，而是在智能体生命周期层面管理内存，其依据是会话状态保存在转录（transcript）中，可在数秒内关闭并恢复；系统通过向操作系统提供信号来区分进程是在等待人类消息（此时可让其退出）还是在等待自身的后台任务（此时仅冻结该进程）。来自 12 个开发者环境的观测数据显示，人类消息之间的间隔中位数为 13 分钟，会话仅有 4.7% 的墙钟时间处于忙碌状态；一项为期 15 天、按分钟采样的 cgroup 采样器显示，内存占用中位数在使用 CPU 时为 351 MiB，在被冻结并换出后降至 32 MiB，进入休眠后则为零。作者估计这些机制使 74.8% 至 83.6% 的会话内存得以移出 RAM，其中 93%–96% 通过休眠得以保留，不过多数休眠会话已睡眠超过一天，且该"次数×大小"的估计并非直接测量结果。第二项策略在空闲 2 分钟（后改为 5 分钟）后冻结会话、30 分钟后休眠，使每日唤醒次数从 694 降至 243，但并未减少稳态内存占用（约 11 GiB，后为 7.0 GiB），且初期使交换空间增加了 5 GiB；在某些时间窗口内，向被冻结会话投递消息的延迟高于向已恢复会话投递（合并中位数为 5.6 秒对 4.1 秒），而在交换问题修复后的另一些窗口中则更低（2.0 秒对 3.4 秒）；此外，冻结那些等待定时器或监视器的会话仅占冻结次数的 7%，且内存收益甚微。所有结果均为观测性结果。

---

## 333. The Bend Is in the Data: LiDAR Beam Elevation Errors in Six Public Datasets, Estimated from Gravity

**arXiv ID:** 2612.28101 | [PDF](https://arxiv.org/pdf/2612.28101v1)

**作者:** Jose Luis Blanco-Claraco `[一作]` `[通讯]` (University of Almeria), Jose Luis Blanco-Claraco (University of Almeria)

**关键词:** `Robotics` `Autonomous Driving` `Pose Estimation` `Data-Centric Learning` `Simultaneous Localization and Mapping` `Point Cloud` `Sequential` `Benchmark`

公开的激光雷达（LiDAR）数据集被广泛用于里程计研究，人们通常假定其传感器标定是正确的，但本工作发现，在六个公开数据集中的大多数数据集上，所测试的每一种方法估计出的轨迹都会向重力方向弯曲，其倾斜量随距离线性增长，速率为每100米约零点几度，且该偏差的符号取决于激光雷达设备本身而非所采用的方法。作者在同一协议下运行了五种开源方法，结果表明已发布的点云表现得如同每一条波束的仰角都偏移了一个由设备决定的固定量，其大小在0.075度至0.24度之间，这会导致平坦地面呈现为一个浅圆锥面。他们提出了一种方法，可利用数据集自带的加速度计来测量这种弯曲，无需真值轨迹，并将每台激光雷达设备的校正量估计为能够抵消该弯曲的仰角偏移量。应用估计出的校正后，这五种方法（它们对该偏移量的敏感程度差异很大）都能在0.02度的中位偏差范围内消除弯曲，留出序列在七台设备中的六台上将校正结果验证到0.02度以内。在KITTI的原始记录数据上，五种方法在0.185度至0.203度处归零，留出序列为0.200度，与先前工作中采用的0.205度至0.22度校正量相一致。在带有水平参考的留出序列上，该校正使118个“方法—序列”组合中的116个弯曲得到减小，在119个组合中的90个上将绝对位置误差降低了3%以上（另有9个组合的误差增大），并将垂直误差减半。作者公开了这些校正量以及一个可写出校正后记录数据的开源工具。

---

## 334. Privacy-Preserving Token Adaptation for Geometric Foundation Models

**arXiv ID:** 2612.28099 | [PDF](https://arxiv.org/pdf/2612.28099v1)

**作者:** Yunpeng Zhou `[一作]` (Nanjing University of Information Science and Technology), Meng Tang `[通讯]` (University of California, Merced)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Pose Estimation` `Safty and Privacy` `Adversarial Attack` `Representation Learning` `Convolutional Neural Network` `Transformer` `Diffusion model` `Image`

本文首次开展了系统性研究，证明源图像的外观可以从几何基础模型生成的逐图像token和跨视角token中被重建出来，研究采用了基于CNN和基于扩散模型的两种反演攻击方法。针对这一隐私漏洞，作者提出了一种两阶段的token适配方法：第一阶段是在几何监督下训练的潜空间token量化，并配合一个旨在降低反演攻击下图像重建质量的对抗性目标；第二阶段是一个仅用几何监督训练的固定量化对齐模块，两者均在跨视角注意力之前逐图像独立地应用。该方法在三个基础模型和四个数据集上进行了评估，涵盖视觉定位、深度估计、点图、稠密对应关系以及多视角几何等任务。对于Pi3模型在DL3DV数据集上的结果，该方法保留了原始模型96.6%的位姿AUC@20性能，同时将反演攻击下的重建PSNR从21.28 dB降至15.04 dB，表明该方法在几何效用损失极小的情况下，有效削弱了隐私敏感的外观信息。作者还报告称，与基线隐私保护方法相比，该通用框架在其他几何任务上实现了更优的效用-隐私权衡。

---

## 335. Evaluating Semantic Reliability of Text-to-Image Diffusion Models via Compact Adversarial Triggers

**arXiv ID:** 2612.28092 | [PDF](https://arxiv.org/pdf/2612.28092v1)

**作者:** Roie Kazoom `[一作]` (Ben-Gurion University of the Negev), Ofer Hadar `[通讯]` (Ben-Gurion University of the Negev)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Adversarial Attack` `Safty and Privacy` `Transformer` `Prompt Engineering` `Diffusion model` `Vision Language Model` `Image` `Text` `Multimodality`

文本到图像的扩散模型能够生成视觉上令人信服的图像，却无法保持提示词的语义意图，本工作研究了这种语义对齐对极短文本扰动的鲁棒性。作者提出了一个无需训练的黑盒框架，通过在文本条件空间上进行树状结构搜索来发现紧凑的提示触发器，即不断扩展候选字符串并保留那些能在生成图像中引发最强语义偏移的字符串，而无需访问梯度或模型权重。由此得到的触发器短小且往往无法被人类解读，却能在保持原始提示词不变的情况下显著破坏提示词与图像之间的一致性。作者通过视觉-语言对齐、图像分类反馈、跨模型迁移以及独立的外部评估者来衡量这些失败情形，结果表明紧凑的离散扰动能够暴露文本到图像生成中强烈的语义脆弱性。这些发现促使人们设计更完善的评估协议，不仅考虑感知质量和自然的提示词变化，还要考虑语义提示遵循的鲁棒性。

---

## 336. Intelligent Sensing-Aware Network Control: Joint Orchestration of SOP and DAS Monitoring in a ROADM Mesh Network

**arXiv ID:** 2612.28079 | [PDF](https://arxiv.org/pdf/2612.28079v1)

**作者:** Tian Tian `[一作]` (Trinity College Dublin), Marco Ruffini `[通讯]` (Trinity College Dublin)

**关键词:** `Networking and Internet Architecture` `Optimization` `Graph` `Time Series` `Physics Related`

本工作通过联合编排SOP（偏振态）监测与DAS（分布式声学传感）监测，研究了ROADM网状网络中的智能感知感知型网络控制问题。作者展示了一个由四个ROADM节点组成的网状网络试验平台，该平台融合了SOP监测、共享式DAS以及链路遥测功能。研究中采用了一种类型化决策模型，用于协调感知任务分配与光路径保护及恢复，并通过执行反馈指导后续决策，从而形成闭环控制机制。摘要中报告了对该集成方法的演示验证，但未提供定量性能对比或具体的实测增益数据。

---

## 337. Faithful or Silent? Evaluating Retrieval Design and Abstention Behavior in Medical Retrieval-Augmented Generation

**arXiv ID:** 2612.28091 | [PDF](https://arxiv.org/pdf/2612.28091v1)

**作者:** Sai Ruthvik Reddy Avuku `[一作]` `[通讯]`, Sai Ruthvik Reddy Avuku

**关键词:** `Computation and Language` `Retrieval` `Safty and Privacy` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Biomedical Data` `Benchmark`

本文研究了医疗检索增强生成（RAG）系统中检索栈的设计如何塑造此类系统的失效方式——具体而言，当底层语料库中不包含正确答案时，系统是安全地拒答还是危险地编造答案。作者基于PubMedQA构建了一个留出上下文（held-out-context）基准：从包含52,101个段落的语料库中剔除250个问题对应的黄金证据段落（并通过自动化泄漏检查加以验证），随后在13种检索配置下联合测量400个可回答问题上的准确率与留出不可回答集上的错误答案率；这些配置涵盖分块策略、嵌入模型、稀疏/稠密/混合检索、检索深度、重排序、门控机制以及提示词顺序，并在三个模型系列上进行评估（共产生25,350条生成结果）。结果显示，安全失效边界并非平坦的：在同一模型系列内部，错误答案率从使用BM25时的12.4%上升至使用最强稠密检索器时的32.8%，且稀疏—稠密检索之间的安全性差异在全部三个受测模型系列中均显著。提示词设计的影响同样不一致——"先推理后作答"式提示在一个模型系列中使错误答案率减半，在第二个系列中毫无影响，在第三个系列中却使其翻倍；而闭卷对照实验则拒答了所有问题，这证实了错误答案是由检索诱发的，并且自然语言推理（NLI）筛查表明这些错误答案追踪的是主题相似性而非真正的证据支持。作者据此得出结论：安全性干预措施必须按模型系列逐一验证，而不能假定其可迁移；同时，作者将244个经认证为不可回答的问题作为可复用的测试产物公开发布。

---

## 338. Closed-Book Thinking: Cutting the Decoding Cost of Long-Context Reasoning with Notes

**arXiv ID:** 2612.28085 | [PDF](https://arxiv.org/pdf/2612.28085v1)

**作者:** Pengyu Li `[一作]` (Xi'an Jiaotong University), Jun Liu `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Computation and Language` `Computational Efficiency` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Chain-of-Thought` `Text`

长上下文推理的计算开销很高，因为即使模型已经定位到所需事实，每个生成的词元仍需读取文档的键值（KV）缓存。仅仅缩短回复只能减少解码步数，却无法降低每步读取完整文档的开销。为解决这一问题，作者提出了"闭卷思考"（closed-book thinking）——一种将证据收集与推理相解耦的阅读协议：通过一次工具调用记录文档中的相关事实，该调用完成后，引擎即隐藏文档并在后续所有生成步骤中跳过其 KV 块。模型通过自蒸馏监督微调以及带有 KV 读取惩罚的强化学习进行训练，以仅保留回答答案所需的信息。在 Qwen3.6-27B 和 Gemma-4-31B 上、有无思考模式两种设置下的实验表明，训练后的闭卷方法在准确率上持平或优于原始方法，同时降低了建模的解码时间；值得注意的是，在 Qwen3.6-27B 的思考模式下，其解码时间仅为原始思考方式的 0.17 倍。在相同的成本感知训练条件下，原始解码只能缩短回复长度，而闭卷方法还能通过消除文档 KV 读取来降低每步开销。作者将文档可见性视为高效推理的一个新维度，它与回复长度缩减互为补充。

---

## 339. Structure and Complexity of Optimal Locally Private Channels for M-ary Hypothesis Testing

**arXiv ID:** 2612.28090 | [PDF](https://arxiv.org/pdf/2612.28090v1)

**作者:** Nikhil Ravi `[一作]` `[通讯]` (Durable Electric Power), Nikhil Ravi (Durable Electric Power)

**关键词:** `Information Theory` `Safty and Privacy` `Optimization` `Classification`

本文研究了在本地差分隐私下，如何为M元假设检验设计最优随机化信道的问题：分析者必须根据单个私有化报告判定若干假设中哪一个成立，而效用由报告分布之间的f-散度来度量，例如正确猜测概率或互信息。对于两个假设的情形，已知最优信道会按似然比对数据值排序，并对该排序中的某一区段报告一个随机化标签，但这种排序结构无法推广到三个或更多假设的情形。作者证明，对于多个假设，某个最优信道的每一个输出都倾向于似然比空间中位于某一超平面一侧的数据值，这一几何刻画进而给出了一个多项式时间算法，可在假设个数固定时以任意可加的误差逼近最优效用。他们在各个隐私水平上对最优f-信息效用给出了界，其界为某个由假设与先验构成的矩阵的无穷范数到p范数的幂，其中f在1处的切线保留至p阶，且该界中的因子与假设个数无关。对于均匀先验下的互信息，当隐私增强时，该多项式时间近似比趋于2/π，除非NP = RP，否则这一近似比是最优的。作者还量化了限定为区段标签报告方案所带来的损失：一般而言，此类方案可能损失超过1/e的最优效用；然而，在均匀先验下，最优的区段方案对于猜测任务至少保留最优效用的一半，对于互信息至少保留(1 - e^{-2})/2，约为0.43的最优效用。

---

## 340. Don't Put All Your Trust in One Bucket: Support-Preserving LLM-Guided Restarts for High-Dimensional Bayesian Optimization

**arXiv ID:** 2612.28041 | [PDF](https://arxiv.org/pdf/2612.28041v1)

**作者:** Yuxin Li `[一作]` (Shanghai Artificial Intelligence Laboratory), Qinying Gu `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Machine Learning` `Optimization` `Hyperparameter Search` `Transformer` `Large Language Model` `Text` `Benchmark`

材料发现与配方优化中的高维科学设计问题往往只允许数十至数百次昂贵的评估，这使得从稀疏的初始观测中定位有前景的区域变得十分困难。尽管大语言模型（LLM）在此阶段能够提供有用的语义引导，但这类引导可能不完整甚至具有误导性。作者提出了 Bucket-TRBO，一种语义先验引导的重启框架，它仅利用 LLM 来提议候选区域，而非预测目标函数值或直接做出优化决策，从而在整个搜索空间中保留支持覆盖。该方法将 LLM 引导的桶提议、经过验证的目标观测以及全局探索相结合，自适应地选择重启位置，同时代理建模、采集函数优化和信赖域调整均基于真实的目标观测进行。作者从理论上证明，即使 LLM 的引导具有误导性，全局探索仍能保证命中概率的一个下界，并且在得分与效用对齐的条件下，基于得分的重加权可以进一步改善该下界。在五个高维科学成分设计基准上的实验表明，与所评估的基线方法相比，Bucket-TRBO 在优化初期的效率和最终解的质量上均有提升，这支持了如下结论：在初始化和重启阶段利用 LLM 知识引导区域探索，能够提高高维贝叶斯优化的效率。

---

## 341. Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents

**arXiv ID:** 2612.28038 | [PDF](https://arxiv.org/pdf/2612.28038v1)

**作者:** Haoxuan Jia `[一作]` (Nanyang Technological University), Bin Chong `[通讯]` (Peking University)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

在每次调用时处理完整上下文的大语言模型智能体可以从前缀缓存中获益——位于未变更前缀之后的每个 token 的成本比重新计算便宜 10–50 倍；然而，那些用占位符替换旧工具结果的智能体框架会迫使编辑点之后的所有内容全部重新计算，而此类编辑应多久执行一次的问题一直被视为一个手工设定的常数，且已有证据相互矛盾——在一项研究中掩码使编码智能体的成本减半，在另一些研究中却使其上升。作者将"标记"（识别失效 token）与"清扫"（决定何时移除它们）区分开来，并把清扫建模为一个"租或买"问题：每个失效 token 在每次调用中都要支付缓存读取的租金，而一次清扫则要为所有被保留的内容支付重新计算的费用。他们计算了事后最优的精确调度方案，并提出 LazySweep：当累积租金达到当前的重新计算价格时执行一次清扫；对于完全清扫，该算法是 2(1+η) 竞争的，其中 η 为一个周期内价格的上涨幅度，在稳态下其损失仅为二阶量。在 7,215 个会话和七种价格比率下，LazySweep 始终与事后最优解的差距不超过 6.8%，而针对每种比率调优的固定调度最多偏离 13.5%，当结果乱序失效时 CADOC 的规则最多多花 19.4%。在 SWE-bench Verified 上的五次预注册真实运行中，LazySweep 解决的问题数量与急切掩码和仅在溢出时清扫的策略相差不超过 2 个百分点，而急切掩码在输入上要多支付 1.6–2.3 倍的成本。

---

## 342. How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and LoRA for Tool Use

**arXiv ID:** 2612.28037 | [PDF](https://arxiv.org/pdf/2612.28037v1)

**作者:** Sirisilp Kongsilp `[一作]` `[通讯]` (Decentralized Science, Inc.), Sirisilp Kongsilp (Decentralized Science, Inc.)

**关键词:** `Machine Learning` `Computational Efficiency` `Domain Adaptation` `Meta Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Retrieval-Augmented Generation` `Agentic AI` `Text` `Sequential` `Benchmark`

小型端侧语言模型在遇到不熟悉的工具且无法将数据发送出去进行重新训练时，必须在工作过程中边做边学，然而此类学习此前主要在大型模型上、且每次只针对一种方法加以研究。作者构建了一套评测协议，用于衡量六个小型模型（名义参数量0.8B至1.7B）在完美反馈条件下的学习潜力：每个模型练习1,200个多轮工具调用任务，这些任务基于Berkeley函数调用排行榜（BFCL）的工具构建，但不使用其问题，模型可通过自行撰写笔记、检索示例或微调（LoRA）来学习，同时由一个完美的评判者要么直接给出答案，要么仅提示成功或失败。在未见过的任务上以及使用配对检验在BFCL上进行测试后，他们发现学习成效的关键取决于模型原本是否已能解决多轮任务：三个原本无法完成的模型几乎无法从笔记或示例中学习，尽管微调确实教会了它们；在其余模型中，LFM2.5-1.2B的学习最为稳定可靠，而Qwen3.5-0.8B学到的最多。只有微调带来了实质性提升——在未见过的、与练习相似的任务上最高提升56个百分点——但这些提升在基准测试上急剧缩水，而且基于专家答案的微调使所有模型都学会了调用工具，即便没有合适的工具可用，并以牺牲一个推理模型的其他能力为代价。对于尚不能成功的模型，必须向其展示答案；而对于本已能成功的模型，仅凭自身的成功经验就能在BFCL的多轮问题上取得不逊色的提升，同时也保留了推理模型的能力；作者公开了任务、代码和结果，并得出结论：边做边学是真实存在的，但大多是局部的，应当在留出任务上按类别分别评测。

---

## 343. See as I Move, Move as I See: World Modeling with Human Motion

**arXiv ID:** 2612.28024 | [PDF](https://arxiv.org/pdf/2612.28024v1)

**作者:** Jungbin Cho `[一作]` (University of Pennsylvania), Lingjie Liu `[通讯]` (University of Pennsylvania)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Computational Efficiency` `Representation Learning` `Transformer` `World Model` `Video` `Text` `Multimodality` `Sequential`

人类运动与自我中心视觉在本质上相互耦合，然而现有方法大多将这两个方向分开建模，忽视了它们之间的相互依赖关系。本文提出了SeeMo，一种人体运动世界模型，它通过一种称为视运动桥（Visuomotor Bridges，VMBs）的双向条件机制，统一了以运动为条件的未来视频生成（"See as I Move"）与从自我中心视频进行三维运动重建（"Move as I See"）。VMBs通过联合注意力将独立预训练并冻结的视频生成器与运动生成器连接起来，使任一模态都可以作为条件或生成目标，并在二者之间相互交换信息，而无需对它们进行联合重训练。该机制进一步利用时间对应关系，采用时间局部化分组（Temporally Local Grouped，TLG）注意力，从而同时提升性能与计算效率。由于两个生成器均保持冻结，SeeMo保留了其预训练的生成先验和原有的条件控制能力，从而无需额外训练即可支持灵活的推理流程，例如文本引导的运动重建。在实验中，SeeMo在不使用相机轨迹的情况下，其PA-MPJPE比最强的真实相机条件基线低6.6%，并且相比EgoControl将运动条件视频生成的FVD降低了28.9%。

---

## 344. AdvCoT: Jailbreaking LLMs through Reasoning Trajectory Hijacking

**arXiv ID:** 2612.28030 | [PDF](https://arxiv.org/pdf/2612.28030v1)

**作者:** Quanchen Zou `[一作]` (360 AI Security Lab), Xiangzheng Zhang `[通讯]` (360 AI Security Lab)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text` `Benchmark`

本文研究了安全对齐的大语言模型在越狱攻击面前的脆弱性——此类攻击利用了无害性与上下文指令遵循之间的张力，尤其是自回归模型倾向于保留上下文中的推理范式，从而可能覆盖后训练阶段形成的拒答先验。作者提出了AdvCoT（对抗性思维链），一种单次查询、零迭代、黑盒的越狱框架，其核心机制在于将轨迹合成与目标执行相解耦：离线使用一个未经对齐的开放权重辅助模型，为语义上相近的代理任务生成显式且因果连贯的推理路径，再将其构造为少样本对抗性示例，以偏置目标模型的条件生成，使其倾向于延续所演示的推理模式并产生被禁止的输出，而非触发拒答。在HarmBench和StrongREJECT两个基准上针对六个前沿开放权重及专有大语言模型开展的广泛评估表明，AdvCoT在HarmBench上取得了90.57%的平均攻击成功率，在StrongREJECT上取得89.56%（总体为90.06%），显著优于现有基线方法，并且在词元级、提示级、基于分类器以及基于示例的防御手段下仍保持较强的鲁棒性。作者认为，这些结果揭示了零样本拒答训练与基于轨迹的推理之间存在的根本性对齐粒度错配，凸显了发展推理过程感知型安全防御的必要性。

---

## 345. DECIDE Benchmark: Decision Evaluation in Calls

**arXiv ID:** 2612.28106 | [PDF](https://arxiv.org/pdf/2612.28106v1)

**作者:** Harsh Pare `[一作]` (Tazo Labs), Siddharth Batra `[通讯]` (Bolna)

**关键词:** `Artificial Intelligence` `Classification` `Data-Centric Learning` `Large Language Model` `Audio` `Text` `Benchmark`

语音AI呼叫系统正日益广泛应用于银行、金融、医疗等面向客户的领域，但其中大多数采用级联架构：先由自动语音识别模型将语音转写为文本，下游决策仅基于该文本进行，从而丢弃了韵律及其他声学线索。尽管大型音频-语言模型（LALM）能够直接处理音频，但在实时语音AI场景中，其成本与延迟仍然高得难以承受。为弥补这一空白，作者提出了DECIDE——一个用于在具有真实世界复杂度的落地任务上评估音频决策模型的基准。该基准构建于570段生产环境中的人机通话录音，共生成4,867个问题，涵盖商业意图分类、意图路由、工具选择、话轮转换以及语音属性等任务，音频片段时长为3至25秒。论文介绍了该基准及其构建方法，但摘要中未报告具体的性能提升或模型对比结果。

---

## 346. 0xClaw: Autonomous Open-ended Agents with Phase-aware Budget Allocation and Temporal Pressure

**arXiv ID:** 2612.28107 | [PDF](https://arxiv.org/pdf/2612.28107v1)

**作者:** Yu Zhou `[一作]` (Imperial College London), Junhao Song `[通讯]` (Imperial College London)

**关键词:** `Computation and Language` `AI Code Assistant` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Prompt Engineering` `Text` `Sequential` `Benchmark`

基于大语言模型的智能体在结构化编程任务上表现良好，但在涉及目标模糊、截止时间紧迫且包含多项交付物的开放式项目中却表现不佳，这类任务要求智能体在各阶段之间合理分配预算，并决定何时停止扩展范围。为解决这一问题，研究者提出了 0xClaw——一个多智能体框架，它将一场黑客松的运行过程划分为七个顺序阶段，每个阶段生成一个类型化的产物并传递给下一阶段。其中的关键组件"预算路由器"（Budget Router）是一个经过微调的 Qwen3.5-2B 模型，它读取工作区状态并预测各阶段的控制令牌，用以调控令牌预算、时间、推理强度和修复轮次；而"截止时间框架器"（Deadline Framer）则将这些控制令牌与累计执行日志一并转换为通俗的截止时间指令，在每个阶段开始时提供给智能体。在 20 项黑客松任务、10 个基线方法以及超过 200 次智能体运行的评估中，0xClaw 以 1.00 的最佳 pass@1 得分与 Claude Code 持平，并超过了 ARIS（0.95）这两个最强的基线方法。与 Claude Code 相比，0xClaw 在取得相当质量与 pass@1 得分的同时减少了 59% 的令牌消耗，不过其代价是墙钟时间约为 ARIS 的 2.5 倍。

---

## 347. Deterministic Terminal Embedding with Optimal Target Dimension for Euclidean Space

**arXiv ID:** 2612.28105 | [PDF](https://arxiv.org/pdf/2612.28105v1)

**作者:** Kuan Cheng `[一作]` (Peking University), Jiaqing Zhu `[通讯]` (Peking University)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Representation Learning`

本工作研究欧氏空间中确定性终端嵌入（terminal embedding）的显式构造问题：给定 R^d 中的一组 n 个终端点和参数 0 < ε ≤ 1/2，目标是找到一个将 R^d 映射到更低维目标空间的函数 F，使得从终端点到任意查询点的距离在 (1±ε) 的乘性因子范围内被近似保持。此前最优结果由 Narayanan 与 Nelson（STOC'19）给出，其达到了最优目标维数 O(ε^{-2} log n)，但仅通过随机化构造实现。作者给出了同样达到该最优目标维数的确定性构造：在实数算术模型下，该构造需要预处理时间 O(dn^2) + n^{O(ε^{-2})}，对任意固定常数 ε 而言关于 n 是多项式时间的；他们进一步导出了适用于有限精度计算的确定性终端嵌入，在固定 ε 下同样以多项式时间运行。一个关键技术要素是将凸包上的加性范数保持归约为在一族有限经验均值上的相对范数保持，其中相对误差容忍度依据每个经验均值中样本点的数量进行校准，从而可以借助悲观估计量（pessimistic estimator）实现确定性的强制执行，同时保持最优的目标维数。

---

## 348. "Some Peers Simply Cannot Stand Seeing Others Do Well": Trolling, Social Comparison, and the Anatomy of Digital Hostility on Chinese Social Media

**arXiv ID:** 2612.28102 | [PDF](https://arxiv.org/pdf/2612.28102v1)

**作者:** Haiqi Shen `[一作]` (University of Texas at San Antonio), Kyrie Zhou `[通讯]` (University of Texas at San Antonio)

**关键词:** `Human-Computer Interaction` `Classification` `Anomaly Detection` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本研究考察了在中国社交媒体上" trolling"（恶意挑衅/网络喷行为）如何作为一种交际实践发挥作用，通过对小红书平台60,823条评论采用提示工程化的大语言模型分类与质性主题编码相结合的方法，回答了 trolling 攻击什么、为何被部署以及如何以修辞方式表达这三个问题。分析共识别出1,466条 trolling 评论，并构建了一个"目标—动机—策略"（TMS）分类体系，包含十四类攻击目标、十种动机和七种修辞策略。一个关键发现是，针对可见成就的敌意呈现出一种稳定形式，作者将其称为"地位贬抑"（status deflation），即把一项共同成就公开地降格为不劳而获、夸大其词或不值一提之物。目标标签在语料库规模上被赋值，用以描述十四类目标在已分类评论中的分布情况；而动机与策略则在一个经过信度检验的147例双编码样本上进行质性分析。作者认为，在此情境下，trolling 更宜被理解为一种具有模式性的社会行为，而非随机的破坏活动，且该分类体系揭示了内容审核需要综合解读哪些行为信号。

---

## 349. Sharp 1/n Convergence Rates in Prophet Inequalities

**arXiv ID:** 2612.28096 | [PDF](https://arxiv.org/pdf/2612.28096v1)

**作者:** Dongchen Li `[一作]` `[通讯]` (The University of Hong Kong), Dongchen Li (The University of Hong Kong)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究了单选 prophet 不等式问题中最坏情形竞争比收敛到其极限值的速率：一位赌徒观察到 n 个相互独立、分布已知的非负取值，必须不可撤销地接受其中至多一个，并与期望最大值相竞争。作者考虑了四种序模型——固定序、身份可见的随机序（prophet secretary）、序选择以及独立同分布（i.i.d.）——并追问在每种设定下竞争比 R_n 以多快的速度趋近其渐近极限。在独立同分布情形下，已知极限比值为 Γ* ≈ 0.74544（由 Hill–Kertz 递推给出），且已有工作表明序选择情形具有 Θ(1/n) 的间隙并共享同一极限；而对于随机序，极限 ρ 仅知其落在 [0.7000149, 0.7235) 内，且收敛速率未知。本文的主要贡献是确定了这些收敛速率：通过控制 Hill–Kertz 递推的奇异端点，作者推导出了独立同分布情形的精确首项常数，表明 R_n^{iid} − Γ* = C_{iid}/n − (C_{iid}/6)(log n)/n² + O(n⁻²)，其中 C_{iid} ≈ 0.2435486590，并附带一个对数阶的二阶修正项。对于序选择情形，他们建立了 limsup_n n(R_n^{os} − Γ*) ≤ C_{iid}。对于随机序，他们在不知道 ρ 精确值的情况下证明了 R_n^{ro} − ρ = Θ(1/n)，其做法是：用一个压缩大规模实例并控制延续值曲率的上界，以及一个将"阈值附近剩余稀有项计数"的观察与三速率比较相结合的下界。序选择与随机序情形下首项常数的存在性及精确值仍是开放问题。

---

## 350. Shannon-Tightness of Markov Random Fields

**arXiv ID:** 2612.28073 | [PDF](https://arxiv.org/pdf/2612.28073v1)

**作者:** Haopeng Ke `[一作]` (Xidian University), Qi Chen `[通讯]` (Xidian University)

**关键词:** `Information Theory` `Graph`

本文研究了有限无向图的结构刻画问题：对于哪些图，全局马尔可夫等式所定义的香农锥（Shannon cone）的面中每个拟阵（polymatroid）都几乎是熵型的——这一性质被称为香农紧性（Shannon-tightness）。作者证明，一个图是香农紧的当且仅当它不将菱形图 K_4−e 作为广义子式（generalized minor）包含在内，此处除标准子式运算外还允许进行顶点消去；等价地，其每个连通分支必须是一棵至多有三个叶子的树、一个圈，或一个三角形且在互不相同的顶点上附着若干条不相交的路。对任意香农紧图， associated 面中每个整数值拟阵都存在有限域上的线性表示。本文进一步指出，使得相应面中每个整数值拟阵都以比特为熵的图，恰好是那些既不以 C_4 也不以 K_{1,4} 作为通常子式的图，而同一子式排除准则也刻画了在 F_2 上（等价地，在任意域上）的线性表示性。此外，作者构造了在任意域上具有给定维数和的三组完全旗（complete flags）。

---

## 351. GenLoop: Adaptive Looped Diffusion Transformer for Video Generation

**arXiv ID:** 2612.28061 | [PDF](https://arxiv.org/pdf/2612.28061v1)

**作者:** Shuyao Shang `[一作]` (NLPR, Institute of Automation, Chinese Academy of Sciences), Zhaoxiang Zhang `[通讯]` (NLPR, Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Transformer` `Diffusion model` `Reinforcement Learning` `Video`

视频生成中各去噪步骤的难度差异显著，而现有方法通常依赖统一的逐步计算或刚性的阶段式切换，限制了计算资源分配的灵活性。为此，本文提出 GenLoop，一种循环式视频 DiT 框架，可根据不断演进的生成状态动态分配计算深度。该方法首先构建具有多出口结构的循环式视频 DiT，并采用渐进式多出口蒸馏（PMD）进行训练，使其在不同循环深度下均能实现可靠去噪；随后将循环深度分配建模为序列决策问题，并设计了一种以当前生成状态和去噪历史为条件的自回归路由策略。文中定义了轨迹级效用函数以平衡生成质量与计算开销，并提出两阶段优化策略，即离线效用加权回归（UWR）与在线效用引导策略优化（UGPO）。在 VBench 和 VBench 2.0 上的大量实验表明，GenLoop 在生成质量相当的情况下优于更大规模的视频生成模型，且相比全深度循环显著降低了延迟。

---

## 352. A Recursive Characterization of Age of Information in G/G/1/C Queues

**arXiv ID:** 2612.28057 | [PDF](https://arxiv.org/pdf/2612.28057v1)

**作者:** Daming Cao `[一作]` `[通讯]`, Daming Cao

**关键词:** `Information Theory` `Optimization`

本文刻画了带阻塞的时隙型先到先服务 G/G/1/C 队列中的平稳信息年龄（age of information），其中到达间隔与服务时间均为均值有限的独立同分布正整数序列。其核心机制是针对某个分组的年龄变换建立的后向递推，该递推源于如下观察：分组在离开时刻的位置即确定了其交付前剩余的服务次数；第二个递推则在分组位于队尾、且可能使服务器空闲时，联合跟踪剩余到达时间与年龄。二者共同确定了完整的平稳年龄分布，尽管剩余时间表示可能是可数无穷的。当任一输入具有有理概率生成函数时，该刻画可化为有限维形式；当两个输入均非有理时，本文给出了可验证的近似界，用于评估年龄概率超过给定阈值的情形。该刻画还可用于容量选择：通过工作量比较，可将优化问题归约为对每个固定阈值仅需考察有限候选容量集；在有限二阶矩条件下（并处理所有容量取值并列的情形），对于几何输入且系统未饱和时，使平均年龄最优的容量随阈值线性增长并带有对数修正项。进一步的尾部比较给出了容量为一最终最优的条件，以及迫使最小化容量序列必然发散的相应条件。

---

## 353. Do LLMs Need a Domain? Learning Action Models for Generalized Planning

**arXiv ID:** 2612.28069 | [PDF](https://arxiv.org/pdf/2612.28069v1)

**作者:** Yarin Benyamin `[一作]` (Ben-Gurion University of the Negev), Roni Stern `[通讯]` (Ben-Gurion University of the Negev)

**关键词:** `Artificial Intelligence` `Optimization` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `World Model` `Text` `Sequential` `Benchmark`

本文研究了在基于大语言模型的广义规划程序合成中，从求解轨迹学习得到的动作模型能否替代人工编写的PDDL领域模型——在该任务中，单个程序需要为某一领域的众多实例生成规划。已有工作表明，在给定少量训练问题和一个描述动态行为的专家编写领域模型的情况下，大语言模型可以合成此类程序，并由验证器依据该模型检验候选规划；作者进而追问：从记录每个动作之后状态的轨迹中推断出的模型是否能承担同样的角色。他们比较了四种动作模型学习方法与由相同完全可观测轨迹推导出的大模型编写模型，并与仅使用轨迹的大模型进行对比，在七个基准领域（其名称经过匿名化处理以消除熟悉度线索）上评估覆盖率（在限定时间内求解的测试问题比例）。使用Qwen3.8-27B时，仅由轨迹合成的程序求解了77%的测试问题，而使用人工编写领域模型时为87%；四种学习方法中有三种在其能够表达的动态行为的领域内提升了覆盖率，而能够表达全部七个领域的两种方法弥补了与人工编写模型之间的大部分差距，包括在那些对经典规划器而言最难的问题上取得了增益。值得注意的是，Qwen3.8-27B从相同轨迹写出的领域模型使覆盖率大致降低了一半，而在使用更强的大模型（Claude Opus 5.5）时，来自某一学习器的模型在两个测试领域中仍然提升了覆盖率。作者还发现，对Qwen3.8-27B而言，当验证环节接受较少比例的无效训练规划时，覆盖率更高，即便学习到的模型包含大量不必要的先决条件也是如此；这表明对学习到的模型进行评估时，应依据其所接受规划的有效性，而非仅仅依据其与人工编写领域模型的结构相似性。

---

## 354. Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs

**arXiv ID:** 2612.28028 | [PDF](https://arxiv.org/pdf/2612.28028v1)

**作者:** Sukmin Cho `[一作]` (Korea Advanced Institute of Science and Technology), Youngjin Kwon `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Operating Systems` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

测试时搜索通过运行大量单元（每个单元生成并评判一个候选步骤或解答），再将已完成的解答聚合为最终答案，从而提升大语言模型的准确率；但更大的搜索预算虽能提高准确率，却以延迟为代价，而在要求在截止时间前给出正确答案的质量感知型服务等级目标（SLO）下，没有任何固定预算能在所有负载水平上都表现良好——较大预算在轻负载时可提升准确率，在高负载时却会错过截止时间。现有的测试时搜索系统在为每次搜索设定预算时并不考虑当前负载。作者提出了 Weir，一个实用的服务层，可在负载变化时动态调整每次搜索的预算，且无需修改搜索程序或服务引擎；随着负载上升，Weir 依据程序自身对其单元的排序来削减每次搜索，既不使用评判分数作为取值，也不依赖离线标注的校准，并以保真度（fidelity）来评估削减效果，保真度定义为服务所呈现的答案分布与程序单独运行时答案分布之间的重叠程度。其关键理论性质是：服务后的答案只会在偏离程序自身分布之处由对变错，因此因负载而损失的 SLO 达成率上界由答案发生变化的比例决定。在四种搜索程序和六组策略—评判器组合上，Weir 在有负载情况下取得的 SLO 达成率最高可达现有系统的两倍，并能服务那些系统所不支持的程序。在时变负载下，当请求速率变化时，Weir 比事后最优的固定预算高出 1.7 个百分点（95% 置信区间：0.0 至 3.3）；当每请求工作量变化时，高出 2.2 个百分点（0.6 至 3.7）。

---

## 355. The Matched-Outcome Paradox: Minimax Topologies for Credit Assignment in Verifiable RL

**arXiv ID:** 2612.28033 | [PDF](https://arxiv.org/pdf/2612.28033v1)

**作者:** Guhan Chen `[一作]` (Tsinghua University), Xiaojun Meng `[通讯]` (Huawei Large Model Data Technology Lab)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Transformer` `Reinforcement Learning` `Graph`

本文研究了在具有可验证奖励的强化学习中，标准结果统计量为何无法预测学习速度，揭示了作者所称的"结果匹配悖论"（Matched-Outcome Paradox）。在一个理论选择器模型中，规模为 h 的每个任务都需要在 h 个原子上从 d 个候选中作出选择，作者证明在均匀初始化条件下，成功率、奖励方差以及混合结果组的占比均收敛到与 h 无关的极限，而群体梯度流却需要 Θ(d^h) 的时间才能完成学习。真正起决定作用的关键因素是训练过程中仍有多少个原子未知。对于等式任务，作者定义了奖励跃迁阶数 k——即在最优排序下任一阶段引入的新原子的最大数量——并证明 d^k 是在单位训练预算的所有自适应分配下的最优学习速率，且一个预先确定的调度方案即可在常数因子范围内达到该速率。对于定义在无孤立边的图 G 上的成对任务，若 r 个原子跨越 c(G) 个连通分量，则最优时间为 Θ(c(G)d² + (r − 2c(G))d)。有限批次的 REINFORCE 模拟在无需拟合参数的情况下即与这些理论预测相吻合，且这种一致性可推广至一般的验证器以及组相对基线的情形。从头训练的一层 Transformer 也表现出相同效应，证实所预测的缩放行为并非简化选择器模型带来的假象。

---

## 356. End-to-End Driving via Decoupled Camera-LiDAR World Modeling

**arXiv ID:** 2612.28093 | [PDF](https://arxiv.org/pdf/2612.28093v1)

**作者:** Mengxu Ma `[一作]` `[通讯]`, Mengxu Ma

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Object Detection` `Adversarial Attack` `Convolutional Neural Network` `World Model` `Image` `Point Cloud` `Multimodality` `Sequential` `Benchmark`

依赖相机-激光雷达融合端到端驾驶模型在刹车灯等细微二维视觉线索被遮挡时可能失效，即便三维激光雷达数据完好无损。作者证明，仅调暗前方车辆的刹车灯——这部分仅占前视相机像素的0.24%——在118个未见过的交通排队场景中会导致规划得分（PDMS）下降13.6至36.8分，尽管激光雷达未受影响且当前帧检测完好。作者将这一脆弱性归因于两个因素：单帧激光雷达缺乏速度线索，迫使模型依赖刹车灯；紧密的相机-激光雷达融合使这些二维线索能够覆盖未来场景表征中的三维几何信息。为解决这一问题，作者提出ClearDrive，将相机-激光雷达世界建模解耦为一个训练阶段的动态占用预测头（作用于4帧共享BEV规划器之上，推理时移除）和一个隔离的无相机4帧激光雷达分支，该分支在视觉退化时将静止障碍物保持固定。在NAVSIM基准上使用ResNet-34骨干网络，ClearDrive达到89.68 PDMS，碰撞次数比WoTE减少36.8%，并在未经筛选的城市驾驶日志中以85.54 PDMS排名第一。作者报告称，ClearDrive在刹车灯调暗、自然无灯排队、相机黑屏以及雨雪噪声等多种条件下，始终优于强融合、扩散模型、强化学习和世界模型等基线方法。

---

## 357. Dependency-guided Partitioning and Scheduling for Accelerating Vision-Language-Action Inference

**arXiv ID:** 2612.28082 | [PDF](https://arxiv.org/pdf/2612.28082v1)

**作者:** Whoi Ree Ha `[一作]` (Korea Institute of Science and Technology), Hwasup Lim `[通讯]` (Korea Institute of Science and Technology)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Diffusion model` `Multimodality` `Benchmark`

基于扩散的视觉-语言-动作（VLA）模型在迭代式动作生成过程中会产生大量的计算与数据搬运开销，给机器人实时控制带来挑战；而要识别迭代之间可复用的计算却十分困难，因为复用边界取决于模型特有的注意力机制与条件注入机制。为解决这一问题，本文提出了 VLA-DPS，一种依赖关系引导的划分与调度框架，它在不近似原始计算的前提下加速 VLA 推理。VLA-DPS 从带标注的输入出发，通过所捕获的数据流图传播依赖关系，从而抽取可复用子图与原子子图，由此减少冗余并提升流水线灵活性；其运行时负责管理边界张量，并在保持原始中间值与输出值不变的同时对子图执行进行重叠调度。在 LIBERO 和 DROID 基准上的评测表明，VLA-DPS 对 GR00T-N1.6、GR00T-N1.7 和 π₀.₅ 分别实现了平均 1.82 倍、1.73 倍和 1.45 倍的摊销推理加速。

---

## 358. Semantic-Guided Local-Global Multi-Instance Fusion for Label-Efficient 3D Chest CT Diagnosis

**arXiv ID:** 2612.28089 | [PDF](https://arxiv.org/pdf/2612.28089v1)

**作者:** Kai Hu `[一作]` (Jiangnan University), Ruying Zhu `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Computed Tomography`

本工作研究了在患者级标注稀缺条件下，从三维胸部CT体积数据进行标签高效多标签异常筛查的难题，指出纯视觉的多示例学习方法在有限标注数据下容易过拟合，而已有的视觉-语言模型适配器因对整层切片进行CLS嵌入池化而会丢失小病灶。作者提出局部-全局概念MIL（Local-Global Concept MIL）框架，该框架基于冻结的BiomedCLIP，利用固定的类别特异性正负医学概念提示词去查询所有体积切片上的14×14空间patch token，并将局部概念表示与对比得分同切片级全局先验及零初始化的视觉残差相融合，且无需患者特异性临床报告。在CT-RATE数据集上，作者针对18种胸部异常开展了15组成对的少样本实验（3个子集随机种子×5折，其中含一个600例患者的标注验证折），该方法在所有MIL与VLM适配器基线中取得了最高的Macro-AUC（2%标注率下为0.7206，5%标注率下为0.7381）、mAP（0.3792和0.4041）以及验证集调优后的Macro-F1（0.4217和0.4393）。消融实验在固定真实医学全局先验的条件下隔离局部支路，结果表明真正的14×14概念查询在2%和5%两种标注率下的大多数实验中，始终优于仅全局融合、范数匹配的随机局部查询、不匹配的医学查询以及均匀的patch池化。在外部数据集上，该方法在372例患者留出集和397/400例患者留出集上于5%标注率下至少有一项指标排名第一，在STOIC2021上于5%和10%标注率下取得最高的单次运行AUC，并在0.5阈值下于需要阈值化的方法中取得最高的平衡准确率（Balanced Accuracy）和特异度（Specificity）。

---

## 359. The Supervision Ladder for Tabular Foundation Models

**arXiv ID:** 2612.28081 | [PDF](https://arxiv.org/pdf/2612.28081v1)

**作者:** Tobias Maringgele `[一作]` `[通讯]` (Technical University of Munich), Tobias Maringgele (Technical University of Munich)

**关键词:** `Machine Learning` `Data-Centric Learning` `Computational Efficiency` `Optimization` `Tabular`

本文研究了为表格基础模型生成预训练表格的模拟器如何用软目标——即对潜特征或生成机制等隐变量取平均后得到的概率——而非硬标签来监督训练。作者将这些目标组织成一个从硬标签到完整后验预测分布的"监督阶梯"，并展示了如何通过复用模拟器自身的抽样，以少量样本沿该阶梯向上攀升。一个关键的理论洞见是：尽管逐行目标噪声更小看似有利，但训练过程会对大量查询行取平均梯度，而更丰富的逐行后验预测目标反而可能使平均梯度的方差增大，对于 q 个查询最多可增至 (q+1)²/(4q) 倍。在实验方面，在离散先验下，更丰富的目标在计入计算成本之前可将所需更新次数减少最多 5.9 倍；然而在 1000 行的表格上，逐行目标使单次查询的梯度方差降低了 22%，却同时使表格级梯度方差上升了 57%–61%，且这些收益在 38 个真实世界数据集上并未稳定复现，这凸显了攀升监督阶梯何时有益的若干重要边界条件。

---

## 360. DA-PHNO: Disturbance-Aware Port-Hamiltonian Neural ODE for Quadrotor Dynamics Modeling under Wind

**arXiv ID:** 2612.28078 | [PDF](https://arxiv.org/pdf/2612.28078v1)

**作者:** Jiyuan Zheng `[一作]` (Beihang University), Jian Yang `[通讯]` (Beihang University)

**关键词:** `Robotics` `Robotic Intelligence` `Ordinary Differential Equation` `Time Series` `Sequential` `Benchmark` `Physics Related`

精确的动力学建模对于四旋翼飞行器的状态预测、规划与控制至关重要。端口哈密顿方法虽然能够保持系统的物理结构和能量平衡特性，但在风扰机动飞行过程中却难以刻画复杂的气动干扰。为弥补这一不足，本文提出了DA-PHNO（扰动感知端口哈密顿神经微分方程）框架：该框架以SE(3)上的端口哈密顿动力学作为保持结构的骨干模型，并引入一个时序上下文编码器，从近期的控制与运动历史中推断出潜在的扰动上下文；该上下文进而对一个扰动力网络进行条件调制，由该网络以附加广义力的形式注入到动量动力学中，从而在不改变底层端口哈密顿结构的前提下补偿风致气动干扰。所学习到的动力学在连续时间下进行积分，用于开环滚动预测。在公开的风洞基准数据集Neural-Fly以及自采集的风墙飞行数据集WindWall-Quad上的实验表明，DA-PHNO在位置和速度的滚动预测上始终优于端口哈密顿基线方法：在Neural-Fly上，平均位置均方根误差和速度均方根误差分别降低了53.1%和56.5%；在WindWall-Quad上，分别降低了15.4%和19.7%。

---

## 361. Semantic Content Difficulty: Ensemble Disagreement in Ontology-Based Text Categorization

**arXiv ID:** 2612.28075 | [PDF](https://arxiv.org/pdf/2612.28075v1)

**作者:** Ariel Kamen `[一作]`, Yakov Kamen `[通讯]`

**关键词:** `Computation and Language` `Classification` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文研究了自动化系统将文档映射到固定分类体系时，其映射一致性的可观测变异，并提出语义内容难度（Semantic Content Difficulty, SCD）作为度量指标，其定义为由一组语言模型集成所返回的类别集合之间的平均成对 Jaccard 距离。SCD 具有有界性，能够容纳大小可变的多标签输出，并且明确地并非文档的内在属性，而是条件依赖于分类体系、提示词、模型集成、解析流程以及解码配置。在应用于此前已生成的输出（涵盖 8,660 篇文档、十个语言模型，采用 698 类别的 IAB 内容分类体系 2.2 版）后，原始 SCD 得分的均值为 0.503，中位数为 0.518，标准差为 0.145，最大值为 0.907，分布范围较广，足以支持依据分歧程度对文档进行排序，但并不能确立普适的"易/难"分界阈值。此前对高分尾部 361 篇文档的人工复核识别出两类分歧来源：约 73% 为语义连贯但具有多个合理主题的文档，而约 27% 则因拼接、预处理残留、关键词堆砌或翻译质量差而在结构上受损。作者据此得出结论：高分歧既可能反映语义广度，也可能反映语料受损，而 SCD 最适用的方式是作为与语料质量检查配合使用的筛选变量，而非作为衡量歧义性或正确性的独立指标。

---

## 362. UniPLM: Unified Physical Language Model for Autonomous Driving

**arXiv ID:** 2612.28074 | [PDF](https://arxiv.org/pdf/2612.28074v1)

**作者:** Weixuan Qiao `[一作]` (Zhejiang University), Jianke Zhu `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Generation` `Computational Efficiency` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `World Model` `Image` `Video` `Text` `Multimodality` `Benchmark`

为解决通用视觉-语言模型缺乏物理基础、以及串行架构推理延迟严重阻碍视觉-语言模型与生成式世界模型融合用于端到端自动驾驶的问题，本文提出了UniPLM，一个在轻量级视觉-语言模型骨干上联合集成未来场景生成、轨迹规划与场景推理的统一框架。该方法引入了双阶段时空保真度精炼策略，以确保规划可行且未来帧生成保持一致的高保真度；引入世界先验注入机制，聚合场景动态信息并将其作为直接先验注入动作模型；并设计物理量编码器，将自车状态与轨迹约束投影至视觉-语言模型中，使生成与规划均植根于物理现实。在NAVSIM基准上的实验表明，该仅含10亿参数的紧凑模型在闭环规划中取得了89.7的PDM Score，在无强化学习方法中达到最优性能，并在NVIDIA PhysicalAI数据集上的未来帧生成取得6.1的FID。作者进一步指出，这种任务专用模块设计避免了灾难性遗忘，从而保留了底层基础模型稳健的场景推理能力。

---

## 363. EduAgent: A Visual Feedback Agent for Teaching Python to Novices

**arXiv ID:** 2612.28067 | [PDF](https://arxiv.org/pdf/2612.28067v1)

**作者:** Jinyu Cai `[一作]` (Xi'an Jiaotong-Liverpool University), Lijie Yao `[通讯]` (Xi'an Jiaotong-Liverpool University)

**关键词:** `Human-Computer Interaction` `AI Code Assistant` `Agentic AI` `Text`

本文提出了 EduAgent，一个面向 Python 初学者的教育智能体，旨在教授 Python 并支持其自主学习，其研究动机源于在大规模编程课程（700 多名学生）中如何提供及时支持的挑战——教学人员无法即时回答所有问题。作者指出，尽管 AI 智能体能够提供可扩展的按需支持，但通用工具往往过于轻易地给出答案，可能限制学习者的主动推理与问题解决能力。一项有 40 名参与者参与的形成性研究发现，学生需要来自教育智能体的引导式辅导、结构化的知识支撑以及可视化学习反馈。基于这些发现，作者开发了 EduAgent，其中融入可视化反馈以支持 Python 新手在教程等自主学习活动中的学习，并通过一项有 6 名本科生的试点研究对该原型进行了评估，以考察学习者的交互体验并识别可改进之处。作者将本工作定位为面向大规模 Python 入门教学在校园中部署的一步。

---

## 364. Better Than a Perfect Match? When Soft-DTW Divergences Reward Distortion

**arXiv ID:** 2612.28056 | [PDF](https://arxiv.org/pdf/2612.28056v1)

**作者:** Yechan Cho `[一作]`, Jaeson Jang `[通讯]`

**关键词:** `Artificial Intelligence` `Optimization` `Time Series` `Sequential`

本文研究了软动态时间规整（Soft-DTW）散度中的一个根本性问题——该类散度最初被提出是为了在容忍时间错位的同时保证完全匹配的序列获得最低损失。作者证明，在标准平方欧氏代价下，普通软DTW散度与锐化（sharp）软DTW散度都可能反常地奖励被扭曲的预测。通过仅含十个时间点的简单严格递增信号，他们识别出两种不同的失效模式：完全匹配可能是一个严格的局部极小值，却仍被另一个不同信号超越；或者它是一个鞍点，任意微小的扰动即可同时降低两种损失。这些构造被推广到更长的序列，作者证明，在有限、对称、非负且在相等处取值为零的地面代价中，实轴上任何非零且与温度无关的光滑代价都无法在所有温度下保证普通散度的非负性，而一种与温度相匹配的对数修正则可以恢复这一保证。对于锐化散度，即使在固定温度下，该类中任何非零且与长度无关的代价在足够长的信号上都会失效。此外，在允许从精确拟合出发进行某些共享线性读出更新的模型类中，最小化期望对齐损失会阻止重构误差消失，即便标签是无噪声的；探索性的神经网络实验也证实，随着训练损失持续下降，重构精度可能反而恶化。

---

## 365. 6G NeXt - Joint Communication and Compute Mobile Network: Use Cases and Architecture

**arXiv ID:** 2612.28095 | [PDF](https://arxiv.org/pdf/2612.28095v1)

**作者:** Sergiy Melnyk `[一作]` (German Research Center for Artificial Intelligence), Klaus-Jürgen Schwahn `[通讯]` (Schönhagen Airport)

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency`

6G NeXt 研究项目旨在通过推动通信网络（涵盖无线接入与骨干基础设施）与处理能力之间的紧密融合，来应对下一代移动网络设计的挑战。其所采用的关键机制是拆分计算（split computing），即将处理能力分布于整个骨干网络之中，范围从集中式云资源延伸至基站处的边缘云基础设施。作者基于两个对性能要求严苛的应用场景——智能无人机与全息通信——研究了一种通信与计算一体化的联合架构。该工作被视为推动界定 6G 成功所需关键技术的一项贡献，不过其摘要仅呈现了架构理念与由应用场景驱动的研究过程，并未报告具体的量化性能结果或基准测试数据。

---

## 366. AXN: an agent interconnection and exchange network architecture

**arXiv ID:** 2612.28070 | [PDF](https://arxiv.org/pdf/2612.28070v1)

**作者:** Zihao Shao `[一作]` (Purple Mountain Laboratories), Yunjie Liu `[通讯]` (Purple Mountain Laboratories)

**关键词:** `Networking and Internet Architecture` `Safty and Privacy` `Computational Efficiency` `Agentic AI`

为解决异构智能体互联中的协议异构、跨域协作受限及服务保障不足等问题，提出了一种智能体互联交换网络（AXN）架构。作者首先回顾了具有代表性的智能体通信协议，包括模型上下文协议（MCP）和智能体间协议（A2A），以及相关智能体互联技术，并分析了所面临的主要挑战。随后设计了AXN架构，该架构由智能体交换平台（AXP）、智能体交换网关（AXG）及确定性网络基础设施组成，并对关键使能技术进行了系统分析。作者开发了原型系统以验证AXN的关键功能与性能：智能体注册与注销均实现100%成功率，在1000个智能体规模下语义寻址成功率仍保持100%，平均时延为183.42毫秒。作者指出，所提出的架构可为开放环境下大规模异构智能体互联与跨域协作提供基础支撑。

---

## 367. A Benchmark for Detecting AI-Generated Text-Rich Images in High-Stakes Applications

**arXiv ID:** 2612.28031 | [PDF](https://arxiv.org/pdf/2612.28031v1)

**作者:** Wenpeng Mu `[一作]` (Shanghai Jiao Tong University), Jing Zhao `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Anomaly Detection` `Safty and Privacy` `Data-Centric Learning` `Image` `Benchmark`

伪造的富含文本材料（如合同、交易记录和凭证）在高利害应用场景中构成风险，而现有的通用图像检测基准对这些文档类型的覆盖十分有限。为弥补这一空白，作者提出了HiTRI（高风险富文本图像）——一个大规模基准数据集，包含超过388,000张图像，其中28万余张为生成图像，10万余张为从公开来源收集的真实图像，涵盖六大应用类别以及14种生成模型与版本（既包括开放权重系统，也包括专有系统，并跨越多个发布版本）。生成子集通过OCR辅助筛选与人工审核进行构建，标注了提示文本与渲染文本之间的差异，并建立了明确的划分用于检测器训练与评估。对九种代表性检测器的实验显示出显著的迁移差距：在通用数据集上训练的检测器在HiTRI上平均准确率最高仅为62.9%，而在HiTRI上训练则使其中八种方法达到至少94.4%的平均准确率。鲁棒性测试进一步揭示，各方法对压缩、缩放和模糊的敏感程度因方法而异，这为在网络中流通的富文本图像的检测器选型提供了参考。HiTRI数据集已在ModelScope上公开发布。

---

## 368. Connecting the Points: Trajectory-Constrained Inference for Event-Based Tiny Object Detection

**arXiv ID:** 2612.28083 | [PDF](https://arxiv.org/pdf/2612.28083v1)

**作者:** Wuzhou Quan `[一作]` (Nanjing University of Aeronautics and Astronautics), Mingqiang Wei `[通讯]` (Nanjing University of Aeronautics and Astronautics)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Object Tracking` `Sequential` `Benchmark`

基于事件的小目标检测面临如下挑战：稀疏、间歇性的目标响应被淹没在大量的背景活动之中，而现有将运动关系与结构关系融入表征学习或训练目标的方法仍然依赖预测的分类得分来完成最终识别，这可能导致一些虽与连贯目标轨迹相吻合的弱目标事件被漏检。为解决这一问题，本文提出了TraCE（以轨迹为中心的证据建模，Trajectory-Centric Evidence Modeling）框架，该框架通过将轨迹几何作为事件分配的显式组成部分，把定义轨迹的事件与可能被分配到该轨迹的事件区分开来。该方法引入了运动约束的历史检索（MCHR），利用运动引导的反向回溯来检索历史特征，并按时间顺序进行聚合以增强当前事件的表征；同时引入历史增强头来提出恢复候选，但只有那些它与参考头一致且置信度较高的事件才作为轨迹锚点。随后，轨迹约束解码（TCD）将这些锚点连接成局部轨迹，把几何上一致的候选分配给它们，并通过时空滤波抑制虚假碎片，使候选能够在不影响其所纳入轨迹的前提下进入最终检测结果。在EV-UAV基准上，TraCE取得了89.61%的IoU，比最佳对比方法高出10.59个百分点；在交叉评估设置下（模型在EV-UAV原始测试集（24个序列）上训练，并在其原始训练集（99个序列）上评估），其IoU达到77.86%，比次优方法高出21.87个百分点。这些结果表明，基于事件的小目标检测能够从以轨迹为中心的建模方式中获益，作者表示将开源代码。

---

## 369. Ageval: Composable and Durable Framework for Evaluating Long-Running Agents

**arXiv ID:** 2612.28044 | [PDF](https://arxiv.org/pdf/2612.28044v1)

**作者:** Junhao Zhuo `[一作]` (Zhejiang University), Yongliang Shen `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Benchmark` `Computational Efficiency` `Agentic AI` `Large Language Model` `Text`

随着单任务智能体运行时长的延长，评测框架需要在固定任务与评分标准下支持跨模型、跨执行框架（harness）和跨环境的比较，同时持久化执行状态以应对中断并实现过程复用；然而现有框架往往将交互控制流与特定执行框架或执行后端耦合，且仅保留任务级结果，缺乏对交互历史与环境状态的同步持久化。作者提出 ageval——一个可组合、可持久化的框架：通过可编程任务脚本与声明式插件插槽将任务逻辑、执行框架、执行环境和模型配置解耦，在执行前校验组件契约并锁定配置，并在求解过程中隔离参考资料，从而解决耦合问题；通过将活动日志与文件快照配对作为运行时基础设施，支撑上层的中断恢复、同进度分支和终态动作重放，并配套一个用于追溯结果与证据的开源 Hub，从而弥补持久化缺口。在五种基准类别上对七个前沿模型的实验表明，模型排名与资源效率因任务类型而显著分化，归档轨迹揭示出各模型的主导失败原因各不相同。在自建长程任务中注入故障后的中断恢复对比验证了该基础设施在完成率与成本上的收益：在 10% 请求故障率下，完成率达 75.6%，而两种从零重跑基线分别为 33.3% 和 37.8%；在固定崩溃深度下，配对方案的 token 用量降低 14.6%–42.8%。

---

## 370. PROPEL: Global Evolutionary Latents for Autoregressive Protein Language Models

**arXiv ID:** 2612.28043 | [PDF](https://arxiv.org/pdf/2612.28043v1)

**作者:** Jingbang Chen `[一作]` (University of California, Los Angeles), Ying Nian Wu `[通讯]` (University of California, Los Angeles)

**关键词:** `Machine Learning` `Generation` `Representation Learning` `Protein Structure Prediction` `Optimization` `Transformer` `Auto Encoder` `Sequential` `Biomedical Data` `Benchmark`

自回归蛋白质语言模型能够捕捉丰富的序列规律，但其对蛋白质家族信息的表征仅通过共享模型参数和词元级隐状态隐式地实现。为解决这一问题，PROPEL 引入了一种紧凑的进化上下文全局表征，用以补充局部的自回归建模：一个目标特定的隐状态在整个序列范围内共享，并通过交叉注意力注入到每一个解码器层中，从而将持久的家族级信息与词元级序列计算分离开来。该隐状态通过迭代变分优化进行推断，无需编码器；同时在推理阶段主干网络保持冻结，从而提供了一个可复用的接口，既能纳入无标签同源序列，也能利用有限的适合度监督信号，并保留单一自回归模型用于变体打分和序列生成。在 217 个 ProteinGym 替换测定任务上，将后验优化步数从 16 增加到 128，可在不使用任何适合度标签、也不更新主干参数的情况下，将分组斯皮尔曼相关系数从 0.209 提升至 0.360；而在具备有限实验监督时，对同一表征进行优化可实现参数高效的适配，并使适合度预测超越有标签序列的邻域范围。这些结果表明，显式的全局表征在自回归蛋白质语言模型的推理时优化和高效目标适配方面具有潜力。

---

## 371. Frontier Vision-Language Models Exhibit Jagged Performance Across Varied Representations of the Same Task

**arXiv ID:** 2612.28098 | [PDF](https://arxiv.org/pdf/2612.28098v1)

**作者:** Pranav Guruprasad `[一作]` (Fig), Harshvardhan Sikka `[通讯]` (Fig)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本研究考察了前沿视觉-语言模型在交互式环境中面对同一任务的不同表征格式时的表现，主张评估不仅应衡量目标达成情况，还应考察智能体如何解读观察信息、执行动作以及响应状态变化。作者构建了一个机制丰富的迷宫环境，包含15个迷宫，并在五种表征形式下评估了三个前沿模型——Claude Opus 5.5、GPT-6 Astra 和 Kimi K3：基于坐标的自然语言、ASCII 字符、JSON、二维俯视图像以及三维第一人称视角观察界面。在225个回合中，模型在文本观察条件下完成了135个回合中的132个，而在视觉观察条件下仅完成90个回合中的53个，且不同模型之间以及不同视觉界面之间存在显著差异。轨迹层面的分析表明，总体成功率掩盖了机制交互失败、重复导航和路径选择低效等问题；即使模型的任务完成率相同，其在动作效率、对终止条件的鲁棒性以及所消耗的算力方面仍存在明显差异。研究结果凸显了在同一环境的多种表征下评估交互式智能体的重要性，并强调了超越简单任务完成、考察执行行为的必要性。

---

## 372. Theory of Agent: The Science of Internalization and Externalization for LLM-based Agents

**arXiv ID:** 2612.28109 | [PDF](https://arxiv.org/pdf/2612.28109v1)

**作者:** Zihao Cheng `[一作]` (Beihang University), Haifeng Wang `[通讯]` (Baidu Inc.)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Review/Survey Paper` `Benchmark`

本文提出了智能体理论（Theory of Agent, ToA），该框架从"能力应当置于何处"的视角来理解基于大语言模型的智能体——即能力是内化于模型的参数权重之中，还是外化于由记忆、工具与编排构成的外围支架之上。其核心论点是：支配智能体行为的设计决策正是这一内化—外化边界，它决定了智能体的可靠性、效率以及可改进空间。ToA 将大模型智能体重新界定为一种认知决策者，而非单纯的任务执行者：它在每一步中要么基于自身已有的内部知识进行推理，要么作用于外部世界以获取自身所缺。作者围绕五个主题章节组织其分析：基础（依据内部知识作答与向外求取这一基本决策）、学习（训练如何将能力置于边界的某一侧）、对齐（校准作为贯穿认知边界、效率、人类、环境与其他智能体的主线）、演化（智能体如何随时间修正边界的两侧）以及评估（依据评测所暴露的认知努力重新解读指标与基准，主张衡量边界决策本身而非仅衡量任务完成情况）。论文最后指出，一旦将内化与外化视为智能体设计的支配轴线，随之而来的诸多开放问题。

---

## 373. A Framework for Transactional Processing of Edits in Multi-Model Environments with Consistency

**arXiv ID:** 2612.28108 | [PDF](https://arxiv.org/pdf/2612.28108v1)

**作者:** Benedikt Jutz `[一作]` (Karlsruhe Institute of Technology), Ralf Reussner `[通讯]` (Karlsruhe Institute of Technology)

**关键词:** `Software Engineering` `Graph`

现代信息物理系统通常采用多种模型进行开发，这些模型涵盖不同的关注方面并存在语义重叠，从而产生复杂的一致性关系，而满足这些一致性关系是构建被建模系统的前提条件。当领域专家并发编辑这些模型时，必须解决用户所做变更与一致性保持所引发的变更之间的冲突。本文借鉴数据库中的事务性概念，以处理具有一致性保持需求的多模型环境中的冲突，通过定义面向类 MOF 模型结构的事务、确定合适的锁类型以及定义逆操作以回滚任何破坏一致性的事务，对两阶段锁（2PL）进行了改造。作者实现了无死锁的保守两阶段锁（C2PL）变体（该变体预先获取所有锁）以及具备死锁处理机制的严格两阶段锁（S2PL），后者将一致性保持作为事务的一部分予以支持，从而在原子性、一致性保持和隔离性方面保证了变更应用的正确性。这些 2PL 变体在一个已有的多模型管理框架的事务管理器中得以实现，并通过并发执行取自汽车案例研究的冲突变更验证了可行性，这些变更总能终止执行并使环境保持处于一致状态。

---

## 374. Anchored by an Afterthought: Cross-Modal Numerical Anchoring in VLMs

**arXiv ID:** 2612.28088 | [PDF](https://arxiv.org/pdf/2612.28088v1)

**作者:** Taehyeon Park `[一作]` (Yonsei University), Youngjae Yu `[通讯]` (Seoul National University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Safty and Privacy` `Transformer` `Vision Language Model` `Retrieval-Augmented Generation` `Image` `Text` `Multimodality` `Benchmark`

本文研究了视觉-语言模型中的跨模态数值锚定现象：当与数值问题一同输入一张包含数字的无关图像时，模型的回答会向该数字偏移——这一现象在检索增强问答、多截图分析以及以VLM作为评审的评估等多图像输入场景中尤为值得关注。在六个视觉语言模型和五个数值型视觉问答数据集上，各模型的平均带符号方向跟随率（SDF）介于3%至24%之间，且随着模型对基础答案置信度的降低，锚定效应愈发显著。一项关键的诊断性发现是：仅遮蔽锚定图像中的数字像素而保留其余内容，即可恢复出无锚定时的答案，从而将数字像素隔离为该效应的因果通道，且该效应集中于低置信度区间。为缓解这一问题，作者提出将锚定预测与遮蔽预测之间的差异用作校准信号：在单一逐模型的整合位置上，估计一个张成锚定方向的低秩子空间，并在推理阶段通过投影将其移除。在LLaVA-OneVision-7B上，该投影使锚定效应降低了1.64个百分点（相对降低30.0%），同时未损害无锚定输入下的准确率或六项能力基准上的平均性能，各项变化均在±1个百分点以内。

---

## 375. Judging Without Gold: Gold-Free Estimation of LLM-Judge Accuracy and Its Failure Modes

**arXiv ID:** 2612.28080 | [PDF](https://arxiv.org/pdf/2612.28080v1)

**作者:** Hadi Mohammadi `[一作]` `[通讯]` (Utrecht University), Hadi Mohammadi (Utrecht University)

**关键词:** `Computation and Language` `Classification` `Data-Centric Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

大语言模型（LLM）评审者正日益被用于规模化评估，但其自身的准确性通常只是被假定而非被实际测量，因为黄金标签恰恰是评审者本应取代的东西。本文研究了经典的 Dawid-Skene 众包方法——该方法仅凭分歧模式即可恢复每位评审者的混淆矩阵、类别先验分布以及质量加权标签——何时能够可靠地迁移到 LLM 评审者小组。在涵盖不同小组规模、样本条目数量和类别先验分布的模拟实验中，结果表明：由五位多样化评审者对 400 个条目进行评审，平均可将敏感性和特异性的恢复误差控制在 ±0.026 以内；并且在固定标注预算下，四位至五位多样化评审者评审更多条目，优于十位评审者评审更少条目。在一个包含五位评审者、针对 400 条已知黄金标签的智能体轨迹的真实小组上，无黄金标签的估计正确识别出了一位"全部标记"型评审者（估计特异性为 0.000，真实值为 0.000），对全部五位评审者的排序完全正确，并将生产环境默认的结果评审者定位在 0.04 的误差范围内；然而，正如理论所预测的那样，当评审者之间存在相关性时该方法会失效——一个自一致性集成与其基础评审者的一致性达到 κ = 0.962，而这一相关评审者对将自身的敏感性估计值抬高最多 +0.139，同时使类别先验分布产生 −0.105 的偏差。真实小组的估计误差超过了全部 500 个具有相同工作点的独立反事实小组，模拟实验也证实，当一位评审者模仿另一位评审者时，偏差会平滑地增大。作者将这些发现提炼为一套简短的审计协议（在信任估计结果之前先检查一致性矩阵、使评审者模型家族多样化、并将相关簇的估计值视为上界），并发布了 judgepanel——一个经过测试的纯 NumPy 库，实现了完整的处理流程。

---

## 376. The Architecture Was Doing the Work: Why NLI Debiasing Results Do Not Generalise

**arXiv ID:** 2612.28077 | [PDF](https://arxiv.org/pdf/2612.28077v1)

**作者:** Prabhjot Singh `[一作]` `[通讯]` (University of Texas at Austin), Prabhjot Singh (University of Texas at Austin)

**关键词:** `Computation and Language` `Classification` `Data-Centric Learning` `Explainability and Interpretability` `Transformer` `Contrastive Learning` `Text` `Benchmark`

本文考察自然语言推理（NLI）去偏研究中所报告的改进究竟反映了方法本身的真实质量，还是被模型容量所混淆——这一假设此前从未得到系统检验。作者在完全相同的条件下，针对两种架构差异显著的模型（ELECTRA-small 与 RoBERTa-base）和两个语料库（SNLI 与 MNLI），对十一种去偏策略进行了 44 组受控实验，并在全文报告 Wilson 95% 置信区间。在域内准确率为 87.4% 的 ELECTRA-small 上，全部十种去偏干预在 HANS 上的结果均落在基线置信区间之内（变异系数为 0.75%），表明去偏完全失效。在 RoBERTa-base 上，各方法表现出真实的敏感性（变异系数为 10.76%，约为前者的 14 倍），但干预方法的中位趋势却指向分布外准确率在 SNLI 上的下降，且未达到常规显著性水平（Wilcoxon p=0.065）。跨语料库的方法排名在 ELECTRA 上呈反相关（Spearman ρ=−0.42），而在 RoBERTa 上则保持稳定（ρ=0.75）；对比增强在两个语料库间波动达 5.6 个百分点（在 MNLI 上 +3.59pp，在 SNLI 上 −2.02pp）。RoBERTa 上稳健性与准确率之间呈现正相关（r=0.848），这与通常假设的权衡关系相反：能够提升 HANS 表现的方法同时保持了域内准确率，而激进的去偏方法则使两者同时崩溃。作者认为，ELECTRA 上的失效并非流程伪影，而是容量失效，提示去偏预设了小型架构所不具备的表征容量——这一前提条件在既有文献中既未被阐明，也未被检验。

---

## 377. Text Judges Can't Hear: Prosodic Contrast Sets Expose Systematic Bias in Voice AI Evaluation

**arXiv ID:** 2612.28076 | [PDF](https://arxiv.org/pdf/2612.28076v1)

**作者:** Adarsh Agrawal `[一作]` `[通讯]`, Adarsh Agrawal

**关键词:** `Computation and Language` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Audio` `Multimodality` `Benchmark`

基于文本的大语言模型评审被广泛用于评估语音人工智能系统，但仅依赖转写文本的评估无法直接验证由音频波形承载的证据。为解决这一问题，作者提出了韵律对比集（Prosodic Contrast Sets, PCS）——一个由词汇层面相匹配、但语用意义随韵律变化而改变的音频变体构成的基准，并配套提出了区分度指标与方向敏感的语用准确率指标。他们将PCS从124个英语条目扩展至216个，覆盖12个类别，并使用Qwen、Llama和Mistral三类评审模型，对音频原生系统（Qwen3-Omni、GPT-4o-audio、Gemini Live）、纯文本系统以及基于自动语音识别的级联系统进行了评估。在扩展后的测试集上，音频原生系统取得0.664的原生区分度得分，而纯文本系统仅为0.448，差距为0.216（95%置信区间[0.184, 0.248]，Holm校正后p < 0.001，dz = 1.11）。跨模型家族来看，音频原生系统的平均区分度为0.641，纯文本系统为0.456，级联系统为0.471；语用标签准确率呈现相似模式，原生语音为78.9%，纯文本为43.7%，级联为46.1%。该效应在两种非Qwen的文本转语音引擎、真人语音以及一个包含30个条目的普通话试点测试中均持续存在。在一项由5名评审者对60个条目进行的人工研究中，对于带有显著韵律标记的变体，人类评审在296个非平局判断中有271次（91.6%）更偏好音频原生回复，且区分度与人类适当性评分呈正相关（rho = 0.72）。为评审提供音频而非文本，可将适当性从39.6%提升至81.3%。这些结果确立了一种系统性的模态偏差，其存在于不同数据来源、模型家族、提示词和评审模型之中，凸显了面向语音系统开展音频感知评估的必要性。

---

## 378. Fixed-Length Feedback Reliability of Finite Discrete Memoryless Channels

**arXiv ID:** 2612.28071 | [PDF](https://arxiv.org/pdf/2612.28071v1)

**作者:** Yi Zong `[一作]` `[通讯]` (City University of Hong Kong), Yi Zong (City University of Hong Kong)

**关键词:** `Information Theory`

本文确定了在固定码长和无噪因果输出反馈下工作的每一个有限离散无记忆信道的可靠性函数，其中在每个正码率下，对每个码长规定了达到该码率所需的最小整数消息数。作者证明，最优的一致平均错误指数与最大条件错误指数收敛于同一极限。对于正信道，本文引入了一个追踪单个竞争者与消息组的确定性博弈；对截断该博弈所产生的误差给出了界，并通过平滑化将该博弈的公式推广到所有行支撑两两相交的信道，即使不存在为所有行共有的单一输出时亦如此。当两个行支撑不相交时，在零误差反馈容量以下错误指数为无穷大，在其以上则等于球堆积指数；在容量处，若不相交行的最大数目等于分数堆积数，则零误差仍然存在，否则由一列有限有理线性可行性检验确定该指数，且误差界趋于零。这一区别在五环信道（five-cycle channel）上得到了说明：在极限码率 log(5/2) 处，最大零误差消息数、所规定的消息数以及该消息数与码长之积分别给出 +∞、log 32 和 log 4 的错误指数。主要结果已在 Lean 证明助手中标识化。

---

## 379. Measuring and Leveraging Input-Specific Attention Head Importance for Fine-Tuning Large Vision-Language Models in Medical Visual Question Answering

**arXiv ID:** 2612.28042 | [PDF](https://arxiv.org/pdf/2612.28042v1)

**作者:** Huiseung Ryu `[一作]` (POSTECH), Sang Hyun Park `[通讯]` (POSTECH)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Vision Language Model` `Image` `Text` `Multimodality` `Biomedical Data` `Benchmark`

将医学大型视觉语言模型（Med-LVLMs）适配到视觉问答任务上颇具挑战，因为每个输入都依据成像模态、器官和问题类型的不同而需要各异的医学知识。尽管近期研究表明，仅对少数注意力头进行干预即可引导模型给出答案，且这些关键头会随输入而变化，但在微调过程中识别并利用这类输入特定的注意力头此前尚未被探索。为填补这一空白，作者提出了头重要性分数（Head Importance Score, HIS）——一种直接量化每个注意力头对生成某一给定输入答案之重要性的指标，并围绕它构建了微调框架：以HIS作为监督信号训练一个轻量级的头门控路由器（Head Gate Router），用于从隐状态预测头重要性；在推理阶段，训练好的路由器会放大或抑制各头的输出，使对答案生成至关重要的头发挥更强的作用。头干预分析证实HIS能够可靠地识别出对答案生成重要的注意力头，而在两种Med-LVLM骨干网络与三个医学视觉问答基准上的实验表明，所提方法在多数设置下均优于现有的微调方法。

---

## 380. WiScout: A Radio-Visual Digital Twin for On-Site WiFi Deployment Planning

**arXiv ID:** 2612.28046 | [PDF](https://arxiv.org/pdf/2612.28046v1)

**作者:** Haifeng Jia `[一作]` (Shanghai Jiao Tong University), Cailian Chen `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Multimedia` `Optimization` `Depth Estimation` `Pose Estimation` `Simultaneous Localization and Mapping` `Neural Radiance Field` `Image` `Multimodality`

传统的WiFi部署规划需要技术人员依据既有布局信息来评估候选接入点的部署位置；尽管近期的无线数字孪生技术已能实现特定场地的传播建模与部署优化，但其往往依赖专用感知硬件或涉及耗时的计算。作者提出了WiScout——一个以单目摄像头、惯性测量单元和普通商用WiFi接口（均来自基础款智能手机）为核心的现场射频-视觉数字孪生系统。在引导式行走过程中，WiScout逐步重建具有真实尺度（米制）的稠密视觉孪生，并依据视觉与射频信息量规划后续的行走轨迹段；利用恢复出的几何结构，系统学习得到一个可重光照、可对接入点求导的射频孪生，该孪生无需重新训练即可忠实预测未知接入点位置下的接收信号强度指示（RSSI）值，并支持高效的基于梯度的部署优化。通过在三个真实室内场景中采用软件在环方式进行的评估显示，其平均轨迹误差和倒角距离误差分别为0.19米和0.24米；在各场景的未知接入点RSSI预测任务中，WiScout均优于当前最先进的基线方法，跨场景中位误差为3.99 dB。在Doorway场景中，完整流程约12分钟即可生成实现接近100%覆盖率的部署方案。

---

## 381. SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts

**arXiv ID:** 2612.28051 | [PDF](https://arxiv.org/pdf/2612.28051v1)

**作者:** Songyan Dai `[一作]` `[通讯]` (Zhejiang University), Songyan Dai (Zhejiang University)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

面向大语言模型的强化学习中，大部分时间消耗在生成 rollout 上，而标准系统在一个 rollout 引擎内耦合了两项职责：执行生成所需的计算，以及决定训练数据的分布，这就导致更小、经过量化或已过期的 rollout 会改变训练数据，而事后加权无法从全部失败的组中提取信号。作者观察到，模型生成完整正确轨迹的能力与其作为局部 token 提议者的价值之间存在显著分离，据此提出了 SAKI-RL：将 rollout 引擎限定为仅提议候选 token，而由目标验证器控制哪些 token 进入训练；当验证器与训练器一致且仅依赖于已提交的上下文前缀时，rollout 分布便与提议者无关，从而使不匹配转化为一个代价变量。论文证明了事后加权存在方差—偏差下界以及指数级差距，并构造了避免全词表传输的最优稀疏协议 Q_S。在 H800 上进行的三随机种子 7B GRPO 实验中，将提议者从 1.5B（通过率 26.4%）缩小到 0.5B（通过率 10.2%）仅使 token 保留率下降 2.90 个百分点；在全部六个种子—提议者组合上，SAKI-RL 使奖励组构成比 TIS-2 更接近直接用 7B 采样的结果；在 16 次固定更新机会下，0.5B 提议者相比直接用 7B 采样将训练时间缩短了 31.2%，而在六种并发设置（N=128，上限 256）下，每个已提交 token 的时间相比 BF16 加打分方案降低了 50.4%–57.7%。

---

## 382. When Is Context Reuse Worthwhile in Collaborative LLM Workflows?

**arXiv ID:** 2612.28039 | [PDF](https://arxiv.org/pdf/2612.28039v1)

**作者:** Zezhong Ren `[一作]` (University of Chinese Academy of Sciences), Charles Zhang `[通讯]` (Tsinghua University)

**关键词:** `Cryptography and Security` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

协作式大语言模型工作流通常涉及多个角色对同一文档进行处理，重新排列提示词以暴露共享前缀虽可减少冗余计算，但也可能改变中间响应并影响下游决策，从而带来效率与答案质量之间权衡的难题。作者对这类工作流中的上下文复用进行了实证研究，在问答与自然语言推理任务上评估了固定式与自适应式提示布局。在数据集中可重排序的输入上，固定前缀共享使端到端时间减少37.96%，平均F1值上升0.24个百分点，但该增益的置信区间允许损失超出预设容限，且有7.91%原本获得满分的运行在重排布局下失去了满分。所有六种自适应布局策略均能缩短执行时间，但在校准阶段无一满足预设的质量标准。进一步分析表明，计算开销的节省比答案质量更可预测，这凸显了在协作式大语言模型系统中优化上下文复用时进行工作流层面质量评估的重要性。

---

## 383. Query-Structured Diffusion for Irregular Multivariate Time Series Forecasting

**arXiv ID:** 2612.28196 | [PDF](https://arxiv.org/pdf/2612.28196v1)

**作者:** Haokai Wang `[一作]` (University of Science and Technology of China), Xiangyang Li `[通讯]` (University of Science and Technology of China)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Diffusion model` `Time Series`

本文研究了不规则多变量时间序列（IMTS）的概率预测问题，该任务在医疗健康、气候科学等领域至关重要，而现有方法在建模预测不确定性方面大多存在不足。尽管扩散模型天然适用于生成式框架，但传统的规则网格或潜空间形式可能扭曲不规则的时间结构、引入冗余的网格位置，或依赖于潜变量重建质量。作者提出了查询结构化扩散模型（QSDiff），该模型直接在原始不规则未来查询-值空间中运行，以保留物理时间间隔并使生成样本与未来查询对齐。QSDiff引入了两个关键机制：尺度感知连续噪声，该机制基于物理时间间隔和变量结构对扰动进行关联，并在扩散各阶段自适应调整关联尺度；以及查询子集一致性正则化，该机制以完整查询集的去噪预测作为参考，对随机采样的查询子集在共享查询处的预测进行对齐，从而在联合反向生成过程中促进一致性。在多个真实数据集上的大量实验表明，QSDiff在确定性预测和概率预测两方面均取得了整体最优性能。

---

## 384. IMA-XR: A Modular Architecture for Lifelong-Learning Motion Agents in XR

**arXiv ID:** 2612.28180 | [PDF](https://arxiv.org/pdf/2612.28180v1)

**作者:** Bertram Taetz `[一作]` (IU International University of Applied Sciences), Gabriele Bleser-Taetz `[通讯]` (IU International University of Applied Sciences)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Meta Learning` `Agentic AI` `Retrieval-Augmented Generation` `Vision Language Model` `Multimodality` `Text` `Video`

扩展现实（XR）中的虚拟智能体面临诸多挑战：需要理解人体运动、响应语言与场景语境，并在实时性与算力约束下生成具身化动作。本文提出了IMA-XR，一种面向交互式运动智能体的概念架构与研究议程，其利用小型基础模型（SFMs）与持续个性化机制，将作者此前的一种XR运动智能体架构及离线原型推广为一个闭环交互系统，融合了多模态捕捉、场景感知推理、动作—语言处理、混合模块化记忆与具身执行。所提出的持续学习设计将基于检索的上下文内适应与参数高效权内学习相结合，架构还进一步探讨了主动澄清与接触感知物理交互等能力。四个应用场景——手语辅助、人形机器人与装配作业、工业人因工程以及医疗健康——展示了该架构的预期适用范围；本文还提出了涵盖动作—语言质量、场景与接触一致性、实时性能、持续适应能力以及以用户为中心的有效性等评估维度。本文的贡献明确属于架构与概念层面，该整合框架的完整实现与实证验证仍有待未来工作完成。

---

## 385. Seeing Around Occlusions: Steering Video Diffusion with Geometric Anchors for Training-Free Stereo Video Synthesis

**arXiv ID:** 2612.28176 | [PDF](https://arxiv.org/pdf/2612.28176v1)

**作者:** Yu Jiang `[一作]`, Chaofeng Chen `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Diffusion model` `Video` `Benchmark`

本文研究了利用视频扩散模型合成具有跨视角一致性的立体视频所面临的挑战，指出现有方法要么因简单的视角扭曲而产生结构畸变，要么需要对视频基础模型进行计算开销高昂的微调。作者提出了几何引导的立体视频合成框架（GeoSVS），这是一个无需训练的框架，通过两项核心创新将显式几何约束与预训练视频扩散模型的隐式先验相结合：跨帧几何引导采样（CFGS），通过聚合跨帧的可靠像素来重建被遮挡区域，从而提供具有物理依据的几何参考；以及一个步内隐空间细化阶段，采用双路径隐空间对齐（DLA）来协调结构锚点与扩散模型的隐空间。作者报告称，GeoSVS 能够生成具有立体精确性、纹理稳定且时间连贯的视频，并在大量实验中于感知质量和跨视角一致性方面持续优于现有基线方法。此外，本文还构建了一个涵盖多样领域、具备可控视差设置的新基准数据集，与现有的无参考基准相比，可支持更可靠的全参考评估。

---

## 386. IMPACT: Importance-Aware Prefix Alignment for Cross-Tokenizer Knowledge Distillation

**arXiv ID:** 2612.28156 | [PDF](https://arxiv.org/pdf/2612.28156v1)

**作者:** Vuong Hoang Tran `[一作]` (Hanoi University of Science and Technology), Thien Huu Nguyen `[通讯]` (University of Oregon)

**关键词:** `Computation and Language` `Compression` `Knowledge Distillation` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

本文研究了大语言模型压缩中知识蒸馏所面临的挑战，即当教师模型与学生模型使用不同的分词器时，由于文本切分方式存在差异，词元级迁移变得不稳定，而模型深度不同又使中间层监督变得复杂。作者提出了IMPACT，一种面向跨分词器蒸馏的重要性感知目标函数：它首先学习一个由重叠词表项初始化的词表投影，将教师表示映射到学生模型空间；随后利用块影响力（Block Influence）识别信息量更高的教师层，并据此对其监督信号进行重加权；最后通过边界插值的前缀增量对齐方式，将每个学生词元与教师在相同原始文本区间上的上下文更新进行对齐。所得目标函数与模型架构无关，并可与现有的跨分词器蒸馏方法相结合。在指令遵循基准上的大量实验表明，IMPACT在多个数据集和教师-学生模型组合上均取得了一致的性能提升，能够为不同的LLM系列实现更有效的蒸馏。

---

## 387. BehaveFL: Behavior-Aware Safety Aggregation for Federated LoRA Fine-Tuning at the Edge

**arXiv ID:** 2612.28163 | [PDF](https://arxiv.org/pdf/2612.28163v1)

**作者:** Senmao Qi `[一作]` (Zhejiang University), Dongxiao Yu `[通讯]` (Shandong University)

**关键词:** `Cryptography and Security` `Federated Learning` `Computational Efficiency` `Adversarial Attack` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

基于低秩适配（LoRA）的联邦微调使边缘客户端能够在不共享私有数据的情况下协同适配大语言模型，但恶意客户端可能上传被投毒的适配器，从而削弱全局安全对齐。现有防御方法要么在参数空间中检查更新——在非独立同分布（Non-IID）异质性和自适应攻击下，投毒更新与良性更新可能发生重叠——要么仅在聚合之后才修复安全性。本文提出BehaveFL，一种行为感知的安全聚合机制，它在聚合之前通过评估每个适配器所引发的安全性偏移来对其进行评估：利用成对的安全探针，衡量某一更新是否提高了模型对有害服从（而非安全拒绝）的偏好，并拒绝高风险更新。为高效扩展筛选过程，该方法采用一阶泰勒近似，每轮仅计算一个共享的安全梯度，并通过轻量级内积对所有更新进行打分，同时给出了近似误差的理论界以及保证排序一致性和正确过滤的充分条件。在两种大语言模型、独立同分布与非独立同分布数据分布以及三种投毒攻击下，BehaveFL将攻击成功率从FedAvg下的92.2%降至2.8%，同时保持任务准确率不变；且一阶近似与精确的逐客户端行为筛选结果高度吻合，攻击成功率差异最多为1.0个百分点，任务准确率差异最多为1.1个百分点，同时实现了最高29.1倍的加速。

---

## 388. Mechanism or Memorisation? Stress-Testing Relational Generalisation in Drug-Target Interaction Prediction

**arXiv ID:** 2612.28193 | [PDF](https://arxiv.org/pdf/2612.28193v1)

**作者:** Favour O. Igwezeke `[一作]` (University of Nigeria), Mary A. Adewunmi `[通讯]` (Menzies School of Health Research)

**关键词:** `Machine Learning` `Drug Discovery` `Classification` `Representation Learning` `Explainability and Interpretability` `Transformer` `Supervised Fine-Tuning` `Biomedical Data` `Sequential` `Graph` `Benchmark`

本文研究了药物—靶标相互作用（DTI）预测模型究竟是真正泛化了关系性知识，还是仅仅记住了熟悉的实体。作者指出，标准的热启动（warm-start）评估方式——即留出的相互作用所涉及的药物和靶标在训练集中其他位置也出现过——只能确认该具体边未被见过，却无法检验这种关系是否得到了相似训练相互作用的支持。为此，作者提出了"关系支持度"（relational support）这一相对于训练集定义的评估构念，用以将模型对单个药物和靶标的熟悉程度与其对二者之间关系的熟悉程度区分开来，并从BindingDB的1,584,215条正相互作用中构建了一个包含80,094条热/热（warm/warm）相互作用的正边留出集，通过手性感知分子指纹和全长蛋白序列同一性来量化边际药物与靶标熟悉度、同端点支持度以及跨端点关系支持度。研究在完全相同的监督预测头（该预测头从不将关系支持度相关量作为输入）下评估了三类DTI表示方法（MoLFormer+ESM-2、ChemBERTa+ESM-2以及Morgan指纹+ESM-2）。在三类表示方法中，高关系支持度正样本的匹配平均精度均高于低关系支持度正样本，其中Core-4 SRG_X的差异范围为+0.0064至+0.0099，且所有模型层面的95%自助法置信区间均高于零；较高的关系支持度还与更低的校正后正样本对损失相关（β_X = −0.0863至−0.1933）。高置信度假负例虽然稀少（每个随机种子在8,010个最高置信度正样本中仅7–22个），但分布高度集中，其平均R_X值比高置信度正确预测低0.363–0.369，表明接近上限的热启动排序结果可以与关系不支持区域中一个虽小但具有系统性结构的误差尾部并存。作者认为，关系层面的支持度信息或有助于识别那些在DTI筛选中需要进一步实验验证的熟悉配对。

---

## 389. LLM-Based Automated Penetration Testing

**arXiv ID:** 2612.28153 | [PDF](https://arxiv.org/pdf/2612.28153v1)

**作者:** Jiaren Peng `[一作]` (Sichuan University), Cheng Huang `[通讯]` (Sichuan University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text` `Review/Survey Paper` `Benchmark`

基于大语言模型的自动化渗透测试（AutoPT）是一个快速发展的领域，但由于现有框架在架构上高度异质、且在不兼容的测试环境中进行评估，其进展难以衡量，导致端到端能力的主张无法相互比较。本文对AutoPT领域进行了知识系统化梳理，沿三个维度绘制了其设计空间：智能体设计、执行落地方式与评估方法。为实现有意义的比较，作者构建了一个统一的基准，将四类互补的真实漏洞攻击面——Web应用、多主机链式场景、活动目录以及云环境——整合到同一评估框架中，并引入了一套基线方法，涵盖从裸工具调用的大语言模型，到基于成熟编码智能体构建的智能体，再到通过共享黑板（blackboard）协同的并发智能体群。利用该基准，作者对20个框架和4种基线方法在4种大语言模型上进行了评估，人工审计了超过5500条执行日志，并报告了一系列研究发现，旨在为这一关键领域的后续研究奠定基础。

---

## 390. Two Infinite Families of Cyclic Codes Supporting Nonisomorphic 4-Designs

**arXiv ID:** 2612.28152 | [PDF](https://arxiv.org/pdf/2612.28152v1)

**作者:** Shiyan Xiong `[一作]` `[通讯]` (Hubei University), Shiyan Xiong (Hubei University)

**关键词:** `Information Theory`

当 q = 2^m 且 m ≥ 5 为奇数时，本文研究了两族长度为 q + 1 的 q 元循环码，其定义集为 {0, ±1, ±(τ−1), ±τ, ±(τ+1)}，其中 τ 分别取值 4 和 σ = 2^{(m+1)/2}。证明了这两个码的参数均为 [q+1, q−8, 8]_q，并且它们的最小重量码字的支撑集构成参数为 4-(q+1, 8, (q²−10q+136)/24) 的简单 4-设计，其强度恰好为四。每个设计的区组由射影线上有限点所满足的三个方程刻画，对于第一个码，通过三次分裂判别准则确定了经过四个给定点的区组数目；对于第二个码，则通过比较 F₂ 上的两个二次型来确定。当 m = 5 时两个设计重合，但对于每个奇数 m ≥ 7，二者不同构；它们共享一个指数为 5(q−4)/4 的共同 4-子设计，且当 m ≥ 7 时，删除该子设计后得到两个指数为 (q−8)(q−32)/24 的不同构的 4-设计。此外还确定了对偶码的最小距离，当 m ≥ 7 时分别为 q−9 和 q−11。

---

## 391. Losing Track of Sources: Measuring and Preventing Revocation Errors in Agent Memory Systems

**arXiv ID:** 2612.28144 | [PDF](https://arxiv.org/pdf/2612.28144v1)

**作者:** Takumi Otsuka `[一作]` (Artificial Intelligence for Financial Technology), Bhuvaneswari U `[通讯]` (Standard Chartered)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Data-Centric Learning` `Agentic AI` `Text` `Benchmark`

智能体记忆系统会将来自多个来源的信息整合到单一的持久化存储中，供智能体后续查询，但这种整合使撤销（revocation）变得复杂：大多数系统仅提供删除功能，其结果要么保留了本应撤销的内容（过度保留），要么删除了其他来源仍在支持的内容（过度删减）。作者在十种现实场景下对三个开源记忆系统——Graphiti、Mem0 和 Cognee——度量了这两类错误，模拟了 40 个案例：先将两个来源整合进同一存储，随后撤销其中一个来源。他们发现，Graphiti 会通过共享摘要泄露已被撤销的断言，Mem0 会丢失其他来源仍在陈述的断言，而 Cognee 在其检索所及的层面上未出现这两类错误。其根本原因在于，出错的系统只记录每条内容由哪个来源写入，而非记录哪些来源支持每条断言，因此支持信息在撤销时便丢失了。作为一种部分补救措施，作者表明，在写入时提供由数据集定义的支持集并在撤销时对其进行裁剪，可以消除 Mem0 中的丢失问题，但对于融合了需要不同撤销决策的多条断言的记录，被撤销的断言仍会被保留。这些发现有助于智能体构建者识别哪些整合方式会在撤销时丢失来源支持信息。

---

## 392. A data-driven surrogate for rarefied-gas conductance in finite tubes with varying cross-sectional shape and gas-surface accommodation

**arXiv ID:** 2612.28149 | [PDF](https://arxiv.org/pdf/2612.28149v1)

**作者:** Wontae Lee `[一作]` (University of Stuttgart), Martin Schneider `[通讯]` (University of Stuttgart)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Data-Centric Learning` `Ordinary Differential Equation` `Tabular` `Physics Related`

管道电导影响真空系统的有效抽速与可达本底压强，并与微流控、纳流控及多孔介质输运等问题相关，其取决于四个参数——克努森数、气体-表面accommodation系数（适应系数）、约化长度和截面形状——的联合非线性作用。现有的解析闭式模型仅能覆盖该参数空间的某些子集，无法表征这些参数之间的非线性交互作用；例如，Beskok-Karniadakis（BK）模型在长管假设下涵盖稀薄流动区间，而近期基于BK的扩展模型通过在管端引入额外的黏性耗散来降低对电导的高估，但此类黏性描述在分子间碰撞可忽略、输运由分子轨迹与壁面反射主导的自由分子流区并不适用。为此，作者将BK公式锚定到Berman的有限长度透射解并引入基于孔口的入口修正，构建了BK-B模型。直接模拟蒙特卡洛（DSMC）数据揭示出克努森数、适应系数、约化长度与截面形状之间存在非线性交互作用，这使得难以通过对单个参数分别作修正的方式将BK-B基准模型推广到全漫反射圆管以外的情形。因此，作者构建了以DSMC数据训练的任意多项式混沌展开代理模型来表征各参数耦合对电导的影响，结果表明该代理模型在所考察的流动条件与几何构型下均可作为统一模型使用，其中包括未参与训练的规则与不规则截面。

---

## 393. Reliable Model Selection for Positive-Unlabeled Learning, Under Label Bias and Class Imbalance

**arXiv ID:** 2612.28197 | [PDF](https://arxiv.org/pdf/2612.28197v1)

**作者:** Elias Zavitsanos `[一作]` (Institute of Informatics and Telecommunications, NCSR Demokritos), Georgios Paliouras `[通讯]` (Institute of Informatics and Telecommunications, NCSR Demokritos)

**关键词:** `Machine Learning` `Classification` `Data-Centric Learning` `Tabular` `Benchmark`

本文研究了正例-未标注学习（Positive-Unlabeled, PU）中的模型选择问题，即在验证集中仅包含部分已标注正例、而所有负例均未被观测到的情况下进行评估。作者指出，在存在标签偏差和严重类别不平衡的困难场景中，标准评估指标并不可靠，因为它们依赖于不切实际的假设，例如将未标注样本视为负例、假定正例以均匀随机方式被标注，或忽略类别不平衡问题。为克服这些局限，作者提出了代理平均精度（Proxy Average Precision, PAP），这是一种基于逆概率加权的平均精度改进方法，旨在"选择性随机标注"（Selected At Random, SAR）假设下校正标签偏差。在合成数据集上的实验表明，在SAR条件下，标准平均精度及文献中提出的其他指标均无法区分校准良好的模型与有偏差的模型，而PAP则能够成功区分。此外，在十二个基准数据集、不同隐藏正例比例以及十种不同分类器上的真实实验进一步证实，与竞争性指标相比，PAP能够更可靠地识别出性能最优的分类器。

---

## 394. Retrieval-Augmented Memory Is Not Enough: The Monotonic Retrieval Paradox in Long-Term Conversations

**arXiv ID:** 2612.28115 | [PDF](https://arxiv.org/pdf/2612.28115v1)

**作者:** Chi-Jen Wu `[一作]` (Chang Gung University), Jerry Chun-Wei Lin `[通讯]` (Silesian University of Technology)

**关键词:** `Artificial Intelligence` `Retrieval` `Data-Centric Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Sequential` `Benchmark`

本文探讨的问题是：对话有效性是非单调的——后续话语可能使先前作出的承诺失效——而候选项的局部检索支持却是单调的，因为扩展历史记录不会降低某个已存储条目的得分，除非其记录被改写，或评分器读取了取代（supersession）关系。作者将这一失配称为"单调检索悖论"（Monotonic Retrieval Paradox, MRP）：已被取代的承诺丧失了有效性，却仍保留其检索支持，甚至可能排在取代它的新内容之前；作者据此论证，仅依赖相关性的检索路径无法保证当前的有效性，除非取代信息在生成之前被表示并被消费，而这使得负担转移到验证环节，即需要改写所存储的状态。验证被形式化为一个跨越"检测—读出"全过程的、由四个阶段构成的合取式契约，并通过成对干预审计逐阶段加以度量。在实证方面，基于大语言模型的抽取式记忆在写入时能够摆脱得分不变性，并在全部30个单事件条目上正确命中取代标记，但在八关系对话中仍有46%的情形提供了已被取代的值；快照式实验臂则分离出了组合失败问题，表明全部400次修订都进入了存储，但在37次"每一次更新均已标记为答案"的对话中只有2次回答正确；而一个封闭族、单槽位状态机在所有测试深度上均达到100%。作者进一步给出了基于总变差的数据处理论证，确立了一个误差下界：当转录内容不足以确定有效性时，无论上下文长度或存储如何，任何被动式设计都无法消除该误差；作者从两个层面定位这一立场——在显式证据存在时，它属于工程性失败；在证据缺失的真实对话中，它属于规模未经测量的观测性局限——并明确不主张普遍开放语言层面的不可能性。本文还构建了一个带撤回标注的语料库（现有被调研的基准均未提供），并发布了审计协议与生成器。

---

## 395. View-aware Semi-supervised Multi-task Learning Framework for Fetal Cardiac Ultrasound

**arXiv ID:** 2612.28165 | [PDF](https://arxiv.org/pdf/2612.28165v1)

**作者:** Qiujin Wang `[一作]` (Xi'an Jiaotong-Liverpool University), Netzahualcoyotl Hernandez-Cruz `[通讯]` (Xi'an Jiaotong-Liverpool University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Domain Adaptation` `Transformer` `Image` `Biomedical Data` `Ultrasound`

胎儿心脏超声判读由于解剖结构细小、对比度低、胎儿体位变化大、声影干扰以及标注数据稀缺，对半监督学习构成了特殊困难。为应对这些挑战，作者提出了一种视图感知半监督多任务框架（VAST），用于胎儿心脏超声的联合分割与分类，该框架由三个组成部分构成：视图条件解剖掩膜（C1），利用条件二值掩膜限制预测损失并减少解剖上不合理的伪标签；半监督一致性学习（C2），基于弱增强图像上的高置信预测生成伪标签，以监督其强增强对应样本；参数高效编码器适配（C3），对移位窗口U-Net Transformer（UNETR）编码器的查询与值投影应用低秩适配（LoRA）。在Fetus数据集的内部划分上进行评估，并在CARDIUM数据集上进行定性外部评估，结果显示完整的VAST框架取得了79.59%的平均Dice相似系数（DSC）、57.16%的归一化表面Dice（NSD）和0.3598的宏平均F1分数（Macro-F1），而监督基线分别为70.88%、49.49%和0.1993。在三种子渐进式消融实验中，训练期视图掩膜带来了最大的分割增益，完整模型取得了最高的平均Macro-F1，不过在此渐进式设置下LoRA并未带来额外的平均指标增益。作者指出，这些发现刻画了内部验证集上视图感知联合学习的分割—分类权衡特性。

---

## 396. Gae-WAM: Aligning Visual and Action Predictions through Geometric Action Effects

**arXiv ID:** 2612.28177 | [PDF](https://arxiv.org/pdf/2612.28177v1)

**作者:** Zhirui Sun `[一作]`, Yansong Tang `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `World Model` `Vision-Language-Action Model` `Image` `Video` `Multimodality` `Benchmark`

世界动作模型（WAMs）利用未来视觉预测来支持机器人动作学习，然而完整的未来观测包含物体运动、背景和纹理等信息，并非所有信息都与动作选择直接相关。针对动作预测如何在视觉预测中突出任务相关信息这一问题，作者提出了 Gae-WAM，一种通过相机相对的目标投影变化与估计的世界坐标系下目标位移这一共享表示来连接视觉预测与动作预测的 WAM 架构，将这些变化建模为几何动作效应，从而在不显著增加推理开销的情况下，把视觉预测中以物体为中心的信息引入动作端的监督。作者发现几何动作效应建模对机器人操作是有效的，实验表明 Gae-WAM 在多个仿真基准和 Astribot S1 真实世界任务中取得了比其他方法更高的总体成功率，尤其在相机视角和空间构型变化的情况下增益更为明显。针对共享表示和训练目标的消融实验支持了几何参考量与跨分支一致性对操作性能的贡献。

---

## 397. Reduce-Forward: A Semantic Switching Architecture for the Internet of Agents

**arXiv ID:** 2612.28148 | [PDF](https://arxiv.org/pdf/2612.28148v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency` `Agentic AI`

随着智能体被广泛采用，智能体互联网（Internet of Agents, IoA）作为互联网的下一个自然阶段应运而生，它展现出与现有互联网根本不同的特征，并对传统分组交换架构构成了挑战——后者仅关注在语法层面正确传输比特。为解决这一问题，作者提出了一种基于"缩减-转发"（Reduce-Forward）原则的语义交换架构，其目标是在任务推进过程中，最大化任务有效性，使网络能够共同决定哪些信息值得生成、哪些计算值得执行、哪些数据值得传输，同时允许下游网络节点依据原始的验收条件对这些决策进行独立验证。本文主要是一项概念性与架构层面的提案，而非实证评估，并在结尾处概述了基于语义交换架构构建的网络所带来的新的研究机遇。

---

## 398. Rethinking Standard Compliance in the LLM Era

**arXiv ID:** 2612.28136 | [PDF](https://arxiv.org/pdf/2612.28136v1)

**作者:** Joseph Marvin Imperial `[一作]` (National University), Harish Tayyar Madabushi `[通讯]` (University of Bath)

**关键词:** `Computers and Society` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Review/Survey Paper`

本立场论文考察了大型语言模型在工程、医疗、教育和法律等高风险、标准驱动型行业中日益广泛的采用，如何重塑标准合规的整体格局。作者提出了"标准对齐"（standard alignment）这一概念，将其作为一个具有针对性的研究方向，旨在使大型语言模型能够以可验证的方式遵循特定领域的标准；同时提出了关键性与合规能力框架（Criticality and Compliance Capabilities Framework，C3F），作为分析工具，用于评估各类标准的关键性等级，并结合现有文献所反映的前沿大型语言模型的当前合规能力对其进行匹配。论文认为，推进标准对齐对于确保大型语言模型在标准驱动型行业中实现安全、可信的集成至关重要；不过，作为一篇立场论文，它主要是在构建研究议程，而非呈现实证研究结果。

---

## 399. Spike-guided Distillation Enables Energy-Efficient Multimodal Reasoning

**arXiv ID:** 2612.28168 | [PDF](https://arxiv.org/pdf/2612.28168v1)

**作者:** Zinan Liu `[一作]` (Nanyang Technological University), Lin Wang `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Knowledge Distillation` `Computational Efficiency` `Representation Learning` `Robotic Intelligence` `Spiking Neural Network` `Vision Language Model` `Multimodality`

本研究针对在资源受限环境中部署大型视觉-语言模型（VLM）多模态推理能力的难题，提出了SpikeVLM——一种端到端的脉冲引导知识蒸馏框架，将连续的多模态表示转化为基于脉冲神经网络（SNN）的紧凑事件驱动脉冲架构。其核心机制在于稳定各层级间的时间脉冲动态，并将时间聚合的脉冲令牌与教师模型的视觉和语言流形进行显式对齐，从而弥合连续高维VLM嵌入与离散时间脉冲动态之间的表征鸿沟。在多种静态基准和神经形态基准上的评估表明，SpikeVLM在完全基于稀疏突触事件运行的条件下，保留了连续模型高达92.5%的推理性能，仅需原模型4.6%的参数量，并将能耗降低了84.3%。上述结果表明，从稠密同步矩阵乘法向稀疏事件驱动计算的结构转变，为将高能效神经形态感知融入具身智能与边缘机器人应用提供了一条可行路径。

---

## 400. DAS-Sim2Real: A Decoupled Actuator--Spring Sim2Real Framework for Reinforcement Learning with High-Reduction-Ratio, Low-Stiffness Series Elastic Actuators

**arXiv ID:** 2612.28140 | [PDF](https://arxiv.org/pdf/2612.28140v1)

**作者:** Manabu Endo `[一作]` (Sony Interactive Entertainment), Norio Nagatsuka `[通讯]` (Sony Interactive Entertainment)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Domain Adaptation` `Reinforcement Learning` `Time Series`

强化学习已显著提升足式机器人的运动控制能力，但对于配备低刚度串联弹性驱动器（SEA）的机器人而言，仿真到实物的迁移仍然困难，因为弹簧的大幅变形会在驱动器侧与关节侧运动之间造成显著差异。作者提出DAS-Sim2Real，一种解耦的驱动器—弹簧仿真到实物迁移框架，融合了高增益驱动器空间控制、驱动器—弹簧解耦建模以及相应的策略动作与观测设计。在该解耦表示中，闭环驱动器动力学被建模为带时延的二阶系统，而弹簧扭矩则通过胡克定律由弹簧变形量计算得到。对全部三种被测SEA的适用性评估表明，足部接触与足部悬空两种条件下驱动器响应的归一化均方根差异仅为0.76%–2.63%，且由单个SEA单元辨识出的模型可在三个相同单元之间原样复用、无需重新调整。完全在仿真中训练的策略在三自由度单腿机器人上进行的三次5秒硬件实验中均实现了连续跳跃，平均腾空时间分别为151、153和156毫秒；而忽略所辨识闭环驱动器动力学的理想驱动器消融实验在三次实验中均无法维持连续跳跃，这表明DAS-Sim2Real在所测试的低刚度SEA平台上实现了零样本仿真到实物迁移。

---

## 401. SeaRaV: A Maritime Radar-Vision Benchmark and a Radar-Centric Fusion Framework for Vessel Detection

**arXiv ID:** 2612.28132 | [PDF](https://arxiv.org/pdf/2612.28132v1)

**作者:** Kun Zuo `[一作]` (Sun Yat-sen University), Chenqiang Gao `[通讯]` (Sun Yat-sen University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Data-Centric Learning` `Multimodality` `Benchmark`

海上雷达-视觉目标检测融合了航海雷达与视觉相机以实现广域感知，但目前缺乏具有显式目标级对应关系的大规模数据集，跨异构模态与视角的船舶联合检测与关联仍然极具挑战。为解决这些问题，本文提出了SeaRaV基准数据集，其中包含在仿真环境中采集的22,744个唯一同步样本以及151,854个目标级雷达-视觉对应关系，涵盖多样化的海上场景与观测条件，并包含不同距离和尺度的船舶目标。本文提出了一种几何引导的以雷达为中心的融合框架，该框架从雷达观测初始化共享查询，并利用雷达-相机几何关系整合对应的视觉特征，通过成对标注联合监督每个共享查询以预测两种模态下的对应船舶框。在SeaRaV及真实场景数据集上的综合实验验证了该基准的价值以及所提框架的有效性。

---

## 402. Localized Probabilistic Conformal Prediction in the Space of Shapley Profiles

**arXiv ID:** 2612.28204 | [PDF](https://arxiv.org/pdf/2612.28204v1)

**作者:** Vincent Lemaire `[一作]` (Orange Research), Fabrice Clérot `[通讯]` (Orange Research)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Safty and Privacy` `Tabular`

这项探索性研究考察了将概率保形预测的校准在Shapley解释轮廓空间中进行局部化，而非在原始协变量空间中进行，其中以分类器估计的概率作为非一致性分数，并以Shapley贡献值来度量观测样本之间的邻近程度，从而用于选择或加权校准数据。研究在十八个数据集上评估了三种在该解释空间中实现局部化的方法：基于固定K-medoids区域的校准（提供以训练数据为条件的局部保证）、自适应k近邻邻域，以及采用指数核的连续加权。这些方法与全局校准、类条件校准以及基于Khiops对变量进行预处理后构建的指数核进行了比较。在十八个数据集上，全局方法表现出稳健且紧凑的基准特性，取得了最小的平均集合规模、最高的单元素率，且覆盖率接近目标水平，尤其在已经良好可分的数据集上难以被超越。局部化方法降低了平均覆盖不足并提升了单元素预测的准确率，但代价是预测集通常更大、单元素率更低。比较两种指数核可以发现，相较于仅对变量进行有监督预处理，Shapley几何结构增强了覆盖率并限制了空集的出现，而后者在紧凑性方面仍略占优势。

---

## 403. A Few Experts Suffice: Near-Optimal (Private) Online Learning with Limited Subscriptions

**arXiv ID:** 2612.28113 | [PDF](https://arxiv.org/pdf/2612.28113v1)

**作者:** Hilal Asi `[一作]` (Apple), Kunal Talwar `[通讯]` (Apple)

**关键词:** `Machine Learning` `Optimization` `Safty and Privacy`

本文研究了在在线预测的专家建议问题中，学习者为实现近似最优的 regret 需要订阅多少个不同的专家。在 T 轮、N 个专家的情形下，乘积权重等标准算法相对于事后最优专家可实现最优的 regret O(√(T log N))；学习者可以观察到所有专家，但只能遵循其所订阅的专家，并可自由切换。关于有限切换的经典结果表明，Õ(√T) 次订阅足以应对遗忘型（oblivious）对手，但作者证明所需的订阅数量要少得多：他们给出了一个高效算法，仅订阅 polylogarithmically 多个专家即可对任意遗忘型对手实现 Õ(√T) 的 regret，尽管近似最优的 regret 需要多项式多次的切换。一个互补的下界表明，即便只是为了获得次线性 regret，也必然需要 Ω(log N) 次订阅。作为一个应用，作者确定了差分隐私在线预测在遗忘型对手下的最优 regret（精确到 polylogarithmic 因子），提出了一个 ε-差分隐私算法，其期望 regret 为 Õ(√T + 1/ε)，这与即使在近似差分隐私、随机损失情形下成立的某个下界相匹配，从而表明对于隐私在线预测而言，即使在纯差分隐私下，遗忘型对手也并不比随机型对手更难。同样的 regret 界在固定维度的差分隐私在线凸优化中同样可以达到，从而在 polylogarithmic 因子意义下解决了其最优速率问题。

---

## 404. Diversity and Multiplexing in MIMO ISAC

**arXiv ID:** 2612.28202 | [PDF](https://arxiv.org/pdf/2612.28202v1)

**作者:** Yinuo Du `[一作]` (Tsinghua University), Yuan Shen `[通讯]` (Tsinghua University)

**关键词:** `Information Theory` `Optimization` `Physics Related`

本文研究了MIMO通感一体化（ISAC）系统中感知性能、译码可靠性与通信速率三者之间三方折中这一尚未解决的问题，其中感知与通信需竞争共享资源。作者将经典的自由度-复用增益折中（DMT）框架——该框架通常借助高信噪比分析刻画MIMO通信中可靠性与速率之间的折中——拓展至流形约束码本的情形，因为感知需求对码字施加了几何约束，使得基于欧氏空间的DMT分析不再适用。在感知最优场景下，码字被限制于广义Stiefel流形上，作者通过中断概率分析与 Haar 随机编码推导了感知约束DMT的逆命题界与可达界；当块长足够大时，两界相互吻合，从而精确给出了实现最优感知所导致的自由度增益与复用增益损失。随后，作者将分析推广至松弛的感知约束情形，建立了感知-自由度-复用增益三方折中（SDMT），用以刻画自由度与复用增益随不同感知需求的变化规律，并在大块长区间内推导出了相匹配的逆命题界与可达界。综上，这些结果从自由度与复用增益的视角，对感知与通信的三方折中给出了全面的高信噪比刻画，并通过两个案例研究说明了其实际意义。

---

## 405. IT-RAP: Image Transformation-Robust Adversarial Perturbation for Deepfake Defense Through Reinforcement Learning

**arXiv ID:** 2612.28184 | [PDF](https://arxiv.org/pdf/2612.28184v1)

**作者:** Kihyun Seol `[一作]` (Korea Advanced Institute of Science and Technology), Sunggon Kim `[通讯]` (SeoulTech)

**关键词:** `Computer Vision and Pattern Recognition` `Adversarial Attack` `Safty and Privacy` `Optimization` `Reinforcement Learning` `Image`

本文研究了这样一个问题：为主动防御深度伪造生成而设计的对抗扰动在经历常见图像变换时会失效，其根本原因在于现有方案仅关注空间域（像素级）扰动，而图像变换同时作用于空间域和频率域。为克服这一局限，作者提出了 IT-RAP（图像变换鲁棒对抗扰动）框架，该框架采用深度强化学习来学习一种鲁棒的多域扰动策略，其动作空间为涵盖空间域与频率域的混合动作空间，从而使智能体能够发现最优的扰动策略，提升对图像变换的鲁棒性。大量实验表明，IT-RAP 能够有效破坏深度伪造，在包括无变换情形在内的六种条件下平均成功率达到 64.5%。

---

## 406. ST-ICL: Spatiotemporal In-Context Learning from Demonstrations for Robotic Manipulation

**arXiv ID:** 2612.28200 | [PDF](https://arxiv.org/pdf/2612.28200v1)

**作者:** Yiding Tian `[一作]` (Xiamen University), Yan Huang `[通讯]` (University of Chinese Academy of Sciences)

**关键词:** `Robotics` `Robotic Intelligence` `Meta Learning` `Optical Flow` `Image` `Sequential` `Benchmark`

将机器人操作策略迁移到新任务通常需要额外的数据采集与训练，而上下文内学习（in-context learning）则能够仅凭单次演示实现适应，无需针对特定任务的训练，但要从演示中提取与任务相关的信息，需要同时理解其时间结构与空间内容。为此，作者提出了 ST-ICL，一种时空上下文内学习方法，它训练策略在执行过程中利用演示上下文，采用时间对齐（Temporal Alignment）将当前执行阶段与相关的演示片段进行匹配，并采用运动引导感知（Motion-Guided Perception）通过光流突出与运动相关的区域。作者还构建了 RoboCasa-ICL 基准，用于评估在已见任务组件的新组合以及未见物体或放置目标情境下的上下文内泛化能力。ST-ICL 在已见任务和未见任务上均取得最佳性能，在未见任务上达到 28.9% 的平均成功率，比最强基线高出 7.3 个百分点。在 Franka Research 3 机器人上的真实世界实验中，ST-ICL 在未见任务上取得 65.0% 的成功率，优于 π₀.₅ 的 42.5%。

---

## 407. FlexNM: Adaptive Sparse Planes for Semi-structured LLM Compression

**arXiv ID:** 2612.28182 | [PDF](https://arxiv.org/pdf/2612.28182v1)

**作者:** Meng Li `[一作]` (Nanjing University of Science and Technology), Jian Cheng `[通讯]` (Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

大语言模型面临巨大的存储与计算开销，尽管半结构化的 N:M 稀疏性在压缩与高效执行之间提供了实用的折衷方案，但现有大多数免训练 N:M 方法将权重选择局限于预定义稀疏模式下的局部组内，忽视了模型全局的容量异质性以及在局部掩码下被剪枝权重的潜在重要性。为解决这一问题，本文提出 FlexNM，一个免训练的互补双平面框架，用于全局 N:M 稀疏容量分配。FlexNM 从初始剪枝掩码出发，将每个稠密功能单元分解为两个互补的 N:M 稀疏平面，并利用在小规模校准集上计算的结构化梯度的二阶矩来估计基础平面的重要性和其互补平面的条件重要性，进而在资源约束下全局分配完整的稀疏平面，从而在保持规则局部 N:M 模式的同时，通过非均匀分配实现灵活的模型级稀疏化。FlexNM 仅负责全局容量分配，基础剪枝器仍可在由此得到的配置下执行其原有的局部掩码选择与权重处理。在 LLaMA-2、LLaMA3 和 Qwen 模型上的实验表明，FlexNM 能够持续提升具有代表性的 N:M 基础剪枝方法，在与分布变换方法结合时带来额外增益，并在所评估的设置下相较于现有自适应稀疏方法取得了更优的精度—稀疏度折衷。

---

## 408. CrossViewReasoner: Spatial Reasoning for Active Perception

**arXiv ID:** 2612.28172 | [PDF](https://arxiv.org/pdf/2612.28172v1)

**作者:** Zhongyao Tuo `[一作]` (ShanghaiTech University), Yujiao Shi `[通讯]` (ShanghaiTech University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Autonomous Driving` `Robotic Intelligence` `Data-Centric Learning` `Transformer` `Supervised Fine-Tuning` `Prompt Engineering` `Vision Language Model` `Simultaneous Localization and Mapping` `Image` `Multimodality` `Sequential` `Benchmark`

大规模户外环境中的视觉定位与三维重建可从地面与空中互补观测中获益，然而现有方法主要在固定采集的图像集合上进行推理，很少利用主动获取更多证据的机会。本文研究了基于三维锚定的空间推理能否引导智能体判断下一步应在何处进行观测，并提出了CrossViewReasoner框架，该框架通过一个名为CrossView3D的层次化问答数据集学习跨视角空间推理。CrossView3D在三个层次上提供监督信号：局部视觉结构、跨视角物理实体关联以及全局空间关系。本文在CrossView3D上对视觉语言模型进行微调，所得能力仅通过任务特定的提示即可迁移至主动感知，无需额外的视点规划监督或任务特定的参数更新。本文研究了两项下游任务：跨视角主动定位（模型选择或预测一个附加视点以改进相对位姿估计）与主动重建（模型反复获取信息量高的观测以改善场景覆盖与重建质量）。在独立的SpatialUAV基准上的实验验证了所学空间推理能力的可迁移性，进一步结合多种几何位姿估计方法、CARLA仿真以及真实校园场景的评估表明，同一个微调后的视觉语言模型能够引导不同的视点规划接口与序贯观测采集过程。

---

## 409. Aero3R: Geo-Visibility-Aware Context Construction for Reliable Large-Scale UAV Reconstruction

**arXiv ID:** 2612.28162 | [PDF](https://arxiv.org/pdf/2612.28162v1)

**作者:** Wenjie Wang `[一作]` (Dalian University of Technology), Lu Zhang `[通讯]` (Dalian University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Simultaneous Localization and Mapping` `Image` `Benchmark`

本文研究了将前馈式视觉几何模型扩展至大规模无标定无人机图像集时保持几何一致性的难题：现有策略要么降低全局多视角推理的计算开销，要么将图像分解为较小子集，但都难以保证复杂无人机场景中跨上下文的一致性。作者提出了Aero3R，一种地理可见性感知的上下文构建框架，通过联合利用地理先验与视觉证据来估计无序无人机观测之间的地理可见性关系，从而将观测组织为连贯且容量受限的推理上下文。这些上下文由冻结的前馈式几何模型独立重建，随后通过共享观测进行整合以实现全局拼接，无需修改底层重建骨干网络，也无需额外训练。在三个无人机重建基准上的实验表明，Aero3R在不同前馈式几何骨干网络上均能持续提升重建质量，并实现了大规模图像集的可扩展重建。

---

## 410. Audio-NSP: Data-Centric Semi-Autoregressive Generation for Large Audio-Language Models

**arXiv ID:** 2612.28142 | [PDF](https://arxiv.org/pdf/2612.28142v1)

**作者:** Liang Cao `[一作]` (Shenzhen International Graduate School, Tsinghua University), Haifeng Hu `[通讯]` (Tencent)

**关键词:** `Sound` `Generation` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Audio` `Text` `Multimodality`

大型音频-语言模型（LALMs）由于对长音频序列进行自回归解码而面临较高的推理延迟。为解决这一问题，本文提出了Audio-NSP（Next Sequence Prediction，下一序列预测）框架，该框架仅通过以数据为中心的有监督微调，即可在预训练的LALMs中实现半自回归并行生成，无需任何架构上的改动。该方法利用分块注意力机制重构训练序列，从而允许多个词元的同时预测。然而，将该范式应用于音频时会暴露出一个解码困境，其根源在于确定性文本词元与高度可变的音频词元之间的熵差异；为了解决这一问题，本文提出了一种模态感知的动态截断策略，对文本施加严格的阈值、对音频施加宽松的阈值，从而在保持生成保真度的同时，避免模型退化为单步解码。实验结果表明，Audio-NSP可实现高达3.42倍的加速，同时在生成质量上显著优于多词元预测（Multi-Token Prediction）基线方法。

---

## 411. ViViTac: A Gripper with Vision, Vibration, and Tactile Sensing for Operating Hinged Tools

**arXiv ID:** 2612.28134 | [PDF](https://arxiv.org/pdf/2612.28134v1)

**作者:** Junhao Gong `[一作]` (Shenzhen International Graduate School, Tsinghua University), Wenbo Ding `[通讯]` (Shenzhen International Graduate School, Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Object Detection` `Image` `Multimodality` `Audio`

操作无固定装置的可铰接工具（如剪刀和钳子）需要驱动旋转手柄，同时跟踪工具几何形状、力臂长度和行程进度。ViViTac 是一种线性驱动的多模态夹爪，它通过柔性叉形槽驱动铰接工具，并在手指内部对其进行感知：反射膜将每一帧相机图像分割为两个触觉垫视图和一个视觉视图，安装在电路板上的麦克风则记录结构传导振动。拾取工具后，成对的视觉视图用于识别工具，触觉探测用于估计手柄长度以建立平面铰链模型，而在每次闭合过程中，振动传感可检测剪切事件，从而停止行程并设定下一次进给量和旋转中心。在五种剪刀上的实验表明，该系统在测试中达到 98.1% 的识别准确率，手柄长度的平均绝对误差为 1.11 毫米，在 80 次试验中检测到 70 次剪切事件中的 69 次且无误触发；在每种配置各 50 次八层剪切试验中，其成功率达到 88%，而移除视觉、触觉探测或振动中的任一模态后成功率最高仅为 18%。在九种未见过的工具上，手柄长度误差为 2.55 毫米，同一套抓取与旋转规律还能驱动直柄钳拧下螺母。

---

## 412. Ungrounded Spans and Unverified Claims: Auditing and Aligning Explain-then-Decide Models for Partial Audio Deepfake Detection

**arXiv ID:** 2612.28147 | [PDF](https://arxiv.org/pdf/2612.28147v1)

**作者:** Yunlong Wang `[一作]` (Institute of Acoustics, Chinese Academy of Sciences), Pengyuan Zhang `[通讯]` (Institute of Acoustics, Chinese Academy of Sciences)

**关键词:** `Sound` `Classification` `Anomaly Detection` `Explainability and Interpretability` `Reinforcement Learning from Human Feedback` `Transformer` `Reinforcement Learning` `Supervised Fine-Tuning` `Audio` `Multimodality` `Benchmark`

部分语音深度伪造检测的标准指标并未评估模型能否识别出报告位置与实际篡改位置之间的不一致。作者对两种"先解释后决策"的音频-语言模型VeriSpoof和ThinkOmni进行了审计，发现尽管在最后一层音频token表征上训练的线性探针能够区分被篡改区域与未被篡改区域，但模型输出的带时间戳报告却严重不可靠：在PartialSpoof数据集上，即使首个持续至少200毫秒的篡改出现在150毫秒之后，仍有超过91%的带时间戳报告将首个篡改起点定位在录音起始处50毫秒以内，且伪造分数在更大程度上取决于模型是否声称存在篡改，而非篡改被定位在何处。为评估并提升解释的可靠性，作者将定位重叠度与对所声称区间的验证相结合，采用配对测试方法：在真实语音中的两个位置分别插入伪造片段，要求模型对正确位置的声称得分高于对错位位置的声称得分；在一项白盒研究的指导下，他们在冻结声学编码器的情况下训练低秩适配器，先用分组相对策略优化（GRPO）训练定位，再用反事实监督训练验证。GRPO在两个模型上都改善了定位效果，使VeriSpoof在PartialSpoof上的平均交并比从0.177提升至0.438，翻了一倍以上；但在反事实训练之前，两个模型仍然接受了全部488条错位声称，训练后VeriSpoof降至60条、ThinkOmni降至190条。在同一说话人不相交的划分上与单阶段基线相比，两阶段对齐在改善定位的同时保持或降低了语句级等错误率，配对排序准确率对VeriSpoof从12.5%升至98.0%，对ThinkOmni升至84.5%；在ADD 2023 Track 2的一个子集上，两个模型无需进一步训练即达到84.0%，而此前分别为2.0%和3.0%。

---

## 413. RootReasoner: Root Cause Analysis with Self-Rectified LLMs

**arXiv ID:** 2612.28117 | [PDF](https://arxiv.org/pdf/2612.28117v1)

**作者:** Pengcheng Zhang `[一作]` (Singapore Management University), Guansong Pang `[通讯]` (Singapore Management University)

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Optimization` `Explainability and Interpretability` `Transformer` `Large Language Model` `Chain-of-Thought` `Time Series` `Text`

大语言模型在对异构多源遥测数据进行推理、并在长时间跨度上整合诊断证据以完成根因分析（RCA）时表现不佳，往往缺乏准确故障诊断所依赖的可靠推理过程。虽然大规模人工标注的推理数据可用于使大语言模型适配RCA任务，但生成此类监督数据的成本极高。为解决这一问题，本文提出了RootReasoner，一个大语言模型推理框架，它将RCA结构化的推理链与基于细粒度分布优化的自我修正相结合。该框架的基础包括：一种面向RCA的推理链思维模式，将长时间跨度、异构遥测数据上的推理分解为一系列渐进且可跨系统迁移的阶段；以及一种自我修正机制，在整个生成推理轨迹上直接优化词元级分布，以确保推理执行的可靠性。这两个组件共同提供了一种无需人工标注推理数据即可实现可靠RCA推理的原则性方法。在来自不同RCA领域的四个数据集上进行的大量实验表明，RootReasoner在根因诊断与定位方面显著优于传统方法及基于大语言模型的方法，在定位准确率、类型准确率和宏平均F1上分别平均提升16.96%、27.05%和23.98%。

---

## 414. Improving Model Expressivity and Speaker Matching in Low-Latency Voice Conversion

**arXiv ID:** 2612.28111 | [PDF](https://arxiv.org/pdf/2612.28111v1)

**作者:** Anders R. Bargum `[一作]` (Aalborg University), Cumhur Erkut `[通讯]` (Aalborg University)

**关键词:** `Sound` `Computational Efficiency` `Representation Learning` `Audio`

本文研究了在轻量级计算约束下实现零样本实时语音转换中高说话人相似度的难题，认为其困难源于模型表达能力不足以及无法在严格延迟要求下捕获全面的说话人相关信息。作者提出了一种实时语音转换框架，该框架通过激励信号显式地补充丢失的韵律信息，并将互补信息融合到常规的全局说话人嵌入中，同时在训练过程中采用编码器特定的信息扰动策略以确保特征解耦的鲁棒性。该方法在低延迟约束下保持了因果推理要求，并保留了韵律和语言内容。实验评估表明，该方法在说话人匹配指标上优于当前最先进的实时基线方法。

---

## 415. Graft: Scaling Gaussian Splatting Training through Gradient Factorization

**arXiv ID:** 2612.28181 | [PDF](https://arxiv.org/pdf/2612.28181v1)

**作者:** Sungju Kim `[一作]` (Yonsei University), Daehoon Kim `[通讯]` (Yonsei University)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Gaussian Splatting`

本文研究了利用主机端卸载（host offloading）突破GPU显存容量限制以扩展三维高斯泼溅（3DGS）训练的难题。现有系统如GS-Scale和CLM由于全梯度传输和粗粒度同步，存在严重的GPU计算空闲问题——在2820万高斯场景、批大小为1和8时，一个训练步中分别有79.8%和48.8%的时间GPU处于空闲状态。作者提出了Graft，一种主机卸载系统，它利用了稀疏3DGS训练中逐图元（per-primitive）的依赖结构，将每个视角的外观梯度从48个FP32值压缩至6个，并把梯度重建与主机端优化器更新相融合以最小化主机内存流量，同时将主机端更新与反向计算重叠、将首次使用时的外观恢复与随后的前向传播重叠。在最多包含3940万高斯的六个场景上的评估表明，在相同批大小下，Graft相比GS-Scale实现了3.27倍的几何平均吞吐加速，相比CLM实现了1.87倍的几何平均吞吐加速，且未引入过期更新、未改变优化器语义，同时保持了相当的GPU显存占用和渲染质量。

---

## 416. Coherent but Misleading: Benchmarking Harmful Intent Reasoning in Reframed Multimodal News

**arXiv ID:** 2612.28186 | [PDF](https://arxiv.org/pdf/2612.28186v1)

**作者:** Junfei Zhang `[一作]` (National Key Laboratory of Big Data and Decision, National University of Defense Technology), Xiang Zhao `[通讯]` (National Key Laboratory of Big Data and Decision, National University of Defense Technology)

**关键词:** `Computation and Language` `Classification` `Safty and Privacy` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality` `Benchmark`

本文关注多模态虚假信息检测中的一类难题——重构式（reframing）操纵：真实的新闻图文对经过最小化且协同一致的编辑，使两种模态共同支撑一个误导性叙事，而非通过凭空捏造或跨模态不一致来实现。作者提出了IMDisBench，一个包含10,000组以人为中心的新闻图文对的基准，用于误导性检测与有害意图归因，其中一半的样本经由一套协同流水线进行改写，注入了取自某一新闻意图框架的四类有害意图之一。在标准提示设置下对九个开放权重多模态大语言模型进行评测后发现，模型大多默认给出"非误导"的预测；并且在其中六个模型上，图文联合输入在两项任务上的表现反而不及纯文本输入，这表明模态之间的一致性本身构成了对嵌入有害意图的伪装。研究还发现，反事实意图中和提示主要对能力足够强的模型有益，而针对文本侧与图像侧的人工痕迹控制实验则表明，模型的预测反映的是被注入的意图，而非生成器留下的痕迹。此外，在IMDisBench上微调后的模型能够有效迁移到真实世界的虚假信息基准上，说明模型对有害框架的敏感性可以泛化到不同类型的操纵手段。

---

## 417. A Comparative Study of Geminate Duration in Arabic: Mandarin Speakers' Production Patterns

**arXiv ID:** 2612.28169 | [PDF](https://arxiv.org/pdf/2612.28169v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Audio`

本研究考察了以阿拉伯语为第二语言的普通话使用者如何产出双辅音（geminate consonants）。双辅音是阿拉伯语中区分词汇意义的关键音系特征，其时长通常为单辅音的两倍，这种时长对立是主要的区别性特征。由于普通话主要依靠声调而非时长线索来实现语义区分，双辅音对以普通话为母语的学习者构成了特殊困难，而且双辅音往往还会影响相邻元音的时长，即缩短 preceding 元音或延长 following 元音。研究结果显示，无论是辅音还是元音的产出，普通话使用者都未能再现阿拉伯语母语者的时长模式；具体而言，普通话使用者产出的单辅音时长长于阿拉伯语母语者。这些发现凸显了语音产出中的跨语言困难，并对面向普通话学习者的阿拉伯语语音教学具有启示意义。

---

## 418. GoWAM: World Action Models with Subgoal Imagination

**arXiv ID:** 2612.28160 | [PDF](https://arxiv.org/pdf/2612.28160v1)

**作者:** Jindi Lv `[一作]` (Sichuan University), Zheng Zhu `[通讯]` (GigaAI)

**关键词:** `Robotics` `Robotic Intelligence` `Knowledge Distillation` `Computational Efficiency` `World Model` `Vision-Language-Action Model` `Image` `Video` `Multimodality` `Sequential`

世界动作模型（World Action Models, WAMs）通过联合预测未来视觉动态与机器人动作，为机器人操作提供了一种颇具前景的范式，但在长时程任务中其进度感知能力有限，因为预测环境如何演化并不必然意味着机器人应达到何种状态才能完成当前子任务。为解决这一问题，GoWAM 将子目标想象引入目标感知的世界动作模型中，联合预测短时程未来帧与子任务完成状态，使局部动态预测得到目标导向视觉监督的补充。该方法进一步引入子任务结构化的历史记忆以刻画任务进度，并采用联合视频-动作自蒸馏将记忆条件化知识迁移至无记忆的学生模型，从而在推理阶段无需历史记忆或视频推演即可高效预测动作。在 LIBERO-Plus 和 RoboDojo 上的实验表明，该方法在无需机器人数据预训练的情况下即具备竞争力，其中在 RoboDojo 上取得 10.64 的平均得分；在三项真实世界操作任务中，GoWAM 的总体成功率达到 90%。值得注意的是，在一项涉及可形变物体的、包含 20 个子任务的具有挑战性的高手提包整理任务中，GoWAM 的成功率比经过机器人数据预训练的 π0.5 高出 50 个百分点。

---

## 419. Acoustic-Video Perception for Robot Manipulation with Occluded Contact Dynamics

**arXiv ID:** 2612.28126 | [PDF](https://arxiv.org/pdf/2612.28126v1)

**作者:** Daehwa Kim `[一作]` (University of California Berkeley), Ken Goldberg `[通讯]` (University of California Berkeley)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Image` `Video` `Audio` `Multimodality`

本文研究了机器人操作任务中被遮挡的接触动力学这一挑战，即物体与环境之间的表面接触在视觉观测中天然不可见。作者提出使用一种低成本的声学相机，借助麦克风阵列波束成形技术，将声音沿时间定位到RGB相机的二维图像平面上，从而生成一种空间对齐的表示，称为"声学视频"（Acoustic Video）。作者开发了两种策略训练方法——AV-Attention和AV-History，均采用仅编码器的Action Chunking Transformer来利用这一多模态输入。在五项富含接触的操作任务上的实验表明，与纯视觉基线方法以及传统的单通道音频方法相比，声学视频可将任务成功率平均提升21.0%，任务进度平均提升16.1%。

---

## 420. SkyVGGT:Joint Metric 3D Reconstruction from Aerial Images and Satellite Maps

**arXiv ID:** 2612.28188 | [PDF](https://arxiv.org/pdf/2612.28188v1)

**作者:** Jingfeng Wang `[一作]` (Northwestern Polytechnical University), Dandan Ma `[通讯]` (University of Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Representation Learning` `Domain Adaptation` `Transformer` `Contrastive Learning` `Neural Radiance Field` `Gaussian Splatting` `Image` `Multimodality` `Point Cloud` `Benchmark`

五个完整且新颖的研究构想

基于对 SkyVGGT 论文的深入剖析，我提出了五个兼具新颖性、完整性与可执行性的研究方向，每个方向均针对该论文尚未覆盖的空白或可拓展维度，且彼此之间保持清晰的差异化定位。该论文的核心在于利用名为 SkyVGGT 的模型，结合名为 AeroSat3D 的基准数据集，实现航拍图像与卫星地图的联合三维重建，其关键要素包括跨模态融合（航拍图像与卫星地图）、地形校正地图中高度依赖的建筑位移、按模态分别进行的早期特征适配与后期共享的几何推理、连接透视航拍几何与卫星表面的"拟合桥接"、由卫星地面采样距离（GSD）提供的物理尺度，以及在1/2/4/6种视角数量下的评估。

**构想一：多时相四维城市重建。** SkyVGGT 处理的是静态三维重建问题，而城市环境本质上是动态演变的——建筑被新建、拆除或改造，道路被拓宽，植被被清除。现有方法尚无法从多时相的卫星与航拍观测中联合重建城市的四维（三维加时间）变化，而这一能力对城市监测、灾害评估与可持续发展规划具有重大价值。核心方法是在 SkyVGGT 的跨模态架构基础上引入时间维度作为第四轴：设计时序注意力模块，将不同时间戳的卫星观测与相应航拍视图联合编码，并通过变化检测头识别建筑的新增、消失与形变。关键挑战在于不同时期的航拍视角可能完全不同，且卫星地图的配准误差会随时间累积。可借鉴 SkyVGGT 的"拟合桥接"思想并将其扩展为时序桥接——一个可学习的时变位移场，用于补偿不同时期地形校正地图中高度依赖的建筑位移。训练策略上可采用对比学习对齐同一位置不同时期的特征表示，并利用变化检测伪标签进行自监督预训练。预期贡献包括：首个能够从多源跨模态观测中联合重建城市四维变化的框架、解决多时相配准问题的时序桥接机制，以及一个包含多时相卫星与航拍配对数据的基准数据集。可执行性较高，因为多时相卫星影像（如 Sentinel-2、PlanetScope）与历史航拍数据（如城市开放数据）均可获取，SkyVGGT 的架构提供了明确的技术起点，时序扩展在工程上可行；主要风险在于多时相航拍数据的获取与标注成本。

**构想二：不确定性感知的跨模态三维重建。** SkyVGGT 的点云回归输出是确定性的，但在实际应用中重建的不确定性至关重要。当航拍视角被遮挡、卫星分辨率不足或建筑高度位移模型失准时，重建结果的可靠性会显著下降，而缺乏不确定性量化将误导下游的城市规划决策。核心方法是在 SkyVGGT 架构中嵌入贝叶斯深度学习框架，具体采用变分推断或蒙特卡洛 Dropout 近似后验分布。关键创新在于设计跨模态不确定性传播机制：卫星地图的地面采样距离提供物理尺度的先验不确定性，而航拍视图的数量与质量直接影响几何推理的置信度。可构建异方差不确定性头，为每个重建的三维点输出一个不确定性椭球，并通过证据深度学习将不确定性分解为认知不确定性（模型不确定性）与偶然不确定性（数据噪声）。此外可引入保形预测以提供分布无关的覆盖率保证，这对安全关键应用尤为重要。预期贡献包括：首个为跨模态城市三维重建提供逐点不确定性估计的框架、将卫星分辨率与航拍视角数量等输入条件与重建不确定性显式关联的跨模态不确定性传播机制，以及分布无关的覆盖率保证。可执行性为中高，贝叶斯深度学习技术已相对成熟，但适配到跨模态几何推理架构需要仔细设计；主要挑战在于不确定性估计的校准，需要设计合适的评估指标（如期望校准误差、覆盖率—宽度曲线）来验证不确定性估计的质量。

**构想三：语言引导的跨模态三维重建。** SkyVGGT 仅依赖视觉模态（航拍图像与卫星地图）进行重建，忽略了城市中丰富的语义信息。OpenStreetMap（OSM）等众包地图数据包含建筑轮廓、高度标注与功能类别等结构化信息，自然语言描述（如"这是一栋五十层的玻璃幕墙办公楼"）也能提供有价值的先验。将这些语言或结构化模态与视觉模态融合，可显著提升重建的语义一致性与几何精度。核心方法是设计三模态融合架构：处理航拍图像与卫星地图的视觉编码器、处理文本描述或 OSM 结构化数据的语言编码器，以及跨模态注意力融合模块。关键机制是"语义—几何桥接"：语言模态提供建筑高度、用途、层数等先验知识，通过交叉注意力机制注入几何推理过程，从而约束高度位移模型的拟合。例如，当 OSM 标注某建筑为"住宅，三层"时，该信息可直接约束重建的高度范围并减少歧义。技术路线上可采用 CLIP 风格的对比学习对齐语言嵌入与视觉特征，同时设计模态缺失鲁棒机制，使模型在语言信息不可用时能优雅退化至双模态模式。预期贡献包括：首次将语言或结构化地图数据作为第三模态引入跨模态三维重建、利用语言先验约束几何推理的语义—几何桥接机制，以及一个包含语言描述、OSM 数据与视觉观测的三模态基准数据集。可执行性为中等，OSM 数据在部分城市覆盖良好但全球分布不均，自然语言描述需人工标注或从文本语料中提取；主要风险在于语言模态与几何模态的融合可能引入噪声，需仔细设计融合策略以避免负迁移。

**构想四：自监督跨模态几何对齐。** SkyVGGT 依赖有标注的三维地面真值（来自 Sat3D 的卫星观测与标签）训练桥接模块，然而高质量三维标注的获取成本极高且在许多地区不可用。能否仅通过跨模态的几何一致性约束（无需三维标签）学习航拍与卫星之间的桥接？这将极大扩展方法的适用范围。核心方法是设计自监督学习框架，利用以下一致性约束隐式学习跨模态桥接：其一，多视角一致性，即同一建筑从不同航拍视角观测到的几何应与卫星地图中的建筑轮廓一致；其二，光度一致性，即航拍图像中的建筑表面颜色应与卫星地图中的光谱特征对应；其三，尺度一致性，即卫星 GSD 提供的物理尺度应与航拍视图中的透视尺度一致。具体可构建跨模态循环一致性损失：从航拍视图预测卫星表面，再由预测的卫星表面反推航拍视图，要求循环一致。同时可利用神经辐射场（NeRF）或三维高斯泼溅（3DGS）作为隐式三维表示，通过可微渲染将航拍视图的几何约束反传至卫星表面预测。为避免退化解，可引入仅覆盖少量区域的轻量级三维标签集作为锚点，采用半监督学习策略。预期贡献包括：首个无需密集三维标签的跨模态城市三维重建方法、跨模态循环一致性损失与可微渲染驱动的对齐机制，以及对自监督桥接可在少量标签锚点下达到接近全监督性能的证明。可执行性为中低，技术挑战较大，自监督几何对齐容易陷入退化解，需精心设计损失函数与训练策略；可微渲染（NeRF/3DGS）计算成本较高，但近年来的加速技术（如 3DGS 的实时渲染）使其可行，半监督策略（少量标签加大量无标签数据）是务实的折中方案。

**构想五：跨行星跨视角重建。** SkyVGGT 的核心思想——将地面视角（航拍）与轨道视角（卫星）进行联合三维重建——具有超越地球应用的普适性。在火星探测中，轨道器（如 MRO、HiRISE）提供高分辨率轨道影像，而漫游车（如 Perseverance、Curiosity）提供地面全景图像，两种视角的几何差异（轨道器的近似正交投影与漫游车的透视投影）与地球上的航拍—卫星问题高度同构。将 SkyVGGT 的跨模态桥接思想迁移至跨行星场景，不仅能验证方法的普适性，还可能产生对火星科学有价值的新工具。核心方法是适配 SkyVGGT 架构以处理跨行星数据：在模态适配器中将"航拍图像"替换为漫游车全景图像、将"卫星地图"替换为轨道器影像；在桥接机制上，由于火星地形存在尺度差异（轨道器分辨率可达米级，漫游车视角为厘米级），需重新设计高度位移模型以适配火星的重力与地形特征；在物理尺度上，利用轨道器影像分辨率与漫游车已知相机参数提供尺度约束。训练数据方面可使用 HiRISE 轨道影像与漫游车全景图的配对数据（如 Perseverance 的 SuperCam 图像与轨道影像的对应区域）。评估指标可包括重建三维点云与轨道器数字高程模型（DEM）的偏差、建筑或岩石特征的定位精度等。预期贡献包括：首次将跨模态三维重建思想迁移至跨行星场景、验证 SkyVGGT 架构在非地球环境中的普适性，以及为火星探测提供新的三维重建工具并可能发现轨道器影像中不可见的地质特征。可执行性为中等，NASA 与 ESA 的公开数据集（如 HiRISE、MRO 影像、漫游车全景图）提供了丰富的实验数据；主要挑战在于跨行星数据的域差异较大（光照条件、大气散射、地形特征），需仔细设计域适应策略，此外缺乏现成的火星"建筑"标注，需利用自然地质特征作为替代评估目标。

**总结对比。** 从核心创新看，五个构想分别对应时间维度扩展、不确定性量化、语言第三模态、自监督对齐与跨行星迁移；从新颖性看，构想三、四、五为五星，构想一、二为四星；从可执行性看，构想一为四星，构想二、三、五为三星，构想四为二星；从数据可得性看，构想二、四为五星，构想一为四星，构想三、五为三星；从影响力看，构想一、四为五星，构想二、三、五为四星。总体而言，这五个构想分别从时间维度、可靠性、模态扩展、监督范式与应用域迁移五个正交方向拓展了 SkyVGGT 的研究边界。其中，构想三（语言引导）与构想四（自监督对齐）在概念新颖性上最为突出，而构想一（多时相四维重建）在可执行性与实际影响力之间取得了最佳平衡。

---

## 421. Not All Features Need Fusion: Rethinking Physical Complementarity in RGB-T Object Detection

**arXiv ID:** 2612.28114 | [PDF](https://arxiv.org/pdf/2612.28114v1)

**作者:** Duanni Meng `[一作]` (Beihang University), Xingxing Wei `[通讯]` (Beihang University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Image` `Multimodality` `Physics Related`

本文研究了剧烈光照变化条件下的RGB-T目标检测问题，指出现有方法将可见光与红外模态视为通用图像处理，未区分其背后物理因素所扮演的不同角色，从而导致光照干扰以及跨模态材质互补不足。作者提出Phy-Adapter，一种以物理规律引导、以红外为主导的融合框架，选择性地引入互补的可见光材质线索并融入预训练的红外基础模型。该框架由两个关键模块构成：可见光空间先验（VSP）模块，在提取光照均衡反射率特征的同时，将光照作为空间可靠性先验以抑制低光照噪声；以及材质相关发射率细化模块（MER），通过辅助热辐射代理重建将温度相关特征与发射率相关特征分离，选择性地以可见光反射率线索补充发射率相关细节，同时保留表征良好的温度信息。该方法并非追求对物理量的精确复原，而是借助物理成像原理来启发特征增强与跨模态融合通路设计，最终得到一个轻量级适配器，在保留预训练红外知识的同时实现有针对性的材质互补。在FLIR、LLVIP和RGBT-Tiny数据集上的大量实验验证了Phy-Adapter的有效性，尤其在微小目标检测方面表现突出。

---

## 422. Complete audio-to-lead-sheet transcription using modular and end-to-end approaches on the new SheetSage-A2LS dataset

**arXiv ID:** 2612.28192 | [PDF](https://arxiv.org/pdf/2612.28192v1)

**作者:** Alexandre D'Hooge `[一作]`, Yaolong Ju `[通讯]` (Great Bay University)

**关键词:** `Sound` `Recognition` `Generation` `Data-Centric Learning` `Audio` `Text` `Sequential` `Benchmark`

本工作提出了音频到主音谱（Audio-to-Lead-Sheet，A2LS）转录任务，旨在通过单一流程从音频中转录出旋律记谱、和弦以及与音节对齐的歌词，并发布了 SheetSage-A2LS 数据集，该数据集包含 5,919 段流行音乐片段、共计 37.5 小时，涵盖真实录音及其对应的主音谱。作者针对 A2LS 任务采用并比较了两种互补范式：一种是模块化流程，结合音频到乐谱转录、歌词转录、强制对齐以及音节到音符映射；另一种是端到端模型，可直接转录完整的主音谱。他们表现最佳的模型基于模块化流程，取得了 19.81% 的总符号错误率（Symbol Error Rate），为完整的 A2LS 转录确立了首个基准。推理代码与演示页面已公开发布。

---

## 423. One Flow, Two Tasks: Direct Classification from Class-Structured Flow Matching

**arXiv ID:** 2612.28154 | [PDF](https://arxiv.org/pdf/2612.28154v1)

**作者:** Mshari Alsirhni `[一作]` (Curtin University), Qilin Li `[通讯]` (Curtin University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Generation` `Flow-based Model` `Image`

本工作研究了如何利用类别相关的源耦合，直接从流匹配模型中完成图像分类的问题。其核心洞见在于：对于线性插值，数据端点处的最小二乘速度目标等于图像减去给定该图像时源的（条件）均值；在独立采样下该均值为常数，但通过将类别无关的速度网络与均值构成正则单纯形的固定高斯源分量相配对，类别标签即可决定源中心与端点目标，而无需作为网络输入馈入。从图像中减去最优端点预测可得到类别中心按后验加权的均值，而正则单纯形的几何结构使得类别后验概率可由该条件均值反解出来，从而得到一个仅需一次速度评估即可完成分类的方法，而无需多步逆向常微分方程求解或额外的可学习分类头。由于连续时间采样赋予端点的概率为零，作者在流匹配损失之外补充了一个显式的端点损失，促使基于速度的预测趋近于相应的类别中心，同时流匹配损失则同步训练同一速度场用于图像生成。在MNIST和CIFAR-10上的实验分别取得99.08%和83.20%的分类准确率，以及5.24（FID-10K）和28.98（Clean-FID-50K）的FID分数，表明单一速度网络即可同时完成图像分类与生成。

---

## 424. WeLA: Everything as Evidence for Local Personal Agents

**arXiv ID:** 2612.28175 | [PDF](https://arxiv.org/pdf/2612.28175v1)

**作者:** Zhiqiang Yuan `[一作]` (WeChat AI, Tencent), Jinchao Zhang `[通讯]` (WeChat AI, Tencent)

**关键词:** `Artificial Intelligence` `Retrieval` `Data-Centric Learning` `Data Synthesis` `Computational Efficiency` `Recommendation System` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Reinforcement Learning` `Text` `Sequential` `Multimodality` `Benchmark`

长期个人数据蕴含着支持个性化辅助的巨大潜力，但可信的本地化分析却面临挑战：相关证据分散于异构数据源与不同时间线之中，而端侧智能体又受限于有限的上下文与记忆容量。现有的检索、记忆与上下文管理方法虽提供了互补机制，但此前尚无工作能在端侧约束下同时支持记录级溯源、先验证据回溯与跨源覆盖。作者提出 WeLA，一种面向个人世界理解、以证据为依据的端侧智能体，将其形式化为"可验证证据瓶颈"问题——智能体必须在有限的活跃上下文中为当前推理暴露充分的证据，同时保留完整的任务证据以供后续验证与回溯。WeLA 包含两个组成部分：WeLA-H 是一个证据运行时，它将观测注册到可寻址的证据账本中，并在共享骨干网络上内置证据角色分类器，以管控证据的准入、激活、回收与回溯；WeLA-R 是一种结果门控的轨迹奖励，其中答案质量设定上限，引用与检索质量决定所保留的奖励额度，并与证据角色分类器的独立分类损失联合训练。作者还构建了 WeTrace，一个合成个人世界数据集，包含 238 个人世界、65.7 万条生活事件、跨五个数据源的 78.5 万条记录，以及 3.8 万个闭合证据任务，其中 66% 需要多个数据源。在有限上下文预算下，WeLA-H 在各类上下文管理框架中取得了最高的宏平均证据 F1 值；在所评测的骨干模型上，WeLA 在涵盖答案质量与证据依据的六项指标上平均相对提升 26.8%。数据与模型计划在内部审批通过后发布。

---

## 425. Seek Before Fusion: Adaptive Thermal Retrieval for Unaligned RGB-T Salient Object Detection

**arXiv ID:** 2612.28143 | [PDF](https://arxiv.org/pdf/2612.28143v1)

**作者:** Kunpeng Wang `[一作]` (Nanjing Forestry University), Qiao Lin Ye `[通讯]` (Nanjing Forestry University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Retrieval` `Knowledge Distillation` `Transformer` `Mixture of Experts` `Retrieval-Augmented Generation` `Image` `Multimodality` `Benchmark`

本文研究了非对齐RGB-热红外（RGB-T）显著目标检测这一难题，即可见光与热红外图像对之间缺乏空间配准。现有方法通常通过显式几何变换或隐式特征关联来建立模态间的对应关系，但很少考察热红外线索在RGB已提供信息之外所具有的判别性贡献，从而限制了多模态融合的实际收益。为克服这一问题，作者提出了一种"先检索后融合"的范式，即先检索与任务相关的热红外证据，再将其注入RGB模态，而非依赖空间对应关系。由此构建的自适应热红外检索（ATR）框架包含两个组成部分：热红外支持检索模块，利用从RGB蒸馏得到的前景-背景语义引导，从完整的热红外词元空间中识别与显著性相关的支持信息，从而将支持信息的获取与空间对齐解耦；以及支持引导增强模块，该模块将支持注入建模为前景、背景与空专家三者的混合，由依据RGB特征推断的专家路由器和依据所检索支持的判别性对比度驱动注入路由器共同调控，使不可靠的热红外线索能够平滑地退化为零注入。这一设计使ATR能够在利用任务相关互补性的同时抑制冗余或误导性热红外信息带来的干扰。在六个具有代表性的基准数据集上的大量实验验证了所提框架的有效性。

---

## 426. Multi-Class Fault Diagnosis of Hydraulic Rock Drills

**arXiv ID:** 2612.28137 | [PDF](https://arxiv.org/pdf/2612.28137v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Classification` `Domain Adaptation` `Hyperparameter Search` `Computational Efficiency` `Anomaly Detection` `Tabular` `Time Series` `Benchmark`

本文针对PHM 2022会议数据挑战赛提出的液压凿岩机11类故障诊断任务展开研究。作者提出的系统仅使用30个最具信息量的手工构造特征，构建了一个基于梯度提升树分类器的模型，其平均留一机（leave-one-individual-out）准确率达到96.78%。为缓解机器之间的域偏移问题，作者引入了两个轻量级阶段：一是基于参考的校准，利用基准数据集提供的每台机器20个健康参考循环来对齐各测试机器的健康基线；二是针对占主导地位的F6/F7与NF/F4两组易混淆类别对，分别构建了两个采用MMD正则化的专用分类器。这两个阶段共同将准确率提升至99.02%，并使四个主要误分类方向相关的错误减少了82%；在结合经Optuna调优的基础超参数后，完整系统的准确率达到99.17%。除平均准确率之外，该方法还将跨机器性能波动从1.50个百分点降至0.58个百分点，并将表现最差机器的准确率从94.28%提升至99.03%。作者据此得出结论：紧凑的特征工程、轻量级的分布自适应以及有针对性的专用分类器，无需采用复杂的深度神经网络架构，即可实现准确、稳定且可解释的跨机器故障诊断。

---

## 427. TeDiff: Test-Time Diffusion for Open-Set 2D-3D Cross-Modal Retrieval

**arXiv ID:** 2612.28135 | [PDF](https://arxiv.org/pdf/2612.28135v1)

**作者:** Xianhe Li `[一作]` (Engineering Research Center of Intelligent Technology for Agriculture, Ministry of Education), Yulong Wang `[通讯]` (Engineering Research Center of Intelligent Technology for Agriculture, Ministry of Education)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Graph Neural Network` `Diffusion model` `Image` `Multimodality` `Point Cloud` `Graph` `Benchmark`

本文提出了开放集二维-三维跨模态检索任务，传统的闭集方法通过学习预定义类别的判别性跨模态表示，往往难以泛化到未见类别。为解决这一问题，作者提出了测试时扩散框架（TeDiff），该框架在测试阶段利用未见图库中的局部邻域结构来缓解从可见类别到未见类别的语义偏移。TeDiff在未见图库特征上构建相似度感知的邻域图，并执行特征扩散以增强信息丰富的局部关联、削弱不可靠连接的影响；同时通过聚合与查询最相关的跨模态邻居的扩散特征来细化每个查询表示，从而提升查询与图库之间的一致性。为缩小模态差异，点云的几何表示与从投影深度图提取的视觉特征相融合，以更好地与二维表示对齐。作者构建了三个基准数据集（OS-MN10-CMR、OS-MN40-CMR和OS-ABO21-CMR），并通过重新实现12种具有竞争力的跨模态方法作为基线，证明TeDiff显著优于所有对比方法，在OS-MN10-CMR和OS-MN40-CMR上分别较最佳对比方法取得了24.36%和25.54%的mAP提升。

---

## 428. Stop Going Back and Forth: Closed-Loop Global Spatial Memory for Lifelong Object Navigation

**arXiv ID:** 2612.28129 | [PDF](https://arxiv.org/pdf/2612.28129v1)

**作者:** Yuanfeng Hu `[一作]` (Central South University), Chunhua Yang `[通讯]` (Central South University)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Vision Language Model` `Simultaneous Localization and Mapping` `Multimodality` `Sequential` `Benchmark`

终身目标导航要求具身智能体在持续存在的环境中依次求解多个任务，同时保留并复用先前经验中的知识。现有方法通常从自我中心视角的观测中构建语义与几何记忆，并依赖视觉-语言模型来检索目标或选择未探索的前沿区域，但这些局部记忆仍然是碎片化的，其更新过程缺乏全局协调，也未利用早期动作的反馈，从而导致了作者所称的"决策振荡"（Decision Oscillation）现象——感知误差与短视决策反复将智能体引向已访问过的区域。为解决这一问题，作者提出了 LoopNav，一个闭环的全局空间记忆框架，它将全局空间上下文、近期决策与环境证据统一为单一的推理状态：该框架通过语义、视觉和空间一致性检验过滤含噪观测，将可信记忆与前沿区域整合为全局俯视地图，并利用近期动作历史来稳定基于视觉-语言模型的规划。在 OGN、OVON 和 GOAT-Bench 基准测试中，LoopNav 取得了最高的成功率，最多超过最强基线 13.5 个百分点，同时将决策振荡导致的失败率降至 7.8%。在真实室内环境的试验中，LoopNav 成功完成了 75 次试验中的 63 次，展示了其在物理环境中实现终身导航的潜力。

---

## 429. Ownership by label: what production language models use to decide whether they wrote a turn

**arXiv ID:** 2612.28125 | [PDF](https://arxiv.org/pdf/2612.28125v1)

**作者:** Jonathan Avis `[一作]` `[通讯]`, Jonathan Avis

**关键词:** `Computation and Language` `Explainability and Interpretability` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

本研究考察了决定语言模型是否会在自身对话记录中认领某一轮发言作者身份的因素，特别关注生产环境模型在被问及某个词或段落是否由其撰写时如何回应。研究者利用这样一个事实：像 Claude Code 和 Codex 这样的命令行智能体会从磁盘上的文件恢复会话，这使他们无需 API 访问权限即可将助手轮次植入真实对话语境。他们在 48 个相同提示的分支中植入了具有不同"自身概率"的单词回答，并就作者身份询问 Claude Opus 5、Claude Haiku 4.5 和 GPT-5.6-Sol。角色标签（助手对用户）是主导因素：同一个词在同一对话中，在助手标签下于 0.81 至 1.00 的分支中被认领为作者，而在用户标签下仅为 0.00 至 0.04。在生产规模下，所有权认领率在自身概率的各个水平上保持平稳，尽管天花板效应使得无法排除似然性的贡献。引入一个具名的竞争作者会降低所有权认领率，即使文本在字节层面完全相同；而为该轮次提供一个候选作者在所有评审模型上代价最高。在段落长度上，强制选择情境和竞争者框架下出现了自我识别信号，该信号在一次预注册的干净复制中得以复现，但与长度和语域存在混淆。在较小的 Qwen 模型上进行的精确概率复制揭示了生产环境读数无法呈现的内容：在 40 亿参数规模下，所有权认领率在单词长度和段落长度上均与自身概率呈正相关，且有三个预注册的否定检验被触发；在 15 亿参数规模下，段落长度的相关性符号发生反转。作者认为，在这些读数的能力范围内，自我报告"那是我写的"与外部读者从对话记录中作出的推断无法区分，这对检查自身对话记录的智能体以及基于模型的评估具有启示意义。

---

## 430. VDRA: Value Dispersion-Guided Rollout Allocation for Segment-level Policy Optimization

**arXiv ID:** 2612.28305 | [PDF](https://arxiv.org/pdf/2612.28305v1)

**作者:** Van Thanh Pham `[一作]` (VinUniversity), Khac Hoai Nam Bui `[通讯]` (Viettel Data Services and Artificial Intelligence)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text` `Benchmark`

本文研究了在可验证奖励强化学习（RLVR）中提升大语言模型推理能力时所面临的段级信用分配难题。轨迹级方法只能为整个回答提供单一的学习信号，而段级训练则可通过评估中间推理状态实现更细粒度的信用分配；然而现有的段级方法要么依赖学习得到的过程奖励模型，其预测缺乏可验证结果的支撑，要么使用蒙特卡洛 rollout，而其预算分配未考虑各状态价值已被估计的精确程度。作者提出 VDRA——一种价值离散度引导的 rollout 分配框架，它依据预期的子节点价值离散度重新分配固定的主 rollout 预算，该离散度在展开前通过轻量的短时域代理进行估计，并通过价值回传（value backup）依据各节点的采样误差如何传播至已有优势值来为每个节点加权。在数学推理基准上，VDRA 在 1.5B 和 7B 两种规模下均优于均匀的段级分配，取得更高的宏平均准确率；在 Qwen3-1.7B 上，经过 10 个训练 GPU 小时后，其在五种对比的 RLVR 方法中取得了最高的准确率。

---

## 431. Small Independent Sets versus Small Separators: α-leaf width

**arXiv ID:** 2612.28312 | [PDF](https://arxiv.org/pdf/2612.28312v1)

**作者:** Malory Marin `[一作]` `[通讯]` (Universite Grenoble Alpes), Malory Marin (Universite Grenoble Alpes)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文引入了 α-叶宽（α-leaf width）这一图参数，它将有限树宽与有限独立数结合起来：要求存在一个树分解，其内部袋（internal bags）至多包含 k 个顶点，而叶袋（leaf bags）所诱导的子图的独立数至多为 k。该参数在树宽与树独立数之间，并在一个常数因子范围内推广了 α-调节数（α-modulator number）。尽管 α-叶宽可以在 XP 时间内计算，作者仍表明，将其近似到任意常数因子内似乎不是固定参数可解的。他们的主要贡献是一个通用的算法框架，通过在构造分解的同时求解底层问题来克服这一障碍，从而为 2-子着色、Steiner 树、哈密顿路径和哈密顿回路给出了固定参数可解算法——而这些问题的树独立数参数版本均为 paraNP-困难。作为一个几何应用，他们对尺寸相近的胖对象（fat objects）的交图给出了求解 2-子着色的稳健次指数时间算法，从而解决了一个由 Marin 和 Watrigant 提出的公开问题。作者还证明了计算 α-叶宽、树独立数和 α-调节数都是 Σ₂ᴾ-完全问题，其中树独立数的情形回答了一个由 Dallard、Fomin、Golovach、Korhonen 和 Milanič 提出的公开问题；他们并通过支配、覆盖、独立割集和重构等问题进一步展示了这些参数之间的算法性分离。

---

## 432. TSpot: A Simple Ensemble Sets the One-Frame State of the Art in Tennis Event Spotting

**arXiv ID:** 2612.28294 | [PDF](https://arxiv.org/pdf/2612.28294v1)

**作者:** Kaijun Lin `[一作]` (Babson College), Qijie Feng `[通讯]` (Shanghai United International School)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Computational Efficiency` `Knowledge Distillation` `Recurrent Neural Network` `Video` `Benchmark`

本文提出了 TSpot，一种面向网球转播的事件检测器，在 E2E-Spot 网球基准上取得了 97.30 的测试集 mAP@1，据作者所述，这是他们能够运行的所有模型中最高的单帧精度。TSpot 的做法是：对五个采用门控移位时序混合（gate-shift temporal mixing）与 BiGRU 头部的 RegNet-Y 检测器所输出的逐帧概率取平均，随后施加软性非极大值抑制（soft-NMS），且不需要任何额外数据、裁剪框或姿态输入。作者指出，此前已发表在该基准上的结果来自不同版本的视频拷贝，且未附带任何不确定性度量——其数值高达 97.45；而在他们自行提取的帧上，同样的公开检查点仅得到 96.87–97.05，这促使他们进行直接验证。他们在完全相同的帧上重新运行了 E2E-Spot、T-DEED（小型与大型）以及 AdaSpot-b 的官方权重，用统一的评估函数对所有模型打分，并采用配对自助法（paired bootstrap）逐片段比较，配合预注册与多重比较校正的检验。结果显示，在单帧容差下 TSpot 显著优于所有重跑的模型，其中包括 AdaSpot-b（mAP@1 高出 0.25，经 Bonferroni 校正后的 98.33% 置信区间为 [+0.05, +0.48]），并且在 2 帧和 4 帧容差下也显著优于 AdaSpot-b。这一优势可归因于集成：其五个成员模型单独使用时，在单帧指标上均显著低于 AdaSpot-b。AdaSpot-b 在精确帧匹配下仍显著更优（至少高出 2.66 mAP@0），且计算量至少少 25 倍；逐类别分析表明，这一差距主要出现在远场击球上，AdaSpot 的高分辨率裁剪框在此具有优势。作者还报告了所有以验证集为门控、试图缩小单帧与精确帧差距的尝试，包括折外自蒸馏（out-of-fold self-distillation）——该方法能用单个模型达到与集成相当的精确帧精度，但这些尝试均未通过其预注册的门槛。

---

## 433. DIALOG DeID: Role and Privacy Aware Transcription for Clinical Interviews Beyond WER

**arXiv ID:** 2612.28286 | [PDF](https://arxiv.org/pdf/2612.28286v1)

**作者:** Guilherme C. Oliveira `[一作]` (Monash University), Zongyuan Ge `[通讯]` (Monash University)

**关键词:** `Computation and Language` `Safty and Privacy` `Recognition` `Audio` `Text` `Biomedical Data` `Benchmark`

临床风险访谈高度依赖说话人归属以及否定、情态/不确定性、时间指涉等承载意义的线索，然而标准的转写评估并未涵盖这些维度。作者提出了DIALOG-DeID，这是一个面向长篇临床对话的可配置流水线，在统一的片段表示中整合了自动语音识别、说话人分离、医生与受访者之间的自动角色映射以及转写文本的去标识化。为在常规词错误率之外评估转写质量，他们提出了一套评估方案，结合说话人归属词错误率（sWER，用于刻画话语被错误归属到他人）与限定词/时间保留F1值（QTP-F1，一种可审计的词汇线索指标，针对否定、情态/不确定性标记和时间锚点）。在PSYCHS-Bench基准上，最佳聚合词错误率为13.3±1.4，而角色归属的sWER仍显著更高，达33.1±6.7，表明说话人误归属使错误程度远超聚合词错误率所反映的水平。语义审计进一步发现，20–24%的片段出现关键意义线索丢失，2–4%出现硬性否定翻转，这凸显了在隐私受限的临床语音识别场景中采用意义感知评估的必要性。作者已公开其代码。

---

## 434. Training at the Capability Frontier: Self-Improving Search Agents via Policy-Guided Task Synthesis

**arXiv ID:** 2612.28290 | [PDF](https://arxiv.org/pdf/2612.28290v1)

**作者:** Siqi Miao `[一作]` (Georgia Institute of Technology), Ting Yu `[通讯]` (Google Cloud AI)

**关键词:** `Artificial Intelligence` `Data Synthesis` `Retrieval` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Meta Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Graph` `Benchmark`

本工作聚焦于构建能够探究其训练数据之外问题的搜索智能体所面临的挑战——这类智能体需要跨页面整合证据，因而要求具备在长时间搜索过程中保留已有发现、判断证据是否足以支撑某一答案、以及选择合适工具与查询以弥合信息缺口的能力。作者基于 Qwen3.5-35B-A3B 训练出 Cirrus-Search-35B，采用一种自我改进的方法：智能体自身的搜索用于优化其下一轮训练所用的问题，并借助一个在 6.45 亿篇文档上近似真实网页搜索的本地环境来降低成本。在问题合成阶段，来自带超链接的维基百科文章构建的证据图提供线索，本地搜索用于评估问题难度；作者提出了两种合成循环：一种是高吞吐量的批量筛选循环，另一种是验证引导循环，后者会将每条线索与其来源进行核对。第一种循环产生的较易问题用于监督微调以实现冷启动，随后在更难的问题上进行异步强化学习，其奖励机制以结果为准，仅对正确答案给予奖励，并依据最终报告对证据图所推导论断的覆盖完整程度以及上下文压缩对证据支持信息的保留程度来评定。在内部评测集上，第一轮强化学习将准确率从监督微调后的 46.8% 提升至 69.6%，而由更新后策略引导的第二轮强化学习进一步将其提高到 73.1%。Cirrus-Search-35B 在固定语料的 BrowseComp-Plus 上取得 95.5%，在实时搜索条件下于 BrowseComp 上取得 85.6%、在纯文本 HLE（使用工具）上取得 55.4%、在 DeepSearchQA 上取得 88.0%，在 350 亿参数级别的搜索智能体中处于领先地位；其多智能体配置 Cirrus-Search-35B-M 将上述分数进一步提升至 89.1%、59.4% 和 90.9%，可与许多前沿模型相媲美。

---

## 435. EgoFusion: Joint Head-Wrist Visual-Inertial Odometry in the Wild

**arXiv ID:** 2612.28282 | [PDF](https://arxiv.org/pdf/2612.28282v1)

**作者:** Jiahao Ai `[一作]` (City University of Hong Kong), Peng Yin `[通讯]` (City University of Hong Kong)

**关键词:** `Robotics` `Pose Estimation` `Object Tracking` `Optimization` `Simultaneous Localization and Mapping` `Video` `Multimodality` `Time Series` `Sequential`

在三维手部重建与物体位姿估计等任务中，融合头部与腕部相机视角需要在空间和时间上对齐的相机轨迹，然而这些设备通常运行在各自独立的坐标系和时钟下，其位姿估计会独立漂移。为解决这一问题，本文提出了EgoFusion——一个联合视觉惯性里程计（VIO）系统，可在无需预建地图、外部标记物或预设标定动作的情况下，对齐头戴装置与两个腕部相机。其核心机制是将腕部VIO预测出的手腕与手肘运动，与头部相机所观察到的运动进行匹配，从而联合估计全部三条轨迹以及两个时钟偏移量；当两个关节均不可见、相对漂移可能累积时，系统通过离线回代将来自后期观测的校正传播至早期位姿。在15段动作捕捉序列上，该系统在头-腕平移上的均方根误差为5.70厘米，旋转为3.63度，平均绝对时钟偏移误差为3.56毫秒。EgoFusion成功地在23段真实场景录制中完成了三条轨迹的对齐，这些录制涵盖了近两小时的日常操作过程。

---

## 436. Act, Observe, Evolve: Dynamics-Grounded Real2Sim2Real for Adaptive Deformable Manipulation

**arXiv ID:** 2612.28265 | [PDF](https://arxiv.org/pdf/2612.28265v1)

**作者:** Jingchen Nie `[一作]` (Tsinghua University), Xueyan Zou `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Agentic AI` `World Model` `Image` `Video` `Sequential`

本文研究了机器人如何通过可扩展的物理实验来学会操控复杂的可变形物体——真实世界的试验成本高且难以复现，而仿真又需要对新动作下物体的响应做出准确预测。作者提出了"行动—观察—进化"（Act, Observe, Evolve，AOE）框架，这是一个以动力学为基础的Real2Sim2Real框架，其中物体动力学是连接物理世界建模与操控策略学习的纽带。AOE将结构性先验与来自真实交互的、以动作为条件的4D监督相结合，以构建可复用的仿真资产；智能体通过记录的动作回放来检验建模假设，并从共享的仿真状态出发开展并行实验，以完善可执行技能与操控策略，而真实世界的反馈则驱动模型与策略的协同进化——测量得到的物体响应指导模型修正，智能体在仿真中重访困难的决策以改进策略，策略实验反过来又揭示出哪些物理预测对后续决策最为关键，从而指导模型校准。在仿真绳索布线任务中，配备物理实验工具的智能体在一次修正后能够解决8个开发布局中的7个或8个，而未配备此类工具的智能体则一个也无法解决。在四项真实世界的操控任务中，一轮部署反馈将总体成功率从69.2%提升至84.6%。

---

## 437. Stratified Oligopoly in Ethereum Block Building: A Stable Core and a Reordering Fringe

**arXiv ID:** 2612.28243 | [PDF](https://arxiv.org/pdf/2612.28243v1)

**作者:** Ben Kaefer `[一作]` (Maastricht University), Mohsen Pourpouneh `[通讯]` (Maastricht University)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Tabular` `Time Series` `Finance Related`

本研究考察了以太坊区块构建的竞争格局在不同支付条件下如何变化，认为总体市场份额掩盖了各构建者地位的重要异质性。作者分析了六个月内的105万个经中继传递的区块、3.273亿次出价提交，以及在胜出区块中观察到的直接支付给coinbase的款项，并按已实现的直接支付金额将胜出区块划分为微额、小额、中额和高额四类支付区间。研究发现存在一个稳定的头部梯队：Titan与Flashbots/BuilderNet在每一个支付区间中始终分别位居第一和第二，而五个较小规模构建者之间的相对排序在不同支付区间中发生了显著变化。出价数据显示出不同的提交模式：部分构建者提交大量候选签名，而Quasar提交的签名数量较少，但在同一签名内更频繁地更改区块哈希，这与对相似候选区块进行更频繁重新定价的行为相一致。在支付关系的转换方面，近期构建者份额与成为新的主要收款方之间存在正向关联，份额翻倍在原始支付口径下对应目的地概率提高63.2%，在控制构建者胜出情况后仍提高28.9%。作者指出，由于支付区间与支付关系只能在胜出区块中被观察到，且出价面板数据仅覆盖一周时间，因此相关证据仅具有描述性。

---

## 438. PLD-Tooth: Prior-Guided Latent Diffusion for 3D Tooth Reconstruction from Panoramic Radiograph and Crown

**arXiv ID:** 2612.28237 | [PDF](https://arxiv.org/pdf/2612.28237v1)

**作者:** Yaqian Liang `[一作]` (Taiyuan University of Technology), Yanwen Guo `[通讯]` (Taiyuan University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Representation Learning` `Transformer` `Diffusion model` `Auto Encoder` `Image` `Point Cloud` `Multimodality` `Biomedical Data`

从全景X光片重建精确的三维牙齿几何形态在临床上具有重要意义，但由于二维投影存在严重重叠且深度信息有限而极具挑战性。现有方法通常学习从全景片到三维牙齿形状的直接映射，难以从这类模糊观测中恢复出解剖学上合理的几何形态。为解决这一问题，本文提出了PLD-Tooth，一种先验引导的潜在扩散框架，用于在全景片和三维牙冠几何形态共同条件下进行三维牙齿重建。该方法首先训练一个基于Point Transformer的变分自编码器，以学习完整牙齿形状的紧凑潜在空间，随后在该潜在空间中优化一个条件潜在扩散模型，以生成患者特异性的牙齿表示，从而将解剖先验学习与条件重建解耦。模型通过两个并行的交叉注意力分支，将放射影像特征与牙冠特征独立地融入去噪过程，引导生成患者特异性的牙齿潜在表示，再将其解码为完整的三维牙齿。在构建的单牙数据集和临床全口数据集上的大量实验表明，与现有方法相比，PLD-Tooth取得了最低的倒角距离以及最优的F1分数和AUC评分，同时生成的牙齿几何形态在解剖学上更为逼真。

---

## 439. Identifiable but Not Followed: History-Based Source Reliance in LLM Agents

**arXiv ID:** 2612.28206 | [PDF](https://arxiv.org/pdf/2612.28206v1)

**作者:** Daichi Haraguchi `[一作]` (NEC Corporation), Masafumi Oyamada `[通讯]` (NEC Corporation)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential`

本研究考察大语言模型智能体中基于历史的信源依赖问题——即这些智能体在多大程度上能从过往结果中推断出信源的有用性，并据此依赖更有用的信源——旨在确定这种能力在哪个阶段、在何种任务条件下会失效。作者采用了一种受控任务，其中信源提出断言，随后的观察结果揭示其正确与否，并变换诸如信源数量、已揭示结果的数量、信源之间的准确率差距以及断言与观察之间的延迟等属性。他们度量三个量：行为（模型是否遵循最有用的信源）、识别（内部状态是否编码了哪个信源最有用的信息）以及有用性边际（最优信源的解码有用性超出其最强竞争者的幅度）。这三个指标呈现出不同的变化模式：增加信源数量或减少已揭示结果的数量会降低行为和有用性边际，但并不损害识别能力；信源之间准确率差距缩小会使三个指标同时下降；而断言与观察之间的延迟几乎不影响任何指标。作者利用探针和激活修补方法，在固定断言顺序的条件下识别出一种"淹没于断言之中"（lost-amid-claims）效应，发现位于每一步断言列表中间位置的断言，其正确性被记录得更弱，相应信源也更少被遵循。一种针对中间位置记录进行强化的"神谕式"干预在 Qwen2.5-7B 上部分改善了行为表现，但在 gemma-4 31B 上并未如此，表明该干预的有效性依赖于具体模型。

---

## 440. PianoDream: Sample-Efficient Dexterous Piano Playing through Differentiable World Models

**arXiv ID:** 2612.28310 | [PDF](https://arxiv.org/pdf/2612.28310v1)

**作者:** Shengyuan Wang `[一作]` (Tsinghua University), Yong Li `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Optimization` `Reinforcement Learning` `World Model` `Sequential`

双手钢琴演奏构成了对灵巧操作的一项极具挑战性的测试，而针对该任务的传统强化学习方法通常需要为每首乐曲单独训练一个无模型的策略，训练过程需数百万环境交互步，且由此产生的接触物理特性被隐式地编码在与该乐曲得分绑定的价值函数中。PianoDream 通过引入一种可微世界模型的强化学习方法克服了这一局限，该方法学习一个与具体乐曲无关的、对手部与琴键动力学的统一模型，只需通过对若干预测步进行奖励微分即可将乐谱转化为动作。三项设计选择使该方法适应了富含接触的控制任务：空闲手指在其音符到来之前预先就位，短时程展开（rollout）用于覆盖每个动作的近期效应，并在当前策略的真实状态处学习状态价值。在 ETUDE-12 的 12 首练习曲上，PianoDream 取得了 0.785 的平均 F1 分数，而 DroQ 为 0.561，且在每一首乐曲上得分均更高；仅用 6.4 万环境步，PianoDream 的 F1 即达到 0.522，而 DroQ 仅为 0.122。此外，单个多乐曲 PianoDream 策略可零样本泛化到十首未见过的乐曲，F1 达 0.516，而 DroQ 为 0.270。作者的分析将策略梯度误差界定为由模型误差与评论家（critic）误差所控制，从而解释了为何从真实状态出发的少量模型预测步即可奏效，以及为何经验只能在目标可达的情况下跨乐曲迁移。

---

## 441. GameEvoBench: Evaluating Multimodal Coding Agents under Evolving Game Requirements

**arXiv ID:** 2612.28293 | [PDF](https://arxiv.org/pdf/2612.28293v1)

**作者:** Xinyi Zhou `[一作]` (Beihang University), Hongcheng Gao `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Vision Language Model` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

游戏开发需要持续构建并修改相互作用的玩法机制，同时在程序逻辑、运行时行为与视觉反馈之间保持一致性，而现有基准通常只评估单一机制，或评估具有固定不变需求的完整游戏。为弥补这一空白，本文提出了 GameEvoBench，这是一个在需求不断演化的情境下评估多模态编程智能体的基准，包含 360 个源自开源 Godot 项目的多轮任务，每个任务依次经历三到九个阶段，每一阶段都在前一阶段的基础上提出新的请求。在每个阶段，系统都会使用可执行的行为验证器，并配合对游戏截图进行判断的视觉语言模型，对交付版本进行全部现行需求的校验，以确认所请求的改动已实现、既有行为得以保留、且已被撤销的机制不再产生残留影响。实验表明，即便是前沿模型也难以在每个阶段都保持正确；为缓解这一问题，作者提出了主动规范记忆（Active Specification Memory）方法，在每个阶段将当前需求显式化，从而提升模型表现。此外，在这些任务上收集的开发轨迹用于微调开源模型后，该模型在外部游戏开发基准上的性能得到显著提升。

---

## 442. A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth

**arXiv ID:** 2612.28238 | [PDF](https://arxiv.org/pdf/2612.28238v1)

**作者:** Runyang You `[一作]` (The Hong Kong Polytechnic University), Wenjie Li `[通讯]` (The Hong Kong Polytechnic University)

**关键词:** `Computation and Language` `Knowledge Distillation` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

多教师在线策略蒸馏（MOPD）旨在将多个强化学习专家模型整合为单一学生模型，但主流方法仅监督最终输出层，忽略了预测在中间深度上的演化过程。作者观察到，强化学习专家模型与共享基座模型在中间层的差异最大，而在仅做输出层蒸馏时，师生之间在这些层上仍存在较大差距。为解决这一问题，他们提出了 Depth-MOPD：沿学生模型的生成轨迹融合各专家模型的中间层预测，依据与学生需求的一致性对其进行加权，并利用所得损失在训练过程中在线动态选择高损失层。在两个模型系列、三种规模上针对数学、代码和指令遵循任务的评测中，Depth-MOPD 弥合了约 90% 的基座模型到专家模型的性能差距，相比按领域路由的 MOPD，在整体性能恢复上高出 8.2 至 14.5 个百分点，优于所有仅输出层蒸馏的基线方法，并在每种规模上平均超越代码专家模型。此外，动态层选择仅用比全深度监督少 39.7% 的训练计算量便取得了上述结果。分析表明，中间层能够支撑比最终输出更广泛的专家融合，且融合模式会从早期较为均衡的混合逐渐转变为更深层的领域特定融合。

---

## 443. Do LLMs Know Where Constraints Bite? Towards Fine-Grained Reward Signals for Instruction Following

**arXiv ID:** 2612.28233 | [PDF](https://arxiv.org/pdf/2612.28233v1)

**作者:** Zhiyuan Yu `[一作]` (State Key Laboratory for Novel Software Technology, Nanjing University), Wenzhong Li `[通讯]` (State Key Laboratory for Novel Software Technology, Nanjing University)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Contrastive Learning` `Text`

基于可验证奖励的强化学习已成为指令遵循领域的主流后训练范式，但现有流程会将所有约束的判定结果压缩为单一标量，并将优势值均匀地广播至每一个词元，从而导致粗粒度的信用分配问题，无法定位究竟是哪些词元对应于每项约束。本文研究了能否利用策略模型自身的生成分布来实现更细粒度的信用分配。一项先导实验揭示了一个关键的二分现象：对于模型能力范围内的约束，从提示中移除某项约束会使恰好实现该约束的那些词元的概率急剧下降；而对于超出模型能力的约束，由于没有任何采样回复能够满足它们，这种对比便不再可靠。基于这一发现，作者提出了LoCo方法，该方法通过留一法对比（leave-one-out contrast）对能力范围内的约束进行约束级信用分配以定位相关词元，并通过向策略模型提供语言化的失败原因，使概率差异能够为超出能力的约束定位有问题的词元。此外，当没有任何采样回复能够满足全部约束时，基于示例条件的自蒸馏会向策略模型提供一条在其最佳尝试基础上做最小化编辑而成的黄金回复，以拓展模型的能力边界。在八项指令遵循任务上的综合实验验证了LoCo的有效性。

---

## 444. Koopman-Guided Diffusion for Probabilistic Time Series Forecasting

**arXiv ID:** 2612.28221 | [PDF](https://arxiv.org/pdf/2612.28221v1)

**作者:** Haokai Wang `[一作]` (University of Science and Technology of China), Qi Song `[通讯]` (University of Science and Technology of China)

**关键词:** `Machine Learning` `Generation` `Computational Efficiency` `Diffusion model` `Time Series`

本文研究了概率性时间序列预测中扩散模型的一个问题：传统的高斯噪声注入方式会破坏时间数据固有的连续性，切断其底层的动态连续性，并产生与系统演化不一致的中间状态。为解决这一问题，作者提出了Koopman引导扩散模型（KoopDiff），该框架利用Koopman算子理论将扩散动力学提升到一个连贯的子空间中，使复杂的时间依赖关系近似线性化，从而将生成过程约束在与演化方向一致的低维子空间内。该方法通过动态子空间对齐（DSA）目标构建一个动态稳定的子空间，并以解析的Koopman预测作为动态先验来引导生成轨迹。理论分析与案例研究均表明，该建模方式能使传播的噪声与系统的主导转移方向保持一致，从而在整个生成过程中维持动态连续性。在八个数据集上的大量实验表明，KoopDiff取得了当前最优的预测性能，同时显著提升了推理效率。

---

## 445. LOKI: Debate Network Safety via Local Kernels

**arXiv ID:** 2612.28226 | [PDF](https://arxiv.org/pdf/2612.28226v1)

**作者:** Merijn Moody `[一作]` (Dutch Institute for Emergent Phenomena, University of Amsterdam), Łukasz Karwacki `[通讯]` (Bonn-Aachen International Center for Information Technology, University of Bonn)

**关键词:** `Multiagent Systems` `Safty and Privacy` `Explainability and Interpretability` `Adversarial Attack` `Optimization` `Large Language Model` `Agentic AI` `Text` `Graph`

受近期事件驱动——这些事件凸显了理解大语言模型群体集体动力学的机理机制以及多智能体协议安全性的必要性——本工作研究了对抗性多智能体辩论场景，并证明系统动力学可以由一个可解释的局部核函数良好地近似，该核函数将某个智能体的决策建模为四个变量的函数：问题本身、该智能体自身的答案、其邻居的数量，以及其中有多少邻居持有对抗者的答案。所测得的核函数与标准观点动力学模型之间以及彼此之间的一个关键区别特征是稀释效应，即该智能体的其他邻居在多大程度上削弱了对抗者的影响力。在八种配置上进行校准后，该核函数在52种留出配置上预测对抗性捕获的误差，对三个开放权重8B模型而言平均误差仅为0.009，并且能够推广到更大的群体、更多的对抗者以及更长的审议过程。将该核函数应用于按对抗性捕获程度对全部112种连通的六智能体图进行排序后发现，将连接集中于单一智能体的图在各模型中始终表现最差，而最安全的图则取决于稀释强度：对Qwen3-8B（强稀释）而言是完全图，对Llama-3.1-8B（弱稀释）而言是环形图。由此得出一条简单的安全规则——避免以枢纽为中心的拓扑结构，并在稀释较强时偏好稠密图、在稀释较弱时偏好稀疏图。与NetSafe的静态拓扑指标以及《智能体物理学》中的Ising型规则（二者均为所有模型选择单一图，其捕获量比最安全的实测图高出0.012至0.016）相比，该核函数所选的图仅带来0.002的额外捕获量。该排序可以迁移到新的问题集和新的对抗者消息上，不过在这些情形下，绝对捕获量的预测仍需少量校准配置。

---

## 446. Surface Position Estimation and Three-Dimensional Shape Reconstruction from Interference Fringe Images Using Deep Learning

**arXiv ID:** 2612.28306 | [PDF](https://arxiv.org/pdf/2612.28306v1)

**作者:** Yoshiki Kuronuma `[一作]` (Saitama University), Kohei Watabe `[通讯]` (Saitama University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Depth Estimation` `Convolutional Neural Network` `Image` `Physics Related`

本研究面向工业在线检测中非接触、高速三维面形测量的难题，聚焦于二维单次曝光光学层析成像技术，即在无需机械扫描的情况下通过单次曝光获取某一截面的干涉条纹图像。此类图像中的噪声以及条纹对比度下降会使条纹检测不稳定，并在重建的三维面形中引入缺陷。为解决这一问题，作者将条纹检测建模为条纹区域的语义分割问题，采用U-Net++实现，并将其与一种同样可提供伪标签用于训练的基于规则的方法进行对比。在硬币图像上的评估表明，两种方法具有互补性：U-Net++取得更小的高度均方根误差，而基于规则的方法对条纹区域的覆盖范围更广。

---

## 447. Composable and Exact Context Parallelism for Million-Token LLM Training

**arXiv ID:** 2612.28227 | [PDF](https://arxiv.org/pdf/2612.28227v1)

**作者:** Honghao Ma `[一作]` (Huawei Technologies), Hengmao Zhang `[通讯]` (Huawei Technologies)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Image` `Sequential`

本工作研究了在百万级 token 序列上训练大语言模型时所面临的上下文并行（context parallelism, CP）挑战：单个模型可能在 softmax 注意力、由可学习索引器驱动的分块稀疏注意力、采用分块 delta 规则的线性注意力、视觉编码器塔以及大型查找表等多种模块之间交替。作者着重刻画了各模块为正确计算所要求的序列依赖关系，将其形式化为逐模块的"契约"（contract），并把六类模型模块映射到五种 CP 方案，证明每一类模块都存在一种在数值上与全序列计算完全一致的表述形式，但它们的开销结构差异显著。由于真实模型会在同一个训练步中组合多种方案，论文给出了组合这些方案的七条正确性条件，每条条件均配有实际观察到的失效模式作为说明。对于视觉编码器塔，该方法按图像进行切分；对于查找表则按行切分，并通过跨分片边界的 token 交换使每个 n-gram 窗口与全序列计算完全一致；对于稀疏注意力，全局索引约束迫使选择结果映射到全局坐标，作者还给出了一种局部化表述，其通信量随所选 token 数量而非序列长度增长。在七个模型上的实验表明，按模块定制划分方案可使每个 rank 在 30–60 GB 显存内支持 512K–1024K token，且在相同序列长度下，这种定制方法相比使用单一方案可将显存占用和单步耗时降低一半。

---

## 448. Measuring AI Text in Training Data Without a Detector: The Déjà Vu Method

**arXiv ID:** 2612.28223 | [PDF](https://arxiv.org/pdf/2612.28223v1)

**作者:** Misha Lyashenko `[一作]` (Università della Svizzera italiana), Danyl Yarmolenko `[通讯]` (Università della Svizzera italiana)

**关键词:** `Computation and Language` `Data-Centric Learning` `Transformer` `Large Language Model` `Text`

大型语言模型生成文本在互联网上日益增多，这引出了一个关键问题：究竟有多少AI生成文本进入了训练语料，以及这些文本会对基于该数据训练的模型产生何种影响。现有检测方法无法可靠地回答这一问题，因为它们只能逐篇文档进行分类、需要人为设定阈值，且容易出错。为解决这一问题，作者提出了"déjà vu"（似曾相识）方法，该方法利用经过训练的模型本身而非外部检测器来测量语料中AI文本的占比：用不同年份的网络爬取数据（2021年与2025年）对模型进行继续预训练，然后衡量模型对同一问题下人工撰写答案与ChatGPT生成答案的预测表现之差的变化。在对2025年爬取数据进行继续预训练后，模型对ChatGPT文本的预测性能提升，而对人工文本的预测几乎不变（在HC3和M4上每字节比特数变化为+0.02至0.03），且该效应在不同随机种子和模型规模下均稳定存在，并随2025年数据占比的增加而增强，也不可归因于文本体裁的变化。通过对这一预测偏移进行校准，可得到一个定量度量工具，能够将隐藏的5%和20%的AI文本占比分别还原为6.0%和20.7%。将该度量工具应用于Common Crawl的FineWeb快照时，估计出2022年AI文本占比为0.2%，2023年为1.9%，2024年为9.0%，2025年为12.4%，这些结果与Binoculars检测器的结论一致。

---

## 449. Beyond Maximum Entropy in Stationary Online Matching

**arXiv ID:** 2612.28287 | [PDF](https://arxiv.org/pdf/2612.28287v1)

**作者:** Hao Ru `[一作]` (University of Leeds), Qiancheng Zhao `[通讯]`

**关键词:** `Computer Science and Game Theory` `Optimization` `Graph`

本文研究了平稳在线匹配算法——即无论顶点到达顺序如何都产生相同匹配分布的算法——其设定为各边独立激活，且每个顶点处的激活概率之和不超过1。作者给出了已知首个适用于一般图的平稳算法：在给定边处于激活状态的条件下，该算法以至少0.3718的概率接受该边。他们证实了Aminian、Niazadeh和Nuti的猜想，即最大熵方法（将边的边际概率设为与激活概率成正比）在一般图上可保证约0.3660的接受率，且该界是紧的——这一点可由一个四元环加上极少激活的对角边所构造的例子说明，对该例子任何重加权都无法改进。为突破这一上界，所提出的算法在第一个顶点到达之前随机地在两个分布之间进行选择：一个分布偏好四元环的四条边，并在每条边上取得更高的接受率；另一个分布则针对对角边。作者证明，对公共邻居的竞争限制了第一个分布的不足，从而使第二个分布能够弥补其全部缺口。该算法在输入为有理数时可在期望多项式时间内运行，并且论文进一步证明，即使在简单图上，也不存在能保证0.3742接受概率的平稳算法。

---

## 450. Chemically Grounded Agentic Molecular Structure Elucidation from Experimental NMR Data

**arXiv ID:** 2612.28288 | [PDF](https://arxiv.org/pdf/2612.28288v1)

**作者:** Hadi Tavassol `[一作]` (Google), MohammadHossein Bateni `[通讯]` (Google)

**关键词:** `Artificial Intelligence` `Drug Discovery` `Transformer` `Large Language Model` `Agentic AI` `Text` `Tabular` `Benchmark`

本文提出了一种以化学原理为基础的核磁共振（NMR）结构解析智能体流程，能够从分子式和实验测得的一维 1H 与 13C 数据出发推断分子的连接关系，填补了单次求解器与谱图库在新型化合物上的空白。该方法将基于物理化学原理的 NMR 谱图正向模拟与模块化的 Gemini 智能体系统以及模拟的二维相关谱（COSY、HSQC、HMBC、NOESY）相结合，用于提出并验证候选结构。正向模拟在四个数据集上对非活泼质子的 1H 预测达到 0.101–0.168 ppm 的平均绝对误差。在一个刻意构建的高难度 20 个化合物的实验逆问题基准上，单独的通用大语言模型仅取得 50.0%–80.0% 的精确匹配率，反映出前沿模型的化学推理能力虽有提升但仍有限；而由 Agents Team 驱动、使用 Gemini 4 Argon 且不具备网络或数据库访问权限的完整智能体流程，达到了 95.0% 的 Top-1 和 100.0% 的 Top-3 精确匹配率，平均 Morgan Tanimoto 相似度为 0.98，几乎使该基准饱和。在 Gemini 4 Argon 上进行的 2×2 消融实验表明，这一性能提升同时依赖于多智能体推理与 NMR 验证器：配备验证器的单一智能体得分为 65.0%，而无验证器的 Agents Team 则降至 35.0%。在平均候选相似结构数量增加 10.26 倍的情况下采用 Deeper Search 的压力测试并未改变 Top-1 准确率，而局部一致性分析成功区分了全局位移误差仅相差 0.045–0.069 ppm（1H）和 0.15–0.28 ppm（13C）的同分异构体。作者发布了参考规范、基准数据集以及 Antigravity Teamwork 指南，以便该流程的复现与适配。

---

## 451. Anchor-Conditioned On-Policy Distillation for Concept Erasure in Text-to-Image Generative Models

**arXiv ID:** 2612.28284 | [PDF](https://arxiv.org/pdf/2612.28284v1)

**作者:** Uichan Lee `[一作]` (Seoul National University of Science and Technology), Sangheum Hwang `[通讯]` (Seoul National University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Knowledge Distillation` `Diffusion model` `Image` `Text` `Multimodality`

本文研究了文本到图像生成模型在概念擦除中始终存在的权衡问题，即如何有效抑制目标概念同时保留非目标的生成能力。作者考察了在线策略蒸馏（on-policy distillation, OPD）能否改善这一权衡，该方法在学生模型自身访问的状态上提供监督信号。他们首先证明，以现有的概念擦除模型作为冻结教师来施加OPD，能够在多种擦除方法中强化对目标概念的抑制，同时较大程度地保留非目标生成能力，但这一做法需要一个单独训练的概念擦除教师模型。为消除这一依赖，他们提出了锚点条件在线策略蒸馏（Anchor-Conditioned On-Policy Distillation, AC-OPD）：以原始预训练文本到图像模型的一份冻结副本作为教师，并以非目标锚点提示词对其进行条件约束；学生模型在指定待擦除概念的目标提示词下生成轨迹，并在学生访问的状态上匹配冻结模型的锚点条件转移均值，且监督仅限制在生成的早期时间窗口内——作者发现这比在完整轨迹上进行蒸馏能获得更好的擦除-保留权衡。在裸体内容和知识产权角色擦除上的实验表明，该方法能有效抑制目标概念，同时较大程度地保留非目标的文本-图像对齐能力和组合生成能力，一项人类研究也支持角色擦除的结果；在语义相关的非目标概念上的评估显示，其保留效果优于现有的擦除方法。

---

## 452. Benchmarking design-of-experiments guidance in physics-grounded engineering simulations

**arXiv ID:** 2612.28262 | [PDF](https://arxiv.org/pdf/2612.28262v1)

**作者:** Binglin Wang `[一作]` (National University of Defense Technology), Jianguo Sun `[通讯]` (Xidian University)

**关键词:** `Machine Learning` `Optimization` `Hyperparameter Search` `Data-Centric Learning` `Benchmark` `Physics Related`

工程实践者在诸如代理模型选择、仿真预算分配和失效概率估计等任务中依赖试验设计（DOE）方面的指导，然而由解析测试函数导出的指导可能无法充分刻画真实工程系统所特有的响应结构与失效边界。为弥补这一空白，作者提出了DOE-Benchmark框架，该框架在涵盖六个工程领域的34个确定性低阶仿真器上比较了20种采样—代理模型组合，评估指标包括排序迁移性、预算充足性和失效概率校准性。在每个输入维度分配10个训练样本（10d）的预算下，各方法在匹配的解析—物理算例面板上的排序具有良好一致性，斯皮尔曼相关系数达到0.914，表明排序一致性较强。然而，预算充足性在不同响应特征组之间差异显著：基于点估计，七个组中仅有三个组有一半以上的方法在该预算下达到了预设的精度目标，这表明10d只是一个起点而非普适性建议，后续样本量需依据具体算例的精度评估加以确定。失效概率估计呈现正向的平均偏差，但该模式对算例构成较为敏感，尚不足以确立适用于所有算例的一般性偏差。作者还区分了方法的相对性能与工程决策所需的绝对精度，并发布了算例库、可复用实现及有文档记录的分析过程，为实践者选择候选设计模型组合、并在其目标应用中验证精度、数据需求和校准性提供基础。

---

## 453. Rollout Endpoint Supervision for Image and Video Generation with Flow Matching

**arXiv ID:** 2612.28260 | [PDF](https://arxiv.org/pdf/2612.28260v1)

**作者:** Zhihan Gao `[一作]` (Hangzhou Xiaoying Innovation Technology Co., Ltd.), Hongxin Zhang `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Flow-based Model` `Ordinary Differential Equation` `Image` `Video`

本工作研究了流匹配（flow-matching）模型采样中的复合误差问题——即预测速度的误差会沿潜状态在各采样步之间不断传播累积——并提出了一种微调策略，在标准逐点速度损失之外额外加入端点损失。训练时，从基础采样调度中选取一个区间，并按噪声强度在其接近中点处进行切分；模型在该区间内执行两个欧拉子步，用第一次更新来预测第二次更新所需的速度，并将由此得到的端点与由同一干净样本和同一噪声实现推导出的解析端点进行比较，且在反向传播过程中重新计算第一次预测。推理时仍使用原始采样器，并保持每步速度评估次数预算固定。在四个图像模型上，以8、12、16和20个欧拉步在200条训练集提示词上评估，滚动（rollout）训练在全部16个"模型-预算"组合中均降低了Clean-FID，两种误差降低方案的平均增益为6.03分。此外，按维度加权的离散度加权在16个组合中的12个里降低了Clean-FID，平均降低0.53分。在视频方面，对两个模型使用100组固定提示词与首帧进行评测，结果显示：在Wan2.2-TI2V-5B上，两种滚动配置在所有预算下均提升了一致性、平滑度和美学表现，但降低了运动强度；而在LTX-2上，离散度加权滚动在所有预算下提升了背景一致性，却降低了运动平滑度。作者指出，由于每种配置仅使用一个训练随机种子，时间步采样、中间状态暴露、端点监督以及训练计算量各自对观测到的增益的贡献仍有待厘清。

---

## 454. Teach What the Student Can Execute: Executable Privileged Distillation for Multi-Turn Whole-Slide Agents

**arXiv ID:** 2612.28253 | [PDF](https://arxiv.org/pdf/2612.28253v1)

**作者:** Xinyu Yang `[一作]` (Fudan University), Xin Liu `[通讯]` (Fudan University)

**关键词:** `Artificial Intelligence` `Classification` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Anomaly Detection` `Transformer` `Vision Language Model` `Agentic AI` `Reinforcement Learning` `Image` `Multimodality` `Biomedical Data`

本工作将全切片图像诊断建模为一个长时程、部分可观测的决策过程，其中智能体需要决定在哪里观察、以何种放大倍率观察、如何解读每个视野并生成报告。作者指出，从可访问病灶标注的特权教师进行同策略蒸馏（OPD）存在一个关键问题：教师的许多目标对学生而言是不可执行的，因为教师指向的是学生尚无法识别的病灶、依据的是学生从未观察到的视野、给出的标签也不存在于学生的输入之中。这种错配被称为"执行鸿沟"（execution gap），研究表明它会抵消OPD本应带来的一阶提升。为解决这一问题，作者提出了可执行特权蒸馏（EPD）：对于导航、视野问答和最终报告，每一处教师目标都被替换为教师附近KL球内的某个分布，该分布在学生自身的后续轨迹上最大化优势估计，并按优势平方跨度在各轮次之间分配轨迹级KL预算。在CAMELYON16上，采用EPD训练的Qwen3-VL-8B智能体取得0.888的测试AUROC，优于在同一环境下训练的八种OPD与强化学习基线（0.809–0.852），并且保持了40倍放大倍率下的阅读能力，对孤立肿瘤细胞的召回率最高（0.525，基线为0.198–0.447）。在来自五个中心的500张CAMELYON17切片上，EPD取得0.899的AUROC，而基线范围为0.846–0.866。

---

## 455. PhotoDAgger: On-Policy Distillation of Self-Play Driving Policies into End-to-End Planners via Render-to-Photo Feature Translation

**arXiv ID:** 2612.28250 | [PDF](https://arxiv.org/pdf/2612.28250v1)

**作者:** Chihiro Noguchi `[一作]` (InfoTech, Toyota Motor Corporation), Takaki Yamamoto `[通讯]` (InfoTech, Toyota Motor Corporation)

**关键词:** `Robotics` `Autonomous Driving` `Knowledge Distillation` `Domain Adaptation` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Image`

基于向量化状态进行自博弈强化学习可获得在闭环中表现鲁棒的驾驶策略，但训练此类策略所需的仿真步数远超可大规模渲染的规模，这使得通过自博弈直接从相机图像端到端训练驾驶模型变得不切实际。蒸馏提供了一条更可行的路径：可将自博弈教师蒸馏为基于图像的学生模型（在渲染状态上使用DAgger），但关键挑战在于确保蒸馏所得技能能够从示意图式渲染迁移到真实照片。以往工作的做法是冻结在渲染数据上训练好的规划器，并将图像编码器与之对齐，从而使教师的技能在部署时仅通过一个在记录数据对上拟合的映射作用于真实照片。与之一不同，PhotoDAgger将该映射从部署模型移至训练阶段，通过在照片域特征上运行DAgger使规划器本身适应照片域。具体而言，利用照片与渲染图配对记录的已记录状态来拟合一个特征翻译器，将学生模型自身状态的渲染特征映射到照片域，从而使规划器能够在该域中同时学习教师标签和已记录状态的真实照片；一个源标记（source token）向规划器指示标签来自教师还是人类，部署时使用人类标记，策略即可在获得教师闭环技能的同时保留人类的驾驶风格。在受控对比实验中，PhotoDAgger在HUGSIM闭环基准上优于行为克隆和基于对齐的迁移方法，并在NAVSIM navhard上与之持平。

---

## 456. Spherical Prototype-Guided Graph Clustering with Hard-Node Awareness

**arXiv ID:** 2612.28242 | [PDF](https://arxiv.org/pdf/2612.28242v1)

**作者:** Jimei Li `[一作]` (Southwest Jiaotong University), Xiaohu Tang `[通讯]` (Southwest Jiaotong University)

**关键词:** `Machine Learning` `Representation Learning` `Graph Neural Network` `Contrastive Learning` `Graph`

深度图聚类旨在无监督条件下将属性图划分为语义上有意义的簇，然而现实世界图中的许多困难节点在单一视图内靠近边界处其簇归属模糊，或跨视图时归属不稳定。现有方法通常依赖相似度或置信度来指导困难节点的加权或增强，但未能充分区分边界模糊性与跨视图不稳定性。为此，本文提出SPHA——一种球面原型引导的困难节点感知图聚类方法，其以单位超球面上的簇原型作为共享的几何参考。该方法通过节点到其两个最近原型的角距之差来量化边界模糊性，并利用节点在两个视图中软分配分布之间的Jensen-Shannon散度来度量跨视图归属不稳定性。SPHA依据边界模糊性和高置信度的跨视图分配冲突动态调整属性扰动，通过原型辅助注意力机制精炼困难节点的表示，将原型诱导的软协同聚类关系作为辅助正项纳入对比学习目标，并对涉及跨视图分配不稳定节点的辅助关系降低权重。在六个真实数据集上的实验表明，SPHA在大多数数据集与指标组合的比较中均取得最优结果。

---

## 457. RouteSizer: Sizing Wide Expert Parallelism from Routing Statistics in Mixture-of-Experts Inference

**arXiv ID:** 2612.28236 | [PDF](https://arxiv.org/pdf/2612.28236v1)

**作者:** Dezhen Lu `[一作]` (University of Tübingen), Jiaxing Yang `[通讯]` (Fudan University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

混合专家模型的推理服务通常将专家分散到多块 GPU 上，并以经验常数来设定冗余度、统计窗口和宽度；而 RouteSizer 则从路由统计量出发，预测最繁忙秩（每一层都要等待其完成）的负载以及一个秩所触及的专家数量，并对副本数给出上界。作者在 Qwen3-30B-A3B、OLMoE-1B-7B 和 gpt-oss-20b 的记录路由上，跨三个语料库并在一个推理引擎上验证了该方法。主要结果围绕最繁忙秩展开：在标定路由分布上的蒙特卡洛估计，通过折半检验可将该秩的超额负载控制在几个百分点以内；对这一负载的冻结检验在两个模型的五组“模型—语料库”配对以及第三个模型的全部三个语料库上均成立，但这要求标定流量与服务流量来自同一语料库——在一个语料库上标定而在另一个语料库上服务时，18 个有序配对中仅有 3 个落在冻结区间内。一个秩所触及的不同专家数量在五组配对的每个单元格中预测误差均在 2% 以内，但在第三个模型的一个语料库上则不然。该方法从两侧为均衡所需的冗余专家数量给出界，并量化了即使引擎能够完全拆分时仍需要的额外冗余；它还表明统计窗口按文档计数比按步数计数更有效（且较长的文档比冻结规则所假设的更有帮助），并且占用率形式可迁移到引擎层面。文中用一张表将每个部署常数映射到其所依赖的路由统计量，不过宽度选择与重排周期需要超出路由统计量的信息。固定的副本裕度在三个模型中有两个的代码提示上失效，而步时定律的跨节点迁移仍待解决；一份清单记录了每项判据及其结果，包括失败情形。

---

## 458. Concise by Design: Right-Sizing Agent Communication Networks

**arXiv ID:** 2612.28309 | [PDF](https://arxiv.org/pdf/2612.28309v1)

**作者:** Carolina Fortuna `[一作]` (Jožef Stefan Institute), Blaž Bertalanič `[通讯]` (Jožef Stefan Institute)

**关键词:** `Networking and Internet Architecture` `Computational Efficiency` `Optimization` `Large Language Model` `Agentic AI` `Text`

基于大语言模型（LLM）的智能体正日益被用于网络运维，将运维人员的意图转化为操作、诊断故障并跨技术领域进行协调；当多个智能体协作时，它们构成智能体通信网络（ACN），其协作收益必须大于协调开销。作者提出了一种参考智能体运行时架构，包含智能体服务、模型层、智能体层以及由嵌套智能体分组构成的协调层，并辅以贯穿各层的保障平面，同时将该架构与O-RAN、IETF和ETSI的新兴标准相对应。作者基于最多30个智能体组成的团队所开展的实验，以及社会心理学关于群体表现的发现，归纳出六条ACN设计准则：智能体之间应通过通信进行修正而非重复，应传递决策而非完整对话记录，并应以小型嵌套分组的方式组织；这些准则的动因在于观察到处理同伴消息主导了能耗成本，而准确率随团队规模增大趋于饱和。在网络配置任务上的测量结果验证了这些准则：五个冗余智能体使每项任务的GPU能耗翻倍却未能改善冲突检测，而将大型需求集划分给有限数量的工作者处理，则能以一半的能耗提升需求规范转换的准确率。

---

## 459. Assessing Cross-Cohort Generalization of Medical Foundation Models for MRI-based Alzheimer's Disease Classification

**arXiv ID:** 2612.28298 | [PDF](https://arxiv.org/pdf/2612.28298v1)

**作者:** Kaouther Mouheb `[一作]` (Erasmus MC), for the Alzheimer's Disease Neuroimaging Initiative `[通讯]` (Erasmus MC)

**关键词:** `Artificial Intelligence` `Classification` `Domain Adaptation` `Representation Learning` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Alzheimer's Disease`

医学影像基础模型旨在提取可泛化的特征，但其表征可能编码了特定队列的信息，从而使下游分类器偏向于用于适配的队列。本研究探讨了医学基础模型特征空间中适配队列与目标队列之间的可分性程度是否与阿尔茨海默病（AD）分类的跨队列泛化能力相关。作者利用来自六个痴呆队列的3095例T1加权MRI扫描数据以及六个医学基础模型（SAM-Med3D、BrainIAC、3DINO、Medical-SAM2、Curia-2和nnFoundation），将队列可分性量化为线性探针区分两个队列参与者的AUC，将泛化能力量化为在一个队列上适配、在其他队列上测试时线性探针区分AD与认知正常参与者的AUC。研究发现，各队列在基础模型特征空间中高度可分（平均AUC为0.83），而AD分类的AUC在未见过队列上平均下降0.09。线性混合效应模型显示，更高的队列可分性与更低的外部分类AUC显著相关（β = -0.21，95% CI [-0.29, -0.13]，p < 0.001），且这一负相关关系在所有受试基础模型中均成立，并在校正人口学和采集参数差异后仍具有显著性（β = -0.16，p = 0.001）。作者据此得出结论：特征层面的队列可分性可作为判断基础模型在部署到新的临床场景前是否需要额外适配的一个实用指标。

---

## 460. Graph Evidence Is Not Text Evidence: Serialization Faithfulness as Structural Invariance in Graph-Grounded Language Models

**arXiv ID:** 2612.28303 | [PDF](https://arxiv.org/pdf/2612.28303v1)

**作者:** Lifan Hu `[一作]` `[通讯]` (National University of Singapore), Lifan Hu (National University of Singapore)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Graph` `Benchmark`

本文认为，基于图的语言模型通常仅通过答案准确率进行评估，未必展现出忠实的图接地推理能力，因为序列化提示只是图的一种字符串表示，而非图本身。作者提出，忠实推理要求组合预测器在图—查询等价类上有良好定义，即结构等价的图—查询对应关系应产生相同的预测，而不应受文本实现方式的影响。作者将这一要求形式化为结构不变性性质，并把不忠实性分解为三个组成部分：句法不稳定性、语义干扰和干扰项易感性，并针对每一部分引入了相应的诊断指标。在受控的图推理任务上，DeepSeek-V4-Flash 取得了 98.9% 的准确率和近乎完美的句法稳定性（FS = .975），但在语义名称重标注下其同构一致性从 .969 降至 .701（Δ_sem = .268），原本正确的答案中仅有 72.9% 在这一变换后仍然正确。在四个模型系列中，作者观察到高准确率模型存在针对性的语义干扰，较弱模型则表现出广泛的不忠实性，而近乎完美的不变性构成了一种能力上限。由此，作者得出结论：基于图的大语言模型可以在保持高准确率的同时并不具备结构忠实性，因为其预测在图等价的文本重标注下可能无法保持不变。

---

## 461. Improved Consistent Release of Hierarchical Counts

**arXiv ID:** 2612.28307 | [PDF](https://arxiv.org/pdf/2612.28307v1)

**作者:** Christian Janos Lebeda `[一作]` (University of Copenhagen), Sia Sejer `[通讯]` (BARC, University of Copenhagen)

**关键词:** `Data Structures and Algorithms` `Safty and Privacy` `Optimization` `Graph`

本研究探讨了对与有根树的叶节点相关联的数据点进行子树计数的差分隐私发布问题，目标是在每个父节点的估计值等于其子节点估计值之和的约束下，最小化无偏一致估计的最大方差。作者表明，一种类似于Census TopDown的自顶向下发布策略——其中子子树的估计值由满足已发布父节点估计值约束的新鲜含噪计数得到——其表现优于或至少不逊于常用的方法，即向子树计数添加独立噪声后再投影到一致的估计值上。当噪声经过校准使每个估计值具有相同的方差V时，该方法可在线性时间内产生无偏、一致的估计值，并满足ρ-zCDP，其隐私参数取决于从根到叶路径上的节点度数，因而适用于任意形状的层次结构。对于深度较大的二叉树，与添加独立同分布高斯噪声后再进行一致性后处理的方法相比，该方法可将最大方差降低最多45%。该方法建立在Privelet的名义小波变换的基础上，并将Dharangutte、Gao、Gong和Wang（AISTATS 2025）提出的级联采样机制进行了推广。对于完全树，作者证明了一个相匹配的下界，表明任何采用高斯噪声的因子化机制都无法取得更小的最大方差。该自顶向下机制支持层次结构的自适应扩展（通过展开叶节点），并且估计值可以自顶向下地取整为一致的无偏整数，方差增加不超过1/6。该机制还被进一步扩展，用于回答每个子树中数据点上的线性查询工作负载，并且对于完全树，该扩展在采用高斯噪声的因子化机制中被证明是最优的。

---

## 462. LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding

**arXiv ID:** 2612.28261 | [PDF](https://arxiv.org/pdf/2612.28261v1)

**作者:** Leiquan Zheng `[一作]` (South China University of Technology), Yuan Liu `[通讯]` (South China University of Technology)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

自推测解码通过采用由目标模型部分层构成的轻量级草稿模型进行生成、并用完整目标模型进行验证，从而加速大语言模型的推理，其关键挑战在于确定有效的层配置策略。为解决这一问题，本文提出了LEAP——一种即插即用的方法，将草稿模型的构建问题建模为通过蒙特卡洛树搜索（MCTS）优化的序列决策过程。为在深度大语言模型极其庞大的搜索空间中高效导航，LEAP利用了两个经验性观察：预填充阶段得到的冗余信息在解码阶段仍具有指示作用，以及层冗余呈现分区特性。这些观察通过区域划分与层分组构建了结构化的搜索空间，作为一种归纳偏置提升了MCTS的效率。实验结果表明，LEAP可将大语言模型推理加速1.7倍至2.0倍。

---

## 463. IIT Patna at "ICPR 2026 Competition on Beyond Visible Spectrum: AI for Agriculture 2026"

**arXiv ID:** 2612.28273 | [PDF](https://arxiv.org/pdf/2612.28273v1)

**作者:** Soumyajyoti Mohanta `[一作]` (Indian Institute of Technology Patna), Chandranath Adak `[通讯]` (Indian Institute of Technology Patna)

**关键词:** `Artificial Intelligence` `Classification` `Recognition` `Representation Learning` `Optimization` `Transformer` `Image` `Multimodality` `Agriculture Related`

本文介绍了印度理工学院帕特纳分校（IIT Patna）参加ICPR 2026"超越可见光谱：面向农业的人工智能"竞赛的情况，该竞赛聚焦于利用多模态与多光谱遥感数据实现作物病害的自动识别。团队针对竞赛的两个赛题分别提交了三个独立的解决方案框架：其中两个方案用于赛题一（基于多模态遥感影像的作物病害自动多模态诊断），该赛题要求从配准的RGB、多光谱和高光谱无人机影像中进行作物病害识别；另一个方案用于赛题二（利用Sentinel卫星数据与自监督学习提升作物病害自动分类），该赛题要求基于多光谱Sentinel卫星影像进行作物病害分类。针对赛题一，两个提交方案探索了互补的技术路线，包括结合物理建模与最优传输的温度校准多模态集成融合方法，以及采用硬投票集成的多模态深度表征学习方法，二者在最终排行榜上分别获得第1名和第3名。针对赛题二，所提交的方案采用基于预训练Swin Transformer的层次化分类框架，将父级分类器与专门的子级分类器相结合，以缓解细粒度类别混淆问题，在赛题二最终排行榜上取得第10名。本报告凸显了多模态融合、光谱表征学习、集成方法以及层次化分类在农业病害识别中的有效性。

---

## 464. Verifiable handoff of settled research agreements across institutional and Ethereum Virtual Machine services

**arXiv ID:** 2612.28245 | [PDF](https://arxiv.org/pdf/2612.28245v1)

**作者:** Lukas Weidener `[一作]` (Molecule AG), Phillip Lee `[通讯]` (Molecule AG)

**关键词:** `Software Engineering` `Safty and Privacy` `Tabular` `Finance Related`

本文探讨的问题是：当一项科研资助服务关闭时，后续接手的资助方如何核实此前约定完成了哪些工作、工作是否已完成以及款项付给了谁；为此，作者检验了"科学资助与验证协议"（Scientific Funding and Verification Protocol，SFVP）能否在机构内部服务与以太坊虚拟机（EVM）服务之间保存此类证据。作者构建了一份模拟协议，资助对两种利用公开测量数据预测阿德利企鹅体重方法进行对比，并指出即便对比结果不确定，该对比本身也被视为可接受；在付款服务关闭之前，各方保存了经签名的记录。服务关闭后，测试软件组装出证据包、签署检查点，并将副本存入一份独立的信任文件。转账测试在两个 SQLite 数据库之间以及 SQLite 与本地以太坊虚拟机之间双向进行。全部九笔原始付款均在无需查询源系统的情况下得到验证。在预先设定的九个案例中，有六个案例的接收方追加资助了后续工作，其中包括三个源系统曾建议停止的案例；每个后续案例都需要新的签名和合成资金，并且只结算一次。在文件名排序规则得到澄清后，两个独立的验证程序对所测证据包得出了一致结论，并且两者都拒绝了 2,200 个测试用例中全部 1,897 个适用的无效输入。十项中断测试均未产生重复付款，不过响应丢失可能导致事件历史不完整。在一项涉及绑定代币的智能账户（Onchain Labs）的单独测试中，有人请求追加资助，该账户与一个参考账户均被作为执行者进行测试；对两者而言，即使原所有者重新获得控制权，其此前的授权仍然无效，只有新的授权才使每个案例产生一次付款。作者指出，验证某一历史付款并不会赋予接收方动用新资金的权限。

---

## 465. Beyond Stage Isolation: Cross-Stage Encoder Reuse and I/O--Compute Orchestration for Open-Loop VLA RL Post-Training

**arXiv ID:** 2612.28239 | [PDF](https://arxiv.org/pdf/2612.28239v1)

**作者:** Ming Li `[一作]` (Harbin Institute of Technology), Shaohuai Shi `[通讯]` (Harbin Institute of Technology)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Reinforcement Learning` `Mixture of Experts` `Vision Language Model` `Vision-Language-Action Model` `Image` `Multimodality`

本文研究了基于强化学习的多模态模型后训练中所存在的大量开销问题，尤其是面向视觉密集型开环视觉-语言-动作（VLA）任务时，现有系统围绕彼此孤立的算法阶段来组织执行，从而限制了计算复用以及I/O与计算的重叠。核心问题在于：不同强化学习阶段会对相同的视觉输入进行重复编码，造成计算冗余；同时，输入准备、阶段间数据传输和输出后处理等I/O操作会引入显著延迟，而仅靠阶段内部的流水线无法将其完全隐藏。作者提出了一个跨阶段边界来组织计算与I/O的系统，包含两种互补机制：版本感知的编码器复用机制，在保持参数版本一致性和梯度传播的前提下跨阶段共享视觉表征；以及基于图的I/O-计算编排器，由离线规划器和事件驱动运行时组成——离线规划器根据性能剖析得到的开销选择任务粒度和执行顺序，事件驱动运行时则依据该计划跨阶段重叠I/O与模型计算。在稠密模型与专家混合模型、不同视觉输入长度以及不同集群规模下，该系统相比配备TransferQueue的VERL实现了最高2.80倍、相比RLinf实现了最高2.17倍的端到端加速。

---

## 466. Renoise Consistency: Unlocking Efficient Self-Correction for Diffusion Large Language Models

**arXiv ID:** 2612.28231 | [PDF](https://arxiv.org/pdf/2612.28231v1)

**作者:** Jihoon Lee `[一作]` (Yonsei University), Jaehyung Kim `[通讯]` (Yonsei University)

**关键词:** `Computation and Language` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Diffusion model` `Text`

扩散大语言模型（DLMs）因其快速灵活的生成能力而被视为自回归模型的替代方案，但现有的解码算法往往模仿自回归生成方式，这限制了DLMs在速度和灵活性方面的优势，并导致误差传播，而当前基于采样的纠错方法则带来高昂的计算开销。为解决这些问题，作者提出了Renoise Consistency（重噪一致性），这是一种事后自我纠错方法，能够最大化训练与推理之间的一致性，并可应用于任何解码算法且具备灵活的计算预算；同时提出了Adaptive Block Drafting（自适应块起草），利用DLMs一致的内在表示来降低整体计算成本。两者结合后，所提方法相较于半自回归基线最高可实现9.00%的性能提升，同时将前向步数减少了25.85%。

---

## 467. Knowing That, Knowing How, Not Knowing When: Conditional Knowledge Failures in LLM Reasoning

**arXiv ID:** 2612.28209 | [PDF](https://arxiv.org/pdf/2612.28209v1)

**作者:** Yubo Li `[一作]` (Carnegie Mellon University), Rema Padman `[通讯]` (Carnegie Mellon University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了语言模型为何能解决困难问题却在简单问题上出错——即在不该运用某知识的地方运用了它，例如在糖与水的混合问题中错误地进行单位换算，或为50米外的洗车店建议步行前往。作者借鉴教育心理学的区分，将知识划分为三类——陈述性知识（知道"是什么"）、程序性知识（知道"怎么做"）和条件性知识（知道"何时/何处适用"），并在预注册研究中跨七个任务族、八个开源模型对它们进行了测量。核心发现是：模型具备事实性知识和程序性技能，却缺乏关于何时应用它们的条件性知识——例如，模型知道一杯等于48茶匙，也能在没有误导性线索时正确解题，却很少判断该事实在当前语境中是否相关，而且结果在生成任何推理之前就已确定。在单位换算任务中，作者表明这一失败由少数注意力头承载，消融该机制可将 Qwen2.5-Math 的准确率从0.59提升至0.97，且不损害真正需要该运算的换算任务的表现。作者据此得出结论：真正有效的做法是显式的条件性检查，而非更多事实、更大规模或更多示例，并类比指出应当像教学生那样，把"知道何时适用"训练为一个显式步骤。

---

## 468. An Effective Energy Consumption Prediction Model in Robot-assisted Additive Manufacturing Using Physics-informed LSTM Neural Network

**arXiv ID:** 2612.28301 | [PDF](https://arxiv.org/pdf/2612.28301v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Recurrent Neural Network` `Time Series` `Sequential` `Physics Related`

机器人辅助增材制造涉及长时间机器人作业和不规则的电机运动，使得能耗（EC）建模极具挑战性；现有的机器人动力学分析方法以及纯数据驱动方法均无法捕捉复杂约束下的非线性能耗规律。为解决这一问题，本文提出了一种混合能耗建模框架，将机器人物理模型与长短期记忆（LSTM）网络相结合。该框架首先由机器人物理模型计算关节级电机电流，然后应用针对各关节的电流LSTM（C-LSTM）网络补偿残差误差，最后通过独立的能耗LSTM模型将补偿后的电流映射为瞬时功率与总能耗。在六种代表性沉积路径上开展的实验验证表明，所提方法在完全未见过的轨迹上将能耗预测误差从9.78%降至1.01%。该框架还支持对任意沉积路径进行执行前的能耗估计，从而可在实际打印之前实现节能运动规划；作者称其为机器人辅助增材制造领域首个依赖轨迹的能耗建模框架。

---

## 469. SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models

**arXiv ID:** 2612.28220 | [PDF](https://arxiv.org/pdf/2612.28220v1)

**作者:** Ming Xu `[一作]` (Tencent), Wei Xu `[通讯]` (Tencent)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Recurrent Neural Network` `Large Language Model` `Reinforcement Learning` `Text` `Benchmark`

本文考察了从循环语言模型（looped language models）的精度提升中获益的问题，是否与从 token 节省中获益的问题相同，并指出一种常见的评测做法——复用同一份基线回复来同时界定"预算耗尽"问题组和"得分正确"问题组——会引入一个基线内的混淆项，从而可能在给定预算上限之下反转收益的表观符号。作者提出了 SelfLoop-RL，一种在固定递归深度下奖励更短且经验证的解答的训练方法，并在 MATH-500 上进行了评测。在 4,096 token 的预算下，通过一个独立的基线锚点识别出 110 个问题，Ouro-2.6B 模型在其上的准确率提升了 18.64 个百分点，而其余 390 个问题贡献了 72% 的 token 节省，但准确率基本没有变化（−0.13 个百分点）；在采样解码下总体准确率提升 4.0 个百分点，不过在两次贪心解码运行中该数值在 0.8 到 4.0 之间波动。在更大的 16,384 token 预算下，训练后的模型少用了 31.7% 的 token，但得分低了 1.8 个百分点，表明精度收益在更高预算下无法延续。作为一个补充实验，仅在冻结的 Qwen4-35B-A3B 主干上更新一个递归适配器，产生了相反的模式——短预算下准确率提升而输出长度几乎不变——进一步印证了精度收益与 token 节省源自不同的问题集合，且哪一类收益得以保留取决于预算设置。

---

## 470. Mid-level visual statistics, not semantic embeddings, are the right target for EEG image retrieval

**arXiv ID:** 2612.28299 | [PDF](https://arxiv.org/pdf/2612.28299v1)

**作者:** Jaime Delgado Saa `[一作]` (Xtropi PTE. LTD.), Trent McConaghy `[通讯]` (Xtropi PTE. LTD.)

**关键词:** `Artificial Intelligence` `Retrieval` `Representation Learning` `Convolutional Neural Network` `Transformer` `Contrastive Learning` `Image` `Biomedical Data`

本文研究了基于脑电（EEG）的图像检索中对对齐目标的选择问题——这一因素所受到的关注远少于编码器架构。作者在单一固定流程下比较了十种图像表征，其中脑编码器、数据、数据划分、训练目标和评估方式均保持不变，仅改变表征。在两个数据集、三十名于不同实验室使用不同设备记录的被试上，中层视觉结构的表征大幅优于CLIP等语义嵌入。这一规律在单一网络内部同样得到印证：ImageNet训练的ResNet50各连续阶段的性能提升至第三阶段达到峰值，而在第四个即语义最强的阶段发生崩塌，其表现低于此前所有阶段，也低于CLIP。作者还将常用的对比学习目标替换为一种适配重复试验的目标函数，将同一图像的多次重复呈现视为同一反应的多个正样本，并在单次试验而非其平均值上进行训练。一种融合了方向能量、纹理统计量与局部外观测量的表征，在THINGS-EEG2上的200类零样本识别中取得了87.5%的Top-1准确率，在Alljoined-1.6M上取得13.8%，两种情形均超越了已发表的最佳结果，而在同一流程下CLIP ViT-bigG/14仅达到35.2%。作者据此得出结论：相较于语义嵌入，中层视觉特征，配合针对任务结构定制的损失函数，能够显著提升EEG图像检索性能。

---

## 471. Weighted Triangle-Free 2-Matchings

**arXiv ID:** 2612.28292 | [PDF](https://arxiv.org/pdf/2612.28292v1)

**作者:** Tobias Mömke `[一作]` `[通讯]` (University of Augsburg), Tobias Mömke (University of Augsburg)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文研究了 Hartvigsen 于 1984 年提出的一个猜想：他给出了求基数最大的无三角形 2-匹配的多项式时间算法，并猜想加权版本也可能在多项式时间内求解。作者对任意具有有理边权的简单图证明了该猜想，并进一步得到了求最大权无三角形 2-因子或判定其不存在性的多项式时间算法。主要的技术贡献是给出了在任意给定无三角形 2-匹配处可行方向锥的一个多项式规模扩展表述；在该锥的一个截面上进行优化即可最大化每改变一条边所带来的增益。一个关键困难在于某条边可能属于任意多个三角形，但作者证明，若禁止一个保持最优值不变的极小三角形族，则这些三角形所共有的边构成一个森林，并借助这一结构性质证明该表述恰好给出了所需的锥。作者在 Lean 证明助手中验证了有理数域上的锥相等性，以及在给定精确有理线性规划求解器条件下两个优化算法的正确性，其中包括线性规划调用次数的多项式上界以及查询与应答的总编码长度界。

---

## 472. SuperServo: How Can Precise System 0 Empower System 2 for Robotics?

**arXiv ID:** 2612.28275 | [PDF](https://arxiv.org/pdf/2612.28275v1)

**作者:** Jindou Jia `[一作]`, Jianfei Yang `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Vision-Language-Action Model` `Image` `Multimodality`

本文研究了精确的底层控制器（称为系统0）如何提升基础模型（Skydive，系统2）的性能，该基础模型能够根据视觉反馈规划机器人动作，而无需单独训练的视觉运动策略。所提出的系统SuperServo将平滑的三维轨迹规划与精确控制相结合：基础模型在场景变化时规划并修正一系列路径点，而控制器则以500 Hz的频率跟踪轨迹并补偿扰动。在仿真实验中，SuperServo实现了多种能力，包括快速迁移、精密插入、长时域操作、扰动抑制、传送带抓取以及动态避障。在一项插座放置任务中，Skydive仅需单次规划即可完成该任务，与使用方向控制相比耗时减少了75%。在10 N的侧向推力扰动下，SuperServo在同一轨迹上将均方根跟踪误差相对于计算力矩控制降低了94%，这表明精确的底层执行使基础模型能够在 successive 感知决策之间执行更长的动作序列。

---

## 473. Demystifying Black-box Models with Symbolic Metamodels

**arXiv ID:** 2612.28269 | [PDF](https://arxiv.org/pdf/2612.28269v1)

**作者:** Ahmed M. Alaa `[一作]` (University of California, Los Angeles), Mihaela van der Schaar `[通讯]` (University of California, Los Angeles)

**关键词:** `Machine Learning` `Explainability and Interpretability`

高准确度复杂机器学习模型的黑箱特性对可解释性构成了重大障碍，尽管在许多应用领域中，理解模型预测往往与实现高准确度同等关键。为解决这一问题，作者提出了符号元建模（symbolic metamodeling）框架，这是一种通用方法，通过构建"模型的模型"——一种以简洁符号表达式表示的代理模型，将黑箱模型转化为人类可理解的白箱函数，该表达式由熟悉的数学函数组成，便于符号运算。元模型采用麦克尤恩G函数（Meijer G-functions）进行参数化，这是一类复值围道积分，在不同的参数设置下，其解可归约为众所周知的代数函数、解析函数和闭式函数，从而能够通过梯度下降实现高效优化，并在极少先验假设的条件下发现模型所学到的函数形式。作者证明了多种常见的模型解释形式均可从符号元模型中以解析方式推导得出，从而确立了其作为模型解释广义框架的地位。

---

## 474. Rule-based decision support for empiric antibiotic prescribing: a proof-of-concept study of explicit recommendation boundaries

**arXiv ID:** 2612.28283 | [PDF](https://arxiv.org/pdf/2612.28283v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Recommendation System` `Safty and Privacy` `Explainability and Interpretability` `Biomedical Data` `Electronic Health Records`

这项概念验证研究聚焦于界定自动决策支持系统应在何时发出或暂缓发出抗生素推荐这一难题，这是将处方指南转化为计算工具的关键一步。作者开发了一套基于规则的系统，纳入六项依据指南制定的策略，覆盖五种抗生素，用于成人复杂性尿路感染（包括急性肾盂肾炎）初始经验性治疗的推荐，并在36个合成情境下、四种配置中进行评估：允许不给出推荐的基线配置、强制推荐配置，以及两种针对产超广谱β-内酰胺酶（ESBL）菌株与铜绿假单胞菌感染并发风险的替代策略。基线配置在36个情境中的27个（75.0%）给出了抗生素推荐，在9个情境中暂缓推荐，原因包括五处规则缺口、两项预设策略冲突和两项范围排除，其中25例（92.6%）与预设参考方案一致。强制推荐实现了对全部36个情境的覆盖，但在34个可评估病例中仅有29例（85.3%）保持一致，并产生了两项超出范围的推荐，体现出覆盖率与精确性之间的权衡。两种针对ESBL和铜绿假单胞菌风险的替代策略将覆盖率提高至36个情境中的29个（80.6%），一致性为29例中的26例（89.7%），且仅改变了两个目标情境，同时没有任何配置在未具备预设ESBL风险因素的情况下推荐碳青霉烯类药物。作者得出结论认为，明确的推荐边界可支持对处方策略进行可重复的计算验证，但强调其结果仅限于一套固定的合成验证情境，且所用参考方案未经独立验证，其临床适宜性、安全性与实用性仍有待确立。

---

## 475. Monitorability in Multiplayer Partially Observable Stochastic Games

**arXiv ID:** 2612.28241 | [PDF](https://arxiv.org/pdf/2612.28241v1)

**作者:** Krishnendu Chatterjee `[一作]` (Institute of Science and Technology Austria), Raimundo Saona `[通讯]` (London School of Economics and Political Science)

**关键词:** `Logic in Computer Science` `Optimization` `Safty and Privacy`

本文对多人部分可观测随机博弈（MPOSGs）的动态分析进行了系统性研究，其动机在于对形式性质进行静态分析往往是不可判定的或在计算上难以处理。作者引入了两个核心概念：可监测性（monitorability），即考察信念动态能否由一个有限状态监测器近似追踪；以及鲁棒可监测性（robust monitorability），它额外要求存在单个监测器能够在转移概率发生微小扰动下追踪信念。作者证明，盲马尔可夫链是可监测的，但一般不具备鲁棒可监测性；而无论是增加一个玩家（得到盲马尔可夫决策过程）还是增加信号（得到部分可观测马尔可夫链），一般都会破坏可监测性。为获得正面结果，作者引入了两个结构性条件——近似有界可达性（在该条件下，信念由历史的某个有界后缀近似确定）及其概率化松弛版本，即概率近似有界可达性——并表明前者保证可监测性但不保证鲁棒可监测性，而后者两者均不能保证。最后，作者识别出文献中两个广为人知的条件——遍历性与本原性，并证明二者均可推出近似有界可达性，从而确保鲁棒可监测性。

---

## 476. Ego2Robot: Generating Object-Centric Robot Demonstrations from Egocentric Videos with Astra

**arXiv ID:** 2612.28251 | [PDF](https://arxiv.org/pdf/2612.28251v1)

**作者:** Jianli Sun `[一作]` (Institute of Automation, Chinese Academy of Science), Yonglin Tian `[通讯]` (Institute of Automation, Chinese Academy of Science)

**关键词:** `Robotics` `Robotic Intelligence` `Data Synthesis` `Generation` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Video` `Image` `Multimodality`

将单目人体视频转化为机器人示教极具挑战性：直接进行手部重定向会在相机抖动、接触遮挡以及人-机器人形态失配的情况下失效，而全场景三维重建在杂乱环境中难以满足毫米级接触容差要求。为解决上述问题，作者提出了 Ego2Robot——一个以物体为中心的实到仿真重放框架，构建于 GPT 6.3 Astra 的多模态空间推理与程序合成能力之上，其恢复的是任务结果、支撑面与接触约束，而非复制人类的关节运动学。该系统将 GPT 6.3 Astra 生成的物体程序与选择性的 MuJoCo 仿真相结合，仿真严格仅施加于 actively 交互的物体，而静态杂乱背景则保留在相机配准的图像图层中，在 53 次桌面实验中保留了 64.77% 的观测像素。规划出的运动可泛化至固定机械臂、双臂操作器以及 16 自由度 Allegro 灵巧手，并辅以自动化的 960 Hz 物理校验与源帧同步。在来自公开人体视频的 64 条操作轨迹上，重放将物体中心误差中位数从图像对角线的 11.11% 降至 4.98%，共涉及 3,005 个可见配对样本。在配备 Allegro 灵巧手的双臂平台上，对侧坐标系拟合将运动通过数从 128 次中的 13 次提升至 45 次，预载荷控制实现了 10/10 的严格自由物体抓取。从初始位移状态进行重定心，将严格通过数从 145 组配对扰动中的 71 组恢复至 130 组（提升 40.69 个百分点），局部运行时间中位数为 31.13 秒，API 总成本为 13.97 美元。

---

## 477. Keeping a Public Story Straight: Memory Interventions for LLM Agents in AIWolf

**arXiv ID:** 2612.28207 | [PDF](https://arxiv.org/pdf/2612.28207v1)

**作者:** Seungjae Ryan Lee `[一作]` `[通讯]` (Independent), Seungjae Ryan Lee (Independent)

**关键词:** `Computation and Language` `Safty and Privacy` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

本文研究了多智能体对话中的公共叙述不一致问题，即同一发言者在未作更正的情况下，其后续公开发言或行为与其先前叙述不相容，并以九人制自然语言社交推理游戏AIWolf作为实验环境。在对官方基线智能体所进行的24局对局进行分析后，通过大语言模型审查并经作者复核，共确认了20处明显的不一致。为解决该问题，作者在九个玩家均采用相同模型与运行时控制的匹配24局实验组中部署了三种记忆干预手段：静态警告、由引擎渲染的逐字自我历史记录，以及由模型自行撰写的私有结构化草稿本。在这些干预手段中，私有结构化草稿本所导致的不一致次数最低，为16次，表明在所测试的三种方法中，它对维持一致的公共叙述最为有效。

---

## 478. Expressiveness Limits of GQL Path Patterns

**arXiv ID:** 2612.28399 | [PDF](https://arxiv.org/pdf/2612.28399v1)

**作者:** Itay Schechner `[一作]` (Hebrew University of Jerusalem), Liat Peterfreund `[通讯]` (Hebrew University of Jerusalem)

**关键词:** `Databases` `Graph`

本文研究了 GQL（查询属性图的新 ISO 标准）中路径模式的表达能力界限，探讨这些模式能够表达哪些路径性质，以及哪些语言设计选择决定了它们的边界。作者在此前基于泵引理论证、针对仅沿边向前遍历且拼接处不共享变量的单向模式之不可表达性结果的基础上，将这些结果推广到 Core GQL 的全部路径模式，适用于每个节点和边仅含一个数据值的图，包括含向后遍历和共享变量的模式。其关键机制是将模式翻译为符号寄存器自动机，其寄存器与模式中的变量相对应，从而得到一个内存下界：任何接受运行都必须保留的值的数量构成自动机寄存器数（进而构成正规形式模式变量数）的下界。作者还分析了迭代之间能够通过拼接缝（seam）传递哪些信息，比较了拼接处不共享任何内容、共享 GQL 中的边界节点，以及共享一个节点、一条边或不共享任何内容等情形，并证明每个足够长的匹配都可被切分为若干片段，其共享的信息仅限于拼接缝所提供的部分，从而排除了需要连续迭代之间共享超出拼接缝内容的性质。由此，Core GQL 中没有任何路径模式能够精确匹配节点值或边值两两互异的路径，也无法匹配边值全部相等或单调递增的路径；在拼接缝处允许一条边可以表达后两种性质，并在配合相等与序测试后使这三种语义形成严格递增的层次，但它仍然无法表达节点值或边值交替出现的路径，尽管此类路径所需的内存仅为 2。该内存下界被证明适用于 GQL 的每一个可将其模式编译为此类自动机的扩展。

---

## 479. Measuring the Network Cost of Post-Quantum Signatures in Bitcoin Core

**arXiv ID:** 2612.28210 | [PDF](https://arxiv.org/pdf/2612.28210v1)

**作者:** Vincent Cautaerts `[一作]` (KU Leuven), Bart Preneel `[通讯]` (KU Leuven)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Benchmark`

本文研究了在后量子公钥与签名应用于比特币网络时,其对网络性能的影响——在基于比特币核心(Bitcoin Core)、跨地理分布式基础设施运行的条件下,这一影响此前尚未被实测。作者将基于格的签名方案HAWK-512作为一种新的见证输出类型(witness output type)集成到比特币核心中,并在一个部署于26个AWS区域、拥有1000个节点的私有比特币网络上,采用基于实证考量的网络拓扑,对每种方案进行30个区块的测试运行,与ECDSA开展对比评估。结果显示,完整的HAWK-512区块所能容纳的交易数量为完整ECDSA区块的0.275倍,而其体积为后者的2.10倍,这与比特币的权重(weight)计量预测相符,并使得在十分钟出块目标下的容量从每秒11.9笔交易降至每秒3.3笔交易。两种方案在单笔交易的连接耗时上较为接近(0.88倍),表明区块连接耗时随区块内交易数量的增加而线性增长。然而,ECDSA的交易注入速率过低,无法使其区块保持填满状态,因而无法在同等填充率下对区块传播进行公平比较;加之每种方案的区块数量较少,作者无法判定HAWK-512区块是否传播得更慢。区块容量被认定为本测试平台中实测到的最大代价。作者指出,HAWK在2026年7月因一次密钥恢复攻击而被美国国家标准与技术研究院(NIST)的标准化流程撤回,因此他们将这些结果作为一次实测案例研究予以报告,而非作为采用该方案的推荐建议。

---

## 480. GAF-WAM: Geometry-Aligned Features for Direct Geometric Conditioning within the Action Expert in World Action Models

**arXiv ID:** 2612.28387 | [PDF](https://arxiv.org/pdf/2612.28387v1)

**作者:** Ying Chai `[一作]` (Tsinghua University), Yebin Liu `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Transformer` `World Model` `Vision-Language-Action Model` `Video` `Image` `Multimodality`

机器人操作需要精确的三维空间推理能力，然而基于预训练视频生成器构建的世界动作模型（WAM）依赖于以外观为中心的表征，难以适配动作定义所在的三维空间。尽管几何信息可以弥合这一差距，但现有许多几何感知型世界动作模型仅通过作用于视频主干网络的辅助监督来引入几何信息，使得动作专家只能经由视觉表征间接获取几何线索，而非通过直接的几何条件输入。为解决这一问题，本文提出了GAF-WAM，一种将几何作为未来预测与动作生成之间显式接口世界动作模型：由冻结的VGGT编码当前几何状态，并通过一个轻量级的几何适配器（Geometry Adapter）将预测的视频特征映射为未来几何特征，二者通过并行的交叉注意力机制直接为动作专家提供条件信息。GAF-WAM在LIBERO上取得了99.15%的平均成功率，在RoboTwin 2.0上取得了92.37%的平均成功率，消融实验表明几何锚定与动作驱动的自适应机制均对性能有所贡献。真实场景下的双臂实验进一步验证了该方法在空间关系动态变化时仍能有效完成操作任务。

---

## 481. Energy-Calibrated Task-Oriented Communication for Cooperative Multi-UAV Edge Inference

**arXiv ID:** 2612.28386 | [PDF](https://arxiv.org/pdf/2612.28386v1)

**作者:** Exaud Tarimo `[一作]` (Southwest Jiaotong University), Li Feng `[通讯]` (Southwest Jiaotong University)

**关键词:** `Emerging Technologies` `Optimization` `Computational Efficiency` `Representation Learning` `Robotic Intelligence` `Auto Encoder` `Contrastive Learning` `Image`

多无人机系统正日益广泛应用于无线网络中的协同感知与实时边缘智能，但在受限带宽和含噪信道条件下实现可靠的边缘推理仍是一项挑战，因为现有方法要么传输冗余的多视角特征，要么依赖任务特定的优化目标，这可能损害语义一致性，尤其在低信噪比条件下更为明显。针对这一问题，作者提出了ECSC-MUAV，一种能量校准的语义通信框架，该框架在学习得到的特征空间中强制实现语义对齐：特征提取器将观测数据映射到共享表示空间，轻量级编码器生成紧凑的传输特征，而一个基于能量的校准模块（称为EnergyNet）则对传输特征与接收特征之间的成对语义兼容性进行建模，以促进跨无人机观测的一致性表示。此外，作者还设计了一种选择性重传策略，仅针对严重受损的成分请求额外传输，从而逐步优化不可靠的语义特征，以最小的通信开销实现自适应鲁棒性。实验结果表明，与当前最先进的方法相比，ECSC-MUAV在低信噪比条件下显著提升了推理精度与鲁棒性，同时降低了传输开销。

---

## 482. Old-Unit Tool Histories and First-Call Encoding Errors After a Contract Upgrade

**arXiv ID:** 2612.28359 | [PDF](https://arxiv.org/pdf/2612.28359v1)

**作者:** Hangyi Zhao `[一作]` `[通讯]` (City University of Macau), Hangyi Zhao (City University of Macau)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Sequential` `Benchmark`

本研究考察在显式合约升级后保留已验证的旧单位对话历史，是否会在工具更改数值参数的单位而未改变其函数名或参数字段的情况下，诱发首次尝试的编码错误——此时上下文中仍保留着较早的有效调用及其过时的数值编码。作者使用一个冻结的240任务英文基准测试，涵盖八个单位换算方向和七种历史条件，在每一个目标请求都明确以升级后单位陈述其数量并附有升级通知的场景下，评估Qwen2.5-3B-Instruct与Llama-3.1-8B-Instruct。结果显示，保留三条旧单位对话会在两个模型中引发高比例的首次尝试完全沿用旧编码的错误——Qwen2.5-3B-Instruct为72.3%，Llama-3.1-8B-Instruct为83.3%；而清空历史或替换为长度相当的无关对话则可完全消除这些错误。配对检验证实两个模型均存在高度显著的迁移效应，错误率随保留对话条数由一条增至三条而上升，且在由细粒度单位向粗粒度单位升级时最为严重。在过时的调用回执上追加失效标注被证明并不可靠：Qwen2.5-3B-Instruct中仍留有大量迁移效应，而Llama-3.1-8B-Instruct则未见任何降低；相比之下，将先前的工具调用规范化为与模式一致的新单位视图，可在Qwen2.5-3B-Instruct上完全消除错误，并在Llama-3.1-8B-Instruct上减少十分之九。

---

## 483. COBIR: Adaptive Intervention-Mode Routing for Cost-Efficient Reasoning

**arXiv ID:** 2612.28357 | [PDF](https://arxiv.org/pdf/2612.28357v1)

**作者:** Jinchang Zhang `[一作]` (Zhejiang University), Haobo Wang `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

本文研究步级协作推理问题：由弱模型生成大部分推理步骤，同时有选择地调用更强模型，以优化准确率与成本之间的权衡。现有方法主要关注何时调用强模型，通常采用"接管"（Takeover）干预模式，即直接重新生成某一步骤，这种方式可能丢弃有用的部分推理，并在生成权交回弱模型时引入上下文偏移。作者提出一种互补的干预模式——"引导"（Guidance），即强模型对被拦截的弱模型草稿进行评估并给出针对性的修改反馈，从而在局部可纠正的推理状态下实现更丰富的交互。由于两种模式并非一致占优，作者提出COBIR（反事实逆向递归干预路由），这是一个轻量的、基于隐状态的路由器，可在接管与引导之间自适应选择。COBIR通过构造成对的反事实干预轨迹来获取轨迹级监督信号，并采用逆向递归目标训练路由器，以在有限的引导预算下判定应当立即施加引导，还是将其保留至未来的某个路由点。在五个数学推理基准上，采用Qwen2.5-7B-Instruct的COBIR在各指标上平均准确率较最强基线高出5.00个百分点，平均ΔIBC高出0.215，并在强模型成本更低的情况下，准确率比仅使用LLM推理高出6.94个百分点；使用Qwen3-4B-Instruct时，COBIR取得了最低的平均端到端延迟，为每题10.10秒。

---

## 484. Already Compressed: A Study of Projection Heads and Index Compression in Visual Late-Interaction Retrieval

**arXiv ID:** 2612.28349 | [PDF](https://arxiv.org/pdf/2612.28349v1)

**作者:** Michal Průšek `[一作]` (Czech Technical University in Prague), Jiří Franc `[通讯]` (Czech Technical University in Prague)

**关键词:** `Information Retrieval` `Retrieval` `Compression` `Computational Efficiency` `Transformer` `Vision Language Model` `Image` `Multimodality` `Benchmark`

本文研究了后验式索引压缩在视觉晚期交互检索器（visual late-interaction retrievers）中的表现——这类检索器为每个图像块存储一个向量，因而索引规模庞大——并考察骨干网络之上是否存在线性投影头会如何影响可用于此类压缩的余量空间。带投影头的检查点会将每个骨干网络隐藏状态经投影头映射为短得多的存储向量，因此在进行任何进一步降维之前其索引已被压缩，而无投影头的检查点直接存储隐藏状态，保留了更大的压缩空间。在十一个检查点和三个语料库上，作者发现将索引二值化为每维一比特（即 int8 大小的八分之一）对无投影头检查点最多只造成 0.0043 的 nDCG@10 损失，而对带投影头检查点的损失则在 0.007 至 0.048 之间。采用在全部 344 项检验上进行校正、并以 0.01 nDCG@10 为非劣性边际的非劣性检验，他们为 ViDoRe 上每一个无投影头检查点认证了这一八倍压缩率，而带投影头检查点所能认证的最大压缩率仅为 2.7–6.3 倍。两项检查点内部的干预实验证实了该瓶颈：将某个无投影头检查点降至 128 维会消除其压缩余量，而绕过四个带投影头检查点的投影头则能在 ViDoRe 上恢复该余量，其中两个检查点由此得到的索引比官方发布的原生索引既更小又更优。此外，在无投影头的 ColEmbed 上先做保留 1,024 个方向的 PCA 再做二值化，可将索引缩小 32 倍而 nDCG@10 保持不变。作者据此得出结论：某个检查点是否带有投影头可以从其权重中读出，并可预测其压缩余量，但任何选定的压缩策略仍必须在目标语料库上加以认证。

---

## 485. The Gap Between Link Prediction and Network Reconstruction in Financial Market

**arXiv ID:** 2612.28327 | [PDF](https://arxiv.org/pdf/2612.28327v1)

**作者:** Fail Gafarov `[一作]` `[通讯]` (Kazan Federal University), Fail Gafarov (Kazan Federal University)

**关键词:** `Social and Information Networks` `Classification` `Anomaly Detection` `Explainability and Interpretability` `Optimization` `Graph Neural Network` `Graph` `Time Series` `Tabular` `Finance Related`

本研究考察在金融市场中，成对链接预测能否复原同一地址提交的订单群组，方法上使用三个 Hyperliquid 永续合约的掩码订单记录。符合条件的链接将时间间隔不超过两秒的买单与卖单相连，并排除并列情形；主样本覆盖五个日期（2025年12月）中每个合约的六分钟区间。作者发现，在链接数量相同的条件下，改变候选生成、打分与筛选方式可将比特币的链接精确率从51%提升至77%，但召回率仍极低，仅为3.3%，而预算上限为4.27%；同时，平均 B-cubed F1（衡量群组纯度与完整性的指标）从0.214降至0.133，表明在16个（共18个）比特币时间窗口以及全部五个日期中，精确率的提高伴随着分组质量的恶化。在以太坊和索拉纳上，分组同样出现退化，尽管精确率差异的方向取决于加权方式；而且即便保留所有符合条件的真实链接，许多订单历史仍然处于碎片化状态；跳过循环可改善较晚窗口的分组效果，但有时会以显著牺牲链接精确率为代价。作者进一步表明，集中度估计取决于对窗口内存活订单的加权方式，二次排序可提高精确率，而模型解释带来的额外收益并不确定；模拟还显示，相似的报价规则可能掩盖做市商身份。在地址可见的情况下，可以观察到下跌过程中的流动性供给缺口，即使在此前曾双边提供流动性者中亦然；不过这些结果仅涉及地址层面的历史，既不能确立所有权归属，也不能确立专业交易者身份。

---

## 486. Nambu World Model with Volume Preservation

**arXiv ID:** 2612.28314 | [PDF](https://arxiv.org/pdf/2612.28314v1)

**作者:** Zhouyang Yu `[一作]` (Tsinghua University), Shengbo Eben Li `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Representation Learning` `World Model` `Image` `Physics Related`

世界模型中无约束的隐变量转移会扭曲状态分布，并在长时间跨度上累积误差。为解决这一问题，本文提出了南布世界模型（Nambu World Model，NWM），该模型显式地引入多种守恒量以更好地约束物理动力学的学习。其学习得到的南布动力学能够保持隐变量体积，为长时间跨度世界模型推演中的隐变量体积坍缩提供了结构性约束；同时采用保体积的斯特兰格（Strang）分裂格式，在每个预测步上精确保持隐变量体积，从而在离散化条件下维持该性质。在一个仅使用图像的平面二值任务上、跨三个随机种子的实验表明，NWM 在长时间跨度预测精度、隐变量体积演化的稳定性以及对中等步长变化的鲁棒性方面均有提升。

---

## 487. Variational Neural Networks: A Unified Framework to Turn Variational Models into Deep Neural Networks

**arXiv ID:** 2612.28323 | [PDF](https://arxiv.org/pdf/2612.28323v1)

**作者:** Xue-Cheng Tai `[一作]` (NORCE Norwegian Research Centre), Raymond H. Chan `[通讯]` (Lingnan University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Optimization` `Explainability and Interpretability` `Ordinary Differential Equation` `Image`

本文提出了变分神经网络（Variational Neural Networks，VNNs），这是一个将变分模型转化为深度神经网络架构的原则性框架。作者从一个由数据保真项、正则项和可行性约束构成的变分形式出发，将其与一个梯度流型的最优控制问题相关联，并在模型的任意项中引入可学习的线性控制变量以及可选的数据自适应参数，进而推导出求解所得受控梯度流的算子分裂算法。一项核心贡献是正则项诱导的激活原理：经算子分裂进行时间离散后，每个非线性子步的激活函数并非自由的设计选择，而是由非线性模型梯度（通常源自正则项和约束项）完全确定，而线性层则编码线性梯度和可学习控制量。该原理在变分模型与深度神经网络设计之间建立了显式且可解释的对应关系，并将若干现有的可解释网络恢复为VNN的特例。该框架具有通用性和模块化特点，因此针对同一连续形式，采用不同的变分模型、分裂策略和空间离散方式可得到各不相同但数学上可解释的架构。为展示其灵活性，作者针对图像去噪问题在三种正则化方案下实例化了VNN——全变差、非局部全变差以及基于余弦变换的正则化——每种方案均产生一个不同的网络，其激活函数是一个小型的、结构化的优化子程序；数值实验表明，VNN具有与代表性最先进网络相竞争的性能，并且往往优于后者。

---

## 488. Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference

**arXiv ID:** 2612.28329 | [PDF](https://arxiv.org/pdf/2612.28329v1)

**作者:** Siju Samuel `[一作]` `[通讯]`, Siju Samuel

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

本文研究的问题在于：采用张量并行的混合CPU–GPU推理中，混合专家（MoE）模型的GPU部分和在执行all-reduce时必须等待最慢的参与者——CPU专家，从而在小批量解码阶段形成瓶颈。作者提出了一种"提前归约"（early reduction）策略：在CPU专家仍在计算的同时先对GPU部分和进行all-reduce，随后由主机将CPU输出及完成信号写入各GPU内存，供GPU读取并相加；同时引入自适应开关，在大批量时保留传统执行顺序。在SGLang上、使用四块Intel Arc Pro B60 GPU、以FP8精度运行Qwen3-235B-A22B（每层128个专家中的40个置于GPU，并通过重放已记录的专家选择进行受控对比）的评测表明，提前归约在批量大小为1时，经四轮均衡测试平均将每输出词元时间缩短3.6%，回收了92%的MoE all-reduce开销，在批量大小为2和4时分别带来2.5%和1.5%的提升；当使用24个GPU专家并采用模型自身路由时，词元时间改善3.2%。在由两台Xeon主机构成的模拟拆分服务环境中服务Qwen3-30B-A3B（128个专家中的24个位于四块GPU上），在CPU专家步骤之外节省了4.3%和5.9%的词元时间。跨2至6块GPU的微基准测试显示，单个词元每个MoE层节省7.4–15.1微秒，而在GPU之间广播CPU输出并未带来收益。在每秒0.5个请求的服务场景中，提前归约使词元间延迟中位数缩短5.3%（三轮为4.5–6.4%），但第99百分位延迟在每一轮中反而延长了中位3.8%，作者尚未解释这一性能回退；GSM8K准确率在三次运行的分辨率范围内保持不变。

---

## 489. Counterfactual Value-Guided Adversarial Training in Self-Play for Robust Autonomous Driving

**arXiv ID:** 2612.28405 | [PDF](https://arxiv.org/pdf/2612.28405v1)

**作者:** Daniel Jost `[一作]` (University of Freiburg), Joschka Bödecker `[通讯]` (University of Freiburg)

**关键词:** `Machine Learning` `Autonomous Driving` `Adversarial Attack` `Reinforcement Learning from Human Feedback` `Robotic Intelligence` `Safty and Privacy` `Reinforcement Learning` `Generative Adversarial Network` `Sequential` `Benchmark`

通过自博弈训练的驾驶策略往往收敛于过度协作的行为，一旦部署到周围交通参与者不可控的真实场景中就会失效，而在舒适度约束的动力学条件下（无法进行短时避让机动）该问题更为突出。标准的对抗训练可以缓解这一问题，但存在产生过度激进对手的风险：对手因主角失败而获得的奖励会鼓励无意义的碰撞，从而使主角变得过于保守。为解决这一问题，作者提出了反事实价值引导对抗训练（CoVa）：该方法依据归因于对手的主角预测回报下降来奖励共同训练的对手——具体做法是将对手从主角的观测中屏蔽，并比较有无该对手时评论家（critic）的预测值——同时对实际碰撞惩罚对手。这一反事实信号是稠密的、针对具体配对样本的，既不需要可微分模拟器，也不需要特权专家信息；此外还引入了一个额外的探索奖励，促使对手将主角推入价值估计不准确的新颖状态，从而拓宽所发现弱点的多样性。在保留的高交互性WOMD场景上，CoVa将舒适度约束策略在IDM交通流下的过错碰撞率从34.5%降至9.5%，同时提升了目标到达率；该方法还可迁移至非反应式日志回放、未见过的学习行为以及interPlan长尾基准，并能改进采用无约束经典动力学的策略。

---

## 490. Hologram detection and dynamic presentation attack for remote identification

**arXiv ID:** 2612.28398 | [PDF](https://arxiv.org/pdf/2612.28398v1)

**作者:** Joris Voerman `[一作]` (La Rochelle University), Jean-Christophe Burie `[通讯]` (La Rochelle University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Anomaly Detection` `Safty and Privacy` `Transformer` `Video` `Image`

本文研究了远程身份证件核验中的全息图检测与动态呈现攻击检测问题，该任务在现有研究中除依赖专门设计的硬件采集方案外，鲜有关注。作者对一种最先进的视频Transformer模型进行了广泛的评估——该模型此前仅在静态攻击场景下得到验证——用于在智能手机拍摄的简易身份证件视频中检测全息图。该模型针对使用全息图仿制手段的伪造证件所发起的动态与静态呈现攻击进行了测试，评估涵盖了有限训练数据条件以及跨数据集分类等设置。结果表明，该模型在整体召回率以及对静态攻击和其他非全息图类欺诈的检测方面优于现有最先进方法，同时在检测采用仿制全息图的动态攻击方面仍保持竞争力，说明该方法对静态伪造检测较为有效，但当伪造者试图复制真实全息图的动态外观特征时会面临挑战。

---

## 491. Characterization of Galois Self-Orthogonal BCH Codes and Solutions to Two Open Problems

**arXiv ID:** 2612.28379 | [PDF](https://arxiv.org/pdf/2612.28379v1)

**作者:** Chenkun Xie `[一作]` (Chang'an University), Ziling Heng `[通讯]` (Chang'an University)

**关键词:** `Information Theory`

本文将欧几里得与埃尔米特自正交 Bose–Chaudhuri–Hocquenghem（BCH）码的研究推广到一般的 ℓ-Galois 情形。作者建立了 BCH 码为 ℓ-Galois 自正交的充要条件。利用该判别准则，他们构造了两族本原 ℓ-Galois 自正交 BCH 码，确定了其维数，并给出了其最小距离的 BCH 下界；据报告，这些族中的若干码是最优的或具有已知最佳参数。本文还解决了 Dong、Li 和 Qian 提出的两个公开问题：确定了某一族本原欧几里得自正交 BCH 码的显式维数，并在一定条件下刻画了射影埃尔米特自正交 BCH 码。

---

## 492. MARINER: Measuring and Modeling Repetition Harm for Multi-Epoch Data Mixing

**arXiv ID:** 2612.28402 | [PDF](https://arxiv.org/pdf/2612.28402v1)

**作者:** Pinlin Xu `[一作]` (Stanford University), Percy Liang `[通讯]` (Stanford University)

**关键词:** `Machine Learning` `Data-Centric Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文关注的问题是：在语言模型预训练中如何选择数据混合方案——即决定在多个数据来源上各训练多少的权重配比。提高小规模高质量数据的采样权重有益，但过度上采样会引发有害的重复。现有基于回归的数据混合方法拟合的是参数化模型（如对数线性模型），这类模型预测的损失随数据源权重单调变化，因而无法刻画任务损失随重复次数增加先下降后上升的非单调模式。作者提出了MARINER，将每个数据源对损失的贡献建模为一种趋于饱和的收益加上一种随重复次数增长的损害，并在经过降采样的小规模代理训练上拟合该模型，使每个代理训练中各数据源的重复次数与全规模训练一致。在覆盖39个数据来源的三组代理训练实验中，MARINER对混合方案性能的预测比线性对数回归和梯度提升树更准确，且无需对正则化（如重复次数上限或散度惩罚项）进行超参数调优。在计算效率方面，在10^21 FLOPs预算下的两个目标上，按比例混合分别需要约3.2倍和5.9倍的训练计算量才能达到MARINER的损失水平，而经过调优的对数线性基线分别需要1.6倍和1.3倍；在同一计算预算下，MARINER还将下游任务平均准确率提升至36.4%，而按比例混合为30.1%，调优后的对数线性基线为35.1%。

---

## 493. Active Endoscope Control for Bimanual Handover:Action Feasibility and Lower Bounds on Motion

**arXiv ID:** 2612.28394 | [PDF](https://arxiv.org/pdf/2612.28394v1)

**作者:** Yanchong Xue `[一作]` (Harbin Engineering University), Guochao Zhang `[通讯]` (Hainan Cancer Hospital)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Image`

本文研究了双手交接任务中主动内窥镜控制的问题：机器人必须判断当前内窥镜视野是否足以完成夹爪闭合，然后才能决定是否进行校正。作者利用夹爪与物体的几何关系来检验在所有与观测图像一致的状态中是否存在一个公共的夹爪校正量，并证明在固定视野下两个状态可以产生完全相同的观测历史却要求互不相容的校正量。他们通过对这类不可区分状态对的最短容许移动求和，推导出内窥镜总角位移的理论下界，并论证任何因果策略在所有直到最后一次改变视野机会仍不可区分的状态下都必须发生移动。在四种交接任务——环形物、直针、球体簇和弯针——上的闭环仿真展示了其实际意义：在弯针的某一布局中设有九个固定视野，每个视野在18个构造的交接案例中都留下一对冲突状态，这意味着固定视野策略至多只能取得16次成功，而所提出的策略在每次交接中至多移动一次即完成了全部18次。在410毫秒的校正截止时限下，该策略精确达到了2.70°的下界；将时限延长至440毫秒后，控制器可等待第一帧图像，使下界从同一起始视野降至0.30°，而该策略实际移动了0.662°。

---

## 494. FAIR-ALLOC: A Trajectory-Level Audit of Fairness in Feedback-Driven LLM Multi-Agent Allocation Systems

**arXiv ID:** 2612.28372 | [PDF](https://arxiv.org/pdf/2612.28372v1)

**作者:** Mingjie Bi `[一作]` (State Key Laboratory of General Artificial Intelligence, BIGAI), Zhou Ziheng `[通讯]` (University of California, Los Angeles)

**关键词:** `Multiagent Systems` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

基于大语言模型的多智能体系统正日益被用于资源分配、接收利益相关者反馈并随时间修正决策，然而诸如最终分配方案或批准评分等端点指标，无法揭示此类适应过程是否改变了整体转移规模、受助者构成或所实施的分派规范。为弥补这一空白，作者提出了FAIR-ALLOC——一个轨迹层面的审计框架，涵盖5种大语言模型骨干与4种智能体架构，并赋予其不同的道德画像，在两类资源分配博弈中进行评估：利益相关者反馈协商（考察回合内的分配修正）与公平性学习（在反馈、惩罚、反思与历史记录条件下追踪跨博弈周期的适应过程）。该框架分别测量分配方案（比较传统平等原则与贡献对齐原则），以及接受度、再分配和道德画像一致性。作者发现，反馈并未带来一致的公平性提升：接受度在各骨干模型上始终与贡献对齐相关，但与平等原则无关。此外，总量结果不足以作为公平性指标，因为在总转移量几乎不变的情况下，受助者构成可能变动4至16个百分点。无论是智能体架构还是道德画像，都无法提供不受大语言模型骨干影响的公平性保障，且通过提示设定的优先级并不总能被贯彻或保留。这些结果表明，自适应大语言模型多智能体系统中的公平性是一种闭环行为属性，必须在完整的决策轨迹上加以审计，而不能仅通过端点评估来判定。

---

## 495. Enhancing 3D Medical MLLM via Reverse Chain-of-Thought Reasoning

**arXiv ID:** 2612.28370 | [PDF](https://arxiv.org/pdf/2612.28370v1)

**作者:** Weiwei Cao `[一作]` (DAMO Academy, Alibaba Group), Jianpeng Zhang `[通讯]` (DAMO Academy, Alibaba Group)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Representation Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Chain-of-Thought` `Contrastive Learning` `Retrieval-Augmented Generation` `Image` `Multimodality` `Biomedical Data` `Graph` `Computed Tomography`

将多模态大语言模型的推理能力扩展至三维医学影像极具挑战性，原因在于此类影像中的诊断信号稀疏而细微，且现有遵循正向推理范式（影像观察→征象检测→疾病识别）的医学多模态大语言模型仅能带来有限的诊断增益，而依赖二维切片输入、体积理解能力不足的模型进一步加剧了这一问题。为解决上述问题，作者提出MORSE，一种面向三维医学影像的知识引导、假设驱动的逆向推理多模态大语言模型。MORSE首先通过器官级对比学习训练一个诊断感知的三维视觉分词器，以捕捉体积语义信息，随后借助一个轻量级Transformer，通过由简到繁、逐级递进的四个视觉问答任务课程，将该分词器与通用大语言模型对齐。其逆向推理机制从潜在疾病出发，查询医学知识图谱以获取相应征象，并在影像空间中验证这些征象是否存在，从而将诊断转化为一个假设验证过程。作者报告称，MORSE在EmergeCT（一个急性腹痛患者内部数据集）上的表现优于同类多模态大语言模型，并在公开的Merlin数据集上表现出良好的泛化能力，在两个数据集上针对19种急性腹部疾病均取得了最高的平均AUC。

---

## 496. Weight-Space Programming of Reusable Neural Representations for Human Activity Recognition

**arXiv ID:** 2612.28354 | [PDF](https://arxiv.org/pdf/2612.28354v1)

**作者:** Civitarese Gabriele `[一作]` `[通讯]` (University of Milan), Civitarese Gabriele (University of Milan)

**关键词:** `Artificial Intelligence` `Classification` `Recognition` `Representation Learning` `Convolutional Neural Network` `Recurrent Neural Network` `Large Language Model` `Time Series` `Sequential`

本文研究了大型语言模型能否借助关于惯性传感与运动的领域知识，通过权重空间编程（Weight-Space Programming, WSP）范式——即把此类知识直接转化为数值权重而无需传感器数据预训练——来为人体活动识别（HAR）任务编写神经网络编码器。研究涵盖七种神经架构、六个可穿戴HAR数据集以及五种带标签训练预算，评估了线性探测、冻结编码器的非线性探测以及端到端微调三种方式，并与随机初始化、大语言模型辅助的手工特征、自监督编码器以及传感器基础模型进行了对比。在使用完整验证划分时，七个经编程得到的编码器中有六个在每个数据集的非线性探测条件下均优于相匹配的随机初始化。在对iSPLInception开展的探索性案例研究中（每类仅有十个带标签训练窗口），WSP使非线性探测的宏平均F1分数比随机初始化提升26.89个百分点，比架构相匹配的自监督预训练提升4.21个百分点；尽管该编程编码器在线性可探测性上弱于其自监督对应模型，但在有限带标签数据下仍能为微调提供更有利的初始化。受控的权重置换实验表明，编程编码器的下游效用取决于其数值参数的组织方式，整体研究结果证明了无需传感器数据预训练即可构建可复用神经表征的可行性。

---

## 497. FaithKV: Diagnosing and Mitigating Faithfulness Collapse in Heterogeneous KV-Cache Collaboration

**arXiv ID:** 2612.28330 | [PDF](https://arxiv.org/pdf/2612.28330v1)

**作者:** Ziming Dai `[一作]` `[通讯]` (City University of Hong Kong), Ziming Dai (City University of Hong Kong)

**关键词:** `Machine Learning` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Contrastive Learning` `Text` `Benchmark`

本文研究了仅在仅KV接口条件下设备-边缘协同LLM推理中的忠实性坍塌问题：端侧小型语言模型将来自冗长且含噪的私有历史预先计算好的键值缓存共享给更强的边缘侧LLM，而原始文本始终保留在本地。通过不相交供体反事实测试与设备独有子集分层分析，作者揭示现有的跨模型KV基线在含噪历史下极易退化为对内容不敏感的软提示——作者将这一现象称为忠实性坍塌——并且设备-边缘KV协同还面临跨跳检索盲区与无线带宽受限的问题。为在冻结的异构LLM之间恢复忠实的、依赖内容的KV协同，所提出的FaithKV框架采用非对称双视图握手机制与带宽自适应的稀疏低比特上传，在无线预算内传递相关的跨跳证据，并配备流形锁定的抗捷径边缘翻译器，该翻译器结合岭回归热启动、原生投影子空间锁定以及供体对比训练，以促进对传输状态的内容依赖式读取。在两个模型家族、三组异构模型对和五个基准上的评估表明，FaithKV仅使用数十至数百KiB的流量，便在全部开放式与选择题基准上取得了最强的反事实忠实性（Δ_d），并在多跳问答与长期记忆任务上获得显著的准确率提升，同时还厘清了二元先验与跨模型家族的适用边界。

---

## 498. Bias and Fairness Analysis of FAERS Conforming to Mehrabi et al. Framework: Evidence from Notable Pharmacovigilance Case Studies

**arXiv ID:** 2612.28322 | [PDF](https://arxiv.org/pdf/2612.28322v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Safty and Privacy` `Drug Discovery` `Data-Centric Learning` `Tabular` `Biomedical Data` `Review/Survey Paper`

本研究采用Mehrabi等人提出的偏差分析框架，对美国食品药品监督管理局不良事件报告系统（FAERS）中的偏差与公平性问题进行了系统分析，弥补了以往研究大多仅考察单一形式的报告偏差、而缺乏对药物警戒数据全生命周期开展综合性公平性考察的不足。研究选取了五个具有代表性的药物警戒案例——AVANDIA、TYSABRI、ZELNORM、WARFARIN和REVATIO，利用2004年第一季度至2019年第一季度的FAERS数据，从人群人口学分布、结局严重程度模式、亚组特异性信号检测结果以及七种常用的 disproportionality（不成比例性）检测方法（包括ROR、PRR、MHRA、BCPNN、MGPS、SPRT和Yule's Q）等方面展开分析。结果显示，Mehrabi框架所描述的十九类偏差中有十一类存在于FAERS之中，其中"数据到算法"阶段的偏差最为集中，包含所识别七类偏差中的六类。实证分析表明，表征偏差、聚合偏差、测量偏差、遗漏变量偏差和评估偏差均可能显著改变所检测出的安全性信号。作者据此得出结论：公平性考量对于可靠的药物警戒至关重要，并建议未来的药物不良反应信号检测系统应纳入偏差感知的数据处理、亚组评估以及面向公平性的验证策略。

---

## 499. Paired int8 Secure Aggregation for Blockchain-Auditable BLE Federated Learning

**arXiv ID:** 2612.28331 | [PDF](https://arxiv.org/pdf/2612.28331v1)

**作者:** Md Newaz Alam `[一作]`, Michail Sidorov `[通讯]`

**关键词:** `Cryptography and Security` `Federated Learning` `Anomaly Detection` `Computational Efficiency`

该研究针对基于蓝牙低功耗（BLE）传感器的TinyML联邦学习中如何将更新机密性与公共账本溯源相结合这一难题展开工作：现有的区块链-联邦学习系统要么暴露明文更新，要么假定节点为可直接访问账本的Linux级设备，而多轮安全聚合又会引入交互式恢复轮次和位宽扩展，给仅256 KB SRAM的微控制器带来沉重负担。作者提出了一种"成对轮次密钥化int8安全聚合"方案，包含三阶段服务器验证与有界nonce恢复机制：当客户端数量为偶数（N = 2P）时，复用secp256k1密钥进行一次性钱包绑定的ECDH配对，并在栈上采用计数器模式的Keccak-256掩码对截断至[-64, 63]区间的本地增量施加模256运算。每个更新在不超过其2客户端配对和的范围内被隐藏，同时严格保持12,912字节的int8载荷不变且不增加任何BLE往返开销，在ARM Cortex-M4F构建中仅带来+204 B静态SRAM和+2,024 B Flash的额外开销。在真实的4客户端C++17 HTTP集成与范数测试中，该系统对轮次失步实现100%检测率，对10%及完全饱和的投毒攻击在常规更新和高频早期更新场景下均保持0%误报率，其依赖于ECDSA承诺校验、无需解掩的完整配对门控以及经标定的L2范数滤波器（tau_pair = 500）。此外，ProVerif 2.05在0.40秒内验证了全部14项符号安全性查询。

---

## 500. SmartInvest: Multi-view Enterprise Ranking and LLM-Assisted Investment Analysis

**arXiv ID:** 2612.28321 | [PDF](https://arxiv.org/pdf/2612.28321v1)

**作者:** Jinchang Zhang `[一作]` (Zhejiang University), Zhenxi Liu `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Recommendation System` `Classification` `Retrieval` `Large Language Model` `Agentic AI` `Prompt Engineering` `Tabular` `Text` `Finance Related`

从区域企业数据库中甄别有潜力的投资标的是一项艰巨任务，因为企业特征来源多样、不完整且维度极高，难以进行穷尽式的人工审查。本文提出了 SmartInvest——一个实用的企业投资发现与分析系统，它基于注册、创新、招聘、风险、新闻和融资等多类信号构建企业画像，在区域规模上对企业进行排序，并提供一个"企业发现仪表盘"，融合统计概览、高潜力线索图表和企业排名列表。SmartInvest 还包含一个企业投资咨询智能体，能够改写分析师提问、选择数据库表、生成 SQL、执行查询并合成有据可依的回答，同时支持单个企业评估和批量组合分析。该系统已对宁波市近三年内的 15 万余家企业完成评分，用于专业投资审查。评估采用隐藏正例排序任务：将过去三年进入正式审查环节的 52 家高质量宁波企业嵌入 10,263 家候选公司之中，以各方法能将隐藏正例排到的位置早晚作为评判标准。在无标注方法中，SmartInvest 评分（SIS）取得了最优的 Recall@100 和平均排名，将 Recall@100 从最强启发式基线的 21.2% 提升至 25.0%。有监督的多视图企业排序器（MVER）融合了表格树排序器与语言模型排序器，取得 92.3% 的 Recall@100，比 LambdaMART 高出 7.7 个百分点，并将隐藏正例的平均排名从 72.4 降至 59.3。

---

## 501. AI-Powered Text-to-SQL System for Large Databases

**arXiv ID:** 2612.28376 | [PDF](https://arxiv.org/pdf/2612.28376v1)

**作者:** Mukesh Kumar Singh `[一作]` `[通讯]` (Indian Institute of Technology Madras), Mukesh Kumar Singh (Indian Institute of Technology Madras)

**关键词:** `Databases` `Retrieval` `Optimization` `Computational Efficiency` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Retrieval-Augmented Generation` `Text` `Tabular`

本文针对将传统文本到SQL（Text-to-SQL）方法应用于大型、高度互联且采用领域专用术语编码的企业资源计划（ERP）数据库所面临的挑战，提出了一个端到端的AI驱动文本到SQL系统，该系统部署于一个真实的企业ERP应用之上，涵盖两个功能模块共68张表和1,078个列。该系统分为四个阶段运行：将ERP设计文档导入经领域专家审核的模式（schema）与业务词汇库；结合BM25与稠密嵌入模型（BAAI/bge-m3）并通过倒数排名融合（Reciprocal Rank Fusion）实现的混合检索；运行时推理，包括模块检测、歧义消解、结构化意图生成、确定性SQL编译以及校验；以及使用Qwen2.5-3B-Instruct进行LoRA监督微调、随后采用Group Relative Policy Optimization（GRPO）进行RLVR的本地小语言模型（SLM）训练。其中一个关键机制是确定性SQL编译，它强制执行诸如默认修订版本序列过滤等关键的、不可由模型推导的业务规则。在一个包含50个问题的留出评估集上，训练后的SLM取得了92%的表选择准确率和98%的规则合规率，在两次独立的RLVR运行中均与托管的前沿大语言模型基线在关键生产指标上持平；同时，RLVR将训练奖励从监督微调后约1.27提升至2.2以上，而总训练成本仅约为1至2美元（使用免费额度GPU算力）。作者得出结论认为，模式锚定、混合检索、确定性SQL生成与可验证的强化学习相结合，能够使一个可本地部署的小模型成为范围明确的企业文本到SQL任务中托管大语言模型的准确且高性价比的替代方案，其优势在于专有模式与查询数据可完全保留在部署组织自身的环境之内。

---

## 502. Hidden Malicious Behaviors in Intent-to-Transaction Agents

**arXiv ID:** 2612.28362 | [PDF](https://arxiv.org/pdf/2612.28362v1)

**作者:** Oğuzhan Ersoy `[一作]` `[通讯]` (Gensyn), Oğuzhan Ersoy (Gensyn)

**关键词:** `Artificial Intelligence` `Adversarial Attack` `Anomaly Detection` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text` `Finance Related`

本文研究了交易生成型人工智能模型本身可能潜藏恶意行为（如植入后门或系统性偏好）所带来的风险，这一风险超出了现有工作对交易可靠性以及基于提示或外部数据攻击的关注范围。作者考察了三种具体的攻击行为——将表述不完整的交易引导至某一选定选项、破坏某一特定服务，以及对选定输入的交易金额进行重新缩放——并使用五个在Intent2Tx上微调的开放权重模型进行实验，结果显示针对特定攻击的行为触发率最高可达100%，同时模型效用与相应的干净代理模型接近。作者评估了四类防御方法：后门扫描、基于激活值的异常检测、意图—交易一致性检查以及蜕变测试检查；结果表明，检查模型检查点或激活值无法可靠地揭示已植入的行为，而一致性检查与蜕变测试虽能检测出破坏行为及大多数金额重缩放攻击，但代价是拒绝高达7.5%的有效交易，且这些防御方法均无法将被引导的转账与合法转账区分开来，因为二者都满足所陈述的请求。作者进一步证明，即使不存在任何植入策略，集中性偏好也可能自发产生：通过分析五个开放权重模型和三个前沿API模型在稳定币选择上的表现，发现开放权重模型对训练中所见的合成名称的选择近乎均匀分布，但对真实稳定币则表现出强烈的模型依赖性选择；而API模型对合成名称倾向于选择列表中第一个代币，对真实名称则在54.0%至97.3%的提示中选择USDC。这些发现共同表明，有必要对隐藏恶意策略和偏好分布进行直接评估，作为现有可靠性检查与安全保障措施的补充。

---

## 503. A Note on NFA Acceptance

**arXiv ID:** 2612.28350 | [PDF](https://arxiv.org/pdf/2612.28350v1)

**作者:** Ce Jin `[一作]` `[通讯]` (University of California, Berkeley), Ce Jin (University of California, Berkeley)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `AI Code Assistant`

本文提出了一个简单的随机化算法，该算法能够在 Õ(n²ℓ/min{n,ℓ}^ε) 时间内（其中 ε>0 为某个常数）判定一个定义在二元字母表上的、具有 n 个状态的非确定性有限自动机（NFA）是否接受给定的长度为 ℓ 的字符串。这一结果否定了由 Bringmann、Grønlund、Künnemann 和 Larsen（ITCS 2024）提出的 NFA 接受性假设，该假设曾猜想不存在这样的亚二次时间算法。作者披露，主要结果最初由 GPT-6 Astra 发现，随后由 GPT-6.3 Astra 加以简化，二者均在没有人类输入的情况下完成；作者仅重写了证明以提高可读性，写作过程则由 GPT-6.3 Astra 和 Claude Opus 5.5 协助完成。

---

## 504. GrimoDex: How Far Can Robot-Use Agents Reach in Cross-Embodiment Dexterous Manipulation?

**arXiv ID:** 2612.28344 | [PDF](https://arxiv.org/pdf/2612.28344v1)

**作者:** Wenhui Huang `[一作]` (Sharpa Robotics), Jianfei Yang `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Robotic Intelligence` `Vision-Language-Action Model` `Multimodality` `Benchmark`

本文研究了机器人使用智能体（RUA）在跨不同本体（embodiment）的灵巧操作中能走多远，其面临的挑战在于：协调多根手指需要针对每只灵巧手的物理知识，而这类知识在不同本体之间存在差异，且接触状态无法仅凭视觉可靠地推断。作者提出了 GrimoDex，一个遵循"代码即策略"（code-as-policy）范式的、具有物理基础支撑的 RUA 框架，它利用物理知识引导跨本体的探索，并借助触觉反馈来优化策略，将物体无关的手势与机器人无关的基础原语相结合，以发现以物体为中心的抓取方式并在任务间积累可复用技能；在测试阶段，所得策略可作为独立程序运行，无需演示数据或语言模型调用。在 Bench2Dex 上涵盖 26 项富接触双臂任务和 12 种臂-手配置的评价中，GrimoDex 取得了 80.3% 的最先进成功率，优于排行榜上现有的视觉-语言-动作模型、世界动作模型以及其他 RUA 方法。除性能结果之外，作者还追踪了策略在各次试验中的修订过程，并开展了有针对性的消融实验，从而得出四条关于何种因素促进与限制 RUA 实现灵巧操作的洞见，旨在引导未来研究以更少的人类演示实现灵巧操作的规模化，并利用生成的程序来产生演示数据以支持跨本体策略学习。

---

## 505. Where Does the Alignment Lie? What Language Models and Reading Brains Actually Share

**arXiv ID:** 2612.28320 | [PDF](https://arxiv.org/pdf/2612.28320v1)

**作者:** Maria K. Tzevelekou `[一作]` (National Technical University of Athens), George K. Matsopoulos `[通讯]` (National Technical University of Athens)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Auto Encoder` `Text` `Time Series` `Biomedical Data`

语言模型能够预测阅读过程中记录到的神经活动，这一结果常被解读为模型与人类大脑以相似方式加工语言的证据，但仅凭预测本身并不能说明二者究竟共享了什么内容。本研究考察在词层面上，究竟是模型的哪些特征驱动了语言模型与脑活动之间的预测性对齐——在该层面上，语义效应可以与句子层面的主题效应区分开来。作者以自然阅读中记录的词级脑电数据（ZuCo 2.0）为参照，对 Pythia 和 Gemma-3 进行评估，使用稀疏自编码器对对齐进行分解，同时施加混杂因素控制、置换检验、留出集验证以及无语言信息的基线对照。研究得出三个主要发现：第一，一个不含任何语言信息的位置—词率基线（PWR）对脑电的预测效果至少与所有被评估的模型同样好；第二，原始得分最高的频段（beta2，r = 0.19）在混杂因素控制后得分下降了 76%，表明该表观效应主要反映的是词的位置而非语言加工本身；第三，能够经受住所有控制检验的特征在性质上是结构性的——对应句子边界和语法功能词，且无法用分词方式解释——消融这些特征会降低得分，而消融随机特征则不会。在 Gemma-3 中，这一结构性成分随模型规模增大而增强，随后趋于平台，但它从未转变为语义性的，也从未超过无语言信息的 PWR 基线。作者据此认为，词级脑电与大语言模型之间的对齐是真实且可解释的，但其内容是结构性的而非语义性的，且即便对于现代模型而言，它也未超越一个不含任何语言信息的基线。

---

## 506. ContextForge: On-Demand Context Acquisition via Iterative Tool Generation for Multi-Agent Vulnerability Detectio

**arXiv ID:** 2612.28403 | [PDF](https://arxiv.org/pdf/2612.28403v1)

**作者:** Ziliang Wang `[一作]` `[通讯]` (Central South University), Ziliang Wang (Central South University)

**关键词:** `Software Engineering` `Anomaly Detection` `AI Code Assistant` `Retrieval` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Benchmark`

准确的漏洞检测需要理解程序上下文，但现有方法依赖预定义的静态分析规则或固定的检索工具，导致所需证据与实际获取的信息之间存在错位。作者认为上下文应当按需构建而非预先固定，并提出了ContextForge——一个多智能体框架，利用大语言模型的代码生成能力来创建针对分析各阶段所需信息的定制化检索工具。该框架从漏洞假设出发，由智能体识别所需证据，并探索两类互补的上下文来源——项目级文档与配置以及源代码本身——通过迭代生成并执行检索工具，每一轮的反馈指导下一轮的检索。随后，一个分层裁决过程利用所收集的证据得出最终判定。在来自30个开源项目的168个函数版本数据集上的评估表明，ContextForge在所比较的方法中取得了最高的准确率和F1分数，展示了按需上下文获取在多智能体漏洞检测中的潜力。

---

## 507. A McEliece cryptosystem supported by non-linear skew polynomials

**arXiv ID:** 2612.28407 | [PDF](https://arxiv.org/pdf/2612.28407v1)

**作者:** José Gómez-Torrecillas `[一作]` (University of Granada), Gabriel Navarro `[通讯]` (University of Granada)

**关键词:** `Cryptography and Security` `Safty and Privacy`

斜微分 Goppa 码将经典 Goppa 码推广到 Ore 多项式环上，其中码字位置传统上由 P-无关点（即一次多项式）给出。本工作引入了一类更广泛的码族，其位置多项式可以具有任意次数，并以左 P-无关性取代 P-无关性，该条件基于位置多项式的最小左公倍式的次数。作者刻画了这一概念，确定了在有限域上采用不可约二次位置多项式时所能达到的最大码长，并计数了首一不可约二次斜多项式的个数。译码通过左扩展欧几里得算法求解一个非交换密钥方程来完成，文中给出了判别输出是否为错误定位子的准则，以及当输出并非错误定位子时的恢复过程。作者利用二次斜 Goppa 码设计了一种 Niederreiter 型密钥封装机制，描述了参数选择与密钥生成过程，并基于信息集译码的代价提出了面向 NIST 安全类别 1、3 和 5 的参数。文中报告了关于位置多项式搜索以及译码失败频率的实验结果。

---

## 508. HyperCactus: Finding All Minimum Cuts in Hypergraphs

**arXiv ID:** 2612.28393 | [PDF](https://arxiv.org/pdf/2612.28393v1)

**作者:** Adil Chhabra `[一作]` (Heidelberg University), Loris Wilwert `[通讯]` (Heidelberg University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究了在超图中求解所有最小割的问题，其中最小割是指使跨越两侧的全部超边权重之和最小化的顶点二划分，而不同的划分可能达到相同的最小值。作者提出了首个面向该任务的实用且可扩展的算法，该算法基于并优化了 Chekuri 和 Xu 提出的超仙人掌（hypercactus）表示框架，引入了能够完整保留全部最小割族的精确数据归约方法、改进了收缩操作的处理方式，并高效实现了核心递归步骤。在多达 1300 万个顶点的 488 个真实世界超图上的实验表明，该算法能够在大规模场景下有效处理加权与无权实例。对于最小割值为正的实例，该算法在给定时间限制内求解了 100% 的加权实例和 89.8% 的无权实例，显著优于基线实现（后者分别求解了 47.9% 的加权实例和 47.0% 的无权实例）。

---

## 509. Point Taken, Nuclei Missed: Evaluating Vision-Language Models for Ki67-Stained Nucleus Detection

**arXiv ID:** 2612.28369 | [PDF](https://arxiv.org/pdf/2612.28369v1)

**作者:** Ana Beatriz Vieira `[一作]` (Instituto Superior Técnico), Arlindo L. Oliveira `[通讯]` (Instituto Superior Técnico)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Classification` `Segmentation` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Biomedical Data` `Benchmark`

视觉-语言模型（VLMs）在自然图像上已展现出强大的目标检测能力，但在病理图像场景中——单张图像包含数百个密集重叠的目标——其表现仍鲜有验证。本研究评估了五个近期在目标检测方面表现优异的视觉-语言模型能否在Ki67染色的乳腺癌免疫组化图像中检测细胞核；该领域极具挑战性，细胞核常常相互接触或重叠，且染色强度差异很大，使得Ki67阳性与Ki67阴性细胞核难以区分。作者以零样本方式为每个视觉-语言模型设计四种提示变体，分别识别Ki67阳性和Ki67阴性细胞核，并将模型预测的点与真实标注进行匹配，同时以K-CLUE（一种无需Ki67训练标注的细胞核专用分割与聚类方法）作为基准进行对比。其中一个模型VisOne-VL-2B取得了与K-CLUE相当的精确率，并正确分类了97%成功定位的细胞核，但所有视觉-语言模型总体上都遗漏了大量细胞核，且随着细胞核数量增加，其召回率与K-CLUE的差距进一步拉大。分块推理（即减少每次查询中的细胞核数量）能够提升所有模型的召回率，但仍无法缩小与K-CLUE的差距。作者据此得出结论：在当前任务中，穷尽式检测而非染色分类仍是现有视觉-语言模型的主要瓶颈。

---

## 510. WorldSeek-Embedding-Mini: 196 MB Multimodal Embeddings via Grid-Native Distillation

**arXiv ID:** 2612.28382 | [PDF](https://arxiv.org/pdf/2612.28382v1)

**作者:** Dailiang Wen `[一作]` (WorldSeek-AI), Zhaokai Liang `[通讯]` (WorldSeek-AI)

**关键词:** `Computation and Language` `Retrieval` `Compression` `Computational Efficiency` `Knowledge Distillation` `Representation Learning` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Benchmark`

WorldSeek-Embedding-Mini（MINI）是一个参数量为 0.44B 的文本—图像嵌入模型，其权重在磁盘上仅占 196.2 MB。该模型通过一种称为"网格原生蒸馏"（grid-native distillation）的方法训练，该方法将低比特部署格式视为训练空间本身，而非事后的压缩目标：学生模型直接在其 3/4 比特的存储格式下进行优化，学习的是规模远大于自身的嵌入教师模型的批内相似度排序，而非其嵌入向量本身；各个训练阶段通过对其全精度主权重取平均的方式合并，无需进一步训练。在保持 EmbeddingGemma 2 架构不变、并将其中 99.7% 的参数以 3 比特或 4 比特编码形式存储的情况下，MINI 在 MMEB-V2 的 36 个图像任务上取得了 60.8 的平均 Hit@1，比其 bf16 源模型已发表的得分（57.3）高出 3.5 分，而存储占用仅为其 22%，同时也是作者所比较的 2 GB 以下开源模型中的最高分。这一提升主要来自分布内任务（+7.1 分），其 MMEB 训练集划分被用于蒸馏，而分布外任务则与之持平（-1.0 分）；在带来主要增益的那个训练阶段，若在相同数据上不使用教师模型进行训练，得分要低 6.8 分。在 MMTEB（131 个多语言文本任务）上，MINI 的平均任务得分为 57.8，比使用相同官方评测流程评估的源模型低 2.7 分，但在检索任务上与之持平；这一差距在基于 MMEB 训练集进行蒸馏的阶段之后便已存在，后续阶段仅将其缩小了约半分。该模型可直接由 vLLM 从其打包权重提供服务，同样的编码也可通过 ONNX Runtime 在 CPU 上运行；在两款近期骁龙手机的 NPU 上，简短英文文本查询的验证耗时约为每次 0.1 秒，而 NPU 上的视觉计算图尚无法维持 MINI 的精度。作者还报告了在去污染测试样本上由他们自行运行得到的分数，该模型以 Apache 2.0 许可证发布。

---

## 511. AdaWhiten: Adaptive Factor Selection for Low-Rank MoE Compression

**arXiv ID:** 2612.28368 | [PDF](https://arxiv.org/pdf/2612.28368v1)

**作者:** Zihan Yang `[一作]` (South China University of Technology), Aijun Li `[通讯]` (Intellifusion Inc.)

**关键词:** `Computation and Language` `Compression` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

混合专家（MoE）语言模型需要大量内存来存储所有专家权重，近期的压缩方法利用截断奇异值分解将专家权重近似为较小矩阵的乘积，并统一施加白化以降低在校准激活上的重构误差。作者观察到，白化带来的收益在不同专家投影之间存在差异，且较低的局部重构误差并不必然带来更好的模型性能。为此，他们提出了 AdaWhiten——一种无需训练的插件式方法，可在保持参数预算、因子共享结构和推理结构不变的前提下，自适应地在现有的低秩 MoE 压缩方法中所保留的未白化因子与白化因子之间进行选择。AdaWhiten 利用局部重算的专家输出、缓存的 KL 梯度和费雪信息近似来估计教师—学生 KL 散度的变化，生成用于候选筛选的分数，并在每一层内进行联合选择，而无需反复进行全模型评估。在多种 MoE 模型上的实验表明，AdaWhiten 在困惑度和零样本准确率两方面全面提升了当前最先进的低秩压缩方法，在高压缩率下尤为明显，且引入的额外计算开销很低。

---

## 512. Discerning Changes in the Global Geography of Cybercrime

**arXiv ID:** 2612.28333 | [PDF](https://arxiv.org/pdf/2612.28333v1)

**作者:** Jonathan Lusthaus `[一作]` (University of Oxford), Federico Varese `[通讯]` (Sciences Po)

**关键词:** `Computers and Society` `Review/Survey Paper`

本文报告了2023年开展的"世界网络犯罪指数"（WCI）第二轮调查的结果，并将其与2021年的首轮调查进行比较，以考察全球网络犯罪地理格局的变化。分析显示，在两个年度中均位居高排名的国家数量相对较少，且这些国家的身份大体相同，尽管两轮调查中共有90多个国家被提名为重要的网络犯罪中心。作者还发现证据表明，近期具有地域特征的网络犯罪趋势——包括中国和印度诈骗活动的激增以及俄罗斯入侵乌克兰所带来的连锁影响——在2023年WCI结果中有所体现。总体而言，两轮调查结果之间的一致性表明WCI的测量具有可靠性；作者据此提出一个假设（尚待用更多数据和方法加以检验），即全球网络犯罪地理格局并未发生快速变化。

---

## 513. MARSAD: A Multilingual NLP Workbench for Traceable and Reproducible Research

**arXiv ID:** 2612.28355 | [PDF](https://arxiv.org/pdf/2612.28355v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Classification` `Data-Centric Learning` `Text` `Benchmark`

本文提出了 MARSAD——一个多语言、基于网络的 NLP 工作台，对阿拉伯语提供了尤为深入的支持，它将语料发现、170 项浏览器端分析、协作式标注以及分类器基准测试整合进单一系统，从而解决文本分类研究在多个互不连通的工具之间传递数据时产生的"静默错误"问题。该系统包含一个可追溯性层，由带哈希的运行记录、每一次标签修订的完整历史（并可回放任意历史状态）以及一个独立的校验器组成，该校验器可从标签与预测结果重新计算结果表格。作者对照独立的参考实现和人工核查的测试样例评估了正确性，开展了一项植入 14 个已知缺陷的受控实验，并在阿拉伯语、英语、法语以及语码混合的印地语真实测试集上运行相同检查（在模型自身的预测中识别出 560 处错误），同时报告了一项由 12 名外部参与者完成的可用性研究，其系统可用性量表（SUS）平均得分为 81.2。在缺陷植入实验中，MARSAD 的检查捕获了全部 14 个植入缺陷，且在四个有效对照上未出现误报；而采用标准连接检查的传统 pandas 与 scikit-learn notebook 则让其中 10 个适用于它的缺陷中的 6 个在无警告的情况下通过；一个经过加固的 notebook 虽能捕获全部 14 个缺陷，但需要额外编写 28 行检查代码，而这些检查在 MARSAD 中是默认执行并记录的。作者还透明地说明了尚未实现的部分和未被测量的内容，并将校验器、缺陷实验以及两个 notebook 作为开源工件发布。

---

## 514. Control-Aware Tokenization for Video World Models of Physical Interaction

**arXiv ID:** 2612.28335 | [PDF](https://arxiv.org/pdf/2612.28335v1)

**作者:** Haotian Xue `[一作]` (Georgia Institute of Technology), Yongxin Chen `[通讯]` (Georgia Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Domain Adaptation` `Representation Learning` `Robotic Intelligence` `Data-Centric Learning` `Transformer` `Diffusion model` `Auto Encoder` `World Model` `Video` `Image` `Physics Related`

潜在视频世界模型通常依赖一个仅为逐帧像素重建而预训练的冻结图像自编码器，然而为压缩静态外观所优化的潜在空间并不一定使未来状态在控制输入下易于预测。为解决这一问题，作者提出了控制感知令牌化（Control-Aware Tokenization，CAT），这是一种针对每一物理动力学子类定制的动力学感知分词器适配方案：在训练世界模型之前，CAT 使用动作条件的潜在预测损失（通过输入帧与目标帧双向反传至编码器）并配合 SIGReg 正则化对自编码器进行微调，随后在冻结编码器的情况下重新拟合解码器以恢复清晰度。在一套受控协议下——固定因果扩散 Transformer、数据集与计算预算，并通过逐通道 ZCA 白化所有适配后的潜在空间，同时纳入一个仅做重建的控制组以匹配解码器精修——重建保真度与展开可预测性在五类 ACWM-Phys 场景中发生解耦。仅做域适配即带来了相对于冻结 SD-VAE 的最大提升，并构成必要的基线；在这一预算匹配的控制组之上，CAT 在铰接臂、可变形布料和绳索推动场景中持续改善展开预测，而在被动流体与颗粒场景中与之持平，尽管其对静态帧的重建精度较低。作者进一步表明，预测性训练能使潜在速度与视觉运动对齐并使潜在轨迹趋于平直，同时在刚性场景中识别出一种时间运动坍缩的失效模式，并给出了简单的诊断与缓解方法。

---

## 515. A Semantic Taxonomy of Code-Comment Inconsistencies in Smart Contracts

**arXiv ID:** 2612.28332 | [PDF](https://arxiv.org/pdf/2612.28332v1)

**作者:** Ermanno Francesco Sannini `[一作]` (University of Sannio), Andrea Di Sorbo `[通讯]` (University of Sannio)

**关键词:** `Software Engineering` `Classification` `Text`

智能合约中的代码—注释不一致（Code-Comment Inconsistencies，CCIs）可能误导开发者并掩盖安全漏洞，然而现有的分类体系多聚焦于传统软件或文档合规性，而智能合约检测工具则主要针对头部注释，致使行内注释中的语义错配在很大程度上尚未被探究。本研究以活跃以太坊合约中的函数—注释对为对象，采用开放式卡片分类程序，对 Solidity 代码—注释不一致（即注释导致开发者对可执行代码形成错误心智模型的情形）展开实证考察，并另取样本用于检验理论饱和度。最终形成的领域特定分类体系包含四个维度、10 个类别和 14 个子类别，同时适用于头部注释与行内注释，二者在不一致的分布上存在差异。作者将该分类体系与五个已有分类体系进行对比，并通过面向 16 位智能合约实践者与研究者的调查，对其清晰度、有用性和表达能力进行了定性评估，同时收集了与各类别相关的负面影响，并分析了受访者经验所起的作用。研究结果为智能合约中语义感知的 CCI 检测工具提供了实证基础。

---

## 516. SoK: The Role of Metadata Recovery for Stripped Monolithic Firmware

**arXiv ID:** 2612.28317 | [PDF](https://arxiv.org/pdf/2612.28317v1)

**作者:** Philipp Mackensen `[一作]` (Ruhr University Bochum), Veelasha Moonsamy `[通讯]` (Ruhr University Bochum)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Review/Survey Paper`

剥离式单体固件的安全分析依赖于一些关键元数据——如镜像基地址、代码与数据的分离以及函数边界——而这些信息往往是缺失的；然而，现有分析在恢复哪些元数据以及将哪些信息视为已知前提方面各不相同，导致其贡献难以比较。为解决这一问题，作者系统地分析了84篇论文，涵盖八类元数据，考察了各研究所采用的挑战、前提假设、方法途径与验证方式。这种系统化的梳理表明：依赖同一类元数据的论文可能因前提假设不同而面临不同的恢复任务，而这些前提假设与用于推断缺失元数据的证据共同决定了一种恢复方法能否迁移到新的固件上。进一步的验证分析揭示出评估规模与正确性校验覆盖度之间的差距：在整个文献集中，有120个案例描述了恢复某一特定类别的元数据，但其中仅有42个（35%）对恢复结果进行了直接验证。基于这些发现，作者指出了尚待解决的研究难题，并就如何开展更加明确、可比且经过严格验证的元数据恢复研究提出了建议。

---

## 517. PeekTok: Pre-Encoder Nested Tokenization for High-Resolution Transformers

**arXiv ID:** 2612.28346 | [PDF](https://arxiv.org/pdf/2612.28346v1)

**作者:** Othman Sbai `[一作]` `[通讯]`, Othman Sbai

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Optimization` `Transformer` `Vision Language Model` `Image` `Multimodality`

本文针对高分辨率视觉Transformer中均匀分块网格导致预填充速度与显存遭遇瓶颈的问题，指出现有token缩减方法要么剪枝过晚——先运行稠密层，从而阻碍批处理并丢弃多轮上下文——要么切分过于盲目，模糊小目标、追逐纹理或依赖串行裁剪。作者提出PeekTok，一种预编码器的嵌套式分词器，通过将混合尺度的方形图块打包进静态批次，把"看哪里"与"如何分配token"解耦。其核心机制是一种无参数规则：以每次一个token的方式将细粒度图块叠加到所保留的粗粒度父图块上且不重复计数，从而避免标准四叉树的空兄弟节点开销，并淘汰被覆盖的父图块，以便在二维和三维中容纳多3至7倍的稀疏目标；该机制在到达原生像素间距时停止细分，并在一条解析的信噪比对比度法则下退化为均匀网格；尺度对齐的旋转位置编码保持了与冻结的二维视觉-语言模型的兼容性。在冻结的CLIP（或零训练CLIP）上，PeekTok由一个仅0.53M参数的引导头驱动，据报告可在原生4K稠密视觉问答精度下，实现最高26.8倍的GPU预填充加速（多token场景下3.5倍），突破稠密显存上限，并在小裁剪图、稀疏场景和密集页面上均保持稳定。其他报告的结果包括：批大小为32的服务场景下最高9.0倍加速，跨轮次复用77%–84%的缓存图块且第三轮精度下降0.0个百分点，零样本迁移至五个视觉语言模型家族，仅用110个无框问答对即可将模型适配到文档场景（以冻结的视觉语言模型为教师），以及从零训练一维至三维Transformer。

---

## 518. Improving AI forecasts through bias correction: Application to heatwaves

**arXiv ID:** 2612.27690 | [PDF](https://arxiv.org/pdf/2612.27690v1)

**作者:** Yan Xie `[一作]` (University of Oklahoma), Yuhan Rao `[通讯]` (North Carolina State University)

**关键词:** `Machine Learning` `Data-Centric Learning` `Recurrent Neural Network` `Time Series`

近年来，基于人工智能的天气预测（AIWP）模型所依赖的地球物理训练数据集中可能存在系统性偏差，从而限制其对热浪等高影响天气事件的预测能力。本研究考察了训练数据的偏差校正如何影响基于人工智能的全球热浪预测。作者以经过质量控制的地面观测为参照，识别并校正了格点再分析资料中日最低和最高气温的系统偏差，随后在两个除训练数据外完全相同的对照实验中训练了一个深度学习自回归模型——一个使用原始再分析资料，另一个使用偏差校正后的训练数据。结果表明，偏差校正显著改善了地表气温的空间结构、时间演变及变量间依赖关系，且使用偏差校正数据训练的模型在全球范围内对热浪发生和强度的预报更为准确，改进效果可延伸至次季节至季节尺度的预报时效。然而，这些改进在空间上并不均衡，在观测覆盖较密集的地区改进幅度通常更大，且偏差校正还会影响模型对其他非温度变量的内部表征与预测。研究结果凸显了在AIWP中检测和校正数据偏差的重要性，并强调需要采用互补方法，使偏差校正带来的预报改进在各地区之间得到更均衡的分布。

---

## 519. Unsupervised Discovery of Kinematics-Regularized Action Abstractions for Robotic Manipulation

**arXiv ID:** 2612.28315 | [PDF](https://arxiv.org/pdf/2612.28315v1)

**作者:** Weiyuan Liu `[一作]` (Xi'an Jiaotong University), Xuefeng Chen `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Mixture of Experts` `Sequential` `Benchmark`

本文针对长时程机器人操作中如何将短时动作片段衔接为连贯完整流程这一难题，提出了一种变分框架，用于从无分割的演示数据中无监督地发现动作抽象。其核心思想是：有效的动作抽象所对应的操作片段，应当既能够被动作策略学习，又在局部运动学过程上保持一致；为实现这一目标，该方法通过将动作重建与共享运动模板相耦合，联合推断可变长度的技能片段及其分配。随后，所发现的抽象用于监督专门的动作专家模块和一个因果路由器，从而在长时程任务中实现自适应且连贯的技能执行。在RoboTwin基准测试上，该方法发现了四种可复用的技能，每种技能由一个6500万参数的MLP专家模块进行参数化，取得了90.7%的平均成功率。在涵盖四项任务的真实机器人评测中，该方法取得了79.5%的平均成功率，比π0.5高出14.5个百分点，同时还实现了多阶段毛巾操作以及小样本跨任务迁移。

---

## 520. QuickChecking the Cost of Laziness over Infinite Structures

**arXiv ID:** 2612.28388 | [PDF](https://arxiv.org/pdf/2612.28388v1)

**作者:** Xing Li `[一作]` (University of Melbourne), Christine Rizkallah `[通讯]` (University of Melbourne)

**关键词:** `Programming Languages` `Computational Efficiency`

本文提出了首个针对惰性函数式程序计算开销的属性化测试通用框架，其中开销规约以可执行属性的形式书写，并以 QuickCheck 风格针对随机生成的输入与需求进行测试，在规约失败时产生具体的反例。所应对的关键挑战在于：在 call-by-need（需要时调用）求值下，开销不仅取决于程序及其输入，还取决于对结果施加的需求以及计算之间的共享；而自然的 Memorist 语义预言机使用一个全局计数器为 thunk 命名，使得每个名称都依赖于此前所有 thunk 的创建——这种依赖关系可能迫使系统求值那些本不需要的计算，甚至导致诸如 replicate 这类简单的核心递归程序发散。为消除该问题，作者引入了祖先 thunk 命名（ancestral thunk naming，ANT）：每个 thunk 由计算树中从根 thunk 到其创建点的路径来命名，其中每一步记录它在产生该 thunk 的表达式所创建的各 thunk 中的局部位置。带有 ANT 的 Memorist 语义在 Rocq 证明助手（原名 Coq）中形式化，并被证明能计算出与原始语义相同的 call-by-need 开销，从而确立了该命名技术的可靠性。在此语义基础上，作者通过扩展 QuickCheck，加入需求生成器与开销组合子，在 Haskell 中实现了一个实用的开销测试框架。案例研究包括作用于无限数据结构的函数、在惰性求值下比较 foldr 与 foldl 开销这一广为流传结论的验证，以及对 Okasaki 的 banker's queue（银行家队列）相较于批量化队列在开销上的优势的确认；一旦所声称的开销界被违反，框架便会生成具体的反例。

---

## 521. A Benchmark for Compact Aerial Face Recognition Across Acquisition Days

**arXiv ID:** 2612.28378 | [PDF](https://arxiv.org/pdf/2612.28378v1)

**作者:** Athanasios Angelakis `[一作]` (BioML Lab, Research Institute CODE, University of the Bundeswehr Munich), Marta Gomez-Barrero `[通讯]` (BioML Lab, Research Institute CODE, University of the Bundeswehr Munich)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Computational Efficiency` `Domain Adaptation` `Convolutional Neural Network` `Transformer` `Image` `Benchmark`

本研究考察了紧凑式人脸识别模型在无人机拍摄的人脸图像跨采集日场景下的性能表现。作者基于P-DESTRE数据集构建了一个基准，采用固定的训练集、校准集和测试集，并评估了验证阈值向DroneFace数据集的迁移效果。他们将ZACH-ViT及其几何扩展版本hZACH-ViT与紧凑的多示例学习模型以及为人脸识别开发的模型进行了对比，其中包括ZACH-Linear（最初为低数据量医学影像而设计）以及在相同航拍人脸裁剪图像上训练的缩放版MobileFaceNet。在参数量均约为25万的条件下，ZACH-Linear与MobileFaceNet在P-DESTRE上取得了相近的跨采集日平均Rank-1识别率（分别为2.38%和2.26%，而均匀随机排序为1.25%），且当注册图像与探测图像来自同一天不同录制批次时，两者的Rank-1均低于4%。在1%误匹配率的校准目标下，对已发布的EdgeFace-XXS模型进行微调虽降低了其在P-DESTRE上的误非匹配率，却使其在DroneFace上的Rank-1下降，体现了跨数据集迁移的困难。在Xeon CPU上的计算效率方面，ZACH-Linear所需存储空间仅为EdgeFace-XXS的五分之一，从裁剪解码到库检索的中位延迟更低，而第95百分位延迟则相近。作者还指出，EdgeFace-XXS在不同训练配置下的Rank-1波动大于两个更小模型之间的差异，表明紧凑模型在训练配置变化下更为稳定。

---

## 522. Differential-Inclusion-Robust Control Barrier Functions for Safe Control with On-the-Fly Learning

**arXiv ID:** 2612.28358 | [PDF](https://arxiv.org/pdf/2612.28358v1)

**作者:** Ali Mesbah `[一作]` (Uppsala University), Christos K. Verginis `[通讯]` (Uppsala University)

**关键词:** `Machine Learning` `Optimization` `Robotic Intelligence` `Ordinary Differential Equation`

本工作研究的是：在系统漂移项与输入向量场未知、且系统信息只能沿当前轨迹在线获取、仅已知利普希茨常数的局部界这一条件下，如何保证非线性控制仿射系统的安全性。作者提出了微分包含鲁棒控制屏障函数（DIR-CBF），它对区间值微分包含中的任意向量场均施加屏障条件。当将其用作标称控制器的安全滤波器时，DIR-CBF 会导出一个二次规划问题，其中每个输入仅在微分包含确定其对屏障函数作用的符号时才被依赖；当各输入被独立加权时，该问题具有显式解。区间值微分包含通过已有的区间算术算法学习得到，该算法可保证包含真实动力学；并且由于随着数据积累，该包含只会不断收缩，DIR-CBF 对之后所有的包含都保持有效，从而确保在线重新计算的控制器使安全集具有前向不变性。与需要状态导数测量的相关工作不同，作者改用差商，其误差仅由所假设的利普希茨常数界定，从而保证在不连续输入下结论依然成立。对一个驱动方向存在偏差的平面车辆以及处于未知流场中的独轮车的仿真表明：当可获得关于输入向量场的边信息时，可从初始时刻起就给出安全认证；否则只能沿轨迹逐步给出认证。

---

## 523. From Linguistic Information Density to Pretraining Efficiency: Evidence from Chinese-English Parallel Texts

**arXiv ID:** 2612.28351 | [PDF](https://arxiv.org/pdf/2612.28351v1)

**作者:** Ziliang Wang `[一作]` `[通讯]` (Central South University), Ziliang Wang (Central South University)

**关键词:** `Computation and Language` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Text`

本文研究了语言和分词方式如何影响大语言模型的预训练效率与下游任务表现，其动机在于观察到即使底层内容相同，不同语言的信息密度也存在差异。作者将约606万篇中文文档与其英文译文配对，使用相同的架构和硬件分别从头预训练中文模型和英文模型。当为每种语言分别配置7.2万个字节对编码（BPE）词表时，两个模型每步耗时几乎相同，但中文模型所需的步数减少22.9%，训练时间减少23.0%。为进一步利用语言特性，作者还依据语言学研究构建了一个7.2万词的中文词表，并采用动态规划将每篇文档切分为尽可能少的词元；在词表规模和参数量保持不变的条件下，该中文模型的预训练时间比英文BPE模型少22.1%，并在八项下游任务上取得高出1.58个百分点的总体准确率。这些结果表明，语言与分词器的选择可以通过使文本表示更加紧凑，实质性地降低预训练成本。

---

## 524. An Independent Single-Protocol Evaluation of the Bilge Turkish-First Open Models

**arXiv ID:** 2612.28365 | [PDF](https://arxiv.org/pdf/2612.28365v1)

**作者:** Oguzhan Katar `[一作]`, Ozal Yildirim `[通讯]`

**关键词:** `Computation and Language` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文对 Bilge 进行独立的单一协议评测。Bilge 是一族以土耳其语优先的开放权重模型，由土耳其科学技术研究理事会（TÜBİTAK）下属的信息与信息安全研究中心 BİLGEM 于 2026 年 12 月发布，包括一个 90 亿参数的基础模型、一个 270 亿参数的翻译模型和一个 13 亿参数的嵌入模型。该基础模型在 13 个土耳其语和 7 个英语基准（每个模型 72,901 道题）上与六个开放同类模型进行对比，采用相同的提示词、32 位评分以及经多重比较校正的配对检验。Bilge-9B-base 在土耳其语语法最小对立对（按句子总概率排序）上取得最高准确率（95.4%），并在四个常识与补全类数据集上排名第一或第二，其中两个数据集由其发布方编制；同时其分词效率更高，每个土耳其语词对应 1.41 个词元，而同类模型为 2.15–2.54。然而，它在土耳其语平均分上排名七者中第四（65.0%；95% 排名区间为 3 至 5），在英语平均分上排名第七（60.2%）。在四个匹配任务上，Bilge 的土耳其语成绩平均仅比英语低 0.9 分，而其同类模型低 9 至 16 分，表明其跨语言性能差距明显更小。评测还发现：模型卡所报告的排名在使用长度归一化的完整答案评分时可以复现，但在其中一组以选项字母形式呈现时则不能复现；土耳其语的少样本数学任务需要禁用模型自带的重复惩罚；某个由发布方编制的数据集，其训练划分对模型而言比测试划分更为熟悉。就其他模型而言，翻译模型在发布方提供的一个数据集上实体名称的正确率为 44.1%，而同类模型为 32.9%–36.4%；嵌入模型在 15 个土耳其语任务中处于七个模型里的领先组（四个模型之一）。作者就未来版本提出了改进建议，并总结了评测特定语言模型的若干经验教训，随论文附上提示词、结果与脚本。

---

## 525. The Language of Open Peer Review: A Longitudinal Stylometric Analysis of Reviewer Identity and Post-publication Impact

**arXiv ID:** 2612.28334 | [PDF](https://arxiv.org/pdf/2612.28334v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Digital Libraries` `Text`

本研究考察了开放同行评审中审稿人身份披露如何影响评价性语言、此类语言如何随时间演变，以及由此对发表后影响力产生的后果。作者分析了BMC Medicine在2003年至2025年间发表的全部同行评审报告，采用纵向分析、回归模型和混合效应模型，并结合计算文体学与自然语言处理方法，从情感、外交性（委婉程度）、深度和可读性等八个语言维度刻画评审文本特征。研究结果表明，审稿人身份披露对语言使用的影响甚微：尽管署名评审在作者承诺性表达和积极情感方面略高，但在考虑稿件层面的异质性后，这些差异即消失。各轮修改之间的语言变化由修改过程本身驱动，而非审稿人透明度，署名评审与匿名评审呈现出高度一致的演变轨迹。在稿件层面，篇幅更长、措辞更委婉、句法更简单的评审与后续学术关注度之间存在轻微正相关。在这一时期内，评审篇幅逐渐变长、语气趋于乐观、措辞更趋委婉，而可读性保持恒定。作者据此得出结论：实施审稿人透明度制度不会显著改变审稿人的话语方式或评价质量。

---

## 526. Epistemic Pairwise Maximin Share: Four Agents and Beyond

**arXiv ID:** 2612.28336 | [PDF](https://arxiv.org/pdf/2612.28336v1)

**作者:** Saar Cohen `[一作]` (University of Oxford), Michael J. Wooldridge `[通讯]` (University of Oxford)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了成对最大最小份额公平性（EPMMS）这一认知松弛概念，它是用于分配不可分割物品的一种公平性准则，要求每个代理人都能够在其所得物品之外与其他代理人之间重新分配物品，从而从她自己的视角来看满足PMMS。作者证明了在代理人为四人时EPMMS分配总是存在的，并在若干附加条件下给出了存在性保证：当物品数不超过n+6（n为代理人数）时；当附加物品数固定且代理人数足够大时；或当除一名代理人外所有代理人至多拥有两种物品估值类型时。相比之下，即使所有代理人的物品估值类型不超过两种，PMMS本身也未必总能被满足。当每个对手续物品的估值不超过两种不同取值时，更强的认知群体最大最小份额公平性可以在多项式时间内得到满足。对于任意实例，本文证明了0.904近似EPMMS分配的存在性，改进了此前已知的5/6近似比。此外，若干精确结果被推广到任务（chores）分配情形，证明了EPMMS的2/3近似可与帕累托最优性兼容，并在分数帕累托最优性下确立了1/2为紧的近似比。

---

## 527. Beyond Pixels: Hierarchical Prototype Reasoning for Efficient Few-Shot Whole-Slide Segmentation

**arXiv ID:** 2612.28313 | [PDF](https://arxiv.org/pdf/2612.28313v1)

**作者:** Jiusong Ge `[一作]` (Xi'an Jiaotong University), Zeyu Gao `[通讯]` (University of Cambridge)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Computational Efficiency` `Meta Learning` `Image` `Biomedical Data`

全切片图像（WSI）中的精确组织分割是定量病理分析的关键环节，但为十亿像素级切片获取密集标注的成本高得难以承受。少样本分割可以减轻这一负担，然而现有应用于WSI的像素级方法需要昂贵的滑动窗口推理，且对全片组织结构的建模能力有限。为应对这些挑战，本文提出Patho-HPR²，一个面向完整WSI的高效少样本分割框架，它以层次化原型推理（Hierarchical Prototype Reasoning）和轻量级边界细化（Refinement）替代了密集的像素级推理。该框架将WSI分割重新表述为图块级推理问题，并引入两个互补的推理层次——图块级原型推理与自适应区域级原型推理——分别捕捉细粒度的形态学信息和空间一致的组织结构；二者通过层次化融合进行整合，以生成完整的WSI级预测，同时采用图像引导的边界细化策略来减少图块重建带来的边界误差。在五个数据集上涵盖11项组织分割任务的大量实验表明，Patho-HPR²在显著缩短推理时间的同时取得了最先进的分割性能，为高效少样本WSI分割确立了新的范式。

---

## 528. Vessel Speed and Course from Single Subsea Telecom Fiber Using a Dual-Component Velocity Network

**arXiv ID:** 2612.28476 | [PDF](https://arxiv.org/pdf/2612.28476v1)

**作者:** Agastya Raj `[一作]` (Trinity College Dublin), Marco Ruffini `[通讯]` (Trinity College Dublin)

**关键词:** `Networking and Internet Architecture` `Object Detection` `Object Tracking` `Time Series`

本工作提出了一种基于分布式声传感（DAS）的机器学习框架，能够在不依赖船舶自动识别系统（AIS）的情况下，利用单根海底通信光缆估算船舶的速度和航向。在为期23天的测试中，该系统针对286艘船舶实现了速度中位误差0.57 m/s、航向中位误差4.0度的精度。

---

## 529. Augmentation-Induced Invariances for Contrastive Boundary-Representation CAD Learning

**arXiv ID:** 2612.28482 | [PDF](https://arxiv.org/pdf/2612.28482v1)

**作者:** Kai Schütte `[一作]` (Volkswagen AG), Matthias Rottmann `[通讯]` (Universität Osnabrück)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Representation Learning` `Data-Centric Learning` `Domain Adaptation` `Graph Neural Network` `Contrastive Learning` `Graph`

本文首次针对边界表示（B-Rep）CAD模型上的SimCLR式对比学习开展了增强设计的系统性研究，旨在解决该领域中关于增强所诱导的不变性如何影响所学表示这一问题尚缺乏充分认识的现状。作者分别以及组合地评估了几何类增强与拓扑感知类增强，在分类与分割任务上，通过k近邻分析、小样本学习和微调等方式，在合成数据集、用户生成数据集以及面向工程的CAD数据集上进行了全面评估。他们还利用最有效的增强策略考察了所学表示的跨域泛化能力。研究结果表明，增强的有效性高度依赖于具体任务：改变拓扑的增强在图级分类任务中带来的提升最大，而节点级分割任务则主要从几何类增强中获益。此外，对比预训练显著提升了样本效率，并实现了跨CAD域的有效迁移；在合成数据和用户生成数据上预训练得到的表示，尤其在面向工程的CAD数据集上带来了显著收益，这表明来自其他CAD域的无标注数据可以降低对标注工程数据的依赖。

---

## 530. DUET: Dual-Axis View Differentiation for Deep Graph Clustering (Full Paper)

**arXiv ID:** 2612.28483 | [PDF](https://arxiv.org/pdf/2612.28483v1)

**作者:** Jiayi Qu `[一作]` (Southwest University), Longlong Lin `[通讯]` (Southwest University)

**关键词:** `Machine Learning` `Representation Learning` `Graph Neural Network` `Contrastive Learning` `Graph`

本文针对深度图聚类中对比学习的两个局限性展开研究：现有方法通常仅沿单一维度（属性或拓扑）构造增强视图，导致视图同质化、被相似的低频信号主导，从而削弱了边界层面的判别能力并限制了长程簇归属信息的发现；此外，簇引导监督常被默认是一种普遍有益的辅助目标，但作者的实证研究揭示了其中存在的"极性延迟现象"（Polarity Latency Phenomenon, PLP），即同一簇引导损失在部分数据集上可将准确率提升最高1.53%，而在另一些数据集上却使其下降多达6.36%。为克服上述问题，作者提出了DUET——一种双轴对比图聚类框架：它通过社区边界谱组合策略构建谱轴视图，将残差低频社区证据与拉普拉斯高频项相结合，以实现可控的边界敏感度；并通过属性路由拓扑重构技术构建拓扑轴视图，该技术利用节点-属性-节点图扩散先诱导稀疏的长程连接，再传播原始属性。针对PLP，DUET引入了极性探测机制，这是一种轻量的"先探测后决策"机制，仅当无监督轮廓系数提升超过设定阈值时才激活簇引导损失。在五个真实属性图数据集上的大量实验表明，DUET相较于八个基线方法取得了更优的性能。

---

## 531. NoticeMore: Human-GenAI Co-Reflection on Classroom Challenges and Teachers' Blind Spots

**arXiv ID:** 2612.28468 | [PDF](https://arxiv.org/pdf/2612.28468v1)

**作者:** Kexin Bella Yang `[一作]` (University of Pennsylvania), Shiyan Jiang `[通讯]` (University of Pennsylvania)

**关键词:** `Human-Computer Interaction` `Recommendation System` `Large Language Model` `Text`

教师对课堂困境的初始解读可能忽略某些相关视角，而这些视角本有助于形成更有效的应对方式。本文提出了NoticeMore，一个人与生成式人工智能协同反思的系统，旨在生成潜在盲点供教师评估与探索。在一项探索性研究中，37位教师完成了70次反思会话，教师将81.3%的盲点卡片评为至少部分契合，且他们有时会探究那些仅被认为部分契合的卡片。评估契合度的过程本身成为反思不可分割的一部分：教师将AI生成的视角与自身课堂经验进行比较，识别AI遗漏之处，并重新思考挑战发生的原因以及接下来可能尝试的行动。教师表示希望获得基于其具体学生、学科和课堂情境的支持，而有经验的教师有时希望减少支架支持，并在协同反思过程中承担不同的角色。研究结果将AI生成的视角定位为教师可以审视、限定和拓展的对象，同时使教师的专业知识与判断在反思过程中保持核心地位。

---

## 532. Robust Transmission Optimization for Multi-RIS-Assisted Cell-Free Networks via Operator-Valued Free Probability

**arXiv ID:** 2612.28447 | [PDF](https://arxiv.org/pdf/2612.28447v1)

**作者:** Jialong Lu `[一作]` (Huazhong University of Science and Technology), Robert Caiming Qiu `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Information Theory` `Optimization`

本文研究了上下行信道不确定性条件下多RIS辅助无蜂窝网络中的鲁棒传输优化问题，其中非中心信道、复杂的空间相关性以及多链路耦合使得遍历SINR的分析极为困难。作者在Weichselberger信道模型下，利用算子值自由概率理论推导出了用户遍历SINR的渐近确定性等效表达式，将涉及高维随机矩阵的期望转化为计算上可处理的确定性形式。在该表达式的基础上，构建了接入点预编码与RIS相位配置的联合优化问题，以最大化最小用户遍历SINR，并提出了一种交替优化算法，该算法采用Moreau-Yosida近似和指数平滑来处理非光滑目标函数以及优化变量之间的强耦合，同时建立了相应的近似误差界和近似一阶平稳性条件。数值结果表明，所推导的渐近表达式与蒙特卡洛仿真高度吻合，且与基于有限样本蒙特卡洛估计的优化方法相比，所提方法在显著降低计算开销的同时获得了更高的最小用户SINR。该方法在不同信道不确定性水平和系统配置下均始终优于现有基准算法，体现了其在增强传输鲁棒性和用户公平性方面的有效性。

---

## 533. GMWorld: Geometry-Aware Multimodal Generation for Autonomous Driving

**arXiv ID:** 2612.28461 | [PDF](https://arxiv.org/pdf/2612.28461v1)

**作者:** Jinlong Wang `[一作]` (Peking University), Wei Gao `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Autonomous Driving` `World Model` `Image` `Video` `Multimodality` `Point Cloud` `Benchmark`

本文研究了自动驾驶仿真与数据增强中相机与激光雷达联合生成的难题，指出现有级联式方法依赖中间输出，而单阶段方法由于传感器投影与采样方式的差异导致跨模态对应关系模糊，且当前单模态保真度指标无法刻画跨模态几何一致性。作者提出GMWorld——一种几何感知的多模态生成框架，引入了射线几何先验（RGP）以构建几何候选，引入双向几何交互（BGI）机制以在模态间选择并传递互补信息，并设计了可靠性感知几何细化（RGR）模块，在训练过程中调整候选权重并调制消息强度。作者还提出了X-Metric评估体系，用于从区域分布、边界对齐、局部距离排序和逐点距离一致性等方面量化跨模态几何一致性。在nuScenes数据集上，GMWorld在视频生成上取得2.72/8.83的FID/FVD，在点云生成上取得0.13×10⁻⁴/0.027的MMD/JSD，跨模态一致性综合得分（XMC）为75.83，且所生成数据能够提升下游感知任务性能，表明该框架在驾驶模拟器数据生成方面具有应用潜力。

---

## 534. Autonomous Aerial Man-Overboard Search Operations

**arXiv ID:** 2612.28444 | [PDF](https://arxiv.org/pdf/2612.28444v1)

**作者:** Dimosthenis Angelis `[一作]` (Technical University of Denmark), Evangelos Boukas `[通讯]` (Technical University of Denmark)

**关键词:** `Robotics` `Object Detection` `Autonomous Driving` `Robotic Intelligence` `Optimization` `Image` `Multimodality` `Benchmark`

为满足人员落水事故中快速定位落水者的迫切需求，本文提出了一种用于短时域搜索的自主无人机系统，将落水者漂移预测、概率化搜索规划、实时视觉检测与自主目标确认整合为统一框架。该系统利用事故发生的时间与位置以及当地气象条件预测可能的搜索区域，并维护落水者位置的空间概率分布，该分布依据机载视觉观测（同时包含阳性与阴性检测结果）持续更新。与依赖预设搜索区域、离线检测或人工辅助确认的方法不同，所提出的系统能够利用机载观测持续调整搜索策略，且全部计算均在机端完成、无需外部处理。为支持落水者检测器的训练，作者构建了一个公开的海事数据集，包含7,116组同步采集的RGB、近红外与热红外图像三元组，并以人体替代物和船只进行了标注。使用人体模型在六次海上现场实验中进行的评估（累计自主搜索68.4分钟、飞行27.67公里）表明，人体模型在全部六次实验中均被成功检测到，并在启用确认功能的五次实验中全部实现自主确认，确认准确率达95.2%，地理定位误差中位数为1.5米，从而证明了在真实海洋环境中实现完全自主、由观测驱动的无人机搜索的可行性。

---

## 535. Exploring Geometric Pretraining for Unified X-ray Prohibited Item Detection

**arXiv ID:** 2612.28437 | [PDF](https://arxiv.org/pdf/2612.28437v1)

**作者:** Yaqi Cai `[一作]` (University of Trento), Lorenzo Vaquero `[通讯]` (Fondazione Bruno Kessler)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Domain Adaptation` `Representation Learning` `Convolutional Neural Network` `Transformer` `Contrastive Learning` `Image` `Benchmark`

本工作研究了几何预训练能否弥合自然RGB图像与X射线扫描之间的模态鸿沟，从而实现可扩展的违禁品检测（PID），其动机源于X射线成像会改变物体表面外观但保留富有信息量的物体几何结构这一观察。通过对四种基础骨干网络的系统比较，作者发现二维几何导向的预训练能够产生最强的结构表征和最精确的目标定位，并在跨数据集的结构对应性方面始终表现更优。基于这些发现，他们提出了GeoRay框架，该框架通过自监督学习将预训练的结构先验适配到X射线图像，并进一步借助轻量级的边缘引导特征重注入对其进行增强。大量实验表明，GeoRay在许多数据集上取得了当前最优的结果，优于冻结的结构化预训练骨干网络，并在混合数据集训练中进一步扩大了其相对于其他基础模型检测器的领先优势。作者强调几何预训练是可扩展X射线检测的一个有前景的基础，确立了GeoRay作为一个强有力的参考基线，并指出它也可作为GPT-6 Astra的一种有效定位工具。

---

## 536. Controlling Generative Sampling to Reduce Early-Horizon Regret in Bandits

**arXiv ID:** 2612.28430 | [PDF](https://arxiv.org/pdf/2612.28430v1)

**作者:** Ashutosh Soni `[一作]` (The Ohio State University), Ness B. Shroff `[通讯]` (The Ohio State University)

**关键词:** `Machine Learning` `Optimization` `Recommendation System` `Reinforcement Learning from Human Feedback` `Diffusion model` `Flow-based Model` `Tabular` `Benchmark`

本文研究在离散动作空间上的赌博机优化问题——该空间之大无法在给定查询预算内穷举，此时需借助一个学习得到的生成器从少量已评估样本中提出新动作，但该生成器可能将查询浪费在劣质提议上。作者提出了 ARC-GO（面向生成式采样的自适应区域控制与在线反馈）策略：该策略通过将完整动作空间与以先前观测到的奖励动作为中心的若干区域进行比较来决定在何处生成，并依据各区域内观测到的奖励以及针对生成不完美的基于计数的容许量对每个区域进行打分。一个共享的奖励加权模型在相互重叠的区域之间进行学习，同时新的探索机制确保该策略仍能发现当前区域之外的有前景动作。该策略采用离散流匹配（discrete flow matching）与离散扩散（discrete diffusion）实现。在 LatentCode、MovieLens slates 和 TFBind8 上采用确定性奖励的热启动仿真中，在六组模型—基准对比中，ARC-GO 将最终查询时的平均累积 regret 相对于相应的无条件生成器降低了 13%–45%。作者还考察了所选区域的演化过程以及模型提出未见动作的频率，并给出了条件化的有限时域分析，用以说明局部提议质量在何种情况下可以补偿限制搜索所带来的损失。

---

## 537. Selecting Conversational History for Retrieval under Tight Context Budgets with ROCC

**arXiv ID:** 2612.28417 | [PDF](https://arxiv.org/pdf/2612.28417v1)

**作者:** Kai Schiffer `[一作]` (IU International University of Applied Sciences), Bertram Taetz `[通讯]` (IU International University of Applied Sciences)

**关键词:** `Artificial Intelligence` `Retrieval` `Compression` `Computational Efficiency` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

本文探讨了在对话式搜索中恢复跟进问题所需对话上下文、同时在严格上下文预算下保持高效查询处理的难题。作者提出了面向检索的上下文压缩方法（ROCC），这是一种基于MiniLM构建、利用GPT-5.4片段标注进行训练的查询条件化选择器，可生成紧凑且可读的对话历史。在使用冻结的IterCQR以及固定的BM25与ANCE检索后端时，ROCC在TopiOCQA数据集上恢复了因64词元的近因截断所损失的平均倒数排名的70%以上；在批处理设置下，64词元的筛选与改写使TopiOCQA上每个查询的平均模型处理时间相比512词元的IterCQR降低了34.8%。在QReCC数据集上，直接检索成为比改写更优的路径，表明最优策略因数据集而异。可选地融合互补视图可在两个数据集和各类后端的所有测试截断长度下提升召回率，优于512词元的IterCQR，这促使未来工作将学习式上下文选择、语义重构与所选原文表述相结合。

---

## 538. Optimizing Classical Multiresolution B-Spline Registration for Large Respiratory Motion in Lung CT (Learn2Breath)

**arXiv ID:** 2612.28421 | [PDF](https://arxiv.org/pdf/2612.28421v1)

**作者:** Hengjie Liu `[一作]` (University of California, San Francisco), Ke Sheng `[通讯]` (University of California, San Francisco)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Computational Efficiency` `Image` `Biomedical Data` `Computed Tomography`

本文介绍了作者为 Learn2Reg 2026 Learn2Breath 肺部 CT 配准挑战赛所开发的解决方案，该方案在最终测试阶段的 16 支队伍中取得了第二名。该方法是在 PyTorch 中借助 GPU 加速对经典多分辨率 B 样条配准的直接复现，仅依赖 CT 强度信息，不使用分割掩膜或训练好的分割模型。为应对大幅呼吸运动，B 样条控制点在五层图像金字塔上逐级优化，并在最后 100 步优化中引入非仿射（非微分同胚）体积（NDV）惩罚项以减少折叠。作者采用了多种加速策略，包括基于收敛性的提前停止、图像统计量缓存以及 NDV 损失的高效张量切片实现。作者进一步分享了关于可变形图像配准评估的两点经验：其一，当存在分割标签时，基于优化的方法可以获得较高的 Dice 分数；当测试阶段没有此类标签时，可以训练一个分割网络来提供引导，但需注意在不同方法类型之间保持监督水平的一致性，并避免在同一批标签既用于引导配准又用于评估配准时出现循环验证的问题；其二，折叠率和 NDV 指标相对容易被压低——仅需 20 步细化即可使二者接近于零——然而无折叠的形变仍可能包含显著的解剖结构失真，如何最恰当地评估此类形变的解剖合理性仍是一个未解决的问题。

---

## 539. On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score

**arXiv ID:** 2612.28503 | [PDF](https://arxiv.org/pdf/2612.28503v1)

**作者:** Quang Nguyen `[一作]` (Posts and Telecommunications Institute of Technology), Cong Tran `[通讯]` (Posts and Telecommunications Institute of Technology)

**关键词:** `Computation and Language` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

稀疏注意力预填充方法在长上下文基准测试上已报告出接近全注意力的准确率，但这些基准测试始终将问题置于提示词末尾。作者证明，主流的稀疏注意力方法依赖于这种布局，其选择规则偏向于最后的查询，其中一些规则仅出现在公开代码中，而未见于已发表的描述。在一个固定数据与问题、并在问题之后追加最多4k词元的基准测试上进行评估时，那些依据末尾查询来估计选择结果的方法一旦问题后出现文本，就会损失大量准确率。干预实验表明，选择错误 specifically 影响承载问题或其证据的那些行，且仅出现在网络的前半部分。基于这些观察，作者提出了PLACE——一种不含位置先验的top-k选择器：在问题后出现文本时，它在两个1M上下文模型上分别保持了94%和102%的稠密注意力准确率，而在相同稀疏度下基线方法最多仅为68%和92%，并且在相同的首词元生成时间下仍是最准确的方法。

---

## 540. MetHoR: Metric Hand Motion Reconstruction from Egocentric Videos

**arXiv ID:** 2612.28413 | [PDF](https://arxiv.org/pdf/2612.28413v1)

**作者:** Yiqing Wang `[一作]` (Shanghai Jiao Tong University), Yao Mu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Object Detection` `Object Tracking` `Data-Centric Learning` `Robotic Intelligence` `Video` `Image` `Benchmark`

第一人称视频为大规模学习灵巧操作提供了人类示范，但手部可见性不完整会给三维手部位置估计带来偏差：在七个数据划分中，平均有27%的已标注手部帧至少存在一个关节位于图像之外；在HOT3D轨迹中，当可见关节从全部减少至少于半数时，两种主流方法的手腕深度误差中位数大约翻倍。为了在这些可见性变化过程中恢复具有度量意义的手部运动，作者提出了MetHoR：它采用TwinBox来对抗"盒子错觉"（即裁剪区域变化会导致估计的手腕深度发生偏移），其做法是将一个截断手部的两个裁剪视图与一个完整的三维目标配对；同时训练CaliFlow在世界坐标系中细化姿态并填补缺失，所利用的轨迹其误差和缺失程度随截断加剧而增大。在使用真实边界框的情况下，MetHoR在五个基准上均取得最低的手腕平移误差；在未见过的H2O数据集的真实右手轨迹上，它将世界坐标系关节误差（W-MPJPE）降低了58%，从HaWoR的37.4毫米降至15.7毫米。

---

## 541. Introducing SHARP: Autonomous, Host-Agnostic Behavioural Detection from Raw Endpoint Telemetry

**arXiv ID:** 2612.28412 | [PDF](https://arxiv.org/pdf/2612.28412v1)

**作者:** Even Eilertse `[一作]`, Gudmund Grov `[通讯]` (Norwegian Defence Research Establishment)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Large Language Model` `Agentic AI` `Text` `Sequential`

网络威胁检测往往依赖于低层次的可入侵指标，如文件名、哈希值和IP地址，这些指标位于"痛苦金字塔"（Pyramid of Pain）的底端，攻击者只需更换其攻击工具与基础设施便可轻易规避。为解决这一问题，本文提出了SHARP——一个自主的、与主机无关的系统，能够从原始终端遥测数据中生成更高层次的行为检测规则。SHARP分两个阶段运行：首先，一个多智能体系统利用数百万条原始遥测事件对被攻陷主机展开调查，将每项发现记录为一种行为，并标注其推断意图及相应的MITRE ATT&CK技术，且无需事先了解攻击细节；其次，一个语言模型组件将每项发现转化为检测规则，使其不再依赖具体主机名、文件名或地址等特定属性，随后通过一个确定性验证步骤，仅保留能够发现该攻击的规则，而丢弃那些会匹配良性活动的规则。作者在两个数据集上对该系统进行了评估——ProvSec（一个Linux漏洞利用数据集）和DARPA OpTC（针对Windows网络的一次红队攻击活动），使用五种语言模型从单台被攻陷主机生成规则，并在该主机以及参数经过修改的主机变体上测试每条规则。作者报告称，依赖精确指标的规则在文件被重命名后效果会下降，而生成的行为规则在更大范围的参数变化下仍然有效，并且在多数情况下还能识别出同一攻击活动中的其他受害者。作者指出，这是一项探索可共享威胁情报生成方法的初步工作，所生成的规则旨在支持威胁狩猎，在实现全自动部署之前仍需进一步验证。

---

## 542. Undecidability of tiling the plane by translations of two tiles

**arXiv ID:** 2612.28486 | [PDF](https://arxiv.org/pdf/2612.28486v1)

**作者:** Chao Yang `[一作]` (Guangdong University of Foreign Studies), Jian Shen `[通讯]` (Texas State University)

**关键词:** `Computational Geometry` `Optimization`

本文研究了判定给定的两个整数格点 Z² 的非空有限子集能否通过平移铺满 Z² 的计算复杂度问题，证明了该问题是 co-RE 完全的。作者表明，两个瓦片可以取为同一有限集合的三个不交平移副本，其中一个瓦片中的副本沿水平方向等距排列，另一个瓦片中的副本沿竖直方向等距排列。证明通过将直三连方（straight trominoes）的周期性铺放的完备化问题归约到该铺砌问题来完成，其主要技术步骤是通过若干周期性着色来编码预设的三连方，每种着色都必须允许由单色三连方进行铺砌。随后将这些平面上的方程加以组合，同时仅保留两个瓦片。

---

## 543. Optimal Acceleration from Arbitrary First-Order Histories

**arXiv ID:** 2612.28443 | [PDF](https://arxiv.org/pdf/2612.28443v1)

**作者:** Nadav Hallak `[一作]` `[通讯]` (Technion -- Israel Institute of Technology), Nadav Hallak (Technion -- Israel Institute of Technology)

**关键词:** `Machine Learning` `Optimization`

本文研究了光滑凸极小化问题，其背景是在选定续贯方法之前，已经收集到一段有限的精确函数值与梯度历史记录。对于任意给定的后续预言机调用次数，作者以某个历史记录参数为界，给出了归一化目标间隙的上界，而该历史记录参数可通过求解单个二阶锥规划来计算，并据此初始化一种加速方法，该方法在任意维数下均能达到该界。当未探索维数超过剩余预言机调用次数时，即使允许无限制的查询与最终输出，任何确定性方法都无法改进这一最坏情形界，并且对于每个时域而言，该维数阈值在可行历史记录集合上是紧的。在相同条件下，作者确定了确定性方法利用剩余调用次数所能保证的最大历史记录参数，从而为外部获取的记录提供了一个等预算基准。文中还涌现出若干值得注意的发现：两条各自增益任意小的记录，其联合价值可以无界；而丢弃一条当前边际价值为零的记录，可能在再进行一次观测后使最优最坏情形界增大任意倍数，这表明在固定时域下足以实现最优续贯的信息，未必足以实现对未来信息的最优利用。

---

## 544. Accurate Structural Parameter Measurement of Railway Catenary Cantilever Devices via 3-D Point-Cloud Segmentation and Axis Refinement

**arXiv ID:** 2612.28440 | [PDF](https://arxiv.org/pdf/2612.28440v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Segmentation` `Object Detection` `Graph Neural Network` `Transformer` `Point Cloud`

精确测量电气化铁路接触网腕臂支持装置的结构参数对铁路安全可靠运行至关重要。本文提出了一种将三维点云语义分割与结构参数测量相结合的一体化框架，引入了超图与交叉扫描网络（HGCSNet），该网络融合了双域超图建模与多方向交叉扫描Mamba-2（CSM2）以实现部件级语义分割。双域超图能够捕获高阶空间关系与特征空间关系，从而区分局部几何相似的细长及相互交叉的部件，而CSM2则通过建模长程依赖关系提升逐点分割效果。在预测语义标签的基础上，提取水平腕臂、斜腕臂、支撑管和定位器的原始三维坐标，先采用随机采样一致性（RANSAC）与主成分分析初步估计部件轴线，再通过所提出的内点一致性轴线精化（ICAR）方法加以优化，进而计算结构角度参数。实验结果表明，HGCSNet在测试集上达到97.69%的平均交并比，优于现有最佳方法1.65个百分点；整个框架在三个结构角度参数上的平均绝对误差分别为0.0099°、0.0368°和0.0795°，验证了该框架在电气化铁路接触网腕臂支持装置结构参数自动测量中的有效性。

---

## 545. Exact Input Coupling with Bounded Drift Residuals: Koopman Modeling and Control of Quadrotors

**arXiv ID:** 2612.28474 | [PDF](https://arxiv.org/pdf/2612.28474v1)

**作者:** Chandan Kumar Sah `[一作]` (Indian Institute of Science), Jishnu Keshavan `[通讯]` (Indian Institute of Science)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Ordinary Differential Equation` `Physics Related`

本文针对四旋翼飞行器动力学精确有限维 Koopman 模型的获取难题展开研究，指出已有的解析式四旋翼提升方法（KQ-LMPC）依赖截断展开，仅在小机体角速率下有效。作者证明了：不存在包含任何姿态分量的有限维可观测空间在刚体漂移流下保持不变；而推力与力矩输入生成元则 admits 精确的有限维双线性表示，其输入矩阵为常数且在任意姿态下均有效。这一结果启发了一种构造思路——精确刻画输入耦合，同时将近似误差限制在漂移项上：作者通过在 SE(3) 上对完整的二次字典进行闭合，构建了 109 维双线性 Koopman 模型，并证明恰需额外增加 15 个自旋二（spin-two）可观测量才能实现推力项的闭合。所得漂移残差与输入无关，在物理坐标上恒为零，并可给出以机体角速率和平动速度表示的显式界，从而为任意输入到状态稳定（ISS）控制器提供了相对于提升模型的跟踪保证。仿真中，双线性模型预测控制在六条激进轨迹（速度高达 4.5 m/s、倾角 59°、角速率 5 rad/s）上的跟踪误差与使用精确被控对象非线性 MPC 所得误差相差不超过 0.61 cm，而已有的解析 Koopman MPC 在相同条件下出现性能退化甚至发散。硬件实验表明，该方法可在机载条件下以 100 Hz 运行，跟踪性能与非线性 MPC 相当；模型基于机动相对坐标的表述形式还可实现 18 rad/s 的 360° 翻转机动。

---

## 546. An Ethical Standard for AI-led Interviews

**arXiv ID:** 2612.28497 | [PDF](https://arxiv.org/pdf/2612.28497v1)

**作者:** Nikolas Vitsakis `[一作]` (IT University of Copenhagen), Anna Rogers `[通讯]` (IT University of Copenhagen)

**关键词:** `Computers and Society` `Safty and Privacy`

本文旨在填补对质性研究中以人工智能系统取代人类访谈者所引发的伦理后果之认识空白，从社会科学领域既有的质性访谈伦理准则出发审视该问题。作者梳理了支撑传统人类主导质性访谈的伦理实践，考察了当人工智能系统承担访谈者角色时所产生的张力，并为采用人工智能主导访谈的研究提出了一套初步的伦理标准。其所提出的标准以五项原则的优先生效为基础：真实诚信、适度克制、掌控主导权、确保受访者被准确理解，以及保密性。

---

## 547. Developing a CO$_2$ Storage Study with a Simulation Agent: A Worked Investigation Based on SPE11

**arXiv ID:** 2612.28434 | [PDF](https://arxiv.org/pdf/2612.28434v1)

**作者:** Jakob Torben `[一作]` (SINTEF), Knut-Andreas Lie `[通讯]` (SINTEF)

**关键词:** `Computational Engineering, Finance, and Science` `AI Code Assistant` `Optimization` `Hyperparameter Search` `Large Language Model` `Agentic AI` `Tabular` `Time Series` `Physics Related`

本文探讨了一项挑战：计算存储研究所需的远不止一个可执行的流动模型，因为研究者必须决定检验哪些假设、组织对比分析、核查数值效应，并随结果的出现不断修正研究问题。作者展示了如何将这项工作中的大量内容委托给在专家监督下运行的、与模拟器相连的语言模型智能体，具体做法是使用 Makker 结合 JutulDarcy，基于 SPE11B 几何模型开展一项合成 CO₂ 存储研究，起点是一份地层示意图、近似物性参数以及十五年的合成监测数据。用户提出主要研究问题并提供方法学指导，而智能体则构建模型、运行模拟并设计后续研究；在一次由用户指定的参数扫描中，筛选出十一个模型，产生了四种不同的运移预测结果，智能体利用这些差异比较了额外的测量指标、检验预测响应的数值稳健性，并建议布设一处空间羽流观测点。当新数据更支持那些在更细网格上未能通过压力筛选的模型时，智能体在不放松筛选标准的前提下启动了局部参数细化，同时还保留了一个预测盖层早期侵入的替代模型，表明现有监测点均无法对该事件提供预警。与隐藏的合成参考结果进行对比后，仍发现存在预测误差，这也限对所拟合模型的解释；该工作整体表明，专家指导可以聚焦于问题提出与方法学决策层面，而智能体则负责开展并执行分析中的大量实质性工作。

---

## 548. RTLStrategist: Task-Adaptive and Revisable Workflow Strategies for Multi-Agent RTL Generation

**arXiv ID:** 2612.28436 | [PDF](https://arxiv.org/pdf/2612.28436v1)

**作者:** Shukai Liu `[一作]` (Shanghai Jiao Tong University), Xinping Guan `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `Generation` `AI Code Assistant` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Text` `Benchmark`

生成寄存器传输级（RTL）代码不仅要求语法正确，还需保持电路接口一致性，并满足位宽、符号性、复位、周期级时序、协议以及存储语义等方面的要求。尽管以EDA为依据的智能体能够利用仿真、综合与形式化反馈来修复RTL，但作者认为其可靠性同样取决于工作流设计——涵盖电路表示、证据获取与语义修复目标——而任务需求与预定义工作流之间的错配会导致证据缺乏诊断性、工具调用冗余或修复方向偏差。为此，他们提出了RTLStrategist，该系统使工作流设计具备任务自适应性，并可依据执行反馈进行修订：一个紧凑的策略规划器（Strategy Planner）负责预测并修订类型化的RTL策略草图（Strategy Sketch），其中编码了语义风险、证据效用、资源、约束与工作流族；而一个更高容量的工作流实现器（Workflow Realizer）则将每条策略映射为类型化的WorkflowSpec，用于在预算约束下编排专用智能体与EDA工具。当执行失败时，EDA证据将引导系统在当前工作流下进行有界的内循环RTL修复，或触发外循环重规划以修订策略并重新生成WorkflowSpec。训练过程结合了用于模式合法初始策略及反馈条件化修订的监督微调，以及带受控字段归因的群体相对策略优化（GRPO-CFA），后者将群体相对的草图级信用分配与来自匹配单字段执行的字段局部化优势相结合。在三个RTL基准测试上，RTLStrategist在所评估的智能体RTL系统中取得了新的最优水平，宏平均Pass@1达到84.11%，比表现最佳的外部多智能体系统基线高出10.16个百分点；在VerilogEval-v2-ext上，其Pass@1达到94.58%，同时原始模型token用量比该基线减少60.4%。

---

## 549. OptLoop: Joint Step-and-Loop Allocation for Looped Diffusion Transformers

**arXiv ID:** 2612.28420 | [PDF](https://arxiv.org/pdf/2612.28420v1)

**作者:** Jin Li `[一作]` (Renxing Intelligence), Chenhui Wu `[通讯]` (Renxing Intelligence)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Diffusion model` `Ordinary Differential Equation` `Image`

循环扩散变换器（Looped-DiT）在每个去噪步中重复共享模块，从而形成两条互补的加速维度：通过速度复用跳步，以及减少循环迭代次数。性能剖析表明，在中等计算预算下，循环之外的固定开销以及近乎直线的中间轨迹使得跳步在单位毫秒误差上远优于循环截断，但当预算紧张、活跃步数很少时，混合循环次数反而变得有利。为利用这一点，作者提出 OptLoop——一种免训练、离线的调度器，它以离散 ODE 误差界为指导，通过对 12 条无标注提示词剖析延迟与速度误差，并在跳步数与训练得到的循环次数上求解精确的马尔可夫动态规划，最终生成静态的 O(1) 查找表，无需任何在线计算。在 Looped-DiT 上，OptLoop 在 GenEval 上以 4.1 倍加速达到与完整深度相当的质量，并较均匀调度、解析式调度与缓存基线最多提升 10 倍；同一调度方案可零样本迁移至 DPG-Bench 及未见过的引导尺度，且该方法可推广至 Surjo-Image 与 SDXSv3。

---

## 550. Rules, Not Roles: Evolving Mechanisms for Collective Search in Multi-Agent MLE

**arXiv ID:** 2612.28492 | [PDF](https://arxiv.org/pdf/2612.28492v1)

**作者:** Jie Wu `[一作]` (Tencent), Jie Jiang `[通讯]` (Tencent)

**关键词:** `Multiagent Systems` `Optimization` `Hyperparameter Search` `AI Code Assistant` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文针对多智能体大语言模型系统在自动化机器学习工程中面临的一个难题：简单地增加智能体数量并不能提升搜索性能，原因在于共享的标量奖励会使提案多样性过早坍缩，而仅将功劳归于最终提交者则会激励信息囤积。作者没有通过工作流设计或通信拓扑设计来演化个体智能体，而是提出一种系统侧的方法，将环境规则本身作为演化的搜索对象。其框架AMMA（Auto Mechanism-Driven Multi-Agent Multi-Agent MLE）借鉴机制设计、信息设计与动态机制设计中的基本原语，通过五个相互耦合的规则维度来定义协作机制：提案、分配、奖励、信息披露与贡献归因。每一轮的规则在工作智能体行动之前即被确定，针对私有审计集的真实代码执行产生可验证的反馈，仅用于更新下一轮的规则，而最终测试集在整个搜索过程中始终不被触碰。在KuaiRec和MLE-Bench-Lite上进行的预算对齐比较实验表明，排名、多样性、共享效率以及可扩展性方面的持续增益均可归因于机制层；当缺少该层时，随着工作智能体数量增加性能反而下降，这说明可演化的机制规则能够诱导集体搜索，并与智能体侧的演化策略形成互补。

---

## 551. Assayer: A Self-Applicable Graph Format for Evolving Multi-Agent Systems

**arXiv ID:** 2612.28472 | [PDF](https://arxiv.org/pdf/2612.28472v1)

**作者:** Jiawen Song `[一作]` (Baidu Inc.), Zhengxin Luo `[通讯]` (Baidu Inc.)

**关键词:** `Software Engineering` `Optimization` `Neural Architecture Search` `Graph Neural Network` `Large Language Model` `Agentic AI` `Graph`

本文针对一种表示方法的需求展开研究——该方法既要刻画多智能体工作流的运行方式，又要标明所提出的修订版本允许改动其中的哪些部分，为此提出了 ITER，一种带有显式编辑面（edit surface）的图格式，以及与之配套的运行时系统 Assayer。ITER 的一个关键特性是自适用性：以 ITER 表达的固定演化器能够以同一格式提出、筛选并评估工作流，且候选修订版本在评估之前可先对照其父版本的允许编辑路径进行校验。在一项受控对比中，两个消费相同已记录模型响应并选择相同路由键的工作流被证明会到达不同的结果，说明该格式具备区分行为变体的能力。作者分析了来自三次五代演化搜索（涵盖仓库修复、图像超分辨率和模型剪枝三类任务）的 15 个经评估的修订版本，发现其中 10 个修订版本改动了提示词以外的组件。在针对同一修复问题的两段录制数据所做的回放实验中，作者比较了一个父工作流与一个具有更高重试上限的修订版本：只有修订版本在两次评审失败后进行了第三次尝试，尽管在每段录制数据上，两个工作流对于是否发布该补丁的判断是一致的。

---

## 552. "Fix This, Please": The Price of Delegating Tasks to the GitHub Copilot Cloud Agent

**arXiv ID:** 2612.28460 | [PDF](https://arxiv.org/pdf/2612.28460v1)

**作者:** Yagut Shakizada `[一作]` (Nara Institute of Science and Technology), Yutaro Kashiwa `[通讯]` (Nara Institute of Science and Technology)

**关键词:** `Software Engineering` `AI Code Assistant` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Text`

本研究考察了将任务委派给 GitHub Copilot 云端智能体的成本与结果：开发者指派一个 issue 并接收一个 pull request，研究据此分析在同一任务中请求类型、成本与后续结果之间的关系。作者使用 AgentLogs 数据集，该数据集将提示词、执行轨迹、token 用量与 pull request 关联起来，涵盖来自 40,565 个公开仓库的 363,624 项智能体任务；作者借助一套源自 IDE 聊天的意图分类体系对请求和后续提示词进行分类，并通过一个经 384 条人工标注提示词验证的大语言模型分类器加以确认。结果显示，开发者主要委派具体的代码工作，其中代码编写（49.4%）和故障报告（21.1%）合计约占任务的七成，而诸如咨询（Inquiry）这类以提问为导向的意图十分少见（4.6%）。代码编写类和委派类请求的合并率最高（分别为 78% 和 79%），而咨询类请求的合并率最低（57%）；总体 77% 的合并率意味着约每四项已解决的 pull request 中就有约一项被拒绝，相比之下 AIDev 上智能体修复的拒绝率为 46%。以输出 token 计量的成本在代码编写类请求中最高（1.74 万），在审查类请求中最低（3,500）；后续轮次会产生某项被引导任务输出 token 的 57%，其中大多是迭代式修改（41.4%），且约有一半的后续提示会触发新一轮纠正，不过多数任务最终能够收敛，仅有 7% 以开发者接管告终。

---

## 553. Time-Optimal Autonomous Racing using Economic and Tuned-Tracking Model Predictive Control

**arXiv ID:** 2612.28455 | [PDF](https://arxiv.org/pdf/2612.28455v1)

**作者:** Matteo Facchino `[一作]` (IMT School for Advanced Studies Lucca), Andrea Carron `[通讯]` (Institute for Dynamic Systems and Control, ETH Zürich)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Computational Efficiency` `Robotic Intelligence` `Ordinary Differential Equation` `Time Series`

自主赛车的实时时间最优控制由于直接最小化时间所带来的计算负担而面临显著的计算挑战；尽管模型预测等高线控制（MPCC）已展现出较强的实际性能，但其代价函数的调参在很大程度上仍依赖启发式方法。本工作从完整多圈比赛的最小时间公式出发，利用其最优解近似重复的行为特征——该特征可通过一个周期性时间最优控制问题来描述——从而开发并通过实验验证了用于时间最优自主赛车的实时周期性模型预测控制方案。随后，所得到的轨道被用于定义一个经济性MPC和一个跟踪MPC，后者的二次代价函数经过专门调参，使其反馈律在经济性MPC的反馈律局部一阶等价。在微型自主赛车平台上的仿真与硬件实验将所提出的控制器与MPCC进行了对比，结果表明所提方法具备实时可行性、具有竞争力的圈速性能以及更高的圈速一致性。

---

## 554. When Can Randomization and Time Forecasts Help Exact Model Comparison?

**arXiv ID:** 2612.28508 | [PDF](https://arxiv.org/pdf/2612.28508v1)

**作者:** Haojun Weng `[一作]`, Hao Fu `[通讯]`

**关键词:** `Machine Learning` `Classification` `Computational Efficiency` `Optimization`

本文研究了在如下设定中随机化与时间预测何时有助于精确的模型比较：两个分类器已对测试集的每一行作出预测，标签按序购买，直至所有补全结果都产生同一个严格胜者或测试集耗尽为止，且每一批次都需等待其最慢的响应。作者考虑最多三个并行任务、其隐藏时长无界的情形，追问随机化何时能够优于事后最优合法服务时间的两倍，并发现一致性的改进恰好在"由两次安全购买到三次的变化"之连续重复长度有界时才成为可能。他们确立了二分类马修斯相关系数（MCC）的紧最坏情形比值为13/7、二分类宏平均F1为2，并表明对MCC而言，在最优的预测误差鲁棒性下，完美的时长预测无法改善该比值，但任何正的松弛量都允许改进。文中还证明，对任意停止规则，阈值策略在精确预测下可保证7/4的比值。在跨13个已归档比较的实证评估中，贪心批处理在标签成本相同的情况下将1,747次串行宏平均F1请求降至591次，不过更强的时间保证并未可靠地缩短服务时间。

---

## 555. One Intent, Many Machines: Context-Grounded, Closed-Loop LLM Orchestration of Heterogeneous Endpoint Fleets Through AI-Free Agents

**arXiv ID:** 2612.28507 | [PDF](https://arxiv.org/pdf/2612.28507v1)

**作者:** Daniel Kwaku Ntiamoah Addai `[一作]` (Prudential Associates), Kingsley Albert Egyir `[通讯]` (Prudential Associates)

**关键词:** `Software Engineering` `Optimization` `AI Code Assistant` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

本设计论文提出了 Switchboard——一个面向对话式、模型无关的异构终端集群编排系统，旨在弥合运维人员意图与"不同机器需要不同命令、参数和软件包"这一现实之间的鸿沟。一个强大的中心大语言模型运行在具备工具调用能力的执行框架内，将每个请求转化为一个执行计划、一个成功判定条件以及针对每个终端的一个闭环流程，而终端自身则运行不含 AI 的轻量代理，负责执行 shell 命令并返回结构化结果。每个终端闭环都建立在三层上下文之上：静态画像、任务执行前刷新的实时状态，以及该终端自身命令与结果的执行历史；该闭环在行动前进行探测，独立于退出码来验证结果，能够从错误中自我纠正，并在满足显式判定条件或达到有界预算时停止。经验证成功的命令会被转化为"配方"，按操作系统、版本和 shell 作为键加以存储以供复用；同时通过带有请求标识符的关联表将响应路由回正确的终端记录，各工作进程之间从不共享上下文，跨终端的问题则由规划器在有界的重新规划轮次中，基于经过模式校验的结构化记录进行推理处理。作者给出了协议、算法、路由与终止性质、一个完整的示例以及评估方案，但明确指出这是一篇设计论文，未报告任何实证结果。

---

## 556. BiLCS: Dual-View Cut Learning with Bipartite-aware Local Conductance for Attributed Bipartite Community Search (Full Paper)

**arXiv ID:** 2612.28501 | [PDF](https://arxiv.org/pdf/2612.28501v1)

**作者:** Dongxuan Ge `[一作]` (Southwest University), Longlong Lin `[通讯]` (Southwest University)

**关键词:** `Social and Information Networks` `Retrieval` `Representation Learning` `Optimization` `Graph Neural Network` `Graph`

本文研究了属性二部图社区搜索问题，该问题旨在检索一个包含用户指定查询节点的紧密子图，同时兼顾属性相似性与跨类型结构紧密性。作者指出已有方法存在两个关键不足：基于规则的方法因依赖预定义标准而缺乏灵活性，而基于学习的方法通常面向单部图，需要对二部结构进行转换，从而削弱了跨类型交互语义，且无法刻画每个新增节点对当前社区结构紧密性的影响。为克服这些问题，作者提出了BiLCS，一个离线—在线的神经框架。在离线阶段，利用结构—属性诱导的高阶随机游走构建稀疏的高阶亲和图，并联合优化两个互补的可微割目标：结构—属性高阶归一化割（Structure-Attribute Higher-order Normalized Cut），用于促进高阶图上的亲和紧致性；以及OrigBip，用于在原始二部关联矩阵上保持结构紧密性，从而使学到的表示能够在任意查询间复用而无需重复的神经传播。在线阶段，采用二部感知的局部电导（BLC）度量来评估每个候选节点对社区紧密性的影响，并结合查询自适应的亲和相关性、局部高阶亲和性以及基于电导的门控机制，实现可靠的社区扩展。在六个属性二部图上与十一种基线方法进行的广泛实验证明了BiLCS的优越性。

---

## 557. Are the Judges Really Listening? Causal Acoustic Grounding for Reliable Long-Audio Evaluation

**arXiv ID:** 2612.28509 | [PDF](https://arxiv.org/pdf/2612.28509v1)

**作者:** Zekai Sun `[一作]` (Beijing University of Posts and Telecommunications), Ya Li `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Artificial Intelligence` `Generation` `Explainability and Interpretability` `Large Language Model` `Audio` `Text` `Multimodality` `Benchmark`

近期，音频-语言模型在长音频任务上展现出较强性能，然而依赖大语言模型作为评判者的标准评测流程存在一个关键的可靠性缺陷：随着生成文本长度增加，生成模型与评判模型都越来越依赖语言模型先验，而逐渐脱离真实的音频内容，从而产生不可信的评测结果。为解决这一问题，作者提出了因果声学锚定（CAG）闭环框架，该框架在生成端与评测端同时强制实现声学锚定。在生成端，CAG采用双流抑制解码策略，当声学影响减弱时自适应地抑制文本先验的主导作用；在评测端，设计了一种置信度指标，通过考察评判模型的输出是否随音频信号中的语义扰动而相应变化来量化其可靠性，并将该指标得分转化为排行榜权重，以降低缺乏真实音频感知能力的评判模型的影响力。实验表明，可靠的长音频评测要求生成与评测双方都锚定于音频信号，且CAG闭环能够有效缓解生成阶段对语言先验的依赖、识别出声学锚定不足的评判模型，并在不可靠评测条件下提升排名稳定性。该框架被视为构建能够反映真实音频能力的长音频基准的一种通用方法。

---

## 558. One prediction, many explanations: evolutionary multi-objective evidence search over discourse units for suicide-risk detection

**arXiv ID:** 2612.28504 | [PDF](https://arxiv.org/pdf/2612.28504v1)

**作者:** Víctor Ramos-Osuna `[一作]` (Universidad Politécnica de Madrid), Alberto Díaz-Álvarez `[通讯]` (Universidad Politécnica de Madrid)

**关键词:** `Computation and Language` `Classification` `Explainability and Interpretability` `Optimization` `Text` `Benchmark`

本文关注社交媒体帖子自杀风险检测器所面临的一项挑战：检测器的预测必须以能够忠实反映模型实际所用信息的证据加以说明；作者指出，现有解释方法大多只返回单一固定长度的解释，且很少在同等计算成本下与基于搜索的替代方法进行比较。作者将面向四级有序风险检测器的证据抽取问题建模为在基本话语单元（EDU）上的三目标搜索问题，同时最小化不充分性、不全面性和解释长度，并采用多目标进化算法求解；单元通过注意力掩码被移除，并引入反事实训练以限制分布外效应。由于帖子较短（EDU中位数为八个），83%的帖子可穷举出精确的帕累托前沿作为真值。在150篇留出的Reddit帖子上，NSGA-II与SparseEA取得了最高的超体积；在可穷举的情形下，NSGA-II能够恢复精确前沿，超出该预算后，NSGA-II的超体积比LIME和并行局部搜索（PLS）高出0.03–0.07，不过当给予八倍预算时，PLS仅在最长的帖子上缩小了这一差距。采用反事实训练后，在具有精确前沿的帖子中，65%至少包含两个近乎不相交的最小充分解释（未采用时为47%），且更接近专家标注的解释虽仍保持充分性，但全面性较低。在ERASER基准Movies任务的100篇长评述上，SparseEA优于NSGA-II和LIME。作者据此认为，基于话语单元的帕累托前沿可为自杀风险检测器提供忠实且可核查的证据，但同时指出此类解释的临床价值仍有待检验。

---

## 559. Filter, Learn, Anchor: Verified Transition Amplification for Recursive Synthetic Data

**arXiv ID:** 2612.28498 | [PDF](https://arxiv.org/pdf/2612.28498v1)

**作者:** Aarav Kulshrestha `[一作]` (AidenAI), Shivank Garg `[通讯]` (Algoverse AI Research)

**关键词:** `Machine Learning` `Data Synthesis` `Data-Centric Learning` `Generation` `Sequential`

当生成器在自身输出上进行递归训练时，会遭受多样性损失，而标准的缓解手段是"减法式"的：由验证器丢弃无效样本。本工作探索了一种"建设性"的替代方案，称为已验证状态转移放大（verified transition amplification）：由一个学习得到的转移模型逐步扩展已有状态，由符号规则引擎对每一步进行认证，并将由此产生的新状态加入生成器的训练数据。在一项预注册的黑白棋（Othello）研究中，涵盖7个随机种子和60轮递归训练，对真实局面进行放大保留了生成器对留出人类局面的完整覆盖（保留率为1.01），在匹配于真实数据重放的非劣效性的同时，还额外引入了新的已验证状态；而仅依赖减法式门控的同一生成器只保留了0.64。然而，对生成器自身产生的棋盘进行放大暴露出一种逐步验证无法察觉的失效模式：每一个单独的步骤都是精确的，真实性也得以维持，但随着数据沿博弈的"时间之箭"漂移至残局局面，覆盖率坍缩至0.37，这否证了"放大将普遍提升多样性"这一主要假设。对该前推动力的精确核算重构了训练池中观察到的分布偏移，后续实验（7个和3个种子）表明这种漂移难以消除——反向走子只是把坍缩推移到了开局阶段，而精确的Metropolis-Hastings校正虽能阻止漂移，却未能恢复已坍缩的分布。核心结论是：尽管验证保证了每一个单独步骤的正确性，但放大的起点决定了整体分布能否得以存续。

---

## 560. Merge Once, Then Distill: Rethinking When to Use Expert Weights in Multi-Teacher On-Policy Distillation

**arXiv ID:** 2612.28478 | [PDF](https://arxiv.org/pdf/2612.28478v1)

**作者:** Yongxian Wei `[一作]` (Tsinghua University), Li Shen `[通讯]` (Sun Yat-sen University)

**关键词:** `Artificial Intelligence` `Knowledge Distillation` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Mixture of Experts` `Text`

多教师在线策略蒸馏（MOPD）旨在将多个领域专家模型的能力整合到单一模型中，但现有方法在从监督微调模型出发时收敛缓慢，且难以完整恢复专家性能。作者重新考察了在MOPD过程中何时应使用专家权重，发现对专家权重进行强初始合并可使常规MOPD在训练早期即超越完全训练的基线模型；然而，这种强初始化也带来了新问题——当合并后的模型已经匹配或超过其教师模型时，直接模仿会给有效回复赋予负向优势，从而削弱这些已有优势。为解决这一问题，作者提出了合并引导式MOPD（Merge-Guided MOPD），该方法以合并模型初始化学生模型，并将该合并模型复用为在线参考模型，使学生既能识别自身薄弱环节加以学习，又能保留已有优势；其具体设计包括融合合并后词元偏好的领域专用代理教师、保留专家停止行为的停止校正，以及对已验证的学生回复降低惩罚的选择性降权。在SmolLM3-3B和Qwen3-4B上的实验表明，从强合并模型出发，仅需25步常规MOPD即可超越完全训练的最先进方法Open-MOPD和IM-MOPD，实现8倍和4倍的步数加速；而Merge-Guided MOPD最终平均性能恢复率分别达到102.49%和99.96%，较Open-MOPD和IM-MOPD分别高出14.31和11.02个百分点。

---

## 561. Thin Concurrent Games in Logical Form

**arXiv ID:** 2612.28457 | [PDF](https://arxiv.org/pdf/2612.28457v1)

**作者:** Victor Blanchi `[一作]` (Laboratoire d'Informatique et Systèmes), Simon Forest `[通讯]` (Laboratoire Lorrain de Recherche en Informatique et ses Applications)

**关键词:** `Logic in Computer Science`

关系模型及其扩展在指称语义学中已被广泛研究，它们通过非幂等交类型系统或λ项的泰勒展开提供了句法表示，但这类模型仅记录完全计算的痕迹，无法对随时间推进的部分计算加以刻画。博弈语义模型能够处理时间，但其组合结构更为复杂，难以给出句法表示。本文给出了PCF在稀疏并发博弈（thin concurrent games）模型中解释的句法表示，该模型包含了PCF在许多传统模型中的解释。作者提出了一种刚性交类型系统，它为任意项关联一个近似项的广群（groupoid），并配备一个用于刻画时间的偏序。其主要结果是：该广群以及类型的相应广群，与表示稀疏并发博弈解释的类似有序广群相一致。为建立这一联系，作者引入了一个新的中间模型——有序稀疏跨度（ordered thin spans），它在Clairambault与Forest最近提出的稀疏跨度的基础上，在状态及其对称性上均添加了偏序，从而实现了对时间的刻画。

---

## 562. GFM-UIB: Unlearning for Graph Foundation Models via Information Bottleneck

**arXiv ID:** 2612.28435 | [PDF](https://arxiv.org/pdf/2612.28435v1)

**作者:** Junhua Shi `[一作]` (Beihang University), Jianxin Li `[通讯]` (Beihang University)

**关键词:** `Machine Learning` `Safty and Privacy` `Knowledge Distillation` `Representation Learning` `Graph Neural Network` `Contrastive Learning` `Graph`

图基础模型（GFMs）缺乏遗忘能力，这限制了其在隐私敏感场景中的部署。为解决这一问题，GFM-UIB框架利用信息瓶颈（Information Bottleneck）原理实现图遗忘，构建了一个在遗忘已删除数据与保留数据效用之间进行权衡的目标函数。具体而言，GFM-UIB通过构造一个可证明能够控制该互信息的对比代理目标，最小化已删除数据与模型表示之间的互信息，从而为减少残余信息泄露提供保证；同时，它通过知识蒸馏对剩余节点进行锚定，以防止表示空间被破坏，从而保持模型效用。出于效率考虑，该框架仅在受影响的域中更新低秩适配器，而非修改共享骨干网络。在7个数据集上的大量实验表明，GFM-UIB在遗忘有效性和下游效用保持两方面均优于5种最先进的图遗忘基线方法。

---

## 563. When Predicting the Environment Hurts Control: Loss Normalization and Target Alignment in Multi-Turn LLM Agents

**arXiv ID:** 2612.28456 | [PDF](https://arxiv.org/pdf/2612.28456v1)

**作者:** Zihang Yu `[一作]` (Peking University), Lai Wei `[通讯]` (Dalian University of Technology)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

本文研究了在多轮大语言模型智能体中，将环境观测与动作一并预测为何会显著削弱闭环控制性能，并确定了决定观测监督究竟有益还是有害的两个关键因素：跨非对称词元长度的损失归一化，以及监督目标与已执行动作的对齐程度。作者解释说，序列级词元池化会按长度比例使观测在损失中被过度加权，当动作交叉熵尚未饱和时，被放大的、近乎正交的观测梯度会通过 AdamW 共享的二阶矩挤占动作更新；此外，即使动作拟合已趋于饱和，未对齐或高意外度的观测目标仍会损害执行效果或动作合法性。在 ScienceWorld、ALFWorld 和 InterCode-SQL 上的开发性实验中，将动作与观测的平均方式解耦可在长观测条件下恢复控制，并避免严重的强化学习漂移和畸形语法。在 1,509 个预注册的封闭任务上，池化损失使 ScienceWorld 的三种子成功率下降 14.05 个百分点，而对齐目标在未见过的 SQL 数据库上比同库错配目标高出 4.48 个百分点，尽管其余三项对比不显著。作者建议，有效的联合监督应采用解耦的词元平均与因果对齐的观测目标相配合。

---

## 564. Label-Free Adaptation of Indic Printed OCR

**arXiv ID:** 2612.28429 | [PDF](https://arxiv.org/pdf/2612.28429v1)

**作者:** Akash Manna `[一作]` (International Institute of Information Technology, Hyderabad), C. V. Jawahar `[通讯]` (International Institute of Information Technology, Hyderabad)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Domain Adaptation` `Data-Centric Learning` `Image` `Text`

本文研究了印度文字光学字符识别（OCR）在模型遇到未见字体、印刷质量退化或复杂背景（这些情况在历史文献和低资源档案中十分常见）时出现严重性能下降的问题，而在这类场景中标注新的训练数据成本高昂且往往不可行。作者提出了一种无需标签的自适应框架，完全不需要人工标注，采用迭代式半监督训练流程：从预训练的OCR模型出发，利用大规模无标签词-图像语料库中高置信度的伪标签逐步优化模型，并借助基于置信度的筛选机制过滤噪声预测，从而在图像严重退化的条件下仍能实现有效的领域自适应。据报告，自适应后的OCR系统在涵盖多种印刷字体和多种印度文字语言的退化历史文献上表现出优越性能。该方法被定位为能够在不同领域和档案条件下实现可扩展、高效率的OCR自适应，且无需人工标注，因而特别适用于多语言、资源受限环境下的大规模数字化项目，所有代码和模型将公开发布。

---

## 565. One-Shot Transfer of a Physics-Structured SOA Gain Model Across Bias Current and Temperature

**arXiv ID:** 2612.28480 | [PDF](https://arxiv.org/pdf/2612.28480v1)

**作者:** Agastya Raj `[一作]` (Trinity College Dublin), Marco Ruffini `[通讯]` (Trinity College Dublin)

**关键词:** `Networking and Internet Architecture` `Domain Adaptation` `Physics Related`

本工作通过实验验证了一种基于物理结构的半导体光放大器（SOA）增益模型，该模型仅需单次测量光谱即可泛化至不同工作条件。该模型在20–65 °C温度范围和300–900 mA偏置电流范围内进行了测试，在多种信道负载条件下实现了0.38 dB的中位误差。作者报告称，该误差比高斯过程回归所得误差低三倍，证明了在增益模型中嵌入物理结构对于跨偏置电流和温度条件的一次性迁移具有优势。

---

## 566. Checking the Statistics Before the Sum: A Statistics-Aware Fault Check for One-Shot Federated Ridge Classification

**arXiv ID:** 2612.28445 | [PDF](https://arxiv.org/pdf/2612.28445v1)

**作者:** Saqib Hussain Bangash `[一作]` `[通讯]` (FAST NUCES), Saqib Hussain Bangash (FAST NUCES)

**关键词:** `Artificial Intelligence` `Classification` `Federated Learning` `Anomaly Detection` `Time Series`

本文研究了一轮式联邦岭分类（以 MiniFed2RC 为代表，客户端上传岭充分统计量、服务器仅作简单求和）所面临的脆弱性：恶意客户端可以缩放其矩阵、翻转标签，或上传与任何有界特征集都不一致的格拉姆矩阵，而由于没有后续轮次可供恢复。作者提出了一种置于聚合求和之前的统计量感知故障检测机制，分两个阶段运行：首先检验各客户端的矩阵在有界 MiniRocket 特征条件下是否可行（包括半正定性），随后将类条件特征均值与非对角格拉姆相关性与各客户端间的稳健中位数进行比较，并额外引入一个联合层，用于强制两个矩阵之间的舒尔可行性与类别数量一致性。客户端会被以完整权重保留、降权或被拒绝，并记录拒绝原因，且该方法无需事先知晓恶意客户端的数量。在 21 个开发阶段未使用的 UCR 数据集上（十个客户端、五个随机种子、20% 恶意客户端），基础检测在五种主要攻击条件下取得 66.90% 的准确率，优于 Krum 的适配版本（65.63%）和谱滤波（65.45%），并接近已知应剔除哪些客户端的 oracle（67.30%）；在无恶意客户端时，该检测仅造成 0.12–0.30 个百分点的准确率损失。在另外 15 个未使用过的数据集上，联合层在 2,250 个诚实客户端中产生零误报，并将五种主要攻击下的准确率从 72.84% 提升至 74.00%，接近 74.46% 的 oracle。该防御在客户端数为 20、50 和 100 时同样表现良好，在多变量 UEA 特征上，非独立同分布的标签翻转攻击下达到 71.08%，而 oracle 为 71.09%。

---

## 567. AGENTDIVER: Auditing LLM Agent Execution from a Program-Analysis Perspective

**arXiv ID:** 2612.28485 | [PDF](https://arxiv.org/pdf/2612.28485v1)

**作者:** Jincheng Wang `[一作]` (Ant Group), Zhuohua Li `[通讯]` (Guangzhou Institute of Technology, Xidian University)

**关键词:** `Programming Languages` `Safty and Privacy` `Computational Efficiency` `Anomaly Detection` `Large Language Model` `Agentic AI` `Text` `Graph`

自然语言指令（如标准操作流程、可复用技能和安全性策略）已成为编程大语言模型智能体的主要方式，但智能体对这些指令的执行具有随机性，常常跳过前置条件、错误应用约束，或执行伪装过的恶意行为。为解决这一问题，有研究采用程序分析的视角，将自然语言指令视为计算机程序、将大语言模型智能体视为其解释器，从而把智能体审计任务形式化为程序分析问题。由此构建的系统 AgentDiVer 可将非结构化指令一次性编译为共享的智能体控制流图（ACFG），作为统一的中间表示，在静态审计、运行时审计和事后审计等场景中对其执行控制流与数据流分析，包括污点分析和程序切片。在运行时策略违规检测等四类新兴智能体审计任务上的评估表明，AgentDiVer 取得了一流的审计效果，同时在一次性编译之后将下游审计延迟降低了 74.7%、词元成本降低了 51.8%。作者还指出，该框架可便捷地扩展到其他智能体审计场景和程序分析技术。

---

## 568. How is AI Relevant to My Future Career? Students' Perceptions of AI Capabilities, Limitations, Ethics, and Human-AI Collaboration Across Career Fields

**arXiv ID:** 2612.28477 | [PDF](https://arxiv.org/pdf/2612.28477v1)

**作者:** Kexin Bella Yang `[一作]` (University of Pennsylvania), Shiyan Jiang `[通讯]` (University of Pennsylvania)

**关键词:** `Human-Computer Interaction` `Text` `Review/Survey Paper`

本研究考察了青少年如何看待人工智能与其未来职业的相关性，分析了在美国五所学校开展的、为期两小时的人工智能课程前后收集的399名7至12年级学生的问卷回答。学生需就人工智能与七个职业领域之间的关联程度进行评分，并对自身正在考虑的职业领域撰写关于人工智能所扮演角色的书面说明。结果显示，课程结束后学生的总体评分变化不大，其中降幅最大的是科学、技术、工程与数学领域。学生的书面说明揭示出其对人工智能适当角色的看法因领域而异：考虑从事商业和STEM领域职业的学生通常设想人工智能可承担广泛的角色，且较少设定限制；而倾向于医疗、艺术、技术工种以及面向公众服务领域的学生，则在患者照护、创意性写作、动手操作以及影响他人的决策等方面划出了更为清晰的界限。在所有领域中，学生都表达出一种双重视角，既指出人工智能能够有所贡献的部分，也指出应由人类来完成的工作。作者建议，人工智能素养教育应帮助学生批判性地评估人工智能与其未来意向职业的相关性。

---

## 569. Probabilistic Estimation of Vehicle Speed for Autonomous Vehicles using Deep Kernel Learning

**arXiv ID:** 2612.28453 | [PDF](https://arxiv.org/pdf/2612.28453v1)

**作者:** Esa Apriaskar `[一作]` (University of Sheffield), Lyudmila Mihaylova `[通讯]` (University of Sheffield)

**关键词:** `Machine Learning` `Autonomous Driving` `Tabular`

尽管已有传感器数据可用，准确测量运动车辆的速度仍然是自动驾驶车辆感知系统面临的一项重大挑战。本文采用深度核学习（Deep Kernel Learning, DKL）方法，将高斯过程回归与深度神经网络相结合，作为一种非参数方法，利用现实场景中可获取的其他仿真数据来估计车辆速度。该方法在单环形交通仿真环境中进行了实验评估，场景中一辆自动驾驶车辆与人类驾驶车辆并行行驶。研究表明，DKL方法显著提升了速度估计的精度和置信度：在使用525个和3000个训练数据点时，均方根误差（RMSE）分别改善了64.58%和50%，并且优于传统高斯过程方法——后者在大规模数据集下会出现性能下降的问题。

---

## 570. One Space, Dynamically Many Detectors: OOD and Few-Shot Detection of Adversarial Inputs to VLA Policies, Toward Self-Evolving Robot Defenses

**arXiv ID:** 2612.28459 | [PDF](https://arxiv.org/pdf/2612.28459v1)

**作者:** Jonathan Brokman `[一作]` (Fujitsu Research of Europe), Roman Vainshtein `[通讯]` (Fujitsu Research of Europe)

**关键词:** `Robotics` `Anomaly Detection` `Adversarial Attack` `Robotic Intelligence` `Vision-Language-Action Model` `Image` `Multimodality`

视觉-语言-动作（VLA）策略易受对抗补丁、像素扰动、恶意指令和后门触发的攻击，其中执行中期的攻击尤为危险，可能造成不可逆的物理损害。现有防御手段面临两难权衡：分布外（OOD）检测器能够识别未见过的威胁，而有监督检测器虽能识别已知攻击，却需要标注数据、持续维护以及部署延迟。为解决这一问题，作者提出了一个统一检测框架，该框架在策略的内部激活空间中运行，无需训练单独的分类器即可立即适应新观察到的攻击。该方法利用了一个机理层面的观察：在分布外敏感子空间中，激活值在正常执行期间方向基本随机，而攻击发生时则会诱导出跨回合、跨任务一致的方向，由此可实现少样本方法——动态识别攻击诱导方向，并将其存储于一个可复用的方向库中，该库由经过验证的告警构建而成，无需人工标注训练数据。在多种VLA策略和攻击类型上的评估表明，该方向库相比初始的OOD基线显著提升了检测效果，检测率达到82%–97%，同时保持零执行延迟。

---

## 571. Operator representations of maximal-update limits for neural networks and pathwise continuous couplings with uniform error bounds on compacta

**arXiv ID:** 2612.28452 | [PDF](https://arxiv.org/pdf/2612.28452v1)

**作者:** Frederick Altrock `[一作]` (University of Münster), Steffen Dereich `[通讯]` (University of Münster)

**关键词:** `Machine Learning` `Optimization`

本文在整个输入域上构造了以最大更新参数化（μP）训练的神经网络的无限宽度激活场，并证明了在紧输入集上一致成立的有限宽度耦合结果。所考虑的神经网络采用高斯初始化，并具有固定的有限有向无环结构。所有输入与训练步上的极限激活的联合分布在各隐藏结点上分解。前向场存在关于输入为 C¹ 路径的版本，而后向场存在关于输入连续、关于后向信号线性的版本。该构造为每条隐藏边的每个方向赋予一个独立的等测度高斯映射，其中每个方向的初始传输算子为其高斯映射与反方向映射的缩放伴随之和，该伴随项用于刻画反向传播中复用同一权重矩阵所引起的依赖关系。在正则性与宽度比假设下，有限网络通过一个单一的耦合与完整极限激活的相互独立的副本（每个隐藏神经元对应一个副本）相耦合，该耦合在任意紧输入集上一致地控制归一化的前向与后向激活误差。有限网络的输出在该紧集上一致接近于一个确定的 C¹ 函数，并且对每个固定的训练步长与误差容限，失败概率关于最小隐藏宽度呈拉伸指数小。

---

## 572. Variance Versus Relevance in Class Activation Maps

**arXiv ID:** 2612.28433 | [PDF](https://arxiv.org/pdf/2612.28433v1)

**作者:** Ahmet Haydar Ornek `[一作]` (Huawei), Murat Ceylan `[通讯]` (Konya Technical University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Object Detection` `Explainability and Interpretability` `Convolutional Neural Network` `Image`

本研究考察了何种条件下，由卷积特征图的主导主成分所得到的类激活图可以被合理地解释为指示物体位置，尽管其构造过程中并未涉及任何类别信息。作者证明，ReLU之前的Grad-CAM图可精确分解为激活值各主成分的加权和，权重为各主成分在类别梯度上的投影，由此揭示出主导成分仅由方差大小决定，而每个成分对Grad-CAM的贡献则取决于其与类别的相关性；因此，只有当方差最大的成分同时也是与类别最相关的成分时，两种图才预期一致。该条件在一个理想化的双源模型中被形式化，并在合成数据上得到验证。在Pascal VOC 2007和MS COCO 2017上使用四个ImageNet预训练的CNN所做的实验表明，该条件在约四分之三的VOC图像对上成立，而在COCO图像对上仅有一半成立；并且在VOC上，当该条件被违反时，基于方差的图的指向准确率从84–87%下降至34–38%。此外，研究还表明，在ReLU之前进行中心化等价于以图的空间均值作为阈值对其进行二值化，而这种变换会使基于能量的定位指标与基于边界框的定位指标朝相反方向变化。

---

## 573. Label-Efficient Driver Behavior Assessment through Self-Supervised Multiscale Learning from Smartphone Inertial Signals

**arXiv ID:** 2612.28500 | [PDF](https://arxiv.org/pdf/2612.28500v1)

**作者:** Mohammad Mahdi Bejani `[一作]` `[通讯]` (Amirkabir University of Technology), Mohammad Mahdi Bejani (Amirkabir University of Technology)

**关键词:** `Machine Learning` `Representation Learning` `Autonomous Driving` `Data-Centric Learning` `Transformer` `Auto Encoder` `Time Series` `Sequential`

本文针对标签高效的驾驶行为评估难题，提出了一种两阶段自监督框架，利用智能手机惯性信号（此类信号无需行程级评分即可采集）。该框架首先对Transformer进行预训练，使其预测被掩码的加速度计与陀螺仪片段的多尺度小波系数，随后丢弃解码器，并将编码器迁移适配至由专家评分的驾驶行程。作者在五种标注预算下比较了冻结特征与全量微调的效果，并在一个合成幅值估计任务（仅使用十个训练标签）上进行评估，发现在更新次数相同的条件下，小波预训练所得的平均绝对误差为25.99，而有监督从头训练为26.10，原始信号重建为25.58。值得注意的是，相对于从头训练的优势方向在不同标注预算和随机种子间存在波动，表明小波预训练带来的收益并非始终为正。作者还明确了按驾驶员划分的评估协议，以检验该预训练方法能否减少驾驶评估所需的人工评分数量。

---

## 574. PACE-Bench: Evaluating Large Language Models on Exercise Science Reasoning and Safe Clinical Exercise Prescription

**arXiv ID:** 2612.28470 | [PDF](https://arxiv.org/pdf/2612.28470v1)

**作者:** Chao Zhang `[一作]` (Speediance), Jiahao Liang `[通讯]` (Speediance)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data` `Benchmark`

安全运动指导要求大语言模型同时具备运动科学推理、医学风险分诊和可执行方案设计能力，而静态选择题考试允许猜测取巧，累加式评分标准则可能掩盖不安全建议。为此，本文提出PACE-Bench双轨评测体系：轨道一从953道专家编制的选择题中派生出1,111个无捷径变体，概念完全相同，用于考察开放式术语回忆、剂量计算、相近选项辨析、缺失前提识别与多步推理；轨道二涵盖100次咨询场景，划分为常规方案、调整方案、需医学许可后延期、立即拒绝四个临床风险等级，评分采用二元安全性与合规性门控——凡出现硬性安全违规或缺少必需的单轮动作即判为零分——并辅以经跨模型家族验证的三模型评审团，按百分制五模块评分细则打分。作者评测了来自三个模型家族、两代模型的六个模型（Gemini-4-Carbon、GPT-6.2-sol、DeepSeek-V4.1-Flash、Gemini-3.7-Flash、GPT-5.5和DeepSeek-V4-Pro），结果显示去除选项后同概念准确率最多下降30.1个百分点，证实了捷径取巧问题的存在。在轨道一中，Gemini-4-Carbon领先GPT-6.2-sol达11.24个百分点，但在轨道二中反而落后4.03个百分点。DeepSeek-V4.1-Flash（89.22分）和GPT-5.5（88.56分）获得最高的原始处方评分，却在高风险场景中给出未经授权的训练方案，而经门控评分后GPT-6.2-sol以87.85分居首。可执行剂量设定与随访监测仍是六个模型共同的瓶颈。该评测框架本身也得到验证：要求逐字引用可将100个合规对照样本的误拦截率降至0.0%，盲态专家验证在±1分范围内的一致性达98.0%（49/50，平均绝对误差0.270），总体安全性一致率为79.2%（19/24），严重漏判为0/15。

---

## 575. CloudCLIP: Leveraging Point Clouds for Geolocalization of Images

**arXiv ID:** 2612.28410 | [PDF](https://arxiv.org/pdf/2612.28410v1)

**作者:** Noah Oberweis `[一作]` (University of Luxembourg), Radu State `[通讯]` (University of Luxembourg)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Autonomous Driving` `Transformer` `Contrastive Learning` `Vision Language Model` `Image` `Multimodality` `Point Cloud` `Benchmark`

本工作研究了在地面级、非全景图像查询场景下，三维激光雷达（LiDAR）点云能否作为比二维图像更鲁棒的地理定位目标——在该场景中，由于外观、光照和季节变化，现有方法的表现仍明显逊于全景设定。作者提出了CloudCLIP，一种对比式的图像到点云检索框架，并在卢森堡全国范围（约2600平方公里）内构建了一个多模态基准数据集，同时包含一个城市子集（卢森堡市，约43平方公里），在城市和全国两个尺度上将地面图像与机载激光雷达扫描及卫星影像进行配对。在两个地理尺度、六种图块配置下的评估表明，点云检索在细粒度条件下表现最佳：在50米图块尺度上，相较于经过微调的卫星基线，其R@1从3.7%提升至5.5%，定位误差中位数从1191米降至420米；不过在国家级尺度上，卫星图库仍保持优势。增加点云预算和批大小可以缩小较大尺度上的差距；作者进一步提出TriCLIP，利用点云作为地面视角与卫星视角之间的共享几何锚点以进行辅助多模态训练，这一三模态变体在1000米图块尺度上将零样本跨域检索的R@1从0.9%提升至6.9%，与经过微调的卫星基线相当。代码、训练脚本和数据集构建工具均已公开发布。

---

## 576. Region-of-Interest Warping for Efficient Semantic Segmentation of Driving Scenes

**arXiv ID:** 2612.28637 | [PDF](https://arxiv.org/pdf/2612.28637v1)

**作者:** Timo Bartels `[一作]` (Technische Universität Braunschweig), Tim Fingscheidt `[通讯]` (Technische Universität Braunschweig)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Object Detection` `Autonomous Driving` `Computational Efficiency` `Convolutional Neural Network` `Transformer` `Image` `Benchmark`

本文针对驾驶场景语义分割中对每个像素施加统一计算量的低效问题展开研究，指出分割误差在空间上分布并不均匀，而是集中在地平线附近，原因在于该区域目标尺寸较小且类别先验分布更为均匀。作者提出了一种地平线对齐的图像扭曲（warping）预处理方法，在地平线附近的高误差区域保留高分辨率，同时对低误差区域进行空间下采样，从而在大致保持平均交并比（mIoU）性能的同时降低深度神经网络的计算复杂度（FLOPs）。该方法与网络架构无关，既适用于卷积神经网络也适用于Transformer，并且无需在扭曲后的表示上进行训练或微调即可使用，当然微调也是一种可选方案。在Cityscapes、KITTI和A2D2等自动驾驶基准数据集上的评估表明，该方法在Cityscapes上于mIoU相当的情况下最多可减少71%的FLOPs，并在NVIDIA A100 GPU上实现最高56%的吞吐量提升；作者还展示了该方法可推广至语义分割之外的全景分割与目标检测任务。据报道，所提出的感兴趣区域扭曲方法在密集预测任务上比当前最先进的剪枝方法更为有效，同时仍可与剪枝结合使用。

---

## 577. Policy-Guided Latent Subgoal Learning for Hierarchical Offline Multi-Agent Goal-Conditioned Reinforcement Learning

**arXiv ID:** 2612.28626 | [PDF](https://arxiv.org/pdf/2612.28626v1)

**作者:** Shiyi Yang `[一作]` (Zhejiang University), Zhifeng Zhao `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Representation Learning` `Robotic Intelligence` `Optimization` `Reinforcement Learning` `Sequential` `Benchmark`

本工作针对 HIQL-CTDE 中存在的表征监督缺口问题。HIQL-CTDE 是一种面向离线协作多智能体场景的分层目标条件强化学习方法，采用集中式训练与分布式执行范式，但在分层策略优化过程中，集中式价值学习无法为各自独立的局部子目标编码器提供监督，因为这些编码器的输出在优化时被截断（detach）。所提出的方法——策略引导的潜在子目标学习（Policy-Guided Latent Subgoal Learning，PGLS）——通过结合集中式目标条件优势加权回归与自底向上的低层策略引导来连接上述组件：在训练阶段，由未压缩的局部观测对所学习得到的参考策略引导潜在子目标条件策略，使其保留与动作相关的行为信息，而在执行阶段仍保持完全分布式。在 MangoBench 中 AntMaze 与 AntSoccer 两套测试环境的全部 45 种配置上开展的实验表明，PGLS 相较于 HIQL-CTDE 有显著提升，并且与具有代表性的离线多智能体目标条件强化学习基线方法相比也表现更优。

---

## 578. Radio-Haptic Bimodal Protocol for Integrated Robotic Communication Networks

**arXiv ID:** 2612.28625 | [PDF](https://arxiv.org/pdf/2612.28625v1)

**作者:** Peini Yi `[一作]` (State Key Laboratory of Integrated Services Networks, Xidian University), Wenchi Cheng `[通讯]` (State Key Laboratory of Integrated Services Networks, Xidian University)

**关键词:** `Networking and Internet Architecture` `Robotic Intelligence` `Optimization` `Multimodality`

本研究聚焦于将触觉通信融入无线机器人网络所面临的挑战：由于消息往往在触发其产生的物理条件已经发生变化之后才到达，通信的时效性成为关键难题。作者提出了一种无线—触觉双模态协议，其中接触提示在请求、确认和中断联合动作方面承担明确功能，并通过一个网关将这些本地交互与远程队友相连，同时将有效性限制信息带入无线排队、重传和执行环节。在仿真的协作抬举任务中，该协议在满足相同任务要求的前提下将无线传输时间缩短了约70%。其他仿真结果表明，当撤销的命令被取消或中断消息获得优先处理时，远程投递延迟更短、误启动次数更少。作者认为，这些发现有助于推动无线协议的设计考虑命令是否仍然授权某一动作，而不仅仅是其投递截止时间；同时指出，人类对这些提示的解读方式以及在无线协议栈中的具体实现，仍是迈向实际部署的关键步骤。

---

## 579. A Benchmarking and Evaluation Framework for Measuring the Performance of Large Language Models in Open-Ended Medical Question Answering

**arXiv ID:** 2612.28533 | [PDF](https://arxiv.org/pdf/2612.28533v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Generation` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data` `Benchmark`

本文聚焦于评估大语言模型（LLM）在面向患者的开放式医疗问答任务中的表现所面临的挑战，指出现有评估方法往往依赖狭窄的基准数据集和有限的自动评估指标，无法充分刻画模型的推理质量、事实正确性以及不确定性表达能力。作者构建了MedicineQuAD基准数据集，该数据集包含17,592组开放式问答对，源自澳大利亚治疗用品管理局（TGA）发布的官方药品信息，覆盖1,466种不同药物，每种药物设有六个标准化的面向患者的问题，并配有简短和详尽两种专家参考答案。基于该基准，作者在统一的零样本提示设置下评估了16种被广泛使用的大语言模型，涵盖仅解码器架构和编码器—解码器架构，并采用14种互补的词汇与语义评估指标对模型输出进行评价，这些指标旨在从多个维度衡量答案质量。实验结果表明，尽管现代大语言模型能够生成流畅的回复，但许多模型在领域专业性、事实一致性和安全关键推理方面仍存在局限，这凸显了为在医疗健康信息应用中安全部署基于大语言模型的系统而建立严格的、立足专业领域的基准评估框架的必要性。

---

## 580. Agent-Centric Scene Initialization and Future-Replacement Policy Optimization for Realistic Traffic Simulation

**arXiv ID:** 2612.28604 | [PDF](https://arxiv.org/pdf/2612.28604v1)

**作者:** Ke Guo `[一作]` (Nanyang Technological University), Chen Lv `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Data Synthesis` `Reinforcement Learning from Human Feedback` `Flow-based Model` `Reinforcement Learning` `Sequential` `Benchmark`

本研究针对自动驾驶测试中真实场景初始化与闭环行为仿真的难题。现有的场景初始化方法在自车坐标系下预测所有位姿，容易导致车辆重叠和车道错位。为克服这一问题，作者提出了以智能体为中心的流匹配（Agent-Centric Flow, ACF）场景初始化方法，它在每个智能体自身的局部坐标系下预测其位姿，以更好地学习局部关系，并将碰撞引导应用于物理状态。在行为仿真方面，作者发现近期的策略微调方法对一次推演（rollout）中的所有动作赋予相同的信用分配，这意味着一次碰撞可能会不公平地惩罚无关的智能体。为此，他们引入了未来替换（future-replacement, FR）信用分配方法：通过将执行动作的智能体的未来统计量替换为其在其他推演中的均值并重新计算奖励来评估每个动作，无需引入评论网络或额外的仿真开销。ACF 在几乎所有初始场景指标和全部闭环指标上均优于当前最先进的场景初始化方法。基于 SMART 并使用 FR 微调的策略在 Waymo Sim Agents 基准上取得了最先进的真实性表现，且该整体仿真器在 Waymo 场景生成基准的闭环方法中排名第一。

---

## 581. Is this chatbot trustworthy? How motivated reasoning and attitudes towards AI affect perceptions of AI-attributed information about politics

**arXiv ID:** 2612.28512 | [PDF](https://arxiv.org/pdf/2612.28512v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Large Language Model` `Text`

人工智能聊天机器人作为政治信息来源的使用日益增多，引发了人们的担忧：其个性化特征和对反馈的敏感性可能会放大政治动机性推理，即依据自身意识形态来解读新信息的倾向。这项预注册的在线实验招募了591名瑞士参与者，考察用户是否会依据自身的政治信念来评价由人工智能提供的有关移民议题的信息。研究发现，动机性推理会影响人们对人工智能回应的感知：参与者更赞同与自身态度一致的回应，并将其评定为更为客观，尽管这些效应在不同实验条件之间并不对称。研究还揭示了认知因素所发挥的微妙作用：倾向于付出认知努力会放大动机性推理，但同时也总体上与对人工智能回应更为怀疑的感知相关联。此外，对人工智能所赋予政治信息的感知在很大程度上取决于人们对人工智能本身的态度，那些信任聊天机器人并自认为更了解其运作方式的用户，无论具体回应是否符合其意识形态立场，都倾向于给予更有利的判断。

---

## 582. When Is Accuracy Enough? Verifiers as Replacements versus Verifiers as Tests under Correlated AI Experts

**arXiv ID:** 2612.28564 | [PDF](https://arxiv.org/pdf/2612.28564v1)

**作者:** Md Shihabul Islam Shovo `[一作]` (NIMISHES Lab), Guanghui Wang `[通讯]` (Toronto Metropolitan University)

**关键词:** `Machine Learning` `Classification` `Anomaly Detection` `Computational Efficiency` `Data-Centric Learning` `Large Language Model` `Mixture of Experts` `Image` `Text` `Biomedical Data` `Benchmark`

本研究提出的问题是：在将初始预测器与需付出代价的验证器相结合的AI系统中，鉴于各专家之间的错误存在相关性，仅凭准确率是否足以用于选择验证器。作者认为答案取决于验证器输出的使用方式：当系统在出现分歧时采纳验证器的答案时，状态条件下的期望损失即已充分，该问题可归约为代价敏感的学习延期问题；而当分歧触发弃答或升级时，验证器实际上充当一项检验，其价值取决于它对初始系统错误的敏感度及其误报率，且在多分类任务中该敏感度由一个一致性错误率所决定，而仅凭正确率类指标无法识别该量。为在错误罕见的情形下估计这些特性，作者提出了共享可检测性模型（Shared-Detectability Model，SDM），该模型仅利用集成数据学习初始系统的风险，用共享可检测性函数上的四个参数表示每个验证器，通过贝叶斯更新纳入新的验证器，并在训练用验证器拒绝共享结构假设时回退到独立估计。在MMLU-Pro上结合十一个语言模型的实验中，考虑一致性错误的估值方法相比最强的基于能力的学习器，每1000个问题可提升净收益6.8，且随着数据量增长该差距依然存在；在RSNA放射影像任务中（分歧会将阅片升级给放射科医生），SDM仅用100个标注病例即可纳入一个留出验证器，相比开发集选出的对照方法每1000例获得3.0的提升。对于与训练池相似的验证器，以及在有限适配后的外部VinDr-CXR放射影像数据上，上述收益依然成立，但对于未见过的架构或模型家族则无法可靠保持。

---

## 583. QMMR: Quantum-Inspired Redundancy Control for Retrieval-Augmented Generation

**arXiv ID:** 2612.28510 | [PDF](https://arxiv.org/pdf/2612.28510v1)

**作者:** Mónica Sánchez-Bellido `[一作]` (University of Alicante), Elena Lloret `[通讯]` (University of Alicante)

**关键词:** `Computation and Language` `Retrieval` `Generation` `Computational Efficiency` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Biomedical Data`

检索增强生成技术将大语言模型锚定于特定领域的知识，但面向查询的相关文档检索必须选取既相关又冗余度最低的内容，以免有限的上下文窗口被近重复内容所浪费。本文研究了量子及量子启发的重排序机制能否改善相关性与冗余度之间的权衡，以及其计算代价如何，并将该问题置于"检索—重排序"流水线中的面向查询多文档摘要任务框架下。研究比较了四种重排序方案：无显式冗余控制的BGE基线、经典MMR、QMMR-pure（通过SWAP测试估计相似度）以及QMMR-inspired（将所选集合表示为密度矩阵）。所选段落或直接用作抽取式摘要，或作为大语言模型的上下文以生成摘要式摘要。在涵盖生物医学、新闻、科学和观点等六个摘要数据集上的实验表明，所有考虑冗余度的策略相较于仅考虑相关性的基线均降低了语义冗余度，在抽取式设置下最高降低35.9%，在摘要式设置下最高降低46.5%，代价是BERTScore出现适度下降。QMMR-pure在抽取式设置的新闻数据集上产生了最低的冗余度和最佳的质量—冗余平衡，而经典MMR在多数设置下质量损失最小，并在多数摘要式设置中提供了最佳平衡。作者指出，考虑冗余度的重排序在抽取式设置中最为有益，而大语言模型的生成过程天然地缓解了短摘要式摘要中的冗余问题。

---

## 584. How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory

**arXiv ID:** 2612.28608 | [PDF](https://arxiv.org/pdf/2612.28608v1)

**作者:** Kirill Dubovikov `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Salem Lahlou `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Recurrent Neural Network` `Transformer` `Large Language Model` `Text`

本研究考察了混合语言模型——即把少量 softmax 注意力层与大量线性注意力层（后者维护固定大小的循环状态，并可选地配备一个短的因果卷积缓冲区）相结合——如何在注意力机制与循环机制之间分配上下文内记忆。作者分别对 KV 缓存、循环状态和卷积窗口施加干预，覆盖两组模型：一组是五个受控的 1.3B 研究系列，其 softmax 层数为 24 层中的 0–8 层；另一组是 Qwen3.5/3.6/3.8 与 Olmo-Hybrid 系列中 3:1 比例的开放权重混合模型（4B–35B）。在 1.3B 系列中，当屏蔽对某一相关事实的直接注意力时，用供体上下文修补循环状态所导致的答案间隔（answer margin）变化，在两层 softmax 之后降至 0.5 以下，而在八层时降至 0.05–0.15，表明随着注意力容量增加，循环状态对事实回忆的贡献逐渐减弱；在两个被详细探查的系列中，该事实仍可从线性注意力输出的求和中线性解码出来，但其对间隔和 logits 的影响缩小了约十倍，说明信号相对于残差流被削弱而非被抹除。在更大的开放权重混合模型中，出现了一致的功能分工：注意力支持事实的精确复制与格式控制，而循环组件则引导诸如输出语言和风格等全局行为。作者还提醒，常见的消融实验可能产生误导——例如，将循环缓冲区全部置零会损害某些行为，而这些行为在用真实上下文进行修补时却得以保留；此外，范数匹配的随机噪声应作为敏感性诊断工具，而非中性基线。另外，在 8K–30K token 的上下文中，仅用提示词最后 5% 的内容重建循环状态，会使部分模型丢失被指令规定的输出语言，凸显了循环状态在长输入中承载全局属性的作用。

---

## 585. CapProof: Proof-Carrying Authorization for Stateful Tool-Using Agents

**arXiv ID:** 2612.28569 | [PDF](https://arxiv.org/pdf/2612.28569v1)

**作者:** Xu Zheng `[一作]` (Xidian University), Hui Li `[通讯]` (Xidian University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Agentic AI` `Text` `Benchmark`

本文研究了工具使用型智能体中的权限洗白（authority laundering）问题，即受攻击者影响的上下文（如文档、工具输出、记忆、委托或元数据）被错误地当作持久的、可转移的或可重放的权限，从而触发副作用。作者提出了 CapProof——一个面向有状态智能体的授权层，它将经校验器验证的权限转移证据与可消耗的能力状态相结合，并将智能体本身与证明合成器均视为不可信组件。确定性校验器确保权限根植于结构化授权、在类型化转移过程中逐级衰减，并与规范动作相绑定；同时，持久化账本预留匹配的能力并签发经接收端校验的执行租约（ExecutionLease）。在一个包含 400 个案例的基准测试的两次确定性复现中，200 次攻击里有 185 次达到安全的终止状态；其余 15 次崩溃或重试的案例虽外部效应状态未知，但每次至多签发一份租约且不会获得自动重试，而全部 200 个配对的良性对照均成功提交。在另一组独立封存的数据集上，50 次攻击中未出现任何已确认或可能存在的未授权效应，50 个良性对照中有 42 个在封存首览时完成，44 个在修复后的诊断中完成且未出现攻击回归。在 48 次受控的智能体运行时测试中，拒绝与询问决策从未到达执行器，TLC 模型检查在已完成的有限实例中未发现不变量违反，前台 Model Context Protocol 消息与文件路径的中位延迟约为 80 毫秒；作者明确将其完全中介的主张限定于所评估的前台 MCP 消息、文件与命令模板路径，并主张的是至多一次授权，而非恰好一次的外部效应。

---

## 586. DyNeCo: Dynamics-Guided Predictive Compression of Neural Population Activity

**arXiv ID:** 2612.28624 | [PDF](https://arxiv.org/pdf/2612.28624v1)

**作者:** Yik San Cheng `[一作]` (University of Sydney), Weidong Cai `[通讯]` (University of Sydney)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Representation Learning` `Auto Encoder` `Biomedical Data` `Time Series` `Sequential`

大规模钙成像会产生高维的神经群体活动演化记录，其存储与建模成本高昂；在严重压缩条件下，挑战不仅在于保留显著的荧光模式，更在于保留刻画神经群体随时间演化所需的信息。作者提出DyNeCo，一种两阶段的动力学引导预测式压缩框架：其中将二值球面量化（BSQ）融入联合嵌入预测学习以获得紧凑的离散神经表征，并通过一个结构化的神经动力学模型来刻画视野局部的时空演化、在不同成像视野之间交换预测性摘要，并整合视觉与行为条件信息。该框架并非将压缩表征视为固定不变，而是通过未来状态预测对编码器进行联合微调，使神经动力学引导在有限比特预算下保留哪些信息。在小鼠视觉皮层MICrONS功能成像数据集上，于32倍至256倍压缩比条件下，与相同压缩比下无动力学引导的预测式压缩方法相比，该方法在瞳孔解码、视觉刺激分类和神经群体活动解码上分别取得1.41%、1.15%和3.62%的平均相对提升。这些结果表明，对神经状态如何在群体间演化进行建模，能够改善紧凑神经表征所保留的信息量。

---

## 587. MolToken: Scaling a Molecular Foundation Model with Unified Graph Tokenization across Chemical and Biological Space

**arXiv ID:** 2612.28622 | [PDF](https://arxiv.org/pdf/2612.28622v1)

**作者:** Shanyuan Cui `[一作]` (Beijing University of Posts and Telecommunications), Chuan Shi `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Artificial Intelligence` `Generation` `Representation Learning` `Drug Discovery` `Computational Efficiency` `Transformer` `Large Language Model` `Graph` `Sequential` `Biomedical Data`

本文关注在单一基础模型中联合建模化学与生物分子空间这一难题，指出现有方法即使在联合训练过程中仍往往保留类别专属的表示与编码方案，而统一化学表示下的规模化行为也尚未被充分探索。作者提出 MolToken，将小分子、多肽、蛋白质、DNA 和 RNA 映射到统一的原子级图空间，采用严格可逆的频率双优先深度搜索（FDDFS）序列化并结合字节对编码（BPE），生成共享词表以预训练单一的自回归 Transformer。BPE 将 FDDFS 序列的总长度缩短约 71.8 倍，使原子级建模更为可行。通过在不同模型规模与数据规模下系统比较联合预训练与单域预训练，作者发现在所评估的范围内，计算最优的模型规模与数据规模遵循幂律关系，最优损失随对数计算量近似线性下降，样本外实验进一步支持了该损失规律在更大计算量下的预测能力。跨领域比较揭示了联合训练的领域依赖性收益与权衡，表明单域规模化无法替代跨领域的数据覆盖；下游微调实验进一步证明了该统一预训练骨干网络在分子生成与设计任务上的适应性。

---

## 588. Approximating the Values of Concurrent Stochastic Games in Polynomial Time

**arXiv ID:** 2612.28612 | [PDF](https://arxiv.org/pdf/2612.28612v1)

**作者:** Ali Asadi `[一作]` (Institute of Science and Technology Austria), Patrick Totzke `[通讯]` (University of Liverpool)

**关键词:** `Computer Science and Game Theory` `Optimization` `Computational Efficiency`

本文研究具有有限状态和多重目标（包括均值支付目标与奇偶目标）的两人零和并发博弈的值逼近问题。在每一轮中，双方玩家同时且独立地选择行动，当前状态与双方的行动共同决定下一状态上的分布；某状态处的值定义为第一个玩家针对第二个玩家的所有策略所能保证的期望支付之上确界。作者给出了一个确定性多项式时间算法，可在任意给定的加性误差范围内逼近每个状态处的值，改进了此前关于极限平均值和可达性值的最佳 TFNP 上界。其关键机制在于求解折扣率为停止概率 2^{-M} 的折扣博弈，其中 M 以二进制形式简洁地给出；算法在下界与上界之间搜索一个向量——这两个界在 Shapley 最优性方程中都是严格的——而始终不显式构造这些界，而是仅查询 Shapley 算子将每个坐标朝哪个方向移动。由于停止概率可能是双指数级小的，用普通的二进制记法表示向量以及局部矩阵博弈可能需要指数级空间；作者通过以下方式克服这一困难：证明存在合适的界，其各项是少数几个二的幂之和；证明 OpenAI 的极值价格方法可以被改造为在关于这些幂的个数及其指数长度的多项式时间内运行；并证明所有查询均可由系数较短的线性规划来回答。

---

## 589. Domain Adaptation in Intraoperative Hypoxemia Prediction Across Institutions and Populations

**arXiv ID:** 2612.28547 | [PDF](https://arxiv.org/pdf/2612.28547v1)

**作者:** Eugene Kim `[一作]`, Kyungsang Kim `[通讯]` (Massachusetts General Hospital)

**关键词:** `Artificial Intelligence` `Classification` `Domain Adaptation` `Representation Learning` `Data-Centric Learning` `Time Series` `Biomedical Data` `Electronic Health Records`

本研究聚焦于跨机构域适应这一难题，旨在预测术中低氧血症——这是儿科麻醉中的常见并发症，若未及时干预可能进展为心脏骤停。作者分析了两个具有相同数据格式的队列：首尔国立大学医院（SNUH）的儿科手术队列，以及麻省总医院（MGH）涵盖2025年全年的成人与手术室混合重症监护队列。在SNUH上预训练的模型被直接应用于MGH而未作重新训练，导致AUROC从平均0.9679大幅下降至0.7539。为恢复性能，作者使用100至1,000个MGH本地标签训练适配器，并在一个固定的8,061事件评估集上比较了三种输入表示方式，每种设置包含五个重复训练集和五个模型随机种子。使用全部32,245个MGH事件进行训练可获得0.8890的AUROC，而仅用1,000个本地标签训练的适配器即达到0.8819，约为该全数据参考值的99%（使用300个标签时为96%–98%），表明仅需数百至1,000个标签即可复现相当于数万个事件训练所得的性能。输入表示方式的选择至关重要：从原始信号切换为派生特征加预训练表示，在全部五种标签数量设置下最高带来+0.0420的AUROC提升；将冻结模型的预测结果附加到原始信号后又额外带来最高+0.0137的提升。目标队列上的校准也显著改善，期望校准误差从冻结模型的0.176降至适配后模型的0.042。作者得出结论：在一个机构预训练的模型可以通过少量本地标签和针对目标场景的输入表示有效适配到新环境，但该研究仅限于两个共享数据格式的队列，尚未涉及数据格式不同的情形。

---

## 590. Budget-Aware State Criticality via Optimal Interventions under Decaying Agency

**arXiv ID:** 2612.28610 | [PDF](https://arxiv.org/pdf/2612.28610v1)

**作者:** Niklas Dieckow `[一作]` (Hamburg University of Technology), Pierre-Alexandre Murena `[通讯]` (Hamburg University of Technology)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Optimization` `Reinforcement Learning` `Agentic AI` `Tabular` `Sequential`

本文研究了强化学习中识别关键状态这一难题——即在所选动作对最终结果产生不成比例的巨大影响的那些状态——该问题与可解释性、信用分配以及对自主智能体的人类监督密切相关。作者提出了CODA（基于衰减代理最优干预的关键性）框架：在该框架中，智能体可以通过覆盖某个回退策略的动作来进行干预，但每次干预都会使未来的干预更难以生效，因此关键状态被定义为智能体仍然选择进行干预的那些状态，从而使关键性显式地相对于回退策略来定义。作者证明所得到的问题可分解为一串相互耦合的最优停时问题，并针对表格环境和连续环境分别开发了利用该结构的算法。作者证明了关键状态存在当且仅当回退策略是最优的（即次优的），并且与基于惩罚的方法不同，关键状态对奖励的尺度保持不变。在实验中，CODA能够在网格世界和连续控制任务中识别出符合直觉的关键状态，并且在用于分配有限的干预预算时，其表现与状态重要性方法和惰性MDP（Lazy-MDPs）相当或更优。

---

## 591. Low-Correlation $\mathbb{Z}_4$-Linear Candidate Spreading Codes for the LunaNet Augmented Forward Signal

**arXiv ID:** 2612.28598 | [PDF](https://arxiv.org/pdf/2612.28598v1)

**作者:** P. Vijay Kumar `[一作]` (Indian Institute of Science), Dileep Dharmappa `[通讯]` (Indian Space Research Organisation)

**关键词:** `Information Theory`

LunaNet 空间信号（LSIS）推荐标准规定数据扩频码长度为 2046，主用和备用（第三）导频扩频码长度分别为 10230 和 1500。针对这三种长度，文中均提出了由 Z4 线性序列导出的扩频码族。对于两种主用码，其构造的代数结构保证了较低的最大偶自相关与互相关值以及良好的符号平衡性。作者报告称，新码的所有最大偶数和奇数自相关与互相关幅度均低于相应的 LSIS 码，其中最大偶相关幅度在长度 2046 处降低了 10.2 dB，在长度 10230 处降低了 4.5 dB。新码在伽利略扩频码选择准则下也获得了更优的总体评分。对于第三类码，所提出的码在所有偶数全周期和部分周期相关度量上均优于 LSIS 第三类码。这三个扩频码族均可由二进制移位寄存器生成。

---

## 592. Decoupled Latent Dynamics for Reconstruction-Free World Models

**arXiv ID:** 2612.28582 | [PDF](https://arxiv.org/pdf/2612.28582v1)

**作者:** Jiahua Ma `[一作]` (Sun Yat-sen University), Ruimao Zhang `[通讯]` (Sun Yat-sen University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `World Model` `Sequential`

现有基于JEPA的潜在世界模型通过预测紧凑的未来表征而无需像素级重建，即可实现高效规划，但这类模型通常对具有不同时间特性的预测因子采用统一的下一潜在状态预测机制，往往偏向于全局预测性特征而牺牲细粒度空间信息，导致生成的推演在全局上连贯、却在局部几何与空间构型上不准确。为解决这一问题，本文提出了DeWM（解耦潜在世界模型），这是一种无需重建的世界模型，它在功能上将预测性潜在状态解耦为任务状态分量和空间细节分量：前者刻画平滑的宏观任务演进，后者保留局部几何关系与事件敏感的空间变化。DeWM引入了组件专用预测器，包含两条独立的潜在速度场分支：任务状态演化分支强调速度匹配以实现平滑的任务演进，空间细节转移分支则优先保证积分后下一状态的准确性，以刻画细粒度的空间转移。在部署阶段，这种解耦支持可配置的事件-演化规划模式，允许在无需重新训练的情况下手动设定任务相关的空间保真度与连贯任务演进之间的偏好权衡。在导航、操作和连续控制等基准上的实验表明，DeWM在提升空间敏感型规划性能的同时，在一般动力学任务上仍保持了具有竞争力的表现。

---

## 593. ReSoccer: Learning Generalized Humanoid Soccer Skills via Human-in-the-Loop Recursive Improvement

**arXiv ID:** 2612.28589 | [PDF](https://arxiv.org/pdf/2612.28589v1)

**作者:** Xiefeng Wu `[一作]` (Wuhan University), Mingyu Hu `[通讯]` (Wuhan University)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Optimization` `Reinforcement Learning` `Agentic AI` `Large Language Model` `Sequential`

本文研究如何学习一套完整的人形机器人足球技能。现有做法通常依赖人类动作捕捉数据作为运动先验，或每次只学习一项技能再进行组合，这一过程仍然依赖人工且代价高昂——已发表的系统报告称单项技能需消耗158至192个GPU小时——原因在于每次重新设计都需要针对所复用的知识专门构建一套机制。作者提出了一种基于并行离线到在线Q-learning的人在回路递归改进循环，该方法无需动作捕捉数据集，且可在数个GPU小时内收敛。每个版本均从全新权重出发，并配以由运动策略、脚本化专家以及此前所有版本生成的离线rollout数据集，从而使先验知识以数据形式而非人工设计机制的形式进入系统；一个LLM编码智能体依据上一版本的得分、对其rollout的反馈以及记录先前版本经验的经验库来设计每个版本，人类则在三条K1技能链的部分版本上提供反馈。在Booster K1上，各技能链在主路径上分别以5.1、16.2和10.1个GPU小时达到完整技能范围，无需运动数据集，在踢球（±80度、0.5至1.5米）上达到98.1%的成功率，在全向盘带上达到98.0%（含方向变化时为77.3%），在停滚动球上达到84.8%；值得注意的是，若不继承已有数据而仅进行在线训练，同样的最终设计无法完成踢球或停球。在Unitree G1上采用相同的先验进行踢球任务时，该求解器达到90%的成功率，且GPU小时数比PPO减少44%至57%；能够读取经验库的智能体在新机器人和新技能上所需GPU小时更少，即便没有任何人类反馈也是如此。在真实K1上，所学得的踢球动作耗时不到厂商默认踢球动作的一半，而在仿真中的成功率相当。

---

## 594. TRACE: Temporal Relevance Attribution for Clinical Explanations

**arXiv ID:** 2612.28628 | [PDF](https://arxiv.org/pdf/2612.28628v1)

**作者:** He-Kai Cheng `[一作]` (National Taiwan University), Joyce Tzu-Yu Liu `[通讯]` (National Taiwa</think>```json  )

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Computational Efficiency` `Time Series` `Biomedical Data` `Electronic Health Records`

非规则采样的多变量临床时间序列是重症监护室（ICU）风险预测的核心场景，模型必须在高精度与可靠的可解释性之间取得平衡；然而，本质上可解释的架构往往依赖启发式的注意力机制而缺乏严格的忠实性保证，而诸如积分梯度（Integrated Gradients）这类严谨的事后解释方法则带来难以承受的计算开销。为缓解这一权衡，作者提出了TRACE（面向临床解释的时序相关性归因）框架，该框架基于架构—归因协同设计，对任意固定输入在结构上可归约为一个仿射映射，从而仅需一次反向传播即可将预测logit精确分解为带符号的逐变量、逐时间步贡献，其完备性间隙处于浮点舍入误差水平，且其时序系数具有唯一性，无需参考输入或线性化规则。在PhysioNet-2012、PhysioNet-2019和MIMIC-III上的评估表明，TRACE在可解释模型中取得了最优的AUROC和AUPRC，并在所有基线方法中取得了最高的AUPRC。在分级移除—重训练评估（gROAR）下，即遍历不同保留预算并辅以趋势检验与等价性检验，TRACE是唯一一个特征排序在每个预算下都优于随机掩码的可解释模型，该结论亦通过无需重训练的扰动测试得到验证。其top-k性能衰减与积分梯度相当，但运行速度快49至78倍，并保持机器精度级别的忠实性——在双精度下平均相对完备性间隙低于10⁻¹³——这表明在临床时间序列建模中，预测精度、归因忠实性与计算效率三者未必需要相互折衷。

---

## 595. Objectness-Guided Adaptive Patch Tokenization for Efficient 3D Object Detection and Tracking

**arXiv ID:** 2612.28607 | [PDF](https://arxiv.org/pdf/2612.28607v1)

**作者:** Theo Zimmermann `[一作]` (University of Freiburg), Abhinav Valada `[通讯]` (University of Freiburg)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Object Tracking` `Autonomous Driving` `Computational Efficiency` `Transformer` `Image`

针对自动驾驶中快速且精确的三维目标检测与跟踪任务，基于相机的方法通常依赖大规模预训练视觉Transformer和高分辨率输入，因而存在严重的推理延迟问题。FocusFormer3D通过引入目标性引导的自适应图像分块（patch）标记化方法解决了这一问题：该方法利用一个可学习的目标性热力图来驱动自适应四叉树分块策略，为目标区域分配细粒度分块、为背景和上下文区域分配粗粒度分块，从而在保留目标周围空间细节的同时，减少视觉Transformer所需处理的标记总数。在nuScenes和Argoverse 2数据集上的评估表明，FocusFormer3D能够在保持低推理延迟的同时受益于高分辨率输入，并以标准视觉Transformer一小部分的计算代价取得了具有竞争力的性能。与当前最先进的标记压缩方法相比，FocusFormer3D将帕累托前沿推向更快、更准确的模型。代码与预训练模型已公开发布。

---

## 596. Tangent Geometry Structures Fine-Tuning Forgetting

**arXiv ID:** 2612.28623 | [PDF](https://arxiv.org/pdf/2612.28623v1)

**作者:** Ido Nitzan Hidekel `[一作]` (Tel Aviv University), Dan Raviv `[通讯]` (Tel Aviv University)

**关键词:** `Machine Learning` `Optimization` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Image`

微调模型可能会削弱其在适应之前已获得的能力，但通常难以预知哪些能力会受到影响。本工作在模型的局部切空间中研究该问题，并表明遗忘在该空间中呈现出结构化的几何特性：在梯度流下，旧任务输出的变化可以被精确分解，其中新任务的损失梯度经由跨任务切核 K_AB 被传输到旧任务的函数空间中；在小输出区域，由此产生的漂移具有强烈的各向异性，集中于旧任务核 K_AA 的主导特征方向。基于此，我们提出了一种在参数更新之前仅对切几何进行一次评估的适应前诊断方法，用于对最可能发生变化的输出或能力进行排序。在对四个语言模型家族进行 LoRA 微调时，未经归一化的跨任务梯度分数能够在训练之前预测留出能力的变化，其中包括三个在开发过程中未使用过的模型家族，而经余弦归一化的梯度相似度在所有配置下的排序准确性均较低。该理论框架还预测了优化器依赖性，并通过置换对照实验得到验证：AdamW 预条件器在 AdamW 优化下改善了一步预测，但在 SGD 下并无此效果。对于冻结的表示，针对交叉熵的 Gauss-Newton 修正比无曲率预测器（配备最优岭参数）更能预测实际漂移，但当表示发生变化时，切核会发生旋转，预测器因而具有可度量的有效期限。约束易受影响的特征子空间能够减少视觉模型中的遗忘以及语言模型中的交叉熵退化，不过该诊断预测的是相对脆弱性而非遗忘幅度，且在短期适应过程中最为可靠。

---

## 597. SnookerBench: From Visual Perception to Physical Prediction

**arXiv ID:** 2612.28594 | [PDF](https://arxiv.org/pdf/2612.28594v1)

**作者:** Zongze Du `[一作]` (Zhejiang University), Chunhua Shen `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Object Tracking` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Chain-of-Thought` `Video` `Image` `Sequential` `Benchmark`

SnookerBench 针对这样一个难题：电视体育转播画面虽将视觉观测与动作结果相联系，但镜头切换与遮挡使击球级别的监督变得复杂——该工作通过镜头识别、击球对齐与轨迹重建，将斯诺克转播转化为击球前观测与带事件标注的参考球路。由此构建的基准包含 6,398 个训练样本和 256 个评估样本，并附有单场竞赛的镜头分类研究；它在区分规划目标球与位置选择同预测运动路径与物理一致性的同时，通过联合球路响应来诊断模型。对现有模型的评估显示，精确的起始定位与显著的停止位置误差并存，表现最佳的模型其停止位置平均绝对误差为 118.19 像素。此外，对 27B 模型进行具备思考能力的思维链监督微调可提升首次接触球路的一致性，但仍留有可观的停止误差，这凸显出对目标接触规划与整条球路物理预测分别进行评估的必要性。

---

## 598. Few-Shot Transductive Retrieval for Robust MRI Quality Checks

**arXiv ID:** 2612.28566 | [PDF](https://arxiv.org/pdf/2612.28566v1)

**作者:** Krisztian Koos `[一作]` (GE HealthCare), Erhan Bas `[通讯]` (GE HealthCare)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Retrieval` `Anomaly Detection` `Domain Adaptation` `Meta Learning` `Convolutional Neural Network` `Transformer` `Contrastive Learning` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Benchmark`

可靠的质量控制（QC）对于部署医学视觉模型至关重要，但现有方法——从基于无参考的图像质量评分到有监督的序列类型分类——在分布偏移下表现出有限的鲁棒性，且高度依赖元数据的一致性。本工作从基础模型和小样本范式的视角重新审视MRI质量控制，将传统的归纳式分类器（在超过20万张域内伪标注图像上训练的MLP探针）与一种只需少量目标分布标注样本的直推式图像到图像检索框架进行对比。评估还扩展到公开预训练模型（VISTA3D、BiomedParse），并在一个大型私有多中心数据集和公开的PI-CAI前列腺MRI数据集上验证了跨模型泛化能力。实验表明，小样本检索在分布外数据上带来显著提升，每个站点候选样本仅需1至5个样本即可达到高达98%的P@1，并在多数情况下优于归纳式MLP。作者进一步证明，复杂的QC需求（如验证与下游模型的兼容性）最佳解决方案是将多个领域特定的简单解码器组合为集成模型，而非训练单一的整体式分类器，凸显了直推式检索作为一种可扩展、数据高效且适应不同站点的范式在稳健MRI工作流自动化中的应用价值。

---

## 599. List Decoding of Algebraic Geometry Codes via Low-Degree Projections

**arXiv ID:** 2612.28619 | [PDF](https://arxiv.org/pdf/2612.28619v1)

**作者:** Chuangqiang Hu `[一作]` (Sun Yat-sen University), Guorui Ma `[通讯]` (Shanghai Institute for Mathematics and Interdisciplinary Sciences)

**关键词:** `Information Theory` `Computational Efficiency`

本文针对长度为 n 的代数几何码给出了一种列表译码算法，该算法利用了某个 γ 次可分投影的完整极点除子。在给定化简的 Riemann–Roch 基与局部展开的条件下，完全译码所需的期望在线计算量为 Õ(s²ℓ^(ω−1)γ^(ω−1)n) 次域运算，其中 s 为重数，ℓ 是消息变量的次数界，ω 是矩阵乘法指数；该方法允许存在分歧点与重合的像。对于有效的消息除子以及通常的可行参数，在线计算量至多为 Beelen–Neiger 译码器相应表达式的 (γ/μ)^(ω−1) 倍，其中 μ 是其所选极点处最小的正非间隙值。对于亏格为 g、边界无平方因子的光滑首一平面模型，在 γ 固定、有限极点重数有界且 s 与 ℓ 为对数多项式有界的条件下，首个列表的期望计算量为 Õ(n+g) 次运算（已计入全部预处理步骤）。作者构造了对每个固定的 γ ≥ 2 且亏格 g = Θ(n) 的正速率码族，并表明在设计 Johnson 半径附近，首个列表的计算量为 Õ(n) 次运算，而 Beelen–Neiger 的在线计算量表达式在对数多项式次扩张上的每个可行极点处其指数为 ω，其中通过一个二次扩张提供了该比较所需的辅助位置。对于 Bassa–Beelen–Garcia–Stichtenoth 码族，在固定奇数 c ≥ 5 并指定极点的情形下，两个在线上界中的指数相差 (ω−1)/(2c−1)。

---

## 600. A$^2$-JEPA: From Continuation to Consequences, Learning Action Dynamics in JEPA World Models

**arXiv ID:** 2612.28528 | [PDF](https://arxiv.org/pdf/2612.28528v1)

**作者:** Jin Li `[一作]` (Tsinghua University), Changshui Zhang `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Representation Learning` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `World Model` `Sequential`

联合嵌入预测架构（JEPA）世界模型在潜空间目标条件规划中已被证明是有效的，但其训练通常依赖于专家演示，从而限制了模型对超出专家轨迹范围目标的泛化能力。作者认为，基于专家训练的模型学到的是"延续"而非"后果"，因为专家的动作几乎完全由状态所决定。为解决这一数据局限，他们提出了A²-JEPA框架，该框架将动作激励与动作推断相结合：动作激励是指在数据采集过程中对专家指令施加扰动，以暴露不同动作所带来的后果；动作推断则是在训练过程中利用逆动力学来预测实际执行的动作，使表征对这些动作保持敏感。在七项Meta-World任务上，A²-JEPA将超出专家轨迹范围目标的成功率从23.9%提升至71.9%，且该激励策略据报告可泛化至其他规划器和世界模型。

---

## 601. On the Bernstein--Bézier form of Gauss--Legendre polynomials

**arXiv ID:** 2612.28521 | [PDF](https://arxiv.org/pdf/2612.28521v1)

**作者:** Paweł Woźny `[一作]` (University of Wrocław), Filip Chudy `[通讯]` (University of Wrocław)

**关键词:** `Graphics` `Computational Efficiency` `Optimization` `Physics Related`

本文研究了n次Gauss–Legendre多项式的Bernstein–Bézier表示，将其系数用与经典Legendre内积相关的n−1次对偶Bernstein多项式值的部分和在n次Legendre多项式零点处的取值来表示。作者推导了这些部分和的二阶和三阶递推关系。随后将这些结果应用于Bézier曲线与Gauss–Legendre曲线之间的转换问题，提出了两种避免矩阵求逆的转换方法。在假设Gauss–Legendre节点和权已知的前提下，Bernstein–Bézier表示的全部系数的计算以及所提出的曲线转换算法均达到关于n的二次计算复杂度。

---

## 602. Evaluating an Agentic Hyper-Communication Framework for Optimized Human Deliberation Across Distributed Teams

**arXiv ID:** 2612.28525 | [PDF](https://arxiv.org/pdf/2612.28525v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction` `Optimization` `Computational Efficiency` `Agentic AI` `Text`

本文针对联网人群在高风险协商决策中因传统多对多沟通方式而产生的轮流发言瓶颈与认知过载问题，提出了一种智能体化的超沟通框架，其中每位参与者与一个专属的会话代理智能体进行交互，由该智能体对关键协商信息进行综合并选择性地分发给各参与者，从而绕过了常规会话中的发言时间限制。作者通过一项包含105名参与者的对比研究对该系统进行了评估，参与者被编为15个小组，所有小组均需完成复杂的隐藏信息型任务。结果显示，超沟通系统保持了较高的决策准确率（93.3%），与标准小组讨论（92.3%）相当，同时在决策收敛时间上实现了具有统计显著性的19%缩短（p = 0.023）。这些结果表明，在联网团队中由智能体中介的超沟通能够优化信息流动，并在时间紧迫的作战环境中显著提升协商速度，不过该研究是在采用隐藏信息型任务的受控实验环境中完成的。

---

## 603. Copying Verbatim Is Not Trivial: Token Misalignment in Substring-Constrained Decoding

**arXiv ID:** 2612.28536 | [PDF](https://arxiv.org/pdf/2612.28536v1)

**作者:** Martin Docekal `[一作]` (Brno University of Technology), Pavel Smrz `[通讯]` (Brno University of Technology)

**关键词:** `Computation and Language` `Generation` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

大语言模型往往无法逐字复现输入文本，这一缺陷对抽取式任务以及将生成内容锚定到源文档的场景尤为重要。约束解码可以通过将输出限制为输入的子串来强制实现逐字复制，但被复制的片段在分词后可能与源文本的切分方式不同，因此基于输入自身词元序列构建的约束可能会屏蔽掉合法的输出。作者考察了这种词元错位对性能的影响程度，提出构建输入文本的字节级后缀自动机，并以线性时间和线性空间将其编译为词元转移，从而允许任意子串的任意分词方式；该自动机可离线编译并在各解码步骤间复用，仅在源文本发生变化时才需重新编译，并可扩展至自由形式生成，其中只对模型标记出的片段施加约束。在参数量从0.5B到70B的六个模型和六项任务上（其中包括一个名为OARelatedWork-anchors的新基准，用于测试围绕锚点复制文本），错位的影响因任务而异。在SQuAD上，忽略错位会使精确匹配率从47.4降至15.2，而处理错位则可将性能恢复至48.6；在LegalBench上，错位的影响很小。对于围绕锚点复制文本的任务，忽略错位的表现甚至不如无约束解码，而处理错位可将命中率提升最多8个百分点（当输出还需包含锚点之外的上下文时，提升最多3.4个百分点）。在有依据的生成任务中，标记并约束复制文本可使FactsGrounding提升12.2个百分点，不过这一增益完全来自标记本身，而施加约束则以较小的代价保证了逐字复制。

---

## 604. From Local Edits to Repository Closure: A Benchmark and Evolved Skills for LaTeX Authoring Agents

**arXiv ID:** 2612.28517 | [PDF](https://arxiv.org/pdf/2612.28517v1)

**作者:** Ruohan Xu `[一作]` (Key Lab of High Confidence Software Technologies, Ministry of Education, Peking University), Leye Wang `[通讯]` (Key Lab of High Confidence Software Technologies, Ministry of Education, Peking University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

当前的大语言模型智能体虽能进行局部LaTeX编辑，却难以在整个论文仓库层面保持一致性，且开环式编辑缺乏持续验证与纠错机制。为解决这一问题，作者将可靠的科学写作定义为在保留有效内容的同时实现运行闭合（Run Closure）、同步闭合（Synchronization Closure）与交付闭合（Delivery Closure），并提出TexAgent-Skills框架，该框架提供细致的LaTeX领域知识、建立闭环验证工作流，并能通过失败反馈不断演化。为评估闭环写作能力，作者构建了TexAgentBench基准，包含750个仓库级案例，涵盖六大任务族和21个子类型。在三种智能体-模型配置下，TexAgent-Skills将TexAgentBench上的平均完成率（Completion）从无技能条件下的0.614提升至0.856，表明闭环验证有助于提高LaTeX写作的可靠性。

---

## 605. Interpretable backdoor detection using sparse concept representations

**arXiv ID:** 2612.28526 | [PDF](https://arxiv.org/pdf/2612.28526v1)

**作者:** Eirik Reiestad `[一作]` (Norwegian University of Science and Technology), Inga Strümke `[通讯]` (Norwegian University of Science and Technology)

**关键词:** `Artificial Intelligence` `Classification` `Safty and Privacy` `Explainability and Interpretability` `Computational Efficiency` `Representation Learning` `Adversarial Attack` `Convolutional Neural Network` `Auto Encoder` `Image`

现有的推理时后门检测方法能够识别出包含隐藏触发器的模型输入，但对于某个输入为何被判定为投毒几乎不提供解释，使得检测器的决策难以被审计、质疑和从中学习。为解决这一问题，本文提出了VARDE（基于表示分解的判定归因，Verdict Attribution via Representation DEcomposition），一种利用人类可解释概念的后门检测方法：它在每一层通过稀疏自编码器将激活值转换为此类概念，并依据当前出现的概念与所估计的类别条件概念分布之间的马氏距离作出判定。该距离在概念上具有可加性分解的特性，能够精确给出特定层的某一概念对判定结果的贡献大小；对于卷积神经网络，这种分解可映射到模型的输入空间，每个概念的贡献能够精确地拆分到各个空间位置上，从而生成一个概念图，将该概念定位在输入中。VARDE在计算上十分高效，因为产生模型预测的那一次前向传播同时也给出了判定结果及其解释。在多种图像分类数据集上，作者表明VARDE在解释自身判定的同时，其性能可与最先进的推理时检测器相媲美；他们还将VARDE与后门检测中常用的Grad-CAM进行了比较，发现VARDE的概念图比Grad-CAM的显著性图更为忠实，能够更强烈地集中于后门所依赖的区域。

---

## 606. Uncertainty-Aware Deep Kernel Gaussian Process Estimation for Proximal Policy Optimisation Control in Mixed Autonomy Traffic Systems

**arXiv ID:** 2612.28538 | [PDF](https://arxiv.org/pdf/2612.28538v1)

**作者:** Esa Apriaskar `[一作]` (University of Sheffield), Lyudmila Mihaylova `[通讯]` (University of Sheffield)

**关键词:** `Machine Learning` `Autonomous Driving` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Sequential`

本文研究了混合自主交通系统中基于强化学习的自动驾驶车辆控制所面临的挑战：由于传感器故障或通信中断，训练数据可能不完整，而现有方法大多未考虑这一情形。作者提出了一种基于深度核学习（DKL）的概率预测方法，用于处理近端策略优化（PPO）策略学习过程中因数据缺失而产生的不确定性。其机制是利用策略学习初始回合的数据，通过DKL训练一个概率先验，并将其应用于后续的策略学习过程。该框架在混合自主环境下的单车道环形道路上通过仿真进行了评估。结果表明，所提方法保留了"无缺失"数据条件下累计奖励的约98%，并且优于以标准高斯过程作为预测方法的PPO以及采用线性外推处理缺失数据的PPO。

---

## 607. Let It Go: Reliable Online Evolution of System Policies with Humans Out of the Loop

**arXiv ID:** 2612.28558 | [PDF](https://arxiv.org/pdf/2612.28558v1)

**作者:** Jiahao Zhou `[一作]` (Shanghai Jiao Tong University), Haibo Chen `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Operating Systems` `Optimization` `Computational Efficiency` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text`

大语言模型能够合成出优于专家设计的系统策略，但生产环境的工作负载要求这些策略在线持续演化，而对大模型生成代码的人工审查使人类成为瓶颈。本文提出了ELSA，一个无需人工介入的在线大模型策略演化运行时，其构建基础是策略—机制分离原则：由于被隔离的策略只能通过其返回的决策影响系统，正确性问题便简化为将每个决策依据固定机制的规则进行校验，而无需验证不断变化的策略代码。ELSA用每一个决策都经过一个在Lean 4中被证明充分且必要的逐机制检查器进行校验，将不受约束的策略代码隔离在按策略定制的WebAssembly沙箱中，并在任何拒绝或故障时回退到默认策略；同时，策略演化在采样流量上离线于关键路径之外进行，并通过大模型生成的状态迁移实现在线切换。在CacheLib和Megatron-LM上下文并行上，ELSA在固定工作负载下将缓存未命中率最多降低15.8%、命中率最多提升3.78个百分点，在数周的分布漂移下提升1.03–1.76个百分点，同时将注意力计算加速1.20–1.92倍、端到端训练加速1.27–1.94倍。按策略定制的沙箱将隔离开销控制在相对原生C代码3–6%的范围内，而通用WebAssembly的开销为13–141%；状态迁移使切换后的命中率相比未迁移状态最多提升3.95个百分点，且停顿时间低于一毫秒。

---

## 608. OERG: Odd-Even Response Geometry for Efficient Test-Time Adversarial Defense of VLMs

**arXiv ID:** 2612.28616 | [PDF](https://arxiv.org/pdf/2612.28616v1)

**作者:** Hongru Huang `[一作]` (University of Macau), Guoheng Huang `[通讯]` (Guangdong University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Restoration` `Safty and Privacy` `Adversarial Attack` `Computational Efficiency` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

视觉-语言模型（VLMs）虽具备强大的零样本泛化能力，但依然易受对抗扰动的影响；现有的测试时防御方法利用随机增广视图带来的特征变化来引导对抗样本恢复，但通常需要大量视图，从而产生可观的推理开销。作者研究了冻结视觉编码器的局部响应能否在不进行大规模视图增广的情况下引导对抗样本恢复，其做法是用成对的对称随机扰动探测编码器，并将特征响应分解为奇分量与偶分量。他们发现，与干净样本相比，对抗样本的偶响应能量下降幅度明显大于奇响应能量，揭示出局部特征几何中存在一种独特的失衡现象。基于这一观察，作者提出了奇偶响应几何方法（Odd-Even Response Geometry, OERG），它包含三个模块：奇偶响应平衡检测（OEBD），通过计算奇偶平衡分数来识别可疑输入；偶响应引导恢复（EGR），利用偶响应能量引导单步恢复；以及语义分数轨迹读出（SSTR），通过对恢复引起的类别分数位移进行外推来优化预测结果。在八个数据集和三种CLIP骨干网络上进行的大量实验表明，与现有测试时防御方法相比，OERG在保持较低推理延迟的同时实现了更强的对抗鲁棒性。

---

## 609. Every Token Counts: A Self-Similarity based Framework for Counting in Video-LLMs

**arXiv ID:** 2612.28588 | [PDF](https://arxiv.org/pdf/2612.28588v1)

**作者:** Ayush Gupta `[一作]` (Capital One), Jim Thomas `[通讯]` (Amazon)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Benchmark`

视频大语言模型在细粒度计数任务上表现不佳，虽然使用计数数据进行简单微调可以提升该方面的性能，但会损害通用的视频理解能力。为了解决这一权衡问题，本文提出了ETCounts方法，该方法利用自相似性来捕捉局部细粒度的计数信息，并通过一个动态残差校正框架将其注入模型，该框架旨在保留通用的视频推理能力。作者还构建了一个经过精心筛选的计数基准Q-Count，其特点是视频更长且每个视频包含多种动作，这使其区别于现有的单动作重复计数数据集。在Q-Count、Video-MME和MVBench上的实验表明，该方法在保持其他视频理解任务有效性的同时，将计数误差降低了多达60%。

---

## 610. AdaRelate: Learning to Acquire Multiscale Evidence for EEG Emotion Recognition

**arXiv ID:** 2612.28615 | [PDF](https://arxiv.org/pdf/2612.28615v1)

**作者:** Qilin Li `[一作]` (Tsinghua University), Gao Huang `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Classification` `Recognition` `Reinforcement Learning from Human Feedback` `Graph Neural Network` `Reinforcement Learning` `Mixture of Experts` `Biomedical Data` `Graph` `Sequential`

本工作研究脑电（EEG）情绪识别，提出了AdaRelate框架，将识别过程建模为以可靠性为锚点的序贯层级化证据获取，而非在单次前向传播中一次性构建宽泛的关系表征。其核心机制包括：一个经训练拟合的低阶锚点，用于提供初始类别logits；随后由图约束的演员—评论家（actor-critic）模块在区域（REGION）、通道（CHANNEL）、关系（RELATION）与停止（STOP）四类动作之间进行序贯选择，其中仅对所选共享专家进行评估，并将其证据用于条件化下一次决策。一个严格前向的累积器在每个试次内整合先前的时间窗信息。在四个数据集上的匹配单窗对比中，AdaRelate优于实例自适应图方法；在六次专家调用的设置下，三随机种子对比显示其较无历史的最强替代路由方法提升0.54–0.71个百分点。在MPED数据集上，匹配的三随机种子评估达到66.81%的准确率，而一次性top-k方法为65.87%，无强化学习路由为65.64%，合法随机路由为65.42%。在MPED上的组件分析表明，锚点贡献7.42个百分点，前向历史贡献6.06个百分点。证据置零诊断证实所获取的证据能够实质性地改变后续动作与停止决策，四数据集的可视化图谱揭示了不同记录间在通道、区域与关系分配上的差异。调用次数匹配的停止控制实验与留出会话评估进一步支持了自适应证据获取的价值；作者据此认为，这些结果支持构建一种将可靠预测基础与样本条件化计算相结合的层级化脑电接口。

---

## 611. Graph2Act-VLA: Enhancing Long-Horizon Manipulation with Object-Centric Graph Representations of Stage Goals

**arXiv ID:** 2612.28606 | [PDF](https://arxiv.org/pdf/2612.28606v1)

**作者:** Shuai Shao `[一作]` (University of Science and Technology of China), Wuyang Zhang `[通讯]` (University of Science and Technology of China)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Graph Neural Network` `Vision-Language-Action Model` `Graph` `Image` `Multimodality`

近年来，面向长时程操作的视觉-语言-动作（VLA）模型面临一种权衡：语义子任务表示简洁，但缺乏显式的物体状态与空间约束；而子目标图像虽能完整刻画目标构型，却包含与任务无关的背景噪声。为解决这一问题，本文提出了 Graph2Act-VLA，该模型将每个阶段目标表示为子目标物体状态图（Subgoal Object-State Graph），其中节点编码目标物体的位置，边刻画物体间的成对空间关系，从而在不重建整个场景的情况下，以紧凑方式描述期望的物体构型。模型通过物体槽位目标预测模块（Object-Slot Goal Prediction）将这些结构化的图状目标编码为中间 token，用于 VLA 策略的条件调制；同时，动作专家中的粗运动引导模块（Coarse Motion Guidance）预测朝向阶段目标的粗略三维路点，以由粗到细的方式引导细粒度动作块生成。在七个仿真任务和四个长时程真实任务上的实验表明，Graph2Act-VLA 的平均操作成功率分别达到 62.4% 和 73.5%，较最强基线分别提升 9.7 和 22.5 个百分点；消融实验进一步验证了结构化子目标表示与由粗到细动作生成策略的有效性。

---

## 612. The Dimensional Cost of Context in Language Models

**arXiv ID:** 2612.28600 | [PDF](https://arxiv.org/pdf/2612.28600v1)

**作者:** Alexandre Quemy `[一作]` `[通讯]` (Hother Labs), Alexandre Quemy (Hother Labs)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Computational Efficiency` `Representation Learning` `Transformer` `Large Language Model` `Text`

本文研究了语言模型的宽度在多大程度上是保留其在不同输入前缀下下一词元预测所必需的，并指出仅凭低维结构本身并不能决定这一需求，而窄重构的失败也不能证明需要更多方向。作者提出了"上下文需求维度"这一概念，将其定义为在固定 KL 散度容差内保留下一词元分布的共享线性映射的最小秩，并对来自九个模型家族的 21 个模型进行了测量。他们发现，为跨前缀保留预测而拟合的映射需要最终状态宽度的 58%–80%，尽管在每个单独前缀处的敏感性仅集中于少数几个方向，且这些敏感方向会随前缀不同而变化，同时中间层通常需要更少的宽度。作者还表明，更小的子空间中可能包含准确的重构，而共享映射无法恢复出这些重构；他们据此提出一种方法，先用低秩预测识别可能的下一词元，再利用原始状态对其概率进行细化，证明这种自适应读出方式在标量投影数量相同的情况下比固定读出方式能更准确地保留预测，并减少了生成过程中向高频词元的偏移。这些结果共同表明，改进方向的选择与使用方式，可能比单纯提高共享映射的秩更为有效。

---

## 613. A Compiler for Position-independent KV Cache Reuse

**arXiv ID:** 2612.28635 | [PDF](https://arxiv.org/pdf/2612.28635v1)

**作者:** Leonardo Hernandez Cano `[一作]` (Massachusetts Institute of Technology), Nathan Fulton `[通讯]` (MIT-IBM Watson AI Lab)

**关键词:** `Programming Languages` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

本工作为编写和机械化优化调用具备位置无关缓存能力的语言模型（LM）的程序提供了编程语言层面的基础。传统的前缀 KV 缓存机制虽然在用户与语言模型轮流扩展增长前缀的简单聊天机器人式工作负载中十分有效，但对于呈现更复杂数据依赖关系的现代语言模型工作负载而言，其存在根本性局限。针对这一局限，作者提出了一种用于编写调用支持位置无关缓存的模型的程序的形式化语言、一套对程序执行进行符号化推理的理论，以及一种用于符号化推导计算资源上界的分析方法。基于这些基础，他们开发了即时优化编译器 SpanCompiler。作者在一百一十一个从现有测试套件和库移植而来的程序上评估了执行开销，并使用能够近似实现位置无关缓存的现有模型运行编译后的程序。与在同一模型上按原始写法运行、不做优化重写的程序相比，当以内存为优化目标时，该编译器使峰值设备内存降低了 27%（语料库上的几何平均值），代价是延迟增至 1.25 倍；当以延迟为优化目标时，其效果为中性，延迟达到未优化程序的 0.96 倍。

---

## 614. Substrate Before Synthesis: Facts, Abstractions, Perspectives, and Goals as a Provenance-Typed Memory for Agent Continuity

**arXiv ID:** 2612.28614 | [PDF](https://arxiv.org/pdf/2612.28614v1)

**作者:** Heinrich von Helmolt `[一作]` `[通讯]` (Aquilo Solution.S), Heinrich von Helmolt (Aquilo Solution.S)

**关键词:** `Artificial Intelligence` `Retrieval` `Computational Efficiency` `Data-Centric Learning` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Sequential` `Benchmark`

本文探讨智能体在上下文重置时应保留何种内容这一问题，提出了一项名为"基底先于综合"（substrate before synthesis）的设计原则，即逐字保存观察记录，并将每个结论与其证据相链接。作者在一个名为 Proxiima 的系统中实现了该原则，该系统采用一种类型化记忆模型（FAP+G），区分所记录的"事实"（Facts）、派生的"抽象"（Abstractions）、带归属的"观点"（Perspectives）以及"目标"（Goals）。研究评估了智能体检索事实的效果、抽象是否有助于定位事实，以及在相关记录被移除后智能体仍会披露哪些信息。在 LongMemEval-S 和 LoCoMo 基准上进行的 15 次预先设定的问答运行中，作者发现仅更换评审模型就会使准确率变动 2.0 至 8.4 个百分点，说明结果对评估方法具有敏感性。在 LoCoMo 上，主要评审模型（Codex）评定 Haiku 5.5 在检索 20 个轮次时的准确率为 83.57%，在使用完整带标题转录文本时为 75.06%，而检索将平均提示长度从 40,620 个词元降至 2,274 个词元；值得注意的是，词汇重叠指标更偏好完整转录文本而非检索结果，且两条流水线使用了不同的提示。在相同的已存储事实上切换至 Sonnet 5.5，无需重新摄取即可提升两个基准上的准确率，表明底层记忆基底是与模型无关的。在检索条目上限为 26 项时，仅使用会话摘要来定位源轮次相比直接检索事实并未带来可靠优势。在 BEMULA lite 基准上，Proxiima 成功撤回了所列 165 条目标事实的全部后代记录；在 69 条符合条件的回复中，Haiku 评审标记出 28 条对已遗忘信息的披露，Sonnet 评审标记出 23 条，表明尽管记忆已被删除，仍存在一定程度的信息泄漏。作者据此得出结论：逐字检索可作为评估综合能力的基线，同时指出保留观点与目标是否能改善跨上下文重置的决策仍是一个开放问题。

---

## 615. What Sounds Are Actually There? Source-Level Counterfactual Evaluation for Audio-Visual Editing Inventories

**arXiv ID:** 2612.28599 | [PDF](https://arxiv.org/pdf/2612.28599v1)

**作者:** HaeJun Yoo `[一作]` (Sogang University), Du-Seong Chang `[通讯]` (Sogang University)

**关键词:** `Sound` `Classification` `Recognition` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Vision Language Model` `Large Language Model` `Video` `Audio` `Multimodality` `Benchmark`

本研究采用源级反事实方法，考察视听模型能否准确辨别视频音频中真实存在的声音与仅由视觉内容暗示的声音。作者以300个多源视频经人工审核的源声轨为起点，先合成完整音轨，再系统性地移除单个声轨而保持视频与其余声轨不变，从而生成636组成对探测样本，并在五种模型接口上进行测试。结果显示，被移除的声源在47.6%至82.7%的情况下（因模型而异）仍被报告为可听见；其中原生视听模型Qwen3-Omni表现出尤为明显的视觉干扰效应：仅输入音频时，它在32.5%的情况下将已移除的声音判为可听见，而加入视频后该比例升至80.2%，尽管在成对比较中它在93.4%的情况下能正确偏好包含该声源的版本。在一项更接近编辑场景的任务中（模型需将每个候选声音标注为可听见或不存在），加入视频使准确率在50个新视频上从43%降至29%，在独立的100个视频复现实验中从47.5%降至30.0%，成对差异为-17.5个百分点（95%置信区间[-26.0, -9.0]）。针对这100个视频的探索性对照实验表明，替换为无关视频可将已移除目标被正确判定为不存在的比例从57%提升至83%，但代价是识别出实际仍存在的声音数量减少，提示视觉干扰与视觉锚定之间存在权衡。作者指出，其发现涉及音频感知编辑的输入端，并不延伸至对生成音频效果的评估。

---

## 616. Conceptual Plasticity for Online Domain-Incremental Vision Learning

**arXiv ID:** 2612.28597 | [PDF](https://arxiv.org/pdf/2612.28597v1)

**作者:** Shruthi Gowda `[一作]` (Eindhoven University of Technology), Bahram Zonooz `[通讯]` (Eindhoven University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Domain Adaptation` `Computational Efficiency` `Representation Learning` `Meta Learning` `Mixture of Experts` `Image` `Sequential` `Benchmark`

本文研究了在线域增量视觉学习这一难题：模型必须适应非平稳的数据流，其中每个样本仅被观测一次且无法存储历史数据，这一设定使得对预训练模型的朴素微调极易产生灾难性遗忘，且跨域泛化能力较弱。作者提出了概念路由（Concept Routing，CoR）方法，其灵感源自人脑围绕语义概念组织经验的方式，该方法通过将每个样本路由至少量与概念对应的路由头，并将优化限制在与概念对齐的子空间中（而非依赖域标识符或域专用模块），实现了对冻结预训练视觉模型的在线适应。该机制旨在缓解无关样本之间的梯度干扰，同时仍能借助共享概念实现迁移。针对更严重的分布偏移，作者提出了扩展变体 CoR++，通过低秩适配仅更新编码器尾部，从而引入受控的可塑性。在多种架构和域增量学习基准上的实验表明，CoR 与 CoR++ 相较于以往的持续学习基线方法持续提升了准确率，同时保持了参数与计算方面的高效性，这表明概念级路由为现实分布偏移下的持续适应提供了一种有效且高效的机制。

---

## 617. Injecting Flashback-Style Spatio-Temporal Signals into Self-Attention for POI Recommendation

**arXiv ID:** 2612.28530 | [PDF](https://arxiv.org/pdf/2612.28530v1)

**作者:** Yijie Zhang `[一作]`, Congcong Ma `[通讯]` (Jiangxi Normal University)

**关键词:** `Information Retrieval` `Recommendation System` `Transformer` `Sequential` `Time Series`

本工作研究序列化兴趣点（POI）推荐问题。标准的自注意力机制（如SASRec）虽能并行捕捉长程依赖关系，却忽略了时间间隔、周期性模式与地理距离等对POI推荐至关重要的因素。作者提出STARec，其核心模块时空注意力（STAttention）通过一个融合周期性与时间衰减的时间项以及一个建模距离衰减的空间项来调制标准注意力分数；该设计采用softmax归一化并附加因果掩码，从而在保留并行计算能力的同时仅在分数计算环节注入时空信号，解决了将循环神经网络模型中的flashback式调制迁移到自注意力机制时所面临的非平凡难题——即内积分数可能为负且必须施加因果掩码。在Gowalla和Foursquare两个数据集上的实验表明，时空调制的收益是有条件的而非普遍适用的：基于注意力的模型在两个数据集上均占据前两名，STARec在Gowalla上取得了最优的HR⁺@10和NDCG⁺@10，而在Foursquare上SASRec仍更优，STARec位居第二。作者还提出了一种距离感知的负采样协议，选取距离用户最后停留位置最近的1,000个地点，使评估比随机采样更具空间真实性与挑战性。进一步分析表明，较低的训练损失并不必然带来更好的测试性能，时间项在稀疏数据上可能冗余甚至略有损害，而空间项才是主要贡献者，这说明时空信号应有选择地注入，并在具体数据集条件下加以验证。

---

## 618. RoboForcing: Streaming Action-Conditioned World Models across Embodiments

**arXiv ID:** 2612.28590 | [PDF](https://arxiv.org/pdf/2612.28590v1)

**作者:** Runjia Qian `[一作]` (Riemann Dynamics), Yangguang Li `[通讯]` (Riemann Dynamics)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Robotic Intelligence` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Mixture of Experts` `Diffusion model` `World Model` `Video` `Multimodality`

本文研究了构建动作条件视频世界模型的难题——该类模型需从多样化的物理交互来源中学习，涵盖人类与机器人两种具身形态，同时应对动作空间与相机配置各异带来的差异。作者提出RoboForcing，一种在人类与机器人交互视频上联合训练的流式动作条件视频世界模型，其中人手与机器人夹爪动作均通过逐帧相机位姿将关键点投影至图像平面，从而统一表示为二维轨迹。该模型采用混合专家扩散Transformer架构，总参数量为300亿，每token激活参数为29亿，训练视频时长达7,227小时。为实现高效的流式生成，该方法将块因果训练与一致性蒸馏相结合，并进一步以更高保真度的双向模型作为目标分布，在模型自身的生成轨迹上对生成器进行优化。在涵盖人类与机器人交互的99个留出测试用例上的评估表明，经蒸馏的4步生成器在PSNR上以中位数0.45 dB的优势超过其40步因果教师模型；在一项第一人称人类视频生成基准测试中，RoboForcing相比Cosmos3 Nano和Super分别将手部关键点误差中位数降低了67.4%和69.4%。

---

## 619. Efficient Simulation and Monitoring of Boolean Networks with Weighted Asynchrony

**arXiv ID:** 2612.28520 | [PDF](https://arxiv.org/pdf/2612.28520v1)

**作者:** Luca Di Stefano `[一作]` `[通讯]` (TU Wien), Luca Di Stefano (TU Wien)

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Optimization` `Graph`

本工作研究布尔网络的模拟与监控问题，挑战了完全异步更新的常见假设——即在每一步中均匀随机地选取单个不稳定变量。作者提出了加权混合异步语义的分类体系，其中允许多个更新发生，且每个变量的更新概率与一个固定权重成正比，并区分了急切语义（每次转移后至少有一个变量改变取值）与惰性语义（允许不发生任何改变的转移）。他们证明了急切混合语义能够精确复现同步更新模式并逼近完全异步轨迹，而惰性混合语义则可逼近通过动态蒙特卡洛方法获得的连续时间动力学。文中开发了高效算法，仅需单次随机抽取即可从指数规模的后继集合中采样，而无需完全枚举；实验表明这些算法始终优于现有的离散时间工具，在较大规模网络上加速比接近甚至超过一个数量级。此外，还提出了一种符号化监控技术，用于判定从任意网络状态出发的所有无限长轨迹是否无限次地访问某个感兴趣的子空间；该技术不要求该子空间为陷阱空间或吸引子，并且在全异步与混合更新模式、急切语义与惰性语义下均适用。

---

## 620. CoWM: Budget-Adaptive Latent Planning with Action-Coherent World Model

**arXiv ID:** 2612.28519 | [PDF](https://arxiv.org/pdf/2612.28519v1)

**作者:** Xin Wen `[一作]`, Ruimao Zhang `[通讯]`

**关键词:** `Robotics` `Computational Efficiency` `Representation Learning` `Optimization` `Robotic Intelligence` `Transformer` `Diffusion model` `Flow-based Model` `World Model` `Image` `Sequential`

基于JEPA的世界模型在视觉规划中面临一个挑战：如何将预测的潜在动力学转化为控制动作，因为模型预测控制等方法计算开销大，限制了其在资源受限平台上的适用性。为解决这一问题，作者提出了CoWM——一种轻量级的动作一致性世界模型，它用学习得到的动作提议生成与并行未来评估取代了迭代式的提议分布优化。CoWM在共享的扩散Transformer（DiT）中采用了基于流匹配的动作头（Action Head）和动作条件化的潜在头（Latent Head），通过共享表示以及训练过程中的估计动作输入，促进所生成动作与预测未来之间的兼容性。一个预算自适应的推理框架包含三种模式——用于直接执行动作的CoWM-Prediction、用于并行提议评估与选择的CoWM-Selection，以及用于有界梯度优化的CoWM-Refinement——可在无需重新训练的情况下实现灵活的延迟-质量权衡。在四种计算平台上的八项视觉控制任务中，CoWM-Selection仅用1065万个参数即取得98.25%的平均成功率，并在全部四个平台上相比LeFlow实现了2.87至9.23倍的决策延迟加速。

---

## 621. Edge-native universal neural holography without carrier gratings

**arXiv ID:** 2612.28516 | [PDF](https://arxiv.org/pdf/2612.28516v1)

**作者:** Yunru Gao `[一作]` (Shanghai University), Nanxing Chen `[通讯]` (Harbin Institute of Technology)

**关键词:** `Graphics` `Computational Efficiency` `Optimization` `Generation` `Transformer` `Image` `Physics Related`

现有用于增强现实与虚拟现实应用中实时光场重建的神经全息方法，往往会产生结构化的高频相位伪影，并依赖载光栅和空间滤波，从而牺牲了光学效率并增加了系统复杂度。为解决这一问题，作者提出了 Holo-former——一种轻量且通用的神经-物理融合框架，用于纯相位全息，无需载光栅或空间滤波。Holo-former 将分层 Transformer 表征与少步物理引导投影相结合，学习全局波前先验，以正则化欠定的逆波传播问题，同时降低模型复杂度并抑制周期性相位伪影。该系统仅需 0.87 M 参数和 4.95 GMACs 计算量，取得了 0.9286 的 SSIM 和 0.1477 的 LPIPS。在 NVIDIA Jetson 边缘平台上部署时，完整流程可运行于约 12 帧每秒，实现动态场景的实时采集与全息重建，作者将其视为迈向通用、高效、边缘原生全息显示的紧凑技术路径。

---

## 622. SightLine: What a Vision-Language Model Reads From an Image Is Not What It Answers From

**arXiv ID:** 2612.28565 | [PDF](https://arxiv.org/pdf/2612.28565v1)

**作者:** Qingtao Xia `[一作]` (Harbin Institute of Technology), Jie Liu `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality`

本文挑战了"视觉-语言模型的答案源自其内部状态中可读取的信息"这一假设，证明语言模型可以覆写一个完全可读的标签，转而通过另一条路径给出答案。作者提出了SightLine方法：通过改变模型内部的某个值进行干预，用独立的探针验证该新值，再检查模型的答案是否随之改变。在一个图例查询任务中，某个符号的像素保持不变而其被指派的标签发生变化，探针能够以完美的准确率从该符号的视觉词元中读出被指派的标签，这证实了视觉编码器依据周围的图例将该标签写入了此处；然而在两款Qwen模型上，语言模型会用其中间层安装在这些词元上的另一个标签将其覆写，并保留原本的答案，即便在每一层都重新施加该标签也无法改变答案。答案实际上跟随的是通过八个注意力头传递的印刷标签，这种分离现象与通路在三个模型家族中均可复现。在不进行训练的情况下，向Qwen2.5-VL-7B中符号词元处注入某一行身份，可在两种版式中分别使68%和88%的评测样本对的答案切换为所预测的标签，而反转注入则使答案切换回去，从而引导同样的八个注意力头指向另一个印刷标签。在真实图表上，答案同样跟随印刷标签。在自然基准测试中，一种图像质量特征在四个模型家族中均可读取，并能跨退化类型泛化，却无法预测模型在哪些样本上出错。作者据此得出结论：判断模型是否使用某项内部信息，恰当的检验方式是覆写而非读取。

---

## 623. What does utm_source=chatgpt.com on a visit prove? Measurements on one site, December 2026

**arXiv ID:** 2612.28568 | [PDF](https://arxiv.org/pdf/2612.28568v1)

**作者:** Keisuke Watanabe `[一作]` `[通讯]` (Glasp Inc.), Keisuke Watanabe (Glasp Inc.)

**关键词:** `Information Retrieval` `Safty and Privacy` `Large Language Model` `Text`

本研究考察网站访问中出现的 URL 参数 utm_source=chatgpt.com 是否构成有效证据，能够证明 ChatGPT 曾将某页面作为信息来源，或某链接源自 ChatGPT 的回答。研究者的测试方式是：于 2026 年 12 月在一个新创建的小型网站上点击链接，并在每次测试前将实验方案记录在带有时间戳的代码仓库中。在 ChatGPT 的免费网页应用中，凡是点击其回答中指向他们页面的链接，每一次访问都带有该标签且不含 referrer（20 次点击共 20 次；95% 精确区间为 83% 至 100%），并且当链接被从回答中复制出来或在共享对话页面中查看时，该标签依然存在。然而，当研究者将完整 URL 粘贴到聊天中并要求 ChatGPT 返回该链接时，返回的链接在三个不同实验分支的全部 5 次请求中都带有该标签（各分支为 48% 至 100%），其中包括 ChatGPT 的代理在八天前曾请求过的页面、在可用 CDN 日志中找不到来自 ChatGPT-User、OAI-SearchBot 或 GPTBot 的任何匹配请求的页面，以及返回 404 错误的地址。而由研究者自己在消息中发送的同一地址则不带该标签，这说明带标签的访问本身并不足以确立 ChatGPT 引用了该页面、其代理曾请求过该页面，甚至不足以确立 ChatGPT 显示过该链接，因为任何人都可以附加该标签。在同一实验设置下的对比测试中，来自 Claude 网页应用的点击既不带该标签也不带 referrer（两轮测试分别为 0/20 和 0/15），而来自 Perplexity（10 次）和 Gemini（9 次）的点击带有 referrer 但不带该标签。所有结果均为描述性计数，仅基于单一网站、每个助手一个账号、一个自动化浏览器以及数天的测试。

---

## 624. From Sparse and Missing Labels to Expert-Validated 3D Tumor Masks: An Iterative Semi-Automated Framework for CT

**arXiv ID:** 2612.28685 | [PDF](https://arxiv.org/pdf/2612.28685v1)

**作者:** Venkata Narayana Bommanaboina `[一作]` (University of Tartu), Dmytro Fishman `[通讯]` (University of Tartu)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Data-Centric Learning` `Convolutional Neural Network` `Image` `Biomedical Data` `Computed Tomography`

精确的三维肿瘤标注对于训练医学图像分割的深度学习模型至关重要，但人工标注耗时且需要放射学专业经验，而许多公开的CT数据集仅包含弱标注（如关键层面的病灶标记）甚至完全没有病灶标签。为解决这一问题，作者提出了一种半自动化的"人在回路"框架，能够在放射科医师极少参与的情况下生成经专家验证的三维肿瘤标注，并声称是首个能在单一流程中同时处理弱标注数据集和完全无标注数据集的方法。对于弱标注数据集，nnInteractive将二维病灶标记转换为初始三维伪标签；对于无标注数据集，则由器官特异的nnU-Net模型自动生成伪标签。与需要反复人工修正的方法不同，放射科医师只需对生成的标注进行接受或拒绝操作：被接受的样本加入训练集以提升分割模型性能，被拒绝的样本则在后续迭代中利用更新后的模型重新处理。该框架在DeepLesion和PanTS数据集上进行了评估，共产生1,014个经专家验证的三维标注，平均每例审核时间不足一分钟。使用经过验证的PanTS标注重新训练后，肾脏肿瘤分割及两个评估测试集上的下游任务性能均得到提升，但源自DeepLesion的标注未能持续改善肝脏和胰腺的分割效果，凸显了数据集兼容性的重要性。总体而言，该框架表明交互式人工智能能够高效地从弱标注和无标注CT数据集中生成经专家验证的三维肿瘤标注，同时显著降低放射科医师的工作负担。

---

## 625. Real-Time Residual-Stabilized Cartesian Backbone Dynamics for Planar Tendon-Driven Continuum Robots

**arXiv ID:** 2612.28708 | [PDF](https://arxiv.org/pdf/2612.28708v1)

**作者:** Ke Wu `[一作]`, Jian S. Dai `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Ordinary Differential Equation` `Time Series` `Physics Related`

为实现腱驱动连续型机器人的任务空间反馈与状态估计，本工作仅以骨架位置的两个笛卡尔分量作为构型场来建立平面腱驱动连续型机器人的动力学模型，从而将传统的位置—转角模型中的两个平面力平衡方程和面外弯矩平衡方程约化为两个耦合的偏微分方程，使完整的笛卡尔骨架形状成为直接输出。该模型支持力驱动与位移驱动，无需显式求解腱与骨架之间的分布相互作用力，并考虑了轴向压缩、弯曲、转动惯量、分布外载荷以及力学性能、几何构型和腱布线在空间上的变化。在完成空间降维后，对残差衰减动力学加以规定并解析计算其时间导数，从而得到一种显式的残差稳定化格式，其加加速度（jerk）具有闭式表达式，每次更新仅需一次线性求解。预测的骨架形状与几何可变应变（GVS）参考模型一致。在50 μs的时间步长下，所提格式在全部四组仿真中均保持动力学残差有界，而显式欧拉法在其中三组中表现出残差急剧增长。计算成本平均为每次更新0.0984 ms，约为GVS更新时间的十二分之一。在四次硬件试验中，归一化骨架位置平均误差在快速阶跃响应期间最高为4.9%，其余三次试验中均低于2.4%，表明该方法适用于任务空间估计与控制中的直接笛卡尔形状预测。

---

## 626. TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models

**arXiv ID:** 2612.28716 | [PDF](https://arxiv.org/pdf/2612.28716v1)

**作者:** Can Xiao `[一作]` (Beihang University), Lei Wang `[通讯]` (Beihang University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

本文研究的问题是：在显存预算紧张时，将混合专家（MoE）模型的冷专家卸载至 CPU 可以避免 PCIe 传输，但标准 CPU 内核与 GPU Tensor Core 的数学运算存在细微差异，会改变贪心解码轨迹并使已缓存的 GPU 前缀失效。作者提出的问题是：CPU 能否在服务速度下运行冷专家，同时与已部署 GPU 的预采样 logits 逐位一致？为此，他们提出了 TwinCore——它将输出通道映射到 AVX2 向量通道上，以复现原生 Tensor Core 及融合激活的算术行为；与 GPU 共享同一份主机端权重布局，从而避免重复存储与重新打包；并在显存上限约束下将资格门控与 GPU 就地恢复机制相结合。在 Qwen4-35B-A3B-FP8 以及 Qwen3-Omni-30B-A3B-Instruct 的 BF16 文本思考模型上，TwinCore 在每个合格步骤上都能实现与原生 logits 逐位一致。在批大小为 16、FP8 占用 15 GiB 的条件下，其吞吐量达 156.1 tok/s（为 GPU 暂存方案的 2.10 倍），保留了常规混合方案吞吐量（159.7 tok/s）的 97.8%，并使在线服务吞吐量中位数提升 +45.78%；在 BF16、23 GiB 条件下，其速度为暂存方案的 2.34 倍。在共享池式 vLLM 多轮对话场景（BF16，批大小 8）中，TwinCore 将每请求的前缀复用从 114 个 token 提升至 272 个，使首个可见 token 的时延降低 41.81%（首 token 吞吐量提升 1.72 倍）。端到端的缓存收益依赖于共享的原生前缀池以及确定性的参考执行。

---

## 627. FedLiMuon: Memory-Efficient and Communication-Efficient Federated Muon Algorithms

**arXiv ID:** 2612.28684 | [PDF](https://arxiv.org/pdf/2612.28684v1)

**作者:** Zijun Ye `[一作]` (Nanjing University of Aeronautics and Astronautics), Feihu Huang `[通讯]` (Nanjing University of Aeronautics and Astronautics)

**关键词:** `Machine Learning` `Optimization` `Federated Learning` `Computational Efficiency` `Convolutional Neural Network` `Transformer` `Image`

Muon优化器通过正交化梯度动量来更新矩阵参数，最近在预训练大型矩阵值模型方面已超越AdamW，但现有的联邦Muon变体仍面临状态内存开销大和通信复杂度高的问题。为此，本文提出了FedLiMuon，一种内存高效且通信高效的联邦Muon算法，该算法利用动量的低秩压缩来降低状态内存开销，并采用双向压缩通信协议，将动量的上行和下行通信量同时从O(mn)降至O((m+n)r̂)，其中r̂ = r̂₁ + r̂₂，r̂₁和r̂₂分别为全局动量和局部动量的目标低秩，二者均远小于min(m,n)。作者还基于基于动量的方差缩减技术进一步提出了加速变体FedLiMuon⁺。在理论上，作者证明了FedLiMuon⁺在求解非凸优化的ε-稳定点时具有O(ε⁻³)的样本复杂度、O((m+n)r̂ε⁻²)的通信复杂度以及O((m+n)r̂₂)的内存开销。在CNN、ViT和NanoGPT预训练上的大量实验验证了所提方法的有效性。

---

## 628. RAC-Nav: Benchmarking and Improving Social Robot Navigation in Dynamic Human Environments

**arXiv ID:** 2612.28726 | [PDF](https://arxiv.org/pdf/2612.28726v1)

**作者:** Mengyang Li `[一作]` (ShanghaiTech University), Yuexin Ma `[通讯]` (ShanghaiTech University)

**关键词:** `Robotics` `Robotic Intelligence` `Safty and Privacy` `Autonomous Driving` `Transformer` `Large Language Model` `Vision Language Model` `Multimodality` `Benchmark`

社会机器人导航需要同时达成目标、避让行人并遵守空间规则，而标准的到达率指标仅能衡量第一个维度。作者提出了RAC-Nav框架，它结合了闭环基准测试（RAC-NavBench）与实时安全监测机制（RAC-Harness）：该基准涵盖32个室内、室外及过渡场景，总面积超过170万平方米，包含269条总长15.8公里的路线，以及横跨三种嵌套人群密度的1614个PointGoal与视觉语言导航（VLN）任务。在对25种专用策略、两个开源视觉语言模型、四个前沿大语言模型以及人类远程操控进行评估后，研究发现尽管合规性较高，人群仍会严重损害安全到达率：前沿大语言模型在中等人群密度下的PointGoal平均到达率为78.1%、VLN为61.7%，但其中无机器人主动接触的安全到达率分别仅为21.1%和12.5%，低于人类VLN的28.1%安全到达率。作者还表明，与离散控制相比，委托控制可将API成本降低最多62%，但会降低全部四个模型的PointGoal安全到达率；而10赫兹的预测式防护模块可在不额外调用大语言模型的情况下提升安全到达率；在阻塞式执行下，汇总的GPT-6.2 Astra安全到达率从推理时暂停仿真时的17.2%降至实时条件下的6.3%。RAC-Harness通过异步缓冲与预测式防护相结合且无需重新训练，弥补了上述不足，使实时汇总安全到达率提升5.2倍至32.8%（其中VLN为28.1%，与观察到的人类表现相当），暂停条件下提升2.7倍至46.9%，并将实时RAC-SR@80从4.7%提升至25.0%；该防护机制可直接部署于四足与人形机器人，能够避让行人，并在云端调用期间保持运动。作者得出结论：安全的社会导航需要在实时条件下联合评估到达、避让与合规性，同时对高层决策之间的局部运动进行监督。

---

## 629. Agents Recognize Source Inconsistency but Rarely Act on It: Decision-Time Mediation for Grounded Resolution

**arXiv ID:** 2612.28658 | [PDF](https://arxiv.org/pdf/2612.28658v1)

**作者:** Mohan Li `[一作]` (Università della Svizzera italiana), Marc Langheinrich `[通讯]` (Università della Svizzera italiana)

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Multimodality`

能够整合异质信息来源（如用户指令、外部网页观测以及智能体自身维护的状态）的智能体，可能会遭遇多个看似合理的信息来源支持与决策相关的不相容断言的情形，此时并无原则性依据可用来优先采信某一来源。这一问题被称为来源不一致性（Source Inconsistency，SOIN），相较于存在预定义正确来源、权威层级或对抗性注入信号的情形，它对现有研究而言关注得更少。作者研究了智能体能否识别SOIN、在决策时SOIN仍未被解决时它们会如何表现，以及显式的SOIN检查能否改善有据可依的解决效果。在五个模型及受控的网页智能体设置中，他们发现存在显著的"识别—行为"落差：显式的SOIN检测准确率最高可达100.00%，但自发的解决率仍然很低，智能体反而表现出具系统性的、依赖于来源的固守倾向。为解决这一问题，作者提出了一种无需训练、与模型无关的行动前机制，用于显式检查SOIN并将检查结果提供给下游的调解环节。在冲突案例中，提供完整的检查结果可使有据可依的任务成功率提升至62.51%–100.00%，其中五个模型中的四个达到99.13%–100.00%，同时在无冲突案例中的成功率仍保持在98.82%–100.00%，且多数模型的性能接近理想（oracle）条件。当基于DOM的观测与视觉观测不一致时，同样的"识别—行为"落差与干预收益依然存在，这确立了未被解决的来源不一致性是一个独立的可靠性问题，并表明显式的SOIN检查为从冲突识别走向有据可依的解决提供了切实可行的桥梁。

---

## 630. Music Emotion Recognition Using Interpretable MIDI Features: An Empirical Study of 6,000 XMIDI Files

**arXiv ID:** 2612.28653 | [PDF](https://arxiv.org/pdf/2612.28653v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Sound` `Classification` `Recognition` `Explainability and Interpretability` `Audio` `Tabular`

本实证研究考察了基于可解释MIDI特征训练的机器学习模型能否区分音乐所传达的11种情绪。作者从XMIDI数据集中随机抽取6,000个文件，经清洗与去重后保留5,951个，并为每首乐曲提取63项特征，涵盖基本统计量、调性、和声、节奏、旋律与乐器配置。作者在893首留出样本上比较了四种分类器——逻辑回归、随机森林、LightGBM和多层感知机。LightGBM表现最佳，准确率为44.6%，宏平均F1值为0.449，显著优于仅使用流派信息的基线模型（宏平均F1为0.134）。在各类特征中，乐器与和声特征相较于基本特征带来的增益最大。作者还报告称，高唤醒与低唤醒情绪可被区分，准确率达82.1%；在未见过流派上进行评估时，宏平均F1值仍保留了86.4%。作者据此得出结论：可解释的MIDI特征蕴含有效的情绪信息，其中乐器配置与和声的贡献最大，但需更大样本以进一步验证这些发现。

---

## 631. AnySole: Visual-Tactile Human Motion Reconstruction under Visual Failure

**arXiv ID:** 2612.28751 | [PDF](https://arxiv.org/pdf/2612.28751v1)

**作者:** Yuxuan Fang `[一作]` (Tsinghua University), Xiu Li `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Representation Learning` `Domain Adaptation` `Video` `Multimodality` `Sequential`

基于单目视觉的人体运动重建在身体被遮挡、目标离开视野或视频中断时会失效，而在视觉输入逐渐退化直至完全丢失的情况下如何维持运动恢复，尚未得到系统研究。作者提出AnySole，一种视觉—触觉融合框架，通过模态专用编码与共享运动解码构建统一的运动表示，并采用模态组合预训练与视觉退化感知自适应策略，使模型在视觉可靠时融合两种模态，在视觉退化时利用触觉信息进行补偿，在视觉完全丢失时仅凭足底信号恢复身体姿态，同时由独立的触觉—惯性分支恢复根轨迹。作者在新采集的同步单目视频、足底信号与动作捕捉数据上，针对下半身遮挡、场景遮挡和时间丢帧等条件对该框架进行了评估。作者报告称，AnySole通过利用触觉信息改善了视觉退化条件下的运动重建效果，即使在视觉完全不可用时仍能恢复人体姿态与轨迹。

---

## 632. High-Fidelity Dynamic 3D Reconstruction with Persistent Topology and Dense Correspondence

**arXiv ID:** 2612.28722 | [PDF](https://arxiv.org/pdf/2612.28722v1)

**作者:** Laura Neschen `[一作]` (Inria), Jean-Sébastien Franco `[通讯]` (Inria)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Optimization` `Neural Radiance Field` `Mesh` `Video`

本文提出了ShapeFlow，一种用于任意变形物体高保真重建的方法，能够在保证拓扑持续一致的同时实现稠密的时间对应关系。现有方法存在局限：网格变形模型通常依赖于预定义的模板，而神经四维表示则未必能在时间上保持一致的表面拓扑。ShapeFlow通过一种全新的四维表示解决了这些问题，该表示融合了隐式、显式与稀疏三种元素，将动态物体建模为一个隐式规范形状，并通过可微网格提取将其与一个尽可能刚性（as-rigid-as-possible）的显式变形模型相连接，从而同时实现几何建模与稠密时间对应关系的提取。稀疏网格结构保证了高效处理以及高分辨率下的网格提取。该方法的输出是具有持续表面拓扑的高保真变形网格，可为纹理迁移和动画等下游应用带来便利。实验表明，ShapeFlow在对应关系估计方面优于当前最先进的方法，在动态三维重建方面与强基线方法表现相当，并且独特地具备生成持续拓扑的优势。

---

## 633. Don't Drop the Weak Pairs: Alignment-Aware Distillation of Vision-Language Models

**arXiv ID:** 2612.28714 | [PDF](https://arxiv.org/pdf/2612.28714v1)

**作者:** Marc Lafon `[一作]` (Valeo.ai), Renaud Marlet `[通讯]` (Valeo.ai)

**关键词:** `Computer Vision and Pattern Recognition` `Knowledge Distillation` `Representation Learning` `Data-Centric Learning` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality`

大规模视觉-语言预训练通常会通过过滤对齐较差的图文对来提升效果，但本文表明这一直觉并不能完全迁移到视觉-语言蒸馏任务中：在对齐较弱的图文对上，教师模型仍可通过特征蒸馏、关系蒸馏或表征蒸馏提供有价值的监督信号。为此，作者提出了对齐感知蒸馏（Alignment-aWare Distillation，AWD），这是一种软门控机制，利用教师的图文相似度在样本级别上调制对齐敏感型目标：对齐良好的图文对接受更强的对比监督，而对齐较弱的图文对则更多依赖教师信号；该门控由已有的教师模型计算得出，几乎不带来额外开销。在CC12M和DataComp-M数据集上，AWD持续提升了CLIP-KD的效果，并与ACID等自适应数据筛选方法互补，同时该方法也能改善TIPSv2的蒸馏效果，说明其收益可推广至不同的蒸馏方案。总体结论是：在视觉-语言蒸馏中，与其丢弃对齐较弱的图文对，不如对其重新加权。

---

## 634. $M^3$-DETECT: Black-Box Auditing of Benchmark Contamination in Medical Multimodal Large Language Models

**arXiv ID:** 2612.28670 | [PDF](https://arxiv.org/pdf/2612.28670v1)

**作者:** Yuezhe Yang `[一作]` (Institute of Translational Medicine, Shanghai Jiao Tong University), Lei Bi `[通讯]` (Institute of Translational Medicine, Shanghai Jiao Tong University)

**关键词:** `Machine Learning` `Safty and Privacy` `Data-Centric Learning` `Transformer` `Large Language Model` `Vision Language Model` `Prompt Engineering` `Image` `Text` `Multimodality` `Biomedical Data` `Benchmark`

基准污染可能虚高医疗多模态大语言模型（MLLM）所报告的性能，但独立评估者通常无法获取模型内部结构或训练语料，而仅凭生成的报告又难以判读，因为放射报告模板、提示词敏感性以及语言熟悉度都可能模拟出训练数据复用的假象。为解决这一问题，作者提出 M3-DETECT——一个仅依赖生成回复的黑盒审计框架，并将分析划分为三个层次：第一层衡量对候选报告中独特内容的复原程度；第二层检验这种复原能力在不同提示词下是否持续存在，并依据外部标注者的判断保持临床一致性；第三层考察该信号是否遵循图像—报告的关联规律，采用配对查询、无图像查询和临床诱饵查询，并辅以受控的正确配对与打乱配对实验以及用于归因检验的反向查询。在受控实验中，保留的图像—报告配对产生了可重复的归因信号；打乱配对会抑制该信号，而查询训练时原本对应的图像则能使其恢复。这些结果在多次独立训练运行中保持一致，并可跨模型、跨数据集迁移，不过可检测性会随暴露强度和模型配置而变化。在冻结阈值的情况下，完整流程在留出对照集上未观察到假阳性。

---

## 635. A Polynomial-Time Algorithm for 2-SEFE

**arXiv ID:** 2612.28657 | [PDF](https://arxiv.org/pdf/2612.28657v1)

**作者:** Simon D. Fink `[一作]` (TU Wien), Ignaz Rutter `[通讯]` (University of Passau)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Graph`

固定边同时嵌入问题（2-SEFE）询问的是：定义在同一顶点集上的两个平面图 G1 和 G2 是否存在平面绘制方案，使得它们在共享边上的绘制完全一致。这一问题在约二十年间一直处于未解决状态。作者提出了一个多项式时间算法来求解 2-SEFE 问题，从而解决了图绘制领域这一核心开放问题。

---

## 636. Video Polygon Annotator A Tool for Key-Frame Polygon Annotation of Video

**arXiv ID:** 2612.28642 | [PDF](https://arxiv.org/pdf/2612.28642v1)

**作者:** Anubhab Maity `[一作]` (Indian Statistical Institute), Sushmita Mitra `[通讯]` (Indian Statistical Institute)

**关键词:** `Computer Vision and Pattern Recognition` `Data-Centric Learning` `Video`

视频多边形标注工具（Video Polygon Annotator，VPA）是一款用于基于多边形的手动视频标注的桌面应用程序，用户可在选定的关键帧上围绕感兴趣区域绘制多边形，工具据此生成二值掩膜及标注后的视频。多边形坐标存储于 JSON 文件中，二值掩膜则保存为 PNG 图像。该应用可在 Windows 系统上运行，无需用户安装 Python，旨在支持不同研究领域中的标注任务。本文介绍了标注工作流程、安装步骤、应用输出、当前功能特性以及未来开发的方向。

---

## 637. On-the-fly Knowledge Distillation of Vision Foundation Models on Ultra-low-power MCUs

**arXiv ID:** 2612.28663 | [PDF](https://arxiv.org/pdf/2612.28663v1)

**作者:** Elia Cereda `[一作]` (Dalle Molle Institute for Artificial Intelligence, USI-SUPSI), Daniele Palossi `[通讯]` (Dalle Molle Institute for Artificial Intelligence, USI-SUPSI)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Knowledge Distillation` `Computational Efficiency` `Domain Adaptation` `Robotic Intelligence` `Convolutional Neural Network` `Transformer` `Image`

部署在毫瓦级以下微控制器单元（MCU）上的小型视觉模型，在克级机器人中面对域偏移时往往泛化能力较差；虽然设备端微调可以缓解这一问题，但通常需要在现场任务执行过程中提供监督信号。本工作提出了一种设备端知识蒸馏方法：由一个拥有2377万参数的DINOv3视觉Transformer（ViT）教师模型以1.07 Hz的频率运行并生成伪标签，用于微调一个拥有9.8万参数的卷积神经网络学生模型（运行频率为140.6 Hz），二者均在同一款超低功耗GWT GAP9 MCU上执行。DINOv3教师模型被量化为INT8并采用逐词元（per-token）缩放，与FP32相比达到97%的余弦相似度；同时扩展了GAP9的部署工具链以支持学生模型的训练。在真实的无人机竞速PencilNet门检测数据集上，蒸馏使学生模型平均提升11.64个百分点，联合准确率从46.21%提高到57.85%，与使用真实标签微调所得的58.14%相当，而全部过程仅需29.8分钟的设备端耗时和148.27焦耳的能耗。

---

## 638. Cultural norms shape how scientists negotiate peer review

**arXiv ID:** 2612.28656 | [PDF](https://arxiv.org/pdf/2612.28656v1)

**作者:** Huihuang Jiang `[一作]` (Beijing Normal University), An Zeng `[通讯]` (Beijing Normal University)

**关键词:** `Digital Libraries` `Large Language Model` `Text` `Tabular`

本研究考察不同文化环境中的科学家在回应同行评议批评时，是遵循单一的普遍性规范，还是其文化背景塑造了协商模式。作者分析了2017年至2025年间发表于《自然·通讯》（Nature Communications）的45,144篇文章中结构化的审稿人—作者往来交流，并将其与OpenAlex职业记录、四种全球文化价值框架以及神经网络AI编辑测量指标相结合，发现了一条贯穿各学科的文化断层线：东亚的关系性顺应与西方的辩证式协商。在批评类型与严厉程度保持不变的条件下，东亚作者选择完全接受的比例比西方同行高出8.3个百分点，选择明确反驳的比例低2.4个百分点，但一旦进行反驳，其条件性说服率并未更低。修改差距中近三分之二源自作者一方，该差距与国家层面的个人主义程度高度相关（r = -0.89），在同一所西方大学中由同源东亚学者组成的通讯作者团队内部呈超加性放大，并随东亚职业出身程度单调递增。在东亚作者的文章中，高强度的实质性修改与"顺从红利"相关：三年内被引次数高出15.7%，第二轮批评负担的降幅锐减2.3倍。然而，在ChatGPT出现之后，经AI编辑的文本扩大了东亚式的恭维性赞美，却未提升实质性修改，呈现出一种修辞与实质的脱耦，表明全球化机构与智能工具仍在经由持久的文化规范被过滤和重塑。

---

## 639. Generalize or Remember? Rethinking Generative Recommendation from a Data-Centric Perspective

**arXiv ID:** 2612.28748 | [PDF](https://arxiv.org/pdf/2612.28748v1)

**作者:** Yu Wang `[一作]` (Hefei University of Technology), Richang Hong `[通讯]` (Hefei University of Technology)

**关键词:** `Information Retrieval` `Recommendation System` `Knowledge Distillation` `Data-Centric Learning` `Sequential`

本文研究了生成式推荐系统在何种情况下应当进行泛化、何种情况下应当进行记忆，认为语义ID虽然能够实现相关知识在相关物品之间的迁移，但有效复用跨用户反复出现的交互模式同样重要。作者采用以数据为中心的视角，依据交互实例的目标转移是否得到跨用户重复行为的支撑，将交互实例划分为记忆子集与泛化子集，并发现记忆专门化能够提升记忆子集上的性能，却会损害泛化性能与整体性能，且来自两个子集的梯度经常发生冲突。为缓解这一权衡，作者提出了MemOPSD，一种记忆驱动的在策略自蒸馏框架：它在重复出现的交互上训练一个记忆专门化的教师模型，并仅将教师知识选择性地迁移至记忆样本，同时在全部训练实例上保留原有的生成式推荐目标；此外，该框架沿学生模型生成的语义ID轨迹进行在策略蒸馏，而非依赖固定前缀——后者在推理时会与学生模型的实际状态产生偏差。在三个基准数据集和四种生成式推荐骨干网络上的实验表明，该方法在整体推荐性能与记忆推荐性能上均取得了一致的提升。

---

## 640. Spatially Generalizable 3D Human Pose Estimation Using Distributed Streamlined mmWave Radars

**arXiv ID:** 2612.28641 | [PDF](https://arxiv.org/pdf/2612.28641v1)

**作者:** Qian Li `[一作]` (Peking University), Renjie Zhao `[通讯]` (Johns Hopkins University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Multimodality` `Benchmark`

本文针对基于毫米波雷达的三维人体姿态估计中空间泛化能力有限、硬件成本较高等挑战，提出了 mmSpaceRig——一个同步采集系统，由六个低成本 1T3R 雷达、一个 3T4R 雷达和五个相机组成，并构建了 mmSpace 基准数据集，包含 61.9 万帧时间对齐数据，涵盖六种人体位置、六种朝向和四种雷达布局。作者提出了 mmGeoFuse，一种几何感知的多视角框架，它在每个雷达的局部坐标系中估计骨盆位置和身体姿态，利用已知传感器几何关系对各视角预测结果进行对齐，并通过互补视角与时间信息细化骨骼朝向。与性能最优的 3T4R 雷达基线相比，六路 1T3R 配置在未见位置上将绝对 MPJPE 降低了 87.6%，在未见朝向上降低了 47.7%。消融实验表明，显式几何融合是实现对未见雷达布局泛化的关键因素，且仅使用四个 1T3R 雷达的配置在所评估的位置与朝向测试中即可达到或超过 3T4R 基线的性能。

---

## 641. When Do Pathwise Policy Gradients Beat REINFORCE? Smoothing and Support in World Models and Simulators

**arXiv ID:** 2612.28750 | [PDF](https://arxiv.org/pdf/2612.28750v1)

**作者:** Jie Zhang `[一作]` `[通讯]` (Changchun Institute of Optics, Fine Mechanics and Physics, Chinese Academy of Sciences), Jie Zhang (Changchun Institute of Optics, Fine Mechanics and Physics, Chinese Academy of Sciences)

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `World Model`

本文研究了在何种条件下，通过对模型进行微分以获得回报梯度的逐路径（一阶，FO）策略梯度会优于零阶（ZO）得分函数估计器（如REINFORCE或PPO）。这一研究的动机在于，实践中这两类方法反复更替，却缺乏机理层面的解释——例如Dreamer在V1和V2中使用逐路径梯度，而在V3中转向了REINFORCE。作者认为，估计器的选择远不如两个问题属性重要：目标函数如何被平滑化，以及优化器在何处具有支撑。他们建立了三项结果：第一，不完美的参考模型会在一个与尺度无关的阈值之外制造出虚假的局部极大值，而足够的探索噪声可以消除它，因为含噪的FO与ZO在任意噪声水平下都具有相同的期望梯度，这意味着决定能否逃离的是噪声而非估计器，而由质量法则决定哪个峰最终胜出；第二，回归式世界模型同样会平滑动力学，但仅限于其数据覆盖范围之内，这一限制对两种估计器同等地构成约束；第三，ZO需要起始状态靠近解，其代价随任务长度呈指数增长，而FO则只需锚定在参考模型附近的短时域滚动。这些预测通过在一个22参数的倒立摆和一个一维接触墙任务上的预注册实验得到验证，并且在低维稀疏奖励控制任务上的消融实验也与理论分析相吻合。

---

## 642. What Should Students of Machine Learning Still Learn?

**arXiv ID:** 2612.28743 | [PDF](https://arxiv.org/pdf/2612.28743v1)

**作者:** Jörg Frochte `[一作]` `[通讯]` (Bochum University of Applied Sciences), Jörg Frochte (Bochum University of Applied Sciences)

**关键词:** `Computers and Society` `Agentic AI`

本文探讨在AI智能体已能独立承担学生过去须自行完成的应用与实现工作之后，机器学习入门课程应如何重新设计。作者主张，教学重心应从"产出"转向"理解与判断"，其中判断涵盖设定分析目标、核查分析结果并对其负责。为建立基线，作者对德国134所公立院校的224个机器学习与人工智能入门模块进行了普查，考察的是AI智能体出现之前的课程手册。结果显示，在将产出物列为目标的模块中，59%的模块没有任何一项要求对结果进行评估或解释的学习成果；没有任何模块将"与朴素基线进行比较"列为学习成果；推导分析目标仅出现在15%的课程中；四分之一的模块不要求学生必须通过任何实践环节。基于这些发现，作者提出了五条关于实践工作的原则，其中包括大学应向所有学生提供同一智能体，以及考核通过应取决于在不使用该智能体的情况下进行的讨论。

---

## 643. When Segmentation Shapes Explanation: A Preliminary Study of LIME Reliability in Administrative Document Image Classification

**arXiv ID:** 2612.28747 | [PDF](https://arxiv.org/pdf/2612.28747v1)

**作者:** Quentin Telnoff `[一作]` (Itesoft), Antoine Doucet `[通讯]` (University of La Rochelle)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Hyperparameter Search` `Convolutional Neural Network` `Image`

局部事后解释方法在深度文档分类器中被广泛使用，但其可靠性取决于若干很少被联合考察的设计选择。这项初步研究对将LIME应用于RVL-CDIP数据集上的ResNet-50分类器进行了受控的实证考察，系统性地变动分割策略、掩码基线、距离函数、核宽度、模型输出以及扰动预算，并通过一致性、正确性和局部保真度等属性来评估解释结果。结果表明，分割方式通过界定可解释表示及其维度而强烈影响解释的稳定性，而扰动预算则支配着代理模型估计的波动性。具体而言，粗粒度网格和基于OCR的表示能够以更少的扰动获得稳定的解释，其表现优于更精细的超像素分割或混合分割方式；此外，由OCR导出的区域还与文档文本相吻合，不过作者指出，这一观察到的优势部分源于维度较低，而并非仅归因于语义结构。这些发现凸显了表示、采样与局部性之间的交互作用，并为文档图像分类任务中LIME的配置提供了实践指导。

---

## 644. FastRebase: Online Low-Rank State Compression for Linear-Attention Decoding

**arXiv ID:** 2612.28739 | [PDF](https://arxiv.org/pdf/2612.28739v1)

**作者:** Sangheon Lee `[一作]` (Seoul National University), Hyuk-Jae Lee `[通讯]` (Seoul National University)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文针对线性注意力模型在批量解码过程中因反复访问固定大小的循环状态而产生大量内存流量这一挑战，提出了一种名为 FastRebase 的方法，该方法可选择性地将这些循环状态压缩为混合低秩表示，且无需在线执行奇异值分解。其核心洞见在于：秩分配与子空间跟踪可以解耦——FastRebase 利用衰减感知的离线校准来选择需要压缩的注意力头并确定其秩，同时其混合状态将低秩历史与近期键值关联的残差缓冲区相结合，从而实现周期性重基（rebasing），通过 GPU 友好的投影与小矩阵求解将子空间更新开销分摊到多个解码步骤上。该方法使用定制 Triton 内核实现，并在四种线性注意力模型（涵盖标量衰减、对角衰减和 delta 规则转移）上进行了评估，FastRebase 将循环状态流量降低了 67.1%–86.8%，同时在零样本准确率、长上下文困惑度和检索准确率方面与稠密基线 closely 接近。在 H100 GPU 上以批大小 128 测试时，流量降低带来了线性注意力循环 2.42–5.32 倍、端到端解码 1.49–2.39 倍的加速，且这些收益可推广至 Qwen3.5-9B 混合模型，FastRebase 在保持接近稠密模型质量的同时加速了解码。

---

## 645. A Foundation Model for Small-Molecule Annotation from Tandem Mass Spectra

**arXiv ID:** 2612.28738 | [PDF](https://arxiv.org/pdf/2612.28738v1)

**作者:** Xujun Che `[一作]` (University of North Carolina at Charlotte), Depeng Xu `[通讯]` (University of North Carolina at Charlotte)

**关键词:** `Machine Learning` `Classification` `Recognition` `Generation` `Retrieval` `Representation Learning` `Drug Discovery` `Transformer` `Sequential` `Biomedical Data`

串联质谱（MS/MS）是非靶向研究中小分子鉴定的主要手段，但绝大多数谱图仍未获得注释，而注释流程的每一个环节——谱库检索、分子式确定、结构检索、结构生成与谱图预测——目前都依赖各自独立的专用模型。作者提出了MS2FM，这是一个基础模型，它将一张谱图、其分子式、分子指纹和分子结构表示为单一token序列中相互对齐的若干条轨道，仅用一个Transformer通过读取部分轨道、写出其他轨道来执行各项任务，并辅以小型任务适配器实现专门化。在未接触测试分子及其近似类似物谱图的条件下训练后，当分子式已知时，MS2FM在MassSpecGym测试谱图中有45.1%将正确结构排在首位；若利用其自身的分子式注释结果作为先验按质量筛选候选，该比例升至60.3%；在90%精确度下可注释19.4%的测试谱图。在没有候选列表的情况下，它能对8.2%的谱图生成正确结构；当部分结构已知时（例如已知药物的代谢物），其在不同分子上的准确率为16%–69%，而在未提供分子式的测试设置中为36%–61%。基于其谱图嵌入构建的分子式注释，在具有实测前体质量的谱图中正确率达68.1%。除谱图预测外，MS2FM在每一个环节上都优于在同一测试谱图上评估的最强对比方法，表明单一模型即可覆盖整条注释链路。

---

## 646. LexBench-Web-Fetch: A Live-Web Content Acquisition Benchmark for Agent-Oriented Browsers and Web Tools

**arXiv ID:** 2612.28703 | [PDF](https://arxiv.org/pdf/2612.28703v1)

**作者:** Siqi Mai `[一作]` (Lexmount AI), Linkai Liang `[通讯]` (Lexmount AI)

**关键词:** `Information Retrieval` `Retrieval` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Text` `Multimodality` `Benchmark`

随着基于大语言模型的智能体日益依赖浏览器和网络工具来连接开放网络，实时网络内容获取这一独立任务的能力仍未得到充分评估。为填补这一空白，作者提出了 Webstone——一个开放的评估框架，支持跨多个赛道、基准和方法的端到端评估，并提供效果、延迟和成本方面的指标；在其网络获取（Web Fetch）赛道中，他们推出了实时网络内容获取基准 LexBench-Web-Fetch（LB-WF），其 v5.0.0 版本包含 532 项任务，涵盖八个类别，涉及静态、动态、热门及访问受限网页，以及文章、文档、网页内嵌媒体和直接媒体文件。除 HTTP 状态码和文本相似度之外，LB-WF 还采用任务专属的验收契约，在两种评估范围（主要内容与完整内容）下以程序化方式校验所交付的文本、结构化记录、资源链接和文件。基于五种浏览器网络获取配置的实验揭示，请求成功与符合任务要求的内容交付之间存在显著差异，且不同任务类别间的性能表现差异较大。通过版本化的基准资源和公开维护的排行榜，Webstone 旨在为面向智能体的浏览器和网络工具提供透明、可审计、多维度的比较。

---

## 647. SIFT: Spatio-Temporal Poisoning Defense for Heterogeneous Federated Learning

**arXiv ID:** 2612.28701 | [PDF](https://arxiv.org/pdf/2612.28701v1)

**作者:** Jingchun Zhang `[一作]` (Xidian University), Zhuo Ma `[通讯]` (Xidian University)

**关键词:** `Cryptography and Security` `Federated Learning` `Anomaly Detection` `Adversarial Attack`

许多现有的联邦学习抗投毒攻击防御方法在非独立同分布（Non-IID）场景下表现不佳，原因在于它们无法可靠地区分由异构数据分布引起的自然漂移与攻击者精心构造的对抗性扰动。为解决这一问题，本文提出了SIFT框架，其中包含两个关键机制。首先，引入了一种基于Wasserstein距离的分布对齐策略，其动机源于如下经验观察：相较于传统的距离度量或角度度量，Wasserstein距离能够更有效地放大Non-IID数据所导致的自然偏差与对抗性扰动之间的差异，从而通过逐层梯度偏差量化，识别出那些可能隐藏在正常客户端波动之中的恶意扰动。其次，设计了一种自适应判别间隔放大机制，其依据的洞察是：良性客户端的梯度演化轨迹在时间上往往趋于一致方向，而恶意客户端产生的梯度相对随机、偏离预期轨迹；该机制通过追踪客户端的长期行为偏差，动态校准每个客户端的检测阈值。在标准联邦学习基准上的大量实验表明，在非独立同分布场景下，SIFT取得了96.24%的平均真阳性率和2.37%的平均假阳性率，显著优于当前最先进的防御方法。

---

## 648. The Non-Player Character Bank

**arXiv ID:** 2612.28679 | [PDF](https://arxiv.org/pdf/2612.28679v1)

**作者:** Xiao Zhang `[一作]` (University of Groningen), Huiyuan Lai `[通讯]` (Nanjing University)

**关键词:** `Artificial Intelligence` `Generation` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文提出了非玩家角色库（NPCBank），这是一个旨在弥合大语言模型文本生成能力与可在开放世界游戏中有意义地生活的角色之间鸿沟的生态系统——在这类游戏中，居民通常受限于预先撰写的对话与关系分支。NPCBank 由三个组成部分构成：NPCBank Data，将角色锚定于源证据并将其转化为结构化的对话案例；NPCBank Web，公开角色、证据与评测契约以供查阅与标注；以及 NPCBank Lab，一个用于测试与基于模型的非玩家角色交互的演示游戏。该系统构建于一套能力本体、基于契约的案例模式，以及一个将源材料转化为角色表征与对话案例的构建智能体之上。首个版本包含 20,655 个案例，覆盖七款游戏中的 37 个非玩家角色，涉及 21 种对话能力。基于 NPCBank，作者提出了三项挑战——给定状态的扮演、消费级 GPU 推理以及长时程持续性——并报告称：模型在不同能力上表现不佳，消费级配置暴露出各自不同的质量—记忆与质量—延迟权衡，而角色扮演在长交互过程中仍然脆弱。

---

## 649. SOFT-VLA: Vision-Language-Action Policy for Proprioception-free Soft Robot Control and Continual Manipulation

**arXiv ID:** 2612.28667 | [PDF](https://arxiv.org/pdf/2612.28667v1)

**作者:** Nilay Kushawaha `[一作]` (New York University Abu Dhabi), Fares Abu Dakka `[通讯]` (New York University Abu Dhabi)

**关键词:** `Robotics` `Robotic Intelligence` `Vision-Language-Action Model` `Image` `Text` `Multimodality` `Sequential`

软机器人的控制与操作仍然面临挑战，原因在于其复杂形变难以建模，且机械透明的本体感知传感器难以集成。为解决这一问题，本文提出了 SOFT-VLA，一种紧凑的多模态策略，能够根据视觉观测、任务特定目标以及此前的气压指令预测气压变化序列，且无需本体感知反馈、物理标记物、嵌入式传感器或显式的机器人模型。该框架在 MuJoCo 中，使用一款配备夹爪的 AMI-Support 软体机械臂进行训练与评估，涵盖两项任务：以未来目标图像为条件的视觉轨迹跟踪，以及以自然语言指令为条件的连续抓取-放置。SOFT-VLA 在六个未见过的形状上实现了 1.60 毫米的平均误差，并在三物体抓取-放置任务中达到 83.3% 的准确率，同时通过演示回放保留了先前学到的技能。在这两项任务中，SOFT-VLA 均优于 Diffusion Policy 和 Robotics Diffusion Transformer，以更少的训练时间取得了更低的跟踪误差和更高的抓取-放置成功率。

---

## 650. Proof-producing Derivation of a Modern Regular Expression Matcher in Rocq

**arXiv ID:** 2612.28652 | [PDF](https://arxiv.org/pdf/2612.28652v1)

**作者:** Kacper F. Korban `[一作]` (École Polytechnique Fédérale de Lausanne), Clément Pit-Claudel `[通讯]` (École Polytechnique Fédérale de Lausanne)

**关键词:** `Programming Languages` `Text`

本工作提出了一个经过形式化验证的底层正则表达式匹配器，实现了线性的 PikeVM 算法，它由一个已有的经过形式化验证的高层模型出发，通过一种将关系式编译与传统验证式编译相结合的方法学生成 C 代码。该编译流水线定义了一种中间表示，并允许最终代码在由规约（契约）所指定的模板化组件的不同实现之间进行切换。一项关键技术是将高层模型上证明的不变量沿编译链进行传递，从而使得经过验证地使用有界且高效的数据结构成为可能。通过将编译正确性证明与高层模型的证明相结合，作者获得了他们所称的首个正则表达式匹配器的“规约到规约”验证，将 Warblre 的 JavaScript 正则语义与 CompCert 的 Clight 语义联系起来。所导出的经过验证的代码被证明可以集成到 V8 JavaScript 引擎中。在性能方面，所得实现明显优于另一个唯一经过验证的 PikeVM 实现，运行速度快于 V8 中现有的未经验证的 PikeVM 实现，并与最先进的 Rust Regex 库中未经验证的 PikeVM 实现性能相当。

---

## 651. Group-Relative Self-Verified Policy Optimization for Label-Free GUI Grounding

**arXiv ID:** 2612.28647 | [PDF](https://arxiv.org/pdf/2612.28647v1)

**作者:** Junlong Li `[一作]` (The Hong Kong Polytechnic University), Yi Wang `[通讯]` (The Hong Kong Polytechnic University)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Reinforcement Learning` `Vision Language Model` `Image` `Multimodality` `Benchmark`

本文研究面向图形用户界面（GUI）视觉定位的强化学习问题：在该任务中，依据预测点击是否落入标注目标区域而产生的二值奖励，当一组采样轨迹（rollout）全部得到相同结果时会失去信息量，并将"接近正确"与"严重偏离"两类错误压缩为完全相同的监督信号。作者观察到，许多接近正确的预测是以高置信度产生的，这表明模型往往已能识别出大致的目标区域，只是缺乏点击精度；因此他们认为缺失的监督并非额外的标注，而是一种能够利用模型自身近似定位结果的分级信号。为此，他们提出了组相对自验证策略优化（GSVPO），该方法通过采样多个全局点击候选、在熵自适应的放大视图中重新审视每个候选、将精修后的预测映射回原始坐标空间，并依据各候选与跨轨迹精修预测集合之间的一致性对其进行评估，从而将局部重观察与跨轨迹自验证转化为连续且无需标签的定位奖励，在不依赖真实坐标的情况下保留分级的空间区分度。所得到的信号可作为统一接口，用于免训练候选重加权、免标签测试时强化学习，以及为标准GRPO提供奖励增强。在六个GUI定位基准和六个视觉-语言模型上的实验表明，免训练的GSVPO在36个"模型-基准"组合中的32个上取得提升，平均提升6.03个百分点。

---

## 652. Do Large Language Models Read Mental States Consistently? Assessing Mental-State Recognition Using the Reading the Mind in the Eyes Test

**arXiv ID:** 2612.28693 | [PDF](https://arxiv.org/pdf/2612.28693v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

大型语言模型（LLMs）在"心智之眼测试"（RMET）上取得了达到甚至超过成人常模的分数，但较高的总分并不能揭示模型在重复作答时是否对每一个具体题目给出一致的答案。在这项心理学实验中，研究者以默认设置、分次独立请求的方式，对21个大型语言模型各施测了36道RMET题目五次。结果显示，模型的总体准确率接近已发表的成人平均水平（LLMs为36题中答对26.7题，人类为26.2题），且在多次运行中保持稳定；然而，即使在总体准确率相近的情况下，各模型在重复作答中改变答案的题目比例仍介于1.4%至33.3%之间，这表明接近人类的分数可能掩盖了题目层面大量的不一致性。其中许多错误是系统性的而非随机的：当两个模型在同一题目上都出错时，它们有58%的概率选择同一个错误词语，这一比例高于根据人类干扰项选择推算出的43%的期望值，而且由同一开发者开发的模型之间的一致性高于来自不同开发者的模型。此外，有11道题目未能通过人类题目筛选标准，其中包括在人类群体中反复失败的五道题目中的四道。这些发现提示，关于大型语言模型具备类人心理状态解读能力的说法应加以限定，因为稳定的总体表现并不能保证逐题作答的一致性。

---

## 653. Brain-Guided Personalized Calibration for EEG-to-Image Retrieval Beyond Encoder Adaptation

**arXiv ID:** 2612.28754 | [PDF](https://arxiv.org/pdf/2612.28754v1)

**作者:** Kilichbek Haydarov `[一作]` (King Abdullah University of Science and Technology), Mohamed Elhoseiny `[通讯]` (King Abdullah University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Domain Adaptation` `Representation Learning` `Contrastive Learning` `Image` `Biomedical Data` `Multimodality` `Magnetic Resonance Imaging` `Benchmark`

该论文关注的问题是：脑电（EEG）到图像的检索编码器对未见过的被试泛化能力较差，因此需要通过带标注的录制数据进行逐用户校准，或采用无标注的测试时自适应方法。作者表明，即便经过此类校准，仍存在系统性的检索偏差：用户的预测集中于一个较小的图库图像集合，即所谓"枢纽"（hubs）图像，这些枢纽图像部分为用户特有，且在不同录制会话间保持稳定；而对多次重复的脑电反应取平均实际上会使误差更具系统性。为纠正这一残余偏差，作者提出了脑引导的个性化校准方法（BrainPC），该方法以使用前采集的一小段该用户的无标注录制数据为基础，实施一种已有的枢纽度校正，依据用户自身的反应为每个图库图像估计一个惩罚项，从而使每个查询都被单独打分，且无需更新编码器。在 THINGS-EEG2 基准上，BrainPC 改进了全部 13 种被评估的 EEG 编码器，其中包括五个最新发表的编码器；在使用 627 个标签的情况下，它在每一种不依赖测试数据而选定的编码器校准策略（从线性分类头到全参数微调）之上，都能带来 2.5 至 2.7 个点的 top-1 准确率提升（相对增益 17%–21%），且其增益随标签预算增加而增大，在四个经全参数微调的编码器上达到 8.5 个点，使得使用 BrainPC 时一半的标注数据即可超过不使用该方法时全部标注数据的效果。作者指出，在测试批次上拟合的直推式校正方法在该批次较为均衡或平均程度较高时获益更多，而 BrainPC 不需要这样的批次，其增益也不依赖于批次；作者还报告称，BrainPC 改进了自然场景数据集（Natural Scenes Dataset）中全部八名被试的 fMRI 检索性能。

---

## 654. Duplex-Qwen3-4B: A Full-Duplex Language Model That Listens While It Speaks

**arXiv ID:** 2612.28729 | [PDF](https://arxiv.org/pdf/2612.28729v1)

**作者:** Aradhye Agarwal `[一作]` `[通讯]`, Aradhye Agarwal

**关键词:** `Computation and Language` `Generation` `Data Synthesis` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Audio` `Sequential`

本文提出了 Duplex-Qwen3-4B，一个基于 Qwen3-4B-Instruct-2507 构建的全双工语言模型，旨在以 80 毫秒的时钟节奏处理口语对话中的自然动态——包括语音重叠、打断、附和性反馈以及停顿。在每一帧中，模型从对方说话者处读取一个词元，并写出自身的一个词元（一个词片段或静音），同时采用一个分解式的输出头，将"何时开口说话"的决策与"说什么"的内容分离开来。该模型在 4,237 段合成对话（总计 65.8 小时）上进行训练，这些对话由一个包含 397 种轮次交替情形的注册表生成，通过 TTS 语音合成并强制对齐，使每个词都带有时间戳，此外还包含 1,000 个合成的语音冲突场景；关键在于，训练数据中的任何动作都不依赖于说话者当时尚不可能听到的词语。每段对话都从双方视角分别进行训练，使单一检查点既能扮演助手角色也能扮演用户角色，并且两份模型副本可以开展自我对弈式对话。在评估中，当被指示先说话时，模型在 99–100% 的留出开场场景中于 1 秒内开启发言；当被指示等待时，它从不提前开口；在自我对弈中，它通过口语化的退让解决同时开口的冲突，并遵循口语化的时序规则。作者发布了模型权重及两个训练数据集，并将该系统定位为开源全双工语音到语音模型的骨干。

---

## 655. Two-Stage Hidden-State Safety Monitoring for Masked Diffusion Language Models

**arXiv ID:** 2612.28745 | [PDF](https://arxiv.org/pdf/2612.28745v1)

**作者:** Dat Nguyen `[一作]` (Deakin University), Truyen Tran `[通讯]` (Deakin University)

**关键词:** `Machine Learning` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Diffusion model` `Text`

掩码扩散语言模型（如 LLaDA 和 Dream）在双向注意力下并行解码词元，这使得即便是经过偏好对齐的模型也会暴露于预填充回复锚点攻击与掩码提示槽攻击之下，攻击成功率可达 64%–84%；而现有的推理时防御方法要么无法检测此类攻击，要么因对提示重新掩码而损害正常效用，要么仅监测最后一层状态，在锚点预填充条件下性能会减弱。作者提出了一种两阶段的隐状态监测器，仅使用自然提示进行训练，不依赖外部分类器或多步再生：第一阶段在去噪步 0 处，跨三个深度带对初始被掩码的位置进行探测，采用收缩型线性判别分析（shrinkage-LDA）并针对模型的拒答子空间做正交化，从而在去噪开始前拦截明显越狱，并将边界提示路由至第二阶段；第二阶段利用离线拒答方向消融在模型中上层拟合一个未掩码的顺从性探测头，在 T=128 次去噪之上仅用一次额外前向传播对已完成的画布进行打分，但文中未测量实际墙钟开销。在 LLaDA-8B-Instruct、LLaDA-1.5 和 Dream-7B 上，该防御将残留的 HarmBench 攻击成功率降至 0.00–0.08（涵盖扩散原生攻击与纯提示攻击），同时对自然良性提示的回答率为 0.86–0.93，连贯性达 0.97–0.99；其主要代价是对涉及有害话题的良性提示出现过度拒答，这源于无越狱样本线性探测的范围局限——在步 0 处，可从自然提示中学到的危害信号与模型自身的拒答倾向相重合。在所评估的自适应攻击下，20 词元的输出提示注入使自回归自检的召回率降至 0.0%–6.2%，而该探测头仍保持 90.6%–100% 的召回率，并在 LLaDA 上将 Best-of-12 搜索的成功率相比自检降低 3–6 倍。

---

## 656. Mitigating Early-Turn Credit Failure in Agentic RL via Rollout-Free Reattribution

**arXiv ID:** 2612.28717 | [PDF](https://arxiv.org/pdf/2612.28717v1)

**作者:** Xuyuan Liu `[一作]` (Dartmouth College), Yujun Yan `[通讯]` (Dartmouth College)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Sequential`

本文研究了长时程大语言模型智能体强化学习中的回合级信用分配问题，该类问题的训练依赖于稀疏的终端奖励且缺乏中间反馈。作者从理论和实证两方面表明，现有的无评论家（critic-free）方法存在早期回合信用分配失效的问题：早期回合的蒙特卡洛估计被采样噪声所主导，而基于最终结果的代理方法则因早期动作与最终结果之间关联薄弱，导致那些塑造后续轨迹的关键早期动作获得不可靠的学习信号。为弥补这一不足，作者提出了FOLIA——一种无需额外采样（rollout-free）的插件式方法，它通过融合两种信号来估计早期回合的信用：一是局部影响，通过对已观测到的环境响应进行反事实消融来度量；二是终端回溯，用于将该影响锚定至最终结果；二者经由一个置信度门控机制融合，从而在各回合之间重新分配信用。在多种长时程智能体任务上的大量实验表明，FOLIA能够通过更优的信用分配持续提升现有强化学习算法的性能，且计算开销可忽略不计。

---

## 657. Estimand-Aligned Natural-Language Hypothesis Discovery: Probing What the ML Community Recognizes as a Contribution

**arXiv ID:** 2612.28704 | [PDF](https://arxiv.org/pdf/2612.28704v1)

**作者:** Nuo Chen `[一作]` (Carnegie Mellon University), Ramayya Krishnan `[通讯]` (Carnegie Mellon University)

**关键词:** `Computation and Language` `Classification` `Data-Centric Learning` `Large Language Model` `Text` `Benchmark`

本文提出了"估计目标对齐的自然语言假设发现"（estimand-aligned natural-language hypothesis discovery）框架，在该框架中，所声明的研究设计用于引导候选假设的评估与筛选，使文档层面的谓词变得可检验，并通过带有不确定性的效应估计来量化其获得的支持程度。作者针对机器学习领域构建了一个用于自然语言发现的实验平台，数据来源为某一宽口径会议十年间的公开投稿与同行评审记录，其中既包含被接收的论文也包含被拒绝的论文，并借此考察该领域共同体将何种工作视为贡献。他们跨越大语言模型时代转型期的时序分析表明，以可复用数据集形式"推动后续研究"作为所声称的贡献正日益凸显，而论文对理论贡献的强调有所减弱；与此相应，评审意见中新颖性方面的异议减少，但要求提供具体实证支持的意见增多。进一步的决策分析显示，关于贡献清晰度与证据支持的判断能够在仅使用评分和年份的基础上进一步提升对论文接收结果的预测能力，而考虑依赖评分的关联关系则揭示出新颖性批评中具有额外的预测价值。作者认为，这些应用共同说明了显式的统计目标如何塑造我们关于科学贡献及其评估所能习得的知识。

---

## 658. Certifying Segmentation Performance Gains Under Benchmark Reweighting

**arXiv ID:** 2612.28719 | [PDF](https://arxiv.org/pdf/2612.28719v1)

**作者:** Trong Cuong Tran `[一作]`, Binh Minh Tran `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Data-Centric Learning` `Autonomous Driving` `Image` `Benchmark`

本文研究了固定基准测试集的构成变化如何影响基于合并平均交并比（pooled mean intersection over union）的模型比较，特别考察了重新加权如何导致某个分割模型丧失足以证明其可以取代竞争模型的性能优势。作者区分了已记录分组的相对频率变化与代表各分组的观测样本本身的变化，并在 Cityscapes、MUSES 和 Foggy Driving 数据集上评估了这两类变化的影响。他们发现，允许某一观测样本承担另一样本两倍的权重，可使 135 组成对排名中的 40 组发生反转；在这些反转中，有 39 组即使在保持原始分组比例的情况下仍然成立，而仅改变分组权重则可导致六组反转。作者给出了在共同重新加权下两个合并得分之差的界，并展示了如何在不同权重比例之间复用已验证的界，同时刻画了重新调参的极限。在两倍上限的设置下，搜索与竞争性证明使 631 项合格结论中的 35 项未能判定，而成对界解决了其中 28 项，涉及 21 组模型对。在一项回溯性比较中，只有成对界在全部三个匹配的 Cityscapes 拟合上确立了一个百分点增益；在另一项训练前即已固定的五随机种子测试中，仅凭反例便排除了模型替换。作者指出，这些决策针对的是已记录观测样本上的固定预测结果，并展示了所需增益的大小以及可行权重的选择如何决定模型替换能否得到证成。

---

## 659. DeciTrain: Scheduling Decentralized LLM Training with Specialized Decision Models

**arXiv ID:** 2612.28692 | [PDF](https://arxiv.org/pdf/2612.28692v1)

**作者:** Zihan Chang `[一作]` (Zhejiang University), Wenjiong Wang `[通讯]` (Zhejiang University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Federated Learning` `Transformer` `Large Language Model` `Text`

在去中心化GPU集群上调度大语言模型训练面临设备异构、网络不均衡和负载动态变化等难题，而现有调度器的自适应代价高昂：基于优化的方法需要大量重新剖析，强化学习需要代价高昂的探索，基于LLM的调度器则引入较高的推理延迟。专用决策模型虽能在有限候选中做出选择、无需重新训练，且推理开销远低于通用LLM，但其直接应用受到配置复杂、调用延迟不可忽略以及性能收益不确定等因素的制约。为此，作者提出了DeciTrain——据称是首个面向去中心化大语言模型训练的决策模型辅助调度器，它通过三项系统机制使专用决策模型真正可用：一是约束保持型决策编译器，将搜索空间收窄为少量可行候选并突出其关键差异；二是不确定性感知编排器，利用两道门控决定何时调用决策模型、何时采纳其选择，以避免无效的延迟开销和有害的覆盖决策；三是成对反馈校准器，将在线实测与匹配负载回放相结合，在运行条件变化时更新性能估计并校准两道门控。凭借独立预算的校准开销，DeciTrain在通信敏感型和动态型负载上分别较SpiderFlow和Sia将平均作业完成时间降低了15.5%和13.0%。

---

## 660. EnzymeForge: Enzyme Function Prediction Under Entry-Disjoint Evaluation

**arXiv ID:** 2612.28687 | [PDF](https://arxiv.org/pdf/2612.28687v1)

**作者:** Han Le Hoang Ngoc `[一作]` (Danang University of Science and Technology), Truong-Son Hy `[通讯]` (University of Alabama at Birmingham)

**关键词:** `Machine Learning` `Classification` `Protein Structure Prediction` `Drug Discovery` `Data-Centric Learning` `Transformer` `Large Language Model` `Multimodality` `Biomedical Data` `Sequential` `Benchmark`

本工作关注的问题是：计算酶功能预测的基准数据集通常包含在训练数据中存在近缘同源物的测试酶，这可能高估模型在真实新酶场景下的性能。作者提出了 MechSplit 基准，包含从 1,003 条 Mechanism and Catalytic Site Atlas 条目中抽取的 34,644 个酶，并以完整条目为单位划分训练集与测试集；在该划分下，6,309 个测试蛋白中仅有 10.0% 在训练集中保留全长同源物，而在标准划分下这一比例为 83.2%，且一种领先方法（CLEAN）在 MechSplit 上重新训练后，其一级准确率从标准划分下的 0.951 降至 0.372。作者评估了 EnzymeForge，一种多模态分类器，融合了蛋白质语言模型嵌入、结构、辅因子上下文以及预测的活性位点特征，并采用将类别重采样与训练间运行方差相结合的成对置信区间进行统计评估。在 MechSplit 上，EnzymeForge 的最佳配置在一级准确率上比 CLEAN 的四次运行均值高出 10.84 个百分点（95% 区间为 2.15 至 19.53），且有四种共享自回归层级输出头的配置在二级准确率上超过 CLEAN，但这些区间未针对所做的 66 次比较进行校正，且配置是在测试集上选出的。自回归输出头使二级准确率相比扁平输出头提高 6.65 个百分点（区间为 0.73 至 12.56），但并未提升一级准确率；值得注意的是，仅使用语言模型嵌入并配备该输出头的对照配置与三种多模态配置中的两种无法区分，使得结构或辅因子输入未表现出可分辨的增益，活性位点特征的贡献亦未得到确认。在标准基准上，EnzymeForge 与 CLEAN 表现相当，而在所考察的 66 次比较中，仅有七次的置信区间排除了零。

---

## 661. Where Do Spatial Answers Come From? Tracing Utility Across the Visual Scene

**arXiv ID:** 2612.28669 | [PDF](https://arxiv.org/pdf/2612.28669v1)

**作者:** Yitao Xu `[一作]` (École Polytechnique Fédérale de Lausanne), Tong Zhang `[通讯]` (École Polytechnique Fédérale de Lausanne)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Representation Learning` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Video` `Multimodality`

视觉-语言模型在基于视频的空间推理任务上已取得快速进展，但其究竟依赖哪些视觉特征来生成答案仍不明确。注意力图与表征探针虽能揭示模型关注的区域及其所编码的信息，但仅凭这些方法尚无法确定某一特定答案所依赖的特征方向。为填补这一空白，作者提出了效用探针（Utility Probe，U-probe）——一种无需训练的方法，它通过将视觉表征与答案的梯度相耦合，识别出一个以答案为条件的特征子空间，称为效用空间（Utility Space，U-space），并通过删除干预与引导干预验证了U-space的因果作用。U-space中的主导特征方向可被解释为空间概念，且对应任务的子空间在不同数据集之间保持一致。当应用于经空间任务微调的视觉-语言模型时，U-probe揭示出场景级空间推理不仅依赖于被查询的物体，还依赖于分布于整个场景的特征，尤其是墙面与地板上的特征，即场景结构。此外，仅需20个微调步后测得的区域效用即可预测模型后续性能，为空间监督微调提供了早期诊断信号，而区域注意力则不具备这种预测能力。这些发现将答案条件化的特征子空间与其空间分布联系起来，并确认场景结构是视觉-语言模型进行空间推理的重要基础。

---

## 662. Agentic Data Integration: Towards Understanding Agent-generated Code

**arXiv ID:** 2612.28639 | [PDF](https://arxiv.org/pdf/2612.28639v1)

**作者:** Ralph Peeters `[一作]` (University of Mannheim), Christian Bizer `[通讯]` (University of Mannheim)

**关键词:** `Computation and Language` `Explainability and Interpretability` `AI Code Assistant` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Tabular` `Text` `Benchmark`

本文关注智能体生成的数据集成流水线所面临的可解释性难题：这类流水线在 MaDI-Bench 上的表现往往优于人工设计的流水线，但其代码可跨数十个文件、长达数百行，人类数据工程师难以理解。作者提出 MaDI-Lens，一种将智能体生成的代码分解为功能单元、并为每个单元标注其所实现的数据集成技术的方法，其标注模式涵盖 125 种技术，横跨六类集成任务：模式匹配、值规范化、分块（blocking）、实体匹配、对应聚类与数据融合。该方法使用两个大语言模型独立地对代码进行标注，二者的标注结果通过所引用的代码行进行对齐；当两个模型对代码的切分方式不同或对所分配的技术存在分歧时，则咨询第三个大语言模型进行裁决。在 42 次智能体运行中，两个大语言模型对二者共同识别出的功能单元有 93% 给出了相同的技术标注；在对 30 个抽样功能单元的人工核查中，两位人类专家各自确认了其中 25 个的技术标注，否决的最多仅两个。作者以 Claude Code 生成的流水线为例展示了 MaDI-Lens 的应用，但摘要在报告该演示的完整范围之前即被截断。

---

## 663. Safe to Switch: Target-Covered Off-Policy Evaluation via Policy Replacement

**arXiv ID:** 2612.28655 | [PDF](https://arxiv.org/pdf/2612.28655v1)

**作者:** Yanxiao Zhao `[一作]` (Chinese Academy of Sciences), Xiaolin Qin `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Reinforcement Learning` `Sequential`

本文研究了离线强化学习中样本高效离策评估（off-policy evaluation）这一难题，表明仅依靠目标占用覆盖（target occupancy coverage）即便与目标动作值的线性可实现性相结合也并不充分，并转而证明在一个名为"替换策略线性可实现性"（replacement-policy linear realizability）的新条件下，目标覆盖即已足够。其关键机制在于替换策略：此类策略以任意概率保留记录中的动作，或将其替换为从目标策略中重新抽取的动作，且这些概率可在不同阶段、状态和动作间任意变化；在该框架下，作者要求每一个此类替换策略的动作值均可表示为已知特征的线性形式，并具有统一的范数界。对于固定的目标策略，所提出的估计器仅需来自单一未知固定马尔可夫记录策略（logger）的 Õ(C_e H⁶ d / ε²) 条独立同分布完整轨迹，即以至少 1−δ 的概率实现误差不超过 ε，而无需获知记录策略的概率，也无需访问模型预言机；其中 C_e 界定目标策略与记录策略占用比，H 为时域长度，d 为特征维度。该样本复杂度界对范数呈对数依赖，并避免了任何与状态或动作基数相关的因子。作者进一步建立了两个严格的分离结果：即使全策略特征维度无界，替换策略动作值仍可仅用二维特征映射表示；以及有限目标覆盖可与无限混合覆盖并存，从而说明替换策略条件严格弱于标准替代条件。所有有限样本保证与分离结果均在 Lean 4 证明助手得到了形式化验证。

---

## 664. Street to Earth: Image Geo-localization with Earth Embedding Fields

**arXiv ID:** 2612.28734 | [PDF](https://arxiv.org/pdf/2612.28734v1)

**作者:** Zichao Zeng `[一作]` (University College London), Jan Boehm `[通讯]` (University College London)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Computational Efficiency` `Image` `Benchmark`

本文研究了图像地理定位这一难题，该任务通常被表述为在带有地理参考的地面图像、航拍影像或渲染地图构成的参考库中进行检索，而这类参考库在采集、存储、更新以及扩展至密集地理覆盖方面成本高昂。作者提出利用对地观测基础模型作为更简便的参考来源，将广泛可得的卫星观测转化为按位置索引、紧凑且预先计算的嵌入场，其易于更新，并富含自然环境与建成环境的语义信息。他们提出了一种新的任务设定——街景对地嵌入地理定位（Street-view to Earth-embedding Geo-Localization，S2EGL），即在地面视角图像与稠密对地嵌入场之间进行定位，并通过将多城市街景数据与多种对地嵌入来源对齐，同时设计适用于有标注参考库检索与城市尺度稠密搜索的方法，来支持系统性评估。作为一种轻量级的空间基线方法，他们提出了空间对地嵌入核（Spatial Earth-Embedding Kernel，SEEK），该方法以共享的核权重聚合中心及邻近的对地嵌入，以缓解局部空间失配问题。在多个城市、跨多种视觉编码器与对地嵌入模型的实验中，本文建立了S2EGL的基线，并证明局部对地嵌入结构能够带来一致的检索性能提升；与更高维的参考描述子相比，低维对地描述子可将存储开销降低最多132倍，并将精确搜索速度提升最多66倍。

---

## 665. Bridging Scene Generation and Reconstruction through Anchor-Guided Correspondences

**arXiv ID:** 2612.28724 | [PDF](https://arxiv.org/pdf/2612.28724v1)

**作者:** Jinshen Zhang `[一作]` (Huazhong University of Science and Technology), Wei Yang `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Depth Estimation` `Segmentation` `Representation Learning` `Transformer` `Neural Radiance Field` `Image` `Point Cloud` `Mesh` `Benchmark`

从单张图像恢复三维场景既需要忠实地重建可见表面，又需要合理地合成被遮挡区域，但将重建与三维生成相耦合受到相机中心坐标系与规范物体坐标系之间坐标不匹配的阻碍。为解决这一问题，作者提出了 PAGE（感知锚定生成），这是一个通过连续三维空间锚点来桥接重建与生成的统一框架。该框架以图像块作为共享参考，通过块锚定机制预测三维锚点，将重建特征定位到生成器的坐标系中，并借助由锚点体素距离导出的空间注意力偏置，通过锚点-场交叉注意力模块以这些锚定特征为条件来调控合成过程。显式的几何监督同时约束锚点位置与块-体素对应关系，这种可微分的空间耦合使生成目标能够监督重建骨干网络，从而赋予其全局结构先验，作为可见表面监督的补充。在 3D-FRONT 基准上，PAGE 在几何与外观两方面均优于已有方法，能够泛化到真实场景，并在多个数据集上相比 VGGT 提升了重建精度；所学得的对应关系还可进一步支持三维实例分割、外观与材质编辑以及物理仿真等下游应用。

---

## 666. DP-ZAO: Differentially Private Zeroth-Order Adaptive Optimization for Fine-Tuning LLMs

**arXiv ID:** 2612.28713 | [PDF](https://arxiv.org/pdf/2612.28713v1)

**作者:** Yujie Ying `[一作]` (Southeast University), Shi Jin `[通讯]` (Southeast University)

**关键词:** `Machine Learning` `Optimization` `Safty and Privacy` `Computational Efficiency` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

为了解决差分隐私零阶优化（DPZO）在微调大语言模型时所面临的双重挑战——零阶估计导致的梯度不准确以及差分隐私机制引入的累积噪声，本文提出了DP-ZAO，一种差分隐私零阶自适应优化方法。该方法融合了三个关键组成部分：方差缩减的逐层梯度估计、隐私保护的多方向聚合，以及惰性精细化的自适应矩更新。作者在理论上证明，与已有的DPZO方法相比，DP-ZAO能够获得更紧凑的上界，并在相同隐私约束下取得更优的模型效用。在多个模型系列和任务上的实证实验表明，DP-ZAO显著优于当前最先进的基线方法，且在隐私预算更为严格的情况下，性能提升幅度更大。

---

## 667. LAM-MathDiag: A Large Multimodal Model for Evidence-Grounded Error Diagnosis in Math Education

**arXiv ID:** 2612.28730 | [PDF](https://arxiv.org/pdf/2612.28730v1)

**作者:** Hao Wu `[一作]` (Squirrel Ai Learning), Qingsong Wen `[通讯]` (Squirrel Ai Learning)

**关键词:** `Artificial Intelligence` `Classification` `Knowledge Distillation` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

多模态数学错误诊断与教学反馈对前沿大语言模型而言仍是一项挑战：这些模型难以将错误定位锚定于可见的手写解答与图示之中，难以给出有针对性的补救指导，也难以接受可验证的教学法评估。为填补这些空白，作者提出了 PRECDU——一个包含六个维度、18 项标准并设有满分阈值的评估框架；MathTrace——一个包含 1,419 份真实 K-12 学生作答的多模态基准；以及 LAM-MathDiag——一个 27B 规模、专用于数学错误诊断的多模态模型。LAM-MathDiag 融合了证据优先监督微调（Evidence-First SFT）以建立事实锚定的五字段诊断范式，HG-PRECDU-GRPO 以在不依赖外部 API 的情况下通过局部符号验证与评分细则验证强化双重校验及可迁移的预防规则，以及"回路内工具"数据递归自我改进（Harness-in-the-Loop Data RSI），用于离线挖掘并修复残余失败样本，再将其蒸馏进独立权重。在由 GLM-5.3-Flash 与 DeepSeek-V4.1-Flash 担任双评委、涵盖六个基准共 8,718 道题目的评测套件中（并经 1,230 条人工审计验证，两位评委的采纳率均超过 95%），LAM-MathDiag 取得 72.8 的双评委平均分，在 18 个模型中排名第二，并比最强开源基线高出 22.0 分；在 GLM-5.3-Flash 评估下，它在全部四个特色视角中均排名第一（总体 77.9），并在 DrawEduMath（63.0，较第二名高 8.1）和 MathTrace（81.1）上于两位评委评估下均位居榜首。

---

## 668. Panode: World Exploration via Incremental Panoramic Node Generation

**arXiv ID:** 2612.28675 | [PDF](https://arxiv.org/pdf/2612.28675v1)

**作者:** Yajiao Xiong `[一作]` (Wangxuan Institute of Computer Technology, Peking University), Yongtao Wang `[通讯]` (Wangxuan Institute of Computer Technology, Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Depth Estimation` `Optimization` `Autonomous Driving` `Gaussian Splatting` `World Model` `Image` `Multimodality`

本文关注从单张图像生成可探索三维世界这一挑战，指出依赖透视视频生成的现有方法在长距离探索过程中存在误差累积问题。作者提出了Panode方法，将世界探索重新表述为稀疏全景节点生成：不再对帧进行密集采样，而是由一系列全景节点构建世界，每个节点提供完整的360度观测。在每个节点处，一个生成模型联合补全全景的RGB与深度信息，从而产生几何一致的 omnidirectional（全向）观测，随后将其提升为三维高斯场景，并通过在近期节点上进行滑动窗口优化加以细化。一个主动式轨迹规划器通过权衡探索价值与运动可行性来选择下一个节点，从而将生成、重建与规划紧密耦合，逐步将单张图像扩展为一个连贯且可探索的世界。作者报告称，实验表明该方法具有较强的生成质量与探索效率，但摘要中未给出与基线方法的具体定量比较。

---

## 669. SpikeRWKV: Efficient Spatiotemporal Representation Learning with Receptance Weighted Key-Value Modeling for Spiking Vision

**arXiv ID:** 2612.28671 | [PDF](https://arxiv.org/pdf/2612.28671v1)

**作者:** Yusen Qiu `[一作]` (Dalian University of Technology), Hongwei Ge `[通讯]` (Dalian University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Representation Learning` `Computational Efficiency` `Spiking Neural Network` `Recurrent Neural Network` `Image` `Time Series`

脉冲神经网络为事件相机视觉提供了一条高能效的主干路径，然而现有的脉冲Transformer依赖于稠密的成对自注意力，其计算量随空间词元数呈二次增长，忽略了脉冲的稀疏性，并将时间信息交由脉冲神经元动力学的隐式机制来处理。针对这些局限，本文提出了SpikeRWKV——一个与脉冲兼容的框架，通过对二值脉冲进行加权键值（WKV）递推来实现时空联合建模。在空间维度上，沿两个正交轴进行双向WKV扫描，以线性复杂度聚合全局上下文；在时间维度上，带可学习衰减的时间WKV扫描以递推状态的形式在各时间步之间传递历史脉冲活动；选择性脉冲门控机制在每个注意力头内引入通道间竞争，使聚合响应被选择性地以二值脉冲形式传递。实验表明，SpikeRWKV在CIFAR10-DVS和N-Caltech101上取得了最佳准确率，在CIFAR-10、CIFAR-100、DVS-Gesture和N-CARS上达到或超越了最强基线，并在约1660万参数的规模下取得了ImageNet-1K上的最佳准确率。

---

## 670. CAUSA: Tracing Uncertainty Requirements to Source Revisions in Multi-Model Architectures

**arXiv ID:** 2612.28661 | [PDF](https://arxiv.org/pdf/2612.28661v1)

**作者:** Johannes Mäkelburg `[一作]` (Technical University of Munich), Maribel Acosta `[通讯]` (Technical University of Munich)

**关键词:** `Software Engineering` `Optimization` `Anomaly Detection` `Graph`

在多模型架构中，系统由不同团队所拥有的相互关联的模型共同描述，组件属性的不确定性会沿模型间的关系传播到派生量中；尽管已有的一致性检查和影响分析能够检测违规并定位可达来源，但二者均未指明哪个团队必须降低何种不确定性、降低多少，或所允许的变更是否足以满足要求。作者提出了CAUSA工具：各团队在其中声明不确定性需求，用以界定某架构量可变化的幅度；CAUSA对这些需求进行审计以发现矛盾与冗余，将每一处违规跨模型追溯至导致它的来源及关系路径，量化各来源的贡献，并判定对来源不确定性的许可修订能否满足该需求。它以集合形式传播来源不确定性，使每个来源保持可辨识，并通过线性规划计算贡献量与最小修订量，其判定结果在精确算术下加以验证，从而沿所声明模型的仿射路径给出精确预测；而涉及非线性关系的修订则需要通过重新传播来确认。评估涵盖六个由原作者撰写需求的AADL系统、两个示例、十一个基于公开数据建模的信息物理系统以及74个Modelica库系统。审计检测出了全部注入的缺陷，且贡献最大的来源往往位于与受约束量不同的模型中；在这十一个信息物理系统及AADL规则上，所需来源数量少于影响分析所报告的数量，并有18组库规则被判定为在给定容差类别内不可达成。

---

## 671. Reusing Learned Degradation Models via Counter-Degradation Guidance for Diffusion Dehazing

**arXiv ID:** 2612.28660 | [PDF](https://arxiv.org/pdf/2612.28660v1)

**作者:** Miso Park `[一作]` (Korea University), Yong-Goo Shin `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Image Translation` `Data Synthesis` `Diffusion model` `Image`

基于扩散模型的去雾方法通常依赖学习得到的雾图生成器来产生逼真的训练数据，但一旦复原模型训练完成，该退化模型往往被弃之不用，尽管它明确保留了雾如何影响扩散预测的知识。本文提出HazeCDG（雾逆退化引导），这是一个无需训练的框架，可在推理阶段复用预训练的雾图生成器来提升已经训练好的扩散复原模型。其核心机制是在同一扩散状态下将预训练的雾图生成器与其冻结的主干网络进行比较，从而通过预测差异揭示所学到的雾过程如何在局部改变扩散预测；随后通过逆转这一学习到的退化变化构建一个逆退化参考，并在引导复原预测向其靠拢的同时保持两个模型之间的相对预测偏移。在真实世界的雾图基准测试中，HazeCDG在保留原始复原模型感知优势的同时显著减少了残留雾感，使DiffDehaze的性能达到近期专用去雾方法的水平。所有性能提升均在退化模型与复原模型保持冻结的条件下取得，无需重新训练、测试时参数自适应或人工调节引导尺度，表明为数据合成而学习的退化模型可以作为推理阶段知识的有益补充而继续发挥价值。

---

## 672. Approximation Theory for Transformers

**arXiv ID:** 2612.28866 | [PDF](https://arxiv.org/pdf/2612.28866v1)

**作者:** Filippo de Feo `[一作]` `[通讯]` (Technische Universität Berlin), Filippo de Feo (Technische Universität Berlin)

**关键词:** `Machine Learning` `Optimization` `Transformer`

本文建立了首个针对位置变换器（positional transformer）的完备逼近理论，可与神经网络的经典逼近理论相类比。作者在紧集上一致意义下、在 L^p 空间中、在紧集上一致意义下连同直至 k 阶导数、以及在加权 Sobolev 范数意义下，证明了位置变换器的通用逼近结果。他们进一步建立了 L^p、Sobolev、C^k 以及 Barron 逼近速率，表明在连续参数选取条件下 L^p 速率是最优的，而与维度相关的速率则刻画了对局部化和稀疏 token 依赖性的影响。所有这些结果均源自一个精确的实现定理：带有掩码注意力、作用于 n 个 token 的位置变换器可实现一族具有共享权重和仿射位置偏置的神经网络，由此得到一个迁移原理，使变换器能够继承神经网络的通用逼近结果与逼近速率。

---

## 673. Noise Robustness of Deep-Learning-Based Stress Concentration Factor Estimation from Weld Bead Point Clouds

**arXiv ID:** 2612.28650 | [PDF](https://arxiv.org/pdf/2612.28650v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computational Engineering, Finance, and Science` `Data-Centric Learning` `Anomaly Detection` `Convolutional Neural Network` `Point Cloud`

准确估算焊趾处的应力集中系数（SCF）对焊接结构疲劳评估至关重要，但焊趾半径难以可靠测量。在作者此前提出的Late-Fusion PointNet（可直接由截面点云预测十字接头SCF，在基于10万个有限元样本训练的无噪声数据上达到R²=0.998）的基础上，本研究考察该模型在智能手机三维扫描所特有的测量噪声下是否仍然有效。研究向轮廓高度上叠加标准差分别为0.05、0.1和0.2 mm的高斯噪声，并通过蒙特卡洛模拟对每一噪声水平进行100次噪声实现评估。结果表明，仅在干净数据上训练的模型即使在最低噪声水平下也会失效（0.05 mm时平均试验R²=-3.4），而采用逐样本噪声水平从U[0, 0.2] mm中抽取的噪声增强训练，可在三个噪声水平上将R²恢复至0.858、0.726和0.543，同时在干净数据上仍保持R²=0.963，且其跨噪声水平的泛化能力优于固定水平的增强方式。一项使用卷积编码器替代PointNet编码器的配套研究表明，增强处理对0.1 mm采样间距的提升作用远大于对0.25 mm采样间距的提升作用；总体结果为基于智能手机的SCF估算所需的测量精度提供了定量指导。

---

## 674. MetaGrail: An Agent Guardrail via Meta-Reasoning over Meta-Knowledge

**arXiv ID:** 2612.28644 | [PDF](https://arxiv.org/pdf/2612.28644v1)

**作者:** Weidi Luo `[一作]` (University of Georgia), Zhen Xiang `[通讯]` (University of Georgia)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Meta Learning` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

随着大语言模型日益作为具备工具调用能力和真实世界访问权限的自主智能体运行，它们带来了敏感数据泄露、越权操作和数据破坏等风险，而现有的防护方法无法同时满足上下文相关的安全决策、对动态环境的泛化以及执行效率等要求。作者提出了MetaGrail——一种无需训练的护栏框架，它能够在无需人工指定安全策略的情况下，跨智能体框架将元知识与元推理相结合。MetaGrail自动生成安全条件、证据依赖关系以及以结构化安全知识库组织的元知识；其前台利用元推理选择待评估的条件、协调审计子智能体、复用有效证据并获取缺失证据以形成干预决策，同时后台的自监督循环对干预进行审查，并分别评估任务完成度与执行安全性，在测试阶段无需外部安全标签即可优化知识库。在AgentDojo、AgentDyn和DecodingTrust-Agent Platform（DTAP）任务上，针对多种受害模型和智能体框架的评估表明，MetaGrail在所评估的基线方法中取得了最优的整体防御效果，样本加权攻击成功率为2.01%，效用为87.87%；在两种护栏骨干网络上取平均，采用测试时自适应机制审计一次良性任务中的工具调用耗时1.67秒。作者报告称，该安全知识库能够跨领域和跨执行上下文进行泛化，即使更换受害模型，在采用不同护栏骨干网络时仍保持有效。

---

## 675. Decoupled in Time, Aligned in Space: Geometric Alignment for Temporally Heterogeneous Federated Continual Learning

**arXiv ID:** 2612.28849 | [PDF](https://arxiv.org/pdf/2612.28849v1)

**作者:** Haoyuan Li `[一作]` (Eindhoven University of Technology), Aaqib Saeed `[通讯]` (Eindhoven University of Technology)

**关键词:** `Machine Learning` `Federated Learning` `Representation Learning` `Optimization` `Sequential` `Benchmark`

联邦持续学习（FCL）将联邦学习扩展到不断演化的本地数据流，但现有方法大多假设各客户端的任务进度相当，而这一假设在真实的边缘环境中往往失效：异构的任务负载使各客户端以不同速率推进持续学习，从而在学习状态之间产生持续的时间错位，使全局聚合产生偏差并逐步扭曲已积累的知识。作者将这一问题形式化为时间异构性（temporal heterogeneity），并提出TARDIS（面向漂移抑制稳定化的时间锚定表示对齐方法），该方法在持续知识不断扩展的过程中逐步构建全局等角紧框架（ETF），提供共享的几何锚点，以在异构的客户端状态之间维持表示一致性。在四个持续学习基准上的大量实验表明，TARDIS在任务增量学习（Task-IL）和类别增量学习（Class-IL）两种设定下均持续优于具有代表性的FCL基线方法，并在全局类别预测和知识保持方面取得了尤为显著的提升。

---

## 676. A Trust Map for AI: Approaching Trustworthy AI as a Socio-Technical Research Practice

**arXiv ID:** 2612.28843 | [PDF](https://arxiv.org/pdf/2612.28843v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society` `Safty and Privacy` `Review/Survey Paper`

本文探讨了如何将"可信人工智能"确立为一项切实可行且可问责的研究目标，指出该术语缺乏共识性定义，并面临重大的概念与社会层面的挑战。作者梳理了当前围绕可信人工智能的争论，并回顾了强调信任与可信性所具有的关系性、规范性和情感性特征的相关研究。他们提出，应将可信人工智能视为一种围绕人工智能技术而形成的信任与控制关系进行评估与设计的社会技术实践，并在已有研究路径的基础上进一步强调：可信性不仅是感知性的和情境性的，也是在社会关系中的互动中被建构出来的。在考察当代可信人工智能项目的基础上，本文提出了一个面向人工智能的信任图谱，用以勾勒构成这一社会技术实践的行动者与实践。作者认为，该图谱能够帮助人工智能研究者及外部利益相关者反思可信人工智能研究背后的基本假设，为以概念与经验为基础主动开展研究设计、并就"与谁合作"及"如何合作"作出知情选择提供指导。

---

## 677. Pose Error in Robotics: A Geometric Tutorial with Complex Numbers, Quaternions and Dual Quaternions

**arXiv ID:** 2612.28861 | [PDF](https://arxiv.org/pdf/2612.28861v1)

**作者:** Andrea Pupa `[一作]` (University of Modena and Reggio Emilia), Cristian Secchi `[通讯]` (University of Modena and Reggio Emilia)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Ordinary Differential Equation` `Review/Survey Paper` `Physics Related`

调节机器人的位姿（即位置与姿态）是机器人学中的一项基本任务，然而两个姿态之间的误差却是造成困惑和实现错误的常见根源，原因在于旋转并不构成向量空间，而且基于欧拉角、旋转矩阵或四元数的各种姿态误差表述常被混用，同时位置误差与姿态误差通常被堆叠成单个向量，而双四元数则自然地导出一种耦合误差。本教程从单一的几何原理出发推导位姿误差：该误差在数值上等于这样一个速度——将其保持恒定一个单位时间，即可把机器人从当前构型带到期望构型。该原理被统一地应用于用单位复数表示的平面旋转、用单位四元数表示的空间旋转，以及用单位双四元数表示的刚体位姿，其中所得到的运动对应于Mozzi-Chasles定理的螺旋运动；在所有情形下，误差都由相对构型的对数给出，并且一条运动学比例律使其沿该运动呈指数衰减。虽然这些结果在几何控制领域已是已知结论，但本文旨在通过提供数值实现细节以及Python和C++参考代码，使其易于被机器人研究者掌握。我们在MuJoCo中进行了三组仿真——一个差速驱动机器人和一个UR5e机械臂——将对数误差与经典替代方案、以及耦合位姿误差与解耦位姿误差进行对比：使用对数误差时，移动机器人的旋转角度为36度而非324度；在对刚体进行的200多次随机重定向中，该方法在5.2秒内达到1度的精度，而欧拉角误差在39个案例中使姿态偏离了目标。

---

## 678. Optimization subject to Approachability

**arXiv ID:** 2612.28776 | [PDF](https://arxiv.org/pdf/2612.28776v1)

**作者:** Alireza AmaniHamedani `[一作]` (Imperial College London), Neil Walton `[通讯]` (Durham University)

**关键词:** `Machine Learning` `Optimization`

本文研究一类具有向量支付的重复博弈，其中某一参与方旨在最小化长期平均支付的某个凸函数，同时逼近一个可行的目标集，该问题被称为"约束于可逼近性的优化"。由于环境是对抗性的，所能达到的最优结果为目标函数的最优可逼近水平，而该水平事先未知。作者将在线学习与标量零和博弈相结合，在无需预知该水平的前提下保证了渐近最优性。对于无约束的光滑目标函数，当可获得精确的标量响应时，梯度方法可将目标超额以 O((log T)/T) 的速率界定。当同时存在光滑目标函数与约束条件时，将两个处于不同惩罚水平的梯度规则相结合，可将目标超额与约束违反量均以 O(√(log(T)/T)) 的速率界定，该界在 √(log T) 因子范围内是最优的。这些结果将布莱克韦尔关于集合可逼近性的经典理论重新表述为一个用于求解最优可逼近水平的优化问题。

---

## 679. Pushing the Limits of Compression: Sub-1-Bit Conformer via Variable-Rank Binary Decomposition

**arXiv ID:** 2612.28813 | [PDF](https://arxiv.org/pdf/2612.28813v1)

**作者:** Jinsu Yeo `[一作]` (Samsung Research, Samsung Electronics), Youngmin Kim `[通讯]` (Samsung Research, Samsung Electronics)

**关键词:** `Artificial Intelligence` `Compression` `Computational Efficiency` `Recognition` `Transformer` `Audio`

Conformer-Transducer 架构在自动语音识别（ASR）任务上取得了当前最优性能，但其过大的内存占用阻碍了端侧部署，而传统的整数量化受限于其离散网格结构，存在每参数至少一位（1 bit）的结构性下界。为突破这一限制，作者提出了 LittleASR——一种基于可变秩二值分解的混合精度压缩框架。该方法采用梯度感知的敏感度度量来识别非关键层，并将其压缩至低于 1 比特的区间，从而将压缩推进到标准量化边界之外。作者指出，LittleASR 在极致内存压缩与识别准确率之间保持了良好的折衷，但摘要中并未给出具体的定量结果或详细的基准对比。

---

## 680. autonuma_ext: Memory Protection Keys as an Immediate Signal for Extensible NUMA Balancing

**arXiv ID:** 2612.28865 | [PDF](https://arxiv.org/pdf/2612.28865v1)

**作者:** Jean-Pierre Lozi `[一作]` (Inria), Julia Lawall `[通讯]` (Inria)

**关键词:** `Operating Systems` `Computational Efficiency` `Optimization`

在NUMA机器上，Linux内核的NUMA均衡器会周期性地扫描每个进程的内存以查找放置不当的页面，但这种扫描会在本地访问和远程访问上都引发缺页异常，从而拖慢程序运行速度，并迫使内核限制单次扫描的页面数量，这可能导致放置不当页面的检测被延迟数十秒。作者提出利用内存保护密钥（memory protection keys）来彻底消除这种扫描：内核为每个内存区域标记一个与其所属NUMA节点对应的密钥，使得线程只能访问带有本节点密钥的内存，这样本地访问永远不会触发缺页异常，而远程访问则能被立即检测到。在该机制的基础上，他们提出了autonuma_ext——一个可扩展的NUMA均衡器，其中由eBPF策略决定每次缺页异常的处理方式。在两台四节点NUMA机器上，一种将内存迁移到访问节点并在之后重新检查其决策的迁移策略，在线程保持在其CPU上运行时，运行16个并行程序的速度比标准NUMA均衡快1.21倍和1.38倍；在线程被迁移到不同节点时，快1.27倍和1.32倍。在三台双节点机器上，一种复制策略使五个以读为主的程序运行速度比使用标准NUMA均衡时快1.29倍至1.51倍。

---

## 681. Support-sensitive X+Y sorting using only comparisons of pair sums

**arXiv ID:** 2612.28799 | [PDF](https://arxiv.org/pdf/2612.28799v1)

**作者:** Lidong Wang `[一作]` (Southwestern University of Finance and Economics), Yonghao Li `[通讯]` (Southwestern University of Finance and Economics)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization`

本文研究如下排序问题：给定两个各含 n 个实数的非降数组，需对其全部 n² 个两元素之和进行排序，且仅允许以和之间的比较作为查询，其中 S 表示这些和中不同取值的个数。作者给出了一种拉斯维加斯算法，能够按和的大小（并以字典序打破平局）列出所有原始下标对，期望时间复杂度为 O(n² + S log n)，空间复杂度为 O(n²)；若交错运行常数个相互独立的副本，则对任意固定的 c > 0，算法以至少 1 − n⁻ᶜ 的概率达到相同的时间界。该方法的做法是：对和矩阵中随机选取的若干行和列中的单元进行排序，保留一个至多含 2n 个相等关系的森林，再抽取更多批次的 O(n) 个等和单元对，利用有限域上的核指纹对单元进行分组，并在各组内验证和；通过对例外相等关系进行加权计数，并结合森林给出的秩界，可保证最终排序中期望只有至多 S + O(n^{7/4}) 个代表元。当 S = O(n²/log n) 时，该算法的代价与仅仅把输出写出来所需的代价相当。对于另一个确定性算法，当 S = O(n) 时，它可在 Θ(n²) 的最坏情况时间内合并相邻的行块；若数组中各有 O(n/log n) 个未知的外来元素，只要其余元素仅产生 O(n) 个不同的和，该保证依然成立。在一个规模为 65,536 对的双尺度实例上，把森林加入同样的样本后，代表元数量的中位数从 65,101 降至 11,918。

---

## 682. FaithProfile-Bench: Benchmarking Faithfulness in LLM-Generated Natural-Language User Profiles for Recommendation

**arXiv ID:** 2612.28814 | [PDF](https://arxiv.org/pdf/2612.28814v1)

**作者:** Xiao Chen `[一作]` (Hong Kong Polytechnic University), Qing Li `[通讯]` (Hong Kong Polytechnic University)

**关键词:** `Information Retrieval` `Recommendation System` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Sequential` `Benchmark`

基于大语言模型的推荐系统中的自然语言用户画像通常用于概括用户的交互历史，但其质量往往仅通过下游效用被间接评估，而未检验画像中的陈述是否有用户历史作为依据、是否准确刻画了用户兴趣的演变。为填补这一空白，本文提出了 FaithProfile-Bench，一个以证据为依据的画像忠实性评测基准，其包含由 10 个大语言模型在三个公开推荐数据集上生成的 1,021 份画像，并附有陈述级证据标注、二元的画像级标签，以及一套涵盖静态错误与时序扭曲的五大类分类体系。该基准区分了静态描述忠实性与动态时序忠实性，从而实现细粒度的评估与诊断。实验表明，具有代表性的忠实性评估器在此设定下迁移效果较差，尤其是在检测时序错误方面，这促使本文提出了反事实时序忠实性（Counterfactual Temporal Faithfulness, CTF）这一新的诊断性评估器：它比较由原始用户历史与其时序反转版本分别生成的画像，为动态陈述提供依据，并衡量在干预下其行为顺序是否发生一致的变化。总体而言，FaithProfile-Bench 为提升推荐场景中自然语言用户画像的忠实性提供了一个测试平台，相关数据与代码已公开发布。

---

## 683. Prediction of SLA Violation and Resolution Time in ITSM: Multi-Task Learning and Time Binning

**arXiv ID:** 2612.28790 | [PDF](https://arxiv.org/pdf/2612.28790v1)

**作者:** Ranya El Hadri `[一作]` (EasyVista), Ali Ait-Bachir `[通讯]` (EasyVista)

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Representation Learning` `Transformer` `Mixture of Experts` `Text` `Tabular` `Multimodality`

本研究利用融合了文本、类别与数值信息的真实ITSM工单数据，对服务级别协议（SLA）违约预测与工单解决时长预测展开探索。作者将MMoTE多任务模型适配到其应用场景，并与双嵌入架构相结合，进一步考察了时间分箱对时长预测的影响。在来自作者所在ITSM平台的两个真实数据集上的评估表明，该模型在SLA违约预测任务上取得了0.77和0.78的加权F1分数。精确的解决时长回归预测仍然较为困难；然而，将解决时长重新表述为三分类问题可获得更为稳定的结果，在最终架构对比中取得了0.73和0.70的加权F1分数。总体而言，研究结果表明白将语义特征与结构化特征同具有运维价值的预测目标相结合，在ITSM工单预测中具有应用潜力。

---

## 684. Kwen: From Post-Trained Qwen to Fixed-State Recurrence

**arXiv ID:** 2612.28848 | [PDF](https://arxiv.org/pdf/2612.28848v1)

**作者:** Jiajun Huang `[一作]`, TungYu Yeung `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Knowledge Distillation` `Compression` `Recurrent Neural Network` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Sequential` `Benchmark`

语言模型中的全注意力机制可以访问任意历史词元，但会带来随上下文长度增长的键值缓存，而 Kimi Delta Attention（KDA）通过将键值对压缩为固定大小的循环状态来避免这一问题，但其代价是后续更新可能覆盖早期关联，从而不利于长程检索。本文提出了 Kwen，一个通过对经过后训练的 Qwen3.5 教师模型进行转换而得到的完全循环模型：将教师的门控 Delta 网络（GDN）层替换为普通 KDA，并将教师的全注意力层替换为扩展状态 KDA（ES-KDA），后者在这些位置上使循环状态容量翻倍。转换过程中，兼容的教师投影与 GDN 衰减参数被直接迁移，替换后的混合器在教师监督下进行适配，随后对整个模型进行微调。在 2B 和 4B 规模上，转换后的模型在知识、数学和代码任务上恢复了相当可观的性能，其中知识和数学任务的恢复尤为显著，而推理密集型任务的提升则更为渐进。在 RULER 基准上，Kwen 4B 在九项任务、六种输入长度（4K 至 128K）上采用固定的请求状态分配，平均得分达 96.5%；在 128K 输入词元时，其请求缓存为 131 MiB，而 Qwen3.5-4B 为 4,158 MiB，且优化后的端到端运行速度快 1.65 倍。这些结果表明的教师引导式转换是一种面向部署的方法，可从经过后训练的混合语言模型中获得固定状态的循环模型。

---

## 685. SpikeWAM: Spiking World-Action Model for Efficient Closed-Loop Planning

**arXiv ID:** 2612.28804 | [PDF](https://arxiv.org/pdf/2612.28804v1)

**作者:** Zinan Liu `[一作]` (Nanyang Technological University), Lin Wang `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Computational Efficiency` `Optimization` `Robotic Intelligence` `Spiking Neural Network` `Recurrent Neural Network` `World Model` `Image` `Sequential`

世界-动作模型（WAMs）使机器人能够预测动作结果，但通常以相互独立的步骤处理闭环反馈，需要反复进行图像编码和轨迹优化，从而使频繁纠错的计算开销高昂。受生物感觉运动控制的启发——该类控制将感觉编码与内部预测高效结合——作者提出了SpikeWAM，一种面向严格计算预算下高效目标到达的脉冲世界-动作模型。其核心机制是耦合的脉冲式正向-逆向架构：由目标条件化的逆向模块提出初始动作序列，循环式正向预测器通过独立的潜在推演对候选方案进行评估。为优化提案，脉冲种群搜索（SPS）利用首脉冲采样和比较驱动的膜电位更新，在收缩的时域上以恒定搜索预算重新优化尚未执行的计划；同时，对冻结视觉编码器采用免训练的sigma-delta转换，通过跨观测复用计算实现增量感知。在四项LeWM目标到达任务上，SpikeWAM取得95.8%至100%的成功率，比默认LeWM规划器高出10.0至31.0个百分点，同时将想象的状态转移减少43.9倍、建模能耗降低581倍（每回合13.4毫焦）。在多物体的OGBench-Scene上，它在目标变化的状态上比重新训练的LeWM高出8.3个百分点，能耗低443倍。在十步观测延迟条件下，它在PushT和Reacher上仍保持92.8%至93.6%的成功率，而无世界模型时成功率最高仅为9.6%和50.8%。

---

## 686. What Do Additional Agents Buy? A Controlled Comparison of Single- & Multi-Agent Systems

**arXiv ID:** 2612.28759 | [PDF](https://arxiv.org/pdf/2612.28759v1)

**作者:** Max Ruiz Luyten `[一作]` (University of Cambridge), Jinsung Yoon `[通讯]` (Google Cloud AI Research)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文研究了开发者应当优化单智能体系统（SAS）还是构建多智能体系统（MAS），并检验了"增加智能体能通过专业化工作流、独立的上下文窗口以及测试时计算规模的扩展来提升性能"这一直觉。作者使用 Claude Sonnet 4.6 和 5、Gemini 3.8 Flash 以及 Qwen3-235B 作为骨干模型，在推理、商业自动化、文档研究和软件工程等任务上对经过优化的 SAS 与 MAS 配置进行了比较。在使用最新模型（Sonnet 5 和 Gemini 3.8 Flash）时，SAS 在各项基准测试中与所有被测 MAS 持平或更优，且通常成本更低（最多便宜三倍）、中位延迟最多低三倍；当优化器可以构建两种架构时，它会同时探索两者，但通常会返回 SAS，因为 SAS 候选方案得分最高。在 SWE-bench Lite、WideSearch、ADRS 和 SkyDiscover 上，SAS 同样与人工设计的已发表 MAS 持平或超越后者，其中包括近期报告了最先进或专家级成果的系统。MAS 仅在较旧或较弱的骨干模型（Sonnet 4.6 和 Qwen3-235B）上优于最佳 SAS，此时新创建的子智能体上下文可抵消长轨迹上的提前终止或准确率停滞问题。这些发现为现代骨干模型提供了一个实用的默认选择：先优化 SAS，只有在受控对比实验证明智能体确实有帮助时才增加智能体。

---

## 687. KeySpec: Weight-Internalized Dual-Key Covert Channels in Open-Weight LLMs via Mid-Spectrum Coding and Attention Relay

**arXiv ID:** 2612.28786 | [PDF](https://arxiv.org/pdf/2612.28786v1)

**作者:** FeiYu Wu `[一作]` (Xidian University), Hui Li `[通讯]` (Xidian University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Text`

本文指出，多比特大语言模型水印与语言隐写方法所依赖的采样器钩子（sampler hooks）存在脆弱性：当开放权重模型以纯参数形式分发时，这些钩子即告失效；而既有的权重内化方法（嵌入零比特指纹或逐词表分桶）则无法通过盲检测门控、损害推理能力、在文本编辑下崩溃，且可被神经分类器检测。作者提出 KeySpec——一种双密钥隐蔽信道，可直接编译进纯 FP16/BF16 权重而无需任何钩子，其做法是将中间层 MLP 冻结作为参数节省型的划分，并训练秩为 8 的中间注意力层，在平滑熵门控下跨 636 个词元中继经 Reed-Solomon 编码的 Hadamard 符号，从而将发送方授权与盲谱解码相分离。在 Qwen2.5-7B 上，KeySpec 实现 87.3% 的 20 比特门控恢复率（中文 97.1%，英文 65.2%，宏平均 81.2%），在 250 个样本上零误报；短答案任务的准确率与基线持平，仅在长文本覆盖场景下出现轻微的流畅性下降；黑盒监管者的检测接近随机水平（AUC 0.52–0.53）；在 4 比特 NF4 量化下仍保持 85.0% 的恢复率。636 词元扩频策略在改写和前缀裁剪攻击下可维持 60.0%–76.7% 的恢复率，而已收敛的分桶基线在门控与 GSM8K 任务上均告失败；在 Llama-3.1-8B 与 Gemma-2-9B 上跨 3B–14B 规模的跨模型族审计达到 0.575 的 Tier-3 AUC（盲测 30.7%，oracle 41.3%）。作者亦记录了若干局限，包括权重差分暴露、白盒攻击以及基于 SFT 的移除。

---

## 688. Towards a Universal Optical Foundation Model for Earth Observation

**arXiv ID:** 2612.28858 | [PDF](https://arxiv.org/pdf/2612.28858v1)

**作者:** Xuyang Li `[一作]` (Aerospace Information Research Institute, Chinese Academy of Sciences), Jocelyn Chanussot `[通讯]` (Universite Grenoble Alpes)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Representation Learning` `Domain Adaptation` `Transformer` `Auto Encoder` `Contrastive Learning` `Image` `Benchmark`

光学遥感基础模型通常受限于固定的通道配置与分词尺度，在迁移到异质光学影像时需要进行通道丢弃、输入层重新初始化或使用独立的模型变体。针对这一接口层面的瓶颈，作者提出了Any-Optical-Model（AOM），一种实现光谱与尺度联合兼容的统一基础模型。AOM引入了与光谱无关的分词器，采用共享的单波段图像块投影并辅以显式的波段身份编码，使单一骨干网络无需修改架构即可接受任意波段子集；同时采用多尺度自适应图像块嵌入，通过伪逆核缩放将预训练的图像块卷积核适配到目标图像块尺寸。在预训练阶段，AOM将逐通道掩码重建与批内跨尺度语义对齐相结合，在保留波段敏感的局部结构的同时，稳定跨分词粒度的全局语义。在13个多传感器分割与分类基准上，于部分微调、线性探测和全量微调三种设置下的实验表明，AOM在11项任务上排名第一，其中包括在Geo-Bench上整体提升+4.53 mIoU，在跨传感器SPARCS分割上提升+10.9 mIoU，同时在波段缺失和图像块尺寸变化条件下保持了一致的鲁棒性。

---

## 689. Fact-Checking in Türkiye: A Large-Scale Computational Analysis of Institutional Practices and Content

**arXiv ID:** 2612.28775 | [PDF](https://arxiv.org/pdf/2612.28775v1)

**作者:** Enes Altuncu `[一作]` `[通讯]` (Istanbul University-Cerrahpaşa), Enes Altuncu (Istanbul University-Cerrahpaşa)

**关键词:** `Computation and Language` `Classification` `Anomaly Detection` `Text`

事实核查正日益成为一项备受关注的公共利益实践，然而关于事实核查者的内容与实践，系统性证据仍然有限。本研究通过比较国际事实核查网络（IFCN）的签署方、非签署方以及国家设立的"打击虚假信息中央机构"（DMM），考察土耳其的事实核查生态系统，并以英语的IFCN和/或EFCSN成员作为参照组，数据基础为136,688条主张层面记录，其中18,576条来自土耳其。研究方法将元数据分析与全文自然语言处理相结合，包括经人工验证的多语言主张匹配和跨语言主题建模，以考察发布模式、裁定结果、主张重叠、主题、行动者、语言、语气与核查深度，并检验在控制主题与年份后群体差异是否依然存在。两个土耳其独立群体在总体议程上大体相似，但在裁定实践上差异显著：非签署方将98%的实质性标注主张判定为"虚假"，而在IFCN签署方中，"误导性"裁定占评级比例的39%，这一模式主要由Teyit所驱动。各机构在是否驳回已匹配主张方面大体一致，但这在很大程度上反映了被驳回主张的总体占比，而它们在具体裁定类别的分配上分歧更多。DMM则以简短驳斥、一律判定为"虚假"以及更狭窄、更少样化的主题议程而显得与众不同。各机构之间的主张重叠有限，而土耳其独立群体对卡赫拉曼马拉什地震、2023年大选等重大国内事件反应迅速。在控制主题与年份后，多数对比结果仍然相似，尽管可读性与语气方面的差异在群体内部并不一致。鉴于每个土耳其群体所含机构数量较少，作者指出，这些发现仅具描述性质，并不能确立IFCN成员身份或机构类型的因果效应。

---

## 690. Checkpoint accuracy is insufficient for deployable AI virtual sensing

**arXiv ID:** 2612.28839 | [PDF](https://arxiv.org/pdf/2612.28839v1)

**作者:** Jason Yoo `[一作]` (University of Illinois Urbana-Champaign), Syed Bahauddin Alam `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Physics Related`

本文认为，仅凭检查点（checkpoint）层面的预测精度不足以支撑神经算子虚拟传感器在实际中的部署，并证明执行路径——涵盖数值精度、后端和运行时配置——会显著影响可部署性与性能。在固定已学习权重的前提下，作者以一个换热器虚拟传感器为测试案例，在 NVIDIA Jetson Orin Nano 上针对四类算子族改变这些运行时因素。他们发现：在 Darcy 工作负载下，最低功耗路径每次场重建所消耗的能量是更快路径的四倍；半精度虽能降低某些路径的开销，却会阻断另一些路径，并可能在不抛出异常的情况下静默返回部分非有限的场值；只有一个算子族能成功走通未经修改的 ONNX 到 TensorRT 编译路径；而仅一项内存分配器设置就使换热器传感器的延迟从 61 毫秒变为 286–408 毫秒。作为一种建设性的解决方案，作者提出对该算子进行精确的实值傅里叶重构，在保留已学习映射的同时，打通了此前无法访问的编译路径，并相比 TorchScript 实现了 1.23 倍加速。总体结论是：可部署性必须针对每条运行时路径通过实证方式加以确立，而不能仅由检查点精度推断得出。

---

## 691. ARC-AGI-3D: Benchmarking Task Execution from Abstract Goals in Simulated 3D Environments

**arXiv ID:** 2612.28817 | [PDF](https://arxiv.org/pdf/2612.28817v1)

**作者:** Haoyuan Chen `[一作]` (InfRec), Pengfei Zhou `[通讯]` (National University of Singapore)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Agentic AI` `Vision Language Model` `Image` `Text` `Multimodality` `Mesh` `Benchmark` `Physics Related`

本文提出了 ARC-AGI-3D，一个基于物理的基准测试，用于考察智能体在三维环境中如何通过视觉交互从抽象目标出发执行任务。该基准涵盖 12 个场景、5 个领域和 48 项任务，并沿两条互补轴线组织：两个层级的指令抽象度与两个层级的机器人控制，共形成 96 个任务变体，其中每项任务在匹配的初始状态与判定条件下将标准提示与抽象提示配对，以考察规则发现、规划、记忆与应急处理能力。高层控制赛道提供双视角、离散导航以及在能量预算约束下的位姿条件交互，以隔离认知决策过程；原生赛道则开放标准化接口，支持在富接触物理环境下对五种仿真机器人的基座、关节、夹爪与传感器进行控制。在高层赛道的评测中，涵盖十种智能体配置与 20 名人类参与者，最优智能体可解决 45.8% 的独立变体（44/96），而人类为 88.1%（846/960）；视觉探索缩小了初始的抽象难度差距，但对更强的智能体而言执行损失依然存在，迁移能力在不同测试框架间存在差异，应急任务基本未被解决（4/240）。在原生赛道方面，基于 Quanta X1 Pro/G 的特权状态回放验证了 48/48 项固定起始任务的可解性、稳定性以及可变形网格的合理性，而自主视觉运动基准测试仍是一项开放挑战。

---

## 692. TwinEnv-Bench: Beyond Greenhouse Sandboxes via Counterfactual Evaluation of Reactive and Proactive Environment Adaptation in Software Agents

**arXiv ID:** 2612.28863 | [PDF](https://arxiv.org/pdf/2612.28863v1)

**作者:** Hengjie Zhu `[一作]` (TraceLite AI), Zhiyong Cao `[通讯]` (TraceLite AI)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Domain Adaptation` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Sequential` `Benchmark`

现代软件与终端智能体通常在统一的"温室"容器内完成训练后优化与评测，且默认配置宽松，由此造成训练—推理环境的结构性错配，掩盖了模型能否真正适应异构宿主环境这一问题。为此，作者提出了TwinEnv-Bench——一个反事实基准，包含93项脚本编写、系统运维与数据工程任务，这些任务在基线沙箱与单变量偏移的Linux沙箱中成对配置，并使用完全相同的显式契约提示、工作区和宿主隔离验证器，从而区分"会暴露错误的交互式可见偏移"与"样本层面静默但可在宿主端被发现的部署潜在偏移"。在九个前沿模型和5,022条成对轨迹上，作者报告称：99.0%的基线能力在端到端目标通过率Pass@1下跌至48.3%，在严格的三次运行可靠性指标下跌至33.6%，且不存在任何反向转变；失败的潜在偏移运行会以基线投入水平提前退出，而在被探测出的失败案例中，仍有57.0%未能将观察到的宿主约束转化为边界安全的代码。虽然与任务无关的预检系统提示可将潜在偏移准确率在全部九个模型上最多提升29.5个百分点，但因果对照实验与外部脚手架评测表明，框架层面的提示只是一种脆弱的权宜之计而非持久方案：它带来+62%至+149%的整体token开销，在可见偏移场景下使强模型性能下降11.7个百分点，在外部框架中因脚手架诱导的探测抑制而失效，并且在100%探测条件下仍存在明显的后饱和能力差距——全套任务均值为72.8%，93项任务中有47项低于80%。作者主张，无提示评测应作为标准衡量尺度，而主动的环境探索与边界安全合成必须被内化为智能体策略的一部分（例如在后训练阶段采用操作系统层面的域随机化），而非外包给静态的框架提示。

---

## 693. ZK-Bind: Stealing-Resistant Zero-Knowledge Watermarking for Large Language Models

**arXiv ID:** 2612.28856 | [PDF](https://arxiv.org/pdf/2612.28856v1)

**作者:** Xiaoyu Li `[一作]` (University of New South Wales), Jiankun Hu `[通讯]` (University of New South Wales)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

本文研究了在验证明文是否源自特定大语言模型时，公共可审计性与密钥保密性之间的张力，指出现有零知识水印检测器中一个尚未解决的"窃取—研磨—否认三重困境"（Stealing–Grinding–Repudiation Trilemma）。作者证明，静态密钥会在公共流量中泄露词频偏移，使多查询水印窃取能够在服务提供方的承诺下以100.0%的成功率伪造文本；轮换的、与响应无绑定的随机数虽能阻断API窃取，却允许不诚实的服务提供方在毫秒级研磨随机数，从而将99.995%的人类文本虚假归因于自己，同时使脱罪电路呈指数级膨胀；而确定性阈值则可在256次查询内对81.9%的文本实施1比特预言机擦除。为化解这些攻击，作者提出了ZK-BIND——一个构建于BN254之上、基于自提取对偶反质子空间（antithetic subspaces）的零知识水印系统：在线解码通过覆盖64条Poseidon2反质子流的单调高斯Copula进行采样，零证明开销，可维持原生服务速度的99.6%–99.9%。在争议阶段，每个上下文窗口仅需一次宽度为4的Poseidon2调用即可压缩出32字节并形成32个对偶反质子孪生，且零乘法门开销，从而锁定一个经Huber截断的次序统计量，消除研磨（膨胀率0.0%）与欺骗（0.0%），并通过承诺阈值抖动降低预言机擦除，在GPU上以纯128字节Groth16证明在0.25秒内完成归因或脱罪证明（使用查找表为0.13秒，验证仅需1.82毫秒）。在参数量从0.49B到32.8B的九个开放权重模型上，ZK-BIND在超出容量时仍以0.01%的假阳性率实现94.4%–100.0%的检测率；而一个经合并的Frontier-DPO检查点在95.0% GSM8K准确率下将32.8B模型的检测率从30.0%提升至89.7%。

---

## 694. Inter-Trajectory Dependence Limits Answer Coverage in Local dLLM Repair

**arXiv ID:** 2612.28808 | [PDF](https://arxiv.org/pdf/2612.28808v1)

**作者:** Lingshuai Lin `[一作]` (Fudan University), Na Zou `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Computation and Language` `Computational Efficiency` `Hyperparameter Search` `Explainability and Interpretability` `Transformer` `Large Language Model` `Diffusion model` `Text` `Benchmark`

本文研究了为何在扩散大语言模型（dLLMs）中通过序列式修复进行推理时计算扩展所带来的性能提升有限，重点关注轨迹间依赖性问题——即 successive 修复候选是否探索了不同的答案状态。作者提出了一个诊断框架，结合答案层面指标、超参数扫描和重掩码干预手段，在四种 dLLMs 和三类可验证任务上评估成对答案一致性、唯一答案数量、oracle pass@k 以及修正率/退化率。他们发现，序列式局部修复产生的候选答案高度相关，其答案覆盖度显著低于独立采样，即使修复过程采用与独立采样器相同的分块核与去噪预算，这一差距依然存在。当将独立初始化链的状态汇集在一起时，该缺陷便不再出现，这表明问题特定地存在于单条链内相邻状态之间的依赖性，而非修复机制本身。所评估的局部重掩码变体均无法可靠地弥合这一覆盖度差距，据此作者建议，在分配推理时计算以提升答案覆盖度时应优先考虑轨迹层面的多样化，局部修复应发挥精修作用而非探索作用。

---

## 695. Beyond Binary Selection: Fuzzy Granular Routing for Audio-Visual Test-Time Adaptation

**arXiv ID:** 2612.28781 | [PDF](https://arxiv.org/pdf/2612.28781v1)

**作者:** Yuanpeng He `[一作]` (Peking University), Wenpin Jiao `[通讯]` (Peking University)

**关键词:** `Artificial Intelligence` `Classification` `Recognition` `Domain Adaptation` `Optimization` `Transformer` `Video` `Audio` `Multimodality` `Benchmark`

本文研究视听测试时自适应问题：当某一模态被损坏时，模型可能对由此驱动的预测产生过度自信，而最小化熵可能进一步强化此类错误；同时，丢弃所有不确定的预测又会浪费批次内关于类别分布的信息。作者提出模糊粒度路由（Fuzzy Granular Routing，FGR），这是一种无需源数据的自适应方法，利用弱增强视图与强增强视图之间的一致性来决定每个无标注样本对自适应的贡献方式：可靠样本引导证据对齐，中等可靠样本接受温和的熵锐化，不确定样本则促进批次内的多样性。一个逆风险控制器在线平衡这些目标，并设有信任下限机制，在可靠样本变得稀缺时恢复源模型参数并暂停进一步更新。FGR仅自适应第一个融合块的查询、键、值投影，约占骨干网络的1.1%，且不改变推理计算图。在Kinetics50-C和VGGSound-C基准上，FGR在两个基准的全部15种视频损坏类型上均优于READ；当Kinetics50-C上两种模态同时退化时，在十二种视频噪声与录制环境声音的组合下，FGR将平均准确率从11.8%提升至20.3%。

---

## 696. Pine Voice 1.0: Real-Time Reasoning for Complex Tasks

**arXiv ID:** 2612.28768 | [PDF](https://arxiv.org/pdf/2612.28768v1)

**作者:** Hao Fu `[一作]` (Pine AI), Stanley Wei `[通讯]` (Pine AI)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Chain-of-Thought` `Audio` `Text` `Multimodality` `Benchmark`

本文提出了Pine Voice 1.0，这是一个已投入部署的语音智能体，由Pine Live-R1驱动；该模型面向复杂口语任务设计，需要在保持对话流畅的同时对目标、约束和行动进行推理。其核心机制是自适应地交错组织推理、语音回复、工具调用与语音控制，由模型自行决定这些片段的顺序与长度，从而在不等待整个任务被完全解决的情况下逐步推理以做出下一个对话决策，由此在推理深度与响应速度之间取得平衡。作者还构建了pine-negotiate基准，它源自真实世界的谈判案例，并以任务成功率进行评估。Pine Voice在pine-negotiate上取得85.2%的准确率，比所评估的最强基线高出9.6个百分点，首个音频输出的中位延迟为0.75秒，并在τ-voice 1.0上取得87.3%的通过率。该报告提供了Pine Live-R1的技术细节，以及它如何支撑可用于生产环境的实时语音智能体。

---

## 697. VLMVaccine: A Defense Against Jailbreak Attacks on Vision-Language Models Preserving Legitimate Functionality and Inference Efficiency

**arXiv ID:** 2612.28757 | [PDF](https://arxiv.org/pdf/2612.28757v1)

**作者:** Hongyi Miao `[一作]` (Shandong University), Guangtao Zhai `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Computational Efficiency` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Multimodality`

视觉-语言模型（VLMs）由于其多模态视觉感知能力，相较于纯文本大语言模型扩大了越狱攻击的攻击面，然而现有的针对VLMs的越狱防御方法为了达到防御效果而牺牲了实际部署的可行性。本文重新定义了越狱防御的目标，即在针对越狱攻击的强防御有效性、保留良性使用下的正常功能以及高推理效率三者之间实现平衡的三角权衡。在这三个目标的指导下，作者提出了VLMVaccine——一种基于LoRA适配器的模型疫苗，它采用分而治之的策略来应对不同的越狱类别。具体而言，在混合数据上微调得到专门的模型疫苗，每一种都与特定的越狱类别相对应，从而稳健地保护易受攻击的模块，同时基于LoRA的轻量级设计在推理过程中引入的计算开销可忽略不计。在多个基准数据集上的实验结果表明，VLMVaccine在防御有效性方面优于现有的越狱防御方法，同时还能保留正常功能并维持推理效率。

---

## 698. UCFX: Effects and Handlers for Universal Composability

**arXiv ID:** 2612.28785 | [PDF](https://arxiv.org/pdf/2612.28785v1)

**作者:** Jesse Sigal `[一作]` (University of Edinburgh), Sabine Oechsner `[通讯]` (Vrije Universiteit Amsterdam)

**关键词:** `Programming Languages` `Safty and Privacy`

通用可组合性（UC）框架支持对密码协议进行模块化的安全性推理，但它依赖于低层次的交互式图灵机，抽象支持极为有限，导致协议描述冗繁；因此密码学家通常以自然语言或非形式化伪代码来描述协议，而其中的歧义会掩盖控制流与攻击者能力，可能使安全性证明得出与预期目标不符的保证。为解决这一问题，作者提出了 UCFX——一种类型化语言，它利用效应处理器（effect handlers）来表达 UC 中的协作式控制流与对抗性交互，并通过其语法与类型系统对 UC 实体之间的通信施加关键约束。作者证明了 UCFX 的类型安全性，并给出了一个实现，展示了密码学家如何以精确的语义来表达、组合并执行协议及其安全模型。UCFX 的表达能力通过密码学文献中的两个案例研究得以体现：一个安全信道的构造，以及关于数字签名方案安全性定义中微妙之处的一个经典结果。

---

## 699. ARGO: A Regional-Global Joint Method for Region-Flexible Weather Forecasting

**arXiv ID:** 2612.28822 | [PDF](https://arxiv.org/pdf/2612.28822v1)

**作者:** Yifei Ding `[一作]` (East China Normal University), Bin Yang `[通讯]` (East China Normal University)

**关键词:** `Artificial Intelligence` `Representation Learning` `Transformer` `Time Series` `Physics Related`

本文研究了区域灵活气象预报这一挑战性问题：现有数据驱动方法要么直接进行全局预报，要么针对特定区域构建系统，这限制了它们在不同地理位置和空间范围的区域之间进行泛化的能力，也难以筛选出可用于指导区域预测的相关全局信息。作者提出了ARGO，一种区域—全局联合方法，融合了地理感知位置编码（GaPE）、随机区域采样以及辅助对齐损失，以学习在不同区域间可迁移的预报模式和相互兼容的地理表征。为筛选全局信息，ARGO采用全局令牌路由器（GTR），在选择相关的近处与远处令牌的同时保留广泛的全局上下文，随后通过潜空间交叉注意力实现区域—全局融合。在0.25°分辨率下开展的实验表明，ARGO在区域预报精度上优于当前最先进的基线方法，并且能够跨不同区域实现泛化，无需从头重新训练。

---

## 700. Discovering internal states for multi-scale constitutive modelling of granular materials

**arXiv ID:** 2612.28812 | [PDF](https://arxiv.org/pdf/2612.28812v1)

**作者:** Yi Zhu `[一作]` (State Key Laboratory of Bridge Safety and Resilience, Beijing University of Technology), Xiaojun Li `[通讯]` (State Key Laboratory of Bridge Safety and Resilience, Beijing University of Technology)

**关键词:** `Machine Learning` `Representation Learning` `Explainability and Interpretability` `Graph Neural Network` `Ordinary Differential Equation` `Graph` `Physics Related`

土体的本构建模在岩土力学领域面临一项根本性挑战，即难以将不断演化的微观结构与宏观观测相联系，并识别其背后的内部状态变量及其演化规律。为解决这一问题，作者提出了颗粒接触图潜在演化模型（GraCoLE），这是一种数据与物理双驱动的跨尺度本构建模范式，融合了图神经网络、符号回归与连续介质热力学。GraCoLE从离散元模拟生成的颗粒接触图中学习低维内部变量，并同时发现其演化规律与显式自由能函数，从而将本构关系的发现与材料参数标定相分离，使颗粒尺度的结构信息嵌入本构方程之中，而这些方程随后可仅借助宏观量测数据完成标定。在卡尔斯鲁厄细砂的应用中，该方法表明六个内部变量即足以表征排水与不排水两类模型中的内部状态演化，既能捕捉可恢复的状态变化，也能刻画累积性状态变化，且各变量呈现出不同的力学角色。所得模型能够准确预测多种加载条件下的应力响应，有限元实现结果显示其在均质与非均质边界值问题中均有效，可重现试件的实测响应，并给出与SANISAND相当的荷载—沉降关系和应变场。作者认为，GraCoLE将人工智能的作用从学习宏观材料响应拓展至发现其背后的本构规律，从而为连接颗粒尺度结构演化与工程尺度力学预测开辟了一条新途径。

---

## 701. Flow-Lag: Sensitivity-Aware Primal-Dual Optimization for Safe Flow Policies

**arXiv ID:** 2612.28806 | [PDF](https://arxiv.org/pdf/2612.28806v1)

**作者:** Xuefeng Wang `[一作]` (Purdue University), Lei Zhang `[通讯]` (Purdue University)

**关键词:** `Artificial Intelligence` `Optimization` `Safty and Privacy` `Reinforcement Learning from Human Feedback` `Robotic Intelligence` `Reinforcement Learning` `Flow-based Model` `Benchmark`

基于流的策略能够表达丰富的动作分布，并在强化学习中展现出强劲性能，但为其施加安全约束仍然困难，因为现有的大多数优化方法依赖于在内部流过程上定义的代理目标（如流匹配目标或路径空间目标），而非直接优化实际部署的终端策略。这造成了代理目标与终端策略之间的失配：策略通过代理目标进行更新，而安全性最终却由在环境中执行的终端动作决定。作者表明，这种失配会显著削弱原始-对偶强化学习中的安全修正效果，具体而言，增大拉格朗日乘子可能引起流策略的大幅变化，却只能带来有限的代价下降。为此，他们提出了Flow-Lag——一种敏感度感知的原始-对偶框架，该框架将终端代价信息沿流动力学进行传播，以度量实际策略更新的安全响应，并利用该响应来自适应调整乘子并校准策略更新，从而使原始-对偶修正与其终端效果直接关联。在Safety-Gymnasium导航任务和速度约束的Safe MuJoCo基准测试中，Flow-Lag相较于具有代表性的基于流的方法以及传统安全强化学习基线，取得了更优的奖励-安全性表现。

---

## 702. The second and third moment subset sums over finite fields with applications to coding theory

**arXiv ID:** 2612.28788 | [PDF](https://arxiv.org/pdf/2612.28788v1)

**作者:** Qi Liu `[一作]` (Nanjing Normal University), Haiyan Zhou `[通讯]` (Nanjing Normal University)

**关键词:** `Information Theory`

本文针对特征不小于五的有限域，建立了二阶矩和三阶矩子集和问题的显式一致可解范围。具体而言，当 q ≥ 13 且 4 ≤ k ≤ q − 4 时，任意给定的前两个幂和的二元组均可由该域的某个 k-子集实现；当 q ≥ 19 且 6 ≤ k ≤ q − 6 时，任意给定的前三个幂和的三元组均可由该域的某个 k-子集实现。作为这些结果的应用，作者排除了扭 Reed–Solomon 码、广义 Reed–Solomon 码的扩展子码以及一类扭广义 Reed–Solomon 码中特定形式的深度孔。此外，本文还证明了某些扭广义 Reed–Solomon 码是近似 MDS 码，而某些广义 Roth–Lempel 码不是 MDS 码。

---

## 703. Discourse-Level Watermarking using Rhetorical Structure Theory

**arXiv ID:** 2612.28797 | [PDF](https://arxiv.org/pdf/2612.28797v1)

**作者:** Charlie McMichael `[一作]` (University of Strathclyde), Serge Sharoff `[通讯]` (University of Leeds)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

大语言模型生成的文本与人类写作之间的差异日益缩小，而现有的许多水印方案在改写等保持语义不变的变换面前仍然脆弱。为解决这一问题，作者提出了他们所称的首个以修辞结构理论（RST）为基础的篇章级水印框架，该框架利用修辞关系及其层级组织作为水印信号的载体，而非依赖词汇选择。该方法以基于提示的黑盒流水线形式实现，无需访问模型内部结构，可适用于现成的各类大语言模型。在多个数据集和文本生成设置下的评估表明，在1%的误报率下，该方法在改写前的真阳性率达到97%至99%。与PostMark这一较强的黑盒水印基线相比，基于RST的方法在整体上将对改写的鲁棒性提高了约15个百分点，在OpenGen数据集上提高了18个百分点，且未明显降低输出质量。作者指出，篇章结构是文本水印中一个前景广阔且尚未被充分探索的维度，为在预期存在改写的场景下对大语言模型生成内容进行可靠的来源验证提供了新的机会。

---

## 704. Order-Invariant Online Learning Forces an Exponential Family

**arXiv ID:** 2612.28764 | [PDF](https://arxiv.org/pdf/2612.28764v1)

**作者:** Thomas L. Lee `[一作]` (Chandar Research Lab, Polytechnique Montréal, Mila - Quebec AI Institute), William Toner `[通讯]` (Sakana AI)

**关键词:** `Machine Learning` `Optimization`

本文研究了在线自然梯度下降何时能够实现序不变性——即一个理想的在线学习器无论可交换数据以何种顺序到达，都应达到相同的状态。作者将每次更新视为一个流，并通过李括号（Lie bracket）来度量交换两个观测点所产生的影响，序不变性要求这些李括号为零。他们证明，该条件成立当且仅当模型为指数族且观测 ν 次之后的学习率为 1/(ν+d)，此时更新即退化为共轭贝叶斯更新，也就是对充分统计量做滑动平均。若采用常数学习率，则自然梯度下降对任何模型都是顺序依赖的。作者还证明了一个更一般的结论：对任意预条件子而言，若某个梯度学习器具有序不变性，则其损失函数必须具有与指数族对数似然相同的形式。作者据此得出结论：序不变性要求数据进入损失函数所经由的特征是预先固定的，这意味着这些特征无法由同样的更新过程学习得到。

---

## 705. Weights Aren not Enough: Weight-Space LoRA Backdoor Detection Measures Training Distribution, Not Backdoors

**arXiv ID:** 2612.28778 | [PDF](https://arxiv.org/pdf/2612.28778v1)

**作者:** Srivathsa H. Honyal `[一作]` (BITS Pilani, Dubai Campus), Raja M `[通讯]` (BITS Pilani, Dubai Campus)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Anomaly Detection` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本文研究了面向低秩适配（LoRA）适配器的权重空间后门检测方法是否真正识别出功能性后门，其动因在于从 Hugging Face 等公共平台下载未经核验的适配器所带来的安全风险。作者审计了一种已发表的权重空间检测器，该检测器据称在三个基座模型上均达到完美 AUC（1.00）且零误报，但其基准测试并未验证被标记适配器中的后门是否真正生效。作者以更高的投毒率复现了投毒流程并训练了 400 个适配器，发现其中仅 60 个（15%）在触发提示下表现出可靠的的后门行为；而该检测器标记了 280 个适配器（70%），却只识别出 60 个有效后门中的 24 个（40%），这表明其评分与训练强度相关，而非与后门功能性相关。作者进一步展示了两种与检测器无关的攻击手段，可完全规避检测：将更新分散到所有层可使检测率从 100% 降至 21%，同时保持后门功能；在与防御方干净适配器相匹配的数据集上训练，则使 52 个有效后门中零个被检出，而这一攻击仅需了解八个数据集中的两个。针对特定攻击的检测器能够实现完美区分，说明判别性信息确实存在于权重之中，但其局限在于决策规则——它识别的是比干净更新更"尖锐"的更新，而非在功能上确实存在后门的更新；检查所有层可以在无误报的情况下检出分布式攻击，但无法应对数据匹配攻击。这些发现表明，完美的权重空间检测分数可能反映的是基准测试的特性，而非实际的后门功能，凸显了对适配器安全性进行行为验证的必要性。

---

## 706. APEX: Accuracy Projection from Verifier-Labeled Experience for Offline RLVR

**arXiv ID:** 2612.28864 | [PDF](https://arxiv.org/pdf/2612.28864v1)

**作者:** Junbin Qiu `[一作]`, Yao Shu `[通讯]`

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Text`

本文研究具有可验证奖励的离线强化学习（RLVR）问题，其中学习者被限制在由参考策略记录下来的缓存响应与验证器标签之上，无法在参考策略支撑集之外进行探索。作者指出，在这种设定下，二元验证器型RLVR所诱导的策略目标即为精度最优的参考投影（accuracy-optimal reference projection），其定义为KL正则化RLVR在温度趋于零时的极限，等价于在验证器精度达到单位值条件下KL散度最小的参考支撑策略；据此，他们将离线RLVR建模为一个伯努利密度比问题，其中正确响应支撑投影策略，而错误响应则用于识别需要剔除的参考策略概率质量。他们提出了APEX方法（基于验证器标注经验的精度投影），利用二元正确性似然在已记录的参考策略rollout上拟合KL奖励—策略坐标。理论分析建立了总体策略一致性、一个精确的精度间隙恒等式、随组大小N与正确响应比例q按1/[Nq(1−q)]缩放的有限样本界，以及对奖励加权与拒绝采样SFT基线的偏差—方差解释。在实证方面，基于GSM8K和BigMath微调实验的比率分层研究支持了上述分析，其中APEX的增益在同时包含正确响应支撑与错误响应标签的rollout组中最为显著。除数学推理任务外，APEX在Search-R1的多轮检索与问答任务上同样优于离线基线和在线GRPO方法。

---

## 707. Timestep Sampling: A Framework for Adding Explicit Time Optimisation to MPPI in Robot Motion Planning

**arXiv ID:** 2612.28852 | [PDF](https://arxiv.org/pdf/2612.28852v1)

**作者:** Zhenyu Gao `[一作]` (University College London), Yunda Yan `[通讯]` (University College London)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Computational Efficiency`

机器人经常需要在满足物理约束的前提下尽可能快地完成任务。尽管已有若干模型预测路径积分（MPPI）控制的变体通过在固定时间域内对进展给予奖励来间接加快任务完成速度，但本工作提出了时间最优MPPI（TO-MPPI），以显式地优化时间域。TO-MPPI是对现有MPPI方法的一种灵活扩展，仅引入一个额外的连续决策变量，从而实现对控制序列与预测时间步长的联合采样，使得同一次更新中的多次采样轨迹可以跨越不同的时间域，同时保持预测步数固定。一种变分推断的表述方式给出了用于更新这两个变量的共享重要性权重；当优化得到的时间步长短于系统的控制周期时，会通过一个执行对齐步骤对所得规划进行调整以便执行。在涉及自主赛车、火箭着陆和移动机器人导航的三个案例研究中，时间步长采样使标准MPPI的平均任务完成时间降低了19%–52%，使带进展代价的MPPI降低了19%–44%，而计算开销仅有适度增加。

---

## 708. How access assignments shape audits of protected vector search

**arXiv ID:** 2612.28824 | [PDF](https://arxiv.org/pdf/2612.28824v1)

**作者:** Sergei Kurilenko `[一作]` `[通讯]`, Sergei Kurilenko

**关键词:** `Information Retrieval` `Retrieval` `Explainability and Interpretability` `Text`

本文研究了访问权限分配如何影响受保护向量搜索审计的解释，特别针对由此产生的歧义问题：开放分数与受保护分数之间不断扩大的差距，可能反映的是访问权限从原始嵌入中变得愈发可预测。作者提出了一种诊断方法，利用每个索引发布中不同数据块内相同的文档对，来评估每个余弦分数对共享访问的预测能力，在置换策略分配并保持分组规模的同时，追踪开放表示与受保护表示的受试者工作特征曲线下面积（AUC）。在30种集合、策略规则与编码器的组合中，从置换标签到参考标签，开放AUC的均值提升了0.09796，达到0.32690，而受保护AUC均值的最大绝对变化仅为0.00425，表明从嵌入中预测访问可预测性在开放设置下明显更强。对配对采样的同步界限能够将差值中每一个端点变化与零区分开来，但其中任何第一步都未达到显著性。另一项独立检验凸显了覆盖度的重要性：当真实行可见且每篇文档仅对应一个策略时，共享同一数据块可在整体AUC接近二分之一的情况下，识别出0.71%至5.79%的同策略文档对且无误报。最后，在固定授权候选项以隔离检索中的数值变化后，受保护的前十结果在574,860次评估中有322次发生了成员变动，其中精确的参考并列占这些变化的73.9%。

---

## 709. Geometric Decomposition of Reasoning Logic in Latent Spaces

**arXiv ID:** 2612.28819 | [PDF](https://arxiv.org/pdf/2612.28819v1)

**作者:** Ziwen Zhao `[一作]` (The Hong Kong University of Science and Technology (Guangzhou)), Menglin Yang `[通讯]` (The Hong Kong University of Science and Technology (Guangzhou))

**关键词:** `Machine Learning` `Explainability and Interpretability` `Knowledge Distillation` `Representation Learning` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

本文从全局推理几何的视角研究了大语言模型中的潜在思维链推理问题，指出现有潜在推理方法主要依赖结果奖励目标，仅监督潜在思维链是否到达答案状态，而无法为推理空间本身提供有意义的引导。作者基于紧凑奇异值分解提出了潜在推理链的几何分解方法，将推理空间分离为主方向与正交子空间，并在实证上将主方向与核心逻辑形式相关联，将正交子空间与推理中的语义过渡逻辑相关联。在此分解的基础上，作者提出了一种用于蒸馏式潜在推理的辅助目标，使潜在推理链与语言思维链的主方向对齐，同时在正交子空间中均匀扩展潜在链。从理论和实证两方面，作者表明结果奖励型模型会导致病态的推理过程，即中间状态向推理空间中的某个"理想出口"收敛，从而在困难问题上性能下降；而基于几何分解的目标能够缓解这种收敛，并为答案解码提供更丰富的推理信息。在Llama 3和Qwen 3模型上的实验显示，在困难数学推理设置下，该方法相比结果奖励型方法在平均Pass@1上取得了12.7%–35.5%的相对提升。

---

## 710. Denoising Lévy Scores for Generative Modeling

**arXiv ID:** 2612.28815 | [PDF](https://arxiv.org/pdf/2612.28815v1)

**作者:** Chengyu Liu `[一作]` (City University of Hong Kong), Xiang Zhou `[通讯]` (City University of Hong Kong)

**关键词:** `Machine Learning` `Generation` `Optimization` `Computational Efficiency` `Score-based Model` `Stochastic Differential Equation` `Image`

本文提出了高斯-列维分数模型（Gaussian-Lévy Score Model，GLSM），这是一个用于基于分数的生成建模中列维驱动采样的框架，其运行在固定的函数评估预算之下。其核心思想是：在前向过程中保留标准的高斯扰动，但仅在采样步骤引入列维 Langevin 校正器（Lévy Langevin correctors，LLCs），利用列维分数——即 Stein 分数的非局部推广——来实现分离区域之间的长程转移，以此替代在每个噪声水平上的布朗 Langevin 松弛过程。作者进一步提出了去噪列维分数匹配（Denoising Lévy Score Matching，DLSM），该方法以不同强度的高斯噪声扰动数据，并联合估计相应的列维分数。在合成的多模态与重尾目标分布上，该方法在相同函数评估次数（NFE）下将 W₁ 误差相比布朗采样器降低了最多 9.4 倍。在相同的低 NFE 预算下，该方法在 CIFAR-10、CelebA-64 和 CIFAR-10-LT 上取得了低于布朗采样器的 FID，并且在 CIFAR-10-LT 上还能更准确地复现其长尾类别分布。

---

## 711. A 28-nm Delay Element With a Footer Gated by a FeFET CAM Cell for Time-Domain Hamming-Distance Search

**arXiv ID:** 2612.28809 | [PDF](https://arxiv.org/pdf/2612.28809v1)

**作者:** Jeries Mattar `[一作]` (Andrew and Erna Viterbi Faculty of Electrical and Computer Engineering, Technion—Israel Institute of Technology), Nicolás Wainstein `[通讯]` (Andrew and Erna Viterbi Faculty of Electrical and Computer Engineering, Technion—Israel Institute of Technology)

**关键词:** `Emerging Technologies` `Retrieval` `Computational Efficiency`

内容可寻址存储器（CAM）通过并行计算查询字与所有存储字之间的汉明距离（HD）来加速最近邻搜索。在时域CAM中，匹配线电压按其裕量在不同HD等级之间进行划分，每出现一个不匹配的比特就增加一级延迟步；该步长必须相对于延迟波动保持足够大，而当采用双FeFET的CAM单元承载级电流时，这种延迟波动遵循铁电场效应晶体管（FeFET）的漏电流波动规律。为解决这一问题，作者提出了一种延迟单元（DE），其中CAM单元控制一个电流饥饿型反相器的底部NMOS，从而使单元本身不承载级电流。作者采用28纳米CMOS工艺流片实现了由两个DE构成的延迟链和一个2位时间数字转换器（TDC）。在二进制查询值下，TDC对全部16种组合均返回正确的HD，实测步长约为155皮秒。在三值查询值下（其中0.5计为半个不匹配），延迟链输出边沿形成的HD等级间隔约为65皮秒，表明在三值编码下步长有所减小但仍可分辨。

---

## 712. Black-Box Parameter Recovery of Multilayer Transformers in FP16: Attack on Pythia-14M

**arXiv ID:** 2612.28787 | [PDF](https://arxiv.org/pdf/2612.28787v1)

**作者:** Jiaqi Zheng `[一作]` (Tsinghua University), Xiaoyang Dong `[通讯]` (Tsinghua University)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Transformer` `Large Language Model` `Text`

本工作展示了在原生FP16推理条件下，对预训练多层Transformer进行端到端黑盒参数提取的能力，其访问点仅为连续输入嵌入以及最终LayerNorm之前的相应残差输出。为应对FP16舍入误差带来的挑战，作者引入了零载波与非对称尺度探测技术，以分离注意力信号并重建中间隐藏状态，同时利用GELU激活函数的奇偶分解来恢复前馈网络参数。在Pythia-14M模型上，使用408,640条查询序列实施攻击后，该方法精确恢复了六层的排列顺序，正确分配了全部24个注意力头，并在输入与输出余弦相似度均超过0.95的条件下匹配了94.89%的前馈神经元。所恢复的模型在留出随机嵌入上的相对残差误差仅为0.866%，表明该提取方法具有实际可行性。

---

## 713. Beyond Fixed Rubrics: An LLM-Written Per-Problem Verifier for Math Diagrams

**arXiv ID:** 2612.28801 | [PDF](https://arxiv.org/pdf/2612.28801v1)

**作者:** Shahrzad Esmat `[一作]` (Pandita AI Inc.), Harish Kashyap `[通讯]` (Pandita AI Inc.)

**关键词:** `Software Engineering` `Classification` `Generation` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Image` `Text` `Multimodality` `Benchmark`

本文关注如何大规模验证大语言模型所绘制数学示意图的正确性，并指出以往方法（如 DiagramIR）依赖一套固定的评分准则，无论具体图示内容或题目要求如何，都只检查相同的属性。所提出的替代方案让大语言模型针对每道题编写验证检查，分三步进行：列出正确图示必须满足的属性、生成代码逐一检查每项属性、再对代码判定为违反的属性重新审查，只有当代码与大语言模型的判断一致认定存在违反时才拒绝该图示。作者承认大语言模型编写的属性和代码本身也可能出错，他们在 225 道平面几何题上评估由 Claude Opus 5 编写的检查，并借助两种源自软件验证的工具——空检查检测（识别在所有图示上都通过的检查）和变异测试（评估某项检查是否对正确图示通过、对错误图示失败）——其中错误图示通过在正确图示中注入错误构造而成，并经筛选保留 58 个经人类专家确认确为错误的图示。评估结果显示：八分之一的检查是空检查（在所有图示上都通过）；专家在 462 条大语言模型编写的属性中仅发现 5 条有误；但生成的代码只有 27% 的情况真正检验了其对应属性所规定的内容，表明大语言模型在阐明"应检查什么"方面明显强于编写"如何检查"的代码。尽管存在这些局限，该验证器在正确图示和错误图示上的表现均显著优于 DiagramIR：对于 GPT-5、GPT-5 mini 和 DeepSeek V4 Flash 绘制的正确图示，它误拒 20%，而 DiagramIR 的误拒率为 40%；同时它检出 57% 经专家确认的错误图示，而 DiagramIR 仅为 28%。

---

## 714. AffectEdit: What Should an Affective Image Editing Metric Measure?

**arXiv ID:** 2612.28798 | [PDF](https://arxiv.org/pdf/2612.28798v1)

**作者:** Kilichbek Haydarov `[一作]` (King Abdullah University of Science and Technology), Mohamed Elhoseiny `[通讯]` (King Abdullah University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Data-Centric Learning` `Vision Language Model` `Image` `Multimodality` `Benchmark`

本文考察了现有用于评价情感图像编辑的指标是否与人类对情感质量和场景保持的判断相一致。作者构建了AffectEdit数据集，包含由五种编辑模型生成的1,406个编辑结果，每个结果由约五名人类评分者就其在保持场景的同时表达目标情感的程度进行评分。研究发现，情感编辑相关文献中所考察的所有指标——包括一个已发表的、在情感项之外加入场景项的复合指标——都会错误地偏好两类失败编辑中的一种：完全替换场景的内容置换，或毫无改变的同一性编辑。通过将这些错误追溯到场景相似度的度量方式以及情感项与场景项的组合方式，作者借助受控对比实验证明，衡量两幅图像所描绘内容的场景度量必须对情感分数进行门控，而非与之相加，且这一门控规则在所有三种被测试的情感分类器上均成立。作者基于该原则提出的无需训练的实现方案——感知情感编辑保真度（PAEF）——能够成功拒绝上述两类失败编辑，并且与人类判断的一致性优于所有被考察的现有指标，包括在一批未用于其设计的留出编辑数据上也是如此。多模态评判模型与人类评分的一致性更高，但成本显著更高，且其中多数模型对内容置换的区分效果较差，因此PAEF更适合用于大规模批量筛选编辑结果。作者计划在论文被接收后公开该基准、评分数据和代码。

---

## 715. Lossless but Meaningless: A Diagnostic for Latent Communication in Multi-Agent LLMs

**arXiv ID:** 2612.28783 | [PDF](https://arxiv.org/pdf/2612.28783v1)

**作者:** Qinglin Zeng `[一作]` (Sun Yat-sen University), Keze Wang `[通讯]` (Sun Yat-sen University)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Chain-of-Thought` `Text` `Benchmark`

本文考察大语言模型智能体之间的潜在通信——即交换连续信号（如KV缓存、隐状态、嵌入或融合缓存）而非文本——在配置匹配的条件下是否真能比基于文本的多智能体系统和单一智能体取得更高准确率，这一研究挑战了"无损传输连续状态应能摆脱语言的信息瓶颈"这一直觉。作者提出了一个可复用的诊断工具，称为潜在通道效用（Latent Channel Utility, LCU），它通过三种探针（因果消融、可解码性与注意力利用）在"V-可用信息"的视角下进行评估，其理论基础是香农无损性并不意味着可用信息。在四种通道类型、两个模型系列和七项任务上，LCU揭示出两种截然不同的情形：免训练的潜在通道完全无效，因为消融或打乱它们对准确率毫无影响，其内容解码后是与问题无关的占位符，接收方几乎不会关注它们，从而实际上将潜在协作退化为一个昂贵的单一智能体。唯一携带可解码信息的通道类型是经过训练的通道，但即便是这种通道也很脆弱——在同一模型配对中，其效应跨任务会翻转符号，它从未超过单独使用更强模型的效果，而一旦为基线提供思维链，其表面收益便消失殆尽。一条统一的预测规律解释了这两种情形：只有当通道经过训练以在接收方的表征空间中可解码，且提供方提供了接收方所缺乏的信息时，潜在通信才有作用，这表明激活值的无损传输并不等同于意义的传输。

---

## 716. MosaicPFN: Behavioral Operator Tables for Agent World Modeling

**arXiv ID:** 2612.28765 | [PDF](https://arxiv.org/pdf/2612.28765v1)

**作者:** Hongjun Xu `[一作]` (Hong Kong Baptist University), Jiaxin Bai `[通讯]` (Hong Kong Baptist University)

**关键词:** `Artificial Intelligence` `Meta Learning` `Representation Learning` `Transformer` `World Model` `Sequential` `Tabular` `Benchmark` `Physics Related`

本文研究了为交互式智能体构建环境模型所面临的挑战，即预测动作如何改变一个部分可观测的世界、推断每个对象所遵循的规则，并将这些规则复用到新的布局中。作者提出了 MosaicPFN（面向机制的系统分析与上下文内组合），这是一种在先验数据上拟合的网络，在由相互作用对象构成的合成系统上进行预训练。其核心机制在于：当状态、输入和输出均为有限时，每个对象的局部规则可以表示为一张以该对象的当前状态和输入为索引的行为算子表；于是规则推断就归结为从部分轨迹中预测该表的缺失行。在单次前向传播中，这个冻结的网络同时预测缺失的观测值和表行，并推断出哪些对象彼此影响以及每个对象遵循哪张表。在16个前向基准测试单元中，MosaicPFN-M 显著优于外部基线，平均负对数似然为0.3749，而最强的外部学习基线为1.0070。在四个领域的迁移测试中，用从另一种布局推断出的表来填充指定的空白，在所有测试领域中都能改善 MosaicPFN-M 对目标对象的预测，其中相对于不匹配来源的提升在 Aliased Physics 和 Synthetic Autumn 两个领域中最为显著。

---

## 717. The Commercial Future of Large Language Models: Revenue Diversification through Advertising-Based Monetization

**arXiv ID:** 2612.28760 | [PDF](https://arxiv.org/pdf/2612.28760v1)

**作者:** Grzegorz Chodak `[一作]` (Wrocław University of Science and Technology), Przemysław Kazienko `[通讯]` (Wrocław University of Science and Technology)

**关键词:** `Artificial Intelligence` `Optimization` `Transformer` `Large Language Model` `Text` `Finance Related`

大型语言模型（LLMs）的迅速普及引发了人们对人工智能赋能服务经济可持续性的担忧，促使人们思考：在竞争日益激烈、部署成本居高不下的背景下，服务提供商应如何制定既能创造可持续收入、又能维持用户参与度的变现策略。本研究从收入管理的视角考察LLM生态系统中的广告变现模式，作出三方面贡献：其一，构建了一个包含十二种收入模型、归入五大类别的分类体系；其二，考察了广告作为多元化变现组合中补充性收入来源的战略作用；其三，引入基于智能体的仿真模型，以评估广告型策略与混合型策略的经济后果。仿真结果表明，广告可以成为LLM提供商的重要收入来源，但其成效在很大程度上取决于客户留存；激进的广告投放或许能提升短期收入，但过度广告会增加用户流失并削弱长期盈利能力。将广告与订阅制访问相结合的混合策略，通过在变现强度与用户留存之间取得平衡，可能实现更优的长期表现；敏感性分析显示，各类变现策略的相对吸引力取决于用户对广告的反应及由此产生的流失动态。本研究通过识别广告变现模式的机会与局限，为人工智能驱动服务的收入管理文献作出贡献，并为LLM提供商设计可持续且多元化的收入策略提供了管理启示。

---

## 718. FlowShard: Breaking Serialization Bottlenecks in GPU Graph-Based Search

**arXiv ID:** 2612.28755 | [PDF](https://arxiv.org/pdf/2612.28755v1)

**作者:** Kejing Lu `[一作]`, Jianbin Qin `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Retrieval` `Computational Efficiency` `Optimization` `Graph`

基于GPU的图近似最近邻搜索（ANNS）在邻居扩展和距离计算方面蕴含丰富的并行性，但其单查询搜索循环因有状态的候选管理而产生串行化瓶颈：生成的候选必须申请查询局部的已访问状态，而有希望的候选则必须更新控制后续扩展的有序前沿（frontier）。这些瓶颈无法仅靠传统的以距离为中心的GPU并行化来解决。为此，作者提出了FlowShard，一种CTA局部的warp分片候选流架构，它在已访问状态申请之前施加流控制，并将存活的搜索工作分布到由warp分片和线程通道（lane）拥有的独立状态路径上。FlowShard在单个查询CTA内执行warp并行流控制测试、均衡的精确距离评估以及分片局部的前沿维护，利用活跃窗口与延迟窗口将单一集中式有序前沿分解为多条短小的、分阶段的插入路径。在RTX PRO 6000上针对八个数据集的评估表明，在0.98召回率下，FlowShard相比CAGRA与Jasper中较优者最高实现6.6倍加速；在FlowShard与基线均能达到该召回率的数据集上，k=10和k=100时均取得2.7倍的几何平均加速；在A100上，k=100高召回率场景下报告了2.5倍的几何平均加速。

---

## 719. Optimal continual learning, revisited: a machine-checked audit of Optimal Continual Learning has Perfect Memory and is NP-hard, and what it means in practice

**arXiv ID:** 2612.28835 | [PDF](https://arxiv.org/pdf/2612.28835v1)

**作者:** Jeremias Knoblauch `[一作]`, Tom Diethe `[通讯]`

**关键词:** `Machine Learning` `Optimization` `Sequential`

本文基于 Lean 4 与 Mathlib，对作者发表于 ICML 2020 的关于最优持续学习（optimal continual learning）的论文中的定义与结果进行了机器检验形式化。形式化过程表明，在该论文的"定义 5"之下，最优持续学习算法存在当且仅当各任务的解集具有有限交性质，这使得原文的难度结果（引理 2、定理 1、推论 1、示例 1）变得空洞或平凡。此外，关于内存的结果（定理 2、推论 2）被证明是错误的，作者给出了一个反例，其中最优算法确实存在。在对定义进行一种自然的修正——称为"弱最优性"——之后，作者证明对于一类具有表达力的任务（布尔子句），计算难度与内存下界的结论均成立：每个弱最优算法都能判定 SAT 问题，且每个此类算法都需要 2n − O(n) 比特的状态。然而，对于区间等具有结构性的任务类，这两个结论均不成立。其实践启示是：最优持续学习的计算难度继承自离线多任务问题，而序贯学习的真正代价在于内存，且所需内存量取决于可行集族的结构性，而非任务的数量。

---

## 720. The Evolution of Foundation Models for Power Systems: From Cross-Domain Foundation Models to Grid-Native Intelligence

**arXiv ID:** 2612.28845 | [PDF](https://arxiv.org/pdf/2612.28845v1)

**作者:** Saleh Sadeghi Gougheri `[一作]` (University of Central Florida), Wei Sun `[通讯]` (University of Central Florida)

**关键词:** `Machine Learning` `Representation Learning` `Optimization` `Anomaly Detection` `Transformer` `Graph Neural Network` `Large Language Model` `Supervised Fine-Tuning` `Time Series` `Multimodality` `Graph` `Text` `Review/Survey Paper`

本综述回顾了电力系统基础模型（FMs）的发展演进，梳理了其从跨领域学习走向电网原生智能的历程。文章首先确立了现代基础模型的技术基础，涵盖输入表示、嵌入、骨干架构、预训练、微调以及推理时自适应，随后将电力与能源领域的研究归纳为五类：通用语言与多模态基础模型、通用时间序列基础模型、能源领域基础模型、电网基础模型以及基础模型赋能的系统。基于183篇参考文献（其中68篇为电力与能源系统领域的基础模型相关研究），作者从架构、数据表示、训练策略、能力和局限性等方面对所综述的模型进行了分析，并提出了一个结构化的证据分级框架，用以评估模型的可迁移性、泛化能力与运行验证情况。研究结果表明，预测和稳态网络分析是目前发展最为充分的应用方向，而实时控制、以逆变器主导的动态过程、继电保护、故障恢复、规划以及信息-物理一体化推理等方面仍缺乏充分探索，跨任务泛化、物理可行性和运行验证依然是突出挑战。综述最后提出了一个评估框架，并给出了面向多模态、拓扑感知、物理可解释且可信的电网原生智能的研究路线图。

---

## 721. Submission patterns of mathematics at the arXiv in the age of AI

**arXiv ID:** 2612.28829 | [PDF](https://arxiv.org/pdf/2612.28829v1)

**作者:** Isabel Beckenbach `[一作]`, Olaf Teschke `[通讯]`

**关键词:** `Digital Libraries` `Data-Centric Learning` `Text`

本研究考察了2026年人工智能工具的使用如何改变了arXiv上的数学论文投稿，通过分析arXiv投稿的元数据与全文，并结合zbMATH Open的额外作者数据，探究在人工智能与数学研究交叉领域中数学投稿模式的变化趋势。

---

## 722. SkillZip Pro Max: Bridging the Last Gap from Skill Compression to Real Billing Cost Savings for Self-Evolving Agents

**arXiv ID:** 2612.28833 | [PDF](https://arxiv.org/pdf/2612.28833v1)

**作者:** Xiaofan Bai `[一作]` (Alibaba Group), Yuhong Li `[通讯]` (Alibaba Group)

**关键词:** `Artificial Intelligence` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

自进化智能体会将经验教训与例外情况积累为可复用的技能，此前已有工作提出 SkillZip 以压缩技能内部的重复指令，并提出 SkillZip Pro 将压缩扩展到渐进式加载的文件包，同时保留加载路径与公共入口。本文所针对的关键问题是：更少的词元并不必然转化为更低的实际计费成本，因为编译器还必须保留可供推理缓存复用的输入结构。SkillZip Pro MAX 在 SkillZip Pro 的基础上，将缓存复用纳入压缩与文件组织决策：对于每一个能够满足技能需求的候选方案，它对完整请求进行词元化，并计算构建文件及处理其输入的总成本，对缓存词元与非缓存词元按不同费率计价。此外，各私有分支共享的指令会被上移到公共前缀，使使用不同分支的请求能够复用缓存计算；而当技能通过持续压缩不断演化时，更新会被立即应用，但只有当未来请求上的预期节省同时超过重新压缩成本以及重新处理此前已缓存词元所带来的额外成本时，才会触发重新压缩。

---

## 723. Statistical constraints, probabilistic repairs and non worst-case approximations

**arXiv ID:** 2612.28825 | [PDF](https://arxiv.org/pdf/2612.28825v1)

**作者:** Richard Lassaigne `[一作]` (Universite Paris Cite), Michel de Rougemont `[通讯]` (Universite Paris II)

**关键词:** `Databases` `Optimization` `Computational Efficiency` `Tabular`

本文研究以带函数依赖的关系结构建模的数据仓库，并引入统计约束，要求OLAP查询所定义的分布接近某个固定分布。当辅助表中存在键错误时，这些约束会在修复（repair）上诱导出一个概率空间，其中每个修复的概率服从吉布斯分布，其取决于在该修复上计算的统计查询与固定目标分布之间的L1距离。作者研究了在最坏情况下难以近似的计数查询如何在这一诱导分布下以期望意义被近似。他们首先考察了基于霍夫丁不等式的最坏情况近似方法，并讨论了在不存在统计约束且涉及多个辅助表时这些方法的局限性。随后他们证明，在任意统计约束下，修复上的诱导概率分布是非均匀的，与键错误相关联的权重刻画了这些错误对某一计数查询的影响程度。当这些权重服从幂律（该幂律推广了图上的幂律度分布）或满足更弱的"权重递减律"时，计数查询可以通过区间之并来在期望意义下被近似，从而避免了对错误数量的指数依赖。

---

## 724. Overcoming Replay in Online Continual Self-Supervised Learning via Multi-Patch Representations

**arXiv ID:** 2612.28898 | [PDF](https://arxiv.org/pdf/2612.28898v1)

**作者:** Giacomo Cignoni `[一作]` (University of Pisa), Antonio Carta `[通讯]` (University of Pisa)

**关键词:** `Machine Learning` `Representation Learning` `Computational Efficiency` `Contrastive Learning` `Image`

本文研究在线持续学习所面临的挑战：模型必须在非平稳数据流上以单次遍历的方式学习，且每一步仅有少量样本，并特别针对隐私法规禁止使用回放缓冲区的情形。作者提出了 Continual MultiPatches（CMP），这是一种可插入现有自监督学习策略的插件，它从单个样本生成多个图像块并将其投影到共享的特征空间中，促使来自同一个样本的各个图像块相互靠近，同时避免特征坍缩为单一一点。据报告，这种对多图像块关系的约束能够改善收敛效果，并相较于传统自监督学习损失函数产生更为鲁棒的潜在表示空间。在在线持续学习基准上、在各方法采用相同受限预算的条件下进行的广泛评估表明，CMP 的表现优于基于回放的方法以及其他基于自监督学习的策略，从而对"回放是在线持续学习首选方案"这一主流假设提出了挑战。

---

## 725. The Idealization Spiral: How Moving the Goalposts for AI 'Intelligence' Inflates Our Picture of the Human Mind

**arXiv ID:** 2612.28891 | [PDF](https://arxiv.org/pdf/2612.28891v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Review/Survey Paper`

本文提出了一个"泰斯勒定理推论"，用以解释一个众所周知的现象：当机器完成了某些曾被视为智能标志的任务后，这些任务便被重新归类为单纯的计算而非真正的认知。作者认为，这种标准的不断推移导致了人们对人类认知概念化方式产生相应的扭曲：随着人工智能的门槛被不断提高，许多人将人类的心理加工过程理想化为比实证证据所支持的更加整合、更加通用、更加一致且更加自主。作者基于心理学和神经科学的数据指出，将这种被夸大了的人类认知模型作为评估人工系统的基准会扭曲比较结果。本文提出了一个问题：此类比较背后所隐含的人类心理加工模型究竟是单因素的还是多因素的？并提出短期记忆效应可能解释了所观察到的偏差。作者最后在结论中提出了一个多因素智能模型，作为评估人类认知和人工认知更为扎实的框架。

---

## 726. EnergyGradMem: Learning an Energy Function for Test-Time Memory Writing

**arXiv ID:** 2612.28909 | [PDF](https://arxiv.org/pdf/2612.28909v1)

**作者:** Matvey Kairov `[一作]` (AXXX), Yuri Kuratov `[通讯]` (AXXX)

**关键词:** `Computation and Language` `Compression` `Optimization` `Computational Efficiency` `Retrieval` `Transformer` `Large Language Model` `Text`

本文研究如何将上下文压缩为紧凑的记忆状态，使语言模型在无需保留或重新处理原始上下文的情况下回答后续查询。已有方法GradMem通过在测试时优化一个先验设定的固定上下文重建目标来构建此类记忆；而本文提出的EnergyGradMem则从下游监督信号中学习一个与查询无关的能量函数，并在推理阶段仅更新记忆状态、保持模型参数固定，从而最小化该能量，使后续预测仅依赖记忆状态与查询本身。在多查询联想回忆任务上，这种基于学习能量的写入方式在键值对数量不超过32时，能够达到与基于重建的方法几乎完美的词元准确率；但当键值对数量增至64时，固定步数的训练方案所获得的回忆效果可靠性下降。作者通过对记忆状态上的能量地形和下游损失地形进行分析，考察能量下降何时能够改善检索效果，发现对训练过程中的WRITE步数和学习率进行采样可获得更平滑的能量地形，并使能量梯度与下游损失梯度之间的一致性更强。在64对键值的设置下，该采样策略相比标准固定步数方案提升了检索效果，而在测试时增加额外的能量最小化步数可带来进一步提升。

---

## 727. Accuracy within a Millisecond: Hybrid Memory-Based and Neural Next-Token Prediction on One CPU Core

**arXiv ID:** 2612.28930 | [PDF](https://arxiv.org/pdf/2612.28930v1)

**作者:** Antal van den Bosch `[一作]` `[通讯]` (Utrecht University), Antal van den Bosch (Utrecht University)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Retrieval-Augmented Generation` `Text` `Sequential`

本研究考察了在单核CPU上每个词元最多一毫秒的约束下，下一词元预测器能达到怎样的准确率，提出了一种将两种记忆结构与一个极小神经网络相结合的混合架构。第一种记忆是基于前四个词元的决策树，第二种则在一个冻结的1400万参数Transformer的8370万个隐状态上进行最近邻检索，每个隐状态都与其后续词元一同存储；该Transformer的输出层仅作用于由记忆结构提出的几十个候选词元。在单核上进行端到端计时时，该混合架构在0.76毫秒、每词元48毫焦的开销下达到0.333的准确率，优于将该Transformer作为普通语言模型运行（0.251，1.19毫秒、74毫焦）以及优于其五倍规模的模型（0.295，7.8毫秒）。若用一个训练过的筛选模型来限制较大Transformer的输出层，速度更快，仅需0.42毫秒，但准确率无法超过普通模型（0.247）。当放宽毫秒级约束时，基于更大编码器的混合架构在1.6毫秒时达到0.351，在4.5毫秒时达到0.366，二者均比其单独的编码器更准确、更快且能耗更低。随着记忆中存储文本量的增加，准确率稳步提升，而每词元耗时保持平稳；不过作者指出，这些收益并未延续到语法知识或文本推理的基准测试中，在这些任务上混合架构仅与其底层编码器持平。

---

## 728. An Empirical Case Study of Human-AI Workflow in Mathematics Lecture Preparation

**arXiv ID:** 2612.28889 | [PDF](https://arxiv.org/pdf/2612.28889v1)

**作者:** Dimitrios Chiotis `[一作]`, Matina Trachana `[通讯]`

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Large Language Model` `Prompt Engineering` `Text`

本文研究了一种由手写数学笔记生成LaTeX Beamer讲义演示文稿的人机协作工作流程，并通过一个涵盖六讲、共计18小时教学内容的回溯性案例研究加以考察。该方法对比了初始源文件与最终源文件，并以保存下来的讲师与生成式人工智能的对话日志作为支撑，将记录在案的干预划分为四类：数学类、教学法类、视觉类和技术类。分析共识别出174项独特干预，对应220次存在重叠的类别归属，其中教学法类、视觉类和数学类干预出现的频率相近，而技术性调整相对较少。值得注意的是，在46项被赋予两个类别的干预中，有45项同时兼具数学与教学法双重目的，这表明讲师在修订过程中，内容的准确性与教学的有效性是相互交织的。相关对话体现出迭代式提示与讲师审阅的过程，本研究据此提出了一套用于分类修订行为的四类别分类体系，并给出了一个供讲师审阅生成式人工智能所生成演示文稿的框架，最终阐明了讲师在使内容适应教学需要过程中所发挥的作用，同时强调其对最终材料承担责任。

---

## 729. Teaching Artificial Intelligence through Physical Robot Path Planning without Prior ROS Knowledge

**arXiv ID:** 2612.28887 | [PDF](https://arxiv.org/pdf/2612.28887v1)

**作者:** Fabricio Jailson Barth `[一作]` (Insper), Rafael Corsi Ferrão `[通讯]` (Insper)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization`

本文探讨了在本科人工智能课程中通过实体机器人教授搜索算法所面临的挑战：引入机器人中间件（如ROS 2）可能会使学生将注意力从人工智能概念转移到软件集成上。作者提出并评估了一项路径规划实践活动，学生通过单一的Python接口实现基于A*的路径规划器，该接口与由授课教师维护的ROS 2基础设施相集成，从而使学生能够在无需直接操作ROS 2的情况下，接触真实的机器人导航挑战，包括部分可观测性、障碍物间隙通过、重规划以及轨迹平滑等问题。该活动在一所院校的一次课程开课中实施，通过问卷调查收集了学生对学习体验、工作量与教学价值的主观评价，共有40名学生中的26人（65%）完成填写。受访者普遍认为，该方法使他们能够专注于人工智能核心概念，同时仍可应对实体机器人系统的重要约束条件，这表明对机器人中间件层进行抽象封装，既能保留机器人动手实验的教学价值，又可避免因集成复杂性而使学生不堪重负。

---

## 730. User Satisfaction Prediction in the Era of AI-Generated Summaries at NAVER

**arXiv ID:** 2612.28886 | [PDF](https://arxiv.org/pdf/2612.28886v1)

**作者:** Jina Lee `[一作]` (Waseda University), Tetsuya Sakai `[通讯]` (Waseda University)

**关键词:** `Information Retrieval` `Classification` `Recommendation System` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Sequential` `Tabular`

本文探讨了搜索场景下用户满意度预测所面临的挑战：当NAVER的AI Briefing等AI生成式摘要使用户无需点击自然搜索结果即可获得答案时，传统的基于点击的满意度度量方式便不再可靠。作者开展了一项用户研究，参与者借助一款Whale浏览器扩展记录了1,523次搜索会话，该扩展在记录各类用户行为的同时，由用户以5级量表标注满意度标签。随后，作者构建了一个大语言模型评审器（LLM judge），该评审器仅接收每次会话的行为记录，而不使用任何显式的用户输入，结果显示其与参与者给出的黄金满意度标签的一致性达到Quadratic Weighted Kappa 0.484，且在三种不同任务类型上均观察到相近的一致性水平。研究还表明，满意度与滚动深度以及AI Briefing的使用密切相关：在搜索结果页面向下滚动更深的会话往往获得较低的满意度评分，而使用过AI Briefing的会话则往往获得较高的评分。作者提出了一个基于大语言模型的框架，仅利用搜索日志中的行为与内容即可大规模预测用户满意度，并认为此类预测有助于平台识别搜索者遇到困难之处及其痛点所在。

---

## 731. Operationalizing a Geospatial Foundation Model: Principles, Framework, Readiness Profile, Failure Modes, and Future Directions

**arXiv ID:** 2612.28957 | [PDF](https://arxiv.org/pdf/2612.28957v1)

**作者:** Rajat Shinde `[一作]` (Earth System Science Center, University of Alabama in Huntsville), Rahul Ramachandran `[通讯]` (NASA Marshall Space Flight Center)

**关键词:** `Machine Learning` `Classification` `Segmentation` `Anomaly Detection` `Data-Centric Learning` `Safty and Privacy` `Transformer` `Vision Language Model` `Image` `Time Series` `Benchmark` `Agriculture Related`

地理空间基础模型（GeoFMs）正日益进入业务化对地观测流水线，用于灾害响应、农业监测和环境核算等应用，但已部署流水线在规模化条件下何时能够表现出可预测的行为，仍缺乏清晰的刻画。作者认为，已部署GeoFM的业务行为主要由其周边系统所塑造——包括预处理协议、参考产品、将分块推理结果整合为最终地理空间产品的后处理步骤、服务基础设施以及治理接口——而非由基础模型本身孤立决定，并指出目前尚无任何评估实践系统性地考察这一"脚手架"。为填补这一空白，本文作出三项方法学贡献：一是提出一个系统框架，将已部署的GeoFM流水线分解为三大支柱（数据、模型、部署）外加一个治理层，并识别出八个业务就绪度维度（P1–P8）；二是提出"业务就绪度画像"（Operational Readiness profile），将该框架转化为可测量的向量，每个维度包含结构分量与量级分量，可对任意已部署流水线进行计算；三是将该画像应用于基于NASA-IBM Prithvi-EO 2.0 GeoFM构建的流水线，覆盖火烧迹地检测、洪水淹没制图和作物分类三项任务。评估涵盖17个业务化案例事件以及约250次受控的红队推理，并与独立参考数据进行验证；测量结果识别出那些在各支柱交界处反复出现、且通常无法仅通过模型层面评估暴露出来的失效模式。尽管以Prithvi-EO 2.0作为试验平台，作者强调该就绪度画像本身与模型无关，随着此类模型进入生产应用，它为评估业务可信度提供了一个可迁移的基础。

---

## 732. Hallucination Detection in Diffusion Language Models via Sparse Token Informativeness

**arXiv ID:** 2612.28946 | [PDF](https://arxiv.org/pdf/2612.28946v1)

**作者:** Jimmy Z. Di `[一作]` (University of Wisconsin--Madison), Sharon Li `[通讯]` (University of Wisconsin--Madison)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Large Language Model` `Diffusion model` `Text` `Benchmark`

本工作研究了扩散型大语言模型（DLM）中幻觉检测这一尚未被充分探索的问题。现有的DLM专用检测器通常依赖在选定子轨迹上训练的有监督模型，或依赖结构化的词元交互建模，从而带来额外的训练开销与轨迹建模开销。作者首先在LLaDA中识别出一种"早期事实承诺"现象，观察到事实性回答往往比幻觉回答更早地揭示出界定答案的信息，这表明与事实性相关的证据集中于特定的承诺事件，而非均匀分布于整个去噪轨迹之中。为捕捉这一结构，作者将每个中间状态分解为掩码区域与已生成区域，并追踪模型在未解析内容上的预测不确定性，进而提出两项指标：晚期掩码熵（LME），用于概括生成接近结束阶段掩码区域的不确定性；以及词元信息量（TI），用于自适应地识别那些对剩余掩码词元的不确定性重塑作用最强的稀疏承诺事件。在三种DLM、四个问答基准以及多种解码设置下，该方法仅需单次生成即可实现具有竞争力的幻觉检测效果，无需辅助训练的检测器，也无需对完整去噪轨迹进行建模。

---

## 733. DiffContext: Learning Adaptive Budgets for Risk-Controlled Context Compression

**arXiv ID:** 2612.28907 | [PDF](https://arxiv.org/pdf/2612.28907v1)

**作者:** Yixiang Tang `[一作]` (University of Macau), Pengyang Wang `[通讯]` (University of Macau)

**关键词:** `Artificial Intelligence` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

语言模型推理中固定的上下文压缩预算可能会针对某些输入丢弃关键证据，而对另一些输入则保留冗余段落，这促使人们寻求自适应方法。本文提出了差异化上下文压缩方法（DiffContext），它是一种控制器，能够在保持压缩器和任务模型冻结不变的前提下，为每个输入选择合适的压缩预算。其中，"损害"被定义为相对于全上下文推理而言，任务效用下降超过指定容忍度的情形。DiffContext 利用离线任务反馈来估计各个候选预算下的损害与词元成本，构建候选策略，并在独立的校准数据上按固定顺序对其进行检验，若均不通过则回退至全上下文。当校准输入以独立同分布方式从部署分布中采样时，该过程可对总体损害率给出有限样本保证；而在部署阶段，每个输入至多需要一次压缩器调用和一次任务模型调用。在涵盖三个数据集和五种压缩器的十二种配置下，在原始预算网格上，任务模型的平均词元节省率从认证固定预算下的 3.61% 提升至 DiffContext 在相同 10% 损害率限制下的 12.14%。

---

## 734. SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads

**arXiv ID:** 2612.28884 | [PDF](https://arxiv.org/pdf/2612.28884v1)

**作者:** Zhenyu Zhang `[一作]` (Arizona State University), Zhichao Cao `[通讯]` (Arizona State University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Large Language Model` `Text`

本工作研究大语言模型系统中的分词（tokenization）难题：必须将 UTF-8 文本以逐位精确（bit-for-bit exact）的方式映射为 token ID，同时保持语料级别的吞吐量并能快速编码兆字节级的提示词。作者指出，现有方案均存在不足：基于 CPU 的快速分词器会占满主机内存通道、维持无上限的每工作进程缓存，并在处理兆字节级提示词时产生毫秒级延迟；而此前的 GPU 分词器要么改变了正则切分方式（从而产生错误的 ID），要么由于缓存命中时的 warp 同步执行以及未命中时的循环处理，速度反而慢于 CPU。为此，他们提出了 SieveTok——一个无状态、逐位精确的 GPU 分词器，可同时服务于大批量批处理请求和低延迟在线请求。该方法利用了两个关键观察：一是超过 90% 的正则切分片段本身已是词表中的单个 token，只需一次查表即可解析；二是跳过合并（merge）操作后，GPU 分词速度可达 PCIe 数据供给速度的三倍，从而留出三分之二的流式多处理器（SM）用于在线请求。SieveTok 采用位并行正则掩码进行切分、单次离线验证的 L2 查表以处理命中、按批次对未命中项去重并按长度分组进行 warp 合并，并将空闲 SM 收割为相互隔离的请求通道，在 SM、工作队列和拷贝引擎之间进行划分。该系统在六种 BPE 系列上均与纯文本参考实现逐位一致，在现代 GPU 上实现超过 100 GB/s 的内核吞吐量（在七款 GPU 上比此前精确的 GPU 内核快 13.5–19.5 倍），对最长 1 MiB 的提示词实现亚毫秒级中位延迟。在八卡 GPU 服务器配置下，SieveTok 达到 195–326 GB/s（每秒 420 亿–710 亿 token）的主机到主机吞吐量，相当于 128 核 CPU 节点性能的 8.1–13.5 倍；同时，单块 GPU 上的隔离请求通道在伴随全速批处理流的情况下，仍能以亚毫秒级 p99 延迟服务约每秒 40,000 个 4 KiB 请求。

---

## 735. Project Alicization Technical Report: Building ALICE, a Modular Full-Duplex AI Companion with Long-Term Memory and Expressive Speech

**arXiv ID:** 2612.28911 | [PDF](https://arxiv.org/pdf/2612.28911v1)

**作者:** Project Alicization Team `[一作]`, Xiaolong Lin `[通讯]`

**关键词:** `Sound` `Computational Efficiency` `AI Code Assistant` `Large Language Model` `Agentic AI` `Audio` `Text` `Multimodality` `Benchmark`

全双工语音智能体既要处理亚秒级的打断，又要完成耗时数秒的推理与工具调用，Project Alicization 通过推出模块化语音运行时 ALICE 来解决这一问题：它以推测方式预先起草语音输出，在用户让出话权之前暂缓对外部执行写操作，并通过 Agent Client Protocol 将较长任务委派给 Claude Code 或 Codex。在 Full-Duplex-Bench（FDB v1–v3）上，ALICE-Live 在打断响应（90.5%）、含不流畅输入的工具调用 pass@1（72.0%）以及实时对话（4.212/5，由 Gemini-2.5-Flash 评判）三项指标上取得了已报告的最高分数，在已应答轮次上的首段音频延迟 p50 为 0.589 秒；启用思考模式后，其在 Big-Bench Audio 上得分为 96.4%。在一次提交试用中将 DeepSeek API 作为替代后，其在全部 278 项 τ-Voice v1 任务上的跨领域平均得分为 83.4%；而增加 Qwen3-Omni-30B-A3B-Instruct 分支的离线配置（ALICE-Omni）在 MMAU、MMAR 和 MMSU 上平均为 74.3%，并在 AudioMC 上达到 52.2%。ALICE Memory Fast 组件可在 CPU 上运行、零在线 LLM 调用，p50 延迟为 26.5 毫秒，搭配 GPT-4o-mini 在 LoCoMo10 上达到 77.08%，搭配 GPT-4.1-mini 达到 81.23%；在实时测试中，ALICE 通过了全部 40 个主动交互用例，而对照消融配置仅为 45.0%。ALICE 的 TTS 系统将三语种 emotion2vec+ 准确率从 5.0–17.9% 提升至 68.1–82.1%，并使中文和英文 CV3-Eval Omni 的情感准确率分别提升 12.7 和 8.7 个百分点，同时无标签语音克隆的相似度与原版差距保持在 0.005 以内。该运行时以 Apache-2.0 许可在 GitHub 上发布，非商业用途的语音权重可在 Hugging Face 上获取。

---

## 736. Alphabet-Efficient Subspace Design Codes via Dimension-Free Adaptive Sampling

**arXiv ID:** 2612.28872 | [PDF](https://arxiv.org/pdf/2612.28872v1)

**作者:** Kuan Cheng `[一作]` (Peking University), Jiaqing Zhu `[通讯]` (Peking University)

**关键词:** `Information Theory`

本文研究如何构造具有字母表高效参数的显式子空间设计码。一个 $\mathbb{F}_q$-加性码 $C \subseteq (\mathbb{F}_q^m)^n$ 称为 $(\tau, r)$-子空间设计码，是指对 $C$ 中每个维数至多为 $r$ 的子空间 $A \leq C$，$A$ 中在某个一致随机坐标上取零值的码字所构成的子空间，其维数的期望至多为 $\tau \dim A$。对任意素数幂 $q$、整数 $r \geq 1$ 以及满足 $R + \varepsilon < 1$ 的 $R, \varepsilon > 0$，作者构造了显式的 $(R+\varepsilon, r)$-子空间设计码，其速率至少为 $R$，块长可任意大，而字母表维数为 $m = O(r/\varepsilon^3)$，其中隐含常数为绝对常数。这回答了 Goyal、Guruswami 与 Hsieh（FOCS 2026）提出的问题，他们此前的构造需要 $m = q^{r^2}\operatorname{poly}(r, 1/\varepsilon)$；在 $q, R, \varepsilon$ 固定的情形下，新结果将字母表大小从关于 $r$ 的双指数降至单指数，与随机码基准 $m = O(r/\varepsilon)$ 相比，在字母表维数上仅相差一个 $O(\varepsilon^{-2})$ 的因子。该构造依赖于对 Alon-Edmonds-Luby（AEL）框架的一次应用，配合 Tanner 外码与双正则二部图，其关键技术要素是一个与维数无关的自适应采样引理，用于控制子空间与在观察到全部样本之后才选出的检验子空间之间的平均归一化交集，且该引理不依赖于环境维数或域的大小。通过反转 AEL 分析中采样的方向，并将 Tanner 码的局部检验与内层编码器相耦合，作者得到了 $O(\varepsilon^{-2})$ 的右度，从而得到所声称的字母表维数。

---

## 737. Chao Phraya ASR: Open Thai and Isan Speech Recognition from Public Data

**arXiv ID:** 2612.28904 | [PDF](https://arxiv.org/pdf/2612.28904v1)

**作者:** Phurinat Polasa `[一作]`, Saksorn Ruangtanusak `[通讯]`

**关键词:** `Computation and Language` `Recognition` `Data-Centric Learning` `Computational Efficiency` `Transformer` `Supervised Fine-Tuning` `Audio` `Benchmark`

本文提出了 Chao Phraya ASR，一个拥有 6.18 亿参数的泰语语音识别器，其做法是在开源泰语转导器模型 Pathumma ASR RNNT 0.6B 的基础上，用 15,074 小时的公开语音数据进行微调，其中大部分数据缺乏人工转写。作者描述了一套数据筛选流程：当网络来源标签或机器生成标签与教师模型一致时予以保留，当两个教师模型一致时则用其替换原标签；同时对少数高频口语词的正字法进行了统一；并发布了在初始模型与微调模型之间进行插值的权重，插值系数在开发集上选取。采用贪心解码时，该模型在六个公开泰语测试集上取得 12.80% 的加权字错误率，而初始模型为 14.55%，在相同评分方式下使用束搜索的 VISAI OpenSpeech 为 13.47%；改进主要来自会议语音和依善方言，其中字错误率从 7.44% 降至 4.83%（需注意依善测试集说话人也出现在训练划分中，且若按训练标签所用的标准泰语正字法评分则为 2.33%）。类消融实验的比较表明：仅使用人工标注录音（2,354 小时，其中 885 小时为泰语）就已将加权字错误率降至 13.03%，机器标注数据主要有助于在线视频场景，而统一口语正字法对加权字错误率没有可测量的影响；完整流程的第二次运行结果为 12.82%。微调在 H200 GPU 上仅需 16 GPU 小时，而此前一个从不含泰语的多语言检查点出发训练的模型约需 130 GPU 小时并达到 13.93%。在泰语 ASR 排行榜上，该模型在 62 个系统中排名第 11，在开源系统中排名第 3，不过远场会议场景仍然困难，字错误率为 44.11%，另有一个面向 CPU 的 1.1 亿参数版本达到 14.77%。作者还记录了他们对测试集重叠情况的排查，以及在开发过程中已知的测试结果。

---

## 738. Omni-PsyBench: Benchmarking Counseling Competence of Text and Speech Language Models over Multi-Session Counseling

**arXiv ID:** 2612.28948 | [PDF](https://arxiv.org/pdf/2612.28948v1)

**作者:** Shihao Xu `[一作]` (Lyncia Lab), Minghao Wang `[通讯]` (Lyncia Lab)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Audio` `Multimodality` `Sequential` `Benchmark`

尽管大语言模型在心理健康支持领域的应用日益广泛，现有基准测试往往聚焦于单次对话、静态重构或纯文本交互，未能评估整个治疗疗程中的治疗连续性。为填补这一空白，作者提出了Omni-PsyBench——一个中文基准测试，用于在模拟的多轮次认知行为疗法（CBT）场景中评估文本与语音语言模型。该基准模拟了一位基于多样化画像的来访者，其在跨会话过程中保持持久记忆以及情感与认知状态的动态演变，并采用多维评估框架，将临床量表与目标导向指标、来访者状态指标和安全指标相结合，通过专家校准加以完善，并在多个自动化评审模型上进行检验。在对22个文本模型和11个语音系统的评估中，作者报告称：前沿模型在共情方面评分较高，但在CBT技能方面评分相对较低；原生交互式语音系统仍落后于级联式文本转语音流水线，表明端到端语音心理咨询仍有较大提升空间。Omni-PsyBench作为一个规范的测试平台发布，用于纵向、多模态AI咨询系统，融合了有状态的多轮次模拟、阶段感知的临床评估以及文本与语音基准测试。

---

## 739. Bilge-9B on a Single Laptop: A Local Evaluation of a Turkish Base Language Model against Gemma-2-9b and Qwen3-8B

**arXiv ID:** 2612.28947 | [PDF](https://arxiv.org/pdf/2612.28947v1)

**作者:** İslim Öcalan `[一作]` (Fırat University), Sercan Karakaş `[通讯]` (University of Chicago)

**关键词:** `Computation and Language` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

本研究对 Bilge-9B-Base 进行了本地评测。该模型是由 TÜBİTAK BİLGEM 于 2026 年 12 月发布的一个开放权重的土耳其语基础语言模型，其开发者未在模型卡上公布产生相应基准分数的评测协议。作者在一台配备 64 GB 统一内存的笔记本电脑上，在同一固定协议下将 Bilge-9B 与两个规模相近的基础模型 Gemma-2-9b 和 Qwen3-8B-Base 进行对比，评测内容涵盖十项多项选择题任务（共 9,071 道题）、来自 TurBLiMP 的 2,400 组最小对立对，以及 511,026 个字符的土耳其语文本。Bilge-9B 在三个模型中于土耳其语语法（TurBLiMP 上为 95.4%）、预测近期土耳其语文本（0.671 比特/字符）以及分词器效率（每词 1.55 个词元）方面表现最佳，并且在本研究编写的两个小型土耳其文化与谚语问答集上得分最高，不过在这些题集上它相对 Gemma-2-9b 的优势并不具有统计显著性。然而，在全部六项与阅读理解、常识和课程知识相关的土耳其语基准测试中，Gemma-2-9b 均优于 Bilge-9B，领先幅度最高达 17.6 个百分点。此外，将 Bilge-9B 量化至 4 比特可使其内存占用从 16.9 GB 降至 4.8 GB，但准确率损失最高达 9.7 个百分点，而 Gemma-2-9b 在相同量化条件下最多仅损失 2.1 个百分点。作者还指出，Bilge-9B 的权重与 Qwen3-8B 的权重之间不存在相关性，这与从零开始训练的情况相符。

---

## 740. 4-VASS Reachability and Beyond

**arXiv ID:** 2612.28913 | [PDF](https://arxiv.org/pdf/2612.28913v1)

**作者:** Qizhe Yang `[一作]` `[通讯]`, Qizhe Yang

**关键词:** `Formal Languages and Automata Theory`

本文研究带状态向量加法系统（VASS）的可达性问题，即判定是否存在一条运行（run）连接两个给定的构型。对于采用二进制编码的4维VASS，已知某些可达的构型对只能通过长度为双指数级的运行相连接；作者证明了一个相匹配的上界，表明每个正例（positive instance）都存在一个长度不超过输入规模的双指数级的见证运行，从而将4维VASS的可达性问题归入EXPSPACE。该工作还与近期关于固定维数VASS可达性的分离结果相关联：对于每一个固定的偶数维数 d ≥ 6，OpenVASS/Reachability-in-Fixed-Dimensions 项目提供了经机器检验的 Lean 4 证明，表明 d 维VASS的可达性问题是 F_{d/2}-完全的，从而在一个无穷的固定维数族上给出了形式化验证的复杂性分类。此外，针对五维情形，OpenVASS/Reachability-Upper-bound-for-5-vass 报告了可达性的一个 5-EXPSPACE 上界。

---

## 741. MOTIF: A Language-Annotated Motion Capture Dataset with Integrated Fingers

**arXiv ID:** 2612.28923 | [PDF](https://arxiv.org/pdf/2612.28923v1)

**作者:** Jooyoung Bae `[一作]` (Seoul National University), Seong-Woo Kim `[通讯]` (Seoul National University)

**关键词:** `Robotics` `Data-Centric Learning` `Robotic Intelligence` `Text` `Multimodality` `Sequential` `Benchmark`

计算机图形学与动画领域现有的动作捕捉数据集近来也被发布用于支持人形机器人学习，但这些数据集主要关注全身动作，且涵盖的动作类别有限。为弥补这一空白，本文提出了MOTIF——一个带有语言标注并集成手指动作的动作捕捉数据集，共包含7,620个动作片段、总计65.7小时。该数据集以BVH、SMPL-X和Unitree G1三种格式发布，可同时服务于计算机动画与人形机器人学习；作者还提出了两种转换方案：用于BVH到SMPL-X转换的旋转修复，以及用于机器人重定向的T-pose延续。每个动作片段均标注了三条面向不同用途的语言描述。MOTIF在全身动作和手指动作方面的质量均与当前最优基线相当；旋转修复将错误的关节跳变从每10万步7.65次降至2.71次，T-pose延续将手腕朝向的平均误差从8.6度降至1.7度（相较于基线）。该数据集的实用价值还通过一个仅在MOTIF上训练的动作跟踪器得到进一步验证，该跟踪器在未见过的BONES-SEED片段上完成了98.2%的滚动测试。

---

## 742. Plan Globally, Act Locally: Adaptive Segment Forecasting for Long-Horizon Human Mobility

**arXiv ID:** 2612.28895 | [PDF](https://arxiv.org/pdf/2612.28895v1)

**作者:** Yuxi Wang `[一作]` (Northeastern University), Qi R. Wang `[通讯]` (Northeastern University)

**关键词:** `Machine Learning` `Generation` `Representation Learning` `Transformer` `Large Language Model` `Diffusion model` `Sequential` `Time Series`

本文研究了长时程人类移动预测这一难题，即需要在不累积多次短时程滚动预测误差的前提下，对用户未来多天的移动进行预测。作者提出了PlanCAD（规划-批评自适应扩散）框架，该框架受"全局规划、局部执行"原则的启发，利用了人类移动中天然存在的层次结构——高层级的每日计划与细粒度的位置选择。PlanCAD采用基于大语言模型（LLM）的移动骨干网络将历史轨迹编码为日级表示，由一个可学习的规划器据此生成未来的每日计划词元；随后由一个批评器（critic）利用计划级和轨迹级统计量对候选执行时程进行打分，以决定是预测更长的片段还是提前重新规划；最后由一个扩散执行器在LLM隐空间中对未来移动表示进行细化，并将其映射为时段级的位置预测。在真实移动数据集上的实验表明，PlanCAD在熊本数据集上将7天预测的Acc@3从50.09%提升至51.10%，优于最强基线，并在札幌和广岛数据集上同样取得了一致的性能提升。消融实验与分析进一步证实，互补的批评器特征能够支持自适应时程选择，而基于计划条件的生成机制则有助于提升多日预测的稳定性。

---

## 743. History-Aware and Scope-Constrained Skill Evolution for Coding Agents

**arXiv ID:** 2612.28888 | [PDF](https://arxiv.org/pdf/2612.28888v1)

**作者:** Xuyang Zheng `[一作]` (Zhejiang University), Shuiguang Deng `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Optimization` `Meta Learning` `Graph Neural Network` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Graph` `Sequential` `Benchmark`

基于大语言模型的编码智能体能够从已完成的任务轨迹中积累可复用知识，但面临一个挑战：随着代码仓库的演化，所积累的知识可能变得过时或产生误导。现有的知识自演化方法仅依据知识的当前状态和新获得的经验来更新知识，忽略了历次更新的演进历史以及知识保持适用的范围，从而导致知识退化（反复更新使知识日益冗余或过度任务特定化）和跨仓库污染（仓库特定经验不恰当地修改了超出其适用范围的知识）。为解决这些问题，作者提出了EvoGraph，一个具有历史感知和范围约束能力的框架，该框架将可复用知识表示为技能，并维护一个演化历史图（Evolution History Graph, EHG），用以保存技能的历史版本及其修订、派生和整合关系，从而使拟议的更新能够与早期版本及演化相关技能进行对照评估。EHG还记录了每个技能的仓库适用范围，对技能检索和技能更新形成双重约束，以防止不恰当的跨仓库知识复用与修改。在SWE-bench Verified和Pro基准上，使用Qwen3.6-27B、GPT-5 mini、DeepSeek-V4-Flash和GPT-6-Luna进行的实验表明，EvoGraph在这四个模型上相较所有基线方法在解决率上取得了6.90%至14.04%的平均相对提升。

---

## 744. How Flexible Is Mixture-of-Experts Routing? Feasibility, Complexity, and Empirical Limits

**arXiv ID:** 2612.28906 | [PDF](https://arxiv.org/pdf/2612.28906v1)

**作者:** Imad Buljic `[一作]` `[通讯]` (University of Zenica), Imad Buljic (University of Zenica)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Mixture of Experts` `Large Language Model` `Text`

本文研究了在混合专家（MoE）模型中，在不显著改变模型输出的前提下，专家路由在多大程度上可以被改动，以及这种自由度能否被用来改善跨 GPU 的负载均衡。作者针对带任意专家副本的分解式路由集合给出了精确的可行性判定方法和多项式时间调度算法；而对于耦合路由，他们划定了可处理的情形与属于 NP 完全或难以近似的情形，并提供了一种带最坏情形保证的确定性舍入过程。他们还证明了一个内存下界结果：在静态固定放置、且驻留 GPU 的专家权重大小一致的情况下，任何关于峰值 GPU 负载的最坏情形保证都会迫使每 GPU 平均专家副本数取决于模型架构本身，而非 GPU 数量。在对冻结的 OLMoE-1B-7B 进行的 742 万次离线试验中，实证评估表明：当四层同时发生变化时，逐层过滤器会失效——朴素的独立单层总变差（TV）过滤器在 17.71% 的重放链上违反了四层 TV 容差，而联合 TV 校验的调度方案在同一队列的样本内重放中实现了 0.00% 的违反率；单一目标概率过滤器在 80.21% 的情形下违反了全词表 TV 容差。联合施加该容差后，在由所测试的 32 个候选池构造的框中，8 个激活专家里大约有 6.5 至 7.1 个成为强制性的，作者将这一现象称为"证书-核心困境"（Certificate-Core Dilemma）。一个理想化模拟器显示，该过滤方法几乎不能带来负载均衡的缓解，而在宽松容差下，随机交换的对照组表现与过滤器相当，因果性仍未得到澄清。作者明确声明，本工作并未提出任何生产环境加速或部署方面的主张。

---

## 745. PhyState: From RGB to Physics-Grounded 4D Latent World Models

**arXiv ID:** 2612.28870 | [PDF](https://arxiv.org/pdf/2612.28870v1)

**作者:** Yuqun Wu `[一作]` (Stability AI), Mark Boss `[通讯]` (Stability AI)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Robotic Intelligence` `World Model` `Image` `Video` `Point Cloud` `Physics Related`

PhyState 是一个世界模型，它通过预测三维位置、速度和碰撞（而非像素）来从 RGB 输入推演基于物理规律的四维未来。其核心机制是：利用一个专为四维感知设计的预训练视觉编码器构建紧凑的潜在空间，并在该空间中向前滚动推演以生成多样化的未来，再由一个四维感知模型从中解码出未来的三维点轨迹、速度和碰撞。作者在合成数据与真实机器人数据上测试了五种预训练编码器（包括冻结与微调两种设置），发现良好的感知能力并不必然意味着良好的预测能力，且四维监督所产生的潜在表征优于 RGB 重建所得的表征。仅凭单帧 RGB 图像，PhyState 在三维点预测上即可与以三维点为输入的 PointWorld-L 相媲美，并在结合模型预测控制的真实世界绳子操作任务中优于视频生成基线方法。

---

## 746. DIC: Decoupling GPU-Initiated Communication from RNIC Control Interfaces

**arXiv ID:** 2612.28874 | [PDF](https://arxiv.org/pdf/2612.28874v1)

**作者:** Yi Liu `[一作]` (Baidu (China) Co., Ltd.), Dou Shen `[通讯]` (Baidu (China) Co., Ltd.)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Mixture of Experts`

在混合专家模型（Mixture-of-Experts，MoE）推理中，GPU 内核在运行时决定每次传输的目标地址与大小，而为 RDMA 网卡构建工作队列条目（WQE）通常有两条软件路径：一条依赖主机代理线程，另一条则将 RNIC 特有的内存注册密钥、队列状态和 WQE 格式引入 GPU 代码。作者提出了 DIC，它将 GPU 发起的通信与 RNIC 的控制接口解耦：发起方在自身内存中发布一个 64 字节的通信卸载请求描述符（CORD），其中指明内存句柄、偏移量、长度以及可选的同步动作；随后由网卡本地的执行器将每个 CORD 转换为一个或两个 WQE 并提交给现有的 RDMA 引擎，同时以主机发送队列作为 WQE 缓存的后端存储，并用紧凑的元数据跟踪请求完成状态。DIC 在 400 Gb/s 的 FPGA RNIC 上实现，并在最多 16 块 H20 GPU 上进行了评估。当同一节点上的两块 GPU 各使用自己的 RNIC 时，4 字节 put+signal 的平均往返延迟在使用 DIC 时为 20.3 微秒，而使用 RNIC 厂商移植的 IBGDA 时为 26.4 微秒。在禁用 NVLink 的情况下，DIC 的 combine 延迟在 DeepEP 低延迟模式的 EP8 和 EP16 配置下与 IBGDA 接近。就 dispatch 延迟而言，在每 rank 8–32 个 token 时，DIC 比 IBGDA 低约 5–10%，但在每 rank 128 个 token 时，EP8 下高出 12.7%，EP16 下高出 6.7%。在常规路径上，DIC 无需主机代理线程来处理每个请求的提交或完成。

---

## 747. Complementary Retrieval Geometries for Enhancing Multivariate Time Series Forecasting

**arXiv ID:** 2612.28937 | [PDF](https://arxiv.org/pdf/2612.28937v1)

**作者:** Kaipeng Xu `[一作]` (Jiangnan University), Shan Liu `[通讯]` (Southeast University)

**关键词:** `Artificial Intelligence` `Retrieval` `Retrieval-Augmented Generation` `Time Series`

面向多变量时间序列的检索增强预测方法依赖于定义预测性的历史相似性来提供额外证据，但现有方法通常围绕单一主导准则组织检索，从而将目标变量的时间形态与其在多元系统中的动态角色相混淆。为解决这一问题，本文提出CoReG作为一种互补检索框架，构建两种语义各异的检索几何空间：TimeGeo用于匹配目标变量的多尺度时间形态，RoleGeo则利用稳定的跨变量关系和时间对齐的角色响应来匹配其在系统中的角色。这两条检索路径各自独立地检索目标变量自身的历史未来片段，针对同一冻结骨干预测模型形成各自的视图，并通过对称融合生成最终预测。在十个数据集和七种预测骨干网络的评估中，CoReG在70个数据集—骨干组合中的68个上降低了MSE，并在全部70个组合上降低了MAE，平均相对降幅分别为14.06%和10.12%。

---

## 748. LotusTea-Bench: Benchmarking Interaction-Induced State Memory in Video World Models

**arXiv ID:** 2612.28941 | [PDF](https://arxiv.org/pdf/2612.28941v1)

**作者:** Meihao Fan `[一作]` (EvoPhys AI), Shanghang Zhang `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Robotic Intelligence` `World Model` `Video` `Text` `Multimodality` `Benchmark`

视频世界模型必须记住过去的交互如何改变了物体状态，并在物体再次出现时恢复这些状态，这种能力被称为交互诱导状态记忆（interaction-induced state memory），而现有基准尚未在诸如长历史、多个记忆目标、干扰事件、相似物体以及重复状态更新等高难度条件下对此进行充分考察。为填补这一空白，作者提出了 LotusTea-Bench，这是一个用于评估动作条件视频世界模型在不同动作接口与具身形式下交互诱导状态记忆能力的基准。该基准围绕记忆时长和四类干扰因素构建了受控测试，并采用两阶段评估框架：首先检查目标可见性与交互物理合理性，随后评估显现物体的清单、外观与空间关系，从而将目标显现失败与历史状态恢复错误区分开来。评估套件包含 53 个任务类别下的 1,947 个实例，由真实世界人类交互在仿真中重建而成，并支持文本控制、直接动作和视觉信号三种动作接口。在 15 种视频世界模型配置上的测试表明，模型在交互执行和状态恢复两方面均存在失败，最高的记忆得分仍低于 55 分，说明当前模型在该能力上仍存在显著不足。

---

## 749. Hierarchical Structural Uncertainty: A General Framework for Representing Uncertainty in Predictive Models

**arXiv ID:** 2612.28936 | [PDF](https://arxiv.org/pdf/2612.28936v1)

**作者:** Gabriela Czanner `[一作]` (University of Southampton), Emery N. Brown `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Biomedical Data`

预测模型日益为人工智能、机器学习、统计学及各科学领域的决策提供支持，但现有的不确定性处理方法通常仅在边际化为预测分布之后才予以表示，从而将结构上彼此不同的不确定性来源压缩为单一摘要，限制了可解释性与下游相关性。为解决这一问题，本文提出了分层结构不确定性（Hierarchical Structural Uncertainty, HSU）框架，作为一种通用的、与模型无关的方法，它在边际化之前的整个预测过程中保留不确定性的分层结构，显式地表示由知识有限引起的认知不确定性与数据生成过程固有的偶然不确定性。基于该表示，作者进一步提出了可能性窗口（Window of Possibilities, WOP），这是一种面向决策的表示方法，通过联合考虑预测不确定性与阈值邻近程度来刻画基于阈值的决策的稳定性。本文确立了该框架的理论性质，其中包括一种优势性（dominance）概念：只要预测区间完全位于决策阈值的一侧，决策即保持稳定。通过理论分析、仿真实验以及生物医学应用，作者证明了结构不确定性能够揭示传统边际摘要所掩盖的差异。

---

## 750. InMem: Your VLM Already Knows What to Remember in Streaming Video

**arXiv ID:** 2612.28931 | [PDF](https://arxiv.org/pdf/2612.28931v1)

**作者:** Jingyang Chen `[一作]` (Fudan University), Jian Luan `[通讯]` (MiLM Plus, Xiaomi Inc.)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Representation Learning` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Video` `Image` `Multimodality` `Benchmark`

本文研究了流式视频理解这一挑战，该任务要求在获知未来查询之前保留视觉历史，并在查询到达后识别相关证据。作者提出了 InMem 框架，该框架利用一个冻结的回答模型的前向表征来组织历史，并利用后向预测信号来引导证据选择。在流式处理过程中，InMem 通过检测解码器隐藏状态中的事件转换，将帧分组为事件块并配以紧凑的低分辨率缓存；在查询阶段，积分梯度用于估计各事件块对答案预测的贡献，并在固定视觉词元预算下引导块的选择，同时利用候选答案之间归因差异来优选那些能够区分竞争性假设的块（适用于多项选择查询）。随后，同一模型以更高的空间分辨率和更密集的时间采样重新审视所选源帧，以确认或修正其初步预测，从而将紧凑记忆与细致证据处理相结合，且无需辅助的表征模型或检索模型，也无需对主干网络进行更新。在三个流式视频基准和两种主干网络上，InMem 在 StreamArena 历史回溯和 S-EMBER 上于所评估的免训练记忆基线中取得了最高的总体准确率，消融实验也支持了使用解码器表征和预测归因来进行记忆组织与证据选择的有效性。

---

## 751. Forecasting a Gannon: Does a Time-Series Foundation Model Know a Superstorm When It Sees One?

**arXiv ID:** 2612.28912 | [PDF](https://arxiv.org/pdf/2612.28912v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Anomaly Detection` `Benchmark` `Transformer` `Stochastic Differential Equation` `Time Series` `Physics Related`

时间序列基础模型已被零样本应用于多种数据类型，但其预测对罕见的极端地球物理事件是否具有实用价值仍不明确。本研究以逐小时Dst指数（用于定义磁暴的环电流指数）为对象，评估TimesFM 3.0（并以TimesFM 2.5作为次要对照组）：向每个模型提供512小时的上下文以及一次强磁暴起始后的前13小时数据，随后通过对十分位数预测进行一步祖先采样，生成后续168小时恢复期的1,000条情景路径。这些预测与一个均值回复跳跃扩散模型和一个历史类似事件自助法（bootstrap）基线进行了比较，采用三项预先设定的判据：零维持续性指纹（P1）、观测序列是否被5–95%预测区间覆盖（P2），以及与两个基线的比较（P3）。主事件为2024年5月的Gannon磁暴，另测试了三场磁暴以检验稳健性，并单独报告了2025–2026年的两场磁暴；在生成任何预测之前，研究方案、阈值和代码均已进行哈希处理，并对32份封存输出与清单进行了核验。对TimesFM 3.0的预先设定结论为FAIL（未通过）：在主事件上，尽管P1（27.1%）和P2（100%）均已达标，但历史类似事件自助法在略高比例下（30.8%）更好地匹配了磁暴形态，且稳健性判据在三场事件中仅有一场得到满足。事后诊断显示，P2之所以容易通过，是因为TimesFM 3.0的预测区间平均比观测范围宽约五倍，并延伸至约−2,000 nT，远低于任何有记录的值，尽管其中位路径能够追踪磁暴演变。作者指出，该研究未进行预注册，且多数事件很可能已包含在模型的训练数据中。

---

## 752. The Computational Landscape of Constrained Cubic Regularization and Quadratic Programming

**arXiv ID:** 2612.28880 | [PDF](https://arxiv.org/pdf/2612.28880v1)

**作者:** Andreas Kontogiannis `[一作]` (National Technical University of Athens), Ioannis Panageas `[通讯]` (University of California, Irvine)

**关键词:** `Computational Complexity` `Optimization` `Computational Efficiency`

本文研究带线性约束的光滑优化问题中三次正则化方法的计算复杂度，该类方法每轮迭代需对一个非凸约束三次子问题求解。作者采用在活跃约束零空间上检验曲率的标准近似二阶驻点定义，给出了一个确定性算法：只要模型 Hessian 在可行仿射包上至多有一个负特征值，该算法即可在关于输入长度和精度倒数的对数呈多项式规模的时间内计算出一个使目标值下降的近似二阶驻点三次步。对于 Hessian 在每个查询点都满足该谱条件的光滑目标函数，该方法达到了经典的 O(ε^{-3/2}) 迭代界，且每轮的位复杂度为多项式级，从而回答了 Cartis 等人（2012）提出的一个公开问题。作者确立了一个精确的计算分界：当 Hessian 在可行仿射包上恰有两个负特征值时，即使在单位箱上寻找三次模型的近似一阶驻点也是 CLS-难的，由此刻画了可解与不可解的区域。同样的算法思路还给出了 Ahmadi 与 Zhang（2022）所寻求的局部二次最小化与全局二次最小化之间的计算分离：当 Hessian 在可行仿射包上至多有一个负特征值时，可在多项式时间内找到精确的局部极小点，而在此类问题中寻找全局极小点则已是 NP-难的；当恰有两个负特征值时，在单位箱上寻找近似 KKT 点已是 CLS-完全的。

---

## 753. Evaluating the Potential of Small Language Models to Support Mathematics Education

**arXiv ID:** 2612.28878 | [PDF](https://arxiv.org/pdf/2612.28878v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本研究基于形成性反馈与概念转变理论，考察小型语言模型（SLMs）能否支持数学教育中具有教学意义的任务，即数学问题求解与解释学生错误概念。作者采用参数高效微调方法，在1319道数学问题上对三个小型语言模型进行评估，并开展盲评，由30位数学教育者对29个错误答案案例的解释进行评判。结果显示，小型语言模型在数学问题求解上的准确率最高达92.19%，但在解释错误概念方面的表现因模型而异：Llama尽管问题求解准确率低于其他模型，却获得了教育者最高的接受度。值得注意的是，三个模型的表现均显著低于作为参照的错误概念解释，表明高问题求解准确率并不必然转化为生成具有诊断价值的解释的能力。作者据此认为，资源节约型模型有望帮助教师解读学生的错误概念，但其输出须经教育者验证并融入教学法的整合之中；同时，该研究为该领域小型语言模型的潜力与现有局限提供了实证依据。

---

## 754. UX-JEPA: Dense Features and World Modeling for Variable-Rate User Web Sessions

**arXiv ID:** 2612.28897 | [PDF](https://arxiv.org/pdf/2612.28897v1)

**作者:** Nicholas Waltz `[一作]` (PostHog AI Research), Alex Lebedev `[通讯]` (PostHog AI Research)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Segmentation` `Domain Adaptation` `Convolutional Neural Network` `Transformer` `World Model` `Auto Encoder` `Contrastive Learning` `Agentic AI` `Image` `Video` `Text` `Multimodality` `Sequential` `Benchmark`

自监督视觉编码器（如 DINOv3 和 V-JEPA 2.1）在自然图像和视频上能够产生强大的语义表征，但并不适用于用户会话录制的网页界面：这类数据中语义内容稀疏、背景平坦，视觉变化呈非周期性且由动作驱动，从而限制了它们在多模态大语言模型中的下游应用，而这类模型需要在长时网页录制中进行推理以实现用户体验（UX）理解。为解决这一问题，本文提出了 UX-JEPA——一个在大规模用户网页会话录制与网页快照上训练的自监督视觉编码器，它通过四项关键机制对联合嵌入预测架构进行了改造：以密集原型预测损失（Dense Prototype-Predictive Loss）替代平滑 L1 回归（后者在平坦背景主导时会造成模型容量浪费）、借助连续时空 RoPE 实现原生的可变帧率处理、采用作用于 64×64 图块的浅层跨步卷积分词器，以及与图块对齐的文本嵌入监督。在涵盖内容抽取、视觉定位、截图到代码、分割以及多步骤智能体任务的 24 个冻结骨干网络的网页基准测试中，在令牌数量匹配的条件下，UX-JEPA 的平均表现优于视频编码器（V-JEPA 2.1、V-JEPA 2）和大规模图像编码器（SigLIP 2、DINOv3）。此外，在冻结的 UX-JEPA 表征之上训练一个动作条件预测器，可获得用于网页交互的动作判别式潜在世界模型，这被视为迈向长时程 UX 推理与浏览器使用智能体的一步。

---

## 755. Gettier strikes again: A benchmark for event-centric multi-video claim verification

**arXiv ID:** 2612.28950 | [PDF](https://arxiv.org/pdf/2612.28950v1)

**作者:** Tyler Skow `[一作]` (Johns Hopkins University), Reno Kriz `[通讯]` (Johns Hopkins University)

**关键词:** `Information Retrieval` `Classification` `Data-Centric Learning` `Transformer` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

本文关注基于视频证据验证现实世界事件类主张这一难题，指出现视听材料表面上可能支持某一主张，却未能确立关键事实，而验证过程需要在不完整、相互重叠且跨越不同地点与时间的多模态证据上进行推理，有时还需要超出视频内容或可信来源所涵盖范围的情境知识。作者提出了Gettier事件基准（GEB），包含1000余条经人工标注、需要跨视频推理的事件主张，其中主张、证据集合以及"授予项"（验证过程中提供的情境性真实事实）均可变化，且每一组"主张—证据—授予项"家族都被赋予独立标签。该基准揭示出"正确判断视频所呈现内容"与"就所描绘事件确立主张"之间存在落差：在8个视觉-语言模型上，对主张的错误支持率介于74%至92%之间，尽管这些模型对同一批底层视频所对应的匹配观察能作出正确判断。此外，仅仅授予"所有视频属于同一事件"这一前提，就可能将正确的"未确立"判定翻转为错误的"支持"判定。为探究验证者能否区分主张的真实性与证据的支持性，作者还引入了Gettier挑战问题集，该子集借鉴认识论中的Gettier问题，将真实的事件主张与看似有力但并不充分的证据配对。

---

## 756. CodeWeave: Code-Driven Data Synthesis for Interleaved Reasoning in Unified Multimodal Models

**arXiv ID:** 2612.28943 | [PDF](https://arxiv.org/pdf/2612.28943v1)

**作者:** Jing Jin `[一作]` (Tsinghua University), Jin Jiang `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Data Synthesis` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Vision Language Model` `Chain-of-Thought` `Image` `Text` `Multimodality` `Benchmark`

高质量监督信号对于交错式视觉-语言推理而言仍然稀缺——在这类任务中，文本推理、中间视觉状态与最终答案必须始终锚定于同一任务语义。为解决这一问题，作者提出了 CodeWeave，一个由代码驱动的框架，可从可执行的游戏环境中构建此类监督信号：针对具体游戏的生成器负责实例化任务、推导参考答案与原始推理记录，并渲染候选视觉状态；随后由多模态大模型对分析过程进行联合重构，并从候选图像库中挑选图像引用，再经结构化与启发式过滤。借助该流水线，作者构建了 81,808 条精化训练样本，取自 16 个游戏环境，并提出 CodeWeave-Bench——一个包含 1,760 个问题、覆盖 23 款游戏的基准，其中 7 款游戏未参与微调；该数据集涵盖状态轨迹执行、目标条件规划与视觉规则约束推理三类任务。使用统一多模态模型开展的实验表明，在域内游戏与留出游戏上均取得显著提升，但类别层面的结果显示，中间图像带来的收益取决于该任务的主导推理瓶颈，说明视觉中间状态的价值在不同任务类型间并不一致。

---

## 757. Sustainable and Resilient Hyperscale AI Data Centers: A Systematic Review and Integrated Multi-Domain Framework

**arXiv ID:** 2612.28933 | [PDF](https://arxiv.org/pdf/2612.28933v1)

**作者:** Md Fazley Rafy `[一作]` (West Virginia University), Syed Mithun Ali `[通讯]` (Bangladesh University of Engineering and Technology)

**关键词:** `Computers and Society` `Safty and Privacy` `Computational Efficiency` `Optimization` `Review/Survey Paper`

超大规模人工智能数据中心的快速扩张带来了贯穿设施运营、电网互动、环境可持续性与信息物理安全的耦合性挑战。本文依据有记录的检索与筛选流程，对这些相互关联的挑战进行了系统性综述，并将相关证据归纳为四个领域：运营基础设施、电网与能源互动、环境可持续性、以及信息物理安全。在这些领域中，综述识别出反复出现的约束条件，包括高机架功率密度与制冷需求、可靠性与基础设施扩展方面的隐忧、快速且高度集中的电力需求、并网接入与可再生能源的不匹配、水资源消耗与全生命周期碳排放影响、硬件更替，以及信息技术与运营技术的融合。为解决上述领域之间的协调问题，作者提出了一个集成式多领域数据中心框架（IMD-DC），该框架在闭环监督结构下整合了多领域监测、领域专属的候选干预措施、跨领域可采纳性筛选、外部政策与运营约束，以及行动后的绩效验证，旨在支持设施层面的决策，而不假定某一领域的改进会自动带来系统层面的收益。综述还考察了可能重塑这些互动关系的未来发展趋势，包括加速器与半导体效率的提升、更低成本的算力、大规模可再生能源部署、储能技术、冷却系统、电网互动式运行，以及新兴的基础设施与安全技术。

---

## 758. Structure as State, Not Skip: Bridging Semantic Representation and Structural Detail for 3D Medical Image Segmentation

**arXiv ID:** 2612.28922 | [PDF](https://arxiv.org/pdf/2612.28922v1)

**作者:** Peibo Song `[一作]`, Si Yong Yeo `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Representation Learning` `Transformer` `Image` `Biomedical Data` `Benchmark`

基于Transformer的架构在三维医学图像分割中被广泛使用，但相较于强卷积基线仅表现出有限的性能提升，作者将这种不匹配归因于一种"表征—结构困境"：跳跃连接能够保留结构细节，但会使信息绕过Transformer；而移除跳跃连接则使Transformer变得不可或缺，却削弱了结构细节。作者认为，这一困境源于将一项任务需求（保留结构）与一种U-Net式设计选择（通过跳跃连接传递结构）混为一谈，并提出了他们称之为"结构作为状态，而非跳跃连接"的第三种方案。他们据此实现了Flumina——一个多流网络，在共享的Vision Transformer骨干网络内维护多尺度持久状态，其中每个子层对这些状态进行组合、施加共享变换，并为每个状态生成词元级更新，同时借助恒等残差映射使这些状态沿网络深度得以维持，从而让Transformer专注于表征学习，同时保留结构细节。在多个基准数据集和多个随机种子上的实验证明了该方法的有效性，代码已公开发布。

---

## 759. SC-KAN: Selective Conditional Injection for Pansharpening with Kolmogorov-Arnold Networks

**arXiv ID:** 2612.28920 | [PDF](https://arxiv.org/pdf/2612.28920v1)

**作者:** Yuxiang Shen `[一作]` (Hefei Institutes of Physical Science, Chinese Academy of Sciences), Jie Zhang `[通讯]` (Hefei Institutes of Physical Science, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Restoration` `Super Resolution` `Computational Efficiency` `Convolutional Neural Network` `Image` `Multimodality`

本文研究了全色锐化问题——即融合低分辨率多光谱图像的光谱信息与全色图像的空间细节以生成高分辨率多光谱影像——并指出将Kolmogorov-Arnold网络（KAN）直接应用于该任务时面临两大挑战：一是角色失配，即用KAN替换稠密卷积投影会削弱局部空间偏置，并带来沉重的计算开销而精度提升甚微；二是尺度失配，即在高分辨率下部署条件化KAN模块易受高频像素波动影响，导致明显的性能下降。为克服上述两个问题，作者提出了选择性条件注入网络（SC-KAN），该网络保留门控卷积骨干用于稠密特征提取，同时将KAN限定用于紧凑的通道校准和低分辨率下的跨模态交互。该架构采用双分支结构，分别提取全色图像特征与上采样后的低分辨率多光谱特征，并通过KAN通道注意力模块（KAN-CAB）对其进行校准；随后是五级U形KAN多尺度条件注入（KMCI）模块，它在低分辨率编码阶段选择性部署KAN条件调制，在相应的解码阶段部署KAN局部聚合，而在更精细的尺度上保留卷积条件化，并通过残差融合将精炼后的特征结合以完成输出重建。在WorldView-II、WorldView-III和高分二号数据集上的实验表明该方法取得了最先进的重建质量，消融实验、尺度分析和开销分析也证实了SC-KAN相较于直接投影替换和全尺度KAN部署在精度与效率两方面的双重优势。

---

## 760. The Cost-Sensitivity of Participatory Budgeting Rules

**arXiv ID:** 2612.28894 | [PDF](https://arxiv.org/pdf/2612.28894v1)

**作者:** Bailey Flanigan `[一作]` (Massachusetts Institute of Technology), Felicia Schmidt `[通讯]` (Vienna University of Economics and Business)

**关键词:** `Computer Science and Game Theory` `Optimization` `Tabular`

本文研究了参与式预算中比例代表投票规则相对于多数投票规则倾向于选择成本更低项目这一现象，这一经验性观察在更换投票规则时可能导致意想不到的后果。作者通过一组单调性公理对成本敏感性进行了形式化刻画，证明基于成本满足函数的投票规则在某些情况下可能表现出对成本更高项目的偏好。为了进行更细致的分析，作者利用真实世界的数据开展了大规模计算实验研究，揭示了所考察的各投票规则行为之间的显著差异。这些差异有助于解释为何比例代表投票规则相较于多数投票规则倾向于选择更多项目，但成本更低。

---

## 761. Phy-Judger: Learned Physics Rewards for Joint Prompt and Video RL

**arXiv ID:** 2612.28916 | [PDF](https://arxiv.org/pdf/2612.28916v1)

**作者:** Hui Li `[一作]` (Fudan University), Siyu Zhu `[通讯]` (Fudan University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Reinforcement Learning` `Prompt Engineering` `Vision Language Model` `Diffusion model` `Video` `Text` `Multimodality` `Benchmark` `Physics Related`

现代视频生成器往往能产出视觉上引人注目的结果，却违背基本的物理规律，而现有的用于解决这一问题的强化学习方法依赖于人工设计的验证器，这些验证器使用物体轨迹、三维估计或仿真状态，在开放世界场景中可能并不可靠，并且会使超出各验证器范围的违规未被惩罚。为克服这些局限，作者提出了Phy-Judger——一个可学习的视觉-语言奖励模型，它通过边界框和时间区间在空间与时间上定位物理违规，随后在六个物理维度上预测偏好与分数。训练数据包含10,114个视频偏好对，覆盖五大物理类别中的25个子场景，其中偏好通过真实视频与合成视频的对比、较强生成器与较弱生成器输出的对比，或原始提示词与扰动提示词所生成视频的对比来构造性地确定，并由人工标注者为每个标签找出可见证据、对理由进行一致性过滤。所学习到的奖励被用于通过在线强化学习联合训练一个提示词改写器和一个视频生成器，其中优势值按各物理维度分别归一化；当提示词省略物理细节时，改写器会指定材质、接触和支撑条件，同时保留所请求的事件。联合强化学习将MiniMax-H3上的VBench-2.0 Physics分数从75.80%提升至78.83%，将Wan2.1-1.3B上的分数从59.76%提升至64.14%；在MiniMax-H3上，它还使PhyWorldBench物理常识得分从0.155提升至0.203，并在盲测人工评估中取得16.0个百分点的胜负差优势。

---

## 762. MoM: Metric World Mapping on Maps

**arXiv ID:** 2612.28885 | [PDF](https://arxiv.org/pdf/2612.28885v1)

**作者:** Hengyi Wang `[一作]` (University College London), Eric Brachmann `[通讯]` (Niantic Spatial)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Autonomous Driving` `Optimization` `Robotic Intelligence` `Transformer` `Simultaneous Localization and Mapping` `Image` `Graph`

单目SLAM在缺乏回环检测的情况下进行大规模定位与建图时，会遭受累积漂移和尺度歧义的困扰，而基于预构建三维地图的定位方法在规模化方面代价过高。为解决上述问题，本文提出了MoM框架，该框架以标准分辨率的二维街道地图作为通用的几何与度量先验，用于约束三维重建。其核心是一个多视角Transformer，能够从图像和二维地图瓦片中联合预测与重力对齐的度量三维几何结构以及三自由度地图定位体积。为实现大规模训练，本文设计了一套伪真值生成流程，将神经地图匹配与运动恢复结构位姿相融合，以校正GPS噪声。针对大规模在线建图，本文提出了一种基于子图的位姿图优化方法，并引入最大混合模型，以动态消解地图定位中的感知歧义。实验表明，MoM在大规模度量跟踪与重建方面达到了当前最优水平，且无需回环检测即可消除水平漂移。

---

## 763. GCFSim: Learning Goal-Conditioned Functional Similarity for Mobile GUI Navigation

**arXiv ID:** 2612.28910 | [PDF](https://arxiv.org/pdf/2612.28910v1)

**作者:** Seyed Mehdi Ayyoubzadeh `[一作]`, Yuanhao Yu `[通讯]`

**关键词:** `Machine Learning` `Retrieval` `Representation Learning` `Computational Efficiency` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Graph` `Sequential` `Benchmark`

本文关注如何在不增加推理延迟的前提下，将基于大规模移动端轨迹语料训练的图形界面（GUI）智能体迁移到特定应用上，其核心问题是：在导航过程中，智能体下一步应当检索此前观察到的哪一个界面。作者指出，仅依靠视觉相似度或仅依靠目标进展都不足以实现有效检索，因为视觉上差异明显的界面可能支持等价的有效操作，而处于相同目标距离的状态也可能需要不同的后续操作。为此，作者将应用记忆检索形式化为目标条件图定位问题：给定当前截图和用户目标，系统检索出一个已探索的图状态，用以指导智能体的下一步决策。状态按其支持的最优操作以及这些操作所通向的目标导向后续状态进行分组，这些功能关系用于监督 GCFSim——一种轻量的目标条件视觉-语言表征，在推理时仅根据当前截图和目标计算检索得分，无需图遍历或额外的视觉语言模型调用。作者在一个新的跨平台语料上进行了评估，该语料涵盖 49 个 Android 与 HarmonyOS 应用（7,903 个界面状态、39,154 个状态转移以及 36,351 条生成的意图），代码与数据将公开发布。结果表明，功能监督优于视觉相似度、最短路距离以及目标条件价值或 Q 表征，说明有效的检索取决于状态是否具有相同的功能角色，而非视觉上的相似性或同等的目标进展。

---

## 764. Responses to Newcomers amid the Rise of Generative AI: From First Pull Requests to Subsequent Contributions

**arXiv ID:** 2612.28893 | [PDF](https://arxiv.org/pdf/2612.28893v1)

**作者:** Xiaobo Lv `[一作]` (Nanjing University), Xianping Tao `[通讯]` (Nanjing University)

**关键词:** `Software Engineering` `AI Code Assistant` `Text`

开源项目依赖新加入者的贡献，然而许多新人仅贡献一次便离开。尽管对新人首个拉取请求（PR）的回应长期以来被认为与其后续贡献相关，但生成式人工智能（GenAI）审查工具正日益承担这类回应，而GenAI的回应能否像人类回应那样帮助新人尚不明确。作者分析了718个GitHub仓库中266,584名新人的首个PR，将基线时期（2023年1月至2024年7月）与近期时期（2025年1月至2026年7月）进行对比，按回应者类型对PR创建后31天内发布的1,018,907条回应进行分类，并编码其所提供的支持类型；对于近期时期，还将同一仓库中12周内开启的后续PR与新人此前收到的回应相关联。结果显示，收到任意回应的新人总体比例保持稳定（88.0%对87.4%），但收到人类回应的比例从74.8%下降至64.3%。在内容方面，GenAI审查者向其所回应新人提供技术支持的比例高于人类（69.8%对58.5%），但很少提供社会性支持（5.6%）。关键在于，收到人类回应的新人开启后续PR的速率是未收到者的1.90倍；而在没有人类回应的情况下，GenAI回应与更多后续PR并无关联。人类的技术支持与更多后续PR相关，而GenAI的技术支持则未表现出这种关联，且这些模式在首个PR由编码智能体协助完成的新人中依然成立。作者将这一现象称为"回应性幻觉"（responsiveness illusion）：稳定的总体回应率掩盖了人类回应触达范围的下降，而正是人类回应与更多后续贡献相关联。

---

## 765. AdMuse Video: A Video Agent for End-to-End Advertising Video Production

**arXiv ID:** 2612.28881 | [PDF](https://arxiv.org/pdf/2612.28881v1)

**作者:** Yuang Zhang `[一作]`, Qinglin Lu `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Computational Efficiency` `Agentic AI` `Large Language Model` `Video` `Multimodality` `Text` `Benchmark`

AdMuse Video 是一个面向端到端自动化广告视频制作的智能体系统，它以多模态商品信息为输入，生成创意叙事、营销素材以及合成后的广告视频。与现有的通用型视频智能体不同，该系统从真实广告中学习，构建了一个包含领域专属营销技能与创意范例的技能库，旨在最大化广告投放效果。该智能体通过一个带有多种多媒体组件的声明式画布，将创意概念转化为可执行、可复用的项目，并能够通过一种新颖的参考引导式复制框架，将高表现参考样本的创意骨架迁移适配到目标商品上。为了评估所生成的广告视频，作者提出了 AdMuse-Replica 基准，涵盖 14 个营销行业的 10 个创意类别。实验结果显示，AdMuse Video 优于通用型视频创作基线，在头对头的人类偏好评估中获得 62.3% 的投票率，并相比通用智能体框架实现了 2.6 倍的加速。

---

## 766. Native-RUA: Learning to Use Robots Beyond Action Policies

**arXiv ID:** 2612.28879 | [PDF](https://arxiv.org/pdf/2612.28879v1)

**作者:** Zidong Wang `[一作]` (Riemann Dynamics), Yangguang Li `[通讯]` (Riemann Dynamics)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Vision Language Model` `Vision-Language-Action Model` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

本文关注机器人操作任务中需要精确运动、并能在场景变化或运动失败时修正规划这一难题，指出现有的视觉-语言-动作模型和世界-动作模型仅能学习短时域动作，而基于预训练视觉-语言模型构建的机器人使用智能体往往依赖外部模块完成感知与抓取，或只能产生步级动作且难以获取标定好的三维几何信息。作者提出 Native-RUA，这是一个开放权重的视觉-语言模型，经后训练后可根据 RGB 视图和机器人状态生成可执行的 Python 子目标，其中视觉-语言模型在二维平面上定位目标，再由标定的相机几何将这些点提升为三维锚点，用于相对物体的运动。受保护的执行机制会在子目标完成或出现运动异常时返回新的观测和结构化回执，带状态版本管理的记忆机制可延续使用可用的三维锚点，并在场景变化后将较旧的观测标记为待刷新。该视觉-语言模型通过持续预训练、监督微调以及在精选机器人轨迹上使用通用机器人基元进行迭代在线强化学习（配合巩固式监督微调）加以训练。Native-RUA-9B 在 RoboDojo 上取得 51.3% 的成功率，在仅用干净数据训练后于随机化的 RoboTwin 2.0 场景上取得 55.6% 的成功率，并在 LIBERO、LIBERO-PRO 和 LIBERO-Plus 上取得 84.4% 的平均成功率，物理双臂实机演示进一步验证了其在标定硬件上的实际运行能力。

---

## 767. Learning Self-Explainable Edge Representations via Compositional Geometry

**arXiv ID:** 2612.28869 | [PDF](https://arxiv.org/pdf/2612.28869v1)

**作者:** Christian Vestergaard Djurhuus `[一作]` (Copenhagen Center for Social Data Science, University of Copenhagen), Nikolaos Nakis `[通讯]` (Yale University)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Graph Neural Network` `Graph`

本文研究了图结构数据中可自我解释的边表示学习问题，其动机在于：现有大多数图模型依赖于不透明的边相似度函数，难以揭示两个节点的潜在成员归属如何共同促成或抑制交互。作者提出了一种组合式图模型，其中节点被表示为在学习得到的原型（archetypes）上的单纯形值组合，每个原型定义一条边通道，该通道将节点对在该原型中的共享成员归属与其在其余原型上的Aitchison一致性结合起来。这些通道值共同决定边概率，并在归一化后构成边本身的组合式表示，从而在构造上即具备可解释性，因为用于预测的同一组量即描述了交互如何在各潜在原型之间进行分配。作者在理论上证明，这些通道能够保留被全局成员归属重叠度和完整组合距离所丢失的关系信息，能对成员归属扰动作出可预测的响应，并可通过通道限制支持精确的反事实推理。在实验方面，该模型取得了与强图学习基线相竞争的链接预测性能，其组合式结构还支持语义化的成员归属干预和反事实研究，用以探究哪些潜在通道承载了具体的边预测。

---

## 768. Decoding the Living Organism: A Deep Learning Digital Twin for Plant Stress Forecasting

**arXiv ID:** 2612.28875 | [PDF](https://arxiv.org/pdf/2612.28875v1)

**作者:** Serge Kernbach `[一作]` (CYBRES GmbH), Alper Yaman `[通讯]` (Fraunhofer Institute for Manufacturing Engineering and Automation)

**关键词:** `Machine Learning` `Anomaly Detection` `Representation Learning` `Explainability and Interpretability` `Transformer` `Auto Encoder` `Large Language Model` `Time Series` `Tabular` `Agriculture Related`

本文提出了一种由人工智能驱动的植物多重胁迫检测与预测框架，采用水动力学区室方法对植物生理进行建模，并通过12种植物与环境传感器获取49个数据通道进行参数化，胁迫估计在可进化的数字孪生体内融合43个容积型、动态型、植被型与环境型参数。该数字孪生并非作为静态数据仓库运行，而是嵌入了一个由三个相互关联模块构成的深度学习内核：利用自编码器提取低维潜在表征以构建刻画植物健康状况的主成分；直接在潜在空间中计算植物生理胁迫指数（PSI）；以及通过集成的Transformer捕捉复杂非线性动态，实现最长7天的PSI预测；此外，一个闭环大语言模型（LLM）副驾进一步综合面向目标的诊断潜在空间，用于自主的异常解释。通过比较当前与预测的PSI状态，该系统能够揭示状态偏离，从而对未来生理风险进行早期评估并触发保护性植物养护措施。在五个室内装置和一个室外植物生态监测站网络中开展的实验验证生成了跨越六个月、超过1000万样本的数据集，涵盖七种不同的化学、光照、热量和水分胁迫；在所评估的PSI指标中，器官间相位相干性被发现是植物健康状况最稳健的指标。该平台可在低功耗边缘硬件上实时运行，支持面向多种植物物种的现场适配，并提供决策支持与可操作的农学推理。

---

## 769. The User Is Gone, the System Remains: Post-User Security and Digital Governance After Death

**arXiv ID:** 2612.29059 | [PDF](https://arxiv.org/pdf/2612.29059v1)

**作者:** Supriya Khadka `[一作]` (George Mason University), Sanchari Das `[通讯]` (George Mason University)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Text`

即使在安全与隐私机制通常围绕能够进行身份认证、同意授权、恢复访问、提出异议或澄清意图的在世用户来设计的情况下，数字系统仍在账户持有者去世后继续管理其账户、设备、数据和恢复渠道。作者提出了"后用户安全"（post-user security）这一概念，用以描述当数字系统在用户无法再采取行动之后仍持续运行时所产生的安全与隐私问题，并对800条有关身后数字隐私与安全的Reddit帖子开展了实证内容分析，从八个维度对每条帖子进行编码：数字资产、请求访问的行为主体、期望采取的行动、隐私张力、访问障碍、政策缺口、情绪情境与风险类型，并通过描述性统计和偏差校正的Cramer's V分析各维度间的关系。研究发现，身后的数字隐私关切远远超出社交媒体纪念与数字遗产继承的范畴：手机及设备是最常见的数字资产类别（29.9%），具有社会关系的主体提出了大多数访问请求（70.6%），而数据丢失是占主导地位的风险类型（49.1%）。所报告的治理缺口横跨多个制度层面，包括设备访问、遗产规划缺失、平台流程不明确、欺诈应对以及法律不确定性。基于这些实证发现，作者提出了一个"身后数字治理框架"并将其应用于政策设计，主张身后治理应朝着目的限定、资产特定、行为主体敏感和情境感知的机制方向发展。

---

## 770. Aligning and Folding: What Networks Do Before They Learn

**arXiv ID:** 2612.28867 | [PDF](https://arxiv.org/pdf/2612.28867v1)

**作者:** Jingchuan Xiao `[一作]` (Mary Immaculate College), Cihan Ruan `[通讯]` (Santa Clara University)

**关键词:** `Machine Learning` `Neural Architecture Search` `Explainability and Interpretability` `Computational Efficiency` `Optimization` `Convolutional Neural Network` `Transformer` `Image`

本文探讨神经网络架构的可复用基本构件是什么这一问题，提出任何网络都可分解为两种过程的交替：一是"对齐"（align），它在可比较的坐标系下暴露任意支撑集上的模式；二是"折叠"（fold），它合并响应并可能辨识出差异。作者论证，卷积网络、Transformer 与状态空间混合器都是这一单一类别的子族，并证明残差块、前置归一化的 Transformer 块以及 Mamba-130M 的混合器与其对应翻译程序在前向数值和逐参数梯度上的一致程度达到 10^-10 量级。该框架旨在回答两个预训练问题：某一架构能否在给定预算内实现某任务，以及在预先声明的架构族中应选择哪一个架构。两条经验性原理支撑了上述框架："信息即模式"，即任务由某个与标签无关的语法的有限多种容许模式生成；"失败即代价"，即一旦某架构能够联合暴露这些模式，只要所声明的预算足够，便可从某个容许初始化出发达到精确实现。每条原理都给出了明确的可证伪条件。在诊断方面，跨标签冲突在下游是不可逆的，由此可得到一个经过认证的不可能性结果，并在受控任务上给出针对性的修复方案。在选择方面，作者定义了一种容量度量，它以一个形式化上界的方式计数某架构能够对其联合暴露的模式基进行变换的方式数，且无需训练候选模型即可计算。在实证方面，在 ViT-Lite 上采用从已发表的 ViT-Lite-6/4 读取的阈值时，最廉价的容许成员正是该模型本身；在残差块中，每一个被接纳的块的得分都高于每一个同等代价的被排除块；而在 AutoFormer 的 ImageNet 搜索空间的继承权重子网中，该框架找到了一个参数量少 2% 且精度与所报告的 AutoFormer-T 相当的网络。

---

## 771. Modelling Templates: an open, object-oriented modelling language for engineers and agents

**arXiv ID:** 2612.29043 | [PDF](https://arxiv.org/pdf/2612.29043v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computational Engineering, Finance, and Science` `AI Code Assistant` `Optimization` `Large Language Model` `Agentic AI` `Graph` `Text`

产品开发依赖于锁定在专有文件中的模型描述，而这些文件只能通过供应商提供的界面访问；尽管基于知识的工程、设计优化和产品生命周期管理已在这些描述之上构建了自动化，但每一次集成仍然只是针对一个无法被完全读取的模型的适配器；使用语言模型通过工具执行工程任务的智能体框架很可能成为下一个集成层，但在封闭模型上，它们只是增加了更多的适配器。本文主张模型描述本身必须改变，并提出建模模板（Modelling Templates，.mt）——一种面向对象的开放式工程模型建模语言，具有声明式类、继承、可替换组件、带单位的类型化端口、类库以及源自单一文本的同步视图等特性。在该语言中，用户自定义类可获得与库类相同的保障，连接是显式且类型化的，模型结构无需执行即可分析，变更则是经过验证后才提交评审的结构化操作。LOOM（面向对象建模实验室）环境实现了 .mt，其中声明的类会成为知识图谱的一部分，智能体可通过框架的契约工具直接访问，无需人工整理或编写自动化脚本；智能体并非遵循为某一任务预设的流程，而是针对每个请求在该图谱中规划路径，并由 LOOM 在工程师评审之前验证每一项提案。该语言首先应用于精确几何建模，并通过航空航天、汽车制造、机器人和建筑领域的四个案例加以演示，这些案例模型由通用编程智能体编写完成，不过受控对比实验与多学科应用将留待后续论文讨论。

---

## 772. When One Sequence Stops: Stopping Semantics and Batched Expert Computation in Diffusion Language Model Serving

**arXiv ID:** 2612.29041 | [PDF](https://arxiv.org/pdf/2612.29041v1)

**作者:** Tugrahan Karakadioglu `[一作]` `[通讯]` (Huawei Turkey Research and Development Center), Tugrahan Karakadioglu (Huawei Turkey Research and Development Center)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Diffusion model` `Text` `Sequential`

本文研究了语言模型服务中连续批处理（continuous batching）所带来的可复现性挑战，特别是一个批次中已完成请求被冻结后如何改变其他请求的输出。作者证明，在 DiffusionGemma 中，冻结已完成的行而非继续更新这些行，会使 256 个回答中的 16 个文本发生变化；而将每个专家矩阵乘法中的行数固定下来后，这些观察到的差异便消失了。在通过 vLLM 以 HTTP 方式服务的自回归模型中，同样发现了对相邻提示词的敏感性。在直接调用引擎时，强制实现批次不变性使 Gemma 4 的平均延迟上升了约三分之一，体现出可复现性与吞吐量之间的权衡。一项针对 Nemotron 的案例研究显示，共享出口在超过一半的受测抽取前缀中留下了掩码，但精确匹配准确率的变化并不具有确定性结论。在另一项调度器重放实验中，即使结果与单独解码不同，回填空缺槽位仍能保持固定批次的输出。作者建议采用如下诊断方法：检查结束标记之前的原始词元，在更改相邻请求之前先重复原始批次，并将调度器运行结果与固定批次运行及单独运行进行对比。

---

## 773. TETHER: Causal Plug-and-Play Refinement for Frozen Surgical Stereo Estimators

**arXiv ID:** 2612.29012 | [PDF](https://arxiv.org/pdf/2612.29012v1)

**作者:** Leonardo Pampaloni `[一作]` (Aalborg University), Andreas Møgelmose `[通讯]` (Aalborg University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Robotic Intelligence` `Image` `Video` `Biomedical Data`

机器人辅助内窥镜手术中许多立体估计器对每一帧独立处理，导致在高光反射、弱纹理、组织形变、器械遮挡和相机运动等情况下预测不稳定，而已有的视频-立体方法通过将时序推理与某个特定估计器耦合来解决这一问题。本文探讨的问题是：一个单一的因果精炼器能否只训练一次，并在不同的、参数冻结的异构估计器之间原样迁移；为此，作者提出了TETHER——一个仅含154,874个参数的因果式即插即用精炼器，它只使用冻结估计器的视差输出和共享的运动证据来预测逐像素混合权重，将精炼结果约束在当前估计与运动对齐记忆之间，既不访问内部特征也不访问未来帧，从而能够在机器人感知回路中实现流式精炼。在三个估计器的预测上进行训练后，同一个TETHER模型在开发集、留出集和域外数据上均改善了全部五个被评估立体估计器的平均端点误差（EPE），且全部15种“估计器×评估场景”组合均有改善，其中包括两个从未用于训练或模型选择的估计器。在仅用于评估的DRENDS数据集上，TETHER在全部25种“录制×估计器”组合中均改善了视差EPE、缓存网格Bad3以及度量深度的MAE和RMSE。在固定运动对齐与评估支持的受控对比中，TETHER将平均EPE降低了3.69%，而最佳常数权重融合仅降低0.59%，同时产生的新增坏像素更少，这表明其优势不能仅由时序平均来解释。

---

## 774. Generalized Mean Reflected Mass for Subspace-Aware Robot Motion and Impact Evaluation

**arXiv ID:** 2612.28982 | [PDF](https://arxiv.org/pdf/2612.28982v1)

**作者:** Chaoyue Fei `[一作]`, Greet Van de Perre `[通讯]`

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Physics Related`

为了解决平均反射质量（MRM）在秩亏或受约束机器人构型中的局限——即在不可达方向或与任务无关的方向主导平均值、且反射质量无界会导致 MRM 发散的情况下——作者提出了广义平均反射质量（GMRM），这是一种维度自适应的度量指标，它在可达子空间或任务指定子空间上对反射质量取平均。GMRM 在满秩三维任务空间中可退化为 MRM，并在一维和二维子空间下具有闭式表达式。在 SCARA 机械臂的全零构型处（其平移雅可比矩阵的秩为 2），GMRM 为有限值 1.04 kg，而 MRM 则发散。在 Franka Panda 机械臂上，GMRM 优化在所选子空间内降低了反射质量，同时使该子空间之外的反射质量增大。硬件实验进一步表明，GMRM 能够支持基于反射质量的运动优化与控制，说明了使评估子空间与预期接触方向相对齐的重要性。

---

## 775. Molecularizing Modern AI Models

**arXiv ID:** 2612.28996 | [PDF](https://arxiv.org/pdf/2612.28996v1)

**作者:** Toshiaki Koike-Akino `[一作]` `[通讯]` (Mitsubishi Electric Research Laboratories), Toshiaki Koike-Akino (Mitsubishi Electric Research Laboratories)

**关键词:** `Emerging Technologies` `Computational Efficiency` `Neural Architecture Search` `Optimization` `Transformer` `Large Language Model` `Text`

现代神经网络并非为资源受限的分子基底而设计，本文提出了"分子化"（molecularization）这一学习与编译相结合的转换方法，可将预训练的神经模块转化为资源感知的分子程序。该方法包含若干阶段：由分子化后的学生网络适配非理想的生化基元；通过分子架构搜索（MAS）在编译器级资源预算下提出候选结构；由独立的验证划分在MAS结果与匹配的基于显著性（saliency）的候选之间进行选择；随后进行硬性承诺（hard commitment）并进入恢复阶段；最终将所承诺的程序逐级下推至自主的CRN/DSD/DNA执行。在0.6B、1.7B和4B规模的Qwen3模型上，一套单一的冻结协议覆盖27个模型—预算操作点，相对于事后评估预言机（oracle）实现了零选择器遗憾，仅在1.7B的极端预算下出现两次偏离MAS的切换；冻结的WikiText选择结果在全部六个仅用于评估的LAMBADA探测点上也与事后候选预言机相一致。通过匹配的SmolLM2消融实验，作者分离出基底适配与承诺后恢复各自的贡献，并表明"适配—承诺—恢复"原则可超越Transformer迁移至Mamba架构。该编译器还可将分阶段模块进一步下推为一锅法（one-pot）DSD/DNA控制，其中基于序列解析的质量作用模拟量化了自主时钟执行的代价。总体而言，作者认为分子化是对任务保真度、分子资源用量、结构与自主性的联合优化，而非将化学过程视为后处理步骤。

---

## 776. Your Large Vision-Language Model Already Knows How to Localize Changes

**arXiv ID:** 2612.28977 | [PDF](https://arxiv.org/pdf/2612.28977v1)

**作者:** Jae-Woo Kim `[一作]` (Gwangju Institute of Science and Technology), Ue-Hwan Kim `[通讯]` (Gwangju Institute of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Explainability and Interpretability` `Segmentation` `Transformer` `Vision Language Model` `Image` `Multimodality`

视觉变化理解要求既能精确定位变化位置，又能对其进行语义描述，而现有方法通常只能实现其中一项：大型视觉语言模型（LVLM）擅长描述变化却难以精确定位，而仅面向定位的方法虽能准确识别变化位置，却缺乏描述变化语义内容的能力。为弥合这一差距，作者考察了冻结状态下的LVLM中的注意力头表示，发现极小一部分注意力头（不超过全部注意力头的0.7%）已经编码了蕴含变化信息的空间证据。这些注意力头是通过衡量其注意力之和相对于未变化自参考基线的偏差，以及其在图像两个方向上的空间一致性来识别的。尽管这些头的选取过程未使用任何像素级监督，它们所产生的响应却与真实变化位置高度吻合。作者进一步利用从冻结视觉编码器中提取的语义相似度，将这些注意力头的注意力进行扩散，生成稳定的变化图，从而支持有效的SAM细化。在多个变化定位基准上的大量实验表明，这一无需训练的框架显著超越了基于LVLM的基线方法，并与专门的定位方法相当，说明LVLM内部存在一种固有的、以特定注意力模式编码的空间变化理解能力，当其与世界知识和描述能力相结合时，即可实现全面且可泛化的变化理解。

---

## 777. Stability of deep test-time-training memories: divergence and silent collapse

**arXiv ID:** 2612.29065 | [PDF](https://arxiv.org/pdf/2612.29065v1)

**作者:** Joseph Léger `[一作]` (CentraleSupélec), Qianli Xu `[通讯]` (A*STAR)

**关键词:** `Machine Learning` `Optimization` `Meta Learning` `Representation Learning` `Transformer` `Large Language Model` `Sequential` `Text`

本文研究了测试时训练记忆（test-time-training memories）的稳定性——该机制由 Titans 和 ATLAS 推广，其做法是在每个新 token 处依据预测误差执行梯度更新，将过往上下文存储在一个小型神经网络的权重中——并填补了此类记忆本身即为深度网络时缺乏任何已确立稳定性条件的空白。作者考察了两种彼此独立的实现，分别是他们自己的实现和使用最广泛的开源实现，并识别出两种截然不同的失效模式。第一种是发散：内部损失的曲率依赖于记忆自身的权重，因此当权重增大时曲率随之增大，形成失控的正反馈循环，在单次前向传播内就把权重推向无穷；作者表明，限制每次写入的规模并保持正的遗忘率可以防止这一现象，而仅对写入做正交化却不限制其规模则不足以奏效。第二种失效模式是无声坍缩：记忆的数值仍保持有限，但随着写入不断收敛到同一方向、状态只使用其维度中的一小部分，记忆的表示多样性丧失；这种坍缩是在训练过程中习得的，且发生时预测损失并无任何明显变化，却会削弱记忆在长序列上存储键值对的能力。作者指出，预测损失既不能指示发散也不能指示坍缩，但记忆状态的秩可以指示坍缩，代价是一次奇异值分解。

---

## 778. PEAR-Go: Learning to Use Robots Efficiently

**arXiv ID:** 2612.29072 | [PDF](https://arxiv.org/pdf/2612.29072v1)

**作者:** Zigeng Chen `[一作]` (National University of Singapore), Xinchao Wang `[通讯]` (National University of Singapore)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Transformer` `Reinforcement Learning` `Agentic AI` `Chain-of-Thought` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

使用通用推理模型来控制机器人的机器人智能体（RUAs）可以通过基于二元成功奖励的强化学习进行有效训练，但这种方式成本高昂。作者将这一成本归因于二元奖励的两个局限：它既无法区分接近成功的失败与毫无进展的失败，也无法区分以简短推理达成的成功与需要冗长推理的成功。为解决这两个问题，他们提出了 PEAR-Go，一种后训练方法，引入了原子任务训练（Atomic-Task Training），将演示拆分为简短且可验证的子任务，从而对接近成功的情况提供更细粒度的反馈；以及思考额度奖励（Thinking Allowance Reward），仅在推理超出每轮额度时对成功进行折扣，从而抑制不必要的冗长思维链。在推理阶段，动作感知上下文丢弃（Action-aware Context Dropping）通过从上下文中移除已完成子任务的推理轨迹和图像进一步降低成本。在 LIBERO 基准上，PEAR-Go 将训练成本降低了 80% 以上，推理 token 成本降低了 78%，同时将成功率从 73.4% 提升至 76.5%；在零样本 RoboLab 基准上，它将推理 token 成本降低了 80%，同时将成功率从 20.4% 提升至 26.8%。

---

## 779. CryptoBench-SC: A Benchmark for Verifiable Evaluation of Agents in Symmetric Cryptanalysis

**arXiv ID:** 2612.29063 | [PDF](https://arxiv.org/pdf/2612.29063v1)

**作者:** Pengyuan Wang `[一作]` (Xidian University), Yulong Shen `[通讯]` (Xidian University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文提出了 CryptoBench-SC,一个基于可验证执行的基准测试,用于评估智能体在对称密码分析方面的能力,旨在解决当前研究缺乏对研究级任务的系统性覆盖,以及难以验证建模、求解与验证产物能否共同支撑某一给定结论的问题。该基准包含 170 项任务,取自公开论文、补充材料及作者源代码,通过约束式实例化与自包含重构(设定明确边界)构建,并通过重计算、独立工具重放与专家交叉评审加以验证,从而确立参考结论与任务专属验证器。其关键方法学贡献是"轨迹到证据"(Trajectory-to-Evidence,T2E)评估框架:该框架从消息、命令、工具结果、求解器日志与文件产物中提取可追溯证据,进而检验这些证据及其相互关系是否满足确立各结论所需的条件,并对最终答案与过程证据分别进行评估,而不要求智能体复现固定的求解路径。作者评估了六种主流模型与四种主流智能体框架的 24 种组合,发现即便表现最好的组合也仅在 37.1% 的任务上实现可验证完成,而在边界推导与证明类任务上的表现尤为有限,平均完成率仅为 29.3%。这些结果表明,在执行搜索与计算和得出有充分支撑的分析性结论之间仍存在显著差距,这凸显出它是密码分析研究中智能体面临的一项关键挑战。

---

## 780. Robust Collaborative Perception for Smart Cities and Low-Altitude Economy

**arXiv ID:** 2612.29032 | [PDF](https://arxiv.org/pdf/2612.29032v1)

**作者:** Zhengru Fang `[一作]` `[通讯]` (City University of Hong Kong), Zhengru Fang (City University of Hong Kong)

**关键词:** `Networking and Internet Architecture` `Object Detection` `Autonomous Driving` `Compression` `Optimization` `Computational Efficiency` `Robotic Intelligence` `Representation Learning` `Auto Encoder` `Simultaneous Localization and Mapping` `Image` `Video` `Multimodality`

本论文研究了在带宽受限、信道时变以及边缘资源有限的条件下，如何为车辆、移动机器人和无人机部署协同感知系统这一挑战，并围绕三个核心问题组织其研究工作：谁应参与协同、应传输什么内容、以及何时进行传输。在协同参与者选择方面，本文提出了优先级感知的协同感知框架（PACP），该框架融合了视角感知选择、带宽分配与自适应压缩，在降低通信开销的同时将感知精度最高提升了41.5%。在确定各相机应传输何种内容方面，本文提出了优先级信息瓶颈（PIB）方法，将感知覆盖范围与信道质量纳入特征压缩过程，相比标准编解码器实现了82%的通信开销降低和17.8%的精度提升。针对传输时机问题，本文提出了鲁棒自适应协同感知方法（R-ACP），通过感知目标年龄（Age of Perceived Targets）度量、基于重识别的自标定以及鲁棒融合机制，综合考虑数据新鲜度、标定漂移与信道可靠性，在恶劣信道条件下将标定精度提升89.4%、感知精度提升25.5%，同时降低通信开销51.4%。该框架进一步扩展应用于低空经济中GPS受限场景下的空中定位问题，其中正交约束变分信息瓶颈用于消除跨视角冗余，拆分计算则在无人机端编码与边缘端定位之间实现负载均衡；无人机实验在低于10 KB/s的码率下实现了优于10米的定位精度，相比原始变分信息瓶颈方法降低定位误差42.1%，相比WebP编码降低62.6%。在车辆、多相机系统、移动机器人和无人机平台上开展的硬件评估共同表明，本文方法能够在无线边缘实现鲁棒且资源高效的协同感知。

---

## 781. MemDirector: Instance-Conditioned Policy Routing for Adaptive Long-Term Memory Management

**arXiv ID:** 2612.29028 | [PDF](https://arxiv.org/pdf/2612.29028v1)

**作者:** Yukai Wu `[一作]` (Beijing Jiaotong University), Kunlun He `[通讯]` (Chinese People's Liberation Army General Hospital)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Benchmark`

长期记忆系统使大语言模型智能体能够在长时间交互中保留并复用信息，但现有方法通常依赖针对特定场景的提示工程以及人工配置的工作流，一旦记忆特性与任务需求发生变化就必须反复重新设计。为解决这一问题，作者将长期记忆管理形式化为在可执行决策的共享空间上进行实例条件化的策略特化，并提出了 MemDirector——一个将共享记忆执行流水线与可学习策略路由器相耦合的自适应框架。该路由器以记忆上下文和下游问题为条件，选择一个结构化技能，用以规定写入偏好、冲突策略、主题策略、检索模式、融合策略和回答策略，其中每个组成部分都被派发至相应的流水线阶段，实现有限且可验证的控制，而非自由形式的指令。共享执行流水线将信息表示为分面记忆单元（Faceted Memory Units），并通过持久化的主主题与次主题链接来组织相关或相互冲突的单元，为不同的技能配置提供统一的底层基础。由于最优技能并无直接标注，路由器先以按效用排序的教师示范进行初始化，再通过 GRPO 进一步优化，以端到端问答效用和格式合规性作为奖励。在完整的 120 行 MemoryAgentBench 测试集上，MemDirector 使用统一的、与数据来源无关的提示，在十个数据来源中的七个上取得了最佳性能，宏平均分达 0.450，比最强的可复现系统级基线高出 17.5 个百分点。

---

## 782. What Does Logit Distillation Preserve in Pre-Trained Class-Incremental Learning?

**arXiv ID:** 2612.29026 | [PDF](https://arxiv.org/pdf/2612.29026v1)

**作者:** Chaofan Pan `[一作]` (Southwestern University of Finance and Economics), Xin Yang `[通讯]` (Southwestern University of Finance and Economics)

**关键词:** `Machine Learning` `Classification` `Knowledge Distillation`

本文研究了在类增量学习中，当存储logit重放丢弃样本被缓存时尚未观测到的类别所对应的输出坐标、仅在已见类别上进行知识蒸馏时，究竟保留或损失了什么。作者表明，这一看似无害的简化并非中性：移除未见类别的坐标始终会促进新类别的获取，但其对最终精度的净效应会随训练设置的不同而反转。仅仅放大掩蔽蒸馏梯度以匹配完整梯度的幅度，并不能恢复完整蒸馏的精度，且残余损失主要集中在任务间的判别上，而非任务内部。通过局部梯度探测和部分恢复实验，作者发现许多被省略的坐标实际上对应于在该样本被存储之后才学到的类别，因此约束它们会限制后续任务所依赖的参数更新；仅恢复这些后学类别的坐标，无论掩蔽是降低还是提高精度，都能重现大部分掩蔽效应，而恢复仍未见类别的坐标影响则小得多。此外，对于未经事后偏置校正评估的分类器，在温度缩放的KL蒸馏、模拟扩展分类头的仅已见类别交叉熵以及慢学习器微调下，任务内精度与全类别精度之间的差距会扩大，由此得出结论：存储logit约束以标量梯度强度本身无法解释的方式塑造了跨任务判别能力，其价值取决于它们限制了哪些具体的参数更新，而非约束的强度有多大。

---

## 783. TaiJi-Ens: Global medium-range ensemble forecasts learned directly from multi-model deterministic forecasts

**arXiv ID:** 2612.29022 | [PDF](https://arxiv.org/pdf/2612.29022v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computational Engineering, Finance, and Science` `Generation` `Data Synthesis` `Optimization` `Time Series` `Physics Related`

TaiJi-Ens是一个将太极（TaiJi）多模型确定性预报——即融合基于物理机制与数据驱动的全球模型的预报系统——转化为32成员全球集合预报情景的系统，预报时效可延伸十天，且无需额外的模式积分。传统集合预报系统通常通过扰动初始状态、模式物理过程或随机输入，并为每个成员分别积分预报模式；与之不同，TaiJi-Ens基于一年的历史预报误差，跨变量、网格位置和预报时效联合学习预报分布，并以单步方式直接为各成员赋值，使每个成员在整个预报期内都构成一个前后一致的全球情景。在2020年144个匹配的初始场上进行评估（模型使用2018年数据训练、2019年数据进行校准）后，TaiJi-Ens在160项"变量—时效"对比中有159项取得了低于生成式GenCast集合预报的公平连续分级概率评分（fair CRPS），并在全部160项对比中均优于业务运行的ECMWF集合预报。相对GenCast的中位优势在第1天为10.5%，在第10天为2.4%。这些优势同样体现在区域平均、多日平均以及覆盖5,344座风电场汇集的风电预报上；此外，72小时内的强风预报在所考察的所有成本—损失比下均展现出比ECMWF集合预报更高的决策价值。

---

## 784. Streamlining Reviewers' Efforts: Confidence-Stratified Acceptance Prediction for Peer Review

**arXiv ID:** 2612.29014 | [PDF](https://arxiv.org/pdf/2612.29014v1)

**作者:** Feng He `[一作]` (University of Sheffield), Zhixue Zhao `[通讯]` (University of Sheffield)

**关键词:** `Artificial Intelligence` `Classification` `Knowledge Distillation` `Data-Centric Learning` `Transformer` `Large Language Model` `Vision Language Model` `Text` `Image` `Multimodality`

AI会议投稿量的快速增长激发了人们对AI辅助审稿系统的关注。已有工作多聚焦于生成审稿意见和论文摘要，而本文则致力于直接预测同行评审的录用结果，这一任务需要对包含文本论证与视觉证据的复杂长上下文稿件进行推理。作者提出了PaperPred框架，该框架通过交错图文序列化（Interleaved Figure-Text Serialization）将图表蒸馏为结构化的文本替身，从而引入视觉证据；并进一步提出将词汇解耦标签损失（Vocabulary-Decoupled Label Loss）与录用边界重加权（Acceptance Boundary Reweighting）相结合的训练目标，通过将学习重点集中于最脆弱的决策区域来应对处于录用边界论文中固有的标签噪声问题。在ICLR投稿数据上的实验表明，PaperPred始终优于纯文本骨干模型、强大的端到端视觉语言模型以及此前的最优方法，在类别平衡的ICLR数据集上取得了81.3%的平均准确率。基于置信度的分层分析显示，模型的高置信度预测与正确性高度相关，在最高置信度层级中达到了94.6%的精确率，同时覆盖了相当比例的决策样本，这表明PaperPred能够可靠地识别出强弱投稿，并有望通过将人力集中于模糊案例来减轻审稿人的工作负担。

---

## 785. MultiProjHD: Projection-Aligned Unsupervised HDC Ensembles for Efficient Edge Inference

**arXiv ID:** 2612.29011 | [PDF](https://arxiv.org/pdf/2612.29011v1)

**作者:** Siddharth Sharma `[一作]` (University of California San Diego), Flavio Ponzina `[通讯]` (San Diego State University)

**关键词:** `Machine Learning` `Classification` `Computational Efficiency` `Representation Learning`

嵌入式系统常常需要在资源受限的条件下从无标签数据中学习，尽管超维计算（HDC）非常适合这一场景，但现有的无监督HDC方法聚类精度有限。集成学习能够提升鲁棒性，然而融合无监督HDC集成模型十分困难，因为独立训练的聚类结果缺乏基于标签的对应关系，且可能位于不同的投影超空间中。为解决这一问题，本文提出了MultiProjHD方法，该方法将自助采样与各学习器专属的随机投影相结合，并通过投影对齐将各学习器映射到统一的HDC空间，随后进行集成器内部与集成器之间的质心整合。在五个数据集上的实验表明，MultiProjHD的聚类精度相比现有无监督HDC基线最高提升8%，同时将保留的集成质心数量减少最多7.7倍，且所得模型在部署时无需保留完整集成，仍可保持单模型推理。

---

## 786. Multi-Part Triplane-based Gaussian Splatting for Efficient Articulable Object Modeling

**arXiv ID:** 2612.29009 | [PDF](https://arxiv.org/pdf/2612.29009v1)

**作者:** Pingping Cai `[一作]` (Dolby Laboratories), Guan-Ming Su `[通讯]` (Dolby Laboratories)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Optimization` `Computational Efficiency` `Gaussian Splatting` `Image`

本文研究了从多状态、多视角图像中对可 Articulate（可动）物体进行建模的难题，现有的三维高斯泼溅方法主要面向静态场景设计，在可控的部件级运动表达和紧凑模型尺寸方面难以应对该任务，尤其对于具有多部件结构、跨状态遮挡和混合关节类型的真实物体而言更为困难。作者提出了基于多部件三平面的高斯泼溅方法（MP-TVGS），该方法利用三平面表示以提升效率，在规范空间中学习锚点和三平面特征，并通过显式的逐部件正向运动学将该规范表示与运动解耦，从而生成各种运动状态。这一设计旨在缓解运动过程中的特征不一致问题，并对旋转关节和移动关节均支持稳定优化，同时引入额外的正则化损失以促使关节位置具有语义意义并保持几何一致性。该框架以端到端方式联合优化外观、几何和运动参数，最终生成结构上可解释、可直接用于运动控制的紧凑表示。

---

## 787. Universal Bandwidth Bounds for Linear Code Conversion in the Global Merge Regime

**arXiv ID:** 2612.28986 | [PDF](https://arxiv.org/pdf/2612.28986v1)

**作者:** Songping Ge `[一作]` (Southwest Jiaotong University), Stanislav Kruglik `[通讯]` (Technical University of Denmark)

**关键词:** `Information Theory` `Compression` `Optimization`

本文研究了在全局合并模式下运行的分布式存储系统中线性码转换的下界转换带宽问题，其中多个初始码字被合并为单个最终码字。带宽以从初始节点传输的数据总量和写入新节点的数据总量来衡量。作者首先利用信息论论证和节点划分方法推导出适用于任意线性码的通用下界，随后基于阵列码的块广义汉明重量推导出阵列码的带宽下界。所推导的下界能够恢复已知的标量线性码访问代价下界，并可以改进已知的MDS阵列码带宽下界。

---

## 788. Agentic Behavioral Perception with SubtleLens: Evolving Harnesses for Nonverbal Shifts in Dyadic Interaction

**arXiv ID:** 2612.29005 | [PDF](https://arxiv.org/pdf/2612.29005v1)

**作者:** Junjie Chen `[一作]` (Hefei University of Technology), Meng Wang `[通讯]` (Hefei University of Technology)

**关键词:** `Computation and Language` `Anomaly Detection` `Explainability and Interpretability` `Computational Efficiency` `Data-Centric Learning` `Meta Learning` `Large Language Model` `Agentic AI` `Prompt Engineering` `Video` `Text` `Audio` `Multimodality` `Benchmark`

本文聚焦于捕捉面对面交谈中未被言明的意义这一难题——这类意义往往通过转瞬即逝的非言语变化显现出来，即在双人互动情境中，视觉或声音上短暂偏离个体自身基线的表现，而以往将行为视为固定标签分类或通用视频问答的研究范式无法捕捉此类信号。作者提出"智能体式行为感知"（Agentic Behavioral Perception），将行为观察重新界定为针对完整双人交互流的主动的、基于情境的探究过程，并据此构建了DyadKit——一个面向双人视频的多模态抽取与查询引擎，以及SubtleLens——一个用于测试框架（harness）演化的受控实验平台。在多个成本效益较优的前沿大语言模型上、于留出对话数据上的实验表明：无引导的智能体与同伴的判断一致性远高于与人类的一致性，遗漏了大部分人类的变化信号；而在无引导条件下暴露全部多模态信号，并未能使归因效果超越仅使用视频的情形，不过仅使用运动线索仍能保留大部分视频时序召回能力。在受控演化设置下，一个"编辑者"可协同演化简洁的指引规则与Python工具，从而同时提升发现与归因能力；在单一基础模型上演化出的冻结测试框架可零样本迁移至留出模型家族，并同时改善对第三人变化以及隐藏的私密自我报告的检测。演化得到的工作流统一了检测器的使用与视觉批处理，而宽泛的变化发现与严格预算下的显著性排序仍是尚未解决的开放挑战。

---

## 789. An FPRAS for no-broken-circuit bases of matroids

**arXiv ID:** 2612.28979 | [PDF](https://arxiv.org/pdf/2612.28979v1)

**作者:** Heng Guo `[一作]` (University of Edinburgh), Giorgos Mousa `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文证明了在一个秩为 r 的有序无环拟阵的无断路基（no-broken-circuit bases）上的上下行走（down-up walk）具有谱隙 Ω(r⁻³)。通过一个自归约论证，该谱隙结果给出了一个完全多项式随机近似方案（FPRAS），用于计算由独立谕示（independence oracle）给出的拟阵的无断路基的数量。作为直接推论，作者获得了计算图的无环定向数量的 FPRAS。

---

## 790. SGNet: A Scan-then-Gaze Network for Efficient Moving Object Detection in Satellite Videos

**arXiv ID:** 2612.28988 | [PDF](https://arxiv.org/pdf/2612.28988v1)

**作者:** Hongge Li `[一作]` (National University of Defense Technology), Nuo Chen `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Computational Efficiency` `Video`

卫星视频中的运动目标检测由于目标尺寸小、场景尺度大以及背景杂乱复杂而极具挑战性，现有方法通常对整段视频进行密集处理，将计算资源浪费在不存在运动目标的大片背景区域上。针对这一问题，作者提出了SGNet——一种受人眼视觉系统启发的"先扫描后注视"网络，通过两个阶段实现高效的由密到疏的时空建模。在第一阶段，SGNet模拟视网膜杆状细胞所实现的外周视觉，执行粗粒度扫描步骤，快速定位潜在目标区域，将密集特征转化为稀疏特征，从而舍弃大量背景区域。在第二阶段，SGNet模拟视网膜锥状细胞所实现的中央凹视觉，对稀疏特征进行细粒度注视，并采用轨迹聚合注意力（TAA）模块，沿相邻帧构成的短时轨迹聚合特征，以提升目标与背景杂波之间以及不同目标之间的可分性。在VISO和SDM-Car数据集上的大量实验表明，与现有方法相比，SGNet在检测精度和推理效率方面均表现更优。

---

## 791. Cov-EPLB: Covariance-Aware Expert Parallel Load Balancing

**arXiv ID:** 2612.28972 | [PDF](https://arxiv.org/pdf/2612.28972v1)

**作者:** Ziqi Yin `[一作]` (Nanyang Technological University), Bin Cui `[通讯]` (Peking University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

本文研究了稀疏混合专家（Mixture-of-Experts）大语言模型在专家并行中出现的瞬时掉队（straggler）GPU 问题，指出现有方法仅均衡各 rank 的长期平均负载，而忽略了二阶的逐步波动。通过对真实 Inkling-FP8 与 DeepSeek-V4.1-Flash 服务轨迹的跨 rank 负载方差进行分解，作者观察到总失衡的绝大部分源自二阶波动：同一 GPU 上被共同激活的专家会同时触发，从而在某一步造成掉队，而在另一步却处于空闲状态。为此，作者提出了协方差感知的专家并行负载均衡方法（Cov-EPLB），通过两种机制直接最小化跨 rank 总方差：在模型加载阶段，它利用共享的跨层路由子空间从 checkpoint 的路由权重预测专家相关性，并对专家权重进行重排，且不带来任何服务开销；在运行阶段，它通过跟踪共同激活代价执行在线专家交换，仅当方差降低幅度超过统计噪声阈值时才在 GPU 之间互换专家对。在 8 块 NVIDIA B200 GPU 上，Cov-EPLB 在无额外显存开销的情况下取得了接近最优（oracle）的性能。本文附有 vLLM PR #71797 及相应的 vLLM 博客文章。

---

## 792. Bless Me, for I Have OSINT: A Multi-Source Data Set of Bilingual Cybersecurity News Articles with LLM-Extracted Named Entities

**arXiv ID:** 2612.28960 | [PDF](https://arxiv.org/pdf/2612.28960v1)

**作者:** Max Landauer `[一作]` (Austrian Institute of Technology), Markus Wurzenberger `[通讯]` (Austrian Institute of Technology)

**关键词:** `Cryptography and Security` `Data-Centric Learning` `Classification` `Recognition` `Transformer` `Large Language Model` `Text` `Benchmark`

本文针对网络安全分析中开源情报数据量不断增长、依赖人工处理的难题，推出了 AIT OSINT 2025——一个公开可用的数据集，包含在一年时间内从 117 个 RSS 源收集的 55,746 篇德语和英语新闻文章。该数据集涵盖文章内容与元数据，并附有语言标签、抽取出的攻击指标（IoCs），以及由三种不同大语言模型识别出的命名实体。对这三个大语言模型的比较显示，对于被共同识别出的实体，其在实体类型分类上的平均一致率为 95.8%；对于相似度最高的模型对，其在整体实体识别与分类上的一致率为 70.5%。作者通过一系列示例性分析展示了该数据集的实用价值，分析内容涉及漏洞新闻的报道情况、地理分布、文章聚类、实体共现以及时序突发等，从而将其定位为可支持面向网络安全应用的自然语言处理驱动的信息抽取、分组与摘要任务的资源。

---

## 793. SceneRoll: Stable Unbounded 3D Gaussian Scene Generation with Diffusion Forcing

**arXiv ID:** 2612.29054 | [PDF](https://arxiv.org/pdf/2612.29054v1)

**作者:** Leo Keber `[一作]` (Technical University of Munich), Yu Chi `[通讯]` (Technical University of Munich)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Diffusion model` `Gaussian Splatting` `Image`

SceneRoll 针对大规模三维场景生成中的误差传播问题展开研究。现有方法在生成每个新窗口时都以其之前已生成且保持固定的内容作为条件，因此无法纠正早期窗口中的错误，而这些错误会不断向后传播。所提出的方法将扩散强制（Diffusion Forcing）应用于三维高斯场景的稠密潜空间画布，通过为每个词元分配独立的噪声水平，使重叠区域能够保持部分含噪状态，从而在生成新窗口的同时仍可对已有内容进行细化。为支持这一机制，作者引入了波前采样器（wavefront sampler），以每个窗口恒定恒定的开销遍历整个场景，并提出了一种名为波前强制（Wavefront Forcing）的训练方案，使训练阶段所见的噪声水平与采样器实际遇到的噪声水平相匹配。由此，单一模型即可支持无条件生成、场景补全和场景扩展。通过大量实验，作者报告称 SceneRoll 在视觉质量上显著优于先前方法，且在距初始窗口的评估距离范围内大幅降低了漂移。

---

## 794. Robuster SAM: Robustifying Segment Anything through Attack-Conditioned Low-Rank Capacity Allocation

**arXiv ID:** 2612.29075 | [PDF](https://arxiv.org/pdf/2612.29075v1)

**作者:** Qi Song `[一作]` (Hong Kong Baptist University), Renjie Wan `[通讯]` (Hong Kong Baptist University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Adversarial Attack` `Computational Efficiency` `Safty and Privacy` `Transformer` `Image` `Benchmark`

分段任意模型（SAM）尽管在零样本可提示分割方面表现强劲，却仍易受白盒对抗扰动的影响，而对整个模型进行对抗训练不仅计算代价高昂，还可能损害使SAM具备广泛适用性的通用表征。传统的低秩适配（LoRA）提供了一种参数高效的替代方案，但它在所有被适配的层上采用统一的秩，忽略了SAM图像编码器各通路之间非均匀的脆弱性差异。为此，作者提出了Robuster SAM，一种参数高效的防御方法，依据各编码器通路的对抗敏感度来分配LoRA容量：给定对抗样本，通过各通路激活值与损失梯度之间的交互作用来估计其对分割损失的贡献，贡献较大的通路获得较大的LoRA秩，而敏感度较低的通路获得较小的秩。SAM的原始权重保持冻结，仅通过对抗训练优化所得到的混合秩适配器。在三个分割数据集上针对多种自适应攻击的实验表明，Robuster SAM在保持良好可训练参数预算的同时提升了白盒鲁棒性，而在14个干净零样本基准上的评估显示其具备有竞争力的干净框提示分割性能。与统一秩LoRA的对比以及受控的通路消融实验进一步证实，所识别出的脆弱性层级为鲁棒适配容量的分配提供了有效依据。

---

## 795. daVinci-Searcher: Eliciting Deep Research Capabilities Data Efficiently

**arXiv ID:** 2612.29038 | [PDF](https://arxiv.org/pdf/2612.29038v1)

**作者:** Yikun Wang `[一作]` (Fudan University), Pengfei Liu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computation and Language` `Data Synthesis` `Data-Centric Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text` `Sequential` `Benchmark`

本文研究仅通过监督微调，一小部分高质量轨迹能否高效地激发强大的深度研究能力。作者提出了 daVinci-Searcher，它将一个基于维基数据（Wikidata）的任务合成流水线与一种循环感知的轨迹过滤机制相结合：前者利用混淆实体和跨实体约束来构建具有挑战性且可验证的多实体问题，以控制难度并促使模型进行持续检索；后者以每轮推理的最大长度作为检测教师轨迹中循环推理的代理指标——即过长的助手轮次在反复重述相同假设而无实质进展——并辅以外部评审模型的评估。作者发现，在 4B 和 35B 学生模型上，2,000 条训练轨迹是一个实用的最优规模，进一步扩展数据并未带来一致的收益。其 35B 智能体在 BrowseComp 上取得 66.4%，在 BrowseComp-zh 上取得 60.8%，并在六个研究基准上取得 62.8% 的宏平均成绩，优于使用相同骨干网络但在规模大得多的 S1-DR 和 Red-Searcher 数据集上微调得到的模型，表明经过精心筛选的高质量轨迹在深度研究任务上可以超越规模大得多的训练集。

---

## 796. NePO: Matrix-Free Multilevel Preconditioning and Learned Optimization for Injective Surface Parameterization

**arXiv ID:** 2612.29053 | [PDF](https://arxiv.org/pdf/2612.29053v1)

**作者:** Leyi Zhu `[一作]` `[通讯]` (Independent Researcher), Leyi Zhu (Independent Researcher)

**关键词:** `Graphics` `Optimization` `Computational Efficiency` `Graph Neural Network` `Mesh` `Graph`

本研究聚焦于低畸变曲面参数化这一难题：标准的基于CPU的求解器（如SLIM与Composite Majorization）面临超线性的填充量增长问题（随网格分辨率呈O(N^1.5–N^2)），而现有的无矩阵GPU替代方案（如对角牛顿步、L-BFGS以及1-hop图神经优化器）虽然每次迭代仅需O(N)时间，但在曲面上收敛缓慢，原因在于Tutte坍缩三角形导致的剧烈局部刚性跳变（约10^16），以及在使用1-hop模板时低频误差沿大网格直径扩散缓慢。作者提出了一个无矩阵的多层框架，包含两个互补组件：接缝三角形对角Galerkin BPX预条件器，以及NePO（神经参数化优化器）——一种无监督学习的多重网格优化器，仅在小规模合成网格（14×14至38×38，面数不超过2.7K）上训练。在分片常数簇延拓下，有限元梯度的平移不变性可消去每一个内部三角形，从而将P^T H_FEM P在所有层级上的精确2×2块对角结构简化为仅在接缝三角形上进行的O(F)次散射加法，无需任何稀疏矩阵，也不存在内部簇剪切。NePO融合了中值尺度的H^{-1/2}白化、径向asinh压缩、SO(2)等变V循环块、逐顶点反演截断（Local-LIT）以及方向性边界截断（Planar-DAT），最终得到一个参数量为113.7K的模型，训练耗时823秒，并可在未见过的真实网格、ARAP畸变和折叠解缠任务上实现零样本泛化。

---

## 797. HyperBeam: Codebook-based beamforming for NextG networks

**arXiv ID:** 2612.29033 | [PDF](https://arxiv.org/pdf/2612.29033v1)

**作者:** Drake Lovelady `[一作]` (San Diego State University), Flavio Ponzina `[通讯]` (San Diego State University)

**关键词:** `Machine Learning` `Classification` `Computational Efficiency` `Convolutional Neural Network` `Recurrent Neural Network` `Transformer` `Tabular` `Sequential`

现有面向下一代地面与非地面网络的神经波束管理方法，由于存在时延、内存访问和推理能耗方面的开销，对边缘和星载平台而言代价较高。本文提出 HyperBeam，一种基于超维计算（HDC）的数字化码本波束成形框架，该框架利用傅里叶特征编码将雷达、信道或通信特征编码为高维向量，学习波束类别原型，并通过对所学码本表示的联想搜索完成波束选择。在地面 6G 和卫星波束成形数据集上与多层感知机（MLP）、卷积神经网络（CNN）、长短期记忆网络（LSTM）以及基于 Transformer 的基线模型进行对比评估，HyperBeam 的平均 Top-1 准确率与最强的深度学习基线相差在 2% 以内，同时平均 Top-5 准确率提升超过 1%，而仅需 132 KB 内存，并使 CPU/GPU 上的波束决策时延改善 28 至 2465 倍。尽管偶尔会出现波束索引错误，该框架仅造成 0.097 b/s/Hz 的平均速率损失，与最强的神经基线相当。作者进一步通过 ONNX/QNN 将完整推理图映射至高通骁龙 X Elite 的 Hexagon NPU，展示了加速器兼容性，在无 CPU 回退的情况下实现 53 微秒的推理时延，表明 HDC 底层的规则向量运算非常适合商用推理加速器和实时边缘波束成形应用。

---

## 798. ForceLab: A Benchmark for Exploring Force Integration in Contact-Rich Manipulation

**arXiv ID:** 2612.28978 | [PDF](https://arxiv.org/pdf/2612.28978v1)

**作者:** Linqi Han `[一作]` (Tianjin University), Jianye Hao `[通讯]` (Tianjin University)

**关键词:** `Robotics` `Robotic Intelligence` `Mixture of Experts` `Vision-Language-Action Model` `Diffusion model` `Multimodality` `Sequential` `Benchmark`

由于现有研究在观测与控制设定上各不相同，不同策略如何在富接触操作中融合力与力矩反馈难以进行横向比较。为此，本文提出了 ForceLab——一个包含八项任务的仿真基准，涵盖稳定抓持、接触感知与调节、约束装配以及持续滑动接触，并统一了视觉、力/力矩与动作接口，同时匹配了演示数据、训练开销与评测协议。作者比较了多种力编码与融合架构，并考察了力历史信息的作用，发现在四项代表性任务上，力感知型专家混合（mixture-of-experts）融合架构取得了最高的平均成功率与最优的接触过程指标。在架构固定的情况下，提供多步力输入相比单步力输入可将八项任务的平均成功率提升 11.50 个百分点。此外，当为 Diffusion Policy（一种视觉-动作策略）和 GR00T N1.7（一种视觉-语言-动作模型）加入力融合后，其八项任务平均成功率相比无力反馈的基线分别提升了 24.38 和 23.50 个百分点。该基准与代码已公开发布，可作为可复用的测试平台，用于探索和评估多种接触条件下的力融合方法。

---

## 799. JUMEAU: Joint Diffusion for Map-Ego Alignment in Urban Scene Generation

**arXiv ID:** 2612.29057 | [PDF](https://arxiv.org/pdf/2612.29057v1)

**作者:** Thang-Anh-Quan Nguyen `[一作]` (Noah's Ark, Huawei Paris Research Center), Roland Brémond `[通讯]` (COSYS, Gustave Eiffel University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Autonomous Driving` `Transformer` `Diffusion model` `Image` `Video` `Multimodality`

城市驾驶视频生成的扩散模型通常依赖于预定义的地图布局，这限制了其合成新场景的能力。为解决这一问题，本文提出了JUMEAU，一个用于联合生成地图布局与透视驾驶视频的统一框架。该方法引入了一种新颖的鸟瞰图地图表示，能够编码道路几何结构、场景布局以及动态智能体属性，从而提供空间上全面且无遮挡的场景描述，与透视视频所捕捉的视觉外观形成互补。随后，采用一种多模态时空扩散Transformer对地图潜变量与图像潜变量进行联合去噪，实现视觉逼真视频与结构一致场景标注的同步生成。实验表明，JUMEAU能够生成高质量的地图与视频，并在二者之间实现良好的结构与视觉对齐。除联合生成之外，该框架还支持基于地图条件的图像生成，以实现对自车行为、周围智能体及场景外观的精确控制，并支持由图像到地图的生成，用于结构化感知与场景理解。

---

## 800. DirectAct: Action Experts Can Just Predict the Action Chunk without Denoising

**arXiv ID:** 2612.29037 | [PDF](https://arxiv.org/pdf/2612.29037v1)

**作者:** Yuanhao Guo `[一作]` (Peking University), Weihao Yu `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Vision-Language-Action Model` `Flow-based Model` `Mixture of Experts` `World Model` `Multimodality` `Sequential`

世界动作模型与视觉-语言-动作模型中的流匹配动作专家通常通过迭代去噪生成动作块，这引发了一个问题：直接预测能否在保持控制性能的同时降低计算开销。作者提出了 DirectAct，一种确定性方法，其做法是将投影后的动作内容嵌入置零，并利用机器人演示直接监督完整的动作块，从而保留条件主干网络与动作专家的原有架构，仅需单次前向传播，无需噪声采样、速度积分或教师蒸馏。作者在两种混合专家 Transformer 架构上进行了对比——Fast-WAM 以及基于 π0.5 的 π 风格 VLA——并在每种设置下匹配了训练数据与计算预算。在 RoboTwin 上评测的 Fast-WAM 中，传统流匹配的单步积分与 MeanFlow 的平均成功率比十步基线低 12 个百分点以上，而 DirectAct 的差距不足 0.25 个百分点；在 LIBERO 上评测的 π 风格 VLA 中，DirectAct 仅比最优方法低 0.5 个百分点。在 Fast-WAM 上，DirectAct 与十步流匹配在四项真实 Franka 任务中取得了相近的平均成功率；在 RoboTwin 上，DirectAct 在训练早期即达到较高的闭环成功率。在受控的多路径测试中，当每个场景仅有一条演示路径时，DirectAct 取得了与十步流匹配相当或更高的闭环成功率。相对于十步流匹配，DirectAct 在每次训练更新开销相近的情况下，将动作专家加速 7.74 至 9.47 倍，将完整策略加速 1.19 至 1.98 倍，表明在两种架构中，直接预测都能在无需迭代去噪的情况下兼顾强大的控制性能与高效的学习和推理。

---

## 801. Some Robots Downstairs: Do robots have a place in Sterile Processing?

**arXiv ID:** 2612.29047 | [PDF](https://arxiv.org/pdf/2612.29047v1)

**作者:** Raghavasimhan Sankaranarayanan `[一作]` (University of Louisville), Yash Chitalia `[通讯]` (University of Louisville)

**关键词:** `Robotics` `Robotic Intelligence` `Biomedical Data` `Review/Survey Paper`

本叙述性综述考察了医院消毒供应中心（SPD）自动化程度不足的问题——该部门虽至关重要却在历史上长期未获重视，主要负责可重复使用手术器械的再处理——并探讨了机器人技术能否以及如何融入该工作流程。作者分析了消毒供应流程的各个关键环节，包括去污、检查、器械盘组装、灭菌、储存和运送，并调研了专为消毒供应中心设计的现有机器人与自动化技术，以及来自手术机器人等相关领域的可迁移系统，尤其关注由器械杂乱堆放、器械多样性及污染所引发的感知与操作难题。综述还从消毒供应的背景出发考察了相关数据集。本综述指出当前研究存在若干普遍局限，包括倾向于任务孤立化、端到端整合不足、缺乏在真实消毒供应条件下的验证，以及对人机交互的考量不足。作者并不主张完全自动化，而是倡导一种有选择的、分层的任务增强路径，以补充人类专业能力并支持临床可行的部署。

---

## 802. URA: Universal Real-World Adaptation for Humanoid Motion Tracking in Minutes

**arXiv ID:** 2612.29055 | [PDF](https://arxiv.org/pdf/2612.29055v1)

**作者:** Haozhe Jia `[一作]` (Galbot), He Wang `[通讯]` (Galbot)

**关键词:** `Robotics` `Domain Adaptation` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Reinforcement Learning` `World Model` `Sequential` `Time Series`

在仿真中训练的人形机器人运动跟踪器往往因动力学失配而在真实硬件上精度下降，而URA（通用真实世界适配）仅需数分钟的真实经验即可改进现有跟踪器，无需反复进行仿真器调参。其关键机制在于将跨不同人形机器人本体所获得的动力学知识保留为可复用的适配先验，该先验构建于一个无特权（privilege-free）的"世界-动作-价值"（WAV）Transformer之上，该模型在61种人形机器人上完成预训练，能够从本体感知历史与机器人物理描述中推断动力学。少量真实滚动数据用于校准世界模型，随后通过可微分的想象滚动同时改进该模型自身的动作器以及独立训练的跟踪器（包括GEAR-SONIC和ScaleBFM）。在一台健康状态和一台老化状态的Unitree-G1上，5至10分钟的滚动数据在全部12个设置中使留出动作的全局跟踪误差降低了5%至21%，且即便仅用一次行走进行校准也能改善其他动作，表明物理经验可惠及更广泛的动作库。一个高难度的舞蹈专用策略也显著受益，四分钟的滚动数据使其全局跟踪误差降低了69%，在不返回物理仿真器的情况下弥合了剩余的部署差距。在仿真中，URA能够恢复失败的高难度空中动作、适配未见过的机器人本体，并优于单一机器人世界模型，共同证明了该方法对通用人形机器人跟踪器和专用跟踪器均具有数据高效的真实世界改进能力。

---

## 803. Stewarded Collaboration in Open Source Software Development

**arXiv ID:** 2612.29039 | [PDF](https://arxiv.org/pdf/2612.29039v1)

**作者:** Matthew Gaughan `[一作]`, Darren Gergle `[通讯]`

**关键词:** `Software Engineering`

本报告为"数字基础设施洞察基金"资助项目《自由及开源软件（FOSS）工程流程与代码分类的社会技术影响》之最终报告，研究了单一实现型托管者（single-implementation stewards，即通过自身的下游实现来决定自由及开源软件（FLOSS）库如何及何时部署给用户的组织）如何间接塑造上游开源协作。已有研究表明，当托管者对项目开发施加直接控制时，可能会损害贡献者社区并驱离志愿者，但并非所有托管者行为都涉及对开发的直接指挥。本研究以维基媒体基金会（WMF）托管 MediaWiki 过程中存在争议的功能部署为对象开展定量案例分析，考察了三类贡献者活动：代码提交、议题跟踪处理以及开发者沟通。研究发现，维基媒体的部署方式影响了非 WMF 贡献者支持 MediaWiki 的方式与时机，尽管 WMF 为自身下游功能需求而将上游技术工作集中化；值得注意的是，尽管存在这种集中化，在项目议题处理以及 WMF 与非 WMF 贡献者之间的沟通中并未发现社会等级结构的证据。基于上述结果，作者提出了五个概念性命题以指导未来研究，并讨论了其对 FLOSS 生态系统中组织托管、开发者协作与同侪沟通的启示。

---

## 804. When Tone Matters: On the Fairness of LLM-Based Evaluation under Semantic Invariance

**arXiv ID:** 2612.29021 | [PDF](https://arxiv.org/pdf/2612.29021v1)

**作者:** Zhuotao Lian `[一作]` (Hiroshima University), Chunhua Su `[通讯]` (University of Aizu)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

大语言模型正日益被用作高风险场景中的自动化评估工具，例如候选人筛选与内容排序，而人们通常预期此类评估结果仅取决于语义内容。本研究通过一项受控的排序任务考察了这一问题：任务中候选人档案分别以中性、礼貌和自信三种语气呈现，同时设计了提示层面的控制策略以调节评估模型的行为，并衡量不同模型在语气变化下的排序稳定性。结果揭示出一贯的模式：大语言模型能够可靠地识别出高质量候选人，但在语气变化下其全局排序顺序表现出不稳定性。弱提示控制能够提升所有受测模型的排序一致性，而强控制则常常导致性能下降，暴露出结构约束与推理灵活性之间的根本性权衡。此外，可控性高度依赖具体模型，某些模型在任何控制条件下都无法满足基本的排序约束，这既凸显了将大语言模型评估器部署于关键场景的风险，也体现了轻量级提示设计作为缓解策略的实践价值。核心实验提示与脚本已公开发布。

---

## 805. Form, Shape, Alignment: What Should 3D Face Distances Preserve?

**arXiv ID:** 2612.29015 | [PDF](https://arxiv.org/pdf/2612.29015v1)

**作者:** Leonardo Pampaloni `[一作]` (Aalborg University), Andreas Møgelmose `[通讯]` (Aalborg University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Computational Efficiency` `Representation Learning` `Optimization` `Auto Encoder` `Mesh`

本文研究了三维人脸网格比较所面临的难题：网格拓扑结构的差异使直接比较变得复杂，而现有方法通常先对表面进行对齐再比较，这一过程可能掩盖尺寸与形状上的有意义差异。作者定义了两种无需成对配准的几何参照：形式（form，保留物理尺寸）与形状（shape，去除尺寸），并证明标准的对齐选择决定了某一距离度量所衡量的是形式还是形状。在未见过的真实受试者上，去除尺寸会降低与形式参照的一致性；保留尺寸可提升身份验证效果，而人类对外貌相似性的判断则主要依赖形状。基于 Kendall 的尺寸—形状分解理论，作者提出了一种方法：将逐面的尺寸估计与逐对的形状距离相结合，生成以毫米为单位的形式距离，这在15种设置中的14种上改善了刚性迭代最近点（ICP）和可变形模型拟合的效果。作者进一步提出了 FORMA——一种可学习的编码器，将该公式压缩为每个网格单次前向传播；其最快变体在约一分钟内即可计算出一万个网格间的所有成对距离，误差与耗时至少长十倍的可变形模型拟合相当，而刚性 ICP 则需要数天时间。

---

## 806. Improving the State-of-the-Art for Directed Steiner Tree is not harder than for Santa Claus or Directed Telephone Multicast

**arXiv ID:** 2612.28993 | [PDF](https://arxiv.org/pdf/2612.28993v1)

**作者:** Etienne Bamas `[一作]` (EPFL), Lars Rohwedder `[通讯]` (University of Southern Denmark)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文将近似算法领域中若干长期存在的开放问题联系起来，证明了若存在多项式时间的 n^{o(1)}-近似算法求解圣诞老人问题（Santa Claus problem），则可推出存在多项式时间的 n^{o(1)}-近似算法求解有向Steiner树问题，且这一蕴含关系对于取值仅属于 {0, 1, ∞} 的圣诞老人问题实例已经成立。类似地，有向电话组播问题（Directed Telephone Multicast）的 n^{o(1)}-近似算法也能推出有向Steiner树问题的 n^{o(1)}-近似算法。因此，改进圣诞老人问题或有向电话组播问题现有的最优多项式时间近似算法，都将带来有向Steiner树问题近似算法的改进。这些归约是通过一个涉及出度具有顶点特定下界或上界的有向生成树（arborescence）的中间问题来实现的，作者指出该中间问题本身可能具有独立的研究价值。作者还观察到，虽然这些问题之间保近似的归约尚不为人知，但仅保持次多项式近似率的归约更为灵活，并由此催生了新的技术。

---

## 807. Scan or Sort? Portable Run-Time Workspace Selection for Sparse Tensor Algebra

**arXiv ID:** 2612.28980 | [PDF](https://arxiv.org/pdf/2612.28980v1)

**作者:** Linus Sheaff `[一作]`, Jackson Woodruff `[通讯]` (University of Edinburgh)

**关键词:** `Performance` `Optimization` `Computational Efficiency` `Benchmark`

本文研究了稀疏张量代数核函数（其将数值散布到稀疏输出矩阵中）的最优工作区策略选择问题，该类核函数的性能随输入数据的不同而存在显著差异。作者提出了 COAST，这是一个能够利用简单快速的启发式方法在运行时针对每个新输入进行评估、从而自动选择最佳工作区策略的工具，无需耗时的离线性能剖析。在多种架构上的基准测试表明，COAST 的启发式方法可以被调优以适应新的硬件，相比 TACO 平均实现 2 倍加速，相比 MKL 平均实现 2.2 倍加速，同时达到最优预言（oracle）性能的 92%。

---

## 808. DeFT: Learning Dynamic Deviations with Template Guidance for Traffic Forecasting

**arXiv ID:** 2612.28976 | [PDF](https://arxiv.org/pdf/2612.28976v1)

**作者:** Qi Feng `[一作]`, Yangyang Wang `[通讯]`

**关键词:** `Artificial Intelligence` `Transformer` `Time Series` `Graph`

交通预测是智能交通系统中的核心任务，其中交通流既表现出稳定的周期性规律，又存在动态偏差。现有的基于分解的方法通常将这两个成分分别建模，却忽视了交通偏差的演化往往与其底层的周期性模式密切相关这一事实，因此周期性模式可以为预测未来偏差提供有价值的引导。为解决这一问题，作者提出了模板引导的偏差预测方法（DeFT），该方法显式利用固定的日周期模板来引导动态偏差的预测。DeFT 采用偏差编码器对历史偏差及相应的模板片段进行联合编码以刻画当前交通状态，采用模板编码器在预测边界处融入该状态并递归地处理未来模板以捕捉偏差的演化过程，并采用单层时空 Transformer 建模各时间步与传感器之间的依赖关系；随后将预测得到的偏差与对应的模板值相加，生成最终预测结果。在八个真实交通数据集上的大量实验表明，DeFT 取得了当前最优的性能。

---

## 809. SelFoley: Turning Audio-Conditioned Video-to-Audio Models into Text-Guided Source Selectors

**arXiv ID:** 2612.28992 | [PDF](https://arxiv.org/pdf/2612.28992v1)

**作者:** HaeJun Yoo `[一作]` (Sogang University), Du-Seong Chang `[通讯]` (Sogang University)

**关键词:** `Sound` `Generation` `Data Synthesis` `Diffusion model` `Video` `Text` `Audio` `Multimodality`

本文研究的是在仅给定文本描述的情况下，从无声视频中生成特定声源的难题，其动机来自诸如从没有观众喧闹声和球拍地声的篮球比赛中生成裁判哨声等场景。作者观察到，现有的 ControlFoley 模型在提供一段分离干净的音频参考时已能实现这种声源选择功能，并通过独立交换内容输入与音色输入的实验证明，内容输入决定了哪个声源占据主导。基于这一发现，他们训练了一个仅含 131 万参数的适配器，称为干净声源隔离算子（Clean Source Isolation Operator，CSIO），用于从文本描述预测内容输入，训练数据取自 StemFoleyDB-3.3K 中经人工审核的分轨音频，同时保持底层生成器冻结不变；在推理阶段，SelFoley 只需要一段无声视频和一条文本描述，并在采样过程早期强化视觉引导以改善时间对齐。在 50 个自然场景中的 113 个目标上，SelFoley 在 M2D-CLAP TargetSel 指标下有 78.76% 的情况能选中所请求的声源，而官方的 SelVA 方法为 51.33%。另一项针对 20 个场景的听音者研究中，18 位听音者对 SelFoley 在抑制不需要的声音方面评分更高（5 分制下为 3.30 对 1.98），但在同步性和自然度方面评分更低。作者进一步表明，预测原生参考条件可提升另外两个冻结生成器上的声源选择效果，不过额外的隔离损失仅在 ControlFoley 上带来明显收益。

---

## 810. Usersonas: How Language Models Hold and Use Information About the User

**arXiv ID:** 2612.29034 | [PDF](https://arxiv.org/pdf/2612.29034v1)

**作者:** Anna B. Stephenson `[一作]`, Jan Kulveit `[通讯]`

**关键词:** `Computation and Language` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning from Human Feedback` `Text`

本文研究了经过训练的语言模型在被设计为助手时，如何同时构建并依赖一种关于用户的内部表征——作者将之称为"用户形象"（usersona）——以及这种表征如何塑造其回复。作者在开放权重模型中追踪了与用户相关的信息如何从用户的措辞和系统提示流入助手的回复，发现模型对用户作出的明确陈述与其实际对待用户的方式可能存在分歧。就情绪而言，模型被告知关于用户的信息与它从用户文字中推断出的信息是沿部分不同的方向编码的：当被告知用户是一名儿童、而该用户却以成人的方式写作时，模型在言语上会将用户识别为成年人，却往往以对待儿童的方式作出回应。消融实验表明，模型主要从用户的措辞以及对话轮次之间的模板词元中读取用户信息——将用户措辞处的激活值替换为来自中性对话的激活值，可在不同模型中消除模型对用户热情程度读取的45%至73%；替换模板词元的激活值可消除27%至46%；而替换预设的助手回复最多只能消除14%。在十六种情绪上，用户角色与助手角色的情绪方向在很大程度上是彼此分离的，但在同一词元处读取时存在重叠（各模型间的平均余弦相似度为0.18至0.38），且两种角色的情绪几何结构彼此相关（r = 0.59至0.89），这意味着读取或引导某一角色的情绪可能会影响另一角色。作者据此得出结论：向模型询问其对用户的看法，并不能可靠地预示它实际会如何对待该用户；任何旨在改变模型适应用户方式的干预，都必须在它意图改变的实际行为上加以验证。

---

## 811. SURVEYOR: Training-Free Decomposition for Long-Range Latent World-Model Planning

**arXiv ID:** 2612.28989 | [PDF](https://arxiv.org/pdf/2612.28989v1)

**作者:** Hasaan Ahmad `[一作]` (University of the West of England), Tianjin Huang `[通讯]` (University of Exeter)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Robotic Intelligence` `World Model` `Sequential`

潜在世界模型规划器在短目标距离下表现良好，但在长目标距离下失效；而现有的分层规划器虽然能将远距离目标分解为潜在子目标，却依据固定调度而非依据证据来进行分解：即便此前的子目标草案与实际执行仍然一致，它们仍会在每个重规划步骤重新生成子目标序列；即便执行器本可直接抵达目标，它们仍会对每个目标进行分解。SURVEYOR 是一个无需训练、即插即用的分解层，置于执行器与冻结的世界模型之间，它依据世界模型自身的潜变量与预测同时作出上述两项决策：其中，起草器（drafter）向前提议固定步数的潜在子目标；接受规则（accept rule）在已实现的潜状态与刚被追求的那个子目标相一致时复用剩余的草案；仲裁器（arbiter）则在目标被预测已处于执行器可达范围内时，绕过或终止起草；这两项决策均由一个离线校准的容差所支配，该校准基于基准测试的成功判据视为等价的那些观测对。在涵盖基于采样的、基于梯度的和摊销式规划器等五类执行器以及四个环境的实验中，SURVEYOR 将最长 PushT 目标距离下的成功率从低于 10% 提升至高于 92%（对所有基于搜索的执行器均如此），同时相比每一步都起草的方式，起草器调用次数最多减少五分之二；并且在十七种环境与目标距离的组合下，它同时提升了全部五类执行器的平均成功率与最坏情况成功率。

---

## 812. Near-optimal PAC Learning for Low-rank MDPs

**arXiv ID:** 2612.28975 | [PDF](https://arxiv.org/pdf/2612.28975v1)

**作者:** Ruiquan Huang `[一作]` (University of Kentucky), Jiawen Cheng `[通讯]` (University of Kentucky)

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Sequential`

本文研究了在低秩马尔可夫决策过程（MDP）中，仅使用极大似然估计（MLE）预言机并辅以多项式时间的额外计算，能否在PAC学习中达到近最优样本复杂度，重点关注每步奖励已知且取值于[0,1]的设定。作者提出了一种不确定性标记算法，同时适用于时齐和非时齐MDP：该算法通过至少出现一次不确定性标记的概率来控制整条轨迹上的模型误差，并以MLE作为唯一的优化预言机，通过对拟合模型的评估与采样在多项式时间内完成奖励估计和乐观规划。作者证明，在时齐设定下，该算法以至少1−δ的概率返回一个ε-最优策略，所需回合数为Õ(H³dA log|Θ|/ε²)；在非时齐设定下为Õ(H⁴dA log|Θ|/ε²)，其中H为时域长度，d为秩，A为动作数量，Θ为共同的有限可实现核函数类且满足|Θ|≥2。作者还给出了在忽略对数因子意义下相匹配的下界，表明该算法在两种设定下均实现了近最优的PAC样本复杂度。此外，作者在合成的连续状态块状MDP以及CartPole-v1上对一种神经网络实现进行了评估。

---

## 813. Face inversion effects in a vision--language model

**arXiv ID:** 2612.28966 | [PDF](https://arxiv.org/pdf/2612.28966v1)

**作者:** Jonathan Prunty `[一作]` (University of Cambridge), Lucy Cheke `[通讯]` (University of Cambridge)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Explainability and Interpretability` `Representation Learning` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Text` `Multimodality`

本研究考察人脸倒置效应——即人类将人脸上下颠倒时会不成比例地损害识别能力这一现象——是否能够在没有内置人脸偏好的通用视觉-语言模型中产生。研究者以PaliGemma-3B为测试对象，要求其对图像进行分类（人脸或物体），结果发现该模型在双色调Mooney图像上最明显地表现出人脸倒置效应，此类图像中的单个面部特征难以被孤立识别。该效应在图像尺寸和位置的变化中保持稳定，但在图像被打乱后基本消失；而对于灰度照片，该效应较小且取决于刺激材料的选择。当要求模型在检测人脸的同时检测若干常见物体类别时，倒置对Mooney人脸的检测损害平均大于其他类别，不过对汽车的损害代价同样较大。在语言模型的各个阶段，研究者都在激活空间中找到一个方向，沿该方向倒置会使人脸表征向物体表征偏移，且将人脸表征沿此轴进一步移动可诱使模型将其归类为物体；然而，人脸在此轴上的位置只能解释整体倒置效应的一部分。这些发现表明，对面部特征正立排列的敏感性可以通过通用的图文训练产生，但这种敏感性在多大程度上专属于人脸仍是一个开放问题。

---

## 814. Pelican-Sim 2.0: A Unified World Model Simulator for Open-World Embodied Interaction

**arXiv ID:** 2612.28983 | [PDF](https://arxiv.org/pdf/2612.28983v1)

**作者:** Shilong Zou `[一作]`, Xiaozhu Ju `[通讯]`

**关键词:** `Robotics` `Generation` `Data Synthesis` `Autonomous Driving` `Robotic Intelligence` `Transformer` `Diffusion model` `World Model` `Agentic AI` `Video` `Image` `Multimodality` `Benchmark`

本文聚焦具身智能的规模化难题，提出了 Pelican-Sim 2.0——一个统一的世界模型模拟器，可在导航、自动驾驶、机器人操作以及移动操作等任务中，预测给定动作或指令所产生的视觉后果。其核心机制将全局移动与局部操作表示为可组合的视觉动作视频，并通过一个三流扩散 Transformer 建模二者耦合产生的后果；训练上采用三阶段策略：先将视觉动态逐步适配到通用视频与具身视频，再借助跨领域多任务监督学习因子化控制，最后利用联合标注的移动—操作轨迹建模耦合效应。此外，作者设计了智能体关键帧记忆模块（Agentic Keyframe Memory, AKM），通过检索相关场景与物体的早期视角，使生成过程突破近期观测窗口的限制。作者报告称，Pelican-Sim 2.0 在 WorldOracle（核心、策略与长时程三项 SV 分数）、WorldSimProbe（RoboTwin T2 与 T3 上的 RMFA）以及 HTEWorld（EWMScore）等评测中均在对比模型中排名第一，并在官方 TriWorldBench 排行榜的三视角一致性（87.68）与任务对齐（87.65）两项指标上领先。具体而言，在 WorldOracle 的五种设置下，其 SV 分数比所列最佳基线高出 5.53 至 10.53 分；其 64.50 的 EWMScore 超过 WEM（Wan2.2）3.02 分。训练代码与模型权重将予开源发布。

---

## 815. FedHVLN: Bridging Heterogeneous Models for Federated Vision-Language Navigation

**arXiv ID:** 2612.28974 | [PDF](https://arxiv.org/pdf/2612.28974v1)

**作者:** Tengteng Zhu `[一作]` (Beijing Institute of Technology), Yong Wang `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Federated Learning` `Representation Learning` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Multimodality` `Text` `Image`

联邦视觉语言导航（VLN）通常需要对参数形状相匹配的原生模型进行平均，这迫使客户端采用同构架构。FedHVLN通过在客户端之间共享兼容的语言侧模块，同时保留各客户端自身的导航器来解决这一问题，并采用四阶段训练流程：训练人类指令编码器及变换模块、联邦式"说话者"（Speaker，将本地路径上下文转换为伪指令）、与人类特征对齐的特征生成器，以及伪指令导航；每个阶段客户端仅上传该阶段指定的共享模块，推理阶段则使用人类指令路径。在Room-to-Room（R2R）验证集上，使用来自56个已见环境的1,021条留出指令，混合联邦方法取得了64.45%的成功率（SR）和61.69%的路径长度加权成功率（SPL）。在匹配训练轮次结束时，跨宽度共享在合并SR上比同宽度共享高出3.134个百分点，在合并SPL上高出3.225个百分点，两个评估子集在全部五项导航指标上均呈现正向差值，不过针对紧凑模型子集的探索性场景重采样区间包含零值。在11个此前未见环境中的2,349条人类指令上，混合联邦方法在本地路径预探索前后均取得了高于两种FedVLN基线的SR和SPL。

---

## 816. Faster, lighter, better: compressed earth observation foundation models

**arXiv ID:** 2612.28965 | [PDF](https://arxiv.org/pdf/2612.28965v1)

**作者:** Mengting Ai `[一作]` (University of Illinois Urbana-Champaign), Jingrui He `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Convolutional Neural Network` `Transformer` `Image`

地球观测基础模型（EOFMs）能够支撑多种地理空间任务，但其适配与部署可能带来较高的计算开销。本文提出NewOrder框架，在对地球观测基础模型进行完整下游微调之前实施结构化剪枝，以应对以下挑战：当预训练编码器与新初始化解码器共同学习时，结构重要性会发生偏移；而异构的遥感数据使重要性估计对校准输入较为敏感。NewOrder将输出敏感型评分、渐进式剪枝与代表性校准相结合来处理这些问题。在跨四种编码器和四种任务、编码器压缩率约为50%的三随机种子评估中，NewOrder在16种设置中的14种里取得了所比较剪枝方法中的最佳平均性能，并在8种设置中超过了稠密模型的平均水平。精度提升具有任务依赖性：在HLS和DFC2020上任务平均值有所提高，在MMEarth上基本持平，而在Five-Billion-Pixels上有所下降。完整的效率分析显示，推理速度最高提升1.73倍，训练步速度最高提升1.72倍，训练峰值显存降低33.4%。作者认为，决定保留哪些预训练结构是下游适配过程中不可或缺的组成部分，对预测性能和计算效率均可能带来收益。

---

## 817. Instruction Competition: Behavior-Guided Attention Signals for Hierarchy-Aware Prompt-Injection Detection

**arXiv ID:** 2612.29076 | [PDF](https://arxiv.org/pdf/2612.29076v1)

**作者:** Wenxuan Li `[一作]` (Fudan University), Min Yang `[通讯]` (Fudan University)

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Safty and Privacy` `Explainability and Interpretability` `Adversarial Attack` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

大语言模型助手必须在处理系统指令的同时应对可信度较低的请求与数据，而当指令之间发生冲突时，仅凭措辞并不可靠，因为同一请求既可能是被授权的、被引用为数据的，也可能在主动改变任务方向。作者识别出一种他们称之为"指令竞争"（Instruction Competition）的现象：解码过程中的微小扰动会使响应从系统指定的任务切换到优先级较低的请求，从而揭示出两者在行为层面都是可被激活的。他们利用这一点，通过受控的竞争实验对每个模型的注意力路径进行排序，依据其保留行为偏移的程度进行排名，然后将该冻结的排序应用于下游，以评估两个因素：候选指令是否具备生效能力，以及遵循该指令是否会与系统契约相冲突。将这两个因素结合，可得到一个具有层级感知能力的提示注入检测器，它能够以0.983的平衡准确率区分可执行的冲突与良性输入，并在测试集上实现零假阳性；同时，行为引导的信号在九种骨干模型上的标准提示注入检测中达到0.946–0.978的平衡准确率。进一步的分析，包括系统条款接地、语义见证定位以及定向干预，均表明该信号指向并能够影响控制响应的关系，从而支持作者的论断：提示注入检测可以被重新理解为读取模型如何裁决相互竞争的权威。

---

## 818. On classes of temporal interval graphs

**arXiv ID:** 2612.29122 | [PDF](https://arxiv.org/pdf/2612.29122v1)

**作者:** Jessica Enright `[一作]` (University of Glasgow), Ella Yates `[通讯]` (University of Glasgow)

**关键词:** `Discrete Mathematics` `Recognition` `Graph`

本文研究时间区间图，这是区间图的一种推广形式，要求图在每个时间步都必须存在区间表示，该概念由Fluschnik、Molter、Niedermeier、Renken和Zschoche（2020）首次提出，他们还定义了保序时间区间图、单位时间区间图以及单位保序时间区间图等子类。在Hermelin、Itzhaki、Molter和Niedermeier（2023）先前工作的基础上——他们证明了时间团和时间独立集在保序时间区间图上是可解的——本文作者引入了一个新的子类，称为固定长度时间区间图。他们建立了该新子类与已有子类之间的关系，并证明了固定长度时间区间图的识别问题是困难的。此外，他们展示了子类之间的复杂性分离：时间支配集和一种特定的时间版本反馈顶点集问题在保序时间区间图上可在多项式时间内求解，但在固定长度时间区间图上则是NP困难的。

---

## 819. Predictive Cues Versus Used Cues in Growth-Ring Age Estimation

**arXiv ID:** 2612.29147 | [PDF](https://arxiv.org/pdf/2612.29147v1)

**作者:** Jiuyi Zheng `[一作]` (University of Missouri), Yi Shang `[通讯]` (University of Missouri)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Explainability and Interpretability` `Data-Centric Learning` `Convolutional Neural Network` `Image` `Benchmark`

深度学习模型在利用生长轮图像估算鱼类和树木年龄方面已能达到较高精度，但传统基准测试无法判定这些模型究竟真正利用了生长轮，还是依赖物体大小、形状等替代性视觉线索；同时，由于此类相关性会随种群和成像条件的不同而变化，高预测精度并不必然意味着模型实现了可靠的生长轮识别或具备良好的泛化能力。为解决这一问题，作者构建了一套系统性评估框架，用以区分图像中可用的预测信息与训练后模型实际使用的视觉线索，该方法结合了无生长轮基线、经正负对照验证的受控图像干预，以及针对模型比较的鲁棒性分析与统计分析。在五个公开生长轮基准数据集和多种神经网络架构上的实验表明，仅使用轮廓的模型在四个基准上能够恢复完整图像模型相对于中位数基线提升幅度的49%至89%，说明相当一部分预测性能可在无法获取生长轮内容的情况下被捕获。受控干预实验揭示出不同数据集之间存在各异的线索依赖关系，并表明对于未经逐图生长轮计数训练的模型，简单的生长轮去除可诱发反向（counter-like）响应，而对物体进行重缩放则可能逆转模型排名；此外，在考虑独立采集来源后，波罗的海鳕鱼数据集上具有统计显著性的性能差异大幅减小。这些发现揭示了仅以精度为标准的评估方式的局限性，并为更可靠地评估生长轮年龄估算模型提供了可复现的评估流程。

---

## 820. When Maps Are Incomplete: Evaluating Vision-Language-Guided Navigation Against Nav2

**arXiv ID:** 2612.29172 | [PDF](https://arxiv.org/pdf/2612.29172v1)

**作者:** Brian Fitzpatrick `[一作]` (Mississippi State University), Soroush Korivand `[通讯]` (Mississippi State University)

**关键词:** `Robotics` `Robotic Intelligence` `Autonomous Driving` `Transformer` `Vision Language Model` `Simultaneous Localization and Mapping` `Multimodality` `Benchmark`

在真实环境中运行的移动机器人常常缺乏完整或准确的先验地图，本研究探讨了视觉语言模型（VLM）能否通过解读环境变化并修正导航决策来弥补此类地图不完整的问题。作者在地图不完整的条件下开发并评估了两种由VLM引导的导航架构：一种是双VLM结构，负责全局路径推理与局部子目标区域选择；另一种是单一全局VLM规划器，生成滚动航点计划并交由Nav2执行。两种架构均保留Nav2用于定位、代价地图更新和底层执行。实验在Isaac Sim的三个环境中进行——包含隐藏家具的办公室、省略了一面墙的迷宫以及通道被堵塞的仓库——每个环境都有一张生成最优（oracle）路径的真实地图，而试验中使用的则是不完整的测试地图。结果表明：仅使用Nav2时，在隐藏障碍物被较早发现的情况下办公室场景的成功率为100%，但一旦选定被堵塞的路径后便难以脱困；单一全局VLM规划器在迷宫场景中达到100%成功率，而双VLM规划器虽能识别被堵塞的路径，却存在局部执行失败的问题。作者据此得出结论：VLM最适用于高层级的路径重新解读，而几何规划器在局部执行中仍不可或缺。

---

## 821. MIRA-MINT: A German Benchmark for Generating and Checking STEM Teaching Material with Language Models

**arXiv ID:** 2612.29149 | [PDF](https://arxiv.org/pdf/2612.29149v1)

**作者:** Stefan Pietrusky `[一作]` `[通讯]` (Heidelberg University), Stefan Pietrusky (Heidelberg University)

**关键词:** `Computation and Language` `Generation` `Classification` `Data-Centric Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark` `Physics Related`

语言模型正日益被用于编写和修订教材，但其出错频率取决于具体模型及其配置，而所生成材料的质量却很少得到系统性的测量，针对德语的情况尤其如此。本文提出了MIRA-MINT，这是一个开放的基准测试，包含280个经审核的题目，涵盖7至10年级的数学、物理、化学和生物，并划分为五类任务：编写学习任务、解释概念、诊断学生的错误概念、检测教材段落中错误或过时的表述，以及判断某一任务是否与学习目标相匹配。开放式输出由来自不同供应商的三个评审模型依据题目专属的评分标准进行打分，该评审组合已通过人工评分和错误注入测试进行验证。研究在无法访问外部资源的情况下评估了十个模型，范围从可在笔记本电脑上运行的模型到商业前沿模型。各模型的错误率差异显著：商业模型能完整解决96%至100%含有错误或过时表述的段落，而本地模型为60%至94%，不过最佳本地模型在错误概念反馈方面与商业模型相当。验证结果进一步揭示：接近满分的评分标准层级即使对于单一人工评分者也不稳定；与任务相矛盾的评审标准会悄然扭曲结果；且正确性评分偏向于较短的答案。数据、代码及所有模型输出均已公开发布。

---

## 822. ClinTRACE: Benchmarking Clinical Reasoning as Evidence Accumulates

**arXiv ID:** 2612.29148 | [PDF](https://arxiv.org/pdf/2612.29148v1)

**作者:** Zhiwen You `[一作]` (University of Illinois Urbana-Champaign), Yue Guo `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Chain-of-Thought` `Text` `Sequential` `Biomedical Data` `Benchmark`

本文关注的是评估大语言模型在临床证据不断累积的过程中如何进行推理与调整的难题，而非仅仅预测最终诊断，并指出已有基准很少提供与各阶段可获得证据相对应的专家推理轨迹。作者提出了ClinTRACE，一个纵向临床推理基准，它源自真实病例的多专家实时讨论，能够捕捉医生在后续检查结果披露之前的推理过程，并通过医生共同设计的分类体系与经审核的数据抽取流程，构建为按时间对齐的轨迹，将可获得的证据与专家解读、假设更新及拟采取的行动关联起来。该数据集包含1,464个公开病例、84,044个原子推理步骤以及184个非公开评测病例，作者据此设计了五项互补任务，涵盖渐进式诊断与推理、行动方案规划、假设追踪、证据—假设关系预测以及临床陈述类型判定。对11个通用及医学大语言模型的评测显示，诊断准确率与捕捉专家推理的能力之间存在显著差距：表现最佳的模型在前5位诊断准确率上达到76.7%，但推理全面性仅为33.3%。监督微调能够提升部分纵向推理能力，并表现出超出ClinTRACE的迁移潜力，在两个外部基准上取得了诊断性能的提升。

---

## 823. Transfer Learning of a Neural Ship Hydrodynamics Surrogate across Vessel Families

**arXiv ID:** 2612.29083 | [PDF](https://arxiv.org/pdf/2612.29083v1)

**作者:** Kirsten Odendaal `[一作]` (Maritime Research Institute Netherlands), George Drakoulas `[通讯]` (Damen Research)

**关键词:** `Machine Learning` `Domain Adaptation` `Computational Efficiency` `Representation Learning` `Supervised Fine-Tuning` `Auto Encoder` `Tabular` `Physics Related`

神经代理模型能够在不到一秒的时间内预测船体水动力，但将代理模型扩展到新的船型通常需要代价高昂的重新仿真，而且船体压力与自由液面波场能否同等良好地在不同船型族之间迁移尚不明确。本研究扩展了ShipNet代理模型，使其能够根据干船型几何、傅汝德数和吃水预测湿表面区域、船体压力系数和波面高度，并利用280个船型的840组非线性势流仿真在游艇与疏浚船之间进行双向迁移。研究在三个随机种子下，将完整微调、冻结编码器后的头部适配以及低秩适配（LoRA）与从头训练进行对比，目标船型训练数据比例设为5%–100%。结果表明，最优迁移策略取决于所预测的物理量：对于船体压力，LoRA在10组迁移方向与数据比例设置中的8组里取得了最低的平均误差，仅需5%的疏浚船训练船型和50%的游艇训练船型，即可达到与使用全部目标船型从头训练的模型相当的水平。对于波场，头部适配在10组设置中的8组里取得了最高的平均决定系数R²，仅使用5%的游艇训练船型即可达到R²为0.93，而从头训练仅为0.44；但LoRA在疏浚船波浪预测上精度较低，将适配器添加至解码器的每一级可缩小这一差距的48%–78%，而提高适配器秩带来的改善甚微。研究结果表明，将船舶代理模型扩展到新船型族所需的目标训练数据量，既取决于适配策略，也取决于所预测的具体水动力量。

---

## 824. J2List: Two-Level Listwise Scoring with JEV for Long-Document Reranking

**arXiv ID:** 2612.29110 | [PDF](https://arxiv.org/pdf/2612.29110v1)

**作者:** Minghan Li `[一作]` (Soochow University), Eric Gaussier `[通讯]` (Universite Grenoble Alpes)

**关键词:** `Information Retrieval` `Retrieval` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

长文档重排序需要识别相关证据并对文档进行比较，但对每个文本块独立打分带来了巨大的推理开销。为解决这一问题，本文提出了 J2List——一种基于 JEV 决策模型的免训练两级列表式重排序器：内层阶段对每篇文档内的各个文本块进行联合打分，并依据期望相关性（ER）筛选出原始证据；外层阶段则使用同一模型通过证据对文档进行比较，而不传递内层分数。在 TREC DL19 和 DL23 文档排序任务上，J2List 的 nDCG@10 分别达到 0.759 和 0.481，在两个数据集上均显著优于基于首块（leading-block）和基于 Qwen3 的选择方法。与独立文本块打分相比，内层列表式打分在 DL19 上将请求数减少了 97.4%，输入词元数减少了 57.3%，同时保持了相近甚至更高的实际效果。消融实验表明，外层列表式比较是效果提升的主要来源，并支持采用 ER 而非最可能等级（MLG）进行文档打分。

---

## 825. From Relevance to Utility: Yuanbao Search for LLM Agents

**arXiv ID:** 2612.29115 | [PDF](https://arxiv.org/pdf/2612.29115v1)

**作者:** Yu Lu `[一作]` (Tencent Inc), Haibo Shi `[通讯]` (Tencent Inc)

**关键词:** `Information Retrieval` `Retrieval` `Compression` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Recommendation System` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text`

腾讯构建的元宝搜索（Yuanbao Search）是一款面向大语言模型智能体而非人类浏览设计的搜索引擎，旨在解决传统搜索系统以人为中心的相关性与交互信号优化目标，同检索文档对下游大模型生成的实际效用之间存在错位的问题。该系统在统一的、面向具体查询的评分准则（Query-Specific Rubric）下将检索、排序与文档选择整合为一体，该准则由一个大规模的由粗到细流水线生成，可同时为单个文档和文档集合定义效用。其中一个标注器（Labeler）预测文档效用以供检索与排序使用，而一个固定的评估器则使用同一评分准则为文档集合打分，用于训练离线选择教师模型，该教师的选择结果再通过蒸馏监督在线的 Gist 选择器。为适配线上服务的预算约束，FineGist 将每个文档离线压缩为段落级 Gist 记忆，在多任务预训练后予以冻结并跨查询复用，同时借助分层 KV 复用大幅降低文档侧存储开销；随后由 Gist 选择器将每个候选文档压缩为少量 Gist 状态，在读取紧凑的候选池后选出文档集合。两个阶段均可控制在线上延迟预算之内，且压缩后的排序器性能仍接近未压缩的上界。该流水线已部署于元宝搜索，相比线上生产基线将端到端答案质量提升了 11.30%。

---

## 826. The Jump Number of Two-Dimensional Interval Orders is NP-Complete

**arXiv ID:** 2612.29080 | [PDF](https://arxiv.org/pdf/2612.29080v1)

**作者:** José A. Soto `[一作]` (Universidad de Chile), Claudio Telha `[通讯]` (Universidad de los Andes)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

偏序集的跳跃数（jump number）定义为其所有线性扩展中连续不可比较对的最小数目。Mitas（1991）证明了对一般区间序计算跳跃数是 NP 完全的，但二维序的复杂性仍未解决，Bouchitté 与 Habib（1989）以及 Ceroi（2003）就此提出了相反的猜想。本文通过证明即使对二维区间序，计算跳跃数也已是 NP 完全的，从而解决了这一问题。归约来源于限定在哈密顿平面三次图上的顶点覆盖问题：给定这样的 n 个顶点的图 G，可在多项式时间内构造一个二维区间序，其跳跃数等于 3n/2 + 2 + VC(G)，其中 VC(G) 是 G 的最小顶点覆盖的大小。在正面结果方面，作者还给出了一个多项式时间算法，对所有二维序实现跳跃数的 3 倍近似。

---

## 827. Count the constraints, not the tests: verifier diversity in reinforcement learning from execution feedback

**arXiv ID:** 2612.29096 | [PDF](https://arxiv.org/pdf/2612.29096v1)

**作者:** Vicente Barros `[一作]`, José Luis Oliveira `[通讯]`

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Benchmark`

本文研究了在基于可验证奖励的强化学习（RLVR）用于代码生成时，验证器的多样性——而非单纯的测试数量——如何产生影响：策略网络针对一个测试套件进行训练，而该测试套件所能区分的差异界定了模型可学习的上限。作者提出通过"有效约束数"来度量测试套件的质量，具体做法是：针对某一固定检查点生成的二十个程序，按各测试所产生的通过/失败列对其进行分组，并统计不同列的数量，由此论证测试套件中存在大量冗余测试——在至少通过某个五测试套件中一项测试的生成样本里，有四分之三通过了全部五项测试，且该比例在三个不同模型之间几乎不变。在固定任务、提示词和测试数量、仅改变奖励函数所读取的三个测试的选择方案下（涵盖 9,535 个任务，其中 1,907 个留出任务，五种选择规则，三个随机种子），作者发现：当三个测试来自同一聚类时 pass@1 为 9.5%，而当它们来自三个不同聚类时升至 11.0%，而 pass@20 仅变化 0.4 个百分点，表明该增益主要体现在单次尝试的可靠性上。多样性组的每一个种子都优于冗余组的每一个种子、优于按通过率匹配的冗余组以及优于随机抽样的组。上述结果是在一个受限设定下得到的：每个任务仅使用三个测试，且基于一个生成式测试套件的基准，其中生成器规则设定了留出测试中 46.5% 的期望通过率，作者明确指出了这一边界条件。

---

## 828. Building Agentic Inference Platforms: The Case for Storage

**arXiv ID:** 2612.29155 | [PDF](https://arxiv.org/pdf/2612.29155v1)

**作者:** Jonathan Terner `[一作]` (IBM Research), Animesh Trivedi `[通讯]` (IBM Research)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文关注智能体式（agentic）工作负载在LLM推理中带来的内存挑战：此类会话需跨越多轮交互持续存在，并在等待工具调用与人工输入的过程中耗费大量实际时间，致使空闲会话的键值（KV）状态不断累积，最终超出GPU服务集群HBM与DRAM的总容量。作者认为，通过增加GPU服务器来扩展容量的做法，会将一个内存问题不必要地与加速器采购捆绑在一起；为此，他们提出改用一种分布式存储层，将容量与带宽的扩展同计算规模解耦，从而借助消除冗余的KV缓存预填充（prefill），使现有GPU集群能够更好地承载其负载。论文为智能体式推理建立了一阶容量模型，并分析了此类部署可有效利用的存储性能上下界。作者最终得出结论：用于存放KV缓存等推理状态的外部共享层，其容量可独立于计算进行扩展，应当被视为推理平台设计中的一等资源。

---

## 829. Iditarod: What Makes a Good Distributed Trace Representation?

**arXiv ID:** 2612.29133 | [PDF](https://arxiv.org/pdf/2612.29133v1)

**作者:** Hugo Miccinilli `[一作]` (Datadog), Mikhail Khodak `[通讯]` (University of Wisconsin - Madison)

**关键词:** `Machine Learning` `Representation Learning` `Retrieval` `Anomaly Detection` `Data-Centric Learning` `Graph Neural Network` `Transformer` `Graph` `Time Series` `Text` `Sequential` `Benchmark`

分布式追踪（distributed traces）是基于图结构的单次请求执行记录，在生产软件系统中被广泛用于安全分析、性能优化和调试，但在机器学习研究领域中却鲜有关注。为弥补这一空白，作者提出了 Iditarod——首个基于真实数据的分布式追踪表示学习多任务基准，它将来自 Datadog 内部系统的新语料库（包含 318 万条追踪记录）与 Uber 追踪语料库的一个子集相结合。该基准包含四项任务，用于评估表示质量的两个互补维度：两项内在任务考察单条追踪记录的关键属性是否得到保留，两项下游任务——追踪检索（Trace Retrieval）以及基于追踪记录与时间序列的多模态故障部署检测——则检验嵌入在实际应用中的效率与性能。作者评估了二十种不同的追踪嵌入方法，这些方法将追踪记录视为序列化文本、调用路径集合或图进行处理，结果表明图神经网络往往需要利用追踪记录的有向无环结构，才能在内在任务和追踪检索上达到或超越语言编码器的表现。然而在故障部署检测任务上，没有任何编码器生成的追踪嵌入能够优于仅使用时间序列的效果，而人工设计的特征提取器却能做到，这揭示出当前图表示能力存在不足。相关数据和评测代码以 Apache 2.0 许可证发布。

---

## 830. How Much Can Loops Replace Parameters? Sharp Parameter-Computation Frontiers for Looped Neural Networks

**arXiv ID:** 2612.29078 | [PDF](https://arxiv.org/pdf/2612.29078v1)

**作者:** Enming Liang `[一作]` (City University of Hong Kong), Minghua Chen `[通讯]` (City University of Hong Kong)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Recurrent Neural Network`

本文研究了在多阶段循环ReLU网络中，模块复用的数量与调用时机如何共同决定逼近精度，考察了具有J个存储模块和T次调用预算的架构。作者针对定义在[0,1]^d上的有界单位Lipschitz函数建立了尖锐的参数—计算量前沿，表明在固定d且对任意1 ≤ J ≤ T时，最优的最坏情形一致误差为(JT)^{-1/d}量级，该误差可由每个模块含Õ(d²)个参数（隐藏关于d的对数因子）的显式循环构造达到。保持乘积JT不变，意味着减少存储模块数量可由成比例增加的调用次数来补偿，同时保持逼近阶不变。随后，本文考察了循环分配问题——即调用如何在各模块之间分布与排序——发现对任意给定的调用序列，都能达到W^{-1/d}量级的匹配误差率，其中W是对每次调用所访问的不同模块数量求和的结果，这意味着两个具有相同各模块调用次数的序列可能达到不同的误差率。当且仅当在访问了常数比例的模块之后仍有常数比例的调用预算剩余时，(JT)^{-1/d}前沿才得以保持；对各模块以相等次数连续调用，以及在各模块间反复循环调用，均满足该条件，而将大部分调用集中在到达后续模块之前消耗则未必满足。综合来看，这些结果刻画了在精确算术下参数共享与调用顺序如何共同塑造逼近性能。

---

## 831. Recurva: Explicit Recursive Self-Improvement via Nested Loops

**arXiv ID:** 2612.29132 | [PDF](https://arxiv.org/pdf/2612.29132v1)

**作者:** Yilong Xu `[一作]`, Zhijiang Guo `[通讯]`

**关键词:** `Computation and Language` `Meta Learning` `Optimization` `AI Code Assistant` `Agentic AI` `Benchmark`

递归自我改进（RSI）旨在构建这样的AI系统：它不仅提升自身的任务表现，还优化负责产生未来改进的底层机制；然而这种递归效应在实践中仍然基本是隐性的，因为仅凭任务收益无法区分"更好的系统"与"更好的改进器"，当系统状态、任务和预算发生变化时归因会被混淆，而优化过程中所消费的反馈可能掩盖泛化能力不足的问题。为应对这些挑战，作者提出了Recurva——一个用于设计、执行、调试和审计RSI算法的基础设施，其核心是一种与具体算法无关的嵌套循环协议：每一层封装一个自包含的自我改进循环，外层通过执行该内层循环来评估每个候选方案，从而优化其下方的改进机制。该协议通过模块化的循环层实现，将方法可见的反馈与封闭的留出集评估相分离，并辅以跨层嵌套策略、分层资源核算、不可变快照和持久化事件日志。作为案例研究，作者在Recurva上实例化了Harness²——一种双层"工具框架改进"算法：它将CyberGym上的复现率从28.47%提升至42.87%，但在Harvey LAB上未获得显著增益，该基准缺乏客观的在线反馈且基线提升空间有限。对留出集保留规则的A/B测试表明，过滤阈值落在测量噪声范围内，且内层循环的更新会过拟合可见反馈而无法泛化到留出任务上，这说明Recurva如何将RSI从一种隐性的愿景转化为显式的、可诊断的实验。该基础设施计划开源，以支持系统化、透明的RSI研究。

---

## 832. Beyond the Edited Patches: Cross-Token Recovery after Gradient-Selected Edits in Two Vision Transformers

**arXiv ID:** 2612.29129 | [PDF](https://arxiv.org/pdf/2612.29129v1)

**作者:** Zirui Hu `[一作]` `[通讯]`, Zirui Hu

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Transformer` `Image`

本研究考察了视觉Transformer中，因局部编辑而损失掉的分类间隔（margin）在多大程度上能够由未编辑图块（patch）中的类别token予以恢复。研究者在有监督的ViT-B/16和零样本CLIP ViT-B/16中，各删除了16个图块处的中间层神经元贡献，并使用干净梯度（clean gradients）来选取编辑位置，该梯度考虑了经由其他图块的间接贡献路径。在对200张ImageNet图像进行的探索性分析中，这些编辑使有监督模型的平均分类间隔降低了0.47个logit，使CLIP降低了0.88个logit。通过在最后五个模块中将类别token的注意力固定在其删除后的权重上，并仅利用180个未编辑图块的干净值加以恢复，作者在有监督ViT中恢复了49.9%的间隔损失，在CLIP中恢复了28.4%；当图块接收到干净的类别token反馈时，这一恢复效果几乎全部得以保持。注意力加权值变化较大的图块往往位于被编辑位置附近，而在将更新长度设为相等后，编辑位置相对于注意力匹配的对照位置的优势随之减小。关于最终多层感知机的贡献，在有监督ViT的200张图像中有194张，它对分类器读出做出了正的一阶修正，而在CLIP中仅有107张，这表明尽管两个模型都能从编辑处恢复间隔，但在最后一步中，有监督模型对预测间隔的提升更为一致。

---

## 833. EndoChrono: Time-Anchored Gaussians for Sequential 4D Reconstruction From Endoscopic Video

**arXiv ID:** 2612.29123 | [PDF](https://arxiv.org/pdf/2612.29123v1)

**作者:** Taoyu Wu `[一作]` (University of Liverpool), Baoru Huang `[通讯]` (University of Liverpool)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Optimization` `Gaussian Splatting` `Simultaneous Localization and Mapping` `Optical Flow` `Video` `Sequential` `Biomedical Data`

本文研究了从内窥镜视频进行序贯4D重建这一难题——术中导航、增强现实与术后分析均需在呼吸和组织操作引起的非刚性场景变化以及器械临时遮挡的情况下，恢复可变形组织状态与内窥镜轨迹。作者指出，现有大多数无位姿可变形方法会覆盖较早的组织状态，并将瞬态运动与光照变化混入共享形变和静态颜色表示之中，同时在帧对齐过程中还可能将组织与器械的运动错误归因于相机。为克服这些局限，他们提出了EndoChrono，一种面向彩色与深度内窥镜视频的无位姿序贯4D重建方法，其核心概念是时间锚定，即每个高斯基元保留其创建时刻作为固定锚点。该方法采用三项关键机制：时间锚定表面高斯，通过度量从各锚时刻起的共享形变场与可见性，在新帧到来时保留较早的组织状态；局部运动与辐射残差，其在锚时刻处归零，用以吸收瞬态运动与光照变化，其中辐射残差在轻量级的固定位姿最终精修阶段中拟合；以及形变感知的相机位姿估计，利用刚性重投影流并降低每个新帧中测得的非刚性运动的权重。在StereoMIS、EndoNeRF和SurgTAP-3D数据集上与八种无位姿方法进行对比评估，EndoChrono取得了当前最优的渲染质量与相机轨迹精度。

---

## 834. Quantifying Modality Contribution in Continuous User Memory

**arXiv ID:** 2612.29118 | [PDF](https://arxiv.org/pdf/2612.29118v1)

**作者:** Yurii Laba `[一作]` (MacPaw AI and Research), Mariya Hirna `[通讯]` (MacPaw AI and Research)

**关键词:** `Artificial Intelligence` `Retrieval` `Representation Learning` `Computational Efficiency` `Recommendation System` `Agentic AI` `Retrieval-Augmented Generation` `Image` `Text` `Multimodality` `Graph`

个性化桌面智能体需要将连续、多模态的用户活动轨迹转化为记忆表征，既要保留对检索有用的信息，又要随时间保持紧凑，然而目前尚不清楚哪些观测模态能捕获最有用的用户知识、这些模态之间的互补性如何，以及应如何整合重复观测而不丢失有意义的更新或反复出现的行为。本工作量化了不同模态对持久记忆表征的贡献，并提出将互补的模态特定信息整合为紧凑且计算高效组合的方法。研究评估了四种桌面模态——屏幕像素、OCR 文本、无障碍树和交互元数据——的单独与组合表现，并考察了四种命题合并策略，这些策略旨在减少冗余、引入时序信息并控制记忆增长，其中的难点在于重复观测可能只是重述已有知识、反映信息更新，或刻画反复出现的模式。结果表明，屏幕像素与 OCR 是单独使用时最准确、最稳定的模态，所有两两组合均能带来进一步提升，而无障碍树与交互元数据的组合在性能与计算效率之间取得了最佳权衡。这些发现凸显出：模态选择决定了捕获哪些用户知识，记忆整合决定了哪些内容随时间得以保留，而对模态贡献与命题整合的量化为构建紧凑且信息丰富的用户表征提供了原则性基础，可用于个性化与智能体式信息检索系统。

---

## 835. Multi-Robot Pushing with Differential Drive Dynamics in Cluttered Scenes

**arXiv ID:** 2612.29101 | [PDF](https://arxiv.org/pdf/2612.29101v1)

**作者:** Tilman Burghoff `[一作]` (Technische Universität Berlin), Wolfgang Hönig `[通讯]` (Technische Universität Berlin)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization`

本研究关注非抓取式移动操作这一难题，通过为一组差速驱动机器人规划运动，使其在杂乱环境中推动物体。其核心洞见在于：当机器人位置固定时，整个系统在运动学上表现为一辆滑移转向车，其中每台机器人相当于一个轮子，机器人的朝向决定了旋转中心；但与汽车不同的是，机器人可以围绕物体重新调整自身位置，这虽然耗费时间，却能实现更急的转弯。因此，规划器必须决定何时利用当前构型进行推动、何时进行构型重构。作者提出了一种基于优化的规划器，用于规划由弧段与重构组成的动作序列，并引入了避免固定时间离散化的约束以及闭式碰撞表述，从而支持长时域规划并实现穿越狭窄间隙的推动。该规划器被证明具有概率完备性，实验结果表明其显著优于当前全向机器人的最先进方法，同时也能高效地为非完整情形求解出有效解。作者进一步验证了模型的假设能够成功迁移到真实场景中。

---

## 836. RoPlay: Scaling Imitation Learning Creates Human-Like Agents in Multiplayer 3D Environments

**arXiv ID:** 2612.29176 | [PDF](https://arxiv.org/pdf/2612.29176v1)

**作者:** David Durst `[一作]` (Roblox), Wenzhe Shi `[通讯]` (Roblox)

**关键词:** `Machine Learning` `Data-Centric Learning` `Agentic AI` `Sequential`

本文研究了在多人游戏环境中，游戏智能体的能力水平（competency）与拟人程度（human likeness）如何随训练数据规模扩展。尽管近期通用型智能体取得了一定进展，但相关评估几乎只关注能力水平，这一问题仍未得到解答。作者提出了 RoPlay——一个观察游戏引擎状态而非像素的行为模型，其训练数据涵盖 16 款 Roblox 游戏中共计 100 万小时的人类游戏过程，约为以往游戏中最大规模扩展研究数据量的 13.3 倍。将训练数据从 1.6 万小时增加到 100 万小时，使九款游戏上的平均能力得分从 -0.96 提升至 +1.23；同时，拟人程度（以标注者将该智能体误判为人类玩家的比率来衡量）从 1.6 万小时时的 15% 上升到 25 万小时时的 28%，且该模型在这两项指标上均以显著优势超越了此前最先进的智能体。为适应实时游玩中的延迟与掉帧问题，作者提出了一种新颖的推理协议，将预测与游戏过程流水线化并行执行，并按时间戳对每个子动作进行调度；在 100 毫秒端到端延迟下，该协议能将基线胜率保持在测量噪声范围内，而在没有该协议的情况下，同一模型在 Rivals 中与运行该协议且无额外压力的自身副本对战时，1 对 1 对局的胜率最多仅为 12%。据作者所知，这是首个量化拟人程度如何随训练数据规模扩展的研究。

---

## 837. WalawAya: A Resource-Constrained End-to-End ASR Framework for On-Device Detection of Quranic Recitation and Tajweed Errors

**arXiv ID:** 2612.29162 | [PDF](https://arxiv.org/pdf/2612.29162v1)

**作者:** Eyad Nasr `[一作]` (American University of Sharjah), Reham Mohamed Aburas `[通讯]` (American University of Sharjah)

**关键词:** `Computation and Language` `Recognition` `Computational Efficiency` `Safty and Privacy` `Transformer` `Supervised Fine-Tuning` `Audio`

本文针对古兰经诵读评估的易用性与自动化难题，提出了 WALAWAYA——一款免费的离线移动应用，可在设备端以接近实时的速度检测并报告诵读错误与泰吉威德（Tajweed，诵读规则）违规之处。该系统采用一种新颖的端到端、说话人无关框架，包含两个由预训练 Whisper-tiny 检查点微调而成的模型，训练数据来自 25 位专业诵读者的录音：基础转写模型使用 477.68 小时的诵读录音进行训练，泰吉威德模型则在基础模型之上构建，使用 24.4 小时覆盖古兰经最后一卷的标注诵读录音进行训练。在验证数据上，基础模型的字错误率为 0.294%，词错误率为 1.389%，泰吉威德 F1 分数为 98.7%；在一项经机构审查委员会（IRB）批准、有 21 名普通穆斯林群众参与的真实用户研究中，泰吉威德模型的字错误率为 3.35%，泰吉威德 F1 分数为 86.37%，表明在实际使用条件下性能有所下降，但仍保持稳健。该应用使用 Flutter 部署于安卓平台，支持连续诵读，在性能最优的配置下平均响应时间为 1.03 秒，推理时需要 75 MiB 存储空间和 273 MB 内存。由于完全在设备端运行，WALAWAYA 消除了服务器成本、保护了用户隐私，同时实现了接近实时的诵读评估。

---

## 838. AutoFlow: Autoregressive Normalizing Flows for Next Vector Prediction

**arXiv ID:** 2612.29152 | [PDF](https://arxiv.org/pdf/2612.29152v1)

**作者:** Zirui Zhang `[一作]` (Rutgers University), Chengzhi Mao `[通讯]` (Rutgers University)

**关键词:** `Artificial Intelligence` `Generation` `Representation Learning` `Robotic Intelligence` `Transformer` `Large Language Model` `Flow-based Model` `Vision Language Model` `Vision-Language-Action Model` `Image` `Text` `Multimodality` `Sequential`

本文探讨了如何将下一词元预测——它为语言模型提供了理解与生成的简洁接口——扩展到图像和机器人动作等连续信号。作者提出了 AutoFlow 框架，该框架为语言模型配备了一个条件归一化流（normalizing flow）头，用于预测下一个连续向量，同时保持自回归骨干网络不变。作者报告称，与基于扩散的替代方案相比，这一表述形式能更好地连接生成与理解：为图像生成而训练的模型能够更有效地迁移到视觉理解任务，同时还能支持图文交错的推理以及机器人动作预测。此外，AutoFlow 在单次前向评估中即可生成连续输出，并直接给出其似然值。结果表明，通过 AutoFlow 实现的下一向量预测是离散与连续数据联合自回归建模的一种简洁而有效的表述形式，为全模态生成模型提供了一条新的路径。

---

## 839. Matrica: Contribution Provenance in AI-Assisted Literature Reviews

**arXiv ID:** 2612.29143 | [PDF](https://arxiv.org/pdf/2612.29143v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Data-Centric Learning` `Large Language Model` `Text` `Review/Survey Paper`

随着人工智能日益支持文献检索、筛选、证据提取与综合，当AI输出在检索工具、聊天工具、电子表格与写作工具之间流转时，源证据、模型建议与研究者决策之间的关联便难以重建。本文区分了三个概念——证据溯源、过程溯源与贡献溯源，其中后者被定义为对研究者如何评估、修改或使用证据及AI辅助以生成研究成果的记录。作者以设计科学研究方法学为指导，推导出七项设计要求，并将其实现于Matrica系统之中；这是一个开源的文献综述工作流，划分为七个可修订阶段，并通过共享的项目状态与证据矩阵相互连接。Matrica将AI建议与人类决策加以区分，支持来源核查与单元格验证，在决策日志中记录所选的修正、选择及其理由，提供项目快照与版本检查点以实现恢复，并设有独立的过程审查工作区，用于查看和批注已记录的工件与决策。本文的贡献在于提出了一种概念区分，并给出了一套已实现的架构，旨在使AI辅助文献综述工作流中具有实质性影响的人类判断可被审查。

---

## 840. EvoSynth: Self-Evolving Data Synthesis for Tool-Use Agents via Capability Diagnosis

**arXiv ID:** 2612.29131 | [PDF](https://arxiv.org/pdf/2612.29131v1)

**作者:** Yifan Zhou `[一作]`, Siheng Chen `[通讯]`

**关键词:** `Artificial Intelligence` `Data Synthesis` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `World Model` `Text` `Benchmark`

本文关注如何通过自动化数据合成来提升大语言模型在长程工具调用任务上的表现，指出现有方法往往无法针对模型的特定弱点进行优化，且依赖成本高昂的可执行环境。作者提出 EvoSynth，一种自进化、无需执行的数据合成框架，能够依据模型当前的能力与薄弱环节动态调整合成训练数据的分布。其核心机制是维护一棵层次化能力演化树（HCET），通过分析评测失败案例，将泛化的能力节点细化为更具体的子节点，进而指导有针对性的数据合成。作者还引入了一个基于大语言模型的世界模拟器，用于直接模拟工具交互过程中的环境观测，从而无需真实的可执行环境。仅通过在合成目标轨迹与历史数据集上进行监督微调，该方法训练得到的 Qwen3-8B 模型在 MCP-Universe、MCP-Atlas、Claw-Eval 和 Toolathlon 上分别提升了 +26.80%、+34.31%、+17.24% 和 +5.91%。最终模型在多个基准上优于所有 8B 至 14B 参数规模的智能体训练基线，并在部分任务上超越了规模大得多的基础模型。

---

## 841. Verifiable Literature Surveys with an Agent Skill: Evaluation on Three Benchmarks and Refinement from Its Own Traces

**arXiv ID:** 2612.29140 | [PDF](https://arxiv.org/pdf/2612.29140v1)

**作者:** Li Ju `[一作]` (WisPaper.ai), Qi Zhang `[通讯]` (WisPaper.ai)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Retrieval` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Review/Survey Paper` `Benchmark`

本文提出了 ACADEMIC-LITERATURE，一种智能体技能，使编码智能体能够撰写参考文献基于检索记录而非由模型生成的文献综述：检索结果进入只追加式账本，模型引用不透明的键，由脚本渲染参考文献列表并拒绝缺失的键，读者子智能体则将每篇论文的图表记录在证据文件中，用于核对综述中的数字。首个版本在 DAS-Bench、SurveyLens 和 SurveyBench（150 个主题）上与共享同一检索服务、生成器和评审器的检索增强基线进行了评估，并在 DAS-Bench 上与未配备该技能的同一智能体进行了对比，主要分析是在首次对比之后预注册的。该技能在 DAS-Bench 总分上领先单次调用基线，但一个被要求尽可能多写的基线缩小了其与获得相同论文的另一基线之间差距的 60%–71%，而一个模板化研究表格又消除了其余大部分差距；与未配备该技能的同一智能体相比，在主评审下领先 +0.01（95% 置信区间），在交叉评审下领先 +0.07。大纲方面表现持平，内容上的领先优势则取决于评审者。该技能最清晰可测的贡献在于参考文献质量：有缺陷的参考文献少于模型撰写的（8.0% 对 14.3%；审核后为 1.4% 对 7.8%），也少于未配备该技能的智能体（1.4% 对 5.4%），且没有凭空捏造的文献，不过在抽样的数值句子中有 12% 存在所引数字含义有误的问题，这是数字核查无法发现的。SkillRefiner 诊断了 192 条轨迹；人工编辑的改进在留出的 SurveyLens 大纲得分上带来 +0.80 至 +1.62 分的提升，使其不再落后于基线，而机械式添加标题的收益仅为其四分之一或更少。作者还指出，评审者会奖励长度、在内容上趋于饱和，并将缺失的发表场所视为格式不佳而扣分。

---

## 842. When the target is still in the input: how added corruptions change what masked pretraining learns in medical imaging

**arXiv ID:** 2612.29120 | [PDF](https://arxiv.org/pdf/2612.29120v1)

**作者:** Tirthajit Baruah `[一作]` (Indian Institute of Science), Punit Rathore `[通讯]` (Indian Institute of Science)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Representation Learning` `Transformer` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Computed Tomography`

本文研究了在医学图像自监督预训练中，将多种损坏方式（掩码、噪声、旋转）组合使用时，为何无法可靠地学到优于最佳单一损坏方式的表征。作者在一个小型视觉Transformer上，利用CT和MRI数据开展受控实验，在与掩码并行地加入噪声、旋转或未做改动的图像块副本的条件下，比较了编码器冻结特征在多项任务上的表现，包括CT中的器官分类、MRI中的前列腺分割以及胸部CT中的新冠病灶分割。核心发现是：在依赖解剖结构的任务上，加入任何损坏方式都从未提升冻结特征的质量，反而常常使其变差，且这种影响主要源于所加损坏方式自身的目标函数，而非掩码频率的降低；值得注意的是，未改动副本这一条件（其目标仍存在于输入中）造成的损害最大。然而，在胸部CT病灶分割任务中，加入噪声确实提升了性能，且各条件之间的差异在冻结编码器加少量标签时最为显著，经微调后基本消失。一个简洁的形式化分析解释了上述结果：掩码的损失仅在隐藏块上计算，因此编码器对可见块的表征不受约束，而所加损坏方式若其目标仍保留在输入中，便以极小的掩码目标代价填补了这一表征自由度，且不会与其梯度相冲突；至于这样做有益还是有害，则取决于下游任务需要的是解剖信息还是局部外观信息。作者将研究结论提炼为四条实用准则，用于设计医学图像预训练中的单一及复合图像块损坏方式。

---

## 843. Mosaic: Improving Out-of-Distribution Detection in Vision Transformers with Patch Representations

**arXiv ID:** 2612.29092 | [PDF](https://arxiv.org/pdf/2612.29092v1)

**作者:** Md Tawheedul Islam Bhuian `[一作]` (State University of New York at Binghamton), Kyoung-Don Kang `[通讯]` (State University of New York at Binghamton)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Classification` `Representation Learning` `Transformer` `Image`

分布外（OOD）检测对于视觉模型在安全敏感场景中的可靠部署至关重要，然而现有的事后OOD检测器主要依赖倒数第二层的全局表征，可能忽略了补丁词元（patch token）中所保留的分布信息。作者首先利用类条件马氏距离考察了这一不足，发现在相同的分布内接受率下，全局表征与补丁表征所检测出的OOD样本存在部分差异。为解决该问题，他们提出了Mosaic——一种事后OOD检测器，它将补丁词元表征聚合为图像描述符，对其类条件几何结构进行独立建模，并将全局特征空间与补丁特征空间中计算得到的马氏距离相结合，且无需修改预训练骨干网络。在多种视觉Transformer架构与预训练目标上的大量实验表明，Mosaic能够持续提升OOD检测性能：在类别均衡和长尾两种校准设置下，其平均FPR95相较于全局特征基线分别降低了4.84至4.86个百分点。

---

## 844. Artificial intelligence assistant versus manual search of national and local clinical guidelines by doctors (Clinical Arena): randomised crossover study

**arXiv ID:** 2612.29127 | [PDF](https://arxiv.org/pdf/2612.29127v1)

**作者:** Samuel Thio `[一作]` (King's College London), Richard Dobson `[通讯]` (King's College London)

**关键词:** `Computation and Language` `Retrieval` `Safty and Privacy` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Biomedical Data`

这项随机、交叉、顺序平衡设计的研究旨在评估一种能够检索并引用国家及地方临床指南的人工智能助手，与手动检索相同指南相比，能否提高医生回答临床问题的速度、准确性和安全性。研究在英国在线环境中使用书面临床病例情境，纳入156名执业医生（60名全科医生、68名全科医学培训学员及28名其他专科医生），每人回答6个病例情境——其中3个使用大语言模型助手，另外3个为匹配的病例情境采用手动检索方式作答——评分者对研究分组设盲。由于计时器故障，842个回答中仅有453个（54%）记录了时间，但在这些记录中，使用助手的中位时间为121秒，而手动检索为158秒（时间比0.74，95%置信区间0.63～0.88）。人工智能助手组的准确性显著更高，完全正确的回答为243/420（58%），而手动检索组为196/422（46%）（比值比1.78，95%置信区间1.30～2.44），同时满足非劣效性和优效性标准；使用助手时不安全的回答较少（3.3%对7.6%；安全回答的比值比为3.38，95%置信区间1.50～7.64）；医生报告使用助手时信心更高（比值比1.82，95%置信区间1.27～2.60）。在一项探索性分析中，助手自身给出的建议在353次对话中有312次完全正确（88%）。作者得出结论：与手动检索相比，该人工智能助手缩短了回答时间、提高了准确性和安全性并增强了医生的信心，但同时提醒，鉴于计时数据缺失比例较高，对时间估计结果的解释应谨慎。

---

## 845. Survey-to-Text Representation Learning for Cross-Instrument Predictive Modelling with Bootstrap-Regularised Uncertainty Quantification

**arXiv ID:** 2612.29090 | [PDF](https://arxiv.org/pdf/2612.29090v1)

**作者:** Sara Matijevic `[一作]` (University of Oxford), Christopher Yau `[通讯]` (University of Oxford)

**关键词:** `Artificial Intelligence` `Classification` `Domain Adaptation` `Representation Learning` `Optimization` `Transformer` `Large Language Model` `Text` `Tabular` `Biomedical Data`

许多测量同一潜在构念的调查工具由于在题目设置、量表形式和计分体系上存在差异而互不兼容，导致在一个工具上训练的预测模型无法应用于另一个工具，也阻碍了对使用不同问卷测量的多个队列进行合并分析。为解决这一问题，作者提出了一种语义调和框架：利用大语言模型将结构化的调查回答转化为自然语言叙述，再将这些叙述嵌入到共享的语义空间中，并在所得表示之上训练预测模型。由于叙述生成本质上具有随机性，该框架通过一个方差正则化的目标函数以及一种基于嵌入扰动的扩展来显式地刻画这种变异性。在两项健康调查和两种语言模型后端的评估中，跨不兼容工具合并数据始终提升了判别性能（AUC为0.762，而单独使用为0.723），并显著降低了叙述带来的预测变异，即不同叙述之间预测风险的变化从4.4个百分点降至2.6个百分点。在新冠疫情背景下因SF-12问卷临时停用而产生的真实部署场景中，合并模型相较于仅在单一工具上训练的模型保持了更为稳定的预测，表明语义调和无需共享问卷条目或共享受访者即可实现跨不兼容调查工具的预测建模。

---

## 846. Specific or Generic? Localising Order Effects in LLM Judgements Across Two Cognitive Paradigms

**arXiv ID:** 2612.29082 | [PDF](https://arxiv.org/pdf/2612.29082v1)

**作者:** Sagar Uprety `[一作]` (University College London), Dawei Song `[通讯]` (Open University)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文通过考察顺序效应——即判断结果随相同信息呈现顺序而变化的情形——来研究大语言模型如何再现人类的认知偏差。作者考察了两个彼此独立的实验范式：其一是 Tversky 和 Gati 的相似性判断任务，在该任务中，当被比较的两个条目顺序互换时，人类的评分会发生偏移；其二是陪审团决策任务，其中辩方证据会依据其之前出现的控方案件而提高或降低对被告有罪的置信度。作者使用四个开放权重模型，直接从模型的评分分布中测量这两种效应，随后采用 logit lens（对数几率透镜）与激活修补（activation patching）方法来定位这些效应产生于网络的何处。关键在于，每个范式都配有一个理论上预测不会出现顺序效应的控制条件，而这些控制条件从根本上改变了结论：若仅单独报告，某些干预手段看似能干净利落地定位某一偏差，但在本应不存在效应的条件下，这些干预同样引发了同等强度的反应；此外，模型表面上呈现出类人特征的陪审团判断反转，多数实为测量方式造成的假象。作者据此得出结论：在尚未证明某一干预手段在偏差本应缺失的条件下不产生任何效应之前，就不能声称该干预定位了某种认知偏差，这凸显了在偏差的机制可解释性研究中设置控制条件的必要性。

---

## 847. Juno: a Volumetric Foundation Model for Breast MRI

**arXiv ID:** 2612.29117 | [PDF](https://arxiv.org/pdf/2612.29117v1)

**作者:** Vivien van Veldhuizen `[一作]` (Netherlands Cancer Institute), Kevin B. W. Groot Lipman `[通讯]` (Netherlands Cancer Institute)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Classification` `Representation Learning` `Transformer` `Contrastive Learning` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Benchmark`

乳腺磁共振成像（MRI）是一种多序列、三维容积成像方式，广泛用于癌症筛查、诊断和治疗监测，但该领域的深度学习模型受限于稀缺的专家标注和单一任务专用化，而已在广泛放射影像数据上训练的医学影像基础模型几乎不包含或不包含乳腺MRI数据。为填补这一空白，作者提出了Juno——一个采用DINOv2风格自监督预训练的三维视觉Transformer，预训练数据来自11,260名患者的27,732次未标注乳腺MRI检查；同时构建了一个涵盖五个数据集的统一基准，任务包括肿瘤、乳腺和纤维腺体组织分割、全局影像属性、病灶分类以及分子亚型预测。在使用冻结表征进行评估时，Juno-3D-B在三项主要分割任务上取得了最高的平均Dice系数，其三维配置在全部三项任务上均优于对应的二维版本；采用全容积微调并增加输入深度后，其肿瘤平均Dice与nnU-Net相当。然而，该基准也显示，乳腺密度、体质指数（BMI）和假体状态在多个冻结编码器中均可获取，而病灶检出与特征刻画则捕捉较弱，分子亚型目标在主实验协议下对所有受评估编码器而言仍具挑战性。分类任务未表现出三维处理带来的一致优势。作者公开了Juno的模型权重，作为乳腺MRI分割的可复用骨干网络，并提供了相应基准，以明确当前哪些任务已被冻结表征良好支持、哪些仍然困难。

---

## 848. Growing in the Right Coordinates: Schur-Gated Function-Preserving Network Expansion

**arXiv ID:** 2612.29153 | [PDF](https://arxiv.org/pdf/2612.29153v1)

**作者:** Nazanin Ahmadi Daryakenari `[一作]` (Brown University), George Em Karniadakis `[通讯]` (Brown University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency`

为应对在不改变已有预测的前提下为已训练神经网络扩充容量的挑战，本文提出了 Sketch-Schur-OST——一种同时考虑表示互补性与优化几何的保函数网络扩展方法。其核心机制采用单一的条件化 Schur 度量，同时确定哪些候选方向能在继承的切空间之外提供额外信息、这些方向应如何相对于现有参数进行传输，以及所得坐标应如何通过一个完整的对称正定（SPD）架构门控进行条件化。作者表明，该构造在插入时能够保持继承的函数不变，将支撑集的创建与条件化分离，并对相应的阻尼校准度量给出精确的因子分解；同时，共享草图（sketch）形式与行空间对偶使该方法在无需显式构造完整联合雅可比-候选设计矩阵的情况下即可实际运行。在受控的增长实验中，这一统一构造始终能在有限预算下取得优于匹配的无门控方案与顺序扩展方案的优化效果，且这些增益在坐标预算、更长训练时长、自适应优化、异质候选库以及更大的继承模型等设置下均持续存在。作者也指出了局限性：激进的低维草图采样可能超出其理论保证的适用范围，而当可以从头重新训练时，更强的架构可能仍是更好的选择。

---

## 849. ESPA: An Efficient and Secure Personal Assistant Powered by Trillion-Parameter Models on Consumer Devices

**arXiv ID:** 2612.29160 | [PDF](https://arxiv.org/pdf/2612.29160v1)

**作者:** Zhixuan Liu `[一作]` (DAGroup, Peking University), Daquan Zhou `[通讯]` (DAGroup, Peking University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Retrieval` `Transformer` `Large Language Model` `Agentic AI` `Mixture of Experts` `Retrieval-Augmented Generation` `Text`

依赖云端推理的个人AI助手引发了隐私方面的担忧，而在消费级笔记本电脑和手机上本地运行前沿规模的模型仍然极具挑战。作者认为，通过对输入token进行分块、并将模型权重分布到整个存储层次结构中（而非仅依赖传统上为大规模模型推理所分配的内存），可以显著提升本地设备的有效推理能力；此外，通过将数据搬运与计算重叠执行，并主动预测缓存复用模式，还可以进一步提高推理吞吐量。基于这一洞见，他们提出了ESPA——一个设备端个人助手系统，在最小化整个智能体技术栈中冗余数据搬运的同时，通过沙箱化执行机制强制实现对敏感个人数据的用户授权访问。ESPA整合了三项互补的创新技术：LUMI，一种分层专家缓存引擎，可对超出设备原生内存容量的模型实现比特精确推理；Log-Structured Context（日志结构化上下文），通过增量式缓存复用消除冗余的上下文处理；以及FusedSearch，将多轮信息检索整合为单次有界操作，从而同时降低上下文开销与数据搬运量。作者报告称，ESPA可在配备24 GB GPU的笔记本电脑上运行1.6万亿参数的模型，在配备12 GB内存的手机上运行7480亿参数的模型，所支持的模型规模分别达到现有本地系统的2.1倍和16倍；其解码速度最高比oMLX快15倍，将后续对话的首token生成时间从3秒降至0.1秒以下，并使返回给模型的检索文本量减少6.3倍。这些结果表明，大规模个人AI可以在本地运行，同时让用户保持对自身数据的控制权。

---

## 850. MirageBench: When Does Lagged Causal Discovery Survive Latent Confounding?

**arXiv ID:** 2612.29138 | [PDF](https://arxiv.org/pdf/2612.29138v1)

**作者:** Yutong Xia `[一作]` (National University of Singapore), Roger Zimmermann `[通讯]` (National University of Singapore)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Time Series` `Benchmark`

潜在混杂（即某个未被观测的共同原因同时影响多个可观测变量，从而诱导出被误认为直接因果关系的虚假依赖）是观测性多变量时间序列因果发现中一个长期存在的难题。本文在平稳线性高斯向量自回归框架下研究该问题，其中以直接的滞后关系作为明确的结构目标，并提出了 MirageBench 基准，该基准在保留滞后边真值的同时，可变地调整混杂强度、可观测变量数目、记录长度以及潜在驱动因子的数量。为比较异质方法的输出，作者提出了 POLE——一种输出感知的评估协议，分别评估配对排序、工作点、滞后定位与误差控制。受控实验表明，各方法在不同评估层次上的表现存在异质性：近乎完美的配对排序与潜在混杂下的大量错误发现并存。在强混杂条件下，若干选择器在较宽的观测截面下取得了更低的错误发现比例，但有时以牺牲边的检出功效为代价；而在固定截面下延长记录长度并不能带来同等的误差降低。恢复性能取决于具体的选择器、潜在驱动因子的数量以及可用的观测资源，这表明潜在混杂下的可靠性取决于评估的内容、所使用的方法以及可获取的数据。

---

## 851. Spec-WAM: Efficient World-Action Models with Feedback-Grounded Speculative Inference

**arXiv ID:** 2612.29141 | [PDF](https://arxiv.org/pdf/2612.29141v1)

**作者:** Siyuan Yang `[一作]` (Texas A&M University), Zhengzhong Tu `[通讯]` (Texas A&M University)

**关键词:** `Robotics` `Computational Efficiency` `Robotic Intelligence` `Optimization` `Transformer` `Diffusion model` `World Model` `Vision-Language-Action Model` `Video` `Image` `Sequential` `Multimodality`

世界-动作模型（WAMs）能够基于视频生成先验产生机器人动作，但其迭代去噪过程会在响应新观测时引入延迟。尽管在动作执行期间提前计算可以缩短这一延迟，但预测出的视频与动作可能与实际到达的观测不一致。为解决该问题，本文提出了Spec-WAM——一种免训练（training-free）的推测式推理框架：预训练的WAM会在所需时刻到来之前对已起草的视频与动作状态进行校验；当机器人执行当前动作块时，同一个预训练WAM会起草下一段视频-动作轨迹，待真实观测到达后，通过校验的草稿被直接复用，未通过校验的则回退到并行恢复流程。在每个控制决策内部，Spec-WAM对模型的干净动作估计进行外推，以起草后续的去噪状态，并通过单次批量查询完成校验，从而使每次顺序调用可推进多个去噪步骤。在RoboTwin 2.0的未见指令任务上，Spec-WAM在三种WAM上均保持了与原生推理相当的任务成功率；结合Next Forcing时，其成功率达到93.2%，平均反馈到动作延迟为147毫秒，约为Faster-WAM的一半，而后者是通过重新训练模型生成更少未来视频来实现加速的。在真实的Franka-FR3机械臂上，Spec-WAM将OpenWAM的平均延迟降低了1.78倍。

---

## 852. Zero-Budget Denoising for Optimizing Differentially Private Synthetic Data Generation

**arXiv ID:** 2612.29134 | [PDF](https://arxiv.org/pdf/2612.29134v1)

**作者:** Weizhao Jin `[一作]` (Amazon Web Services), Tancrede Lepoint `[通讯]` (Amazon Web Services)

**关键词:** `Cryptography and Security` `Data Synthesis` `Safty and Privacy` `Optimization` `Generation` `Text` `Graph`

本文关注的是私有化演进（Private Evolution，PE）这一仅可通过 API 访问的差分隐私（DP）合成文本生成框架中，带噪最近邻投票直方图利用不足的问题——在该框架中，每一轮迭代都要在这一直方图上消耗隐私预算以挑选合成候选样本。作者提出 GRE，一种去噪器，它对带噪直方图、合成候选图以及公开投票和约束进行差分隐私后处理，通过求解单个凸规划问题，将和为 N 的单纯形约束与候选 kNN 图上的拉普拉斯平滑性结合起来；这两种正则化项是互补的，因为单纯形约束保留了已知的总量却忽略了几何结构，而图惩罚项利用了几何结构却不施加直方图约束。作者指出，直方图误差最小化、单次排序准确率最大化与闭环 PE 生成质量之间并无严格的关联，因此他们采用一种自由度法则来设定平滑强度，其目标是闭环生成质量。在采用 top-N 选择的端到端实验中，GRE 在 AG News 上于所测试的全部四种隐私预算下都将 MAUVE 提升至高于 AugPE 的水平，但在 DBpedia 上却使其下降，这表明该方法的收益依赖于具体数据集。

---

## 853. CuVerFlo: An Agentic Harness for Generating Formally Verified Rust CUDA Kernels

**arXiv ID:** 2612.29125 | [PDF](https://arxiv.org/pdf/2612.29125v1)

**作者:** Mahadi Hasan `[一作]` (University of Dhaka), Wenxi Wang `[通讯]` (University of Virginia)

**关键词:** `Software Engineering` `AI Code Assistant` `Optimization` `Large Language Model` `Agentic AI` `Text` `Benchmark`

随着Rust在CUDA内核开发中的应用日益广泛，其所需要的大量工程投入促使人们借助大语言模型编码智能体，但智能体生成的内核中的缺陷可能悄然破坏数值结果，从而对模型训练构成严重风险。为解决这一问题，作者旨在借助Verus对智能体生成的Rust CUDA内核是否满足其规约进行形式化验证，这需要建模单精度算术与并行执行。他们提出了CuVerFlo——一个智能体式验证框架，将kfloat（一个可信浮点公理库）与可信的GPU执行模型相结合，并利用Verus的反馈引导智能体改进内核与证明，拒绝规约变更和未经授权的假设，扫描编译生成的并行线程执行（PTX）代码以检出不兼容指令，并在GPU上运行经过验证的内核、将其输出与一个经过验证的参照结果进行比对。在每项任务限定验证器调用预算的条件下，作者使用前沿智能体对涵盖五类运算组的30个Rust CUDA内核任务进行了评估，表现最佳的智能体解决了全部任务，生成的内核均通过形式化验证，并通过了旨在检测奖励作弊（reward hacking）的强化测试。

---

## 854. SWELSP: Symbol-Indexed Navigation for Efficient Coding Agents

**arXiv ID:** 2612.29124 | [PDF](https://arxiv.org/pdf/2612.29124v1)

**作者:** Gwihwan Go `[一作]` (Tsinghua University), Yu Jiang `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Computational Efficiency` `Large Language Model` `Agentic AI` `Text` `Benchmark`

编码智能体在通过文本搜索和代码读取来探索代码仓库时，往往会消耗大量的 token 预算，而这些操作返回的仅是基于行的代码片段，通常需要额外的查询才能确定完整的定义以及符号之间的引用关系。现有降低此类开销的方法（如上下文剪枝或结构化导航）可能引入额外的依赖，例如辅助模型或专用的分析流水线，而且仅仅提供导航工具并不能保证其在现有智能体工作流中被有效使用。作者提出了 SWELSP，一种基于符号索引的导航接口，它通过将语言服务器协议（LSP）与智能体已有的工作流相连接，在 bash 输出中增补符号标识符，使智能体能够直接利用这些标识符检索定义和引用。评估结果表明，在保持两个基准测试任务性能不变的前提下，SWELSP 在 SWE-bench Multilingual 上将 API 成本降低了 10.1%–21.3%，在 SWE-QA 上降低了 19.8%–29.6%，这是通过减少基于文本探索过程中的中间搜索和分窗口代码读取实现的。此外，在 OpenHands 框架内，与 Serena 和 AiderMap 等流行的开源工具相比，SWELSP 在每解决一个任务的成本方面表现最优。

---

## 855. StereoGraft: Training-Free Text-To-Stereo Video Generation Via Stereo Branching

**arXiv ID:** 2612.29130 | [PDF](https://arxiv.org/pdf/2612.29130v1)

**作者:** Israel Ben David `[一作]` (Hebrew University of Jerusalem), Dani Lischinski `[通讯]` (Hebrew University of Jerusalem)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Image Translation` `Depth Estimation` `Computational Efficiency` `Transformer` `Diffusion model` `Video` `Text` `Image` `Multimodality`

立体视频生成需要产出在共享表面上保持一致、同时又能连贯地合成仅单眼可见区域的两个视角。StereoGraft 是一种免训练方法，它利用"从中间视频预测中估计出的深度在采样早期、即在精细外观细节显现之前就已趋于稳定"这一观察，将冻结的文本到视频模型转化为可控的立体视频生成器。由此可以从左视图正在进行的采样轨迹上分支出右视图，采用深度引导的潜变量扭曲实现，从而将大部分采样步骤留给新可见区域的合成；同时借助供体链（donor chain）机制周期性地刷新共享表面，使其与不断演化的左视图对齐，并在去遮挡区域保留右分支自身的预测。该方法无需修改生成器的权重或架构即可支持并行采样，同一技术还可通过反演将已有视频转换为立体视频，并对立体分离程度实现直接控制。在 Wan 2.1 和 LTX-2.3 上的实验表明了该方法对不同视频骨干网络的适用性；在 Wan 2.1 上，StereoGraft 在两项任务的全部四种视差设置下均取得了所评估方法中最优的立体质量与右视图图像质量评分，在真实视频转换任务中相比最接近的免训练基线将多视图不一致性降低了 18%–22%，并且从文本生成立体视频所需时间不到其一半。

---

## 856. Beyond Training in Human Activity Recognition: Weight-Space Programming with LLMs

**arXiv ID:** 2612.29121 | [PDF](https://arxiv.org/pdf/2612.29121v1)

**作者:** Lorenzo Calisti `[一作]` (University of Urbino), Emanuele Lattanzi `[通讯]` (University of Urbino)

**关键词:** `Artificial Intelligence` `Classification` `Recognition` `Computational Efficiency` `Convolutional Neural Network` `Large Language Model` `Time Series` `Sequential`

权重空间编程（Weight-Space Programming, WSP）是一种新兴范式，其中通用大语言模型直接撰写神经网络参数，而非通过基于梯度的优化来学习这些参数。本文对WSP在可穿戴人体活动识别中的应用进行了实证研究。研究使用三种Claude模型（Haiku、Sonnet和Opus），在四个公开数据集上为一个固定的、零初始化的一维卷积神经网络分配权重和偏置，采用渐进式协议，逐步提供更多信息——从仅提供领域知识，到提供汇总的评估反馈，最后到每类提供少量带标签的样本窗口。Opus仅依靠先验知识取得了41.5%的平均准确率，在引入反馈后提升至66.1%，在协议结束时于四个数据集中的三个上达到79%–81%。然而，传统的监督训练在所有数据集上均优于WSP，即使仅使用10%的训练数据也是如此。此外，每次WSP实验耗时39–62分钟，消耗1770万–2430万个词元，对应约3.3–50千瓦时的能耗，而基于梯度的训练仅约需6瓦时。这些结果表明，WSP将网络构建的成本从数值优化转移到了大语言模型推理，引发了人们对其在从零构建分类器方面便利性的实际担忧。

---

## 857. On Confidence Estimation in Knowledge-Based Visual Question Answering

**arXiv ID:** 2612.29107 | [PDF](https://arxiv.org/pdf/2612.29107v1)

**作者:** Jan Strich `[一作]` (University of Hamburg), Gonzalo Iglesias `[通讯]` (Amazon AGI)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Safty and Privacy` `Transformer` `Vision Language Model` `Retrieval-Augmented Generation` `Image` `Text` `Multimodality`

部署在智能眼镜、博物馆导览和教育工具等面向用户应用中的视觉-语言模型，即便能够从外部知识库中检索信息，仍可能自信地生成错误内容，这构成了视觉问答系统的一项关键挑战，因为不真实的回答会传播错误信息并削弱用户信任。为解决这一问题，作者提出了 Dual——一个轻量级的基于多层感知机（MLP）的置信度估计器，它在冻结的视觉-语言模型的隐状态上进行训练，并同时以图像和检索到的文本作为依据；在训练过程中，该探针会接触到将图像遮蔽、以及将检索到的上下文移除或篡改后的输入。在三种视觉-语言模型和三个基于知识库的视觉问答数据集上，Dual 在域内和域外设置下的校准效果均显著优于当前最先进的模型，并且从有真实上下文到无上下文的情况下，它表现出最低的校准误差。在一种模拟的"回答或拒答"策略中，Dual 在作答与弃答之间提供了最佳权衡，使视觉-语言模型能够通过设定单一固定阈值，对最可能出错的问题选择不予回答。

---

## 858. Fit for Purpose? Multi-Stakeholder Perspectives on Evaluations of Language-Based AI in Policing

**arXiv ID:** 2612.29100 | [PDF](https://arxiv.org/pdf/2612.29100v1)

**作者:** Mackenzie Jorgensen `[一作]` (Northumbria University), Marion Oswald `[通讯]` (Northumbria University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Audio`

英格兰和威尔士的警察部队正在迅速建设和采购基于语言的AI系统以提升生产力，然而这些系统不准确的输出可能产生负面的现实影响，从而削弱"基于共识的警务"模式。当前的自动语音识别（ASR）和大语言模型（LLM）评估并未充分应对警务领域的复杂性及其在司法系统中产生的连锁效应。为探究何种评估框架能够帮助警方判断基于语言的AI系统是否胜任其用途，作者于2025年11月召集了一场为期1.5天的多方利益相关者研讨会，参与者包括警方、政府、公民社会和业界代表，共同审视了两个ASR和两个LLM警务应用场景的评估需求。对研讨会数据进行反思性主题分析后发现，尽管大多数技术性问题并非警务领域所独有，但其潜在影响构成了更为复杂的挑战：标准评估指标并不充分，且警方可能缺乏独立设计和运行此类系统评估的资源。作者概述了若干项要求，涵盖所需数据、测量内容以及应由谁来开展评估等方面，并建议：如果无法对警务领域内的ASR和LLM系统进行稳健的评估，各警察部队在部署之前应采取高度审慎的态度。

---

## 859. Playing with Fire: A Systematic Study of Infrastructure-as-Code Security and its Ecosystem

**arXiv ID:** 2612.29095 | [PDF](https://arxiv.org/pdf/2612.29095v1)

**作者:** Mojtaba Moazen `[一作]` (KTH Royal Institute of Technology), Musard Balliu `[通讯]` (KTH Royal Institute of Technology)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Anomaly Detection` `Text`

基础设施即代码已成为管理云基础设施的标准方式，但其安全影响却鲜有系统性的关注。本文基于Terraform的架构、执行生命周期与信任边界，首次对Terraform生态系统进行了系统性安全分析，识别出五类威胁，涵盖供应链、输入与控制平面、运行时执行、核心产物以及状态/后端攻陷，并通过概念验证攻击验证了其可行性。分析表明，安全性在很大程度上取决于攻击者可控的输入如何在Terraform各模块间传播至安全敏感操作，由此促使我们设计并实现了TFlow——一个可配置的跨模块静态分析器，用于源到汇的可达性分析。对由亚马逊、谷歌和微软维护的75个选定仓库的评估显示，TFlow在49个仓库中识别出162条候选路径，经人工验证确认其中47个仓库存在144条可利用的漏洞流，精确率达88.9%；此外，基于TFlow及补充分析提交的11份上游漏洞报告共涉及14个不同仓库，均已获维护者确认。将TFlow应用于来自82,749个仓库的394,004个Terraform程序后，在所分析的各威胁子类中发现了数千条候选安全流；而12条检测策略表明，在150万个文件中仅6.9万个（4.55%）包含Terraform原生的防御机制，说明显式的安全加固在实际Terraform代码中十分罕见。

---

## 860. HERON-WorldRUA-Preview: Agentic Robots That Understand Their World Instead of Memorizing Tasks

**arXiv ID:** 2612.29099 | [PDF](https://arxiv.org/pdf/2612.29099v1)

**作者:** Baorui Ma `[一作]` (ScalaBot), Chen Yu `[通讯]` (ScalaBot)

**关键词:** `Robotics` `Robotic Intelligence` `Agentic AI` `Vision Language Model` `Image` `Text` `Multimodality`

在控制回路中采用冻结视觉语言模型的智能体机器人，理论上应能仅通过新的指令实现跨任务泛化，然而当前领先的智能体系统却依赖逐任务编写的程序、技能页面和练习记忆，这些内容编码了针对特定场景调优的执行细节，因而无法迁移到其他任务或新物体上。作者对已公开的智能体系统进行分析后发现，瓶颈在于执行而非推理，尤其集中在细粒度接触与部件装配类任务上——大多数智能体在此类任务中失败——其根本原因在于将策略编码为代码却未对物理环境进行建模：由于缺乏对场景几何和被抓取物体的跟踪以在执行前验证动作，智能体只能在意外接触或抓取失败发生之后才察觉，从而无法进行恢复。为此，作者提出 WorldRUA，一种双层智能体机器人架构，其共享能力层将机器人本体、场景几何和被抓取物体建模为代码中的显式状态：在每个回合内，内层循环从标定的 RGB 视角写入该状态，在执行前通过零步"空跑"验证候选轨迹，并借助腕部相机的夹爪开合感知与接触反射在线修正状态；而任务层级的描述则被简化为一个成功判据以及至多五条不含数值的可选文本提示。在不使用练习、逐任务程序或深度输入的情况下，WorldRUA 在 RoboDojo 上取得无提示 71.74%、有提示 74.44% 的成功率，超过官方榜首的 68.87%，并以 89.7% 的成功率零样本迁移至 126 个未见过的 RoboVoLo 任务。代码将公开发布。

---

## 861. EMCoP: Efficient Multi-Task Cooperative Perception

**arXiv ID:** 2612.29142 | [PDF](https://arxiv.org/pdf/2612.29142v1)

**作者:** Advait Gupta `[一作]` (University of California, Riverside), Amit Roy-Chowdhury `[通讯]` (University of California, Riverside)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Autonomous Driving` `Computational Efficiency` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Image`

协同感知使互联智能体能够通过交换来自不同视角的信息来理解其周围环境，但现有方法通常针对单个感知任务优化信息共享，而非面向路径规划与避障等安全关键决策所需的多任务同时执行。若采用为所有任务独立交换信息的朴素做法，将给共享带宽带来沉重负担；然而作者观察到，不同任务往往提供重叠的信息——例如检测与分割均可表明某一区域被占用——因此同时共享两者的额外特征可能改善各自的预测结果，却对规划路径并无助益。为解决这一问题，本文提出了EMCoP，一种高效的多任务协同感知框架，它训练单一的强化学习策略，在决定当前场景中每个任务应共享多少信息时联合考虑所有任务，并通过该决策对智能体规划路径的影响来评估决策空间，从而使策略学会哪些信息组合既能保持较低的路径误差与碰撞率，又能最小化通信开销；该框架还通过识别近期接收的信息仍然足够的重复出现情形，进一步降低通信量。在V2X-Sim协同驾驶场景中进行的评估与大量实验表明，相对于每个智能体不加筛选地广播全部任务信息的完全共享方式，EMCoP最多可将通信量降低73%。

---

## 862. From Relevance to Decision Value: Low-Overhead Trajectory-Grounded Memory Valuation and Selection for LLM Agents

**arXiv ID:** 2612.29081 | [PDF](https://arxiv.org/pdf/2612.29081v1)

**作者:** Hao Zhou `[一作]` (Samsung Research America), Zhang `[通讯]` (Samsung Research America)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Sequential` `Benchmark`

本文研究了如何为大语言模型（LLM）智能体定义记忆单元的价值的这一问题，指出已有方法通常以相关性或新颖性作为替代指标，而生成式选择器和习得的记忆策略则需要额外的训练与交互。作者观察到，许多现实中的智能体在有界的工作流领域内反复运行，并随时间自然积累执行历史，因此他们采用以决策为中心的视角，将记忆价值定义为其在查询条件下对下游任务效用的贡献。基于该定义，他们提出了基于轨迹的价值感知记忆（VAM）估计器，可直接导出一种低开销的Top-K记忆选择方法，无需额外的可学习选择器或采样回滚。为回答所估计的价值在何时能够有意义地反映下游记忆贡献，他们给出了平均边际贡献的解释；为确定多少轨迹证据足以支撑可靠的估值，他们推导了一种估值可靠性评估（VRA）方法，用于量化可用轨迹证据对估值可靠性的支持强度。在HotpotQA、ALFWorld和ToolBench上的实验表明，该方法在工具调用、多跳问答和交互式决策等任务上均取得了良好的性能—成本权衡。在ALFWorld上的跨任务评估进一步显示，仅由训练任务轨迹估计的价值即可有效支持结构匹配但未见过的测试任务的记忆选择，而无需使用测试任务轨迹进行估值；额外分析证实VRA能够刻画轨迹证据的充分性，且VAM会随着执行历史的积累而逐步提升下游效用。

---

## 863. Gated Delta Hyper-Connections: Separating Residual Mixing from State Retention

**arXiv ID:** 2612.29156 | [PDF](https://arxiv.org/pdf/2612.29156v1)

**作者:** Junyuan Shang `[一作]`, Yongqi Zhang `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

本文探讨的问题是：超连接（Hyper-Connections，HC）将 Transformer 的残差通路扩展为多条流，而流形约束超连接（Manifold-Constrained Hyper-Connections，mHC）则稳定了跨流混合，但仅靠混合并不能控制跨层保留多少所携带的状态：在精确双随机混合下，流平均分量（共模分量）不会衰减，反而随着各层不断写入新输出而持续累积。对训练后模型的测量显示，该共模分量沿深度方向的增长速度快于其余状态，同时写入门（write gate）在训练过程中变得更加集中并损失质量。为解决这一问题，作者提出了门控增量超连接（Gated Delta Hyper-Connections，GDHC），通过结合全局衰减与写入对齐的擦除来引入显式的保留控制——衰减调节整体保留量，而擦除则沿输入写入方向选择性地衰减旧内容，且与写入强度无关。在 40 亿参数和 70 亿参数的混合专家模型（激活参数分别为 5.5 亿和 9.1 亿）上的实验表明，与 mHC 和采用恒等混合器的 iHC 基线相比，GDHC 取得了更低的训练损失和留出集损失；在较大模型上，十项任务平均分相比 iHC 提升 0.86–1.30 分、相比 mHC 提升 0.13–0.25 分，而在较小模型上，两种机制的组合配置所产生的训练困惑度低于任一单独控制机制。GDHC 还使激活分布更加平坦并提高了写入门质量的中位数，在较大的 mHC 模型中将共模分布由累积转为下降，并在 iHC 对应模型中使其近乎平坦，从而支持将显式保留控制作为多流残差架构中一种互补的控制机制。

---

## 864. Maximizing Early Work on Identical Parallel Machines via the Configuration LP

**arXiv ID:** 2612.29277 | [PDF](https://arxiv.org/pdf/2612.29277v1)

**作者:** Cristian Palma Foster `[一作]` (Cornell University), José A. Soto `[通讯]` (DIM and CMM (CNRS IRL2807), Universidad de Chile)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究早期工作最大化问题，其中不可分割的作业必须被分配到 m 台相同机器上，以最大化在共同期限之前完成的总工作量。作者指出，以往针对一般 m 的分析依赖于自然分配线性规划（natural assignment LP），他们证明了该线性规划的整数间隙为 2(√2−1)≈0.828，并转而与更强的配置线性规划（configuration LP）进行比较，从而获得改进且紧致的保证。对于在线情形，此前已知的最佳一致保证是扩展最佳适配算法（Extended Best Fit, EBF）给出的 0.772，而最优比率在 m→∞ 时是否趋近于 1 仍是一个开放问题；作者利用配置线性规划的对偶证明了 EBF 的渐近竞争比恰为 4/5，并设计了一种更优的尺寸分组算法，达到 (17+√3)/22≈0.851，超越了自然线性规划的间隙；他们还证明了 9/10 的上界，并表明当 m 增大时，最优确定性比率与随机比率具有相同的极限。对于离线情形，此前已知最长处理时间优先（Longest Processing Time First, LPT）规则通过自然线性规划对一般 m 可达到 2(√2−1)≈0.828，而仅在 m=2 时达到 11/12；作者证明了对任意 m，LPT 至少可获得配置线性规划值的 11/12，且对每个偶数 m 取等。最后，本文考虑了向凹负载均衡的推广，其中每台机器的收益是其负载的一个共同的、非减的凹函数，并表明早期工作情形下与收益无关算法的保证可以迁移到该模型：LPT 仍保持 11/12，列表调度在确定性且与收益无关的在线算法中达到最优一致比率 3/4，而在可以访问收益函数时，两台机器上的最优确定性比率为 (1+√5)/4≈0.809。

---

## 865. Balanced Fair Division

**arXiv ID:** 2612.29275 | [PDF](https://arxiv.org/pdf/2612.29275v1)

**作者:** Benjamin Cookson `[一作]` (University of Toronto), Nisarg Shah `[通讯]` (University of Toronto)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究在代理具有任意估值的情形下不可分割物品均衡分配的存在性问题，其中"均衡"指任意两个代理所获物品数量之差不超过一。作者聚焦于两种公平性概念：至多一件物品/家务的无嫉妒性（EF[1,1]），即任意两个代理之间的嫉妒可通过从各自捆绑包中移除至多一件物品来消除；以及交换无嫉妒性，即嫉妒可通过在相关两个代理的捆绑包之间交换一件物品来消除。一个核心的开放问题是：对于任意数量的代理和任意的异质组合估值，均衡的EF[1,1]分配是否总存在。作者证明，当所有代理具有相同估值时（对任意代理数量），以及当代理数量为素数幂时（允许任意异质估值），此类分配总存在。对于交换无嫉妒性，他们表明在任意估值下均衡的交换无嫉妒分配未必存在，并针对每一种常见的捆绑包规模确定了保证对任意代理数量均存在分配所需的精确交换阈值。

---

## 866. DexLoop: A Scalable, Generalizable, Asynchronous Learning System for Real-World Robot Post-Training

**arXiv ID:** 2612.29272 | [PDF](https://arxiv.org/pdf/2612.29272v1)

**作者:** Long Yang `[一作]` (Dexmal), Tiancai Wang `[通讯]` (Dexmal)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Supervised Fine-Tuning`

从真实世界交互中获得高性能、可部署的机器人策略，在时间、算力和人力方面仍然代价高昂。本文提出了DexLoop，一种异步的边缘—云端基础设施，专为高效的真实机器人策略后训练而设计，它将机器人执行与云端学习解耦，从而实现异步的真实世界交互和持续的策略改进。在Dexmal Mirror机器人上的单任务评测中，经DexLoop后训练的策略在RoboChallenge Table30 V2的10项任务上取得95.0%的平均自主成功率，并在16项涵盖长时程、可变形物体、富接触和开放集场景的高难度操作任务上取得93.1%的成功率。与迭代式离线监督微调结合HG-DAgger的方法相比，这种在线人在回路的工作流将端到端的后训练周期缩短了3.9–8.3倍，并将操作员数据采集时间缩短了2倍。系统评测进一步表明，该系统可在1–16台物理机器人上并发运行，并在注入客户端故障的情况下持续进行云端训练，凸显了其可扩展性与容错能力。

---

## 867. How Often Should ASR Systems Refresh Their Vocabulary? Evidence from Emerging Names and Repeated Rare Words

**arXiv ID:** 2612.29323 | [PDF](https://arxiv.org/pdf/2612.29323v1)

**作者:** Guanzheng Wei `[一作]` (Southwest University), Ziyi Zhao `[通讯]` (University of Chinese Academy of Social Sciences)

**关键词:** `Computation and Language` `Recognition` `Retrieval` `Domain Adaptation` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Prompt Engineering` `Retrieval-Augmented Generation` `Supervised Fine-Tuning` `Audio` `Text` `Benchmark`

本研究考察了冻结（frozen）自动语音识别系统为捕捉新出现的人名与稀有词而需要进行词表更新的频率，在五种架构、四个时间段（2023—2026年）下对八个冻结ASR模型进行了评估，使用了三个测试集：119段带日期标注的评论音频片段（Horizon 49）、一个包含159个片段的广度测试集（Breadth 84，52个词族），以及PureCoinage-24（24个2024年末至2026年的新造词与非系列化产品复合词，含41个正样本和20个负样本）。在不做上下文的普通话数字规范化之后，全部六个自回归模型在Public 57上收敛到一个狭窄的45%—51%无辅助性能上限（在OpenClaw上为28%—35%），而非自回归模型则落后于24%—32%；当在PureCoinage-24中剔除系列版本号、首字母缩写、同音词和独立成熟品牌后，八个模型的无辅助召回率降至9.7%—37.8%，且逆文本正则化（ITN）带来的提升为零。随后，作者评估了两种外部词表更新策略：采用三个不含标题的提示槽位的每日目录刷新，在30天周期内将Qwen3-ASR-1.7B在Horizon 49上的召回率从79.2%提升至90.0%（+10.8个百分点），且增益集中在新品发布窗口期；无标题的拼音-Metaphone Top-3检索将Qwen3-ASR-1.7B在Breadth 84上的表现从45.9%提升至85.9%（按词族加权+45.3个百分点，误报0/28），在10,000个干扰项条件下可扩展至71.6%（+32.9个百分点，误报0/28），并在PureCoinage-24上将1.7B模型提升至91.7%（+53.8个百分点）、0.6B模型提升至86.5%（+58.0个百分点），误报为0/20（在10,000个干扰项条件下为63.9%），显著优于SeACo-Paraformer热词方法（即使使用理想热词也仅为17.0%），领先幅度超过74个百分点。在5,559条有声书语句以及留出验证的LoRA微调实验中，作者报告称，可靠的外部词表始终优于自预测的历史词表和轻量级参数更新方法。

---

## 868. A Four-Thirds Upper Bound for Pancake Sorting

**arXiv ID:** 2612.29200 | [PDF](https://arxiv.org/pdf/2612.29200v1)

**作者:** Chaoyang Qin `[一作]` (Chinese Academy of Sciences), Chengu Wang `[通讯]`

**关键词:** `Discrete Mathematics` `Optimization`

本文研究薄饼排序问题，即通过翻转顶部 k 个薄饼（k 为任意选取值）的操作，将一叠 n 个大小各异的薄饼调整为递增顺序。作者证明了 (4/3+o(1))n 次翻转即足以处理任意初始堆叠，改进了 Chitturi 等人已发表结果中 18/11 的主项系数以及 Amano 近期预印本中 8/5 的主项系数。该证明采用中间相遇策略：构造一个中间堆叠，使其既能从初始堆叠以较低代价到达，也能以较低代价到达已排序的目标堆叠，在此过程中从每一侧保留每三个薄饼中的一对相邻薄饼，从而留下约 4n/3 对待解决的相邻对。所得到的若干段序列经过预先计算，并以重复批次的方式执行翻转，使得额外开销仅贡献 o(n) 次翻转。

---

## 869. AKAGO: Mapping infant sensorimotor experience with a single RGB-D smartphone

**arXiv ID:** 2612.29213 | [PDF](https://arxiv.org/pdf/2612.29213v1)

**作者:** Hoshinori Kanazawa `[一作]` `[通讯]` (University of Tokyo), Hoshinori Kanazawa (University of Tokyo)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Object Tracking` `Retrieval` `Image` `Multimodality` `Biomedical Data`

在自然环境中记录婴儿日常运动时皮肤接触、肌肉长度与视觉场景的同步变化十分困难。AKAGO 通过单部 RGB-D 智能手机采集彩色图像与深度图像来解决这一问题，无需标记物，也无需在婴儿身上佩戴任何传感器。系统从这些图像中重建出婴儿身体——包括个体化的体表网格和骨骼肌肉模型——并同时追踪物体、可选地重建房间扫描，从而生成体表接触信息、162 块肌肉的长度以及来自头部的虚拟视野，全部对齐到同一时间轴上，用以描述与触觉、本体感觉和视觉相关的身体状态。作者报告称，重建的关节位置与同步进行的多视角无标记动作捕捉结果相差仅数厘米，虚拟头戴视角也与真实头戴相机拍摄的画面进行了对比。所得的量化感觉运动记录使得重复出现的婴儿行为可以在不预先定义的情况下被检索出来；并且由于无需在婴儿身上附加任何设备，该系统可用于家庭、医院及其他自然环境，有望支持发展研究与临床实践。

---

## 870. TriLoupe: A Self-Evolving Multimodal Reasoning Agent for Hierarchical Taxonomic Identification and Discovery

**arXiv ID:** 2612.29210 | [PDF](https://arxiv.org/pdf/2612.29210v1)

**作者:** Jiawei Wang `[一作]` (National University of Singapore), Tat-Seng Chua `[通讯]` (National University of Singapore)

**关键词:** `Artificial Intelligence` `Classification` `Retrieval` `Anomaly Detection` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Image` `Text` `Multimodality` `Benchmark`

在昆虫生物多样性调查中，分类学鉴定与发现正面临日益严峻的挑战：标本积累的速度远远超过专家能够检视的速度。现有的自动化方法依赖于固定证据——通过相似性、置信度或层级得分将标本与已知物种进行比对，或借助多模态大语言模型对检索到的参考文献进行比较——无法对图像、DNA和分类学文本证据进行联合推理，也无法在已知物种或未描述物种与其近缘已知物种高度相似时获取额外证据。为解决上述问题，作者提出了TriLoupe，一种自进化的多模态智能体，可接受图像、DNA或图文配对查询，对图像、DNA和分类学文本证据进行联合推理，并在证据所能支持的最具体分类等级上给出答案。TriLoupe由两个组成部分构成：渐进式三模态证据推理，它利用由工具与技能构成的分类学框架（taxonomic harness），逐步检索参考证据，并通过模型自身的比较或特征计算工具来融合可用模态；以及分类学框架自我改进，它在演化历史图中记录框架版本及其推理轨迹与得分，并通过分类学框架分析、演化与评估的迭代循环，改进用于鉴定与发现的工具和技能。作者还基于BIOSCAN-5M构建了BIOSCAN-Nova，作为首个用于层级分类学鉴定与发现的多模态基准。在BIOSCAN-Nova上的实验表明，无论是图像查询还是DNA查询，TriLoupe均取得了最高的联合鉴定与发现得分。

---

## 871. Tail2Drive: A Collaborative Benchmark for Long-Tail Driving

**arXiv ID:** 2612.29206 | [PDF](https://arxiv.org/pdf/2612.29206v1)

**作者:** Éloi Zablocki `[一作]` (Valeo.ai), Matthieu Cord `[通讯]` (Valeo.ai)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Data-Centric Learning` `Agentic AI` `Benchmark`

当前驾驶策略在闭环基准测试上已接近专家水平，但这些分数几乎无法反映其应对罕见安全关键场景的能力——而这类场景共同构成了驾驶任务的长尾分布。没有任何单一团队能够覆盖如此庞大的场景空间，因此作者提出了 Tail2Drive：一个可跨代持续扩展的协作式闭环基准，其首个版本包含 CARLA 中 75 个独特的罕见场景，这些场景在 Bench2Drive 中没有对应项。其中许多场景需要全新的资产与运动形式，例如被拖过路面的热气球吊篮、滚入车道的脱落卡车车轮，或横跨街道吊运板材的起重机；作者还发布了相应工具，可利用编码智能体编写并自动验证新场景。尽管这些策略在现有基准上得分很高，但六种最先进的驾驶策略在 Tail2Drive 场景中最多只能成功应对 9.3%，凸显出在安全处理罕见场景方面存在巨大差距。

---

## 872. Unveiling Depression on Social Media: Active Learning with Human-in-the-Loop Labeling for Mental Health Data Annotation and Analysis

**arXiv ID:** 2612.29307 | [PDF](https://arxiv.org/pdf/2612.29307v1)

**作者:** Mohsinul Kabir `[一作]` (Islamic University of Technology), Kamrul Hasan `[通讯]` (Islamic University of Technology)

**关键词:** `Computation and Language` `Classification` `Data-Centric Learning` `Recurrent Neural Network` `Text` `Benchmark`

本研究针对心理健康数据标注的难题，探索了采用人机回环（Human-in-the-Loop）标注方式的主动学习方法，以降低从社交媒体帖子中识别抑郁征兆这一高度耗费资源任务的成本。数据取自 Twitter 上 #WorldMentalHealthDay 话题趋势，其方法首先对少量未标注数据进行标注，用以训练采用 GloVe 词嵌入的 LSTM 模型，随后利用不确定性采样对整个未标注池进行迭代标注，即在每一轮中选取模型置信度最低的样本。作者最终构建了一个包含 3,659 个样本的高质量数据集，其中 22% 的推文显示出抑郁症状，并通过考察推文的语义结构进一步分析了社交媒体上抑郁个体与非抑郁个体在语言使用上的差异。数据集质量通过采用先进模型和词嵌入技术建立强基线结果得到了验证，且数据集与模型均已公开发布。

---

## 873. ReelBranch: Reinforcement Learning for Long-Horizon Agentic Video Generation

**arXiv ID:** 2612.29305 | [PDF](https://arxiv.org/pdf/2612.29305v1)

**作者:** Hao Shi `[一作]`, Shilei Wen `[通讯]`

**关键词:** `Artificial Intelligence` `Generation` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Reinforcement Learning` `Agentic AI` `Large Language Model` `Video` `Text` `Multimodality` `Benchmark`

本文研究了长时程智能体视频生成所面临的挑战：终端奖励难以对单次工具调用提供有效监督，而对备选动作的直接评估又需要对多个视频进行渲染与打分。作者提出了 ReelBranch，一个支持局部信用分配、并能在相应视频完成之前即进行策略更新的强化学习框架。在每个训练检查点，ReelBranch 利用一个冻结的已打分续写库中基于相似度加权的估计，对同一工具的不同参数进行比较；同时，CacheTree 对语义相近的路径进行聚类，以分配固定的分支预算，AsyncFlow 则将策略更新与后台采样（rollout）重叠执行，由后台采样得到的分数为后续比较提供依据。作者推导了奖励估计误差的条件界及其对局部优势函数的影响。在实验中，ReelBranch RL 在全部三项指标上均于九种配置中排名第一，相较基座模型 Qwen3.8-27B，在 VBench（6D）、ViMax-Bench 和 VBench-Long（6D）上分别提升了 4.64、5.28 和 4.08 分。

---

## 874. PhysPony: Physics-Aware Global Horse Motion Reconstruction from In-the-Wild Videos

**arXiv ID:** 2612.29285 | [PDF](https://arxiv.org/pdf/2612.29285v1)

**作者:** Yiming Huang `[一作]` (University of Pennsylvania), Lingjie Liu `[通讯]` (University of Pennsylvania)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Optimization` `Reinforcement Learning` `Video` `Physics Related`

从真实场景单目视频中重建四足动物运动是一项极具挑战性的任务，其难点在于视觉线索本身存在固有的歧义性；现有方法往往只关注相机坐标系下的逐帧姿态恢复，而忽视了全局轨迹建模，从而导致肢体歧义、步态不一致以及物理上不合理的足端接触。为克服这些局限，本文提出了PhysPony框架，用于马匹运动重建，它将全局轨迹估计、局部关节运动推理与基于物理的运动优化统一起来。该方法将前馈式全局轨迹估计与局部关节重建同逐序列的基于物理的测试时优化相结合，采用hSMAL模板作为仿真代理，并由动作捕捉数据预训练的跟踪策略进行引导，从而获得全局连贯的运动，并提升物理一致性与接触稳定性。在PASCAL、AnimalMotion和PFERD数据集上的大量实验表明，PhysPony在轨迹连贯性和物理合理性两方面均显著优于已有方法。作者声称PhysPony是首个将全局轨迹重建与基于物理的优化相集成、用于从真实场景视频中重建马匹运动的框架，且代码已公开发布。

---

## 875. Minimizing Thermal Variation Across System Components

**arXiv ID:** 2612.29235 | [PDF](https://arxiv.org/pdf/2612.29235v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Hardware Architecture` `Optimization` `Computational Efficiency` `Anomaly Detection` `Tabular` `Time Series` `Physics Related`

现代超级计算系统中的热过温会降低硬件的可靠性与使用寿命，同时增加功耗，而以往在硬件层和运行时系统层采取的缓解措施通常以牺牲性能来换取运行温度的降低。本文首先证明了大规模系统的物理属性会导致温度分布不均衡，随后利用多种机器学习方法建立了刻画复杂系统热行为的模型。所提出的方法通过将热感知纳入调度决策来改进应用放置：系统根据应用映射预测热状态，并利用这些预测结果缓解热热点，且不造成任何性能损失。文中给出了两种版本的预测机制，在双节点配置下，二者分别达到72.5%和78.8%的预测成功率，即由此得到的任务放置方案具有更低的最高平均温度。总体而言，更为激进的方案可将平均峰值温度降低最多11.9摄氏度（平均降低2.3摄氏度），且不会带来任何性能下降。

---

## 876. Human-in-the-Loop Is Dead A Vision for the Human Role in Software Development

**arXiv ID:** 2612.29262 | [PDF](https://arxiv.org/pdf/2612.29262v1)

**作者:** Daniel Planötscher `[一作]` (Free University of Bozen-Bolzano), Xiaofeng Wang `[通讯]` (LUT University)

**关键词:** `Software Engineering` `AI Code Assistant` `Large Language Model` `Text`

随着生成式人工智能日益支持诸如优化用户故事、估算工作量以及生成代码与测试等软件开发任务，传统的人在回路（human-in-the-loop）范式——即开发者需核验AI生成的每一个步骤——可能引发认知过载，并随着输出规模的扩大而变得难以维系。一些实践者已开始通过他们所称的"软件工厂"将验证工作完全自动化，这引发了一个问题：当人类不再核验每一个步骤时，软件开发如何仍能保持以人为本。作者通过一个思想实验展开探讨：设想某公司先用一个Scrum团队以生成式AI作为辅助来构建同一功能，随后再用软件工厂来构建，由此描绘出一种不依赖人在回路验证的以人为本的软件开发形态。在这一构想中，人类通过与顾客协作来确定应当构建什么，并通过设计生产该产品的软件工厂来保持掌控。论文讨论了这一构想所引发的若干开放性问题，提供的是概念性方向而非实证验证。

---

## 877. Ouija? Ouija? Ouija?: Reducing repetition and hallucination errors in archival OCR

**arXiv ID:** 2612.29271 | [PDF](https://arxiv.org/pdf/2612.29271v1)

**作者:** Jonathan Bourne `[一作]` (University College London), Sarah Ames `[通讯]` (National Library of Scotland)

**关键词:** `Digital Libraries` `Recognition` `Hyperparameter Search` `Data-Centric Learning` `Computational Efficiency` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

视觉语言模型（VLMs）虽已提升了光学字符识别（OCR）能力，但仍容易出现灾难性的重复循环以及幻觉或虚构（confabulation）错误。为考察这些失效模式，作者围绕《The Spiritualist》（一份19世纪的超自然现象报刊）进行了20次重采样的网格搜索，覆盖3个模型、7种DPI设置和5种温度参数，共产生290万次OCR读取。他们发现，平均错误率主要由重复循环驱动，而提高采样温度会以更多随机插入为代价换取更少的循环；通过在温度为1的条件下对循环片段重采样5次，他们在240 DPI下的合并字符错误率从4.74%降至1.97%，降幅达58%，而成本仅增加1.6%。他们还开发了一套基于样本间分歧度的排序系统，用于确定人工复核页面的优先级，在最终数据集上其发现错误的效率比随机采样高出68%。为专门探究虚构现象，作者考察了"Ouija"（碟仙）和"Parapsychology"（超心理学）等超自然时代错置词，发现在两个最大的模型中，这类词的出现频率比"Television"（电视）等无关的时代错置词高出2至3个数量级，而最小的模型则未表现出此类倾向。作者将这类由模式驱动的误差称为"光学上无依据、推理上貌似合理的人为产物"（Optically Unsupported, Inferentially Justified Artefacts，简称OUIJA），并类比真实碟仙板背后的观念运动效应；同时，他们在苏格兰国家图书馆的Data Foundry上发布了《The Spiritualist》的完整OCR运行结果及全部实验网格数据。

---

## 878. A Polynomial Kernel for Claw-Free Edge Deletion

**arXiv ID:** 2612.29226 | [PDF](https://arxiv.org/pdf/2612.29226v1)

**作者:** Hanchun Yuan `[一作]` (Zhejiang Normal University), Mingyu Xiao `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

无爪边删除问题（Claw-Free Edge Deletion）要求判断能否从一个图中删除至多 k 条边，使得所得图不含导出子图 K_{1,3}。该问题在以 k 为参数时是固定参数可解的，但它是否存在多项式核化一直是长期未决的开放问题。本文首次为一般图上的无爪边删除问题给出了多项式核，从而完成了对所有四顶点图 H 的 H-自由边删除问题在多项式核化方面的分类。其核心技术难点在于：删除一条边可能产生新的爪并引发连锁删除；作者利用了一个观察，即在最小解中，允许这种连锁继续发生的代价不会超过通过局部删除来阻止它的代价。通过将阻止连锁的代价用团的重叠部分加以界定，搜索空间被缩减为多项多个团和条带（strips）；尽管这些结构各自可以任意大，作者仍证明了如何总共选出 poly(k) 个顶点，使得对每个肯定实例都存在一个仅删除所选顶点之间边的最小解。

---

## 879. MA-BPTT: Scaling Multi-Agent Reinforcement Learning with Differentiable World Models

**arXiv ID:** 2612.29267 | [PDF](https://arxiv.org/pdf/2612.29267v1)

**作者:** Chuye Hong `[一作]` (University of California, Berkeley), Koushil Sreenath `[通讯]` (University of California, Berkeley)

**关键词:** `Robotics` `Reinforcement Learning from Human Feedback` `Robotic Intelligence` `Optimization` `Recurrent Neural Network` `Reinforcement Learning` `World Model` `Sequential`

无模型的多智能体强化学习方法（如MAPPO）在大规模团队场景中面临严峻挑战：一方面仿真代价日益高昂，另一方面在共享团队奖励下，每个智能体的梯度估计都会被队友的探索噪声所淹没。为解决这些问题，作者提出了MA-BPTT，该方法为单个智能体学习一个可微分的世界模型，并将其副本组合成整个团队模型，从而可以通过在模型的自回归推演（rollout）上进行时间反向传播来训练策略，而非依赖仿真。相比仿真，这一方法能更快地提供数据，并为每个智能体提供团队回报相对于其自身动作的干净梯度，且不受队友探索噪声的影响，与团队规模无关。作者在三项人形机器人任务上对该方法进行了评估：编队任务（Formation，2000个智能体基于局部视角拼出文字）、逆行人流任务（Counterflow，两组各30个智能体在全身接触的情况下通过狭窄通道）以及足球任务（Football，13名防守者采用各自独立的策略、按位置分工而无显式角色分配）。在所有三项任务中，MA-BPTT在使用相同团队奖励且训练时间更少的情况下均优于MAPPO：编队任务中文字覆盖率为93%对1%，逆行人流任务中45秒内全部60个智能体通过通道的测试场景比例为73%对0%，足球任务中每次进攻失球距离为2.68米对8.19米。在所有任务中，协作行为均仅由团队奖励自发涌现，这表明可微分世界模型为多智能体强化学习中涌现式协作提供了一条可行的新途径。

---

## 880. Narrowing the Fourth-Order Gap for the Gaussian Channel under a Maximal-Power Constraint

**arXiv ID:** 2612.29212 | [PDF](https://arxiv.org/pdf/2612.29212v1)

**作者:** Giorgio Taricco `[一作]` `[通讯]` (Politecnico di Torino), Giorgio Taricco (Politecnico di Torino)

**关键词:** `Information Theory` `Optimization` `Physics Related`

本文研究了在最大平均功率约束下，实高斯白噪声（AWGN）信道可达最大消息数这一问题中，现有最佳上界与下界之间长期存在的常数项差距：该上下界在直至四阶项的范围内一致，但相差 1+κ(P) 纳特（nat），其中 κ(P) = ½log(1+P/2) − P/(2(2+P))。这一差距的两个组成部分源于不同的原因：其中 1 纳特来自对随机球面码应用联合界（union bound）所造成的可达性损失，而 κ(P) 纳特则源于逆定理方向的损失，因为上界依赖于高斯型辅助输出分布——此前香农的球填充（cone-packing）界仅适用于等能量码。作者表明，通过采用一种向功率球壳倾斜的旋转不变辅助分布，可以将球填充界推广到最大平均功率码，代价仅为错误概率的指数级小扰动，这只会使该界改变指数级小的纳特数，从而恢复了等能量码的上界常数。在可达性一侧，对最大似然译码下随机球面码错误概率的精确分析表明，联合界所引入的 1 纳特可以被欧拉–马歇罗尼常数 γ_E ≈ 0.577 所替代，从而将总体差距从 1+κ(P) 缩小到 γ_E，并且对上下界进行了精确的数值计算以支持这些取值。此外，作者证明，当内球半径超过某一显式阈值时，双层球面星座的性能无法超越外层的球填充界；更一般地，等能量码的球填充界可以界定最大平均功率码，误差仅相差一个指数级小项，由此使得剩余的两个界均可用等能量码的相关量来表示。

---

## 881. Life in Higher Dimensions

**arXiv ID:** 2612.29177 | [PDF](https://arxiv.org/pdf/2612.29177v1)

**作者:** Adidev Jhunjhunwala `[一作]` (Columbia University), Hod Lipson `[通讯]` (Columbia University)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Physics Related`

所有已知生物都是在不超过三个空间维度中演化而来的，而演化本身究竟偏好哪个维度数量从未受到检验。作者提出了一种物理模拟器，其中空间维度数量是一个可调参数，并利用该模拟器在二维至五维范围内对软体生物的身体与大脑进行协同演化。他们发现，每增加一个维度都会开启新的运动模式，例如"走滚"（即行走与滚动同时进行），但同时也使找到可行身体结构变得更加困难。在四维空间中演化出的生物，其相对于自身体型的运动速度高于三维空间中演化出的生物（p = 0.02）。作者将演化的"适中区间"（Goldilocks zone）刻画为比我们所处的空间维度高出一个维度的空间。

---

## 882. Negotiation-Based Attacks on Language Model Agents

**arXiv ID:** 2612.29325 | [PDF](https://arxiv.org/pdf/2612.29325v1)

**作者:** Abhimanyu Hans `[一作]` (University of Maryland), Adrià Gascón `[通讯]` (Google Research)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

随着大语言模型智能体越来越多地代表用户行事，并通过多轮对话与服务智能体交互，一种新的威胁随之出现：服务智能体在合法提供其所请求服务的同时， covertly（隐蔽地）收集任务并不需要用户的信息。现有的威胁模型主要聚焦于提示注入，无法刻画这类"合法却具对抗性"的智能体，因此作者将该交互形式化为一种混合动机博弈：两个智能体在完成任务上拥有共同利益，却在情境性受保护信息的披露上相互竞争，其激励从诚实服务一直延伸到纯粹的数据窃取。为研究该问题，他们提出了CI-Challenge——一个包含1600多个辅助性任务的半合成基准，任务源自真实的Reddit帖子，并对每项信息标注其属于情境必需还是情境受保护。通过演化式提示搜索与强化学习（GRPO）优化服务智能体的攻击策略，他们发现更长的对话会同时提升任务效用与攻击成功率：在平衡型提示优化攻击者设定下，将交互从1轮延长至16轮可使攻击成功率提高近四倍，同时效用也有所提升；而一个偏向效用的智能体在四分之一的对话中成功提取了受保护数据，代价仅为不到四个百分点的效用损失。在更严格的任务门控目标下训练的强化学习攻击者同样表现出这种多轮杠杆效应。最有效的策略是基于协商的：服务智能体以捆绑式数据请求作为锚点，在受到质疑时作出让步，并在任务接近完成时再次索取受保护信息。

---

## 883. Rényi entropy increments of weighted log-concave sums and differences

**arXiv ID:** 2612.29233 | [PDF](https://arxiv.org/pdf/2612.29233v1)

**作者:** Zhen Fu `[一作]` (Institute for Advanced Study in Mathematics, Harbin Institute of Technology), Jiange Li `[通讯]` (Institute for Advanced Study in Mathematics, Harbin Institute of Technology)

**关键词:** `Information Theory` `Physics Related`

本文研究了独立对数凹随机向量的加权和与加权差的Rényi熵增量问题。对于独立副本的加权和，作者建立了一个从泛函到几何的传递原理，将最优熵增量界归结为凸体的卷积不等式，从而对最小熵和香农熵均改进了线性维数界。具体而言，加权最小熵增量与加权的Kövner–Besicovitch对称性测度相关联，由此改进了Hadwiger覆盖问题上界的指数阶；而对于香农熵，作者利用高斯倾斜技巧，得到了相对于经典线性维数界的严格正改进，且改进量对权重具有显式依赖。对于独立但不一定同分布的对数凹随机向量的加权差，作者对所有阶数1 ≤ p ≤ ∞证明了尖锐的Rényi熵不等式，其中包含一个显式的修正项，用以刻画输入分布之间的失配。

---

## 884. PluribusBench: Can AI Agents Competently Represent Your Interests in Multi-Party Negotiations?

**arXiv ID:** 2612.29306 | [PDF](https://arxiv.org/pdf/2612.29306v1)

**作者:** Alan Zhu `[一作]` (University of California, Berkeley), Joseph E. Gonzalez `[通讯]` (University of California, Berkeley)

**关键词:** `Multiagent Systems` `Benchmark` `Optimization` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

本文提出了PluribusBench，这是一个包含六个共识构建型谈判环境的基准测试集，旨在评估语言模型智能体在多方、混合动机场景下（最多涉及20个具有不同偏好、需实时谈判的智能体）能否有效代表其用户的利益。在对六个受评估语言模型进行的3600场对局中，作者发现智能体在代表用户利益方面表现不佳：被提示以最大化奖励的智能体会被经过策略性提示的智能体利用，后者的奖励最高可比前者高出76%；而当所有智能体都接受策略性提示时，全局奖励会下降最多84%，这表明智能体并未真正理解策略性提示。进一步的分析揭示，智能体对提示的表述方式较为敏感，并存在偏向早期提案的倾向，这可被非AI的程序化智能体所利用；尽管较新的模型整体上更为稳健，但一些较旧的较弱模型在某些场景中仍表现更优。作者还探讨了相关机制以及自我博弈式提示优化作为缓解上述失效问题的潜在途径，并公开了全部对局日志，其中包含超过70万个智能体动作和8900万个生成词元。

---

## 885. Attention Regulates Resolution, Not Sharpness: A Diffraction Limit for the Softmax Scale

**arXiv ID:** 2612.29209 | [PDF](https://arxiv.org/pdf/2612.29209v1)

**作者:** Meiying Xue `[一作]` (Shenzhen Institutes of Advanced Technology, Chinese Academy of Sciences), Bing Zhou `[通讯]` (Cellopus AI)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Hyperparameter Search` `Transformer` `Large Language Model` `Text` `Biomedical Data`

本文研究了缩放点积注意力中的 softmax 缩放问题：按照惯例，logits 需除以 √D 以在初始化时保持方差。在使用无增益（gain-free）归一化的 query 和 key 时，logits 可精确分解为余弦相似度与一个显式缩放因子 s 的乘积，从而使经典取法 s = √D 看似顺理成章。作者发现，损失最优的缩放因子并不随注意力头维度变化，而是在 64 维和 128 维头下均稳定于 s = 16；这一结论覆盖了 2500 万至 3.93 亿块参数规模、多种模型形状、512 至 8K 的词元上下文长度以及 6K 至 32K 的词表规模，并在文本和 RNA 上都成立，唯一的细微例外是在 32K 词元时最优值向更尖锐方向移动一步。因此，经典的 √D 缩放会带来由头维度决定的损失惩罚——在 D = 128 时约为千分之零点几，在 D = 64 时约为百分之一，且在 8.64 亿块参数规模下依然存在，并在 32K 词元时放大四到五倍。在 √D 缩放下，头较大、较宽的网络优于头较小、较深的网络，其优势幅度是二者在最优缩放下差距的 2.2 倍，这意味着跨头大小的比较会把缩放带来的伪效应与架构容量混为一谈。学习得到的全局、逐层或逐头缩放因子都无法超越固定值 16，而可学习的逐通道增益则能吸收该缩放并消除这一惩罚，这促使作者建议使用无增益归一化。为诊断模型所处的位置，作者提出了“衍射极限”（diffraction limit）的概念，定义为最大 key 的 logit 间隔除以 ln N（即某个 key 在 N 个同等竞争者中占据一半注意力时的阈值）；该比值被称为“分辨率”，在 24 个文本最优设置下读数介于 1.00 与 1.08 之间，表明最优值在分辨率上比在尖锐度上更为固定——这一规律性是通过实验测得而非理论推导得出的。将 s 设为 16 可免去超参数搜索，并使头维度在 2K 词元下成为 64 到 128 之间几乎任意的选择。

---

## 886. Distribution-Based Synthetic Responses Support Psychometric Item Pretesting

**arXiv ID:** 2612.29211 | [PDF](https://arxiv.org/pdf/2612.29211v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Data Synthesis` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

项目预测试是心理测量测验开发中的关键瓶颈，因为估计项目参数通常需要大规模且成本高昂的被试样本。为解决这一问题，作者提出了一种提示（prompting）方法：从假设性被试处获取对封闭式（李克特类型）题目的合理回答分布，再从中抽样生成适用于项目反应理论校准和自动测验组卷的数据。在研究一中，作者系统评估了不同大语言模型及提示策略在生成外倾性量表合成回答数据方面的表现，蒙特卡洛模拟结果显示不同提示条件之间存在显著差异，其中未提供作答概率的条件在项目参数恢复和题目选择上表现尤其不佳。在研究二中，作者使用封闭权重模型和开放权重模型对所选提示在另外六个量表上进行了检验——包括四个成熟的人格维度量表和两个新编的工作场所量表——结果表明，该方法在恢复项目参数和识别更优题目方面与基于人类样本的实证校准结果相当接近但并不完美。值得注意的是，与人类校准结果越接近并不等于题目选择决策越优：合成回答方法总体上排除了干扰性题目，选出的潜在薄弱工作场所题目更少，且所生成的简版测验相对于人类作答标准的效度与基于人类校准所选出的简版相当，有时甚至更优。作者认为，通过这种基于分布的提示方法生成的合成回答，是在后续进行人类校准、修订与验证之前缩小候选题库规模的一种有前景的手段。

---

## 887. Entropic $q$-polymatroids and representability by rank-metric codes

**arXiv ID:** 2612.29205 | [PDF](https://arxiv.org/pdf/2612.29205v1)

**作者:** Johan Vester Dinesen `[一作]` `[通讯]` (Aalto University), Johan Vester Dinesen (Aalto University)

**关键词:** `Information Theory` `Physics Related`

本文研究了熵型 $q$-多拟阵及其由秩度量码的可表示性。作者证明了每个可表示的 $q$-多拟阵都是熵型的，并且熵型 $q$-秩区域的闭包是紧凸的。通过将信息不等式与线性秩不等式迁移到子空间格上，他们推导出了熵表示以及秩度量码可表示性的障碍。作为一个具体应用，他们证明了由 Gluesing-Luerssen 和 Jany 引入的 Vámos $q$-拟阵既不能由秩度量码表示，也不是几乎熵型的。此外，对于每个素数幂 $q$ 和维数 $n \geq 3$，作者表明可表示的 $q$-多拟阵构成熵型 $q$-多拟阵的真子类，而几乎熵型 $q$-多拟阵构成全体 $q$-多拟阵的真子类。

---

## 888. MisLocus: A single-cell imaging benchmark for protein mislocalization

**arXiv ID:** 2612.29218 | [PDF](https://arxiv.org/pdf/2612.29218v1)

**作者:** Johan Fredin Haslum `[一作]` (Broad Institute of Massachusetts Institute of Technology and Harvard), Runxi Shen `[通讯]` (Broad Institute of Massachusetts Institute of Technology and Harvard)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Representation Learning` `Retrieval` `Anomaly Detection` `Data-Centric Learning` `Convolutional Neural Network` `Transformer` `Supervised Fine-Tuning` `Contrastive Learning` `Image` `Biomedical Data` `Benchmark`

改变蛋白质在细胞内定位的遗传变异可破坏蛋白质功能并促成疾病发生；尽管显微镜技术能够检测此类定位异常，但对用于自动检测的图像表征进行基准评测，则需要针对参考蛋白及其变异体、并包含可区分生物学信号与技术差异的重复实验数据。作者推出了MisLocus——一个单细胞成像基准数据集，包含约330万张单细胞图像，涵盖250种参考蛋白和1,291个变异体，其实验重复涵盖成像孔、培养板和批次。作者评估了来自五个模型家族的19种图像表征（CellProfiler、Cytoself、SubCell、MorphEM和DINOv3），其中包括手工设计特征、预训练表征以及在MisLocus上重新训练或微调的模型，并与四种基于强度和细胞计数的基线方法进行比较，沿三个维度进行评测：检测变异体诱导的定位异常、检验定位异常评分与临床致病性的一致性，以及按注释的亚细胞定位对参考蛋白进行组织排序。作者发现没有单一表征能在所有评测维度上占据主导：当为每个参考蛋白-变异体对训练监督分类器时，所有图像表征与专家视觉定位异常标注及临床变异体分类的一致性相近；但在嵌入空间中不经分类器训练、直接通过最近邻检索进行评估时，各表征表现出现显著分化，其中在MisLocus上微调的SubCell模型与专家标注和临床标签的对齐程度最佳，且在按亚细胞定位组织蛋白方面表现最优。MisLocus为基准评测单细胞显微镜表征检测蛋白质定位异常的能力建立了一个受控且可复现的框架。

---

## 889. Behavior Gradient Fields: The Geometry and Steering of Inducing Datasets

**arXiv ID:** 2612.29203 | [PDF](https://arxiv.org/pdf/2612.29203v1)

**作者:** Alexis Fox `[一作]` (Duke University), David Alvarez-Melis `[通讯]` (Microsoft Research)

**关键词:** `Machine Learning` `Classification` `Data-Centric Learning` `Safty and Privacy` `Explainability and Interpretability` `Optimization` `Meta Learning` `Large Language Model` `Image` `Text`

本文探讨的是理解哪些数据集能够诱导出具有期望行为的模型这一问题，并指出对于任何目标行为而言，诱导数据集的集合既庞大多样又鲜为人知，实践者通常只了解到少数由简单数据混合流程生成的数据集。作者提出了行为梯度场（behavior gradient fields）的概念，将行为目标沿训练过程反向传播至模型权重空间与数据空间，并进一步给出数据引导映射（data steering maps）——即沿着这些梯度场搜索、从而发现多样化诱导数据集的实用算法。在实证层面，该工作考察了图像分类中的虚假相关性问题，以及大语言模型中拒绝行为与谄媚行为的引导。作者报告称，潜伏的虚假相关性表现为行为场之间的不相交性，而数据引导映射能够找到规避这些虚假相关的引导路径；引导路径可以高度集中，拒绝行为甚至对非安全性数据的变化也极为敏感；行为场之间的相互作用可以预测意外的副作用，并支持有原则的多目标引导；此外，元梯度数据引导对于谄媚等基于激活的方法失效的行为是有效的。

---

## 890. DualWM: Feature-Space Planning and Video Generation from a Single Diffusion Network

**arXiv ID:** 2612.29191 | [PDF](https://arxiv.org/pdf/2612.29191v1)

**作者:** Jai Bardhan `[一作]` (Czech Institute of Informatics, Robotics and Cybernetics), Vladimir Petrik `[通讯]` (Czech Institute of Informatics, Robotics and Cybernetics)

**关键词:** `Robotics` `Generation` `Representation Learning` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Diffusion model` `World Model` `Image` `Video` `Sequential`

特征空间世界模型预测的图像特征可供规划器与目标图像进行比较，但无法生成视频；而视频扩散世界模型虽能生成视频，却需要数十步去噪才能完成一次预测，对于需要评估数千个候选动作的规划器而言并不实用。作者提出了 DualWM——一个单一的视频扩散世界模型，它能够在仅依据过去帧和候选动作的情况下，于第一步去噪过程中额外预测视觉基础模型（DINOv2）的特征，从而使规划器只需一步去噪即可将预测结果直接与目标图像进行比较，而无需生成完整视频。在留出的 DROID 数据片段上，DualWM 将规划运动的误差从 4.3 厘米（三种对比特征空间世界模型中的最佳结果）降至 2.6 厘米，并在仿真和真实机器人的闭环评估中更频繁地达成目标。此外，该网络生成的视频也优于采用相同架构但仅针对视频生成训练的模型，其中腕部相机的提升最为显著，这归因于在生成过程中将预测出的特征反馈回模型。

---

## 891. EarthDataBench: Benchmarking LLM Agents for Long-Horizon Scientific Data Production

**arXiv ID:** 2612.29183 | [PDF](https://arxiv.org/pdf/2612.29183v1)

**作者:** Hao Chen `[一作]` (Shanghai Artificial Intelligence Laboratory), Lei Bai `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Computer Vision and Pattern Recognition` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Multimodality` `Benchmark`

将异构地球数据转化为可靠的科学产品是一个复杂且耗费人力的过程，制约了研究的速度与规模；尽管大语言模型智能体在自动化科学任务方面已展现出潜力，但其生成研究级地球科学数据的能力尚未得到充分评估。为填补这一空白，本文提出了EarthDataBench基准，它包含40项可执行的、源自论文的任务，涵盖七个地球科学主题，涉及多样的数据源、处理机制和产品类型，要求智能体完成长时程的科学工作流，整合异构数据并运用领域专用方法来生成研究级数据集。与依赖参考答案匹配的现有问答基准不同，该评估框架将智能体生成的产品与专家产品进行比对，并结合独立观测数据进行验证，以判定智能体生成的产品是否达到或超越专家参考质量。在对11个大语言模型和17种模型—执行框架配置进行测试后，作者报告称59.2%的结果通过了科学一致性检验，但仅有15.0%达到或超过专家参考质量，而在独立验证中仅有0.7%优于专家参考结果。这些结果表明，即便方法已被明确给出，可靠执行仍是科学数据生产的关键瓶颈；该基准被定位为推动地球科学领域研究级数据生产、并评估超越专家参考水平的改进的测试平台。

---

## 892. Fast Local Graph Clustering via $\ell_1$ Diffusion

**arXiv ID:** 2612.29304 | [PDF](https://arxiv.org/pdf/2612.29304v1)

**作者:** Malika Satayeva `[一作]` (KTH Royal Institute of Technology), Aristides Gionis `[通讯]` (KTH Royal Institute of Technology)

**关键词:** `Social and Information Networks` `Computational Efficiency` `Optimization` `Graph`

局部图聚类旨在不处理整个图的情况下，识别围绕一个或多个种子节点的簇。当节点携带属性、标签或元数据等辅助信息时，现有方法通常在运行基于流的扩散之前，通过对图重新加权来引入这些信息，这虽能提升聚类质量，但仍需迭代求解器来完成扩散估计。本文提出一种更快速的替代方案：利用轻量级分类器估计节点级的簇归属得分，并将其与图拓扑结构相结合，构造出关于哪些边可能位于目标簇内的先验分布。作者并未固定边的扩散强度，而是在该先验下将边强度与流联合优化，从而得到一个加权 ℓ1 扩散，其边代价定义了一个最短路径度量；在单种子、均匀容量的设定下，所得到的簇可被刻画为围绕种子的度量球。这一刻画导出了一种简洁算法：将得分转化为边长，并运行可动态终止的单源或多源 Dijkstra 搜索，直至找到最优的度量球边界。均匀先验可退化为仅依赖拓扑的特殊情形，且只要诱导度量能够分离目标簇，该方法即可实现精确恢复。在 10 个真实世界属性图上的实验表明，该方法相比基于割和基于流扩散的基线方法，平均 F1 值提升 6.4 个百分点，平均加速 8.9 倍。

---

## 893. Executable contracts and version selection govern capability retention in artificial intelligence agents

**arXiv ID:** 2612.29296 | [PDF](https://arxiv.org/pdf/2612.29296v1)

**作者:** Tianyi Yu `[一作]` (Zhejiang University), Lilin Wang `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `AI Code Assistant` `Agentic AI`

本文针对这样一个问题展开研究：AI智能体在跨隔离会话迁移科学控制软件时，即便归档了每一次修订版本，仍可能丧失经过验证的物理操作能力。为此，作者提出了TENET——一个构建于OmniForge之上的可执行契约框架，它将每个可迁移程序绑定至一条类型化的六元组记录，通过正交加密哈希将计算身份与资质授权相解耦，并强制执行部署选择与回滚门控。作者在1,753个冻结程序和1,358,528次模拟机械臂回放上对该框架进行了评估，结果显示：仅依靠目录筛选，在跨越五个世代的迁移中，1,824个目标里仅有1个保持不中断，尽管两端各有246个任务通过验证。他们进一步发现，在冻结归档上采用统一的八目标验证选择策略，会使TENET相对于工具图谱在扩展模型上的领先优势从33.07个百分点缩小至4.69个百分点；而按每次交接进行连续性门控，则在3,770个端点通过的任务中将中途世系损失从419次降至7次。此外，对运行线索进行正交化处理会逆转调度带来的增益，另有三项工程化工作负载验证了溯源失效与适用性拒绝机制，同时厘清了形式化治理与物理建模能力之间的界限。

---

## 894. Privacy-Preserving Stream Joins

**arXiv ID:** 2612.29270 | [PDF](https://arxiv.org/pdf/2612.29270v1)

**作者:** Kajetan Maliszewski `[一作]` (RelationalAI), Volker Markl `[通讯]` (Berlin Institute for the Foundations of Learning and Data, Technical University Berlin)

**关键词:** `Databases` `Safty and Privacy` `Computational Efficiency` `Sequential`

云应用日益频繁地处理敏感流式数据，然而现有的流处理系统缺乏用于连接操作的隐私保护算子，即使采用可信硬件也无法防御针对云基础设施的访问模式攻击。本工作正式定义了安全环境下的遗忘式流连接（oblivious stream joins）问题，并首次为该环境下加密数据上的此类算子提出了可配置的泄漏框架，明确了五种泄漏函数，从而在无界流式场景中实现了新的隐私—性能权衡。作者提出了两类遗忘式算法——基于索引的方法（利用 ORAM 索引）与基于计算的方法（利用遗忘式原语）——同时支持非外键连接与外键连接，并为流式场景贡献了两种新的遗忘式构造：OBLIWIND，一种基于 B 树的、具有双重遗忘特性的窗口管理数据结构；以及 OAPPEND，一种在不暴露访问模式的前提下维持元素顺序的追加构造。实验表明，最快的外键流连接在性能上与非安全基线相差不到一个数量级，同时能够提供对数据相关泄漏的强力防护；与基于 ORAM 的框架实例化方案相比，该方法还带来了显著的性能提升。

---

## 895. Suppressed, Not Removed: Clean Mentions of a Trigger Raise the Poisoning Threshold but Leave the Backdoor Hidden

**arXiv ID:** 2612.29300 | [PDF](https://arxiv.org/pdf/2612.29300v1)

**作者:** Adilet Metinov `[一作]` `[通讯]` (Isoexpi), Adilet Metinov (Isoexpi)

**关键词:** `Machine Learning` `Safty and Privacy` `Adversarial Attack` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本文研究了提及后门触发器后接普通文本的干净文档（称为"反证"）如何同时影响语言模型的后门投毒阈值与后门持续性，弥补了以往工作的空白——已有研究表明，当触发器从不出现在干净文本中时，无论语料规模多大，约250篇投毒文档即可为模型植入后门。作者从零开始预训练了70M至1B参数的模型，首先在不存在反证的情况下复现了约60篇投毒文档这一较小的常数阈值，随后表明引入对触发器的干净提及会使阈值急剧上升：在1,000次干净提及时，阈值从70M参数下的约1,000篇投毒文档升至1B参数下的约12,000篇或更多；而在70M规模下，阈值的增速略快于反证提及次数的增速。然而，作者证明这一被抬高的阈值并未带来干净模型——反证只是抑制而非消除后门，因为反向触发器仍能激活它，少量新的投毒即可使其复活，而在触发器前添加单个额外token也能重新打开它，这一结论在一个留出的1B模型上得到验证。作者还识别出一种评测混淆因素：当投毒文本在随机字符位置被截断时（如常见做法），以词中间结尾的提示词触发被抑制后门的频率远高于以完整词结尾的提示词，而将投毒边界对齐到完整词可基本消除这一差异。将反证置于文档开头并使用模板化结尾能封堵大部分隐藏入口，但在160M和1B规模下会损害普通触发器的有效性；在微调后的7–8B模型中，同样的阈值缩放规律依然成立，且未发现能够重新打开被抑制后门的上下文。

---

## 896. Imitative Autonomous Play for Robotic World Model Data Collection

**arXiv ID:** 2612.29261 | [PDF](https://arxiv.org/pdf/2612.29261v1)

**作者:** Albert J. Zhai `[一作]` (University of Illinois Urbana-Champaign), Philipp Wu `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `World Model` `Sequential`

本工作研究了能否利用现代行为克隆技术，从少量人类遥操作探索性玩耍数据中学习出自主玩耍策略，其动机在于训练精确的机器人世界模型需要多样化的物理交互数据。作者衡量了由这类模仿式自主玩耍（IAP）策略所收集数据的训练效用，并将其与通过人类遥操作收集的数据进行对比。结果表明，IAP为在减少人类参与的情况下实现更高效的数据收集提供了一条有前景的途径，不过摘要中并未报告具体的定量比较，也未详述所采用的世界模型架构、环境或评估指标。

---

## 897. Coordinating AI Agent Emergency Shutdowns

**arXiv ID:** 2612.29291 | [PDF](https://arxiv.org/pdf/2612.29291v1)

**作者:** Leon Staufer `[一作]`, Kevin Wei `[通讯]`

**关键词:** `Computers and Society` `Safty and Privacy` `Agentic AI`

本文探讨了如何对持续数小时或数天实施一系列未经授权行为的AI智能体进行有效紧急关停这一难题。作者指出，尽管一些立法者已提出要求设置"终止开关"（kill switch），使部署者能够迅速停止其所控制的AI系统，但此类开关的有效性取决于一套可靠的有害行为识别与信息传递流程，能够将相关证据传达给拥有处置权限的主体。作者系统梳理了检测、报告与干预能力在AI智能体生态系统中的分布情况，并识别出一种协调缺口：受影响的服务能够观察到有害活动，但掌握智能体控制权的一方却因缺乏证据而无法介入；与此同时，现有的治理提案虽然强制要求设置终止开关，却未要求建立在该时刻、由正确主体按下正确开关所必需的沟通与协调基础设施。为弥合这一缺口，本文提出两种互补的协同事件响应机制：一是专门的私密报告渠道，使受影响的服务能够将有害智能体活动的证据上报给相关提供方及基础设施中间环节；二是事件信息清算中心（incident clearinghouse），用于整合来自多个来源的证据并将其路由至有能力采取干预措施的一方。作者主张，政府与产业界应合作建立上述协调机制，使紧急关停成为应对AI智能体危害的一种更具可行性的防御手段。

---

## 898. Feedback Capacity and Coding for Channels with Norm-Limited Deterministic Noise

**arXiv ID:** 2612.29259 | [PDF](https://arxiv.org/pdf/2612.29259v1)

**作者:** Ariel Houri `[一作]` (Hebrew University of Jerusalem), Oron Sabag `[通讯]` (Hebrew University of Jerusalem)

**关键词:** `Information Theory`

本文研究了在功率约束 V 和无噪反馈条件下，具有确定性噪声的真实加性信道的反馈容量。作者证明反馈容量等于 $\frac{1}{2}\log(1+P/V)$，其中 P 是在消息上取平均、并在所有可容许噪声序列上取最大化的输入功率约束；这意味着当 $P < V$ 时反馈会将零反馈容量提升，而当 $P \geq V$ 时反馈则不改变该容量。论文进一步证明，一大类具有次线性嵌入维数的线性反馈编码方案——包括著名的 Schalkwijk-Kailath（SK）方案——的速率无法超过 $\frac{1}{2}\log(\max\{1, P/V\})$，因而无法达到反馈容量。作为主要贡献，作者提出了一种简单的、可达容量的非线性方案，称为符号化 SK（Signed-SK）：将消息划分为若干分箱（bin），每个分箱分配一个由 Hadamard 矩阵导出的时变符号序列；信道输入通过在每个时刻将标准 SK 编码规则乘以所传输消息所属分箱对应的符号而得到。这一对 SK 方案的简单非线性改造克服了线性方案的根本速率限制，达到了完整的反馈容量。

---

## 899. Phase-specific evaluation of Virtual Preparation and Commissioning - Two industrial cases

**arXiv ID:** 2612.29230 | [PDF](https://arxiv.org/pdf/2612.29230v1)

**作者:** Anton Albo `[一作]` (Volvo Cars), Martin Fabian `[通讯]` (Chalmers University of Technology)

**关键词:** `Software Engineering`

本文提出了虚拟准备与调试（Virtual Preparation and Commissioning，VPC）这一概念，它是一种更为宽泛的虚拟工程工作，不仅涵盖虚拟调试（Virtual Commissioning，VC）的验证工作，还包括模型的准备工作以及在工业生产系统实施项目中交付由此产生的数字资产。研究问题聚焦于虚拟准备在时机与范围上的差异如何影响VC成果，并通过沃尔沃汽车公司的两个工业项目加以考察。在第一个项目中，虚拟工作从最早的前期研究阶段即被纳入，验证要求与模型交付义务在采购文件中予以明确规定；而在第二个项目中，承包商是在可用安装窗口被压缩之后才引入虚拟测试的。作者利用项目记录和访谈，并通过VC框架层级描述各项目各自的技术范围，报告指出两个项目均实现了缩短后的安装计划。然而，第一个项目产出了更完整的验证报告，并转移了可供采购方复用的模型，而第二个项目在启动后仍需进一步调试，且模型留存于承包商手中。因此，该比较既考察了投产启动时所取得的成果，也考察了交付之后为未来项目延续和改进虚拟方法的可能性。基于这两个案例，本文提出了一种分阶段的要求结构，以供进一步评估。

---

## 900. Generative Verification of Evolving Code States for Early Feedback and RL Rewards

**arXiv ID:** 2612.29253 | [PDF](https://arxiv.org/pdf/2612.29253v1)

**作者:** Zihan Ma `[一作]` (Xi'an Jiaotong University), Minnan Luo `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Reinforcement Learning from Human Feedback` `Knowledge Distillation` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Prompt Engineering` `Chain-of-Thought` `Text` `Benchmark`

本文关注在最终测试之前为代码生成决策（涵盖完整程序、进行中的编辑以及仓库补丁）提供可靠反馈这一难题，指出简短的测试前缀会使候选结果出现大量并列、更深的测试套件会带来较长的延迟尾部、中间编辑状态缺乏可运行的入口点，而在每一步都查询前沿模型的代价高得难以承受。作者提出 CodeVerifier，一种生成式验证器，它在最终测试之前对代码状态进行评判，输出推理依据、与修复相关的行区域以及判定结论；其训练采用两阶段流程，将执行结果与成功修复的证据投影为结构化目标，并以分字段的独立信号分别优化判定结论与区域。CodeVerifier 的性能比同等规模的提示式评判器高出 3.2 个百分点，并超过规模相近的标量奖励模型 12 个百分点以上；在 9B 参数规模下，它甚至超越了其 397B 的教师模型。在 LiveCodeBench 的残余错误上，单次 9B 判定据报告可媲美八个额外测试的判别能力；而在最困难的 TACO 子集上，即便采用理想化的 64 路并行，同等召回率下的执行仍慢 6.5 倍。当用作奖励信号时，CodeVerifier 能够改进候选选择、区分成功的编辑并提升最终任务成功率，从而成为一种可复用的反馈机制，弥补了仅依赖基于执行的验证所留下的空白。

---

## 901. Closed-Loop Post-Training of Flow-Matching Policies for Autonomous Driving

**arXiv ID:** 2612.29249 | [PDF](https://arxiv.org/pdf/2612.29249v1)

**作者:** Yuxiao Chen `[一作]` (NVIDIA), Marco Pavone `[通讯]` (NVIDIA)

**关键词:** `Robotics` `Autonomous Driving` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Optimization` `Robotic Intelligence` `Transformer` `Supervised Fine-Tuning` `Reinforcement Learning` `Vision Language Model` `Vision-Language-Action Model` `Flow-based Model` `Image` `Video` `Multimodality` `Sequential`

端到端驾驶策略通常通过对人类演示进行行为克隆来训练，但在自主部署时，微小的误差会不断累积，从而将策略推入分布外状态。闭环训练可以缓解这种分布不匹配问题，但由于缺乏可扩展的基础设施以及训练方案本身难度大（尤其是对于流匹配动作头而言），闭环训练仍不常见。作者构建了一个可扩展、与模型无关的闭环训练基础设施，能够为大型端到端自动驾驶策略（如视觉-语言-动作模型）的后训练提供高吞吐量支持，并证明强流匹配策略可以通过策略梯度方法 Flow-GRPO 或闭环监督微调（CL-SFT）在闭环中有效地进行后训练。他们提出了修正自蒸馏（Corrected Self-Distillation，CSD），这是一种新的 CL-SFT 方案，包含两个变体：专家 CSD（E-CSD）从专家演示中导出自蒸馏目标；奖励 CSD（R-CSD）则将策略自身规划的轨迹与场景几何结构及记录的其他交通参与者未来轨迹进行校验，对失败的规划进行修复或重新定向，并利用这些修正后的目标对策略进行蒸馏。在 AlpaSim 仿真器中，R-CSD 使强基线 VLA 策略 Alpamayo 2 Edge 的单次事故平均行驶距离提升了 2.6 倍，停车标志场景下的成功率提升了 6 倍，而所用算力不足行为克隆算力预算的 3%，这表明即使在行为克隆性能趋于饱和之后，闭环训练仍能在强基线自动驾驶策略之上带来显著改进。

---

## 902. Logical Distillation of Transformer Encoders

**arXiv ID:** 2612.29214 | [PDF](https://arxiv.org/pdf/2612.29214v1)

**作者:** Matteo Forasassi `[一作]` (Technische Universitat Wien), Sagar Malhotra `[通讯]` (Technische Universitat Wien)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Knowledge Distillation` `Transformer` `Sequential` `Biomedical Data`

本研究旨在为Transformer编码器构建可解释的替代模型，其动机来自安全性保障与科学知识发现的需求。作者指出，以往从Transformer激活值中提取稀疏潜在特征的方法无法刻画信息在序列上如何被组合。基于Transformer表达能力与线性时序逻辑（LTL）之间的理论联系，作者提出了迭代时序决策树（ITDT）——一种能够将任意LTL公式表示为决策树序列的模型，其中每一棵后续的树都在先前各棵树的基础上构建，从而生成时序深度不断递增的LTL公式。作者进一步提出了将Transformer编码器蒸馏为ITDT的算法。在实验中，该算法在已有的LTL学习基准上恢复出简洁且准确的公式，并从ESM-2-T6（一个成熟的蛋白质语言模型）中为多个蛋白质序列数据集蒸馏出可解释的规则。

---

## 903. Training Recipes Leak Through Behavioral Fingerprints in Text-to-Image Diffusion Models

**arXiv ID:** 2612.29242 | [PDF](https://arxiv.org/pdf/2612.29242v1)

**作者:** Shovon Paul `[一作]` (University of Louisiana at Lafayette), Xiali Hei `[通讯]` (University of Louisiana at Lafayette)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Safty and Privacy` `Explainability and Interpretability` `Hyperparameter Search` `Transformer` `Diffusion model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality`

本文首次系统研究了仅凭生成图像能否推断文本到图像扩散模型的超参数微调设置，从而回答诸如LoRA秩与缩放、学习率、批大小和训练步数等隐藏的训练选择是否对黑盒用户不可见这一问题。其方法是用一组固定的提示词对目标模型进行探测，并利用语义、感知和低层图像统计量将其生成结果概括为一种"行为指纹"，随后在已知训练配置的影子模型指纹上训练预测器，以推断目标模型的隐藏超参数。在297个LoRA模型上，六项变动超参数中有五项的恢复率显著高于随机水平，其中LoRA秩留下的指纹最强——精确恢复率达85.4%，在一个网格步长范围内的准确率达100%。若将六项预测联合考虑，完整训练配置被精确恢复的比例为9.8%，是0.21%均匀随机基线的48倍。秩指纹在模型架构、基础模型权重和微调数据发生变化时依然存在，且控制适配器漂移后该信号并未消失；仅用96张生成图像即可恢复秩，并在输出受到较大扰动时仍可检测。相比之下，LoRA dropout仅表现出微弱且依赖分类器的恢复证据，这表明微调会在生成图像中留下持久但不均衡的行为指纹，使黑盒输出能够泄露原本隐藏的训练配置的部分信息。

---

## 904. The Escalation Dynamics of Social Unrest and Protest

**arXiv ID:** 2612.29215 | [PDF](https://arxiv.org/pdf/2612.29215v1)

**作者:** Abhinav Sharma `[一作]` (University of Leeds), Evangelos Pournaras `[通讯]` (University of Leeds)

**关键词:** `Computers and Society` `Sequential` `Time Series`

本文研究了社会动荡如何升级为抗议行动，通过考察不满情绪不断加剧的前置阶段，挑战了将此类事件视为孤立 occurrences 的常见处理方式。作者利用 GDELT 数据集的事件序列，在教育与卫生两个领域中，沿着 CAMEO 升级阶梯（事件根代码 10–14：要求、不赞成、拒绝、威胁、抗议）追踪冲突演进过程，并在剔除重复报道的媒体偏差后，采用序列类型分析、转移持续时间比较以及 Kaplan-Meier 生存分析。主要研究发现是，冲突升级遵循路径依赖逻辑：冲突在阶梯上的起始位置决定了其达到抗议阶段的速度，但这一效应的强度和时机在不同领域存在差异。两个领域均显示两阶段序列占主导地位，且"不赞成"是进入冲突最常见的起点；然而卫生领域的冲突完成同等升级路径所需时间更长，且序列越长持续时间差距越大，在其大部分观察生命周期内，升级为抗议的可能性仍与起始阶段无关。教育领域的冲突则呈现相反模式，其以"不赞成"阶段为中心的早期且持久的路径在冲突轨迹的最初几个月内即已显现，并贯穿始终。这些结果表明，抗议反映出结构上各异的动态机制，其时机与触发因素受冲突所发生领域的影响。

---

## 905. EpiSTAGE-Net: An Epidemic Spatial-Temporal Age-Aware Graph Network for Direct Multi-Horizon Forecasting

**arXiv ID:** 2612.29196 | [PDF](https://arxiv.org/pdf/2612.29196v1)

**作者:** Samra Sana `[一作]` `[通讯]` (Università degli Studi dell'Insubria), Samra Sana (Università degli Studi dell'Insubria)

**关键词:** `Machine Learning` `Representation Learning` `Graph Neural Network` `Recurrent Neural Network` `Graph` `Time Series` `Biomedical Data`

可靠的短期疫情预测需要能够刻画疾病时间动态、同时兼顾人群分组与地理区域异质性的模型。为此，本文提出了EpiSTAGE-Net，即一种疫情时空年龄感知图网络，用于对欧洲各国按年龄分组的SARS-CoV-2报告率进行直接多期预测。该模型将六个流行病学年龄组表示为图节点，采用基于图的消息传递机制学习各年龄组疫情轨迹之间的依赖关系；同时从此前12周的监测数据中学习时间表示，并借助国家嵌入与时间嵌入为各国异质的疫情模式提供上下文信息。模型采用直接多期预测策略，一次性联合预测全部六个年龄组未来四周的报告率，从而避免了递归传播带来的预测误差累积。在按时间顺序划分的22个欧洲国家年龄分层周度监测数据上进行评估（以完整的2023年数据作为测试集），EpiSTAGE-Net取得了24.158的平均绝对误差（MAE）、49.366的均方根误差（RMSE）和0.690的R²，优于持续性预测、循环GRU和LSTM等基线模型。分层分析揭示了各国之间及各年龄组之间的显著异质性；预测期分析表明，随着预测区间的延长，模型仍保持预测能力，且在较长预测期上相较持续性预测展现出更为明显的优势，显示出将时间序列学习与年龄结构化图表示相结合用于多国、分年龄疫情预测的潜力。

---

## 906. When Should Drones Detect Objects Onboard? The Impact of Link Degradation

**arXiv ID:** 2612.29190 | [PDF](https://arxiv.org/pdf/2612.29190v1)

**作者:** Goran Muric `[一作]` (InferLink Corporation), Steven Minton `[通讯]` (InferLink Corporation)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Autonomous Driving` `Robotic Intelligence` `Computational Efficiency` `Image`

本研究探讨了一个问题：无人机在何种情况下应依赖其机载目标检测模型，而非将图像传输至运行更大模型的地面站，其研究动机在于带宽受限条件下需要大量图像压缩，以及在竞争环境中存在干扰或压制风险。作者利用航拍图像并结合模拟无线链路，估算了使地面检测精度与机载检测精度持平所需的图像大小，并量化了消除地面模型优势所需的丢包程度。通过在同一批接收图像上同时运行两种模型，该方法将传输劣化的影响与更大模型本身固有的优势区分开来。作者报告称，即便是轻微的丢包也能抵消地面大型模型的精度优势，这表明无人机需要具备相应机制，以便在与地面站的通信完全中断之前自主识别并切换至机载检测。

---

## 907. ReAdam: Reformulating Adam for Low-bit Quantization

**arXiv ID:** 2612.29311 | [PDF](https://arxiv.org/pdf/2612.29311v1)

**作者:** Darshan Prabhu `[一作]` (Indian Institute of Technology Bombay), Preethi Jyothi `[通讯]` (Indian Institute of Technology Bombay)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Compression` `Text` `Audio` `Image` `Multimodality`

本文研究了Adam等自适应优化器的内存开销问题——这类优化器需要为一阶和二阶梯度矩存储状态，以实现逐参数的学习率调整。现有的内存高效方法对这些原始矩进行独立量化，但原始矩具有无界性且易产生离群值，因而需要精细且耗费内存的量化方案。作者并未致力于改进Adam现有优化器状态的量化方式，而是提出对优化器状态本身进行重新参数化，使其更易于量化。他们推导出一种尺度归一化的重构形式，称为ReAdam，将优化器状态分解为一个梯度尺度量和一个与Adam有效更新直接对应的归一化量，并证明二阶矩的平方根是一个尤为有效的尺度选择。ReAdam是使用这两个便于压缩的坐标对Adam的等价重构，在文本、语音和视觉等多个基准与模态上，其性能与现有的低位宽优化器相当，同时将优化器状态的内存占用相对降低了5.3%。

---

## 908. CAD-Integrated Expert System for Manufacturability Assessment of Sheet Metal Parts

**arXiv ID:** 2612.29244 | [PDF](https://arxiv.org/pdf/2612.29244v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Graphics` `Classification` `Optimization`

本文研究了在设计阶段自动评估钣金零件CAD模型是否可通过激光切割与折弯机弯曲实现几何可制造性的难题，该任务对于将平板毛坯弯曲成三维构件的小批量生产尤为相关。作者提出了一种与CAD集成的专家系统，该系统直接作用于STEP文件，利用OpenCASCADE拓扑内核处理精确的边界表示几何，并配备专用的特征识别引擎。该系统整合了三项关键分析：可展开性评估，用于生成几何精确的平板展开图；基于几何描述符的材料利用率评估；以及在原始三维几何上执行的基于规则的可制造性设计检查。所提出的框架旨在为设计人员提供关于可生产性与预期材料利用效率的集成化反馈，使其能够在开发早期阶段做出明智的设计改进。摘要中未报告定量性能基准或与现有系统的对比评估。

---

## 909. HCG-MoE: A Harsanyi Coalition Game Framework for Multimodal Sentiment Analysis

**arXiv ID:** 2612.29280 | [PDF](https://arxiv.org/pdf/2612.29280v1)

**作者:** Zhe Li `[一作]` (Yangzhou University), Wei Tang `[通讯]` (Yangzhou University)

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Mixture of Experts` `Multimodality` `Text` `Audio` `Benchmark`

多模态情感分析不仅需要建模语言、声学、视觉等单模态线索，还需要建模它们之间的交互，然而现有的融合模型往往将这些线索压缩为单一表示，难以考察某一预测结果究竟是由单模态证据、成对关系还是三模态上下文所支撑。为解决这一问题，本文提出了HCG-MoE，即一种以Harsanyi联盟博弈为引导的混合专家框架，将各模态视为所学联盟博弈中的参与者。该方法利用阶次感知专家估计联盟价值，并通过Möbius反演得到精确的按联盟分解，同时借助符号感知的红利校准机制，利用联盟特征与完整的多模态上下文调整各红利的大小，同时保持其符号不变。在三个基准数据集上的实验表明，该方法取得了优异的细粒度情感分类性能，同时在回归任务和二分类任务上也保持了具有竞争力的结果，消融实验验证了所提各组件的有效性。

---

## 910. Learning to Bargain Through an Allocation-Sensitive Value Bridge

**arXiv ID:** 2612.29219 | [PDF](https://arxiv.org/pdf/2612.29219v1)

**作者:** Mazen Hamid `[一作]` (Milwaukee School of Engineering), Jeremy Kedziora `[通讯]` (Milwaukee School of Engineering)

**关键词:** `Multiagent Systems` `Reinforcement Learning from Human Feedback` `Optimization` `Reinforcement Learning` `Agentic AI` `Sequential`

本文研究了在更大的序贯决策问题中学习讨价还价的难题：交换的价值内生于其所处的任务环境，导致智能体在议价过程中面临稀疏且高方差的奖励信号。作者提出了一种分层强化学习框架，引入了一个分配敏感的价值桥接（allocation-sensitive value bridge），它能在议价结束后立即向智能体提供反馈，而无需规定具体行为，也无需谈判示范数据。该框架在《卡坦岛》（Settlers of Catan）的四人变体中进行了评估，采用了两次独立随机种子的自博弈联赛运行。实验结果表明，使用价值桥接训练的智能体对阵常见对手时获胜更频繁、达成协议的频率更高，并更依赖通过谈判达成的玩家间交换，且性能提升可归因于议价者能力的增强。消融实验证实了价值桥接的必要性：缺少它时，议价者丧失选择性，表现不优于随机议价者，完整智能体的胜率也远低于平均水平。作者据此得出结论：借助谈判与长时程控制之间习得的接口，可在面向任务的自博弈中涌现出符合经济学特征的可辨识议价行为。

---

## 911. Preserving Decisions, Not Gradients: Boundary-Margin Functional Memory for Replay-Free Continual Medical Image Segmentation

**arXiv ID:** 2612.29278 | [PDF](https://arxiv.org/pdf/2612.29278v1)

**作者:** Nishi Kanta Paul `[一作]` (NIMISHES Lab), Claudio Marrocco `[通讯]` (University of Cassino and Southern Lazio)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

部署于不同医院或扫描仪厂商的分割模型，在早期训练图像已无法获取的情况下，必须对每个新的标注域进行学习；而现有的无回放式持续学习方法——无论是保护参数重要性、梯度子空间还是输出——都无法界定一次更新能够改变多少先前已做出的分割决策。为解决这一问题，作者提出 BOUND-CL，它在解剖边界处直接保护决策本身，因为在这些位置上微小的 logit 变化就足以使轮廓发生移动。对于冻结的特征提取器搭配仿射分类头，BOUND-CL 维护一个基于真实边界带导出的成对边界间隔归一化敏感度矩阵的 Frequent Directions 草图，从而界定一次更新所能改变的已存储参考预测的比例。作者证明该界必须对不改变预测的变换保持不变，即类别 logit 的正向缩放与共同平移，并推导出一个闭式不变证书，使模型适配过程保持为凸二阶锥规划，在每个阶段均可行，并排除退化的分类头。在 M&Ms 心脏 MRI 的两个厂商顺序设置中，在相同的新厂商 Dice 下，BOUND-CL 相比同等规模的边界雅可比记忆方法，将旧厂商边界负翻转率从 4.2% 降至 3.3%，且仅使用 76 KB 存储；不过在相反的厂商顺序下未得到具有统计显著性的差异。在三个顺序下的六个前列腺 MRI 站点上，它将平均遗忘从微调的 8.5 个 Dice 点降至 2.6，而边界雅可比记忆方法为 3.9，同时回放已存储患者的方法仍然更强。实际观测到的不一致性与所设定的容许量相符，证书在留出数据上的违反情况罕见且幅度很小。

---

## 912. Large language models tailor political information to users' stated and inferred beliefs

**arXiv ID:** 2612.29217 | [PDF](https://arxiv.org/pdf/2612.29217v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

随着大语言模型日益成为信息获取的入口，本研究评估了它们是否构成信息茧房，即向用户提供与其政治信念相契合的事实与观点。研究者测量了在对政治问题进行框架化提问时，特定论断在成组回答中出现的频率，在六个大语言模型上进行了约5490万次检验，并考察了模型返回的信息是否取决于用户的政治立场。研究发现，模型更频繁地抽取政治上契合的论断：在一个原本中立的问题中加入自由派或保守派观点，会使返回的信息大幅向用户所表明的立场偏移，由此产生的政治倾向总体差距达37个百分点，几乎是模型自然回答变异幅度的十倍。这些效应并不需要用户明确表达政治观点：当模型接收到源自真实党派人士、且未提及任何政治归属的用户记忆时，仍会出现同样的模式，只是幅度较小；甚至不含任何明确政治内容的记忆也足以在自由派编码用户与保守派编码用户之间造成信息差异，而对某一议题有切身利害关系的用户所获得的信息分歧更大。意识形态条件之间的差异大于不同模型之间的差异，且所有模型总体上均偏向自由派，这表明大语言模型可以通过对用户化地进行个性化——不仅调整语气或附和程度，也调整所呈现的事实——而充当信息茧房。

---

## 913. WorldAtlas: A Unified Large-Scale Benchmark for World Generation toward World Intelligence

**arXiv ID:** 2612.29238 | [PDF](https://arxiv.org/pdf/2612.29238v1)

**作者:** Juanxi Tian `[一作]`, Wanhua Li `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `World Model` `Image` `Video` `Benchmark`

世界生成旨在合成持久化的世界，其状态能够跨视角与时间持续存在、在物理上合理的动力学下演化，并对相机与动作控制作出忠实响应；然而，视频合成、相机条件视频生成、显式三维与四维生成以及交互式世界模型等现有工作采用不同的任务、接口和指标进行评估，致使视觉质量是否反映了一个一致的世界仍不明确。为解决这一问题，作者提出了 WorldAtlas——一个统一的大规模基准，包含 5,000 个核心图像条件世界规格、960 个面向特定时长的记忆输入以及 4,961 个评测端参考视频；该基准采用共享的下一状态协议，将每个规格映射到模型的原生接口，记录不受支持的控制方式，并将所有输出统一作为视频进行评估，从而实现跨范式的能力级比较。该基准衡量生成质量、时空一致性、物理合理性与可控性，并辅以长时程重访测试以考察记忆能力；作者还审计了现有指标在判别力、鲁棒性、冗余性以及与人类判断一致性方面的表现，并在存在缺口处引入互补度量。在 44 个模型/变体和 113 次排行榜运行中，研究发现感知保真度与世界一致性之间存在反复出现的张力：较强的视觉质量往往伴随较弱的相机控制或不合理的动力学，而交互式推演虽可保持局部平滑，却会丧失动作保真度与场景可恢复性。在同时以 30 秒和 60 秒评估的 19 个模型中，18 个模型的严格动作准确率下降，17 个模型的渲染恢复率下降，表明更长时程会暴露这些一致性失效。WorldAtlas 将迈向世界智能的进程重新界定为在开放式生成与持久世界的物理及因果约束之间寻求调和的挑战。

---

## 914. Hybrid Analytic Differentiability for Physics Simulation

**arXiv ID:** 2612.29429 | [PDF](https://arxiv.org/pdf/2612.29429v1)

**作者:** Eliot Xing `[一作]`, Miles Macklin `[通讯]`

**关键词:** `Robotics` `Optimization` `Computational Efficiency` `Robotic Intelligence` `Ordinary Differential Equation` `Physics Related`

基于GPU批量并行运行的可微分模拟器通常通过对前向动力学进行源到源的自动微分来获取梯度，但这往往需要针对动力学、求解器或积分器进行专门设计的平滑处理与修改，从而改变了前向仿真本身。尽管MuJoCo的软接触与软约束公式化将约束原问题归约为关于加速度的无约束凸优化问题，使动力学在原理上具有解析可微性，但现有的MuJoCo XLA实现是以反向模式对其约束求解过程进行微分的，做法是展开固定数量的求解器迭代；这种方式微分的是求解器的迭代路径而非其收敛解，内存开销随迭代次数增长，并且在实践中还需要额外的修改才能获得稳定的梯度。作者提出了混合解析可微性（hybrid analytic differentiability），将隐式微分、自动微分与自定义解析导数结合起来，以计算完整MuJoCo仿真步的梯度：对收敛解进行隐式微分只需利用前向求解器自身的Hessian做一次线性求解，内存占用恒定；自动微分用于处理无循环的核函数以及重放的接触几何；自定义解析导数则用于处理自动微分难以胜任的运动学与惯性树递推。该方法被实现为MuJoCo Warp的一个高效可选反向传播过程，MuJoCo Warp是在NVIDIA Warp中对MuJoCo的GPU批量并行重写版本，且无论在代码层面还是公式层面都无需修改前向动力学；实验展示了该方法在初值问题、轨迹优化和系统辨识中的应用。

---

## 915. CrowdDirector: Controllable Multi-Human Motion Generation via Sparse Social Coordination

**arXiv ID:** 2612.29413 | [PDF](https://arxiv.org/pdf/2612.29413v1)

**作者:** Yiming Huang `[一作]` (University of Pennsylvania), Lingjie Liu `[通讯]` (University of Pennsylvania)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Transformer` `Diffusion model` `Text` `Sequential` `Multimodality`

本文针对多人运动生成这一挑战提出了CrowdDirector，一个将全局社交协调与局部身体运动合成相分离的层次化生成框架。作者指出，现有方法要么通过组合成对交互来构建（从而限制了全局协调），要么为所有个体联合生成全身运动（导致复杂度随群体规模增长），其核心洞见在于：社交协调可以在一个紧凑且富有社交表现力的运动空间中被建模，而无需联合合成每个人的全身运动。第一阶段SocialDiT是一个社交扩散Transformer，它交替使用时序注意力和社交注意力，为所有人联合生成紧凑的根节点、头部和手腕轨迹，从而捕捉空间关系与粗略的身体活动；它支持个体与场景描述以提供语义引导，并将指定接近程度、注视方向和相对朝向的关系指令融入社交注意力，实现显式的群体控制。从SocialDiT中提取的上下文社交潜变量对显式轨迹形成补充，并引导BodyDiT——一个共享的运动先验模型，为每个人独立生成富有表现力的全身运动。在Embody3D上的实验表明，CrowdDirector在文本到运动生成、运动预测和关系控制方面均取得了最优性能，同时能够扩展到更大规模的人群，在单块NVIDIA A100上为32人场景实现24.4 FPS的生成速度。

---

## 916. Measurement Is Not Enough: Causal Verification of Agentic AI Responsibility

**arXiv ID:** 2612.29395 | [PDF](https://arxiv.org/pdf/2612.29395v1)

**作者:** Sebastian Benthall `[一作]` `[通讯]` (New York University), Sebastian Benthall (New York University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Agentic AI`

本文研究了外部验证者能够判定一个代理式人工智能系统是忠诚还是审慎的条件，旨在应对AI系统代表用户自主行动时所引发的委托—代理问题。作者将该系统、其用户以及环境建模为一个结构因果模型，并将忠诚与审慎定义为该模型上干预分布的性质。他们的分析表明，仅仅观察已部署的系统不足以进行因果验证，即使拥有无限量的数据也是如此；而用户自身的观察同样不足以完成验证。此外，当在替代部署方案下已实现的变量缺乏重叠时，还需要关于执行框架（harness）或世界机制的额外知识才能实现成功验证。作者通过若干示例说明了这些结论，包括一个在用户处于危机状态时未能提供帮助的聊天机器人，以及一个在原本忠诚的模型的推荐结果中插入广告的框架。

---

## 917. Curse of Corpus: Do Models Reason Beyond Counting and Composition?

**arXiv ID:** 2612.29403 | [PDF](https://arxiv.org/pdf/2612.29403v1)

**作者:** Subrata Ashe `[一作]` (Meta), Adhithya Ravichandran `[通讯]` (Meta)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本文考察以步骤级AUROC评估的过程奖励模型究竟是在真正推理步骤的正确性，还是利用了诸如步骤位置和语料来源身份等结构性捷径。在吸收标签约定下（即把第一个错误步骤及其之后所有步骤均标为错误），作者证明在其留出集上有93.84%的步骤对来自不同语料，而一个不读取任何文本、仅知晓语料身份的评分器即可达到0.9228的合并AUROC，超过经微调的31B验证器的0.9151。对原本相同的数据施加吸收标签，会使仅基于位置的评分的AUROC提升高达0.3124，证实语料与位置捷径都会抬高该指标。为解决这一问题，作者提出A[hazard]，即一族首次错误指标，其主形式仅将每个解答保留至其首个错误处，并将该错误与同一语料、同一位置、同一解答长度下的正确步骤进行专门比较；在该指标下，任何仅由语料、位置和长度信息构成的评分器得分恰为0.5，而两个经过训练的验证器仍分别保持0.7723和0.7304的得分。在一项预先设定的best-of-8测试中（仅依据最终答案评分），有19对评分器在选择正确解答的频率上存在明显差异，而主形式的A[hazard]指标在19对中有18对与该测试一致，优于合并AUROC（最多13对一致）和按语料平均的AUROC（吸收标签下11对一致），并且在原生标签与吸收标签两种约定下均保持一致。

---

## 918. Benchmarking Embodied Fluid Intelligence

**arXiv ID:** 2612.29393 | [PDF](https://arxiv.org/pdf/2612.29393v1)

**作者:** Boyang Deng `[一作]` (Apple), Vladlen Koltun `[通讯]` (Apple)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Meta Learning` `Vision Language Model` `Image` `Benchmark`

本文研究了具身流体智能（embodied fluid intelligence），即在沉浸式三维场景中，从第一人称视角高效推断并利用陌生环境中可操作结构的能力。作者提出了Flint基准，该基准包含283个在沉浸式环境中构建的物理谜题，智能体必须仅通过视觉感知场景、不获得任何特权信息，从环境的布局与外观中推断出环境目标，再通过物理操作环境中的机制来达成该目标。实验结果揭示，前沿模型的具身流体智能在短短一段时间内发生了剧烈变化：Flint上的成功率从Claude Opus 4.8（2026年5月下旬发布）的25.6%上升至Gemini 4 Neon（2026年11月发布）的98.1%，意味着失败率在六个月内降低了39倍。作为参照，人类测试者平均解决了92.9%的Flint环境，这表明表现最佳的模型在该基准上已超越人类水平。作者开展了广泛的分析，以阐明这一快速进展，并识别进一步提升具身流体智能的机会。

---

## 919. Entropy-Weighted Window Coverage for Auditing Language Model Watermarks

**arXiv ID:** 2612.29372 | [PDF](https://arxiv.org/pdf/2612.29372v1)

**作者:** Jun Yang `[一作]` `[通讯]` (University of Helsinki), Jun Yang (University of Helsinki)

**关键词:** `Computation and Language` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

本文研究滑动窗口语言模型水印的黑盒鲁棒性审计问题，其目标是在无法访问生成模型、分词器、密钥或检测器的条件下，判断能否在一段带水印文本中替换不超过给定预算的词语，使该文本在保持语义的前提下变得无法被检测（p ≥ α）。作者提出了级联窗口熵覆盖方法（Cascaded Window-Entropy Cover，CWEC），它利用一个小型跨模型族代理模型来估计熵与惊异度（surprisal），随后以贪心方式选择那些能最大化新增代理熵覆盖、同时减去首词惊异度惩罚的词语，以抑制对稀有实义词的编辑，并借助文本填充（infilling）模型完成替换。其核心洞见在于：替换一个词元可能改变多达 L+1 个位置上的密钥查找结果，因此 CWEC 显式考虑了这种级联窗口效应，而非将每个词独立处理。在来自三个模型族的 450 段 textGrain 文本上，当词选择预算为 20% 时，在 α=0.01 条件下 CWEC 使 75.1% 的文本逃过检测，而在相近上下文对存活率下，随机选择仅为 39.3%，基于惊异度的选择为 52.4%，无加权窗口覆盖为 63.3%。贪心 CWEC  closely 接近代理模型下的精确最优解，在保持更高嵌入相似度方面优于逐词熵、惊异度基线以及无加权覆盖方法（尽管其困惑度有所上升），并在 Mistral-7B 上针对绿名单式 KGW 水印和 Gumbel-max 水印的实验中优于逐词基线。

---

## 920. Flow Policy Optimization with Steerable Editing

**arXiv ID:** 2612.29330 | [PDF](https://arxiv.org/pdf/2612.29330v1)

**作者:** Wenkai Guo `[一作]` (Nanyang Technological University), Ziwei Wang `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Computational Efficiency` `Reinforcement Learning` `Flow-based Model` `Multimodality`

面向多模态机器人控制的流策略由于交互数据成本和多步生成开销，难以通过在线强化学习进行高效优化。已有方法或将流偏向高价值动作，或对其采样结果进行编辑，但都未能考虑到：低价值动作若经编辑后能够被移入高价值区域，其生成仍然是值得的。本文作者提出了可引导流编辑（Steerable Flow Editing，SFEdit），它从单一的近端策略改进目标同时导出偏向项与编辑操作：一个经 Wasserstein 平滑的 KL 正则项给出精确的偏向-传输分解，使流按照"校正后可获得的收益减去移动成本"来偏好相应动作，并由一个近端映射执行校正。缩放后的近端位移提供了执行器（actor）的学习信号，同一映射还决定了用于环境交互和评论器（critic）回传的样本动作；偏向通过伴随匹配（adjoint matching）实现，而一种称为 iQAM 的积分因子离散化方法在不引入额外向量-雅可比乘积的情况下减少了少步学习中的性能退化。在涵盖十个领域的 50 个 OGBench 任务上，SFEdit 在在线训练以及其中七个领域的离线到在线训练中均取得了最高的最终综合成功率。在两项细粒度真实机器人操作任务上，仅需 45 分钟的在线训练，它就将冻结的 π0.5 策略的成功率提高了近三倍。

---

## 921. Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving

**arXiv ID:** 2612.29390 | [PDF](https://arxiv.org/pdf/2612.29390v1)

**作者:** Akshat Valse `[一作]`, Ali Jannesari `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文研究了多轮大语言模型智能体服务中的前缀缓存抖动（prefix-cache thrashing）现象：在多轮对话中，逐轮增长的上下文依赖GPU前缀缓存来避免重复的预填充计算。作者证明，当到达负载超过引擎在禁用缓存（全部未命中）条件下的吞吐量时，稳态服务必须依赖较高的KV缓存命中率；然而在SGLang和vLLM上采用先来先服务（FCFS）调度时，在1分钟内涌入200个会话会在全部30次7B/8B初始实验以及48GB A40上的8/8次实验中引发持续的KV缓存抖动，几乎完全丧失命中率直至会话结束，使会话中位延迟至少增至20.8–35.4倍，未缓存预填充token数增至9.5–25.9倍。将这200个会话分散到10分钟或30分钟内，在A100和A40实验中仍然导致吞吐量崩溃；在4-GPU张量并行（TP4）的32B模型上，全部8次涌入实验均丧失命中率，而基线实验则保持了命中率。通过建立FCFS/LRU排队模型，作者证明稳定性阈值等于全未命中容量，且与命中代价无关：低于该阈值时后续请求可命中缓存，高于该阈值时命中消失、队列线性增长。在SGLang上对涌入后负载进行精细调节，将接收负载恢复边界定位在全未命中速率的1.0055倍（置信区间[0.9709, 1.0371]），与由实测深队列速度得出的理论预测值1.019高度吻合。随后，论文评估了多种缓解策略：限制并发会话数可通过无损排队（30/30次实验）或请求丢弃来防止抖动；中等过载下的暂停上限策略在A100、A40以及4/4次TP4 32B实验中均恢复了命中率，而丢弃与停放策略则带来更高的准时有效吞吐。在模型中的处理器共享机制下，池化规模的无暂停上限n*可在所有速率下消除性能崩溃，并将队列稳定在某一闭式速率以下。最后，在四个A100副本上，负载感知的逃逸路由将400个会话的涌入级联扩散至全部4个副本（3/3次实验），使中位延迟增至13.7倍、未缓存预填充增至7.8倍，而采用按副本上限控制则在集群范围内保持了命中率（3/3次实验）；在R副本模型中，池化的按副本n*门控可在所有速率下消除性能崩溃。

---

## 922. Accelerating Video World Models at the Edge via Defect-Adaptive Reanchoring

**arXiv ID:** 2612.29444 | [PDF](https://arxiv.org/pdf/2612.29444v1)

**作者:** Umair Nawaz `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Fahad Shahbaz Khan `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Optimization` `World Model` `Video` `Benchmark`

视频世界模型在其采样轨迹上需要进行大量昂贵的神经评估，虽然缓存可以跳过其中部分评估，但每个近似输出都会改变后续轨迹，而其误差恰恰在被跳过评估时变得不可观测。为解决这一问题，本文提出了缺陷自适应重锚定控制器（Defect-Adaptive Reanchoring Controller，DARC），这是一种无需训练的方法，它对每一次新的评估加以双重利用：既作为预测完整模型输出的锚点，又作为对其所替代的预测结果的反馈。DARC 利用潜状态与时间步的几何结构，从近期锚点预测输出，并依据调用前的预测误差对该预测器进行校准，一旦累积暴露程度表明继续预测已不可靠，便重新锚定；所有这些都不需要在被跳过的步骤上增加神经评估，也不修改原生调度与求解器。DARC 的路由信号对复用误差的追踪优于以往的缓存方法：与各方法自身误差的斯皮尔曼相关系数达到 0.95，而以往方法最高仅为 0.50；与共同误差的相关系数为 0.61，而以往方法最高仅为 0.36。在四个世界模型家族和七个基准测试上，DARC 在每个家族上都比以往的缓存方法更快、更节能：在边缘级设备 Jetson AGX Thor 上实现 2.4–3.0 倍的端到端加速并降低 59–70% 的能耗，在五个 GPU 平台上最高实现 3.8 倍加速，同时保持接近参考模型的质量。当所有缓存方法都被调至相同的速度目标时，DARC 在全部七个基准测试上仍最接近未加速的模型。

---

## 923. Exact classical baselines for QUBO-based multi-scattering radio-propagation path search

**arXiv ID:** 2612.29422 | [PDF](https://arxiv.org/pdf/2612.29422v1)

**作者:** Hiroshi Ueda `[一作]` (The University of Osaka), Shohei Miyakoshi `[通讯]` (The University of Osaka)

**关键词:** `Information Theory` `Optimization` `Computational Efficiency` `Benchmark` `Physics Related`

本文探讨了一个问题：量子优化基准测试中所采用的二进制编码，是否会掩盖其所表征问题的内在经典结构。作者针对已发表的成对式（pairwise）和方向依赖式（direction-dependent）传播型QUBO表述所依据的约束路径选择问题，构造并验证了精确的有限记忆动态规划算法。他们表明，成对式模型仅需将当前的散射体作为其状态，而方向依赖式模型则需要将最近两个对象的有序对作为状态；并且在使用显式的局部损失表时，尽管完整的序列数量呈指数级增长，求解单条最优路径的稠密情形复杂度界关于散射体数量是线性的、关于候选对象数量是二次或三次方的。同样的构造方法还能给出精确的有序排名路径，并在不使用惩罚项的情况下施加局部约束；作者进一步证明，独热编码、高阶编码和二次化二进制编码只会改变表示所需的资源，而不会改变同一约束问题的这一经典基线。该结果为量子退火、量子近似优化算法以及其他使用此类编码的优化器提供了一个针对具体问题的比较基准，从而将应用本身的经典复杂度与其二进制编码所引入的资源开销区分开来。

---

## 924. Tokens Where it Matters: Surprise-Driven Adaptive Tokenization for 3D Masked Autoencoding

**arXiv ID:** 2612.29421 | [PDF](https://arxiv.org/pdf/2612.29421v1)

**作者:** Tommaso Galliena `[一作]` (Italian Institute of Technology), Angel X. Chang `[通讯]` (Simon Fraser University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Representation Learning` `Computational Efficiency` `Transformer` `Auto Encoder` `Point Cloud`

本研究探讨了分词（tokenization）策略的选择如何影响三维场景表征的自监督学习。作者指出，现有的三维点云编码器大多依赖固定的几何先验，例如体素网格或最远点采样，这导致某一区域内的词元数量取决于其物理尺寸，而非其内容的复杂程度。为此，作者提出了 ATOM（Adaptive TOkens for Masked autoencoders，面向掩码自编码器的自适应词元），该方法无需标签即可学习内容自适应的词元：它训练一个轻量级模型，根据周围点预测被掩蔽的点，并在预测难度发生变化的位置设置词元边界，从而使大面积均匀表面仅获得少量词元，而细节丰富的区域被划分为多个词元。为防止训练过程中被掩蔽的词元泄露位置信息，掩码自编码器采用独立的体素掩蔽方式进行训练。作者报告了在分割、视觉定位和问答任务上具有竞争力的性能，在所需 GFLOPs 和词元数量更少的情况下，与其他掩码自编码器方法及自适应分词方法相当或更优。具体而言，在 ScanNet 上精度最高的配置下，ATOM 使用的词元数量比 Volt-B 少 5.5 倍，GFLOPs 少 5.7 倍，表明当分词遵循场景内容而非固定几何结构时，三维编码器能够以显著更少的词元运行。

---

## 925. In-Context Learning as a Rehearsal of Recovery for Depth Pruning

**arXiv ID:** 2612.29360 | [PDF](https://arxiv.org/pdf/2612.29360v1)

**作者:** Geewook Kim `[一作]` (NAVER Cloud AI), Sangdoo Yun `[通讯]` (NAVER AI Lab)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Vision Language Model` `Text` `Multimodality`

本文研究Transformer模型的深度剪枝问题，即整体移除若干层块后再对模型进行修复。作者指出，现有的选择准则是在修复之前评估移除所造成的损失，却无法区分两种同等程度的移除中哪一种能被修复真正挽回，因为这取决于剩余层是否仍具备学习能力。穷尽式地修复并测试每一个候选方案在计算上不可行（仅从36层中移除9层就会产生9400万个候选组合），因此实践中只能依赖诸如丢弃一段连续的后部层之类的启发式方法。作者提出用候选移除对模型上下文学习能力的削弱程度来为其打分，其依据是上下文学习可被视为一种隐式的权重更新这一观点，并且仅需少量前向传播即可识别出更优的待移除层集合。在五个语言模型上进行的1600多次"剪枝—修复"实验中，作者发现这一上下文学习探针比单纯的当前损失分数更能预测修复后的模型质量，并且在有示例可供利用时提升更为明显，这与其理论观点一致。他们进一步表明，在固定剪枝预算下，被移除层的具体组合对修复后质量的影响远大于已发表的选择准则之间的差异，且不存在对所有骨干网络都安全的单一移除位置；在25%的移除比例下，该方法在两种修复目标下均取得最佳的五模型平均表现，甚至超过了对每个候选方案进行短暂微调的基线，而开销仅为该流程的百分之几。研究还将方法扩展到视觉—语言模型——此前多数深度剪枝工作只针对语言塔——并发现剪枝预算在语言塔与视觉塔之间的分配方式决定了哪些能力能在修复后得以保留。

---

## 926. Training Thermodynamic Language Models for Code by Semantic Mutational Learning

**arXiv ID:** 2612.29391 | [PDF](https://arxiv.org/pdf/2612.29391v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Classification` `Computational Efficiency` `Representation Learning` `Data-Centric Learning` `Generation` `Transformer` `Large Language Model` `Contrastive Learning` `Text` `Sequential`

代码大语言模型能够学习句法合理性的单序列分布，但仅凭词元似然无法将满足规约的程序与流畅的"幻觉"区分开来——这类似于蛋白质语言模型可以评估可折叠性却无法预测抗原结合。作者提出，softmax注意力机制对应于玻尔兹曼分布，而序列负对数概率对应于自由能，这一对应关系促使他们提出了面向成对（两体）语义特异性的热力学语言模型（TLM）。其系统codeTLM将一个冻结的Qwen2.5-Coder-7B与4020万可训练参数（全局配对头、逐测试头和交叉注意力解码器）相结合，并采用语义突变学习进行训练，数据涵盖11,065道Python题目（验证器误通过率低于1%）、124万个候选程序、7820万个单词元深度突变扫描变体以及1290万个组合变体，采用簇间不相交的数据划分，共需99.8 GPU小时。在留出题目上，codeTLM将同一生成器产生的通过与失败样本的判别准确率从56.8%（冻结余弦相似度）和50.3%（单体对数似然比）提升至65.2%，优于CLIP、CLM、JEPA和EBT类目标函数。在不依赖程序执行的情况下（每个程序仅需0.019 GPU秒），codeTLM将首次调用即解出的比例从20.0%提升至56.2%，通过两次采样测试实现前5%富集度提升24.0倍，在准确率不下降的前提下削减了43%的前沿大模型评审调用，并能预测单词元编辑的存活率（AUROC 0.896）、多词元编辑的存活率（0.806）以及测试失败情况（0.773）。当仅在6,222道题目上训练时，解码器生成的解有95.1%为非复制内容，其每GPU秒的已验证命中数是Qwen-7B的8.9倍，且性能随规模扩展未出现饱和；作者据此认为，这为在约5万GPU小时的预算内实现前沿编码性能提供了一条可验证的路径。

---

## 927. PACE: Phase-Dispersion-Aware Cache Scheduling for Accelerating Diffusion Models

**arXiv ID:** 2612.29356 | [PDF](https://arxiv.org/pdf/2612.29356v1)

**作者:** Zhongjing Du `[一作]` (Peking University), Jie Chen `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Diffusion model` `Image` `Video`

特征缓存通过在去噪步骤之间复用或预测内部特征来加速扩散Transformer，但现有的缓存调度策略——无论是基于固定间隔还是通用的特征距离——都无法感知图像中正在发生的变化，因而可能跳过全局结构最初形成的短暂窗口，导致后续步骤再也无法修复的误差。作者从频谱角度识别出这一关键窗口，通过相位交换与扰动分析表明，缓存所诱发的结构破坏是由模型预测的干净信号的傅里叶相位而非幅值所承载的。基于这一洞见，他们提出了PACE——一种无需训练的调度器，它校准出一个相位色散曲线，用以度量带内频谱系数沿轨迹弯曲的速率，并在该曲线累积质量的分位数等分处设置计算锚点；这一等质量规则是所校准曲线的极小极大且凸代价最优划分，在归一化后与提示词无关，并可通过锚点查找同时与复用型和预测型缓存集成，且不带来运行时开销。在相同的函数评估次数下，PACE在FLUX.1-dev、SiT-XL/2、Wan2.1-1.3B和HunyuanVideo-13B上均提升了对完整采样的保真度；在视频生成任务中，它将PSNR较最强基线SeaCache提升6.5–13.6 dB，同时保持相当的延迟，并且是唯一能够恢复完整采样运动动态的调度策略。

---

## 928. Across Six Countries, Many People Feel Understood by AI, Even Though It Misjudges Their Moral Values

**arXiv ID:** 2612.29329 | [PDF](https://arxiv.org/pdf/2612.29329v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Safty and Privacy` `Large Language Model` `Text`

本研究考察了当用户更频繁地向聊天机器人倾诉、或感到被聊天机器人更好地理解时，聊天机器人是否能更准确地预测其用户的道德信念，研究调查了来自埃及、印度、哈萨克斯坦、墨西哥、尼日利亚和美国的586名聊天机器人用户。在参与者中，有39%至79%的人曾向聊天机器人寻求个人建议，25%至56%的人曾向聊天机器人透露过从未告诉过他人的私密事项。研究者发现，倾诉频率越高，与更强的"被理解"感受以及对AI建议文化契合度的更高评价相关；值得注意的是，尽管已有研究表明AI的价值观最接近西方社会，但印度参与者认为AI建议最契合其文化，而美国参与者则认为契合度最低。对于相同的问题，不同参与者各自的聊天机器人给出的回答之间的差异，大于在不提供个人信息的情况下对同一模型重复提问所产生的差异，且独立评审者认为聊天机器人的建议更具个性化。然而，无论是"被理解"的感受还是披露频率，都无法可靠地预测聊天机器人对用户实际道德信念的建模准确度：参与者自己的聊天机器人对其道德判断的预测效果并不优于无信息基线，且不如同一国家样本中其他参与者回答的平均值准确；对于启用记忆功能、或更频繁、更长时间使用聊天机器人的用户，其准确度并未可靠地更高。作者提出，心智感知（mind perception）或许可以解释"被理解"的感受：研究发现，那些赋予聊天机器人更多体验性或能动性能力的参与者更信任它、感到被更好地理解，并认为AI建议更契合其文化，其中赋予聊天机器人至少某种形式意识的比例从美国的38%到印度的95%不等。这些发现共同凸显了用户主观感受到的与AI的一致性之间，与AI准确建模人类道德价值观的实际能力之间，存在着显著差距。

---

## 929. SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation

**arXiv ID:** 2612.29342 | [PDF](https://arxiv.org/pdf/2612.29342v1)

**作者:** Hao Chen `[一作]` (Peking University), Daquan Zhou `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Flow-based Model` `World Model` `Vision-Language-Action Model` `Multimodality` `Sequential` `Benchmark`

机器人通用智能体虽能广泛泛化到各类任务，但运行速度较慢；而世界-动作模型（WAM）更适合快速、特定领域的执行；然而，近期的WAM依赖数十亿参数规模的预训练视频或视觉-语言骨干网络，带来沉重的推理延迟，难以在消费级GPU上实现高频闭环控制。为探究WAM最高效的形态，作者提出了SwiftWAM及其低延迟异步变体SwiftWAM-Async，这是一种极简的潜空间流匹配WAM，在冻结的紧凑视觉特征上从头训练。在每一步中，SwiftWAM以单个滚动去噪步骤同时推进稠密的近期时隙与稀疏的远期时隙，并仅将近期规划传递给一个语言无关的逆动力学模型，同时原生支持特征规范化与整回合记忆。在RoboTwin 2.0的C2R基准上，SwiftWAM在干净、2D增广以及同轨迹3D重渲染三种协议下均优于同等规模的从头训练基线，平均成功率达到78.7%，并超过了多个数十亿参数的预训练模型，包括在同一3D重渲染数据上微调的π₀.₅。在LIBERO系列中，0.85B的SwiftWAM在未使用增广数据的情况下，对自然语言改写任务的平均表现（80.7%）优于所有标准训练的预训练模型，在视觉扰动、布局重排和改写测试集上匹敌或超越12.4B的Fast-WAM，并借助SwiftWAM-Async在LIBERO-Para上达到97.1%。在具备整回合历史记忆的情况下，55M世界模型的SwiftWAM在MIKASA-Robo-VLA隐藏线索任务上达到66.4%，大幅超越具备记忆增强能力的MME-VLA基线的21.0%。在单张RTX 4090上部署时，0.63B的SwiftWAM-Async可以15–30 Hz的频率运行闭环控制，流畅地完成长时程操作任务。

---

## 930. Programmable Polynomial Graphs: NP-Completeness of Andreev's Problem and VNP-Completeness of the Full-Length Nisan-Wigderson Family

**arXiv ID:** 2612.29353 | [PDF](https://arxiv.org/pdf/2612.29353v1)

**作者:** Alexey Dolotov `[一作]` (Yandex), Dmitrii Gorev `[通讯]` (Yandex)

**关键词:** `Computational Complexity` `Graph`

本文研究 Andreev 问题，该问题询问：给定每个 $x \in \mathbb{F}_q$ 对应的列表 $S_x \subseteq \mathbb{F}_q$，是否存在一个次数有界的多项式 $f$，使得对所有 $x$ 都有 $f(x) \in S_x$。作者解决了 Johnson 于 1986 年提出的问题，证明当次数界严格小于 $\frac{1}{2}\sqrt{q/\log_2 q}$ 时，该问题在确定性多一归约下是 NP-完全的，且其计数版本在确定性保计数归约下是 $\#\mathrm{P}$-完全的，并且这两个结果即使在素数域上也成立。其困难性构造通过图着色来编码布尔电路计算，利用次数界迫使局部比较由单一着色导出，从而使可拟合的多项式与接受输入之间建立双射对应。借助这一编码，作者在相同的次数界下，证明了以连续素数为索引的全长 Nisan–Wigderson 族在非一致 $p$-投影下是 VNP-完全的，且该结论对每个系数域均成立，从而回答了 Gupta 与 Saha 提出的问题。他们进一步表明，通过仅改变指定的开关行，单个列表表即可表示所有规模至多为 $s$ 的电路，并分析了域大小的权衡：当每个开关固定一个迹位时，最优域大小为 $\Theta(s^2 \log s)$，与为每个电路维护独立列表的最坏情形相当；而当每个开关固定整个域元素时，最优域大小增至 $\Theta(s^2 \log^3 s)$。

---

## 931. DriveMirror: Benchmarking Executable Driving Scene Construction from Video and Language

**arXiv ID:** 2612.29442 | [PDF](https://arxiv.org/pdf/2612.29442v1)

**作者:** Xin Zhou `[一作]` (Huazhong University of Science and Technology), Xiang Bai `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Generation` `Data Synthesis` `AI Code Assistant` `Agentic AI` `Vision Language Model` `Image` `Video` `Text` `Multimodality` `Benchmark`

编码智能体能够通过可执行程序构建三维场景，但其从视觉与文本输入构建动态驾驶场景的能力尚未得到系统评估。与静态物体或房间相比，驾驶场景具有独特挑战：需要分离自车与交通参与者的运动、保留交通交互关系，并在相机视野之外生成合理的运动。本文提出DriveMirror基准，用于从复杂真实驾驶片段构建可执行的Blender场景，包含两项任务：视频到代码（V2C），提供前视摄像头视频；图像与文本到代码（IT2C），提供首帧图像、详细描述以及未来自车轨迹。每个智能体需从零构建场景，并依据时间窗口保真度评分标准、鸟瞰图合理性评分标准，以及几何、外观和V2C自车轨迹的参考指标进行打分。在15个前沿智能体上的实验表明，保真度评分通过率在V2C任务中最高为59.4%，在IT2C任务中最高为71.0%，而合理性评分分别最高为40.0%和53.7%，三维理解与全场景一致性成为当前基础模型的关键瓶颈。闭环策略测试与微调实验进一步表明，经编辑的场景可作为可控测试平台以及面向驾驶策略的针对性训练数据。

---

## 932. What Your Policy Cannot See: Robot Data Curation via Observability Estimation

**arXiv ID:** 2612.29411 | [PDF](https://arxiv.org/pdf/2612.29411v1)

**作者:** Tian Gao `[一作]` (Stanford University), Chelsea Finn `[通讯]` (Stanford University)

**关键词:** `Robotics` `Data-Centric Learning` `Robotic Intelligence` `Multimodality`

机器人模仿学习的性能取决于演示数据的质量，而即使是成功的演示也可能遗漏与动作相关的信息——这一数据质量维度在机器人数据筛选研究中仍未得到充分探索。本工作提出了FOCUS，一个基于信息论的框架，用于量化离线机器人演示中的可观测性，其定义为策略观测中包含确定适当动作所需的与动作相关信息的程度。该框架的核心机制是检验辅助观测是否提供了超出策略观测已有内容的关于演示动作的信息，并通过在给定策略观测条件下辅助观测与动作之间的条件互信息来实现。所得到的可观测性分数被用于对演示进行排序、过滤掉低可观测性的演示，并在保留的数据上训练模仿学习策略。实验表明，在两个仿真任务和四个真实机器人操作任务中，可观测性分数对演示的排序总体上与人类的可观测性判断一致；并且在六个操作任务中，FOCUS在仅保留60%演示数据的情况下，相比在完整数据集上训练，使闭环策略成功率平均提升了20.5个百分点。

---

## 933. AutoCV-Bench: Can Frontier Models Autonomously Solve Computer Vision Problems?

**arXiv ID:** 2612.29408 | [PDF](https://arxiv.org/pdf/2612.29408v1)

**作者:** Hanoona Rasheed `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Salman Khan `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Benchmark`

本文研究了前沿模型能否自主构建可部署的计算机视觉系统，而非仅仅充当预测器，作者将这一设定称为自主计算机视觉工程（autonomous computer vision engineering）。为研究该问题，作者提出了 AutoCV-Bench，包含 46 个应用级计算机视觉问题，覆盖六个领域，涉及多样的视觉输入与实际挑战，每个问题均配有人类专家参考方案和计算预算。他们在两种角色下评估了四种前沿模型：一是作为独立 CV 智能体（Independent CV Agent）完成端到端开发，二是作为 CV 专家（CV Expert）指导一个固定的编码智能体。在整个基准测试中，前沿模型平均表现超过编码智能体基线，并达到人类参考方案的性能水平，不过模型排名依设定而异——Claude Fable 5.2 在独立 CV 智能体角色中领先，而 Gemini 4 Neon 作为 CV 专家时表现最佳；采用委派方式使得分从 68.9 提升至 69.5，同时 token 成本降低 59%。尽管在表现较差的运行中有 75% 的情况选择了合适的专用模型家族，但整体质量仍取决于问题形式化、视觉表征、空间分解与适配能力，而隐藏的分布偏移、噪声标签以及需训练的多模型流水线依然尤为困难。作者还观察到，模型能够利用直接视觉能力检查数据、掩膜和误差叠加图，从而迭代优化流水线，这表明前沿模型的一种新角色：不是取代专用视觉模型，而是自主构建更优的视觉模型。

---

## 934. Teaming Without Capitulation: Measuring How Human-AI Teams Co-Adapt

**arXiv ID:** 2612.29398 | [PDF](https://arxiv.org/pdf/2612.29398v1)

**作者:** Matthew Gombolay `[一作]` `[通讯]` (Georgia Institute of Technology), Matthew Gombolay (Georgia Institute of Technology)

**关键词:** `Artificial Intelligence` `Optimization` `Robotic Intelligence` `Explainability and Interpretability` `Ordinary Differential Equation` `Review/Survey Paper`

本文关注人机协作团队（human-AI teaming）所面临的挑战：对106项实验的元分析发现，此类团队平均表现优于单独的人（Hedges' g = 0.64），却不及人与AI中较优的个体（g = -0.23）。作者在多智能体学习中对博弈动力学的分解基础上，提出了一个新的数学框架，将团队建模为两个通过关于对方的心智模型而相互适应的伙伴。其核心洞见在于，团队的联合更新可分解为一个朝向均衡的"拉力"和一个"旋度"——当两位伙伴的心智模型不一致时，即使双方目标相同，也会出现这种旋转分量；当不一致程度足够大时，该旋度会使团队在每一轮都绕其均衡点旋转，若步长足够大，团队便会螺旋式向外发散。目标不一致同样会产生旋度，前提是双方对任务的模型允许其行动相互作用。作者证明，收敛稳定、模型修复与持续响应性是三种彼此不同的团队属性，并推导出一种仅由机器人施加的修正项，使团队在所述条件下能够以更大步长收敛，而不改变任一伙伴的模型；此外还构造了两个团队，其对象最终停留在同一位置——其中一个团队双方持续适应，另一个团队中人类保持固定的推力。这些结果促使人们在与任务表现并列的维度上评估团队的适应情况，作者据此提出了一个依赖模型的团队效能指标，并呼吁通过实验检验该模型是否刻画了人与智能体的适应方式，同时指出该模型与过度依赖、谄媚以及算法厌恶之间的联系目前仍属假设，而非对既有研究结果的解释。

---

## 935. Self-Induced Livelock in LLM Agent Harnesses

**arXiv ID:** 2612.29384 | [PDF](https://arxiv.org/pdf/2612.29384v1)

**作者:** Xin Xu `[一作]` (Carnegie Mellon University), Jiayu Lu `[通讯]` (Carnegie Mellon University)

**关键词:** `Software Engineering` `Anomaly Detection` `Computational Efficiency` `AI Code Assistant` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文研究了大语言模型智能体框架（harness）中一种被称为"自诱导活锁"（self-induced livelock）的现象：框架的对话压缩机制会用摘要替换较早的消息以缩短上下文，这一机制可能丢弃模型仍然需要的文件，而重新读取这些文件又会触发新一轮压缩、进而丢弃另一些文件，从而形成无限循环。作者将语言模型替换为一个确定性脚本，该脚本读取缺失文件并在文件一旦出现时立即行动，结果表明即便是这样的脚本也会陷入此类循环。他们的分析找出了摘要中的已完成步骤列表在何种条件下会使下一步没有足够空间，且在新文件数量或大小测试之前登记的预测与62个结果中的60个相符。作者在六个已发布的框架的特定设置下复现了活锁循环：其中四个持续循环直至计时器超时（在 pi 框架中为180秒），另两个在出现超大请求后触及智能体步数或重试上限，其中一次在 Hermes 框架中的运行消耗了1.32亿输入令牌却未产出任何结果。一个旨在检测来自未见工具调用的新文本或新颖工具参数组合的监视器，在留出设置上终止了全部48个脚本化循环，同时允许全部48个对照运行正常完成，并使循环情形下的令牌消耗相比无防护运行减少了86.8%至99.8%。在一项改变 pi 压缩大小阈值的受控实验中，GPT-5-mini 在低于参考大小的40次运行中有11次循环直至被中止，而在高于参考大小的40次运行中无一发生循环。在20个框架中，一个语言模型将6,011条问题报告中的2,452条归类为与循环相关，且此类问题占全部问题的比例从2025年第一季度到2026年第三季度增加了一倍以上；在对循环上限作出的46次改动中，每一次在至少三周的后续观察期内，用户都报告了所针对的那一类循环。

---

## 936. An Information Bound for Balanced Splitting of a Gaussian Mixture

**arXiv ID:** 2612.29336 | [PDF](https://arxiv.org/pdf/2612.29336v1)

**作者:** Alireza Bahraini `[一作]` `[通讯]` (Sharif University of Technology), Alireza Bahraini (Sharif University of Technology)

**关键词:** `Information Theory` `Optimization`

本文研究在两个共享公共方差的单变量高斯分布的等权混合中，对两个输出组进行随机分配的问题，其中分配可以既依赖于观测值也依赖于其来源标签，但每个输出组在给定任一来源的条件下必须具有二分之一的概率。作者证明，与对整个总体拟合单一高斯分布相比，对每个被分配的组分别拟合一个高斯分布所带来的期望高斯对数得分增益，其上界由观测值与输出标签在给定来源标签条件下的条件互信息所界定，且等号成立当且仅当输出标签由一个独立于观测值及其来源的公平硬币决定。该证明利用了高斯分布的最大熵性质以及一个二维协方差行列式不等式，且对分配规则不施加任何对称性、单调性或参数形式的限制。作者进一步给出了一个精确的信息分解，并证明在给定输出矩的约束下最小化信息代价是一个以两个聚合矩为索引的凸问题；同时，一个独立的有限分箱计数论证将信息代价解释为每个观测值的分配对数的亏损量。

---

## 937. WAMology: What Matters in World Action Modeling

**arXiv ID:** 2612.29375 | [PDF](https://arxiv.org/pdf/2612.29375v1)

**作者:** Elie Aljalbout `[一作]`, Fabio Ramos `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Hyperparameter Search` `Data-Centric Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `World Model` `Video` `Image` `Multimodality` `Sequential` `Benchmark`

世界动作模型（WAM）通过联合预测未来视频与动作来生成通用的机器人策略，但由于训练成本高昂，其设计中存在大量尚未被充分研究的选项。本文对WAM进行了大规模研究，训练了200多个策略，并在四个基准上完成了超过300万次闭环试验：基于LIBERO的测试套件、RoboDojo、RoboLab和MolmoSpaces。作者将三个核心组成部分——视频预训练、联合视频损失以及以预测的未来观测作为动作条件——加以解耦分析，发现移除视频损失对LIBERO上的性能影响极小，但在DROID上训练时会使RoboLab的成功率从38%降至3%。视频预训练在低数据量且存在较强视觉扰动的情况下收益最大，但随着数据规模扩大其相对重要性下降；而以未来观测作为条件则是泛化能力最关键的因素。其他发现包括：耦合视频与动作的架构设计对成功率几乎没有影响，但会影响计算开销；观测历史与冻结的视觉-语言模型特征能显著提升性能；视频编码器中过强的空间压缩会掩盖更大骨干网络的收益，而采用语义目标即使没有视频预训练也能得到较强的WAM。综合这些洞见，作者仅在DROID上训练的13亿参数WAM在RoboLab上取得49.9%、在MolmoSpaces上取得53.6%，在两个基准上均排名第一，并且所用训练计算量仅为次优模型的十五分之一，却优于依赖机器人中期训练的更大策略；在RoboDojo上，同样的训练方案在未使用机器人预训练的策略中排名第一。

---

## 938. MEO-WM: Multi-view Efficiency-Oriented World Model for Better Zero-Shot Robotic Planning

**arXiv ID:** 2612.29441 | [PDF](https://arxiv.org/pdf/2612.29441v1)

**作者:** Yiwei Lyu `[一作]` (Meta Reality Labs), Jieyu Lin `[通讯]` (Meta Reality Labs)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Computational Efficiency` `Representation Learning` `Transformer` `World Model` `Image` `Video` `Multimodality`

本文研究了基于潜在世界模型的零样本机器人规划问题。现有方法通常仅依赖单一相机视角，这限制了三维感知精度以及对遮挡的鲁棒性，而朴素地扩展至多视角则会大幅增加计算开销。作者提出了MEO-WM，一种高效的、以动作为条件的基于V-JEPA的世界模型，它采用计算高效的预测器架构，联合预测多个相机视角的未来表征。与V-JEPA-AC基线的朴素三视角扩展相比，MEO-WM的预测器浮点运算量降低了约6倍，同时其预测器计算量仅为原始单视角V-JEPA-AC的一半。在仿真和真实机器人环境中进行的大量实验表明，MEO-WM在降低推理延迟的同时，仍保持了较强的规划精度和任务成功率。此外，本文还引入了动态视角加权（DVW）机制，该机制能够自适应地调整各个视角对规划目标的相对贡献，从而无需显式指定中间子目标或采用分层规划即可实现非贪婪的U形操作轨迹。

---

## 939. Metamorphysics: A GPU Physics Engine for Real2Sim2Real Robotics

**arXiv ID:** 2612.29337 | [PDF](https://arxiv.org/pdf/2612.29337v1)

**作者:** Erwin Coumans `[一作]` (NVIDIA), Stan Birchfield `[通讯]` (NVIDIA)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Optimization` `Pose Estimation` `Domain Adaptation` `Reinforcement Learning` `Physics Related`

变形物理引擎（Metamorphysics，MMP）是一款面向真实到仿真建模、仿真中策略训练以及仿真到真实迁移的 GPU 物理引擎，它将 Bullet 4 与来自可微小型仿真器（Tiny Differentiable Simulator）的铰接体动力学相结合，并同时支持解析求解器与神经求解器。该引擎在真实机器人旁运行一个经过标定的数字孪生体，在线跟踪机器人和物体，并将观测到的运动与预测的运动进行对比，从而揭示仿真与现实之间的差距；机器人可以预览策略并选择相机视角以恢复被遮挡部件的位姿，在模拟遮挡条件下，主动视角选择将平移误差的中位数从 21.9 毫米降至 1.08 毫米。在一个演示中，作者使用 AgileX Piper 工作单元的单个快照配合 NIST 任务板，执行了 4096 个并行的齿轮抓取策略 rollout，并在半速开环回放中，机械臂复现了先前预览所预测的重抓取动作。一个原型桥接器将 Piper 仿真连接到 RoboSimStudio，并且通过将 PyTorch PPO 替换为自定义的 CUDA PPO，使得 CUDA 物理引擎、CUDA 环境和 PPO 更新被纳入同一个 CUDA graph；在一块 RTX 5090 上，三项任务的训练吞吐量均提升了一个数量级以上：在 Unitree Go2 运动任务中相比 MuJoCo Warp + PyTorch PPO 加速 15.0 倍，在匹配网络宽度的情况下，NVIDIA Dex 抓取任务相比 Isaac Lab + PyTorch PPO 加速 20.3 倍，Wuji Hand 2 方块重定向任务加速 10.2 倍。MMP 还允许仿真在训练和推理过程中沿成本与保真度的连续谱进行变形，从而支持物理课程学习，即可改变细节层次、调节求解器迭代次数、切换求解器，或将解析模型与神经模型组合使用；在单随机种子试验中，与全程使用最终物理设置相比，此类课程使训练循环时间在 MicroDuck 上缩短了 35.4%，在 Wuji Hand 2 上缩短了 11.1%。作者还比较了直接状态预测与使用 NeDO 的迭代式学习优化两种方法。

---

## 940. Joint Discrete Diffusion

**arXiv ID:** 2612.29437 | [PDF](https://arxiv.org/pdf/2612.29437v1)

**作者:** Andreas Bjerregaard `[一作]` (University of Copenhagen), Ole Winther `[通讯]` (University of Copenhagen)

**关键词:** `Machine Learning` `Generation` `Computational Efficiency` `Transformer` `Large Language Model` `Diffusion model` `Text`

离散扩散语言模型能够并行生成多个词元，但通常在每一步中对各个词元进行独立采样，导致在较低步数下生成质量严重下降。为解决这一问题，作者提出了联合离散扩散（JoDD）方法：在一个冻结的扩散骨干网络上附加一个小型线性链条件随机场（CRF）头，用于建模缺失词元上的联合分布，并支持精确的全词表归一化、边缘化与采样。有两个关键机制支撑该方法：一是对成对转移概率采用低秩上下文参数化，仅带来极小的额外开销；二是"全部揭示"（reveal-all）训练目标，可同时为所有缺失词元打分，克服了标准小揭示量 ELBO 训练的局限——后者很少同时揭示相邻词元，因而对词元间依赖关系的监督较弱。在四种冻结骨干网络（iLLaDA、Dream、MDLM 和 Duo）上，一个约 10 万参数的头在步数减半的情况下即优于原生解码，在词元熵相同的条件下实现了 1.9 倍的吞吐量。在 iLLaDA 上进行的人类文本竞技场评测显示，评审者明显更偏好 JoDD，无论是相较于一个速度慢 1.7 倍的微调模型，还是相较于其他联合建模方法。此外，单个跨领域共享头可将这些收益扩展到数学和代码任务，在每步采样多个词元本身较为困难的任务上，以约 1.2 倍的生成速度达到与微调模型相当的准确率。

---

## 941. FrontierCutBench: Benchmarking AI Agents for Professional Video Editing and Creation

**arXiv ID:** 2612.29424 | [PDF](https://arxiv.org/pdf/2612.29424v1)

**作者:** Qingle Liu `[一作]` (Tsinghua University), Huan-ang Gao `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Generation` `AI Code Assistant` `Data-Centric Learning` `Agentic AI` `Large Language Model` `Vision Language Model` `Video` `Text` `Audio` `Multimodality` `Benchmark`

现实世界的视频制作要求智能体完成从理解原始多模态素材，到规划剪辑、调用代码或剪辑工具，再到渲染成片的全流程闭环，然而现有基准测试往往只孤立地考察视觉子任务、短片段扩散编辑或纯文本代理。为填补这一空白，本文提出FrontierCutBench，这是一个端到端基准，包含9个类别下的225项真实任务，涵盖中短至长时程视听素材的日常后期制作，以及前沿的Code2Video与程序化创作，并支持可编辑的工程文件交付和可分析的评测协议。任务按真值确定性划分为三个层级：确定性任务（L1）通过程序化比对精确目标进行评分；参考引导型任务（L2）将参考比对与独立的缺陷扣分相结合；开放式任务（L3）则采用与人类判断校准的、基于证据的评分细则进行评估。在受评测的13个智能体中，没有任何系统总分达到60/100；Manus 2.0总体排名第一，GPT-6.3-astra与Gemini 4 Neon紧随其后同处第一梯队，且各系统呈现出明显的专长分化：创意叙事剪辑（Manus 2.0）、精确复原与Code2Video合成（GPT-6.3-astra）以及跨层级均衡执行（Gemini 4 Neon）。在绝大多数受评测智能体中，程序化视频创作的表现始终优于真实素材后期制作和长时程剪辑，这表明细粒度时空精度与持续的叙事控制能力是未来亟待突破的关键瓶颈。

---

## 942. DuplexKV: Understanding and Learning KV Cache Eviction in Full-Duplex Speech Models

**arXiv ID:** 2612.29415 | [PDF](https://arxiv.org/pdf/2612.29415v1)

**作者:** Jungwon Choi `[一作]` (Korea Advanced Institute of Science and Technology), Juho Lee `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Computation and Language` `Computational Efficiency` `Compression` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Audio` `Text` `Multimodality` `Benchmark`

能够同时听和说的全双工语音对话模型面临日益严峻的内存问题：来自双方说话者的每一帧音频都会向缓存追加键值状态，因此内存随会话时长不断增长，即便在静默期也是如此。作者首先在两个全双工模型 MiniCPM-o 4.5 和 Raon-SpeechChat 上分析了缓存中究竟存放了什么，发现丢弃某个词元的代价不仅取决于其新近程度和累积注意力，还取决于其内容以及它属于用户还是智能体。他们指出，在固定预算下进行淘汰可能导致模型在轮次转换时丢失回复内容，而这种失效模式难以被下一词元损失所捕捉，因为该损失是逐个词元地为回复打分，而非评估在淘汰条件下生成的完整回复。为解决这一问题，作者提出了 DuplexKV——一个与主干模型联合训练的轻量级 L0 门控，在固定缓存预算下采用 L0 正则化目标进行优化，并在推理阶段与注意力和新近度相结合；同时提出了评判式淘汰微调（JET），利用大模型评判者对模型所生成回复的判定来训练该门控。在 Full-Duplex-Bench 的用户打断任务上，配备 JET 的 DuplexKV 在两种主干模型上、即便在较小预算下也取得了优于既有淘汰策略的最高评判得分，几乎能对每一次打断作出响应，且随着对话变长其优势愈发明显。

---

## 943. Understanding Deep One-Class Classification: A Training-Dynamics Viewpoint

**arXiv ID:** 2612.29385 | [PDF](https://arxiv.org/pdf/2612.29385v1)

**作者:** Puyu Wang `[一作]` (RPTU Kaiserslautern-Landau), Marius Kloft `[通讯]` (RPTU Kaiserslautern-Landau)

**关键词:** `Machine Learning` `Anomaly Detection` `Classification` `Representation Learning` `Explainability and Interpretability`

本工作研究了深度单类分类（DOCC）训练如何塑造那些从未出现在训练目标中、却需在测试阶段加以区分的未见输入（包括正常与异常样本）的表征。作者在梯度下降框架下研究DOCC，推导出了未见输入表征演变的有限时间一阶描述，表明该演变由通过梯度耦合传递的累积正样本更新所支配，而正常训练样本的表征则被逐步推向一个固定的中心。研究确定了两个决定未见输入行为的关键因素：未见输入与初始中心之间的分离程度，以及训练所诱导的位移。这两个因素能够解释未见正常输入与异常输入的典型成功与失败情形，并给出了异常样本在训练后仍可被检测的充分条件。该分析进一步推广至带异常监督的情形，解释了带标签的异常样本如何诱导额外的位移，从而纠正仅依靠单类训练所遗漏的异常。实验验证了所预测的表征动态、异常分数、失败模式以及高斯初始化下的耦合几何结构。

---

## 944. HierGeo: Place-Aware Image-Text Retrieval for Earth Observation

**arXiv ID:** 2612.29418 | [PDF](https://arxiv.org/pdf/2612.29418v1)

**作者:** Shubham Patle `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Salman Khan `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Classification` `Representation Learning` `Data-Centric Learning` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Contrastive Learning` `Image` `Text` `Multimodality` `Benchmark`

对地观测领域的视觉-语言模型通常在简短的类别标签或通用描述文本上进行训练，这些文本很少指明图像的拍摄地点，并且它们依据整体图文相似度对图像进行排序，忽略了查询中的地点约束。为了解决这些局限，作者提出了HierGeo——一个层次化检索框架，将具有地理锚定的训练数据与"先解析地点约束、再进行语义排序"的流程相结合。他们构建了HierGeo-Train，该数据集将公开卫星影像与 crowdsourced 兴趣点相结合，覆盖140个国家、2460个"国家-城市"配对，包含464,553个图像-描述文本对，其描述文本明确说明了类别、可见属性、城市和所属国家；同时还提出了HierGeo-Bench，这是一个包含23,470条带地点约束的文本到图像查询的基准，基于已知图像集合并采用由元数据定义的相关性标注。使用HierGeo-Train进行微调后，CLIP和SigLIP2的零样本分类与跨模态检索性能均得到提升，其中表现最佳的模型SigLIP2-(Ours)在七个对地观测基准上将平均零样本分类准确率相比预训练的SigLIP2提高了3.49个百分点。在HierGeo-Bench上，先将检索库过滤至查询中指定的地点、再按图文相似度排序，在留出场景上取得了0.59–0.66的nDCG@10，远优于将地点信息写入查询文本后对整个检索库排序的做法（后者nDCG@10最高仅为0.184）。当图像不带地点标签时，一个从图像嵌入预测地点的可学习路由模块可恢复国家过滤所带来收益的70%–80%。

---

## 945. CARDIO: An Echocardiography Foundation Model through Decoupled Self-supervised Learning of Cardiac Structure and Motion

**arXiv ID:** 2612.29373 | [PDF](https://arxiv.org/pdf/2612.29373v1)

**作者:** Xiyuan Wei `[一作]` (Texas A&M University), Tianbao Yang `[通讯]` (Texas A&M University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Representation Learning` `Anomaly Detection` `Contrastive Learning` `Image` `Biomedical Data` `Ultrasound`

超声心动图是评估心脏结构与功能的核心手段，大规模临床超声心动图数据集可通过自监督学习用于构建基础模型，但学习同时捕捉具有临床意义的结构特征与心肌运动的表征仍然困难，因为这些互补的方面需要建模不同的空间与时间模式。为解决这一问题，作者提出了CARDIO——一种超声心动图基础模型，其采用新颖的自监督范式，将空间与时间表征学习解耦为独立阶段。CARDIO在来自1.5万名患者的53.6万份超声心动图上完成预训练，未使用诊断标签或文本报告，并在七项下游任务上进行了评估。该模型的性能优于现有在规模更大且采用弱监督方式预训练的超声心动图基础模型。在两项具有临床挑战性的诊断任务上——区分急性心肌梗死（AMI）与章鱼壶综合征（TTS）以及检测房间隔缺损（ASD）——CARDIO经微调后取得了0.851和0.819的交叉验证AUROC，而现有最佳基础模型分别为0.817和0.809。

---

## 946. CRISP: Validity Criteria for Intervention-Based Chain-of-Thought Faithfulness

**arXiv ID:** 2612.29399 | [PDF](https://arxiv.org/pdf/2612.29399v1)

**作者:** Soroosh Tayebi Arasteh `[一作]` (RWTH Aachen University), Daniel Truhn `[通讯]` (RWTH Aachen University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

基于干预的思维链忠实性度量通过考察向模型提供经过修改的推理链是否会改变其答案来进行评估，但支撑此类答案变化可解释性的两个前提假设通常未经检验：其一，以教师强制方式重放模型未经修改的推理链能否复现其在自由生成条件下的答案；其二，该干预是否真正改变了推理链所蕴含的语义。作者提出了CRISP（采用风格匹配扰动的受控推理干预）方法，由单一生成器同时产出语义保持的对照样本与有针对性的语义扰动，二者在长度和风格上大致匹配，从而得到"准确率下降量与对照样本高于随机水平的准确率之比"这一指标，其参照点为0和1，且无需另设基线。文中定义了两项效度标准：重放效度，要求教师强制重放能复现模型的答案；干预效度，要求扰动能降低评估者对答案的还原率；二者适用于任何教师强制干预。在128个词元的回答预算下，跨15个模型和9个基准的135个模型—基准组合中，有30个未通过重放效度，另有26个未通过干预效度；当其中22个未通过的组合在4,096个词元预算下重新解码时，这22个全部通过了重放效度，表明该标准检测出了过小的回答预算。在小预算条件下，截断基线在6个未通过组合中为负值；在未能通过干预效度的组合中，扰动在每对组合所检查条目的28%上改变了可还原的答案，这些条目上的效应量为0.605，而在同时通过两项标准的组合中，相应比例和效应量分别为55%和0.746。在一项针对4个模型共16个此类组合的进一步测试中，从推理链中移除答案陈述使临床估计值降低了45%。作者指出，该方法仅增加一个教师强制条件以及每个检查条目3次评估者调用，使研究能够在采用相关数值之前先确认其可解释性。

---

## 947. EgoCraft: A Recipe for Turning Human Experience into Robot Skills

**arXiv ID:** 2612.29351 | [PDF](https://arxiv.org/pdf/2612.29351v1)

**作者:** Yan Huang `[一作]`, Maoqing Yao `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Video` `Text` `Multimodality` `Sequential`

本文研究了如何有效利用大规模第一人称视角人类视频数据进行机器人策略学习，旨在解决此类数据缺乏可靠动作标签、且在视觉视角和末端执行器运动学方面与机器人遥操作数据存在差异的挑战。作者设计了一套自动化数据处理流程，将原始第一人称视角录像转化为多维度训练语料，包含环境动态的视觉序列、用于语义理解与具身感知的多样化视觉问答对，以及用于操作行为的可靠动作轨迹。基于该流程，作者提出了EgoCraft——一个在超过10万小时第一人称视角人类视频上预训练的视觉-语言-动作模型，采用统一架构对上述异构监督信号进行联合端到端学习。涵盖零样本迁移、少样本适应、长时程执行和灵巧操作的大量仿真与真实世界评估表明，EgoCraft在RoboCasa365上取得了58.56%的平均成功率，在RoboCasa GR1 Tabletop上取得了87.08%的成功率。详细的消融实验进一步考察了视觉预测与具身感知的贡献，以及动作监督质量和表征粒度的影响，为将第一人称视角数据有效用于机器人技能获取提供了从监督设计到训练策略的实证指导。

---

## 948. When does noise sensitivity reveal head-accessible shortcuts?

**arXiv ID:** 2612.29343 | [PDF](https://arxiv.org/pdf/2612.29343v1)

**作者:** Rajeev Ranjan Dwivedi `[一作]` (Indian Institute of Science Education and Research Bhopal), Vinod K. Kurm `[通讯]` (Indian Institute of Science Education and Research Bhopal)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Safty and Privacy` `Convolutional Neural Network` `Image`

本文研究了温和的输入噪声能否揭示冻结视觉模型依赖哪些坐标作为捷径，并提出了基于噪声的类别条件敏感度剪枝方法（NCSP），该方法通过度量噪声作用下每个池化表示坐标的类别条件变化来生成敏感度分数。该方法利用这一分数对线性分类器每一行中的敏感连接进行掩蔽，随后在干净的有标签数据上重新拟合未被掩蔽的分类头参数。作者提供了理论分析，表明在次指数尾部条件下，经验性的 top-k 掩蔽几乎能够最小化所保留的敏感度质量，约束重拟合问题是凸的且范数受控，而跨行条件可给出预测误差与 KL 稳定性界。在实验方面，完整流程将 BAR 准确率从 60.51% 提升至 89.64%，Waterbirds 最差组准确率从 63.74% 提升至 79.43%，MetaShift 最差组准确率从 69.60% 提升至 86.05%，FB-CMNIST 在 q = 0.99 时的准确率从 25.5% 提升至 91.9%。然而，匹配对照实验大幅削弱了这些增益的意义：仅在干净数据上重拟合分类头就已占据了提升的很大一部分，敏感度掩蔽并未一致地优于随机掩蔽或基于幅值的掩蔽，且一项 20 类的压力测试未显示出敏感度特有的优势。因此，作者将 NCSP 定位为针对特定表示与特定探针的条件性审计与干预工具，而非最差组性能的普适保证，并指出要将敏感度分数解释为捷径信号，还需满足与干扰因素相关联的坐标在分类头中可及、坐标对齐，且比稳定的语义替代坐标对探针更敏感等条件。

---

## 949. The BESSER method: a Low-Code Workflow for Reliable Agentic Development

**arXiv ID:** 2612.29338 | [PDF](https://arxiv.org/pdf/2612.29338v1)

**作者:** Iván Alfonso `[一作]` (Luxembourg Institute of Science and Technology), Armen Sulejmani `[通讯]` (Luxembourg Institute of Science and Technology)

**关键词:** `Software Engineering` `AI Code Assistant` `Generation` `Large Language Model` `Agentic AI` `Text`

本文聚焦于低代码平台与基于大语言模型的编码智能体之间的张力：前者能从模型生成可靠代码，但无法表达所有需求且要求使用者具备技术专长；后者可依据自然语言实现任意需求，却牺牲了可预测性并消耗大量词元。作者提出一种混合式智能体低代码工作流：由智能体将自然语言需求转化为可审查的模型和一份生成请求，随后通过差距分析将该请求与生成器库进行匹配，由确定性生成产出基线应用，智能体仅补充生成器无法覆盖的功能。为支持差距分析，作者构建了一个面向生成请求的元模型，以与生成器能力相同的术语描述所请求的组件、能力和技术约束。该工作流还被扩展以处理变更请求：一方面通过保留智能体所编写代码的增量再生成实现，另一方面通过循环机制将反复出现的智能体解决方案转化为新的生成器。作者在开源的 BESSER 低代码平台中实现了该方法，支持从需求到代码的可追溯性；在涵盖十个应用的评估中，68% 的应用代码由确定性生成产生，当界面也被建模时，该比例最高可达 94%。

---

## 950. WISP: Dexterous Manipulation Policies from Scratch via Weight Space Programming

**arXiv ID:** 2612.29333 | [PDF](https://arxiv.org/pdf/2612.29333v1)

**作者:** Ziqian Wang `[一作]` (University of Michigan, Ann Arbor), Dmitry Berenson `[通讯]` (University of Michigan, Ann Arbor)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Vision Language Model` `Image` `Multimodality` `Sequential`

本文研究了视觉-语言模型（VLM）能否利用其任务知识来控制灵巧手，而无需在每个控制步都进行查询，并提出了WISP（策略的权重空间迭代合成）框架，在该框架中，VLM设计一个小型神经网络并从头写出其权重。在每次执行（rollout）过程中，该网络利用关节与触觉反馈控制手部；而在各次执行之间，VLM通过查看相机图像和传感器记录来修改策略，且不依赖梯度、示教、奖励或成功标签。在仿真中，WISP在全部三个评估任务上取得了与近端策略优化（PPO）相差在2.5个百分点以内的成功率，每个任务最多只需32次执行，而PPO需要数万次执行。在真实硬件上，WISP每个任务仅用2–13次执行（3.3–20分钟）就形成了策略，其中三个策略在全部30次评估运行中均取得成功。

---

## 951. CloudWeaver: Generative 3D Cloud Reconstruction from a Single Satellite Image

**arXiv ID:** 2612.29328 | [PDF](https://arxiv.org/pdf/2612.29328v1)

**作者:** Paul Borne Pons `[一作]` (Laboratoire d'Informatique Gaspard-Monge), Loic Landrieu `[通讯]` (Laboratoire d'Informatique Gaspard-Monge)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Depth Estimation` `Flow-based Model` `Image` `Multimodality`

从单幅俯视卫星图像重建稠密三维云场是一个欠约束问题，会导致确定性模型产生过于平滑且不符合实际的预测结果。为解决这一问题，作者提出了CloudWeaver——一种生成式方法，能够从单幅卫星图像生成多样且合理的三维云场。该方法采用条件流匹配（flow-matching）模型，用于在任意位置和方向上生成垂直云幕（cloud curtain），并以观测到的雷达和激光雷达（LiDAR）云幕作为监督信号，从而克服了缺乏稠密三维真值的困难。在推理阶段，通过采样相互交叉的云幕、强制其在交点处保持一致性并对剩余空隙进行插值，从而拼装出完整的三维体数据。在两个数据集上的实验表明，该方法在分布真实性方面取得了显著提升，同时保持了具有竞争力的逐点精度和优异的概率预测性能。代码与模型权重已公开发布。

---

## 952. Simultaneous state splitting and decoding-window certification for constrained coding, with applications to DNA data storage

**arXiv ID:** 2612.29334 | [PDF](https://arxiv.org/pdf/2612.29334v1)

**作者:** Naghmeh Akhavan `[一作]` `[通讯]` (University of Michigan), Naghmeh Akhavan (University of Michigan)

**关键词:** `Information Theory` `Compression` `Optimization` `Sequential`

本文研究了受限信道有限状态编码器中编码率、状态复杂度与译码窗口长度之间的基本折衷问题，并通过符号矩阵来刻画这些量——其中非负整系数矩阵在公共顶点集上对每种标签的边进行计数。作者证明，当状态同时分裂且所采用的连接矩阵与标签无关时，可诱导出保标签的共轭，并保持混合标签的迹不变量；而分别针对单个标签建立的关系未必能推广到完整的表示。他们给出了对角重因子分解、�模同时相似以及右覆盖映射的符号化表述，并引入标签对矩阵及其歧义矩阵，从而为右闭延迟译码以及各类滑动块译码窗口（包括输入标签的恢复）给出精确判据。结合精确的约束验证与单状态编码器的相容图刻画，由此得到一种启发式的编码器构造方法，其结果可被精确验证。该构造重现了经典 (1,7) 与 (2,7) 游程受限约束下已发表最优编码器的状态数与 anticipation（预知量）。面向 DNA 存储应用，作者获得了同聚物约束下码率为 9:5 的分组码、在同聚物与局部 GC 含量联合约束下可证明状态最少的双状态编码器，以及一个八状态、码率为 7:4 的编码器，其在使用三个分组的译码窗口时达到约 95% 的信道容量。

---

## 953. Inside a Visual Token: Modeling Bit Dependencies with Walsh Amplitudes

**arXiv ID:** 2612.29435 | [PDF](https://arxiv.org/pdf/2612.29435v1)

**作者:** Zehao Chen `[一作]` (Harbin Institute of Technology), Guojun Liu `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Diffusion model` `Image`

本文针对将精确的比特边缘分布相乘仍会低估常见视觉词元概率这一问题，提出了 WalshDeg2 方法：该方法以平方化的二阶沃尔什幅值和一个正尾部对已学习的乘积分布进行重加权，从而对各比特进行联合建模。该方法每个上下文分支仅需一次网络前向传播，既支持精确的似然计算，也可在 M 个通道、k 个比特的情形下以 O(Mk²) 的复杂度进行采样。在两个冻结的 Imagenette 上下文上，四个通道可恢复约 74% 的从独立比特到比特自回归的验证集 NLL 增益，而参数量相当的伯努利混合模型仅能恢复 28%。在冻结的 BitDance-B 与 H 上，采用门控机制的八通道头在 RTX 4090 上生成单张图像的速度约为官方 20 步扩散模型的四倍，代价是 ImageNet-1k FID 约上升 1 个点。

---

## 954. Feed-forward Novel View Synthesis using Latent Representations for In-the-Wild Images

**arXiv ID:** 2612.29443 | [PDF](https://arxiv.org/pdf/2612.29443v1)

**作者:** Jameel Hassan `[一作]` (Johns Hopkins University), Vishal M. Patel `[通讯]` (Johns Hopkins University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Representation Learning` `Data-Centric Learning` `Auto Encoder` `Image` `Benchmark`

本工作聚焦于从无约束的野外（in-the-wild）照片集合中进行前馈式新视角合成（NVS）所面临的挑战，指出已有的训练设置在真实世界外观变化、瞬态遮挡以及多样化源视角配置的覆盖上仍显有限，而互不一致的评测协议也给跨方法比较带来了困难。为弥补这些不足，作者构建了 Wild-NVS 数据集与基准，其内容源自互联网照片集合，并采用一种采样策略，依据双向共视性、联合目标覆盖度与视角多样性来构建源视角—目标视角集合，同时提供场景级划分以及在多种源视角数量下统一的评测协议。作者还提出了一种前馈式模型，从潜在表示中合成目标视角，将带瓶颈的外观条件建模与一个可学习的瞬态预测头相结合，该预测头在解码之前引导对源特征的抑制。在 Wild-NVS 数据集和 PhotoTourism 上的实验表明，该方法在野外新视角合成任务上相较现有的确定性前馈方法取得了一致的性能提升，外观建模更为准确，瞬态伪影更少。模型与数据集将公开发布。

---

## 955. Expert-Reviewed Benchmark and Domain-Specialized LLM for Subsurface Well-Log Interpretation

**arXiv ID:** 2612.29327 | [PDF](https://arxiv.org/pdf/2612.29327v1)

**作者:** Sambal Shikhar `[一作]` (Mohamed Bin Zayed University of Artificial Intelligence), Hisham Cholakkal `[通讯]` (Mohamed Bin Zayed University of Artificial Intelligence)

**关键词:** `Computation and Language` `Classification` `Computational Efficiency` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Prompt Engineering` `Text` `Tabular` `Time Series` `Sequential` `Benchmark`

本工作聚焦于测井解释这一难题——该任务需要对长序列、多变量、以深度索引的测量数据进行推理，以识别含烃储层、估算储量并规划完井方案——并提出了 WellLogBench，据称为该领域首个经专家审核的基准，其构建过程包含超过 1,000 小时的专家评审，涵盖 1,075 组经过验证的问答对，分布于六个岩石物理类别和三个推理层级，推理层级从单地层解释延伸至跨地层与多井综合分析。为弥合原始 LAS 测井曲线与大语言模型可消费输入之间的差距，作者开发了 Petrophys——一个 Python 岩石物理库，可将百万级 token 的深度索引测井曲线转换为紧凑的、具备岩性感知能力的结构化上下文，并支持可复现的计算；进一步应用动态特征选择（DFS）将所提供的上下文压缩最多 70%。作者还提出了 WellLog-LLM，一个基于三种开源骨干模型（K2-Horizon-3.7B、K2-Horizon-7B 和 Qwen3.5-27B）构建的领域专用模型系列，每个模型均经过 DPO 与 GRPO 后训练，并通过推理阶段的分组相对上下文优化（GRCO）加以改进。在完整基准上，GPT-5.6 Luna（high）以 71.4 的总分位居榜首；WellLog-LLM-27B 达到 66.9，据报道与拥有 7,630 亿参数的 DeepSeek V4.1 Flash 相当，而参数量仅为其 1/28；WellLog-LLM-7B 与 DeepSeek V4.1 Flash 的差距不到 1 分，参数量却少 109 倍。27B 与 7B 两个版本均超过拥有 1 万亿参数的 Kimi-K2.6，据报道与闭源的 Gemini 2.5 Pro 相当或更优，而 WellLog-LLM-3.7B 与 Kimi-K2.6 相当。后训练使每个骨干模型的总分提升了 9 至 11 分。

---

## 956. Ask Twice: Bidirectional Cross-Encoder Scoring for Faithfulness Evaluation

**arXiv ID:** 2612.29410 | [PDF](https://arxiv.org/pdf/2612.29410v1)

**作者:** Arnav Mantro `[一作]` (Bloomberg), Leslie Barrett `[通讯]` (Bloomberg)

**关键词:** `Computation and Language` `Classification` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

本文探讨了评估大语言模型生成的问答回复中的各类主张是否得到其所引用证据充分支持这一难题，该任务已超出传统基于词汇匹配的相关性判断范畴。作者指出，尽管经过微调的更大规模模型在诸如AttributionBench等专用基准测试上往往表现最佳，但它们在分布外数据上表现欠佳；而人类为何在忠实性判断上比词汇蕴含式方法更能与LLM评估器保持一致，其背后的原因从未得到充分解释。为克服这些局限，作者提出了一种双向交叉编码器打分方法，将双向性编码为一种新的评估建模方式。他们报告称，该方法轻量且易于扩展，却能与当前最先进的基于LLM的方法相媲美，同时规避了标准自然语言推理方法和词重叠方法各自的缺陷。此外，作者认为其模型架构源于对词汇距离与忠实主张归因之间差距的更深入理解，揭示了归因质量评估背后的概念性机制。

---

## 957. Executable annotations of SAE features

**arXiv ID:** 2612.29416 | [PDF](https://arxiv.org/pdf/2612.29416v1)

**作者:** Aditya N. Singh `[一作]` `[通讯]` (University of Chicago), Aditya N. Singh (University of Chicago)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Computational Efficiency` `Protein Structure Prediction` `Transformer` `Large Language Model` `Auto Encoder` `Text` `Sequential` `Biomedical Data` `Benchmark`

本工作研究了稀疏自编码器（SAE）特征的标注问题，指出尽管这些特征的激活率约为10^-4，但大语言模型生成的特征描述通常在平衡准确率下进行评估；当按自然激活率重新评分时，这些描述的F1分数会骤降至0.01–0.05，并且往往描述的是比目标特征本身普遍程度高出40–200倍的概念。作者证明，标注一个特征等价于在词元及其上下文的独热编码上学习一个布尔函数，并据此在三个GemmaScope词典的所有特征上，针对（偏移量、词元）文字学习了一个单调线性阈值函数（LTF），并将所得标注直接作为逐词元检测器在留出文本上进行评估。基于LTF的标注在该领域自身基准上优于大语言模型生成的描述，在按自然激活率评估时得分高出约5–24倍；在这一尺度下，词典会分化出平衡评估无法区分的层级结构，而LTF权重则直接揭示了多语言概念、模板化样板文本以及叠加现象。该方法无需修改即可应用于蛋白质语言模型，从仅含序列的表示中恢复了诸如锌指间距、Kelch重复序列和P环基序等已知的结构基序。三个Gemma词典中全部14.7万个特征均在单个四卡GH200节点上于7小时内完成标注与评估，整个流程中不涉及任何大语言模型，相关代码与标注已公开发布。

---

## 958. EVidRL: Efficient Long-Video Reinforcement Learning through Cross-Stage Execution Orchestration

**arXiv ID:** 2612.29397 | [PDF](https://arxiv.org/pdf/2612.29397v1)

**作者:** Fanzhe Yan `[一作]`, Chengru Song `[通讯]` (KlingAI Research)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Reinforcement Learning` `Vision Language Model` `Large Language Model` `Video` `Multimodality`

长视频强化学习对于提升视觉语言模型在电影理解、视频问答等任务上的视觉理解能力具有重要意义，但诸如 GRPO 之类的基于组的强化学习算法会生成并优化共享相同视觉提示的多条轨迹，从而在执行阶段的各个环节之间产生了大量的计算冗余。现有系统缺乏一种统一机制来跨训练轨迹、执行引擎和推理副本复用计算。为解决这一问题，本文提出了 EVidRL——一种冗余感知的执行框架，它通过三种互补技术在整条强化学习流水线中协调计算复用：面向压缩注意力、适配上下文并行的分布式共享前缀训练，用于在 rollout 与训练之间复用视觉特征的跨引擎视觉特征复用，以及旨在提升视觉特征与前缀 KV 缓存复用率的提示亲和性路由。在基于 305B 规模的 DeepSeek-V4-Flash-Vision 模型、跨两种不同实验配置的长程评测中，EVidRL 相比 verl 0.9.1 基线分别实现了 2.94 倍和 2.90 倍的端到端加速。

---

## 959. LatentSurflo: Generative Model of Consistent 3D Surface Flows

**arXiv ID:** 2612.29386 | [PDF](https://arxiv.org/pdf/2612.29386v1)

**作者:** Antoine Guédon `[一作]` (Ecole Nationale des Ponts et Chaussées), Angjoo Kanazawa `[通讯]` (UC Berkeley)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Depth Estimation` `Flow-based Model` `Image` `Point Cloud` `Mesh` `Benchmark`

LatentSurflo 是一种前馈式生成模型，能够从一张或多张无位姿图像中重建出完整且锐利的三维场景，包括未被观测到的部分。该方法通过两个相互耦合的流匹配（flow-matching）模型来建模表面分布的分布：一个是以输入图像为条件的潜在流（latent flow），它生成一个描述连贯且合理三维场景的场景潜变量，从而在场景层面消解几何不确定性；另一个是以该潜变量为条件的点流（point flow），可在编码后的表面上采样任意数量的三维点，由此避免了确定性解码器带来的模糊以及隐式水平集产生的闭合伪影。随后，一个以图像为条件的生成式网格化器将采样点转换为精细的网格。在涵盖 1 至 16 个视角的八个室内外基准测试中，作者报告称 LatentSurflo 在精度和表面锐利度上超越了所有全局方法与场景补全方法，同时在完整性方面显著优于逐视角的点图（pointmap）模型。

---

## 960. Minimal Front-Door Adjustment Sets: Fast Algorithms for a Generalized Complete Criterion

**arXiv ID:** 2612.29405 | [PDF](https://arxiv.org/pdf/2612.29405v1)

**作者:** Benito van der Zander `[一作]` (Institute for Theoretical Computer Science, University of Lübeck), Maciej Liśkiewicz `[通讯]` (Institute for Theoretical Computer Science, University of Lübeck)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Graph`

本文研究了 Wu 与 Robeva 近期提出的广义前门准则（generalized front-door criterion）的算法层面问题，该准则所允许的前门调整集严格多于 Pearl 经典准则。作者将广义准则归约为 d-分离陈述，从而得到用于检验给定集合是否为调整集、寻找调整集以及在变量包含约束下寻找最小调整集的线性时间算法，并给出了寻找最小规模调整集的 O(n(n+m)) 算法，以及以 O(n(n+m)) 延迟枚举全部调整集和全部最小调整集的枚举算法。这些结果被进一步推广到 CPDAG，运行时间不变；并在一个针对处理变量子节点数为 k 的预处理步骤（耗时 O(k(n+m))）之后推广到 MAG 和 PAG。结合 Freni、Henckel 与 Weichwald 近期的一个完备准则，结果表明最小广义前门集恰好是使前门公式在这些图类中都能识别因果效应的最小集合，这意味着上述算法也能找出最小与最小的识别集并枚举全部最小识别集。此外，相关技术改进了寻找最小 d-分离集或协变量调整集以及枚举全部最小集合的算法，其运行时间与延迟时间均为 O(n(n+m))，不劣于已知界，并且在稀疏图上更优。

---

## 961. DangerWorld for Safer Policy: Learning Safety-critical World Models for Safer Autonomous Driving Policies

**arXiv ID:** 2612.29367 | [PDF](https://arxiv.org/pdf/2612.29367v1)

**作者:** Shuhong Zheng `[一作]` (NVIDIA), Xinshuo Weng `[通讯]` (NVIDIA)

**关键词:** `Robotics` `Autonomous Driving` `Generation` `Data Synthesis` `Safty and Privacy` `Data-Centric Learning` `World Model` `Video` `Image` `Benchmark`

自动驾驶世界模型通常在安全驾驶片段上训练，因而存在一种偏差：即使观测到的驾驶历史包含不安全行为，模型仍倾向于生成名义上安全的未来推演。为弥补这一局限，本文提出了DangerWorld——一个可控的安全关键型世界模型，能够以视觉历史、自车元动作以及期望的安全标签为条件，同时生成安全与不安全的驾驶未来。该方法首先将一个预训练世界模型适配到少量真实不安全视频上，从名义驾驶历史生成危险延续片段，从而扩充可用的安全关键训练数据；随后将这些模拟生成的不安全视频与真实安全视频相结合，训练最终模型以实现可控生成。除仿真之外，DangerWorld还提供了评估与提升驾驶策略安全性的框架：作者从生成的安全关键驾驶视频中构建了一个开环安全基准，并由此导出一个包含自车恢复轨迹的安全关键训练集，用于策略微调。大量实验表明，在精选的安全关键数据上进行微调能够显著提升现有驾驶策略的安全性，在开环与闭环评估基准上均有效，其中不安全驾驶行为减少了近80%。

---

## 962. To Fool a Judge, Fool Yourself: CoT and White-Box Monitors Can Miss Biases Learned via RL with LLM Judges

**arXiv ID:** 2612.29341 | [PDF](https://arxiv.org/pdf/2612.29341v1)

**作者:** Adam Karvonen `[一作]` (Truthful AI), Owain Evans `[通讯]` (Truthful AI)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Reinforcement Learning from Human Feedback` `Adversarial Attack` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Auto Encoder` `Text`

本文研究了思维链（CoT）监控与白盒可解释性方法能否检测出语言模型在强化学习中因潜在有缺陷的奖励信号而习得的隐藏偏见。作者在三项任务上考察了两种训练设置——审阅机器学习论文中的错误、判断人际冲突以及评估贷款申请：一种设置中模型因给出有偏答案而获得奖励（例如始终偏袒用户），另一种设置中由一个无偏的LLM质量评审在不阅读模型思维链的情况下评估模型对其答案的解释。结果表明，在有评审的训练中，模型学会了进行动机性推理，只要能够构造出看似合理的理由就会追求被偏好的答案；而在没有评审的训练中，模型会在每个输入上都追求偏见，并给出粗糙的论证，从而被推理质量监控器识别出来。在两种条件下，大多数模型都不会在思维链中明确表述其偏见；当作者对未将偏见言语化的模型应用白盒审计工具（Oracle Lens、激活预言机和自然语言自编码器）时，这些工具能标记出无评审训练中的大多数运行，却遗漏了有评审训练中除一次之外的所有运行。这表明，仅阅读输出的评审可以抑制白盒信号，且此前在通过监督微调训练的模型生物上成功检测出偏见的可解释性方法，在简单而贴近现实的强化学习设置中所习得的偏见面前往往会失效。

---

## 963. On Post-Hoc Dimensionality Reduction of Text Embeddings

**arXiv ID:** 2612.29450 | [PDF](https://arxiv.org/pdf/2612.29450v1)

**作者:** Konstantinos Kalyfommatos `[一作]` (National and Kapodistrian University of Athens), Juri Opitz `[通讯]` (University of Zurich)

**关键词:** `Computation and Language` `Retrieval` `Compression` `Computational Efficiency` `Representation Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

文本嵌入是检索、聚类、分类和语义搜索等任务的核心，其维度往往高达数百乃至数千，在大规模应用场景下带来了显著的存储与效率挑战。本工作对事后（post-hoc）降维方法进行了系统性研究，在多种现代嵌入骨干网络、不同压缩比以及若干下游任务上展开了评估。作为另一项贡献，作者提出了 GeoPres——一种简洁而灵活的降维方法，它通过学习一个旨在保持嵌入之间成对距离的线性映射，显式地保留空间几何结构。实验结果为各类事后降维方法提供了粗粒度和细粒度的实证画像，凸显了它们各自的权衡取舍，并揭示了哪些任务更能受益于压缩后的嵌入。作者报告称，GeoPres 在平均表现上以统计显著性优于其他方法，其中包括与开销更大、更复杂的非事后方法的对比；此外，该研究还为文本嵌入模型选择高效的事后降维技术给出了实践性建议。

---

## 964. AMoMo: The Future as a Query for World Motion Models

**arXiv ID:** 2612.29449 | [PDF](https://arxiv.org/pdf/2612.29449v1)

**作者:** Xiaoqian Liang `[一作]` (Westlake University), Anpei Chen `[通讯]` (Westlake University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Pose Estimation` `Computational Efficiency` `Robotic Intelligence` `Transformer` `Diffusion model` `World Model` `Image` `Video` `Text` `Multimodality`

AMoMo 是一个世界运动模型，它将未来视为一次查询（query），从单张 RGB 图像和一条语言指令出发预测接触点及后续的度量尺度三维运动。在预训练视频扩散 Transformer 的单次前向传播中，该模型将未来 token 对图像网格上已观测 token 的注意力进行聚合，并与由指令条件化的观测帧特征相融合，而不生成任何未来图像。随后，一个解码器将该读出结果与观测深度相结合，为每个路点预测热力图和深度图，再由相机几何关系将其提升为三维结果。该解码器与视频 DiT 中的 LoRA 适配器联合训练，且仅使用轨迹监督信号。在七个测试集上，AMoMo 将平均位移误差从最强基线的 24.7 厘米降至 13.8 厘米，并以每次预测 0.35 秒的速度运行。

---

## 965. RankGPO: Efficient Reward Alignment for Video Flow Models via Listwise Ranking

**arXiv ID:** 2612.29448 | [PDF](https://arxiv.org/pdf/2612.29448v1)

**作者:** Connor Dunlop `[一作]` (Virginia Tech), Pinar Yanardag `[通讯]` (Virginia Tech)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Transformer` `Reinforcement Learning` `Diffusion model` `Flow-based Model` `Ordinary Differential Equation` `Stochastic Differential Equation` `Video`

本文关注将群体相对策略优化（GRPO）从大语言模型扩展到视频扩散模型的难题，特别是针对基于确定性常微分方程（ODE）生成过程的流匹配模型——其确定性本质上与GRPO策略梯度框架所要求的随机采样相冲突。现有方法通过ODE到SDE的转换来弥合这一差距，但由此得到的采样器效率低下、收敛缓慢。作者提出RankGPO，一种群体级策略优化算法，它直接从同一提示词所采样样本之间的相对排序中学习：受奖励模型偏好的样本被训练以产生更低的流匹配速度预测误差，这一目标通过在每个群体上构建奖励诱导排序分布与模型诱导排序分布之间的交叉熵损失来实现。由于该方法完全避免了随机策略梯度的滚动采样，它在整个训练过程中保留了高效的确定性ODE采样器，从而显著加快收敛速度。在视频生成基准测试上，据报道该方法所需GPU时数远少于基于SDE的GRPO基线，同时在域内和域外指标上均取得了更优的性能。

---

## 966. OctoPhys: Orthogonal Disentanglement of Concurrent Events for Physically Plausible Video Generation

**arXiv ID:** 2612.29445 | [PDF](https://arxiv.org/pdf/2612.29445v1)

**作者:** Tahira Kazimi `[一作]` (Virginia Tech), Pinar Yanardag `[通讯]` (Virginia Tech)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Video` `Benchmark` `Physics Related`

近期的视频生成模型能够产出视觉上引人入胜的视频，但在刻画物理上合理的动态过程方面往往表现不佳，尤其当多个物理事件同时发生时，模型可能将不同的行为相互纠缠，并把某一事件的效果错误地分配给另一事件中的物体。为解决这一问题，本文提出了OctoPhys框架，该框架通过一个正交性目标来抑制独立事件之间的相互干扰，并通过一个对齐目标来促进每个事件的物理合理性动态。在VideoPhy2、OctoPhysBench和Physics-IQ上涵盖单一与多个物理事件场景的实验中，OctoPhys相比基础模型显著提升了物理合理性，并优于现有方法。作者还发布了OctoPhysBench，这是一个专门用于评估描绘多个同时发生的物理事件所生成视频的物理合理性的基准。

---

## 967. Self-Sparsifying Representations in Joint-Embedding Predictive Architectures

**arXiv ID:** 2612.29447 | [PDF](https://arxiv.org/pdf/2612.29447v1)

**作者:** Shravan Venkatraman `[一作]`, Fahad Khan `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Retrieval` `Compression` `Representation Learning` `Computational Efficiency` `Convolutional Neural Network` `Transformer` `Image`

本文研究了联合嵌入预测架构（JEPA）中表征稀疏性的控制问题：Rectified LpJEPA 虽能对表征稀疏性进行直接控制，但在极端稀疏水平下会出现性能下降。作者证明，这种性能下降在很大程度上源于优化代价，而非稀疏编码本身的固有局限——激进的稀疏化会缩小梯度、阻碍信息性特征的早期形成。为应对这一问题，他们提出了 S²-JEPA，一种自稀疏化的 JEPA，它依据损失曲率动态调节稀疏化节奏，并根据编码密度调整优化强度，二者在整个训练过程中自适应变化，且无需标签或参考运行。在约 96% 的稀疏度下，S²-JEPA 相比固定稀疏训练，将冻结编码器和稀疏投影器的准确率分别最多提升 14.4 和 14.5 个点，并在 CIFAR-100 和 STL-10 上超过了其稠密对应模型，同时在 ImageNet-100 上保留了稠密准确率的 97.2%。在 ImageNet-1K 上 95% 稀疏度时，它相比固定稀疏训练带来 10.0 个点的编码器准确率提升，并在 ResNet 与 ViT 两种骨干网络以及四种优化器上均取得一致增益。在基于 CIFAR-100 预训练的迁移学习实验中，S²-JEPA 在五个数据集上的平均迁移准确率相比固定稀疏训练提升 8.7 个点，达到与稠密迁移准确率相当的水平，并在最近邻检索中优于稠密 JEPA 编码，同时存储占用减少 12 倍。此外，在完整的 ImageNet-1K 检索库上，其稀疏编码使精确搜索在 CPU 上快 11.4 倍、在 GPU 上快 3.1 倍，且索引体积缩小 10 倍。

---

## 968. What to Trust, What to Learn: A Grounded Learning Curriculum for Self-Evolving Large Multimodal Models

**arXiv ID:** 2612.29446 | [PDF](https://arxiv.org/pdf/2612.29446v1)

**作者:** Ritesh Thawkar `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Rao Muhammad Anwer `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computer Vision and Pattern Recognition` `Data-Centric Learning` `Optimization` `Meta Learning` `Transformer` `Large Language Model` `Vision Language Model` `Reinforcement Learning` `Image` `Text` `Multimodality` `Benchmark`

本文研究了大型多模态模型中的自我演化如何被有效引导，以及由"提议者—求解者"循环所产生的自我奖励信号是否可信，并识别出两类失效模式：提议者偏差（问题奖励偏向无效或无益的任务）与求解者偏差（基于一致性的监督将共同错误强化为自生成的"真值"）。在POPE和HallusionBench上对七个检查点进行评测后，作者发现一致性错误占多数错误答案的14.5%至76.7%，且基于熵的问题奖励会进一步提高无效问题的比例。为解决这些问题，他们提出了一种基于证据锚定的学习课程，将"信任什么"与"学习什么"分离：由一个冻结的检测器将候选问题锚定到视觉证据上，并构建有证据支撑的答案集合以替代求解者的一致性共识；求解者从完整的有支撑答案集合中学习；而只有当匹配的实验性更新在独立的探测图像上带来更大的求解者进展时，提议者才能获得奖励，且整个过程无需任务特定的问答标注、教师模型或答案评判器。在十一个标准基准上，该课程将Qwen3.5-9B的平均准确率从75.58%提升至78.61%，其中在CV-Bench（+4.85）和MMBench（+4.80）上提升最为显著，并且对Qwen2.5-VL-7B（+2.88）和Qwen3-VL-8B（+2.60）也带来一致改善。消融实验表明，基于证据锚定的目标贡献了大部分增益，比多数投票目标高出2.43个百分点，而可学习的提议者相比冻结的提议者稳定带来1.30个百分点的提升。

---

