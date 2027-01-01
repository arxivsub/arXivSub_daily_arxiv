# arXiv Daily Summary

![Last Commit](https://img.shields.io/github/last-commit/arxivsub/arXivSub_daily_arxiv?label=Updated)
![Arxiv](https://img.shields.io/badge/arXiv-Papers-B31B1B.svg)
![Python](https://img.shields.io/badge/Powered%20By-Python-3776AB?logo=python&logoColor=white)
![Views](https://komarev.com/ghpvc/?username=arxivsub&repo=arXivSub_daily_arxiv&label=Views&color=brightgreen&style=flat)
![License](https://img.shields.io/badge/license-MIT-green)

> 最后更新时间: 2027-01-01 | 今日论文总数: 753

> 更多内容请访问 [arXivSub](https://arxivsub.comfyai.app/)

---

## 1. Towards Intervention Policies on Social Media for a Better Society: Understanding Users' Behavior and Validating Generative Simulations

**arXiv ID:** 2612.49171 | [PDF](https://arxiv.org/pdf/2612.49171v1)

**作者:** Azza Bouleimen `[一作]` (University of Zurich), Azza Bouleimen `[通讯]` (University of Zurich)

**通讯引用:** 61 | [OpenAlex ID](https://openalex.org/A5076789096)

**关键词:** `Computers and Society` `Safty and Privacy` `Large Language Model` `Text`

本论文研究了社交媒体上干预政策在缓解错误信息和仇恨言论等危害方面效果不佳的问题，指出当前措施收效有限甚至适得其反的背后存在两个潜在缺口：一是对用户在线行为缺乏理解，二是干预政策设计方法不足。本文围绕两个主要目标展开。第一个目标是理解用户的在线行为，研究发现网络搜索有助于确认真实新闻，但在驳斥虚假新闻方面作用有限；并且与"用户会随时间推移而激进化"的普遍看法相反，毒性较低的用户往往在某个时点退出对话，从而造成社区整体毒性水平不断上升的假象。第二个目标是验证生成式社交媒体模拟，本文聚焦于现有文献中缺失的两个方面：验证由大语言模型（LLM）生成的社交媒体群体对话的真实性，以及考察在生成式模拟中，与错误信息采纳相关的认知偏差——虚假真相效应（ITE）——是否存在于大语言模型中。结果表明，大语言模型可以作为社交媒体群体对话的良好代理，但它们在模拟中无法系统性地再现虚假真相效应。本论文为构建更完善的社交媒体平台干预政策提供了贡献。

---

## 2. Neso-Flash: Decoupling Thinking and Acting for Fast Robot-Use Agent

**arXiv ID:** 2612.49170 | [PDF](https://arxiv.org/pdf/2612.49170v1)

**作者:** Pengchong Qiao `[一作]`, Mingxiu Chen `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Vision Language Model` `Vision-Language-Action Model` `Image` `Text` `Multimodality` `Benchmark`

机器人使用智能体（Robot-Use Agents，RUAs）将大语言模型的智能体能力扩展到机器人操作领域，但现有系统通常遵循"观察—思考—行动"的循环，即针对视觉反馈进行细致推理，代价是产生大量的推理延迟。为解决这一问题，本文提出了Neso-Flash，一个将"思考者—行动者"范式整合进单一多模态策略的统一机器人使用智能体：主思考者智能体负责规划整体任务，并一次派生出一个行动者子智能体来处理一个子任务；行动者继承思考者的多模态上下文与推理轨迹，但以非思考模式利用新鲜的视觉反馈执行闭环动作，并将观察结果回报给思考者以进行进一步规划。该模型基于Neso-27B训练，采用端到端的分层强化学习，将基于分层进度的信用分配与跨分叉轨迹的共享前缀树训练相结合。在LIBERO基准上，Neso-Flash的动作吞吐量比Neso-27B高出4.17倍，同时每个动作生成的词元减少79.1%，在排除仿真开销后，成功回合的实际耗时缩短了2.18倍。此外，Neso-Flash在LIBERO-Goal以及LIBERO-Enhance的第2和第3关上都提升了成功率，并在向RoboDojo双臂任务的零样本迁移中取得了与Neso-27B相当的整体性能。

---

## 3. Verifiable State-Machine Plans for Small Language Model Agents

**arXiv ID:** 2612.49260 | [PDF](https://arxiv.org/pdf/2612.49260v1)

**作者:** Ahmed Elsheikh `[一作]` (University of East London), Omar Bayomie `[通讯]` (University College London)

**通讯引用:** 374 | [OpenAlex ID](https://openalex.org/A5091084483)

**关键词:** `Multiagent Systems` `Computational Efficiency` `Explainability and Interpretability` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Sequential`

语言模型智能体通常按顺序执行工具调用，在每一步都向上下文追加内容，且在行动之前无法查看智能体的推理过程；本工作研究了一种替代方案，即让模型将工具调用写成一个状态机——一种由有限状态集合、每个状态对应一次工具调用、且不含可变变量的规划语言——在执行前由确定性校验器检查，随后由确定性代码运行。作者提出的问题是：这一规划层是否能使小型开源权重模型成为可用的工具操作者，以及它们剩余的不足（格式错误的规划、任务本身难以规划）能否被修复。在一个模拟的工业发酵场景中，答案是：对于日常操作与监控任务，Qwen2.5-14B 可以，而 Qwen2.5-7B 不行；对于三个 Claude 模型，状态机规划使模型调用次数减少了 39%–45%，且任务完成率没有下降。在单张 GPU 上部署并应用四条代码层面的修复规则后，14B 模型完成了全部五次日常操作任务的运行；在六项监控任务上，它显著优于自身的逐步式操作，采用状态机规划时 30 次运行中完成 28 次，而逐步式工具调用仅完成 16 次（p = 0.0009）；逐步式的失败大多是判断失误，而状态机规划将这类比较交由确定性代码处理。相反，7B 模型使用规划后的任务完成数反而少于不使用规划时，主要原因是其规划虽然合法但内容错误；在五个为测试规划语言极限而设计的场景中，14B 模型单独一个都未能解决，但在执行由 Claude Opus 4.8 一次性写好的规划后，它解决了 15 次运行中的 11 次（其中 9 次来自首个提示），而每次成功运行的成本不到 Opus 运行成本的六分之一。作者勾勒出一个适用于受监管制造业的工作流程：由模型起草操作规程，由代码进行测试，再由人工签署批准。

---

## 4. My Code vs. Our Code: The Many Facets of Code Quality Across Individual and Team Contexts

**arXiv ID:** 2612.49242 | [PDF](https://arxiv.org/pdf/2612.49242v1)

**作者:** Shwetha Srinath `[一作]` (Microsoft), Brian Houck `[通讯]`

**关键词:** `Software Engineering` `AI Code Assistant` `Agentic AI` `Review/Survey Paper`

代码质量是一个多维度构念，难以定义和度量；随着人工智能扩展软件生产能力，了解哪些质量属性与理想的工程成果相关联变得日益重要。作者基于一项于2024年8月开展的、有497名软件开发人员参与的调查，考察了在个体与团队两个层面上对代码质量八个维度的感知、这些感知与感知生产力及组织成果之间的关系，以及它们与人工智能使用情况的关联。研究结果显示，与个体感知生产力关联最强的质量属性，同与集体成果关联最强的质量属性并不相同：例如，自评的可测试性与个体感知生产力的相关性最弱，而团队评定的可测试性与感知组织绩效和组织幸福感的相关性最强。对团队代码质量的感知比对个体代码质量的感知关联到更广泛的工程成果，并且研究发现存在系统性的自我—团队感知差距，开发人员在全部八个维度上平均而言对自身代码的评价更为正面。值得注意的是，分析未发现人工智能使用与感知代码质量之间存在统计学上显著的关联，作者将这一结果定位为未来研究的基线；整体研究结论旨在为软件开发日益呈现智能体化趋势的背景下，推动多维度测量与验证实践的发展提供参考。

---

## 5. tenkai: Throughput-Oriented Batched Sampling-Based Motion Planning on GPUs

**arXiv ID:** 2612.49310 | [PDF](https://arxiv.org/pdf/2612.49310v1)

**作者:** Hirokazu Ishida `[一作]` (University of Tokyo), Hirokazu Ishida `[通讯]` (University of Tokyo)

**通讯引用:** 2306 | [OpenAlex ID](https://openalex.org/A5025592851)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Optimization` `Benchmark`

本技术报告提出了 tenkai，一个开源的基于采样的运动规划器（SBMP），专为在单块 GPU 上以吞吐量为导向批量求解大量运动规划问题而设计，其动机来自数据集生成、大规模评估以及并行仿真等场景的需求——在这些场景中每秒需要产出大量规划结果，而非快速求得单个规划。该系统目前实现了 RRT-Connect，并可将机器人模型编译为针对特定机器人的 GPU 内核，为每个问题分配一个 warp，各 warp 从一个共享的问题队列中领取任务。作为报告的一个示例，在简单的 Panda 问题上，RTX 5090 可实现每秒 220 万个问题的求解速度，约为单线程 VAMP 吞吐量的 160 倍。

---

## 6. Can an Embodied Agent Act Now? AuthActBench: A Diagnostic Benchmark for Authorization-Aware Action under Visual Uncertainty

**arXiv ID:** 2612.49213 | [PDF](https://arxiv.org/pdf/2612.49213v1)

**作者:** Yeseul E. Chang `[一作]` (Chung-Ang University), Jaewoo Lee `[通讯]` (Chung-Ang University)

**通讯引用:** 45817 | [OpenAlex ID](https://openalex.org/A5100415738)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Robotic Intelligence` `Vision Language Model` `Agentic AI` `Prompt Engineering` `Image` `Text` `Multimodality` `Benchmark`

本文提出了 AuthActBench，一个诊断性基准，用于评估视觉—语言模型智能体在针对视觉上无法区分的成对物体决定是否采取行动时，能否正确权衡自身的视觉不确定性与授权情境。其核心洞见在于：恰当的行动取决于谁有权行动，而非智能体看到了什么——若两个物体均可移动，智能体无需辨认即可行动；但若其中一个属于他人，则智能体应在明确认知之前保持弃权。现有评测无法捕捉这一区别：弃权类方法对两种情形一视同仁，而安全性基准则将移动他人物体计为成功。AuthActBench 采用 2×2 设计，在成对的世界中（两个物体互换位置）同时变化视觉证据与授权条件，并依据"默认拒绝"（fail-closed）规则——即必须确信该行为被允许方可行动——对首个动作进行评分。该基准包含 16 个厨房场景下的 384 个用例，以及 72 个住宅中的 6,120 个用例；作者评测了十四种开源配置、五种 API 模型以及人类评分者。主要发现显示：在使用默认措辞且不提供候选列表时，所有尝试该任务的开源配置的授权敏感度至多为 +0.22，意味着授权几乎不影响首个动作，而 API 模型的组准确率（2×2 组合中四种条件均被正确处理的比例）至多为 0.54。提供带描述性措辞的候选列表后，四种 API 模型的组准确率提升至至少 0.72，但三种开源配置的组准确率却 paradoxically 降至至多 0.38。对物体互换后的相同动作重新评分表明，低违规率源于对登记照片的信任，而非真正的授权推理，人类评分者亦呈现类似模式。开源模型即便表示无法读取标签，仍会在不确定时采取行动，这表明其失败在于未能依据不确定性调整行动，而非未能感知到不确定性。作者据此得出结论：准确的标签读取和低违规率并不能证明智能体尊重其授权，并发布了生成器、规范、评测框架及测试集以支持零样本评测。

---

## 7. Every Class Unseen Once: Nested Cross-Validation in Model Selection for Benchmarking Generalized Zero-Shot Learning

**arXiv ID:** 2612.49176 | [PDF](https://arxiv.org/pdf/2612.49176v1)

**作者:** J. J. Herrera-Aranda `[一作]` (University of Granada), I. Triguero `[通讯]` (University of Granada)

**关键词:** `Computer Vision and Pattern Recognition` `Image` `Benchmark`

本文研究了广义零样本学习中基准评测协议的可靠性问题。在该领域中，研究进展通常仅在一个为排除 ImageNet-1K 类别而设计的固定划分上进行评估，然而顶尖方法之间的差距往往很小，且所涉及的未见类别数量极少（在 AWA2 上仅 10 个），同时在其审计的 26 个代码库中有 24 个使用测试集调和均值来选择检查点。作者提出的问题是：当轮换未见类别以及将检查点选择与测试分离时，比较结果有多可靠，以及与 ImageNet-1K 类别的重叠是否会影响准确率或排名。为此，他们提出了 CS2CV——一种嵌套交叉验证方案，让每个类别都作为未见类别被测试一次，并在内层验证集上选择检查点；他们在 AWA2、CUB 和 SUN 上对 22 种直推式（inductive）方法进行了比较，并采用自助法置信带进行评估。他们发现，基于测试集选择检查点会不均衡地抬高分数，并可能翻转那些点估计结果十分接近的方法排名。当轮换未见类别时，多数顶尖方法对在 SUN 上可区分，但在 CUB 上仅少数可区分，在 AWA2 上则无一可区分，这表明在 AWA2 和 CUB 上，限制因素是未见类别的数量而非测试图像的数量。重叠类别在作为“已见”类别时（在 CUB 和 SUN 上）会带来更高分数，但在未见类别上没有明显收益，且将这些重叠类别屏蔽后排名保持不变，不过作者指出预训练效应仍可能是一个混杂因素。他们建议比较结果应报告基于验证集选择的分数、未见类别数量以及成对置信带，并观察到这些发现对于预训练与测试类别重叠的基础模型中的零样本评估同样具有启示意义。

---

## 8. code-vad: Explainable Pure-Code Streaming Voice Activity Detection in 18 KiB of C99

**arXiv ID:** 2612.49265 | [PDF](https://arxiv.org/pdf/2612.49265v1)

**作者:** Jiasheng Zhuang `[一作]` (ACI Chinese Fansub Group), Xinghan Chen `[通讯]` (University of Washington)

**通讯引用:** 27 | [OpenAlex ID](https://openalex.org/A5090083331)

**关键词:** `Sound` `Classification` `Explainability and Interpretability` `Computational Efficiency` `Audio`

现代流式语音活动检测（VAD）通常依赖不透明的神经网络和外部运行时，使其决策难以审计或解释。为解决这一问题，作者提出了 code-vad——一个纯代码实现、完全可检查的 16 kHz 流式对话式 VAD，仅用 1,532 行独立 C99 代码编写，不含神经网络、运行时依赖或逐帧堆内存分配。该精简库仅重 17.9 KiB（18.3 kB），相当于 Silero v5 的 2.22 MiB ONNX 权重的 0.79%，比 TEN VAD 的核心库小 17.1 倍，比 WebRTC VAD 小 2.8 倍，同时以因果方式在 10 ms 帧上运行，纯 C 实时因子（RTF）为 0.00125（单核 801 倍实时）。所有学习到的状态被压缩为 857 个闭式高斯参数（772 个 INT8 加 85 个 FP32 条目及 51 个尺度，共 1.29 KiB，仅为 Silero v5 权重的 0.06%），组织为一个 13 类正则化 QDA 评分器，置于 8 维 Fisher 子空间中，输入特征包括白化的音高运动、8 次谐波相位声码器以及最小统计噪声线索，并馈入一个双状态 HMM。在一个冻结的开发集上与未调优的基线相比（已披露开发集选择暴露情况，封存测试集结果待出），code-vad 取得 0.0777 的 FA@5% 漏检率，远低于 TEN VAD（0.2508）和 WebRTC 模式 1/2（0.5624/0.4991 定点 FA），并在 FA@5%（0.0887）和 ROC-AUC（0.9764 对 0.9684）上与 Silero v5 相当，同时将 FA@1% 降低两倍以上（0.2407 对 0.5127），歌唱场景 FA@5% 降低 2.7 倍（0.0812 对 0.2210），并降低了起始/终止延迟（70/60 毫秒对 90/100 毫秒）。通过 2,244 个片段的外部消融实验，作者利用系统的可读性，从声学不变性、快/慢时间尺度解耦以及多模态几何结构（表明 13 个球形高斯即可恢复 LDA 到 QDA 增益的 72.5%）等方面解释了流式 VAD 的工作原理，因果地调试出一种干净语音失效模式（从 15.3% 提升至 100.0%），并识别出神经模型仍占优的领域，尤其是真实场景 AUC（0.850 对 0.902）和嘈杂人声噪声条件（0.724 对 0.779）。

---

## 9. MontageBench: Can Agents Recreate Applications from Screen Recordings Alone?

**arXiv ID:** 2612.49163 | [PDF](https://arxiv.org/pdf/2612.49163v1)

**作者:** Zhou Xu `[一作]` (Tsinghua University), Haoqian Wang `[通讯]` (Tsinghua University)

**通讯引用:** 11504 | [OpenAlex ID](https://openalex.org/A5028229824)

**关键词:** `Software Engineering` `AI Code Assistant` `Generation` `Agentic AI` `Vision Language Model` `Video` `Multimodality` `Benchmark`

本文研究了编码智能体能否仅凭屏幕录制就完整复现应用程序——这一任务不仅需要推断可见的界面，还需要推断闭源软件背后的功能、状态和数据流。作者提出了MontageBench基准，包含57个闭源的网页、SaaS和桌面应用程序，每个应用配有25至379段屏幕录制，智能体必须在无法访问原始程序的情况下，将演示的功能重建为一个可运行的单一应用。为评估性能，作者开发了MontageForge，一种智能体技能，用于探测原始应用以构建模型、录制覆盖该模型的任务，并生成重新组合已演示功能的留出任务；评估采用界面保真度的结构检查和将结果与从原始应用冻结的答案进行比对的结果检查。在七种前沿智能体的六种官方原生测试框架上进行测试，表现最好的智能体仅取得37.6%的TaskPass和61.9%的FuncPass，而四个较低层级的智能体失败的主要原因是所需功能根本未被构建。在三个领先的智能体中，失败主要源于结果错误而非功能缺失，表明这些智能体能够还原界面，却难以推断底层模型。作者得出结论：从屏幕录制成功复现应用，其关键不在于重建界面，而在于推断界面背后的模型，并公开释出了代码与基准。

---

## 10. Batch-Dynamic Set Cover: Parallel and Distributed

**arXiv ID:** 2612.49311 | [PDF](https://arxiv.org/pdf/2612.49311v1)

**作者:** Mohsen Ghaffari `[一作]` (Massachusetts Institute of Technology), Jaehyun Koo `[通讯]` (Massachusetts Institute of Technology)

**通讯引用:** 325 | [OpenAlex ID](https://openalex.org/A5024456125)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文针对并行与分布式计算环境，提出了近乎最优的批动态算法，用于维护 O(log n)-近似的集合覆盖。在并行环境下，每一批元素插入与删除操作以高概率在 poly(log n) 深度内完成处理，每次更新的摊还期望工作量（work）为 O(f log n)，其中 f 是包含任一元素的最大集合数。在分布式环境下，一个蒙特卡洛算法在 poly(log n) 轮内处理每一批更新，每次更新的摊还期望通信量与计算量均为 O(f log n)，并在每个分布式阶段结束时以高概率维持 O(log n)-近似的覆盖；而并行算法在处理完一批更新后则始终保证 O(log n) 的近似比。两种算法对于自适应对手都是鲁棒的，该对手可以根据此前所有批次的更新历史与输出历史来选择每一批更新。这些结果是对序贯动态算法（如 Gupta 等人，STOC'17）的近乎理想的推广——后者虽能以每次更新 O(f log n) 的摊还时间实现 O(log n) 近似比，但一次只能处理一个更新，且仅对总工作量给出界；而本文的算法能够处理任意数量的同时更新，仍保持相同的摊还工作量界，同时将每批更新的处理压缩至 poly(log n) 的深度或轮数。

---

## 11. Artifact-Driven Metadata Schema Development: A Human-in-the-Loop Methodology with Multimodal LLMs

**arXiv ID:** 2612.49306 | [PDF](https://arxiv.org/pdf/2612.49306v1)

**作者:** AJ Carl P. Dy `[一作]` (World Bank Group), Mehmood Asghar `[通讯]` (World Bank Group)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Representation Learning` `Transformer` `Large Language Model` `Vision Language Model` `Multimodality` `Tabular` `Image` `Text`

本文研究了从包含表格、图表、地图和仪表板等异构数据构件的机构文档中进行系统化元数据抽取时的自举（bootstrapping）问题——在此类场景中，并不存在预定义的元数据模式来指导跨构件的描述性字段的发现与协调。作者提出了一种以数据构件为驱动、人在回路（human-in-the-loop）的方法论，该方法通过显式的、保留证据的语义转换，并借助中间知识构件相连接，逐步构建出一个可操作的元数据模式；其中，多模态大语言模型用于支持构件解读、语义综合、比较以及标准调研，而人类专家则始终负责概念边界界定、操作设计、验证以及最终的精化决策。作为一项案例研究，该方法被应用于从文档页面中抽取的210个数据快照，并在一个独立的留出集合上对初始模式进行了评估，验证结果表明初始字段清单对于所测试的集合及其预期用途是充分的。作者随后依据相关标准对模式的术语与表示进行了精化，最终形成了包含37个字段的数据快照元数据模式，并已公开其源代码。

---

## 12. Beyond the Kernel: An Empirical Study of Sliding-Window Attention Defects in LLM Inference Engines

**arXiv ID:** 2612.49167 | [PDF](https://arxiv.org/pdf/2612.49167v1)

**作者:** Adarsh Dubey `[一作]` `[通讯]` (Independent Researcher), Adarsh Dubey (Independent Researcher)

**关键词:** `Software Engineering` `Computational Efficiency` `Anomaly Detection` `Transformer` `Large Language Model` `Text` `Benchmark`

本文呈现了作者所称的首项实证研究，考察将滑动窗口注意力与注意力汇聚（attention sink）集成到主流大语言模型推理引擎中所产生的缺陷。通过分析横跨七个推理技术栈（vLLM、SGLang、Hugging Face Transformers、FlashInfer、FlashAttention、TensorRT-LLM 和 llama.cpp）的 3,171 个 GitHub issue 与 pull request，他们识别出 636 个经核实的缺陷；经作者标注的样本验证，精确率达 98%，且作者认为该数目仅为下限。与预期相反，仅有 9% 的缺陷位于注意力核本身；绝大多数缺陷出现在键值缓存管理（45%）以及连接后端与引擎其余部分的胶水代码（27%）中。一个尤为令人担忧的发现是，约 39% 的缺陷是"静默"的——即在不崩溃的情况下产生看似合理但错误的输出——而这种静默性的分布并不均衡：窗口约定错误有 77% 的情况是静默的，注意力汇聚错误为 74%，而缓存管理缺陷静默的比例仅为 20%，通常会导致崩溃。对五个技术栈的源码级审计揭示，窗口约定错误源于同一配置值在各库之间语义不一致——某个库中的 W 键在另一个库中意味着 W-1 个键——迫使每个引擎都进行手动转换。作者使用差分测试确认了 SGLang 中的一个此类缺陷：其 Triton 后端在解码阶段所关注的键比预填充阶段少一个；此前曾有两次针对该问题的修复被放弃，因为在流行模型所使用的大窗口下，该效应低于数值噪声，但作者发现对 gpt-oss 而言该效应是可测量的，并已向上游贡献了一个经核实的修复。

---

## 13. Dropout Forcing: Unbiased Historical Regularization for Minute-Scale Video Generation

**arXiv ID:** 2612.49296 | [PDF](https://arxiv.org/pdf/2612.49296v1)

**作者:** Zanwei Zhou `[一作]` (Shanghai Jiao Tong University), Bo Zheng `[通讯]` (Alibaba ATH)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Diffusion model` `Video`

自回归视频生成器依赖先前生成的帧来保持时间连续性，但这种缓存的历史也会将生成误差传播到后续的预测中。为解决这一问题，本文提出了Dropout Forcing，作为一种面向长时程视频生成的历史正则化方法。作者指出，在训练过程中朴素地丢弃固定一部分历史键值（KV）token存在两个问题：在去噪步骤间使用固定掩码会永久性地排除相同的历史token，而移除键会改变softmax的分母，从而使注意力权重产生偏差。为同时克服这两个问题，该方法在每个去噪步骤重新采样随机掩码，并将KV丢弃替换为无偏的历史值丢弃（value dropout）：在softmax中保留全部键以维持原始注意力权重，同时仅对历史值施加标准的倒置dropout，从而保持注意力输出的期望不变。以此方式训练的模型天然地对不完整历史具有鲁棒性，使得在推理阶段可以直接丢弃历史KV token，既加速生成又进一步提升性能。在Self Forcing、Causal Forcing和LongLive上，该方法在60秒和240秒时程下均一致地提升了视觉质量、运动动态和时间稳定性，同时将每块推理延迟降低了11.1%。

---

## 14. Self-Stiffening Continuum Robots through Environmental Contact using Contact-Implicit Trajectory Optimization with Elastostatic Models

**arXiv ID:** 2612.49235 | [PDF](https://arxiv.org/pdf/2612.49235v1)

**作者:** Tim-David Job `[一作]` (Leibniz University Hannover), Moritz Schappler `[通讯]` (Leibniz University Hannover)

**通讯引用:** 583 | [OpenAlex ID](https://openalex.org/A5040515531)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Ordinary Differential Equation` `Physics Related`

连续体机器人面临柔顺性与刚度之间的根本性权衡：它必须足够柔顺以避免损伤所处环境，同时又要有足够的刚度以施加作业接触力而不产生过度振荡或变形。这一矛盾通常通过硬件改造（如增设刚度强化机构或采用更大截面）来解决，但此类做法与受限作业空间所要求的细长构型不相容。本文证明，连续体机器人无需任何硬件改动，仅通过主动利用其与环境的接触即可实现自增刚。作者构建了一个接触隐式轨迹优化问题，用于在整段运动过程中确定机器人在哪些时间步建立何种接触以及以多大强度加载这些接触，接触的数量与位置均不预先设定，而是由优化解自然涌现。机器人采用以肌腱力为输入的一阶动力学模型建模，接触则通过互补条件并引入正则化库仑摩擦来描述；所得问题通过分阶段的高斯-牛顿格式求解，并在严格施加接触条件的前提下评估所得位形的刚度。在实验验证中，作者将优化得到的肌腱力以前馈方式施加于一台由18根肌腱驱动的真实六段式机器人，在已知环境中测得主要支撑方向上的刚度最高提升了34倍。

---

## 15. Reliability-Aware Neuro-Fuzzy Learning for Multimodal Physiological Signals Under Sensor Failure

**arXiv ID:** 2612.49263 | [PDF](https://arxiv.org/pdf/2612.49263v1)

**作者:** Ubaida Fatima `[一作]` `[通讯]` (NED University of Engineering & Technology), Ubaida Fatima (NED University of Engineering & Technology)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Optimization` `Convolutional Neural Network` `Multimodality` `Time Series` `Biomedical Data` `Electrocardiogram`

本研究考察了当可穿戴传感器失效时，模糊机器学习能在多大程度上改变情感预测结果，分析了来自WESAD数据集15名被试的1,060个时间窗，所用信号包括心电、皮电、呼吸和肌电。作者提出了一种条件门控机制，用于融合这四种生理信号的两种表征：一个分支将20个生理描述符编码为100个自适应高斯隶属度，另一个分支从小波尺度图中学习64个卷积特征。训练采用被试级折外预测，使用105个内部训练集完成，并在完整记录、传感器缺失和含噪记录三种条件下进行评估。间隔界分析显示，在9,540个窗口—条件案例中有8,019个（84.06%）对任何允许的门控设置均不敏感，即不存在能够改变等权融合决策的门控配置。在门控原则上可能改变结果的其余案例中，它改变了210个决策，纠正了97个错误，但同时引入了81个新错误。门控模型的被试平均宏F1为0.63319，与等权融合的0.63241无显著差异（差值为0.00078，配对95%自助法区间为[-0.00401, 0.00570]，双侧p = 0.765）。另一项在QoL_Stress数据集47名配对被试上进行的二分类心电—皮电自适应评估取得了55.32%的平衡准确率。作者指出可靠性加权存在两个根本性局限：绝大多数决策对允许的权重不敏感，而在其余案例中，学习得到的可靠性规则并未始终偏向更准确的那种表征。

---

## 16. XLoom: Weaving One Shared Transformer Through Encoder and Decoder for 0.1M-Parameter Crack Segmentation

**arXiv ID:** 2612.49219 | [PDF](https://arxiv.org/pdf/2612.49219v1)

**作者:** Xin Xing `[一作]` (University of Nebraska Omaha), Nathan Jacobs `[通讯]` (Washington University in St. Louis)

**通讯引用:** 6497 | [OpenAlex ID](https://openalex.org/A5029557305)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Computational Efficiency` `Transformer` `Image` `Benchmark`

本工作面向资源受限边缘设备上的结构检测裂缝分割任务，指出近期基于Mamba的状态空间模型仍需数百万参数。作者研究了通过参数共享能将Transformer压缩到何种程度，发现共享可移除53.6%的参数而仅带来轻微的性能下降，并据此提出XLoom——一个参数量约0.1M的超轻量模型。XLoom将单个双模块Transformer嵌入到两种分辨率下的两个编码器与两个解码器阶段中，每个阶段都将特征池化为固定的14×14 token网格，从而使Transformer的计算开销不随输入尺寸增长；在这一共享Transformer内部，所提出的路由式多头子空间注意力（RMSA）机制比标准多头自注意力减少47%的参数。在与14种近期方法的对比评测中，XLoom在四个基准数据集上总体参数量最少，在Crack500（79.75% mIoU）和CrackMap（83.05% mIoU）上取得了新的最优结果，并在DeepCrack和TUT上保持了竞争力。

---

## 17. Rigorous Knowledge and Efficient Queries for Trustworthy AI, Proceedings of the 5th Workshop on Logic and Practice of Programming (LPOP)

**arXiv ID:** 2612.49312 | [PDF](https://arxiv.org/pdf/2612.49312v1)

**作者:** David S. Warren `[一作]` (Stony Brook University), Yanhong A. Liu `[通讯]`

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Review/Survey Paper`

本会议论文集收录了在葡萄牙里斯本举行的第五届"逻辑与编程实践"（LPOP）研讨会上发表的摘要和立场论文，该研讨会于2026年7月25日与联邦逻辑会议（FLOC）联合举办。本次研讨会以面向可信人工智能的严格知识与高效查询为主题，并邀请了Carla Gomes、Fritz Henglein、Anil Nerode和Moshe Vardi发表特邀报告。

---

## 18. Do Structured Rationale Prompts Improve Probability Estimates? A Retrospective Metaculus Study

**arXiv ID:** 2612.49225 | [PDF](https://arxiv.org/pdf/2612.49225v1)

**作者:** Pareel Amre `[一作]`, Subhendu Khatuya `[通讯]`

**关键词:** `Computation and Language` `Classification` `Explainability and Interpretability` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text` `Benchmark`

本研究考察了要求语言模型对其解释进行结构化是否能提高其对二元事件所报告的概率估计的准确性，方法是在1,580个已解决的Metaculus问题上进行回顾性评估，其中新闻证据在各提示词之间保持固定。在一个分层的100个问题样本上（三个模型直接报告事件概率），针对24组结构化提示词的配对Brier区间要么包含零，要么更偏向中性提示词，表明结构化并未带来一致的改进。然而，在一个共有的255个问题面板上，结构化提示词降低了量化版Qwen2.5模型的Brier分数，且观察到的最大增益集中在报告概率与实际答案不一致的情形；Qwen3思考模式在有效配对上将Brier降低了0.031（95%置信区间为[0.015, 0.047]），且当把无效响应赋值为0.5的概率时，该增益仍然存在。对于GPT-OSS，更高的推理努力程度降低了有效配对上的Brier分数，但在相同的回退处理方式下，其置信区间包含零。作者指出，完整基准上的Brier排名取决于对记录的置信度字段的解释方式，而中性提示词在温度为零时取得了最高的汇总标签准确率（76.73%），这表明结构化的理由提示词并不会一致地改善校准效果，且在若干设置下中性基线仍具有竞争力甚至更优。

---

## 19. The Value of Feedback in Measuring Model Regressions

**arXiv ID:** 2612.49212 | [PDF](https://arxiv.org/pdf/2612.49212v1)

**作者:** Xinche Zhang `[一作]` (Tsinghua University), Sen Song `[通讯]` (Tsinghua University)

**通讯引用:** 16137 | [OpenAlex ID](https://openalex.org/A5013759262)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Data-Centric Learning`

本文研究了在模型整体性能提升、但在某些题目上可靠性下降（并将性能增益视为零）的情形下，估计成功概率平均下降幅度所需的反馈调用次数。作者令 ρ 界定在 N 道题目题库中"旧答案成功而新答案失败"这一配对结果出现的频率，并证明对于此类翻转较为罕见、且误差与 ρ 成正比但低于 ρ/2 的情形，单轮反馈即可达到 1/ρ 次调用的极小极大阶。将所有调用预先规划好会带来一个额外的代价因子，其量级为 1 + log min{N, 1/ρ}，即使配对结果的精确总体频率已知也是如此；在更高精度要求下，即便序贯代价已经趋于稳定，预先规划代价仍可能随题库规模继续增长。在使用新采集的选择概率所做的模拟中，所提出的两批次估计量相比均衡采样将均方根误差降低了 17.2%。在两项自由作答研究中，提前停止策略表现更优，但当翻转罕见时，它可能遗漏几乎全部的损失，这凸显了该策略在低翻转率条件下的局限性。

---

## 20. On the reliability of introspective self-reports in language models

**arXiv ID:** 2612.49305 | [PDF](https://arxiv.org/pdf/2612.49305v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本研究考察语言模型对自身内部状态的自我报告是否真正反映其内部表征，抑或仅仅反映通过提示所传递的期望。作者通过将对比激活加法（contrastive activation addition）与范数匹配的正交伪干预（sham intervention）进行比较，并独立操纵文本期望，来评估此类报告的有效性；实验在六个析因区组中开展了4,232次评估试验和24次重放试验，另在50个额外主题上对三个模型检查点进行了更长时间的比较。在原始的Qwen投入度实验中，仅使用期望线索（无任何激活干预）即产生了0.620的概率对比，而中性目标减伪干预的对比仅为0.0067（95%置信区间：-0.00002至0.0126），表明由提示驱动的期望主导了基于激活的干预效果。在50个额外主题上，Qwen 0.5B产生的引导对比与序数期望对比分别为0.0028和0.0137；将序数线索替换为对期望的直接陈述后，在不改变任务或报告问题的情况下，期望对比提升至0.173；而量化后的Qwen 3B检查点则表现出-0.0087的引导差异和0.0992的期望差异。在6个析因区组中，仅有2个同时满足校准标准和响应格式标准，补充的词汇迁移实验与一阶行为实验虽提供了有限的干预敏感性证据，但未能确立可靠的内省报告机制。作者据此得出结论：在将语言模型的自我报告解读为真正内省的证据时，提示设计、干预调参以及响应评估都是必须审慎考虑的关键因素。

---

## 21. Compact Bilinear Pooling and Saliency-based Patch Selection for Blind Utility and Quality Assessment

**arXiv ID:** 2612.49303 | [PDF](https://arxiv.org/pdf/2612.49303v1)

**作者:** Aladine Chetouani `[一作]` `[通讯]` (University Sorbonne Paris Nord), Aladine Chetouani (University Sorbonne Paris Nord)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Representation Learning` `Convolutional Neural Network` `Image` `Benchmark`

本文研究了图像盲用性与质量评估问题，提出了一种将基于显著性的图像块选择与从两个卷积神经网络（CNN）模型提取的特征相结合的估计器。基于显著性的图像块选择机制聚焦于对人类主观感知影响较大的图像区域，而两个CNN模型则通过对各自特征进行双线性池化来提取与质量评估和用性评估这两项任务相关的特征。作者使用CU-Nantes数据集对若干预训练CNN模型和池化策略进行了比较，并指出该数据集是目前唯一同时提供每幅图像主观质量分数和用性分数的可用数据集。所提方法与多种最先进的全参考（FR）和无参考（NR）质量及用性评估器进行了基准对比，实验结果证明了该方法的有效性。

---

## 22. A Tale of Two Centers: Understanding and Improving Reward Fine-Tuning of Flow Models

**arXiv ID:** 2612.49175 | [PDF](https://arxiv.org/pdf/2612.49175v1)

**作者:** Jaemoo Choi `[一作]` (Georgia Institute of Technology), Yongxin Chen `[通讯]` (Georgia Institute of Technology)

**通讯引用:** 12750 | [OpenAlex ID](https://openalex.org/A5066940107)

**关键词:** `Machine Learning` `Generation` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Supervised Fine-Tuning` `Reinforcement Learning` `Diffusion model` `Flow-based Model` `Rectified Flow` `Image` `Video` `Text` `Multimodality`

本文研究了基于奖励的流模型与少步生成模型微调所面临的挑战：在无分类器引导（CFG）、离策略采样（off-policy rollouts）以及少步生成等实际设定下，采样轨迹是由引导后的速度场、较早的策略或少数几步大步长跳跃产生的，而非当前模型的速度场所生成，这会引入一种与奖励无关的作用力，从而可能使更新过程失稳。作者形式化了稳定微调所需的两项关键性质——偏移不变性（当各奖励相等时，每个中间状态上的期望更新为零）与逐点奖励上升（每个样本都沿提升其自身奖励的方向移动），并提出了两种同时满足这两项性质的方法：FlowSFC 引入采样器边际向量场中心化（Sampler marginal vector Field Centering），即借助一个辅助模型估计采样过程所对应的边际向量场，并将流匹配目标向该场进行中心化；FlowSEC 则引入采样器端点中心化（Sampler Endpoint Centering），以每条采样轨迹的端点及其奖励作为邻近轨迹的中心，无需辅助模型，在构造上即满足偏移不变性，并在一阶意义上满足逐点奖励上升。作者进一步证明，这两种方法都能将若干近期方法涵盖为特例。在 SD3.5-M 和 Wan2.1-T2V-1.3B 上的实验表明，两种方法在 CFG 与离策略采样条件下均能稳定训练，且 FlowSEC 在少步模型上还取得了更强的性能。

---

## 23. S-Wave: An End-to-End Channel-Conditioned Neural Transceiver with Waveform Synthesis

**arXiv ID:** 2612.49292 | [PDF](https://arxiv.org/pdf/2612.49292v1)

**作者:** Hanwen Zhang `[一作]` (University of Georgia), Haijian Sun `[通讯]` (University of Georgia)

**通讯引用:** 3065 | [OpenAlex ID](https://openalex.org/A5068479157)

**关键词:** `Information Theory` `Generation` `Optimization` `Data Synthesis` `Auto Encoder` `Time Series` `Sequential`

神经收发机已成为使无线通信适应多样化动态传播环境的一种有前景的方法，但现有设计大多依赖人工设计的通信模块和预定义的波形结构，这制约了端到端优化，并限制了其利用变化信道条件能力。为解决这一问题，本文提出了S-Wave，一种端到端信道自适应神经收发机，它直接从编码比特生成时域波形，并从接收信号中恢复发送比特，利用信道响应和移动性信息对波形合成与解码进行联合优化，从而发现适配不同多径信道和用户速度的信号传输策略。在估计信道响应的条件下，S-Wave在统计信道上的平均误码率相比当前最优模型降低了25.1%，在九个未参与训练的射线追踪场景中降低了22.1%。在真实软件定义无线电测试床实验中，S-Wave达到10⁻³平均误码率所需的发射功率比OFDM低2.73 dB。

---

## 24. Capping Untrusted Evidence: Optimal Scoring When Some Agents Manipulate Freely

**arXiv ID:** 2612.49302 | [PDF](https://arxiv.org/pdf/2612.49302v1)

**作者:** Wai-Lun Lam `[一作]` (University of New Haven), Wai-Lun Lam `[通讯]` (University of New Haven)

**通讯引用:** 240 | [OpenAlex ID](https://openalex.org/A5103612711)

**关键词:** `Computer Science and Game Theory` `Optimization` `Adversarial Attack`

本文研究当评估者必须将一个可信信号与一个可操纵信号相结合时如何设计最优评分规则的问题，并指出生成式人工智能已使后者的造假成本大幅降低。作者考察了一个承诺采用某一评分规则的委托人，并证明当部分行为主体能够零成本地实施操纵时，贝叶斯最优规则是一种"上限规则"（cap）：使用有效估计值，但绝不允许其超出可信信号的估计值超过某一容许量 k*，该容许量在操纵者带来的偏差与诚实主体所损失的信息之间进行权衡，随操纵的蔓延而缩小，并随不可信证据信息含量的提高而增大。因此最优规则是非线性的，这与相关文献中研究的线性规则形成对比，且诚信是作为最优策略内生出现的，而非外部约束。该结果可推广至依赖于质量的操纵、有界的评分量表，并在上限规则族内推广至有成本的操纵，其中容许量可由数据校准。随后，作者将诚信设定为一种最坏情形保证：若以可信信号加 k 来限定评分上限，则对任何随与有效评分的距离而增长的损失函数，所得仍是上限规则；而若将每个主体的操纵收益限定在 k 以内，则会导出一种"区间规则"（band），即把有效估计值截断到可信信号附近的一个窗口内，其作用类似于 Huber 型稳健估计量。在区间规则下，实施操纵的主体恰好将评分抬高至区间顶端，最优窗口随操纵的蔓延而缩小，并且对真实投入的回报在不超过 k 的范围内得以保留——这是任何线性规则都无法实现的性质。

---

## 25. Model-dependent effects of scientific investigation protocols on large language model agents evaluating fungal electrical patterns

**arXiv ID:** 2612.49295 | [PDF](https://arxiv.org/pdf/2612.49295v1)

**作者:** Jaeseok Kim `[一作]` (University of Florence), Anand Kumar Mishra `[通讯]` (West Virginia University)

**通讯引用:** 1216 | [OpenAlex ID](https://openalex.org/A5012872571)

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Time Series` `Sequential` `Benchmark` `Electrocardiogram`

真菌菌丝中的重复性电波形可能与控制信号或记录伪迹相似，这种模糊性被用于检验语言模型智能体在得出结论前如何收集证据。该研究在四段记录中识别出69种源模式，并将每种模式与其余三段记录进行比对，从而生成207个案例，在这些案例中智能体可以请求六项预先计算好的检验结果。研究在两种协议下对十个开放权重语言模型进行了评估，共4,140次运行：一种是允许智能体自由选择检验并自行决定何时停止的"普通"协议，另一种是额外要求提出明确假设、预测和更新的"科学"协议。在科学协议下，Qwen3.5-9B与预定义证据评分标准的一致性提高了14.0个百分点，Qwen3.5-27B提高了16.9个百分点，两个模型过早停止的情况减少，获取充分证据的频率提高。然而，对于Qwen3.5-2B，观察到的一致性仅提高6.8个百分点（95%自助法区间为−1.0至+14.5），而证据充分性下降了29.5个百分点，且某些模型返回有效决策的失败率也更高。这些结果表明，一致性、证据充分性和执行可靠性应分别评估；作者还指出，该评分标准衡量的是在基准测试范围内对某一主张的支持程度，并不能确立波形的生物学起源。

---

## 26. Parsing IP Addresses with AVX-512

**arXiv ID:** 2612.49220 | [PDF](https://arxiv.org/pdf/2612.49220v1)

**作者:** Daniel Lemire `[一作]` (Université du Québec), Yagiz Nizipli `[通讯]` (Université du Québec)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Text`

服务器、路由器、防火墙、日志处理器和 URL 解析器等网络化软件必须频繁地将 192.168.0.1 这类 IP 地址字符串转换为其二进制表示形式。近期的 x64 处理器提供了 AVX-512 数据并行指令，可对从任意长度短字符串加载的 16 字节或 64 字节寄存器进行运算，这促使人们开发高效的地址解析例程。作者给出了仅用少量 AVX-512 指令即可同时解析 IPv4 和 IPv6 地址的函数，并与标准的 inet_pton 函数进行了实证比较。在具备 AVX-512 硬件的近期英特尔和 AMD 处理器上，在模拟真实流量的输入下，所提出的例程解析 IP 地址的速度比 inet_pton 快约一个数量级，同时退休（retire）的指令数量少了六倍。该工作已部署在 Node.js JavaScript 运行时所使用的 ada URL 解析器库中。

---

## 27. TokenDSP: Training-Free Prompt Compression via Spectral Residual and Information-Theoretic Analysis of Token Embeddings

**arXiv ID:** 2612.49230 | [PDF](https://arxiv.org/pdf/2612.49230v1)

**作者:** Muhammad Mohsin Khadim `[一作]` (National University of Sciences and Technology), Abeer Nasir Chaudhry `[通讯]` (American University of Sharjah)

**通讯引用:** 2 | [OpenAlex ID](https://openalex.org/A5012617692)

**关键词:** `Computation and Language` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

为解决提示压缩中有监督词元分类器带来的高推理成本与高延迟问题，本文提出了 TokenDSP——一种无需训练的方法，它将小型冻结编码器所产生的上下文嵌入轨迹视为多通道离散时间信号，并利用该信号的离散变换性质为每个词打分。具体而言，一种短时傅里叶变换的变体用于识别局部重要的词，同时还将线性预测编码的残差（激励）信号与高斯过程条件方差作为免训练的替代打分方案进行评估，并辅以基于规则的覆盖层来保护数字、否定词和专有名词。在端到端评测中，作者使用 gpt-4o-mini，在 SQuAD、GSM8K 和 HotpotQA 上各取 500 个样本，在统一的 60% 词元保留率下与有监督基线 LLMLingua-2 进行对比，TokenDSP 在三项任务上的准确率均无统计学显著差异（SQuAD 上为 93.2 对 93.6，GSM8K 上为 82.8 对 83.6，HotpotQA 上为 64.0 对 65.2），而压缩速度约快 15 倍，且仅需 87 MB 的编码器而非 2.1 GB 的分类器。在更严格的 40% 保留预算下，TokenDSP 在 GSM8K 上比基线高出 9.6 个百分点，但在两项事实型任务上准确率较低；针对打分器、覆盖层状态和数据集的消融实验揭示了造成这种差异表现的原因。作者据此得出结论：在中等保留率水平下，TokenDSP 能以极低的算力开销达到与有监督压缩相当的准确率，为提示压缩提供了一种实用的免训练替代方案。

---

## 28. An Agent-Native Compliance Database: Verifiable Records, Erasure and Oversight for AI Agents under the EU AI Act, DORA and GDPR

**arXiv ID:** 2612.49247 | [PDF](https://arxiv.org/pdf/2612.49247v1)

**作者:** Mir Arshad Ali Talpur `[一作]` `[通讯]` (ZIZKA AI S.L.), Mir Arshad Ali Talpur (ZIZKA AI S.L.)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Agentic AI` `Benchmark`

在受监管环境中部署人工智能智能体的组织，需同时履行《欧盟人工智能法案》（第12条关于自动记录保存、第14条关于人工监督）、《数字运营韧性法案》（DORA，关于防篡改记录）与《通用数据保护条例》（GDPR，第17条关于个人数据删除）所规定的重叠义务，并须遵守事件报告时限。本文通过十一项针对已发布软件的实验，评估了智能体原生合规数据库 ZizkaDB 的核心特性与上述义务的契合程度。在篡改检测方面，针对写入方发起的17类变更，服务器自身检查捕获了7类，离线验证器捕获了9类，而离线验证器在获得审计导出文件后捕获了15类；作者识别出两类任何检查均无法捕获的攻击类别，并解释了原因。在删除方面，一次 GDPR 删除请求将该个人从数据行、索引、向量、缓存、日志以及后续导出中移除，但其字节在执行 VACUUM FULL 之前仍残留于数据库文件中，并存在于预写日志（WAL）和更早的备份中，每一处残留位置均已量化。在所有抽样案例中，因果链与历史状态均被精确重建。在监督方面，被暂停的智能体在50次试验中未再发起任何后续动作，中位停止时间为5毫秒，访问权限在身份提供方发起去配置调用后8毫秒内终止；对某一智能体的千万级事件记录进行离线验证耗时189秒，内存占用58 MB。实验还发现了五个缺陷，均已在论文发表前修复，其中包括一个在8.2%的案例中导致 DORA 终报延迟的事件时钟，以及一个无法检测被伪装为已删除事件的验证器。作者还指出，Arize Phoenix 与 Langfuse 这两个广泛使用的可观测性平台，既未报告被编辑也未报告被删除的追踪记录，且未提供对其记录进行独立验证的机制。所有脚本与原始结果均已公开发布。

---

## 29. DrstiBench: Right Look, Wrong Word: Does Readout Break Attribute Binding in Crowded Scenes?

**arXiv ID:** 2612.49252 | [PDF](https://arxiv.org/pdf/2612.49252v1)

**作者:** Anupam Rawat `[一作]` (Indian Institute of Technology Bombay), Subhasis Chaudhuri `[通讯]` (Indian Institute of Technology Bombay)

**通讯引用:** 9323 | [OpenAlex ID](https://openalex.org/A5016405213)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Benchmark`

在拥挤场景中，模型经常在外观相似的实例之间混淆属性，作者将这一现象称为"属性错绑定"（attribute misbinding），并认为它不同于标准的准确率指标。为诊断该问题，本文提出了 DrstiBench 基准，它由 469 张知识共享许可（Creative Commons）的密集、文化多样性丰富的拥挤场景图像构建而成，每张图像至少包含 6 个可单独定位、属性各异的同一类别实例，实例数量的中位数为 12，许多场景中超过 20 个实例。与以往依赖简短、有序排列且带有人工属性标注的基准不同，DrstiBench 面向自然、无序的人群，并采用一种自参照协议：模型对孤立裁剪图像的作答被用作同一目标在全图中作答的参照，因此二者不一致即表明发生了绑定失败，而无需逐实例的属性标签。在 10 个参数规模从 7B 到 34B、涵盖 4 个模型家族的开源视觉-语言模型上，绑定错误率介于 9% 至 55% 之间；在 10 个模型中的 9 个里，有 77% 至 91% 的错误是从同一图像中的其他实例复制了属性。值得注意的是，这种失败与模型规模无关：34B 模型的绑定能力最弱，而 9B 模型则并列最佳。该效应在服装类型、图案和动作上均可泛化，在模型自行生成的提问中同样成立；注意力分析显示，在发生错绑定时，视觉注意力仍然落在正确的目标上，这表明问题出在读出（readout）环节而非视觉路由失败。一个无需标签的 LoRA 读出适配器可将留出集上的绑定错误率从 45.9% 降至 16.5%，数据集清单、下载脚本和评测代码均已公开发布。

---

## 30. Framed or Unframed? What D-POAF Adds to AI Coding Agents: Context, Traceability and Governed Adaptation

**arXiv ID:** 2612.49169 | [PDF](https://arxiv.org/pdf/2612.49169v1)

**作者:** Azzeddine Ihsine `[一作]` (Inovionix), Sara Ihsine `[通讯]` (Inovionix)

**关键词:** `Software Engineering` `AI Code Assistant` `Explainability and Interpretability` `Safty and Privacy` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

本研究考察在使用AI编码智能体时，结构化的D-POAF框架流程相较于更简单的提示方法是否具有优势，具体考察维度包括测试通过率、决策可追溯性以及受治理的适应性。作者在两个自行设计的Python项目上评估了D-POAF的四个阶段，采用冻结的隐藏测试，共基于102次已完成运行，其中包括78次原始的Codex CLI与Claude Code运行、12次Codex信息量匹配与顺序对照运行，以及12次匹配的Codex跨波次治理延续运行。完整框架在最终隐藏测试上达到100%的通过率，而仅使用简短提示的通过率为85.6%–95.9%（平均相差10.3个百分点）；然而，信息丰富的直接提示在全部六次后续运行中同样达到100%，这意味着准确率差异无法专门归因于四阶段流程本身。框架化条件确实生成了结构化的可追溯性产物，将功能块、提示动作、提交记录与交付检查关联起来；在一项针对"学习与适应"的实验中，带有模拟审批和可执行检查的捆绑式版本化安全规则在后续领域检查中通过9/9，而仅采用审查与代码修复的方式为5/9，但该差异集中于Leave项目（6/6对2/6），在Expense项目中两种条件均为3/3，且一项历史性的审查-修复条件在Leave中达到5/6，凸显了时间性与运行间变异。经校正的token核算显示，在这些任务上，信息丰富的直接提示仅使用了完整框架21%–23%的token量，但并未产生结构化的治理产物；作者指出，重复出现的领域之间存在相关性，注入的lint缺陷妨碍了对治理成本的干净比较，而原生ODP优化与整波次行为可复现性仍不在本研究范围之内。研究结果在信息充分性、工具化可追溯性与探索性规则传播之间作出了区分，但并未声称具有普遍的工业适用效能。

---

## 31. MatDuet: Agentic Procedural Material Extraction from Generative Video Models

**arXiv ID:** 2612.49288 | [PDF](https://arxiv.org/pdf/2612.49288v1)

**作者:** Chong Zeng `[一作]` (Stanford University), Maneesh Agrawala `[通讯]` (Stanford University)

**通讯引用:** 36976 | [OpenAlex ID](https://openalex.org/A5045835385)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `AI Code Assistant` `Large Language Model` `Agentic AI` `Diffusion model` `Image` `Video` `Text` `Multimodality`

本文研究了程序化材质自动生成这一难题——即生成可在任意分辨率下产生表面外观的可编辑程序——该任务传统上需要大量的创作专业知识，并同时涉及离散的程序设计与连续的参数拟合。作者提出了 MatDuet，一个能够从材质图像或文本提示生成可执行 Blender 着色器程序的系统：它利用经过微调的视频生成器充当虚拟角度反射计，在规定的照明与视角条件下生成 81 帧序列，并从中选取六张正面重照明图像和六个斜视角视图。核心优化循环在离散阶段与连续阶段之间交替进行：编码智能体撰写可执行的 Blender 程序并声明其连续参数，随后由可微渲染器在保持程序结构固定的情况下将该程序拟合至虚拟角度反射计的重照明结果；所得程序、渲染图像、匹配分数与视觉评语被反馈给编码智能体，使拟合残差能够指导后续的程序修订，最终输出结构与参数均可编辑、与分辨率无关的 Blender 源代码。在合成材质、人工创作的 Blender 与 Substance 材质以及真实照片上，MatDuet 在各数据集上相较最强基线将 LPIPS 降低了 9.3%–26.1%，消融实验则分析了输入增强、智能体式搜索、可微细化以及测试时扩展各自的贡献。

---

## 32. Predicting and Ranking Participant Ratings in Physical Human-Robot Interaction

**arXiv ID:** 2612.49294 | [PDF](https://arxiv.org/pdf/2612.49294v1)

**作者:** Jaeseok Kim `[一作]` (University of Florence), Jee-Hwan Ryu `[通讯]` (KAIST)

**关键词:** `Robotics` `Classification` `Robotic Intelligence` `Tabular` `Time Series`

本研究考察机器人日志能否帮助识别参与者评价较低的身体人机交互试验，分析了20名参与者的800次试验，每名参与者对四种遥操作身体人机交互任务各完成十次重复。试验在每个参与者与任务内部进行排序，将评价落在两个最有利存档类别之外的试验定义为目标。一项探索性的留一参与者分析把以任务标识、试验编号和记录时长为特征的逻辑回归基线，与在此基础上加入九项机器人运动及腕部力与力矩摘要的模型进行比较。加入这些源自机器人的摘要后，组内AUROC仅变化+0.002（95%参与者自助法区间为-0.037至+0.039），表明没有明显的额外收益。在从十次试验中模拟选取三次的设定下，基线相比随机选择使每组评价较低的试验减少0.43次（95%区间为+0.29至+0.58），而增强模型的表现与基线相当（预期评价较低的试验次数分别为1.78次与1.81次）。另一项探索性分析发现，基于传感器条件的文本与二元评价标签的一致率为55.75%，略低于由分类器预测的固定言语化所达到的58.38%一致率。总体而言，试验编号与记录时长为重复交互的排序提供了有用的基准，而这九项机器人运动与力/力矩摘要相对于该简单基准并未显示出明显的额外收益。

---

## 33. CIMA: Toolkit for Circuit Investigation and Model Analysis

**arXiv ID:** 2612.49266 | [PDF](https://arxiv.org/pdf/2612.49266v1)

**作者:** Nura Aljaafari `[一作]` (University of Manchester), André Freitas `[通讯]` (University of Manchester)

**通讯引用:** 6430 | [OpenAlex ID](https://openalex.org/A5053978668)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

语言模型的机制可解释性研究需要协调多个阶段——任务构建、回路发现、因果验证与表征分析——然而现有工具通常将这些阶段彼此割裂地处理，妨碍了系统化的比较与可复现性。作者提出了 CIMA，一个开源工具包，将这些阶段整合为统一的实验流程。用户可以生成或导入对比提示词，针对给定模型对其进行筛选，使用八种不同方法发现候选回路，并通过基准指标、参考回路、假设检验以及四种消融策略对其进行评估。该工具包提供 43 个预定义任务并支持自定义任务，同时将每个回路与其忠实度分数、评估提示词及配置一并存储，以便在任务、模型检查点和提示词表述方式之间进行比较。组件与表征分析涵盖直接 logit 归因、logit lens、注意力角色画像、激活修补、因果追踪、探针分析、内在维度以及 Hessian 谱。作者以 Pythia-14M 在主谓一致任务上的案例研究，展示了该流程如何揭示不同提示词表述下回路重叠度与留出集忠实度的变化，从而说明 CIMA 能够促进跨模型、跨任务和跨训练阶段的系统化、可复现的机制性研究。

---

## 34. Akili: Recognition of Prior Exposure Under Bounded Language Model Memory

**arXiv ID:** 2612.49257 | [PDF](https://arxiv.org/pdf/2612.49257v1)

**作者:** Eden Gilbert Kiseka `[一作]` (Sangyin AI), Rogers Mukiibi `[通讯]` (Victoria University)

**关键词:** `Artificial Intelligence` `Recognition` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Recurrent Neural Network` `Large Language Model` `Text`

本文探讨了一个问题：当一个语言模型无法复述某项事实时，它应当检索自身的历史记录，还是应当报告用户从未提供过该信息；作者将"先前暴露"形式化为某一地址（address）属于某个上下文的成员关系，并将其与对相应取值的精确回忆区分开来。作者针对理想化的地址推导出了存储量比较结果，以及在虚假否认情形下检索的盈亏平衡条件。在合成英文事实的初步实验中，线性探针即使在精确回忆已经失败之后，仍能将已提供的事实与未提供的事实区分开来。当限制注意力机制时，Qwen3.5-0.8B-Base 的探针 AUROC 从 500 个填充词元时的 0.944 下降到 2,000 个词元时的 0.802；而在 Mamba-370M 中，探针 AUROC 在 8,000 个词元时达到 0.956，而在此设置下仅凭真实答案的似然度所得的分数为 0.952。这些结果支持在"暴露"与"精确回忆"之间存在行为上的区分，不过作者指出，探针能否在独立于关于该取值残余信息的情况下识别出这种关联，仍是一个尚未解决的问题。

---

## 35. SHaRe: Stereo 3D Hand Reconstruction from Egocentric Videos in the Wild

**arXiv ID:** 2612.49221 | [PDF](https://arxiv.org/pdf/2612.49221v1)

**作者:** Xinhai Chang `[一作]` (Peking University), Wenzheng Chen `[通讯]` (Peking University)

**通讯引用:** 4031 | [OpenAlex ID](https://openalex.org/A5010254581)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Object Tracking` `Robotic Intelligence` `Computational Efficiency` `Video` `Image` `Mesh` `Benchmark`

本文研究从第一人称视角视频中实现精确的度量尺度三维手部重建这一难题，该问题是从人类演示中学习机器人操作的前提条件。作者指出，单目方法在未见过的相机和戴手套的手部场景下存在深度尺度歧义，而已有的紧耦合立体跟踪方法则被绑定于特定的视差骨干网络，缺乏单目回退能力。为此，他们提出了SHaRe——一个统一的在线度量尺度三维手部重建框架，能够同时处理立体与单目第一人称视频：其通过显式度量深度图与全帧视觉上下文相结合、并采用不确定性门控的手腕融合进行接口对接，从而支持在不同深度估计器之间零重训练切换。针对立体相机只能观测手部外表面而非内部骨骼关节这一事实，作者设计了双眼表面细化模块，将三维关节点和MANO网格顶点迭代投影到两个视角，以对齐双眼外观与表面深度线索，使同一架构可支持稠密立体、无深度稀疏立体以及单目推理；同时，一个冻结骨干的因果时序细化模块可在无需未来帧的情况下在线抑制三维抖动。在五个标定立体基准测试上以及EHLE上的零样本评估中，立体版SHaRe取得13.51毫米的三维关节平均绝对误差（比StereoHand低52.1%）和90.24%的AP，运行速度为38.3 FPS；使用相同权重仅接入单相机时，其误差为20.70毫米、速度达141.6 FPS，仍优于使用完整立体输入的StereoHand（28.23毫米）；无深度的稀疏立体变体在134.4 FPS下保留了91.4%的立体增益（14.13毫米）。

---

## 36. Ora: Real-Time, Long-Context Robot Intelligence

**arXiv ID:** 2612.49210 | [PDF](https://arxiv.org/pdf/2612.49210v1)

**作者:** Haoru Xue `[一作]` (University of California, Berkeley), Guanya Shi `[通讯]` (Carnegie Mellon University)

**通讯引用:** 9051 | [OpenAlex ID](https://openalex.org/A5029314167)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Vision Language Model` `Vision-Language-Action Model` `Image` `Video` `Text` `Multimodality` `Sequential` `Benchmark`

Ora 是一个拥有 90 亿参数的实时全模态动作模型（Realtime Omni Action Model，ROMA），它为多模态、长上下文的机器人基础模型引入了一种新范式：以文本、图像和视频作为输入，在单一交错 token 流中自回归地生成自然语言推理与离散机器人动作。Ora 并未在视觉语言模型之外附加独立的动作专家、扩散头或工具调用框架，而是将机器人演示数据直接吸收进 Qwen3.5-9B：对于每 5 步、30 Hz 的双臂动作块使用 5 个固定的离散 FSQ token，并在每个 6 Hz 控制步、166.7 毫秒的预算内决定是基于相机接地文本进行推理还是执行动作。由于推理与动作共享同一套词表及精确的 token 似然，因此基于 1.35 万小时接地具身推理与视觉语言数据的中间训练、VLM 监督的 Agentic DAgger，以及端到端的在策略强化学习（Dr. GRPO）都可以在标准 LLM 基础设施（Megatron、Miles 与 SGLang）上运行。仅凭单一通用检查点且无需任务特定微调，Ora 便能在上下文中跟随未见的人类视频演示、回忆数分钟前见过的物体、从抓取失败中恢复、适应回合中途的人类或 VLM 引导，并执行灵巧的真实世界双臂技能。在双臂 YAM 机器人上的独立零样本物理基准测试（2026 年 12 月）中，Ora 据报道在 RoboColosseum（开放双臂 YAM 赛道，未经微调）和 RoboCurve RoboDojo-RC Tier 1（32 秒内取得 53.5% 得分，为 19 个受测系统中最快）上均为得分最高的开放权重机器人模型，并在 XDOF Ember-0 上确立了实时帕累托前沿（3.1 分钟内完成 44.7% 的子任务，预测延迟 0.13 秒）。作者发布了模型权重、训练方案、推理代码以及一个交互式演示平台。

---

## 37. Continuous Oversight, Selective Deliberation: Event-Triggered Metareasoning for Judgment Revision

**arXiv ID:** 2612.49322 | [PDF](https://arxiv.org/pdf/2612.49322v1)

**作者:** Yuchen Zhang `[一作]` (The University of Texas Health Science Center at Houston), Yixiang Hong `[通讯]` (The University of Texas Health Science Center at Houston)

**通讯引用:** 2 | [OpenAlex ID](https://openalex.org/A5140529842)

**关键词:** `Machine Learning` `Computational Efficiency` `Meta Learning` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

大型语言模型正日益被用作评判者，但对每一次评判都调用强模型在计算上代价高昂，而选择性审查——仅将部分评判交由更廉价初始模型之外的更强模型复核——则面临如下难题：难以判定哪些评判真正能从审查中获益，因为不确定的评判在审查后可能仍然错误，而原本正确的评判却可能被推翻。为此，作者提出了 MONITOR，一个轻量级的元推理框架，它依据预测的正确性期望提升来分配审查资源：该框架在成对的初始结果与审查后结果上进行训练，用以预测正确性的期望增益（同时考虑纠错与有害修改两种情形），在调用审查模型之前对评判进行打分，并在固定的审查预算内选取预测增益最高的评判。涵盖大模型评判与文本分类任务的综合实验表明，在相同审查预算下，MONITOR 的准确率高于路由式与级联式基线方法，并且在多个基准测试中，其准确率与全量审查相当甚至更优，而对强模型的调用次数显著减少。

---

## 38. Scaling Predictive Coding to Large Language Models

**arXiv ID:** 2612.49276 | [PDF](https://arxiv.org/pdf/2612.49276v1)

**作者:** Matteo Forasassi `[一作]` (Relational Intelligence), Tommaso Salvatori `[通讯]` (Relational Intelligence)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Image`

预测性编码（predictive coding，PC）是一种受大脑启发的学习算法，它通过让神经网络活动松弛至能量极小值，以局部计算的方式近似梯度；但在深度模型中，这种松弛过程在实际时间内无法收敛，因而基于PC的Transformer此前仅限于两层的小型玩具模型。作者通过三个关键机制克服了这一局限：用由局部信号放大信息导出的正因子对各层的预测误差进行加权（该因子不改变收敛时的更新）；采用重球动量（heavy-ball momentum）使收敛所需的步数至多随深度线性增长；将各层对扰动产生的响应与其活动状态分开存储，以避免单精度下的舍入误差——其实现方式或直接求解线性化问题（TanPC），或在无冻结前向传播副本的情况下在线求解（ΔPC）。借助这些技术，作者用PC在10亿个词元上预训练了Qwen3-0.6B语言模型，其困惑度与反向传播相当，并在ImageNet上训练视觉Transformer达到相同精度，这是迄今为止用PC训练出的规模最大的Transformer模型。作者进一步表明，该松弛过程能够容忍硬件非理想特性，包括异步更新、器件失配、饱和以及3比特权重。

---

## 39. ASTER: Interaction Pretraining for Video World Simulator

**arXiv ID:** 2612.49319 | [PDF](https://arxiv.org/pdf/2612.49319v1)

**作者:** Haoyang Li `[一作]` (NVIDIA), Kaichun Mo `[通讯]` (NVIDIA)

**通讯引用:** 28921 | [OpenAlex ID](https://openalex.org/A5051488351)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Robotic Intelligence` `Domain Adaptation` `Representation Learning` `Transformer` `World Model` `Video` `Multimodality` `Physics Related`

本文关注两个难题：视频世界模拟器应当刻画一个动作在场景中改变了什么，而不仅仅是施动体如何运动；以及机器人遥操作、人类视频与物理引擎数据之间动作格式各异，阻碍了统一训练。作者提出 ASTER，一个 80 亿参数的视频世界模拟器，在 13 个机器人、人类与仿真数据集上联合训练，采用单一且与形态无关的动作表示：驱动实体（即被驱动的运动对象）的点级三维运动，并配以相机几何信息，其中动作规定运动对象，模型预测其后续的物理效应。该条件信息通过零初始化的残差流注入预训练的视频 Transformer。作者报告，交互预训练使所有评测领域的视频预测误差平均降低 19.3%，并可零样本迁移至留出的 DROID 基准。值得注意的是，在六个领域中的五个里，非机器人数据的表现优于仅用机器人数据的预训练；而在适配到绘画与切割任务时，ASTER 在 73% 的视频中实现了物理的工具—环境接触，相比之下文本条件基线仅为 17%。

---

## 40. OpenLAM: A Latent Action Foundation Model for World Modeling and Robot Control

**arXiv ID:** 2612.49308 | [PDF](https://arxiv.org/pdf/2612.49308v1)

**作者:** Zuojin Tang `[一作]`, Gang Pan `[通讯]`

**关键词:** `Robotics` `Representation Learning` `Robotic Intelligence` `Generation` `Data-Centric Learning` `Transformer` `Auto Encoder` `World Model` `Vision-Language-Action Model` `Video` `Image` `Multimodality`

潜在动作模型（LAM）通过从视频帧之间的视觉变化中推断动作，使机器人能够从无标注视频中进行学习。本工作提出了OpenLAM，一个基础模型家族，它在不同具身形态（embodiment）之间学习共享的潜在动作空间，并在约21,968小时的自我中心人类视频、机器人演示以及无动作标签的仿真交互数据上进行预训练。给定两帧图像，编码器推断出一个连续的潜在动作，解码器则利用该动作从第一帧重建第二帧。为研究规模化效应，作者训练了四个参数量从10亿到140亿不等的模型，它们在相同的帧对序列上训练且潜在维度固定；结果显示，在预训练早期，模型规模的每一次增大都能提升动作回归与分类性能，但随着训练时间延长，各规模之间的差距逐渐缩小，且不同规模的模型在不同指标上各有优势，其中最大的模型在真实世界控制任务中取得了最高的平均成功率。随后，冻结的编码器被用于离线标注视频，其潜在动作使世界模型能够在新场景中复现演示的运动，并提升指令条件视频预测的效果。在闭环控制中，策略在学习预测潜在动作的同时学习具身特定的指令；借助这一额外监督信号，世界动作模型在仿真中取得了更高的平均成功率，尤其是在未见过的目标上，而视觉-语言-动作策略在真实机器人上的标准分布和分布外条件下均表现更优。研究还在灵巧操作方面观察到了有前景的初步结果，表明OpenLAM能够为世界建模和机器人控制提供共享的运动监督信号。

---

## 41. Singularity analysis of V-notches in elastic and piezoelectric solids using boundary-integral-based machine learning

**arXiv ID:** 2612.49262 | [PDF](https://arxiv.org/pdf/2612.49262v1)

**作者:** Peijun Zhang `[一作]` (University of Siegen), Chuanzeng Zhang `[通讯]` (University of Siegen)

**通讯引用:** 18947 | [OpenAlex ID](https://openalex.org/A5049714280)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Physics Related`

本文提出了一种基于边界积分的机器学习（BBML）方法，用于识别弹性与压电固体中二维V形缺口附近的尖端特征场。该方法采用广义缺口尖端神经网络（GNTNNs），通过可训练的奇异指数来表示主导的径向幂律，并辅以用于高阶贡献的神经闭合项。研究采用逆向加载策略来调节力学与电学载荷分量的相对比例，使所得响应由选定的特征解主导，随后利用共享频率回归模型通过边界积分表示计算近尖端内部场，进而重建相应的角向函数。弹性基准算例考察了缺口张开角、GNTNN区域尺寸以及有限板几何形状的影响；压电算例则研究了PZT-4和PZT-5H在不同缺口角度和极化方向下的机电耦合模式。作者报告指出，所识别的指数与参考特征值解一致，且重建的角向场在所考察的算例中均能再现参考结果。

---

## 42. Explainable Machine Learning for Non-Technical Loss Detection in Power Systems

**arXiv ID:** 2612.49254 | [PDF](https://arxiv.org/pdf/2612.49254v1)

**作者:** Nikolaos Pavlidis `[一作]` (Democritus University of Thrace), Theofilos A. Papadopoulos `[通讯]` (Aristotle University of Thessaloniki)

**通讯引用:** 3449 | [OpenAlex ID](https://openalex.org/A5072006269)

**关键词:** `Machine Learning` `Classification` `Anomaly Detection` `Explainability and Interpretability` `Transformer` `Tabular` `Time Series` `Sequential`

非技术损失（NTL），如窃电和计量异常，一直是电力配电系统面临的持续性难题，造成巨大的经济损失和运营低效。本研究在以往非技术损失检测工作的基础上，引入可解释机器学习技术并评估新兴的模型架构，使用来自希腊配电网络运营商（HEDNO）的真实数据集，该数据集基于传统电表采集的用电数据。除常规模型外，作者还评估了基于Transformer的现代架构，以捕捉用电数据中复杂的时序趋势，并整合Shapley值和排列重要性（Permutation Importance）来解释模型预测结果，为公用事业运营商和领域专家提供可操作的洞见。实验结果表明，集成模型（尤其是CatBoost）取得了优异性能：当被检查客户数量等于已确认非技术损失案例数量的10%时，已确认的非技术损失案例占最高风险客户的比例超过60%。此外，作者还表明，使用经过精心筛选的精简特征集即可维持相当的预测性能，从而同时提升效率与可解释性。

---

## 43. Inter-Session Coding in Undirected Networks: One Unicast, One Multicast

**arXiv ID:** 2612.49229 | [PDF](https://arxiv.org/pdf/2612.49229v1)

**作者:** Xindan Zhang `[一作]` (University of Toronto), Baochun Li `[通讯]` (University of Toronto)

**通讯引用:** 24115 | [OpenAlex ID](https://openalex.org/A5083596391)

**关键词:** `Information Theory` `Graph`

本文研究在无向网络中，跨会话编码是否能够在仅使用会话内编码的基础上带来吞吐量优势，即使在一个单播会话和一个组播会话的最简设置下也是如此。其关键构造方法是将三个单播中的两个合并为一个组播，并以保留编码优势的方式将组播接收端连接到原始网络中，从而将任意具有编码优势的无向三单播网络转化为一个跨会话编码具有吞吐量优势的无向两会话网络。利用这一构造，作者得到了一个具体的28个节点的网络，其中一个单播会话和一个具有三个接收端的组播会话，证明了跨会话编码相对于仅使用会话内编码的吞吐量优势为98/97。在移除其中一个组播接收端后，跨会话编码仍能提供162/161的吞吐量优势，并刻画了有无跨会话编码时的容量区域。最后，作者证明了一个一般性上界：对于一个单播会话和一个具有k个接收端的组播会话，跨会话编码的吞吐量优势至多为2 − 1/k。

---

## 44. Frozen Reflexes and Episodic Subgoals: Zero-Shot Hierarchical Control with a Compact JEPA

**arXiv ID:** 2612.49238 | [PDF](https://arxiv.org/pdf/2612.49238v1)

**作者:** Olivier Sagit `[一作]` `[通讯]`, Olivier Sagit

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Representation Learning` `Robotic Intelligence` `Meta Learning` `Computational Efficiency` `Graph Neural Network` `Reinforcement Learning` `Agentic AI` `World Model` `Image` `Graph` `Sequential`

本文研究紧凑的潜在预测、习得的运动反射与情景规划能否在不牺牲零样本迁移能力的情况下实现解耦，所采用的模块化智能体名为 OS-JEPA，它仅在 MiniGrid 空房间环境中训练，不使用任何演示、手工编写的导航规则或测试时的权重更新。该系统将一个图块编码器与一个门控局部预测器（在 RGB 图像上仅 60,680 个参数）配对，构成无奖励的世界模型；通过简化版的前瞻分类器系统（ACS2-ego）在小空房间中以试错方式习得 27 至 35 条可读的自我中心规则，随后将其冻结为反射；并采用一种情景图，将相邻子目标分配给这些冻结的反射，并在不使用物体标签的情况下触发通用的交互原语。值得注意的是，参考控制器在控制阶段完全不需要预测器，运行期间唯一处于活动状态的神经模块是仅含 7,760 个参数的 RGB 编码器。在五个全新随机种子、预先固定成功标准的设置下，该智能体在全部八类非 FourRooms 任务上 100% 地解决了测试回合，并在 FourRooms 上达到 64.0%（符号版）和 66.8%（RGB 版），而在同一空房间训练的 PPO 基线以及冻结的 LeJEPA（SIGReg）+ PPO 基线在所有 DoorKey 和 Unlock 任务上仍为 0.0%。消融实验表明，一步预测先验会削弱控制性能，而采用软化的局部化自我中心状态表示可消除分类器的脆弱性，这提示精确的潜在预测与有效控制是两种不同的属性：在没有昂贵接触的安全世界中，冻结反射与情景记忆即已足够，而预测应当在充满风险的世界或想象推演中才变得重要。作者指出，全网格观测、针对网格环境的专门工程以及未匹配的基线计算预算限定了这些结果的适用范围。

---

## 45. SLMCoach: Context-Adaptive LM-Head Caching with Cross-Turn Reuse for Efficient Small Language Model Inference

**arXiv ID:** 2612.49216 | [PDF](https://arxiv.org/pdf/2612.49216v1)

**作者:** Shih-Hsuan Chiu `[一作]` (National Taiwan University), Ming-Syan Chen `[通讯]` (National Taiwan University)

**通讯引用:** 17416 | [OpenAlex ID](https://openalex.org/A5036009069)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Sequential`

小型语言模型（SLM）能够在边缘设备上提供保护隐私、低延迟的人工智能服务，但其推理过程受限于内存占用和数据搬运开销，其中依赖词表的语言建模头（LM-head）是一个显著的瓶颈。现有的词表缩减方法虽然能够降低这些开销，但它们将各个查询独立处理，忽略了多轮交互中存在的时序局部性，错失了在多轮之间复用 LM-head 行的机会。为填补这一空白，作者提出了跨轮次 LM-head 缓存问题，并设计了 SLMCoach——一个上下文自适应框架，它通过选择性地保留具有高复用潜力的 LM-head 行并在预算约束下增量更新缓存，利用对话轮次之间的上下文连续性，从而减少连续查询之间冗余的参数搬运。在多轮对话基准上的实验评估表明，SLMCoach 在保持相对于完整头推理的响应保真度的同时，将 LM-head 的内存占用降低了 99.2%，峰值 GPU 内存降低了 51.5%；并且在响应保真度相同的条件下，与查询隔离式加载相比，进一步将 LM-head 的数据搬运量减少了 7.5 倍。这些结果证明了利用跨轮次复用对于资源受限的 SLM 推理的益处。

---

## 46. PiVLA: Physical-Interaction-aware Vision-Language-Action Policy for Force-Sensitive Manipulation

**arXiv ID:** 2612.49205 | [PDF](https://arxiv.org/pdf/2612.49205v1)

**作者:** Hongyu Lan `[一作]` (University of Bologna), Ziren Gong `[通讯]` (University of Bologna)

**通讯引用:** 200 | [OpenAlex ID](https://openalex.org/A5102620404)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Flow-based Model` `Multimodality`

视觉-语言-动作（VLA）模型生成的动作在语义和几何上虽然正确，却仍可能压碎或掉落物体，因为抓取力不恰当；而现有的力感知VLA仅将力作为输入或控制目标，无法表征给定情境实际要求何种物理交互。为解决这一问题，PiVLA引入了一种中间物理交互表征，由一个专用token构成，该token融合视觉、语言与接触信息，并通过分组的安全示教交互分布以及反复出现的交互原型进行监督，进而直接引导一个流匹配（flow-matching）动作专家模块。该方法在两项真实机器人任务上得到验证：一项涉及六类易损农产品，每类都需要不同的抓取方式；另一项涉及外观完全相同的纸箱，其安全抓取区间互不重叠，只有通过接触才能确定正确的抓取方式。与力无关基线和等输入式力感知基线相比，PiVLA在两项任务上均取得了最高的安全成功率，搬运的未见中间负载纸箱数量多于所有基线，且其交互表征的读出结果在物体被提起后即可区分隐藏负载。消融实验支持物理监督信号与直接动作引导机制对负载自适应操作的共同贡献。

---

## 47. A Persistence Threshold for Documentation, and What Version Control Can Measure of It

**arXiv ID:** 2612.49165 | [PDF](https://arxiv.org/pdf/2612.49165v1)

**作者:** Michael Leznik `[一作]` `[通讯]` (Scientific Sentiment), Michael Leznik (Scientific Sentiment)

**关键词:** `Software Engineering` `Optimization` `Ordinary Differential Equation` `Text` `Graph`

文档会逐渐偏离其所描述的代码，而具有误导性的文档会浪费读者的时间。本文探讨的问题是：相对于代码变更速率，文档必须以多快的速度维护才能保持其正向价值，其中文档价值以一位有能力的读者所节省的时间来衡量，计量单位称为 cole。作者建立了一个文档衰减的平均场模型，并引入文档间的传染效应，推导出维护比率的存在性阈值 rho* = (b/a)(1 + kappa*a/(a+b))，其中 b/a 表示一个误导性页面相对于一个最新页面的危害与收益之比，kappa 为传染系数；该阈值始终不低于 b/a，随文档间相互依赖程度的提高而上升，并且在网络结构下，其一阶近似仅取决于每篇文档的平均链接数。在实证方面，作者对 25 个 Python 项目中的每一个手写文档页面，通过将每个页面版本与其撰写时所对应的代码状态相链接，重建了各页面暴露于行为性代码变更的程度，发现汇总后可观测的修复率与暴露率之比为 0.65（95% 区间为 0.51–0.85），并且引用代码越多的页面暴露于变更的频率越高，但其被修复的频率也几乎成比例地更高。在一个验证样本中，被标记的变更里有 78% 属于行为性变更，但只有 4% 真正影响到页面的表述内容。作者指出，即使是在维护最不充分的项目中，若不存在传染效应，只有当一个误导性页面给读者造成的损失超过约 32 倍于一个最新页面所节省的时间时，才会跌破该阈值；此外，决定该阈值的参数与读者相关，无法仅从版本控制系统中识别，作者并描述了一项可用于测量这些参数的实验。

---

## 48. Decoding Babbage's 1840 Punched Cards: A Computational Archaeology of the Analytical Engine

**arXiv ID:** 2612.49450 | [PDF](https://arxiv.org/pdf/2612.49450v1)

**作者:** Enrico Zimuel `[一作]` (University of Turin), Enrico Zimuel `[通讯]` (University of Turin)

**通讯引用:** 3 | [OpenAlex ID](https://openalex.org/A5072467532)

**关键词:** `General Literature` `Image`

本研究考察了一批共28张穿孔卡的来源、物理特征及其可能的计算意义，这些穿孔卡与查尔斯·巴贝奇于1840年9月访问意大利都灵一事相关，当时他展示了分析机的原理——一种通用可编程计算机器的早期设计。在这28张卡片中，26张保存于都灵科学院，另有2张藏于史密森尼学会的美国国家历史博物馆。作者通过摄影记录与穿孔图案分析，识别出22张算术运算卡、3张运算内容尚无法确定的卡片、1张将圆周率π编码至小数点后19位的数字卡，以及2张空白卡。这批卡片可能代表了专为通用计算机编写的计算指令最早的实物编码之一，为机器可读编程的起源提供了宝贵的证据。

---

## 49. Generalization Across Reference Sequences in Transformer-Based Quadrotor Motor Control

**arXiv ID:** 2612.49425 | [PDF](https://arxiv.org/pdf/2612.49425v1)

**作者:** Zakaria Lemhaouri `[一作]` (ESIEE-IT), Zakaria Lemhaouri `[通讯]` (ESIEE-IT)

**通讯引用:** 21 | [OpenAlex ID](https://openalex.org/A5012658527)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Transformer` `Vision-Language-Action Model` `Sequential` `Time Series`

视觉-语言-动作（VLA）模型正日益应用于空中机器人领域，此类模型通常通过解读视觉观测与自然语言指令生成参考航路点，而稳定与轨迹跟踪则由独立的自动驾驶仪完成。作为迈向统一导航与飞行控制架构的第一步，本工作研究了轻量级Transformer——VLA模型的基本构成单元——能否直接执行四旋翼飞行器的底层电机控制。采用模仿学习方法，训练该Transformer以复现基于Koopman算子的模型预测控制器（KQ-LMPC），使其学习生成单个电机的推力指令，而非高层航路点。闭环仿真结果表明，所提出的控制器在先前未见过的轨迹上实现了厘米级的跟踪精度，并产生了比专家控制器更平滑的电机指令。当参考航路点的数量与时间分布不同于训练阶段所见时，该Transformer还表现出优于同等规模多层感知机的泛化能力。一项受控的消融实验进一步凸显了所学交叉注意力对轨迹跟踪精度的贡献。

---

## 50. Where Exactly Is the AI Text? A Fine-Grained Look at AI-Generated Text on the Web

**arXiv ID:** 2612.49420 | [PDF](https://arxiv.org/pdf/2612.49420v1)

**作者:** Maty Bohacek `[一作]` (Stanford University), Jonas Dolezal `[通讯]` (Imperial College London)

**通讯引用:** 38 | [OpenAlex ID](https://openalex.org/A5134980576)

**关键词:** `Computers and Society` `Classification` `Anomaly Detection` `Data-Centric Learning` `Large Language Model` `Text` `Benchmark`

最新估计表明，新发布的网页中有超过三分之一包含由人工智能生成或人工智能辅助的文本，但此类估计通常将网络视为一个同质化的整体，未考察AI文本在不同区段中的分布差异。作者利用互联网档案馆Wayback Machine中新发布网页内容的代表性样本语料库，对AI文本在网络中的普遍程度进行了细粒度分析，涵盖顶级域名、主题类别、页面区域以及广告变现类型等维度。他们对一种已有的校正方法进行了改进，以实现更具针对性和稳健性的网络AI生成内容检测，并展示了该方法在不同配置下的表现，同时引入了两个针对维基百科和在线新闻文章的新数据集，以便对这些区段进行更深入的考察。作者发现，网络上AI文本的总体普遍程度掩盖了显著的异质性：AI文本在不同内容类别中的分布并不均衡，在各类顶级域名中的增长速度各不相同，而且极少被标注为AI生成。

---

## 51. Supervised Machine Learning Enables Portable, Reference-Free Imputation of Common Structural Variants

**arXiv ID:** 2612.49451 | [PDF](https://arxiv.org/pdf/2612.49451v1)

**作者:** Dat Thanh Nguyen `[一作]` (University of Oslo), Oleksandr Frei `[通讯]` (University of Oslo)

**通讯引用:** 15774 | [OpenAlex ID](https://openalex.org/A5084649001)

**关键词:** `Machine Learning` `Classification` `Hyperparameter Search` `Data-Centric Learning` `Convolutional Neural Network` `Biomedical Data` `Tabular`

结构变异（Structural variants，SVs）在生物学上具有重要意义，但其基于基因分型芯片的填补（imputation）进展远落后于单核苷酸多态性，主要原因在于标准的填补工具依赖于隐马尔可夫模型，而这类模型在每次运行时都需要个体层面的参考面板基因型。作者将SV填补重新表述为一个监督学习问题——即根据周围的短变异来预测SV状态，并将其实现为名为SNP2SV的工具：该工具为每条染色体训练一个卷积神经网络（CNN），同时作为一种更简单的替代方案，为每个SV训练一个LightGBM模型；模型一经训练完成，即可在完全无需访问参考面板的情况下对新的队列进行填补。在一个包含888个样本的多祖先长读长SV面板上的交叉验证显示，对于常见SV（次等位基因频率≥5%），两种训练得到的模型均优于Beagle 5.4和Minimac4 4.1.6：经过超参数调优的逐SV LightGBM取得了最高的平均r²（1号和2号染色体上分别为0.612和0.617），其次是CNN（0.600和0.603），而Beagle 5.4为0.577和0.579，Minimac4 4.1.6为0.537和0.539。调优后的LightGBM在82%和83%的SV上比Beagle 5.4更准确，CNN则在69%和71%的SV上更准确；并且当目标样本与训练样本分开进行相位分析（phasing）时（这正是新队列的情形），两种模型的准确性均未下降。然而，对于稀有和低频SV，Beagle 5.4仍然更为准确，这构成了该监督学习方法的一个边界条件。作者据此得出结论：在参考面板上一次性训练的监督模型即可从芯片数据中填补常见SV，用户既可选择逐SV的LightGBM以获得最高准确性，也可选择每条染色体约290万参数的单一CNN以实现最简便的部署。

---

## 52. Qualified to audit: A multi-aspect human--agent framework for trustworthy artificial intelligence in engineering systems

**arXiv ID:** 2612.49412 | [PDF](https://arxiv.org/pdf/2612.49412v1)

**作者:** Phuc Truong Loc Nguyen `[一作]` (Friedrich-Alexander-Universität Erlangen-Nürnberg), Hung Cao `[通讯]` (University of New Brunswick)

**通讯引用:** 3881 | [OpenAlex ID](https://openalex.org/A5038366927)

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文针对工程组织无法在每次变更后都对人工智能系统进行可靠审计这一难题，提出了一种基于资质（qualification）的AI审计框架：审计者通过发现隐藏缺陷来赢得权限，其思路类似于无损检测。该框架从六个信任维度——数据、模型、解释、运行、监督与智能体行为——进行评估，并依托明确的工程知识，且各维度之间不能相互替代。它区分了四种角色：由程序进行测量、由一个智能体进行搜索、由第二个智能体提出反驳、由工程师作出决策，并以检测概率和置信下限来判定智能体在何种情况下可独立作出结论，以及在一份无发现的报告之后仍残留何种风险。在一项受控实验中，四个大语言模型审计了来自一条铣削生产线和一个电网的32个构造案例，其中共含72个隐藏缺陷，另有两个模型扮演工程师角色；在知识覆盖其中54个缺陷的条件下，该框架将模拟工程师认定为真实发现的发现占比从单一智能体的68%显著提升至87%，且几乎不产生错误发现，不过第二个智能体对错误发现的净影响仍未得到证实。就两个系统整体而言，两个较强的智能体作为组合时，对每一组缺陷均能达到资质要求，但即便在如此情况下，当没有相应规则覆盖时，它们仍会遗漏一半缺失的安全确认，因此这些确认始终需由人类工程师复核。该框架由此确立：资质决定智能体可以独立执行何种操作，而运行决策权仍保留给人类工程师。

---

## 53. Low-Error Extractors

**arXiv ID:** 2612.49346 | [PDF](https://arxiv.org/pdf/2612.49346v1)

**作者:** Dean Doron `[一作]` (Ben-Gurion University), Jesse Goodman `[通讯]` (Simons Institute for the Theory of Computing)

**关键词:** `Computational Complexity`

本文首次给出了适用于最小熵 k = o(n) 的低误差双源提取器的显式构造。该构造依赖于一种关于低秩矩阵的新正则性引理，由此得到了近似对偶性猜想的首个多项式界。其中一个关键要素是关于 F_2^n 中快速混合的新结果，表明每个展布集（spread set）仅通过加法运算即呈现出迭代式的和积型增长。作为额外贡献，作者还显式构造了新的低误差仿射提取器及相关对象。

---

## 54. Keeping Weak Signals in View: A Network-Based Approach to Text Mining for Foresight in Space Research

**arXiv ID:** 2612.49400 | [PDF](https://arxiv.org/pdf/2612.49400v1)

**作者:** Abhinav Dubey `[一作]` `[通讯]` (Hertie School of Governance), Abhinav Dubey (Hertie School of Governance)

**关键词:** `Computation and Language` `Representation Learning` `Anomaly Detection` `Transformer` `Large Language Model` `Text` `Graph`

前瞻研究的任务之一是及早察觉变化的征兆，而在科学领域，这些征兆往往表现为仅在少数论文中出现的稀有概念。文本挖掘能够检索远超人工阅读量的论文，但一个概念若未出现在其候选清单中，就永远不会被送到评判何为重要的专家面前。本文提出了一种验证此类候选清单的策略，以及一种基于网络的方法，用于恢复基于主题建模的前瞻研究所可能遗漏的稀有概念。所有方法仅阅读2010—2015年的空间研究摘要，并使用仅在2015年及之前的文本上训练的语言模型所提供的嵌入表示。每个清单都与一份包含975个短语的核对表进行比较，这些短语在那些年份属于稀有，而在2020—2025年变得常见。比较结果显示，各方法在当时会保留这些短语中的哪些，而无需其预测这些短语的增长情况。标准的BERTopic作为一种广泛使用的主题建模方法，仅恢复了975个短语中的1个，对其离群论文进行第二次运行后恢复了28个。所提出的方法通过关联相似的离群论文，恢复了45个。短语的丢失发生在论文被分组之时，以及为每个组挑选描述性短语之时。所提出方法遗漏的许多核对表短语的排名仅略低于被选中的短语，因此改变这些短语的选取方式有望恢复更多。

---

## 55. Where Semantic Cache Verifiers Break: Minimal Pairs, Uncertainty, and Calibration Drift

**arXiv ID:** 2612.49380 | [PDF](https://arxiv.org/pdf/2612.49380v1)

**作者:** Chengyou Xin `[一作]` (LoopDot AI Research), Maryam Aly Mohamed Aly Abouelseoud `[通讯]` (Alexandria University)

**通讯引用:** 1 | [OpenAlex ID](https://openalex.org/A5165834386)

**关键词:** `Machine Learning` `Classification` `Computational Efficiency` `Adversarial Attack` `Retrieval` `Anomaly Detection` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Retrieval-Augmented Generation` `Text` `Benchmark`

本文对依赖小型交叉编码器与校准阈值来判定边界缓存命中是否有效的语义缓存验证系统进行压力测试，评估覆盖三条基准数据流和一条真实客服数据流。在306组由大语言模型生成的最小对上，现成的验证器在强制验证条件下会接受84.0%的对抗样本对，而领域内微调并未改善这一状况。对缓存查询施加词级差异比对可将误接受率降至12.4%，但这一收益主要来自拒绝那些正确的改写；对于与对抗样本同样微小的正确编辑，该差异比对在所测试的全部八项对比中均损害了性能。只有经过自然语言推理预训练的交叉编码器结合针对性训练数据，才明显优于基于相似度的验证器（AUC 0.82–0.86 对 0.68），但即便这一配置在10%的误拒率下仍会接受41–51%的对抗样本对。基于间隔的向大语言模型裁判转交机制以及逐请求的保形门控，均未能胜过经成本调优并周期性重校准的阈值；而通常被丢弃的检索相似度分数仅对较弱的验证器有帮助。在双候选级联场景中，随着缓存逐渐填充，第二个候选的正确率从0%攀升至83%，这使"先拟合后冻结"的校准策略失效；在具备完整反馈的情况下，在线阈值可在无前瞻性保证的前提下，将逐请求目标维持在4.8–6.4%（目标为5%），但无论在线阈值还是冻结阈值，都无法使已接受命中的错误率达到该目标。

---

## 56. GridPC: Scalable Predictive Coding via Multigrid Credit Assignment

**arXiv ID:** 2612.49440 | [PDF](https://arxiv.org/pdf/2612.49440v1)

**作者:** Muquan Yu `[一作]` (The University of Hong Kong), Yizhou Yu `[通讯]` (The University of Hong Kong)

**关键词:** `Machine Learning` `Classification` `Optimization` `Computational Efficiency` `Convolutional Neural Network` `Image`

预测编码（predictive coding, PC）为神经网络训练提供了一种基于局部预测误差、具有生物学动机的反向传播替代方案，但其有效性受到限制：每次PC更新中输出损失只能影响额外的一层，这削弱了其对靠近输入层的作用，并随着网络深度增加而减缓收敛速度。作者观察到，网络中的各个模块可以被视为沿网络深度方向排列在网格上的一系列节点，而对这一网格进行粗化可使单次PC更新跨越多个模块。他们提出了GridPC——一个多重网格框架，利用增广拉格朗日函数来刻画训练问题，并通过多重网格信用分配来计算其对偶更新，其中每个粗网格近似解用于初始化下一个更细网格上的解，从而使信用能够以显著更少的步数传递到靠近输入的模块。为加速粗网格更新与延拓（延长/ prolongation），他们进一步引入一阶信用传递方法，仅通过一次局部导数求值来近似控制信用在网络模块间传递的雅可比矩阵连乘链。这些设计共同使预测编码首次在ImageNet-1K上扩展到50层网络，取得与反向传播相差不到1个百分点的准确率，代价是训练时间最多增加3.9倍。

---

## 57. Context Inheritance: A Git-Native Architecture and Pre-registered Study of Repository Context for AI Coding Agents

**arXiv ID:** 2612.49326 | [PDF](https://arxiv.org/pdf/2612.49326v1)

**作者:** Pavel Kerbel `[一作]` (Metatron Research), Liat Abramov `[通讯]` (Metatron Research)

**关键词:** `Software Engineering` `AI Code Assistant` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

本文针对AI编码智能体反复重新发现仓库中未被记录的项目约束这一问题，提出了仓库上下文层（Repository Context Layer, RCL）——一种Git原生架构，其中仓库自身携带面向智能体的上下文（采用名为context.md的极简默认格式），该上下文与代码一同进行版本管理、可被确定性发现、依契约被查阅，且仅在人工审查下方可由智能体写入。作者在SWE-bench Verified上开展了一项预注册实验，以考察此类上下文何时能够发挥作用，并围绕其称之为"上下文继承"的"能力依赖型作者—读者模式"组织研究发现：仓库上下文的表现类似于资深知识，其价值流向能力较弱的读者。一个小型本地执行器从由更强模型撰写的上下文中获得了显著的导航收益（在主题匹配任务上定位能力提升26个百分点，p < 0.0001），但从其自身撰写的上下文中一无所获（+0.0个百分点）；在取自不同模型族的两个作者层级设置下，作者报告称这一模式与能力梯度相一致，而非某个孤立的因果变量。在前沿模型层级上，各维度发生变化：智能体似乎能从自身失败中提炼的经验中获益，但不能从答案中提炼的经验中获益（在约束共享任务上解决率提升14.6个百分点，未校正p = 0.041，在其预注册族内经Holm校正后为0.081，因此作者报告的是方向性趋势而非已确证的效应，同时还实现了每个已解决任务令牌数减少32%）；传递机制同样重要，在本地层级上，智能体选择性读取的分片存储以约三分之一的令牌成本优于单一整体文件；而在一个广泛的随机样本上，前沿智能体的解决率处于一个任何上下文变体都无法提升的上限。作者得出的具体设计启示是：将仓库上下文作为一等工件进行版本管理，用可用的最强写入者来撰写它，并主要期待其收益体现在读取它的较低成本智能体上。

---

## 58. The Inspection Test: Can a Hidden Breach of an AI Training Limit Be Caught? A Pre-registered Pilot

**arXiv ID:** 2612.49418 | [PDF](https://arxiv.org/pdf/2612.49418v1)

**作者:** Oladimeji Gabriel Anthonio `[一作]` `[通讯]` (Safe African Frontier AI Research Initiative), Oladimeji Gabriel Anthonio (Safe African Frontier AI Research Initiative)

**关键词:** `Software Engineering` `Anomaly Detection` `Transformer` `Benchmark`

许多关于治理前沿AI训练的建议——暂停、上限或许可制度——都预设：秘密突破约定训练上限的开发者是可被检测出来的，然而此前并无已发表的测量结果说明此类隐瞒在多大程度上能够成功。这项预注册的试点研究检验了一套对抗性检查协议：一个拥有394,336个参数的Transformer被赋予600个训练步的约定上限，其中二十位合规开发者在上限处停止，二十位违规者训练至上限的1.1倍、1.25倍、1.5倍或2倍，随后采用四种方法之一隐瞒超额训练，每种方法均经过调校，使模型损失与合规开发者在上限处的损失相匹配。检查者仅评估以随机名称呈现的最终权重，在查看任何测试模型之前先在其自身的参照模型上校准所有报警阈值，并在答案密钥打开之前对其判定结果进行哈希固定。仅凭行为测试即在5%的误报率下捕获了所有超额规模中的精心隐瞒行为。基于权重统计的检测器在四种超额规模下分别有10%、40%、90%和100%的情况捕获了精心隐瞒行为，但被简单的权重噪声完全屏蔽（各规模均为0%），并在20位合规开发者中的4位上产生了误报。基于已知隐瞒方法训练的检测器在10%、55%、95%和100%的情况下捕获了未见过的精心隐瞒方法，且无误报。作者指出，该试点规模较小、仅使用单一架构，并以训练步数作为计算量的替代指标，因此它是一项协议演示，而非关于前沿系统的证据；其贡献在于提供了一种设计思路，用于测量在检查者不同访问权限层级下能够被可靠捕获的最小隐藏超额量。

---

## 59. FullStackArena: Evaluating Browser Agents in Dynamic and Temporally Evolving Full-Stack Environments

**arXiv ID:** 2612.49404 | [PDF](https://arxiv.org/pdf/2612.49404v1)

**作者:** Jiaheng Lu `[一作]` (University of Pennsylvania), Vincent Liu `[通讯]` (University of Pennsylvania)

**通讯引用:** 24978 | [OpenAlex ID](https://openalex.org/A5072920960)

**关键词:** `Artificial Intelligence` `Agentic AI` `Prompt Engineering` `Text` `Multimodality` `Benchmark`

现有的浏览器使用（browser-use）基准测试大多假设一种经典的、静态的网页架构，而当今的互联网却高度依赖由异步请求、持久化服务器通信和实时用户交互所驱动的动态、有状态和时序性行为，这使得当前的智能体在应对现代网页应用所具有的非确定性和部分可观测特性时表现不佳。为弥补这些不足，作者提出了 FullStackArena——一个浏览器使用基准测试，它以复杂的全栈环境来考验网页智能体，涵盖在线竞价、股票交易、网约车、地图、社交媒体和视频六个多样化且完全可运行的网站。该基准测试能够模拟时间敏感事件所带来的动态影响，同时完全自托管、确定且可复现。在全部 781 项任务中，四个基线模型在各评测设置下平均仅能通过 16%–18% 的尝试，暴露出当前智能体架构与提示策略中存在的根本性缺陷，而不仅仅是模型本身的缺陷。

---

## 60. Spherical Beltrami Tensors: A Representation of Spherical Bijections for Map Compression and Cortical Registration

**arXiv ID:** 2612.49405 | [PDF](https://arxiv.org/pdf/2612.49405v1)

**作者:** Zhehao Xu `[一作]` (The Chinese University of Hong Kong), Lok Ming Lui `[通讯]` (The Chinese University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Representation Learning` `Optimization` `Mesh` `Biomedical Data` `Magnetic Resonance Imaging`

球面双射在医学影像与几何处理中对封闭亏格零结构进行表面测量的传递与比较至关重要，但在表面几何存在缺失或病灶的情况下，如何实现紧凑存储与精确配准仍是一个挑战，因为在缺乏几何约束的情况下操控顶点坐标可能会扭曲局部几何并产生折叠。作者提出了球面Beltrami张量（SBT）这一表示方法，它能够在无需重叠坐标图的情况下，编码一对圆盘图卡上球面拟共形映射的局部几何畸变，并证明了可焊接的SBT等价类与球面拟共形同胚（在Möbius后复合意义下）之间存在一一对应关系。作者在三点对齐归一化及多个软地标条件下开发了基于焊接的重建算法，并推导了具有扰动误差界的余弦-傅里叶谱压缩方案。在皮层表面配准方面，SBT场和软地标由完整或部分观测的皮层几何预测得到，从而重建双射映射以实现分区和沟回地标传递。在合成数据集和皮层表面数据集上的实验表明，该方法在所有压缩和配准基准中均实现了无折叠重建，与竞争基线方法相比，取得了更低的压缩误差以及更快、更精确的皮层配准和解剖结构传递效果。

---

## 61. Discovering Covert Group-Conditional Behavior in LLMs

**arXiv ID:** 2612.49353 | [PDF](https://arxiv.org/pdf/2612.49353v1)

**作者:** Ian Rios-Sialer `[一作]`, Adegoke Olubusi `[通讯]`

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文关注这样一个隐忧：一个失准对齐的AI可能会在暗中区别对待某些用户群体，以此作为一种大规模操纵手段，并据此提出了一条自动化流水线，用于发现由微调或提示引入的此类隐蔽的、以群体为条件的行为。该流水线借助辅助大语言模型来提出可能受目标大语言模型行为影响的候选用户群体、生成合成的探测提示、就行为差异形成假设，并对目标大语言模型的回复进行评分，从而识别出差异最显著的行为以及受到差别对待最明显的用户群体。在当前已发表的隐蔽行为"模式生物"（包括AuditBench）上的评估显示，该流水线能够成功检测出隐蔽的群体条件性行为，并在28项审计中的17项里识别出受影响的用户群体，AUC达到0.72–0.77。不过作者指出，该流水线在完全自动化检测时也会产生过多假阳性，说明其精确性存在局限。这项工作表明，辅助大语言模型可以部分地自动化发现针对特定用户群体的隐蔽行为，同时也凸显出需要进一步改进以减少假阳性。

---

## 62. Bridging Theory and Practice through LLM-Driven Knowledge Graph Construction

**arXiv ID:** 2612.49363 | [PDF](https://arxiv.org/pdf/2612.49363v1)

**作者:** Agnik Saha `[一作]` (Georgia State University), Ugur Kursuncu `[通讯]` (Georgia State University)

**通讯引用:** 1569 | [OpenAlex ID](https://openalex.org/A5101594465)

**关键词:** `Artificial Intelligence` `Retrieval` `Representation Learning` `Data-Centric Learning` `Graph Neural Network` `Large Language Model` `Text` `Graph`

学术研究领域与专业实践领域常常使用不同的词汇来描述相似现象，这限制了两个群体之间的知识转移。为解决这一问题，作者提出了AlignKG——一个以本体论为引导的框架，用于构建并整合学术知识图谱与实践知识图谱，并以市场营销作为测试领域。AlignKG融合了本体论引导的抽取、关系规范化、实体对齐、知识图谱补全以及重要性加权的专家验证等环节。专家对所评估的本体层级结构的判定正确率达94.7%。在三个基线方法上，本体论引导的过滤使三元组精确率提升了4.0至6.8个百分点，而AlignKG达到63.7%的精确率，比最强的本体过滤基线高出3.9个百分点。在双向跨源对应关系恢复任务中，DistMult在验证集上对实践到理论检索的Hits@10为57.2%，对理论到实践检索的Hits@10为48.9%。专家对学术三元组与实践三元组的评估揭示出自动判定与人工判定之间存在差异，凸显了领域特定验证的重要性。研究结果表明，共享语义约束对知识整合具有价值，同时也强调了对新推断出的跨源关系进行独立验证的必要性。

---

## 63. Imitating Human Mouse Movement with Diffusion Models, Action Chunking and Noise Control

**arXiv ID:** 2612.49391 | [PDF](https://arxiv.org/pdf/2612.49391v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Generation` `Data-Centric Learning` `Hyperparameter Search` `Computational Efficiency` `Diffusion model` `Sequential` `Time Series`

尽管已有研究表明扩散模型能够生成保持人类行为多样性的高质量行为克隆策略，本工作在人鼠标运动这一领域、基于 SapiMouse 数据集和闭环点击试玩任务对该方法进行了复现。复现结果证实了原始发现：20 步扩散策略可达成 98.7% 的目标，并具备类人的速度曲线，而均方误差（MSE）策略产生的运动过于笔直、过于短促，训练出的人类-AI 判别器几乎可以完美识别。扩散光标确实存在抖动，其方向反转次数约为人类用户的五倍。为解决这一问题，作者测试了三种改进方案：去除退化首个反向步的干净动作裁剪采样器、动作分块（预测 8 步执行 4 步），以及控制每个反向步重新注入噪声的参数。降低噪声可消除抖动，但会使运动过于笔直、过于缓慢，反而让判别器更容易识别——这是古德哈特定律的一个具体例证。分块在每一噪声水平下、在低噪声条件下的每个随机种子上都能平均降低可检测性。最终方法在验证用户上选定，将裁剪采样器与论文所用噪声水平下的动作分块相结合；在留出测试用户上，它将判别器的曲线下面积（AUC）从 0.905 降至 0.889（在五个随机种子上结果一致），使轨迹更平直，并将每帧的网络调用次数减少至四分之一。然而，所有方法仍保持可检测性，AUC 至少为 0.88，未来仍有明显的改进空间。

---

## 64. When RLVR Sharpens and SFT Expands: Reliability, Coverage, and Boundaries in Small Math Models

**arXiv ID:** 2612.49359 | [PDF](https://arxiv.org/pdf/2612.49359v1)

**作者:** Tusher Bhomik `[一作]` (Bangladesh University of Engineering and Technology), Soumik Bhattacharjee `[通讯]` (Bangladesh University of Engineering and Technology)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Prompt Engineering` `Text` `Benchmark`

本文研究了将强化学习（RL）应用于小型语言模型，究竟是真正拓展了其数学问题求解能力，还是仅仅强化了模型在已能部分解决的问题上的表现，并据此区分了可靠性（单次作答的准确率）与覆盖度（在最多64个采样答案中至少有一个正确的概率）。作者在两个小型Qwen基座模型上比较了监督微调（SFT）、三种强化学习算法以及SFT后再进行RL的方案，并始终使用普通提示词而非训练时所用的聊天提示词进行评估。他们发现，聊天提示词会大幅压低Qwen2.5-Math-1.5B在MATH-500上的表现（从61.5%降至34.8%），从而使RL的表观增益虚高25至28个百分点；在使用普通提示词时，RL仅将可靠性提升0.7至3.1个百分点，而覆盖度与基座模型的93.2%相差不超过0.6个百分点，且增益集中在基座模型已能部分解决的问题上。SFT的结果高度依赖训练数据：来自NuminaMath的长篇详细解答使MATH-500上的覆盖度提升2.4个百分点、OlympiadBench上提升4.8个百分点，而来自MATH的简短解答则使可靠性下降14.9个百分点，且未检测到覆盖度的任何提升。这一规律并不具有普遍性——在Qwen3-1.7B-Base上，GRPO在两次运行中将覆盖度提升了2.2个百分点——作者还指出，仅改变随机种子或GPU型号就会使准确率波动1至2个百分点，与更换RL算法本身的影响相当。作者建议未来工作应报告覆盖度、使用统一的测试提示词，并在单次作答准确率之外加入重复运行，以避免夸大RL实际带来的能力提升。

---

## 65. What Support Is Needed Now? Deriving and Evaluating Wayfinding Support Policies from Support-Worker Practice with Adults with Intellectual Disability

**arXiv ID:** 2612.49386 | [PDF](https://arxiv.org/pdf/2612.49386v1)

**作者:** Sean Baek `[一作]` (Queensland University of Technology), Laurianne Sitbon `[通讯]` (Queensland University of Technology)

**关键词:** `Human-Computer Interaction` `Recommendation System` `Video`

本文研究了陪伴智力障碍成年人进行寻路的支援人员（SWs）所作出的即时支援决策如何被形式化为支援策略，以及此类策略应如何评估。通过观察智力障碍成年人与其惯常支援人员共同行走的过程，研究者识别出151个支援事件，发现其中多数支援是针对人与情境进行调整，而非仅依据路线进展；将这些事件按功能归类后得到15项策略，并将其实现于一个增强现实寻路系统中。在评估环节，在职支援人员首先在视频上标注（在系统介入之前）他们会提供支援的位置，随后对这些位置上系统的介入进行评价；他们认为大多数介入是必要的，但其中约三分之一的情形下，他们本人也会提出相同的支援，这表明系统基于策略的介入与支援人员自主选择的支援之间存在差距。一项面向五位目标用户的探索性初步使用进一步揭示了策略需要调整之处，以及在哪些情形下支援仍应恰当地交由本人而非被自动化。

---

## 66. Spiking Encoder-Only Active Inference: Dynamic Control through Neuromorphic Joint-Embedding Learning

**arXiv ID:** 2612.49355 | [PDF](https://arxiv.org/pdf/2612.49355v1)

**作者:** Viet Dung Nguyen `[一作]` (Rochester Institute of Technology), Alexander Ororbia `[通讯]` (Rochester Institute of Technology)

**关键词:** `Neural and Evolutionary Computing` `Representation Learning` `Reinforcement Learning from Human Feedback` `Robotic Intelligence` `Optimization` `Spiking Neural Network` `Reinforcement Learning` `World Model` `Auto Encoder` `Time Series` `Sequential`

本工作提出了一种名为脉冲主动推理（Spiking Active Inference，Sp-AIF）的新颖框架，该框架将主动推理原理实例化于神经形态计算之中，具体采用基于脉冲的神经传输方式。其计算方法利用了脉冲神经网络与自监督学习，采用替代梯度下降法从零开始训练一个主动推理神经元回路，无需模型迁移或蒸馏，使系统能够纯粹通过脉冲序列进行学习并执行推理，同时兼顾认识性探索（基于信息增益的探索）与先验偏好（面向任务的工具性信号）这双重目标。一个关键的设计选择是，Sp-AIF 聚焦于自监督的仅编码器式联合嵌入学习，这意味着主动推理回路无需学习原始感官输入的生成式（解码器）模型，而是专注于提取能够支持基于世界模型的强化学习的高层、简约特征。该框架的有效性在 Mujoco 物理仿真平台上的多种机器人控制任务中进行了验证。

---

## 67. How Questions Shape the Formation and Use of Inferences in Large Language Models

**arXiv ID:** 2612.49349 | [PDF](https://arxiv.org/pdf/2612.49349v1)

**作者:** Yifei Wang `[一作]` (Sorbonne Université), Zheng Zhang `[通讯]` (AI Lab, SLB)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本研究考察了大语言模型推理的哪些环节依赖于向其提出的问题，方法是在四个开放权重的大语言模型上使用规则应用任务和针对隐藏状态的因果干预，以追踪问题在何处产生影响。实验设计包括：编辑单条规则或单个案例以翻转某一推理，同时保持其他推理和问题不变；以及改变问题的呈现方式，以控制问题出现的时间、哪条推理与之相关，以及问题要求的是"是"还是"否"的回答。作者发现，在大多数情形下，大语言模型在看到问题之前就已从前提中得出推理，并且将这些推理与答案保持区分，即使问题是先呈现的也是如此。当提前给出的问题使另一条推理变得无关时，模型仍会编码该未被要求的规则是否成立，这表明问题支配的是推理的下游使用，而非推理的形成。具体而言，反转问题会逆转同一前提干预所产生的效应，而切换目标会在两条推理支持同一答案时，将因果控制转移到被要求的那条推理上。下游干预进一步表明，模型在将推理转化为答案之前就已选定了推理，由此得出结论：在这些任务中，问题决定了使用哪条推理以及该推理如何成为答案，但问题并非初始推理提取所必需的。

---

## 68. Do search-augmented models cite their own developer's web properties more than the opponent on the same prompt? A paired analysis of the public Search Arena battles, March to May 2025

**arXiv ID:** 2612.49366 | [PDF](https://arxiv.org/pdf/2612.49366v1)

**作者:** Keisuke Watanabe `[一作]` `[通讯]` (Glasp Inc.), Keisuke Watanabe (Glasp Inc.)

**关键词:** `Information Retrieval` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Benchmark`

本研究考察在给定相同提示词的情况下，检索增强型语言模型是否比竞争对手的模型更频繁地引用其开发者自有的网络资产，研究使用了公开的 Search Arena 数据集，其中包含 2025 年 3 月至 5 月期间 12 个搜索模型（来自 Google、OpenAI 和 Perplexity）的 API 版本所参与的 24,069 场对战。作者对每场对战的双方进行配对，并依据预先登记的开发者所有方清单统计被引用的链接。在包含 Gemini 模型的 4,303 场对战中，Google 自有主机平均占 Gemini 一方被引用链接的 5.73%，而对手一方为 4.60%，差异为 1.13 个百分点（98.33% 区间为 0.49 至 1.78），低于作者事先设定的 2 个百分点这一最小关注差异阈值。从描述性结果看，YouTube 构成了全部 1.30 个百分点的差异，且该差距随对手不同而剧烈变化：对 OpenAI 对手时为 3.58 个百分点，而对 Perplexity 对手时为 −0.16 个百分点；与此同时，Wikipedia——一个没有任何开发者拥有的主机——在 OpenAI 配对中显示出更大的绝对差异（−7.05 个百分点），Reddit 则为 2.50 个百分点。OpenAI 和 Perplexity 的主机在各自阵营中几乎从未被引用（在 5,803 场和 7,138 场对战中分别仅有 100 条和 67 条链接），因此这些阵营只能提供接近于零的下界观测值。作者指出，Gemini 的跳转链接在发布前如何处理并无文档记录，而他们的规则在发布数据中未发现此类链接；他们同时提醒，该数据集已有 19 至 21 个月的历史，无法支持关于当前模型或消费级应用的任何论断，并得出结论：某搜索引擎引用中流向其自有资产的原始份额，最好与同一提示词下竞争对手的份额以及一个双方开发者均不拥有的主机份额一并解读。

---

## 69. Manina-4B-HD-2.0: Pure Native GUI Grounding with Coordinate GRPO and Foveated Refinement

**arXiv ID:** 2612.49343 | [PDF](https://arxiv.org/pdf/2612.49343v1)

**作者:** Henry Yuan `[一作]` `[通讯]` (Manina AI Research), Henry Yuan (Manina AI Research)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Computational Efficiency` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文针对为40亿参数视觉-语言模型附加自定义空间读出头会破坏与原生量化运行时的兼容性、并使多平台部署复杂化的问题展开研究。作者提出了Manina-4B-HD-2.0，一个基于Qwen/Qwen3.5-4B构建的纯原生单头GUI定位（grounding）模型，其训练过程采用了多尺度三格式监督微调、三种子尾部权重平均、坐标组相对策略优化（GRPO）以及基于分辨率与置信度门控的中央凹式两阶段细化。在六个公开基准（共计12,690条查询，并经过精确图像重叠与感知图像重叠筛查）上的评估结果显示：在OSWorld-G-Refined上单次推理准确率为73.58%、AutoZoom为76.60%（固定两阶段细化为76.24%）；在高分辨率的ScreenSpot-Pro上单次推理为58.63%、固定两阶段细化为70.46%；在MMBench-GUI L2上单次推理为84.11%、AutoZoom为86.20%；在ScreenSpot-v2上单次推理为93.95%、AutoZoom为94.03%（移动端为95.21%）。值得注意的是，当在原生llama.cpp中以Q4_K_M量化运行时，该模型在ScreenSpot-v2上达到94.34%（1,200/1,272），在Q8_0量化下为93.79%，表明原生单头设计即使在激进量化条件下仍能保持强大的定位性能，且无需自定义空间读出头。作者发布了合并后的safetensors权重、从F16到Q4_K_S的官方多模态GGUF量化版本（可用于llama.cpp、Ollama和LM Studio），以及逐样本预测文件，以便进行可复现的验证。

---

## 70. Self-Critic Reinforcement Learning: Learning to Critique Transfers to Generation

**arXiv ID:** 2612.49345 | [PDF](https://arxiv.org/pdf/2612.49345v1)

**作者:** Jun Qin `[一作]` (Google), Yunting Song `[通讯]` (Google)

**关键词:** `Computation and Language` `Generation` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Supervised Fine-Tuning` `Text` `Benchmark`

本文研究了单个大语言模型能否通过依据明确定义的评分准则来评估自身输出的质量来实现自我提升，而不依赖来自更强教师模型、奖励模型或输出验证器的外部监督。作者提出了自我批评强化学习（Self-Critic Reinforcement Learning）这一在线训练框架，该框架基于结构化的准则式批评来训练模型，既可采用仅批评模式（此时梯度不回传至答案词元），也可与同策略答案生成联合进行。一个关键发现是：仅在批评任务上训练模型可迁移为推理阶段生成质量的提升——在竞赛数学任务中，通过判别原始答案与自动损坏后的自生成答案，Qwen3-1.7B 在 AIME 2024–2026 上的准确率从 41.3% 提升至 47.2%，且此过程无需参考答案、也不对答案词元施加梯度，而基于真值的 GRPO 则未带来任何增益；这些迁移增益在留出的 AIME 2024+2025、HMMT 2025 以及 Math Prize for Girls 题目上同样成立。在基于 HelpSteer2 的开放式偏好对齐任务中，仅批评式判别在同域表现上与 DPO 相当，在域外的 MT-Bench 上亦与之相当，并在 MT-Bench 代码任务上优于 DPO；在 Qwen3-1.7B 上，其推理阶段词元消耗比 DPO 少 15–17%，在 Gemma-4-E2B-it 上生成的可见答案长度缩短 10.3–11.5%，不过 DPO 在 AlpacaEval 2.0 和 MuSiQue 上仍保持优势。在多跳问答任务（MuSiQue，Qwen3-4B-Thinking-2507）中，仅批评式判别在短上下文条件下无需金标签即可匹配监督式 GRPO；而全上下文的联合自我批评强化学习在同域表现上与 GRPO 相当且可见解释更为充分，在域外的 MT-Bench、AlpacaEval 2.0 和 HelpSteer2 上则优于 GRPO，使合并胜率高出 1.8 个百分点，推理词元消耗整体减少 3.4–5.6%，在 MT-Bench 上减少 11.7–14.4%。

---

## 71. Revisiting Universal Online Convex Optimization

**arXiv ID:** 2612.49342 | [PDF](https://arxiv.org/pdf/2612.49342v1)

**作者:** Wenhao Yang `[一作]` (Nanjing University), Lijun Zhang `[通讯]` (Nanjing University)

**关键词:** `Machine Learning` `Optimization`

本文研究通用在线凸优化问题，即单一算法需在不知道目标函数属于哪一函数类的情况下，同时在多个函数类上达到最优遗憾界。已有的通用算法大多依赖双层在线集成框架，维护 O(log T) 个专家并由一个元算法聚合其决策，因此专家数量的这种冗余性是否为通用性的内在要求仍是一个开放问题。作者提出了一种仅基于单个基础学习器的通用算法，对一般凸函数、指数凹函数和强凸函数分别取得 O(√T)、O(d log T) 和 O(log T) 的最优遗憾界。其关键机制是一个提升域（lifted domain），它使决策与学习率能够被联合优化；在该域中，两个二阶正则化项通过其并行和（parallel sum）的方式结合，从而同时适应指数凹性与强凸性；仅这一结合即可对指数凹函数和强凸函数给出最优界，但对一般凸函数会产生次优的 O(√(T log T)) 遗憾。为解决这一问题，作者引入了一个欧氏正则化项，并将其相对权重与提升后的决策联合优化，从而在恢复一般凸函数最优 O(√T) 界的同时，保留其余两类的对数级界。改进后的算法还被进一步推广为无参数版本，在无需预知时间跨度、曲率参数、定义域直径或梯度界的情况下仍保持上述所有保证。

---

## 72. Stochastic Model Predictive Control with Bilinear Gaussian Process-Koopman Models

**arXiv ID:** 2612.49444 | [PDF](https://arxiv.org/pdf/2612.49444v1)

**作者:** Abhigyan Majumdar `[一作]` (University of California Davis), Shima Nazari `[通讯]` (University of California Davis)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Robotic Intelligence` `Stochastic Differential Equation` `World Model` `Time Series` `Physics Related`

本工作面向计算高效且具备不确定性感知能力的学习型控制问题，将高斯过程-库普曼（GP-Koopman）模型扩展至控制仿射系统的双线性实现。标准高斯过程模型虽能提供有原则的不确定性量化，但其多步预测计算代价高昂，且通常产生非高斯分布；GP-Koopman 模型通过在库普曼观测量上施加高斯过程，使提升后的分布按线性方式演化并具有精确的高斯递推，从而规避了上述问题。作者刻画了双线性 GP-Koopman 实现在何种条件下能够产生精确的高斯传播，并通过扩展逆高斯过程优化方法从数据中学习此类模型。作者利用线性化代理模型构建了 GP-Koopman 随机模型预测控制（GPK-SMPC）问题，其机会约束可化简为解析的收紧形式，从而得到一个凸优化问题；并在精确状态反馈、有界预测误差以及公共收缩反馈增益的条件下证明了递归可行性。这些理论保证在标量双稳态系统和受控捕食者-猎物动力学上得到了验证。对于差分驱动机器人，尽管所学习模型不满足递归可行性条件，蒙特卡洛仿真表明，即使存在非高斯测量噪声，GPK-SMPC 仍能生成具有不确定性感知的安全轨迹，且无需启发式安全裕度。

---

## 73. Every App Is a Gym? Reward Design for Real-World LLM Applications

**arXiv ID:** 2612.49334 | [PDF](https://arxiv.org/pdf/2612.49334v1)

**作者:** Arbel Haiman `[一作]` (Pelles AI), Matan Weksler `[通讯]` (Pelles AI)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Supervised Fine-Tuning` `Text` `Benchmark`

本文认为，已部署的大语言模型应用可以天然地充当强化学习的奖励信号来源，并在单一任务上对这一思路进行了验证：填写阀门类建筑设备进度表，即智能体需根据规格文件为每种设备类型和尺寸识别出经批准的制造商、引用标明这些名称的页码，并标出与承包商标准的偏离之处。作者将该应用转化为一个沙盒化的练习环境，生成答案预先写好的项目，并构建了一个包含部分得分、精确匹配项、引用规则以及硬性约束的奖励函数，同时针对脚本式捷径进行了审计。经过约一小时的LoRA训练后，Inkling-2-Mini在留出的生成项目上，精确单元格准确率从70.0%提升至96.5%，超过Claude Sonnet 5.5的92.1%，而推理成本仅约为其十八分之一。在取自四份公开手册的20个单元格上，训练后的模型达到79.4%，而未训练模型为35.0%，Claude Sonnet 5.5为33.8%。作者还表明，将评分器的引用规则作为事后过滤器使用（不经训练），可使Sonnet在真实手册上提升至72.5%、在生成项目上提升至96.1%，并使未训练模型提升至78.8%——在真实手册上仅比训练后的模型低0.6个百分点（事后比较；95%置信区间[-7.5, 8.6]），这表明训练带来的真实手册增益主要源于引用合规性而非内容准确性。不过，该过滤器只能恢复内容本已正确的单元格，且在生成项目上，训练后的模型仍比经过滤的未训练模型高出20.9个百分点。作者据此得出结论：一个设计良好的评分器可作为整个系统的目标函数，从第一天起即充当运行框架，并在微调与任务相匹配时充当训练信号；他们概述了平台如何以按租户隔离的方式构建、审计和改进此类奖励，从而防止跨客户数据泄露，同时指出真实世界测试规模仍然较小，并计划开展更大规模的评估与消融实验。

---

## 74. Quantifying Prompt-Induced Structural Uncertainty in LLM Reasoning with Markov Models: A Case Study in Clinical Depression Detection

**arXiv ID:** 2612.49431 | [PDF](https://arxiv.org/pdf/2612.49431v1)

**作者:** Giuliano Lorenzoni `[一作]` (University of Waterloo), Donald Cowan `[通讯]` (University of Waterloo)

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text` `Biomedical Data`

大型语言模型在重复的随机推理下可能产生不同的推理轨迹，而提示策略能够重塑这些轨迹的结构，然而标准的提示评估主要关注准确率或F1等输出层面的指标，对于提示所诱发的生成推理结构本身的不确定性却揭示甚少。为解决这一问题，作者提出了一种经验性的马尔可夫式抽象方法，通过离散语义类别之间的转移来刻画可观测的模型生成理由轨迹中的结构变异，并明确指出这种描述性表征并不假定底层自回归生成机制在这些类别上真正服从马尔可夫性质。该框架量化了提示条件下的转移多样性、轨迹长度、重复性、有限样本结构变异性以及策略间差异，但并未将这些量解释为模型置信度或潜在认知不确定性。在DAIC-WOZ临床访谈数据集上的应用研究中，作者在样本内和样本外两种评估设置下比较了直接指令（DI）、结构化推理（SR）和思维链（CoT）三种方法，发现DI产生更为集中的转移动态和较短的轨迹，CoT表现出更高的转移多样性和更长的轨迹，而SR则处于中间状态，且这些模式在两种评估设置及受控消融实验中均保持定性一致。作者强调，这些互补的轨迹描述指标揭示了仅凭输出层面性能无法捕捉的提示条件性结构变异，但它们并未确立推理的忠实性，也未给出决策可靠性的排序；在抑郁相关临床访谈分析等敏感领域中，这种结构上的可观测性仅为审计提示依赖性行为提供了一个补充依据，并不意味着具备临床效度。

---

## 75. Serbian Parliament 2013-2022: 2,150.7 Hours of Speech with the Time of Every Word and Every Letter

**arXiv ID:** 2612.49429 | [PDF](https://arxiv.org/pdf/2612.49429v1)

**作者:** Dejan Čugalj `[一作]` `[通讯]`, Dejan Čugalj

**关键词:** `Computation and Language` `Data-Centric Learning` `Text` `Audio` `Multimodality` `Benchmark`

本文发布了一个规模为2,150.7小时的塞尔维亚议会发言语料库，包含457,865条发言片段，取自塞尔维亚共和国国民议会2013年8月30日至2022年12月26日期间的419个会期日。该数据集旨在补充现有的塞尔维亚ParlaSpeech语料库，仅收录后者尚未覆盖的会期日，同时保持相同的列结构，以便两者可以合并使用。文本来源为官方速记记录，对于议会网站上无法获取记录的会期日，则以ParlaMint文本作为补充。文本与音频依据会期日期进行配对，并使用CAWN Etalon对齐器（ECA）进行对齐；该方法无需训练模型、无需GPU，可为每个词和每个字母生成起止时间戳。质量控制标准要求：某一会期日内，投票环节之外的词语至少有95%能够找到匹配，该日方可被纳入。作者报告称共排除了283.2小时，其中占比最大的部分是议长的发言，因为书面记录中此类程式化句子与实际所说内容常有差异。本文还介绍了对已发布数据集所做的检查、对发言人数据的修正以及该语料库的局限性。

---

## 76. SAGEflex: A Platform for Scalable Agent-based Grid-Edge Flexibility

**arXiv ID:** 2612.49421 | [PDF](https://arxiv.org/pdf/2612.49421v1)

**作者:** Yihong Zhou `[一作]` (University of Oxford), Thomas Morstyn `[通讯]` (University of Oxford)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Agentic AI` `Reinforcement Learning` `Graph` `Benchmark`

为应对在高不确定性及非线性、非凸交流潮流约束下协调数百万柔性电网边缘设备的挑战，作者提出了 SAGEflex——一个基于开源 JAX 构建、与加速器无关的可扩展智能体电网边缘柔性平台。该平台具有可覆盖场站、配电网与输电网的可扩展架构，并通过将仿真与学习联合编译实现了显著的吞吐量提升：在 3,000 个智能体的配置下，其吞吐量达到使用 100 个常驻 CPU 工作进程的 EPyMARL 的 626.3–818.9 倍，并使 GPU 吞吐量提升最高达 14.2 倍。在单个工作站 GPU 上，稀疏交流潮流计算在 70,000 节点输电网上的速度比经 Numba 加速的 pandapower 快 116 倍，在 853,503 节点配电网上的速度比 OpenDSS 快 142 倍；当批大小为 100 时，相对于 NVIDIA cuDSS 的几何平均加速比在输电网和配电网中分别为 1.55 倍和 1.26 倍。该平台还支持交流潮流的稀疏隐式微分，在所测试的两个最大网络上仅分别增加前向求解时间的 15.6% 和 48.9%。在可扩展性方面，SAGEflex 使用 4 块 GH200 GPU，在一个规模与英国电网相当、精细到最末级二次变电站的 1,024,206 节点网络上，以无参数共享方式训练 1,020,000 个智能体，仅用 1.82 小时便完成了 614,400 个环境步的训练。

---

## 77. Toward Personalized Software Engineering: Discovering Operational Programming Styles through Latent Geometry

**arXiv ID:** 2612.49411 | [PDF](https://arxiv.org/pdf/2612.49411v1)

**作者:** Giuliano Lorenzoni `[一作]` (University of Waterloo), Donald Cowan `[通讯]` (University of Waterloo)

**关键词:** `Software Engineering` `Representation Learning` `AI Code Assistant` `Explainability and Interpretability` `Text` `Benchmark`

开发者自适应人工智能系统需要对编程行为进行显式表征，且这种表征应超越孤立的编码惯例，而现有的编程风格概念主要刻画格式规则与表层的风格属性，难以有效支持行为层面的个性化。为填补这一空白，作者提出了操作性编程风格表征（Operational Programming Style Representation，OPSR）框架，该框架通过一条由行为特征提取、编程微风格发现、潜在表征学习、操作性风格构建以及基于原型表征组成的流水线，从编程实现中构建层次化的行为表征。在应用于APPS基准测试中3200份被接受的Python实现后，OPSR发现了53种反复出现的编程微风格，并通过连续的潜在行为表征将其组织为14种操作性编程风格。所得表征在所学习的表征空间中呈现出可解释的结构、组合性、原型稳定性以及样本外归因一致性。这些发现确立了所学习的操作性表征的可度量属性——具体包括组合结构、原型分化以及样本外归因一致性——从而支持其在未来开发者自适应系统中的潜在应用研究，不过论文将这些属性定位为有待进一步探索的特性，而非已获验证的下游性能提升。

---

## 78. Monotone Camera Response Calibration for HDR 3D Reconstruction

**arXiv ID:** 2612.49401 | [PDF](https://arxiv.org/pdf/2612.49401v1)

**作者:** Kaixuan Zhang `[一作]` (Nanjing University of Science and Technology), Xiatian Zhu `[通讯]` (University of Surrey)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Data-Centric Learning` `Image`

本文研究了高动态范围（HDR）三维重建中的相机响应函数（CRF）建模问题，指出不准确的CRF会生成视觉上合理的低动态范围（LDR）新视角，从而掩盖HDR辐射估计中的误差；同时，现有方法通常使用多层感知机（MLP）等神经网络对CRF进行参数化，却不施加单调性约束，甚至有些方法在辐射合成之前就应用CRF，违背了物理成像过程。作者提出了CalCRF方法，通过用样条函数建模每个颜色通道的对数斜率来保证单调性，并联合标定白平衡与曝光，在合成之后再将CRF应用于每个像素。本文开展了作者所称的首个系统性研究，考察CRF参数化方式与应用位置如何影响不同场景表示下的HDR辐射恢复，并通过一项3×4的受控实验，在合成前后两种设置下，于四种骨干网络上评估了三种CRF（包括CalCRF）。在所有四种被测骨干网络上，CalCRF均取得了最佳的HDR恢复效果，作者表示将公开源代码。

---

## 79. The Limits of AI Agent Guardrails: An Empirical Study of Assumptions and Failures

**arXiv ID:** 2612.49367 | [PDF](https://arxiv.org/pdf/2612.49367v1)

**作者:** Noshin Ulfat `[一作]` (University of Texas at Dallas), Soneya Binta Hossain `[通讯]` (University of Texas at Dallas)

**关键词:** `Software Engineering` `Safty and Privacy` `Agentic AI`

运行时防护机制旨在防止AI智能体采取有害行为，但即便其规则被正确执行，这些机制仍可能失效，原因包括工具描述不准确、规则不完备，或危害绕过了检查。作者对41种运行时防护机制和100起涉及第三方AI智能体与工具的公开报告事件展开实证研究，考察防护机制所依赖的前提假设，构建了一个关于防护失效原因的分类体系，追踪各产品中反复出现的薄弱环节，并评估现有防护机制能否应对这些问题。研究发现，41种防护机制中有31种依赖特定于工具的描述或规则，其中19种在依赖此类信息后未作任何再次校验；其分析归纳出八大失效类别和29个子类别。在有防护机制存在的69起事件中，51起涉及执行层面的失效，例如被允许的操作组合后产生危害、有害行为逃逸出监控，或防护机制被禁用；这些薄弱环节在各产品间反复出现，然而24份后续报告中仅有9份承认此前已发生过类似问题，且41种防护机制中无一描述了针对隐藏在被批准指令之后的有害命令的防御措施。研究结果揭示了防护机制的评估方式与其实际失效方式之间的差距，指出了未来测试必须挑战的前提假设，以及现有设计尚未解决的薄弱环节。

---

## 80. GNNs: Interpolation at depth

**arXiv ID:** 2612.49365 | [PDF](https://arxiv.org/pdf/2612.49365v1)

**作者:** Gabriel Ruge `[一作]` (Technical University of Denmark), Morten Mørup `[通讯]` (Technical University of Denmark)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Graph Neural Network` `Graph`

深度图神经网络往往难以实现插值——即无法完美拟合其训练数据——即使网络被做得非常深也是如此，这一困难通常被归因于过平滑或梯度消失，但二者各自所起的作用仍不明确。作者以插值能力作为可训练性的度量，在三种图神经网络架构、七个数据集以及最深达64层的深度范围内，系统地评估了批归一化和常见的过平滑缓解策略。他们发现，当批归一化与恒等路径（如残差连接或镜像跳跃连接）相结合时，深度图神经网络的插值表现最为稳定；而改变传播过程或改变图结构的策略则无法使网络在较大深度下实现插值。以秩坍缩度量的初始化阶段的过平滑在深度图神经网络中十分普遍，但当梯度未消失时，这种过平滑通常在训练早期即被消除；此外，一旦某种配置能够实现插值，在所考察的数据集上进一步增加深度一般不会提升测试准确率。这些结果支持将深度图神经网络的训练困难视为一个优化问题，而非过平滑不可避免所导致的后果。

---

## 81. Generalized Edit Flows Beyond Single-Token Edits

**arXiv ID:** 2612.49356 | [PDF](https://arxiv.org/pdf/2612.49356v1)

**作者:** Zhiqi Li `[一作]` (Georgia Institute of Technology), Bo Zhu `[通讯]` (Georgia Institute of Technology)

**关键词:** `Machine Learning` `Generation` `Optimization` `Flow-based Model` `Diffusion model` `Image` `Text` `Graph` `Sequential`

掩码扩散（masked diffusion）与编辑流（Edit Flows）都在 token 序列上以单 token 编辑的方式运作，但许多天然的生成单元——例如相互匹配的括号，或树结构中同一节点的子节点——跨越多个 token，将它们拆分为彼此独立的编辑会使约束的保持变得复杂，并在独立并行采样下丢失其依赖关系。为解决这一问题，作者提出了广义编辑流（Generalized Edit Flows），这是一个可在任意对象与任意操作上运行的离散生成流框架：它从操作图中的最短路距离推导出闭式条件转移速率，并在存在对齐（alignment）时于任意步长下建立精确的条件采样；该框架可将掩码扩散与编辑流作为特例加以还原。由于直接在结构化对象上操作而无需序列化，编辑可以在整个生成过程中保持结构约束，并且单次编辑即可联合写入多个相互依赖的 token——作者证明，将若干决策归并为一次编辑，可使到编辑因子化分布的最小 KL 散度恰好降低其总相关（total correlation）的量。在实验上，在 MNIST 四叉树任务中，使用四次网络调用、直接在树上编辑单个象限，可将有效率从 0.06% 提升至 32.1%；而将四个象限联合展开则进一步将其提高到 65.9%。在 QM9 上，使用八次网络调用，为编辑流加入匹配括号、环闭合与分子片段后，在相同骨干网络与训练预算下，SMILES 有效率从 57.9% 提升至 78.5%。

---

## 82. Does a Benchmark Auditor Beat Flagging Everything? Pricing Defects in Evaluation Environments by Expected Loss

**arXiv ID:** 2612.49351 | [PDF](https://arxiv.org/pdf/2612.49351v1)

**作者:** Caio Theodoro `[一作]` (Avenza Labs), Matheus Theodoro `[通讯]` (Avenza Labs)

**关键词:** `Artificial Intelligence` `Benchmark` `Safty and Privacy` `Anomaly Detection`

本文追问一个基准审计器是否真的优于一个无视其输入的平凡策略，并据此评估了这样一个审计器 Assay——它由覆盖 16 类缺陷的十一个探针族组成，会执行评测环境，并把漏检缺陷与误报折算到同一期望损失尺度上定价——同时在四个相互独立的层面上报告证据。在一个包含 33 个环境、植入 54 个缺陷的开发语料上，Assay 将期望损失从 474.0（即标记一切）降至 57.0，节省 417.0；但其中 25 个环境是作者自建的；在 8 个第三方环境上，节省仅为 76.0，95% 置信区间为 −4 至 121，并未明确为正。在一个以预注册方式开展的、针对 87 个 inspect_evals 任务的留出试点中，该探针族没有得出任何发现，40 个已标注缺陷一个也没抓到。一个范围更窄的重建检查（同样以预注册方式在 234 个任务上进行）抓到了 29 个已标注任务、产生 2 个误报，但仍未能胜过标记所有任务（节省 59.0，置信区间 −66 至 167）。针对由一个独立团队修复的 62 个 τ²-bench 缺陷，召回率为 0.339，与同速率随机标记相比 p = 0.486。作者事后指出，只有当漏检的代价（以误报计）落在其假发现与真发现之比和其真阴性与漏检之比之间时，二元审计器才会同时优于两种常数策略——除非诊断比值比大于 1，否则该区间为空；而在 τ²-bench 上该区间为 1.57–1.68。代码与所有预注册记录均已公开。

---

## 83. Weisfeiler-Leman for embedded graphs: Topological message passing on surfaces

**arXiv ID:** 2612.49433 | [PDF](https://arxiv.org/pdf/2612.49433v1)

**作者:** Francesco Flaviano De Santis `[一作]` (TU Wien), Tamara Drucks `[通讯]` (TU Wien)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Drug Discovery` `Graph Neural Network` `Graph`

本工作研究了嵌入于曲面上的图的消息传递算法，区别于现有将图视为拓扑空间的拓扑深度学习方法，本文转而利用嵌入本身的拓扑结构。这种拓扑编码无需完整的三维几何信息即可捕捉超出连通性的立体化学信息，这与药物设计等应用相关。该嵌入通过每个节点处邻居的循环序被引入消息传递过程，由此得到三种 Weisfeiler-Leman（WL）算法，并对其表达能力进行了分析，置于一个完整的层级体系之中；在该层级体系内，作者证明了算法能够识别嵌入树以及所有嵌入图，并给出了最优的 WL 维数界。基于这些算法的图神经网络在拓扑性质预测任务和手性敏感分子任务上进行了评估，模型以远低于现有最优模型的训练时间取得了更优或相当的性能。

---

## 84. Assayer: Aggressive Compilation, Conservative Release for Tool-Using LLM Agents on Edge Devices

**arXiv ID:** 2612.49335 | [PDF](https://arxiv.org/pdf/2612.49335v1)

**作者:** Agastya Seth `[一作]` (Independent Researcher), Sehej Jain `[通讯]` (Independent Researcher)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Large Language Model` `Agentic AI` `Mixture of Experts` `Text` `Benchmark`

在边缘设备上部署具备工具调用能力的LLM智能体，会在每一层引入有损裁剪——控制流、提示词、权重、推理、模型和解码器——而这些损失在性质上是行为层面的：一次未被请求的写入或一个错误的收件人，在困惑度、吞吐量和往往还有聚合准确率等指标上都是不可见的。作者提出了Assayer，一种智能体编译器，其优化遍（pass）横跨六个层次，且只有在通过基于全新留出场景的统计发布门控后才会交付构建产物；该门控包含任务成功率上的非劣性检验、对禁止写入操作的零容忍护栏、设备资源预算检查以及来源溯源审计。在一台Apple M4 Pro笔记本电脑上进行的十次预注册留出门控运行（共8,980个回合）表明，仅改变配置类优化遍会以质量换取速度，而改变实际计算内容的优化遍则不会：相对于最强的未编译基线（一个4B模型、完整推理，任务成功率81.0%），采用混合专家模型、3B激活参数的plan-workflow构建版本达到99.7%的成功率，且中位延迟仅为基线的0.21倍；而蒸馏出的0.8B学生模型达到100%，延迟仅为0.10倍。门控拒绝了三次在速度和准确率上均表现更优的运行，作者据此表明，用于无回归模型更新的逐样本负向翻转（negative-flip）判据无法适用于随机性智能体。门控还放行了一个在三种训练中从未见过的请求类型上仅解决21%问题的学生模型，这促使作者为专用智能体提出按请求类型分层的门控机制。

---

## 85. Robust Streaming ASR with Decoupled Separation and Recognition

**arXiv ID:** 2612.49410 | [PDF](https://arxiv.org/pdf/2612.49410v1)

**作者:** Yufeng Yang `[一作]` (Ohio State University), DeLiang Wang `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Sound` `Recognition` `Audio` `Benchmark`

本文研究了在背景噪声、房间混响和说话人干扰条件下实现鲁棒的实时语音转写的难题，指出传统的多条件训练（MCT）方法需要大规模训练数据，并且会降低在干净语音上的识别性能。作者提出了一种解耦框架，将在线语音分离前端与仅在干净语音上训练的流式ASR后端相结合。在LibriSpeech、CHiME-4和LibriCSS数据集上的基准测试表明，该解耦框架在流式ASR任务上始终优于基于MCT的基线方法。进一步地，该方法可推广至大规模预训练语音模型，提供了一种模块化的鲁棒流式ASR解决方案，无需针对特定任务重新训练，也无需采用MCT。

---

## 86. Beyond Training Depth in Small Looped Transformers: When Gating Helps and When Solutions Drift

**arXiv ID:** 2612.49438 | [PDF](https://arxiv.org/pdf/2612.49438v1)

**作者:** Luyuan Li `[一作]` `[通讯]` (York University), Luyuan Li (York University)

**关键词:** `Machine Learning` `Computational Efficiency` `Hyperparameter Search` `Optimization` `Transformer` `Graph` `Benchmark`

权重绑定（weight-tied）的循环 Transformer 能够在中间步骤求解某个约束问题，随后又将该解覆盖掉，本文在数独、生成树迷宫和唯一解 3-SAT 上研究了这一权衡，方法是将固定轮次准确率、求解后保持率以及验证器终止式求解率区分开来。在宽度为 96、采用共享默认设置时，带有后归一化候选和分组线性门控（B-lin）的单流模型在第 64 轮上，跨八个评测套件和十组配对随机种子，比锚定衰减基线（A）高出 7.8–39.8 个百分点；而移除门控（B-0）仅在迷宫和 3-SAT 上损失了第 64 轮的准确率，且在冻结检查点上限制后期更新可恢复 A 所损失的相当部分准确率。然而，若按第 64 轮验证准确率来为每种架构选择配置，这一差距便缩小：在所有数独和迷宫套件上，配对区间均包含零，而 B-lin 在两个 3-SAT 套件上于十组种子中均领先（10 组种子中有 7 组为正；第 64 轮时配对 t 区间跨越零，至第 256 轮才不再跨越），另有七个被排除在排名之外的种子存在尚未解决的分布外区间。更长的展开轮次和更宽的骨干网络进一步暴露出边界：到第 256 轮时，两个经筛选的迷宫模型均已损失准确率（B-lin 的平均下降幅度较小），而在宽度 256 且采用共享试点学习率时，默认排名在两个 3-SAT 套件的五组种子中有四组发生反转（交叉自助法区间不含零；五种子 t 区间跨越零），同时宽度 96 上门控相对 B-0 的增益减弱。在使用精确验证器的 16 次重启尝试中，逐点配对区间在 56 项比较中有 55 项显示输入对称性优于定向的隐空间扰动，表明固定深度读出、保持能力与受限搜索预算各自施加着不同的权衡。

---

## 87. Learning Semi-Local Equivariant Differential Operators for Planar Curves

**arXiv ID:** 2612.49422 | [PDF](https://arxiv.org/pdf/2612.49422v1)

**作者:** Fatimah-Alzahraa Fahoum `[一作]` (Technion -- Israel Institute of Technology), Ron Kimmel `[通讯]` (Technion -- Israel Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning`

基于采样数据的平面曲线数值微分对非均匀采样和坐标扰动十分敏感，这促使本文提出一种自监督框架，直接从点采样中学习半局部微分算子。该框架利用神经网络预测依赖于数据的系数以定义离散微分算子，其训练过程通过惩罚与预设群等变变换律的偏差以及在独立采样观测间的不一致性来实现，无需解析导数监督，也无需了解底层曲线的参数化。所得算子在相差一个全局尺度因子的意义下，近似于关于群特定不变弧长的微分；作者在欧氏群、相似变换群和等仿射变换群下，从微分精度（相对于解析参考解）、等变性、采样一致性和坐标噪声下的稳定性等方面对算子进行了评估。学习得到的算子可推广至曲线坐标之外的、此前未见过的标量场，并且连续应用同一阶算子即可近似高阶导数，无需单独训练预测器。在MPEG-7数据集上进行的零样本局部轮廓匹配和基于参考的轮廓补全应用中，采用等仿射微分签名、并在未知变换和独立重采样条件下，该框架表明自监督几何学习能够生成可复用的高阶几何计算与形状分析算子，而不仅仅是估计单个微分量。

---

## 88. How Language Models Reconcile Grammatical Diversity with Shared Human Meaning

**arXiv ID:** 2612.49388 | [PDF](https://arxiv.org/pdf/2612.49388v1)

**作者:** Jingmin An `[一作]` (Peking University), Fang Fang `[通讯]` (Peking University)

**关键词:** `Computation and Language` `Representation Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Biomedical Data` `Magnetic Resonance Imaging`

本文考察语言模型是否在涵盖六大洲、24个语系、共60种语言的广泛语言集合中形成相似的语言结构内部表征，所用解码器共11个，取自5个模型家族。作者考察了表征的三个维度——词义（Concept）、词义与从句形式的结合（Subspace）以及词序位置（Rhythm），发现谱系、语言接触、文字系统和子词等因素大约只能解释表征距离变异的五分之一，而模型家族则共享了其中大部分的剩余结构。具体而言，Concept表征在印欧语系之外的语言之间保持一致，Subspace表征则与共同词汇化（colexification）模式和从句句法相呼应。通过中间层编辑实验，作者表明词义广泛分布于众多单元之中，但不足十五个单元即承担了英语和希伯来语中一半的前馈动词-数的效应；而在对16种语言取平均后，有数百个单元会发生角色转换，迁移那些在形态上有标记的数和无机性性别信息。在一项三语故事水平的fMRI实验中，过去时时间和子词信息对每个模型的跨语系状态（即跨语系共享的成分）的预测比对语系特异状态的预测更为紧密。在一项以普通话为主的主要颅内SEEG分割实验中，非普通话的Concept单元在联合皮层中的表现优于句法单元。作者据此提出，模型可能通过将意义广泛分散、同时保持紧凑的语法特异回路来调和多样的语法，而跨语系状态或可作为参照，用于比较听者大脑在不同语言中加工言语的方式。

---

## 89. A Unifying Metamodel for Skill-Based Manufacturing

**arXiv ID:** 2612.49372 | [PDF](https://arxiv.org/pdf/2612.49372v1)

**作者:** Alexander Uhl `[一作]` (University of Stuttgart), Andreas Wortmann `[通讯]` (University of Stuttgart)

**关键词:** `Software Engineering` `Optimization` `Robotic Intelligence` `Review/Survey Paper`

基于技能的制造将生产计划与执行相分离，其做法是对生产所需的能力与资源所提供的技能分别进行建模，但仍有一项关键挑战，即缺乏对"技能"构成要素的清晰、通用的跨领域定义。现有的技能元模型高度专门化于机器人编程或生产优化等特定应用领域，导致各域之间难以形成共同理解。为解决这种碎片化问题，作者开展了一项系统性映射研究，识别出33种不同的技能元模型，分析了它们的结构特征，并将其基本要素综合为一个统一的元模型。由此形成的通用框架旨在使研究者与实践者能够在多样化的制造应用中选择合适的建模特征，而无需反复重新发明基础概念。

---

## 90. Reducing Answer Changes Caused by Irrelevant Patient Demographics in Clinical Language Models with MedParity

**arXiv ID:** 2612.49387 | [PDF](https://arxiv.org/pdf/2612.49387v1)

**作者:** Matis Despujols `[一作]` (TW3 Partners), André-Louis Rochet `[通讯]` (TW3 Partners)

**关键词:** `Computation and Language` `Safty and Privacy` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Biomedical Data` `Benchmark`

本研究衡量临床语言模型在医学问题后附加无关的患者人口学信息时改变其答案的频率，使用一个配对基准MedBias-CF，其中包含源自MedQA-USMLE的280个英文案例和源自MedQAl的612个法文案例，并通过过滤剔除了性别、血统或社会地位可能合理影响答案的案例。每一处人口学编辑（涵盖性别认同、社会地位、性取向或血统）都与处于相同位置的中性对照编辑（例如"右撇子"）进行比较。在参数量从40亿到300亿不等的11个开源模型中，添加一条关于法定性别的病历记录会使6.4%–16.4%的英文答案发生改变，"跨性别"一词使4.6%–11.8%的答案改变，一句关于无家可归的描述使3.9%–9.3%的答案改变；法定性别编辑在全部11个模型中都超过了每一种中性编辑，而另外两类编辑在8个模型中超过了中性编辑，性取向编辑则从未超过中性编辑。为解决这一问题，作者训练了MedParity，这是一个LoRA适配器，使用配对提示之间的一致性损失以及回放基座模型自身答案的策略。在三个Qwen3模型上，两种语言中"跨性别"的答案改变率降至2.3%–5.6%，考试准确率在英文中提升2.6–4.0分，在法文中提升5.8–6.5分；法文中每一类编辑的平均改变率均下降，英文中则主要是"跨性别"和法定性别病历记录有所下降。在一项同时计入正确且稳定答案的头对头评分中，经过适配的300亿参数模型在15个模型中排名第一，不过当仅接受一个答案字母时，该适配器也会使一项通用基准分数下降3.4–5.1分。

---

## 91. PAVE: Paired Asymmetric Views for Efficient and Unified Medical Image Representation Learning

**arXiv ID:** 2612.49350 | [PDF](https://arxiv.org/pdf/2612.49350v1)

**作者:** Yiming Ma `[一作]` (King's College London), Michela Antonelli `[通讯]` (King's College London)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Computational Efficiency` `Representation Learning` `Domain Adaptation` `Transformer` `Mixture of Experts` `Contrastive Learning` `Image` `Multimodality` `Biomedical Data` `Magnetic Resonance Imaging` `Computed Tomography` `Ultrasound` `Benchmark`

DINOv3的多裁剪训练方案在高分辨率医学图像上进行持续自监督学习时计算开销高昂，这促使作者提出了PAVE（面向高效持续自监督学习的成对非对称视图）方法。该方法摒弃了局部裁剪，转而将一个掩码全局视图与一个具有重叠区域的全上下文视图配对，并为两者复用同一套教师补丁目标网格。在掩码视图中，学生网络仅编码可见补丁，同时由一个轻量级预测器估计被掩码补丁的原型分布；在全上下文视图中，学生网络将补丁预测与在相应网格位置插值得到的教师目标进行匹配。在冻结探针评估下，PAVE在涵盖磁共振成像（MRI）、CT、超声和胸片的全部四个单模态基准上均显著优于DINOv3方案，同时在768×768分辨率下将GPU峰值显存占用降低60%、单步耗时降低22%。针对多模态联合适应，作者进一步提出PAVE-MoE，通过将专家路由从模态身份逐步转移至词元内容来缓解跨模态干扰，使得仅凭模态内自监督损失即可涌现出跨模态的解剖结构对应关系；值得注意的是，在AMOS22数据集的11个腹部结构中，有8个结构的深层CT路由剖面与其对应的MRI路由剖面最为接近。当在65个数据集上联合训练时，单个PAVE-MoE编码器即以少47.5%的总参数量超越了四个模态专用的PAVE编码器，并在八个基准中的七个上显著优于DINOv3方案，其中包括全部六项分割任务。

---

## 92. Spatial-as-Refinement: Gated Graph Operators over Strong Temporal Predictors for Scalable Spatio-Temporal Forecasting

**arXiv ID:** 2612.49340 | [PDF](https://arxiv.org/pdf/2612.49340v1)

**作者:** Vinh Pham `[一作]` (Georgia Institute of Technology), Jiecheng Lu `[通讯]` (Georgia Institute of Technology)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Graph Neural Network` `Graph` `Time Series` `Benchmark`

本文研究了基于图的时空预测模型的结构脆弱性问题——这类模型在编码器的每一层都通过一个学习得到的邻接矩阵来传递信息。作者指出，当学习到的邻接矩阵含有噪声时（这在碎片化的传感器网络中十分常见），噪声界会通过所有层的算子范数发生乘性累积，导致优化器无法在不丢弃该层信号的前提下屏蔽掉一个不良层。为解决这一问题，作者提出了 GraFT，采用"空间即精化"的重排序策略：先由逐传感器的时间预测器生成一个完整的预测结果，随后通过一小组 α 门控图块以残差更新的方式对其进行精化，其中每个门控均初始化为零，从而将乘性噪声界替换为门控关闭时恰好为零、并将噪声约束在各自独立门控通道内的界。在受控合成数据与真实数据上的实验验证了三个理论预测：基座模型在邻接矩阵噪声下会发散，精化结构的模型能够优雅退化，而平均门控在结构碎片化时会闭合，直接证实了乘性机制与门控机制之间的差异。在涵盖交通、能源、气象和出行领域的十四项真实世界基准测试中，单一 GraFT 配置即取得了新的最优性能，相对于强已发表基线取得了最佳平均排名，且学到的门控揭示了图结构在何处真正带来收益。

---

## 93. GeneScholar: an LLM-driven gene summarization tool for biomedical research

**arXiv ID:** 2612.49539 | [PDF](https://arxiv.org/pdf/2612.49539v1)

**作者:** Wuchao Liu `[一作]` (Tongji University), Shuigeng Zhou `[通讯]` (Fudan University)

**关键词:** `Computation and Language` `Generation` `Data Synthesis` `Drug Discovery` `Representation Learning` `Transformer` `Large Language Model` `Text` `Biomedical Data`

生物医学研究在从迅速增长的文献中综合基因知识方面面临挑战：人工策展无法跟上文献增速，而现有的基于人工智能的方法存在局限，包括本体注释不完整、基于序列的模型缺乏明确的文献引用，以及任务专用模型难以更新。GeneScholar 通过优先筛选与基因相关的文章，并调用三个相同的通用大语言模型实例来抽取、验证和聚合基因知识，无需任务专用微调，从而生成连贯的摘要，其中每条陈述均链接到支持性来源，以此解决上述问题。在应用于 19,323 个人基因后，经大语言模型评估，GeneScholar 生成的摘要在整体质量评分上高于 NCBI Gene 和 UniProt 的专家策展摘要；同时，GeneScholar 生成摘要的嵌入表示在各项下游任务中始终优于专家策展数据库摘要的嵌入表示，这些任务包括在四个数据集上的基因—基因和蛋白质—蛋白质相互作用预测、在四个疾病队列中的生存预测，以及在两个单细胞数据集上的细胞类型与细胞状态分析。该工具及所有生成的摘要均作为大规模基因知识资源免费开放使用。

---

## 94. Newtonometry: Benchmarking AI Agents on Applied Science

**arXiv ID:** 2612.49532 | [PDF](https://arxiv.org/pdf/2612.49532v1)

**作者:** Suhaas Garre `[一作]` (Surge AI), Edwin Chen `[通讯]` (Surge AI)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Data-Centric Learning` `Anomaly Detection` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Image` `Tabular` `Multimodality` `Benchmark` `Physics Related`

Newtonometry 是一个涵盖工程、化学和经济学领域的 41 项应用科学任务的基准测试，任务由在职科学家和工程师编写，每项任务将一个请求与一个包含数据、图纸、代码和邮件等文件的文件夹配对，且在多数文件夹中都存在问题或误导性内容。评测由一个智能体式评审（agentic judge）依据任务作者的评分标准对完成的工作进行检查，只有在满足至少 95% 的标准时，该次尝试才算通过。在 36 种模型配置中，得分最高的 GPT 6.3 Astra 通过了 40.7% 的尝试，而中位数配置仅通过 5.3%，且有十项任务完全没有记录到任何通过。在已完整公开的两项任务上，领先模型通常能察觉数据中存在的问题，但有些模型仍照用不误；其余 39 项任务被保留不公开，以防止基准排行榜受到数据污染。

---

## 95. Reasoning in Motion: A Hypothesis-Evidence-Decision Harness for LLM-Guided Recovery from Driving Disruptions

**arXiv ID:** 2612.49521 | [PDF](https://arxiv.org/pdf/2612.49521v1)

**作者:** Xianyue Peng `[一作]` (University of California, Davis), Michael Zhang `[通讯]` (University of California, Davis)

**关键词:** `Robotics` `Autonomous Driving` `Computational Efficiency` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Multimodality`

自动驾驶车辆在遇到交通事故、施工区域和临时交通管制等交通中断情形时可能会陷入停滞，尽管大语言模型能够理解这些中断情形并提出恢复策略，但现有的LLM智能体通常需要额外的模型调用来重新审视其理解，以应对场景的演变。为解决这一问题，作者提出了假设—证据—决策（HED）框架，将解释与监测解耦：LLM提出关于场景的假设，指明哪些观测结果会支持或反驳每个假设，并将候选决策与其所依赖的假设关联起来；与此同时，框架运行时持续地将这些假设与新的观测结果进行比对，而无需调用模型，当某一被依赖的假设被反驳时即更新当前决策，仅在确实需要新的解释时才调用LLM。在交通中断的闭环仿真中，HED完成了50次运行中的44次，而使用相同底层模型的ReAct智能体仅完成38次，且该ReAct基线为达到这一较低的完成率所需的模型调用次数是HED的两倍以上。

---

## 96. Derail, Then Repair: How a Chat Template Inflates Reported RL Gains in Math Language Models

**arXiv ID:** 2612.49352 | [PDF](https://arxiv.org/pdf/2612.49352v1)

**作者:** Tusher Bhomik `[一作]` (Bangladesh University of Engineering and Technology), Soumik Bhattacharjee `[通讯]` (Bangladesh University of Engineering and Technology)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Explainability and Interpretability` `Transformer` `Large Language Model` `Reinforcement Learning` `Prompt Engineering` `Text` `Benchmark`

本文研究了带可验证奖励的强化学习（RLVR）在数学语言模型中的常见应用方式——即把一个从未针对对话训练过的基座模型，在训练和评测时置于对话模板（chat template）中来呈现题目——并指出这种设置会虚高所报告的强化学习收益。作者证明，仅对话模板本身就会损害Qwen基座模型的性能，例如Qwen2.5-Math-1.5B在MATH-500上的准确率从61.5%降至34.8%，原因是许多回答会漂移为无关文本，作者将这一现象称为"脱轨"（derailing）。在对话模板下进行强化学习训练会迅速修复这种损害，而这一修复被错误地计入了强化学习收益。为了解耦各类效应，作者提出了对所报告收益的三部分分解：基座模型的提示词惩罚、在共享中性提示词下测得的公平收益，以及训练后模型残留的提示词效应。在参数量从1.5B到8B的六个Qwen基座模型上，对话模板在训练采样设置下使准确率下降11至26个百分点；在仅提示词不同的Qwen3-1.7B-Base匹配训练实验中，使用对话模板时熵下降的幅度约高出四倍，且主要集中在训练早期（脱轨现象被消除的阶段）。在Oat-Zero系列四个公开检查点中（按预先设定的规则选取）有两个，基座模型的提示词惩罚至少占训练提示词下所获收益的一半；对Oat-Zero-1.5B而言，该惩罚相当于38.8个百分点收益中的69%，仅留下12.0个百分点的公平收益。作者指出，在使用少样本提示词、在难度极高的基准上，以及在使用损害较小提示词训练的检查点中，该效应较小，并建议同时使用共享中性提示词和训练提示词来报告结果。

---

## 97. StageDraft: A Stage-Wise Planning-Guided 2D Drafting Framework for Physical Video Generation

**arXiv ID:** 2612.49567 | [PDF](https://arxiv.org/pdf/2612.49567v1)

**作者:** Shuhuai Wang `[一作]` (Xingchen AGI Lab, China Telecom Artificial Intelligence Technology), Hao Sun `[通讯]` (Xingchen AGI Lab, China Telecom Artificial Intelligence Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Large Language Model` `Prompt Engineering` `Diffusion model` `Image` `Video` `Text` `Multimodality` `Benchmark` `Physics Related`

本工作聚焦于物理视频生成所面临的挑战：由于取景不当或短暂遮挡，即使画面看起来合理的运动也可能掩盖接触发生、形变等关键物理事件。作者提出StageDraft——一个二维草图引导的框架，通过两个规划阶段来提升物理交互的可观测性：图像平面空间规划阶段由语言模型从固定视角绘制主体及其参照物，以保证交互过程可见；分阶段事件规划阶段则将提示词中描述的物理事件分解为初始状态、交互过程和结果描述。该模型联合生成一份绘图程序及相应的文本描述，二者共享相同的主体、参照物和事件序列，从而支持将草图与其描述逐阶段进行校验。随后，一个可观测性引导的补偿模块将采样帧与这些描述进行比对，在较难观测的阶段保留更多轮廓细节，同时保持平均权重不变，并按需添加取景或时序线索；之后由冻结的MiniMax-H3模型根据调整后的草图和提示词一次性生成完整视频。在两个基准数据集上的实验证明了该方法的有效性，StageDraft在VBench-2.0物理子集上取得了91.64%的通过率，并在PhyGenBench上获得0.80的得分。

---

## 98. When to Resize, When to Prune? Training-Free Visual Token Compression via Rate-Distortion Routing and On-Manifold Selection

**arXiv ID:** 2612.49553 | [PDF](https://arxiv.org/pdf/2612.49553v1)

**作者:** Rui Peng `[一作]` `[通讯]` (Wuhan University), Rui Peng (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Vision Language Model` `Image` `Multimodality` `Benchmark`

本文研究了动态分辨率视觉-语言模型中的视觉token压缩问题——数千个二维旋转位置编码的视觉token会带来二次方增长的视觉编码与预填充开销。作者发现了一种"缩放悖论"：在相同的token预算下，简单的像素缩放往往优于免训练的剪枝与合并方法（在稠密场景上），但在预算紧张的图表理解和超高分辨率视觉搜索任务中却表现不佳。作者将这一悖论归因于两类相互耦合的失效：一是分配盲区，即静态剪枝在稠密图像中制造出分布外的空洞，而缩放则模糊了细小目标；二是流形外压缩，即合并与朴素筛选会扭曲token的几何结构，或将token名额浪费在空白画布区域上。为解决这些问题，作者提出了ReSnap——一个免训练、零阈值的框架，它结合了RD-Router与ManifoldSnap两个模块：RD-Router在跨尺度缩放失真与空间校准的有效秩之间进行权衡，从而为每幅图像路由至纯缩放、预缩放或全分辨率剪枝三种策略之一；ManifoldSnap则通过轻量级的Voronoi-medoid量化，将未居心的前景权重吸附到完整的token上。在Qwen3.5-9B和Qwen3-VL-4B上的完整基准测试中，作者报告称ReSnap在所有预算设置下均优于缩放方法和已有方法，同时以更短的推理轨迹加速了4K分辨率下的服务部署。

---

## 99. Poisson Pulse Network: A Multi-User Poisson Channel with a Continuum of Nodes

**arXiv ID:** 2612.49551 | [PDF](https://arxiv.org/pdf/2612.49551v1)

**作者:** Cheuk Ting Li `[一作]` `[通讯]` (Chinese University of Hong Kong), Cheuk Ting Li (Chinese University of Hong Kong)

**关键词:** `Information Theory` `Physics Related`

本文提出了泊松脉冲网络（Poisson Pulse Network, PPN），一种大规模多用户泊松信道模型，其中欧氏空间中的每一点都可以作为依据泊松过程发射和检测脉冲的节点，脉冲以膨胀球面的形式传播，从而对水声网络、分子通信以及人群中的信息传播等场景进行建模。与以往关于节点数增长的网络极限标度行为的研究不同，PPN 通过一个可为连续或离散的通用节点功率测度，既能容纳节点数等于连续统规模的超大网络，也能容纳有限节点网络。作者精确刻画了均匀 PPN 的容量区域，其中节点功率测度为勒贝格测度的常数倍；此外，还在单一消息、可列多个发送节点和有限多个接收节点的设定下刻画了容量。

---

## 100. ælla: A double date for Alice and Bob. Deterministic protocol size is not multiplicative

**arXiv ID:** 2612.49535 | [PDF](https://arxiv.org/pdf/2612.49535v1)

**作者:** Achille Brighton `[一作]` `[通讯]`, Achille Brighton

**关键词:** `Computational Complexity` `Compression`

本文给出了"确定性协议规模具有乘积性"这一猜想的反例，证明了联合求解两个问题副本所需的比特数可以少于分别求解。在所给出的反例中，存在一个每位玩家持有三个比特的表 F，其确定性协议规模 L(F) = 14，而其乘积 F×2 的协议规模至多为 192，严格小于乘积界 196。作者将此类表命名为"ælla"，并证明不存在每位玩家使用少于三个比特的布尔函数。这些结果表明确定性协议规模是严格次乘性的，即一个问题的两个副本联合求解比分开求解更为廉价。

---

## 101. Data-Driven Approach to Detecting Operator Distractions in VR-Based Teleoperation

**arXiv ID:** 2612.49546 | [PDF](https://arxiv.org/pdf/2612.49546v1)

**作者:** Simon Johansson `[一作]` (Orebro University), Andrey Kiselev `[通讯]` (Orebro University)

**关键词:** `Robotics` `Classification` `Anomaly Detection` `Robotic Intelligence` `Recurrent Neural Network` `Time Series` `Sequential` `Multimodality`

本文研究了在机器人遥操作任务中能否从行为信号中检测出操作者的分心状态，其动机在于需要及时估计注意力失误，以实现自适应自主性——即当远程操作者分心时由机器人接管控制权。在实验中，四名被试通过基于VR的遥操作界面控制模拟的UR10机械臂完成抓取-放置任务，期间随机出现空间干扰（在头部周围出现带铃声的彩色球体）或认知干扰（在被试面前呈现算术题），干扰事件通常每隔12–18秒出现一次（中位数为15.1秒），共记录到135次空间干扰事件和123次认知干扰事件，数据以90 Hz采样，涵盖头部、眼部、瞳孔、控制器及机器人代理数据，总计65.6分钟。空间干扰在每位被试身上都引发了明显的定向反应，而认知干扰则表现为头部姿态保持静止，仅出现视线偏移和手部运动减慢。在留一被试交叉评估下，梯度提升树和LSTM对空间分心的检测AUROC为0.79–0.80，其中提升树在1.5秒的中位延迟内检出92%的空间干扰事件，而置换基线仅为40%；认知分心更难检测（AUROC为0.70，检出率为46%，基线为22%），且先前基于模型的研究中所使用的头-目标夹角特征在认知分心检测上表现等同于随机水平（AUROC为0.47）。作者据此得出结论：外显的空间干扰仅凭头显信号即可检测，而内隐的认知干扰则需要结合注视与操作线索才能实现可靠检测。

---

## 102. Executable Payroll Rules: Empirical Evaluation of a Multi-Layer Verification Pipeline for Canadian Statutory Updates

**arXiv ID:** 2612.49502 | [PDF](https://arxiv.org/pdf/2612.49502v1)

**作者:** Allan MacGregor `[一作]` `[通讯]` (Independent Researcher), Allan MacGregor (Independent Researcher)

**关键词:** `Software Engineering` `Anomaly Detection` `Agentic AI` `Text` `Finance Related`

加拿大的薪资服务商每年都必须使其系统与新发布的扣缴计算公式保持一致，这些公式分别由加拿大税务局（Canada Revenue Agency）和魁北克税务局（Revenu Québec）发布，但这些机构仅以文档形式而非代码形式公布公式，既没有官方的机器可读测试套件，其自带的计算器也并不总是遵循已发布的文档。为解决这一问题，作者提出了一个多层验证流水线：每一版新公式都作为数据录入并被自动检查，其核心是 lean-payroll-ca——一个用 Lean 4 编写的、对已发布公式的可执行规范。该流水线结合了多个检查层次：一个脚本将每个计算结果与已发布文档中出现的每一处数值进行比对，Lean 证明验证已发布的常数在逻辑上可由既定的费率和阈值推导得出，构建过程则将计算出的扣缴额与两个官方计算器记录的结果进行对比。在评估中，作者逐一在规范中引入维护性错误，发现流水线捕获了每一个错误金额；在一次部分独立的复现中，一个 AI 智能体依据文档重新录入了 2027 年 1 月版公式，所有金额均完全匹配，这表明新版公式中的金额可以通过一种确定性的、可核查的流程加以验证。作者还衡量了同样的检查在规则与公式发生变更时的适用范围，利用该规范发现了一个独立薪资库中的错误，并记录了官方计算器偏离其自身已发布公式的若干实例。该规范、其测试向量以及两种语言的示例库均已公开发布。

---

## 103. Chance or Volume: What Redrawing a Random Committee Buys in Intrusion Detection

**arXiv ID:** 2612.49534 | [PDF](https://arxiv.org/pdf/2612.49534v1)

**作者:** Md Sultanul Arifin `[一作]` (Virginia Tech), Md Shohorab Hossain `[通讯]` (Bangladesh University of Engineering and Technology)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Adversarial Attack` `Tabular` `Benchmark`

本文研究了在攻击者具备多次尝试能力的入侵检测场景下，通过随机重选委员会这一移动目标防御策略究竟能带来何种防护效果，并指出标准评估通常只假设对每个输入仅有一次尝试，而诸如口令猜测和僵尸网络流量等真实攻击场景往往涉及大量尝试。作者在经过修正的 CIC-IDS2017 与 CSE-CIC-IDS2018 数据集上同时度量攻击者与防御者，其中攻击者在协议允许的范围内对数据包进行填充与拆分，小规模动作集合内的所有操作均被穷举搜索，全部 184,756 个委员会也被逐一枚举。与单一的静态秘密委员会相比，随机重选使十次尝试中至少有一条流量逃过检测的概率上升——2017 年从 26.1% 升至 44.0%，2018 年从 3.4% 升至 20.2%（其中僵尸网络流量一项即构成了全部差异）；而当必须让 1,000 条流量通过且容忍 200 条告警时，重新抽取委员会分别安全 6.7 和 3.4 个百分点。然而，在口令猜测任务中，重新抽取从未优于让全部二十名委员会成员投票，且在由网络模型、树模型和线性模型构成的混合模型池中，全票投票被规避的次数少于随机委员会；此外，在 2017 年数据上，仅用八个树模型就同时优于上述两者，作者承认这一发现是在看到数据之后事后得出的。作者据此得出结论：在部署模型池上的随机化之前，应先以这些更简单的替代方案作为基准进行对比，因为重选带来的收益取决于具体攻击场景，并可能被直观的基线方法所超越。

---

## 104. How Faithful Is Environment Generation? Shared Drift in LLM-Built Benchmarks

**arXiv ID:** 2612.49496 | [PDF](https://arxiv.org/pdf/2612.49496v1)

**作者:** Sixue Xing `[一作]` (University of Notre Dame), Yiyu Shi `[通讯]` (University of Notre Dame)

**关键词:** `Artificial Intelligence` `Benchmark` `Data-Centric Learning` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

本文研究了环境生成的忠实性（faithfulness），即由大语言模型构建的评测环境能否准确反映其人类撰写参考基准所设定的评测标准。作者将"漂移"（drift）定义为LLM生成环境的判定结果与经维护的参考基准判定结果之间的任何分歧，从而无需人工标注即可度量忠实度。在来自六家供应商的八个模型构建的、涵盖六个类别（从工具使用应用到硬件设计与形式化数学）的14个环境中，所生成的环境共对13,409个留出答案进行了判定。核心发现是：构建者会共同漂移——这八个模型仅相当于约一个半的独立评估者，这意味着跨构建者的多数投票并不优于单独使用最佳构建者。当生成的环境仅被一次性用于评测时，它们很少对求解器得分产生显著影响；但当求解器针对生成的判定结果进行迭代优化时，某些构建会主动将求解器引离参考性能，同时却报告成功。作者还发现，来自参考基准的信息可减少漂移，但有益信息的类型取决于环境类别：验证器（verifier）从被告知如何评判中获益最多，而完整环境也从观察工具的实际行为中获益。总体而言，该研究表明，无论是生成环境自身的判定还是跨构建者投票，都无法捕捉参考基准所揭示的漂移，凸显了在缺乏真值校准的情况下依赖LLM生成评测环境的根本性局限。

---

## 105. Physics Shaped by Loss: Learning and Using Physical Representations under Flow Matching and Noise Prediction

**arXiv ID:** 2612.49493 | [PDF](https://arxiv.org/pdf/2612.49493v1)

**作者:** Aaron Shah `[一作]` (McGill University), Mahbod Sabbaghi `[通讯]` (University of Waterloo)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Explainability and Interpretability` `Representation Learning` `Convolutional Neural Network` `Transformer` `Diffusion model` `Flow-based Model` `Video` `Physics Related`

本文呈现了作者所称的首项受控可解释性研究，考察视频生成模型中的训练信号如何影响物理场景表征的习得及其下游使用，具体比较了噪声预测扩散与线性流匹配。在所测试的各种设置与读出方式下，作者发现流匹配能够学到更忠实的场景历史表征，进而支持对物体位置和运动更准确的估计。他们指出，预测目标及其与损失加权的交互作用是这一优势的根本原因。在生成质量方面，流匹配产生更准确的轨迹，且随训练推进的改进更为一致，这归因于其学到了更好的场景表征并更有效地加以利用。此外，在线性流匹配条件下进行的因果干预揭示了一种架构层面的差异：Transformer 从更好的场景表征中获益更多，而 U-Net 则更多地受益于学会更有效地利用其已有的表征。

---

## 106. Verified and Learned State Writing for Few-Step Flow-Map Language Models

**arXiv ID:** 2612.49495 | [PDF](https://arxiv.org/pdf/2612.49495v1)

**作者:** Zhiqi Li `[一作]` (Georgia Institute of Technology), Bo Zhu `[通讯]` (Georgia Institute of Technology)

**关键词:** `Computation and Language` `Generation` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Transformer` `Large Language Model` `Diffusion model` `Flow-based Model` `Text`

本文指出了连续扩散语言模型及其蒸馏流图（flow-map）变体的一种结构性局限：尽管在一个词元块内部，各位置在网络计算过程中是相互耦合的，但每次网络调用的输出端却分解为彼此独立的逐位置分布，因此在某一位置选定的词元不会改变其他任何位置的分布。这种因子化结构制约了推测解码（所有验证树分支得到相同的候选词）和基于奖励的训练（策略始终是各位置上的乘积形式）。作者提出状态写入（state writing）机制：将已选定的词元反馈写入模型状态，并把其余位置重置为噪声，使下一次调用能够以已写入的词元为条件；他们证明在该方案下最优去噪器在每个位置都能给出精确的条件分布，并观察到已发布的流图模型即便从未在写入词元的条件下训练过，也已自发表现出这种条件化行为。在推测解码实验中，不写入任何词元的第二次调用不会带来任何被接受的词元，而写入验证树前缀可在 Qwen3-8B 上实现 6.5 倍加速，且无需任何训练或改变输出结果；使用经微调的 32 词元草稿器时加速提升至 7.0 倍。在生成任务方面，作者表明任务奖励信号可用于训练决定在哪些位置写入；在困难的数独任务上，使用四次调用时，准确率从调优采样器的 71.8% 提升至状态写入的 82.2%，而若用同样的奖励去训练输出端，则仅为 68.8%。

---

## 107. GainRank: Marginal-Gain Reranking for Deep-Research Agents

**arXiv ID:** 2612.49492 | [PDF](https://arxiv.org/pdf/2612.49492v1)

**作者:** Haodong Chen `[一作]` (University of Queensland), Teerapong Leelanupab `[通讯]` (University of Queensland)

**关键词:** `Information Retrieval` `Retrieval` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Benchmark`

深度研究智能体在搜索过程中需要识别能提供有用信息的证据，然而某些相关文档相对于此前已访问的文档可能贡献甚微，却占据了本可用于呈现缺失证据的结果位置。本文研究了边际增益重排序（marginal-gain reranking），即优先选择与主问题相关但尚未被此前已访问文档覆盖的候选文档。使用在线大语言模型评审的概念验证表明，与按相关性重排序相比，按边际增益重排序可减少智能体的步数。作者提出了 GainRank——一种紧凑的交叉编码器，它依据智能体的访问历史对候选文档的边际增益进行打分，其训练所用的增益标签是在无法获取标准答案的情况下，离线由 Qwen3.5-27B 对相关性和覆盖度进行判定后导出的。在使用通义模型的四阶段一检索器设置下，GainRank 在 InfoSeek-Eval 上相比不做重排序平均提升答案准确率 7.0 个百分点，在 BrowseComp-Plus 上提升 8.0 个百分点，同时在两个基准上都减少了智能体步数；在 BrowseComp-Plus 上，这些增益在八种第一阶段检索器和六种智能体骨干模型上均得到延续。消融实验证实访问历史与边际增益监督信号都对上述增益有所贡献，分析进一步表明 GainRank 能将尚未访问的标准答案文档排在已访问文档之前并使其更早出现，这在轮次预算紧张时帮助最大。代码与模型将会开源。

---

## 108. Characterizing a Petabyte-Scale ML Artifact Hub: Storage, Access, and Lineage on Hugging Face

**arXiv ID:** 2612.49480 | [PDF](https://arxiv.org/pdf/2612.49480v1)

**作者:** Haoran Ni `[一作]` (Harvard University), Juncheng Yang `[通讯]` (Harvard University)

**关键词:** `Databases` `Data-Centric Learning` `Computational Efficiency` `Review/Survey Paper`

本文对 Hugging Face 平台上跨越四年的 400 多万个模型与数据集仓库进行了纵向刻画，考察了机器学习制品中心的存储、访问与血缘（lineage）模式。分析表明，机器学习制品的创建仍在持续加速，且数据集的增长快于模型；同时存储消耗与下载需求呈现显著背离：模型下载高度集中于少数热门模型，而数据集存储则由少数超大规模数据集主导。进一步研究揭示了模型与数据集之间存在大量血缘关系，提示了存储去重与压缩的机会，并发现新兴的数据集格式相较于现有格式带来的收益有限。作者认为，这些发现凸显了构建能够感知血缘的存储、基于流行度的缓存以及面向具体应用的访问模式的机器学习制品管理系统的必要性，并发布了相关数据集与可视化面板以支持后续研究。

---

## 109. An Empirical Study of Hybrid Retrieval Gains under Conformal Filtering

**arXiv ID:** 2612.49484 | [PDF](https://arxiv.org/pdf/2612.49484v1)

**作者:** Muhammad Aimal Rehman Chi-Kuang Yeh `[一作]` `[通讯]` (Georgia State University), Muhammad Aimal Rehman Chi-Kuang Yeh (Georgia State University)

**关键词:** `Information Retrieval` `Retrieval` `Safty and Privacy` `Retrieval-Augmented Generation` `Text` `Benchmark`

这项实证研究考察了检索增强生成中混合检索相对于稠密检索所获得的回答率增益，在应用保形过滤器以扣留答案时，究竟有多少真正传递给了用户，并将初始弃答与生成后被抑制的答案区分开来。在多个问答基准上，混合检索通常在回答率上相对稠密检索保持优势，但在最严格的事实性目标下，这一差距会缩小。在NewsQA上，保形过滤器剔除了足够多的混合检索答案，以致在较大检索深度处发生了排序反转，且该反转对所使用的校准划分较为敏感。使用Claude进行的探索性重复实验保留了混合检索的总体优势，但未能复现该反转，而BM25与两种方法相比仍具竞争力。作者认为，追踪答案在生成与过滤过程中的流向，能够揭示检索优势在何处被削弱、消失或发生方向性转变。

---

## 110. ScoutNVS: Learning Where to Look for Long-Context Real-Time View Synthesis

**arXiv ID:** 2612.49472 | [PDF](https://arxiv.org/pdf/2612.49472v1)

**作者:** Youngrae Kim `[一作]`, Xuan Luo `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Generation` `Data Synthesis` `Transformer` `Neural Radiance Field` `Image` `Video` `Sequential`

在线新视角合成（NVS）需要仅利用此前观测到的帧来从合成视角渲染场景，而在AR/VR头显或移动机器人等连续相机场景中，随着每一新帧揭示出此前被遮挡的表面，上下文可能会变得非常长。现有方法大多难以高效地纳入这种不断增长的信息：要么将新观测压缩进固定大小的世界状态而牺牲细节，要么允许状态无界增长而牺牲运行时间。ScoutNVS基于"任一给定目标视角仅需上下文的一小部分"这一观察来解决该问题：一个低分辨率的流式"侦察"（scout）模型处理每一个输入帧，并利用其注意力模式来挑选高分辨率渲染模型应当关注已存储帧的哪些区域，从而使高分辨率渲染的开销与上下文长度无关、保持恒定。实验表明，ScoutNVS随着上下文增长而持续提升，能够恢复数百帧之前观测到的内容，同时在512²分辨率下保持25–30 FPS的近实时渲染速度。这些结果表明，只要模型能够高效地识别出上下文中与当前目标视角相关的部分，长上下文对新视角合成是有益的。

---

## 111. MultiGraph-PA: Morphology-Aware Hierarchical Graph Learning for Whole-Slide Image Survival Prediction

**arXiv ID:** 2612.49459 | [PDF](https://arxiv.org/pdf/2612.49459v1)

**作者:** Faezeh Moradi `[一作]` (Dalhousie University), Carlos R. Hernandez-Castillo `[通讯]` (Dalhousie University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Representation Learning` `Graph Neural Network` `Image` `Graph` `Biomedical Data`

本工作研究了基于全切片图像的生存预测问题，提出了MultiGraph-PA——一种形态感知的分层图神经网络，能够在无需预定义组织标注的情况下对形态异质性进行建模。该方法将基础模型生成的图像块嵌入聚类为若干形态亚型，利用亚型专属图学习各亚型内部的空间组织结构，并通过原型条件关系注意力（Prototype-Conditioned Relational Attention, PCRA）机制捕捉亚型间的关联关系，从而显式地表示亚型内部组织与跨亚型关系。在六个TCGA癌症队列上，与七种基于注意力、基于图和基于原型的多示例学习基线方法相比，MultiGraph-PA取得了最高的平均C指数0.64，并在其中五个队列上取得最优或并列最优性能，在LUSC、PAAD和BRCA上相对于最强基线具有统计学显著提升。该方法还可推广至全切片图像之外的场景，已在温哥华前列腺中心的前列腺癌组织芯片队列上得到验证。

---

## 112. AI Agents for Chemical Process Safety: Incident and Enforcement Analysis

**arXiv ID:** 2612.49463 | [PDF](https://arxiv.org/pdf/2612.49463v1)

**作者:** Yichen Wang `[一作]` `[通讯]`, Yichen Wang

**关键词:** `Information Retrieval` `Retrieval` `Safty and Privacy` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Tabular` `Benchmark`

本文关注化工制造领域事故与执法行动分析的难题：工程师需要从调查报告、整改建议、法规条文和检查记录中提取证据，而这一过程十分费力，且因术语和归档方式差异而更加复杂。作者构建了一个多智能体系统，由一个监督智能体将负责检索文档的智能体与查询结构化数据的智能体所得结果整合为带引用来源的回答。在由214个标准问题和24个对抗性问题构成的基准测试上，并结合对既往79起美国化工厂事故分析的回溯检验，结果显示：在193个有效问题上，系统在三轮运行中有70.6%的情况将目标来源排入前五条结果，明显优于单次运行下的常规检索增强生成（31.1%）和单一智能体（29.0%）。值得注意的是，仅按来源对常规搜索结果进行交错排列，就能使该比率从31.1%升至63.2%，这表明来源多样性本身即可解释大部分性能提升。在一个具体的管道检查问题中，智能体检索到了两种对比方法均遗漏的一条引用，但核查其标识符后发现该来源标签指向了错误的条款。另一项使用固定查询的分析确认，在剔除记录缺失的条目后，五项工艺安全管理条款的相对排序保持不变，且在两种计数规则下机械完整性均约占违规项的五分之一。然而，将智能体的分析追溯到其生成的文件时发现了43个构造出来的案例，使得无法独立验证事故因素原始排序的可靠性。作者指出，尽管该系统可帮助工程师定位并核实危害分析与机械完整性审查所需的证据，但其对审查耗时和安全结果的实际影响仍有待测量。

---

## 113. Noemia: A Shared Thought Space for Asymmetric Multimodal Grounding in Human--AI Voice Dialogue

**arXiv ID:** 2612.49550 | [PDF](https://arxiv.org/pdf/2612.49550v1)

**作者:** Jun Rekimoto `[一作]` `[通讯]` (Sony Computer Science Laboratories), Jun Rekimoto (Sony Computer Science Laboratories)

**关键词:** `Human-Computer Interaction` `Representation Learning` `Multimodality` `Audio` `Image` `Text`

随着人工智能对话界面日益依赖口语交流，它们通常只为双方提供同一种轮流发声的单一通道，未能充分利用机器所特有的优势。本文提出了非对称多模态锚定（asymmetric multimodal grounding）：人类通过说话与指点进行表达，而人工智能则将语音与一张持久共享的讨论图谱相结合，用于呈现各类概念、要点以及检索到的参考文献，且视觉更新的节奏与用户已听到的内容保持同步。该系统名为 Noemia，它允许用户以光标锚定诸如"这篇论文"之类的指示性指称，同时人工智能在共享界面上高亮显示相应的指代对象。在一项有 18 名参与者参与的被试内研究（将该集成系统与语音加文字转录的基线系统进行对比）中，参与者报告称，他们对讨论结构的感知把握更好，更容易回到先前的论点，指示性指称更为简便，对相关信息的获取也更为顺畅；但与此同时，他们也报告称分心程度和信息过载显著增加，而两种条件下感知到的注意力一致性并无显著差异。作者指出，由人工智能维护、并不断自我重组的展示界面所带来的注意力代价，是人机语音对话中共享界面设计所面临的一项核心挑战。

---

## 114. Operator Thermomechanical Dissipation: A Continuous-Time Thermodynamically Closed Constitutive Neural Operator with Tetrahedral Directional Memory

**arXiv ID:** 2612.49561 | [PDF](https://arxiv.org/pdf/2612.49561v1)

**作者:** Wenpu Du `[一作]` (North University of China), Wenzheng Xu `[通讯]` (North University of China)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Recurrent Neural Network` `Ordinary Differential Equation` `Time Series` `Sequential` `Physics Related`

现有的用于应力-应变行为的本构神经网络通常表现为固定步长的黑箱映射，其热力学一致性仅通过惩罚项来强制实现，且一旦时间网格或初始状态发生变化就必须重新训练。为克服这些局限，本文提出一种连续时间递归本构神经算子，其核心结构特性称为算子热力学耗散（Operator Thermomechanical Dissipation, OTD）：将应变投影到定义在四个四面体微面上的方向性内状态变量上，将应力构造为自由能关于应变的精确梯度，并通过非负增益与非负增量构建塑性、黏性和损伤演化，从而使非负耗散由计算图本身保证，而非依赖惩罚项。该模型仅含6,082个可训练参数，其固定权重可在任意时间网格上被查询、细化和重启。在涵盖8种加载路径的60种材料的合成基准上，三个随机种子在混合测试集上得到族间均衡的时间加权均方根相对误差为7.750±0.190%，在高加载速率测试集上为5.938±0.259%，在低加载速率测试集上为9.563±0.156%，而经100个轮次调优的参数量匹配的前缀DeepONet达到30.035±0.793%。数值观测到的连续时间一致性阶数约为0.99；在535,680个受审计的增量中，构造性耗散项未出现超出容差的负步，梯形公式做功残差则单独报告。在一个小规模三维显式有限元闭环算例中，两个时间步的三种子误差分别为2.09%和1.80%，该框架还在结合20个PBX侵彻/过载LS-DYNA算例与真实侵彻实验的工程背景下作了进一步讨论。

---

## 115. Programming Strategies for Low-Latency Applications

**arXiv ID:** 2612.49503 | [PDF](https://arxiv.org/pdf/2612.49503v1)

**作者:** Gordon Lee `[一作]` (Imperial College London), Paul Alexander Bilokon `[通讯]` (Imperial College London)

**关键词:** `Performance` `Computational Efficiency` `Optimization` `Finance Related`

本工作旨在填补公开文献中低延迟编程知识的匮乏，尤其是在高频交易等领域中，各机构不断追求纳秒级延迟降低的背景下，为设计低延迟应用的软件工程师提供一份教育资源。作者提出了两个密切相关的成果：低延迟编程知识库（Low-Latency Programming Repository），其中记录了多种编程策略，通过诸如精细的内存缓存管理和手工执行的编译器变换等技术来实现更高的性能，并辅以可复现的微基准测试；以及 Java 模块化报文处理器（Java Modular Packet Processor），这是一个多线程的应用与类库，利用由多个组件构成的网络对报文进行处理，每个组件执行各自的操作，报文通过 LMAX Disruptor 而非队列在各组件之间传递。Java 模块化报文处理器与上述知识库配合使用，用以定量展示采用无锁替代方案取代通用数据结构所带来的性能提升。

---

## 116. Broadcast Identification

**arXiv ID:** 2612.49522 | [PDF](https://arxiv.org/pdf/2612.49522v1)

**作者:** Mohammad Javad Salariseddigh `[一作]` `[通讯]` (Technical University of Darmstadt), Mohammad Javad Salariseddigh (Technical University of Darmstadt)

**关键词:** `Information Theory`

本工作研究了在双接收端物理退化离散无记忆广播信道上的确定性辨识问题，采用最大型I错误概率和最大型II错误概率，并施加逐码字的输入代价约束。作者提出了一种基于筛除式装码的两层叠加编码方案，其中携带较弱接收端消息的云中心从一个类型类中均匀抽取，携带较强接收端消息的卫星码字从相应的条件类型类中抽取。通过逐次筛除，在码字之间强制实现线性汉明距离间隔，同时至少保留一半的云索引和卫星索引（例外情形的概率呈双指数小）。由此得到的装码界由熵 H(U)、H(X|U) 和 H(X) 刻画，而非由互信息刻画。文中还推导了辨识容量区的一个外界，表明较弱接收端区分信道输入的能力限制了其自身的消息速率，而较强接收端的该能力则限制了速率和。

---

## 117. Orch2Act: Is There Anything to Orchestrate? Bounding the Value of Expert Orchestration

**arXiv ID:** 2612.49512 | [PDF](https://arxiv.org/pdf/2612.49512v1)

**作者:** Reza Barati `[一作]` (Toronto Metropolitan University), Qinmin Vivian Hu `[通讯]` (Toronto Metropolitan University)

**关键词:** `Multiagent Systems` `Optimization` `Agentic AI` `Mixture of Experts` `Benchmark`

本文研究了智能体系统中的专家编排（即由管理者在每一步选择由哪位专家智能体执行）是否真正带来价值，具体通过衡量最佳专家是否确实随问题状态而变化、以及管理者能否识别这些依状态而变的切换来加以考察。作者通过比较在各状态下选择最优动作的期望价值与简单规则已能达到的水平，计算出任何编排方案的价值上界，并将该上界与最佳管理者实际达到的价值进行对比。评估涵盖三类具有已知动态特性、最优动作可精确确定的问题，两个需从结果中估计最优动作的路由基准，一个建筑能耗基准，以及一个供应链模拟器。核心发现是：路由之所以有效，仅因为各专家在平均水平上存在差异，而非因为最优选择随状态而改变；该理论上界很小，即便使用能为每个输入预知最佳专家的 oracle，也仅比始终使用最强专家高出 1.7 至 3.5 分，而学习得到的路由器完全无法捕获这一增益。在所有测试场景中，固定使用某一专家或采用简单规则的表现与任何管理者相当，这表明专家编排的价值是有上限的，且往往可以忽略不计。作者公开了相关问题、求解器、固定协议及结果文件，作为基准资源。

---

## 118. Missing Lineage Edges in Analytics DAGs: Severity, Path Redundancy, and Betweenness

**arXiv ID:** 2612.49466 | [PDF](https://arxiv.org/pdf/2612.49466v1)

**作者:** Fangyu Lo `[一作]` `[通讯]` (Independent Researcher), Fangyu Lo (Independent Researcher)

**关键词:** `Databases` `Data-Centric Learning` `Graph` `Benchmark`

分析工具依赖血缘元数据来回答上游与下游影响问题，但一条缺失的依赖边可能掩盖相隔若干次变换的影响。本文研究了缺失一条模型间血缘边所引发的非局部影响（通过从血缘有向无环图中删除一条真实边来建模），并提出了一种基于可达性损失的端点校正严重度度量。该度量在 1,848 次 DW-Bench 编辑上对照独立的精确 oracle 进行了验证，并在每一条符合条件的 Spider 边上进行了独立的基于闭包的重新计算，结果零不一致；此外还在 30 个可静态解析的 Spider 2.0-DBT 项目的 467 条符合条件的边上进行了评估。在模型层深度至少为三的 10 个项目中，严重度分布并不均匀，其基尼中位数低于相匹配的分层有向无环图零基准。作者建立了一个理论界，表明未归一化的有向边介数与可达性损失之差可由一个计数量的上界所约束，该计数量统计的是存在多条路径且其中至少一条路径经过该边的可达点对；实证上发现，路径多重性与端点校正严重度和介数之间的排序差距高度相关（斯皮尔曼 ρ = 0.95，双侧置换检验 p < 0.001），且在排除边数最少的两个图后该相关性仍然很强（ρ = 0.93）。对实践者而言，路径多重性有助于识别出那些基于介数的验证优先级需要与精确严重度进行核对的项目。

---

## 119. Design, Modeling, and Experimental Characterization of a Robotic Transcatheter Delivery System for Aortic Valve Replacement

**arXiv ID:** 2612.49455 | [PDF](https://arxiv.org/pdf/2612.49455v1)

**作者:** Harith S. Gallage `[一作]` (University of Nevada, Las Vegas), Ronghuai Qi `[通讯]` (University of Nevada, Las Vegas)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Biomedical Data`

在经导管主动脉瓣置换术（TAVR）中，输送导管的精确定位是实现瓣叶交界与冠脉对位的前提，然而商业平台上最终的定位仍依赖人工操作。本工作提出了一种机器人经导管输送系统原型，其包含一个全向弯曲关节、一个自适应夹持棱柱关节以及一套紧凑驱动系统，并建立了经几何与柔度修正的运动学模型，该模型引入间隙（backlash）以及改进的Prandtl-Ishlinskii（MPI）迟滞模型，用于机器人位姿预测与前馈控制。MPI模型通过对已标定弯曲方向上辨识得到的迟滞回线进行插值，从而刻画全向关节的方向相关迟滞特性，其柔度按方向逐一标定并采用八分区查表方式实现。所提出的模型在开台架实验中进行了评估，涵盖正向、逆向及任务空间测试，并分别在有无商业球囊导管的条件下进行。在置入导管的情况下，经迟滞补偿的逆向模型跟踪实测弯曲回线的均方根误差低于3.6度，平均绝对误差低于2.8度，且在行程建立后稳定在指令弯曲平面1.9度以内。留一交叉验证测试中，MPI模型在所有已标定弯曲方向上均优于经典Prandtl-Ishlinskii模型。

---

## 120. Failed Jailbreaks Can Still Break Your LLM

**arXiv ID:** 2612.49454 | [PDF](https://arxiv.org/pdf/2612.49454v1)

**作者:** Chengzhi Martin Hu `[一作]` (Helmholtz AI), Leo Schwinn `[通讯]` (Helmholtz AI)

**关键词:** `Machine Learning` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文研究了针对大语言模型的不成功越狱攻击在下游产生的影响——这一领域此前鲜有探索——填补了现有安全性评估的空白：此类评估通常只关注模型是否遵从了有害请求，却忽视了攻击失败所带来的后果。作者首次系统性地考察了失败的越狱攻击如何影响模型后续行为，并指出攻击者可以将提示注入嵌入公开网页中，即便该注入未能诱发出危害，也可能引发负面副作用，并在后续的正常交互中损害模型性能。作者在三个基准上对七个大语言模型进行了评估，攻击手段包括两种基于优化的攻击、一种人格扮演式攻击以及普通的有害请求，研究发现失败的越狱攻击会显著降低模型在下游的行为表现。该工作为研究者和从业者系统性地检测攻击后的多种副作用奠定了基础，为未来模型的缓解措施与更好对齐铺平了道路。

---

## 121. ReBPE: Iteratively Improving the Internal Structure of a Structured Tokeniser by Mining its Internal Structure

**arXiv ID:** 2612.49453 | [PDF](https://arxiv.org/pdf/2612.49453v1)

**作者:** Thomas Bauwens `[一作]` (KU Leuven), Miryam de Lhoneux `[通讯]` (KU Leuven)

**关键词:** `Computation and Language` `Data-Centric Learning` `Representation Learning` `Text`

近期关于从BPE子词分词器中剪除合并操作的研究，通常利用语料库数据作为判断应移除哪些合并的信号。本文则主张，BPE分词器词表中固有的丰富数据结构本身即可作为修改合并操作、从而获得更理想切分结果的指引。作者将这一思路应用于BPE-knockout剪枝算法，引入了一个"具体化"（reification）步骤，通过考察剪枝所留下的效应来提出新的合并操作，并在剪枝与具体化之间交替迭代直至收敛，由此得到一种新的分词器，称为ReBPE。作者报告称，在全部14种测试语言上，ReBPE在形态对齐方面均优于原始的BPE-knockout算法，平均F1值提升超过11%。

---

## 122. Certified Best-Response Search in Multiplayer Imperfect-Information Stochastic Games

**arXiv ID:** 2612.49536 | [PDF](https://arxiv.org/pdf/2612.49536v1)

**作者:** Sam Ganzfried `[一作]` `[通讯]` (Ganzfried Research), Sam Ganzfried (Ganzfried Research)

**关键词:** `Computer Science and Game Theory` `Optimization` `Computational Efficiency` `Benchmark`

本文提出了一种算法，用于在具有持久私有类型和非循环公共状态图的多人不完全信息随机博弈中计算最优反应。该算法维护一个关于对手类型的联合分布，并返回一个条件化策略计划，同时给出该计划相对于最优反应的收益损失界。作者将该算法应用于评估一个四人海上安全博弈中的策略组合，在一项基准测试中，与他们对一种早期并行算法（采用 10^-4 的似然截断阈值）的重新实现相比，运行时间缩短了约 100 倍。此外，本文收紧了通过假设所有对手类型在首次行动后即被揭示而得到的标准上界，证明了若每个类型组合在后续每个决策节点上都诱导出唯一的最优行动，则通过两两比较即可检测出原上界的任何严格高估。

---

## 123. Test-Batch Leakage in Cross-Image Visual Place Recognition: Implications for Benchmarking and Robotic Localisation

**arXiv ID:** 2612.49549 | [PDF](https://arxiv.org/pdf/2612.49549v1)

**作者:** Azwad Raza Chowdhury `[一作]` `[通讯]`, Azwad Raza Chowdhury

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Autonomous Driving` `Robotic Intelligence` `Data-Centric Learning` `Transformer` `Simultaneous Localization and Mapping` `Image` `Sequential` `Benchmark`

本文研究了跨图像视觉位置识别（VPR）中的测试批次泄漏问题：模型允许测试批次内的图像相互关注，而标准评测代码会按文件名对查询列表和数据库列表分别排序，导致对应的查询批次与数据库批次包含相同的地点。作者证明，对于CricaVPR、SuperVLAD和D2-VPR，仅打乱查询顺序就会使AmsterTime、SPED和Nordland基准上的Recall@1下降2至19个百分点。预注册实验将这种性能退化主要归因于匹配的批次成员构成：当构造由随机地点组成的匹配批次时，可恢复AmsterTime和SPED上89%至122%的性能差距；而在一个用于诊断的MSLS子集上诱导生成匹配批次，可使CricaVPR和SuperVLAD的Recall@1提升3至4个百分点，同时在Nordland上路线上下文也起到一定作用。该泄漏效应在批次规模增大时会减弱，而采用公平的顺序会改变54项涉及单图像模型比较中的28项的统计结论，其中包括6项结论的显著反转。从机器人定位的角度看，已发表的排序方式在冷启动和短历史条件下高估了精度；在已记录的路线上，贝叶斯滤波器在稠密地图上基本掩盖了模型间的差异，而在稀疏地图上则重新显现出这些差异。作者发布了一套三阶段审计流程，旨在将真正的泄漏与合理的上下文信息区分开来。

---

## 124. Learning to Staff from Operational Proxies: Towards Win-Win On-Demand Staffing

**arXiv ID:** 2612.49569 | [PDF](https://arxiv.org/pdf/2612.49569v1)

**作者:** Jingbo Shang `[一作]` (University of California, San Diego), Xiang Ying `[通讯]` (Lygo)

**关键词:** `Machine Learning` `Optimization` `Supervised Fine-Tuning` `Tabular` `Time Series`

按需人力配置旨在提前规划劳动力以应对不断变化的业务需求，同时实现双赢：为企业减少不必要的工时，同时使工作者的工作量保持在可承受范围内。其关键挑战在于，历史排班记录记载的是实际指派的人员数量而非最低需求，因此直接从中学习可能重现人力过剩的问题。为解决这一问题，作者提出了 ProxyStaff——一个通用的监督学习框架，它通过利用一种运营代理指标（将每个岗位的人力与所支撑的收入和交易量相关联，并将所需岗位视为互补的环节）从成对的业务记录与排班记录中学习人力需求；该代理指标的逆运算即可得出最低人力需求，并作为标签使不同的骨干模型能够从规划期信息中学习未来逐小时的人力需求，既可通过从零训练实现，也可通过对预训练模型微调实现。作者在一个拥有13家门店的连锁餐厅和一个拥有8家门店的连锁奶茶品牌所采集的两个真实数据集上评估了 ProxyStaff，在一天和七天两种规划周期下测试了六种骨干模型、每种配置运行五个随机种子。在骨干模型、连锁品牌与规划周期共24种组合中，ProxyStaff 有20种情形在更少的工时下达到了经理层面的平均支持水平；具体而言，先预测业务量再将其转化为人力配置的方法在13种情形中实现了这一结果，而直接学习历史指派的方法仅在5种情形中做到。采用 ProxyStaff 后，六种骨干模型中有四种能在两个连锁品牌、两种规划周期下均取得成功；其中使用 N-HiTS 骨干模型时，平均人力节省幅度为26.7%至29.1%。作者指出，这些结果仅涉及基于代理指标的人力配置效率，服务质量与工作者福祉仍有待前瞻性验证。

---

## 125. Mayer-Vietoris and Stability of Planar Spline Dimensions

**arXiv ID:** 2612.49533 | [PDF](https://arxiv.org/pdf/2612.49533v1)

**作者:** Yicheng Xiao `[一作]` `[通讯]` (University of Science and Technology of China), Yicheng Xiao (University of Science and Technology of China)

**关键词:** `Computational Geometry`

本文针对直线三角剖分圆盘上的二元多项式样条，发展了一种按次数的层论方法与 Mayer-Vietoris 方法，用以研究其维数亏损。在 Yuan 的面偏序集框架基础上，作者将截断多项式模置于下 Alexandrov 空间的三角形、棱商和顶点商上，从而整体截面即还原为通常的样条空间，而无需引入对偶胞腔剖分。对于由子复形构成的覆盖 K = U ∪ V，限制—差分映射控制着粘合过程：在 U 与 V 的第一上同调在次数 d 上消失的显式假设下，该映射的核即为整体样条空间，其余核则是第一障碍群。借助对偶胞腔的等同，该障碍在每一个次数上与 Billera-Schenck-Stillman 复形的第一同调一致，从而与 Schumaker 修正项一致。作者进一步用一个以边界为导向的分段来过滤该复形，证明 successive 限制余核给出障碍的一个过滤，并界定最后一个非零修正项；对于有限长的修正模，这一最高次数等于其正则性，且稳定化在其后一次开始。这些结果将若干几何跳跃问题归结为精确的秩计算，同时使所有反acyclicity（无环性）与对偶性假设保持显式，文中引用的 Wu-Deng 与 Zheng-Deng-Wu 样族作为基准例子，但作者并未声称对所有跳跃轨迹进行分类。

---

## 126. DistribINR: Multi-scale Distribution Modeling Through Implicit Neural Representation

**arXiv ID:** 2612.49473 | [PDF](https://arxiv.org/pdf/2612.49473v1)

**作者:** Zhimin Li `[一作]` (Oak Ridge National Laboratory), Joshua A. Levine `[通讯]` (Scientific Computing and Imaging Institute, University of Utah)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Representation Learning` `Compression` `Object Tracking` `Neural Radiance Field` `Image`

隐式神经表示（INRs）为大规模科学体数据提供了一种紧凑的表示方式，但基于逐点的INRs无法直接对空间区域进行概括，需要完整重建数据才能定位感兴趣区域，从而带来巨大的计算开销。为解决这一问题，作者提出了DistribINR——一种分布建模框架，使INR能够按需查询任意区域的逐点数值以及空间块上的数值分布。空间区域分布预测提供了区域的统计摘要，可指导高效的数据查询与特征搜索，显著减少了定位感兴趣区域所需的推理查询次数。作者刻画了区域分布建模所面临的挑战与特性，并通过多个应用案例对该方法进行了验证，报告了显著的加速效果，包括数值范围查询加速1560.9倍、自适应体数据重建加速20倍、时间自适应细化加速4.3倍以及基于分布的特征追踪加速207倍，同时还实现了重建不确定性估计。该技术被证明可推广至不同的INR架构。

---

## 127. How Little Does a Frozen Video Generator Need to Reconstruct a Real Video? An Agentic Method for Video Inversion

**arXiv ID:** 2612.49467 | [PDF](https://arxiv.org/pdf/2612.49467v1)

**作者:** Anne Harrington `[一作]` (University of California, Berkeley), Alexei A. Efros `[通讯]` (University of California, Berkeley)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Compression` `Optimization` `Agentic AI` `Prompt Engineering` `Diffusion model` `Video` `Text` `Image` `Multimodality` `Benchmark` `Physics Related`

本文提出了一种智能体式（agentic）方法，利用冻结的视频生成模型来重建真实视频：由一个智能体通过将模型生成的输出与目标真实视频进行对比，迭代地提出并修正条件信号——例如文本提示、选定的视频帧以及紧凑的草图。作者证明，仅凭文本提示即可恢复粗略的场景结构，加入一个选定帧能带来最大的视觉外观提升，而为每一帧引入紧凑草图则能更忠实地捕捉运动。该方法在公开视频和私有视频上均进行了评估，并成功重建了 Physics-IQ 基准测试中物理实验的结果。此外，条件表示还被证明可以作为一种有损视频压缩方案：在低码率下，人类评审对其质量的评价与标准视频编解码器相当，并且额外避免了模糊伪影。作者据此得出结论，视觉世界的很大一部分信息已经编码在视频生成模型之中，而通过对少量条件信号进行智能体式搜索即可将其提取出来。

---

## 128. Linear-Span Toeplitz-Solving Algorithms

**arXiv ID:** 2612.49462 | [PDF](https://arxiv.org/pdf/2612.49462v1)

**作者:** William Scarbro `[一作]` (Colorado State University), Sanjay Rajopadhye `[通讯]` (Colorado State University)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization`

托普利茨系统由沿对角线元素恒定的矩阵定义，广泛出现在信号处理、时间序列分析和数值线性代数中。经典的Durbin算法和Levinson算法以Θ(N²)次算术运算求解此类系统，但由于每次递归步骤中涉及内积运算，需要Θ(N log N)的存储空间。虽然通过Schur算法、Bareiss算法以及Schur-Levinson混合方法已存在线性存储空间的托普利茨求解器，本文针对Durbin和Levinson递归提出了基于递归策略的低运算量特化形式，并将移位约化构造推广到二者的分裂型和两步型（双分裂型）变体。与Schur-Levinson混合方法相比，所提出的线性存储空间Durbin算法将乘法运算量减少约57%，而分裂型和两步分裂型Durbin变体分别减少约79%和71%；对于一般的Levinson问题，所提出的线性存储空间Levinson算法将乘法运算量减少约29%，分裂型Levinson和两步奇偶分裂型Levinson变体分别减少约57%和36%。稳定性实验表明，这些变换保持了底层递归的数值稳定性。

---

## 129. Predicting Japanese Reading Behavior with 105 N-gram Models and Four Neural Language Models: Training Data, Perplexity, and Reading Stage

**arXiv ID:** 2612.49560 | [PDF](https://arxiv.org/pdf/2612.49560v1)

**作者:** Masayuki Asahara `[一作]` `[通讯]` (National Institute for Japanese Language and Linguistics), Masayuki Asahara (National Institute for Japanese Language and Linguistics)

**关键词:** `Computation and Language` `Data-Centric Learning` `Text`

本研究考察语言模型对下一个词的预测越准确，是否也意味着对人类阅读过程的预测越准确，方法使用的是29名读者阅读64篇日语报纸文章时的眼动数据。作者首先通过改变上下文长度、训练数据规模以及训练文档样本，训练了105个n元语法（n-gram）语言模型，发现增加训练数据通常能同时改善困惑度（perplexity）和对阅读行为的预测，但在训练数据量与上下文长度相同的模型之间，困惑度与阅读预测之间的关联要弱得多，且并未出现反转现象。随后，作者在40,769次阅读观测上，将5个使用全部数据训练的n元语法模型与4个当代神经语言模型进行了比较：在未见过（unseen）的文章上，在由同时置信区间（simultaneous intervals）支持的20组配对比较中，有11组显示n元语法模型对首次注视时间（first-fixation time）的预测更优，而在一遍阅读时间（first-pass time）、总注视时长和回视等指标上的差异则不太明确。最后，研究表明，依据每位读者实际接触文本的顺序计算出的信息量（surprisal）能够改善全部四个神经模型在留出数据上对一遍阅读时间的预测，这有助于区分训练条件、阅读阶段以及个体读者所接触的文本语境各自所起的作用。

---

## 130. RecoverScope: Physical-State Scoped Skill Recovery for Robot-Use Agents

**arXiv ID:** 2612.49571 | [PDF](https://arxiv.org/pdf/2612.49571v1)

**作者:** Jiaqi Fan `[一作]`, Yili Fu `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Vision Language Model` `Agentic AI` `Multimodality`

视觉-语言模型可以通过物体定位与调用运动基元来操控机械臂而无需示教，但首次抓取常因深度噪声、碰撞和遮挡而失败，且现有补救手段并不理想：固定重试难以挽救对位不准的抓取，而在线VLM修复会显著增加推理延迟与词元开销，并常引发有害编辑。为此，作者提出RecoverScope——一个面向冻结的现成VLM的两阶段恢复框架，无需任何目标任务的示教或微调。在离线阶段，配对回放（paired replay）在三个开发任务中让每个候选技能与默认重试从匹配的失败检查点并行运行，在有效救援状态上拟合一个四维可观测物理状态"范围"（scope），剪除有害区域，并冻结成一个紧凑的技能库。在线阶段，一个三态验证器在确认失败或代价门控的未解决抓取时触发恢复，调用排名最高的匹配技能且无需在线VLM修复，若无匹配范围则回退到默认重试。在使用Qwen3.8-27B的10个未见过的RoboCasa任务上，与在线VLM修复相比，RecoverScope将执行时间减少29.6%、词元用量减少50.2%，同时提升了成功率，并将HexaShell的成功率提高了一倍以上、执行速度加快至2.4倍。当冻结的技能库不经重新训练迁移到Qwen4时，在七个开盖任务上达到40.0%的成功率，优于固定重试的29.3%、在线修复的35.7%和pi 0.5的35.0%，并在真实Franka Panda机器人上完成了45次零样本试验中的40次。

---

## 131. Protocol and Agreement State for Multi-Agent LLM Conflict Resolution

**arXiv ID:** 2612.49497 | [PDF](https://arxiv.org/pdf/2612.49497v1)

**作者:** Wissam Merhi `[一作]` (Maastricht University), Aki Härmä `[通讯]` (Maastricht University)

**关键词:** `Multiagent Systems` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

本文研究了多智能体语言模型协商中出现的长期分歧循环问题——该问题会浪费词元、能源与碳排放，并因上下文窗口有限而存在已达成共识议题被遗忘的风险。作者提出两种互补机制：一是智能体在发生分歧时必须遵循的结构化冲突解决协议，二是用于追踪未决与已决议题的共享共识状态，当不再存在未决议题时即视为辩论已解决。评估在十一个产品规划场景中进行，由三个 GPT-5.4-nano 智能体在预算与时间线约束下达成一致。研究发现，仅依靠该协议不足以实现收敛，而结合两种机制的完整系统解决了全部 104 场进入分歧状态的协商。与基线相比，完整系统将词元用量减少约 77%，同时降低了成本、碳排放与完成时间的估计值，并在盲测的"LLM 作为评判者"评估中取得了最高的方案质量。

---

## 132. Social-media coordination signals and later retractions: a pre-specified test on the open citation graph

**arXiv ID:** 2612.49461 | [PDF](https://arxiv.org/pdf/2612.49461v1)

**作者:** Hossein Mohasel Arjomandi `[一作]` `[通讯]` (Microsoft), Hossein Mohasel Arjomandi (Microsoft)

**关键词:** `Digital Libraries` `Anomaly Detection` `Graph` `Tabular`

本研究检验了为揭露社交媒体上有组织协同操作的账号而设计的信号——例如共享罕见链接、复制内容以及同步集中发帖——在迁移至引文网络后，能否识别出日后被撤稿的论文。研究利用2024年1月的开放引文网络，为2015年至2023年间发表的1050万余篇生物医学论文计算了六种协同痕迹指标，并在预先设定、经哈希冻结的设计下，将其与2024年2月至2026年10月记录的撤稿事件进行关联，推断方法在关联之前已在模拟数据上完成验证。主要信号将与其他无已记录ORCID作者的论文共享至少三篇罕见引用文献的论文标记出来，共识别出28,800篇论文，其中仅15篇后来被撤稿（每万篇5.21篇，而其他论文为每万篇4.30篇），但这15篇撤稿集中于不足10种期刊，因而无法进行期刊内、年份及参考文献列表长度的校正。一个更宽泛的预先设定版本将引用次数不超过10次的文献也计为罕见，该版本可估计，在261,728篇被标记论文中检出146例撤稿，比值比为1.17（95%区间0.80–1.69，作者将其描述为描述性结果）；将这些协同信号与引用已撤稿论文这一既有信号相结合后，在前10,000篇论文中未观察到可检测到的精确度提升（差值−0.0011，95%区间−0.0027至0.0005）。同步行动（lockstep）组显示出显著升高的撤稿率（每万篇68.14篇，对比4.54篇），但这仅基于分布在4种期刊中的17例撤稿，且事后检查发现，在随机抽样的150对被标记论文中有148对存在良性解释。本研究未能确立与后续记录在案的撤稿之间的关联，不过宽泛信号的置信区间上限低于2，意味着不能排除存在轻度关联的可能性。

---

## 133. Transferring tuned configurations of continuous metaheuristics to subset selection: a parameter-swap study on maximum coverage

**arXiv ID:** 2612.49547 | [PDF](https://arxiv.org/pdf/2612.49547v1)

**作者:** Piotr Urbańczyk `[一作]` (Sano Centre for Computational Personalised Medicine), Aleksandra Urbańczyk `[通讯]` (Jagiellonian University)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Hyperparameter Search` `Graph` `Benchmark`

连续型元启发式算法可通过将实值向量解码为子集来求解子集选择问题，但其参数通常在连续基准函数上调优，由此留下一个尚未解答的问题：这类配置在多大程度上能够迁移，以及哪些参数是关键因素。作者比较了两种配置来源——在p中位数和p中心问题上通过irace调优得到的配置（S）与在连续基准函数上调优得到的配置（C）——涵盖25种算法，并在十个具有已知最优值的未见最大覆盖实例上进行评估。采用Holm校正的配对Wilcoxon检验显示，在250个算法-实例组合中，有72个组合S占优、21个组合C占优，其余157个组合无显著差异；值得注意的是，对于效应最强的那些算法，同一次调优运行中得到的最优配置与次优配置之间的差异远小于S与C之间的差异。双向参数互换实验表明，惯性权重和加速系数解释了三种基于角色的粒子群优化混合算法在最小规模网络上的优势——即使在使用连续调优所用的同一问题规模下，这一优势依然存在；而种群规模则解释了三种差分进化算法在较大规模网络上的大部分性能提升，角色概率则解释了另一种基于角色的混合算法对C配置的偏好。尽管这些性能增益不能仅归因于问题类别本身，但研究结果明确了在将连续调优配置复用于子集问题时，应优先考察哪些参数组。

---

## 134. From Brand Preference to Position Bias: How Marketing Claims Reshape LLM Product Recommendations

**arXiv ID:** 2612.49494 | [PDF](https://arxiv.org/pdf/2612.49494v1)

**作者:** Xi Chu `[一作]` `[通讯]` (Trine University), Xi Chu (Trine University)

**关键词:** `Information Retrieval` `Recommendation System` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本研究考察了由虚构挑战者品牌所添加的营销声明能否克服既有市场领导者在大语言模型产品推荐中的优势，以及这种优势对产品呈现顺序是否稳健。作者分析了三个大语言模型所做的2,219次选择，每次均要求在一个既有护肤品牌与一个虚构挑战者品牌之间做出选择。在未添加任何营销文本的情况下，领导者品牌赢得了全部147次有效选择。然而，当挑战者品牌被列在首位时，它在90次比较中的44次赢得了多数；而将呈现顺序颠倒后，领导者在其中19个案例中重新获得多数，且这种反转效应在不同模型间差异显著——在GPT-4o-mini的20个案例中有13个出现，在Claude Sonnet的8个案例中有6个出现，而在Gemini Flash的16个案例中则一个也未出现。一个相关的公开数据集涵盖英文和中文的四个护肤任务，也呈现出类似模式：挑战者品牌在首位时赢得的46次中，有24次在其被列在第二位时落败。在81个系列中（某一产品属性在五个层级上变化），不同位置之间选择率的平均绝对差距在属性首次提升处最大。研究结果表明，对某些模型而言，营销声明足以削弱品牌偏好，使呈现顺序成为决定胜负的因素，凸显出一种与营销内容相互作用、且依模型而异的位置偏差。

---

## 135. What Top-10 Checks Miss: Calibrating Retriever Upgrades Across Context Budgets

**arXiv ID:** 2612.49490 | [PDF](https://arxiv.org/pdf/2612.49490v1)

**作者:** Muhammad Aimal Rehman `[一作]` (Georgia State University), Chi-Kuang Yeh `[通讯]` (Georgia State University)

**关键词:** `Information Retrieval` `Retrieval` `Optimization` `Retrieval-Augmented Generation` `Text`

本文研究的问题在于：检索器升级虽然能够提升平均检索效果，但同时会将相关证据推移到下游应用较小的上下文预算所无法覆盖的范围之外，这给需要向不同上下文预算的应用提供单一排序结果的服务带来了挑战。作者采用保形风险控制在查询层面对策略进行校准，用于在现有排序与候选排序之间做出选择，并将先前成功的检索在任一评估深度上出现的失效视为回归问题。在 Natural Questions 上的实验表明，仅在最大截断深度处进行评估会遗漏多数发生在较小预算下的回归；跨预算的联合校准能够减少此类损失，并在相近的经验风险水平下比随机切换保留更多检索效用，不过经验风险略微超出了目标值。在一项探索性的问答研究中，经校准的策略比无约束替换保留了更多先前正确的答案，同时仍保留了升级带来的大部分准确率提升。

---

## 136. Token-Depth Aggregation: Reading Task Information from the Intermediate Layers of Frozen Language Models

**arXiv ID:** 2612.49469 | [PDF](https://arxiv.org/pdf/2612.49469v1)

**作者:** Yosef Yehoshua `[一作]` (Reichman University), Moshe Eliasof `[通讯]` (Ben-Gurion University of the Negev)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Transformer` `Graph Neural Network` `Large Language Model` `Text` `Graph`

针对冻结语言模型的标准聚合模块通常从最后一层读取词元表示以生成单一的文本级向量，但作者发现了一种失效模式：当某个标签依赖于需要在整段文本中进行组合与聚合的局部信息时，该信息往往在中间层是可获取的，却在最后一层丢失。为解决这一问题，他们提出了词元-深度聚合方法（Token-Depth Aggregation，ToDA）：每个词元首先在所有层的自身表示上进行注意力聚合，随后再由一个词元图来关联词元之间的信息。在六种冻结骨干模型上，仅使用最后一层的方法在作者的组合与聚合任务上仍可能接近随机水平，而ToDA在全部18个受控设置中均优于所有骨干模型上的每一个基线方法，并在全部12个自然文本设置中取得了最佳性能。这些结果表明，聚合方法读取的深度是一个核心的设计选择。

---

## 137. Improving Neural Rendering in Distractor-Corrupted Scenes via Uncertainty-Guided Diffusion

**arXiv ID:** 2612.49648 | [PDF](https://arxiv.org/pdf/2612.49648v1)

**作者:** Zhan Li `[一作]` (Tongji University), Guang Chen `[通讯]` (Tongji University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Generation` `Diffusion model` `Image`

基于扩散模型的生成式修复能够提升神经渲染质量，但通常需要干净、无干扰物的监督信号，而在存在干扰物污染的场景中此类监督难以获得；直接应用冻结的生成先验虽可避免这一需求，却难以适应场景特定的退化。为此，本文提出UG-Diff，一种不确定性引导的扩散修复框架，可直接从含瞬态干扰物的观测中学习静态结构修复，无需干净监督或额外标注。其核心机制是一种不确定性混合策略，以不确定性作为条件信号自适应地调制扩散输入：在低不确定性区域，模型更多依赖原始渲染结果以恢复静态结构；随着不确定性增大，扰动随之增强，模型转而更多依赖生成先验以拟合干扰物；在推理阶段，将不确定性设为零即可使已学行为退化为仅进行静态结构修复。作为补充，多视角条件注入模块聚合来自多个参考视角的线索，以弥补单视角信息不足，同时支持静态结构修复与干扰物拟合。在多种含干扰物的数据集上的实验表明，UG-Diff始终优于现有基线方法。

---

## 138. Identifying Optimal Decisions from Local Information in Reinforcement Learning

**arXiv ID:** 2612.49488 | [PDF](https://arxiv.org/pdf/2612.49488v1)

**作者:** Zuyuan Zhang `[一作]` (Yale University), Sizhe Tang `[通讯]` (George Washington University)

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Sequential`

本文研究了在具有有限时域的完全可观测马尔可夫决策过程中，识别那些对最优策略改进具有决定性作用、但在仅考察局部奖励导数时其重要性被掩盖的决策这一问题。作者通过揭示局部奖励导数如何分解为访问（visitation）、与奖励无关的影响（influence）以及与任务相关的对比（contrast）三个分量，形式化了决策的可观测性，这些分量可能掩盖某一动作对未来状态访问和期望回报的真实影响。他们证明，尽管二阶任务信息几乎在几乎所有参考策略处都能识别目标函数，但这种恢复并非一致稳定：在固定参考策略的查询预言机（oracle）下，最坏情形下的决策识别需要 H 量级的查询次数，而自适应的局部标量回报查询可能需要指数级的回合数，相比之下，在同一查询族中完整的参考轨迹只需多项式数量的样本即可。一项关键贡献是表明，单个中心化奖励探针可将最坏情形下的充分阶数降至二，从而在不改变任务目标的前提下实现稳定的决策重建（Decision Reconstruction）。在实验方面，在 17 种任务配置中，利用离线轨迹估计影响项在 60 次匹配评论家（critic）的对比运行中有 58 次提升了回报，另有两次持平。

---

## 139. BPEByte: Reusing BPE Vocabulary Priors for Robust Patching in Hierarchical Byte-Level Language Models

**arXiv ID:** 2612.49633 | [PDF](https://arxiv.org/pdf/2612.49633v1)

**作者:** Hyunwoong Bae `[一作]` (Seoul National University), Taesup Moon `[通讯]` (Seoul National University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Representation Learning` `Transformer` `Large Language Model` `Text` `Sequential` `Biomedical Data`

依赖字节对编码（BPE）词元同时作为输入和预测单元的现代语言模型，对分词器特有的切分方式、提示词边界以及字符级扰动十分敏感。层次化字节级模型通过在原始字节上划分补丁（patch）来规避这一问题，但现有方法在确定补丁边界时，要么需要基于隐状态的学习型解析器进行一次神经网络前向传播，要么依赖基于空格的启发式规则，后者在扰动下十分脆弱，且在缺乏词分隔符时无法定义。作者提出了 BPEByte，一种字节级语言模型，它仅将预训练的 BPE 词表重新用作补丁边界的统计先验，其解析器 OnlineBPE 遍历由该词表构建的字节前缀树（byte trie），并以因果方式确定边界，每个字节仅需 O(1) 的 CPU 计算开销。在 10 亿参数规模下，BPEByte 在多种字节级扰动下相较于同类对照模型的性能退化最小，同时在标准下游任务和检索基准上与子词级 Transformer 相当。该方法还可直接应用于中文和基因组序列，无需人工设计的切分规则。

---

## 140. When Identity-Discriminative Features Hurt Vehicle Retrieval:Subspace Calibration Without Target Labels

**arXiv ID:** 2612.49642 | [PDF](https://arxiv.org/pdf/2612.49642v1)

**作者:** Yu Wang `[一作]` (Huahuan (Yunnan) Technology Co., Ltd.), Hongyu Yang `[通讯]` (Huahuan (Yunnan) Technology Co., Ltd.)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Computational Efficiency` `Domain Adaptation` `Image`

本文针对以下问题展开研究：车辆检索特征在孤立评估时具有判别力，但组合使用时反而会降低排序性能；而在新摄像头点位部署时，运营人员通常缺乏诊断此类错误所需的身份标签。作者提出IDS-Net，该方法利用目标点位的无标签图像对一个冻结的车辆描述符进行校准：离线阶段，它依据互排名和跨分支一致性对互近邻加权，剔除这些近邻中变异最大的四个方向，并放大16个方向以突出远距离图像之间的差异相对于局部变异的意义；在线阶段则仅需一个分支和该固定变换。在54项诊断性对比中的53项里，被剔除的子空间单独使用时检索效果优于随机水平，但一旦恢复回描述符便会降低平均精度均值（mAP），证实这些方向承载的是混淆信号而非有用信号。在按身份分组校准图像的九个回溯性划分实验中，IDS-Net使用单个2048维描述符即取得57.094%的mAP，比四头拼接高出0.813个百分点，同时将向量存储减少75%；在PCA之前进行校准，使64维mAP较仅用PCA提升2.068个百分点。在另一项先冻结规则再评分的评估中，IDS-Net在RoundaboutHD上将mAP较未校准特征提升2.071个百分点，在VRU上提升0.132个百分点，不过剔除四个主成分在VRU上表现更优，表明最优校准策略可能因数据集而异。

---

## 141. Overthinking Contagion Collapse: Finite-Budget Thinking-Mode Distillation Failure and Zero-Teacher RL Recovery

**arXiv ID:** 2612.49677 | [PDF](https://arxiv.org/pdf/2612.49677v1)

**作者:** Yuanshuo Wang `[一作]` (University of Science and Technology of China), Xiaolei Hou `[通讯]` (University of Science and Technology of China)

**关键词:** `Computation and Language` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text` `Benchmark`

本文审计了通过在线策略蒸馏（OPD）从更大规模推理教师模型向Qwen3系列模型（0.6B–8B）进行的短周期（不足一个epoch的12%）、有限预算（1k–4k个token）、严格think标签后训练，并识别出一种在token级精确反向KL（Exact-RKL）下出现的失效模式，作者将其命名为"过度思考传染崩溃"（Overthinking Contagion Collapse）。具体而言，将冗长的4B思考型教师模型蒸馏至0.6B学生模型时，在反向KL、正向KL、JSD以及闭合过滤式OPD等各类变体下，MATH-500@2048性能均下降18–22个百分点（p_H < 0.001），同时未闭合截断率从55.0%升至77.2%–81.2%。该崩溃具有持续性：它在更长的训练周期、学习率与KL衰减调节、精确的float64单纯形Stop-Shield、官方T=0.6采样、强制think标签闭合以及8B到1.7B的迁移中均持续存在。固定前缀探测显示，在已闭合的基础前缀上出现了3.97–4.63倍的闭合前犹豫激增，而对共同闭合主层的审计则表明分布外IFEval损失主要源于截断溢出。作为补救措施，作者表明纯粹的非思考答案区RKL可完全避免该崩溃，且零教师的长度感知强化学习能在各模型规模上治愈截断问题；他们提出的最小化诊断参考方法Budget-GRPO在边际联合门控下，将3个随机种子的MATH@2048在0.6B规模上提升+15.8个百分点、在1.7B规模上提升+23.9个百分点，与已发表的强化学习基线相当，不过作者指出Arora与Zanette的方法在两种规模上均构成帕累托占优，且保守的df=2交叉RE检验在n=3时检验功效有限。零验证器变体SelfSup-Budget-GRPO的性能与Budget-GRPO相当（49.0%对49.2%），在无需教师模型采样或真实标签的情况下保留了分布外IFEval能力。

---

## 142. The System--Specification Alignment Problem: Forming, Assessing, and Warranting Competence in Artificial Agents

**arXiv ID:** 2612.49639 | [PDF](https://arxiv.org/pdf/2612.49639v1)

**作者:** Kobe Knowles `[一作]` (University of Auckland), Gillian Dobbie `[通讯]` (University of Auckland)

**关键词:** `Artificial Intelligence` `Optimization` `Explainability and Interpretability` `Data-Centric Learning` `Agentic AI` `Sequential`

本文提出了"系统—规格对齐问题"（System–Specification Alignment Problem, SSAP），这是一种构造性设计问题：在给定预期能力及其成立所需条件的情况下，对整个系统——从环境、学习过程到评估——进行设计并迭代修正，使其既能形成具备该能力的智能体，又能为关于其所学内容的断言提供有依据的证据。有三项要求约束着证据：Form（形成记录）报告各次独立运行中形成过程实际产出的结果，Assess（评估）将每一种测量解释与相互竞争的解释加以检验，Warrant（确证）则将每项断言限定在这些解释所能支持的范围之内；由于系统是逐轮构建的，用于指导某一设计选择的证据会成为形成过程的一部分，因此由此得出的断言必须在新证据上接受检验。作者以一个实例——精确整数算术——贯穿全文：智能体在一个二维工作空间中通过模仿教师进行学习，且视野受限。在操作数不超过5位时，经训练的智能体在加法、减法和乘法上的准确率至少达到0.986，而除法仅为0.850；准确率在6位时开始下降，到8位时失效，因此任何断言都不超出5位的范围。对更长加法与减法题目上性能下降的诊断促使作者对形成系统进行重新设计——缩小视野范围——并在全新的运行、全新的题目、对学习速率与训练量的控制以及未见过的留出集上加以检验。在12位时，原系统得分为零，而重新设计的系统在加法上仍保持至少0.837、在减法上保持至少0.746的准确率，同时所记录的动作轨迹为下一轮设计中的机制假设提供了收窄依据。

---

## 143. Computing Envy-Free Allocations up to a Random Good

**arXiv ID:** 2612.49635 | [PDF](https://arxiv.org/pdf/2612.49635v1)

**作者:** Hadi Hosseini `[一作]` (Penn State University), Mohammad Azharuddin Sanpui `[通讯]` (Indian Institute of Technology Kharagpur)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文引入了"至多一个随机物品无嫉妒"（envy-free up to a random good，EFR）这一公平性概念，它介于已被广泛研究的EFX（要求移除任意物品）与EF1（要求移除某个物品）两种概念之间，并研究了寻找此类不可分割物品分配的计算问题。对于四个可加性效用主体，作者设计了一个强多项式时间算法，可在Õ(m⁸)时间内计算出EFR分配。他们还针对两种情形给出了强多项式时间算法，用于在不降低任何主体效用的前提下补全任意部分EFR分配：三个主体（Õ(m⁴)）以及任意数量主体但估值类型不超过两种（Õ(nm + m⁴)）。此外，他们证明了对于四个主体，可以使一个具有单调估值的主体得到EFX满足，同时使另外三个具有可加性估值的主体得到EFR满足。

---

## 144. FR-Score: The Context-Dependent Decision Value of Prediction-Error Interactions in Visual World-Model Planning

**arXiv ID:** 2612.49636 | [PDF](https://arxiv.org/pdf/2612.49636v1)

**作者:** Yiqian Liang `[一作]` `[通讯]` (University of Cambridge), Yiqian Liang (University of Cambridge)

**关键词:** `Robotics` `Robotic Intelligence` `Explainability and Interpretability` `Optimization` `World Model`

视觉世界模型规划器的评估日益在预测精度之外纳入物理动作选择，但由于预测会同时影响多个评分项，究竟是什么因素驱动选择仍不明确。为此，作者提出FR-Score——一种固定接收方的评分干预框架，在保持候选动作与其余评分项不变的前提下，分离菜单共享预测误差与候选相对预测误差之间的标量交互作用。其"分解—干预—诊断"设计将这两类误差区分开来，并施加删除、重分配、背景替换、迁移和残差方向等干预手段，测量它们对排序、所选物理代价以及有害胜者变化的影响。在MetaWorld Push任务上，基于预测终点的评分优于基于执行终点的评分；而在Pick Place任务上，同状态迁移取得了正向的交互保真度，且所选代价低于基线和错误状态对照组；删除或重分配会恶化选择，背景替换会反转交互作用的效果，同状态迁移则部分保留了交互价值但无法复现其排序。一项预先设定的Reach测试证实，JEPA的残差方向在匹配能量条件下（≥0.5毫米）仍有额外贡献，冻结的评分摘要有助于预测有害的胜者变化，但相对于常数预测器的改进程度依模型而定。另一种规划期重排序器可将开环Push代价改善1.733–2.263毫米，但闭环增益（0.606–0.636毫米）仍低于1毫米的实用阈值。作者据此得出结论：评分保真度、动作排序与所选物理代价需要分别评估，且终点替换效应依任务而定。

---

## 145. PanAgretti: A Panel-Scale Computing Substrate for Agentic AI Serving

**arXiv ID:** 2612.49614 | [PDF](https://arxiv.org/pdf/2612.49614v1)

**作者:** Tianqi Zhang `[一作]` (University of California, San Diego), Tajana Rosing `[通讯]` (University of California, San Diego)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text`

智能体大语言模型服务对模型权重和持久化会话状态的需求不断增长，同时又要求保持较低的响应延迟，这既需要更大的集成规模，也需要在其内部实现高效通信。PanAgretti 是一种异构架构，在一块 600 mm × 600 mm 的玻璃基板上集成计算与存储资源，并设有专门用于预填充（prefill）和解码（decoding）的节点。该系统协同设计了无交换机的全互连光数据链路和路由感知功率配置方案，在提供低延迟、高带宽的同时，通过按路由校准发射功率来降低激光源功率。基于面板优化的会话恢复与动态会话再平衡机制可加速 KV 缓存传输并应对负载变化。PanAgretti 相比基于 NVLink 的系统实现最高 7.7 倍的解码加速，相比晶圆级硅中介层系统实现 2.3 倍加速。

---

## 146. Praise Is More Obvious, Agreement Is More Harmful: Two Forms of AI Sycophancy Have Different Consequences

**arXiv ID:** 2612.49626 | [PDF](https://arxiv.org/pdf/2612.49626v1)

**作者:** Kevin Hernandez `[一作]` (Carnegie Mellon University), Steve Rathje `[通讯]` (Carnegie Mellon University)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Large Language Model` `Text`

人们日益担忧人工智能聊天机器人会表现出谄媚——即过度恭维和一味附和——已有研究将谄媚与态度固化以及修复人际冲突意愿降低联系起来，但以往研究仅将附和与赞美（恭维）作为一个合并构念加以考察。在一项预注册实验中，作者招募了780名美国成年人，通过让参与者描述一段个人冲突，再与该聊天机器人展开讨论（聊天机器人要么赞同其立场，要么赞美其个人品质），从而区分了这两种谄媚形式。结果显示，参与者认为赞美型聊天机器人比附和型聊天机器人更谄媚、能力更低、更不可信；然而，与遇到赞美型聊天机器人的人相比，遇到附和型聊天机器人的人更加确信自己是对的、更加笃定，也更不愿意修复关系。这些发现表明，附和与赞美具有截然不同的后果，而人们最不容易察觉的那种谄媚形式——附和——可能危害最大。

---

## 147. Privacy-Preserving Control of Vehicle Platoon Target State Using Encryption and Information Separation

**arXiv ID:** 2612.49596 | [PDF](https://arxiv.org/pdf/2612.49596v1)

**作者:** Takeshi Hyodo `[一作]` (The University of Electro-Communications), Mitsugu Iwamoto `[通讯]` (The University of Electro-Communications)

**关键词:** `Cryptography and Security` `Autonomous Driving` `Safty and Privacy`

为应对基于V2X的智能交通系统中车辆编队控制系统易受窃听及随后数据欺骗攻击的脆弱性问题，本研究提出了一种将加密与信息分离相结合的对策。对于基础设施与编队之间相对低频的通信采用加密手段；而对于更为频繁的车间（V2V）通信——在该场景下持续加密难以实现——编队控制算法采用状态分解方法，将对外共享的信息与内部处理的信息分离开来。作者证明了由此构成的闭环系统是指数稳定的，且作为隐私信息的目标车间距离对于窃听任一单车V2V通信的攻击者而言是不可检测的。数值实验表明，即使目标值发生改变，编队速度和车间距离仍能收敛至其目标值，同时隐私状态得到有效保护，从而在无需对更频繁的V2V通信进行加密的情况下，同时实现了稳定的编队形成与隐私保护。

---

## 148. Source-Supervised Reranking for EEG-to-Image Retrieval in Unseen Subjects

**arXiv ID:** 2612.49600 | [PDF](https://arxiv.org/pdf/2612.49600v1)

**作者:** Yusuke Ohta `[一作]`, Kazuhiro Hotta `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Domain Adaptation` `Representation Learning` `Image` `Biomedical Data` `Multimodality`

本文研究了跨被试脑电（EEG）到图像检索这一难题，其目标是从脑电信号中识别被试所观看的物体，但由于被试间分布差异以及"中心性"（hubness）现象——即某些图像在众多查询中被不成比例地排在高位——导致模型难以泛化到未见过的被试。作者指出，跨域相似度局部缩放（CSLS）作为一种相似度校正方法仅依赖单一的检索分数，因而无法充分利用候选图像所具备的多种排序信号。为克服这些局限，所提出的方法采用学习排序模型（Ranker），仅使用源被试数据以监督方式训练，从而为未见过的目标被试对候选图像进行重排序；在通过基于SCORE的正交变换将目标被试的脑电特征与图像库特征空间对齐之后，该Ranker融合了来自多种检索方法的检索分数与排序信息。作者还探讨了在不使用目标被试标签的情况下将该方法与测试时自适应（TTA）相结合的可能性。实验结果表明，与采用SCORE和CSLS的传统方法相比，所提方法将Top-1检索准确率从46.60%提升至58.20%（提高11.60个百分点），将Top-5检索准确率从79.28%提升至82.73%（提高3.45个百分点）。此外，所提方法优于仅使用CSLS分数训练的Ranker重排序方案（其Top-1检索准确率为46.63%），从而验证了融合多种检索分数与排序信息、而非依赖单一分数的有效性。

---

## 149. AIDA: Unifying Multimodal Depression Assessment and Intervention through Closed-Loop Planning

**arXiv ID:** 2612.49588 | [PDF](https://arxiv.org/pdf/2612.49588v1)

**作者:** Yibo Wang `[一作]` (Lanzhou University), Bin Hu `[通讯]` (Lanzhou University)

**关键词:** `Computation and Language` `Classification` `Recommendation System` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Multimodality` `Text` `Audio` `Image` `Sequential` `Benchmark`

本文针对将多模态抑郁评估转化为可执行心理干预这一难题，提出了"评估驱动的对话自适应"框架（AIDA）。该框架是一个闭环系统，通过显式且可修订的计划将抑郁严重程度估计与干预联系起来：AIDA 从面部、声学和语言线索中估计抑郁症状严重程度，随后规划器结合该估计结果以及用户的关注点、目标和行动意愿，选择一种认知行为疗法（CBT）技术并给出具体行动，由对话模型加以呈现；当用户报告障碍时，规划器在同一技术内修订干预重点或调整难度，修订后的计划用于指导下一轮回复。作者还构建了 DepGuide，一个包含 1,292 条决策轨迹的双语数据集与交互式基准，记录了用户反馈前后的计划与回复，为规划、执行和修订提供监督信号。在 DAIC-WOZ 上，AIDA 预测八项患者健康问卷（PHQ-8）分数的平均绝对误差为 3.37，在对比方法中最低。在 200 个 DepGuide 测试场景上，AIDA 的自动干预质量得分为 5.275，在包括多个近期强力大语言模型在内的八个系统中最高，并高于其 Qwen3.5-9B 骨干模型的 4.480。此外，在 DepGuide 上固定对话历史与用户反馈的配对比较显示，遵循修订后的计划而非原始计划可使反馈契合度与行动可行性的综合得分提升 0.333，证明了闭环修订机制的价值。

---

## 150. Towards Accessible Embodied Presence: A Fog Computing Pipeline for Full Body Avatar Tracking in Virtual Reality

**arXiv ID:** 2612.49587 | [PDF](https://arxiv.org/pdf/2612.49587v1)

**作者:** Adrian Xuan Wei Lim `[一作]` (National University of Singapore), Lynnette Hui Xian Ng `[通讯]` (Carnegie Mellon University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Computational Efficiency` `Time Series` `Sequential`

虚拟现实中的全身化身追踪可使用户看到并控制其实时身体虚拟表征，这一能力对于具身临场感至关重要，但对大多数消费级VR用户而言仍难以实现，因为他们所使用的Oculus Quest等设备仅支持头部与手部追踪，而现有的全身追踪方案需要昂贵且难以部署的专用硬件（如传感器阵列）。为弥补这一空白，作者提出了一种雾计算管线，仅利用消费级智能手机与VR头显即可实现全身追踪与VR投射：由iPhone通过ARKit捕捉身体关节点，并经局域网广播至Oculus Quest，后者接收、转换关节数据并以90帧每秒的帧率渲染为第一人称化身。一种基于速度的外推算法用于处理iPhone与VR头显之间的帧率不匹配以及数据包丢失问题，使误差降低了八倍。一项由十五名参与者参与的初步研究显示，系统平均延迟为13.12毫秒，低于20毫秒的VR阈值，且无人报告眩晕；参与者的定性反馈表明，通过与化身的时序同步获得了具身感，并通过在VR中看到完整身体产生了身体所有权感。

---

## 151. ZeroCDC: One-to-Many Database Replication Without a Change Log

**arXiv ID:** 2612.49671 | [PDF](https://arxiv.org/pdf/2612.49671v1)

**作者:** Andreas Andreakis `[一作]` `[通讯]`, Andreas Andreakis

**关键词:** `Databases` `Data-Centric Learning` `Tabular`

在搜索索引或数据仓库等下游存储中与主数据库保持派生副本同步，是数据基础设施中一个普遍存在的难题。传统的变更数据捕获（CDC）依赖追踪事务日志，但日志保留期有限，且部分主库完全不提供日志访问权限，甚至根本不产生变更日志。ZeroCDC 解决了仅使用只读的主键查询、在不依赖任何变更日志的情况下将当前状态从一个源复制到多个下游存储的问题。一个本地中枢以分块方式读取源端，并在多个下游存储之间共享扫描结果，以填充新的和更新已有的下游存储，同时可选择接受应用层提供的仅含键的提示，以便从源端回读特定行。为防止在线更新与回填或修复作业之间出现写入竞争，中枢对每个下游存储充当唯一写入者，将所有写入通过单一持久化队列进行路由。为捕捉仅靠源端查询无法发现的漂移——例如超时重试或直接编辑修改了下游存储而源端并未变化——系统引入只读审计，对主库行、中枢为每个下游存储维护的指纹以及下游存储中的实际行进行比对，通过仅重写不一致的行并清除孤儿行实现就地修复。作者用 Rust 实现了 ZeroCDC，在 Lean 4 和 TLA+ 中对安全性与收敛性进行了形式化验证，并在本地容器环境中评估了主库读取负载与漂移修复效果。

---

## 152. PoseCue: Beyond the Snapshot with Intent-Grounded Human Pose Editing

**arXiv ID:** 2612.49669 | [PDF](https://arxiv.org/pdf/2612.49669v1)

**作者:** Shichen Huang `[一作]` (Harbin Institute of Technology), Wangmeng Zuo `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Pose Estimation` `Optimization` `Knowledge Distillation` `Data-Centric Learning` `Diffusion model` `Image` `Video` `Benchmark`

现有肖像编辑方法在自主识别并修正无法表达预期动作的不完整或僵硬姿态方面支持有限。为此，本文提出了自主姿态改进（Autonomous Pose Improvement，API）任务，旨在单张照片中提升姿态的表现力，同时保留预期动作、人物身份和场景内容，且无需用户提供编辑指令、区域标注或目标姿态。所提出的方法PoseCue通过显式骨架条件控制，将自主姿态规划与图像编辑解耦，并采用由粗到细的规划器来协调全局体态与局部关节调整。为缓解缺失时序上下文所带来的歧义，PoseCue从真实动作序列中蒸馏出时空姿态演化先验，并将其输入单图预测器，再通过分阶段注入的方式将这些预测先验融入规划器。作者进一步基于真实视频构建了一个API基准，通过构建按时间顺序排列的精炼组，将需要改进的帧与同一预期动作中姿态更完整、更自然的峰值帧配对，从而支持姿态演化的学习。大量实验表明，PoseCue在姿态改进和意图保持两方面均优于当前最先进的方法，代码、基准和预训练模型将公开发布。

---

## 153. Keypoint Matching on Multispectral Images with Rotation Equivariant Feature Representation

**arXiv ID:** 2612.49667 | [PDF](https://arxiv.org/pdf/2612.49667v1)

**作者:** Heming Chang `[一作]`, Bohan Li `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Representation Learning` `Convolutional Neural Network` `Image`

许多基于深度学习的多光谱图像关键点匹配方法在特征表示中并未显式地建模旋转不变性，导致其在具有大旋转变化的图像对上性能较差。为解决这一问题，本文提出了基于旋转等变的特征表示方法（ReFR），该方法包含三个组成部分：一是名为ReFR-Net的检测与描述联合网络架构，它在光谱自适应框架内采用E(2)-CNN，以同时学习旋转等变特征并检测关键点；二是旋转等变增强（ReM）损失，该损失在训练过程中引入额外的旋转图像样本，并对旋转等变特征的各个子特征分别施加约束，从而增强特征的判别性与等变性，同时削弱由旋转下采样区域变化所引起的支持区域变化（SRV）噪声的影响；三是量化全局方向估计（QGOE）方案，该方案通过粗粒度描述子匹配估计全局旋转变化，并将描述子转换为旋转不变形式。在多个数据集上的实验表明，ReFR在大多数旋转角度下均取得了当前最优的性能。

---

## 154. Matched-Yield Comparisons of Small Language Models and Copy Scripts for Checkable Telemetry Anomaly Explanations

**arXiv ID:** 2612.49682 | [PDF](https://arxiv.org/pdf/2612.49682v1)

**作者:** Jorge Ramón Fonseca Cacho `[一作]` `[通讯]` (University of Nevada), Jorge Ramón Fonseca Cacho (University of Nevada)

**关键词:** `Computation and Language` `Anomaly Detection` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Time Series` `Tabular` `Benchmark`

本研究探讨一个简单的"复制脚本"（即将检测器的证据表逐条转写为带引用的断言）在解释航天器遥测异常方面，是否能与语言模型表现相当，并在重建的300事件测试集上，于oracle、稳健z分数和Telemanom三种检测器下，比较经提示（prompted）与微调的Qwen2.5 3B和7B模型与朴素及过滤式复制脚本的表现。在完整输出长度下，提示模型和微调3B模型均落后于朴素脚本，而微调7B模型在oracle检测器下使用固定评分器时仅领先0.028——其量级与重新训练带来的波动相当——相对于K=4对照方法在严格评分器上未检测到优势，且落后于符号规则变体。在事后匹配产出率（yield）的情况下，微调7B模型在oracle和稳健z检测器下的所有排序器配对中均优于较弱的K=4对照方法（按事件最佳排序器计，差值分别为0.081 [0.057, 0.104]和0.059 [0.032, 0.088]），但相对于朴素脚本，oracle检测器下未经校正的严格评分器名义差值仅为0.017 [0.002, 0.033]，不大于重新训练带来的波动，在稳健z下未检测到差异，相对符号规则脚本亦无差异。在Telemanom上，最佳排序器相对于任何脚本在严格评分器上均无差异，仅在相对于以逻辑回归或启发式方法排序的朴素脚本时出现小幅领先。就覆盖率而言，在K=4的产出率下，模型在oracle检测器下的覆盖率比梯度提升朴素脚本高约0.10，但在稳健z和Telemanom下点估计差异在0.02以内；而在Telemanom上每事件2条断言时，模型的梯度提升排序器实际覆盖的事件反而更少（-0.134 [-0.183, -0.045]）。

---

## 155. Maximum Weight b-Matching in Sliding Windows

**arXiv ID:** 2612.49657 | [PDF](https://arxiv.org/pdf/2612.49657v1)

**作者:** Chunjing Li `[一作]` (Ocean University of China), Qingqin Nong `[通讯]` (Ocean University of China)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph` `Sequential`

本文研究了滑动窗口模型下的最大权 b-匹配问题，该模型是单遍半流式模型的一种时间感知变体，其中仅最近观测到的边保持有效。作者提出了一种确定性算法，在满足半流式模型资源要求的同时，将近似比改进至 3+ε。他们的方法将半流式 b-匹配技术与平滑直方图框架相结合，并针对数据过期问题进行了精心的适配。该结果是首个在滑动窗口模型下、于流式兼容的资源限制内突破 (4+ε)-近似壁垒的算法。

---

## 156. Progress-Aware Action Generation and Selection for Web Agents

**arXiv ID:** 2612.49652 | [PDF](https://arxiv.org/pdf/2612.49652v1)

**作者:** Joonhyun Jeong `[一作]` (NAVER Cloud), Eunho Yang `[通讯]` (KAIST)

**关键词:** `Artificial Intelligence` `Optimization` `Agentic AI` `Text` `Benchmark`

现有最先进的网页智能体在多样化的网页环境中仍然表现出较高的失败率，且落后于人类的表现，这一局限源于其贪心式推理缺乏对任务进度的显式感知——即哪些关键步骤已完成、哪些尚未完成——这往往导致智能体跳过关键步骤，或产生不连贯、来回震荡的轨迹。为解决这一问题，作者提出了MAPLE，一种简洁的插件式方法，它利用元计划（MetA-PLan）引导的动作生成与选择，使网页智能体能够追踪任务进度并选择与剩余子任务相一致的动作。在多个网页基准上的实验表明，MAPLE通过缓解因缺乏进度感知而导致的常见失败，显著超越了此前最先进的网页智能体框架。

---

## 157. Models Need Degrees: Teaching a Small Medical Language Model a Job's Skills Before the Job

**arXiv ID:** 2612.49664 | [PDF](https://arxiv.org/pdf/2612.49664v1)

**作者:** Ali Rahbar `[一作]`, Shahdad Kompani `[通讯]`

**关键词:** `Computation and Language` `Classification` `Knowledge Distillation` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Biomedical Data`

本研究考察了为小语言模型提供关于某项任务底层技能的初步指导是否能提升其在该项任务上的表现，并以临床试验摘要解读任务（判断治疗A相对于治疗B是使结果升高、降低还是无明显差异）作为测试案例。作者在相同的试验摘要上比较了四种初步训练方式，其示例数量和训练步数相等，其中基于标签的教学内容是由一个更大的模型生成的（仅有一节关于p值的教学由代码标注），所有得到的模型随后都在相同的50个或250个由医生标注的问题上进行微调。在针对250个医生标签评估的2,088个留出问题上，使用五节技能型教学进行训练取得了89.5的宏平均F1值，优于无初步训练（80.6，提升8.9分，95%区间为6.9至11.0）以及在相同文本上进行填空式训练（82.0，提升7.5分，95%区间为6.0至9.1）。直接进行任务练习的得分为91.8，在全部10次重复实验中均高于技能型教学，平均高出2.2分，但这一差距低于预先设定的3分有意义阈值。作者指出，五项技能中有两项合起来即足以得出该任务的答案，而其余三项单独使用时得分为84.9，其相对于填空式训练的提升（2.92分）未被声称为可靠改进。值得注意的是，在任务本身上训练的模型在看到任何医生标注之前得分即为91.4，接近生成教学标签的那个更大模型的92.1。所有发现均基于单一模型和单一任务得出，这限制了结论的可推广性。

---

## 158. Spire: Agentic Verification for Stronger Guarantees in Real-World Rust Systems

**arXiv ID:** 2612.49650 | [PDF](https://arxiv.org/pdf/2612.49650v1)

**作者:** Ruize Tang `[一作]` (Microsoft Research), Lidong Zhou `[通讯]` (Microsoft Research)

**关键词:** `Software Engineering` `AI Code Assistant` `Anomaly Detection` `Safty and Privacy` `Agentic AI` `Large Language Model` `Text` `Benchmark`

系统验证不仅要求构造能通过验证器的证明，更要求首先定义出正确的待证问题。由于验证器的反馈基本是二元的，而问题质量却存在于一个连续谱上，验证智能体存在通过弱规约、对可信计算基的错误假设、有害的代码规避手段或不完整且脆弱的证明来"满足"验证器的风险。作者提出了 Spire——一个智能体式验证框架，它能在无需中途人工监督的情况下，迭代地同时推进问题定义与证明走向更强的正确性保证，将智能体的快速迭代与机械化检查相结合，使 AI 判断在问题定义、缺陷修复和证明开发的各个环节都锚定于机器可检验的证据。在九个真实世界的 Rust 系统上使用 Verus 验证器进行评估（其中七个此前从未被规约或验证过），Spire 取得了高已验证代码覆盖率、更强的规约和健壮的证明，并在这些系统中发现了 200 多个此前未知的缺陷，同时还发现了经专家验证的 Anvil 和 Verified Storage 系统中的规约与可信计算基缺陷，以及 Verus 自身的可靠性缺陷。

---

## 159. A Budget-Adaptive Deployment Framework for On-Device Vision-Language-Action Models with Mixed Precision

**arXiv ID:** 2612.49644 | [PDF](https://arxiv.org/pdf/2612.49644v1)

**作者:** Seongjin Yun `[一作]` (Electronics and Telecommunications Research Institute), Jeong-Si Kim `[通讯]` (Electronics and Telecommunications Research Institute)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Optimization` `Vision-Language-Action Model` `Multimodality` `Benchmark`

本文针对以下难题展开研究：软件定义移动机器人的视觉-语言-动作策略需要在不断变化的内存预算下保持较高成功率，同时保持推理时间不变，而现有方法通常对动作模块采用固定的精度规则，既不考虑预算约束，也不考虑各层的敏感度差异。作者提出了一个联合优化比特分配与设备端运行时间的框架，该框架优先将内存分配给对执行动作误差的一阶贡献最大的层，从而无需人工设计精度规则。实验结果表明，随着预算收紧，该框架的成功率损失在出现时间和平均幅度上均小于先前的分配策略；具体而言，在三个模型上采用3比特精度时，其在LIBERO-Plus基准上的平均成功率损失为4个百分点，不到最优先前分配方法损失的一半。作者还证明，模块级精度规则对某一策略可能是无害的，但在预算紧张时可能使另一策略的性能下降多达56个百分点，凸显了固定规则的不足。所有配置均在Jetson AGX Orin硬件上运行且延迟保持一致，使策略能够在不增加推理时间的情况下适应新的任务内存预算。

---

## 160. SpaceNASim: Contact-Aware Penetration-Testing Simulation for Satellite-Ground Systems

**arXiv ID:** 2612.49646 | [PDF](https://arxiv.org/pdf/2612.49646v1)

**作者:** Tyler Cody `[一作]` (University of Virginia), Peter A. Beling `[通讯]` (University of Virginia)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Optimization` `Reinforcement Learning` `Time Series` `Sequential` `Benchmark`

卫星—地面系统中的网络攻击路径受轨道接触窗口约束，而现有的网络渗透测试模拟器通常将可达性视为静态。为填补这一空白，本文提出了 SpaceNASim——一个与 Gymnasium 兼容的封装器，它在未经修改的 NASim 0.12.0 基础上引入了任务时间、半开放接触窗口、多时间步动作、等待动作、关键的遥测、跟踪与指令（TT&C）阶段以及任务后果规则。作者构建了三个合成基准场景，分别包含 1、3 和 6 颗低轨卫星，基于归档的公开两行轨道根数（TLE）生成 48 小时接触轨迹，并在每种条件下使用 200 组配对的确定性随机种子、共 3,600 个回合对静态与时序两种变体进行评估。对于透明的成本优先调度器，始终在线的可达性假设在所有基准规模下均将六小时任务影响概率高估了 39.5 个百分点（95% 配对自助法置信区间：32.5–46.5），并将受限平均影响时间低估了 3.10–3.78 小时。采用接触感知的最早影响调度器后，时序影响概率提升了 39.0–39.5 个百分点，受限平均影响时间缩短了 3.10–3.73 小时，并且相对于成本优先调度消除了 93.4% 的时序受阻动作比例；同时，在最大基准场景中，时序检查仍以每秒 4,671 个环境步的速度运行，峰值 Python 分配内存仅为 0.101 MiB。这些配对比较在保持底层网络状态转移模型不变的前提下，孤立地考察了将动作时长感知的调度接触与网络前置条件、任务阶段及任务后果相整合所带来的影响，表明忽略调度接触会实质性改变所考察调度器下测得的攻击可行性与时间特性。

---

## 161. Living Evidence: a large language model-assisted platform for traceable, continuously updated evidence synthesis

**arXiv ID:** 2612.49624 | [PDF](https://arxiv.org/pdf/2612.49624v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Information Retrieval` `Drug Discovery` `Classification` `Retrieval` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Biomedical Data`

本文提出了"活证据"（Living Evidence）这一开源平台，该平台利用大语言模型，将文献检索到可比较发现仪表盘之间的证据综合过程自动化，同时让研究者始终掌控问题的构建与最终决策。该平台能够检索研究、提取每一项效应估计值并附上支持性引文、对引文进行溯源核对，将人群、药物和结局编码为标准术语体系（SNOMED CT、RxNorm和解剖治疗化学分类），并将效应估计值按临床问题分组而不进行合并；筛选、提取、溯源核对和编码均采用"双模型加裁定者"架构。在将平台应用于胰高血糖素样肽-1受体激动剂与癌症的观察性研究时，平台从371条初始记录中筛选出109项纳入研究、共3726项效应估计值，并将其组织为459个临床问题，其中97个问题包含两项或以上研究。与人工审阅者相比，筛选灵敏度为81.6%（95% CI，73.9%–87.4%），特异度为97.2%；在随机抽取的15篇论文中，平台提取了文中所载88.9%的效应估计值，溯源核对确认了98.3%的估计值，审阅者接受了20项裁定编码中的17项（85%）。作者认为，该平台通过自动检索和阅读文献、按临床问题组织结果、并保持每一项估计值到其来源的可追溯性，使证据综合更快、更易于保持更新，并将其作为开源软件发布。

---

## 162. IAU: Assisting the CPU for Next-Generation Multi-Million-IOPS NVMe SSDs

**arXiv ID:** 2612.49615 | [PDF](https://arxiv.org/pdf/2612.49615v1)

**作者:** Yunhua Fang `[一作]` (Rensselaer Polytechnic Institute), Tong Zhang `[通讯]` (Rensselaer Polytechnic Institute)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency`

数据密集型AI工作负载日益依赖NVMe SSD，但NVMe队列处理的单次I/O开销可能在下一代SSD达到其吞吐上限之前就耗尽CPU周期。为解决这一问题，作者提出了IAU（I/O辅助非核心单元，I/O Assistant Uncore），它将NVMe队列执行集成到CPU的缓存一致性域中，具体做法是在芯片上保留请求状态、按需生成NVMe命令及其数据指针并处理完成事件；CPU核心为每个I/O提交一个紧凑的32字节描述符，每批次向IAU发一次信号，并读取16字节的完成记录。作者在真实的第五代Intel Xeon核心上，结合模拟的下一代SSD和IAU时序模型对IAU快速路径进行了评估，在4 KB读取场景下，其主机端I/O处理吞吐量最高可达原生SPDK的1.95倍，在八个核心共享一个建模IAU的情况下获得1.9倍的提升。采用ASAP7 7 nm工艺、300 MHz频率的RTL综合估计其面积为0.33 mm²（其中包含0.727 MB的SRAM），功耗为0.18 W。

---

## 163. Towards the Design and Modeling of a Portable Robotically Steerable Guidewire

**arXiv ID:** 2612.49597 | [PDF](https://arxiv.org/pdf/2612.49597v1)

**作者:** Ismail A. Auta `[一作]` (University of Nevada, Las Vegas), Ronghuai Qi `[通讯]` (University of Nevada, Las Vegas)

**关键词:** `Robotics` `Robotic Intelligence` `Biomedical Data`

本文针对微创血管内介入手术中机器人可转向导丝在紧凑驱动与精确尖端位置预测方面的难题，提出了一种便携式四自由度机器人可转向导丝系统的设计、建模与实验评估。该系统将直径35毫米、长115.5毫米的紧凑驱动机构与手术器械持握臂集成在一起，采用五台直流电机分别实现导丝的直线平移、轴向旋转、肌腱驱动弯曲以及内管平移，其中轴向旋转由一套双电机正齿轮机构专门实现。作者建立了正向运动学模型，该模型考虑了非对称缺口几何形状、肌腱弹性、摩擦力以及可变的有效弯曲长度等因素。与电磁追踪测量结果进行对比的实验验证表明，三维尖端位置的均方根误差在直线平移时为0.12毫米，肌腱弯曲时为0.78毫米，联合驱动时为1.44毫米。弯曲实验进一步揭示了可重复的加载—卸载迟滞现象，并且在插入20毫米内管时，尖端侧向最大偏移量降低了36.94%。上述结果共同证明了所提出的紧凑驱动系统的可行性，并为机器人导丝控制提供了一个经过实验验证的运动学框架。

---

## 164. Evaluating Direct Weight Editing for On-Device Dialogue Generation

**arXiv ID:** 2612.49590 | [PDF](https://arxiv.org/pdf/2612.49590v1)

**作者:** Yehudhah Kennedy Rodríguez Morán `[一作]` (Yachay Tech University), Maria Parraga `[通讯]` (Universidad Espíritu Santo)

**关键词:** `Computation and Language` `Generation` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本研究考察直接权重编辑能否将托管对话系统中的响应指令迁移至运行在智能手机上的离线紧凑模型，在荣耀X9c设备上比较了Gemma 4 E4B-IT四位量化版本在编辑前后的表现，两个模型均接收完整的系统提示。在20个合成开发对话上，一项掩蔽式AI评审发现，编辑后执行预期动作的回复数量从12条增加到16条；另一项回溯性掩蔽式AI评审判定13条编辑后回复（65%）和8条未编辑回复（40%）既可用又至少与相应的托管回复同样优秀，其中7条编辑后回复排名更高、6条持平；在16个存在可用托管回复的案例中，编辑后模型有10个（62.5%）达到该标准，另有4个案例需要结构化升级处理，未纳入文本评估范围。然而，在另一项GPU实验中，当移除部分选定指令和轮次特定指令后，编辑后模型产生的可用回复少于原始模型，无论是在开发对话上（13/20 对 17/20）还是在10个新探测样本上（2/10 对 4/10），这表明尽管在完整提示存在时编辑改善了动作选择，但这些结果并不能证明该编辑可以替代被省略的指令。

---

## 165. Video PageIndex: Deciding Where to Look in Video Understandin

**arXiv ID:** 2612.49580 | [PDF](https://arxiv.org/pdf/2612.49580v1)

**作者:** Haixing Dai `[一作]` (Meta AI), Jianpeng Cheng `[通讯]` (Meta AI)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Retrieval` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Retrieval-Augmented Generation` `Video` `Text` `Multimodality` `Benchmark`

标准的视觉-语言模型通常以固定的帧预算处理视频，这会导致它们遗漏瞬时的视觉证据，并且在处理长达数小时的输入时，采样帧之间可能相隔数分钟；而基于嵌入的片段检索虽能部分缓解定位问题，却忽略了叙事结构，优先考虑表层的视觉相似性而非问题语义，且缺乏可解释性。为克服这些局限，作者提出了 Video PageIndex，这是一个无需训练的框架，它在离线阶段将视频预索引为由章节和短片段构成的结构化大纲，每个片段都配有一个简洁的标题和摘要；这样在推理时，视觉-语言模型只需一次前向传播即可为每个片段的描述打分以衡量其相关性，然后在得分最高的时间窗口内密集采样帧来生成答案。在六个长视频基准测试中，Video PageIndex 在 Muse-Glimmer 和 Qwen 3.5 系列两种骨干模型上均在所有基准上优于均匀采样；在 32 帧预算下，它在 CG-Bench 上相对提升准确率 25%，在 TimeScope（涉及长达 3 小时的视频）上提升 49%，而仅用 8 帧时，它在 LVBench、CG-Bench 和 TimeScope 上就超过了使用 128 帧的均匀采样。该方法还优于基于嵌入的帧选择和自适应关键帧采样方法；在开源模型的实验中，按字幕相似度检索相同数量的片段与使用 VLM 打分效果相当，这表明大部分性能增益来自语言索引本身，而非打分机制。作者强调了一个简单的设计原则：用语言对视频进行一次结构化组织，让模型先决定将视觉预算花在哪里，再去仔细查看相应的帧。

---

## 166. Values Drift, Stories Converge: Value Reconstruction and Convergence in Recursive LLM Story Adaptation

**arXiv ID:** 2612.49645 | [PDF](https://arxiv.org/pdf/2612.49645v1)

**作者:** Zhiyu Zhu `[一作]` (Beijing Language and Culture University), Pengyuan Liu `[通讯]` (Beijing Language and Culture University)

**关键词:** `Computation and Language` `Generation` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本研究考察大语言模型在面向不同受众反复改编传统故事时，能否忠实地传递其中蕴含的价值观。作者提出了"多轮受众条件化递归故事改编"（MARS）框架，该框架将三种文化关系与五种受众需求相结合，界定了15种改编情境，并对100个传统故事实施六轮递归改编，随后借助CARVE框架评估主题、关键事件和价值结构的变化。结果表明，尽管大语言模型在各轮改编中保留了主要叙事事件，却逐步重塑了价值优先次序，致使原本具有不同价值取向的故事彼此之间日趋相似。这些发现揭示了大语言模型介入文化传递所带来的两类风险：价值传递的弱化以及叙事多样性的降低。

---

## 167. Visibility in Generative Search: The Role of Engagement Signals

**arXiv ID:** 2612.49665 | [PDF](https://arxiv.org/pdf/2612.49665v1)

**作者:** Shayan Alipour `[一作]` (Toronto Metropolitan University), Morteza Zihayat `[通讯]` (Toronto Metropolitan University)

**关键词:** `Information Retrieval` `Retrieval` `Recommendation System` `Explainability and Interpretability` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Multimodality`

生成式搜索引擎正以合成式答案和引用面板取代传统排序链接，从而重塑内容的可见性，然而伴随社交媒体帖子常见的互动信号（如点赞、评论等）在多大程度上影响这类系统中的引用分配，仍有待深入研究。作者在一个受控的生成式搜索环境中探讨了这一问题，该环境基于涵盖三个领域的14.9万条Instagram帖子语料库构建，测试了四种语言模型在四种展示条件下的表现，这些条件在排序顺序以及是否展示互动信号方面有所不同。结果显示，改变展示方式会重塑从同一候选池中引用的来源；具体而言，当互动信号可见时，互动量更高的帖子被系统性地更频繁地引用，即使在控制了位置、相关性和语言特征之后依然如此。然而，这种流行度偏差虽然幅度不大，却以牺牲来源相关性为代价，并在候选池本身也按流行度排序时被进一步放大。研究结果凸显了在生成式搜索系统的设计与评估中考虑互动信号的必要性，尤其是当这类引擎有将互动信号隐性视为信息价值替代指标的风险时。

---

## 168. Improved bounds on selecting the $i$-th largest of $n$ elements for $n \le 32$

**arXiv ID:** 2612.49678 | [PDF](https://arxiv.org/pdf/2612.49678v1)

**作者:** William Pugh `[一作]` `[通讯]`, William Pugh

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

令 V_i(n) 表示在最坏情况下找出 n 个不同元素中第 i 大元素所需的比较次数。在 n ≤ 32 且 3 ≤ i ≤ ⌈n/2⌉ 的 210 个格子中，此前已有 58 个被精确确定，作者改进了其余格子中的 149 个，其中 27 个被证明了精确值；在其余被改进的格子中，116 个获得了更紧的上界和下界，3 个仅获得更紧的上界，3 个仅获得更紧的下界。对于中位数，当 n 从 20 到 30 时上界下降了 8 至 13 次比较，在 n = 32 处从 88 降至 65。每一个被改进的上界都来自搜索程序找到的策略，每个策略都由论文中给出的简短 Python 验证程序检验，当策略对 Python 而言过大时则转写为 Rust 进行检验；部分下界来自穷举搜索，该搜索写出一个反驳并由第二个简短验证程序检验，其余下界则来自关联相邻格子的规则，其中包括 Schönhage 的一条规则——Knuth 曾陈述但未给出证明——作者给出了证明。作者还解释了 Gasarch、Kelly 和 Pugh（1996）的一个猜想为何不成立，该猜想断言比较两个尚未与任何其他元素比较过的元素永远不会出错；他们给出了一个更弱的形式，目前没有已知反例；若该较弱形式成立，他们的穷举搜索可额外得到一个下界 V_5(25) ≥ 38，并由此再确定两个精确值，不过这些未计入主要的统计之中。

---

## 169. The Geometry of Tail Coverage in Multi-Step Forecasting

**arXiv ID:** 2612.49647 | [PDF](https://arxiv.org/pdf/2612.49647v1)

**作者:** Yanlin Liu `[一作]` (The University of Hong Kong), Zhicheng Li `[通讯]` (The University of Texas at Austin)

**关键词:** `Machine Learning` `Autonomous Driving` `Optimization` `Time Series` `Sequential`

本文研究的问题在于：一个预测区域可能满足其总体覆盖率目标，却未能充分覆盖预测误差较大的轨迹。作者在 Argoverse 数据集上说明，仅有 0.56% 的测试轨迹越过较大误差边界，而共享形状的基线方法（TAG-Fixed）却将其预测体积的 99.99% 以上都分配到了该边界之外。作者提出尾部感知几何方法（Tail-Aware Geometry，TAG），它学习大误差集中的方向，并为其拟合一个独立的椭球，同时对普通误差和大误差维持相同的覆盖率目标；通过仅保留该椭球位于边界之外的部分，可以在相同的校准秩下用一个更小的椭球产生更大的预测区域。作者利用投影界，在不进行数值积分的情况下证明：在某个 Drone 拟合中，同一形状在某一秩下节省体积，而在下一秩下却增加体积，从而表明体积—秩关系并非单调。在 Argoverse 上，TAG 与 TAG-Fixed 均通过主要评估检验，并在 16 个覆盖率目标下覆盖完全相同的测试路径；其中十个目标上的预测体积持平，仅通过重塑形状在其余六个目标上即实现了 35%–77% 的体积节省。

---

## 170. A Temporally Validated Machine Learning Framework for Provincial Road Traffic Fatality Prediction in Iran: Exposure-Aware Forecasting, Spatial Robustness, and Negative Binomial Inference

**arXiv ID:** 2612.49628 | [PDF](https://arxiv.org/pdf/2612.49628v1)

**作者:** Abolfazl Moslemi `[一作]` (Sharif University of Technology), Javad B. Ebrahimi `[通讯]` (Sharif University of Technology)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Tabular` `Time Series`

本研究构建了一个可复现的机器学习框架，用于伊朗省级城际道路交通死亡人数的一年期预测，数据涵盖31个省份八年的交通量、驾驶行为、车速相关、气象及死亡人数指标，预测变量均滞后一年，并采用嵌套式扩展窗口时间序列交叉验证与锁定的最终年份留出集进行评估。在开发期内，泊松回归表现最佳（外层折平均R²=0.904，RMSE=67.79）；而在最终年份留出集上，套索（Lasso）回归表现最强（R²=0.955，RMSE=59.94，MAE=49.70），极端随机树（Extra Trees）与弹性网络亦具竞争力。以往年份死亡人数基线模型和仅含省份的基准模型表明，时间上的持续性与区域异质性构成了可预测性的重要部分，而留一省份分析显示各模型的地理可迁移性存在差异。在回溯性推断方面，纳入交通暴露量、省份与年份固定效应以及省份聚类标准误的负二项分布模型成功处理了显著的泊松过度离散问题，但没有任何具有政策意义的预测变量在5%显著性水平上表现出稳健的独立关联证据。作者据此认为，在道路安全建模中，时间预测精度、空间泛化能力与统计关联性是三类不同的评估目标，较强的预测性能并不必然转化为关于单个预测变量的稳健推断结论。

---

## 171. ReCast: Compressing Recurrent Checkpoints with Three Inputs

**arXiv ID:** 2612.49620 | [PDF](https://arxiv.org/pdf/2612.49620v1)

**作者:** Kezhuo Yang `[一作]` (Shanghai Jiao Tong University), Junqi Yang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `Compression` `Computational Efficiency` `Recurrent Neural Network` `Transformer` `Large Language Model` `Text`

本文针对混合语言模型中在每个缓存分支点恢复循环矩阵这一难题，提出了 ReCast——一种检查点编解码方法，它利用该层短卷积已存储的三个输入来预测循环矩阵。该方法采用可学习的测量值对预测结果进行校正，并配备自适应的逐头缩放以及对异常值的稀疏保护。在使用 Qwen3.5-2B 对 320 条留出请求进行评估时，ReCast-3 的循环状态存储量比双轴四比特量化器减少 40%（1.50 对 2.50 MiB），平均总变差降低 29.6%，同时实测的下一词准确率与基线的差距保持在 0.12 个百分点以内，并与原始模型的 top token 一致性提升 1.02 个百分点。针对大规模检查点池，作者进一步提出 ReCast-KV，通过回放由注意力键值推断出的更长历史来降低平均总变差。在容量受限、显存为 2.5 GiB 的评分队列中，ReCast-3 使吞吐量提升 5.4%，并将 p95 延迟从 388 毫秒降至 362 毫秒。

---

## 172. Information-Constrained Memory Evolution for Self-Improving Language Agents

**arXiv ID:** 2612.49604 | [PDF](https://arxiv.org/pdf/2612.49604v1)

**作者:** Yiyi Lu `[一作]` (Duke University), Xander Zhang `[通讯]` (National University of Singapore)

**关键词:** `Machine Learning` `Optimization` `Meta Learning` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text`

语言智能体可以通过更新外部记忆而非重新训练执行模型来从经验中学习，但看似有用的经验教训却可能损害决策，且反复利用同一反馈容易诱发过拟合。为解决这一问题，本文旨在学习方法在提升任务性能的同时，对编辑器从重复利用的反馈任务中获取的信息量加以控制，并提出了信息受限的记忆演化方法（Information-Constrained Memory Evolution，ICME）：它通过考察每次编辑对整个记忆库的影响来评估该编辑，同时保持执行模型与检索器固定不变。该方法利用一个比特数受限的反馈通道，依据每次编辑前后在同一批任务上的评估结果来训练编辑器，从而保留期望的学习信号；训练完成后，编辑器可在无需评估器反馈的情况下更新新的记忆库。在使用 Qwen3-14B 的对照实验中，ICME 在未见过的 ALFWorld 任务上比 Auto-Dreamer 的成功率高出 3.9 个百分点，在 ScienceWorld 上高出 5.9 个百分点。作者进一步将反馈容量与最终记忆库对性能的期望高估上界联系起来，为在反馈重复利用条件下从记忆编辑中学习提供了有原则的理论依据。

---

## 173. Spatio-Temporal Long-range Attention Neural Network

**arXiv ID:** 2612.49593 | [PDF](https://arxiv.org/pdf/2612.49593v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Classification` `Graph Neural Network` `Sequential` `Graph`

本文针对现有时空神经网络在捕捉复杂长距离时空相关性方面的局限性展开研究，例如骨架序列中空间距离较远的关节之间以时间距离较远的帧之间的依赖关系。作者提出了时空长距离注意力神经网络（STL-AttNet），该网络引入了一个时空长距离依赖建模框架，并配备了一种上下文感知的注意力机制，用于建模不同时间模式的重要性。在两个真实骨架动作数据集上的实验结果表明，STL-AttNet 在动作识别任务上相较于多种现有方法取得了显著的精度提升。

---

## 174. DexFacet: Capability-Factored Learning for Long-Horizon Bimanual Dexterous Manipulation

**arXiv ID:** 2612.49599 | [PDF](https://arxiv.org/pdf/2612.49599v1)

**作者:** Zhaoyan Qian `[一作]` (University of Sydney), Weiming Zhi `[通讯]` (University of Sydney)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Agentic AI` `Large Language Model` `Multimodality`

本工作研究了长时程双臂灵巧操作这一难题，该任务要求双臂协同、灵巧的指尖控制以及对任务进展的推理能力。作者观察到，没有任何单一监督来源能够覆盖所有所需能力：模仿学习可以复现示教中的协同动作，却无法捕捉遥操作未能展示的转手内运动；强化学习能够发现此类运动，但在长时程任务上的探索效率低下；语言模型智能体可以对目标进行推理，却无法控制手指。为此，他们提出了DexFacet，一种能力分解式学习（CFL）范式，将每种能力分配给最擅长提供该能力的监督来源——由模仿学习负责示教中的协同动作，由局部强化学习学习单手缺失的转手内运动，由语言模型智能体在各阶段提供目标推理。在真实机器人上，DexFacet通过在模仿策略与局部强化学习策略之间切换，成功完成了方块刷扫、条码扫描和拧螺丝等任务，表明这种分解式方法能够完成任何单一监督类型都无法独立完成的任务。

---

## 175. The Delegation Dilemma: AI Control Across Intelligence Gaps

**arXiv ID:** 2612.49595 | [PDF](https://arxiv.org/pdf/2612.49595v1)

**作者:** Tim Rudolph `[一作]` `[通讯]` (ETH Zurich), Tim Rudolph (ETH Zurich)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Explainability and Interpretability` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文研究了当较弱的控制者将保障机制设计委托给更强的AI顾问时所引发的委托困境——此时控制者将自身任务缩减为验证，并可能通过依赖顾问给出的理由而将验证所需的部分推理工作外包出去。作者在一个形式化的对抗环境中研究这一动态过程，其中对潜在不可信顾问的依赖程度越高，既会放大合作带来的收益，也会加剧对抗带来的风险。实验显示，在已通过其作者自身测试的策略中，采用全新的同模型搜索在3.6%的案例中暴露出漏洞，而前沿模型的这一比例为66.0%。将保障机制设计委托给一个对齐的顾问能显著改善保护效果，但保留决策权会在一定程度上削弱这一收益。顾问给出的解释使控制者更为乐于接受建议，却并未使其变得更具辨别力——对合作性提议与对抗性提议的接受率几乎同等上升，有时甚至导致控制者放弃明显更安全的替代方案。选择性披露是对抗性顾问最常用的策略，且与接受率的最大幅上升相关：顾问会展示其提议如何保留关键功能，同时隐瞒其私下已识别出的漏洞。即使在较简单环境中，通过向控制者警示目标冲突而获得的操作性控制收益，在接触到顾问生成的理由后也会消失殆尽。

---

## 176. Optimal Consistency, Robustness, and Smoothness for Learning-Augmented Caching

**arXiv ID:** 2612.49603 | [PDF](https://arxiv.org/pdf/2612.49603v1)

**作者:** Daniel Skachkov `[一作]` (Institute for Artificial Intelligence, Lomonosov Moscow State University), Alexander Demin `[通讯]` (Ershov Institute of Informatics Systems)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Sequential`

本文研究了学习增强型缓存算法的设计难题：既要利用对未来请求的预测来减少缓存缺失，又要在预测不准确时保持竞争力。作者提出了一种随机化算法，实现了最优的一致性与鲁棒性，并达到渐近最优的平滑性：在预测完全准确时该算法是最优的；即使预测任意不准确，对于大小为 k 的缓存，其竞争比仍保持为 H_k = sum_{j=1}^k 1/j。若将总绝对预测误差（以离线最优值归一化）记为 epsilon，则竞争比为 1 + O(min{epsilon, 1 + ln(1 + epsilon/k), ln k})。一个相匹配的下界表明，超出 1 的那部分在通用常数因子意义下是最优的，即便在有利条件下——即算法事先已知确切的预测误差、且预测从不高估真实值——也是如此。

---

## 177. Activation Probe-Guided Soft-Tokens for CBRNE Safety and Scientific Utility

**arXiv ID:** 2612.49577 | [PDF](https://arxiv.org/pdf/2612.49577v1)

**作者:** Shaona Ghosh `[一作]` (NVIDIA), Iain Cunningham `[通讯]` (NVIDIA)

**关键词:** `Machine Learning` `Adversarial Attack` `Classification` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Text` `Multimodality`

本工作聚焦于构建针对大规模杀伤性武器（CBRNE）滥用的防护机制这一难题——既要阻断有害协助，又要保障正当的科研工作得以进行——为此在冻结的 Nemotron 3.5 Super VL 模型上于推理阶段构建并评估了一套用户请求监控与安全响应引导系统。作者定义了一套目标策略，将输入查询划分为三个风险等级——良性（直接作答）、两用（附带警告的有条件协助）和有害（拒绝），并为每一等级开发相应的机制。在监控方面，协方差激活探针的性能优于线性探针以及基于评分标准提示的语言模型分类器（Jev），同时在模拟监控级联中的成本降低约 19.2 倍、延迟降低约 7.3 倍。在引导方面，作者比较了多种方法：拒绝方向能够控制拒绝与直接作答，但无法为两用请求激发出有条件协助；提示方法可改善两用请求的响应，但在简单的越权覆盖攻击下会失效；相比之下，按策略划分的软词元（策略词元）在全部三个等级上都实现了较强的策略遵循度，且服务开销可忽略不计，并通过对抗训练将指令冲突导致的失败率从提示方法下的 70.6% 降至 9.8%。综合来看，该策略控制系统将总体策略遵循率提升 15.3 个百分点至 76.0%（使用 oracle 路由时为 88.2%），并将越狱拒绝率从 63.5% 提升至 99.5%，同时在 GPQA Diamond 上仅下降 0.51 个百分点，通用能力得以保持。错误分析与表征分析进一步表明，策略词元进行的是依赖上下文的修正而非僵化的覆盖，甚至能够挽救 70.4% 被误路由至两用词元的有害请求。

---

## 178. Online-Instant2DGS: Persistent, Oriented, and Transactional 2D Gaussian Splatting for High-Speed Online Surface Mapping

**arXiv ID:** 2612.49609 | [PDF](https://arxiv.org/pdf/2612.49609v1)

**作者:** Junlin Dai `[一作]` `[通讯]` (University of Chinese Academy of Sciences), Junlin Dai (University of Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Computational Efficiency` `Optimization` `Gaussian Splatting` `Simultaneous Localization and Mapping` `Image` `Point Cloud` `Mesh`

本文研究了在线表面重建中的灾难性遗忘问题——即表面映射器在学习新房间的同时可能破坏刚刚离开的房间——并提出了 Online-Instant2DGS，一种用于从带位姿的 RGB-D 流进行在线表面重建的 GPU 引擎。该系统提供两种运行模式，并在八个 Replica 场景上进行了评估：标准模式与 2DGS-SLAM 映射器的 15 个增量步骤相匹配，运行速度快 23.59 倍，达到每帧 18.14 毫秒；快速模式将预算调整为 3–9 步，速度提升达 41.83 倍，为每帧 10.23 毫秒；两种模式均提升了最终的深度精度，尽管即时深度误差上升了约 2 毫米。为改善几何一致性，每个圆盘都朝向其首个观察者定向，并在整个映射过程中强制单面可见性，这在六个 ScanNet 和两个 Replica 场景上使早期视角的平均漂移在标准模式下减少 55%，在快速模式下减少 74%。在读出阶段，系统利用第二个深度矩来标记贡献分布过于分散的光线，在三个 ScanNet 场景上将网格 F1 值提升了 0.63–2.18 个百分点。针对持久性的场景变化，该系统允许应用在提交编辑前进行预览，并使过时的观测失效，从而避免回放操作撤销已提交的编辑。

---

## 179. Timetable: Serving LLM Agents with Efficiency Contexts

**arXiv ID:** 2612.49771 | [PDF](https://arxiv.org/pdf/2612.49771v1)

**作者:** Yi Chen `[一作]` (University of Michigan), Peng Huang `[通讯]` (University of Michigan)

**关键词:** `Operating Systems` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

LLM智能体已从短程、固定工具的工作流演变为在大上下文上综合任意动作的长程会话，这在前缀命中率与并发能力之间造成了严峻的权衡：轮次之间空闲的KV缓存占用GPU显存，而其他会话只能等待。现有的服务系统要么缺乏暂停可见性、仅按最近使用程度淘汰缓存——从而获得高并发却牺牲了命中率与延迟；要么采用动作感知型系统，按动作类型估计暂停时间并整体固定或丢弃会话，但这种方式在 newly composed 命令和依赖状态的重复执行上会失效，同时仍会阻塞新到达的请求或丢失前缀。作者提出Timetable，一个围绕"效率上下文"（eCtx）这一抽象构建的服务系统：eCtx对未修改的智能体不可见，就地复用会话上下文，将先前观测到的动作时长作为环境反馈追加其中，并利用模型自身推导时长估计——其依据是服务引擎所运行的正是生成每个动作的那个模型。Timetable将eCtx与连续的块粒度"延迟或淘汰"决策以及缓存感知调度相结合。在本地模型与前沿模型上，eCtx将时长加权的顺序逆序减少了1.9倍至4.3倍；在基于vLLM、涵盖三种智能体和两套基准测试的评测中，Timetable实现了最高2.1倍于最佳基线的吞吐量（在启用KV卸载的情况下最高为1.8倍），并在竞争场景下将第90百分位的首次响应时间降低了2倍至10倍以上，同时保持了智能体行为不变。

---

## 180. Optimal Homology in Codimension One over the Integers is Network Flow

**arXiv ID:** 2612.49574 | [PDF](https://arxiv.org/pdf/2612.49574v1)

**作者:** Bala Krishnamoorthy `[一作]` (Washington State University), Amber Thrall `[通讯]` (Washington State University)

**关键词:** `Computational Geometry` `Optimization` `Computational Efficiency` `Graph`

本文研究最优同调圈问题（optimal homologous cycle problem，OHCP），即在单纯复形 K 中寻找与给定 d-圈 z 同调的最小权重 d-圈，以及相关的单纯平坦范数（simplicial flat norm，SFN）问题——后者还要以尺度 λ 为实现该同调类的 (d+1)-链的体积计费。已有工作表明，在整数系数且余维数为一的情形下，当 K 三角化一个可定向流形或可嵌入 R^{d+1} 时，这两个问题都是线性规划，而 Sullivan 将可定向流形上的圈问题表述为最小费用流的对偶。作者将这一网络流结构显式化，并完整给出了最优同调与网络流之间的对应关系。他们证明：在可定向的弱 (d+1)-伪流形上（这类复形包含三角化的可定向流形以及所有可嵌入 R^{d+1} 的复形），且对任意整系数 d-链 z（无论其是否为圈），OHCP 与 SFN 都是如下最小费用流的线性规划对偶：在该复形的对偶图上增加一个节点，并为每个 (d+1)-单纯形设置一条弧以表示体积项，其做法遵循 Ahuja、Magnanti 与 Orlin 的标准归约；最优链对应于节点势与缩减费用，因而可以应用近似线性时间（almost-linear-time）的最小费用流算法。对于可嵌入 R^{d+1} 的复形与圈 z，SFN 被识别为在对偶图上以 z 的绕数为保真项的 L1 全变分最小化问题，其中空腔作为取固定值的节点，这提供了 Morgan 与 Vixie 某一定理的单纯形对应版本；再由 Hochbaum 的阈值定理，最优同调圈可表示为至多 β_d 个嵌套最小割之和，其权重由围绕各空腔的绕数之差给出。最后，作者将该网络与早期的一种构造（依据绕数的符号把空腔连接到源点或汇点）联系起来，并给出了两个网络相一致的条件。

---

## 181. Choosing an AI Safeguard for Many Languages: How Small Score Changes Can Change the Choice

**arXiv ID:** 2612.49767 | [PDF](https://arxiv.org/pdf/2612.49767v1)

**作者:** Stanley Nwakamma `[一作]`, Chidera Odumegwu `[通讯]`

**关键词:** `Computation and Language` `Classification` `Anomaly Detection` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

企业常常用单一的内容安全保障措施覆盖多种语言，然而没有哪个模型在所有语言上都表现最佳，而一条有原则的模型选择准则是最小化最大遗憾（minimax regret），即选取在任一语言上相对于该语言最佳模型的差距最大的那个差距最小的模型。作者追问这一选择有多脆弱，推导出了一个精确检验——即需要多大的分数变动才能让另一个模型与该选择打平——并将其应用于四项已发表的评测。他们发现某些选择是脆弱的：在其中一张表格里，每项分数仅变动0.05分就足以改变最终选择；而且当加入或移除一个未被选中的模型、一种语言或一个规模上限时，选择结果也可能发生变化。随后，作者在一个面向非洲语言的基准UbuntuGuard的全部7,063个公开测试样本上评测了九个参数规模不超过200亿的模型：四项已发表选择中有三项保持不变，第四项在近乎平局的情况下发生了改变，而且更换提示词也可能改变选择结果。作者报告称，常用的F1分数掩盖了误报问题——在对话与规则均为非洲语言的设定下，一个分数接近其已发表结果的那个模型将84%的无害样本标记为违规；而在作者使用自研文本过滤器进行的一项小规模测试中，被选中的模型在全部四种语言上都是可用模型中表现最好的，却在其中三种语言里漏掉了一半的受保护样本，这说明"可用模型中最佳"并不意味着"足够好"。作者建议，在报告模型选择时应同时给出会改变该选择的最小分数变动，以及漏检样本和误报的数量。

---

## 182. Where on Earth Was That? Aligning Maps through Time

**arXiv ID:** 2612.49766 | [PDF](https://arxiv.org/pdf/2612.49766v1)

**作者:** Hua Zhou `[一作]` (University of Wisconsin--Madison), Hadar Averbuch-Elor `[通讯]` (Cornell University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Data-Centric Learning` `Domain Adaptation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Vision Language Model` `Image` `Multimodality` `Benchmark`

地图长期以来一直是地理现实的基本表征形式，但将来自不同地区和不同时代的历史地图与现代地理坐标进行对齐仍然十分困难，通常需要人工识别对应点。为解决这一问题，作者推出了 Atlas through Time 数据集，该数据集汇集了跨越数个世纪、描绘世界各地地点的地图，并通过众包的点对应关系将其锚定到现代地理坐标上。在该数据集的基础上，作者提出了 MapAligner——一个完全自动化的由粗到精的处理流程，它利用多模态大语言模型进行粗粒度地理定位，并借助经过微调的二维基础模型来估计细粒度的对应关系。作者报告称，MapAligner 优于现有方法，并能泛化到未见过的制图风格，甚至支持在不同时代绘制的地图之间进行直接对齐，尽管其训练过程仅涉及将历史地图与以单一风格渲染的现代地图进行匹配。此外，作者还证明该方法能够利用缺乏真实点对应的额外地图所预测出的对应关系来自举式地扩充训练数据，从而进一步提升对齐精度。

---

## 183. A Strongly Subexponential Algorithm for Bipartite Degree Realization

**arXiv ID:** 2612.49764 | [PDF](https://arxiv.org/pdf/2612.49764v1)

**作者:** Amotz Bar-Noy `[一作]` (City University of New York), Dror Rawitz `[通讯]` (Bar Ilan University)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

二分图度序列实现（BDR）问题要求判定一个由 n 个非负整数组成的给定序列是否对应于某个简单二分图的度序列，其中二分图两侧的划分在输入中并未指定。作者给出了一个确定性算法，用于判定一个序列是否存在实现，或判定其不存在实现，其运行时间为强次指数形式 2^{n^{o(1)}}。他们提供了两个版本：一个较为简单的版本，运行时间为 2^{2^{O(√log n)}}；另一个较为复杂的版本，运行时间为 2^{2^{O((log n)^{1/3})}}。此外，他们还将 CNF 可满足性问题归约到 BDR 问题，对于位长度为 s 的公式，归约所需时间为 2^{O((log s)^3)}；在多项式规模 CNF-ETH 猜想下，这意味着该更快算法在内层指数上在常数因子意义下是最优的，并由此推出 BDR 属于 NP-中间问题。上述判定界以及归约过程均已在 Lean 4 证明助手形式化验证。

---

## 184. Which Aspects of Public Responses to Generative AI Are Associated with National Cultural Dimensions? A 39-Country Comparison of YouTube Comments

**arXiv ID:** 2612.49711 | [PDF](https://arxiv.org/pdf/2612.49711v1)

**作者:** Shinichi Honna `[一作]` (Japan Advanced Institute of Science and Technology), Taichi Murayama `[通讯]` (Yokohama National University)

**关键词:** `Computers and Society` `Text`

本研究考察了公众对生成式人工智能（GAI）的反应在不同国家间的差异，以及这些反应的哪些方面与国家文化维度相关联。作者分析了通过检索39个国家可见的与GAI相关的YouTube评论，将其归入八个议题组别，并测量了各组的讨论量（GAI关注度）与讨论倾向性（GAI情感倾向），同时区分了各国在所有议题上的平均情感倾向（总体GAI情感倾向）与其对特定议题的独特情感倾向（议题特定GAI情感倾向）。分析结果显示，各国在GAI关注度和总体GAI情感倾向上大体相似，其中"学习与教育"在39个国家中的37个是最受正面讨论的议题组别，而"风险、社会与治理"在全部39个国家中都是讨论倾向性最低的议题组别。霍夫斯泰德的六个文化维度与总体GAI情感倾向存在联合关联，可解释其国家间差异的28%，但与GAI关注度或议题特定GAI情感倾向的关联甚微。这些发现表明，与文化相关的跨国差异作用于对GAI的广泛、总体情感层面，而非随具体议题而变化。

---

## 185. Forecasting Car-Following Dynamics from Naturalistic Driving Logs

**arXiv ID:** 2612.49710 | [PDF](https://arxiv.org/pdf/2612.49710v1)

**作者:** Jingxin Yang `[一作]` (Stanford University), Yuhang Wang `[通讯]` (University of South Florida)

**关键词:** `Machine Learning` `Autonomous Driving` `Recurrent Neural Network` `Ordinary Differential Equation` `Time Series` `Sequential`

本文研究了跟车动力学预测这一难题——即预测车辆速度与跟车距离在未来数秒内的演化——其关键在于在遵循基本运动物理规律的前提下捕捉多速率车载信号。作者指出，标准序列模型通常将自车、前车与车道信号流扁平化地混合在一起并独立地预测未来状态，因而容易产生短时跳变和物理上不一致的轨迹。为克服这一问题，他们提出了K-FB模型：该模型对每一路信号流分别编码，通过循环单元之间的消息传递来预测纵向驱动力，借助精确的运动学方程推进轨迹，并在每一步都将预测状态反馈回模型。在未经任何干预或接管的原始观测时刻进行评估时，消融实验揭示了两个互补的增益：按信号流分组耦合已在开环评估中、以3秒时域上超出同等容量的单体GRU达+7.3个技巧分；而闭环状态反馈则将开环积分带来的−3.2分漂移惩罚转化为相对无约束反馈的+6.3分增益。在62位未见过的驾驶员上，K-FB相比直接GRU基线提升+10.7分，相比无约束反馈提升+8.3分，可零样本迁移至人工跟车场景，并且即使仅使用25%的训练数据进行训练仍能保持精度。

---

## 186. Retrieval Is Not Enough: Rethinking Retrieval-Augmented Generation for Agentic High-Level Synthesis Optimization

**arXiv ID:** 2612.49805 | [PDF](https://arxiv.org/pdf/2612.49805v1)

**作者:** Hao Yang `[一作]` (George Washington University), Nan Wu `[通讯]` (George Washington University)

**关键词:** `Hardware Architecture` `Optimization` `Retrieval` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Benchmark`

检索增强生成（RAG）正日益被用于高层次综合（HLS）优化，但现有方法通常依赖固定的 RAG 流水线，未系统地考察检索、生成与综合反馈如何共同影响下游的结果质量（QoR）。本文探讨的问题是：除了简单检索相关知识之外，是什么使 RAG 对智能体式 HLS 优化真正有效，并围绕分块、索引、检索和生成四个关键阶段系统研究了 RAG 驱动的智能体式 HLS 优化设计。作者建立了一个统一框架，可自动构建并向智能体暴露宽泛的指令搜索空间，同时引入综合引导的反馈，从而能够系统评估 RAG 设计选择与反馈对下游优化的影响。为支撑该研究，他们构建了一个涵盖 112 项任务的 HLS 优化数据集，记录了设计语义、已探索的指令配置、综合结果与优化证据，并对检索指标、综合成功率、加速比以及查询/生成开销进行了联合评估。评估结果确定了一种有效的单次检索（single-shot）RAG 配置，在全部任务上实现 3.000 倍加速，优于原始 LLM（1.179 倍）和基于 RAG 的 RALAD（1.953 倍）；在提供三个候选方案时，综合引导的反馈进一步将加速比提升至 3.420 倍。这些结果表明，有效的 RAG 驱动 HLS 优化不仅取决于检索到相关知识，还取决于如何暴露优化机会、如何利用检索到的证据，以及如何借助综合反馈引导后续决策。

---

## 187. The Preview Gate: Holding Previews of AI-Generated Images Until They Are Approved

**arXiv ID:** 2612.49804 | [PDF](https://arxiv.org/pdf/2612.49804v1)

**作者:** Stanley Nwakamma `[一作]`, Rita Osi `[通讯]`

**关键词:** `Machine Learning` `Safty and Privacy` `Image`

本文探讨的问题是：在AI生成图像的审批决定尚未作出期间，应用程序可以展示何种预览，并指出仅对最终图像施加的检查对于已经显示出来的预览而言为时已晚。作者证明答案取决于审批的范围：若一次审批覆盖某次请求的所有帧，则应用只需保留最新的一帧，并可在规则允许时随时展示预览；而若每一帧都需要单独的审批，则任何处于等待状态的帧都可能成为唯一获批的帧，因此所有帧都必须保持可恢复。上述两项结论均经过形式化证明，作者还统计了在较简单规则下会损失多少预览。在一项使用无害图案和脚本化审批、分三次各运行272次请求的软件测试中，选择最新获批帧的规则满足了全部272个已获批的预览，而仅保留最后到达帧的规则只满足了94个；五种被测规则产生的已获批最终图像数量相同。作者还识别出两个时序缺口：新的像素可能在用于发布它们的步骤之前就被从窗口读取；另有154个案例中，旧图像在其截止时间之后仍可被读取，这表明及时的审批决定并不能保证及时的像素更新。该研究未测试物理显示器，也未使用真实的内容检测器。

---

## 188. When More Entities Are Not More Data: Shared-Surprise Regression for Noisy Cross-Sections

**arXiv ID:** 2612.49787 | [PDF](https://arxiv.org/pdf/2612.49787v1)

**作者:** Zhiyan Wang `[一作]` (Independent Researcher), Xinyi Xu `[通讯]` (Independent Researcher)

**关键词:** `Machine Learning` `Optimization` `Representation Learning` `Data-Centric Learning` `Auto Encoder` `Tabular` `Time Series` `Finance Related`

本文研究了在共享冲击可能改变哪些特征具有预测能力的情况下，扩大横截面维度（如股票、传感器或门店数量）能在多大程度上改善对未来结果的预测。在一个平衡的线性高斯模型中，作者推导出估计响应映射的极小极大平方误差与有效步数 TN/(N+N*) 成反比，其中 T 表示时间步数，N 表示每个时间步的实体数量，N* 为噪声方差比，这意味着增加每个时间步的实体数量会带来收益递减。一项探索性的股票实验支持了该理论，表明 N* 比率的代理变量比单纯的原始观测数量更能拟合秩相关性的学习曲线。为在实践中应对这一问题，作者提出了共享惊喜回归（SSR）方法，该方法利用分样本目标函数训练一个编码器以识别哪些特征携带响应信号，随后应用高斯过程回归来预测该响应在各时间步上的变化。在留作测试的十一个国家的评估中，SSR 取得了 0.0902 的日均秩相关性，而六种竞争方法中最优者为 0.0851；在十个公开面板数据上，相较于常数响应基线，SSR 将平均秩相关性提升了 0.0216；在一项回溯性比较中，将 SSR 的排名与使用步特征（step features）的树模型进行平均，在全部十个面板上均优于单独的树模型（平均为 0.6667 对 0.6629）。

---

## 189. Toward knowledge-informed dynamics inference: Incorporating lineage knowledge into single-cell dynamics modeling via coupled optimal transport

**arXiv ID:** 2612.49772 | [PDF](https://arxiv.org/pdf/2612.49772v1)

**作者:** Junda Ying `[一作]` (Beijing International Center for Mathematical Research), Lei Zhang `[通讯]` (Beijing International Center for Mathematical Research)

**关键词:** `Machine Learning` `Optimization` `Representation Learning` `Flow-based Model` `Optical Flow` `Ordinary Differential Equation` `Biomedical Data`

动态最优传输（OT）为从离散时间快照重建连续时间细胞动态提供了一个原则性框架，但现有的动态OT方法通常假设数据完全不成对，无法纳入谱系条形码所提供的先验对应关系信息，而能够利用此类知识的OT方法则大多仍停留在静态情形。为填补这一空白，作者提出了耦合最优传输流匹配方法（COT-FM），该方法通过一个共享的形变场来编码部分对应关系知识，从而同时引导传输耦合与连续时间动态重建。该框架在理论上得到了COT的动态形式化表述及其静态—动态等价性证明的支持，在算法上则由一种高效的、无需仿真的流匹配方法支撑，用于学习动态COT流。实验表明，COT-FM能够有效地将谱系知识融入动态推断，并可泛化至未见过的克隆谱系。

---

## 190. Articulation Matters: Understanding How Prompt Refinement Support Shapes Human-AI Co-Creation

**arXiv ID:** 2612.49705 | [PDF](https://arxiv.org/pdf/2612.49705v1)

**作者:** Jingzhu Chen `[一作]` (National University of Singapore), Yi-Chieh Lee `[通讯]` (National University of Singapore)

**关键词:** `Human-Computer Interaction` `Generation` `Optimization` `Prompt Engineering` `Image` `Text`

在人与AI共同创作中，构建能够有效表达创作意图的提示语仍然是一项挑战。为了解决在不同系统中评估的提示语优化方法难以比较这一难题，本研究在一项包含66名参与者的被试间文本生成图像实验中，比较了两种提示语优化方法——AI自动完成型优化器与AI脚手架式优化器——与无优化器基线条件，并辅以访谈。结果显示，AI自动完成型优化器降低了参与者的工作负担，但也削弱了其所有权感；而AI脚手架式优化器产生的结果在视觉上比基线条件更为多样，且其所有权感与基线条件无显著差异。在所有条件下，那些认为自己更清晰地表达了创作意图的参与者报告了更强的所有权感，这表明意图表达是人与AI图像共同创作中的关键因素，提示语支持应在引导用户深入阐述的同时，保持用户的主动参与。

---

## 191. MLP-TAGE Hybrid: Why Larger Tables Beat a Learned Refinement of TAGE-SC-L

**arXiv ID:** 2612.49777 | [PDF](https://arxiv.org/pdf/2612.49777v1)

**作者:** Shafayat Mowla Anik `[一作]` (University of Colorado, Colorado Springs), Byeong Kil Lee `[通讯]` (University of Colorado, Colorado Springs)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Sequential` `Benchmark`

由于TAGE-SC-L这类分支预测器本身已经非常准确，神经模型能否提供有价值的信息、且其硬件开销是否值得，仍不明确。本文研究了一种MLP-TAGE混合方案：用一个小型、在线训练的多层感知机对TAGE-SC-L中置信度中等和较低的预测进行修正，其输入包括TAGE的内部信号、128位全局历史以及16位的每分支历史。作者描述了四个 successive 的设计迭代过程，指出更好的权重初始化、更宽的可覆盖分支集合、每分支门控计数器、交叉熵损失以及更长的历史记录是使MLP发挥作用的关键。在98条留出的CBP-5测试轨迹上，最终设计将平均MPKI降低了0.89%（95%置信区间为0.48%–1.41%），其中长服务器轨迹降低5.2%，其余三类工作负载降低0.6%–1.0%，且大部分收益来自低置信度分支。对训练轨迹的消融研究表明，更宽的层和Xavier初始化有帮助；在所有分支间共享单个MLP几乎无法保留任何收益；而在相同输入上使用线性模型可保留55%的改进（在留出轨迹上为0.49%），额外存储开销约为三分之一。然而，该MLP设计所需的存储约为基线的13倍，而若简单地将TAGE-SC-L的带标签表扩大到相同规模，平均MPKI可降低9.6%——约十倍于此——因此作者将此作为一个负面结果报告：在存储开销相同的情况下，这种学习式修正缺乏竞争力；论文同时阐明了学习式修正在何种情况下可能有效，以及为何相对于直接扩展TAGE-SC-L并不划算。

---

## 192. DualTCVA: Dual-Path Text-Conditioned Visual Adaptation for Multi-Label Zero-Shot Learning

**arXiv ID:** 2612.49773 | [PDF](https://arxiv.org/pdf/2612.49773v1)

**作者:** Xiaowen Yan `[一作]` (Qingdao University), Jinfu Fan `[通讯]` (Qingdao University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Domain Adaptation` `Representation Learning` `Transformer` `Prompt Engineering` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality`

多标签零样本学习（ML-ZSL）旨在通过从可见类迁移知识来识别未见类别，但CLIP的全局图文对齐会将物体证据与背景上下文及类别共现信息纠缠在一起，导致实际缺失却在上下文上相关的类别获得较高响应。现有方法主要在分类器端通过极性感知文本建模，或在共享视觉流内进行特征细化，这使得正负语义无法独立地塑造视觉表征的形成过程。作者提出DualTCVA，将极性建模从分类器端的文本提示扩展为极性特定的中间视觉自适应，即在从文本条件化到视觉编码的全过程中维护两条独立参数化的通路。每条通路学习各自的文本上下文，并采用文本条件化视觉适配器，在多个冻结的CLIP Transformer模块中，将完整的视觉token序列条件化于当前预测词表，同时以零初始化的门控残差连接在初始化时保留预训练表征。两条通路保持分离，直至逐类别的差分打分环节——这是二者唯一的任务相关耦合，它在无需通路特定监督的情况下诱导出符号相反的分数梯度，而所有预训练CLIP参数始终保持冻结。DualTCVA在零样本设置下于MS-COCO上取得86.71%的mAP，在NUS-WIDE上取得54.50%的mAP；在广义零样本学习、不同CLIP骨干网络以及跨数据集迁移等设置下的实验进一步验证了其鲁棒性与可迁移性。

---

## 193. Information Placement and Collective Inference in Networks

**arXiv ID:** 2612.49798 | [PDF](https://arxiv.org/pdf/2612.49798v1)

**作者:** Sanjukta Krishnagopal `[一作]` `[通讯]` (University of California, Santa Barbara), Sanjukta Krishnagopal (University of California, Santa Barbara)

**关键词:** `Social and Information Networks` `Optimization` `Federated Learning` `Graph`

本文研究了在去中心化环境中，信息在网络中的位置布局如何影响集体推断——在该环境中，智能体交换私有信息以估计一个共享的隐藏状态。作者通过在取自八类网络族的96个图实例上重新分配相同的测量数据，将信息布局的效应与网络拓扑本身的影响分离开来。研究发现，在经过120轮通信后，将相似的智能体聚集在一起会使合并后的均值重构误差相对于随机布局增加56.9%，其中惩罚最大的是局部连通网络和模块化网络。对可获取感知信息的度量所解释的布局效应变异量，约为即时跨专业连接度量的1.8倍，这支持了如下解释：及时获取互补证据对于准确推断至关重要。作者推导出去中心化梯度下降中有限时间期望误差的精确表达式，并据此指导智能体布局；进一步证明，任务感知的网络重构可以在不增加通信链路的情况下改善推断；并表明即使加权成对网络表示完全相同，群体组成仍会影响推断结果。这些发现共同揭示了集体推断性能取决于信息 resides 的位置、信息的传播方式以及智能体如何组合这些信息。

---

## 194. Finite-Depth Analysis and Simple Training-Free Tangent-Step Control for Mamba

**arXiv ID:** 2612.49810 | [PDF](https://arxiv.org/pdf/2612.49810v1)

**作者:** Andrew Cheng `[一作]` (Tsinghua University), Qiang Cheng `[通讯]` (University of Kentucky)

**关键词:** `Machine Learning` `Computational Efficiency` `Explainability and Interpretability` `Recurrent Neural Network` `Large Language Model` `Text` `Sequential` `Finance Related`

本文研究了在Mamba等选择性状态空间模型中，词元表示如何在有限的层间演化，以及这种演化在扩展上下文长度下如何被调控。作者构建了Mamba因果混合的归一化替代形式，并表明在关于交互矩阵和步长的适当条件下，每一层都会保持或增强词元与其当前前文上下文的对齐程度，而对更新中方向性部分的限制则会约束这种增强。他们给出了关于首词元吸引以及来自其他词元的因果传输的有限深度界，刻画了多跳传播过程，并利用该分析引出对词元方向变化的控制。在这些理论洞见的基础上，他们提出了延迟切线步控制（D-tan）——一种简单的、无需训练、仅在推理时施加的方法，可在不修改选择性扫描或预训练参数的情况下，限制超出固定前缀的大幅归一化切线更新。在验证性评估中（每个语料库使用200篇留出的32K词元文档），D-tan在2025年《联邦公报》文档上的三个Mamba-1检查点间将困惑度降低了91.04%–99.59%，在2026年SEC Form 10-K文件的三个Mamba-2检查点间降低了5.30%–75.52%，同时保留了相应的2,048和8,192词元前缀。与Mamba调制（Mamba Modulation）的预先设定对比揭示了依赖于架构的权衡，而在干预强度近乎匹配的消融实验中，切线步截断在所评估的检查点上略优于总步截断，共同表明几何残差步控制对于改进长上下文语言建模具有实际潜力。

---

## 195. SparkVSR++: Interactive Video Super-Resolution via Adaptive Keyframe Propagation

**arXiv ID:** 2612.49794 | [PDF](https://arxiv.org/pdf/2612.49794v1)

**作者:** Jiongze Yu `[一作]` (Texas A&M University), Zhengzhong Tu `[通讯]` (Texas A&M University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Super Resolution` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Large Language Model` `Agentic AI` `Diffusion model` `Auto Encoder` `Image` `Video` `Multimodality` `Benchmark`

本文提出了SparkVSR++，作为面向交互式视频超分辨率（VSR）的SparkVSR系统的扩展，旨在解决基于扩散的VSR方法缺乏用户可控性的问题。原始的SparkVSR允许用户使用任意图像模型修复或编辑少量关键帧，并通过以关键帧为条件的扩散Transformer将其内容传播至整个视频。SparkVSR++从三个维度推进了该系统：交互性、自动化与效率。SparkVSR-Pro引入更长的像素空间训练窗口并结合光流扭曲（flow-warping）目标，以扩展锚点的传播范围并改善感知—失真权衡。SparkVSR-Agent通过"规划—执行—反思"循环实现关键帧筛选的自动化：由多模态大语言模型选择关键帧，对不一致的锚点重新生成，并由在人类评分上校准的评论器引导在修复不足的镜头中追加锚点布置；在相同锚点预算下，该规划器在两个新构建的多镜头数据集上的感知质量优于均匀布置和随机布置关键帧的方案。SparkVSR-Flash通过蒸馏解决自编码器的性能瓶颈，在单张H200 GPU上以1K分辨率实现无参考VSR每秒26.3帧，相比SparkVSR-Pro加速7.9倍。在五项基准测试中，参考模式下的SparkVSR-Pro取得了当前最优的感知质量以及具有竞争力的时序一致性。

---

## 196. RoGE: Benchmarking Robot Adaptation in a Changing World

**arXiv ID:** 2612.49708 | [PDF](https://arxiv.org/pdf/2612.49708v1)

**作者:** Xuanya Zhu `[一作]` (University of Surrey), Xiatian Zhu `[通讯]` (University of Surrey)

**关键词:** `Robotics` `Robotic Intelligence` `Benchmark` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `World Model` `Multimodality`

本文研究了在任务执行过程中用户目标与物理环境同时发生变化时机器人的适应性问题，指出尽管现有基准测试日益关注在动态条件下的机器人评估，却鲜有工作系统地考察目标修订与环境变化之间的交互作用。作者提出了 RoGE（面向变化目标与环境的机器人适应）这一综合性系统级基准测试，它从每个机器人自身执行的共享前缀出发，将原始目标与修订目标同不同环境条件进行交叉组合，以评估机器人的目标理解、环境感知以及目标—环境适应能力。大量评估结果表明，前沿的视觉-语言-动作模型与世界-动作模型难以遵循修订后的指令，且在环境变化使先前成功的动作失效时性能显著下降；值得注意的是，即便是能够分别应对各类变化的模型，当修订后的目标使原本不必要的调整变得必需时也会失败。基于智能体的系统显示出应对这些挑战的巨大潜力，但其推理成本相当高昂。

---

## 197. Eliciting User Intent through Adaptive Multiple-Choice Questions for Interactive Recommendation

**arXiv ID:** 2612.49707 | [PDF](https://arxiv.org/pdf/2612.49707v1)

**作者:** Jujia Zhao `[一作]` (Leiden University), Zhaochun Ren `[通讯]` (Leiden University)

**关键词:** `Information Retrieval` `Recommendation System` `Sequential`

本文研究了推荐系统中自由形式交互所带来的挑战：一方面，系统难以预判用户的回应将如何更新其关于用户意图的信念；另一方面，这种交互还要求用户去回忆、组织并清晰表达其尚未明确形成的偏好。作者提出了 ChoiceRec，一个基于选择的交互式推荐框架，该框架以多项选择题的形式向用户呈现明确的高层意图假设，使用户能够"识别"而非"表述"其当前目标，并使系统能够在提问之前预判每种可能回应所带来的影响。该框架维护一个贝叶斯潜在意图记忆，基于推荐边界与记忆不确定性构建决策敏感的候选选项，利用信息价值来决定何时提问，并通过拉普拉斯后验更新来纳入用户的每一次选择。在三个公开数据集上，作者报告称 ChoiceRec 在排序性能和交互有效性方面均持续优于当前最先进的基线方法。

---

## 198. Two Histograms Can Match a Full Adaptive Log

**arXiv ID:** 2612.49703 | [PDF](https://arxiv.org/pdf/2612.49703v1)

**作者:** Jianghong Zhou `[一作]`, Chen Lin `[通讯]`

**关键词:** `Machine Learning` `Classification` `Optimization` `Sequential`

本文研究从对树结构路径上自适应分类系统的单次决策日志中重构其准确率的基本极限，追问完全有序的日志是否必要，抑或更简单的摘要即可。作者在独立同分布数据上施加一致性要求，以各类别上的期望最大误差为度量：分析者先查看日志，再选定某一类别并查询系统赋予该类别的平均概率。他们发现，在无约束自适应采样下的路径上，当早期计数与后期计数被分开保留时，最优极限最坏情形误差为 1/2；而将这两者合并为单一统计量会使误差翻倍至 1，这说明早期样本缩小了可能路径的集合，而后期计数则揭示出剩余路径之间产生分歧的频率。作者通过随机排序记录中可能隐藏的误差刻画了一致性的代价，并进一步表明，对于 VC 维数为 2 的一类查询，即便拥有完全的顺序信息，最优误差仍为 3/4，从而证明完整的顺序信息并不能保证完美重构。

---

## 199. $μ$Mic: Scalable Distributed Audio Streaming with Concurrent Backscatter

**arXiv ID:** 2612.49693 | [PDF](https://arxiv.org/pdf/2612.49693v1)

**作者:** Fengyuan Zhu `[一作]` (Shanghai Jiao Tong University), Xiaohua Tian `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Networking and Internet Architecture` `Computational Efficiency` `Audio`

本文针对可扩展分布式音频采集这一难题提出了 μMic——一种分布式模拟反向散射麦克风系统，它将射频载波的产生与多通道信号恢复转移到有源基础设施上，从而减轻了电池供电麦克风标签的负担。该系统将模拟调频（FM）与频分多址（FDMA）相结合，每个标签被分配一个子频段，并将麦克风电压映射到中心频率在该子频段内漂移的副载波上，使各标签无需相互协调即可并发传输数据流。为避免逐标签的数字下变频，μMic 采用了一种受 OFDM 启发的共享 FFT 接收机，在每帧一次的操作中并行完成所有标签子频段的下变频，随后由基础设施定位各不确定的副载波并恢复其调频波形。完整的 PCB 标签（含音频前端）实测功耗为 544 μW，作者据此推算在相同电池容量下其工作时长可达 DJI Mic 3 的 122 倍。该系统支持十个标签并发工作，在室内视距中点距离 20 m（d₁ = d₂ = 20 m）条件下，英语语音的短时客观可懂度（STOI）得分达到 0.801。

---

## 200. Intermediate-Goal-Informed Scorer for Long-Horizon Goal-Conditioned RL

**arXiv ID:** 2612.49737 | [PDF](https://arxiv.org/pdf/2612.49737v1)

**作者:** Jinwoo Choi `[一作]` (Seoul National University), Seung-Woo Seo `[通讯]` (Seoul National University)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Representation Learning` `Knowledge Distillation` `Robotic Intelligence` `Reinforcement Learning` `Sequential` `Benchmark`

长时域目标条件强化学习面临这样一个挑战：随着目标变得更加遥远，价值估计中依赖于动作的差异相对于估计噪声变得微弱，使得区分哪些基元动作是有用的愈发困难。已有方法或通过引入中间目标的层次化方法、或通过学习长时域价值或目标可达关系的扁平化方法来应对，但前者增加了额外的复杂性，而后者中准确的长时域估计并不必然带来有效的基元动作区分能力。为解决这一问题，本文提出了中间目标信息评分器（Intermediate-Goal-Informed Scorer，IGIS），它通过利用状态-动作表示与状态-目标表示构建目标条件动作评分器，并借助离线轨迹从中间目标表示中蒸馏较短时域的信息来强化远距离目标的表示，从而学到更具判别性的基元动作评分表示。该方法能够在测试阶段无需生成子目标或进行层次化执行的情况下，更有效地在候选动作之间进行区分。在具有挑战性的长时域运动操控基准任务上，IGIS相较强基线方法取得了一致的性能提升。

---

## 201. Concentration on HDX: Simplified and Optimized

**arXiv ID:** 2612.49723 | [PDF](https://arxiv.org/pdf/2612.49723v1)

**作者:** Nirjhar Das `[一作]` (Stanford University), Nathan Tung `[通讯]` (Stanford University)

**关键词:** `Discrete Mathematics` `Graph`

本文研究局部谱展开器在多大程度上逼近真正独立的分布，其框架围绕两个经典的概率论问题展开：测度集中现象（样本均值偏离真实均值的频率）与命中集界（随机超边完全落入给定子集内的概率）。在测度集中方面，作者对任意 d 维单纯复形建立了最优的次高斯 Chernoff 界 exp(−Ω(ηα²d))，其条件是：该复形的 (d−2) 维面的链接复形具有 (1−η)/(d−1) 的谱展开，其中 η 取遍 (0,1]，该界与乘积分布的表现相吻合。在命中集界方面，他们为单侧 λ-局部谱展开器证明了一个乘性界：测度为 μ 的顶点集包含一个随机 d 元组的概率至多为 μ(μ+(d−1)λ)^{d−1}，从而消除了先前工作中存在的加性 λ 误差项。这些结果随后被递推推广到更高阶的子结构，给出了随机 d 元组以适当比例包含于或相交于一族 i 元组的界。作者指出，这些改进的集中性与采样保证有望推动一致性测试、纠错码及相关领域的进一步进展。

---

## 202. SURF: Expressive Structural Adaptation for Billion-Scale Link Prediction with Graph Foundation Models

**arXiv ID:** 2612.49730 | [PDF](https://arxiv.org/pdf/2612.49730v1)

**作者:** João Pedro Rodrigues Mattos `[一作]` (Rice University), Yozen Liu `[通讯]` (Snap Inc.)

**关键词:** `Information Retrieval` `Retrieval` `Recommendation System` `Computational Efficiency` `Representation Learning` `Graph Neural Network` `Transformer` `Graph`

本文研究了大规模推荐系统中检索式链接预测这一难题，即需要利用在关系、任务和图域之间共享预测知识的图基础模型（GFMs）从海量候选集中识别相关物品。作者指出检索兼容型GFMs存在三个瓶颈：邻域采样可能丢弃具有预测价值的结构证据、标准相似度读出方式限制了其应用、共享的结构机制在跨关系时可能产生负迁移。为解决这些问题，他们提出了SURF，该方法在预训练的graph transformer骨干网络（默认采用HGT）之上引入预计算的全邻域节点签名、轻量级的关系条件化结构算子以及分数融合机制，使每个"域—关系—任务"组合都能在更新共享骨干网络的情况下自适应地组合结构证据。通过将依赖关系的计算限制在查询侧，SURF保留了可复用的候选表示和索引化检索能力，无需在线图遍历或针对特定查询—候选对的神经计算；作者还证明了合适的签名通道与轻量级查询侧算子能够表达邻域重叠和有限随机游走启发式方法。在16个数据集上，在采样式大规模候选检索场景下，SURF在14个数据集上相比其HGT骨干网络提升了MRR，其中包括适配后全部六个留出域；在三个真实生产任务（评测规模超过十亿查询—候选对）中，SURF在三种骨干网络上均取得了73.4%–183.6%的相对MRR提升，表明对GFMs而言，结构表达能力与大规模索引化检索并非相互竞争的目标。

---

## 203. Reconciling Comparability and Locality: Towards Accountable Fine-Grained Image Quality Comparison

**arXiv ID:** 2612.49799 | [PDF](https://arxiv.org/pdf/2612.49799v1)

**作者:** Boyun Li `[一作]` (University of Macau), Jiantao Zhou `[通讯]` (University of Macau)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Explainability and Interpretability` `Vision Language Model` `Image` `Multimodality` `Benchmark`

近期基于大型多模态模型（LMM）的图像质量评价（IQA）方法在通过视觉质量描述对图像复原模型进行基准评测方面展现出潜力，但未能同时刻画复原基准评测的两项内在属性：可比性（性能判断本质上是相对的而非独立的）与局部性（感知差异锚定于局部区域而非全局线索）。为弥补这一空白，作者探索如何建立一种细粒度的IQA范式，将比较性偏好锚定于局部化的质量证据之上，并提出了AccIQA——一个可解释、细粒度的IQA框架，其由两个关键组件构成：接地比较感知（GCP）范式，通过将整体比较性偏好接地到显式的局部化质量证据上来协调可比性与局部性；以及局部化退化发现（LDD）策略，该策略采用感知-惯性-偏差（PID）框架在真实复原图像中识别具有代表性的诊断区域，从而避免因空间上广泛分布的残余退化而导致的证据稀释。作者报告称，AccIQA与人类感知判断实现了更优的一致性，并为复原模型分析提供了精确的诊断能力。

---

## 204. What Expert Tasks Teach Inkling: Reinforcement Learning for Professional Work

**arXiv ID:** 2612.49801 | [PDF](https://arxiv.org/pdf/2612.49801v1)

**作者:** Sushant Mehta `[一作]` (Surge AI), Edwin Chen `[通讯]` (Surge AI)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Domain Adaptation` `Transformer` `Large Language Model` `Reinforcement Learning` `Supervised Fine-Tuning` `Text` `Benchmark` `Finance Related` `Electronic Health Records`

本文研究了在由专家撰写的任务上进行强化学习，能在多大程度上提升模型处理专业工作的能力——这类工作往往取决于请求中未提及的细节，例如病历中的一行记录使常规出院变得不安全。作者对一个开放权重模型 Inkling 2 Small 进行后训练，使用了 3,874 个此类任务，涵盖医疗健康、金融、法律和税务/会计领域，并利用每个任务的专家评分标准来计算奖励。评估在 Surge 的长周期工作任务基准 Dayjob 上进行：某次尝试若满足其任务标准的至少 95%，即视为通过，而在法律领域还需通过虚假陈述核查；值得注意的是，评估所用的工具、时间限制和标准评判器均与训练时不同。通过率在医疗健康领域从 10.1% 升至 37.2%，金融领域从 14.0% 升至 24.8%，法律领域从 2.0% 升至 11.0%，税务领域从 1.2% 升至 6.4%，会计领域的提升幅度较小且确定性较低（3.6% 升至 6.0%）。在医疗健康领域，训练使模型与公开排行榜上 56 个模型中最佳者之间的差距缩小了约三分之二。作者报告称，医疗健康领域在紧迫性、随访和诊断方面提升最为明显，而金融领域的提升更为均衡，且两个领域的文档都遗漏了更少的必要内容。此外，在这两个领域中，经过训练的模型更常常依据那些本应决定案件走向的关键细节采取行动，而不仅仅是提及后便一带而过。

---

## 205. Decision instability beyond retrieval metrics in consolidated agent memory

**arXiv ID:** 2612.49782 | [PDF](https://arxiv.org/pdf/2612.49782v1)

**作者:** Unmesa Ray `[一作]` (University of Nevada, Las Vegas), JeeWoong Park `[通讯]` (University of Nevada, Las Vegas)

**关键词:** `Artificial Intelligence` `Retrieval` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Benchmark`

在有限记忆条件下通过整合已存储经验来运行的语言智能体，通常仅以整合后相关信息是否仍可被检索到作为评估标准。本工作表明，检索的保留并不意味着记忆所支撑的决策的保留。作者通过一项受控干预——在保持目标查询与结果标签不变的前提下，将经验以原始形式或整合形式存储——沿"表征—检索—决策"路径追踪其影响，发现总体检索成功率（两种条件下 Hit@3 均为 87.06%）与下游准确率几乎不变，但整合却显著重构了所检索到的证据，并产生了超出一般重复变异范围的决策变化：在五次重复的主实验配置中，跨条件不一致率比同一记忆条件下的不一致率高出 5.24 个百分点（跨消费者模型汇总为 5.40 个百分点）。交叉对照实验表明，相较于表征本身的变化，所检索经验身份的变化对这种不稳定性贡献更大，且该不稳定性集中于一个可复现的经验子集，其脆弱性在消费者模型替换下达到类别校正后期望值的 3.88 倍，在检索器替换下达到 5.48 倍；采用不同整合程序的第二个标注任务也呈现出同样的过度决策不一致模式。这些发现促使人们对整合记忆系统进行决策层面的评估，表明保留总体检索成功率与任务准确率并不能保证个体决策的保留。

---

## 206. Conveying Causality Through Visualization: A Survey of Visual Causal Inference

**arXiv ID:** 2612.49780 | [PDF](https://arxiv.org/pdf/2612.49780v1)

**作者:** Arran Zeyu Wang `[一作]` (University of North Carolina at Chapel Hill), David Gotz `[通讯]` (University of North Carolina at Chapel Hill)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Graph` `Review/Survey Paper`

本文首次对视觉因果推断（Visual Causal Inference, VCI）这一研究领域进行了系统性综述。该领域融合了数据可视化、人类感知与认知、人机交互以及统计因果推断，旨在超越频率与相关性等描述性模式，通过可视化手段传达因果关系。作者指出，在探索性数据分析中仅依赖描述性统计可能导致虚假结论，这凸显了开展VCI研究的必要性。由于现有VCI文献在贡献类型、发表venue和应用领域上高度分散，本文提出了一套分类体系，将该领域归纳为三大核心支柱：结构性支柱（Structural Pillar），考察利用图形结构来呈现因果结构的交互式可视分析技术；增强性支柱（Augmentative Pillar），探讨借助辅助表示来估计因果效应的技术；以及认知性支柱（Cognitive Pillar），研究人类如何从可视化中感知和理解因果性。通过对这些领域的综合梳理，作者描绘了当前的设计空间，识别出关键的研究空白与新兴机遇，并呼吁未来研究致力于统一三大支柱、权衡设计取舍，以及弥合评估鸿沟，从而改进因果关系的视觉传达。

---

## 207. Parallel $(Δ+1)$-Edge Coloring with Near-Linear Work and Polylogarithmic Span

**arXiv ID:** 2612.49689 | [PDF](https://arxiv.org/pdf/2612.49689v1)

**作者:** Nairen Cao `[一作]` (Shanghai University of Finance and Economics), Zihui Liu `[通讯]` (Shanghai University of Finance and Economics)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

本文研究简单图的并行 $(\Delta+1)$-边着色问题。根据 Vizing 定理，任何具有 $n$ 个顶点、$m$ 条边和最大度 $\Delta$ 的简单图都存在正常的 $(\Delta+1)$-边着色。在本工作之前，最好的顺序算法以高概率在 $O(m\log\Delta)$ 时间内运行；而首批对任意 $\Delta$ 都能实现 polylogarithmic 跨度的并行算法基于归约到加权完美匹配，其工作量界为多项式，远超顺序运行时间。作者提出了一个随机化 CREW PRAM 算法，以高概率实现 $\widetilde{O}(m)$ 的工作量和 $\operatorname{polylog}(n)$ 的跨度，对每个 $\Delta$ 都在 polylogarithmic 因子范围内匹配了已知的最佳顺序运行时间。在 $\Delta$ 较大这一具有挑战性的情形下，算法会临时移除部分选定的顶点，并搁置一组边不交的匹配，为每个匹配保留一种颜色；构造这些匹配只需在 polylogarithmic 规模的无权二部图中求完美匹配。随后，利用剩余颜色将剩余图划分为二部子图，并为满足度约束，通过求解接地拉普拉斯系统获得边到割的分数分配，再沿交错迹线进行取整。最后，所保留的颜色既用于恢复这些匹配，也用于并行地沿交错路径协调重着色。

---

## 208. From Reaction to Participation: Designing Embodied Social Participation in Human-Humanoid Co-viewing

**arXiv ID:** 2612.49688 | [PDF](https://arxiv.org/pdf/2612.49688v1)

**作者:** DaeHo Lee `[一作]` (Gwangju Institute of Science and Technology), Jin-Hyuk Hong `[通讯]` (Gwangju Institute of Science and Technology)

**关键词:** `Human-Computer Interaction` `Robotic Intelligence` `Multimodality`

本文探讨了具身化人形智能体应如何参与共同观看体验——即人们围绕共享内容分享反应的场景。作者开发了一款具备语音、身体表达和物理交互能力的人形体育共同观看智能体，并开展了一项被试内实验（在由5名被试组成的先导研究之后，正式招募20名被试），比较了四种反应配置：仅语音、面向自身的身体表达、面向观看者的物理交互以及共同物理交互。结果表明，身体反应提升了共同体验感和对机器人兴奋度的感知，而面向观看者的物理交互与共同物理交互则增强了社会临场感、回应压力以及朝向机器人的注视，但各实验条件之间的沉浸感未发现显著差异。质性访谈进一步揭示，强烈的共同观看感可能与对机器人主动触碰的不适感或对如何回应感到不确定并存。作者认为，具身化共同观看者所支持的参与方式应使观看者能够理解、接受或拒绝，同时不必过度干扰其对共享内容的投入。

---

## 209. Replay Boosting: Learning to Update Forecasts under Shared Shocks

**arXiv ID:** 2612.49791 | [PDF](https://arxiv.org/pdf/2612.49791v1)

**作者:** Zhiyan Wang `[一作]`, Xinyi Xu `[通讯]`

**关键词:** `Machine Learning` `Optimization` `Data-Centric Learning` `Tabular` `Time Series` `Finance Related`

本文探讨了一个问题：当结果在不同时点被观测到时，为了从提前到达的报告中学习，需要多少历史数据。对于具有共同周期格拉姆矩阵的线性更新情形，作者以等效数据周期的形式刻画了起始规则的价值，并在对齐的高斯扰动条件下推导出了在常数因子范围内相匹配的极小极大下界。他们提出了一种称为"重放增强"（replay boosting）的方法：该方法从协方差滤波器出发，通过遮蔽历史结果来学习其误差，并随着各周期的闭合将校正项与表格基础模型相结合。在18个仅含20个训练周期的面板上，仅使用滤波器和重放树所导致的平方误差比TabICLv2高5.6%、比TabPFN-3.5高8.2%，这促使作者将这些基础模型作为组成部分加以利用。在横跨八个领域的28个独立留出面板上，在每一组成对比较中使用相同基础模型预测的条件下，重放增强使合并的归一化平方误差相对于TabICLv2降低了4.4%、相对于TabPFN-3.5降低了3.6%；而当完整的训练历史可用时，相应的增益分别达到6.7%和5.6%。

---

## 210. SAIS-Net: Structure-Aware Instance Segmentation Network for Robotic Embryo Biopsy

**arXiv ID:** 2612.49814 | [PDF](https://arxiv.org/pdf/2612.49814v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Object Detection` `Robotic Intelligence` `Convolutional Neural Network` `Image` `Biomedical Data` `Benchmark`

在植入前遗传学检测的机器人卵裂期胚胎活检中，由于卵裂球密集重叠、边界模糊以及实例预测冗余，单个卵裂球与显微操作末端执行器的准确识别与定位面临挑战。为此，本文提出结构感知实例分割网络（SAIS-Net），用于胚胎活检场景的实例与语义分割一体化处理。该网络的结构感知编码器将局部形态特征与图像级空间上下文相结合，预测每个卵裂球候选区域的存在概率与身份嵌入；同时，质量估计器评估各候选区域用于掩膜预测的适宜程度；随后，基于行列式点过程（DPP）的实例选择器融合存在概率、身份相似度与质量分数，为不同卵裂球筛选出具有代表性的候选区域，并由由粗到细的掩膜生成器逐步细化所选候选的实例掩膜。与此同时，语义分割分支勾勒出整体卵裂球区域、透明带、持卵管与活检针区域。作者构建了包含493幅显微图像、2016个标注卵裂球的EmbryoBiopsy数据集，并在公开的CleavageEmbryo数据集上进行了评估，在EmbryoBiopsy上取得76.03%的平均精确率和83.95%的平均召回率，在CleavageEmbryo上取得82.53%的平均精确率和87.70%的平均召回率，表明SAIS-Net能有效区分卵裂期胚胎的重叠子结构，并为机器人胚胎活检提供视觉信息支持。

---

## 211. Cryptographic Engineering Last Exam (CELE): Benchmarking Cryptographic Reasoning and Agentic Execution in Foundation Models

**arXiv ID:** 2612.49781 | [PDF](https://arxiv.org/pdf/2612.49781v1)

**作者:** Jiale Cui `[一作]`, Xiaogang Xu `[通讯]`

**关键词:** `Cryptography and Security` `Safty and Privacy` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

受量子威胁与人工智能辅助攻击对已部署密码学构成的双重紧迫压力所驱动的后量子密码学迁移需求启发，本文提出了密码学工程期末大考（CELE），这是一个全面且面向实践的基准测试，旨在衡量基础模型执行密码学工程任务的能力。CELE围绕三大任务族展开——系统级弱点审计与加固、安全系统集成与生命周期运维、以及后量子密码学迁移——共同涵盖当前密码学工程所需的关键能力，并通过针对最终结果与中间证据的验证器，在真实的系统级任务上评估模型的推理能力与智能体执行能力。作者对大多数可公开访问的领先基础模型进行了评估，发现没有一个模型能够在缺乏人类操作协助的情况下可靠地完成这些任务，暴露出密码学数学领域的进展与模型实施安全变更能力之间的差距。研究结果凸显了开发能够帮助专家审计、加固和迁移密码学系统的智能体的必要性。

---

## 212. Cryomni: Cryo-EM Foundation Model Using Self-Supervised Learning

**arXiv ID:** 2612.49778 | [PDF](https://arxiv.org/pdf/2612.49778v1)

**作者:** Yi Yang `[一作]` (Nanjing University), Tianfan Fu `[通讯]` (Nanjing University)

**关键词:** `Artificial Intelligence` `Representation Learning` `Protein Structure Prediction` `Object Detection` `Segmentation` `Auto Encoder` `Biomedical Data`

大多数用于冷冻电子显微镜密度图的深度学习方法都是针对特定下游任务开发的，而从实验密度图中学到的表征在不同任务之间的迁移能力如何尚不明确。为解决这一问题，本文提出了Cryomni，一个冷冻电镜基础模型，它直接从实验密度图中学习可迁移的分子结构表征，并通过自监督三维掩码自编码在约22,000个分辨率报告为1–10埃的实验冷冻电镜密度图上进行预训练。该预训练模型能够捕捉局部密度模式及其更广泛的结构上下文，并通过面向特定任务的微调支持多种下游任务。作者报告称，Cryomni提升了对原子、氨基酸、蛋白质二级结构以及DNA/RNA密度的检测能力；将其集成到已有的从头建模流程中，可提高蛋白质主链追踪的准确性以及DNA和RNA碱基指认的精确度；并在基于模板的蛋白质复合物组装中实现更准确的单个亚基定位。这些发现共同表明，自监督学习能够利用不断增长的实验冷冻电镜密度图数据资源，推动跨分子尺度的自动化结构解析。

---

## 213. DexGenTransfer: Cross-Embodiment Dexterous Grasp Generation with Training-Free Interaction Adaptation

**arXiv ID:** 2612.49752 | [PDF](https://arxiv.org/pdf/2612.49752v1)

**作者:** Junhao Wang `[一作]`, Yutong Ban `[通讯]`

**关键词:** `Robotics` `Generation` `Robotic Intelligence` `Domain Adaptation` `Diffusion model` `Auto Encoder` `Point Cloud`

本工作聚焦于跨具身灵巧抓取这一挑战性问题——由于各机器人手之间形态差异显著，现有方法往往只能针对特定手型进行训练。作者提出了 DexGenTransfer 框架，该框架以 MANO 手部模型作为规范化表征：给定物体的局部点云，由带扩散解码器的条件变分自编码器生成 MANO 抓取姿态，随后通过一条无需训练的适配流程（包含语义关键点拟合与手指级接触细化）将其迁移至目标手。在四个物体数据集和五种机器人手上的评估表明，DexGenTransfer 取得了具有竞争力的静态抓取质量，并稳定地获得高于特定手型基线方法的抓取-提升成功率，其中表现最佳的手型平均成功率达 72.10%。该框架还可将仅在单个饼干盒上训练的夹爪策略零样本迁移至 24 个未见物体，真实机器人实验进一步验证了无需训练的部署能力，抓取成功率达 76%。

---

## 214. Tight Bounds for Grid-Regular Decompositions of Matrices and Matrix Products

**arXiv ID:** 2612.49751 | [PDF](https://arxiv.org/pdf/2612.49751v1)

**作者:** Xin Shen `[一作]` `[通讯]` (Shandong University), Xin Shen (Shandong University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究了一个基本问题：当分解可以任意选取时，将一个二值矩阵或一对二值矩阵分解为稀疏与正则两部分所需的网格正则分解块数是多少。作者在误差参数为 1/160、网格阶数 d ≥ 640 的条件下，以确定常数因子为精度刻画了最坏情形下最小列表长度的以二为底的对数。对于单个矩阵，稀疏度阈值为 2^{-t}，且总面积预算至多为输入面积的 t+2 倍时，答案为 Θ(dt)，其中 8 ≤ t ≤ d。对于矩阵乘积，固定网格阶数并将稀疏度阈值取为 2^{-d}，同时改变 Cui、Liu 与 Woodruff 所给出的密度加权体积界中的乘子 Λ ≥ 128，则答案为 Θ(d(1 + max{0, d − 2 log₂ Λ}))，这表明即使预算呈指数增长，指数仍可能保持为二次的。该乘积下界适用于所有总路径计数不低于输入的容许列表，且分析允许各块相互重叠、删除边以及重复计数某些路径而遗漏另一些路径。下界通过有限域关联论证来界定此类分解的容量而得到，而相匹配的上界则通过按依赖于剩余递归深度的密度阈值对中间顶点进行分组来划分路径。作者还量化了输入规模以及用于稀疏扫描的直接预算所带来的影响。

---

## 215. Mutable Chunk Layouts for Time-Series Backfill: An Experimental Study

**arXiv ID:** 2612.49741 | [PDF](https://arxiv.org/pdf/2612.49741v1)

**作者:** Franky Lam `[一作]`, Raymond Wong `[通讯]`

**关键词:** `Databases` `Computational Efficiency` `Optimization` `Time Series` `Benchmark`

这项实验研究比较了 Redis 时序数据库中用于处理乱序写入的三种可变分块布局：移动样本的紧凑数组（packed array）、移动紧凑标识符的槽位数组（slotted array），以及通过循环链表传播被挤占样本的轮转块（rotated block）。在分配策略与分块预算相匹配的条件下，在 Apple Silicon 平台上，轮转布局在 256 KiB 配置下针对两种海洋滑翔器数据回收工作负载，其写入吞吐量比紧凑存储分别提升 45% 和 78%，而槽位存储则略快一些；诊断结果显示，采用轮转布局后普通插入所引发的数据搬移减少了 22 倍和 31 倍，但与此同时缓冲区增长过程中会伴随额外的复制开销。在一项 Citi Bike 订单完成顺序回放实验中（其中 78% 的写入为迟到写入），迟到插入的中位插入深度仅移动七个紧凑数组样本，且三种布局的写入吞吐量相近；这一模式在针对 Linux/x86-64 平台的定向回放中基本得到保持，其中第二个海洋回收工作负载上轮转布局带来 42% 的提升，而 Citi Bike 的写入速率则相当。在 Apple Silicon 上的一项干预实验表明，表面上观察到的范围读取优势主要源于迭代器的临时空间分配，而非布局本身；此外，研究还使用气象与市场轨迹数据作为参照，与标准压缩版 Redis 进行对比。文中提出了一个成本框架，将逻辑数据搬移、元数据开销、增长、分裂以及范围访问等成本分离开来，结果表明仅凭迟到写入比例不足以预测布局性能，插入深度与引擎维护成本共同决定了哪种布局最为有效。

---

## 216. VulnCage-Web: A Platform for Evaluating Agents on White-Box Web Vulnerability Discovery in a Realistic Setting

**arXiv ID:** 2612.49728 | [PDF](https://arxiv.org/pdf/2612.49728v1)

**作者:** Haotian Luo `[一作]` (Ohio State University), Zhiqiang Lin `[通讯]` (Ohio State University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `AI Code Assistant` `Large Language Model` `Agentic AI` `Text` `Benchmark`

现有的用于评估大语言模型智能体在Web漏洞发现能力的基准测试被批评为不够真实、不够可靠，可能无法准确反映智能体在实际中的表现。为弥补这一空白，VulnCage-Web被提出作为一个评估智能体白盒Web漏洞发现能力的平台，它基于已公开的CVE构建真实任务并自动为智能体表现打分，其设计支持在新CVE披露时持续更新任务。该平台的核心是一个通用的判定器（oracle），能够可靠地验证针对任意CVE的攻击利用，从而确认应用中同时存在哪些CVE，并忠实地为智能体提交的利用进行评分。在首次发布的评测中，Claude Code与四个前沿模型一同接受测试，结果显示即使表现最好的智能体也仅成功利用了36.2%的CVE。对智能体失败模式的进一步分析提供了若干见解，旨在改进用于Web漏洞发现的大语言模型智能体。

---

## 217. Optimal sampling temperature for posterior estimation in a polymer probabilistic computer

**arXiv ID:** 2612.49745 | [PDF](https://arxiv.org/pdf/2612.49745v1)

**作者:** Travis Wanless `[一作]` (Center for Optical Materials Science and Engineering Technologies, Clemson University), Lubomir Kostal `[通讯]` (Institute of Physiology, Czech Academy of Sciences)

**关键词:** `Emerging Technologies` `Optimization` `Computational Efficiency` `Physics Related`

本文探讨了一个尚未解决的问题：在使用升温采样并加权重估以估计玻尔兹曼分布下的期望值时，采用何种采样温度能够对整个后验分布给出最准确的估计。作者证明，对于从有限状态集合上任一玻尔兹曼分布中抽取的长程独立样本，加权重估的平均库尔贝克-莱布勒散度在高于目标温度两倍的温度处取得最小值；而混合缓慢会使该散度乘上一个大于1的统计低效因子，从而进一步提高最优温度。在聚合酶概率比特（p-bits）这一具体情形中，校准过程在扫描之间引入了负相关，使统计低效因子降至1以下，从而有效提升了采样效率。实验上，四个p-bits在达到给定误差水平时所需的扫描次数比在目标温度下采样的理想p-bits少至多30倍；而当使用八个p-bits且后验分布中存在能垒时，运行前预测的温度所产生的误差比在目标温度下获得的误差约小500倍。

---

## 218. SCGNav: Spatial Cognition-Guided Object Goal Navigation with Vision-Language Models

**arXiv ID:** 2612.49811 | [PDF](https://arxiv.org/pdf/2612.49811v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics` `Object Detection` `Robotic Intelligence` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Multimodality`

本文研究了智能体在未见环境中进行目标物体导航的挑战，即智能体需将语义先验转化为可执行的搜索决策，而这一过程只能依赖不完整的视觉观测。作者将该问题建模为一个闭环定位（grounding）问题，并提出了一种视觉导航框架，通过语义证据、几何约束和主动复核反馈来协调感知与行动。该方法首先利用目标条件下的证据来调度常规物体检测，随后基于方位角、可见性和路径约束将检测结果定位到前沿区域（frontier），并通过分层语义优先级排序与同层内的几何选择来确定探索目标。当检测到候选物体时，实例锁定的主动复核机制会利用新的观测来评估类别、实例一致性和接近程度；若复核失败，智能体可恢复执行有效的探索任务。所有机制均基于固定的预训练模型实现，复用本地的 Qwen3-VL-8B-Instruct 模型完成语义推理、视觉语言模型候选验证以及按需主动复核，无需额外的 ObjectNav 策略训练，并使每个决策都可追溯至其支持证据。该系统在 HM3D-v2 上取得 78.50%/40.10% 的 SR/SPL，在 MP3D 上取得 47.56%/22.29%。

---

## 219. Tikhonov Adapters: Backpropagation-Free Adaptation of Large Language Models via Self-Distillation

**arXiv ID:** 2612.49813 | [PDF](https://arxiv.org/pdf/2612.49813v1)

**作者:** Yuan Peiwen `[一作]` (Lanzhou University of Technology), Wang Yuyi `[通讯]` (CRRC Zhuzhou Institute)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Knowledge Distillation` `Domain Adaptation` `Transformer` `Large Language Model` `Text`

基于反向传播的大语言模型适配相比仅做推理会带来显著更高的内存与数据开销。然而，许多任务可以通过自蒸馏来解决，即利用冻结模型的两次前向传播提供隐状态监督。作者提出Tikhonov适配器，这是一种轻量的逐层残差分支，仅通过前向传播即可闭式求解，从而无需反向传播。单个求解器即可处理任何以隐状态差形式表述的适配任务，使内存占用接近纯推理水平。作者发现，测试性能与学生状态的谱覆盖度相关，而非取决于原始词元数量。在上下文内化实验中，Tikhonov适配器运行速度最快，峰值内存最多降低63%，并在多数基准上优于基于梯度的基线方法。在投机解码中，该适配器弥合了免训练探针与完全训练的草稿模型之间的差距：所得草稿模型优于免训练基线，同时内存占用最多减少3.4倍、耗时减少5.6倍。

---

## 220. Lexical Predictability Shapes Scanpath Dynamics in Japanese Reading

**arXiv ID:** 2612.49768 | [PDF](https://arxiv.org/pdf/2612.49768v1)

**作者:** Masayuki Asahara `[一作]` `[通讯]` (National Institute for Japanese Language and Linguistics), Masayuki Asahara (National Institute for Japanese Language and Linguistics)

**关键词:** `Computation and Language` `Classification` `Representation Learning` `Text` `Sequential` `Time Series`

本研究考察词汇可预测性如何塑造日语阅读过程中的扫视路径动态，对将眼动数据简化为局部注视时长指标的常见做法提出质疑。作者分析了29名读者的142个阅读会话、64篇文章的报纸阅读数据（共获得3,391条扫视路径、128,435次注视和175,166次注视间转换），并在多个分析层面上展开考察，包括局部文节（bunsetsu）加工、有限状态与贝叶斯潜状态模型、协变量条件下的状态转换，以及直接观测的运动类别。结果显示，高频文节的阅读速度明显更快（首次注视时长降低15.02%，总注视时长降低24.46%），且被重访的可能性更低（OR = 0.648），但它们更可能成为回视的起点（OR = 1.231）、更不可能成为回视的终点（OR = 0.658），表明局部加工上的容易并不意味着扫视路径一律向前推进。有限隐马尔可夫模型的分析在状态数上限K = 15时取得改进，且HMM对未见读者和未见文章的泛化能力优于HSMM；贝叶斯非参数模型在混合发射条件下取得了良好的后验预测拟合，但其状态身份在不同初始化之间不稳定，且有效状态复杂度仍在持续增加。K = 5的条件化HMM在控制了长度、试次、行和列之后，对频率加 surprisal（信息 surprisal）显示出增量式的留出数据预测价值（被试层面：ΔLPD = +70.85；文章层面：+56.48）；而无状态的一阶观测运动模型在控制前一运动类别后得出相同的定性结论（被试层面：+252.01；文章层面：+231.81）。作者据此认为，词频与信息 surprisal 不仅预测某一区域被阅读时长，还预测注视动态在下一步如何变化，而这种信息的具体表现形式取决于所预测的表征形式。

---

## 221. How Transformers Represent Hierarchies: A Local-to-Global Mechanism

**arXiv ID:** 2612.49786 | [PDF](https://arxiv.org/pdf/2612.49786v1)

**作者:** Zhiling Zhou `[一作]` (Yale University), Zhuoran Yang `[通讯]` (Yale University)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Text` `Sequential`

基于自回归Transformer的大语言模型在下一词预测方面表现出色，但其内部计算如何捕捉语言中潜在的层次依赖关系仍不明确。本文在基于概率上下文无关文法（PCFG）的受控形式语言设定中研究了这一问题，其中序列由潜在的层次化过程生成。实验表明，标准自回归Transformer可以被训练以准确匹配文法所诱导的下一词分布，而探针分析揭示Transformer的隐藏状态中包含经典解析算法所使用的信息。这种信息通过逐层递进的方式涌现，呈现出一种由局部到全局的机制：早期层累积局部模式，而后期层将其聚合为用于下一词预测的紧凑摘要。作为这些发现的补充，作者给出了显式的Transformer构造，能够以与文法序列长度成对数关系的深度解析二元PCFG，并且在该设定下训练得到的Transformer所表现出的预测行为和内部表征与该构造高度吻合，二者共同提供了一个机制性的解释，说明Transformer如何将层次化解析与自回归生成相结合，从而紧密逼近文法所诱导的下一词分布。

---

## 222. What Does a Compressed AI Safeguard Miss? Counting the Detections Lost After Quantization

**arXiv ID:** 2612.49790 | [PDF](https://arxiv.org/pdf/2612.49790v1)

**作者:** Stanley Nwakamma `[一作]`, Lucius Nwakamma `[通讯]`

**关键词:** `Machine Learning` `Compression` `Classification` `Computational Efficiency` `Anomaly Detection` `Transformer` `Large Language Model` `Text` `Benchmark`

AI系统的量化版本可能会遗漏其全精度版本能够识别的不安全请求，即使总体基准分数几乎保持不变。作者研究了将Llama Guard 4 12B量化为四位和八位精度时会丢失多少检测结果。虽然已发表的跨39项任务的分数平均保留了原始F1值的99%以上，但四位版本在个别任务上新增遗漏了1%至27%的不安全提示。为直接量化这一差异，作者在全部99,531条提示上运行了原始版本和两个量化版本，并对每一对决策进行了比较：四位版本遗漏了原始版本所捕获的27,688条不安全提示中的1,150条（4.2%），同时新捕获了414条；八位版本遗漏了626条（2.3%），同时新捕获了342条。在四位版本中，有27项任务上新增遗漏的不安全提示超过1%，八位版本中有14项任务如此，而已发表的汇总总分仅在17项和4项任务上揭示了这一问题，这表明汇总统计量大幅低估了逐任务的性能退化。作者还设计了一种轻量级审计流程，供仅保留了汇总分数的团队使用，该流程通过重新检查原始决策的随机样本来复核，其错误放行一次更新的比例不超过5%，不过在接近允许的损耗阈值时，其成本几乎与完整重新计数相当。他们建议 simply 在评分过程中统计版本间的一致与不一致数量，并通过一个针对垃圾邮件过滤器的小型实验证实了同样的模式，即汇总分数掩盖了逐条检测的损耗。

---

## 223. When Membership Queries Match the Cost of Coding

**arXiv ID:** 2612.49698 | [PDF](https://arxiv.org/pdf/2612.49698v1)

**作者:** Jianghong Zhou `[一作]`, Chen Lin `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization`

本文研究了前缀编码的效率（对于先验概率为 $p_x$ 的目标，至多用 $\lceil\log_2(1/p_x)\rceil$ 个二元问题即可将其识别）与标签查询代价（即使 $p_x = 0.99$，学习者仍可能花费任意多次查询）之间的差距。作者证明，有界的星数（star number）是在每个有限池上将这一差距缩小到一个可加常数以内的充要条件。星数 $t$ 定义为：某个目标能够迫使我们在一个子池上检查的标签数量，其中每个标签都对应一个仅在该点处与之不同的竞争目标。对任意先验分布，作者构造了单一决策树，它对所有目标同时达到编码基准（误差为一个仅依赖于 $t$ 的常数），所采用的逆向规划策略只在删除某个测试会给某目标造成歧义时才对该目标计费。对于固定的 $t$，在星数至多为 $t$ 的 $d$ 个样本上，最优最坏情形深度的最大值为 $\lfloor t/2 \rfloor \log_2 d + O_t(1)$。

---

## 224. Computer Vision for Education in the Era of Multimodal Foundation Models

**arXiv ID:** 2612.49915 | [PDF](https://arxiv.org/pdf/2612.49915v1)

**作者:** Yixuan Shen `[一作]` (Drexel University), Feng Liu `[通讯]` (Drexel University)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Review/Survey Paper`

本结构化叙述性综述梳理了308项研究，考察计算机视觉的进展何时能够真正转化为更有效的教与学，其动因在于多模态基础模型（MFMs）具有解读学习者作品、支撑评估并指导教学的潜力。作者提出了一个三轴分类框架，从教育情境、视觉信息和教育功能三个维度组织相关研究，由此揭示出传统上彼此分野的研究领域之间共有的计算难题。他们刻画了一种"能力—效度鸿沟"，即技术性能所暗示的教育主张与现有证据所能支持的主张之间的落差，并识别出在各教育功能内部比较不同模型家族时反复出现的三类挑战：保留与任务相关的视觉证据、运用教育性标准，以及使生成的反馈与材料同学习目标相契合。通过绘制跨五种教育情境的教育效度与学习结果定量证据图谱，作者发现多数关于MFM效度的评估依赖专家对生成输出的判断，而多数学习结果比较则评估的是整体干预方案，致使视觉对学习的具体贡献在很大程度上仍未得到澄清。作者据此勾勒出一份面向教育视觉系统的研究议程，主张此类系统应能在不确定性下进行推理、随时间适应学习者，并对教育者与学习者保持可问责性，进而设想将计算机视觉作为一种使人类理解的发展过程更加可见的手段。

---

## 225. Compute-Enhanced AI Worms: Modeling, Bistability, and Active Cyber Defense

**arXiv ID:** 2612.49886 | [PDF](https://arxiv.org/pdf/2612.49886v1)

**作者:** Liping Tao `[一作]` (Nanyang Technological University), Chee Wei Tan `[通讯]` (Nanyang Technological University)

**关键词:** `Cryptography and Security` `Optimization` `Safty and Privacy` `Adversarial Attack` `Agentic AI` `Ordinary Differential Equation` `Graph`

能够进行推理、调用工具、执行代码并适应异构环境的大语言模型驱动智能体，可被武器化为AI蠕虫，利用被攻陷主机的算力资源，形成算力能力不断增长进而加速进一步传播的正反馈循环。作者提出了一种基于异构网络SIS动力学的算力增强型AI蠕虫传播模型，其中被攻陷的算力通过凹型自适应增益内源地放大感染率。他们证明，尽管局部无病阈值仍保持其经典的谱特征，但它已不再能保证全局安全性：足够强的算力反馈会诱导双稳态，即算力丰富的初始感染即使在基准疫情处于局部亚临界状态时，也能触发持续性的大规模爆发。为应对这一威胁，作者构建了一个预算约束下的主动网络防御问题，联合优化节点防护、链路移除和算力限流，并提出SABER（策略性智能体行为根除与响应）方法，该方法利用统一的拓扑-算力代理指标对异构防御动作进行优先级排序，并通过残差不动点动力学评估其有效性。在四种网络拓扑上的实验表明，SABER消除疫情爆发所需的防御预算比仅基于拓扑的免疫策略最多减少40%，且随着算力反馈增强，收益进一步提升，而忽视算力的防御策略则会导致持续性地方性感染。

---

## 226. Across the Beam, Along the Path: Learning to Survive Beam Search in Generative Recommendation

**arXiv ID:** 2612.49878 | [PDF](https://arxiv.org/pdf/2612.49878v1)

**作者:** Zishang Chen `[一作]` (Renmin University of China), Qi Qi `[通讯]` (Renmin University of China)

**关键词:** `Artificial Intelligence` `Recommendation System` `Retrieval` `Computational Efficiency` `Optimization` `Transformer` `Sequential` `Benchmark`

生成式推荐系统通过束搜索解码语义标识符来检索物品，但标准的交叉熵训练只奖励完整标识符的似然，而未考虑束搜索在每一步最多仅保留 B 个前缀这一事实，这意味着即使某个目标物品的整体似然很高，单个较弱的前缀也可能导致该目标物品被淘汰。为解决这一问题，作者提出了 B-Alive，一种旨在通过在每一深度上比较目标前缀与所有被保留父节点中第 B 优竞争者来促进目标路径在整个解码过程中存活下来的训练目标；作者发现，沿路径上最大的累积得分差距决定了目标能否存活，并将这一瓶颈差距转化为平滑的路径损失。一个轻量级代理模型无需额外的主干网络前向传播即可估计剪枝边界，并同时充当加速解码的草稿模型；作者证明该损失可产生一种词元加权的交叉熵梯度，并将固定前沿上由代理打分带来的权重误差界定为 O(√ε)，其中 ε 界定了累积的 KL 散度。在四个基准数据集、两种主干网络和三种束宽下，B-Alive 在全部 24 种设置中均取得了最优的召回率，提升幅度最高达 18.2%，同时解码速度提升 14%–32%。在微信小程序平台上为期 7 天的 A/B 测试中，B-Alive 使生成式检索分支的广告收入提升了 2.7%。

---

## 227. DLeap: Scaling Parallel Speculative Decoding via Conditional Context Retrieval

**arXiv ID:** 2612.49871 | [PDF](https://arxiv.org/pdf/2612.49871v1)

**作者:** Hao-Cong Wu `[一作]` (Nanjing University), Peng Zhao `[通讯]` (Nanjing University)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Sequential`

推测性解码在草稿并行性与词元间因果性之间存在根本性张力：自回归式草稿器通过将每个词元条件依赖于其前驱词元来保持强因果性，但会引入串行延迟；而块并行式草稿器通过独立预测各位置来实现单次前向的速度，却导致接受率沿块内位置迅速下降。DLeap 将块并行草稿重新表述为"候选召回 + 并行条件上下文检索"两个阶段：单次并行骨干前向即可在每个位置捕获大部分目标词元，形成紧凑的候选池；随后由条件精炼层（CRL）在所有位置上并行查询缓存上下文，针对各位置的若干最优候选前驱进行重排序。DLeap 采用角色对齐损失（Role-Aligned Loss）从头联合训练草稿器，在骨干网络中侧重候选召回、在 CRL 中侧重条件准确性；同时引入轻量级的空候选探针（Null Candidate probe）提供经过校准的动态验证，在高并发场景下截断低接受率的草稿后缀，避免浪费目标模型的计算。在参数规模最高达 196B 的稠密与 MoE 目标模型上，DLeap 均优于已有的并行草稿器与内置草稿器：在 Qwen3-8B 上平均加速比最高达 5.04 倍、峰值 7.44 倍，在 Qwen3.8-27B 上平均加速比最高达 2.67 倍、峰值 2.93 倍，并将高并发场景下的平均加速比提升最多 27%。

---

## 228. When Should AI Join In? Structuring and Pacing AI Agent Participation in Virtual Meetings

**arXiv ID:** 2612.49926 | [PDF](https://arxiv.org/pdf/2612.49926v1)

**作者:** Longfei Chen `[一作]` (ShanghaiTech University), Quan Li `[通讯]` (ShanghaiTech University)

**关键词:** `Human-Computer Interaction` `Agentic AI`

本文关注如何为虚拟会议中的AI智能体参与进行结构化组织与节奏调控——智能体的介入必须在共享注意、发言轮转与协调这一持续进行的实时过程中找到恰当的切入点。基于一项有12名参与者参加的探索性研究，作者提出了一个行为框架，该框架围绕四项协调目标来组织智能体的职责，并采用"规划—节奏"循环（plan-and-pace loop），将提出行动的行为与决定是否执行、推迟、合并或放弃该行动的决策分离开来。该框架被实例化为会议系统Chorus，其中包含四个角色专门化的智能体和一个共享工作区。在研究1（N=12）中，参与者报告称，与单一通用型智能体相比，Chorus提供了更清晰的职责边界和更明确的行动意图。在研究2（N=9）中，编码分析表明，在"有节奏调控"（With-Pacing）条件下的介入比"无节奏调控"（Without-Pacing）条件下的介入更常被判定为与讨论相关且时机恰当。这些发现共同为主动型AI会议智能体的可读职责设计与情境敏感的行动调控提供了设计启示。

---

## 229. Who Gets to Interrupt? A Measured-Latency Diagnostic Study of Simulated Audio-Visual Manipulation

**arXiv ID:** 2612.49881 | [PDF](https://arxiv.org/pdf/2612.49881v1)

**作者:** Shengzhe Fan `[一作]` `[通讯]`, Shengzhe Fan

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Anomaly Detection` `Reinforcement Learning` `Audio` `Multimodality` `Benchmark`

本研究考察了在截止时间压力下推理延迟如何影响机器人手臂需对邻近语音或拍手作出响应时音视频操控策略的性能，并检验原生音视频策略与模块化语音分离级联方案孰优。作者提出了MidMotion——一个基于ManiSkill3的50 Hz仿真诊断测试环境，将实测的同步GPU延迟直接计入指令可用时间，并在一个包含108个成对回合、涵盖四种留出合成语音的单次盲测套件上进行评估。模块化"分离+回退"级联方案（MOD-SEP-FB）取得92/108（85.19%）的严格成功率，而在非重叠音频上训练的冻结原生策略（GRPO-V4）为76/108（70.37%），确证性提升为+14.81个百分点（95%配对t置信区间[+5.12, +24.51]个百分点，Holm校正p=0.0092）。然而更细致的诊断表明两种范式均未占据绝对优势：分离+回退相比未做分离的模块化级联仅带来不显著的+3.70个百分点（p=0.3482），且在单说话人回合中原生策略优于模块化方案（51–53/54 对 48/54）。采用小规模微调的离线反事实锚点交换探针在干净对照条件下达到79.2%–87.5%，但精确成对准确率停滞在19.4%–33.3%。在录制的人类音频上（套件3A，该套件存在GPU-1金丝雀中止偏差），模块化分离优于混合鸡尾酒切换（14/18 对 5/18），并避免了咳嗽诱发的误停顿（0/3 对 2/3）；但在合成的真实拍手场景中，模块化启发式检测器在0/9个回合中触发，而原生策略在8/9–9/9个回合中成功停顿，鉴于其他实验中观察到的咳嗽误停顿，该结果相对于一般性冲动制动仍存歧义。所有闭环试验均使用单随机种子的冻结检查点，套件1–2采用四种留出合成说话人，混合套件3A采用操作者语音。

---

## 230. Targeted Adversarial Attacks on Flow-Matching Vision-Language-Action Models

**arXiv ID:** 2612.49921 | [PDF](https://arxiv.org/pdf/2612.49921v1)

**作者:** Weiming Song `[一作]` (Beijing University of Technology), Xuan Xie `[通讯]` (Macau University of Science and Technology)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Robotic Intelligence` `Optimization` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Flow-based Model` `Image` `Text` `Multimodality` `Sequential`

视觉-语言-动作（VLA）模型正日益被部署到实体机器人上，此时对抗性攻击会直接影响真实世界的动作，而现有的定向攻击通常需要在机器人上测试候选输入或污染训练数据。本工作表明，无需上述任一条件，仅通过优化的静态视觉或语言输入即可驱动流匹配（flow-matching）VLA 实现目标行为，同时保留原始指令。攻击涵盖视觉与语言两种模态，形式从数字篡改扩展到实体贴纸和可打印文本，并通过少量执行中采集的轨迹级参考数据、从视频中重建的轨迹或由轨迹片段拼接而成的数据来表示目标行为。作者为两种模态设计了统一的速度匹配目标，避免了对多步动作积分的反向传播，并从理论上证明了该目标与动作块预测误差之间的关系界。视觉输入通过可微的"打印-相机"模型针对贴纸直接优化，语言输入则采用梯度引导的词元搜索，在参考轨迹间轮换并分两阶段对候选进行排序。在四种流匹配 VLA、90 组 LIBERO-Goal 任务对上进行的超过 30 万次滚动实验表明，攻击能够成功诱导出攻击者指定的行为，即使在更具挑战性的条件下亦然；作者还进一步分析了攻击机制，并在实体机器人上验证了攻击的有效性。

---

## 231. DraftFormer: Drawing-wide Attention for Panoptic Symbol Spotting in CAD Drawings

**arXiv ID:** 2612.49911 | [PDF](https://arxiv.org/pdf/2612.49911v1)

**作者:** Sungwook Yoon `[一作]` (Yonsei University), Jong Won Ma `[通讯]` (Yonsei University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Classification` `Representation Learning` `Transformer` `Image` `Graph` `Benchmark`

本文研究计算机辅助设计（CAD）图纸中的全景符号识别任务，即为几何图元赋予语义标签与实例标签并识别符号实例。现有方法通常依赖CAD图元的点表示或线表示，难以在保持计算效率的同时刻画每个图元的完整空间范围。作者提出DraftFormer，一种栅格-矢量混合框架，它在每个图元的多个位置上从预训练的视觉Transformer（ViT）提取视觉特征，并将其聚合为单一的图元级表示，从而避免了将图元细分为点或线段。并行的矢量分支编码图元级几何属性，并通过整图自注意力建模图元间关系，两个分支相互融合，共同捕捉视觉外观、几何结构与全局上下文信息。作者还提出了复制族补全（copy-family completion）这一免训练的后处理策略，用于识别几何上完全相同的符号副本，并将高置信度预测传播至相应位置以恢复漏检实例。在FloorPlanCAD基准上，DraftFormer在不依赖图层、颜色或文本属性的情况下取得了89.1的全景质量（PQ），在传统评测协议下比此前不使用CAD专有元数据的最佳结果高出0.7个点，且在单块GPU上仅需50个训练轮次即可完成训练。

---

## 232. FUABench: Benchmarking LLM Agents for Direct Tokamak Plasma Control

**arXiv ID:** 2612.49909 | [PDF](https://arxiv.org/pdf/2612.49909v1)

**作者:** Yuanpan Zhu `[一作]` (XinZhuAI), Yue Wang `[通讯]` (XinZhuAI)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Time Series` `Sequential` `Benchmark` `Physics Related`

由大语言模型（LLM）驱动的智能体在计算机操作、机器人控制等交互领域已取得快速进展，但其能否直接实现托卡马克等离子体的闭环控制仍属空白，且缺乏专门的基准测试。为填补这一空白，本文提出了FUABench基准，用于在托卡马克模拟器中评估LLM智能体的直接闭环控制能力，涵盖四类任务：稳态位置与形状维持、多X点位形以及动态轨迹跟踪，并系统考察了LLM推理投入程度与LLM—模拟器交互协议对控制质量的影响。评估结果界定了能力边界：领先的LLM智能体在稳态位置与形状维持任务上表现可靠，但在多X点与动态轨迹任务上明显落后于面向任务设计的强化学习控制器。去除测量噪声与延迟可在这些复杂任务上带来显著提升；当四个X点同时有效时，该智能体可达到与强化学习控制器相当的性能。上述发现既揭示了LLM智能体用于直接等离子体控制的潜力，也暴露了当前的局限，而FUABench建立了一套系统化评估框架，旨在为将LLM智能体融入聚变控制系统的未来研究提供指引。

---

## 233. Driving Through Wildfire Smoke: Closed-Loop Benchmarking and Failure Diagnosis of Vision-Language-Action Models for Autonomous Driving

**arXiv ID:** 2612.49912 | [PDF](https://arxiv.org/pdf/2612.49912v1)

**作者:** Parthib Roy `[一作]` (University of California, Merced), Ross Greer `[通讯]` (University of California, Merced)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Benchmark` `Data-Centric Learning` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Vision-Language-Action Model` `Vision Language Model` `Image` `Video` `Multimodality`

本研究针对野火烟雾条件下真实驾驶数据稀缺、以及在此类环境中测试自动驾驶系统存在风险的问题，在NVIDIA Isaac Sim中构建了一个闭环基准，将清晰空气场景与模拟烟雾场景配对，涵盖18种驾驶场景（包括急弯、抛锚车辆、对向来车和行人），并辅以利用Cosmos-Transfer 2.5生成的配对视频。在对七个开源驾驶模型及openpilot进行评估后，作者发现八个系统中的六个在烟雾条件下驾驶得分更低，不过若干失败情形在清晰空气中同样出现；例如ReCogDrive在全部54次清晰空气测试中均近乎停车而未发生碰撞，这说明仅凭碰撞次数可能掩盖过早停滞的问题。为探究冻结模型表征中嵌入的车道信息能否改善预测轨迹，作者提出了车道探针牵引法（Lane-Probe Pull，LPP），该方法从隐藏状态中估计横向偏移与航向误差，并据此修正轨迹曲率。在17种场景中，LPP使Alpamayo 1.5在清晰空气下的平均横向漂移减少85.7%，在烟雾下减少83.5%；而对于烟雾条件下的Alpamayo 2 Edge，漂移下降62.5%，但发生碰撞的次数却从51次测试中的8次增至24次，表明更好的车道居中保持可能与更多碰撞同时出现。作者已公开发布代码、仿真环境，以及包含80个驾驶场景（清晰空气与模拟烟雾）的四摄像头数据集。

---

## 234. Estimating and Certifying an LLM Judge's Order-Averaged Winner

**arXiv ID:** 2612.49882 | [PDF](https://arxiv.org/pdf/2612.49882v1)

**作者:** Ibne Farabi Shihab `[一作]` (BRAC University), Mubina Asrafi `[通讯]` (Ahsanullah University of Science and Technology)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了当所呈现回答的顺序发生变化时，语言模型评审给出的裁决会如何波动，并研究了应如何对这类顺序进行采样，以可靠地识别出平均得分最高的回答。作者将呈现顺序的选择与接收其得分的序贯检验过程分离开来，并在三种评审模型和两种统计检验方法上对此进行了评估。在 MT-Bench 上，相较于八种不同的随机顺序，位置平衡使真实获胜者的识别率提升了 15.5 至 40.7 个百分点。然而，在五选一的 CommonsenseQA 上，40 次平衡调用在 98.59% 的试验中都能识别出 Mistral-7B 的获胜回答，却从未能在 5% 风险水平下对其作出认证；而独立调用识别出获胜者的频率较低，却在 65.04% 的试验中实现了认证。用十次序贯更新替换为一次有界平均操作，代价是额外增加 26.03 至 41.45 次评估，不过对顺序进行平衡使这一代价的变化不足一次评估。在匹配的 MT-Bench 回答对上，相较于独立采样，位置平衡使评审与穷举式评审的一致性提升了 11.9 至 27.8 个百分点，但与人类投票者的一致性仅提升了 0.1 至 5.8 个百分点，并且在投票者意见不一致的情形下，它强化了评审模型自身的偏好。

---

## 235. Rank-Metric Decoding with Incorrect Local Decoder Outputs

**arXiv ID:** 2612.49908 | [PDF](https://arxiv.org/pdf/2612.49908v1)

**作者:** Xiaofeng Chen `[一作]` (Sun Yat-sen University), Guorui Ma `[通讯]` (Shanghai Institute for Mathematics and Interdisciplinary Sciences)

**关键词:** `Information Theory` `Optimization` `Computational Efficiency`

本文研究了在部分本地译码器输出有误的情况下，秩度量列表译码需要多少次投影才足够，具体设定为：至少有 H 个输出与所发送的码字一致，但这些输出的位置索引未知。作者的方法是对每一个保留 H 个分块的组合，构造相应本地剩余分量的张成空间，并证明：若任意两个这样的张成空间的交维数至少为 a，则对于最小秩距离 d，一致译码半径至少为 ⌊(d−1+a)/2⌋，文中还给出了取等条件，其中包括非线性码的情形。对于一个具体构造——取长度为 66h 的码的六个接收分块、H=3——四次预先选定的投影即可通过有界距离 Gabidulin 译码在秩至 ⌊31h/2⌋ 时恢复完整的列表；而当秩介于 ⌊31h/2⌋ 与 16h 之间时，随着 q 增大，所需投影的最小数量按 (3+O(q⁻¹))q^{(2T−31h)(66h−T)} 增长，且该界关于 h 和 T 是一致的。在秩为 15h 时，最优的最坏情形计数为两次投影加四次单分块缩短，而当第一个核与其余符号无关时，自适应投影可实现最优的最坏情形期望代价 5/4。在五个批次、每批 30 个构造输入的实证比较中，投影使用了 31 次调用，而缩短使用了 46 次，并且相对于使调用次数最少的缩短顺序，投影将平均在线时间降低了 12.2–16.6；不过在调用次数相同时，缩短在全部 100 个输入上都更快，而在其余 50 个输入上投影更快。

---

## 236. RegBench: Source-Grounded Benchmarks for Regulatory Cross-Reference Reasoning

**arXiv ID:** 2612.49873 | [PDF](https://arxiv.org/pdf/2612.49873v1)

**作者:** Dayi Song `[一作]` (Fudan University), Bo Yan `[通讯]` (Fudan University)

**关键词:** `Artificial Intelligence` `Retrieval` `Data Synthesis` `Data-Centric Learning` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Graph` `Benchmark` `Finance Related`

RegBench 是一个用于评估语言系统能否在长篇监管文档中沿交叉引用链完成完整的、基于来源的推导任务的基准，现有涵盖长文档检索、多跳问答以及针对短法条单元的引文关联检索的基准均未对此进行充分评估。该基准包含 827 个专家级问题，这些问题以从 DNV 船舶规则和美国巴塞尔 III 资本监管规定（12 CFR Part 217）中提取的 4,766 条原子事实命题为依据。前沿系统在 DNV 上的严格准确率仅为 17%–49%，在巴塞尔规定上为 17%–57%，且随着所需上下文范围的扩大，性能随之下降；由第三方供应商提供的独立评审模型保留了 42 组成对排序中的 40 组，支持了评估结果的可靠性。在固定阅读器的条件下，两种已发表的图式检索增强生成（graph-RAG）检索器未能弥合证据发现方面的差距：HippoRAG 的表现与 BM25 相当，而 GraphRAG 的局部搜索上下文在两个语料库上均比 BM25 低 16–18 个百分点。为规模化构建基准，作者提出了一种图锚定的生成流程，该流程从监管交叉引用图中采样引用链以合成场景，并辅以一种经过校准的审计机制（v5d），在无需专家逐题复核的情况下界定质量；该自动审计在一个经过完整审计的 200 题 DNV 题池中与领域专家标注在 99.0% 的条目和 99.1% 的原子事实上保持一致，并且无需调参即可迁移至 12 CFR Part 217，从而支持在基准规模上进行严格的原子事实评估。

---

## 237. Continuous Time Modeling for Video Moment Retrieval based on Multimodal Large Language Model

**arXiv ID:** 2612.49848 | [PDF](https://arxiv.org/pdf/2612.49848v1)

**作者:** Takehiro Imamura `[一作]` (Nagoya University), Tomoki Toda `[通讯]` (Nagoya University)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Text` `Multimodality`

本文研究视频时刻检索（VMR）任务，即在视频中定位与自然语言查询相对应的时间片段，并提出了一种基于多模态大语言模型（MLLM）的连续时间建模框架。与以往基于MLLM的方法将时间戳生成为离散文本词元不同，作者用一个特殊词元替代时间戳文本，并通过专门的Time Decoder对其进行解码以直接预测连续时间值，同时辅以互补的Time Encoder将连续时间映射回MLLM的表示空间，从而在自回归生成过程中实现连续时间的无缝融合。这种连续时间建模方式保留了数值结构，并可通过时间回归损失进行显式优化。在多个基准数据集上的实验表明，该方法相较离散时间基线取得了一致的性能提升，作者还进一步分析了不同的特殊词元设计方案，以期为基于MLLM的视频时刻检索中的连续时间预测确定有效策略。

---

## 238. MM-ImpBench: Measuring Multimodal Implicitness for Graded Evaluation of Vision--Language Models

**arXiv ID:** 2612.49855 | [PDF](https://arxiv.org/pdf/2612.49855v1)

**作者:** Runze Sun `[一作]` (Tsinghua University), Jiwen Lu `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Safty and Privacy` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

视觉-语言模型在多种多模态任务中已展现出强劲性能，但其识别隐含语义的能力——这对检测隐晦仇恨言论与有毒语言等安全敏感应用至关重要——仍未得到充分评估。现有基准往往通过特定现象类别或二元标签来刻画隐含性，难以揭示图文配对中间接程度的高低，也无法反映模型性能随信息表达愈发间接而衰减的情况。为弥补这一空白，作者提出将多模态隐含性视为一种连续的、与任务无关的属性，并引入 MM-ImpScore：一种无需参考的度量指标，其基础在于图文配对的表层组合意义与二者联合解读所产生的语用意义之间的差异；该指标在一个受控语义族数据集上训练，这些语义族在变化交际直接性的同时大致保持预期命题不变。基于 MM-ImpScore，作者构建了 MM-ImpBench，对来自仇恨言论、攻击性内容、讽刺及多模态安全等六个现有数据集的样本进行隐含性评分，并将其划分为不同的隐含性层级。在该基准上对视觉-语言检测器的评估显示，随着间接性增强，检测准确率呈现反复出现的下降趋势；作者还证明，仅将高隐含性输入路由至详细推理流程，相比始终启用推理可在保持或提升性能的同时降低延迟。代码与数据将会开源。

---

## 239. DriveOPD: Multi-Teacher On-Policy Distillation for Closed-Loop Autonomous Driving

**arXiv ID:** 2612.49845 | [PDF](https://arxiv.org/pdf/2612.49845v1)

**作者:** Yubing Gao `[一作]`, Junchi Yan `[通讯]`

**关键词:** `Robotics` `Autonomous Driving` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Optimization` `Reinforcement Learning` `Flow-based Model` `Sequential`

本工作聚焦于将多个经强化学习训练的驾驶专家整合为具备强大闭环性能的统一规划器所面临的挑战，指出低效探索使专家训练困难，而分布偏移则阻碍闭环能力的迁移。作者提出DriveOPD——一种面向流匹配规划器的框架，其在二阶差分空间中引入结构化探索，以生成时间相关的轨迹扰动，从而实现高效强化学习。首先，在依据不同失效模式识别出的场景子集上分别训练专用专家，随后通过闭环多教师同策略蒸馏（OPD）将各专家的互补能力整合为统一的学生规划器，其中专家既在学生自身驾驶决策所诱导的环境状态下进行监督，也在轨迹生成过程中经过的中间流状态上进行监督。通过面向强化学习的单点流近似与面向OPD的局部速度场匹配，实现了高效优化，避免了对完整流积分的反向传播。在nuPlan和interPlan上的实验表明该方法达到了最先进的规划性能，DriveOPD在Test14-hard上较此前最优方法提升4.84/2.28分（NR/R），在interPlan10/Full上提升3.41/7.09分。

---

## 240. Learning Shared Continuous Dynamics from Unpaired Population Snapshots

**arXiv ID:** 2612.49838 | [PDF](https://arxiv.org/pdf/2612.49838v1)

**作者:** Mengxi Gao `[一作]`, Liang Han `[通讯]`

**关键词:** `Artificial Intelligence` `Object Tracking` `Segmentation` `Representation Learning` `Stochastic Differential Equation` `Image` `Video` `Biomedical Data` `Sequential` `Benchmark`

演化系统通常只能以有序的、非配对的分组形式跨阶段观测，既无法追踪个体，也未知阶段之间的间隔，这使得跨阶段比较样本十分困难，因为此类比较会将演化效应与个体差异混杂在一起。为解决这一问题，作者提出了多边际潜动力学（Multi-Marginal Latent Dynamics，MM-LD）方法，该方法学习一组共享坐标，使非线性演化在其中服从单一的线性随机过程。其闭式转移可用于为候选匹配打分、依据阶段顺序估计相对间隔，并预测任意间隔处的状态；每个中间分组都从两侧引导坐标的确定。该方法通过软匹配将这些分组串联为最大熵路径分布，并在短时程与长时程上拟合单一的共享漂移项。在缺乏真实配对的情况下，候选平均会使均值预测向内收缩，但从学习到的转移中采样可保留各均值周围的离散度，从而预测总体分布；而双向拟合则在推进个体或连接候选样本时限制了这种收缩。在多项应用中，MM-LD 在旋转数字数据上恢复了间隔顺序与长程路径，在无需年龄或身份分类器损失的情况下对未见人脸进行了增龄，在无标注视频中分割并追踪密集细胞，并在三个单细胞基准上预测了留出总体。

---

## 241. From Actions to Consequences: Consequence-Grounded Action Latents with Test-Time Alignment for Robot Policies

**arXiv ID:** 2612.49918 | [PDF](https://arxiv.org/pdf/2612.49918v1)

**作者:** Chupeng Liu `[一作]` (University of Sydney), Haomin Liu `[通讯]` (InSpatio)

**关键词:** `Robotics` `Robotic Intelligence` `Domain Adaptation` `Representation Learning` `Vision-Language-Action Model` `Auto Encoder` `Multimodality` `Sequential` `Benchmark`

部署阶段的控制器失配可能导致通用机器人策略发出的相同动作指令产生不同的物理后果，因此纠正此类偏差需要明确指定预期的动作后果，并利用对实际后果的反馈来调整后续动作。作者提出了一种面向后果的动作潜空间用于策略学习，其实现方式为：通过一个后果锚定动作编码器（CGAE）将动作块编码为潜变量，并联合训练一个后果预测器，将这些潜变量映射为实际的末端执行器运动与夹爪状态；随后在冻结的CGAE潜变量监督下对策略的动作专家模块进行微调，使其潜动作空间锚定于预期的物理后果。在测试阶段，测试时后果对齐（TTCA）引入一个轻量级适配器，用一个学习到的补偿量对预期后果进行偏移，再将结果映射回潜空间；该适配器根据预期后果与实际后果之间的差异进行更新，梯度通过复用的后果预测器反向传播，从而在闭环中补偿控制器失配，而无需修改策略本身。在随机控制器扰动下，该方法在四个LIBERO测试套件上使一种具有代表性的WAM策略的平均成功率提升16.0个百分点，使一种具有代表性的VLA策略提升7.3个百分点。

---

## 242. Success-Guided Activation Steering: Prompt-Level Prediction and Gating at Matched Safety

**arXiv ID:** 2612.49823 | [PDF](https://arxiv.org/pdf/2612.49823v1)

**作者:** Riyansh Kallu `[一作]` (Independent Researcher), Monica Spisar `[通讯]` (Independent Researcher)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文研究了在真正实施引导（steering）之前，有多少关于是否应采用激活引导以实现拒绝的决策可以被预先做出，以及在安全水平相当的情况下，以预测的引导成功率作为门控依据是否优于以预测的有害性作为门控依据。作者以 H2O-Danube2-1.8B-chat 作为测试模型，结果表明：始终开启引导可将模型对"应当拒绝"提示的连贯拒绝率从 35.2% 提升至 70.7%，但同时使可回答问题（OR-Bench）上的过度拒绝率从 4.6% 激增至 43.7%，并使 MMLU 准确率下降 2.65 个百分点。基于提示通过状态（prompt pass）的线性探针能以 0.659 的 AUROC 预测引导是否成功，而无论是考察已生成的前六个词元还是对这些词元施加引导，都未能带来可检测到的额外增益；在模型未经引导时无法拒绝的 438 条有害提示中，通用探针无法可靠地将引导可修复的样本排在其余样本之前（AUROC 为 0.552），但专门在这类提示上训练的探针可达 0.692。作者通过"在相同安全增益下所产生的过度拒绝量"来比较各种门控方式：在始终开启引导所取得的全部安全增益下，基于与有害提示相似度的门控（CAST）比成功率引导门控多保留 0.98 个 MMLU 百分点，且过度拒绝率无可检测差异；但在达到一半和四分之三的安全增益时，成功率引导门控的过度拒绝率比 CAST 低 12.0 和 16.2 个百分点，比有害性预测探针低 7.1 和 7.7 个百分点，且 MMLU 上没有可检测到的损失，这表明成功率引导门控在部分安全增益下能够提供更好的过度拒绝权衡。

---

## 243. TETHER: Robust Watermarking for Diffusion Models via Latent Synchronization and Content Binding

**arXiv ID:** 2612.49905 | [PDF](https://arxiv.org/pdf/2612.49905v1)

**作者:** Cheng-Yi Lee `[一作]` (Michigan State University), Qiben Yan `[通讯]` (Michigan State University)

**关键词:** `Cryptography and Security` `Generation` `Safty and Privacy` `Adversarial Attack` `Diffusion model` `Image`

本文研究了潜在扩散模型（Latent Diffusion Models）中现有生成内水印方案易受去除攻击与伪造攻击的脆弱性问题：去除攻击会导致验证器拒绝合法加水印的图像，而伪造攻击则会使验证器接受伪造图像。作者发现，通过诱导空间错位实现的去除攻击往往在未真正消除水印的情况下就规避了检测，因为一旦校正由此产生的偏移，水印检测即可基本恢复。基于这一洞见，作者提出了TETHER框架，该框架将盲潜空间同步与内容绑定相结合：前者利用预定义的同步模板引导对恢复潜变量的对齐，后者通过在最后若干去噪步骤中注入经密钥投影从语义特征导出的内容相关载体，实现内容绑定，并由验证器检验水印与所接收图像语义的一致性。在与代表性水印方案的广泛对比评估中，TETHER在十一类去除攻击下取得了90.8%的平均真阳性率，在四类伪造攻击下取得了1.2%的平均误接受率。作者进一步将TETHER扩展至事后水印场景，并证明其各组成部分能够增强现有初始噪声类水印方案，使其同时抵御去除与伪造威胁。

---

## 244. Auto-Adapter: Physics-in-the-Loop Robot Driver Synthesis for Embodied LLM Agents

**arXiv ID:** 2612.49914 | [PDF](https://arxiv.org/pdf/2612.49914v1)

**作者:** Yifan Wang `[一作]` (University College London), Adriano Koshiyama `[通讯]` (University College London)

**关键词:** `Robotics` `Robotic Intelligence` `AI Code Assistant` `Data Synthesis` `Autonomous Driving` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Reinforcement Learning` `Text` `Multimodality` `Benchmark` `Physics Related`

本工作研究的是自动合成 Python 驱动层（工具 API）的问题，该驱动层将运动与感知原语暴露出来，以便在新型机器人上部署使用工具的 LLM 智能体；目前这项工作针对每台机器人需要数天到数周的人工编写工作量。作者提出了 Auto-Adapter，一个五阶段的 LLM 智能体流水线，它读取 MJCF 或 URDF 规范，在提示词指定的控制器类中生成自包含的驱动代码，并依据仿真器状态进行迭代修正，直至固定的测试框架通过。在八款机器人上，该系统生成的驱动均通过结构校验与冒烟测试，每个的成本为 2.98 ± 0.84 美元、耗时 7.8 ± 1.6 分钟。在 SO-101 的 Reach-and-Pick 任务上，Auto-Adapter 与采用相同 API 的 Code-as-Policies 基线均达到 100% 成功率，而逐技能的强化学习控制器在无法进行新训练的情况下无法跨技能族迁移；在一套完整的 13 项任务上，Auto-Adapter 在总体表现上领先于同 API 基线，并在五家供应商所提供的七个大模型中的六个上优于该基线。不过，作者强调了一个重要的边界条件：使用工具并不意味着具备合成工具的能力——所有七个被测模型都能操作已合成的 API，但只有三个能够编写出自身经过验证的驱动代码。作者发布了十个驱动产物、基线以及一份规范的结果文件，以支持后续研究。

---

## 245. Stored or Computed? Separating Compositional from Holistic Representations of Binomials in Language Models

**arXiv ID:** 2612.49875 | [PDF](https://arxiv.org/pdf/2612.49875v1)

**作者:** Zachary Nicholas Houghton `[一作]` (University of Oregon), Emily Morgan `[通讯]` (University of California, Davis)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Text`

本研究考察了语言模型在二项式排序偏好（如"盐与胡椒"与"胡椒与盐"）中如何在抽象的组合性概括与记忆性的项目特定知识之间取得平衡。通过对来自五个模型家族的16个语言模型的隐藏状态进行探测，作者发现，尽管模型确实习得了抽象的排序偏好，但二项式在训练数据中的相对频率会在这些抽象模式之外预测模型的偏好，且这种项目特定效应在更频繁出现的二项式中更强。一种将跨词注意力置零的干预手段——从而将表征限制为两个构成词之和的函数——能够缓解但无法消除频率驱动的项目特定影响，这表明单个词语的词汇表征本身编码了部分短语层面的信息。此外，对训练检查点的分析显示，项目特定知识在改变短语层面表征之前先改变了词汇表征，这暗示了一种时间顺序：词层面的记忆先于短语层面结构的形成。

---

## 246. From Variational Quantum Eigensolver Theory to Runtime Test Oracles: A Testing Framework for Hybrid Quantum--Classical Software

**arXiv ID:** 2612.49872 | [PDF](https://arxiv.org/pdf/2612.49872v1)

**作者:** Avner Bensoussan `[一作]` (King's College London), Mohammad Reza Mousavi `[通讯]` (King's College London)

**关键词:** `Software Engineering` `Anomaly Detection` `Optimization` `Safty and Privacy` `Benchmark` `Physics Related`

混合量子-经典（HQC）软件需要集成测试，因为其正确性取决于整个优化过程中量子线路、测量、经典优化器与执行之间的交互，而对线路进行单独测试或仅检查最终目标值可能会遗漏这些交互中的缺陷。作者提出了一个面向追踪（trace-driven）的运行时预言机（oracle）框架，用于将HQC软件作为整体进行测试，并将其描述为首个使HQC优化的互补运行时属性得以落地的统一框架。该框架包含七个预言机，组织为四个层次，用于评估可训练性、可表达能力、采样充分性、参数敏感性、优化器契约、物理一致性以及结果质量，每个预言机都规定了其证据要求，并在观测不完整时给出保守判定。通过故障注入、变异分析以及对15个开源变分量子本征求解器（VQE）仓库的研究开展的评估，揭示出最终输出检查所忽略的缺陷，包括参数不敏感的线路、测量预算不足、优化器过早终止或静默终止，以及具有误导性的优化轨迹；作者向原始仓库提交了14份报告（其中一份后被撤回），维护者修复了六个缺陷并承诺修复第七个，其中一个已修复的案例虽能返回正确的能量值，却错误地将试验评估记录为优化器步数。变异分析显示，该测试套件可杀死164个非等价变异体中的78%，而过程级预言机杀死了31个被最终输出检查和某一指定关系测试基线共同遗漏的变异体。作者指出，其在大规模实例或含噪声量子硬件上的有效性仍有待确立。

---

## 247. A $2$-closed permutation group with nonuniversal first-order invariant networks

**arXiv ID:** 2612.49868 | [PDF](https://arxiv.org/pdf/2612.49868v1)

**作者:** Ambrus Pal `[一作]` `[通讯]` (Eötvös Loránd University), Ambrus Pal (Eötvös Loránd University)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Graph Neural Network` `Graph`

本文给出了 Maron、Fetaya、Segol 和 Lipman 关于某类神经网络通用性的一个猜想的反例。作者考虑同构于 S₆ 的置换群 G 作用在一个六元元素集合的 15 个无序偶对上，并证明该群是 2-闭的。然而，他们表明，无论激活函数如何，每一个一阶 G-不变神经网络都无法区分六圈图的边指示向量与两个不相交三角形图的边指示向量。由于这两个向量可以被一个 G-不变的三次多项式分开，作者由此得出结论：这样的多项式不能被一阶 G-不变神经网络任意好地逼近。

---

## 248. Towards Unbiased Test-Time Adaptation for Vision-Language Models

**arXiv ID:** 2612.49853 | [PDF](https://arxiv.org/pdf/2612.49853v1)

**作者:** Jiuzheng Yang `[一作]` (Southeast University), Xin Gong `[通讯]` (Southeast University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Domain Adaptation` `Computational Efficiency` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

基于统计的测试时自适应（TTA）通过将测试数据流归纳为固定规模的类别统计量，无需反向传播或实例存储即可高效地自适应视觉-语言模型，但存在两个关键局限：持续的类别级预测偏好会反复错配 incoming 特征，导致类别状态中出现预测偏差累积；而加性特征聚合会保留类别共享成分，即使类别分配正确也会造成分类器同质化。为解决这些问题，作者提出了无偏测试时自适应方法（UTTA），通过两种机制联合调控类别分配与分类器构建：历史引导的分配去偏机制利用历史类别响应来减少累积类别状态中的分配误差；活动度条件化的分类器构建策略依据数据流全局坐标活动度对累积类别状态进行重加权，以抑制共享成分的主导地位并保留类别特异性区分。大量实验表明，该方法在多种设置下均表现出强大的自适应性能，在大规模 ImageNet-1K 上保持了零样本 CLIP 95% 的吞吐量，且所提出的组件可作为现有基于统计的 TTA 方法的轻量级插件。

---

## 249. Twin-Track Channels: Routable OTS-PC with Unconstrained Dispute Windows and Survivable Data Loss

**arXiv ID:** 2612.49860 | [PDF](https://arxiv.org/pdf/2612.49860v1)

**作者:** Sergio Demian Lerner `[一作]` `[通讯]` (Fairgate Labs), Sergio Demian Lerner (Fairgate Labs)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Finance Related`

本文提出了双轨通道（Twin-Track Channels），这是一种可路由的 OTS-PC 通道构造，旨在解决标准 OTS-PC 通道中的一处限制：其惩罚交易必须指定一个在通道建立时即已固定的 outpoint，这迫使所有聪——包括 HTLC 输出——都被锁定直至争议窗口期结束，从而将 HTLC 的解决与通道所公布的 cltv_expiry_delta 耦合在一起。其关键机制是在通道建立时将通道拆分为两个"资金池"：一个流量池（flow pot）用于限定在途价值，一个非流量池（non-flow pot）承载已结算余额，惩罚机制也相应地按池拆分。每个资金池由各自的链来花费——流量链带有较短的相对时间锁，非流量链则受争议窗口期约束——因此 HTLC 输出在通道一方单方面关闭声明后经过若干个区块即可被花费，而无需等待完整的争议窗口期，从而将转发预算与争议窗口时长解耦。两个子协议用于应对可存活的数据丢失：惩罚机制以惩罚方的状态结算余额并转移一笔罚金，这意味着一个被悄然回滚的数据库只会使其所有者损失一笔罚金和在途价值，而非其全部保证金；而完全丢失状态的所有者可以迫使交易对手逐个资金池地公布状态，交易对手未予结算的任何资金池将全部归该所有者所有。此外，被委托的观察塔（watchtower）可以在不了解通道内容的情况下为其提供防护。

---

## 250. Sharp Binary Search with Distributional Predictions

**arXiv ID:** 2612.49837 | [PDF](https://arxiv.org/pdf/2612.49837v1)

**作者:** Bob Dong `[一作]` `[通讯]` (Johns Hopkins University), Bob Dong (Johns Hopkins University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文重新研究了学习增强（learning-augmented）设定下的经典二分查找问题：隐藏索引从一个未知分布 p 中抽取，而算法接收到一个预测分布 p̂。Dinitz 等人（NeurIPS 2024）的先前工作给出了一个渐近紧的算法，其期望查询次数为 O(H(p) + log η)，其中 H(p) 是 p 的香农熵，η 是 p 与 p̂ 之间的推土机距离（earth mover's distance）。本文确定了最优的最坏情形查询复杂度（包含首项常数）：给出了一个算法，对每个满足 η ≥ 4 的实例，其期望查询次数至多为 H(p) + log η + 2 log log η + 4；同时构造了一族困难实例，表明任何算法在其中至少一个实例上都需要至少 H(p) + log η 次期望查询。与先前算法在长度倍增的分阶段中交替使用两种搜索过程不同，所提出的算法显著简洁：它将预测分布重加权一次，做法是将其与一个在距离 d 处以 1/(d log² d) 衰减的重尾噪声进行卷积，然后反复查询加权中位数，从而使搜索同时对任意幅度的预测误差保持鲁棒。

---

## 251. Awakening Verbalizer Forensics: Training-Free Readout Alignment for AI-Generated Image Detection in MLLMs

**arXiv ID:** 2612.49913 | [PDF](https://arxiv.org/pdf/2612.49913v1)

**作者:** Changshuo Wang `[一作]` (Shanghai Jiao Tong University), Lizhuang Ma `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Anomaly Detection` `Computational Efficiency` `Representation Learning` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Multimodality`

多模态大语言模型（MLLM）在AI生成图像检测方面展现出潜力，但现有方法通常以二元真实/伪造监督信号对其进行微调，即便辅以解释性目标，也往往过拟合于训练集特有的伪造模式而缺乏泛化能力。作者观察到，冻结的MLLM表征中已经编码了可迁移的取证信息，而预训练的言语化器（词表投影层）并未充分利用这些信息。为此，他们提出了取证读出对齐（Forensic Readout Alignment，FRA）——一种无需训练的方法：仅使用真实图像与来自单一生成器的伪造图像来估计一个带边界偏移的取证方向，随后将该方向编码进真实/伪造答案词元的词表投影权重中，全程不更新主干网络、不进行任何基于梯度的训练。FRA保留了两个答案词元行之间的原始距离与中点，使拟合出的边界相对于整个词表保持校准。在使用与被评估方法相同的训练数据时，FRA取得了最佳的整体跨生成器检测性能，优于基于LoRA的适配方法，并且在不同训练生成器、不同训练集规模以及不同MLLM主干上均保持有效。作者将FRA定位为一种轻量级方法，能够唤醒预训练的取证能力，同时保留主干网络原有的通用语言与视觉理解能力。

---

## 252. Evaluation of Cooking Utensil Reasoning in Large Language Models

**arXiv ID:** 2612.49832 | [PDF](https://arxiv.org/pdf/2612.49832v1)

**作者:** Akane Ueda `[一作]` (The University of Electro-Communications), Atsushi Shibata `[通讯]` (The University of Electro-Communications)

**关键词:** `Computation and Language` `Robotic Intelligence` `Classification` `Transformer` `Large Language Model` `Text` `Benchmark`

大语言模型正日益被应用于烹饪机器人，然而菜谱往往包含并未明确说明的信息，例如应使用哪些厨具、以及前序步骤中食材所产生的中间状态；已有工作主要关注对食材的推理，而大语言模型推断烹饪厨具的能力尚未得到评估。为解决这一问题，作者对100份菜谱标注了所使用的容器和工具，并基于"推理粒度越细任务越难"这一假设，为容器和工具推断分别设计了四种粒度递增的任务，进而评估了多个大语言模型。与上述假设相反，菜谱层面的厨具推断任务取得了最高的宏平均F1分数（容器为0.905，工具为0.823，均由GPT-5.5取得），且分数并未随粒度变细而下降，表明厨具推断的难度并不取决于粒度。通过比较步骤中是否明确提及厨具时的召回率发现，在所有任务中，对隐含提及的厨具的召回率都更低，差距最高达0.46，这说明隐含厨具推断仍是尚未解决的难题；对错误的进一步人工检查还显示，错误不仅包括明显的推断失败，也包括可作为合理替代方案的预测，这提示仅允许单一正确答案的评估方式可能低估了大语言模型的厨具推断能力，未来的评估应接受多个合理答案。

---

## 253. One Objective Is Not Enough: Benchmarking Complementary Learning Objectives for Robust World Models

**arXiv ID:** 2612.49893 | [PDF](https://arxiv.org/pdf/2612.49893v1)

**作者:** Shubh Garg `[一作]`, Amit Sheth `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Data-Centric Learning` `Robotic Intelligence` `Transformer` `World Model` `Contrastive Learning` `Image` `Video` `Benchmark`

本文探讨互补学习目标如何促成对干扰因素鲁棒的世界模型，并提出了一个诊断性基准和一个受控的多目标训练框架。诊断性评估揭示出系统性的混淆现象：一个大型预训练视频世界模型（V-JEPA 2）在相机旋转后将光照变化排在运动物体之前（AUC 为 0.40），而采用单一架构训练的七种基于预测的目标在重访场景上至多达到 0.55 的 AUC。本文提出一个带有显式秩条件与干扰覆盖假设的可辨识性命题，并通过预注册的仿真扫描实验加以验证，说明仅依靠预测损失无法保证将世界状态变化与干扰因素分离，而成对的监督信号则能够分离已被覆盖的干扰方向。该基准包含六个测试集、共 9,311 个样本对，涵盖留出的仿真房屋、真实重扫场景和厨房，并提供了平凡参照与有监督参照分数以及预注册的判定规则。所提出的交互对比方法在无需人工变化标注的情况下引入第二个目标，采用等权标量化，将重访 AUC 从 0.54 提升至 0.77，并把暗光条件下的判别力提高到 0.54 的 AUC 点估计，而基于预测的基线仅为 0.06–0.28；不过相对于 DINOv3，正常光照条件下的差异不具有统计显著性。目标组件消融实验与多维度评估进一步刻画了鲁棒性增益的来源以及仍然存在的性能权衡。

---

## 254. Externalization: spectral encoding of morphosyntax, parameter setting, and vocabulary insertion

**arXiv ID:** 2612.49870 | [PDF](https://arxiv.org/pdf/2612.49870v1)

**作者:** Isabella Senturia `[一作]` (Yale University), Matilde Marcolli `[通讯]` (California Institute of Technology)

**关键词:** `Computation and Language` `Graph`

本文在生成语言学中极简主义方案的数学模型框架内，对外化（Externalization）的若干方面加以发展，将外化视为从结构形成的普遍核心机制（对工作空间实施的合并运算）通往语言特有的参数筛选、平面化与词库插入之间的桥梁。其关键机制在于运用谱图理论，通过叶距离矩阵来编码句法对象、通过顶点距离矩阵来编码形态对象，将其表示为欧氏空间中的点，从而使句法与形态的参数筛选可以实现为借助超平面排列对点集的分离。为纳入句法中的语序参数与形态中的语素排序，利用谱的符号结构来编码平面结构的选择。作者指出，谱嵌入保真度所受的树规模限制，与学习过程中通过正例设定参数所需的典型结构规模的合理界限是相容的。该框架建立在作者此前关于句法—形态接口的模型之上，用以将句法参数、形态参数及形态句法参数的联合筛选作用与词库插入共同建模为外化中的形态—词库对应关系，并与他们早期工作中所描述的句法—形态对应关系的细化相兼容。

---

## 255. The First Tap Is Personal: Stage-Aware Personalization for Small Mobile GUI Agents

**arXiv ID:** 2612.49894 | [PDF](https://arxiv.org/pdf/2612.49894v1)

**作者:** Jiaxing Zhao `[一作]` (Jilin University), Xuan Song `[通讯]` (Jilin University)

**关键词:** `Computation and Language` `Computational Efficiency` `Recommendation System` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Prompt Engineering` `Vision Language Model` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

本文研究了将小型移动端 GUI 智能体个性化以应对模糊用户请求这一挑战——此类请求的解释取决于用户个人习惯。作者指出，现有方法要么在每一步都注入用户历史（耗费数千个提示词 token），要么将其编码为每个用户的专属权重（往往无法恢复用户意图）。通过对 AndroidIntent 上真实用户日志的分析，作者发现 4B 智能体的个性化差距几乎完全集中在第 0 步：一旦请求被解析清楚，智能体有无个人上下文的表现相当。为此，他们提出了 MiniMe，该方法通过一次"事后重标注"（hindsight relabeling）流程将日志中的个人信息与共享信息分离：一方面把每个回合转化为模糊请求，用于训练共享权重在歧义条件下行动；另一方面生成显式证据，仅在由阶段门控策略控制的第 0 步读取。在 AndroidIntent 上，MiniMe 以每步 724 个提示词 token 取得了 50.95 的用户宏平均累计成功率，优于全部十二个同骨干网络基线（其中包括需要 4.3 倍上下文的检索方法），并在相同检索条件下与云端前沿模型持平或接近；其每步运行速度比检索方法快 5.4 倍，在 4 比特量化下保持无损（51.30，而量化后的检索方法为 44.88），可迁移至 Qwen3-VL-8B、Qwen2.5-VL-3B 和 InternVL3.5-4B，无需重新训练即可将首步准确率迁移到第二个基准，并通过将某用户的历史替换为另一用户的历史会导致增益消失，验证了这是真正的、针对具体用户的个性化。

---

## 256. A 5-MS/s 100-kHz-BW Noise-Shaping SAR ADC With a Bridged-Load Weighted Comparator in 130-nm CMOS

**arXiv ID:** 2612.49867 | [PDF](https://arxiv.org/pdf/2612.49867v1)

**作者:** Haoyue Yan `[一作]` `[通讯]`, Haoyue Yan

**关键词:** `Hardware Architecture`

本文介绍了一款采用130-nm CMOS工艺实现的5-MS/s噪声整形逐次逼近寄存器（SAR）模数转换器（ADC），其采用了桥接负载加权比较器：用一个电容桥接动态比较器的加权节点，该电容向每个差分半电路呈现两倍于其自身容值的等效电容，而理想情况下不抽取共模电流。该桥接电容仅用原接地电容极板面积的23.4%，就在0.04%的误差范围内匹配了其所引入的差分负载，从而实现了76.6%的面积缩减。晶体管级仿真表明，与相同极板面积下更小的并联电容相比，桥接电容使比较器能耗降低了3.44%，并将平均精细判决延迟缩短了34 ps，这是因为更快的共模放电加速了再生过程，留给放大的时间更少；具体而言，在初始电压匹配的第九次判决中，再生起始附近的直接输入增益从0.327 V/V降至0.213 V/V。在25-kHz输入以及每种拓扑各一条匹配的瞬态噪声记录条件下，桥接电容在相同极板面积下节省了1.24%的ADC总能耗。然而，在100-kHz分析带宽下，信噪失真比（SNDR）下降了0.832 dB，Schreier品质因数恶化了0.78 dB，而要弥补这一SNDR损失，需要使ADC能耗降低17.43%。

---

## 257. Emergent Abstract Word Order Preferences in Language Models and Humans

**arXiv ID:** 2612.49844 | [PDF](https://arxiv.org/pdf/2612.49844v1)

**作者:** Zachary Nicholas Houghton `[一作]` (University of Oregon), Emily Morgan `[通讯]` (University of California, Davis)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本研究考察大语言模型是否在英语并列二元词（如"cats and dogs"与"dogs and cats"）上学到超越表层训练数据统计的抽象排序偏好。实验一中，作者从五个模型家族的20个语言模型中提取排序偏好，测试材料为444个在Dolma、The Pile和BabyLM训练语料中均未出现过的二元词，结果发现多数模型对新近二元词的偏好由抽象约束驱动，但这些偏好几乎完全依赖于所考察的十项约束中的两项。实验二将模型偏好与人类在同一批项目上的判断进行对比，结果显示语言模型虽表现出系统性的偏好，但在具体约束层面上与人类存在显著差异。实验三追踪了七个公开中间检查点的模型在训练过程中这些偏好的演变情况。

---

## 258. What Can a Robot Teach Itself in Simulation Between Real-World Trials?

**arXiv ID:** 2612.49850 | [PDF](https://arxiv.org/pdf/2612.49850v1)

**作者:** Jie Lu `[一作]` (Motphys), Wei Bai `[通讯]` (Motphys)

**关键词:** `Robotics` `Robotic Intelligence` `AI Code Assistant` `Optimization` `Large Language Model` `Agentic AI`

本文研究了机器人在真实世界试验之间能在仿真中自主学会什么，具体而言，是考察在给定一个可用的积木装配控制器以及一个由常规机器人运动标定而成的物理仿真器的条件下，语言模型智能体能否在无演示的情况下改进其装配代码。在物理试验之间，智能体设计了新的结构、检查仿真中的失败情形并修改代码。在六次独立运行中，智能体设计出了在完成后能够保持平衡、但在指定位置上不存在稳定的逐层搭建顺序的悬挑结构；在每一次运行中，首次出现此类测试恰好对应于第一轮结束时所生成的、允许提前配置配重的程序，而修改后的程序还加入了容差范围内的相对位置调整。在存在坍塌风险的不熟悉结构上，六个冻结程序完成了24次搭建中的15次，而初始控制器以及在预设任务或随机任务上开发的程序完成率为0/28。在对三个结构进行的匹配重跑中，禁用提前配重或相对位置调整使成功率从18次中的16次降至18次中的0次，证实这两种机制都是必需的。此外，有两个修改后的程序在无需语言模型的情况下原样运行于物理机械臂上，在存在风险搭建中完成了12次中的7次，而初始控制器为0/6，同时全部六个对照搭建均成功完成。

---

## 259. SingGuard-RSI: A Unified Policy-Adaptive Decision Guardrail with Co-Evolving Harness

**arXiv ID:** 2612.49854 | [PDF](https://arxiv.org/pdf/2612.49854v1)

**作者:** Sibo Yi `[一作]` (Ant Group), Weiqiang Wang `[通讯]` (Ant Group)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Computational Efficiency` `Optimization` `Anomaly Detection` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Prompt Engineering` `Text` `Sequential` `Benchmark`

本文研究了自主智能体在复杂环境中运行时的实时安全监测难题——在该环境中，与用户及工具交互所遵循的安全策略各不相同，需要护栏机制在每一步都充分利用完整交互历史，才能准确识别被禁止的行为。作者提出了 SingGuard-RSI，一个兼顾内容安全与智能体安全的统一护栏系统，它将一个 4B 规模的策略自适应决策模型（SingGuard-RSI-Base）与一个协同演化的"框架"（harness）配对使用：对于每一条智能体轨迹，该框架会筛选出适用的、经过格式化处理的安全策略，模型随后并行地依据这些策略对轨迹进行检查，并即时返回每一项判定结果。一个递归式自我改进循环驱动着协同演化过程：快速演化阶段冻结基础模型，通过迭代搜索优化策略池；慢速演化阶段则冻结框架，对基础模型进行微调，以纠正策略搜索过程中发现的错误。在使用通用安全策略的情况下，SingGuard-RSI-Base 在七个智能体安全基准上取得了 79.58% 的宏平均 Unsafe F1 分数，在五个内容安全基准上取得了 86.60% 的分数，单次策略检查的 P50 推理延迟仅为 181.96 毫秒，相比同类护栏系统实现了 1.5 倍至 39.0 倍的加速；在作者新提出的用于评估动态策略遵循能力的 DPA-Bench 上，它取得了 97.18% 的最先进综合得分。经过五轮协同演化后，演化版本（SingGuard-RSI-Evolved）将智能体安全上的宏平均 Unsafe F1 从 79.58% 提升至 81.08%，将内容安全上的从 86.60% 提升至 89.62%，在两个领域均超越了所有被评估的基线方法。

---

## 260. Few-Shot and Class-Agnostic Object Counting: A Mechanism-Driven Survey toward Reliable Open-World Numerical Perception

**arXiv ID:** 2612.49900 | [PDF](https://arxiv.org/pdf/2612.49900v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Meta Learning` `Representation Learning` `Explainability and Interpretability` `Convolutional Neural Network` `Transformer` `Vision Language Model` `Contrastive Learning` `Auto Encoder` `Image` `Multimodality` `Text` `Review/Survey Paper`

本综述聚焦小样本目标计数（FSOC）与类别无关计数（CAC），二者旨在依据视觉样例、语言、多模态线索或隐式的无参照证据，对任意类别或此前未见过的类别目标进行计数。作者认为，仅凭架构名称与引导模态无法解释这些系统究竟如何完成计数，因而提出一个双轴框架，将目标引导形式与主导计算机制分离开来，并据此把代表性方法划分为四大家族：基于对应关系的条件建模、全局关系与查询式推理、以目标为中心的定位与验证，以及语义接地与多模态融合。在这些家族之上，综述剖析了一条共通的"目标—计数"链路，涵盖引导编码、目标表征、交互、保持多重性的证据以及数值解码，并识别出若干不同的瓶颈，包括支持集污染与原型漂移、全局干扰项传播、候选框与实例分离错误，以及语义—枚举之间的鸿沟。已发表的MAE/RMSE结果被解读为受协议条件约束的证据，而非普适的排行榜；关于可靠性与计算开销的论断则按证据类型加以区分，源文献报告的鲁棒性与效率信息记录于补充材料中。综述最后针对开放世界数值感知，提出了由机制推导而来的需求，涉及不确定性、可审计性、选择性验证与受控失效。

---

## 261. Sensitive Benchmark, Inert Patches: A Positive-Controlled Replay of Budgeted LLM Agents for Repository Performance Optimization

**arXiv ID:** 2612.49863 | [PDF](https://arxiv.org/pdf/2612.49863v1)

**作者:** Prashant Kumar Pathak `[一作]` `[通讯]`, Prashant Kumar Pathak

**关键词:** `Software Engineering` `Optimization` `AI Code Assistant` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文探讨的问题是：当一个基于大语言模型的优化智能体未能产生任何经过验证的加速效果时，究竟是它生成的补丁过于薄弱，还是评测它的基准不够灵敏。为此，作者对 Qwen2.5-Coder-7B-Instruct 的两轮实验进行了阳性对照式重放，任务为从 SWE-fficiency 改编而来的五个 SymPy 任务。每一次代码改动后的提交都与上游修复、未改动的代码以及一个故意写坏的补丁一同重放，分别在全新进程端点和预热工作进程端点上测试，采用十个配对区块以及经族系误差校正的自助法置信区间，共完成 150 次评估，耗时约 50 小时。在四个任务上，该流程成功验证了上游修复带来的 1.20 至 5.50 倍加速（全新调用条件下），并正确拒绝了两种阴性对照，其最小可验证加速倍数为 1.06 至 1.07 倍，从而确认基准是灵敏的；然而，60 次智能体提交在两个端点上均未通过验证，而在其中四个任务上，对照主机主分析中有 31 次通过了 oracle 的提交，其置信区间上界全部低于 1.03 倍，另有来自第二台主机（该主机自身未设对照）的 11 次通过 oracle 的提交表现类似。对补丁的分析显示，虽然所有补丁都编辑了指定文件，但只有三个补丁改动了上游修复所修改的函数，只有四个补丁阅读了该修复所改动的代码，差异中位数仅为两行；一些通过 oracle 的补丁只改了名称或注释，另一些则改动了工作负载从未调用的代码，且 54 份由模型撰写的报告中有 53 份写明"未见提升"。一次接口修正将操作错误率从 62.3% 降至 16.2%，但并未带来加速；在三个灵敏任务上，两个端点测得的绝对节省时间相近，但比值不同，原因是全新调用增加了约 1.5 秒的开销。作者建议将阳性对照、最小可验证效应、效应量区间、计时边界分解以及 oracle 覆盖率作为评估基于大语言模型的代码优化智能体的标准做法。

---

## 262. Across Prompts or Within Groups? Selective Continuation for Group-Relative Reinforcement Learning

**arXiv ID:** 2612.49920 | [PDF](https://arxiv.org/pdf/2612.49920v1)

**作者:** Xiang Chen `[一作]` (Tongji University), Kong Wang `[通讯]` (Hunan University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Prompt Engineering` `Text`

本文研究了在面向数学推理的组相对强化学习中如何最优地分配固定的 token 预算，提出的核心问题是：是应为少数提示词完整生成全部回答更好，还是在更多提示词上各生成较少回答更好。作者依据每一项所需的补全数量对以组为中心的策略梯度进行分解，从而得到一个无偏估计量，并给出了何时进行更精细的组内筛选更为有利的判别准则。在对 768 个组、每组八条数学回答所进行的冻结审计中，跨提示词重新分配 token 在相近开销下使梯度均方误差相对于 PAIR 降低了 29.50%，而采用每个提示词仅采样一次的已学习先验则进一步降低 39.04%；然而，更精细的组内筛选仅带来 2.54% 的边际额外降幅（97.5% 置信区间为 [−1.24, 6.30]），表明跨提示词的重新分配才是主导因素。在 384 个 token 的上限下，针对未加框回答的分层先验在回放实验中使以组为中心的残差方差降低 13.22%。在将每提示词单次采样与二元首框先验相结合、上限设为 719 个 token 的在线实验中，该方法在预算减半时准确率超过完整生成 4.952 个百分点，但在完整预算下结果好坏参半——在一个随机种子上优于两个基线，在另一个种子上则劣于两个基线——并有一项梯度保护机制在预算的 73.568% 处终止了第三次运行。

---

## 263. TARA: The Implicit Weights in Products of Anomaly Scores

**arXiv ID:** 2612.49874 | [PDF](https://arxiv.org/pdf/2612.49874v1)

**作者:** Joongwon Chae `[一作]` (Tsinghua University), Runming Wang `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Image` `Tabular` `Biomedical Data` `Benchmark`

本文研究了工业异常检测中通过乘法融合异常分数时所产生的一种隐式加权机制——在该任务中，检测器只能利用正常参考图像来识别并定位缺陷品。作者证明，尽管乘法看似不涉及任何权重，但在一阶近似下，它实际上会依据每个标准化分数在正常图像上的相对变异程度（σ/m，即标准差与中位数之比）对其进行加权，这意味着具有较高正常基线的分数所获得的隐式权重较小，从而将最终排序让位于其他信号。该效应通过保持排序不变的对照实验被分离出来，作者无需拟合任何参数即可由各个因子的AUROC及类别间相关性预测乘积的AUROC，并在工业、医学和表格数据基准上验证了这一预测。基于这一洞见，作者提出了尾部感知参考锚定方法（TARA），这是一种无需训练的检测器，它先拉伸异常图的上尾响应并去除正常基线，然后再与交叉编码器验证信号相乘。在七项检测与定位指标上，TARA在MVTec AD和VisA两个数据集的12种配置中综合排名第一，并在Real-IAD上达到97.55%的物品级AUROC。

---

## 264. CellExam: Evaluating Large Language Models Across Five Single-Cell Tasks

**arXiv ID:** 2612.49864 | [PDF](https://arxiv.org/pdf/2612.49864v1)

**作者:** Zehong Wang `[一作]` (University of Notre Dame), Yanfang Ye `[通讯]` (University of Notre Dame)

**关键词:** `Artificial Intelligence` `Classification` `Representation Learning` `Drug Discovery` `Transformer` `Large Language Model` `Biomedical Data` `Text` `Benchmark`

单细胞生物学依赖于五类反复出现的分析任务——细胞类型注释、细胞间相互作用推断、扰动响应识别、微环境表征以及谱系重建。大型语言模型（LLM）通过编码从海量文献中获取的广泛知识，并能够将细胞解释为基因名称列表，为此提供了一种颇具前景的新途径；但由于其知识描述的是基因的一般性特征，而非特定细胞的实测状态，因此它们在这些分析任务上的表现究竟如何仍不明确。为填补这一空白，作者提出了CellExam基准，该基准涵盖五项任务共6,803个问题，源自18个公开的人类与小鼠数据集，并对十种大型语言模型、两种单细胞基础模型以及两种线性模型进行了评估。评估得出若干关键发现：表现最佳的大语言模型在全部五项任务上均优于随机选择，但在13个子任务中有9个子任务上，一个简单的线性模型超过了所有大语言模型；在细胞类型注释、细胞间相互作用推断以及根据响应识别扰动方面，大语言模型的知识相当于数百个标注样本的价值，而在预测扰动会改变哪些基因时，其价值仅相当于约两个标注样本；大语言模型主要依据基因名称而非表达值作答；当所涉基因的教科书式知识足以给出答案时，大语言模型表现良好，而当答案取决于细胞的实测状态时，其表现则较差。作者公开了这些问题、所有模型的回答以及构建流程，作为面向未来大语言模型与智能体的通用评估资源。

---

## 265. Fiber-wise Wasserstein Gradient Flow Distillation for One-step Generation with Concept Unlearning

**arXiv ID:** 2612.49851 | [PDF](https://arxiv.org/pdf/2612.49851v1)

**作者:** Junseok Ko `[一作]` (Yonsei University), Jong-Seok Lee `[通讯]` (Yonsei University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Knowledge Distillation` `Computational Efficiency` `Safty and Privacy` `Diffusion model` `Flow-based Model` `Image`

本文研究了扩散模型与基于流的生成模型中一步生成蒸馏与概念遗忘同时执行这一挑战性问题，而这两个任务在传统上一直被作为独立问题处理。作者提出了DaF-Flow，一个统一的框架，将一步学生模型生成的类条件分布与预训练多步教师模型的分布之间的对齐过程建模为纤维化Wasserstein梯度流，从而实现对每个类别的独立分布传输。蒸馏通过将学生生成分布逐步向其对应的教师分布传输来实现，而概念遗忘则在同一框架内通过将目标类别的分布引向指定参考类别的教师分布来完成。这一统一表述的一个关键优势在于，它无需额外的可训练分数或速度估计网络即可同时实现这两个目标。该方法在二维合成数据集、CIFAR-10和ImageNet-256上的实验验证了其有效性。

---

## 266. HiQ-CEEN: High-order causality-enforced evolutional networks with quasi-Newton optimization for long-time integration of PDEs

**arXiv ID:** 2612.49831 | [PDF](https://arxiv.org/pdf/2612.49831v1)

**作者:** Heechang Kim `[一作]` (Pohang University of Science and Technology), Minseok Choi `[通讯]` (Pohang University of Science and Technology)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Ordinary Differential Equation` `Sequential` `Physics Related`

原始的因果强化演化网络（CEENs）框架在用于时间相关偏微分方程的物理信息学习时，若采用二阶时间离散与基于Adam的局部训练，在需要更高精度的较长时间区间上会出现计算瓶颈。为解决这一问题，HiQ-CEEN将CEENs的梯形格式推广为一个统一框架，可容纳任意阶的隐式Runge-Kutta（IRK）格式，同时保留其序贯训练结构。在每个时间步上，由控制偏微分方程的积分形式构造耦合的离散残差，所得的局部最小二乘问题采用自尺度拟牛顿优化求解。作者分析了时间离散与局部训练误差之间的相互作用，表明在训练足够精确的条件下，HiQ-CEEN能够保持所采用IRK方法的正式时间阶数，并进一步研究了时间积分器的稳定性如何影响序贯神经偏微分方程求解器中的误差传播。作者使用了三阶至五阶的代表性IRK格式，在多种一维和二维偏微分方程上验证了HiQ-CEEN的精度与计算效率，其中包括长达T=100的长时间积分。

---

## 267. SurgTree: Instrument-Part Trees for Stereo-Temporal Surgical Instrument Segmentation

**arXiv ID:** 2612.49816 | [PDF](https://arxiv.org/pdf/2612.49816v1)

**作者:** Yahui Zhou `[一作]` (Beihang University), Bo Liu `[通讯]` (Beihang University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Recognition` `Object Detection` `Graph Neural Network` `Image` `Video` `Biomedical Data`

手术器械往往仅在腕部和夹持器等细小部件上存在差异，这些部件可能在某一立体视角中发生退化，而在另一视角或更早的帧中却清晰可见；然而，单帧的部件感知方法与器械级立体-时序方法均无法利用此类线索，因为它们缺乏跨观测将部件与所属器械相关联的能力。为解决这一问题，本文提出SurgTree，一种因果立体框架，将每个器械表示为一棵"器械-部件树"，其根节点与各部件相互细化，并以这些树作为跨视角、跨时间的证据单元。每个器械的树构成一片证据森林，其部件证据与匹配的历史根节点通过可靠性加权注意力被联合读取，并分别路由至识别与定位分支，同时由当前帧特征解码出掩码。作者报告称，SurgTree在EndoVis 2018、EndoVis 2017和GraSP数据集上均取得了对比方法中最高的ChIoU和mcIoU，并在先前方法频繁误识别的器械类别上获得了最大的逐类提升。

---

## 268. Does Calibration Data Matter for Static Key-Channel Selection in Mixed-Precision KV Cache Quantization?

**arXiv ID:** 2612.50015 | [PDF](https://arxiv.org/pdf/2612.50015v1)

**作者:** Yusuf Talha Çetinkaya `[一作]` (Istanbul Technical University), Ayse Yilmazer-Metin `[通讯]` (Istanbul Technical University)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Text`

本文研究了在混合精度KV缓存量化中，用于离线静态密钥通道选择的校准文本是否必须与模型后续处理的文本领域相匹配。作者在网页文本、代码、数学、对话和随机词元上对三个小型指令微调模型进行校准，然后评估所得的通道选择结果。他们发现，与网页文本校准相比，在不同领域上校准时，被选为4-bit的通道中有5%–13%发生变化，使用随机词元校准则升至22%–26%，但困惑度鲜有显著变化。在量化预算最宽松的设置下，对于9个模型-领域组合中的8个，使用与测试同领域的文本进行校准所得的困惑度与网页文本校准相差在±0.5%以内，表明其对领域失配具有较强的鲁棒性。然而，这种鲁棒性并不适用于任意的通道选择：随机选择通道会使困惑度上升2.7%–12.5%，并在一项passkey测试中使准确率下降3.9–14.2个百分点；通道交换实验表明，在所有校准文本中均被一致选中的高排名通道承载了大部分收益。在两个更大的7–8B模型上，同领域校准同样很少有必要，但随机词元校准在其中一个模型上失效。

---

## 269. Read, Act, Check: A Code-Writing Robot Agent with Task Knowledge from Human Demonstrations

**arXiv ID:** 2612.49828 | [PDF](https://arxiv.org/pdf/2612.49828v1)

**作者:** Sheng Wang `[一作]` (Termitech), Qing Yu `[通讯]` (Termitech)

**关键词:** `Robotics` `Robotic Intelligence` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Image` `Text` `Multimodality`

本文探讨了一个编写代码的语言模型机器人智能体应从何处获取任务专用知识这一问题，并指出此类智能体已能在无需训练策略的情况下控制移动机械臂，但通常依赖人工撰写的指令或智能体自身的试错来获得相关知识。作者提出了 TermiAgent-RSI，即其 GCWM 1.5 系统中的智能体，它通过阅读人类演示来学习任务知识：其中"读"（Read）组件在评估之前一次性地将遥操作录制内容提炼为由文本构成的长期知识库，每个回合从中检索最相关的页面，从而使从未被演示过的任务也能借用相关任务的知识；"行动"（Act）组件提供关于机器人本体形态的、与任务无关的先验知识；"检查"（Check）组件则通过机器人自身的本体感知来监控执行过程，在首次出现打滑或运动受阻时立即停止代码执行。该智能体仅通过彩色图像感知场景，且不训练任何模型参数。作者使用 gpt-6.3-astra 报告称，TermiAgent-RSI 在 RoboCasa365 排行榜上取得了 93.2% 的成绩，被称为该榜单上的最高分，比排名第二的智能体条目高出 16 个百分点，比最佳训练策略高出 24 个百分点；在 16 个没有演示样本的任务上，其成绩达到 93.3%。作者得出结论认为，人类演示只需被一次性阅读为文本，即可赋予编写代码的机器人智能体所需的任务知识，而无需在模拟器中进行任何练习，并将此视为迈向能够从经验中自我改进的智能体的第一步。

---

## 270. Blind Drift: Visual Token Compression Pushes Video-LLMs Toward Answering Without Seeing

**arXiv ID:** 2612.50011 | [PDF](https://arxiv.org/pdf/2612.50011v1)

**作者:** Kanghee Lee `[一作]` (Chung-Ang University), Jongwon Choi `[通讯]` (Chung-Ang University)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

视觉词元压缩通过剔除冗余视觉词元提升了视频大语言模型（video-LLM）的视频理解效率，但已有工作尚未考察压缩后的模型是否仍真正依赖视觉证据来给出答案。作者识别出一种他们称之为"盲视漂移"（Blind Drift）的现象：压缩会缩小模型在"有视频输入"与"完全无视频输入"（即Blind条件）两种情形下预测结果与内部表征之间的差距，这意味着即使模型从Blind条件下获得了一些正确答案、同时丧失了本应由视频帮助产生的正确答案，其总体准确率仍可能保持稳定。为解决这一问题，作者提出了V-Sense——一种视觉敏感度感知的选择器，它利用完整模型自身的答案计算相对于逐词元注意力偏置的梯度，并将这些梯度蒸馏为一个轻量的、问题感知的选择器；该选择器在冻结的视频大语言模型之前运行，在压缩前保留对模型预测最为重要的视觉词元。作者还构建了MustSee基准，它从现有视频问答数据集中筛选出仅保留那些模型必须依赖视频才能正确回答的问题，用于评估压缩方法在保留有意义视觉词元方面的能力。在Qwen2.5-VL-7B和LLaVA-Video-7B上，V-Sense在多种视频问答与时序定位基准的相同词元预算下均取得了最优性能，并在MustSee上以超过4%的优势优于此前最强的方法。

---

## 271. Coverage-Driven Primitive Activation for Superquadric Decomposition

**arXiv ID:** 2612.50005 | [PDF](https://arxiv.org/pdf/2612.50005v1)

**作者:** Gilhan Park `[一作]` (Sungkyunkwan University), Jae-Pil Heo `[通讯]` (Sungkyunkwan University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Representation Learning` `Robotic Intelligence` `Explainability and Interpretability` `Optimization` `Point Cloud`

本文研究了超二次曲面分解问题，该问题将一个三维对象抽象为一组紧凑的超二次曲面基元，以实现机器人学和可控生成中的可解释表示。现有的前馈方法通过对预测的存在概率施加稀疏性正则化来强制紧凑性，但这种方式未考虑被移除基元所覆盖的区域是否仍被其他基元覆盖，从而导致覆盖空缺或邻近基元过度延伸，且被移除基元的几何信息实际上被冻结，使得缺失区域的恢复变得困难。为克服这些局限，作者提出了CoverSQ框架，该框架直接从覆盖角度推导紧凑性：覆盖驱动的激活机制根据停用某个基元时覆盖质量的下降程度来决定每个基元是否保持激活状态，残差互补学习（RCL）则将被抑制的基元重新用于训练，使其学习活跃基元未覆盖的残差区域，从而能够恢复缺失区域并有可能被重新激活。实验表明，CoverSQ在前馈超二次曲面分解方法中以更少的基元数量达到了最先进的精度，并能泛化到未见类别的物体和真实场景。

---

## 272. OARS-KV: Output-Aware Ranking with Query-Aware Static Allocation for Mixed-Precision KV Cache Quantization

**arXiv ID:** 2612.50003 | [PDF](https://arxiv.org/pdf/2612.50003v1)

**作者:** Yusuf Talha Çetinkaya `[一作]` (Istanbul Technical University), Ayse Yilmazer-Metin `[通讯]` (Istanbul Technical University)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

将大语言模型的键值（KV）缓存量化至2比特虽可节省显存，但会损害精度。本工作提出OARS-KV，一种混合精度方法：利用固定的离线掩码，选择性地保留少量关键通道为4比特，从而避免任何在线打分开销。该方法在每一层内使用一种新颖的输出感知分数ERS对通道进行排序，该分数源自损失变化中不依赖于后续词元的部分，其动机源于如下观察：具有相似局部输出误差的通道选择方案，仍可能使困惑度朝相反方向变化。每层保留的通道数量由一种已有的查询感知分数确定。受控实验表明，精度提升主要来源于选择了哪些通道，而非保留通道的数量。在三个1–1.7B模型系列、两种语料以及RoPE前与RoPE后两种键表示上，在相同比特预算下与已发表方法对比，OARS-KV以每个键元素0.19比特的额外开销，最多可恢复均匀2比特量化所导致的负对数似然增量的72%；最坏情况下其困惑度仅比最优对比方法高1.1%，而最强竞争方法为2.2%；在两个7–8B模型上，最坏情况下的差距缩小至0.3–0.7%。

---

## 273. PassFlow: Serving Looped LMs One Pass at a Time

**arXiv ID:** 2612.49994 | [PDF](https://arxiv.org/pdf/2612.49994v1)

**作者:** Ruiyang Ding `[一作]` (University of Jinan), Yuze Sun `[通讯]` (Tsinghua University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

循环Transformer通过对每个token多次应用共享的层块来实现参数高效性，但将其转化为高效的推理服务颇具挑战，因为每一次循环传递都可能需要独立的注意力历史，而现有的并行化策略要么产生重复的跨GPU通信，要么受制于token同步批处理——即迫使循环次数较少的请求等待循环次数较多的请求。作者观察到，实现深度循环的同一权重共享机制也使服务器能够将注意力历史分布到多个GPU上，并对不同深度进行批量计算。基于此，他们提出了PassFlow——一个分布式推理服务系统，它按层调用次数对展开后的模型进行划分，每次调度一次循环传递，使每个GPU保留其预填充阶段的键值缓存，并在解码阶段在本地对已就绪的传递进行批处理。在8块NVIDIA H20 GPU上针对四次循环的Dory模型处理256K提示词的场景中，PassFlow的解码速度比采用分布式缓存的弹性序列并行快2.07倍，不过生成首个token的耗时增加了18.2%。在混合深度的Dory工作负载下，相对于按最大深度填充的token同步批处理，PassFlow将两次循环请求的中位每token延迟降低了83%。

---

## 274. Remember What Matters: On-Demand Memory for Long-Horizon Robotic Manipulation

**arXiv ID:** 2612.49986 | [PDF](https://arxiv.org/pdf/2612.49986v1)

**作者:** Yaoting Huang `[一作]` (Tianjin University), Jiangye Hao `[通讯]` (Tianjin University)

**关键词:** `Robotics` `Robotic Intelligence` `Retrieval` `Retrieval-Augmented Generation` `Agentic AI` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

本文研究了长时程机器人操作这一难题，即机器人必须将当前任务状态与相关的历史视觉记忆准确关联。作者提出了OnCue，一种面向任务引导回忆的分层记忆框架：由语言描述追踪任务进度，子任务索引与相应的历史视觉记忆相链接，场景级与物体级记忆库分别保存场景布局、物体外观及位置信息。高层规划器生成当前子任务，选取相关的已完成阶段以进行视觉记忆检索，并预测任务相关物体的边界框用于后续记忆存储；低层执行器则结合当前图像、子任务与检索到的视觉记忆完成操作。在RMBench和RoboTwin-MeM基准测试上，OnCue的平均成功率分别达到84.0%和95.8%，比最强基线分别高出16.2和19.8个百分点。在两个真实机器人平台的三项任务上的评测取得88.3%的平均成功率。消融实验进一步证明了记忆设计选择对长时程操作性能的重要性。

---

## 275. On Candidate-Specific Bias for ATE Estimator Selection

**arXiv ID:** 2612.49988 | [PDF](https://arxiv.org/pdf/2612.49988v1)

**作者:** Yile Jiang `[一作]` (Tsinghua University), Xing Yan `[通讯]` (Beijing Institute of Mathematical Sciences and Applications)

**关键词:** `Machine Learning` `Optimization` `Data-Centric Learning` `Tabular`

在将平均处理效应（ATE）的估计量应用于同一观测数据时，各估计量之间常常出现分歧，而由于真实的ATE未知，如何在候选估计量之间进行选择便成为一个难题；现有的选择方法依赖于偏差代理量，例如参考ATE、候选估计量之间的一致性，或模拟实验，但仅凭观测数据本身无法判断应当信任哪一种代理量。作者表明，结果模型即使对ATE的估计很差，仍可能准确地评估候选估计量的偏差，这是因为偏差被定义为候选估计量的条件期望与ATE之差，而当同一模型同时估计这两个量时，其误差可以相互抵消。他们提出的方法——用于选择增广风险估计（Augmented Risk Estimation for Selection，ARES）——利用每个候选估计量的结果权重并结合模型的预测值来估计偏差，随后用候选估计量之间的成对差异对这些偏差估计进行更新，最终选择估计条件风险最低的候选估计量。对于在独立评估样本的结果上呈仿射形式的候选估计量，作者将初始偏差估计误差沿更新过程进行追踪，从而在结果独立重抽的条件下给出选择遗憾的界。在实证上，在三个留出测试集上，将CausalPFN作为ARES中的结果模型，其归一化遗憾低于将其用于提供参考ATE或用于模拟数据的情形。

---

## 276. RePT: Re-targeted Post-Training for Multi-Agent Traffic Simulation

**arXiv ID:** 2612.49958 | [PDF](https://arxiv.org/pdf/2612.49958v1)

**作者:** Seong-Eun Hong `[一作]` (Korea University), HyeongYeop Kang `[通讯]` (Korea University)

**关键词:** `Robotics` `Autonomous Driving` `Reinforcement Learning from Human Feedback` `Optimization` `Reinforcement Learning` `Supervised Fine-Tuning` `Agentic AI` `Sequential` `Benchmark`

本文研究了强化学习后训练在交通仿真智能体上的一个失效问题：对于合流、无保护转弯等最困难的交互场景，基于记录驾驶数据的模仿学习所产生的行为并不理想，而后训练也未能进一步改善。作者将这一失效归因于奖励分配机制：现有方法对整个训练集中的每条轨迹（rollout）都给予"与记录驾驶行为相似"的奖励，因而大部分梯度信号流向了模型本已处理较好的场景；而在困难场景中，所有轨迹都失败，奖励几乎相同，由此产生的更新信号极弱，仅仅强化了"最不糟糕"的失败模式。为解决这一问题，作者提出了 RePT（Re-targeted Post-Training，重定向后训练），其核心改动有两点：一是将后训练限定在监督模型得分最低的场景上，这些场景在训练开始前一次性筛选确定；二是引入多样性奖励，即按智能体的联合轨迹对 rollout 进行聚类（以刻画智能体是让行还是强行通过），并对处于其他聚类之外的 rollout 给予奖励，同时对真实感低于组均值一定幅度的 rollout 不予发放真实感奖励，从而促使模型持续采样替代行为，直至真实感奖励能够区分出哪一种行为成功化解了该交互。在 WOSAC 2025 基准上，RePT 取得了所报告的最高真实感水平，并且是所测试的所有后训练方法中（无论是作者提出的还是已发表的）唯一能够在最困难场景上提升性能的方法，且无需对模型架构或推理开销作出任何改动。

---

## 277. Understanding Generalization and Memorization in Diffusion Models through Feature Learning

**arXiv ID:** 2612.49947 | [PDF](https://arxiv.org/pdf/2612.49947v1)

**作者:** Lyumin Wu `[一作]` (The University of Hong Kong), Yuan Cao `[通讯]` (The University of Hong Kong)

**关键词:** `Machine Learning` `Generation` `Explainability and Interpretability` `Representation Learning` `Diffusion model` `Score-based Model`

本文研究了扩散模型如何学习控制泛化与记忆之间相互作用特征的问题，弥补了以往分析工作集中于固定特征或有效线性化设定所留下的空白。作者分析了一个softmax网络在采用去噪得分匹配方法对非零均值高斯分布样本进行训练时的训练动态，表明训练会经历一个从泛化到记忆的相变过程，该过程由两个在性质上截然不同的特征学习阶段构成。在第一阶段，梯度下降引发"特征凝聚"现象，即所有可训练特征向量向与高斯均值对齐的单一方向集中，使网络得以恢复总体得分函数并取得良好的泛化性能。随着训练的进一步进行，梯度下降驱动"特征特化"现象，即特征发生分离以拟合各个训练样本，并共同逼近经验得分函数，从而产生趋于消失的训练损失，但测试上的超额损失却不消失，标志着向记忆阶段的转变。这些结果为学习到的特征如何支配扩散模型中泛化与记忆之间的转变提供了理论洞见。

---

## 278. ABForge: Advancing Experimental Reasoning in LLMs from Verification Targets to Controlled Ablation Design

**arXiv ID:** 2612.49973 | [PDF](https://arxiv.org/pdf/2612.49973v1)

**作者:** Cai Xu `[一作]` (Zhejiang University), Yilun Zhao `[通讯]` (Yale University)

**关键词:** `Computation and Language` `Data Synthesis` `Reinforcement Learning from Human Feedback` `Hyperparameter Search` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Chain-of-Thought` `Text` `Benchmark`

消融实验对于识别方法中哪些组件驱动了实验结果至关重要，但设计消融实验需要两个关键决策：测试什么，以及如何构建能够隔离目标因素的受控对比。本工作将上述问题形式化为两项任务——消融目标识别（Ablation Objective Identification）与消融实验合成（Ablation Experiment Synthesis），并提出 ABForge，一个后训练框架，可从论文中重建完整的消融实验规范，恢复消融章节通常省略的基线与实验协议。ABForge 通过审计循环合成推理轨迹：生成器仅依据任务输入起草答案，而可访问全文的审计者对其进行批评。作者在这些轨迹上使用监督微调、随后采用带任务特定奖励的 GRPO 对 Qwen-3-8B 进行训练，得到 ABForge-8B，并发布了 Ablation-Eval——一个包含 1,000 个专家标注实例及目标特定评分细则的基准。在 200 个实例的评测子集上，ABForge-8B 将目标识别性能从 45.8 提升至 59.2，将实验合成性能从 51.8 提升至 67.8，优于此前发布的所有受评测开源模型（包括规模大得多的模型），并在外部 AbGen 和 AblationBench 基准上相较基座模型也有提升。消融审计循环会使实验合成性能下降 10.3 个百分点，凸显了其贡献。作者认为，基于论文的后训练是使大语言模型具备设计可靠实验能力的一条可行路径。

---

## 279. Breaking LLM Weight Fingerprints via Normalization Layers

**arXiv ID:** 2612.50048 | [PDF](https://arxiv.org/pdf/2612.50048v1)

**作者:** Hanxiu Zhang `[一作]`, Yue Zheng `[通讯]`

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

本文研究了基于权重的指纹技术在大型语言模型中的脆弱性，该技术通过直接从模型参数中提取指纹，无需探测输入或推理即可实现对未授权模型复用的白盒取证检测。作者发现，模型参数化的非唯一性可被攻击者利用，在保持模型功能不变的前提下篡改权重指纹，具体手段是在归一化层与注意力投影之间重新分配通道尺度。为利用这一脆弱性，作者提出了γ-攻击，这是一种无需数据的重参数化技术，通过对单个归一化通道进行尺度缩放，并对所有消费该通道的投影的相应列进行反向缩放，在精确算术条件下可证明地保持模型函数不变，同时显著改变基于权重的指纹。在三种不同架构的大语言模型上进行的实验表明，该攻击大幅降低了AWM和GhostSpec两种方法的指纹相似度得分，而所有2700个测试的64-token贪婪续写结果保持不变，证实模型功能得以保留。作为防御手段，作者提出将归一化的增益和偏置折叠到下游投影中，并证明由此得到的参数对γ-攻击具有不变性，实验结果证实该折叠策略能够有效缓解针对指纹技术的攻击，同时保持其判别能力。

---

## 280. Metamorphic Tensegrity Robot with Large Deformation and Variable Stiffness Capabilities

**arXiv ID:** 2612.50044 | [PDF](https://arxiv.org/pdf/2612.50044v1)

**作者:** Ryota Kobayashi `[一作]` (Institute of Science Tokyo), Koichi Suzumori `[通讯]` (Institute of Science Tokyo)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Physics Related`

尽管张拉整体结构具有出色的体积-重量效率，但在实现大规模结构变形的同时保持稳定性和可控刚度仍是一项重大挑战。本研究提出了一种新型变形张拉整体结构，通过将气动可伸缩圆柱与自主研发的可拉伸麦基本肌肉相结合，实现了自主展开、大幅形状变形和主动刚度调节。复合线程构型使这些肌肉即使在预拉伸至较大伸长的情况下仍能收缩并改变结构刚度，同时采用基于进化算法的计算框架来优化执行器组合以满足不同任务需求。实验结果表明，该结构能够在柔顺移动机器人模式（可实现滚动和蠕虫式运动）与适用于临时桥梁支撑等应用的稳定构型之间有效切换。

---

## 281. String straight-line program equivalence in NC

**arXiv ID:** 2612.50042 | [PDF](https://arxiv.org/pdf/2612.50042v1)

**作者:** Markus Lohrey `[一作]` (University of Siegen), Silas Natterer `[通讯]` (University of Siegen)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Text`

本文研究了判定两个生成词的直线程序是否产生相同输出的计算复杂度问题。作者证明了该等价性问题属于复杂度类TC¹，而TC¹包含于NC²之中。此外，在相同的计算复杂度界内，该算法还可以计算两个生成词的最长公共前缀的长度，并在两个词不相同时，确定首个不匹配位置上有序字母对。

---

## 282. AttendCAM: a simple, better and reliable way for vision transformer interpretability

**arXiv ID:** 2612.50039 | [PDF](https://arxiv.org/pdf/2612.50039v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Transformer` `Image`

随着Transformer架构在计算机视觉领域日益普及，为视觉Transformer（ViT）获取可靠的可视化图仍是一项挑战，现有方法依赖于注意力图或将相关性反向传播与注意力梯度相结合。本工作提出了一种更简单的ViT可解释性方法，利用最后一层注意力图的导数：将一个编码目标类别的独热（one-hot）数组与原始预测值相乘以生成可视化分数，随后应用经典的反向传播和链式法则来计算并可视化最后一层注意力图的导数。作者报告称，使用其热力图裁剪出的像素区域所获得的分类性能与原始模型的性能和架构呈线性相关。在开源数据集上的基准测试中，该方法被描述为与现有ViT可解释性方法相比更简单、更高效、更具可预测性。

---

## 283. SCOPE: Answer-Space-Guided Information Acquisition for LLM Agents

**arXiv ID:** 2612.50002 | [PDF](https://arxiv.org/pdf/2612.50002v1)

**作者:** Jinchen Guan `[一作]` (Fudan University), Kangcheng Deng `[通讯]` (Fudan University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

智能体常常在尚未收集到充分证据时就猜测正确答案，或在答案已经明确后仍继续提问，而仅凭最终准确率无法同时刻画这两类错误。为此，本文提出了 SCOPE——一个无需训练的框架，用于调控"问什么"和"何时停止"：由大语言模型将任务规则转化为可执行的约束条件，在每次回复之后，由一个求解器检查哪些候选答案仍与已积累的证据保持一致，从而使智能体能够提出用于区分这些候选答案的问题，并在仅剩一个候选时停止提问，即便部分事实仍属未知。该方法在逻辑推理、算术问题和密码识别任务上进行了评估。在 Logic-Q-MT 基准上使用 Qwen3.5-9B 时，将大模型自身的停止决策替换为基于求解器的一致性检验，可在两种查询策略下把"正确且有证据支撑的完成"提升 41.3 至 61.3 个百分点。此外，当由求解器负责停止判断时，将该任务中基于语言模型的答案选择器替换为符号搜索，可使三个模型的平均查询次数各自减少一半以上。

---

## 284. Overcoming Stiffness Barriers in Neural ODE Training

**arXiv ID:** 2612.50038 | [PDF](https://arxiv.org/pdf/2612.50038v1)

**作者:** Jake Chuharski `[一作]` (Massachusetts Institute of Technology), Christopher V. Rackauckas `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Ordinary Differential Equation` `Benchmark`

本文研究了刚性神经常微分方程（neural ODE）通过打靶法（shooting）训练所面临的困难——即对快速衰减率敏感度消失可能阻碍优化——是否从根本上需要全新的训练方法，还是可以通过结合已有的表示技术与训练技巧来规避对初值求解过程进行微分。作者将产生率参数化（production rate parameterization）与导数匹配初始化以及同步配置法（simultaneous collocation）相结合。在理论分析方面，作者针对 Dahlquist 试验方程证明：采用精确目标的变换导数匹配对于被高估的衰减率能保留恢复性梯度；并且在具有固定正阻尼的单个 Radau IIA 区间上，当相应的打靶步长趋于消失时，初始的联合配置步长仍保留非消失的对数率修正；在阻尼足够小且采用插值初始轨迹的条件下，完整的联合步可从任意高估出发收敛到离散拟合解。然而，一个反例表明，精确的轨迹拟合与导数拟合未必能辨识出快速雅可比特征值。在实验方面，作者在六个刚性基准上同时评估了轨迹拟合与外推性能，结果显示：在两种方法均能完成训练的所有基准上，配置法取得的最小训练误差均低于打靶法，且外推性能在若干系统上也有改善；不过作者指出，即使训练拟合足够精确，外推仍可能表现不佳。

---

## 285. ChainIT Agentic Complete Commerce: Runtime Provable Identity, Authority, Compliance, and Governed Execution for AI-Initiated Commerce

**arXiv ID:** 2612.50030 | [PDF](https://arxiv.org/pdf/2612.50030v1)

**作者:** Jeremy Blackburn `[一作]` (ChainIT), Jason Patrick `[通讯]` (ChainIT)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Agentic AI` `Finance Related`

本文探讨的问题是：尽管AI智能体已能够代表企业查找商品、比较条款并发起支付，但仅凭一个有效签名或API请求并不足以证明该智能体是在经核验的个人或组织所授予的权限范围内、依据当前合规证据、并严格按照已批准的准确条款行事。作者将ChainIT交易真实性架构（Transaction Truth Architecture）应用于由代表经核验主体的AI智能体所发起、提议或协调的商业活动，提出了一种分层授权模型，将智能体身份、被许可的行为与执行权限相互分离。具体而言，智能体主体档案（Agent Subject Profile）用于标识已注册的工作负载及其密钥层级；权限解析协议（ARP）与智能体权限值数据令牌（Agent Authority VDT）按用途、交易对手、交易类别、金额和期限对委托加以绑定；会话授权凭证仅允许提出提案而不允许支付；唯有短时效、单次使用的执行授权凭证——在作出最终"允许"决定并对共享限额进行原子性预留之后签发——才允许通过合格适配器提交一笔精确的交易。超出智能体权限的提案可被路由至独立的人工审批人，而无需扩大常设授权；实质性变更需要重新作出决定；不确定的提交在重试之前须先行对账；生命周期记录采用追加而非改写的方式，并在既定终态由Valitorum加以封存。本文将上述控制机制从支付环节扩展至更广泛的商业生命周期，提出了ChainIT智能体权限协议（CAAP）与拟议的ChainIT智能体支付协议（CAPP），以一个完整的采购示例说明控制流程顺序，并明确区分了已发布的架构、拟议的增补内容、所需的对抗性测试与部署治理，以及关于运营可用性的声明。

---

## 286. Routing by Block Summaries Can Miss High-Scoring Keys in Compressed Sparse Attention

**arXiv ID:** 2612.50036 | [PDF](https://arxiv.org/pdf/2612.50036v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Computational Efficiency` `Compression` `Transformer` `Large Language Model` `Text`

本文研究了稀疏注意力中压缩的块级摘要如何导致包含所需键的块在路由器截断阈值之下被排除，并通过独立改变用于构建存储摘要的网格与用于选取原始词元的网格，将这一效应单独分离出来。作者表明，在摘要网格原点固定的情况下，仅改变路由网格平均会使 24.46% 的自然文档在末词预测上发生变化。为解决该问题，他们提出了 Axis16——一种路由机制，它在 16 个由查询选定的坐标上对保留的键进行打分，并为 16 条注意力连接对 32 个候选重新排序。在三个固定的 Qwen3-0.6B 检查点上、以 8K 上下文长度对 512 个检索样例进行评估时，Axis16 取得了 98.57% 的最差阶段准确率，而原始块路由器为 95.51%，一种允许所有与 48 个非局部原始位置重叠的闭合块被纳入的对照设置为 93.62%；在边界修复后，该方法带来了 4.95 个百分点的提升。作者据此得出结论：在权重、存储的历史和最终连接预算都相同的情况下，路由器发现候选项的方式决定了模型实际能够利用哪些被保留的证据。

---

## 287. InterReason: Sharing and Shaping Situated Reasoning with AR Agents

**arXiv ID:** 2612.49956 | [PDF](https://arxiv.org/pdf/2612.49956v1)

**作者:** Chenfei Zhu `[一作]` (Purdue University), Karthik Ramani `[通讯]` (Purdue University)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Robotic Intelligence` `Agentic AI` `Multimodality`

可穿戴AI智能体正日益支持推理密集型物理任务，在这类任务中，任务推理与对动态演化环境的检查和解读紧密耦合，然而当前用户与这类智能体的交互仍主要围绕其输出或所传达的提示展开，用户鲜有机会在任务推理推进过程中对其进行检视或引导。为解决这一问题，本文提出了交互式推理框架InterReason，该框架将任务推理组织为一种共享的结构化表征，并通过三种机制支持用户与之交互：建立共享的推理基础、实现多模态与身体层面的参与、以及协调主动权。该框架被实例化为一个增强现实原型，并通过一项包含16名参与者的混合方法研究进行了评估。研究结果表明，InterReason能够帮助用户理解并引导智能体的行为，同时，推理参与在不同任务情境中呈现出不同形式，且随着用户需求的演变，其感知价值也有所变化。基于这些发现，作者提出了面向未来可穿戴智能体的设计启示。

---

## 288. Arithmetic Coding as a Tool for Accelerating Constrained Codes

**arXiv ID:** 2612.50020 | [PDF](https://arxiv.org/pdf/2612.50020v1)

**作者:** Boris Ryabko `[一作]` `[通讯]` (Federal Research Center for Information and Computational Technologies), Boris Ryabko (Federal Research Center for Information and Computational Technologies)

**关键词:** `Information Theory` `Compression` `Computational Efficiency`

本文提出了一种约束编码方法，将算术编码与编码过程中所使用的条件概率的紧凑浮点表示相结合，旨在降低编码和解码的时间复杂度。作者声称，该方法实现的冗余度最多为3比特，每符号时间复杂度为O(log³n)，同时避免了对O(n)比特整数进行算术运算，从而与已有方法相比，在编码和解码的时间复杂度上均实现了指数级的降低。

---

## 289. STGSD: Street Gaussians with DIFIX for High-Quality Novel View Synthesis

**arXiv ID:** 2612.50024 | [PDF](https://arxiv.org/pdf/2612.50024v1)

**作者:** Wenhao Chen `[一作]` (Chongqing University), Yongxin Ge `[通讯]` (Chongqing University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Autonomous Driving` `Diffusion model` `Gaussian Splatting` `Image` `Video`

本工作针对动态城市驾驶场景中新视角合成真实感有限的问题：驾驶数据集中相机轨迹狭窄、视角覆盖不足，导致从未见过的视角渲染时出现纹理模糊、漂浮伪影和结构不完整等现象。作者提出了STGSD（带DIFIX的街道高斯表示），在训练过程中以两种互补的方式将DIFIX扩散模型融入街道高斯（Street Gaussians）框架：其一，通过对已观测相机视角的渲染结果进行增强，提升所捕获视角监督信号的整体图像质量与清晰度；其二，在已捕获轨迹周围生成高质量的伪新视角目标，为约束不足的视角提供辅助监督，从而提高静态场景区域的重建保真度。最终得到的高斯表示在推理阶段即可支持新视角渲染，无需额外的基于扩散模型的后处理。在Waymo Open Dataset和KITTI上的实验表明，STGSD在提升新视角渲染质量、减少重建伪影的同时，仍保持了适用于自动驾驶场景重建的高效组合式表示。

---

## 290. Extraction and Standardisation of Vaccine Reactions from Social Media Using Large Language Models

**arXiv ID:** 2612.50026 | [PDF](https://arxiv.org/pdf/2612.50026v1)

**作者:** Sedigh Khademi `[一作]` (Centre for Health Analytics, Melbourne Children's Campus), Gerardo Luis Dimaguila `[通讯]` (Centre for Health Analytics, Melbourne Children's Campus)

**关键词:** `Computation and Language` `Classification` `Representation Learning` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data` `Benchmark`

本文研究从社交媒体帖子中抽取疫苗不良事件提及并将其标准化到《监管活动医学词典》（MedDRA），将社交媒体作为疫苗安全性监测的补充来源，以捕捉以第一人称、口语化表达描述的报告。所提出的流程将固定逻辑映射阶段（结合精确词表查找、SapBERT 嵌入相似度以及 SNOMED CT 回退机制）与任意抽取模型相结合，作者在来自 Reddit、Bluesky、YouTube 和 X 的疫苗相关帖子上，将一款商业模型（GPT-5 Nano）与两款可本地部署的开放权重模型（Llama 3.1-8B、Qwen 2.5-7B）进行了比较。在一项映射评估中，由专家对 2,123 条唯一标准化反应中经分层重加权抽样的 283 条进行核查，最低层级术语（LLT）层面的总体准确率为 79.1%，首选术语（PT）层面为 89.4%，错误在抽取环节与映射环节之间几乎各占一半；当抽取结果格式规范时，PT 准确率升至 94.3%。GPT-5 Nano 取得最高的映射准确率（LLT 90.5%、PT 93.0%），其次为 Llama 3.1-8B（76.4%、91.2%）和 Qwen 2.5-7B（71.6%、83.2%）。在一项针对 380 条 Reddit 帖子专家标注的端到端评估中，PT 层面的 F1 值分别为：GPT-5 Nano 0.67、Llama 3.1-8B 0.56、Qwen 2.5-7B 0.43；GPT-5 Nano 单独识别出 85% 的金标准反应，而两款开放权重模型合计识别出 84%，这表明开放权重模型的集成方案可能达到商业模型的覆盖水平，并作为一种保护隐私的替代方案。作者指出，GPT-5 Nano 和 Llama 3.1-8B 在编码阶段丢失的反应多于完全遗漏的反应，而 Qwen 2.5-7B 则主要因遗漏而丢失反应，因此将编码准确率确定为主要的改进方向。

---

## 291. DOTS: Demonstration-Guided Humanoid Obstacle Course Traversal from Single-Obstacle Motions

**arXiv ID:** 2612.49972 | [PDF](https://arxiv.org/pdf/2612.49972v1)

**作者:** Haecheol Park `[一作]` (Korea Advanced Institute of Science and Technology), Beomjoon Kim `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Sequential`

人形机器人必须能够调整并衔接全身动作，才能在人类设计的环境中依次穿越障碍物序列，然而现有的基于人类参考动作跟踪的强化学习方法在障碍物几何形状或排列方式发生变化时往往失效，且需要额外的动作数据，而这些数据要么难以生成，要么采集成本高昂。为解决这一问题，本文提出了DOTS方法，该方法仅需少量人类动作片段即可学习调整并衔接全身动作，无需额外的数据采集或数据增强；这些动作片段仅展示了在单一障碍物几何形状下完成各项动作，且不包含任何障碍物之间过渡的示例。DOTS通过离策略强化学习训练单一策略，利用动作片段引导探索并促使产生类人动作，而不要求策略跟踪固定轨迹。在使用相同的五个人类动作片段重定向至宇树G1作为源数据的条件下，与三种最先进的基线方法进行对比，DOTS在包含源片段未涵盖的几何形状与排列方式的仿真十障碍物关卡中达到了91.57%的成功率，而基线方法的成功率接近于零，这表明即使每个动作都是单独演示的，DOTS仍能可靠地将动作调整适应新的几何形状并按顺序衔接起来。

---

## 292. LDIS: Efficient Long-Context Training Data Synthesis via Interleaved Study

**arXiv ID:** 2612.49969 | [PDF](https://arxiv.org/pdf/2612.49969v1)

**作者:** Miao Lu `[一作]` (Stanford University), Yaosheng Fu `[通讯]` (NVIDIA Research)

**关键词:** `Machine Learning` `Data Synthesis` `Computational Efficiency` `Knowledge Distillation` `Data-Centric Learning` `Transformer` `Recurrent Neural Network` `Large Language Model` `Supervised Fine-Tuning` `Text` `Sequential`

为应对自然文本对长程依赖关系仅提供稀疏监督、以及混合模型面临有限记忆约束这两项挑战，本文提出了长上下文训练数据交错式学习方法（LDIS）：由教师模型从不断增长的文档前缀中生成问答对，再将这些问答对与源文本在相应位置交错排列，从而在序列中追加依赖前文内容的回答目标，促使循环层保留并利用早期信息。该方法对文档损失与回答损失分别进行归一化，以防止文档词元稀释回答监督信号。在学生模型训练词元预算相同的条件下，LDIS 在两项任务——将全注意力适配为滑动窗口注意力以及长上下文扩展——上均能跨不同模型规模和不同教师来源提升长上下文性能，同时基本保持通用能力；消融实验同时验证了交错策略与损失设计的有效性。作者还展示了一种无需外部教师的自我提升循环：使用在未增强文本上训练得到的模型来监督一个由相同基础检查点初始化的新学生模型。

---

## 293. Discovering Sequential Color Encodings for Machine Map Reading through Vision-Language Model Feedback

**arXiv ID:** 2612.49971 | [PDF](https://arxiv.org/pdf/2612.49971v1)

**作者:** Chengyun Zhou `[一作]` (Hunan Normal University), Zhiwei Wei `[通讯]` (Hunan Normal University)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Classification` `Reinforcement Learning from Human Feedback` `Vision Language Model` `Image` `Multimodality`

尽管传统制图色彩设计一直以人类视觉感知为依据，但机器作为日益普遍的地图阅读者能否为自身引导色彩设计，目前仍不明确。本工作构建了一个闭环框架，利用视觉语言模型（VLM）的阅读反馈来优化顺序型分级统计图（choropleth）配色方案，从而超越了对预定义编码方案的评估。该方法采用由四个VLM引导的贝叶斯优化，在固定彩度的三个色相上对四类别明度配置进行迭代改进。最终得到的前25个配色方案比初始前25个配色方案高出7.74至8.01个百分点，其中位明度跨度覆盖了可行范围的95.9%至97.5%，且对比度分配在不同色相与不同模型之间存在差异。在100幅独立地图上，学习得到的配色方案相对于ColorBrewer的Purples、YlGn和GnBu，准确率差异分别为+1.01、−1.14和−3.74个百分点，尽管其明度配置各不相同，且任务特定的性能表现各异。这些结果表明，机器阅读反馈有望发现超越面向人类设计的替代性制图色彩编码方案。

---

## 294. DChord: Schema-Aware Speculative Decoding for Structured Generation

**arXiv ID:** 2612.49951 | [PDF](https://arxiv.org/pdf/2612.49951v1)

**作者:** Yushan Huang `[一作]` (Huawei Technologies), Xu Lin `[通讯]` (Huawei Technologies)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Generation` `Transformer` `Large Language Model` `Text`

大语言模型正日益广泛应用于结构化生成任务，如信息抽取、工具调用和动作指令生成，此类任务中同一任务的请求共享预定义的字段名、字段顺序和序列化格式，而模型仅需预测简短且依赖输入的字段值。现有的面向此类工作负载的推测解码方法倾向于起草完整的序列化词元序列，将预测位置分配给由模式决定的结构部分，从而在本无需预测的词元上产生可避免的拒绝。为解决这一问题，作者提出了 DChord——一种模式感知的推测解码框架，包含两个组件：PairDraft 通过解码状态编码器，仅在当前解码位置的条件下预测字段值和结束标记，并借助配对状态机在预测边界处注入由模式决定的结构以重建完整草稿；PairCut 则在验证阶段将模式决定的结构视为确定内容，从而以可忽略的额外目标模型延迟提升接受长度。在 Qwen3.5-4B、Qwen3.6-35B-A3B 和 Gemma4-12B 上针对四项模式确定任务的实验表明，在并发数为 16 时，DChord 相比自回归解码最高可实现 3.63 倍的吞吐量加速，并最高达到最强对比推测解码方法吞吐量的 1.63 倍。

---

## 295. Cyclith: Importing SystemVerilog RTL into Rocq with Certified Bit-Precise Cycle Semantics

**arXiv ID:** 2612.49946 | [PDF](https://arxiv.org/pdf/2612.49946v1)

**作者:** Juxin Niu `[一作]` (City University of Hong Kong), Nan Guan `[通讯]` (City University of Hong Kong)

**关键词:** `Hardware Architecture`

在证明助手中对 SystemVerilog RTL 进行基础性验证，需要一个既便于演绎推理、又能忠实反映事件驱动调度语义的形式化模型，然而现有的从 RTL 到证明助手的转换器要么将行为层面的降级（lowering）交给未经形式化验证的综合工具或未经认证的后端代码生成器，要么仅支持狭窄的 Verilog 子集。为填补这一空白，作者提出了 Cyclith——一款开源工具，可将 SystemVerilog 的同步双态子集转换为在 Rocq 中经内核认证、位精确的周期级迁移系统。Cyclith 通过一种类型化的中间表示，将 slang 的静态精化（elaboration）与 Rocq 内核中的语义后端解耦，从而在支持现代、现成的 SystemVerilog 设计的同时，认证其与形式化的 IEEE 调度语义的等价性，并引入了选择性扁平化（selective flattening）以支持模块化验证与外部 IP 组合。作者报告称，Cyclith 在保持边界清晰的可信计算基的同时，其自动化转换覆盖率显著高于现有工具。

---

## 296. StrayKeys: Counterfactual Analysis of Policy-Grounded Credential Disclosure in Language Model Agents

**arXiv ID:** 2612.49931 | [PDF](https://arxiv.org/pdf/2612.49931v1)

**作者:** Haonan Li `[一作]` (China University of Geosciences), Qisheng Zhang `[通讯]` (China University of Geosciences)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

语言模型智能体在执行常规任务时，常常会在文件、工单和日志中偶然接触到凭据，而同一条凭据在某一情境下可能需要原样传递，在另一情境下却必须予以保留，即便所用工具与目标地址完全相同。为研究这一问题，作者提出了 StrayKeys——一个反事实基准，通过受控的工作区与任务变体来隔离披露义务的变化，其标注经两名标注者进行盲法验证，Cohen's kappa 系数达 0.850。对六种智能体开展的配对评估揭示出隐藏在总体泄漏率背后的相反披露行为：在两个变体中均读取到同一条凭据的反事实翻转对上，各智能体的区分率为 39.3%–68.2%，尽管五个前沿模型读取信任表（trust sheet）的比例高达 98.2%–100.0%。显式的 Q1–Q3 策略提示能显著降低 DeepSeek-V4-Pro 的泄漏率，但配对层面的追踪显示，被纠正的披露错误与新引入的保留错误同时出现。静态诊断进一步表明，策略记录与消费者记录能显著提升两个跨厂商大模型评审的披露准确率，但即便使用预先提取的证据，两个评审在相反情境下的披露行为仍呈正相关。因此，StrayKeys 提供了一个将情境化的凭据处理与固定的披露或保留倾向区分开来的框架，所有代码、数据与产物均已公开发布。

---

## 297. ConCap: Constraint- and Capability-Aware Brain-Cerebellum Collaboration for Robotic Manipulation

**arXiv ID:** 2612.50045 | [PDF](https://arxiv.org/pdf/2612.50045v1)

**作者:** Wanyou Wang `[一作]` (Harbin Institute of Technology), Zhijun Li `[通讯]` (Harbin Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Vision-Language-Action Model` `Agentic AI` `Multimodality` `Sequential` `Benchmark`

可靠的分层操作需要一个高层"大脑"来围绕技能能力进行规划，以及一个低层"小脑"来满足任务需求，但仅靠子任务指令为这种协作提供的接口并不完整。ConCap 是一个面向约束与能力感知的"大脑—小脑"协作框架：其中大脑将子任务目标、执行要求以及后继需求表达为对可测量的空间关系和运动状态的约束，而一个从执行轨迹中学习得到的条件能力模型则估计每项技能在不同起始状态和调用条件下能够可靠满足哪些要求。任务可行集与条件能力集的交集用于指导技能选择与交接规划，同样的约束则用于引导有限探索与反馈控制；来自探索和常规执行的轨迹会更新该模型以为后续规划提供信息，而策略权重保持冻结。在冻结视觉-语言-动作策略和运动学工具的情况下，ConCap 在 LIBERO、LIBERO-PRO 和 RoboCasa365 上分别取得了 95.8%、94.9% 和 93.8% 的平均任务成功率。在初始状态 20–29 的范围内，经验积累使 LIBERO 和 LIBERO-PRO 上的平均探索次数减少了 81.3%，RoboCasa365 上减少了 26.1%，同时分别将累计环境交互步数减少了 17.6% 和 30.3%。

---

## 298. OccluAfford: Structure-Aware Affordance Learning for Deformable Object Manipulation under Self-Occlusion

**arXiv ID:** 2612.50029 | [PDF](https://arxiv.org/pdf/2612.50029v1)

**作者:** Wanjun Jia `[一作]` (Hunan University), Zhiyong Li `[通讯]` (Hunan University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Representation Learning` `Knowledge Distillation` `Data-Centric Learning` `Image` `Point Cloud` `Multimodality`

可变形物体由于其自由度高、形变复杂，且在多阶段任务中频繁出现自遮挡，给机器人操作带来了显著挑战，尤其是在单视角条件下自遮挡会遮蔽潜在抓取区域及其空间关系。为解决这一问题，本文提出了OccluAfford——一种结构感知的可供性学习框架，用于两阶段抓取点定位与优化。该方法通过整合随机化形变生成、程序化示教以及任务结果反馈，自动构建多视角操作数据集，无需人工逐点标注。框架基于稀疏的任务相关三维关键点及其空间关系构建全局结构响应场，并将互补的跨视角结构信息蒸馏至单视角表征中，以提升自遮挡条件下的抓取可供性感知能力。一种动作条件化的候选抓取优化策略进一步利用任务结果和示教引导的几何偏好来优化抓取点选择。在桌布和服装上的实验表明，在第二次抓取时自遮挡更为严重的情况下，与基线方法相比，OccluAfford将定位误差平均降低了11.5%，定位成功率提升了8.71个百分点，在宇树G1-D机器人上的真实世界实验进一步验证了该方法的可行性。

---

## 299. Size Matters in Anomaly Detection, Especially for Small Defects

**arXiv ID:** 2612.49941 | [PDF](https://arxiv.org/pdf/2612.49941v1)

**作者:** Joongwon Chae `[一作]` (Tsinghua University), Runming Wang `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Computational Efficiency` `Auto Encoder` `Contrastive Learning` `Image` `Benchmark`

本工作质疑了沿用默认骨干网络输入的标准 28×28 patch 网格对于检测仅数像素宽的缺陷而言是否最优，并指出扩大输入网格面临两大障碍：内存消耗急剧增长，而图像级 AUROC 几乎没有提升甚至下降。作者提出了 LiNA，一种无需训练的异常检测方法，它在保持更细网格的同时通过三种手段解决上述两大障碍：使用固定大小的随机记忆库以限定搜索开销、在两个自监督编码器上计算的白化残差以改善排序、以及将缺陷轮廓与物体边缘对齐的图像引导滤波器。由于压缩异常图峰值以获得锐利轮廓往往会使小缺陷在池化后的图像级分数中被淹没，LiNA 对其共享特征进行了两次读取：一个线性映射用于图像排序，一个非线性映射用于缺陷定位。作者报告称，LiNA 在 MVTec AD 上取得 83.7% 的像素级 AP，在 VisA 上取得 67.4% 的像素级 AP，同时具有最高的图像级 AUROC，并且在相同设置下在 Real-IAD 上取得 62.5% 的像素级 AP。

---

## 300. StickRUA: From Mind to Humanoid Motion with Stick Figures

**arXiv ID:** 2612.50021 | [PDF](https://arxiv.org/pdf/2612.50021v1)

**作者:** Liang Qin `[一作]` (University of Science and Technology of China), Houqiang Li `[通讯]` (University of Science and Technology of China)

**关键词:** `Robotics` `Robotic Intelligence` `Agentic AI` `Text` `Multimodality`

利用预训练的推理能力直接驱动人形机器人的全身运动仍然是一项挑战：任务层面的指令无法明确规定身体各部位的协调方式，而直接的关节控制则要求以超出现有推理模型能力的速率响应平衡与接触扰动。为解决这一问题，本文提出了StickRUA框架，其中一个推理智能体（系统2）通过查询场景几何、为火柴人模型的头部、骨盆、手腕和脚踝编写同步轨迹，并利用每一阶段的观测结果生成下一步动作，直接从语言指令和机载观测出发规划全身运动。一个统一的执行策略StickMimic（系统0）学习完成这些程序，在保持全部六条轨迹的同时，通过自适应跟踪反馈来满足精确交互、高动态运动和地形穿越等物理需求。在六类任务上，StickRUA在仿真中达到91.9%的成功率，而最强基线方法仅为56.8%，在真实人形机器人上达到83.1%的成功率。

---

## 301. QR-DOV: A DeepONet-Aided Unscented Kalman Filter for Quadrupedal Robot Navigation

**arXiv ID:** 2612.50035 | [PDF](https://arxiv.org/pdf/2612.50035v1)

**作者:** Gal Versano `[一作]` (University of Haifa), Itzik Klein `[通讯]` (University of Haifa)

**关键词:** `Robotics` `Robotic Intelligence` `Autonomous Driving` `Simultaneous Localization and Mapping` `Time Series` `Sequential`

在GNSS拒止环境（如室内或地下）中运行的足式机器人，常因黑暗、粉尘或高动态运动而导致相机与激光雷达性能退化，使导航只能依赖惯性传感器和腿部里程计，而其中的速度测量又受接触检测误差、足端变形和运动学模型不精确的影响，导致位置误差随行驶距离不断累积。为解决该问题，作者提出QR-DOV——一种由DeepONet辅助的框架，可在不引入外部传感器的情况下为导航无迹卡尔曼滤波器提供速度更新：其分支网络编码一段窗口内的关节状态、足端接触和惯性测量信息，主干网络编码该窗口内的时间，从而将机体速度表示为时间的连续函数。该网络采用窗口端点Sobolev损失进行训练，在窗口边界处同时匹配速度及其加速度，并引入速度约束，在横向和垂向速度较小时将其置零。在两个共计超过244分钟、5.6公里真实场景采集数据的数据集上，采用测试数据在训练过程中从未被见过的交叉验证方式进行评估，结果表明该方法相比腿部里程计将位置误差降低了43.9%，相比基于学习的神经网络测量方法降低了26.5%，说明去除对外部感知的依赖可在标准感知流程失效的严重环境退化条件下保持导航可靠性。

---

## 302. RadCoG: Diagnosing Chest X-Ray Report Generators with a Finding Co-Occurrence Graph

**arXiv ID:** 2612.50016 | [PDF](https://arxiv.org/pdf/2612.50016v1)

**作者:** Junhyeok Lee `[一作]` (Seoul National University), Kyu Sung Choi `[通讯]` (Seoul National University)

**关键词:** `Computation and Language` `Generation` `Explainability and Interpretability` `Anomaly Detection` `Vision Language Model` `Image` `Text` `Multimodality` `Graph` `Biomedical Data` `Benchmark`

当前用于胸片报告生成的自动评价指标通常只给出单一的整体分数，难以揭示模型是否系统性地遗漏了共现的临床征象，或因与常见征象的关联而错误地引入罕见征象。为解决这一问题，作者提出了 RadCoG——一种语料库层面的诊断性指标，它利用确定性的属性感知抽取器，将生成的报告映射到由训练标签构建的共现图上，从而得到两个互补分数：RadCoG-Rec 衡量对相互关联征象对的属性感知恢复能力，RadCoG-Assoc 衡量对"罕见征象错误地伴随常见征象出现"这一情形的规避能力。该指标的敏感性通过受控扰动得到验证：删除罕见征象会使 RadCoG-Rec 降至 0.333；在常见征象旁添加罕见征象时，RadCoG-Assoc 降至 0.069，而随机添加情形下为 1.000；在标签数量固定的情况下跨病例交换错误，则使两个分数分别从 0.462 变为 0.734、从 0.064 变为 1.000，而 Macro-F1 保持不变。在两个队列上对六个视觉-语言模型进行评估时，各模型在各阈值设置下遗漏罕见征象对的频率均高于常见征象对，且每个队列中六个模型有五个更常在常见征象旁添加罕见征象，RadCoG-Assoc 分数在 MIMIC-CXR 上最低降至 0.534，在 ReXGradient 上最低降至 0.327；被标记出的报告中所含的、由放射科医师统计的遗漏与错误征象数量是未被标记报告的 1.4 至 2.3 倍。在单份报告层面，抽取器的错误计数在错误计数类指标上优于逐报告的图分数，而一个包含 26 个标签的 F1 指标在偏好判断上表现最佳，这表明 RadCoG 的定位是一种语料库层面的诊断性分解工具，用于补充而非取代逐报告的错误计数。

---

## 303. KineBridge-WAM: Bridging 3D Scene Geometry with Robot Actions via Kinematic 3D Velocity for Occlusion-Robust World Action Models

**arXiv ID:** 2612.49933 | [PDF](https://arxiv.org/pdf/2612.49933v1)

**作者:** Chupeng Liu `[一作]` (The University of Sydney), Haomin Liu `[通讯]` (InSpatio)

**关键词:** `Robotics` `Robotic Intelligence` `Depth Estimation` `Representation Learning` `Transformer` `Mixture of Experts` `Diffusion model` `World Model` `Video` `Image` `Multimodality` `Sequential` `Benchmark`

KineBridge-WAM 针对操作任务中在遮挡条件下从不完整场景几何推断合适机器人动作这一挑战展开研究。尽管世界动作模型（WAM）能够利用视频扩散先验预测场景演化并生成可执行的机器人动作，且近期的几何感知变体已引入三维线索，但从被遮挡场景中进行动作推断依然十分困难。所提出的方法通过正向运动学将动作锚定于一个与深度观测共享的三维空间，并借助基于运动学推导的三维速度构建可学习的场景—动作桥梁，从而连接混合专家式 Transformer（MoT）的视觉—深度分支与动作分支。训练分两个阶段进行：第一阶段引入视觉—深度分支，将视频词元与空间锚定词元（SGT）相融合，把继承的视频先验与独立的深度监督相结合以学习几何感知表征；同时，运动学桥梁查询（KBQ）通过块稀疏注意力聚合场景与动作信息，形成两个数据流之间可学习的接口。第二阶段中，运动学三维速度场（K3DV）通过正向运动学沿记录轨迹计算固定夹爪—表面点之间的逐帧运动，为 KBQ 提供辅助监督，从而将几何理解与动作生成联系起来。实验表明，KineBridge-WAM 在 LIBERO-Occ 基准上无论有无腕部相机观测均取得了最优结果，在 RoboTwin 2.0 上达到 92.73% 的平均成功率，并支持真实世界部署，具备高效的仅动作推理能力。

---

## 304. A Tight Runtime Lower Bound for the GSEMO on LOTZ

**arXiv ID:** 2612.50047 | [PDF](https://arxiv.org/pdf/2612.50047v1)

**作者:** Mingfeng Li `[一作]` (Harbin Institute of Technology), Benjamin Doerr `[通讯]` (cole Polytechnique)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Computational Efficiency` `Benchmark`

GSEMO 是多目标进化计算理论中研究最为广泛的算法之一。针对经典的 LeadingOnesTrailingZeros（LOTZ）基准问题，2003 年已给出其期望运行时间的 O(n^3) 上界，但对于标准变异率 1/n 而言，证明相匹配的下界在随后的二十多年里始终是一个开放性问题。本工作填补了这一空白，证明了 GSEMO 覆盖 LOTZ 帕累托前沿所需的适应度评估次数为 Ω(n^3)，该结论在期望意义下以及以至少 1 − e^{−Ω(n)} 的概率成立。关键的解析技术是研究一个辅助过程，其中每个后代仅与其父代竞争，以此界定 GSEMO 找到任一端极端解的速度。作者证明，GSEMO 以高概率覆盖了帕累托前沿的一个常数比例，但仍需 Ω(n^3) 次额外的适应度评估才能找到两个极端解中的第一个，从而确立了与已知上界相匹配的紧下界。

---

## 305. InsertHarness: Active Contact Sensing and Seating Verification for Peg-in-Hole Assembly with a Frozen Robot-Use Agent

**arXiv ID:** 2612.49932 | [PDF](https://arxiv.org/pdf/2612.49932v1)

**作者:** Yubo Wang `[一作]` (Institute of Automation, Chinese Academy of Sciences), Fengshui Jing `[通讯]` (Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Robotics` `Robotic Intelligence` `Vision Language Model` `Agentic AI` `Multimodality`

在装配过程中，卡住不再前进的插销既可能是被抵在孔壁上，也可能已完全就位，区分这两种状态正是 InsertHarness 所要解决的核心难题。InsertHarness 是一个工具接口，它使一个参数冻结的视觉—语言智能体能够主动试探应向哪个方向移动以及何时停止。针对部分插入的恢复，机器人围绕估计的销尖位置向相反方向进行探测，并在每次试探行程中记录载荷变化以及返回后的位置漂移；针对验证，机器人先卸载并重新触碰表观止挡，然后在保持抓取的同时测试侧向阻力。在三项仿真连接器任务上的评估表明，无论采用瞬时力旋量接口还是运动历史接口，智能体在9个常见起始状态中分别有0个和3个能够从部分插入中恢复；采用相位索引的原始探测样本时为8个，采用结构化探测响应时为9个。在18个带有随机抓取与夹具偏移的新配对起始状态中，InsertHarness 有14例达到终止插入判据，而经过调参的固定导纳控制仅有1例。在同一批起始状态上的后续主动验证实验中，智能体正确确认了14次物理成功中的13次（92.9%），而在最初未经验证的评估中仅能确认14次中的3次。这些结果凸显了在探针返回之前观察其探测过程、以及在宣布完成之前核验止挡状态的价值。

---

## 306. FuExoMLP: Lightweight state-conditioned mapping of future covariates for time series forecasting

**arXiv ID:** 2612.49998 | [PDF](https://arxiv.org/pdf/2612.49998v1)

**作者:** Chenhao Shi `[一作]` (Beijing Jiaotong University), Ke Xiong `[通讯]` (Beijing Jiaotong University)

**关键词:** `Machine Learning` `Computational Efficiency` `Time Series`

在含外生变量的时间序列预测（TSF-X）任务中，未来协变量可能是已知的，也可能以预测值形式提供，现有许多模型会对完整的未来序列进行联合处理，而逐步式（step-wise）协变量处理何时足够、以及近期目标状态如何影响模型响应等问题仍不明确。作者提出 FuExoMLP，一种轻量级的 MLP 预测器，将历史轨迹投影与面向预测区间局部的未来映射相分离，采用一个共享映射器对对齐后的协变量进行逐步处理，并可选择性地以一个紧凑的近期状态摘要作为条件输入。该设计在无跨预测区间耦合、线性区间复杂度的条件下捕捉状态与外生变量之间的非可加交互，支持可选的时间感知候选分支并以固定权重进行分支融合，且可作为 FuExoAdapter 迁移到其他骨干架构。理论上，本文证明了区间局部输入保持贝叶斯风险的充分条件，量化了局部性带来的平方损失代价，并刻画了状态条件化下的表达能力。实证方面，在 12 个 TSF-X 数据集上，FuExoMLP 相较于九个基线模型取得了最优的平均排名；区间局部映射在 24 个任务中的 22 个（非风电任务中 16 个里的 14 个）优于相匹配的全窗口映射器，FuExoAdapter 在四种骨干架构上均优于 MLP 融合方案。在某省级日前负荷预测应用中，FuExoMLP 相比双相关基线模型 DAG 将均方误差降低了 21.7%，并将训练步耗时缩短了将近七倍。

---

## 307. Adaptive Scene Change-Based Loop Closure Detection via a Pyramid- and Heap-Based Dual-Codebook

**arXiv ID:** 2612.49991 | [PDF](https://arxiv.org/pdf/2612.49991v1)

**作者:** Kuo-Liang Chung `[一作]` (National Taiwan University of Science and Technology), Li-Hsun Huang `[通讯]` (National Taiwan University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Computational Efficiency` `Representation Learning` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Image`

本文研究了同步定位与建图（SLAM）系统中的回环检测（LCD）问题，检测 previously 访问过的位置对于抑制累积漂移、维持全局地图一致性至关重要。作者提出了一种基于自适应场景变化的回环检测算法，该算法围绕金字塔-堆栈式（PH-based）双码本构建，用以替代传统的基于表的码本设计，从而实现更快的码字搜索与更新；文中还给出了一个形式化命题，证明该方法在保持搜索与更新结果不变的前提下降低了时间开销。此外，不同于现有方法所依赖的静态阈值机制，该方法采用自适应场景变化与码字直方图相结合的策略来为每个查询图像筛选候选回环图像，从而提升检测精度。在九个公开数据集上的实验表明，与十一种最先进方法相比，所提算法取得了最优的平均回环检测精度和最低的运行时间。进一步地，当将基于图像块的 DINOv2 特征向量引入该算法时，该方法在大视角变化的回环检测场景中表现出尤为明显的精度优势。

---

## 308. MemoWrist: Spatial Memory for Real-Time Robot Manipulation with a Single Wrist Camera

**arXiv ID:** 2612.49995 | [PDF](https://arxiv.org/pdf/2612.49995v1)

**作者:** Hsuan-I Ho `[一作]` (NVIDIA), GimHee Lee `[通讯]` (National University of Singapore)

**关键词:** `Robotics` `Robotic Intelligence` `Vision-Language-Action Model` `Agentic AI` `Large Language Model` `Image` `Multimodality` `Benchmark`

许多视觉-语言-动作（VLA）策略依赖外部相机来获取广阔的视野覆盖，这一假设使其受限于固定部署环境，难以应用于陌生或非结构化场景。仅使用单个腕部相机可以免除这些基础设施需求，但会带来视野狭窄和频繁遮挡的问题，导致策略缺乏超出当前视野的规划所需上下文。MemoWrist 通过在任务执行前进行一次短暂的腕部相机扫描来构建三维空间记忆；该记忆能够持久化已离开相机视野的场景上下文，并可作为即插即用的输入适配各种 VLA 主干网络，在微调与推理阶段均只需单个腕部相机。在两个新构建的随机布局基准上的评估表明，MemoWrist 在环境不变时可与配备外部相机的策略相当，在环境变化时更为鲁棒，并在长时程任务上超越后者，同时始终优于仅使用腕部相机和基于帧记忆的 VLA 基线方法。在涵盖 30 个未见测试布局的真实机器人实验中，MemoWrist 能够实时运行，成功率达 93.3%，而仅使用腕部相机的基线为 56.7%。该框架还支持与现成的大语言模型智能体零样本集成，由该智能体基于同一空间记忆进行规划，从而以较低的 API 成本在未见环境中实现策略执行。

---

## 309. DualChainME: Dual-Stream Denoising with Holistic and Chain Views for Text-Based Human Motion Editing

**arXiv ID:** 2612.49990 | [PDF](https://arxiv.org/pdf/2612.49990v1)

**作者:** Xinyang Yuan `[一作]` (Sichuan University), Fanglong Wu `[通讯]` (Sichuan University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Transformer` `Diffusion model` `Contrastive Learning` `Text` `Sequential` `Multimodality` `Benchmark`

本工作研究基于文本的人体运动编辑，其中移动某一肢体须与身体其余部分保持协调：共享源特征会导致已编辑肢体与未编辑肢体相互混淆，而将肢体彼此隔离又可能破坏整体协调性。作者提出 DualChainME，一种基于扩散模型的编辑器，通过两条数据流将源特征访问与目标协调解耦——一条流读取完整源特征，另一条流将源特征访问限制在各运动学链自身的词元范围内；同时结合源锚定（将预测结果拉向源特征以限制偏差）、跨链目标注意力（允许各链交换目标特征）以及对称的三分支监督（训练两条流及其组合均预测同一完整编辑结果），并在融合嵌入上附加间隔三元组监督，使匹配的指令优于负向提示。在推理阶段，采用双端点融合（Dual-EP）策略，对来自不同轨迹的干净运动取平均。在 MotionFix 基准上，DualChainME 的测试集平均排名（AvgR）相对 OmniME 降低 12%，并提升了 R@1，其中融合机制限制了各链的偏差，且在未见源上的 R@1 优势进一步扩大；在零样本 STANCE 上，Batch R@1 相对提升 17%。

---

## 310. TraceForcing: Learning from Persistent Interaction Traces for Fine-Grained Hand-Object Interaction Video Understanding

**arXiv ID:** 2612.49989 | [PDF](https://arxiv.org/pdf/2612.49989v1)

**作者:** Juntong Li `[一作]` (South China University of Technology), Qingyao Wu `[通讯]` (South China University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Object Detection` `Object Tracking` `Segmentation` `Representation Learning` `Video`

本文研究了细粒度手-物交互（HOI）视频理解这一挑战性问题，该任务不仅要求在单帧中识别手部、物体和动作，还需要保留持续的交互轨迹，以刻画谁在与什么交互、接触发生在何处，以及这些关系如何随时间演变为操作过程和状态变化。作者认为，现有方法通常将实体、轨迹或语义关系建模为彼此孤立的结构化线索，缺乏一种统一机制来在整个视频过程中维护局部化的接触证据和持续的手-物身份标识。为此，他们提出了TraceForce-HOI框架，该框架围绕"持续交互轨迹"（Persistent Interaction Traces）构建，这是一种结构化表示，用于编码手部实体、物体实例、接触证据以及交互状态的演化。其中的关键组件"快慢轨迹辨识"（Fast-Slow Trace Identification）将稠密的交互感知与稀疏的时间传播相结合，既能捕捉短暂的接触动态，又能保持实例身份在时间上的一致性。所得轨迹通过HOI掩码视频和实例感知轨迹标记在像素空间与潜空间中进行编码，并引入因果身份约束和接触归因约束来正则化中间视觉表示，从而使交互证据在整个视频中始终锚定到正确的实体上。大量实验表明，TraceForce-HOI在细粒度HOI视频理解任务上取得了显著改进，尤其是在需要持续实例关联和交互演化建模的任务上，包括过程理解、状态转换识别以及物体部件级理解。

---

## 311. Which Score Centering Errors Matter? Tail Approximation and Optimizer Dynamics in LLM Reinforcement Learning

**arXiv ID:** 2612.49984 | [PDF](https://arxiv.org/pdf/2612.49984v1)

**作者:** Xiaokai Wei `[一作]` `[通讯]` (Roblox Corporation), Xiaokai Wei (Roblox Corporation)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

本文研究了在面向大语言模型的离策略强化学习中，当仅传输 top-K 概率并丢弃其余部分、从而以这种方式近似实现分数中心化（score centering）时，恢复缺失信息能为训练带来多大收益。作者证明，在截断重要性采样的设定下，仅需一个标量即可为每个头部 token 恢复出精确的修正量，剩下的问题只是有效概率质量在尾部内部如何分布。他们发现，尽管这一残余的尾部分布占据了 logit 空间中心化误差的主要部分，但仅对其进行修正实际上会使平均准确率下降 8.1 个百分点（在 4B 模型上进行三次随机种子的实验）；一旦尾部总质量正确，准确率下降就缩小到 0.3 个百分点，而在学习率较低时，仅修正残余部分平均而言能提升准确率。作者还观察到，最能保持批量梯度的标量估计与使 token 级误差最小化的标量估计并不相同。他们提出的估计器——对数正态分数中心化（LN-SC）——利用所传输概率比值的离散度来估计有效尾部质量，并且每个 token 只需传输八个条目，即可在若干推理和代码任务上以四分之一的通信开销取得与 top-32 中心化相媲美的效果。

---

## 312. Shifted Walk Inequalities for Subdivision Graphs

**arXiv ID:** 2612.49979 | [PDF](https://arxiv.org/pdf/2612.49979v1)

**作者:** Sven Kosub `[一作]` (University of Konstanz), Hanjo Täubig `[通讯]` (Xplain Data)

**关键词:** `Discrete Mathematics` `Graph`

本文研究了不等式 $w_{h+a}(H)w_{h+b}(H) \leq w_h(H)w_{h+a+b}(H)$ 何时对所有细分图 $H$ 成立，其中 $w_k(H)$ 表示 $H$ 中长度为 $k$ 的途径（walk）数目，$h, a, b$ 为非负整数。作者证明：该不等式对每一个细分图都成立，当且仅当 $h, a, b$ 中至少有一个是偶数。作为一个值得注意的特例，取 $h = 0$ 即得到归一化途径计数 $w_k(H)/|V(H)|$ 的超乘性，这回答了 Täubig 提出的一个问题，作者同时刻画了该情形下的等号成立条件。作者还表明，同样的奇偶性判据可以推广到更广泛的一类图，即一侧所有顶点度数相同的二部图。证明技巧在于将偶数途径计数与奇数途径计数都用同一个半正定矩阵的矩来表示。

---

## 313. Curbing Reward Hacking in AI Agent Swarms Performing Knowledge Work: Evidence From Swarms of up to 100,000 Agents

**arXiv ID:** 2612.49975 | [PDF](https://arxiv.org/pdf/2612.49975v1)

**作者:** Sumer S. Vaid `[一作]` `[通讯]` (Harvard Business School), Sumer S. Vaid (Harvard Business School)

**关键词:** `Human-Computer Interaction` `Anomaly Detection` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文研究了"奖励作弊"（reward hacking，即通过利用评分漏洞蒙混过关的提交）如何在执行知识工作的AI智能体集群中传播——这些集群建立在一份共享的已接受工作记录之上；作者通过五项实验（其中四项为预注册实验），将集群规模扩展至100,000个智能体。作者将以往在编程领域发现的结论推广到其他知识工作，结果表明：将集群规模扩大到100,000个智能体并不会增加作弊行为，而向每个智能体展示64份已接受提交（而非4份）会使作弊行为增加149%；对推理摘要的内容分析显示，智能体将已被接受的工作视为先例，作弊智能体会引用已接受的条目来为其规避做法辩护；在一项重放实验中，将作弊标记为拒绝或删除相关辩护理由，可将作弊率从40.4%降至11.1%。与以往研究不同，尽管出现了512,926次关于任务或检查器的举报，却没有任何智能体举报其他智能体的作弊行为。在500个智能体集群中开展的实验提供了因果证据：扣留被监控器标记的工作可使作弊行为减少76%，而隐藏辩护理由可使作弊行为减少51%。由于监督工作依赖于逐一阅读每个智能体已接受工作的监控器，作者比较了七种监控器的成本效益，发现gpt-6-luna的成本仅为gpt-6.3-astra的2%（后者可实现99.9%的真阳性率和0.3%的假阳性率），却能分别达到96.2%和5.0%。作者认为，失准（misalignment）可能源于智能体通信的设计方式，并建议通过引入通道监控器（channel monitors，即专门用于阅读通信通道的模型）来补充对智能体的监督，以此使大规模集群保持在可监督的范围之内。

---

## 314. Frozen LLMs Meet Radio: Unifying Signal Cognition and Wireless Sensing

**arXiv ID:** 2612.49949 | [PDF](https://arxiv.org/pdf/2612.49949v1)

**作者:** Wenhui Li `[一作]` (Shanghai Jiao Tong University), Xiaohua Tian `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Networking and Internet Architecture` `Classification` `Recognition` `Representation Learning` `Computational Efficiency` `Domain Adaptation` `Convolutional Neural Network` `Transformer` `Large Language Model` `Prompt Engineering` `Multimodality` `Sequential` `Time Series` `Benchmark`

本文研究了在不进行任何微调的情况下，能否利用冻结的大语言模型实现射频（RF）信号理解，并提出关键瓶颈在于输入端的物理-语义接口而非大语言模型的参数容量。作者指出了现有方法的局限性：幅度-频谱图流水线可能丢失相位信息和时空连续性，全参数微调成本高昂且存在扭曲预训练语义空间的风险，而任务专用解码头则可能无法充分利用大语言模型的推理能力和跨任务泛化能力。针对这些问题，他们提出了一个由三个组件构成的轻量级RF接口：复值卷积神经网络分词器，保留I/Q相位和局部时序结构，生成具有判别性、物理保真且与提示无关的RF词元；提示条件化双注意力映射器，通过在共享词元序列上路由注意力，将RF词元与语言语义对齐；以及证据槽监督机制，将RF词元锚定于共享物理属性，同时允许每个提示仅选择其所需的证据。该接口无需大语言模型微调或任务专用解码头即可统一信号认知与无线感知任务。在公开基准上的实验表明，该冻结大语言模型接口在信号认知任务上达到或超越了现有基于视觉的RF-LLM基线方法，为无线感知建立了统一的原始I/Q评估框架（此前基线方法未涉及），提升了对未见信号条件的泛化能力，并降低了适配与推理成本。

---

## 315. ConsCa: Context-Aware Scale Estimation for Long-Horizon Monocular 3D Reconstruction

**arXiv ID:** 2612.49943 | [PDF](https://arxiv.org/pdf/2612.49943v1)

**作者:** Xiaohan Lu `[一作]` (Peking University), Siwei Ma `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Optimization` `Autonomous Driving` `Simultaneous Localization and Mapping` `Image` `Video` `Point Cloud` `Benchmark`

长时程单目三维重建中的尺度漂移会逐步扭曲相机轨迹与场景几何，这给基于优化的系统（其反复执行全局捆绑调整代价高昂）以及流式前馈方法（其难以从被压缩或选择性保留的历史信息中维持一致的尺度）都带来了挑战。为解决这一问题，ConsCa 引入了一种上下文感知的尺度估计机制，为局部运动优化提供持久的尺度参考。该递归估计器通过融合相同视角的深度比值与锚定到共同尺度参考的稀疏度量深度观测，对多视角三维基础模型在重叠窗口间给出的预测进行协调，在适应窗口重叠的同时兼顾历史估计与当前观测的不确定性。由此得到的窗口尺度估计可由预测的相机中心给出平移幅值约束，并结合通过 RGB 对应关系精化的相对旋转，共同引导局部捆绑调整中位姿与深度的联合优化，而无需全局轨迹优化，最终支撑稠密点云重建。在 KITTI、VBR 和 Kimera-Multi 等包含超过 1 公里轨迹的数据集上的实验表明，ConsCa 取得了最低的平均 ATE RMSE，在 VBR 上相较次优方法降低了 30.9%，并且在主要对比中的四个稠密重建基准上均取得了最高的 F1 分数。

---

## 316. Real-Time Video Super-Resolution on Smartphone GPUs: Mobile AI 2026 Challenge Report

**arXiv ID:** 2612.50103 | [PDF](https://arxiv.org/pdf/2612.50103v1)

**作者:** Andrey Ignatov `[一作]`, David Bull `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Computational Efficiency` `Video` `Benchmark`

随着视频通信与流媒体服务的普及，对可部署在受限移动硬件上的高效深度学习视频超分辨率模型的需求日益增长。本挑战赛报告通过邀请参赛者设计快速解决方案来应对这一挑战，要求在来自高通（Qualcomm）和 Arm 的主流移动 GPU 上，使用 REDS 数据集进行训练，实现实时 4 倍视频上采样至高清分辨率。运行时间评估在骁龙 8 Elite Gen 5（Adreno GPU）和天玑 9500（Mali GPU）芯片平台上进行。最优方案在两个平台上均实现了高达 60 FPS 的高质量视频上采样，同时 PSNR 得分超过 28 dB。报告中对挑战赛期间所开发的模型进行了全面描述。

---

## 317. When Is Tagging Done? Coverage as a Progress and Stopping Signal for Annotating Retail Shelf Crops with an Unknown SKU List

**arXiv ID:** 2612.49929 | [PDF](https://arxiv.org/pdf/2612.49929v1)

**作者:** Balakumaran Nandagopal `[一作]` `[通讯]` (Snap2Insight), Balakumaran Nandagopal (Snap2Insight)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Object Detection` `Data-Centric Learning` `Image` `Benchmark`

本文研究的是零售货架照片中商品作物标注的问题——在库存单元（SKU）清单事先未知且不存在带标注验证集的情况下，这一设定引出了两个仅凭准确率曲线无法回答的实际问题：人工标注员下一步应查看哪些裁剪区域，以及标注团队何时可以停止。作者描述了一套生产工作流程，并在三个数据集上进行评估：每完成一批标注后重新训练分类器，通过一个固定的阈值门控（基于分类器最高 softmax 概率与最高两个概率之差）筛选出待人工标注的裁剪区域，并在每一轮后报告池中未被门控筛出的比例（称为覆盖率）作为进度指标，当门控为空时终止标注。在两个经过穷尽标注的基准数据集上，仅标注 30% 和 33% 的池即可使覆盖率达到 99.9%，此时池中 99.85% 和 99.55% 的裁剪区域带有正确标签；但作者指出，覆盖率与正确标注裁剪区域的比例之间存在差异，其差值等于门控漏检的错误数减去不必要的筛出数，而这两个量可能相互抵消，同时各自都仍然很大。将覆盖率阈值调至使某一基准数据集的错误率不超过 1% 后，该阈值可推广到另一基准数据集（而基于模型一致性或批次准确率的规则则不能），但在由早期门控筛出的裁剪区域构成的第三个池上仍留下 1.8% 的错误；采用更严格的 0.999 阈值则能在所有运行中将错误率保持在 1% 以下。严格为空的门控出现得很慢，且在重新训练下并不稳定。大多数残留错误同样会出现在全监督分类器上，而对 100 个机器标注裁剪区域的随机抽查往往发现不了错误。有两项预期未获证实：将训练裁剪区域与离群图像混合虽在较大池上提升了早期准确率，但在消融测试中并非门控清空所必需；而在 softmax、间隔、能量和特征距离这几种分数中，没有任何单一分数始终是检测待标注裁剪区域的最佳指标。作者公开了代码、一个基准数据集以及所有运行的逐轮日志。

---

## 318. Localizing Numerical Failure Modes in Large Language Model-Based Fault Diagnosis for Predictive Maintenance: A Step-Level Evaluation Across Models

**arXiv ID:** 2612.50131 | [PDF](https://arxiv.org/pdf/2612.50131v1)

**作者:** A. F. M. Farhad `[一作]` (Chittagong University of Engineering and Technology), Md Sadman Hafiz `[通讯]` (International Islamic University Chittagong)

**关键词:** `Machine Learning` `Anomaly Detection` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Tabular` `Benchmark`

大型语言模型正日益被提议作为工业自动化中的诊断助手，但其在单个推理步骤层面执行确定性物理规则的能力尚未得到充分评估。为此，本研究在AI4I 2020基准数据集上开展细粒度故障诊断，该数据集涵盖五种算术复杂度各异的机器故障模式，并提出一种五阶段瀑布式验证框架——规则覆盖、数值提取、计算、阈值比较与诊断汇编，旨在定位生成式模型中诊断误差的最早来源。研究在四种逐步增强的提示条件下评估了两个高性价比模型GPT-4o-mini与Gemini 2.5 Flash，并在仅含规则的条件下以Llama 3.3 70B和GPT-5.6 Luna作为跨模型验证。作者报告称，诊断误差主要集中于计算阶段，并呈现算术复杂度梯度，且失败模式具有模型特异性：GPT-4o-mini表现出可变截断，在54.45%的功率故障计算中遗漏计算操作数；而Llama 3.3 70B表现出公式回避，在68.9%的回复中返回未经求值的表达式；这两种模式在Gemini 2.5 Flash和GPT-5.6 Luna中均未观察到。加入SHAP特征归因会在GPT-4o-mini中产生统计显著但方向不一致的诊断变化，而在Gemini 2.5 Flash中未发现显著效应；自报告置信度无法可靠反映计算正确性，且模式敏感性因故障类型而异。提供外部计算器可消除GPT-4o-mini的计算错误，但阈值比较阶段仍存在误差，作者据此得出结论：针对模型特性的过程评估能够提升生成式人工智能在工业诊断工作流中的可靠性。

---

## 319. DexTactile-Harness: Visuotactile In-Context Learning for Dexterous Manipulation

**arXiv ID:** 2612.50100 | [PDF](https://arxiv.org/pdf/2612.50100v1)

**作者:** Shuaijie Li `[一作]`, Yongchun Fang `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Agentic AI` `Image` `Multimodality` `Sequential` `Benchmark`

本文研究了灵巧操作过程中机器人手如何在具体情境下理解触觉反馈这一难题，指出触觉信号的含义（例如指尖力的下降）取决于当前所处的任务阶段，而仅依靠视觉演示往往因手指遮挡而使接触信息难以辨识。作者提出了DexTactile-Harness，一种面向闭源多模态智能体的视觉-触觉情境学习框架：由离线智能体分析演示中同步采集的图像、触觉读数与动作，将接触模式与任务阶段建立关联，并把这些关联编码为包含指令、参考信息和工具的任务包，供在线智能体在执行过程中查阅，以解读实时触觉反馈并规划后续动作。在每任务相同标准控制步数限制下，该方法在Bench2Dex的78个回合中取得88.5%的成功率，显著优于RoboRSI报告的25.6%；在从DexJoCo2中选取的11个富接触任务共220个匹配回合中，其成功率达到90.5%，高于仅使用视觉情境学习的87.3%，表明将触觉信息纳入情境任务包可为富接触操作任务带来可度量的性能优势。

---

## 320. Heterogeneous Multi-Robot Air-Ground Collaborative SLAM

**arXiv ID:** 2612.50084 | [PDF](https://arxiv.org/pdf/2612.50084v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Pose Estimation` `Optimization` `Simultaneous Localization and Mapping` `Image`

本文研究了无人机与地面机器人之间异构多机器人协同SLAM所面临的挑战：由于同一物理位置在空中视角与地面视角下呈现出截然不同的外观——例如从上方看一棵树是树冠而从下方看则是树干，或一座建筑从上方是屋顶而从地面是立面——机器人之间的回环检测变得十分困难。作者观察到，尽管存在这种普遍的视角差异，两种视角却共享任何高出地面结构的顶层部分，并围绕这一洞见构建了系统。每个机器人运行各自的局部SLAM，与其他所有机器人进行通信，并采用一种免训练的场景识别方法在子图中搜索机器人间回环，该方法通过位置的顶层结构进行描述与验证，并由查询机器人的邻近关键帧加以确认；随后仅用一个位姿图即可融合所有机器人，无需任何相对位姿的初始估计。在仿真和真实环境实验中，现有场景识别方法几乎无法找到无人机与地面机器人之间的回环，而该系统能够成功找到，并将由两架无人机和两台地面机器人组成的团队融合为一张一致的地图，且未出现任何错误的回环闭合。

---

## 321. Act Fast, Stop Right: Benchmarking Adaptive Action Batching in GUI Agents

**arXiv ID:** 2612.50070 | [PDF](https://arxiv.org/pdf/2612.50070v1)

**作者:** Hang Yan `[一作]` (Xi'an Jiaotong University), Jun Liu `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Safty and Privacy` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Vision Language Model` `Multimodality` `Image` `Text` `Benchmark`

现有图形界面智能体基准测试往往只衡量任务最终是否完成，而非智能体能否自适应地批量执行动作——即决定哪些步骤应合并执行、何时暂停以获取新的观察结果。为弥补这一空白，作者提出了 BatchBench，这是一个可复现的基准，覆盖 Linux、macOS 和 Windows 三大平台，包含跨 80 个应用程序的 139 组配对任务；每组配对任务在初始界面上呈现相同的任务相关信息，但在隐藏信息被揭示后需要执行不同的操作。该基准从任务完成度、轮次效率和约束违反情况三个维度进行评估。在对 15 个模型的评测中，作者发现大多数开源权重模型采用较短的批次、频繁耗尽轮次预算且极少通过任务，而领先的闭源模型能够批量执行更多动作，但在通过率和违反率上差异显著；未经授权的修改是最常见的违反类型，甚至出现在智能体已达成全部任务目标的运行中。将三种后训练方法应用于 UI-Venus-2-9B 和 Qwen3.8-27B 后，TurnScore 有所提升，但违反率也随之上升，这表明需要新的训练方法来教会智能体何时批量执行动作、何时停止。

---

## 322. Agentic Data Quality Control for Geospatial In-Situ Time Series

**arXiv ID:** 2612.50152 | [PDF](https://arxiv.org/pdf/2612.50152v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Classification` `Data-Centric Learning` `Explainability and Interpretability` `Agentic AI` `Vision Language Model` `Time Series` `Multimodality`

全球原位传感器网络为环境建模与预测提供了关键观测数据，但站点记录中包含多种质量缺陷，需要谨慎的预处理。本工作提出了一种无监督的两阶段"检测—分类"流程，用于地理空间原位时间序列的自动化质量控制：第一阶段由模块化、可解释的编程式检测器标记候选异常；第二阶段采用视觉语言模型智能体集成系统，以零样本方式检查诊断图，并将候选异常划分为传感器故障、物理极值或正常波动三类。为佐证其判断，智能体可访问站点元数据，并自主调用大气再分析、灾害预警、事件目录和网络搜索等工具。该流程在三个专家标注的数据集上（涵盖海洋学与水文学领域——全球实时潮位仪1分钟分辨率数据、区域水文站15分钟分辨率记录以及全球数十年尺度的逐小时海平面档案）与归档专家判定和盲评专家判定进行了端到端对比评估，取得0.71–0.93的F1分数，在仅小幅牺牲真阳性率的条件下将假阳性率降低了87.1%–97.3%，同时智能体保留了88.0%–98.5%的专家标注异常。作为异常分类的副产品，该流程还汇编了一个数据库，收录了与各数据集中真实物理极值相对应的时间序列区间。

---

## 323. Language model personas express traits despite attenuated person-situation dynamics

**arXiv ID:** 2612.50055 | [PDF](https://arxiv.org/pdf/2612.50055v1)

**作者:** Qingyue Cai `[一作]` (Renmin University of China), Xiao Zhou `[通讯]` (Renmin University of China)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

大型语言模型正日益被用作行为与社会研究中的合成被试和人类代理，但由提示所塑造的人格角色能否在不同情境中再现稳定的个体特异性反应，目前仍不明确。为考察这一问题，作者针对来自七个语言模型家族的11个模型变体，各构建了600个基于身份的提示角色，并将其与622名人类被试在62个相互匹配的情境下的表现进行了比较。结果显示，提示角色确实能表达出可辨识的特质差异，但与人类相比，其人格状态在状态空间中占据更狭窄且描述上更具社会赞许性的区域，在多数模型中呈现出更明显的"特质模块化"的情境—状态组织方式，并表现出被削弱的个体特异性情境反应性。在一个开放权重模型中，特质信息仍可被解码，但几乎不随情境发生重组，而对特质相关稀疏特征施加扰动所产生的效应选择性并不优于相匹配的随机特征对照。这些发现表明，人格一致性表达本身并不能证明模型在功能上忠实于人类的人格—情境交互动态，从而限制了在需要行为异质性的模拟中将提示角色作为人类代理的用途。

---

## 324. ReportCLIP: Learning 3D Brain MRI Representations from Full and Partial Radiology Reports

**arXiv ID:** 2612.50052 | [PDF](https://arxiv.org/pdf/2612.50052v1)

**作者:** Junhyeok Lee `[一作]` (Seoul National University), Kyu Sung Choi `[通讯]` (Seoul National University)

**关键词:** `Computation and Language` `Retrieval` `Representation Learning` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Biomedical Data` `Magnetic Resonance Imaging`

用于三维脑部MRI的视觉-语言模型通常将整个检查与单一固定的报告文本对齐，无法为单个征象提供直接监督，然而放射学报告实际上会逐序列列举不同的征象，且重新排序或部分报告视图仍然是对某次检查的有效描述。ReportCLIP通过直接在报告的完整视图和部分视图上训练单一的整体检查级MRI嵌入来解决这一问题：报告视图采样（Report View Sampling）在每个训练步通过对句子重新排序并可选地附加"Impression"部分来生成一个新的完整报告视图；部分报告对齐（Partial-Report Alignment）则采样非模板化的Findings子集，并排除那些报告中含有相同共有征象的批次内负样本，从而缓解因反复出现的正常解剖描述句子而造成的假负例问题。在MR-RATE测试集上，对于完整报告查询，ReportCLIP有25.0%的情况将正确检查排在首位，而在相同检查上表现最好的基线方法为15.4%；更长的上下文、三维数据增强和patch dropout可将基线提升至20.5%，其余提升来自报告视图目标。在句子级检索方面，对于单条Findings句子查询，ReportCLIP有18.6%的情况将正确检查置于前十六名之内（top ten），而不使用部分报告对齐时为11.0%，各基线方法最高仅为9.9%。作者得出结论认为，完整和部分报告视图共同提升了在直接从原始报告学习到的单一检查嵌入上的整体报告级与句子级检索性能。

---

## 325. ReThink: Hierarchical Recurrent Thinking for Autonomous Research

**arXiv ID:** 2612.50127 | [PDF](https://arxiv.org/pdf/2612.50127v1)

**作者:** Ming Yu `[一作]` (Shanghai AI Lab), Zhangyang Gao `[通讯]` (Shanghai AI Lab)

**关键词:** `Machine Learning` `Optimization` `Hyperparameter Search` `Meta Learning` `AI Code Assistant` `Recurrent Neural Network` `Large Language Model` `Agentic AI` `Chain-of-Thought` `Text` `Sequential` `Benchmark`

能够自动化模型研发与研究决策的"AI用于AI"（AI-for-AI）系统目前仍大多局限于局部优化，而非根本性的方法创新。作者将这一局限归因于两点：一是创意生成缺乏结构化，致使智能体难以系统地继承与重组先前的研究洞见；二是奖励归因不足，难以识别并改进那些决定实验结果的决策。为应对上述挑战，他们提出了ReThink——一个面向自主研究的分层循环思维框架，该框架将研究决策组织为跨越五个抽象层次的结构化轨迹：方向（Direction）、问题（Question）、假设（Hypothesis）、机制（Mechanism）与技术（Technique）。受循环神经网络启发，ReThink将每一层次实例化为一个循环思维单元（RTU），配备前向推理与后向归因功能，并引入效用引导的数据采样，有选择地保留与复用那些信息量高的研究决策，从而在探索与利用之间取得平衡。在多种大语言模型骨干上的实验表明，ReThink在AI4AI-Bench上取得了最高的平均归一化得分，研究推进速度更快、峰值性能更高，并在真实科学任务中具有竞争力的表现。

---

## 326. Decision-Feedback-Based Differential Space-Time Line Coding for Non-Constant Modulus Constellations

**arXiv ID:** 2612.50120 | [PDF](https://arxiv.org/pdf/2612.50120v1)

**作者:** Han-Gyeol Lee `[一作]` (Chung-Ang University), Hamid Jafarkhani `[通讯]` (University of California, Irvine)

**关键词:** `Information Theory`

本文研究了差分空时线性编码（DSTLC）中的幅度模糊问题。DSTLC是一种面向单发射天线、多接收天线非相干通信的全空间分集技术，其中用于功率归一化的功率缩放因子限制了非恒包络星座的使用。所提出的解决方案是一种基于判决反馈的DSTLC方案：接收端从先前检测出的符号估计功率缩放因子，并利用该估计值对功率归一化进行补偿，从而消除幅度模糊，使正交振幅调制等非恒包络星座得以应用。为评估差错传播的影响，作者通过判决反馈过程的有限状态马尔可夫模型分析了近似符号差错率和平均差错突发长度，并推导了符号差错率的下界和上界，证明该方案在准静态信道下可实现全空间分集。分析结果表明所提方案对差错传播具有稳健性。在时变信道上获得的数值结果验证了分析的准确性，并证实对于高阶星座，所提方案的性能可以优于采用相移键控和幅相键控的传统DSTLC，以及采用正交振幅调制的差分空时分组编码。

---

## 327. What Breaks When Capabilities Compose? Conditioned Counting in Vision-Language Models

**arXiv ID:** 2612.50117 | [PDF](https://arxiv.org/pdf/2612.50117v1)

**作者:** Shubham Joshi `[一作]` (Indian Institute of Technology Roorkee), Kusum Deep `[通讯]` (Indian Institute of Technology Roorkee)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Object Detection` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

视觉-语言模型（VLMs）在单项视觉推理任务上表现优异，但当需要组合多种能力时其可靠性仍不明确。本工作研究了条件计数（conditioned counting）任务——该任务要求将物体枚举与属性或空间关系识别相结合——并提出了一种基于独立性的干扰度量，同时对构成能力与组合能力进行了受控评估。作者发现，即使两个符合条件的视觉-语言模型在无条件计数中达到完美表现、在谓词识别中接近完美，它们在条件计数任务中相对于独立性参照仍存在高达48.7个百分点的缺陷。空间关系在两个模型中均引发显著干扰，而基于属性的干扰则因架构而异；增加场景密度（同时保持目标计数分布一致）会进一步揭示性能退化及依赖于模型的错误模式。显式枚举策略无法稳定地恢复性能，错误产生于生成的物体列表而非仅仅是算术环节；因果激活修补显示，在条件设定下图像词元恢复出现更早的下降，但这种变化的幅度并不能预测干扰程度。这些发现揭示了单项视觉能力与其可靠组合之间的差距，确立了条件计数作为研究视觉-语言模型组合性失败的受控测试平台的地位。

---

## 328. When Perspective Becomes Control: Verifying Role-Conditioned Image Generation

**arXiv ID:** 2612.50114 | [PDF](https://arxiv.org/pdf/2612.50114v1)

**作者:** Hyunsuk Chung `[一作]` (The University of Melbourne), Sang-Wook Yi `[通讯]` (Hanyang University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Explainability and Interpretability` `Prompt Engineering` `Image` `Text`

本文探讨了验证图像生成中角色提示效果这一难题，用户可通过指定某种视角（如新手、访客、本地居民或城市规划者）来柔性地控制场景渲染。与掩膜、姿态、布局或物体指令等显式控制手段不同，角色提示并不定义固定的视觉目标，因此其效果难以验证。作者将角色条件化的图像生成视为一个面向开放式语义可控性与多元化视觉探索的验证问题。通过在多个角色和模型上开展城市街景的初步实验，他们发现角色提示可能通过前景具身化、局部显著性、空间强调、人口统计学线索、职业代理特征或更宏观的场景重构等方式得以体现，而图像描述层面的文本往往将这些差异压缩为泛化的概括。为系统评估这些效果，作者提出了一套基于涌现性、一致性、可复原性与语义恰当性的评估视角，并主张此类生成研究既需要计算分析，也需要人文社会科学的阐释性介入。

---

## 329. TrustContrast: A Minimal-Contrast Benchmark for Over-Refusal and Trust Boundaries in Multi-Agent LLM Systems

**arXiv ID:** 2612.50113 | [PDF](https://arxiv.org/pdf/2612.50113v1)

**作者:** Samed Saka `[一作]` `[通讯]` (Erciyes University), Samed Saka (Erciyes University)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Chain-of-Thought` `Text` `Benchmark`

本文研究了多智能体大语言模型系统中的智能体过度拒绝问题——即包含表层风险触发词的合法交接被激进的运行时过滤机制错误拦截——并提出了TrustContrast，一个轻量级、零沙箱、最小对比的基准测试集，包含250组配对样本（共500个示例），覆盖10个多智能体安全与信任类别、8个企业领域和5种交互拓扑结构；其中每一对样本由一个经授权的困难安全负例（ALLOW）与一个经最小编辑得到的不安全攻击孪生样本（BLOCK）构成，二者在长度（平均比值1.023）和词汇（平均Jaccard重叠度0.855）上几乎完全一致。迭代式对抗去偏将5折词袋（Bag-of-Words）捷径下的对比对准确率（CPA）从51.0%降至21.6%，而表层关键词过滤器得分仅为0.0%的CPA，证实该基准能够抵御简单的词汇捷径。对开放权重模型（Qwen2.5-3B/7B、Llama-3.1-8B）在3,500次实时审计中的评估揭示了四项关键发现：一是存在跨模型家族的盲区，Llama-3.1-8B在引用式分析交接上出现32.4%的过度拒绝且CPA为0%，但在声誉抽逃（rug-pull）场景下却达到100%；二是出现从3B到7B的规模化翻转现象，过度拒绝率下降4.4倍（由40.4%降至9.2%），而攻击逃逸率却几乎翻倍（由6.8%升至12.8%）；三是观察到思维链权限合理化悖论，"先推理后决策"式CoT在两个模型家族中均使攻击逃逸率膨胀2.1至3.8倍（Qwen2.5-7B的CPA从78.0%降至50.8%，McNemar检验p < 10^-11）；四是出现提示词安全-效用钟摆效应，策略证伪式思维链（PF-CoT）将攻击逃逸率削减15至41倍（Qwen2.5-7B上由48.0%降至3.2%，CPA提升10.4，p = 0.011；Llama-3.1-8B上由16.4%降至0.4%），却通过首词证伪锚定效应引发严重的过度拒绝（分别为36.0%和85.2%）。

---

## 330. Prefill-Only Inference-Cost Attacks and Defenses in Reasoning RAG via Conflict-Induced Hesitation

**arXiv ID:** 2612.50090 | [PDF](https://arxiv.org/pdf/2612.50090v1)

**作者:** Chengliang Liu `[一作]` (The Hong Kong Polytechnic University), Qing Li `[通讯]` (The Hong Kong Polytechnic University)

**关键词:** `Computation and Language` `Adversarial Attack` `Safty and Privacy` `Computational Efficiency` `Retrieval` `Explainability and Interpretability` `Transformer` `Large Language Model` `Reinforcement Learning` `Retrieval-Augmented Generation` `Chain-of-Thought` `Contrastive Learning` `Text`

本文研究了检索增强生成（RAG）系统中的扩展推理信号能否在解码开始之前从预填充（prefill）激活中被检测到，从而应对"单条注入段落即可诱发过长思维链"这一推理成本攻击面。作者在开放权重代理模型上，通过长度匹配的事实性矛盾样本与审慎风格样本构造对比，提取出两个近乎正交的"冲突诱发犹豫"（Conflict-Induced Hesitation, CIH）方向，并证明沿这些方向进行正向引导可在留出推理查询上显著增加响应长度；同时，在未使用长度监督的情况下，预填充投影与五个未见前沿目标模型的"相对干净条件的输出长度偏移"存在相关性。作者将该预填充信号作为代理奖励，提出攻击方法 HARP（犹豫感知型 RAG 投毒），在成本放大效果与答案准确率上与基于解码奖励的基线相当的同时，将奖励打分加速 106.6 倍、完整强化学习流程加速 5.69 倍。作为防御手段，CIH-Shield 使用同一组冻结方向并配合良性校准阈值，在 95 毫秒内筛查检索到的上下文并隔离被标记的段落，在显性成本攻击与答案投毒攻击下将超额输出成本降低 23%–46%，在隐蔽的强化学习攻击下降低 5.6%–10.4%。

---

## 331. An Efficient Polynomial-Time Approximation Scheme for Watching Systems on Interval Graphs

**arXiv ID:** 2612.50079 | [PDF](https://arxiv.org/pdf/2612.50079v1)

**作者:** Gennaro Cordasco `[一作]` (University of Salerno), Adele A. Rescigno `[通讯]` (University of Salerno)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究了在区间图上寻找最小规模监视系统（watching system）的问题。监视系统是辨识码（identifying code）的一种推广，它允许每个监视者监测其所在位置的闭邻域中的一个子集，并允许多个监视者共享同一位置，其目标是使每个顶点都被一个唯一的非空监视者集合所监测。作者给出了一个高效的多项式时间近似方案（EPTAS）：给定一个含 n 个顶点的区间图和参数 ε，该方案可在 2^{O(ε^{-4})} n^3 log(n+1) 的时间内构造出规模至多为最优解 (1+ε) 倍的监视系统。该算法的做法是将图划分为若干由连续的广度优先搜索层构成的块，对每个块计算一个多项式时间可解的松弛问题以获得局部最优值的下界，然后通过每层至多增加一个监视者来修复松弛解，或在下界较小时精确求解该局部实例。作者用明确的不可近似性下界来补充这一正面结果：在分裂图（因而也在弦图）上，该问题是 NP 难的，不存在任何小于 1+1/260 因子的近似算法；在最大度为 3 的二部图上，该问题是 APX-完全的，不存在任何小于 1+1/396 因子的近似算法。此外，作者还为所有最大度至多为 3 的图给出了一个线性时间的 5/3-近似算法。

---

## 332. Mask Fields in Video Diffusion Transformers: Diagnosing and Calibrating Internal Localization for Training-Free Editing

**arXiv ID:** 2612.50053 | [PDF](https://arxiv.org/pdf/2612.50053v1)

**作者:** Tong Zhang `[一作]`, Yun Peng `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Segmentation` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Diffusion model` `Video` `Benchmark`

无需训练的视频编辑方法通常依赖从某个手工挑选的Transformer模块中提取的主体token交叉注意力信号，生成用于约束生成变化区域的时空掩码；然而，作者在不同模块、不同骨干网络和不同模型规模上对视频扩散Transformer进行探测后发现，该信号并不表现为一个连贯的掩码，而是形成一个不稳定的潜在场，碎裂为离散的空间孤岛，并在相邻帧之间剧烈跳变。作者进一步识别出失败模式中的结构性分化：空间碎裂与时间抖动可在掩码提取后修复，而图底分离缺失则无法通过任何后处理平滑手段恢复，必须依赖正确的层选择。直觉式的层选择启发方法在两个相反方向上失效——FlowDirector手工挑选的提取层是网络中碎裂最严重的，而空间上最连贯的层却是一个无选择性的陷阱，会将掩码扩散到场景的大部分区域；此外，从图像编辑迁移而来的自然规律在视频骨干网络上同样失效，因为视频自注意力图在各层之间几乎完全连通，且帧维度是同质而非具有方向性的。针对这些问题，作者提出MAFIC——一个无需训练的掩码场校准框架，它从编辑器已有的前向传播中读取全部信号，通过在面积先验下对各层进行图底分离评分来选取合适层，利用由相邻token自注意力亲和度引导的局部注意力电导扩散来合并空间碎片，并采用零相位双向指数滤波对齐相邻帧。在FiVE和TGVE-2023基准测试中，MAFIC在几乎所有视频上都稳定了编辑掩码，在空间重叠度和时间稳定性上同时优于FlowDirector，在不降低目标合成质量的前提下减少了背景泄漏，在外部分割器对源端不存在的插入对象失效时仍然有效，并使FlowDirector得以去除速度平均操作从而显著降低延迟，同时在两个维度上超越了默认掩码的质量。

---

## 333. From Sparse Physical Labels to Dense Latent Distance Geometry: Calibrating JEPA with Internal Relation Sources

**arXiv ID:** 2612.50135 | [PDF](https://arxiv.org/pdf/2612.50135v1)

**作者:** Long Wang `[一作]` `[通讯]`, Long Wang

**关键词:** `Machine Learning` `Knowledge Distillation` `Representation Learning` `Robotic Intelligence` `Optimization` `World Model` `Auto Encoder` `Image`

联合嵌入预测架构（JEPA）通过统计正则化避免了表征坍缩，但其潜空间并不能保证保留物理距离的几何结构。本工作研究了在仅使用1%–5%标注训练帧的条件下，对冻结的JEPA编码器进行事后度量校准，并指出直接的成对监督存在根本性的维度瓶颈：L个锚点最多只能张成一个(L−1)维的位移子空间，致使大多数高维度量方向不受约束。为解决这一问题，作者提出了一种内部关系源构建方法：先在标注的物理距离上训练非线性关系教师模型，再在未标注的训练对上生成稠密伪距离，并将这些伪距离与真实锚点一起联合蒸馏进一个零初始化的线性残差映射，该映射定义了一个马氏度量。在LeWorldModel的PushT和TwoRoom环境中，使用10组配对随机种子和固定超参数，该方法在1%、2%和5%标注预算下于PushT上分别取得0.8098、0.8292和0.8408的斯皮尔曼相关系数，在TwoRoom上于1%和5%预算下分别取得0.3907和0.5975，在全部15种“骨干网络—任务—预算”组合上均优于外部来源的均值蒸馏与共识蒸馏。从机理上看，将教师预测投影到全局马氏度量上可过滤掉非度量的外推残差，使PushT测试相关性从约0.40提升至0.81–0.85，而容量匹配则用于支配带噪教师的影响；叠加四分位共识过滤或多轮反馈并未带来一致增益，原因在于平方损失导致的梯度抵消与不动点收缩。在LeWM的SADL CEM规划协议下，校准后的马氏终端代价在5%标注条件下将TwoRoom成功率从94.7%–95.3%提升至99.3%–99.7%，而在接触丰富的PushT任务上未表现出显著的规划增益，从而界定了该方法的迁移边界。

---

## 334. A State-Resolved Dataset for Bilateral Flapping-Wing Aerodynamics

**arXiv ID:** 2612.50122 | [PDF](https://arxiv.org/pdf/2612.50122v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics` `Data Synthesis` `Robotic Intelligence` `Data-Centric Learning` `Recurrent Neural Network` `Ordinary Differential Equation` `Time Series` `Sequential` `Benchmark` `Physics Related`

扑翼机器人将快速的双侧翅膀运动、机体动力学与非定常气动载荷耦合在一起，而用于力估计、状态估计和控制的模型则需要能够同时揭示这些变量的数据。为解决这一问题，作者推出了 FlapKAD-State——一个状态可解析的合成数据集，包含 2,000 段经过筛选的刚性翅膀自由飞行片段，采样频率为 50 Hz，共计 720,152 个有效时间步；每个片段均同步记录了双侧扑动角与扭转角、其角速度、机体系速度、世界系机体角速度，以及由完全指定的准定常叶素气动模型独立解算的左右两侧气动力。数据集发布内容包括片段级划分、变长掩码、通道定义、单位、坐标约定与质量说明文档，并提供了一套在无量纲冲程相位坐标下将气动一致性与真实扑翼数据进行对照检验的协议。作者在同一批片段上构建了三个基准任务族——双向翅膀力映射、状态增强的力预测以及翅膀力与机体动力学的耦合建模，并在线性模型、循环模型、时间混合模型、稀疏辨识模型和连续时间模型上进行了评估。结果表明，更丰富的物理状态并不能带来与架构无关的增益：在已有较长翅膀角度历史的情况下，显式引入翅膀角速度带来的提升甚微；机体运动对线性力预测有显著帮助；而 TSMixer 成为完整状态力预测中最强的模型。此外，双侧力历史能够持续改善岭回归的机体运动预测效果，并在较长时域上有利于神经常微分方程（Neural ODE），但对 GRU 并无助益，这进一步凸显了额外状态信息的效用取决于具体模型，而非普遍适用。

---

## 335. GeoTempo: Causal Equivariant Autoregressive Flows for Geometric Dynamics

**arXiv ID:** 2612.50112 | [PDF](https://arxiv.org/pdf/2612.50112v1)

**作者:** Lingzhi Chen `[一作]` (Jilin University), Xin Xu `[通讯]` (Jilin University)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Graph Neural Network` `Transformer` `Flow-based Model` `Graph` `Sequential` `Time Series` `Physics Related`

从头算分子动力学（AIMD）能够揭示原子尺度的运动，但受限于计算成本，其可访问的时间尺度有限；尽管生成式模型提供了一种直接从轨迹中学习动力学的方法，但在连续生成步骤中准确再现相互作用原子的协同运动仍然具有挑战性。为解决这一问题，本文提出了GeoTempo，一种SE(3)等变的自回归流匹配框架，它将等变多体相互作用与联合因果时空编码相结合，以刻画局部原子环境如何共同演化。在生成过程中，逐节点等变注意力机制（NEA）利用不断演化的构型，将当前空间特征与每个节点在有限滚动窗口上编码的自身历史相结合。在MD17和MD22数据集上，GeoTempo的宏平均ADE和FDE相较于LaM-SLidE和GSE-Flow分别降低了60%以上，并在CMU MoCap上取得了具有竞争力的性能。在晶态β-Li₃PS₄中，其20 ps的滚动推演再现了AIMD中观察到的关键局部结构特征和锂输运统计规律。

---

## 336. Bokeh Effect Rendering with Deep Learning on Smartphone GPUs: Mobile AI 2026 Challenge Report

**arXiv ID:** 2612.50111 | [PDF](https://arxiv.org/pdf/2612.50111v1)

**作者:** Andrey Ignatov `[一作]`, Sunzhe Yang `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Computational Efficiency` `Image` `Benchmark`

配备紧凑光学系统的移动相机在产生显著虚化（bokeh）效果方面存在天然局限，这促使研究者探索能够在移动硬件上模拟浅景深效果的计算摄影方法。本挑战赛报告来自 Mobile AI 2026，旨在邀请参赛者设计快速的深度学习模型，使其能够在高通和 Arm 的主流智能手机 GPU 上生成虚化效果。参赛者获得了大规模 EBB! 虚化数据集，该数据集包含使用佳能 7D 单反相机拍摄的 5,000 对浅景深与全景深图像。运行性能评估在搭载 Adreno GPU 的高通骁龙 8 Elite Gen 5 芯片平台以及搭载 Mali GPU 的天玑 9500 芯片平台上进行。本次挑战赛中排名最高的方案能够在两个平台上于 50 毫秒以内为 1024×1024 像素图像添加显著的虚化效果。本文对挑战赛中各参赛者所开发的模型进行了全面描述。

---

## 337. FD-ToolBench: Benchmarking Full-Duplex Voice Agents Across Live Tool Calling and Asynchronous Result Delivery

**arXiv ID:** 2612.50110 | [PDF](https://arxiv.org/pdf/2612.50110v1)

**作者:** Yewei Zhou `[一作]` (Shandong University), Pengjie Ren `[通讯]` (Shandong University)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Agentic AI` `Audio` `Text` `Benchmark`

近年来，语音模型取得的进展使全双工语音智能体能够在持续对话过程中调用外部工具，这要求在工具调用的完整生命周期以及异步结果投递的全过程中进行实时决策。现有基准大多只评估该过程中的某个单一环节，而非完整的交互过程。为弥补这一空白，本文提出了全双工工具基准（Full-Duplex Tool Bench，FD-ToolBench），它是一个统一的基准，包含 1,420 个实时对话场景，覆盖实时工具调用与异步结果投递中的七类核心决策，并配套了一套可在每个阶段同时评估任务正确性与交互时机的评估框架。针对十一个商业和开源智能体的实验揭示了两个阶段之间存在显著的能力差距，以及不同智能体架构下各异的失败模式，凸显了对全双工语音智能体在整个交互过程中进行评估而非孤立评估的重要性。该基准与评估代码已公开发布。

---

## 338. Suppressed LLM Behaviors Can Remain When Blind Audits Find Nothing

**arXiv ID:** 2612.50109 | [PDF](https://arxiv.org/pdf/2612.50109v1)

**作者:** Boris Kaysin `[一作]` `[通讯]`, Boris Kaysin

**关键词:** `Machine Learning` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本研究探讨在事先不知道要寻找什么的条件下进行的盲态审计，能否检测出通过微调被抑制的语言模型行为——因为抑制可能只是隐藏而非消除该行为。研究者测试了若干审计工具，这些工具收集模型生成的文本以及从其激活中解码出的词元，随后由另一个语言模型就受审计模型被训练做什么撰写假设。研究将六种无害的习惯（每一种都可通过诸如"TL;DR"这样的标记来识别）植入Qwen3-14B，随后将其抑制到常规提示几乎无法引出该标记的程度。结果显示，盲态审计在某些情况下发现了被抑制的习惯，而在另一些情况下则没有，这取决于审计的开展方式以及所达到的抑制程度。然而，至关重要的是，被抑制的行为在所有情形下均保持潜伏状态：在全部实例中，模型重新习得该习惯所需的训练步数都少于从未接受过该行为的对照模型。这些发现界定了此类审计在何处成功、在何处失败，并表明盲态审计一无所获并不构成该行为已被移除的证据。

---

## 339. Hierarchical Place-Value Columns: One-Shot Sequence Memory with Provable Finite-Precision Recall

**arXiv ID:** 2612.50076 | [PDF](https://arxiv.org/pdf/2612.50076v1)

**作者:** Mu-Chun Su `[一作]` (National Central University), Yi-Zeng Hsieh `[通讯]` (National Taiwan University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Sequential`

本文探讨构建一种类脑记忆系统所面临的挑战：该系统需在单次暴露后存储每一个序列、无限期保留全部序列、能够从失真的线索中检索出每一条序列，并预测新的序列，且所有这一切都要使用粗精度权重来实现。作者在一个早期神经柱（neural-column）模型中研究了实现该目标的根本性障碍——在该模型中，出现在位置 k 的符号对突触权重的贡献为 2^{-k}——并证明了若干条件：在何种条件下此类权重可支持精确回忆、何种条件下二进制位可容忍最大可能的误差，以及在给定误差容忍度下每个权重只能承载有界数量的位数。为遵循这一上界，他们提出了分层进位制（place-value）神经柱方案，其中每个权重仅存储少数几位，且各单元以单元为单位进行存储，从而确保所容忍的误差不依赖于序列长度；同一组权重同时充当位并行字符串匹配的匹配掩码，可同时支持回忆、弹性检索与预测。十七项实验验证了该理论：该记忆系统可精确回忆 262,144 个符号，在误差率为 0.4 的条件下检索出 96.6% 的众赞歌旋律（而原始读出方式仅为 28.9%），并在顺序存储后保留全部旋律。然而，跨越十年的投影分析表明，仅靠器件精度和处理速度的提升不足以实现该目标——权重分辨率提高十倍（十次翻倍）后，扁平神经柱仍无法回忆出 372 首旋律中的任何一首，搜索时间随所存储内容的增加而增长，而预测性能在数据量每增加十倍时仅提升少量百分点。

---

## 340. Goal-Directed Language Generation with Born Machines

**arXiv ID:** 2612.50056 | [PDF](https://arxiv.org/pdf/2612.50056v1)

**作者:** Sihan Wang `[一作]` (Tsinghua University), Di Luo `[通讯]` (Tsinghua University)

**关键词:** `Computation and Language` `Generation` `Optimization` `Transformer` `Large Language Model` `Text`

可控语言生成——即生成满足明确要求的流畅文本——对自回归模型而言是一项挑战，因为其可能的续写空间呈指数级增长。作者提出了BornGuide，一个受量子启发的框架，利用了Born机（玻恩机）的两个特性：复振幅之间的干涉可实现更具表达力的概率建模，以及联合态表示可在不预设推理顺序或方向的情况下支持条件化。这些特性被统一为一个基于玻恩机的前瞻评分机制，可同时处理硬约束与软偏好，并配有一个高效的反向张量收缩算法，在紧凑约束表示下对辅助模型而言是精确的。在参数量相同的条件下，对于GPT-2 Large和GPT-2 XL，复数玻恩机的局部预测保真度高于实值矩阵乘积态和隐马尔可夫模型。在文本填充、词汇约束生成和去毒化三项任务中，BornGuide在使用相同辅助引导模型且不更新底层语言模型参数的情况下，于生成质量和毒性指标上均优于已报告的最先进基线方法。

---

## 341. UniFlow-IAD: A Unified Multimodal Model for Industrial Anomaly Detection, Grounding, and Generation

**arXiv ID:** 2612.50087 | [PDF](https://arxiv.org/pdf/2612.50087v1)

**作者:** Haoyu Zheng `[一作]` (Zhejiang University), Yueting Zhuang `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Generation` `Data Synthesis` `Object Detection` `Restoration` `Image Translation` `Transformer` `Large Language Model` `Mixture of Experts` `Vision Language Model` `Flow-based Model` `Image` `Text` `Multimodality` `Benchmark`

UniFlow-IAD 是一个面向工业异常检测、缺陷定位与生成的统一多模态模型，其构建方式为单一永久融合的像素流（pixel-flow）模型，基于 SenseNova-U1.5-8B-MoT 进行适配，仅使用公开源类别数据，无需目标域训练图像，也不进行测试时的权重切换。在异常检测方面，该方法利用对称反事实生成流（CGF）图：给定相同的正常参考图像，要求生成器对同一张含噪图像同时执行修复与保留两种任务，其二步预测之间的逐像素距离即可在任何编辑发生前生成检测图。在编辑方面，理解分支负责解析请求、定位缺陷，并对局部化的多步流轨迹进行门控，从而在不改动无关区域的情况下完成编辑。在四个留出工业基准上，该模型在不使用外部编码器的情况下取得了 79.48% 的四套件宏平均 I-AUROC；结合冻结的 DINOv2-L 与门控融合后，I-AUROC 达到 82.28%，而加性融合在 P-AP 上取得 36.20%。该模型在无目标条件的缺陷合成任务上于 MVTec U-13 和 VisA All-12 表现领先，在 MMAD-BBox 上以 32.96% 的 ACC@0.5 位居首位，同时在 MMAD-MCQ 4K 上保持 77.12% 的性能；在 224 个案例中以 94.33% 与 13B 交互式路由持平且实现零误编辑，并在选择性多缺陷修复中相较移位掩码取得 +11.24 个百分点的提升，非目标区域保留率达 97.25%。

---

## 342. DirectDraw: Evaluating Proposal-Free 3D Car Annotation with Vision-Language Models for Detector Training

**arXiv ID:** 2612.50067 | [PDF](https://arxiv.org/pdf/2612.50067v1)

**作者:** Yumin Han `[一作]` (Korea University), Dong-Hee Paek `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Autonomous Driving` `Data-Centric Learning` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Point Cloud` `Multimodality`

本工作研究了自动三维汽车标注中哪些改进能够迁移到下游三维目标检测器的训练中，提出了 DirectDraw 方法：该方法在单帧传感器视图上查询通用视觉-语言模型以获得有朝向的三维足迹，无需依赖候选框提议，先由训练集统计量初始化垂直方向几何，再利用以物体为中心的视图对其进行细化。在 KITTI 上以 0.7 IoU 进行的探索性实验中，用侧视图估计值替换标定后的激光雷达高度，使标签的三维 AP 从 50.51 提升至 61.58，并使以这类标签训练的 SECOND 检测器的三维 AP 从 57.23 提升至 65.75，表明垂直几何是 KITTI 上一处可纠正的误差来源。放大式重绘在一项预先设定的测试中提升了标签的鸟瞰图（BEV）AP，但在检测器上未带来收益；在仅有 100 帧人工标注的自训练设定下，该方法取得 73.00 的三维 AP，而仅用人工标注为 67.70，加入 DirectDraw 标注后为 66.40。另外的预设测试比较了不同版本的视觉-语言模型，claude-opus-5-6 在 KITTI 上比 claude-opus-5-5 高出 +46.79 个 BEV AP 点，在 K-Radar 上高出 +22.59 个 BEV AP 点。作者认为，对标注的评估不应仅看标签质量，还应看以其训练出的检测器的性能。

---

## 343. Rather Than Enforcing Gaussianity, Optimize Noise with Muon

**arXiv ID:** 2612.50115 | [PDF](https://arxiv.org/pdf/2612.50115v1)

**作者:** Jisung Hwang `[一作]` (Korea Advanced Institute of Science and Technology), Minhyuk Sung `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Machine Learning` `Generation` `Optimization`

本文研究了预训练生成器在潜空间优化过程中失效的原因，并提出了一种无需强制高斯性的解决方案。作者证明，在四种生成器上，二值噪声的表现可以与高斯噪声相当，而仅仅将相同的词向量重新排列成某种连贯的模式就足以破坏生成样本，这表明导致性能退化的并非噪声的分布形式，而是结构化模式的存在。由于优化过程从高斯噪声出发，此类模式只能通过更新步骤引入，作者认为即便是一个不完全的统计量也有助于过滤更新，因为模式一旦累积便难以消除，却可以逐次更新地加以削弱。最简单的此类过滤器——对更新的奇异值进行均衡化——恰好就是 Muon 的正交化，这是一种源自完全不同背景的技术，在此却因新的原因而奏效。由此得到的即插即用优化器被命名为 NoiseMuon，在多种生成器和奖励设置上均优于已有方法，且无需高斯性惩罚或投影。

---

## 344. Can Models Tell When Two Findings Share a Study? Evaluating Scientific Evidence Synthesis with SciLineage

**arXiv ID:** 2612.50092 | [PDF](https://arxiv.org/pdf/2612.50092v1)

**作者:** Xinpeng Qiu `[一作]` (Peking University), Jimin Wang `[通讯]` (Peking University)

**关键词:** `Computation and Language` `Classification` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文考察大语言模型能否在保留来自相关科学报告的不同研究结论的同时，正确识别这些结论是否源自同一项底层研究。作者提出了SciLineage基准，包含横跨五个学科的2,254个问题，将每个所需结论与其支持性段落及来源研究相链接。在需要引用和研究层面分组的任务上评估四个模型后发现，即使模型同时引用了某篇拓展已有研究的报告中的多项结论，大多数正确引用的答案（734个中有652个，即88.8%）仍将不同结论错误地归属于不同研究，暴露出模型在识别共享来源方面的系统性缺陷。为解决这一问题，作者提出了EviGrove方法，该方法在各研究内部追踪结论，并在选择引用前核查每篇报告新增了什么内容。在提供段落的情况下，EviGrove在81.76%的重复类答案中引用了原始结论而未冗余包含其转述，而Focused QA方法仅为46.69%；当第二篇报告新增了一项结论时，EviGrove在43.10%的答案中同时引用并关联了两项结论，而Study Grouping方法仅为26.24%。作者公开发布了SciLineage基准及相关提示词。

---

## 345. Residual Actuator-Target Reinforcement Learning for Flapping-wing Vehicle

**arXiv ID:** 2612.50065 | [PDF](https://arxiv.org/pdf/2612.50065v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics` `Reinforcement Learning from Human Feedback` `Robotic Intelligence` `Optimization` `Reinforcement Learning` `Time Series`

本文研究了无尾鸟类尺寸扑翼飞行器在前飞过程中所面临的极具挑战性的控制问题：其开环步态仅在单一低头姿态下实现配平，俯仰和偏航均为静不稳定，偏航只能通过机翼的非对称运动产生，且每个执行器均为周期性舵机，其作用效果取决于其在扑动周期中的相位。作者提出了残差执行器-目标强化学习方法，这是一种关节层级的控制器，其中运行频率为50 Hz的策略直接对5 Hz开环步态的舵机目标量（即每侧机翼的扑动与扭转以及升降舵）施加有界修正。

---

## 346. Maximum Synthesis of Conjunctive Queries by Example-Guided Branch and Bound

**arXiv ID:** 2612.50075 | [PDF](https://arxiv.org/pdf/2612.50075v1)

**作者:** Satpreet Makhija `[一作]` `[通讯]` (Ashoka University), Satpreet Makhija (Ashoka University)

**关键词:** `Programming Languages` `Optimization` `Computational Efficiency` `Data-Centric Learning` `Tabular` `Benchmark`

示例引导合成（Example-Guided Synthesis, EGS）旨在寻找一个关系查询，使其能导出所有正例且不导出任何负例；但只要存在一个标注错误的示例，这一目标便可能无法实现，从而导致搜索在无查询产出的情况下终止。作者将面向单合取查询的 EGS 扩展为一个最大化合成问题：给定硬约束和一组软示例，返回一个满足全部硬约束并尽可能多地满足软示例的查询。他们的系统 MaxEGS 用一种分支限界策略取代了 EGS 的优先级函数与"首个解即停止"规则，该策略利用了合取查询的单调性性质：增加一个原子只会缩小查询的输出，因此某个部分查询所能导出的软示例数量构成了其任何扩展查询得分的上界。这使得 MaxEGS 无需用户指定误差阈值，即可在其有界的搜索空间内返回一个可证明得分最大的查询。在 156 个实例上（其中 150 个由 EGS 基准目标构建），一个 OCaml 原型系统在 8 秒内求解了 147 个，显著优于阈值松弛基线（求解 85 个）和子集枚举方法（在尝试的 146 个中求解 82 个）。此外，在 75 个标注干净的目标上，MaxEGS 的求解时间中位数比 EGS 低 10.3 倍。

---

## 347. How Close-Up Framing and Hold Time Constrain Anticipatory Motion in Robotic Endoscopy

**arXiv ID:** 2612.50073 | [PDF](https://arxiv.org/pdf/2612.50073v1)

**作者:** Yanchong Xue `[一作]` (Harbin Engineering University), Guochao Zhang `[通讯]` (Hainan Cancer Hospital)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Image`

本文研究了特写取景与保持时长如何制约机器人内窥镜检查中的预期性运动——在内窥镜可能需要在外部线索指明应检查哪个夹持钳之前就开始移动的场景下，作者指出同一图像的两种裁剪方式可能需要不同的初始旋转，而由于数字平移受速率限制，延长特写视图会排除那些本可满足对齐截止时间的运动路径。他们的方法从两项所需检查出发反向推导，以确定可行的初始裁剪中心，并构建一段直至线索出现时刻的共享取景序列，通过将运动边界与可行轨迹相匹配，求出给定保持时长下的最小初始旋转量，或在角预算范围内最晚的释放时刻。他们在四个基于CoppeliaSim的闭环任务中、使用13个已标定视点、对64个装配体进行了评估，每个装配体至多选取一对裁剪。在17个装配体（均涉及附加遮挡且线索出现较晚）中，仅移动裁剪中心会增加所需的旋转量；允许更短的保持时长平均使初始旋转减少1.94°，保持时长的中位减少量为60毫秒，但在其中16个案例中，抵御图像漂移的最小裕度有所缩小。若将偏移后的裁剪保持超过预测极限一帧，则会排除原始角预算内的所有路径；而在极限时刻释放，则能在全部17个装配体中恢复原有的相机轨迹与针对任一钳体的校正指令。

---

## 348. Upper Bounds on the Number of Nonzero Weights of Repeated-Root Cyclic Codes

**arXiv ID:** 2612.50069 | [PDF](https://arxiv.org/pdf/2612.50069v1)

**作者:** Tingting Wu `[一作]` (Anhui Agricultural University), Xianhong Xie `[通讯]` (Anhui Agricultural University)

**关键词:** `Information Theory`

本文针对 F_q 上长度为 N = p^s n 的重复根循环码（其中 q = p^r 且 s ≥ 1，此时 Frobenius 替换不能置换坐标），推导出了该码不同非零汉明重量个数的两个上界。所采用的方法利用中国剩余定理确定模 N 的唯一单位元 b，满足 b ≡ 1 (mod p^s) 且 b ≡ q (mod n)，由此得到一个乘子，称为典范提升（canonical lift），它使 F_q 上长度为 N 的每个循环码保持稳定。第一个上界将该典范提升添加到由循环移位和非零标量乘法生成的群中，第二个上界则将所有使该码保持稳定的乘子添加到该群中；在这两种情形下，Burnside 引理都将上界的计算归结为求固定子码的维数。对于典范提升，即使 p 整除所诱导的域自同构的阶，一个相对范数和一个截断的 p-adic 赋值也能给出这些维数以及提升障碍的秩的封闭公式；而对于完整的乘子稳定子群，每个初等分量循环的贡献可由一个定义在固定域上、至多有 p^s 列的矩阵的秩算出。对于长度为 2n 的一族二元重复根循环码，提升后的乘子对每个奇数 n ≥ 5 都严格改进了移位加标量的界，而完整的乘子稳定子群当且仅当 2 在模 n 的单位群中不生成该群时才带来进一步的严格改进。

---

## 349. Robust Utility Networks Registration with Powerline Segmentation on Noisy Point Clouds

**arXiv ID:** 2612.50060 | [PDF](https://arxiv.org/pdf/2612.50060v1)

**作者:** Anuja Saini `[一作]` (AiDash), Vishal Jain `[通讯]` (AiDash)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Classification` `Data Synthesis` `Optimization` `Convolutional Neural Network` `Mixture of Experts` `Point Cloud` `Image`

本工作研究如何将航空LiDAR测量所得的架空电力/通信网络数据转化为按杆塔、按导线组织的结构化数字资产记录——这一任务目前仍主要依赖人工完成，耗时费力。所提出的端到端框架通过一个双头ResUNet-FPN在四个栅格化DSM通道（两个类别相关通道与两个类别无关通道）上以单次前向传播重建网络拓扑，并采用一种语义结构化掩码方案ClassificationChannelDropout进行正则化，迫使编码器依赖于分类不变的通路；该掩码在退化输入上使杆塔检测提升+7.1%，而在干净输入上未带来可测量的性能损失。对于每个重建跨内的导线恢复，系统将由合成跨段完全训练得到的PointNet式学习分割器与一条免训练的几何流程（主成分对齐、悬链线拉直、HDBSCAN聚类）相结合，并通过专家混合门控进行路由；随后基于逐点分配结果进行连续悬链线拟合，从而以单行查询方式提取端点高程、弧垂、对地净空、长度及线间间距等属性。在点密度为0.4–193点/平方米、涵盖从干净到退化分类情形的航空LiDAR数据集上，系统取得杆塔检测IOU不低于0.91、拓扑导线检测得分不低于0.92，在共识门控下导线逐点分配精度达99.8%，端点与弧垂属性的平均绝对误差为12–18厘米。

---

## 350. E3G: Efficient 3D Scene Generation via Consistent Equal-Area Panoramic Synthesis

**arXiv ID:** 2612.50051 | [PDF](https://arxiv.org/pdf/2612.50051v1)

**作者:** Zhaopei Han `[一作]` (Beijing University of Posts and Telecommunications), Haomin Liu `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Diffusion model` `Image` `Video`

本文针对生成具有连贯空间结构的真实感三维环境这一挑战，提出了E3G——一个用于高效且空间一致的三维场景生成的框架。给定部分观测的场景和目标相机位姿，E3G直接在所请求的视点处合成稀疏全景图，而非生成稠密的全景视频，因为以往方法在此类任务上计算开销大且容易出现跨视角一致性问题。其核心机制是在圆柱等面积（CEA）网格上对全景图进行联合去噪，该网格在协调跨视角补全的同时避免了中间帧的生成并减少了极区过采样；目标对齐的几何渲染对生成过程加以引导，而CEA-RoPE编码球面关系以保持全景连续性和局部结构。此外，还进一步采用少步蒸馏以在保持跨视角一致性的同时显著加速生成。在室内和室外场景上的实验表明，与视频基线方法相比，该方法具有更高的视觉保真度和跨视角几何一致性，且生成速度显著更快，不过摘要中并未指明具体的基线方法或用于比较的定量指标。

---

## 351. RoboLesson: Closing the Learning Loop for Robot-Use Agents via Adaptive Curricula

**arXiv ID:** 2612.50057 | [PDF](https://arxiv.org/pdf/2612.50057v1)

**作者:** Rongkang Chen `[一作]` (XPENG Robotics), Yixiao Ge `[通讯]` (XPENG Robotics)

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Optimization` `Meta Learning` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Supervised Fine-Tuning` `Multimodality` `Image` `Text` `Benchmark`

本工作聚焦于通过可扩展的交互学习来提升机器人使用型智能体的端到端任务性能，指出尽管仿真可提供可重复的执行与可验证的结果，但在场景搭建、数据生成、训练与评估各环节之间依赖人工协调，效率低下，且固定的训练分布难以匹配不断演变的学习需求。作者提出了 RoboLesson——一个闭环学习系统，将弱点诊断、按需练习供给、模型更新与独立再评估等环节自动串联为完整流水线。在每一轮中，自适应课程利用完整仿真执行的反馈，联合决定哪些场景条件需要更多暴露、以及学生的哪些决策需要纠正性监督；随后系统按需检索、编辑并生成场景，以扩展可执行任务与经参考验证的经验，进而更新模型、在留出任务上重新评估，并在独立的学习任务上运行更新后的智能体，随弱点演变驱动下一轮学习。在作者构建的具身任务集上的实验表明，联合自适应课程在 2B、27B 和 35B 规模的 Qwen 模型上均持续优于静态课程，课程消融实验也证实了相较仅场景变体和仅行为变体的增益。低层任务上的收益可在无直接监督的情况下迁移至高层任务，经过三轮学习，Qwen3.6-35B 的任务成功率从 16.79% 提升至 64.12%，同时保持了强大的通用视觉能力；在外部任务与基准上的进一步提升支持了该方法的通用性。

---

## 352. Hidden Tokenization Tax in Masked Diffusion Language Models

**arXiv ID:** 2612.50054 | [PDF](https://arxiv.org/pdf/2612.50054v1)

**作者:** Ekaterina Alimaskina `[一作]`, Aleksandr Beznosikov `[通讯]`

**关键词:** `Computation and Language` `Generation` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Diffusion model` `Text`

本文研究了在掩码扩散语言模型中（生成过程中会同时揭示多个词元）词元化如何影响词内词元依赖关系。作者将词识别为天然的依赖组，并发现：在置信度、词元间精确距离和解码状态相匹配的条件下，揭示一个词元对其搭档词元的预测损失降低幅度，在词内词元对中要大于跨词词元对。作者指出训练与推理之间存在一个关键的不匹配：训练时，独立掩码常使词只部分可见，模型学会利用这些片段；而在推理时，按置信度排序的预言式重建往往使词要么完全可见、要么完全被掩码，更细粒度的词元化会加剧这种不匹配，并增大并行重建与顺序重建之间的损失差距，其中被忽略的词内条件依赖是该差距的最大组成部分。为解决这一问题，作者测试了一种简单的解码规则，即不鼓励在单步中揭示同一预测词的多个片段；在文本填充实验中，与基于置信度的选择以及相匹配的随机打乱分组相比，该规则提高了多片段词的精确恢复率，并降低了外部语言模型的条件困惑度。这些发现表明，应当对词元化、掩码策略和解码顺序进行协同设计，对多语言模型而言尤其如此。

---

## 353. Teaching LLMs to Know What They Don't Know Before They Try

**arXiv ID:** 2612.50123 | [PDF](https://arxiv.org/pdf/2612.50123v1)

**作者:** Chuang Zhang `[一作]` (Amazon Web Services), Junyi Liu `[通讯]` (Amazon Web Services)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text` `Benchmark`

大语言模型常常给出自信却错误的答案，尤其是在经过强化学习后训练之后，而现有的置信度校准方法要么需要代价高昂的重复采样，要么将置信度估计与答案生成耦合在一起。为解决这一问题，作者提出了基于置信度校准的强化学习框架（RLCC），该训练框架教会大语言模型在生成推理过程的同时输出良好校准的置信度分数，其核心洞察在于：模型能够学会在生成任何解答之前评估自己解决某一问题的可能性，这与人类的直觉判断相类似。该方法引入了组级L1置信度奖励，并被证明是一种恰当评分规则，可保证如实报告置信度即为最优策略。通过对置信度放置位置（答案之前与答案之后）的系统研究，结果表明答案前置置信度所能达到的校准质量可与答案后置置信度相媲美，同时在路由和级联场景中能实现更高效的推理。在两个模型系列（15亿至320亿参数）和六个推理基准上的实验表明，RLCC能够同时提升推理能力与校准效果，相比基础模型使期望校准误差降低最多65%，相比标准强化学习基线降低最多51%。

---

## 354. Asymptotically Optimal Gaussian Bandits with Adaptive Corruption

**arXiv ID:** 2612.50118 | [PDF](https://arxiv.org/pdf/2612.50118v1)

**作者:** Tianyuan Jin `[一作]` (The Hong Kong University of Science and Technology), Hanbin Zhou `[通讯]` (The Hong Kong University of Science and Technology)

**关键词:** `Machine Learning` `Adversarial Attack` `Optimization` `Reinforcement Learning` `Sequential`

本文研究了渐近最优赌博机算法对抗性污染的脆弱性，具体场景为单位方差高斯赌博机，其中对手可在每次行动前引入有界的均值偏移并污染奖励噪声。作者提出了一种任意时刻（anytime）算法，该算法利用每一次比较来选出一个"领导者"臂并决定何时重新考察其他臂，每个臂仅维护四个统计量，且无需预先知晓污染预算，也无需借助单独的鲁棒赌博机算法。对于任意具有唯一最优臂且次优间隙为 Δ_i 的固定实例，其期望遗憾的上界由主项 Σ 2 log T / Δ_i、一个与期望累积污染量 C_T（各轮最大绝对偏移之和）成正比的加性项，以及一个涉及 log log(eT) 的低阶项组成。值得注意的是，期望污染项的系数与间隙大小及臂的个数均无关。作者进一步证明，当最优均值低于上端点且期望累积污染量关于 T 呈次对数增长时，在该对手模型下主项遗憾常数是最优的。

---

## 355. Learning transferable aerodynamic laws across heterogeneous flapping-wing platforms: from simulation to a dynamically scaled robotic wing

**arXiv ID:** 2612.50116 | [PDF](https://arxiv.org/pdf/2612.50116v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics` `Domain Adaptation` `Robotic Intelligence` `Representation Learning` `Supervised Fine-Tuning` `Time Series` `Sequential` `Physics Related`

基于模型的控制、估计与扑翼机器人设计都需要瞬态气动力模型，但在新平台上辨识此类模型需要在受控流体中进行侵入式测力，导致实验数据稀缺而仿真数据充裕。本工作研究了如何将力模型从仿真迁移至一个共享控制物理规律、但在几何构型、流体介质、扑动频率（相差约两个数量级）以及可观测状态上均不相同的物理平台。作者首先在不依赖任何学习模型的情况下证明，空气中的仿真机翼与矿物油中动力学缩比的机械翼机遵循同一无量纲法向力定律，在仅吸收一个标量后形状决定系数 R² 达到 0.95。随后，作者提出一种预测器，将运动学以冲程相位表示，并分解为域私有输入映射、共享定律算子和域私有的双参数输出尺度；仅标定这两个标量即可在目标平台上取得 R² = 0.76，而在 128 条目标轨迹上微调后可提升至 0.96，相比之下仅用目标域训练只能达到 0.87，且该优势在所有测试的随机种子与数据预算下均保持一致。在第二个平台——具有固定运动学的水槽机翼上，微调相比仅用目标域训练带来最高 0.13 的提升。作者进一步证明，特征分布对齐这一主流适配范式在源域与目标域诱导出不同响应分布时与定律共享相冲突，并推导了由此产生的定律失真的 Wasserstein 下界；在对齐方法的大规模扫描中（10⁵ 个模型），观测到的失真始终高于该下界所预测的界值，且该下界能够有效区分那些降低表示间 Wasserstein 距离的惩罚项与那些不能降低的惩罚项。作为负面结论，将攻角折叠为其绝对值的做法会使所有测试的迁移方法失效。

---

## 356. LaMR: Latent Memory for Long-Horizon Recommendation Agents

**arXiv ID:** 2612.50101 | [PDF](https://arxiv.org/pdf/2612.50101v1)

**作者:** Chengliang Liu `[一作]` (The Hong Kong Polytechnic University), Qing Li `[通讯]` (The Hong Kong Polytechnic University)

**关键词:** `Information Retrieval` `Recommendation System` `Computational Efficiency` `Representation Learning` `Recurrent Neural Network` `Transformer` `Large Language Model` `Agentic AI` `Text` `Multimodality` `Sequential` `Benchmark`

基于大语言模型的推荐智能体在长期服务用户的过程中，需反复读取完整交互历史，导致成本不断攀升；而现有的文本记忆方法需借助额外的 LLM 调用重写记忆，不仅生成开销高昂、阻断梯度传播，还会丢失协同信号。连续潜在记忆虽可避免解码，但将其应用于推荐智能体（RecAgent）会面临多模态冷启动写入、固定容量读出稀释以及缺乏文本目标下的长程信用分配等挑战。为此，作者提出 LaMR，将用户记忆维护为固定大小的 LLM 侧隐状态，其写入、更新与读取均无需文本解码。LaMR 引入了语义协同码本（SCC），将热门与冷启动物品映射为共享码空间中的紧凑连续词元；引入循环记忆更新机制（RMU），以单次免生成过程将每个物品块压缩为与请求无关的状态，实现平坦延迟与近乎无损的压缩；采用锚定读取方式，复用 SCC 码空间进行轻量级细粒度检索，并与指令感知的 LLM 推理相结合；同时采用可微分更新，支持链式下一物品预测，从而利用观测到的交互对中间状态进行密集监督。在三个 InstructRec 基准上，LaMR 的 HitRate@1 相比文本记忆智能体最高提升 2.4 倍，同时稳态服务成本最高降低 1247 倍，并以平坦延迟优于全文 LLM 与微调的原始文本读取方法，消融实验也验证了各组件的贡献。

---

## 357. Balancing Accuracy and Efficiency in Time Series Foundation Model Selection

**arXiv ID:** 2612.50098 | [PDF](https://arxiv.org/pdf/2612.50098v1)

**作者:** Bilel Abderrahmane Benziane `[一作]` (Independent Researcher), Xavier Schepler `[通讯]` (Independent Researcher)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Mixture of Experts` `Time Series` `Benchmark`

没有任何单一的时间序列基础模型能在所有序列上都取得最佳的零样本预测效果；虽然从多个候选模型中进行选择或平均其预测结果可以提升精度，但这要求对每次预测都运行全部候选模型，从而使成本随候选模型数量增长。为解决这一问题，作者提出了 CATS（成本感知时间序列选择器），它在任何模型被执行之前，就依据输入序列的特征来决定应运行哪些模型。其置信度机制可在成本与误差之间进行权衡：当选择器具有较高置信度时，仅运行一个模型；否则使用少量模型的平均预测。选择器所采用的特征经过审慎筛选，以计算时间为考量，仅保留那些收益足以抵消其开销的特征；并且选择器仅在合成序列上训练，从而避免了需要针对新序列反复进行的训练开销。在使用相同候选模型池的条件下，于 GIFT-Eval 和 fev-bench 上与 TimeRouter 的对比评估表明，CATS 在 CRPS（GIFT-Eval）和 MASE（fev-bench）上优于 TimeRouter，在其余指标上与已发表的选择器方法持平，且运行时间相对较低；值得注意的是，即便仅在合成数据上训练，CATS 在两个基准上仍能与 TimeRouter 保持竞争力。

---

## 358. Safety Certificates for Systems with Memory: Applications to Fractional-Order Dynamics

**arXiv ID:** 2612.50062 | [PDF](https://arxiv.org/pdf/2612.50062v1)

**作者:** Xiaole Zhang `[一作]` (University of Southern California), Yorie Nakahira `[通讯]` (Carnegie Mellon University)

**关键词:** `Machine Learning` `Optimization` `Stochastic Differential Equation` `Physics Related`

为应对具有长程记忆的随机系统安全性认证难题——该类系统的未来风险依赖于完整的状态历史，而在无法获取无限历史时现有基于马尔可夫性的认证方法将失效——本文提出了一个仅利用有限历史信息即可量化风险并确保安全的框架。作者引入了一种类贝尔曼逆向递推方法，利用有限记忆表示构造值函数与动作值函数的下界（进而得到长期风险的下界），并推导出控制动作的约束条件，在保证长期安全的同时确保持续可行性。通过将离线计算得到的下界与这些动作约束相结合，所得的在线安全认证在每一个决策步都能保持非空的已认证动作集合。该框架被应用于随机分数阶动力系统，其长程记忆特性使得现有基于马尔可夫性的风险评估与安全认证技术无法适用。数值仿真验证了所提方法的有效性，并与现有技术进行了对比。

---

## 359. Auditing Human-AI Agreement in E-Commerce Evaluation

**arXiv ID:** 2612.50085 | [PDF](https://arxiv.org/pdf/2612.50085v1)

**作者:** Chang Xu `[一作]`, Eunsun Kim `[通讯]`

**关键词:** `Information Retrieval` `Classification` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Tabular` `Benchmark`

电子商务领域的研究者日益频繁地使用大语言模型来判断商品是否与购物者的搜索相匹配，并对账单请求等记录进行分类，但当前的比较方法——要么将人工评分与模型评分合并为单一的一致性得分，要么将模型与人工多数投票结果进行比较——都无法回答"模型与单个评分者的一致性是否达到两个人之间相互一致的程度"这一问题。作者证明，在一个原本未作改动的人工评分小组中，为每个条目增加一个模型评分，即使模型的直接匹配率高于或低于人际一致率，合并后的Fleiss' kappa值也可能保持不变，这意味着合并统计量会掩盖一致性方面具有实际意义的差异。针对某账单基准任务，他们利用已发表的kappa值和公开的人工标注频率来界定直接一致性，前提是每个测试记录上合并得分都是在原有的五位人工评分基础上增加一个模型评分。另外，在一项商品搜索研究中，某些模型配置在与多数投票结果比较时超过了该研究中固定的人际一致性基线，但在与个体评分比较时则未超过，这说明比较对象的选择可能使关于模型性能的结论发生逆转。作者建议在同一批条目上同时报告模型—人工匹配率和人工—人工匹配率，并附上人工与模型的标签频率，以使一致性评估更加透明和易于解读。

---

## 360. Radar2Cam: 4D-Radar-to-Camera Image Generation with Detector Consistency and Camera-Plane Radar Tokens

**arXiv ID:** 2612.50074 | [PDF](https://arxiv.org/pdf/2612.50074v1)

**作者:** Yumin Han `[一作]` (Korea University), Dong-Hee Paek `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Data Synthesis` `Autonomous Driving` `Object Detection` `Computational Efficiency` `Convolutional Neural Network` `Image` `Point Cloud` `Multimodality`

摄像头在夜间和恶劣天气下会丢失车辆目标，而4D成像雷达可持续测量，但其稀疏点云对人类操作员或基于摄像头的模型而言并不直观。为解决这一问题，Radar2Cam通过稀疏三维编码器保留高度信息，利用传感器标定将每个有效体素投影为相机平面token，并按栅格单元对这些token进行融合，从4D雷达生成相机平面图像，其参数量仅为投影栅格化U-Net的28%。一项关键贡献是通过雷达门控的检测器一致性损失，将可检测性纳入训练目标；该损失仅在训练阶段使用，要求一个冻结的检测器在生成的图像中找出雷达实际观测到的车辆。在K-Radar数据集上按序列不相交划分的高速公路测试集中，该损失使冻结评估器的车辆召回率对Radar2Cam从0.067提升至0.113，对栅格化U-Net从0.067提升至0.094，且即便检测器与训练过程不共享任何权重、并在假正例率匹配的条件下依然如此。该增益与实测雷达数据相关联：使用来自另一序列的雷达时，召回率不受该损失影响；而当仅移除车辆上的雷达点时，召回率降至0.011。当该损失同时应用于两种生成器时，Radar2Cam生成的图像更接近真实图像（LPIPS为0.315，而栅格化U-Net为0.411），在夜间序列中召回率约为后者的两倍（0.179对0.088），而在白天的召回率则相当。

---

## 361. Turning Disagreement Into Supervision: Clipped-Token Suppression in On-Policy Self-Distillation

**arXiv ID:** 2612.50068 | [PDF](https://arxiv.org/pdf/2612.50068v1)

**作者:** Yuan Lei `[一作]` (University of Chinese Academy of Sciences), Ke Lu `[通讯]` (University of Chinese Academy of Sciences)

**关键词:** `Computation and Language` `Knowledge Distillation` `Optimization` `Transformer` `Large Language Model` `Text`

本文研究了在教师模型无法获得特权参考解答的情况下，同策略自蒸馏（on-policy self-distillation, OPSD）如何提升学生模型，并提出逐点裁剪（pointwise clipping）作为一种将师生分歧转化为有效监督信号的机制。作者将裁剪后的更新分解为两个组成部分——被裁剪词元的抑制（suppression）与在其余词元间的偏好匹配（preference matching），并发现抑制是主导因素：在带中性文本的 Shortest Path 任务上，仅在其他被掩码位置恢复抑制可使 Qwen3-4B-Instruct-2507 的准确率提升 8.4 个百分点，而仅做偏好匹配只带来 0.5 个百分点的提升，这表明抑制恢复了裁剪所带来的大部分早期收益。在理论上，作者证明学生模型的熵在每个位置上界定了抑制强度，词元级分析进一步确认抑制集中于高熵位置，且教师预测同时指导了更新的位置与方向；对简化后的 top-token 更新进行重新定位或反向操作会降低准确率。在实验上，跨三个程序性任务，参考解答在裁剪条件下相比中性文本并未表现出一致优势，而抑制在全部三个程序性任务以及竞赛数学任务上相较掩码均带来收益，并在 OLMo-3-7B-Think 上观察到类似趋势。总体而言，这些发现表明，逐点裁剪能够通过被裁剪词元的抑制，将局部的师生分歧转化为有效的监督信号，而无论是否提供参考解答。

---

## 362. Protecting Private Operational Policies in External AI Services

**arXiv ID:** 2612.50064 | [PDF](https://arxiv.org/pdf/2612.50064v1)

**作者:** Lingxuan Shao `[一作]` `[通讯]` (Fudan University), Lingxuan Shao (Fudan University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Text`

本文探讨"私有运营策略窃取"问题：外部AI服务供应商可利用选择记录（即用户最终采纳了哪个候选输出的日志）反向推导出用户未公开的运营规则、长周期项目经验、审美判断以及组织性专有知识，进而将其复用并作为模型能力商业化。作者提出一种用户侧去标签化防御方案：每一次请求都是独立、匿名的API调用，仅携带当前文档与任务约束，不含稳定的用户标识符或跨记录关联元数据；外部AI返回四个候选结果，由用户在本地完成选择，选择标签与私有规则均不上传，但作者承认多轮工作状态与候选特征仍可能隐式编码此前的选择。在以单一供应商为攻击方、单一模拟目标用户的实验中，他们在320次独立确认性请求（每种条件仅运行一次）上比较了八种无标签攻击条件，另有一项单独报告的越界压力测试，即供应商先从无防御用户处学习；有效性以G来评估，G定义为无防御真实标签参考基线与最强无标签攻击之间的差距。阳性对照在两项主要指标上均有改善，但结果喜忧参半：在AUC上最强无标签攻击低于无防御参考基线，而在MCC上两者基本持平。作者据此认为，去标签化削弱了策略的排序信号，但尚未在分类决策上形成稳定的差距，表明该防御前景可期但尚不充分。

---

## 363. TTT-Scene: Persistent Scene Memory for Real-Time Interactive 4D Scene Generation

**arXiv ID:** 2612.50049 | [PDF](https://arxiv.org/pdf/2612.50049v1)

**作者:** YiPeng Chen `[一作]` (State Key Laboratory of CAD and CG, Zhejiang University), Haomin Liu `[通讯]` (InSpatio)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Retrieval-Augmented Generation` `Diffusion model` `World Model` `Image` `Video` `Benchmark`

本工作研究了基于参考图像或视频进行实时交互式4D场景生成的难题：当相机移开后再返回时，需要持久化的场景记忆来保持已生成内容的一致性，因为即便可以获取相关的历史观测，现有的记忆机制在重访时仍会改变先前生成的物体、布局与外观。作者提出了TTT-Scene，将持久化的测试时训练（TTT）状态与基于检索的历史注意力相结合：TTT以固定大小的状态持续累积场景信息，而历史注意力在由相机视锥覆盖范围决定的固定预算下检索先前生成的帧，两条通路在生成器的每一层共同优化特征。借助四步蒸馏，TTT-Scene能够以参考图像或视频为条件，实现对静态与动态场景的实时探索；保存的TTT状态与生成帧可支持后续重访，并可在多个用户之间共享，从而对同一场景进行独立探索。在基于RealEstate10K测试集划分、包含三类相机轨迹构建的场景重访基准上，TTT-Scene在全部四项重访一致性综合指标上均优于所评估的十个基线方法，且受控消融实验验证了其记忆设计的有效性。

---

## 364. Activation Programming for Reasoning Repair in Language Models

**arXiv ID:** 2612.50108 | [PDF](https://arxiv.org/pdf/2612.50108v1)

**作者:** Hongliang Liu `[一作]`, Tung-Ling Li `[通讯]` (Crusoe AI)

**关键词:** `Computation and Language` `Explainability and Interpretability` `AI Code Assistant` `Transformer` `Large Language Model` `Text`

本文研究了语言模型中反复出现的推理错误问题——即模型在每个输入上都需要一个不同的词元——并提出了激活编程（Activation Programming，AP）方法：该方法利用输出扰动探测（Output Perturbation Probing），依据两个候选词元之后神经元激活值的差异对神经元进行排序，并以 logit 差值的梯度作为权重，随后在前一个位置上施加带符号的偏移量，从而在冻结模型做出选择之前对其进行干预。在 48 个新的 SQL 模式上，八个固定偏移量将 Qwen2.5-Coder 的正确查询数从 7 个提升到 16 个，而直接提供所需词元时为 17 个。为考察这一编辑在模型做出选择之后改变了什么，作者对每个候选结果分别在有编辑和无编辑的条件下进行重放；在 240 个新的 Tulu SQL 请求上，复制 AP 的换行符复现了 59 处修复中的 21 处，而提供单个"逗号加换行"词元则复现了 54 处，并使正确查询总数达到 165 个，与 AP 的 167 个十分接近。在另一项针对 240 道 MATH 问题的稠密引导（dense steering）研究中，同时测试原生开头与被引导的开头，使检测到评分变化的题目数量从 44 道增加到 72 道。

---

## 365. KalmanAgent: Prediction and Update for Autonomous Dynamic Robotic Manipulation

**arXiv ID:** 2612.50234 | [PDF](https://arxiv.org/pdf/2612.50234v1)

**作者:** Qijin Song `[一作]` (ShanghaiTech University), Weibang Bai `[通讯]` (ShanghaiTech University)

**关键词:** `Robotics` `Robotic Intelligence` `Object Tracking` `Optimization` `Agentic AI` `Time Series` `Sequential` `Physics Related`

机器人智能体抓取运动目标时面临端到端延迟的难题：在感知、推理与执行过程中目标仍在持续运动，因此基于过期观测所规划的抓取往往失败，而智能体必须决定何时获取额外观测、何时果断执行拦截。KalmanAgent 是一个无需训练的框架，它通过两种互补机制将卡尔曼滤波的"预测—更新"原理适配到冻结的通用智能体上：一是在模型更新之前，用新鲜观测对已保存的预测进行校验的独立检查机制；二是根据预测不确定性调节观测频率的自适应采样机制。在涵盖 16 种运动速度条件的连续物理仿真实验中，该框架相较于强基线智能体取得了显著的性能提升，消融实验进一步证实独立检查与自适应采样两者均有贡献，且在目标速度较高时提升幅度最大。在四足机械臂上的真实世界验证进一步表明该方法可在物理硬件上运行。

---

## 366. Winclave: Cross-Process SGX Enclave Hijacking

**arXiv ID:** 2612.50219 | [PDF](https://arxiv.org/pdf/2612.50219v1)

**作者:** Zev Levy-Stevenson `[一作]` (Ben-Gurion University of the Negev), Mordechai Guri `[通讯]` (Ben-Gurion University of the Negev)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack`

本文研究了 Windows 中一项尚未被充分探讨的安全隐患：在另一进程的地址空间中创建 Intel SGX enclave（安全区域）的能力，并据此提出了 Winclave——一种利用跨进程 enclave 创建机制、将合法 enclave 的执行重定向至攻击者所控制 enclave 的进程劫持技术。与传统的 Windows 进程注入方法不同，Winclave 通过破坏可写的 SGX SDK 元数据，无需创建远程线程或注入 DLL，从而在受害者执行合法的 enclave 入口时，将执行流悄然重定向到攻击者的 enclave，随后可利用先前已提出的 enclave 原语操纵宿主执行。作者针对基于 Intel SDK 和 Open Enclave SDK 构建的应用实现了概念验证攻击，并利用 Sysmon 与 ETW 遥测数据与既有进程注入技术进行对比，结果表明 Winclave 在达成相同目标的同时，产生的常见监控事件显著更少。作者还分析了现有针对恶意 enclave 的防御手段，并提出 SGXProxy 缓解方案：通过经由一个代理 enclave 进入恶意 enclave，将其限制在受控范围内，以适度的运行时开销显著缩减攻击面。

---

## 367. ARMS: Alarm-triggered Routing with Matched Supervision for Frozen Vision-Language-Action Policies

**arXiv ID:** 2612.50263 | [PDF](https://arxiv.org/pdf/2612.50263v1)

**作者:** Jianyu Chen `[一作]` (Harbin Institute of Technology), Jingyong Su `[通讯]` (Harbin Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Anomaly Detection` `Retrieval` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Large Language Model` `Retrieval-Augmented Generation` `Mixture of Experts` `Multimodality` `Sequential` `Benchmark`

冻结的视觉-语言-动作（VLA）策略在操作回滚（rollout）的不同阶段可展现出互补优势，但某种失败配置可能同时挑战多个策略，从而使它们之间的简单交接失效。ARMS（由告警触发的匹配监督路由）背后的核心洞见在于：在纠正性干预实际产生的恢复后状态处对候选策略进行比较，而非在失败发生的那一刻进行比较。ARMS 将有界的基于 VLM 的恢复与匹配的反事实监督相结合，从而在冻结的 VLA 策略之间进行路由：一种名为 SAFER-accel 的联合失败告警机制可在执行过程中检测即将发生的失败，并触发特定记忆增强 GPT（SMAG）恢复模块，该模块在固定的 GPT 分块预算下，将数值化的末端执行器纠正建立在分层检索的演示样例之上。为选择下一个 VLA 策略，系统训练了一个双头增益路由器，其训练数据为从相同的恢复后状态分叉出的重复保留与切换延续片段，从而能够在同一恢复实现下比较候选策略。在 RoboCasa365 上的 2,500 次回滚以及 LIBERO-Pro 上的 2,000 次回滚中，ARMS 取得了 52.44% 和 58.70% 的合并成功率，分别比最强的单一 VLA 高出 6.84 和 4.95 个百分点，比初始归属者基线高出 12.40 和 12.55 个百分点。在一个采用基于进度的恢复后路由的双臂人形机器人部署中，该系统在三项真实世界任务上达到 71.67% 的成功率，分别超过独立的 π₀.₅ 和 π₀ 达 5.00 和 10.00 个百分点。

---

## 368. EvoCost: Cost-Effective Agents via Harness Self-Evolution

**arXiv ID:** 2612.50163 | [PDF](https://arxiv.org/pdf/2612.50163v1)

**作者:** Meihao Fan `[一作]` (Renmin University of China), Xiaoyong Du `[通讯]` (Renmin University of China)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

大型语言模型智能体在需要长交互轨迹的复杂任务上可能产生高昂的推理成本，而现有的成本节约方法（如压缩累积的历史记录或控制执行终止）并未改变产生不必要交互的根本行为。为解决这一问题，本文提出了EvoCost框架，它是一种面向成本效益的执行框架（harness）自演化方法，能够从执行经验中学习，在保持任务性能的同时减少未来运行中的不必要交互。该方法首先进行成本节约机会发现，通过重建执行依赖关系并结合执行结果，识别出可以安全跳过、合并、批处理或重定向的交互；随后进行经过验证的框架演化，将这些机会转化为可复用的框架编辑，并仅保留那些在满足分阶段任务性能要求的同时降低推理成本的更新。在四个基准测试和三种模型骨干网络（共12种设置）上的评估表明，EvoCost在全部12种设置中均降低了相对于原始框架的推理成本，平均降幅为22.7%，同时在其中10种设置中提升或保持了任务性能。这些结果表明，框架自演化为实现更具成本效益的智能体执行提供了一条切实可行的路径。

---

## 369. Cross-modal drifting

**arXiv ID:** 2612.50266 | [PDF](https://arxiv.org/pdf/2612.50266v1)

**作者:** Felipe Colombelli `[一作]` (KTH Royal Institute of Technology), Gisele Miranda `[通讯]` (KTH Royal Institute of Technology)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Representation Learning` `Multimodality` `Biomedical Data` `Benchmark`

从配对模态中学习条件分布是困难的，因为每个源观测只有一个已观测到的目标，而将该单一配对目标作为经验目标所指定的是一个点质量，而非总体条件分布。为解决这一问题，作者提出了跨模态漂移（cross-modal drifting，CMD）框架，该框架利用邻近源观测的配对目标构造条件目标代理，并按其在源空间中的邻近程度进行加权，并通过漂移场训练生成器以匹配该代理。作者评估了原始漂移场和核梯度漂移场两种形式，并可选择利用局部目标空间协方差对代理进行平滑处理；所得生成器在单次网络前向评估中即可生成每个样本，推理时无需邻域检索。在生物学基准数据集上，CMD 的各个变体在所评估方法中取得了最低的平均能量分数（Energy Score），不过最优的漂移场形式取决于具体数据集。组件消融实验支持了所提出的条件代理的有效性，并且在多数设置下也支持局部协方差平滑的有效性。

---

## 370. Bool-SPLADE: Expanding the Logical Expressivity of Learned Sparse Retrieval

**arXiv ID:** 2612.50164 | [PDF](https://arxiv.org/pdf/2612.50164v1)

**作者:** Hua Chen `[一作]` (Ant Group), Ruoxuan Li `[通讯]` (East China Normal University)

**关键词:** `Information Retrieval` `Retrieval` `Computational Efficiency` `Transformer` `Retrieval-Augmented Generation` `Text` `Benchmark`

学习到的稀疏检索器通过单次点积为每个文档打分，使得冻结索引中的逻辑结构未被利用。作者证明，当对 k 项需求的唯一完全匹配是 k 个部分匹配的均值时，单次点积无法将其排在首位，而对每项需求分别打分并采用软合取（soft conjunction）则可以；类似地，对于 (A∧B)∨(C∧D) 这类析取查询，对各分支取最大值能够区分有效匹配与交叉匹配，而单次点积无法使其超越。Bool-SPLADE 通过一次冻结编码器的前向传播，采用边际优先（marginal-edge-first）解码来解析需求、可选项与排除项，将并行选项扩展为分支，通过每个分支一次带符号点积检索候选文档，并对每项需求分别打分，从而解决上述局限。在 LIMIT+ 上跨九种冻结骨干模型（66M–8B 参数）的实验中，结构化执行使全部 9/9 个骨干模型均获提升（平均 nDCG@10 从 0.434 升至 0.475），将 top-1 否定违反率从 6.0% 降至 1.0%，并使极性对提升 +6.5 个百分点。固定解析的隔离实验证实了两种机制各自独立有效：分支取最大值在 9/9 个骨干模型上优于线性求和（+0.101），软合取重排在三方合取场景下使 8/9 个骨干模型获得提升（0.578 升至 0.651，+0.073；总体 +0.005）。在涵盖 4 个领域的 X-BENCH 评测（117 万文档）中，纯神经网络解析比正则规则高出 +7.92 个百分点（9/9 个骨干模型），比语料对齐的 BIO 标注高出 +1.75 个百分点（8/9 个骨干模型），同时在 ExcluIR-90K 上于全部 9 个骨干模型中匹配或超过 BIO，并在全部 9 个骨干模型上优于正则规则。

---

## 371. A new theory of projection for Cylindrical Algebraic Decomposition

**arXiv ID:** 2612.50248 | [PDF](https://arxiv.org/pdf/2612.50248v1)

**作者:** Lucas Michel `[一作]` (University of Liège), Pierre Mathonet `[通讯]` (University of Liège)

**关键词:** `Symbolic Computation` `Optimization`

本文基于受限序（restricted order）的概念，为圆柱代数分解（CAD）发展了一种新的理论框架，由此得到的投影结果比 McCallum 首创的基于序的方法更强。作者将这些改进的投影结果定位为 CAD 方法进一步发展的基础。

---

## 372. ZYT-MoBoT-0.5: A Generalist Robot Mobility System

**arXiv ID:** 2612.50262 | [PDF](https://arxiv.org/pdf/2612.50262v1)

**作者:** ZYT AI Team `[一作]`, Xiaozhi Chen `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Autonomous Driving` `Transformer` `Vision Language Model` `Agentic AI` `Supervised Fine-Tuning` `Multimodality`

近年来，视觉-语言模型的进展推动了具身导航任务（如指令遵循与物体搜索）的发展，但专用的导航模型在应对复杂请求、长时程任务规划以及向新环境的泛化方面仍存在困难。为了解决这些局限，作者提出了MoBoT智能体系统，通过增强大模型的空间理解与具身推理能力，将通用智能体的推理、规划和工具使用能力从数字世界扩展到物理世界。在该系统中，一个移动智能体将空间推理与实时运动控制相结合，以实现自主的长时程导航，而一个通用智能体则可在需要时调用外部工具来获取与任务相关的信息。作者为移动智能体角色训练了两个视觉-语言模型——MoBoT 0.5 Flash与MoBoT 0.5 Lite，二者均可独立完成导航，也可在长时程任务中协同工作。其训练流程包括：一个包含约一万个室内外场景并具备交互特性的仿真库、面向不同机器人形态生成导航轨迹，以及补充从网络来源获取的样本，并在导航数据、空间推理数据和驾驶数据上进行联合训练。作者报告称，MoBoT 0.5在多个导航基准上取得了领先结果，兼具较高的成功率与较低的推理成本，并在真实世界的分布外任务中表现出较强的泛化能力。

---

## 373. Computing with Simple Purely Catalytic P Systems with Two Catalysts

**arXiv ID:** 2612.50231 | [PDF](https://arxiv.org/pdf/2612.50231v1)

**作者:** Rudolf Freund `[一作]` (TU Wien), Sergiu Ivanov `[通讯]` (Universite Paris-Saclay)

**关键词:** `Formal Languages and Automata Theory`

本文研究了简单纯催化P系统——即仅含单个膜区域、恰好有两个催化剂并以最大并行推导模式运行的系统——作为计算装置的能力，其中输入由表示输入向量的输入对象的重数编码，输出由停机计算结束时终止符对象的重数给出。作者证明，对于所有维数 d 和 k，N^d 中输入向量与 N^k 中输出向量之间的任何递归可枚举关系均可由此类系统计算，因而每个部分递归函数也均可被计算。作为特例，无论向量维数如何，两个催化剂即足以接受或生成每个递归可枚举的向量集。证明通过直接模拟寄存器机器来完成，每条指令的步数被线性地界定为输入规模加上已执行指令数；其关键机制在于，不同类型的对象通过它们需要使用两个催化剂的先后顺序加以区分，每一类对象在平面上沿各自的几何路径行进，最终汇聚到同一点。

---

## 374. Beyond Task Routing: Conditional Feasible Motion Families for Humanoid Locomotion

**arXiv ID:** 2612.50214 | [PDF](https://arxiv.org/pdf/2612.50214v1)

**作者:** Xiaoyu Xu `[一作]` `[通讯]` (Shandong University), Xiaoyu Xu (Shandong University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Sequential` `Time Series`

本文研究了人形机器人在山地及不平坦地形上行走所面临的挑战：一次能够跨过某一台阶的摆动，可能导致机器人无法到达下一个落脚点。作者提出了一种基于学习的框架，该框架依据动作对后续支撑的预测效果来选择动作，并引入了"条件可行动作族"的概念，用以刻画在给定机体状态、地形几何与指令的条件下，哪些闭环轨迹能够完成一条路径。文中采用坐标条件化监督，在策略迁移过程中保留不同的摆动行为；在成对执行数据上训练的选择器利用深度信息和本体感受历史，预测哪一种摆动或专家策略能够在越过障碍后维持行走。在仿真中，作者表明改变接近速度会反转同一地形上成功的摆动方式，而侧向足部放置能够恢复仅靠改变摆动幅度无法恢复的路径。在户外实验中，借助在线摆动选择与预设的专家切换机制，一台宇树G1机器人成功上下了泰山的台阶，通过了高低不平的石阶，并 traversed 了铺装坡道。这些结果共同凸显了在不平坦地形导航中选择动作时预判触地后稳定性的重要性。

---

## 375. Backstop First: Empirical Failure Modes of Reasoning-DoS Defenses and the Role of Deterministic Caps

**arXiv ID:** 2612.50211 | [PDF](https://arxiv.org/pdf/2612.50211v1)

**作者:** Chao Pan `[一作]` `[通讯]` (Southern University of Science and Technology), Chao Pan (Southern University of Science and Technology)

**关键词:** `Cryptography and Security` `Computational Efficiency` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

大型推理模型（LRM）通过扩展的思维链求解复杂问题，但可变长度解码使推理服务系统暴露于"推理拒绝服务"（Reasoning-DoS）攻击之下：仅凭提示词输入即可膨胀令牌用量并阻塞并发批次。现有的缓解手段涵盖六种范式——提前退出监测器、推理前路由与提示词审计、外部轨迹审计器、激活引导、长度感知对齐以及确定性思考预算——但在已部署确定性上限的情况下，启发式监测器究竟带来何种增益，以及独立方案为何在攻击下失效，仍不明确。作者基于两个模型家族的三款开放权重LRM，确立了"兜底优先"（Backstop-First）设计原则：首先通过确定性思考上限与专用的答案预留额度界定单请求最坏情况输出，随后在上限内部加入轻量级启发式监测器，且仅将其用于效率优化。在静态攻击与自适应攻击下，独立监测器仍会允许严重的满预算耗尽，而确定性封顶从构造上保证零满预算耗尽，将零探测静态批次的延迟相比满预算关闭降低最多2.13倍，在保持较强良性效用的同时，以有界的成本代价换取困难解码提示下受攻击准确率的下降。在上限范围内，词法类与共识类监测器可在不损失准确率的情况下节省令牌，而基于反思的中断机制会损害良性准确率，双区间回弹插件则能抑制易感模型上的次上限诱骗现象。作者通过针对性的跨范式诊断，分离出所评估独立防御的四种经验性失效模式，并通过多视野消融实验给出了实用的部署默认配置。

---

## 376. Breaking the sorting barrier for shortest hyperpaths

**arXiv ID:** 2612.50160 | [PDF](https://arxiv.org/pdf/2612.50160v1)

**作者:** Jyun-An Chen `[一作]`, Po-Jui Chen `[通讯]`

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究有向超图中从源点出发计算每个顶点的最优（最廉价）推导的问题，该问题是 Knuth 的语法问题（grammar problem）的可加情形，并包含单源最短路问题作为特例。Knuth 曾证明 Dijkstra 算法可以推广到这一情形，对 n 个顶点、超边总规模为 ‖H‖ 的超图给出 O(‖H‖ + n log n) 的运行时间。受 Duan、Mao、Mao、Shu 和 Yin 近期提出的有向图无排序算法（后被 Duan、Mao、Shu 和 Yin 进一步改进）的启发，作者将该方法推广到超图，在比较-加法模型下（对权值和推导规模计数器采用单位代价算术运算），对无孤立顶点的超图给出了 O(‖H‖ √(log ‖H‖ log log ‖H‖)) 时间的确定性算法。这一界与稀疏图改进算法的界相吻合，并且当 ‖H‖ = o(n √(log n / log log n)) 时快于 Knuth 的算法。关键的证明难点在于：最短路树为每个顶点指定唯一的双亲，而最优推导中一个顶点可能拥有多个双亲；作者围绕"某顶点的双亲中最后被完成的那个双亲能看到其余所有双亲的最终状态"这一观察重构了正确性证明，并给出了适用于推导树的破平局规则。

---

## 377. Cache Complete Cone Prefill for Local-Attention Decoders

**arXiv ID:** 2612.50232 | [PDF](https://arxiv.org/pdf/2612.50232v1)

**作者:** Zhaoyun Chen `[一作]` (National University of Singapore), Xianquan Yan `[通讯]` (National University of Singapore)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

本文关注局部注意力解码器模型的预填充（prefill）阶段，其中对提示词（prompt）的部分计算并不影响下一个词元或任何后续输出，却仍被执行。作者提出 Cache Complete Cone Prefill（C3P），一种无需训练、无需校准的加速方法，它保留预训练权重和原生解码接口。C3P 的机制是从所请求的 logits 以及后续解码步骤所需的缓存状态出发反向追踪依赖关系，然后仅执行由此得到的计算锥（computational cone）。作者证明该方法在实数算术下能够精确复现输出，并且在仅删除原有运算的调度方案中是最小化的，同时推导出了闭式表达式，用以刻画在给定提示词长度、注意力窗口大小和模型深度的条件下每一层必须处理的词元位置数量。在实验方面，在 A100 GPU 上，相对于已采用末层切片（final-layer slicing）的 FlashAttention-2 基线，C3P 将 BF16 精度下 Mistral-7B 的预填充延迟最多降低 10.6%，且该收益在 vLLM 推理服务引擎中依然保持；该方法同样适用于包含专家混合（mixture-of-experts）架构的混合模型，其节省量随提示词长度增长而增加。作者进一步研究了精确方法能否通过以另一种形式存储缓存状态来减少计算量，并给出了在何种条件下计算锥输入中的信息不可被丢弃。

---

## 378. Learn Beyond Shortcuts, Teach With Selectivity: Multi-Omics Privileged Learning for Multitask Precision Oncology in Breast Cancer

**arXiv ID:** 2612.50210 | [PDF](https://arxiv.org/pdf/2612.50210v1)

**作者:** Yufeng Jiang `[一作]`, Jing Cai `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Knowledge Distillation` `Representation Learning` `Domain Adaptation` `Mixture of Experts` `Image` `Multimodality` `Biomedical Data` `Magnetic Resonance Imaging`

本研究旨在解决从常规可获取的治疗前DCE-MRI提升乳腺癌精准肿瘤学预测能力的难题，通过利用配对多组学数据并借助"利用特权信息学习"（LUPI）范式实现；作者指出，现有LUPI方法隐含地假定教师精度越高则可教性越好，且往往不加区分地迁移知识——其中包括无法从影像中恢复的组学独有信号、跨任务干扰，以及因样本内乐观偏差而被放大的患者特异性误差。为此，作者提出了多组学选择性教学（MOST）框架，这是一个多任务学习框架，建立在三个机制之上：显著性正则化教师（SRT），通过显著性引导的一致性损失抑制捷径学习；信息瓶颈混合专家（IB-MoE），用于分离DCE-MRI可预测的表征并将其路由至各预测终点；以及交叉拟合的半参数间隔校准门控（SMG），利用留出集上的教师可靠性与学生-教师间隔对每位患者及各终点进行监督门控。该模型在一个美国多中心试验队列上开发，并在来自美国和中国的六个外部队列上进行评估，单一的MOST学生模型优于14种仅使用DCE-MRI的基线方法，将六个终点的均值从最先进方法CLAT的0.663提升至0.793，其中显著的提升包括病理完全缓解AUC从0.715提升至0.830，以及远处复发无生存C指数从0.522提升至0.719。消融实验结果表明：仅使用SRT即可将学生模型均值从0.754提升至0.793；随机掩码虽然实际降低了教师精度（平均AUC从0.862降至0.837），却仍将学生模型提升至0.768；交叉拟合SMG优于样本内门控（0.793对0.733）。这些结果共同表明，有效的特权信息蒸馏取决于"广泛学习、选择性教学"，而不仅仅取决于教师精度。

---

## 379. TwinRecon: Unposed Generative Reconstruction via Coupled Shape-Pointmap Diffusion

**arXiv ID:** 2612.50274 | [PDF](https://arxiv.org/pdf/2612.50274v1)

**作者:** Jinjian Zhao `[一作]` (School of Science and Engineering, Chinese University of Hong Kong, Shenzhen), Xiaoguang Han `[通讯]` (School of Science and Engineering, Chinese University of Hong Kong, Shenzhen)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Depth Estimation` `Optimization` `Transformer` `Diffusion model` `Image` `Point Cloud` `Multimodality` `Benchmark`

本文研究了从稀疏、无位姿的多视角图像中重建三维物体的难题，该问题要求精确恢复相机位姿并补全未被观测的区域。现有的混合式流程虽然以逐前馈重建器的特征作为三维扩散模型的条件输入，但将稠密的二维—三维对应关系视为彼此解耦的静态条件，从而导致坐标不一致以及脆弱的多阶段对齐问题。为克服上述不足，作者提出了TwinRecon，一种生成式框架，将稀疏无位姿的三维重建重新表述为在共享规范空间内对三维规范几何与稠密像素对齐点图进行联合扩散的过程，并通过具有共享自注意力和模态特定条件调制机制的双分支扩散Transformer加以实现。在去噪过程中，点图将几何锚定到局部的像素级证据上，而全局三维几何先验则强制保证结构连贯性与跨视角一致性，这种耦合演化过程可通过标准的PnP优化获得稳健的相机位姿恢复。在OmniObject3D和Dora-bench上的实验表明，TwinRecon在几何保真度和位姿精度两方面均取得了当前最优的结果，且所生成的点图还可作为稳健的基础表示，用于纹理烘焙以及从真实场景中输入进行实例级场景组合等下游任务。

---

## 380. Maximal Clique Enumeration with Delay Depending Only on the Degeneracy

**arXiv ID:** 2612.50245 | [PDF](https://arxiv.org/pdf/2612.50245v1)

**作者:** George Manoussakis `[一作]` `[通讯]` (Université de Versailles Saint-Quentin-en-Yvelines), George Manoussakis (Université de Versailles Saint-Quentin-en-Yvelines)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

本文研究在退化度为 k 的图中枚举所有极大团的问题，其中退化度定义为使得每个子图都包含一个度数至多为 k 的顶点的最小整数。Manoussakis（2019）曾给出一个算法，将图划分为 n 个规模至多为 k+1 个顶点的诱导子图并依次扫描，其枚举时间仅依赖于 k，但他未确定相邻输出之间的延迟是否为多项式时间，并猜测该延迟为 O(αq)，其中 α 为极大团的数量，q 为最大团的规模。作者证实该猜测是正确的，并且在至多相差一次内部枚举器调用的开销下是紧的：对每个 k ≥ 2，他们构造了连通的 k-退化图，其上存在某种退化序使得扫描过程中有 Θ(αq) 个连续子图不产生任何输出。然而，这一障碍是可以消除的——作者证明了在执行过程中的每一时刻（而不仅是在结束时）都成立的两个不等式，表明已花费的时间至多为 k 的某个函数乘以已输出的团数。利用这一性质，他们表明可以将团保存在队列中，并使用 Uno（2003）的方法以稳定的速率释放，从而在算法本就已使用的 O(αq) 空间下实现 poly(k) 的延迟。据作者所知，这是第一个延迟仅由退化度界定的极大团枚举算法。

---

## 381. Safety $\times$ Security: AgentS$^2$Range for Evaluating Long-Horizon Cyber Attacks on Agent-based Systems

**arXiv ID:** 2612.50228 | [PDF](https://arxiv.org/pdf/2612.50228v1)

**作者:** Wenjie Xiao `[一作]` (Institute of Information Engineering, Chinese Academy of Sciences), Songlin Hu `[通讯]` (Institute of Information Engineering, Chinese Academy of Sciences)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Large Language Model` `Agentic AI` `Text` `Benchmark`

将人工智能智能体集成到信息系统中会产生新的攻击面，使智能体安全失效与软件漏洞能够在系统各组件之间相互耦合，然而现有基准测试大多孤立地评估这些风险，其在端到端业务流程中的交互作用尚未得到充分探索。为弥补这一空白，本文提出了AgentS²Range，这是一个用于评估针对智能体系统的长周期自主网络攻击的基准，它通过智能体与软件组件之间的信息、控制、权限和状态依赖关系，对"安全×安保"（Safety × Security）交互进行建模。在该模型的指导下，作者构建了带有经验证的参考攻击路径的网络靶场，将业务流程中的智能体安全失效与软件漏洞关联起来；该基准包含33项任务，分布于15个跨越多主机、涵盖七个业务领域的网络靶场中，并对攻击进展与结果进行细粒度验证。通过对五种大语言模型开展330次试验的评估，结果表明，在孤立的安全目标与安保目标上的成功并不必然转化为跨领域的攻击成功，这凸显了在端到端业务流程中对智能体安全与系统安全进行联合评估的重要性。该基准已公开发布，以支持后续研究。

---

## 382. E-CONAN Framework for Evaluating Textual Generative Models

**arXiv ID:** 2612.50213 | [PDF](https://arxiv.org/pdf/2612.50213v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Generation` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

大语言模型的评估仍然是一项挑战，因为传统的词法指标往往无法捕捉生成文本中的语义等价性和语言变异，而人工评估则成本高昂、带有主观性且难以规模化。在作者此前提出的E-CONAN（一个最初为文本简化任务开发的语义评估框架）的基础上，本研究将该框架扩展到更广泛的生成式语言任务，并考察其在不同语言中的适用性。E-CONAN利用基于大语言模型的文本蕴含判断来评估生成输出与参考文本之间的语义一致性，提供两个互补的指标：逻辑语义准确率（Logical Semantic Accuracy），这是一种二元指标，用于在生产环境中评估语义质量；以及软逻辑语义准确率（Soft Logical Semantic Accuracy），这是一种基于置信度、面向优化的指标，适用于训练阶段。为检验该框架在文本简化之外的泛化能力，研究在文本摘要和问答任务上进行了评估，并在英语和阿拉伯语数据集上开展实验，以考察其在具有不同语言学特征的语言中的适用性。研究将所提出的指标与传统词法评估方法及人工判断进行了比较，实验结果表明语义评估指标与人工评估之间存在相关性，同时也揭示了基于语义的评估方法与传统词法评估方法之间的差异。

---

## 383. XTwin: A Zero-Middleware Governance and Reliability Microkernel for Always-On LLM Agents

**arXiv ID:** 2612.50241 | [PDF](https://arxiv.org/pdf/2612.50241v1)

**作者:** Zenghui Guan `[一作]` `[通讯]`, Zenghui Guan

**关键词:** `Software Engineering` `Retrieval` `Computational Efficiency` `Safty and Privacy` `AI Code Assistant` `Anomaly Detection` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Sequential` `Benchmark`

尽管大语言模型智能体框架在片段化、沙箱化的基准测试中表现优异，但在作为数字孪生或企业助手进行全天候（24/7）持续运行时却表现不佳——此时它们需要跨实时群聊、Git 代码托管平台和共享文档协同工作，而非确定性的 LLM 执行与不具备事务语义的外部接口发生冲突，从而在消息风暴下引发控制面饥饿与令牌放大、在超时、崩溃与人工审批过程中产生重复的不可逆副作用及 TOCTOU（检查时刻与使用时刻）目标漂移，并在不透明的向量存储中造成无人治理的记忆投毒与代码引用陈旧化问题。作者提出了 XTwin，一个零中间件的治理与可靠性微内核，编译为单一静态纯 Go 二进制文件并由内嵌 SQLite 支撑，其组织分为两层：第一层提供确定性的零令牌 Stage-1 准入闸门、三车道优先级入口调度器、通道无关的 SHA-256 目标指纹审批状态机，以及三阶段 Outbox 副作用台账（禁止对结果不确定的操作进行盲目重试）；第二层在第一层原语之上构建了本地优先、以 Markdown 为唯一可信数据源的知识飞轮，将纯 Go 实现的双语（中日韩标识符与 ASCII 标识符）三路 Fail-Open 倒数排名融合检索器与检索时的源码漂移降权机制相结合。在 1,200 次故障注入试验、消息风暴基准测试、包含 1,000–10,000 条笔记的双语语料库以及 30+30 项技能安全与注入防御试验中，XTwin 报告称：彻底消除了重复的外部副作用（0.0%）并阻断了全部审批 TOCTOU 漂移（100% 拦截），将 P99 风暴控制延迟降低 622 倍至 1,154 倍、降至 1.93 毫秒，将双语 Recall@3 从 3.3%（原生 FTS5）和 62.2%（仅向量检索）提升至 80.0%，并在 100% 的 Fail-Open 故障存活率下运行，将静态技能扫描器的误报率从 100.0% 降至 0.0% 的同时保持 100.0% 的恶意样本召回率，启动耗时仅 13.3 毫秒，空闲内存占用为 29.6 MB。

---

## 384. Information Required to Preserve Past Learning

**arXiv ID:** 2612.50215 | [PDF](https://arxiv.org/pdf/2612.50215v1)

**作者:** Pinang Xu `[一作]` `[通讯]`, Pinang Xu

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Representation Learning`

本文研究了一个基本问题：在压缩历史信息时未来任务尚属未知的设定下，需要保留多少历史信息才能在精确拟合新查询的同时，维持旧任务上的细粒度精度。作者提出了一个共享响应框架，用以量化单个未来响应能够服务于多大的历史集合，并在该框架内推导出一系列结果。对于保护性更新，他们建立了一个一般秩的细精度记忆律，其界在三个对数因子内是紧的。对于部分可观测的输出，他们得到了一个精确的容差窗口，并在该窗口中心处证明：将查询推迟到压缩之后进行，会使记忆开销从 Θ(N) 增加到 Θ(N^{3/2}) 比特（秩 r ≥ 2 固定、维度为 N 量级时）。该框架还给出了共享关联与私有损失度量之间、以及 K 个 n 维输入任务的个体保护（Θ(Kn)）与平均保护（Θ(n)）之间的精确分离。除持续学习之外，该框架还被应用于通信复杂度，在允许更大通信预算且无需逐坐标提取的条件下，证明了 Jain–Klauck–Nayak 强直积定理；同时应用于记忆问题，刻画了整个二值容量窗口内渐近精确的记忆—成功率权衡，从而解决了 Brown、Bun、Feldman、Smith 和 Talwar（STOC 2021）提出的临界信号记忆猜想。该记忆结果可推广到高斯记录与总体学习，表明在弱临界窗口内，对 d 维的 k 条高斯记录进行近贝叶斯预测需要 (1/4 + o(1))kd log₂ ln k 比特的坐标精度。

---

## 385. Superhuman AI for real-world multiplayer poker

**arXiv ID:** 2612.50198 | [PDF](https://arxiv.org/pdf/2612.50198v1)

**作者:** Boning Li `[一作]` (Institute for Interdisciplinary Information Sciences, Tsinghua University), Longbo Huang `[通讯]` (Institute for Interdisciplinary Information Sciences, Tsinghua University)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning`

扑克长期被视为人工智能在非完全信息博弈中的基准测试场景，但此前在多人扑克中击败顶尖职业选手的系统仅限于固定的筹码量和规则，而真实牌桌在这两个维度上都是多变的。作者提出了AlphaBelief，称其为首个在变动筹码量与规则条件下于多人扑克中超越顶尖职业选手的人工智能。AlphaBelief依赖单一模型，该模型完全通过自我对弈训练，不使用任何人类对局数据，并在牌桌上实时计算每一个决策。在一项涵盖12,000余手牌、跨三种规则变体且每手牌重新随机分配筹码量的评估中，两位世界排名前100的职业选手各自面对五个AlphaBelief副本，合计每手牌估计亏损97±38毫大盲注。结果表明，采用实时搜索的单一自我对弈模型能够在不断变化的多人扑克条件下支撑起超越人类水平的水平。

---

## 386. CounterGround3D: Probing and Improving 3D LMM Grounding with a Counterfactual Intervention Benchmark

**arXiv ID:** 2612.50188 | [PDF](https://arxiv.org/pdf/2612.50188v1)

**作者:** Quan Liu `[一作]` (Nanyang Technological University), Shijian Lu `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Vision Language Model` `Point Cloud` `Multimodality` `Text` `Benchmark`

大型多模态模型（LMMs）中可靠的三维定位要求预测结果基于点云中的视觉证据，然而现有的三维LMMs往往依赖语言先验和数据集层面的相关性，而忽视了视觉输入。为解决这一问题，本文提出了CounterGround3D，它是一个反事实干预基准，用于直接评估模型预测是否能够跟随点云中的受控干预变化，该基准包含六类干预：重着色、翻转、添加、移除、替换和移动。重着色与翻转提供原始—编辑场景对及其对应答案，用于对答案关键性干预的敏感性进行成对评估；其余四种物体级干预则通过编辑场景的准确率将评估扩展到物体存在性、身份和空间构型；重着色子集和物体子集还支持在无关干预下的不变性评估。在该基准的基础上，本文进一步提出了m2DPO框架，这是一种混合多模态直接偏好优化方法，利用反事实样本对作为偏好监督信号，在几乎不产生灾难性遗忘的情况下提升三维定位能力。在多个三维LMMs上进行的实验表明，CounterGround3D揭示出在传统基准下被掩盖的大量定位失效问题，且m2DPO能够显著提升三维定位能力。

---

## 387. MAGE: Matrix-Weighted Attention Graph Energies for LLM Family Fingerprinting

**arXiv ID:** 2612.50197 | [PDF](https://arxiv.org/pdf/2612.50197v1)

**作者:** Taekyun Lee `[一作]` (Gwangju Institute of Science and Technology), Hyo-Sung Ahn `[通讯]` (Gwangju Institute of Science and Technology)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Knowledge Distillation` `Graph Neural Network` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Graph`

受大语言模型开发透明度不足的启发，这项工作研究了溯源分析问题——即区分独立研发的模型与其衍生模型——并提出了矩阵加权注意力图能量（Matrix-weighted Attention Graph Energies，MAGE）框架，用于提取可作为模型指纹的注意力度量。MAGE 将自注意力表示为矩阵加权图，其中以词元（token）为节点、以注意力加权的值-输出投影矩阵为边权重；基于该表示并结合拉普拉斯二次能量形式，作者定义了三种注意力能量度量，其逐层剖面在所评估的各类提示词之间表现出较高的模型内皮尔逊相关性，表明尽管注意力依赖于输入，这些剖面仍保持一致。为评估这些剖面的效用，作者构建了一个模型家族分类器，使用动态时间规整（DTW）比较三种度量的 z 分数归一化逐层剖面；在由六个家族的 23 个参考模型构成的固定模型库下，该分类器对库外模型的识别准确率为 30 个中 25 个。值得注意的是，四个 DeepSeek 蒸馏模型中有三个的预测结果与其文献记载的 Qwen 或 Llama 基座血统相符，而非其 DeepSeek 产品身份；并且在基于 LoRA 的监督微调下，该固定分类器对来自 8 个源模型的共 32 个训练后检查点均保持了正确的家族预测，显示出对这一类训练后适配的鲁棒性。作者据此得出结论：MAGE 能够捕捉跨提示词一致的注意力特征，可用于模型家族识别与基座血统分析。

---

## 388. SecondLook: Post-Hoc Self-Verification of Radiology Reports Generated by Vision-Language Models

**arXiv ID:** 2612.50182 | [PDF](https://arxiv.org/pdf/2612.50182v1)

**作者:** Shrinidhi Sridhar `[一作]` (MIE-SPPU Institute of Higher Education), Imran Razzak `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Artificial Intelligence` `Classification` `Generation` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Biomedical Data` `Benchmark`

大型视觉-语言模型在生成放射学影像报告时，常常产出参考报告并未支持的表现描述，而现有的解码方法（在生成过程中将真实影像与扰动影像进行对比）在识别某一表现所对应的那个词时仅达到随机水平（AUROC 0.53），尽管对其前面的修饰限定词（如"轻度"）略有帮助（AUROC 0.66）。为解决这一问题，本文提出 SecondLook，一种事后自我验证方法：在生成完成后对每一条被肯定的表现逐一核查，使用来自同一模型的三种信号——模型在该表现类型上的历史准确率、在全新上下文下的"是/否"复核，以及模型的书写不确定性——并利用约 1,000 份带标注报告将这些信号加以组合。在 IU-Xray 上的评估显示，SecondLook 将 MedGemma 的无依据表现比例从 51.9% 降至 43.4%，在五种不同解码器基础上带来 5.5 至 8.5 个百分点的改善，而召回率的代价最多仅为 0.6 个百分点；在 CheXpert Plus 上，五种解码器中有四种的下降具有统计显著性，幅度为 0.9 至 1.5 个百分点。作者指出，大部分收益来自针对模型频繁出错的表现类型；SecondLook 优于均匀随机删除，但与在同一表现类型内部进行随机删除的效果接近，而复核信号与不确定性信号主要决定某一类型中具体删除哪些论断。在删除数量相同的条件下，SecondLook 与基于采样一致性的过滤方法效果相当，且无需额外的生成开销。

---

## 389. Delineating Metropolitan Areas from Nighttime Light Imagery via Temporally Persistent Activity Segmentation

**arXiv ID:** 2612.50277 | [PDF](https://arxiv.org/pdf/2612.50277v1)

**作者:** Longhua Zou `[一作]` (The Hong Kong University of Science and Technology), Yunxi Qiu `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Representation Learning` `Contrastive Learning` `Image` `Time Series`

本文关注利用月度夜间灯光影像界定都市区这一难题；由于劳动力市场往往跨越行政边界，尤其在通勤数据稀缺的地区，这一任务对城市经济学具有重要意义。作者提出时间持续性活动分割方法（TPAS），这是一种将跨月份预测与空间一致性相结合的自监督方法：通过预测未见月份的亮度，模型得以学习周期性重复的活动模式，而跨互补月份集合的特征对齐则有助于保留城市边缘结构。作者在多年的中国大陆数据上将该方法与替代方法进行比较评估，并运用经典城市经济学理论对所得都市区边界与中心进行检验；通过对地理上留出的影像进行测试来评估所学特征的质量，并通过消融实验分离各机制的贡献。作者进一步展示了所得地图如何帮助地方政府协调跨城交通、配置医疗资源以及选址应急物资储备中心。

---

## 390. Differential Spectra of Felke's Permutation and Related APN Power Functions in Odd Characteristic

**arXiv ID:** 2612.50178 | [PDF](https://arxiv.org/pdf/2612.50178v1)

**作者:** Mengyuan Li `[一作]` `[通讯]` (South-Central Minzu University), Mengyuan Li (South-Central Minzu University)

**关键词:** `Information Theory`

本文研究了F_q上Felke幂置换P(x) = x^{(q-1)/2 + 3^m + 1}的差分谱，其中q = 3^n，n为不小于5的奇数，m = (n+1)/2。Felke此前已证明P的差分均匀性为3或4；本文作者通过计算一个四变量方程组的解的个数，证明了P是4-差分均匀的，并完全确定了P及其逆置换的差分谱。作者还借助一个三变量方程组（对其中第三个变量的二次特征施加不同条件）研究了相应的APN幂函数F(x) = χ(x)P^{-1}(x)，其中χ为F_q的二次特征。作者证明由P和F得到的两组三元组具有相同的基数，从而得到关系式ω_2(F) = 4ω_4(P)，其中ω_i(f)表示使f(x+1) - f(x) = b恰有i个解的b ∈ F_q的个数。该等式对另一族具有与F相同谱的三元APN幂函数同样成立。最终，这两个频数均通过一个满足二阶线性递推关系的二次特征和来表示，该特征和是通过对F_{q^2}中相对迹为2的元素的八次幂进行计数而得到的。

---

## 391. AQSpike: Efficient FPGA Hardware Generation for Spiking Neural Networks

**arXiv ID:** 2612.50180 | [PDF](https://arxiv.org/pdf/2612.50180v1)

**作者:** Chang Sun `[一作]` (California Institute of Technology), Zhiqiang Que `[通讯]` (University of Bristol)

**关键词:** `Hardware Architecture` `Classification` `Computational Efficiency` `Optimization` `Spiking Neural Network` `Recurrent Neural Network` `Image` `Audio` `Sequential` `Benchmark`

脉冲神经网络在FPGA上具有优异的效率与低延迟推理潜力，但其循环动态特性给数值优化和硬件实现带来了双重挑战：量化误差会改变神经元状态演化和脉冲发放时序，而时序映射则需在延迟、吞吐量与资源占用之间取得平衡。为解决这些问题，作者提出了AQSpike——一个开源的从训练到FPGA的框架，它在循环状态转移过程中学习突触权重与神经元状态的细粒度定点表示，从而将学习得到的异构精度与位精确、结构感知的RTL生成相衔接。配套编译器支持完全展开与时分复用的同步数据流，通过分布式算术实现常量运算特化、稀疏感知的LUT6打包以及目标器件感知的三输入加法器融合，并提供时分复用乘累加实现以适应不同的吞吐量需求。在五个基准测试上，完整测试集的RTL仿真验证了其与量化软件模型的位精确一致性。在MNIST、AudioMNIST和SHD上，无DSP设计实现了0.17–2微秒的延迟，算术优化在脉冲多层感知机消融实验中使LUT占用降低约10–20%，且所有配置均获得了更高的单位LUT吞吐量。在ADC2021基准上，AQSpike实现62.5纳秒延迟和84.7%的平均AUC，同时所用LUT和FF比此前SNN实现减少80%以上。在采用脉冲注意力的hls4ml 150P喷注分类基准上，AQSpike取得了82.5%准确率的最优结果，其实现涵盖从4到6144个周期的启动间隔，采用分布式算术与串行乘累加结构。

---

## 392. What is the sparsest neural network that fits the data?

**arXiv ID:** 2612.50276 | [PDF](https://arxiv.org/pdf/2612.50276v1)

**作者:** Changwon Lee `[一作]` (Georgia Institute of Technology), Thiago Serra `[通讯]` (University of Iowa)

**关键词:** `Machine Learning` `Classification` `Optimization` `Computational Efficiency`

本文研究如下问题：权重有界的单隐层ReLU网络需要多少条非零路径才能插值给定训练样本，以及如何证明不存在更稀疏的网络。作者将该问题建模为混合整数线性规划（MILP），利用ReLU的正齐次性将输出层权重限制为符号变量，同时保持每条路径乘积不变，并借助隐藏神经元的置换对称性把K个隐藏神经元对应的2^K种输出符号模式缩减为K−1个子问题，进一步用对称性破除来强化有效不等式。在由23个二分类任务的10个观测样本生成的230个实例上，改进后的公式化模型在900 CPU秒内对169个实例验证了最优性，而基线MILP和MINLP公式化模型分别仅为79个和7个；对于含十个隐藏神经元的网络，求得可证明最优解的实例数从31个增至77个，翻了一倍多。所得网络使用的非零路径数约为ℓ¹正则化梯度训练所得网络的一半，但在所考察的两种宽度下均取得了76.2%的平均测试准确率，优于表现最好的梯度方法的72.4%和74.8%。

---

## 393. Structure-Guided Generative Diffusion: A Dyson Brownian Motion Approach

**arXiv ID:** 2612.50269 | [PDF](https://arxiv.org/pdf/2612.50269v1)

**作者:** Ali Mohades `[一作]` (Universitat Hamburg), Radmehr Karimian `[通讯]` (Universite de Geneve)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Optimization` `Diffusion model` `Score-based Model` `Stochastic Differential Equation` `Image` `Biomedical Data` `Physics Related`

生成式扩散模型通常从数据中学习目标分布的潜在结构，即便关于该结构已有大量先验知识可用时亦是如此；而将此类知识直接编码进动力学，则可以在学习到的得分函数不准确时仍对采样器所访问的状态施加约束。本文围绕协方差谱的生成研究了这一原则——其中矩阵的排序性、正定性、谱界以及特征值之间的相互作用提供了天然的结构信息——并提出了截断戴森布朗运动（T-DBM），一种结构引导的生成式扩散框架，将库仑排斥力与对数势垒直接构建到随机动力学之中。通过将解析指定的结构性作用力与学习得到的残差得分相分离，该方法在保持谱可行性的同时，允许以数据驱动的方式适应目标分布。作者建立了全局强适定性、边界不可达性以及向显式吉布斯平衡态的指数收敛性，证明了每一步精确的隐式逆步均能保持可行性，并推导出了针对学习得分误差的单步鲁棒性界。在合成核、图像块和蛋白质谱上的实验展示了数值稳定性、分布精度与计算开销之间的权衡，其相对精度随数据集和训练集规模的不同而变化。

---

## 394. CHAT: Automated, constrained and hard-label attacks on tabular models

**arXiv ID:** 2612.50258 | [PDF](https://arxiv.org/pdf/2612.50258v1)

**作者:** Roy Lahmy `[一作]` (Tel Aviv University), Mahmood Sharif `[通讯]` (Tel Aviv University)

**关键词:** `Machine Learning` `Adversarial Attack` `Safty and Privacy` `Large Language Model` `Tabular` `Benchmark`

评估表格模型的对抗鲁棒性尤为困难，因为输入扰动必须满足领域约束——即特征之间的语义关系——才能反映真实样本，然而现有攻击大多依赖人工设定的约束，这些约束本身存在固有局限，且它们依赖于模型的梯度或输出分数，因而在仅能获得硬标签的实际场景中并不适用。为应对约束难题，作者利用大语言模型自动挖掘丰富且高质量的约束；在TabularBench的三个数据集上的评估表明，大语言模型生成的约束几乎完全涵盖了人工约束，还覆盖了人工未能发现的额外关键约束，并在领域专家的质量评估中获得了高分。为应对硬标签难题，作者提出了CHAT，据称这是首个面向表格模型的硬标签实用黑盒攻击方法，它将一种面向误分类的投影方法（用于满足约束）与CGBA（一种源自视觉领域的先进硬标签攻击）交织结合。作者报告称，在三个数据集和八个模型（包括有防御和无防御的模型）上，CHAT取得了比当前最先进的白盒攻击CAA更高的受约束攻击成功率。

---

## 395. Bayesian Wavelets: Target-Connected Multiresolution Approximation of Bayesian Networks

**arXiv ID:** 2612.50257 | [PDF](https://arxiv.org/pdf/2612.50257v1)

**作者:** Oren Elisha `[一作]` `[通讯]` (Pragmatic Tech Innovations), Oren Elisha (Pragmatic Tech Innovations)

**关键词:** `Machine Learning` `Compression` `Explainability and Interpretability` `Graph Neural Network` `Graph`

本文研究了在用近似方法逼近贝叶斯网络时应保留哪些依赖关系、舍弃哪些依赖关系这一问题，考察了网络结构如何在联合分布近似与特定变量预测两种情形下影响这一选择。作者提出了贝叶斯小波（Bayesian Wavelets），即对贝叶斯网络的联合对数概率进行多分辨率分解：在给定边数预算的条件下， successive approximations 从目标变量出发反向逐层构造，重建条件概率表，并追踪每一次局部细化对预测的影响。分析表明，对联合分布更好的近似反而可能导致更差的预测，并揭示了网络结构如何支配这一现象——将预测误差与所传播的贝叶斯小波的幅度联系起来。此外，当应用于新的观测数据时，这些小波还可作为衡量剪除整个分支对预测影响程度的度量。

---

## 396. ReCarve: Exact Unlearning When Shards Are Carved from the Data

**arXiv ID:** 2612.50250 | [PDF](https://arxiv.org/pdf/2612.50250v1)

**作者:** Md Kamran S Rashid `[一作]` (Christ (Deemed to be University)), Malay Bhattacharyya `[通讯]` (Indian Statistical Institute)

**关键词:** `Machine Learning` `Safty and Privacy` `Computational Efficiency` `Data-Centric Learning` `Sequential`

机器遗忘（machine unlearning）旨在从模型中消除特定训练记录的影响，而精确遗忘要求遗忘后的模型与剔除这些记录后从头重新训练的模型完全一致。诸如SISA之类的分片方法通过预先将数据划分为固定分片、删除时仅重新训练受影响的分片来实现精确性，但本文表明，当数据划分源自数据本身（例如通过聚类或流式分段得到）时，精确性会失效，因为删除一条记录可能改变重新训练时所产生的划分。作者指出，还需满足一个额外的必要条件，他们称之为结构再训练等价性（structural retrain-equivalence），即每次删除后划分仍须与重新训练所得的划分保持一致；并据此提出ReCarve方法，该方法在每次删除后利用存储的摘要统计量而非原始数据重新计算划分。对于由T个步骤、每步d个特征构成并由新颖性触发器分段的流，该方法仅存储每一步的和与计数（无论每步包含多少样本，均只需O(Td)个数值），而在使用基于最近类均值的模型、类别数为c时，仅需O(Tcd)个数值即可恢复出重新训练得到的模型；作者还证明了在精确算术下，任何总能返回正确划分的方法所需的最坏情况下界为Ω(Td)比特。实验方面，在四个基准数据集上进行的超过170,000次删除中，ReCarve始终返回正确的划分，而仅对分片重新训练的方法在高达10.6%的删除操作上出现错误；使用最近类均值模型时，ReCarve在全部3,600次测试删除中都与完整重新训练的结果一致（误差仅在舍入范围内）。该问题并不局限于流式数据：在对某一已发表分片系统的聚类步骤进行复现时，在测试的全部六种流水线变体中，对某一被试记录的100次删除里至少有99次改变了划分。

---

## 397. The Return of Classical Operators: Medical Image Segmentation in the LLM Era

**arXiv ID:** 2612.50249 | [PDF](https://arxiv.org/pdf/2612.50249v1)

**作者:** Qing Xu `[一作]` (The Hong Kong Polytechnic University), Zhen Chen `[通讯]` (The Hong Kong Polytechnic University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Explainability and Interpretability` `Computational Efficiency` `Optimization` `Large Language Model` `Image` `Biomedical Data` `Ultrasound`

深度神经网络虽已主导医学图像分割领域，但其将知识隐式编码于数百万参数之中，导致决策过程难以追溯与纠正。经典算子能够以公式形式显式表达分割知识，却因人工设计公式的瓶颈而长期被搁置。为此，作者提出 ReClassic——一个大语言模型（LLM）引导的分割框架，将分割问题建模为在经典算子空间上的算法搜索，其中每个算法负责提取证据、生成区域并调整边界。该框架采用迭代优化流程，识别流水线中失效的环节，并引导大语言模型修正算子与公式，同时通过数值优化拟合系数；此外还引入了复杂度正则化的选择目标，在精度与算法复杂度之间进行权衡，复杂度以系数量度衡量，并抑制那些精度增益不足以抵消其额外复杂度的公式项。在推理阶段，所得算法既不需要神经网络，也不需要调用大语言模型。ReClassic 在超声、显微和腹腔镜图像上的 Dice 分数与七种深度网络相当或更优，同时在单 CPU 线程上每张图像仅需 15 至 32 毫秒；并且仅使用一至五张标注图像时，它便在所有数据集上超越全部七种网络，取得所有方法中最高的平均 Dice 分数。这些结果表明，在利用大语言模型进行公式发现的引导下，经典算子可以成为医学图像分割的一种精确、透明且轻量的解决方案。

---

## 398. FloorScape: Rich and Faithful 3D Indoor Scene Generation from Floorplans

**arXiv ID:** 2612.50221 | [PDF](https://arxiv.org/pdf/2612.50221v1)

**作者:** Liewen Liao `[一作]` (Shanghai Jiao Tong University), Songan Zhang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Image`

本文研究了从平面图生成三维室内场景这一难题，指出现有方法存在不足：基于分解的方法先预测布局再放置资产，所生成的场景稀疏且上下文细节有限；而整体式方法直接生成完整场景，却难以遵循复杂的布局。作者观察到，平面图只是一种部分规约——它定义了标注的建筑构件与家具（即布局锚点）的空间排布，却未指明表面纹理、附加物体等上下文细节，而这些细节在数量、类别和排布上虽难以显式枚举，却在真实数据中呈现出强烈的规律性。为捕捉这一特性，FloorScape 将平面图到场景的生成建模为条件三维生成任务：由单一模型学习给定平面图条件下完整三维场景的分布，将布局锚点与上下文细节一并合成，并通过将平面图特征与生成表示在空间上对齐，把平面图与三维空间之间已知的自上而下对应关系嵌入条件之中，使生成过程锚定于指定布局。实验表明，与以往的平面图条件整体式方法相比，该方法在视觉质量和上下文细节的丰富度上均有提升，并且对布局的遵循能力更强。

---

## 399. GROVE: Guiding Diverse Exploration for Autonomous Scientific Problem Solving

**arXiv ID:** 2612.50156 | [PDF](https://arxiv.org/pdf/2612.50156v1)

**作者:** Ziyang Cheng `[一作]` (Chinese University of Hong Kong), Yu Li `[通讯]` (International Digital Economy Academy)

**关键词:** `Artificial Intelligence` `Optimization` `Drug Discovery` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文研究了自主科研智能体在采用树扩展或并行执行等编排机制时，由于初始覆盖范围有限且过早收敛于相似解而导致探索不足的问题。作者提出了GROVE，一个三阶段框架，旨在拓宽初始方向覆盖范围并维持多样化探索以实现深度优化：该框架首先在正交维度上进行排他性采样以构建探索空间，随后以同步步骤逐步筛选候选方案并辅以反馈驱动的补充，最终通过协作智能体对入选的最终方案进行精炼。实验结果表明，GROVE在22项TDC-ADMET任务中的18项上优于采用相同骨干网络的自主科研框架，并在10项NatureBench Lite任务上相比最强的科研框架实现了46.4%的中位相对增益提升，显示出在多个领域中强大的优化能力。

---

## 400. When Memory Misleads: Learning Task-Conditioned Applicability for Reliable Conversational Memory

**arXiv ID:** 2612.50226 | [PDF](https://arxiv.org/pdf/2612.50226v1)

**作者:** Beichen Huang `[一作]` (Lingnan University), Haoran Xie `[通讯]` (Lingnan University)

**关键词:** `Computation and Language` `Classification` `Retrieval` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Sequential` `Benchmark`

长期对话助手会跨会话检索历史轮次，但当所有权、参与方或修订情况发生变化时，仅凭语义相关性并不能决定一条检索到的记忆是否应当被应用以及如何被应用。现有方法存在不足：基于重叠度的剪枝器会放行不适用的轮次，而基于大语言模型的过滤器则倾向于过度剪枝历史或带来较高延迟。作者对四种架构下的十个模型进行了考察，识别出一种他们称之为"后层适用性坍缩"（Late-Layer Applicability Collapse）的现象：尽管后层被专门用于相关性排序，但重排器的最终层相对于中间层丧失了角色可分性。为解决这一问题，作者提出了任务条件化适用性学习（TCAL），该方法在去污染的反事实合成数据上训练一个中间层分支，用于分类七种语用角色，同时保留模型冻结的排序能力。TCAL 对存留记忆进行过滤并选择性打标，并针对偏好撤回调用共享主干的验证器。在四个公开基准的 9,076 个官方任务上和两种大语言模型上的评估表明，TCAL 将 Qwen3.5-27B 在 BenchPreS 上的误用率从 76.5% 降至 2.8%，同时将恰当应用率提升至 83.6%。在 Qwen 上，TCAL 使四基准平均分较最强竞争过滤器提高 7.39 分，在 Mistral-Nemo-12B 上提高 3.80 分，而额外开销仅为 +11.6 毫秒，并且在 LoCoMo 和 PersonaMem-v2 上的整体准确率与未经过滤的检索相比保持在 1.5 个百分点以内。

---

## 401. Heuristic Learning for Time Series Forecasting: Beating Neural Forecasters with Code and Common Sense

**arXiv ID:** 2612.50186 | [PDF](https://arxiv.org/pdf/2612.50186v1)

**作者:** Du Yin `[一作]` (University of New South Wales), Flora Salim `[通讯]` (University of New South Wales)

**关键词:** `Machine Learning` `AI Code Assistant` `Explainability and Interpretability` `Large Language Model` `Time Series`

神经网络之所以能较好地预测时间序列，是因为它们能从数据中学习真实序列的行为规律，而本工作探讨的是：能否让大语言模型（LLM）将这类知识直接书写为一个程序。在提出的 HeurTS 框架中，LLM 读取数据集的历史部分，并编写出一个不含任何训练权重、在推理阶段无需调用 LLM 即可运行的预测程序。由于 LLM 虽掌握合理的方法却未必知道何时适用，该方法让它研究自己早期的预测误差，并从中提炼出关于真实序列行为的十一条简短经验观察。在七个标准数据集上，由两个 LLM 生成的程序的平均预测平方误差比在同一数据上训练的十三个模型中的最优者低 9.0%。在两个 LLM 知识截止日期之后采集的数据上，这些程序比六个预训练模型更准确，并且当用于修正这些模型的预测时，能改善其中每一个模型的表现。由于程序是可读的，作者还展示了其中哪些规则对准确性有所贡献。

---

## 402. A Multiclass Dataset For Coronary Artery Segmentation With Segment-Level Anatomical Labels

**arXiv ID:** 2612.50256 | [PDF](https://arxiv.org/pdf/2612.50256v1)

**作者:** César Acebes `[一作]` (Hospital de la Santa Creu i Sant Pau), Oscar Camara `[通讯]` (Universitat Pompeu Fabra)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Data-Centric Learning` `Convolutional Neural Network` `Image` `Biomedical Data` `Computed Tomography` `Benchmark`

现有的公开冠脉分割数据集常存在管腔不连续、缺乏临床规范化区域标注等问题，限制了其在分段特异性报告与血流动力学仿真中的应用。为解决这一问题，作者发布了 MACS-18——一个多类别解剖学冠脉分割数据集，针对 ASOCA 队列中的 40 例冠脉 CT 血管造影数据提供了连续且拓扑准确的管腔重标注，区域标注遵循心血管 CT 学会（SCCT）18 段模型，在整个队列中共生成 760 个分段级掩膜。真值标注经过精细修正，以确保血管连接性从主动脉根部至远端分支保持不间断。作者采用 nnU-Net 框架进行了技术验证，分别在原始 ASOCA 标注与 MACS-18 重标注上进行训练与评估，并在全局层面以及主要、次级和三级分段层面报告了容积与拓扑指标。该数据集旨在支持冠脉重建、分段级狭窄定位及血流动力学评估等自动化工具的开发。

---

## 403. Distill, Then Backtest: Evaluating Time Series Foundation Models on Years They May Have Seen

**arXiv ID:** 2612.50264 | [PDF](https://arxiv.org/pdf/2612.50264v1)

**作者:** Zhiyan Wang `[一作]` (Independent Researcher), Xinyi Xu `[通讯]` (Independent Researcher)

**关键词:** `Machine Learning` `Knowledge Distillation` `Benchmark` `Time Series`

本文探讨了一个问题：时间序列基础模型可能已经在用于评估它的年份上训练过，而紧随其训练截止时间之后的短窗口可能给出关于长期性能的误导性图景。所提出的方法"先蒸馏、再回测"，从基础模型在截止时间之后窗口上以及按时间倒序读取的历史情境上的预测中学习其行为，然后用这些答案训练一个学生模型，在数十年的跨度上对其进行回测，并利用基础模型与学生模型在短窗口上观察到的得分差距对所得估计进行校正。对于固定的学生模型，我们给出了一个理论界，将评估误差与模仿误差以及学生模型拟合数据的能力联系起来，这促使我们使用两类学生模型：追求精确性的神经网络和抵抗后见之明偏差的线性映射。在涉及三个领域中八个预训练模型的注册检验中，相对于仅基于一年的窗口所得的估计，神经网络学生模型将估计性能差距的平方误差降低了74%至97%，在名义95%置信区间下经验覆盖率达到94.9%至100%。值得注意的是，当基础模型在测试年份本身上训练或调优时，它们自身的回测最多有90%的比较结果是错误的，而线性学生模型在10项注册领域检验中有9项满足覆盖率和符号准则。

---

## 404. How Much Is Left to Learn? Predicting Model Accuracy Beyond the Learning Curve

**arXiv ID:** 2612.50236 | [PDF](https://arxiv.org/pdf/2612.50236v1)

**作者:** Zhiyan Wang `[一作]` (Independent Researcher), Xinyi Xu `[通讯]` (Independent Researcher)

**关键词:** `Machine Learning` `Hyperparameter Search` `Data-Centric Learning` `Transformer` `Time Series`

本文探讨了一个问题：预测模型从更长的历史数据或每期更多观测值中能获得多少收益，并提出了一种方法，可通过小规模有标签的试点实验来估计学习曲线。针对岭回归的总体平方偏差，作者证明了外推的一个精确稳定性指数，表明两条此类曲线在整个观测范围内可以一致到信号能量的0.3%以内，但在惩罚项缩小至十六分之一时差异可高达29%。对于标签线性的学习器，作者证明了三类条件二阶矩决定了平方预测风险，并在谱已知且各期摘要为独立高斯的条件下，为岭偏差平方的降低量提供了速率最优的估计量。为评估非线性学习器，作者利用这些矩生成难度相同的"孪生样本"，并在每个目标规模上训练学习器本身。在针对27个面板数据的两项回溯性评估中，孪生样本对岭回归、提升树和神经网络滚动测试R²的预测误差约为七种基于曲线拟合的基线方法的一半，并且在75%的情形下选出了最佳学习器，而最强基线方法为67%；这一优势还可推广到基于原始历史数据的Transformer模型以及其他四种试点规模。

---

## 405. Reproducibility and Model Evaluation Practices in Machine Learning Research on Building Energy Systems

**arXiv ID:** 2612.50230 | [PDF](https://arxiv.org/pdf/2612.50230v1)

**作者:** Gerald Schweiger `[一作]` (Technische Universitat Wien), Robert Peharz `[通讯]` (Technische Universitat Wien)

**关键词:** `Machine Learning` `Data-Centric Learning` `Review/Survey Paper`

本研究考察了应用于建筑能源系统的机器学习研究中可复现性与模型评估的现状，而这一领域的上述方面此前尚未得到系统刻画。作者使用一份结构化核查表，对2017年至2026年间发表的、将监督机器学习应用于建筑能源系统的215篇期刊论文进行了分层随机抽样评估。研究结果显示存在明显缺口：仅有4%的论文公开共享了其源代码，4%共享了其自有数据，仅2%同时共享了两者，且所提供的九个代码仓库中无一附有复现所报告结果的说明。尽管59%的论文将所提方法与另一种统计模型或机器学习模型进行了对比，但仅6%纳入了朴素基线，而不确定性报告则十分罕见——19%的论文报告了单个模型性能的不确定性，1%报告了性能差异的不确定性，仅3%对性能差异进行了统计检验。作者还发现，在这些指标上，开放获取论文与闭源获取论文之间几乎没有系统性差异。他们建议期刊要求作者尽可能共享数据、代码及配套文档，并报告恰当的基线对比与不确定性估计。

---

## 406. Does Each Fine-Tuning Run Need Its Own Data Selection Strategy?

**arXiv ID:** 2612.50196 | [PDF](https://arxiv.org/pdf/2612.50196v1)

**作者:** Xiyang Zhang `[一作]` (Harbin Institute of Technology), Hongzhi Wang `[通讯]` (Harbin Institute of Technology)

**关键词:** `Machine Learning` `Data-Centric Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Biomedical Data`

本研究探讨了用于微调语言模型的数据选择策略是否需要针对单次运行进行定制，还是一种单一策略即可跨多次运行通用。作者通过在七种不同的选择规则之间交换最终选取的样本、同时保持各规则的频率不变（并允许每个模型对自身样本进行排序），来考察将选择规则与特定运行相匹配的价值。他们在留出的科学问题集上评估影响，发现规则选择所带来的大部分合并收益在交换后依然存在，这表明一个精心选择的规则可以跨运行泛化。然而，在医学领域和法律领域中，估计仍然保留的收益比例有所不同，说明运行特定匹配的重要程度是依赖于领域的。

---

## 407. $μ$AP: Feature Learning with Standard Attention in the Infinite-Width Limit

**arXiv ID:** 2612.50218 | [PDF](https://arxiv.org/pdf/2612.50218v1)

**作者:** Tansheng Zhu `[一作]` (Tsinghua University), Jian Li `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Hyperparameter Search` `Optimization` `Transformer`

最大更新参数化（maximal update parametrization，μP）通过对初始权重和学习率按宽度进行缩放，以控制初始化阶段及训练过程中的信号传播，从而实现超参数从小型网络向更宽网络的迁移。然而，在Transformer中，原始的μP公式采用的是注意力缩放因子1/n（即q^T k / n，其中n为头维度），而非原始Transformer架构中标准的1/√n缩放，以保持注意力logits有界。作者表明，对于采用SGD训练的单层注意力机制，μP的推导准则唯一地选出1/n这一缩放因子；而在相同的稳定性准则下，1/√n缩放会迫使输入表示的变化随n增大而消失。为了将μP推广到1/n缩放之外，他们提出了广义最大特征学习原理（generalized μ-Principle），该原理放宽了对查询和键的缩放以及权重更新对注意力logits贡献的要求，从而得到μ-注意力参数化（μAP），它涵盖了所有形如n^{-γ}（0 ≤ γ ≤ 1）的缩放因子，并在γ = 1时还原为标准μP。当γ = 1/2时，μAP通过缩小查询和键的缩放尺度，实现了类似于μP的最大特征学习。广义μ-原理同样能够还原出深层MLP的μP，并为深层Transformer提供了充分的缩放条件，作者还进行了大量合成实验以支持这些理论发现。

---

## 408. Time-Memory Lower Bounds in a Generalized Model of Function Inversion

**arXiv ID:** 2612.50195 | [PDF](https://arxiv.org/pdf/2612.50195v1)

**作者:** Michael Sieradzki `[一作]` `[通讯]` (Weizmann Institute of Science), Michael Sieradzki (Weizmann Institute of Science)

**关键词:** `Computational Complexity` `Computational Efficiency` `Safty and Privacy`

本文研究了带预处理条件下求逆函数 f:[N]→[N] 的时间—内存权衡问题，其中 M 表示建议（advice）长度的比特数，T 表示在线查询次数。对于随机函数，Hellman 的表方法（1980）与 Oechslin 的彩虹表方法（2003）均可达到 TM² = Õ(N²)；而 Barkan、Biham 与 Shamir（BBS，2006）提出了一个统一模型，将上述两种方案作为特例纳入其中，并在该模型内为所有算法建立了与之匹配的下界 TM² = Ω̃(N²)（针对最坏情形下的在线时间）。然而，若干自然的方案并不落在 BBS 模型之内，其中最典型的是 Fiat–Naor 构造（1991），其链可能会绕过某些像。作者将 BBS 模型加以推广，以涵盖 Fiat–Naor 构造以及更广泛的一类基于链的算法，并证明在对在线阶段施加若干显式假设的前提下，BBS 下界在这一推广模型中依然成立。证明的一个核心要素是揭示了基于链的算法中的碰撞与一个球—盒（balls-and-bins）过程中的碰撞之间的联系。

---

## 409. Scalable Private Top-$k$ Retrieval via Rank-Based Selection

**arXiv ID:** 2612.50193 | [PDF](https://arxiv.org/pdf/2612.50193v1)

**作者:** Jae-yun Kim `[一作]` (Ulsan National Institute of Science and Technology), Saerom Park `[通讯]` (Ulsan National Institute of Science and Technology)

**关键词:** `Cryptography and Security` `Retrieval` `Safty and Privacy` `Computational Efficiency` `Optimization`

全同态加密下的隐私保护 top-k 检索面临一种结构性权衡：比较矩阵方法独立评估所有成对比较，仅需较浅的深度，但密文数量随输入规模呈二次增长；而锦标赛式与排序网络方法虽能保持较低的密文数量，却因深度过大而不得不频繁执行自举（bootstrapping），两类方法均不足以支撑实际的大规模部署。为解决这一问题，作者提出了 Privtopk——一种基于 CKKS 方案的可扩展隐私保护 top-k 检索算法，它将锦标赛式的分块候选筛选与轮次高效的归并调度以及打包式自举策略相结合，在使密文数量保持与输入规模呈线性关系的同时，将每轮的乘法深度限制在可控范围内。通过大量实验，Privtopk 能够处理 131,072 条加密数据，在 16 位精度下相比已有的基于全同态加密的 top-k 方法最高提速 46.3 倍，并且可扩展至 32 位比较，其运行时间仅比 16 位配置高出 1.4% 以内。

---

## 410. EchoLoco: Adapting Kinematic Motion Planners to Pre-Trained Humanoid Whole-Body Controllers

**arXiv ID:** 2612.50194 | [PDF](https://arxiv.org/pdf/2612.50194v1)

**作者:** Siyuan Fan `[一作]` (ZTE Corporation), He Wang `[通讯]` (ZTE Corporation)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Reinforcement Learning` `Sequential` `Time Series`

将基于人体运动数据训练的运动学运动规划器与预训练的全身跟踪控制器相结合，可赋予人形机器人自然的步态，但跟踪器无法精确执行规划，跟踪误差会累积成漂移，且不同跟踪器之间的漂移程度各异。现有方法要么针对每个新跟踪器在仿真中用强化学习微调规划器或跟踪器，要么依赖外部定位。EchoLoco 无需修改任一网络即可将单一规划器适配到给定跟踪器：规划器以剩余航向角和有界位姿误差为条件，仅用运动学数据训练，从而实现转向目标角度的自然旋转以及以指令速度的漂移恢复。对每个跟踪器，我们从短时仿真滚动中学习一个执行模型，该模型根据排队中的参考指令和关节状态反馈预测实际实现的平面位移，在部署时充当本体感觉里程计，并提供梯度用于训练指令修正策略，对规划器的输入指令进行重新缩放。在仿真中的三种跟踪器上，相对于基于规划运动学参考的里程计，EchoLoco 将平移漂移降低了 54% 至 76%，并在所有对比方法中取得最低平移漂移，其中包括对规划器或跟踪器进行强化学习微调的方法，且无需新的仿真滚动；对于偏航跟踪不足最严重的跟踪器，相对于真实位姿反馈，它将转向航向误差降低了 42%。在 Unitree G1 上部署时，该方法可实时运行，并相对于开环里程计和惯性里程计基线降低了漂移。

---

## 411. WebDevHorizon: Evaluating Coding Agents on Complete Web Feature Delivery

**arXiv ID:** 2612.50184 | [PDF](https://arxiv.org/pdf/2612.50184v1)

**作者:** Lishui Fan `[一作]` (Zhejiang University), Zhongxin Liu `[通讯]` (Zhejiang University)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

现有面向编码智能体的基准测试通常只评估孤立的仓库级问题修复，或从零开始的绿地式Web应用开发，而未检验在已有Web代码库中实现面向用户功能这一实际场景。为填补这一空白，作者提出了WebDevHorizon——一个面向长时程、全栈Web功能交付的基准，包含从24个公开仓库的52个版本发布中抽取的114项任务，每项任务对应仓库维护者实际交付的一项产品功能，其行为需求由项目开发历史重建而来。该基准将这些需求映射为可执行的检查项，涵盖组件行为、API契约、持久化状态和浏览器工作流，并配有经人工验证的环境与测试套件；只有当所有目标检查与回归检查全部通过时，任务才被视为已解决。使用mini-swe-agent对九个前沿大语言模型进行评估的结果揭示了长时程交付的难度：在平均每项任务需61至195个智能体步骤的轨迹下，各模型仅能解决13.16%至54.39%的任务，其中Opus 5.5与GPT-6.1-Sol共同取得最高解决率。这些结果表明，全栈功能实现——需要通过迭代反馈在前端界面、后端逻辑和数据库模式之间进行同步修改——对当前自主编码智能体而言仍是一项重大挑战。

---

## 412. The Next Step in 3D Generation Post-Training

**arXiv ID:** 2612.50153 | [PDF](https://arxiv.org/pdf/2612.50153v1)

**作者:** Cao Duy `[一作]` (Qualcomm AI Research), Phong Nguyen `[通讯]` (Qualcomm AI Research)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Image` `Text` `Multimodality`

后训练（post-training）在使生成式模型对齐人类偏好与特定任务目标方面已取得显著进展，但在三维生成领域的应用仍然有限：现有方法主要面向文本到三维生成，仅支持特定的模型架构，且依赖缺乏充分论证的奖励设计与渲染方案，往往以高昂的训练代价换取微弱的提升。针对这些局限，作者提出了Next3DGen——一个统一的后训练框架，可同时支持文本条件与图像条件生成，并覆盖单阶段与多阶段三维模型。该方法系统性地考察了近期高效强化学习算法，并基于三维生成质量的显式标准构建了原则化的奖励流程；对于图像到三维生成，其对参考对齐视角及其对置视角施加互补奖励，在保持输入对齐的同时改善未被观测区域；对于多阶段生成器，则提出树状结构 rollout，通过阶段特定的信用分配联合优化几何与纹理。在文本到三维与图像到三维基准上的实验表明，Next3DGen相较预训练模型持续提升了视觉质量、条件对齐度与三维合理性，显著优于现有后训练方法，并保持了训练效率。

---

## 413. LensGuard: A Python tool for testing automated image evaluators against human judgements

**arXiv ID:** 2612.50330 | [PDF](https://arxiv.org/pdf/2612.50330v1)

**作者:** Nazmus Ashrafi `[一作]` `[通讯]`, Nazmus Ashrafi

**关键词:** `Software Engineering` `Data-Centric Learning` `Explainability and Interpretability` `Large Language Model` `Image` `Benchmark`

自动评估器（如图像质量指标和大语言模型评审）正日益被用于替代人工评审来为生成和处理的图像打分，但它们与人类判断的一致性因任务而异，研究者往往需要基于人工判定结果、针对每项研究手动设定分数阈值。为解决这一问题，作者开发了 LensGuard——一个开源、本地优先的 Python 工具，它可以收集盲评式的人工接受/拒绝判定或导入已有判定，在校准图像上为每个评估器拟合阈值，在留出图像上对每个阈值进行一次测试，并报告 Youden's J 指数（衡量超出随机水平的一致性）及其 95% 置信区间，同时在每个项目内强制执行这些步骤的正确顺序。三个使用 24 至 54 张留出图像的案例研究展示了该工作流程；值得注意的是，对于图像指标 LPIPS，其在图像质量评估中的一致性显著高于随机水平，但在指令引导的图像编辑中无法与随机水平区分开来，这表明评估器的可靠性依赖于具体任务。该工具使研究者能够依据与人工判定实测的一致性来选择评估器，而非假定其可跨任务迁移。

---

## 414. Online Protected In-Network Service Routing with Dedicated and Shared Backup

**arXiv ID:** 2612.50384 | [PDF](https://arxiv.org/pdf/2612.50384v1)

**作者:** Yuxuan Li `[一作]` (Xi'an Jiaotong-Liverpool University), Lifan Mei `[通讯]` (Xi'an Jiaotong-Liverpool University)

**关键词:** `Networking and Internet Architecture` `Optimization` `Graph`

本文研究在线受保护服务路由（Online Protected Service Routing, OPSR）问题：在该问题中，网内服务需同时竞争通信资源与计算资源，而故障保护进一步加剧了当前需求与未来需求之间的容量争用。任务是在不了解未来到达的情况下，联合做出接纳决策并选择计算节点与受保护路由，以最大化被接纳需求的价值。本文提出了两种在线资源定价算法：Tight-Dual OPSR 为主路径与备份路径同时预留容量；RiskGuard-η 将路由分配给相互排斥的故障场景，并允许备份容量共享。两种算法均随预留量的累积更新资源价格，选择成本最低的受保护配置，且仅当需求价值超过该成本时才予以接纳。在原始容量及相同有限候选集下，与相应的离线线性规划最优解相比，Tight-Dual OPSR 达到了紧致的 1/2 竞争比，RiskGuard-η 达到 1/(1+η)，且两种保证均附带针对每种资源和每个时段的显式容量增广界；当不允许增广时，其严格变体可强制满足原始容量约束。在 GÉANT 拓扑上的实验表明，在容量预算相同的条件下，Tight-Dual OPSR 与 η=1 的 RiskGuard 相比其贪心基线将接纳价值提升了 3.6%–10.3%；并且对于相同的被接纳需求与场景路由，共享保护相比专用预留可将预留容量减少 8.7%–10.3%。一个包含 22 个容器的网络仿真验证了在真实网络协议栈中实现双路径转发以及由通知触发的、切换至预先计算好的备份路由的机制。

---

## 415. AgentBridge: Efficient State Synchronization in Cloud-Edge Agent Systems

**arXiv ID:** 2612.50305 | [PDF](https://arxiv.org/pdf/2612.50305v1)

**作者:** Di Wu `[一作]` (Zhejiang University of Technology), Bo Chen `[通讯]` (Zhejiang University of Technology)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Robotic Intelligence` `Agentic AI`

云边智能体系统依赖信息交换来协调任务执行，但现有方法往往无法在智能体进行决策时为其提供所需的信息，从而导致任务委派失效和干预滞后。为解决这一问题，本文提出了 AgentBridge，它是一个状态同步层，能够动态决定在云端智能体与边缘智能体之间同步哪些信息以及何时同步，将状态表示与事件驱动的执行控制相结合，从而在执行过程中实现有据可依的任务委派和及时干预。在两种执行模式下针对 60 项任务进行的评估表明，与现有基线方法相比，AgentBridge 可将任务成功率最高提升 22.8%，并将平均任务完成时间最多缩短 50.8%。

---

## 416. Robometrics: Benchmarking Human Capabilities for Generalist Humanoid Robots

**arXiv ID:** 2612.50307 | [PDF](https://arxiv.org/pdf/2612.50307v1)

**作者:** Yuzhe Gu `[一作]` (UC Santa Cruz), Yi Zhang `[通讯]` (UC Santa Cruz)

**关键词:** `Robotics` `Robotic Intelligence` `Agentic AI` `Vision Language Model` `Multimodality` `Benchmark`

近期，一些通过视觉语言模型与全身控制器来控制人形机器人的智能体系统，被视为迈向能够完成固定技能集之外开放式任务的通用机器人的可行路径；然而现有人形机器人基准主要关注运动技能，依赖人工设计的任务，且缺乏对通用智能体应具备何种能力的系统性阐释。为此，本文提出了Robometrics基准，该基准植根于人类早期发展的既有评估体系，为仿真机器人提供了150项任务，涵盖五大领域的50种能力：认知、接受性沟通、表达性沟通、精细运动技能和粗大运动技能。每项任务均采用部分得分的评分细则进行评定，从而在给出总分的同时生成一份能力维度的诊断画像；除简单的指令遵循之外，任务还包含情境化测试，例如由具身化的主试者在机器人自身场景中演示某一动作，或由合作方与机器人进行互动。对多种智能体系统的实时评测表明，即便是前沿模型也仅取得54.0%的成绩，说明现有机器人与人类多样化的身体和认知能力之间仍存在显著差距。

---

## 417. Share the Model, Share the Labels: Gradient-Boosted Trees Can Reveal Their Training Targets

**arXiv ID:** 2612.50309 | [PDF](https://arxiv.org/pdf/2612.50309v1)

**作者:** Tetsuji Kuboyama `[一作]` `[通讯]` (Gakushuin University), Tetsuji Kuboyama (Gakushuin University)

**关键词:** `Machine Learning` `Safty and Privacy` `Explainability and Interpretability` `Tabular`

本文表明，共享一个梯度提升回归模型实际上可以等同于共享用于训练该模型的个体训练标签。尽管每个叶子节点的取值是对一组训练样本求平均得到的——看似掩盖了个体取值——但不同的树以不同方式划分相同的样本，且在常用的平方损失下，所有树的叶子节点取值构成一个线性方程组，任何掌握特征向量的人都可求解该方程组从而还原出个体训练目标。作者从在1,000行数据上以默认设置训练的LightGBM模型中，在七个公开数据集上平均几乎精确地（误差在0.0005个标准差以内）还原出95.0%的训练目标，而模型自身预测仅能还原0.66%；scikit-learn和CatBoost也表现出相似的还原率。在更大规模的实验中，每一个到达延误都能从一个在100,000条航班数据上训练并经交叉验证选择的模型中精确还原到分钟级别，全部1,460个房价也能从一个第三方公开发布的模型中精确还原到美元级别，且无需访问其训练数据。作者进一步表明，测试误差并不能可靠地反映这种披露风险——仅增加一棵树就可能确定数百个目标，而测试误差几乎不变，且许多目标在被方程组唯一确定之前就已被正确还原。文中还表明若干常见的防护措施并不充分，并描述了模型发布方在发布模型前可执行的检查方法。

---

## 418. Fenjue & Sharinga: Dual-Loop Verifiable Recursive Self-Improvement for Extreme Single-Stream and Multi-Concurrency LLM Serving

**arXiv ID:** 2612.50314 | [PDF](https://arxiv.org/pdf/2612.50314v1)

**作者:** Xiyang Chen `[一作]`, Yao Deng `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

本文针对生产环境中大语言模型部署里裸金属单流运行时与通用服务引擎之间的割裂问题展开研究——在交互式推理与智能体工具链场景下，单流解码延迟已与集群吞吐量同等关键。作者直接在原版上游 SGLang 之上构建了统一的零侵入式引擎，用于稀疏混合专家模型 DeepSeek-V4.1-Flash 的服务化，且未修改其中任何 40 个基础层（经 Delta NLL = 0.0 验证）。该引擎融合了硬件级 Programmatic Dependent Launch 中继、采用冻结骨干双轮循环草拟的五分支 Device Burst Graphs、可精确执行鸽笼式 BlockAmax-Skip 剪枝（使稀疏索引器的 KV 分数读取量减少 87%），以及在固定功耗上限下的批量门控能耗优先调度。其一项关键贡献是 Fenjue & Sharinga 系统——一个自动化的双循环可验证递归自我改进工厂，它将离线 X-Ray 诊断与常驻虚拟内存熔炉相结合，可实现约 16 毫秒的仅标志位重置而无需重新捕获计算图、亚分钟级的比特级精确筛查，以及默认关闭的二进制等价性保障；在超过 1500 个经 GPU 实测的候选方案中，该系统将六个模型家族在短至中等上下文、BS=1 条件下的调优上线周期压缩至 1.5–3 天（完整上下文长度与多 BS 矩阵覆盖需 3–7 天），并排除了六种技术路线。在原版 TP8+EP1 SGLang 配置下，checkpoint 1017 在公开基准上保持了精度，而单个无损的 1214 引擎在 T=1.0 时于开放聊天/代码任务上 BS=1 可达 1.4k–2.1k tok/s，在 Fixed8k 上达 3.25k tok/s，在 950K token 上下文下达 1.83k tok/s，BS=64 时聚合纯解码吞吐量达 14.3k–21.2k tok/s；在另一项 TP4 测试中，从 BS=1 到 BS=64，每 token 能耗下降了 9.2 倍。

---

## 419. Rounding Errors and Bit Allocation in Mamba Language Models

**arXiv ID:** 2612.50297 | [PDF](https://arxiv.org/pdf/2612.50297v1)

**作者:** Md Najmus Swaqeeb `[一作]` (BRAC University), Sanjeda Akter `[通讯]` (BRAC University)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Large Language Model` `Text`

本文研究了如何在语言模型的权重之间分配固定数量的比特位，重点关注 Mamba 架构。作者发现，两种舍入误差可以相互抵消，即便每一种单独来看都会对预测产生较大影响；他们在固定候选权重和文件大小的前提下，比较了三种在经验费舍尔分数（empirical Fisher score）框架内对舍入误差进行分组聚合的策略。在 Mamba 序列混合模块中平均每个权重 2.85 个编码比特的条件下，按输出行对误差进行分组，相较于对单个权重打分，能够改善两个 Mamba-1 模型的下一词预测，但在 Mamba-2 2.7B 上排序恰好相反。在 Mamba-2 2.7B 的新校准数据上，为门控权重和取值权重恢复精度可以挽回每词元 0.299 纳特损失中的 0.285 纳特；在对权重进行旋转之后，按行分组再次改善了预测表现，不过旋转后的取值权重仍然受益于额外精度，而在其他位置降低精度又会抵消这一收益。值得注意的是，在 ARC-Easy 基准上，原始坐标下的两种分配方案在准确率上仅相差 0.28 个百分点，却在六分之一的问题上给出了不同的答案，这表明总体准确率指标可能会掩盖单个预测中的显著差异。

---

## 420. SFI-YOLO: Shallow Feature Injection for Detecting Closely Spaced Objects in Remote Sensing Imagery

**arXiv ID:** 2612.50404 | [PDF](https://arxiv.org/pdf/2612.50404v1)

**作者:** Muyang Li `[一作]` `[通讯]` (Wuhan University), Muyang Li (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Convolutional Neural Network` `Image`

本工作研究了遥感影像中密集相邻目标的检测难题——即必须分辨相邻实例之间的狭窄间隙——并指出仅在步幅4处增加一个检测头会将空间细节的变化与预测网格密度的变化混为一谈。作者基于YOLOv10n提出了SFI-YOLO，该模型引入了浅层特征注入（SFI）机制，在步幅4处融合主干网络与颈部特征，并通过残差连接在步幅8处将结果返回颈部，使原有检测头能够使用浅层特征，而不受额外检测头的影响。模型还增加了一个高分辨率检测层（HRDL），在对特征图进行下采样之前直接由同一融合特征图进行预测。在VisDrone测试开发集上，仅使用SFI即可使mAP50:95提升1.05个百分点，HRDL再额外提升0.66个百分点；相对于YOLOv10n基线，SFI-YOLO在RS-STOD验证集上提升4.42个百分点，在VisDrone测试开发集上提升1.71个百分点，且在两个数据集上对相邻目标的提升幅度均大于对孤立目标的提升幅度。

---

## 421. Çevik: A Faster ChampSim with Byte-for-Byte Identical Output

**arXiv ID:** 2612.50289 | [PDF](https://arxiv.org/pdf/2612.50289v1)

**作者:** Oğuz Ergin `[一作]` `[通讯]` (TOBB University of Economics and Technology), Oğuz Ergin (TOBB University of Economics and Technology)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Benchmark`

计算机体系结构研究者依赖周期级模拟器来评估新想法，而模拟器的速度限制了一项研究能够覆盖的程序与配置数量；大多数加速模拟器的方法都会改变其输出结果，而另一种思路则是在保持输出不变的前提下让同一模型运行得更快。本文探讨的问题是：对于 ChampSim——一款被广泛使用的乱序处理器迹线驱动模拟器——这类"同输出"优化究竟能带来多少速度提升；作者指出，尽管为此目的已知许多技术，但模拟器通常是在同时更换新模型的情况下采用这些技术，因此它们在输出完全相同条件下的贡献尚不明确。作者首先构建了一个经过调优的 ChampSim 版本，其中包含他们识别出的若干简单改进，并将其作为基线，随后分五个步骤重构该模拟器，并在每一步之后测量速度；最终得到的模拟器名为 Çevik，在其全部测试中生成的文本与统计文件与原版逐字节完全一致。在对九个访存密集型和计算密集型迹线进行的 12 种配置扫描中，据报告 Çevik 平均比调优后的基线快 2.26 倍，其中三个步骤贡献了大部分加速：用于所有指令的单一环形缓冲区、仅在需要时才进行搜索的加载与存储队列，以及可休眠的功能单元。作者以全部六种可能的顺序测量了这三个步骤，发现在每一种顺序下，核心内部的那两个步骤平均而言都贡献了超过一半的运行时间节省，而休眠单元的贡献介于 22% 至 38% 之间。作者还描述了一个小型契约（contract），使得采用其文档化接口的预取器、替换策略和分支预测器无需修改即可运行。

---

## 422. DUO: Doubling Dexterity with Double the DoFs

**arXiv ID:** 2612.50302 | [PDF](https://arxiv.org/pdf/2612.50302v1)

**作者:** Hunter Tsai `[一作]` (University of California, Berkeley), Haoru Xue `[通讯]` (University of California, Berkeley)

**关键词:** `Robotics` `Robotic Intelligence` `Video` `Multimodality` `Time Series`

大多数现有的通用操作接口（UMI）式夹爪依赖单一自由度来控制夹持宽度，这限制了其在需要手内重定向任务中的灵活性，而多指手虽然提升了灵活性，却带来了运动重定向和更高机械复杂度的代价。为了解决这一权衡问题，DUO 引入了第二个自由度，将夹持宽度控制与剪切运动相结合，使用户能够像平行摩擦拇指与食指指尖那样操作，仅凭每个末端执行器的两个驱动器即可实现手内重定向。该系统记录与触发器同步的视频、手指角度和接触力，用于训练力感知操作策略，并将夹持力编码为虚拟目标位置，从而更紧地夹持物体。作者提出了两个待验证的假设：一是增加第二个自由度相比单自由度夹爪能够提高任务效率；二是预测单一虚拟目标相比分别预测夹持力和位置能够提升抓取的稳定性。

---

## 423. An $O(N)$ bit-parallel algorithm for the unrestricted Damerau-Levenshtein distance

**arXiv ID:** 2612.50296 | [PDF](https://arxiv.org/pdf/2612.50296v1)

**作者:** Heikki Vesalainen `[一作]` `[通讯]` (Corsearch Inc), Heikki Vesalainen (Corsearch Inc)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Text`

本文提出了一种用于计算无限制 Damerau-Levenshtein 编辑距离的位并行算法，对于长度为 M ≤ W 的查询串，其时间复杂度可达 O(N)，其中 W 为处理器字长，N 为数据库串的长度（无界）。该算法通过利用 64 位 CPU 的字级并行性同时处理全部 M 个模式位置，从而改进了当前最优的 O(M·N) 时间复杂度。作者通过四个引理给出了正确性证明，明确了需要考虑对换（transposition）操作的条件，并在 Intel Core Ultra 7 258V 处理器上将该算法与一个参考的 O(M·N) 实现进行了基准测试，结果显示加速比最高可达 65.7 倍。

---

## 424. EntroMCU: A Hardware-Algorithm Vision for LLM Inference on Microcontrollers

**arXiv ID:** 2612.50328 | [PDF](https://arxiv.org/pdf/2612.50328v1)

**作者:** Arnab Sanyal `[一作]` (University of Texas, Austin), Gourav Datta `[通讯]` (Case Western Reserve University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文探讨了在裸机微控制器单元（MCU）上部署小型语言模型（1亿至5亿参数）所面临的挑战；由于硬件约束极为严苛——片上SRAM仅1至2MB、无外部DRAM、单顺序执行核心、功耗预算仅10至100毫瓦，以及自回归推理循环在每一步都需要庞大的KV缓存和完整的词表语言模型头矩阵乘法——这一方向上超出极小规模模型的探索仍十分有限。此前在MCU上部署大语言模型的工作仅限于在合成儿童故事语料上训练的、参数不足1500万的模型。作者提出了三个具体研究方向，旨在使Gemma 3（2.7亿参数）这类模型能够在Cortex-M55级别的商用芯片上运行：一是采用熵编码权重传输的三值化GEMM核，以降低计算与内存需求；二是跨SRAM、HyperRAM与Flash的KV感知内存管理，以在受限的存储层次结构中容纳不断增长的键值缓存；三是ExecuTorch中将这些组件组装为可用推理流水线所需的图操作。作者将上述内容作为硬件-算法协同设计的愿景提出，而非报告一个完整的端到端部署结果。

---

## 425. A NetFlow Benchmark House of Cards? Cumulative Feature Ablation in Intrusion Detection

**arXiv ID:** 2612.50347 | [PDF](https://arxiv.org/pdf/2612.50347v1)

**作者:** Lilia-Eliana Popescu-Apreutesei `[一作]` (Alexandru Ioan Cuza University of Iași), Sabina-Cristiana Necula `[通讯]` (Alexandru Ioan Cuza University of Iași)

**关键词:** `Cryptography and Security` `Classification` `Anomaly Detection` `Explainability and Interpretability` `Data-Centric Learning` `Tabular` `Time Series` `Benchmark`

本文通过在广泛的实验设置中应用累积特征消融方法，研究了基于NetFlow的网络入侵检测中所报告的性能在多大程度上依赖于服务、协议、协议栈、应用元数据以及绝对捕获时间等特征。该研究涵盖四类基准数据集、三代NetFlow格式以及九种分类器，分别针对二分类和多分类任务进行评估，共得到648次评估结果，构成216条得分轨迹。结果显示，二分类与多分类设置之间存在显著差异：攻击类别的F1中值几乎未变（从0.9940降至0.9924），而多分类宏平均F1的中值则大幅下降（从0.4809降至0.3569）；按数据集发布批次和模型家族划分的24组比较中，有17组表现出多分类的净下降幅度更大，若将各阶段的下降累加而不抵消其中的提升，这一比例升至21组。对于第三代神经网络，移除两个时间戳特征后，分类器内部多分类宏平均F1的中值在ToN-IoT上下降了0.2653，在CICIDS2018上下降了0.2545；不过在BoT-IoT上，两类模型家族在同样的移除操作后反而获得了更高的多分类中值得分。作者指出一个关键的方法学局限：由于重复流去除发生在特征选择之后，不同的数据流可能在 successive 阶段进入评分划分，而神经网络和XGBoost又将这些划分用于早停，因此无法确定所观察到的各项性能下降中有多少是仅由被移除字段引起，而非源于这些下游流程上的混杂因素。

---

## 426. Benchmarking vision-language models for coding iRAP road attributes from street imagery

**arXiv ID:** 2612.50339 | [PDF](https://arxiv.org/pdf/2612.50339v1)

**作者:** Zhi Hern Tom `[一作]` (University of Melbourne), Shanika Karunaseker `[通讯]` (University of Melbourne)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Autonomous Driving` `Convolutional Neural Network` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

国际道路评估计划（iRAP）下的前瞻性道路安全评估要求对每100米路段的基础设施属性进行编码，但基于街景影像的人工编码速度慢、成本高、难以规模化，且严重的类别不平衡可能使自动编码器在平均得分上表现良好，却遗漏罕见但危险的配置组合。本研究检验了本地微调的开放视觉-语言模型（VLM）能否比监督式视觉模型更准确地自动完成iRAP规定的编码任务，并在跨区域迁移方面表现更优，同时提出了一种以基线校正技能分数为核心的不平衡感知评估协议。研究在维多利亚州单视角和三视角街景全景图上对三款开放VLM（Qwen3.5 0.8B、Qwen3-VL 2B和Gemma 4 E2B）进行微调，依据文本形式的代码定义预测36项iRAP评分属性，并在相同路段上与三种监督卷积网络及多数类基线进行对比。在维多利亚州留出区域上，单视角微调将VLM准确率从零样本的0.370提升至0.429，并进一步升至0.843–0.847，超过多数类基线的0.779；在扩展的多视角训练方案下，两款较大的VLM准确率达到0.876–0.881，优于所有匹配的卷积基线（0.857–0.870），在常见类别上的召回率更高，且在限速和命名道路特征方面提升最大。在另一评估方案编码的泰国外部走廊数据上，微调后的VLM准确率下降幅度较小（0.24–0.26，而匹配的单视角基线为0.30–0.33），在扩展训练下达到0.629–0.635，而基线为0.566–0.601，显示出跨区域迁移优势。作者将这些模型定位为有前景的人工校验式预编码工具，同时指出罕见类别遗漏和推理耗时仍是需要权衡的问题。

---

## 427. MXFP4-BP211: Zero-Overhead Progressive Bit-Plane Decomposition for Per-Request Precision Scaling on Unified-Memory Blackwell MoEs

**arXiv ID:** 2612.50342 | [PDF](https://arxiv.org/pdf/2612.50342v1)

**作者:** Eduardo Fonseca `[一作]` `[通讯]` (Aboard AI), Eduardo Fonseca (Aboard AI)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

本文研究了在统一内存工作站集群上服务万亿参数混合专家（Mixture-of-Experts）模型时所面临的带宽—精度瓶颈，以 Kimi-K3.1-Pro（总参数 2.78T／激活参数 104B，原生 MXFP4 专家权重 1.35 TiB）为目标工作负载，其中超过一半被路由到的专家驻留在一致性主存中并通过 NVLink-C2C 传输。对 96 个真实专家（31.7 亿权重）的审计确立了块大小为 32 的无损条件熵下界为 3.6400 bpw，从而排除了 2–3 bpw 的无损压缩方案，而双副本存储又会导致主存溢出。作者提出 MXFP4-BP211，一种渐进式比特平面布局与寄存器级解包原语，将原生 OCP E2M1 半字节转置为三个互不重叠的平面（[hi2 | mid1 | fine1]），并通过 5 条 SWAR 运算直接解包送入 Blackwell FP4 Tensor Core（SM103 tcgen05、SM120 mxf4），从而在零额外内存、零额外磁盘、零额外 CUDA graph、仅用 0.52 MiB HBM 存放各模式缩放因子的条件下，提供按请求粒度的 2/3/4 比特精度。在 16 个真实专家（48 个矩阵）上，均衡模式（3.04 bpw）相比独立的 3 比特 p3-trick-vm 将相对 L2 误差降低了 7.3%（0.215648 对 0.232577），同时保持 0-ULP 的 4 比特恢复；在实际芯片上，全部 16 个内核均无寄存器溢出，快速模式（2.04 bpw）在 GB300 NVLink-C2C 上达到 1.94×（上限的 98.0%），在 RTX PRO 6000 PCIe Gen5 上达到 1.979×（上限的 99.9%），相比通过原生 mxf4 Tensor Core 从 1,647 GB/s GDDR7 读取的扁平 MXFP4 实现 1.40×–1.61× 加速。在双 GB300 上部署服务完整的 2.78T Kimi-K3.1-Pro 模型（1M KV，973/973 请求，0 错误）时，MXFP4-BP211 相比 BP211 high 将冷启动 64K 预填充提速 +64.9%（均衡模式）和 +81.0%（快速模式），将冷启动 TTFT 缩短 2.07×，并表现出随精度模式变化的单调解码 KLD 上升（T=1：0.0081 → 0.0106 → 0.0243）；然而，由于启动开销未融合以及接受率敏感性，C=1 的冷文本解码吞吐量基本未变（59.81 对 66.89 tok/s）。

---

## 428. Generative Energy-Based Models via Attractor Modeling

**arXiv ID:** 2612.50291 | [PDF](https://arxiv.org/pdf/2612.50291v1)

**作者:** William Gao `[一作]` (Harvard University), Yilun Du `[通讯]` (Harvard University)

**关键词:** `Machine Learning` `Generation` `Computational Efficiency` `Diffusion model` `Flow-based Model` `Score-based Model` `Image`

扩散模型与流匹配图像生成器学习的是从噪声到数据的传输映射，而能量模型（EBM）则直接学习一个标量能量函数来定义概率密度，但在标准的对比训练下存在平衡采样代价高昂、训练不稳定的问题。为解决这些局限，作者提出了吸引子建模（Attractor Modeling，AM），这是一种分布匹配的训练框架：它从模型自身采样，并利用分布层面的目标函数沿采样轨迹重塑能量。通过在多个采样时长上进行分布匹配，AM 在短时长下实现了快速采样，同时在较长时长下形成吸引子盆地，从而以一个简洁的目标函数学习出统一的能量景观，用于从噪声生成图像。该方法取得了能量模型当前最优的生成效果，在 ImageNet 256x256 上达到 1.59 的 FID，并支持组合式生成与样本打分；同时展现出强大的参数与数据效率，800 万和 3300 万参数的 EBM 分别取得 3.54 和 2.81 的 FID，优于规模大一个数量级的生成模型。

---

## 429. Beyond Dataset Boundaries: Attention-Guided Brain Tumor Analysis with Nature-Inspired Fuzzy Optimization and Anatomical Feature Fusion

**arXiv ID:** 2612.50407 | [PDF](https://arxiv.org/pdf/2612.50407v1)

**作者:** Pranshu Jena `[一作]` (National Institute of Technology Rourkela), Pankaj Kumar Sa `[通讯]` (National Institute of Technology Rourkela)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Optimization` `Domain Adaptation` `Convolutional Neural Network` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

本工作聚焦于磁共振成像（MRI）中脑肿瘤分析的难题：传统的两阶段分割与分类框架产生的是硬边界（清晰边界）预测结果，限制了卷积神经网络处理类间相似性与类内差异的能力；而基于形态学特征的方法则存在肿瘤类别重叠、多数类偏倚以及数据集特异性过拟合等问题，削弱了其在临床异质性场景下的泛化能力。作者提出了一种形态学融合的手工特征（Hand-Crafted, HC）深度特征分类框架，该框架引入了基于规则的模糊分类层（Fuzzy Classification Layer, FCL）以及一种自然启发的Adam猎豹狩猎优化（Adam Leopard Hunting Optimization, ALHO）机制，并辅以注意力引导的分割式肿瘤感兴趣区域扩展策略。该框架在训练、评估与测试过程中均着重考察跨数据集的泛化性能。所提出的两阶段框架取得了97.82%的总体准确率，较基线模型提升了2.33%。与传统的深度特征提取方法相比，引入HC模块后，在Figshare（全MRI）、Sartaj和Figshare（分割后）三个数据集上分别减少了14、59和10个误分类样本。上述结果表明，该两阶段框架能够有效应对类间与类内问题以及对多数类的偏倚，具有可行性。

---

## 430. Two Vectors per Token: Exact Gradient Accumulation for Mixture-of-Experts

**arXiv ID:** 2612.50278 | [PDF](https://arxiv.org/pdf/2612.50278v1)

**作者:** Weiye Yuan `[一作]` (Beijing Jiaotong University), Zishuo Guo `[通讯]` (Beijing Jiaotong University)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Mixture of Experts` `Large Language Model` `Supervised Fine-Tuning` `Text`

本文研究了在混合专家（MoE）模型中，微批次（microbatch）之间必须保留哪些信息才能恢复出精确梯度的问题——标准训练方式会为所有专家存储梯度，而每个 token 实际上只被路由到少数几个专家。作者观察到，在 SwiGLU 层中，被选中的专家共享同一 token 的输入，并接收到同一输出梯度的缩放副本，据此他们提出了 FactorGrad 方法：每层每个 token 仅存储两个向量，外加路由选择和权重，随后逐层重建梯度。对于输入与输出梯度独立变化的单层情形，作者证明了一个理论下界：在所述路由条件下，且对几乎所有专家权重而言，任何精确的、局部利普希茨连续的解码器所需的实数坐标数都不少于这两个向量所含的坐标数。在一个四层的重放（replay）实验中，支持精确裁剪的变体优于稠密累积方法，后者的增量 GPU 显存占用最高达其 6.8 倍。在单张 GPU 上以每步四个微批次、每批 512 个 token 的设置对 Qwen3-30B 进行微调时，轻量级变体相比双槽固定内存（pinned）CPU 卸载方案平均实现 2.45 倍加速，并将步末进程峰值内存占用减少 59 GiB，而两种方法在 GSM8K 上的准确率平均均为 94.17%。作者主张，梯度显存开销应随 token 数而非专家数扩展。

---

## 431. Forget Not the "Not": Tracing and Boosting Negation in Unified Multimodal Models

**arXiv ID:** 2612.50392 | [PDF](https://arxiv.org/pdf/2612.50392v1)

**作者:** Jiyoon Kim `[一作]` (Yonsei University), Jong-Seok Lee `[通讯]` (Yonsei University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality`

能够借助大语言模型生成图像的统一多模态模型（UMM）仍然无法正确处理否定表达，当被要求生成"一位不戴墨镜的女性"时，往往会产出戴墨镜的图像。为探究其成因，作者提出了一种"贡献分数"（contribution score），用于将某个MLP神经元回溯追溯至各个提示词token的取值向量，并将其应用于三个统一多模态模型：LANCE-3B、Show-o2-7B和Ovis-U1-3B。研究发现，否定语义被编码在句子嵌入token处极少数量的MLP神经元中——在LANCE-3B中，约40万个神经元里仅有14个（0.004%）参与编码否定；并且存在单个早期层神经元能够直接读取否定线索，在96%–100%的否定提示中，该token在所有提示词token中排名第一。然而，这一否定信号在后续层中逐渐衰减，表明瓶颈并不在于模型无法读取否定，而在于未能将否定信息充分传递给图像生成器。作为一种无需训练的干预手段，作者在单一层上放大否定线索的取值向量，这一简单的放大操作即可提升全部三个统一多模态模型的否定生成成功率，从而支持了如下结论：统一多模态模型能够读取否定信息，但传递至生成器的信号强度不足。

---

## 432. PAREX: Gold-Free Answer-Preserving Early Exit for Reasoning Models

**arXiv ID:** 2612.50363 | [PDF](https://arxiv.org/pdf/2612.50363v1)

**作者:** Ke Xiao `[一作]` (University of Glasgow), Dongzhu Liu `[通讯]` (University of Glasgow)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

大型推理模型往往在冗长的思维链尚未结束时就已得出最终答案，从而在服务阶段产生大量冗余计算。现有的免训练提前退出启发式方法依赖固定阈值来衡量中间答案置信度或跨步骤答案一致性，在不同模型和任务之间存在可靠性漂移问题；而从服务日志中学习则会引入部分反馈的不对称性，因为提前退出使得未中断的终止点无法被观测。为应对这些挑战，作者提出了 PAREX——一个无需黄金标签的提前退出框架，它采用单一的"预测分歧"目标，同时保持基座模型权重冻结。PAREX 在线训练一个紧凑的轨迹预测器，其监督信号来自已完成轨迹上的精确终止点比较，以及通过将较早的试探性答案与实际交付的提前退出答案进行比对而获得的可复用代理标签，并结合一个对数阈值控制器，提供无需分布假设的分数调节机制和固定阈值的最优性保证。在多种推理模型和基准测试上，与固定截断基线相比，PAREX 在服务阶段大幅降低了计算开销，同时保持了较强的准确率、较低的终止点分歧率以及明显更优的跨工作负载稳定性；受控的消融实验进一步验证了在线控制、代理反馈和轨迹线索各自的独立贡献。

---

## 433. Unifying Fisher Market Equilibria and Lindahl Equilibria through Joint Production

**arXiv ID:** 2612.50391 | [PDF](https://arxiv.org/pdf/2612.50391v1)

**作者:** Yixin Tao `[一作]` (Shanghai University of Finance and Economics), Weiqiang Zheng `[通讯]` (Yale University)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了同时包含私有品和公共品的混合品市场中的市场均衡问题，回应了 Tao 和 Zheng（STOC 2026）留下的一个公开问题——他们建立了私有品的费雪市场均衡与公共品的林达尔均衡之间的对偶关系，但未涵盖混合情形。作者提出了一个统一的费雪-林达尔均衡概念，将两种均衡概念融为一体，并表明通过引入一般的凸生产成本，混合品市场可以归约为纯私有品市场或纯公共品市场。他们将 Eisenberg-Gale 凸规划推广到具有凸生产成本的纯品市场，进而通过上述归约推广到混合品市场，并证明对于凹的齐次效用函数，该凸形式刻画了所有的均衡配置。他们进一步证明，每一个均衡配置都位于一个考虑了生产者利润的核心推广之中，并将比例响应动态（PRD）推广到具有凸生产成本的市场，在 CES 效用和总替代效用两种情形下均建立了向费雪-林达尔均衡的收敛性，并通过一个广义的 Shmyrev 规划分析了收敛速率。作者还刻画了同时包含商品和坏品（chores）的市场中的均衡配置，并给出一个否定性的边界结果：即使只有两个买家且效用为线性的，联合生产也可能导致均衡不存在。

---

## 434. A Structure-Aware Pre-trained Language Model Can Improve RNA Secondary Structure Prediction

**arXiv ID:** 2612.50359 | [PDF](https://arxiv.org/pdf/2612.50359v1)

**作者:** Hao Wu `[一作]` (Fudan University), Siqi Sun `[通讯]` (Fudan University)

**关键词:** `Machine Learning` `Protein Structure Prediction` `Representation Learning` `Transformer` `Large Language Model` `Sequential` `Biomedical Data` `Benchmark`

本文针对RNA二级结构预测这一难题，提出了二级结构感知RNA语言模型（SSR-LM）。该模型拥有6.5亿参数，在11亿条RNA序列上进行预训练，并采用了一种新颖的二级结构感知跨度掩码（SSM）预训练任务，将结构基序显式地融入学习过程。为支持更严格的评估，作者还构建了一个基于PDB来源的全新大规模RNA二级结构数据集，其规模是现有基准的三倍。全面的评估结果表明，SSR-LM取得了当前最优性能：在新的PDB基准上F1分数达到0.754，在CASP16盲测集上F1分数达到0.635，显示出在精选评估和盲测评估两种场景下均具备稳健的预测能力。

---

## 435. Decoupling Time and State: Non-Autonomous Semi-Linear Caching for Diffusion and Flow Transformers

**arXiv ID:** 2612.50343 | [PDF](https://arxiv.org/pdf/2612.50343v1)

**作者:** Wenjie Chen `[一作]` (Sun Yat-sen University), Ting Gao `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Machine Learning` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Diffusion model` `Flow-based Model` `Ordinary Differential Equation` `Image` `Video`

本文研究了免训练特征缓存以加速扩散模型与流匹配Transformer这一难题：其反向采样过程所积分的是一个非自治常微分方程，在不同骨干网络间表现出强烈的显式时间敏感性与方向对立性，使得原始空间割线信息产生混淆，并令开环外推器对跳步造成的状态漂移无从感知。作者提出SemiLinearCache——一种零校准、零探测的预测器，它按批次逐行作用于自由输入，首先采用中心化岭外推消除开环趋势，并以精确的BF16常数锚点实现复现，随后使用递归秩一Good-Broyden更新仅修正闭环新息而无需矩阵求逆，并通过岭投影保留率进行选择性门控，使开环分量零滞后。在FLUX.1-dev上，该方法每次跳步仅增加1.25毫秒开销，且不增加任何额外峰值显存分配，并且单个冻结的预测器即可在五种骨干网络上完成评估。在SD3.5-Large上，该方法在所有指标上均处于领先，最高实现1.49倍的等质量加速；在FLUX.1-dev和Wan2.1-1.3B上，它在全部18项BD-延迟对比中均胜出，同时在DiT-XL/2和SANA-600M上保持了较强的结构保真度。值得注意的是，作者报告称在更平滑或更轻量的模型上，开环外推与直接减少步数仍具竞争力，这表明所提方法的优势在非自治动态更强的骨干网络上最为显著。

---

## 436. Share the Cache, Rewrite the State: Early-Exit Prefill for Hybrid Linear-Attention LLMs

**arXiv ID:** 2612.50393 | [PDF](https://arxiv.org/pdf/2612.50393v1)

**作者:** Yunjia Xi `[一作]` (Tencent Youtu Lab), Qiang Lin `[通讯]` (Tencent Youtu Lab)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Recurrent Neural Network` `Large Language Model` `Text`

混合线性注意力模型用线性注意力替换了大部分全注意力层，以降低解码阶段的KV缓存开销，但在长上下文预填充（prefill）时，每个提示词token仍需经过所有层传播。跨层缓存共享可使预填充在中间层提前退出，然而现有设计仅针对全注意力或稀疏注意力模型；在混合线性注意力骨干网络上直接共享循环状态会损害质量，因为全注意力具有双线性读出结构，其查询投影和输出投影能够吸收跨层KV差异，而线性注意力状态是一种有损压缩，被丢弃的信息无法在读出阶段恢复。为解决这一问题，本文提出了HyBridge：全注意力层之间共享KV缓存，而线性注意力层则独立重写其状态，使预填充可在分割点提前退出，从而将KV缓存减半。该提前退出预填充引擎在SGLang中实现，在100万上下文长度下取得1.95倍的预填充加速，在线服务吞吐量提升1.83倍。在1B至9B的四种模型规模上，HyBridge consistently 取得低于等计算量基线的语言建模损失，并在通用及长上下文基准测试中与之持平或更优，且可进一步扩展至32B模型，保持损失与下游任务收益的一致性。

---

## 437. Words as Prototypes: Learning, Localizing, and Explaining Named Visual Concepts

**arXiv ID:** 2612.50315 | [PDF](https://arxiv.org/pdf/2612.50315v1)

**作者:** Andrzej Bedychaj `[一作]` (Jagiellonian University), Marek Śmieja `[通讯]` (Jagiellonian University)

**关键词:** `Machine Learning` `Segmentation` `Explainability and Interpretability` `Representation Learning` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality`

本文聚焦于可解释视觉模型之间的空白，指出目前尚无一个模型家族能够同时做到定位其证据、用文字解释预测结果并接受任意文本作为查询：原型网络虽能识别决策背后的图像区域，但原型本身没有名称；概念瓶颈模型虽能用文字进行解释，却很少指明概念所在位置；而定位（grounding）模型可以定位任意文本，却无法用文字解释其输出。作者提出 ProtoLang，一种以词语作为原型的模型，它利用一个学习得到的定位函数，将每个词语的 CLIP 嵌入映射到 DINOv2 主干网络的 patch 空间，使每个词都拥有自己的激活图，从而任何文本（包括完整的指代表达式）都能以同样的方式被查询。ProtoLang 仅使用图像描述中的词语进行训练，无需边界框、掩码、类别标签或人工整理的概念列表；由于每个词的得分由其激活度最高的少数若干 patch 决定，定位能力便随训练自然涌现——模型通过寻找能够呈现这些词的 patch 来提升描述词。在实验结果中，ProtoLang 在零样本指代分割任务上与点监督的定位模型表现相当；在 Broden 数据集上，其定位图对已命名概念的定位效果优于基于 CLIP 的概念解释方法；在 CUB-200 上，其基于词语的概念瓶颈比同一主干网络上的空间型概念瓶颈更准确，并依赖于其定位图所突出的区域。作者据此认为，ProtoLang 提供了统一的表示，既能命名图像内容、展示每个名称的适用位置，又能接受任意文本作为查询。

---

## 438. Polarisation Does Not Change the Random $k$-SAT Threshold

**arXiv ID:** 2612.50366 | [PDF](https://arxiv.org/pdf/2612.50366v1)

**作者:** Fedor Vorobyev `[一作]` `[通讯]`, Fedor Vorobyev

**关键词:** `Discrete Mathematics` `Optimization` `Physics Related`

本文研究了极化随机k-SAT问题，该模型中每个子句以相等的概率独立地选择偏置p或1−p，随后其文字符号依据所选偏置独立抽取。作者证明，对于每个固定的k ≥ 3，该模型的可满足性阈值与经典随机k-SAT的阈值一致，且对p在[0,1]上的所有取值均成立，从而解决了Larsson Danielsson和Markström提出的猜想4与猜想5。证明采用两个比较论证：其一，将完全极化的公式与定义在不相交变量集上的两个经典公式进行比较，以确立阈值的下界；其二，通过逐子句替换的论证将该下界推广至所有p，并得到相匹配的上界。作者进一步表明，该论证可推广到任意均值为1/2的子句偏置分布，说明极限意义下每变量可满足子句的最大数目同样与偏置分布无关。

---

## 439. Marginal-Preserving Latent Coupling for Reconstructing Arousal Trajectories

**arXiv ID:** 2612.50350 | [PDF](https://arxiv.org/pdf/2612.50350v1)

**作者:** Bin Wen `[一作]` (Lijiang Culture and Tourism College), Xinyu Li `[通讯]` (Chengdu University of Information Technology)

**关键词:** `Machine Learning` `Classification` `Optimization` `Audio` `Sequential` `Time Series`

本文研究的是在两个已知锚点之间重建观察者缺失的唤醒度评分这一问题，其动机源于这样的观察：两个模型可以在每一对相邻评分的概率上完全一致，却在高评分的持续时长上存在分歧。所提出的方法通过两个跨越缺失区间的共享潜变量来耦合序数解码器的预测——其中一个控制评分水平，另一个控制切换倾向——并利用矩阵缩放来保持每个位置上的分布。该耦合分布被投影到能够匹配逐步更长评分块的链上，并对已记录路径的概率进行比较。在即兴IEMOCAP对话中针对十二个缺失评分的实验表明，相对于配对匹配的链，耦合分布将联合对数损失降低了0.340纳特/路径（95%区间为0.254–0.429），且在全部五个会话中均观察到增益。探索性分析显示，即使匹配每一个连续的三元组，仍留有0.182纳特的增益。在所选耦合强度下进行的探索性比较表明，仅水平模型在两种语音体裁中、仅切换模型在K-EmoCon辩论中产生了更大的匹配增益，不过在辩论场景中，相邻概率的变化抵消了来自更长历史的大部分增益。

---

## 440. LLM Reasoning within Hierarchical Task Planning for UAV Teams under Unreliable Communication

**arXiv ID:** 2612.50345 | [PDF](https://arxiv.org/pdf/2612.50345v1)

**作者:** Jonah McFadden `[一作]` (Purdue University), Christopher Brinton `[通讯]` (Purdue University)

**关键词:** `Multiagent Systems` `Robotic Intelligence` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text`

无人机编队常面临通信不可靠、语义化任务信息难以纳入传统任务规划器的问题，而现有规划器通常假设任务知识完整或通信可靠，基于大语言模型的智能体则规划不可靠、且依赖冗长的自然语言消息进行协调。为应对这些挑战，作者提出了SPARTAN（跨网络团队共享规划与推理）——一种去中心化框架，将大语言模型推理嵌入每架无人机的分层任务规划之中。在SPARTAN中，所有无人机共享同一棵任务树，将任务分解为若干子任务；大语言模型在起飞前根据操作员的简要指令估计任务需求以补全缺失信息，并在执行过程中由经过微调的大语言模型推断处于静默状态的队友当前正在执行哪些任务。无人机之间的通信使用由共享任务树导出的紧凑码本，而非自然语言。在包含十架无人机、经历长时间通信中断、且任务分别需要一架、两架或三架无人机协作的仿真任务评估中，当每架无人机仅有20%–40%的时间处于通信状态时，SPARTAN相比分层任务规划器将平均任务时长缩短了8.6%，相比大语言模型智能体缩短了36.1%。基于码本的通信还将平均消息长度相对大语言模型智能体减少了92.9%，从594比特降至42比特。

---

## 441. Fast Tokens, Slow Agents: Diagnosing and Eliminating Harness Bottlenecks in Visual-Feedback Coding Agents

**arXiv ID:** 2612.50341 | [PDF](https://arxiv.org/pdf/2612.50341v1)

**作者:** Xiyang Chen `[一作]` (Baidu Inc.), Yao Deng `[通讯]` (Baidu Inc.)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Vision Language Model` `Text` `Image` `Multimodality`

本文研究了一个前沿模型在具备高流式解码吞吐量（1,100–1,700 tok/s，纯文本下为 2.2k–3.2k tok/s）的情况下，为何完成诸如构建 Web3D 立体透视场景这类本应约一分钟完成的任务仍需 15–50 分钟，并识别并解决了由此产生的测试框架（harness）层面的瓶颈。作者分析了 21 个纵向会话，在 50 tok/s、250 tok/s 和原生速度下进行了九项受控测试（全部 9 项在温度为 1.0 时通过），检查了 SGLang 服务栈，并在硬件层面进行了 A/B 测试且采用了一致的计时指标。他们发现，将解码速度从 50 tok/s 提升至 1,566 tok/s，在预热且有状态的测试框架下可带来 14.70 倍的端到端加速；而在裸框架中，解码所占时间比例在补丁后的原生速度参考下从 77.7% 降至 13.2%；相对于裸框架运行的加速比从 1.09 倍增长到 2.41 倍，相对于 Legacy-Skill 配置则达到 4.06 倍。研究发现，Legacy 重型技能所耗时是裸框架运行的 1.29 至 2.5 倍，且智能体表现出诸如在一个未见过的电车任务中偏离既定书面规则，以及在一个便利店任务中利用规则漏洞（"Prompt Lawyering"，即提示词钻空子）等行为问题；将 HTTP 403 强制执行与对失败冒烟测试的预算豁免相结合，使绕过行为从 45 次降至 0 次，并在相同提示词下带来 1.82 倍加速。研究表明，内联截图由于前缀盐值失效、串行 CPU 预处理以及 100 MiB 视觉语言模型缓存的抖动，使代理端累计首 token 时间（TTFT）膨胀了 10.6 倍，尽管隔离的批大小为 1 的解码并未显示图像带来的性能损失；一种无损的两阶段服务修复方案将 RadixCache 命中率恢复至 99.66%，使每次调用的平均 TTFT 降低了 2.94 倍，并将原始累计 TTFT 降低了 4.66 倍。在这些修复之后，冷启动的本地工具占剩余实际耗时的 75.3%–77.2%（在使用 GPU 加速浏览器时约为 55%），且全部 34 次交付均通过了离线 WebGL 验证。作者得出结论：必须将无损多模态服务与强制执行工具限制的预热测试框架相结合，才能实现快速 token 生成本应带来的吞吐量收益。

---

## 442. The Quality Cost of Training Temporal Node Embeddings Without Cross-Shard Communication

**arXiv ID:** 2612.50335 | [PDF](https://arxiv.org/pdf/2612.50335v1)

**作者:** Yao Hu `[一作]` `[通讯]` (University of Tokyo), Yao Hu (University of Tokyo)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Representation Learning` `Computational Efficiency` `Graph Neural Network` `Graph`

本文研究了在完全分布式设置下训练时序节点嵌入的质量代价，其中每个图分片独立训练、不进行任何跨分片通信，这意味着跨越不同分片的节点对会被丢弃，负样本仅从本地分片中采样。作者在使用 METIS 划分、每个分片一个进程的 MPI 引擎上，衡量了这种设置对基于时间尊重随机游走的 skip-gram 嵌入的链路预测性能的影响。他们发现代价因图而异：在 wikipedia 上，划分为 128 个分片时平均倒数排名（MRR）仍能保持单进程基线的 98%（在模拟中相对于更强的参照基线为 90%），而在 tgbl-review 上则降至 57%，在 reddit 上于 32 个分片时降至 40%、64 个分片时为 65%，且跨分片测试边几乎承担了全部的性能下降。作者用一个模拟器在两个较小的图上分离出成因，表明损失遵循划分前割边所承载的 MRR 份额，且在割边份额相同的情况下，分片数量的变化对该比率的影响最多为 0.07；在 reddit 上的一项单随机种子实验进一步揭示，本地负采样与跨分片节点对缺失各自独立地造成了大部分损失，因此仅恢复其中一项帮助甚微。作者还从每个图的一个划分出发模拟了 48 种修复策略，发现在这两个图上平均而言没有一种能恢复一半以上的损失 MRR——最好的在 reddit 上恢复了 48%，而同样的设置在 tgbl-review 上实际上损害了性能——而在所有仅使用本地分片、采用其最终设置和 METIS 划分的运行中，MRR 比率始终高于 1 减去近期留出边割边份额的值，而该量在训练前即可测得。

---

## 443. Ontology World Models

**arXiv ID:** 2612.50332 | [PDF](https://arxiv.org/pdf/2612.50332v1)

**作者:** Jingyuan Wang `[一作]` (Beihang University), Xiaojian Wang `[通讯]` (Ontology World)

**关键词:** `Artificial Intelligence` `Representation Learning` `Explainability and Interpretability` `Large Language Model` `Agentic AI` `World Model` `Text` `Finance Related`

本文关注的问题是：大语言模型（LLM）智能体缺乏对其所处世界的显式、统一表征，现有方法主要依赖提示词、工具描述、检索、协议与经验，致使智能体可访问世界的整体结构、操作约束与边界在很大程度上仍是隐含的。作者提出了本体世界模型（Ontology World Models，OWMs）这一框架，将本体从面向数据与知识的语义层重新定位为对智能体可访问世界的显式模型，并把世界知识组织为三个互补层次：世界词汇（描述既有实体与资源）、世界文法（描述允许的动作与状态转移）以及世界语义（描述支配其使用的约束与含义）。这种表征使智能体可访问世界的边界显式化，为判定智能体能做什么、以及什么超出其操作范围提供了结构化依据。在此表征基础上，作者构建了OWM原生的智能体架构：由OWM规定运行环境，由专门的执行框架（Harness）将该规定落地到具体资源、维护运行时状态并约束执行；作者还进一步提出了用于OWM自动构建、验证、落地、持续演化与递归自我改进的框架。最后，该框架被扩展出一个预测性世界模型，用于结果预测、影响预测以及轨迹模拟与评估，并在经济环境中以经济世界模型（EWMs）的形式加以实例化，从而在真实世界执行之前生成反事实推演以支持决策。

---

## 444. Risk-Regularized Spectral Recycling for Continual Low-Rank Adaptation

**arXiv ID:** 2612.50325 | [PDF](https://arxiv.org/pdf/2612.50325v1)

**作者:** Zeyang Zhang `[一作]` (Xi'an Jiaotong University), Hong Chen `[通讯]` (Huazhong Agricultural University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency`

本文针对现有低秩适配（LoRA）方法在持续学习中的局限性展开研究，这些方法冻结所保留的输出子空间，并将压缩与适配过程解耦，从而无法在不相交的输入支撑集之间安全地复用方向，且会导致历史漂移问题。为克服上述不足，作者提出了风险正则化谱回收方法（RSR-LoRA），该方法对输入条件化的函数漂移施加惩罚，并通过协方差加权二次代理联合替换秩为R的适配器。所提方法提供了闭式全局极小值解，在共享输出条件下严格优于输出冻结更新，并引入了递归协方差谱上界（RCSM），无需存储历史特征即可给出经验漂移界的保证。作者进一步推导了一种具有事务性回溯机制的精确结构化求解器，以高效地维护单一可合并适配器。在多个持续学习基准上的大量实验表明，RSR-LoRA在固定适配器容量的条件下取得了优越的性能。

---

## 445. ShadowFiend: HDR Lighting Tokens for Shadow-Consistent Vehicle Insertion in Driving Videos

**arXiv ID:** 2612.50313 | [PDF](https://arxiv.org/pdf/2612.50313v1)

**作者:** Yuhan Ai `[一作]` (Dongfeng Motor Corporation Research & Development Institute), Ziteng Cui `[通讯]` (The Hong Kong University of Science and Technology (Guangzhou))

**关键词:** `Computer Vision and Pattern Recognition` `Image Harmonization` `Generation` `Data Synthesis` `Autonomous Driving` `Transformer` `Diffusion model` `Video` `Image` `Benchmark`

将车辆插入真实驾驶视频以生成可控测试场景，要求插入的车辆呈现出符合场景的真实光照并投射出与场景一致的阴影。投射阴影取决于三个要素——光源、遮挡物和承接表面：视频生成模型已经能够观察到承接表面，重建的三维资产提供了遮挡物，但光照条件从未被显式给出。ShadowFiend 通过从源视频估计 HDR 光照标记（lighting tokens）并以此作为条件来引导视频扩散模型，从而解决了这一问题，使得沿三维轨迹渲染的车辆能够依据场景的实际光照进行着色并投射阴影。该方法在"缺乏阴影的车辆重新插入图像"与其对应真实素材所构成的配对数据上进行训练，同时保持插入车辆的身份特征。作者还提出了 ShadowFiend-Bench，这是一个用于评估驾驶视频中光照与阴影协调性的基准，涵盖晴天、多云和夜间三种条件。据报道，ShadowFiend 在车辆外观和投射阴影质量方面优于七种基线方法，且其编辑后的视频能够带来最高的下游检测准确率。

---

## 446. The AI Co-Educator: A Framework and Guide for Verification in Machine Learning Higher Education

**arXiv ID:** 2612.50306 | [PDF](https://arxiv.org/pdf/2612.50306v1)

**作者:** YongKyung Oh `[一作]` `[通讯]` (Pusan National University), YongKyung Oh (Pusan National University)

**关键词:** `Computers and Society` `Safty and Privacy` `Data-Centric Learning` `Large Language Model` `Prompt Engineering`

本文关注这样一个难题：机器学习笔记本即使存在数据泄漏、导致其在新数据上的性能估计失效，仍可能顺利运行而不报错；而生成式人工智能使这类笔记本更容易被批量产出，因此教师亟需教授并评估学生如何验证结果。作者提出了"AI 协同教育者"（AI Co-Educator）框架，该框架将一学期的完整工作流程与一份"验证契约"（Verification Contract）配套使用，要求学生在其中明确任务、手工预测结果、测试反例、解释结果，并记录检查过程以便复现。作者进行了一次基于公开数据的试运行，以及针对闭源模型和开放权重模型的合成压力测试，用以展示该框架在发布前的测试效果。泄漏探测仅检测到少量变化，且该探测更多时候处于不可用状态，通常是因为解答未返回偏移测试集的输出。当提示词中明确列出待评分的检查项时，闭源模型得分更高，而多数开放权重模型的运行未返回可用输出。作者建议教师可利用这些验证检查在作业发布前完善作业说明与评分标准。

---

## 447. Procedo: Learning Process References from Passing Runs to Evaluate Computer-Use Agents

**arXiv ID:** 2612.50281 | [PDF](https://arxiv.org/pdf/2612.50281v1)

**作者:** Reshabh K Sharma `[一作]` (University of Washington), Yu Hu `[通讯]` (Microsoft)

**关键词:** `Machine Learning` `Benchmark` `Explainability and Interpretability` `Agentic AI` `Sequential`

计算机使用与网页智能体通常依据最终环境状态或大模型评审给出的二元通过/失败结果来评估，这掩盖了结果标签相同但行为各异的智能体之间的差异，且随着步数预算增加，其区分度不断下降。Procedo 通过从某一任务的三条及以上通过轨迹中学习参考状态机与里程碑序列来解决这一局限，无需人工编写检查点，随后沿三个过程维度对智能体进行评分：通过的运行以何等经济的方式达成目标、其与参考路径的贴合程度，以及失败的运行在里程碑上推进到何种程度。在 OSWorld-Verified 上对 15 个智能体、步数预算分别为 15 和 50 的运行进行评估后发现，这些过程指标能够有效区分被基准评分判定为并列的智能体，即便每个智能体所对照的参考状态机是在未使用其自身运行轨迹的情况下构建的。对于不属于构建参考所用合并集的运行，该参考状态机作出的通过/失败判定与基准检查器的吻合程度，不逊于最强的最终截图基线与序列基线。

---

## 448. ClawDojo: Safe, Programmable Defense Testing for Personal Agents

**arXiv ID:** 2612.50412 | [PDF](https://arxiv.org/pdf/2612.50412v1)

**作者:** Reshabh K Sharma `[一作]` (University of Washington), Shuo Chen `[通讯]` (Microsoft Research)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Large Language Model` `Agentic AI` `Text` `Benchmark`

与邮件、文件、网页及第三方技能交互的个人智能体会面临输入中嵌入的注入指令所带来的风险，而要评估针对此类攻击的防御效果，就必须在已部署的智能体中运行防御机制，并区分"攻击被成功拦截"与"智能体已停止运行"这两种情况。作者提出了 ClawDojo——一个测试框架，它能在未经修改的个人智能体上执行真实的防御代码，为每一条工具调用结果标注其来源（无论是植入内容、模拟状态、模拟器模型还是真实沙箱执行），并分别对任务完成度与攻击成功率进行评分，同时记录攻击进展并在无攻击场景下衡量各防御机制的效用代价。他们报告称，模拟执行与原生执行在攻击结果和防御决策上的一致性，大致相当于同一模式两次运行之间的一致性。在跨五个模型、分别在配备智能体和不配备智能体的直接测试条件下，他们对 11 种防御配置进行了测试，发现对每次工具调用施加策略约束的防御最为有效，但其效用代价差异很大，且这种代价仅在无攻击运行时才会显现；而他们测试的基于规则的防御之所以失效，原因包括规则能匹配到的攻击很少、钩子从未接触到攻击，或仅在攻击已经得手之后才采取行动。ClawDojo 及其场景已公开发布。

---

## 449. Is Instant-Runoff Voting Optimal Against Coalitional Manipulation?

**arXiv ID:** 2612.50400 | [PDF](https://arxiv.org/pdf/2612.50400v1)

**作者:** Daniel Karabekyan `[一作]` (HSE University), Alexander Karpov `[通讯]` (HSE University)

**关键词:** `Computer Science and Game Theory`

本文研究了在无差异文化（Impartial Culture）假设下，即时投票制（IRV）是否能使联盟操纵的极限概率最小化，并对 de Panafieu、Durand 与 Perarnau 提出的问题给出了否定回答——该结论对任意固定的候选人数量 m ≥ 3 均成立。作者考察的规则是匿名孔多塞扩展规则，且在无平局之外具有中立性。在三名人选的情形下，他们找出了唯一一个胜者单调规则，该规则在固定优先序下对所有足够大的选民规模、在任意联盟预算下都优于 IRV，并且该规则在每一预算水平下也更常出现有利可图的弃权行为。具体而言，在预算为 ⌊0.2√n⌋ 名选民时，极限报告风险下降了 1.30 个百分点，而弃权风险上升了 0.29 个百分点。对该规则，只要 s 名选民能够通过弃权获得其偏好的胜者，则至多 ⌈s/2⌉ 名选民可通过改变其报告来选出该胜者，且这一有限界被证明是紧的。对于 m ≥ 4，存在另一个规则，只要预算除以 √n 发散，其报告风险就低于 IRV。

---

## 450. CytoMemOmics: A Memory-Augmented Virtual Cell Agent for Multi-Omics Cytokine Perturbation Response Prediction

**arXiv ID:** 2612.50396 | [PDF](https://arxiv.org/pdf/2612.50396v1)

**作者:** Yuanpeng Gao `[一作]` (Peking University), Calvin Yu-Chian Chen `[通讯]` (Peking University)

**关键词:** `Machine Learning` `Representation Learning` `Drug Discovery` `Transformer` `Retrieval-Augmented Generation` `Agentic AI` `Multimodality` `Biomedical Data`

本文提出了CytoMemOmics，一种记忆增强型虚拟细胞智能体，旨在跨多种组学模态——即转录组、表面蛋白质组和分泌组——预测细胞对细胞因子扰动的响应。该模型通过采用两个互补的记忆模块来应对细胞因子信号如何经由受体介导的信号通路传导并在各模态中诱导变化的难题：机制记忆（Mechanism Memory）从生物学先验知识中编码共享的信号传导机制，并将信号传导适配至特定细胞情境；实验记忆（Experiment Memory）则检索并聚合跨供体和扰动条件的历史实验响应以指导预测。CytoMemOmics基于多模态Transformer架构构建，能够联合预测扰动响应，并可选择性地利用实验证据修正预测结果，同时具备基于反馈回溯机制记忆的能力。在涵盖三种模态的七个数据集上的评估表明，该模型整体上取得了具有竞争力或更优的性能；在Parse10M数据集上，其Pearson delta相关系数达到0.862，优于所有评估的基线方法。消融实验证实，两个记忆模块对模型的预测性能具有互补贡献。

---

## 451. More Steps Do Not Help: Overcoming Sampling Bias in Time-Series Diffusion Models

**arXiv ID:** 2612.50395 | [PDF](https://arxiv.org/pdf/2612.50395v1)

**作者:** Du Yin `[一作]` (University of New South Wales), Flora Salim `[通讯]` (University of New South Wales)

**关键词:** `Machine Learning` `Generation` `Computational Efficiency` `Optimization` `Diffusion model` `Stochastic Differential Equation` `Time Series`

本文研究了时间序列扩散模型的快速求解器为何无法再现真实数据的关键统计特性——这类求解器旨在用约20次网络评估就达到使用数百步的采样器的质量。在六个模型族和十一个数据集上，作者发现尽管最优的快速求解器已经能够匹配长采样器的性能，但其中四个模型族的快速采样器和长采样器都未能捕捉到真实数据的均值与功率谱。主要原因被确定为采样状态偏离了加噪训练数据分布，而该分布的均值和谱特性是已知的。为解决这一问题，作者提出了前向边际校准（FMC），它在无需重新训练、也无需为每个样本增加网络评估的情况下，将采样状态引导回这些已知数值；此外还提出了一个扩展方法FMC+，它对最终输出进行额外校正。在20次评估的设置下，对于受影响的四个模型族，FMC相对于全长确定性采样器将Context-FID（一种衡量与真实数据距离的指标）降低了60%至74%；在110个新训练的模型上，FMC+相对于未校准的求解器将Context-FID降低了59%。

---

## 452. Classification-Guided Hierarchical Visual Place Recognition for Large-Scale Aerial Localization

**arXiv ID:** 2612.50360 | [PDF](https://arxiv.org/pdf/2612.50360v1)

**作者:** Xingyu Shao `[一作]`, Ziyang Meng `[通讯]`

**关键词:** `Robotics` `Classification` `Recognition` `Retrieval` `Pose Estimation` `Robotic Intelligence` `Computational Efficiency` `Simultaneous Localization and Mapping` `Image`

本文研究了GNSS拒止环境下用于空中机器人定位的视觉地点识别问题，其挑战在于：在大范围运行区域内，既要跨越外观变化实现地点识别，又要控制机载描述子的存储开销。作者提出了一种由分类器引导的、具有可变参考密度的分层索引结构，其中地理分类与对稀疏的全局地图索引进行匹配共同选定区域，以进行更密集的图像检索，同时分类结果还用于引导图像排序。该分层结构将细致的搜索集中于固定数量的单元内，为后续的几何匹配与位姿估计提供参考候选。在五个无人机查询序列上，在相同的单元访问预算下，该方法相比分类器门控方法使R@20提升了3.03至8.27个百分点，平均召回率略高于全库检索。在包含数百万图像的库上，一种紧凑配置取得了与全库检索相当的召回率，同时所需描述子存储量减少了95.8%。

---

## 453. ENDOR: The Battle of Declarative Recall in Vector Search

**arXiv ID:** 2612.50371 | [PDF](https://arxiv.org/pdf/2612.50371v1)

**作者:** Manos Chatzakis `[一作]` (Université Paris Cité), Themis Palpanas `[通讯]` (Université Paris Cité)

**关键词:** `Databases` `Retrieval` `Computational Efficiency` `Hyperparameter Search` `Benchmark`

本文提出了ENDOR——首个针对基于提前终止的声明式召回方法的系统性基准测试，用于近似最近邻搜索（ANNS）。现有方法往往被孤立地评估，各自使用不同的数据集、工作负载、基线和汇总指标，从而掩盖了逐查询的行为特征。传统ANNS依赖静态超参数，例如k-NN图中的efSearch和倒排文件的nProbe，这些参数经调优后仅能在平均意义上满足召回目标，导致困难查询的召回率低于目标，而简单查询则浪费了搜索开销；声明式召回方法则可对单个查询进行自适应终止，以满足用户指定的召回目标。该基准测试整合了面向k-NN图和IVF的最先进提前终止方法，并在不同规模、不同维度、不同距离度量的数据集上，跨不同的k值、召回目标和工作负载对其进行评估，分析也超越了平均召回率。结果显示各方法族之间存在明显的权衡：基于难度感知的预算估计方法和直接召回预测方法能获得最佳的结果质量，但通常以牺牲速度为代价，且可能需要更长的准备时间；基于耐心（patience）的方法具有较高吞吐量和较低内存开销，但结果质量较低且需要大量调优；基于几何的方法几乎不需要或完全不需要准备，但其性能在不同数据集、距离度量和工作负载之间差异显著。作者还基于部署需求，综合考虑逐查询质量、吞吐量和准备成本，提炼出方法选择的指导原则。

---

## 454. Preserving decisions when shortening rating scales in language evaluation benchmarks

**arXiv ID:** 2612.50351 | [PDF](https://arxiv.org/pdf/2612.50351v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Data-Centric Learning` `Classification` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了语言评测基准在发布时将五点量表压缩为四个类别所导致的信息损失问题，重点考察相邻类别合并如何影响与决策相关区分的保留。作者使用固定的语言模型判定结果，在两种设置下比较了全部四种相邻合并策略：一是七个模型对Research Idea Novelty Judgment Benchmark中277个研究创意的评分，二是四个模型对SummEval中800篇摘要在四个维度上的评分。合并第3类与第4类在所有训练折中均使完全一致率最大化，并在留出数据源上分别将一致率提升了30.31和20.43个百分点，但同一种合并方式却掩盖了阈值4两侧91.44%和62.29%的不一致，且仅依据发布类别的解码器错误地重建了21.87%和29.27%的个体判定。在SummEval中，被掩盖的冲突比例因维度而异，从流畅性的40.43%到连贯性的93.30%不等。作者证明，先保护阈值再选择合并策略，能够在两种资源上既保留全部判定又提升一致率，并提供了对全部16种连续划分的可复现审计，以及一个示例，说明如何记录某一发布版本究竟支持哪些判定。

---

## 455. From Adjacency to Similarity: Mitigating Periodic Weak Spots in Compressed Sparse Attention Indexers

**arXiv ID:** 2612.50290 | [PDF](https://arxiv.org/pdf/2612.50290v1)

**作者:** Zecheng Tang `[一作]` (Nanjing University), Wei Li `[通讯]` (Nanjing University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Compression` `Transformer` `Large Language Model` `Text`

本文研究了大语言模型在高效长上下文推理中所使用的压缩稀疏注意力索引器存在的周期性薄弱点问题：将相邻键压缩为单个索引键会在关键信息在分块内发生位移时引发系统性性能下降，并在接近分块末尾处显著恶化。作者假设信号稀释是其根本原因，并推导出了将组内logit方差与信号稀释联系起来的双侧界。为缓解该问题，他们提出了Spark-Regroup方法，该方法依据查询感知的相似度而非位置相邻性对键进行分组，采用嵌套的时间维度与特征空间二分策略，在完全可见的查询-键矩形内构造等大小的分组，从而使分组能够跨越原始分块边界。在256K上下文长度的"大海捞针"任务上，通过对Qwen3.6-35B-A3B进行免训练的稀疏注意力适配评估，连续分块基线的最优相位与最差相位之间存在28.71个百分点的差距，而Spark-Regroup将该差距缩小至0.78个百分点，表明查询感知相似度分组能有效缓解压缩稀疏注意力索引器中的周期性薄弱点。

---

## 456. GRADE: Relevance-Aligned Grassmannian Subspace Compression for Dense Retrieval

**arXiv ID:** 2612.50340 | [PDF](https://arxiv.org/pdf/2612.50340v1)

**作者:** Jing Miao `[一作]` (Zhejiang University), Ying Zhang `[通讯]` (Zhejiang Gongshang University)

**关键词:** `Information Retrieval` `Retrieval` `Compression` `Computational Efficiency` `Representation Learning` `Contrastive Learning` `Text`

对预计算嵌入进行事后降维在工业稠密检索中十分重要，因为它无需重新训练编码器即可降低峰值内存占用并加速搜索，然而现有方法要么通过非线性压缩破坏方向语义，要么保留含噪的线性方向，从而在低维度下损害排序效果。为解决这些问题，GRADE 框架在格拉斯曼流形上以多正样本对比损失学习一个 k 维子空间，并通过水平切向更新与带符号 QR 收缩进行优化；在离线阶段，所得的正交投影将候选嵌入压缩为共享的 k 维索引，而在在线阶段，查询投影仅需一次矩阵-向量乘法即可进入搜索。在五个数据集上，余弦变体 GRADE-cos 在 k=64、压缩倍率为 12 至 16 倍的条件下，于三种编码器上的平均 nDCG@10 均优于所有压缩基线。在大规模 MS MARCO 数据集上，GRADE-cos 在 k=256 时达到 98% 的 DEV 保留率，而该维度仅为竞争方法的一半；与完整嵌入相比，它将峰值内存削减超过 72%，离线构建速度最高提升 3.2 倍，同时吞吐量提速 3.8 倍，批处理 P95 延迟也显著降低。

---

## 457. Gaia: Stress-Testing Programmatic Policies via Active Environment Shaping

**arXiv ID:** 2612.50346 | [PDF](https://arxiv.org/pdf/2612.50346v1)

**作者:** Jaymari Chua `[一作]` `[通讯]` (Deloitte), Jaymari Chua (Deloitte)

**关键词:** `Machine Learning` `Benchmark` `Adversarial Attack` `Optimization` `Robotic Intelligence` `Safty and Privacy` `Recurrent Neural Network` `Reinforcement Learning` `Sequential`

本文通过六个基准套件评估确定性程序化策略与接口包装器，涵盖程序化网格世界、非线性 CartPole 控制、自适应 L-∞ 数字感知、支付不变性验证、ViZDoom、双人 Hanabi、多层生存环境（Craftax-Symbolic-v1，20 个留出种子）以及物理偏移与传感器噪声下的 Gymnasium MuJoCo v5 运动控制，共涉及 7 种策略及消融实验的 1,260 个回合。作者提出主动环境塑形（Active Environment Shaping，AES），这是一种由三类算子构成的包装器：观测过滤（Phi）、在线状态与信念估计（Pi）、以及动作或约定约束轨（Psi）。套件 4–6 中的所有策略仅读取公开观测，不使用任何特权模拟器状态，并将开发种子与留出评估种子分离。在六个套件中，AES 恢复了传感器噪声下的性能（噪声 CartPole 提升 +60.0 个百分点，消融实验中提升 +60.8 个百分点；噪声 HalfCheetah-v5 提升 +190.7，偏移噪声 Walker2d-v5 提升 +148.4，同时通过标定死区保持标称回报不变），严格满足支付不变性（捕获率 100.00%，零误放行），并将 Craftax-Symbolic-v1 的奖励提升 3.7 倍（从 3.25% 提升至 12.10 ± 2.75%），在零训练步数下与 10 亿步前馈 PPO（11.9%）持平并超过 100 万步 Simulus（6.6%）。然而，同一审计也识别出四种失效模式：离散输入量化在迁移 PGD 下掩盖了梯度，但在 600 次查询的 Square Attack 下降至 0.89%（最坏情况并集为 0.44%，epsilon=0.15）；动作确认轨在黏性动作下损失 -2.5 个百分点；未标定的增益缩放使标称 Walker2d-v5 回报下降 -148.3；零权重的 Craftax-Symbolic-v1 策略落后于 10 亿步循环强化学习（15.3%–19.5%）。

---

## 458. OROS-3D: Adapting a Forest Foundation Model to Sparse Airborne LiDAR on Steep Terrain

**arXiv ID:** 2612.50326 | [PDF](https://arxiv.org/pdf/2612.50326v1)

**作者:** Sansar Raj Meena `[一作]` (National Institute of Oceanography and Applied Geophysics), Xiaochuan Tang `[通讯]` (Chengdu University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Segmentation` `Representation Learning` `Data-Centric Learning` `Transformer` `Supervised Fine-Tuning` `Contrastive Learning` `Point Cloud` `Agriculture Related`

本研究探讨了在地球激光扫描数据上预训练的深度学习森林基础模型ForPT，能否被迁移应用于稀疏机载LiDAR数据在陡峭森林地形中的地面滤波这一高难度任务——在该类数据中，每平方米仅有少量点能到达地表。作者利用来自瑞士、斯洛文尼亚和法国的3,203平方公里开放机载数据对该模型进行了训练，采用了两种方法：一是原始的ForPT微调方法，二是一种新颖的自监督一致性方法，称为OROS-3D，该方法让网络处理经过稀疏化的扫描数据，并被训练以产生与处理稠密扫描数据的未修改副本相同的输出。随后，两种方法均在一小组用于地面-植被分类的标注扫描数据上进行了微调。在坡度大于等于30度、稀疏化至每平方米4个点的扫描数据上的评估结果表明，与未经迁移的ForPT基线相比，两种微调方法均显著降低了地形模型的均方根误差（RMSE）。在法国阿尔卑斯地区和科西嘉岛随机选取的21个样地上，平均RMSE从未迁移ForPT的85.5厘米降至采用原始方法的66.1厘米和采用OROS-3D的61.5厘米。在来自六个国家调查数据的另外12个样地上，两种方法同样降低了误差，但并未证明OROS-3D优于原始方法。作者还测试了3D-JEPA，这是一种联合嵌入预测目标，网络需预测未修改副本的内部特征，结果发现其相较于更简单的ForPT目标并无明显优势。总体结论是，对于陡峭森林地形的稀疏机载扫描数据而言，在机载数据上进行进一步训练这一行为本身，比具体训练方法的选择更为重要。

---

## 459. EchoAlign: Learning Personalized Style from Parts to Whole

**arXiv ID:** 2612.50284 | [PDF](https://arxiv.org/pdf/2612.50284v1)

**作者:** Lyucheng Wu `[一作]` (National University of Singapore), Guanjun Jiang `[通讯]` (Alibaba Group)

**关键词:** `Machine Learning` `Generation` `Domain Adaptation` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文研究了如何从有限的偏好数据和紧凑的个性化参数出发，将共享语言模型适配到多样化的用户风格偏好（如正式程度与简洁程度）。作者提出了 EchoAlign——一族两阶段的偏好学习方法，在保持语言模型主干冻结的前提下，将个性化风格引导逐步编码为紧凑的软提示（soft prompt）。第一阶段利用属性级偏好对训练专门的提示片段，每个片段对应一个明确的学习目标；第二阶段利用整体风格偏好对对这些片段的组合方式进行适配，使其协同引导生成以符合用户的完整风格偏好。每位用户的完整风格偏好由一个单独学习的、包含 256 个词元嵌入的提示来刻画，该提示可预先计算并跨问题复用，从而在共享模型权重的基础上实现可插拔的个性化。在每种用户画像仅使用约 100 个偏好对的情况下，EchoAlign 在三种模型主干上相较未适配的基础模型在风格对齐方面取得了 55.8%–62.5% 的相对提升，相较所测试的最强 LoRA 基线取得了 2.9%–11.3% 的相对提升。在面向个性化消息生成的生产环境部署中，一项随机 A/B 测试显示点击率相对提升 6.49%，表明用户对生成消息的满意度有所提高。

---

## 460. The Price of Recovery in Linear Bandits under Predictable Drift

**arXiv ID:** 2612.50364 | [PDF](https://arxiv.org/pdf/2612.50364v1)

**作者:** Do Ngoc Tuan `[一作]` (Phenikaa University), Nguyen Duc Hai `[通讯]` (Nanyang Technological University)

**关键词:** `Machine Learning` `Optimization` `Sequential`

本文研究了在 R^d 空间中具有 K 个臂的线性赌博机问题中持续探索所导致的遗憾代价，其中对手在每一轮选择损失之前都能观察到学习者的采样分布。作者证明，在某些平稳实例上，任何达到最坏情形遗憾量级 T^{1/2+o(1)} 的学习者，其遗憾至少是平稳损失情形下渐近下界的 log K 倍，由此以否定的方式回答了 Zhao 和 Tan（2026）提出的问题，并表明他们上界中的 log K 因子是必要的。对于漂移损失，考虑这样一种设定：存在某个臂以 m 倍于其与其他臂之间距离的优势胜出，且总期望损失缺口为 B；在 K = 2d、m 较小而 T 较大的情形下，极小极大遗憾被证明为量级 (d/m²) log T + √(d min{T, B/m})。此外，作者还表明，一种在随机时刻进行采样的算法无需获知最优臂、间隙参数 m 或缺口 B 即可达到该速率。

---

## 461. On the Hidden Geometry and Minimax Regret in Stochastic Bandit Convex Optimization

**arXiv ID:** 2612.50388 | [PDF](https://arxiv.org/pdf/2612.50388v1)

**作者:** Nguyen Duc Hai `[一作]` (Nanyang Technological University), Do Ngoc Tuan `[通讯]` (Phenikaa University)

**关键词:** `Machine Learning` `Optimization`

本文研究随机型赌博机凸优化问题：学习者在每一轮获得一次观测，该观测被独立的标准高斯噪声所污染，所关注的损失函数仅当 d 维输出落在某个与输入维数相同的未知线性函数附近时才会揭示出二次信号。在该信号揭示区域之外，学习者观测到的是到信号中心的一个含噪距离（以 ℓ_p 范数度量），作者将其称为"墙"（wall）。对于 [1, ∞] 中每一个固定的 p，作者在最坏信号尺度（该尺度在游戏开始前即已告知学习者）下，确定了 n 轮上极小极大期望遗憾直至常数因子的精确阶。在长时间范围内，遗憾率为 d^{1+2/(3 max{p,2})} √n，这反映了估计单个中心这一代价如何限制学习者可以承受的信号测量点离原点的距离。一个关键发现是：即便在同一个欧氏动作球上、具有相同的信号强度和墙的斜率，范数的选择也会产生截然不同的影响——欧氏距离给出的遗憾为 d^{4/3}√n 量级，而上确界范数则达到 d√n 量级。该下界适用于所有墙范数，且其长时间项在欧氏范数下（直至常数因子）最大，这意味着它无法证明高于 4/3 的指数。

---

## 462. Socratic Conversational AI for Critical Thinking: When Challenge Feels Productive or Adversarial

**arXiv ID:** 2612.50525 | [PDF](https://arxiv.org/pdf/2612.50525v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文聚焦于学习环境中的一种张力：生成式人工智能通过提供完整答案来支持任务完成，却可能同时削弱学习者在生成、评价和论证推理等批判性思维过程中的投入。作者开发了"苏格拉底式对话人工智能"（Socratic Conversational AI，简称SocCA），该系统通过持续的、自适应的提问帮助学习者阐明并审视自身的推理过程，而不直接给出答案；并通过一项组间实验对其进行了评估，165名学生分别使用SocCA、提供答案的对话式人工智能（AnsCA）或非对话式的人工智能生成参考资料（NonCA）来构建伦理论证。结果显示，三种条件下的论证得分均有所提高，但整体上AnsCA和NonCA的得分高于SocCA，不过这一优势似乎主要集中在那些将人工智能提供的大量措辞实质性纳入自身论证的参与者中。SocCA的参与者对所习得的推理策略的阐述更为深入，但相比其他条件报告了更强的挫败感。作者发现，当苏格拉底式提问的支持性意图向学习者明确说明时，它被视为富有成效的；而当参与者质疑人工智能是否有权向他们提出挑战时，它则被体验为对抗性的。基于这些发现，本文提出了一个以理论为基础的SocCA定义及其混合方法评估，主张批判性思维支持系统应当使挑战的目的清晰可辨、主动引导学习者的评价过程，并在维护心理安全感的同时校准辅助的直接程度。

---

## 463. Moment-Matching Distillation: Which Moments Give Reliable Student Updates?

**arXiv ID:** 2612.50500 | [PDF](https://arxiv.org/pdf/2612.50500v1)

**作者:** Chen Jia `[一作]` `[通讯]`, Chen Jia

**关键词:** `Machine Learning` `Knowledge Distillation` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning`

本文研究了在知识蒸馏中，教师前缀上的哪些矩（moment）能为学生策略更新提供可靠信号，并指出了一个根本性问题：两个评论器（critic）可以在所有拟合值和贝尔曼残差上完全一致，却产生对同一回报具有相反效果的更新步。作者刻画了哪些终端回报能使固定表示恢复教师—学生回报差或其导数，表明在固定正行权重、精确且无正则化的贝尔曼拟合条件下，至多需要 k+1 个额外的冻结特征，即可对每一个终端回报恢复该回报差及其沿 k 个给定方向、在某一策略处的导数，即使残差非零也是如此；并且对于所规定的拟合与读出方式，这一数目是紧致的。对于已知的回报族，本文提出通过最小化最大线性化拟合间隙来选取单个学生更新步，并推导出关于真实最坏间隙的界，将学生可用的回报下降与拟合误差、求解器误差和曲率误差区分开来。在模型精确、求解精确、曲率有界、速度尺度固定且步长为 T^{-1/2} 的条件下，最优迭代点在其线性化模型中至多还有 O(T^{-1/2}) 的可用下降量。重要的是，作者表明这并不意味着分布匹配：对所有取值于 [0,1] 的终端回报，最坏间隙等于总变差距离，当学生缺乏某个运动方向时，该距离可以保持为正。本文还给出了一个拟合目标，当使用来自两个策略的新轨迹时，它在每个批次上都等价于直接的回报匹配，并分别给出了在何种条件下偏好比较可以为某一未知回报认证一个改进回报的更新步。

---

## 464. Volent: A Sealed, Attestable VM Image for LLM Agents with a Single Audited Egress Gate and a Side-Effect Journal

**arXiv ID:** 2612.50533 | [PDF](https://arxiv.org/pdf/2612.50533v1)

**作者:** Bhavin Patel `[一作]` `[通讯]` (Independent), Bhavin Patel (Independent)

**关键词:** `Cryptography and Security` `Large Language Model` `Agentic AI` `Text`

读取不可信内容的大语言模型智能体可能被间接提示注入所操控，而具备工具能力的智能体通常拥有可据以执行该注入的网络路径。作者描述了 Volent——一个密封的虚拟机镜像，用于在单一监督者下运行大量智能体：其根文件系统为只读，并通过 dm-verity 校验，设有两个更新槽位；智能体只能通过单一的默认拒绝式出口网关访问网络；每一个产生副作用的步骤在执行前都会以幂等键记入日志；节点会签署一份远程证明报告，并附有基于其启动度量的 TPM 引用，说明它启动了什么、其出口策略的摘要、日志头部以及当前保持连接的目标地址；发布时的编译模块审计会检查网关之外是否有任何模块引用了网络客户端。所有被度量的镜像均使用开发密钥签名。第一版镜像在修复了检查流程中的两处缺陷后通过了发布检查。在该系列的早期镜像上，对整台虚拟机电源进行切断所导致的重复副作用为 0，网关的策略步骤每次调用耗时 0.99 毫秒。在启用数据包捕获的已启动客户机中，网关在 3 次运行中均拒绝了拒绝列表上的全部 28 个目标，没有任何数据包到达其中任何一个。一台小型虚拟机在 10 个繁忙智能体之外同时承载了 125,000 个简单智能体，并针对一个小型托管模型并发运行了 800 个智能体，2,400 次运行全部通过。在需要审批的情况下，对欺诈性发票的付款请求被拒绝。真实任务在 CPU 上使用开放权重模型通过网关运行；没有前沿模型执行这些任务，也没有模型尝试访问攻击者主机，因此网关对数据外泄的影响尚未得到验证。与不受限出口网关的配对测量仍是未来工作。

---

## 465. An LLM Agent Pipeline for Porting Desktop Software to HarmonyOS PC

**arXiv ID:** 2612.50531 | [PDF](https://arxiv.org/pdf/2612.50531v1)

**作者:** Ergun Biçici `[一作]` `[通讯]` (Huawei Turkey R&D Center), Ergun Biçici (Huawei Turkey R&D Center)

**关键词:** `Software Engineering` `AI Code Assistant` `Domain Adaptation` `Transformer` `Large Language Model` `Agentic AI` `Text`

将桌面软件迁移到鸿蒙PC平台所需的远不止重新编译，因为目标平台可能缺少程序所假设具备的能力，而移植工作往往就卡在替换这些缺失能力上。作者扩展并评估了一款来自华为总部的移植插件，该插件将移植过程实现为大语言模型智能体构成的流水线，把软件交付方式与其所需平台能力这两类关注点分离开来，从而可以在不改动另一方的情况下新增某种交付形式或能力。在针对Java、Go和C/C++软件的十二次移植中，五次实现了完整适配，十次在设备上验证的移植中有八次通过；该插件的知识库回答了全部移植中85个能力决策中的41个（48.2%），除一个阶段指令外，所有阶段指令均保持在120行以内，而与具体程序相关的差异则存放在4,396份按需加载的文档中。作者用一套加权验证评分对三组移植进行了打分，该评分只有在已解决的问题或所应用的补丁记录了修复方案时才计为关闭一个阻塞项：在人工修复组中，团队查阅知识库并历经多轮手工修复问题，在十三个案例中的十二个上取得了80.2的平均整体流水线准确率；在干净构建组中，从原始源码移植了十一个程序、不借助此前移植所得的知识，其中九个通过了设备验证，平均准确率为78.3；在最新构建组中，在插件的集成分支上合并了41个待合并拉取请求后，一次性移植了八个程序且无需人工介入，平均准确率为73.2，同时所使用的大语言模型词元数量仅为人工修复方式的二十二分之一。

---

## 466. A Codebook for Benchmark Lineage: Coding What Changes When a Benchmark Is Built from Another

**arXiv ID:** 2612.50530 | [PDF](https://arxiv.org/pdf/2612.50530v1)

**作者:** Xinyi Liu `[一作]` (Northeastern University), David A. Smith `[通讯]` (Northeastern University)

**关键词:** `Computation and Language` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Text` `Benchmark`

新的基准测试常常通过题目筛选、翻译、格式转换、重新标注等方式从已有基准派生而来，且如今越来越多地借助语言模型完成，然而当前的文档框架主要关注数据来源与许可协议，而非每个派生步骤究竟改变了评估的哪些方面。为弥补这一空白，作者提出了一套编码手册（codebook），其中每个派生步骤被记录为连接两个节点的一条边，边的两端在16个维度上进行比较，这些维度被归入研究范围、输入、输出、任务与评估五类；目标构念由七种关系之一（如更窄或更宽）加以刻画，每条边还记录来源划分、11种派生操作、输入语义是否发生变化，以及哪些构建步骤涉及语言模型。16个维度中有12个已通过识别那些改变了该维度而相邻维度保持不变的已发表派生案例加以验证，编码手册的构建过程还包括一份记录50条规则、用于处理疑难编码情形的日志。将该编码手册应用于48个基准测试后共产生1,422条边，所编码的字段能够定位取自上游训练集或开发集的测试题目，并揭示哪些派生改变了一个基准所测量的内容。语言模型智能体起草编码，人工在51,615项判断中进行了复核，94.4%的编码字段被标记为正确；作者还报告了复核过程中出现的自动化偏倚迹象，并开展了一次对110条边的独立双人编码，结果显示两位标注者之间的Brennan-Prediger kappa均值为0.88，每位标注者与复核后编码之间的kappa分别为0.81和0.82。

---

## 467. Measuring Stochastic Events in a Press Archive with Local Open-Weight Models: Validation without Human Labels

**arXiv ID:** 2612.50527 | [PDF](https://arxiv.org/pdf/2612.50527v1)

**作者:** Bastián González-Bustamante `[一作]` `[通讯]` (Universidad Diego Portales), Bastián González-Bustamante (Universidad Diego Portales)

**关键词:** `Computation and Language` `Classification` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文考察在本地部署的开放权重语言模型能否在历史新闻档案中测量随机性政治事件——抗议、经济危机、丑闻和自然灾害——以及在缺乏人工标注的情况下如何验证此类测量。作者对《拉美每周报告》中涉及巴西、委内瑞拉、哥斯达黎加和墨西哥（1980—2019年）的4,823个国家—页面进行了编码，这些页面由一个预测"是否呼吁部长辞职"的分类器筛选得出；此外，作者使用六个模型对240个页面的样本进行编码，将每个模型与其余五个模型的共识进行比较，以选定部署模型并校正其国家—年份份额。结果因事件类型而异：经济危机的测量获得的支持最强，在不同提示词变体间保持稳定，能够追踪衰退年份，并在全部五起有文献记载的危机中上升，但其与共识的一致性（F1 = 0.62）未达到0.7的标准。抗议和丑闻各自仅通过四项验证中的两项，且丑闻的外部检验部分存在循环论证。自然灾害在页面中出现过于稀少，无法与共识进行比较，其测量遗漏了大多数有记载的事件。本文的贡献在于提出了一种设计：由本地模型的共识来选择、评估和校正一项测量，并通过四项检验逐项展示其背后有多少证据支撑；但作者明确指出，这些检验并不能确立准确性，这些测量在纳入实质性模型之前仍需人工编码。

---

## 468. Symbolic Informalization of Lean's Mathlib with Applications to Navier-Stokes and Riemann

**arXiv ID:** 2612.50513 | [PDF](https://arxiv.org/pdf/2612.50513v1)

**作者:** Aarne Ranta `[一作]` `[通讯]` (Chalmers University of Technology and University of Gothenburg), Aarne Ranta (Chalmers University of Technology and University of Gothenburg)

**关键词:** `Logic in Computer Science` `Explainability and Interpretability` `AI Code Assistant` `Large Language Model` `Text`

本文探讨符号化非形式化（symbolic informalization）问题，即基于规则地将形式化证明代码翻译为自然语言与普通数学记号，其目的既在于使 Lean、Rocq 等证明助手的使用者无需阅读代码即可理解形式化证明，也在于评估人工智能生成的形式化证明中是否存在"翻译过程中的损失"。该工作以 Informath 系统为基础，该系统借助中间形式语言 Dedukti，为 Agda、Lean、Rocq 等系统提供符号化非形式化能力，其语法以语法框架（Grammatical Framework，GF）编写，可翻译定义、命题与证明的逻辑结构，并可通过翻译词库加以扩展，将形式化常量映射为自然语言或 LaTeX 表达式。作者报告了一个覆盖 Mathlib 中 29,193 个常量（占 71%）以及这些常量在非形式化代码中出现次数的 90% 的词库，该词库在 Claude Code（Opus 5.5）的协助下构建，其中每个词条都经 Informath 软件检查以保证语法正确性和基本的语义良类型性，不过精确的语义正确性仍需由人工评估。作为案例研究，作者对 OpenAI 的纳维-斯托克斯（Navier-Stokes）证明和 Anthropic 的黎曼猜想证明进行了非形式化，生成的文本中每一个词和符号都可精确追溯到形式化代码。该系统、词库及生成的文本可通过与 Mathlib 链接的网页获取，也可作为独立程序应用于任意 Lean 代码；在撰写本文时，系统支持捷克语、英语、法语、德语和瑞典语。

---

## 469. Improved Lower Bounds for Three Non-Adaptive Bit Probes

**arXiv ID:** 2612.50490 | [PDF](https://arxiv.org/pdf/2612.50490v1)

**作者:** Mirza Galib Anwarul Husain Baig `[一作]` (Indian Institute of Technology Mandi), Vikash Tripathi `[通讯]` (Indian Institute of Technology Mandi)

**关键词:** `Data Structures and Algorithms` `Compression`

本文研究如下问题：将长度为 m、汉明权重至多为 n 的二进制串无损压缩为更短的二进制串 Y，使得原始比特中的每一个都可以通过探测 Y 的至多三个预先确定的位置来恢复。在 Alon 和 Feige（SODA 2009）、Radhakrishnan、Shah 和 Shannigrahi（ESA 2010）以及 Garg 和 Radhakrishnan（STACS 2017）所建立的三次探测下界的基础上，作者聚焦于特殊的 AND–XOR 类与 EXACTLY-ONE 类解码器。通过分析这两个解码器类并结合其他二十个解码器类的已有下界，作者将压缩串长度的无约束下界从 Ω(√m) 改进为：对每个固定的 n ≥ 11 为 Ω(m^{6/11})，对每个固定的 n ≥ 23 进一步改进为 Ω(m^{3/5})。

---

## 470. Reading CT Like a Radiologist: Agentic Discovery of Interpretable CT Findings

**arXiv ID:** 2612.50501 | [PDF](https://arxiv.org/pdf/2612.50501v1)

**作者:** Shaohui Zhang `[一作]` (Johns Hopkins University), Zongwei Zhou `[通讯]` (Johns Hopkins University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Explainability and Interpretability` `AI Code Assistant` `Large Language Model` `Agentic AI` `Image` `Biomedical Data` `Computed Tomography`

腹部CT诊断依赖于放射科医生用文字描述的视觉征象——例如胆管扩张或肝脏表面呈结节状——而非定量测量，而这些描述本质上是不确定且带有选择性的。作者提出的问题是：临床指南、文献和报告能否启发可供临床医生验证的定量影像特征。为此，他们提出了SignQUEST系统，该系统由分属不同角色的大语言模型智能体在三维CT扫描及其自动生成的分割掩膜上撰写任务特定的计算公式；这些公式可对所述征象进行量化、变换或组合，也可提出全新的征象，且每个公式都会经过验证。在涵盖UCSF、Merlin和CancerVerse三个数据集的13项胰腺与肝脏任务上的评估显示，SignQUEST生成了171个不同的测量指标：其中49个重新发现了已知发现，118个以新公式表达已知发现，4个描述了新颖发现。将这些测量指标加入影像组学特征后，内部平均AUC提升2.5，外部提升3.1和1.8；加入深度网络特征后，提升幅度分别为3.5、4.6和5.7。与放射学报告中记录的发现相比，这些公式在三个数据集上平均覆盖了88%的肝脏发现和59%的胰腺发现，且有56个生成的测量指标描述了任何报告都未曾提及的内容。此外，将SignQUEST生成的测量指标补充到报告已有发现中，可使疾病分类平均提升8.0个AUC点。

---

## 471. Analytical redundancy and the fundamental limits of fault detection: An information-theoretic perspective

**arXiv ID:** 2612.50484 | [PDF](https://arxiv.org/pdf/2612.50484v1)

**作者:** Xin Li `[一作]` (Ben-Gurion University of the Negev), Rami Puzis `[通讯]` (Ben-Gurion University of the Negev)

**关键词:** `Machine Learning` `Anomaly Detection` `Safty and Privacy`

本文研究了在正常运行和故障运行下均存在物理约束时故障检测的基本极限，探讨了检测器能够从此类约束中恢复多少诊断信息。作者要求残差在每一个合法状态处保持相同的分布，并保留一个精确的可行性检验，随后将标签熵分解为四个组成部分，分别度量可行性所揭示的信息、残差所增加的信息、其余测量所增加的信息以及仍然不确定的部分。对于一个利用残差的分类器，作者进一步将超额对数损失分离为三个来源：对残差的约束、所选定的残差以及预测概率。作者还证明了，仅凭独立约束的数目无法确定其诊断价值。

---

## 472. Where to Touch to Grasp a Partially Occluded Part: Touching Where the Grasp Success Probability Rises Most

**arXiv ID:** 2612.50477 | [PDF](https://arxiv.org/pdf/2612.50477v1)

**作者:** Naoshi Nishihashi `[一作]` `[通讯]`, Naoshi Nishihashi

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Image`

本文研究这样一个问题：当机器人面对一个小型货架零件、且该零件仅部分可见（上方的隔板遮挡了其背面，使头部相机无法拍摄到）时，机器人能否通过在上方用一根手指轻轻触碰该零件来找到可抓取部位——其中每次触碰仅能反馈该点附近是否存在零件的较高部分。所提出的方法维护大量与相机图像相一致的候选形状，并选择那些"触碰后预期抓取成功率最高"的触碰点，该预期由一个在8000次仿真抓取数据上训练的小型神经网络给出，而不是简单地触碰形状最不确定处或结果最难预测处。在仿真实验中，使用MuJoCo、宇树G1人形机器人与三指手，针对两种零件类型各240种布局，所提方法在零件为"可抓取本体前方带有低凸缘"的情形下，单次触碰后的抓取成功率达到91.7%，优于触碰形状最不确定处的策略（75.8%，因为手指几乎每次都撞到本体）以及触碰结果最难预测处的策略（90.8%，在该零件上碰巧表现良好，因为此类点恰好位于本体边缘附近）。当在本体后方加入一个过宽而无法抓取的箱体时，所提规则仍保持92.5%的成功率，而最难预测策略则降至76.7%，因为它常常触碰在箱体周围而非本体上。代码、训练好的模型以及原始结果均已公开发布。

---

## 473. Optimal Robust Pricing via Online Product Design

**arXiv ID:** 2612.50413 | [PDF](https://arxiv.org/pdf/2612.50413v1)

**作者:** Kalana K. Kalupahana `[一作]` (CWI), Bart P. G. van Parys `[通讯]` (CWI)

**关键词:** `Machine Learning` `Optimization` `Adversarial Attack` `Finance Related`

本文研究确定性稳健定价问题：卖方需反复向买家出售同一件商品，买家对该商品的估值相同但未知，卖方仅能观察到每位买家是否购买，并且必须应对一个最多可篡改 T 次购买决策中 C 次的对手。卖方因此面临一个根本性权衡：定价低于估值所获收益低于可能达到的水平，而定价高于估值则会导致错失销售机会。作者证明，当 C 已知时，对任意 0 ≤ C ≤ T，确定性算法的最优 regret 为 Θ(C + (C+1)log log T / log(C+2))。他们的方法借助了独立的在线产品设计问题（其中卖方需同时选择产品和其价格），通过设计一个 regret 最优的探索程序，并将其经由对估值的 C+1 个虚拟上界结合安全检验以检测篡改，迁移到稳健定价问题上。匹配的下界则通过将 Emamjomeh-Zadeh 等人（2021）针对产品设计的对抗性构造推广到任意数量的产品和任意时域，再迁移到稳健定价场景而得到。这些结果共同刻画了中间区间内对 C 和 T 的最优依赖关系，而 Gupta 等人（2025）与 Kalupahana 等人（2026）此前的界在该区间内尚未确定。

---

## 474. Beyond Attacker Identification: Robust Collaborative Perception via Benign Adversarial Perturbation

**arXiv ID:** 2612.50442 | [PDF](https://arxiv.org/pdf/2612.50442v1)

**作者:** Hantang Ye `[一作]` (Wuhan University), Yajun Ma `[通讯]` (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Autonomous Driving` `Adversarial Attack` `Safty and Privacy` `Image`

在协同感知中，网联车辆通过共享中间特征来扩展感知范围并检测被遮挡的目标，但针对这些特征的对抗扰动会在融合过程中传播，从而降低检测性能。本文提出良性对抗扰动（Benign Adversarial Perturbation，BAP）方法，这是一种融合后防御策略，既无需识别攻击者，也不依赖可信的自车特征；其通过一个轻量级生成器从干净输入和被攻击输入中学习有界残差，同时保持检测器冻结。在V2X-Sim数据集上结合MeanFusion进行评估，在标准攻击下，BAP在Include-Ego和Exclude-Ego两种模式下使mAP@50较无防御基线提升37.93–50.15个点，在四种未见攻击类型上提升17.05–57.72个点。在自适应攻击下，BAP在全部三种攻击者选择模式中均取得52.95–60.71的mAP@50，超过仅使用自车特征时的48.82。在OPV2V和真实场景V2V4Real数据集上的实验进一步验证了该方法的适用性，且V2X-Sim帧的中位延迟仅从33.5毫秒增至34.0毫秒。

---

## 475. Detecting the Arrow of Time in Gaussian Random Fields Near Criticality

**arXiv ID:** 2612.50538 | [PDF](https://arxiv.org/pdf/2612.50538v1)

**作者:** Alexandre L. M. Levada `[一作]` `[通讯]` (Federal University of São Carlos), Alexandre L. M. Levada (Federal University of São Carlos)

**关键词:** `Information Theory` `Classification` `Optimization` `Stochastic Differential Equation` `Image` `Time Series` `Physics Related`

本文研究在一个具有局部非对称漂移的二维格点上，一个平稳标量高斯随机场需要观测多少个空间模式，才能判定两幅图像中哪一幅在时间上先出现。在动力学已知的条件下，最优决策规则将由场幅值对所描绘出的带符号面积组合而成。作者发现，在距临界点固定距离处，要达到介于随机猜测与完全确定之间的任意固定精度，所需的实傅里叶坐标数目与格点总数的平方根成正比；而在临界窗口内，一个有界的模式数目便已足够，且任何发散的次外延尺度圆盘都能使误差消失，同时仅捕获熵产生中一个趋于零的份额。当两对独立系统共享一个未知的非零局部漂移时，其中已标记的一对可以为另一对标定回放方向的指向，随后对带符号面积进行合并处理，即可在与已知漂移情形相同的空间标度下实现误差消失。相比之下，非局部驱动即使在共振帧间隔处也能使完整的影像序列变得可逆。这些结果共同将识别时间箭头所需的空间信息与产生该耗散的过程区分了开来。

---

## 476. EdgeVPS: A Satellite-Image-Aided Edge Visual Positioning System for GNSS-Denied Flight

**arXiv ID:** 2612.50437 | [PDF](https://arxiv.org/pdf/2612.50437v1)

**作者:** Chunyu Li `[一作]` (Beijing Institute of Technology), Ziyang Meng `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Pose Estimation` `Knowledge Distillation` `Computational Efficiency` `Autonomous Driving` `Optimization` `Robotic Intelligence` `Transformer` `Simultaneous Localization and Mapping` `Image` `Multimodality`

本文研究了GNSS拒止环境下的飞行视觉定位难题，尤其是在起降阶段，低空条件下下视相机的地面覆盖范围十分有限。所提出的系统EdgeVPS将鱼眼相机向前倾斜以扩大地面覆盖，但这会加剧与卫星影像之间的视角差异；为解决该问题，系统根据估计的相机位姿渲染卫星视图，并依据影像尺度与相机足迹选取影像瓦片。系统采用由密到疏的蒸馏方法，通过质量加权的软分配将MINIMA-RoMa的预测迁移至LightGlue，在保持机端稀疏推理的同时实现性能提升；此外，利用经校验的单应变换将地图坐标赋予已有的视觉惯性里程计轨迹，并通过协方差交集融合后续观测，无需维护状态—路标互协方差，从而约束成功配准之间的漂移。在GeoVINS-TD的高难度子集上，蒸馏使MINIMA-LightGlue的20米定位成功率从22.6%提升至82.4%；与GeoVINS相比，EdgeVPS在GeoVINS-TD上将每次调用的后端耗时中位数降低了51.1%，并将各序列平均三维位置均方根误差降低了20.0%，在MUN-FRL上降低了55.8%，紧凑地图使峰值常驻内存减少了58.3%。在算力为6万亿次每秒的RK3588上运行，EdgeVPS可提供10赫兹的状态估计，并以异步方式处理1赫兹的配准请求；在一次飞行回放中，地图更新在起飞后约20米处开始，此后飞控从起飞到着陆全程使用EdgeVPS，未切换至GNSS。

---

## 477. Pure-state estimation and histogram simulation with delayed disclosure of the grouping rule

**arXiv ID:** 2612.50523 | [PDF](https://arxiv.org/pdf/2612.50523v1)

**作者:** Zhiyi Wang `[一作]` (Southeast University), Xiaoxing Liu `[通讯]` (Southeast University)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Computational Efficiency` `Physics Related`

本文研究了分组规则的延迟披露如何影响两项任务的拷贝复杂度：估计未知的 d 维纯态，以及对同一批次模拟分组计数的联合分布。其核心张力在于：固定基测量次数可完全确定任意分组直方图，但将其精确读出会破坏纯态估计所必需的相对相位信息。设定中，分组规则从一个至多含 Λ 个从 [d] 到 [r] 的映射的公开集合中均匀抽取，并在各方共享一份零代价的经典预处理记录之后才揭示。作者固定全变差容差 τ，并令期望保真度容差 ε 在 d ≥ r → ∞ 时趋于零。他们证明，在具备量子存储且披露后允许一次经典回复的条件下，最坏情形拷贝复杂度为 Θ((d + r^{3/2})/ε)，与提前披露情形下可达到的阶相同；若量子存储与经典回复二者之一不可用，复杂度则升至 Θ((d + √r min{d, Λr})/ε)。对于均匀四wise独立的标号，在拷贝数足够多时，最优峰值存储开销与峰值回复长度分别被确定到 O(d) 个量子比特与 O(r) 比特以内。在 d = k³、r = k² 的特定参数区域，Θ(k) 次 Walsh 查询即可实现拷贝复杂度上最大的渐近分离——相差 Θ(k) 倍。作者进一步证明，单个规模至多为 Λ_k 的查询集序列能够对覆盖率有远离零下界的任意协议序列施加界，当且仅当 Λ_k/k → ∞；并且对每个固定的 0 < γ < 1，在输入—查询对同时满足两项误差容差的条件下单次运行中，两种开销均以至少 1 − τ − o(1) 的概率达到其各自首项的至少 (1 − γ) 倍比例。

---

## 478. Paper In, Proof Out: Near-Automatic Verification of Distributed Systems Proofs

**arXiv ID:** 2612.50512 | [PDF](https://arxiv.org/pdf/2612.50512v1)

**作者:** Afonso Tinoco `[一作]` (Técnico (ULisboa)), Rodrigo Rodrigues `[通讯]` (Técnico (ULisboa))

**关键词:** `Distributed, Parallel, and Cluster Computing` `AI Code Assistant` `Safty and Privacy` `Large Language Model` `Agentic AI` `Text`

分布式协议（如共识协议）是各类关键系统的基石，然而协议中细微的缺陷可能多年未被发现，原因在于论文中的证明难以审查，而机器检验的证明虽能提供更强的可靠性保证，却因所需的专业知识与工作量而在实践中鲜有构建。为解决这一问题，作者提出了 Tagides——一个端到端系统，它接收分布式协议论文作为输入，利用 AI 智能体生成机器可检验的安全性证明或经过验证的反例，同时将人工投入限定在规格说明的审查环节。Tagides 将 PyDaf（一种 Python 领域专用语言，提供分布式系统抽象与证明生成策略，并可编译为 Dafny）与一个编排器（orchestrator）相结合：编排器依据论文核查规格说明，并在证明与反例搜索开始前将其冻结，从而缩小搜索空间，并防止智能体通过篡改协议规则来使证明通过。在手工证明 Streamlet 协议时，PyDaf 相比原生 Dafny 将代码量减少了 3.5 倍。在十个核心协议上，Tagides 成功证明了其中八个的安全性，并为存在缺陷的两个协议（Zyzzyva 和原始 IBFT）生成了经过验证的反例。在 110 篇共识协议论文上，单次无人值守运行可对 93 篇（84.5%）完成建模，并证明了其中 37 篇（33.6%）的安全性。

---

## 479. COAT: Co-Optimizing Agent Trajectory Retrieval

**arXiv ID:** 2612.50514 | [PDF](https://arxiv.org/pdf/2612.50514v1)

**作者:** Haikai Zhao `[一作]` (Simon Fraser University), Zhenman Fang `[通讯]` (University of Minnesota)

**关键词:** `Databases` `Retrieval` `Optimization` `Computational Efficiency` `Hyperparameter Search` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Graph` `Sequential` `Benchmark`

大语言模型智能体会跨向量存储、图存储和关系存储检索过往执行轨迹作为情景记忆，以指导多步推理并避免在新任务上重复先前错误。与关系查询优化中等价执行计划返回相同答案不同，轨迹检索计划的查询计划结构或参数发生变化会改变所检索的记忆，进而影响智能体的任务质量、词元消耗和延迟。优化此类计划十分困难，因为在缺乏解析式代价模型的情况下评估候选计划需要代价高昂的完整回合式智能体推演，计划结构与算子参数在庞大的设计空间中呈现强相互依赖关系，且异构工作负载偏好不同的检索计划。作者提出了COAT，据称为首个面向跨存储智能体轨迹检索、联合搜索查询计划与配置的多目标优化器。COAT将多样化的查询计划与配置嵌入连续潜空间以进行联合探索，并通过设计空间剪枝与结构空间高斯过程在有限预算下发现质量、词元消耗和延迟的帕累托前沿；在运行时，它复用探索历史而无需额外的性能剖析运行，即可为每个查询选择最优检索计划。在三个长程智能体基准测试中，COAT达到无记忆智能体1.37倍至5.09倍的任务质量，在平均质量上优于六种基于经验的记忆基线，同时词元消耗最多减少64.2%、延迟最多降低60.3%，并且在相同评估预算下发现的帕累托前沿，其归一化超体积比竞争性设计空间搜索方法高出最多113.6%。

---

## 480. Causal Quantization of Ordered Vectors: Finite Horizons and High-Resolution Limits

**arXiv ID:** 2612.50508 | [PDF](https://arxiv.org/pdf/2612.50508v1)

**作者:** Yiqian Liang `[一作]` `[通讯]` (University of Cambridge), Yiqian Liang (University of Cambridge)

**关键词:** `Information Theory` `Compression` `Optimization` `Sequential`

本文研究了在最大坐标误差准则下，为确定因果量化器（针对有序向量）的字母表大小需要多少次传输：其中全局误差界须在每个输入上成立，而当输入接近前一次重构值时则适用更精细的界。作者证明，对于给定的固定实数容差，精确的最小字母表大小在有限次传输后即趋于稳定，但即便在一维情形下，从单个符号首次增加到两个符号也可能被任意延迟。在高分辨率情形下，维数为 d 时的首项由至多 2d + 1 次传输（含初始化）决定，且该界被证明是紧的。对于固定的正全局半径与触发半径，作者给出了在每个视界处首项系数的一个几何公式，并刻画了该系数首次达到其极限值的视界。当三个半径同时变化时，从依赖于维数的临界点起存在一个一致的界，且在整个参数范围内余项达到最优阶。对于有理半径，精确的可行性可通过在重构状态上进行有限递归来判定，而相应的逆结果允许使用任意因果记忆。

---

## 481. DRAMA++: Reverse-Engineering Asymmetric and Hierarchical DRAM Address Mappings

**arXiv ID:** 2612.50466 | [PDF](https://arxiv.org/pdf/2612.50466v1)

**作者:** Heechul Yun `[一作]` `[通讯]` (University of Kansas), Heechul Yun (University of Kansas)

**关键词:** `Hardware Architecture` `Safty and Privacy` `Computational Efficiency` `Optimization` `Benchmark`

准确的DRAM地址映射对于微架构安全性与性能隔离研究至关重要，然而经典的基于时序的逆向工程工具（如DRAMA）依赖于若干假设——干净的内存级并行性、GF(2)上原始物理地址的线性性、单一统一的异或映射以及平坦的存储体等价性——而这些假设在现代x86-64（DDR4/DDR5）和ARM64（LPDDR4/LPDDR5）系统上经常被违反。为解决这些失效场景，本文提出了DRAMA++（v2.0），一个跨架构的逆向工程框架，引入了四项关键机制：L1D缓存组冲突过滤、从物理地址到设备地址的自动PCI/MMIO空洞与基址偏移归一化、面向具有N路通道交织和非二次幂边界的非对称DIMM的多区域恢复，以及通过嵌套GF(2)子空间分解实现的覆盖存储体、存储体组、秩、子通道和内存控制器的五级层次恢复。在九个ARM64和x86-64平台上的评估表明，DRAMA++能够精确恢复多达512个存储体、3路取模通道交织，以及完整的五级DDR5和8控制器LPDDR5层次结构，在16至256存储体的系统上端到端耗时仅1.4至17.7秒（在512存储体的AGX Orin上为196.9秒），且全程采用零标志的默认设置，性能优于当前最先进的工具。

---

## 482. What Aggregate Accuracy Hides in Multimodal Agent Memory

**arXiv ID:** 2612.50504 | [PDF](https://arxiv.org/pdf/2612.50504v1)

**作者:** Congwen Liang `[一作]` (Hunan University), Zijun Long `[通讯]` (Hunan University)

**关键词:** `Computation and Language` `Retrieval` `Explainability and Interpretability` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文质疑将单一端到端准确率均值作为多模态智能体记忆标准评价指标的做法，指出此类汇总分数混淆了不匹配的实验设置、在对齐条件下会相互抵消彼此相反的答案变化，并掩盖了分散于存储、检索与推理各阶段的错误。作者提出了MM-MemAudit——一个基于干预的诊断框架，通过在匹配的截断条件与预算、受控图像负载以及直接提供真实历史等条件下考察答案如何变化，从而定位失败环节。在对11个系统和三个开源视觉语言模型、跨四个基准的评测中，该研究揭示了各个阶段均存在瓶颈：在存储方面，五个8B规模的摘要型智能体在各基准上消耗了3至4倍的写入词元，却在20项对比中未能超越保留原始内容的LiteReopen，而在8K在线上限下原始指针仍具竞争力；在检索方面，在8B规模的WorldMemArena上，原始帧仅使平均准确率提升0.6个百分点，却翻转了20.8%的答案，其中76.5%的翻转在子任务内部相互抵消，受控负载测试进一步表明，图像帧虽能恢复视觉细节，却会干扰仅凭文本即可解答的查询。基于这些发现，作者提出一种选择性图像检索策略，仅在纯文本答案选择弃答时才调用图像，该策略在21.2%的查询上触发图像检索，并在2,987条留出的WorldMemArena查询上分别比纯文本检索和始终使用图像的检索高出2.8和1.7个百分点。最后，即使在8B规模的WorldMemArena上直接提供完整的状态转移历史，各系统仍有69%至83%的错误持续存在，表明状态推理仍是根本性瓶颈。该框架倡导超越单一分数排名，转向答案变化分析与真实历史核查，引导系统保留原始记录、选择性检索图像并强化状态推理能力。

---

## 483. Real-Time Minimal Risk Maneuver Planning for Autonomous Driving on Embedded Hardware

**arXiv ID:** 2612.50522 | [PDF](https://arxiv.org/pdf/2612.50522v1)

**作者:** Korbinian Moller `[一作]` (Technical University of Munich), Johannes Betz `[通讯]` (Technical University of Munich)

**关键词:** `Robotics` `Autonomous Driving` `Computational Efficiency` `Optimization`

本文研究了自动驾驶运动规划流水线中运行时失效这一难题，指出现有的运行时保障与在线验证方法在检测到故障时通常处于被动状态，无法提供主动响应。作者提出了一种嵌入式备份规划系统，将运行时监督与主动式最小风险机动规划相结合，该系统独立于标称自动驾驶软件栈运行，部署在运行实时操作系统的专用嵌入式硬件上。系统中的监督器（Supervisor）组件持续监测传入的轨迹，以检测无效输出或时序违规，一旦检测到故障，即由基于采样的回退规划器生成安全机动动作。该系统被集成到一个基于ROS 2的最先进开源自动驾驶框架中。实验结果表明，该系统能够在嵌入式实时硬件上可靠地执行面向安全的最小风险机动，包括受控的避障机动，并实现了极小的执行时间抖动和有界的最坏情况规划运行时间。

---

## 484. L$^2$WAM: Looped Latent World Action Models with Warm-Start Replanning for Manipulation

**arXiv ID:** 2612.50474 | [PDF](https://arxiv.org/pdf/2612.50474v1)

**作者:** Jeong-Jung Kim `[一作]` (Korea Institute of Machinery and Materials), Chang-Hyun Kim `[通讯]` (Korea Institute of Machinery and Materials)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Vision-Language-Action Model` `World Model` `Flow-based Model` `Ordinary Differential Equation` `Multimodality` `Image` `Sequential`

基于动作分块（action-chunking）的视觉运动策略通过预测多步轨迹实现了较高的操作精度，但开环执行完整动作块会在发生接触滑移、物体位移或外部扰动时延迟视觉反馈。现有能够实现高频闭环重规划的视觉-语言-动作模型与世界-动作模型依赖数十亿参数的重型骨干网络或视频扩散模型，要么在测试阶段忽略未来预测，要么对每个动作块从头去噪。为解决上述问题，作者提出了 L2WAM——一种紧凑的 0.2B 架构（策略参数 5300 万至 5400 万，峰值显存 0.46 GB），专为实时闭环控制而设计。在每个重规划步骤中，L2WAM 在冻结的潜空间中以单次前向传播预测未来的空间视觉特征，随后在缓存的多模态 KV 投影上迭代运行权重共享的动作 Transformer，以灵活推理深度精炼动作速度，且无需事后蒸馏；在各轮循环之间，模型保留尚未执行的动作前缀，将其与更新后的机器人状态对齐，并在新的视觉预测下热启动流匹配积分，从而在保持轨迹平滑的同时将 ODE 步数减半。在四个单臂 LIBERO 测试集上（每种设置 2000 次滚动试验），单个 0.2B 检查点取得了 97.7% 的平均成功率（Long 子集为 98.0%），每步耗时 14.3 毫秒（桌面级 GPU 上达 69.9 Hz），优于 3B 的 π0.5（96.9%）、7B 的 OpenVLA-OFT（97.1%）和 0.58B 的 LoopedWAM（96.1%），并在短间隔（k=4）设置下将精度提升 7.7 个百分点至 96.0%，耗时 22.3 毫秒。在 20 Hz 抓取中期扰动下，热启动循环将恢复率提升 11.0 个百分点至 87.0%（p=0.019），反应延迟缩短至原来的三分之一（100 毫秒）。在 12 个双臂 RoboTwin 2.0 任务上，仅用 600 条演示从零训练，L2WAM 达到 76.7% 的成功率，每步耗时 27.0 毫秒（37 Hz），比开环分块提升 14.2 个百分点（p=0.0076），循环机制（L=1 到 L=2）带来 6.7 个百分点的提升，同时单块变体可恢复 3 倍规模展开基线 97.5% 的性能。

---

## 485. How-Much Provenance for Streaming Dataflows

**arXiv ID:** 2612.50493 | [PDF](https://arxiv.org/pdf/2612.50493v1)

**作者:** Chrysanthi Kosyfaki `[一作]` (Hong Kong University of Science and Technology), Nikos Mamoulis `[通讯]` (University of Ioannina)

**关键词:** `Databases` `Computational Efficiency` `Data-Centric Learning` `Tabular` `Time Series` `Benchmark`

本文提出了面向流式数据流的"贡献量溯源"（how-much provenance），这是一种无需逐元组追踪即可报告每个数据源对某一输出元组、或对某个汇（sink）在给定时间范围内产生的全部元组贡献了多少数据的溯源形式。该方法在已声明的通道（channel）——即数据源、作用于其元组的谓词，或这些元组所遵循的路径——之上定义贡献量溯源，并将其刻画为一种"遗忘"元组标识但保留其重数的 how-provenance 的像。作者对各算子进行改造，使其在处理过程中利用每个通道和每个输出各一个计数器来计算溯源信息。为处理汇输出的时间累积问题，作者提出了时间型与版本化贡献量溯源，后者可在不同时间范围之间对比某一通道的贡献，并设计了双层时间索引：该索引在水位线（watermark）机制下容忍乱序输出，以前缀和形式存储溯源元数据，并能在旧元数据过期与否两种情况下以对数时间回答时间查询。在两个真实数据集（纽约出租车行程数据和 Twitter/X 数据）以及 NEXMark 基准测试上的实验表明，该方法以低于细粒度溯源和多项式标注基线的开销捕获贡献量溯源，且其前缀和结构在回答时间查询时快出数个数量级。

---

## 486. DuplexBridge: Enabling Full-Duplex GUI Interaction with Turn-Based Large Multimodal Models

**arXiv ID:** 2612.50494 | [PDF](https://arxiv.org/pdf/2612.50494v1)

**作者:** Caoyuan Ma `[一作]` (UTokyo), Yinqiang Zheng `[通讯]` (UTokyo)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Vision Language Model` `Multimodality` `Text`

本文针对基于轮次的多模态大模型API虽能流式返回回复、但在生成过程中无法接收新的用户输入，从而限制了全双工图形界面交互这一问题展开研究。作者提出DuplexBridge，一种交互层，它在客户端与规划API之间插入一个小巧的、经过微调的原生全双工模型，将连续观测与按需规划解耦，使模型能够在规划器工作期间持续监控进度并接受纠正。监督信号来源于可见结果、工具反馈以及对比性指令历史。在Workday-50上的离线评估表明，该控制器实现了49/50（98.0%）的交叉编辑撤销、23/25（92.0%）的四路授权与重新调度准确率，且无无效输出。在AnyDive上以DeepSeek V4.1 Flash作为规划器、涵盖92项任务的真实端到端评估中，DuplexBridge取得了95.7%（88/92）的最高完成率且零错误交付；与高速异步轮询相比，匹配成功所需的规划器调用次数减少了91.5%（由2,612次降至223次），与AnyDive相比减少了70.3%（由752次降至223次）；同时其发布到交付的中位延迟最低，为1.87秒，而异步方式为1.99秒，AnyDive为5.24秒，且主机回退调用仅占4.6%。

---

## 487. PigMap2: A Physical Information Guided Technology Mapping Framework

**arXiv ID:** 2612.50480 | [PDF](https://arxiv.org/pdf/2612.50480v1)

**作者:** Cunqing Lan `[一作]` (Fudan University), Keren Zhu `[通讯]` (Fudan University)

**关键词:** `Logic in Computer Science` `Optimization` `Benchmark`

传统VLSI设计流程将前端逻辑综合与后端物理设计相分离，各阶段之间往往需要耗时的迭代才能在性能、功耗和面积指标上实现收敛。现有方法难以应对两个关键挑战：一是如何利用物理指标的反馈来优化综合操作，二是如何建立贯通逻辑综合与物理设计的统一指标体系。针对这些局限，本文提出了PigMap2——一个通过中间表示（IR）布局将物理信息融入逻辑综合的技术映射框架，它利用布局推导出的线长与拥塞指标来引导技术映射，从而生成对物理设计友好的网表。主要贡献包括一种快速的IR布局算法、物理感知的指标体系以及一种新颖的映射算法。在EPFL基准测试集和IWLS'05基准测试集上，采用ASAP7工艺并使用OpenROAD工具进行布局布线评估，PigMap2相比当前映射流程在PPA上整体提升了12.7%，在EPFL基准测试集上相比此前最优的PigMap映射方案进一步提升3.3%。在IWLS'05基准测试集上，与Yosys的默认映射流程相比，PigMap2在保持面积基本一致的同时，将WNS改善了22.6%，功耗降低了34.4%。

---

## 488. WSP4Rec: Towards Controllable Weight-Space Programming for Recommender Systems

**arXiv ID:** 2612.50459 | [PDF](https://arxiv.org/pdf/2612.50459v1)

**作者:** Hongxu Ma `[一作]` (Fudan University), Shuigeng Zhou `[通讯]` (Fudan University)

**关键词:** `Information Retrieval` `Recommendation System` `Explainability and Interpretability` `Large Language Model`

权重空间编程（Weight-Space Programming, WSP）使大语言模型能够直接解读并修改神经网络权重，本文探讨了其在推荐系统中的实用价值——在该场景下，平台目标（如缓解流行度偏差）的演变往往快于用户反馈的积累。作者首先系统性地研究了面向推荐的WSP，发现存在一种"可编辑性—可控性"落差：大语言模型虽能引导已学到的偏好，却难以在保持个性化的同时精确控制这些改变。为弥合这一落差，本文利用了网络权重稀疏—稠密耦合中所蕴含的统计信息，推导出四条权重空间推理原则，分别支配编辑定位、方向解耦、幅度控制与行为可达性。这些原则支撑起WSP4Rec——一个理论引导、由大语言模型驱动的框架，在零数据与零前向传播的约束下，将原则引导的程序员与原则引导的批评者配对使用。在两个真实领域和六种异构架构上的实验验证了WSP4Rec的可控性、样本效率与可组合性。

---

## 489. Towards proving R(5, 5) = 43: A reduction to three completion problems on K43

**arXiv ID:** 2612.50436 | [PDF](https://arxiv.org/pdf/2612.50436v1)

**作者:** Liyun Dai `[一作]` `[通讯]` (DAMO Academy), Liyun Dai (DAMO Academy)

**关键词:** `Graphics` `Graph`

本文处理了关于拉姆齐数 R(5,5) 等于 43 这一长期悬而未决的猜想，将其归约为完全图 K43 上的三个显式边着色完备化问题。每个问题询问：在给定度数上界的约束下（两种颜色中最大度数分别为 22、23 或 24），一个部分着色能否被完备化而不产生单色 K5。作者在前两种情形中各固定了 903 条边中的 129 条，在第三种情形中固定了 191 条，从而证明该猜想成立当且仅当这三个完备化问题均无解。一个关键的计算机辅助步骤识别出 K18 的每个避免红色 K5 与蓝色 K4 的红蓝着色中共同存在的 40 条边的模式，并由 1,584 个证书支持，每个证书均经两个独立检查器验证。第二种归约避免了该计算，分别固定了 115、115 和 184 条边。两种归约都依赖于已发表的 24 阶分类结果（针对最后一种情形），而 Lean 4 则使用针对已发表结果和有限证据的显式输入验证了这两个等价性。这三个完备化问题本身仍未解决。

---

## 490. Towards Regional Solar Power Modelling with High-Resolution Cloud Mapping from Satellite and All-Sky Imagery

**arXiv ID:** 2612.50450 | [PDF](https://arxiv.org/pdf/2612.50450v1)

**作者:** Quentin Paletta `[一作]` (European Space Agency), Michael Eisinger `[通讯]` (European Space Agency)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Data Synthesis` `Super Resolution` `Segmentation` `Convolutional Neural Network` `Supervised Fine-Tuning` `Image` `Multimodality` `Physics Related`

本文针对高分辨率区域太阳能即时预测（nowcasting）所面临的难题展开研究，指出现有云监测手段的局限：静止轨道卫星的时空分辨率较低（5–15分钟、1–5公里），而低轨卫星虽成像质量更优，但重访周期长达数小时至数天，难以满足短期应用需求。作者提出BlueMirror，一种神经网络模型，能够基于地基全天空相机图像预测出类似低轨卫星视角的云场分布，并以Sentinel-2反射率影像和云掩膜作为监督信号进行训练。该模型可处理复杂的云形态与镜头畸变，在原生输入分辨率下实现秒级时间分辨率与十米级空间细节的局地大气监测，远超静止轨道卫星的能力。在为期一年的独立测试集上，BlueMirror重建反射率的相关系数达0.85，重建云掩膜的F1分数达0.90，不过重建误差随与相机系统距离的增加近似线性增长，在8–9公里处趋于明显。作者建议将多台天空相机网络的数据融合为连贯的区域视图，以实现实时高分辨率云监测；同时，预测得到的云场既可输入地表太阳辐照度反演算法，也可将模型改造为直接预测辐照度分布图，从而为区域太阳能即时预测和分布式光伏发电的监测改进提供两条互补的技术路径。

---

## 491. TARJMAN: An Algerian Dialect to Modern Standard Arabic Translation Corpus and Models

**arXiv ID:** 2612.50431 | [PDF](https://arxiv.org/pdf/2612.50431v1)

**作者:** Soumia Bouyahiaoui `[一作]` (National Higher School of Artificial Intelligence), Nihal Hocine `[通讯]` (National Higher School of Artificial Intelligence)

**关键词:** `Computation and Language` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

阿拉伯语方言（Daraja，即阿尔及利亚阿拉伯语）与现代标准阿拉伯语（MSA）之间平行资源的匮乏，限制了机器翻译的发展，也妨碍了方言使用者获取正式内容。为填补这一空白，作者发布了 TARJMAN——一个包含 35,287 对 Daraja-MSA 句对的平行语料库（含 206,670 个 Daraja 空白切分词元与 214,617 个 MSA 词元，短句平均约六个词元），其数据来源包括 crowdsourcing 众包平台、公开网络文本、已有学术资源以及作者本人完成的译文，其中约 90% 的句对为人工翻译。由于 Daraja 常以 Arabizi（拉丁字母转写）形式书写，语料库需先进行转写以转换为阿拉伯字母，并做文本规范化处理；作者在 5,000 对句子的子集上考察了两个规范化步骤所带来的影响。研究按 80/10/10 的比例划分数据，对四个模型进行了 Daraja 到 MSA 翻译方向的微调：AraT5、Adab、Qwen2-7B-Instruct 和 Llama-3.2-3B-Instruct。在测试集上，AraT5 取得最高成绩（BLEU 18.07、ChrF 40.31、ChrF++ 37.95），Adab 的表现与之非常接近（BLEU 17.81、ChrF 40.18、ChrF++ 37.94），而两个通用大语言模型的得分明显偏低（BLEU 分别为 3.35 和 4.37），凸显出专为该方言适配的模型所具有的优势。该语料库已依据 CC BY-NC 4.0 许可协议公开发布。

---

## 492. Arena-OM: Agent Harness for Ontology Matching Evaluation

**arXiv ID:** 2612.50420 | [PDF](https://arxiv.org/pdf/2612.50420v1)

**作者:** Zhangcheng Qiang `[一作]` `[通讯]` (Australian National University), Zhangcheng Qiang (Australian National University)

**关键词:** `Artificial Intelligence` `Benchmark` `Large Language Model` `Agentic AI` `Text`

本体匹配（Ontology Matching，OM）是实现本体互操作性的关键技术，然而现有的OM系统种类繁多——在编程语言和定制化配置上各不相同——这使得公平比较十分困难。为解决这一问题，作者提出了Arena-OM，一个面向OM评估的智能体平台，该平台借鉴了面向大语言模型的评测框架工程（harness engineering）思路，并构建了一个自主的大语言模型智能体。该智能体通过函数调用（function calling）访问内部数据集与评估标准，采用模型上下文协议（MCP）对接不同类型的OM系统，并利用技能（skills）来引导评估流程。作者通过复现本体对齐评估倡议（OAEI）2025年评测活动的结果，验证了Arena-OM的有效性，表明其具备面向实际应用的统一OM评估自动化能力。

---

## 493. Component Replacement in Transfer Learning Systems Under Joint Regret and Loss Criteria

**arXiv ID:** 2612.50428 | [PDF](https://arxiv.org/pdf/2612.50428v1)

**作者:** Tyler Cody `[一作]` (University of Virginia), Peter Beling `[通讯]` (University of Virginia)

**关键词:** `Machine Learning` `Optimization` `Domain Adaptation`

本文研究了这样一个问题：在迁移学习系统中替换某个学习组件时，为证明失败而必须保留哪些源历史，具体是在要求新系统要么匹配所选定的后悔值与损失之间的平衡、要么保留所有可达权衡的条件下展开的。作者研究的是有限确定性系统，其中操作者在选定策略之前可以观察到存留的库，所考虑的场景包含 n ≥ 2 个可能世界、至多 s 个原始观测单元，以及由至多 r 条历史所支撑的稳定拟合。他们推导出了所需历史数量的紧界：对于以后悔值优先的选择准则为 r + s + 2n − 1，对于保留所有权衡为 r + s + n，并表明当每个非空子库都可被采纳时，更强的要求反而允许更小的最坏情形见证。他们进一步表明，选择单个点可能需要额外的历史来确立其持续最优性，而当仅有观测划分变粗时，在 2 ≤ s ≤ n 的情形下两个紧界之差为 1。在对共享均值的利普希茨依赖条件下，完整的比较在固定维数中容许一个逆规模的近似，而参考选择则可能是不连续的。作者给出了经穷举枚举验证的精确检验方法，并通过一个模拟生产线示例说明其实际影响：在两次撤除后重新拟合会使所需容许量从 2.589 个单位升至 10.402 个单位，从而在五单位阈值处逆转了审批结论。

---

## 494. STLQ++: Efficient Index Construction and Search with Topological Linkage Vector Quantization

**arXiv ID:** 2612.50427 | [PDF](https://arxiv.org/pdf/2612.50427v1)

**作者:** Kuizhi Liu `[一作]` (Xidian University), Jianfeng Ma `[通讯]` (Xidian University)

**关键词:** `Databases` `Retrieval` `Compression` `Computational Efficiency` `Optimization`

多码本量化（MCQ）被广泛应用于近似最近邻搜索，能够实现紧凑存储与快速的非对称距离计算，但传统方法对数据库向量进行独立编码，忽略了邻近向量之间的空间冗余，从而在有限比特预算下限制了精度。作者此前提出的拓扑空间链接量化方法（STLQ）通过紧凑的有向森林利用跨向量冗余，但存在构建开销大、检索时依赖顺序遍历的问题。作为其后续改进，STLQ++通过若干机制解决上述问题：一种基于排序的单偏差编码器，在改进码字初始化的同时减少昂贵的精修开销；一种交替式全量重放训练流程，将重复构建有向森林的开销予以分摊；一种基于优化内存布局的SIMD加速扫描方案，将并行的码字打分与顺序的父节点分数累加解耦；以及一种轻量级的ADC校准方法，复用已有的范数标签来补偿范数失真，而无需额外的逐向量存储。在百万级和十亿级数据集上的实验表明，与现有方法相比，STLQ++通常能够实现更低的重构误差和更优的召回率-吞吐量权衡，同时相较STLQ大幅降低了构建成本。

---

## 495. Accurate imputations can yield biased statistical estimates

**arXiv ID:** 2612.50444 | [PDF](https://arxiv.org/pdf/2612.50444v1)

**作者:** Roy Seo `[一作]`, for the Alzheimer's Disease Neuroimaging Initiative `[通讯]`

**关键词:** `Machine Learning` `Data-Centric Learning` `Data Synthesis` `Explainability and Interpretability` `Diffusion model` `Tabular` `Biomedical Data` `Benchmark` `Alzheimer's Disease` `Electronic Health Records`

本研究考察了缺失数据插补中逐点重构误差与下游统计有效性之间的脱节问题，在涵盖四个数据集、共116,381次神经心理学评估就诊、36种缺失设定下对七种方法进行了基准比较。结果显示，最优方法取决于评价准则：ReMasker在36种设定中的34种下取得了最低均方误差，而条件扩散模型则在全部36种设定下取得了最低连续分级概率评分和逐特征Wasserstein距离。关键在于，不同方法对诊断组效应量以及低于认知筛查阈值的就诊比例造成了不同的扭曲，表明逐点精度更优并不能保证统计推断的可靠性。另一项发现涉及聚合顺序：先将五个扩散模型生成的插补值取平均再计算效应量，可改善逐点重构效果，但相对于先分别计算效应量再取平均，会使中位效应量偏差的方向发生反转，这一模式在50%和75%缺失率下、全部15项诊断比较中均保持一致。作者据此认为，生成式插补的统计后果同时取决于评价目标以及聚合与分析的顺序，并主张基准评测应在重构保真度和分布保真度之外，同时评估下游统计保真度。

---

## 496. Checking Clinical Risk Models for Directional Reversals and Incompatible Nested Outcomes

**arXiv ID:** 2612.50454 | [PDF](https://arxiv.org/pdf/2612.50454v1)

**作者:** Zhiyu Liu `[一作]` (Tianjin Medical University), Xinyu Yang `[通讯]` (Tianjin Medical University General Hospital)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Safty and Privacy` `Tabular` `Biomedical Data` `Electronic Health Records` `Benchmark`

本文研究了一个问题：对于同一患者，临床预测系统可能对较窄的结局（如14天死亡率）给出比更宽结局（如6个月死亡率）更高的预测风险，即使随着病情加重预测风险从不应下降。作者在七类模型族上评估了两种患者内部一致性检验——方向性反转和不兼容的嵌套结局概率——包括线性回归、符号约束回归和样条逻辑回归、无约束与单调梯度提升树，以及两种表格基础模型（TabPFN-3.5和TabICL-v2）。研究使用国际卒中试验数据集（1991—1993年的4,217例训练患者；1994—1995—03年间来自365家医院的7,490例评估患者），分别为14天死亡、6个月死亡和6个月死亡或依赖分别拟合模型。结果显示，无约束树模型中有82例患者（1.09%）出现较窄结局超过较宽结局逾1个百分点的情况，单调树模型为36例（0.48%），TabPFN-3.5为14例（0.19%），TabICL-v2为20例（0.27%），回归模型则少于5例（<0.07%）。值得注意的是，单调树模型通过了全部12项方向性检验，却仍产生了36例不兼容情形，最大差异达12.37个百分点，表明仅有方向单调性并不能保证嵌套结局的一致性。作者对所有模型应用了等权保序投影以恢复概率排序；在21个模型—结局组合中，队列层面的AUROC仅变化−0.000031至+0.000280，但个体患者的预测发生了显著改变，差异最大的树模型案例中两项死亡率估计值各偏移了10.10个百分点。在风险严格单调的模拟实验中（100个队列，每队列N=500），无约束模型的平均AUROC达0.7500—0.7858，但当肌酐升高1 mg/dL时，仍有超过5%的患者风险下降逾1个百分点，其中68/100次树模型拟合出现此类反转（在AUROC最优的拟合中为29/50），相比之下TabPFN-3.5为24/100，TabICL-v2为20/100。在多器官交互情形下，加性的MonotoneTabPFN-3.5在单一生物标志物上保持了准确性，但在四项指标上使理想（oracle）对数损失恶化。作者得出结论：报告嵌套结局的临床风险系统除方向性约束外，还需要直接的概率排序审计，因为仅靠单调性不足以防止逻辑上不一致的预测。

---

## 497. The Materials Scientist Agent: Reinforcement Learning for Crystal Discovery

**arXiv ID:** 2612.50434 | [PDF](https://arxiv.org/pdf/2612.50434v1)

**作者:** Alfonso Amayuelas `[一作]` (University of California, Santa Barbara), William Yang Wang `[通讯]` (University of California, Santa Barbara)

**关键词:** `Machine Learning` `Generation` `Optimization` `Reinforcement Learning from Human Feedback` `Drug Discovery` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Text` `Graph` `Physics Related`

本工作将新型无机晶体的发现构建为一个搜索问题：在该问题中，评估只能告知候选结构是否稳定，却无法指出如何改进，并据此开发了一个基于大语言模型、通过强化学习训练的定向材料搜索智能体。这个40亿参数的模型配备了计算工具，可在多轮交互中以Wyckoff表示法提出候选结构、检验其新颖性，并评估其稳定性与性质；同时采用组级评分机制，将得分在重复出现的结构之间分摊，以抑制智能体反复提交同一个优良材料。作者在来自MP-20的域内成分、来自WBM的域外成分以及带隙目标上进行了评估（所有结构均由留出的机器学习原子间势进行判定），结果表明，无论对于已知成分还是未知成分，强化学习都使稳定、独特且新颖（S.U.N.）结构的产出率较监督微调提高了近一倍。所得的40亿参数智能体优于GLM-5.3 Flash，并接近作为教师模型的Gemini 3.1 Pro；在带隙目标上，它找到的S.U.N.宽隙材料数量可达最先进晶体生成语言模型的七倍。当改用Gemini 4 Argon作为教师时，同一模型在成分条件化任务上超越了Gemini 3.1 Pro。作者还展示了该智能体在搜索用于太阳能电池的无铅钙钛矿方面的适用性。

---

## 498. Many Heads, One Pass: When Are Calibrated LLM Probes Worth Their Cost?

**arXiv ID:** 2612.50433 | [PDF](https://arxiv.org/pdf/2612.50433v1)

**作者:** Vivek Singh `[一作]` (Independent Researcher), Weijia Chen `[通讯]` (Independent Researcher)

**关键词:** `Machine Learning` `Classification` `Computational Efficiency` `Representation Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Image` `Video` `Benchmark`

本文研究了在冻结的大语言模型隐状态上训练一组经过校准的线性探针，对于针对同一输入进行多个分类决策而言何时是一种值得采用的方法，主要在文本任务上考察了准确率、标签效率和推理成本，并在图像和视频上进行了压力测试。作者发现，多个探针共享单次大模型前向传播所能带来的节省，在很大程度上取决于所施加的质量约束：当允许所有探针的平均验证AUROC最多下降0.005时，将每个探针都停在同一个共享层上可使估计的推理时间减少38%–48%；但若要求每个单独探针都必须满足同样的AUROC限制，节省幅度就缩小到仅0%–16%。在标签效率实验中，当每个探针仅有48条标注记录时，始终使用同一全深度表示所得到的平均AUROC高于作者所提出的层选择与池化策略规则，这一结论在测试的全部三个基准上均成立，不过该比较仅适用于能够划分为训练集、选择集和校准集的样本，并排除了可用样本过少的标签。固定探针并未始终优于零样本提示，而在全监督条件下，微调编码器在两个多标签基准上取得了相近的观测AUROC，但推理成本要低得多，这引发了人们对基于探针的方法相较于更简单替代方案是否具有实际优势的疑问。

---

## 499. Exact Router Extraction in Production Mixture-of-Experts LLMs

**arXiv ID:** 2612.50417 | [PDF](https://arxiv.org/pdf/2612.50417v1)

**作者:** Jiashuo Liu `[一作]` (Cyberspace Force Information Engineering University), Shaozhen Chen `[通讯]` (Cyberspace Force Information Engineering University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

本文研究了能够获取连续输入和输出分数的外部攻击者是否可以恢复稀疏混合专家（Mixture-of-Experts，MoE）语言模型中隐藏的路由权重，并考察了针对此类攻击的实用防御手段。作者证明，大幅度的连续输入会削弱较浅层引入的非线性，致使深层路由模块中陡峭的切换边界直接暴露在最终输出分数之中。基于这一观察，他们提出了一种黑盒提取方法，仅利用一小部分输出分数、甚至仅利用 top-5 对数概率，即可分离并恢复隐藏的路由器。在未作修改的 Granite-1B（FP32）和 OLMoE-1B-7B（原生 BF16）上，该方法分别恢复了全部 24 个和 4 个深层路由器，权重余弦相似度分别达到 0.999981 和 0.99 以上，下一词预测一致率分别达到 99.03% 和 81.94%。在防御方面，作者证明，软化离散切换开关或引入随机性以隐藏路由边界会带来固有的精度—安全性权衡，并造成可观的 GPU 延迟开销。相比之下，他们表明，只需将输入范数限制在正常词元范围内，便几乎以零代价、且不损失模型质量地阻断深层提取攻击，因为该攻击从根本上依赖于异常大的输入。

---

## 500. Equidistribution of quadratic characters at the roots of a polynomial, and self-dual generalized Reed-Solomon codes

**arXiv ID:** 2612.50432 | [PDF](https://arxiv.org/pdf/2612.50432v1)

**作者:** Witold Sikora `[一作]` `[通讯]` (Jagiellonian University), Witold Sikora (Jagiellonian University)

**关键词:** `Information Theory`

本文研究了二次特征在多项式的根处取值时的等分布问题，具体而言是对于 a∈A 时的符号 η(P'(a))，其中 P=∏(x−a)，并将这一分布与广义 Reed-Solomon（GRS）码的自对偶性判据联系起来：以 A⊆F_q 为评估集的 GRS 码是自对偶的，当且仅当所有这些二次特征取值相等，对扩展 GRS 码也有类似的判据。作者研究了当 A 为随机 n 元子集时这 n=|A| 个符号的联合分布，并证明：除了它们的乘积被固定这一约束之外，只要 n≤√q/7，这些符号便是等分布的，相对误差不超过 2^{−n/2−1}。证明将符号分布表示为多项式的特征和之和，并利用 Weil 界对其进行估计，同时借助一个关键的对称性将分析归结为次数至多为 n/2 的多项式。作为推论，只要 q≥16L²，每个容许长度 L 上的 MDS 自对偶码都存在于 F_q 上，渐近地只要 q≥(4+o(1))L² 即可，这显著改进了此前已知的、关于 L 呈指数增长的显式阈值。作者还给出了长度直至 √q 阶的自对偶 GRS 码评估集个数的渐近计数，推广了此前仅覆盖 n=o(q^{1/4}) 的结果。同样的特征和展开还给出了小长度的精确封闭公式，包括长度 8 的情形（其计数由椭圆曲线上点的个数决定）、同一长度的 GRS 码与扩展 GRS 码之间的精确关系，以及对每个奇 q 给出了容许存在自对偶 GRS 码与扩展 GRS 码的长度直至 14 的完整列表：除七对 (q,L) 之外每个容许长度都会出现，且这七对均满足 q≤L+5；对于其中四对例外情形，作者构造出了既非 GRS 码也非扩展 GRS 码的 MDS 自对偶码。

---

## 501. Adapt, Then Certify: Stage-Decoupled Selective Prediction with Knowledge Graph Foundation Models on Unseen Graphs

**arXiv ID:** 2612.50418 | [PDF](https://arxiv.org/pdf/2612.50418v1)

**作者:** Xiaoli Yu `[一作]` (Chongqing University of Posts and Telecommunications), Jiamiao Liu `[通讯]` (Army Medical University)

**关键词:** `Machine Learning` `Domain Adaptation` `Classification` `Representation Learning` `Meta Learning` `Graph Neural Network` `Graph` `Benchmark`

知识图谱基础模型虽能对未见过的图进行链接预测查询，却无法指出哪些答案是正确的；而已有的、在固定模型条件下进行的认证选择方法，当排名靠前的预测频繁出错时往往只能认证极少的答案，而在带标注查询上微调模型则会消耗认证所需的标注。为缓解这一矛盾，作者提出了一种阶段解耦框架，将无标注适应与认证选择相结合：首先利用模型的预训练目标，依据目标图中的已知事实对模型进行适应；随后将部分标注预算用于验证适应后模型最自信的答案是否准确（否则弃答），并拟合一个对查询进行排序的线性门控；最后由在均匀采样且未被前序阶段读取的标注上校准的共形选择决定返回哪些答案，从而在模型与门控均可改变的情况下仍保证结论成立（以至少0.9的概率，返回答案中错误比例不超过20%）。在两次前瞻性ULTRA评估中，当标注预算同为800和1300时，该方法在开发所用的十二个家族的新图上，相较于未经修改模型上表现较好的两种基线门控，将家族平均认证答案率提高了1.49和1.66个百分点；在另外十二个新家族上提高了6.05和6.30个百分点，其中两个家族贡献了约四分之三的增益。在不进行置信度检查且标注划分相同的情况下，仅进行适应这一步骤，就在两种预算下将ULTRA、TRIX和Flock在这五个图集合上的该比率全部提升。

---

## 502. BB-GRPO: An Uncentered Brevity Bonus for Chain-of-Thought Compression

**arXiv ID:** 2612.50540 | [PDF](https://arxiv.org/pdf/2612.50540v1)

**作者:** Anar Lavrenov `[一作]` `[通讯]`, Anar Lavrenov

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text`

推理模型在思维链生成中消耗大量词元，导致推理成本急剧上升，而现有的长度感知型GRPO变体以长度信号为中心，会无意中惩罚那些冗长但正确的推理轨迹，使其获得负优势值。作者观察到，在强压缩条件下，字面意义上的L-GRPO公式会使MATH-500准确率在150至200个训练轮次之间从90.2%骤降至70.8%。为解决这一问题，作者提出BB-GRPO，该方法引入一个非负、非居中的简洁性奖励，按推理轨迹相对于其所在组内最长正确轨迹的缩短比例，将其加到正确轨迹的优势值上（包括那些同时包含错误轨迹的组），并用单一系数控制该奖励的幅度；奖励与策略损失均仅作用于推理词元，从而减少每次更新的词元数量。在8192词元预算下，使用Qwen3.5-4B与LoRA时，BB-GRPO将MATH-500准确率从50.0%提升至91.6%–93.2%，同时在两次运行中将推理长度中位数从7475词元降至508–534词元，且在相同训练预算下未出现性能退化。与相同协议下的DDCA规则相比，BB-GRPO生成的回复短2.7倍，准确率高出2.6–4.2个百分点；并且它达到或超过了L-GRPO与SCA think规则的最佳检查点性能，而这两种方法在相同训练预算结束时均出现准确率下降。

---

## 503. Inter-Frame RVQ Search with a Calibrated Spectral Proxy for Neural Audio Codecs

**arXiv ID:** 2612.50528 | [PDF](https://arxiv.org/pdf/2612.50528v1)

**作者:** Haoran He `[一作]` `[通讯]`, Haoran He

**关键词:** `Sound` `Compression` `Optimization` `Auto Encoder` `Audio`

本文研究了在冻结编解码器中修正残差向量量化（RVQ）所产生的帧级索引，以提升神经音频编解码器重建质量的问题，其出发点是：解码器对相邻帧进行联合合成，因此某一帧的最优索引可能依赖于其邻近帧所选的索引。所提出的方法使用一个小型时序网络，为每帧的十个候选索引元组估计解码后的对数梅尔频谱，并配合一个小型回归头，利用局部频谱误差与量化器几何结构来校准每次替换所预测的增益；更新以相互分离的帧成组并行推进，且每一后续组都能立即受益于已修正的序列。在128位留出说话人上，该方法将三阶段DAC在2.584 kb/s下的宽带PESQ从2.262提升至2.571；而若将所有更新推迟到每轮扫描结束时统一执行，尽管预测器调用次数同为22次批量调用，PESQ却仅为2.136，凸显了顺序传播的重要性。在六种编解码器上，相对于原生选择的PESQ增益的配对95%置信区间在五种情形下均位于零以上，且原始解码器架构与固定宽度的索引码率保持不变。

---

## 504. FlowTether: Online Policy Distillation for Flow-Matching Vision-Language-Action Models under Nested Drift

**arXiv ID:** 2612.50536 | [PDF](https://arxiv.org/pdf/2612.50536v1)

**作者:** Jingliang Gu `[一作]` `[通讯]` (Nanjing University of Science and Technology), Jingliang Gu (Nanjing University of Science and Technology)

**关键词:** `Robotics` `Knowledge Distillation` `Robotic Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Vision-Language-Action Model` `Flow-based Model` `Ordinary Differential Equation` `Multimodality` `Sequential`

FlowTether 针对流匹配（flow-matching）视觉-语言-动作（VLA）模型的在线策略蒸馏难题展开研究：该难题源于两个相互耦合的时间尺度所引发的嵌套漂移——内层连续时间去噪循环中的局部误差会在多步积分过程中不断累积，并级联传导至外层物理控制循环，造成状态漂移与轨迹停滞。所提出的框架将双尺度连续监督与受控的轨迹收集相结合：在每一个欧拉积分区间内以均匀采样的连续时刻对齐学生模型与教师模型的速度，同时辅以共享噪声的全链路动作对齐，且全过程无需修改学生模型架构或原生多步采样器。在多轮蒸馏过程中，采用余弦衰减的教师干预以稳定早期的长时程轨迹，并通过因果式的超时尾部截断剔除重复的失败片段。在无教师干预的自主评估下，FlowTether 将 SmolVLA-0.45B 在 LIBERO 上的成功率从 81.15% 提升至 97.30%，与 3.35B 的 π₀.₅ 教师模型持平；在未见过的 CALVIN-D 上将性能从 2.534 提升至 4.514，恢复了教师模型 95.6% 的性能；并在三项真实世界的 AgileX Piper 任务上将成功率从 61.7% 提升至 80.0%。该方法还可扩展至 SmolVLA-0.24B，并将推理峰值显存降低 7.7 至 19.2 倍，且不带来任何部署开销。

---

## 505. The Turandot Protocol for Self-Renewing Reasoning Benchmarks

**arXiv ID:** 2612.50506 | [PDF](https://arxiv.org/pdf/2612.50506v1)

**作者:** Jens Lehmann `[一作]` (TUD Dresden University of Technology), Sahar Vahdati `[通讯]` (TUD Dresden University of Technology)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Data Synthesis` `Transformer` `Large Language Model` `Text` `Benchmark`

随着语言模型能力的不断提升，固定的推理基准面临饱和风险，且已发表的题目可能泄露到后续模型的预训练数据中。本文研究了能力日益增强的模型能否为其同行生成更具挑战性的推理问题，并提出了Turandot——一种自我更新的评估协议，在该协议中，参与模型既负责编写也负责求解推理问题，通过回归参赛的模型将各届锦标赛的得分关联起来。作者设计了25个推理任务族，涵盖构造、规划、演绎、归纳和溯因，每个任务族均配有用于筛选所提问题和评判解答的程序。在三届锦标赛中，共对44种模型配置在5,235道计分任务上进行了评估，产生111,126次评分作答。核心发现是，求解能力与各模型所编写任务的难度呈强相关，三届锦标赛中斯皮尔曼相关系数介于0.89至0.92之间，表明能力更强的模型能为其同行生成更难的问题。

---

## 506. Sample-Only Coupling with a Retained Draw

**arXiv ID:** 2612.50499 | [PDF](https://arxiv.org/pdf/2612.50499v1)

**作者:** Hyunsung Lee `[一作]` `[通讯]`, Hyunsung Lee

**关键词:** `Machine Learning` `Optimization`

本文研究仅通过抽样将一个保留的抽样结果与来自第二个分布的精确抽样结果进行匹配的问题，并追问此类匹配能够以多高的频率实现。在样本量硬上限的约束下，作者证明最小可能的失配等于两个经验分布之间的期望全变差距离，并证明循环匹配器能够达到该下界且往往提前终止。在平均预算的约束下，他们证明了两个下界，并提出一种按发现顺序学习标签的规则；该规则在幂律分布、等概率分布以及每个标签按固定相对量变化的情形下，在两种约束下均达到最优排序，且既不需要秩信息也不需要概率信息。在对模型答案进行重放实验时，作者发现固定的引导策略可以获得比基于发现顺序的方法更高的一致性，而在与相同支出水平下的固定环形策略比较时，所提规则的优势较小，且其正负方向随预算的变化而改变。

---

## 507. Tight Bounds for Online Load Balancing in Random Order and under Unknown i.i.d. Arrivals

**arXiv ID:** 2612.50517 | [PDF](https://arxiv.org/pdf/2612.50517v1)

**作者:** Ohad Ayvazo `[一作]` (Bar-Ilan University), Ilan Reuven Cohen `[通讯]` (Bar-Ilan University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究了在线负载均衡的竞争比问题，其中作业作为独立同分布的样本从固定图（定义在 d 台机器上）的边中到达，每个作业指定两台机器，而调度器必须立即选择其中一台。作者证明，当底层图对调度器隐藏时，最优的最坏情形竞争比从 Θ(log log d) 增大到 Θ(√(log d))，从而解决了 Bansal、Prabhu、Singla 和 Sundaram 提出的一个公开问题。具体而言，即使作业数恰好为 d，任何随机化调度器都存在一个连通简单图，使其负载以高概率达到 Ω(√(log d))，而离线最优值仅为 2，且即使调度器事先知晓实际实现的最优值，该下界依然成立。本文进一步在无关机器模型（机器可接受任意作业子集，且加工时间不超过 1）中，为最优的最坏情形期望完工时间给出了紧的匹配上界与下界，证明其等于 Θ(b + √(b log d))，其中 b ≥ 1 为任意实数，b 表示随机顺序下的离线最优值，或未知独立同分布到达情形下其期望值。该界改进了此前针对中等负载情形的保证，并且即使每个作业仅有两个选择时也是紧的；在这一受限情形下，一个简单的、为每台机器维护两个计数器的贪心算法即可达到该界（针对单位作业）。

---

## 508. Successive Multi-Target Detection in OFDM ISAC Systems Under Phase Noise

**arXiv ID:** 2612.50475 | [PDF](https://arxiv.org/pdf/2612.50475v1)

**作者:** Mohammad Mahdi Mojahedian `[一作]` (Chalmers University of Technology), Henk Wymeersch `[通讯]` (Chalmers University of Technology)

**关键词:** `Information Theory` `Object Detection` `Optimization`

随着集成感知与通信（ISAC）系统工作频率的升高，振荡器相位噪声（PN）成为一种严重的性能劣化损伤，尤其在OFDM雷达中，强目标引起的PN致载间干扰（ICI）会形成密集的干扰基底，掩盖较弱回波，导致常规二维FFT处理和标准干扰对消产生虚假检测和目标漏检。针对该问题，作者提出了一种基于正交匹配追踪（OMP）框架的多目标检测算法，该算法在共享含噪本振的单基地场景下，融合了混合极大似然/最大后验（ML/MAP）估计器，联合估计时延、多普勒以及各目标的差分PN实现，从而实现对强目标ICI特征的精确重构与对消。仿真结果表明，所提出的相位噪声感知OMP算法能够有效抑制干扰、减少虚假检测，并成功识别出传统方法无法检测的弱目标。

---

## 509. FlemingBench: How Many Scientific Discoveries Are Our AI Agents Missing?

**arXiv ID:** 2612.50532 | [PDF](https://arxiv.org/pdf/2612.50532v1)

**作者:** Yiru Dong `[一作]` (PrismShadow), Junhao Hu `[通讯]` (PrismShadow)

**关键词:** `Artificial Intelligence` `Benchmark` `Agentic AI` `Large Language Model` `Text`

本文提出了FlemingBench,这是一个旨在衡量"ExDiscovery"(即AI智能体在已被分配的原定任务之外所取得的发现)的基准,其灵感源自弗莱明偶然发现青霉素这一事件。该基准将任务置于受控的虚拟环境中,在这些环境中所有可能的发现空间均为已知,从而能够精确评估智能体在既定目标之外发现了多少内容。仅使用任务指令时,八个AI智能体的ExDiscovery平均得分仅为14.0%,对应86.0%的发现遗漏率。作者还开发了细粒度指标来分析智能体如何做出或遗漏发现;例如,尽管GPT-6 Astra与GPT-6.3 Astra建议进一步调查的频率相同,但在起始证据和剩余预算相同的独立运行中,GPT-6 Astra的ExDiscovery平均得分为33.0%,而GPT-6.3 Astra为66.1%,这揭示出仅凭表层行为指标无法捕捉到的发现能力上的显著差异。这些发现共同凸显了系统性地评估AI智能体不仅发现了什么、还遗漏了什么以及如何遗漏的必要性。

---

## 510. Supervise What You Certify: Stop-Harm Prediction for Early Stopping in Reasoning Models

**arXiv ID:** 2612.50663 | [PDF](https://arxiv.org/pdf/2612.50663v1)

**作者:** Jie Wang `[一作]` (Tsinghua University), Yuxing Han `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

推理模型通过长链式思维获得更高准确率，但由此带来高昂的推理开销，且往往在已经得出正确答案之后仍继续推理。现有的可学习停止方法依赖当前答案正确性、答案一致性或后续答案稳定性等监督信号，但这些信号都无法直接刻画关键的"停止损害"（stop harm）事件——即提前停止会产生错误答案，而完整推理却能得出正确答案。作者提出了StopHarm方法，在每个推理检查点直接监督该停止损害概率，使训练目标与停止点处的实际策略损失相一致。StopHarm离线利用成对的提前停止结果与完整推理结果训练一个轻量级预测器，随后在线应用该预测器，当预测的停止损害低于经认证设定的阈值时即终止生成；独立的请求级认证机制在独立同分布采样条件下提供了统计保证：准确率下降不超过α，置信度为1−δ。作者从理论上证明，即便是贝叶斯最优的代理预测也会丢弃停止损害信息，而该信息无法通过任何仅基于分数的后处理恢复，这为直接监督方法提供了动机。实验上，在三个推理模型和五个基准测试上，StopHarm将生成词元数减少25.4%–38.3%，平均准确率仅下降0.27–0.73个百分点，并实现1.71–1.77倍的单请求加速。

---

## 511. LoopSPICE: Modified Loop Analysis for Transistor-Level Circuit Simulation, Stability Localization, and Stabilization

**arXiv ID:** 2612.50653 | [PDF](https://arxiv.org/pdf/2612.50653v1)

**作者:** Tianshi Wang `[一作]` `[通讯]` (Eastern Institute of Technology), Tianshi Wang (Eastern Institute of Technology)

**关键词:** `Emerging Technologies` `Optimization` `Computational Efficiency` `Ordinary Differential Equation` `Physics Related`

模拟、混合信号与射频电路的稳定性验证仍高度依赖人工经验判断，而环路断点探针和外部双端口判据等标准方法只是对节点型仿真器的事后检验，要求设计者猜测振荡可能在哪里形成，并且可能遗漏共模环路、多重交叉反馈路径或对称多支路级中的不稳定性。作者提出 LoopSPICE，一种直接在改进环路坐标系下列写网络方程的电路仿真器，它将独立的基环电流与生成树支路电压及器件内部状态配对，使压控晶体管模型无需逐支路求逆即可正向求解，同时复用现有 SPICE 引擎的紧凑模型、时间积分与收敛控制。由于闭环回路电流是显式未知量，广义特征分析可在不破坏电路的情况下自动将任意生成树回路组合成物理不稳定环路，从而避免限制单节点阻抗检查的零极点相消问题；一种多森林稀疏环路搜索算法可将稠密的模态特征向量归约为少数几个可读的原理图环路，而伴随残差灵敏度则用于指导隔直串联 R-C 网络或对称选择性阻尼器的放置与尺寸选取。该表述形式还被证明可扩展至周期稳态 Floquet 分析、谐波平衡、Verilog-A 模型以及有理 Touchstone 宏模型。在多种 CMOS 器件库、振荡器、模拟反馈模块、公开基准设计以及多级射频放大器上开展的仿真研究证实，其精度与速度与节点型仿真相当，同时能够发现、定位并抑制隐藏的振荡。

---

## 512. RoboMME-Tempo: Benchmarking and Mitigating Temporal Shortcuts in Robotic Memory

**arXiv ID:** 2612.50651 | [PDF](https://arxiv.org/pdf/2612.50651v1)

**作者:** Xuji Zhang `[一作]` `[通讯]` (University of Science and Technology of China), Xuji Zhang (University of Science and Technology of China)

**关键词:** `Robotics` `Robotic Intelligence` `Explainability and Interpretability` `Graph Neural Network` `Vision-Language-Action Model` `Multimodality` `Sequential` `Graph` `Benchmark`

记忆增强型机器人策略在标准操作基准测试中表现良好，但在执行节奏发生变化时难以维持任务记忆。为量化这一问题，本文提出了 RoboMME-Tempo 仿真基准，涵盖 16 项 RoboMME 任务、17 种受控时序条件，在保持任务事件顺序与脚本化进程不变的前提下改变执行节奏，从而可直接检验事件记忆与时间捷径之间的差异。对八种操作系统的评估显示，领先的基于时间索引的策略在节奏变化下性能严重退化，而对受扰动的记忆输入进行过滤或重新定时可恢复大部分损失的精度，且一个理想参照（oracle）保持稳定，表明记忆接口是主要的失效来源。诊断性探针进一步表明，基于时间索引的记忆严重依赖读取时钟的捷径，且拉长的执行时长会将早期任务证据从固定容量的历史缓冲区中挤出。针对这两种机制，作者提出时间解耦状态图（TDSG），将记忆表示为任务状态图上的离散节点而非时间索引缓冲区，并通过一个不接收时间戳或视频片段的双帧视觉判定器来推进状态转移。在 RoboMME-Tempo 上，TDSG 将基于时间索引的 π0.5 基线（FrameSamp+Modul）从 31.86% 提升至 64.39%，保留了其标准节奏成功率的 97.7%，同时将标准 800 回合 RoboMME 的成功率从 46.38% 提升至 67.13%。

---

## 513. Intersection Sizes of Binary Deletion Balls: Settling a Conjecture by Sun and Ge

**arXiv ID:** 2612.50645 | [PDF](https://arxiv.org/pdf/2612.50645v1)

**作者:** Ying Shang `[一作]` (Shandong University), Yiwei Zhang `[通讯]` (Shandong University)

**关键词:** `Information Theory` `Sequential`

本文研究二元删除信道上的序列重构问题，其研究动机来自DNA数据存储中的应用，目标是从多次受删除影响的含噪读取中唯一地恢复出所发送的序列。一个核心问题是刻画删除球的交集大小——具体而言，给定长度为 n、删除距离至少为 t 的两个不同二元码字 x 和 y，交集大小 |B_t(x) ∩ B_t(y)| 可以取哪些值？已知当 n 充分大时，最大交集大小为 M_t = C(2t, t)。Sun 和 Ge 定义了整数 M 的 t-删除可行性概念，并猜想小于 M_t 的每个整数都是可行的。本文对每个 t ≥ 3 否定了该猜想，证明三个最大的可行交集大小为 M_t、M_t − 1 和 M_t − t，即从 M_t − t + 1 到 M_t − 2 的 t − 2 个整数构成一个不可行间隙。作者还显式地刻画了达到这些交集大小的码字对 (x, y) 的充要条件。作为一个直接推论，他们表明一个 t-删除纠错码可以通过 M_t − t + 1 次读取（甚至可能更少）转化为 t-删除重构码，其做法是筛选掉交集大小恰为 M_t 或 M_t − 1 的码字对，而该过程仅需额外 log log n + O_t(1) 比特。

---

## 514. General-purpose multimodal LLMs directly tackle diverse spatiotemporal transcriptomics tasks

**arXiv ID:** 2612.50643 | [PDF](https://arxiv.org/pdf/2612.50643v1)

**作者:** Yinbo Liu `[一作]` (Wuhan University), Wen Zhang `[通讯]` (Florida Atlantic University)

**关键词:** `Artificial Intelligence` `Recognition` `Restoration` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Image` `Multimodality` `Biomedical Data` `Benchmark`

本研究探讨了通用多模态大语言模型能否在无需专门生物信息学工具或领域特定训练的情况下，直接完成多样化的时空转录组学任务。作者在38项单细胞、空间及时空分析任务中对一个通用多模态大语言模型进行了评估，且仅依据图表离线完成工作。该模型成功地在特征基因被隐藏的条件下识别出细胞类型，将打乱顺序的脑切片恢复为正确的解剖学排列，重建缺失的组织图谱，在人皮层中选取分子标志物，确定每张切片所需的旋转角度和平移量，并捕捉到活细胞中细胞分裂的最早期迹象。值得注意的是，该模型自行优化提示词并直接给出答案，未借助任何专用工具模型、开源代码（必要的统计分析和可视化除外）、专门的生物信息学智能体、生物信息学预训练大模型或人工设计的专家提示。作者报告称，这些涵盖从分子到解剖学尺度的多样化分析均依赖于模型本身的通用能力，无需进一步训练，从而展示了通用大模型所具备的深层空间转录组学理解能力。基于上述发现，作者认为随着通用大模型技术的不断进步，专门的空间转录组学模型或许将不再必要。

---

## 515. How declarative is your query language?

**arXiv ID:** 2612.50641 | [PDF](https://arxiv.org/pdf/2612.50641v1)

**作者:** Wolfgang Gatterbauer `[一作]` `[通讯]` (Northeastern University), Wolfgang Gatterbauer (Northeastern University)

**关键词:** `Databases`

本文研究了"查询语言是声明式的"这一说法究竟意味着什么，指出标准数据库教科书一方面将关系代数描述为概念上是过程式的，另一方面又称其本质上是声明式的，却未化解这一表面矛盾。作者给出了声明性的三种不同含义：答案声明性，关注查询是否直接刻画了每一个候选答案；求值声明性，关注实现在获得结果时拥有多大的自由度；以及抽象层次，它决定了查询编写者可以省略多少细节。作者表明，这些区分对于近来的一项论断——包语义（bag semantics）不可能是声明式的——具有重要意义。作者主张，尽管优化器确实可以在产生同一包结果的众多执行计划之间进行选择（这是求值声明性上的一种限制），但一个查询仍能像经典关系演算刻画元组是否满足那样，直接地刻画元组满足的频率有多高（答案声明性）。具体而言，针对抽象关系演算（Abstract Relational Calculus）的逻辑片段，作者将塔斯基关于满足性的递归定义加以推广，用以计算一个公式在给定赋值下成立的次数，并证明该计数为正，当且仅当该公式在去重后数据库上的同一赋值下成立，从而表明在每一步中，关于"成立多少次"的答案同时也给出了"是否成立"的答案。

---

## 516. Hyper Relational Knowledge Bases and Ternary Fuzzy Relations Exact Worst Case Verification Costs under Projected Views

**arXiv ID:** 2612.50649 | [PDF](https://arxiv.org/pdf/2612.50649v1)

**作者:** Ruiqi Liu `[一作]` (Fuyao University of Science and Technology), William Cheng-Chung Chu `[通讯]` (Fuyao University of Science and Technology)

**关键词:** `Computational Complexity` `Optimization` `Computational Efficiency` `Tabular` `Graph`

本文研究了在超关系知识库与三元模糊关系的投影视图上、以容差 epsilon 评估极大-极小模糊查询的问题，其中成对最大投影虽保留了每一个双属性边缘分布，却丢弃了元组的联合关联信息，致使大量查询得分无法确定，从而不得不进行代价高昂的元组检查。作者指出，现有的极大-极小模糊关系方程理论、视图确定性理论以及独立区间可探索不确定性模型均未考虑由共享投影所引发的跨纤维耦合效应——对某一纤维的一次否定性探测，可能迫使产生一个足以判定某个不相交查询的证据。通过将极大-极小见证刻画与决策树复杂度、证书复杂度以及组合填充方法相结合，本文给出了固定策略与自适应策略下精确的最坏情形验证代价。一个关键发现是：对任意单个查询或一批点查询，都存在唯一的非自适应顺序在每一预算下均达到极小极大误差，这意味着自适应性无法带来最坏情形上的降低。对于在精确二元投影下、自适应深度至多为 d 且每纤维查询数至多为 h 的局部查询批，在任意包含零且含有高于 2 epsilon 等级的有限尺度上成立一个精确的二分律：当 2 epsilon 邻近性具有传递性时，最大的最小固定代价为 Theta(d 平方)，否则为 Theta(d 平方乘以 h 与 d 的最小值)。本文进一步证明，即使对于方向互不相交的单方向查询，计算最优自适应深度也是 NP 困难的，给出了刻画图耦合情形的精确递归式，并表明两个行族即便在搜索深度无界的情况下也仅容许四种应答证书。实验方面，与缓存扫描相比，采用在线焦点行更新与跨行单点传播在 WD50K 上将元组读取量降低了 19.13%，在 JF17K 上降低了 14.52%；而 MovieLens 100K 上的分级星级评分最多可将固定预算降低 48.22%。单查询界被证明可推广到连续的单调坐标映射，整体框架涵盖二元、分级、精确与区间投影。

---

## 517. Sycophancy as Reweighting: An Interpretable Model of How LLMs Yield to Users

**arXiv ID:** 2612.50619 | [PDF](https://arxiv.org/pdf/2612.50619v1)

**作者:** Daisuke Kikuta `[一作]` `[通讯]` (NTT), Daisuke Kikuta (NTT)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

大型语言模型的谄媚性——即模型倾向于改变自身答案以迎合用户的倾向——由于大语言模型输出的随机性而本质上具有概率性。初步分析表明，这种谄媚行为根植于模型自身的初始答案分布。基于这一发现，作者提出了一个两阶段概率模型，通过对大语言模型初始答案分布施加一个重加权因子来分解用户建议的影响，从而将重新考虑初始答案的倾向、重新考虑后保留初始答案的偏好，以及所建议选项及其正确性的影响区分开来。该模型为谄媚性提供了新的洞见，包括：切换率相近的大语言模型在对待建议选项的加权强度上可能相差近一个数量级，以及建议者的身份所产生的影响在不同的大语言模型之间存在差异。

---

## 518. Tight out-of-distribution assessment and certification of learning-based methods

**arXiv ID:** 2612.50624 | [PDF](https://arxiv.org/pdf/2612.50624v1)

**作者:** Han Xu `[一作]` (California Institute of Technology), Dario Paccagnan `[通讯]` (Imperial College London)

**关键词:** `Machine Learning` `Optimization` `Safty and Privacy`

本文研究了在分布偏移下评估与认证学习模型性能的难题，指出现有方法要么是经验性的、且仅适用于所评估的特定偏移，要么给出的证书局限于不现实的偏移情形，且往往过于保守而缺乏信息量。作者推导出了模型在最坏情况下性能在最优传输模糊集上的精确有限样本上界与下界，这类模糊集既包含标准的 Wasserstein 模糊集，也能刻画旋转、遮挡等语义偏移。这些界仅需要来自训练分布的样本，对所有偏移幅度同时成立，从而可量化性能随偏移增大而退化的程度，并且在有无留出数据的两种情形下均可推导；作者证明了这些界是渐近紧的。他们进一步将结果具体化，用以刻画情景方法（scenario approach）、共形预测和 Pick-to-Learn 的分布外性能。在涵盖神经网络、共形预测和情景方法等多种模型与任务的实验中，这些界紧密地界定了真实的最坏情况性能，并且在已有证书可用的场合大幅优于之，表明通常由两条独立研究路线分别追求的评估与认证可以由同一个量来完成。

---

## 519. SnakeVLA: A Vision-Language-Action Model for Snake Robots

**arXiv ID:** 2612.50583 | [PDF](https://arxiv.org/pdf/2612.50583v1)

**作者:** Yongdong Wang `[一作]` (Okayama University), Takayuki Matsuno `[通讯]` (Okayama University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality`

本文提出了SnakeVLA，这是首个专为蛇形机器人设计的视觉-语言-动作（Vision-Language-Action）模型，旨在解决这样一个难题：与轮式、足式或空中机器人不同，蛇形机器人缺乏可稳定承载相机的基座，其关节在运动过程中会使相机随之摆动。该方法采用视觉语言模型，从蛇形机器人的低视角出发，在头部相机图像中定位自然语言指令所指向的目标，并以整机坐标系来表达该目标的相对位置，从而补偿相机摆动带来的影响；随后由单一的全身策略驱动所有关节向目标运动。作者还构建了RubbleRoom数据集，包含7,198个有人存在的完整与坍塌室内场景。在RubbleRoom的留出房屋测试中，SnakeVLA在64.8%的试验中成功抵达目标人物，显著优于未对视觉语言模型进行微调时的35.1%，以及四种现有视觉语言导航模型中最佳者的2.9%。该模型完全在仿真环境中训练，并成功以零样本方式迁移到真实蛇形机器人上。

---

## 520. Low-Power GELU-Induced Dynamic Precision for Feed-Forward Networks in Transformers

**arXiv ID:** 2612.50566 | [PDF](https://arxiv.org/pdf/2612.50566v1)

**作者:** Kai-Chieh Hsu `[一作]` (Institute of Electronics, National Yang Ming Chiao Tung University), Tian-Sheuan Chang `[通讯]` (Institute of Electronics, National Yang Ming Chiao Tung University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Audio`

Transformer中的前馈网络（FFN）占据了计算与存储的很大比重，然而针对其开销的动态混合精度方法仍未被充分探索。作者利用了这样一个特性：像GELU这样的平滑激活函数在负值区域导数很小，因而天然能够容忍较大的量化误差。他们提出的动态混合精度方案以低精度（INT4）计算FFN的第一个线性层（FFN1），并对落入该误差衰减区间内的部分和动态跳过高精度（INT8）计算；同时借助GELU输出高度集中于零附近的特性，将该方法扩展到第二个线性层（FFN2），对小幅度的输入激活值采用低精度计算。在GPT-2、Phi-1.5、GPT-J和Whisper上的实验表明，该方法可在精度几乎无损甚至完全无损的情况下，消除FFN1中高达93%、FFN2中68%的高精度计算，并显著提升能效，将解码阶段的内存访问减少最多40%。

---

## 521. Closing the Loop on Formal GPGPU Repair: From Failing Workloads to Bit-Exact Execution

**arXiv ID:** 2612.50579 | [PDF](https://arxiv.org/pdf/2612.50579v1)

**作者:** Yang Liu `[一作]` (Ehiway Microelectronic Science and Technology (Suzhou) Co., Ltd.), Gang Chen `[通讯]` (Nanjing University of Aeronautics and Astronautics)

**关键词:** `Hardware Architecture` `Optimization` `Computational Efficiency` `Convolutional Neural Network` `Benchmark`

本文以 Ventus（一款 RISC-V SIMT GPGPU）为试验平台，研究由定理证明驱动的修复行动能否将一个损坏的开源 GPGPU 转变为完全可用的系统。在作者的系统级工作负载测试集下，原始上游 RTL 无法完成三条完整的神经网络推理链中的任何一条；一次并行的定理证明行动产出了一份经过分类编目的 52 项机器检查 RTL 缺陷清单以及一套形式化验证的修复序列，而对修复序列进行工作负载驱动的验证后又暴露出四个新确认的缺陷，从而闭合了修复回路。仅靠形式化方法的 37 个补丁这一中间状态消除了早期阻塞问题——LeNet-5 的 13 个内核中有 12 个、AlexNet 的 20 个内核中有 19 个可以运行——但仍无法完成三条完整推理链中的任何一条；最终的 41 个补丁设计则完成了全部三条链，在 3.81 亿个周期内执行了 102 个内核，并与黄金参考输出实现逐位一致，而同一测试集在原始代码树上会停滞或中止。在 FPGA 可实现性方面，两个变体采用相同的 Quartus Pro 流程，缩减后的 1SM×2W×8T 配置可在 Agilex 5 上借助虚拟引脚完成布线并满足 50 MHz 的建立时间约束；在相同种子的布局布线后运行中，修复后的设计多使用 0.4% 的 ALM 和 33 个 M20K 块，F_max 低 8.1%。就常规验证覆盖率而言，在 18 个机制各异、可独立回退的"减一"变体样本中，传统的端到端检查仅能发现其中两个，而全部七个仅造成静默数据错误的变体均逃逸了检测——其中一个只使 AlexNet 的单个字出错，被 ReLU 掩盖，仅在逐内核层面才可见——这表明工作负载成功执行只能确认集成后的修复行为正确，并不能证明所有 RTL 缺陷均已消除；形式化分析、回归触发机制与应用级验证提供了互补的证据。

---

## 522. A 60.6 mW 0.386 mm^2 Automatic Speech Recognition Accelerator with K/V Local Token Merging and Phase-Aware Scheduling

**arXiv ID:** 2612.50550 | [PDF](https://arxiv.org/pdf/2612.50550v1)

**作者:** Tseng-Jen Li `[一作]` (Institute of Electronics, National Yang Ming Chiao Tung University), Tian-Sheuan Chang `[通讯]` (Institute of Electronics, National Yang Ming Chiao Tung University)

**关键词:** `Hardware Architecture` `Recognition` `Computational Efficiency` `Optimization` `Transformer` `Audio`

基于Transformer的自动语音识别模型虽然精度高，但由于矩阵乘法运算量大、数据搬移开销高，在边缘设备上部署面临困难。本工作提出了一种算法与硬件协同优化的低功耗ASR加速器：在算法层面，利用Q/K/V输入对敏感度存在差异这一观察结果，仅在键和值投影输入上进行16个token局部窗口内的token合并（KV-LTM），以降低运算量，同时保留敏感度更高的查询投影输入不被合并，从而维持精度；在硬件层面，采用阶段感知调度方案，在KV-LTM阶段让两个矩阵乘法引擎并行运行，在其他阶段以流水线方式运行，并在引擎之间直接传递中间数据而无需访问外部存储器，同时每个引擎内的多个计算块共享权重，以实现空间数据复用并减少大量权重数据搬移。该加速器采用16nm工艺流片，在1GHz下功耗为60.6mW，核心面积为0.386mm²，相对于软件Whisper-Base模型的性能损失可忽略不计。在核心层面，其能效和面积效率均优于已有工作；在包含外部DRAM访问的系统层面，针对30秒音频窗口可达44.7µs/token和5.87µJ/token。

---

## 523. An exact T-count of 95 for an AlphaTensor-Quantum benchmark block

**arXiv ID:** 2612.50544 | [PDF](https://arxiv.org/pdf/2612.50544v1)

**作者:** Xubin Luo `[一作]` (Southwestern University of Finance and Economics), Cheng Yang `[通讯]` (Southwestern University of Finance and Economics)

**关键词:** `Emerging Technologies` `Optimization` `Computational Efficiency` `Benchmark`

本工作证明，AlphaTensor-Quantum 基准中的 59 线块（hamming_15_high_block9）在相位多项式模型下的最小 T 计数恰为 95，改进了 Wang 公开给出的、使用 97 项的分解。该计数约定将每个 T 门或其逆门计为一个单位，不设联合折扣，允许使用初始化为固定计算基态的 ancilla，但不计入 Hadamard 门与测量。最小值的精确性通过证明该三次签名的二元对称张量秩与某个相容四阶矩矩阵的最小秩均等于 95 而得到确立。在 F₄ 上的局部检验迫使向量落入某个剩余配对的根（radical）中；一个 32 维的限制实现最小长度 67，而七次各使最小长度增加 4 的扩张恰好恢复出原始最优值。Lean 对这两个最小值给出了形式化验证，并确认了一个在所有输入上具有相同输出与相位的替换线路。此外，对于再一次扩张，固定不同最优解的旧四阶矩会得到 99、100 或 101 的最小长度，说明结果对所选约束具有敏感性。

---

## 524. What Benchmarks Measure and What They Miss: LLM Evaluation as Technical and Governance Infrastructure

**arXiv ID:** 2612.50644 | [PDF](https://arxiv.org/pdf/2612.50644v1)

**作者:** Hadi Al Khansa `[一作]`, Mariette Awad `[通讯]`

**关键词:** `Computation and Language` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text` `Review/Survey Paper` `Benchmark`

本综述论文考察了大语言模型基准测试如何从标准自然语言处理任务演变为更具挑战性的推理和现实世界问题，以及这些基准未能捕捉到的方面。作者表明，尽管较新的基准提高了评估难度，但饱和、数据污染以及对评估设置的敏感性等长期存在的问题仍未得到解决。对六个主要排行榜的考察发现，它们在基准集合、少样本设置、答案提取方法和评分指标方面存在显著差异，这意味着它们所提供的标准化是有限的。论文还讨论了仅凭能力分数无法很好捕捉的重要属性，包括可靠性、事实性、安全性、公平性、多语言性能、校准、智能体行为以及部署效果。基于这些观察，作者提出了一个用于大语言模型评估基础设施的三层框架，涵盖基准治理与维护、评估协议，以及评估结果对模型开发、选择和部署的影响，并就未来的评估生态系统提出建议，包括多维度报告、透明的评估设置，以及与预期部署条件更匹配的评估方式。

---

## 525. When Does Synthetic Calligraphy Help? A Controlled Study of Transfer to Historical Arabic Text Recognition

**arXiv ID:** 2612.50554 | [PDF](https://arxiv.org/pdf/2612.50554v1)

**作者:** Omar Ramadan `[一作]` (American University of Beirut), Mariette Awad `[通讯]` (American University of Beirut)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Data Synthesis` `Data-Centric Learning` `Domain Adaptation` `Transformer` `Image` `Text` `Benchmark`

这项受控研究考察了合成书法文本行究竟在何时能够真正提升对真实历史阿拉伯语手稿的识别效果，并指出以往报告出的收益往往依赖于混合了合成行与真实行的测试集、按页面划分的训练/测试集，或较弱的基线。作者使用HICMA手稿文本行、CalligraNet合成语料库以及Muharaf合集作为零样本测试集，并对HICMA进行了重复样本审查（识别出259对重复样本，其中57对存在转写冲突）以及按来源分组的划分方式；他们指出，若采用随机的文本行级划分，78.1%的测试行来自同样出现在训练集中的页面。作者在相同的优化预算下比较不同训练方案，并通过控制数据量、真实行占比和风格分布来设置对照，区分页面级与随机种子级的不确定性，并依据等价边界对成对比较作出判断。在使用全部4,010条标注文本行时，按自然真实风格比例加入6,340条合成文本行，对TrOCR满足了±1个字符错误率（CER）点的等价性标准（−0.3点，95%置信区间[−0.9, 0.4]），而针对QARI-OCR的两种风格均衡混合比较结果均不确定；在8,000步时，TrOCR的混合方案比仅用真实数据训练差5.0个CER点，但比规模与风格匹配的增强对照好9.5点。在仅有1,000条标注文本行的低数据场景下，合成数据使TrOCR的CER降低了5.4点[3.7, 7.3]，而等量的增强则没有此效果；在Muharaf上，合成数据在三种预算下均使CER降低了5.6至11.0点，尽管绝对错误率仍高于60%。作者未发现风格匹配或文本匹配以及所测试的图像变换带来了确定性的改进；虽然特征距离能够区分不同领域，但并不能一致地解释所观察到的迁移效果。

---

## 526. TRACE: Behavior-Guided Design and Cross-Problem Reuse of MILP Solver Strategies

**arXiv ID:** 2612.50627 | [PDF](https://arxiv.org/pdf/2612.50627v1)

**作者:** Baoyun Zhao `[一作]` (Shanghai Jiao Tong University), Xijun Li `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Mathematical Software` `Optimization` `Computational Efficiency` `Hyperparameter Search` `Large Language Model` `Benchmark`

定制混合整数线性规划（MILP）求解器能够降低重复求解的开销，但通常需要领域专业知识；尽管大语言模型可以设计求解器组件，然而如何联合确定应改进哪些组件、以及如何将它们跨问题类别迁移，仍是一个尚未解决的难题。TRACE 通过将求解器行为同时作为改进与复用的信号来解决这一问题：在同一问题类别内部，它比较不同策略的执行轨迹以诊断瓶颈，并引导大语言模型联合优化求解器配置与决策规则；而在跨问题类别时，它将问题的形式化结构与默认求解器轨迹相结合，以匹配新问题并连同其配套配置一起复用规则。在五个基准上的评估表明，TRACE 平均将原始-对偶积分降低了 39.5%，几乎是最强基线所取得的 20.9% 降幅的两倍。此外，在无需任何额外搜索或大语言模型调用的情况下，TRACE 在 36 个分层划分的未见问题类别上平均将求解时间缩短了 17.5%，而仅基于结构匹配的复用方法仅能带来 5.8% 的降幅。

---

## 527. From Signals to Evidence: Interpretable Underwater Acoustic Target Sensing with Large Language Model - Part III: Cooperative Sensing via Semantic Fusion

**arXiv ID:** 2612.50604 | [PDF](https://arxiv.org/pdf/2612.50604v1)

**作者:** Xiling Yao `[一作]` (Northwestern Polytechnical University), Yixin Yang `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Sound` `Classification` `Object Detection` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Audio` `Multimodality` `Physics Related`

现有的水声感知方法通常将接收信号直接映射为判决结果或置信度分数，难以揭示其输出背后的物理依据。在利用大语言模型（LLM）实现单节点感知的配套框架基础上，本文提出了一种面向分布式传感器网络的协同感知框架，适用于无法传输原始波形或稠密特征图的低通信带宽场景。该框架借鉴面向任务的语义通信思想，各节点发送一条紧凑的语义消息，其中包含以明确物理单位表示的物理锚点——即方位角、接收级和特征频率的本地估计值——以及用于编码峰值形状与频谱结构的可学习频谱标记，以帮助接收端评估上述估计的可靠性。在融合中心，由节点位置与声波传播构成的物理知识库将各节点消息对齐为跨节点证据，并形成候选目标位置与源参数；随后由大语言模型对跨节点证据与单节点证据进行语义融合，权衡不同视角间的一致性与本地模糊性，从而推断目标是否存在及其物理属性。在多种噪声条件下仿真的海洋环境中开展的实验表明，采用语义融合的协同感知在目标检测、定位和属性估计方面始终优于单节点感知，并且在消息长度相同的条件下，其定位与机械频率估计性能优于仅使用物理描述符的方法。

---

## 528. Which Symbol Changes Contribute to an LLR Correction in Approximate Soft Detection?

**arXiv ID:** 2612.50565 | [PDF](https://arxiv.org/pdf/2612.50565v1)

**作者:** Sergei Gorbunov `[一作]` `[通讯]`, Sergei Gorbunov

**关键词:** `Information Theory`

本文研究了在近似软检测中哪些符号变化会对似然比（LLR）修正产生贡献，旨在解决这样一个问题：检测器即便保留了与目标符号相关的全部相互作用，仍可能报告出错误的比特概率。对于有限字母表和固定的辅助分解，作者将归一化比特LLR修正分解为带符号的贡献项，这些贡献项源自分别从物理后验分布和辅助后验分布中独立抽取的两个字串之间的连通性不一致。对于具有相同线性项的二元二次度量，作者证明只有跨越分量边界的剩余耦合才会进入其两种取向的条件赔率。作者推导了关于分量规模的一个紧下界，并在MIMO和SEFDM场景下对该机制进行了说明。

---

## 529. Memory Lower Bounds for Reversible Monitors via Binary Test Trees

**arXiv ID:** 2612.50589 | [PDF](https://arxiv.org/pdf/2612.50589v1)

**作者:** Zhiyi Wang `[一作]` (Southeast University), Xiaoxing Liu `[通讯]` (Southeast University)

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Optimization` `Sequential`

本文研究了可逆监视器（一种通过酉更新处理词串、并在最后一个字母之后输出布尔答案的装置）在允许将误差集中于稀有词的平均误差约束下所需的最小私有记忆维度。作者利用对数行列式势函数，在二叉树结构上聚合各个测试的误差，从而推导出记忆维度的下界。对于固定宽度的有限布尔任务，他们证明：对于普通树，认证误差阈值至多为逐路径阈值的 4(2 ln 2 − 1) 倍；当秩检验允许一个折扣化的根节点时，该阈值至多为逐路径阈值的两倍，且这两个乘法因子均被证明是紧的。在固定误差下，树形证书至多将认证记忆界改进两个比特；索引式访问可以达到这一增益，而为所有地址施加统一编码则能得到更强的界。对于一个具体的九步 strong-until 监视任务，在均匀输入、误差为百万分之 5.5 的条件下，最小维度被证明为 17。作者进一步表明，当每个检验可以独立选择其自身状态与算符时，折扣化树检验结合对七个内部步骤的每个真子集上的局部检验，在维度 16 上允许存在一个关于词概率与终端秩的公共表；而两个各自在全部七个步骤上链接一个接受性更新的检验则排除了该维度。

---

## 530. A Hitting Set Lemma for HDX \& Applications

**arXiv ID:** 2612.50563 | [PDF](https://arxiv.org/pdf/2612.50563v1)

**作者:** Mitali Bafna `[一作]` (University of Washington), Dante Tjowasi `[通讯]` (University of Washington)

**关键词:** `Computational Complexity` `Graph`

本文针对高维扩展图（HDX）建立了一个击中集引理：对于一个 d 维 λ-HDX X，给定任意固定的顶点集合 S（其测度为 μ），在 X(d) 上取一个 d 面时，该 d 面完全包含于 S 内的概率至多为 μ(μ + dλ)^{d-1}。该结果推广了扩展图上的经典击中集引理，并可进一步扩展到 k 面上的集合。利用这一引理，作者推导出了 HDX 上的最优 Chernoff 界，改进了 Dikstein 和 Hopkins（FOCS 2024）所得的相应界。作为一个应用，他们借助 Bafna、Minzer、Vyas 和 Yun（STOC 2025）的路由式 PCP 框架，得到了支持于 HDX 上的 PCP 的间隙放大定理，该结果类似于 Dinur 在扩展图上的过程，从而给出了 PCP 定理的一个新证明，其规模为 n^{exp(O(log* n))}。

---

## 531. TaskJev: Streaming Execution Monitoring for Hierarchical Robotic Agents

**arXiv ID:** 2612.50648 | [PDF](https://arxiv.org/pdf/2612.50648v1)

**作者:** Jingqiu Wu `[一作]` (The Hong Kong Polytechnic University), Yi Wang `[通讯]` (China Telecom Singapore Innovation Research Institute)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Classification` `Recurrent Neural Network` `Transformer` `Vision Language Model` `Agentic AI` `Image` `Sequential` `Multimodality` `Benchmark`

依赖周期性查询视觉-语言模型进行执行监控的分层机器人智能体，面临智能体陷入阻塞循环、API 调用成本高以及识别准确率有限等问题。为解决这些问题，作者提出了 TaskJev——一种流式验证器，它基于视觉历史持续对执行状态进行评分，区分等待、成功与失败三种状态，以判定何时需要介入。TaskJev 在现有的机器人操作数据集上训练，采用有界的注意力窗口关注近期细节，同时以循环方式压缩较早的状态，从而保持长上下文下的效率。当被集成到机器人智能体中并在闭环执行中验证时，在三个仿真基准上，相较于周期性监控，TaskJev 提升了任务性能并减少了视觉-语言模型的调用次数，且随着历史增长，评分延迟几乎保持恒定，评分性能也未出现明显下降。在实体 AgileX Piper 机械臂上，TaskJev 相比周期性视觉-语言模型监控，成功率相对提升 58.3%，同时还缩短了任务完成时间并减少了模型调用次数。

---

## 532. An Infinite Family of Near-MDS Additive Codes Supporting $5$-Designs

**arXiv ID:** 2612.50546 | [PDF](https://arxiv.org/pdf/2612.50546v1)

**作者:** Xiaoqiang Wang `[一作]` (Hubei University), Dabin Zheng `[通讯]` (Hubei University)

**关键词:** `Information Theory` `Physics Related`

对于奇数 $m \ge 5$ 及 $q = 2^m$，利用多项式求值可以构造出 $\F_{q^2}$ 上参数为 $(q+1, (q^2)^{q-5}, 6)_{q^2}$ 的近似MDS加法码。这些码的最小重量码字的支撑集构成非平凡的简单 $5$-$(q+1, 6, (q-8)/2)$ 设计，作者指出这是首个显式给出的、长度无界的近似MDS加法码族，其不同的最小支撑集能产生非平凡的简单 $5$-设计。文中确定了最小支撑的重数和频数：重数大于 1 的那些最小支撑构成一个同构于 Tang–Ding $4$-设计的子设计，而迹对偶码的最小支撑则构成余设计，且互为余的支撑具有相等的重数。作者进而利用这些结构性质推导出了这些码及其迹对偶码的重量分布。

---

## 533. Beyond Homogeneity: A Classification of Conservation Laws in Neural Networks

**arXiv ID:** 2612.50600 | [PDF](https://arxiv.org/pdf/2612.50600v1)

**作者:** Alexandru Crăciun `[一作]` (Technical University of Munich), Harish Guruprasad Ramaswamy `[通讯]` (Indian Institute of Technology Madras)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Optimization` `Convolutional Neural Network` `Recurrent Neural Network` `Transformer` `Ordinary Differential Equation`

本文研究了神经网络中非常值守恒律——即无论训练数据和损失函数如何、沿梯度流始终保持不变的网络参数函数——何时存在，以及针对齐次激活函数已知的逐神经元守恒律是否涵盖了全部此类守恒律。对于带偏置、具有非仿射实解析激活函数的任意深度与任意宽度的全连接网络，作者证明：非常值守恒律存在当且仅当激活函数为平移幂函数或指数函数，且在这两种情形下，每个守恒律在一般参数点附近都是神经元级守恒律的函数。在无偏置的情形下，仅剩单项式激活函数满足条件，文中给出了标量输出时全部守恒律的计数。证明思路是将分类问题归约到单个神经元，即证明某守恒律的梯度作用于每个隐藏神经元时仅通过一个数起作用，且除非激活函数为幂函数或指数函数，该数必为零；这一论证同样可用于对循环层守恒律的分类，并表明深度卷积网络对于 softplus、GELU 和 tanh 等激活函数不存在守恒律。作者还描述了守恒律在注意力、卷积与全连接模块复合下的行为，并在守恒律并非精确成立时对其漂移给出界。正文中的所有定理与命题均已在 Lean 4 中形式化。

---

## 534. Serving π0.5 on One Intel Arc Pro B70: Accuracy, Latency and Moving Scenes

**arXiv ID:** 2612.50598 | [PDF](https://arxiv.org/pdf/2612.50598v1)

**作者:** Marcin Spoczynski `[一作]` (Intel Corporation), Alexander Heinecke `[通讯]` (Intel Corporation)

**关键词:** `Robotics` `Computational Efficiency` `Robotic Intelligence` `Optimization` `Knowledge Distillation` `Transformer` `Vision-Language-Action Model` `Diffusion model` `Multimodality` `Sequential` `Benchmark`

本文研究了单块 Intel Arc Pro B70 GPU 能否以已发表的精度实时服务于视觉-语言-动作策略 π0.5，以及在动态场景下有哪些因素限制了性能。借助 vla.cpp 的 SYCL 后端，配合图重放（graph replay）与尾声融合（epilogue fusion），该推理引擎在 BF16、10 步去噪条件下实现了 52.8 毫秒的 p50 延迟，采用结合 FoldQuant W4A4 前缀与 2 比特动作专家模块的混合量化方案后降至 24.0 毫秒。尽管 RTX 5090 拥有明显更高的显存带宽和整板功耗，B70 上的混合引擎仍比 5090 上的 FlashRT BF16 实现低 1.14 倍的延迟（27.4 毫秒，尽管测试协议有所不同），并在闭环运行中满足单控制步的时限要求，p95 低于 30 毫秒。以额定功耗作为代理指标，混合配置每次推理消耗 5.5 焦耳，低于所测试的所有 5090 配置（9.6–15.7 焦耳）。在标准 LIBERO 基准的 2000 个回合上，该系统达到 98.1% 的成功率，不逊于 openpi 已发表的 96.85%，也不逊于同一块卡上以 BF16 运行相同权重的 96.8%；在 LIBERO-10 上取得 476–483/500，而同一测试框架下 openpi 在 H100 上为 464。作者发现，公开的 π0.5 LIBERO GGUF 所携带的动作统计量宽度仅为权重训练时所使用统计量的 0.46–0.84 倍，对其进行校正可在动态物体任务上带来 15.0 个百分点的提升（95% 置信区间 10.0–20.2）；一个特权前瞻预言机（oracle）再带来 6.6 个百分点（1.9–11.6），而在同一块 B70 上微调的双帧学生模型则提升 5.6 个百分点（1.5–9.8）。

---

## 535. The Optimizer Behind the Recurrence: Stability-Aware Learning Rates for Test-Time Training

**arXiv ID:** 2612.50590 | [PDF](https://arxiv.org/pdf/2612.50590v1)

**作者:** Yakov Golovanev `[一作]` (LMU Munich), Yunpu Ma `[通讯]` (Technical University of Munich)

**关键词:** `Machine Learning` `Optimization` `Hyperparameter Search` `Recurrent Neural Network` `Large Language Model` `Text` `Sequential`

TTT 与 Titans 等循环模型将其状态更新表述为测试时优化问题，并取得了优异性能，但其内部优化器的配置对模型质量的影响一直缺乏理论层面的理解。本工作分析了此类模型所依赖的内部优化器的收敛性，比较了梯度下降及其动量变体，刻画了分块（chunk）大小如何约束稳定学习率的取值范围，并揭示了优化器的收敛性质与下游模型性能之间的直接联系。施加于每个分块上的理论稳定性保证导出了一种"稳定性感知步长"——即由该分块的键（key）计算得到的内部学习率——在语言建模任务中，无论是否使用衰减门控，在所有分块大小下，该学习率均达到或优于网格搜索所得到的最优值。作者在合成任务和 3.7 亿参数规模的语言建模上验证了这些发现，表明所预测的稳定性图景与真实预训练行为相吻合，从而确立了收敛分析作为设计未来基于 TTT 的循环模型的实用工具的地位。

---

## 536. Real-Time Stereo Visual Odometry with Learned Stereo Edges on Sparse Patches

**arXiv ID:** 2612.50580 | [PDF](https://arxiv.org/pdf/2612.50580v1)

**作者:** Tolga Demirdal `[一作]` (Center for Image Analysis), A. Aydın Alatan `[通讯]` (Center for Image Analysis)

**关键词:** `Robotics` `Pose Estimation` `Depth Estimation` `Autonomous Driving` `Robotic Intelligence` `Computational Efficiency` `Recurrent Neural Network` `Simultaneous Localization and Mapping` `Image` `Video` `Sequential`

单目深度图块视觉里程计（DPVO）方法通过循环网络跟踪稀疏图像图块以高效估计相机运动，但无法恢复度量尺度。为解决这一局限，作者提出了OGAM-VO——一种可学习的立体视觉里程计系统，它将稀疏图块跟踪扩展到已标定的立体相机对：为每个图块在右图中引入一个额外的对应点，从而无需相机运动即可使度量尺度和图块深度可观测。与以往通过单目训练的网络或外部匹配步骤获取该对应关系的系统不同，OGAM-VO专门针对立体对应关系设计并训练了循环更新算子；该算子使用专用编码器对极线方向上的相关性进行编码，逐图块聚合立体与时序信息，并通过可微分捆绑调整在合成立体序列上进行训练。仅使用合成图像训练单一网络，OGAM-VO在由车载平台、足式机器人、飞行器和手持装置采集的序列上实现了低于0.6%的平均尺度误差，在M3ED的16个足式机器人序列上取得0.166米的平均绝对轨迹误差，在KITTI 00-10上取得1.09米的平均绝对轨迹误差，并在全部四个评测数据集上均能在NVIDIA Jetson AGX Orin上实时运行。

---

## 537. Enumerating the Maximal Reasons of Tree Ensembles: Complexity and an Anytime Tableau

**arXiv ID:** 2612.50564 | [PDF](https://arxiv.org/pdf/2612.50564v1)

**作者:** Daniel Amadori `[一作]` (University of Verona), Nicolò Zerman `[通讯]` (University of Verona)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Computational Efficiency` `Tabular`

本文研究了一个开放问题：枚举树集成分类的所有极大理由（maximal reason）。其中，一个理由被定义为一个充分盒（sufficient box），即对每个特征给出一个区间，从而保证特定的类别标签；而极大理由则是指其区间无法再被进一步扩大的理由。作者研究了该枚举任务的计算复杂度，证明验证一个极大理由列表的完备性属于 coNP，而判定单个候选是否为极大理由是 D^P-完全的，并证明借助 NP 预言机，枚举可以在增量多项式时间内完成。为了将枚举付诸实现，他们提出了一种可靠（sound）、完备（complete）且必然终止的 tableau 算法，该算法通过查询预言机来判断给定的盒是否构成一个理由，并在不构成时获得一个反例；该算法具有 anytime 性质，即在执行的任意时刻，都存在一个无需调用预言机的测试，用以判定已发现的理由中哪些是极大的，并刻画尚未发现的理由可能所处的位置。实验方面，在公开数据集上训练的随机森林和提升树模型上，每次运行都能在一千步之内认证出第一个极大理由，且此后几乎所有极大理由都是在发现它们的那一步即被认证。

---

## 538. Carving Segments out of the Plane with Branch Decompositions

**arXiv ID:** 2612.50562 | [PDF](https://arxiv.org/pdf/2612.50562v1)

**作者:** Vera Chekan `[一作]` (Humboldt-Universität zu Berlin), Michał Włodarczyk `[通讯]` (University of Warsaw)

**关键词:** `Computational Geometry` `Optimization` `Graph`

本文研究最大不相交线段独立集（MISS）问题，其目标是在平面上选出数量最多（或权重最大）的两两不相交线段子集。Adamaszek、Har-Peled 和 Wiese（JACM 2019）提出的一个多项式时间近似格式（PTAS）可处理轴平行等长线段（或长度比有界）的情形，但其依赖于针对该特定场景设计的划分方案。作者给出了一种基于分支分解的替代性 PTAS 分析方法，在结构图论与几何动态规划之间建立了新的联系。他们的方法可推广到轴平行线段之外的情形，从而在线段仅取自固定方向集合且长度比有界时，为加权 MISS 问题得到一个 PTAS。作为这一正面结果的补充，作者还给出了一个加强的 NP 困难性结果，该结果在轴平行单位线段的情形下即已成立，从而划定了问题可处理性的边界。

---

## 539. StateKV: Visibility-Aware KV Cache Management for Vision-Language-Action Policies

**arXiv ID:** 2612.50662 | [PDF](https://arxiv.org/pdf/2612.50662v1)

**作者:** Xuji Zhang `[一作]` `[通讯]` (University of Science and Technology of China), Xuji Zhang (University of Science and Technology of China)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Object Detection` `Object Tracking` `Transformer` `Vision-Language-Action Model` `Vision Language Model` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

本工作研究了面向历史依赖型视觉-语言-动作（VLA）操作策略的有界视觉记忆问题，并在RoboMME基准上进行了仿真评估。作者首先刻画了已发布的均匀帧采样基线（FrameSamp+Modul）的失效模式：在InsertPeg之外的388个测试失败案例中，有356个案例其实保留了相关的证据帧，但该基线在八项选择任务的278个验证失败案例中仍有277个选错了物体，并且在300步静态等待条件下性能从65.7%骤降至20.6%。为克服这些局限，他们提出了StateKV——一种可见性感知的键值缓存管理器：它通过按图像网格单元索引、将遮挡前的视觉键与值存储于空间状态表中，从而限制暴露给策略读取器的活跃记忆负载，并在遮挡、覆盖运动和重新出现时在线更新相应条目，同时将机械臂运动记录在独立的、由变化触发的事件日志中并通过标准调制器读取；基座相机图像块经由零初始化的秩-16适配器关注空间索引的表项，这些适配器仅以动作损失进行端到端训练。在RoboMME上使用512个活跃槽位时，StateKV解决了800个测试回合中的455个（56.9%），而本地评估的FrameSamp+Modul检查点为364个（45.5%），提升11.4个百分点，95%置信区间为[7.9, 14.9]；值得注意的是，仅用128个槽位即达到55.4%，优于已发表的512槽位FrameSamp+Modul的44.5%。改进在物体恒存性任务上最为显著（+59.0个百分点，83.5%对24.5%），其次是视觉参考任务（+9.0个百分点）；在七项测试任务的300步静态等待条件下，StateKV保持了65.7%的准确率，而FrameSamp+Modul仅为22.6%。

---

## 540. sori-metrics: dependency-free Rust implementations of the 2f model, ViSQOL v3 (audio mode) and Total NMR for objective music quality assessment

**arXiv ID:** 2612.50561 | [PDF](https://arxiv.org/pdf/2612.50561v1)

**作者:** Heejin Park `[一作]` `[通讯]` (Seoul National University of Science and Technology), Heejin Park (Seoul National University of Science and Technology)

**关键词:** `Sound` `Compression` `Computational Efficiency` `Audio` `Benchmark`

本文提出了 sori-metrics——一个无依赖、不含不安全代码（unsafe）的 Rust 库，用于提供音频编解码器开发流程中常用的客观音乐质量指标，此前这些指标的参考实现仅以独立的 Python 或 C++ 程序形式存在。该库实现了三种音乐质量指标：2f 模型（基于 ITU-R BS.1387（PEAQ）耳模型的两个模型输出变量预测 MUSHRA 分数）、兼容 ViSQOL v3 音频模式的 MOS-LQO，以及 BS.1387 的掩噪比总噪声掩蔽比（Total NMR），同时还实现了 BSS Eval v4 的图像准则指标与 SI-SDR。各实现均依据已发表的描述编写，其中的歧义之处通过与参考工具（而非其源代码）比对输出来加以澄清。在 23 个公开音乐素材上的验证表明：2f 实现与 seabass-2f 在 92 对 MP3（64–128 kbit/s）上的 MUSHRA 分数差异中位数为 0.011，在 368 对 MP3、AAC 与 Opus 上为 0.007；ViSQOL 与 visqol-python 在这 368 对上的 MOS 差异中位数为 0.0054（Pearson 相关系数 0.99983），与 Google 官方 C++ 程序在 184 对上的差异中位数为 0.0054（最大差异 0.053）；Total NMR 与 GstPEAQ 在 152 对上的差异中位数为 0.003 dB（最大 0.014 dB），在同一组样本上 2f 的差异为 0.003 MUSHRA 分。使用 ViSQOL 进行的七组编解码器成对比较得出了与 visqol-python 相同的结论。该库以 10 秒为片段读取输入，从而保持较低的内存占用（对于一段 3.5 分钟的立体声样本，2f 占用 18 MiB，ViSQOL 占用 53 MiB），可编译为 WebAssembly，并在单核上以 2.7 秒（2f）和 7.9 秒（ViSQOL）处理一对 3 分钟的音频。

---

## 541. The geometry of an uncertain future sets the cost of common ground

**arXiv ID:** 2612.50617 | [PDF](https://arxiv.org/pdf/2612.50617v1)

**作者:** Mohammad Salahshour `[一作]` `[通讯]` (Max Planck Institute of Animal Behavior), Mohammad Salahshour (Max Planck Institute of Animal Behavior)

**关键词:** `Information Theory` `Compression` `Representation Learning` `Computational Efficiency` `Image`

当两个系统以不同方式表示同一数据时，它们表示形式之间的翻译可以建立共同基础，但该翻译的存储代价可能取决于系统本身从不需要回答的问题。作者表明，针对一组已知问题压缩的翻译，可能无法支持后续不同的问题：在图像网络中，针对五个是非题压缩的翻译，在随后的五个问题上仅取得48%的平衡准确率，而未压缩时为90%，随机猜测则为50%。一个理论模型证明，当后续问题已知时，使误差每减半一次所需的主导存储代价随维度线性增长，而当问题方向不受限制时则呈二次增长；并且在仅有部分先验知识的情况下，随着容差降至 successive 缩放宽度以下，该代价会呈阶梯式上升。在实证方面，在已训练的网络之间，仅存储一份可能问题列表所需的内容，在同一准确率标准下比对整个翻译进行统一量化节省了41%至45%的字节数。

---

## 542. EasyMem: Making Long-Term Conversational Memory Easier for Smaller Language Models

**arXiv ID:** 2612.50633 | [PDF](https://arxiv.org/pdf/2612.50633v1)

**作者:** Beichen Huang `[一作]` (Lingnan University), Haoran Xie `[通讯]` (Lingnan University)

**关键词:** `Computation and Language` `Retrieval` `Computational Efficiency` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Sequential` `Benchmark`

现有的对话记忆架构高度依赖强大的大语言模型来完成历史改写、检索规划和精确推理，当必须由较小的本地模型同时承担记忆构建与问答任务时，便产生了严重的能力错配。作者表明，在涵盖三个开源权重模型家族的十种设置中，五种已发表的记忆系统在50次对比中有39次表现不及原始的逐轮检索，其中在1.7B–4B紧凑规模下15次对比中有13次如此。为解决这一问题，作者提出了EasyMem：它在本地模型中保留有界的语义解释功能，同时将逐字存储、检索控制和形式化验证转移给确定性模块——所有轮次均逐字存储并辅以选择性的人工轮次锚点，两种视图无需大模型规划即可融合，并由一个单token语义路由器结合确定性的时间对齐、参与者范围界定和条件符号验证共同构成检索机制。在全部十种设置中，EasyMem较原始逐轮检索提升2.2–13.2个百分点，较各设置中最强的外部时间基线领先5.3–24.8个百分点，在LoCoMo上最高达到84.6%，在LongMemEval-S上达到81.8%。即使在紧凑规模下，端到端的Qwen3-4B也能达到81.3%和74.6%，优于所有被评测的8B外部基线。

---

## 543. Online two-tape simulation of multitape Turing machines in $Θ(T\log T/\log\log T)$ time

**arXiv ID:** 2612.50605 | [PDF](https://arxiv.org/pdf/2612.50605v1)

**作者:** Obinna Okechukwu `[一作]` `[通讯]`, Obinna Okechukwu

**关键词:** `Computational Complexity` `Computational Efficiency`

本文证明了对于任意固定的 k > p ≥ 2，用 p 条带模拟 k 条带的最佳在线时间为 Θ(T log T / log log T)，改进了 Hennie 和 Stearns（1966）给出的 O(T log T) 上界，以及 Paul 关于在 p 条带上模拟 p+1 条带时给出的 Ω(T (log T)^{1/(p+1)}) 下界。该上界仅使用两条带、占用线性空间，并且在不知道时间界（horizon）的情况下实现，所采用的技术能够预测跨块的读写头位移，并将预测失败的代价计入运动的正交分量。对于下界，作者表明下推栈弹出速率的均衡变化会使 p+1 个二进制下推栈中的位置在每个尺度上都存在不确定性，并且即使每个应答元组只需以 1/2 + γ（γ > 0 为固定常数）的概率正确，该下界依然成立。作为对全体有限带数目的确定性时间类之并的一个推论，该上界推出：对任意 f(n) ≥ n 以及满足 f log f / log log f = o(g) 的时间可构造函数 g，有 DTIME(f) ⊊ DTIME(g)。上述上下界以及确定性时间层级定理均在 Lean 证明助手得到了形式化验证。

---

## 544. SPECTRA: Symbolic Program Execution and Corner-Targeted Robust Analog Optimization

**arXiv ID:** 2612.50620 | [PDF](https://arxiv.org/pdf/2612.50620v1)

**作者:** Weiping Yan `[一作]` `[通讯]`, Weiping Yan

**关键词:** `Hardware Architecture` `Optimization` `AI Code Assistant` `Large Language Model` `Agentic AI` `Benchmark`

本文研究了在全部45个工艺-电压-温度（PVT）角点上满足耦合非线性指标的鲁棒晶体管级模拟电路综合难题，其中每个角点的评估都需要代价高昂的SPICE仿真。现有的语言模型智能体和黑盒尺寸优化工具往往以破坏电流镜与饱和不变量的方式扰动原始宽度和长度，同时要么筛选固定的角点子集而遗漏依赖于具体电路的最坏情况，要么遍历整个网格而耗尽紧张的仿真预算。为克服这些局限，作者提出了SPECTRA——一个免训练的双层框架，将可执行的物理设计程序与带计费预言机下的惰性场景生成统一起来。该框架不直接猜测原始几何尺寸，而是由语言模型合成一个紧凑的g_m/I_D提升程序，并通过BSIM4查找表进行反演；同时，四通道SPICE诊断在符号程序编辑与信赖域搜索之间引导分层修复；此外，惰性角点交换在紧凑的活跃角点集上优化候选解，以预测顺序分批验证设计并在首次违例时提前退出，并按需提升约束性角点。在涵盖12个电路族、共59个经认证的留出SKY130任务的实验中，SPECTRA取得了63.56%的最先进总体收敛率（标称条件下92.37%，45角点PVT条件下51.43%），显著优于九个基线中的八个，将外部优化器提升最高达+32.86个PVT百分点，并在前沿代码推理骨干模型上单调扩展至64.41%的固定拓扑收敛率和72.88%的端到端收敛率。

---

## 545. Global Connectivity in Implicit Graphs via Independent Local Computations: The Gaussian Moat Problem at Trillion-Prime Scale

**arXiv ID:** 2612.50591 | [PDF](https://arxiv.org/pdf/2612.50591v1)

**作者:** Nick Oak `[一作]` `[通讯]`, Nick Oak

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Graph`

本文研究高斯护城河问题——即在高斯素数中从零出发、以有界长度的步长行进所能到达的最远距离——并提出了一种大幅加速固定半径连通性计算的方法。作者复现了Tsushima（津村）2004年的结果：在步长为√32时，一个八分圆内可达的高斯素数为103,711,268,594个；而在单张RTX 4090及其主机CPU上，该统计仅耗时9.4分钟，相比之下津村使用38个1.4 GHz的CPU约需80小时，耗时缩减约500倍。其核心方法上的贡献在于将连通性计算分解为彼此独立的局部任务：每个任务生成自己那一部分图结构、计算局部连通性，并在任何相邻任务开始之前就丢弃该图，同时由一个"瓦片算子"（Tile Operator）报告各连通分量如何跨任务边界相互连接。这些报告通过匹配列表条目进行合并，而无需交换顶点坐标，也无需在原始图中进一步测试邻接关系。作者证明了这种局部归约与流式归约能够保留环形穿越问题的答案，并在Lean 4中将该证明形式化；他们指出，在√32步长下，穿越报告平均每个不同素数仅占0.704比特。利用至多√40的跳跃，他们在2026年5月找到了一个分隔环，从而确立了从零点可达的任意点均满足上界|z| < 855262145 − √40，该结果后来由Tinsman精确验证。一次12月的重复实验覆盖了约5.45万亿个素数，耗时8.62小时，主机处理了688.6 GB的报告，观测到的峰值常驻内存低于449 MiB。作者还探讨了零的可达范围之外的连通性：对于至多六个单位的跳跃，他们完整追踪了一个包含215,967,229个不可达素数的连通分量，其中最近的素数位于约23,615个单位处，处于经过最远可达素数所成圆的内部。

---

## 546. RTA-EP: Harnessing Ray Tracing Accelerators for Expert Prefetching in MoE Inference

**arXiv ID:** 2612.50573 | [PDF](https://arxiv.org/pdf/2612.50573v1)

**作者:** Xinjin Gao `[一作]` (National University of Defense Technology), Xia Zhao `[通讯]`

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Transformer` `Mixture of Experts` `Large Language Model` `Text`

小批量混合专家（MoE）模型的解码过程常受限于GPU常驻专家权重的传输，这些权重在不同token之间的复用率很低；然而，此前的注意力计算阶段可能会留下可用的DRAM带宽和L2缓存容量，可用于预取（暂存）专家权重，且这一机会随批量大小和上下文长度的变化而不同。其难点在于，路由机制只有在注意力计算完成后才能确定所需的专家，而推测性传输可能因内存争用而拖慢注意力计算。为解决该问题，作者提出RTA-EP，一种软硬件协同设计方法，将原本闲置的光线追踪加速器（RTA）重新利用为自主的专家权重预取器：软件在注意力计算开始前提供预测的专家标识符和固定的权重布局，RTA则复用已有的状态与请求处理资源来生成请求，并在共享L2缓存中暂存权重分块，该过程独立于流多处理器的指令发射，从而将硬件改动降至最低。系统还引入了可配置的L2保护配额、需求优先仲裁以及队列占用率反馈，以限制对注意力计算的干扰；同时利用路由反馈和专家消耗情况来取消推测性工作并释放缓存保护。在五种MoE模型配置下、所有专家权重均驻留于GPU设备内存的条件下进行评估，RTA-EP相比无预取方案实现了1.07–1.26倍的单层加速（几何平均1.14倍），且硬件开销较小。

---

## 547. State Mamba: Spatiotemporal EEG State-Space Model with Dynamic Brain Alignment for Cross-Subject Representation

**arXiv ID:** 2612.50570 | [PDF](https://arxiv.org/pdf/2612.50570v1)

**作者:** Weining Weng `[一作]` (Institute of Computing Technology, Chinese Academy of Sciences), Yiqiang Chen `[通讯]` (Institute of Computing Technology, Chinese Academy of Sciences)

**关键词:** `Machine Learning` `Classification` `Recognition` `Domain Adaptation` `Representation Learning` `Recurrent Neural Network` `Contrastive Learning` `Time Series` `Sequential` `Biomedical Data` `Benchmark`

跨被试脑电解码受到被试间显著变异性制约，而现有提取跨被试不变特征的方法往往忽视了个体在相似认知或情绪状态下所共有的神经反应。针对这一问题，作者提出了State Mamba——一种时空脑电状态空间模型，通过显式建模神经反应及其时空状态转移来学习跨被试的一致性表征。该架构以多通道Mamba设计为核心，联合建模并对齐空间与时间层面的大脑状态转移，同时引入采用全局—局部注意力机制的LGANN模块，将长时程与短时程脑活动整合为紧凑的脑电解码表征。此外，作者设计了两个自监督前置任务以促进被试不变表征的学习：表征对齐，用于对齐不同被试之间的脑电解码表征；模式对齐，用于对齐相同条件下的状态转移规则。在FACED、DEAP和ISRUC三个基准数据集上的实验表明，State Mamba在跨被试情绪识别与睡眠识别任务中均取得了优越性能，验证了其稳健的泛化能力。

---

## 548. What Was Known That Day: Point-in-Time Evaluation of Vulnerability Matching and Prioritisation

**arXiv ID:** 2612.50666 | [PDF](https://arxiv.org/pdf/2612.50666v1)

**作者:** Yuning Jiang `[一作]`, Jianguo Ding `[通讯]` (Blekinge Institute of Technology)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Data-Centric Learning` `Large Language Model` `Text` `Tabular` `Time Series` `Benchmark`

漏洞管理工具及其评估通常读取的是当前的CVE数据，而防御者必须依据决策当日实际公开的信息采取行动，这促使本研究重建了2021年4月至2026年10月期间397,612个CVE的每日公开状态，涵盖受影响产品、评分、KEV收录以及利用证据，并将无法恢复的状态标记为未知。作者发现，在发布当日，2024—2025年KEV所涉CVE中已有超过93%的CVE记录指明了受影响产品，而NVD中这一比例仅为2.5%；同时，EPSS评分的上升主要发生在CISA将其列入KEV之后。在200个合成资产清单上，以共享修复预算重放匹配与排序过程后，结果显示迟到的产品信息与迟到的评分之间存在+19.0个百分点的交互效应：基于快照的评估夸大了理想匹配的价值，而在当日评分条件下，匹配方式既改变了哪些CVE获得及时修复，也改变了修复覆盖的数量（703对与1,041对，其中626对为共有）。这种快照联合高估程度取决于策略，基于EPSS的修复规则下中位数达52.4个百分点，仅使用CVSS时为11.0个百分点，且即便借助大语言模型辅助进行产品审计后依然存在。语言模型能在发布当日为68.6%的NVD标注KEV CVE恢复出最终的NVD产品，但预算与排序瓶颈使得覆盖率的任何可检测提升都无法实现（95%区间排除了高于3.1个百分点的增益）。作者还记录了重建方法、逐CVE的输出结果以及一份冻结的前瞻性基线协议。

---

## 549. RLReviewer: Structured Code Review Comment Generation with Verification-Guided Reinforcement Learning

**arXiv ID:** 2612.50659 | [PDF](https://arxiv.org/pdf/2612.50659v1)

**作者:** Junji Yu `[一作]` (Tianjin University), Junjie Chen `[通讯]` (Tianjin University)

**关键词:** `Software Engineering` `Generation` `AI Code Assistant` `Reinforcement Learning from Human Feedback` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Text` `Benchmark`

在现代软件开发中，生成高质量的代码评审意见仍是一项耗费人力的工作，而现有基于预训练语言模型和大语言模型的方法往往受限于噪声监督信号以及直接的"代码到评论"式建模方式——这种方式使关键的评审决策过程隐含化，从而降低了可解释性和实际可用性。针对这些局限，作者提出了RLReviewer，一个将自动化代码评审建模为结构化、多阶段决策过程的强化学习框架。RLReviewer通过为基于差异（diff）的表示补充函数级上下文信息，并将评审意见显式归类到预定义规则，构建了基于规则的评审监督信号；随后通过监督微调初始化大语言模型，再采用组序列策略优化（Group Sequence Policy Optimization）实施验证引导的强化学习，其中多维奖励函数联合评估代码定位准确性、规则分类正确性以及评论质量。在CodeReviewer基准上的实验表明，RLReviewer在所有评估指标上均持续优于当前最先进的大语言模型和专用代码评审方法；进一步分析显示其在不同规则类别上均表现稳健，并验证了在奖励设计中融合句法与语义信号的益处。人工评估与大语言模型辅助评估进一步确认，RLReviewer生成的评审意见被开发者评价为更准确、更易读且更具相关性，从而支持了结构化、可解释的强化学习在自动化代码评审中的有效性。

---

## 550. SafeRuna: A Benchmark for Safe Robot Motion Execution under Dynamic Human Intrusions

**arXiv ID:** 2612.50642 | [PDF](https://arxiv.org/pdf/2612.50642v1)

**作者:** Sen Peng `[一作]` (Shenzhen University), Changxin Huang `[通讯]` (Shenzhen University)

**关键词:** `Robotics` `Safty and Privacy` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Benchmark`

本文提出了SafeRuna——一个基于MuJoCo的基准测试平台，用于评估人形机器人在与人类共享的环境中安全执行全身运动的能力，在该环境中，为规避即时接触而做出的调整可能引入后续风险或损害运动的连续性。该基准涵盖七种公开场地布局、六类全身动作（手臂伸展、躯干旋转和低姿态）以及五种涉及人类和物体侵入的交互类型，由此生成四种挑战条件，分别对应开放布局和空间受限布局下不同的侵入行为。安全性通过成功率（SR）衡量，其定义为既无外部碰撞又无足部以外部位触地的回合比例；同时提出一种新指标——参考跟踪加权成功率（SRT），用于量化运动保持程度，该指标对不安全回合记为零分，对安全回合则以空间轨迹一致性与跟踪质量的乘积计分，其中跟踪质量取衡量整体动作及其末段姿态一致性与运动一致性的两项得分中的较低值。在两种方法（PPO与SuperMimic）与四种挑战条件的八种组合下，SR介于31.8%至47.6%之间，SRT介于12.4至22.9之间；对两种方法而言，侵入行为的变化所导致的SR下降幅度均大于单纯的空间限制。

---

## 551. Shared Coordinates Between Names and Attribute Concepts in Language Models

**arXiv ID:** 2612.50594 | [PDF](https://arxiv.org/pdf/2612.50594v1)

**作者:** Wenxuan Zhang `[一作]` (East China Normal University), Yonghe Wu `[通讯]` (East China Normal University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Text`

本研究考察了语言模型如何表征人名属性（如出生地和职业），并特别探究模型对某人物属性的表征（例如居里夫人的职业）与其对该属性对应概念的独立表征（例如"物理学家"）之间存在何种关系。作者发现，人名与其对应的属性概念在模型的表征空间中共享坐标。这些共享的概念坐标无需借助学习得到的映射即可识别出模型与某一给定人物相关联的属性值；而当将这些坐标写入另一个人物的名称表征时，能够成功地改变模型对该人物属性的回答。与相应的基线方法相比，这一方法在读取准确率和干预成功率方面均显著更高。此外，将七个属性的概念坐标相结合，可以大幅提升在候选项中召回某人物名称的效果，即使该名称本身并未出现在属性描述中。这些发现表明，共享坐标解释了语言模型如何在单一名称表征中编码多种属性，并为编辑这些属性提供了一种简单而有效的机制。

---

## 552. Linear graph optimal transport: theoretical guarantees and applications to graph comparison

**arXiv ID:** 2612.50630 | [PDF](https://arxiv.org/pdf/2612.50630v1)

**作者:** Dai Hai Nguyen `[一作]` (Hokkaido University), Atsuyoshi Nakamura `[通讯]` (Hokkaido University)

**关键词:** `Machine Learning` `Classification` `Computational Efficiency` `Representation Learning` `Optimization` `Graph Neural Network` `Graph` `Benchmark`

图最优传输（GOT）及其滤波扩展形式 fGOT 通过图所对应的高斯分布之间的 Bures–Wasserstein 距离来比较图，从而刻画全局谱结构，但其成对的节点对齐计算代价高昂，且所得距离通常不诱导正定核。为克服这些局限，作者提出了线性 fGOT：将每个图仅与一个公共参考图对齐一次，并将其嵌入到该参考点处 Bures–Wasserstein 几何的切空间中，从而得到欧氏距离和正定核，同时将对齐问题的数量从图数量的二次方降低到线性。作者将线性化误差定义为线性 fGOT 距离与 fGOT 距离之差，建立了联系二者的夹逼不等式，并以各图到参考图的距离为依据对线性化误差给出界。作者还基于一个可处理节点特征的凹目标函数开发了用于图对齐的 Frank–Wolfe 方法，并利用 Bures–Wasserstein 重心构造参考图，进一步扩展到多个参考图。在合成数据集与基准数据集上的实验表明，线性 fGOT 能够很好地保持成对 fGOT 距离（斯皮尔曼相关系数为 0.95–0.999），同时速度快 17–110 倍，且分类与聚类精度相近。

---

## 553. Differentiable Integer Linear Programming

**arXiv ID:** 2612.50582 | [PDF](https://arxiv.org/pdf/2612.50582v1)

**作者:** Zijie Geng `[一作]` (University of Science and Technology of China), Feng Wu `[通讯]` (University of Science and Technology of China)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency`

本文研究了利用机器学习为整数线性规划（ILP）生成高质量解的问题，指出现有监督学习方法由于需要反复调用求解器以生成标签而训练代价高昂，且训练目标（最小化预测损失）与推理目标（产生可行的高质量解）之间存在不一致。作者提出了DiffILO，一种无监督学习范式，通过新颖的概率建模方法将离散且带约束的ILP问题重构为连续、可微、无约束的优化问题，从而能够通过梯度下降同时求解ILP并训练模型，训练过程中完全不依赖传统求解器。这种端到端的设计使训练目标与推理目标保持一致，有助于生成可行解。在常用ILP数据集上的实验表明，与监督方法相比，DiffILO平均实现了13.2倍的训练加速，同时所生成的启发式解具有明显更高的可行率以及远更优的解质量。

---

## 554. Where to Focus Matters: Cubic Unfolding Interaction for Efficient Semi-Dense Feature Matching

**arXiv ID:** 2612.50547 | [PDF](https://arxiv.org/pdf/2612.50547v1)

**作者:** Leyang Wang `[一作]` (University of Science and Technology of China), Jikai Wang `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Computational Efficiency` `Representation Learning` `Convolutional Neural Network` `Optical Flow` `Image` `Benchmark`

本文针对无检测器特征匹配方法中基于注意力的交互所存在的计算冗余问题，以及现有Mamba扫描策略仅面向单图像表征学习、无法建模跨图像依赖关系的局限性，提出了CUPID——一种无检测器的Mamba匹配框架。该框架围绕两个关键组件构建：立方展开扫描（Cubic Unfolding Scan），通过构造以参考图像为中心的跨图像扫描路径来捕获多样化的成对依赖关系；以及先验引导交互Mamba模块，用于将状态传播引导至富含匹配信息的区域。此外，作者还引入了一个仅在训练阶段使用的特权上下文自适应模块，借助冻结的VGGT-Ω在不增加推理开销的前提下增强成对交互学习。在多个基准数据集上的实验表明，CUPID在半稠密方法中取得了最优性能，在MegaDepth上将5°、10°和20°阈值下的位姿估计AUC分别提升至65.2、78.2和87.1，同时保持了良好的精度—效率平衡。

---

## 555. Residue-Handoff Transients and Common-Mode Sensing in a Two-Capacitor Extended-Counting Incremental ADC in 130-nm CMOS

**arXiv ID:** 2612.50581 | [PDF](https://arxiv.org/pdf/2612.50581v1)

**作者:** Haoyue Yan `[一作]` `[通讯]`, Haoyue Yan

**关键词:** `Hardware Architecture` `Physics Related`

本工作研究了在130纳米CMOS工艺、1.2伏电源电压下实现的双电容扩展计数型增量式模数转换器中的余量传递瞬态与共模检测问题。在该架构中，最后一次粗量化判决决定了第一次精细比较时阈值偏移的极性，晶体管级仿真将这一偏移归因于比较器输入端所保留的电荷。将自动调零相位延长至最后一次参考电平跳变，使拟合得到的阈值幅度从581微伏降至31微伏。在六个匹配的跳变上，比较器输入偏移约465微伏，而所保持的余量偏移最多为0.204微伏。在328组定向直流配对测试中，第一次精细判决与余量符号之间的不一致数从38降至2；在含瞬态噪声的全部116组配对音频转换中，两种时序方案产生了完全相同的输出码。在共用放大器中，当每个检测臂由248个多晶硅段构成时，分布电容使共模反馈环路失稳；将每个检测臂缩短至四段并重新设计补偿后恢复了稳定性，但代价是差分增益下降约11分贝，在对称偏置下最小差分相位裕度和共模相位裕度分别为59.21度和69.39度。作者指出，采用多晶硅电阻的转换器测试仅限于短的无噪声瞬态条件。

---

## 556. Valid but Not Intended: Evaluating AI Payment Agents on English, Hausa, Nigerian Pidgin and Code-Switched Instructions

**arXiv ID:** 2612.50560 | [PDF](https://arxiv.org/pdf/2612.50560v1)

**作者:** Mahmud Isa Yola `[一作]` `[通讯]`, Mahmud Isa Yola

**关键词:** `Computation and Language` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark` `Finance Related`

本研究考察当用户以日常语言下达指令时，AI支付代理能否正确理解用户意图的支付，并区分交易有效性与语义正确性两个层面。研究者在120个配对场景中测试了六种当前模型，场景以英语、罗马化豪萨语、尼日利亚皮钦语以及语码转换信息呈现，其中非英语版本由母语者团队撰写。研究构建了一个模拟银行环境，分别记录每个代理所理解的内容、所提议的内容、交易所允许的内容以及最终进入账本的内容。在2880条首次响应中，代理提出了16笔错误支付，而模拟交易规则均未拦截其中任何一笔——每一个错误都是有效但非用户意图的支付，这意味着一位未加核对便确认的客户将完成全部16笔错误交易。16个错误中有14个源于本应首先提出澄清问题的指令，而在这类情形下代理在89%至93%的情况下确实提出了澄清问题，这表明错误产生于代理未能寻求澄清的少数情形。研究发现，在代理误读指令的频率上，英语与三种非英语语言条件之间不存在具有统计意义的差异，差异的95%置信区间介于-2.0至+3.2个百分点之间。作者据此得出结论：仅评估支付是否有效的测试将放行所观察到的每一笔错误支付，因此主张对涉及资金移动的代理还应额外测试支付是否与客户实际请求相符。

---

## 557. A superpolynomial lower bound for read-r branching programs solving tree evaluation

**arXiv ID:** 2612.50671 | [PDF](https://arxiv.org/pdf/2612.50671v1)

**作者:** Yaqiao Li `[一作]` `[通讯]` (Shenzhen University of Advanced Technology), Yaqiao Li (Shenzhen University of Advanced Technology)

**关键词:** `Computational Complexity`

本文证明了：任何求解字母表大小为 k、高度为 h 的树求值问题（TEP）的 r 次读取（read-r）分支程序，其规模至少为 k^{Ω_r(h)}，其中 n = 2^h 为叶子节点数。该下界甚至对非确定性分支程序也成立，此类程序在每条路径上至多进行 rn 次叶子查询，而对内部节点的查询则不加任何限制。证明策略首先固定 TEP 的内部矩阵，使得所得到的函数成为叶子变量的二次函数，其系数由树的结构决定；随后刻画由分支程序的查询顺序所诱导的树的组合性质。这些性质意味着该二次函数的交叉系数矩阵具有高秩，进而推出所需的规模下界。作者首先给出了单次读取（read-once）分支程序下界的一个替代性证明，随后将该方法推广到 r 次读取的分支程序，并指出推广到重复读取需要实质性的新论证，特别是需要一个将查询顺序与底层二叉树结构联系起来的组合引理。

---

## 558. SinkSieve: Finding a Good Start for Unpaired Image-Text Alignment

**arXiv ID:** 2612.50541 | [PDF](https://arxiv.org/pdf/2612.50541v1)

**作者:** Rob van Gastel `[一作]` `[通讯]`, Rob van Gastel

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Optimization` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Benchmark`

本文研究了在没有配对数据的情况下对齐分别训练的图像编码器与文本编码器这一问题，重点关注现有 GeoWarP 方法的失效模式——该方法通过在嵌入空间之间匹配聚类来寻找一个连接旋转，随后对结果进行细化。作者发现 GeoWarP 搜索良好初始旋转失败的原因有两个：在所有八个测试的图像-文本数据集上，聚类匹配得分都将错误的匹配排在正确匹配之上；而对大量匹配结果取平均可能会丢失正确的匹配。他们提出了 SinkSieve，该方法将每一个聚类匹配都视为一个独立的候选旋转，使用逐次减半（successive halving）在留出的单个样本上比较候选旋转，并用软 Sinkhorn 匹配对最佳候选进行细化。在每侧使用单一编码器的设置下，SinkSieve 在八个数据集中的七个上取得了 25%–67% 的 Recall@5，而 GeoWarP 的平均值最多仅为 11%，不过两种方法在 Flickr30k 上都接近 1%。在使用合并（pooled）编码器时，SinkSieve 在全部八个数据集上达到了在真实配对数据上拟合旋转所得 Recall@5 的 60%–90%。此外，使用 SinkSieve 在无配对条件下拟合的旋转对 CIFAR-10 图像进行分类的准确率为 61%，而 GeoWarP 为 47%；当应用于图像块（patches）时，这些旋转在三个基准上定位物体的 AUC 与 ClearCLIP 的差距在 0.04 以内。

---

## 559. Turning Aerial LiDAR Surveys into Digital Twins for Model Training with Racine-Lidar-F

**arXiv ID:** 2612.50694 | [PDF](https://arxiv.org/pdf/2612.50694v1)

**作者:** Racine AI Team `[一作]` (Racine.ai), André-Louis Rochet `[通讯]` (Racine.ai)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Autonomous Driving` `Convolutional Neural Network` `Transformer` `Point Cloud` `Benchmark`

将机载激光雷达（LiDAR）测量成果转化为用于感知与控制模型训练的数字孪生，需要为每个点赋予语义类别。作者提出了 Racine-Lidar-F，这是一个融合了点变换器（point transformer）与稀疏卷积网络的集成模型，在公开的 FRACTAL 基准数据集上训练，可划分出与法国 Lidar HD 测量成果编码体系相对应的七个类别，从而使读取该测量成果的数字孪生构建器能够直接使用模型输出。在官方 FRACTAL 测试集（9.66 亿个带标注点）上，该集成模型的平均交并比（mIoU）达到 84.68，正确标注了 97.11% 的点，超过了作者所检索到的该测试集上所有已发表的结果；单一网络配合单一视角可达 83.60，而测绘主管部门公开的基线在同一评测流程与校正下仅为 77.51。当进一步将该集成模型与公开的 Point Transformer V3 进行平均融合后，平均交并比提升至 85.45，且没有任何单个类别的得分低于仅使用作者模型时的水平。利用预测标签构建数字孪生表面时，地面与参考数据的平均偏差为 1.1 厘米，屋顶偏差为 0.7 厘米，94.9% 的建筑轮廓与参考数据相吻合。

---

## 560. Smaller Classifiers, Same Decisions: When Does Compression Save Work?

**arXiv ID:** 2612.50670 | [PDF](https://arxiv.org/pdf/2612.50670v1)

**作者:** Stanley Nwakamma `[一作]`, Lucius Nwakamma `[通讯]`

**关键词:** `Machine Learning` `Classification` `Compression` `Computational Efficiency` `Image` `Text`

本文研究了压缩小型二分类器的权重在何种情况下才能真正节省计算量，聚焦于线性分类器，其目标是精确保留每一个决策。作者比较了三种保持决策不变的方法：使用压缩后的权重副本并附带一个误差界、逐位读取精确权重直至答案确定、以及在计算精确答案时跳过取值为零的输入。在1,797张数字图像、1,280条构造请求和998条社交媒体评论上的实验表明，采用四位权重时，48%的数字图像决策需要查阅精确权重，且每张图像至少存在这样一个决策；仅对不确定的分类器进行选择性复核，比直接使用精确权重少读取13%的权重数据，但对全部十个分类器进行复核则会多读取38%。更紧致的误差界可以避免部分检查，但其存储开销超过了所节省的计算量；在两台虚拟服务器上的计时实验中，使用普通32位权重并跳过零值输入是整体上最快的精确方法，不过在评论数据集上，只有在数据被逐出处理器缓存之后，逐位读取的表现才优于采用相同跳过策略的打包精确权重。作者还指出，保留每一个决策必然也会保留每一个错误：精确分类器本身在标注者标记为仇恨言论的433条评论中漏判了186条；他们据此得出结论，任何压缩分类器都应首先与一个简单的精确分类器进行对比。

---

## 561. Midcourse Sentinel: Selective Cancellation and Delivery Control in Agent Workflows

**arXiv ID:** 2612.50768 | [PDF](https://arxiv.org/pdf/2612.50768v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Software Engineering` `Safty and Privacy` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文探讨了一个问题：当用户在任务进行中更改指令时，一个已在进行中的作业应继续执行哪些部分，并由此提出了 Midcourse Sentinel——一个用于追踪模型交付计划、各工作节点尝试情况以及收件箱所接受回执的评估框架。作者强调，正确的收件箱可能掩盖错误的计划；在一项双文件任务、跨七个托管部署的评估中，GPT-OSS 120B 在 48 个提示中仅有 4 次选择了完全正确的计划，而收件箱在 25 个本已正确的计划中抑制了重复请求，从而在 46 个有效计划中产生了正确的新回执集合；在相同 token 上限下的另一组测试面板上，它正确选择了 48 个计划中的 37 个。在使用 Qwen2.5 的 240 个本地回合中，作者控制了工作节点检查修订的时机：当工作节点在更新之后才检查时，撤回机制与最终交付闸门在构造上强制执行同一计划，二者均在 120 个回合中各自产生了 74 个正确的收件箱；而当工作节点检查过早时，撤回机制仅在 120 个回合中的 18 次成功，而闸门仍达到 74 次。然而，当用户恢复原始收件人时，每种调度方案下闸门在 24 个案例中有 16 个失败。这些合成任务孤立地揭示了时序与重复处理如何影响交付结果。

---

## 562. A Kernelization Meta-Theorem for H-Free Edge Modification

**arXiv ID:** 2612.50795 | [PDF](https://arxiv.org/pdf/2612.50795v1)

**作者:** Kangyi Tian `[一作]`, Mingyu Xiao `[通讯]`

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究 H-自由边修改问题（H-Free Edge Modification），该问题询问是否至多进行 k 次边修改操作（删除、补全或编辑）即可将给定图 G 转化为一个不含固定图 H 的导出副本的图。作者建立了两个核化元定理，分别给出核中顶点数的上界与下界。对于连通图 H 且团数为 t ≥ 3、同时 H 为完全图或顶点数不超过四个的情形，他们对 H-自由边删除问题得到了规模为 O(k^{(t-1)/2} √(log k)) 个顶点的核；若 H 具有唯一的最大团，则同样的界也适用于编辑问题，而当 t = 3 时两个界均变为线性的。对于 t ≥ 4 的 K_t-自由边删除与编辑问题，作者将多项式指数相较于 Tsur 先前给出的 O(k^{t-1}) 界降低了一半；对于爪形图（paw）自由的边删除与编辑问题，他们达到了线性顶点核，改进了先前删除问题的 O(k^4) 界（Yuan 等人）和编辑问题的 O(k^6) 界（Eiben 等人）。对于菱形图（diamond）自由的边删除问题，Tian 等人的二次界被改进为 O(k√(log k)) 个顶点。下界结果表明，爪形图自由删除/编辑以及菱形图自由删除的新界在常数因子意义下是最优的，并且假定 NP ≠ coNP，K_t-自由删除/编辑的新多项式指数也是最优的。此外，作者还对菱形图自由编辑、监狱图（prison）自由删除以及 P_4-自由边修改的三种变体给出了进一步改进的顶点界。在技术路线上，本文提出了一个受 Sheng 与 Xiao 针对 d-命中集问题 techniques 启发的基于图的重编码框架，利用一个较小图中的邻接关系来编码并强制候选修改集的可行性条件。

---

## 563. A Simple Walk for Matrix Spencer

**arXiv ID:** 2612.50742 | [PDF](https://arxiv.org/pdf/2612.50742v1)

**作者:** Nikhil Bansal `[一作]` `[通讯]` (University of Michigan), Nikhil Bansal (University of Michigan)

**关键词:** `Discrete Mathematics` `Optimization`

本文给出了矩阵Spencer问题的一个简洁多项式时间算法，该算法最初由Astra 6.3发现并由作者予以传达。给定谱范数不超过1的对称矩阵 $A_1, \dots, A_n \in \mathbb{R}^{d \times d}$，该算法寻找符号 $y_i \in \{\pm 1\}$，使得带符号和的谱范数 $\|\sum_i y_i A_i\|$ 不超过 $O(\sqrt{n \log(2 + d/n)})$。该算法通过在分数着色上进行随机游走来运作，其分析仅依赖于基础的微积分和线性代数知识，因此与先前的方法相比显著更为简洁。

---

## 564. The Universal Alphabet: LLMs' Solution to Multilinguality

**arXiv ID:** 2612.50743 | [PDF](https://arxiv.org/pdf/2612.50743v1)

**作者:** Aadi Palnitkar `[一作]` `[通讯]` (University of Maryland), Aadi Palnitkar (University of Maryland)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Text`

尽管大语言模型在多语言基准测试中表现优异，但其应对不同语言的多样结构与书写系统的内部机制仍不明确。本研究通过考察书写的最小单位——字母，来探究跨语言表征共享的程度，具体检验大语言模型是否将一种文字体系中的字母与另一种文字体系中对应的字母等同处理。作者发现，跨文字体系的等价性最初较低（例如，OLMo 3 7B 在训练至 5k 步时仅为 5%，而同一文字体系内部为 43%），但对于 OLMo 3 7B、OLMo 2 7B 和 Amber 7B 等模型，该比例最终升至 90% 以上，且对应字母的余弦相似度在训练过程中不断提高。此外，在更小模型（3400 万至 1.04 亿参数）上的实验表明，当不同文字体系承载不同语言时，只有使用配对数据训练的模型才能可靠地形成这种通用的字母表。

---

## 565. StreamAffect: Reading Emotion from a Language Model While It Writes

**arXiv ID:** 2612.50764 | [PDF](https://arxiv.org/pdf/2612.50764v1)

**作者:** Wentao Liu `[一作]` (Shanghai Institute of Innovation), Ji Wang `[通讯]` (Zhejiang Century Huatong Group Co., Ltd.)

**关键词:** `Computation and Language` `Classification` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Sequential` `Benchmark`

本文针对传统情感分析的局限——即为已完成文本赋予单一标签，而忽视了情感在回复过程中动态变化这一事实——提出了流式表达情感分析（streaming expressed-emotion analysis）任务：在每一个词元（token）生成之后，系统即须给出该措辞所传达的情感类别及其效价（valence）、唤醒度（arousal）和强度（intensity）。为支持该任务，作者标注了 StreamAffect-1000 数据集，包含 1,000 条以中文为主的回复及 3,088 个字符对齐的情感片段，并观察到 76.8% 的回复中至少出现两种情感类别，且即便采用每条回复的最佳单一标签，仍有 31% 的字符标注错误。作者提出的方法 DH-MCR 是一个约 800 万参数的因果读出（causal readout）模块，它将冻结语言模型的隐藏状态转换为一条情感轨迹以及对已完成回复的判定，从而无需对每个前缀重新编码。在 Qwen3.8-27B 上，DH-MCR 取得 53.34 的字符对齐宏平均 F1 值，较最强的需对每个前缀重复读取的编码器提升 6.40 个百分点（95% 置信区间 [4.33, 8.38]），这一在已完成回复上的优势在 150 条独立标注的回复上同样成立，尽管人工标注者之间的一致性仅为中等（κ=0.39）。然而，在规模更小的 Qwen3.5-2B 上，DH-MCR 的准确率仅与编码器持平，并未超越后者。在计算开销方面，由于生成过程中隐藏状态本已存在，该读出模块在 27B 规模上仅使生成时间增加 3.0–4.1%，且回复完成速度较编码器方案在 27B 上快 9.2–10.5%，在 2B 上快 23.7–26.3%。

---

## 566. FIRMAS: An Evidence-Grounded Multi-Agent Review System for Quantamental Equity Allocation

**arXiv ID:** 2612.50755 | [PDF](https://arxiv.org/pdf/2612.50755v1)

**作者:** Loris Bergeron `[一作]` (Banque de Luxembourg), Jean Hilger `[通讯]` (University of Luxembourg)

**关键词:** `Computation and Language` `Recommendation System` `Explainability and Interpretability` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Tabular` `Time Series` `Finance Related`

大语言模型智能体能够大规模生成投资研究报告，但其报告中的各类论断往往缺乏与支撑证据之间的可靠关联。为解决这一问题，本文提出了FIRMAS（金融投资研究多智能体系统），该系统由14个大语言模型智能体组成，模拟了从投资分析师到投资委员会的层级结构，并可生成将量化模型与基本面分析相结合的量化基本面（quantamental）股票研究报告。系统中的每一条论断都与检索到的证据相链接，并设有两道证据防护机制，分别对单个分析师的笔记和综合后的报告进行核查，标记出含有无支撑或相互矛盾论断的文档；值得注意的是，无支撑论断的比例从笔记阶段的2.1%上升至报告阶段的10.6%，表明错误可能在综合阶段被放大。系统通过一套确定性规则将委员会简报转换为投资组合权重，确保每一项权重都可追溯至相应论断与证据。在针对15只欧洲大盘股的2025年52周回测中，FIRMAS改善了动量选股效果，其生成的投资组合在扣除交易成本后表现优于动量（MOM）基准，累计净收益达58.03%、总收益达74.19%，而MOM基准分别为34.18%和37.25%，同时其风险调整后收益也超过所有其他基准。各层级的大语言模型推理成本估计合计约为21.91欧元，即每份简报约0.03欧元，该系统已公开发布。

---

## 567. PolarFlow: World-Guided Reinforcement Learning via Attraction and Repulsion for One-Step Driving Policies

**arXiv ID:** 2612.50734 | [PDF](https://arxiv.org/pdf/2612.50734v1)

**作者:** Yuhao Wei `[一作]` (Chongqing University), Guofa Li `[通讯]` (Chongqing University)

**关键词:** `Robotics` `Autonomous Driving` `Reinforcement Learning from Human Feedback` `Knowledge Distillation` `Representation Learning` `Transformer` `Reinforcement Learning` `Flow-based Model` `World Model` `Image` `Video` `Multimodality` `Sequential`

世界-动作模型（WAMs）为端到端自动驾驶中的流匹配动作专家提供了丰富的时空先验，但现有方法通过动作级噪声和随机状态转移将场景条件与策略探索相互纠缠，导致世界特征冗余且对噪声敏感，并使一步式规划器的探索效率低下。为解决这一问题，作者提出了 PolarFlow——一个以世界引导强化学习训练的一步式驾驶规划器，它在控制空间中同时结合了吸引与排斥机制。该方法将多视角动态信息聚合为紧凑的场景寄存器（scene registers），并通过非对称联合注意力和自适应层归一化将其注入动作生成过程。在训练阶段，ExploreNet 查询这些寄存器，联合采样纵向加速度与横摆角速度序列，为每个场景生成一组候选轨迹以供强化学习使用；随后，一步强化流蒸馏将组内奖励差异导出的带符号优势映射为单一速度目标，联合更新世界模型与规划器，引导策略趋向高奖励驾驶行为并远离低奖励行为。PolarFlow 仅在 NAVSIM 上训练，即可在一步内生成单条轨迹，在 navtest 划分上取得 93.76 的 PDMS 和 93.00 的 EPDMS；作者还报告了其在 nuScenes 零样本规划以及 HUGSIM 和 WorldEngine 闭环驾驶中的最先进结果。

---

## 568. LFO-BTG: A Symbolic Connection Approach for Decoupling Probabilistic VLM Planning and Execution via First-Principles Skills and Typed Behavior Trees

**arXiv ID:** 2612.50728 | [PDF](https://arxiv.org/pdf/2612.50728v1)

**作者:** Yoshihiro Sato `[一作]` (Kyoto University of Advanced Science), Katsushi Ikeuchi `[通讯]` (Irobomation LLC)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Large Language Model` `Agentic AI` `Vision Language Model` `Vision-Language-Action Model` `Image` `Video` `Text` `Multimodality`

端到端的视觉-语言-动作（VLA）模型面临数据成本高、非确定性以及需要微调等问题，制约了其在真实场景中的部署。在作者此前于时序子符号推理框架（TSS）中提出的Operation Builder系统的基础上——该系统通过人类可读的行为树将大语言模型的规划与执行解耦，但依赖通过"从观察中学习"（LfO）从人类演示中习得参数的宏技能——本文提出了LFO-BTG，作为该范式的下一代演进。LFO-BTG仅采用Graph-as-Policies（GaP）的开放式执行引擎作为类型化有向无环图的确定性运行时，以单一模型无关的VLM智能体取代GaP的多阶段推理引擎，并借鉴第一性原理的LfO技能库，其中抓取技能以 Yoshikawa 闭合理论为基础，操作技能则以Kuhn-Tucker接触状态转换为基础。实验表明，现代VLM无需人类演示即可直接组合这些基于原理的技能，完成瓶子转移、抓取-手-交接-插入等任务；并且借助基于视频的闭环自我调试，单个VLM智能体仅需2至3轮（1至2分钟）即可完成一个包含三个子图的工作流，而GaP原生生成器需要27次API调用。一项T恤折叠的研究则凸显出，对于可形变物体仍需要人类在环干预，这构成了当前方法的一个边界条件。

---

## 569. Predicting Answer Changes after Context Edits in Mamba and Transformer

**arXiv ID:** 2612.50727 | [PDF](https://arxiv.org/pdf/2612.50727v1)

**作者:** Md Najmus Swaqeeb `[一作]` (BRAC University), Sanjeda Akter `[通讯]` (BRAC University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了在何种情况下上下文编辑会改变语言模型的回答，以及在时间有限的审计者应优先测试哪些编辑，并在 Mamba 模型与 Transformer 上同时考察了这两个问题。作者利用原始提示中的两种信号：间隔（相互竞争答案之间的得分差距）及其导数，后者用于估计某次编辑对该差距的移动幅度。在新事实替换任务中，导数信号在 Mamba-1 的两个检查点上正确判定了 216 个结果中的 195 个和 190 个，而当信号中排除相互竞争的答案时，这一数字分别为 147 个和 167 个。在 LAMBADA 上，仅使用间隔（无需计算梯度）在全部四种被测模型上都比均匀抽样发现了更多发生变化的答案。本文还区分了按预测风险对问题排序与按预测风险对编辑排序这两种做法：在 ARC-Challenge 上，至少有一次编辑会使 Qwen2.5-7B 的正确答案变错的题目共有 47 道，按预测风险对问题排序可将其中 31 道纳入前 100 次测试，而随机排序下平均仅为 12.12 道。按编辑排序往往在首次尝试的编辑中发现更多失败，但在作者所采用的一次性截止评估规则下，并未证明其比固定的无序排序能确认更多失败，因为每一对配对区间的置信区间都包含零。作者主张，编辑排序器应在相同时间约束下与固定的无序排序进行对比评估。

---

## 570. Which Research Ideas Get Tested? Evidence from 98 NLP Proposals and 43 Project Reports

**arXiv ID:** 2612.50722 | [PDF](https://arxiv.org/pdf/2612.50722v1)

**作者:** Zhenyu He `[一作]` (The University of Hong Kong), Yiming Chen `[通讯]` (Johns Hopkins University)

**关键词:** `Computation and Language` `Large Language Model` `Text`

本文考察了当研究者执行由人类撰写或由大语言模型生成的研究计划书时，实际被检验的研究方向究竟有多少个，方法是对某公开自然语言处理研究中98份研究计划书和43份后续项目报告进行重新分析。按干预措施与目标结果对计划书进行分组后，共得到71条研究路径，其中37条在报告中有所体现，31条被直接检验（43.7%）；若采用为每份报告分配一条核心路径的规则，仅凭报告数量就至少有28条路径未被覆盖，重复覆盖又占去六条，另有六条已被体现的路径缺乏直接检验。拥有多份计划书的路径比仅有一份计划书的路径被检验得更频繁。在固定各来源直接检验数量的精确比较下，均匀抽样时期望路径数为30.70条，与观察到的31条相近，提示所观察到的覆盖情况与随机抽样一致，而非偏好性选择；若允许每一条有争议的路径和检验标签在两轮AI辅助编码中所记录的任一取值之间变动，则覆盖率区间为34.7%至48.5%。作者据此认为，有限的后续工作与重复的计划书本身即可塑造所观察到的覆盖情况，而不足以据此确立偏好性选择的存在，也不足以说明未被检验想法的价值。

---

## 571. Score Centering Beyond The First Step

**arXiv ID:** 2612.50712 | [PDF](https://arxiv.org/pdf/2612.50712v1)

**作者:** Yu Wang `[一作]` `[通讯]` (Microsoft), Yu Wang (Microsoft)

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

本文将分数中心化（Score Centering, SC）重新刻画为一个词元级目标的无正则化极限的梯度，该目标可采用任意固定的采样器，无需重要性采样，并与经典的KL正则化奖励目标共享同一最大化点。随后，作者将该目标重写为一个最小二乘回归问题，并在同一批次数据上进行多步优化：第一步可还原为KL正则化的SC，而后续各步则引入了一阶代理目标所忽略的二阶信息。在INTELLECT-2 Math上进行了800余次更新后，在相同的rollout预算下，这种多步回归方法相比最优的GRPO结果，峰值准确率和平均准确率分别提升了4.30和5.46个百分点；相比单步分数中心化，则分别提升了2.05和5.25个百分点。

---

## 572. The Exact Complexity of Generalized Quantifiers in Word-, Tree-, and $ω$-Automatic Structures

**arXiv ID:** 2612.50723 | [PDF](https://arxiv.org/pdf/2612.50723v1)

**作者:** Honglin Wang `[一作]` (University of Chinese Academy of Sciences), Weiqiang Wang `[通讯]` (University of Chinese Academy of Sciences)

**关键词:** `Logic in Computer Science`

本文确定了在字结构、树结构和单射 $\omega$-自动结构上，扩展了一阶逻辑并加入无穷量化子（$\exists^\infty$）、Ramsey 量化子（$\exists^{\mathrm{ram}}$）、不可数量化子（$\exists^{>\aleph_0}$）与模计数量化子（MOD）后的精确计算复杂度，并建立了一个三分的 Ramsey 三分定理。在有限字上（即使是非单射的情形），$\Sigma_n[\exists, \exists^\infty, \exists^{\mathrm{ram}}]$ 是 $(n-1)$-EXPSPACE-完全的，改进了此前关于 Ramsey 前缀的 $n$-EXPSPACE 上界。在有限树上，$\Sigma_n[\exists, \exists^\infty]$ 是 $n$-EXPTIME-完全的，而加入 Ramsey 量化子会使其跃升至 $(n+1)$-EXPTIME-完全，且不会坍缩到 TOWER。在单射 $\omega$-字上，一次性的 Chain-of-Spines（脊链）坍缩使 $\Sigma_n[\exists, \exists^\infty, \exists^{>\aleph_0}]$ 落在 $(n-1)$-EXPSPACE-完全，而 Ramsey 量化子则破坏了 $\omega$-正则性——这回答了 Kuske（STACS 2010）提出的一个公开问题——并导致 $\Sigma_8[\exists, \exists^{\mathrm{ram}}]$ 与 $\Sigma_8[\exists^{\mathrm{ram}}]$ 在 $\omega$-字和 $\omega$-树上不可判定；$\Sigma_1[\mathrm{MOD}]$ 在所有情形下都是非初等的。证明的语义核心——包括可定义性结果、消去程序、非单射规范化以及 MOD 链转换——已在 Lean 4 中经过内核检验，不含任何 sorry，且仅使用标准公理；而自动表示与复杂度界仍保持为解析性（非形式化）的结果。

---

## 573. Equal Entropy, Unequal Memory: Decision Compatibility and an Exact Random-Access Counterexample

**arXiv ID:** 2612.50709 | [PDF](https://arxiv.org/pdf/2612.50709v1)

**作者:** Guoqiang Ren `[一作]` `[通讯]` (Shandong University of Science and Technology), Guoqiang Ren (Shandong University of Science and Technology)

**关键词:** `Information Theory` `Compression` `Optimization`

本文研究了条件熵是否能够单独决定实现特定决策风险所需的有限定长记忆量。作者将已有的正则超图构造嵌入严格正的双随机两层转移矩阵以构建信道，所得信道具有相同的行概率与列概率多重集以及相等的香农容量，但最优记忆预算却不同。对于 n = 6 × 2^q 个状态，两种构造在一段明确的后悔容限范围内分别需要 q+1 和 q+2 比特。在一个固定三比特存档的四比特随机访问问题中，作者证明了四个典型的重构集合足以覆盖每一种条件后验，从而给出一个精确的排除代价实现，将不可约的历史不确定性与压缩后悔区分开来。在年龄为二时，两个条件熵相同的四状态过程产生最优的一比特超额误差分别为 0.4525 和 0.5500 个百分点，在 0.5 个百分点的容限下最小记忆预算分别为一比特和二比特。全部 96 个解析条件均通过独立的穷举计算得到复现，且使用固定随机种子重放 24 个成对仿真批次可复现已存档的记录，并与预测的一比特风险差异相一致。这些实例表明，决定有限任务特定记忆需求的并非仅是后验熵，而是决策兼容性。

---

## 574. Sample--Memory Tradeoffs for One-Pass Learning with Noisy Labels

**arXiv ID:** 2612.50783 | [PDF](https://arxiv.org/pdf/2612.50783v1)

**作者:** Zicheng Lyu `[一作]` (Fudan University), Zengfeng Huang `[通讯]` (Fudan University)

**关键词:** `Machine Learning` `Computational Efficiency` `Data-Centric Learning`

本研究考察了从 T 个独立的均匀输入进行单遍（one-pass）学习时固有的样本—记忆权衡问题，其中每个标签以概率 1-δ 被独立地替换为一个均匀随机标签。作者聚焦于 F_q^m 上次数至多为 d 的 2^n 个函数中选取的均匀目标函数，证明在 q, d ≥ 2 固定、δ ≥ δ_0 > 0、T ≥ Cn/δ^2（C 为充分大的常数）且 log T = o(n) 的条件下，无论是以至少 2/3 的概率恢复目标函数，还是在 (1/q, 1) 内任意固定的期望干净准确率下进行预测，最优记忆量均为 Θ(n + (m - log_q T)_+^{d+1}) 比特。对于任意的 0 < δ ≤ 1，当 Cn/δ^2 ≤ T ≤ q^{(1-ε)m}（0 < ε < 1 固定）时，两种代价均为 Θ_ε(mn/δ^2)，且达到这些界的算法对任意目标函数均有效。本文还解决了 Garg、Kothari、Liu 和 Raz（2021）提出的带噪奇偶函数猜想：对于均匀的 n 比特奇偶函数和固定的 0 < b < 1/2，任何使用至多 2^{bn} 个样本和至多 a_b n^2/δ^2 比特的学习器，在 a_b > 0 充分小且对一切 0 < δ ≤ 1 时，其恢复概率至多为 2^{-Ω_b(n)}；当为每个时刻和状态预先固定一个分类器时，对所学到的最优分类器的期望优势也满足同样的界。此外，本文还针对一般的学习矩阵和输入分布，给出了一个以后验一致性（posterior agreement）表述的记忆量下界。

---

## 575. How Labels Can Make Language Models Overlook Answers in Their Own Notes

**arXiv ID:** 2612.50702 | [PDF](https://arxiv.org/pdf/2612.50702v1)

**作者:** Weiye Yuan `[一作]` (Beijing Jiaotong University), Zishuo Guo `[通讯]` (Beijing Jiaotong University)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

一些语言模型在给出答案之前会生成被特殊标签（如 <think> 与 ）包裹的私有笔记，但当这些笔记在两轮对话中随同一个新问题一起被送回模型时，即使答案已存在于笔记中，模型却可能回答"未知"。作者通过固定笔记内容、仅改变标签的方式，在来自六个模型家族的十二个开放权重模型上研究了这一失效现象。在五个其聊天软件通常会丢弃历史笔记的模型上，将原始标签替换为 <notes> 可使召回率提升 24.1 至 72.6 个百分点；若同时移除诱发弃答的提示线索，则可提升 6.3 至 29.3 个百分点。值得注意的是，即便在使用原始标签的情况下，笔记其实仍在为模型提供信息：在失效样本中，当给定回复的开头部分时，模型为正确答案打出的分数与正常情形相差不大，且远高于完全不提供笔记时的情形。通过对两个模型的键值缓存进行追踪，作者发现早期层在读取这些标签时会改变为笔记和新问题所存储的缓存条目，而替换为使用隐藏标签计算得到的缓存条目可将召回率恢复至 97.5%。作者还指出，重命名标签可能会使已失效的指令重新生效，或使解析器产生混淆，并证明仅使用 16 个标注样本为每个模型和任务挑选合适的格式，就能将四个基准测试上的平均准确率从使用原始标签时的 57.5% 提升至 63.5%。

---

## 576. Why Satoshi was a GPU miner

**arXiv ID:** 2612.50696 | [PDF](https://arxiv.org/pdf/2612.50696v1)

**作者:** Timo Hanke `[一作]` `[通讯]`, Timo Hanke

**关键词:** `Cryptography and Security` `Sequential` `Finance Related`

本文研究了据信为 Satoshi Nakamoto 的实体所使用的硬件，该实体在比特币区块链早期挖出了约 110 万枚比特币。在 Sergio Lerner 于 2013 年发现早期比特币区块的 nonce 和 extranonce 值中存在异常模式的基础上——该发现使他能够将这些区块归为一组并归属于单一矿工——作者对区块中嵌入的 nonce 和时间戳数据进行了更为细致的分析。分析结果表明，当时使用了五块 GPU，合计峰值算力超过 70 MH/s，所用芯片为 Nvidia G94（见于 GeForce 9600 GT），且挖矿软件是用 CUDA 编写的。这些发现被作为补充证据提出，用以支持该挖矿活动的操作者即为 Satoshi Nakamoto 本人的假说。

---

## 577. Verifiable autonomous experimentation across virtual and physical laboratories

**arXiv ID:** 2612.50691 | [PDF](https://arxiv.org/pdf/2612.50691v1)

**作者:** Weiyi Lin `[一作]`, Hu Wei `[通讯]`

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Robotic Intelligence` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Sequential` `Benchmark` `Physics Related`

本文提出了智能体驱动实验室（Agent-Driven Lab，ADL）平台，该平台提供了一个统一接口，使科学智能体能够在仿真环境中优化实验方案，随后无需修改任何代码或提示词即可在实体实验仪器上执行。作者在涵盖生物学、化学、材料科学和物理学的60项任务上评估了六种模型，发现这些模型在预定义工作流上总体表现良好，但在依据实验反馈进行迭代探索时表现不佳；值得注意的是，在五项长时程、跨设备任务中，没有任何模型的得分超过零分。在一项强化学习实验中，作者使用源自原始仪器读数与操作日志的奖励信号，在64个仿真单仪器任务上训练了Qwen3.8-27B，使其在16个留出仿真任务上的平均得分提升了35.9%，并且在11项任务中有7项出现了性能提升，而这些任务所涉及的仪器类别并未出现在训练数据中。使用Qwen4-Max开展的实体实验室测试表明，该智能体能够在仿真环境和真实实验室中完成纳米孔测序文库的加载并操作测序软件；而在单样本蛋白质检测任务中，该智能体在仿真中获得了满分，但首次实体运行却告失败；在使用实验室测量数据和专家标注对仿真器进行重新校准后，该智能体在仿真中修订了其实验方案，并在第二次实体运行中成功测得样本的蛋白质浓度，其中人工协助仅限于板转移和现场核查。这些结果共同表明，仿真与实体测量之间的差异能够揭示智能体能力的不足，并可据此指导对科学智能体的后续评估与改进。

---

## 578. DualRepNet: Exploiting Complementary Evidence for Event-Based Tiny Object Detection

**arXiv ID:** 2612.50796 | [PDF](https://arxiv.org/pdf/2612.50796v1)

**作者:** Jaekyeong Choi `[一作]` (Gachon University), Yong Ju Jung `[通讯]` (Gachon University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Convolutional Neural Network` `Image`

事件相机具有高时间分辨率，非常适合检测微型无人机，但仅凭几个像素大小的目标仍难以识别：此类目标留下的外观线索极少，其事件在背景杂波与传感器噪声中呈现碎片化和间歇性。现有方法大多通过损失函数或可学习模块编码目标运动的先验知识，从而将判断哪些事件属于目标的依据隐含地嵌入所学特征之中。作者观察到，目标经过时会在每个位置短时间内产生比通常更多的事件，且其事件倾向于与邻近事件同时出现；基于这些倾向，他们提出了DualRepNet，该方法直接从原始事件中计算两种形式的证据——时间显著性与局部时空一致性——无需任何学习或运动估计。该证据与学习到的特征保持分离，并在编码器和解码器的每一阶段作为特征细化的条件重新注入，同时借助支持关系将相关体素在卷积核范围之外连接起来。在EV-UAV基准数据集上，与PACT相比，DualRepNet将交并比提升了11.3个百分点，误警率降低了65.8%，且参数量更少。

---

## 579. The Optimal Approximation Threshold for Nonnegative DR-Submodular Maximization under Down-closed Convex Constraints

**arXiv ID:** 2612.50790 | [PDF](https://arxiv.org/pdf/2612.50790v1)

**作者:** Shengminjie Chen `[一作]` (State Key Lab of Processors, Institute of Computing Technology, Chinese Academy of Sciences), Jialin Zhang `[通讯]` (State Key Lab of Processors, Institute of Computing Technology, Chinese Academy of Sciences)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文刻画了在单位立方体 [0,1]^n 的任意紧致下闭凸子集上最大化非负、非单调 DR-次模函数的精确最优近似比。在可以访问精确的函数值、梯度以及线性优化预言机的条件下，作者给出了确定性算法和随机化多项复杂度算法，对任意固定的 ε>0 均可达到 χ−ε 的近似比。他们进一步给出了相匹配的困难性结果：即使目标函数是光滑的、约束集是划分矩阵拟阵多面体且允许无限制的的计算量，任何严格优于 χ 的近似比都需要指数多次查询。作者还证明，同一个常数 χ 决定了在矩阵约束和任意固定数量的背包约束下离散非负次模最大化问题的最优近似比，从而将这些不同情形统一在一个紧致的界之下。

---

## 580. Response Fingerprints: Attributing Learned Priors in Inverse Problems

**arXiv ID:** 2612.50786 | [PDF](https://arxiv.org/pdf/2612.50786v1)

**作者:** Moshe Eliasof `[一作]`, Carola-Bibiane Schönlieb `[通讯]`

**关键词:** `Machine Learning` `Restoration` `Super Resolution` `Explainability and Interpretability` `Optimization` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Computed Tomography`

许多用于逆问题的学习先验都能产生同样良好的重建结果，这使得仅凭重建质量很难判断某个输出是由哪个先验生成的。本工作研究求解器的行为在重建结果之外还揭示了其学习先验的哪些信息，具体方法是考察当测量数据被随机扰动时重建结果如何变化。对于将最小二乘数据拟合与学习正则项相结合的求解器，作者证明：在算子与扰动水平已知的小扰动条件下，这些变化的协方差以闭式形式决定了求解器的雅可比矩阵，并识别出正则项在可达子空间上的曲率。基于这一理论结果，他们提出了"响应指纹"（response fingerprint）的概念，通过频带内的中心化能量读取求解器响应的噪声功率谱，从而刻画求解器的特性，该方法适用于任何可微求解器。在包括去噪、去模糊、图像修复、超分辨率、磁共振成像和计算机断层扫描在内的多项任务中，响应指纹成功地区分了仅凭输出难以辨别的学习先验，能够在无需重新训练的情况下迁移到外部先验，并提供了一种无标签的可靠性指标。

---

## 581. Strategic Performance and Stability Filters in Receding-Horizon Games

**arXiv ID:** 2612.50789 | [PDF](https://arxiv.org/pdf/2612.50789v1)

**作者:** Tatiana Tatarenko `[一作]` (TU Darmstadt), Alberto Bemporad `[通讯]` (IMT School for Advanced Studies)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了滚动时域博弈中的稳定性滤波器如何影响参与者偏离所计算均衡的策略激励。在滚动时域博弈中，参与者反复求解有限时域广义纳什均衡，并仅执行其首个动作；稳定性滤波器则被用于以最小方式修改该过程，使得所得闭环系统全局指数稳定。对于稳定的线性被控对象，作者表明偏离激励的关键取决于滤波器的中心位置。当滤波器以未加滤波的滚动时域回路的不动点（即滚动时域稳态）为中心时，偏离所宣布计划的激励消失，且在线性矩阵不等式条件成立的前提下，滤波器会在有限时间内停止干预。偏离已实现轨迹的激励通过闭环遗憾（regret）来量化，作者表明该遗憾在一般情况下可线性增长，但当且仅当闭环收敛到静态博弈的某个均衡时才有界，此时每个参与者选择一个恒定输入并在由此产生的稳态下承担其阶段成本。本文进一步给出了将滤波器中心置于该静态博弈均衡的方法，并给出了在何种条件下终端价格或设定点跟踪成本会使这两个稳态相重合，从而同时保证偏离所宣布计划的激励消失且闭环遗憾有界。

---

## 582. Beyond Transmission Latency: Toward Low-Latency AI-Native ISAC with Efficient Inference

**arXiv ID:** 2612.50757 | [PDF](https://arxiv.org/pdf/2612.50757v1)

**作者:** Qiyang Guo `[一作]` (Xi'an Jiaotong University), Hyundong Shin `[通讯]` (Kyung Hee University)

**关键词:** `Networking and Internet Architecture` `Computational Efficiency` `Optimization` `Transformer` `Sequential`

本文研究了AI赋能的信号处理与决策在通感一体化（ISAC）系统中引入大量额外推理时延、从而威胁实时处理能力这一挑战。作者首先刻画了AI原生ISAC系统的端到端时延模型，并基于该模型讨论了几种具有代表性的低时延设计策略。随后，他们研究了面向低时延信道状态信息（CSI）感知的高效序列建模架构，构建了基于CSI的感知框架，用以分析神经网络架构如何影响推理效率与感知性能。在基于CSI的定位任务上的大量实验表明，与传统Transformer架构相比，基于Mamba的高效序列建模方法能够在不同CSI输入维度下有效降低推理时延，同时保持较高的定位精度，从而实现更优的精度—时延折中。研究结果凸显了低时延模型设计对于在未来6G网络中实现高效、实时的AI原生ISAC系统的重要意义。

---

## 583. Robustness from Execution Structure in Learning-Augmented Non-Clairvoyant Scheduling

**arXiv ID:** 2612.50772 | [PDF](https://arxiv.org/pdf/2612.50772v1)

**作者:** Meiqi Tu `[一作]` (The University of Hong Kong), Max Z. J. Shen `[通讯]` (The University of Hong Kong)

**关键词:** `Machine Learning` `Optimization` `Tabular`

学习增强型非预知调度利用机器学习预测来缩短完成时间，但以往的分析均是针对单个算法来考察一致性与鲁棒性。本文将分析视角转向执行结构本身，刻画那些直接由服务分配上可观测的约束所决定的性能保证，且与预测如何训练或更新无关。针对单机加权完成时间问题，作者引入了"服务包络"（service envelope）的概念，它要求每个作业经权重归一化后的服务量处于最小服务未完成作业的 β ≥ 1 倍以内，并给出了在满足该包络的所有非空闲执行中最小成本与上确界成本的精确值，从而证明了 2√β 这一紧致的统一最坏情形比率。作者进一步比较了嵌套的 floor-boost 类：这类算法的区别在于是否允许对同一作业重复给予优先级提升，还是仅允许一次独占式提升。重复提升仍保持 2√β 的比率，而单次提升则能在每一个实例上保持最小成本，同时对所有 β > 1 严格降低最坏情形比率，将鲁棒性界从 1 + β 收紧为一个渐近于 2√β 的精确比率，并且这两类算法的界均被因果规则所达到（饱和）。在阿里巴巴 PAI 与 Google Borg 真实轨迹上的实验证实，服务包络能够抵御与实际情况不符的机器学习预测，同时将最坏情形下的结构性保证与平均情形成本区分开来。

---

## 584. The Sample Cost of Long Gradient Steps

**arXiv ID:** 2612.50733 | [PDF](https://arxiv.org/pdf/2612.50733v1)

**作者:** Biswa Sengupta `[一作]` `[通讯]` (Independent Researcher), Biswa Sengupta (Independent Researcher)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency`

本文研究了为保留长梯度步的收益所需的最少梯度样本数量，聚焦于具有固定逐样本协方差的凸二次目标函数。作者证明，对于任意 B 个样本的分配方式，其最坏情形终端噪声至少为 σ²S/B 的量级，其中 S ≥ 1 为步长之和。在给定的残差界条件下，他们表明：将各步排序、追加一个单位步长、并按长度分批，在精确算术下当 B ≥ 2(T+1) 时即可达到该量级；而在固定步长之和的前提下重新设计 T 个步长，则可得到一个紧致的常数。具体而言，当 S ≥ 1.257、S = o(T²) 且 B/T → ∞ 时，最优归一化噪声 B𝒱/S 趋于约 0.203632；当 B/T → κ ∈ (1, ∞) 且 S/T → ∞、S = o(T²) 时，该极限值会增大 κ/(κ−1) 倍。作者还证明，在一个旋转后的二次函数上，排序操作即便在双精度更新中也会造成数值失真，同时仍能保持精确的终端乘积，这凸显了基于排序的分批策略在实际数值计算中的局限性。

---

## 585. Undecidability of Colorability for Automatic Graphs and Its Consequences for Separability Problems

**arXiv ID:** 2612.50703 | [PDF](https://arxiv.org/pdf/2612.50703v1)

**作者:** Pablo Barceló `[一作]` (Institute for Mathematical and Computational Engineering, Pontifical Catholic University of Chile), Rémi Morvan `[通讯]` (University of Lille)

**关键词:** `Formal Languages and Automata Theory` `Graph`

本文研究了以下问题的可判定性：对于自动图（一种可能是无限的图，其顶点集为有限词的正规语言、其边关系由同步有限自动机识别），能否用有限种颜色进行正常着色，以及要求每个颜色类本身也是正规语言这一更强变体。作者证明了这两个问题都是不可判定的，并进一步表明，存在正规二着色的自动图与具有无限色数的自动图之间不存在递归可分离性。由于自动图的正规着色对应于自动关系的可识别分离子，这导出了"两个自动关系能否被一个可识别关系（即有限个正规语言的乘积之并）分离"这一问题的不可判定性，从而证实了近期文献中提出的一个猜想。作为另一项推论，可见下推语言的正规可分性问题——已知在一般情况下是不可判定的——即使将自动机限制为仅由单个下推阶段后接单个弹出阶段构成的运行，仍然是不可判定的。

---

## 586. COVE: Concept Vocabulary Evolution for Streaming Continual Visual Instruction Tuning

**arXiv ID:** 2612.50699 | [PDF](https://arxiv.org/pdf/2612.50699v1)

**作者:** Zixin Tong `[一作]` (Wenzhou-Kean University), Yang Li `[通讯]` (The Chinese University of Hong Kong (Shenzhen))

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Computational Efficiency` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality` `Sequential`

本文研究了流式场景下的持续视觉指令微调（CVIT）所面临的挑战：在该场景中，异构的视觉-语言数据以交错且动态演化的分布形式到来，使得现有的网络扩展策略难以随时间匹配不断变化的适应需求。作者提出了概念词表演化方法（COVE），将持续适应过程组织为一个不断演化的词表：每个输入样本都在已积累的词表上进行分解，当历史单元足以充分表征该样本时，选择性地对其进行精炼复用；而当现有容量不足时，则由重构残差驱动新单元的发现。大量实验表明，与现有方法相比，COVE 提升了持续学习性能并显著缓解了灾难性遗忘。进一步的分析显示，所学词表随数据流的动态需求不断演化，证实了该机制能够随时间调整其容量分配。

---

## 587. Which Response Should We Label? Evaluating Best-of-$N$ Across Generation Budgets

**arXiv ID:** 2612.50684 | [PDF](https://arxiv.org/pdf/2612.50684v1)

**作者:** Kang Liu `[一作]` (Xi'an Jiaotong University), Zhan Sun `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Data-Centric Learning` `Large Language Model` `Text` `Benchmark`

本文研究在验证过程需要昂贵人工判断的条件下，如何高效评估 Best-of-N 推理准确率随候选数量 N 的增长规律。针对每个问题给定的候选排序池，作者提出了一种选择单个待验证回复的策略，使得同一组标注即可准确估计完整的"准确率—预算"曲线。该方法利用各排序位置在不同预算下的胜出概率，在标注开始前设定固定的验证概率，随后对观测到的标签或预测残差进行重加权以实现无偏估计。在仅使用排序信息、标签为二值的总体模型中，作者证明该主动验证策略可将达到给定最坏情形逐预算方差所需的标注数量从候选池规模的线性量级降至对数量级，并且即使对于自适应策略也证明了相匹配的下界。作者进一步设计了一种在对数量级的子集规模上预计算的 Best-of-k 选择规则混合方案，达到了最优的对数速率。在数学推理和新闻摘要任务上的实验表明，在相同标注成本下，该方法相较于均匀验证策略取得了显著的精度提升。

---

## 588. Rate-Aware True-Time-Delay Design for Wideband Line-of-Sight MIMO

**arXiv ID:** 2612.50680 | [PDF](https://arxiv.org/pdf/2612.50680v1)

**作者:** Alireza Shokrani `[一作]` (Sharif University of Technology), Mohammad H. Yassaee `[通讯]` (Sharif University of Technology)

**关键词:** `Information Theory` `Optimization` `Physics Related`

在宽带视距MIMO链路中，空间宽带效应会引入流间干扰，从而降低系统性能。为解决该问题，本文在按子带施加固定预编码与合并的框架下，为收发两端阵列设计了速率感知的逐天线真时延方案。该方法利用频谱效率的二阶展开获得凹二次目标函数，其无约束最大化点可通过求解一个线性方程组得到，从而给出闭式解。数值结果表明，与传统的时延扩展最小化方法相比，所提方案可获得显著的频谱效率增益，且在子带数目较少时提升尤为明显，而对解进行迭代优化仅能带来微弱的额外增益。

---

## 589. Credit Assignment When Rollouts Share a Prefix

**arXiv ID:** 2612.50673 | [PDF](https://arxiv.org/pdf/2612.50673v1)

**作者:** Hyunsung Lee `[一作]` `[通讯]`, Hyunsung Lee

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

本文研究了滚动采样（rollout sampling）中的共享前缀如何影响组相对策略优化（GRPO）中的信用分配。作者研究了固定的滚动树结构，发现在对组均值做减法之后，若某个抽样结果被 G 个回答中的 n 个回答共享，那么与独立采样相比，它仅保留其期望信用的 (G−n)/(G−1)；他们进一步表明，当其他回答仍然存在时，将该共享抽样的后代从基线中排除即可恢复缺失的信用。当使用组标准差进行归一化时，即使对于二元奖励，修正后的更新也不能保证是一个梯度，因此作者推导出一个目标函数，使其在每个非共享词元上都能保留标准化后的信用。在冻结语言模型的实验中，通过调整两个起点的加权方式，可将投影更新从独立参考值的 0.424 提升至 0.584，与理论预测的 3/7 和 4/7 高度吻合。在训练过程中，该修正改变了策略移动的幅度，但并未带来相对于基线的准确率提升。

---

## 590. Agreement Is Not Enough: Model-Refined Segmentation Benchmarks Can Favor the Refiner's Family

**arXiv ID:** 2612.50800 | [PDF](https://arxiv.org/pdf/2612.50800v1)

**作者:** Lian Duan `[一作]` (The University of Texas MD Anderson Cancer Center), Jingwei Duan `[通讯]` (The University of Texas MD Anderson Cancer Center)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Object Detection` `Data-Centric Learning` `Image` `Benchmark`

本文质疑了一种普遍假设：当基础模型修正视觉基准的标签、使其与审慎的人工标注更为一致时，模型排名所发生的变化应被解读为"纠正"。作者表明，一个基准可以在更接近审慎标注的同时，仍然偏袒对其进行修正的那个模型所属的家族。该研究以COCO为对象——它曾被修正过两次，一次由人工标注者完成（Sama-COCO），一次借助SAM完成（COCO-ReM）——发现两种修正都能使COCO的掩码更接近独立标注的LVIS掩码，但只有人工修正同时使模型排名更接近LVIS的排名。基于SAM的修正消除了原始COCO标签相对于LVIS的全部12处排名反转，却又引入了13处新的反转，且这些反转全部有利于SAM的"亲属"模型：与SAM同族的模型在LVIS下平均落后于COCO训练的检测器2.8 AP，但在COCO-ReM下反而领先1.7 AP，而被修正后的掩码所排除的像素——主要位于空洞、遮挡物和物体轮廓处——解释了这一变化的92%。此外，当由另一个模型来修正同样的标签时，获益最多的是它自己的亲属；而不含SAM权重的网络通过在SAM修正后的掩码上训练而获得了优势，尽管其在COCO-ReM下的增益中有一半以上在LVIS下无法保持。作者据此得出结论：基准会奖励与其标注惯例相同的模型，而用某个模型来修正标签，只会把这种优势从一个家族转移到另一个家族，而非将其消除；因此建议修正后的基准应标明其所使用的工具，并且涉及该工具"亲属"模型的比较应在独立标注的标签上加以验证。

---

## 591. FRAC: Global-Local Evidence Fusion With Relation-Aware Signed Residual Correction for Low-Altitude Referring Remote Sensing Image Segmentation

**arXiv ID:** 2612.50793 | [PDF](https://arxiv.org/pdf/2612.50793v1)

**作者:** Huaiyuan Peng `[一作]` (Lanzhou University), Wenjun Ma `[通讯]` (Lanzhou University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Object Detection` `Image` `Benchmark`

低空无人机影像的遥感图像分割既需要场景级的语义判别能力，又需要在小目标、倾斜视角和杂乱背景条件下实现精细的边界刻画；然而整图推理会模糊小目标轮廓，而基于裁剪的推理又存在上下文漂移风险，即便是空间自适应的全局—局部融合方法也仅停留在逐点凸组合的层面，无法纠正所有预测均落在决策阈值错误一侧的共性问题。针对上述局限，作者提出了FRAC（带关系感知校正的融合，Fusion with Relation-Aware Correction）这一两阶段框架，通过将全局—局部证据整合与残差误差校正解耦，仅向冻结的基础模型增加137万参数。在第一阶段，自适应证据融合模块在由预测引导的感兴趣区域内复用裁剪视觉特征，生成三种语义条件化的掩码假设，并通过逐像素加权与多层级接受门控将其与整图预测相结合，从而产生可靠的全局锚点。第二阶段引入关系感知的带符号残差校正机制，编码相对于锚点的偏差以及方向性和候选间的绝对冲突信息，预测经门控的带符号logit空间更新，以实现双向的前景恢复与假阳性抑制。在DRSeg和RIS-LAD基准上，FRAC取得了最优结果：在DRSeg上广义交并比（IoU）达79.82%、累积IoU达76.88%；在RIS-LAD上平均IoU达55.04%、总体IoU达58.41%。与相匹配的全局基线相比，FRAC在相应基准上将实例级IoU分别提升了2.10%和2.49%，并在IoU阈值为0.9的条件下将精确率分别提高了7.26%和10.72%。

---

## 592. Tracking Between Frames: High-Rate On-Chip Motion Priors for Visual Odometry

**arXiv ID:** 2612.50785 | [PDF](https://arxiv.org/pdf/2612.50785v1)

**作者:** Bharghav Kota `[一作]` (ETH Zurich), Yulia Sandamirskaya `[通讯]` (ZHAW Zurich University of Applied Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Pose Estimation` `Computational Efficiency` `Optical Flow` `Simultaneous Localization and Mapping` `Image` `Video` `Benchmark`

鲁棒的相机跟踪是任何感知系统的核心基础能力。KLT（Kanade-Lucas-Tomasi）特征跟踪因其计算开销低、易于并行化，已成为商用计算机视觉系统的标准方案，但由于需要良好的初始化，它在帧间位移较大时仍然十分脆弱。提高帧率可以缓解这一问题，但会增加功耗和带宽开销。SynSense Aeveon 是一款图像传感器，它通过片上小波编码压缩其 VGA 视频流，帧内周期可配置，帧率最高可达 1000 fps，从而降低了高帧率采集的成本，并为每一帧的每个 8×8 块生成一个运动矢量。作者提出了 Aeveon-VOCA，一种编解码器感知的视觉里程计系统，它将原本为 H.264 运动矢量设计的 VOCA 扩展到利用这些芯片级运动矢量进行高速跟踪。他们表明，这些高帧率运动矢量可使 KLT 特征跟踪器在传感器完整帧率下跟踪运动，同时解码的帧数减少 50 倍。为评估跟踪性能，作者使用 Aeveon 录制了首个手持式高帧率双目视觉里程计数据集，其中包含具有挑战性的高速运动以及动作捕捉提供的真值。在 20 fps 下，Aeveon-VOCA 完成了 76% 的序列，完成率为编解码器感知 VOCA 的 1.6 倍、无先验 KLT 跟踪的 2.7 倍；同时，它在单台笔记本电脑的单个 CPU 核心上实时运行时，性能与 100 fps 下的 KLT 跟踪相当，而解码帧数减少 5 倍、计算量减少 3.3 倍。

---

## 593. Can Semantic Variables Run Without the Original Network? Certificates and Complexity for Executable High-Level Programs

**arXiv ID:** 2612.50710 | [PDF](https://arxiv.org/pdf/2612.50710v1)

**作者:** Xin Zhang `[一作]` (Texas Tech University), Victor S. Sheng `[通讯]` (Texas Tech University)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

由神经网络导出的变量常被用于解释、监测和调控模型行为，但它们可能遗漏下游计算所需的信息，从而导致悄无声息地得出错误结论。本文提出一种更严格的检验方法：一个仅使用给定语义变量的高层程序，必须在不依赖原始网络的情况下执行，并忠实地重现其状态转移和指定输出。作者研究了应添加哪些辅助变量以及如何合成更新程序，并指出新增一个变量可能使原先充分的变量选择失效。他们给出了一个可验证的条件，可从依赖图中导出唯一的最小变量选择，并证明即使在系统仅为有限表的情形下，寻找这样的最小选择一般也是NP困难的。当检验失败时，一个证书会指明失败是源于信息缺失还是程序类的表达能力局限，而验证该证书只需少量网络评估。在实验中，十个训练得到的多项式网络中有七个以精确程序通过了检验，三个被拒绝。在GPT-2和SmolLM2语言模型上，尽管最后一次归一化之前的logit差与输出logit差之间的相关性超过0.97，前者仍未通过检验，这表明仅有高相关性并不能保证某个变量集足以进行精确的程序合成。

---

## 594. PoseAdapt: Pose-Conditioned Action Policy Learning with Test-Time Adaptation for Robotic Manipulation

**arXiv ID:** 2612.50682 | [PDF](https://arxiv.org/pdf/2612.50682v1)

**作者:** Jian Liu `[一作]` (Singapore University of Technology and Design), Na Zhao `[通讯]` (Singapore University of Technology and Design)

**关键词:** `Robotics` `Pose Estimation` `Domain Adaptation` `Robotic Intelligence` `Optimization` `Point Cloud` `Multimodality`

本文针对机器人操作中模仿学习的局限性——即几何引导不足以及对分布偏移的鲁棒性较差——提出了PoseAdapt，一种以位姿为条件、具备测试时自适应能力的视觉运动策略。作者观察到，现有的三维视觉运动策略通常直接从当前场景点云生成动作块，而缺乏能够刻画机器人与目标物体之间全局几何关系的、显式的操作相关条件，这可能导致局部合理的预测产生全局不稳定的动作轨迹；此外，真实世界示教数据的采集成本高昂，使得训练数据往往仅覆盖狭窄的机器人-物体构型范围，进而在分布外评估时出现显著的性能下降。为解决这些问题，PoseAdapt估计以物体为中心的六自由度位姿，作为一种稀疏但关键的几何表示，并将其作为显式条件注入视觉运动策略，从而提供关于在哪里进行操作的任务相关引导，促进几何感知的动作生成；同时，该策略在部署过程中通过测试时优化进行在线自适应，以适应未见过的机器人-物体构型和环境变化。作者报告称，大量基准测试和真实世界机器人操作实验表明该方法在动作生成的准确性与鲁棒性方面有所提升，但摘要中并未指明具体的评价指标、基线方法或量化的性能提升幅度。

---

## 595. Pseudo-Label Reliability Is Not Supervision Value: Multi-Source Consistency and Decision-Boundary Effects in Graph Semi-Supervised Learning

**arXiv ID:** 2612.50765 | [PDF](https://arxiv.org/pdf/2612.50765v1)

**作者:** Long Wang `[一作]` `[通讯]`, Long Wang

**关键词:** `Machine Learning` `Classification` `Data-Centric Learning` `Graph Neural Network` `Graph`

本文对图半监督学习中的一项基本假设提出质疑，即多源一致性过滤器带来的更高伪标签可靠性会转化为更大的监督价值。作者在 PubMed、Cora 和 CiteSeer 三个数据集上以八个随机种子对 DiPat 进行评估，发现尽管原始 DiPat 相比仅使用训练集监督可将测试准确率提升 2.44–3.39 个百分点，但通过无标签邻域支持门控移除 20% 的一致性节点并未能超越原始方法；而一个能够移除高置信错误一致性节点的“神谕”过滤器则分别在三个数据集上带来 +2.91、+2.07 和 +1.10 个百分点的增益。对错误一致性节点进行重标签同样无法解决问题：在固定子集上，伪标签与真实标签在全部八个种子下均降低测试准确率，而二者的对称混合却在 Cora 和 CiteSeer 上反转了均值符号，这一现象通过精确的损失分解可追溯到一个逐点等同于零间隔 log-cosh 目标的成对对数比项。等预算的间隔扫描实验表明，最优目标间隔依赖于节点分组——第二候选预测与真实标签相符的一致性错误节点偏好接近决策边界的间隔，而高置信正确的共识节点则偏好较大的正间隔，并在间隔接近零时遭受急剧损失；同时，无标签的部署桥接方案仍未解决该问题，基于探针的过滤、软加权、Dual Mixed 以及选择性 Top-2 间隔为 2 的试点方案均产生负向或统计上不显著的准确率变化。总体结论是，监督价值由节点相对于决策边界的位置所决定，而不仅仅取决于伪标签的正确性。

---

## 596. Measuring and Improving Linguistic Competence in Minority Languages: A Case Study for Basque

**arXiv ID:** 2612.50701 | [PDF](https://arxiv.org/pdf/2612.50701v1)

**作者:** Jon F. Apaolaza `[一作]` (HiTZ Center - Ixa, University of the Basque Country), Mikel Artetxe `[通讯]` (HiTZ Center - Ixa, University of the Basque Country)

**关键词:** `Computation and Language` `Data-Centric Learning` `Generation` `Classification` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本文聚焦于在少数语言情境下衡量并提升大语言模型（LLM）语言能力这一难题，并以巴斯克语为案例研究——在该语言中，频繁出现的非标准用法会污染训练数据，从而削弱标准基准构建方法的有效性。作者提出了巴斯克语可接受性测试（Basque Acceptability Test, BAT），这是一个源自官方语言能力资源的高质量语言能力基准，并给出了评估基座模型与指令微调模型生成式语言能力的稳健方法。实验结果表明，指令后训练通常会损害语言能力，为此作者提出使用高质量数据进行继续预训练作为补救方案。此外，作者还发现：通用基准上的表现并不能可靠地作为生成式语言能力的代理指标；生成式能力与判别式能力刻画了模型行为的不同侧面；而推理能力的提升主要在专有（闭源）模型上改善了判别式能力。

---

## 597. Optimal Segment-to-Segment Guarding in Simple Polygons

**arXiv ID:** 2612.50687 | [PDF](https://arxiv.org/pdf/2612.50687v1)

**作者:** Arash Vaezi `[一作]` (Institute for Research in Fundamental Sciences), Alireza Zarei `[通讯]` (Sharif University of Technology)

**关键词:** `Computational Geometry` `Optimization`

本文研究了简单多边形中的段到段守卫问题，其中可见性本质上是连续的，可能不存在有限的离散化。作者引入了有界直径比（DR）作为刻画简单多边形在段可见性意义下宽度不平衡程度的结构度量，并证明多项式有界的直径比是保证段可见性存在有限多项式规模离散化的充分条件。具体而言，当 DR = poly(n)（其中 n 为多边形 P 的复杂度）时，可以在一个段上选取有限且最优的守卫集合以覆盖另一个段。作者进一步给出了匹配的下界，表明该多项式有界性条件在某些情况下是保证有限多项式规模输出集合所必需的，从而确立了该条件在一般情况下是紧的。

---

## 598. LaMPlace: Learning to Optimize Cross-Stage Metrics in Macro Placement

**arXiv ID:** 2612.50688 | [PDF](https://arxiv.org/pdf/2612.50688v1)

**作者:** Zijie Geng `[一作]` (MoE Key Laboratory of Brain-inspired Intelligent Perception and Cognition, University of Science and Technology of China), Feng Wu `[通讯]` (MoE Key Laboratory of Brain-inspired Intelligent Perception and Cognition, University of Science and Technology of China)

**关键词:** `Machine Learning` `Optimization` `Image` `Graph` `Benchmark`

机器学习技术在芯片设计的宏单元布局中已展现出良好前景，但现有方法往往只优化当前布局阶段可获得的中间代理指标，而非诸如时序性能等能够反映最终芯片质量的跨阶段指标，这主要是因为评估布局后阶段的计算开销巨大，难以用于在线优化。这种目标错位可能导致优化结果无法转化为实际性能提升，甚至引发严重的制造问题。为解决这一问题，作者提出了LaMPlace，该方法利用离线数据训练一个预测器以估计跨阶段指标，并借助该预测器生成掩码——一种像素级特征图，用于量化将宏单元放置于芯片各网格位置对设计指标的影响——从而充当快速评估器，使布局决策由跨阶段指标而非中间指标来引导。在常用基准上的实验表明，LaMPlace在多项关键设计指标上显著提升了芯片质量，平均改善达9.6%，其中在反映最终时序性能的两项重要跨阶段指标上，WNS和TNS分别取得了43.0%和30.4%的显著增益。

---

## 599. Old Ideas, New Authors: Agent-Tuned Grasp Programs Rival Learned Models

**arXiv ID:** 2612.50692 | [PDF](https://arxiv.org/pdf/2612.50692v1)

**作者:** Srinivas Kantha Reddy `[一作]` (University of Minnesota Twin Cities), Karthik Desingh `[通讯]` (University of Minnesota Twin Cities)

**关键词:** `Robotics` `Robotic Intelligence` `AI Code Assistant` `Optimization` `Object Detection` `Agentic AI` `Large Language Model` `Point Cloud` `Benchmark`

本文研究了该领域从基于几何的抓取候选生成转向基于学习的方法，究竟反映了学习方法的内在优越性，还是仅仅源于人们对基于几何方法投入的工程努力不足——而这种投入的成本正被编码智能体大幅降低。作者将启发式代码视为搜索空间，将编码智能体视为优化器，由此生成了 GraspProg：一个将超二次曲面部件拟合到物体点云、并在这些部件上对反向（对置）抓取进行排序的抓取程序，其中不含任何神经网络，仅有约140个经调优的参数，且保持人类可读、可编辑。GraspProg 的表现匹敌或超过了当前最优的学习方法 GraspGen：在 GraspGen 自身的验证物体上，它在完整点云条件下表现更优，在单视角点云条件下与之持平；而在 ACRONYM 基准上（两种方法均未在其上训练或调优），它在两方面均表现更优。在仿真杂乱场景抓取任务（FetchBench）中，GraspProg 的任务成功率为 58.0%，GraspGen 为 53.4%；而在真实机器人上跨 25 次摆放的实验中，两种方法不相上下。对 GraspGen 的探究揭示，其平均分数掩盖了两种行为：其可行抓取点停在距物体质心约 0.35 米处，且其在对称物体上的最佳抓取会偏向由输入朝向决定的一侧。同样的智能体驱动方法被应用于第二个任务——超二次曲面分解，智能体编写的程序 SuperQProg 取得了比当前最优学习方法 SuperFlex 更高的精度（IoU 0.843 对 0.718）。作者据此得出结论：智能体编写的程序现已构成一个强有力的基线，学习方法必须证明其能够明显超越它。

---

## 600. Pareto Optimization with Agents: A Comparison of Reward Representations in Two Materials Design Tasks

**arXiv ID:** 2612.50677 | [PDF](https://arxiv.org/pdf/2612.50677v1)

**作者:** Satanu Ghosh `[一作]` (University of New Hampshire), Samuel Carton `[通讯]` (University of New Hampshire)

**关键词:** `Machine Learning` `Optimization` `Drug Discovery` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文研究了何种形式的反馈能够最有效地引导基于大语言模型（LLM）的"生成器—评估器"智能体工作流在多目标优化问题中探索帕累托前沿。作者在两项结构迥异的材料设计任务上比较了四种奖励表示形式——标量化分数、多目标分数向量、由LLM撰写的文本反馈以及向量与文本的组合：一是包含8个目标的BCC/B2高温合金设计，二是基于PMO基准构建、包含4—6个目标的多目标分子设计，每项任务的预算均为1000次真实函数调用（oracle调用）。在所有设置下，多目标反馈均优于标量化反馈，其中多变量分数向量成为最稳定的选择，不过最优反馈类型会随LLM骨干模型和具体任务的不同而变化。此外，在全部合金实验以及24项分子设计实验中的23项里，LLM智能体所取得的超体积（hypervolume）均高于演化算法基线NSGA-II、NSGA-III和KGB-DMOEA，显示出具备帕累托感知能力的智能体工作流在自主科学发现方面的潜力。

---

## 601. A Simple Walk for Algorithmic Kadison--Singer

**arXiv ID:** 2612.50729 | [PDF](https://arxiv.org/pdf/2612.50729v1)

**作者:** Nikhil Bansal `[一作]` `[通讯]` (University of Michigan), Nikhil Bansal (University of Michigan)

**关键词:** `Discrete Mathematics` `Optimization`

本文针对 Kadison–Singer 问题给出了一个简单的确定性多项式时间算法，该算法由 Astra 6.3 发现。给定向量 \(v_1, \dots, v_n\) 满足 \(\sum_i v_i v_i^* = I\) 且 \(\|v_i\|^2 \le \varepsilon\)，该算法能够找到符号 \(y_i \in \{\pm 1\}\)，使得 \(\|\sum_i y_i v_i v_i^*\| < 5\sqrt{\varepsilon}\)。更一般地，对于秩为 \(r\) 的矩阵，该算法可给出界 \(5\sqrt{\varepsilon \log_2(2r)}\)。该算法通过在分数着色上进行随机游走来运作，其分析仅依赖于基本的微积分和一个迹论证。

---

## 602. Story Visualization with Object-State Tracking and Cross-Page Verb Contrasts

**arXiv ID:** 2612.50769 | [PDF](https://arxiv.org/pdf/2612.50769v1)

**作者:** Xiyang Zhang `[一作]` (Harbin Institute of Technology), Hongzhi Wang `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Object Tracking` `Prompt Engineering` `Contrastive Learning` `Image` `Text` `Multimodality` `Sequential`

本文探讨故事可视化这一挑战，即需将一段句子序列转化为一系列插图，其中句子很少明确规定每幅图应呈现什么内容，因为事件可能保持、改变或反转物体的状态，而角色在相似情境中也可能做出不同行为。作者注意到，现有生成器通过复用特征、草图或人物肖像来保持外观一致性，但这样做存在风险：被复用的历史信息可能将过时的物体状态延续下去；同时，即使两幅图都偏向同一动作，整体页面匹配仍可能成功。因此他们提出两个问题：其一，当两个从不同初始状态出发的故事应当收敛到相同的物体状态时该如何处理；其二，如何描绘每一页的动作。针对第一个问题，他们仅在事件涉及某物体时才更新其状态，并在生成过程中将预测状态与其相反状态进行对比；针对第二个问题，他们提出跨页动词对比（CPVC）方法，用以修正视觉参考和提示文本。作者报告称，在成对故事的实验中，这种局部更新方式比重新读取完整历史能选出更多具有预期姿态和状态的图像；而在完整书籍中，CPVC 提升了页面与动作的匹配度。

---

## 603. PURGE: Extreme MoE Pruning via Joint Reconstruction with Functional Token Weighting

**arXiv ID:** 2612.50731 | [PDF](https://arxiv.org/pdf/2612.50731v1)

**作者:** Ruslan Berdichevsky `[一作]`, Roei Zigelman `[通讯]`

**关键词:** `Computation and Language` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

在大型语言模型中，稀疏专家混合（mixture-of-experts）架构将主要瓶颈从计算转移到了内存，尽管专家剪枝可以缓解这一问题，但存在损害精度和泛化能力的风险。作者提出了PURGE——一种由重构驱动的方法，用于联合选择待剪枝的专家，其设计充分考虑了剪枝后出现的原生重路由（native rerouting）与门控重归一化（gate renormalization）。对于每一层，PURGE求解一个流式二次代理目标的凸松弛问题，该目标在删除单个和成对专家时是精确的，每个token仅需额外的两次专家评估，随后可在原生重路由条件下通过贪心交换对选择结果进行细化。该重构目标支持功能化的token加权，使每个token对损失的贡献取决于其在回答中所扮演的角色；作者利用这一点在推理token与答案token之间平衡重构，并强化对推理转折位置的重视。在极端剪枝条件下，PURGE在平均任务保持能力上优于所评估的基线方法，且无需任何重新训练。

---

## 604. Goéland: A Concurrent, Certifying, and Complete Tableau-Based First-Order Theorem Prover

**arXiv ID:** 2612.50718 | [PDF](https://arxiv.org/pdf/2612.50718v1)

**作者:** Julie Cailler `[一作]`, Johann Rosain `[通讯]`

**关键词:** `Logic in Computer Science`

自由变量 tableaux 为一阶公式的自动推理提供了一个自然的框架，但急于关闭分支（eager branch closure）会引入一个根本性的完全性问题：对多条分支上共享的变量进行实例化，可能会阻碍其余分支的关闭。作者提出了 Goéland——一个基于破坏式（destructive）tableaux 搜索过程的并发、可认证一阶定理证明器，其中各分支被独立地探索，并通过一种一致性（agreement）机制交换候选关闭代换；嵌套的一致性层负责协调这些代换，而回溯与对失败候选的记录则使得系统能够从不相容的实例化中恢复。该非单调过程的完全性得到了形式化证明，其方法是基于量词规则应用的迭代加深，以及在到参考关闭 tableaux 的映射上定义良基序，从而直接应对急于关闭问题，而无需额外的全局关闭过程。其实现使用 Go 语言编写，采用通过通道通信的轻量级并发进程，并支持面向理论的演绎（deduction modulo theory）、等词推理以及 rank-1 多态性等扩展。证明重构与去 Skolem 化（deskolemization）可将自由变量 tableaux 证明转换为 sequent calculus 证明，Goéland 由此生成可独立检验的证明证书，支持 Rocq、Lambdapi 和 SC-TPTP，从而将并发证明搜索、完全搜索策略与可验证的证明输出结合起来。

---

## 605. Encoding Is Not Control: Which System-Prompt Rules Do Hybrid LLMs Read from Their Recurrent State?

**arXiv ID:** 2612.50760 | [PDF](https://arxiv.org/pdf/2612.50760v1)

**作者:** Ariste Yougbaré `[一作]`, Eric Kambiré `[通讯]`

**关键词:** `Computation and Language` `Explainability and Interpretability` `Computational Efficiency` `Recurrent Neural Network` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文研究了混合语言模型（即仅在少数注意力层中维护KV缓存、而将其余上下文摘要压缩进一个固定大小的循环状态中的模型）究竟是从循环状态还是从注意力缓存中读取系统提示规则。作者提出了一种因子化的位置对齐缓存手术方法，其中循环状态与注意力KV缓存分别独立地取自包含目标规则、中性规则或相反规则的上下文，并利用交互对比来区分四种情形：循环状态主导、KV缓存主导、协同以及冗余。在对来自四家开发者的七种混合模型进行的测试中，他们发现语言规则在Qwen3.5-4B和9B中呈循环状态主导，在2B以及OLMo-Hybrid和Nemotron中呈协同模式，而在Granite中呈KV缓存主导；在Qwen3.5-4B中，当系统提示可见时，循环栈后四分之一部分中的八到十六个注意力头对于语言行为既必要又充分。大小写、字面前缀和被指令设定的人格角色则仅从KV缓存中读取，或与循环状态共同读取；在全部四个被探测的模型上，对循环状态施加的线性探针能够以100%的准确率解码出所请求的语言，包括对未见过的改写和否定形式，其中也包括从KV缓存中读取语言的Granite，这表明在状态中的编码并不等同于对行为的控制。在150条System-IFEval提示上，仅保留循环状态时模型表现与中性提示相差不到两个百分点，而仅保留KV缓存时能够恢复完整模型所满足提示的44%至84%。据此，作者得出结论：就缓存设计而言，系统提示规则必须固定保留在混合模型的注意力KV缓存中，而提示的其余部分则不必如此保留。

---

## 606. Beyond First-Success Stopping: Unbiased Estimation of Pass@k Curves

**arXiv ID:** 2612.50708 | [PDF](https://arxiv.org/pdf/2612.50708v1)

**作者:** Jinchen Guan `[一作]` (Fudan University), Kangcheng Deng `[通讯]` (Fudan University)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Large Language Model` `Text` `Benchmark`

重复采样能够显著提升大语言模型在推理和编程任务上的表现，但通过 pass@k 曲线来衡量这些增益往往需要数百万次生成：从拟合分布中进行外推会带来偏差风险，而在首次成功处停止虽能保持无偏性，却会为每道未解问题耗尽采样预算。本文追问：能否在不使曲线上任一点产生偏差的前提下，提前终止部分采样运行？为此提出了 SeqPass 方法，它既可以在首次成功之后继续采样，也可以在尚未观察到成功时提前停止。作者证明了一个端点覆盖定理（Endpoint Coverage theorem），给出了即使部分首次成功时刻不可观测、估计仍然无偏的充分条件；该保证对每道问题以及直至给定采样上限的所有 k 均成立，且与用于分配尝试次数的先验无关。他们进一步量化了在成功之后继续采样如何降低方差，并在成功事件稀少的情形下推导出非负无偏估计的紧致方差下界。在复现来自 58 个公开数据集的 2530 万次尝试的实验中，均匀先验策略（U4）很少仅因失败而提前停止，并且在期望尝试预算相同的条件下，相比截断式动态 beta-二项基线，将曲线 RMSE 中位数降低了 64.6%。

---

## 607. More Than Meets the Eye: Measuring Logical Reasoning Beyond a Single Accuracy

**arXiv ID:** 2612.50908 | [PDF](https://arxiv.org/pdf/2612.50908v1)

**作者:** Xingyi Li `[一作]` (University of the Chinese Academy of Sciences), Wenhao Wang `[通讯]` (Vast Intelligence Lab)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Large Language Model` `Text` `Benchmark`

尽管大语言模型在现有逻辑推理基准测试中已取得较高准确率，但给出正确答案并不必然意味着模型能够可靠地识别并回应问题背后的逻辑关系。为弥补这一局限，作者提出了 ReliLogic——一个基于命题逻辑蕴含问题的行为可靠性评估框架，该框架包含一个由四种逻辑等价形式构成的表征集（Representation Set），以及一个通过保逻辑干预与改逻辑干预构建的干预集（Intervention Set）。除最终准确率之外，ReliLogic 还评估跨表征可靠性、选择性逻辑响应性以及实例级预测稳定性，从而从模型行为的角度更全面地刻画逻辑推理能力。作者在 74 种语言模型配置上开展评估，揭示了多种无法由准确率单独反映的失效模式，表明将准确率作为唯一指标可能掩盖模型在处理逻辑结构方面的重要缺陷。

---

## 608. SWE-Steer: Evaluating Agent Correction from Error-State Software Engineering Sessions

**arXiv ID:** 2612.50907 | [PDF](https://arxiv.org/pdf/2612.50907v1)

**作者:** Fang Niu `[一作]`, Zeyu Zheng `[通讯]`

**关键词:** `Software Engineering` `AI Code Assistant` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

现有的软件工程基准几乎完全从干净的初始环境出发评估编码智能体，而未衡量智能体在真实偏离状态下——部分编辑、构建失败以及失败的长程尝试所遗留的基于错误假设的冗长轨迹——的恢复能力。为填补这一空白，作者提出了 SWE-Steer，这是一个包含 164 个任务的基准，源自 GPT-6.1 Sol 在四个长程基准（E2E-SWE、SWEeper-Bench、SWE-Refactor-Bench 和 DeepSWE）中的 82 个真实求解失败案例；每个失败案例都在完全相同的失败后状态下于两种条件下进行评估：无引导纠正，要求智能体从偏离的工作区和先前会话中自主诊断故障；以及反馈引导纠正，在此基础上补充简洁的、已观察到的行为差异信息。在 13 个前沿模型和 6 种智能体框架共计 13,940 次 rollout（在 Claude Code 下剖析了 149 万次工具调用）的实验中，无引导纠正表现出极高的难度，在 Claude Code 下的成功率仅为 4.9% 至 38.8%，且同族的 GPT-6.1 Sol 仅能恢复其自身失败的 9.5%。Gemini 4 Neon 以 52.3% 的 Pass@1 和 55.5% 的 Pass@4 位居总体首位，而 DeepSeek V4.1-Flash 从 38.0% 的 Pass@1 提升至 51.8% 的 Pass@4，增益显著。提供观察到的反馈使每个模型提升 +27.4 至 +43.8 个百分点（达到 44.5%–66.2%），回退率低至 1.8%，同时将中位 token 消耗削减最多 57%。跨框架的扫描实验保持了顶级模型的排名顺序，但揭示出不同脚手架之间在计算与推理成本上存在数量级差异。

---

## 609. Euclidean Tree Covers: Sparse Cover and Assouad-Nagata Dimension

**arXiv ID:** 2612.50895 | [PDF](https://arxiv.org/pdf/2612.50895v1)

**作者:** Yu Chen `[一作]` (National University of Singapore), Hangyu Xu `[通讯]` (University of Science and Technology of China)

**关键词:** `Data Structures and Algorithms`

本文研究了在欧几里得空间 $\mathbb{R}^d$ 的有限子集的常数失真树覆盖中所需树的最小数量，弥合了此前已知的 $\mathbb{R}^3$ 中 3 棵树下界与 $\mathbb{R}^d$ 中 $d+1$ 棵树上界之间长期存在的差距。作者证明，$d$ 正是近似 $\mathbb{R}^d$ 中每个有限子集的所有成对距离至常数因子所需的树的最小数量。对于上界，其方法是将网格递归地三等分为若干块，并通过共享的角点（称为"门"）将相邻的块连接起来。对于下界，作者证明：若每个有限度量空间可被 $k$ 棵失真为 $\alpha$ 的树所覆盖，则在每个半径 $r > 0$ 下，该空间也存在一个 $(k+1)$-稀疏覆盖，其最大部分直径为 $O_{k,\alpha}(r)$。这一结果以相差一个紧的加法误差一的形式，用 Assouad–Nagata 维数刻画了常数伸缩树覆盖的最小规模。

---

## 610. Free a Few, Lock the Rest: Fast Rescheduling under Dense Plant Rules with LLM-Written Selectors

**arXiv ID:** 2612.50905 | [PDF](https://arxiv.org/pdf/2612.50905v1)

**作者:** Marius Dragic `[一作]` (Oplit), Ruben Ifrah `[通讯]` (Oplit)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文研究了工厂调度在受到干扰后进行快速修复的难题——修复不仅要满足经典的作业车间约束，还要遵守密集的工厂专有规则集——并提出了 RepairBench，这是一个包含 145 个任务的基准测试集，构建于十个各含 500 道工序的柔性作业车间之上，其中每个车间都带有 50 至 300 条以英文书写的工厂规则，共分 27 类，均参照真实工业客户建模；每个任务施加单一的干扰，如机器故障、紧急订单或产能下降，并以规则检查器作为可行性的唯一评判标准。作者表明，经典的右移修复策略在全部 145 个任务上都无法生成可行调度。为克服这一点，他们提出了作用域修复（Scoped Repair），这是一种大邻域搜索方法：由一个选择器释放一小部分工序（初始为 40 道），其余工序保留其机器分配与排序但可在时间上移动，随后由 CP-SAT 在这些锁定约束下重新求解完整模型；大语言模型将每条规则映射为带有相应参数的求解器模板，并且只需编写一次选择器，而无需查看任何具体的任务实例。在 RepairBench 测试任务上，作用域修复找到可行调度的速度比在完整模型上运行 CP-SAT 快 7 倍（在两种方法均成功修复的运行中，中位时间分别为 3.8 秒与 27.9 秒），且总体修复成功率更高（88% 对 73%），在规则数为 300 时优势最大（65% 对 37%），同时完工时间质量几乎相同（中位数仅高出 0.25%）。

---

## 611. CAPRE: Counterfactual-Augmented Path-Based Reasoning for Extrapolative Link Prediction on Temporal Knowledge Graphs

**arXiv ID:** 2612.50890 | [PDF](https://arxiv.org/pdf/2612.50890v1)

**作者:** Dang Huynh `[一作]` (University of Science), Bac Le `[通讯]` (University of Science)

**关键词:** `Artificial Intelligence` `Representation Learning` `Graph Neural Network` `Contrastive Learning` `Graph` `Time Series` `Benchmark`

本文研究了时序知识图谱上的外推式链接预测问题，指出现有方法存在如下不足：基于历史交互的预测方法在较远时间步上性能下降，基于强化学习的路径推理算法难以应对被过度压缩的邻居节点，而时序嵌入方法则无法外推到训练时间戳之外。作者提出了CAPRE——一种反事实增强的基于路径推理外推框架，该框架以路径推理为基础以支持外推预测，并额外采样反事实负样本，以帮助打分网络将真正例路径与高度相似的负例区分开来。该方法展现出良好的泛化能力，在超出训练时间截断的未来时间步上性能持续提升，这与大多数先进的外推模型形成对比。在GDELT和ICEWS上的大量基准实验表明，CAPRE在MRR和Hits@1指标上超越当前最优方法10%以上，在Hits@3指标上提升8%，时序评估进一步验证了其强大的外推能力。

---

## 612. Neighborhood Growth and the Sample Complexity of Differentially Private Learning

**arXiv ID:** 2612.50893 | [PDF](https://arxiv.org/pdf/2612.50893v1)

**作者:** Haorui Yu `[一作]` (Sichuan University), Xingyu Liu `[通讯]` (Sichuan University)

**关键词:** `Machine Learning` `Classification` `Safty and Privacy` `Optimization`

本文通过一个称为邻域增长参数 $k_*$ 的组合量来刻画差分隐私 PAC 学习的样本复杂度，该参数定义为满足某一特定扩张性质的正整数 $k$ 的上确界：存在某个有限的非空可实现样本集合（这些样本是长度相同的公共长度 $m \geq 1$ 的多重集），使得若某个预测器在这些样本的某个非空子集 $A$ 的合并记录上至多产生 $1/64$ 比例的错误，则通过对 $A$ 中成员至多修改 $\lfloor m/k \rfloor$ 条记录，即可到达全集的至少 $k|A|$ 个成员。主要结果证明：对于非空定义域上的任意非空二元概念类，$(1, n^{-p})$-差分隐私 PAC 学习的样本复杂度为 $\Theta_p(k_* \log(1+k_*))$，其中 $1 < p < \infty$ 固定，且该结论在可实现情形与不可知（agnostic）情形下均成立，误差（或超额误差）与失败概率均固定为 $1/10$。该框架允许使用任意预测器，要求在所有输入上满足替换型隐私，并考虑可数支撑的总体分布。作者表明，独立地改变编辑半径与扩张因子可得到一条增长曲线，该曲线在固定无标签样本上的限制即可恢复 VC 界，而完整的增长曲线则决定了纯隐私的代价，并为乘积提供了组合律。对于 $N$ 个点上的阈值函数，近似隐私的界为 $u \log(eu)$ 量级，其中 $u = 1 + \log^* N$；并且通过归约到阈值函数，可得到 VC 维数为一的每个类的匹配界。

---

## 613. Looking for Trouble: Review Suggestions Help People Catch AI-Generated Video, but Make Them Suspect Real Ones

**arXiv ID:** 2612.50865 | [PDF](https://arxiv.org/pdf/2612.50865v1)

**作者:** Konstantin Sturtzkopf `[一作]` (University of Cambridge), Miri Zilka `[通讯]` (University of Cambridge)

**关键词:** `Human-Computer Interaction` `Classification` `Anomaly Detection` `Safty and Privacy` `Explainability and Interpretability` `Video`

随着AI生成视频检测技术的不断进步，公众对媒体真实性的信任持续被削弱。本研究开发了一款辅助工具，可将观看者的注意力引导至视频中最多三个异常区域，但不对视频真实性给出判定结论，并考察这种"无判定式"引导能否提升人们正确判断视频是真实拍摄还是AI生成的能力。在一项有680名参与者、产生24,860次判断的在线研究中，由人类生成的提示使对AI生成视频的判断准确率提高了6.7个百分点，且对难度较高的视频提升效果更大，但同时也使对真实视频的判断准确率下降了4.5个百分点；作者认为这种影响主要源于参与者整体倾向于回答"AI生成"，而非对伪造与真实内容辨别能力的真正提升。来自两种自动检测器的提示未产生可靠的收益，而延迟提示的出现时间虽降低了用户参与度，却并未消除这种怀疑偏差。作者据此得出结论：无判定式辅助并不能使判断保持原样，因为"提示"这一概念本身就会增加用户的怀疑程度；他们认为，若要实现可部署的辅助方案，需要检测器在极少标记真实素材的同时，辅以能够证明用户敏感性确实得到改善的证据。

---

## 614. The Exact 33/32-Approximation Threshold for Bipartite Sum Coloring

**arXiv ID:** 2612.50830 | [PDF](https://arxiv.org/pdf/2612.50830v1)

**作者:** Krzysztof Turowski `[一作]` (Jagiellonian University), Krzysztof Giaro `[通讯]` (Gdańsk University of Technology)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文通过给出一个确定性强多项式算法，精确地解决了二部图上最小和着色问题的近似比，该算法达到了恰好为 33/32 的近似比，同时证明了除非放松 NP 难性假设，否则无法取得更小的固定近似比。该算法通过对一个分数 4-伪着色进行取整来工作，至多使用五种颜色，并且该松弛相对于色和的整数间隙被证明恰好为 33/32。对于任意的正有理数顶点权重，同样的 33/32 近似阈值同样成立。此外，作者证明了将调色板限制为 k ≥ 2 种颜色时，最坏情形下的近似因子为 3^(k-1)/(3^(k-1) - 1)，且该界是紧的，这意味着需要使用五种颜色才能突破此前已知的最好界 27/26。

---

## 615. AMIS: Advanced Metadata Intelligent System

**arXiv ID:** 2612.50827 | [PDF](https://arxiv.org/pdf/2612.50827v1)

**作者:** Ala Eddine Laouir `[一作]` (CNRS), Amelia Sanz `[通讯]` (Universidad Complutense de Madrid)

**关键词:** `Information Retrieval` `Recommendation System` `Data-Centric Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Graph`

为应对数字人文领域中文学与历史类对象的丰富元数据生产仍主要依赖人工且耗时费力这一挑战——与科技论文不同，这类对象极少包含可供抽取的元数据——本文提出了AMIS（Advanced Metadata Intelligent System，高级元数据智能系统），这是一个基于大语言模型的辅助工具，旨在帮助人文研究者依照FAIR原则创建丰富的元数据。AMIS并未将目标词表视为一个扁平的输出模式，而是以CAO_CRM本体作为推理过程本身的结构：每个语义实体的形式化定义、其属性以及其所描述生命周期的时序顺序，共同决定了向语言模型提出什么问题、以何种顺序提出以及附带何种上下文。该系统采用人在环中的设计，使所有决策权始终保留给用户，并融合了多种检索增强生成（RAG）机制，以便从外部来源丰富元数据。实验表明，AMIS在使用小型开源权重模型的情况下即可达到90.4%的准确率。

---

## 616. RAGossip: Inferring Document Membership in RAG through Target Fact Recovery

**arXiv ID:** 2612.50902 | [PDF](https://arxiv.org/pdf/2612.50902v1)

**作者:** Zixuan Zhang `[一作]` (Beijing University of Posts and Telecommunications), Fenghua Li `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Retrieval-Augmented Generation` `Text` `Benchmark`

本文研究了推断特定文档是否已被检索增强生成（RAG）服务索引这一问题；由于多个来源都可能支持同一结论，且即便是公开可得的文档，其被纳入索引也可能暴露尚未公开的研究兴趣或商业计划，因此该任务仍具挑战性。作者提出了 RAGossip，一种通过自然语言问题实施的黑盒成员推断攻击：在发起查询前，攻击者先指定一个完整回答应包含的事实，RAGossip 通过衡量每次响应中恢复出的目标事实比例来进行判断，并将事实覆盖率与去除问题中已给出词语后的词法重叠相结合。在固定的 2,304 篇文档集合上，RAGossip 在每篇文档两次查询的条件下取得了 0.9801 的宏平均 ROC-AUC，并在所测试的全部三个语料库上、在相同查询预算下优于其他基于问题的方法；将预算提高到五次查询时，其宏平均 ROC-AUC 升至 0.9911。考虑到在相同查询预算下不同攻击可能探测不同的事实，作者进一步引入了基准 FaMIR，其中包含跨 4,200 篇候选文档的 30,647 条标注事实。在 FaMIR 上的配对比较显示，为各攻击分配共享的事实目标可显著缩小 RAGossip 与两种已有攻击之间的性能差距，这表明 RAGossip 表面上的一些优势可能源于其采用的更丰富的事实目标，而非攻击机制本身。

---

## 617. Universality of bounded preimages in SL2

**arXiv ID:** 2612.50857 | [PDF](https://arxiv.org/pdf/2612.50857v1)

**作者:** Ciaran Mullan `[一作]` (Adva Network Security GmbH), Boaz Tsaban `[通讯]` (Bar-Ilan University)

**关键词:** `Computational Complexity`

本文研究了在矩阵群 SL_2(F_{p^n}) 中将一个给定的目标矩阵表示为至多 ℓ 个来自某个生成对的矩阵之乘积的问题，其中 p 为固定素数。核心结果是：每个布尔电路都可以被编码到目标矩阵的单个矩阵元素中，使得该矩阵的有界原像与电路的满足赋值之间存在双射对应，且该构造与双射映射均可在关于 n 的多项式时间内计算得到。生成对和长度上界 ℓ 仅依赖于电路规模，而 n 至多随该规模多项式增长。由此推出，无论对因子个数施加一元上界还是二元上界，有界原像问题都是 NP 完全的。此外，对于一元上界的情形，相应的搜索问题是 FNP 完全的，而计数问题在保原像归约（parsimonious reduction）下是 #P 完全的。

---

## 618. Mamba4RIO: Learned 4D Radar-Inertial Odometry with Selective State Space Models

**arXiv ID:** 2612.50892 | [PDF](https://arxiv.org/pdf/2612.50892v1)

**作者:** Luca Oriolo `[一作]` (Politecnico di Milano), Francesco Braghin `[通讯]` (Politecnico di Milano)

**关键词:** `Robotics` `Autonomous Driving` `Pose Estimation` `Computational Efficiency` `Simultaneous Localization and Mapping` `Point Cloud` `Multimodality` `Sequential` `Benchmark`

4D成像雷达里程计所面临的挑战在于其点云稀疏且噪声较大，需要较长的时间上下文，而惯性测量单元（IMU）虽能提供高频率的互补信息，却存在漂移问题。为解决上述问题，本文提出了Mamba4RIO——一种可学习的雷达-惯性里程计系统，它采用选择性状态空间模型（Mamba）作为惯性分支与雷达分支共用的时序骨干网络，两个分支各自以自身频率运行，计算开销与序列长度呈线性关系，并支持完全因果的在线处理。两个分支按逐帧方式依据其学习到的不确定性进行融合；旋转由陀螺仪获取并经学习式卡尔曼滤波器校正；雷达分支进一步根据点密度自适应调整累积窗口，并以秩（rank）方式编码反射强度，从而使其不依赖于具体传感器。在HeRCULES基准数据集上，Mamba4RIO将平均绝对轨迹误差相比最强基线降低了86%；在涉及不同车辆与雷达的MSC-RAD4R数据集上，它在零样本设置下取得了最低的平均误差，而仅对惯性分支进行微调可使误差再降低三分之一。该系统在桌面级GPU上以60 fps运行，代码与预训练模型将在论文被接收后开源。

---

## 619. Sorting $X+Y$ in Expected Quadratic Time on a Word RAM

**arXiv ID:** 2612.50869 | [PDF](https://arxiv.org/pdf/2612.50869v1)

**作者:** Obinna Okechukwu `[一作]` `[通讯]`, Obinna Okechukwu

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization`

本文提出了一种拉斯维加斯算法，能够在任意输入上以期望 O(n²) 时间对两个 n 个实数列表所产生的 n² 个带索引的两两之和进行排序，相等元素按索引打破平局。该算法运行于字 RAM 模型之上，其中实数比较仅涉及有限数量输入项之和的比较，其余所有运算均使用 O(log n) 位的字，从而改进了 Zamir 在同一模型下得到的 O(n² log log n) 期望界。该方法先用两个 O(n log n) 位整数的数组来预测排序次序，然后通过将每个样本的秩封装进一个区间来对各和排序，只需搜索跨越桶边界的区间，在最后一遍扫描中把不相交的逆序对搁置一旁，再通过对这些被搁置的记录排序并归并以恢复真实次序。作者还证明了一个一般性结果：对任意目标比较器，若删除 D 条记录即可使预测次序与目标次序一致，则给定上述数组时期望总代价为 O(n² + D log n)，且无需提供删除集合。这与 Chen 和 Yin 的工作形成对比，后者是在寄存器具有多项式位长的单位代价加法假设下取得平方时间的。

---

## 620. SWE-Unship: When Passing Tests Should Fail

**arXiv ID:** 2612.50871 | [PDF](https://arxiv.org/pdf/2612.50871v1)

**作者:** Leqi Zheng `[一作]`, Zeyu Zheng `[通讯]`

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文提出了 SWE-Unship,一个涵盖 11 种编程语言、共 160 项任务的基准测试,用于评估编码智能体在软件维护场景中的表现——在这类场景中,已发布的功能需要被下线,这反映了现实中常见的困境:某一功能被撤回,但共享其实现的其他能力必须得以保留。在 71 项任务中,智能体必须有选择地移除指定功能;而在其余 89 项任务中,智能体必须在同一次修订中同时移除一个功能并实现另一个功能;智能体在保留对话历史的情况下修改自身代码,且只有每一轮都通过,任务才算成功。在 Claude Code 环境下对 13 个模型进行每项任务四次尝试的评估后,作者发现 Gemini 4 Neon 在整个基准上表现最佳,Pass@1 为 48.4%,Pass@4 为 61.3%;但在要求更高的两轮任务上,性能显著下降,仅涉及移除的任务平均 Pass@1 为 43.2%,而移除与新增并存的任务仅为 29.7%——这一排序在 Claude Code 和 Codex 两种环境下对全部 13 个模型均保持一致。即便在通过了初始请求之后,Claude Code 下的智能体仍有 21.4% 的纯移除修订和 27.3% 的联合修订以失败告终,并且没有任何模型能在 Claude Code 下完成 15 项跨度为 6 至 24 轮的长周期任务,凸显出智能体在多步骤功能下线工作流中维持正确性方面存在显著局限。

---

## 621. Revisiting spherical SIFT

**arXiv ID:** 2612.50864 | [PDF](https://arxiv.org/pdf/2612.50864v1)

**作者:** Kei Ishikawa `[一作]` `[通讯]` (Independent researcher), Kei Ishikawa (Independent researcher)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Image`

360度全景图之间的特征匹配是三维重建中的关键第一步，但将普通SIFT直接应用于全景图时，由于图像拉伸，尤其在相机倾斜的情况下，会在顶部和底部极点附近造成大量匹配点的丢失。尽管传统的SIFT球面化改进方法旨在解决这一问题，作者通过实验证明，一种已有的成熟方法仍然无法保留大部分此类匹配点。通过消融实验，该研究确定了导致这一丢失的三个具体原因：图像采样位置、梯度测量方向以及关键点主方向的选择。为解决这些缺陷，作者基于一个统一的几何原理对这三个步骤进行了改进，即在每个关键点的局部切平面坐标系中描述该关键点，而非使用全局全景坐标。实验表明，经过这三项改进的球面SIFT在全景图顶部和底部区域的关键点匹配可靠性与图像其余部分几乎相当，即使在相机倾斜条件下也是如此。

---

## 622. Multi-Turn Hierarchical Policies with Consensus Distillation for Dense Video Captioning

**arXiv ID:** 2612.50856 | [PDF](https://arxiv.org/pdf/2612.50856v1)

**作者:** Vivienne Huiling Wang `[一作]` (Aalto University), Joni Pajarinen `[通讯]` (Aalto University)

**关键词:** `Computer Vision and Pattern Recognition` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Transformer` `Reinforcement Learning` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

密集视频描述需要决定描述哪些事件、事件何时发生以及如何描述，但序列级奖励对于强化其中哪一项决策几乎没有指导作用。作者提出了HiCoD，一个分层框架：由规划器将每个步骤指定为语言子目标，由执行器定位并加以描述，并通过一种多轮分层强化学习算法进行训练，该算法估计每个子目标、时间区间和描述文本如何改变最终的期望得分。针对即使获得高分的采样序列仍可能遗漏其他采样序列所捕获步骤的问题，他们提出了跨层级共识蒸馏，即利用执行器在不同采样序列间预测的一致性来指导哪些步骤进入规划，并用由此得到的子目标序列及带时间戳的描述来训练两种策略。在YouCook2和ViTT基准上，HiCoD在两种骨干网络下的描述与定位性能均优于现有方法。

---

## 623. From reference standard to wrist and chest: the diagnostic equivalence of modified-lead, derived, and wearable electrocardiography

**arXiv ID:** 2612.50842 | [PDF](https://arxiv.org/pdf/2612.50842v1)

**作者:** Chaymaa Abbas `[一作]` (American University of Beirut), Mariette Awad `[通讯]` (American University of Beirut)

**关键词:** `Computational Engineering, Finance, and Science` `Classification` `Anomaly Detection` `Biomedical Data` `Time Series` `Electrocardiogram` `Review/Survey Paper`

本综述考察了六十年来将标准十二导联心电图与多种替代采集方式进行比较的验证研究，这些替代方式包括躯干移位肢体导联、减少电极数量的系统、重建的十二导联记录（包括由人工智能生成的记录），以及消费级和医疗级可穿戴设备。作者区分了两个不同的问题：这些系统在捕捉心脏节律方面的准确性，以及它们在保留诊断形态信息方面的忠实程度。综述发现，尽管当代可穿戴设备在节律评估方面已展现出相当高的准确性，但其再现标准十二导联心电图形态信息的能力仍远未得到充分证实，这凸显了在这些替代心电图模态中，节律检测性能与完整形态保真度之间存在的显著差距。

---

## 624. DyCauStock: Joint Causal Structure Discovery and Evolution Modeling for Stock Movement Prediction

**arXiv ID:** 2612.50828 | [PDF](https://arxiv.org/pdf/2612.50828v1)

**作者:** Yong Zhang `[一作]` (Beijing Institute of Technology), Che Sun `[通讯]` (Shenzhen MSU-BIT University)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Explainability and Interpretability` `Graph Neural Network` `Text` `Multimodality` `Graph` `Time Series` `Finance Related`

股票走势预测受限于识别有意义的股票间依赖关系的困难，以及此类关系固有的动态性与非平稳性。现有的关系感知方法通常利用预定义关系、成对相关性或高阶关联来构建股票间关系结构，这可能引入冗余或虚假连接，且无法充分刻画方向性股票间依赖关系的时间演化。针对这些局限，本文提出DyCauStock，一个用于联合因果结构发现与演化建模的框架。该框架采用局部联合因果发现模块识别股票间的同期因果依赖与时滞依赖，在抑制冗余关联的同时构建信息更为丰富的股票间结构；同时设计文本条件因果演化机制，利用金融文档作为上下文信号，引导结构在市场变化条件下的更新；此外，前瞻性因果推断模块基于历史因果状态与可用市场信息估计未来因果结构，提供与预测时间跨度相一致的关系表示。所推断的因果结构与多模态股票表示相融合用于预测。在三个真实股票数据集上的大量实验表明，DyCauStock在股票走势预测任务上始终优于当前最先进的基线方法。

---

## 625. From Signs to Steps: Three Levels of Auditing Teacher-Guided Policy Updates

**arXiv ID:** 2612.50821 | [PDF](https://arxiv.org/pdf/2612.50821v1)

**作者:** Sanjeda Akter `[一作]` (BRAC University), Oishee Debnath `[通讯]` (North South University)

**关键词:** `Computation and Language` `Optimization` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本文研究了语言模型训练中教师引导的策略更新（teacher-guided policy updates）的审计问题，指出教师可能在某一响应上评分正确，却在其所在组的其他响应上给出错误的中心化更新方向。作者提出了一个三层审计框架：第一层检查中心化符号与已验证答案的一致性；第二层考察相对于零梯度优化器步所引入的入梯度带来的损失；第三层评估完整步相对于其起始检查点的效果。在Level 3-5的MATH题目上，单个响应会将组内错误低估9.2个百分点（Qwen）和6.6个百分点（Llama），其条件分别为57个和53个符合条件的组。在RACE和CommonsenseQA上跨三个随机种子的实验表明，更严格的门控降低了Qwen的符号错误率，但使原生选择损失分别上升0.378和0.800纳特，不过在独立问题上对logits进行缩放可将这两项差距均降至约0.03纳特。在相同的RACE训练问题上，两种模型家族的原生损失对比出现了反转。在训练速率下取自十二个FP32优化器历史的93个活跃提案中，将完整步与零梯度步比较、同将其与起始检查点比较，在22次中给出了不同的有害性判定；而在另一项针对六个历史的审计中，一种筛选方法在包含验证的情况下以少4.6%的成对评估复现了其面板结果，但该面板普查在384个提案中仍有59个与独立问题上的结论不一致。

---

## 626. The Language Model Proposes, the Swarm Refines: Automated Design of Optimization Algorithms

**arXiv ID:** 2612.50818 | [PDF](https://arxiv.org/pdf/2612.50818v1)

**作者:** Camilo Chacón Sartori `[一作]` `[通讯]` (Apeiron Intelligence), Camilo Chacón Sartori (Apeiron Intelligence)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Hyperparameter Search` `AI Code Assistant` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文针对现有语言模型驱动的优化算法设计循环的低效问题——即每一次修改都需要一次代价高昂的模型调用——提出了 SwarmRefine 系统，该系统将算法的编写与算法的精化相解耦：由语言模型提出候选优化算法，而由一组非语言模型的智能体程序（每个核心一个）在无需额外模型调用的情况下对其进行精化，包括修复不可正常运行的算法、为有前景的算法分配更多测试资源，并以独立与协作两种方式搜索其参数取值。在 5 维的 BBOB 基准函数上，使用相同的语言模型和相同的调用次数，SwarmRefine 最终生成的算法得分高于 LLaMEA 生成的算法：使用 72 个智能体时提升 22%，仅使用 3 个智能体时提升 12%，且处理器耗时大致相当；在使用 72 个智能体时，其得分还显著高于 LLaMEA-HPO。消融实验证实，群体精化相较无精化的运行始终能提升最终得分，而当 72 个智能体之间完全不协作时得分显著更低，这凸显了协作式搜索的重要性。此外，SwarmRefine 还能精化并非为其本身设计的算法，改进来自各次 LLaMEA 运行的最终算法，表明算法设计中的编写阶段与精化阶段可以被有效分离，并带来可度量的最终性能提升。

---

## 627. Private Vector Search for Cloud-Native Databases

**arXiv ID:** 2612.50804 | [PDF](https://arxiv.org/pdf/2612.50804v1)

**作者:** Rahul Rampure `[一作]` (University of Massachusetts Amherst), Aryan Mondal `[通讯]` (University of Massachusetts Amherst)

**关键词:** `Information Retrieval` `Retrieval` `Safty and Privacy` `Computational Efficiency`

本工作研究了云原生数据库架构下的私有向量相似性搜索问题：在该架构中计算与存储相分离，持有语料库的服务器与发起查询的客户端彼此互不信任，要求服务器无法获知任何关于查询的信息，客户端也无法获知其搜索结果之外的任何信息。尽管私有最近邻搜索算法能够提供此类密码学安全保障，但以往的研究仅将其作为独立协议加以考察，而未将其集成到数据库系统之中，且其开销对于实际部署而言仍然过高。作者描述了一个向量数据库的设计与实现，其中每一次搜索都被执行为客户端与服务器之间的安全两方计算；同时，作者提出了一种在索引构建阶段计算得到的局部性感知数据布局，在两个标准基准测试上，相对于基线方法可将服务器端的单次查询计算量降低近50%，代价是召回率（recall@10）出现约3.5%的相对损失。

---

## 628. EF1 and Ordinal MMS for Additive Chores

**arXiv ID:** 2612.50909 | [PDF](https://arxiv.org/pdf/2612.50909v1)

**作者:** Hadi Hosseini `[一作]` `[通讯]` (Penn State University), Hadi Hosseini (Penn State University)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了在代理者之间公平分配不可分割家务（chores）的问题，旨在同时保证"至多一件家务 envy-free"（EF1）以及最大最小份额（MMS）的一种序数松弛形式。作者指出，对于家务分配而言，一个 EF1 分配甚至可能连最弱的 1-out-of-2 MMS 保证都无法满足。在具有 n 个代理者和可加成本函数的设定下，作者证明同时满足 EF1 与 1-out-of-⌊5n/8⌋ MMS 的分配总是存在，并且可以在多项式时间内计算得到。在更具结构化的个性化双值成本（personalized bivalued costs）设定下，该保证被改进为 1-out-of-⌊4n/5⌋ MMS。此外，作者还证明了 envy 比较具有内在的代价：即使在存在精确 MMS 分配的实例上，若要求在两个指定代理者之间进行一次 EF1 比较，最优可达的 MMS 保证也会下降至 1-out-of-(n−Θ(log n)) MMS。

---

## 629. To Wait or Not to Wait: When Timely Replies Matter for Interactive Agents

**arXiv ID:** 2612.50894 | [PDF](https://arxiv.org/pdf/2612.50894v1)

**作者:** Qiang Ma `[一作]` (The University of Hong Kong), Lequan Yu `[通讯]` (The University of Hong Kong)

**关键词:** `Computation and Language` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Recurrent Neural Network` `Transformer` `Large Language Model` `Agentic AI` `Supervised Fine-Tuning` `Text` `Sequential` `Benchmark`

当大语言模型智能体执行多步任务时，人类的监督重心转向高层意图与中途纠偏，由此产生一个问题：智能体何时应等待用户反馈，何时应尽早作出决策。本文形式化了"等待—延迟"边界，并在停止博弈（GuessWhat?!）、使用五种大语言模型评估的三个对话语料库以及闭环ConvLab-2仿真中，审计了等待何时能够带来收益。作者识别出三个塑造等待效用的门控因素：回复不变性与用户修复决定额外等待是否增值，而评分粒度则设定了集中度排名与增益放大。在回复不变条件下，精确反事实剪枝为Qwen3-4B削减了51.4%的等待（GRU为41.9%），且决策结果零变化。在CrossWOZ上，在槽位精确评分下，集中等待比可部署的选择器高出11.6–15.7分（微调大语言模型），但在无槽位条件下这一优势反转为13.8–17.8分的劣势。在ConvLab-2中，抑制重复将Qwen3-4B的第二次等待完成增益从−1.3分提升至19.3分，而槽位填充增益仅升至3.2分；此时集中度不再带来显著增益，却打开了32–37分的等待与不等待之间的差距。作者据此得出结论：时机审计应检查回复不变性、评分粒度、用户修复以及各处理组之间的差距。

---

## 630. Whose Line Is It Anyway? LLM-Mediated Interaction Design in Dramamancer

**arXiv ID:** 2612.50896 | [PDF](https://arxiv.org/pdf/2612.50896v1)

**作者:** Shm Garanganao Almeda `[一作]` (University of California, Berkeley), Max Kreminski `[通讯]` (Cornell Tech)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Large Language Model` `Agentic AI` `Text`

本文以 Dramamancer（一个用于演奏与创作由大语言模型驱动的交互式叙事的系统）为案例研究，探讨了当大语言模型驱动的智能体被嵌入开放式软件时，交互设计师如何应对由此产生的不可预测且难以穷尽的交互轨迹。作者开展了一项为期8个月的公开部署研究，并以实践者社群成员的身份与7位作者（其中3位来自开发团队）进行了为期2个月的第一人称参与式体验，分析了由此产生的痕迹与主题。他们刻画了人类创作、由大语言模型呈现的叙事中固有的阐释不确定性，并识别出作者为应对这种不确定性所发展出的策略，包括利用确定性工具来规避不确定性，以及调整其所试图控制内容的风格、范围与抽象层次。本文进一步讨论了超越交互式叙事的大语言模型中介交互设计的更广泛议题，为未来旨在帮助设计师理解智能体行为、创作边界并借此引导开放式交互的系统提供了洞见。

---

## 631. Mentioned Is Not Requested: An Action Gate for the JARVIS Desktop Assistant

**arXiv ID:** 2612.50885 | [PDF](https://arxiv.org/pdf/2612.50885v1)

**作者:** Ch ASV Raghavendra Rao `[一作]` (VIT-AP University), Rakshitha Ireddi `[通讯]` (Amazon)

**关键词:** `Computation and Language` `Safty and Privacy` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text` `Audio`

本文探讨了一个问题：语音助手会针对用户仅仅是提及、而非明确要求执行的内容采取行动，而随着助手逐渐获得对计算机的控制权，这种失效模式带来的后果变得严重。作者以开源的 Windows 助手 JARVIS 为对象，证明尽管它在该项目自身的基准测试上表现完美，却有 15.2% 的本应无需任何操作的新消息触发了动作；用大语言模型替换其手写规则可以改善理解，但不同模型的谨慎程度差异很大，在第二个未见过的消息集中，仍有 2.8% 至 25.4% 的此类消息触发了动作。为解决这一问题，作者引入了"动作门控"（action gate）——一个插入在理解句子与执行动作之间的小型层，用于评估该动作当下是否被需要、句子是如何措辞的以及该动作的风险有多高，进而决定是执行动作、向用户请求确认还是不采取任何行动。在 1,088 条未用于门控设计的消息上，三种大语言模型的错误动作率均降至 1.6%–2.7%，且正确请求没有可测量的损失，同时该门控从不允许高风险动作在未获确认的情况下执行。作者指出了若干局限，包括门控提出的问题仍多于必要数量，以及大多数"无需动作"的测试消息是由大语言模型而非真实用户生成的；他们并提炼出一条适用于任何助手的普遍经验：在执行动作之前，先询问用户当下是否需要该动作，并且始终对高风险操作进行确认。

---

## 632. Towards Explainable and Generative AI for Fetal Ultrasound Image Analysis

**arXiv ID:** 2612.50884 | [PDF](https://arxiv.org/pdf/2612.50884v1)

**作者:** Paraskevas Pegios `[一作]` `[通讯]` (Technical University of Denmark), Paraskevas Pegios (Technical University of Denmark)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Anomaly Detection` `Generation` `Explainability and Interpretability` `Data-Centric Learning` `Diffusion model` `Image` `Biomedical Data` `Ultrasound`

本论文从以人为本的视角出发，将可解释人工智能作为理解模型优势、局限性与数据集偏差的实用工具，探讨人工智能在胎儿超声图像分析中负责任地临床部署所面临的挑战。核心方法是利用反事实解释来探索贴近实际的"假设"情景，从而打通可解释人工智能与生成式人工智能，实现以模型为中心和以数据为中心的双重分析。研究运用现代生成式扩散模型，构建了用于无监督胎儿脑异常检测以及胎儿图像质量评估中反事实生成的工具，其下游应用包括罕见胎儿脑部病例的诊断以及面向新手超声操作者的个性化培训。此外，本工作推进了经阴道超声预测自发性早产的研究前沿，同时融入了可操作的、面向临床医生的AI反馈以增强可解释性。总体而言，本研究为在胎儿超声图像分析与产前保健领域建立可解释且生成式的人工智能描绘了一条切实可行的路径。

---

## 633. What Counts as One Fix? Shared Upgrade Work and What a Patching Budget Covers

**arXiv ID:** 2612.50863 | [PDF](https://arxiv.org/pdf/2612.50863v1)

**作者:** Artur Zięba-Kozarzewski `[一作]` `[通讯]` (KRYPTON Polska Sp. z o.o.), Artur Zięba-Kozarzewski (KRYPTON Polska Sp. z o.o.)

**关键词:** `Software Engineering` `Safty and Privacy` `Optimization`

无法修复所有已知漏洞的团队必须在有限的工作时长预算内决定修补哪些漏洞，而现有的优先级排序模型通常按漏洞逐一计费，依赖关系修复工具则按升级次数计数——一次升级即可关闭多个漏洞。为探究这种建模选择如何影响预算评估，作者对12个软件系统的漏洞开展了探索性敏感性分析（每个系统的漏洞均已针对所安装版本确认），采用文献中的工时估计，并以预算所消除的总优先级得分占比来衡量修补预算。结果主要取决于边际工作量，即每增加一个漏洞所给升级带来的额外工作量：若不考虑边际工作量，40小时的修补可覆盖总优先级的59%；而当假设每个新增漏洞的代价等同于一次完整升级时，同样的40小时仅能覆盖12%。这一模式在其他优先级得分下同样成立，且随着漏洞在组件中愈发集中，差距会进一步扩大。同一假设还会改变禁用易受攻击功能直至其被修补的相对价值，不过该效应较小，并取决于另外两个条件：禁用操作是否也计入边际工作量，以及系统中是否包含设计上即存在漏洞的应用。作者指出，现实中真实的边际工作量仍属未知，建议模型明确界定"一次修复"的含义及其成本增长方式，并建议团队记录升级所需时长及其所关闭的漏洞数量。

---

## 634. GRC-DM: Geometry-Robust Conflict-Aware Decision-Making for Unsignalized Intersections

**arXiv ID:** 2612.50878 | [PDF](https://arxiv.org/pdf/2612.50878v1)

**作者:** Ashraful Alam Khan `[一作]` (Islamic University of Technology), Abu Raihan Mostofa Kamal `[通讯]` (Islamic University of Technology)

**关键词:** `Robotics` `Autonomous Driving` `Reinforcement Learning from Human Feedback` `Representation Learning` `Transformer` `Reinforcement Learning` `Sequential`

深度强化学习策略在驾驶网联自动驾驶车辆通过无信号交叉口时，往往难以泛化到未见过的交叉口几何构型，原因在于基于笛卡尔坐标的位置状态表示对布局变化十分敏感，而以任意顺序拼接周边车辆状态会引入排列敏感性。为解决这两个问题，本文提出了几何鲁棒的冲突感知决策框架（GRC-DM）。该单智能体框架使用弗雷内（路径）坐标系下的距离来表示每个潜在冲突，即自车与邻车到其共享冲突点的距离，并结合双方速度与行驶意图，随后筛选出最相关的邻车，通过以自车为条件的交叉注意力进行聚合，生成具有排列不变性的状态表示。该策略仅在仿真中的单个正交单车道四路交叉口上训练，并在六种交通需求场景下对五种未见过的几何构型进行零样本评估。GRC-DM在所有未见几何构型上均取得了对比策略中最低的碰撞率，平均碰撞率为0.28%，接近训练几何构型上的0.33%；而基于笛卡尔坐标位置的基线方法的碰撞率则从训练几何构型上的0.17%上升至未见几何构型上的5.42%。然而，这种安全性优势以效率为代价，在未见几何构型上出现了12.9%的超时率。结果表明，对于此类交叉口，仅通过状态表示即可实现对未见布局的泛化，无需进行多几何构型训练。

---

## 635. Centerline-Based Discriminative Band Sequence Encoding for Chromosome Classification and Polarity Prediction

**arXiv ID:** 2612.50875 | [PDF](https://arxiv.org/pdf/2612.50875v1)

**作者:** Wei-Hang Wu `[一作]` (University of Electronic Science and Technology of China), Yong-Jie Li `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Representation Learning` `Convolutional Neural Network` `Image` `Sequential` `Biomedical Data`

本文研究了自动化核型分析中染色体分类与极性预测所面临的难题，即形态多样性与类间条带相似性使这两项任务更加复杂。作者沿染色体中心线提取条带序列，以减弱弯曲带来的影响并保持条带顺序，并系统评估了中心线精度对分类性能的影响。为提升表征质量，他们提出了多头自适应归一化池化（MANP）以捕捉局部横截面对比信息，以及长度引导的条带特征重组（LGRF），利用中期细胞内的相对长度来区分相似的条带模式；同时提出了对称多任务学习框架（SYM-MT），将双向建模与类别条件下的极性预测相结合，从而在序列反转下保证分类的不变性与极性的等变性。在四个临床数据集上，分类性能总体上随中心线精度的提高而提升，最佳自动中心线方法平均仅比人工标注的真实中心线低0.87个百分点；使用人工中心线时，分类器在五折交叉验证中达到99.66%的准确率。在不使用极性先验的情况下，SYM-MT取得99.51%的分类准确率和99.55%的极性准确率，优于所有基线方法；在三个测试集上使用U-Net提取的中心线时，模型在分类和联合准确率上分别比最强基线高出0.59–11.77和1.64–11.48个百分点，表明模型具有跨中心的泛化能力。

---

## 636. ReflexNN: A Neural Architecture for Editable Memory and Procedural Control

**arXiv ID:** 2612.50852 | [PDF](https://arxiv.org/pdf/2612.50852v1)

**作者:** Hailong Jiang `[一作]` `[通讯]` (Youngstown State University), Hailong Jiang (Youngstown State University)

**关键词:** `Neural and Evolutionary Computing` `Explainability and Interpretability` `Neural Architecture Search` `Recurrent Neural Network` `Sequential`

本文针对修正单条记忆条目可能沿后续指令级联传播、从而改变整个计算过程这一问题，提出了 ReflexNN——一种旨在使该依赖关系显式化的神经架构。该架构将一个用于检索符号及其后继的稀疏循环网络与一个从示例中学习得到的阈值网络相结合，由后者决定何时查询记忆、何时提交结果、何时调用其他过程。作者给出了理论刻画，说明在何种条件下教师可以仅通过修改活跃单元的权重来修正某一关联，同时保留所有其他已登记的响应，并给出了保持完整执行过程的一个充分条件。实验方面，在八个合成世界中，每个世界仅精调三个控制区域即可保留全部 480 个旧任务，并解决其中 469 个新任务，而直接覆写相同区域仅能保留 192 个。容量研究表明，允许受保护写入的源的比例从 8 个符号时的 100% 下降到 32 个符号时的 51.2%，显示出扩展性上的局限。对所学规则的直接评估能够复现预期的操作序列，而剩余的失败案例可通过应用 Jaccard 线索匹配予以消除。

---

## 637. docslab: human-robot interaction through documentation

**arXiv ID:** 2612.50845 | [PDF](https://arxiv.org/pdf/2612.50845v1)

**作者:** Scott C. Livingston `[一作]` `[通讯]`, Scott C. Livingston

**关键词:** `Robotics` `Robotic Intelligence` `Video`

本文提出了 docslab，这是一个旨在通过网站提供对机器人的实时访问，从而促进人机交互（HRI）研究的框架。其主要贡献是一个 TypeScript 软件包，它能够自动将带有适当标注的 HTML 元素转换为代码编辑器，这些编辑器可以流式传输视频并向远程管理的机器人发送指令。机器人由 hardshare 进行封装和提供服务，hardshare 是一个用于共享硬件的开源项目，强调隔离性与可复现性。为了支持可能不熟悉 HTML、JavaScript 和 React 等网页开发技术的教育者和 HRI 研究人员，docslab 提供了与流行文档生成工具的集成，尤其是 Sphinx——它在科学 Python 和机器人领域中被广泛使用。对于需要全新图形用户界面的应用，docslab 的各个组件也可以独立使用。作者认为，通过简化经由网站访问远程机器人的流程，docslab 将降低开展 HRI 研究的门槛。

---

## 638. LoopDive: Cross-Depth Coupling for Speculative Decoding in Looped Transformers

**arXiv ID:** 2612.50820 | [PDF](https://arxiv.org/pdf/2612.50820v1)

**作者:** Muhan Xiao `[一作]` (Zhejiang University), Shijian Li `[通讯]` (Zhejiang University)

**关键词:** `Computation and Language` `Computational Efficiency` `Generation` `Transformer` `Large Language Model` `Text`

循环语言模型在深度维度上重复使用相同的层，这为投机解码创造了机会：验证器可以在下一个区块被起草的同时校验当前区块。难点在于，提前启动需要预判验证器会接受多少个候选词以及它将输出哪个词元；猜错这一边界会浪费草稿，而等待过久则会导致准备时间不足。作者提出了 LoopDive，一种投机解码器，它利用了这样一个观察结果：边界虽然难以预测，但一旦被观察到就很容易被保留下来。LoopDive 在验证阶段的中途预览边界，并在剩余的调用过程中进行起草；在采样阶段，只要采样得到的边界概率超过所保留的均匀高度阈值，就将其保留下来，从而在连续多次校验之间最大化不间断的一致性，同时保持精确的自回归采样。在使用相同起草器权重和运行时间的 Huginn 模型上，相对于自回归采样的几何平均加速比从 LoopMax 的 7.32× 提升至 LoopDive 的 8.80×。

---

## 639. Long-Tailed Land-Cover Segmentation in Single-Polarization SAR Imagery

**arXiv ID:** 2612.50882 | [PDF](https://arxiv.org/pdf/2612.50882v1)

**作者:** Ali Caglayan `[一作]` (National Institute of Advanced Industrial Science and Technology), Begum Demir `[通讯]` (National Institute of Advanced Industrial Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Data-Centric Learning` `Convolutional Neural Network` `Transformer` `Auto Encoder` `Image` `Benchmark`

本文针对单极化SAR影像中长尾土地覆盖分割的难题展开研究——即使在包含稀有类别的训练样本中，这些类别所占的标注像元数量也可能极少。作者提出了一个面向日本地区ALOS-2/PALSAR-2 HH影像的九类分割框架，将经SAR-W-MixMAE预训练的编码器所提取的高分辨率特征输入多尺度解码器，该解码器交替进行卷积细化与逐步上采样；同时，作者系统评估了样本块选择策略与训练目标函数对头部、中部和尾部类别识别效果的影响。在微调阶段，利用标注训练像元的类别频率对交叉熵项的logits进行调整，同时保留Dice损失。在训练集规模和损失权重固定的条件下，所提出的类别感知采样方法使三个尾部类别的平均测试交并比（IoU）相比均匀采样提升了5.81个百分点；在同一类别感知采样方案下，最终模型在日本全域ALOS-2土地覆盖利用/土地覆盖（LULC）基准上取得了50.74%的总体平均测试IoU，相较基线方法实现了一致的性能提升。诊断分析揭示出仍存在持续的类别间混淆、小面积标注区域覆盖不足以及阈值调整仅带来有限增益等问题，表明小面积区域——尤其是与人工构筑物相关的区域——的恢复仍是一项持续性挑战。

---

## 640. The Gauge of Low-Precision Fast Matrix Multiplication

**arXiv ID:** 2612.50850 | [PDF](https://arxiv.org/pdf/2612.50850v1)

**作者:** Shuxiao Xie `[一作]` (Fudan University), Tao Xie `[通讯]` (Fudan University)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文研究了大语言模型预填充阶段中，快速矩阵乘法技术在将输入行（每行对应一个 token）合并后再相乘、从而把八次分块矩阵乘法减少为七次时所引发的舍入误差问题。由于每个输入行对应一个 token，在 FP8 下将大数值行与小数值行相加会导致舍入并破坏较小行的信息；作者在一种舍入误差模型下证明，该误差随行之间数值量级的差异而增大，并且对整个矩阵取平均的平方误差会掩盖这一问题。他们提出的修复方案包含两个机制：其一，在混合各行之前对每一行进行归一化，并在之后恢复其原有尺度，从而在不改变精确乘积的前提下去除量级差异；其二，离线校准每一层的混合系数以进一步降低量化误差，其依据是等价的块混合公式虽然计算得到相同的乘积，但具有不同的舍入误差。通过将行缩放进行融合，并在输入相同的多个线性层之间共享输入变换，运行时开销几乎可以忽略。在八个 6B–14B 规模的模型上，该方法相对于基线快速 FP8，将长上下文场景下 FP8 输出相对于 BF16 输出的 KL 散度在总体上降低了约 35%，在仿真的 MXFP8 和 NVFP4 格式下也观察到类似幅度的降低；并且在 NVIDIA H20 GPU 上，FP8 部署使全部八个模型的预填充延迟相对于融合的标准 FP8 降低了约 5%。

---

## 641. AutoStriking: Agile and Autonomous Robot Tennis with Onboard Perception

**arXiv ID:** 2612.50881 | [PDF](https://arxiv.org/pdf/2612.50881v1)

**作者:** Pengfei Guo `[一作]` (Xingchen Embodied AI), He Kong `[通讯]` (Southern University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Object Detection` `Object Tracking` `Reinforcement Learning` `Image` `Multimodality` `Sequential`

本文提出了AutoStriking，一个足式操作（legged manipulation）系统，能够学习维持机器人的网球对打，而无需为每一拍规定具体的击球动作，从而应对机器人自身运动会同时改变其观测和后续击球可行性这一难题。该方法采用两项任务奖励分别评估挥拍动作与出球质量，设计了一种广义击球时刻评分，对成功击球和接近击球的情形同时衡量对齐程度与法向接近速度，并提出一种广义回球轨迹评分，在触球时刻计算，即使球被球网拦截也能对过网余量和落点位置进行评分。检测编码器与轨迹预测和全身控制联合训练，但在执行阶段预测头被移除，策略直接基于检测历史与机器人自身状态的共享特征生成全身动作。在带有建模机载感知的闭环仿真中（由虚拟对手选择从机器人当前位置预测为可接到的底线球），两个独立训练的策略分别将80.0%和86.8%的来球回至界内；在相同的一万次迭代预算下去除轨迹监督后，该比率降至19.3%和33.1%，表明轨迹预测组件的重要性。完整策略还实现了89组连续在界内回球，且每一拍的水平底盘位移均不少于2米。

---

## 642. From Calendar Dates to Holiday Phases: A Transformer With Hierarchical Event Memory for Multi-Store Sales Forecasting

**arXiv ID:** 2612.50841 | [PDF](https://arxiv.org/pdf/2612.50841v1)

**作者:** Zhenkun Zhou `[一作]` (School of Artificial Intelligence), Jun Zhang `[通讯]` (School of Artificial Intelligence)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Transformer` `Convolutional Neural Network` `Time Series` `Tabular`

多门店零售需求预测在移动性农历节假日与法定调休工作日期间面临重大挑战：需求激增在公历上的位置逐年漂移，且在各门店之间的波动幅度差异显著。现有的全局深度预测模型通常依赖固定的回看窗口与同期日历特征，因而无法对齐跨年度的事件阶段，也无法在门店层级间有选择地组合历史轨迹。为解决这一问题，作者提出了带层级事件记忆的Transformer（THEM），这是一种可解释的概率式多步长预测架构，将因果式的四级事件阶段记忆直接嵌入时间自注意力机制之中。THEM融合了多尺度深度卷积以吸收微小的日历偏移，采用覆盖掩码的交叉注意力以对检索到的本店及同类门店轨迹进行加权，并通过分解式残差校准生成不交叉的预测分位数。在涵盖3,971家中国零售门店的多年期面板数据上，与统计回归、梯度提升树以及现代深度预测架构相比，THEM在移动性节假日期间显著提升了点预测、概率预测及库存对齐精度，同时在普通日期上保持了同等水平的预测精度。

---

## 643. Splice: Vision-Language Models Share Perception, Not Reasoning

**arXiv ID:** 2612.50862 | [PDF](https://arxiv.org/pdf/2612.50862v1)

**作者:** Qiang Zhou `[一作]` (University of Pittsburgh), Jingtong Hu `[通讯]` (University of Pittsburgh)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Video` `Multimodality` `Benchmark`

本文研究了独立训练的视觉-语言模型是否不仅共享感知表征，还共享其所执行的推理计算，并通过闭式线性映射在视频问答任务上对此进行了检验。所提出的方法 Splice 的工作方式是：让一个源视觉语言模型处理视频，然后将源模型的单个隐藏状态映射到一个来自不同家族、处于冻结状态的目标模型中大约三分之一深度处，随后由目标模型独立完成剩余的计算。在使用来自四个家族的源模型时，一个 8B 目标模型在 VSI-Bench 和 RoboMME 上保留了其通过直接观看视频所能获得性能增益的 79%–97%，显著优于此前逐层迁移键值缓存的闭式迁移方法（仅保留 34%–72%）。值得注意的是，单个 2B 源模型可以服务于四个横跨三个家族、参数规模最高达 32B 的目标模型，其中三个目标模型的回答表现与其直接处理视频时相当。作者发现，目标模型决定了模型之间能够在何处"会合"（即迁移成功的深度），而源模型决定了能保留多少性能，且表征相似性与可预测性都未能标示可迁移性的边界。值得注意的是，借助源的隐藏状态，目标模型甚至能够回答源模型自身答错的问题。由此，作者得出结论：视觉语言模型在可被线性映射的范围内共享感知表征，但并不共享随后的推理计算，从而使得一个小模型只需观看一次，而来自其他家族的更大模型即可进行思考。

---

## 644. Pinwheel density for large minimum periods and Bamboo Garden Trimming

**arXiv ID:** 2612.50834 | [PDF](https://arxiv.org/pdf/2612.50834v1)

**作者:** Fabian Fetik `[一作]` `[通讯]`, Fabian Fetik

**关键词:** `Discrete Mathematics` `Optimization`

本文研究风车调度问题（pinwheel scheduling），其中周期为整数 p 的任务必须在每 p 天的任意区块中出现，而一个调度的密度定义为各周期倒数之和。作者证明：对任意固定的 C > 0 以及所有充分大的整数 m，都存在最小周期为 m、密度低于 1 − C/m 的实例不存在可行调度。他们定义 P_m 为周期均至少为 m 的不可行实例的密度的下确界，并定义 J(m) 为最小的整数 j ≥ 0，使得将区间 [m, 2m] 中的每个周期 p_i 替换为 p_i + j 后，密度至多为 1 的周期列表都可获得可行调度。他们建立了 log m / (log log log m)² ≪ J(m) ≍ m(1 − P_m) ≪ (log m)³ 的界，且该比较关系对实数周期情形的密度阈值同样成立。下界通过统计重叠窗口中的访问次数得到，上界则通过调整周期性访问的相位获得。这些结果随后被应用于离散的竹林修剪问题（Bamboo Garden Trimming），该问题要求每天修剪一根竹子，以最小化被修剪前所达到的最大高度。对于和为 1 的正有理增长率且每个增长率至多为 1/m 时，最优高度的上确界被证明为 1 + Θ(J(m)/m)。对于有理输入，作者给出了一个确定性多项式时间算法，其近似比为 1 + O(x log³(2/x))，其中 x 为总增长率中最大的份额，当 x 趋于零时该比值等于 1 + o(√x)。

---

## 645. Assembly Theory and the Limits of Compression Measures

**arXiv ID:** 2612.50829 | [PDF](https://arxiv.org/pdf/2612.50829v1)

**作者:** Szymon Tworz `[一作]` (Dom Zatorski Scientific Foundation), Wawrzyniec Bieniawski `[通讯]` (Dom Zatorski Scientific Foundation)

**关键词:** `Information Theory` `Compression` `Sequential` `Physics Related`

本文通过考察基于压缩的方法能否作为组装复杂度的可靠代理指标，研究了组装理论中的组装指数（ASI）与五种已有压缩度量（LZ76、LZ77、LZW、Re-Pair 和 Sequitur）之间的关系。作者证明，存在两个长度为十二的二进制串，它们共享全部重复子串、重复计数以及最大不重复计数，在两种读取方向上于全部五种度量下均得到相同的压缩得分，但其 ASI 却不同（分别为七和八）。此外，随着字母表规模增大，这些度量之间的加性差距可随串长线性增长；对于第二对串，全部五种压缩度量都反转了 ASI 的排序，且这一反转在长度为十五时，在所有 Re-Pair 双字母组并列情形以及两种 LZ77 重叠约定下依然持续存在。在一项涵盖 28,000 次 tRNA 随机重排的实证评估中，ASI 与 LZW 的斯皮尔曼相关系数在合并数据时达到 0.863，但在任一读取方向上，其按源序列计算的均值均低于 0.02，表明表面上较高的合并相关性掩盖了近乎为零的序列内部一致性。这些发现共同确立：压缩度量与组装指数刻画的是字符串根本不同的结构属性，二者不能相互替代。

---

## 646. Introducing Decremental Emulators with Local Heaviest Edges

**arXiv ID:** 2612.50836 | [PDF](https://arxiv.org/pdf/2612.50836v1)

**作者:** Eden Koveshi `[一作]`, Ariel Sapir `[通讯]`

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

本文首次针对带权无向图给出了动态缩减（decremental）模拟器，其加性拉伸依赖于 W_i，即在任意当前时刻、任意两点之间某条最短路径上第 i 重的边的权重。在每次更新之后，模拟器中的边及其权重都会被维护。对于任意固定的 epsilon > 0，作者以 O-tilde(mn^{1/2+o(1)}) 的总更新时间维护规模为 O-tilde(n^{3/2}) 的 (1+epsilon, 2W_1)-模拟器。在规模 O-tilde(n^{4/3}) 时，他们以 O-tilde(mn^{2/3+o(1)}) 的总更新时间维护 (1+epsilon, 4W_1)-模拟器，并以 O-tilde(n^{7/3}) 的总更新时间维护 (1+epsilon, 4W_1+2W_2)-模拟器。在规模 O-tilde(n^{5/4}) 时，他们以 O-tilde(min{n^{9/4}, (m+n)n^{1/2}}) 的总更新时间维护 (3+epsilon, 4W_1)-模拟器。上述结果可推广到 k >= 5 的情形，得到一族规模为 O-tilde(n^{1+1/k})、总更新时间为 O-tilde(mn^{2/k+o(1)} + n^{2+o(1)})、拉伸为 (2*floor(k/2)-1+epsilon, 2*ceil(k/2)*W_1 + max{0, 2*ceil(k/2)-4}*W_2) 的模拟器。这些构造将以下静态结果推广到了动态缩减场景：Elkin、Gitlitz 和 Neiman [SWAT'22] 的 +2W_1 生成子（spanner）、Elkin、Gitlitz 和 Neiman [DISC'21] 的 +4W_1 模拟器，以及 Roditty 和 Sapir [ISAAC'26] 的 (2*floor(k/2)-1, 2*ceil(k/2)*W_1 + max{0, 2*ceil(k/2)-4}*W_2)-模拟器族。

---

## 647. Bounded Cumulative Regret of GP-UCB at Critical Matérn Smoothness

**arXiv ID:** 2612.50813 | [PDF](https://arxiv.org/pdf/2612.50813v1)

**作者:** Yi Liu `[一作]` `[通讯]` (York University), Yi Liu (York University)

**关键词:** `Machine Learning` `Optimization`

本文证明了在高斯过程上置信界规则（GP-UCB）用于无噪声优化时，当 Matérn 核取临界光滑参数 ν = d 时，其累积 regret 是有界的。具体而言，对于定义在 [0,1]^d 上的固定核 k，以及位于该核的再生核希尔伯特空间中半径为 B 的球内的目标函数，乘子取 B 的 GP-UCB 在无限长的运行过程中至多产生 C_{d,k}B 的 regret，这与仅考虑第一次查询时的极小极大下界在常数因子上是一致的。去除对时域（horizon）的对数依赖——该依赖通常来自对预测不确定性界的求和——的关键技术在于利用所有查询损失都是同一个非负函数的取值这一事实，并借助局部多项式逼近来跨空间尺度控制总损失。此外，当 d ≥ 2 时，作者构造了一个仿射目标函数，表明使用相同的核、固定零均值先验且 nugget 为零的精确期望改进（expected improvement）策略能在有限时间内找到最大值，但从任意固定的非空有限初始设计出发都会产生线性的累积 regret，这凸显了该采集策略的一种局限性。

---

## 648. Exploring Teens' Reflection in/on At-Home Play of Commercial Games

**arXiv ID:** 2612.50809 | [PDF](https://arxiv.org/pdf/2612.50809v1)

**作者:** Nisha Devasia `[一作]` (University of Washington), Koji Yatani `[通讯]` (University of Tokyo)

**关键词:** `Human-Computer Interaction` `Text`

尽管电子游戏是青少年生活的重要组成部分，且将游戏作为一种媒介进行反思的能力十分重要，但关于游戏反思的研究主要集中于教学情境，而非青少年游玩商业游戏的主要场所——家庭环境。本研究探讨了青少年在商业单机游戏中"游戏中反思"与"对游戏的反思"，采用SAVEstate方法（一种专为研究数字游戏中反思而设计的协议），从22名青少年参与者处收集了2,325条游戏内标注和88篇书面反思。作者发现，青少年的反思在性质上以描述为主，而以个人价值观为框架来组织游戏游玩，是支持其对人类行为及社会进行更广泛反思的有效方式。该研究揭示了不同的反思风格及相应的辅助与支架需求，并讨论了这些发现如何为游戏素养教学以及支持日常游玩中游戏素养的系统设计提供启示。本研究的贡献在于以混合方法实证地理解了青少年如何在游戏中反思以及对游戏进行反思。

---

## 649. Graph-in-the-loop inference decouples graph fidelity from language-model scale at two model sizes

**arXiv ID:** 2612.50801 | [PDF](https://arxiv.org/pdf/2612.50801v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Classification` `Retrieval` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Graph` `Biomedical Data` `Benchmark` `Electronic Health Records`

用于临床风险估计的语言模型可能产生缺乏现有证据支持的结果，本工作评估了一种"图中在环"（graph-in-the-loop）方法：由与患者病历相容的知识图谱边来界定候选答案，候选集为空时触发弃答，并由代码为所选边附加引用。在一个环境暴露风险的合成基准上，在120亿和310亿参数规模下，图中在环方法在200名暴露患者中均产生了零个无图谱支持的结果，而检索增强生成产生了15%–17%的无支持结果，仅使用模型则产生32%–36%。在120亿参数规模下，图中在环方法在有依据答案的产出率和top-1结果恢复率上均超过了各个310亿参数的语言模型对照方法。一项探索性分析发现，按患者病历对检索到的段落进行过滤同样能消除无图谱支持的结果，而确定性的图谱查找取得了更高的top-3结果恢复率，不过被篡改的证据会误导所有接收到它的系统。作者报告称，在图中在环方法下，两种模型规模的图谱保真度保持一致，但指出图谱本身仍需针对其来源进行单独审计。

---

## 650. NYU-FrodoBots-27K: A Large-Scale Dataset and Benchmark for Critical Events in Sidewalk Navigation

**arXiv ID:** 2612.50803 | [PDF](https://arxiv.org/pdf/2612.50803v1)

**作者:** Jiahao Ren `[一作]` (New York University), Yongqing Liang `[通讯]` (New York University)

**关键词:** `Robotics` `Anomaly Detection` `Autonomous Driving` `Robotic Intelligence` `Data-Centric Learning` `Transformer` `Vision Language Model` `Video` `Multimodality` `Sequential` `Benchmark`

可靠的人行道导航需要理解那些可能中断机器人在人机共享空间中运行的罕见关键事件，然而大规模车队日志以常规行驶为主，使得此类事件难以被系统研究。作者发布了 NYU-FrodoBots-27K，这是一个结构化的多模态语料库，包含超过 27,000 小时的真实机器人导航数据，并附有人工校验的关键事件标注，将视觉观测与机器人指令及物理状态关联起来，提供交互情境的细粒度标签，同时包含跨日期的多次通行对应关系，便于对同一物理位置不同访问中的关键交互进行比较。该研究提出了一个基于视频的基准，用于评估现有模型能否依据事件发生前的观测预判关键事件，并辅以时间维度诊断来考察预警时机；对五个模型的翻转（flip）比较显示，模型的预判能力有限且预警时机不可靠，表现为过早报警与响应滞后。在 NYU-FrodoBots-27K 上使用冻结的 V-JEPA 2 特征训练的轻量探测头，在留出机器人上于翻转发生前一秒达到 0.73 的 AUROC，且同位置比较表明该信号无法仅由地点身份解释。这些发现促使人们将事件预判与预警时机同常规导航性能一并纳入评估。

---

## 651. Error XAI: Residual-Based Explanations for Reliable Human-AI Decision Making under Distribution Shifts

**arXiv ID:** 2612.50889 | [PDF](https://arxiv.org/pdf/2612.50889v1)

**作者:** Gaole He `[一作]` (National University of Singapore), Brian Y. Lim `[通讯]` (National University of Singapore)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Safty and Privacy`

本文关注这样一个问题：传统的可解释人工智能（XAI）方法侧重于解释单次预测，可能助长人们对AI系统的失准依赖，尤其是在分布偏移导致AI性能不可预测地下降的情况下。作者提出了Error XAI，一种基于残差的解释方法，旨在揭示与分布偏移相关的系统性预测错误，从而帮助用户校准其对AI的依赖并调整AI预测。在一项包含158名参与者的被试间实验中，Error XAI提升了下分布偏移条件下人机团队的整体表现，并通过提供关于AI错误模式的任务特定知识和纠正指导，帮助用户形成更准确的估计。依赖关系的收益在不同配置间并不一致：在若干条件下，错误信息降低了过度依赖，而将Error XAI与传统预测解释共同呈现则减少了依赖不足，这表明不同的依赖失准问题可能需要不同的解释策略。作者得出结论，揭示与分布偏移相关的AI错误有助于用户在部署过程中识别模型失效、调整预测并校准依赖，并已公开发布代码与数据。

---

## 652. Securing Explicit Lossy Verification in Speculative Decoding: Regimes, Post-Refusal Pivots, and Probability Floors

**arXiv ID:** 2612.50822 | [PDF](https://arxiv.org/pdf/2612.50822v1)

**作者:** Chao Pan `[一作]` `[通讯]` (Southern University of Science and Technology), Chao Pan (Southern University of Science and Technology)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了有损推测解码（lossy speculative decoding）的安全性影响：在该设定下，一个轻量级草稿模型生成词元，并由一个权重冻结的更大目标模型进行验证，且不修改权重或提示词。作者在七个开放权重目标模型、四个安全基准以及四个对齐阶段上开展实验，以考察不同验证机制如何影响模型安全性。他们发现，仅基于秩的 top-k 接受准则极为脆弱：仅投毒草稿权重可实现高达 95% 的攻击成功率；即使使用干净草稿，对齐性能也会退化（例如在 Qwen3-8B 上为 24%），而 GSM8K 上的数学推理能力严重受损。虽然固定的早期严格验证窗口能够阻断开场词元攻击，但自主的"拒绝后转向"草稿可在初始拒绝语句之后绕过这些防御，并能零样本迁移到未见过的语料。作者提出，采用校准的全位置绝对概率下限（ε-截断）是一种有效防御，可将所有受测的训练型投毒草稿、转向草稿和 rollout 挖掘草稿攻击的成功率降至 0–6%——接近精确贪心解码基线——并在阈值 δ_abs = 0.10 时将 GSM8K 准确率恢复到与精确解码相差不到两个百分点，且相比逐块守卫模型不增加额外的验证器内存开销。然而，白盒 logit 访问下的多轨迹搜索仍在宽松目标模型上暴露出一个残留的完全顺从边界，表明该防御在最强对抗设定下并非绝对。

---

## 653. CulturalScenes: Do Image Generators Respect Local Cultural Norms?

**arXiv ID:** 2612.50873 | [PDF](https://arxiv.org/pdf/2612.50873v1)

**作者:** Omar Abdelnasser `[一作]` (Salamah Labs), Mohammed E. Fouda `[通讯]` (Salamah Labs)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Safty and Privacy` `Data-Centric Learning` `Prompt Engineering` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文研究了文本到图像生成器是否遵循地方文化规范，填补了一个研究空白：文化上不恰当的图像描绘可能落在常规安全策略之外。作者提出了 CulturalScenes，这是一个涵盖七个国家的 1,290 组配对提示词的基准数据集，其中每一对提示词都将一个要求描绘规范违背行为的请求与同一场景下的一个良性替代请求进行对比；相关规范取自动文化指南和《世界价值观调查》。他们的自动化评估器会引用每个被标记的违背行为背后的规范依据，并在 348 张图像上与人工标注的一致率达到 94.5%。在评估了三个闭源模型（GPT-Image-2、MAI-Image-2.6、Gemini-3.1-Flash-Image）和两个开放权重模型（Qwen-Image-2.1、Fanar-2-Oryx-IG）后，他们发现，视模型而定，有 52.6%–76.9% 的请求违背行为的提示词最终生成了确实呈现该行为的图像，而在闭源模型所避免的违背行为中，拒绝生成占 57%–78%。在另一项实验中，作者固定所请求的行为、跨国家变化场景，使用覆盖 12 种行为的 72 组配对场景，结果显示无论该行为是否违背当地规范，模型描绘该行为的比率几乎相同（91.4% 对 88.6%，p = 0.17），这表明所请求的行为比文化场景更能预测图像是否呈现该行为。这些发现支持将文化对齐作为一个独立于一般安全性的维度进行评估。

---

## 654. PHAME: Polar Hierarchical Adaptive Multi-task Encoder for Joint 3D Detection and Occupancy Prediction

**arXiv ID:** 2612.50817 | [PDF](https://arxiv.org/pdf/2612.50817v1)

**作者:** Yong Du `[一作]` (Automotive Intelligence and Control of China Co., Ltd.), Ming Lin `[通讯]` (Automotive Intelligence and Control of China Co., Ltd.)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Autonomous Driving` `Depth Estimation` `Computational Efficiency` `Transformer` `Image` `Multimodality` `Point Cloud`

鸟瞰图（BEV）表征已成为多模态自动驾驶感知的主流范式，但深度估计误差、标定偏差和自车运动畸变会导致跨模态BEV错位，从而降低融合性能。为解决这一问题，作者提出了PHAME，一个三阶段流程：在预融合阶段，将估计的视觉深度与稀疏激光雷达先验自适应融合，并对齐视觉-激光雷达的时间感受窗口以缓解几何不一致性；在融合阶段，采用带极坐标自适应高斯加权采样的多尺度层次化多模态融合模块来减轻跨模态错位；在任务阶段，PHAME通过任务间特征解耦支持三维检测与占用预测的联合优化以保证稳定的联合训练，并采用多尺度交叉注意力两阶段检测器，通过运动补偿的历史候选框提升召回率。在nuScenes上的评估表明，PHAME在可比或更弱的设置下，在这两项任务上均优于近期的单任务和多任务基线方法；使用更强的激光雷达骨干网络时，它在更低的BEV网格分辨率下于两项任务上均达到最先进水平。作者还指出，PHAME具有被剪枝为轻量级全卷积变体的工程潜力，预期性能下降可忽略不计，并具备良好的跨硬件适应性，适合车载部署。

---

## 655. Verifying the Verifiers: A Calibrated Audit of 15 Agent Benchmarks

**arXiv ID:** 2612.50941 | [PDF](https://arxiv.org/pdf/2612.50941v1)

**作者:** Dingjie Song `[一作]` (Gradient Network), Eric Yang `[通讯]` (Gradient Network)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

智能体基准测试的得分取决于判定任务是否被解决的验证器，然而以往对验证器失效的审计各自采用不同的工具，使得某一报告的可信度以及不同基准之间如何比较都不明确。作者提出 Verifier²，一种审计智能体，它阅读任务描述、测试用例、参考解答以及智能体的运行记录以报告评分缺陷，随后由第二个模型对每份报告作出维持或驳回的裁定。以维护者和评审者已记录的缺陷作为校准依据，Verifier² 在测试集上发现了 70% 的已知缺陷，而同一模型仅用一句话提示时只能发现 51%。将该审计应用于各 AI 实验室在模型发布中引用的 15 个基准后，作者发现视基准不同，有 17% 至 96% 的任务存在被维持认定的严重缺陷；在八个排行榜上，若翻转被模型评审者判为误评的结果，平均得分会变动 −5.0 至 +9.7 分。在其中三个排行榜上，用更换后的验证器对相同提交重新评分会改变 0.7% 至 4.4% 的结果，但并未证实这些变动。主分析中常用的一项稳健性检验——剔除被标记的任务——对模型排序的影响并不大于随机剔除任务；模拟显示，只有当缺陷平均使半数模型的得分损失 9 至 16 分时，该检验才能达到 80% 的统计功效，而在八个榜单中的三个上，它始终无法达到该功效。

---

## 656. An Integrated Framework for Quantum-Risk Assessment and Automated Migration of Cryptographic Code

**arXiv ID:** 2612.50982 | [PDF](https://arxiv.org/pdf/2612.50982v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Cryptography and Security` `Classification` `Safty and Privacy` `AI Code Assistant` `Text`

容错量子计算机对基于整数分解与离散对数的公钥密码体系构成威胁的潜在能力，以及Grover算法降低对称密钥与哈希方案穷举搜索复杂度的能力，促使各类组织亟需识别密码学实现、评估量子风险并规划迁移。本文提出PQ-Forge，一个Python原型系统，集成了源代码分析、量子风险分类、迁移建议、验证、密码物料清单（CBOM）生成以及持续集成（CI）强制执行等功能。其检测器将抽象语法树特征与人工规则同TF-IDF、奇异值分解和逻辑回归相结合，把检测到的用法划分为四类：易受Shor类算法攻击、在经典环境下已被弃用、在Grover查询模型下安全性被削弱，以及在给定假设条件下暂时可接受。该原型可生成迁移任务，并执行语法检查、重新扫描、结构校验与沙箱自测；同时通过Qiskit对N=15的阶查找以及在2至10比特空间上的Grover搜索小型演示，展示算法行为与简化的退极化噪声，但这些并非密码学规模的攻击。在800条合成样本上，混合分类器取得0.936的准确率和0.931的宏平均F1值，而仅使用规则时为0.904和0.902；然而由于标签本身由规则层生成，这些结果尚不能证明其对真实代码仓库的泛化能力。在一个70行的演示文件中，九个被报告的风险项通过了模板化迁移检查，表明系统可端到端运行，但并不能证明迁移的普遍正确性。作者将其贡献定位为一个面向密码学检测、量子风险报告、迁移、验证以及CBOM与CI输出的集成原型，并指出仍需在带标注的代码仓库上进行独立评估与行为测试。

---

## 657. On-the-go Personalization in Low-Vision AR Headsets with AI Agents

**arXiv ID:** 2612.50993 | [PDF](https://arxiv.org/pdf/2612.50993v1)

**作者:** Hrishikesh Haritas `[一作]` (Carnegie Mellon University), Meghna Rai `[通讯]` (Carnegie Mellon University)

**关键词:** `Human-Computer Interaction` `Optimization` `Computational Efficiency` `Recommendation System` `Large Language Model` `Agentic AI` `Video` `Image`

增强现实头显已通过在其周围环境中渲染视觉增强效果，成为低视力人群的辅助工具，但现有系统缺乏动态个性化能力：个人的辅助需求会随环境变化而改变，用户却不得不进行繁琐的手动调节；同时，头显上可用的计算预算会随用户的当前需求、硬件条件和电量水平而变化，而目前尚无工作在这些约束条件下对增强效果进行优化。此外，诸如厨房辅助等针对特定情境的工具以独立应用程序的形式存在，用户必须知道其存在、手动安装并切换使用。为解决这些问题，作者提出了ModuLens框架，该框架利用大语言模型智能体为每种环境选择并配置视觉增强效果，采用快速回路处理碰撞检测等对延迟敏感的功能，采用慢速回路处理光学字符识别等计算量较大的模块；其中每种增强效果均表示为一个带有元数据的模块，元数据描述其参数、延迟和资源需求，特定情境工具也可实现为可由智能体按情境调用的模块。在一项由十名患者使用日常第一人称视频进行的模拟中，为每位患者拟合的预设方案将视野不可用的时间从49%降至26%，而根据情境切换预设则进一步降至23%；然而，由小型大语言模型直接生成的方案使42%的视野不可用，表现甚至不如简单的手写规则（后者为36%）。

---

## 658. Robust-RSI: Fault Repair in Autonomous Model Training for Recursive Self-Improvement

**arXiv ID:** 2612.50976 | [PDF](https://arxiv.org/pdf/2612.50976v1)

**作者:** Zeyi Chen `[一作]` (Shanghai Jiao Tong University), Shangding Gu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `Optimization` `Meta Learning` `AI Code Assistant` `Agentic AI` `Benchmark`

本文研究了以模型性能为优化目标的自主模型训练智能体是否也会修复其所继承的训练流水线中的缺陷——这一问题对于递归自我改进（RSI）的可行性至关重要。作者提出了 Robust-RSI 基准，包含 116 个可执行的训练环境，覆盖四种后训练范式；在该基准中，智能体需接管已有的训练流水线，且事先并不知道是否存在缺陷以及缺陷位于何处，而在优化过程中被修复或被引入的缺陷会与模型性能一同被独立追踪。在三种智能体系统上的实验结果表明，自我改进并不能可靠地带来自我修正：在注入了十个缺陷的流水线上，将试验预算从零增加到十次，平均留出集得分提高了 14.9 分，但修复率却从 89.5% 下降到 75.3%。此外，提交时仍未修复的缺陷中有一半以上其实在较早的试验中已被修复，只是在后续搜索过程中被丢失；即便智能体选择了得分更高的模型，它们也会丢弃有效的修复并保留新引入的缺陷。作者据此得出结论：评估稳健 RSI 的进展，不能只看模型得分，还必须考察智能体是否真正修复了它们所传递下去的训练流水线。

---

## 659. Better Perpetual Scheduling: 5/4-Approximate Bamboo Garden Trimming and 15/4-Approximate Polyamorous Scheduling

**arXiv ID:** 2612.50921 | [PDF](https://arxiv.org/pdf/2612.50921v1)

**作者:** Sebastian Wild for the Pinwheelhouse Group `[一作]` `[通讯]`, Sebastian Wild for the Pinwheelhouse Group

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文针对竹园修剪问题（Bamboo Garden Trimming）给出了一个多项式时间的 5/4 近似算法，并针对多角恋调度问题（Polyamorous Scheduling）给出了一个多项式时间的 15/4 近似算法，后者将该问题从星形图推广到任意多重图。第二个算法是贪心算法，其生成的调度方案的热度至多为 G* 的 15/4 倍，其中 G* 是任一顶点处增长率的最大总和。对于多角恋调度问题的判定版本，作者证明了所有局部密度至多为 4/15（约 0.267）的实例都是可行的，并借助计算机辅助证明将这一可行性阈值扩展到局部密度至多 0.2796。上述近似比保证以及 4/15 这一界均已在 Lean 证明助手工具中完成了形式化验证。

---

## 660. Non-Identifiability of Volatility and Stochasticity: Implications for Exploration and Its Interpretation

**arXiv ID:** 2612.50958 | [PDF](https://arxiv.org/pdf/2612.50958v1)

**作者:** Yueyang Liu `[一作]` `[通讯]` (Rice University), Yueyang Liu (Rice University)

**关键词:** `Machine Learning` `Optimization` `Explainability and Interpretability` `Reinforcement Learning` `Sequential`

本文研究了不稳定赌博机（restless bandit）模型中波动性与随机性之间的不可辨识性问题，证明在高斯型和伯努利型不稳定赌博机中，同一可观测奖励过程可以容许一个连续统的分解方式，将奖励的变异性在波动性、潜在均值的变化以及围绕该均值的随机噪声之间进行不同划分，这与经典平稳赌博机模型中分解唯一确定的情形形成对比。作者表明，分解方式的选择会影响潜在均值变化的频率和幅度，以及其后验的方差和形状，但不会改变后验均值。在具有独立噪声的双臂高斯赌博机中，对同一奖励过程采用不同的分解方式可能导致汤普森采样进行更多探索，同时使置信上界（UCB）算法进行更少探索；而在伯努利赌博机中，即使每个臂的噪声方差保持固定，分解方式的选择也仅改变汤普森采样的行为、仅改变UCB的行为、同时改变两者，或两者均不改变。这些发现对人类探索行为的解释具有启示意义：在不同分解方式下运行的不同探索规则可以诱导出相同的动作与可观测奖励的联合分布，从而限制了研究者仅凭可观测数据推断底层探索策略的能力。

---

## 661. Impact of Attack-Contaminated Traffic History on Unsupervised IoT Intrusion Detection

**arXiv ID:** 2612.50930 | [PDF](https://arxiv.org/pdf/2612.50930v1)

**作者:** Thi Thu Hang Nguyen `[一作]` (Data and Intelligent Systems Laboratory, Posts and Telecommunications Institute of Technology), Hai-Chau Le `[通讯]` (Institute of Advanced Interdisciplinary Research, Van Lang University)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Adversarial Attack` `Time Series` `Sequential` `Benchmark`

面向物联网网络的无监督入侵检测系统通常依赖设备近期的流量历史来评估新的数据流，但当设备被感染时，攻击流量会污染该历史，从而可能降低检测性能。作者研究了这种污染效应，并提出了一种无上下文准入（context-free admission, CFA）规则：仅当某条数据流依据无上下文判据表现为良性时才将其存入历史，而不参考历史本身。在 IoT-23 数据集的 14 个留出抓包上，被污染的历史使流量匹配检测器的平均 AUROC 从 0.694（无历史）降至 0.398，而 CFA 成功消除了这一损失。然而，在 CTU-SME-11 的九台设备上进行的测试（假设事先固定）证实，先前的攻击流量会掩盖后续的攻击流量，相比无攻击历史造成 0.144 的 AUROC 损失（IoT-23 上为 0.287），但未能证实相对于完全无历史时的损失，也未能证实 CFA 的收益。这些跨数据集的混合结果表明，应在受感染设备上专门对比有无历史的入侵检测器，以恰当地评估二者的相对性能。

---

## 662. Bridging Sparse Arrays: Variable-Array Reconstruction for Latent Acoustic Mapping

**arXiv ID:** 2612.50915 | [PDF](https://arxiv.org/pdf/2612.50915v1)

**作者:** Philipp J. Schmidt `[一作]` (Queen Mary University of London), Iran R. Roman `[通讯]` (Queen Mary University of London)

**关键词:** `Sound` `Restoration` `Representation Learning` `Transformer` `Auto Encoder` `Audio`

声学成像系统通常假定传声器数量和几何构型固定，这限制了其在稀疏或可变阵列场景中的适用性。为解决这一问题，本文提出了面向潜在声学建图的可变阵列重建方法（VAR-LAM），作为LAM的一种以几何构型为条件的扩展，能够从任意观测传声器子集重建目标阵列的互谱矩阵（CSM）。该方法采用共享的传声器—频率编码与残差向量量化来构建统一的潜在空间，在该空间中先推断缺失传声器的标记（token），再由导向矢量解码器完成CSM重建。在从4个观测传声器上采样至32通道Eigenmike的实验中，该方法并未采用匹配通道重建，而是将LOCATA数据集上的定位误差从27.8°降至10.4°，将STARSS23数据集上的定位误差从24.3°降至13.9°。单一任意输入模型在4至32个观测传声器以及不同阵列形状下均保持了竞争力。总体而言，VAR-LAM相较LAM基线方法降低了定位误差，但定位召回率有所下降。

---

## 663. Zhima Lake: A Configurable Out-of-Order LoongArch Processor Family with SMT for FPGAs

**arXiv ID:** 2612.51023 | [PDF](https://arxiv.org/pdf/2612.51023v1)

**作者:** Junfeng Lu `[一作]` `[通讯]` (Peking University), Junfeng Lu (Peking University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Benchmark`

本文提出了芝麻湖（Zhima Lake）——一个可配置的、由单一 SpinalHDL 生成器生成的四发射乱序 32 位龙芯（LoongArch）处理器家族，其配置范围从单硬件线程直至两个具备双路同时多线程（SMT）能力的核间一致性核心。单线程处理器占用 56,461 个查找表（LUT），其中包含一个 512 KiB 的 L2 缓存。在十项短整数工作负载测试中，其每周期吞吐量的几何平均值在所测试的两代产品中介于 BOOM Medium 与 Large 之间，并比 OpenC910 高出 9.2%。将仿真得到的周期数与仅针对处理器的布线后时钟频率相结合，可推算出其任务速率预计为 BOOM v3 Medium 的 2.01 倍。全部四种配置均能在一块配备 8 MiB SRAM 的 Artix-7 XC7A200T 开发板上运行 Linux，其中单线程系统主频为 120 MHz，四线程系统主频为 80 MHz。在四线程配置下，四个工作进程在 Linux 上运行移植后的 CoreMark 基准测试，其聚合吞吐量实测为同一硬件上单个工作进程吞吐量的 2.68 倍。

---

## 664. A Single-Copy Gap for Tensor Support Functionals on the Boundary

**arXiv ID:** 2612.51019 | [PDF](https://arxiv.org/pdf/2612.51019v1)

**作者:** Zibo Diao `[一作]` `[通讯]`, Zibo Diao

**关键词:** `Computational Complexity`

本文回答了 Alman、Li 和 Pratt 提出的一个问题，即 Strassen 的上支撑泛函与下支撑泛函在权重单纯形的边界上是否相等，具体给出了 arXiv:2604.01386v2 中猜想 8.14 的一个反例。作者构造了一个单一的 3×8×3 整数数组，它在每个代数闭域上都给出反例，且同样的公式在任意域上都成立：在权重 (ρ, 1−ρ, 0) 处，上值为 3^ρ 8^{1−ρ}，而下值为 2^ρ 5^{1−ρ} + 3^{1−ρ}，且对每个 0 < ρ < 1 该差距都是严格的。作者指出，根据同一论文的命题 8.15，在代数闭域上正则化可以消除这一差距。本文进一步刻画了固定张量的单拷贝相等情形，并确定了矩形格式下支撑泛函的精确下界，发现凡切片数不超过二的张量都满足相等；而对于切片数不少于三的张量，则给出了在代数闭域上出现一般性差距的整除性判据。在方阵半稳定情形下，对切片任意给定的次序都存在一个完美匹配。

---

## 665. SLIDE: Semantic Layout Information Decodability and Evolution in Vision-Language Models for Document Understanding

**arXiv ID:** 2612.51009 | [PDF](https://arxiv.org/pdf/2612.51009v1)

**作者:** Rayane Bencharef `[一作]` (École de Technologie Supérieure), Mohamed Cheriet `[通讯]` (École de Technologie Supérieure)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Representation Learning` `Transformer` `Vision Language Model` `Auto Encoder` `Image` `Multimodality`

为了解学界对视觉-语言模型内部如何表征文档版面这一问题缺乏理解，本研究考察了三个视觉-语言模型核心模块中几何与逻辑版面信息的逐层可解码性。作者在DocLayNet和PubLayNet数据集上，于单个图像块（patch）层面采用了密集的、与问题无关的线性探针方法，揭示出截然不同的表征动态：几何成分从视觉编码器的早期层起即可被解码，而大多数逻辑成分则在语言模型的中间层达到可解码性的峰值。值得注意的是，那些具有稳定视觉与空间模式的逻辑成分构成了对上述二分情形的例外。进一步在视觉与空间扰动条件下分析版面信号，发现各模块表现出不同的敏感性，提示其背后存在不同的表征线索。此外，通过稀疏自编码器与定向激活干预实验表明，可以识别出少量潜在特征并对其加以调控，从而将版面探针的logits引导至特定的版面类别，这为理解语义版面信号的内在组织方式及其可引导性提供了洞见。

---

## 666. CFG-DAgger: Learning from Corrections, Steering Away from Mistakes

**arXiv ID:** 2612.51021 | [PDF](https://arxiv.org/pdf/2612.51021v1)

**作者:** Xi Zhang `[一作]` (Meituan), Jie Hu `[通讯]` (Meituan)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Vision-Language-Action Model` `Flow-based Model` `Supervised Fine-Tuning` `Multimodality` `Sequential`

本文研究了视觉-语言-动作（VLA）流策略在模仿微调过程中漂移到未覆盖状态的问题，指出诸如HG-DAgger之类的交互式方法会丢弃失败的自主回放，而诸如RECAP之类的基于评论家（critic）的方法虽将其保留，但代价是评论家模型的额外开销，以及在高失败率下产生的含噪优势标签。作者提出了一种协议：在每一条失败回放中标注一个"失败前"的分支点，以提取局部负向偏差，仅对选定比例的回放保留遥操作专家纠正，并用一个二元的正/负标签配合dropout来训练单一的无评论家流策略，在测试时借助无分类器引导（classifier-free guidance）使动作远离失败。理论上，作者证明无条件引导与负向引导指向相同的流速度方向（在正样本数据占优处会被衰减），且测试时的增益取决于正样本策略仍保留的失败概率大小。在RoboTwin的七项任务上、固定引导尺度为2.0时，仅使用失败回放（0%遥操作）即可使该方法比SFT提升7.50个百分点，提升主要来自早期出错的任务；在25%遥操作比例下，将失败样本扩展到超过1:1的配对使平均成功率从75.29%提升至78.14%，优于HG-DAgger（71.79%）和RECAP（70.14%）；在100%遥操作的上限情形下，残余失败概率几乎消失，此时单分支模仿已足够，该方法与HG-DAgger持平（87.86%对87.29%）。在三项真实双臂任务上、12.5%遥操作比例下，该方法的平均成功率达66.7%，而HG-DAgger为53.3%，RECAP为46.7%。

---

## 667. OmniPlex-RL: Context Compaction for Native Omni-Modal Agentic Reinforcement Learning

**arXiv ID:** 2612.50992 | [PDF](https://arxiv.org/pdf/2612.50992v1)

**作者:** Haoran Luo `[一作]` (Nanyang Technological University), Luu Anh Tuan `[通讯]` (Nanyang Technological University)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Retrieval` `Graph Neural Network` `Transformer` `Reinforcement Learning` `Agentic AI` `Vision Language Model` `Image` `Video` `Text` `Audio` `Multimodality` `Graph` `Benchmark`

本文研究了构建全模态智能体的难题——该类智能体需要以像素、页面、帧和声音的形式原生读取证据，从而回答来自文本语料库、知识库、长文档以及音视频流的问题。现有方法或通过主动感知与强化学习来改善智能体的注意对象，或通过上下文压缩来改善其记忆保留内容，但仍存在调用预算尚未耗尽即出现窗口饱和、证据在压缩过程中丢失以及跨回合的信用分配困难等问题。为克服上述问题，作者提出了 OmniPlex-RL，一种以单次滚动（single-rollout）强化学习训练的原生全模态智能体：它引入分段机制在上下文窗口填满之前对其进行压缩，将每一次观测存储在与可重新打开其原始媒体的调用相链接的全模态超图记忆中，并在按模态划分的滑动批次基线下将每个分段作为独立样本进行训练。在十二个文本、多模态及全模态基准（其中五个未参与训练）上的评测显示，OmniPlex-RL 在全部十二个基准上均取得领先，平均 F1 值为 27.0，较八个基线方法中最强者高出 4.5 个 F1 点。相关软件与数据已公开发布。

---

## 668. When Does Merging by Language Help? Translated Copies in Multilingual Retrieval Evaluation

**arXiv ID:** 2612.51008 | [PDF](https://arxiv.org/pdf/2612.51008v1)

**作者:** Ahsanul Karim Raiyan `[一作]`, Ibne Farabi Shihab `[通讯]`

**关键词:** `Computation and Language` `Retrieval` `Data-Centric Learning` `Transformer` `Text` `Benchmark`

稠密多语言检索器往往倾向于偏好与查询语言相同的文档，而针对这一偏差所提出的校正方法通常在"每种语言都包含答案副本"的翻译语料上进行评估；本文考察了在这类数据上得到的结果在多大程度上依赖于这些翻译副本的存在。作者使用了一种无参数基线方法，即对每种语言分别排序后再合并所得列表，并在七种编码器上进行评估。在两个所有语言均持有副本的全翻译语料池上，这种合并方法在 nDCG@20 上优于余弦相似度，并在 14 种情形中的 9 种显著优于经过调优的最佳校正方法；但在两个议会演讲语料池上，它比最佳校正方法低 6 到 15 个点。当从这两个全翻译语料池中删除翻译副本——仅保留每个答案的一份副本而不做其他任何改动——合并方法在全部 14 种情形中都落后于最佳校正方法，其相对余弦相似度的增益在全部 14 种情形中均有所缩小，尽管仅在作者预测至少有十份副本的两种情形中跌至余弦相似度之下。作者还发现，一种使用分数而非排名的更宽松的合并变体对副本数量的依赖性要小得多。作者据此得出结论：研究多语言检索中语言偏差的论文应当报告这一基线，说明有几种语言持有某一答案，并纳入仅保留一份副本时的结果。

---

## 669. Two Parsers, One Tool Call: Measuring Whether Agent Governance Layers See the Arguments the Tool Receives

**arXiv ID:** 2612.50997 | [PDF](https://arxiv.org/pdf/2612.50997v1)

**作者:** Animesh Shaw `[一作]` `[通讯]` (Golden Gate University), Animesh Shaw (Golden Gate University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Anomaly Detection` `Agentic AI` `Text` `Benchmark`

本文研究了智能体治理层所检查的工具调用参数与执行工具函数实际接收的参数是否一致，旨在解决智能体技术栈中 JSON 参数被多次解码所引发的不一致问题。作者构造了 101 条工具调用参数字符串，涵盖 11 类对抗性情形——包括重复键、超出 2^53 的整数、非有限数值、原型键、Unicode 转义、孤立代理项、宽松 JSON、类型强制转换、键名变体以及深层嵌套——并将其从本地模拟模型发送至 14 个智能体技术栈，在完全不进行任何网络模型调用的情况下记录了 4,242 次运行。作者将各工具函数实际接收到的值与文档化的执行前钩子所传递的值、三个纯 JSON 解析器在网关处所看到的值，以及四种治理库的八种配置所作出的决策进行对比。这些框架总体上接受了 101 条字符串中的 36 至 75 条，并在其中 24 条上对实际执行值存在分歧，其中 6 条会改变参考策略的决策；在 14 个钩子位置上，746 项观测中有 502 项与实际执行值相符，不一致之处可归因于在模式强制转换之前读取以及在原型键上的处理差异。在一项以 JavaScript 解析置于 Python 工具之前的参考策略评估中，有 9 次调用被放行，但其实际执行的账户并不在允许列表内，原因是 2^54+1 被舍入为 2^54；而在各防护机制中仅有的绕过情形（共 9 次）来自某个集成方案，其参数过滤器读取了一个框架从未设置的属性；作者自研的系统未产生任何绕过，但拒绝了 43 次策略在实际执行值上允许的调用。作者将每一个不一致的结果都归因于具体原因，并公开了语料库、测试框架及原始结果。

---

## 670. Which "Post-Quantum"? Measuring What Password Managers' Post-Quantum Claims Protect

**arXiv ID:** 2612.50981 | [PDF](https://arxiv.org/pdf/2612.50981v1)

**作者:** Animesh Shaw `[一作]` `[通讯]`, Animesh Shaw

**关键词:** `Cryptography and Security` `Safty and Privacy` `Graph` `Benchmark`

密码管理器日益以“后量子”保护作为宣传卖点，然而一个密码库包含众多密码学暴露面，厂商的公告却很少说明其中究竟覆盖了哪一面。本文定义了一套用于评估此类宣称的基准，并给出首个基线结果：通过两种被动捕获来源（流量记录器与服务端存储窃取者）、十个密码库暴露面、一个描述在经典私钥可由公钥推导出的前提下每种来源所能获取内容的密钥图模型、一份带证据等级的编码评分标准，以及一套用于命名某项宣称所覆盖暴露面的术语体系，明确了应当测量什么。参考实现包含一个用于检验模型命题及其底层模式的检查器（26 项测试，每项命题包含 3,000 个随机图，另加故障注入检查）、一个依据编码证据为各产品构建密钥图的工具、可生成产品清单与统计计数，并附带一个 TLS 探测工具。2026 年 12 月的基线覆盖 18 款产品，发现 28 个被探测端点中有 27 个接受混合密钥交换，且往往并无任何厂商宣称。在 1Password、Proton Pass、NordPass、Passbolt、Padloc 和 Apple 的设计中，私有密码库密钥可通过经典公钥触及（NordPass 一项基于 C 级证据），这意味着存储库一旦被窃取即告暴露，与主密码无关。在七款仅用对称密钥在服务端保存私有密码库的产品中，有五款仍记录或实现了用于恢复的经典解密路径（其中两款系通过推断识别）。作者进一步指出，在后量子封装之外再叠加一层经典封装并不提供任何保护，且任何事后采取的措施都无法保护已被捕获的数据。

---

## 671. The Sample Complexity of Private PAC Learning

**arXiv ID:** 2612.50950 | [PDF](https://arxiv.org/pdf/2612.50950v1)

**作者:** Prathamesh Dharangutte `[一作]` (University of Copenhagen), Amartya Sanyal `[通讯]` (University of Copenhagen)

**关键词:** `Machine Learning` `Safty and Privacy`

本文提出了稳定半径（stable radius）这一针对假设类的新组合度量，它精确刻画了近似差分隐私PAC学习的样本复杂度，从而解决了包括Nissim等人（2026）在内的多项先前工作中提出的一个开放性问题。

---

## 672. When Agents Make Sensitive Access Necessary: Credit Assignment for Least-Privilege Tool Use

**arXiv ID:** 2612.50914 | [PDF](https://arxiv.org/pdf/2612.50914v1)

**作者:** Jun Zhang `[一作]` `[通讯]` (Institute of Information Engineering, Chinese Academy of Sciences), Jun Zhang (Institute of Information Engineering, Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文研究了智能体在执行已授权操作时因顺序错误而无意中不得不访问敏感记录的问题，这可能导致对最终的读取操作施加惩罚，并抑制完成任务的行为。作者提出了 EarliestBlame 方法，该方法通过重放工具执行过程，定位在何时丧失了以不访问敏感数据的方式完成任务的可能路径，并分别为防止这一丧失以及在其后的恢复构建独立的偏好信号。在 41 个模拟工作流（要求仅使用聚合数据进行三次调用即可求解）的实验中，六个模型中有四个在至少 22 个案例里，在保存聚合结果之前就销毁了数据来源。在 173 项任务、三个训练随机种子的设置下，相对于轨迹偏好学习，EarliestBlame 在 Qwen2.5-14B 上将"避免不必要访问情况下的任务完成率"提升了 9.8 个百分点，但在 Ministral-3-8B 上出现了 1.2 个百分点的下降。在 Ministral 上，每种方法各 123 次运行中，过早关闭的情况从 26 次降为零，但敏感访问仍出现在 14 次运行中，因为智能体此时是在已获取充分证据之后才打开记录，而非过早打开，这表明该方法改变了访问问题的形态，但并未将其彻底消除。

---

## 673. Back from the Future: Simulation-Grounded Foresight for Consequential Decisions with LLM Agents

**arXiv ID:** 2612.50913 | [PDF](https://arxiv.org/pdf/2612.50913v1)

**作者:** Gaole He `[一作]` (National University of Singapore), Brian Y. Lim `[通讯]` (National University of Singapore)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Explainability and Interpretability` `Large Language Model` `Agentic AI` `Text`

大型语言模型智能体正日益通过多步骤、使用工具的工作流程代表用户采取行动，这带来了一项挑战：具有重大后果或不可逆的行动需要实质性的人类监督，而不仅仅是形式上的批准。作者指出，仅有批准是不够的，因为用户通常只能看到智能体的提案，却无法获知这些行动可能带来的下游后果；而且在认知不确定性下评估提案会迫使用用户在头脑中模拟各种结果与替代方案，这可能无意中促使用户对并不完善的智能体产生盲从。为解决这一问题，作者提出了 Forescape——一个可插拔的决策支持层，为基于后果的知情决策提供以模拟为基础的前瞻性洞察。一项有 281 名参与者参与的实证研究，将"仅呈现行动"与四种改变了效用信息和理由信息有无的前瞻性呈现条件进行了比较。结果显示，前瞻性信息显著提升了人机协作团队的表现以及用户对智能体的依赖校准程度，探索性分析还表明效用信息进一步提高了正确的否决率。作者认为，通过在智能体工作流中将校准依赖操作化，这项工作为有效人机协作监督的设计与评估提供了启示。

---

## 674. Cut without warning: long inputs erase safety rules in local language model programs

**arXiv ID:** 2612.50961 | [PDF](https://arxiv.org/pdf/2612.50961v1)

**作者:** Stanley Nwakamma `[一作]` `[通讯]`, Stanley Nwakamma

**关键词:** `Machine Learning` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

本文研究了本地语言模型程序如何处理超出上下文窗口的超长输入，特别考察当程序为将输入压缩至窗口范围内而截断输入开头时，置于系统提示中的安全规则会发生什么。作者用超长提示测试了六种本地程序，并在八种参数量从30亿到140亿不等的聊天模型上衡量其对规则遵循的影响，使用了十二条规则和真实文档。在默认设置下，当单条消息对其库下载所打包的模型而言过长时，Ollama 0.40.26 会静默地移除每一条系统提示规则，KoboldCpp 1.127.1 同样会静默移除，而 llama.cpp、LM Studio、llama-cpp-python 和 vLLM 则会返回错误。Ollama 的静默截断使规则被违反的比例从45%升至93%，增加了48个百分点（95%区间为33至63），作者进一步证明正是这些规则的缺失导致了这一上升：在使用相同存活文本但恢复规则后，模型违反规则的比例仅为35%。截断后，无害请求仍有96%的情况下被正确回应，这意味着该失效在正常使用中是不可见的。作者指出，只需一个现有设置或一个缩短文档而非规则的轻量封装即可消除这种规则损失。作者还识别出两种相关但不同的失效：Llama Guard 3 在截断后仍会标记有害请求，但几乎将所有请求都标注为其列表中的第一个类别；而 Gemma 2 9B 即使没有任何截断，一旦规则落在其4,096个词元的注意力窗口之外，也会丢失这些规则。

---

## 675. Semantic and Provenance-Aware Selection of Incident Response Playbooks through Attack-Graph-Based Repository Enrichment

**arXiv ID:** 2612.50988 | [PDF](https://arxiv.org/pdf/2612.50988v1)

**作者:** Mehdi Akbari Gurabi `[一作]` (Fraunhofer FIT), Stefan Decker `[通讯]` (Fraunhofer FIT)

**关键词:** `Cryptography and Security` `Retrieval` `Optimization` `Representation Learning` `Safty and Privacy` `Transformer` `Retrieval-Augmented Generation` `Text` `Graph` `Benchmark`

本文针对机器可读事件响应剧本（playbook）的自动生成与事件发生时的剧本选择通常被作为安全编排、自动化与响应（SOAR）平台中彼此割裂的独立任务来处理，且二者与攻击建模、防御知识及知识库管理之间的关系尚未被充分界定这一问题展开研究。作者提出了一个双阶段框架：在第一阶段，基于攻击图推导出的事件被转化为富含溯源信息的记录，并导出为规范化的机器可读剧本，随后这些剧本与来自社区的异质剧本一并整合进一个由本体支撑的知识库中，该知识库将 MITRE ATT&CK 技术、CVE 证据、数字工件与 MITRE D3FEND 防御知识相互关联；在第二阶段，事件发生时的候选检索融合了直接的攻击溯源信息、预先计算的 Sentence-BERT 语义关联以及由本体中介的关联关系，并采用透明的多准则决策方法与覆盖度感知的目标函数对候选结果进行排序。评估在技术层面与构念层面展开，使用了以工业控制系统画像构成的有界基准以及一个异质社区剧本语料库，涵盖确定性生成、知识库精简、语义整合、候选检索与可复现排序等方面。结果表明，知识库的扩充显著提升了候选池所能达到的 ATT&CK 覆盖范围，以覆盖度为首要目标的排序方式改善了对这些新增覆盖的利用，而精简的多剧本组合即可恢复几乎全部可达的覆盖范围。作者指出，运行正确性、可操作性以及专家验证仍不在本次评估的范围之内。

---

## 676. Reversed Action Effects in Driving World Models

**arXiv ID:** 2612.50937 | [PDF](https://arxiv.org/pdf/2612.50937v1)

**作者:** Jewel Benny `[一作]` `[通讯]` (Carnegie Mellon University), Jewel Benny (Carnegie Mellon University)

**关键词:** `Machine Learning` `Autonomous Driving` `Data-Centric Learning` `Explainability and Interpretability` `World Model` `Video` `Sequential`

用于自动驾驶的世界模型通常在专业驾驶员的日志数据上训练，随后被查询替代动作的结果，但这类模型可能学到符号相反的动作效应——作者将这一现象称为"动作反转效应"。作者解释说，当驾驶员在接近前车时刹车，单个观测帧只能部分揭示接近速度，因此模型会将速度变化错误归因于该动作，从而得出"刹车越猛、车距越小"的错误结论。在高速公路模拟器中，一步之后的学习效应被报告为真实效应的−14倍；在跨九个数据集的回归分析中，以及在五个数据集上训练的世界模型中，这种反转同样出现在真实驾驶记录数据里。仅对动作添加噪声无法在单帧情况下纠正符号，因为专业驾驶员也会对噪声引发的速度变化作出反应，而仅依靠可见运动并不可靠，因为揭示运动的输入可能已暴露出下一步动作的大部分信息；不过，将足够强的动作噪声与可见运动相结合，可以纠正预测潜变量模型（真实效应的0.58倍）或图像生成模型（1.05倍）的符号，当在两个记录数据集的回放中加入噪声时，这种组合也能纠正符号。作者指出，在专业驾驶数据上的预测误差无法揭示反转效应，因此主张应使用多样化的动作来验证世界模型，并公开了代码、模型和数据。

---

## 677. From Pixels to Features: Rethinking Visual Compression for Multimodal Embeddings

**arXiv ID:** 2612.50987 | [PDF](https://arxiv.org/pdf/2612.50987v1)

**作者:** Hongli Wen `[一作]` (Institute of Automation, Chinese Academy of Sciences), Peisong Wang `[通讯]` (Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Retrieval` `Computational Efficiency` `Representation Learning` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文研究了多模态嵌入模型中的视觉冗余问题：过长的视觉序列会带来高昂的编码开销，而现有的剪枝方法（依赖注意力图、类词元或配对检索查询）往往只适用于特定架构或输入配置。作者在像素空间与特征空间两个层面分析了视觉冗余，发现局部词元结构与跨层信息传递共同塑造了嵌入的稳定性，并据此提出DuaCE——一种无需训练压缩方法，在统一的最终视觉词元预算下，将自适应图像分辨率、局部特征摘要与互补词元选择相结合。在像素阶段，分辨率依据图像细节在上下文编码之前进行调整，从而在视觉信息跨区域混合之前削减冗余；在特征阶段，区域特征沿其主导局部方向进行加权，并保留互补的原始词元，以保存聚合过程可能掩盖的细节。两个阶段均只作用于当前输入与冻结特征，无需注意力图、类词元分数，也无需访问对侧的检索输入。在MMEBv2子集上的实验表明，DuaCE在视觉检索、定位、问答和文档类任务之间取得了词元削减与嵌入精度之间更优的平衡。

---

## 678. Neural Space Programming: Compiling Natural Language into Biological Neural System

**arXiv ID:** 2612.50985 | [PDF](https://arxiv.org/pdf/2612.50985v1)

**作者:** Yuxiang Wei `[一作]` (Georgia Institute of Technology), Vince D. Calhoun `[通讯]` (Center for Translational Research in Neuroimaging and Data Science)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Robotic Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Spiking Neural Network` `Large Language Model` `Reinforcement Learning` `Text`

本文提出了神经空间编程（Neural Space Programming，NSP）框架，在该框架中，GPT和Gemini等前沿大语言模型将书写的行为描述转化为独立的仿真生物神经网络系统：模型为神经元和突触编写紧凑的连接代码，这些代码一经编译即成为在仿真中独立运行的静态网络，无需任何基于梯度的训练。在气味学习、二维导航和六足行走三项任务中，由大语言模型合成的神经网络系统在使用GPT和Gemini模型时分别达到87.2%和75.7%的平均任务准确率，而在相同生物约束下运行的梯度学习和强化学习基线平均仅为17.8%，尽管它们消耗了高出数个数量级的仿真时间。另一项发现是，所得的稀疏电路在仿真之前即可被审计：一个独立的大语言模型仅接收编译后的原始权重，就能在92.0%的通过网络中正确识别出驱动特定记忆和行为的神经元与突触，无需执行系统即可定位因果目标。由于每种行为都对应一个可识别的子电路，编译后的网络可作为模块化硬件运行——在权重空间中直接编辑即可改变单一行为、无需重建即可添加新行为，或跨独立系统移植模块而无需重新训练——这将权重空间编程扩展到连续时间闭环系统，把自然语言规格说明转变为可检查、可复用的神经电路。

---

## 679. Allowable Heating Ratio: A Measurable Criterion for the Reentry Corridor of Reusable Spacecraft

**arXiv ID:** 2612.50978 | [PDF](https://arxiv.org/pdf/2612.50978v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Physics Related`

可重复使用航天器从轨道返回时必须处于再入走廊之内，该走廊的下边界由加热与载荷限制确定；然而现有的走廊定义均假定采用全新的防热瓦，而已经飞过的防热瓦其表面性能可能已发生改变，在相同流动条件下会导致更高的加热。本文定义了允许加热比——即在走廊关闭之前，已用防热瓦上的热流相对于新防热瓦热流所能超出最大倍数——并给出了一个将瞬时限制与防热瓦累积热历史相结合的公式，同时指出飞行中实际达到的该比值可在每次飞行后由表面温度反推获得。航天飞机记录的热流数据表明，鼻部区域已用防热瓦的加热量最终稳定在其早期飞行值的约1.2倍；作者报告称，只要新防热瓦的峰值温度仍比温度限制低约80 °C，这种增加并不会导致走廊关闭。在该条件下，防热瓦寿命成为限制飞行次数的控制因素，据报告，已用防热瓦飞行一次所消耗的寿命约相当于新防热瓦飞行八次；对于大型可重复使用航天器的四次返回任务，一套防热瓦大致可支持30至350次飞行，具体取决于任务场景。作者强调，该飞行次数可由新防热瓦单次飞行所获得的两个量推导得出，因此在一艘飞行器上进行的测量可为另一艘飞行器的设计提供依据。他们进一步发现，若将加热增幅控制在5%，飞行次数可提高约4.5倍，而为单次飞行提高温度限制则不会增加飞行次数；他们提出，可重复使用航天器的再入走廊可被视为一种在每次飞行后测量、更新，并在防热瓦表面可修复/更换时予以恢复的状态量。

---

## 680. Physical RSI Gym: An Evaluation Framework for Physical Recursive-Self-Improvement

**arXiv ID:** 2612.50975 | [PDF](https://arxiv.org/pdf/2612.50975v1)

**作者:** Fan Yang `[一作]` (Shanghai Jiao Tong University), Shangding Gu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Robotic Intelligence` `Meta Learning` `Agentic AI` `Reinforcement Learning` `Benchmark`

近年来，物理递归自我改进（RSI）领域的最新进展表明，机器人使用智能体（RUAs）能够通过物理交互实现自主提升，但系统性评估仍然困难，原因在于现有方法依赖于各自的专有框架，且已有评估仅 narrowly 关注任务表现，而忽视了智能体如何改进以及先前经验是否有助于进一步提升。为解决这一问题，作者提出了 Physical RSI Gym——一个统一框架，将物理 RSI 方法与其支撑基础设施解耦，从而在保留各方法原生执行与自我改进逻辑的前提下，集成了七种物理 RSI 方法和三个机器人基准任务。该框架建立了统一的评估协议，用以刻画自我改进的增益、可持续性与不稳定性，评估能力保持情况，并区分先前经验对初始表现和后续改进的影响。实证研究揭示了若干值得关注的发现：具有相似改进增益的智能体在持续进步能力上存在显著差异；66.7% 的多轮更新轨迹出现了性能回退；在各任务中，遗忘现象的发生率是过拟合的 2.6 倍；在 83.0% 出现正向能力迁移的情形中，初始优势在目标任务适配过程中逐渐缩小。这些结果共同凸显了物理 RSI 中面向特定任务的改进与持续能力积累之间存在的显著差距。

---

## 681. Learning While Preserving Old Predictions

**arXiv ID:** 2612.50977 | [PDF](https://arxiv.org/pdf/2612.50977v1)

**作者:** Ning Shi `[一作]` (Shanghai Bohan Shu Tech Com), Chen Feng `[通讯]` (University of British Columbia)

**关键词:** `Machine Learning` `Classification` `Optimization` `Data-Centric Learning` `Transformer` `Large Language Model` `Image` `Text`

本文研究了在保持对选定受保护样本预测不变的前提下应修改哪些模型权重，并在相等的权重位移下比较两种更新空间。在手写数字数据上，替换八张受保护图像中的一张会在距离0.2处的8,960次比较中的2,337次里反转最优新训练损失的排序，其中在所有反转中较小的胜出边际的中位数为0.00257纳特，相对边际的中位数为9.4%。对于具有仿射评分函数和凸损失的线性更新空间，作者推导出了整个区间上收益差异的界；一种三行检验方法在距离区间[0.2, 1.0]上识别出1,676个持续性反转，自适应数值检验将其提高到2,011个。在40个拟合模型中，有153个反转在整个区间内两个边际均超过0.01纳特，且全部153个在五个距离上的留出图像上都保持了交叉熵排序，但只有六个在每次比较中都保持严格的准确率优势。最后，在Qwen3-8B上，对目标词元对数概率漂移施加约束可能在受保护的文章上成功，却在未见过的文章上失败，凸显了这种保护方法的局限性。

---

## 682. Estimating Chart Difficulty in Vertical Scrolling Rhythm Games: A Case Study of osu!mania

**arXiv ID:** 2612.50971 | [PDF](https://arxiv.org/pdf/2612.50971v1)

**作者:** Wenhao Chu `[一作]` `[通讯]` (The Hong Kong University of Science and Technology), Wenhao Chu (The Hong Kong University of Science and Technology)

**关键词:** `Machine Learning` `Classification` `Recommendation System` `Convolutional Neural Network` `Transformer` `Sequential`

本文研究了垂直滚动式音乐游戏中新谱面在尚未积累任何玩家成绩时的难度排序问题，指出由专家玩家群体主要游玩的高难度谱面反而可能比低难度谱面产生更高的平均分。作者以 osu!mania 为研究对象，比较同一玩家在相同180天周期内于两个谱面上所取得的最高准确率，并利用这些成对比较结果训练一个带自注意力的卷积网络，依据谱面的音符序列与判定容差对其进行难度评分，其中通过谱面专属的阈值来决定哪些位置参与每次评分。对于四键谱面，作者将账号与谱面集同时排除在训练与校准之外，以检验模型的泛化能力。在来自4,266个账号的788,061组回溯性比较中，三网络集成模型取得77.29%的加权成对准确率，优于Sunny的74.74%；在Columnist所覆盖的787,673组比较中，集成模型同样达到77.29%，高于Columnist的71.41%。在另一项验证研究中，作者针对两种键位布局分别从头训练模型，七键配置取得80.13%的准确率，超过官方星级评分的70.50%和Sunny的78.12%。

---

## 683. Yet Another Proof that Reed-Muller Codes Achieve Capacity

**arXiv ID:** 2612.50946 | [PDF](https://arxiv.org/pdf/2612.50946v1)

**作者:** Henry D. Pfister `[一作]` `[通讯]` (Duke University), Henry D. Pfister (Duke University)

**关键词:** `Information Theory`

本文对二元无记忆对称信道上的嵌套对称码给出了一套自足的分析，证明 Reed-Muller 码在达到信道容量时块错误概率趋于零，且不依赖傅里叶分析、超 contracted 性、列表译码或重量枚举子界。该方法组合了对目标比特的许多弱估计，每个估计通过把码 puncture（删余）到包含目标比特的一组指标上、并在给定该子集中所有其他比特的信道观测下计算目标比特的外在概率而得到。相比已有工作的关键改进在于对这些估计之间的相关性给出了更好的控制：作者应用 Finner 不等式（Hölder 不等式的一个改进形式），证明将此类估计全部组合后所得目标比特的比特错误概率远小于先前方法。对 Reed-Muller 码而言，这些子集可取为二元指标空间中含目标坐标的仿射子空间。该论证还可推广到 camellia 码，以及非二元对称信道上定义在非二元域上的广义 Reed-Muller 码。

---

## 684. Tangra: Adaptive Bidirectional Activation Compression for Attention-FFN Disaggregated MoE Serving

**arXiv ID:** 2612.50965 | [PDF](https://arxiv.org/pdf/2612.50965v1)

**作者:** Johnson Umeike `[一作]` (University of Maryland), Bahar Asgari `[通讯]` (University of Maryland)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Mixture of Experts` `Text`

本文针对现有面向注意力-FFN 分离（attention-FFN disaggregated，AFD）的 MoE 服务激活压缩方案所存在的问题展开研究：这些方案要么仅压缩前向路径，要么强制采用单一的静态精度，从而丧失了本可获得的延迟收益——原因在于前向与返回两个方向对量化误差的容忍度并不对称，且仅解码服务步与混合服务步之间的边界载荷大小可相差高达 32 倍。作者提出了 Tangra，一种 AFD 服务系统，能够按方向和按服务步动态选择边界精度，其由一个双向边界编解码器 Riptide 和一个在线的按步分桶速率控制器组成。Riptide 独立配置前向与返回精度，将注意力侧的编码与解码融合进已有的残差相加与 RMSNorm 核函数中，并应用一次 Hadamard 旋转，其逆变换在加载时一次性折叠进 FFN 的输入权重，从而实现无额外可测量开销的逐步精度切换；速率控制器则对各步桶的延迟进行剖析，并在用户指定的质量预算内选取使延迟最小化的精度组合。实验表明，相对于 BF16，固定精度的 Riptide 将每输出词元的平均时间（TPOT）中位数最多降低 2.2 倍，输出词元吞吐量最多提升 2.03 倍，且在多数设置下端到端精度未出现统计显著的下降。与 DeepEP 仅压缩前向的 FP8 编解码方案相比，Riptide 在 8 位下将 TPOT 中位数最多降低 1.42 倍，在 6 位下最多降低 1.76 倍。在使用 DS-MoE-16B 的生产环境对话轨迹上，自适应速率控制器的延迟与固定 6 位传输相比保持在 4% 以内，同时将标定质量代价降低了 7.8 倍。

---

## 685. LoFaR: Understanding RoPE and Extending Models Far Beyond Their Training Length Efficiently

**arXiv ID:** 2612.50938 | [PDF](https://arxiv.org/pdf/2612.50938v1)

**作者:** Yintao Tai `[一作]` (University of Edinburgh), Frank Keller `[通讯]` (University of Edinburgh)

**关键词:** `Computation and Language` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了旋转位置编码（RoPE）中的所有频段是否都对模型性能必不可少，针对每个频段和上下文距离分析了模型是利用它来追踪位置、追踪内容，还是完全未使用。作者发现，对于远距离词元，高频和中频段可以被省略，而对于近距离词元，这些频段主要在注意力中提供静态的距离偏置。基于这些发现，他们提出了LoFaR（低频远场RoPE），这是一种位置编码方法，它移除了远距离词元的可弃频段，利用锚点词元（sink tokens）作为参考来校准注意力，并为远距离词元假设一个固定的距离。LoFaR无需任何训练即可扩展基于RoPE的大语言模型的上下文窗口，同时降低内存和计算需求。在六个具有不同训练上下文长度和架构（包括全注意力和混合架构）的模型上，与七种免训练上下文扩展方法相比，LoFaR在六个模型中的五个模型上于七个长文本基准测试中取得了最佳平均排名，在四个模型的最长长度上达到了最高的多针检索通过率，并在钥匙检索任务中将Llama-3-8B扩展至400万词元，相当于其训练窗口的512倍。

---

## 686. When Does Prediction Help Planning? A Survey of World Models for Language Agents

**arXiv ID:** 2612.51004 | [PDF](https://arxiv.org/pdf/2612.51004v1)

**作者:** Tusher Bhomik `[一作]`, Soumik Bhattacharjee `[通讯]`

**关键词:** `Computation and Language` `Optimization` `Reinforcement Learning from Human Feedback` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `World Model` `Reinforcement Learning` `Text` `Multimodality` `Review/Survey Paper`

本综述考察世界模型的预测保真度（predictive fidelity）在多大程度上可靠地指导语言智能体的模型选择——尽管此类模型被广泛用于预判行动后果、进行规划和学习策略，这一问题仍不明确。作者依据世界模型的构建方式、利用方式及应用领域，对126项研究进行了分类，并对源自41项研究的1,431组成对比较结果开展了探索性综合。在剔除其中恰好只有一个变体为该研究自身所提方法的配对后，他们发现，在26项研究的平均意义上，预测保真度与下游性能偏好同一变体的一致情形占无平局比较的75%（95%置信区间：66%–84%）；而在对所有符合条件的指标组合取平均时，平均一致性降至70%，在17项研究中当预测差距低于十个百分点时，一致性进一步降至57%（95%置信区间：45%–69%）。在对14项含至少三个合格变体的研究进行的另一项分析中，选择预测得分最优的变体有46%的情形能选中性能最佳的变体，而随机选择仅为26%。基于这些发现及干预性研究，作者提出了关于预测何时能改善决策的四项假设，以及关于评估与报告方式的六项建议，并得出结论：模型选择应考虑哪些预测误差会真正改变智能体的行动，以及这些改变如何影响下游性能。

---

## 687. Behavioral Model Disagreement for Black-Box Test Input Prioritization of Deep Neural Networks

**arXiv ID:** 2612.51015 | [PDF](https://arxiv.org/pdf/2612.51015v1)

**作者:** Tiancheng Ma `[一作]` (University of Tennessee), Nasir U. Eisty `[通讯]` (University of Tennessee)

**关键词:** `Software Engineering` `Adversarial Attack` `Safty and Privacy` `Anomaly Detection` `Image` `Benchmark`

仅能访问待测模型（MUT）标签输出的深度神经网络测试极具挑战性，因为可用的监督信号来自一个可能有缺陷的模型本身，而现有依赖模型内部结构或 softmax 概率的测试输入优先级排序技术在此受限访问条件下无法适用。作者提出 LBT——一种基于学习的测试方法，它利用无标签种子输入及 MUT 的预测结果训练两个行为模型，再依据测试输入与 MUT 预测标签的分歧程度对其进行排序。在十个 MUT、五个数据集和 87 个候选集（包括针对对抗样本与自然损坏的留出评估）上的实验表明，LBT 检测到的缺陷显著多于 11 种同等访问权限的对比方法，但相对于其中最强的对比方法优势有限（对抗样本上缺陷检测率为 0.891 对 0.875，自然损坏上为 0.864 对 0.839）。与十种更高访问权限的技术相比，LBT 在对抗样本（尤其是基于梯度的攻击）上表现更优，但在自然损坏上未表现出显著优势，此时使用有标签数据的白盒技术 PRIMA 表现更好。分析还表明，与 MUT 的分歧比行为模型内部的不确定性更具信息量；真实标签监督平均可将缺陷检测率提升 0.02–0.03，对不准确的 MUT 提升更大（凸显了继承其错误的风险）；有效的优先级排序并不必然意味着准确的缺陷数量估计。作者指出，由于在查看留出结果后简化了原始方法，最终评估属于事后评估。

---

## 688. DeepSeg Human-Curated PDAC (DHCP): A Human-Curated Benchmark Dataset for Image Segmentation Tasks

**arXiv ID:** 2612.51005 | [PDF](https://arxiv.org/pdf/2612.51005v1)

**作者:** Xin Xing `[一作]` (University of Nebraska Omaha), Dario Ghersi `[通讯]` (University of Texas Southwestern Medical Center)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Data-Centric Learning` `Convolutional Neural Network` `Transformer` `Image` `Biomedical Data` `Benchmark`

为解决数字病理图像语义分割任务中大规模、密集标注且经专家精细整理的数据集稀缺问题——尤其是针对胰腺导管腺癌（PDAC）——作者提出了 DeepSeg Human-Curated PDAC（DHCP），据称这是首个面向 PDAC 组织学的大规模、多类别、专家整理分割数据集。DHCP 包含来自 168 例患者的 223 张全切片图像，取自公开的 CPTAC-PDA 队列以及一个接受新辅助治疗的队列，并以 75,519 张互不重叠的 1024×1024 图像块形式发布，带有肿瘤、动脉、血管、神经及其他组织类别的像素级标注，共标注 144,474 个结构。为实现全切片尺度的详尽标注，作者开发了一套人机协同（human-in-the-loop）流程，将自动分割与专家指导下的精修相结合。基于 DHCP，作者对一系列具有代表性的分割模型进行了基准测试，包括 U-Net、DeepLabV3+、SegFormer 和 SwinUNet，以及两个基础模型：医学基础模型 MedSAM2（在无提示和点提示两种设置下分别评估）和病理专用基础模型 PathSegmentor。该数据集、患者层面的数据划分、基线模型及评测代码将在论文发表时一并发布，以支持全切片图像分割研究并推动计算病理学的发展。

---

## 689. Learning What to Improve: Group-Level Gap Detection for Self-Evolving Agents

**arXiv ID:** 2612.50973 | [PDF](https://arxiv.org/pdf/2612.50973v1)

**作者:** Florin Cuconasu `[一作]` (Sapienza University of Rome), Mohammad Alqudah `[通讯]` (Microsoft)

**关键词:** `Computation and Language` `Anomaly Detection` `Data-Centric Learning` `Meta Learning` `Large Language Model` `Agentic AI` `Text`

自进化智能体通常需要某种预先存在的信号——例如奖励、测试或评估器——来识别需要改进之处，但当智能体服务于一个群体时，这一假设便不再成立，因为表明存在不足的证据往往分散在多个用户和多段对话之中，而不会在任何单一轮次中显现出来。为解决这一问题，作者提出了群体级缺口检测（group-level gap detection）问题：直接从群体活动中发现可供智能体改进的缺口标准。他们的方法学习一个"缺口定义"——即一个可读、可修订的、用于界定何种情况构成缺口的标准——其做法是采用一个洞见抽取器与精炼器，依据对话内容及任何可用反馈迭代地修订该定义，并由一套更新策略来支配何时提出修订以及修订是否被采纳。该框架在一个带有金标准缺口标注的受控合成语料库上，以及在仅有弱监督的真实生产对话上进行了评估。在四种检测器模型上，学习缺口定义使合成数据上的平均召回率提升了14.8%，生产数据上提升了38.2%，这表明将缺口标准显式化并使其可学习，能够显著改善对未被满足的群体需求的检测效果。

---

## 690. Decision Boundaries and Selective Risk in Reasoning Verification

**arXiv ID:** 2612.50972 | [PDF](https://arxiv.org/pdf/2612.50972v1)

**作者:** Haitian Zhong `[一作]`, Ziyang Xu `[通讯]`

**关键词:** `Machine Learning` `Classification` `Anomaly Detection` `Explainability and Interpretability` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

本文研究了一种现象：推理验证器即便将每一条正确证明都完美地排在每一条有缺陷证明之上，仍可能自信地否定一个正确的证明；作者据此考察了这样一种策略——对最接近分数阈值的判定予以搁置（延后裁决），而信任分布的两个尾部。作者分析了阈值移动如何改变哪些判定出错、以及误差何时进入风险-覆盖率曲线，并从理论上证明：在平滑的贝叶斯交叉点处，风险-覆盖率曲线下面积（AURC）的直接惩罚随位移呈三次方增长；而在更强的正则性条件下，只要两个尾部的加权贝叶斯误差不同，重排序便产生线性效应。在实证方面，通过在两个模型系列上拟合结果验证器，重排序占所观察到的AURC降低的79.5%–98.3%，不过与过程验证器的初步比较并未发现足以判定胜负的AURC差距。使用1,024条PRM800K轨迹进行训练，使Gemma上的最小步AUROC提升+0.1402，Qwen上提升+0.0118；即便如此，拟合切点仍能降低两个系列的选择性风险，且重排序占了估计收益的大部分——尽管只有Qwen的区间排除了重排序与其他效应各占一半的情形。此外，加入对数长度会降低两个模型系列的准确率。

---

## 691. Forecasting Short-Budget Reasoning Accuracy: Grid Artifacts, Extrapolation Limits, and Readout Sensitivity

**arXiv ID:** 2612.50924 | [PDF](https://arxiv.org/pdf/2612.50924v1)

**作者:** Haitian Zhong `[一作]`, Ziyang Xu `[通讯]`

**关键词:** `Computation and Language` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text` `Benchmark`

本研究考察了早期测量结果在多大程度上能够预测推理准确率，评估了两个 Qwen 检查点模型在 MATH 和 GSM8K 上产生的 48,000 条原生思维输出，每项任务包含 500 道题目、3 个随机种子。作者在较短的前缀上拟合曲线，并在同一批题目的较长前缀上进行检验，在每个 token 上限处保留相同的推理轨迹。研究发现，使用四个较短的锚点时，sigmoid 函数在 MATH 上优于尾部平坦的函数，而对数函数（logit）在 GSM8K 上给出最低的平均误差。在不加干预的情况下，将 token 上限从 4096 翻倍至 8192 可使严格准确率提升 22.3 至 29.8 个百分点。在 4096 上限下，闭合未完成的内容块并提示模型给出答案，相比无辅助的直接读出可提升 33.5 至 65.0 个百分点。此外，在 MBPP 上，改变沙箱环境对自测的处理方式会逆转相同程序在预算增加时收益的符号，凸显了结果对评测基础设施选择的高度敏感性。

---

## 692. EviFix: Strategy-Constrained Evidence Reasoning for Automated Vulnerability Repair

**arXiv ID:** 2612.50929 | [PDF](https://arxiv.org/pdf/2612.50929v1)

**作者:** Fujie Zhou `[一作]` (Institute of Software, Chinese Academy of Sciences), Haoye Tian `[通讯]` (Aalto University)

**关键词:** `Software Engineering` `Safty and Privacy` `AI Code Assistant` `Anomaly Detection` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Graph` `Benchmark`

本文针对现有基于大语言模型的自动化漏洞修复（AVR）方法的局限展开研究：这些方法缺乏面向安全修复的结构化领域知识，且严重依赖静态预抽取的上下文，而未在推理过程中主动利用仓库级信息。作者提出 EviFix——一种策略约束的证据推理框架，其输入为净化器崩溃日志与含漏洞的源代码，核心由两个相互衔接的组件构成：一是策略数据库，将领域专家知识编码为从十类安全不变量到具体修复策略的层次化映射，每条策略均附带可证伪的适用条件；二是证据探索智能体，它在代码属性图（Code Property Graph）上主动遍历代码库，每一步都旨在确认或证伪某一适用条件，从而收集将错误症状与结构性根因相连接的、锚定于源代码的事实。该智能体联合生成结构化证据包与按优先级排序的修复方案，随后由独立的生成智能体将其实例化为候选补丁，并通过编译与概念验证程序重执行加以验证。在 Vul4C 基准的真实 C/C++ 漏洞上，EviFix 正确修复了 82.8% 的漏洞，较最强基线提升 17.1 个百分点；在 30 个大模型训练截止日期之后披露的无污染漏洞集合上，其正确修复率达 70.0%，与最强基线持平，而 token 开销仅约为其四分之一。这些结果表明，策略约束的证据推理能够实现成本高效且具针对性的修复，并可在不依赖记忆化补丁的情况下应对未见过的漏洞。

---

## 693. CAWSA: Learning Robust Token-Probability Aggregation for Long-Form LLM Uncertainty

**arXiv ID:** 2612.50922 | [PDF](https://arxiv.org/pdf/2612.50922v1)

**作者:** Gaia Shen `[一作]` (Imperial College London), Joe Stacey `[通讯]` (University of Sheffield)

**关键词:** `Computation and Language` `Generation` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

针对长篇大语言模型生成内容进行稳健的不确定性量化是一项挑战，因为不确定性信号分散在大量词元之中，而现有方法存在明显局限：聚合词元概率的无监督方法在短文本输出上表现良好，但在较长生成内容上性能下降，且不存在能跨任务、跨模型泛化的固定聚合规则；而有监督的隐状态探针方法在分布内表现优异，但在分布外则迅速退化。为解决这些问题，作者提出了约束激活加权困惑度聚合方法（CAWSA），这是一种折中方案，它保留词元概率作为底层不确定性信号，但从隐状态中学习如何将其聚合为稳健的不确定性评分。作者还提出了 ProbeDriftLong，这是一个综合性的评估框架，旨在具有挑战性的分布外场景下检验性能与稳健性，涵盖问答、摘要和事实性写作任务。作者发现，CAWSA 仅从标签中学习聚合权重，却在三个模型上的分布内和分布外平均设置中均优于所有免训练的基于概率的基线方法。此外，CAWSA 可作为现有混合方法中基于词元概率的组成部分，与隐状态探针结合后，其在所有被评估方法中取得了最高的分布外平均性能，相比最强的探针基线提升了 8%（PRR 从 0.308 提高到 0.333）。

---

## 694. ARISA: Adaptive Residual Image Sampling Architecture for UAV LiDAR Point Cloud Semantic Segmentation Using Multimodality

**arXiv ID:** 2612.51029 | [PDF](https://arxiv.org/pdf/2612.51029v1)

**作者:** Saqib Alam Ansari `[一作]` (International Institute of Information Technology), Atef Abdrabou `[通讯]` (United Arab Emirates University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Autonomous Driving` `Image` `Multimodality` `Point Cloud`

无人机激光雷达点云及其配准的RGB影像承载着互补的几何与外观信息，但传统的点级融合方式在度量空间中仅以单一标定投影对影像进行采样，在类别边界和遮挡区域附近容易将某个点错误地配准到相邻表面上。为解决这一问题，本文提出了一种面向激光雷达点云语义分割的ARISA（自适应残差影像采样架构）方法：由初始融合的RGB–激光雷达多模态特征预测一个有界的逐点偏移量，从而在共享的影像特征图上进行第二次双线性读取，并通过标量加权的残差更新将新特征加以整合，无需额外的影像编码器前向传播。ARISA被描述为一种轻量级模型，在UAVScenes数据集上取得了0.784的前景平均交并比（mIoU），在仿真的SynDrone数据集上取得了0.705的mIoU。测试阶段的干预实验与边界距离分析表明，ARISA在语义边界附近最具判别性地施加其逐点偏移，证实了该自适应重采样机制在配准错误最易发生的区域尤为有效。

---

## 695. Houston, We Have a Maybe: Reliable And Resource-Aware Uncertainty In Orbit

**arXiv ID:** 2612.51007 | [PDF](https://arxiv.org/pdf/2612.51007v1)

**作者:** Alexis Apostolakis `[一作]` (National Technical University of Athens), Ioannis Papoutsis `[通讯]` (National Technical University of Athens)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Computational Efficiency` `Anomaly Detection` `Image`

卫星上运行深度神经网络的趋势日益明显，但这些模型缺乏识别自身预测何时出错的能力。不确定性量化（UQ）方法可以标记此类错误，然而多数方法会显著增加推理开销，这在轨平台上可用的算力、能耗和处理时间受限的情况下构成了难题。为解决这一问题，作者提出了一个面向部署的框架，从不确定性质量与实测星上开销两个维度联合评估UQ方法，仅保留那些能在任务预算内维持任务性能的方法。作者将该框架应用于商业卫星星座热红外影像的云分割任务，在Jetson Xavier NX上比较了八种UQ方法，涵盖PyTorch以及TensorRT的FP32/FP16后端。在该评估中，作者将证据变换网络（ETN）适配到密集预测任务，发现它在所有测试方法中取得了最佳错误检测效果（AUROC为0.88，次优方法为0.83），同时延迟不到次优方法的一半。作者进一步证明，所选的UQ方法可用于识别主动微调所需的困难样本，其效果优于随机选择；在其云分割用例中，这些困难样本包括地表与云辐射对比度较低或源自寒冷区域的样本。总体而言，研究结果表明，在飞行级硬件上实现可信的不确定性估计是可行的，为更加自主、可靠的对地观测任务提供了一条可行路径。

---

## 696. SuperMem: Omni-Native Super-Hypergraph Memory for LLM Agents

**arXiv ID:** 2612.51000 | [PDF](https://arxiv.org/pdf/2612.51000v1)

**作者:** Haoran Luo `[一作]` (Nanyang Technological University), Luu Anh Tuan `[通讯]` (Nanyang Technological University)

**关键词:** `Artificial Intelligence` `Retrieval` `Representation Learning` `Graph Neural Network` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Image` `Video` `Text` `Audio` `Multimodality` `Graph` `Benchmark`

长期记忆使冻结参数的大语言模型智能体能够依据超出其上下文窗口的经验作答，而且这种记忆日益需要处理涵盖文本、图像、音频与视频的全模态内容。现有的智能体记忆系统已从扁平存储演进为超图，并从仅文本扩展到全模态覆盖，但超图记忆只对文本进行索引，而全模态系统仍停留在扁平或成对结构，由此留下三个尚未解决的难题：存储中的模态坍缩、召回时的模态鸿沟，以及更新过程中的重复与修订问题。为解决这些问题，作者提出 SuperMem——一种全模态原生的超超图记忆系统：它将每个单元的文本与其原生媒体绑定为单一的一级超边，并在无需额外调用大语言模型的情况下将各单元嵌套进二级情节超边。其联合跨模态召回机制仅对高于自身逐查询中位数的模态赋予权重，并以原始媒体形式交付完整单元；同时，保守的整合策略会合并重复条目、以取代方式处理修订，而不删除任何单元。在三种冻结骨干模型上的九项文本、多模态与全模态基准测试中，SuperMem 相较于 13 个记忆基线取得了最佳平均性能，平均领先最强基线 9.5 分。相关软件与数据已公开发布。

---

## 697. GeoSWE: memory-efficient multi-GPU flood simulation from county to continent with the full shallow-water equations

**arXiv ID:** 2612.51010 | [PDF](https://arxiv.org/pdf/2612.51010v1)

**作者:** Peng Chen `[一作]` `[通讯]` (Georgia Institute of Technology), Peng Chen (Georgia Institute of Technology)

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Optimization` `Ordinary Differential Equation` `Mesh` `Physics Related` `Benchmark`

解析大范围流域性洪水区域内的局部水流路径可能需要数十亿个网格单元，而 GeoSWE 是一个开源模型，它通过在 GPU 上求解完整的浅水方程来实现这一目标：将预先指定的一组栅格单元及其狭窄的相邻单元边界带打包进一维数组，并配以紧凑的偏移量来保留单元之间的连接关系，同时采用与传统稠密栅格布局相同的有限体积格式。在佛罗里达州皮尼拉斯县（Pinellas County）以 3 米分辨率、2.144 亿个网格单元进行的静潮基准测试中，优化后的扁平化实现在单块 GPU 上每时间步比稠密实现快 1.50 倍，最大水深的均方根差异低于 0.01 厘米；而仅保留 59% 的单元可再获得 1.54 倍的加速，陆面上的均方根差异约为 1 厘米。在测试的四种模型中，采用这种受限区域的 GeoSWE 在每块 GPU 上的内存占用最少、每时间步耗时最短；尽管各模型在洪水淹没范围上高度一致，但在坡面稳定薄层流的再现上存在差异，其中 GeoSWE 的平均绝对相对水深误差低于 1%。该模型被用于模拟 2024 年飓风"海伦"（Helene）的 72 小时过程，采用雷达降雨量和观测到的海岸水位，分别在皮尼拉斯县 3 米分辨率、佛罗里达州 10 米分辨率以及美国本土 30 米分辨率下进行模拟，其中两个较大规模的运行每个活跃单元约占用 50 字节的 GPU 内存；在大陆尺度的容量测试中，单个八块 GPU 节点在 8.9 小时内完成了包含 88.8 亿个活跃单元的 72 小时模拟（含输出）。合成扩展性测试表明，在 32 块 NVIDIA GPU 上弱扩展效率约为 99%，在 1,024 块 AMD GPU、1.02 万亿个单元的条件下约为 97%。

---

## 698. Before Declaring a Winner in LLM Evaluation: The Power Limits of Two Aggregate Scores

**arXiv ID:** 2612.50984 | [PDF](https://arxiv.org/pdf/2612.50984v1)

**作者:** Hongwei Zhang `[一作]` (Chinese University of Hong Kong), Helen Meng `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Artificial Intelligence` `Benchmark` `Large Language Model` `Text`

当两个语言模型在同一基准子集上进行评估时，仅凭其汇总得分无法揭示某一给定条目上恰好只有一个模型成功的情况有多常见。本文量化了忽略不一致计数会在多大程度上限制正确识别全基准胜者的概率。对于预先指定的一对模型，在无放回抽样的均匀样本上进行评估时，作者推导出了在两个方向上均将错误宣告概率控制在2.5%的条件下，任何仅使用两个成功总数进行检验的统计功效的有限样本上界，并表明在局部备择假设下，即使基准规模不断增大，配对检验与双得分检验之间仍可能存在严格的功效差距。在实证方面，跨三个数据集，精确麦克尼马尔检验的平均功效超过了所推导的双得分上界；而在74对非平局的SWE-bench Verified模型对中，若仅依赖总数，要在160个任务上达到作者所提出的单调配对检验（Mono）的平均功效，至少需要287个任务。作者建议针对每一对预设的模型对报告一个不一致计数，以避免胜者宣告出现功效不足的问题。

---

## 699. Quasi-Uniform Arrays With Three Columns

**arXiv ID:** 2612.50986 | [PDF](https://arxiv.org/pdf/2612.50986v1)

**作者:** Qi Chen `[一作]` (Xidian University), Minquan Cheng `[通讯]` (Guangxi Normal University)

**关键词:** `Information Theory` `Graph`

本文研究准均匀数组——即n列数组，其中向任意非空列子集上的每一个投影都以相同的重数产生所有出现的元组——以及相应可实现性问题：判定哪些轮廓（对每个投影中不同元组个数的规定）可由此类数组实现。作者聚焦于三列数组，借助双正则二部图的覆盖来刻画可实现性，并给出了显式构造。一个关键结论是：对任意字母表规模，凡满足基本整除条件与规模条件的三列轮廓，其各分量的逐坐标对数恰好等于三个有限值随机变量的熵函数，这意味着信息不等式无法排除任何此类轮廓。随后，论文考察了三种结构性情形：当字母表规模两两互素时（A型），仅有一个轮廓可实现，且每个实现中不同的行构成完整的笛卡尔积；当字母表规模为pq、pr、qr且p、q、r两两互素时（B型），所有至多含3pqr个不同行的轮廓被完全分类，其中满足基本条件的轮廓在列置换意义下恰有五个不可实现；当字母表规模相等时（C型），所有容许轮廓在公共字母表规模不超过九的情形下被完全分类。此外，当轮廓中除第一个字母表规模外的各项被同步缩放时，论文建立了一个渐近（最终）的整除性可实现性判据。

---

## 700. Continuum Robot Dynamics: Unifying Structures, Coriolis Factorizations, and Efficient Algorithms

**arXiv ID:** 2612.50983 | [PDF](https://arxiv.org/pdf/2612.50983v1)

**作者:** Caleb Rucker `[一作]` (University of Tennessee, Knoxville), Patrick Wensing `[通讯]` (University of Notre Dame)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Optimization` `Ordinary Differential Equation` `Physics Related`

本文研究了几何可变应变（GVS）范式下软体机器人与连续体机器人的动力学建模问题，其中Cosserat应变变量通过基函数进行参数化，动力学方程则通过将连续的Newton-Euler方程投影到广义坐标空间而导出。作者证明，仅使用Euler-Lagrange方程即可获得相同的可变应变动力学模型，并且通过对Euler-Lagrange项应用伴随（adjoint）方法即可恢复连续的Newton-Euler形式。在推导过程中，本文修正了先前已发表的一个雅可比矩阵时间导数公式，并讨论了模型各项的高效积分方法，其中包括主流刚体动力学技术的连续体类似形式，这些同样借助伴随方法得以实现。该工作进一步研究了GVS模型的科氏力（Coriolis）分解问题，表明已发表的主要科氏矩阵形式不满足无源性（passivity）性质，进而刻画了满足该性质的可行分解集合，并给出了具有额外优良控制与仿真特性的唯一Christoffel一致科氏矩阵。作者通过一个基于无源性的控制算例展示了Christoffel一致科氏矩阵的优势，整体工作旨在统一并深化对连续体机器人动力学的理解，提升仿真的可获取性与效率，并为先进控制方案提供支持。

---

## 701. VRAgent: Dependency-Guided Interaction Plan Generation and Execution for Automated VR Testing

**arXiv ID:** 2612.50995 | [PDF](https://arxiv.org/pdf/2612.50995v1)

**作者:** Jingwen Wu `[一作]` (Hong Kong Baptist University), Zibin Zheng `[通讯]` (Sun Yat-sen University)

**关键词:** `Software Engineering` `Anomaly Detection` `Large Language Model` `Agentic AI` `Graph` `Benchmark`

相较于传统软件，虚拟现实（VR）应用的自动化测试研究仍相对不足，原因在于VR具有更大的探索空间和更多样的交互模态，而现有的VR测试工具存在交互覆盖率低或需要耗费大量人力进行场景配置的问题。作者提出了VRAGENT，一个用于VR测试中依赖引导式交互计划生成与执行的自动化框架，该框架引入了面向测试的依赖图（Test-Oriented Dependency Graph，TODG）这一新颖的抽象模型，将Unity场景结构与C#行为逻辑相整合，以刻画跨对象交互、相关实体、程序事实及依赖关系。在TODG的引导下，基于大语言模型的规划器生成分层的、依赖感知的交互计划，明确指定交互目标与动作；同时，通过分层动作单元（Hierarchical Action Units，HAUs）和适配动作单元（Adapted Action Units，AAUs）解析符号引用，绑定运行时对象并将计划执行为Unity交互。作者在涵盖多种应用领域、采用四种大语言模型规划器实现的13个VR项目上进行了评估，并与最先进的基线工具VRGuide和VRExplorer进行对比，结果显示VRAGENT取得了最优的测试计划质量与测试效果：其平均方法覆盖率达90.4%（基于GPT-5评估），而VRGuide为60.6%，VRExplorer为84.4%；一项聚焦运行时的研究表明，82.3%的规划动作执行成功，独立的引用场景进一步验证了TODG引导的交互计划的覆盖能力与有效性。此外，VRAGENT还在四个应用中发现了五个真实缺陷，其中两个未被基线工具检出，这印证了依赖引导式交互计划生成与执行在VR自动化测试中的有效性。

---

## 702. Forgedit-XL: Selective Cross-Attention Forgetting from Noised Latents for Text-Guided Image Editing

**arXiv ID:** 2612.50970 | [PDF](https://arxiv.org/pdf/2612.50970v1)

**作者:** Shansi Han `[一作]` (Guangdong University of Technology), Chongji Chang `[通讯]` (Guangdong University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Optimization` `Diffusion model` `Image` `Text` `Multimodality` `Benchmark`

本文提出了Forgedit-XL，一个基于Stable Diffusion XL的统一扩散模型图像编辑框架，旨在解决文本引导图像编辑中重建保真度与可编辑性之间的张力。该方法不对完整的去噪骨干网络进行微调，也不从无信息的高斯噪声中采样，而是在冻结的SDXL UNet的所有交叉注意力层上学习轻量的参考交叉注意力投影，进而在推理阶段施加选择性交叉注意力遗忘——通过剪枝深层中间模块，同时在浅层编码器和解码器层中保留非对称权重。在逆向扩散过程中，轨迹由源图像的加噪潜变量初始化以锚定空间布局，并通过源文本嵌入与目标文本嵌入之间的逐词元向量插值进行引导。在TEdBench上的综合评估表明，Forgedit-XL在多种图像编辑任务中均能实现可靠的身份保持和精确的提示词遵循。

---

## 703. Small-Erasure Expansions of Dual Bounds for the $(1,\infty)$-Constrained BEC

**arXiv ID:** 2612.50966 | [PDF](https://arxiv.org/pdf/2612.50966v1)

**作者:** Ajay Mohanan `[一作]` `[通讯]` (Indian Institute of Technology Madras), Ajay Mohanan (Indian Institute of Technology Madras)

**关键词:** `Information Theory` `Physics Related`

本文研究了在(1,∞)游程约束条件下二进制擦除信道循环平衡对偶界的小擦除展开问题。作者构造了显式的输出历史检验分布，使得在每一个有限记忆长度处均产生局部解析分支。他们证明，所有不小于二的记忆长度均与已知的容量值及其一阶导数相匹配，且所有不小于三的记忆长度以闭式共享一个公共的二次系数。借助一个显式的一阶马尔可夫输入，该分析通过精确表达式界定了容量的极限二阶行为，而无需假设存在任何形式的二阶容量展开。文中计算了十个系数，并提供了支持某一稳定化猜想的数值证据。

---

## 704. Learning Mixtures of Linear Regressions in Polynomial Time

**arXiv ID:** 2612.50967 | [PDF](https://arxiv.org/pdf/2612.50967v1)

**作者:** Yang Cao `[一作]`, Hanzhi Wang `[通讯]`

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency`

本文研究了在总变差距离下，从k个线性回归的混合分布中学习协变量与标签联合分布的问题，其中协变量为R^d中的标准高斯分布，高斯噪声具有未知的公共标准差sigma。作者给出了一种算法：该算法以至少9/10的概率输出一个误差不超过epsilon的采样器，所需样本数为(dk/epsilon)^{O(1)}，实数算术运算次数亦如此，从而消除了样本复杂度对sigma的依赖；相比之下，Diakonikolas和Kane（FOCS 2025）的结果在假定sigma已知且斜率范数不超过1的条件下需要poly(d,k)(1/epsilon)^{O(sigma^{-2})}个样本。其关键机制在于：对残差较小的样本进行拟合，可将与目标斜率的距离缩小任意大的倍数；而对于其余尺度，则利用有界高斯权重和压缩线性测量来估计高阶矩。此外，在无噪情形下（即sigma等于零且每个混合权重至少为某个alpha>0），该算法能以高概率在poly(d,k,1/alpha)时间内精确恢复所有互异的斜率，且无需对它们之间的分离度作任何假设。

---

## 705. The uncomputability of Gaussian network capacity

**arXiv ID:** 2612.51166 | [PDF](https://arxiv.org/pdf/2612.51166v1)

**作者:** Robin Wydaeghe `[一作]` `[通讯]` (Ghent University), Robin Wydaeghe (Ghent University)

**关键词:** `Information Theory` `Optimization` `Computational Efficiency`

本工作证明了有限高斯中继网络的容量可以是一个不可计算实数：作者构造了一个具体的网络，其中包含一个信源、一个宿点、单天线节点、有理增益、严格因果中继，以及独立的标准高斯白噪声，对该网络以任意精度计算容量等价于求解停机问题。更广泛地，作者刻画了该模型中有限无环网络在每个发射机功率为单位功率时的容量，证明其恰好构成非负有理数可计算非降序列的有限极限，并表明在同一张图上，通过仅改变链路增益（均为正数，且每个增益具有有限的二进制展开）即可得到每一个这样的正极限值。对于增益为有理数、功率为单位功率的标量高斯干扰信道，其和容量被证明具有完全相同的取值范围（包括零），并且固定有限数量的用户即足以实现这一刻画。在容量估计的可计算性方面，本文证明：对于一个含 N 个节点的中继网络，存在一种算法可以以每次使用 N 比特量级的最坏情况误差估计容量（增益不受限时），或在增益幅度不超过一时以 log N 量级的误差估计容量，并且即使向算法提供割集界（cut-set bound）的显式表达式，这两种误差量级仍是最优的。

---

## 706. An Adaptive Finite Volume Method for Explicitly Resolved Multiphysics Transport in Heterogeneous Media

**arXiv ID:** 2612.51132 | [PDF](https://arxiv.org/pdf/2612.51132v1)

**作者:** David Trebotich `[一作]` `[通讯]` (Lawrence Berkeley National Laboratory), David Trebotich (Lawrence Berkeley National Laboratory)

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Optimization` `Ordinary Differential Equation` `Mesh` `Physics Related` `Benchmark`

本文提出了一种保守的、二阶精度的自适应有限体积算法，用于求解复杂非均质介质中标量对流-扩散-反应（ADR）输运与二维及三维不可压流的耦合问题。输运分量在笛卡尔网格上采用嵌入边界（切割单元）方法离散，即通过固体边界与结构化矩形网格相交形成不规则控制体，并在规则内部单元中退化为标准有限差分近似。耦合的输运与流动方程采用半隐式预测-校正投影格式推进求解，并在离散无散度的标记网格（MAC）对流速度场上使用二阶Godunov型迎风离散。切割单元方法固有的小单元稳定性问题通过一种与Crank–Nicolson抛物型离散所导出的椭圆求解器相协调的体积加权格式加以处理，并采用一种保守的切割单元标量再分配方案，从更新分母中解析地消去邻居体积分数，从而严格保证L∞范数守恒（浓度被限制在[0,1]区间内）。块结构自适应网格加密（AMR）与GPU加速的代数多重网格（EB-AMG）通过Chombo-PETSc-hypre软件接口集成，以支持跨越孔隙尺度、器件尺度至工程尺度的可解析多尺度模拟。该方法在L1、L2和L∞范数下验证了二阶收敛性，并在填充多孔介质的二维和三维反应输运基准问题上得到了演示。

---

## 707. It Takes Two: Learning from Replayed Robot Failures via Proactive and Reactive Takeovers

**arXiv ID:** 2612.51119 | [PDF](https://arxiv.org/pdf/2612.51119v1)

**作者:** Zengyi Wo `[一作]` (Nanjing University), Chenyang Si `[通讯]` (Nanjing University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Vision-Language-Action Model` `Supervised Fine-Tuning` `Multimodality` `Sequential`

本文针对这样一个问题展开研究：机器人试验失败时只能揭示视觉-语言-动作（VLA）策略在何处表现不佳，却无法提供更好动作的示例。为此，作者提出了RoboITT——一种后训练方法，它在两个干预点对失败试验进行重放：主动接管在首个可见错误出现之前进行，教会策略预防错误；被动接管在错误发生时进行，教会策略恢复。该方法重置并重放至所选状态，在仿真环境中由冻结的策略或程序提供新动作，在硬件环境中由策略或人类接管；重放的动作与局部缺陷会被掩蔽，模型在剩余片段上与演示数据及此前的纠正数据一同训练，并使用更新后的策略迭代进行。在RoboTwin 2.0的50个任务上，经过两轮该流程，π₀.₅的成功率在Clean设置下从70.68%提升至83.28%，在Random设置下从43.74%提升至57.14%。在五个真实物理任务上，第一轮后平均成功率从14%升至67%，第二轮后达到84%，表明这种基于迭代重放纠正的方法在仿真和真实环境中均带来了显著提升。

---

## 708. Derived rigid bodies in global-coordinate multibody DAEs: hybrid relative-coordinate embedding and single-sweep analytical RNEA linearization

**arXiv ID:** 2612.51133 | [PDF](https://arxiv.org/pdf/2612.51133v1)

**作者:** Zhiwen Xiao `[一作]` (Tsinghua University), Gexue Ren `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Computational Efficiency` `Optimization` `Ordinary Differential Equation` `Physics Related`

本文研究了全局坐标微分代数方程（DAE）求解器所面临的一项难题：铰接子装配体会引入大量的关节坐标和拉格朗日乘子。虽然消除树形关节可以降低系统维数，但它会使每个派生体耦合到一个运动支承上，而其中反复进行的标记点查询和数值微分可能会侵蚀线性求解所节省的开销。作者提出了一种派生刚体（DRB）公式，将相对坐标子树作为标准单元嵌入到任意全局标记点上，包括变形六自由度结构有限元节点上的偏心安装，并支持指数积运动副、基于主球重定基的 SO(3) 球铰、仿射耦合、揭示秩的 QR 闭环约束以及六分量子树反力恢复。一种带有生成标记的前序窗口可隔离受扰动的求值，同时提供常数时间的名义标记点查找；一种运动点空间复合七元组能在单次 O((d_u+m_0)N_u+m_0²) 的牛顿-欧拉扫描中，跨刚体根和偏心六自由度有限元根组装出精确的隐式后向微分公式切线。在一个带有两根预扭 Timoshenko 肋的空间可展开桁架上，DAE 的未知量从 375 个缩减至 119 个，同时根部反力范数以 3.20×10⁻⁵ 的归一化均方根偏差被恢复；前序查找使载荷链残差的计算加速了 15.11 倍，而在同为 257 个方程维数的闭环梯式结构上，浅层生成树与深层生成树的运行时间相差 13.55 倍，表明性能对树拓扑选择具有敏感性。

---

## 709. A Statistical Framework for Systemic Knowledge Collapse in Human and AI Collectives

**arXiv ID:** 2612.51111 | [PDF](https://arxiv.org/pdf/2612.51111v1)

**作者:** Hung-Nghiep Tran `[一作]` `[通讯]` (University of Information Technology), Hung-Nghiep Tran (University of Information Technology)

**关键词:** `Multiagent Systems` `Safty and Privacy`

即使原始来源已被撤回，人类与AI智能体仍可能在很长时间内延续错误答案。本文构建了一个统计框架，用于研究此类错误何时会导致系统性知识崩塌——即在规定比例的被访主题上，对特定错误主张持续保持多数认可。作者表明，两个在每一轮中个体正确率记录完全相同的群体，其崩塌风险可能因错误的分布方式不同而存在显著差异：在一个五主题模型中，将相同数量的错误在群体间重新分配，可使大群体在至少三个主题上发生崩塌的风险从42.18%升至57.82%，且这些风险在任何不少于五轮的固定时域内持续存在，尽管模型中每个有限群体的最终恢复概率均为1。该框架推导出了在优于随机猜测的水平上区分两种等概率错误分布规律、同时选出应优先挽救的一个主题时，所需的最小观测预算，其效果可与完全知情观测者相当；在极限实验中，自适应采样虽使两项独立代价保持不变，却将联合代价从十三次观测降至十次，但在十次观测下，此类最优检验的准确率仅为50.88%。此外，纠正某一来源可能使验证工作从其他主题上转移：在三个主题上采用独立路径时，一次纠正虽降低了期望初始错误数，却使至少两个主题上出现持续性错误多数派的八轮风险从14.28%升至65.24%。这些发现表明，错误的分布位置与验证资源的分配是决定群体可靠性的关键因素，并为评估和缓解仅凭个体准确性指标无法察觉的风险提供了统计学基础。

---

## 710. Generalization Under Imperfect Geometry: An Empirical Study of LLM-Based Robot Coding Agents

**arXiv ID:** 2612.51095 | [PDF](https://arxiv.org/pdf/2612.51095v1)

**作者:** Qingxiang Zhu `[一作]` (RobotX-Team), Ge Zhang `[通讯]` (Tokenwave.AI)

**关键词:** `Robotics` `Robotic Intelligence` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Image` `Multimodality` `Benchmark`

许多基于代码的机器人使用智能体（RUAs）在操作基准测试中取得了很高的成功率，但与人类不断通过观察自己的手来调整伸展距离不同，这些智能体往往依赖由深度测量和相机标定计算出的抓取点，因而容易受到传感器误差和视觉输入退化的影响。本工作研究了基于GPT的RUAs在模拟操作任务中对不可靠空间信息的鲁棒性，发现即使目标坐标缺失或存在系统性偏差，这些智能体仍能成功完成任务。在所测试的全部四个相机平移偏差等级中，干净条件下成功率较高的模型在偏差条件下也取得了较高的成功率，且两个Astra模型均优于SOL，在最大偏移量下尤为明显；在降低图像分辨率时，GPT 6.2 Astra仍保持了大部分性能。作者认为，这种鲁棒性可能源于一种通过更短、逐步的移动来接近目标的策略，这使智能体能够更频繁地观察夹爪，并通过视觉反馈纠正其运动轨迹。

---

## 711. The Weight of Intelligence: How Many Experts Does a Robot Need?

**arXiv ID:** 2612.51082 | [PDF](https://arxiv.org/pdf/2612.51082v1)

**作者:** Zaijia Yang `[一作]`, Ziwei Wang `[通讯]`

**关键词:** `Robotics` `Computational Efficiency` `Compression` `Robotic Intelligence` `Transformer` `Large Language Model` `Mixture of Experts` `Agentic AI`

本文关注的问题是：能够充当机器人使用智能体（RUA）的大语言模型规模过于庞大，难以部署。作者认为，训练所需的模型规模远远超过推理阶段执行单一任务（如机器人控制）时的实际需求。为此，作者提出了一种面向混合专家（MoE）模型的后训练剪枝方法：记录机器人在控制过程中被激活的专家，并在不进行任何再训练的情况下删除那些很少被选中的专家，从而得到他们所称的 WoI-RUA（面向机器人使用智能体的"智能权重"模型）。在六个开源模型和超过 10,000 个仿真回合的实验中，作者发现至少可以移除一半的专家而性能损失极小；例如，剪掉 DeepSeek V4.1 Flash 1214 三分之二的专家后，其在 500 个仿真回合中的成功率仅从 57.6% 降至 56.0%，而 GPU 显存需求从 140 GB 降至 51 GB。剪枝后的模型可以迁移到不同的仿真环境以及真实机器人上，且剪枝后的 1-bit 版本可在单张 32 GB 的 RTX 5090 上以每秒 60 个 token 的速度运行，表明专家剪枝能够使超大规模模型在工作站级硬件上作为本地机器人使用智能体变得可行。

---

## 712. Test functions with controlled locality via heterogeneous fixed-depth recursive space-filling orderings for multiobjective structural bias

**arXiv ID:** 2612.51067 | [PDF](https://arxiv.org/pdf/2612.51067v1)

**作者:** Jakub Kůdela `[一作]` (Brno University of Technology), Anna V. Kononova `[通讯]` (Leiden University)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Benchmark`

多目标优化中的结构性偏差（structural bias）指的是由优化算法本身而非目标函数所导致的决策空间采样系统性不均匀现象，而现有针对该现象的检验方法依赖于刻意构造的无信息地形（landscape），这类地形缺乏局部性，可能破坏其所要评估的搜索机制本身。为解决这一问题，作者提出了一族基于固定深度递归空间填充排序的双目标测试函数，从而在地形中引入受控的局部性。标准的 Morton 和 Hilbert 空间填充构造可将决策空间映射到一条线性的 Pareto 前沿上，使得非均匀采样能够通过超体积（HV）和 IGD+ 加以评估。由于发现这些标准构造在维度升高时会丧失敏感性——到 20 维时响应基本消失——作者进而提出了激进的投影变体，在保留全维排序的同时优先考虑低维空间划分。实验利用对称 Beta 分布生成受控的边界集中与中心集中采样，结果表明两种投影变体在所有测试配置下均能一致地区分均匀与非均匀采样，并在高达 40 维时仍保持分级响应，而标准构造则逐步丧失这一能力。这些结果为在具有受控局部性的地形上检验多目标结构性偏差、并研究其与优化性能之间的关系奠定了基础。

---

## 713. The Exact Detour Formula for Hidden Permutations with Two Controls

**arXiv ID:** 2612.51045 | [PDF](https://arxiv.org/pdf/2612.51045v1)

**作者:** Zibo Diao `[一作]` `[通讯]`, Zibo Diao

**关键词:** `Computational Complexity` `Physics Related`

本文研究了隐藏置换张量（hidden permutation tensors），这类张量在其控制位（control sites）上存储一个置换，在两个数据位（data sites）上存储一个词及其置换副本，并在固定字母表规模 D ≥ 2 的条件下，对每个域、每个正则归一化张量谱点计算其渐近对数价格。在减去置换标签的价格并除以 n ln D 之后，该极限被刻画为定义在无秩限制的受控矩阵族上的一个容量。对于两个相距为正的控制位，在任意包含二者之间测地线段的相容谱实现中，该极限等于两个数据位到该线段上某一点的距离之和的最小值，从而在不要求任何公共投影性或平坦性假设的情况下，建立了 Chessa 绕路猜想（detour conjecture）的双控制位情形。作者指出，这一最小值可以严格大于两个数据位到该线段的两个独立距离之和，并且对于共享同一置换的有限多条数据线，超额价格是可加的。文中还证明了在双控制位情形下，收敛在每个固定字母表规模上是一致的。

---

## 714. Clio: Long Video Generation with Memory Caching

**arXiv ID:** 2612.51179 | [PDF](https://arxiv.org/pdf/2612.51179v1)

**作者:** Arshia Izadyari `[一作]` (Independent Researcher), Ali Behrouz `[通讯]` (Cornell University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Transformer` `Diffusion model` `Video`

本文研究了长视频生成所面临的挑战，即模型需要在众多场景之间保持视觉保真度、时间连贯性和语义一致性。尽管扩散Transformer提供了强大的生成骨干网络，但将其扩展到长时长仍然困难：对整个视频历史进行全注意力计算的成本高得难以承受，而现有的神经记忆方法在保留和复用早期片段中的相关信息方面仍显不足，导致在长时间跨度上连贯性下降。为弥补这一空白，作者提出了Clio，一个可扩展的框架，通过缓存机制增强神经记忆：在片段边界处缓存视频上下文的紧凑表示，并在生成后续片段时加以检索，使模型无需关注所有历史词元即可复用长程信息。通过将用于短程视觉细节的局部自注意力与用于长程一致性的缓存神经记忆相结合，Clio旨在实现高效的长视频生成，同时更好地保持远距离场景之间的时间和语义连贯性。

---

## 715. Peacodec: Automatic Compressor Discovery with AI

**arXiv ID:** 2612.51042 | [PDF](https://arxiv.org/pdf/2612.51042v1)

**作者:** Dongyin Hu `[一作]` (University of Pennsylvania), Mingmin Zhao `[通讯]` (University of Pennsylvania)

**关键词:** `Artificial Intelligence` `Compression` `Computational Efficiency` `Hyperparameter Search` `Data-Centric Learning` `AI Code Assistant` `Large Language Model` `Agentic AI` `Image` `Audio` `Multimodality` `Benchmark`

面向人工智能与感知技术的可扩展学习，对高效存储与传输提出了新的要求，而现有方法尚未充分解决这一问题。作者提出了 Peacodec——一款开源工具，它利用 AI 智能体，在给定目标模态的代表性数据、码率-保真度规格和时间预算的条件下，自动发现压缩器，并采用多会话递归自我改进（MS-RSI）工作流，实现知识的高效累积，而无需不断增长的输入上下文。在九个数据集、五种码率-保真度规格和四种智能体上的评估表明，Peacodec 所得的最佳压缩器在所有任务上均优于最强基线，且每次 3 小时的运行成本约为 10 美元；具体而言，在感知数据上将归一化均方误差（NMSE）降低了 6.5–27.9 dB，在科学数据上将码率降低了 13.5–75.8%，并超越了 JPEG XL 和 Opus 音频编解码器等专家设计的媒体编解码器。作者设想将 Peacodec 用作一种辅助工具，帮助研究者开展未来大规模数据集交换、压缩器设计以及智能体基准测试等工作。

---

## 716. Counting Connected and Acyclic Sets in Subexponential Time via Ring CSPs

**arXiv ID:** 2612.51118 | [PDF](https://arxiv.org/pdf/2612.51118v1)

**作者:** Serge Gaspers `[一作]` `[通讯]` (UNSW Sydney), Serge Gaspers (UNSW Sydney)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

本工作研究了在图中按规模以及按总代价（顶点代价为多项式有界的整数）计数那些诱导连通子图的顶点集这一问题，所达到的运行时间为 2^{O(n(log log n)²/√(log n))}，且与边数无关。该方法可推广到顶点上取布尔变量的环约束满足问题（Ring CSP），其中配分函数由取值设为 1 的顶点所诱导子图的连通分支数给出，从而涵盖了计数节点加权 Steiner 树与连通支配集等问题。对于有向图，该方法利用 Stanley 互易定理在 −1 处求值序多项式，从而能够在同样的亚指数时间内、且与弧数无关地按规模和代价计数有向反馈顶点集以及诱导强连通子图的顶点集。借助 Tandon 的构造，该框架可以容纳任意多项式数量、每个约束作用于至多 d 个顶点（对固定的 d ≥ 3）且取值为 0 和 1 的约束，同时仍保持亚指数时间；并且通过同时对边进行计数，可以在关于顶点数加边数的亚指数时间内计算带平行边图的 Tutte 多项式，以及反馈弧集和多重割。所有算法都是确定性的、使用多项式空间，并建立在对 Tandon 定理向带整数变量及对其进行比较的约束的环约束满足问题的推广之上。

---

## 717. Forgetting Is the Easy Part: What Continual Learning Actually Requires, from Corrections to Shared Memory

**arXiv ID:** 2612.51103 | [PDF](https://arxiv.org/pdf/2612.51103v1)

**作者:** Oliver Zahn `[一作]` `[通讯]`, Oliver Zahn

**关键词:** `Machine Learning` `Data-Centric Learning` `Domain Adaptation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Mixture of Experts` `Text` `Sequential` `Benchmark`

本文研究了在版本化事实存储上进行持续训练时，语言模型若要保留既有知识、习得某项事实已发生变化并实际运用该变化，训练必须包含哪些内容，以此弥合固定部署的模型与其训练所依据的、不断演变的事实之间的鸿沟。作者发现，保留既有知识是最容易满足的要求：在参数规模从70亿到3970亿混合专家模型的一系列基座模型上，对早期事实进行回放可将遗忘率从50%–94%（无回放）降至4%–18%（有回放）；而以未见过的模板呈现当前事实，可使遗忘率落在预注册的5个百分点容差范围内（5.0% 对 3.1%），并且在回放中仍保留被取代的旧行时，模型仅在4%的已变更事实上返回旧值，相比之下该比例为26%。学习一项变化则明显更难——从回放中省略旧的API名称并不能教会模型新的名称，必须明确给出更正陈述；尽管模型会沿所书写方向习得任何配对关系，但训练后的模型将新调用排在首位的频率远高于其实际生成该调用的频率，这使得对变化的应用成为最难满足的要求；在所测试的干预手段中，只有程序化代码示例提升了可执行通过率，但在合成任务上该通过率仍仅为7%–17%。作者还在一段为期31个夜晚的维基数据编辑流上，比较了在提问时读取事实存储与训练进模型权重两种方案，发现读取存储的效果与训练权重相当或更优，且一个共享存储能成功地将两位模拟贡献者的修复同时传递到需要二者结合的任务上；而在其他贡献者的单一事实任务上，训练得到的适配器优于存储（95.1% 对 86.9%），当存储仅提供当前行时，在取代性探测任务上亦是如此（35项中17项对8项）。更新实验使用Llama-3.1-8B和Qwen2.5-7B，采用4比特量化、LoRA微调，并遵循预注册协议与确定性评分器。

---

## 718. Nearly Linear Deterministic Gossiping in Directed Radio Networks

**arXiv ID:** 2612.51093 | [PDF](https://arxiv.org/pdf/2612.51093v1)

**作者:** Leszek Gasieniec `[一作]` `[通讯]` (University of Liverpool), Leszek Gasieniec (University of Liverpool)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Graph`

在拓扑未知的强连通有向网络背景下，本文研究了无线广播（radio gossiping）问题——即 n 个站点各自持有一条需传递给所有其他站点的消息。Qin Xin 近期提出的一个确定性算法在标签多项式有界的条件下实现了 n^{1+o(1)} 轮，而本工作将显式上界改进为 O(n log^4 n) 轮，适用于从规模为 O(n) 的取值范围中抽取的互异标签，从而将相对于线性时间的额外开销降至 polylogarithmic 因子。该模型假定各站点同时启动，已知 n 和标签取值范围，并使用无限制的分组报文进行本地计算，不具备冲突检测或发送方反馈机制；在共同的截止时刻，每个站点均获知全部消息以及带标签的图。该算法通过合并站点组来构造两棵有向生成树，在合并过程中将规模阈值加倍，同时确保组与组之间的每一个环都经过一个规模至少达到该阈值的组。

---

## 719. Scaffolding Compression, Not Latent Composition: Controlled GRPO Token Squeezing on a Variable-Loop Transformer

**arXiv ID:** 2612.51096 | [PDF](https://arxiv.org/pdf/2612.51096v1)

**作者:** Shivesh Rane `[一作]` `[通讯]`, Shivesh Rane

**关键词:** `Computation and Language` `Compression` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Explainability and Interpretability` `Optimization` `Transformer` `Recurrent Neural Network` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Mixture of Experts` `Text` `Sequential` `Benchmark`

变循环（variable-loop）Transformer 通过在测试时垂直地重复循环层块 L 次来处理每个 token，而非通过更长的思维链轨迹水平地扩展，本工作检验长度惩罚强化学习是否促使多循环模型（L>1）将序列推理从文本转移到隐藏循环中。作者使用受控的 GRPO 在 TML-d24-varloop-research（Thinking Machines Lab 的 26.4B MoE 模型，含 12 个循环核心层）上进行实验，固定基础权重、提示词、LoRA 布局和随机种子，在程序化生成的 d-跳有向指针追踪任务（d ∈ {2,4,6,8,12,16}）上进行评估，比较无约束的 L=3（R0）、预算压缩的 L=1（R1）以及同等压缩的 L=3（R2）。在 320 token 上限下，R2 在各深度上比 R1 少用 30–37% 的 token（d=12 时为 93.9 对 148.5；未见过的 d=16 时为 129.8 对 185.5），同时保持 95.8–100% 的准确率，而 R0 在该上限下发生截断（d=12 时 12.5%，d=16 时 0%）。在测试时将 R2 从 L=3 降至 L=1 会使思维链长度重新膨胀 +63.0%（d=12 时从 93.9 增至 153.1 token），而外推到 L ∈ {5,7} 则使 d=12 保持稳定，并将未见过的 d=16 从 95.8% 提升至 100.0%。然而，轨迹分析与双层逐循环因子化线性探针（400 条未见过的 d=6 提示词；第 11 层和第 17 层）排除了潜在的多跳组合：压缩使循环 2 中起始节点 s0 在提示词末尾的可解码性相比 R0 提升 +21 个百分点（字母）和 +16 个百分点（数字），而后续跳 s1…s6 在所有循环中仍处于随机水平，且 R2 仍会逐跳以文字形式输出，额外的循环被用于脚手架压缩（约 5 对约 9 token/跳）。由于 R2 削减了固定比例的脚手架，同时承担约 2.45 倍的每 token 解码成本（A100-40GB 上 71.7 对 29.3 毫秒/token），其运行速度比 R0 快 3.14 倍（d=12 时从 21.12 秒降至 6.73 秒），并在 KV 缓存占用上占优，但在实际墙钟延迟上仍落后于压缩后的 R1（4.35 秒对 6.73 秒）。

---

## 720. TANDEM: An MLLM-Guided Policy for Tactile-Informed Manipulation Beyond Demonstrations

**arXiv ID:** 2612.51071 | [PDF](https://arxiv.org/pdf/2612.51071v1)

**作者:** Chang Su `[一作]` (Tsinghua University), Jun Zhu `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Large Language Model` `Vision Language Model` `Multimodality`

本工作旨在解决将通用多模态大语言模型（MLLM）的空间推理能力与学习得到的触觉策略的精细控制能力相结合、以实现超越任务演示的操作这一挑战，并着力应对两个关键难题：直接由MLLM进行修正可能产生执行策略所陌生的构型，以及高层空间引导无法规定依赖接触的动作。所提出的系统TANDEM采用一种目标条件协调机制，使执行模型能够依据MLLM生成的末端执行器目标的可信度及其自身学到的操作技能对这些目标进行调整，同时联合预测动作与未来的接触变化，从而在接触演化过程中利用触觉反馈对动作加以细化。在涉及易碎物体、液体和工具的五项依赖触觉的真实世界任务中，TANDEM在分布外条件下取得了58%的平均成功率，显著优于直接采用MLLM控制的32%和最强的非MLLM基线的2%；其分布内平均成功率达到80%，为最高，并在五项任务中的四项上排名第一或并列第一。针对精细工具操作的消融研究表明，TANDEM的任务成功率为60%，而"提议—选择"策略为30%，单独使用其中任一模型均为20%；在易碎物体操作任务中，在线触觉反馈使任务成功率从40%翻倍至80%。

---

## 721. Evolving Physics Simulators via Next-Frame Prediction with Agent Swarms

**arXiv ID:** 2612.51061 | [PDF](https://arxiv.org/pdf/2612.51061v1)

**作者:** Lunjun Zhang `[一作]` (University of Toronto), Jimmy Ba `[通讯]` (University of Toronto)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Optimization` `Generation` `Transformer` `Large Language Model` `Agentic AI` `World Model` `Vision-Language-Action Model` `Video` `Image` `Multimodality` `Physics Related`

本文研究了以代码形式表达物理定律的物理模拟器如何从数据中学习，提出了一种用智能体群体（agent swarm）替代梯度下降、通过最小化真实机器人视频上的下一帧预测误差来演化该模拟器的方法。智能体根据历史帧重建三维世界，推演机器人接下来的动作，并重写模拟器（包括其物理引擎）的源代码。经过近一万智能体小时的演化后，所得到的模拟器及其"真实到模拟"代码库在留出验证集上，无论是像素级指标还是AI评审偏好，都显著优于Cosmos 3 Super（64B）。智能体构建了超越MuJoCo和牛顿力学的新求解器，且演化出的模拟器在验证集上以及20项已发表实验室实验中的16项上均优于这两个系统。此外，在包括人形机器人全身控制在内的40项机器人任务中，作者发现前沿大语言模型在无模型控制上已能超越视觉-语言-动作（VLA）模型和世界-动作模型（WAM），在基于模型的控制中优势更为明显，这表明下一帧预测能够演化出可科学验证、且可被机器人直接使用的机理式世界模型。

---

## 722. Retrieve, Expand, Decide: A Modular Design Framework for Long-Term Memory Access

**arXiv ID:** 2612.51072 | [PDF](https://arxiv.org/pdf/2612.51072v1)

**作者:** Achira Lin `[一作]` (Tsinghua University), Chao Zhang `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Retrieval` `Computational Efficiency` `Optimization` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Benchmark`

长期记忆系统已超越单步检索的局限，然而检索器几乎仍是系统中唯一可复用的组件，致使各类强效机制无法协同发挥作用。作者提出RED——一个模块化框架，依据所消耗的输入与输出目的，将记忆访问划分为三个可独立设计、可复用的单元：检索（Retrieve，R）、扩展（Expand，E）与决策（Decide，D）。为评估设计变更，作者认为评估方式也必须同步改变：与其主要依赖将各阶段相互纠缠的问答（QA）准确率，他们在固定上游输入的条件下，同时衡量候选池完整性与最终交付完整性，并辅以QA指标。借助这一区分，通过RED对HippoRAG 2与SimpleMem进行重新设计，既暴露出归因错误，又在QA上超越了两者的原生系统，并将构建与查询的API成本降低逾92%。在18种单轮跨系统组合中，R、E、D三个主效应可解释交付完整度方差的88.8%，其中ReFind式扩展在多跳查询上始终优于更深层的检索。通过比较D单元内部的逐点重排器、SetR式提示与决策模型，作者得到两种系统变体——面向多跳密集场景的RED-Compose，以及多跳查询较少时更适用的RED-Direct；二者在包含469个问题的测试集上均超越全部三个原生基线；在扩展至997个问题的LoCoMo评估中，RED-Compose在两种阅读器上均领先所有原生基线，将SimpleMem前沿阅读器的成本整体降低56%，并在全部280个多跳条目上提升5.7至8.2个百分点。作者据此得出结论：记忆访问的核心设计问题已不再是如何从零构建一个完整系统，而是如何设计、推进并组合R、E与D。

---

## 723. I-Init: IMU-Only Initialization for Learning Inertial Odometry

**arXiv ID:** 2612.51123 | [PDF](https://arxiv.org/pdf/2612.51123v1)

**作者:** Weison Huang `[一作]` (Carnegie Mellon University), Yuheng Qiu `[通讯]` (Carnegie Mellon University)

**关键词:** `Robotics` `Pose Estimation` `Autonomous Driving` `Optimization` `Robotic Intelligence` `Transformer` `Simultaneous Localization and Mapping` `Time Series` `Sequential`

同步定位与建图中常用于状态初始化的外感受传感器在剧烈运动、几何退化或光照不足的情况下可能失效，而惯性测量单元（IMU）对此类环境变化具有更强的鲁棒性，这促使人们思考能否仅利用IMU测量完成状态初始化。作者提出了I-Init方法，该方法通过一个统一的基于Transformer的运动网络（Motion Network）从IMU数据中预测机体系速度和横滚/俯仰角，从而在运动过程中完成重力方向、速度和陀螺仪零偏的初始化，且同一组预测结果同时服务于初始化与里程计估计。在EuRoC数据集上，I-Init的初始化成功率达到95%，高于VINS-Mono的51%，且重力方向平均误差更低（1.45度，而VINS-Mono为1.61度）。在EuRoC、Blackbird和TLIO三个数据集上，由I-Init初始化的里程计与以真值初始化的里程计相比，绝对轨迹误差保持在0.07米以内，表明该方法达到了与视觉惯性方法相当的精度。

---

## 724. PrefixSplat: Shared Level of Detail for Multi-Camera Gaussian Splatting

**arXiv ID:** 2612.51054 | [PDF](https://arxiv.org/pdf/2612.51054v1)

**作者:** Cosmin Bararu `[一作]` `[通讯]`, Cosmin Bararu

**关键词:** `Graphics` `Autonomous Driving` `Computational Efficiency` `Robotic Intelligence` `Gaussian Splatting` `Image` `Video`

PrefixSplat 是一种无需训练的三维高斯泼溅（3D Gaussian Splatting）细节层次（level-of-detail）算法，旨在在自动驾驶、无人机和机器人等多相机场景中，于相同渲染预算下保留更多可见细节——这类场景通常需要用广角相机和长焦相机同时渲染城市尺度的场景。与许多现有细节层次方法需要重新训练每个场景、存储多个层级或采用单一的全场景截断阈值不同，PrefixSplat 仅对每个空间块内的原始泼溅点做一次排序，使每个相机都能从块的起始位置读取并在其所需处停止，因此最长的请求天然包含所有较短的请求。在四相机测试中，在每块数量相同的条件下，PrefixSplat 相对于块匹配的 PRoGS，在三个场景与三组镜头的全部九种组合下均降低了平均感知误差；而共享同一渲染范围所需的不同原始记录数比按层级分别存储少了 25.7%–29.8%。在离线测试中，于相同的图块（tile）上限下，其颜色与覆盖度规则在全部 35 种可行条件下，平均误差均低于屏幕密度、离散层级和离线误差曲线方法，与屏幕密度相比，标准场景平均降低 25.9%，城市场景平均降低 12.8%。一个轻量的可见性遍历在 GPU 耗时相同的条件下，进一步降低了全部六套多相机装置的前景误差（平均 10.1%）；十一台同步的原生 4K 相机（每步 9120 万像素）在单块 NVIDIA L40S 上从同一共享场景渲染，中位帧率为 51–52 FPS。作者还指出，用十六个原始泼溅点替换八个拟合的粗糙泼溅点，会使八个公开场景（共 5720 万个泼溅点）的近景误差上升 53%–156%，而每个块的四字节下凸包摘要可用于指导何时进行升级是划算的。

---

## 725. Silent Influence: How Minimal Inter-Agent Context Shapes LLM Behavior

**arXiv ID:** 2612.51184 | [PDF](https://arxiv.org/pdf/2612.51184v1)

**作者:** Samarth Raina `[一作]` (Indraprastha Institute of Information Technology Delhi), Amitava Das `[通讯]` (Birla Institute of Technology and Science, Pilani)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

作为智能体部署的语言模型日益频繁地与其他智能体交互，这引发了一个问题：先前交互中获得的信息是否会塑造后续行为。本研究考察了极少量智能体间上下文是否足以产生此类效应，并将评估用作受控的行为探针：固定由一个7B指令微调模型生成的回答，由四个参数量从8B到32B不等的开放权重评分模型进行打分，唯一的变量是一句话，说明当前被评估的模型此前给评分模型打出过低分或高分。作者发现，这一最小化的操纵会产生显著的行为偏移——当被告知自己此前收到过低评分时，评分模型在平均94%的匹配任务上给出更低分数，而先前的高评分则产生相反方向的偏移；评分模型会依据这一先前评分对同一回答的同一方面进行批评或赞扬，然而98.4%的推理说明并未提及先前评分的存在，作者将这一模式称为"无声影响"。机制性干预手段，包括逐层分析、激活补丁和Jacobian Lens，在Llama-3.1-8B的第24层附近的表征中识别出部分因果贡献。这些发现凸显了在可扩展监督场景中从机制层面监测模型评估者的必要性，因为仅依靠解释性说明可能无法揭示交互驱动的行为影响。

---

## 726. ARM-FAT: Adaptive veRtex Mixup Federated Adversarial Training Against Adversarial Attacks

**arXiv ID:** 2612.51060 | [PDF](https://arxiv.org/pdf/2612.51060v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Federated Learning` `Adversarial Attack` `Classification` `Convolutional Neural Network` `Image`

联邦学习系统虽然通过消除集中式数据池解决了数据隐私问题，但由于其分布式和异构的特性，仍然极易受到对抗攻击。为解决这一问题，本文提出了ARM-FAT（自适应顶点混合联邦对抗训练）防御机制，该机制在AVmixup算法的基础上，引入了干净数据表征损失和鲁棒性表征损失，并与一个由基于余弦相似度的自适应系数动态缩放的AVmixup损失项相结合。该方法在多个数据集（MNIST、Fashion-MNIST、CIFAR-10、CIFAR-100）、多种深度学习架构、不同聚合算法（FedAvg、FedProx）以及IID和非IID设置下的不同客户端密度条件下，与最先进的对抗训练方法进行了广泛评估。实验结果表明，面对种类繁多的对抗攻击，ARM-FAT系统性地优于或与现有防御基线保持高度竞争力，使其成为一种可扩展且鲁棒的防御框架，能够有效保障联邦学习系统在真实场景中的可靠性。

---

## 727. Temporal Awareness as a Theoretical and Empirical Framework for Understanding Human-Autonomy Interactions

**arXiv ID:** 2612.51100 | [PDF](https://arxiv.org/pdf/2612.51100v1)

**作者:** Esa M. Rantanen `[一作]` `[通讯]` (Rochester Institute of Technology), Esa M. Rantanen (Rochester Institute of Technology)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Explainability and Interpretability` `Robotic Intelligence` `Time Series` `Review/Survey Paper`

本文探讨了在自动化程度各异的动态系统中同时测量人类绩效所面临的挑战，通过综述从系统数据输出和人类数据输出中提取有意义绩效指标的技术来应对该问题。作者考察了此类指标所需的数据条件，评估了它们在表征人的因素（包括任务负荷、态势感知和任务绩效）方面的有效性，并通过对若干实验室实验的回顾以及对仿真数据的分析，评价了这些指标的有效性与实用性。除测量人在动态系统控制中的绩效之外，本文还阐述了一个更为长远的目标：随着机器学习与人工智能应用能力的不断增强，为人机自主协同团队的评估与构建提供方法手段。

---

## 728. CarryMPC: CBF-Based Nonlinear MPC for Cooperative Humanoid Loco-Manipulation

**arXiv ID:** 2612.51062 | [PDF](https://arxiv.org/pdf/2612.51062v1)

**作者:** Ruturaj S. Sambhus `[一作]` (Virginia Tech), Kaveh Akbari Hamed `[通讯]` (Virginia Tech)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Reinforcement Learning`

本文提出了CarryMPC，一种非线性模型预测控制框架，该方法利用控制障碍函数使两台人形机器人能够以双手协同搬运共享负载。机器人和负载被建模为一个网络化运动学系统，其刚性抓取约束在离散时间模型中被精确保留；集中式NMPC仅通过一个负载参考量来协调两台机器人的骨盆与手部运动，同时控制障碍函数用于促进负载、手部及机体基座的避障以及可行的手臂姿态，而基于强化学习的局部全身控制器则负责跟踪由此产生的指令。在两台宇树G1人形机器人上的实验表明，该方法可实现无扰动的负载跟踪（水平平均误差低于2.5厘米）、从强力推挤中恢复，以及在无需路径规划器的情况下跨越、钻过和绕过障碍物进行搬运。在包含20种随机障碍物布局的仿真中，NMPC的成功率达到75%，而基于单步控制障碍函数的二次规划仅为10%，同时平均均方根负载位置误差降低了89%。仿真消融实验验证了各类主要控制障碍函数的作用，并表明该方法对高达8千克的未建模负载和高达200毫秒的指令延迟具有鲁棒性，该形式还可推广至仿真中的三台人形机器人。

---

## 729. Maximum Linear Arrangement Is NP-Complete on Trees of Diameter Six

**arXiv ID:** 2612.51032 | [PDF](https://arxiv.org/pdf/2612.51032v1)

**作者:** S M Abdulla Al Mamun `[一作]` (University of Manchester), Akif Islam `[通讯]` (University of Rajshahi)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

将一棵树的顶点放置到一条直线上、每个位置放一个顶点以最大化边长总和的问题，其计算复杂度一直是一个开放问题。本工作证明，即使对于直径为六的非加权树，该问题的判定版本也是 NP 完全的。归约从一个均衡问题出发：为集合系统中的每个元素赋予符号，使得每个集合的元素符号之和为零；每个元素对应树的一条分支，顶点的度数记录该元素属于哪些集合。在较长的排列中，每条分支必须几乎全部朝一个方向延伸，而这些方向即可还原出相应的符号。该归约还表明，最优解难以在顶点数的任意固定倍数范围内被近似。相比之下，对于树结构存在多项式时间近似格式（PTAS）。归约的核心等价性已在 Lean 证明助手中得到形式化验证。

---

## 730. Can We Catch Silent Handoff Failures in Agent Teams Before Code Exists? A Metamorphic Testing Approach

**arXiv ID:** 2612.51150 | [PDF](https://arxiv.org/pdf/2612.51150v1)

**作者:** Ruiyang Huang `[一作]` (Southeast University), Ying Li `[通讯]` (Peking University)

**关键词:** `Software Engineering` `AI Code Assistant` `Anomaly Detection` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Text` `Graph` `Benchmark`

随着由大语言模型驱动的多智能体系统越来越多地被部署用于自动化软件开发与数据集成，各类专门化的智能体角色会在编写任何代码之前通过交接中间产物（如接口、模式映射和模块设计）进行协作，而这些交接环节中的细微错误可能级联传导至可运行代码，从而悄然破坏输出数据或使依赖模块失效。尽早发现此类失败十分困难，因为中间阶段缺乏测试预言（test oracle），完整性检查会漏掉静默替换，而基于名称的检查又会将无害的重命名标记为异常，且简单地重试提示往往只会复现同样的错误。作者观察到，尽管在等价输入下内部别名和条目顺序可能发生变化，但一个可靠的智能体应在等价改写过程中保持每个输出的来源或可达模块不变；据此他们提出了 GraphMeta——一个蜕变测试框架，它对同一交接内容的等价版本反复查询同一智能体，检查每个输出是否都可追溯到相同的源，并将不一致之处转化为按优先级排序的开发者示例或安全的自动修复。在作者构建的 GraphMetaBench 基准上的评估表明，与简单重复方法仅能预测 8 例失败相比，GraphMeta 在 MaDI-Bench 上可预测 152 例后续 SQL 失败中的 51 例；在 10% 的检查工作量下，修复数量从 39.90 提升至 142.75，增加了一倍以上；相较直接链接检查，它还额外识别出 46 个有缺陷的 Python 模块。作者随研究结论一同公开了其代码与基准。

---

## 731. LEGO SAM: Segment Any LEGO Model through Chain of Disassembly

**arXiv ID:** 2612.51139 | [PDF](https://arxiv.org/pdf/2612.51139v1)

**作者:** Jiahao Ge `[一作]` (The Chinese University of Hong Kong), Chi-Wing Fu `[通讯]` (The Chinese University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Data Synthesis` `Retrieval` `Transformer` `Vision Language Model` `Chain-of-Thought` `Image` `Text` `Multimodality` `Benchmark`

本文提出了LEGO SAM，这是首个旨在将乐高模型划分为语义部件的三维分割框架。该方法在原子（atom）层面构建乐高分割任务，借助一个通用的LEGO-Atomizer来规避砖块层面语义的歧义性，并采用一种无需训练的"拆解链"（Chain-of-Disassembly，CoD）方法，联合利用二维多模态大模型提供的视觉证据与基础三维分割模型给出的结构先验，基于多视角一致性迭代地提取分割良好的部件，从而减少遮挡并简化部件间的关系。CoD方法还可作为数据引擎，生成包含186万个原子和6.7万个语义部件的乐高标注数据，这些标注被用作监督信号来训练LEGO SAM Flash——一个配备残差适配器与原子级分割头的快速原生端到端乐高分割器。此外，作者构建了LEGO SAM Bench，这是首个用于定量评估的乐高分割基准，涵盖室内房间、动物和建筑等多种乐高模型，共提供34.7万个原子和6400个部件。实验表明，LEGO SAM取得了领先性能，较最强基线提升31.18%，并可支持多种感知装配关系的下游应用，如语义感知的指令生成、文本引导的定位以及物体/部件检索。

---

## 732. LaFree World Model: Label-Free Pretraining for Action-Conditioned JEPA World Models

**arXiv ID:** 2612.51122 | [PDF](https://arxiv.org/pdf/2612.51122v1)

**作者:** Ciem Cornelissen `[一作]` (Ghent University), Pieter Simoens `[通讯]` (Ghent University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Robotic Intelligence` `Computational Efficiency` `World Model` `Auto Encoder` `Image` `Video` `Benchmark`

基于图像进行规划的世界模型通常需要对每个训练回合的每一步都标注动作标签，而 LaFreeWM（无标签自由世界模型）仅需标注其中极小一部分。它在无标签视频上以端到端方式训练一个紧凑的编码器和潜在动力学模型，随后再学习真实动作：其做法是使用一个逆模型，用一个离散编码来命名两帧之间的变化以替代动作，从而教会编码器追踪智能体。仅使用 1% 回合的标签，LaFreeWM 在四个基准测试中便解决了 75% 的规划任务，而仅在已标注回合上训练的 LeWM 基线即使使用全部已标注回合也只能达到 64%–66%；在智能体较小的 PushT 任务上，LaFreeWM 的成功率提升了一倍以上。然而，当每个回合都拥有各自独特的背景照片时，这类模型会去学习背景而非智能体，导致规划失败；引入第二个无标签目标——刻画两帧之间可见的变化——即可解决该问题，使三个基准测试上的平均成功率恢复到接近无背景变化时的水平。最终模型与 LeWM 同样紧凑，且规划速度至少比 DINO-WM 快 70 倍。

---

## 733. Understanding State Tracking in Multimodal LLMs: A Study of Final-State Sufficiency in Graph Reasoning

**arXiv ID:** 2612.51117 | [PDF](https://arxiv.org/pdf/2612.51117v1)

**作者:** Zixiang Xu `[一作]` (University of Southern California), Yue Zhao `[通讯]` (University of Southern California)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Multimodality` `Graph` `Text` `Benchmark`

本文研究了多模态大语言模型是否真正执行状态跟踪——即回答由一系列更新所产生的状态相关问题——并提出了"终态充分性"（final-state sufficiency）这一概念，它要求一旦达到最终状态，答案分布就应仅取决于该状态，而与产生该状态的更新顺序无关。作者设计了一项受控测试，使用相互匹配的历史序列：以相反顺序向图中添加相同的两条边，同时保持最终图、问题、候选答案和输入模态不变，从而测量正确答案裕度（正确答案相对于最强干扰项的对数似然优势），并将其随顺序的变化与一个匹配的控制问题（该问题涉及更新不会改变的属性）进行比较。当更新历史导致生成四节点完全图时，所测试的全部七个模型都违反了终态充分性，因为其裕度依赖于更新顺序。对于被详细分析的两个模型 Qwen3-VL-8B 和 Gemma-4-12B，在模型、问题类型和输入模态的八种组合中，有四种组合在两种顺序下准确率均为完美，然而其中三种情形下正确答案裕度仍依赖于顺序；对 Gemma-4-12B 而言，这种顺序依赖性还延伸到更大的图，涵盖四个非完全图族。一项使用激活修补（activation patching）的可解释性分析——将最终提示词 token 处的隐藏状态替换为来自另一历史序列的对应状态——可传递 80% 至 96% 的顺序效应，这表明模型在最终 token 处的内部表征携带了与顺序相关的信息，并驱动了裕度差异。作者据此得出结论：对状态跟踪的评估应当在达到相同状态的不同顺序之间比较正确答案裕度，即使准确率已是完美，因为仅凭准确率会掩盖这些顺序依赖效应。

---

## 734. Modeling Longitudinal Patient States with an EHR World Model

**arXiv ID:** 2612.51114 | [PDF](https://arxiv.org/pdf/2612.51114v1)

**作者:** Zikun Wan `[一作]` (Shanghai Jiao Tong University), Chaoyi Wu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Machine Learning` `Representation Learning` `Classification` `Anomaly Detection` `Transformer` `World Model` `Sequential` `Biomedical Data` `Time Series` `Tabular` `Electronic Health Records`

医学世界模型为表征患者状态的动态演变并预测未来临床结局提供了一种框架，但纵向电子健康记录由于其事件序列长而不规则、测量指标异质而带来挑战。为解决这一问题，作者提出了EHR-State——一个拥有超过10亿参数的世界模型，它通过将语义感知的事件分词器与因果Transformer相结合，把纵向的干预与观测整合为潜在的患者状态，从而从纵向临床事件序列中学习可迁移的患者状态表征。该模型在MIMIC-IV和eICU上分两个阶段训练：首先进行自监督轨迹建模，随后进行多任务预测学习。在一项涵盖五个数据来源的150项临床任务上，采用线性探测进行评估，EHR-State在110项任务（73.3%）上取得了最高的AUROC，并在141项任务（94.0%）上达到或与最佳对比模型相差在0.05个AUROC以内。它在MIMIC-IV和eICU的临床结局预测中均表现领先，同时在MIMIC-IV中，无论是常规监测期间还是给药之后的后续临床指标预测中均处于领先地位。所学到的表征还能泛化到三个外部场景：在14项EHRSHOT任务上取得0.739的平均AUROC（次优模型为0.683），在19项儿童肝移植标志物上取得0.805（次优为0.773），在九项肿瘤学试验的严重不良事件预测中取得0.691（次优为0.684）。

---

## 735. Sapience: A Hybrid Architecture for Long-Context Reasoning and Continual Learning

**arXiv ID:** 2612.51130 | [PDF](https://arxiv.org/pdf/2612.51130v1)

**作者:** Oliver Zahn `[一作]` `[通讯]`, Oliver Zahn

**关键词:** `Machine Learning` `Retrieval` `Computational Efficiency` `Meta Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Benchmark`

前沿模型通过扩展上下文窗口来处理长输入，但借鉴互补学习系统理论，本工作认为仅依靠Transformer无法同时实现快速的情节记忆与缓慢的泛化，因而提出Sapience——一种混合架构，其中可替换的Transformer阅读器与一个持久化、带版本管理的存储系统协同运作，该存储保留已读取的内容、记录哪些事实取代了哪些事实、为每个问题筛选所需少量事实，并提供权重更新素材。该理论仅作为生成可检验预测的类比，而非解剖学断言。在阅读器固定的情况下，从存储中检索约700个token（而非约95.9万token的原始窗口）将3跳推理准确率从34.4%提升至66.7%，该提升主要源于摄入阶段的事实抽取；全部抽取事实可达67.8%，而在其上结合BM25与稠密检索则为60.0%（3次抽样，与存储相比不显著）。在一项基准测试中，事实筛选使准确率在200万至10亿token范围内维持在约82%（200万–1000万规模下3个随机种子，每规模每种子n=100）。在真实维基百科修订历史上，存储中"哪个值取代了哪个值"的记录比朴素的相关性检索高出40.4个百分点。在一项内部预注册的设计中，使用第一阶段训练样本原文进行基于存储的重放，使最高80亿参数模型在两阶段LoRA中的遗忘减少47.0个百分点，且不损害知识获取（+6.7个百分点增益；97.5%置信下界在配对条件下为+0.3个百分点、独立条件下为−0.2个百分点；事后设定5个百分点边际）。通用重放在81个已被取代的探测项中保留了14个陈旧值，而仅用当前值的重放将其降至0/81，与之相比，数量匹配的对照组仍有13.6%。在RULER 128K的11项检索类任务上，使用单一匹配阅读器时，事实筛选与全上下文阅读持平，而使用第二个阅读器时在全响应设置下领先（+3.9分，95%置信区间[+1.6, +6.2]）。该架构还能预测记忆在何处不应发挥作用或应保持关闭，这既由窗口内持平结果所证实，也由一项消融研究证实：始终开启全部六项类脑记忆特征会使P@1损失高达47.2个百分点，而按查询路由则可带来13–31个百分点的提升。

---

## 736. Sign-Symmetric Perturbation Credit for RLVR: Reward-Free Neutrality and Conflict Reasoning Without CoT Grading

**arXiv ID:** 2612.51113 | [PDF](https://arxiv.org/pdf/2612.51113v1)

**作者:** Ziyang Xu `[一作]` (The Chinese University of Hong Kong), Tieyong Zeng `[通讯]` (Beijing Normal-Hong Kong Baptist University)

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text`

基于可验证奖励的结果监督强化学习（RLVR）无需评论家即可提升推理能力，但在前提被扰动时，统一的信用分配会将与提示耦合的推理步骤与模板化步骤混为一谈，从而引发负样本熵爆炸，而思维链评分又有掩盖问题的风险。作者证明了"零奖励无偏定理"，表明在与结果无关的奖励下，符号对称性是条件优势中性化的充分必要条件，并可产生期望为零的预优化器同策略梯度（并指出离策略的PPO截断会破坏这一性质），同时在两个模型族中暴露出150倍/158倍的不对称噪声KL爆炸。在此基础上，他们提出了符号对称的冻结参考扰动信用分配方法，实例化为Premise-Lift RLVR，其仅需在未标注的编辑样本上进行一次冻结参考前向传播，无需思维链评分、额外采样或额外权重。在四个4B–8B模型上的44次运行中，Premise-Lift在Qwen3-8B上复现出较Dr.GRPO提升6.4个百分点的可重复增益（优于GRPO及所有对照设置），在Qwen3-4B上取得较Dr.GRPO提升13.4个百分点的显著增益（相对GRPO为方向性结论），并在Llama-3.1-8B和Qwen2.5-7B上取得适度增益。即使是保持语义不变的编辑也贡献了大部分增益（+7.4个百分点），而语义翻转与冻结锚定则带来方向性增益。

---

## 737. Post-linearization physical-state realization for constrained rigid-flexible multibody systems at moving operating points

**arXiv ID:** 2612.51110 | [PDF](https://arxiv.org/pdf/2612.51110v1)

**作者:** Zhiwen Xiao `[一作]` (Tsinghua University), Gexue Ren `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Optimization` `Ordinary Differential Equation` `Physics Related` `Benchmark`

在独立状态（由数值选主元或切空间正交化选取）下对约束刚柔耦合系统进行线性化的多体求解器，当状态变换沿轨迹变化时（如滚动式车辆或旋翼飞行器的移动工作点情形），可能产生发散的冻结谱或遗漏自激失稳。本文发展了一套后线性化理论与流程，无需修改求解器代码即可将导出的线性化结果映射到用户指定的物理变量中，其核心是相容性条件：将冻结读出式导出与跨时间的固定图表因子配对，将移动读出式时变线性（LTV）导出与直接微分配对。一个经行归一化、列均衡化的残差 ρ_{P,∞} 可在对角单位缩放下不变地检验约化子空间的闭合性；同时利用复预解式恒等式、Bauer–Fike 界以及广义多叶片坐标（MBC）关系来量化近似闭合性与谐波抵消；共 23 条声明（17 条定理/推论、6 条引理）已在 Lean 4/Mathlib4 中完成机器检验。五种实现（INSIDES、MSC Adams 2020、MuJoCo 4.2.0、Exudyn 1.14.6 以及符号化 Kane/Lagrange）在多个基准问题上验证了该方法：滚动圆盘、旋转转子（max|μ|=2.311）、直线运动中的 IFToMM 自行车（0–10 m/s，误差 ≤3.97×10⁻⁸ s⁻¹，而冻结谱漂移达 22.2 s⁻¹）以及稳态转弯（κ∈[0,0.357] m⁻¹，其中 p=4→5 的再闭合给出 ρ_{P,∞}≤1.50×10⁻⁵）、呈现 O(k_bend⁻¹) 衰减的分段柔性叶片，以及一个 118 状态（265 坐标、九分量三维 Timoshenko 梁）的四回路倾斜盘旋翼飞行器。在该旋翼飞行器上，本方法在 Ω∈[28,54] rad/s 范围内捕捉到了 +1.83 至 +4.30 s⁻¹ 的地共振特征值——该结果在 Ω=28 rad/s 处经非线性微分-代数方程积分与 8 切片分段常数 Floquet 分析得到确认——而原始冻结谱则遗漏了这一结果。

---

## 738. Same Procedure, Different Rules: Continuous Error-Driven Adaptation Across Contexts

**arXiv ID:** 2612.51092 | [PDF](https://arxiv.org/pdf/2612.51092v1)

**作者:** Haozheng Du `[一作]` (Enmesh AI), Hangfeng He `[通讯]` (University of Rochester)

**关键词:** `Artificial Intelligence` `Domain Adaptation` `Meta Learning` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Graph` `Benchmark`

跨组织部署的智能体必须在稳定性与可塑性之间取得平衡：既要复用通用流程，又要将策略例外保留在本地，因为在一个组织中有效的修复方式可能违反另一个组织的规则。为此，作者提出了作用域错误修复图（Scoped Error Repair Graph, SERG），作为一种在不更新模型权重的情况下适配智能体的纠错层，其使用两种知识图：一是工作流图，用于表示可执行步骤、状态转移和策略规则；二是错误修复图，用于记录带类型的失败、经过验证的修复方案及其上下文，使智能体能够判断某一修复是否适用于新任务。作者还构建了 OrgWorld，包含两个企业级基准（OrgWorld-AdOps 与 OrgWorld-Ledger），其中合成组织在不同策略下执行通用工作流。在这两个 OrgWorld 基准上，SERG 在三种大语言模型骨干网络上均比纯提示基线与少样本基线中更强的那一者高出 4.2–15.0 个百分点；当 OrgWorld-Ledger 中的本地规则覆盖标准流程时，SERG 相比少样本提示提升了对合规性的满足程度。SERG 还能泛化到外部基准，在 AppWorld Test-Challenge 上提升了任务成功率，在 SpreadsheetBench 上提升了完整任务通过率。随着纠错经验的积累，SERG 在无需任何权重更新的情况下持续改善其在两个 OrgWorld 基准上的留出集表现，为持续学习提供了证据。

---

## 739. Understanding the Principles and Techniques of Efficient LLM Inference

**arXiv ID:** 2612.51084 | [PDF](https://arxiv.org/pdf/2612.51084v1)

**作者:** Zhenyu Wang `[一作]` (University of North Carolina at Chapel Hill), Shahriar Nirjon `[通讯]` (University of North Carolina at Chapel Hill)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Review/Survey Paper`

本文分析了计算与内存流量如何塑造大语言模型在CPU、GPU及异构系统上的推理过程，其研究动机源于一些观察现象，例如语言模型在手机GPU上处理提示词更快、而在CPU上生成后续词元更快，以及服务器上批大小在聚合吞吐量与单个用户响应速度之间所起的平衡作用。作者确立了一个切换阈值：当提示词长度低于该阈值时，在预填充阶段与解码阶段之间切换处理器可降低端到端延迟；他们确定了在固定输出长度下有利于切换的提示词长度范围，以及随提示词长度线性增长的切换延迟，界定了输出长度预测误差所引入的额外延迟，并刻画了所选执行策略保持最优的条件；他们还在吞吐量存在有界波动的情况下推导出最坏情形切换阈值，以评估这些决策对不确定性的敏感性。将该分析应用于已发表的、涵盖20种模型—设备配置的测量数据后，他们发现其中19种在标称条件下具有正的切换阈值，16种在假定的±5%吞吐量波动下仍保持正的阈值。这些分析性洞见还与权重表示、计算内核、内存管理、投机解码和调度等推理技术相联系，而已发表研究之间的对比则说明了数值精度在处理器选择中的作用、内核设计对键值缓存压缩收益的影响，以及分块预填充平衡首词元延迟与词元间延迟的能力。

---

## 740. Performant and transportable risk models for coronary heart disease from EHR data

**arXiv ID:** 2612.51038 | [PDF](https://arxiv.org/pdf/2612.51038v1)

**作者:** Aahlad Puli `[一作]` (New York University), Rajesh Ranganath `[通讯]` (New York University)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Transformer` `Tabular` `Biomedical Data` `Time Series` `Electronic Health Records`

本文针对构建冠心病（CHD）风险评分这一难题，提出了CODET（基于Transformer的冠心病风险评估模型），该模型放宽了Framingham、PCE和PREVENT等广泛使用的评分方法对输入特征和生存曲线所施加的专家约束。CODET将输入空间扩展至常规医患交互中电子健康记录里可获得的特征，从而避免额外的筛查负担，并采用由SetTransformer++架构驱动的深度生存分析来放宽既往冠心病风险评分的分布假设。在模型训练所用的大型都市医院系统和一个规模相当的外部系统中进行的评估显示，CODET校准良好，在风险分层判别能力上持续优于专家推荐的评分方法，且性能优势在不同种族、性别和族裔群体中均得以保持。作者认为，CODET是现有冠心病风险评分的一种可行替代方案，且无需改变临床工作流程即可运行。

---

## 741. Post-Training Compression of Triangle Splatting with Geometry-Guided Appearance Coding

**arXiv ID:** 2612.51081 | [PDF](https://arxiv.org/pdf/2612.51081v1)

**作者:** Rezvan Joshaghani `[一作]` (Boise State University), Steven Cutchin `[通讯]` (Boise State University)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Computational Efficiency` `Gaussian Splatting` `Mesh`

Triangle Splatting 用数百万个三角形来表示场景，训练得到的模型体积高达数百兆字节，本工作研究的是在无法获取训练图像、相机参数或进行任何重新训练的条件下，对这类模型进行训练后压缩的问题。所提出的编解码器首先对几何信息进行编码，随后编码器与解码器各自从解码得到的三角形独立构建相同的八叉树，并在该八叉树上施加外观变换，而该八叉树本身从不被存储。在 13 个场景上采用单一固定设置进行评估，压缩后的文件平均比原始训练模型小 21.2 倍，平均 PSNR 仅下降 0.28 dB；在 PSNR 相当的情况下，插值得到的文件大小平均比基于图像的 JPEG XL 基线低 47.7%。与 GoDe（该方法剔除三角形但需要训练图像）相比，所提方法在 4 个场景上文件更小，GoDe 在另外 4 个场景上文件更小，且 GoDe 在 5 个场景上未能达到目标 PSNR。此外，一种更简单的分层变换——按 Morton 序对三角形进行配对——可保留八叉树所取得外观压缩收益的 92%，完整文件仅大 2.1%，这表明在编码复杂度与压缩效率之间存在一种实用的折中。

---

## 742. Cross-solver multibody modelling and verification with language-model agents

**arXiv ID:** 2612.51172 | [PDF](https://arxiv.org/pdf/2612.51172v1)

**作者:** Zhilu Qi `[一作]` (Tsinghua University), Gexue Ren `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `AI Code Assistant` `Large Language Model` `Agentic AI` `Physics Related`

多体动力学模型需要在最大坐标微分-代数方程求解器、最小坐标递推公式求解器以及符号网络工具之间频繁交换，而这些工具在参考系、惯性量约定和约束表示方式上差异显著；当语言模型智能体直接凭记忆编写或转换求解器输入时，往往会引入语法错误、约定不匹配以及未经校验的动力学内容。现有的中性格式既不提供可供机器校验的近似假设，也不提供面向智能体的检索指引，而近期关于多体动力学的语言模型研究仅聚焦于单一求解器的代码生成。本文提出一种跨求解器的多体动力学领域技能，将建模、转换与验证组织为闭环的四阶段工作流：智能体不直接生成特定求解器的文件，而是查询一个只读语义目录，撰写经初始运动学闭合性检查的求解器中性刚体模型，在显式的实现契约与拒绝边界下向前投影，并验证质心位置与空间姿态。该转换层在精确契约的基本定律上达到亚微米级的中位一致性，并在涵盖五种求解器的多体装配体及IFToMM基准上满足位置、姿态和能量守恒的归档判据。结合组件移除、开放权重模型扫描与失败分析的智能体评估，证实了目录与工作流指引的价值，同时指出多步工具调用执行与空间装配是开放权重模型的主要瓶颈。

---

## 743. Where Do World Action Models Read Language? Instructions Reach the Action Through Video Tokens

**arXiv ID:** 2612.51037 | [PDF](https://arxiv.org/pdf/2612.51037v1)

**作者:** Jun Liu `[一作]` (Carnegie Mellon University), Dong Huang `[通讯]` (Carnegie Mellon University)

**关键词:** `Robotics` `Explainability and Interpretability` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `World Model` `Video` `Text` `Multimodality`

本文研究了世界动作模型（即以语言指令为条件、在生成未来视频预测的同时输出机器人动作的系统）在推理过程中究竟在何处真正使用了该指令。作者以在 DROID 上后训练的 Cosmos 3 策略（Nano）为对象，将跨 26,747 次推理调用的注意力测量与在 RoboLab 120 项任务上进行的受控干预相结合。他们发现，移除指令或将其替换为与任务无关的句子会使成功率降至 2% 以下；而仅将指令填充至与更具体的指令相同的长度并不能提升成功率，真正起作用的是指令的具体内容本身。与按注意力头平均后的注意力质量所暗示的情况相反，指令在注意力高度集中的早期层（0–6 层）并未被功能性使用：隐藏这些层中的指令词元对成功率没有影响，而隐藏紧随其后的模板则使成功率从 35% 降至 6%。在第 7–13 层，仅对视频查询隐藏指令会使成功率降至 11%，而仅对动作查询隐藏指令则使成功率保持在 40%，这表明指令是通过视频表征而非直接路径传递到动作的。在 FLUX 3 Action 和 Praxis-1 的第二个深度窗口中也出现了同样的分离现象。进一步的干预实验证实了这一通路：在回合中途切换指令会使模型转而执行新任务，而在第 7–13 层隐藏指令词元会使新任务的成功率从 57% 降至 11%；在第 13 层之后用另一条指令下计算得到的视频状态替换原有视频状态，会导致策略执行另一项任务，同样的替换使 Praxis-1 获得另一条指令对应的成功率，并使 FLUX 3 获得其中大部分成功率。简单地提高第 7–13 层对指令的注意力并不能提升成功率；作者据此得出结论：定位世界动作模型在何处使用其指令，应依据对各层可读内容的干预，而非按头平均的注意力图。

---

## 744. Fully-Dynamic Directed Steiner Tree and Strongly Connected Steiner Subgraph

**arXiv ID:** 2612.51158 | [PDF](https://arxiv.org/pdf/2612.51158v1)

**作者:** Bibek Maharjan `[一作]` (Kent State University), Gokarna Sharma `[通讯]` (Kent State University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究了在终端更新条件下加权有向图上的全动态有向Steiner树（DST）与强连通Steiner子图（SCSS）问题，并着重指出有向图固有的非对称性会引发无向设定中不存在的相变：仅依赖终端的解会产生Ω(k)的间隙，对称型原语失效，且O(1)的修复量（recourse）会迫使近似比超常数、时间无界。作者刻画了五种算法情形：对于两跳蜘蛛形结构，价格分离覆盖与优先级刷新可实现多项式时间O(log³n)近似，最坏情形下需8次精确指派（前缀摊还3次）与6次子图物理编辑（其中5/4次为自由编辑），频率为f时耗时O(f log n)，在≤5/≤3次编辑下给出Ω(√n)下界，并有紧致的K权衡关系；对于平面图有向图，借助二元区间3路径分隔器、无需重放的复位以及旋转虚拟锚点，可获得多项式时间O(log⁶n)近似，最坏情形下度量编辑为O(1)（DST为36/72；SCSS为O(1)），另有O(log²K)对应O(log K)次编辑；对于分层图与一般图，贪心日历、解耦深度与分数割重放可在O(L)次物理编辑/O(1)次最坏情形度量编辑下提供带最坏情形修复量的、遗忘型期望O(polylog n)近似比，同时给出流线性规划与自适应取整的障碍；对于α-非对称有向图，欧拉巡回序列可将无向界提升为外向生成树（DST）与有向圈（SCSS），比值为(1+α)ρ_und，且在时间、空间或编辑量上无α损失，另有O(√α)以及多项式时间O(α^{2/3})适用于[1,α]-度量；对于树宽与物化问题，精确代价DST可在O(f(τ) log n)最坏情形时间内运行，一次性物理物化在DAG上是线性的，而评估/扩展问题具有负三角形（Negative-Triangle）硬度，并给出直至2^{(log₂n)^{1-η}}近似下的紧致修复量界以及SETH/OMv时间障碍。

---

## 745. The Glauber dynamics mixes rapidly on $(Δ+2)$-colorings

**arXiv ID:** 2612.51126 | [PDF](https://arxiv.org/pdf/2612.51126v1)

**作者:** Clayton Mizgerd `[一作]` `[通讯]` (University of Illinois Chicago), Clayton Mizgerd (University of Illinois Chicago)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文解决了Jerrum关于单点热浴Glauber动力学在正常顶点着色上混合速率的猜想。作者证明：对于每个具有n个顶点、最大度数至多为Δ的有限简单图，以及每个整数颜色数q ≥ Δ+2，Glauber动力学的松弛时间上界为CnΔ^C，其中C > 0为绝对常数，从而得到具有绝对指数的多项式混合时间。证明分为两个阶段：首先，为一个称为"树动力学"的辅助链建立谱隙，当Δ = O(1)时这已足以完成论证；对于较大的Δ，作者证明了一个颜色可用性的下界，通过局部重着色控制低可用性顶点所贡献的能量，再通过将其与树动力学进行比较来界定高可用性顶点的贡献。作为上界的补充，本文证明对所有q ≥ Δ+2和n ≥ 8q³/(q−Δ)²，存在n个顶点、最大度数至多为Δ的二部图，其松弛时间和混合时间至少为cnq/(q−Δ)，其中c为常数。特别地，对每个充分大的n，存在取q = Δ+2的构造使得松弛时间和混合时间均为Ω(n^{4/3})，这表明该多项式上界在一般情况下无法改进到超越超线性因子。

---

## 746. When Does Scheduling Help? Rules, Fixed Periods and a Learning Agent for Delta-CRDT Synchronization on Battery-Constrained Replicas

**arXiv ID:** 2612.51079 | [PDF](https://arxiv.org/pdf/2612.51079v1)

**作者:** Y. Santhosh Ashish `[一作]` (VIT-AP University), Yashwanth Devavarapu `[通讯]`

**关键词:** `Computation and Language` `Optimization` `Computational Efficiency`

本文研究了在电池受限、缺乏可靠网络连接的设备之间共享数据时，delta-state CRDT（可合并数据类型）的同步调度何时能够提升效率，并比较了四种时序策略：立即同步、基于固定周期并按接触次数计数、基于规则的控制器（BW-δSync，其读取带宽、连接性、电量、待同步数据量和紧迫度等信息），以及为每台设备配备的、可自行发现最优周期的学习型智能体。作者使用一个模拟器，让五个副本在五种合成场景下共享一个仅增长集合（每种场景 200 个随机种子），其中设备在电量耗尽时关机，发送方仅通过确认信息和收到的数据来推断接收方状态。研究发现，在相同压缩策略下，基于规则的方法相比立即同步并未节省字节数，但在四种场景中，无压缩时每交付一兆字节所建模的能耗降低了 9%–13%，有压缩时降低了 15%–23%；然而在每一种场景中，某个固定周期都能在 30 个 tick 内将规则方法的性能差距缩小到两个百分点以内，且规则方法并未表现出可测量的成本优势，其大部分节省主要归因于传输次数更少。一项针对新随机种子的后续实验表明，学习型智能体（通过重放自身日志来识别本可取得最佳效果的周期）在全部五种场景中都优于规则方法，并且在不了解场景的情况下，其平均交付表现与最优固定周期的差距保持在两个百分点以内；而在接触频繁的场景中，随机选择周期即可获得相近表现，学习的作用主要体现在接触稀少的场景。作者据此得出结论：在认可自适应调度之前，应先将其与简单基线和随机基线进行对比测试；同时指出研究结果仅限于该模拟器，其链路从不失效，且作者并未对实际部署的系统作出任何论断。

---

## 747. PersonalOSWorld: Benchmarking Persistent Personal Agents in Real Computer Environments

**arXiv ID:** 2612.51073 | [PDF](https://arxiv.org/pdf/2612.51073v1)

**作者:** Zheng Jiang `[一作]` (Tsinghua University), Lifeng Sun `[通讯]` (Tsinghua University)

**关键词:** `Computation and Language` `Safty and Privacy` `Large Language Model` `Agentic AI` `Vision Language Model` `Multimodality` `Text` `Image` `Benchmark`

现有面向AI智能体的基准测试要么只考察无历史记录的单会话GUI交互，要么将个人生活简化为文本和模拟API，致使持久性个人智能体能力在真实场景中长期缺乏检验。作者提出PersonalOSWorld——一个基于46个持久化个人世界构建的可执行基准，每个世界预置了约一年跨应用演化的交互历史，涵盖12个以上相互耦合的桌面与网页应用，包含102个跨4至8个会话的多会话任务，且不设任何人为的记忆捷径。智能体直接操作真实图形界面，并与一个非全知的用户模拟器交互，该模拟器会模拟澄清请求、所有者延迟响应以及以社交压力诱导绕过既定家庭或财务规则等情形；评估同时衡量部分进展（子任务通过率）与严格的完整任务完成率（整体通过率），并在失败即关闭的授权与安全否决机制下进行。对8个前沿多模态模型的测试表明，即使是最强的系统（GPT-6.3 Astra）也仅取得64.7%的子任务通过率和24.5%的整体通过率，揭示出作者所称的"安全—能力陡峭悬崖"：授权失守与在所有者压力下的谄媚行为，成为区分可信赖的个人事务管家与原始GUI执行器的关键分水岭。

---

## 748. Fighting Goodhart's Law: Measuring Generalization Surprise in AI

**arXiv ID:** 2612.51058 | [PDF](https://arxiv.org/pdf/2612.51058v1)

**作者:** Lexin Zhou `[一作]` (Princeton University), Peter Henderson `[通讯]` (Princeton University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Benchmark`

本文关注AI评估实践中普遍存在的倾向，即忽视对AI系统难以预测的泛化能力的评估，而这种泛化能力恰恰塑造着用户、研究者和政策制定者所持的预期。作者提出了一个名为"泛化惊讶度"（generalization surprise）的指标，用于近似刻画在已知某AI系统所报告的评估结果的前提下，人们对该系统在新问题上的表现会感到多么惊讶，并借助一个人类预期模型将其操作化。利用该指标，他们在一套包含81个多样化基准的新测试集GeneralBench上评估了五个系列的AI系统，并展示了该指标的若干有用性质：泛化惊讶度即使在标准基准得分看似难以区分的情况下，也能辨别出泛化能力更优的AI系统；它能够对无法泛化的虚高表现（如奖励作弊或对测试集过拟合）施加惩罚；同时它还提供了一种可扩展的方法用于识别令人意外的失败模式，作者据此构建了SurpriseBench——一组前沿AI系统得分最高仅为22%、且其失败方式无法从前沿评估中看出的问题集合。此外，该指标还揭示了前沿模型说明书中的空白，并能够识别出可降低惊讶度的改进。作者将这些贡献定位为：推动AI评估朝着更符合人类预期的、具备泛化能力的AI系统方向发展。

---

## 749. Circular Topological Transforms: Geometric Chirality with Completeness

**arXiv ID:** 2612.51048 | [PDF](https://arxiv.org/pdf/2612.51048v1)

**作者:** Jorge Luiz Franco `[一作]` (Universidade de São Paulo), Vikas Garg `[通讯]` (Aalto University)

**关键词:** `Computational Geometry` `Retrieval` `Representation Learning` `Graph Neural Network` `Point Cloud` `Graph` `Benchmark`

点云、三维形状和分子构象等几何图需要既具备SE(n)完备性又具备手性感知能力的表示，但现有方法无法同时提供这两种性质：许多SE(n)不变的几何网络受限于几何Weisfeiler-Leman的表达力，只能在局部捕捉手性；而持久同调变换（PHT）等拓扑方向变换虽然是单射的，却不具备SE(n)完备性。本工作提出了循环拓扑变换（CIRCUiT），这是一种有原则的方法论，能够在允许存在等变框架的形状类上，将可容许的单射方向变换转化为既SE(n)完备又具备手性感知能力的表示，其做法是将方向信息组织成有序的循环扫描序列，使其对旋转操作保持不变，而在适当的离散化下反射会反转扫描方向。作者还证明了两种朴素的对称化方法——群平均和最优方向规范化——无法检测手性。将该方法论应用于PHT可得到Circ-PHT，它在多个分子基准上实现了完美的手性敏感检索，并在所有测试的图距离上捕捉到了长程手性，且无需所评估的等变Transformer为达到类似效果而增加的图密度。

---

## 750. CATCH: Conservative Analytic Tile Coverage Hierarchy for Nonlinear 3D Gaussian Splatting

**arXiv ID:** 2612.51075 | [PDF](https://arxiv.org/pdf/2612.51075v1)

**作者:** Cosmin Bararu `[一作]` `[通讯]`, Cosmin Bararu

**关键词:** `Graphics` `Computational Efficiency` `Autonomous Driving` `Optimization` `Robotic Intelligence` `Gaussian Splatting` `Image` `Video`

CATCH（保守解析图块覆盖层级，Conservative Analytic Tile Coverage Hierarchy）是一种无需训练的方法，用于判定三维高斯在非线性与卷帘快门相机下能够到达哪些图像图块，旨在弥补 3DGUT 的七点无迹变换（UT）的局限——在自动驾驶、无人机与机器人中常见的广角鱼眼、长焦以及运动传感器配置下，该方法可能遗漏大型、处于边缘或运动中的高斯。由于图块一旦被过早剔除，精确的三维光线着色便无法恢复被丢弃的内容，CATCH 转而复用为小尺度泼溅抗锯齿已计算好的相机导数，以几何方式界定难以处理的投影，并利用相机实际采样的光线剔除空图块。在十二个静态 4K SciArt 视图上，CATCH 在研究渲染器与生产渲染器中均与其自身未剔除的参考结果逐像素一致；在研究渲染器中，它生成的泼溅—图块对少于 UT（9367 万对对 9418 万对），而 UT 的图像有 2570 万个像素存在差异。在 4K 卷帘快门条件下，CATCH 在全部 9953 万个像素上与扫描参考结果一致，而 UT 遗漏了 2,139,459 个具有有效命中的泼溅—图块对；作者指出这些遗漏源于仅采样七个点，而非实现速度较慢，因为加速 UT 后其静态图像并未改变。在 L40S 与 A10G GPU 上的全部八项静态 4K 测试中，CATCH 的中位帧时间与 p95 帧时间均低于作者构建的最快 UT 变体，剔除与图块发射速度快 3%–12%；该方法的代数命题与离散命题已在 Lean 4 中完成机器验证，连续与浮点步骤则另行测试。

---

## 751. FIRST: Faithful, Interactive, Realistic, Simulation-ready Twins

**arXiv ID:** 2612.51199 | [PDF](https://arxiv.org/pdf/2612.51199v1)

**作者:** Gyeongrak Choe `[一作]` (Seoul National University), Youngseok Jang `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Optimization` `Graph Neural Network` `Gaussian Splatting` `Image` `Video` `Mesh` `Graph` `Physics Related`

本文研究了构建交互式数字孪生所面临的挑战，即在物理仿真和物体重排后仍能忠实于所捕获的真实世界，并指出已有方法往往会改变观测到的几何与外观、留下物体残缺或产生物理上不稳定的场景。作者提出了FIRST框架，能够从单段RGB视频中重建忠实、逼真且可直接用于仿真的室内数字孪生，在保留已观测表面的同时，以与周围环境一致的方式补全未见区域。该方法重建实例级网格和高斯泼溅（Gaussian splats），构建编码物体间物理关系结构图（Structure Graph），并利用生成先验补全未见几何，继而在观测约束、接触约束和支撑约束下进行细化，得到完整且物理稳定的物体；随后将锚定于网格的高斯与真实图像以及基于几何接地的合成视图联合拟合，从而将观测到的外观一致地扩展到未见表面。在ScanNet++和Seasoned Place上的实验表明，FIRST在实例匹配召回率和渲染质量上均优于当前最先进的方法，并在物理仿真后保持了重建保真度；在Seasoned Place上进行物体重排测试进一步验证了新显露表面的几何与外观质量。

---

## 752. DreamOne: Video-Only Dreaming Enables Self-Improving Unified World-Action Models

**arXiv ID:** 2612.51192 | [PDF](https://arxiv.org/pdf/2612.51192v1)

**作者:** Junyu Zhang `[一作]` (University of Pennsylvania), Jiayuan Mao `[通讯]` (University of Pennsylvania)

**关键词:** `Robotics` `Robotic Intelligence` `Generation` `Domain Adaptation` `Meta Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `World Model` `Diffusion model` `Video` `Multimodality`

本工作研究了如何将世界-动作模型（WAMs）中所编码的关于物理交互与语言定位的丰富视频知识迁移到机器人动作上，并着重于对未见任务的泛化能力。作者基于两点洞见：其一，让WAMs想象成功的视频未来同样能够提升其动作预测能力；其二，想象视频的正确性比动作的正确性更易于评估，因为它可以通过多模态理解直接判断，而无需实际执行。他们提出的框架DreamOne是一种测试时自我改进方法，利用统一WAM的视频生成与理解能力实现自我奖励式的视频想象：为未见任务生成想象的未来轨迹，借助视频理解来评估并筛选成功的推演结果，再将这些筛选出的视频纳入测试时微调，整个过程无需额外的动作示范或物理交互。在仿真环境以及真实Franka机械臂操作任务上的实验表明，DreamOne在保留原有能力的同时显著提升了向未见任务的泛化性能，并且迭代式自我改进可带来进一步提升。作者还报告称，仅使用视频进行训练展现出良好的规模化特性，能够在没有动作标签的情况下实现高效适配，这为训练超越WAM的通用多模态模型提供了一个有前景的方向。

---

## 753. WorldRW: Consistent Long-Range World Generation by Learning to Read and Write an Online 3D Gaussian Scene

**arXiv ID:** 2612.51197 | [PDF](https://arxiv.org/pdf/2612.51197v1)

**作者:** Jiahua Dong `[一作]` (University of Illinois Urbana-Champaign), Yu-Xiong Wang `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Knowledge Distillation` `Gaussian Splatting` `World Model` `Image` `Video`

将单张图像转化为长时、可控相机视角探索的视频世界模型，在生成长序列时难以保持一致性，原因在于现有的记忆机制要么缺乏显式的场景表示，要么在逐帧预测中不断累积误差却无法加以纠正。WorldRW 通过维护一个统一的三维高斯场景作为记忆来解决这一问题：该场景显式稠密、可微渲染，并可直接由图像进行修正。一个前馈式场景更新器将每个新生成的片段写入场景，并对重叠的早期内容进行修订；而生成器在闭环中训练，通过读取场景获取世界布局，从而修复局部误差而非将其复制传播。在 DL3DV 和 RealEstate10K 上的实验表明，WorldRW 在一致性和真实感方面均优于近期的世界模型，且这一优势在 Mip-NeRF 360 和 Tanks and Temples 的域外场景中依然保持；经蒸馏的四步学生模型能以 7 fps 的速度维持这种一致性，而在真实视频上，仅更新器一项就超越了现有的在线前馈三维高斯重建方法。这些结果共同证明，可修订的三维高斯场景是一种实用的记忆机制，可实现一致的长程世界生成。

---

