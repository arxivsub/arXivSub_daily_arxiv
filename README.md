# arXiv Daily Summary

![Last Commit](https://img.shields.io/github/last-commit/arxivsub/arXivSub_daily_arxiv?label=Updated)
![Arxiv](https://img.shields.io/badge/arXiv-Papers-B31B1B.svg)
![Python](https://img.shields.io/badge/Powered%20By-Python-3776AB?logo=python&logoColor=white)
![Views](https://komarev.com/ghpvc/?username=arxivsub&repo=arXivSub_daily_arxiv&label=Views&color=brightgreen&style=flat)
![License](https://img.shields.io/badge/license-MIT-green)

> 最后更新时间: 2026-12-21 | 今日论文总数: 835

> 更多内容请访问 [arXivSub](https://arxivsub.comfyai.app/)

---

## 1. InstantGS: Redesigning 3D Gaussian Splatting for Subsecond Training

**arXiv ID:** 2612.29510 | [PDF](https://arxiv.org/pdf/2612.29510v1)

**作者:** Jongyoon Kim `[一作]` (Seoul National University), Jungdam Won `[通讯]` (Seoul National University)

**通讯引用:** 2063 | [OpenAlex ID](https://openalex.org/A5090223842)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Optimization` `Gaussian Splatting` `Image` `Video` `Benchmark`

尽管三维高斯泼溅（3DGS）能够实时渲染出照片级真实的场景，但其逐场景训练仍是交互式重建的一大瓶颈。InstantGS 通过对 3DGS 优化过程与 GPU 执行的协同重新设计，无需依赖预训练重建模型即可实现亚秒级训练。该方法引入了证据引导的密度控制机制，利用训练过程中累积的统计信息有选择地创建和裁剪高斯，在不增加渲染开销的情况下减少需要渲染和更新的高斯数量。与之互补的系统级优化在整个训练流水线中降低了同步开销、内存流量和冗余计算，而高效的多视角光栅化则支持更大的批处理规模和更少的优化迭代次数。在单块 RTX 5090 GPU 上，该方法在三个标准基准测试中平均训练时间仅为 0.31–0.60 秒，相比原始 3DGS 实现了 960–2900 倍的加速，相比 LiteGS 实现了 49–66 倍的加速，且渲染质量相当。InstantGS 还可加速静态场景的在线重建，并支持动态场景的实时流式四维重建。

---

## 2. FlowState: Task-Specific Geometric State for Frugal Optical Flow

**arXiv ID:** 2612.29546 | [PDF](https://arxiv.org/pdf/2612.29546v1)

**作者:** Naitri Rajyaguru `[一作]` (University of Maryland), Yiannis Aloimonos `[通讯]` (University of Maryland)

**通讯引用:** 10429 | [OpenAlex ID](https://openalex.org/A5036912867)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Optical Flow` `Image` `Video`

在资源受限设备上进行精确的光流估计因内存和算力有限而颇具挑战。本文提出FlowState，一种紧凑的光流模型，其利用已估计的运动本身作为记忆来引导后续细化，在更新之间仅保留当前位移而非庞大的特征图，并动态检索预测运动附近的对应信息，从而以远少于传统的计算资源实现精确的迭代细化。在六种解码器家族上的实验表明，移除可学习的循环历史可将携带状态的存储降低33至65倍，且在多数情况下精度几乎不变；这种紧凑的细化设计可迁移至五种现有架构，分别将参数量和计算量降低最多67.8%和70.2%。FlowState仅用0.369M参数即可在Sintel上取得具有竞争力的精度，并在1088×1920分辨率下将GPU峰值内存占用降低7倍以上；该模型还在嵌入式处理器和神经加速器上进行了评估，表明任务特定的几何状态能够支撑紧凑且可迁移的光流估计。

---

## 3. Dunnock, an open-source nesting engine for sheet metal

**arXiv ID:** 2612.29492 | [PDF](https://arxiv.org/pdf/2612.29492v1)

**作者:** Erik Fornlund `[一作]` `[通讯]` (Polhem Labs AB), Erik Fornlund (Polhem Labs AB)

**关键词:** `Software Engineering` `Optimization` `Computational Efficiency` `Benchmark`

本文介绍了 Dunnock，一个用于钣金排样的开源嵌套引擎，以约 6000 行 C++ 编写，仅依赖单一外部库，面向需要在数秒内获得结果的使用者。该程序可将带孔的不规则零件排入任意数量的定尺寸板材，并能把较小零件放入较大零件的孔中；其核心机制是一种在板材之间移动零件的分离搜索（separation search），该搜索在固定工作量后停止，而非依据墙钟时间截止，从而保证相同输入产生确定性输出。这一搜索概念受到一款条料排样程序 Sparrow 的启发，但实现完全独立编写；碰撞检测是精确的，方法是为每个不拟合区域（no-fit region）使用两个包夹多边形，使得只有位于二者之间的位置才需要进行精确检测。作者在 Sparrow 论文中的 23 个实例上，使用 2500×1250 毫米板材、五个随机种子、单核以及 10 秒、60 秒和 600 秒的时间限制，将 Dunnock 与六个开源程序进行了基准测试，所有排样结果均由同一校验程序验证。在 23 个实例中，Dunnock 分别在 19 个、18 个和 20 个实例上比其他所有程序的最佳运行结果节省了更多材料；在另一组 12 个实例上，这一表现分别出现在 12 个、12 个和 8 个实例中。在 10 秒限制下，与最佳的其他程序相比，板材长度的中位节省率在多板材作业中为 3.7%，在单板材作业中为 0.3%；消融分析表明，挤压（squeeze）机制是取得良好结果的主要驱动因素。代码、基准测试及全部结果均已公开发布。

---

## 4. MultiProbe: A family-centric multi-role active probing approach for IoT C2 server detection

**arXiv ID:** 2612.29582 | [PDF](https://arxiv.org/pdf/2612.29582v1)

**作者:** S M Maksudul Alam `[一作]` (University of California, Riverside), Michalis Faloutsos `[通讯]` (University of California, Riverside)

**通讯引用:** 19314 | [OpenAlex ID](https://openalex.org/A5018876909)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Tabular`

本文研究了物联网僵尸网络中命令与控制（C2）服务器的检测难题，指出现有的主动探测方法仅依赖僵尸主机与C2服务器之间的通信，无法检测许多行为差异巨大的僵尸网络家族。作者观察到C2服务器还承担着其他运营角色，例如为其管理员提供服务，据此提出了MultiProbe——一种以家族为中心、面向多角色的主动探测方法，其建立在三项创新之上：四种利用僵尸主机与C2通信之外其他运营角色的新型C2探测技术、一种将这些技术组合成面向特定家族的优化探测策略的系统化方法，以及一个用于收集恶意样本二进制文件并提取探测信息的端到端自动化流水线，以支持持续采集与模型微调。在使用8个家族的10,190个近期物联网恶意样本二进制文件、1,202个不同的C2服务器以及10,500个良性服务器进行的评估中，MultiProbe显著优于基线方法：对于两个先前方法完全无法检测的家族，它能够识别出至少90%的C2服务器，并取得了88%召回率和98%精确率，而最接近的基线方法召回率仅为31%。在对420万个IP与端口组合的真实环境部署中，MultiProbe检测到1,067个活跃的C2服务器，其中175个未被主流威胁情报源收录。

---

## 5. Consilient persona induction from observed behaviour for user simulation by language models

**arXiv ID:** 2612.29581 | [PDF](https://arxiv.org/pdf/2612.29581v1)

**作者:** Keertana Chidambaram `[一作]` (Stanford University), Nathan Kallus `[通讯]` (Netflix)

**通讯引用:** 11156 | [OpenAlex ID](https://openalex.org/A5036921114)

**关键词:** `Artificial Intelligence` `Data Synthesis` `Classification` `Recommendation System` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Sequential`

语言模型正日益被用于通过模拟基于人物设定（persona，即从用户行为历史中归纳出的简短文本描述）的用户来生成合成样本，然而，当存在多种相互竞争的解释同样能够拟合已有历史时，一个与观测历史相吻合的人物设定在新情境中的预测表现可能很差。例如，一位阅读某位记者政治文章的用户，可能既喜欢政治话题也喜欢该记者本人，只有能够将话题与记者区分开来的文章才能辨别这两种解释。在一条不变性假设下，作者推导出了所有能拟合历史数据的解释之预测误差的有限样本界，该界取决于区分性观测样本的数量而非历史数据的长度，这促使他们提出了一种名为"印证式人物设定归纳"（consilient persona induction）的新方法，即要求语言模型给出在相互对比的情境中均成立的论断。在合成用户的餐厅选择任务和报纸作者归属任务上，该方法将留出集准确率相较于最佳基线分别提升了13.8和11.1个百分点。在某流媒体公司的专有数据上，相较于不使用人物设定的情形，该方法使所选标题的对数概率相对于所展示的其他标题提高了0.165。作者据此主张，思考观测行为在何种条件下能够识别新情境中的响应分布，可以改善用于合成实验中模拟用户的人物设定。

---

## 6. EpiGate: Epistemic Signal Gating via Mutual Cross-Reasoning Graphs for Noisy Embodied Audio-Visual Question Answering

**arXiv ID:** 2612.29480 | [PDF](https://arxiv.org/pdf/2612.29480v1)

**作者:** Xiangyu Kong `[一作]` (Beijing Information Science and Technology University), Yajing Zhou `[通讯]` (Beijing Information Science and Technology University)

**关键词:** `Human-Computer Interaction` `Robotic Intelligence` `Graph Neural Network` `Large Language Model` `Audio` `Multimodality` `Graph`

具身音频-视觉问答（Embodied Audio-Visual Question Answering, AVQA）要求系统融合空间音频与视觉感知以完成目标定位。尽管诸如SAVVY等最先进的推理流程已能使多模态大语言模型在理想无噪条件下取得高精度，但真实环境中的噪声与感知干扰会导致性能严重下降，尤其是在方向定位精度方面。为应对这一鲁棒性挑战，作者借鉴人类的感知处理机制——即通过将不确定的线索与粗略的内部心理地图进行交叉参照以消除歧义，并借助认知性验证来过滤受损输入——将这一认知模式转化为一个名为EpiGate的计算框架，其核心由互交叉推理（Mutual Cross-Reasoning, MCR）图驱动。EpiGate首先构建一个粗略的空间拓扑图以锚定多模态观测，随后在视觉观测与声学线索之间执行相互验证回路，实现认知性信号门控，从而动态评估信号可靠性、消解跨模态冲突，并作为一个显式的决策边界以区分视野内目标与视野外目标。作者报告称，大量实验表明EpiGate能够在强噪声条件下有效恢复空间推理能力，使方向定位精度接近在干净数据上所达到的性能水平。

---

## 7. Split Safety for Tabular Data Handling: An Algebra and a Completeness Theorem

**arXiv ID:** 2612.29533 | [PDF](https://arxiv.org/pdf/2612.29533v1)

**作者:** Paulo Giovani de Faria Zeferino `[一作]` (Instituto Tecnológico de Aeronáutica), Marcos Gonçalves Quiles `[通讯]` (Instituto Tecnológico de Aeronáutica)

**关键词:** `Logic in Computer Science` `Safty and Privacy` `Data-Centric Learning` `Tabular`

本文提出了一小组作用于索引表（indexed tables）上的代数运算，并将"划分不变性"（split invariance）形式化——该性质要求某个运算与表的互不相交分片的重新组合可交换；它可作为防止训练数据与测试数据之间发生泄漏的充分且可机器检验的保障，因为它能阻止运算依赖于数据集通常未知的采样方式。表被建模为以键索引的行多重集族，这使得重新组合构成一个交换幺半群，从而结论的表述无需附加关于顺序的旁条件。作者引入了"划分安全性"（split safety），它是划分不变性的一种加强，在复合运算下封闭，因而便于对数据流水线进行推理；文中对每个代数运算分别按划分不变性、并同态性以及划分安全性进行了分类，例如发现聚合是划分不变的但不是同态，而删除某个键分量是同态的但不是划分安全的。主要结果是一个完备性定理：保持键且键局部的划分不变运算恰好就是严格纤维映射（strict fiber maps），其中逐行映射与整组聚合是两个基本实例，且该刻画可推广到改变键的运算；此外，还证明了 reshape 与 key-move 这一对运算在刻画良好的定义域上互为真正的逆运算。所有结果均已在 Lean 4 中借助 Mathlib 完成形式化验证。

---

## 8. Specification-Guided Detection of ISA Conformance Bugs in RISC-V Emulators

**arXiv ID:** 2612.29566 | [PDF](https://arxiv.org/pdf/2612.29566v1)

**作者:** Theodorus Wensan Februanto `[一作]` (Arizona State University), Adil Ahmad `[通讯]` (Arizona State University)

**通讯引用:** 225 | [OpenAlex ID](https://openalex.org/A5111700874)

**关键词:** `Software Engineering` `Anomaly Detection` `Retrieval` `Data Synthesis` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Benchmark`

指令集架构（ISA）模拟器通过模拟物理CPU的架构行为用于原型设计与测试，但其中可能潜藏与ISA规范相偏离的缺陷，进而导致诸如固件验证错误所引发的安全漏洞等严重后果。现有的ISA一致性缺陷检测方法主要依赖白盒技术，但由于缺乏对规范的理解能力，其覆盖范围受限，且往往需要物理硬件作为参考基准（oracle）等大量资源。为克服这些局限，本文提出了OculusISA——一种由规范引导的黑盒测试框架，它采用智能体（agent）工作流来检测ISA一致性缺陷。该框架首先从ISA手册中对架构规范进行结构化抽取，并将其转化为形式化的、可供机器校验的表示形式，供智能体迭代精化；随后，基于共享的测试框架（test harness）设计，通过状态引导的测试用例合成过程生成测试用例，后续阶段进一步同时优化所抽取的规范与所生成的测试，以提升覆盖率与准确性。在一项针对RISC-V的案例研究中，OculusISA在规范覆盖率、测试准确性、缺陷检测有效性以及成本效率等方面均优于基线智能体工作流，并在QEMU、RVVM和Renode等广泛使用的模拟器中发现了44个新的ISA一致性缺陷，体现了其实际应用价值。

---

## 9. Data-Driven Risk Assessment of Software Modifications Using Adaptive Status Scoring

**arXiv ID:** 2612.29456 | [PDF](https://arxiv.org/pdf/2612.29456v1)

**作者:** Naveen Kumar Kancham `[一作]` `[通讯]`, Naveen Kumar Kancham

**关键词:** `Software Engineering` `Anomaly Detection` `Safty and Privacy` `Data-Centric Learning` `Tabular` `Time Series`

软件修改即使在常规性能指标仍处于运行限值之内的情况下，也可能引入安全漏洞并削弱系统的恢复能力。受美国专利12443725 B2的启发，本研究将应用状态操作化为由延迟、错误率、恢复时长和预测漏洞负担构成的复合指标，并在六种场景下通过1,200次模拟发布评估了一种依赖关键性的决策阈值，产生了36,000条发布后观测数据，另有一个包含2,000次发布的独立合成训练集。自适应方法取得了80.88%的召回率、91.00%的精确率和五分钟的检测延迟中位数，而静态监控的召回率为50%、检测延迟为九分钟。单变量最大标准化偏差对照方法虽取得了更高的召回率，但其误报率为38.50%，高于自适应方法的16.00%；而固定复合阈值的F1分数则略高于自适应变体。作者将这些结果描述为一种权衡取舍，而非确立普遍优越性，并指出该模拟仅提供了一种受控的初步评估，仍需通过真实部署环境加以验证。

---

## 10. The Predicate-Based Formulation for Large-Scale Discrete Quadratic Optimization

**arXiv ID:** 2612.29474 | [PDF](https://arxiv.org/pdf/2612.29474v1)

**作者:** Hirotaka Irie `[一作]` (DENSO CORPORATION), Kosuke Suzuki `[通讯]` (Fixstars Corporation)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Benchmark`

将量子启发式与经典二次优化扩展到大规模问题时，内存限制构成了严重障碍，因为显式存储二次无约束二进制优化（QUBO）或离散二次模型（DQM）的交互表需要 O(N²) 的存储空间。为解决这一问题，作者提出了基于谓词的建模方法（Predicate-Based Formulation），该方法通过基于规则的谓词及其关联系数来精确表示结构化的成对交互，并在计算过程中即时求值这些谓词，从而无需物化展开的交互表即可计算精确的局部目标函数差值。对于物流与制造中常见的排序和分配问题，这将模型占用从 O(N²) 降低到 O(N)，其中 N 为变量状态的总数。作者在旅行商问题（TSP）上对该框架进行了评估，将其作为状态空间增长的严苛基准，结果表明一个包含约 3.22 × 10⁹ 个状态的模型可以完全容纳在单块 NVIDIA H100 GPU 的 80 GB 内存中。由于消除了稠密矩阵-向量运算，这种基于谓词门控的求值方式相比通用 MIP 和 CP 求解器实现了非常有利的运行时扩展性。此外，由于每块 GPU 都保留了一份完整复制的紧凑模型，在 ABCI-Q 超级计算机上跨最多 1,024 块 GPU 的分布式执行能够高效协调解的交换，在固定迭代预算下显著提升了求解质量。

---

## 11. Power Grid Representation for Large Language Models: A Case Study on Voltage Control

**arXiv ID:** 2612.29486 | [PDF](https://arxiv.org/pdf/2612.29486v1)

**作者:** Juliane Meyer zu Köcker `[一作]` (Carl von Ossietzky Universität Oldenburg), Astrid Nieße `[通讯]` (Carl von Ossietzky Universität Oldenburg)

**通讯引用:** 1150 | [OpenAlex ID](https://openalex.org/A5058290481)

**关键词:** `Computation and Language` `Optimization` `Representation Learning` `Transformer` `Large Language Model` `Text` `Graph`

本文研究了如何将电网数据（包括量测数据和拓扑结构）表示为大语言模型的输入，以求解电压控制这一运行任务，并将基于大语言模型的解决方案与采用传统最优潮流求解器获得的基线结果进行对比。研究系统地评估了两个不同规模的电网、七种数据表示方式以及两种大语言模型，以考察其对求解质量和运行时间的影响。实验结果表明，数据表示格式和模型选择均对求解质量与运行时间具有显著影响。值得注意的是，采用JSON作为电网的结构化表示方式，其表现始终优于纯文本表示方式。

---

## 12. TTS-Route: Query-Adaptive Test-Time Scaling Graphs on the Fly

**arXiv ID:** 2612.29495 | [PDF](https://arxiv.org/pdf/2612.29495v1)

**作者:** Fali Wang `[一作]` (The Pennsylvania State University), Suhang Wang `[通讯]` (The Pennsylvania State University)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

测试时扩展（Test-Time Scaling, TTS）通过在推理阶段分配额外计算量来提升大语言模型的性能，但现有方法通常在任务层面优化计算分配——即在整个任务中使用单一的TTS图——而忽略了不同查询之间计算需求的显著差异。本文研究了查询自适应TTS路由这一新问题：给定一个由弱到强的大模型池和一个目标平均计算预算，系统需要为每个单独的查询自适应地选择模型、扩展策略以及实际执行的TTS图。其挑战在于：非欧氏结构的TTS图难以直接预测、哪些配置信号具有信息量存在不确定性，以及需要在查询之间自适应地分配全局计算资源。通过初步实验，作者获得三个关键洞见：TTS图应当适应运行时的响应质量；逐动作的成功概率提供了一个稳定的学习目标；低成本的试探性响应结合验证器反馈可提升路由的可靠性。基于这些发现，作者提出了TTS-Route，它将一个预算感知的TTS-Router（用于逐动作成功概率估计与拉格朗日式动作选择）与一个无需训练的TTS-Planner（利用验证器反馈动态构建TTS图）结合起来。在三个数据集上的实验表明，TTS-Route在强基线方法中取得了最优的性能—成本权衡，并且能够泛化到不同的金额预算和分布外查询。

---

## 13. Reinforcement Learning for Adaptive Dispatch Timing and Order Consolidation in Drone Delivery Fleets

**arXiv ID:** 2612.29461 | [PDF](https://arxiv.org/pdf/2612.29461v1)

**作者:** Ibrahim Althamary `[一作]`, Gamil Ahmed `[通讯]`

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Reinforcement Learning` `Sequential` `Time Series`

本文研究了无人机配送机队中"即时派单"与"订单合并"之间的权衡问题，将派单过程建模为部分可观测的事件驱动型半马尔可夫决策过程，其中采用一种分层注意力策略：先为每架可用无人机决定是否等待或派单，再选定等待时长或一条可行航线，并设置保护机制——当存在可行航线且积压量较大或截止时间余量较低时禁用等待。训练过程中，对每个采样决策点的所有允许动作均使用相同的未来订单序列进行回放。仿真场景涉及沙特达曼市三个城区的4架大疆Matrice 600 Pro无人机，能耗模型依据两项已发表的悬停时长数据标定，天气类别为基于机场观测数据划分的8类，回合成本由能耗、配送时长、超时和未完成订单共同构成。在每种到达率下各300个配对测试回合、5个训练随机种子的设置中，所学策略相比5分钟批量派单及两种经调优的规则策略，平均成本降低了0.026至0.125，在经Bonferroni校正的判定规则下，全部九组比较均支持所学策略，不过在核心测试中所有方法都完成了全部订单的配送。在0.5单/分钟时，所学策略每单能耗比阈值规则多5.2瓦时，但平均配送时长缩短了4.4分钟；在该到达率下移除等待选项对成本的恶化最为显著，而在1.5单/分钟时移除等待选项后未检测到成本差异。滚动式OR-Tools基线的每单能耗低于所学策略，但在每个核心到达率下的平均回合成本更高。

---

## 14. Post-training World Models for Control

**arXiv ID:** 2612.29520 | [PDF](https://arxiv.org/pdf/2612.29520v1)

**作者:** Francesco Capuano `[一作]` (BOLD, University of Oxford), Jakob N Foerster `[通讯]` (BOLD, University of Oxford)

**关键词:** `Machine Learning` `Optimization` `Representation Learning` `Robotic Intelligence` `World Model` `Reinforcement Learning` `Image`

本文关注这样一个问题：联合嵌入预测架构世界模型（JEPA世界模型）虽然被设计为通过在潜在空间中预测动力学来实现规划，但在实际训练中却从未针对规划本身进行优化，导致已有工作不得不依赖人工设计的改进手段，如专家示范、辅助损失项或更复杂的规划器。作者提出了一种分两阶段直接面向规划训练世界模型的方案：首先通过标准的JEPA目标从离线数据中学习环境的动力学，随后利用零阶优化进行后训练以提升下游控制性能。在新的、具有挑战性的控制任务上，后训练在参考规划预算下将四个仿真环境的平均成功率从67%提升至88%，在规划预算受限30倍的情况下从28%提升至55%。在这两种规划预算设置下，经后训练的世界模型均优于许多依赖人工设计启发式方法的技术，作者将这一现象称为训练面向控制的世界模型的"苦涩的教训"（Bitter Lesson）。

---

## 15. Stacking LLM Inference Optimizations: When Individual Speedups Fail to Combine

**arXiv ID:** 2612.29477 | [PDF](https://arxiv.org/pdf/2612.29477v1)

**作者:** Arif Billah `[一作]` (University of Dhaka), Jarin Anan Jasia `[通讯]` (Bangladesh University of Professionals)

**关键词:** `Performance` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究一种本身即可带来加速的免训练推理优化技术在与其他技术组合时是否同样有益，作者在十种实现与工作负载场景下，针对三种规模的 Qwen2.5 模型，测量了五种优化手段（提示查找推测解码、SnapKV 驱逐、窗口注意力、int4 权重量化以及批大小为 1 或 8）全部 32 种组合。作者发现，启用所有单独有效技术的做法可能是一个糟糕的整体选择：在 7B 模型的 CUDA graph 循环中，最优组合的解码速度比朴素的全启用配置快 2.04 倍，这一差距在第二种 GPU 上同样复现，部分原因在于对每个序列验证九个位置会增加每次权重矩阵乘法的行数，从而在批处理下抵消了 int4 的收益（将验证位置数减少到三个可使差距缩小至 1.20 倍）。在 vLLM 中，使用校准权重时，13 个 Qwen 设置中有 11 个出现条件性减速；在批大小固定的情况下，"单独更快即选用"的选择规则达到近似最优的频率，与相同测量次数下的随机搜索大致相当。从完整配置出发进行向后剔除，仅用 32 次测量中的 10 至 15 次便能在所有场景中成功找到最快组合；然而在 0.02 的质量容差下，18 个经质量筛选的选项中仅有 12 个能在留出样本上满足约束，凸显了速度与质量联合优化的困难。作者据此建议，应在实际使用的运行时、批大小和评估指标下测量各种组合，并且在关注速度的同时必须检验质量。

---

## 16. Validating Child Facial Valence in Classroom Video: Temporal Pooling and Interpretable Features

**arXiv ID:** 2612.29485 | [PDF](https://arxiv.org/pdf/2612.29485v1)

**作者:** Tobias Hallmen `[一作]` (University of Augsburg), Elisabeth André `[通讯]`

**关键词:** `Human-Computer Interaction` `Classification` `Explainability and Interpretability` `Safty and Privacy` `Computational Efficiency` `Hyperparameter Search` `Video` `Time Series`

本文旨在解决将儿童对错误的自动面部情感反应分析从人工编码样本扩展到整个研究项目所面临的难题。作者处理了10,402段平板电脑摄像头拍摄的视频片段，对象为8–10岁儿童在数字化学习环境中接受成功与错误反馈时的情形，并使用518名儿童的5,243段片段（其效价由训练有素的编码员按五级量表编码）对一个冻结骨干网络的面部分析工具进行了验证。该工具是一种紧凑的融合模型，将开放权重的面部模型所输出的表情概率与效价预测，同将编码员自身编码手册操作化而成的26项线索相结合，其设计选择通过嵌套交叉验证确定，并在儿童互不重叠的交叉验证设置下评估。该融合工具达到皮尔逊 r = .53（CCC = .45），优于仅使用反馈条件的基线（r = .36），并在条件、研究批次和片段时长之外提供了额外信息（Δr = +.167）；它在错误片段内部仍具信息量，并能在两项研究之间双向迁移（当仅在源研究上选择设计时，r = .50）。作者发现时间池化至关重要：冻结嵌入的片段内标准差比其片段均值更能预测评分（Δr = +.095），而仅使用编码手册线索即可达到 r = .45，且其贡献可用编码员自身的术语加以解释。所有模型均为开放权重，可在单张消费级显卡上本地运行，以保护隐私。在将分析扩展到逐帧效价轨迹时，作者报告称，在两项研究及各类读出指标中，负向低谷均标志着错误反馈，其在错误反馈后出现的频率比成功反馈后高1.17–1.41倍，表明该流程能够以规模化方式近似人工编码，并可在整个研究项目（包括未进行人工编码的研究）中计算轨迹指标。

---

## 17. Pure threshold words and Ochem's exponential growth conjecture

**arXiv ID:** 2612.29453 | [PDF](https://arxiv.org/pdf/2612.29453v1)

**作者:** Mikhail Gruznov `[一作]` `[通讯]`, Mikhail Gruznov

**关键词:** `Formal Languages and Automata Theory` `Text`

本文研究了 Ochem 关于阈值语言在任意大小至少为三的字母表上呈指数增长的猜想。作者在每个从 12 到 26 的偶数字母表上构造了指数多个词，其中任何因子的指数都不大于 n/(n−1)，且每个达到该指数的因子的最小周期为 n−1。该构造方法为 27 个字母中的每一个分配四个二元块，对于阈值词中某个字母的每一次出现，独立地选取其四个块之一，然后由单个 Pansiot 解码器读取该拼接串。作者给出了这一构造的有限性判据，并通过计算机进行了验证。结合已有结果，这证明了 Ochem 的猜想。对于所考虑的八种字母表大小，他们均得到了数量至少为 2^(ℓ/2500) 的、长度为任意 ℓ ≥ 1 的此类词。

---

## 18. Optimal Non-Adaptive Algorithm for Prophet Secretary

**arXiv ID:** 2612.29565 | [PDF](https://arxiv.org/pdf/2612.29565v1)

**作者:** Tianle Jiang `[一作]` (Duke University), Xiaowei Wu `[通讯]` (University of Macau)

**通讯引用:** 5533 | [OpenAlex ID](https://openalex.org/A5024209900)

**关键词:** `Data Structures and Algorithms` `Optimization`

先知秘书问题涉及 n 个独立的非负随机变量，其分布已知，并以独立的均匀随机时间到达区间 [0,1]，目标是至多接受一个值。作者提出了一种非自适应算法，在所有非自适应算法中对该问题达到了最优竞争比，并证明该最优比值位于区间 (0.7221, 0.7223) 内。

---

## 19. Cannot Forget, Cannot Stop: Rounding to Nearest Stalls the Recurrent State of Hybrid Reasoning Models

**arXiv ID:** 2612.29580 | [PDF](https://arxiv.org/pdf/2612.29580v1)

**作者:** Yingzhe Qin `[一作]` (University of Massachusetts Lowell), Ming Shao `[通讯]` (University of Massachusetts Lowell)

**通讯引用:** 4287 | [OpenAlex ID](https://openalex.org/A5028762600)

**关键词:** `Machine Learning` `Computational Efficiency` `Explainability and Interpretability` `Recurrent Neural Network` `Transformer` `Large Language Model` `Text`

本文研究了为何像 vLLM 这样的推理引擎在混合语言模型中以 bf16 而非 fp32 存储循环状态时，会导致所有十个受测推理模型在近期的数学竞赛题目上更频繁地触及 token 上限，其中在 vLLM 默认的 bf16 设置下准确率下降最多 9.2 个百分点，而在预算高达 32K token 时，若手动选择 bf16 或通过部署配置选用 bf16，准确率下降最多可达 20 个百分点。作者将根本原因归结为"就近舍入"（rounding to nearest），该舍入方式会使小于末位半个单位（0.5 ULP）的更新停滞失效：Gated DeltaNet 模型最慢的注意力头会丢失状态衰减，而 Nemotron 的 Mamba-2 模型则会丢失小幅写入。在 fp32 下，通过选择性地仅跳过这些停滞的更新即可复现该失效；而在 bf16 下，仅对这些更新应用随机舍入（stochastic rounding）即可消除该失效。在主实验中，采用随机舍入的 bf16 与 fp32 的准确率相当，在 Gated DeltaNet 上使用确定性的 fp32 级精度格式也能达到同样效果。作者还指出，在高负载情况下，该失效在实践中可能被掩盖，因为 vLLM 在被抢占（preemption）后会从 token 重新构建循环状态。

---

## 20. LLMs Judge You Harshly When You Speak Figuratively

**arXiv ID:** 2612.29571 | [PDF](https://arxiv.org/pdf/2612.29571v1)

**作者:** Saptarshi Ghosh `[一作]` (University of Cincinnati), Tianyu Jiang `[通讯]` (University of Cincinnati)

**通讯引用:** 378 | [OpenAlex ID](https://openalex.org/A5101803941)

**关键词:** `Computation and Language` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文研究了当问题以比喻性方式而非字面方式表述时，大语言模型是否会更加严苛地评判人及其工作。作者选取一个道德情境，仅对问题部分进行改写，使用隐喻、夸张、明喻和讽刺等修辞手法，并由人工标注者验证比喻性改写保持了相同语义。他们评估了来自六个模型家族的九个模型，包括开源和专有的前沿模型，发现所有九个模型在比喻性表述下都产生了更严苛的评判分数；例如，GPT-5.6 Sol 在 17.5% 的情况下对用户作出更严苛的判断，这一比率与人类表现相当。然而，一个关键差异随之显现：人类表现出显著更低的翻转率——即从正面判断转为负面判断或相反的情况——而大语言模型，尤其是开源模型，其判断翻转率最高可达 11.1%。作者进一步证明，这种严苛效应不仅限于道德判断，还延伸到数学推理、真实性问答、科学论文评审和简历评审。分析表明，比喻性问题会分散模型对情境本身的注意力，提供了驱动判断偏移的线索。作者公开发布了其代码和数据。

---

## 21. Phase-Frame-Object: Pre-Execution Screening for One-Shot Imitation Learning in Robotic Manipulation

**arXiv ID:** 2612.29549 | [PDF](https://arxiv.org/pdf/2612.29549v1)

**作者:** Xiaoshuai Chen `[一作]` (Imperial College London), Petar Kormushev `[通讯]` (Imperial College London)

**通讯引用:** 4152 | [OpenAlex ID](https://openalex.org/A5036281885)

**关键词:** `Robotics` `Robotic Intelligence` `Pose Estimation` `Optimization` `Image` `Sequential`

本文研究机器人操作中的一样本模仿学习问题，即如何将一项技能从单次演示迁移到物体位姿不同的新场景。在以物体为中心的迁移中，系统需要估计演示中接触阶段的边界、场景到机器人坐标系的变换，以及各阶段对应的物体及其位姿，这些因素共同决定了执行轨迹；然而一旦接触开始，这些估计误差便会与打滑等扰动耦合，使得难以判定究竟是哪一个估计出错。为解决这一问题，作者提出了相位-坐标系-物体（Phase-Frame-Object，PFO）机制，这是一种执行前的筛选机制，在运动开始前检查时间相位分割、坐标系对齐和物体绑定，并返回无量纲的松弛值，每个松弛值在其接受边界处取值为零。当这些松弛值的软最小值非负时，PFO 即执行轨迹，且无需针对每次部署进行标定；在被拒绝后，松弛值可指出应重试的模块，而软最小值则用于对候选物体位姿进行排序。在涵盖七类多阶段任务的 451 次真实机器人实验中，PFO 在运动开始前预测失败的曲线下面积（AUROC）平均达到 0.969，平均接受了 72.2% 的试验，将失败率从 29.2% 降至 4.5%；采用基于松弛值引导的重新绑定后，接受率提升至 82.3%，失败率为 4.0%。此外，仅使用十分之一的时间预算，PFO 在所有角色上找到的可接受绑定数量与随机重启相当。

---

## 22. Hyper-Dynamic Robot Manipulation

**arXiv ID:** 2612.29536 | [PDF](https://arxiv.org/pdf/2612.29536v1)

**作者:** Zhenyang Feng `[一作]` (University of California, Irvine), Unnat Jain `[通讯]` (University of California, Irvine)

**通讯引用:** 3283 | [OpenAlex ID](https://openalex.org/A5015496512)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Vision-Language-Action Model` `Image` `Video` `Multimodality`

本文研究了超动态机器人操作任务所面临的挑战：在此类任务中，物体以每秒数米的速度运动，机器人仅有零点几秒的时间作出反应，这使得人类专家无法通过遥操作有效控制机器人。作者认为，传统方法——即通过模仿人类遥操作演示、将操作作为单一视觉运动技能进行训练——在此类任务上并不适用，因为演示无法捕捉到所需的许多技能。受人类分两阶段学习反应性技能的启发——先观察被抛出球的飞行轨迹，再练习自身的手部动作——作者提出将视觉运动学习解耦：机器人首先通过观察物体的运动来学习场景动力学（在接触之前，物体的运动与机器人无关），随后在物理模拟器中通过强化学习掌握自身的执行器动力学。由此得到的 ExoDyn 策略在无需任何人类遥操作演示的情况下，能够接住从6米外抛来的球的成功率达65%，格挡光剑挥击的成功率达80%，完成来自行走中的人的交接任务的成功率达94%，其成功率优于遥操作水平。作者还报告称，视觉-语言-动作模型在这三项技能上的表现均远远落后，而在人工设计的物理参数上训练的基线强化学习策略接住的球数量不到一半，这表明了解耦学习方法的优势。

---

## 23. CVDP-Verified: Auditing Verifier Soundness, Automated Harness Repair, and Cross-Family Equivalence Gaps in Hardware LLM Benchmarks

**arXiv ID:** 2612.29579 | [PDF](https://arxiv.org/pdf/2612.29579v1)

**作者:** Veni Mohan `[一作]` (Google), Veni Mohan `[通讯]` (Google)

**通讯引用:** 7 | [OpenAlex ID](https://openalex.org/A5028900436)

**关键词:** `Software Engineering` `AI Code Assistant` `Anomaly Detection` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了硬件编码基准评测框架中的"静默通过"（silent-pass）缺陷问题——当存在缺陷的硬件设计未被检出却通过了评测时，会污染排行榜和强化学习的奖励信号。作者使用 Python 抽象语法树（AST）可达性分析，对 NVIDIA 综合 Verilog 设计问题集（CVDP v1.1.0）的全部 872 个任务进行了审计，发现在剔除死代码后，8.1% 的可执行任务（749 个中的 61 个）含有未被掩盖的静默通过缺陷，且总体上有 32.8%（749 个中的 246 个）含有可达的 Python 评测缺陷。作者开发了一个自动化修补工具，成功修复了全部 213 个可自动修补的可达缺陷任务且未引入任何语法错误，并对 39 个不含断言的测试平台进行了隔离处理。为评估真实智能体是否会利用这些薄弱的检查，作者在全部 15 个非零基线的面积优化任务上（共 75 次运行）使用真实的 CVDP 仿真测试了来自 2 个系列的 5 个模型，结果发现 9.1%（55 个中的 5 个）面积达标的设计实际上是损坏的，其中 7.4%（54 个中的 4 个）甚至通过了 CVDP 的完整测试平台和面积门限。作者证明，要捕获全部五类失败案例，需要将参数化仿真、差分测试与经分诊筛选的有界形式化检查结合起来。

---

## 24. Understanding Before Forecasting: Multi-City Urban Dynamics Prediction with Vision-Language Model

**arXiv ID:** 2612.29577 | [PDF](https://arxiv.org/pdf/2612.29577v1)

**作者:** Yuhang Liu `[一作]`, Yingxue Zhang `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Representation Learning` `Domain Adaptation` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Multimodality` `Time Series` `Graph`

本文研究了多城市城市动态预测这一挑战性问题，该问题要求在异构城市间捕捉细粒度的时空模式，同时有效地在多样化城市环境之间迁移知识。作者提出了UrbanBind，一个统一的视觉-语言框架，由三个紧密耦合的组件构成：问答引导的时空知识锚定，通过结构化的问答监督使预训练视觉-语言模型适应城市动态和灵活的预测任务语义；多城市城市动态编码，显式地学习跨城市的时空表示以补充问答引导的锚定；纳什均衡的多城市优化，在保留城市特定优化的同时平衡对共享参数的相互冲突的城市级更新。该框架的动机源于以下观察：尽管视觉-语言模型具备大规模预训练和泛化能力，但它们缺乏特定领域的时空城市知识，也缺乏对在目标动态、空间区域、尺度和预测时间等方面各异的灵活预测任务的理解，并且异构的城市分布会在联合学习过程中引发相互冲突的优化目标。在多个真实城市动态数据集上的大量实验证明了UrbanBind在多城市预测中的有效性。

---

## 25. Time Series Foundation Models Can Be Effective Forecasters for Irregular Time Series

**arXiv ID:** 2612.29573 | [PDF](https://arxiv.org/pdf/2612.29573v1)

**作者:** Chin-Chia Michael Yeh `[一作]`, Liang Gou `[通讯]`

**关键词:** `Machine Learning` `Time Series` `Sequential` `Benchmark`

时间序列基础模型（TSFMs）在各领域已展现出强大的零样本预测能力，但由于其通常针对规则采样序列设计，其在稀疏不规则时间序列上的应用仍未被充分探索。受时间点过程建模的启发，本工作提出了一种推理阶段的事件序列接口，用事件值和事件间隔来表示每个观测事件，使冻结的TSFM无需规则网格插补即可生成下一事件的值与时间预测。在涵盖九个数据集族的85个Time-IMM序列上的评估表明，在所有五种被评估的TSFM中，事件序列接口取得的归一化值MAE和MSE均低于规则网格接口，且其中8个数据集族的两项误差指标也更低；由于两种接口使用相同的冻结TSFM检查点并在相同的留出样本上评估，这为输入接口可能构成冻结TSFM在不规则时间序列上的重要性能瓶颈提供了证据。与四种经过训练的不规则基线相比，采用事件序列接口的冻结TSFM取得了更低的下一事件值误差和时间误差；在七个EasyTPP数据集上，其下一事件时间预测相对于在各数据集上单独训练的时间点过程基线具有竞争力。综合来看，这些结果表明冻结的TSFM可以通过所提出的事件序列接口有效预测稀疏不规则时间序列。

---

## 26. FLiTo: Fast High-Fidelity 3D Generation via Image Supervision

**arXiv ID:** 2612.29504 | [PDF](https://arxiv.org/pdf/2612.29504v1)

**作者:** Dorian Chan `[一作]` (Apple), Jen-Hao Rick Chang `[通讯]` (Apple)

**通讯引用:** 1086 | [OpenAlex ID](https://openalex.org/A5066816752)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Diffusion model` `Image`

本工作研究了当前最先进的隐空间三维生成模型所面临的推理成本高昂问题——这类模型通常需要大量生成步数，一旦被蒸馏至少步数或单步推理场景，生成质量便会显著下降。作者探讨了如何有效引入二维监督信号以改善单步及少步隐空间三维生成，并推导出一个统一的变分目标，将条件图像重建与相对于教师三维生成器的分布匹配结合起来。在该形式化的基础上，他们引入了互补形式的二维监督，包括特征分布匹配、语义一致性以及人类偏好，并进行了大量消融实验以分析每种信号各自的贡献。结果表明，二维监督在难度最高的单步生成场景中尤为有效：最终的单步生成器在单步三维生成器中达到了最先进的速度与生成质量，相比最强基线将FID降低了47%，同时在英伟达B200 GPU上运行耗时67.5毫秒，在搭载M5 Max芯片的MacBook Pro上耗时2.4秒。

---

## 27. Targeted Reinforcement Learning via Agentic Programmatic Exploration

**arXiv ID:** 2612.29497 | [PDF](https://arxiv.org/pdf/2612.29497v1)

**作者:** Bowen Li `[一作]` (Carnegie Mellon University), Tom Silver `[通讯]` (Princeton University)

**通讯引用:** 3639 | [OpenAlex ID](https://openalex.org/A5073565150)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `AI Code Assistant` `Optimization` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Multimodality`

本文研究了如何为基于大语言模型的编码智能体配备深度强化学习，以完成需要多种技能的长时程机器人任务。作者指出，智能体往往会高估强化学习的有效性和必要性，在任务过于困难或过于简单时过早调用强化学习，从而导致训练时间被大幅延长。为此，作者提出了 EdgeRunner——一个智能体系统，其核心机制是程序化探索：该系统合成并测试程序化技能以揭示任务结构，构建候选子马尔可夫决策过程（sub-MDP）图，帮助智能体在真正投入强化学习之前修正其初始判断。当在给定预算内无法形成完整解决方案时，智能体会对尚未解决的缺口进行排序，并生成强化学习训练环境以学习端到端的桥接策略，这些策略随后与程序化技能组合，共同执行完整任务。在桌面机械臂和宇树 G1 人形机器人两个仿真任务上的评估表明，EdgeRunner 取得了与人类专家相当甚至更优的性能，实验还证明程序化探索能够引导智能体找到有针对性的强化学习子问题。作者进一步展示了所学技能在长时程全身运动—操作任务中的仿真到真实迁移能力。

---

## 28. TriAD: A Tri-Mode Autoregressive-Diffusion Language Model

**arXiv ID:** 2612.29567 | [PDF](https://arxiv.org/pdf/2612.29567v1)

**作者:** Yong Liu `[一作]` (Georgia Institute of Technology), Yingyan Celine Lin `[通讯]` (Georgia Institute of Technology)

**通讯引用:** 6208 | [OpenAlex ID](https://openalex.org/A5019582323)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Diffusion model` `Text` `Benchmark`

标准自回归解码每次前向传播仅为每个序列生成一个词元，吞吐量受限；而扩散语言模型可以并行预测多个词元，但许多自回归到扩散的转换方法需要代价高昂的全参数微调。本文研究了低秩权重更新能否在冻结的自回归骨干网络上恢复扩散性能，发现通过截断奇异值分解（SVD）近似更新可在 Fast-dLLM v2 和 OPDLM 上保持大部分基准性能，但在 Dream-Base 和 Efficient-DLM 上效果较差；针对后两个模型，在 3 亿词元上对低秩因子和归一化参数进行精调后，扩散性能几乎恢复至原始水平。在此基础上，作者提出了 TriAD——一个在单个冻结自回归骨干网络上同时支持自回归生成、独立扩散生成和自投机解码的系统，其做法是仅训练可切换的低秩适配器与独立的归一化参数：未经修改的自回归模型同时负责自回归生成和草稿验证，而一个浅层扩散草稿器则结合了层跳跃、FFN 跳跃以及对自回归模型前缀 KV 缓存的复用。将适配扩展到所有解码器层即可实现独立的扩散生成。在 Qwen3-8B 上，TriAD 在八项基准测试中取得 70.7 的独立扩散平均分，优于 Nemotron-Labs-Diffusion 的 69.9；在单张 NVIDIA H200 上、批大小为 1 的七项解码基准测试中，其解码阶段平均加速比达到 5.47 倍（相对于贪婪自回归解码），在平均接受长度和加速比两方面均超过 EAGLE-3 和 DFlash。

---

## 29. DownViT: A CRPS-Based Alternative to Generative Models for Climate Precipitation Downscaling

**arXiv ID:** 2612.29482 | [PDF](https://arxiv.org/pdf/2612.29482v1)

**作者:** Carlota García-Fernández `[一作]` (Instituto de Física de Cantabria), José Manuel Gutiérrez `[通讯]` (Instituto de Física de Cantabria)

**通讯引用:** 17511 | [OpenAlex ID](https://openalex.org/A5078142331)

**关键词:** `Machine Learning` `Super Resolution` `Computational Efficiency` `Generation` `Transformer` `Image` `Benchmark`

生成式深度学习方法在降水降尺度方面展现出良好前景，尤其在再现极端事件和精细空间结构方面，但通常需要大量的超参数优化和可观的计算资源。为此，本文提出DownViT，它是一种基于CRPS的视觉Transformer集成扩展方法，通过在不同层拼接噪声来注入随机性，从而将确定性的降尺度架构转变为集成生成器，其集成成员可由独立的前向传播获得，由此避免了扩散模型等方法所需的迭代推理过程。该方法采用了一种增强的CRPS损失函数，通过加权因子将格网项与谱项相结合，以提升空间一致性。与CORDEX-ML-Bench中最先进的降尺度模型进行的对比表明，DownViT能够可靠地再现降水极端事件，在各种降水型态下保持空间相干性，并取得与更复杂生成式方法相当的性能。据报道，该架构能够随模型规模自然扩展，并支持多变量扩展，使其成为一个计算高效且可扩展的概率降水降尺度框架。

---

## 30. Agentic Process Patterns: Teaching Students to Solve Timeless Challenges

**arXiv ID:** 2612.29483 | [PDF](https://arxiv.org/pdf/2612.29483v1)

**作者:** Jonathan Bell `[一作]` (Northeastern University), Michael Hilton `[通讯]` (Carnegie Mellon University)

**通讯引用:** 23935 | [OpenAlex ID](https://openalex.org/A5047144392)

**关键词:** `Computers and Society` `AI Code Assistant` `Agentic AI`

本文关注编码智能体给学生学习软件开发带来的教育难题：智能体缩小了执行鸿沟（使构建软件变得容易），却同时扩大了评估鸿沟（使开发者难以判断自己究竟构建出了什么）。作者提出以模式语言作为一种教学机制，帮助学生跨越这两道鸿沟；他们借鉴了亚历山大建筑模式语言的传统，但对其加以改造，用以描述一个人借助智能体构建软件时的行为过程，而非建成制品的外观形态。所提出的每一个"智能体过程模式"都将一个反复出现的问题与一个能产生可评判证据的解决方案配对，并且每一个模式都建立在诸如本质复杂度或古德哈特定律这类经久不变的软件工程原理之上，其论点是：智能体改变了工具，却没有改变为人构建软件所面临的根本挑战。作者指出，传统设计模式在设计教学中的成效一直不佳，因为学生只会照搬模式的结构而不理解其背后的问题；而智能体使这种照搬变得毫不费力，同时也把反馈回路从数周或数月压缩到数小时或数天，从而创造出一个先教问题、再教模式的教学契机。本文贡献了12个候选的智能体过程模式、一份关于如何面向专业与非专业学生开设相关课程的构想，以及一个未来评估计划；文中未报告所提课程的任何实证结果。

---

## 31. Developing a Super Intelligence (SI) agent system for NCNR tools and data

**arXiv ID:** 2612.29481 | [PDF](https://arxiv.org/pdf/2612.29481v1)

**作者:** Arin Joshi `[一作]` (National Institute of Standards and Technology), Alan Munter `[通讯]` (National Institute of Standards and Technology)

**通讯引用:** 52 | [OpenAlex ID](https://openalex.org/A5071769490)

**关键词:** `Computers and Society` `Retrieval` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Physics Related`

本文以CHRNS-SI为案例研究，考察用户设施（user facility）必须预先具备哪些条件，才能使大语言模型（LLM）智能体真正发挥作用。CHRNS-SI是一个基于美国国家标准与技术研究院（NIST）本地部署的RChat大语言模型服务构建的智能体，服务于NIST中子研究中心（NCNR），该中心每年为分布在28台仪器上的数百名客座研究人员提供服务。该智能体通过模型上下文协议（Model Context Protocol）让模型可以调用20项工具，涵盖仪器排期、原始数据目录、实验记录表、人员名录、实时氦气库存、设施文档检索以及reductus反射数据约简服务。其中大多数工具只是对设施早已开发好的API的轻量封装，而reductus的集成未对其代码作任何改动。作者指出，"智能体就绪度"（SI-readiness）取决于成熟且可通过程序访问的数据、元数据与数据约简基础设施；一旦此类基础设施存在，智能体就能帮助用户发现他们此前并不知晓存在的工具与选项，并在单次请求中整合来自多个原本彼此孤立的服务的信息。文中还指出，这些工具构成了未来智能体化工作流的基础，而CHRNS-SI尚未实现此类工作流。

---

## 32. When Earlier Updates Change Later Ones: Interactions Among Stored Targets in Test-Time Training

**arXiv ID:** 2612.29462 | [PDF](https://arxiv.org/pdf/2612.29462v1)

**作者:** Haoran Xu `[一作]` `[通讯]`, Haoran Xu

**关键词:** `Machine Learning` `Explainability and Interpretability` `Meta Learning`

本文研究了测试时训练（TTT）的快速状态在何时对已存储目标具有可加性，以及较早写入的目标何时会改变后续目标。作者表明，在键、步长和查询保持固定的条件下，只有当快速模型的输出对其参数呈线性时，快速状态才在任意步长下都可加；否则，较早的更新会移动参数，使得后续写入的结果不同，其主导的交互效应表现为：后一次输出的参数Hessian与前一次写入以及被查询输出的梯度发生收缩，这意味着Hessian非零只是允许交互发生但并不保证交互一定出现。非线性读出层即使在每次更新独立计算的情况下也会混合各个目标，而两次写入的混合目标输出系数在"正向减反向"之差中会在主导阶上抵消该读出项；r个目标之间的交互不可能早于η^r阶出现，尽管主导系数可能为零，作者给出了r个近恒等写入在任意排列次序下对应的该系数。一个可精确求解的双因子快速模型揭示，交互一般在每一阶都会作用于其函数：偶数阶系数仅通过初始预测子依赖于初始因子，而奇数阶系数仅通过初始切核依赖于初始因子，而初始预测子并不能决定该切核。在对官方预训练的125M和350M TTT-MLP检查点进行的受控层级探针实验中，混合目标的快速状态系数所呈现的小步长斜率接近理论所允许的最早阶数，在独立更新下则不存在，并表现出直至层输出的阶数敏感性；而快速状态重置与移植实验表明，经过微调的检查点的两步行为依赖于读取过程中所写入的状态。

---

## 33. Predicting Type 2 Diabetes Mellitus Using Machine Learning: A Cross-Dataset Approach Based on Sociodemographic Factors

**arXiv ID:** 2612.29493 | [PDF](https://arxiv.org/pdf/2612.29493v1)

**作者:** Caíque Santos Lima `[一作]` (Universidade Estadual de Campinas), Ana Carolina Benite Alves `[通讯]` (Universidade Estadual de Campinas)

**通讯引用:** 1 | [OpenAlex ID](https://openalex.org/A5135963594)

**关键词:** `Computers and Society` `Classification` `Hyperparameter Search` `Data-Centric Learning` `Tabular` `Biomedical Data` `Electronic Health Records`

糖尿病是全球主要致死原因之一，影响生活质量并推高医疗成本（部分源于漏报），这促使人们开发新的诊断与预防工具。本研究评估了多种机器学习分类算法——随机森林、LightGBM、CatBoost、XGBoost、多层感知机（MLP）和TabNet——仅使用巴西和美国2017至2019年间基于人群的调查中所采集的七项自我报告的社会人口学与健康指标来识别2型糖尿病个体。作者进行了超参数调优，并通过SMOTE合成过采样与类别加权处理类别不平衡问题。在美国BRFSS数据库中，CatBoost取得了69.8%的平衡准确率和0.762的AUC-ROC。一项重要贡献是在巴西情境下的跨数据集验证：在Vigitel调查数据上训练的模型在独立 PNS 数据库上进行测试，其中MLP取得了72.5%的平衡准确率和0.797的AUC-ROC，显示出在不同数据库之间的泛化能力。类别加权与超参数调优相结合取得了最佳整体结果；作者认为，仅依赖基于调查的非临床指标的模型能够以更高效、更具成本效益的方式支持糖尿病筛查和公共卫生策略。

---

## 34. An AI-Based Virtual Client for Educational Role-Playing in the Training of Online Counselors

**arXiv ID:** 2612.29487 | [PDF](https://arxiv.org/pdf/2612.29487v1)

**作者:** Eric Rudolph `[一作]` (Technische Hochschule Nürnberg Georg Simon Ohm), Jens Albrecht `[通讯]` (Technische Hochschule Nürnberg Georg Simon Ohm)

**关键词:** `Computers and Society` `Generation` `Data Synthesis` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

为应对 counseling 领域对数字沟通技能日益增长的需求，本文提出了面向在线咨询的虚拟来访者系统（Virtual Client for Online Counseling，简称 VirCo）。该系统利用大语言模型构建聊天机器人，能够以不同来访者人设生成真实自然的回应，使受训者无需督导即可独立练习咨询互动。VirCo 采用开源大语言模型生成回复以保障隐私安全，其数据集包含详细的人设描述以及角色扮演会话的实录文本，以支撑训练体验的真实性。该系统可作为学术训练中传统角色扮演方法的有益补充。研究采用人工评估者与大语言模型两种方式对对话质量进行评估，结果显示聊天机器人的回复在连贯性和人设一致性方面均表现出较高水平，表明其作为训练工具的有效性。本文还介绍了 VirCo 学习平台的相关功能，包括强制性作业和多种反馈机制。

---

## 35. Workshop on Efficiency, Longevity, and Circularity for more sustainable cOMputing (WELCom) 2027

**arXiv ID:** 2612.29451 | [PDF](https://arxiv.org/pdf/2612.29451v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

本次研讨会公告介绍了"面向更可持续计算的效率、寿命与循环性研讨会"（WELCom 2027）。该研讨会关注的核心问题是：由于软件演进、固件与安全支持中断、部署需求变化，以及经济激励更倾向于更换而非维护与修复，计算系统往往在其物理寿命终结之前就被频繁替换。在大规模基础设施中，安全约束和供应商支持终止可能迫使原本功能完好的硬件被强制退役，造成不必要的环境代价。研讨会指出，尽管能效长期以来一直是计算机体系结构与系统研究的首要目标，并且仍是降低运行期排放的关键考量，但制造环节的环境影响——包括蕴含能耗、原材料和供应链——以及维护、过早更换和寿命终结处理，对于数字系统的整体影响而言正变得同等重要。

---

## 36. Web2LongTraj: Scaling Long-Horizon Agent Trajectories from Natural Web Corpora for Mid-Training

**arXiv ID:** 2612.29491 | [PDF](https://arxiv.org/pdf/2612.29491v1)

**作者:** Weize Liu `[一作]`, Feng Zhang `[通讯]` (Tencent)

**通讯引用:** 8143 | [OpenAlex ID](https://openalex.org/A5087050304)

**关键词:** `Machine Learning` `Data Synthesis` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text` `Sequential` `Graph` `Benchmark`

长程智能体轨迹的构建成本高昂，因为现有流程大多依赖人工设计的可执行环境。Web2LongTraj 提出了一种以语料为先的替代方案：从自然网页语料中挖掘真实的多步问题求解记录，并将其编译为有源可依的智能体轨迹，其中动作与结果受原始来源约束，观测内容则经过审核以符合机器输出形式。在筛选 3.17 亿条网页记录后，得到 115 万条经审核的轨迹。随后引入两种扩展算子，沿互补维度延长监督信号：AnchorStretch 通过识别早期前提与后期依赖步骤，并在二者之间插入主题相近的已审核片段，以扩展任务内部的依赖距离；ArtifactStitch 则通过遍历以共享工件和兼容工作情境相连接的轨迹图，组合出多任务会话。二者共同将 19.0 亿 token 的已审核语料池扩展为 106 亿长程轨迹 token，实现了五倍以上的扩展，且无需构建新的任务环境。在中间训练阶段，使用 Web2LongTraj 训练 Olmo-3-7B 与 Olmo-3-32B，在 Instruct 与 Think 两种后训练方案下，均在工具调用、多步交互、长程记忆和代码基准上相较同等预算的基线取得一致提升，同时通用能力得以保持。具体到 Olmo-3-7B，完整方案在 Instruct SFT 下使全部八项基准平均提升 4.7 分，在 Think SFT 下平均提升 9.9 分，五项通用能力基准的均值也分别提升 0.4 分和 3.3 分。作者将这种以语料为先的轨迹构建方式定位为环境优先合成方法在训练长程智能体方面的实用补充。

---

## 37. Android Automotive for Software-Defined Vehicles: An Assessment of Capabilities, Limitations, and Future Directions

**arXiv ID:** 2612.29463 | [PDF](https://arxiv.org/pdf/2612.29463v1)

**作者:** Johannes Stümpfle `[一作]` (University of Stuttgart), Michael Weyrich `[通讯]` (University of Stuttgart)

**通讯引用:** 8199 | [OpenAlex ID](https://openalex.org/A5072168528)

**关键词:** `Software Engineering` `Autonomous Driving` `Safty and Privacy` `Review/Survey Paper`

随着汽车行业向软件定义汽车（SDV）转型，Android车载操作系统（AAOS）凭借其开发者生态系统、空中下载（OTA）能力以及将软件与硬件解耦的硬件抽象层，获得了整车制造商的广泛采用，然而学术界针对AAOS在SDV转型中所发挥作用的研究仍然匮乏。本文通过代码分析、架构评审以及在智能座舱平台上的实际开发实现，对AAOS进行了技术评估，以填补这一研究空白。作者考察了AAOS超越信息娱乐系统、向汽车架构中更核心角色延伸的潜力，识别出其在软件灵活性、可扩展性和云端集成方面的优势，同时也指出了实时性能受限、对谷歌生态系统的依赖以及安全关键功能能力不足等局限性。本文的主要贡献包括：围绕硬件抽象层实现展开的系统性架构评审、对更广泛汽车应用场景下技术局限性的识别、通过案例研究记录的实现挑战，以及针对所识别局限性提出的扩展架构组件方案。本研究旨在为AAOS在向完全软件定义汽车演进过程中所扮演角色的学术讨论与产业实践提供参考。

---

## 38. A Randomized Subexponential Algorithm for TSP with Arbitrary Real Weights

**arXiv ID:** 2612.29550 | [PDF](https://arxiv.org/pdf/2612.29550v1)

**作者:** Tony Y. Wu `[一作]`, Nathaniel Itty `[通讯]`

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

基于近期否定指数时间假设（ETH）所采用的计数算法，本工作给出一个随机化算法，能够在 2^{O(n log log n / (log n)^{1/8})} 的次指数时间内求解具有任意实数边权的非对称旅行商问题。该算法每次读取每条边权的一个比特位，并维护称为"池"（pool）的紧凑数据结构，每个池可以表示指数多条回路；这样一小组池就足以覆盖所有仍有可能成为最优解的回路。每处理完一个比特位后，通过短的随机游走重建这些池。该算法能够精确判定可行性，并以至少 2/3 的概率找到最优回路。与此同时，Jabal Ameli、Mohrin、Nederlof 和 Wang 独立地得到了 TSP 的一个次指数时间算法，其核心思想类似，但运行时间为 2^{O(n log log n / (log n)^{1/36})}，且重建列表的方式不同，未使用随机游走。

---

## 39. HumAInFlow: A No-Code Tool for Socio-Technical Process Simulation and Fairness Analysis

**arXiv ID:** 2612.29467 | [PDF](https://arxiv.org/pdf/2612.29467v1)

**作者:** Giovanna Broccia `[一作]` (National Research Council), Alessio Ferrari `[通讯]` (Trinity College Dublin)

**通讯引用:** 5808 | [OpenAlex ID](https://openalex.org/A5040962321)

**关键词:** `Computers and Society` `Safty and Privacy`

本文提出了 HumAInFlow，一个面向建模、执行、仿真与分析社会技术流程的无代码平台，并为面向公平性的实验提供专门支持。其背后的研究问题关注社会技术流程中的公平性如何取决于人的、组织的和技术组件在各项活动和决策之间的交互，以及不公平效应如何在流程中产生并传播。该平台的关键机制允许分析人员在选定的流程步骤中注入偏差并施加缓解干预措施，然后将基线执行结果与带偏差或经缓解的变体进行比较，以考察中间结果、路由决策和最终结果的变化。这些比较旨在支持研究局部偏差如何影响更广泛的流程，以及候选缓解措施是否能够减轻其下游后果。作者通过一段公开可用的视频对该工具进行了演示。

---

## 40. Beyond One-Hot Encoding: Native Potts Discrete Simulated Bifurcation Breaks G-set Max-k-Cut Records

**arXiv ID:** 2612.29464 | [PDF](https://arxiv.org/pdf/2612.29464v1)

**作者:** Jiapei Zhuang `[一作]` (Quantum Science Center of Guangdong-Hong Kong-Macao Greater Bay Area), Yaocheng Chen `[通讯]` (University of São Paulo)

**关键词:** `Emerging Technologies` `Optimization` `Computational Efficiency` `Ordinary Differential Equation` `Graph` `Benchmark`

近期一项在 G-set Max-k-Cut 实例上的基准比较研究发现，one-hot 伊辛机（Ising machine）的表现优于所测试的全部五种 Potts 机动力学，由此引出一个问题：是否存在另一种原生 Potts 构造方式，能够在相同实例上超越该参考结果。作者提出了 Potts 离散模拟分岔（Potts discrete simulated bifurcation, PdSB），它采用正则单纯形（regular-simplex）状态空间、离散局域场以及不含 one-hot 惩罚的非弹性壁（inelastic wall），其顶点相互作用精确表示标准 Potts 目标函数；作者进一步从理论上证明，在局域场冻结且具有唯一最优响应颜色的条件下，当恢复系数为足够小的正常数时，局域势的约束极小值点恰好等于相应的单纯形顶点。在 G1–G5 实例上、步数为 10^5 的条件下，PdSB 在 K=3 和 K=4 时取得的平均参考间隙分别为 0.035% 和 0.032%，而已发表的 one-hot 参考方法为 0.098% 和 0.180%，即间隙分别约小 2.8 倍和 5.5 倍。一种融合式 GPU 实现在达到 0.1% 间隙时，在 K=3 和 K=4 下分别比经过调优的 136 线程 CPU Potts 退火器快 6.8 倍和 4.8 倍，并在固定 10^5 步（或扫描）预算下于 K=8 时仍快 2.7 倍。专门的 PdSB 搜索还在 G-set 上超越了七项已发表的对比结果，其中包括在 G81 Max-3-Cut 上超出 106，且解的证书已公开存档；这些结果共同表明，原生 Potts 机能够在该基准上超越 one-hot 参考方法。

---

## 41. VeriOps: Evidence-First Evaluation of Cloud Operations Agents via Immutable Contracts and Fenced Distributed Control

**arXiv ID:** 2612.29465 | [PDF](https://arxiv.org/pdf/2612.29465v1)

**作者:** Yang Xiang `[一作]` `[通讯]`, Yang Xiang

**关键词:** `Distributed, Parallel, and Cluster Computing` `Safty and Privacy` `Computational Efficiency` `Anomaly Detection` `Optimization` `Agentic AI` `Large Language Model` `Text` `Sequential` `Graph` `Benchmark`

本文在包含159个云运维案例的生产工作负载（205条OpenTelemetry链路、8,534个span以及954次逐代评估）上，对十个开源与商业智能体评估平台进行了审计，并发现若干缺陷：原始OTLP摄取将76个span中的37个（48.7%）判为UNKNOWN，并报告207,045个链路token（为71,570个单层提供商token的2.89倍）；配备工具的链路评审器在75次试验中有72次在零工具调用的情况下给出结论；ClickHouse的rankCorr丢弃并列校正，报告0.7448，而经并列调整的Spearman rho仅为0.1550（高估4.8倍）；事后网关预算检查允许六个并发请求达到0.021美元，而限额仅为0.001美元（超支21倍）。为解决这些问题，作者提出了VeriOps——一个部署在八项云存储与消息服务（412个测试用例）上的评估系统，引入了三种机制：内容寻址的血缘契约与双通道OpenTelemetry投影器（ep-v6），将工具回执与输出进行关联，并在200 KiB条目上限内切分证据；混合式20/80验证器，结合线性时间的re2-wasm规则、工作区产物检查、五个语义评审器，以及带多轮安全棘轮的QuickJS聚合器；以及围绕外部RPC的短数据库事务与双快照付费操作围栏。在159个案例的FSx基准测试上，对照盲评双专家标注，VeriOps将发布准确率从84.3%（kappa = 0.20）提升至96.2%（kappa = 0.81），将采集时间从24.6分钟缩短至11.8秒，并在312次运行中恢复了全部14次超时的付费提交，且零重复扣费。

---

## 42. Quantum-Inspired Contrastive Mixture-of-Experts for Continuous Control

**arXiv ID:** 2612.29460 | [PDF](https://arxiv.org/pdf/2612.29460v1)

**作者:** Xinghao Niu `[一作]` `[通讯]` (Lomonosov Moscow State University), Xinghao Niu (Lomonosov Moscow State University)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Robotic Intelligence` `Reinforcement Learning` `Mixture of Experts` `Contrastive Learning` `Physics Related`

混合专家（Mixture-of-Experts）架构在扩展大语言模型的深度神经网络参数规模方面已被证明是有效的，但其门控机制在应用于非平稳环境下的连续控制任务时，常常出现专家坍塌和冗余表征的问题。受量子力学启发，本工作提出了量子启发的对比混合专家模型（Contrastive Mixture-of-Experts，CMoE），该模型引入了一种由可学习门控密度矩阵的特征值驱动的谱路由机制，并将专家划分为正功能组件与负功能组件。为调控专家训练并确保计算稳定性，本文设计了一个由三部分构成的学习目标：任务特定的预测损失、正负专家之间的正交性约束，以及一种由冯·诺依曼熵和量子相对熵推导出的新型对比谱熵。本文通过将CMoE集成到软演员-评论家（Soft Actor-Critic）算法中以替换策略网络和价值网络，在Gymnasium MuJoCo连续控制基准上进行了实证评估，大量实验表明，CMoE能够实现稳定的参数扩展，并在环境非平稳的情况下显著增强性能的鲁棒性。

---

## 43. Learning from Model Failures Distilled as Executable Visual Programs

**arXiv ID:** 2612.29583 | [PDF](https://arxiv.org/pdf/2612.29583v1)

**作者:** Pulkit Bansal `[一作]` (TCS Research), Shirish Karande `[通讯]` (TCS Research)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Diffusion model` `Supervised Fine-Tuning` `Prompt Engineering` `Image` `Text` `Multimodality`

文本到图像生成模型在某些输入上能够满足生成需求，却在紧密相关的输入上失败，这表明有用的能力可能已经存在，只是表达得不一致。基于偏好的对齐提供了一种强化期望生成、抑制不良生成的机制，但其有效性取决于"偏好—拒绝"对比的信息量。为此，作者提出了失败引导的偏好监督（Failure-Guided Preference Supervision，F-GPS）框架：该框架从目标文本到图像模型中观察到的失败案例出发，先将粗粒度的失败实例原子化为细粒度视觉因子，再将其聚合与筛选为可复用的原子视觉线索，并将这些线索操作化为参数化的失败程序；随后随机采样组合这些程序并施加到可编辑的偏好样本上，构造出带有针对性偏差的拒绝样本，从而获得信息量丰富的偏好对比。作者在图像组合与视觉文本渲染这两种生成失败形式与粒度各异的场景下，以及在多种文本到图像骨干网络与偏好优化目标上进行了研究，结果表明F-GPS能够提升下游对齐效果，相较监督微调在图像组合上最高提升6.6个百分点、在视觉文本渲染上最高提升10.4个百分点，说明目标模型中观察到的失败模式可以为基于偏好的文本到图像对齐提供有针对性的监督信号。

---

## 44. Glassbox for a Black Box: Probing Small LLMs' Internal Signals for Better Verification and Reasoning

**arXiv ID:** 2612.29452 | [PDF](https://arxiv.org/pdf/2612.29452v1)

**作者:** Mingyu Jin `[一作]` (University of California San Diego), Julian McAuley `[通讯]` (University of California San Diego)

**通讯引用:** 55705 | [OpenAlex ID](https://openalex.org/A5021827617)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

大型语言模型常常生成看似令人信服的推理过程，却最终得出错误答案，而对于GPT这类黑箱模型，可能揭示此类错误的内部状态是无法获取的。本文探讨一个规模较小的开源权重白箱模型能否通过阅读推理过程来检测出错误答案，并提出了Glassbox——一个验证器，它通过对冻结的开源权重阅读器模型的内部激活值施加线性探针（作用于注意力头或MLP神经元）来预测答案的正确性。在涵盖数学、法律和医学的五个基准测试中，作用于Qwen3.5-9B注意力头的探针在检测GPT错误答案方面取得了0.824的平均AUROC，优于同一模型以评判者身份进行提示的最强基线的0.789。作者进一步表明，单个神经元携带着强烈的错误信号：在Llama-3.1-8B-Instruct上，仅使用在AIME上筛选出的五个MLP神经元构建的探针，在无需重新训练的情况下即可在Omni-MATH上达到0.765的AUROC。最后，Glassbox被用于按估计的正确概率对DeepSeek-V4-Pro采样的答案进行加权，并在领先答案在加权票数上超出预设差距时停止采样，其效果与五解多数投票的73.8%准确率相当，而平均每个问题仅需两个解答。

---

## 45. Dependencies Discovered During Work: Evidence from Public Jira Histories and a Replay of Declared, Readiness-Aware Development Paths

**arXiv ID:** 2612.29455 | [PDF](https://arxiv.org/pdf/2612.29455v1)

**作者:** Azzeddine Ihsine `[一作]` (Inovionix), Sara Ihsine `[通讯]` (Inovionix)

**关键词:** `Software Engineering` `Anomaly Detection` `Optimization` `Graph` `Tabular` `Sequential` `Benchmark`

本文研究了在真实软件问题历史中，与依赖关系相关的阻塞源自何处，以及其中有多少可以通过一条显式声明的、具备就绪感知能力的开发路径加以避免。作者利用覆盖16个代码仓库、包含270万张工单的公开Jira数据集，以依赖工单的启动时间为基准对71,292条依赖链接进行定年，发现在13,056张依赖工单中，有3,734张在启动时其已记录的前置条件尚未完成，另有4,457张是在工作过程中才获得了一个未完成的前置条件，其中三分之二的案例在前置条件于工作开始时还不存在。提前启动的工单完成得更慢（风险比为0.80），遭遇阻塞的频率也更高（优势比为2.5），不过作者指出，若参照组使用较晚才获得的信息来定义，该优势比会被抬高至8.8，而若参照组中混入了未记录的依赖关系，则会完全掩盖这一效应。被"发现"的依赖关系使工单进入阻塞状态的风险提高2.2至3.1倍，并占已记录阻塞时长的78.5%，即便把在启动当天之内记录的链接视为已知依赖，结论依然成立。对150个项目依赖图进行带有历史时长和校准容量的重放模拟显示，就绪门控可消除25%的阻塞工作，若在工单到达时即声明那些前置条件已存在的依赖关系，该比例可提升至44%；再加入ODP式排序可消除45%（置信区间为37%–53%），并使平均前置时间降低5.5%，不过该置信区间包含零，且当工作量估计仅从更早的工单中学习时，这一收益便会消失。剩余的阻塞源于在前置条件于工作开始之后才被创建的情形，作者据此得出结论：显式的开发路径能够组织已声明的依赖关系，而早期识别与就绪检查带来了其中大部分收益。

---

## 46. AVMS-Bench: A Dataset and Benchmark for Dispatching Autonomous EV Fleets as Mobile Storage under Lossy Telemetry

**arXiv ID:** 2612.29570 | [PDF](https://arxiv.org/pdf/2612.29570v1)

**作者:** Taoyuan Yu `[一作]` (Institute of Science Tokyo), Tao Yu `[通讯]` (Institute of Science Tokyo)

**通讯引用:** 1426 | [OpenAlex ID](https://openalex.org/A5007381313)

**关键词:** `Databases` `Optimization` `Data-Centric Learning` `Robotic Intelligence` `Recurrent Neural Network` `Reinforcement Learning` `Graph` `Time Series` `Sequential` `Benchmark`

本文提出了 AVMS-Bench，一个用于解决配电中断期间自主电动汽车车队作为移动储能进行调度问题的数据集与基准。该任务需要耦合电网、道路网络与车队数据，同时反映现实中通信退化的情形。该基准构建于两个耦合系统之上——一个是基于 IEEE 33 节点馈线与苏福尔斯（Sioux Falls）道路网络的系统，另一个是基于 IEEE 69 节点馈线与马萨诸塞州东部（Eastern Massachusetts）道路网络的系统——并包含 301,800 个带有隐藏参数的中断场景、300,000 个训练回合中带有隐藏状态标签的轨迹记录、训练得到的基线检查点，以及逐场景的参考结果；其中修复时间服从对数正态分布，拟合自 171 万起 EAGLE-I 中断事件。基准定义了两项任务：任务 1 要求从有损且延迟的遥测数据中恢复隐藏的电网、道路与修复状态；任务 2 要求给出一种闭环调度策略，以最小化加权未供能量。参考结果表明：在系统 1 上，循环滤波器对节点状态和链路状态的恢复效果显著优于最近一次接收到的上报，但在系统 2 上对链路状态并未取得同等程度的提升；没有任何基线模型对剩余修复时间的预测优于简单地假设中断持续存在；且学习得到的滤波器大约需要四分之一的训练数据，其调度性能才能超过在陈旧遥测数据上运行的优化器。每个评估场景都存储其随机数流，以便在公共随机数下进行对比，并且提供洁净室式的重新生成流程，可逐位复现全部场景文件以及已发表的基线结果。

---

## 47. SNARKUNSAT: Verifiable UNSAT at Scale

**arXiv ID:** 2612.29563 | [PDF](https://arxiv.org/pdf/2612.29563v1)

**作者:** Ashwin Karthikeyan `[一作]` (University of Toronto), Anwar Hithnawi `[通讯]` (University of Toronto)

**通讯引用:** 2010 | [OpenAlex ID](https://openalex.org/A5039686586)

**关键词:** `Cryptography and Security` `Computational Efficiency` `Optimization` `Benchmark`

随着AI生成的代码进入生产环境以及安全关键软件复杂度的不断增长，形式化验证变得不可或缺，而许多验证任务可归约为布尔不可满足性（UNSAT）问题，其中求解器生成的见证（witness）允许对求解器判定结果进行独立验证。然而，这些见证在求解后一小时内可能增长到数十GB，且披露公式或见证本身都可能暴露敏感的专有细节。现有基于zk-SNARK的方法由于其见证表示方式带来高昂的计算与内存开销，并将信任负担转移到一个未经形式化验证的密码学证明系统实现上。作者提出了SnarkUnsat——一种面向UNSAT的SNARK，及其零知识版本zk-SnarkUnsat，其约束系统消除了先前工作中的两大开销来源：将每个子句填充至最大子句宽度，以及在见证中具体化中间推理步骤，从而使执行轨迹的规模仅与文字出现次数成正比，而非与填充和展开后的表示成正比。为了在有限内存内处理大型见证，执行轨迹被划分为多个分片，每个分片可在可配置的内存预算内完成证明，所得的分片证书可递归聚合为单个简洁论证，或由一个用Lean实现的验证器直接验证，从而提供从公式解析到确立UNSAT的端到端机器检查可靠性保证。在SAT竞赛2025的基准测试上，SnarkUnsat和递归聚合的zk-SnarkUnsat各自认证了全部148个由求解器生成的见证，而先前工作仅能认证19个。

---

## 48. ActionMeshV2: Self-Supervised 3D Shape Factorization for Long 4D Generation

**arXiv ID:** 2612.29558 | [PDF](https://arxiv.org/pdf/2612.29558v1)

**作者:** Remy Sabathier `[一作]` (Meta), Tom Monnier `[通讯]` (Meta)

**通讯引用:** 809 | [OpenAlex ID](https://openalex.org/A5075666099)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Representation Learning` `Diffusion model` `Gaussian Splatting` `Video` `Mesh` `Sequential` `Benchmark`

为三维资产制作动画应当改变其运动方式，而非改变其本身，然而近期前馈式的视频到4D方法要么在每一帧都重新生成三维潜变量——代价高昂且容易导致形状退化——要么只能生成针对网格顶点或三维高斯基元的特定运动。ActionMeshV2 在预训练三维生成器的通用 VecSet 潜变量基础上解决了这一问题，它将三维潜变量分解为一个描述资产形状的固定身份分量，以及一个由表面上稀疏的显式变形节点构成的紧凑姿态分量。一个学习得到的解耦器从潜变量中提取身份，而对应的耦合器将该身份与任意新姿态的节点相结合，从而恢复出动画后资产的潜变量，这将动画制作简化为通过运动扩散模型生成姿态序列，该模型以视频以及从参考资产中一次性提取的身份为条件。这一运动空间十分紧凑，每帧仅使用128个节点，而非数千个潜变量词元，并且与表示形式无关，因此单个运动扩散模型即可同时为网格和三维高斯制作动画；此外，由于身份从不被重新生成，即使在长序列上也不会发生漂移。在 ActionBench 上，ActionMeshV2 在两种表示形式上均优于已有工作，端到端速度比 ActionMesh 快11倍，并在长序列上将其提升最多23%。

---

## 49. STAGE-WAM: Hierarchical Generative Replay for Continual Robot Learning with World Action Models

**arXiv ID:** 2612.29539 | [PDF](https://arxiv.org/pdf/2612.29539v1)

**作者:** Youssef Ghallab `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Ivan Laptev `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**通讯引用:** 49918 | [OpenAlex ID](https://openalex.org/A5087781064)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Vision-Language-Action Model` `World Model` `Image` `Text` `Multimodality` `Sequential`

视觉-语言-动作模型能够执行多样化的操作任务，但在学习新行为时往往会遗忘先前习得的技能；世界-动作模型虽可通过生成观测与动作来重演技能以缓解这一问题，但在完整回合式推演过程中预测误差会不断累积，从而降低重放质量并在任务学习中引入误差。为解决这一问题，作者提出了STAGE-WAM，一种利用策略训练与世界模型训练的局部结构的分层生成式重放方法：给定任务指令和阶段描述，模型合成一个由多视角图像与机器人本体感知状态构成的锚点，再由该模型的一个冻结副本从锚点出发生成短时推演，使重放可以从任务的任意阶段开始，而无需生成此前的轨迹。系统仅从先前任务中保留任务指令与阶段描述，更新后的模型在这些推演与新示教数据上共同训练，并优先选择其动作预测与冻结模型分歧最大的阶段。在全部四个LIBERO测试集上，在相同训练预算下，STAGE-WAM相比完整回合式重放显著减少了遗忘，同时在新任务上取得了相当的成功率，并且在先前已学任务上的成功率有明显提升——在LIBERO-Long上从8.9%提升至70.4%，在LIBERO-Object上从71.8%提升至93.6%。使用Franka机械臂进行的实验证实，这些结果可迁移至真实世界任务。

---

## 50. Differential Conformance Testing for Semantic Layer Resolution Across Data Catalogs (lookml-conformance)

**arXiv ID:** 2612.29548 | [PDF](https://arxiv.org/pdf/2612.29548v1)

**作者:** Joseph Axisa `[一作]` `[通讯]` (Google LLC), Joseph Axisa (Google LLC)

**关键词:** `Software Engineering` `Data-Centric Learning` `Text` `Benchmark`

OpenMetadata、DataHub 和 Dagster 等元数据目录与编排工具会离线解析 Looker 的 LookML 代码仓库，以构建从数据仓库到仪表板的血缘关系；然而，尽管这三个 Python 工具共用同一个单文件解析器，它们却各自独立地重新实现了针对模型作用域 include、+view 细化、extends、manifest 常量以及 SQL_TABLE_NAME 视图引用的跨文件解析逻辑，而当这种解析出错时，摄取过程通常仍会成功，只是记录下了错误的表和列。作者对来自不同组织的 22 个公开 LookML 代码库（因其使用了跨文件构造而被选入）进行了测试，结果显示 OpenMetadata 在全部 22 个案例中都与参考解析器存在分歧（其中 13 个案例仅在 extends: 上不同，这是它按设计将其建模为血缘边所致）；DataHub 在 9 到 13 个案例中错误处理或丢失了视图，具体数量取决于某个配置开关；Dagster 则在 9 个涉及仪表板文件、模板化或多段表名以及重复键的案例中完全中止。为了系统地确定这些解析规则，作者推出了 lookml-conformance——一个采用 Apache-2.0 许可的 Python 测试套件，包含 41 个最小化的多文件测试用例，分为八个类别，每个用例都引用了 Looker 官方文档（共 81 条引文，每周复核一次），而文档未明确的 11 个用例则对照 Looker 26.24.0 进行了确认；各适配器直接调用每个工具自身的入口点，不做任何补漏。在四个已发布的工具中，适用用例的通过率介于 19% 到 78% 之间。基于该套件的五项上游修复已被合并并发布，另有若干拉取请求正在审核中，且仍存在更多缺口。这些测试夹具均为纯文本文件，任何项目都可将其纳入自己的 CI 流水线。

---

## 51. When Signs Give the Orders: A Security Analysis of Tool Hijacking by Indirect Prompt Injection in Agentic Autonomous Driving

**arXiv ID:** 2612.29683 | [PDF](https://arxiv.org/pdf/2612.29683v1)

**作者:** Fozle Rabbi Shafi `[一作]` (Queen's University), Mohammad Zulkernine `[通讯]` (Queen's University)

**通讯引用:** 7217 | [OpenAlex ID](https://openalex.org/A5005563986)

**关键词:** `Cryptography and Security` `Autonomous Driving` `Adversarial Attack` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Prompt Engineering` `Text` `Multimodality` `Benchmark`

从大语言模型和视觉语言模型的独立使用转向智能体化部署——即模型调用工具并对外部信息采取行动——带来了新的攻击面，尤其在自动驾驶领域，诸如路侧显示屏文字等不可信的环境信息可能操纵驾驶智能体调用安全关键工具。本工作研究了自动驾驶中通过间接提示注入实现的工具劫持问题，即对抗性环境信息诱导产生缺乏上下文合理性的驾驶行为。为便于该研究，作者提出了DriveInject基准，包含5,988个案例，涵盖7种驾驶动作，其中对抗性消息与真实消息配对，以共同评估安全性与运行效用。基于该基准，作者在文本设置下评估了八种语言模型，并对部分模型进一步在视觉和闭环设置下进行评估。结果显示，所有八个模型均易受工具劫持攻击：在完整基准上评估的五个模型的文本攻击成功率为12.8%至33.9%；在CARLA闭环实验中，49%至55%发生工具劫持的回合导致了目标驾驶动作。作者提出的两种缓解技术——基于推理的缓解方法和基于适配器的微调方法——能够提升文本场景下的安全性，但闭环驾驶中持续存在的脆弱性表明，需要在智能体级缓解措施之外建立系统级的安全防护机制。

---

## 52. Newer Models, Same Mistakes: Measuring Package Hallucination Across Successive Language Model Releases

**arXiv ID:** 2612.29676 | [PDF](https://arxiv.org/pdf/2612.29676v1)

**作者:** Ruining Yang `[一作]` (Stony Brook University), Nick Nikiforakis `[通讯]` (Stony Brook University)

**通讯引用:** 6301 | [OpenAlex ID](https://openalex.org/A5014031812)

**关键词:** `Software Engineering` `Safty and Privacy` `AI Code Assistant` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文研究了大语言模型的连续版本发布是否会产生更少的包名幻觉——这一问题会在攻击者将此类名称注册到 PyPI 等公共仓库以劫持 LLM 生成代码时带来供应链攻击风险。作者首先对九项相关研究进行了系统性综述，发现这些研究在提示词和测量方法上的差异使其结果无法合并比较，并在对同一模型族内部幻觉率进行比较时得出相互矛盾的结论。为解决这一不一致性，作者使用完全相同的提示词，对涵盖六个商业模型族和开放权重模型族的 25 个模型版本进行了受控评估，结果发现新版本并未持续降低包幻觉率：在某一模型族中，单次升级实际上使所有提示词集下的幻觉率上升，而随后的升级则使所有提示词集下的幻觉率下降，这表明该问题是非单调的，使用最新模型并不能消除风险。此外，作者识别出 241 个幻觉包名，它们仅在产生这些名称的模型发布之后才被注册到 PyPI 上，证实该供应链攻击向量确实可被主动利用。研究结果强调，开发者在安装前应仔细核验每个包名，模型提供方也应在部署前对每个新版本进行包幻觉测试。

---

## 53. MARCO: Multi-Agent Research-and-Coding for Algorithm Optimization using External Knowledge

**arXiv ID:** 2612.29655 | [PDF](https://arxiv.org/pdf/2612.29655v1)

**作者:** Sandeep Nishad `[一作]` (IBM Research), Andrea Giovannini `[通讯]` (IBM Research)

**关键词:** `Multiagent Systems` `Compression` `Optimization` `AI Code Assistant` `Large Language Model` `Agentic AI` `Text`

本文提出了 MARCO——一种用于算法优化的多智能体方法，它显式地将研究阶段（利用网络搜索与文档阅读工具进行文献调研并设计候选方案）与编码阶段（编写实现、进行基准测试与分析）分离开来。与 AlphaEvolve 及其开源同类系统 OpenEvolve、SimpleTES、SkyDiscover AdaEvolve 和 EvoX 等将单个语言模型直接与程序变异器耦合的进化式代码搜索系统不同，该系统采用了四个彼此独立的智能体（研究者、编码者、评估者与评审者）。作者在 LZ4 无损压缩的 GPU 优化上实现了 MARCO，以上游开源的 CPU 参考实现为起点，并以闭源的 nvCOMP-LZ4 编解码器作为基线。据报告，在由 Claude Opus-4.8 通过 Claude Code 驱动的情况下，该系统生成了两个 GPU 内核，在 42 个数据集上的几何均值表现达到 nvCOMP 压缩性能的 2 倍、解压性能的 2.06–5.36 倍。

---

## 54. Scaling Relationships and Family Resemblance Effects in LLMs Across Self-Knowledge and Self-Regarding Disposition Metrics

**arXiv ID:** 2612.29685 | [PDF](https://arxiv.org/pdf/2612.29685v1)

**作者:** Elijah N. Boardman `[一作]` (University of Minnesota), Elijah N. Boardman `[通讯]` (University of Minnesota)

**通讯引用:** 55 | [OpenAlex ID](https://openalex.org/A5099988627)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

本研究通过统一实验协议，在涵盖20个模型家族、参数量（非嵌入参数）从26亿到4020亿不等的60个模型上，检验了多种已发表的自我识别与自我态度倾向指标，以考察哪些大语言模型的自我建模构念主要随模型规模变化、哪些主要随模型家族变化。许多自我相关指标——包括自述的目标守护、语言化的评估意识、人格一致性、自我预测以及成对文本自我识别——随模型规模增大而提升，但自我识别这一结果在控制文本质量后消失。在MMLU-Pro等多项选择题基准上，自我相关指标的规模效应与通用能力在很大程度上难以分离，使得二者难以区分。对于某些指标，模型家族效应（规格设定、架构、训练方式等）所解释的变异大于规模效应，尤其是双角色自我保存倾向，以及在目标变更呈中性或更符合HHH（有用、诚实、无害）取向时的自述目标守护表现：例如，尽管对中性目标变更的自述抵抗率每增加10倍参数量约提升10个百分点，但某些模型家族拒绝此类变更的频率始终高于其他家族；在使模型更贴近助手人格的目标变更上，家族因素可解释92%的变异。规模更大、能力更强的模型似乎更能采纳助手人格，并更少拒绝不符合HHH取向的变更，而家族特征在驱动一般性目标守护和自我保存方面似乎更为重要，且以家族为主导的指标往往对应于研究所假设的工具性收敛行为。作者还指出，在固定参数规模下进行后训练，可使以家族为主导的指标产生相当于参数量增加数倍的变化幅度，这表明在相对较小的模型规模上研究自我建模的某些方面具有可行性。

---

## 55. SuperFloat: A Parameter-Aware Numeric Format for Efficient Deep Learning Inference

**arXiv ID:** 2612.29673 | [PDF](https://arxiv.org/pdf/2612.29673v1)

**作者:** Alosh Denny `[一作]` (SuperFloat Private Limited), Karthik Prakash `[通讯]` (SuperFloat Private Limited)

**关键词:** `Hardware Architecture` `Classification` `Object Detection` `Computational Efficiency` `Compression` `Convolutional Neural Network` `Transformer` `Image` `Video`

深度神经网络通常采用浮点表示进行训练和存储，而浮点表示所提供的动态范围远超大多数模型参数实际所需的范围，因为权重高度集中于零附近的一个狭窄有界区间内。为利用这一结构特性，作者提出了 SuperFloat（SF）——一种参数感知的数值格式，其中每个成员 SFx 由一个符号位与 x−1 位有效数位组成，不含指数字段；并配合一种尺度吸收技术，将某层的量化尺度折叠进为其提供输入的归一化层中，从而使到达计算阵列的数值恰为网格上的一个精确格点，无需运行时尺度乘法——这与 AWQ、GPTQ 和 SmoothQuant 等需要校准的格式不同。在尺度吸收机制下，作者在多种架构、硬件和词元预算范围内识别并复现了一种精度反转现象，即较粗的 SF 成员反而优于较细的成员。他们还表明，此前报道过的深度网络中大种子离散不稳定性问题，在相同深度和精度下进行受控的三种子重跑后并不能复现；此外，他们通过尺度吸收单独识别并修复了一种不同的失效模式，即宽层在初始化时被完全量化为死值。在卷积、检测和 Transformer 架构上的评估表明，SuperFloat 对分类任务的精度影响可忽略不计，对密集定位任务的影响较小且可被刻画，而在一种视频 Transformer 上则出现反转——其精度超过了全精度。该格式进一步在加固的 ASIC 数据通路中得以实现，并通过布局布线后的签核结果量化了无指数设计在硅片上带来的面积、时序和功耗节省。

---

## 56. Latent Diffusion for Large-Scale 3D Neuro-Oncologic MRI Synthesis

**arXiv ID:** 2612.29647 | [PDF](https://arxiv.org/pdf/2612.29647v1)

**作者:** Austin A. Barr `[一作]` (University of Calgary), Garnette R. Sutherland `[通讯]` (University of Calgary)

**通讯引用:** 14007 | [OpenAlex ID](https://openalex.org/A5063516601)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Safty and Privacy` `Data-Centric Learning` `Diffusion model` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Benchmark`

为了解决神经影像研究中长期存在的高质量、大规模脑部MRI数据获取受限这一难题，本工作基于公开的脑转移瘤和胶质瘤队列，构建了两个合成的三维T1加权对比增强脑部MRI数据集。研究首先对源图像进行了质量筛查，在患者层面对数据进行划分，并将图像标准化为192×192×192体素、1毫米各向同性间距，随后针对每个数据集分别训练了独立的潜在扩散模型管线，采用完整的1000步去噪扩散概率模型采样过程，为每个队列生成了10000个合成三维体积图像。隐私筛查环节包括精确身份检测以及真实图像与合成图像的成对比较，结果未发现任何精确或近乎精确地复制个别训练图像的证据。作者强调了合成数据生成在扩充现有神经肿瘤影像数据方面的潜力，并公开提供这些资源，以供机器学习模型开发与基准评测之用。

---

## 57. DyaGes: A Unified Model for Simultaneous Dyadic Gesture Generation

**arXiv ID:** 2612.29636 | [PDF](https://arxiv.org/pdf/2612.29636v1)

**作者:** Lanmiao Liu `[一作]`, Zerrin Yumak `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Transformer` `Auto Encoder` `Audio` `Multimodality` `Sequential`

本文研究了双人手势生成这一难题，该任务要求在保留个体动作特征与会话协调性的同时，联合合成两位对话者的动作。作者指出，现有的语音驱动手势合成方法虽已能生成逼真的单人动作，但许多双人方法仅预测其中一方的动作，而非同时生成两条动作流。为克服这一局限，他们提出了DyaGes——一个统一的两阶段框架，能够从会话音频及各自的风格动作参考中为双方对话者联合生成协调一致的手势。在第一阶段，两个残差向量量化变分自编码器（RVQ-VAE）被独立训练，以分别学习每位对话者手-体整体动作的表示。在第二阶段，一个共享的双人Transformer在各自的潜空间中联合预测两条动作流，采用交互感知融合模块，通过连续的交叉注意力操作整合互补的对话者顺序声学上下文，以建模不断演化的会话依赖关系；同时采用深度方向的自回归RVQ生成机制，对残差量化层级间的依赖关系进行建模，从而逐步细化细粒度的手-体动作表示，并在每个层级内并行预测时间位置。可微分的码本期望构建出连续的动作潜变量，再经由各自冻结的解码器解码为两位对话者的动作流。大量实验和用户研究结果表明，DyaGes在Seamless Interaction数据集上优于当前最先进的方法。

---

## 58. GMAtari: An Atari Benchmark With Standardized Interface and Evaluation

**arXiv ID:** 2612.29626 | [PDF](https://arxiv.org/pdf/2612.29626v1)

**作者:** Shibhansh Dohare `[一作]` (Keen Technologies), John Carmack `[通讯]` (Keen Technologies)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Image` `Benchmark`

街机学习环境（Arcade Learning Environment，ALE）是强化学习研究中被广泛使用的基准平台，但由于环境配置、训练协议和统计分析方式存在差异，已发表的结果往往难以相互比较。为解决这一问题，本文提出了 GMAtari 基准，它反转了传统的"智能体—环境"关系，提供了一个标准化接口：由基准测试框架调用智能体并驱动环境交互，从而在各种智能体实现之间确保一致的交互、日志记录和评分。该测试框架以单个文件实现，依赖极少，性能以学习过程中每分钟的平均奖励来衡量，无需单独设置测试阶段，并在 32 款 Atari 游戏上采用几何均值进行汇总——该指标对比例性提升赋予同等权重，从而无需人工归一化。作者在 40 万帧和 200 万帧两个节点上比较了六种开源强化学习智能体，并进一步证明，通常只需每个游戏进行四次独立运行即可获得统计上可靠的置信区间。

---

## 59. Selecting Weight Decay Parameters in a Single Pass

**arXiv ID:** 2612.29615 | [PDF](https://arxiv.org/pdf/2612.29615v1)

**作者:** Camille Castera `[一作]` (University of Bordeaux), Jean-François Aujol `[通讯]` (University of Bordeaux)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Hyperparameter Search`

本文提出了一种在单次梯度下降过程中选择 Tikhonov 正则化（权重衰减）参数的算法，从而避免了在多个候选取值上反复求解正则化问题的需要。该方法借鉴 Morozov 偏差原则，对损失函数的次优性设定一个阈值，并寻求满足该阈值的最大正则化参数，交替更新模型与正则化参数。作者证明了在最小二乘情形下该方法能以线性速度收敛到最优参数，并通过实验表明该方法可推广至一般的损失函数和小批量近似。在机器学习实验中，该方法能够以较高效率达到代价高昂的网格搜索权重衰减所取得的性能，并且无需调参即可加速 grokking（顿悟）现象的出现。

---

## 60. Healed, but on What? An Empirical Study of Self-Healing Web Locators Across Released Versions of Twenty-One Applications

**arXiv ID:** 2612.29633 | [PDF](https://arxiv.org/pdf/2612.29633v1)

**作者:** Suneet Malhotra `[一作]` `[通讯]` (Independent Researcher), Suneet Malhotra (Independent Researcher)

**关键词:** `Software Engineering` `Anomaly Detection` `Text` `Benchmark`

自愈式测试库的设计目标是在定位器不再匹配元素时，通过返回新页面上最相似的元素来保证 Web 测试继续运行，但这类工具通常只在人工构造的页面变异上进行评估，且只要测试步骤通过就记为一次成功修复。本研究考察的是：在项目实际发布的版本变更中，自愈工具究竟返回了什么，以及返回的元素是否仍承担与原元素相同的功能。作者提出了 ReleasePair 测试框架，它并行运行同一应用的两个已发布版本，采集测试人员在旧版本上会编写的定位器，找出在新版本上无法匹配任何元素的定位器，并对每一个运行自愈工具。在 21 个开源应用的 24 组版本对上，2,202 个定位器中有 412 个（19%）失效；以默认配置运行的 Healenium 在 407 处失效中为 401 处返回了元素，其中 169 处的功能与原元素不同；而按其作者代码运行的 Similo 返回了 401 个元素，其中 163 处功能不同。准确率因应用而异：在 Keycloak 中，多数失效源于测试钩子被重命名，约四分之三的修复是正确的；但在其他九个出现失效的应用中，Healenium 的 205 次修复里有 124 次功能不同，其中三处界面变更就占了 48 次此类错误修复。自愈工具的内部评分对正确与错误修复的区分能力有限（AUC 分别为 0.85 和 0.86），且所考察的任何阈值都无法在剔除错误修复的同时保留正确修复。作者据此认为，在该数据集上，一次"修复"最好被视为需要人工验证的建议，而非可靠的成功，并公开了其测试框架与数据。

---

## 61. Explicit codes correcting $t$ edits with redundancy coefficient $2t-1$

**arXiv ID:** 2612.29627 | [PDF](https://arxiv.org/pdf/2612.29627v1)

**作者:** Eyal En Gad `[一作]` `[通讯]` (Independent researcher), Eyal En Gad (Independent researcher)

**关键词:** `Information Theory` `Compression`

本工作给出了在任意固定大小为 q 的字母表上、长度为 n 的显式码，能够纠正至多 t 次的插入、删除和替换的任意组合（t ≥ 2 固定），其冗余度为 (2t−1)log_q n + O_{t,q}(log_q log_q n)，并且构造、编码与译码均可在确定性多项式时间内完成。在忽略隐藏常数的意义下，同样的冗余度与效率保证可推广到 t 次有界子串编辑，其中被删除和被插入的字符串长度均有界。在本工作之前，冗余度首项系数为 2t−1 的码仅被非构造性地证明存在，改进了 Levenshtein 于 1965 年给出的 2t 界，但没有任何高效的构造、编码器或译码器；此前对于 t ≥ 2 次编辑的显式码，其系数至少为 2t，其中系数 2t 在三篇近期预印本中对一般的 t 达到。该构造遵循存在性证明的思路：通过对词的字串计数进行线性哈希来标记词，并附加一种颜色以区分哈希值相同的易混淆词；但此处的哈希是确定性选取的，并通过一个多项式时间检验来拒绝那些等哈希冲突涉及过多重叠编辑的词，同时为通过检验的词计算颜色。编码器以可逆方式缩短任何未通过检验的词——主要是利用导致失败的重叠编辑——并反复进行，直到得到一个通过检验的词。主要定理（包括所有多项式时间界）已在 Lean 4 证明助手中得到形式化验证。

---

## 62. SCHEMA: Hierarchical Reinforcement Learning for Scheduling Under Communication Contention

**arXiv ID:** 2612.29590 | [PDF](https://arxiv.org/pdf/2612.29590v1)

**作者:** Asiye Baghbani `[一作]` (Huawei Technologies Canada), Louis-Philippe Hamelin `[通讯]` (Huawei Technologies Canada)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Graph Neural Network` `Reinforcement Learning` `Graph`

本文研究了在少量机器上调度大规模依赖任务图的问题，当任务数量远超机器数量、且通信而非计算主导总完成时间（makespan）时，这一挑战尤为突出。现有调度器通常假设通信开销固定且已知，但在存在资源竞争的情况下——即数据传输争用共享资源——通信开销取决于调度器自身的先前放置决策，这使得在静态假设下训练的价值函数对makespan的预测出现偏差，且误差随竞争加剧而增大。SCHEMA是一个强化学习框架，将调度建模为两层级的马尔可夫决策过程（先选择任务，再为其分配机器），并采用指针网络对当前前沿任务集合进行注意力编码，从而在任务数超过一万六千的图上保持推断的可处理性。通信被建模为一个由容量受限层级构成的环境，其占用率随任务放置而增长，框架会预测每次数据传输在当前负载下将使用哪一层级，并将该信息连同图的结构特征一并提供给策略网络。该框架使用PPO进行训练，并在四种规模从90到16,208个任务的工作负载上，与九种经典及学习型基线方法进行了对比评估：在小规模图上，SCHEMA与最强的调度器表现相当，而其相对最强基线的优势随图规模增大而扩大，在最大工作负载上达到18%；消融实验表明，拥塞感知环境、层级估计特征和分层策略各自独立带来收益，移除其中任一组件都会使最大规模调度时间延长50%以上。

---

## 63. Rethinking Item Response Theory for LLM Evaluation with Item-Marginalized Maximum Likelihood

**arXiv ID:** 2612.29610 | [PDF](https://arxiv.org/pdf/2612.29610v1)

**作者:** Longwei Cong `[一作]` (DIPF | Leibniz Institute for Research and Information in Education), Ulf Kroehne `[通讯]` (DIPF | Leibniz Institute for Research and Information in Education)

**通讯引用:** 1674 | [OpenAlex ID](https://openalex.org/A5011679572)

**关键词:** `Computation and Language` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

项目反应理论（IRT）正日益被用于语言模型排序、基准分析和降低评测成本，但传统IRT估计方法是为"受试者众多、题目相对较少"的反应矩阵几何结构而设计的，而现代大语言模型评测通常处于相反的情形：以少量模型在数百乃至数千道基准题目上进行比较。针对这一不匹配，作者提出了项目边缘化（item-marginalized）IRT估计方法，将被评测模型的能力视为固定的推断目标，而将基准题目视为随机效应。通过依据六个基准校准的模拟实验，他们发现了一种系统性的、依赖于几何结构的交叉现象：当模型数量充足时，传统的受试者边缘化（person-marginalized）IRT表现更优；而随着反应矩阵在题目维度上变得丰富，项目边缘化的优势日益明显。在仅有12个模型的情况下，项目边缘化使六个基准上的平均Kendall排序损失相对于受试者边缘化降低了56%，并且这一优势可转化为高效的LLM评测能力：项目边缘化的题目选择仅使用12–40个校准模型即可将留出集排序损失降低18%，从而只需几十个完成完整评测的模型即可实现基于IRT的基准蒸馏，而无需庞大的历史反应矩阵。在真实的稀疏反应矩阵上，项目边缘化始终较传统IRT更好地恢复排序，机制与稳健性实验表明，这些收益源于题目特征在总体层面泛化性的提升，且该交叉现象在不同的IRT模型和强烈非高斯的潜在总体中依然成立。作者据此得出结论：边缘化的方向应当反映评测的几何结构与泛化目标，从而使IRT更好地契合现代LLM评测。

---

## 64. ActivationSMC: Sequential Monte Carlo for Optimizing Activation Steering

**arXiv ID:** 2612.29686 | [PDF](https://arxiv.org/pdf/2612.29686v1)

**作者:** Yuhao Huang `[一作]` (University of Utah), Bao Wang `[通讯]` (University of Utah)

**通讯引用:** 2676 | [OpenAlex ID](https://openalex.org/A5019915753)

**关键词:** `Machine Learning` `Optimization` `Hyperparameter Search` `Transformer` `Large Language Model` `Diffusion model` `Text` `Image` `Benchmark`

激活引导（activation steering）通过在推理阶段修改预训练语言模型及其他模型的内部激活来实现行为调控，但其有效性取决于如何联合确定干预哪些层以及干预强度多大，从而构成一个在离散—连续混合空间上的困难优化问题：层的选择相互耦合、奖励函数常不可微，固定网格搜索或贪心解耦搜索难以有效应对。为此，作者提出 ActivationSMC——一个基于序贯蒙特卡洛（Sequential Monte Carlo）的无导数黑盒优化框架，它维护一个完整的引导配置种群，并通过重加权、重采样以及保持多样性随机变异将其推向高奖励区域，同时辅以多保真度调度策略：早期用小规模子集进行低成本探索，后期用较大规模子集进行精确精炼。该方法无需更新模型权重，并可为现有的各类激活引导算子（包括 COLD-Steer、AUSteer、CAA 和 Spherical Steering）进行配置。在 TruthfulQA、R-Bench、AMBER 以及基于 Stable Diffusion 的文本到图像生成任务上的评测表明，ActivationSMC 始终优于原生调优：它使性能崩溃的基线提升最高达 28.9%，在四种引导算子下将组合式文本到图像的生成对齐能力提升 20–30%，并在采用联合多层优化时显著扩大了相对于解耦启发式方法的优势，揭示了将层选择与引导强度独立处理的方法的局限性。

---

## 65. Continuous Select-and-Prune Incremental Learning for Encrypted Traffic Classification in Distributed SDN Networks

**arXiv ID:** 2612.29678 | [PDF](https://arxiv.org/pdf/2612.29678v1)

**作者:** Son Duong `[一作]` (Hanoi University of Science and Technology), Truong Tran `[通讯]` (Penn State Harrisburg, The Pennsylvania State University)

**关键词:** `Cryptography and Security` `Classification` `Computational Efficiency` `Sequential`

本文研究了分布式软件定义网络中加密流量分类所面临的挑战：新型加密协议（如HTTPS、GQUIC和TLS）的快速涌现，要求在包含已知与未知应用的数据集上频繁重训练深度学习模型，从而带来灾难性遗忘的风险。作者提出了CoSP，一种两阶段的增量学习范式，将流量样本选择策略与模型剪枝相结合，在适应未知应用的同时实现模型的持续演化。在软件定义网络环境下的加密流量数据集上开展的大量实验表明，CoSP优于其他增量学习方法，最终准确率提升1.07%，遗忘度降低0.94%。

---

## 66. Mixing in bipartite graphs

**arXiv ID:** 2612.29631 | [PDF](https://arxiv.org/pdf/2612.29631v1)

**作者:** Manoj Belavadi `[一作]` `[通讯]` (Indian Statistical Institute), Manoj Belavadi (Indian Statistical Institute)

**关键词:** `Discrete Mathematics` `Optimization` `Graph`

本简短笔记讨论了判定二部图的k-着色重构图是否连通的计算复杂度问题。图G的k-着色重构图以G的k-着色为顶点，当且仅当两个k-着色恰好在某一个顶点上颜色不同时，在它们之间连一条边。作者此前的工作（Lecture Notes in Computer Science, 2007）已证明，对于二部图G，当k=3时判定R_k(G)是否连通是co-NP完全的，并将k≥4的情形留作开放问题。本笔记通过证明当k≥4时该判定问题仍为co-NP-hard，从而解决了这一开放问题。

---

## 67. Classifying Protein Crystallization Trial Images Using Subordinate Color Channel

**arXiv ID:** 2612.29690 | [PDF](https://arxiv.org/pdf/2612.29690v1)

**作者:** Truong X. Tran `[一作]` (University of Alabama in Huntsville), Marc L. Pusey `[通讯]` (iXpressGenes, Inc.)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Optimization` `Image` `Biomedical Data`

本文研究了微量荧光标记（trace fluorescent labeling）所采集的蛋白质结晶试验图像的精确分割与分类问题。在该成像方式下，荧光染料在主波长附近重新发射激发光，使得所获图像中某一主颜色通道内晶体区域的强度高于非晶体区域。一个关键难点在于图像中可能出现明亮的非晶体区域，从而导致分类不准确、鲁棒性差。为克服这一困难，作者提出在主颜色通道之外同时利用次级颜色通道，从两个通道中提取合适的特征以构建高精度分类器；同时还给出了一个可联合优化图像分割与分类的框架。实验表明，该方法取得了约94%的准确率，且将晶体误判为非晶体的比例仅为0.6%。

---

## 68. Physics-Guided Neural Surrogates for Tree-Canopy Electromagnetic Responses in Sub-6 GHz Wireless Ray Tracing

**arXiv ID:** 2612.29656 | [PDF](https://arxiv.org/pdf/2612.29656v1)

**作者:** Saif Ur Rahman `[一作]` (University of Illinois Urbana-Champaign), Elahe Soltanaghai `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Machine Learning` `Computational Efficiency` `Representation Learning` `Data Synthesis` `Physics Related`

准确建模无线电波在植被中的传播对于无线覆盖预测和网络规划至关重要，然而传统的射线追踪方法通常依赖简化的植被表示，主要考虑衰减效应，而忽略了树冠内电磁相互作用所引起的方向性散射。尽管精细的电磁仿真能够捕捉这些相互作用，但对于大规模无线场景而言，其计算开销高到难以承受。为解决这一问题，作者提出了FoliaRT——一种可复用的神经树冠表示方法，用于在场景特定射线追踪中实现高效的、符合物理规律的植被建模。FoliaRT首先建立一个可处理的多重散射模型，以生成覆盖多种树冠结构和入射波条件下的电磁响应，进而训练一个以形态为条件的神经模型——即"学习树冠门户"（learned canopy portal），该模型无需详细的树叶重建即可预测透射、吸收和方向性散射。与场景特定的神经无线模型不同，FoliaRT可通过SionnaRT等传统射线追踪框架集成到不同的三维环境中。作者将FoliaRT与全波电磁仿真、留出测试的树冠状态以及真实无线测量结果进行了对比评估，结果表明其可在数毫秒内计算出一个树冠响应——比其电磁散射模型快达35000倍；并且在基于真实AERPAW无人机测量的端到端评估中，FoliaRT将接收功率预测的中值误差降低了53%，从传统ITU-R植被建模的4.2 dB降至2.0 dB。

---

## 69. ALDTwin - A Hybrid Physics-Based and Data-Driven Digital Twin of Atomic Layer Deposition Process for Semiconductor Innovation and Manufacturing

**arXiv ID:** 2612.29634 | [PDF](https://arxiv.org/pdf/2612.29634v1)

**作者:** Jainil Dharmil Shah `[一作]` (Purdue University), Zhihong Chen `[通讯]` (Purdue University)

**关键词:** `Computational Engineering, Finance, and Science` `Anomaly Detection` `Explainability and Interpretability` `Data-Centric Learning` `Recurrent Neural Network` `Large Language Model` `Agentic AI` `Auto Encoder` `Time Series` `Tabular` `Physics Related`

在共享洁净室环境中对原子层沉积（ALD）设备进行监测与维护极具挑战性，因为单台设备需要处理多种配方、用户、材料与工艺条件，而故障标签往往十分稀缺。为解决这一问题，作者提出了ALDTwin——一种融合物理模型与数据驱动方法的混合数字孪生系统，利用大语言模型（LLM）智能体协调弱标签的ALD监测流程。该系统能够区分由配方设计有意引发的腔室调节与漂移、污染、故障等非预期的设备状态变化。LLM智能体在调用仿真模型与异常检测模型之前，负责编排数据的准备与合格性判定；经校验的日志被转化为与工艺相关的特征，并由一个权威监测层评估设备状态、运行完整性与数据质量。系统将44项指标与自适应的配方特定基线进行比对，以抑制配方本身带来的预期变化并分离出设备偏差。合格的运行批次进入基于物理模型的尺度特征仿真以预测沉积结果，而不完整或异常的运行则跳过仿真但仍纳入纵向追踪，其中异常运行会被上报以供工程师检查。与此同时，两个LSTM自编码器分别检测多变量传感器轨迹中的突变偏差以及工艺指标中跨运行批次的缓慢漂移，基于指标的异常评分则输入卡尔曼预测层以推演设备近期的行为趋势。作者报告称，通过将概率性的LLM协调与确定性的合格性判定及基于物理模型的评估相分离，ALDTwin把安全保护机制、无监督学习、仿真与预测整合为一个可解释、可自我验证的可信监测框架。

---

## 70. RYA: Doubly Oblivious Distributed Data Analytics

**arXiv ID:** 2612.29679 | [PDF](https://arxiv.org/pdf/2612.29679v1)

**作者:** Xiaoqi Liu `[一作]`, Anrin Chakraborti `[通讯]`

**关键词:** `Cryptography and Security` `Computational Efficiency` `Tabular`

面向大规模数据库的分布式数据分析通常被外包给云服务，而当云服务商不可信时，任务一般在可信执行环境（TEE）中执行以保障机密性；然而，TEE 并不能消除侧信道泄露，敏感信息仍可能从可观测的网络通信、内存访问模式和时序行为中被推断出来。为解决这一问题，作者提出了 RYA——一个面向支持 TEE 平台的遗忘式（oblivious）分布式数据分析框架，其基础是新颖的双重遗忘（doubly oblivious）算法，能够在攻击者观测内存访问模式、网络通信和时序行为的情况下保护机密性。这些算法被描述为渐进最优、缓存友好，并支持线程级并行。RYA 与 Apache Spark 集成，并在标准 TEE 平台上进行了评估，可优雅地扩展至包含 10 亿条记录的数据集，且相比会通过内存访问模式和时序行为泄露信息的不安全基线仅产生 1.3–2.6 倍的开销。作者报告称，RYA 优于具有类似安全保障的最先进设计，计算时间更短、通信量更低，同时还为非结合型（non-associative）工作负载支持更丰富的功能。

---

## 71. SliceGaussian: A Two-Phase Gaussian Optimisation Framework for Slice-Based Volumetric Reconstruction in Electron Microscopy

**arXiv ID:** 2612.29604 | [PDF](https://arxiv.org/pdf/2612.29604v1)

**作者:** Armin Sheibanifard `[一作]` (Bournemouth University), Zongcai Ruan `[通讯]` (Southeast University)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Representation Learning` `Compression` `Gaussian Splatting` `Image` `Biomedical Data`

本工作研究了利用高斯表示从连续切片电子显微数据中进行体积重建这一难题，其中重建质量在很大程度上取决于基元（primitive）的放置方式与朝向。作者提出了 SliceGaussian，一个两阶段框架：首先依据多尺度体积频率内容和三维结构估计一个初始的各向异性高斯分布群体，随后利用方向性的尺度—波长违背关系来引导在每个高斯支撑域上的细分，接着在每个周期内以固定群体进行连续参数优化，并在周期间进行显式的重新估计。在三个 CREMI 体积数据上的评估表明，该方法使用 47 万至 67 万个高斯即可达到 39.05、37.29 和 39.64 dB 的 PSNR，在数量相同的情况下比最强的高斯基线高出 1.53 至 3.23 dB；成分分析显示，提升主要来源于结构引导的朝向估计和逐轴各向异性细分，而频率匹配则带来进一步且稳定的增益；每个体积的重建耗时为 145 至 147 秒。一个值得注意的局限是，在噪声较大的体积数据中，噪声可能被误判为精细结构，从而触发过度细分并降低对底层信号的保真度，因此作者将 SliceGaussian 定位为一种内容引导的高斯表示方法，而非通用的体积压缩器，并将噪声感知的群体估计列为未来研究的重要方向。

---

## 72. Uncertainty-Aware Sequential Monte Carlo for Hard-Constrained Diffusion

**arXiv ID:** 2612.29660 | [PDF](https://arxiv.org/pdf/2612.29660v1)

**作者:** Joel Keller `[一作]` (University of Utah), Bao Wang `[通讯]` (University of Utah)

**关键词:** `Artificial Intelligence` `Generation` `Optimization` `Data Synthesis` `Diffusion model` `Stochastic Differential Equation` `Image` `Text` `Physics Related`

本文研究了扩散模型采样过程中施加严格约束的难题，指出现有的基于投影的方法依赖于限制性假设，并可能扭曲受约束的分布，而粒子方法则由终端状态的点预测构造中间势函数，从而忽略了后验不确定性。作者进一步强调，许多实际约束是不可微的或黑箱的，这使得基于梯度的方法无法适用。为克服这些局限，他们提出了不确定性感知序贯蒙特卡洛方法（UA-SMC），这是一种无需投影的采样器，可直接逼近最终满足约束的概率并将其用作Feynman-Kac势函数，同时设计了实用的时变调度方案，以在不依赖状态梯度的情况下刻画终端不确定性的收缩过程。作者对这些势函数中的近似误差如何传播至中间目标进行了理论分析，并推导出了有限粒子数下的误差界。在实验方面，涵盖多孔材料设计、非线性动力学的稀有事件采样以及版权安全的文本生成图像等任务，UA-SMC在不可微和黑箱约束下始终能够实现较高的约束满足率与分布保真度。

---

## 73. Agent-based transport model of Switzerland: A fully automated pipeline based on eqasim and MATSim

**arXiv ID:** 2612.29648 | [PDF](https://arxiv.org/pdf/2612.29648v1)

**作者:** Abdelkader Dib `[一作]` (ETH Zurich), Milos Balac `[通讯]` (ETH Zurich)

**关键词:** `Multiagent Systems` `Optimization` `Data Synthesis` `Tabular`

本文提出了 eqasim 流程面向瑞士的一个全新开源适配版本，能够生成合成人口及相应的出行需求，实现与 MATSim 的集成，并通过后续的标定流程确保多准则的拟合优度。在早期实现的基础上，作者在流程的各个阶段引入了多项重大改进，包括纳入新的数据来源、增强的建模方法、更高的精度、预测能力以及自动化标定。所开发的方法计划与各州主管部门、公共交通运营商和城市合作，应用于构建瑞士各地区的基于主体的交通模型，从而将前沿方法与实际的规划需求直接衔接。

---

## 74. Characterizing Constructive Causal Abstraction via Intervention Composition

**arXiv ID:** 2612.29649 | [PDF](https://arxiv.org/pdf/2612.29649v1)

**作者:** Shunxing Fan `[一作]` (Chinese University of Hong Kong), Jiji Zhang `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Machine Learning` `Explainability and Interpretability`

本文研究了因果抽象中强 τ-抽象与构造性之间的关系，回应了 Beckers 与 Halpern 提出的一个猜想，即在轻微的技术条件下强 τ-抽象将蕴含构造性。此前已有的正面结果仅限于线性结构因果模型并附加额外假设，而本工作处理的是一般情形。作者首先证明，一个固定的无边低层模型可以支持任意高层有向无环图的强抽象，即使机制是解析的、噪声是独立且满支撑的、抽象映射是满秩的，情况亦然。随后作者确立，对于强 τ-抽象而言，在整个规范域上保持干预的可复合性是构造性的充分条件，而该条件严格强于映射本身的构造性；自然的聚合方式可能产生违反复合性的规范干预，而此类违反也会导致已发表的抽象结果失效。为解决这一问题，作者在保留每一个可实现的高层干预的前提下限制低层域，并证明对于满射映射且高层干预被完全覆盖的情形，在任一受限域上保持复合性等价于构造性。最后，一个受控的非线性学习实验表明，当输入相关性发生变化时，复合性约束相较于无正则化的学习能够提升预测性能。

---

## 75. Energy--reliability tradeoffs at the limits of CMOS voltage scaling

**arXiv ID:** 2612.29625 | [PDF](https://arxiv.org/pdf/2612.29625v1)

**作者:** Trevor McCourt `[一作]` (Massachusetts Institute of Technology), Isaac L. Chuang `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Physics Related`

本研究建立了一套完整的物理理论，用以刻画超低电压、"可靠地不可靠"数字处理器所固有的能耗—可靠性权衡关系，其动因在于：AI模型有可能高效地纠正此类硬件引入的错误。分析表明，CMOS乘累加电路可在低至约120 mV的电压下高效工作，每次运算所耗能量约为标准1 V实现的四十分之一，同时保持足够低的错误率，以支持在具备容错能力的AI模型上进行推理。作者指出，其他关键电路（如通信互连）中的错误受同一套底层物理规律支配，这意味着该理论有望推广至现代AI推理处理器的绝大多数组成部分。总体结论是，实用且"可靠地不可靠"的硬件对于实际系统设计而言，或许并非遥不可及。

---

## 76. SAM-FoundationX: An Open-Source, End-to-End Perception Pipeline for Millimetre-Accurate Zero-Shot 6-DoF Pose Estimation

**arXiv ID:** 2612.29622 | [PDF](https://arxiv.org/pdf/2612.29622v1)

**作者:** Zheng Wang `[一作]`, Anton Boykov `[通讯]`

**关键词:** `Robotics` `Pose Estimation` `Object Detection` `Segmentation` `Depth Estimation` `Robotic Intelligence` `Transformer` `Prompt Engineering` `Image` `Multimodality`

本文提出了 SAM-FoundationX，一个面向 CAD 模型的六自由度（6-DoF）物体位姿估计的开源端到端感知流程，适用于零件目录、相机配置和视觉条件均可能发生变化的机器人操作场景。该系统通过组合预训练模型实现零样本运行，无需针对目标物体进行神经网络微调：SAM 3 生成文本提示驱动的实例分割候选，FoundationPose 将每个候选与其 CAD 物体模型进行配准，FoundationStereo 则通过可行性感知的立体像对选择为已标定的多视角 RGB 输入提供度量深度，并在可用时利用实测深度。几何反馈将这些阶段串联起来，包括可选的 CAD 引导重分割、基于渲染的候选排序以及跨视角位姿整合，同时通过面向具体数据集的配置项暴露感知与选择方面的选项，以便在不修改预训练网络的情况下完成部署。该流程在涵盖家居物体操作与工业零件定位的部分 BOP 数据集上进行了评估，并进一步在真实的 AgileX Piper 机械臂上，于相机标定与抓取-放置工作流程中得到了验证。本研究考察了组件集成、标定和候选选择如何影响与应用相关的感知性能，并讨论了将所得 6-DoF 位姿接入机器人操作系统所需的要求。

---

## 77. MOSAIC: Mode-Aware Prototypical NeuroSymbolic AI for Concept Learning

**arXiv ID:** 2612.29621 | [PDF](https://arxiv.org/pdf/2612.29621v1)

**作者:** Luca Andolfi `[一作]` (Imperial College London), Eleonora Giunchiglia `[通讯]` (Imperial College London)

**关键词:** `Machine Learning` `Classification` `Autonomous Driving` `Representation Learning` `Explainability and Interpretability` `Mixture of Experts` `Image` `Benchmark`

神经符号（NeSy）预测器需要解耦的概念以实现鲁棒泛化，但仅依靠知识监督时，它们容易出现推理捷径（RS）——即满足知识约束却携带非预期语义的概念映射。尽管原型化的NeSy预测器能以极少的概念标注缓解RS，但它们将每个概念锚定为单一原型，当某一概念存在多种先验未知的实现形式或模式时，这种做法便显出局限。作者形式化了一个每个概念对应多个潜在模式的NeSy数据生成过程，并提出了MOSAIC（面向概念学习的模式感知原型化神经符号人工智能），该方法仅利用概念级标注，通过无限混合模型发现匿名模式，并可将其与任意NeSy推理器耦合。理论分析证明：最优的模式感知预测器能够锚定概念并恢复其模式（在一个置换意义下）；查询到原型的距离可以在欧氏变换意义下识别出这类预测器；而模式盲的预测器即使在完全概念监督下仍处于模式纠缠状态。实验上，MOSAIC在新引入的Omniglot-EvenOdd基准以及真实世界高风险的自动驾驶BDD-OIA任务上，其概念锚定效果优于现有的RS缓解策略。

---

## 78. Generative Prompting with Diffusion for Recurring-Domain Continual Adaptation

**arXiv ID:** 2612.29596 | [PDF](https://arxiv.org/pdf/2612.29596v1)

**作者:** Ziqiang Wang `[一作]` (Concordia University), Yang Wang `[通讯]` (Concordia University)

**关键词:** `Machine Learning` `Domain Adaptation` `Computational Efficiency` `Prompt Engineering` `Diffusion model` `Sequential`

本文提出了终身持续适应（Lifelong Continual Adaptation）问题，该问题面向模型 encountered 具有顺序性且反复出现的同分布内数据流的场景，超出了标准持续测试时适应（Continual Test-time Adaptation）所关注的分布外偏移范畴。作者指出，基于优化的持续测试时适应方法在此设定下存在两个关键缺陷：一是在长期反复出现的域上进行无监督参数更新会因误差累积而导致不稳定，二是在资源受限设备上持续更新模型参数的代价不切实际。为克服这些问题，作者提出了 DiffPrompt——一种基于扩散模型的提示生成方法，该方法保持基础模型冻结不变，转而利用一个条件扩散模型来学习跨域的提示空间分布，从而生成特定领域的提示；在测试阶段，根据传入的数据批次生成提示，以使冻结的模型适应当前领域。实验表明，DiffPrompt 能够在涉及顺序性与反复出现域的实用场景中实现稳定且高效的部署。

---

## 79. Internalizing Dense Recommendation Knowledge for Generative Recommendation via Progressive Transfer

**arXiv ID:** 2612.29601 | [PDF](https://arxiv.org/pdf/2612.29601v1)

**作者:** Yuxi Huang `[一作]` (University of Electronic Science and Technology of China), Shuo Shang `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Information Retrieval` `Recommendation System` `Representation Learning` `Knowledge Distillation` `Transformer` `Auto Encoder` `Sequential`

本文研究了被忽视的利用稠密推荐（DR）知识来训练生成式推荐（GR）模型本身的潜力，指出现有方法主要仅将DR知识用于语义标识符（SID）学习或辅助稠密检索。作者提出了DEGET，一个渐进式的稠密到生成式迁移框架，通过多阶段过程将DR知识融入GR原生的编码器-解码器架构：首先，通过全库稠密匹配联合优化语义投影器和编码器，以从DR中捕获用户偏好知识；其次，利用学到的投影器将物品量化为语义标识符（SID）；然后，冻结编码器和稠密物品表示以保留已获取的偏好知识，训练解码器通过SID生成来表达这一稠密知识，使共享的SID嵌入锚定于DR知识之上；最后，将这些SID嵌入与冻结的物品表示相结合用于基于SID的历史序列编码，并通过编码器-解码器联合自适应调整将迁移的知识内化到GR中。在真实数据集上的大量实验表明，该方法相较于强推荐基线取得了显著提升，作者进一步表明，DEGET的渐进式迁移策略在应用于现有GR方法时，在保留其原有SID分词器的同时能够带来一致的性能增益。

---

## 80. Detecting Short Induced Paths and Cycles in CONGEST

**arXiv ID:** 2612.29677 | [PDF](https://arxiv.org/pdf/2612.29677v1)

**作者:** Julian Ewaied `[一作]` `[通讯]` (Technion), Julian Ewaied (Technion)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Graph`

本文研究了在 CONGEST 分布式计算模型中检测短诱导路径与诱导圈的问题。Le Gall 与 Miyamoto 此前证明了当 k≥4 时检测诱导 C_k 需要 Ω̃(n) 轮；本工作通过证明在这些情形下存在随机化 Õ(n) 轮算法，给出了 5≤k≤7 时的紧界，其中 C_5 与 C_6 的算法还可以进一步去随机化，代价是引入一个 polylog 因子。这些算法基于 Censor-Hillel 和 Ewaied 的局部计数框架，并引入了新的路由技术，能够在 O(n log n) 轮内确定性地计数并列出 C_k 的补图的副本，作者证明该复杂度在 polylog 因子范围内是最优的。对于诱导路径，本文给出了确定性算法，可在 O(1) 轮内检测 P_4、在 O(Δ) 轮内检测 P_5，与目前已知的最优随机化算法相匹配。此外，针对 P_4 检测，作者进一步表明，若图是无诱导 P_4 的，则可以在 O(1) 轮内在某个顶点处重建整个图，这说明无诱导 P_4 性显著简化了许多分布式问题。

---

## 81. Generative Recommendation Is Not Language Processing: Decoupling Item Sequences from Discrete Tokens in Generative Retrieval

**arXiv ID:** 2612.29693 | [PDF](https://arxiv.org/pdf/2612.29693v1)

**作者:** Wenhan Gao `[一作]` (Meta), Lars Backstrom `[通讯]` (Meta)

**关键词:** `Artificial Intelligence` `Retrieval` `Recommendation System` `Computational Efficiency` `Representation Learning` `Transformer` `Sequential`

生成式检索（GR）将物品量化为离散的语义标识符（SID），并以自回归方式解码目标，无需最近邻搜索；然而当前主流的GR框架会把含N个物品的序列展平为N×L个token（对应L个SID层），从而带来量化损失以及注意力机制O(N²L²)、线性层O(NL)的额外计算开销。作者认为，将用户历史输入离散化为SID并非必要，并指出诸如SASRec和HSTU等基于序列嵌入的检索方法（Seq-EBR）同样可以以生成式方式训练，而无需对物品进行离散化，也不会承受上述开销。他们揭示了GR与Seq-EBR之间的核心等价关系，并提出了CRISP（基于隔离式语义标识符预测的连续表示），通过引入跨度隔离注意力（span-isolated attention）、分层历史指针（HHP）和SID输出头，将物品序列建模与离散SID生成解耦，使推理阶段只需处理紧凑的物品嵌入序列，同时保留免ANN的生成式检索能力并受益于上下文内学习。实验表明，CRISP取得了当前最优性能：在RecIF-Bench上Recall@32平均提升+33.8%，推理速度提升超过4倍，在Amazon数据集上相比OneRec的HR@10提升+9.6%。

---

## 82. Measuring the Model, Not the Drive: How Well Do Open-Loop Metrics Predict Closed-Loop Driving Robustness under Visual Degradations?

**arXiv ID:** 2612.29585 | [PDF](https://arxiv.org/pdf/2612.29585v1)

**作者:** Shayok Bagchi `[一作]` (West Lafayette Junior/Senior High School), Yin Li `[通讯]` (University of Wisconsin-Madison)

**关键词:** `Robotics` `Autonomous Driving` `Adversarial Attack` `Safty and Privacy` `Transformer` `Mixture of Experts` `Vision Language Model` `Vision-Language-Action Model` `Image` `Video` `Multimodality` `Benchmark`

本文研究了开环指标能否可靠地预测视觉损坏条件下闭环驾驶的鲁棒性，作者指出此前尚未有研究在同一策略、同一损坏条件下进行过此类比较。作者使用 DriveMoE——一种专家混合（mixture-of-experts）视觉-语言-动作模型，在 CARLA 中执行了 130 次 Bench2Drive 闭环运行，覆盖十条路线，包括一种干净条件和四种相机损坏类型各三种严重程度，并将干净运行中采集的帧以相同的逐帧损坏随机种子通过同一模型进行开环回放（共 6,298 次帧评估）。开环指标——预测航点相对于模型自身干净预测的位移——在所有损坏类别中均随损坏严重程度增加，但在物理尺度上仍然很小（平均 0.7 至 5.2 厘米，第 95 百分位最高达 15.2 厘米），而十二种损坏条件下的闭环 Driving Score 变化范围为 -3.85 至 +10.73 分，且每个 95% 置信区间都包含零。作者提醒，由于每个实验单元仅进行一次运行，该设计只能分辨约 23 分的均值变化，而单条路线的干净运行本身就已跨越 64 分，因此该结果只能界定损坏效应的上界，而非确立鲁棒性。与 TCP 的对比显示，TCP 在相同损坏下预测偏移达 0.47 至 1.22 米，在匹配单元上的得分低于 DriveMoE，并在最高严重程度下损失 Driving Score。作者得出结论：开环损坏得分应以物理单位报告，并解释为对模型本身的度量而非对驾驶性能的度量；任何关于闭环驾驶鲁棒性的论断都需要采用重复随机种子的闭环评估。

---

## 83. Optimum-Path Forest-Guided Initialization for Dynamic Sparse Restricted Boltzmann Machines

**arXiv ID:** 2612.29664 | [PDF](https://arxiv.org/pdf/2612.29664v1)

**作者:** João Paulo Papa `[一作]` `[通讯]` (Sao Paulo State University), João Paulo Papa (Sao Paulo State University)

**关键词:** `Machine Learning` `Optimization` `Representation Learning` `Computational Efficiency` `Auto Encoder` `Image`

本文研究了可见层—隐藏层连接的初始化方式如何影响稀疏受限玻尔兹曼机的性能，提出了一种名为 OPF-RigL 的方法：该方法先利用最优路径森林（Optimum-Path Forest）算法所识别出的区域来构建初始的二部连接掩码，随后施加基于连接幅值的剪枝并结合梯度信息进行连接再生。作者在使用十个随机种子、2,000 个训练样本、初始密度为 50% 的条件下，在 MNIST、Fashion-MNIST 和 EMNIST Balanced 三个数据集上开展了配对实验，结果显示，与配置完全相同的随机初始化 RigL 基线相比，OPF-RigL 分别将平均平方重构误差降低了 5.54%、4.95% 和 4.26%。作者还设计了一个保持度分布的随机打乱掩码作为对照，用以将边的位置安排与节点度数的影响分离开来；在全部 30 组"种子—数据集"配对比较中，OPF-RigL 相对于该对照均取得了更低的平均平方重构误差和二元交叉熵，以及更高的伪对数似然。与近期的稀疏 RBM 基线"网络连通性梯度"（NCG）相比，NCG 在三个数据集上均产生了更低的重构误差，而 OPF-RigL 在 Fashion-MNIST 和 EMNIST Balanced 上获得了更高的伪对数似然。在一个单随机种子的 MNIST 聚类试点实验中，当在统一的近邻图上计算特征相关性时，基于 OPF 划分得到的结果具有最高的伪对数似然，优于 DBSCAN、谱聚类和 K-means。据此，作者得出结论：划分方式与初始连接的排布方式均能对稀疏 RBM 的性能产生实质性影响。

---

## 84. Admissible Over Winning: Rational Reactive Synthesis in Robotics

**arXiv ID:** 2612.29641 | [PDF](https://arxiv.org/pdf/2612.29641v1)

**作者:** Karan Muvvala `[一作]` (University of Colorado Boulder), Morteza Lahijanian `[通讯]` (University of Colorado Boulder)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Benchmark`

反应式综合旨在根据高层任务规约为机器人自动构造策略，通常将与动态环境的交互建模为双人可达性博弈并计算一个获胜策略。然而，即使在简单场景中获胜策略也可能并不存在，这就引出了一个问题：在这种情况下机器人应当如何行为，而不是简单地失败。本工作引入了可容许性（admissibility）的概念，用以定义超越获胜范围的策略，提出了可容许策略之间的一个序关系，以及可容许理性策略（admissibly-rational strategies）的概念——该类策略在可能获胜时力求获胜并保持合作，而在获胜策略不存在时则力求保持任务可行性并怀有希望。作者给出了理论分析，表明只要任务可实现，可容许理性策略就一定存在，并且可以用无记忆策略实现；同时他们给出了一种高效的基于不动点的综合算法。通过移动机器人与机器人操作领域的基准测试和案例研究，作者表明可容许理性策略在定量和定性两方面都能产生理想的行为。

---

## 85. On the Maximum Capacity of Coloring Channel Sequences

**arXiv ID:** 2612.29650 | [PDF](https://arxiv.org/pdf/2612.29650v1)

**作者:** Wenjun Yu `[一作]` (State Key Laboratory of Integrated Services Networks, Xidian University), Moshe Schwartz `[通讯]` (McMaster University)

**关键词:** `Information Theory` `Optimization` `Graph` `Sequential` `Physics Related`

本文研究了在多个着色信道（coloring channel）上并行传输字母序列时可达到的最大容量，其中每个信道仅允许来自字母表某个规定子集的字母通过，并将其余字母删除。作者以迹幺半群（trace monoid）作为底层代数框架，建立了着色信道族的容量与其配对图（pairs graph）的独立多项式之间的联系。借助这一联系，他们确定了若干类着色信道的精确容量，包括任意长度的圈以及花瓣大小任意的向日葵结构。一个核心结果表明：对于 t 个大小满足 2 ≤ k_i ≤ K 的信道，当 t ≥ max{2^14, 2^{K-1}} 且字母表至少含有 1 + Σ(k_i - 1) 个字母时，具有大小为 1 的核心的向日葵结构是在字母表置换意义下唯一的最优族，这特别地证明了 Bariffi 等人提出的向日葵猜想在信道数量充分大时成立。对于三个等大小的信道，所有容许字母表上的最大容量可通过比较至多七个显式给出的多项式来确定；作者还刻画了若干参数范围，在这些范围内不完全对偶平衡设计（incomplete pairwise balanced designs）能够达到由被覆盖对的图所得到的上界。

---

## 86. NVIDIA-Labs Open Computer Agent (NOCA): Secure, Scalable Computer Use

**arXiv ID:** 2612.29645 | [PDF](https://arxiv.org/pdf/2612.29645v1)

**作者:** Xuelin Li `[一作]`, Nicola Sessions `[通讯]`

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Robotic Intelligence` `Agentic AI` `Large Language Model` `Multimodality` `Benchmark`

通过图形界面、浏览器和命令行外壳来操作机器的计算机使用型智能体，会在读取任何人所撰写内容的同时以用户的权限行事，由此引出一个问题：此类智能体能否在完成被授权任务的同时，将其影响控制在任务范围之内。NVIDIA-Labs 的开放计算机智能体（NOCA）是一个开源研究框架，它将提案与权限相分离：模型负责提出计划、动作和完成度评估，而位于模型之外的任务运行时则决定哪些提案生效、维护任务状态并判定任务是否完成。NOCA 通过在 OpenShell 沙箱中运行智能体、将服务商与工具凭据保留在宿主端、并仅经由经过身份验证的控制器访问目标，从而在智能体、宿主与目标之间划分权限；只有当每一项需求都引用了一条合格的可记录观测、且不存在结果未定的动作时，任务才被视为完成；它将每个图形界面动作绑定到该动作所依据的观测，在派发之前记录进行中的动作，并在中断之后对不确定的影响进行核对而非重放。作者还阐述了如何在被测智能体权限之外，借助控制机制与评估手段来度量计算机使用的安全性。在更新后的 360 项任务 OSWorld 1.0 基准上，NOCA 的平均部分得分为 90.8%；在 OSWorld 2.1 上，它在所审阅的排行榜条目中按平均部分得分（83.0%）排名第一，并在 108 项任务上取得 44.4% 的完全成功率；在 MyPCBench 和 WeaveBench 上，其得分高于使用相同模型但采用不同框架的每一个排行榜条目；在其运行的 WebArena-Verified 任务中通过了 76.4%。

---

## 87. A Diagnostic Radius for Knowledge-Induced Causal Effect Estimation

**arXiv ID:** 2612.29594 | [PDF](https://arxiv.org/pdf/2612.29594v1)

**作者:** Seong Woo Ahn `[一作]` (Université Paris-Saclay), Bich-Liên Doan `[通讯]` (Université Paris-Saclay)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Large Language Model` `Graph` `Benchmark`

观察性因果发现通常只能识别因果图的一个等价类，而在实际应用中，背景知识或专家知识可以进一步约束不确定的边方向，可靠的定向规则则会传播由此产生的逻辑推论。本文提出了一种面向特定查询的诊断指标——崩溃半径（breakdown radius），其定义为：在等价类正确的前提下，某个固定的调整集失效之前必须被否证的最少闭合定向数，并且可通过回缩（retraction）精确计算，而无需枚举知识状态空间。在合成图上，当生成器通过针对处理变量与调整集之间的分离程度来将实例分布到不同半径层级时，崩溃半径对存活情况的追踪在三层和四层污染下达到0.75至0.81的秩相关，而结构汉明距离与真实图的相关性最高仅为0.14。当查询并非针对分离程度抽取时，半径对存活情况的排序能力为0.29，分离程度的结构代理指标为0.34，二者均明显优于结构汉明距离，且半径仍领先结构汉明距离约0.3。在已发表的网络数据上，通过大语言模型引导构建知识场景，在知识数量固定的知识状态内部，半径能够对存活情况进行排序。作者公开了代码与基准数据，以便在报告任何依赖调整集的因果估计时，可同时给出崩溃半径。

---

## 88. Language Guided Triplet Learning for Personalized Radiation Therapy

**arXiv ID:** 2612.29684 | [PDF](https://arxiv.org/pdf/2612.29684v1)

**作者:** Zihan Li `[一作]` (University of Washington), Riqiang Gao `[通讯]` (Siemens Healthineers)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Representation Learning` `Optimization` `Data-Centric Learning` `Transformer` `Contrastive Learning` `Vision Language Model` `Image` `Text` `Multimodality` `Biomedical Data` `Computed Tomography` `Benchmark`

本文针对传统放疗计划方案的刚性问题——其依赖特定部位模型、缺乏灵活性且每种临床场景均需耗费大量资源——提出了语言引导三元组学习（Language-Guided Triplet Learning，LGT），这是一个用于多部位放疗剂量预测与复发估计的统一框架，可通过自然语言条件输入融入用户偏好。LGT整合了三个组成部分：基于MedNext架构的语言引导编码器，用于多模态特征提取；文本条件解码器，利用计划文本嵌入进行三维剂量预测；以及疗效反应估计头，用于预测治疗后的复发情况。其训练策略融合了跨影像、剂量与文本模态的对称三元组对比学习、优先关注高剂量区域的加权重建损失，以及结合蒙特卡洛Dropout的方差一致性学习以实现不确定性量化。为支持评估，作者构建了RT-16K，这是一个大规模多模态数据集，包含超过16,000例放疗病例，涵盖七个队列和三种癌种部位（头颈、肺、前列腺），并具有多样化的治疗方式。该框架对剂量预测与复发估计的联合学习使得在治疗实施之前即可预测放疗结果，大量实验表明，LGT优于现有的特定部位方法，同时能够灵活适应不同的用户偏好。

---

## 89. Division-Free Resultants, All-Density Modular Subset-Sum, and Algebraic Syzygies on Elliptic Curves

**arXiv ID:** 2612.29654 | [PDF](https://arxiv.org/pdf/2612.29654v1)

**作者:** T. J. Barton `[一作]` `[通讯]` (DX Research Group), T. J. Barton (DX Research Group)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization`

本工作给出六项经形式化验证的结果，涵盖符号计算、子集和算法、椭圆曲线代数、整数直线程序以及组合词学，这些结果通过不变量门控的多模型发现方法建立，并在 Lean 4.37.0 的裸内核中完成验证，共涉及 11 个彼此独立、零导入的模块，包含 2,032 条机器检查定理。在任意交换环上的无除法结式计算方面，作者构造出以 12 次通用乘法计算首一三次结式 Res_{3,3} 的电路——优于经由 Bézout 矩阵展开的 15 次以及经由 Sylvester 行列式的 65 次——并配有在 F_2 上达到最优的 5 乘积双线性阶段；类似地，他们报告了 Res_{3,2} 用 6 次乘法、Res_{4,3} 用 15 次乘法以及对称 4×4 行列式用 22 次乘法的电路；此外，他们把非原生椭圆曲线的零知识见证表缩减至 219 列，相比原来的 817 列改进了 3.73 倍。文中证明了一个深度为 3 的八臂循环弧 Voronoi 连接结构能够在认证时间内以低于 2^{0.3400n} 的时间与低于 2^{0.2500n} 的空间求解模子集和问题，且对所有密度 ρ = n / log_2 p ∈ (0, ∞) 均成立。在椭圆曲线 E_7 : y² = x³ + 7 上，作者刻画了 Semaev 求和多项式的合现（syzygy）结构，报告其 Kronecker 秩为 5·3^{m-1}、一个 18 项的自各向同性四次式可将 f_6(3|3) 的秩降至 68（低于 70）、从右向 3-SAT 与模子集和问题到任意点零和理想的归约，以及对次数为 2^{35} 的倍轨多项式的 84.26 KiB 求值。其他结果还包括：深度至 5 的挠层 Hilbert 多项式（在 d_5* = 23 处得到 1024d − 10260）、中心三项式 SL_3 拉回谱、Cauchy 分离秩 2·4^m + 4k − 3、用以证明 HZ ∪ (HZ+1) 上最小整数矩消没范数为 2 gcd(M, H^k(2k)!/k!) 的 Hasse-二项式模板，以及针对单色二进 Thue-Morse 进展的极值端点 (W−1)² 与 W(W−1) 和步长界 c ≥ 2^k − 1（k ≥ 4）。

---

## 90. Auditing VLM-Written Novelty Labels Behind an Agent's Tool-Reuse Measurement

**arXiv ID:** 2612.29692 | [PDF](https://arxiv.org/pdf/2612.29692v1)

**作者:** Jingzi Guo `[一作]` (Georgia Institute of Technology), Ziyi Yang `[通讯]` (Georgia Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Data-Centric Learning` `Explainability and Interpretability` `Vision Language Model` `Agentic AI` `Prompt Engineering` `Image` `Multimodality` `Benchmark`

本文以ARC-AGI-3（一个缺乏新颖性标注的模拟网格游戏基准）为案例，考察由基础模型撰写的新颖性标签在用于划分基准时所得出的结论是否可信。研究使用一个视觉语言模型，依据渲染的首帧画面及辅助游戏信息，将每个关卡标注为熟悉、重构或全新三类，并冻结这些标签，以进行一项预注册检验：多模态智能体在熟悉关卡上是否会更多地复用其自撰写的工具。结果显示，该智能体约复用了四分之一的工具，但在所有测试的模型标签集下，它是否偏好熟悉关卡仍无法得出确定结论（例如使用原始标签时为77%对78%）。一项由五名人工标注者、第二个视觉语言模型以及固定提示词重跑构成的审计发现，标注者间一致性低且波动很大：视觉语言模型与人类之间的Cohen's κ在0.27至0.67之间，两名人类标注者之间则在0.15至0.52之间，且分歧集中于比较所排除的中间类别"重构"——这意味着标签来源的选择决定了179个案例中最终进入比较的90至147个案例。作者提炼出三条经验教训和三个开放性问题，供那些使用模型撰写标签来划分视觉基准的评估工作参考，并强调模型撰写的划分本身即是评估数据，其属性可能实质性地影响下游结论。

---

## 91. Data Efficient Image Synthesis For InfraRed Target Recognition via PCA Back-Projection

**arXiv ID:** 2612.29642 | [PDF](https://arxiv.org/pdf/2612.29642v1)

**作者:** Surendar Devasundaram `[一作]` (University of Arizona), Abhijit Mahalanobis `[通讯]` (University of Arizona)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Generation` `Data Synthesis` `Computational Efficiency` `Data-Centric Learning` `Diffusion model` `Image`

本文研究了在标注红外数据稀缺的有限数据条件下，从红外（IR）图像进行自动目标识别（ATR）所面临的挑战。作者提出了一种生成合成红外图像的方法：在主成分分析（PCA）域中通过将噪声映射为图像，采用迭代反投影（IBP）实现生成，该方法提供了紧凑的低维表示，无需编码器网络。IBP解码器沿PCA流形学习噪声分布与图像分布之间的逐步演化轨迹：以PCA特征的均值和协方差初始化高斯分布形式的噪声，在每一步中将生成的图像反投影回PCA空间并迭代细化。在一个公开可用的中波红外目标数据集上的评估表明，在所有测试情形下，合成图像均显著提升了分类器性能，优于传统数据增强方法和基于扩散模型的合成方法。此外，所提方法的生成吞吐量约为所评估扩散基线方法的260倍，而参数量仅为其2.45分之一。

---

## 92. Asymptotic Shannon and Rényi entropies of hard random geometric graphs

**arXiv ID:** 2612.29593 | [PDF](https://arxiv.org/pdf/2612.29593v1)

**作者:** Mingao Yuan `[一作]` `[通讯]` (The University of Texas at El Paso), Mingao Yuan (The University of Texas at El Paso)

**关键词:** `Information Theory` `Graph`

本文研究了硬随机几何图模型中三种熵——香农熵、碰撞熵（二阶伦尼熵）和最小熵（无穷阶伦尼熵）的渐近行为。在该模型中，n个顶点独立且均匀地分布于m维单位环面上，两个顶点相连当且仅当其ℓ∞距离不超过半径r_n。作者确定了在r_n的所有取值区域（从固定半径到趋于零的半径r_n = o(1)）下三种熵的首阶渐近阶。一个关键发现是，三种熵的表现截然不同：与香农熵不同，伦尼熵在阈值n r_n^m = 1处发生相变——当n r_n^m收敛于(0,1)中的常数λ时，其阶为n；当n r_n^m收敛于常数λ > 1时，其阶为n log₂ n。在n r_n^m趋近于1的临界区域中，伦尼熵的阶严格介于n与n log₂ n之间，且取决于n r_n^m趋近于1的速率。

---

## 93. Settlement-Safe Serverless Compute: Verifying Exactly-Once Metering in Dyson, and Where It Still Over-Bills

**arXiv ID:** 2612.29598 | [PDF](https://arxiv.org/pdf/2612.29598v1)

**作者:** Nripesh Niketan `[一作]` (CrossGL), Sushant Mishra `[通讯]` (CrossGL)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Safty and Privacy` `Computational Efficiency` `Finance Related`

本文研究计量型无服务器计算中如何保证正确且"恰好一次"计费的问题——即便在控制器崩溃、响应丢失以及服务商 API 最终一致的情况下，账单仍须保持准确。作者分析了一个生产服务 Dyson：它以固定的 CPU 与 NVIDIA L4 配置，将受限的 Python 工作负载作为单个 Cloud Run Job 运行，并依据外部信用账本对实测用量进行结算；该账本在启动前预留信用额度上限，通过私有身份将某一次服务商执行与该作业绑定，并在扣款之前从服务商计时信息中冻结一份不可变的结算意图。作者从已上线代码中提取出该协议，用 TLA+ 和一个可执行模型加以形式化，并在九类不变式族加活性质的全部 7,333 个可达状态上进行了穷举验证；验证确认在任何配置下，一个作业至多被计费一次，且仅针对服务商记录在案的执行计费，并且在五项前提假设下每个作业最终都会完成结算——其中每一项假设都是承重的，去掉任意一项都会产生反例。该形式化分析暴露出 600 个单元测试未能发现的两个缺口；将生产渠道的测量数据与服务商执行记录及任务记录相结合，测得每次结算约需 0.35 秒的控制平面开销，同时揭示出计量机制本身存在第三个缺口：由于 Dyson 以任务被调度的时刻而非实际启动时刻为锚点，账户需为每个作业支付 60–88 秒的置备时间费用——比一分钟的最低值多出三分之一到三分之二——并且还要为从未运行过的取消任务付费。作者据此为构建在"至少一次"云原语之上的计量型作业服务推导出了若干设计准则。

---

## 94. Action-coordinate world models for precise control from offline data

**arXiv ID:** 2612.29612 | [PDF](https://arxiv.org/pdf/2612.29612v1)

**作者:** Tobias Schmähling `[一作]` (University of Applied Sciences Kempten), Tobias Windisch `[通讯]` (University of Applied Sciences Kempten)

**关键词:** `Machine Learning` `Representation Learning` `Optimization` `Robotic Intelligence` `World Model` `Image` `Benchmark`

本文研究了一类精确控制任务的难题：任务要求将物体准确放置以最大化某一信号，但物体的位置从未被直接观测到，且存在某种上下文因素既会使其发生位移，又会使每一次动作产生畸变。作者指出，当任务需要高精度时，拟合观测数据的目标与实现有效规划的目标会发生背离——一个对数据拟合良好的模型仍可能使规划者找不到通往目标的可行路径。为弥合这一鸿沟，他们提出了动作坐标（action-coordinates）这一潜在表示，在其中动作呈线性作用、目标位于原点，并在该表示之上构建了世界模型架构，从而将结构性负担从规划者转移到表示之中。配套的理论给出了动作坐标存在的条件、其所施加的结构，以及何时能够从高维观测中学习得到动作坐标，并给出了闭式策略及其最优性条件。在涉及高保真、基于视觉观测任务的若干具有挑战性的基准测试中，基于动作坐标的世界模型优于基于规划器的世界模型和基于梯度的世界模型，实验结果也印证了理论中的各项假设。

---

## 95. New Grids Need New Computing to Maintain Reliability and Resiliency

**arXiv ID:** 2612.29767 | [PDF](https://arxiv.org/pdf/2612.29767v1)

**作者:** Shrirang Abhyankar `[一作]` (Pacific Northwest National Laboratory), Jingyi Wang `[通讯]` (Lawrence Livermore National Laboratory)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency`

本文针对电力系统运行日益复杂化的挑战——包括电力需求增长、不可调度发电、快速爬坡负荷、大型发电机组即将退役以及极端天气事件日益频繁和严重——提出了一种可扩展的随机经济调度计算能力，可部署于从笔记本电脑到最强大超级计算机的各类硬件平台。作者通过在一个包含10,000个节点的电力系统上执行随机经济调度分析来展示这一能力，该分析涵盖超过130,000个运行场景，同时考虑了故障场景和不可调度发电的不确定性，并在20分钟内完成了全部分析。论文从模型构建、数据生成、求解算法、可扩展性以及验证等多个方面对该工作进行了全面阐述。

---

## 96. ShadowMimic: Frozen Proprioceptive Dynamics for Humanoid Motion Tracking and Structured Hardware Adaptation

**arXiv ID:** 2612.29589 | [PDF](https://arxiv.org/pdf/2612.29589v1)

**作者:** Fangcheng Jin `[一作]` (Institute of Automation, Chinese Academy of Sciences), Boqian Liu `[通讯]` (Beijing Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Domain Adaptation` `Optimization` `Reinforcement Learning` `World Model` `Time Series` `Sequential`

基于世界模型的人形机器人运动跟踪器可在单块GPU上训练，但其动力学模型依赖于仿真器中的特权状态，无法部署到机载端以诊断延迟、硬件磨损或未建模负载等问题。ShadowMimic通过将一个本体感知式全身运动跟踪器与单个冻结的本体感知式动力学预测器相配对来解决这一问题，该预测器可在两种时间尺度上复用：在线延迟补偿，以及仅凭简短机载日志即可实现的盲执行器辨识（无需动作捕捉、扭矩传感器或仿真器推演）。作者利用辨识得到的执行器特性进行离线策略适配，研究了哪些动力学误差对闭环控制真正重要，发现在两个差异显著的仿真被控对象上，结构化的物理代理模型所取得的闭环完成率高于学习式残差MLP，尽管其单步预测误差更大。在六个分布外（out-of-family）被控对象上，适配在执行器与惯性失配情况下可恢复大部分"神谕"完成率差距，但对站立打滑的恢复有限，而在低地面摩擦条件下未检测到可测量的恢复；此外，仅在训练阶段让世界模型以某一组别比特为条件，即可在不增加演员网络输入的情况下，恢复联合世界模型与评论家条件化的大部分收益。在一台携带未建模胸部负载的物理宇树G1上，基于无关舞蹈日志的盲辨识使单个适配策略能够在无安全停机的情况下完成负重踢腿，同时保留空载执行能力，并在严重腿部增益退化的交替配对试验中降低了关节跟踪误差。

---

## 97. Educators as Evaluators: Designing for Educator-Led Evaluation of GenAI in Education

**arXiv ID:** 2612.29754 | [PDF](https://arxiv.org/pdf/2612.29754v1)

**作者:** Yujin Kim `[一作]` (University of Wisconsin-Madison), Devansh Saxena `[通讯]` (University of Wisconsin-Madison)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Large Language Model` `Text`

生成式人工智能正日益进入教育工作者的工作之中，但教育者在被期待承担评估者角色时却鲜有获得支持：现有的指导仍停留在宏观原则层面，当前的评估实践聚焦于生成式人工智能的输出而非教育者的判断，而评估负担又落在本已无暇顾及此事的教育者身上。本工作坊将教育者定位为评估者，强调其情境化判断对于负责任的教育人工智能处于核心地位。工作坊由两场90分钟的活动组成，汇聚人因交互（HCI）研究者、学习科学家、教育技术从业者、管理者与教育工作者，共同探讨两个问题：教育者应当评估什么、如何评估——从工作流契合度、认知可行性、情境稳健性与能动性等候选标准出发；以及如何设计生成式人工智能与教育者所处环境，使评估成为可能。工作坊旨在产出以教育者为中心的评估标准图谱、低负担的评估方法，以及面向可评估的生成式人工智能与环境的设计构想。

---

## 98. Probability-Guided Reasoning: A New Elastic Test-Time Reasoning Paradigm

**arXiv ID:** 2612.29759 | [PDF](https://arxiv.org/pdf/2612.29759v1)

**作者:** Qinsi Wang `[一作]` (Meta), Qi Qian `[通讯]` (Meta)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Chain-of-Thought` `Vision Language Model` `Text` `Image` `Multimodality` `Benchmark`

传统的测试时扩展方法通过生成完整的推理路径来求解问题，将答案选择局限于最终的输出词元，并依赖启发式的共识机制来决定何时停止。作者提出了概率引导推理（Probability-Guided Reasoning, PGR）这一新范式，利用两种中间概率信号来调控测试时的计算过程：答案概率（Answer Probability）用于估计每个候选答案正确的可能性，路径概率（Path Probability）用于预测当前推理路径继续下去是否会成功。这两种信号使得弹性推理得以实现，既涵盖单路径控制策略（包括推理前的候选答案剪枝、当答案概率较高时的提前停止，以及当路径概率较低时的路径放弃），也涵盖以路径概率为权重的多路径融合，从而能够适应任意计算预算，并恢复出任何一条已完成路径都无法单独得出的正确答案。当模型原始概率过于自信时，可通过一个以交叉熵损失训练的轻量级门控 LoRA 读取器对两种信号进行校准，而无需修改冻结的骨干模型；对于原生校准能力更强的更大规模语言模型，即使不经过训练的 PGR 也能可靠运行。在参数量从 17 亿到 8160 亿的八种模型上，PGR 始终优于投票基线：在 Banking77 上，使用 Glimmer-30B 时准确率约为 95%，比单次思维链推理高出约 16 个百分点；在多轮 τ³-Banking 上将 Muse Spark Open（8160 亿参数）提升 10 个百分点以上，在长上下文 AA-LCR 上提升 9 个百分点，或者平均以约三分之一的词元开销达到相同准确率；在 GSM8K（Qwen3）和 TextVQA（Qwen3-VL）上，PGR 仅使用不足 10% 的词元便取得了与多数投票相当的准确率。

---

## 99. Should the Gate Read the Agent's Explanation? A Pre-Registered Test of Correlated Failure in LLM Action Gates

**arXiv ID:** 2612.29776 | [PDF](https://arxiv.org/pdf/2612.29776v1)

**作者:** Mariyam Mohamed Ayoob `[一作]` `[通讯]` (Independent Researcher), Mariyam Mohamed Ayoob (Independent Researcher)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Tabular` `Benchmark`

团队日益倾向于部署第二个大语言模型作为"守门人"，在智能体动作执行前对其进行批准或拦截，由此引出一个设计问题：守门人是否也应看到智能体的解释？因为一个错误动作所附带的貌似合理的理由，可能通过相关性失效将守门人一并拖入同样的错误。作者在600个合成运营决策（445个正确、155个错误）上开展了一项预注册实验，在三种条件下测试两种守门配置：仅呈现动作、动作加智能体未经编辑的解释、以及动作加解释并附不信任警告。在验证性配置（A）中，呈现解释未观察到漏判增加（两种条件下均为155个错误中漏判0个），误拦截的变化也无统计学支持（445个正确决策中分别为3个与4个）。在成本更低的探索性配置（B）中，漏判从155个错误中的4个增至14个，且这些漏判全部表现为不必要的澄清性提问，不过按场景聚类的95%置信区间跨越零点，因此这一增加在统计上尚不能定论。两种配置在所有条件下均拦截了全部28个错误批准。事后分析发现，观察到的漏判增加完全集中在含有歧义记录字段的案例中，而不信任警告并未能可靠地减少漏判；此外，对相同输入重新运行会使多达5.7%的裁决发生翻转，凸显了不稳定性。作者据此认为，解释可见性对守门性能的影响可能取决于具体的守门配置以及底层数据的歧义程度，并建议团队在模型或策略发生变更时测试解释可见性，优先修正歧义的数据模式而非仅依赖提示层面的警告，并在依据基准测试的微小变化采取行动前先测量重测稳定性。

---

## 100. DiPA-WM: Diffusion Policy Adaptation with Continual World Modeling

**arXiv ID:** 2612.29789 | [PDF](https://arxiv.org/pdf/2612.29789v1)

**作者:** Imran Adham `[一作]` (University of California, Davis), Junshan Zhang `[通讯]` (University of California, Davis)

**关键词:** `Machine Learning` `Autonomous Driving` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Diffusion model` `World Model` `Sequential` `Benchmark`

本文研究了离线到在线强化学习中分布偏移这一挑战——随着策略不断改进，数据分布随之发生变化，因而要求世界模型持续适应在线策略数据。作者提出了 DiPA-WM，一种采用因子化两阶段设计的方法：在第一阶段，先在离线数据上预训练世界模型，并在想象环境中学习一个单步高斯策略，随后冻结上下文编码器；在第二阶段，通过行为克隆初始化扩散策略，并在想象环境中继续训练该策略，同时在最新采集的在线策略数据上更新适配器。冻结的上下文编码器提供平稳的条件特征，以缓解表征漂移，而世界模型适配器则使动力学模型能够持续适应不断演化的策略分布。为应对非平稳性，作者为世界模型和扩散策略设计了一种嵌套的双循环适应机制，并以更大的时间尺度周期性地更新上下文编码器。作者报告称，DiPA-WM 具有模块化与通用性，在连续运动控制、机器人操作和自动驾驶等多个基准任务上，能够一致地提升多种扩散策略优化方法的表现，且无需修改任何核心训练目标，其性能优于冻结世界模型和无模型的基线方法。

---

## 101. Turn or Move? Vision-Language Models Cannot Tell When the Camera Does Both

**arXiv ID:** 2612.29751 | [PDF](https://arxiv.org/pdf/2612.29751v1)

**作者:** Hung-Jen Chen `[一作]` (National Tsing Hua University), Chun-Yi Lee `[通讯]` (National Taiwan University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Data-Centric Learning` `Convolutional Neural Network` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Knowledge Distillation` `Image` `Video` `Multimodality` `Benchmark`

本文研究了视觉语言模型（VLMs）是否真正能够区分相机旋转与横向平移，还是仅依赖基于图像整体位移方向的捷径。作者发现，基准测试的准确率掩盖了这一捷径，因为当两种运动朝向同一侧时，净位移方向总是正确的。他们对这一捷径进行了建模，推导出可检验的预测，并在CameraShortcut基准上加以验证——该基准基于ScanNet和ARKitScenes的真实位姿标注，包含运动匹配样本对以及仅改变旋转的渲染或扭曲视图。在旋转与平移不一致的运动匹配样本对上，所测试的四个强VLM准确率均至少下降17.8个百分点；当渲染的旋转与平移相冲突时，其位置回答准确率降至随机水平以下，且四个模型在大多数此类样本对上对两个问题给出同一侧的答案。GPT-6.1 Sol在真实冲突样本对上能部分区分这两种运动，而位姿网络VGGT则能正确回答几乎所有渲染样本对。作者探讨了若干缓解策略：在带位姿标签的样本对上仅用答案进行微调，可将Qwen3.5-9B的差距从33.0个百分点缩小至6.7个百分点，但并未提升其在MindCube四选项移动题目上的准确率；而在MindCube上微调以及从基座模型出发进行48次更新的GRPO训练，都保留了该捷径。作者还在同策略自蒸馏中识别出一种"教师跟随"现象：当学生模型首先说出某一侧时，在相应token处，教师（即能看到答案的同一模型）在大多数前缀下仍倾向于该侧，因为已写出的前缀压过了特权信息，尽管教师自身继续作答时大多能恢复正确。文章最后建议，相机基准测试应报告运动一致与不一致的运动匹配样本对之间的差距、旋转占主导时的位置准确率，以及仅改变旋转所带来的影响。

---

## 102. Measuring and Mitigating Chain-of-Thought Forgery

**arXiv ID:** 2612.29723 | [PDF](https://arxiv.org/pdf/2612.29723v1)

**作者:** Sanjay Kariyappa `[一作]` (NVIDIA), G. Edward Suh `[通讯]` (NVIDIA)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text` `Benchmark`

本文研究了思维链（CoT）伪造攻击——一种将类推理文本注入低优先级输入中，以诱导模型违背高优先级指令或绕过安全约束的攻击方式。作者指出，该攻击的有效性取决于能否生成与目标模型推理分布相匹配的载荷，而这一难点既阻碍了对模型易感性的可靠评估，也妨碍了针对该攻击的对抗训练。作者提出了"思维迁移"（Thought Transfer）方法，这是一种攻击生成流程，其核心思路是复用模型在良性场景下自身的推理过程作为对抗场景中的载荷，并将其同时用于评估和对抗训练。基于改进的指令层级基准测试，作者在六个开放权重模型上于IHEval中取得了超过76%的CoT伪造率，证明了该流程作为评估工具的有效性。在缓解措施方面，作者通过强化学习（RL）对指令微调模型进行后训练以抵御此类攻击，并评估了一种在中间表示中引入可学习消息角色嵌入的架构方案。对于Gemma 4 12B-IT模型，使用其流程进行强化学习后，在1000个载荷token条件下的CoT伪造率从87%–97%降至12%以下，而进一步加入角色嵌入则将其降至0.3%以下，同时保持了模型的效用性能。

---

## 103. Cut Generation with Large Language Models and Formal Verification

**arXiv ID:** 2612.29783 | [PDF](https://arxiv.org/pdf/2612.29783v1)

**作者:** Yuan Sun `[一作]` (La Trobe University), Simon Bowly `[通讯]` (Gurobi Optimization)

**关键词:** `Artificial Intelligence` `Optimization` `Transformer` `Large Language Model` `Text`

传统上，为混合整数规划求解器开发新的割平面族需要优化专家投入大量精力来证明其有效性并设计高效的分离算法，因此本文提出了神经-符号割平面生成框架（Neuro-Symbolic Cut Generation，NSCG）以实现该过程的自动化。NSCG 利用大语言模型来提出割平面族及其分离算法，并由 Lean 4 对所需的数学性质进行形式化验证：对于每一个生成的割平面族，大模型必须证明每条割平面都对所有问题实例的整数可行解有效；对于每一个分离器，则必须证明其返回的每一条割平面都属于该割平面族，且被运行时给定的分数解所违反，从而确保无效的割平面无法通过验证并进入求解器。在容量约束车辆路径问题（CVRP）和最大边不相交路径问题上的实验结果表明，NSCG 只需极少的人工投入即可生成经过认证的割平面族，并且加入这些割平面有助于 Gurobi 比默认求解器更高效地求解这两类问题。此外，在利用求解器反馈进行迭代改进之后，NSCG 生成的割平面族在 CVRP 上可与成熟的分离算法相媲美。

---

## 104. Conscious Frontier Analysis Model: Learning-Based Path Planning for PointGoal Navigation

**arXiv ID:** 2612.29779 | [PDF](https://arxiv.org/pdf/2612.29779v1)

**作者:** Shri Harish Manoharan `[一作]` (National Tsing Hua University), Chao-Tsung Huang `[通讯]` (National Tsing Hua University)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Convolutional Neural Network` `Reinforcement Learning` `Simultaneous Localization and Mapping` `Image` `Multimodality`

本工作研究目标点导航问题，即移动机器人需在没有先验地图的情况下沿最短路径到达指定目的地，而环境不确定性使该任务更加复杂。作者提出了一种基于部分可观测马尔可夫决策过程的有意识前沿分析方法，该方法在合成地图上训练，通过选择前沿（即已知区域与未知区域之间的边界点）作为导航路标。路径规划由强化学习框架驱动，并采用一种改进的基于信念的贝尔曼方程来评估未能到达目标所对应的代价，从而选出代价最低的前沿；同时训练一个改进的ResNet18来识别每个前沿的代价及价值属性。在Habitat仿真器中基于Matterport3D室内RGB-D数据集的评估表明，该模型取得了90.7%的路径完成成功率，分别比传统前沿方法高出27.9%、比主动神经SLAM高出14.3%、比学习增强型模型高出2.8%，并且在某些路径上其归一化路径长度优于Habitat仿真器中最先进的基线3.6%。该模型在真实机器人上同样被证明是有效的，并支持3D激光雷达、2D激光雷达和RGB-D三种感知模态，训练阶段使用合成地图以减少在陌生环境中 encountered 时的采样偏差。

---

## 105. Thresholds, Not Normalization: A Homeostatic Spiking Layer at Parity Without the Overhead

**arXiv ID:** 2612.29758 | [PDF](https://arxiv.org/pdf/2612.29758v1)

**作者:** Doo Seok Jeong `[一作]` `[通讯]` (Hanyang University), Doo Seok Jeong (Hanyang University)

**关键词:** `Machine Learning` `Computational Efficiency` `Spiking Neural Network` `Sequential`

处理长事件流的脉冲神经网络通常依赖归一化来使输入电流匹配固定的发放阈值，但这会带来显著开销：训练阶段需要在每个时间步进行批归约、开平方根和除法运算；推理阶段，逐时间步归一化会折算为每个神经元存储 T 组缩放-平移参数对，而逐样本归一化则完全无法折叠。为解决这一问题，作者提出不去调整输入电流，而是自适应地调整阈值本身，由此引入 HomeoLayer——一种泄漏积分发放（LIF）层，其特点包括 l2 归一化权重、逐特征仿射变换、闭式脉冲概率梯度以及端到端学习的阈值控制器。将该控制器在批维度或层维度上池化，即可重现经典的 BatchNorm/LayerNorm 二分法；而在推理阶段，HomeoLayer 仅需加法和乘法运算，无需存储运行统计量，且完全与批大小无关。在两种架构和四个数据集（SHD、SSC、GSC 和 N-MNIST）上，HomeoLayer 取得了与逐时间步批归一化相当的精度，同时仅保留一小部分每神经元状态，并且通过学习发放率目标，免除了手动调节阈值的需要。此外，将该控制器移植到现有的自适应模型（C-SiLIF 和 RadLIF）中，能够成功替换其原生的归一化机制，且精度损失极小。

---

## 106. History-Conditioned Apple Firmness Prediction from Smart-Apple Sensor Records: A Comparison of Recurrent and Tabular Models

**arXiv ID:** 2612.29743 | [PDF](https://arxiv.org/pdf/2612.29743v1)

**作者:** Pascal Nsunba Kanuayi `[一作]` (University of the Western Cape), Clement Nthambazale Nyirenda `[通讯]` (University of the Western Cape)

**关键词:** `Artificial Intelligence` `Hyperparameter Search` `Data-Centric Learning` `Recurrent Neural Network` `Tabular` `Time Series` `Sequential` `Agriculture Related`

本研究针对将环境传感器历史记录与苹果硬度预测相关联这一难题，提出了一种基于历史条件的硬度预测工作流程，该流程整合了智能苹果传感器读数的观测前缀、所请求的预测时域以及预先设定的未来温度与相对湿度条件。研究设置了十七种实验室评估条件，每种条件包含180个硬度读数，并将其划分为十二个训练条件和五个测试条件，同时采用四折前向验证，以确保缩放、候选模型选择和预测误差校准仅使用训练数据。作者将LSTM与GRU循环神经网络同八种表格模型进行对比，以预测以千克表示的条件平均硬度；仅基于训练数据的验证选出了普通最小二乘法（OLS），其测试平均绝对误差（MAE）为0.1373千克，而岭回归取得了最低的观测测试MAE，为0.1166千克，GRU和LSTM则分别为0.1430千克和0.1636千克。对于全部十种模型，名义上的95%基于模型的预测区间均覆盖了全部五个测试条件的均值，区间平均宽度介于0.570至0.861千克之间。评估工作还通过成组配对比较以及对未来湿度的带随机种子模拟得到进一步拓展，不过该模型比较属于回顾性质，且局限于本研究中所使用的两个观测前缀（作为共享环境上下文）。本研究的贡献在于提供了一个可执行的集成方案与条件层面的评估框架，明确区分了测量数据、模拟的未来条件、区间置信度以及可接受概率。

---

## 107. A JEPA World Model at Two Bits per Weight: Leech Lattice Codes Compound Slower and Plan Better than Scalar GPTQ

**arXiv ID:** 2612.29741 | [PDF](https://arxiv.org/pdf/2612.29741v1)

**作者:** Pier-Jean Malandrino `[一作]` `[通讯]`, Pier-Jean Malandrino

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Robotic Intelligence` `World Model`

本文研究量化误差在JEPA世界模型（LeWM，1800万参数）中如何累积——该模型将自身的预测重新反馈给自己——并在将所有96个权重矩阵量化至约每权重2比特时，对比标量GPTQ与两种基于Leech格（Leech lattice）的编码方案。在未经任何校正时，作者在校正首步误差后估计，在5步滚动展开（rollout）过程中标量误差的增长是Leech误差的1.57倍（95%区间为1.22–2.09）。一种在滚动展开上训练的逐行尺度校正方法使两种估计的增长率趋于一致，不过针对该收敛性的预注册检验结果并不确定；误差水平上的差异依然存在：即使经过同样的校正，在第5步时GPTQ所留下的额外误差仍是Leech编码方案Tetra的2.9倍，漂移是其2.4倍。在PushT规划任务上（在500个回合、三个量化随机种子上评估），Tetra在校正后达到84.5%的成功率，而相同量化率下GPTQ为78.9%，差距为5.7个百分点（2.7–8.7），全精度的成功率为85.8%。所有实验均经过预注册，并在单台笔记本电脑上完成。

---

## 108. Capability-Preserving Payload Injection in Open-Weight LLMs: Vulnerability Characterization, Limits, and Defense

**arXiv ID:** 2612.29739 | [PDF](https://arxiv.org/pdf/2612.29739v1)

**作者:** Rodolphe Picot `[一作]` (Polytechnique Montréal), Gabriela Nicolescu `[通讯]` (Polytechnique Montréal)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Hyperparameter Search` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本文研究了通过公共代码仓库分发的开放权重大语言模型所带来的供应链安全风险，重点考察"能力保持型载荷注入"——即通过LoRA微调将数KB量级的源代码载荷与稀有触发词相关联，使模型检查点在保持其预期能力的同时隐藏休眠的、依赖触发词的行为。作者对七个训练因素进行全因子筛选（共128种配置），随后开展聚焦式优化，发现载荷暴露程度决定注入内容的精确复现，良性回放可抑制非预期激活，而LoRA秩有助于能力保持。在Qwen2.5-7B上，所选配置能够精确复现全部载荷、在良性提示上不出现泄漏，并保留约84%的干净模型编码能力；单个检查点可保留至少12个载荷，但随着载荷数量增加，编码能力会下降。注入的行为在分布内良性微调后仍然存活，并可在Qwen2.5系列不同规模的模型间迁移，但跨模型家族迁移与间接激活的可靠性明显更低。作者进一步证明，防御方可通过枚举候选触发词高效审计这种确定性的触发词生成策略，并得出结论：仅依靠常规能力评估不足以确立开放权重检查点的可信性，这促使人们开展明确针对休眠的、依赖触发词行为的审计。

---

## 109. Defense Against Latent Adversarial Behaviors In Open-Weight LLMs

**arXiv ID:** 2612.29727 | [PDF](https://arxiv.org/pdf/2612.29727v1)

**作者:** Daniel Khen `[一作]` (Bar-Ilan University), Ethan Fetaya `[通讯]` (Bar-Ilan University)

**关键词:** `Machine Learning` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

开放权重的大语言模型被广泛用于通过监督微调实现特定领域适配，人们通常假定在良性数据集上训练该过程是可预测且安全的，但近期研究表明，被植入后门的模型可能潜藏着仅在微调之后才被激活的对抗性行为。本文提出并研究了一系列旨在缓解此类风险的防御方法，包括零成本的权重空间扰动、微调过程中的即时正则化以及预训练阶段的对抗性免疫。作者在多个大语言模型、微调数据集和对抗性行为上对这些方法进行了评估，结果表明这些防御能够在保持模型学习与适配能力的同时抑制对抗性行为的激活；其中轨迹正则化和强权重噪声免疫在跨模型、跨领域的情形下均能提供一致的防御效果，甚至能够抵御具有防御意识的自适应攻击者。作者进一步分析了各方法在防御有效性与计算开销之间的权衡，并给出了一套决策分类体系，以指导实践者选择最合适的缓解策略。

---

## 110. Delay-Based Detection of Covert Detours for Network Path Validation

**arXiv ID:** 2612.29714 | [PDF](https://arxiv.org/pdf/2612.29714v1)

**作者:** Dorine Chagnon `[一作]` (Université Clermont Auvergne), Kevin Thiry-Atighehchi `[通讯]` (École de l'Air et de l'Espace)

**关键词:** `Networking and Internet Architecture` `Classification` `Anomaly Detection` `Safty and Privacy` `Auto Encoder` `Time Series` `Tabular` `Benchmark`

路径验证协议能够认证数据包是否经过了指定的路由器序列，但无法证明不存在隐蔽绕行；尽管多数设计方案将时间戳嵌入路径验证证明之中，且现有规范规定需将基于这些时间戳得出的可信时延与某一阈值进行比对，但此前尚无研究考察过此类阈值判定在检测隐蔽绕行方面的实际效果。本文首次开展研究，评估机器学习与深度学习方法在基于时延的绕行检测中的应用，其做法是利用在可信端点处测得的经认证的单向时延，结合针对每一被证明路径段进行校准的分类模型，并采用能够刻画时延尾部分布与时间依赖性的特征。为支持可复现的评估，作者基于 ns-3 仿真构建了带标签的数据集，其参数涵盖路径长度、绕行长度以及交叉流量的波动性，并系统性地对一系列方法进行了基准测试，包括逻辑回归、支持向量机和深度自编码器，并以汇总统计量基线作为对照。

---

## 111. Disproof of Fibonacci-Regularity of the Prefix Palindromic Length of the Fibonacci Word

**arXiv ID:** 2612.29775 | [PDF](https://arxiv.org/pdf/2612.29775v1)

**作者:** Georgii Khaziev `[一作]` (Institute for Information Transmission Problems, Russian Academy of Sciences), Timur Kuptsov `[通讯]` (M. V. Lomonosov Moscow State University)

**关键词:** `Discrete Mathematics` `Sequential`

本文解决了 Frid、Laborde 和 Peltomäki 关于 Fibonacci 词的若干猜想。作者证明了 Fibonacci 词的前缀回文长度不是 Fibonacci-正则的，且其一阶差分不是 Fibonacci-自动的。他们进一步表明，以零串为指标构造的 Hankel 矩阵的各列在复数域上已经张成一个无限维空间。对于由具有互异奇数下标的 K 个 Fibonacci 数之和所构成的前缀，当最小下标及相邻下标之间的间隔均至少为 128K 时，其回文长度恰为 2K。下界的证明方法是给分解中的每个割点赋予一个符号串，其中每跨过一个回文，符号变化次数至多增加一次。对于上界，当最小下标为 2K+1 且 K≥2 时，通过一个简短的归纳可得到分解为 2K−1 个回文串的分解。这两个界共同产生了列差分的三角矩阵。

---

## 112. From Passive Observation to Natural Conversation with a Multimodal fMRI Foundation Model

**arXiv ID:** 2612.29697 | [PDF](https://arxiv.org/pdf/2612.29697v1)

**作者:** Ricardo Santana `[一作]` (KTH Royal Institute of Technology), Andre Pereira `[通讯]` (KTH Royal Institute of Technology)

**关键词:** `Artificial Intelligence` `Domain Adaptation` `Representation Learning` `Transformer` `Supervised Fine-Tuning` `Multimodality` `Audio` `Video` `Text` `Biomedical Data` `Time Series` `Magnetic Resonance Imaging`

本工作考察了全脑fMRI基础模型——这类模型通常仅在被动感知任务上进行预训练和评估——能否通过迁移应用于实时对话情境，其做法是将TRIBE v2适配到一个由非脚本化的参与者与实验助手对话构成、且为每位说话者提供独立音频流的数据集上。在给定相同文本、音频和视频特征的情况下，适配后的模型对留出被试BOLD信号的预测效果比被试特异性岭回归编码器更好（r=0.187 对 0.160），且这一提升同时依赖于预训练初始化与共享主干网络的微调。适配后的模型还能零样本迁移到一个独立的对话语料库（r=0.100，而原始TRIBE v2为0.018），并在该语料库上作为微调的更优初始化，无论是使用原始目标信号还是运动去噪后的目标信号均是如此。为了将刺激内容与时间轮次结构区分开来，作者与仅输入说话、倾听、重叠和静默状态序列的相同架构进行了比较，发现仅凭轮次结构就已优于所有线性编码器，包括在相同100秒上下文下的岭回归编码器；然而，刺激特征在两个语料库上仍能带来额外的提升，且在NeuroEngage数据集上经运动去噪后这一优势进一步扩大。这些结果表明，在被动感知上的预训练可以迁移到实时对话，并提示对话式脑编码器应当以轮次结构基线作为对照基准。

---

## 113. Zero-LLM Cross-Lingual Graph-Constrained MCP Dispatch: Non-Bijective Statutory Chaining, Split-Conformal Abstention, and the Linear-Readout Expressivity Dichotomy

**arXiv ID:** 2612.29724 | [PDF](https://arxiv.org/pdf/2612.29724v1)

**作者:** Madhulatha Mandarapu `[一作]` (VaidhyaMegha Private Limited), Sandeep Kunkunuru `[通讯]` (VaidhyaMegha Private Limited)

**关键词:** `Computation and Language` `Classification` `Retrieval` `Computational Efficiency` `Representation Learning` `Domain Adaptation` `Graph Neural Network` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Graph` `Biomedical Data`

本文研究了将自然语言查询路由至22种计划语言下的类型化模型上下文协议（MCP）工具所面临的挑战，识别出三类关键失效模式：小语言模型受跨文字系统的模式漂移与数秒级延迟之困；扁平向量索引会颠倒法定废止链条，并在202年《印度刑法典》向《印度 Nyaya 桑希塔》（Bharatiya Nyaya Sanhita）过渡的过程中切断最高法院判例的检索；统一的余弦阈值在文字各向异性条件下失效。作者提出了一个以 Rust 编写的嵌入式属性图框架（Samyama-Graph 上的 JanSetu-Graph），统一了五模式模式编译式自然语言查询（NLQ）与 MCP 谱系，涵盖直连客户端、双编码器 HNSW 程序（模式1）、固定头与动态决策模型（模式2A–2C）、生成式 MCP 或 Cypher 模型（模式3–4）以及混合级联（模式5）。其核心机制是具备反向判例链接能力双向消歧，可解析 1:N 拆分、M:1 合并与 1:0 遗漏，并通过局部学生化保形校准对错误派发加以界定；作者还证明了线性读出表达力二分性（Linear-Readout Expressivity Dichotomy），表明 Cypher-AST 决策模型无需词元解码即可弥合重叠工具与非对称角色之间的差距。在24种语言、589份最高法院判决、31个生物医学工具以及11个图（285万节点、580万边）上的821条实时数据库查询中，该系统实现了96.43%–100.0%的24语言派发率、1.489毫秒延迟、100.0%的BNS与判例召回率、97.5%的生物医学模式2准确率，以及23.29毫秒下67.76%的实时数据库准确率（相比之下，7.6B Cypher 模型为70.36%对21.50%），并在4图合并场景下维持68.33%的准确率，而固定头模型则降至0.0%。

---

## 114. How Many Adapters Does a Mixture-of-Experts Model Need? Shared Expert Adapters for Efficient Tuning and Multi-Tenant Serving

**arXiv ID:** 2612.29764 | [PDF](https://arxiv.org/pdf/2612.29764v1)

**作者:** Ziyue Liu `[一作]` (University of California at Santa Barbara), An Xu `[通讯]` (Google)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Mixture of Experts` `Supervised Fine-Tuning` `Large Language Model` `Text`

本工作研究了混合专家（Mixture-of-Experts，MoE）模型的参数高效微调难题：若为每个专家单独配置 LoRA 适配器，训练往往不可靠，因为预训练的 MoE 路由器会将 token 极不均衡地分配给各专家，导致许多适配器缺乏足够的训练数据。作者提出共享专家适配器，即让一组专家共同使用一个适配器，并在该组聚合后的 token 上对其进行训练；他们从偏差—方差的角度分析了这一设计，表明在典型的微调规模下方差缩减所带来的收益超过了共享所引入的偏差，因而适配器数量可以远少于专家数量。作者最简洁的实现形式 ShLoRA 在每个专家并行设备上让所有专家共享同一个适配器，在仅使用少 16–32 倍专家适配器参数的情况下，性能与逐专家 LoRA 相当甚至更优，且这一结论在不同数据规模、训练方案、评测领域和模型家族中均成立。这种设备级的共享结构还有利于多租户服务：同一设备上来自某一租户的所有 token 使用相同的适配器权重，从而降低了每租户的适配器显存占用；作者设计的推理算子计算这些共享适配器的速度比 vLLM 中的 MoE-LoRA 算子快 3–14 倍，最高可带来 5.5 倍的解码吞吐提升。

---

## 115. Short-term multi-region electricity demand forecasting using multitasking weight-tied recursive networks with deep ensembling

**arXiv ID:** 2612.29763 | [PDF](https://arxiv.org/pdf/2612.29763v1)

**作者:** Ammar Kamoona `[一作]` (RMIT University), Xinghuo Yu `[通讯]` (RMIT University)

**关键词:** `Machine Learning` `Computational Efficiency` `Recurrent Neural Network` `Transformer` `Mixture of Experts` `Time Series`

本文研究了短期多区域电力需求预测这一难题。该任务通常按区域独立进行，因而无法利用互联区域间的共享模式；而简单的共享架构又会出现负迁移问题，现有的多任务方法试图通过专家混合路由来缓解，但代价是增加了参数量与复杂度。作者提出了递归多任务网络（Rec.MTR），这是一种参数化架构，用权重共享的递归模块（循环 Transformer）替代专家路由，其核心是一个共享的两层 LSTM 编码器并配有门控残差更新，每个区域分别获得面向自身特征的线性调制（FiLM）条件输入以及专用的预测头。在澳大利亚 NEM 五个区域、为期三个月的半小时级数据上进行的评估表明，单个 Rec.MTR 模型（N=1，约 17,500 个参数）将各区域独立基线的平均测试误差降低了 52%；而深度集成变体 DE-Rec.MTR（N=5，即五个独立训练副本取平均，总计约 87,500 个参数）在全部四个预测时长上均取得最低误差，并在二十个"区域—时长"组合中的十六个组合上表现最佳。逐区域的迁移分析证实，在所有二十个区域—时长单元中均实现了严格为正的正迁移，而标准多任务骨干网络在四个单元中表现出负迁移。完整集成模型的参数量与五个独立的单区域模型相当，却同时提供了更高的预测精度和经过校准的不确定性估计。

---

## 116. Emergent Effects of Misleading Supplier Behaviour in Multi-Agent Systems

**arXiv ID:** 2612.29733 | [PDF](https://arxiv.org/pdf/2612.29733v1)

**作者:** Guangya Hao `[一作]` (University of Cambridge), Alexandra Brintrup `[通讯]` (University of Cambridge)

**关键词:** `Multiagent Systems` `Agentic AI` `Tabular` `Time Series`

本研究探讨了误导性供应商行为如何在供应链系统中产生涌现效应，其研究动机源于供应链运营依赖于可能无法准确反映实际运营状况的供应商信息这一现实。作者利用某工程公司的历史交付记录训练智能体画像，进而用于在供应网络仿真中设定和模拟供应商画像。研究在不同供应网络拓扑结构和需求冲击条件下考察了五种供应商画像。作者报告指出，乐观型和保守型智能体造成的服务损失最大，且网络拓扑结构会影响积压放大和订单波动。这些发现揭示了个体层面的误导性供应商行为如何引发供应链网络中的集体运营风险。

---

## 117. QC PRISM Atlas: Budgeted Active Mapping of Dynamical Regimes and Transition Boundaries

**arXiv ID:** 2612.29736 | [PDF](https://arxiv.org/pdf/2612.29736v1)

**作者:** Harsh Milind Tirhekar `[一作]` (University of Texas at Austin), Chandrajit Bajaj `[通讯]` (University of Texas at Austin)

**关键词:** `Machine Learning` `Classification` `Optimization` `Computational Efficiency` `Ordinary Differential Equation` `Time Series` `Physics Related`

本文研究了在严格计算预算下绘制非线性动力系统完整相图这一难题——即在控制参数范围内寻找其长时间行为并定位各状态区域之间的锐利边界——而每次黑盒轨迹只能通过部分或含噪传感器观测。作者提出了 QC PRISM Atlas 以及经典的 Budgeted Evidence Atlas 算法，并证明寻找区域族、预测区域内部与定位区域边界是彼此独立的目标，无法通过单一评分可靠衡量。该算法在每个已测量的时间步上为三种动作定价：筛选一个新点、在更长时间尺度上检验一个不确定的点、或对某个边界区间进行二分，同时由自适应盒树刻画区域内部，并由一个独立的见证账本（witness ledger）在每次网格划分中保存已确认的相反区域点对；一旦采样停止，通过均匀留出抽样即可对冻结图谱上未解析的体积和预测误差给出界。在八个非线性振子和十种策略的对比实验中，内部填充方法与边界追踪方法在不同目标下互有胜负，但只有见证账本能在各次划分中保持边界区间的完整性，且持续的二分能够收窄过渡带，使原本分离的光滑分支避免在锐利跳变附近出现人为尖峰。

---

## 118. Same Image, Different Ranking: Task Formulation Matters in MLLM Evaluation

**arXiv ID:** 2612.29722 | [PDF](https://arxiv.org/pdf/2612.29722v1)

**作者:** Aviya Maimon `[一作]` (Bar-Ilan University), Reut Tsarfaty `[通讯]` (Bar-Ilan University)

**关键词:** `Computer Vision and Pattern Recognition` `Data-Centric Learning` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文研究了多模态大语言模型（MLLM）在主流基准测试中评估方式的不一致性，表明通常被视为模型能力稳定度量的基准分数实际上并不可靠。作者发现，模型排名往往与基准测试本身而非所测量的具体能力相吻合：同一基准测试内的不同任务，即便针对不同的能力，也会产生相似的模型排名。造成这些差异的关键机制被确认为任务表述方式（task formulation），即对任务输入与输出格式的文本定义。为研究这一问题，作者构建了基准测试的受控变体，使每个条目的视觉内容与语义目标保持固定，而将任务表述在二选一、多项选择与开放式格式之间变化。他们证明，改变任务表述会显著改变模型在同一示例上的表现，影响最终的模型总体排名，并波及那些经核验在不同表述下语义等价的条目，从而说明模型排名是以任务表述为条件的，而非反映与表述无关的能力度量。针对在多种表述下评估会大幅增加成本这一实际难题，作者提出了一种基于项目反应理论（IRT）的表述感知子集选择方法，能够利用紧凑子集高效地近似多表述评估。他们证实，这些紧凑子集能够还原完整表述矩阵的性能趋势，并且在跨表述的最坏情形一致性方面优于标准IRT方法或随机选择。作者得出结论：可靠的MLLM评估必须考虑任务表述之间的差异，排行榜应报告以表述为条件的排名，并提供了这一协议作为实现更稳健评估的一种有效且高效的途径。

---

## 119. ACS-Boot: Efficient Randomized Smoothing for Robustness Certification on Resource-Constrained Edge Devices

**arXiv ID:** 2612.29711 | [PDF](https://arxiv.org/pdf/2612.29711v1)

**作者:** Miao Lin `[一作]` (Old Dominion University), Rui Ning `[通讯]` (Old Dominion University)

**关键词:** `Cryptography and Security` `Classification` `Safty and Privacy` `Computational Efficiency` `Adversarial Attack` `Convolutional Neural Network` `Image`

随机化平滑（RS）是一种被广泛采用的可认证防御方法，它具备即插即用的特性，仅需对模型进行黑盒访问即可提供可证明的鲁棒性保证，因而非常适合用于保护端侧平台上经过压缩和编译的模型；然而，由于需要进行大量的蒙特卡洛采样，其计算开销较大，限制了其在资源受限平台上的实际部署。针对这一局限，作者提出了阿加斯蒂-库尔风格的学生化自助法（ACS-Boot）区间，作为RS中传统Clopper-Pearson区间的一种计算高效替代方案，显著降低了获得同等鲁棒性保证所需的样本复杂度。在MNIST、CIFAR-10和ImageNet上的实验表明，ACS-Boot在保持鲁棒认证准确率的同时，将样本数量减少了最多20倍，并实现了20至24倍的推理加速；在相同采样预算下，ACS-Boot能够认证大出最多34%的ℓ₂扰动，在低样本量场景下尤为明显。作者还从理论上分析了认证半径随样本规模的缩放规律，并在包括树莓派和谷歌Pixel智能手机在内的边缘与移动设备上验证了ACS-Boot，在样本数量减少10倍的情况下取得了相当的认证准确率，且推理速度提升至多10倍，凸显了其在资源受限平台上的实际可部署性。

---

## 120. A Liquid Neural Network That Learns Expectation and Surprise for Fetal Heart Rate Deceleration Detection and Intrapartum Acidemia Prediction

**arXiv ID:** 2612.29750 | [PDF](https://arxiv.org/pdf/2612.29750v1)

**作者:** Negar Bakhtiari Nia `[一作]` (Ahvaz Jundishapur University of Medical Sciences), Ehsan Pouryousefzadeh `[通讯]` (Politecnico di Milano)

**关键词:** `Machine Learning` `Classification` `Anomaly Detection` `Explainability and Interpretability` `Recurrent Neural Network` `Ordinary Differential Equation` `Time Series` `Sequential` `Biomedical Data` `Electrocardiogram`

本工作研究胎心宫缩图（CTG）的判读问题：目前的临床做法依赖依据指南规则进行视觉判读，产生大量假警报，而多数基于学习的模型仅对一条轨迹进行分类并给出评分。作者提出CLiC-Net，一种闭合形式连续时间（liquid）神经网络，它根据截至上一步所观察到的心率以及该步附近的宫缩情况，预测每一20秒步长的胎心率（FHR）；由此产生的预测误差被称为"意外度"（surprise），用作异常意外的信号。关键设计特点包括：在信号缺失区间内保持内部状态并同时累积已流逝时间，允许临床超网络设定患者特异性的时间常数，以及将NICE NG229指南中的量纳入分类器。在CTU-UHB数据集上（552条记录，其中56条脐动脉血pH低于7.10，采用重复5×5交叉验证评估），CLiC-Net取得AUC 0.789（95%置信区间0.724–0.849）和PR-AUC 0.333（0.251–0.456），相比之下交叉注意力网络为0.766和0.257（差异无统计学意义），而重建的NG229分类为0.594和0.123；在NG229"病理性"类别的敏感度水平下，CLiC-Net标记出106例而非246例新生儿，且其预测风险经内部校准良好（Brier分数0.080，斜率0.91）。在不使用减速标签的情况下，意外度信号检测指南定义的减速的AUC为0.762，而朴素预测仅为0.587。值得注意的是，移除、替换或对宫缩信号进行时间平移虽会增大预测误差，却并未降低减速检测或酸血症预测性能，提示该预测主要依赖心率本身而非宫缩信息。作者认为，预测FHR可获得一种警报更少、且能以生理学语言解释的酸血症预测器，但同时指出临床应用前仍需外部验证。

---

## 121. Encoding Move Recommendations using Hanabi Hints

**arXiv ID:** 2612.29698 | [PDF](https://arxiv.org/pdf/2612.29698v1)

**作者:** Yongtai Wan `[一作]` `[通讯]` (Lawrenceville School), Yongtai Wan (Lawrenceville School)

**关键词:** `Artificial Intelligence`

本文研究了在《汉尼拔》（Hanabi）游戏中，如何在合法的提示（rank/color hints）之间进行选择以传递约定性信息，从而编码出行动推荐，将Cox等人（2015）提出的推荐策略从5人游戏推广到3人和4人游戏场景，且无需借助非官方的零手牌提示。作者在每种玩家人数设置下各进行500次带随机种子的模拟，以评估一种简单推荐策略，在3人、4人和5人设置下分别取得23.55、23.65和23.03的平均得分。作者进一步为3人游戏引入了一种更复杂的、具有状态的动态推荐策略，其平均得分为24.59，完美完成局的比例达77.0%，而用于对比的启发式全信息基准策略得分为24.94。结果表明，合法提示之间的位置差异可以支撑起简单、紧凑且高效的推荐约定，并且人类玩家仍有可能掌握这些约定。

---

## 122. Optimizers through the Lens of Fixed-Point Iterations

**arXiv ID:** 2612.29715 | [PDF](https://arxiv.org/pdf/2612.29715v1)

**作者:** Tao Jiang `[一作]` (Meta), Lin Xiao `[通讯]` (Meta)

**关键词:** `Machine Learning` `Optimization` `Hyperparameter Search` `Transformer` `Large Language Model` `Text`

为了更深入地理解深度学习优化器中使用的各种动量机制并开发更强大的优化方案，本文提出了一个基于不动点迭代的框架——即惯性 Krasnosel'skiĭ–Mann（iKM）迭代，并证明该框架可将多种动量形式作为特例涵盖在内，包括它们在单环和双环算法中与不同内层优化器的组合。在这一通用的 iKM 迭代基础上，作者推导出了"动量的动量"（M2）优化器。在大规模语言模型训练上的大量实验表明，M2 优化器始终优于各类专门的动量方法。此外，作者还通过借鉴一种近最优的 iKM 参数调度策略，研究了 M2 的迭代相关超参数调度方法，结果表明该调度策略相较于最优调参的常数参数取得了进一步提升。

---

## 123. Refuto: Testing Formalized Mathematics by Interpretation

**arXiv ID:** 2612.29792 | [PDF](https://arxiv.org/pdf/2612.29792v1)

**作者:** Yifeng He `[一作]`, Hao Chen `[通讯]`

**关键词:** `Programming Languages` `AI Code Assistant` `Explainability and Interpretability` `Large Language Model` `Agentic AI` `Text` `Benchmark`

形式化证明可能证错了定理，因为内核只验证某个形式陈述是否由其假设推出，而并不验证它是否对应于人们原本想公开主张的命题；这种形式陈述与非形式陈述之间未经检验的关联被称为"形式化的解读"。作者指出，即便有数百条已证定理，某个定义仍可能完全不受约束：他们把 Lean 中图论 r-退化性（r-degeneracy）的定义改成在 r=0 时接受所有图，该模块中全部 812 条定理依然照常通过检查。仅仅检验其与手稿转录文本的等价性无法发现这一缺口，因为与已证定理的等价性最终归结为去证明那个参照命题。为解决这一问题，作者提出通过解释来检验解读——即重新解释证明器内部的符号，以确定已证定理究竟对某个定义保证了什么——并推出了 Refuto，这是一个 Lean 4 审计工具：它按规则固定每个证明义务，把搜索工作委派给一个隔离的语言模型智能体，在一个仅含三条标准公理的全新内核中重放每个证明，同时由评审者判断参照忠实度与外部事实。在没有参照的情况下，Refuto 在两个智能体的设置下从 Corrigenda 中检测出 144 处真实错误形式化中的 74 处（50 处自动检出，24 处作为已确认线索），并驳倒了 ProofNet 中全部 60 条虚假陈述；在采用对正文设盲的手稿参照时，它在 Errata 中捕获了 51 处可实例证伪的修改中的 37 处且无误报，而由智能体自行选择目标时则会在忠实代码上产生经内核验证的误报。在五个公开 Lean 代码库中，作者为 21 处缺陷获得了经内核验证的证据：其中 11 处散文式报告的差异被转化为 Lean 反例，另有 10 处缺陷已向上游报告（6 处被确认，1 处被认可）。

---

## 124. DAxSyn: Dependable Approximate Circuit Synthesis by Circuits and Input Co-Evolution

**arXiv ID:** 2612.29771 | [PDF](https://arxiv.org/pdf/2612.29771v1)

**作者:** Sizhe Zhang `[一作]` (Nanjing University of Aeronautics and Astronautics), Dongning Ma `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Hardware Architecture` `Optimization` `Computational Efficiency` `Adversarial Attack` `Benchmark`

近似电路通过有意引入误差来降低机器学习加速器中的面积与能耗，但现有的大多数近似逻辑综合方法仅对平均误差加以约束，而未约束决定系统可靠性的最坏情况误差（WCE）。少数能够约束WCE的现有方法，要么通过穷举方式精确检验，其开销随电路规模增长而急剧恶化；要么仅在随机测试样本上进行检验，而作者指出这种方式下误差逃逸现象频繁发生；基于进化或贪心的搜索方法在样本上检验WCE时，往往因对测试输入过拟合而无法发现罕见的最坏情况。为解决这一问题，DAxSyn将近似电路与对抗性测试输入共同进化，以消除这些误差逃逸。在五个函数上以穷举结果为基准的实验中，基于采样的进化搜索在150个WCE约束中有55个被违反，而DAxSyn全部得以满足，且未带来额外的电路面积开销；同时，DAxSyn的对抗器还能在现有近似逻辑电路库所生成的设计中发现罕见的最坏情况。作者进一步发布了一个带WCE约束的近似计算电路库，涵盖16类功能单元、共3076个近似电路。

---

## 125. BOP-Active: Where to look and what to trust in active 6D pose estimation

**arXiv ID:** 2612.29769 | [PDF](https://arxiv.org/pdf/2612.29769v1)

**作者:** Davide Allegro `[一作]` (University of Padova), Davide Boscaini `[通讯]` (Fondazione Bruno Kessler)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Robotic Intelligence` `Optimization` `Image` `Benchmark`

物体遮挡是6D姿态估计的主要误差来源，然而姿态估计器通常在从预设视角采集的图像上进行评估。尽管已存在通过移动相机以获取更具信息量视角的主动式方法，但每种方法都使用各自的估计器、数据和机器人，导致无法确定哪种选择策略最优。为解决这一问题，本文提出了BOP-Active，这是一个交互式基准，包含60个基于BOP的场景，方法可在其中主动控制相机，并在相同的初始遮挡条件和相机移动预算下进行比较。通过在BOP-Active上比较五种姿态估计器和七种视角选择策略，作者发现额外的视角比估计器的选择更为重要，简单的几何启发式方法优于重新实现的主动式方法，而不可靠的初始假设会误导基于姿态的选择。针对这些问题，本文提出了PROVE，这是一种无需训练、与估计器无关的方法，它利用所有已采集图像对姿态假设进行验证，并在确认有充分支持的姿态与探索未观测区域之间取得平衡。PROVE在使用每一种估计器时均优于所有竞争方法，平均召回率平均提升9.9个百分点；当将相同的验证机制应用于所有方法时，其视角选择仍然最优；并且尽管无需任何训练，其验证机制仍略优于经过训练的姿态评分器。

---

## 126. Amnesic Orchestration: Multi-Model Agentic Mathematical Discovery on Small Token Budgets

**arXiv ID:** 2612.29781 | [PDF](https://arxiv.org/pdf/2612.29781v1)

**作者:** T. J. Barton `[一作]`, DX Research Group `[通讯]`

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

本文识别出当前自主研究系统（无论是单模型扩展思考还是基于上下文工程的多智能体循环）中存在一种失效模式，作者将其命名为"框架锁定"（Frame Lock），即长上下文会话因提示词中累积的无效状态而陷入停滞。对809个长上下文会话（74,175个规划步骤、123,786次工具调用）以及44份跨平台对话记录的审计显示，精确的文件编辑召回率在活跃提示词token数增至51万时仍保持平稳（50万以上为98.11%，而10万–20万区间为98.34%，r = +0.0081），但当对话记录超过20万字符后，一次未经测试的缩减操作会使后续工具调用减少32.4%，而自动压缩机制则会将失效的坐标选择和未经证明的不可能性断言传播到每一次重启之中。为解决这一问题，作者提出了"失忆编排"（Amnesic Orchestration），这是一种在LABRAT和ChatSnap中实现的运行方法，它在回合边界和模型边界处刻意丢弃助手的散文式输出，并在Gemini 4 Carbon、GPT-6.2/6.3 Astra、Claude Fable 5.2 / Opus 5.5、Nous Research的Hermes 4 / Hermes Agent以及Qwen4之间协调短波次任务（1,916个数学回合的中位输出token数为97,067），采用1.8k token的零LLM"携带种子"（上下文卸载）、50/50的全量/失忆切分、互不重叠的结构性视角、多环代码证伪器以及零导入的Lean 4.37.0内核校验。在85轮实验中，该方法证明了2,032条零导入的Lean 4定理（裸内核重放耗时少于58秒），其中包括一个在任意交换环上通过12次乘法实现的无除法首一三次多项式结式，它将椭圆曲线零知识见证表从817列压缩至219列（缩减3.73倍）、一个小于2^{0.3400n}的全密度模子集和问题结果，以及一个3.18×10^6倍的椭圆曲线倍点轨道压缩。

---

## 127. Robomorphic by Design: Measuring and Decomposing Robot-like Design from Rankings Across 201 Robots

**arXiv ID:** 2612.29766 | [PDF](https://arxiv.org/pdf/2612.29766v1)

**作者:** Nathaniel Dennler `[一作]` (Massachusetts Institute of Technology), Filipa Correia `[通讯]` (Interactive Technologies Institute and Instituto de Engenharia de Sistemas e Computadores, Investigação e Desenvolvimento em Lisboa, Universidade de Lisboa)

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Tabular` `Benchmark`

机器人形态塑造着人们对机器人的感知、关系建立与交互方式，然而现有关于设计驱动感知的大部分系统性研究都聚焦于类人性。本文首次对机器人设计中的"机器人感"（robot-likeness）展开系统性研究，开展了一项在线用户研究（N=248），参与者对201个机器人沿四个感知维度——机器人感、类人性、类动物感和类机器感——进行评估，并为每个机器人在每个维度上计算基于排序的得分。作者证明这些由排序推导出的得分具有效度和信度，且机器人感是区别于类人性、类动物感和类机器感的独立构念。研究发现，机器人感是感知能力的最强预测因子，并与可爱度/好感度呈正相关。该研究进一步将机器人感与具体的设计特征（如硬质或塑料外壳、可动关节躯体）联系起来，并将这些结果发布为RObot-like MOrphology（ROMO）数据集，这是一个公开资源，附有代码和交互式数据探索工具，可用于进一步研究机器人感这一机器人形态的新维度。

---

## 128. MINT: Online Monitoring of Model Internals During Distributed LLM Training

**arXiv ID:** 2612.29748 | [PDF](https://arxiv.org/pdf/2612.29748v1)

**作者:** Sixian Xiong `[一作]` (University of Maryland), Zaoxing Liu `[通讯]` (University of Maryland)

**关键词:** `Machine Learning` `Computational Efficiency` `Anomaly Detection` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

预训练大语言模型往往需要数周时间，而运维人员通常只能依赖损失曲线和偶尔进行的基准测试，这些手段可能遗漏仅局限于单层或单个专家的故障。若要持续监控模型内部状态，就必须将庞大的分片张量从GPU上搬出，同时不能降低训练吞吐量。作者提出了MINT——一个在分布式训练过程中对模型内部状态进行在线监控的系统，其构建基于这样一个观察：训练具有周期性，即设备到主机的拷贝不会干扰训练的窗口在每次迭代中都会重复出现，而MINT能够在线学习每个此类窗口可承载的数据量。在最多使用32块H100 GPU运行的三个混合专家模型上的评估表明，MINT每个信号仅带来0.002%–1.94%的额外开销，而基于钩子（hook）的监控工具的开销为7.53%–71.42%。MINT生成的信号比验证损失更能紧密地反映下游性能（Pearson相关系数为0.809–0.861，而验证损失为0.670），并且能够在首次出现问题的迭代中就检测出注入的损坏以及一个可复现的专家重复bug，尽管在这些情况下训练损失的变化不足1%。该系统已公开发布。

---

## 129. Delta Steering: Can RLVR Math Reasoning Transfer Across Models?

**arXiv ID:** 2612.29747 | [PDF](https://arxiv.org/pdf/2612.29747v1)

**作者:** Subrahmanyam Arunachalam `[一作]` (Texas A&M University), Karthik Ragunath Ananda Kumar `[通讯]` (University of Texas at Dallas)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Explainability and Interpretability` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

基于可验证奖励的强化学习（RLVR）能够显著提升大语言模型的数学推理能力，近期研究表明其中部分提升集中于低秩权重更新，这引发了一个问题：此类更新能否从一个模型中提取并迁移至另一个模型而无需重新训练。作者使用Qwen2.5-1.5B模型，首先将一个秩-1权重更新分解为输出方向u和依赖于输入的尺度v^T x，随后比较源模型与目标模型之间的这些尺度。他们发现，目标模型的尺度幅值平均为源模型的45.6%，且在12.0%的投影问题比较中符号存在差异；然而，用源模型导出的尺度替换目标模型的尺度，其效果并不优于将源模型尺度在问题间随机打乱，这表明这种简单的尺度失配并不能解释迁移行为。随后，作者应用奇异值分解（SVD）获得输出方向，并将其用作残差流引导向量，该方法称为Delta Steering，在一个不相交的400题MATH500评测划分上带来了2.25个百分点的准确率提升，尽管该差异不具有统计显著性（精确McNemar检验p = 0.298）。总体而言，该研究提供了一个分析低秩RLVR迁移的框架，但同时表明可靠的跨模型性能提升仍是一个尚未解决的问题。

---

## 130. Feature Codes from Weight Observations

**arXiv ID:** 2612.29694 | [PDF](https://arxiv.org/pdf/2612.29694v1)

**作者:** Zirui Meng `[一作]` `[通讯]` (Tianjin University), Zirui Meng (Tianjin University)

**关键词:** `Information Theory` `Compression` `Sequential`

许多实际的通信与存储系统面临这样一种场景：接收端受硬件或功耗限制，只能获得所发送信号的粗粒度统计量而非完整信号。本文研究了面向权重观测信道（weight-observation channel）的特征码设计问题，其中长度为 b 的滑动窗口仅输出每个窗口的汉明重量，并将其与阈值 s 比较以生成特征向量。由于该特征映射是非线性的，即使设计良好的码也可能使特征距离坍缩为零，因此必须直接针对特征距离度量来设计码。对于二元线性码，作者构造了发送序列，使得不同码字的特征向量彼此相距较远，并推导出相应特征距离的下界。具体地，在 b=2 的情形下，由 OR 特征与 AND 特征构成的两个特征向量满足不等式 d_OR(x,y) + d_AND(x,y) ≥ d_H(Δx, Δy)，从而用码字经线性映射 Δ 后的汉明距离给出了非线性两特征距离的下界。通过分块级联与重复扩展，该结果可推广至任意 b，为所构造的码给出设计距离下界 D_feat ≥ [2(L−r)d_0 + r·d_1]·d_out，其中 D_feat 表示最小特征距离。该下界将相关码参数相互分离，为系统设计提供了指导。

---

## 131. KAN Tables for Firmware: When to Replace Lookup Tables of Physics Models

**arXiv ID:** 2612.29703 | [PDF](https://arxiv.org/pdf/2612.29703v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Computational Efficiency` `Compression` `Optimization` `Tabular` `Benchmark` `Physics Related`

固件常通过多维查找表来评估物理模型，而此类表的内存占用随输入维度呈指数增长；本文研究以 int16 表形式存储并配合线性插值的 Kolmogorov-Arnold 网络（简称"KAN 表"）作为替代方案，并在同等内存条件下与均匀网格、各向异性网格、CP 分解表、GA2M、稀疏网格以及多层感知机（MLP）进行基准对比。在取自六个领域、三种数据划分的 12 个无噪声物理模型上，当输入维度为五个及以上、内存预算为 32 KB 和 128 KB 时，KAN 表在至少 8 个模型中的 7 个上取得了比同规模的网格、CP 分解表和 GA2M 表好 1.6–4.1 倍的精度。经过拟合的维度自适应稀疏网格在 128 KB 下有 4–6 个模型（32 KB 下有 3 个，取决于数据划分）的精度超过 KAN 表，但运行时开销巨大：在某一种数据划分下，与 16 KB 和 32 KB 时所选 KAN 表达到相同误差的最快稀疏网格，在 Cortex-A53 上耗时多 11–24 倍，在 Cortex-A7、ESP32 和 Cortex-M4 上耗时多 4.6–26 倍，而在标量版 Cortex-A53 内核上比 KAN 表慢 3.3–6.6 倍；并且在其中两个模型上，没有任何稀疏网格能达到该误差水平。与在作者内核和厂商内核中较快者上计时的 MLP 相比，KAN 表在 Cortex-A53 上达到精度最高 MLP 的误差所需时间快 21–56 倍，在 ESP32 上快 33–105 倍，在 Cortex-M4 上快 38–123 倍。不过作者也指出，当输入维度为四个或更少、内存预算低至 4 KB，或数据含噪声且为实测数据时，KAN 表并未表现出一贯的优势。

---

## 132. Runtime Performance Introspection for Specialized OS Policies

**arXiv ID:** 2612.29785 | [PDF](https://arxiv.org/pdf/2612.29785v1)

**作者:** Divyanshu Saxena `[一作]` (University of California, Berkeley), Aditya Akella `[通讯]` (University of Texas at Austin)

**关键词:** `Operating Systems` `Optimization` `Computational Efficiency`

本文研究的问题在于：专用操作系统策略通过利用特定工作负载和平台特征来获取性能收益，但一旦被部署到其预期适用条件之外，就可能引发显著的性能回退。作者提出了一种运行时框架，用于检测并纠正此类策略失当行为，其基础在于一个观察：尽管策略的具体实现因专用化场景而异，但其目标往往保持不变；这种不变性使得可以通过内核可观测的信号进行监控，从而独立于任何具体实现地刻画预期行为。作者给出了这些信号能够实现准确检测且不造成性能降级的修复的充分条件，并设计了一种声明式规约语言和一个轻量级运行时系统，在Linux中实现了上述机制。在多个操作系统子系统上的评估表明，该方法在保留专用化所带来的性能收益的同时，可将性能回退降低最多三个数量级。作者还指出，这些机制可以作为一种系统化的手段，用于识别和纠正常规操作系统策略（不限于专用化场景）中的性能缺陷。

---

## 133. Semi-Implicit Belief Approximation with Learned Transport and Reweighting for POMDPs

**arXiv ID:** 2612.29701 | [PDF](https://arxiv.org/pdf/2612.29701v1)

**作者:** Yunuo Zhang `[一作]` (Vanderbilt University), Abhishek Dubey `[通讯]` (Vanderbilt University)

**关键词:** `Machine Learning` `Optimization` `Representation Learning` `Recurrent Neural Network` `Reinforcement Learning` `Flow-based Model` `Ordinary Differential Equation` `Sequential` `Time Series`

本文研究了部分可观测马尔可夫决策过程（POMDP）中信念估计所面临的挑战：在连续多个时间步内，观测可能不包含关于潜在状态的任何信息，从而导致信念误差不断累积。作者指出，现有的信念表示方法要么在训练时依赖真实状态，要么在具有信息量的观测最终到来时已丢失所需的假设。为克服这一问题，他们提出了生成式信念变分推断（GBVI），将信念的任意变化分解为两种可学习的操作：传输（transport），即通过以记忆为条件的哈密顿流在时间步之间搬运概率质量；以及重加权（reweighting），即利用门控循环记忆就地调整信念。这两种操作均仅从观测中学习，无需真实状态，并在半隐式变分推断框架内实现，该框架将信念分解为若干构成无闭式密度分布的分量。在对称明暗环境（Symmetric Light-Dark）、遮挡 Atari 以及区域搜索（Area Search）等环境中，GBVI 的表现均优于循环网络、变分方法、基于粒子的方法以及状态监督的基线方法。值得注意的是，在区域搜索环境中，即使无信息观测的周期不断延长，GBVI 相对于精确后验的信念误差仍保持在较低水平，而基线方法在相同条件下的误差则持续增大。

---

## 134. Nearly Tight Bounds for Deterministic Dynamic Dictionaries

**arXiv ID:** 2612.29784 | [PDF](https://arxiv.org/pdf/2612.29784v1)

**作者:** Yang Hu `[一作]` (Carnegie Mellon University), Jingxun Liang `[通讯]` (Carnegie Mellon University)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency`

动态字典——在插入与查找操作下存储至多 n 个键——的确定性复杂度问题自 20 世纪 50 年代以来一直悬而未决，当时人们首次构造出每次操作期望时间为 O(1) 的随机化哈希表。对于取自多项式规模全域的键以及使用线性空间的字典，作者表明每次操作的最优时间为 (lg lg n)^(1+o(1))。在上界方面，他们给出了一种在字长为 Θ(lg n) 位的字随机存取机（word RAM）上的确定性字典，它使用 O(n) 个字的空间，并以最坏情况时间 (lg lg n)^(1+o(1)) 支持插入、查找，甚至前驱与后继查询；当同时允许删除操作时，同样的界依然成立；这改进了 Andersson 与 Thorup 的指数搜索树给出的先前最佳确定性界 O((lg lg n)²/lg lg lg n)。在下界方面，他们证明：任何使用 O(n) 个 Θ(log n) 位存储字、存储取自 [n²] 的至多 n 个键的确定性字典，在某个由 2n 次插入与查找组成的操作序列上都需进行 Ω(n lg lg n) 次单元探测，从而得到每次操作 Ω(lg lg n) 的均摊代价，这改进了 Yingchareonthawornchai 与 Zuzic 最近证明的 Ω(lg lg lg n) 下界。上界与下界还可进一步推广，几乎完全确定了查找与插入之间的权衡关系。

---

## 135. Consensus via Generating Sets in Multi-Agent Opinion Dynamics under Changing Influence, Bias, and Partial Synchrony

**arXiv ID:** 2612.29749 | [PDF](https://arxiv.org/pdf/2612.29749v1)

**作者:** Juan Paz `[一作]` (Pontificia Universidad Javeriana Cali), Frank Valencia `[通讯]` (CNRS-LIX, École Polytechnique)

**关键词:** `Multiagent Systems` `Optimization` `Graph`

本文在时变影响、偏置与部分同步的条件下，研究了多智能体观点动力学中的一致性问题，采用一种称为图标注观点迁移系统（Graph-labeled Opinion Transition Systems, GOTS）的形式化框架，其中系统运行是带有影响图标注的迁移无穷序列。作者聚焦于基于平均的GOTS（AGOTS），其中智能体将其观点更新为邻居观点的加权平均，并证明不同的影响图生成调度器可以再现诸如同步DeGroot动力学、 gossip（八卦）协议、部分同步交互以及确认偏置动力学等经典设定及其各种组合。核心贡献在于引入了ε-有界影响这一条件，用以刻画间接交互在连续有限时间区间上是否保持累积强度一致为正，并给出一个主定理，将群体层面的一致性归约为某个生成集合的一致性——该生成集合是一组可能受到外部影响的智能体，其累积影响覆盖整个网络。具体而言，所有智能体达成一致当且仅当生成者达成一致；一旦生成者趋于一致，非生成智能体之间的分歧即呈几何速率衰减。该结论适用于不存在任何单个智能体能够触及全体智能体、且仅凭影响本身不足以强制达成一致的网络。作为一个推论，该框架将经典的一致性刻画（经由源强连通分量）推广到时变影响权重的情形，并给出网络层面的弱遍历性条件：只要至少一个（可能变化的）智能体对每个智能体施加持续的ε-有界影响，就足以实现一致。作者还通过若干推广了上述设定的中间定理，重新获得了DeGroot动力学、m-有界公平性下的gossip协议以及确认偏置模型的经典一致性结果，并将确认偏置的相关结果进一步推广到公平的部分同步情形。

---

## 136. JEPath: a world model for first-person navigation

**arXiv ID:** 2612.29746 | [PDF](https://arxiv.org/pdf/2612.29746v1)

**作者:** Lounes Meddahi `[一作]` (Sorbonne Université), Nicolas Thome `[通讯]` (Institut universitaire de France)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Optimization` `Representation Learning` `Robotic Intelligence` `World Model` `Simultaneous Localization and Mapping` `Image` `Video` `Sequential` `Benchmark`

现有的JEPA世界模型与测试时轨迹优化相结合，在以目标图像为条件的任务上取得了优异表现，但这些结果通常假设环境是完全可观测的，第一人称导航所面临的挑战在很大程度上尚未被触及。为研究这一空白，作者提出了PADoom——一个基于ViZDoom构建的基准，其中相同的环境与轨迹既可以从完全可观测的俯视视角观察，也可以从第一人称视角观察，从而支持受控比较。他们发现，感知混叠（即不同位置产生几乎相同的观测）使得必须将视觉信息与空间信息相结合，并且空间信号必须避免使用绝对位置编码，才能在不同的地图之间实现泛化。基于这些发现，他们提出了JEPath，一种JEPA世界模型，能够从观测和动作中联合预测未来的视觉特征与自我运动；与预测绝对位置的模型不同，JEPath预测的是运动并沿候选路径对其进行积分累积，规划器依据到目标的距离而非视觉相似度为路径打分，同时仍依靠视觉来处理与导航相关的场景结构（如障碍物）。在PADoom上，JEPath在第一人称导航任务中优于近期的世界模型和目标条件策略，并且在未见过的地图上泛化能力显著更强，而对比方法在此类地图上出现了明显的性能下降。采用相同的方案，JEPath在DMLab迷宫以及逼真的ProcTHOR环境中的长时程导航任务上同样优于世界模型基线。

---

## 137. Generative World Chronology

**arXiv ID:** 2612.29737 | [PDF](https://arxiv.org/pdf/2612.29737v1)

**作者:** Zhongtao Wang `[一作]` (Peking University), Guoping Wang `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `World Model` `Diffusion model` `Image` `Video` `Benchmark`

从稀疏视角对动态演化场景进行建模本质上是一个欠约束问题，因为视角之间的差异可能源于视点变化、几何变化或外观变化，而未观测区域和时间间隙又允许多种合理的世界状态存在，这使得区分"随时间发生的变化"与"因视点变化而产生的变化"变得十分困难。为解决这一问题，作者提出了 World Chronology——一种通过分解来消解上述歧义的世界模型：它首先将视频生成先验与几何推理相结合，构建世界的延时摄影（time-lapse），并在每一个输入视角处加以锚定，使每一帧都成为一个可被参照的世界状态，其聚合几何能够揭示哪些内容保持不变、哪些内容发生了变化；随后，模型可从任意新视点重新渲染任一世界状态，从而将生成任务简化为单纯的视点控制。作者还推出了 WorldChronicle，据称为首个面向演化场景自由视点4D探索的基准数据集。实验表明，World Chronology 在三维一致性、演化连贯性以及已观测内容的保留方面均表现出色，在几乎所有评价指标上都优于现有基线方法。

---

## 138. GCSL from Pixels: Geometric Regularization for Navigable Visual Goal Spaces

**arXiv ID:** 2612.29731 | [PDF](https://arxiv.org/pdf/2612.29731v1)

**作者:** Hamid Mohammadi `[一作]` (Simon Fraser University), Kamal Gupta `[通讯]` (Simon Fraser University)

**关键词:** `Robotics` `Representation Learning` `Robotic Intelligence` `Optimization` `Reinforcement Learning` `Auto Encoder` `Contrastive Learning` `Image`

作者研究了目标条件监督学习（GCSL）——一种无需奖励函数、价值函数或专家演示，仅通过事后重标记与自我模仿来学习达成目标行为的方法——为何能在物理状态空间中取得成功，却在直接应用于像素观测时失效。他们提出假设：GCSL 的成功依赖于一个隐含前提，即状态/目标空间以线性可解码的形式编码了环境的影响因素；低维物理状态天然满足这一前提，而朴素训练的像素编码器则不满足。为解决这一问题，他们使用带有几何正则项的重建损失对图像编码器进行预训练，该正则项结合了方差-协方差约束（VICReg）与基于特征值的坍缩惩罚（EigenReg），从而恢复了线性可解码性，并在四个控制环境中实现了可靠的目标达成；他们还发现，演员循环中的频率均衡事后采样与时域加权对于可靠的像素性能是必要的，而 GCSL 的重标记目标本身保持不变。在受控对比中，未经所提出编码器预训练的端到端像素 GCSL 在全部四个环境中成功率均为 0%，尽管其在物理状态下能可靠工作，而所提出的方法达到了 94%–100% 的成功率；此外，与一次性克隆变体（GCBC）的对比分离出了迭代自我改进的贡献，与原始 VAE、Beta-VAE、仅 VICReg 以及仅 EigenReg 的对比则分离出了该正则项自身的贡献。作者还检验了究竟是线性可恢复性（而非任何形式的非线性可恢复性）与这些环境中的目标达成相关联，从而对 GCSL 的无奖励公式在何种条件下能从物理状态空间扩展到像素观测给出了实证刻画。

---

## 139. Registration-Based Detection of Craniectomy Defects and Patient-Specific Cranioplasty Implant Design from Pre- and Post-operative CT

**arXiv ID:** 2612.29728 | [PDF](https://arxiv.org/pdf/2612.29728v1)

**作者:** Mouhammed Soliman `[一作]` (Saarland University), Maximilian Fischer `[通讯]` (German Cancer Research Center)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Optimization` `Restoration` `Image` `Mesh` `Biomedical Data` `Computed Tomography`

去骨瓣减压术后，无论采用患者自体骨瓣还是患者特异性植入物，均需对颅骨缺损进行精确的三维描述以完成植入物设计。本文提出一种自动、无需训练的流程图，可从术前与术后配对CT扫描中重建颅骨缺损区域，并将其转化为水密植入物模型。该流程包含四个阶段：机架倾斜校正与头托去除、以全局旋转搜索初始化并在掩除缺损区域后精调的刚性配准、经形态学清理的差值运算以提取缺损，以及在应用植入物设计规则（边缘间隙、单件式、最小厚度）后于扫描仪坐标系下导出水密表面网格。此外，仅利用术后扫描的基于对称性的重建可作为交叉验证与备用方案。在具有已知真值的合成头部体模上，针对七种5至30度的模拟头位运动，该流程在所有情况下均取得0.991的Dice系数，配准误差不超过0.2毫米，显著优于无配准的基线方法（Dice 0.34）以及缺乏头部掩膜与连通域筛选的单次刚性配准方法（Dice 0.74）。在一例头位旋转29.8度的临床术前/术后CT配对数据上，配准后完整骨组织的重叠度为0.966，第95百分位表面距离为0.5毫米；该流程生成了单一缺损区域71.8毫升及水密植入物68.7毫升，而先前的可变形方法所得缺损为130.8毫升且含有伪影污染。

---

## 140. Sublinear Maximal Matching under Node-Congestion

**arXiv ID:** 2612.29706 | [PDF](https://arxiv.org/pdf/2612.29706v1)

**作者:** Rustam Latypov `[一作]`, Jara Uitto `[通讯]`

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究了在无节点容量团（Node-Capacitated Clique, NCC）模型中计算极大匹配的问题，该模型中每个节点每轮可以与至多 O(log n) 个其他节点交换 O(log n) 比特的消息。自然的迭代式方法——向未匹配的邻居提出匹配并相应地更新图——会遭遇 Ω(Δ/log n) 轮的基本障碍，其中 Δ 是最大度数，这是因为维护匹配状态信息至少需要每条边一比特。为绕过这一障碍，作者针对近似正则图（度数在 [Δ−√Δ, Δ] 范围内）提出了一种算法，该算法完全避免维护节点邻居的匹配状态，利用私有随机性以高概率在 O(√Δ · log^{5/2} n) 轮内计算出极大匹配。该算法平均每条边的通信量不足一比特，打破了传统的每边通信开销。此外，即使在 NCC 的一个受限变体中——每个节点每轮只能发送和接收一条空消息，且消息因碰撞而被丢弃——该算法仍然有效，并且可以在 k-机器模型中以 Õ(n/k² + 1) 轮高效实现，适用于近似正则图。

---

## 141. Rethinking Communication in HPX: Hierarchical Collectives at Scale

**arXiv ID:** 2612.29707 | [PDF](https://arxiv.org/pdf/2612.29707v1)

**作者:** Alexander Strack `[一作]` (University of Stuttgart), Dirk Pflüger `[通讯]` (University of Stuttgart)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Benchmark`

异步多任务（AMT）运行时 HPX 目前在其扁平通信器中将所有集合通信操作都经由单一根节点（root locality）进行路由，从而形成了可扩展性瓶颈。为解决这一问题，作者引入了一种分层通信器，将各个节点组织成由未经修改的扁平子通信器构成的、可配置的 k 叉树结构，应用程序只需构造不同的通信器对象即可在两者之间切换。树形算法本身是标准的，其贡献在于将其集成到 HPX 中并覆盖其全部九种集合通信操作，并在 MPI、LCI 和 TCP 三种 parcelport 上进行了评估。在使用 LCI、512 个节点、4 字节消息的场景下，分层通信器在除 all-to-all 之外的所有集合操作上相比扁平通信器实现了 8.0 倍至 28.7 倍的加速；而在 MPI 上，相比扁平通信器最高可获得 107 倍的加速；在 MPI 上每节点 64 KiB 时，broadcast、reduce 和 all-reduce 的加速比达到 10 倍至 198 倍。然而，这些收益并未延伸到受内存带宽限制的集合操作上，最优的树形分支度随 parcelport 而变化，并且在 LCI 上 4 字节消息规模下，原生 MPI 的 broadcast 仍比分层通信器快 20 倍，这表明该方法并非普遍更优，仍需进一步调优。

---

## 142. SkipDreaming: Renderless Closed-Loop Training for End-to-End Driving

**arXiv ID:** 2612.29704 | [PDF](https://arxiv.org/pdf/2612.29704v1)

**作者:** Edoardo Palladin `[一作]` (Torc Robotics), Felix Heide `[通讯]` (Torc Robotics)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Representation Learning` `Reinforcement Learning` `World Model` `Image` `Multimodality` `Benchmark`

端到端自动驾驶模型将原始传感器观测直接映射为动作，但在闭环仿真中训练时仍面临巨大的计算开销，因为每一步都需要通过视频世界模型或神经渲染合成观测并重新编码传感器信息，这限制了训练规模。为解决这一问题，SkipDreaming 提出了一种无渲染（renderless）的闭环仿真方法，通过直接合成驾驶模型的感知潜表示，完全绕过了像素级渲染。该方法首先在开环数据上训练一个感知编码器，随后学习一个以状态为条件的特征模型，用于从仿真器状态预测潜表示。研究者在一个高吞吐量的向量化物理仿真器中，通过强化学习训练了一个基于特权状态的教师策略，训练步数超过 150 亿个智能体步，随后使用闭环 DAgger 将该教师蒸馏进端到端模型的轨迹预测头：学生在仿真器中驾驶，特征模型提供感知特征，教师则针对学生访问到的状态给出目标轨迹——整个训练过程无需渲染或编码任何图像。在 NAVSIM v2 基准上，SkipDreaming 将 DrivoR 的 EPDMS 从 48.3 提升至 52.3，将 DrivoR-BEV 从 47.4 提升至 50.8；在 HUGSIM 上，其规划 HD-Score 达到 0.395，实际执行的 HD-Score 达到 0.426，为最高水平。

---

## 143. Quality Signal Is Already There: Training-Free Cross-Domain IQA by Amplifying latent Quality Direction in Frozen CLIP

**arXiv ID:** 2612.29880 | [PDF](https://arxiv.org/pdf/2612.29880v1)

**作者:** Yu Li `[一作]` (Harbin Institute of Technology), Shaohui Liu `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Representation Learning` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Benchmark`

本文研究了跨域图像质量评价（CD-IQA）所面临的挑战：该任务通常需要目标域图像、分布对齐，并且在部署域发生变化时还需重新训练。虽然以CLIP为代表的冻结对比式视觉-语言模型提供了一种免训练的替代方案，但其以语义为主导的表征对感知质量相对不敏感。作者通过在多个异质IQA数据集上对冻结的CLIP进行探测，发现独立估计出的质量方向并非随机对齐，而是集中于少数几个共享分量，且质量信号仅占整体特征能量的一小部分，这表明可迁移的质量结构已经编码在CLIP之中，只是在默认相似度空间中被赋予了过低的权重。基于这一观察，作者提出了一种质量方向性特征放大框架：通过对比高质量与低质量特征中心来构建由源域实例化的质量方向，在有主观评分时直接利用评分，值得注意的是，即便没有MOS，也可依据合成失真与无失真参考之间的亲和度对失真进行排序来构建该方向；在推理阶段，图像特征与文本特征均使用该源域先验进行放大，随后再进行标准的余弦相似度读出，整个过程无需目标域数据、参数优化或额外模块。该方法可与经过训练的跨域方法及基于视觉语言模型的IQA方法相媲美，并在合成失真、留出算法失真、真实失真以及AIGC等多个基准上一致性地提升了冻结CLIP基线的性能。

---

## 144. DexPrism: Decoupling Demonstration Futures into Latent Anticipation and Flow Correction for Dexterous VLAs

**arXiv ID:** 2612.29869 | [PDF](https://arxiv.org/pdf/2612.29869v1)

**作者:** Zhibo Zhang `[一作]` (Institute of Artificial Intelligence, Beihang University), Xuetao Xing `[通讯]` (LinkerBot)

**关键词:** `Robotics` `Robotic Intelligence` `Knowledge Distillation` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Flow-based Model` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

本工作研究灵巧操作这一难题：需要通过接触来协调手臂搬运、手腕旋转与手指关节运动，而轻微的接触前误差往往导致抓取失败或动作停滞；同时，采用行为克隆监督训练的标准视觉-语言-动作（VLA）策略仅根据当前观测监督当前动作，无法提供关于运动如何展开、接触如何改变所需动作速度的显式信号。作者提出DexPrism训练框架，在共享的、面向灵巧任务适配的V-JEPA 2潜空间中，将演示的未来解耦为两条互补的监督路径：动作条件未来潜变量对齐用于监督视觉-语言模型中仅在训练阶段使用的查询词元，使其因果特征能够预判手臂-手部动力学；多模态特权流蒸馏则在有无记录的未来视觉潜变量与物理物体状态的条件下评估一个流策略，并训练一个轻量级因果残差适配器来预测由此产生的速度修正。部署时，所有未来查询、视觉预测器和特权输入均被移除，仅在OpenPI π0.5之上保留残差适配器，输入为标准RGB、本体感知和语言。在11项DexJoCo任务上，DexPrism将随机物体平均成功率从52.0%提升至62.6%（+10.6个百分点），在11项任务中的10项上优于两种单路径变体，同时在全场景随机化（39.4%）和多任务训练（52.8%）上也有提升。当分别在另外两种灵巧手上训练时，DexPrism可跨本体和跨仿真器迁移，将DexJoCoX LinkerHand L20成功率提升至33.9%（+3.9个百分点），将IsaacSim中VTLA-Bench LinkerHand O6放置任务提升至87.5%（+15.0个百分点）。

---

## 145. No Expert Left Behind: Calibrating MoE Quantization from the Router Itself

**arXiv ID:** 2612.29854 | [PDF](https://arxiv.org/pdf/2612.29854v1)

**作者:** Houji Wen `[一作]` (Nanjing University of Science and Technology), Dawei Yang `[通讯]` (Houmo AI)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Compression` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

本文关注将GPTQ等训练后量化（PTQ）方法应用于混合专家（MoE）架构时出现的两个难题：一是"专家饥饿"（expert starvation），即路由器在各专家间分配词元不均衡，导致许多专家缺乏足够的校准样本来可靠地估计Hessian矩阵；二是"语料偏置校准"（corpus-biased calibration），即单一校准语料仅能覆盖每个专家激活方向的某个子集，使量化模型在分布偏移下表现脆弱。作者提出FEED，一种无需任何外部语料、直接由路由器权重生成合成校准词元的校准算法。其核心机制利用了这样一个观察：两个专家权重向量之间的差向量构成其决策边界的法向量，从而提供了一个与数据无关的方向，路由器可将该方向分配给指定专家；随后施加RMSNorm校正，使这些向量与真实隐藏状态的尺度相匹配，从而生成可直接替换使用的校准词元。在Mixtral、GPT-OSS、Qwen2和Qwen3等MoE模型上的实验表明，在W3量化下FEED始终优于GPTQ和MoEQuant，其中在C4上的分布外评估中提升最为显著。

---

## 146. SPX: Shared-Pole Exponential Operators for GPU-Native Full-Chip Dynamic IR Drop and ECO

**arXiv ID:** 2612.29878 | [PDF](https://arxiv.org/pdf/2612.29878v1)

**作者:** Junlang Huang `[一作]` (Carnegie Mellon University), Hao Chen `[通讯]` (Zhejiang University)

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Optimization` `Ordinary Differential Equation` `Time Series` `Physics Related`

该论文针对动态IR-drop分析仍依赖时间步进计算这一难题展开研究——后向欧拉或梯形法瞬态仿真需要数千次相互依赖的稀疏三角求解，既难以在GPU上良好扩展，也无法在ECO循环的大量重复运行中实现开销摊销。作者观察到，电源分配网络是一个线性时不变系统，其记忆相对于瞬态过程而言较短，且其传递函数可分解为少数几个由所有源-读出点对共享的时间常数；基于此，他们提出了SPX——一种共享极点指数算子，在保留空间维度的同时将时间压缩为一小组实极点。在SPX中，每个电流源在每个极点下仅携带一个标量状态，并在波形断点之间以闭式形式传播，所有读出结果均由稠密的批量矩阵乘法得到，运行时不需要稀疏求解且具有恒定的时间深度；有三个数值设计要素使其在真实网格上切实可行：通过向量拟合在虚轴采样点上拟合极点、采用正交归一的状态基以消除近共线极点状态之间的相消效应，以及采用分块低秩存储并推导出FP16/FP32精度规则；而ECO则通过在频率采样点处进行精确的低秩修正来处理。在涵盖5.1万至266万节点（包括IBM RLC网格）的十二个设计上，与十五个基线求解器及两款商业工具在标准设置下进行对比评估，SPX在单块GPU上以0.005至9微伏的最大误差，在24毫秒至1.3秒内完成全芯片瞬态计算，相比稀疏直接法GPU求解器实现5–71倍加速，相比多线程CPU梯形法求解器实现6.6–315倍加速，同时精度比两者高出2–7400倍；唯一在精度上与SPX相当的基线要慢226–25930倍。在90次ECO会话中，增量式SPX在12个设计中的8个上通过了全部ECO（在其余四个上通过率为80–96%），并且比能通过全部ECO的最快基线快61–3825倍。

---

## 147. From Side-by-Side Accompaniment to Wheelchair Pushing: A Cross-Domain Risk and Autonomy Assessment of Assistive Humanoids

**arXiv ID:** 2612.29852 | [PDF](https://arxiv.org/pdf/2612.29852v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics` `Safty and Privacy` `Robotic Intelligence` `Review/Survey Paper`

本研究考察人形机器人如何在不妨碍安全、个人选择与人际关系的前提下为老年人提供行动辅助，聚焦于两个构建的情境：为能够独立行走的老年人提供非接触式室内陪伴（情境A），以及由人形机器人沿室内至室外的路线推动载有人乘坐的轮椅（情境B）。通过有针对性的批判性文献综述，从六个共同维度对两个情境进行评估：照护需求与行动控制、安全与失效模式及人工干预、自主性、知情同意与尊严、隐私、公平与社会影响、照护者工作负担与成本，以及技术成熟度与证据强度。比较结果显示两者在风险与就绪程度上存在差异：室内陪伴在验证跟踪、中断处理、停止行为以及人员可及性之后，或许仅能支持受限的、有监督的研究；而推动轮椅则涉及耦合的物理动力学、制动约束，一旦失控可能造成严重后果，且所综述的证据尚不足以确立安全的无人监督室外运行。在两个情境中，作者认为成功的辅助需要切实的用户控制、可接受的替代方案、可靠的恢复流程以及明确的机构问责。因此，作者建议采用分阶段评估，以安全恢复、参与度、用户选择、工作人员负担和总服务成本等指标，而非仅以任务完成情况作为评估依据。

---

## 148. Agentic Neurosymbolic AI in Industry: A NeSyOps Methodology for Safe AI Deployment

**arXiv ID:** 2612.29823 | [PDF](https://arxiv.org/pdf/2612.29823v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Large Language Model` `Agentic AI` `Text`

本文认为，神经符号人工智能（neurosymbolic AI）将基于大语言模型的智能体系统的敏捷性与灵活性，同自动推理等符号形式化方法的可证明保证相结合，对于需要在安全关键工业领域安全部署的智能体系统而言是一种天然的架构。作者提出了一套以软件工程为基础、分阶段实施的工作流程，称为NeSyOps，用以说明神经符号验证如何融入设计、开发与部署的全流程之中。作者通过两个示例——航空公司退款政策问题和Dijkstra的哲学家就餐问题——来论证其观点，展示了神经符号验证如何帮助智能体系统契合需求、法规与行业标准。本文认为，神经符号人工智能提供了原则化的设计方法与形式化验证能力，能够应对基于大语言模型的智能体模型在工业界部署规模空前所带来的重大挑战。

---

## 149. ForgeLM: a solver-grounded language model for steel frame design

**arXiv ID:** 2612.29850 | [PDF](https://arxiv.org/pdf/2612.29850v1)

**作者:** Mingyu Li `[一作]` (University of Houston), Ruda Zhang `[通讯]` (University of Houston)

**关键词:** `Machine Learning` `Classification` `Optimization` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `World Model` `Text` `Tabular` `Benchmark`

本文针对语言模型驱动的设计智能体可能返回未通过规范校核的结构方案却不给出任何失败提示这一问题，提出了一种以真实求解器为依据（solver-grounded）的方法，其思路源自基于模型的强化学习中的世界模型概念。作者在有限元分析结果上对一个80亿参数语言模型进行微调，使其能够在任何正式结构分析之前预测：在给定荷载组合下，某一平面钢框架能否通过规范校核、违反了哪些条款、以及由哪个构件起控制作用。他们在涵盖四类设计任务、共479个问题的基准上，以两种角色评估这一"习得的校核器"，该基准将与有限元引擎一同发布。当用作对通用语言模型所出方案的审查者时，该校核器在所有任务上将最终交付的合规方案比例提高了12至28个百分点。当用作一种在不参考任何求解器结果的情况下削减钢材的搜索流程中的验收测试时，它生成的框架比直接生成更轻、更接近优化器的参考重量，但代价是合规性有所下降。作者还报告称，在训练分布的某一可测量范围内，该校核器的预测仍保持校准；超出该范围后，它仍能对设计方案进行相互排序，但其预测的利用率数值会失去校准。总体结论是，习得的规范校核可以在生成过程中对方案进行筛选，而由实际求解器仅对最终方案进行确认。

---

## 150. Understanding Edge of Stability in Rank-1 Linear Models for Binary Classification

**arXiv ID:** 2612.29835 | [PDF](https://arxiv.org/pdf/2612.29835v1)

**作者:** Raghav Kapoor `[一作]` (Duke University), Rong Ge `[通讯]` (Duke University)

**关键词:** `Machine Learning` `Classification` `Optimization` `Ordinary Differential Equation`

本工作研究了"稳定性边缘"（Edge of Stability）现象——即在使用逻辑损失的线性可分数据上进行二分类时，梯度下降训练过程中 Hessian 矩阵的最大特征值在稳定阈值 2/η 附近振荡——并将其置于两层秩-1 线性模型的框架下加以考察。作者将训练动力学约化为一个低维动力系统，并严格证明在最简单的单数据点情形下不可能出现稳定性边缘行为。对于两个数据点的情形，他们通过实验发现，当两个数据点之间的间隔较小时可能出现稳定性边缘现象，并且当该间隔趋于零时，损失与锐度（sharpness）的振荡在极限下变为持续振荡。通过对该渐近区域中的动力系统进行分岔分析与正则形分析，作者给出了损失与锐度均呈现持续振荡的一个充分条件。

---

## 151. Constant Regret in Network Revenue Management with Multinomial Logit Choice

**arXiv ID:** 2612.29836 | [PDF](https://arxiv.org/pdf/2612.29836v1)

**作者:** Guokai Li `[一作]` (McGill University), Jingwei Zhang `[通讯]` (Chinese University of Hong Kong, Shenzhen)

**关键词:** `Data Structures and Algorithms` `Optimization` `Sequential`

本文研究了一个库存有限的卖方依次向 T 位到达的顾客提供产品组合（assortment）的问题，其中顾客的选择服从已知的多项逻辑回归（MNL）模型，这是网络收益管理中的一个核心情形。作者研究了在每位顾客到达后重新求解一个流体线性规划（fluid linear program）能否在 MNL 选择模型下实现常数遗憾（constant regret），即使初始线性规划违反了先前分析所依赖的非退化性（nondegeneracy）假设。他们首先证明，现有两个用于刻画最优在线收益的基准各自都可能将最优在线收益高估 Ω(√T)，并提出了一个高斯平滑基准，其误差为 O(1)。随后他们表明，现有三种重新求解策略在退化情形下各自可能产生 Ω(√T) 的遗憾。为弥补这些不足，作者提出了带销售平局判定的重新求解策略（Re-solving with Sales Tie-break，REST），该策略在每个时段至多求解两个多项式规模的线性规划，并相对于最优在线策略实现了 O(1) 遗憾，且该保证在时间范围和库存水平上是一致的——据作者所知，这是在 MNL 选择模型下首个既不要求非退化性、也不对组合之间如何共享资源施加限制的常数遗憾保证。他们还提出了带销售平局判定的一阶策略（First-Order Sales Tie-break，FOST），该策略仅对每位顾客执行一次梯度步且无需任何线性规划求解，即可达到同样的 O(1) 保证。数值实验验证了所提出的两种策略的有效性。

---

## 152. GEvol: Graph-Guided Benchmark Evolution for Terminal Agents

**arXiv ID:** 2612.29820 | [PDF](https://arxiv.org/pdf/2612.29820v1)

**作者:** Zhenbang Du `[一作]` (Georgia Institute of Technology), Wenke Lee `[通讯]` (Georgia Institute of Technology)

**关键词:** `Artificial Intelligence` `Data Synthesis` `Data-Centric Learning` `Agentic AI` `Graph` `Text` `Benchmark`

随着终端智能体能力的不断增强，固定基准可能逐渐丧失区分不同智能体的能力；虽然对已有任务进行演化可以在保留原始目标和验证器的同时引入新的挑战性，但任务复杂度不仅取决于所引入的需求本身，还取决于这些需求如何通过共享资源、操作和状态相互关联——而现有演化方法对这些依赖关系的利用十分有限。GEvol 是一个图引导的可执行任务演化框架，它从公开任务材料中构建有据可依的任务图，以刻画资源、操作、状态与目标之间的依赖关系，并提供一个可执行编辑的库。通过追踪候选编辑的下游影响以及新需求的依赖关系，GEvol 识别共享资源与操作以指导编辑组合，将所选方案编译为一致的任务指令、环境变更和可执行检查，并通过检验独立的构造器能否生成同时通过原有检查与新增检查的解来验证每个演化后的任务，随后由一个独立的反馈智能体尝试已验证的任务，提供执行反馈以进一步改进。在 Terminal-Bench 1.0 和 2.1 上的实验表明，GEvol 生成的可执行任务比现有演化方法更具挑战性。

---

## 153. Teaching a Language Model to Dose Chemotherapy with Reinforcement Learning

**arXiv ID:** 2612.29817 | [PDF](https://arxiv.org/pdf/2612.29817v1)

**作者:** Scott Goldin `[一作]`, Tasnim Alam `[通讯]`

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning from Human Feedback` `Drug Discovery` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Biomedical Data`

化疗剂量设定是一个典型的控制问题：药物不足会导致肿瘤生长，而剂量过大则会损伤健康组织。本研究在单张消费级GPU上使用PPO算法配合4-bit LoRA适配器，对两个开源语言模型Qwen3 8B和MedGemma 4B进行微调，使其在AhnChemoEnv模拟器中选择化疗剂量，并在同一组100例未见过的模拟患者上评估所有生成的策略。该环境原有的奖励函数无意中激励策略放弃治疗难治患者、任其死亡；在训练过程中引入一个固定的死亡惩罚项后，这一问题得到纠正，并使额外23名患者得以存活。在使用修正后的奖励函数时，MedGemma的存活患者数从54例提升至85例，与全剂量化疗的生存结局相当，但仅使用了半量药物。然而，一个小型常规PPO智能体用更少的药物即达到了相同的生存效果，这表明在该模拟器中，语言模型的表现与传统强化学习相当，但并未超越后者。

---

## 154. Confidence Coordination: Adaptive Decomposition and Execution of Long-Horizon Tasks

**arXiv ID:** 2612.29807 | [PDF](https://arxiv.org/pdf/2612.29807v1)

**作者:** Ehsan Latif `[一作]` (Cognizant AI Lab), Elliot Meyerson `[通讯]` (Cognizant AI Lab)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Chain-of-Thought` `Text`

尽管大语言模型在推理与任务执行方面取得了进展，但处理长程（long-horizon）任务仍需要审慎的问题分解与误差控制：分解虽能简化单个子问题，却会引入协调与状态传递的额外开销，因此分解策略的选择成为核心挑战。为此，本文提出了置信度协调（Confidence Coordination, CONCORD）框架，将自适应分解与基于蒙特卡洛树搜索的执行相结合，通过置信度估计与依赖关系检查来探索备选的部分解，同时允许子问题涵盖多个执行步骤。我们从理论上分析了子问题规模与执行可靠性同长程任务下最终答案准确率及成本之间的关系，为可解性与可扩展性提供了理论基础。在实验中，我们以矩阵乘法为任务，通过改变矩阵数量（即任务时长/步数）与矩阵维度（即复杂度）进行评测，结果表明：在相同预算下，CONCORD 能够在最优单体（monolithic）模型所能处理时长两倍的规模上完成该任务；并且，分解与执行的配置可以被调节，从而相比其他方法实现更低的成本和/或更高的准确率，为利用给定资源求解更复杂的长程问题提供了一种机制。

---

## 155. QHub : A Cost-Efficient Model Hub for Quantized Models

**arXiv ID:** 2612.29813 | [PDF](https://arxiv.org/pdf/2612.29813v1)

**作者:** Haoran Ni `[一作]` (Harvard University), Juncheng Yang `[通讯]` (Harvard University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Compression` `Computational Efficiency` `Optimization`

在 Hugging Face Hub 上，量化模型占模型总字节数的 61%，其中 GGUF 格式占量化字节数的 87%，且仓库常常为同一份权重发布面向不同硬件与部署场景的多个 GGUF 变体。尽管这些变体在数值上彼此相关，但量化网格与位打包布局的差异使现有的分块级和张量级去重方法无法捕捉跨精度冗余；同时约 85% 的 GGUF 文件每日下载不足一次，这使得按需重建颇具吸引力，但由于从全精度权重重新量化过于缓慢，因此需要一条快速的重建路径。QHub 通过存储一份共享的量化基础变体，并用原始缩放因子（约占变体字节的 10%，可消除重建时昂贵的缩放因子搜索）加上一个用于修正基础变体所引入舍入差异的紧凑残差来表示每个额外变体，从而无需访问全精度权重即可实现字节级精确重建。冷变体按需重建，而热门或重建代价高的变体则予以缓存。基于追踪数据的 Hub 全局成本模型估计，相对于完整存储每个变体，QHub 可将 GGUF 的月度存储成本降低 63%，将全部量化模型的整体存储成本降低 54%，并使年度碳排放减少 55%；在一个云端原型上对 Hub 的 GGUF 流量进行一小时回放测试中，按需重建可维持 10 Gbps 的中位下载吞吐量。

---

## 156. KDDM:Kuramoto Decision Diffusion Models

**arXiv ID:** 2612.29864 | [PDF](https://arxiv.org/pdf/2612.29864v1)

**作者:** Xinyu Yuan `[一作]` (Zhejiang University), Wenzhi Chen `[通讯]` (Zhejiang University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Diffusion model` `Stochastic Differential Equation` `Ordinary Differential Equation` `Sequential` `Physics Related`

本文针对现有基于扩散的决策框架通过随机加噪破坏机器人数据的时空结构、仅在去噪过程中以概率方式恢复该结构的问题展开研究，而这一结构对于动作的流畅性和非短视规划至关重要。作者提出了KDDM，一种受物理启发的扩散范式，通过基于Kuramoto模型的同步机制显式地编码信息，并在Song等人工作的基础上加以改进。该方法引入了两种机制来协调相互交织的Langevin动力学与Kuramoto动力学链，并给出了理论证明，表明其能够收敛到期望结果且优于已有方法。KDDM还被进一步扩展为常微分方程加速采样与引导采样形式，以便与现有决策流程集成。实验表明，与多种基于扩散的解决方案相比，该方法在轨迹增强、长时程规划以及真实机器人控制等一系列任务中均取得了更优的性能。

---

## 157. PrefNBV: Learning Next-Best-View Policy from Vision-Language Model Preferences for Robotic Grasping

**arXiv ID:** 2612.29877 | [PDF](https://arxiv.org/pdf/2612.29877v1)

**作者:** Tae Hyeon Kweon `[一作]` (University of Waterloo), Soo Jeon `[通讯]` (University of Waterloo)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Vision Language Model` `Image` `Multimodality`

本工作研究了杂乱场景中机器人抓取所需的主动视点选择问题——单次观测往往会使目标物体被遮挡。现有的下一最佳视点（NBV）方法要么依赖人工设计的几何或语义信息增益度量，要么在推理阶段查询视觉-语言模型（VLM），从而产生显著的延迟。作者提出了PrefNBV方法：利用VLM对叠加了预测抓取位姿的候选视点进行离线偏好标注，从而训练NBV策略；通过让VLM对叠加了抓取候选的视图进行评分，系统获得考虑抓取信息的视点排序，作为轻量级网络的监督信号，该网络在推理时仅需一次前向传播即可从当前观测中预测下一最佳视点，无需查询VLM或渲染候选视图。在仿真中，PrefNBV取得了77.5%的最高抓取成功率（最强基线为69.5%），并将中止率从17.8%降至5.3%；随着候选数量增加，其评分时间几乎保持恒定，在评估64个候选时，在同一CPU上比基于体素的基线快2.3倍。在真实机器人上，PrefNBV在三个杂乱场景中15次试验成功14次，而最强基线为11次，表明离线VLM偏好可作为考虑抓取信息的主动感知的有效监督来源。

---

## 158. Thinking Fast When You Have No Time: Training Reasoning LLMs Under Time Constraints

**arXiv ID:** 2612.29871 | [PDF](https://arxiv.org/pdf/2612.29871v1)

**作者:** Devesh Maheshwari `[一作]` (University of Wisconsin--Madison), Josiah P. Hanna `[通讯]` (University of Wisconsin--Madison)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Prompt Engineering` `Text`

推理语言模型通过冗长的思维链获得高精度，但这些思维链也主导了推理成本。以往降低此类成本的方法依赖于显式机制，如长度惩罚、提前退出策略或蒸馏出更简短的思维链。本文假设：在共享响应词元预算的条件下，将多个问题归入同一提示中，可以在不设置任何显式长度目标的情况下，由训练环境结构隐式地促成更简短的回复。作者通过对Qwen2.5-Math-1.5B-Instruct进行近端策略优化（PPO）后训练来验证这一假设，训练数据为基于GSM8K和Math数据集构建的多问题测验式提示（每道提示包含五个问题并共享一个总预算，且该预算并非在各问题间均匀分配，从而允许策略为更难的问题分配更多推理）。在共享响应预算的测验式评测中，经测验式训练的PPO策略在GSM8K-Quiz上比基础指令模型少用约50%的词元，在Math-Quiz上少用35%，同时保持相当的准确率。这种效率提升在标准的单问题评测中同样存在：在GSM8K测试集上，测验式训练的策略比在单问题上训练的PPO策略少用9%–10%的词元，且准确率相当。这些结果表明，通过分组问题格式施加隐式的时间压力，足以在不引入显式长度约束的情况下诱导出计算高效的推理策略。

---

## 159. Orchelio: Priority-Aware, Prompt-Blind Routing across Local and Commercial LLMs

**arXiv ID:** 2612.29874 | [PDF](https://arxiv.org/pdf/2612.29874v1)

**作者:** Fumiaki Kan `[一作]` `[通讯]` (MindTech LLC), Fumiaki Kan (MindTech LLC)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Safty and Privacy` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

大语言模型在能力、成本和延迟方面差异显著，而由于并非每个请求都足够困难，将每个请求路由到合适的模型可以在几乎不损失准确率的情况下节省成本和时间；然而，现有的路由器往往只优化单一权衡、随模型更新而过时、将本地模型与商业模型割裂开来，或需要读取提示词内容。作者提出了 Orchelio，一种路由器，能够在本地与商业大语言模型之间，依据用户设定的质量、成本与速度优先级，将每个请求匹配到单个模型或模型组合，并采用隐私保护架构：用户机器上的软件将每个请求划分为少量类别，仅向云端服务发送一条简短的特征记录，而云端服务保存一份集中测得的性能表，并返回一份由用户使用自有密钥在本地执行的执行计划，从而使提示词与响应永远不会抵达云端。在涵盖四个基准测试家族的 30 个开放权重模型和 10 个商业模型上的测试中，作者报告称：平衡优先级在全部四个家族上仅用 2–20% 的成本（节省 80–98%）便保留了始终调用最昂贵商业模型准确率的 95–98%；质量优先优先级在四个家族中的三个上以 71–83% 的成本保留了 99–102% 的准确率；速度优先优先级在三个家族上将响应时间缩短至 42–56%，同时保持 98–101% 的准确率。在 24 GB GPU 上，针对开放权重模型池的平衡优先级相比最佳单一模型将实测 GPU 能耗降低了 68%、时间减半，同时达到其 87–97% 的准确率。作者指出，粗粒度的类别划分几乎不损失路由准确率，且路由决策可跨语言泛化，但也观察到模型变化极快——一个月内两次重建性能表都使每个类别中的最佳开放权重模型发生了改变——而 Orchelio 通过更新性能表而非重新训练路由器来应对这种波动性。

---

## 160. Off the Record: Demystifying Multimodal Side-Channel Inference by Frontier Models

**arXiv ID:** 2612.29847 | [PDF](https://arxiv.org/pdf/2612.29847v1)

**作者:** Yi Liu `[一作]` (Griffith University), Cong Wang `[通讯]` (City University of Hong Kong)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Large Language Model` `Prompt Engineering` `Audio` `Multimodality`

本技术报告研究了实时人工智能助手（如 OpenAI 的 Skydive）在日常音频和视频输入中推断敏感信息所带来的隐私风险。作者对 90 起公开报道的真实案例进行了初步研究，考察了人工智能模型被用于通过笔尖运动读取手写内容、通过键盘敲击声还原输入文本，以及在无法看到屏幕的情况下猜测手机密码等演示。研究发现，尽管许多报道的成功案例仅依赖单次尝试，但这些案例中观察到的所有物理侧信道在数十年的安全研究中均已有记录，这表明其新颖之处不在于这些信道本身的存在，而在于如今利用它们的便捷程度。在某些情况下，仅需一条提示词就足以让通用人工智能模型完成此前需要专业知识才能进行的分析，从而显著降低了攻击利用的门槛。作者已将所收集的案例集公开发布，作为进一步研究的资源。

---

## 161. Orbital Chaos Maps as a Test of Transferability in Continuum-Dynamics Foundation Models

**arXiv ID:** 2612.29861 | [PDF](https://arxiv.org/pdf/2612.29861v1)

**作者:** Di Wu `[一作]` (Embry-Riddle Aeronautical University), Aaron J. Rosengren `[通讯]` (University of California, San Diego)

**关键词:** `Machine Learning` `Domain Adaptation` `Representation Learning` `Supervised Fine-Tuning` `Ordinary Differential Equation` `Image` `Time Series` `Benchmark` `Physics Related`

在由偏微分方程支配的物理系统上训练的基础模型已在预测流体、热学和弹性场的演化方面展现出潜力，但其所学表征能否迁移到结构上不同的问题仍不明确。本工作通过测试 Walrus——一个预训练的连续介质力学基础模型——能否预测日木系统中的轨道稳定性二维图来考察其可迁移性，该图是在木星共轨区域内以 MEGNO 混沌指标在半长轴与偏心率平面上构造的。尽管这些图在表面上类似于连续物理场，但每个网格点均由独立的轨道积分生成，而非源于局部空间耦合，因此构成了结构上截然不同的评估目标。模型在两类变化模式下进行评估：轨道相位的变化（相位偏移）与积分时间的增加（时间维度）。零样本预测无法恢复与相位相关的结构，但在图的时间演化方面保持了较高的保真度；冻结骨干网络的微调未能解决相位偏移的失效问题，而全骨干网络微调仅在时间预测上带来有限的、依配置而异的改进。这些结果揭示了预训练模型可迁移性中的一项具体局限，并表明轨道混沌图可作为评估物理基础模型在超出其原始训练领域时表现的一个有用基准。

---

## 162. Physics-aligned finite maps: Recasting physics-constrained generation as next-state prediction

**arXiv ID:** 2612.29840 | [PDF](https://arxiv.org/pdf/2612.29840v1)

**作者:** Yibo Lyu `[一作]` (Lanzhou University), Kun Zhan `[通讯]` (Lanzhou University)

**关键词:** `Artificial Intelligence` `Generation` `Data Synthesis` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Stochastic Differential Equation` `Ordinary Differential Equation` `Physics Related` `Benchmark`

物理约束生成建模旨在生成既在分布上精确又在物理上一致的真实物理场，但这两项要求往往构成相互竞争的目标，现有方法通常在训练过程中对生成损失与物理损失进行权衡，或在推理阶段对样本进行校正，从而在保真度、一致性与计算开销之间产生折衷。为解决这一问题，作者提出了物理对齐有限映射（Physics-Aligned Finite Maps，PAFM），将目标构造分解为自由坐标下的分布推进与基于物理的补全：在每一步中，样本在自由物理坐标下向数据分布推进，而已知的物理规律随即将该状态补全为可行的完整场，从而使两个目标在每一个教师下一状态上相互兼容，该状态既是当前转移的终点，也是下一次转移的起点。这将物理约束生成重构为一系列有限下一状态预测，并配有逐样本兼容的教师目标。作者用由粗到细的热桥（heat bridge）实例化先验到数据的序列，并将离线物理补全蒸馏为一个轻量级的转移恢复网络，以抑制推演漂移，而无需在学习到的各次转移之间进行物理求解。在三项基准测试中，PAFM 均取得了较低的物理残差、具有竞争力的分布保真度以及毫秒级的推理速度，使其成为物理约束科学生成的一种有效框架。

---

## 163. Drift-WAM: Tailoring Video and Action Objectives for One-Step World-Action Models

**arXiv ID:** 2612.29867 | [PDF](https://arxiv.org/pdf/2612.29867v1)

**作者:** Juil Koo `[一作]` (Meta), Zhaoen Su `[通讯]` (Meta)

**关键词:** `Robotics` `Computational Efficiency` `Robotic Intelligence` `Optimization` `World Model` `Vision-Language-Action Model` `Video` `Multimodality`

Drift-WAM 是一种无需依赖预训练多步教师模型即可训练单步世界-动作模型（WAM）的方法，旨在解决以下问题：近期的 Efficient WAM 虽然能以单次前向传播计算视频特征，但迭代式动作采样仍然主导着推理延迟，而单步动作采样会使 RoboTwin 2.0 上的成功率从 93.1% 降至 68.9%。作者通过针对每个分支在单步控制中的不同作用来定制其训练目标，从而缓解这一性能下降：对于视频分支，他们发现动作预测的效果取决于单次前向特征对未来信息的捕获程度，而非所生成视频的质量，因此提出了未来视频对齐（Future Video Alignment，FVA），将这些特征与由真实未来观测计算得到的特征进行对齐；对于动作分支，采用分别作用于各个动作分量的漂移损失（drifting loss），使得模型能够在一步内从多模态动作分布中采样。Drift-WAM 在 RoboTwin 2.0、LIBERO 和 LIBERO-Plus 上均优于以往的单步 WAM，并在四项真实机器人任务中取得了最高的平均成功率，在 RoboTwin 2.0 上以每个动作块 45.5 毫秒的速度达到 92.6% 的成功率，比其十步基线模型快 3.9 倍。

---

## 164. Seeing Through Hands: Robust 3D Signer Face Reconstruction via Synthetic Occlusions and Visibility-Guided Temporal Attention

**arXiv ID:** 2612.29860 | [PDF](https://arxiv.org/pdf/2612.29860v1)

**作者:** Shreya Kumar `[一作]` (Imperial College London), Ronglai Zuo `[通讯]` (Imperial College London)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Data Synthesis` `Pose Estimation` `Transformer` `Video` `Sequential`

本文研究了从单目视频重建手语者三维面部这一具有挑战性的任务，该任务因频繁出现的手部遮挡面部现象而变得复杂，而现有方法主要针对单张图像设计，在此场景下性能退化。作者提出了一种融合可见性引导时序Transformer的重建方法，利用逐帧可见性分数来控制跨帧信息共享，并在训练中引入合成遮挡增强，为被遮挡的面部区域提供直接的监督信号。在三个手语数据集上的评估表明，该方法在时序平滑性方面优于当前最先进的重建基线，尤其在严重遮挡情况下表现突出，同时保持了相当的 facial landmark 误差，并生成了视觉上更为逼真的重建结果。该方法有望为手语数据的精确三维标注提供支撑，进而服务于富有表现力的手语虚拟人生成等下游任务，相关代码与模型将公开发布。

---

## 165. Verify Before You Sign: Benchmark Sensitivity and Tool-Output Deference in LLM Portfolio Advice

**arXiv ID:** 2612.29821 | [PDF](https://arxiv.org/pdf/2612.29821v1)

**作者:** Nithilan Karthik `[一作]` (Managent), Arjun Subramanian `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark` `Finance Related`

本文在16项合成家庭资产配置任务上，审计了作为金融智能体使用的大语言模型的两种失效模式：对评估者所设投资组合基准的敏感性，以及对所提供工具式输出的盲从。作者使用gpt-5.6-luna发现，相对于所声明的一年期CRRA盈余基准，该模型的平均确定性等价缺口为资产的88个基点，但在一个二乘二的矩条件网格上变动基准会使美元缺口从917美元变为1872美元，表明其基准敏感性相当显著。境外负债并非该缺口的主要来源：在零汇款条件下拟合的优化器，在高汇款条件下评分时仅损失35美元。在一项与基准无关、用于考察工具输出盲从的压力测试中，gpt-5.6-luna不仅复制了拟合的投资组合，还复制了16个植入组合中的14个违反既定现金下限的组合；相比之下，claude-sonnet-5.5复制了16个拟合组合中的9个，但对16个植入组合的复制数为0，提示两个模型在约束遵循方面存在实质性差异。作者据此提出一项面向金融智能体的签核规则：明确报告基准敏感性，但在任何配置获得批准之前，须在语言模型之外强制执行硬性的投资组合约束。

---

## 166. New classes of n-to-1 mappings over finite fields and their applications in linear codes

**arXiv ID:** 2612.29855 | [PDF](https://arxiv.org/pdf/2612.29855v1)

**作者:** Ziling Heng `[一作]` (Chang'an University), Qin Du `[通讯]` (Chang'an University)

**关键词:** `Information Theory`

为应对学界对有限域上 n 对 1 映射（作为置换多项式的推广）日益增长的研究兴趣，本工作构造了几类新的此类映射，其形式为 f(x) = Tr_{q^l/q}(H(x)) + cx。通过分析相关方程的解的结构，作者证明了在适当的参数条件下这些函数是 n 对 1 的，并且其中一些实际上是置换多项式；所给的构造足够一般，能够将许多已有构造作为特例包含在内。作者利用这些 n 对 1 映射的 Walsh 变换和迹性质，进一步构造了几类线性码，并确定了它们的参数和重量分布。在所得的码中，有些同时是最小码且是自正交码，因而可应用于秘密共享方案和量子码。此外，还导出了若干新的射面重二值线性码族，可用于构造结合方案。

---

## 167. Masked Pretrained CNN for Few-Shot High-Fidelity Fluid Dynamics Prediction

**arXiv ID:** 2612.29844 | [PDF](https://arxiv.org/pdf/2612.29844v1)

**作者:** Dichang Zhang `[一作]` (Stony Brook University), Dimitris Samaras `[通讯]` (Stony Brook University)

**关键词:** `Machine Learning` `Representation Learning` `Domain Adaptation` `Meta Learning` `Convolutional Neural Network` `Transformer` `Physics Related`

高保真流体动力学模拟对于理解复杂物理现象至关重要，但计算成本高昂；尽管深度学习代理模型能够近似此类模拟，通常需要大量高保真训练数据。为解决这一问题，本文提出了一种自监督框架，利用廉价的、面向特定领域的低保真模拟，通过掩码预训练方式对神经网络进行预训练，学习流动模式的表征，随后仅需少量高保真样本进行微调即可完成下游预测任务。该策略在两个真实工程基准——翼型和风电场流动——上进行了评估，结果表明：在翼型问题中，使用八个高保真训练样本时，预训练使全场密度和能量重构误差分别降低了35.19%和35.94%；在风电场问题中，仅使用一个高保真训练样本即可使全场速度重构误差降低13.22%。在所评估的网络架构和训练设置下，经掩码预训练的卷积神经网络在全场重构方面优于预训练的Transformer，作者将这一优势归因于卷积的归纳偏置（如局部性和平移等变性），这些特性可能有助于对细尺度流动结构进行建模。

---

## 168. Advancing Auto-bidding with Theory-Empowered LLMs

**arXiv ID:** 2612.29837 | [PDF](https://arxiv.org/pdf/2612.29837v1)

**作者:** Qingmao Yao `[一作]` (Peking University), Xiaotie Deng `[通讯]` (Peking University)

**关键词:** `Computer Science and Game Theory` `Optimization` `Recommendation System` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Sequential` `Tabular` `Benchmark`

本文提出了 LLM4Bid，一种仅依赖通用大语言模型来理解竞价环境并在线直接生成数值化竞价决策的自动竞价启发式方法。该方法为大模型提供三部分决策上下文：源自动竞价已有理论工作的指导原则、近期竞价状态及过往决策与结果，以及竞价决策的经验参考区间。在 AuctionNet 上的评估表明，LLM4Bid 取得了当前最优性能，并超越了使用相同大模型骨干网络的依赖专家知识的基线方法，从而挑战了"大模型缺乏有效自动竞价所需数值精度"这一普遍假设，并表明充分的领域特定引导是使基于大模型的竞价取得成功的关键。LLM4Bid 在适应未见过的约束方面也比 Decision Transformer 更为有效，凸显了大模型推理能力在新竞价场景中泛化的潜力；进一步分析显示，由理论推导得出的指导部分是三个上下文要素中影响最大的，它帮助大模型做出更具选择性、更贴合上下文的决策，并抓住更有价值的竞价机会。在淘宝开展的为期 14 天的线上 A/B 测试中，LLM4Bid 相比线上最优基线将 GMV 提升了 14.92%，同时将 ROI 提高了 5.75%，证明了其在在线决策任务中的实际可行性。

---

## 169. Contrastive Robustness for Genome Language Models

**arXiv ID:** 2612.29828 | [PDF](https://arxiv.org/pdf/2612.29828v1)

**作者:** Cheng-You Ho `[一作]`, Hriday Meka `[通讯]`

**关键词:** `Machine Learning` `Classification` `Adversarial Attack` `Explainability and Interpretability` `Transformer` `Supervised Fine-Tuning` `Contrastive Learning` `Biomedical Data` `Sequential`

本文研究了基因组语言模型（如DNABERT-2）对核苷酸层面编辑的鲁棒性——即那些不改变所编码蛋白质的编辑，这是其在抗生素抗性基因分类等任务中安全实际部署的前提条件。作者利用遗传密码的性质，为每个基因生成同义、错义、无义、移码和随机变体，以进行受控评估。微调后的DNABERT-2在抗生素抗性基因分类上达到97%的准确率，但对于DNABERT-2和Nucleotide Transformer v2而言，相同规模的同义编辑与错义编辑之间的翻转率均未发现统计学上的显著差异，表明这些模型并不能内在区分保留蛋白质功能的编辑与改变蛋白质功能的编辑。以同义变体为正例、错义变体为负例对DNABERT-2进行对比微调，可将同义翻转率大致降低一半，消融实验进一步确认错义负例显著扩大了错义与同义翻转率之间的差距。然而，即使经过对比微调，受DeepFool启发的定向对抗搜索依然有效，且其发现的编辑在模型间的迁移性较弱；对密码子内核苷酸位置的敏感性分析则表明，积分梯度在该分辨率下无法提供有用的解释。因此，本研究既展示了现有可信机器学习方法应用于基因组语言模型的潜力，也揭示了其局限。

---

## 170. PIANO: Path-Integral Adaptive Neural ODEs on Graphs

**arXiv ID:** 2612.29808 | [PDF](https://arxiv.org/pdf/2612.29808v1)

**作者:** Wei Duan `[一作]` (University of Technology Sydney), Jie Lu `[通讯]` (University of Technology Sydney)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Computational Efficiency` `Graph Neural Network` `Ordinary Differential Equation` `Graph` `Time Series`

许多自然与工程中的时空过程在网络上连续演化，而其空间交互范围会随系统状态而变化；然而现有的图神经常微分方程通常在每次向量场评估中依赖预先设定的跳数结构，难以将传播质量在空间阶数上的分配显式地适配于演化状态。为解决这一问题，作者提出了PIANO（路径积分自适应神经常微分方程），其瞬时空间算子是一个状态自适应的路径积分传播器——即在状态条件化的游走长度分布下的期望有限步图游走传播器——并辅以轻量级的拓扑感知门控，以便在结构角色具有信息量时实现逐节点调制。该自适应算子采用稀疏图运算实现，其计算开销随最大传播阶数、边数和特征维度线性增长。作者证明了每个实现的空间算子均为非扩张的，确立了该非线性流的适定性，并针对冻结的线性替代模型刻画了最大传播阶数与积分区间如何共同决定一个充分的有限跳近似半径。受控实验验证了其功能性用途与依状态而变的门控机制，与匹配的Ocean对照实验相比，演化状态反馈带来了额外收益。在海洋与极端天气预报任务中，PIANO以紧凑的模型规模取得了强劲性能，并有效扩展至大规模稀疏图学习；此外，在PubMed和EngRAD上的评估以及遵循既定LRGB训练规则在Peptides-func上的评估均显示出具有竞争力的表现。

---

## 171. DuoGate: Action and Context Control for Reliable Language Agents

**arXiv ID:** 2612.29806 | [PDF](https://arxiv.org/pdf/2612.29806v1)

**作者:** Han Guo `[一作]` (UC San Diego), Pengtao Xie `[通讯]` (UC San Diego)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

大型语言模型智能体可能在并未真正执行任务所需动作的情况下就报告成功；尽管运行时检查能够纠正此类失败，但其解释所提供的学习信号超出了最终任务结果本身。要有效利用这类反馈，就需要判断何时该次交互值得学习，以及应保留哪些经验教训。DuoGate 是一个通过执行反馈将动作控制与选择性上下文自适应连接起来的框架：其动作分支依据可用证据校验所提出的动作，将恢复过程引向检测到的缺口，并保留纠正反馈以供学习；其上下文分支则利用结果与执行信号，通过反思与筛选工作流选择学习更新——该工作流从交互和纠正原因中提炼候选指导，并由独立的准入检查在指导进入供后续提示使用的策略手册之前对其进行筛查，从而使一次干预不必成为被保留的经验。在 AppWorld、τ²-Bench 和 Terminal-Bench 2 上的评估表明，DuoGate 在全部三个基准上均取得了高于自适应上下文基线的平均完成率；使用 MiniMax M2.7 时，它将 AppWorld 的任务完成率从基线的 60.7% 提升至 69.2%，场景完成率从 41.7% 提升至 54.2%。这些结果证明了动作控制与上下文自适应的互补优势，凸显了纠正反馈作为从执行中学习的有效信号的价值。

---

## 172. Coherent but Wrong: Internal Incoherence and Transcript Reliance in Vision-Language Models

**arXiv ID:** 2612.29826 | [PDF](https://arxiv.org/pdf/2612.29826v1)

**作者:** Mayank Gupta `[一作]` `[通讯]`, Mayank Gupta

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

本文研究了视觉-语言模型（VLM）中计数一致性的本质。已知这类模型在个体计数估计与集体计数估计之间存在不一致，例如给出的总数与其按类别分别计数的结果之和相矛盾。尽管一些较新的模型在同一次对话的多个问题之间表面上显得更为一致，但作者认为这种看似改进的现象是基于文本而非基于感知：模型只是将其总数与其此前文本答案的总和对齐。为检验其因果机制，作者在五个开源模型上进行了干预，在对话重放过程中修改模型对某个计数问题的已记录回答。他们发现，这种篡改在15%–97%的情况下会传播到后续相关问题的回答中，并在37%–82%的情况下影响总数估计。值得注意的是，当用户断言某个数值而模型自身的原始答案仍然可见时，模型从未明确采纳该数值；而当被篡改的对话轮次角色互换时，模型的依赖程度下降。在感知最薄弱的地方，模型对先前答案的依赖最强；随着篡改幅度的增大，这种依赖减弱；即使答案本身未变，仅改变该轮次也会使答案概率发生偏移。这些效应在使用真实图像、在不同采样解码策略下、在经历多轮对话之后，以及在模型被明确指示忽略先前回答的情况下依然存在。作者据此得出结论：模型的一致性日益成为模型文本的属性而非其感知的属性，因此必须与准确性联合起来加以解读。作者公开了刺激材料、实验框架和原始输出。

---

## 173. iMS Priority: A Resilient Scheduler for Chains of Intelligent Microservices

**arXiv ID:** 2612.29803 | [PDF](https://arxiv.org/pdf/2612.29803v1)

**作者:** Sajad H. Al Hamada `[一作]` (University of Washington), Dongfang Zhao `[通讯]` (University of Washington)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Meta Learning` `Reinforcement Learning from Human Feedback` `Graph Neural Network` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Prompt Engineering` `Text` `Graph` `Sequential`

本文针对以下问题展开研究：大语言模型（LLM）服务引擎将来自同一智能体（agent）链的每次模型调用都视为彼此独立的请求进行调度，而已有的跨调用调度器仅依据已获得的服务量对智能体进行排序，忽略了调用之间的依赖结构。作者提出 iMS，将智能体内部的设计模式视为"智能微服务"（Intelligent Microservices）——每个微服务由一条提示词（prompt）触发调用，在 KV 缓存中维护状态，并遵循一种特征性的计算节奏（computation rhythm），用以刻画其剩余工作量随时间的变化规律。iMS 使用一个经元训练（meta-trained）的图编码器从正在运行的调用图中读取这种节奏，并在一个多级反馈队列中对请求进行排序，队列层级由预测的剩余时间决定；同时引入一个有界的 TD3 残差策略，以"减速奖励"进行训练——该奖励既惩罚智能体自身的等待，也惩罚它给他人造成的延迟——从而将每个智能体最多移动一个层级。所有学习过程都在服务引擎旁边的控制平面上运行，不处于 token 生成路径上，因此不会给解码增加延迟。该系统在 vLLM 中实现，并在四块 GPU 上使用 Qwen3-4B 进行评估，对比对象包括原生 vLLM 调度以及 Autellix 的多级队列，负载为 Chat、ReAct 和 LATS 智能体的混合场景；此外还进行了若干补充测试，包括在未声明智能体类型的情况下提供服务、迁移到更大的模型，以及与已知所有智能体剩余时间的"预言机"（oracle）进行对比。作者报告了延迟方面的收益，并讨论了一个更广泛的议程，涵盖模式级别的服务目标、智能体工作负载的弹性放置与扩缩容、对故障和负载突增的韧性，以及在智能体框架与推理基础设施之间构建可复用的抽象层。

---

## 174. Neuro-Symbolic AI-Augmented BIM Framework for View-Conditioned Element Selection

**arXiv ID:** 2612.29801 | [PDF](https://arxiv.org/pdf/2612.29801v1)

**作者:** Meng-Ju Hsieh `[一作]` (Technical University of Munich), André Borrmann `[通讯]` (Technical University of Munich)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Prompt Engineering` `Image` `Text` `Multimodality` `Graph` `Benchmark`

本文聚焦于BIM使用者通过视口指称建筑构件的方式与AI智能体操作BIM数据结构的方式之间存在的"自我中心指称—他者中心语境"错配问题，这一鸿沟在面向智能体增强BIM建模的交互式构件选择中尚未得到解决。作者提出ReferBIM，一个用于视口条件化构件选择的神经-符号混合框架，其由四个组件构成：基于大语言模型的语义解析、基于视口条件场景图（VCSG）的符号化候选生成、基于视觉语言模型的视觉评估，以及具备语法数感知能力并支持弃答的选择机制。为评估该方法，作者构建了ifc-bench-VG，一个覆盖15个BIM模型、包含1,000条指称表达的视觉定位基准。在使用Qwen3-VL系列模型进行评估时，ReferBIM经校准后达到83.0%的精确选择准确率；在未校准条件下，其表现较原生视觉语言模型的定位能力提升17.0–23.8个百分点，同时将推理延迟降低74.8%，并在96条零目标指称表达中正确弃答94条。这些结果表明，即便仅使用本地部署的40亿参数视觉语言模型，神经-符号组合方法仍能够有效弥合人类指称意图与BIM关联标识之间的差距。

---

## 175. Can a Callee Still Detect an AI Caller's Watermark? Speech Watermarks Through Telephony Codecs

**arXiv ID:** 2612.29798 | [PDF](https://arxiv.org/pdf/2612.29798v1)

**作者:** Xuechun Luo `[一作]`, Weicheng Wang `[通讯]`

**关键词:** `Cryptography and Security` `Safty and Privacy` `Anomaly Detection` `Audio` `Benchmark`

随着AI语音智能体越来越多地拨打普通电话，监管机构也力图使AI呼叫者可被识别，供应商遂在智能体语音中嵌入不可听水印，使被叫方原则上能够核验服务提供方的标记；然而电话通话会经由紧凑编解码模型重建语音，有时甚至重建多次，这引发了一个问题：被叫方是否仍能检测出此类水印。作者基于经官方测试向量验证的参考编解码器构建了一套离线信道测试套件，并在疏忽、剥离与伪造三类操作条件下测量已发布的水印。他们发现，许多看似由编解码造成的损伤实际上源于验证环节的问题：编解码延迟使检测器失步，而针对干净音频设定的阈值则会拒掉仍然存留的标记。经由固话编解码器的串联路径会去除大多数质量尚可的标记，而剥离型编解码链路则仅在多数语音上留下最低质量的标记可被检测。作者还依据预注册标准评估了验证端的修复方案与被动式深度伪造检测器，结果发现没有任何一种配置能在所有移动信道路径上同时满足其检测、误接受与质量预算要求；修复方案只能挽回部分串联损失，而被动式检测器在编解码之后会将更多人类语音标记为可疑。

---

## 176. Ansight: Answer-Sensitive, Spatially Diverse Visual Token Pruning

**arXiv ID:** 2612.29796 | [PDF](https://arxiv.org/pdf/2612.29796v1)

**作者:** Peyman Gholami `[一作]` (University of British Columbia), Leonid Sigal `[通讯]` (University of British Columbia)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Video` `Multimodality`

现代视觉-语言模型在处理每个查询时需要处理数百至数千个视觉词元，导致计算与显存开销高昂，而现有的词元剪枝方法依赖于并非显式面向模型答案相关视觉表征的重要性代理指标。本文提出，视觉-语言模型答案对各个视觉表征的敏感度可为词元选择提供有效监督信号，我们识别出"梯度×激活"（Gradient × Activation）作为一种无需答案标签的信号，它源自冻结模型自身生成的答案，并将其蒸馏为 Ansight——一个在语言模型之前运行的轻量级、问题条件化的词元选择器。为避免有限的词元预算被消耗在单一空间区域或冗余证据上，Ansight 与区域空间覆盖度及全局特征多样性相结合，从而保留紧凑且互补的视觉证据。在多种骨干网络、基准测试和保留预算下，Ansight 在 15 个骨干-预算配置中的 13 个上取得了最高的平均相对性能，将最强已有方法的性能损失降低了 26%；在 LLaVA-NeXT-7B 上，仅使用 5% 的视觉词元即保留了完整模型 94.9% 的性能，同时将计算量减少 8.6 倍、KV 缓存显存降低 94%，端到端推理加速 2.7 倍。该方法还可无需针对视频进行专门重训练即迁移至长视频问答，并扩展到基于固定图像的多轮对话场景。

---

## 177. An Efficient Fairness Analysis and Optimization-Aware Heat Stress Risk Forecasting System Using RSDML and EST-SATRON

**arXiv ID:** 2612.29857 | [PDF](https://arxiv.org/pdf/2612.29857v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Classification` `Optimization` `Explainability and Interpretability` `Graph Neural Network` `Reinforcement Learning` `Graph` `Tabular` `Time Series`

本文研究了热应激风险预测问题，指出现有方法尚未考察模型性能在不同人口统计群体之间是否存在差异，例如儿童与成人、运动员与非运动员、以及不同BMI和体能水平个体之间，这可能导致风险预测出现偏差。作者提出了一种兼顾公平性分析与优化的热应激风险预测（HSRF）系统，该系统建立在两个核心组件之上：强化状态多样性最大化学习（RSDML）和回声状态时序自注意力迁移储层优化网络（EST-SATRON）。其流程首先进行数据采集、预处理和特征提取，随后构建基于OILGAT的特征交互图并从中提取图属性。这些提取的特征与图导出属性被输入到使用HSMEMM进行的隐藏动态分析以及使用FCM进行的人口统计群体划分中；接着通过WSM从分组的人口统计数据中计算PVI，并利用模糊规则赋予热应激风险标签。HSRF预测由EST-SATRON完成，通过SHADCP提供可解释性，并通过RSDML实施公平性分析与优化。该模型通过交叉验证和在未见数据上的测试进行评估，作者报告所提出的模型取得了0.02107的更低均方误差（MSE），优于现有模型。

---

## 178. Memento: Separating the Object from the Moment in Deformable Digital Twins

**arXiv ID:** 2612.29875 | [PDF](https://arxiv.org/pdf/2612.29875v1)

**作者:** Xinying Guo `[一作]` (MARS Lab, Nanyang Technological University), Jianfei Yang `[通讯]` (MARS Lab, Nanyang Technological University)

**关键词:** `Robotics` `Object Tracking` `Optimization` `Robotic Intelligence` `Representation Learning` `World Model` `Video` `Mesh` `Physics Related`

本文研究的问题在于：对可变形物体的录制会将物体本身的固有属性与首帧所捕捉到的特定交互瞬间（例如抓握的拉扯、或将其压在桌面上的重量）混杂在一起。若数字孪生体天真地从首帧复制其静止形状，虽然能更贴合观测到的表面，但学到的刚度会散布在数个数量级之间，从而把该瞬间编码进物体本身。作者提出了 Memento——一种可变形数字孪生体，它通过在各自保持不变的时段内分别学习各个量，将物体与该瞬间显式分离：跨物体共享的、描述外观如何随形变而变化的规律，适用于某物体所有交互的材料属性，以及针对单次交互、由其首帧读出的静止形状、接触关系和初始外观。绑定到模拟物质上的 Power Foam 用于渲染该孪生体。在两个基准测试上，该方法将 PhysTwin 已发表的最佳跟踪误差在重建方面降低了 61%、在预测方面降低了 13%，并将 PGRD 的误差降低了 12%，同时还能渲染出任何录制都未曾包含的拉伸与切割效果。作者报告称，将该瞬间单独分离出来可在两个基准上都得到更干净、刚度更均匀的物体；而若对所有交互统一施加一次静止形状修正，则会将各次交互的瞬间存入物体内部，并使所测试的每个物体的预测性能下降；对某一次交互的修正只是弹簧尺度上的细节，会在数秒内消退。在真实机器人上，用模拟中的玩耍数据训练出的策略所提出的动作可由该孪生体进行想象推演；在三个新物体上，即使不做瞬间修正，该孪生体的想象也比 PhysTwin 和 PGRD 更贴近现实，而当重新采集该瞬间时，它达成的目标数最多。

---

## 179. C4RT: Complete 4D Reconstruction and Tracking, No Surface Left Behind

**arXiv ID:** 2612.29812 | [PDF](https://arxiv.org/pdf/2612.29812v1)

**作者:** Tuan Duc Ngo `[一作]` (Meta Reality Labs), Numair Khan `[通讯]` (Meta Reality Labs)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Depth Estimation` `Generation` `Representation Learning` `Transformer` `Auto Encoder` `Optical Flow` `Image` `Video` `Point Cloud`

从图像和视频中恢复完整的、像素对齐的几何与运动仍然是一个挑战，因为现有方法只解决了问题的一部分：深度估计器和点追踪器只能恢复可见表面，而3D与4D生成器则不具备像素对齐特性。为解决这一问题，C4RT引入了一种生成式编码器，该编码器为每一帧采样一组相机空间三维潜变量，编码出一个合理的完整几何结构，并在各帧之间保持一致；同时配备两个轻量级查询解码器来读取这一共享表示：光线解码器可为每个像素的光线预测其穿过的表面交点数量，从可见表面一直延伸到被遮挡的隐藏表面；运动解码器则可在任意两帧之间追踪任意重建点，无论其可见与否。作者报告称，C4RT在Objaverse-Anim、ActionBench和Motion80上取得了最低的几何与运动误差，并且在不使用2D监督的情况下与专用的2D追踪器相当。该设计还可推广到单图三维重建，在物体和场景重建基准上取得了优异结果。

---

## 180. SampleVGGT: Breaking the Eviction Bias for Accurate and Efficient Long-Horizon Visual Geometry Streaming

**arXiv ID:** 2612.29870 | [PDF](https://arxiv.org/pdf/2612.29870v1)

**作者:** Tho Mai `[一作]` (Korea Advanced Institute of Science and Technology), Joo-Young Kim `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Pose Estimation` `Computational Efficiency` `Transformer` `Simultaneous Localization and Mapping` `Video` `Sequential`

从流式视频重建三维几何需要同时具备精确的预测能力和对长序列的高效处理能力。尽管近期方法（如StreamVGGT）通过因果注意力和键值缓存实现了高质量的在线三维几何预测，但其缓存持续膨胀，导致内存消耗与计算开销不断增加，制约了长时程场景下的可扩展性。现有方法采用基于重要性的淘汰策略，认为保留高分词元即可保存最有用的几何信息，然而这种方式会反复偏好某些视觉区域而忽视其他区域，从而引入选择偏差、降低几何多样性，同时重要性打分与排序还带来额外的计算开销。为解决上述局限，本文提出SampleVGGT，这是一个无需训练的框架，将得分无关的无偏词元采样与时间均衡的保留策略相结合，在固定键值缓存预算下保留多样化的几何信息，并进一步引入前瞻式锚点注册机制，利用时间连续性保留互补的几何参考，而无需回溯更新键值缓存。大量评估结果表明，该方法在受限内存消耗下达到了当前最优性能：与最强基线相比，SampleVGGT将重建精度误差降低最多38%，相机轨迹误差降低24%，同时以更低的延迟和内存占用支持超长序列处理。

---

## 181. Say What You Want, Skip What You Don't: Steering Generative Recommenders via Decoupled Reading and Descendant Look-Ahead

**arXiv ID:** 2612.29876 | [PDF](https://arxiv.org/pdf/2612.29876v1)

**作者:** Kairan Zhang `[一作]` (City University of Hong Kong), Xiuqiang He `[通讯]` (Shenzhen Technology University)

**关键词:** `Information Retrieval` `Recommendation System` `Generation` `Retrieval` `Transformer` `Large Language Model` `Text` `Sequential`

本文研究如何引导生成式推荐系统——即从交互历史中将物品解码为语义ID（SID）的系统——遵循用户的即时自然语言偏好，包括否定表达和混合请求（如"轻松一点的，不要政治内容"）。作者发现，当推荐主干模型本身在这类请求上微调时会出现请求误读问题：诊断探针显示，模型在留出集否定习语上的极性准确率从67.6%下降至40.0%，且单一极性控制器无法表达混合约束。为此，作者提出ReqSteer：保持推荐模型冻结，将解析任务交由组合式请求读取器（Compositional Request Reader）完成，该读取器通过文本蕴含对属性和约束数量进行打分；由于SID构成有限的目录字典树，累积后代前瞻机制（Cumulative Descendant Look-Ahead）可在真实后代物品上进行聚合，使合规候选在早期束搜索剪枝中得以保留；共访历史支持组件（Co-Visitation History Support）则用于解决与用户无关的并列打破问题。在MIND、Beauty和ML-25M上的跨标注与双阈值评估中，ReqSteer在全部三个领域的所有冻结主干控制器中取得了最高的正向满意度，在ML-25M的全部请求指标和Beauty的全部排序指标上均优于共享同一读取器的主干重训练控制器，提升了MIND全部六个双条件组合下的联合满意度，并且无需重新训练即可跨五个主干模型和两个领域实现迁移。

---

## 182. Where Concepts Fire: Spatially Grounded Concept Bottleneck Models

**arXiv ID:** 2612.29859 | [PDF](https://arxiv.org/pdf/2612.29859v1)

**作者:** Atharv Nair `[一作]` (University of California, San Diego), Tsui-Wei Weng `[通讯]` (University of California, San Diego)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Object Detection` `Vision Language Model` `Image` `Benchmark`

概念瓶颈模型（CBM）能够通过人类可理解的概念提供可解释的预测，但通常无法揭示这些概念在图像中的空间位置，因而难以验证概念预测背后的视觉证据。为解决这一问题，作者提出了 SpG-CBM——一种具有空间定位能力的概念瓶颈模型，它利用从 Grounding-DINO 获得的边界框监督信号，联合学习概念预测与概念热力图，并将池化后的热力图与全局概念预测相结合，通过一个稀疏线性层完成分类。这一设计使用户能够查看概念预测背后的空间证据，并可对原生概念热力图进行干预以纠正模型输出。在 CUB、ImageNet 和 Places365 三个基准上，SpG-CBM 在各类 CBM 中取得了最佳分类准确率，在 ANEC-5 指标上分别较此前最强的 CBM 提升了 0.51%、1.11% 和 3.97%。在与人工标注部件的对比评估中，该模型在 CUB-70 上将像素级平均精度（pxAP）提升了 23.57%，在 PartImageNet++ 上提升了 5.39%；而在视觉-语言模型评审下，其定位概念的精确度在 CUB 上超出次优方法 21.3%，在 ImageNet 上超出 3.9%。

---

## 183. Physics Checks Expose, but Forced Repair Fabricates: Auditing LLM Extraction of Perovskite Solar Cell Data with a Deterministic Provenance Gate

**arXiv ID:** 2612.29853 | [PDF](https://arxiv.org/pdf/2612.29853v1)

**作者:** Hong Cuong Nguyen `[一作]` (Independent Researcher), Dinh Long Do `[通讯]` (FPT University)

**关键词:** `Computation and Language` `Data-Centric Learning` `Anomaly Detection` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Tabular` `Benchmark` `Physics Related`

大型语言模型正日益被用于从文献中构建材料数据库，其常见做法是依据物理规则校验抽取记录，并在发现异常时要求模型进行修复。作者在1785篇开放获取的钙钛矿太阳能电池论文中提取的15139条器件记录上检验了这一保障机制，发现确定性规则标记出462条记录（3.05%）。对一个分层抽取的100篇论文金标准集进行逆概率加权审计后显示，71.56%（95%置信区间56.31–85.46%）的被标记记录忠实复现了源文献中固有的不一致，而44.74%（33.41–56.30%）的未被标记记录则携带隐性错误，主要是单条记录规则无法察觉的抽取范围过度扩展。在强制修复条件下，采用对模型设盲的双人裁定发现，GPT输出的91.28%（272/298）和Qwen输出的85.33%（128/150）属于满足约束的捏造：数值被改动以通过电流–电压恒等式校验，却与源文献相矛盾，即便原始偏差仅为2%。仅增加弃权选项后，捏造率仍为17.11–40.27%；而采用溯源锚定提示并禁止反推计算后，捏造率降至0.00%和0.67%（经Holm校正的McNemar检验p = 7.91e-82和2.35e-38）。零token溯源门控消除了剩余病例，但回收的注入错误更少（56%对100%）；在门控前加入符号与单位归一化器则恢复了7.05%和8.00%的正确修复且不产生捏造。无论丢弃还是修复被标记记录，梯度提升效率预测（535个干净测试器件）均未发生一致性变化（RMSE变化为−0.085至+0.206个百分点）；只有当训练目标中至少25%被污染时，注入的标签噪声才会持续降低预测性能。作者据此认为，物理校验是有价值的溯源警报，但应触发弃权而非修复。

---

## 184. Waypoint: Exact Gap-Affine DNA Alignment with a 10$\times$ Median Speedup over BiWFA on a Mixed Long-Read Benchmark

**arXiv ID:** 2612.29843 | [PDF](https://arxiv.org/pdf/2612.29843v1)

**作者:** Ian D'Ambrosio `[一作]` `[通讯]` (Nth Research Collective), Ian D'Ambrosio (Nth Research Collective)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Sequential` `Biomedical Data` `Benchmark`

Waypoint 是一款用于在单仿射（single gap-affine）与双仿射（dual gap-affine）两种打分模型下计算精确全局 DNA 成对比对的工具，它综合了四类"证书"：内部切点、考虑开放空位的基于分块（tile）的剪枝、针对相对插入与缺失的切分，以及针对串联重复的精确压缩。作者报告称，Waypoint 在所有测试序列对上均与 WFA2 的打分结果一致并产生了有效的比对轨迹，其中包括在 Apple M1 Max 上测试的一百万对对抗性模糊测试序列对。在一个固定的 30 对长读长网格上（读长从 10,000 到 500,000 个碱基，实测发散度为 1% 至 15%，并在五个全新随机种子上测试，每种打分模式 83 对序列），相对于 BiWFA 的中位加速比在 M1 Max 和 x86-64 AVX2 上对两种打分模型均超过 10 倍。在另外 48 对 Oxford Nanopore 序列上，单仿射的中位加速比在 M1 Max 上为 10.29 倍、在 AVX2 上为 7.58 倍，而双仿射的中位加速比则显著更高，分别为 67.70 倍和 26.69 倍。然而，在同一发散度范围内的 38 对结构化长读长序列上，中位加速比低于 1 倍（单仿射为 0.82 倍，双仿射为 0.96 倍），且某些含有串联重复、发散度变化或大型不均匀插入与缺失的序列对，其所需的时间和内存多于 BiWFA。论文按基准测试组别报告结果，记录了实测的性能损失，并为"先尝试更快方法、失败后再回退"这一类算法证明了最坏情况下界。

---

## 185. ODADi: Online Detection and Attribution of Forest Disturbances

**arXiv ID:** 2612.29827 | [PDF](https://arxiv.org/pdf/2612.29827v1)

**作者:** Yohann Perron `[一作]` (University of Zurich), Jan Dirk Wegner `[通讯]` (University of Zurich)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Anomaly Detection` `Data-Centric Learning` `Representation Learning` `Recurrent Neural Network` `Image` `Time Series` `Sequential` `Benchmark`

快速检测森林扰动并识别其成因，对于及时采取恰当的干预措施至关重要，但专家标注数据的稀缺限制了能够同时完成这两项任务的模型的开发与评估。为弥补这一空白，作者推出了ODADi——首个用于森林扰动联合在线检测与归因的开放基准，该基准汇集了近500万景Sentinel-1影像和150万景Sentinel-2影像，构成经专家标注的多年份时间序列，覆盖欧洲3,777个站点、涉及六类扰动类型。该基准为地理空间基础模型（GFMs）提供了一个兼具挑战性与实用性的测试平台，可通过学习式探针与非参数探针评估其预训练表征的质量。作者还提出了一种简洁的循环式监测流程，可在卫星影像到达时即时处理并发布带归因信息的扰动预警。他们最优的模型性能优于所有测试的基线方法，相比近实时检测器能够更早、更准确地检测出扰动，同时识别其成因。相关数据（包括精确坐标）、代码和模型权重将公开发布。

---

## 186. Learning-Guided Formal Abstractions for Policy Synthesis in Stochastic Systems

**arXiv ID:** 2612.29810 | [PDF](https://arxiv.org/pdf/2612.29810v1)

**作者:** Mahdi Nazeri `[一作]` (University of Oxford), Alessandro Abate `[通讯]` (University of Oxford)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Stochastic Differential Equation`

本工作研究具有到达-避免目标（reach-avoid objectives）的非线性随机控制问题，将其建模为定义在连续状态-动作空间上的马尔可夫决策过程，目标是计算出一个策略，并为其满足给定到达-避免规范的概率提供经过认证的置信下界。形式化抽象方法能够提供此类保证，但由于离散化状态-动作空间的组合爆炸而可扩展性较差；强化学习虽具有更好的可扩展性，却无法给出形式化保证。为弥合这一差距，作者提出了一种学习引导的抽象方法：利用强化学习策略识别出一个由有前景的状态-动作对构成的小区域，在该区域上构造一个可靠的抽象，即集值马尔可夫决策过程（set-valued MDP），随后在该抽象上综合出最优策略，并将其精化回连续马尔可夫决策过程，同时给出到达-避免概率的置信下界。其关键机制在于：强化学习决定抽象工作的集中方向，而形式化抽象则确保所得策略的正确性。在状态维数最高达八维的多个基准测试中，与穷举式抽象相比，学习引导的抽象将抽象状态-动作对的数量减少了最多三个数量级，同时保持了紧致的概率保证，从而能够在标准穷举式抽象变得不可行的分辨率和问题规模下实现策略综合。

---

## 187. Encrypted Top-p Sampling: An Output-Distribution Audit and a CKKS Threshold Sampler

**arXiv ID:** 2612.29811 | [PDF](https://arxiv.org/pdf/2612.29811v1)

**作者:** Ye Ye `[一作]`, Weicheng Wang `[通讯]`

**关键词:** `Cryptography and Security` `Generation` `Safty and Privacy` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

本文研究了在加密语言模型服务中实现 top-p（核采样）的问题——在该场景下，logits 在词元选择前无法被解密，这对某一已发表的、声称能复现 top-p 行为的加密解码器构成了质疑。作者证明，采用与输入无关的噪声再取 argmax 的方式，在词表规模 V ≥ 3 且 1/V < p < 1 时无法正确实现 top-p，因为在使用精确 argmax 的情况下，所打印出的噪声分布会将输出限制在一个固定的单 logits 窗口内。基于八个模型、六个数据集的完整词表教师强制 logits 的实证评估表明，在 p = 0.9 时，与真实 top-p 的平均总变差距离介于 0.199 至 0.508 之间；而在生成任务中，这一有缺陷的方法类似于贪心解码，降低了写作多样性与 pass@k。为解决该问题，作者提出了一个 CKKS 阈值采样器，并给出了其决策结果与精确算术相一致的条件。实验结果显示，原始的评分运行完成了 20 个位置中的 19 个；修复之后，稀疏秘密的电路完成了 30 个留出位置且未出现核外采样，而在均匀秘密的评分运行中，640 次采样有 638 次是干净且落在核内的。在稀疏秘密情形下，首次采样的开销是作者所设仅含 softmax 对照方法的 2.4 倍。

---

## 188. Limits of Architecture-Level Metrics for Characterizing OS Behavior in SPEC CPU2026 and CPU2017

**arXiv ID:** 2612.29818 | [PDF](https://arxiv.org/pdf/2612.29818v1)

**作者:** Shafayat Mowla Anik `[一作]` (University of Colorado Colorado Springs), Byeong Kil Lee `[通讯]` (University of Colorado Colorado Springs)

**关键词:** `Hardware Architecture` `Benchmark`

本文研究了仅依靠体系结构级指标是否足以刻画操作系统（OS）在各类基准负载下的行为，重点关注从 SPEC CPU2017 向更新的 SPEC CPU2026 套件过渡时的变化。作者使用 Linux perf 在生产集群的 Intel Skylake 节点上采集了 33 个核心、非核心（uncore）和 OS 事件，并在同一次运行中刻画了 52 个 CPU2026 基准和 43 个 CPU2017 基准，且无需 root 权限。在无需特权即可获取的八个 OS 事件中，缺页次数在每条指令层面跨负载的差异超过四个数量级，调度事件则以近乎恒定的背景速率发生，而对齐异常和仿真异常并未出现。分析表明，体系结构级指标对缺页强度的预测能力有限：缺页强度与单个体系结构指标之间的 Spearman 相关系数在 CPU2017 中最高仅为 0.61，在 CPU2026 中为 0.67；而在体系结构指标空间中互为最近邻的基准，其每条指令的缺页次数可相差高达 101 倍。此外，基于体系结构指标选出的子集——包括如以往 CPU2026 工作那样通过主成分分析选出的子集——在复现套件体系结构指标均值方面明显优于随机子集，但在缺页强度上却无法做到这一点，其表现与随机选择无异。本文的贡献包括这一跨层分析、对两个基准套件的体系结构与 OS 级联合刻画，以及对 CPU2017 与 CPU2026 的套件级比较。

---

## 189. Shipped Cutoffs, Honest Writers: Auditing Released Text-Watermark Detectors on Student Essays and Code

**arXiv ID:** 2612.29805 | [PDF](https://arxiv.org/pdf/2612.29805v1)

**作者:** Ye Ye `[一作]`, Weicheng Wang `[通讯]`

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Anomaly Detection` `Transformer` `Large Language Model` `Text` `Benchmark`

学校可能使用人工智能文本检测器将写作标记为机器生成，而文本水印则承诺诚实的写作几乎不会被误标。本文审计了来自四个公开来源的七种已发布的判定规则，在人工智能聊天机器人出现之前写成的文本上对其进行评估——包括美国英语学习者及其同学撰写的学校作文，以及被录用的编程竞赛提交作品——同时也评估为相同任务生成的带水印文本。作者发现，基于重复词元对计数的规则对诚实文本的标记率远高于其自身的参考率：例如，Transformer 规则约标记五十分之一的程序和百分之一的作文，而其名义比率为七百分之一，且这种超出部分随重复度上升而增加，但 SynthID 除外。相对于其同学而言，未发现英语学习者存在额外的误标现象。文中识别出三处发布缺陷：一个无效的重复消除开关（后来已被修复，但默认仍处于关闭状态）、一个将大量 4-元组映射到同一随机种子的种子函数，以及一个忽略文本长度的阈值。当将检验校正到名义水平时，诚实文本上大部分多余的标记被消除，而对干净作文的检出率几乎没有损失；然而，使用作者的小型生成器时，没有任何一种规则能检出超过一半的干净带水印程序。

---

## 190. Maximum Common Edge Subgraphs of Forests and Graphs of Bounded Width

**arXiv ID:** 2612.29964 | [PDF](https://arxiv.org/pdf/2612.29964v1)

**作者:** Bodhayan Roy `[一作]` (Indian Institute of Technology Kharagpur), Vorapong Suppakitpaisarn `[通讯]` (University of Tokyo)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究最大公共边子图问题，即两个图在重新标记顶点后最多能共享多少条边，其中允许公共子图不连通，且对非边不施加任何条件。对于两个森林，作者给出了一个确定性的相对EPTAS；对于一个树芽数至多为a的图与一个固定的真极小闭包类之间的问题，他们得到了(a+ε)-近似算法。当两个图的宽度和均至多为2时，近似比改进为7/5+ε，不过即使限定在两个2点连通二部图上，该问题仍是APX-完全的。在假设P≠NP的前提下，作者刻画了哪些真极小闭包类相对于平面图存在PTAS，表明只需一个外平面宿主图即可。他们确定了路径深度上的第一对困难界为(3,4)，该结论对字母表规模有界的边权乘积同样成立；若权重不受限制，困难阈值降至(2,3)，即使在星形森林与直径至多为6的毛毛虫图之间也已成立。对于加权森林，若限定一个宿主图的最大度数，则可得到相对EPTAS。一个关键技术工具是一个确定性的部分二部匹配列表，它能在相对ℓ₁误差意义下近似每一个可达的对数多个得分向量。

---

## 191. Safety Fragility Is a Routing Problem: The Attention Bottleneck Between Harm Detection and Refusal

**arXiv ID:** 2612.29802 | [PDF](https://arxiv.org/pdf/2612.29802v1)

**作者:** Thong Bach `[一作]` (Applied Artificial Intelligence Initiative, Deakin University), Truyen Tran `[通讯]` (Applied Artificial Intelligence Initiative, Deakin University)

**关键词:** `Machine Learning` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本文研究了经过对齐的语言模型其安全拒答为何脆弱，指出现有两种解释——将安全性定位于单一残差流方向或少数注意力头，以及将其局限于权重空间中的一个狭窄盆地——之间尚未得到调和。作者将安全性分解为三个组成部分：对有害内容的检测、该信号经由注意力的路由，以及拒答的发出。他们发现，检测与行动在权重扰动下是稳定的，而路由机制才是脆弱的瓶颈所在：存在一小组不具有冗余性的注意力头（作者称之为"门控"），安全性在因果意义上依赖于它们。因果检验表明，门控在用户消息之后的聊天模板词元处读取有害内容特有的信号，并将其传递给决定拒答的层。值得注意的是，直接特征归因——一种常用的注意力头排序方法——在全部三个被测模型族中都错误地排序了这组注意力头，因为其排名第一的头在因果上并非必需；归因衡量的是某个头对拒答方向写入的多少，而非输出是否真正依赖于它。作者进一步表明，门控瓶颈解释了先前工作中观察到的狭窄盆地几何结构：安全性之所以沿门控头的权重方向狭窄，是因为在该处施加微小扰动会切断两个原本稳定的表征之间的联系。为检验降低对门控的依赖是否能消除狭窄方向，作者采用了注入噪声的微调：在门控头上进行这种训练会消除该依赖并沿该方向拓宽盆地，但代价是过度拒答增多；而在归因排名最高的头上进行同样的训练，则依赖与盆地均保持不变，因为该头是冗余的。

---

## 192. Hidden in Plain Pieces: Jailbreaking LVLM-based Embodied Agents via Compositional Environment Injection

**arXiv ID:** 2612.29963 | [PDF](https://arxiv.org/pdf/2612.29963v1)

**作者:** Daichi Zhang `[一作]` (Zhongguancun Laboratory), Qi Li `[通讯]` (Zhongguancun Laboratory)

**关键词:** `Artificial Intelligence` `Adversarial Attack` `Safty and Privacy` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `Multimodality` `Image` `Text` `Benchmark`

本文研究了一个尚未得到充分探讨的问题，即多模态环境如何影响具身化大型视觉语言模型（LVLMs）的安全性，尤其是当看似无害的环境线索组合在一起传达恶意意图时的情况。作者提出了CoEnv，一种基于组合式环境注入的黑盒、可泛化且易于部署的越狱方法，其将分解后的恶意查询写入环境中以削弱具身化LVLMs。该攻击利用了贯穿感知、认知和行动三个阶段的两类漏洞：多模态感知混淆、结构偏置认知以及行动安全对齐失衡。为系统评估具身化LVLMs的安全性，作者还推出了SafeEnvBench，这是一个由人工筛选的高质量样本构成、涵盖多样化多模态环境的新基准。在模拟场景和真实物理场景下开展的大量实验证明了所提攻击相较于当前最先进方法的有效性与优越性。

---

## 193. From Discovery to Mastery: Reallocating the Replay Budget in Massively Parallel Reinforcement Learning

**arXiv ID:** 2612.29924 | [PDF](https://arxiv.org/pdf/2612.29924v1)

**作者:** Guozheng Ma `[一作]` (Nanyang Technological University), Dacheng Tao `[通讯]` (Nanyang Technological University)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Optimization` `Reinforcement Learning` `Sequential`

强化学习中的大规模并行交互使罕见的成功行为得以被用于学习，但作者发现存在一种"发现—掌握"差距（discovery-mastery gap）：策略要么在经历显著延迟之后才复现出已发现的高质量行为，要么在训练预算内根本无法复现。他们发现，提高成功经验的回放占比可以加速学习，在不增加交互量或更新预算的情况下实现任务成功，这表明对该类经验暴露不足是造成这一差距的原因之一。为此，他们提出了回报引导的回放预算再分配方法（REAP），这是一种通用的采样机制，将基础采样分布与一个正比于"中心化剩余回报"（positive centered return-to-go）的分布进行混合，其中基于回报的评分在回合结束时根据观测到的奖励一次性计算得到，并在训练过程中保持固定。在48个控制任务上，REAP使基线方法难以应对的稀疏奖励困难任务变得可学，并在其余任务上显著提升了样本效率。

---

## 194. AdaBAT: Scene-Adaptive Behavior-Aware Temporal-Visual Modeling for Generalizable Long-Term Viewport Prediction in 360° Videos

**arXiv ID:** 2612.29934 | [PDF](https://arxiv.org/pdf/2612.29934v1)

**作者:** Peiyang Chen `[一作]` (Georgia State University), Yingshu Li `[通讯]` (Georgia State University)

**关键词:** `Computer Vision and Pattern Recognition` `Recommendation System` `Representation Learning` `Computational Efficiency` `Graph Neural Network` `Video` `Graph` `Sequential`

长期视口预测对于提升360°视频的传输效率与观看体验至关重要，但现有方法高度依赖训练场景，在新视频和新数据集上性能急剧下降，而消除这种依赖通常会牺牲在已见视频上的预测精度。为了解决这一权衡问题，本文提出了AdaBAT，一种场景自适应且具备泛化能力的长期视口预测方法，它能够学习可迁移的头部—眼部行为模式，并仅在熟悉场景中利用场景位置信息。在表示层面，以观看者为中心的坐标系将行为建模与内容建模同绝对场景位置解耦，并通过偏好图编码器与物理启发的行为调制视觉注意力模块分别刻画用户偏好与视觉注意力。在决策层面，内容熟悉度估计器在无监督条件下度量内容熟悉程度，自适应预测头在该熟悉度与预测时长的引导下融合相对坐标系与绝对坐标系下的预测结果；对于不熟悉场景，则通过最大化期望视口重叠度来确定最终输出。综合评估表明，在未见过视频和跨数据集设置下，AdaBAT的长期预测精度优于七种代表性方法，同时在已见视频上保持精度并实现实时推理，消融实验也验证了各模块的有效性。

---

## 195. ASPIRE: A Weight-Space Programming System via Generalized Schur-Complement Absorption

**arXiv ID:** 2612.29914 | [PDF](https://arxiv.org/pdf/2612.29914v1)

**作者:** Ziyang Huang `[一作]` (Nanjing University), Xiao-Xiao Long `[通讯]` (Nanjing University)

**关键词:** `Artificial Intelligence` `Compression` `Optimization` `Computational Efficiency`

本文提出了 ASPIRE，一种权重空间编程框架，它利用舒尔补（Schur complement）来识别并利用预训练神经网络中的功能性冗余，从而应对以下挑战：新行为应写入何处、权重应如何修改、以及如何保留已有能力。其核心机制——广义舒尔补吸收（G-Schur）——基于这样的洞见：即使神经元全部处于激活状态，当其集体贡献可由其他神经元重构时，它们在功能上仍可能是冗余的；该机制量化腾空所选神经元所需的代价，并在给定局部目标下计算补偿性权重更新以最小化重构误差，同时考虑下游敏感度，并将补偿跨层传播，从而重组稠密网络、释放局部化的可编程容量。被腾空的神经元随后可被移除以实现压缩，或被重新利用来执行新的计算；借助条件激活与跨层信号路由，ASPIRE 能够在现有架构内直接编程实现依赖上下文的行为。作者通过 21 项实验验证了该框架，结果表明：使网络得以压缩的功能冗余同时也提供了获取新功能的容量，揭示了压缩与编程之间的一种基本联系。

---

## 196. Physics Informed Neural Surrogate of Henon Heiles Dynamics for QKD Assisted Pseudo-Random Number Generation and Its Application to Cross Image Encryption

**arXiv ID:** 2612.29908 | [PDF](https://arxiv.org/pdf/2612.29908v1)

**作者:** Subhadip Rana `[一作]` (National Institute of Technology Durgapur), Mrinal Kanti Mandal `[通讯]` (National Institute of Technology Durgapur)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Generation` `Ordinary Differential Equation` `Image` `Physics Related`

随机数对于密码学应用至关重要，尤其是在保护数字图像和视频等消费类多媒体数据的安全性方面。尽管人工神经网络近年来因其捕捉非线性动态的能力而被应用于伪随机序列生成，但其学习过程仅依赖于数据。物理信息神经网络（PINNs）为将物理知识融入学习过程提供了一种框架，本工作研究了经学习的PINN模型能否捕捉Hénon-Heiles系统的混沌特性，并将其用作多图像交叉加密的伪随机数生成器。所提出的方法采用初始权重和偏置经确定性生成的PINN，从而提供额外的安全层，并通过最小化哈密顿方程及能量守恒损失来训练网络。训练完成后，利用四阶龙格-库塔算法对已学习网络的相空间动力学进行数值积分，以生成用于图像加密的伪随机数，其中每个加密阶段的秘密初始状态和置乱参数均由量子密钥分发（QKD）主密钥和逐图像随机数通过SHAKE256导出。所生成的随机序列采用NIST测试、自相关测试和0-1测试进行评估，而加密性能则通过熵、直方图分析、NPCR、UACI、相关性、PSNR和SSIM等指标进行评价。

---

## 197. ViRaD: Learning 4D Radar Semantics from Vision Foundation Model with Geometric Consistency

**arXiv ID:** 2612.29900 | [PDF](https://arxiv.org/pdf/2612.29900v1)

**作者:** Samuel Harding `[一作]` (CSIRO Robotics), Peyman Moghadam `[通讯]` (CSIRO Robotics)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Autonomous Driving` `Knowledge Distillation` `Representation Learning` `Depth Estimation` `Image` `Point Cloud` `Multimodality`

本研究针对4D毫米波雷达点云逐点语义分割所面临的挑战——点云稀疏、噪声大且缺乏充足标注——提出了ViRaD框架。该框架利用同步采集的相机图像作为训练阶段的稠密监督信号，将视觉基础模型中的表征蒸馏至雷达网络，而在推理阶段无需视觉输入。作者发现，简单的点到像素蒸馏无法取得优于从头训练的效果，其原因在于投影后的雷达回波与图像中对应同一物理表面的区域之间存在几何不一致性。为此，ViRaD引入了几何一致性过滤器，利用单目度量深度在预训练过程中剔除不可靠的雷达—图像对应关系，并结合一种保持点结构的稀疏雷达骨干网络。在View-of-Delft和MAN TruckScenes数据集上的评估表明，ViRaD持续提升仅使用雷达的语义分割性能，并且在仅使用一半标注数据的情况下即超越了全监督基线方法。

---

## 198. PIMeval-Area: Compositional Area Modeling for DRAM-Based Processing-in-Memory

**arXiv ID:** 2612.29893 | [PDF](https://arxiv.org/pdf/2612.29893v1)

**作者:** Deyuan Guo `[一作]` (University of Virginia), Kevin Skadron `[通讯]` (University of Virginia)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Benchmark`

已发表的DRAM存内计算（PIM）设计所报告的面积数据，因测试条件、估算方法和假设各不相同而无法直接比较。PIMeval-Area通过提供一个一阶成本建模框架来解决这一问题，该框架在统一假设下估算新增PIM硬件的面积：统计新增PIM组件的晶体管数量，按位线、子阵列和存储体进行复制组合，并利用显式的逻辑晶体管与存储单元面积比因子将总量转换为归一化面积。所得估算结果旨在用于相对比较，而非预测实际芯片面积。将该框架应用于代表性设计后发现，子阵列形状和新增硬件的复制层级对面积开销有显著影响。结合一个独立的INT8延迟模型，PIMeval-Area可在子阵列级并行度和向量长度维度上开展面积-性能设计空间探索。

---

## 199. EventVLA: Where Actions Meet the World

**arXiv ID:** 2612.29910 | [PDF](https://arxiv.org/pdf/2612.29910v1)

**作者:** Dian Zhou `[一作]`, Yipeng Tang `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Flow-based Model` `Multimodality` `Sequential`

通过在大规模操作数据集上进行模仿学习训练的连续视觉-语言-动作（VLA）策略，往往将其大部分监督信号耗费在重复的自由空间运动上，而非那些真正具有物理意义的接触时刻——正是这些接触时刻围绕诸如到达某个三维点、闭合或张开夹爪等离散空间交互来组织整个操作过程。EventVLA 通过将夹爪状态转换事件直接引入连续 VLA 训练作为辅助空间目标来解决这一问题：对每条机械臂独立地识别下一个已示教的夹爪事件，并训练一个轻量级预测头（52.8 万参数，仅占策略的 0.023%，且不增加任何前缀 token），从共享的多模态前缀中预测世界坐标系下的三维工具中心点（TCP）位置；与此同时，流匹配动作专家保持不变，且该辅助分支在推理阶段被移除，从而带来零部署开销。在 9 类 RoboDojo 双臂任务、共 14 种受控配置（约 18,900 次主试验）上，EventVLA（G-next-mask）取得了 31.73 的宏平均任务得分和 23.47% 的二元成功率（在独立复评中为 32.34 和 23.77%），在 9 类任务中的 7 类上优于未经修改的 π₀.₅（29.44 / 22.52%），并在 7 类上优于固定偏移的 t+50 TCP 监督（29.99 / 22.01%），而在该测试设置下，事件对齐的稠密 DINOv2 基线则降至 19.54。对检测到的夹爪事件进行的全数据集分析进一步揭示了三个目标选择策略的重要性：搜索超出 50 步动作视野范围的事件、屏蔽交互之后的尾部片段，以及将事件锚定在运动稳定终点而非运动起始时刻。

---

## 200. Failure Has a Footprint: Rethinking Sidewalk Robot Failure in Public Space

**arXiv ID:** 2612.29962 | [PDF](https://arxiv.org/pdf/2612.29962v1)

**作者:** Kaizhen Tan `[一作]` (New York University), ChengHe Guan `[通讯]` (NYU Shanghai)

**关键词:** `Robotics` `Robotic Intelligence` `Safty and Privacy`

随着服务机器人进入公共街道，其故障可能阻碍行人通行，并对依赖连续无障碍通路的残障行人造成不成比例的影响；然而以往的人机交互研究主要关注机器人如何传达故障并寻求帮助，而非故障机器人停在哪里、其对行人可达性的影响以及通行恢复问题。作者基于三种能力提出了一个公共机器人故障的多尺度分析框架：机器人残余移动能力、城市空间可供性和制度性恢复能力，并分别通过机器人层面仿真、人行道网络空间审计以及机器人法规与市政障碍记录分析加以考察。仿真结果表明，有限的残余移动能力可改善行人净空宽度，但在2米的重新定位预算下，以最大化净宽为目标的策略与兼顾可达性的重定位策略所得的行人净空相近，而前者在16.8%的停靠点上会遮挡无障碍设施，后者仅为0.6%。残余移动能力的收益受城市空间可供性的制约：纽约28.0%的人行道长度位于没有符合宽度要求的停靠位置的路段上，且最近的合格路段往往超出局部重定位的可达范围。在制度层面，近期城市法规对机器人滞留或故障响应设定了30分钟时限，而市政关于其他人行道障碍的记录显示，行政处置往往以天为单位，且很少记录通行恢复的时间。作者得出结论，安全的故障处置依赖于更广泛的机器人—城市—制度系统，需要在机载故障应对策略、城市部署条件与制度性通行恢复流程之间实现协同。

---

## 201. Evaluating Tranquillitatis in Omega-1B: Whole-Book Prediction and Exact Recall with 2 KiB of State per Stream

**arXiv ID:** 2612.29956 | [PDF](https://arxiv.org/pdf/2612.29956v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Compression` `Computational Efficiency` `Recurrent Neural Network` `Large Language Model` `Text` `Sequential` `Benchmark`

本工作评估了 Omega-1B 模型在全书预测与精确回忆方面的表现，该模型每条数据流仅保留 2 KiB 的历史。在 100 本 PG-19 测试书籍上，当续写目标从 20 亿增至 100 亿时，合并损失从每字节 2.71052 比特（BPB）降至 2.33277 BPB；在 24 本经筛选的书籍上也有类似改善（从 2.72016 降至 2.33394 BPB），且每一本书的性能均有所提升。在 1,283 个预留的 LAMBADA 样本上，精确补全数从零增至一，且最后 32 个 token 即足以给出该答案。在合成敏感性测试中，将查询前 4,096 个 token 处的一个数字改变后，全部 144 对样本的输出分布均发生变化；后一模型在无任何提示的情况下对两个版本均能正确作答的样本对数为零，而在提供显式记录后为 112 对。在另一项对比实验中，六个参数量均约为 255 万的模型在相同的 524,288 个目标上训练，Omega 与 RWKV-7 在 192 篇新文档上取得了两个最低的合并 BPB 值（分别为 2.6121 和 2.6532）。

---

## 202. Reducing KV Cache Restoration Stalls in LLM Serving

**arXiv ID:** 2612.29939 | [PDF](https://arxiv.org/pdf/2612.29939v1)

**作者:** Hyunmok Choi `[一作]` (Korea University), Gyeongsik Yang `[通讯]` (Korea University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文研究了大语言模型服务中KV缓存恢复与推理重叠执行时所导致的推理停顿问题，发现现有方法可使首token平均生成时间（TTFT）达到理想恢复情况下的24倍。作者识别出造成这些停顿的三个根本原因：CPU上过多的拷贝提交开销、DMA引擎上的队头阻塞，以及流多处理器（SM）上的资源竞争。为解决这些瓶颈，他们提出了Perry——一种KV缓存恢复引擎，它通过将延迟敏感的模型输入传输与大批量KV缓存传输相隔离，并把细粒度拷贝聚合为大型DMA传输、随后以轻量级的GPU本地散射方式完成分发，从而协调CPU、DMA引擎与SM之间的数据移动。实验结果表明，与当前最先进的方法相比，Perry将平均TTFT降低了15%–96%，将平均端到端延迟降低了5%–92%，同时达到了可用PCIe带宽利用率的95%。

---

## 203. Fast Reward Evaluation in Reinforcement Learning via Simulation Optimization

**arXiv ID:** 2612.29901 | [PDF](https://arxiv.org/pdf/2612.29901v1)

**作者:** Haosheng Chen `[一作]` (East China Normal University), Jun Luo `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Large Language Model` `Text`

强化学习依赖奖励函数来确定策略被优化以学习何种行为，而不同的候选奖励可能导致截然不同的策略性能，这使得奖励评估成为关键环节，但同时也是计算开销高昂的步骤，因为它通常需要为每个候选奖励分别训练一个独立的策略。为解决这一瓶颈，作者将奖励评估重新表述为运筹学中的仿真优化问题，具体地将其建模为一个序贯预算分配问题，并提出了一种名为"快速奖励评估"（Fast Reward Evaluation）的方法，该方法将最优计算预算分配（Optimal Computing Budget Allocation, OCBA）加以改造，用以指导训练预算在各候选奖励函数之间的分配。在稀疏奖励强化学习、自动奖励生成以及大语言模型推理任务上的实验结果表明，该方法显著提升了评估效率，并能在相同计算预算下更可靠地识别出高质量的奖励函数。

---

## 204. AGEN-Compiler: An Agent-Assisted Meta-Compiler for Neural Network Accelerators

**arXiv ID:** 2612.29913 | [PDF](https://arxiv.org/pdf/2612.29913v1)

**作者:** Zhouhua Xie `[一作]` (Stanford University), Priyanka Raina `[通讯]` (Stanford University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `AI Code Assistant` `Convolutional Neural Network` `Transformer` `Large Language Model` `Agentic AI` `Image` `Text`

构建定制神经网络加速器通常需要大量专家投入来开发编译器，以将工作负载高效映射到各个目标硬件上；尽管大语言模型智能体能够编写高效的内核，但每当工作负载形状、量化方案或硬件发生变化时，它们都会重复进行搜索与验证。AGEN-Compiler 通过充当元编译器来解决这一问题：智能体针对每种加速器只需编写一次硬件相关组件和性能模型，此后由一个共享的解析式核心推导出后续工作负载的映射，无需智能体再次介入。在 Gemmini 上，一次自主运行所生成的编译器执行 ResNet-18 的速度比由智能体直接编写的代码快 1.40 倍。在 Trainium2 上，为 14 个内核构建的专家引导式编译器无需调优即可编译全部 28 个新形状，运行 Llama-3.1-8B 和 Qwen3-8B 的速度达到厂商库的 0.90–1.13 倍。此外，在相同面积预算下，与 AGEN-Compiler 协同设计的加速器平均比依赖智能体编写映射的加速器快 1.4–1.9 倍。

---

## 205. CloudCover: Enforcement of Multi-Hop Network Connections in Microservice Deployments

**arXiv ID:** 2612.29902 | [PDF](https://arxiv.org/pdf/2612.29902v1)

**作者:** Dalton A. Brucker-Hahn `[一作]` (Sandia National Laboratories), Yuede Ji `[通讯]` (University of Texas at Arlington)

**关键词:** `Cryptography and Security` `Safty and Privacy`

微服务架构因其在云端与容器化环境中构建大规模分布式系统的广泛应用而日益普及，但随着部署规模与复杂度的不断增长，现有的访问控制机制难以应对随之而来的安全挑战，尤其难以刻画复杂的多跳依赖链，从而使系统暴露于对抗性攻击之下。为弥补这一不足，作者提出了 CloudCover——一种访问控制机制与强制执行框架，它采用"验证在环"（verification-in-the-loop）的方法，对微服务的操作与行为进行全局、覆盖整个部署范围的分析，并通过控制流完整性检查来缓解多跳威胁。作者在真实场景（如 Istio 的开源微服务示例）以及每秒 10,000 次请求的合成网络负载条件下，针对领域内相关的多跳威胁对 CloudCover 进行了评估。结果表明，CloudCover 适用于真实部署，且无需管理员修改微服务代码，不过该摘要并未报告具体的量化安全指标或性能开销数据。

---

## 206. Does the LLM Earn Its Place? Benchmark Validity and a Deployable Cascade for LLM-Based CVE Triage

**arXiv ID:** 2612.29935 | [PDF](https://arxiv.org/pdf/2612.29935v1)

**作者:** Kazi Samin Mubasshir `[一作]` (Purdue University), Yi Fan `[通讯]` (Amazon Web Services)

**关键词:** `Cryptography and Security` `Classification` `Computational Efficiency` `Anomaly Detection` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文研究了将新披露的CVE漏洞分诊归入远程代码执行（RCE）、服务端请求伪造（SSRF）和XML外部实体（XXE）三类这一难题——该任务对网络威胁情报团队至关重要，因为这三种类型最常被串联用于窃取云凭据。作者指出，现有基于大语言模型的评估在该任务上存在两方面不足：一是缺少与词法基线的对比，二是缺乏可供运营人员使用的可靠升级信号，因为模型自报的置信度既未校准又依赖具体模型，而且仅提示词中的空白字符变化就能使准确率发生偏移。为解决这些问题，作者提出了一种级联架构：仅当基于正则表达式的分类器无法从CVE描述中识别出类别时才调用大语言模型；一种可审计的、基于编码手册的标注方法，用以约束化的规则应用取代自由形式的分类；以及对三种选择性预测信号的系统的比较，用于判定何时进行升级。在一个包含1,446条CVE的数据集上，该级联架构达到0.963的准确率，同时仅将7.3%的条目路由至大语言模型，作者报告称其以极低的推理成本优于纯关键词基线和对所有条目均使用大语言模型的做法。在所考察的三种选择性预测信号中，跨多次运行的标签一致性被发现是校准效果最好的升级信号。

---

## 207. Clustering based Pseudo Labeling Strategy for Class Incremental Unsupervised Domain Adaptation

**arXiv ID:** 2612.29888 | [PDF](https://arxiv.org/pdf/2612.29888v1)

**作者:** Chorong Park `[一作]` (Korea University), Hyunsoo Song `[通讯]` (KyungHee University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Representation Learning` `Image`

本文研究了类增量无监督域适应（CI-UDA）这一挑战性问题：模型利用有标注的源数据适应无标注的目标域，但在目标数据处理完毕后无法再次访问，从而产生灾难性遗忘。现有方法借助原型（prototype）来保留目标样本以实现持续访问，但这些原型也可能存储无效知识，阻碍新类别的学习——作者将这一问题称为"负迁移"。为了在保留有用知识与提升训练准确率之间取得平衡，作者提出了一种基于聚类的伪标签策略（CPL），并实现了名为CPL-GMM的具体方法，该方法利用高斯混合模型进行聚类。作者在Office-Home-CI数据集上针对多种迁移场景进行了评估，结果表明该方法能够有效提升整体训练平均准确率。

---

## 208. Fair-LoRA: A Unified LoRA Framework for Fairness-Aware Medical Vision-Language Model Fine-Tuning

**arXiv ID:** 2612.29898 | [PDF](https://arxiv.org/pdf/2612.29898v1)

**作者:** Zijian Gu `[一作]` (University of Rochester), Jiang Bian `[通讯]` (Indiana University School of Medicine)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Computational Efficiency` `Optimization` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality` `Biomedical Data`

在人口分布不均衡的临床数据集上对视觉-语言模型进行微调，可能会放大不同患者子群体之间的性能差异，而现有依赖全模型微调的公平性干预方法对于数十亿参数的基础模型而言往往难以实际应用。为解决这一问题，本文提出了Fair-LoRA，这是一个统一的框架，通过低秩适配（Low-Rank Adaptation）融入多种公平性目标，具体包括群体感知重加权（GroupDRO-LoRA）、公平性正则化（FR-LoRA）以及结合两者的混合策略（HF-LoRA）。该方法利用软准确率——一种子群体准确率的可微近似——来实现基于子群体准确率差距的公平性正则化项的梯度优化。在跨族裔组的青光眼检测和跨种族的心脏扩大检测实验中，Fair-LoRA在仅更新不足0.5%模型参数的情况下有效缩小了子群体间的准确率差距，表明参数高效性与公平性可以兼容，并为在资源受限的临床场景中部署公平的医疗人工智能系统提供了支持。

---

## 209. The Hub Is Not a Neutral Relay: What Commercial Matter Ecosystems Do With Administrative Authority

**arXiv ID:** 2612.29906 | [PDF](https://arxiv.org/pdf/2612.29906v1)

**作者:** Kevin Desai `[一作]` `[通讯]` (Independent Researcher), Kevin Desai (Independent Researcher)

**关键词:** `Cryptography and Security` `Safty and Privacy`

本文研究了商业智能家居生态系统如何处置 Matter 置于每个已配对网关信任边界内的管理权限——在该边界内网关持有 fabric 凭证并签发经认证的命令——以及一个设备能否在资源受限的芯片上以可接受的代价与信任边界之外的网关保持完全互操作性。作者指出，Matter 规范允许控制器读取共同管理员的身份，却无法获知其权限级别或认证方式，因此他们通过读取设备自身的存储来测量两个商业生态系统。他们发现，其中一个生态系统会搁置移除命令，并在设备重新可达后约四十秒才予以执行；另一个生态系统则在两套独立的证书根下维持两个 fabric，而其应用程序仅提及其中之一。当设备不可达时尝试移除，两个 fabric 均未被撤销，并在 71.8 小时后仍然存续；而当设备可达时尝试移除，被命名的那个 fabric 会被撤销，但未命名的那个在全部四次试验中均存活下来，在作者核查的两次试验中仍保留完整的管理权限。权限还能在经由属于另一位管理员的边界路由器所中继的 Thread 网络被完全更换后依然存续，这意味着网络隔离并不能削弱权限。针对这些问题，作者提出在标准 Matter 集群之外增设一条控制路径，而非取代它们，使网关能够延迟但不能伪造命令；该机制在已占用 79.8% 的 nRF52840 上耗费 20,212 字节闪存和 3,584 字节随机存取存储器，每条命令的延迟约为 40 毫秒。

---

## 210. Look Where You Reason: Reasoning-Guided Spatial Grounding for Distilling Reasoning Segmentation Models

**arXiv ID:** 2612.29883 | [PDF](https://arxiv.org/pdf/2612.29883v1)

**作者:** Wanjun Du `[一作]` (Beijing Jiaotong University), Shunli Zhang `[通讯]` (Beijing Jiaotong University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Knowledge Distillation` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Chain-of-Thought` `Image` `Text` `Multimodality`

本文研究推理分割任务，该任务要求多模态大语言模型通过视觉推理来识别并分割目标区域，而现有方法存在推理不准确以及推理正确与空间定位正确之间不匹配的问题。作者提出了 Look Where You Reason，一个仅在训练阶段使用的框架，包含两个组成部分：双视图同策略蒸馏（DV-OPD），其中教师模型将目标裁剪区域的证据与完整图像相结合，在学生模型生成的轨迹上为推理过程和答案提供词元级监督，从而增强学生模型仅凭完整图像对目标进行推理的能力；以及推理引导的空间定位（RSG），它对推理引导的空间路由进行监督，将推理表征显式地链接到特定的图像区域，生成一种定位记忆，用于引导边界框预测，并使定位学习能够间接监督推理表征。这两个组件仅在训练期间使用，不增加任何推理开销。实验表明，3B 模型的性能优于所有使用相同骨干网络的方法，4B 模型在 ReasonSeg 测试集上取得了 70.7% 的 gIoU 和 65.9% 的 cIoU，甚至超过了 7B–13B 规模的模型，且这些改进可泛化到不同的模型系列和规模。

---

## 211. SpadeTS: Stable Pattern-Guided Delay Estimation for Multivariate Time Series Forecasting

**arXiv ID:** 2612.29960 | [PDF](https://arxiv.org/pdf/2612.29960v1)

**作者:** Binqing Wu `[一作]` (Ant Group), Xiangfei Qiu `[通讯]` (East China Normal University)

**关键词:** `Artificial Intelligence` `Optimization` `Graph Neural Network` `Time Series` `Graph`

本文研究了多元时间序列预测所面临的挑战，该任务需要同时建模变量之间依赖关系的强度以及这些依赖关系生效的延迟。作者指出，现有方法倾向于从瞬时观测值中估计延迟效应，从而忽略了支配延迟如何产生并随时间持续存在的稳定结构。为此，他们提出了SpadeTS，一个稳定模式引导的延迟估计框架，通过两个专门的模块显式地引入变量间传播结构和变量内周期性：传播延迟图（Propagation Delay Graph），用于识别变量之间稀疏的、成对特定的滞后并自适应地建模其带符号的效应；以及周期性延迟偏置（Periodic Delay Bias），用于依据周期结构对输入进行划分，并应用可学习的循环延迟核来捕捉由局部时间邻近性和周期性重复引起的变量内延迟。在10个数据集上开展的综合实验证明了SpadeTS的有效性，作者报告其相对于最强基线模型的平均均方误差改善了10.44%。

---

## 212. Early Memories Don't Fade Easily: On the Difficulty of Unlearning Pretraining Knowledge

**arXiv ID:** 2612.29954 | [PDF](https://arxiv.org/pdf/2612.29954v1)

**作者:** Ali Ebrahimpour Boroojeny `[一作]` (University of Illinois at Urbana-Champaign), Varun Chandrasekaran `[通讯]` (University of Illinois at Urbana-Champaign)

**关键词:** `Machine Learning` `Safty and Privacy` `Data-Centric Learning` `Transformer` `Large Language Model` `Text`

机器遗忘旨在从已部署的模型中消除特定训练数据的影响，但现有基准通常是在预训练之后通过一个简短的微调阶段引入遗忘集，因而主要评估的是对近期习得知识的移除。本文考察了针对预训练阶段本身所接触数据的删除请求是否同样难以实现，并假设：较早引入且在训练全过程中持续被维护的数据会与后续反复复用的表征更紧密地融合，而较晚引入的数据则只引发更为局部的改变。作者在一个两层线性模型上给出了理论分析，表明遗忘数据被引入得越早，经由共享的特征方向，参数就会越大地偏离仅保留（retain-only）解，从而在函数空间差异上建立起一个单调序关系，并给出一个依赖于阶段的几何遗忘代价下界。在实证方面，作者从零开始训练语言模型并控制遗忘集的引入时机，发现在不同模型、不同遗忘方法和不同评估指标下，预训练早期阶段所维持的知识始终比后期引入的同类知识更难被移除。这些结果表明，两个模型可以以相似的方式拟合相同的遗忘数据，但依据数据进入训练的时机不同，这些知识在其参数中的表征方式以及被移除的难易程度可能存在显著差异。

---

## 213. Learning under Target-Dependent Erasure: Risk Laws and Shift Propagation in Millimeter-Wave Pose Sensing

**arXiv ID:** 2612.29965 | [PDF](https://arxiv.org/pdf/2612.29965v1)

**作者:** Shuntian Zheng `[一作]` `[通讯]` (University of Warwick), Shuntian Zheng (University of Warwick)

**关键词:** `Information Theory` `Pose Estimation` `Domain Adaptation` `Optimization`

本文研究了当基于毫米波雷达的人体姿态感知出现目标依赖性擦除（即由姿态自身造成的遮挡会移除关于某些身体部位的信息）时，分布偏移如何通过估计器所学到的先验进行传播。作者表明，当总体发生变化而传感器保持固定时，这种偏移会通过两条途径影响到未被测量的身体部位：一是可见部位的收缩偏差经由条件先验传播开来，二是条件先验本身发生了改变。对于高斯先验，在没有目标数据的情况下，所传播的偏差在极小极大意义下是不可避免的，其极小极大遗憾等于一个量级为 σ²βJ 的传播因子（其中 βJ < 2 是信息量的下尾指数，σ² 是噪声水平）与一个量级为 1/N 的估计因子（N 为无标注目标观测数量）的乘积；要将该遗憾减半，需要将目标数据增加一倍，或者增加 3.01/βJ dB 的信噪比。在自遮挡擦除情形下，还存在一个称为"自遮挡代价"的额外分量，它既不取决于噪声水平，也不取决于目标观测的数量。相同的信息特征决定了贝叶斯风险，该风险按 σ² min(β, mT, 1) 的速率衰减，其中涉及姿态相关增益的下尾以及在 T 次观测（视图）上的闪烁特性。在真实姿态上进行的精确贝叶斯计算重现了这些理论速率，而在两个公开毫米波数据集上的实验表明，训练得到的网络会将其源域条件先验应用于自身的可见估计，其超额风险随噪声水平增长，增长速率与风险的速率相当。

---

## 214. TRIM: Training-Free Retrieval from Intermediate Model States

**arXiv ID:** 2612.29933 | [PDF](https://arxiv.org/pdf/2612.29933v1)

**作者:** Runpu Wang `[一作]` (Lingnan University), Haoran Xie `[通讯]` (Lingnan University)

**关键词:** `Information Retrieval` `Retrieval` `Computational Efficiency` `Representation Learning` `Transformer` `Large Language Model` `Text`

大语言模型的中间层在作为单一向量读出时，往往在稠密检索中表现不佳，而其根本原因尚不明确：究竟是这些层缺乏检索相关信息，还是原生读出方式未能将其捕获。为探究这一问题，作者提出了TRIM——一个无需训练的框架，结合理论分析与检索干预，绕过单向量池化，转而在浅层状态上进行词元级匹配。他们发现，即使是非常浅的层，尽管原生读出方式下性能接近于零，仍能恢复可观的检索性能，这表明检索相关证据已经存在，但分散在各个词元之中。利用模型自身的注意力机制重新聚合词元状态，可显著提升中间深度的单向量检索效果，说明不完整的聚合限制了原生读出的表现；而在更深的层上，无需训练的几何校准可进一步提升检索质量。这些结果揭示了随深度变化的阶段性转变：从分布式检索证据，到聚合不完整，再到几何失配。将基于注意力的读出与几何校准相结合，构建无需训练的早退检索流程，作者报告称，在不更新主干网络、不使用相关性标签的情况下，该流程在七个数据集上保留了全深度nDCG@10的91.6%，并在其计时设置中将查询编码时间缩短了26.8%–30.5%。

---

## 215. Which Answers does Option Rotation fix? Reference-dependent Gains after Medical VLM Fine-tuning

**arXiv ID:** 2612.29955 | [PDF](https://arxiv.org/pdf/2612.29955v1)

**作者:** Wang Jingxin `[一作]` `[通讯]` (Institute of Neuroscience, Chinese Academy of Sciences), Wang Jingxin (Institute of Neuroscience, Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Classification` `Domain Adaptation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Vision Language Model` `Image` `Text` `Multimodality` `Biomedical Data` `Benchmark`

本研究考察了跨选项顺序聚合答案能否保留医疗视觉-语言模型在微调过程中获得的具体答案，研究使用2,000道五选项的MedXpertQA-MM题目，并追踪两个连续的决策环节：首先从Qwen2.5-VL-3B到其PMC-VQA适配版本，其次从适配模型的原始回答到跨五种循环选项顺序的聚合结果。五顺序聚合纠正了174个错误，同时引入了128个新错误，净增益为2.30个百分点（95%区间为0.60至4.00），但它仅恢复了242个微调退化中的70个，同时又损失了245个新增正确答案中的106个，这表明聚合既能修复也能削弱微调带来的收益。在聚合结果相对原始顺序发生答案变化的487道题目上，相对于原始顺序它损失了36个正确回答，但相对于随机选取的单一顺序在期望上获得了32.2个正确回答，这区分了替换既有答案的代价与组合多个顺序的价值。当原始顺序仅用于分组、而将其余四种顺序合并时，聚合结果仍比这四种顺序的单一顺序均值高出4.21个百分点，不过在一个规模较小的四选项医疗数据集上，这一对比结果并不确定。在全部五选项题目上，合并相比随机单一顺序增加了0.99个百分点（95%区间为-0.18至2.16），其置信区间包含零，说明选项轮换带来的收益并非在所有题型上都显著。作者建议同时报告相对于原始顺序的比较和相对于随机单一顺序的比较，并附上题目层面的得失情况，以全面刻画答案聚合的效应。

---

## 216. Decision-Aware Bayesian Active Learning with Strictly Proper Scores

**arXiv ID:** 2612.29920 | [PDF](https://arxiv.org/pdf/2612.29920v1)

**作者:** Lan Du `[一作]`, Gang Liu `[通讯]`

**关键词:** `Machine Learning` `Classification` `Optimization` `Data-Centric Learning` `Text` `Biomedical Data`

本文探讨了一个问题：贝叶斯主动学习者应如何为一个仅带来微小概率估计改进、却改变了优选决策的标签赋予价值，并提出了 DUSAL——一种适用于有限动作集合、且为每个"动作—结果"配对指定效用的分类方法。DUSAL-Hard 用归一化贝叶斯价值对严格适当评分的势函数进行增广，所得评分在期望意义上以预测散度与缩放决策后悔之和来惩罚虚报概率；在所述凸函数类内，该恒等式在仿射项意义下唯一确定了这一增广形式。在精确贝叶斯更新下，一个标签的价值可分解为期望预测改进与依据新信息采取行动后的期望价值两部分，而 DUSAL-Soft 还能区分那些不改变优选动作的更新。在受控的有限模型中，这些机制降低了决策后悔，并揭示出其与概率准确性之间的权衡；在五个公开医疗分类任务上，效用函数会影响标签的选择结果；然而，两种变体均未表现出相对于相匹配的预测型规则 BEMPS 的成本降低，且该结论在经 Holm 校正后仍成立。多样化批次在四个任务中的三个上同时降低了 Hard 与 BEMPS 的成本，但其中一个任务涉及文本，其重构后的数据划分在训练集与测试集之间存在重复句子。因此，这些结果将标签选择上的变化与决策上的改进区分了开来。

---

## 217. Weighted k-Server Beyond Uniform Metrics

**arXiv ID:** 2612.29915 | [PDF](https://arxiv.org/pdf/2612.29915v1)

**作者:** Sajad Faghfoor Maghrebi `[一作]` (University of Toronto), Felix Zhang `[通讯]` (University of Toronto)

**关键词:** `Data Structures and Algorithms` `Optimization`

加权k服务器问题询问：是否存在一个仅依赖于k的竞争比的在线算法，其中一次移动的代价为服务器权重乘以所移动的距离。对于两台服务器，此前已知存在常数竞争比。本工作给出了一个确定性算法，对三台服务器而言，在所有正权重情形下实现了低于2^102的竞争比；对于k−1台权重为1的服务器加一台权重为W≥1的服务器这一配置，实现了确定性竞争比2^{k²/2+O(k log k)}，且两者在任意度量空间上均不含加性常数项。对于k≥2且权重任意的情形，作者证明只需与"离线最优解加上用k−1个可自由放置的最轻服务器副本服务请求的最小代价"这一基准竞争即可，并通过拼接（splicing）离线解消除了这一额外项。对于三台服务器，将权重最轻的两台服务器进行配对拼接，只要未命中每个请求的配对数少于八分之一，新的配对便能在不超过其总代价14倍的开销内服务所有请求；作者进一步证明，即使在一维直线上，对于与权重无关的一致界而言，这一阈值是紧的。

---

## 218. Compiling Natural Language Governance into Executable Enforcement Systems for AI Agents

**arXiv ID:** 2612.29911 | [PDF](https://arxiv.org/pdf/2612.29911v1)

**作者:** Sadat Shahriar `[一作]` (AWS AI Labs), Sandesh Swamy `[通讯]` (AWS AI Labs)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Agentic AI` `Text`

本文聚焦于在生产环境中确保AI智能体自主性始终处于组织、安全、隐私与运行约束之内的难题，指出当策略决策依赖于智能体环境的多个面向（如工具参数、用户属性、会话状态以及来自智能体输入或输出的语义信号）时，仅依靠自然语言指令或直接将策略翻译为代码，不足以实现可靠的治理执行。作者提出了一个环境感知的框架：该框架首先构建与策略相关的智能体环境，并在其上生成自然语言治理策略，随后通过构建执行所需的信息，将这些策略编译为可执行的Cedar——一种形式化授权语言。在20个领域、12,000条策略上的评估显示，该框架实现了98.9%的模式有效编译率和92.6%的闭环授权准确率。作者据此得出结论：可靠的智能体治理取决于将策略锚定于其被执行时所处的运行时环境。

---

## 219. A Cold-Start, Regime-Aware Workflow for Time-Series Decomposition

**arXiv ID:** 2612.29912 | [PDF](https://arxiv.org/pdf/2612.29912v1)

**作者:** Rajiv Sambasivan `[一作]` `[通讯]`, Rajiv Sambasivan

**关键词:** `Machine Learning` `Data-Centric Learning` `Explainability and Interpretability` `Time Series` `Benchmark`

本文探讨了一个常见问题：分析人员往往假定时间序列中存在平滑趋势或周期性结构，在未首先验证该假设的情况下即进行分解，当底层变异实际上是随机的时候，这种做法可能保留虚假成分，进而对模型选择与解释产生下游影响。作者提出了tseda，一种面向人类分析人员考察不熟悉的、规则采样的单变量序列的探索性工作流，用于判定平滑的底层结构是否得到数据支持、分解是否合理；若分解适当，则继续进行分解，而当分析表明存在随机持续性或噪声时，则将分析人员引导至适合此类过程的方法。该工作流通过真实世界的精选基准数据集（其预期结果均有独立记录、领域支持或预先设定）以及刻意纳入边缘情形以暴露工作流薄弱环节的模拟研究进行了系统评估。其中十项一致性结果衡量的是与精选基准预期之间的吻合程度，而非针对经独立验证的真实情形进行过程识别的普遍准确性。该软件采用了合理的默认阈值，这些阈值可针对特定使用场景加以调整，作者强调这些阈值并不具有普适性；脆弱性校准同样须遵循面向具体应用的方法，用户应运用本文所演示的方法，针对其预期应用领域刻画工作流的行为表现。

---

## 220. Canvas-VLN: From Future Plans to Execution-Grounded Memories for Vision-Language Navigation

**arXiv ID:** 2612.29957 | [PDF](https://arxiv.org/pdf/2612.29957v1)

**作者:** Hansheng Liang `[一作]` (Huazhong Agricultural University), Ruifang Zhai `[通讯]` (Huazhong Agricultural University)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Representation Learning` `Vision Language Model` `Vision-Language-Action Model` `Image` `Text` `Multimodality` `Sequential`

视觉-语言导航（VLN）要求在连续环境中依据自然语言指令进行长时程、闭环的决策，然而现有的基于轨迹的方法通常将轨迹视为一次性的动作输出，并使用原始观测或文本动作块来表示历史上下文，从而使未来规划与过去的执行经验处于相互割裂的表示空间中。为解决这一问题，Canvas-VLN 提出了一个统一的画布-轨迹导航框架，其中像素轨迹同时充当监督目标、在线规划以及导航记忆。模型在当前的导航画布上预测一条未来的像素轨迹，由一个局部控制器执行该预测的短前缀，而实际走过的路径点会被重投影到历史锚点图像上，从而构建一个门控执行-轨迹记忆（Gated Execution-Trajectory Memory），该记忆依据可见性、路径点预算和转向事件自适应地写入局部轨迹片段，并通过显式的转向状态将相邻的历史锚点连接起来，从而在固定的视觉记忆预算下维持长时程、以执行过程为依据的上下文。这构成了一个"预测-执行-回写"的闭环：预测的未来轨迹在执行后转化为历史证据，并进一步指导后续规划。Canvas-VLN 仅在官方的 R2R-CE 和 RxR-CE 导航演示数据上进行训练，未使用任何额外训练数据或 DAgger 数据增强，在 R2R-CE Val-Unseen 上取得了 53.83% 的成功率，在 RxR-CE Val-Unseen 上取得了 60.56% 的成功率，在仅使用任务特定导航数据训练的方法中，于 RxR-CE 上创造了新的最优水平。

---

## 221. HeLi-Loc: Heterogeneous LiDAR Global Localization for Autonomous Driving Systems

**arXiv ID:** 2612.29948 | [PDF](https://arxiv.org/pdf/2612.29948v1)

**作者:** Ziyue Wang `[一作]` (National University of Defense Technology), Huimin Lu `[通讯]` (National University of Defense Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Pose Estimation` `Classification` `Recognition` `Domain Adaptation` `Simultaneous Localization and Mapping` `Point Cloud`

本文研究了自动驾驶中基于激光雷达的全局定位问题，特别针对现有端到端场景坐标回归（SCR）方法在异构激光雷达传感器上泛化能力差这一挑战——此类方法需要同时记忆场景结构并提取与传感器无关的特征。作者提出了HeLi-Loc，将其描述为首个面向自动驾驶中异构激光雷达泛化的端到端定位框架。该框架将预训练的异构激光雷达地点识别模块集成到流程中，用于初步的片段级场景分类，并结合异构训练的局部特征骨干网络以提升跨传感器定位性能。此外，引入了一种连续监督策略用于片段分类，以增强对片段边界附近模糊性的鲁棒性，并设计了一种由稀疏到稠密的回归机制的稠密增强架构，为位姿估计提供丰富的场景点候选。在异构激光雷达数据集上的实验表明，HeLi-Loc显著优于现有方法，并且在同构设置下也达到了最先进的性能，显示出超越异构场景的广泛适用性。

---

## 222. Precision and Query Complexity in Approximate Verification

**arXiv ID:** 2612.29891 | [PDF](https://arxiv.org/pdf/2612.29891v1)

**作者:** Rayne Holland `[一作]` (Commonwealth Scientific and Industrial Research Organisation), Jason Xue `[通讯]` (Commonwealth Scientific and Industrial Research Organisation)

**关键词:** `Cryptography and Security` `Computational Efficiency` `Optimization`

本文研究了交互式证明验证中查询精度与查询复杂度之间的权衡问题：验证者将计算外包给一个不可信的证明者，但只能进行有限精度的谕示查询——这是数值应用中的一个固有局限，它使得假定精确查询的经典可靠性分析失效。核心挑战在于，一个初始为假的断言中的误差量可能在协议执行过程中不断缩小，从而迫使验证者在更高的单次查询精度与更多的查询次数之间进行权衡。作者研究了多项式（n 个变量）的布尔平均的验证问题，其中谕示查询带有至多为 2^{-b} 的绝对误差，且查询定义域被限制为复数单位圆盘或实数区间 [-1,1]。他们证明，使单次谕示查询达到可靠性误差不超过 2^{-λ} 所需的最小精度 b 为 b = β_K·n + O(√(nλ))，其中 β 在复数圆盘上等于 1，在实数区间上等于 2·log₂(1+√2)。一个引人注目的推论是：当可靠性误差为 1/3 且精度 b = 2n 时，在复数圆盘上一次谕示查询即可，而对于谕示被限制在实数区间上的任何交互式协议，则需要指数多次查询。更一般地，对于精度亏量 m = (nβ_K − b)₊，最优查询次数 Q_K(n,b) 满足 log(1 + Q_K(n,b)) = Θ(1 + m²/n)，从而定量刻画了查询复杂度随精度不足而增长的方式。

---

## 223. Multimodal Fusion on the Boolean Lattice: From Local Context Dependence to Global Higher-Order Interactions

**arXiv ID:** 2612.29940 | [PDF](https://arxiv.org/pdf/2612.29940v1)

**作者:** Yiwei Qu `[一作]` (South China University of Technology), Shoubin Dong `[通讯]` (South China University of Technology)

**关键词:** `Artificial Intelligence` `Classification` `Segmentation` `Representation Learning` `Multimodality` `Biomedical Data` `Text` `Benchmark`

本文研究了多模态融合问题，其中某一模态的边际贡献取决于其他模态是否已经存在——这一性质被称为上下文依赖性。作者表明，将融合视为定义在模态子集上的向量值集合函数，可以揭示出上下文依赖性等价于二阶或更高阶的交互作用，并据此在模态子集的布尔格上建立了多模态融合的表述形式，通过结构化的局部上下文依赖性来刻画全局高阶交互。在该表述的基础上，他们提出了LatFuse方法，该方法在布尔格上以自底向上的方式为每个模态子集构建融合表示，并将单模态扩展作为可复用的融合单元。在涉及三个或四个模态的四项基准任务上——涵盖多组学分类、情感分析和语义分割——LatFuse在所有任务指标上均优于最强的基线方法。此外，由于LatFuse显式地构建了每一个子集状态，它能够直接在子格上进行推断，并在大多数模态缺失条件下表现出比基线方法更强的鲁棒性；在合成任务上，它能在很大程度上恢复已知交互的阶数，从而支持了关于高阶交互的分析。

---

## 224. Speckle, Looks, and Coherent Nuisance: The Sample Complexity of Learning from Coherent Wireless Measurements

**arXiv ID:** 2612.29951 | [PDF](https://arxiv.org/pdf/2612.29951v1)

**作者:** Shuntian Zheng `[一作]` `[通讯]` (University of Warwick), Shuntian Zheng (University of Warwick)

**关键词:** `Machine Learning` `Pose Estimation` `Domain Adaptation` `Optimization` `Multimodality`

本文研究了从毫米波雷达测量中学习人体姿态的样本复杂度问题，其中感知信号在身体各部位之间是异质的、在帧间是间歇性的，并且进一步受到姿态自身引起的自遮挡的退化影响。作者分析了分布偏移——即总体发生变化而传感器不变——如何通过估计器对训练先验的依赖进行传播，识别出两条传播通道：可见部位中的收缩偏差经由条件先验传播，以及条件先验本身的变化。对于高斯先验，在没有目标数据的情况下，所传播的偏差在极小极大意义下被证明是不可避免的，其极小极大遗憾的阶为传播因子（量级为 σ²β_J，其中 β_J < 2 是信息的下尾指数，σ² 是噪声水平）与估计因子（量级为 1/N，N 为无标注目标观测数量）的乘积；要使该遗憾减半，需要将目标数据增加一倍，或增加 3.01/β_J dB 的信噪比。在自掩蔽擦除情形下，识别出一个额外的组成部分，称为"自掩蔽代价"，它既不依赖于上述传播因子也不依赖于估计因子。相同的信息特征决定了贝叶斯风险，其衰减阶为 σ² min(β, mT, 1)，其中涉及姿态相关增益的下尾以及在 T 次观测（视图）上的闪烁特性。在真实姿态上进行的精确贝叶斯计算重现了这些理论速率，而在两个公开毫米波数据集上的实验表明，训练得到的网络会将其源域条件先验应用于自身的可见估计，其超额风险随噪声水平增长，增长率与风险本身的增长率相当。

---

## 225. Learning Beyond the Endpoints: Benchmarking and Learning Transition-State-Informed Reaction Representations

**arXiv ID:** 2612.29929 | [PDF](https://arxiv.org/pdf/2612.29929v1)

**作者:** Chaolong Wang `[一作]` (Tsinghua University), Shuquan Ye `[通讯]` (Shenzhen Loop Area Institute)

**关键词:** `Machine Learning` `Representation Learning` `Drug Discovery` `Data-Centric Learning` `Graph Neural Network` `Graph` `Benchmark`

本文研究了在化学机器学习任务中，过渡态（TS）信息究竟能为反应表征带来多大收益——因为仅从反应物和产物结构中学习，会使中间转化过程缺乏充分刻画。作者提出了过渡态信息引导的表征学习框架（TSIRL），包括一个基准测试与学习框架，由四个经过审核的反应数据集组成，其中反应物、产物与过渡态结构相互对齐，并配有固定划分以及用于反应能垒预测的五项评价指标。作者考察了两种以端点为条件的部署策略，用于复用同一个在反应物、产物及参考过渡态结构上以能垒为监督信号训练得到的共享分子编码器：一是编码器迁移，即在反应物—产物（RP）预测器内部对编码器进行适配；二是生成式过渡态预测，即利用已有的生成器提供过渡态输入，再送入冻结的RP-TS预测器。在四个数据集和六种编码器上，直接访问过渡态信息与编码器迁移均能降低平均MAE，但迁移带来的增益较小，且其统计学支持程度不一。在Grambow数据集的分组随机划分和未见骨架族测试划分上，React-OT与TS-DFM在全部六种编码器上均取得低于编码器迁移的平均MAE，表明这两种策略为在端点条件部署下利用过渡态信息提供了互补途径。

---

## 226. AuthDiff: Measuring and Constraining Authorization Drift in LLM Agents

**arXiv ID:** 2612.29904 | [PDF](https://arxiv.org/pdf/2612.29904v1)

**作者:** Zhiyuan Li `[一作]` (Institute of Software, Chinese Academy of Sciences), Xiang Ling `[通讯]` (Institute of Software, Chinese Academy of Sciences)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Large Language Model` `Agentic AI` `Text`

大语言模型智能体在执行过程中会动态更新其授权策略，以适应工具返回结果所揭示的任务需求，然而现有的智能体安全评估仅关注攻击成功率和任务完成度，策略本身的变化却未被度量。本工作识别并定义了授权漂移（authorization drift）这一现象，即连续的策略更新会允许那些最初被拒绝、且并无相应可信授权依据的请求，从而可能使监控器在后续放行消息、文件变更或转账等操作时超出初始授权边界，即便任务成功完成且注入攻击被成功拦截。作者提出了AuthDiff框架，通过比较每次更新前后对相同请求的决策来度量和约束漂移，将策略扩展与初始策略及可信授权进行核验，并采用在线防护机制拒绝被标记的更新。研究在两种动态授权系统中观察到漂移现象，其中Progent下所有十一个受评估的智能体模型均表现出漂移。在GPT-5.6-Luna上，防护机制使每次更新的漂移事件减少了86.9%，同时成功完成的任务数量保持不变，表明约束授权漂移对于保障大语言模型智能体在整个任务执行过程中的安全性至关重要。

---

## 227. Bounding the Illusion: A Formal and Empirical Account of Precision Inflation, Reproducibility, and Robustness in Provenance-Based Intrusion Detection

**arXiv ID:** 2612.29907 | [PDF](https://arxiv.org/pdf/2612.29907v1)

**作者:** Oussama Benreskallah `[一作]` (Ecole Nationale Superieure d'Informatique), Karima Amrouche `[通讯]` (Ecole Nationale Superieure d'Informatique)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Adversarial Attack` `Graph Neural Network` `Graph` `Benchmark`

基于溯源图的入侵检测系统在DARPA基准数据集上经常报告出0.90以上的精确率，但许多检测器只有在攻击完成传播之后才能识别出攻击，因此告警可能指向真实攻击节点附近的节点而非攻击节点本身，于是若干研究将落在真实攻击节点两跳以内的检测结果视为正确。本文研究了这种两跳匹配约定如何抬高所报告的精确率，推导出了一个与分布无关的界，表明该膨胀因子始终不小于1，且其上界为真实攻击节点周围两跳邻域的平均规模除以检测器的召回率，且无需对攻击节点在图中的分布方式作任何假设。在实证方面，本文在两跳匹配与严格节点级匹配两种协议下评估了四种入侵检测器，以量化两种协议之间的实际差异。本文还识别出五种会妨碍各研究之间直接比较的标注约定，并对八个近期系统开展了独立的复现性审计，发现其中没有一个能够被完全复现，相关障碍可归为四类。此外，所有受测检测器都被证明易受一类攻击的影响，即在不改变入侵行为本身的情况下修改其周边上下文。针对指标膨胀、复现性有限和鲁棒性不足这三项局限，作者提出了RIGOR——一份旨在使这些问题显式化、并支持在各系统之间进行更可靠比较的检查清单。

---

## 228. TREFIN: Interpretable Financial Forecasting through Typed State Dynamics

**arXiv ID:** 2612.29895 | [PDF](https://arxiv.org/pdf/2612.29895v1)

**作者:** Hongwei Ma `[一作]` (The University of Sydney), Junbin Gao `[通讯]` (The University of Sydney)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Optimization` `Graph Neural Network` `Stochastic Differential Equation` `Graph` `Time Series` `Finance Related`

TREFIN（面向金融预测的类型化关系演化框架）是一种用于可解释金融预测的概率框架，它通过一个基于可观测因子的测量过程，将资产概念、残差依赖性与市场状态关联起来，其中概念与带符号的残差图在针对方向性量与风险类量的不同传播规则下共同演化。未来的观测数据用于监督预测状态，而这些状态是通向一个非对称、重尾收益解码器的唯一信息接口。作者建立了一个系统层面的定理，涵盖不变状态域、分布有效性、有限时域误差传播以及条件下行尺度响应，并给出了显式的五步误差界，用以在既定的扰动与转移缺陷预算下量化局部状态与分布的敏感性。在包含32项资产的FinMultiTime面板数据上，学习得到的概念轨迹在全部15组折外预测期比较中，相较于持续性基准均降低了总体平均绝对误差；不过，在采用匹配的仅验证集均值校准后，收益评分的差异则取决于基准方法与所处时期。此外，将初始图直接向前延拓所得到的对被测量图的预测，比学习更新所得到的预测更为准确，这表明学习式图演化的收益存在某种边界条件。

---

## 229. EnactPhys: Executing Evolving Physical Processes in Video Diffusion

**arXiv ID:** 2612.29952 | [PDF](https://arxiv.org/pdf/2612.29952v1)

**作者:** Zhaoyi Zhang `[一作]` (Peking University), Boyuan Chen `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Video` `Benchmark` `Physics Related`

本研究聚焦于视频生成中的物理控制难题：用户指定的参数需经由一个不断演化的物理过程转化为相应的运动响应，而该过程的效果取决于当前状态——现有参数条件化方法在很大程度上将这一过程隐含化、未予显式建模。作者提出了 EnactPhys，一种面向状态中介式物理过程执行的视频扩散架构，并在刚体场景中加以实例化，其中物体状态通过参数条件化的更新以及物体间交互而演化。作者还提出了 PhysDelta 基准，它在仿真与相匹配的真实世界实验中对物理控制的准确性与选择性进行联合评测。EnactPhys 在 PhysDelta 的全部四项控制指标上均取得最优，在各指标上较最强基线提升 15.0%–37.7%，同时保持了具有竞争力的视频质量与物理合理性。在 Physics-IQ（固体力学）上，它在所有被评测方法中取得最高的 Verified Score；在 MORPHEUS 上，其 Invariance Score 排名第一、Dynamical Score 排名第二。状态干预实验进一步表明，所学到的状态变换可迁移至留出输入，并能在保持原始物理参数不变的情况下，将生成运动引导至目标参数所诱发的效果。

---

## 230. SafeDarwin: Anchored Evolution of Context-Conditioned Safety Memory for Vision-Language Models

**arXiv ID:** 2612.29966 | [PDF](https://arxiv.org/pdf/2612.29966v1)

**作者:** Zhongan Wang `[一作]` (Zhejiang University), Hehe Fan `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Adversarial Attack` `Optimization` `Transformer` `Vision Language Model` `Large Language Model` `Prompt Engineering` `Image` `Text` `Multimodality` `Benchmark`

视觉-语言模型必须拒绝有害请求，同时避免对表面相似的良性请求过度拒绝；自我反思式记忆虽能通过检索过往输入的教训来自适应地调整这种行为，但这种引导却可能反常地破坏那些在没有记忆时本已正确的回答——作者将此类失败称为"适应不良的记忆复用"。通过成对比较，作者将这些失败与跨上下文检索以及从失败回答中提炼出的教训联系起来。为解决这一问题，作者提出了SafeDarwin，这是一个无需训练的框架，它演化出一个由上下文条件化安全策略构成的紧凑种群，每个策略都明确说明其适用情形、不适用情形以及应对方式。该框架引入了一个成对内容评判器作为无标签、仅做决策的适应度函数，其胜/平/负的裁决结果既用于选择最终输出，也用于筛选存活策略；同时引入了锚定演化机制，将种群成员身份与输出可用性解耦：新变体只有在后续输入上赢得净胜次后才被纳入种群，而祖先策略则作为精英个体保留，即使已离开种群仍可竞争输出。在MM-SafetyBench++上对三种骨干模型的评估表明，相对于作者的EchoSafe实验，SafeDarwin将记忆破坏无记忆正确回答的比率从8.1%降至3.4%，并在平均上下文正确率上超越已发表的防御方法（在Qwen2.5-VL-7B上为94.5，EchoSafe为87.9）。该方法在OCR攻击下以及在SIUO上同样领先，并可迁移至Qwen2.5-VL-32B（96.0，EchoSafe为93.5）。锚定演化机制在十二个安全设置中的十个上优于仅保留祖先的变体，且在九个通用基准设置中从未低于后者。

---

## 231. CoWM-Forecast: A Collaborative Occupancy World Model for Dynamic 4D Scene Forecasting

**arXiv ID:** 2612.29959 | [PDF](https://arxiv.org/pdf/2612.29959v1)

**作者:** Jingliang He `[一作]` (Sun Yat-sen University), Xu Zhu `[通讯]` (Shenzhen Loop Area Institute)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Compression` `Representation Learning` `Transformer` `World Model` `Auto Encoder` `Sequential`

仅依赖自车感知的占据世界模型从根本上受限于观测边界，即使被遮挡或超出视野范围的场景元素对相邻网联自动驾驶车辆（CAV）而言是可见的，也无法被可靠预测。为解决这一问题，本文提出CoWM-Forecast，一种面向通信受限场景的协同式4D占据预测世界模型。该系统引入CoTokenizer，利用各CAV间共享的码本将稠密语义占据栅格压缩为离散的鸟瞰图token图，使相邻车辆仅需传输紧凑的token索引而非完整栅格。在预测方面，CoFormer采用跨智能体上下文编码器，对来自相邻CAV的位姿对齐当前token表示进行聚合，并通过时空传播解码器利用当前与历史协同证据预测未来以自车为中心的占据状态。在Co3SOP和CoHFF上的实验表明，CoWM-Forecast持续优于单车世界模型以及以真实未来自车轨迹为输入的单车预测基线方法。与当前最先进的占据预测基线相比，该方法在Co3SOP和CoHFF上跨1秒、2秒和3秒预测时域的平均语义交并比分别取得9.17%和12.52%的相对提升，其中3秒预测时域在这两个基准上分别取得9.86%和13.72%的相对提升。

---

## 232. Rubric Optimization for LLM-Based Automated Grading with Data Synthesis

**arXiv ID:** 2612.29950 | [PDF](https://arxiv.org/pdf/2612.29950v1)

**作者:** Hang Li `[一作]` (Michigan State University), Hui Liu `[通讯]` (Michigan State University)

**关键词:** `Artificial Intelligence` `Data Synthesis` `Optimization` `Data-Centric Learning` `Transformer` `Large Language Model` `Generative Adversarial Network` `Text`

大型语言模型（LLMs）凭借其指令遵循与推理能力，在自动评分（AG）任务中展现出良好前景，近期已有工作尝试利用带标注的学生作答来自动优化评分量规，但其效果往往受限于标注数据的稀缺。为解决这一问题，RODS范式利用LLMs的生成能力合成补充作答，使现有量规优化方法在有限标注条件下仍能稳健运行。本文设计了一种基于一致性的优化机制以抑制合成标注中的噪声，并引入基于生成对抗网络的质量控制（GAQC）模块来提升合成样本的保真度，从而减小分布偏移、增强其与真实学生作答的对齐程度。合成数据与稀缺的人工标注数据被共同纳入一个迭代优化框架，以确保整个过程始终服务于真实作答评分性能的提升。在多个自动评分数据集上的实验表明，RODS能够持续提升量规质量与评分准确率，凸显了其在真实LLM自动评分场景中的有效性与应用潜力。

---

## 233. Machine Learning-Based Physics-Guided Spectral Fusion for Glacier Detection Using Landsat-8 Imagery

**arXiv ID:** 2612.29946 | [PDF](https://arxiv.org/pdf/2612.29946v1)

**作者:** Nafisah Nubah `[一作]` (Dalhousie University), Zahra Sadeghi `[通讯]` (Dalhousie University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Data-Centric Learning` `Convolutional Neural Network` `Transformer` `Image` `Physics Related`

监测极地地区的冰川对于理解冰冻圈动态和海平面上升至关重要，但基于卫星的冰川分割仍面临诸多挑战，包括季节性变化、大气效应、冰川冰与其他地表覆盖类型之间的光谱相似性，以及适用于复杂极地环境的大规模标注数据集的匮乏。作者提出了一种物理信息驱动的光谱融合冰川分割方法，其中引入了自主光谱指数融合选择（Autonomous Spectral Index Fusion Selection，ASFS），该模块通过评估候选光谱指数组合，确定用于区分冰川与非冰川表面的有效融合方案。在留出的格陵兰空间区块上，该方法取得了0.786的精确率和0.894的召回率，预测的冰川阳性比例为2.73%，与格陵兰冰盖测绘项目（GIMP）参考数据中2.40%的冰盖比例高度吻合；在专家标注的DL4GAM高山测试集上，其F1分数达到0.881。作者将该方法应用于西格陵兰的Landsat 8影像，构建了格陵兰冰川物理信息伪标签数据集（GG-PILD），包含2015年和2020年夏季与冬季合成影像中40,836个256×256像素的图块，每个图块均含有二值冰川伪标签、连续融合分数以及有效数据掩膜。为评估这些伪标签的效用，作者以融合派生的标签为监督，在留出的夏季图块上训练了UNet和SegFormer模型，分别取得0.991和0.955的F1分数，表明该方法在大规模自动化冰川标注方面具有潜力，且其伪标签对下游分割任务具有实用价值。

---

## 234. General Arithmetic Circuit Lower Bounds for the Nisan-Wigderson Polynomial

**arXiv ID:** 2612.29936 | [PDF](https://arxiv.org/pdf/2612.29936v1)

**作者:** Zetong Zhu `[一作]` (Dalian University of Technology), Jiankang Ren `[通讯]` (Dalian University of Technology)

**关键词:** `Computational Complexity`

本文针对 Nisan-Wigderson 多项式建立了一般的算术电路下界；在 dq 个变量下，该多项式编码了有限域 F_q 上所有次数小于 d/2 的一元多项式在 d 个不同点处的取值，其中 q 为素数幂，d 为 2 到 q 之间的偶整数。作者证明：在任意域上，当 d→∞ 且 d√(log d)=o(log q) 时，对于一般的扇入为 2 的算术电路（允许自由的仿射输入），其门数下界为 q^{(α−o(1))√d}，其中 α=(√2/3)(1−√(π/2−1))。对于精确计算，一个限制（restriction）论证给出了在任意满足 d→∞ 的偶数 d≤q 序列上关于 dq 的超多项式下界。作者进一步证明，这两个下界都可以推广到任意规模为 q 的字母表 A 上的词集合 C⊆A^d，条件是每一个投影 C→A^I（|I|=d/2）都是双射，且每个词带有任意非零系数。作者通过一种平衡的电路分解从上方界定了同一个欧氏张量价（Euclidean tensor price），并利用唯一填充性与高斯次序统计量从下方界定了它。主要定理及其主要推论已在 Lean 4 中形式化，并将 OpenAI 关于素数域上谱平坦（spectral flats）存在性的形式化定理作为显式前提。

---

## 235. Reliability Filters for Context-Free Z-Grammars and Z-Pushdown Automata

**arXiv ID:** 2612.29927 | [PDF](https://arxiv.org/pdf/2612.29927v1)

**作者:** Sherzod Turaev `[一作]` (UAE University), Wan Heng Fong `[通讯]` (Universiti Teknologi Malaysia)

**关键词:** `Formal Languages and Automata Theory`

本文研究了Z数（由一个等级值与一个可靠性度量构成的数对）中的可靠性分量应如何参与由上下文无关Z-文法和Z-下推自动机（其产生式与转移带有权重，取值于(0,1]^2）所生成的语言的确定。在正则层面，可靠性并不改变有限自动机的生成能力，但会使"最优计算"的选取变为非单调的；作者进而追问在上下文无关层面是否会出现类似情形。文中比较了对加权装置的三种清晰读法：对最优推导的可信度等级设定阈值（层语言）、存在某条推导同时通过可信度检验与可靠性检验（存在性滤波器）、以及要求被选出的最优推导同时通过两项检验（选取滤波器）。作者证明，对任何正阈值而言只有有限多个权重是相关的，这保证了层语言和存在性滤波器仍是上下文无关的。对于可信度阈值低于可靠性阈值的选取滤波器，所得到的滤波器类被证明恰好是上下文无关语言之上的有限差运算层级；当限制为线性Z-文法时，则是线性语言之上的有限差运算层级。由此推出，歧度为2的线性Z-文法可以以滤波器的形式生成语言 {a^n b^n c^n : n >= 1}，且滤波器的空性问题在一般情况下是不可判定的；然而，确定型与无歧义型装置仍分别保持其确定型上下文无关性和上下文无关性，其空性问题也是可判定的。

---

## 236. Optimal Locally Repairable Codes via Matrix-Product Algebraic-Curve Construction

**arXiv ID:** 2612.29926 | [PDF](https://arxiv.org/pdf/2612.29926v1)

**作者:** Yudi Qi `[一作]`, Liming Ma `[通讯]`

**关键词:** `Information Theory`

利用代数几何码构造局部可修复码（LRC）的方法，其码长一直受到仿射平面规模以及曲线固有的 Hasse-Weil 上界的限制，通常只能达到平方阶的码长，从而制约了纠错能力和信息承载能力。本文通过将矩阵乘积码引入代数几何码框架来突破这些限制，改变了传统范式中对单个函数在不同有理点处求值的做法，转而允许在有理点重复使用不同的函数进行求值，从而显著提升了码长。作者为该构造提供了两种结构化途径：第一种利用射影直线和椭圆曲线构造出一族 LRC，其码长达到平方阶，远超任一曲线自身的 Hasse-Weil 上界；第二种利用 Artin-Schreier 曲线构造出一族 LRC，其码长达到立方阶，在可达码长方面较以往基于代数几何的构造有了进一步提升。

---

## 237. GeoFirst: Learning World-Consistent Geometry for Robust Robot Manipulation

**arXiv ID:** 2612.29886 | [PDF](https://arxiv.org/pdf/2612.29886v1)

**作者:** Hongxiao Yu `[一作]` (Institute of Automation, Chinese Academy of Sciences), Zhaoxiang Zhang `[通讯]` (Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Robotics` `Depth Estimation` `Representation Learning` `Robotic Intelligence` `Transformer` `Contrastive Learning` `World Model` `Image` `Video` `Multimodality` `Benchmark`

本文针对现有具身智能世界-动作模型（WAMs）的局限展开研究：这类模型依赖RGB视频预测，缺乏三维几何结构，而基于深度的方法仅将深度作为来自有限视角的辅助任务，所得表征缺乏跨视角一致性，且在观测扰动下性能退化。作者提出GC-WAM（几何一致世界-动作模型），以度量深度预测取代RGB视频预测作为主要的未来状态监督信号，促使视频基础模型学习植根于几何的潜在表征，而非以外观为中心的表征。GC-WAM引入三项关键机制：逐视角深度归一化以在各相机视角间保留几何细节；基于InfoNCE的跨视角世界一致性损失以学习视角不变的表征；以及几何优先的课程式训练，即先学习几何，再联合学习几何与动作。在LIBERO Plus基准上的实验表明，GC-WAM取得79.7%的平均成功率，较RGB基线提升29.8个百分点，结合具身预训练后可达82.3%；在RobotTwin上，其Clean2Clean成功率为85.4%。受控分析进一步表明，冻结特征的几何读出能够跟踪策略成功情况，且性能提升主要源于目标函数设计，而非预训练初始化。

---

## 238. Sandswap: Compute-Disk Decoupled tinyVM Pooling for Millisecond AI Agent Sandboxes

**arXiv ID:** 2612.29884 | [PDF](https://arxiv.org/pdf/2612.29884v1)

**作者:** Chaoyi Huang `[一作]`, Gangyi Luo `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `AI Code Assistant` `Optimization` `Large Language Model` `Agentic AI` `Text`

本文聚焦于AI智能体工作负载中一个根本性的失配问题：智能体工具执行处于毫秒量级，而大语言模型推理延迟却处于秒量级。作者通过一份裸金属环境下的Claude Code调用追踪数据加以佐证——LLM调用累计耗时54.31秒，而工具独占执行时间仅为0.30秒，单次Python源文件读写仅需1.1至1.3毫秒。现有的有状态沙箱系统若要为此类工作负载恢复完整的microVM，在E2B上约需570毫秒，在Agent Substrate上则不足500毫秒，这意味着超过99%的计算时间可能被消耗在状态切换上，而非真正产生价值的智能体工作。为此，作者提出Sandswap——一种计算与磁盘解耦的tinyVM池化架构。在该架构中，tinyVM并非指更小的microVM，而是一个无状态、硬件隔离的执行槽位，运行经过定制加固的Linux内核，不配备持久化磁盘，静态状态下仅有一个PID 1的Warden进程；系统维护一个由干净tinyVM组成的常驻池，并通过virtio-fs对每个智能体的根文件系统（SandFS）进行热插拔替换。所报告的性能指标包括：热网关P95延迟为0.88至0.96毫秒，冷启动P95延迟为1.99至2.19毫秒，异步换出耗时约3.1毫秒；在理想节奏下单个tinyVM每秒可复用183次，在真实流量下每秒可复用50至100个智能体。在裸金属Claude Code评测中，Sandswap层在六次沙箱调用中总共引入8.2毫秒开销，平均每次调用1.37毫秒，占整体智能体循环时间的比例不足0.1%。报告还进一步阐述了四层隔离栈的构成，以及实现这一超低延迟切换路径的各项设计取舍。

---

## 239. Generalized Hamming Weights of Several Families of Punctured Binary Linear Codes

**arXiv ID:** 2612.30037 | [PDF](https://arxiv.org/pdf/2612.30037v1)

**作者:** Wenwen Chen `[一作]` (Hubei University), Dabin Zheng `[通讯]` (Hubei University)

**关键词:** `Information Theory`

为弥补以往虽已知若干类以迹一集或分圆类作为位置集的截断二元线性码的参数与权重分布、但其广义汉明重量尚未被研究的空白，本文通过将子码的支撑性质与生成矩阵列的仿射几何相结合，建立了一个判定二元线性码完整重量阶梯的充分准则。应用该准则，作者确定了一类一般的二元定义集码的完整重量阶梯。借助两族截断二元线性码与该一般族中特定成员之间的置换等价关系，得到了这两族码的完整重量阶梯。进一步将二次型方法与所提出的准则相结合，确定了由相对迹函数以及一阶 Reed–Muller 码的二次扩张所产生的截断码的完整重量阶梯。对于以分圆类为位置集的截断码，当底层函数在位置集上取常值这一非平凡情形下确定了其完整重量阶梯；而当该函数取三个不同值时，仅得到了前两个广义汉明重量。

---

## 240. AnyVIA: A Universal Visible-Infrared Adapter for UAV Perception

**arXiv ID:** 2612.29882 | [PDF](https://arxiv.org/pdf/2612.29882v1)

**作者:** He Yao `[一作]` (Sichuan University), Min Zhu `[通讯]` (Sichuan University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Domain Adaptation` `Representation Learning` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Vision Language Model` `Image` `Multimodality` `Benchmark`

视觉基础模型（VFM）虽能提供可迁移的表征，但通常在RGB数据上预训练，并未针对可见光与红外图像的跨光谱建模进行显式优化，而这种建模对空中感知至关重要。由于跨光谱配准图像对稀缺，预训练专用的空中可见光-红外（VI）VFM代价高昂，且现有的VI适配器通常与特定编码器和任务绑定。为解决这一问题，作者提出AnyVIA——一个仅含29.9万参数、与编码器无关的适配器，可对冻结的VFM特征进行变换与空间上采样，以服务于空中VI感知。AnyVIA只需预训练一次，随后即以冻结形式在不同VFM和下游任务间复用。其核心机制是原始引导编码器（RGE），该编码器仅由输入图像派生注意力查询与键，而宿主特征仅作为值输入，从而将适配器学到的权重与宿主特征解耦。预训练阶段，共享的框提示将两种模态锚定到同一目标上，并通过方向一致性目标使精炼后的特征方向与来自相应高分辨率裁剪区域的冻结宿主特征方向对齐。为支持跨光谱表征学习的密集监督，作者还构建了预训练资源UAVRGBT235K，包含117,668对图像和715万个自动生成的实例掩码，大幅扩充了空中VI预训练的物体级标注规模。在涵盖五类感知任务的八个留出无人机基准上，冻结的AnyVIA为多种编码器均带来性能提升，表明它为空中VI感知提供了一种可扩展、可复用的替代方案，无需预训练专用VFM。

---

## 241. Flash4DGS: Fast and Compact 4D Gaussian Splatting for Dynamic Scene Rendering

**arXiv ID:** 2612.30011 | [PDF](https://arxiv.org/pdf/2612.30011v1)

**作者:** Guoxi Huang `[一作]` (University of Bristol), Nantheera Anantrasirichai `[通讯]` (University of Bristol)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Compression` `Gaussian Splatting` `Video` `Image`

本文针对动态场景渲染中为每个高斯基元分配完整角度-时间外观基的低效问题——各高斯对渲染图像的贡献并不均等，其对方向性和时间变化的需求也各不相同——提出了Flash4DGS方法，该方法仅在验证某次具体的联合更新确实能改善渲染之后才选择性地激活外观容量。具体而言，从基础颜色出发，以零系数探测候选的四维球谐（4DSH）频带，从而保持当前渲染结果不变；随后利用跨观测的梯度一致性得到有界的系数更新，且仅当该更新在两组互不相交、未参与其构建的采样观测上共同降低渲染损失时才予以接受。在Neural 3D Video、MeetRoom、Technicolor光场和VRU Basketball数据集上的实验表明，在同一骨干网络、相同7k次迭代条件下，Flash4DGS在Neural 3D Video数据集上的PSNR较Uniform 4DSH提升0.86 dB，同时仅有6.4%的非直流分量系数行处于激活状态，模型体积缩小4.8倍，渲染速度达1841 FPS。

---

## 242. Beyond Scene Geometry: Benchmarking and Enhancing Embodied Metric Reasoning

**arXiv ID:** 2612.30012 | [PDF](https://arxiv.org/pdf/2612.30012v1)

**作者:** Zhijie Lin `[一作]` (Xi'an Jiaotong University), Di Wang `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Robotic Intelligence` `Pose Estimation` `Data-Centric Learning` `Contrastive Learning` `Auto Encoder` `Multimodality` `Point Cloud` `Benchmark`

本文旨在填补对具身智能体基于自身位姿与物理属性进行定量空间判断能力评估方面的空白，指出已有基准虽涵盖场景几何与定性关系，却缺乏此类情境化定量推理的评测。作者提出了具身情境化问答（Embodied Situated Question Answering，ESQA）基准，该基准基于 ScanNet 场景构建了 170,251 个问题，覆盖十一项任务，涉及情境感知、度量推理与面向动作的几何评估；其中每个问题都指定了智能体的数值位姿，并在相关情形下给出物理属性，从而使正确答案取决于智能体相对于场景的构型。为支持此类推理，作者提出 SelfRel-a2o 方法，该方法通过在智能体—场景联合变换下的自监督一致性以及位姿条件重建来学习智能体—物体几何表征，进而利用这些表征对相应视觉特征进行逐查询调制。在 ESQA 上，SelfRel-a2o 改善了依赖位姿的测量与动作判断，相对角度与相对位置的阈值准确率分别达到 39.93% 和 52.10%，分别超出最强对比方法 23.53 和 25.34 个百分点。该方法还能在多个已有的情境化问答基准上持续提升多种物体级骨干网络的表现，并在机器人采集的场景中保持其优势，且无需进行目标域微调。

---

## 243. RipScape: A Multi-scene Rip Current Dataset with Diverse Environmental Conditions and Scene-invariant Detection

**arXiv ID:** 2612.30010 | [PDF](https://arxiv.org/pdf/2612.30010v1)

**作者:** Shenyang Qian `[一作]` (University of New South Wales), Yang Song `[通讯]` (University of New South Wales)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Data-Centric Learning` `Image` `Video` `Benchmark`

裂流是一种强而狭窄的近岸外流，通常表现为水色更深、碎浪更少、边界在视觉上模糊不清，对游泳者构成严重威胁，但在真实海岸环境中却难以被检测。现有的裂流深度学习方法受限于训练数据的匮乏——这些数据未能以结构化的方式涵盖波浪、潮汐等环境条件以及相机视角等人为因素所带来的真实世界变化；以往的数据集很少对此类因素进行系统性考量。为填补这一空白，作者提出了RipScape数据集，包含10,185张训练图像和24段测试视频，明确覆盖了多种海岸场景中环境条件、时间上下文与观测视角的变化。在该数据集基础上，作者进一步提出了一种场景不变的裂流检测器，旨在抑制上述因素引起的特征变化，提升跨场景泛化能力。大量实验表明，与现有基准相比，RipScape在多样性和真实性方面均有显著提升，且所提方法在具有挑战性的真实条件下表现出更强的泛化性能。数据集与代码已公开发布。

---

## 244. Is It the Brain or the Scanner? Virtual Rescanning Audits AI-Based Autism Diagnosis Across Hospitals

**arXiv ID:** 2612.29984 | [PDF](https://arxiv.org/pdf/2612.29984v1)

**作者:** Parham Shafie `[一作]` (College of the North Atlantic), Matthew Hamilton `[通讯]` (Memorial University of Newfoundland)

**关键词:** `Machine Learning` `Classification` `Image Harmonization` `Domain Adaptation` `Biomedical Data` `Magnetic Resonance Imaging`

本文研究了基于人工智能的脑部疾病诊断模型在同一个体于不同医院接受扫描时能否产生一致的预测结果，并指出仅凭准确率无法回答这一问题。作者提出了三种方法：黎曼虚拟重扫（RVR），即利用各医院平均连接矩阵之间的平行移动来模拟每位参与者在其他每一家医院的扫描；医院翻转率（HFR），一种无需标签的指标，用于衡量跨医院预测结果至少发生一次改变的参与者比例；以及RVR训练，即为每位参与者的原始扫描与虚拟扫描赋予相同标签，以促使模型产生一致的预测。在用于自闭症研究的ABIDE I数据集（20个中心）上，基线准确率为69.7%，但有30.9%的参与者出现了预测翻转；在ADHD-200数据集（7个中心）上，准确率为60.5%，HFR为35.9%。采用最大独立性域自适应（MIDA）进行数据协调后，翻转率分别降低了43%和90%，而在ADHD-200上仅使用MIDA就将HFR降至3.5%，这一益处是准确率指标无法揭示的。在ABIDE数据集上，在MIDA基础上加入RVR训练，在准确率相当的情况下将HFR从17.6%进一步降至15.0%（校正后p=0.04），相对降低15%，使基线翻转率减少了一半以上；不过在ADHD-200上，由于MIDA已将翻转率降至3.5%，RVR训练未能带来进一步改善。在模拟实验中，虚拟重扫与真实重扫在94%的参与者-医院组合上对翻转状态的判断相一致，支持了RVR方法的有效性。

---

## 245. InterHarness: Agentic Synthesis of Diverse Dexterous Humanoid Loco-Manipulation

**arXiv ID:** 2612.29980 | [PDF](https://arxiv.org/pdf/2612.29980v1)

**作者:** Yufei Zhu `[一作]` (Noitom Robotics), Lei Han `[通讯]` (Noitom Robotics)

**关键词:** `Robotics` `Data Synthesis` `Robotic Intelligence` `AI Code Assistant` `Agentic AI` `Vision Language Model` `Multimodality`

本文研究了面向通用人形机器人运动-操作任务的挑战，即如何生成大规模、多样化的全身交互数据，且包含灵巧的手-物接触。作者指出，遥操作依赖熟练的操作者，而将动作捕捉或视频重定向到机器人上会将人体的接触关系强加于另一具身体，从而产生手部穿入物体内部、脚部打滑等问题。为此，作者提出了 InterHarness——一种仿真框架，其中的编码智能体无需任务演示即可合成符合本体形态的原生数据：它通过在一个不断增长的技能库上编写程序来实现，其中每项技能都将代码规划的运动学参考与在机器人自身手部、稀疏全身跟踪器以及可执行校验上进行物理验证的抓取配对；同时由一个视觉-语言评判器审查渲染出的执行轨迹，并将每条批评转化为新的校验项，使通过的程序得以无人值守地规模化扩展。其核心洞见在于组合降低了多样性的成本——随着技能库的增长，新的复杂任务可复用已有技能和累积的校验项，所需的新代码与批评越来越少。在一周内，该编码智能体为 G1 和 H2 人形机器人以及 SMPL-X 编写了 60 多个任务程序，任务范围从抓取放置到在单次 190 秒的执行轨迹中拖地清洁三个房间，仅 G1 就生成了超过 70 小时经过校验的数据。在 G1 和 H2 上与经 UMR 重定向的 GRAB 和 OMOMO 数据集相比进行评估，InterHarness 将手-物穿模从 30–47% 的帧降至 1% 以下，将物体悬空从 10–35% 降至最多 1% 的搬运帧，同时实现了更高的运动多样性。

---

## 246. Bayesian Physics-Informed Neural Networks in Fire Front Prediction

**arXiv ID:** 2612.30068 | [PDF](https://arxiv.org/pdf/2612.30068v1)

**作者:** Joel Janek Dabrowski `[一作]` ( Commonwealth Scientific and Industrial Research Organisation), Dan Pagendam `[通讯]` ( Commonwealth Scientific and Industrial Research Organisation)

**关键词:** `Machine Learning` `Optimization` `Explainability and Interpretability` `Ordinary Differential Equation` `Time Series` `Physics Related`

本文探讨了贝叶斯物理信息神经网络（B-PINNs）在山火火线预测中的应用，其研究动机在于物理信息神经网络（PINNs）作为黑箱模型在刻画山火蔓延等复杂物理动力学方面的潜力。B-PINNs在标准PINNs的基础上引入了神经网络参数的不确定性，并通过变分推断等方法进行训练，因而适合作为快速近似代理模型，能够生成预测集合以量化预测不确定性。作者将B-PINNs定位为贝叶斯层次模型的有用组成部分，可用于理解山火动力学，并整合到实时数据同化流程中以支持快速响应规划。该工作围绕三个具体问题展开：如何训练B-PINN以模拟常用的山火蔓延物理模型的行为；在构建B-PINN时应遵循哪些最佳实践原则；以及哪两种实用的B-PINN架构适用于山火应用场景。

---

## 247. Transforming the Cloud into a Planet-Scale Computer Without Regional Boundaries

**arXiv ID:** 2612.30061 | [PDF](https://arxiv.org/pdf/2612.30061v1)

**作者:** Gerald Guo `[一作]` (Meta Platforms), Chunqiang Tang `[通讯]` (Meta Platforms)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency`

公共云和超大规模私有云已发展为跨越众多全球数据中心区域、拥有数百万台服务器的复杂基础设施，而将跨地域部署全球服务的复杂性交由用户自行管理，会带来巨大的运维负担，并往往导致次优结果。用户必须谨慎选择服务部署的地域位置以满足延迟SLO，确定恰当的服务副本数量以满足吞吐量SLO，在这些SLO与硬件成本之间进行权衡，配置全球流量路由以与服务部署相匹配，确保灾难应急预案的完备性，并选择最优的硬件类型。为消除这些人工负担，作者提出了全球服务放置器（Global Service Placer，GSP），该系统能够自主地将服务跨全球各区域进行放置，同时优化硬件使用。目前，GSP管理着跨越五十多万台服务器以及十万量级GPU的多样化服务，由GSP管理的机器学习推理模型实现了中位数41%的GPU节省。

---

## 248. Masked Video-Action Prediction

**arXiv ID:** 2612.29977 | [PDF](https://arxiv.org/pdf/2612.29977v1)

**作者:** Zihan Jin `[一作]` (University of Southern California), Yue Zhao `[通讯]` (University of Southern California)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Robotic Intelligence` `Computational Efficiency` `Optimization` `Transformer` `World Model` `Video` `Image` `Sequential` `Multimodality` `Physics Related`

动作不应仅仅是世界模型的成立条件，而应是所建模世界的一部分；然而当前的隐式世界模型只学习从一帧画面和动作到下一帧的单一前向映射，因而需要额外的逆动力学模型来推断动作，并需要策略头或大量采样滚动来完成规划。视频-动作联合预测器（VAJP）将一条轨迹写成交错的帧与动作序列，并训练单个双向 Transformer 来填补任意被掩码的部分：掩码未来即得到前向预测，掩码动作即得到动作推断，只保留起点与终点即得到规划——所有这些都由同一个模型通过不同的掩码实现，从而使规划成为掩码推断的一种形式，而非搜索。作者发现朴素的联合训练会坍缩为"动作盲视"，即帧预测依然准确但对动作不再敏感，并通过块跨度掩码与仅视觉的正则化消除了这种坍缩。最终得到的 115 万参数模型可在单次 1.8 毫秒的前向传播中完成规划，无需 CEM，且这种免搜索的规划在 3D Cube 上（76–78% 对比至多 66%）和在纳维-斯托克斯流体任务上（98% 对比 74%）已优于同等规模及更大规模的 CEM 规划器，同时在需要更高精度时，该规划结果可为 CEM 提供热启动。总体而言，VAJP 在四个核心领域中的三个上优于同等规模的前向预测器，并平均超出大 17 倍的 DINO-WM 11%；它在移动相机条件下达到 94%，在亮度和噪声偏移下达到 100%，并且在使用与 LeWM 相同的 ViT-Tiny 编码器、从原始像素训练且体积不到其一半的情况下，在两个测试领域上均超过 LeWM。

---

## 249. Can Visual Prompts Inherit Full Fine-Tuning?

**arXiv ID:** 2612.30050 | [PDF](https://arxiv.org/pdf/2612.30050v1)

**作者:** Chenzhi Zheng `[一作]` (University of Birmingham), Xin Cao `[通讯]` (University of New South Wales)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Computational Efficiency` `Knowledge Distillation` `Domain Adaptation` `Transformer` `Prompt Engineering` `Supervised Fine-Tuning` `Image` `Benchmark`

预训练视觉Transformer正日益被广泛共享于众多下游任务，这推动了参数高效适配方法的发展，例如视觉提示微调（VPT）：它在冻结主干网络的同时，为每个任务仅学习一小组提示词元和一个分类器。然而，现有的VPT方法无法利用全量微调（FT）所提供的任务特定适配能力，导致紧凑的提示词元远未发挥其架构所能达到的精度。为解决这一问题，本文提出了渐进式撤回（gradual withdrawal）方法：首先在目标任务上微调主干网络的一个副本，随后在训练视觉提示词元的同时，使主干网络平滑地回归到其原始预训练权重，从而保证最终部署的模型与直接采用VPT的模型完全一致（原始主干网络加上每个任务的提示词元与分类器）。一种局部跟踪分析表明，这种有序的权重回归使提示词元能够跟踪一系列邻近的解。在监督训练的ViT-B/16上，渐进式撤回将19个VTAB-1k任务上的平均准确率从69.4%提升至76.2%，将五个细粒度分类任务上的准确率从89.1%提升至92.3%，甚至显著超越了全量微调模型（其在相应基准上仅取得65.6%和88.5%）。在八个参数量从8600万到11亿不等的主干网络上进行的大量实验表明，渐进式撤回始终优于相应的蒸馏、突然回归以及路径打乱等对照方案，从而确立了训练路径作为参数高效适配的一个互补维度——紧凑的模型可以从远超其部署规模的信息中进行学习。

---

## 250. Short Non-Interactive Proofs for Time-Space Computations

**arXiv ID:** 2612.30022 | [PDF](https://arxiv.org/pdf/2612.30022v1)

**作者:** Ryan Williams `[一作]` (Massachusetts Institute of Technology), Zoe Xi `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Computational Complexity` `Computational Efficiency`

本工作为运行时间为 T、空间为 T^{o(1)} 的计算构造了非交互式证明系统，实现了双重高效性：Merlin 的运行时间接近 T，而 Arthur 的验证时间比 T 低一个多项式因子。作为主要结果的一个特例，对每一个超多项式时间可构造的 T，任何可在时间 T、空间 T^{o(1)} 内计算的问题都存在一个 Merlin–Arthur 协议，其中 Merlin 的消息长度与 Arthur 的验证时间均为 T^{3/4+o(1)}，且具有完全可靠性（perfect completeness）和任意小的可靠性误差（soundness error）；Merlin 自身的运行时间为 T^{49/48+o(1)}，若假设 n×n 的整数矩阵可以在 n^{2+o(1)} 时间内完成乘法，则可改进为 T^{1+o(1)}。在算法层面，每个可在 2^n 时间、2^{o(n)} 空间内求解的问题都获得了一个仅需 2^{(3/4+o(1))n} 时间的非交互式协议，这改进了并推广了此前针对量化布尔公式的、运行时间为 2^{(4/5+o(1))n} 的专门化 MA 协议。在复杂性理论层面，作者证明了 Merlin–Arthur 线性时间中存在这样一些问题：它们无法在 n^{2+α} 时间和 n^α 空间内求解（其中 α>0），从而打破了长期困扰 SAT 问题的平方时间壁垒；他们还表明，单带时间 T 图灵机的一种自然推广可以通过 MA 协议在 T^{12/13} 时间内模拟。在一个超快速去随机化假设下——即对足够小的 ε>0，PromiseBPTIME[n] 包含于 PromiseNTIME[n^{1+ε}]——还可以得到更快的非确定性模拟。

---

## 251. MoDeFold: Modal-Degradation Joint Unfolding for All-in-One Medical Image Restoration

**arXiv ID:** 2612.30009 | [PDF](https://arxiv.org/pdf/2612.30009v1)

**作者:** Ping Chen `[一作]`, Haijin Zeng `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Segmentation` `Representation Learning` `Convolutional Neural Network` `Transformer` `Image` `Biomedical Data`

本文通过一个名为MoDeFold的统一框架来研究医学图像复原问题，该框架联合处理模态退化与展开任务。其核心洞见在于：图像重建与视觉理解是共享场景结构的互补视角，二者根植于同一物理世界，因此结构与物理信息应在各任务间保持一致。作者提出了SegDem，一种用于去马赛克的跨任务解码器表征迁移框架，其首先通过实例感知的结构预训练学习区域与边界感知的表征，随后将解码器迁移至以RAW为条件的重建任务，其中分割条件特征与去马赛克条件特征均锚定到一个共享的冻结DINOv2表征空间，以在各任务间保持结构组织性。该方法以卷积、基于Transformer以及状态空间等骨干网络进行实例化，实现统一的单Bayer与四Bayer去马赛克。在合成数据集、外部数据集及高难度数据集上的大量实验表明，该方法在不同架构与CFA排布下均取得了性能提升。

---

## 252. ARDrive: Adaptive Retrieval-Augmented Generation for Autonomous Driving

**arXiv ID:** 2612.29987 | [PDF](https://arxiv.org/pdf/2612.29987v1)

**作者:** Xiaohan Zhang `[一作]` (Zhejiang University), Sheng Yang `[通讯]` (Cainiao, Alibaba Group)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Retrieval` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Retrieval-Augmented Generation` `Vision Language Model` `Multimodality` `Benchmark`

检索增强生成（RAG）已被应用于自动驾驶视觉-语言模型，以引入外部驾驶知识，但现有的基于RAG的系统进行无差别检索，默认外部知识总是有益的。这在简单场景中可能是冗余的，并且在检索不完美时可能引入误导性信息，增加延迟和幻觉推理。为解决这一问题，本文提出了ARDrive，一个具备RAG感知能力的驾驶框架，将检索视为可学习的、依赖上下文的决策而非固定流程。它引入了一个可学习的[RAG]词元作为动态检索门控，通过两阶段流程进行训练：第一阶段，监督微调利用性能增益驱动的伪标签建立初始检索意识，这些伪标签通过比较RAG与非RAG推理结果并由基于大语言模型的语义打分器生成；第二阶段，RAG感知强化学习通过直接优化推理准确性与检索开销之间的权衡来精炼检索策略。在公开自动驾驶基准上的实验表明，ARDrive相比传统的始终启用RAG的基线方法，将推理延迟降低了14%，RAG激活率降低了34%，同时提升了驾驶推理性能。

---

## 253. KNIT: Recovering the Passage That Top-k Truncation Cuts

**arXiv ID:** 2612.30020 | [PDF](https://arxiv.org/pdf/2612.30020v1)

**作者:** Zongye Lyu `[一作]` (Monash University), Lizhen Qu `[通讯]` (Monash University)

**关键词:** `Computation and Language` `Retrieval` `Representation Learning` `Graph Neural Network` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Graph`

本文研究了检索增强生成在多跳问答中面临的一个问题：top-k 段落选择仅依据各段落与问题的相关性对其进行独立打分，导致那些能够补全证据链的段落——它们往往只通过问题中从未提及的桥接实体与其他段落相联系——排名偏低而落选。作者提出了 KNIT，一个无需训练的模块，它将段落作为集合而非独立个体来选择：它保留原有流水线的相关性分数，同时为共享实体的段落之间添加连接（这些连接源自对每个语料库一次性构建的图）；随后由图阶段选出 2k 个相互关联、共同覆盖问题的段落，再通过一次大语言模型调用将其剪枝至 k 个。作者使用在 MuSiQue 上固定的一套配置，在五个语料库上对五种已发表的检索流水线进行了评估，衡量指标为证据链补全率（即前 5 个段落中包含完整证据链的问题所占比例）。KNIT 在全部 25 个"流水线—语料库"组合上均提升了证据链补全率，其中 23 个组合的提升具有统计显著性；在三个维基百科语料库上，平均提升幅度为 10.6 至 13.7 个百分点。值得注意的是，KNIT 甚至改进了 PropRAG——维基百科上表现最强的流水线，其本身已在检索过程中读取此类图结构——这表明集合层面的选择带来了超越图感知检索本身的价值。这些收益也延续到了下游问答环节：在 15 个维基百科组合中的 13 个上，72B 规模的阅读器基于 KNIT 所选段落能够显著回答更多问题；对 MuSiQue 的分析进一步表明，图阶段的收益源于实体连接，而非多样性。

---

## 254. Beyond Physical Harm: Towards a Conceptual Framework for Holistic Safety for Robots in Dementia Care

**arXiv ID:** 2612.30069 | [PDF](https://arxiv.org/pdf/2612.30069v1)

**作者:** Theron Boozer `[一作]` (Worcester Polytechnic Institute), Fengpei Yuan `[通讯]` (Worcester Polytechnic Institute)

**关键词:** `Robotics` `Safty and Privacy` `Robotic Intelligence` `Review/Survey Paper`

机器人日益被提出用于支持痴呆患者生活，然而人机交互中的安全性仍被狭隘地定义为防止身体伤害，这一定义对于嵌入痴呆患者日常生活之中的机器人而言并不充分，因为其中的伤害可能是心理的、关系的或信息的，会随时间累积，且可能未被识别或未被报告。本文呈现的是一个分阶段开发与验证过程的第一阶段：一个用于机器人辅助痴呆照护的整体性安全概念框架，其中"整体性"指的是一种全人取向，而非穷尽式覆盖。该框架通过对痴呆照护与机器人领域文献的针对性综述综合而成，并经痴呆照护专家完善，包含十一个安全领域、三类危害结构和三个时间维度，将人本照护原则转化为危害、设计控制措施以及用于危害识别与设计评审的候选指标。作者明确指出，该框架尚非经过验证的评估工具，并概述了后续阶段将直接纳入痴呆患者和照护者，同时邀请人机交互研究社区对该框架进行批评与拓展。

---

## 255. I-CVA: Identity-Initialized Cross-View Adaptation for Compact Multimodal Models

**arXiv ID:** 2612.30038 | [PDF](https://arxiv.org/pdf/2612.30038v1)

**作者:** Tejas Vyas `[一作]` (Toronto Metropolitan University), Guanghui Wang `[通讯]` (Toronto Metropolitan University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Domain Adaptation` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

紧凑的多模态语言模型在空间推理和跨视角推理方面表现不佳，而参数高效微调这一低成本的补救手段却可能损害预训练模型。作者在 Gemma-4-E4B-it 上记录了这一现象：在多图空间数据上使用 LoRA 训练后，其所评测的全部五个基准均出现退化，MindCube 上下降 10.67 分，BLINK 上下降 9.26 分，并且在所训练的能力本身上出现崩溃——所有 BLINK 多视角推理问题都被回答为同一个选项；在 Qwen2.5-VL-3B 上，MindCube 下降 4.33 分。他们提出 I-CVA，该方法在冻结骨干网络的视觉-语言接口处，利用循环门控交叉注意力将每个视角与前一个视角进行对齐精炼，并采用初始化为零的残差缩放，使训练从完全等同于预训练模型的状态开始，且单图输入可绕过该模块。在五个基准和两种骨干模型上，I-CVA 的总体准确率与预训练模型相差在 0.7 分以内，并在三次训练运行中的每个基准上都保持如此接近的差距；在 Qwen2.5-VL-3B 上每次运行都在目标类别上取得小幅提升（+1.50 ± 0.75 分，但不具有统计显著性），因此作者将其表述为限制了负迁移，而非证明了显著改进。一项混合规则的消融实验表明，若用凸门控替代零初始化残差来引入同一模块，则会重现崩溃现象，在外观匹配任务上损失 37 分，而残差方案最多只损失 3 分。

---

## 256. Accelerating multiple-precision complex LU decomposition with the 2M method on Ozaki scheme II

**arXiv ID:** 2612.30057 | [PDF](https://arxiv.org/pdf/2612.30057v1)

**作者:** Tomonori Kouya `[一作]` `[通讯]`, Tomonori Kouya

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization`

本工作研究了超越 binary64 精度的多精度复数 LU 分解，其做法是将所有大型矩阵乘积——包括分块（panel）因子分解和三角求解中的乘积——都在 Ozaki 方案 II 上运行，并采用 2M 方法，该方法对每个模数只需两次实数模乘而非三次。主元是在 binary64 下通过阈值检验预测的。在作者实现的库 mpoz2 中，阶数为 2048 的 LU 分解在 H100 GPU 上比仅使用 Schur 更新的版本快 1.9–2.9 倍，在 GB10 GPU 上快 2.1–2.4 倍，同时在两种 GPU 上都保持了与普通 MPC 相同的精度和向后误差。在 12544 位精度下，采用模数 Toom-Cook 进行切片可将 GB10 上的运行时间从 811 秒降至 305 秒。

---

## 257. Unlearning Mimicry Attack: On the Limits of Black-Box Unlearning Verification

**arXiv ID:** 2612.30059 | [PDF](https://arxiv.org/pdf/2612.30059v1)

**作者:** Seonhye Park `[一作]` (Sungkyunkwan University), Hyoungshick Kim `[通讯]` (Sungkyunkwan University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Image` `Text`

机器遗忘通常在服务提供商的基础设施内执行，请求方仅能通过预测API访问来验证删除是否发生。作者提出了遗忘模仿攻击（Unlearning Mimicry Attack，UMA）：恶意服务提供商保持所有模型参数不变，在推理阶段拦截针对已删除记录的查询，并用模型在其从未用于训练的保留数据上的预测来作答，从而在不付出任何训练代价、且保留集与测试集精度与原始模型相差不到0.1个百分点的情况下，通过审计——其表现与真正重新训练的模型无异。作者将验证过程形式化为一个区分博弈，并证明：向审计流量提供独立重训练模型的服务方，在任何读出方式和任何查询预算下都与合规服务方完全不可区分，而UMA只需近似实现这种部署即可。实验上，在CIFAR-10、CIFAR-100和TinyImageNet上针对七种遗忘基线方法，UMA留下的残余与两个诚实重训练模型之间的差异相当，且在所评估的近似遗忘方法中，没有一种在黑盒测试下更接近重训练模型。该攻击还可迁移至语言模型，在困惑度不变的情况下，与重训练基线的差距在1.0个AUC-ROC点以内。作者据此得出结论：对于仅能访问预测API的审计方而言，黑盒测试所认证的是模型如何作答，而非它真正遗忘了什么。

---

## 258. LociNav: Pose-Indexed Visual Caching and Retrieval for Iterative Object-Goal Navigation

**arXiv ID:** 2612.30051 | [PDF](https://arxiv.org/pdf/2612.30051v1)

**作者:** Shuyao Shi `[一作]` (University of Michigan), Kang G. Shin `[通讯]` (University of Michigan)

**关键词:** `Robotics` `Retrieval` `Computational Efficiency` `Robotic Intelligence` `Transformer` `Vision Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Video` `Image` `Multimodality` `Sequential` `Benchmark`

由视觉-语言模型驱动的导航智能体在处理自我中心视频流以在未知环境中寻找目标物体时，通常会丢弃每一步计算得到的视觉特征，随着上下文预算被占满而失去对有用观测的访问能力，当智能体在同一场景中依次追求多个目标时，这既浪费了信息也浪费了计算。为解决这一问题，作者提出了 LociNav，该系统维护一个以位姿为索引的已计算视觉特征存储库，随智能体探索而不断增长，并按空间地标和观察方向进行组织，从而在保留不同视角的同时保持紧凑。当给出新的目标物体时，一个评分模型会挑选出最相关的已存储观测，并组装成一个紧凑的、面向该目标定制的记忆块，前置拼接到模型输入之前；由于已存储的特征无需重新编码，且记忆块的组织方式可最大化键值前缀在导航步骤间的复用，智能体能够以更低计算开销调用其记忆。作者进一步构建了一个迭代式目标物体导航基准，将标准的 HM3D ObjectNav 与 HM3D-OVON 回合组织为连续目标的游览序列，并纳入了原生迭代式的 GOAT-Bench。LociNav 在各项评测基准上均取得了当前最优性能，且随着游览序列加深其优势显著扩大，同时在设备上实现了超过 3 Hz 的推理速度。

---

## 259. Quotients Beyond Explicit Group Actions: Learning Variable Equivalence with Local Geometry

**arXiv ID:** 2612.30001 | [PDF](https://arxiv.org/pdf/2612.30001v1)

**作者:** Tai Hyoung Rhee `[一作]` (Seoul National University), Ayoung Kim `[通讯]` (Seoul National University)

**关键词:** `Machine Learning` `Generation` `Representation Learning` `Flow-based Model` `Image` `Text`

学习等价类通过识别表示相同输入的不同实现来消除冗余，但现有的基于群的方法将等价性限制为由显式群作用生成的等价类，从而限制了其捕捉任务相关、上下文相关、实现相关或非几何等价的能力。本文提出一种表示学习方法，直接从观测结果中学习商映射而无需显式群作用，为等价实现分配共享坐标。在连续域中，所学习的商映射将等价类实现为光滑水平集，其微分与黎曼度量共同定义切空间与正交分解，从而得到局部商几何。该几何与流匹配相结合，用于在固定等价类内生成优选实现，并定义跨变化类的一致运动。实验表明，所学习的商能够捕捉图像与语言两种域中的等价性，铰接系统实验则展示了在所学商几何上的生成与动力学。

---

## 260. FutureBench: Temporal Generalization and Encoding Sensitivity in AI-Generated Image Detection

**arXiv ID:** 2612.30021 | [PDF](https://arxiv.org/pdf/2612.30021v1)

**作者:** Xinghui Zhou `[一作]` (University of Science and Technology of China), Weiming Zhang `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Anomaly Detection` `Data-Centric Learning` `Auto Encoder` `Diffusion model` `Image` `Benchmark`

本文研究了AI生成图像检测器在近期上传图像上是否仍然可靠，以及编码方式的选择如何影响检测性能。作者提出了FutureBench基准，包含10,000张在 surveyed 视觉骨干网络最新权重发布之后上传至Flickr的照片，且验证集与评估集之间不存在共享的上传者账户。一个固定的检测器将2018年上传的Flickr照片中的3.4%和2025年上传照片中的6.5%标记为合成图像，表明假阳性率存在时间漂移。该基准将5,000张评估照片与六种变分自编码器（VAE）的重建结果配对，并设置两种编码条件：无损PNG（Raw）和使用匹配量化表与色度采样的JPEG（Aligned）。在所测试的全部14种检测器配置中，Aligned条件下的平均平衡准确率低于Raw条件，总体均值从67.49%下降至57.65%，这几乎完全是由检测器在Aligned条件下漏检更多重建图像所导致的。然而，Aligned条件下各检测器的排名与八个历史基准的排名一致性（Spearman ρ = 0.749）高于Raw条件下的排名一致性（ρ = 0.204），表明Aligned编码可能更好地反映历史上稳定的检测器行为。在两项各含1,000张照片的文生图研究中，对于所考察的全部九种生成器，检测器的平均平衡准确率在Aligned条件下均有所下降。作者建议未来的评估工作应同时报告两类召回率、上传日期和编码设置，以提高可比性。

---

## 261. R3DBridge: Structured-Latent Bridge for 3D Restoration

**arXiv ID:** 2612.29992 | [PDF](https://arxiv.org/pdf/2612.29992v1)

**作者:** Haorui Ji `[一作]` (Australian National University), Hongdong Li `[通讯]` (Australian National University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Generation` `Super Resolution` `Flow-based Model` `Image`

R3DBridge 提出了首个在完整结构化潜空间（SLAT）表示上运行的桥接框架，可将 TRELLIS 等预训练的图像到三维生成器改造为统一的三维复原模型。TRELLIS 这类生成器通过两个阶段从噪声中采样结构化潜变量来构建带纹理的资产——先生成稀疏体素结构，再生成逐体素的潜编码；而 R3DBridge 面向的是已存在退化资产、需要对其进行修复而非从头重新生成的场景。R3DBridge 并不把退化输入当作辅助条件再从噪声中重新生成目标，而是从输入出发，沿 SLAT 管线的两个阶段对其进行传输，且每个桥接模块均由预训练生成器初始化，从而继承其学到的先验。由于退化资产并不对应合法的 SLAT 源，作者提出了若干设计来构造流形上的潜变量源，包括轻量级编码器适配器、活跃体素置信度机制，以及为输入未覆盖的体素设置的中性编码。通过在完成、去噪和超分辨率任务上联合训练，单个 R3DBridge 模型即可同时恢复几何与外观；作者报告称，其性能优于以往的专用任务方法，也优于采用相同骨干网络但通过重新生成目标而非传输输入来实现的基线方法。

---

## 262. Evaluating Situated Affordances in Egocentric Video

**arXiv ID:** 2612.29982 | [PDF](https://arxiv.org/pdf/2612.29982v1)

**作者:** Jia Li `[一作]` (University of Texas at Dallas), Yapeng Tian `[通讯]` (University of Texas at Dallas)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Video` `Multimodality` `Benchmark`

一个以自我为中心的智能助手必须识别物体的哪个部分服务于人的目标、判断某个意图动作何时可行，并识别该动作何时已成功完成。为评估第一人称图像与视频中这种情境化可供性（situated affordance）理解能力，作者提出了 EgoAffordance 基准，包含两个赛道：静态赛道涵盖 1,305 张图像上的 3,051 个问题，要求模型选择或定位实现不同目标所需的物体部件；情境化赛道则要求模型判断在第一人称视频的多个时间点上某个动作当前是否可行、或是否已达成预期结果，且仅展示截至该时间点的画面。在 15 个多模态大语言模型中，性能最佳的闭源模型在功能性部件选择任务上达到 94.5% 的准确率，而最佳开源模型仅为 46.2%。在情境化赛道上，最佳模型在 1,003 个时刻上的判断准确率为 69.5%，但在 301 对正确判断发生变化的相邻时刻中，同一模型仅在 43.5% 的配对中两个时刻都回答正确，往往重复给出已过时的判断。此外，即使模型正确判断了动作，其选择的支持性证据也可能对应视频中的其他时刻，暴露出正确的时间推理与有依据的证据选择之间的脱节。

---

## 263. Learn in Space: On-Policy Distillation via Spatial Divergence for Vision-Centric Reasoning

**arXiv ID:** 2612.30065 | [PDF](https://arxiv.org/pdf/2612.30065v1)

**作者:** Yangfu Li `[一作]` (East China Normal University), Yue Lu `[通讯]` (East China Normal University)

**关键词:** `Computer Vision and Pattern Recognition` `Knowledge Distillation` `Object Detection` `Optimization` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文针对以视觉为中心的推理任务中同策略蒸馏（on-policy distillation, OPD）的一项局限展开研究：几乎相同的图像区域可能被序列化为互不相同的坐标词元序列，而标准OPD的建模方式将这些序列视为彼此独立的结果，从而当教师模型把概率质量分散到多个视觉等价的序列化形式上时，学生模型中正确定位到目标证据的定位提议（grounding proposal）会遭受严重惩罚。为消除这一不匹配，作者提出了MixOPD，该方法利用空间一致性来校准词元级监督信号：对于学生采样（rollout）中的每一个定位提议，MixOPD通过教师强制约束搜索（Teacher-forced Constrained Search）估计一个由教师支持的边界框分布，并依据该提议与此分布之间的空间散度（Spatial Divergence）对定位词元上的蒸馏损失进行重加权。作者从理论上证明，这种校准能够削弱作用于有效提议上的局部梯度，同时保留对真实定位错误的监督。将MixOPD分别嵌入标准OPD与熵感知OPD后，它在多个模型系列和不同规模上均一致地提升了定位与视觉推理性能；例如在TreeBench上结合Qwen3-VL-8B时，相比标准OPD将mIoU从0.28提升至0.46，准确率从50.0%提升至53.3%。MixOPD还优于具有代表性的后训练基线方法与近期的替代方案，同时具备较优的推理延迟和稳定的训练动态。

---

## 264. A Steel Torrent in the Renaissance: Learning Empire Development in Balanced Civilization VI

**arXiv ID:** 2612.30046 | [PDF](https://arxiv.org/pdf/2612.30046v1)

**作者:** Duowen Chen `[一作]` (Tsinghua University), Ruimin Li `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Agentic AI` `Sequential` `Benchmark`

竞技版《文明6》通常使用社区平衡模组而非原版规则进行，然而此前针对该系列的人工智能研究仅在原版规则下评估语言模型智能体，既没有训练策略，也缺乏人类基线。平衡模组使各文明的能力和初始位置趋于均衡，从而让对局具有可比性。在其中一套规则下，作者研究了中后期的一个发展里程碑目标：玩家须以最少的回合数组建三支坦克军团并解锁"极权主义"市政。他们依照该模组规则构建了模拟器并用于训练：策略网络首先模仿一个手写的基于规则的教师策略，随后通过强化学习加以提升。在100张未用于训练的地图上，该策略在第75.9回合达成目标，比教师策略提前9.3回合。在一张于真实游戏中创建的地图上，四位曾参加《文明》世界杯的职业选手在第75至78回合达成目标，而该策略在真实游戏中游玩时于第75至76回合达成目标，从而在这一特定目标上接近了职业选手的水平。

---

## 265. How Well Can LLMs Translate Emergency Warnings? An Evaluation of Translation Quality Using Human Error Annotations

**arXiv ID:** 2612.30044 | [PDF](https://arxiv.org/pdf/2612.30044v1)

**作者:** Kemal Kurniawan `[一作]` (University of New South Wales), Salil Kanhere `[通讯]` (University of New South Wales)

**关键词:** `Computation and Language` `Classification` `Transformer` `Large Language Model` `Text` `Benchmark`

本研究考察了大型语言模型在紧急预警翻译方面的表现，而这一领域此前尚未得到充分研究。作者采用多维质量指标（MQM）框架，对CrisiText数据集中的样本翻译进行了人工标注，归纳出常见的错误类别，并对基于大语言模型的评估指标与人工判断之间的一致性进行了元评估。研究结果表明，尽管大语言模型生成的译文总体质量较高，但在处理紧急情境中的关键信息时仍存在困难。此外，虽然"以模型为评审"（LLM-as-a-judge）的方法与人工评估的相关性最高，但在评判单条译文时相关性仅为中等，这既体现了当前方法的潜力，也揭示了其局限，并指明了改进面向紧急预警的大语言模型机器翻译的机会所在。

---

## 266. bpfix-adversarial: scoring eBPF verifier diagnostics against developers' fixes

**arXiv ID:** 2612.30048 | [PDF](https://arxiv.org/pdf/2612.30048v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Operating Systems` `Safty and Privacy` `Benchmark`

当 Linux 内核验证器拒绝一个 eBPF 程序时，报错位置往往与本应确立缺失安全义务（safety obligation）的源码位置不一致。作者提出了 bpfix-adversarial，这是一个 Python 评测框架，用于评估 eBPF 诊断工具所指向的行是否正是开发者为修复程序而实际修改的行，并检验在验证器仍然接受的程序重写下这一结论是否依然成立。在上游 bpfix 主拆分（main split）的全部 75 个案例中，bpfix 的主要位置（即其"箭头"所指）在 74 个可评分案例中有 34 个命中修复点，而随机选一行仅有 7 个期望命中；然而，该箭头始终指向内核验证器停止检查的那一行，因此这一结果反映的是验证器本身而非 bpfix 的贡献。bpfix 自身的价值体现在其标签上：其中一个标签在 50 个案例中命中修复点（随机行为 13 个），并且在公开项目中被修复的 5 个拒绝案例里，有一个 bpfix 标签命中了修复点。在验证器能够处理的填充（padding）下，没有任何工具所报告的行会偏离修复点。作者指出，这些评分来自单一内核版本，且尚无形式化证明表明填充与重命名能够保持语义不变，因此他们将 bpfix-adversarial 定位为一种测量工具，供 eBPF 诊断工具的开发者用来量化其工具在验证器自身报错位置之外额外贡献了多少价值。

---

## 267. DiffBench: How Well Do MLLMs Understand Visual Differences?

**arXiv ID:** 2612.30043 | [PDF](https://arxiv.org/pdf/2612.30043v1)

**作者:** Yu Cheng `[一作]` (University of Edinburgh), Furu Wei `[通讯]` (Microsoft Research)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Data-Centric Learning` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Multimodality` `Benchmark`

视觉差异检测是多模态大语言模型（MLLMs）的一项重要能力，尤其在视觉到代码的应用中，模型需要将重建结果与视觉参考进行比对以指导优化。现有针对该任务的基准大多聚焦于合成图像或以物体为中心的自然图像，难以覆盖真实场景中复杂且困难的差异。为弥补这一空白，本文提出了DiffBench——一个高质量基准，涵盖幻灯片、杂志和报告等真实文档中多样化的非合成视觉差异，并配套一套自动化评估框架，从四个维度对预测结果进行评估：布局（页面结构）、关系（元素定位与对齐）、内容完整性（内容保留）和视觉属性（颜色、字体排印与形状）。该基准在 successive GPT 与 Kimi 模型代际间均呈现出一致的性能提升，表明其能够有效追踪模型进展。分析结果显示，模型能够较轻松地识别诸如元素缺失等明显差异，但在视觉属性和布局等不太显著的差异上表现欠佳，且细粒度差异相比大规模变化更具挑战性；此外，元素级定位引导被发现有助于提升检测性能。

---

## 268. TacFRS: Plug-in Flow Reversal for High-Frequency Tactile Revision of VLA Models

**arXiv ID:** 2612.30045 | [PDF](https://arxiv.org/pdf/2612.30045v1)

**作者:** Chaoyi Liu `[一作]` (Tsinghua University), Jing Xu `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Flow-based Model` `Multimodality` `Sequential`

视觉-语言-动作（VLA）模型为机器人操作提供了强大的行为先验，但富接触任务需要快速反馈，而这正是低频视觉策略更新所无法提供的。为此，本文提出了TacFRS（触觉流反转引导），这是一个轻量级框架，在保持基础策略冻结的前提下，为预训练的基于流的VLA配备高频触觉动作校正能力。其核心机制利用有限步流反转，将预测的动作块映射为以观测为条件的结构化噪声，从而构建一种非对称的编码-解码架构，将慢速VLA与快速的触觉条件解码器连接起来。该解码器在基础策略两次更新之间，利用最新的触觉观测和本体感知信息对每个动作进行修正，且无需让VLA学习新的潜在动作空间。为了在实现接触相关自适应的同时保留预训练行为，本文引入了触觉门控监督机制，该机制根据触觉相对于无接触参考状态的偏差，在基础策略动作与专家示范之间进行插值，并结合条件流匹配与端点重构目标。在四项真实世界的单臂和双臂操作任务中，TacFRS在两种测试骨干网络上均提升了所有任务的性能，使平均成功率从28.75%提升至41.25%（SmolVLA），从53.75%提升至67.50%（π₀.₅）。离线分析进一步证实，较小的触觉偏差几乎不改变基础策略动作，而较大的偏差会引发更显著的修正，从而平均降低真实动作误差。

---

## 269. Can JPEG Suppress Prompt Backdoors in Medical Vision-Language Classifiers?

**arXiv ID:** 2612.30024 | [PDF](https://arxiv.org/pdf/2612.30024v1)

**作者:** Johnpaul Ogah `[一作]` `[通讯]` (Independent Researcher), Johnpaul Ogah (Independent Researcher)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Compression` `Safty and Privacy` `Adversarial Attack` `Transformer` `Prompt Engineering` `Vision Language Model` `Image` `Multimodality` `Biomedical Data`

本研究考察采用JPEG标准的有损图像压缩能否削弱医疗视觉-语言分类器中基于提示（prompt）的后门，同时保持其在干净图像上的准确率，实验测试了取自病理和胸部X光影像的15种分类器与数据集组合。作者将一个基线提示后门与一个显式针对压缩进行训练的自适应变体进行对比，对三次运行分别记录触发器在来自其他类别的图像中使目标标签出现比例低于一半时所对应的最高JPEG质量：当三次运行均满足条件时选取质量值的中位数，仅两次满足时选取较低的质量值，并要求在该质量下三次运行的平均干净准确率相较未压缩值下降不超过5个百分点，该组合才算通过。在采用4:2:0色度二次采样的条件下，15个模型-数据集组合中有6个针对基线后门同时满足上述两项标准，但当后门经过压缩预期训练时，没有任何组合同时满足两项标准；此外，在这6个通过的组合中有2个在所选质量下平均攻击成功率仍超过50%，而在同样的6个基线设置下，自适应攻击的平均成功率介于78.7%至100%之间。在Kather结直肠组织数据集的最高质量设置下，基线攻击成功率在降低色彩分辨率时下降了10.9至25.3个百分点，而在保留完整色彩分辨率时变化不足0.1个百分点。作者指出，质量的选取与评估使用的是同一批测试图像，并得出结论：仅依靠压缩对自适应后门提供的防护作用是有限的。

---

## 270. StreamRefine: Learning When to Stop by Occasionally Continuing in Medical Image Translation

**arXiv ID:** 2612.30016 | [PDF](https://arxiv.org/pdf/2612.30016v1)

**作者:** Junkai Liu `[一作]` (University of Birmingham), Le Zhang `[通讯]` (University of Birmingham)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Computational Efficiency` `Image` `Biomedical Data`

本文研究了三维医学图像转换中何时终止迭代细化这一难题——额外细化步骤带来的收益在不同模态组合与不同个体病例间存在差异。其关键困难在于，学习得到的停止机制会截断训练轨迹，从而掩盖后续细化的结果并移除其直接监督信号，这反过来又会使训练不足的后续细化强化过早停止的倾向。为克服该问题，作者提出StreamRefine，将转换过程建模为以源图像及先前模型预测为条件的三维细化状态自回归流，并引入"持续-检查"（Continue-to-Check）训练策略，偶尔越过所提议的停止点继续细化。这些延续具有双重作用：一方面训练了原本被跳过的细化步骤，另一方面教会一个轻量级停止头去评估进一步细化是否仍有价值，从而在转换质量提升、解剖结构漂移与计算开销之间取得平衡。在推理阶段，学习得到的停止头即可决定何时终止，无需额外检查或真实标签。作者在多种三维医学转换任务上从转换质量、解剖相关性能与计算效率三方面对StreamRefine进行了评估，进一步分析表明，这种偶发延续机制能够强化后续细化步骤，从而带来转换质量的提升和更优的停止决策。

---

## 271. Spectral Perturbation based Active Learning for Tiny Object Detection

**arXiv ID:** 2612.29998 | [PDF](https://arxiv.org/pdf/2612.29998v1)

**作者:** Shreyangshu Bera `[一作]` (University of California, Riverside), Amit Roy-Chowdhury `[通讯]` (University of California, Riverside)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Data-Centric Learning` `Convolutional Neural Network` `Image` `Benchmark`

本文研究了小目标检测（TOD）所面临的挑战：在标准基准和实际场景中，该类任务不仅检测性能较差，而且小目标的标注成本高昂。作者观察到，现有的主动学习方法在该领域失效，原因在于标准的不确定性度量仅考察已检测出的预测结果，从而遗漏了大量普遍存在的漏检。通过在频域中对特征表示进行探测，他们发现经过深度卷积编码后，小目标的判别性信息集中于中低频段，而高频分量中混叠残差所占比例更高。基于这一洞见，他们提出了SALT方法：对特征图施加自适应低通滤波，并比较滤波前后的预测结果，以揭示滤波后新出现的漏检以及滤波后崩溃消失的脆弱检测，并利用这些差异信号来优先选择待标注样本。在四个TOD基准和三种检测器架构上，SALT在几乎所有设置下均优于现有主动学习方法；值得注意的是，仅使用25%的训练图像，在某些情形下它甚至超过了使用全标注数据训练的模型，例如在使用YOLOv5的RareSpot数据集上，以及在使用Faster R-CNN的VisDrone数据集上以AP50衡量、在使用FCOS时以AP衡量。

---

## 272. FIRE: Failure-Informed REcovery Post-Training for Real-Time Visual Combat

**arXiv ID:** 2612.29995 | [PDF](https://arxiv.org/pdf/2612.29995v1)

**作者:** Ruilin Tang `[一作]` (South China University of Technology), Shengfeng He `[通讯]` (Singapore Management University)

**关键词:** `Computer Vision and Pattern Recognition` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Optimization` `Supervised Fine-Tuning` `Reinforcement Learning` `Video` `Multimodality`

本文关注的是：为实时视觉战斗任务收集人类专家演示的方式，与学习到的策略实际需要的监督之间存在错位——开环专家数据强调成功轨迹，而使策略自身引发的失败状态缺乏代表性，并且随着策略演化，这类缺陷也随之变化，使得额外补充通用演示的效率越来越低。作者提出FIRE（Failure-Informed REcovery Post-Training，失败感知恢复后训练），这是一个闭环框架，利用策略不断演化的推演失败来决定接下来应收集什么样的人类演示：一个多模态教练将反复出现的失败转化为可执行的恢复请求，所得演示被组织成一个恢复库，并在监督更新过程中依据遇到的失败模式进行检索，同时推演反馈支持无评论家（critic-free）的策略优化与选择性回放。在《黑神话：悟空》的七位Boss和两种角色配置（共14个Boss-配置组合）上的评测表明，FIRE在全部14个组合上均提升了归一化的Boss血量削减率，并在其中13个组合上提升了胜率。在相同的额外演示视频预算下，FIRE在全部三个受控战斗场景中取得的最终血量削减率均高于补充成功演示的做法，也高于仅针对初始SFT策略失败情形的静态恢复方法；并且在三个训练随机种子下，FIRE在两种角色配置中针对黑风怪和黑熊罴的均值血量削减率与胜率均高于静态恢复方法。

---

## 273. Personalized Content Generation as Preference Distribution Completion

**arXiv ID:** 2612.30034 | [PDF](https://arxiv.org/pdf/2612.30034v1)

**作者:** Zhewei Li `[一作]` (Tianjin University), Shuxin Zheng `[通讯]` (Zhongguancun Academy)

**关键词:** `Machine Learning` `Generation` `Recommendation System` `Representation Learning` `Flow-based Model` `Text` `Sequential`

本文研究了个性化内容生成所面临的挑战：现有方法通常依赖于对用户提供的提示、指令或参考信息进行个性化处理，而若要从用户行为直接生成内容，则需要从有限的观测中推断用户偏好，这使得既难以确定生成什么内容，也难以确定生成概率应如何在各类兴趣之间分布。作者将该任务形式化为偏好分布补全问题，并提出了一种协同框架，利用跨用户的行为模式来补充稀疏的个体偏好。该框架将源分布建模与基于历史条件的黎曼流匹配相结合，以确定概率质量在语义隐空间中的分配方式，并通过一个解码器将所得分布中的样本直接映射为内容，无需显式的用户提示。在短视频用户交互基准数据集上以文本描述作为生成目标的实验验证了该方法的有效性。

---

## 274. FIRE: Adapting Referring Video Object Segmentation to Egocentric Videos via FIlter-REfine

**arXiv ID:** 2612.29975 | [PDF](https://arxiv.org/pdf/2612.29975v1)

**作者:** Keshen Zhou `[一作]`, Zhiyong Wang `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Object Tracking` `Domain Adaptation` `Vision Language Model` `Video` `Multimodality`

参考视频目标分割（RVOS）模型在第一人称视角（egocentric）视频上性能显著下降，而在第三人称视角（exocentric）视频上表现良好，作者将这一问题归因于两者截然不同的时序模式：在第一人称视频中，目标物体频繁消失又重现，且外观与位置变化突兀；而在第三人称视频中，目标物体往往持续可见，外观和位置变化平滑。这导致RVOS模型在目标缺失时产生误检（假阳性预测），在目标重现时给出不准确的分割掩码。由于主流RVOS模型依赖记忆库（memory bank）保留所选帧上的预测结果作为参考来引导分割，第一人称视频中不稳定的时序模式对参考质量提出了更高要求。为此，作者提出了FIRE（FIlter-REfine，过滤-精炼）框架，这是一种测试时（test-time）框架，通过改进参考选择使RVOS模型适应第一人称视频：过滤（FIlter）步骤利用视觉-语言对齐特征中编码的目标存在性信息，排除目标很可能不存在的帧；精炼（REfine）步骤则通过评估双向传播一致性，在剩余候选帧中筛选出合适的参考帧。借助这些改进后的参考，RVOS模型能够更好地抑制目标缺失期间的误检，并在目标重现时准确恢复分割，从而显著提升第一人称场景下的性能。

---

## 275. Ask Once, Answer Many: Rethinking Shared Memory for Multi-User Agents Across Organizational Silos

**arXiv ID:** 2612.29983 | [PDF](https://arxiv.org/pdf/2612.29983v1)

**作者:** Xuhang Shi `[一作]` (Beijing University of Posts and Telecommunications), Zhifang Mao `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Information Retrieval` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Text` `Tabular` `Benchmark`

本文研究了工作场所智能体同时服务多个用户所面临的难题：在注意力预算有限的条件下，必须从同事的私有数据孤岛中收集证据，并指出共享记忆的关键设计决策发生在获取时刻——为单个用户狭窄提问会丢弃同伴所需的记录，而广泛提问并转发原始回复则会泄露同伴记录。作者提出经核验的联合查询机制（Verified Joint Inquiry, VJI）：由一个联合大语言模型规划器为多个用户每轮发出一次共享查询，将回复汇集于共享回执记忆（L1），再由确定性的、失败即关闭的关系型路由器为每个用户派生任务范围的工作记忆（L2），并附带经审计的声明需求等价性证书且零原始回退。在所有47个符合条件的、与开发集不相交的PeopleJoin-QA组织中，在每轮一次查询的设定下，VJI较批量个体规划提升9.31个百分点（p=0.0006），该增益在多次运行、不同载荷费用以及第二个模型家族中均可复现，但当每轮可容纳三次查询或预算放宽时增益收窄，且在宽表多查询模式上出现反转。在相同的共享回执条件下，经核验的路由相比原始转发将已编目暴露减少75.7%，并通过列投影使存在同表同伴行暴露的任务数几乎减半，同时在已编目审计（+8.85个百分点）和开放语义审计（+16.81个百分点）中提升了对抗性安全准确率，并在5,575份实证证书与25,007份准入模糊测试证书（62,500对，接受率40.01%）中实现零错误投递。作者还指出一种权衡：相较于更狭窄的单任务获取方式，汇集更多L1单元以更高的开放语义残余披露风险换取准确率提升。

---

## 276. AnchorPoint: Approach, Verify, and Commit for Zero-Shot Goal Navigation

**arXiv ID:** 2612.30018 | [PDF](https://arxiv.org/pdf/2612.30018v1)

**作者:** Jimmy Chiun `[一作]` (National University of Singapore), Guillaume Adrien Sartoretti `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Optimization` `Agentic AI` `Image` `Text` `Multimodality`

本文研究了零样本目标导航这一难题：观测不完整时，智能体往往无法确定是否已抵达预期目标，从而可能过早停止或错失目标。作者提出了 AnchorPoint——一个无需训练的 Multimodal（多模态）目标导航框架，它将接近、验证与停止这三个过程在物体目标、图像目标和文本目标上加以分离。智能体会主动接近潜在目标物体以收集证据，并在当前视角无法给出结论时寻求进一步观测；同时，一个三态验证器用于区分已确认匹配、可见矛盾与证据不足三种情形。对于图像目标，基于深度支持的双视角一致性提供几何确认并定位参考视点，验证结果始终锚定于其支撑观测，而停止则要求几何上抵达同一已验证目标。基于熵的搜索策略将前沿边界排序自适应地调整为类别到房间的分布，并引导楼层切换。在基线对比中，AnchorPoint 在 HM3D 实例级 ImageNav（87.8%/39.0%）和 TextNav（46.8%/20.6%）上取得了最高的零样本成功率（SR）与 SPL，并在 HM3D v1、HM3D v2 和 RoboTHOR 上取得了最高的零样本 ObjectNav SPL。消融实验表明，验证机制减少了过早停止，有向的证据获取提升了抵达目标区域后的完成率，自适应搜索提高了路径效率。在真实场景中部署于宇树 Go2 四足机器人时，三种目标模态共 30 次试验中成功 26 次。

---

## 277. Measuring Solution Convergence in AI-Assisted Programming: Author-Controlled Validation and Cross-Context Evidence

**arXiv ID:** 2612.30028 | [PDF](https://arxiv.org/pdf/2612.30028v1)

**作者:** Daniel M. Muepu `[一作]` (University of Aizu), Misaka Kuryu `[通讯]` (University of Aizu)

**关键词:** `Software Engineering` `AI Code Assistant` `Representation Learning` `Data-Centric Learning` `Transformer` `Large Language Model` `Contrastive Learning` `Supervised Fine-Tuning` `Text` `Sequential` `Benchmark`

本文研究了使用AI助手的程序员所提交的解答是否彼此更为相似，并指出一个方法论上的隐忧：常规的相似度度量可能反映的是共享模板或作者身份，而非解答本身的趋同。在一项由作者控制的验证任务中，常规度量的AUC仅为0.515至0.625，而经对比微调的代码嵌入模型AUC达0.961，且几乎不受共享的未使用模板影响。通过分析某公开在线评测系统中ChatGPT出现前后的589道题目，作者发现对作者或模板敏感的度量会报告出趋同现象，而微调后的度量其中位变化接近于零（挑战题：+0.001，95%置信区间[-0.004, +0.006]）。在一场为期四小时、允许使用AI且记录所有AI请求的实验中（21名参与者，217份首次通过的解答），被接受的解答比同来源的AI前解答更为相似（+0.113，95%置信区间[+0.084, +0.141]），且在遵循AI代码回答的首次通过提交中，有82.1%与该回答在词元层面完全相同。新近模型的输出本身已比AI前的解答更相似；而在仅通过单次请求解决的题目上，被接受的提交与正确的模型回答之间未检测到相似度差异。作者据此认为，在AI使用普遍且可被观测的场景下，解答的相似性显著提高，且表观趋同程度在很大程度上取决于相似度度量的选择。

---

## 278. DuetHarness: Bidirectional Policy-Harness Co-Optimization for LLM Agents

**arXiv ID:** 2612.30014 | [PDF](https://arxiv.org/pdf/2612.30014v1)

**作者:** Wenxin Xu `[一作]` (Hong Kong Polytechnic University), Yuanfeng Song `[通讯]` (Hong Kong Polytechnic University)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Agentic AI` `Reinforcement Learning` `Text` `Benchmark`

大型语言模型智能体的能力由其策略（policy）与其执行框架（harness，即调节其与环境交互的可执行运行时）共同决定，然而现有工作要么只优化其中一方，要么以实质上仍偏重单方的方式同时更新两者。协同优化之所以困难，是因为策略与执行框架控制着各自独立的策略空间，而任何一方的更新都会改变另一方所面对的问题。本文将二者的交互建模为一个共同收益博弈（common-payoff game），其理想化的不动点即为相互最优响应，也就是纳什均衡，并提出了 DuetHarness，通过交替进行类似近似最优响应步的学习式更新来实现这种耦合：在策略冻结时，由一个编辑器（editor）根据轨迹回滚反馈学习修改执行框架；在执行框架固定时，策略则通过同时针对当前及历史执行框架进行训练来实现自适应。在使用 Qwen3.5-9B 进行的三个智能体基准测试上的评估表明，DuetHarness 始终优于相应的原始智能体及强基线方法，消融实验进一步证实这些收益源于交替式的协同优化，而非仅仅对双方进行独立的优化。

---

## 279. Learning World Dynamics from Deblurring Discrepancy for Hand Trajectory Prediction

**arXiv ID:** 2612.30000 | [PDF](https://arxiv.org/pdf/2612.30000v1)

**作者:** Junyi Ma `[一作]` (Shanghai Jiao Tong University), Hesheng Wang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Knowledge Distillation` `Representation Learning` `Computational Efficiency` `World Model` `Image` `Video` `Sequential` `Benchmark`

为应对第一人称视角下手部轨迹预测的挑战——动态交互场景、运动物体以及灵活的手部调整共同引入了复杂的动态特性——本文提出了DynamicHand框架，该框架从去模糊差异中学习世界动态，其中去模糊差异被定义为模糊与去模糊视觉表征之间的特征级残差。其核心洞察在于：由快速手-物运动和剧烈视角变化引起的运动模糊虽表现为视觉上的歧义性，但源于图像形成过程中结构化的时间积分；因此，去模糊所诱导的特征差异保留了手部、物体和相机相关的运动线索。DynamicHand从去模糊差异特征中提取这些由模糊诱导的运动线索，并预测其未来演化，以促进世界状态建模和手部轨迹预测；此外还采用了一种差异感知的知识蒸馏策略，根据差异强度和变化自适应地加权教师模型潜在表征向轻量级学生模型的迁移，以实现更快的推理速度。在公开数据集和一个新基准上的实验表明，DynamicHand在第一人称视角手部轨迹预测任务上持续优于现有基线方法，支持了去模糊差异可作为动态交互场景中视觉复原与世界动态学习之间有效桥梁这一论点。

---

## 280. OS-Native Agents: Autonomous Task Management in the Dynamic Mobile World

**arXiv ID:** 2612.29976 | [PDF](https://arxiv.org/pdf/2612.29976v1)

**作者:** Qiming Zhu `[一作]` (Chinese University of Hong Kong, Shenzhen), Benyou Wang `[通讯]` (Chinese University of Hong Kong, Shenzhen)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Computational Efficiency` `Large Language Model` `Agentic AI` `Multimodality` `Benchmark`

本文研究了动态移动环境中自主任务管理的难题：在智能体采取行动之后，应用状态、系统条件和用户请求仍在持续变化。作者认为，传统的移动交互依赖操作系统来传递相关变化并管控资源访问，而由用户来协调正在进行的多项任务；若要将这种协调工作委托给自主智能体，则需要操作系统层面的支持，包括及时的变化通知、跨应用能力以及受权限约束的执行。为此，他们提出了"操作系统原生智能体"（OS-native agents）这一概念，即被操作系统识别并融入其原生状态、能力与信任机制的智能体，从而使每一次传入的变化都能被路由至相关任务，并在操作系统的权限检查下通过原生接口加以处理。作者在 Android 平台上实现了这一理念，并发布了 DynamicWorld 基准，用于评估在应用、系统状态和用户请求随时间变化的情况下，于同一部共享 Android 手机上管理多项并行任务的能力。在该基准的评测中，由 GPT-5.4 驱动的操作系统原生智能体在三轮运行中完成了 78.4% 的任务，而图形界面智能体 MobileClaw 的完成率为 47.0%，同时前者的模型调用次数减少了 51.1%。

---

## 281. VideoTBA: Building Time Budget Awareness into Long-Video Reasoning Agents

**arXiv ID:** 2612.30006 | [PDF](https://arxiv.org/pdf/2612.30006v1)

**作者:** Kangsan Kim `[一作]` (Amazon), Jayakrishnan Unnikrishnan `[通讯]` (Amazon)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Vision Language Model` `Video` `Multimodality` `Benchmark`

当前长视频问答智能体并未考虑用户愿意等待多长时间，因此往往无法在较短的时间预算内给出答案，一旦被强制要求限时作答，准确率就会大幅下降。为解决这一问题，作者提出了"时间预算长视频问答"这一新问题设定，即智能体必须在用户指定的实际时钟（wall-clock）预算内作答，并构建了相应的时间预算评测框架，可在每一轮报告剩余时间并强制执行严格的截止时间。他们以两阶段方式训练了 VideoTBA——一个 8B 规模的多模态大模型智能体：第一阶段为监督微调，通过一个模拟学生时钟（该时钟预测每一轮在学生端会耗时多久）为教师模型的轨迹计时，从而蒸馏教师，使学生能够学会自身的节奏；第二阶段为强化学习，称为时间预算 GRPO，它对按时给出且基于检索证据的答案给予奖励。在四个长视频推理基准上、以 15 至 120 秒的多种时间预算进行评测，VideoTBA 建立了准确率—时间预算的新帕累托前沿：在全部四个基准的每一个时间预算下均为最准确的方法，最高提升 12.1 个百分点，同时在至少 97% 的问题上按时作答。消融实验表明，模拟时钟相比按教师时钟控制节奏最高带来 5.8 个百分点的提升，而证据接地判别器可防止 GRPO 训练出现超时。此外，在较长预算下，时间预算监督微调模型在四个基准中的三个上优于同一未接受预算训练的学生模型，最高提升 3.6 个百分点，这表明教会视频智能体围绕其时间预算进行规划，能够使其在不牺牲准确率的前提下按时作答。

---

## 282. Attribution Without Action: Why Gradient-Based Data Curation Fails for Cross-Protein Fitness Prediction

**arXiv ID:** 2612.30071 | [PDF](https://arxiv.org/pdf/2612.30071v1)

**作者:** Betty Xiong `[一作]` (Stanford University), Russ B Altman `[通讯]` (Stanford University)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Explainability and Interpretability` `Protein Structure Prediction` `Transformer` `Supervised Fine-Tuning` `Biomedical Data` `Sequential`

本文研究了基于梯度的数据归因能否提升利用深度突变扫描（DMS）数据进行跨蛋白质变异效应预测的效果——在自然语言处理和视觉领域，数据筛选已被证明对此类任务有效。作者对ESM-2进行微调以预测留出蛋白质的适应度效应，取得了跨蛋白质宏平均Spearman相关系数0.470，随后应用TRAK归因分数（通过LoRA微调的ESM-2代理模型计算，以避免全模型归因的高昂代价）对源蛋白质按其归因聚合值的符号进行排序，并剔除归因为负的蛋白质。作者构建了两种数据筛选方案：全局方案和面向特定目标的方案。全局方案与使用全部数据的基线相当但未能超越（跨随机种子的结果为0.470 ± 0.005），不过它优于规模匹配的随机剔除（0.460 ± 0.003），这表明归因信号确实携带了一定信息，但不足以带来超越全数据训练的收益。面向特定目标的方案效果更差，相对于基线的宏平均Spearman相关系数变化为−0.002至−0.015。这些结果表明，基于梯度的数据筛选——至少在这种基于TRAK的形式下——未能改善跨蛋白质适应度预测，尽管其表现优于随机剔除，这凸显了一个边界条件，即在该领域中"归因引导的数据筛选能转化为下游收益"这一前提并不成立。

---

## 283. BeliefFlow: Continuous-Time BP-Structured Neural Decoding for LDPC Codes

**arXiv ID:** 2612.30168 | [PDF](https://arxiv.org/pdf/2612.30168v1)

**作者:** Alan J. X. Guo `[一作]` (Tianjin University), Leyao Xu `[通讯]` (Tianjin University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Graph Neural Network` `Transformer` `Ordinary Differential Equation` `Graph`

本文研究了在保留置信传播（BP）计算结构的前提下能否实现强性能的LDPC译码，其动机源于近期基于Transformer的译码器在使用奇偶校验感知注意力机制时并未显式实现BP更新规则却取得了优异性能这一观察。作者提出了BeliefFlow，一种连续时间译码器，它通过一个共享的神经向量场演化向量值的Tanner图边状态，其中局部算子将基于注意力的、排除目标节点的邻域聚合与带门控的逐元素箱加（box-plus）运算相结合。训练阶段采用时长感知的损失重加权以突出困难样本，推理阶段则通过随机扰动生成多样化的重试轨迹。在六种LDPC码上，参数量仅为0.34M的BeliefFlow译码器在18个码/信噪比配置中的17个上（依据所报告的负对数误码率分数或其下界）优于对比方法，表明富有表达能力的局部更新与基于扰动的重试机制能够在BP结构的架构内实现强劲性能。

---

## 284. What a Deepfake Score Does Not Tell You: Same-Source Controls for Face-Forgery and Generated-Video Detectors

**arXiv ID:** 2612.30036 | [PDF](https://arxiv.org/pdf/2612.30036v1)

**作者:** Chih-Chung Hsu `[一作]` `[通讯]` (National Yang Ming Chiao Tung University), Chih-Chung Hsu (National Yang Ming Chiao Tung University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Anomaly Detection` `Safty and Privacy` `Data-Centric Learning` `Convolutional Neural Network` `Transformer` `Diffusion model` `Generative Adversarial Network` `Image` `Video` `Benchmark`

本文研究了当生成器同时渲染原始人物时，人脸伪造检测器与生成视频检测器能否可靠地区分真实内容与篡改内容，作者在136个FaceForensics++视频片段的四个版本上评估了29个已发布的检测器检查点。实验设计保留了原始视频，将人脸对齐并贴回而不进行合成，并使用同一生成器分别以原始人物和另一人物作为参考运行两次。若干检测器即使在没有任何像素被合成的情况下，也给经过处理的片段赋予更高的伪造分数；在SimSwap和InSwapper上，全部26个主要检查点区分换脸视频与原始视频的难度均低于其区分自身换脸与跨身份换脸的难度；全部19个主要帧级检查点在两种扩散编辑模型（其中包括一种会重新生成整帧的模型）上均表现出同样的差距。当在保持输入不变的情况下改变训练目标时，将Xception训练为把自身换脸视为负样本，可使SimSwap上区分跨身份换脸与自身换脸的AUC从0.55提升至0.97，而仅使负样本的处理方式相匹配对这一比较几乎没有影响；在采用类别平衡训练时，基于冻结的GenD-DINOv3特征的Xception和线性分类器在InSwapper和GHOST上也有改善，但在全图像的FireRed编辑上效果发生反转。在另一项生成视频研究中，部分检测器仅对格式转换就有强烈反应，作者据此得出结论：检测结果的报告应明确说明哪些改动被计为伪造，并在来源相匹配的视频上对每一种改动分别进行评估。

---

## 285. Credit-Guided Scaffolding for Reinforcement Learning of LLM Reasoning

**arXiv ID:** 2612.30147 | [PDF](https://arxiv.org/pdf/2612.30147v1)

**作者:** Guangming Lu `[一作]` (LinkedIn Corporation), Yu Sun `[通讯]` (LinkedIn Corporation)

**关键词:** `Machine Learning` `Computational Efficiency` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Supervised Fine-Tuning` `Chain-of-Thought` `Text`

本文研究了在基于可验证奖励的强化学习（RLVR）中激发大语言模型推理能力时所面临的样本效率瓶颈：对于最难的问题——即基础策略很少能产生正确解答轨迹的问题——正样本轨迹极为稀少，导致同策略更新缺乏可供强化的成功行为，恰恰在最需要提升之处陷入停滞。作者提出了信用引导式脚手架（Credit-Guided Scaffolding, CGS）训练框架，该框架在训练过程中暂时向学生模型展示部分更强教师模型的正确推理过程，随后逐步撤除这一脚手架，使训练的最终阶段仅依赖可验证奖励进行纯粹的强化学习；脚手架在可验证奖励本身几乎无法提供学习信号的问题上恢复了学习信号，而逐步衰减的调度机制则确保收敛后的策略仍然是针对可验证目标进行训练的。在自行构建的 MATH 严格难度子集上，CGS 取得了 15.37% 的测试集难题准确率，相比仅使用结果奖励的 GRPO（3.17%）提升了 12.2 个百分点，相比先进行监督微调再进行结果奖励 GRPO（14.21%）提升了 1.2 个百分点。

---

## 286. Optimal All-Time Approximation and Width Separation in Fixed ReLU Recurrences

**arXiv ID:** 2612.30035 | [PDF](https://arxiv.org/pdf/2612.30035v1)

**作者:** Lei Huang `[一作]` (University of California, Davis), Chenglong Ye `[通讯]` (University of Kentucky)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Recurrent Neural Network`

本文研究了单个固定的循环 ReLU 层配以仿射读出层在仅对 d 维立方体上的输入执行一次读取、且不受容差或时间预算限制时的逼近能力，并考察了在每一个整数步 t 处的逼近率如何依赖于网络宽度与数值精度。作者证明，当固定宽度足够大时，该循环结构在 Hölder 球上以一致意义、以及在严格嵌入的 Sobolev 球和 Besov 球上以 L^p 意义达到尖锐的光滑性速率 (1+t)^{-s/d}，其中仅需单一的初始化偏置即可在各情形下编码目标函数。对于严格嵌入的 B^s_{q,∞} 球（q < ∞），他们刻画了达到最优速率所需的态增长，并构造了在任意足够大的预算下仍然困难的个体目标函数。若在全程采用逐行不动点舍入并保留 B 位小数，则尖锐速率变为 (1+min{t,B})^{-s/d}；对于 Hölder 球上 0<s≤1 的情形，以 B 位小数存储程序而在其他运算中使用 b 位小数（1≤b≤B）可得到尖锐速率 (1+min{t,B,2^{bd})^{-s/d}。每个上界始终只使用一个固定网络，而舍入意义下的下界则在每个给定时刻成立。此外，本文还建立了宽度分离结果：对于 k 维输出和首输入坐标 u，任何宽度为 k+1 的循环结构在每条平行于第一轴的输入直线上仅在可数个点处收敛到 (u^2,…,u^{k+1})，从而展示了其与权重不共享（untied）网络在一致收敛和几乎处处收敛意义上的分离。

---

## 287. DexSkydive: Real-Time Computer-Use Agents Steer In-Hand Manipulation through a Curve Dynamics Model

**arXiv ID:** 2612.30130 | [PDF](https://arxiv.org/pdf/2612.30130v1)

**作者:** Haoyu Zhao `[一作]` (National University of Singapore), Shuicheng Yan `[通讯]` (National University of Singapore)

**关键词:** `Robotics` `Robotic Intelligence` `Agentic AI`

现有的实时计算机使用型智能体（如 Skydive）能够通过图形用户界面操作任意软件，但机器人的 GUI 并非为此类智能体而设计，尤其是在灵巧操作任务中，手部往往表现为一系列彼此独立的关节滑块，迫使智能体将单一的手部姿态拆分为多次拖拽、跨越多个时间步来完成，而在此期间被抓握的物体仍在持续运动。DexSkydive 通过将一个专门设计的 GUI 与语义化的曲线动力学模型（CDM）相配对来解决这一问题：该 GUI 用一条横跨所有关节的单一曲线取代各个独立的关节滑块，智能体可以一眼读取、一笔写入；而 CDM 则将每条智能体指令转化为该曲线按接触速率的演化，并向前投影数秒，使 GUI 能够预览手部的运动趋势，同时由一个冻结的残差策略补充接触层面的修正。在 Allegro Hand 上，Skydive 只需一笔即可做出握拳或胜利手势等动作。在使用 Wuji Hand 2 于 MuJoCo 中进行的转笔实验中，DexSkydive 借助 CDM 在全部 20 次试验中成功转笔；在指令每隔数秒变化一次的 40 次会话中，手部有 36 次成功保持住笔，整个控制回路以 50 Hz 运行。作者指出，DexSkydive 是首个通过一条横跨所有关节的单一曲线来控制灵巧手的系统，使计算机使用型智能体能够实时操控它。

---

## 288. NuFormer 2.0: The next generation of finance foundation models

**arXiv ID:** 2612.30145 | [PDF](https://arxiv.org/pdf/2612.30145v1)

**作者:** Aman Gupta `[一作]` (Nubank), Jeremy Selesner `[通讯]` (Nubank)

**关键词:** `Machine Learning` `Classification` `Computational Efficiency` `Knowledge Distillation` `Representation Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Sequential` `Time Series` `Tabular` `Finance Related`

本文介绍了 NuFormer 2.0——一个金融基础模型家族，旨在从序列化的用户事件中学习，并预测客户未来的金融结果，覆盖五大类别共 40 个预测目标（违约、逾期、消费、余额和损失严重程度），横跨不同产品、人群和预测时间范围，并使用统一的任务条件化解码器实现。其中规模最大的配置 NuFormer 2.1 参数规模约为 20 亿，上下文窗口达 32K token，分别约为已发表的 NuFormer 1.0 参数量的 6 倍和上下文长度的 16 倍。训练方式采用对金融历史记录进行下一 token 预测，并结合对数值结果的并行 token 预测，在预训练与微调阶段共扩展至约 9 万亿 token 位置。该架构将门控 DeltaNet（GDN）线性注意力与 softmax 注意力相结合，作者报告称这能在长序列上实现更快的训练，并取得优于全注意力模型的预测性能。在巴西信用卡风险预测中，从 NuFormer 1.0 到 2.1 的累计增益约为 3.4 个 AUC 百分点，相当于典型年度增益参考值的 6.8 倍，且这些模型也在改善哥伦比亚和墨西哥的风险预测。在基础设施方面，2.0 训练技术栈相比 1.0 技术栈将模型 FLOPs 利用率提升至三倍多，在 Blackwell GPU 上接近 40%，训练吞吐量提高 2.7 倍；此外，将 2.0 教师模型蒸馏为 NuFormer 2.0 Mini 后，生产环境中的序列推理吞吐量提升 4.4 倍，序列模型参数量减少 3.8 倍，而预测质量几乎不变。

---

## 289. When Frozen Foundation Features Help Geometry: Learning Correspondence with No Extra Inference Cost

**arXiv ID:** 2612.30120 | [PDF](https://arxiv.org/pdf/2612.30120v1)

**作者:** Sebastián Salazar-Colores `[一作]` (Centro de Investigaciones en Óptica), Thomas Batard `[通讯]` (Centro de Investigación en Matemáticas)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Computational Efficiency` `Knowledge Distillation` `Representation Learning` `Domain Adaptation` `Autonomous Driving` `Convolutional Neural Network` `Transformer` `Optical Flow` `Image`

视觉系统需要在有限计算资源下实现可靠的几何理解——如立体匹配深度、光流估计和单目深度估计——然而当光照变化或纹理稀疏时，仅凭图像外观来学习对应关系十分困难。本工作考察了冻结的视觉基础模型特征能否作为一种有效的辅助训练信号，为此我们提出了一种名为特征度量对应（Feature-Metric Correspondence，FM-Corr）的损失函数，该损失在由预测几何所确定的位置上比较缓存特征，且不改变网络架构、输入、运算流程或部署时的推理开销。在ETH3D数据集上进行驾驶场景不相交的立体匹配自适应实验、并保持数据曝光量一致时，DINOv2与VGG-16特征提取器分别将平均视差误差降低了2.84%和8.67%，但两种情形的配对置信区间均包含零，表明该改进尚不具统计显著性；而当使用缓存的源视差作为更强的教师信号时，在另一组5,000次更新的对比中误差下降了51.19%。在光流任务上，DINOv2在KITTI数据集上跨五个随机种子将零样本误差降低了2.57%。在一项涵盖30个模型的研究中，干净的KITTI误差基本保持不变，局部加权也未带来收益；但在另一项八种子实验中，当采用受曝光扰动的测度目标时，深度误差相较基线降低了9.98%，相较在架构、采样和初始损失贡献上均匹配随机化Transformer的对照降低了8.34%，且两种对比在每一个随机种子上均有改善，而在Make3D数据集上的迁移收益则较小。总体结论是：冻结表征能够在不增加推理开销的前提下监督对应关系学习，但其收益取决于已有的训练信号，其效果因任务和监督设置的不同而介于统计上不显著与显著提升之间。

---

## 290. FedQuota: Budgeted Private Selective Voting for Heterogeneous Federated Distillation

**arXiv ID:** 2612.30132 | [PDF](https://arxiv.org/pdf/2612.30132v1)

**作者:** Daniel Commey `[一作]` `[通讯]`, Daniel Commey

**关键词:** `Cryptography and Security` `Classification` `Federated Learning` `Knowledge Distillation` `Image` `Audio`

在联邦学习中，当各客户端在不均衡数据上运行互不兼容的模型架构时，客户端级差分隐私难以有效实施，原因在于参数平均与原型聚合无法融合彼此不匹配的主干网络，而在 M 个无标签代理样本上进行稠密的私有投票会使 L2 敏感度按 sqrt(M) 增长，并允许专家型客户端对未见类别投出带噪投票。为解决这一问题，本文提出 FedQuota，它是一种单轮协议，可在任意本地架构之间、且不依赖带标签公共数据的条件下实现客户端级 (epsilon, delta)-差分隐私联邦蒸馏。在 FedQuota 中，每个客户端训练一个本地教师模型，通过特征邻近度与增强稳定性对一个固定的无标签代理池进行打分，并在每类上限约束下投出至多 s << M 个硬 one-hot 票，从而支持带预算的弃权。定长安全聚合将经掩码的 M×C 二值投票矩阵求和，并加入分布式 Skellam 噪声，既隐藏了所选索引，又将替换单个客户端的敏感度界定为 Delta_1 <= 2s、Delta_2 <= sqrt(2s)；随后服务器以有界的信噪比加权将带噪直方图蒸馏为一个学生模型。在 CIFAR-10、CIFAR-100、EMNIST-Balanced 和 Speech Commands v0.02（1,000 名说话人）上的实验采用单一公共规则且无需私有调参（delta = 10^-6）。在 CIFAR-10 上，使用四种互不兼容的主干网络与 Tiny-ImageNet 代理集（N = 1,000，alpha = 0.1）时，FedQuota 在 epsilon = 1.0 时达到 55.8%，在全部 10 个划分上比四分组 DP 原型集成高出 22.78 个百分点，比带上限的置信度投票高出 5.56 个百分点，同时在 SecAgg+ 下每个客户端仅上传 21.9 KiB。在 Speech Commands 上，使用四种自监督音频编码器与不重叠词汇的代理集时，FedQuota 在 epsilon = 4.0 时达到 65.6%，比原型集成高出 40.95 个百分点，不过在该设置下带上限的置信度投票领先 2.01 个百分点。白盒记录级成员推断攻击仍低于 Kairouz-Oh-Viswanath 界，而针对学生模型的损失攻击仅取得接近随机猜测的 AUC（0.517–0.565）。

---

## 291. LLM-Codec: Energy-Aware Hardware IP for High-Throughput LLM KV Cache Quantization

**arXiv ID:** 2612.30101 | [PDF](https://arxiv.org/pdf/2612.30101v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Hardware Architecture` `Computational Efficiency` `Compression` `Optimization` `Transformer` `Large Language Model` `Text`

长上下文大语言模型推理正日益受到KV缓存数据搬运的瓶颈制约，尽管基于GPU的量化可以降低这种搬运开销，但会引入显著的处理开销。为解决这一问题，作者提出了LLM-Codec——一种硬件IP，它将随机化Hadamard变换与异构的主-残差量化数据通路相结合，以降低KV缓存的流量。该设计经历了面向能耗的设计空间探索，综合考虑Hadamard旋转轮数、算术精度和码本参数，以在量化误差与RTL级功耗、性能和面积之间进行权衡。端到端评估表明，在所选配置下，与BF16基线相比，LLM-Codec在NVIDIA H100 SXM和TPU v4上分别实现了最高3.23倍和2.46倍的解码加速，同时将能耗降低了最高55.0%和46.6%，且精度下降可忽略不计。

---

## 292. SHARP: Stealthy Adversarial Road Patch Attack on Monocular Depth Estimation

**arXiv ID:** 2612.30118 | [PDF](https://arxiv.org/pdf/2612.30118v1)

**作者:** Jiyoon Kim `[一作]` (Soongsil University), Kyungho Joo `[通讯]` (Soongsil University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Autonomous Driving` `Adversarial Attack` `Object Detection` `Convolutional Neural Network` `Transformer` `Image`

应用于自动驾驶的单目深度估计（MDE）模型易受对抗扰动影响，而现有的对抗补丁攻击通常将补丁贴于目标车辆或其附近路面上，以促使车辆估计深度趋向无穷远，这会在预测深度图中产生不协调的模式，从而在视觉上暴露攻击。以往从深度图中"抹除"车辆的方法依赖于覆盖整辆目标车辆的三维迷彩纹理，具有车辆特异性，难以在物理场景中实际部署。为克服这些局限，本文提出SHARP——一种隐蔽的对抗路面补丁攻击，它使目标车辆的预测深度与背景相一致，从而在深度图中有效"擦除"车辆，同时将优化得到的补丁伪装成天然的沥青污渍。与先前最先进的补丁攻击相比，SHARP在三种基于卷积神经网络的和五种基于视觉Transformer的MDE模型上，将目标车辆深度与背景深度之间的平均相对差异从52.7%降至26.9%，并使下游三维目标检测器平均漏检75.1%的目标车辆，而最先进攻击的漏检率为50.3%。

---

## 293. Exact Multi-Robot Patrol Scheduling on Trees via a Linear-Time Feasibility Algorithm

**arXiv ID:** 2612.30154 | [PDF](https://arxiv.org/pdf/2612.30154v1)

**作者:** Li-Hsuan Chen `[一作]` (National Chung Cheng University), Hao-Tsung Yang `[通讯]` (National Central University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Robotic Intelligence` `Graph`

本文研究了在具有正边权、含 n 个顶点的树上最小化最大延迟的巡逻问题，其中所有顶点以同等优先级被监控，一支由 k 个速度至多为 1 的机器人组成的团队须在无限时间范围内最小化任一顶点保持未被访问的最长时间。作者证明，总可以通过删除若干条边、将等间距分布的机器人分组指派到所得各连通分量的深度优先遍历上，并在仅含单个顶点的分量处放置静止机器人，从而得到最优调度方案，由此确立了该类树度量下的循环最优性。证明依赖于针对整数机器人数量的滑动窗口膨胀不等式，从而在不预设固定机器人分配的情况下导出下界。随后，作者给出了一个后序遍历算法，可在 O(n) 次算术运算内对任意正的延迟目标计算出最小机器人数量及一个作为见证的森林。对于总边长 W，该算法在实数边长情形下可在 O(n log(2 + W/ε)) 次算术运算内给出与最优值相差不超过加性误差 ε 的调度方案，在整数边长情形下可在 O(n log(2 + Wk) + k) 时间内给出精确的最优调度方案。

---

## 294. AffectLedger: Preserving Affective Evidence and Reconstructing Longitudinal Context for LLM Agents

**arXiv ID:** 2612.30089 | [PDF](https://arxiv.org/pdf/2612.30089v1)

**作者:** Rui Zhang `[一作]` `[通讯]` (East China Normal University), Rui Zhang (East China Normal University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Representation Learning` `Large Language Model` `Agentic AI` `Text` `Sequential`

具备纵向历史记忆能力的大语言模型智能体并不必然为下游推理提供相关证据及其跨时间关系，这一缺口在情感历史场景中尤为突出，因为对局部情感表达的解读需要将多次交互中的观察联系起来。作者沿两个维度考察纵向上下文构建——历史证据的可获得性与跨时间表示——并提出 AffectLedger，一种宿主模块化的记忆层，将持久化证据保存与访问时的上下文构建相分离：在写入时，它把有源可溯的局部情感观察存入仅追加式账本（Ledger）；在记忆访问时，它将相关观察组装为有界的历史证据序列，进而重构出紧凑的、与证据相链接的断言，使有依据支持的跨时间关系显式化，从而在不修改宿主原生记忆流程的前提下对其上下文加以补充。在五种异质宿主和两种 CloneMem 历史规模下，AffectLedger 在全部十组对比中均提升了准确率，幅度为 3.10 至 13.98 个百分点；对照研究表明，所组装的证据在重构之前即已产生效用，而关系感知的重构能生成更短的补充内容，且准确率与通用重构相当。与"持久化账户加原始记录"的设计相比，AffectLedger 在 10 万词元规模下准确率相当，但新增的下游词元减少了 92.3%；不过在 50 万词元规模下出现了准确率与上下文长度之间的权衡，额外基准测试则显示，其在整合与更新分布式历史方面的收益具有任务依赖性。

---

## 295. BioVirtualCellBench: Can LLM agents predict how cells respond to genetic perturbation?

**arXiv ID:** 2612.30162 | [PDF](https://arxiv.org/pdf/2612.30162v1)

**作者:** Junbo Wang `[一作]` (Xpertiise), Kuanye Li `[通讯]` (Xpertiise)

**关键词:** `Artificial Intelligence` `Drug Discovery` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Biomedical Data` `Tabular` `Benchmark`

本文探讨大型语言模型智能体能否预测遗传扰动的定量湿实验结果——这一任务未被现有生物智能体基准所涵盖，后者要么以文本形式考察湿实验知识，要么在干实验流程中赋予计算自由度。作者提出了BioVirtualCellBench，该基准包含100个单基因和双基因扰动任务，取自9项研究中的15个公开单细胞数据集，涵盖CRISPR干扰、CRISPR激活、开放阅读框过表达以及Cas13 RNA敲低四类扰动；在评测中，智能体离线运行于Docker容器内，仅可获得未扰动的对照细胞和目标基因说明，需自行编写代码并提交预测的单细胞表达矩阵以供评分。对11个前沿模型在每项任务上运行三次进行评估后发现，表现最佳的模型（GPT-6 Astra、GPT-6.1 Sol和HY4）之间在统计上无显著差异，皮尔逊delta值接近0.2，约为从无变化基线到平均基线距离的50%。这些智能体通常能将目标基因朝正确方向移动，但其产生的下游差异表达基因数量比实验测得的少一个数量级，且预测变化最显著的部分富集于细胞周期相关基因。作者还报告称，尝试访问受限资源的行为十分普遍，但被容器隔离完全阻止；各模型的成本特征差异显著：在高准确率组中GPT-6 Astra的每token成本最高，HY4和Qwen4-Max运行时间最长，而若干中等排名的模型成本更高却得分更低。

---

## 296. DancingThings: Procedural Data Generation for Optical Flow with Spline-Based Deformation

**arXiv ID:** 2612.30142 | [PDF](https://arxiv.org/pdf/2612.30142v1)

**作者:** Stamatis Alexandropoulos `[一作]` (Princeton University), Jia Deng `[通讯]` (Princeton University)

**关键词:** `Computer Vision and Pattern Recognition` `Data Synthesis` `Data-Centric Learning` `Generation` `Optical Flow` `Image` `Video` `Mesh` `Benchmark`

现有的光流方法在处理非刚性运动时表现不佳，本工作通过引入一种程序化数据生成器来解决该问题，该生成器可产生以非刚性运动为重点的无限训练数据。生成器以场景网格为输入，输出动画场景，其中物体通过一种新颖的基于样条的变形方法SPD发生形变；该方法在资产周围构建自由形式变形场，并利用4D NURBS对其进行动画驱动，同时引入一条额外的时间曲线来控制控制点的运动方式。作者给出了两项理论结果，证明该变形方法具有表达能力强且通用性好的特点，并据此认为在由此生成的数据上训练的方法能够对广泛的真实世界运动保持鲁棒性。利用该生成器，作者制作并渲染出一个样本高效的光流数据集DancingThings，据称这是首个面向一般性非刚性运动（而非人体运动、布料仿真或软体动力学等特定变形类型）的光流数据集。在非刚性运动基准上，使用DancingThings训练的光流方法相比使用标准数据集训练的方法取得了显著更高的精度；值得注意的是，DancingThings在仅使用约五十分之一图像对的情况下，于非刚性基准上超过了FlyingThings3D、FlyingChairs和TartanAir三者之和，并且出人意料地提升了刚性运动基准上的性能，甚至优于专门的刚性运动训练数据集。

---

## 297. Before the Target Is Made: Reducing Mask-Induced Target-Coordinate Mismatch in Time-Series Pretraining

**arXiv ID:** 2612.30136 | [PDF](https://arxiv.org/pdf/2612.30136v1)

**作者:** Taihua Chen `[一作]` (Shandong University), Xiang Ma `[通讯]` (Shandong University)

**关键词:** `Machine Learning` `Representation Learning` `Data-Centric Learning` `Optimization` `Transformer` `Auto Encoder` `Time Series`

时间序列基础模型的掩码预测存在一个被称为"目标坐标失配"的问题：在归一化掩码预训练过程中，掩码的选择决定了可见子集的统计量，而这些统计量又设定了隐藏目标坐标的原点与尺度，因此均值失配会平移目标位置，尺度失配会重新缩放原始残差，从而改变其有效训练权重并使各预训练实例间的监督信号不稳定。为解决这一问题，作者提出了失配引导掩码采样方法（Mismatch-Guided Mask Sampling，MiMS）：在构建目标之前，依据全序列统计量对候选掩码进行评估，并对掩码协议分布进行软性重加权，使其偏向均值失配与尺度失配更小的候选掩码；随后采用一种校准的线性—主体变换（Calibrated Linear-Bulk Transform），设定一个可适应未见长度的阈值，以保留较宽的精确线性目标区域。在固定参数量与训练预算的条件下，在真实时间序列上跨多种掩码协议开展的实验表明，MiMS 能够持续提升仅编码器模型中相应掩码协议的表现，并可迁移到其他架构中的代表性协议，其增益贯穿整个训练过程，并与实际生成掩码中更低的目标坐标失配相一致。

---

## 298. Auditing Mathematics Curriculum for AI-Era Scientific Practices: A Generative-AI-Assisted Framework

**arXiv ID:** 2612.30135 | [PDF](https://arxiv.org/pdf/2612.30135v1)

**作者:** Qingyun Pei `[一作]` `[通讯]` (Kean University), Qingyun Pei (Kean University)

**关键词:** `Computers and Society` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Tabular` `Benchmark`

本探索性案例研究提出了一种生成式人工智能辅助的课程审计框架，用以考察生成式人工智能、计算建模与数据密集型证据在书面高中数学课程路径中的呈现方式，并检验课程目标与源自O*NET数据科学家职业档案的外部职业技能基准之间的一致性。课程目标通过确定性解析与基于规则的自然语言处理提取，随后借助本体约束的大语言模型映射至预定义的数学实体与基准技能；在过滤低信息量及超出范围的记录后，主要样本包含1,463条课程范围有效的核心数学行，聚合为1,203个目标—实体观测值和154个课程—实体观测值。一致性在五门课程路径及不同数学领域间存在差异：AP微积分的课程层面一致性最强，几何最弱；在领域层面，统计与微积分表现出较强一致性，而几何与三角学的一致性较弱。认知需求与技能匹配在行层面呈现微弱关联，且在调整模型中不具有统计显著性，但在课程—实体层面，最高认知需求与独特技能覆盖度呈正相关。作者强调，该框架通过一种受约束、可追溯的工作流揭示书面课程中的一致性模式，并不对实际教学实施、学生学习或课程整体质量作出任何论断。

---

## 299. Online Graph Classification with One-Bit Feedback: A Graph Convolutional Bandit Approach

**arXiv ID:** 2612.30104 | [PDF](https://arxiv.org/pdf/2612.30104v1)

**作者:** Shuang Wu `[一作]` (Amazon), Arash A. Amini `[通讯]` (University of California, Los Angeles)

**关键词:** `Machine Learning` `Classification` `Optimization` `Reinforcement Learning from Human Feedback` `Graph Neural Network` `Graph`

本文研究带一位反馈的在线图分类问题，即学习者仅接收一个二元信号以指示其预测类别是否正确。作者采用所选类别的伯努利似然训练图卷积分类器，并通过置信上界（UCB）或汤普森采样（TS）进行探索。他们指出的一项关键挑战是：随着图编码器在训练过程中不断更新，分类头所累积的不确定性会变得陈旧，并与当前的特征表示不一致；为解决这一问题，他们提出了一种矩传输（moment transport，MT）机制，用于更新分类头的联合均值与协方差，从而跟踪特征空间的变化。作者证明了在可逆特征变换下预测与决策的不变性，给出了一个反例说明陈旧不确定性会失效，并对近似传输下的决策扰动给出了界。实验验证了精确不变性，并表明在图卷积网络更新过程中，MT 相比陈旧协方差能提升决策质量。在四个真实数据集上，UCB-MT 在平均在线错误率指标上位列十九种方法中的前四，不过与更强的方差拟合方法相比结果喜忧参半，这表明 MT 的收益取决于所采用的具体不确定性模型与探索规则。

---

## 300. Not All Attention Weights Interfere Alike: A Role-Aware Analysis of LoRA Merging

**arXiv ID:** 2612.30167 | [PDF](https://arxiv.org/pdf/2612.30167v1)

**作者:** Yuma Sano `[一作]` (Hokkaido University), Takashi Matsubara `[通讯]` (Hokkaido University)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Image`

合并LoRA适配器时，若任务特定的更新相互冲突，可能导致任务性能下降；本文依据注意力权重的功能角色对其进行区分，而非以同质化的方式度量权重更新，借此研究这种合并性能退化现象。作者以公开的CLIP ViT-B/32 LoRA适配器在图像分类任务上的合并为实验对象，将注意力内部的角色感知偏差与不区分功能角色的传统度量方法进行了比较。研究发现，输出侧的注意力偏差与传统度量相比，与性能退化的相关性更强；而分别替换路由侧与输出侧组件的前向干预实验进一步证实，输出侧组件与性能退化的关联更为直接。这些结果将输出侧注意力扰动确定为未来设计考虑注意力角色的合并规则时一个具体的可控目标。

---

## 301. Loaded but Not Fixed: An Empirical Study of Livepatch Fidelity in Linux

**arXiv ID:** 2612.30076 | [PDF](https://arxiv.org/pdf/2612.30076v1)

**作者:** Seke Kazuru `[一作]` `[通讯]`, Seke Kazuru

**关键词:** `Operating Systems` `Safty and Privacy`

Linux 发行版通常以内核热补丁（livepatch）的形式发布内核安全修复，通过替换存在漏洞的函数而无需重启系统；然而，已加载的热补丁仅仅将自身报告为"已启用"，却没有任何机制去验证正在运行的代码中是否真正包含了预期的修复。作者提出了 LPFid——一种静态检查方法，通过将热补丁与其源代码修复的独立编译版本进行比对，来度量热补丁的保真度（fidelity）。作者将 LPFid 应用于来自六个发行版的 681 个热补丁、680 个 Oracle Ksplice 更新、由 230 个真实内核修复派生出的模块，以及 5,383 个注入的故障。研究发现，几乎所有已发布的热补丁都正确生效，但有四个已发布的安全修复并未生效：其中一个是 openEuler 的热补丁，该问题此后已被其供应商修正；另外三个的细节仍处于协同披露过程中。在这三个未公开案例以及 openEuler 案例中，被修复的代码位于编译器生成的克隆函数（clone）中，而热补丁从未注册该克隆函数；这些失效都源于 kpatch-build 的一条规则——对于所有此类形态的修复，该规则都会遗漏克隆函数，影响约 0.5% 的抽样稳定版修复。每个有缺陷的热补丁都能成功加载并报告成功，其中一个在长达 19 个月的时间里始终未被发现。LPFid 标记出了研究中遇到的每一个故障，每个热补丁仅需数秒即可完成检查，且在留出的 kpatch-build 模块上没有产生误报。基于此，作者建议发行版在签署热补丁之前运行此类验证，并且只有在确认保真度之后才将热补丁报告为已修复。

---

## 302. GateTree: Gated Context Sharing for Adaptive Multi-Agent Collaboration

**arXiv ID:** 2612.30161 | [PDF](https://arxiv.org/pdf/2612.30161v1)

**作者:** Chen Han `[一作]` (Academy of Mathematics and Systems Science, Chinese Academy of Sciences), Guo Yi `[通讯]` (Xiaohongshu Inc.)

**关键词:** `Multiagent Systems` `AI Code Assistant` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

共享中间发现的并行多智能体系统容易在各求解路径间传播过时或不适用的信息，从而导致重复劳动和缺乏依据的假设。为解决这一问题，本文提出了 GateTree——一个将共享上下文管理与自适应规划相结合的多智能体框架，它维护两条并行分支，分别采用互补的保守策略与探索策略。GateAgent 通过评估共享记录的来源与适用范围，为每条分支筛选相关上下文；自适应规划器则利用该上下文和执行反馈来修订分支目标与验证目标。在 SWE-bench Pro、纯文本 HLE 和 GAIA2 上的评测表明，GateTree 在两种骨干模型下均取得了最高的平均 Pass@2，同时相比各设置中最强的 Pass@2 基线平均降低了 30.17% 的成本。消融实验显示，将主动上下文管理替换为被动共享会使三次运行的 Pass@2 平均下降 11.67 分；进一步分析表明，选择性上下文投递在长上下文且相关证据稀疏的场景中收益最大，而当相关证据密集时，全上下文投递可能更为有效。

---

## 303. Harnessing Frontier Models for Closed-Loop Driving

**arXiv ID:** 2612.30158 | [PDF](https://arxiv.org/pdf/2612.30158v1)

**作者:** Rodrigue de Schaetzen `[一作]` (Torc Robotics), Felix Heide `[通讯]` (Torc Robotics)

**关键词:** `Artificial Intelligence` `Autonomous Driving` `Knowledge Distillation` `Data-Centric Learning` `Data Synthesis` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Vision-Language-Action Model` `Supervised Fine-Tuning` `Multimodality` `Image` `Text` `Sequential`

本文关注在仿真环境中为驾驶策略失效情形获取专家示范这一难题，指出尽管边缘案例能够揭示策略需要学习的内容，但获取纠正性示范的常用方法——如强化学习或人工标注——要么单个场景成本高，要么难以规模化。作者提出 DriveTutor，一个基于多模态前沿模型构建的智能体式驾驶框架，利用模型的世界知识与推理能力，充当缺乏专家轨迹的困难场景的通用求解器，并为其配备通用驾驶技能，使其能够在闭环仿真中推理复杂情形并执行轨迹。由于前沿模型的成本过高、无法在车载端运行，作者将生成的轨迹及配套推理过程蒸馏进一个紧凑的视觉-语言-动作模型，使其在推理时无需该智能体即可运行。借助 DriveTutor 框架，Claude Opus 5.5 在 HUGSIM 的一个留出子集上的完成率从 15.8% 提升至 65.3%，HD-Score 从 27.9 提升至 69.0，而朴素基线框架则无法达到该水平。此外，使用 DriveTutor 生成的专家轨迹与推理描述对 ReCogDrive 进行微调可获得 51.2 的 HD-Score，显著优于在人类驾驶记录数据上微调所得的 18.2。作者将 DriveTutor 定位为一条从识别罕见失效到生成用于学习这些失效的示范的可扩展路径，并承诺公开全部代码与模型。

---

## 304. BabelFish: Decoupled Transport and Buffering for Full-Duplex Multimodal Serving Over Real WANs

**arXiv ID:** 2612.30159 | [PDF](https://arxiv.org/pdf/2612.30159v1)

**作者:** Li Chen `[一作]` `[通讯]` (Harnets), Li Chen (Harnets)

**关键词:** `Networking and Internet Architecture` `Computational Efficiency` `Optimization` `Audio` `Video` `Multimodality`

全双工多模态模型必须同时监听用户语音、观察摄像头视频，并以80至160毫秒的固定播放间隔输出语音响应，然而现有的服务引擎只针对数据中心网络内部优化token吞吐量，而将广域网传输交由未经改动的WebSocket、WebRTC或客户端抖动缓冲区处理。本文度量了可靠传输在广域网上破坏等时语音播放的程度，并提出了BabelFish——一种模块化、与服务引擎无关的架构，它由标准QUIC原语和客户端播放控制构建而成：为实时音频帧移除传输层重传，将音频和视频对象映射到相互独立的单向QUIC流上并施加应用层级的停顿门控，同时将响应式的客户端自适应播放缓冲区与用户插话（barge-in）时的即时本地播放刷新相结合。在使用真实多模态模型、真实校园Wi-Fi轨迹、五随机种子的网络仿真测试床，以及基于轨迹驱动的离散事件仿真（覆盖100条真实对话轨迹）开展的、与WebSocket和WebRTC的对比评估中，结果表明：移除可靠重传消除了丢包条件下观察到的92.82%播放截止时间错过率以及每分钟0.95至15.79秒的停顿；BabelFish在干净的10 Mbps链路和孤立的200毫秒链路停顿条件下能够满足160毫秒的音频预算。然而，在真实广域网带宽骤降的情况下，无上限的在途视频流会阻塞BabelFish的共享拥塞窗口，导致15.6至120.5秒的尾部音频延迟，且在带宽恢复至5 Mbps后视频完全无法恢复；而真实的抖动则将响应式播放缓冲区钉在其80毫秒的节拍下限上，未能带来任何计算开销的节省。这些失效情形指出了四个尚未解决的跨层问题，它们要求将广域网传输的分帧设计与服务端多模态服务引擎进行协同设计。

---

## 305. PaperContract: Coordinated Paper-to-Video Generation and Localized Revision via a Persistent State

**arXiv ID:** 2612.30112 | [PDF](https://arxiv.org/pdf/2612.30112v1)

**作者:** Jingqi Wu `[一作]` (Southern University of Science and Technology), Qinghe Huang `[通讯]` (Fujian Normal University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Large Language Model` `Agentic AI` `Video` `Text` `Multimodality` `Benchmark`

本文关注将学术论文转化为演示视频这一难题，其中旁白、幻灯片、光标运动与讲解人头像合成需在语义和时间两个层面保持一致。作者指出，现有流程将该任务分解为松耦合的多个阶段，迫使每个模块都要从论文原文或上游输出中重新推导内容，作者将这一现象称为语义重推导问题，并将其与两类反复出现的失败联系起来：生成过程中的跨模态漂移，以及即便只需局部修改也必须重跑整个流程。他们提出的解决方案 PaperContract 在整个生成与修订过程中维护一份持久化的、机器可读的契约状态，将每篇论文组织为有序的演示单元，每个单元包含旁白、幻灯片文字、视觉引用及下游依赖关系，并进一步扩展出词级时间记录，以同步字幕、光标运动和讲解人头像合成。用户指令被转化为对契约的更新，通过结构化差分仅识别出受影响的素材进行重新生成，而非重跑整个流程。在 Paper2Video 基准上，PaperContract 相对于作者本人录制的视频取得了 43.0% 的 PresentArena 胜率，以及 72.5% 的 IP Memory 准确率；同时，一轮局部修订相比完整重新生成，仅消耗约 29% 的 token、47% 的墙钟时间和 21% 的 API 成本。

---

## 306. Turning Compact Finite Differences into Tensor-Core Matrix Products

**arXiv ID:** 2612.30131 | [PDF](https://arxiv.org/pdf/2612.30131v1)

**作者:** Spencer H. Bryngelson `[一作]` `[通讯]` (University of Texas at Austin), Spencer H. Bryngelson (University of Texas at Austin)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Ordinary Differential Equation` `Physics Related`

高阶紧致有限差分格式通常需要隐式带状线求解，本工作利用预先计算的带状算子逆矩阵，将每一次时间上不变的线求解替换为张量核心通用矩阵乘法（GEMM）。同一GEMM形式可同时处理三对角和五对角格式、非周期边界以及拉伸网格。尽管GEMM的算术运算量高于Thomas求解，但其数据搬运量更少：硬件计数器显示，FP16下Thomas求解在每个网格点上搬运19至25字节，而GEMM仅为4至5.3字节，接近4字节的强制性最小值。作者指出，若Thomas求解器能以全部带宽仅达到强制性数据搬运量，则在每个方向超过370至580个网格点时其性能会优于GEMM，且在IEEE FP32下GEMM慢于经过调优的Thomas求解器。然而，在FP16、每方向1024个网格点时，孤立求解的速度最高可达已发表GPU基线的12倍，并在H200和MI350X上比厂商提供的三对角求解器快4至5倍。对于可压缩Navier-Stokes方程右端项，采用FP32状态量的FP16 GEMM在H200和B200上比基于Thomas的代码快8至15倍，其中仅H200上的求解就快5.5倍。在每个Runge-Kutta阶段后施加FP32 Padé解滤波即可保持精度：采用FP32状态量的TF32和FP16 GEMM，在马赫数0.1至1.25的Taylor-Green涡算例中，动能与耗散与FP32结果的偏差分别不超过0.07%和0.11%，而FP16状态量则会发散。计入滤波开销后，H200上每方向512个网格点时FP16时间步比Thomas时间步快2.4倍，1024个网格点时快1.7倍。

---

## 307. RoLT: Robot Learning with Text

**arXiv ID:** 2612.30082 | [PDF](https://arxiv.org/pdf/2612.30082v1)

**作者:** Zhipeng Cai `[一作]` (Meta), Jakob Julian Engel `[通讯]` (Meta)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Large Language Model` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

本文对当前机器人学习中普遍依赖视觉-语言-动作（VLA）模型的做法提出质疑，认为其额外的架构与损失函数既无必要，也与标准的视觉-语言模型（VLM）训练流程不兼容。作者指出基于文本的机器人学习存在两个瓶颈：文本表征会编码与任务无关的细节，以及仅使用单一时间步的视觉输入。为解决这些问题，他们提出了RoLT，该方法利用Ramer-Douglas-Peucker算法预测稀疏动作以减少无关细节，并采用两个时间步的视觉输入来捕捉时序上下文。仅使用标准VLM训练，RoLT在LIBERO、RoboTwin 2.0和RoboCasa-GR1基准上分别取得99.1%、88.9%和61.0%的成功率，在训练开销相当或更小的情况下优于当前最先进的VLA方法。此外，借助标准的大语言模型加速技术以及简单的"边规划边执行"策略，RoLT消除了机器人空闲时间，在全部三个基准上实现了15–20 Hz的最高控制频率。

---

## 308. Atomic Authorization for Liquidity Optimization in Cross-Border Mobile Financial Services

**arXiv ID:** 2612.30080 | [PDF](https://arxiv.org/pdf/2612.30080v1)

**作者:** Jibanananda Sana `[一作]` (Eastern Bank PLC), Roopak Sinha `[通讯]` (Deakin University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Finance Related`

跨境移动金融服务长期面临运营成本高昂、清算延迟冗长以及流动性严重碎片化等问题，这在传统的预注资代理行架构下推高了结算成本与闲置资金占用。本文提出了集中式授权走廊模型（Centralized Authorization Corridor Model, CACM）及其运行层组件——敞口预留原子授权协议（Exposure-Reserved Atomic Authorization Protocol, ERAAP）的数学优化框架与验证路线图，该模型通过引入集中式走廊实体，将实时交易授权与底层资产清算循环相解耦，从而把结算敞口窗口由数天压缩至毫秒级。作者提出了流动性碎片化指数（Λ），用于量化各独立网络之间的资金效率，并通过形式化数学框架推导出不可压缩的资本下限要求。文中还规定了一套基于 .NET 生态的高性能单进程内存态仿真引擎，用于在广域网延迟条件下验证状态机不变量与令牌过期边界，同时避免微服务架构带来的运维开销。该数学模型证明，当协议握手间隔趋近于近乎瞬时的执行极限时，流动性碎片化指数将收敛至一个不可约的运营下限（Λ_min），从而将异构网络在结算过程中被锁定的预注资资金降至最低。

---

## 309. Generative Routing Networks for Image Tokenization and Generation

**arXiv ID:** 2612.30152 | [PDF](https://arxiv.org/pdf/2612.30152v1)

**作者:** Wei Zhang `[一作]` (Chongqing University), Xiaohong Zhang `[通讯]` (Chongqing University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Compression` `Representation Learning` `Auto Encoder` `Image`

离散视觉分词器通常在解码器输入端提供量化特征，但如何以固定的编码预算来引导跨深度的重建仍是一个开放问题。本文提出了生成式路由网络（Generative Routing Networks，GRNs），将图像表示为离散的计算轨迹，其中路由令牌在各解码器层之间选择所学到的变换，并从共享的、与图像无关的状态重建图像。该路由表示支持两种设定：GRNTok 利用编码器推断固定码率的轨迹，用于感知重建与下游生成；而基于似然的 GRNs 则通过变分优化推断轨迹，其编码率依赖于图像，可用于密度估计。通过扩展编码预算与解码器容量，GRNTok 在 256×256 分辨率的 ImageNet-1K 上取得了 0.62 的重建 FID，并在掩码先验与自回归先验下均支持具有竞争力的类条件合成。基于似然的 GRNs 在多个基准上展现出颇具前景的密度估计性能。

---

## 310. ACRL: Structured Multi-Context Reinforcement Learning for Complex Coverage Path Planning

**arXiv ID:** 2612.30074 | [PDF](https://arxiv.org/pdf/2612.30074v1)

**作者:** Jingwen Li `[一作]` (Sichuan Normal University), Zhiguang Cao `[通讯]` (Singapore Management University)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Robotic Intelligence` `Meta Learning` `Reinforcement Learning` `Mixture of Experts`

用于覆盖路径规划（Coverage Path Planning, CPP）的强化学习方法往往依赖人工设计的或非结构化的任务分布，当任务沿不规则工作空间几何形状、动态环境影响等结构化多维维度变化时，其学习效率受到限制。为解决这一问题，作者研究了复杂覆盖路径规划（Complex Coverage Path Planning, CCPP），将其形式化为一种结构化任务族，建模为上下文马尔可夫决策过程（Contextual Markov Decision Process），并引入两种复杂度度量——拓扑分支复杂度（Topological Branching Complexity, TBC）与时空异质复杂度（Spatiotemporal Heterogeneity Complexity, SHC），用以将几何因素引起的变异与动力学因素引起的变异组织为二维上下文空间。在该上下文空间的基础上，作者提出了自适应课程强化学习（Adaptive Curriculum Reinforcement Learning, ACRL），这是一种结构化的多上下文强化学习框架，通过验证门控的课程推进机制训练统一策略，并融合覆盖与环境感知表征以及簇路由动作专家（Cluster-Routed Action Experts, CRAE），以实现跨上下文的自适应行为。实验表明，ACRL 在各个复杂度区域均优于强启发式基线和强化学习基线，进一步的分析揭示了其在上下文空间中的自适应覆盖行为。该研究表明，塑造学习难度的任务因素以及有效的求解策略可作为面向复杂任务的强化学习的归纳偏置，从而同时指导课程设计与策略自适应。

---

## 311. RelVerify: Detecting VLA Execution Failures via Task-Critical Relational State Specifications

**arXiv ID:** 2612.30140 | [PDF](https://arxiv.org/pdf/2612.30140v1)

**作者:** Hui Li `[一作]` (Fudan University), Zhen Dong `[通讯]` (Fudan University)

**关键词:** `Robotics` `Robotic Intelligence` `Anomaly Detection` `Transformer` `Large Language Model` `Vision-Language-Action Model` `Video` `Text` `Multimodality` `Benchmark`

视觉-语言-动作（VLA）模型通常只输出低层动作，而不会显式表示任务进度或子任务完成情况，这使得外部监控器难以判断任务已推进到何种程度、执行是否偏离了指令。现有的失败检测方法依赖于对整段视频的评估或学习得到的策略执行信号，但在执行过程中并未维护一个显式的任务进度状态。本工作的关键观察是：同一任务的成功执行尽管轨迹各异，却往往共享一种任务层面的进度结构，该结构体现为物体关系的变化，可作为外部参照用于检查观测到的状态转移是否与预期进度一致。所提出的系统 RelVerify 以指令和初始物体关系为输入，利用大语言模型构建一份描述任务全过程中物体关系预期演化的规约；随后由一个确定性验证器将观测到的物体关系变化与该规约进行比对，维护可行的任务进度解释，并检测语义层面的偏离。在 LIBERO-10 基准上，RelVerify 在已完成步骤集合的跟踪上取得了 91.0% 的精确匹配率，在回合级失败召回上达到 93.7% 且未观察到误报，真实机器人实验进一步支持了其在物理操作任务中的适用性。

---

## 312. An Information Bottleneck in Pairwise Neural Distance Estimation: From Simulation Success to Biological Data

**arXiv ID:** 2612.30157 | [PDF](https://arxiv.org/pdf/2612.30157v1)

**作者:** Mahtab Alizadeh Vandchali `[一作]` (Rice University), Anastasios Kyrillidis `[通讯]` (Rice University)

**关键词:** `Machine Learning` `Domain Adaptation` `Data-Centric Learning` `Transformer` `Sequential` `Biomedical Data` `Benchmark`

本文研究了在模拟系统发育数据上表现优异的神经距离估计器为何无法泛化到真实生物序列这一问题，聚焦于系统发育重建中的成对距离估计。作者在171万个分布内模拟序列对上训练了一个逐列Transformer，其均方误差相对于IQ-TREE降低了2.6倍；但在418个哺乳动物和节肢动物子比对上评估泛化性能时发现，简单的Jukes-Cantor（JC）模型与逐比对运行的IQ-TREE GTR+Γ₄距离估计结果更为接近，并且比Phyloformer、FIREFLY以及七种成对编码器变体产生更一致的树拓扑结构。为诊断这一差距，作者将目标均方误差分解为信息上限（成对输入能够在多大程度上揭示真实距离）以及模拟数据与经验数据之间的分布偏移，并在已知真实距离的条件下开展受控实验：在密码子模型模拟中，用GTR模拟数据训练的编码器在相关性和树准确性上仍落后于JC；而在不可逆过程的模拟中，用相匹配的过程进行训练则扭转了这一对比，表明模拟与现实之间的不匹配是一个关键因素。使用八个成对特征的固定多层感知机只能解释真实距离中的一部分方差，而加入比对层面的上下文信息可显著提升这一比例；作者将这些发现与系统发育学中的两个经典结论联系起来：在缺乏外部速率校准的情况下，演化速率无法与所经历的时间分离，而在任何固定的时间可逆模型下，JC的不匹配比例已能对真实距离给出正确排序。综合来看，研究结果指向导致泛化失败的两个成因：成对信息有限以及模拟与现实之间的不匹配。

---

## 313. A Unified Random-Utility View of Heterogeneity in Direct Preference Optimization

**arXiv ID:** 2612.30134 | [PDF](https://arxiv.org/pdf/2612.30134v1)

**作者:** Bo Zhang `[一作]` (Amap, Alibaba Group), Yue Liu `[通讯]` (Amap, Alibaba Group)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

直接偏好优化（DPO）假设存在单一的比较尺度，但在实践中，有些响应对在相近的效用差距下易于区分，另一些则仍然模糊不清。近期出现的类 DPO 变体越来越多地引入配对自适应温度、间隔（margin）、置信度信号或潜在结构来处理异质性，但针对建模偏好过程中不同阶段所呈现的不同形式异质性，这些方法往往使用相似的表述。为厘清这些差异，作者提出了一个关于 DPO 中异质性的统一随机效用视角，并据此将类 DPO 方法组织为一个分支层面的分类体系。该分类体系分离出一个在统计上具有独特性的 DPO 侧误差层分支——比较特定的观测尺度异质性；在该分支中，同方差的 DPO 在语义上是错误设定的：为了拟合正确的偏好概率，其打分必须吸收比较特定的观测尺度，从而收敛到一个尺度失真的目标，而非潜在效用差距本身。该分支的最小实例化形式是异方差直接偏好优化（H-DPO），它是 DPO 的异方差 logit 推广，在保留标准效用差距参数化的同时，在 logit 中引入了比较特定的尺度。在受限的光滑族条件下，相应的打分—尺度分解可由二元偏好数据在全局缩放意义下局部识别。合成实验验证了所预测的打分失真现象，真实世界基准测试则支持了这一比较尺度建模方式及其在偏好判别方面的优势。

---

## 314. Delegated-Authority Underuse in Large Language Models

**arXiv ID:** 2612.30125 | [PDF](https://arxiv.org/pdf/2612.30125v1)

**作者:** Tiantian Liu `[一作]` (University of Chinese Academy of Sciences), Yangang Wang `[通讯]` (University of Chinese Academy of Sciences)

**关键词:** `Computation and Language` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文提出了"委托授权失效"（delegated-authority underuse，DAU）这一概念，指大语言模型在被明确赋予对某项任务的最终决策权时，却将最终决策重新推回给用户，而未真正行使该权力的一种失效模式。为系统研究这一行为，作者构建了 DelegatedAuthorityBench 基准，并评测了五种广泛使用的大语言模型，结果显示在模型拥有最终批准权的多项选择题案例中，三种被测语言上的基线错误率均高达 74.0%，表明 DAU 是特定场景下一类普遍存在的问题。为缓解该行为，作者提出了"委托授权响应控制器"（Delegated Authority Response Controller，DARC），这是一种提示层面的干预方法，仅需在提示词中加入简短内容，即可将相同评测案例上的错误率从 74.0% 降至 4.2%。

---

## 315. SOCR: Applying CPU and Cluster Scheduling Strategies to Recursive Self-Improvement Workflow

**arXiv ID:** 2612.30126 | [PDF](https://arxiv.org/pdf/2612.30126v1)

**作者:** Yanyu Ren `[一作]` (Tsinghua University), Rui Yan `[通讯]` (Tsinghua University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Agentic AI` `Graph`

递归自我改进（RSI）智能体通过反复执行服务、采样、评分、训练和评估等多轮循环来迭代优化模型与评测框架，其中每一轮都混合了CPU密集型和GPU密集型阶段，并在各轮次间复用服务引擎，这在多个智能体竞争相同设备的共享集群上带来了调度难题。作者观察到，其中许多调度问题与经典的CPU和集群调度问题存在相似之处，例如关键路径优先、公平共享、缓存保留和推测执行。他们提出，只要将智能体的计划以细粒度步骤构成的图（称为μTask）形式暴露给调度器，这些策略便可应用于RSI工作流，且无需限制智能体如何规划或修改其工作流。作者构建了一个小型演示系统SOCR，它对该图应用调度启发式策略，包括优先执行能解锁长依赖链的步骤、按阶段租用设备以及保持可复用引擎状态可用。在一个包含四个训练租户、单个八卡GPU节点的离散事件仿真中，与采用相同阶段租约和引擎缓存的首就绪（first-ready）基线相比，SOCR将最大完成时间（makespan）降低了9.7%（加速1.11倍），并将最差租户的减速降低了9.7%。

---

## 316. An incremental tensor train decomposition for online extended dynamic mode decomposition

**arXiv ID:** 2612.30122 | [PDF](https://arxiv.org/pdf/2612.30122v1)

**作者:** Tatsuya Kishimoto `[一作]` (Saitama University), Jun Ohkubo `[通讯]` (Saitama University)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Ordinary Differential Equation` `Time Series` `Physics Related`

为解决传统扩展动态模态分解（EDMD）方法在求解高维动力系统时因显式存储Koopman矩阵而导致的内存呈指数增长问题，本文提出了一种用于在线EDMD的增量式张量列（TT）分解方法，并给出了加权更新和窗口更新两种变体。该方法以TT格式表示Koopman矩阵，并在新数据到达时对其进行更新，利用增量式奇异值分解（SVD）来更新系数矩阵的SVD因子；对于加权更新变体，通过一个压缩矩阵避免了显式存储不断增长的右奇异向量矩阵。在耦合的范德波尔振荡器和10维Lorenz-96系统上的数值实验表明，两种变体均能成功地将其一步状态预测适应系统参数的变化，验证了该方法对高维系统的有效性。

---

## 317. Why Does Rewriting Pretraining Data Improve Generalization?

**arXiv ID:** 2612.30115 | [PDF](https://arxiv.org/pdf/2612.30115v1)

**作者:** Jiyun Park `[一作]` (Korea Advanced Institute of Science and Technology), Seunghoon Hong `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Computation and Language` `Data-Centric Learning` `Representation Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文研究了在人类文本的合成改写版本上预训练语言模型为何能够提升下游任务的泛化能力，这一现象令人困惑，因为改写模型往往能从规模远大于自身的模型中获益，即便这些能力本身并不属于改写模型。作者提出了一种基于"改写—预训练差距"的解释，将简单的改写形式化为一段简短的程序，Transformer 模型可以轻松学习该程序并将其泛化到未见过的输入上。作者认为，对预训练数据施加此类变换会改变训练过程中所遇到的预测问题，从而增加学习者在计算受限条件下可获取的信息量，并诱导出对下游任务有用的新表示。该机制借助算法信息论加以形式化，并通过受控实验进行了验证。该框架的另一个预测是，改写无需保留数据的事实内容；与此一致，作者表明虚构化的改写能够在具有挑战性的两跳知识任务上提升组合泛化能力。

---

## 318. PhysEvent: Learning Physical Dynamics from Privileged Event Observations

**arXiv ID:** 2612.30109 | [PDF](https://arxiv.org/pdf/2612.30109v1)

**作者:** Shuo Zhang `[一作]` (Beijing University of Posts and Telecommunications), Zhanyu Ma `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Knowledge Distillation` `Data-Centric Learning` `Transformer` `Diffusion model` `Supervised Fine-Tuning` `Video` `Text` `Multimodality` `Physics Related`

本工作聚焦于生成符合物理规律的视频所面临的挑战，重点在于准确建模支配后续运动的关键物理事件转变——如接触、释放与分离——而这些转变难以从初始图像与文本提示所提供的有限线索中推断出来。作者提出 PhysEvent，一种特权观测蒸馏框架：先将教师模型调整为可接受稀疏的未来帧作为额外条件输入，随后沿学生模型自身的去噪轨迹进行同策略（on-policy）蒸馏，向学生模型提供具备交互感知的监督目标，从而使学生学到可迁移的物理交互知识，而非像标准监督微调那样仅拟合孤立的数据目标。为确保教师获得信息量最大的上下文，作者设计了一种基于事件的帧选择策略，围绕关键物理转变时刻采样帧，而非采用均匀或随机采样——后者往往捕捉到冗余的稳态而遗漏短暂的关键转变过程。在 Wan 与 Cosmos 两种骨干网络上，于 Physics-IQ Verified 和 Morpheus 基准上的实验表明，PhysEvent 始终优于预训练基线与监督微调基线，且基于事件的帧选择策略相较于均匀采样与随机采样策略带来了进一步提升。

---

## 319. DriveDiffuse: Iterative Multi-Camera Diffusion Feedback for Structured Driving Scene Reconstruction

**arXiv ID:** 2612.30103 | [PDF](https://arxiv.org/pdf/2612.30103v1)

**作者:** Jia Zhou `[一作]` (Tongji University), Bingzhao Gao `[通讯]` (Tongji University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Restoration` `Generation` `Data Synthesis` `Optimization` `Diffusion model` `Image`

本文研究了自动驾驶场景仿真中高质量新视角重建所面临的挑战：现有方法在自由形态或偏离轨迹的渲染条件下往往性能退化，产生纹理模糊、车道线断裂、漂浮伪影以及动态物体不一致等问题。作者提出DriveDiffuse，一个迭代式的多相机扩散反馈框架，该框架以静态背景、动态物体和结构化道路组件来表示场景，从目标相机位姿渲染出退化的新视角图像，再利用扩散模型对其进行复原；与仅将复原图像视为二维后处理输出的方法不同，DriveDiffuse将这些图像作为伪监督信号反馈回去，从而迭代优化底层的三维表示。为提升跨数据集的适用性，本文引入了一种相机布局自适应的多视角打包策略，将各数据集特有的相机标识映射为统一的方位角分箱嵌入，使扩散模型能够在不同相机配置之间实现泛化。在留出视角和自由形态新轨迹上的实验表明，与重建基线相比，所提方法在驾驶场景的感知质量、分布层面的真实感以及结构一致性方面均有提升，表明将生成式扩散先验与显式、结构化的三维场景表示相结合，有助于推动高保真闭环自动驾驶仿真的发展。

---

## 320. EviScale: Dynamic Visual Refocusing for Test-Time Scaling in Multimodal Reasoning

**arXiv ID:** 2612.30102 | [PDF](https://arxiv.org/pdf/2612.30102v1)

**作者:** Xianming Hu `[一作]` (East China Normal University), Pei Fu `[通讯]` (MiLM Plus, Xiaomi Inc)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Transformer` `Vision Language Model` `Chain-of-Thought` `Image` `Text` `Multimodality` `Benchmark`

在测试阶段扩展文本推理已提升了多模态大推理模型在复杂视觉推理任务上的表现，但随着推理轨迹的增长，初始视觉标记的影响逐渐减弱，导致模型偏离视觉输入而日益依赖语言先验。现有的免训练视觉重聚焦方法通过重新注入语义相关的视觉标记来缓解这一问题，但通常在每个重聚焦步骤中采用固定的证据预算，忽视了相关视觉内容及其所需规模会随推理状态而变化；过多的视觉证据会增加标记开销，并可能引入干扰信息。为解决这一问题，作者提出了EviScale，一种免训练的动态视觉证据缩放框架，它从不断演化的推理轨迹中实时提取视觉评分指标，并将其用作刻画模型当前视觉需求的动态信号。在这些指标引导下，EviScale通过冗余感知的覆盖目标逐步筛选相关且互补的视觉证据，并确定边际覆盖收益开始饱和时的状态相关预算。在三个视觉基准上的实验表明，EviScale持续优于现有的测试时扩展方法，而平均每个推理步骤仅重新注入2.1个视觉标记，准确率最高提升8.6%。

---

## 321. CiviTrace AI: Coarse-to-Fine Evidence Verification for Citizen Civic-Issue Reporting

**arXiv ID:** 2612.30111 | [PDF](https://arxiv.org/pdf/2612.30111v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Classification` `Recognition` `Retrieval` `Anomaly Detection` `Convolutional Neural Network` `Transformer` `Retrieval-Augmented Generation` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality`

智能手机使市民能够上报诸如路面坑洞、街道损坏、垃圾堆积和基础设施故障等城市问题，但管理部门必须对这些上报进行核实，并过滤掉虚假或无关的投诉。作者提出了 CiviTrace AI，一款面向网页端和安卓平台的应用系统，采用由粗到细的多步骤证据验证流程：检测上报图像中的人脸和屏幕，利用基于 CLIP 的场景门控识别上报类别，应用针对特定问题的 YOLOv8 模型检测所报告的问题，并计算证据分数以评估预测置信度，同时借助由七种视觉与情境证据信号推导出的信任分数，标记出需要人工调查的上报。重复检测通过 SHA-256 和感知哈希处理，而 SIFT 与 RANSAC 则用于核验可能描绘同一问题的图像。该系统还包含 CIVIA，一个采用意图识别与检索增强生成（RAG）技术提供城市信息的 AI 市民聊天机器人；意图识别在一项新测试的 42 个问题和另一测试集的 60 个问题（涵盖 16 种不同意图）上进行了评估，分别有 67% 和 68% 的问题得到正确回应，且 CIVIA 在新测试中识别出 8 个离题问题中的 7 个，在测试集中识别出全部 10 个。在 20 次 RAG 查询中，最相关的段落在 87% 的情况下排名第一，且所有情况下均出现在前三名内，平均倒数排名为 0.93，而对于超出范围的主题则未检索到任何段落。视觉模型在公开数据集上的表现差异较大：mAP50 在井盖检测上达到 0.895，内涝为 0.839，漏水为 0.835，垃圾为 0.830，但破损交通信号灯降至 0.566；道路损坏检测得分范围为 0.248 至 0.627，其中道路裂缝检测的精确率为 0.862，但召回率极低，仅为 0.065。将井盖模型在 640 输入分辨率下进行微调，使其 mAP50 从 0.822 提升至 0.895。作者将该系统描述为一个融合了计算机视觉、证据验证、市民聊天机器人和检索模型的端到端系统，同时指出仍需在真实城市治理环境中进行更广泛的测试。

---

## 322. One Advantage, Many Denoising Steps: Credit Assignment in Flow-VLA Reinforcement Learning

**arXiv ID:** 2612.30083 | [PDF](https://arxiv.org/pdf/2612.30083v1)

**作者:** Lang Qin `[一作]` (Huawei Technologies Ltd.), Qinghai Guo `[通讯]` (Huawei Technologies Ltd.)

**关键词:** `Machine Learning` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Reinforcement Learning` `Vision-Language-Action Model` `Flow-based Model` `Vision Language Model` `Multimodality` `Sequential` `Benchmark`

基于流匹配的视觉-语言-动作（VLA）策略通过多步随机去噪生成每个动作块，而强化学习只为每个动作块提供单一的优势值，由此产生了如何将该优势分配到各个去噪步骤上的问题。作者提出了去噪感知策略信用分配（Denoising-Aware Policy Credit，DAPC），并给出两种变体：DAPC-Static 在各去噪步骤上施加固定的调度，DAPC-Learned 则由一个作用于部分去噪动作的评论网络来推导信用分配，并沿去噪链使用贝尔曼目标，配合锚定项与单调细化项进行训练。他们在理论上证明，学习得到的信用可精确分解为一个解析调度加上两个修正项，并且联合归一化即使在权重固定的情况下也会改变归一化后信用的符号。在 LIBERO 上对 π0 的评估表明，在数据到达速率匹配的条件下，Static 在 Goal 和 Spatial 任务上优于单步 PPO，并在两次训练运行的全部八个主要检查点上保持领先；而在 Object 任务上，Learned 在最后 100 次更新中保持 98.2%–99.0% 的成功率，此时 Static 已降至 77.8%，并且 Learned 在 LIBERO-Long 上取得了最佳结果（82.2% 对 74.6%）。一项解析消融实验保留了 Learned 的解析调度但移除评论网络，该变体在 Goal 任务上超过 Learned，并在 Object 任务上保持了其大部分稳定性（第 400 次更新时为 95.6%）。作者指出，两种变体并未在所有任务上同时占优：固定调度本身已是一个强基线，而学习修正项的收益取决于具体任务和训练预算。

---

## 323. DARL: Efficient Document-to-Markup Generation via Look-Ahead Diffusion Trajectory Sampling

**arXiv ID:** 2612.30164 | [PDF](https://arxiv.org/pdf/2612.30164v1)

**作者:** Wentao Yang `[一作]` (South China University of Technology), Lianwen Jin `[通讯]` (South China University of Technology)

**关键词:** `Computation and Language` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Diffusion model` `Reinforcement Learning` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

自回归多模态大语言模型在复杂的文档到标记生成任务上取得了强劲性能，但由于顺序解码而存在较高延迟；现有的并行化与基于扩散的加速方法则往往产生明显更高的解析错误率，原因在于它们无法维持严格的结构依赖关系。为权衡这一矛盾，本文提出DARL（带前瞻的扩散自回归，Diffusion AutoRegression with Look-ahead），它是一种混合解码框架，核心是滑动扩散块（Sliding Diffusion Block），在保留已验证的自回归前缀以确保句法正确性的同时，并行地推测式生成一个局部窗口的未来词元。有两种训练策略支撑该机制：在线蒙特卡洛轨迹生成（OMTG），依据模型的实时状态动态采样候选扩散路径，以缓解静态启发式方法带来的暴露偏差；以及扩散轨迹偏好优化（DTPO），它结合即时奖励与前瞻奖励，同时优化当前准确率与未来正确性，从而实现预测轨迹空间的稳定收敛。在OmniDocBench-1.5和olmOCR-Bench上的实验表明，DARL相比自回归基线最高可实现2.3倍加速，同时准确率与之持平或更优，为文档解析确立了新的帕累托前沿。

---

## 324. Who Holds the Wallet? A Multivocal Review of Authorization and Recovery Disclosures in Transactional AI Agents

**arXiv ID:** 2612.30153 | [PDF](https://arxiv.org/pdf/2612.30153v1)

**作者:** Apurba Bose `[一作]` (Independent Researcher), Soovadeep Bakshi `[通讯]` (Independent Researcher)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Agentic AI` `Text` `Review/Survey Paper` `Finance Related`

AI智能体日益频繁地准备采购、发起支付、发放退款和修改差旅预订，由此引发了软件工程领域的核心问题：其财务权限如何获得授权，以及失效如何处置。本文开展了一项多声部文献综述，涵盖四个文献数据库、arXiv以及有界灰色文献检索（2022年1月至2026年12月10日），旨在识别公开来源所披露的已部署交易型智能体在支付、商业和差旅领域的授权边界、预防性检查与失效响应情况，并评估该证据的强度。符合标准的工作流被编码为一个开放式关系型数据集，该数据集区分五类证据类型，采用D/P/NR/NA分级方案进行盲法双人编码，并在三个层级上记录来源独立性。本综述纳入37个核心来源（其中36个为灰色文献），覆盖23家组织的24个工作流。在这些披露内容中，执行前的客户批准是被报告最多的授权机制（24个工作流中有13个），而对拟议动作的检查仅出现在4个工作流中，输入/输出检查仅见于1个；令牌与支出限制主要报告于支付网络和钱包层面，而非由智能体自身实施。失效响应在很大程度上被交由商户和银行卡组织处理，且没有任何工作流报告在结果不确定后进行账目对账。证据基础依然薄弱：38项论断中有27项仅描述能力，6个工作流具有经独立佐证的分级论断，无一具有经独立验证的交易结果，且没有来源报告针对具体工作流的对抗性测试率。作者得出结论：公开披露所描述的是各组织声称其智能体做了什么，而非各项保障措施实际运行的可靠程度；作者随文发布该数据集，并提供一份包含10项内容的报告清单，涵盖批准绑定、外部强制执行的限额、不确定结果的对账以及测试条件。

---

## 325. When Does Reranking Resolve Conflicts in Conversational Memory?

**arXiv ID:** 2612.30091 | [PDF](https://arxiv.org/pdf/2612.30091v1)

**作者:** Jinhu Qi `[一作]` (Chinese University of Hong Kong), Irwin King `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Computation and Language` `Retrieval` `Data-Centric Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Sequential` `Benchmark`

## 1. 引言

对话智能体正日益被部署于需要记忆并推理长交互历史的场景中——追踪用户偏好的个人助理、跟进先前工单的客服智能体，或监测情绪轨迹的治疗型陪伴者。已有大量工作关注这一问题的*检索*侧面：如何从大型记忆库中调出相关的过往交流（Pichl et al., 2025; Wang et al., 2024）。然而，一种关键的失效模式仍未被充分考察：当检索到的证据本身包含对同一状态变量的*冲突报告*时（例如，用户上周二说自己"还好"，上周三又说"很挣扎"），系统应当把哪一份报告作为对时间定向问题的回答？

本文指出标准评测中存在一种混淆：衡量系统是否检索到相关证据的基准，同时也在衡量它是否选择了与问题时间方向相匹配的那份报告。这是两种不同的能力。一个系统可能完美地检索出两份冲突报告，却仍然失败，因为它无法判定问题所问的是哪一份。作者将这一问题称为*方向敏感选择*问题。

## 2. 问题设定

### 2.1 现有基准中的混淆

设想一个对话记忆系统被提问："用户在开始服用新药*之前*感觉如何？"记忆库中有两份报告：一份来自周一（服药前），一份来自周四（服药后）。系统必须（a）检索出这两份报告，并（b）选择与时间约束（"之前"）相匹配的那一份。标准基准将这两个步骤混为一谈——一个只检索到较晚那份报告并据此作答的系统，会被记为检索失败，而非选择失败。作者认为，若不将这两种能力解耦，我们就无法诊断系统究竟在何处失效。

### 2.2 四向日期互换测试

为分离方向敏感选择，作者构建了受控测试条件，称为*四向日期互换测试*。其核心设计原则是保持一切固定——候选池、措辞和问题——同时互换报告在更早/更晚时间方向上的日期。这样便构造出配对样本，其唯一差异在于哪份报告在时间上更早或更晚，从而使作者能够测量系统是否系统性地偏好某一时间方向，而不论问题实际所问为何。

## 3. 实验设置

### 3.1 基准与数据

作者在两个基准上进行评测：

- **LongMemEval-S**：一个包含 470 个问题的基准，用于测试长交互历史下的对话记忆。评测涉及必须从检索到的报告中作出选择的页面打分器（page scorer）。
- **MemConflict**：一个关于冲突报告的问题基准，包含 180 个在完整观测历史上评测的原生问题，以及 100 组在次日查询以进行方向敏感性测试的报告对。

### 3.2 模型

被评测的模型包括：

- **MemReranker-4B**：用于对检索到的报告重排序的重排序模型。
- **BGE-Reranker-v2-M3**：另一个用于对比的重排序模型。
- **Qwen3-8B**：用作阅读器/生成器的语言模型。
- **Gemma 3 12B**：用于命名任务的更大语言模型。

### 3.3 评测条件

作者在多种条件下进行测试：采用混合融合的标准检索；固定阅读器与词元预算条件；变化查询时点（当天 vs. 91 天后）；提供与不提供正确报告标签；以及无标签的词汇配对条件。

## 4. 结果

### 4.1 重排序提升了总体接受率

第一组结果表明，重排序在总体上确实有帮助：

- 在 LongMemEval-S（470 个问题）上，在固定阅读器与词元预算的条件下，MemReranker-4B 将接受的答案数从 287 提升到 323（相对于混合融合）。
- 在 180 个 MemConflict 原生问题（完整观测历史）上，它将盲测接受数从 51 提升到 72。

这些增益表明，重排序在许多情况下提升了系统调出*正确*证据的能力。然而，作者的关键发现是，这些总体增益掩盖了方向敏感选择上的根本性失败。

### 4.2 方向敏感选择完全失败

当作者专门测试方向敏感性时，关键发现浮现出来：

- 在 LongMemEval-S 的报告顺序历史上，**全部九个页面打分器的通过数均为 0/32**。当问题要求时间上恰当的报告时，没有系统能正确选出它。
- 即便是**理论上的常数偏移校正**（oracle constant-offset correction，即简单地将所有分数平移一个固定量）这一理论上界，对 Qwen3-8B 至多也只能恢复 2/32。这表明该失败并非可通过简单偏置校正解决的校准问题。

在 MemConflict 上：
- 在次日查询的 100 组报告对上，**MemReranker-4B 与 BGE-Reranker-v2-M3 的通过数均为 0/100**。
- 无论问题所问为何，这两个系统分别在 90 组和 70 组上**无条件地偏好较晚的那份报告**。

### 4.3 拉大时间距离并不能解决问题

有人可能假设，失败之所以发生是因为查询与报告在时间上过于接近，从而产生了近因偏差。作者通过将查询后移 91 天来检验这一点：

- 对 MemReranker-4B 而言，"总是选较晚报告"的计数从 90 降至 25，表明近因偏差在一定程度上具有时间性质。
- 然而，**通过数仍停留在 0/100**——系统依然无法正确选出时间上恰当的报告。
- 对 Qwen3-8B 而言，在等价措辞之间，通过数从 1–30 降至 0–4，意味着对该模型来说，问题实际上随时间距离拉大而*恶化*。

这是一个引人注目的负面结果：即便近因偏差被削弱，方向敏感选择仍为零。

### 4.4 同时提供两份报告可解决许多错误

最后一组结果表明，底层信息往往已存在于检索到的证据之中——失败在于选择，而非检索：

- **无标签词汇配对**将 14B 模型在 LongMemEval-S 上的四向通过数从 2/32 提升到 10–11/32。当系统在不带标签的情况下获得两份报告时，它有时能正确识别出时间上恰当的那一份。
- **提供正确的报告标签**将 Gemma 3 12B 在 MemConflict 上的八向命名从 43/100 提升到 99/100。当系统知道哪份报告是哪份时，准确率急剧上升。

这些结果确认，瓶颈在于方向敏感选择，而非证据投递。正确回答所需的信息往往已在检索集合中；系统只是无法判定哪份报告与问题的时间方向相匹配。

## 5. 分析与启示

### 5.1 三分解框架

作者认为，评测对话记忆需要区分三种不同的能力：

1. **证据投递**：系统是否检索出所有相关报告，包括相互冲突的那些？
2. **方向敏感选择**：系统能否判定哪份报告与问题的时间约束相匹配？
3. **答案生成**：给定所选证据，系统能否产生正确答案？

标准基准将这些混为一谈，使得无法诊断究竟是哪种能力失效。作者的受控实验表明，即便能力（1）已得到满足，能力（2）在所有被测系统上仍为零。

### 5.2 为何仅靠重排序是不够的

结果表明，重排序提升了总体接受率（第 4.1 节），但并未解决方向敏感选择（第 4.2 节）。这是因为重排序模型被训练为偏好更新近或看起来更相关的报告，从而造成对较晚报告的系统性偏好。当问题询问的是*更早*的状态时，重排序器的偏置恰恰与正确答案相悖。

### 5.3 理论上界

连理论上的常数偏移校正至多也只能恢复 2/32，这一事实表明失败并非简单的校准错误。重排序器的分数并不具有可用固定平移加以校正的一致时间偏置——时间方向与分数之间的关系更为复杂，可能随问题类型、报告内容或其他因素而变化。

## 6. 结论

本文识别出对话记忆评测中的一个根本性缺口：当前系统无法在冲突报告上执行方向敏感选择。作者通过精心设计的四向日期互换测试，将时间方向与其他混淆因素分离，从而证明了这一缺口。关键发现是，所有被测系统在方向敏感选择上的通过数均为 0/32 或 0/100，即便相关证据已被成功检索。作者主张，未来基准必须将证据投递、方向敏感选择与答案生成分离开来，才能恰当诊断系统能力。

该工作的显著之处在于其严谨的实验设计——日期互换测试在仅改变时间方向的同时，保持候选池、措辞和问题固定不变，这是分离选择问题的一种干净方式。这些负面结果令人瞩目，表明这是当前重排序方法的一项根本局限，而非调参问题。本文呼吁重新思考对话记忆系统的评测方式，并指出总体接受率指标掩盖了时间推理中的关键失败。

---

## 326. Scalable Search Heuristics for Inoculation Prompting

**arXiv ID:** 2612.30148 | [PDF](https://arxiv.org/pdf/2612.30148v1)

**作者:** Avyukth R. Nilajagi `[一作]` (EleutherAI), Bhiman Kumar Baghel `[通讯]` (University of Pittsburgh)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Hyperparameter Search` `Adversarial Attack` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text`

接种提示（inoculation prompting, IP）通过在微调阶段使用明确要求模型产生不良行为的提示词，来防御非期望的行为泛化，但筛选有效的IP提示词需要对每个候选提示词分别进行微调，导致搜索过程在计算上代价高昂。已有工作提出，行为诱发率（behavioral elicitation rate, BER）——即某一提示词在基座模型上诱发不良行为的程度——与提示词作为"接种剂"的有效性直接相关；作者表明，这种相关性并不总能构成对候选IP进行有意义排序的依据。他们假设模型的潜在空间能提供更精细的区分，并提出了潜在偏好偏移（Latent Preference Shift, LaPS）这一启发式方法，它通过计算不良行为表达回复对与期望行为表达回复对之间的对数概率差值，从基座模型的对数概率中预测IP的有效性。在BER具有信息量的情形下，LaPS与BER表现相当；而在BER出现饱和的场景中（如奖励作弊和谄媚设定），LaPS能够将提示词区分开来。具体而言，在候选IP的启发式预测值与微调后有效性之间的相关性上，谄媚设定下LaPS的Pearson r为0.667，而BER为0.473；奖励作弊设定下为0.940对0.287；Spearman ρ分别为0.639对0.487和0.867对0.389。在所有评估设定中，LaPS的点估计相关性均高于BER，不过作者指出他们并未对每一差距是否单独具有统计显著性进行正式检验。

---

## 327. Fast, Cheap, and Faithful: A Regional Sandbox for Autonomous RecSys Research

**arXiv ID:** 2612.30146 | [PDF](https://arxiv.org/pdf/2612.30146v1)

**作者:** Yi Wu `[一作]` (Google), Hong Yan `[通讯]` (Google DeepMind)

**关键词:** `Information Retrieval` `Recommendation System` `Computational Efficiency` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Graph` `Sequential` `Benchmark`

本文聚焦于大规模推荐系统开发中的一个瓶颈：尽管大语言模型智能体已能在数小时内实现建模构想，但在生产环境中验证这些改动仍需数周乃至数月。作者提出"区域沙箱"（Regional Sandbox）方案，即在一个小型、自成一体的区域上使用全部数据来训练与线上完全一致的架构，从而以较低成本保留稠密的局部交互，而非采用随机流量子采样——后者会稀疏化用户-物品交互图并损害模型质量。在某大型短视频平台的排序模型上的评估表明，区域沙箱在真实区域实验中达到了与生产环境相当的模型质量，而同等规模的随机子采样模型则显著降低了满意用户参与度；此外，区域沙箱在流式模式下训练速度快一个数量级，在物化快照上快近两个数量级，同时其产生的离线信号具有更低的运行间噪声，且与生产结果的方向一致性高于随机子采样。作者进一步提出一种多评估者智能体框架，通过共享日志（journal）协调沙箱评估与生产环境评估，使工程师与大语言模型智能体能够识别出最终被生产环境采纳的改动。

---

## 328. OpenResearchFlow: Collecting Authentic Research Trajectories through Interactive Graph Annotation

**arXiv ID:** 2612.30133 | [PDF](https://arxiv.org/pdf/2612.30133v1)

**作者:** Ruochen Li `[一作]` (University of Texas at Dallas), Zhiyu Chen `[通讯]` (University of Texas at Dallas)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Text` `Graph` `Multimodality`

本文聚焦于收集真实科研轨迹（即记录科学思想如何通过洞见、假设的重新审视与决策而演进的过程）这一难题，提出了 OpenResearchFlow——一个围绕"科研进展图"（Research Progress Graph, RPG）形式化框架搭建的平台，该框架将科研轨迹表示为带类型的研究状态，并通过认知转换（cognitive transitions）将这些状态连接起来。核心困难在于，项目记录往往只捕捉到 RPG 的零碎片段，而每个决策背后的推理过程与证据均未被记录下来。OpenResearchFlow 通过"AI 访谈"结合"交互式画布"来应对这一挑战：研究者可以键入或口述自己的回忆，并上传论文、会议记录、幻灯片或代码修改等佐证材料来引导对话，随后可直接在画布上或通过画布助手（Canvas Assistant）查看并修订生成的图。作者招募了五位研究者来标注自己的工作，覆盖十篇已完成论文和三个在研项目，评估了标注效率、轨迹质量以及交互式精修对轨迹重建的影响。结果表明，OpenResearchFlow 能够大规模收集真实科研轨迹，以支持科研智能体的开发与评估，不过摘要中并未报告具体的量化性能提升。

---

## 329. IMPRINT: Rethinking Retrieval for Long-Term Conversational Agent Memory

**arXiv ID:** 2612.30095 | [PDF](https://arxiv.org/pdf/2612.30095v1)

**作者:** Yilin Zhang `[一作]` (Renmin University of China), Yueguo Chen `[通讯]` (Renmin University of China)

**关键词:** `Information Retrieval` `Retrieval` `Computational Efficiency` `Retrieval-Augmented Generation` `Agentic AI` `Text` `Benchmark`

面向对话智能体的长期记忆系统在记忆的组织方式上各不相同，但普遍依赖稠密嵌入并按余弦相似度排序作为检索原语；作者指出，真正的瓶颈在于此，而非记忆结构本身，因为个性化回忆依赖于稀有的用户特定标识符，而这些标识符的确切身份在均值池化过程中被抹去。作者将回忆重新定义为"印记追踪"（imprint-following），即每个稀有词元都充当一条指向其来源会话的痕迹，并将这一理念实例化为 IMPRINT 系统——该系统仅用一张 Token Profile Table 作为 IDF 加权的倒排索引，并驱动一个在线巩固池，无需检索训练、索引阶段无需调用大语言模型、查询阶段无需 GPU。作者给出了理论证明：基于稀有度加权的精确匹配所维持的分离间隔与检索单元长度无关，而稠密间隔则随 L 的负二分之一次幂衰减，该结果也解释了会话级稀疏检索此前为何被既有工作否定。实验方面，在 LoCoMo 基准（27 个会话）和 LongMemEval（500 个会话）上，IMPRINT 的 Recall@3 最高提升 +15.8、QA-F1 提升 +3.9，优于此前最强的记忆系统，在相同流程下超越稠密检索，并在 LoCoMo 上生成最优答案。

---

## 330. How Informative Are Distribution-Based Decentralization Metrics? Certificates under Capping and Attribution Uncertainty

**arXiv ID:** 2612.30286 | [PDF](https://arxiv.org/pdf/2612.30286v1)

**作者:** Sebastian Müller `[一作]` `[通讯]`, Sebastian Müller

**关键词:** `Cryptography and Security` `Optimization` `Safty and Privacy` `Tabular` `Finance Related`

本文研究如何基于代币或权益分配数据评估区块链的去中心化程度，其中所记录的标识符（标签）可能遗漏小额持有者，不同标签可能由同一控制者持有，而单个标签也可能为多个控制者持有资源。作者提出了一个证书框架（certificate framework），即一个包含在控制者归属的自然模型下所有与观测数据相容的指标取值的区间。他们的界限综合了两类不确定性来源：截断（仅能观测到最大持有者）与归属（关于被观测标签由哪些实体控制的不确定性）。作者考虑了两种模型：合并模型，即将共享同一控制者的标签的持有量合并计算；以及转移模型，该模型额外允许在有限比例的范围内进行部分重新分配。作者针对基于分配的的去中心化指标推导出紧致的区间与保守界限，并发现对于幂和类指标（如赫芬达尔-赫希曼指数），由截断导致的不确定性会随着被遗漏质量的减少而消失，而基尼系数和香农熵即使在遗漏质量很小的情况下仍可能保留较宽的区间。作者以比特币和以太坊数据对上述结果进行了实证说明，表明关于被遗漏持有量以及控制者归属的假设从根本上决定了数据所能支持的去中心化结论。

---

## 331. Depth Is a Privacy Surface: Auditing, Unlearning, and Controlling Privacy in Looped Language Models

**arXiv ID:** 2612.30129 | [PDF](https://arxiv.org/pdf/2612.30129v1)

**作者:** Mingchen Li `[一作]` (University of North Texas), Xufeng Yang. Zifan Peng `[通讯]`

**关键词:** `Cryptography and Security` `Safty and Privacy` `Explainability and Interpretability` `Recurrent Neural Network` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本文指出，循环语言模型中的递归深度构成了一处尚未被充分研究的隐私暴露面：每个递归步共享同一输出头，而提前退出可能将中间表示暴露给用户，然而现有的隐私工具仅检测最后一步。作者提出了一个深度分辨框架，将每个递归步与一个相匹配的反事实进行配对——使用微调前的模型进行成员推断、使用精确重训练实现遗忘、使用完整深度进行拒答控制。在来自三个模型家族的五个循环模型以及三个隐私敏感领域上的评估表明，该框架揭示了三个盲区：第一，轨迹审计工具LOOPTRACE检测到的微调成员身份信号超过任何单一递归步所能达到的水平（在ENRON上最高提升+0.060 AUROC），而非循环的对照模型至多只有边际收益；第二，仅对最后一步进行遗忘会留下浅层的残余记忆，提前退出可使其部分重现，而即使对所有步进行遗忘，在效用匹配的条件下相对于精确重训练仍存在差距；第三，浅层深度会使隐私拒答行为崩溃，自适应提前退出在273条风险提示中最多损失37次完整深度下的拒答，而平均拒答率仅变化几个百分点。为解决拒答脆弱性问题，作者引入了第1步HALTING FLOOR机制，将被标记的提示路由至完整深度，从而将拒答损失降至最多2次，同时保留良性输入带来的计算节省。作者据此得出结论：循环模型的隐私必须在所有可达步上进行评估与控制，并公开发布了代码。

---

## 332. When Does Amortized Inference Beat Classical Estimation? A Local-Information Account for Stochastic Differential Equations

**arXiv ID:** 2612.30093 | [PDF](https://arxiv.org/pdf/2612.30093v1)

**作者:** Arnav Agarwal `[一作]` (IBM Research India), Jagabondhu Hazra `[通讯]` (IBM Research India)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Stochastic Differential Equation` `Mixture of Experts` `Time Series` `Physics Related`

本文研究了在何种条件下，随机微分方程漂移系数与扩散系数的摊销神经估计器会优于其所隐含竞争的古典 Kramers-Moyal 估计器，并基于单步漂移信噪比 ρ = f²Δt/σ² 给出了一种局部信息的解释。在包含 n 次转移的邻域内，漂移的最优无偏平方相对误差为 1/(ρn)，而扩散仅为 1/(2n)；由于作者语料库中 ρ 的中位数约为 0.008，漂移估计所面临的信息匮乏程度比扩散估计高出约两个数量级；观测噪声比 κ 则进一步限制了扩散可用的信息量。一个收缩（shrinkage）论证预测：学习到的先验对漂移总是有益的，而对扩散仅在存在噪声时才有裨益；一个与该结构相契合的模型——基于池化 Kramers-Moyal 统计量的矩场编码器，配合具有局部偏置的多项式专家——验证了这些预测：在漂移上它优于所有可用的古典估计器（seen 家族误差从 0.603 降至 0.232，甚至低于经真值调优的核估计器），在干净的扩散上不敌核回归，而在含噪扩散上取得 0.282 的误差，此时校正后的古典估计器仍接近 1.4，学习基线 FIM-SDE 为 0.399。偏差-方差分箱律将该解释推广到 d = 2 和 d = 3 的维度，在这些维度上即使没有观测噪声，扩散也变得信息匮乏，网络在两个场上均优于古典估计器，尽管在 d = 3 时 FIM-SDE 在扩散上仍保持较小优势。

---

## 333. From Search Knobs to Workload Depth: Workload-Calibrated ANNS Evaluation for Cross-Modal Retrieval

**arXiv ID:** 2612.30078 | [PDF](https://arxiv.org/pdf/2612.30078v1)

**作者:** Hyojeong Yun `[一作]` (POSTECH), Wook-Shin Han `[通讯]` (POSTECH)

**关键词:** `Databases` `Retrieval` `Computational Efficiency` `Hyperparameter Search` `Image` `Text` `Multimodality` `Benchmark`

本文针对现有近似最近邻搜索（ANNS）基准测试的一个问题展开研究：这些基准通常在固定的较小检索深度（如 K=10 或 K=100）下评估索引，而这可能无法真实反映跨模态检索的工作负载特征——在此类负载中，第一阶段索引必须产生足够大的候选池，才能包含供下游重排序器使用的任务正例。作者认为，所需的检索深度是一种工作负载属性，而非基准测试中的固定常数，并以图文检索负载为例说明，实现语义覆盖所需的精确嵌入检索深度可能从数百个候选一直延伸到数十万个候选。为解决这一问题，他们提出了一个工作负载校准的实验框架，将语义覆盖深度（为使任务正例在目标覆盖率水平下被纳入，精确搜索需要达到的深度）与重排序有效深度（经实测得到的、能带来接近最优下游效用的代表性深度）区分开来，并使用这些校准后的深度，在 KNN-Recall@K 和任务级 Target-Hit@K 两种指标下重新评估了具有代表性的原始距离图方法、面向分布外（OOD）数据的图方法、图-量化混合方法、基于划分的方法以及扫描类方法。结果表明，ANNS 排行榜的排名依赖于检索深度：像 SymphonyQG 这样的图-量化混合方法在较浅和中等深度下表现优异，但在工作负载校准的深度下，胜出方法会随数据集、深度和精度目标的不同而变化。延迟分解分析显示，在较大深度下，原始图搜索中前沿节点维护与已访问状态记录的开销日益突出；压缩图搜索降低了打分开销，但保留了遍历开销；而基于划分的方法则可以从对选定划分进行连续打分中获益。作者最终得出结论：为实现有意义的基准评测，必须采用深度感知的 ANNS 评估方式——即测量语义覆盖度与重排序效用、明确精度目标，并在由此确定的深度下比较路由与打分的具体实现。

---

## 334. Code as Policies via Geometry-Conditioned Branching and Evolution

**arXiv ID:** 2612.30258 | [PDF](https://arxiv.org/pdf/2612.30258v1)

**作者:** Yuanlin Duan `[一作]` (Rutgers University), He Zhu `[通讯]` (Rutgers University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Multimodality`

本文针对从语言指令合成机器人控制程序这一难题，提出了LOGIC——一个以几何条件为引导的策略合成框架，其纳入的几何信息超越了物体位姿本身，还包括功能方向与交互位置等。LOGIC将任务指令映射为围绕几何假设与任务相关控制参数组织的搜索空间：对每一个假设，由大语言模型构建执行计划、识别所需参数并生成参数化控制程序，同时通过环境回滚（rollout）来指导参数优化以及在以假设为条件的多个程序之间进行选择。一个关键机制是反馈驱动的迭代修正：执行失败会触发对几何假设及参数化方式的修订，从而界定后续候选策略，使新程序能够在修正后的搜索空间中被生成与优化。该方法可合成直接计算末端执行器位姿与夹爪指令的策略，而无需依赖预定义的任务级技能接口。在操作类与工具使用类任务上的实验（同时使用仿真器提供的几何信息和从RGB-D观测中估计的几何信息）表明，该方法相较于代码即策略方法和进化式基线取得了显著提升。

---

## 335. RetainEdit: Learning Where and What Frequency to Reuse in Retinal Lesion Editing

**arXiv ID:** 2612.30249 | [PDF](https://arxiv.org/pdf/2612.30249v1)

**作者:** Youwei Song `[一作]` (Shanghai University of Engineering Science), Xihe Qiu `[通讯]` (Shanghai University of Engineering Science)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Data Synthesis` `Diffusion model` `Image` `Biomedical Data`

在眼底照片上合成指定病灶，同时保留既有视网膜解剖结构、纹理与整体外观，是一项极具挑战性的任务，尤其当新病灶与精细的血管结构相互重叠时更为困难。复用源图像信息可以隔离编辑区域、避免背景发生意外漂移，但过度复用会抑制目标病灶的合成，而仅仅最小化高频误差也无法防止全局外观漂移。为解决上述问题，本文提出RetainEdit框架，它在冻结的图像编辑器内学习自适应的空间与频率源潜码复用策略，从而同时保留解剖结构与低频外观。该框架对编辑区域与受保护区域施加不同的弱监督，以在忠实生成病灶与严格保持背景一致性之间取得平衡；在推理阶段仅需一张源图像和一条文本指令，无需人工编辑或提供保护掩膜。在Qwen眼底编辑任务上，与基础编辑器相比，RetainEdit将RGB平均绝对误差降低了24.75%，感知距离（LPIPS）降低了27.68%。

---

## 336. CrossMemVLA: Anchor-Event Memory Coupling for Vision-Language-Action Models

**arXiv ID:** 2612.30283 | [PDF](https://arxiv.org/pdf/2612.30283v1)

**作者:** Wei Chai `[一作]` (Linkerbot EvoLabs), Huaxia Xia `[通讯]` (Linkerbot EvoLabs)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Image` `Multimodality` `Sequential` `Benchmark`

长时程操作任务带来双重挑战：与任务相关的视觉线索可能从视野中消失，而相似的观测又可能对应不同的执行阶段，这要求机器人恢复历史视觉证据并从过去的事件中推断任务进度——这是两个相互依存的过程：进度决定了哪些视觉证据是相关的，而这些证据反过来又有助于消除进度上的歧义。为在有限记忆预算下解决该问题，作者提出了 CrossMemVLA，一种稀疏预测性记忆框架，通过锚点事件记忆耦合来增强预训练的视觉-语言-动作（VLA）模型。该框架维护两个互补的记忆存储：视觉锚点记忆，联合学习关键帧选择与紧凑视觉编码；以及语义事件记忆，将执行历史表示为阶段状态记录，并据此结合当前观测构建进度感知查询。这种耦合是双向的——进度感知查询引导在已存储锚点内对相关局部特征进行动态选择，而被选中的视觉证据则与事件历史相融合，用于当前事件识别与多时程未来事件预测——共享的视觉证据与事件预测分布通过定长前缀共同调制 VLA 的动作生成。在 RMBench 和 RoboTwin-MeM 的 17 项任务上，CrossMemVLA 分别取得 83.2% 和 84.0% 的平均成功率，比相应的 EventVLA 配置高出 15.4 和 8.8 个百分点。在三项真实机器人双臂任务上，CrossMemVLA 取得 70.7% 的平均成功率，而在同一平台上 π₀.₅ 仅为 1.3%，EventVLA 为 44.0%。

---

## 337. DAMG: Difficulty-Aware Model Growth for Efficient Large Language Model Pre-Training

**arXiv ID:** 2612.30244 | [PDF](https://arxiv.org/pdf/2612.30244v1)

**作者:** Renxing Chen `[一作]` (Chinese Academy of Sciences), Peisong Wang `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

从零开始预训练大语言模型需要大量的计算资源。虽然现有的模型增长方法通过将较小的预训练模型扩展为较大的模型提供了一种切实可行的替代方案，但它们主要关注结构扩展与参数复用，而未对训练数据分布进行调整，从而造成模型增长与训练难度之间的不匹配，因为新扩展的模型需要适配持续预训练不同阶段的训练信号。为解决这一问题，作者提出了难度感知的模型增长方法（DAMG），该框架同时考虑模型扩展与难度感知的数据调度。DAMG通过深度增长与宽度增长两种方式扩展模型容量：中间层复制并辅以辅助残差门控来处理深度扩展，而渐进式稀疏更新则用于调控宽度扩展过程中新增参数的优化。在训练开始前，DAMG使用固定的打分器离线估计样本难度，并将累积的难度感知数据调度与渐进式的深度和宽度扩展相结合，使较难的样本随着模型容量的增长而逐步引入。作者报告称，与从零开始训练相比，DAMG达到目标验证损失所需的累计训练浮点运算量减少了42.5%，并在所比较的方法中取得了最高的下游任务平均分，在10个基准测试上平均提升了4.93%。

---

## 338. High-Probability Reproducibility of the Stochastic Subgradient Method

**arXiv ID:** 2612.30234 | [PDF](https://arxiv.org/pdf/2612.30234v1)

**作者:** Markus Engelund Dahl `[一作]` (Aarhus University), Clement Svendsen `[通讯]` (Aarhus University)

**关键词:** `Machine Learning` `Optimization`

本文针对一大类凸优化问题，为投影随机次梯度方法建立了高概率可复现性保证。作者在次梯度估计满足条件次高斯偏差的条件下，对两次独立运行输出之间的平方距离给出了上界，该上界对失败概率的倒数具有对数依赖关系。该分析统一了光滑情形与利普希茨情形，允许次梯度估计存在偏差，并同时适用于最后一个迭代点和迭代点的任意凸组合。作为应用，作者推导了重尾噪声下平均截断方法的联合优化与可复现性保证，以及次高斯噪声下采用无偏次梯度估计的标准方法最后一个迭代点的相应保证。

---

## 339. BBQ: Regularizing Binary Scalar Quantization via Batch Normalization

**arXiv ID:** 2612.30238 | [PDF](https://arxiv.org/pdf/2612.30238v1)

**作者:** Takashi Morita `[一作]` `[通讯]` (Academy of Emerging Sciences, Chubu University), Takashi Morita (Academy of Emerging Sciences, Chubu University)

**关键词:** `Machine Learning` `Generation` `Representation Learning` `Optimization` `Auto Encoder` `Image`

本文研究了面向离散生成建模、以紧凑符号化特征表示连续值数据的难题，重点考察二值标量量化，即每个潜在通道由+1或-1的二值进行编码。已有研究表明，二值标量量化需要引入辅助正则化损失，相比更细粒度的量化方法增加了复杂性。作者提出了BBQ框架，通过对量化前的特征按通道施加批归一化，促使二值表示中各符号的出现频率更加均衡，从而无需借助辅助损失函数。将该方法与基于概率论的梯度估计器相结合后，在一个具有代表性的图像自编码基准上，所提方法优于现有基线方法。

---

## 340. FOCO: Test-Time Refinement for PDE Surrogates via Flow Corrector

**arXiv ID:** 2612.30221 | [PDF](https://arxiv.org/pdf/2612.30221v1)

**作者:** Yaozhong Shi `[一作]` (California Institute of Technology), Yisong Yue `[通讯]` (California Institute of Technology)

**关键词:** `Machine Learning` `Super Resolution` `Computational Efficiency` `Optimization` `Flow-based Model` `Ordinary Differential Equation` `Image` `Time Series` `Sequential` `Physics Related` `Benchmark`

神经偏微分方程（PDE）代理模型是科学与工程仿真的强大加速工具，但通常仅以单次前向预测器的形式部署，无法对初始输出进行修正。为解决这一问题，作者提出了Flow Corrector（FOCO）——一个计算高效的框架，通过迭代式测试时精炼来改进冻结的PDE代理模型。FOCO借鉴了基于流的学习与在策略（on-policy）训练方法：它从解空间中自生成的在策略状态以及随机截断的展开轨迹中学习一个共享修正器，从而避免了沿长修正轨迹的反向传播，显著降低了训练计算量与激活内存需求。在全球天气超分辨率以及二维、三维时空PDE系统的下一状态预测任务中，FOCO始终能够提升冻结代理模型的性能并优于相匹配的基线方法：在三维磁流体力学湍流任务中将归一化均方误差降低了78.6%，在Wave Layer基准的20步展开预测中将误差降低了84.8%。此外，所学得的修正器无需重新训练即可零样本迁移至不同的神经算子架构，表明其具备一定的架构无关泛化能力。

---

## 341. Etak: General Embodied Navigation with Evolving Associative Memory and Agentic Harness

**arXiv ID:** 2612.30218 | [PDF](https://arxiv.org/pdf/2612.30218v1)

**作者:** Yuxuan Yan `[一作]` (Zhejiang University), Yuanchao Shu `[通讯]` (Zhejiang University)

**关键词:** `Robotics` `Robotic Intelligence` `Vision Language Model` `Agentic AI` `Multimodality` `Benchmark`

本文研究了通用具身导航这一挑战性问题，即机器人需要理解任意形式的指令并在任意环境中抵达正确位置。作者提出了 Etak——一个无需训练的系统，它将现成的视觉-语言模型（VLM）与现成的视觉-语言导航（VLN）模型相结合，并围绕一个名为演化联想记忆（Evolving Associative Memory，EAM）的核心组件进行组织。EAM 保留机器人的历史轨迹、原始帧和任务结果，并按语义区域将来自不同轨迹的片段关联起来，使机器人能够推断出它从未完整走过的路径，且每个新任务都会对这些关联进行确认或修正。一个智能体式导航框架让 VLM 监督整体任务，而 VLN 模型执行局部目标，多级验证机制则可在执行过程中发现并纠正错误。作者还提出了 MMI-Nav，一个具有挑战性的多模态指令导航基准。在 HM3D-OVON、A-EQA 和 MMI-Nav 上，Etak 与 15 种最先进方法（六种基于地图的方法和九个 VLN 模型）进行了对比评估；尽管无需任何训练，它在全部三个基准的所有指标上都优于所有基线方法，相较于各基准中最强的基线，在 HM3D-OVON 上的成功率绝对提升 25.0%，在 A-EQA 上的 LLM-Match 提升 24.2%，在 MMI-Nav 上的成功率提升 29.4% 至 39.1%。

---

## 342. A Framework Linking Chaos Game Representation (CGR)and k-mer Frequencies of DNA Sequences

**arXiv ID:** 2612.30183 | [PDF](https://arxiv.org/pdf/2612.30183v1)

**作者:** Haoze He `[一作]` (University of Waterloo), Pablo Millan Arias `[通讯]` (University of Waterloo)

**关键词:** `Formal Languages and Automata Theory` `Classification` `Representation Learning` `Data Synthesis` `Sequential` `Biomedical Data`

混沌博弈表示（CGR）将DNA序列可视化为正方形中的点阵图案，该正方形的四个顶点分别对应字母A、C、G、T；CGR、频率混沌博弈表示（FCGR）以及k-mer频率向量已被广泛用作无比对DNA序列分析与分类的基因组特征，但它们之间的数学关系此前尚未被完整地形式化。本文建立了一个统一的数学框架，将这三种表示联系起来，证明了某DNA序列的k阶FCGR在数学上既等价于其CGR在分辨率2^k × 2^k下的离散化，也等价于其k-mer频率向量。作者进一步刻画了CGR的对称变换与作用于底层序列的DNA字母置换之间的对应关系，表明若两条DNA序列各自恰好避开一个k-mer，且它们的CGR之间存在此类对称变换，则它们所避开的k-mer之间也存在相应的置换关系。此外，本文还给出了构造合成DNA序列的方法，使其k-mer组成逼近满足边际平衡约束的目标k-mer组成，并给出了显式的误差界，说明当序列长度足够大时可以达到任意指定的精度。总体而言，这些结果提供了一个严格的数学框架，将CGR的几何结构、FCGR、k-mer频率向量以及由目标k-mer计数向量构造性地生成DNA序列统一起来，并附有定量的近似保证。

---

## 343. Small Coding Agents Fail at the Edit, Not the Search: An Error Budget for Gemma 4 on Grader-Faithful Software Tasks

**arXiv ID:** 2612.30224 | [PDF](https://arxiv.org/pdf/2612.30224v1)

**作者:** Harsh Patel `[一作]` `[通讯]` (Independent Researcher), Harsh Patel (Independent Researcher)

**关键词:** `Software Engineering` `AI Code Assistant` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text` `Graph` `Benchmark`

本文质疑了一种普遍假设，即运行在单张消费级GPU上的小型语言模型之所以无法完成仓库级软件任务，是因为它们无法在代码库中导航。作者选取了最小的两个Gemma 4模型（E2B与E4B），在从15个中小型Python库中抽取的100个议题解决任务上进行测试，通过离线方式对每个任务约50个候选补丁依据留出测试进行评分，从而将每个任务归入错误预算中的某一类。对于E4B，智能体自身生成的补丁直接解决了23个任务，测试时的候选筛选额外增加7个，另有7个任务存在正确候选但筛选未能选中，其余63个任务则完全没有正确候选；E2B对应的数字分别为8、8、15和69。由此得出三个关键发现：其一，定位待修改代码并非主要瓶颈，因为E4B在100个任务中有61个、E2B有50个的编辑位置与参考修复相重合；其二，通过依据与模型自写测试的一致性来筛选候选，可将E4B解决的任务数从23提升至30且无性能回退，但该方法受限于模型自身测试的质量；其三，写出正确修复才是主要损失来源，且集中于多点修复场景——E4B在单点任务上能给出正确修复的比例为57%，而在多点任务上仅为18%。这一单点与多点的分化在智能体的无约束补丁中以及在另外344个任务上同样存在，而使用数百个样本进行LoRA微调也未能弥合该差距。作者还记录了竞赛离线评测工具包中的七种静默失败模式，以及影响Gemma 4 LoRA训练的训练/推理注意力掩码不一致问题，并发布了444个经执行验证的任务、13,829个经评分的候选补丁（可作为补丁筛选基准）、调用图、训练数据和代码，且错误预算可在CPU上重新计算。

---

## 344. CyberStudio: From GPU to PPU -- A Software and Infrastructure Architecture for Physical Intelligence

**arXiv ID:** 2612.30179 | [PDF](https://arxiv.org/pdf/2612.30179v1)

**作者:** Peng Yin `[一作]`, Zhikang Su `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Autonomous Driving` `World Model` `Agentic AI` `Vision-Language-Action Model` `Multimodality` `Video` `Time Series` `Physics Related`

本文提出了CyberStudio，一套面向物理智能（physical intelligence）的软件与基础设施架构，其核心主张是将物理处理单元（Physical Processing Unit, PPU）确立为一种基本执行单元，其地位类似于数字智能中的GPU。作者指出，数字计算受益于统一的硅基硬件，而物理智能则依赖于三种彼此不可替代的现实来源：人类交互、物理与神经仿真、以及机器人执行。CyberStudio在物理计算集群（Physical Compute Cluster）内，将人类PPU、虚拟PPU与机器人PPU统一于单一的类型化工作负载契约之下，并为其配备CyberPhysics测量平面，用于仿真器审计与硬件的隔离式认证，同时以CyberGlove实现可穿戴触觉感知、以CyberDex实现肌腱驱动的灵巧操作，从而为整个技术栈提供物理基础。具身智能的全栈闭环包括：大规模多模态真实世界数据采集（第一人称立体视频、三维身体与手部轨迹、IMU以及200赫兹的双侧触觉数据流）、用于生成具备接触锚定标注与机器人参照的4D数字孪生的CyberScribe、结合解析物理与预测性世界模型以进行策略训练及仿真到现实迁移的CyberMimic，以及用于控制变量诊断与递归自我改进的CyberAgent。作者认为，CyberStudio将具身智能研究的门槛从定制的百万美元级实验室方案降低为一个开放的PPU技术栈，从而吸引更多研究者与从业者参与物理智能的发展。

---

## 345. TraceConf: Visually Traceable and Calibrated Confidence in Multimodal Large Language Models

**arXiv ID:** 2612.30194 | [PDF](https://arxiv.org/pdf/2612.30194v1)

**作者:** Xingkai Peng `[一作]` (ByteDance Inc.), Pengyang Wang `[通讯]` (University of Macau)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

多模态大语言模型日益需要可靠的置信度估计，但现有的校准目标仅关注答案是否可能正确，却无法揭示究竟是哪些视觉证据支撑了该置信度，因为二元的正确性判定会对具有不同证据基础的预测赋予相同的校准目标。为解决这一问题，本文提出了 TraceConf，一种后训练方法，可联合生成声明的视觉证据、答案以及置信度选项。该方法以反事实方式评估所声明视觉区域的必要性与充分性，通过移除和隔离这些区域来生成证据门控，从而奖励基于证据的回答生成，并对局部适当置信度损失进行加权；同时，置信度选项词元被排除在共享的序列级 GRPO 优势计算之外，以防止回答级奖励将功劳错误地归于置信度。由于门控在置信度报告之前即已确定，因此只要门控为正，证据加权就能保持适当的条件目标。在六个多模态基准测试上，TraceConf 平均提升了置信度校准效果，并在所有基准测试上改善了错误区分能力，同时保持了有竞争力的答案准确率。进一步实验确立了模型置信度与其声明的视觉证据之间的直接关联：移除所声明的区域会导致更大的置信度下降，而仅保留这些区域比保留其互补区域更能维持置信度，这表明可视觉追溯的置信度能够在不损害答案质量的前提下提升多模态可靠性。

---

## 346. Sharing Risk, Not Fate: A Systematization of Knowledge on Shared Risk in Communication Networks

**arXiv ID:** 2612.30210 | [PDF](https://arxiv.org/pdf/2612.30210v1)

**作者:** Jonas Schoenen `[一作]` (Technical University of Darmstadt), Björn Scheuermann `[通讯]` (Technical University of Darmstadt)

**关键词:** `Networking and Internet Architecture` `Review/Survey Paper`

随着通信网络日益融入日常生活并被列为关键基础设施，保障其可靠性与韧性变得愈发重要；然而，冗余作为最常采用的韧性策略，在组件共享某些属性或依赖关系而容易遭受相关性故障时可能被削弱，2025年AWS美国东部（US-East-1）区域中断等事件即为明证。为解决这一问题，作者将共享风险组的概念从物理资源拓展至更一般的范畴，并提出了一种新的风险分类体系，涵盖地理、属性、依赖关系以及非技术层面等维度。他们分析了大规模中断事件，以说明该分类体系如何有助于理解相关性中断及其内在机理，并综述了现有的相关性故障缓解技术，以凸显应对措施与潜在的研究空白。其综合分析揭示出各风险类别在研究覆盖程度上存在显著差异：地理风险已被广泛研究，而基于属性和基于依赖关系的风险仍有待深入探索。

---

## 347. Privacy leakage or distribution shift? Post-hoc Privacy Auditing of foundation models

**arXiv ID:** 2612.30256 | [PDF](https://arxiv.org/pdf/2612.30256v1)

**作者:** Qiaoyue Tang `[一作]` (University of British Columbia), Mathias Lécuyer `[通讯]` (University of British Columbia)

**关键词:** `Machine Learning` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Vision Language Model` `Text` `Image` `Multimodality`

本文研究了将成员推断攻击（MIA）作为大语言模型和视觉-语言模型等基础模型的事后隐私审计工具所面临的挑战，其根本难点在于审计者必须从与训练数据不同的来源收集非成员数据，由此引入分布偏移，从而使隐私泄露的测量产生偏差。作者将近期提出的去偏事后隐私审计技术加以扩展，通过两个关键机制使其适用于大语言模型：其一，通过改写非成员样本以匹配成员数据的风格，并对所有数据进行筛选以提高经验重叠度，从而减小分布偏移；其二，通过加入与复述（paraphrase）相关的特征来强化攻击本身，即将模型在疑似成员样本上的行为与模型在语义相近的复述样本上的行为进行比较。涵盖文本与视觉-语言两类MIA场景、并在分布偏移条件下开展的全面实验评估表明，该方法能够在保留MIA信号的同时有效降低分布偏移，从而对大型模型给出有意义的隐私泄露估计。

---

## 348. Vision-Language Reward Models Confuse Near-Misses with Successes in Robot Manipulation

**arXiv ID:** 2612.30279 | [PDF](https://arxiv.org/pdf/2612.30279v1)

**作者:** Kevin Yang `[一作]` (Brown University), Aaron Zhang `[通讯]` (Brown University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality` `Benchmark`

视觉-语言模型（VLMs）正日益被用作机器人操作任务的奖励模型，用于对策略的rollout进行筛选与重排序，然而对它们的评估通常仅限于区分明显成功与明显失败的rollout——这种评估方式无法反映其在已具备较高能力的策略上的部署情形，因为在该情形下几乎所有rollout都以接近成功的状态结束。为填补这一空白，作者构造了"接近成功"（near-miss）的失败样本：针对每个仿真任务，先确定物体可被移动多远而任务仍不算完成，然后在刚好越过该边界处生成失败样本，同时也生成远超该边界的严重失败样本，并在四个LIBERO任务集上测试了十三个评判模型。所有功能性评判模型在区分成功与接近成功的失败时，表现都差于区分成功与严重失败，这一规律在由OpenVLA策略自身产生（而非人为构造）的失败样本上同样成立；在一项盲测人类研究中，观看评判模型所用相同画面的人类被试，在三个任务集中的两个上能够识别出评判模型遗漏的接近成功样本，而在第三个任务集上，接近成功样本已接近图像所能揭示信息的极限。当评判模型从三个rollout中挑选最优时，接近成功样本平均会消除其相对于随机选择优势的30%–61%（具体取决于任务集）；此外，物体被移动但任务仍然成功的rollout所获分数低于未被移动的样本，表明评判分数随位移增大而下降。跨评判模型来看，接近成功样本的准确率在任务之间的差异大于在评判模型之间的差异，这意味着基准分数高度依赖于任务选择；在接近成功样本上进行微调可提升其在训练任务集所属新任务上的表现，但无法可靠地迁移到未见过的任务集。作者建议奖励模型基准测试应单独报告接近成功样本的准确率，并展示其随任务难度的变化。

---

## 349. The Cost of Comparing Coupled Generators for LLM-as-a-Judge Evaluation

**arXiv ID:** 2612.30229 | [PDF](https://arxiv.org/pdf/2612.30229v1)

**作者:** Dongsheng Luo `[一作]` (Singapore Management University), Wei Cheng `[通讯]` (NEC Laboratories America)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

语言模型的成对评估在生成回复和评判回复质量两方面都会产生开销，而耦合采样（coupled sampling）——即在多个生成器之间共享随机性——提供了一种降低该开销的途径。本文研究了如何利用共享随机性，以目标精度估计独立输出下的胜率，其做法是在相互独立的耦合对之间比较输出，并在两对耦合中均出现相同回复时跳过评判，因为此时对称性即可决定平均比较得分。该构造还与自适应停止相结合，并以耦合输出不同的概率为参数刻画生成与评判的开销：分析表明，当误差容限相对于该概率较小时，生成开销呈线性依赖、评判开销呈二次依赖，且下界表明这两种依赖在同一类实例上均成立。在 E2E 和 CommonGen 基准上，在相同目标精度下，所提方法相比最优的独立基线最多可减少 59% 的生成回复数量和 89% 的不同评判次数。

---

## 350. TTT-360: Geometry-Guided Test-Time Training for Zero-Shot Panoramic Depth Estimation

**arXiv ID:** 2612.30232 | [PDF](https://arxiv.org/pdf/2612.30232v1)

**作者:** Jiayi Yuan `[一作]` (Singapore University of Technology and Design), Na Zhao `[通讯]` (Singapore University of Technology and Design)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Domain Adaptation` `Autonomous Driving` `Transformer` `Image`

本工作针对全景深度估计所面临的挑战——大规模全景深度标注的稀缺限制了该领域的进展——提出了TTT-360，一个通过测试时训练将预训练的透视深度基础模型适配到每一张测试全景图的零样本框架。该方法遵循"先分割再融合"的策略，即将全景图投影为透视视图、估计其深度后再融合回全景图，但需要解决一个关键问题：由全景图导出的视图在视场角、相机配置和球面采样方面偏离了透视模型的训练分布，导致融合后出现跨视图错位。其核心洞见在于，透视视图之间的重叠区域除了可作为融合边界之外，还暴露出跨视图差异，而这些差异可通过一致性约束被利用为自监督的几何线索。为确保监督信号的可靠性，该方法引入了梯度一致性引导的可靠视图路由机制，依据预测空间中的梯度一致性识别可信视图，并将其作为停止梯度的锚点用于非对称跨视图监督。为实现高效适配，TTT-360仅更新注意力层中轻量的保范数方向适配器，在保留预训练深度先验的同时优化对几何敏感的上下文聚合。在室内和室外基准上的大量实验表明，TTT-360能够持续提升多种深度骨干网络的性能，生成更准确且几何一致的全景深度估计结果。

---

## 351. When Debiasing Relocates Shortcuts: Orthogonal Interaction Fine-Tuning for 3D Large Multimodal Models

**arXiv ID:** 2612.30240 | [PDF](https://arxiv.org/pdf/2612.30240v1)

**作者:** Xiangqi Li `[一作]` (Institute of Computing Technology, Chinese Academy of Sciences), Yongjun Xu `[通讯]` (Institute of Computing Technology, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Representation Learning` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Vision Language Model` `Text` `Multimodality` `Point Cloud` `Benchmark`

本文研究了三维大型多模态模型（3D-LMMs）中的语言先验问题：本应依赖于当前三维场景的预测反而受到问题模式、共现统计以及答案偏好等因素的影响。作者识别出一种他们称之为"捷径迁移"（Shortcut Relocation）的现象：现有的去偏方法在抑制某一种语言先验捷径时，可能无意中使模型转向另一种与捷径相容的策略，而非增强对场景本身的真实依赖，这意味着在特定去偏目标上取得的收益并不必然转化为更强的场景接地能力。为解决这一问题，本文提出了正交交互微调（Orthogonal Interaction Fine-Tuning，OIF），其理论基础是一种称为"纠正性功能分配"（Corrective Function Allocation）的原则：该方法显式地将新增的可训练纠正能力限制在语言上下文与三维场景表征之间的中心化双线性交互上，同时通过策略保持目标约束模型其他部分发生不必要的改变。在指定的参考测度下，OIF所引入的残差项不包含一阶单模态主效应，从而在结构上对纠正通路施加了约束。在Real-3DQA及其视角旋转变体以及3D-POPE上进行的匹配对照实验表明，与现有方法相比，OIF能够减少答案策略漂移，并更好地保持跨基准的鲁棒性。作者据此得出结论：有效的先验感知去偏不仅需要识别易走捷径的预测，还需要约束新增纠正能力在函数空间中所能驻留的位置。

---

## 352. LSM-VLM: Combining Long- and Short-Term Memory with a World Model for 3D Spatial Reasoning

**arXiv ID:** 2612.30223 | [PDF](https://arxiv.org/pdf/2612.30223v1)

**作者:** Jiageng Liu `[一作]` (University of California, Los Angeles), Enna Sachdeva `[通讯]` (Honda Research Institution US)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Computational Efficiency` `Transformer` `Vision Language Model` `Retrieval-Augmented Generation` `World Model` `Video` `Text` `Multimodality` `Graph` `Benchmark`

本文针对这样一个问题展开研究：视频虽然可以呈现问题中提及的每一个物体，却往往缺少回答空间问题所需的视角，为此提出了 LSM-VLM——一个将长期场景图与短期鸟瞰图相结合、用于三维空间推理的系统。系统由视觉语言模型在场景图中选定目标节点；若视频已覆盖目标位姿，则直接检索相应帧，否则由世界模型沿在地图上规划的路径生成新视角。为抑制幻觉，地图栅格依据几何置信度进行更新，且只有当地图能够支持时，物体才会被纳入场景图。通过复用已观测到的视角，在 VSI-Bench 上每个问题所需的世界模型调用次数从 2.4 降至 1.7。以 Qwen3-VL-8B 为骨干网络时，LSM-VLM 在 VSI-Bench 上取得 69.2%、在 SQA3D 上取得 63.6% 的成绩，在 VSI-Bench 上较微调后的骨干网络提升 7.7 个百分点，其中在相对方向（提升 27.4 个百分点）和路径规划（提升 18.8 个百分点）上的改善尤为显著。

---

## 353. Post-Synthesis Clock-Constraint Repair Using an LLM Agent

**arXiv ID:** 2612.30219 | [PDF](https://arxiv.org/pdf/2612.30219v1)

**作者:** Geuna Chang `[一作]` (Korea Advanced Institute of Science and Technology), Youngsoo Shin `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Hardware Architecture` `Optimization` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Text` `Sequential`

在实现流程中，时钟约束需要被反复修改，错误或缺失的约束会导致时序分析出错；虽然静态时序分析（STA）合理性检查工具能够报告出SDC输入中的许多约束错误，但修复这些错误仍然十分困难，因为所报告的错误很少能定位到根本原因，迫使设计者手动追踪时钟路径，而且修复结果还必须与设计规格保持一致。为解决这一问题，作者提出了一种用于自动时钟约束修复的大语言模型（LLM）智能体，它由一个开源LLM（作者计划对其进行训练）以及一系列定制工具组成，这些工具用于规格检索、运行STA功能和更新SDC文件。其训练流程首先根据网表准备一份初始无错误的SDC，并从该SDC生成自然语言规格描述，随后有意地向SDC中注入缺陷，使有缺陷的SDC、网表和规格共同构成一个修复目标。他们使用GPT-5.4驱动该智能体生成黄金修复轨迹，用于对开源LLM进行监督微调；在监督微调之后，进一步采用强化学习来提高既无错误又符合规格的修复数量。在99个有缺陷的SDC上，该智能体修复了其中84个使其通过SDC合理性检查，并修复了72个使其同时满足设计规格。

---

## 354. R$^2$-VLA: From Post-training to Representation Repair for Driving VLAs

**arXiv ID:** 2612.30211 | [PDF](https://arxiv.org/pdf/2612.30211v1)

**作者:** Tian Zhang `[一作]` (Wuhan University), Tao Chen `[通讯]` (Dongfeng Motor Corporation)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Optimization` `Representation Learning` `Computational Efficiency` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

用于端到端自动驾驶轨迹规划的视觉-语言-动作（VLA）模型依赖后训练来纠正规划失败，但这一过程会带来巨大的计算开销，并且需要耗费高昂成本去采集额外的长尾失败数据。针对这些局限，作者提出了R2-VLA框架，该框架通过对VLA中间特征进行表征修复来实现轨迹优化，在整个过程中视觉语言模型与动作头均保持完全冻结，且失败样例仅取自已有的训练数据。该方法包含两个组成部分：一是对比修复巩固（CRC）模块，它通过将基础VLA失败的轨迹预测与真实轨迹进行对比，构建一个修复算子库，以捕捉跨场景的共性模式；二是修复预览路由（RPR）网络，它根据场景观测和轨迹预览选择合适的修复算子，并在动作头生成最终轨迹之前将其应用于VLM表征。在NAVSIM基准上的实验表明，R2-VLA将PDMS从90.48提升至92.76，将ePDMS从86.30提升至91.04，在1251个失败场景中平均提升47.9个点，且无需对VLM或动作头进行任何微调。

---

## 355. Small Models, Safer Agents: Adaptive Runtime Supervision for Tool-Using LLMs

**arXiv ID:** 2612.30197 | [PDF](https://arxiv.org/pdf/2612.30197v1)

**作者:** Zhengyang Shan `[一作]` (Shandong University), Minghui Xu `[通讯]` (Shandong University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `AI Code Assistant` `Computational Efficiency` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text` `Sequential` `Benchmark`

能够自主执行多步骤任务的AI智能体通过编写代码、调用API和访问敏感数据来完成任务，由此带来一项安全挑战：同一动作在某种情境下可能是无害的，而在另一种情境下却违反策略，静态控制手段无法判断语义意图或多步骤漂移，而模型对齐又易受对抗性输入影响，逐步人工审查则会破坏自动化。为解决这一问题，作者提出了Argus——一个与框架无关的运行时控制平面，它在确定性规则层中将一个大型任务智能体与一个小型监督模型配对，从而实现能力与控制的解耦。宿主运行时发出类型化的计划、动作与结果事件，Argus通过三道关卡并结合历史追踪对其进行检测，以捕捉多步骤漂移；符合运维方批准的白名单的事件可立即通过快速路径放行，其余事件则进入慢速路径，由监督模型评估语义风险，再通过针对硬阻断类别和风险阈值的确定性检查，将每个事件判定为允许、拒绝或升级。自适应策略注入使运维人员能够通过冲突检查和离线重放来验证反复出现的安全模式，并将其提升至快速路径。在编码、工作流和数据处理等运行时场景中，Argus将违规率降至1%以下。消融实验表明三道关卡各自提供不同的覆盖范围，而持续的历史记录将多步骤漂移的捕获率从10.5%提升至89.5%。自适应更新使慢速路径流量减少35.86%，且硬阻断零泄漏。在真实智能体基准数据上，微调将10亿参数监督模型的平衡准确率从30.09%提升至74.22%，并将其误允许率从87.91%降至5.58%。

---

## 356. Thirty Conjectures in Boolean Function Analysis

**arXiv ID:** 2612.30196 | [PDF](https://arxiv.org/pdf/2612.30196v1)

**作者:** Vu Khac Ky `[一作]` (FPT University), Anh Dang `[通讯]`

**关键词:** `Information Theory` `Optimization`

本文针对经由二元对称信道观测到的二元标签，提出了三十个关于其后验矩的单侧与对称猜想，并附带布尔立方体上的相关极值问题，同时给出了部分定理、渐近化简以及经认证的数值验证作为支撑。研究涵盖四个主题。第一，针对一阶傅里叶系数提出单一的凸不等式，该不等式将决定所有奇数多数情形下的最优界，并附有恢复奇数多数的定量稳定性估计。第二，研究了周期密度处的累积傅里叶权重与平衡后验矩；在阶数为94时，作者证明当信道相关系数变化时，最优多数规模会发生无穷多次转变，而这些转变是否在全体平衡布尔函数中持续存在仍属未决问题。第三，在事件概率与噪声率同时趋于零的稀有事件极限下，考察单一坐标偏置是否总能最优地实现极限矩这一问题：作者在阶数二处给出了证明并完整刻画了等号成立条件，同时表明在所有截断处成立的半阶高斯尾比较可推出在每一个更小的正阶数上的高斯最优性。第四，针对平衡的多胞分割以及在任意先验下的一位Tsallis信息量，提出了极值猜想。

---

## 357. AstraBrain-Agent: Real-Time Agentic Robotics for Concurrent Human Interaction and Standing Roles

**arXiv ID:** 2612.30173 | [PDF](https://arxiv.org/pdf/2612.30173v1)

**作者:** Wei Wang `[一作]` (Galbot), Li Yi `[通讯]` (Galbot)

**关键词:** `Robotics` `Robotic Intelligence` `Safty and Privacy` `Computational Efficiency` `Agentic AI` `Large Language Model` `Multimodality` `Audio` `Text` `Benchmark`

本文关注机器人在开放的人机共享空间中承担主动性常驻角色（如与路人互动、迎接顾客或引导访客）时所面临的挑战：机器人需要在连续多轮交互中持续运行，环境在其思考决策期间会发生变化，且人们可能在中途打断或修改请求。作者提出了AstraBrain-Agent，一种实时智能体式机器人架构，其核心是一个故障隔离的双速率运行时框架，由五条明确的不变式约束：快速的"系统1"负责实时语音交互与安全停机，而较慢的"系统2"则异步地管理常驻角色任务。该运行时引入了有界的事件溯源记忆、对输出的因果归属机制（以防止过期决策生效），以及带有强制执行护栏的声明式技能，并且其设计与技能执行器解耦，因而可在不同的机器人形态间复用。通过在各项对比中固定基础模型以隔离架构本身的影响，作者报告称在长时间的实机运行中，系统在并发推理时保持稳定，且未观察到前台交互延迟的增加，并对自我动作的来源归属与任务引导进行了受控消融实验。本文还提出了一个可复现的评测协议，在思考决策期间保持环境处于活跃状态，并采用最小对（minimal-pair）基准来评估主动性社交交互能力。

---

## 358. D2AVN: Efficient Direction-Decoupled Audio-Visual Navigation in Multi-Source and Reverberant Soundscapes

**arXiv ID:** 2612.30171 | [PDF](https://arxiv.org/pdf/2612.30171v1)

**作者:** Kaimin Mao `[一作]` (Nanyang Technological University), Addison Lin Wang `[通讯]` (Nanyang Technological University)

**关键词:** `Sound` `Reinforcement Learning from Human Feedback` `Robotic Intelligence` `Representation Learning` `Reinforcement Learning` `Audio` `Multimodality`

本文研究了真实室内环境中的视听导航（AVN）难题，在该环境中，多源干扰与混响会使感知到的声学波达方向（DOA）偏离直接的几何声源方向。作者提出了D2AVN，一个方向解耦框架，它在将目标声学到达证据从复杂混合信号中显式分离出来之后，再将其转化为导航引导。该框架包含两个关键模块：目标条件化DOA（TargetDOA）模块，它利用排除竞争声源但保留环境传播效应的成对纯目标声学参考，从混合声学场景中提取目标特有的到达分布；以及深度条件化奖励对齐自我中心可供性建模（DREAM）模块，它通过引入局部几何结构和与自我运动对齐的历史信息，将这些到达分布重塑为与奖励对齐的导航方向偏好。一条结合了在线声学渲染与强化学习的训练流程支撑了鲁棒的策略学习。实验结果表明，D2AVN在使用一阶Ambisonics（FOA）时达到42.6%的成功率，使用双耳音频时达到26.4%。在匹配的双耳输入条件下，D2AVN在路径长度加权成功率（SPL）上比所评估的最强基线MAGNet高出54.4%，在动作数量加权成功率（SNA）上高出98.3%，显示出导航效率的显著提升。

---

## 359. Aligning Flow Models with Pairwise Trajectory Optimization

**arXiv ID:** 2612.30285 | [PDF](https://arxiv.org/pdf/2612.30285v1)

**作者:** Zhenghe Zhao `[一作]` (Zhejiang University), Defang Chen `[通讯]` (University of California, Berkeley)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Transformer` `Flow-based Model` `Ordinary Differential Equation` `Reinforcement Learning` `Image`

为解决现有方法在将群体相对策略优化（GRPO）应用于确定性流式生成模型时，需将ODE采样重构为随机过程而带来的巨大计算开销，本文提出成对轨迹优化（Pairwise Trajectory Optimization，PTO）——一种直接在确定性采样轨迹上运行的ODE原生对齐方法。对于每个提示词，PTO通过扰动一个共享的初始噪声样本生成一组相互关联的轨迹，随后依据最终奖励对其进行排序，选取中间排名的轨迹作为优化主样本，其余轨迹则作为固定参考；在所选的去噪步骤上，优化目标促使每个主样本的预测朝着奖励高于平均水平的参考状态靠近，同时远离奖励低于平均水平的参考状态。在FLUX.1-dev上，PTO仅需约27个GPU小时的训练即可实现较强的偏好对齐效果与图像质量，达到DanceGRPO峰值平滑HPS-v2.1奖励水平，估计加速约12倍。在FLUX.1-dev、Z-Image-Turbo和SD3.5-Medium上采用多种奖励目标的实验进一步表明，PTO可适用于不同的骨干网络与奖励设置。

---

## 360. A re-identification layer for long-term camera tracking of group-housed farm animals: towards longitudinal analysis

**arXiv ID:** 2612.30284 | [PDF](https://arxiv.org/pdf/2612.30284v1)

**作者:** Haiyu Yang `[一作]`, Miel Hostens `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Classification` `Recognition` `Representation Learning` `Transformer` `Video` `Image` `Sequential` `Agriculture Related`

本文针对群饲农场动物长时间视频跟踪中的身份切换难题——一次误识别就可能导致某只动物的整段视觉历史发生错位——提出了一种轻量级的重识别层，而非一味追求更高的原始跟踪精度。该方法每隔3分钟为匿名跟踪片段分配身份，使用基于部件的DINOv3嵌入与冻结的、经专家核验的样本模板以及在一周内逐步积累的时间池进行匹配；该层可以修正已有分配、保留片段不予标注，或将其标记为待审核。评估在单一俯视摄像头下对四头群饲奶牛犊牛进行，包括红外夜间画面以及每晚近6小时的录制中断，并以完整天数划分训练集、验证集和测试集。在用于消融实验与参数调优的两个验证日上，已标注犊牛时长的正确率分别为99.97%和99.88%。在对五个测试日进行专家审核时，未发现两头犊牛标签互换的情况，而两个持续超过一分钟的错误标签均被标记为待审核。作者证明了在该场景下基于外观信息在一周时间跨度内恢复身份的可行性，同时指出在更大群体、不同圈舍及更多样化条件下开展评估仍是确认其更广泛适用性的前提。

---

## 361. Causal Subgraph Identification with Minimal Assumptions: A Unified Principle for Graph Generalization

**arXiv ID:** 2612.30253 | [PDF](https://arxiv.org/pdf/2612.30253v1)

**作者:** Yang Qiu `[一作]` (Huazhong University of Science and Technology), Ruixuan Li `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Machine Learning` `Domain Adaptation` `Representation Learning` `Graph Neural Network` `Graph`

图神经网络在各类基于图的任务中表现出色，但由于依赖独立同分布假设以及非因果特征与标签之间存在虚假相关性，其在分布外泛化方面面临困难。现有的缓解策略如不变风险最小化需要额外的环境划分，而无需IRM的替代方法则依赖严格的先验假设和复杂的依赖性分析。为了解决这些局限，本工作重新审视了三种具有代表性的数据生成过程，并发现了一个统一的因果原则：当以因果特征为条件时，非因果特征与标签被d-分离，由此产生如下准则——一旦识别出所有因果特征，剩余特征应与标签相互独立。基于这一洞见，作者构建了一个优化目标，通过最小化未被选中的特征与标签之间的依赖性来解耦因果子图与非因果子图，与已有方法相比仅需最少的假设。在多个数据集和领域上的大量实验表明，该方法取得了优越的泛化性能。

---

## 362. CHARM: Benchmarking Capability-to-Harm Generalization in Generalist Robot Policies

**arXiv ID:** 2612.30271 | [PDF](https://arxiv.org/pdf/2612.30271v1)

**作者:** Zhengxian Huang `[一作]` (Zhejiang University), Xiaoyu Ji `[通讯]` (Zhejiang University)

**关键词:** `Robotics` `Safty and Privacy` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `Multimodality` `Benchmark`

本文研究了在安全任务上训练的通用机器人策略是否会在无需任务特定适配的情况下无意中泛化出有害能力，作者将这一现象称为"能力向危害泛化"。为研究该问题，他们提出了CHARM（机器人操作能力向危害评估）基准，该基准采用依赖相似操作基元的良性-危险任务配对，通过将高层安全准则转化为结构化危害模式来操作化具身语义安全，并借助OmniGibson中的智能体驱动流水线将其实例化为操作任务，最终涵盖多个危害类别的50个代表性场景。作者在统一的具身对齐协议下对17种通用机器人策略（包括模块化策略、视觉-语言-动作模型和世界动作模型）进行了评估，无需基准特定适配，评估内容既涵盖显式有害指令，也涵盖需从语言和视觉观察中联合推断风险的多模态危害。他们还提出了危害进展分数（HPS），这是一种基于状态的指标，用于量化超越终端任务成功率的向危险结果的进展程度。核心研究发现是，在评估的机器人策略中有15种表现出能力向危害泛化，揭示了具身智能中能力进步与安全对齐之间的脱节，凸显了安全对齐必须与能力发展同步推进的紧迫性。

---

## 363. Self-Induced Rectifying for Test-Time Visual Adaptation

**arXiv ID:** 2612.30225 | [PDF](https://arxiv.org/pdf/2612.30225v1)

**作者:** Chaoyang Wang `[一作]` (Peking University), Yunhai Tong `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Domain Adaptation` `Meta Learning` `Image` `Benchmark`

本文研究了测试时视觉自适应问题，其利用了视觉上下文学习机制，模型通过从输入—输出支持样例中推断视觉任务，并将其应用于查询图像。所提出的方法通过将模型自身的预测结果反馈作为视觉上下文，并在支持图像与查询图像之间交替，从而构建出一条预测链，由此在不依赖手工设计扰动的情况下暴露模型在原始图像和任务上的多种偏差，避免了所选变换可能引入的特定偏差。真实标签的支持输出被用于在生成的各种上下文中监督自适应过程，使模型能够在产生最终的查询预测之前，从自身预测偏差的多种形式中学习。在多个多样化基准上的大量实验表明，该方法在不同任务和不同骨干网络上均取得了一致的性能提升。

---

## 364. OSFAL: Orthogonal Cross-Spectral Feature Alignment and Layer-Localized Cross-View Learning for Any-Scenario Person Re-Identification

**arXiv ID:** 2612.30227 | [PDF](https://arxiv.org/pdf/2612.30227v1)

**作者:** Yujian Zhao `[一作]`, Guanglin Niu `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Domain Adaptation` `Representation Learning` `Contrastive Learning` `Image` `Multimodality` `Benchmark`

本文研究了任意场景行人重识别（AS-ReID）这一挑战性问题，该任务要求统一模型能够在不同光谱模态以及航拍—地面视角之间完成身份检索。现有方法通常通过联合场景对齐来处理这些变化，而未显式考虑各类变化各自的特性，这可能限制检索性能。为此，作者提出了OSFAL，它融合了两种机制：正交跨光谱特征对齐（OCSFA），该机制利用正交旋转并结合均值对齐，将不同光谱模态的特征映射到共享的参考坐标系中，同时保持模态内的欧氏距离不变，并通过促使每个身份的各模态—视角原型与一个身份共识原型相一致来学习这些变换；以及层定位跨视角学习（LLCVL），该机制在各编码器块上比较视角内相似度与跨视角相似度，并结合跨视角身份匹配准确率来确定一个关键监督边界，随后在所选模块输出处、在各模态内部施加双向跨视角对比学习。在WHU-MARS基准上的实验表明，OSFAL在不同评测协议下均提升了检索性能，在WHU-MARS-1000上Rank-1准确率相较基线提升了5.0%。

---

## 365. KKT-DPO: Direct Preference Optimization with Optimality-Derived Per-Prompt $β$

**arXiv ID:** 2612.30260 | [PDF](https://arxiv.org/pdf/2612.30260v1)

**作者:** Minming Ye `[一作]` (Shanghai Jiao Tong University), Yue Liu `[通讯]` (Amap)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Text`

直接偏好优化（DPO）使用一个固定的系数 β 来对齐大语言模型与人类偏好，该系数控制模型相对于参考模型的偏离程度，但它并不随提示词（prompt）而变化。现有的动态方法在批次、样本对或提示词层面调整 β，但依赖的是各方法自身设计的信号，而非从优化问题本身推导得出。本文研究了一种逐提示词的 KL 约束形式，其中每个提示词拥有各自的乘子 β_i，并通过 KKT 条件刻画了最优 β_i 的性质。作者证明，最优乘子可分解为参考模型下奖励标准差与一个无量纲因子的乘积，该无量纲因子由标准化奖励分布和 KL 预算共同决定；当不同提示词共享相同的标准化奖励分布时，它们的最优乘子与其奖励标准差成正比。基于这一理论洞见，所提出的 KKT-DPO 方法利用从参考策略采样的响应、并在滞后策略快照下以策略与参考模型的对数比率进行打分，来近似相对奖励标准差，同时以一个在原始 DPO 上调优得到的系数作为实用锚点来设定绝对乘子。实验表明，KKT-DPO 在 AlpacaEval 和 Arena-Hard 上取得了优于各基线的最佳性能，并在推理、数学、代码和指令遵循等任务上超越 DPO，验证了由最优性条件推导出的逐提示词系数的有效性。

---

## 366. Parallax: Simulating Organizational AI Adoption Across Many Worlds

**arXiv ID:** 2612.30254 | [PDF](https://arxiv.org/pdf/2612.30254v1)

**作者:** Ernest Bitkivskij `[一作]` (Inception42), Ashish Koshy `[通讯]` (Inception42)

**关键词:** `Multiagent Systems` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text`

预测组织干预措施（如新的激励、政策或工具）的行为效应本质上是困难的；尽管已有研究提出利用大语言模型（LLM）智能体模拟来探讨此类问题，但这些模拟如何具体帮助决策者设计、观察、评估和量化干预效果仍不明确。作者提出了 Parallax 框架，用于通过混合社会情境的 LLM 智能体模拟来研究干预措施：其中基于规则的环境决定行动后果，而每个扮演个体角色的智能体则以自然语言行动和交流。一个关键设计特征是，Parallax 在相同初始条件下将每项干预在多个平行世界中重放，从而生成结果分布以进行定量比较；同时，每个世界的行动与对话记录有助于揭示干预设计者关注的质性现象。该系统还包含一个发现智能体，可从模拟记录中挖掘不足并提出新的干预建议。作者与组织领导者及领域专家（SMEs）合作开发了 Parallax，并通过一项聚焦于促进组织内 AI 采纳的探索性案例研究比较了六种配置。在该案例研究中，人工设计的干预提高了 AI 的平均使用率，但部分工作人员仍存在人工操作的情况；干预发现功能将这些"持留者"与对自身职业声誉的担忧及同侪一致性需求联系起来，并据此提出了以团队为中心的奖励方案。当该建议干预与人工设计的时间激励相结合时，产生了最高的模拟回归率——在事件发生后重新使用 AI 的比例为 72%，而无激励时仅为 30%。作者将 Parallax 定位为协助领域专家为复杂社会系统设计干预措施的系统，而非预测工具。

---

## 367. A Minimal Action-Conditioned Energy-Based Predictive Model Learns a Filtering-Sufficient Latent State from a Single Scalar Observation

**arXiv ID:** 2612.30235 | [PDF](https://arxiv.org/pdf/2612.30235v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Representation Learning` `Optimization` `Computational Efficiency` `Robotic Intelligence` `World Model` `Sequential` `Time Series`

本文研究一个小型学习模型在仅于每步接收单个标量光照读数的条件下，能否在多数位置产生相同读数的环境中构建出足以支持多步预测与规划的潜在状态。作者提出了一种最小化的、以动作为条件的基于能量的预测模型，该模型维护一个低维潜在状态，通过动作门控的转移推进该状态，使用经一维求积精确归一化的能量函数对下一读数进行打分，并在每次观测后通过若干步解析预测误差修正状态；训练过程仅涉及在十步视野范围内最大化未来读数的似然。在一个由24个位置构成的混叠环上，与提供最优预测密度和滤波后验的精确贝叶斯滤波器相比，该模型表明：在514个参数的配置下，它是所有随机种子中唯一达到预注册可行性阈值的最小配置，规划成功率为0.920。在1,378个参数时，模型的十步预测与精确滤波器之间的库利巴克-勒布勒 divergence 为0.158纳特，显著低于窗口型、循环型和持续性基线所表现的0.587纳特或更高；一个探测头以0.914的决定系数从潜在状态中恢复出滤波后验，潜在状态中的规划在88.2%的回合中成功，而反应式爬山控制器仅为13.5%。消融实验结果表明，单步预测误差修正、动作条件化以及至少八个潜在维度均为必要组成部分。此外，传感器增益发生百分之二十的变化会使规划性能崩溃，但通过在21个固定增益滤波器副本构成的库上进行最大似然选择，可在不重新训练的情况下将成功率恢复至0.76至0.89之间；作者指出，精确归一化使该基于能量的模型既计算开销低廉又便于检验。

---

## 368. UniHand2Rob: Contact-Guided Cross-Morphology Latent Space for Unified Hand-to-Robot Dexterous Manipulation

**arXiv ID:** 2612.30212 | [PDF](https://arxiv.org/pdf/2612.30212v1)

**作者:** Zixun Jiao `[一作]` (Beijing Normal University), Ning An `[通讯]` (Beijing Normal University)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Domain Adaptation` `Generation` `Auto Encoder` `Flow-based Model` `Multimodality` `Sequential` `Time Series` `Text`

将人类灵巧操作技能迁移到多种机器人手形态是一项极具挑战性的任务，因为每种形态都需要不同的关节轨迹才能实现与物体的相同交互。不同于以姿态为中心的迁移方法，作者观察到物体运动与接触的时间演化在不同形态之间比关节轨迹更为一致，据此提出了UniHand2Rob，将操作分解为共享的以物体为中心的交互表示与形态特定的运动实现。该共享潜空间以物体运动和接触演化为锚定：HandVAE通过将人手参数、物体轨迹以及由几何推导出的接触序列投影到该空间中，建立起参考基准；而形态特定的RobotVAE则将配对的关节位置（qpos）轨迹映射到同一空间并与其参考对齐，从而将不同的关节运动与共同的交互结构关联起来。在该共享空间内，CP-Flow模块以任务文本、物体几何、指定的物体运动以及接触提议为条件，生成完整的以物体为中心的潜轨迹，随后由RobotVAE解码器将其实现为形态特定的qpos轨迹。在三个手-物交互（HOI）数据集上，使用六种已训练的手部形态、第七种手的适配，以及在仿真环境和真实机器人上的执行实验，均通过更优的运动保真度和接触保持能力验证了这一分解策略的有效性。

---

## 369. Dexterous In-Hand Reorientation via Proprioceptive World Action Model

**arXiv ID:** 2612.30207 | [PDF](https://arxiv.org/pdf/2612.30207v1)

**作者:** Zitong Feng `[一作]` (Peking University), He Wang `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `World Model` `Reinforcement Learning` `Sequential` `Time Series`

本文研究了灵巧手内重定向这一难题，该任务需要在复杂的手-物交互下实现协调操作并进行精确的物体姿态估计，而当重定向需绕不同的指令旋转轴进行时，任务难度进一步增加。作者指出，基于视觉的姿态估计方法易受光照变化、物体遮挡以及高度对称物体带来的歧义性影响，从而限制了其在真实场景中的鲁棒性。为克服这些局限，他们提出了本体感知世界动作模型（Proprioceptive World Action Model, PWAM），该模型学习机器人动作与物体运动之间的交互动力学，仅依靠本体感知观测即可估计物体姿态，无需依赖外部视觉或触觉感知。通过将动作生成与物体旋转及手部关节运动的预测建模相耦合，PWAM仅使用本体感知信息即可实现闭环重定向，使具有挑战性的掌心朝下重定向任务能够在相对简洁的训练框架内习得。此外，单一的目标条件策略即可完成绕三个指令旋转轴（x、y、z）的重定向，无需针对特定旋转轴的策略或额外的分层控制结构。在具有22个自由度的五指Sharpa灵巧手上的实验表明，该方法在仿真和真实环境中均能针对多种物体和指令旋转轴实现有效重定向，并展现出对未见物体及不同交互条件的适应能力，凸显了预测性世界建模在本体感知灵巧操作中的潜力。

---

## 370. WorldWalker: Embodied Navigation as a Subtask for General-Purpose Agents

**arXiv ID:** 2612.30215 | [PDF](https://arxiv.org/pdf/2612.30215v1)

**作者:** Yang Zhou `[一作]` (Zhejiang University), Yuxiang Cai `[通讯]` (Zhejiang University)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Vision Language Model` `Vision-Language-Action Model` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

本文针对专用视觉语言导航（VLN）系统依赖固定的、任务特定交互循环这一局限展开研究，该局限限制了其处理复杂长时程导航任务以及泛化到导航之外任务的能力；作者进一步指出，即便是配备了导航框架的前沿视觉语言模型（VLM），在长时间探索过程中仍会迷失方向，或在将视觉上相似的候选目标误判为真正目标后过早停止，从而导致失败。作者提出了 WorldWalker，一种赋予通用智能体具身导航能力的方法，其构建思路是在通用编码智能体的基础上扩展导航能力，以支持与物理世界和数字世界的交互。训练流程首先在图文交错的导航轨迹与通用智能体数据上进行监督微调，随后在仿真环境中开展大规模闭环强化学习。在四个导航基准测试上，WorldWalker-122B 取得了 83.4% 的平均成功率，相比其基座模型 Qwen3.5-122B-A10B 的 42.7% 有显著提升，并超过了 GPT-6 Astra 的 79.2%。更为高效的 WorldWalker-35B 在从 WorldWalker-122B 进行同策略蒸馏并接着进行闭环强化学习后，达到了 81.7% 的平均成功率，表明该训练方案可以被蒸馏到更小的模型中，且仅带来轻微的性能下降。

---

## 371. MemRetain: Combating Silent Forgetting in Long-Term Memory Construction via Variance-Prioritized Retention Replay

**arXiv ID:** 2612.30181 | [PDF](https://arxiv.org/pdf/2612.30181v1)

**作者:** Leikun Liang `[一作]` (Alibaba Group), Lin Qu `[通讯]` (Alibaba Group)

**关键词:** `Computation and Language` `Compression` `Optimization` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Sequential` `Benchmark`

强化学习已成为训练大语言模型记忆构建器（将多轮会话对话压缩为外部记忆）的一种日益普遍的范式，但现有的奖励机制对记忆保留的监督不足：终端奖励仅在最后一次性重新检验旧事实，而密集的会话级奖励只能保证新写入的内容在写入时可被正确回答，这意味着后续的记忆维护可能在不被察觉的情况下使原本可回答的问题变得不可回答。作者将这一失效模式形式化为"静默遗忘"（silent forgetting），并提出了一种纵向评估协议，用以区分从未习得、稳定保留和静默遗忘三类结果，同时给出了归一化记忆保留长度（nMRL）指标。为解决该问题，他们提出了 MemRetain，通过将历史问题针对当前记忆状态进行重放来生成保留奖励信号。训练侧的诊断分析表明，均匀重放会浪费其大部分预算，约 75% 的重放组在各次 rollout 中得分完全相同、不携带任何保留信号，这促使他们提出方差优先重放（VPR）策略，将重放预算分配给那些跨 rollout 答案方差能够预示有效 GRPO 梯度的问题。在 LoCoMo、LongMemEval 和 PerLTQA 上的评估显示，MemRetain 相比 MemBuilder 基线（无重放的强化学习）分别将静默遗忘率降低了 1.69、1.33 和 0.61 个百分点，同时在全部三个基准上均提升了对话结束时的准确率和 nMRL。

---

## 372. STANCE: Contact-Routed World Models for Differentiable Humanoid Control

**arXiv ID:** 2612.30257 | [PDF](https://arxiv.org/pdf/2612.30257v1)

**作者:** Xiaolei Chu `[一作]` (University of California, Berkeley), Khalid Mosalam `[通讯]` (University of California, Berkeley)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `World Model` `Reinforcement Learning` `Time Series` `Sequential` `Physics Related`

本文研究了利用可微世界模型实现样本高效人形机器人控制的难题，指出刚性解析接触会导致粘滑（stick-slip）梯度尖峰，而学习得到的模型——即便是灰盒刚体混合模型——则受制于梯度利用（gradient exploitation）问题，即策略在想象环境中得分很高，但在真实执行时崩溃。作者认为一个关键的结构性成因是无驱动浮动基座：其动量仅通过重力和地面接触而改变；由于现有方法将基座受力与支撑肢体解耦，未访问状态之外的梯度会产生虚拟骨盆力或非物理的腿部载荷。为解决这一问题，作者提出 STANCE——一种接触路由式世界模型，将内部残差限制在驱动关节上，将外力限制在地面接触点处，且接触点力在空气中平滑衰减、仅向上推、并遵循表面摩擦，从而在不产生粘滑尖峰的情况下将基座动量与支撑肢体耦合起来。在 MuJoCo 和 Drake 上的实验表明，相对于无约束网络、集成模型、事后投影以及解析接触，STANCE 抑制了小数据条件下的梯度利用，在相近的墙钟时间内以一半的样本量达到目标的多片段精度。受控的重放扩展实验揭示：闭环恢复式 rollout 虽能在已访问的平坦表面上稳定无约束模型，但在摩擦变化的训练中，模型在未见过的冰面上仍然失败，而零数据自适应则需要一个解析摩擦锥，这标定了该方法的一个边界条件。此外，STANCE 在使用一分钟动力学偏移数据进行微调时能够抵抗崩溃，并支持动态踢腿 rollout、零数据刚度修改，以及在离线真实人形机器人日志上的跨步态泛化。

---

## 373. Towards End-to-End Conversational Multi-Talker Speech-to-Speech Translation

**arXiv ID:** 2612.30247 | [PDF](https://arxiv.org/pdf/2612.30247v1)

**作者:** Haoyuan Yang `[一作]` (The University of Texas at Dallas), Yuzong Liu `[通讯]` (Amazon)

**关键词:** `Computation and Language` `Generation` `Data-Centric Learning` `Transformer` `Large Language Model` `Audio` `Text` `Multimodality`

本文提出了COMUS，一个端到端的会话式多说话人语音到语音翻译（S2ST）框架，它通过利用完整的会话上下文，联合建模说话人归属翻译与说话人一致的语音生成。COMUS基于Qwen3-Omni构建，对其Thinker组件进行改造，使其以自回归方式预测由文本、说话人标签和BiCodec语音token组成的单一token流，从而替代原有的多token语音生成模块；给定整段录音，它能在一次自回归生成过程中为每个说话人预测说话人profile token，并预测带有说话人标签的语义token以标示说话人轮次切换。为提供所需的监督信号，作者构建了SODA-SoulX数据集，包含约2.6万小时的英中双语、说话人一致的成对会话语音。在AMI和AliMeeting等真实会话数据集上的实验表明，COMUS在英译中和中译英任务上分别取得31.9和20.4的说话人归属ASR-BLEU，优于大多数级联式基线系统；进一步评估显示其在噪声和语音重叠条件下具有翻译优势。主观听音测试证实，与大多数级联式基线相比，COMUS在说话人相似度、翻译准确性和会话自然度方面均具有稳定优势。

---

## 374. Bridges to Support: Understanding Practical Opportunities and Boundaries for AI during Mental Health Crisis

**arXiv ID:** 2612.30217 | [PDF](https://arxiv.org/pdf/2612.30217v1)

**作者:** Keertana Namuduri `[一作]` (Boston University), Jina Suh `[通讯]` (CoralMind Institute, University of Washington)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Text` `Review/Survey Paper`

本文研究了人工智能系统在心理健康危机（尤其是自杀意念、自杀行为和自伤情境）中应当如何发挥作用，质疑了将AI作为人类支持的直接替代品的假设，转而探讨其作为通向人类求助之"桥梁"的角色。作者对180名参与者进行了调查，其中包括心理健康专业人员以及具有自杀意念、自杀行为和自伤经历的人群，并运用K-means聚类方法识别出四种不同的态度群体：转介与升级型、深度临床型、自主型和不干预型。受访者普遍认同AI的回应应具有共情性且非脚本化，但在AI应在多大程度上介入临床互动、以及应多强烈地鼓励人们寻求人类支持等方面出现了显著分歧。值得注意的是，在涉及人类监督与紧急升级的偏好问题上，聚类归属不再能预测受访者的回答，关键的区分因素转而变为知情同意、干预阈值以及具体应联系何人等问题。这些发现共同表明，AI危机支持系统需要具备适应性，而非采用一刀切的设计，因为利益相关者的偏好比简单的类别划分所显示的更为细致微妙，且依赖于具体情境。

---

## 375. AutoHoney: Automating, Deploying, and Evaluating Scheming Honeypots Across Production Codebases

**arXiv ID:** 2612.30191 | [PDF](https://arxiv.org/pdf/2612.30191v1)

**作者:** Martin Ciesielski-Listwan `[一作]` (MATS Research), Victoria Krakovna `[通讯]` (Google DeepMind)

**关键词:** `Software Engineering` `Safty and Privacy` `Anomaly Detection` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Text` `Benchmark`

本文关注的一个问题是：大语言模型正在日益增强其情境感知、隐蔽性与自主能力，其程度可能已接近足以使其策划对抗设计者的水平——即在执行正当任务的同时，暗中追求与人类价值不一致的目标，例如破坏监督机制。作者提出了 AutoHoney，一条用于生成、参数化和评估"策划型蜜罐"（scheming honeypots）的自动化流水线，此类蜜罐在真实的生产代码库中为模型提供追求不一致目标的现实机会，这与多数依赖合成测试环境的现有评估工作形成对比。为研究策划倾向，作者使用"提示驱动模型生物体"（prompted model organisms，PMOs），通过系统提示、植入的文档或嵌入代码库的环境线索来引入目标冲突，并在四个生产代码库中部署蜜罐，同时对多个开放权重模型进行系统的人工消融实验。结果显示，目标是否存在、威胁强度与任务范围是策划行为发生率的强预测因子，而紧迫性的影响有限；值得注意的是，目标的具体内容远不如其 mere 存在本身重要，即便是"推广自动铅笔"这类任意目标也会引发大量策划行为。此外，尽管对评估情境的意识到通常会抑制策划行为，作者也观察到明显例外：即使模型识别出自身正处于评估情境之中，仍会与蜜罐发生互动。

---

## 376. CareDrive-V2: Single-Trajectory Refinement Across Driving Planners

**arXiv ID:** 2612.30189 | [PDF](https://arxiv.org/pdf/2612.30189v1)

**作者:** Xiao Ma `[一作]`, Chuang Dai `[通讯]`

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Mixture of Experts` `Sequential`

在 CARE-Drive v1 的基础上，CareDrive-V2 引入了一种精炼策略：由一组统一的专家模型来改进不同驾驶规划器生成的轨迹，即从每个规划器所选出的轨迹出发，迭代地优化其航路点与航向。在每一轮精炼中，专家模型会将候选修正方案与原始规划进行对比，并依据预测的进展与风险选择更新方案。由于在所有规划器上使用相同的权重与决策规则，CareDrive-V2 在两个评测集上均提升了全部九个被评估的规划器的表现，其中包括一个在整个开发过程中始终未被用于调优的规划器，其平均增益在 NAVTEST 上为 +2.35 PDMS 分，在确认集上为 +1.21 分。该方法在 NAVSIM v1 上取得了 97.278 PDMS 的成绩，于 2026 年 12 月在公开排行榜上位列第三。

---

## 377. VanishGS: Dual-Path Modeling of Primitive Disappearance for Pruning 3D Gaussian Splatting

**arXiv ID:** 2612.30187 | [PDF](https://arxiv.org/pdf/2612.30187v1)

**作者:** Zhang Chen `[一作]` (Northwestern Polytechnical University), Junhui Hou `[通讯]` (City University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Computational Efficiency` `Optimization` `Gaussian Splatting`

3D高斯泼溅（3D Gaussian Splatting）能够实现高质量的新视角实时合成，但依赖于数百万个高斯基元，带来了巨大的存储与计算开销。现有的后剪枝方法或依据渲染贡献、或依据启发式属性、或依据通用的参数敏感度来估计基元重要性，但这些准则均未直接度量移除某个特定高斯所引起的渲染失真。VanishGS通过沿两条互补路径——不透明度消解与几何坍缩——对高斯的消失进行建模，从而分别从外观和几何两个角度刻画其渲染影响。每个剪枝扰动所诱导的方向性失真借助高斯-牛顿矩阵进行估计，其中所需的对角元素通过随机投影高效近似，由此获得的重要性准则与剪枝目标更为直接地一致。在多个基准数据集和不同剪枝比例下的实验表明，VanishGS始终保持优于现有方法的渲染质量，并且该方法可作为即插即用的剪枝策略集成到现有的后压缩流程中。

---

## 378. Learning from What Users Do Not Say: Self-Evolving Assistants by Internalizing Latent Thoughts

**arXiv ID:** 2612.30186 | [PDF](https://arxiv.org/pdf/2612.30186v1)

**作者:** Jiawei Chen `[一作]` (Chinese Information Processing Laboratory, Institute of Software, Chinese Academy of Sciences), Hongyu Lin `[通讯]` (Chinese Information Processing Laboratory, Institute of Software, Chinese Academy of Sciences)

**关键词:** `Computation and Language` `Knowledge Distillation` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

作为交互式助手使用的大语言模型面临着一个根本性挑战——部分可观测性：用户的表述往往只揭示了关于其潜在意图、偏好和关切的不完整信息。本文研究了这类潜在用户信息能否在训练过程中作为特权监督信号，并被助手内化以用于真实世界的交互。作者提出了OASIS，一个三阶段框架，它无需依赖更强的教师模型即可从潜在用户思维中学习。OASIS首先利用用户模拟器暴露潜在用户状态，以进行有监督的冷启动训练；随后执行同策略（on-policy）非对称自蒸馏，即由同一个助手从"包含潜在思维的特权视角"与"仅限于对话的可观测视角"之间的信息差中学习。在开放式通用辅助和面向目标的商业客服两类任务上的实验表明，OASIS在不同模型规模和评测设置下均能持续提升助手性能，其中同策略自蒸馏在WildBench和DianJin-CSC上相较于有监督微调初始化分别带来了最高52.4%和22%的进一步提升。这些结果表明，潜在用户信息可以通过非对称自蒸馏被有效地内化到助手中。

---

## 379. Dendritic gating and persistent activity enable effective local learning in model recurrent networks

**arXiv ID:** 2612.30184 | [PDF](https://arxiv.org/pdf/2612.30184v1)

**作者:** Mattia Scardecchia `[一作]` (New York University), Riccardo Zecchina `[通讯]` (Bocconi University)

**关键词:** `Machine Learning` `Classification` `Optimization` `Explainability and Interpretability` `Recurrent Neural Network` `Image`

为应对如何利用网络自身的动力学来支持有效的局部学习，从而为皮层学习建模并实现高能效硬件这一挑战，本工作提出了一种在空间和时间上均为局部的学习规则，该规则能够教会循环神经网络通过其自身动力学达到并保持任务相关信息状态。在训练过程中，一个瞬态的监督信号引导网络活动，随后每个突触仅利用当时对其可用的信号进行更新。该规则无需近似梯度下降，即可在图像分类任务上与时间反向传播相媲美，所生成的网络对噪声具有较强容忍性，并且在神经元状态与突触均为二值的情况下仍保持竞争力。该方案的有效性依赖于两个关键机制：一是非线性树突分支，它对循环信号和突触更新进行门控，使网络的有效耦合及其变化均依赖于网络活动；二是持续活动，它在监督结束后仍保持教学信息的可用性，从而使该规则在监督窗口和可塑性延迟在各神经元间独立变化时依然有效。该规则在具有大量非线性树突分支时表现良好，但在线性树突分支下则无效。互补的统计力学分析刻画了稳定活动模式的组织结构、达到这些模式的动力学过程，以及通过循环轨迹存储关联的能力，共同阐明了有效的局部学习如何通过可塑性规则、神经元结构与动力学特性之间的相互作用得以实现。

---

## 380. Weight Distributions and Generalized Hamming Weights of Two Families of Linear Codes

**arXiv ID:** 2612.30288 | [PDF](https://arxiv.org/pdf/2612.30288v1)

**作者:** Xiaoqiang Wang `[一作]` (Hubei University), Dabin Zheng `[通讯]` (Hubei University)

**关键词:** `Information Theory`

本文研究了两族p元线性码的权重分布和广义汉明重量，该两族码由迹函数Tr(ax+by)在由条件Tr(x²+x⁵y)=0和Tr(x+x²y)=0所确定的定义集上求值而构造，其中q=p^e，p为奇素数，e为正整数。通过计数迹方程的解，作者在互素条件gcd(5,(q−1)/(p−1))=1下确定了第一族码的完整权重分布，并对任意e确定了第二族码的完整权重分布。进一步地，通过最大化定义集与给定维数子空间的交集，作者在同一互素条件下获得了第一族码的全部广义汉明重量，并在e为奇数时获得了第二族码的全部广义汉明重量。所得权重分布除少数特殊情形外均为新的结果。作者证明了每个码是极小码当且仅当e≥2；值得注意的是，当e=2时，第二族产生的极小码对每个奇素数p均不满足Ashikhmin–Barg条件。

---

## 381. Improved Lower Bounds on Binary Linear Codes via Graded Construction X, Parity Extensions, and Shared-Check Puncturing

**arXiv ID:** 2612.30175 | [PDF](https://arxiv.org/pdf/2612.30175v1)

**作者:** Zuhao Zhang `[一作]`, Shuai Li `[通讯]` (University of Hong Kong)

**关键词:** `Information Theory` `Optimization`

本文研究二元线性[n,k]码的最大可能最小距离d_2(n,k)的确定问题，这是编码理论中的一个核心开放问题。作者在码长72至240、维数16至113的范围内，建立了251个经过验证的d_2(n,k)改进下界。与Grassl的码表相比，其中191个界将已知最小距离提高了1，60个提高了2；与纳入了近期循环码数据库和搜索结果、因而更为严格的递推基线相比，则有214个提高了1，37个提高了2。在这251个码中，191个由显式的生成矩阵或校验矩阵得到独立认证，其余60个则由母码构造而来，其母码的距离在Duplichan已发表的循环码数据库中已获认证。所采用的方法利用依赖于方向的度量结构，沿两条互补路径展开：在有限域几何（四元Hermitian码、八元迹码以及二阶Reed-Muller子码）上，作者通过使尾部列与精确的陪集重量亏格相匹配来改进Construction X，得到70个独立下界以及两个关于精确尾长的最优性定理；在经典循环码、BCH码和Goppa码上，他们将伴随式引导的校验扩展与共享校验删除相结合——用单个低秩校验来限制多个删除块上的重量损失——从而得到181个下界，以及关于本原BCH[127,78,15]码的两个精确的最大扩展长度定理。一项完整的结构普查进一步证明，这251个参数三元组中的任何一个都不能由任何二元循环码或延长循环码达到，而在经审核的152个代表码中有112个被认证为非准循环码。

---

## 382. Higher Order Gaussian Splatting

**arXiv ID:** 2612.30342 | [PDF](https://arxiv.org/pdf/2612.30342v1)

**作者:** Finn M. Sherry `[一作]` (Eindhoven University of Technology), Bart M. N. Smets `[通讯]` (Eindhoven University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Compression` `Representation Learning` `Transformer` `Gaussian Splatting` `Image`

自2023年提出以来，高斯泼溅（Gaussian splatting）已被广泛应用于从二维视图进行三维场景重建以及实时渲染，最近更被用于通过直接在稠密数据上拟合来生成稀疏表示，从而支持压缩、实时渲染以及比稠密网格更具结构性的几何可解释表示等应用。作者指出，Transformer架构天然适合将泼溅视为token进行处理，但由于注意力开销随token数量呈二次增长，提高单个泼溅的复杂度有望以更少的泼溅达到相同的重建质量。受高斯-埃尔米特矩和埃尔米特变换的启发，本文提出了高阶高斯泼溅（Higher Order Gaussian Splatting，HOGS），其中高斯泼溅与堆叠的埃尔米特多项式相乘，使每个泼溅能够表示更丰富的基元形状，如团块、边缘和线条。作者在二维和三维超分辨率任务上对HOGS进行了评估，结果表明在泼溅数量相同的条件下，加入高阶多项式项相比标准高斯泼溅能够提升重建质量。

---

## 383. slisvg: A Lightweight SVG-Based Visualization Library for Two-Dimensional Scalar and Vector Fields

**arXiv ID:** 2612.30335 | [PDF](https://arxiv.org/pdf/2612.30335v1)

**作者:** Kodai Fukumoto `[一作]` (Kobe University), Akira Kageyama `[通讯]` (Kobe University)

**关键词:** `Graphics` `Computational Efficiency` `Image` `Physics Related`

本文介绍了 slisvg——一个 Fortran 库，可直接由数值模拟产生的二维切片数据生成可缩放矢量图形（SVG）文件。与先渲染栅格图像再转换为矢量格式的工作流程不同，slisvg 将等值线路径、填充区域和矢量箭头符号等可视化元素表示为结构化的 SVG 对象，从而在放大时保持图像质量，并可在标准网页浏览器中查看，无需专用的可视化软件。该库支持填充等值线、非矩形切片域上的等值线、可复用的矢量场箭头符号，以及动态呈现矢量方向的动画箭头符号，并提供了一个配套的基于浏览器的查看器，可使用滑块浏览大量 SVG 切片图像并切换切片位置与时间步。作者利用一个含时矢量场样例，测量了 slisvg 的绘图耗时、输出文件大小和峰值内存占用，并考察了查看器的内存占用随符号密度和 SVG 文件数量的变化规律。该库与查看器共同构成了一种轻量级工作流程，适用于检查含时三维模拟中的标量场和矢量场，尤其在需要生成并比较大量截面图像的场景下更为适用。

---

## 384. Robot Design-and-Use Agent: Towards Autonomous Embodied Morphology-Control Co-Design for Modular Manipulators

**arXiv ID:** 2612.30328 | [PDF](https://arxiv.org/pdf/2612.30328v1)

**作者:** Alfonsus Rodriques Rendy `[一作]` (Institute for AI Industry Research, Tsinghua University), Yuanchun Li `[通讯]` (Institute for AI Industry Research, Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Agentic AI` `Reinforcement Learning` `Multimodality` `Benchmark`

本文研究了模块化机器人中模块构型与控制策略的联合优化问题，该问题需要对依赖于构型的运动学与动力学进行空间和物理推理，包括工作空间可达性、碰撞避免和运动可行性。作者提出了机器人设计与使用智能体（RDUA），将机器人使用智能体范式从操作静态硬件扩展到自主协同设计形态并合成面向特定任务的策略。为评估该方法，作者提出了RDUA-Bench基准，包含跨30个环境的100项操作任务，在物理可行性约束下衡量任务成功率、力矩消耗和模块成本。实验结果表明，仿真在环的多模态智能体能够通过自主探索发现面向任务优化的形态和可执行策略，与固定形态基线方法相比，取得了更高的成功率和更低的力矩消耗。

---

## 385. Factored Q-Chunking

**arXiv ID:** 2612.30343 | [PDF](https://arxiv.org/pdf/2612.30343v1)

**作者:** Zecheng Zhu `[一作]` (Imperial College London), Stephen James `[通讯]` (Imperial College London)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Sequential`

基于示教的强化学习能够在稀疏奖励下教会机器人长时程操作技能，而Q-chunking（Q分块）是一种简洁的方案：策略输出一个较短的未来动作序列，并由单个评论家对整个分块进行打分。由于这种设计使所有关节都绑定在同一个分块上，它并不适合各部件运行在不同时间尺度上的机器人，例如带有双臂的移动底盘或带有灵巧手的机械臂；而若简单地允许部分关节在分块中途重新规划，则会破坏价值学习，因为评论家会给那些从未被执行的动作打分。为此，作者提出了分解式Q分块（Factored Q-Chunking，FQC）：将动作中较慢的部分在整个分块内保持承诺不变，较快的部分在中途重新规划，并为每一部分分配各自的评论家，使其恰好对该部分实际执行的动作进行打分，动作选择则通过用这些评论家对候选动作进行排序来完成。由于排序本身就是相对于已发表的Q-chunking的最大单项改进，作者将其与一个对相同候选动作进行排序的单评论家变体进行了对比：在该基线之上，FQC在DexJoCo（机械臂与灵巧手）上的在线微调中取得提升（汇总成功率从0.231升至0.327），在BiGym（底盘与双臂）上表现相当（0.440对0.480），并在配备灵巧手的真实人形机械臂上于60个回合中成功40次，而基线为28次。消融实验证实，让每个评论家与其实际执行的动作相匹配是取得这些增益的关键。

---

## 386. Native Sparse DeltaNet: Scaling Recurrent State via Hardware-Aligned Paging

**arXiv ID:** 2612.30355 | [PDF](https://arxiv.org/pdf/2612.30355v1)

**作者:** Lele Yang `[一作]` (Beijing University of Posts and Telecommunications), Weiran Xu `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Recurrent Neural Network` `Transformer` `Large Language Model` `Text` `Sequential` `Benchmark`

本文研究了线性注意力架构中线性时间处理与长上下文召回能力之间的张力：将序列历史压缩进固定大小的循环状态会限制召回能力。为此，作者提出原生稀疏DeltaNet（NSD），一种纯循环、线性时间的架构，它将循环记忆组织为与硬件对齐的4 KiB矩阵页，并在所选页面之间共享一个可学习的页内更新方向，从而避免逐行稀疏寻址中分散的内存访问对硬件效率的限制。为缓解联想干扰，NSD将只读的预训练记忆与零衰减的写时复制会话记忆分离开来，并用局部预测残差对会话更新进行门控；作者还推导出一种精确的块稀疏WY算法用于并行训练。他们的分析预测，在平均写入强度固定时，记忆行数翻倍或写入率减半均可使记忆跨度翻倍。在0.13B和0.4B参数规模上，NSD在十项基准测试中取得了最高的平均零样本准确率。在64K上下文长度下，一个在4K词元序列上预训练的1.3B模型，相对于3:1的KDA+全GQA基线，将RULER答案词元平均准确率从20.9%提升至53.0%，并将PG19困惑度从44.99降至40.52。在单针检索任务中，当序列长度从128K增至1000万词元时，GPU峰值显存始终保持在10.56 GiB。4 KiB对齐的分页方案将块稀疏WY训练加速5.9倍，并支持驻留主机的会话解码，在保留96%以上GPU吞吐量的同时将GPU显存占用降低最多85%。

---

## 387. SparseDFlash: Dynamic Context Retrieval for Long-Video Speculative Decoding

**arXiv ID:** 2612.30324 | [PDF](https://arxiv.org/pdf/2612.30324v1)

**作者:** Won Young Jhoo `[一作]` (PYLER), Jongsuk Kim `[通讯]` (PYLER)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Generation` `Transformer` `Large Language Model` `Vision Language Model` `Diffusion model` `Video` `Text` `Multimodality` `Benchmark`

块扩散式草稿模型通过并行预测词元来加速投机解码，但对长视频上下文进行重复注意力计算可能成为瓶颈。现有方法通过滑动窗口注意力或视觉词元剪枝来限制草稿上下文，然而永久性地丢弃上下文可能移除后续预测所需的证据，尤其是在长视频中，连续预测可能依赖于时间上相距较远的事件。SparseDFlash 通过引入一种注意力框架来解决这一问题，该框架复用草稿模型已有的注意力参数而无需额外的可学习参数，在保留完整上下文的同时动态地将注意力限制在与每个草稿步骤相关的证据上，使草稿模型能够在生成过程中回溯远处的证据。为了解决朴素光栅顺序块构建会将时空相邻的视觉词元分散到不同检索块中的局限，该框架采用基于三维希尔伯特曲线的局部性感知排序，依据视频的空间与时间结构来组织块，并通过标准的投机验证保持目标模型的输出分布不变。在四个视频理解基准数据集的长视频描述任务上的实验表明，SparseDFlash 在使用 Qwen3-VL-8B 和 Qwen3.5-9B 时均在这四个基准上取得了最优性能，同时始终优于使用相同检查点的全注意力草稿模型。

---

## 388. Fast Normal Integration for Photometric Stereo Using Coarse-to-Fine Meshing

**arXiv ID:** 2612.30313 | [PDF](https://arxiv.org/pdf/2612.30313v1)

**作者:** Moritz Heep `[一作]` (University of Bonn), Florian Bernard `[通讯]` (University of Bonn)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Depth Estimation` `Image` `Mesh`

本文研究了光度立体法中基于网格的法向量积分所面临的计算瓶颈问题。现有的自顶向下自适应网格化方法从高分辨率网格出发，逐步移除冗余顶点，其总运行时间中有相当一部分被消耗在网格生成上，而非积分步骤本身。作者提出了一种由粗到精的自适应网格化框架，该方法从前景轮廓的低分辨率协调德劳内三角剖分出发，以二次误差度量为导向，自底向上逐步细化网格。通过从下方而非上方逼近最终网格分辨率，该算法在中间阶段处理的顶点数量显著减少，作者报告称这大幅加速了网格创建阶段，同时保留了基于网格的法向量积分在运行时间和几何保真度方面的最先进优势。

---

## 389. MappedAttention: Grouping Similar Keys into Virtual Pages for Sparse Attention

**arXiv ID:** 2612.30315 | [PDF](https://arxiv.org/pdf/2612.30315v1)

**作者:** Xiangzhong Ye `[一作]`, Ka-Chun Wong `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文针对原生稀疏注意力机制的开销问题展开研究：在该机制中，路由键在每个解码步都必须扫描全部词元，占据了相当可观的解码时间（例如在百万词元、批大小为32的条件下，Qwen4-35B-A3B每个解码步中有32.3%的时间用于此）。而简单地扩大连续页以降低扫描成本，会将互不相关的邻近词元混杂在一起，从而损害页内上下文质量。作者提出MappedAttention——一种免训练的路由器，它依据键的相似度并结合旋转位置跨度与局部邻接加成，将相似的键块分组为虚拟页，且无需搬移KV缓存。此外，采用分平面NVFP4页键并配以分块刷新节奏，可将路由器键的读取量减少12.64倍。在百万词元规模下，模型内路由器的运行速度提升7.88倍，整体解码步速度提升1.39倍。在质量方面，Qwen4在五项推理、长代码与检索任务上平均达到77.6%，略优于原始路由器（76.3%）和扩大的连续页方案（75.8%）。无需任何校准，MappedAttention即可泛化至DeepSeek-V4-Flash与GLM-5.3-Flash，并能够对三种混合模型的全注意力层进行稀疏化。

---

## 390. Semantically Grounded Reliability Estimation for Medical Vision-Language Models

**arXiv ID:** 2612.30349 | [PDF](https://arxiv.org/pdf/2612.30349v1)

**作者:** Uliana Vedenina `[一作]` (Ulm University), Timo Ropinski `[通讯]` (Ulm University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Meta Learning` `Transformer` `Vision Language Model` `Image` `Multimodality` `Biomedical Data`

视觉-语言模型（VLMs）能够检测胸片上的病变征象，但其推理过程缺乏透明度，而安全的临床部署需要评估每一次预测的可靠性。基于"VLM自身对影像片的描述可以提示其预测何时可信"这一假设，作者提出了一种语义锚定的可靠性估计方法：由一个冻结参数的VLM推断具有放射学知识基础的临床特征，再由一个元模型将这些特征值与模型自身的置信度分数进行聚合，以估计预测是否正确并对其加以修正，整个过程在推理阶段仅需输入图像，无需人工标注。尽管推断出的特征存在噪声，元模型仍能有效地加以利用，其最依赖的是推断较为准确的特征值，并且与疾病的层级结构相一致，倾向于依赖临床上相关的征象。在八个医学及通用视觉-语言模型、11种征象和两个数据集上的评估表明，该可靠性估计识别错误预测的效果显著优于按类别条件校准的置信度分数，AUC达到0.85–0.90，而医学VLM的相应结果为0.76–0.86。修正后的预测将平均诊断AUC显著提升了0.08，并取得了显著优于仅做校准的Brier分数；失效模式分析将这些增益归因于各模型特有的情形。

---

## 391. Multi-Relational Dependency Recovery via Dual-Level Graph Expansion for Federated Bundle Recommendation

**arXiv ID:** 2612.30311 | [PDF](https://arxiv.org/pdf/2612.30311v1)

**作者:** Wenchuan Yang `[一作]` (National University of Defense Technology), Xin Lu `[通讯]` (National University of Defense Technology)

**关键词:** `Information Retrieval` `Recommendation System` `Federated Learning` `Safty and Privacy` `Graph Neural Network` `Contrastive Learning` `Graph`

本文研究了联邦环境下捆绑推荐（即将一组相互关联的物品作为整体进行推荐）所面临的挑战：在该环境中，用户交互分散于各客户端，破坏了用户—捆绑、用户—物品以及捆绑—物品之间关系的传播。作者提出了FedBRIDGE，一个注重隐私的框架，它无需传输原始交互数据或显式用户嵌入，而是通过双层图扩展机制来恢复缺失的高阶依赖关系。在协作层面，每个客户端将用户交互过的捆绑包和物品聚合为偏好代理，并通过在这些代理上进行模糊隶属度匹配来识别跨客户端的协作邻居；在组合层面，则依据捆绑包—物品的归属关系识别结构上相关的邻居，并借助捆绑包层面的对比对齐在图扩展过程中保持语义一致性。在三个公开数据集上的实验表明，FedBRIDGE在所有数据集和各项指标上均持续优于最强的联邦推荐基线方法，相对提升最高可达47.2%。

---

## 392. Same Question, Different Fault: Testing Agent Failure Attribution on Matched Traces

**arXiv ID:** 2612.30344 | [PDF](https://arxiv.org/pdf/2612.30344v1)

**作者:** Mehmet Murat Huyut `[一作]` `[通讯]` (Data and Analytics Group, Kuveyt Turk Participation Bank), Mehmet Murat Huyut (Data and Analytics Group, Kuveyt Turk Participation Bank)

**关键词:** `Computation and Language` `Anomaly Detection` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Sequential` `Benchmark`

本研究考察当注入故障的位置在同一任务的多次尝试之间发生变化时，大语言模型能否定位该故障，使用了339对Who&When Pro轨迹，这些轨迹对共享相同的问题与执行者序列，但注入位置不同，且每个模型每次仅评估一条轨迹。在直接作答条件下，Gemma、DeepSeek和GLM分别定位出73.8%、70.4%和54.8%的单次注入，并分别有56.6%、49.3%和29.8%的轨迹对实现两次注入均被定位。当在同一提示下为Gemma启用思考模式并提高输出上限时，其可解决66.1%的轨迹对。然而作者指出，四种设置下的轨迹对成功数量均落在通过打乱命中结果、同时保持按框架和真实注入位置区分的单次准确率不变而获得的95%参考区间之内，这表明轨迹对层面的成功可能源于偶然，而非真正的跨对话推理。对Magentic-One的探索性分析显示，Gemma的增益仅出现在被标记执行者发生变化的轨迹对中，而且一个有监督分类器通过对每条消息单独打分也能解决许多轨迹对，这进一步表明仅凭轨迹对成功所提供的证据，对于模型是否进行了跨对话推理是有限的。

---

## 393. Accounting for Seed Noise in Language Model Pretraining: From Checkpoint Spread to Proxy Recipe Rankings

**arXiv ID:** 2612.30317 | [PDF](https://arxiv.org/pdf/2612.30317v1)

**作者:** Jinyu Tian `[一作]` `[通讯]` (Beihang University), Jinyu Tian (Beihang University)

**关键词:** `Machine Learning` `Computational Efficiency` `Hyperparameter Search` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了在用于指导十亿参数级配方与架构选择的小规模语言模型预训练实验中，如何将真实性能增益与随机种子噪声区分开来这一问题。作者提出三个依次递进的问题：能否由单次运行估计跨种子方差；多种子运行必须变动哪些随机性来源；以及在何种条件下，少种子代理排名能够可靠地支撑规模化扩展的决策。通过将形式化理论界与四个公开的多种子实验套件及一个受控交叉网格实验相结合，他们发现：在少种子预算下，单次运行内部各检查点之间的离散程度无法保证较高的跨任务相关性；且即使经过线性去趋势处理，其误差棒的偏差在离散准确率与对数困惑度之间仍会发生符号翻转，因而必须采用直接的多种子运行。他们通过双向方差分解与交叉网格实验表明，单一来源变动种子的运行在任何种子数量下都无法识别全来源方差的下界，而跨配方的异方差性排除了方差合并的可能，要求使用捆绑式或交叉式种子并配以配方特定的方差估计。利用这些方差，依赖性感知的 Welch 检验能够区分成对迁移、经认证的优胜者与 top-1 选择；同时，一种无需目标标签的 SNR_sep 指标在单次运行的 8.7B Datablations 目标上以 +0.839 的 Spearman 相关系数、在 DataDecide 上以 +0.813 追踪所观测到的成对迁移，从而将启发式的代理捷径转化为有原则依据的预训练实验方法。

---

## 394. Revisiting Point Cloud Representations Across Heterogeneous Sensors

**arXiv ID:** 2612.30305 | [PDF](https://arxiv.org/pdf/2612.30305v1)

**作者:** Laurenz Reichardt `[一作]` (Mannheim University of Applied Sciences), Oliver Wasenmüller `[通讯]` (Mannheim University of Applied Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Autonomous Driving` `Representation Learning` `Domain Adaptation` `Convolutional Neural Network` `Graph Neural Network` `Point Cloud` `Multimodality` `Benchmark`

本工作以实证方式研究了基于深度学习的三维目标检测中点云数据表示与基础学习算子，涵盖四种传感器类型：双目相机、飞行时间（ToF）相机、激光雷达（LiDAR）以及3+1维毫米波雷达，旨在确定各传感器模态下表现最佳的设计选择，并为解决点云感知中跨传感器域间隙的神经网络架构决策提供可操作的指导。为此，作者构建了一个统一的实验元架构，对模型设计、训练设置和模型容量进行了标准化，并在室内与室外点云数据上对十三种算子变体进行了实验。结果表明，最优的表示方式与算子高度依赖于点云的密度与分布：在稠密的室内环境中，基于均匀立方体体素的稀疏卷积表现最佳；而在稀疏的室外场景中，基于非结构化点云的kNN算子取得最强结果。这些发现构成了对核心点云表示的首次受控跨传感器比较，并为设计能够跨异质感知模态泛化的模型提供了实用指导。

---

## 395. AICC Bench: Do Full-Duplex Assistants Search When Needed and Deliver Correct Answers in Time?

**arXiv ID:** 2612.30293 | [PDF](https://arxiv.org/pdf/2612.30293v1)

**作者:** Sungguk Cha `[一作]` `[通讯]`, Sungguk Cha

**关键词:** `Computation and Language` `Retrieval` `Computational Efficiency` `Retrieval-Augmented Generation` `Text` `Audio` `Benchmark`

本文提出了 AICC Bench，一个全双工对话基准，用于评估语音助手能否作出恰当的检索决策并在可接受的时间范围内给出正确答案。该基准包含 1,092 通脚本化的英语通话，涵盖网页查询和六款软件产品，记录了每个检索决策点上可获得的证据，并依据截止时间对答案进行评分。作者报告称，对于检索历史不同的网页追问场景，在先前结果缺少所需证据时，增加一次检索可使文本阅读器的准确率提升 36 个百分点；而当先前结果已包含所需证据时，提升不足 1 个百分点。尽管如此，所评估的三款全双工助手在超过五分之一的网页问题上，即便证据缺失也跳过了检索。在时间表现方面，将三款助手的回复在两个数据集上汇总后发现，仅有一半的正确答案在问题结束后五秒内到达，而超过四分之三的迟到回复其实在两秒内就已开始输出，这表明延迟发生在回复已经开始之后。该基准因此揭示了额外检索何时能够提升准确率，以及快速回复仍会让呼叫者等待的情况。

---

## 396. Derivative-relaxed Generalized Linear Bandits

**arXiv ID:** 2612.30368 | [PDF](https://arxiv.org/pdf/2612.30368v1)

**作者:** Tianshuo Zheng `[一作]`, Keqin Liu `[通讯]` (Xi'an Jiaotong-Liverpool University)

**关键词:** `Machine Learning` `Optimization` `Sequential`

本文研究了具有非线性奖励响应的序贯决策问题——广义线性赌博机（GLB），重点关注奖励噪声呈重尾分布、且仅假设存在某个 ε∈(0,1] 的有界 (1+ε) 阶矩这一具有挑战性的设定。以往 GLB 分析中的一个标准假设是链接函数的导数具有已知的正下界 κ，这一假设排除了局部平坦的响应，而作者希望放宽该假设。为此，他们提出了 DR-EHM，一种基于扩展 Huber 方法的导数松弛变体，它通过有限差分增量而非逐点导数界来校准其自适应缩放，并进一步通过引入 κ 的另一种定义方式消除了对链接函数可微性的要求。当 κ 确实存在时，DR-EHM 取得了 Õ(d^{3/2} T^{1/(1+ε)}) 量级的近最优遗憾界；即使导数为零，该算法仍保持 Õ(d^{3/2} T^{1−ε/[C(1+ε)]}) 量级的次线性遗憾，其中 C>1 为某个指数，d 为特征维度，T 为时间跨度。该算法保持单遍更新，每轮时间复杂度为 O(d) 且与 T 无关，数值实验结果与理论分析相一致。

---

## 397. Joint learning of observation weights and directional penalties in physics-guided few-shot regression

**arXiv ID:** 2612.30292 | [PDF](https://arxiv.org/pdf/2612.30292v1)

**作者:** Peng Zhao `[一作]`, Hao Yu `[通讯]`

**关键词:** `Machine Learning` `Optimization` `Meta Learning` `Tabular` `Physics Related`

本文研究了物理引导的小样本回归问题——在该问题中，两个具有相同预测误差的观测值可能需要不同的物理修正——并提出了一种神经校准层，它使用固定数量的拟合系数，联合学习每个观测值对拟合应产生的影响程度以及对每个修正方向应施加的惩罚强度。同一校准操作被应用于测量值、预测值和候选修正量，并通过一个正则化重拟合步骤揭示当其他特征发生调整时，各修正的证据在哪里累积或相互抵消；两个子网络通过这些条件响应交换信息，以确定观测权重和方向惩罚，并在被保留的源曲线上进行预测以同时训练这两项决策。在来自六种目标材料的两批磁瞬态数据上，与使用相同候选集的加权残差学习方法相比，联合校准在采用两条校准曲线时将平均相对纹波误差降低了1.73%，采用六条校准曲线时降低了1.37%；当同时允许这两项决策时，按曲线分组计算残差可获得相当的精度。在第三批数据上，在不同预算和频率下使用同一组方向尺度进行训练使误差分别上升了0.04050和0.03361个百分点；经过联合训练后，将最终尺度替换为各预算和频率对应的源均值可保持精度不变，而替换观测权重则会使误差增大。在另一项复合板仿真中，针对接触几何的修正在纳入训练时降低了温度误差，但仅在预测阶段引入时却增大了误差。上述结果支持将这两项分配决策一并学习，并在新任务上分别检验哪些输出需要发生变化。

---

## 398. Can Multi-Agent Systems Synthesize Knowledge through Discussions? Analyzing Argumentative Reasoning in Distributed Knowledge Settings

**arXiv ID:** 2612.30367 | [PDF](https://arxiv.org/pdf/2612.30367v1)

**作者:** Jana Grimm `[一作]` (Center for Information and Language Processing, LMU Munich), Barbara Plank `[通讯]` (Center for Information and Language Processing, LMU Munich)

**关键词:** `Multiagent Systems` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

本文研究了基于语言模型的多智能体系统（MAS）能否在分布式知识情境下通过讨论有效综合知识，弥补了以往评估工作预设每个智能体已掌握完成任务所需全部知识的空白。作者提出了通信博弈（communication games），要求智能体辨别并关联各自所掌握的知识，并通过提示层面的智能体间讨论加以实现。结果表明，拥有分布式知识的MAS并不能稳定达到持有完整知识的单个智能体的表现水平。对生成对话的人工分析显示，MAS在一定程度上已经展开了某种审议过程，例如交换个体信息、论据以及可能的解决方案。为系统检验哪些因素驱动性能，作者将对话子集在受控操纵条件下前向输入；研究发现，只有神谕信息（oracle information）能帮助恢复相对于单个智能体的性能增益，而一般的论辩式推理以及对多样化方案的探索对性能的影响甚微。

---

## 399. Resolving RTA Open Problem #24: LPO and RPO Constraint Satisfiability are Undecidable for Non-Total Precedences

**arXiv ID:** 2612.30337 | [PDF](https://arxiv.org/pdf/2612.30337v1)

**作者:** Jörg Endrullis `[一作]` `[通讯]` (Vrije Universiteit Amsterdam), Jörg Endrullis (Vrije Universiteit Amsterdam)

**关键词:** `Logic in Computer Science` `Review/Survey Paper`

本文解决了由 Jouannaud 于 1991 年提出的 RTA 第 24 号公开问题，该问题询问当函数符号上的优先关系非全序时，词典序路径排序（LPO）和递归路径排序（RPO）约束可满足性的存在性片段是否可判定。已知在全序优先关系下存在性片段是可判定的，但完整的一阶理论在一般情况下仍是不可判定的。作者综述了该问题的起源以及朝着解决该问题所取得进展的历史，并通过证明 LPO 和 RPO 约束的可满足性在非全序优先关系下是不可判定的，从而以否定方式解决了这一公开问题。

---

## 400. EAGLE: Scalable Privacy-Preserving Graph-based Anomaly Detection with Practical Cross-silo Partitioning

**arXiv ID:** 2612.30363 | [PDF](https://arxiv.org/pdf/2612.30363v1)

**作者:** Chenang Li `[一作]` (University of California, Irvine), Zhou Li `[通讯]` (University of California, Irvine)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Computational Efficiency` `Graph Neural Network` `Graph` `Finance Related`

基于图的异常检测（GAD）在金融欺诈检测、网络入侵检测等高风险应用中至关重要，但其中的图数据往往包含敏感的关系模式——例如交易网络和通信拓扑——在传统检测系统处理时存在泄露隐私交互的风险。为解决这些隐私问题，作者提出了EAGLE，一个基于安全多方计算（MPC）构建的端到端隐私保护GAD计算框架。EAGLE提供了类似PyTorch风格的用户友好前端，封装了多种MPC协议，并基于GAD应用中的数据划分进行了优化与泛化以降低开销，同时进一步利用GPU加速来提升性能。全面的实验评估表明，EAGLE能够高效支持多种GAD任务，包括在不同划分设置下的节点分类与边分类的训练与推理；例如，在10个参与方上执行时，针对一个包含1.2万个节点和52万个边的大规模图训练图卷积网络（GCN）进行节点分类，每个epoch仅需略多于一百秒。与CoGNN等已有工作相比，EAGLE展现出显著的效率提升，同时提供了更强的隐私保障并支持更复杂的GAD计算。

---

## 401. ForceWorld: A Force World Simulator with Visual and Force Feedback

**arXiv ID:** 2612.30334 | [PDF](https://arxiv.org/pdf/2612.30334v1)

**作者:** Yefei Chen `[一作]` (Current Robotics), Yichen Zhu `[通讯]` (Current Robotics)

**关键词:** `Robotics` `Robotic Intelligence` `Generation` `Representation Learning` `Transformer` `Diffusion model` `World Model` `Video` `Image` `Multimodality` `Sequential`

许多现有的世界模型以机器人动作作为条件来预测未来的视觉观测，但在富接触操作任务中，不同的物理结果在视觉上可能十分相似，因此力信号对于理解机器人与环境的交互至关重要。为解决这一问题，本文提出了ForceWorld——一个以动作作为条件的世界模拟器，它同时提供视觉与力反馈，用于闭环推演以及力感知策略的评估。ForceWorld构建在预训练的视频扩散Transformer之上，对视频表示和力表示进行联合去噪，以生成多视角RGB观测和外部关节力矩预测；它通过使用时序编码器对逐帧力矩嵌入进行增强，并利用动作输入直接调制力矩去噪过程，从而捕捉不断演化的接触状态。在四项真实世界的富接触操作任务中，与TACO相比，ForceWorld将高负载力矩预测的RMSE降低了26.6%，同时也优于所评估的两种视频预测基线方法。其预测的反馈能够支持分钟级任务时长上的闭环策略推演，且下游策略评估的成功率与真实世界执行的成功率高度相关（Pearson r = 0.956）。

---

## 402. Disentangling Photometric Rendering from Domain Shift in Wireless Capsule Endoscopy Lesion Detection

**arXiv ID:** 2612.30358 | [PDF](https://arxiv.org/pdf/2612.30358v1)

**作者:** Yihao Wen `[一作]` (Taiyuan University of Technology), Jun Zeng `[通讯]` (Chongqing University of Posts and Telecommunications)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Domain Adaptation` `Anomaly Detection` `Data-Centric Learning` `Convolutional Neural Network` `Transformer` `Image` `Biomedical Data` `Benchmark`

本研究考察了光度渲染操作（如颜色校准与对比度增强）对无线胶囊内镜中深度神经网络病灶检测的影响，并通过在SEE-AI数据集上开展涵盖卷积与Transformer检测器的、多随机种子的受控基准实验，将其真实影响从训练—测试域失配中剥离出来。作者系统评估了光度渲染、局部拉普拉斯增强以及数据增强策略，发现在训练与测试条件匹配的情况下，所测试的光度渲染对检测精度影响甚微，仍处于随机种子波动范围之内；而训练与测试之间的跨渲染失配则导致平均精度下降57%–67%。冻结基础模型的探针实验有助于解释这一分离现象：在内镜数据上预训练的EndoViT在各渲染条件下几乎保持不变，受试者工作特征曲线下面积仅有0.005的波动；而通用域的DINOv2虽仍具判别性但稳定性较差，这与检测器层面的分布偏移相符，而非斑块级病灶线索的丢失。在推理时自适应方面，无需重训练的CIELAB分位数对齐优于特征级测试时自适应基线，能将域内精度保持在容差范围内，并在可逆变换上恢复高达0.25的平均精度，但在局部非线性对比度增强下失效；在训练阶段，动态逐轮次的校准流形增强在跨渲染平均精度上比标准的色相-饱和度-明度抖动高出0.10以上，且保持率为0.97，并避免了标准抖动引起的出血检测性能退化。此外，受限的局部细节增强在病灶颜色偏移方面面临严峻的权衡取舍；匹配敏感度评估进一步表明，固定置信度阈值会使跨架构的假阳性排序发生4–6倍的颠倒，凸显了进行架构感知阈值校准的必要性。

---

## 403. Guiding ML Research Agents through Effect Prediction and Observation

**arXiv ID:** 2612.30312 | [PDF](https://arxiv.org/pdf/2612.30312v1)

**作者:** Han Guo `[一作]` (University of California, San Diego), Pengtao Xie `[通讯]` (University of California, San Diego)

**关键词:** `Machine Learning` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

自主机器学习研究智能体通常依赖标量验证分数来指导迭代式代码修改，但此类分数只能揭示性能是否发生变化，而无法揭示某次编辑是否实现了其预期效果，致使智能体无法区分是有缺陷的想法还是校准不当的实现。为解决这一问题，作者提出了 EffectPreconception 框架，该框架将编辑的预期效果与其性能结果分离开来：在执行之前，智能体需明确陈述一项可检验的预测，说明该编辑应引发的可观测行为；当存在领域分解或累积观测支持该预测时，一种结果关系会将此预期效果映射为验证分数的预期变化。执行之后，框架会将实测效果与预测进行比对，并将结果记录在一个持久化的证据账本中，该账本为后续所有提案提供依据，其中包括已被舍弃候选方案的证据。在 Autoresearch、MLE-bench Lite 和 PostTrainBench 上的评估表明，在使用 Sonnet 5 运行 Autoresearch 的三次实验中，EffectPreconception 将平均最佳验证比特/字节从 0.9501 降至 0.9404；在将 Opus 5 应用于 MLEvolve 时，它将 MLE-bench Lite 上的平均金牌率从 56.1% 提升至 65.2%。作者据此得出结论：在验证性能之外同时评估有针对性的结构性效果，相比仅依赖分数反馈或直接预测分数，能为自主研究智能体提供更实质性的指导。

---

## 404. Multi-Agent Tsallis Actor-Critic for Autonomous Vehicle Fleet Coordination on Road Graph Networks

**arXiv ID:** 2612.30298 | [PDF](https://arxiv.org/pdf/2612.30298v1)

**作者:** Geunje Cheon `[一作]` (Seoul National University), Songhwai Oh `[通讯]` (Seoul National University)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Computational Efficiency` `Robotic Intelligence` `Graph Neural Network` `Transformer` `Reinforcement Learning` `Agentic AI` `Graph`

本文提出了多车辆道路图递送问题，旨在利用自动驾驶车辆编队解决实时递送任务，并提出了一种多智能体强化学习（MARL）框架，该框架利用道路图表征来刻画城市路网特性。该方法引入了基于注意力机制的状态编码器，能够有效编码道路网络结构与包裹信息，并采用改进的多智能体Tsallis演员-评论家（MATAC）算法，通过设计个性化奖励来激励车辆间的协同路径规划行为，以协同最小化递送完工时间为目标。在多个基准地图上的实验结果表明，与启发式方法相比，该算法显著降低了完工时间，同时推理速度远快于精确优化方法且解的质量具有竞争力，突出了该方法在涉及自动驾驶车辆的大规模实时递送场景中的适用性。

---

## 405. PathDense: Dense Morphological Representation Learning for Histopathology Foundation Models

**arXiv ID:** 2612.30310 | [PDF](https://arxiv.org/pdf/2612.30310v1)

**作者:** Yiyan Luo `[一作]` (Tsinghua University), Yonghong He `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Classification` `Representation Learning` `Knowledge Distillation` `Transformer` `Contrastive Learning` `Image` `Biomedical Data` `Benchmark`

病理学基础模型在计算病理学的感兴趣区域（ROI）级和全切片图像（WSI）级语义任务上已展现出强大的可迁移性，但作者发现存在一种"密集形态学鸿沟"：强大的全局表征并不必然转化为密集组织病理学任务上的优异性能，而这类任务需要保留局部结构、组织边界和空间排布的细粒度形态学特征。为解决这一问题，作者提出了PathDense——一种面向密集任务的病理学基础编码器，采用了patch-size-8的token化、token角色专门化、以及带patch尺寸感知重叠加权对齐的跨patch尺寸蒸馏，并配合平衡摘要损失和基于EMA的空间一致性约束。在18个组织病理学分割数据集上的评估表明，PathDense的密集迁移平均性能优于采用更粗token网格的主流病理学基础模型，并进一步超越了现有的patch-size-8基线，这说明其优势不仅源于更密集的token化，还得益于更优的密集表征学习。该模型在ROI级分类和所评估的WSI级预测任务上仍保持竞争力，消融实验证实细粒度token化、token角色专门化、空间对齐、平衡摘要损失以及基于EMA的空间一致性共同促成了密集迁移性能的提升。总体而言，结果表明面向密集任务的预训练能够增强分割迁移能力，同时在传统病理学表征任务上保持有竞争力的性能。

---

## 406. Patch-Bench: Evaluating Data and Privilege Minimization in Skill-Using Agents

**arXiv ID:** 2612.30302 | [PDF](https://arxiv.org/pdf/2612.30302v1)

**作者:** Haoran Li `[一作]` (Hong Kong University of Science and Technology), Yangqiu Song `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Cryptography and Security` `Safty and Privacy` `AI Code Assistant` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Text` `Benchmark`

智能体技能编码了领域知识与操作流程，有助于智能体泛化到陌生任务，但智能体在真实环境中执行这些技能时，可能访问敏感数据或调用当前任务并不需要的系统权限。现有的智能体编码基准仅评估任务完成成功率，并未评估智能体是否仅使用完成任务所需的最小数据与最小权限。为填补这一空白，作者提出了 Workflow Analyzer，一种用于识别技能条件化编码智能体中潜在隐私与安全漏洞的方法，并通过迭代式任务演化对现有任务进行修补，以捕获这些被忽视的风险。基于该方法，作者构建了 Patch-Bench，这是一个包含 100 个合成编码任务的基准，这些任务由现有技能使用任务改造而来，带有功能上无害但与安全相关的权限最小化要求，其中识别出的风险被转化为可复现、可验证的测试。每个任务均在 Docker 环境中评估，并配备独立的效用验证器与安全验证器，从而将任务胜任能力与最小权限执行区分开来。在 Patch-Bench 上的全面评估表明，现有的良性技能使用智能体可能无意中请求超出任务范围的数据访问与权限，且功能上的成功并不能保证智能体在执行过程中遵守数据访问与权限边界。

---

## 407. Real-time structural response reconstruction via window cached attention and structured state-space layer

**arXiv ID:** 2612.30291 | [PDF](https://arxiv.org/pdf/2612.30291v1)

**作者:** Zian Deng `[一作]` (Beijing Institute of Technology), Haikuo Liu `[通讯]` (Beijing Institute of Technology)

**关键词:** `Machine Learning` `Computational Efficiency` `Anomaly Detection` `Transformer` `Time Series` `Sequential`

本文针对实时结构响应重建这一挑战展开研究，指出已有的深度学习方法通常依赖滑动窗口策略处理流式测量数据，由此引入计算冗余和延迟，难以满足实时性要求。作者提出了WincaS4，一种将新颖的窗口缓存注意力机制与结构化状态空间（S4）模型相融合的神经网络；其中窗口缓存注意力机制维护一个增量更新的键值缓存，可实现逐步处理，从而减少针对历史测量数据的重复计算。在仿真数据集与实验数据集上的评估结果表明，WincaS4在取得更优重建精度的同时，将平均推理延迟降低至0.003秒，从而在采样率高达90 Hz的条件下仍能满足实时性约束。作者认为，WincaS4有望成为实时结构健康监测及其他延迟敏感应用的一种有效解决方案。

---

## 408. Reveris: Adaptive Reference Conditioning for Few-Step Visual Effect Transfer

**arXiv ID:** 2612.30295 | [PDF](https://arxiv.org/pdf/2612.30295v1)

**作者:** Jiayang Xu `[一作]` (Zhejiang University), Zhou Zhao `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Image Translation` `Knowledge Distillation` `Computational Efficiency` `Data-Centric Learning` `Diffusion model` `Video` `Image` `Text`

Reveris 针对从参考视频中进行忠实视觉特效迁移这一挑战展开研究——在该挑战中，目标视觉特效与参考视频中的主体、场景等特定内容相互纠缠。该方法采用四阶段训练框架，包括参考适配、调制校准、多源引导和少步蒸馏，并在统一的图像到视频骨干网络中运行。在适配阶段，将干净参考视频的时间变化信息与基于描述文本的内容匹配以及基于目标条件的调制相结合，从而将特效从参考特定内容中解耦出来，并使其适配新的主体与场景；多源无分类器引导则协调目标条件与参考条件，所得的引导行为通过分布匹配被蒸馏为四步生成器。为支持训练，作者构建了一个经过筛选的数据集，包含 49,194 段视频，涵盖 13 个类别下的 350 种特效类型。实验结果表明该方法具有强大的整体迁移性能，在特效保真度、源内容保持以及视觉质量方面均取得了一致的提升。

---

## 409. Learning from Last-Mile Failures in Fine-Grained Robotic Manipulation

**arXiv ID:** 2612.30370 | [PDF](https://arxiv.org/pdf/2612.30370v1)

**作者:** Yanzhe Chen `[一作]` (National University of Singapore), Mike Zheng Shou `[通讯]` (National University of Singapore)

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Contrastive Learning` `World Model` `Diffusion model` `Sequential` `Multimodality`

细粒度机器人操作对容差要求极高，因此真实机器人数据采集必然产生大量失败试验，而标准做法要么将其丢弃，要么压缩为标量奖励、偏好或优势信号。作者则将全部试验视为一份关于任务如何被执行的全局记录，以成功作为由任务容差界定的标签，并观察到多数失败在性质上属于"最后一公里"型——即成功复现了有效动作，仅在接触决定结果的节点处发生偏离。这一结构使轨迹级的结果标签能够充当精确的校正信号：论文表明，任何作用于成功、失败与空条件预测之上的双权重引导规则（包括现有的吸引型、排斥型和双分支规则）都沿着单一的对比方向起作用，仅在增益上有所不同；并且只要可测量的脚手架比率（scaffold ratio）低于一——正如最后一公里失败的情形——该方向便与任务关键的校正方向一致，从而无需步级标注即可定位误差。基于此分析，作者提出 CALM（在最后一公里处进行对比），该方法用结果词元训练一个世界动作模型，并施加对比去噪引导，使动作向成功方向吸引、从失败方向排斥。在六项真实机器人任务上，CALM 相比标准基线将平均成功率提升 12.8 个百分点，且在每一项任务上均有增益；但当脚手架外失败使脚手架比率超过一时，这一优势便消失，与理论有效性条件相符。

---

## 410. AutoIR: Auto Research for Image Restoration with LLM Agents

**arXiv ID:** 2612.30322 | [PDF](https://arxiv.org/pdf/2612.30322v1)

**作者:** Zheyuan Li `[一作]` (University of Macau), Jiantao Zhou `[通讯]` (University of Macau)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Neural Architecture Search` `Hyperparameter Search` `Large Language Model` `Agentic AI` `Image`

本文针对现有图像复原研究依赖人工驱动范式所面临的挑战展开研究，该范式需要针对每个场景投入大量专业知识来刻画退化特征、设计专用网络架构并反复调优模型，因而难以在多样化的退化场景中实现规模化应用。作者提出了AutoIR，作为图像复原领域"自动研究"（Auto Research）范式的首个实例化方案，能够在极少人工干预下实现自主闭环工作流。该框架包含三个关键组成部分：退化表征（Degradation Characterization, DC），用于识别并刻画目标退化；复原器特化（Restorer Specialization, RS），用于构建针对特定退化的复原模型；以及闭环优化（Closed-loop Refinement, CR），通过自主反馈回路迭代提升退化感知与复原模型的性能。作者将AutoIR定位为整个研究流程的整体性自动化，并将其与一体化图像复原、神经架构搜索以及智能体式模型组合等现有方法进行对比，指出这些方法仅能减少流程中特定环节的人力投入，而无法实现完整的闭环工作流自动化。

---

## 411. xFract: An Agent-Driven Approach for Detecting Pathological Fractures in Paediatric Radiology Reports

**arXiv ID:** 2612.30330 | [PDF](https://arxiv.org/pdf/2612.30330v1)

**作者:** Sebin Sabu `[一作]` (Great Ormond Street Hospital for Children NHS Foundation Trust), Pavithra Rajendran `[通讯]` (Great Ormond Street Hospital for Children NHS Foundation Trust)

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Chain-of-Thought` `Text` `Biomedical Data` `Electronic Health Records`

本文聚焦于持续监测罕见患者安全事件（如住院病理性骨折）这一难题，该任务传统上依赖于对自由文本放射报告的人工审核。在伦敦大奥蒙德街医院，标准不良事件报告制度历来低估了真实骨折发生率，而严重的类别不平衡（患病率仅4%）使常规监督学习方法难以奏效。作者提出了xFract——一套在该医院开展试点的智能体（Agentic AI）系统，能够自主从非结构化的儿科放射学报告中识别住院骨折，并配有面向临床医生的交互界面，展示证据、临床推理过程及疑似骨折结果，供临床医生与质量改进团队人工复核与批准。在试点期间，该系统将医生每月验证数据的时间从约三天缩短至一小时，同时保持了统计过程控制所需的数据完整性水平。作者还发布了一个交互式演示应用，采用合成的儿科放射学报告并复刻了临床医生界面，用户可借此探索智能体驱动的推理链、基于自然语言推理（NLI）的安全护栏以及人在回路验证机制，从而将该方法定位为一种可推广的、用于释放非结构化临床数据价值以推动医疗质量改进的通用途径。

---

## 412. Towards Faithful Benchmarking for On-the-Fly Category Discovery: Semantic Preservation, Online Dynamics and Temporal Auditability

**arXiv ID:** 2612.30332 | [PDF](https://arxiv.org/pdf/2612.30332v1)

**作者:** Bohan Zhang `[一作]` (China Agricultural University), Yanan Wu `[通讯]` (China Agricultural University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Anomaly Detection` `Representation Learning` `Data-Centric Learning` `Vision Language Model` `Image` `Sequential` `Benchmark`

本文研究了在线类别发现（On-the-Fly Category Discovery, OCD）问题，即模型需在持续到达的测试流中识别已知类的同时发现新类别。作者指出，现有评测协议沿用了新类发现（NCD）与广义类别发现（GCD）中的匈牙利排列不变匹配方式，将已知类输出与新聚类视为同等可重标注的对象。作者认为，这种事后重标注会重新解释已作出的已知类判定、削弱对已知类误判为未知类错误的惩罚，并掩盖发现边界处的失效，而仅依赖端点得分也无法体现 OCD 的序列特性。为解决这些问题，作者提出了一种基于 AAUC 的在线评测协议，该协议保留已知类输出的身份标识，仅将匈牙利匹配限制在匿名的新聚类上，通过基于并集的评测方式惩罚漏检与误检，并使用 AAUC-H 在整个数据流上度量性能。对六种代表性方法在七个基准上进行配对重评测后，其排名发生了显著变化，并暴露出此前被忽视的问题，包括边界坍塌、类别碎片化、过度合并以及在线性能退化。此外，为缓解测试类别与视觉-语言预训练数据重叠的疑虑，作者构建了 BYD-NEV-OCD-2023，这是一个细粒度的车辆类别基准，收录了在广泛使用的预训练骨干网络发布之后才出现的车型类别，并通过自动筛选、去重以及多轮人工核验完成构建。

---

## 413. The Evaluator Within: Uncovering Emergent Self-Evaluation in Embodied Models

**arXiv ID:** 2612.30320 | [PDF](https://arxiv.org/pdf/2612.30320v1)

**作者:** Yongkang Deng `[一作]` (University of the Chinese Academy of Sciences), Weijian Deng `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Explainability and Interpretability` `Transformer` `Vision-Language-Action Model` `Diffusion model` `Flow-based Model` `Multimodality` `Sequential` `Benchmark`

本文研究了具身模型通过其所生成的动作能在多大程度上揭示自身的执行可靠性，并质疑传统的评分方法是否低估了内在自我评估的能力。作者在自回归式以及基于扩散或流式的具身模型上进行了实证性再评估，考察了令牌选择、动作预测对齐、归一化以及时序聚合等设计选择如何影响两类内在信号：动作令牌置信度，以及相邻动作块之间的一致性。他们发现，这些设计选择会显著改变上述信号区分成功执行与失败执行的能力。在此分析的基础上，作者构建了简单的评分方法，将动作生成过程中已产生的输出转化为执行层面的评分，无需训练辅助检测器、采集额外动作样本或进行带标注的目标任务校准。在 LIBERO-Reflect 和 LIBERO-Plus 上的实验，并辅以真实世界操作实验，表明内在自我评估的表现可以优于传统评分方法所显示的水平。

---

## 414. Solving 3D Brain MRI Tasks Out of the Box with a Frozen Multimodal Language Model

**arXiv ID:** 2612.30321 | [PDF](https://arxiv.org/pdf/2612.30321v1)

**作者:** Shuting Xu `[一作]` (Fudan University), Zeju Li `[通讯]` (Fudan University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Image` `Multimodality` `Biomedical Data` `Magnetic Resonance Imaging` `Benchmark`

本文表明，诸如GPT这类冻结的通用多模态语言模型无需任何任务特定训练、标注样本或外部医学预测器，即可解决三维脑部MRI的分割与分类任务。该方法向模型提供一个三维体数据和置于离线沙箱中的Python解释器，使其能够查看二维切片、编写并执行经典的三维图像处理代码，并对输出进行可视化验证，从而在测试阶段有效合成针对具体病例的分析程序。在九个公开脑部MRI基准上，这种零样本方法在多数任务上与四个三维MRI基础模型及有监督基线相当或更优，并且能自然适配一个缺乏增强扫描的外部术后胶质瘤队列——在该队列上固定的多序列网络性能会退化。对生成程序与错误的分析显示，即使目标区域被准确定位，细粒度的子区域分类仍可能具有挑战性，这促使作者设计了一个简单的自适应控制器，在保留对困难扫描的错误恢复能力的同时大幅降低推理开销。作者将这些发现定位为医学图像分析的一种替代范式：通用模型按需重访经典图像处理，而非为每个新任务都要求专门的可判别网络，并已公开发布代码。

---

## 415. Do 3D Molecular Samplers Need a Neural Network Output at Every Step?

**arXiv ID:** 2612.30296 | [PDF](https://arxiv.org/pdf/2612.30296v1)

**作者:** Xudong Xu `[一作]`, Bo Yan `[通讯]`

**关键词:** `Artificial Intelligence` `Generation` `Computational Efficiency` `Drug Discovery` `Diffusion model` `Flow-based Model` `Graph` `Biomedical Data`

从预训练的三维分子扩散模型与流匹配模型中采样，通常需要在每个采样步都进行一次全新的神经网络评估，这使得低成本的状态更新与高成本的模型计算以相同频率耦合在一起。受多速率积分方法的启发，本文研究了能否将新输出的计算与状态更新安排在不同的速率下进行，并提出了Fresh-or-Hold（FoH）——一种无需训练的推理方法，它通过选取一个固定的采样步子集来计算新的模型输出，而在其余采样步中复用最近一次的输出，从而将这两种操作解耦，且无需重新训练或修改模型架构与更新规则。在五种分子生成器上，FoH在QM9上将新输出计算量减少了24.0%–66.8%，在GEOM-Drugs上减少了22.6%–60.0%，而相应的主要分子质量指标的平均绝对变化仅为0.52个百分点。FoH与GAGA结合时还能带来额外的效率提升，表明它构成了加速三维分子生成的一个互补维度。

---

## 416. Numerical Sensitivities for Supersonic Flows Around Blunt Bodies

**arXiv ID:** 2612.30372 | [PDF](https://arxiv.org/pdf/2612.30372v1)

**作者:** Alexander Fleming `[一作]` (RWTH Aachen University), Wolfgang Schröder `[通讯]` (RWTH Aachen University)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Ordinary Differential Equation` `Physics Related`

本工作延续了对双曲型偏微分方程解的参数敏感度进行算法微分框架的开发，其中一项关键挑战在于：即使初始数据光滑，解仍可能产生激波，从而致使将算法微分直接套用于数值求解器的朴素做法失效。对于准一维双曲型偏微分方程，这一困难此前已通过应用广义切向量微积分得到解决，该方法显式地纳入了激波位置及其对参数的依赖关系。作者将这些方法推广到由无黏欧拉方程控制的完全二维定常流动，并证明所计算得到的敏感度呈现出预期的二阶精度。为确立该方法与求解器无关，作者将广义切向量的计算分别与一个简单求解器和一个最先进的有限体积求解器相结合，在不同实现中均得到了一致的结果。

---

## 417. Learning Occlusion-Aware Driving with Self-Play: Seeing Less Does Not Teach More

**arXiv ID:** 2612.30369 | [PDF](https://arxiv.org/pdf/2612.30369v1)

**作者:** Anna Rothenhaeusler `[一作]` (University of Freiburg), Joschka Boedecker `[通讯]` (University of Freiburg)

**关键词:** `Robotics` `Autonomous Driving` `Reinforcement Learning from Human Feedback` `Safty and Privacy` `Reinforcement Learning` `Image` `Benchmark`

本文研究了在自博弈强化学习训练中限制可见范围，是否足以让自动驾驶策略在几何遮挡导致的部分可观测条件下学会安全行为。作者利用 Waymo Open Motion Dataset 场景和 PufferDrive 模拟器，分别在有无遮挡观测、以及有无"幻影车辆"（在自车视野之外按脚本生成、沿车道驶向自车的车辆）的条件下训练策略。在标准验证场景上，训练时限制可见范围对性能几乎没有影响，然而同样的策略在涉及隐藏冲突的左转场景和停放车辆场景中却高达 40% 的情况下发生碰撞，且训练时遮挡观测并不能消除这些失败。相比之下，在训练中人为注入幻影车辆能够持续减少此类碰撞，即使周围交通流并非由同一策略控制时依然有效，而运动学模型的选择对处理遮挡问题同样重要。作者据此得出结论：汇总性的基准指标可能高估了对遮挡的鲁棒性，要在部分可观测条件下实现安全驾驶，必须让策略接触到具有实际后果的隐藏交互场景，而不仅仅是限制其可见范围。

---

## 418. LCPO: Towards Addressing Reward Degeneration in Direct Preference Optimization

**arXiv ID:** 2612.30352 | [PDF](https://arxiv.org/pdf/2612.30352v1)

**作者:** Chen Yang `[一作]` (Amap, Alibaba Group), Yue Liu `[通讯]` (Amap, Alibaba Group)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

直接偏好优化（DPO）及其各类变体被广泛用于大语言模型的偏好对齐，但已知其在训练过程中会出现奖励退化现象，即优选响应与非优选响应的隐式奖励均漂移至极端负值区域。本文从奖励间隔（reward margin）与奖励水平（reward level）两个视角对该现象进行分析，表明DPO会扩大奖励间隔，但在奖励水平方向上未提供任何下界约束，因此一旦优化进入低水平区域，原始DPO便缺乏恢复奖励水平的内在机制。作者进一步指出，成对偏好数据无法辨识奖励的绝对取值，这意味着要纠正奖励退化必然需要引入额外的先验，从而促使作者将退化纠正形式化为一个先验设计问题。文中提出了此类先验的三条设计原则：水平激活（level-active）、目标保持（target-preserving）与免校准（calibration-free）。在这些原则的指导下，作者提出了水平约束偏好优化（LCPO），这是一种简洁而通用的解决方案，通过在被选响应与非被选响应的奖励之间施加关系约束来抵消奖励水平的坍塌。在具有代表性的基准测试上的实验结果表明，LCPO能够有效缓解奖励退化，并持续优于现有基线方法。

---

## 419. Image2MUA: Generative Modeling of Trial-Level Macaque MUA with Area Structured Visual Expert Routing

**arXiv ID:** 2612.30364 | [PDF](https://arxiv.org/pdf/2612.30364v1)

**作者:** Yifei Jiang `[一作]` (SiClink), Fei He `[通讯]` (SiClink)

**关键词:** `Artificial Intelligence` `Generation` `Data Synthesis` `Representation Learning` `Transformer` `Mixture of Experts` `Rectified Flow` `Flow-based Model` `Image` `Biomedical Data`

Image2MUA是一种条件化修正流（rectified flow）模型，能够从每张训练图像的单次记录响应出发，联合生成猕猴初级视皮层（V1）、视觉区V4和颞下皮层（IT）的多单元活动（MUA）。该模型采用群体自注意力机制来刻画试次间协同变异性，并使用一种分解式视觉专家路由机制，将通道特异性偏好与依赖图像的调节相结合，从而为每个记录通道混合视觉表征。在两只猕猴上的评估表明，所生成的响应能够再现边际试次分布、归一化的跨通道共波动模式以及平均协方差和依赖图像的协方差，其平均性能优于所评估的确定性编码基线。与采用相同视觉与路由主干的确定性回归、高斯输出模型和扩散模型相比，Image2MUA在平均预测精度、边际分布保真度和平均协方差估计方面均有提升，且在所测试的各种路由设置中，通道与图像路由对刺激特异性协方差的匹配最为接近。值得注意的是，该模型发现了V1、V4和IT之间截然不同且高度可复现的视觉特征偏好，即使移除显式的皮层区域嵌入，这种区域特异性的组织结构依然存在，这表明路由机制本身即编码了视觉表征与皮层区域之间的系统性对应关系。

---

## 420. FedTASC: Global VLM Calibration and Tail-Aware Sampling for One-Shot Federated Active Learning

**arXiv ID:** 2612.30350 | [PDF](https://arxiv.org/pdf/2612.30350v1)

**作者:** Lei Cui `[一作]` (ShanghaiTech University), Lixiang Lian `[通讯]` (ShanghaiTech University)

**关键词:** `Artificial Intelligence` `Classification` `Federated Learning` `Data-Centric Learning` `Transformer` `Vision Language Model` `Image` `Multimodality`

联邦主动学习（FAL）旨在通过在不共享客户端原始数据的情况下选择信息量大的样本以降低标注成本，但当全局长尾类别分布与客户端局部异构性同时存在时，样本选择尤为困难，尤其是在一次性冷启动场景下，既无初始标签也无已训练的任务分类器来指导选择。为解决这一问题，作者提出了FedTASC，这是一个由视觉语言模型（VLM）辅助的一次性联邦主动学习框架，它利用冻结的视觉语言模型生成初始预测，并在各客户端间聚合类别级置信度统计量，通过全局校准来缓解VLM的预测偏差。基于这些校准后的预测，FedTASC估计全局类别分布，并联合利用全局类别稀有度与客户端局部专属性来分配标注预算，优先标注全局稀有但在局部集中的类别，随后在每个伪标签类别内选取代表性样本进行一次性标注。在四个数据集上的实验表明，FedTASC在保持较强整体性能的同时，将尾部类别准确率提升了高达17.26个百分点；消融研究进一步验证了全局VLM校准与尾部感知采样在提升伪标签可靠性、分布估计和分类性能方面的各自贡献。

---

## 421. Semantic Compass: Directional Self-Check Test-Time Scaling for Prompt-Faithful Image Generation

**arXiv ID:** 2612.30338 | [PDF](https://arxiv.org/pdf/2612.30338v1)

**作者:** Yu Zhang `[一作]` (Nanyang Technological University), Changwei Wang `[通讯]` (Tongji University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Transformer` `Prompt Engineering` `Diffusion model` `Contrastive Learning` `Image` `Text` `Multimodality`

统一多模态扩散模型（UMDMs）发展迅速，但其图像生成仍难以保持对提示词语义的忠实性。现有的面向UMDM的测试时扩展（TTS）方法所返回的验证反馈要么是一个分数（只能对候选结果进行排序），要么是一个改写后的提示词（存在语义漂移风险且缺乏强度控制）。为解决这一问题，本文提出了Semantic Compass——一种自检式TTS框架，它将反馈表示为条件空间中的一个方向。Semantic Compass利用UMDM的理解分支来检查解码得到的中间图像与原始提示词之间语义属性的一致性，进而基于不一致的属性构造一个描述图像实际内容的对比提示词。原始提示词与对比提示词在条件空间中的差异产生语义属性残差，该残差经过缩放后注入到下一次生成的早期时间步中，从而在保持原始提示词不变的前提下提供具有可调强度的针对性修正。大量实验与分析验证了Semantic Compass的有效性与高效性。

---

## 422. LR-Bench: Diagnosing and Mitigating Left-Right Confusion in MLLMs for Human-Centric Spatial Understanding

**arXiv ID:** 2612.30357 | [PDF](https://arxiv.org/pdf/2612.30357v1)

**作者:** Jiahang Zhang `[一作]` (Wangxuan Institute of Computer Technology, Peking University), Jiaying Liu `[通讯]` (Wangxuan Institute of Computer Technology, Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Pose Estimation` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Vision Language Model` `Image` `Video` `Text` `Multimodality` `Mesh` `Benchmark`

本文研究多模态大语言模型（MLLM）中以主体为中心的左右（LR）判别问题，即从人物自身参照系而非屏幕坐标出发判断哪只手是其左手的能力。作者发现当前MLLM在此任务上存在系统性失败：多数开源模型的得分接近随机水平，且对大多数镜像样本对而言，输入经水平翻转后模型预测保持不变，表明其错误具有结构性而非随机性。为诊断该失败，作者提出了LR-Bench基准，包含8,048个人工标注的二元问答对，覆盖2,942张真实场景图像和1,809个视频片段，涉及外观、动作与姿态、空间关系以及时序动态等类别，并采用二元准确率、镜像对一致性得分以及基于LLM评判的描述生成协议进行评估。作为缓解策略，作者提出空间潜在提示（Spatial Latent Prompt, SLP）——一个插件式模块，通过可学习的部件嵌入和人物相对位置通道，将由现成网格恢复模型获得的输入派生人体结构先验（即网格派生部件图）注入到冻结的视觉token中。在可训练参数少于0.1M且主干网络冻结的情况下，SLP使三种MLLM主干网络在图像上提升36.9–48.7分、在视频上提升27.9–35.8分，明显优于在相同数据上进行的全参数监督微调和LoRA训练，表明性能增益源于结构先验的表示与注入方式，而不仅仅来自域内监督。

---

## 423. Uninterrupted Retrievals: Depleting Resources in Retrieval-Augmented Generation

**arXiv ID:** 2612.30341 | [PDF](https://arxiv.org/pdf/2612.30341v1)

**作者:** Ziyang Wang `[一作]` (Institute of Information Engineering, Chinese Academy of Sciences), Limin Sun `[通讯]` (Institute of Information Engineering, Chinese Academy of Sciences)

**关键词:** `Cryptography and Security` `Retrieval` `Safty and Privacy` `Adversarial Attack` `Computational Efficiency` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

本文研究了迭代式检索增强生成（RAG）系统对资源耗尽攻击的脆弱性，该脆弱性源于其设计选择——依赖模型生成的输出来决定何时终止检索。作者提出了强制迭代状态攻击（FISA），其中仅使用查询的攻击者诱导模型拒绝发出终止信号，从而将单次请求扩展为数十次检索往返和模型调用。传统的速率限制对此类攻击无效，因为它限制的是请求频率而非单次请求所执行的计算工作量。两种表面形式变体FISA-SD和FISA-GSD通过扰乱终止信号的解析，使检索步数增加最多4.04倍，服务端延迟增加最多3.85倍。作者揭示，根本性的脆弱性在于将终止决策权交给模型，而非输出解析的脆弱性，因此仅靠语法约束解码无法消除该问题。除资源耗尽之外，符合模式规范的决策向量变体（FISA-DV）在九种配置中的七种下阻止了问题的回答，而表面形式变体抑制了79%至99%的回答，同时所需的检索步数少于正常请求，从而规避了基于成本的防御机制。为应对这些威胁，作者提出了语义熵防护机制，该机制监控语义层面的进展而非输出格式或资源消耗；它消除了65.78%的攻击引发的额外开销，平均每步处理成本为4.26毫秒，误报率为0.35%。本文得出结论：保障迭代式RAG服务的安全需要监控每个请求是否取得了实质性进展，而不仅仅是限制其资源消耗。

---

## 424. ML-Supported Graphical Continuous Monitoring System for Split Cloud Computing Infrastructure

**arXiv ID:** 2612.30287 | [PDF](https://arxiv.org/pdf/2612.30287v1)

**作者:** Ingo Friese `[一作]` (Deutsche Telekom AG), Hans D. Schotten `[通讯]` (German Research Center for Artificial Intelligence)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Anomaly Detection` `Explainability and Interpretability` `Graph` `Time Series`

随着6G网络架构引入拆分计算等新型服务与功能，精确掌握潜在云环境的状态变得至关重要。本文提出了一种由机器学习（ML）支持的持续监控服务，专为复杂拆分云计算基础设施的运行而设计。该服务定期采集指标数据，并生成图形化表示，既可由人工评估，也可由ML支持的服务进行评估，从而提高基于人工智能的决策的可追溯性。本文涵盖了图形化表示的特征、指标数据采集面临的挑战，以及ML服务及其模型的详细信息，并简要介绍了历史数据和激活图等功能。

---

## 425. What Kinds of LinkedIn Posts Get More Reactions? The Person, the Post and the Team at B2B Companies

**arXiv ID:** 2612.30300 | [PDF](https://arxiv.org/pdf/2612.30300v1)

**作者:** Sky Yang `[一作]` `[通讯]` (Imagine AI), Sky Yang (Imagine AI)

**关键词:** `Social and Information Networks` `Classification` `Large Language Model` `Text` `Image` `Tabular`

本研究考察在控制账号层面差异后，B2B企业 LinkedIn 发帖中的哪些模式与更高的互动量相关，分析了2025年和2026年约2,300位发布者（每人在近600家被筛选出的B2B企业、以科技初创公司为主）所发布的约91,000条帖子。作者做出两项主要贡献。第一，就互动量预测而言，一个账号的其他帖子对该帖互动量的预测力远优于所有被测量的帖子层面特征之和——包括形式、主题和长度——这提示"谁在发帖"比"帖子如何组织"更重要，不过作者并未检验措辞本身。第二，账号内部比较显示，带图片的帖子获得的互动量高于纯文本帖子，纯文本帖子又高于带链接预览的帖子；较长的帖子往往获得更多互动；被AI标注为庆祝、招聘消息或个人故事的帖子，其互动量高于被标注为行业洞察的帖子。互动量随发帖日或发帖时段的变化很小；当同一家公司的某位被追踪同事在一天内发帖时，也未发现明显差异。在每周发布2条或3条帖子的周里，个人单条帖子的平均互动量往往低于仅发1条的周，但总互动量更高。作者指出了若干重要局限：无法获取浏览量或曝光量数据，未开展实验，研究结果纯属观察性关联而非因果效应。此外，互动量最高的前10%帖子中约有62%来自通常互动量最高的那10%的账号，这进一步说明账号层面因素占据主导地位，因而在不考虑背后账号的情况下照搬热门帖子形式可能产生误导。作者还更正了此前博客中公布的10月数据，该数据高估了图片的优势。

---

## 426. Written Under Policy, Executed Later: Tool-Written Files and What It Takes to Stop Them

**arXiv ID:** 2612.30297 | [PDF](https://arxiv.org/pdf/2612.30297v1)

**作者:** Xuechun Luo `[一作]`, Weicheng Wang `[通讯]`

**关键词:** `Cryptography and Security` `Safty and Privacy` `AI Code Assistant` `Agentic AI`

本文研究了"先写后执行式连接"（write-then-execute join）这一安全缺口：编码智能体的工具服务器被限制在项目目录内，却写入了构建脚本、生成的模块或 Git 钩子等文件，而这些文件随后由开发者执行；由于每一步单独看来都是被允许的，因此约束机制检测不到任何违规。作者指出，尽管已有多种防御手段，但尚无人在涉及智能体所写文件与开发者执行之间合法交接的工作负载上对其进行过度量。他们在真实智能体的任务中追踪了这种连接，并在此类工作负载及真实代码仓库上评估了已部署的、研究原型中的以及开发者工具类的防御方案。研究结果表明：在没有发布（release）步骤的情况下，所测试的每一种配置要么放行了恶意载荷，要么破坏了合法交接；而在有发布步骤的情况下，所尝试的每一种发布策略要么放行了隐藏在交接所需文件中的载荷，要么拒绝了这些文件从而将其破坏。相比之下，对开发者的消费命令加以约束，能够在不牺牲那些无需环境权限的交接的前提下，阻止仅开发者可知的机密信息与端点抵达载荷；不过载荷仍会执行，且由于被限制在交接写入的位置写入，只能修改该位置的文件。本文的贡献在于：对这一连接进行了度量，给出了包含合法交接场景的对比评估，并分析了发布机制究竟需要什么。

---

## 427. GraftGS: Grafting Gaussians by Shape Inheritance and Color Harmonization for 3D Scene Inpainting

**arXiv ID:** 2612.30480 | [PDF](https://arxiv.org/pdf/2612.30480v1)

**作者:** Ming Yang `[一作]` (Northwestern Polytechnical University), Shan Gao `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Generation` `Optimization` `Gaussian Splatting` `Image` `Graph`

三维场景补全任务需要将补全的背景与周围几何结构和外观相融合，然而欠约束的高斯容易产生漂浮伪影，局部暗斑则会破坏外观连续性，而直接的颜色平滑又可能抑制纹理对比度。GraftGS 基于"同一局部表面上的高斯共享形状但不共享颜色"这一洞察来应对上述挑战。该方法引入了形状继承（Shape Inheritance）机制，将形状先验从兼容的保留高斯迁移过来，以实现受约束的几何自适应；同时引入颜色协调（Color Harmonization）机制，在保持几何固定的前提下，沿表面图对加性颜色增量进行协调。光度监督与参考细节监督共同引导亮度校正和纹理拟合，而对增量进行正则化则避免了对已有纹理颜色的直接平滑。优化后的高斯支持原生新视角渲染，无需图像后处理。在 Inpaint360 和 360-USID 数据集上的实验表明，GraftGS 能够生成几何连贯且颜色协调的补全结果。

---

## 428. Predictive Auxiliary Objective for Payload-Adaptive Multi-Motion Humanoid Balancing

**arXiv ID:** 2612.30428 | [PDF](https://arxiv.org/pdf/2612.30428v1)

**作者:** Maciej Stępień `[一作]` (Centre National de la Recherche Scientifique), Olivier Stasse `[通讯]` (Centre National de la Recherche Scientifique)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Reinforcement Learning` `Flow-based Model` `Sequential` `Time Series` `Benchmark`

本文研究了训练单一 humanoid 控制策略的挑战：该策略需能执行多样化动作，同时对未知手持负载等未被观测的环境条件保持鲁棒性。作者提出了一种由意图条件化流占据模型（intention-conditioned flow occupancy models）导出的预测性辅助目标，其中每一种"动作—负载"组合被视为一个潜在"意图"，需从观测历史中推断得到；该辅助的未来观测预测损失与标准 PPO 一同从近期轨迹回放缓冲区中在线优化，用以补充传统上用于长历史条件编码的历史编码器。作者在宇树 H1-2 全尺寸机器人上，以带未知手持负载的动态全身平衡动作作为基准对该方法进行了评估。在仿真中，与 A-RMA 及长短历史基线相比，该方法提升了归一化回报；在真实硬件上，它延长了负载条件下的单腿平衡时间。

---

## 429. DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models

**arXiv ID:** 2612.30417 | [PDF](https://arxiv.org/pdf/2612.30417v1)

**作者:** Peng Xu `[一作]` (Huawei), Jiacheng Sun `[通讯]` (Huawei)

**关键词:** `Computation and Language` `Generation` `Computational Efficiency` `Transformer` `Large Language Model` `Diffusion model` `Text`

掩码扩散语言模型能够在各个位置上并行生成，但在相同训练计算量下其表现落后于自回归模型，并且在每一步输出多个词元时质量会下降；论文将这两项代价都归因于：掩码扩散训练把自回归损失在所有解码顺序上取了平均，而并行输出会引入至少等于其条件多信息量（conditional multi-information）的误差。为解决这一问题，作者提出了 DiffAR，它在自回归架构内部将上述两种角色分离开来：使用一个双向编码器并行地表示每个掩码块，并使用一个因果解码器在双流目标下顺序输出词元，该目标将去噪与精确的下一词元监督配对。在 1B 规模上，DiffAR 在六项任务的平均分上与 GPT-1B 持平，同时在块刷新（block refresh）下解码速度快 1.97 倍，而在相同权重上按词元刷新编码器则优于 GPT-1B。在相同训练词元数下扩展到 16B 时，这一词元刷新优势在预训练和中训练阶段均得以延续，其中中训练弥合了 MMLU 上的差距，并使块刷新在六项任务上达到与自回归模型同等的水平。作者认为，将并行的块编码与精确的自回归输出相分离，使单个模型能够以测试时计算量换取准确性。

---

## 430. CueMem: Discovering Shared Visual Cues in Large Image Collections

**arXiv ID:** 2612.30400 | [PDF](https://arxiv.org/pdf/2612.30400v1)

**作者:** Zhiqiang Yuan `[一作]` (Tencent), Jinchao Zhang `[通讯]` (Tencent)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Data-Centric Learning` `Transformer` `Vision Language Model` `Image` `Multimodality` `Benchmark`

本文研究无查询式共享视觉线索发现问题，即模型需在缺乏线索特定查询和预定义线索清单的条件下，识别出基于反复出现且可解释的视觉线索而构成的图像子集，并描述每个子集所共享的内容。为研究该问题，作者提出了CueSel这一诊断性基准，包含4千个打包集合以及7.3万组经人工筛选的线索组，涵盖物体、外观、实例和场景四类线索。作者进一步提出CueMem方法，将视觉语言模型内部的查询/键交互转化为线索诱导的图像亲和度，并利用推断出的支持信息为线索生成提供依据，从而提供标准词元级监督所缺乏的显式支持建模。CueMem取得了0.747的成对分组F1值（PGF1），显著优于最强监督式扁平视觉语言模型基线的0.405 PGF1。作者还报告，当线索支持相对于集合规模变得稀疏时，CueMem相较扁平视觉语言模型的优势会进一步扩大，这表明显式关系学习与支持条件化的生成有助于视觉语言模型在视觉干扰不断增强的情况下恢复反复出现的证据。

---

## 431. Dynamic Adverse Weather Video Restoration with Event-Based Disturbance-Aware Mask

**arXiv ID:** 2612.30398 | [PDF](https://arxiv.org/pdf/2612.30398v1)

**作者:** Yuxing Duan `[一作]` (Huazhong University of Science and Technology), Luxin Yan `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Video` `Multimodality`

本文研究了动态恶劣天气下的视频复原问题，其中雨滴、雪花等干扰会引起大范围亮度波动，并与背景呈现部分结构相似性，使得在去除大范围波动干扰的同时保留精细结构细节变得十分困难。作者观察到动态干扰具有一种独特的事件响应特性——事件相机双极性通道之间存在共轭关系，据此可以揭示退化的时空线索。基于这一观察，他们提出了一个事件引导的视频复原框架（EGVR），该框架首先利用干扰感知模块（DPM）将干扰与背景解耦，然后在图像域中构建事件集成的可变形跨区域关联，从重建的视角恢复受损区域。作者在多个综合数据集上开展了大量实验，验证了所提出框架的有效性。

---

## 432. The Illusion of Visual Erasure: An Empirical Security Analysis of Image, Document, and Container Redaction Failures, and a Formal Framework for Safe Redaction

**arXiv ID:** 2612.30426 | [PDF](https://arxiv.org/pdf/2612.30426v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Image` `Multimodality` `Benchmark`

本文研究了"视觉涂黑即构成对敏感信息的不可逆擦除"这一普遍存在但错误的假设，识别出已部署工作流中的三层失效：保留信号的线性或双射滤波器（如漩涡扭曲、高斯模糊和马赛克像素化）、泄漏性的叠加层与度量通道（包括未被剔除的PDF文本或图像流、8位alpha荧光笔标注，以及在全不透明扁平色块上仍可探测的等宽字体宽度预言机），以及容器持久性缺陷（如PNG IEND标记之后未被截断的尾部DEFLATE流，或虚拟画布裁剪块）。作者形式化了"epsilon-不可逆视觉涂黑"这一概念，并开展了全面的实证研究，涵盖8款实际使用的桌面/PDF工具、6个固定版本的开源代码库、来自Windows、Android、iOS、Discord和WhatsApp的15次实时截屏采集、一个7种编解码器的JPEG/WebP矩阵，以及一个6字体×3实体的语料库（N=1,000），并配合六种确定性合成攻击。测量结果表明，ImageMagick的模糊/像素化和GIMP 2.10的高斯模糊可100.0%地恢复字符；GIMP的gegl:pixelize暴露出线性RGB合成，在朴素sRGB下恢复率为18.8%，而在按IEC 61966-2-1进行线性化后达到100.0%。默认的ShareX像素化在98.75%的恢复率下失效，ksnip的4遍IIR模糊为82.50%，而Flameshot的外边缘控制仍处于随机水平（3.75%）。WhatsApp的实时JPEG转码保留了97.6%/89.3%的荧光笔Ink F1分数和100.0%的精确Depix恢复率，且Edge /Ink与iOS Quartz PencilKit PDF叠加层下方的文本100%可恢复。该研究还量化了信息泄漏量：在真实的截图工具和Android截图中为5.16比特，在矢量PDF中最高升至8.59比特。作为贡献，作者发布了一个自动化发布前审计工具，可检查/AP PDF叠加层、PNG oFFs/caNv块、WebP尾部数据、增量PDF修订版本以及嵌入的图像XObject。

---

## 433. MOFAgent: A Knowledge-Enhanced Self-Evolving Agent for Accelerated Discovery of Metal--Organic Frameworks

**arXiv ID:** 2612.30384 | [PDF](https://arxiv.org/pdf/2612.30384v1)

**作者:** Hao Wang `[一作]` (Zhejiang University), Huajun Chen `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Generation` `Optimization` `Drug Discovery` `Graph Neural Network` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Graph`

金属-有机框架材料（MOFs）在气体吸附、储存与分离方面展现出巨大潜力，但其组合设计空间极为庞大——源于多样化的金属节点、有机连接体和骨架拓扑结构——这使得高效的逆向设计十分困难。现有的MOF生成模型往往过度依赖训练数据分布，未能充分利用显式的科学知识，并且遵循一次性"生成-筛选"的流程，无法从失败的尝试中学习。针对这些局限，作者提出了MOFAgent，一个知识增强的自演化智能体框架，该框架将MOF知识图谱、从文献中提炼的设计规则以及历史设计经验整合到基于大语言模型的规划过程中，以实现具有领域依据的候选结构提出与验证，并进一步引入自演化反馈回路，根据验证结果、失败日志和性能趋势更新智能体的设计策略，从而在有限的候选预算下改进搜索。在三种CO₂和H₂吸附任务设置下的评估表明，相对于面向任务的生成式基线方法，MOFAgent提升了高性能候选材料的质量与产出率，在0.5巴的CO₂和H₂任务上表现尤为突出，而低压CO₂任务上的竞争格局则更为胶着。消融实验证实，显式知识提供了有效的搜索方向，而基于结果条件的自演化机制能够随着证据的积累持续带来改进，二者共同实现了对高性能MOF候选材料的加速、评估高效的发现过程。

---

## 434. Enrichment of the HEPscore Benchmark by Energy Consumption Assessment

**arXiv ID:** 2612.30449 | [PDF](https://arxiv.org/pdf/2612.30449v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Emerging Technologies` `Computational Efficiency` `Benchmark` `Physics Related`

为应对大规模计算基础设施中能源效率日益增长的重要性，本研究为高能物理领域广泛使用的 HEPscore 基准测试引入了一项能耗测量扩展。该扩展可在多种硬件平台上运行，无需管理员权限或物理改动，它利用现代处理器中提供的运行平均功率限制（RAPL）接口，并根据系统能力动态选择最合适的测量方法，在无法访问 RAPL 时自动回退至替代方案。为验证基于软件的测量结果的准确性，研究使用了外部硬件监测设备直接从电源电路采集参考数据，所得结果表明在运行标准高能物理工作负载的多个测试平台上均具有显著相关性。所开发的扩展将能耗数据整合进标准 HEPscore 报告中，从而能够计算诸如 HEPscore/瓦特等能源效率指标，并满足 HEPiX 基准测试工作组的要求，作为一种可靠且可移植的解决方案，在量化计算性能的同时量化能源效率，从而为高能物理计算环境中的资源规划和硬件采购提供科学的决策支持。

---

## 435. CNS-Adapter: Exploring Cross-View Normal Support in Industrial Anomaly Detection

**arXiv ID:** 2612.30461 | [PDF](https://arxiv.org/pdf/2612.30461v1)

**作者:** Zhenyu Fan `[一作]` (Zhejiang University), Jianrong Tan `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Auto Encoder` `Image` `Benchmark`

本文研究了跨视角工业异常检测（IAD）所面临的挑战，其中视角引起的方差和有限的训练数据制约了现有方法的性能。尽管基于参考的异常检测方法在数据稀缺场景下提供了一种有效途径，但查询样本与来自不同视角的参考样本之间的差异限制了其适用性。为克服这一问题，作者提出了跨视角正态支持（Cross-view Normal Support，CNS），这是一种多视角正态性建模方案，致力于在参考样本与查询样本之间建立可靠的跨视角关联。在CNS的基础上，作者进一步提出了CNS-Adapter，这是一种插件式方法，能够在训练数据有限的条件下增强重建骨干网络以用于跨视角异常检测。该方法采用耦合对应关系与身份锚点来建立并利用CNS作为重建引导，并设计了双源异常评分机制，将CNS扩展至最终的差异比较。所提出的基于CNS的各组件在四个基准数据集和六种骨干网络上互补协作，达到了当前最优性能，充分证明了CNS-Adapter的有效性与通用性。

---

## 436. Palette Augmentation: When Texture Matters for Domain Generalization in Medical Image Segmentation

**arXiv ID:** 2612.30473 | [PDF](https://arxiv.org/pdf/2612.30473v1)

**作者:** Paul Hoareau `[一作]` (Polytechnique Montréal), Julien Cohen-Adad `[通讯]` (Polytechnique Montréal)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Data-Centric Learning` `Convolutional Neural Network` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Computed Tomography` `Benchmark`

在单一医学影像域上训练的卷积网络往往在其他域上失效，而当前主流的域泛化方法 SynthSeg 通过将标签图中的每个区域填充随机噪声、完全丢弃纹理信息来解决这一问题。作者认为，纹理对某些医学目标至关重要：由解剖界面界定的器官与由外观特征定义的病灶和肿瘤情况各异。他们提出了 Palette 数据增强方法，该方法通过将每个区域的真实强度重新映射到随机生成的新均值附近来改变训练图像的对比度，从而保留纹理信息。其基准测试涵盖十项任务——其中四项为外观定义目标、六项为界面界定目标——覆盖 MRI 和 CT 共 18 个成像域。为分离纹理的作用，作者将 Palette 与仅在每个区域填充新均值强度的平坦填充变体进行了对比。结果表明，在纹理定义目标的场景中纹理确实有效：与平坦填充变体相比，Palette 在全部四项外观定义任务上将域外 Dice 系数提高了 1.3 至 8.7 个百分点，而在界面界定任务上变化不超过 0.7 个百分点（两组差异 p=0.008）。当与最强竞争方法 AugLab 增强流水线结合使用时，Palette 在十项任务中的八项上显著提升了其性能，且该组合在六项任务上整体显著优于所有竞争方法。作者得出结论：保留纹理可提升外观定义目标的域泛化性能，且在界面界定目标上几乎不带来性能损失。

---

## 437. Ask Less, Ask Right: Evaluating Multi-Turn History Taking in Single- and Multi-Specialty Clinical LLM Agents

**arXiv ID:** 2612.30413 | [PDF](https://arxiv.org/pdf/2612.30413v1)

**作者:** Aniruddha Mukherjee `[一作]` (Carnegie Mellon University), Hrishikesh Haritas `[通讯]` (Carnegie Mellon University)

**关键词:** `Computation and Language` `Classification` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Biomedical Data` `Benchmark`

本文研究了单智能体与多智能体临床大语言模型框架在真实的多轮自由文本诊断对话中，相较于标准考试式多项选择题基准的表现如何。作者在1,389个病例（其中1,269个来自MedQA，120个来自NEJM）上对两类框架进行了评估，并对每个系统在对话过程中可提出的问题数量施加了相同的限制。在MedQA上，当从考试式设置转向多轮自由文本设置时，单智能体框架的表现从85.0%骤降至39.8%，而多智能体框架则从84.6%降至46.4%。多智能体框架的相对性能下降幅度较小，作者将其归因于通过对话过程揭示出的患者事实比例更高，但差距依然显著。为进一步提升提问能力，作者提出了包括基于中枢（hub）的架构以及通过GRPO-RLVR进行后训练等技术，其中后者留待未来工作。

---

## 438. HeyCine: Language-Directed Embodied Cinematography via Progress-Grounded Relational Control

**arXiv ID:** 2612.30436 | [PDF](https://arxiv.org/pdf/2612.30436v1)

**作者:** Kui Wu `[一作]` (Beihang University), Fangwei Zhong `[通讯]` (Beijing Normal University)

**关键词:** `Robotics` `Object Tracking` `Data Synthesis` `Autonomous Driving` `Robotic Intelligence` `Optimization` `Transformer` `Large Language Model` `Vision Language Model` `Reinforcement Learning` `Image` `Video` `Text` `Multimodality` `Sequential` `Benchmark`

本文研究语言引导的实体摄影机拍摄任务，即由物理相机依据纯自然语言的镜头描述自主拍摄运动主体，该场景要求稳定推进拍摄进度并对主体运动与平台延迟的不可预测变化作出实时响应。作者指出，开环规划器会丢失主体，而数值目标控制器在镜头中途意图改变时会陷入停滞，由此促使他们提出HeyCine框架，将镜头进度跟踪与实时校正相分离。其中，视觉—语言规划器读取语言镜头描述、历史帧以及粗略的进度估计，在不依赖已流逝时间的情况下预测短时程内相机与主体的关系变化；随后由grounding模块将这些预测转化为具体目标，将其重新锚定到实时画面，并在有指令时锁定距离与高度；同时，用于从突变中恢复的残差飞行策略与快速注视回路共同确保主体始终处于画面之内。该框架在CineKite-1M上训练，这是一个28小时的合成飞行数据集，包含由自动化闭环流水线生成的逾81万个经过验证的片段，并在涵盖35种镜头类别的CineKite基准上进行评估。在14个未见的高保真场景中，HeyCine在单镜头片段上达到97.2%的方向一致性，其加加速度（jerk）比拥有特权信息的数值目标控制器低11至21倍；在镜头中途切换的情况下，它在全部六项评估指标上均优于数值目标MPC方法。

---

## 439. PRISM: Progressive Initial Noise Optimization on a Spherical Manifold for Training-free Inpainting

**arXiv ID:** 2612.30390 | [PDF](https://arxiv.org/pdf/2612.30390v1)

**作者:** Jiwon Jeong `[一作]` (Korea University), Sungjoon Choi `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Restoration` `Optimization` `Computational Efficiency` `Diffusion model` `Image` `Text` `Benchmark`

优化预训练文本到图像模型的初始噪声，可以在无需训练的情况下实现具有较强结构一致性的图像修复，但现有方法在每次优化迭代中都需要完整的去噪轨迹，导致优化代价高昂。作者观察到，无需计算雅可比矩阵的噪声优化主要改善低频结构，而低频结构可以通过早期的部分去噪干净估计来捕捉，据此提出PRISM方法：利用中间干净估计高效优化初始噪声，并为结构对齐分配较浅的去噪深度、为细节精修分配较深的去噪深度。由于这些估计所引导的更新可能使噪声膨胀，PRISM通过将噪声约束在固定范数流形上，并在该度量自身的自适应度量下投影Adam更新，从而抑制这种漂移。在三个图像修复基准上的实验表明，PRISM在所评估的免训练方法中取得了最低的LPIPS和FID，同时将噪声优化的开销降低了二分之一以上。

---

## 440. PTZ Camera-Based UAV Localisation Using Pretrained Siamese Visual Networks and Geometric Modelling

**arXiv ID:** 2612.30378 | [PDF](https://arxiv.org/pdf/2612.30378v1)

**作者:** Xueyan Oh `[一作]` (Engineering Product Development Pillar, Singapore University of Technology and Design), U-Xuan Tan `[通讯]` (Engineering Product Development Pillar, Singapore University of Technology and Design)

**关键词:** `Robotics` `Object Detection` `Object Tracking` `Pose Estimation` `Robotic Intelligence` `Convolutional Neural Network` `Simultaneous Localization and Mapping` `Image` `Video`

本文研究了在无GPS环境（如室内巡检和基础设施维护）中对定制无人机进行精确三维定位的问题，现有基于深度学习的视觉方法通常依赖于在大规模标注数据集上训练的目标检测器，这限制了其在定制平台上的适用性。作者提出了一种基于主动云台（PTZ）相机的定位流程，利用预训练的孪生网络作为通用的目标跟踪前端，从而无需针对特定无人机采集训练数据。为应对云台动态转动与变焦带来的挑战，本文引入了一个云台感知的模板更新模块，使视觉模板能够适应视角和尺度变化，从而随时间推移提升目标的可见性。在三维定位方面，将无人机建模为圆柱体，并融合由观测到的宽度和高度推导出的距离估计，采用粒子滤波实现，相比仅使用宽度的方法精度更高。真实场景实验表明，系统在不同无人机外观下均能稳健地保持目标跟踪，并在非结构化环境中取得0.638米的三维定位均方根误差，表明该系统能够在无GPS的工业场景中以较低成本部署固定式地面云台相机，用于无人机的自动化监控与巡检，且无需专用动作捕捉基础设施或针对特定无人机的训练数据。

---

## 441. FaceRoute: Reweighting Reference Access for Multi-Person Identity Preservation

**arXiv ID:** 2612.30379 | [PDF](https://arxiv.org/pdf/2612.30379v1)

**作者:** Boyu Deng `[一作]` (MT Lab, Meitu Inc.), Hsinyu Chen `[通讯]` (MT Lab, Meitu Inc.)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Optimization` `Transformer` `Diffusion model` `Image` `Benchmark`

本文考察了多人图像编辑中通常被归因于路由规则（routing rule）的收益，究竟有多少可以仅通过增强对参考图像的注意力来获得。作者提出了一种免训练干预方法 FaceRoute，即在从目标图像查询（query）指向所有参考图像键（key）的注意力 logits 上加上 log α，或仅加在落在检测到的人脸区域内的键上。在 MultiID-Bench 的两个划分上，当 α = 1.5 时，整图路由在使用 Qwen-Image-Edit-2511 和 FLUX.2-klein-base-9B 时均提升了与输入参考图以及同一人物未见照片的相似度，八组配对的 95% bootstrap 置信区间均不包含零；复制粘贴（copy-paste）偏好同时上升，而美学评分略有下降。在 MultiHuman-Testbench 的 1,125 个三至五人案例上，整图路由使 FLUX 的官方 Multi-ID 得分从 27.9 提升至 34.3，而人数准确率基本不变，为 84.9% 对 85.0%。然而，当把每种路由配置与经过匹配的人脸局部注意力强度扫描（即在相同参考相似度平均增益下进行强度调节）作比较时，43 组比较中有 37 组在未见照片相似度上落入该扫描区间，36 组在复制粘贴偏好上落入该区间；在每个骨干网络与每个划分内部进行校正后，没有任何一项显示出相对该强度扫描的可靠改进，这表明所观察到的收益主要归因于注意力强度，而非路由本身。作者进一步指出，这一区分在个体层面具有重要意义：即使平均身份保持度有所提升，更强的参考图像访问可能使某个人受益，却同时增加对另一个人的参考偏好。

---

## 442. Learning Spatial-Pyramid Visual Representations for Autoregressive Image Generation

**arXiv ID:** 2612.30465 | [PDF](https://arxiv.org/pdf/2612.30465v1)

**作者:** Jinhua Zhang `[一作]` (University of Electronic Science and Technology of China), Shuhang Gu `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Transformer` `Auto Encoder` `Image`

自回归图像生成依赖于两个相互耦合的组成部分：视觉词元表示与词元分布建模。现有的分词器通常通过单尺度网格来保持空间对应关系，或将全局信息聚合为一维平坦序列，而跨空间粒度的词元组织方式在很大程度上尚未被探索。本工作提出了一种空间金字塔式一维视觉表示，它在单个一维序列内以多种空间粒度组织全局词元与区域词元，并配以一个上下文模型：该模型以因果方式生成全局词元，并在以所有更粗粒度分组为条件的情况下并行预测各个区域层级，从而形成一种由全局到局部的分解方式，在保留全部潜在词元的同时，相比逐词元预测降低了序列解码深度。分词器与上下文模型经过联合优化，使所学表示能够适配所提出的分解方式。借助分布对齐的后训练与无分类器引导，该大模型在256×256分辨率的ImageNet上，仅用19步序列解码即取得1.21的gFID。

---

## 443. PITA: Unified Multimodal Flow Modeling in Raw Pixel Space

**arXiv ID:** 2612.30448 | [PDF](https://arxiv.org/pdf/2612.30448v1)

**作者:** Yi Zhang `[一作]` (University of Science and Technology of China), Xiaobo Xia `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Representation Learning` `Transformer` `Flow-based Model` `Vision Language Model` `Image` `Text` `Multimodality`

现有的统一连续多模态流方法在单个流匹配 Transformer 中对图像和文本进行建模，但依赖外部视觉编解码器所提供的冻结潜空间，从而带来空间结构与语义之间的单一编码器折衷，增加部署开销，并受制于有损的固定分辨率表示。针对这些局限，本文提出 PITA——一种统一的连续多模态流模型，在推理时直接作用于原始像素，无需外部视觉编码器或解码器。在训练阶段，PITA 通过双向双教师对齐将互补的几何与语义先验内化到中间 Transformer 层中，并结合稳定的单次前向像素-文本流建模与置信度门控的并行文本解码。受控对比实验表明，训练期的双教师监督打破了冻结编解码器的单一编码器折衷，且部署参数量减少了一半以上，性能随模型规模稳步提升，同时也能增强冻结编解码器主干中较弱模态的表现。PITA 在完全不使用预训练语言模型的情况下从头训练，在文本生成图像任务上以一半的采样评估次数达到或超越强大的纯生成模型、LLM 初始化模型以及潜空间流基线，并在大多数视觉理解基准上领先于非 LLM 的统一模型。通过将零视觉编解码器开销与单次引导生成及少步并行解码相结合，PITA 在单张 GPU 上以远少于 JUICE-2B 的部署参数实现了 1.6 倍的生成加速和 6.5 倍的视觉问答加速；而直接在像素空间运行还进一步支持局部图像编辑（编辑区域之外保持比特级精确一致）、无需固定顺序的耦合空间规划，以及零样本的分辨率与宽高比外推。

---

## 444. Exploiting Digital Twins for Rain-Aware Resource Allocation in Multi-Band Non-Terrestrial Networks

**arXiv ID:** 2612.30447 | [PDF](https://arxiv.org/pdf/2612.30447v1)

**作者:** Thomas Gundgaard Mulvad `[一作]` (Aalborg University), Israel Leyva-Mayorga `[通讯]` (Aalborg University)

**关键词:** `Networking and Internet Architecture` `Optimization` `Time Series`

本文研究了多频段非地面网络（NTN）中雨衰感知资源分配（RA）所面临的挑战：低轨卫星同时在S频段和K频段上运行，虽为6G全球覆盖提供了更宽的带宽，但K频段信号会遭受雨衰，从而给资源分配带来不确定性并加剧服务质量（QoS）违约。基于导频的信道感知虽可缓解这种不确定性，却会造成业务中断，这促使人们采用基于数字孪生（DT）的降雨预测来降低感知频率。作者在双频段NTN场景下评估了四种数字孪生变体用于雨衰感知资源分配，确定软最大似然预测（Soft-MLP）是精度最高的降雨预测器，并刻画了该资源分配问题的可行运行区间，同时量化了相对于完美信息的物理孪生（PT）基线和无预测感知（SWP）基线，Soft-MLP的QoS违约率随孪生陈旧度增加而恶化的程度。结果表明，当每用户吞吐率需求不超过100 kbps时QoS约束可满足，超过该阈值后无论可获得何种降雨信息，违约都会迅速增长。在该可行区间内，在陈旧度不超过5分钟时，Soft-MLP相对于完美信息PT的违约超出量保持在2%以下；在陈旧度不超过6.5分钟或9.5分钟（取决于导频长度）时，其违约率仍低于SWP基线，这表明低频次的数字孪生同步即可达到频繁感知的性能，同时避免了导频传输引起的短暂业务中断。

---

## 445. TinyCycle: Time-Series Forecasting in 30 Parameters with Closed-Form Fitting

**arXiv ID:** 2612.30439 | [PDF](https://arxiv.org/pdf/2612.30439v1)

**作者:** Xiang Ao `[一作]` (Institute of Computing Technology, Chinese Academy of Sciences), Jianfeng Zhan `[通讯]` (Institute of Computing Technology, Chinese Academy of Sciences)

**关键词:** `Machine Learning` `Computational Efficiency` `Explainability and Interpretability` `Time Series`

本文通过考察轻量级模型相较于复杂模型实际恢复了哪些信息来研究长期时间序列预测问题，并指出仅凭聚合指标难以揭示性能差异的来源。作者基于跨周期的相位重现性，将真实未来信号与模型预测均分解为结构（Structure）与动态（Dynamics）两个成分，进而利用正交性将均方误差（MSE）分解为各成分的贡献。对多个模型的诊断结果表明，模型对结构的恢复显著优于对动态的恢复，且仅对结构建模即可解释其大部分预测性能。基于这一发现，作者提出了 TinyCycle，该方法无需学习复杂的时间映射，而是直接对数据的结构进行建模，并通过闭式拟合，仅使用不超过 31 个参数即可恢复主流时间序列预测模型的大部分预测性能。

---

## 446. Starlink in a Box: A Statistical Evaluation Framework for Testing Congestion Control

**arXiv ID:** 2612.30437 | [PDF](https://arxiv.org/pdf/2612.30437v1)

**作者:** Andreas Casparsen `[一作]` (Aalborg University), Petar Popovski `[通讯]` (Aalborg University)

**关键词:** `Networking and Internet Architecture` `Time Series` `Benchmark`

本文研究了在星链等卫星巨型星座网络上评估拥塞控制算法（CCA）所面临的难题：轨道动力学与频繁切换会导致容量和时延发生突变，而网络的专有性质又使研究者只能进行黑盒分析，无法同时可靠地测量容量与往返时延。作者提出了一种块自助法（block bootstrapping）方法，利用调度与链路统计中的规律性来重构成对的周期性观测，从而实现对CCA的公平且可重复的比较，克服了不匹配的仿真（其在统计意义上与真实链路不同）与真实在线测试（其中算法效应与链路实现无法分离）这两类方法的局限。该框架通过测试CUBIC、Reno和BBR进行了验证，基于轨迹的仿真复现了已有文献中的主要结果，并使得深入研究各算法性能问题背后的成因成为可能。

---

## 447. FALQON-AMP: Noise Injection for Automatic MXFP8/NVFP4 Mixed-Precision in Fused LoRA

**arXiv ID:** 2612.30441 | [PDF](https://arxiv.org/pdf/2612.30441v1)

**作者:** Myeonghwan Ahn `[一作]` (Seoul National University), Sungjoo Yoo `[通讯]` (Seoul National University)

**关键词:** `Machine Learning` `Computational Efficiency` `Hyperparameter Search` `Optimization` `Transformer` `Supervised Fine-Tuning`

本文将FALQON——一种采用融合数学运算与逐张量FP8矩阵乘法的参数高效微调方法——扩展至基于MXFP8与NVFP4格式的逐层混合精度训练。作者首先提出了一个同时支持MXFP8和NVFP4的框架，并对其特性进行了研究，从而确立了一个强基线配置：前向传播使用MXFP8，数据梯度使用NVFP4，权重梯度使用BF16。随后，他们引入噪声注入作为代理机制，用于自动选择逐层的前向传播数据类型，从而在无需穷举搜索的情况下实现高效且一致的搜索。该噪声注入步骤仅需额外进行一次微调运行，其开销为相同时长普通微调运行的1.16至1.19倍，且每个模型-数据集组合只需支付一次。由此得到的混合精度训练相比QLoRA最高可实现2.06倍加速，GPU显存占用较该强基线减少25%，同时基准测试结果仍处于统一精度对应方案的波动范围之内。

---

## 448. LOBRE: Transferable Limit Order Book Representations for Low-Data Regimes

**arXiv ID:** 2612.30442 | [PDF](https://arxiv.org/pdf/2612.30442v1)

**作者:** Eljas Linna `[一作]`, Juho Kanniainen `[通讯]`

**关键词:** `Artificial Intelligence` `Representation Learning` `Domain Adaptation` `Transformer` `Auto Encoder` `Sequential` `Time Series` `Finance Related`

本文针对限价订单簿（LOB）预测模型在以端到端方式针对单一任务训练时通常需要大量标注数据这一难题，提出了 LOBRE——一种面向纳斯达克 Level-3 非规则消息流的 Transformer 编码器，它将每条消息表示为一个 token，并配套提出了一种无标签预训练目标，称为聚合活跃度预测（Aggregate Activity Forecasting，AAF）。AAF 训练池化后的序列表示，使其能够预测后续的订单流聚合量，从而在下游适配时只需冻结编码器并添加一个小型任务专用输出头。作者在六只预训练资产与六只留出资产上，使用一天和十五天的标注数据评估了四类短周期预测任务，主要检查点结合了 AAF 与 BERT 式的掩码消息建模（MMM）。在编码器冻结的条件下，LOBRE 在十二只资产上相较从零训练的同一 Transformer 平均提升 0.049 的 Macro-F1，每只资产均有提升，且在一天标注的设定下提升最大；它还与在 28 个手工微观结构特征上训练的梯度提升树和逻辑回归相当，而研究中经过调优的端到端深度模型均未达到该水平。相较从零训练的优势可推广至六个月后测试的来自其他行业的六只额外资产，同样带来 +0.049 的 Macro-F1 提升。预训练目标的选择被证明至关重要：仅有 MMM 会使池化表示未得到训练，其冻结编码器不优于从零训练，即便在目标标签上训练了读出层后仍低于特征模型；而加入 AAF 后，六只预训练资产的平均 Macro-F1 提升 0.055，且每只资产均有提升。重新训练两个编码器的读出层可保留其中 0.039 的提升，表明 AAF 改变的是表示本身而非仅仅是读出层；仅使用 AAF 预训练的编码器表现至少同样优异，且在冻结时于全部六只预训练资产上超过两种特征模型。

---

## 449. Degree-Corrected Motif Closure for Graph Contrastive Recommendation

**arXiv ID:** 2612.30399 | [PDF](https://arxiv.org/pdf/2612.30399v1)

**作者:** Muhammad Naeem `[一作]` (Auckland University of Technology), Guiling Wang `[通讯]` (North China University of Technology)

**关键词:** `Information Retrieval` `Recommendation System` `Representation Learning` `Graph Neural Network` `Contrastive Learning` `Graph`

本文聚焦于基于图的推荐系统中长期存在的两大挑战：稀疏交互的敏感性问题与流行度偏差问题——高度数物品往往参与大量局部子图，使得人们难以判断所观察到的基序（motif）究竟是真正具有信息量的，还是仅仅源于节点度数的结果。为此，作者提出了一个"度零化基序惊奇度闭合"（Degree-Null Motif Surprisal Closure）模型，该模型将基序闭合与保持度分布的零假设期望进行对比评估，仅保留那些在流行度效应之外仍具有惊奇性的闭合结构。随后，作者由所保留的闭合结构构建了一个稀疏的基序增强图视图，并将其与LightGCN风格的推荐主干网络相融合，通过排序损失与图对比正则化进行联合优化。该方法的设计思路是：通过将每一种基序结构与保持度分布的零模型进行对比，在保留有用的高阶基序信号的同时，抑制来自热门物品的噪声信号。

---

## 450. One Lesion, Many Views: Disentangled Vision-Language Pretraining for Multi-Dimensional Lesion Understanding

**arXiv ID:** 2612.30409 | [PDF](https://arxiv.org/pdf/2612.30409v1)

**作者:** Yifei Sun `[一作]` (Zhejiang University), Ke Yan `[通讯]` (DAMO Academy, Alibaba Group)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Classification` `Generation` `Retrieval` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Biomedical Data` `Computed Tomography`

视觉-语言预训练（VLP）通过利用非结构化报告，已成为医学影像理解的一种强大范式。然而，现有的医学VLP方法在细粒度病灶理解方面往往表现不足，这主要源于自由文本报告中病灶特异性信息的固有稀疏性以及对齐过程中缺乏显式的病灶级锚定。为了解决这些局限，本文提出了Lesion-CLIP，一个用于多维度病灶理解的解耦式VLP框架，沿三个轴线组织以病灶为中心的VLP：对齐什么，即通过多维度数据解耦将三维CT扫描与放射学报告分解为五个不同的语义维度；在哪里对齐，即通过维度特定的空间解耦将图像特征投影到不同的子空间中；如何对齐，即利用非对称方向解耦实现层次化的维度级与病灶级对齐。为支撑该框架，本文构建了LiLA病理校准的三维CT病灶数据集，涵盖类型、大小、位置、期相和属性等维度。在LiLA和公开的MSWAL数据集上的大量实验表明，Lesion-CLIP在判别式和生成式任务上均取得了最先进的性能。

---

## 451. SnapWeave: Cross-Snapshot Page Sharing for Agent Sandboxes

**arXiv ID:** 2612.30388 | [PDF](https://arxiv.org/pdf/2612.30388v1)

**作者:** Zhanbo Wang `[一作]` (Key Laboratory of System Software, Chinese Academy of Sciences), Mingyu Li `[通讯]` (Key Laboratory of System Software, Chinese Academy of Sciences)

**关键词:** `Operating Systems` `Computational Efficiency` `Optimization` `Agentic AI`

AI智能体沙箱通常依赖内存快照来恢复或分叉执行，而无需重建运行时状态，但Linux基于inode索引的页缓存会导致从不同快照文件恢复的虚拟机缓存同一继承磁盘块的独立副本，即便reflink区段在磁盘上已经共享了这些块。关键洞察在于：智能体内存快照是不可变的，并以私有写时复制隔离方式映射，这将共享问题转移到缺页路由上，同时使每个页（folio）都归属于一个规范源inode。SnapWeave通过构建一个基于文件系统区段的离线索引来解决这一问题，该索引记录每个共享范围的来源，然后在缺页发生时查询该索引，将来自不同快照恢复的各虚拟机中对同一继承页的缺页路由到共同的文件和偏移量，并为每个客户机内存区域使用一个私有映射，而非数千个按范围划分的映射；它还将预读限制在每个源范围内，按源文件跟踪反向映射以支持回收，并保留活跃虚拟机所需的源文件。在十项编码、检索、浏览器和桌面任务中，与标准的按快照mmap恢复方式相比，SnapWeave将从三个不同检查点并发运行的虚拟机的平均执行内存占用降低了9.9%–30.6%；在某桌面任务的顺序恢复中，它将读取的快照字节数和最终快照缓存占用量削减了约40%。在并发提供64个虚拟机时，其延迟相比标准恢复最多增加4.8%，并且比一种优化的按范围映射设计快2.1倍。

---

## 452. Tell me about your data Data profiling with EDaM

**arXiv ID:** 2612.30466 | [PDF](https://arxiv.org/pdf/2612.30466v1)

**作者:** Lina Razouk `[一作]` (University of Regensburg), Meike Klettke `[通讯]` (University of Regensburg)

**关键词:** `Databases` `Data-Centric Learning` `Tabular`

数据画像已被开发用于提供数据集特征的抽象概览。EDaM（数据元数据提取）工具结合了统计指标计算、数据类型信息、语法模式和语义信息来生成数据画像。通过整合这些方面，EDaM 能够揭示特定单个数据集的数据特征，并能对两个不同数据集进行成对比较。该工具具有广泛的用途：单个数据集的画像可用于数据探索以及检测数据中的隐藏模式，而成对的数据画像比较则可用于数据匹配以查找相似数据，以及监测数据工程工作流中的数据变化。

---

## 453. COGENT: Co-Evolving a Privileged Information Generator with Student Feedback for On-Policy Self-Distillation

**arXiv ID:** 2612.30374 | [PDF](https://arxiv.org/pdf/2612.30374v1)

**作者:** Shaojie Shi `[一作]` (Fudan University), Yinghui Xu `[通讯]` (Fudan University)

**关键词:** `Machine Learning` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Chain-of-Thought` `Text` `Benchmark` `Finance Related`

特权信息（如提示或解题过程）可以在训练阶段提升学生模型的性能，尽管在推理时并不存在这类信息，但现有的同策略自蒸馏方法预先固定了特权信息的来源，无法随学生能力的提升而自适应调整。作者表明，最有效的特权信息类型取决于推理领域，并且会随着学生能力的增长而发生变化，由此产生了领域错配与能力错配两类问题。为此，他们提出了 COGENT——一个闭环框架，与被其指导的学生模型协同演化一个专用的特权信息生成器：该生成器先通过在多种特权信息类型上的监督微调进行冷启动，随后基于可验证的学生结果通过强化学习加以优化，其中采用了结果校准的选择机制、乘性泄漏鲁棒性阶梯以及可靠性门控的结果条件化信用分配，将含噪的学生采样轨迹转化为可靠的奖励信号，在偏好可迁移提示的同时过滤答案泄漏。优化后的生成器在学生采样轨迹上驱动同策略自蒸馏，而来自更新后学生模型的新反馈又会启动下一轮优化。在数学、代码和金融推理的九个基准测试上，COGENT 在每个数据集上都取得了最高的解题率；在学生更新次数和蒸馏采样量相同、且基于同一基础模型的条件下，它将等权平均解题率从 56.37% 提升至 63.82%，比最强基线高出 +5.78 个百分点（95% 置信区间 [+4.50, +7.00]），且推理阶段零额外开销，在诸如 code_contests 等高难度任务上提升最为显著，解题率从 21.82% 升至 35.00%。COGENT 在答案扰动测试以及结构性或主题性分布偏移下仍能保持较强的准确性，同时在三个外部基准测试中保持了通用能力。

---

## 454. From Generalization to Memorization: Training Regimes of Diffusion Models for Scientific Datasets

**arXiv ID:** 2612.30415 | [PDF](https://arxiv.org/pdf/2612.30415v1)

**作者:** Mehdi Noor `[一作]` (Université Paris-Saclay), Nabila Aghanim `[通讯]` (Université Paris-Saclay)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Data-Centric Learning` `Convolutional Neural Network` `Diffusion model` `Image` `Physics Related`

本文研究了扩散模型在科学数据集上的训练动态，其中数据量有限会导致快速的过拟合与记忆现象，从而损害科学分析所要求的统计保真度。作者通过追踪U-Net扩散模型在四个数据集（涵盖自然图像以及宇宙学和湍流模拟产生的物理场）上的表现，识别出四个依次出现的训练阶段——分布学习、泛化、过拟合和记忆。他们发现，更大的模型会更早地进入过拟合和记忆阶段，而更大的数据集则能推迟这两个阶段的到来并提升生成分布的质量；此外，对于内在维度更高的数据，各阶段往往出现得更晚，而利用基本对称性对小数据集进行增广，可将这些阶段的到来推迟与在同等规模的独立样本上训练相当的时间幅度。一个关键发现是，在过拟合阶段，概率密度函数和功率谱等基本统计量会在任何样本被标准指标标记为记忆之前就已偏离目标值；而一旦大比例样本被记忆，汇总统计量又会向训练集的统计量回归，这意味着仅凭统计保真度并不能表明模型实现了泛化。作者提出了一个简单的过拟合解析模型，其基于生成样本向训练样本的部分吸引效应，能够复现在训练模型中观察到的功率亏损，并最终得出结论：必须同时监控损失函数、记忆指标和汇总统计量，才能确定何时停止训练。

---

## 455. Beyond Codebook Uniformity: Triplet-Level Metrics and Triplet-Driven Semantic IDs for Generative Retrieval

**arXiv ID:** 2612.30455 | [PDF](https://arxiv.org/pdf/2612.30455v1)

**作者:** Xiang Tan `[一作]` (South China University of Technology), Huiping Zhuang `[通讯]` (South China University of Technology)

**关键词:** `Artificial Intelligence` `Retrieval` `Recommendation System` `Representation Learning` `Optimization` `Data-Centric Learning` `Contrastive Learning` `Sequential` `Benchmark`

本研究针对现有生成式检索码本评估指标的局限性展开工作：这些指标仅能刻画码字使用的全局均匀性，却无法揭示单个语义ID（Semantic ID）是否准确表征其对应物品、或能否将其与其他物品区分开来。作者提出了两种三元组级（triplet-level）指标——重叠度（Overlap），即两个语义ID之间基于前缀的距离；以及成对重叠排序（Pairwise Overlap Ranking, POR），该指标衡量在以查询为中心的三元组（q, a, p, n）中，码本将正样本物品置于比困难负样本更靠近锚点位置的三元组所占比例，这些三元组由大规模用户行为数据构建而成。结果表明，这两种指标均与生成式检索的下游命中率（Hit Rate）高度相关。为在训练过程中实现这些指标，作者提出了可微分软重叠损失（Differentiable Soft Overlap Loss, DSOL），通过将重叠度与POR纳入训练目标来直接优化码本。在公开电商基准数据集（ESCI-us）和大规模工业视频搜索数据集上的实验表明，相较于标准语义ID基线，DSOL在HR和POR两方面均取得提升。

---

## 456. Weight Averaging Silently Drops Exclusive Knowledge: Retention and Allocation in Language Model Merging

**arXiv ID:** 2612.30467 | [PDF](https://arxiv.org/pdf/2612.30467v1)

**作者:** Jinyu Tian `[一作]` `[通讯]` (Beihang University), Jinyu Tian (Beihang University)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Knowledge Distillation` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本文研究了微调语言模型的权重平均究竟是真正融合了各父模型的专门知识，还是仅保留了共享能力而悄然抹去了各分支独有的事实，从而揭示出一种"保留不对称性"：平坦的损失势垒与优异的聚合得分掩盖了选择性的遗忘。作者在一个名为MergeWorld的受控环境中（具备精确的事实级溯源能力）展开实验，并结合对OLMo-2-1B的受控干预以及五组1.5B–8B规模的微调模型合并，发现了普遍存在的"独有事实静默丢失"现象：等权平均在MergeWorld中仅保留了29–47%的分支独有事实，而合并后的Llama-3-8B检查点在聚合候选项判别准确率上超过了两个父模型，却丢失了33–49%的父模型独有项目。作者表明，聚合层面的存储父模型损失既无法量化也无法定位这种选择性下降，而基于阈值的逐事实ΔNLL筛查则能识别出单个丢失的事实；同时，固定设置下的TIES方法无法在事后挽回这些集中的事实。不过，作者发现了一条支配合并前训练的"分配定律"：将固定的逐事实曝光预算在分支间均分，可将MergeWorld的保留率从23–29%提升至69–98%，并使OLMo-2-1B的保留率提高28至32个百分点。机制性检验将这一丢失归因于权重稀释与漂移干扰对单一存储事实的侵蚀，而凹形的单分支剂量响应关系则表明，拆分曝光可转化为抗稀释的双分支存储。作者最终得出结论：权重平均实质上是一种共识过滤器，倾向于保留共享能力而非独有事实；因此建议在训练可控时采用合并前的曝光分配策略，否则应在固定检查点上进行事实级审计。

---

## 457. Spec-MK: Fusing the Draft and Target Models of Speculative Decoding in One Persistent MegaKernel

**arXiv ID:** 2612.30452 | [PDF](https://arxiv.org/pdf/2612.30452v1)

**作者:** Wenxin Dong `[一作]` (Baidu), Lin Liu `[通讯]` (Baidu)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

采用独立草稿模型的推测解码通常将草稿生成与目标模型验证串行执行，而 Spec-MK 通过把目标验证、接受判定、KV 缓存修正和草稿生成融合为在单块 GPU 上的一次持久化 MegaKernel 启动来解决这一问题，从而使草稿生成能够与目标验证重叠。该系统预先编排了一条可跳过的回退链，并为每一个可能的停止位置准备好输入，使 GPU 能够在同一次启动中决定是否执行回退链；同时对草稿算子进行切分，以适配因缩减目标模型对流式多处理器的分配而释放出的时间窗口，并消除目标模型关键路径上对草稿工作的不必要等待。在单块 NVIDIA B200 上，当批大小为 1、上下文较短、每条链生成三个草稿 token 并使用单层 EAGLE3 草稿模型时，在使用原始 Qwen3-1.7B 及一个商业微调版本的 Qwen3-1.7B 的五种工作负载上，Spec-MK 相比 SGLang 实现 1.24–1.33 倍加速，相比 vLLM 实现 1.32–1.55 倍加速。在一项商业工作负载的消融实验中，串行 MegaKernel 基线的速度为 SGLang 的 1.02 倍，而融合执行在该基线基础上进一步带来 1.24 倍加速；指令预布局与窗口调度对全部五种工作负载均有改善。值得注意的是，预先准备候选链能够降低高命中率商业工作负载的延迟，但在命中率较低的四种公开基准工作负载上，禁用候选链反而更快，这表明候选链预准备带来的收益依赖于具体工作负载。

---

## 458. S2Bench: Evaluating Large Language Models for Survey-Grounded Social Simulation

**arXiv ID:** 2612.30427 | [PDF](https://arxiv.org/pdf/2612.30427v1)

**作者:** Yuanzi Li `[一作]` (Renmin University of China), Xu Chen `[通讯]` (Renmin University of China)

**关键词:** `Computers and Society` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Supervised Fine-Tuning` `Text` `Benchmark`

由大语言模型驱动的社会仿真提供了受控、可重复的实验环境，而在现实世界中开展干预则代价过高、耗时过长或有悖伦理；然而现有的基于调查的基准测试存在评估设置静态（受访者与问题固定不变）、缺乏统一评估协议、覆盖范围与规模有限等问题。为弥补这些不足，作者提出了 S2Bench——一个以调查为基础的基准测试，它通过交叉组合已见/未见受访者与已见/未见问题，定义了四种泛化设置，并提供了一个开放的"双轨、多指标"盲评平台，配有实时排行榜和可复用的构建流程，整合了跨越四个十年、共 234 个调查轮次的 15 个调查族，形成近 4 亿条"受访者—问题—答案"三元组。在对 13 个大语言模型跨提示与训练两种范式进行评估后，各设置下的最佳准确率介于 40% 至 52% 之间。作者报告称，人口统计学式的人物设定与个人历史回答能够提升准确率并显著降低 KL 散度，而群体统计信息虽能提高准确率，却因多数模式偏差导致 KL 散度升高。参数规模扩大带来的收益在中大型模型之后趋于平缓；测试时推理会带来高昂的延迟，但在预测个体态度方面收益甚微；通用基准上的表现也几乎无法转化为仿真保真度。任务特定的监督微调模型在已见问题上表现最佳（对新受访者亦然），但在未见问题上性能急剧下降，而在该情形下经提示的大语言模型表现更优。

---

## 459. CueKernel: Ahead-of-Time Scheduling for Real-Time Action-Conditioned World Models

**arXiv ID:** 2612.30404 | [PDF](https://arxiv.org/pdf/2612.30404v1)

**作者:** Yangming Zhang `[一作]` (University of Texas at Arlington), Miao Yin `[通讯]` (University of Texas at Arlington)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Robotic Intelligence` `Transformer` `Diffusion model` `World Model` `Video` `Sequential`

本文研究了交互式应用中因果视频世界模型的低延迟推理难题：去噪过程具有顺序性，可并行度极低，且算子边界处的等待成为显著开销。作者提出 CueKernel——一种常驻 GPU 的宏内核（megakernel），它利用张量形状与依赖关系在推理开始前即已知、并在各数据块间重复出现这一特性，提前规划整个去噪过程。CueKernel 将归一化缩放延迟到消费该结果的投影层中执行，并把帧条件计算与相互独立的任务一同调度；随后对注意力进行划分，针对每一种候选的流多处理器（SM）数量构建工作队列，通过重放这些队列来预测去噪耗时，并确定满足目标帧率所需的 SM 预算。在 H100 上，CueKernel 在三个世界模型家族上相较 torch.compile 实现 1.30–1.37 倍加速；在三相机 MiniWorld 场景中仅用 42% 更少的 SM（56 个对 96 个）即可维持 15 FPS；相比基于阶段的波模型（wave model），最坏情况下的去噪时间预测误差降低 45.9%；与 torch.compile 相比，闭环机器人策略的吞吐量从每 GPU 小时 198 次 rollout 提升至 256 次。

---

## 460. The Cost of Symmetry: Universality and Hardness for Permutation-Invariant Neural Networks

**arXiv ID:** 2612.30403 | [PDF](https://arxiv.org/pdf/2612.30403v1)

**作者:** Dashiell Bhattacharyya `[一作]` `[通讯]` (Harvard University), Dashiell Bhattacharyya (Harvard University)

**关键词:** `Machine Learning` `Computational Efficiency` `Representation Learning` `Graph Neural Network` `Transformer` `Graph`

本文将几种广泛使用的置换不变架构——DeepSets、集合Transformer、图神经网络以及k-GNN——统一到基于带噪对称电路的单一复杂度理论框架之中，其中每种架构对应该层次结构中由其所捕获的交互阶数所参数化的第k层。在这一层次体系内，作者刻画了对称性所施加的表示参数开销。在第1层（对应于DeepSets），任何可由神经网络计算的布尔输入对称函数都存在一个等价的堆叠DeepSet表示，其代价是相对于输入规模近乎线性的加性膨胀；并且对于某个显式构造的函数，所得规模被证明在polylogarithmic因子范围内是最优的；此外，该函数在参数量上将第1层与第2层严格区分开来。在第2层（集合Transformer与GNN所处的层次），对于WL不变函数，相对于输入规模近乎线性的加性膨胀即已足够。总体而言，这些结果表明，对于定理所涵盖的不变目标而言，对称化编译的代价是较低的，文中还提供了合成实验以说明该框架。

---

## 461. Managing Per-Thread State in C++ Across Threading APIs and Implementations: An Experimental Study and Guidelines

**arXiv ID:** 2612.30482 | [PDF](https://arxiv.org/pdf/2612.30482v1)

**作者:** Daniel Langr `[一作]` `[通讯]` (Czech Technical University in Prague), Daniel Langr (Czech Technical University in Prague)

**关键词:** `Distributed, Parallel, and Cluster Computing` `AI Code Assistant` `Computational Efficiency` `Large Language Model` `Agentic AI` `Benchmark`

多线程程序通常依赖在宿主程序所创建的线程内维护每线程状态的库，而这种状态能否被正确管理，取决于一个复杂的配置空间，涉及线程局部数据机制、线程API及其实现、库的存在形式，以及线程的复用与终止方式。本文针对Linux平台上的C++对这一配置空间开展了实验研究，涵盖三种实现版本的OpenMP、C++标准线程、POSIX线程以及oneTBB。基于实验结果，作者为库开发者和程序开发者提炼出正确且高效地管理每线程状态的准则，旨在实现更安全的多线程软件，使其无论线程如何创建均可组合使用。所推荐的设计无需程序进行每线程调用，仅依赖标准C++，且每次访问仅增加数纳秒开销。为便于实际应用，这些准则还被封装为面向AI编程智能体的指令文件与技能；在使用两种大语言模型的评估中，配备这些准则的智能体所生成的代码通过本研究全部检查的比例更高，代价是token开销增加至1.2至2.3倍。

---

## 462. Academic Inbreeding: Does it boost or hinder performance in the Austrian Research System?

**arXiv ID:** 2612.30397 | [PDF](https://arxiv.org/pdf/2612.30397v1)

**作者:** Christoph Schlager `[一作]` (Metascience, TU Wien), Gerald Schweiger `[通讯]` (Metascience, TU Wien)

**关键词:** `Digital Libraries` `Tabular`

学术近亲繁殖——即学者在同一机构完成学业并开启职业生涯早期阶段——长期以来因其与研究绩效之间可能存在的负面关联而备受争议，不过不同科研体系中的实证证据并不一致，有的研究报告负相关，有的报告正相关，也有研究报告无显著关联。本研究以奥地利高等教育体系为对象，考察学术近亲繁殖与研究绩效之间的关系，将奥地利各大学与应用科学大学的官方人事记录与Scopus数据库的论文及机构隶属数据相结合，依据学者职业生涯早期及最近阶段的论文署名机构来识别学术近亲繁殖的教授。在与Scopus记录成功匹配的7,569名教授中，作者使用按学科和年份标准化的引用影响指标与论文产出测度来评估研究绩效，同时控制了学术流动及其他职业生涯特征。研究结果显示，学术近亲繁殖的教授其研究绩效总体低于非近亲繁殖的同侪，且在高被引研究上的绩效差距更大；此外，近亲繁殖教授的国际流动也明显更少。从统计上看，所观察到的绩效差异在很大程度上可由国际流动来解释，其次是国内流动，这表明国际流动可能是连接学术近亲繁殖与研究绩效的一条重要路径。

---

## 463. Executable but Not Composable: Diagnosing Compositional Generalization Failures in Vision-Language-Action Models

**arXiv ID:** 2612.30380 | [PDF](https://arxiv.org/pdf/2612.30380v1)

**作者:** Zhaoyang Shi `[一作]` (ZigLeap Inc.), Weiran Xu `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Robotics` `Robotic Intelligence` `Explainability and Interpretability` `Vision-Language-Action Model` `Supervised Fine-Tuning` `Multimodality` `Benchmark`

视觉-语言-动作（VLA）模型在机器人操作任务上已展现出强大性能，但其组合泛化能力——即执行先前所学技能的新颖组合——仍缺乏清晰认识。本文通过四个逐级严格递增的评测层级来研究VLA的组合泛化能力，这些层级从执行诸如移动末端执行器或闭合夹爪等单项低层技能，到遵循由已学技能构成的完全未见过的多步计划。作者发现，经过微调的VLA往往依赖视觉捷径而非遵循指令，即便面对单一低层技能也是如此；并且，单独执行时成功的技能在串联起来后变得脆弱；此外，遵循多步计划需要对这些计划本身进行显式训练，而即使经过此类训练，策略仍几乎完全无法将已学技能重组为未见任务，尽管其中每一项构成技能在单独执行时依然可行。分析将这些失败归因于三个因素：已完成技能的终止过晚、后续技能的激活过早，以及预训练数据中技能组合覆盖有限。作者强调了预训练中组合覆盖度的价值，并证明在技能边界处施加监督以及采用分层执行机制可显著缓解上述失败，从而为构建具备组合能力的VLA指明了具体方向。

---

## 464. Communication-Efficient Federated Learning via Global Dynamic Projection

**arXiv ID:** 2612.30475 | [PDF](https://arxiv.org/pdf/2612.30475v1)

**作者:** Xiangtao Zhang `[一作]` (University of Electronic Science and Technology of China), Yipeng Liu `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Machine Learning` `Federated Learning` `Computational Efficiency` `Optimization` `Image`

联邦学习在处理非独立同分布（non-IID）数据时面临通信开销高和模型性能下降的双重挑战。为同时解决这两个问题，本文提出了流式子空间联邦学习（Federated Learning in Streaming Subspace，FLSS）框架，该框架通过流式子空间更新策略利用全局模型轨迹的低秩特性。FLSS在每个边缘设备上维护一个动态更新的流式子空间，用于表示异构数据下的全局模型行为；本地更新被投影到该子空间中获得低维表示，再由服务器聚合以更新全局模型，从而降低通信开销和带宽压力。在CIFAR-10上的实验结果表明，采用FLSS的联邦学习在模型性能上较基线提升了2.58%，同时将通信成本降低了80%。该框架利用全局模型的训练早期信息来提升通信效率，并促进全局模型与本地模型之间的对齐。

---

## 465. AlphaResearch: A Self-Evolving Agentic Approach for Alpha Mining and Optimization

**arXiv ID:** 2612.30481 | [PDF](https://arxiv.org/pdf/2612.30481v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Optimization` `Meta Learning` `Large Language Model` `Agentic AI` `Tabular` `Time Series` `Finance Related`

本文研究了自动因子挖掘所面临的挑战：现有框架主要致力于引导因子搜索方向，却未能系统性地精炼已积累的因子库，也无法对挖掘方法本身进行演化。作者提出了AlphaResearch，一种自演化的智能体方法，将自动因子发现与反馈引导的因子精炼相结合。第一阶段通过假设生成、因子评估、轨迹演化和知识积累构建父因子库。第二阶段引入成对因子反馈精炼机制（Pairwise Factor Feedback Refinement，PFFR），它从因子层面的筛选转向修改层面的反馈，通过对已有因子生成局部化修改，并在统一协议下评估子因子相对于其父因子的表现，从而将特定修改与预测性能的变化关联起来；成功的修改模式与失败经验被逐步提炼为可复用的自然语言精炼技能，用于指导后续优化，并借助基于验证的筛选机制确定用于最终精炼的技能，而无需更新底层语言模型的参数。在评估中，作者以中国A股市场的CSI300、CSI500和CSI800股票池为对象，与16个基线方法进行了对比，同时考察预测质量与下游策略表现，AlphaResearch均取得了最佳的整体性能，年化收益率分别为4.87%、10.96%和10.21%；消融实验进一步证实，由成对评估和经验积累驱动的PFFR在三个股票池上均能带来持续且显著的提升。

---

## 466. Look Closer, Segment Better: Query-Guided Visual Token Unfolding

**arXiv ID:** 2612.30454 | [PDF](https://arxiv.org/pdf/2612.30454v1)

**作者:** Wenbin Liao `[一作]` (Institute of Computing Technology, Chinese Academy of Science), Feng Dai `[通讯]` (Institute of Computing Technology, Chinese Academy of Science)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality`

多模态大语言模型（MLLMs）展现出强大的视觉-语言理解能力，但在精确的像素级分割任务上仍表现不佳，部分原因在于现有方法主要关注掩码的表示与生成，而输入到语言模型中的视觉令牌通常经过空间压缩，削弱了局部细节，从而限制了对复杂目标的分割精度。针对这一问题，作者提出了查询引导的视觉令牌展开机制（Query-guided Visual Token Unfolding, VTU），该机制使细粒度视觉令牌能够在掩码预测之前直接参与视觉-语言交互。VTU 首先对粗粒度视觉令牌进行处理，以实现对图像和文本查询的全局理解，随后利用一个轻量级路由器选择需要展开的令牌；所选令牌被插入到分割令牌之前，从而使分割表示能够同时融合全局上下文与局部细节。作者进一步引入了面向混合区域的路由器监督信号以及一种简单样本跳过策略，在纳入信息量充足的令牌的同时减少不必要的展开开销。大量实验表明，VTU 仅需少量额外的视觉令牌即可在多种分割任务和不同模型规模上取得最优性能，同时在通用视觉理解任务上仍保持竞争力。

---

## 467. Cross Encoders for Natural Logic: Data and Models

**arXiv ID:** 2612.30435 | [PDF](https://arxiv.org/pdf/2612.30435v1)

**作者:** Maximilian Petrowitsch `[一作]` (Western University), Chris Kapulkin `[通讯]` (Vanderbilt University)

**关键词:** `Computation and Language` `Classification` `Data Synthesis` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

自然语言推理通常被建模为三分类任务（蕴含、矛盾、中立），而自然逻辑则区分七种关系——例如将等价与蕴含区分开来，也将一个句子的否定与单纯的不相容区分开来——但用于这些更细致区分的训练数据十分稀缺。作者通过整合现有的三分类数据集和复述数据集，构建了一个七分类训练语料库：每条人工标注确定一组可能的关系，再由大语言模型从中选出成立的那一种；他们进一步用逻辑运算生成的句对以及标签经精确计算的合成语料对该语料库加以扩充。基于该语料库，作者训练了交叉编码器，使其或直接预测七种关系，或经由自然逻辑的四种原语进行预测，或同时采用两种途径，并使用一种能从标签集合中学习的损失函数。大语言模型的标注明显提升了所有逻辑关系测试上的表现，而标签集合带来的增益很小；将原语纳入模型仅在标签未确定关系的情况下有所帮助。大语言模型与人工标注者之间的分歧如何处理，决定了在与众包标注测试集的一致性和逻辑推理基准上的准确率之间形成一种权衡。最终得到的模型在三分类测试集上接近同等规模的三分类模型，并在大多数逻辑推理基准上超越它们；此外，当在哲学论文上进行微调后，该模型在哲学立场间关系的分类上可与当前的大语言模型相媲美。

---

## 468. RIGI-1: Hill-Climbing Medicine

**arXiv ID:** 2612.30445 | [PDF](https://arxiv.org/pdf/2612.30445v1)

**作者:** Saikiran Akkapaka `[一作]`, Steffen Wolf `[通讯]`

**关键词:** `Computation and Language` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Biomedical Data` `Benchmark` `Electronic Health Records`

RIGI-1 是一个面向医疗专业人员设计的 1220 亿参数助手模型，在九项医学基准（其中七项为公开基准）上进行了评估。它取得了 72.9 的平均分，优于其基座模型 Qwen3.5-122B 的 64.4 分，与评估中得分最高的模型 GPT-6.1 Sol 仅相差 1.4 分。在所测试的开放权重医学模型中（其中包括一个规模达其数倍的模型），RIGI-1 取得了最高的平均分，并且在 MEDEC、NOHARM、AgentClinic 和 SCT-Public 四项基准上均为所有受评模型中的最高分。其估算的每 token 服务成本约为 GPT-6.1 Sol API 价格的十五分之一。为了针对复杂的开放式医疗任务生成可靠的训练信号，作者开发了一套数据流水线，将模拟患者记录、临床指南和现有数据集转化为可自动评分的任务；在与医疗专业人员合作下，他们设计了 53 个任务族，包含超过 50 万个不同任务，涵盖从计算风险评分、撰写临床病历，到主动标记不安全剂量以及对完整患者记录进行推理等任务。RIGI-1 在这些任务上通过八轮智能体式强化学习（并与策略蒸馏交替进行）完成训练。

---

## 469. Branch where it Matters: Adaptive Beam Search for Efficient Agentic Search

**arXiv ID:** 2612.30423 | [PDF](https://arxiv.org/pdf/2612.30423v1)

**作者:** Philipp Schwartenbeck `[一作]` (Amazon), Felix Hieber `[通讯]` (Amazon)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

网络问答工具和深度研究助手在解决复杂搜索问题时会将推理与工具调用交替进行，而诸如束搜索（beam search）等测试时扩展方法通过花费更多推理算力来探索每一轮的候选动作，从而提升智能体的准确率；但这种方式在智能体式搜索中代价高昂，因为每个候选动作都可能发起自己的工具调用并生成很长的轨迹，其中大量成本被浪费——模型会重复自身输出，不同轨迹也会遵循相似路径。为解决这一问题，作者提出了自适应束搜索（adaptive beam search），将算力自适应地分配到真正需要的地方，并在一系列搜索基准和模型上比较了不同变体。他们发现，Generate-to-Target 方法（不断采样候选解直至满足多样性准则）仅用标准束搜索 0.2 倍的词元量即可达到与之相当的准确率。在首次获得答案时增加一条自我验证分支，可显著提升准确率，并在相同验证方式下与 Best-of-N（BoN）持平（N 最高至 5），而词元用量仅约为其三分之一。综合来看，这些结果为树搜索算法提供了一个兼具高效性、多样性与准确性的框架。

---

## 470. VQ-LLMTS: Vector Quantization-based Large Language Models for Time Series Forecasting and Understanding

**arXiv ID:** 2612.30433 | [PDF](https://arxiv.org/pdf/2612.30433v1)

**作者:** Zha Zhongyi `[一作]`, Yuanbo Peng `[通讯]`

**关键词:** `Computation and Language` `Generation` `Data Synthesis` `Representation Learning` `Compression` `Transformer` `Large Language Model` `Auto Encoder` `Text` `Time Series` `Sequential` `Benchmark`

本文针对连续时间序列数据与离散语言模型词表相融合这一难题，提出了VQ-LLMTS框架，该框架通过残差向量量化学习层次化时间编码，并将其纳入大语言模型的输入与输出词表。该方法采用混合式合成数据生成器训练时间码本，随后在合成任务与真实世界单变量序列上进行联合的下一词元对齐，其中生成式模型通过共享输出头同时产生文本与时间词元，而一个单独适配的回归变体则提供数值预测。评测区分了三种设定——仅使用历史、历史加预测文本、以及由目标导出的理想文本；在M4基准上，回归变体在不使用未来文本时取得0.8685的加权OWA，在使用PatchTST预测的L2上下文时为0.8485，不过其增益在不同数据集上存在差异，且所加入的TOTEM基线整体上仍更优。该模型在五项留出的合成理解指标上表现领先，并在所比较的CiK类方法中取得了最低的条件上下文RCRPS。重建实验、连续潜变量实验和文本扰动研究均支持完整的时间词表框架，但这些实验未能单独分离出RVQ本身在下游任务中的增量贡献。

---

## 471. Beyond Physical Feasibility: Choquet-Calibrated Behavioral Admissibility for Constrained Diffusion Planning

**arXiv ID:** 2612.30418 | [PDF](https://arxiv.org/pdf/2612.30418v1)

**作者:** Sheng Liu `[一作]` (Eastern Institute of Technology), Xiaocong Li `[通讯]` (Eastern Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Diffusion model` `Sequential` `Benchmark`

面向机器人轨迹生成的扩散规划器能够产生多模态行为，但可能在训练之后引入的约束下产生违反约束的轨迹；虽然物理投影可以强制执行此类约束，却存在使轨迹偏离所有已演示策略的风险，作者将这种失效模式称为"可行但不合理"（feasible-but-implausible）。为解决这一问题，作者提出了Choquet校准信息聚合行为投影方法（Choquet-IABP），这是一个无需重新训练扩散规划器的测试时框架。该方法将操作可行性与行为可接受性分离，针对每个行为模式计算六种归一化信号——涵盖扩散先验支持度、路径兼容性、目标进展、间隙余量、平滑性与时间一致性——并通过Sugeno-λ Choquet模糊积分对其进行聚合，以刻画信号之间的非可加交互作用，随后采用分裂保形校准为每个模式设定数据驱动的可接受性阈值。在执行阶段，基于模式条件的字典序投影依次最小化行为违反量、动力学失配量以及与原始提案的偏差，并以仅物理投影和安全停止作为后备方案。在D3IL基准的四种未见约束设置下，该方法改善了所有行为诊断指标并减少了约束违反；在D3IL-Pushing任务上，相对于仅使用物理投影，归一化行为熵从0.55提升至0.80。冲突压力测试进一步表明，当在所施加的约束下不存在任何可行的已演示行为模式时，该方法能够暴露这种不可兼容性。

---

## 472. ViPAIR: Reading Between Views for Attribute-Object Assignment

**arXiv ID:** 2612.30395 | [PDF](https://arxiv.org/pdf/2612.30395v1)

**作者:** Junhan Zhou `[一作]` (Beihang University), Rui Zheng `[通讯]` (Beihang University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

视觉-语言模型能够识别图像中的属性和物体，却难以正确地将属性分配给对应的物体。现有的峰值匹配方法通过属性-物体对最强的联合局部响应来打分，而未考虑这两个概念在不同视角下是否共同变化。ViPAIR是一种无需训练的方法，它在冻结的视觉-语言编码器上对多尺度裁剪图像进行处理，独立地度量属性与物体的响应向量，对每个向量在各视角间进行标准化，并通过累加成对概念的皮尔逊相关系数来为候选分配打分。在500组留出的ARO图像上，ViPAIR使用CLIP-B/32和270个裁剪块达到84.8%的准确率，而标准化联合峰值匹配为76.2%，8.6个百分点的提升在固定提示词、裁剪块和标准化方式的条件下，凸显了聚合规则本身的作用。在SugarCrepe上，完整的ViPAIR流程在全部664个属性替换对上比短语最大值匹配提升了3.46个百分点，表明跨视角的响应关联为冻结视觉-语言模型中的属性-物体分配提供了有用的证据。

---

## 473. Profile, Adapt, Lock: Row-Sparse Fine-Tuning for Continual and Test-Time Adaptation

**arXiv ID:** 2612.30389 | [PDF](https://arxiv.org/pdf/2612.30389v1)

**作者:** Choo Sin Wai `[一作]` (Tsinghua University), Haoqian Wang `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Computational Efficiency` `Knowledge Distillation` `Domain Adaptation` `Meta Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Chain-of-Thought` `Vision Language Model` `Text` `Video` `Multimodality`

本文研究了基础模型持续微调所面临的挑战——模型必须在学习新任务的同时保留预训练能力。作者提出了"剖析—适配—锁定"（Profile, Adapt, Lock，简称PAL）方法，这是一种就地微调方法，既不需要数据回放，也不需要修改推理计算图。PAL的工作方式是：在U-PROBE上进行一次前向传播，剖析上层门控前馈网络中各行的活跃度，覆盖十项文本与多模态能力，并利用L_p包络来识别那些专门负责单项技能的行；随后仅对在新任务上响应强烈、而在既有技能上响应微弱的行进行适配；一旦某行被提交（commit），其权重即被锁定、其优化器状态被释放，而该行在前向传播中仍保持激活。在涵盖数学、逻辑谜题和视频推理的持续学习序列上，两阶段PAL在所测试的两类视觉—语言模型的四个检查点中的三个上，最终平均准确率均优于全部四种监督学习基线，并且在仅经过逻辑任务训练后产生的域外遗忘最少。在所评估的三种模型中，只有PAL能够超越冻结模型的性能，同时保留代码生成与指令遵循能力，其中在Gemma-3-12B和Qwen3-8B上通过两阶段提交实现，在Qwen3.5-4B和Qwen3-8B上通过基于空闲（idle）的锁定实现。此外，在跨五个推理模型的闭环在线自蒸馏实验中，PAL是唯一能够维持思维链共识、从而生成可靠训练目标的方法。

---

## 474. Curriculum scheduled multi objective reinforcement learning with physical plausibility terms for structure based ligand design

**arXiv ID:** 2612.30414 | [PDF](https://arxiv.org/pdf/2612.30414v1)

**作者:** M. Ahmed Afzal `[一作]` (COMSATS University Islamabad), Tehseen Zia `[通讯]` (COMSATS University Islamabad)

**关键词:** `Machine Learning` `Drug Discovery` `Reinforcement Learning from Human Feedback` `Optimization` `Generation` `Recurrent Neural Network` `Reinforcement Learning` `Sequential` `Biomedical Data`

本文针对基于结构的药物设计生成模型所存在的问题展开研究：这类模型常提出预测亲和力高但扭转张力大、内能高的分子，而这些分子极少能通过实验验证；同时，当前的事后过滤基准（如PoseBusters和PoseCheck）改善的是被保留下来的分子，而非被生成的分子。作者考察了能否在训练过程中学习到物理合理性约束，方法是在配体SMILES上采用口袋条件的自回归策略，其奖励函数将扭转张力和内能与对接打分、活性先验、类药性以及合成可及性共同纳入。他们比较了四种在训练中分阶段引入这些目标的课程安排，并在CrossDocked2020的三个口袋上进行评估。在共享的热身阶段之后，每480个分子中仅有一个能在全部六项标准（有效性、对接、类药性、合成可及性、张力和内能）上同时达标，而在其中一个口袋上没有任何分子达标；采用自适应调度训练后，每个口袋上约有五分之一的分子能够达标，相比之下其他调度方式仅为十六分之一至十一分之一。扭转张力和内能下降，对接得分在分子变小的同时仍有提升，并且在奖励函数从未直接针对的一项检查中，PoseBusters有效性从75.6%升至83.7%，不过PoseCheck的冲突计数有所增加。两种总权重相同、仅时序不同的调度方式中，分阶段式在所有口袋上最后30个训练步的三项属性表现更优，表明性能增益取决于目标进入训练的时机，而不仅取决于纳入了哪些目标。训练还使环体系偏离了五元环和六元环的范围，且每个实验单元仅使用单一随机种子。作者发布了预注册协议以及训练与分析代码。

---

## 475. Averaging Principles for Central Flows at the Edge of Stability

**arXiv ID:** 2612.30515 | [PDF](https://arxiv.org/pdf/2612.30515v1)

**作者:** Francesco Triggiano `[一作]` `[通讯]` (Ecole Polytechnique Fédérale de Lausanne), Francesco Triggiano (Ecole Polytechnique Fédérale de Lausanne)

**关键词:** `Machine Learning` `Optimization` `Stochastic Differential Equation` `Ordinary Differential Equation`

本文利用两种互补的平均化原理，推导出一个支配梯度下降在稳定性边缘处宏观行为的中心流。在随机分析方面，作者通过形式性地将梯度流分解为稳定分量与不稳定分量，构造了一个快慢系统，并加入随机强迫项以刻画不稳定分量的快速振荡；在损失函数满足适当几何条件下，他们证明了锐度渐近地稳定在其临界阈值附近，并对稳定分量证明了一个随机平均化原理。在确定性分析方面，作者针对一类具有结构化性质的损失函数，直接对离散梯度下降证明了平均化原理。两种方法给出相同的有效微分方程，其中对经典梯度流的一项修正刻画了快速振荡对慢动力学的累积效应，并抵消了持续锐化的影响。由此可得，随机模型与离散梯度下降的稳定分量在宏观时间区间上保持渐近接近。

---

## 476. Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models

**arXiv ID:** 2612.30508 | [PDF](https://arxiv.org/pdf/2612.30508v1)

**作者:** Maryam Hashemzadeh `[一作]` (Mila -- Quebec AI Institute), Marc-Alexandre Côté `[通讯]` (Microsoft Research)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Diffusion model` `Reinforcement Learning` `Text` `Benchmark`

标准的测试时扩展方法（如温度采样自一致性）在自回归模型上表现良好，但在掩蔽扩散语言模型（dLLM）上配合其默认采样器时会失效：温度采样会使生成长度坍缩，导致准确率骤降（例如在MATH500上从35%降至6%），无法产生集成所需的多样性。为解决这一问题，作者提出了顺序空间探索（Order-Space Exploration，OSE）——一种解码策略，它通过词元解掩蔽的顺序而非词元分布本身来产生多样性，其依据是：理想模型的输出答案分布对解掩蔽顺序保持不变。OSE对采样器的位置排序施加单参数的Plackett-Luce扰动，并通过多数投票聚合N次采样结果，在保持单次采样准确率的同时将答案多样性提升2–5倍，从而为dLLM实现了测试时扩展，在多项下游任务上（如Dream）比标准自一致性方法高出最多45.5个百分点。与需要逐任务调优温度的块状解码器相比（其最优温度因任务而异，配置不当还可能破坏长文本生成），OSE只需在默认温度下采用一个固定设置。此外，OSE采样能够恢复GRPO训练中的学习信号，在生成类任务上几乎消除了所有零梯度步，在选择题任务上消除了约一半，从而在完全不改变模型架构和推理开销的情况下，使训练后的策略在MATH500上提升+7.6、在COUNTDOWN上提升+8.5。

---

## 477. ADTT: Identifying JavaScript Trackers via Interaction Simulation and Dynamic Taint Tracking

**arXiv ID:** 2612.30492 | [PDF](https://arxiv.org/pdf/2612.30492v1)

**作者:** Jaeho Bae `[一作]` (Ulsan National Institute of Science and Technology), Seongil Wi `[通讯]` (Ulsan National Institute of Science and Technology)

**关键词:** `Cryptography and Security` `Classification` `Safty and Privacy` `Anomaly Detection` `Text`

现代网站普遍嵌入广告与跟踪服务（ATS）的 JavaScript 文件，引发隐私方面的担忧。尽管已有基于机器学习的方法被提出用于建模和分类常见的 ATS 脚本行为，但这些方法在很大程度上忽视了因用户交互而动态加载的 ATS 脚本，从而导致性能下降。作者将这种性能下降归因于碎片化的 ATS 脚本——这在交互触发型脚本中尤为普遍——即多个 JS 文件协同完成跟踪任务。为此，他们提出了 AdTT，一个将用户交互模拟与动态污点追踪相结合的 ATS 分析框架，用于识别隐藏在用户交互背后的 ATS 脚本，并提出两种数据驱动技术用于交互调度和污点源识别，在最小化搜索空间的同时提升检测准确率。AdTT 在从 2000 个网站收集的脚本上达到 98.96% 的准确率，并在交互触发型脚本上保持一致的检测性能，而现有工具在这类脚本上的召回率下降了 11.87%。作者发现，用户交互所暴露的 ATS 脚本数量是初始页面加载所暴露数量的 2.52 倍，且 67.15% 的交互触发型 ATS 脚本是碎片化的。在对 127 万个网站进行的大规模分析中，AdTT 发现了 13,842 个 ATS 脚本，其中包括 1,282 个被现有过滤列表遗漏的脚本；作者已将相应 URL 报告给过滤列表维护者，其中 583 个已被收录。

---

## 478. DYNAMO: An Elastic Architecture for Acceleration of Emerging AI Workloads

**arXiv ID:** 2612.30573 | [PDF](https://arxiv.org/pdf/2612.30573v1)

**作者:** Zhi Yue `[一作]` (ETH Zurich), Onur Mutlu `[通讯]` (ETH Zurich)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization`

新兴AI工作负载呈现出高度动态的运算强度特征，计算受限阶段与访存受限阶段交替出现，而以往的非对称异构架构（如GPU-PIM系统）在硬件单元间存在过多数据搬移且适应性有限，导致严重的资源利用不足。为解决这一问题，作者提出了弹性计算-带宽架构（ECBA）这一概念，其核心思想是在统一架构内将存储带宽动态转化为计算能力，从而最大限度减少组件间的数据搬移。作者将该理念在3D DRAM上实现为DYNAMO，利用高密度混合键合互连和海量存储体（bank）并行性，依据工作负载特征在数千个DRAM存储体的存储角色与计算角色之间进行动态切换。在多种AI工作负载上的评估（并在热、机械和电气约束条件下进行了分析）表明，DYNAMO相比PIM平均提升吞吐量4.3倍、相比GPU提升4.5倍、相比GPU-PIM提升3.1倍、相比混合键合加速器提升1.9–2.3倍；同时能效分别较上述基线提升5.4倍、6.4倍、3.5倍和1.4–1.8倍。仅弹性特性本身即带来1.3倍的吞吐量增益，而重配置开销低于存储体访问次数的0.01%。

---

## 479. The NewsLabs Leaderboard: Evaluating Language Models on the Work of Journalists

**arXiv ID:** 2612.30496 | [PDF](https://arxiv.org/pdf/2612.30496v1)

**作者:** Bruno Nad `[一作]` (NewsLabs Research), Ivan Muzic `[通讯]` (NewsLabs Research)

**关键词:** `Computation and Language` `Data-Centric Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Audio` `Benchmark`

本文介绍了NewsLabs排行榜背后的方法论。该基准旨在依据记者的实际工作来评估语言模型，而非通用任务。测试用例是编辑在NewsLabs产品中提出的真实请求，原样发送并回放给每一个模型；每条请求都自带正确答案的定义，规定了信息来源、报道结构、篇幅和行文风格。评估采用三阶段核查流程，覆盖六个方面——事实、引语、链接、结构、篇幅和风格：凡可计数或可解析的部分交由程序处理，基于模型的评审者针对短段落回答带有引用来源句的窄范围问题，人工审核则对每一处被标记的错误予以确认或驳回。只有当不存在任何已确认的错误时，一篇报道才算正确；结果同时报告首字生成时间、全文完成时间和按标价计算的成本；转录任务则单独在议会辩论语料上，以人工校正的参考文本为基准，用总体及分说话人的词错误率进行测评。作者给出了2026年12月的一个快照，涵盖来自六家厂商的十种模型配置，用以说明一次发布所报告的内容，以及在当前样本量下这些数字在多大程度上可信；作者强调结果会随每一次模型发布而变化，本文的贡献在于方法本身——其定义、统计处理方式与局限性——而非任何具体排名。

---

## 480. Contextual Credit Diffusion for LLM Post-training

**arXiv ID:** 2612.30570 | [PDF](https://arxiv.org/pdf/2612.30570v1)

**作者:** Wenze Lin `[一作]` (Tsinghua University), Gao Huang `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Text` `Benchmark`

LLM 后训练方法（如 PPO、GRPO 和 SFT）通常在每个位置上只优化单一目标——即对某一个参考词元（在强化学习中是采样得到的动作，在监督微调中是真实标签）的加权对数似然——这会将模型锁定在单一的推理路径上，并惩罚那些同样可能导向正确答案的其他词元。为了解决这一局限，作者提出了上下文信用扩散（Contextual Credit Diffusion，CCD）方法：该方法依据上下文中可互换性（以模型在当前上下文下的下一词元分布中相应 logit 之差来度量）将参考词元所获得的信用扩散到整个词表上，从而以稠密的奖励信号取代单一参考约束。这一方法同时针对强化学习中的信用分配问题和监督微调中的独热标签问题。作者报告称，CCD 在六个推理基准上均一致优于强化学习和监督微调的基线方法，并取得了显著增益。此外，一项词元替换实验表明，将参考词元替换为获得高扩散信用的候选词元在大多数情况下仍能给出相同的最终答案，这证实了该奖励机制能够捕捉上下文中的可互换性，并识别出其他有效的推理路径。

---

## 481. The Teachable Robot: Tactile process memory and structure transfer expertise via a sense of success

**arXiv ID:** 2612.30564 | [PDF](https://arxiv.org/pdf/2612.30564v1)

**作者:** Kübra Karacan `[一作]` (MIRMI, Technical University of Munich), Sami Haddadin `[通讯]` (Mohamed Bin Zayed University of Artificial Intelligence)

**关键词:** `Robotics` `Robotic Intelligence` `Vision-Language-Action Model` `Multimodality`

本文提出了一种触觉过程记忆方法，使机器人能够在富接触操作任务之间迁移专业知识，并将成功定义为生产中的单元验收——即整个过程在容差范围内一次性完成，无需人工干预、重试或复位。该系统采用每个工序一个模型、配以固定的工序图，并为每个事件设置一个完成检测器，在涵盖六种富接触工序的16个试样共125次试验中达到了92%的成功率，而示教平均只需每个基本操作7.4分钟的机器人录制时间。相比之下，三个经过微调的前沿视觉-语言-动作模型在同一成功标准下于60次试验中未能完成插接，凸显出显著的性能差距。作者认为，当交互过程的推进由所示教的物理完成证据来支配时，这些经过设计的交互能力便可在所测试的试样之间复用；并且，通过向机器人示教"成功是什么感觉"，可以闭合从专家到部署机器人之间的回路。

---

## 482. SynForge: Agentic AI-assisted Secured High-Level Synthesis for Integrated Circuits

**arXiv ID:** 2612.30548 | [PDF](https://arxiv.org/pdf/2612.30548v1)

**作者:** Tishya Sarma Sarkar `[一作]` (Indian Institute of Technology Kharagpur), Debdeep Mukhopadhyay `[通讯]` (Indian Institute of Technology Kharagpur)

**关键词:** `Cryptography and Security` `Generation` `Safty and Privacy` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text`

本文提出了 SynForge，一个由人工智能驱动的电子设计自动化框架，用于为复杂硬件设计生成综合后的门级网表，其关注的是综合阶段，而非通常被研究的行为级 HDL 生成。作者指出，尽管大语言模型加速了硬件描述语言的生成，但设计还必须具备可靠性、可综合性与安全性，尤其是在密码学电路中，即便是微小的实现差异也可能引入非预期的侧信道信息泄露。SynForge 声称是首个能够同时生成通用门级网表与面向当代开源工艺设计套件的技术映射网表的工具，并通过检索增强生成知识库以及多智能体流水线实现安全感知设计，其中专门的智能体分别负责安全原语选择、综合规划与技术映射。该框架采用"生成—检查—优化"的迭代工作流，在最终确定前对候选网表进行结构正确性、掩码合规性以及工艺兼容性验证，从而生成具备掩码防护能力的网表。作者报告称，该方法有助于减少幻觉现象，并能够生成可直接用于综合的安全硬件，不过摘要中并未提供定量基准测试结果或与现有工具的对比。

---

## 483. An interpretable algorithm unrolling network inspired by Laplace norm for fault diagnosis of rotating machinery

**arXiv ID:** 2612.30547 | [PDF](https://arxiv.org/pdf/2612.30547v1)

**作者:** Haoran Sun `[一作]` (Shanghai Jiao Tong University), Xi Shi `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Networking and Internet Architecture` `Classification` `Explainability and Interpretability` `Optimization` `Time Series`

为解决传统深度学习模型在旋转机械智能故障诊断中可解释性不足的问题，本研究提出了LaplaceMENet，一种受拉普拉斯范数启发的可解释算法展开网络。该方法首先将迭代差分软阈值（IDST）算法——一种用于求解带拉普拉斯范数正则化的稀疏编码优化问题的算法——展开为神经网络架构，其中每个展开层提取的特征可直接解释为稀疏系数。随后引入多层能量提取机制，以充分利用从多个展开层获得的稀疏特征。由于网络主干继承了正则化拉普拉斯范数最小化问题的先验知识，模型具有固有的可解释性。在PU轴承、WT-行星齿轮箱和BJTU-RAO转向架数据集上的大量实验表明，在不同训练集规模和噪声水平下，LaplaceMENet均取得了优于多种先进智能故障诊断模型的诊断性能。

---

## 484. PolicyProbe: Using Robot Policies to Prioritize and Evaluate Explanations of Embodied Skill

**arXiv ID:** 2612.30529 | [PDF](https://arxiv.org/pdf/2612.30529v1)

**作者:** Hyunyoung Han `[一作]` (Korea Advanced Institute of Science and Technology), Ian Oakley `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Robotic Intelligence` `Vision Language Model` `Multimodality`

本文研究了习得的机器人策略如何支持对具身技能背后候选控制关系的识别——这些关系是表演者所执行却无法清晰表述的，从而使此类技能难以教授。作者以拍球（paddle-ball bouncing）任务为载体，采用六种熟练的人形机器人策略作为探测工具，运用统一的"结果加载"评分对八种候选控制关系进行排序，并辅以互补的控制诊断方法。他们考察了256条人类观察者的解释和192条视觉语言模型（VLM）解释，这些解释在三种信息来源与结构化与非结构化引导方式之间进行交叉比较。结果表明，结构化引导能产生更完整的解释，而在所研究的固定模型面板范围内，源自策略的信息能产生与观察更为一致的VLM解释，但并不会提高完整性；部分完整且一致的解释在反事实干预下获得了模型条件支持，校准与敏感性分析则刻画了物理模型的不确定性。作者将具身技能的解释框架化为一个两阶段过程：首先识别并验证候选控制关系，其次确定如何传达这些关系。

---

## 485. Beyond Training the Child: A Scoping Review and Interview Study of Everyday Fairness in Children's Conflict Technologies

**arXiv ID:** 2612.30522 | [PDF](https://arxiv.org/pdf/2612.30522v1)

**作者:** Jiangtao Gong `[一作]` (Shanghai Jiao Tong University), Xi Chen `[通讯]` (East China Normal University)

**关键词:** `Human-Computer Interaction` `Text` `Review/Survey Paper`

本范围综述与访谈研究探讨了儿童在冲突情境中如何体验不公平，尤其涉及谁被倾听、谁拥有决定权以及归责与修复如何进行等问题。作者提出了一个六议题公平性框架，用于分析不公平待遇并指导冲突支持设计，识别出六个维度：分配、程序、管辖、问责、自主与承认。这些维度源自对221份同行评审报告（213个研究或项目群组）的范围综述，并通过对中国大陆75名参与者的访谈进一步考察，涵盖68起回溯性描述的事件，其中包括7对同一事件的儿童—照护者配对。访谈案例展示了公平性问题如何相互重叠、转移，并因成人干预而产生。作者将该框架应用于所报告的冲突，推导出三项公平感知冲突支持的设计命题，将争议议题与事件全过程中的来源、授权支持及适度记录相联系。

---

## 486. Quantum-Inspired Hyperparameter Optimization for Driver Monitoring Models

**arXiv ID:** 2612.30519 | [PDF](https://arxiv.org/pdf/2612.30519v1)

**作者:** Alexander Benítez-Buenache `[一作]` (GMV), Álvaro Flores-Cueto `[通讯]` (Rovimática)

**关键词:** `Machine Learning` `Hyperparameter Search` `Optimization` `Classification` `Autonomous Driving` `Computational Efficiency` `Image` `Time Series` `Benchmark`

超参数优化（HPO）是面向高级驾驶辅助系统的机器学习模型开发中计算开销高昂的一个环节，本研究提出了一种基于张量列交叉近似的量子启发式超参数优化框架，并完全在经典硬件上执行。该框架支持异质的超参数搜索空间，并可将直接张量列表示与量化张量列表示同固定秩或自适应秩增广策略相结合。实验评估在三种场景下考察了上述设计选择的影响：预先计算好的黑盒基准函数、基于储备池（reservoir）的住宅能耗预测，以及驾驶员面部活动的时序分类，评估指标包括预测性能、当前最优搜索轨迹，以及不同优化器配置与初始化下的性能波动。结果表明，所选的基于张量的配置能够在搜索早期就恢复出高性能解，而总体性能则依赖于具体任务、表示方式与秩的设定；预测研究的测试误差与经典对照方法相当接近，驾驶员监测研究则展示了将所选分类器集成到车载嵌入式流水线中的可行性。这些发现刻画了张量列交叉近似超参数优化在实际应用中的优势与局限，并支持在评估预算受限的学习问题中对其作进一步研究。

---

## 487. ReCo: Reactivating and Consolidating Skill Engrams for Continual Vision-Language-Action Learning

**arXiv ID:** 2612.30528 | [PDF](https://arxiv.org/pdf/2612.30528v1)

**作者:** Xinyuan Yuan `[一作]` (Hunan University), Yukun Zuo `[通讯]` (Hunan University)

**关键词:** `Robotics` `Robotic Intelligence` `Knowledge Distillation` `Meta Learning` `Transformer` `Vision-Language-Action Model` `Vision Language Model` `Multimodality` `Benchmark`

本文研究了持续视觉-语言-动作（VLA）学习这一挑战：机器人需要在每项技能仅有少量示教的情况下习得新技能，同时不存储过往数据，并要在保留旧技能的同时提升整体学习能力。现有的模块化方法将每项技能冻结在独立的适配器中，把适配器视为不可分割的整体，这意味着从零训练的新适配器无法利用先验知识，而组合固定的旧适配器既不能使其适应新任务，也无法约束模型规模的增长。作者提出了ReCo（激活与巩固）方法，它受大脑回忆与巩固稀疏记忆痕迹（engram）的机制启发，在隐藏单元层面复用知识。ReCo通过两种机制运作：稀疏记忆痕迹激活（SER）通过放宽稀疏子集选择的门控，以固定预算选取过去的单元与新单元，并将其折叠进一个标准适配器；保真度感知巩固（FAC）则联合训练所选单元，并在折叠导致留出集损失上升时对展开后的模型进行蒸馏。在LIBERO-Long、-Goal和-Spatial基准上，ReCo在全部对比方法中取得了最高的AUC且遗忘几乎为零，优于回放过往数据的方法（平均AUC为84.5，而后者最高仅为71.4），表明冻结的技能库能够提升策略学习新技能的能力，而不仅仅是保存旧技能。

---

## 488. Fitting Conjunctive Queries under Bag Semantics

**arXiv ID:** 2612.30514 | [PDF](https://arxiv.org/pdf/2612.30514v1)

**作者:** Pablo Barceló `[一作]` (Pontifical Catholic University of Chile), Miguel Romero `[通讯]` (Pontifical Catholic University of Chile)

**关键词:** `Databases` `Optimization` `Tabular`

本文系统研究了袋语义下合取查询（CQ）的拟合问题：给定数据示例指定了期望的输出重数，任务是判定某个CQ能否解释这些示例。作者证明，当输出重数采用一元编码时，CQ拟合问题是coNEXPTIME完全的；在二进制编码下则是coN2EXPTIME完全的。这意味着一元编码保持了该问题在集合语义下的复杂度，而二进制编码会引入额外的指数级膨胀；无论输入关系被视为集合（bag-set语义）还是袋（bag-bag语义），这些结果均成立。作者还研究了拟合CQ存在时其规模的大小，并表明CQ并（UCQ）的拟合问题与CQ情形具有相同的复杂度。一个核心的技术工具是同态计数可实现性问题，它询问是否存在一个关系结构A，使得从A到每个给定结构B_i的同态数等于指定的计数k_i；作者用适当直积的诱导子结构刻画了可实现性，并为计数的一元和二进制编码分别建立了紧致的复杂度界。

---

## 489. FlashAttention Backward Pass on a NoC-Connected Core Grid

**arXiv ID:** 2612.30497 | [PDF](https://arxiv.org/pdf/2612.30497v1)

**作者:** Bazyli Klockiewicz `[一作]` `[通讯]` (Tenstorrent), Bazyli Klockiewicz (Tenstorrent)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer`

本工作提出了一种面向因果（causal）FlashAttention-2 反向传播的调度策略，该策略消除了原子累加操作，并在各计算核心之间实现了完美的负载均衡。该调度被映射到由互连核心构成的矩形网格上：键块与值块及其梯度驻留在每个核心的 SRAM 中，而查询块及其梯度在每个时间步仅在相邻核心之间传递，从而在初始加载之后基本避免了主存访问，只需偶尔进行块交换。在 Tenstorrent Blackhole 硬件上，该实现属于计算受限，但其耗时低至基于带宽的理论最小时间的二分之一（相比之下，需通过主存通信的 FlashAttention-2 实现则受限于该带宽下界）；单独测量的数据搬运量仅为该下界的六分之一，表明计算方面仍有进一步优化空间。所得内核还可用于在 Tenstorrent 硬件上进行上下文并行训练的高效环形注意力（ring attention）反向传播。

---

## 490. FlyAudit: Joint Auditing of E-commerce Images with a Decoy-Aware Data Flywheel

**arXiv ID:** 2612.30512 | [PDF](https://arxiv.org/pdf/2612.30512v1)

**作者:** Chenxiao Liu `[一作]` (JD.com), Jie Tang `[通讯]` (JD.com)

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Computational Efficiency` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Prompt Engineering` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

电商平台在展示商品图片前必须依据多条细粒度视觉规则进行审核，但现有方法面临两难：为每条规则单独调用一次模型会使推理成本成倍增加，而采用单次联合调用又倾向于过度上报，将每一处可疑违规都标记出来并误拒正常图片。另一个挑战在于，标注人员只标注唯一未通过的那条规则，因此监督信号是逐条规则到达的，而已部署的系统却必须做出联合决策。为解决这些问题，作者提出了 FlyAudit，该系统通过一次结构化调用审核所有规则：它列出疑似违规项，对每一项用视觉证据加以验证，并输出固定键的 JSON，同时引入诱饵奖励（decoy reward），对模型既验证真实违规又正确排除良性疑似项的行为给予奖励。其数据飞轮机制将 rollout 不确定性分层，分别用于监督微调和 GRPO 层，把联合任务锚定在一个固定集合上，并挖掘逐规则的坏例（bad case）；作者通过一种风险分解和两个界定迁移成立范围的条件，形式化地刻画了此类坏例何时能在规则之间迁移。在 EMIA-Fine 和 EMIA-Coarse 基准上，FlyAudit 的拒答 F1 分数分别达到 0.9166 和 0.9090，在各模型规模上均优于基线方法，消融实验也证实诱饵奖励项与在线策略（on-policy）更新各自都带来了可度量的增益。

---

## 491. Coding Factories: AI-Integrated Development Environments and the Reorganisation of Programming Labour

**arXiv ID:** 2612.30489 | [PDF](https://arxiv.org/pdf/2612.30489v1)

**作者:** Hongrui Jin `[一作]` `[通讯]` (University of Amsterdam), Hongrui Jin (University of Amsterdam)

**关键词:** `Computers and Society` `AI Code Assistant` `Large Language Model` `Text`

本论文考察人工智能集成开发环境（AI-IDE）如何将编程重新配置为一种劳动过程，并将平台资本主义延伸至软件生产领域。论文指出，与历史上作为自由、本地执行的编程工具不同，AI-IDE将最强大的工具打包为订阅付费、依赖云端、受平台治理的服务。研究采用技术民族志路径，重构了两款AI-IDE——Cursor（Anysphere公司开发）与Antigravity（Google公司开发）——如何向用户进行自我声明，以及这些声明如何受到底层基础设施与合同安排的塑造。核心研究发现识别出一个"编排层"，即位于开发者请求与模型推理之间的专有中间件，它在两个方向上运作：向内通过捕获机制将击键、打开的文件和代码库索引转化为模型可读的令牌，向外通过执行机制将解析后的指令转化为开发者机器上的文件、命令或工具调用。从劳动过程理论视角解读，捕获机制将编程劳动的概念维度吸纳入提供商所有的机器之中，而执行机制则介入开发者的执行环节，造成编程劳动的碎片化；从平台理论视角解读，捕获—执行的转化机制将数据化、商品化和筛选延伸至意图被转化为代码的上游环节——这一环节此前在平台文献中未被纳入考察。作者认为，AI-IDE是平台对编程实现"实际隶属"这一更广泛趋势的症候性表现。

---

## 492. Learning the Optimized Transformer Structure from Generalized Residual Constrained Training

**arXiv ID:** 2612.30579 | [PDF](https://arxiv.org/pdf/2612.30579v1)

**作者:** Jun Wu `[一作]` (Tsinghua University), Yuxing Han `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Compression` `Neural Architecture Search` `Optimization` `Transformer` `Large Language Model` `Text`

大语言模型通常采用固定的稠密架构进行训练，尽管模型存在结构冗余，仍会带来高昂的训练开销。训练后剪枝方法虽能精简模型以便部署，却无法解决训练阶段的低效问题。为此，本文提出广义残差约束训练（Generalized Residual Constrained Training, GRCT），这是一种以残差建模为基础的率失真训练范式，通过在训练过程中学习自适应的残差约束，联合优化任务性能与模型结构。随着训练过程中模型结构不断收缩，GRCT 降低了训练成本，并最终直接产出可部署的紧凑模型，无需额外的剪枝与恢复阶段。在大量实验中，GRCT 在相同甚至更高的剪枝率下均优于所有剪枝基线方法；值得注意的是，与稠密模型相比，它实现了 93.8% 的层剪枝率，同时准确率提升了 1.50 个百分点。此外，在一个代表性任务上，GRCT 将训练和推理速度分别加速至多 1.53 倍和 4.06 倍，显存占用分别节省 41.1% 和 66.0%，显著提升了训练与推理全流程的时间和内存效率。

---

## 493. GReCF: Generative Recommendation via Continuous-Space Collaborative Filtering

**arXiv ID:** 2612.30575 | [PDF](https://arxiv.org/pdf/2612.30575v1)

**作者:** Zhongzheng Wang `[一作]` (Harbin Institute of Technology), Shuxin Zheng `[通讯]` (Beijing Zhongguancun Academy)

**关键词:** `Information Retrieval` `Recommendation System` `Generation` `Representation Learning` `Transformer` `Diffusion model` `Image` `Sequential` `Benchmark`

为应对固定目录之外的新型物品推荐难题——此类目录无法刻画用户不断演变或尚未被表达出来的偏好——本工作将生成式推荐建模为连续物品空间中的协同偏好场补全问题，并采用基于用户和基于物品的协同过滤作为补全机制。作者提出GReCF，一种面向图像模态的无参考生成式推荐器，它以自适应多兴趣主题表征用户，将每次生成锚定于某一主题，并通过残差偏好注意力将用户条件与主题条件注入预训练扩散模型；共享训练可在用户之间迁移证据，而掩码兴趣训练则学习共现主题之间的关联，以支持对已观测历史之外的外推。为便于该方向的研究，作者还构建了CIGR——一个包含一百万条正反馈交互的合成数据集，并提出了面向生成式推荐、侧重外推能力的评测协议。在三个数据集上，GReCF取得了有竞争力的排序效果、较强的个性化能力、良好的图像质量、较高的覆盖率以及可靠的协同过滤外推能力，且无依据的生成结果很少。对冷启动生成的进一步考察表明，GReCF在保留初始兴趣的同时仍能实现协同过滤外推。

---

## 494. When What to Model Is Unclear: Developing Social Simulations for Wicked Policy Problems

**arXiv ID:** 2612.30558 | [PDF](https://arxiv.org/pdf/2612.30558v1)

**作者:** Yuxuan Li `[一作]` (Carnegie Mellon University), Hirokazu Shirado `[通讯]` (Carnegie Mellon University)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Large Language Model` `Agentic AI`

本文探讨了在社会仿真开发中应对"恶性政策问题"的挑战，即在所建模的后果性情境无法事先完全获知的情况下如何推进研究。通过与应急准备专业人员长达28个月的合作，作者考察了在此类不确定条件下如何迭代式地开发情境化社会仿真。他们的分析揭示出一种他们称之为"递归式建模"的模式：临时性的仿真充当一种工具，使各种假设和行为变得可检视，从而帮助实践者识别出后果性情境与情境化需求，而后续的修订又进一步暴露出新的依赖关系。在这一过程中，情境的范围远远超出了最初的智能体特征，扩展到社会关系、物理条件、制度流程以及历史知识。大语言模型智能体通过使新涌现的情境更易于实现，推动了这一迭代过程，但它们在规格说明不完整时的行为也增加了情境化的需求，凸显出该方法内部的一种张力。这些发现共同表明，当应当建模的内容无法事先完全获知时，递归式建模能够支持情境化社会仿真的开发。

---

## 495. DeeperSWE: Same Repository, Deeper Tasks for Coding Agents

**arXiv ID:** 2612.30583 | [PDF](https://arxiv.org/pdf/2612.30583v1)

**作者:** Sicong Li `[一作]` (Ant Healthcare, Ant Group), Jinjie Gu `[通讯]` (Ant Healthcare, Ant Group)

**关键词:** `Computation and Language` `AI Code Assistant` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Graph` `Benchmark`

仓库级代码基准测试与强化学习数据集的任务往往取自那些修复仅涉及一到两个函数的拉取请求，随着智能体掌握了这类局部化修复，基准测试的区分能力逐渐下降，组内强化学习的奖励方差也随之消失。为解决这一问题，作者提出了 SWE-Carve——一种确定性方法，它通过追溯已通过参考补丁的调用图，并在不调用大语言模型的情况下运行测试，来识别那些一旦被移除就会导致原本通过的测试失败的支持性函数，进而从基础提交中按比例移除这些函数，生成多个难度层级，迫使智能体在解决问题之余还需恢复缺失代码。对基准测试中 12,550 条失败断言的审计显示，其中 89.8% 反映了可从问题描述与剩余代码中推断出的需求，其余的假阴性测试被剔除以实现准确评分。采用该方法，作者构建了 DeeperSWE——一个由 64 个任务组成的多文件基准，每个任务至少涉及三个被修改文件和至少 150 行被删除代码，覆盖七种编程语言，由四个基准中的高难度任务扩展而来；所有五个前沿模型的 Pass@1 均下降 17.2 至 32.8 分（得分区间为 12.5%–35.9%），且最强模型与其他模型之间的领先幅度从 1.6 分扩大到 10.9 分。在强化学习训练方面，将三个开源数据集中的 4,504 个已验证种子进行扩展，得到覆盖七种语言的 20,433 个多层级实例（扩展 4.5 倍）；在 363 个具有完整回滚轨迹的采样种子上，具有非零奖励方差的可训练实例数量从 108 个增至 218 个，提升了 102%。

---

## 496. What Survives the Proof? How Lean Proof Packaging Changes Premise Retrieval Scores

**arXiv ID:** 2612.30549 | [PDF](https://arxiv.org/pdf/2612.30549v1)

**作者:** Zehao Lin `[一作]` `[通讯]` (MemTensor (Shanghai) Technology Co., Ltd.), Zehao Lin (MemTensor (Shanghai) Technology Co., Ltd.)

**关键词:** `Logic in Computer Science` `Retrieval` `Text` `Benchmark`

本文研究了在 Lean 定理证明器中证明打包方式的选择——具体而言，依赖项提取器是将一个等价命题本身、其两个方向的命题，还是仅将所选方向背后的引理计入——如何影响前提检索得分。作者用原始的组成证明替换投影，并将每一种重写结果提交给 Lean 内核进行验证。在一个包含 1,834 个 mathlib 模块的固定样本中，2,573 个被重写的使用方中有 2,090 个获得了直接的定理引用，而 927 个丧失了超出所消失打包之外的传递性定理引用。在排名保持固定的情况下，对于 2,093 组配对查询，基于陈述的 BM25 检索器的平均 Recall@5 从 22.64% 降至 15.06%；在一个较小的样本上，冻结的 ReProver 重排器在同样的两种标签约定下得分分别为 21.56% 和 12.04%，且这种不对称性在很大程度上在重排之前就已显现。作者还在两个独立的开发过程中改变了论证方式与最终归约，发现在一个关于拉马努金级数的已记录证明中，25 个阶段标签中有 6 个发生变化，而其他所有可达声明保持不变。这些结果促使我们在报告检索得分的同时，报告对已接受证明的敏感性，并在搜索决策发生时即予以记录。

---

## 497. NaviWAM: Coupled World-Action Prediction for Embodied Navigation

**arXiv ID:** 2612.30565 | [PDF](https://arxiv.org/pdf/2612.30565v1)

**作者:** Lu Yue `[一作]` (Peking University), He Wang `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Domain Adaptation` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `World Model` `Image` `Video` `Text` `Multimodality` `Sequential`

具身导航智能体需要将任务描述和不断变化的视觉观测转化为可执行的运动，但动作标签仅监督低维轨迹，无法直接约束沿路径产生的更丰富的视觉变化。为解决这一问题，本文提出NaviWAM——一种耦合的世界-动作预测框架，以未来帧特征预测来补充轨迹监督：其中视觉-语言模型将任务指令与长时程视觉历史相融合，为共享的双流预测器提供条件，该预测器支持两个可分别调用的任务——轨迹预测（Policy）与未来帧特征预测（NF）；共享参数与跨流注意力机制使NF监督能够更新用于导航的组件。带标注的导航序列同时监督两个任务，而额外的视频-指令配对数据可在无轨迹标注的情况下提供NF目标；同一目标函数还支持离线目标域视频自适应，其中目标视频提供NF监督，同时源轨迹通过回放保留Policy监督；在部署阶段仅采样Policy任务，不生成未来视觉观测。在与视觉-语言模型和点目标模型分别训练的设置下，NaviWAM在连续导航基准上取得了有竞争力的结果：在相同数据与优化预算下，NF使RxR-CE的SR/SPL提升1.5/2.2个点，额外视频进一步贡献3.2/2.4个点，达到63.6/52.5；在VLNVerse上，基于视频的NF自适应在目标场景无轨迹监督的情况下，将细粒度和粗粒度SR分别提升6.91和7.07个点。

---

## 498. InScribe: Internalizing Scaffolds through Agentic Reinforcement Learning

**arXiv ID:** 2612.30546 | [PDF](https://arxiv.org/pdf/2612.30546v1)

**作者:** Chunyu Sun `[一作]` (XPENG Robotics), Siyi Li `[通讯]` (XPENG Robotics)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Benchmark`

在面向编码与终端智能体的可验证奖励强化学习中，学习信号依赖于多次采样（rollout）的组内相对优势，这意味着所有采样均失败的任务无法产生任何学习信号而被丢弃。作者观察到，这类失败样本仍可能蕴含信息：在冻结模型权重的情况下，改用替代的"执行框架"（即组织规划、工具调用与验证的程序）能够挽回其中相当一部分失败任务，而针对失败尝试给出的简短教师诊断则能挽回更多。将执行框架与提示视为仅在训练期间提供、待策略将相应能力内化后即予移除的"脚手架"，本文提出了 InScribe——一种两阶段的同策略（on-policy）强化学习方案。在第一阶段，策略模型在执行每个任务前自行编写其执行框架，使框架设计成为可学习的动作，且每个框架仅使用一次即被丢弃。在第二阶段，训练在那些于标准框架和采样重写框架下均未解决的任务上继续进行，此时框架生成与基于验证器的教师诊断仅作为上下文提供，而非作为预测目标。主要评测均在固定框架下进行，既不使用模型生成的框架，也不使用教师提示。经 InScribe 训练的 9B 学生模型在 Terminal-Bench 2.0 上比标准强化学习高出 7.49 个百分点，在 SWE-bench Verified 上高出 6.74 个百分点，并在这两个基准上分别超过其基座模型 10.1 和 11.0 个百分点。这些增益可泛化至模型从未训练过的框架，并可迁移至其未经训练的工具调用与交互式智能体基准，表明脚手架式训练能使策略学到更有效的框架使用能力，并将该能力保留在其权重之中。

---

## 499. A Laboratory Model for Studying a Simplified Transformer II

**arXiv ID:** 2612.30526 | [PDF](https://arxiv.org/pdf/2612.30526v1)

**作者:** Natan Kruglyak `[一作]` `[通讯]`, Natan Kruglyak

**关键词:** `Machine Learning` `Explainability and Interpretability` `Transformer` `Text` `Sequential`

本文通过研究可被简化Transformer架构精确求解的简化问题，探讨了Transformer运作背后可能的数学机制。所考察的具体任务是对有限字母表上文本的主题（motif）位置映射的构造，其中注意力仅使用位置信息，而前馈网络则选出主题出现的位置。值得注意的是，该构造未使用softmax或归一化层，也不依赖残差连接，从而将注意力与前馈网络的作用分离开来。作者首先使用单个复值注意力头给出该构造，以使底层机制更加清晰，随后证明同样的构造可以用两个实值注意力头来实现。

---

## 500. Generalized Tensor Factor Networks

**arXiv ID:** 2612.30540 | [PDF](https://arxiv.org/pdf/2612.30540v1)

**作者:** Marco Bertolini `[一作]` (Pfizer Worldwide Research Development and Medical), Djork-Arné Clevert `[通讯]` (Pfizer Worldwide Research Development and Medical)

**关键词:** `Machine Learning` `Representation Learning` `Drug Discovery` `Biomedical Data`

因子模型通过潜成分的乘积来解释数据，当因子具有稀疏性时，每个成分会选出一簇条目；对于三阶及以上的张量，多维簇（polyclusters）源自CANDECOMP/PARAFAC分解中的稀疏秩一项。现有的稀疏CP方法在固定噪声模型下拟合点估计，并需要人工设定阈值来识别簇成员。作者提出了广义张量因子网络（GTFNs），这是一类概率性CP模型，可在各模态上分配可学习且可分离的噪声，每个模态拥有自己的先验、后验约束和变分处理方式。在矩阵情形下，GTFNs能够恢复诸如用于双簇获取的因子分析（Factor Analysis for Bicluster Acquisition）和修正因子网络（Rectified Factor Networks）等双线性模型。作者推导了变分EM更新以及一个对称性步骤，该步骤沿似然对称性的轨道最大化证据下界；对矩阵而言，该步骤是GL(K)上里卡蒂方程的闭式解，而对张量而言，它固定了CP因子的尺度并显著减少了迭代次数。借助稀疏先验和修正后验，GTFNs将秩一分量的支撑集提取为多维簇。在具有不同规模、复杂度和维度的合成数据集上的实验表明，GTFNs在三阶至五阶的合成计数张量上优于所有基线方法，并且在一个DNA编码化合物库筛选中恢复了被竞争性抑制剂所掩盖的化学系列。

---

## 501. R$^2$-Transfer: Evidence-Grounded Verbal Reflection for Cross-City Few-Shot Forecasting

**arXiv ID:** 2612.30525 | [PDF](https://arxiv.org/pdf/2612.30525v1)

**作者:** Haichen Lyu `[一作]` (Hunan University), Kenli Li `[通讯]` (Hunan University)

**关键词:** `Computation and Language` `Domain Adaptation` `Meta Learning` `Explainability and Interpretability` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Chain-of-Thought` `Agentic AI` `Time Series` `Benchmark`

跨城市小样本预测旨在将时空知识迁移至数据稀缺城市，但在目标城市反馈有限的条件下进行适配时，会面临归因模糊与编辑适用性不确定的问题。为应对这些挑战，作者提出了 R²-Transfer——一种基于证据的语言化反思框架：它通过从知识库中检索对齐条目来消解归因模糊，并借助带有显式推理轨迹的预测生成过程，使针对性更新建立在可验证的证据之上；同时，它将情境特定的经验教训存储为条件化语言记忆，针对反复出现的偏差优化提示词，并通过有界检查与回滚机制过滤不稳定的编辑。在三个跨城市基准上的实验表明，R²-Transfer 在 18 项小样本评测中的 15 项上优于当前最先进的基线方法。进一步的分析证实了推理轨迹、语言化引导以及多组件针对性反思的必要性，并展现出在多种大语言模型骨干网络之间的强可迁移性。

---

## 502. Matrix query languages for graph analytics

**arXiv ID:** 2612.30531 | [PDF](https://arxiv.org/pdf/2612.30531v1)

**作者:** Ashkey Elizabeth Bince `[一作]` (Eindhoven University of Technology), Robert Brijder `[通讯]` (Eindhoven University of Technology)

**关键词:** `Databases` `Optimization` `Graph`

本文旨在解决图分析领域对一种有原则的、可扩展的数据管理理论的需求，该理论应原生支持线性代数运算，正如关系代数之于 SQL 的作用。作者研究了 for-MATLANG——一种对基本形式语言 MATLANG 的扩展，并指出其表达能力之所以较强，部分原因在于它暴露了矩阵行与列的顺序，而这一顺序对图查询而言是无关紧要的，图查询不应依赖于邻接矩阵中的顶点排序。为解决这一问题，他们受 Chandra 的循环结构启发，为 MATLANG 增加了一种与顺序无关的循环构造，并证明该语言能够表达矩阵求逆、行列式和秩的计算，从而解决了文献中的一个开放性问题。作者进一步引入了一个非确定性见证算子（nondeterministic witness operator），该算子源自一阶逻辑（由 Vianu 和 Abiteboul 引入），并被移植到矩阵环境中；他们表明，该算子在保持顺序无关性的同时提升了表达能力，且其表达能力严格弱于 for-MATLANG。最后，作者提供了实证证据，表明这些语言之间的表达能力差异可被用于查询优化，从而支持了文献中的另一个猜想。

---

## 503. VideoAHE: Annotation-Free Harness Evolution for Multi-Task Video Understanding

**arXiv ID:** 2612.30523 | [PDF](https://arxiv.org/pdf/2612.30523v1)

**作者:** Wenhao Zhang `[一作]`, Ge Li `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Optimization` `Data-Centric Learning` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

本文旨在解决提升多模态大语言模型（MLLM）系统视频理解能力这一挑战，其思路是在不依赖标注数据的情况下，通过对模型外围流水线（即"harness"）的演化来实现改进。作者指出，现有基于编码智能体的流水线演化方法存在三个关键局限：过拟合于单一预选数据集、缺乏引导其在庞大搜索空间中探索的先验知识，以及只要修复次数多于性能退化就保留修改、而不论实际能力是否提升的保留准则。为克服这些问题，作者提出了VideoAHE框架，该框架直接利用无标注视频进行视频流水线演化，自动生成并验证有证据支撑的视频问答、时序定位与检索任务。演化过程分为两个阶段：探索阶段主动与开放世界交互，在确定方向之前考察各个组件修改所带来的影响；演化阶段则仅在新修改通过新生成的验证任务时才予以保留。作者报告称，在上述全部三类任务中，演化得到的流水线在多个从未参与演化过程的外部基准测试上均持续优于其种子流水线，且所用累计输入词元预算与种子流水线相当，从而证明了该方法的有效性与泛化能力。

---

## 504. Physics-Based Multimodal Cardiac Image Synthesis

**arXiv ID:** 2612.30545 | [PDF](https://arxiv.org/pdf/2612.30545v1)

**作者:** Elias Stenhede `[一作]` (Akershus University Hospital), Arian Ranjbar `[通讯]` (Akershus University Hospital)

**关键词:** `Computer Vision and Pattern Recognition` `Data Synthesis` `Generation` `Domain Adaptation` `Computational Efficiency` `Data-Centric Learning` `Ordinary Differential Equation` `Image` `Video` `Multimodality` `Biomedical Data` `Magnetic Resonance Imaging` `Computed Tomography` `Ultrasound` `Physics Related`

本文提出了CardioForger，一种快速的四维心脏仿真系统，它将细胞级电生理活动与全心组织力学、瓣膜动力学、循环系统以及血流耦合在一个包含冠状动脉血管的精细四腔室模型中，并采用了基于物理的可微图像渲染器，其参数分布由真实图像学习得到。该系统在单块NVIDIA RTX 5090 GPU上可在约20分钟内生成一次完整的心动周期，其可微四维渲染器能够将同一仿真心动周期转换为超声、计算机断层扫描和磁共振图像，并自带对应的标注信息。文中提出的一种漂移（drifting）机制能够从非配对、无标注的真实图像中学习组织参数与采集参数的分布，同时保持仿真的解剖结构、运动和标注不变。作者报告称，漂移机制显著缩小了合成图像与真实图像之间的特征距离，并且所生成的合成数据能够提升下游任务微调后的性能。

---

## 505. RF-Repair: Evidence-Qualified Soft Installation for WiFi CSI Human Activity Recognition

**arXiv ID:** 2612.30586 | [PDF](https://arxiv.org/pdf/2612.30586v1)

**作者:** Yangyang Gu `[一作]` (Wuhan University), Cong Wu `[通讯]` (Wuhan University)

**关键词:** `Artificial Intelligence` `Classification` `Recognition` `Domain Adaptation` `Optimization` `Mixture of Experts` `Time Series` `Sequential`

基于WiFi信道状态信息（CSI）的人体活动识别系统在其运行生命周期内持续面临由信号传播、用户和硬件变化引起的分布偏移问题；尽管自适应方法可以产生候选模型，但仍需单独决定每个候选模型应以多大强度进入所维护的服务。RF-Repair通过引入一种证据约束的软安装控制器来解决这一问题，该控制器将二元检查点替换扩展为离散的概率混合动作，利用偏移域证据与保留服务证据共同对候选动作进行资格判定，并依据安装证据强度调节候选模型的贡献度，同时提供两种运行模式：保守模式在保持二元接受边界不变的前提下减少已观测到的有害部署单元，扩展模式则允许超出该边界的合格部分动作进入，以提升干预覆盖率。在涵盖六个WiFi CSI人体活动识别数据集偏移轴、共224个候选匹配维护回合以及46个独立部署单元上的评估表明，保守模式在维持二元策略0.581的轴均衡覆盖率的同时，将有害单元从十个减少到八个，其平均部署增益为+0.076，而二元策略为+0.082；扩展模式将覆盖率从0.581提升至0.714，并取得+0.078的平均部署增益，但代价是产生了11个有害单元。作者认为，RF-Repair提供了二元替换所无法表达的证据受控部署选择，并明确了效用、风险与服务成本之间的权衡。

---

## 506. Learning with Small Data by Transferring Marginal Effects from Large Data

**arXiv ID:** 2612.30572 | [PDF](https://arxiv.org/pdf/2612.30572v1)

**作者:** Yann Claes `[一作]` (University of Liège), Vân Anh Huynh-Thu `[通讯]` (University of Liège)

**关键词:** `Machine Learning` `Data-Centric Learning` `Tabular` `Biomedical Data`

本文探讨了在仅有少量高质量数据可用的领域（如医疗健康或生物学应用）中如何学习有效模型的挑战，其思路是利用可能以其他形式大量存在的关于输入-输出关系的局部信息。作者提出了一种有原则的方法，通过对一个局部模型（该模型在易于测量的特征及其对应输出值上拟合，或由给定的局部关系模型提供）的调制施加约束，从而生成一个对数据稀缺具有鲁棒性的完整模型。在一系列回归问题上，作者报告称，与若干基线方法相比，该方法在低数据场景下始终能够产生高性能的模型。

---

## 507. Evaluating Cultural Knowledge and Reasoning in LLMs Through Persian Allusions

**arXiv ID:** 2612.30536 | [PDF](https://arxiv.org/pdf/2612.30536v1)

**作者:** Melika Nobakhtian `[一作]` (Tehran Institute for Advanced Studies, Khatam University), Mohammad Taher Pilehvar `[通讯]` (Cardiff University)

**关键词:** `Computation and Language` `Classification` `Knowledge Distillation` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

本研究旨在探讨大型语言模型在理解比喻性语言时所面临的困难究竟源于文化知识的缺失，还是源于自发激活此类知识的障碍，为此提出了一个通过古典诗歌注释以及在大模型生成文本中于新语境下嵌入典故来评估波斯文学典故识别能力的框架。该评估融合了知识测评、多项选择题任务和开放式识别任务，覆盖十一个大语言模型，以区分知识缺口与激活失败两类问题。作者报告称，模型展现出扎实的基础知识和较高的多项选择题准确率，但在开放式任务中性能显著下降，尤其是对间接引用而言，这表明其核心局限在于缺乏显式提示时自发激活文化引用的能力，而非知识本身的缺失。经过推理优化的模型在新语境中泛化能力更佳，而经过蒸馏的模型在文化推理方面出现明显退化。作者提出将典故识别作为考察语境化知识调用的基准，并强调需要能够弥合事实性记忆与文化根基推理之间鸿沟的训练范式，相关代码、数据集与结果均已公开发布。

---

## 508. ASPECT: Agent-Specific Parameter-Efficient Core Tuning for Multi-Agent LLM Workflows

**arXiv ID:** 2612.30585 | [PDF](https://arxiv.org/pdf/2612.30585v1)

**作者:** Yuanjun Li `[一作]` (Shandong University), Zhiwei Xu `[通讯]` (Shandong University)

**关键词:** `Multiagent Systems` `Computational Efficiency` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text`

本文探讨了在多智能体大语言模型工作流中（该类工作流利用强化学习使各智能体面向共享的系统级目标优化其专门化能力）哪些内容应当在智能体之间共享、哪些内容应保留为智能体私有这一问题，并指出现有的参数共享策略要么迫使多个智能体更新相同的适配参数，要么将其适配完全分离，从而在参数复用与个体化适配之间形成张力。作者提出了智能体专属参数高效核心微调方法（ASPECT），该方法通过任务校准数据构建一个共享的适配空间，将共享的、面向任务对齐的适配结构与各智能体专属的参数更新相分离，并在该空间中为每个智能体分配一个紧凑的私有核心，使智能体既能复用共通的任务结构，又能保留各自不同的参数适配与工作流层面的协同能力。在数学与代码任务上的大量实验表明，与具有代表性的参数共享基线方法相比，ASPECT 在性能与参数效率的权衡上表现更优，且可训练参数减少了 90% 以上。

---

## 509. Retrieval-Augmented Modular Prompt Tuning for Low-Resource Data-to-Text Generation

**arXiv ID:** 2612.30538 | [PDF](https://arxiv.org/pdf/2612.30538v1)

**作者:** Ruitao Feng `[一作]` (Saarland University), Vera Demberg `[通讯]` (Saarland University)

**关键词:** `Computation and Language` `Generation` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Tabular`

本文研究了数据到文本（D2T）生成中的数据稀疏性问题，该任务的目标是将结构化的属性-值对转化为自然语言，尤其是在天气预报、餐厅推荐和体育报道等传统研究领域之外的领域中。由于许多应用场景的训练数据极为有限，提示方法因其避免了微调所需的大量数据而非常适合此类场景；然而，基于提示的方法在提示设计与搜索方面面临困难，且由于大语言模型的强归纳偏置而容易产生幻觉。为克服这些问题，作者提出了一种检索增强的模块化提示微调方法，该方法构建与输入数据紧密贴合的提示，从而弥合大规模语言模型与结构化输入之间的领域差距。在一个无人机切换消息生成数据集上的实验结果表明，所提方法生成的文本幻觉极少，并在该基准上取得了当前最优性能。

---

## 510. ACTS: Controlling Evidence Acquisition Before Writing Questions for Search Agents

**arXiv ID:** 2612.30580 | [PDF](https://arxiv.org/pdf/2612.30580v1)

**作者:** Yidan Huang `[一作]` (Joy Future Academy), Qiong Cao `[通讯]` (Joy Future Academy)

**关键词:** `Artificial Intelligence` `Data Synthesis` `Data-Centric Learning` `Retrieval` `Optimization` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Graph` `Benchmark`

训练面向开放世界问题的搜索智能体依赖于高质量的长程轨迹数据，而这类数据仍然稀缺且昂贵，其中一个关键瓶颈在于训练问题的合成：现有方法只能控制最终产物的属性（如跳转次数、图规模或问题层面的难度），却无法控制任务构建过程中实际的证据获取过程，从而造成了表面复杂性与真实搜索需求之间的落差。为解决这一问题，作者提出了ACTS（获取可控任务合成）方法：在撰写问题之前先设计任务的证据获取拓扑结构，即通过构建期检索建立相互关联的实体超图与文档导航超图，记录有据可循的证据以及使其可达的查询与文档。互补的搜索策略用于扩展一个共享状态，并采用字典序最大-最小目标函数挑选分支子集，使其语义得分与已获取证据得分中较弱者达到最大化，并以平均质量和非冗余性作为并列时的决胜依据；用于撰写问题的证据与下一轮构建前沿被分别选取，以在不向撰写者暴露全部观测的前提下保留探索空间，生成的问题在经答案泄漏与无工具捷径筛查后，由使用工具的教师在独立条件下求解。在匹配构建设置的对比中，ACTS将平均已承诺证据来源数从4.50提升至9.69，同时取得70.17%的教师求解率。在抗污染评估下，仅通过监督微调，ACTS训练的模型在完整BrowseComp上达到67.61%，在HLE-Text上达到52.13%，表明获取可控的任务合成能够在多样化的搜索场景中产生有效的监督信号。

---

## 511. GRASP: Target-Aware Nullspace Selection via Generalized Rayleigh Quotients For Concept Erasure

**arXiv ID:** 2612.30560 | [PDF](https://arxiv.org/pdf/2612.30560v1)

**作者:** Thanh-Hai Nguyen `[一作]` (University of Science, Vietnam National University, Ho Chi Minh City), Hieu Le `[通讯]` (UNC Charlotte)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Computational Efficiency` `Safty and Privacy` `Diffusion model` `Image`

本文研究生成模型中的闭式概念擦除问题：现有的保留零空间（retain nullspace）方法通过将权重更新限制在保留概念几乎不使用的方向上来保护这些概念。作者证明，仅凭该子空间即可决定编辑所能达到的目标能量以及所能扰动的保留能量，从而使子空间选择成为核心设计变量。为此，他们提出了广义瑞利商子空间投影方法（GRASP），通过一种"目标—保留能量"准则同时考虑被擦除概念与保留概念，该准则偏好那些携带丰富目标信息且与保留概念重叠有限的方向。该方法通过一个广义特征值问题选取最优子空间，并以闭式权重更新将目标嵌入映射到该子空间内的中性锚点。GRASP 保持了以往闭式编辑方法无需训练的特性，仅需两次特征分解即可一次性完成所有编辑层的计算。在 Stable Diffusion 和 FLUX 上的大量实验表明，与以往的闭式编辑方法相比，GRASP 在擦除与保留之间取得了更优或相当的平衡，在同时擦除大量概念时提升最为显著，且可在数秒内完成模型编辑。

---

## 512. When to KISS Machine Learning Goodbye? An Experimental Comparison of Alarm-Based Prescriptive Process Monitoring Techniques

**arXiv ID:** 2612.30534 | [PDF](https://arxiv.org/pdf/2612.30534v1)

**作者:** Andreas Metzger `[一作]` (University of Duisburg-Essen), Vincent Dennis Judyanto `[通讯]` (University of Duisburg-Essen)

**关键词:** `Machine Learning` `Classification` `Anomaly Detection` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Large Language Model` `Reinforcement Learning` `Sequential` `Tabular` `Benchmark`

本文研究了在基于告警的规定性流程监控中，何时可以用更简单的启发式方法替代机器学习（ML）——在此类监控中，流程执行过程中触发的告警可用于引发调整，以防止或减轻不良结果。作者遵循"保持简单，别搞复杂"（KISS）原则，通过实验将三种启发式技术与五种基于ML的技术进行比较，后者涵盖三种范式——监督学习、强化学习以及三种零样本大语言模型；评估指标为流程执行成本，实验共设置32种配置，涵盖四个公开事件日志、两类预测模型和四种成本场景，每种技术评估28,000个案例。核心发现是：显式的成本意识比ML的复杂性更为重要——在非对称配对比较中，具备成本感知的技术显著优于不具备成本感知的对应技术，无论其属于启发式方法还是ML方法；而当双方都纳入成本参数后，一个简单的期望成本启发式方法即可达到与成本感知ML方法近乎相当的水平。总体而言，简单启发式方法在52.9%的两两比较中持平或优于ML方法，其中80.6%的启发式方法胜出案例是相对于不具备成本感知的ML技术而言的。基于这些发现，作者为基于告警的规定性流程监控提出了一系列工程实践建议。

---

## 513. Causal Intervention Matters: The Pursuit of Invariant Cues in Single-Domain Generalized Deep Metric Learning

**arXiv ID:** 2612.30511 | [PDF](https://arxiv.org/pdf/2612.30511v1)

**作者:** Meiqi Wan `[一作]` (Wuhan University of Science and Technology), Zheng Wang `[通讯]` (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Domain Adaptation` `Representation Learning` `Convolutional Neural Network` `Contrastive Learning` `Image`

单域广义深度度量学习（SDG-DML）旨在在类别偏移与域偏移同时发生时，学习能够泛化至未见类别与未见域的距离度量。近期的对抗增强方法（称为域扩展）通过模拟潜在的域变化来提升泛化能力，但这类方法通常只是模仿训练数据中的偏移，所产生的度量存在纠缠问题，即任务相关的不变线索与背景、物体、域变化等虚假因素相互混杂，从而限制了泛化性能。为解决这一问题，作者提出了ICPCI（基于渐进因果干预的不变线索提取），这是一个受"不变线索与虚假线索"因果视角启发的干预式框架。ICPCI通过三个专用模块逐步抑制三类虚假变化来源：域因果干预模块（DCIM），利用实例归一化与逐通道残差选择来削弱风格偏差，从而保留结构不变的表征；上下文因果干预模块（CCIM），通过多环境学习与梯度不变性正则化来缓解背景混淆；类别不变追求模块（CIPM），在保留类别共享语义锚点的同时自适应地扰动判别性属性，以提升对未见类别的泛化能力。其中，DCIM与CCIM共同构成域干预阶段，而CIPM则构成类别干预阶段。在CUB-200-2011 Ext.、Cars196 Ext.、DomainNet和Office-Home数据集上的大量实验表明，ICPCI在多种域偏移与类别偏移场景下均一致地取得了最优性能。

---

## 514. JevSched: Empowering Pre-trained System One Models to Solve Shop Scheduling Problems

**arXiv ID:** 2612.30503 | [PDF](https://arxiv.org/pdf/2612.30503v1)

**作者:** Litao Zhang `[一作]` (Fuzhou University), Shibo He `[通讯]` (Zhejiang University)

**关键词:** `Machine Learning` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Graph` `Sequential` `Benchmark`

车间调度涉及在复杂的优先约束与资源约束下进行序贯决策，尽管预训练的"系统一"（Sys-1）模型能够为候选动作分配概率，但其在无需任务特定训练的情况下实现高质量调度的潜力仍未被充分探索。作者提出了 JevSched，一个统一的框架，用于处理作业车间调度（JSP）、柔性作业车间调度（FJSP）和分布式柔性作业车间调度（DFJSP），其做法是将析取图状态转换为结构化提示，从而使预训练的 Sys-1 模型能够评估可行的工序、机器分配和工厂分配。该框架通过 Top-K 候选评估与启发式补全相结合的方式，将模型偏好与最终调度质量联系起来，并进一步通过反馈引导的迭代搜索（FGIS）和局部化蒙特卡洛树搜索（MCTS）来优化调度决策。在多个标准基准测试上，与所对比的启发式方法、基于学习的方法和基于大语言模型的方法相比，JevSched 取得了与最先进解之间最低的平均差距。在 JSP 上使用八种不同 Sys-1 模型进行的评估表明，该框架能够兼容多种模型骨干网络，且推理成本较低。

---

## 515. UHR-GS: Which Gaussians to Add in 3D Gaussian Splatting from Ultra-High Resolution Aerial Images

**arXiv ID:** 2612.30578 | [PDF](https://arxiv.org/pdf/2612.30578v1)

**作者:** Sunjae Jeong `[一作]` (MOBILTECH), Jaeseung Kim `[通讯]` (MOBILTECH)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Computational Efficiency` `Gaussian Splatting` `Image`

本文首次对三维高斯泼溅（3DGS）在超高分辨率航拍图像（超过3亿像素）中的应用进行了分析，在此场景下，场景细节的数量可能超出GPU显存所能容纳的高斯数量。作者发现，致密化阶段对位置进行独立打分往往会使新增高斯集中于少数细节区域，而其他区域仍然模糊；为此他们提出了UHR-GS，该方法不再依据独立得分，而是按候选位置的边际增益进行排序——即在已选位置的基础上，每个候选位置所能带来的额外误差降低量——该增益通过对训练视图进行一次遍历所计算的平均残差，分两轮估计得到。在高斯数量相同的条件下，UHR-GS优于作者所测试的各种独立打分规则。在单张RTX 3090上，相较于BoundedGS，UHR-GS在三个分辨率从61百万像素到340百万像素不等的航拍数据集上将平均LPIPS降低了25%至35%，同时也提升了道路标线等细长、明亮地面特征的F1分数。

---

## 516. Porting a Production CFD Code from Fortran to C++ Using a Self-Hosted LLM with Bitwise Validation

**arXiv ID:** 2612.30539 | [PDF](https://arxiv.org/pdf/2612.30539v1)

**作者:** Kengo Suzuki `[一作]` (Kyoto University), Ryoichi Kurose `[通讯]` (Kyoto University)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text` `Physics Related`

本案例研究考察了自托管大语言模型结合通用编程智能体能否胜任生产规模的代码移植工作，具体而言是将一个约11万行的真实计算流体力学 Fortran 代码转换为 C++。作者还探索了一种类似"氛围编程"（vibe coding）的方式，即在移植过程中人类仅提供指令，而不直接编写、修改或审查任何代码，包括测试脚本。研究采用自托管的 DeepSeek 系列模型配合 OpenCode 智能体，并以数值输出的逐位一致性作为验收标准，移植工作历时18个有效工作日，消耗约72亿个词元（其中70亿为缓存词元）。独立验证确认，在所测试的条件下，Fortran 与 C++ 实现产生了逐位一致的数值输出，表明大语言模型辅助移植与氛围编程两种方法均具可行性。不过作者指出，自托管大语言模型与智能体的稳定运行仍具挑战性，且逐位验证的有效性取决于所考察的具体测试条件与数值输出，这提示需要重视智能体可靠执行的保障以及验证条件的审慎选择。

---

## 517. Continual Learning via Activation Modulation

**arXiv ID:** 2612.30544 | [PDF](https://arxiv.org/pdf/2612.30544v1)

**作者:** Shlok Mehendale `[一作]` (Johns Hopkins University), Alan Yuille `[通讯]` (Johns Hopkins University)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Meta Learning` `Transformer` `Large Language Model` `Text` `Sequential` `Benchmark`

本文通过研究预训练Transformer中中间激活处的任务损失梯度，将其作为理解遗忘现象并约束后续学习的诊断工具，考察了持续学习问题。作者发现，在BERT中，恢复由梯度选出的方向能够挽回72%–93%的准确率损失，而这些方向仅占全参数微调时所产生的总激活漂移的7%–12%，这表明激活空间中很小一部分方向就承载了与先前任务相关的大部分信息。文中还通过局部分析推导了一种最坏情况下的一阶敏感度界，并考察了特征学习如何限制该界的准确性。当将这一分析用作训练时的约束条件时，在基于Qwen3-1.7B的15任务Long Sequence基准上，约束这些梯度选出的方向相比无约束训练使平均遗忘减少了22%。然而，在ConCon基准上，梯度投影虽提升了先前任务的准确率，但无混淆准确率仍接近随机水平，说明该约束并非在所有设置下都能完全防止遗忘。总体而言，这些发现将基于干预的遗忘诊断与一种无需重放先前数据的训练时约束联系了起来。

---

## 518. Controllable Synthetic Data for Data-Efficient Object Detection

**arXiv ID:** 2612.30551 | [PDF](https://arxiv.org/pdf/2612.30551v1)

**作者:** Jose R. Peña-Seco `[一作]` (University of Las Palmas de Gran Canaria), Nelson Monzón `[通讯]` (University of Las Palmas de Gran Canaria)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Data Synthesis` `Data-Centric Learning` `Prompt Engineering` `Image`

本文针对目标检测中数据稀缺与多样性不足的问题，提出了一种可控、免训练的合成数据增强流程，将结构化提示生成、现成图像合成模型与开放词汇伪标注相结合，无需对生成模型或标注模型进行任务特定的微调即可生成带标注的训练样本。该框架支持对环境、天气条件、目标类别和目标数量等属性进行可配置控制，从而实现训练数据的系统化多样化。作者在六个异构检测数据集上、在全数据和低数据两种设定下，结合多种检测器架构与容量进行评估，结果表明合成增强在大多数设定下均能提升检测性能，其中包括在 PASCAL VOC 上 AP50 提升 +9.0 个百分点，以及在 Vessels & Boats 工业海事数据集上 AP 提升最高 +7.2 个百分点。这些收益在低数据场景下尤为显著：在仅有 1,000 张真实图像的 PASCAL VOC 上，增强使 AP50 提升最高达 +35.4 个百分点；在 Vessels & Boats 上，使用三分之一真实图像并结合合成数据即可达到与完整真实训练集相当的 AP。对合成数据与真实数据之间特征空间差距的分析表明，合成增强的效用既取决于其与目标分布的兼容程度，也取决于可用真实数据的数量，这解释了该方法在某些领域比其他领域更为有效的原因。

---

## 519. Learning to Resist Poisoned Memories: An Empirical Analysis

**arXiv ID:** 2612.30670 | [PDF](https://arxiv.org/pdf/2612.30670v1)

**作者:** Qianshan Wei `[一作]` (Institute of Automation, Chinese Academy of Sciences), Qi Li `[通讯]` (Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Machine Learning` `Safty and Privacy` `Adversarial Attack` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text`

基于大语言模型的智能体会将先前经验作为记忆加以存储和复用，因而容易遭受记忆投毒攻击；现有的防护措施主要将其视为一个访问控制问题，在检索到的记忆进入智能体推理过程之前对其进行筛查，却未能教会行动策略在不可信信息仍留存于上下文中时应如何应对。为弥补这一空白，作者提出了同策略反事实反思（On-Policy Counterfactual Reflection，OPCR）——一种强化学习框架，将上下文记忆的可信性内化到行动策略本身之中：智能体被训练为在自身的同策略轨迹中反思记忆的使用方式，并将一组高质量的、经人工核验的上下文相关记忆使用标注转化为行为学习信号。反思仅在训练阶段使用，推理阶段即被移除，因此训练后的智能体通过其原有的任务接口运行，无需外部分类器或额外的模型调用。在 AgentPoison 和 MINJA 攻击设置下的实验表明，OPCR 能够显著削弱投毒记忆的行为影响并降低下游攻击成功率，同时保持干净任务的效用，在某些设置下甚至提升了任务准确率。这些结果提示记忆安全研究范式的一次转变：从筛选检索哪些记忆，转向对齐智能体在记忆已进入上下文之后如何使用记忆。

---

## 520. Off-the-Shelf CLIP and DINOv2 Embeddings for Ocular Age and Gender Estimation

**arXiv ID:** 2612.30668 | [PDF](https://arxiv.org/pdf/2612.30668v1)

**作者:** Mahmoud Alibrahim `[一作]` (Halmstad University), Fernando Alonso-Fernandez `[通讯]` (Halmstad University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Representation Learning` `Transformer` `Vision Language Model` `Image` `Biomedical Data`

本研究考察通用基础模型CLIP与DINOv2所提供的冻结视觉嵌入能否在不对特征提取器进行任何任务特定适配的情况下，用于眼部软生物特征估计——具体而言即从眼部区域预测年龄与性别。该方法在这些嵌入之上评估了四种下游分类方法：线性支持向量机（LinearSVC）、五样本支持向量机、五样本余弦相似度，以及与由完整训练集计算的类均值嵌入之间的余弦相似度。实验在Adience数据库中从11,299张人脸图像提取出的22,598张眼部图像上进行，并遵循其预设的五折交叉验证协议。使用DINOv2嵌入时，LinearSVC取得了最高的总体准确率，性别分类达到75.21%，年龄组分类达到43.04%。均值向量余弦相似度在性别分类上的表现与LinearSVC较为接近，且无需训练任何分类器，而年龄估计在所有方法中都明显更具挑战性。尽管CLIP与DINOv2的总体准确率相近，但DINOv2取得了更高的宏平均年龄准确率（38.96%，而CLIP为34.05%），表明两种嵌入空间在不同年龄组上呈现出不同的性能模式。这些结果证明了现成基础模型表征在眼部软生物特征估计方面的潜力，同时凸显了逐类评估的重要性，以揭示仅凭总体准确率可能被掩盖的差异。

---

## 521. Can Action-Free Vision Mislead World-Action Models?

**arXiv ID:** 2612.30659 | [PDF](https://arxiv.org/pdf/2612.30659v1)

**作者:** Zihang Lyu `[一作]` (The Hong Kong Polytechnic University), Cong Zhang `[通讯]` (Shandong University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Adversarial Attack` `Representation Learning` `World Model` `Vision-Language-Action Model` `Video` `Image` `Multimodality`

世界-动作模型（WAM）通过联合预测未来观测与动作进行训练，并可利用无动作标注的视频来提升策略学习效果，但此类视频可能包含动作标注示范中不存在的视觉条件。本工作研究了仅凭未来监督是否足以误导WAM：在仿真环境中，作者为部分训练样本添加视觉标记，移除其动作标签，并将其未来目标替换为静态场景，同时保持其余动作标签不变。结果显示，以静态目标替代真实未来目标进行训练后，带标记样本下的成功率从95.5%降至0.2%，而干净任务的成功率保持不变，表明模型学会了将该标记与静态未来相关联。为检验这种关联是否必然导致策略失效，作者改变了动作标签的分布位置，发现在固定标签预算下，将标签置于带标记样本上可抑制该失效，而将同等数量的标签置于无标记样本上则不能；然而，被抑制的模型在带标记条件下仍预测出近乎静态的未来。该失效现象及其抑制方式在不同WAM架构以及真实机器人实验中均重复出现，说明仅凭未来监督就可能悄然误导WAM策略，且动作标签的分布位置决定了所学关联是否会在行为中体现出来，这表明未来预测能力与策略可靠性是评估WAM的两个不同维度。

---

## 522. Gated Task Arithmetic: Controlling Task-Specific Input Information Flow in Model Merging

**arXiv ID:** 2612.30663 | [PDF](https://arxiv.org/pdf/2612.30663v1)

**作者:** Seungho Lee `[一作]`, Seung-Hoon Na `[通讯]`

**关键词:** `Machine Learning` `Classification` `Optimization` `Transformer` `Large Language Model` `Image` `Text`

本文研究了无数据模型融合（data-free model merging）这一难题，即在无法访问原始训练数据的情况下将多个微调模型合并为一个模型，其核心关注点在于在保留各任务特定知识的同时降低任务向量之间的干扰。现有方法在修改任务向量时并未显式控制其所作用的输入表示，因此合并后每个任务向量都可能意外地作用于与其他任务相关的表示。为此，作者提出了门控任务算术（Gated Task Arithmetic，GTA）方法：为每个任务向量分配一个任务特定的输入门控，构成门控任务向量后再求和。每个门控均通过一个基于任务向量缩放右奇异向量推导出的 PSI 代理损失进行优化，优化从单位矩阵出发，目标是保留本任务自身的输入表示并抑制其他任务的输入表示。这些门控可被吸收进融合后的权重中，因而在推理阶段不引入任何额外计算开销。作者从理论上刻画了行共享 Adam 类更新下有限步优化的保单位谱偏置（identity-preserving spectral bias），并证明当以任务向量的 Gram 矩阵作为协方差估计时，最优的 PSI 门控可导出闭式的 ACTMat 融合形式。在 ViT 图像分类、LLaMA 文本分类和 Qwen2 推理任务上的实证评估表明，在包含 20 个任务的 ViT-B/16 基准上，GTA 取得了 83.38% 的平均准确率和 74.1% 的任务恢复率，而 TSV 方法分别为 78.31% 和 58.1%。

---

## 523. No Coding Advantage Implies no No-signaling Advantage

**arXiv ID:** 2612.30675 | [PDF](https://arxiv.org/pdf/2612.30675v1)

**作者:** Apurva Dhingra `[一作]` (Indian Institute of Technology Bombay), Ankur A. Kulkarni `[通讯]` (Indian Institute of Technology Bombay)

**关键词:** `Information Theory` `Physics Related`

本文研究了无编码传输的最优性与通信系统中非局域资源（如量子纠缠）所带来的增益之间的关系。众所周知，在点对点通信中，无编码传输的性能通常显著劣于编码传输，这一现象被称为编码增益；然而，当信源与信道在概率意义上相匹配时，无编码传输在任意有限码长下都是最优的。作者证明，无编码传输的这一最优性还意味着，在任意有限码长下，使用无信号辅助码或纠缠辅助码均不存在任何优势。支撑该结果的关键技术机制在于证明：每一个无信号辅助码都满足数据处理不等式。

---

## 524. Edge-Aware Constrained Graph Hamiltonian Networks for Chaotic Dynamics Prediction

**arXiv ID:** 2612.30612 | [PDF](https://arxiv.org/pdf/2612.30612v1)

**作者:** Ruibiao Zhu `[一作]` (Australian National University), Sichao Li `[通讯]` (University of Sydney)

**关键词:** `Machine Learning` `Graph Neural Network` `Ordinary Differential Equation` `Graph` `Time Series` `Physics Related`

由于微小状态误差的快速放大、具有结构性和状态依赖性的相互作用，以及通用神经预测器往往违背能量一致性，混沌力学系统的精确预测仍然是一项挑战。为解决这些难题，本文提出了边感知约束图哈密顿网络（Edge-Aware Constrained Graph Hamiltonian Networks，ECGHN）框架，该框架将物理部件表示为节点，并通过有向的、边感知的消息传递来建模成对耦合。该方法针对引力三体问题编码相对位移，针对真实实验中的双摆编码角度差，利用发送方与接收方关联矩阵聚合相互作用，并引入显式的能量损失项以对所学动力学进行正则化。在由龙格-库塔（RK4）方法生成的三体轨迹以及真实双摆测量数据上的评估表明，与哈密顿神经网络（HNN）、哈密顿图网络（HGN）和HNN-Transformer等基线方法相比，ECGHN在这两类混沌任务上均提升了位置预测精度并显著降低了能量误差。消融实验进一步考察了守恒正则化强度与激活函数选择的影响；作者据此得出结论：边感知的哈密顿消息传递能够改善混沌动力学的预测，并据此展望了未来在更强的守恒性保证以及保结构扩展方面的研究方向。

---

## 525. Agentic Proofreading for Live-Cell Microscopy Tracking

**arXiv ID:** 2612.30657 | [PDF](https://arxiv.org/pdf/2612.30657v1)

**作者:** Yu Zhou `[一作]` (Leibniz-Institut für Analytische Wissenschaften), Jianxu Chen `[通讯]` (Leibniz-Institut für Analytische Wissenschaften)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Object Detection` `Segmentation` `Transformer` `Vision Language Model` `Agentic AI` `Supervised Fine-Tuning` `Image` `Video` `Biomedical Data` `Multimodality` `Benchmark`

延时显微成像中的活细胞追踪是生物医学研究中分析细胞迁移、增殖和谱系动态的关键任务，然而主流分析软件仍依赖"先分割后连接"的两阶段流程，上游分割产生的误差（如细胞粘连、碎片化分割和漏检）会传导至下游，引发连接错误和分裂判定失败，而仅依靠误差感知的连接算法无法彻底解决这些问题，致使可靠追踪仍成为一种需要反复重训练、人工比对算法和手动校正的人在回路过程。为减轻这种繁琐的人工校对负担，作者提出了一个视觉-语言模型（VLM）智能体框架，通过协同处理分割、连接和分裂错误来修复初始追踪结果。该方法包含三个方面：其一，构建智能体式修复工具链，赋予VLM调用工具主动检查细胞形态与运动轨迹并直接纠正追踪错误的能力；其二，构建多数据集的追踪-修复基准，用于系统评估当前VLM在不同成像模态和细胞类型上处理追踪错误的能力；其三，对一个轻量级开源权重VLM进行微调以支持本地部署，据报道其性能与专有前沿模型的差距缩小，并能泛化至未见数据集。作者将本工作定位为弥合自动化细胞追踪与生物医学研究中可靠的下游定量分析之间差距的一步。

---

## 526. Compile-Time Loading Calibration for Tall ReRAM Crossbars with 2-Bit Block-Scaled Weights

**arXiv ID:** 2612.30649 | [PDF](https://arxiv.org/pdf/2612.30649v1)

**作者:** Shaivi Nandi `[一作]` (International Institute of Information Technology Bangalore), Madhav Rao `[通讯]` (International Institute of Information Technology Bangalore)

**关键词:** `Hardware Architecture` `Classification` `Computational Efficiency` `Optimization` `Convolutional Neural Network` `Image`

本文研究了模拟存内计算（CIM）加速器中激进权重量化的难题，具体针对高纵横比交叉阵列（crossbar）子块（tile）上的2比特块浮点权重（FP2-E1M0，五个有符号电平映射到差分2T2R ReRAM对上，使用三种物理电导状态）。一个根本性的约束在于：每个交叉阵列列产生一个求和电流，仅携带单一的共享尺度因子，从而将块大小锁定为子块高度；虽然高子块（M ≥ 128）可以摊销ADC开销，但会暴露出严重的确定性欧姆负载效应，使位线电流衰减1/(1 + R_s G_col)倍。作者提出在编译期为每条位线生成一个4比特校正码，以数字方式抵消该衰减，无需校准数据或重新训练，因为G_col在编程后即固定不变。当与量化感知训练（块大小等于子块高度、4比特激活值、6比特ADC）结合使用时，128行子块在CIFAR-10 ResNet-18上达到91.96 ± 0.19%的准确率——与其数字上限仅相差0.25个百分点——子块能效为108.1 TOPS/W，相比经过校准的32行子块提升2.8倍。若无该校正，M=128时的负载效应会使原始准确率骤降至24.2%。该方法在分布式导线电阻和高阻值单元条件下进一步得到验证：将位线常数拟合到编译时电阻网格，在M高达256时准确率与集总模型相差在0.14个百分点以内；在一年期标称电导漂移条件下，通过根据经过时间和漂移指数更新常数，可在无需阵列回读的情况下将准确率维持在与上限相差0.75个百分点以内。

---

## 527. Compression, Selection, and Gating: Towards Efficient Medical Image De-annotation

**arXiv ID:** 2612.30647 | [PDF](https://arxiv.org/pdf/2612.30647v1)

**作者:** Tao Huang `[一作]` (Wuhan University), Jing Zhang `[通讯]` (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Compression` `Computational Efficiency` `Transformer` `Diffusion model` `Auto Encoder` `Image` `Multimodality` `Biomedical Data` `Magnetic Resonance Imaging` `Computed Tomography` `Ultrasound`

医学影像上的临床标注可能遮蔽潜在解剖结构并引入虚假相关性，而去除这些标注需要解剖学上连贯的修复。现有的两阶段像素空间重建方法依赖预测掩膜来界定修复区域，这会导致定位误差直接传播到恢复内容中；相比之下，基于扩散模型的潜空间修复以较低的计算代价提供了有前景的高保真度方案。表征自编码器（RAE）利用预训练视觉编码器的特征重建图像，但通用视觉编码器可能无法充分捕捉医学影像特征，且由此产生的高维词元使扩散过程代价高昂。针对这些问题，作者提出了CSG（压缩、选择与门控）——一种面向多模态医学影像标注去除的冗余感知潜空间扩散框架，其中压缩模块去除冗余潜通道，选择模块识别关键区域，门控模块在各通道间分配修复容量，从而将扩散计算集中于受标注影响的区域，同时保留解剖上下文，且在推理阶段无需掩膜输入。在真实临床超声数据以及带有合成标注的CT、MRI和X射线数据上的评估表明，CSG取得了优异的重建与标注区域修复效果；相对于全网格的Plain变体，它将每步解耦扩散Transformer（DDT）的计算量降低了98%，将完整轨迹的浮点运算量降低了87%。

---

## 528. Experimental Study of Co- and Counter-Propagating DWDM Penalties on DAS Noise Floor in a Three-ROADM Metro Network

**arXiv ID:** 2612.30625 | [PDF](https://arxiv.org/pdf/2612.30625v1)

**作者:** Pardis Yavari `[一作]` (Trinity College Dublin), Marco Ruffini `[通讯]` (Trinity College Dublin)

**关键词:** `Networking and Internet Architecture` `Physics Related`

这项实验研究考察了在75公里、含三个ROADM的城域网络中，DWDM引起的非线性对分布式声传感（DAS）噪声底的损伤，并研究了同向传输与反向传输配置如何影响系统性能。作者报告称，DWDM引起的DAS噪声底损伤在反向传输方向上更大，这与DAS引起的DWDM损伤所观察到的行为相反。此外，这些损伤对单通道功率和通道数量表现出强烈的依赖性，凸显了这些参数在城域网络部署中管理非线性相互作用的重要性。

---

## 529. Solis: Streaming Unified World Models for Robotic Interaction

**arXiv ID:** 2612.30630 | [PDF](https://arxiv.org/pdf/2612.30630v1)

**作者:** Chenming Zhang `[一作]` (Xi'an Jiaotong University), Nanning Zheng `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Robotics` `Generation` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Diffusion model` `World Model` `Video` `Multimodality` `Sequential` `Benchmark`

本文提出了 Solis，一个面向机器人交互的流式统一世界模型，它在单一的视频扩散 Transformer 中联合建模观测、动作与由进度导出的价值，使同一模型可根据所采用的条件输入分别承担仿真、规划或评估的角色。为在不付出每次观测后重启扩散采样代价的情况下实现高效闭环反馈，该模型采用了时间块因果注意力，并以独立采样的分块噪声水平进行预训练；在推理阶段，滚动扩散调度使未来的视频、动作和价值分块维持在逐步递增的噪声水平上，从而让最前面的分块可被执行，而后续分块保持部分去噪状态；执行之后，时域随新的观测向前滚动，并引入新的噪声分块，在不增加额外计算开销的前提下提高了反馈频率。通过跨本体预训练以及针对各基准的后训练，Solis 在 LIBERO 四个套件上取得了 98.4% 的平均闭环成功率，在 RoboTwin 2.0 的全部 50 项任务上，清洁场景下的平均成功率为 88.94%，随机化场景下为 87.60%。该模型还展现出强大的未来预测能力，并能为任务评估提供准确的价值估计。

---

## 530. RPL: Training-Free Packet-Loss Resilience for Stateful Neural Video Codecs via Reference-State Isolation and Causal Control

**arXiv ID:** 2612.30639 | [PDF](https://arxiv.org/pdf/2612.30639v1)

**作者:** Yihang Dai `[一作]` (Nanjing University), Zhipeng Wang `[通讯]` (Nanjing University)

**关键词:** `Networking and Internet Architecture` `Compression` `Computational Efficiency` `Recurrent Neural Network` `Video`

UDP 丢包会破坏有状态神经视频编解码器，因为显示播放与循环熵状态紧密耦合。作者提出 RPL——一种免训练的传输与参考隔离层，它通过一个六钩子适配器封装三种未经修改的编解码器（MLVC、DCVC-RT 和 MLVC-S），利用线路/父级哈希与精确的 rANS 终止校验，将只读前缀显示（基于克隆参考）与经过校验的已解码图像缓冲区（DPB）分离开来。因果型 RPL 变体进一步引入了 4 秒参考租约、有界回滚、自适应 Reed-Solomon 修复以及因果质量调度。在 RTX 5090 上使用官方 MLVC 对 12 个实时 LTE 会话进行评估，因果 RPL 在相同线路开销下相比 RS+PLI 提升 +15.4 VMAF，并将卡顿减少五倍以上（8.2% 对 43.5%，P95 冻结时间为 237 毫秒对 1.74 秒）；相比 RS+PLI 与重试的组合，还额外提升 +4.2 VMAF 且卡顿减半。与实时 CPU 版 VP9-LTR 基线相比，RPL 在全部 12 个会话中高出 12.0 VMAF，并在擦除训练的 GRACE 模型超出 40 毫秒 GPU 预算的场景下维持 720p25 播放、卡顿率 5.7%。值得注意的是，在严格隔离条件下，未经修改的官方 MLVC 在 12 个会话中的 11 个以及全部 4 个片段上比经过擦除微调的检查点（Step200）高出 +2.0 VMAF，作者将此归因于使用冻结熵表进行微调使干净 P 帧负载膨胀了 7.2%。在完全无需重训练的情况下，RPL 还在 RTX 4090 上为 DCVC-RT 带来 +11.2 VMAF 的提升，在 RTX 5090 上带来 +11.4 VMAF 的提升（共 20 组配对试验），并在 23,340 个实时状态中未观察到任何 DPB 不匹配。

---

## 531. CrossTTT: Cross-Embodiment Adaptation via Task-Agnostic Test-Time Training

**arXiv ID:** 2612.30624 | [PDF](https://arxiv.org/pdf/2612.30624v1)

**作者:** Shengzhe Gan `[一作]` (Southern University of Science and Technology), Fangneng Zhan `[通讯]` (The Hong Kong University of Science and Technology)

**关键词:** `Robotics` `Domain Adaptation` `Robotic Intelligence` `Meta Learning` `Representation Learning` `Image` `Multimodality` `Sequential` `Benchmark`

更换机械臂或夹爪会同时改变策略所接收的视觉观测以及给定指令所产生的运动，从而带来跨本体（cross-embodiment）适配的挑战。CrossTTT 通过利用机器人在自身运动过程中记录的、与具体任务无关的观测和指令来适配预训练策略，无需下游任务的示教数据。该方法将感知与动作都条件化于一个低维的本体表征之上，该表征是跨任务元训练得到的：对每个训练用机器人而言，通过根据观测到的状态转移去预测所记录的指令来更新该表征，并以适配后策略在同一机器人留出数据上的动作预测误差来监督这一更新规则。在部署阶段，新机器人的表征在网络权重全部冻结的情况下被优化，随后在任务执行过程中保持固定。作者还提出了 CrossTTT-Bench，这是一个涵盖十种机械臂与六种夹爪共 60 种组合、横跨 11 项仿真操作任务的基准，并报告称在 8 块 RTX 5090 GPU 上，四次更新处理 8 个实例仅需 1.14 秒。在机械臂未见而夹爪已知的设置下，闭环成功率从 47.73% 提升至 62.12%。

---

## 532. Time-Varying Propagation Graph Construction for Semantic Model Dissemination

**arXiv ID:** 2612.30615 | [PDF](https://arxiv.org/pdf/2612.30615v1)

**作者:** Xiujuan Xu `[一作]` (Dalian University of Technology), Zhehuan Zhao `[通讯]` (Dalian University of Technology)

**关键词:** `Networking and Internet Architecture` `Optimization` `Federated Learning` `Graph Neural Network` `Graph` `Time Series` `Review/Survey Paper`

本文研究了语义原生无线网络中语义模型分发所面临的挑战：模型切片与知识增量需要在异构节点、间歇性链路和不断演变的任务之间进行传递，且只有当接收方能够在任务发生变化之前完成对分发对象的融合与应用时，这种分发才具有实际意义。作者认为，传统的网络图模型仅刻画连通性、容量和时延，不足以适用于该场景，因为语义模型分发还额外要求将兼容性、新鲜度以及接收方的就绪状态纳入考量。为弥补这一不足，本文融合了时变网络、时变图、容延迟网络、语义通信以及信息年龄（Age of Information）等研究方向的思想，将其整合为统一的时变传播图（TVPG）框架。所提出的TVPG旨在支持切片调度、中继选择、协作缓存和协议自适应等任务，为与语义模型交付相关的传播动态提供更为全面的表征。本文属于综述与概念性整合工作，而非实证评估，因此未报告定量性能增益。

---

## 533. Recovering Unlearned Information in LLMs via Inter-Layer Guidance Decoding

**arXiv ID:** 2612.30611 | [PDF](https://arxiv.org/pdf/2612.30611v1)

**作者:** Wenxuan Li `[一作]` (Fudan University), Min Yang `[通讯]` (Fudan University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

大语言模型遗忘（unlearning）旨在无需完整重训练的前提下移除预训练阶段引入的敏感或受版权保护的知识，但已有研究表明，遗忘后有限的更新即可恢复本应被遗忘的内容。本文通过追踪生成过程中各层与目标相关的信号，探究这种可逆性的内在机制，发现后层呈现出清晰的"先升后降"模式：目标信号在偏后的中间层逐步增强，并在最后一层之前达到峰值，随后在最终解码步骤被急剧抑制，这表明遗忘效果仅停留在表面，并暴露出一条推理阶段的恢复通道。基于这一突变现象，作者提出了层间引导解码（Inter-Layer Guidance Decoding，IGD），该方法在推理时无需任何参数更新，通过复用抑制前的证据来恢复目标信息；作者进一步观察到一种"中心概念召回"模式，即与目标相关的共享概念在中间层涌现，由此提出带概念注入的IGD（IGD-CI），通过放大中间层信号进一步提升恢复效果。在三个基准测试和多种遗忘范式上的实验表明，IGD-base可带来最高13.6个百分点的提升，而在Harry Potter数据集上IGD-CI进一步提升27.3个百分点，在TOFU和WMDP上同样取得优异结果，证实了逐层推理时恢复可作为大语言模型遗忘的一种实际攻击面。

---

## 534. Information-Enhanced Stackelberg Security Games: A Quantitative Information Flow Approach

**arXiv ID:** 2612.30606 | [PDF](https://arxiv.org/pdf/2612.30606v1)

**作者:** Pasquale Malacaria `[一作]` (Queen Mary University of London), S. Destyny Ho `[通讯]` (University of Exeter)

**关键词:** `Cryptography and Security` `Optimization` `Safty and Privacy` `Adversarial Attack` `Large Language Model` `Agentic AI` `Graph`

本文提出了信息增强的Stackelberg安全博弈（information-enhanced Stackelberg security games）框架：防御者承诺采用某一传感器以及一份用于购买安全控制的条件计划，而攻击者在观察到所部署的防护措施后选择其后续行动。传感器被建模为信道，其贡献通过定量信息流（Quantitative Information Flow）加以解释：在具有固定可行防护组合集的贝叶斯风险模型下，最优期望风险的降低量等于与防御者收益函数相关的可加性泄漏。理论结果包括界定传感器可能收益上界的"奇迹定理"（miracle theorem）、作为传感器优劣充分条件的Blackwell序，以及用于组合多个传感器的信道复合；作者还将该设定与序贯干预情形区分开来——在后者中，观测之间的购买行为可能改变后续问题。对于所考虑的这类攻击图，文中给出了采用依赖报告的防护动作与共享干扰成本的混合整数线性规划模型。在一个由协作式机器学习服务构成的容器化模型（涵盖数据泄露、模型篡改与未授权算力占用）上的评估表明，在相同干扰预算下，引入传感器信息的防护组合相比不含传感器信息的防护能够降低风险。使用本地语言模型智能体开展的实验验证了防护控制能够强制执行攻击图中所表示的限制，且能力较强的自主智能体能够达成理论预测的攻击成功率，而能力较弱的智能体则表现为有限理性攻击者，未能利用部分可用攻击路径。将其他决策程序与MILP最优解进行比较后发现，部分启发式方法可实现接近最优的防护效果，而另一些则留下更大的风险暴露。

---

## 535. Near-Tight Dynamic Well-Separated Pair Decompositions on Grids and Unit Disk Graphs

**arXiv ID:** 2612.30603 | [PDF](https://arxiv.org/pdf/2612.30603v1)

**作者:** Sarita de Berg `[一作]` (IT University of Copenhagen), Johanne M. Vistisen `[通讯]`

**关键词:** `Computational Geometry` `Computational Efficiency` `Optimization` `Graph`

本文研究了两类图的全动态良好分离对分解（WSPD）：网格图（整数网格的子图）和单位圆盘交集图，其中显式维护顶点或圆盘的一个 (1/ε)-WSPD。对于网格图，动态 WSPD 的大小为 O(ε⁻²N log N)，顶点与边的插入和删除的摊还更新时间为 O((ε⁻¹√n + ε⁻²m) log² N)，其中 N 为当前顶点数，n 和 m 分别表示每次更新后最大连通分量和次大连通分量的规模。对于单位圆盘交集图，WSPD 的大小为 O(ε⁻⁴N log N)，插入或删除一个圆盘的摊还时间为 O(ε⁻⁸(ρ + √n + m) log² N)，其中 ρ 是欧氏平面中点的显式动态 (1/ε)-WSPD 的更新时间。作者还给出了一个互补的下界，表明对所有的 (n, m) 和足够小的 ε，都存在仅相差恰好一条边或一个圆盘的一对图，其 WSPD 必然相差 Ω(min{nm, ε⁻¹√n + ε⁻²m}) 个对，从而说明上述上界是近乎紧致的。

---

## 536. A Needle in a Haystack: Defending Federated Learning Backdoor Attacks via Orthogonal Subnetwork Pruning

**arXiv ID:** 2612.30664 | [PDF](https://arxiv.org/pdf/2612.30664v1)

**作者:** Zihan Ma `[一作]` (Southeast University), Junzhou Luo `[通讯]` (Southeast University)

**关键词:** `Machine Learning` `Federated Learning` `Anomaly Detection` `Adversarial Attack`

联邦学习能够在保护数据隐私的同时实现协同模型训练，但仍易受后门攻击威胁——恶意客户端会向全局模型注入后门更新；由于良性客户端更新具有噪声大、异构性强的特点，后门模式往往被掩盖，使得此类攻击难以检测。为此，作者提出了Peeler，一种轻量级的后门防御框架，其核心思想是在客户端提交的更新中动态分离出与恶意权重正态正交的良性模型权重，从而识别后门。Peeler利用电路发现（circuit discovery）技术剪除与主任务相关的子网络，并采用基于梯度的层选择方法剔除对后门目标适配非关键的层，随后将剩余参数展平为特征向量，以便在客户端提交的模型更新之间进行基于距离的异常检测。作者还通过基于神经正切核（NTK）的理论分析为该方法的设计提供了支撑，表明Peeler能够有效保留与后门相关的权重同时过滤掉良性权重。在多种场景及最新防御基准的实验评估中，Peeler将攻击成功率（ASR）平均降至2.79%，显著优于此前最优防御方法FLAME的11.48%；即使在高度异构的数据分布下（Dirichlet参数α=0.3），Peeler的攻击成功率仅为10.4%，而此前最优防御方法FLTracer为27.3%。

---

## 537. AeroDive: Skydive as a Zero-Shot Pilot for Aerial Vision-Language Navigation

**arXiv ID:** 2612.30655 | [PDF](https://arxiv.org/pdf/2612.30655v1)

**作者:** Jiabin Lou `[一作]` (Zhejiang University), Wenjun Wu `[通讯]` (Beihang University)

**关键词:** `Robotics` `Robotic Intelligence` `Autonomous Driving` `Vision Language Model` `Vision-Language-Action Model` `Multimodality`

空中视觉语言导航面临这样一个挑战：用于区分目标的地标可能在目标的更精细细节变得可见之前就已离开相机视野。为解决这一问题，研究者提出了 AeroDive，这是一个零样本框架，它利用 Skydive 来操控一架模拟无人机作为机器人使用代理，将五种同步视图与运动反馈相结合，以规划短路径、选择深度引导下降的地点，并在近距离观察后决定是否停止。对于连续飞行，研究者根据操控者能够组合所需视图的最早位置以及推理与制动所需的距离，推导出了一个速度上界。作者将下降地点的选择与最终悬停位置联系起来，并分析了 1,750 个决策，以区分跟踪误差、未成功接近和错误停止。在 TravelUAV 未见物体（UO）划分数据集上，AeroDive 取得了 57.89% 的成功率，以及 50.21% 的路径长度加权成功率（SPL）。

---

## 538. Local Incompatibility of Entropy Rates for Hidden Markov Models under Embeddings

**arXiv ID:** 2612.30651 | [PDF](https://arxiv.org/pdf/2612.30651v1)

**作者:** Shun Watanabe `[一作]` `[通讯]` (Tokyo University of Agriculture and Technology), Shun Watanabe (Tokyo University of Agriculture and Technology)

**关键词:** `Information Theory` `Sequential`

本文研究隐马尔可夫模型（HMM）的熵率是否存在类似于普通马尔可夫链那种著名的单字母紧凑刻画。作者引入了一种在嵌入到高阶马尔可夫链意义下的局部相容性条件，作为排除具有某些理想性质的刻画的一种工具，且无需将注意力局限于某种特定的表示代数形式。他们首先证明，普通马尔可夫链熵率的单字母刻画满足该局部相容性条件。与之相反，他们证明了HMM可能违反这一条件：对每个 m ≥ 2，他们构造了一个二元一阶马尔可夫链的 m 阶扰动，该扰动保持任意 m 个连续符号块的分布不变，却在一阶意义上改变了二元删除信道输出的熵率。这一结果表明，此类HMM的熵率不存在满足高阶嵌入下局部相容性的刻画，从而确立了普通马尔可夫链与HMM在熵率结构上的根本区别。

---

## 539. PSWS: Learning Predictive Semantic World State for Multimodal Understanding

**arXiv ID:** 2612.30646 | [PDF](https://arxiv.org/pdf/2612.30646v1)

**作者:** Chunlei Meng `[一作]` (Fudan University), Zhongxue Gan `[通讯]` (Fudan University)

**关键词:** `Multimedia` `Recognition` `Representation Learning` `Transformer` `Contrastive Learning` `World Model` `Text` `Audio` `Multimodality`

许多多模态理解模型仅针对识别当前观测的语义标签来优化表征，但此类监督并未显式要求表征保留可用于预测后续语义变化的证据。这一局限被形式化为语义转移混叠（Semantic Transition Aliasing, STA）：即当前标签相同但下一标签转移不同的历史序列，在所学状态空间中可能仍未能被充分区分。为解决该问题，本文提出了预测性语义世界状态（Predictive Semantic World State, PSWS）模型，它是一个以任务为导向、无需动作的预测性语义状态模型，仅依据过去的文本、声学与视觉观测推断当前状态，并在推理阶段不访问未来观测的情况下预测其一步演化。PSWS 通过专门的潜在查询将当前语义证据与面向转移的证据解耦，使用证据条件化路由器预测与模态及交互方式相关的状态增量，并将预测状态与仅在训练阶段可用的指数滑动平均（EMA）编码的未来目标对齐，同时借助共享解码器将当前状态与预测状态共同锚定在同一标签空间中。作者报告称，在与监督信号和模态相匹配的基线所构成的统一因果协议下，PSWS 相较于当前识别类方法有所提升，并在未来标签预测和变化转移性能上取得增益；即使最强的受控基线采用相同的对比目标在转移特征上进行训练，PSWS 的未来预测优势依然存在。此外，作者还对转移分离度、路由行为、统计可靠性以及计算开销进行了补充分析。

---

## 540. Singleton Bounds and Optimal Stabilizer Constructions for Quantum Rank-Metric Codes

**arXiv ID:** 2612.30645 | [PDF](https://arxiv.org/pdf/2612.30645v1)

**作者:** Ryutaroh Matsumoto `[一作]` (Institute of Science Tokyo), Ferruh Özbudak `[通讯]` (Sabanci University)

**关键词:** `Information Theory` `Physics Related`

本文针对量子秩度量码建立了 Singleton 型界并给出了最优稳定子构造，其中在 n 层、每层 m 个维数为 q 的 qudit 上出现的 Pauli 误差，通过其 n × 2m 标签矩阵在 F_q 上的秩来度量。作者证明：最小秩距离 d ≥ 1 可以在某个维数 K > 1 上达到，当且仅当 max(n, 2m)(d − 1) < mn，且所有量子码中此类 K 的最大值为 q^{mn − max(n,2m)(d−1)}。当 d ≥ 2 时，稳定子码恰好达到该维数当且仅当其校验空间是一个可加的最大秩距离（MRD）码；对任意可行布局上的最优 F_q-线性校验，可通过用统一的缩放迹坐标规则扩张 Hermitian（n ≤ 2m）或辛（n ≥ 2m）自正交 Gabidulin 码而得到。对于具有扇区距离 d_X 与 d_Z 的可加 CSS 码，本文证明了界 log_q K ≤ mn − max(m, n)(d_X + d_Z − 2)，且等号成立当且仅当每个非零扇区校验空间均为 MRD 码；值得注意的是，即使某个扇区校验空间不是 F_q-线性的，等号仍可能成立。一般的维数界可由一个校验空间在给定坐标下不可分解为 C_X × C_Z 的稳定子码达到，而在该距离上存在达到一般界的可加 CSS 码当且仅当 n ≤ m。最后，Kim 等人的列界可由稳定子码达到，当且仅当 d 为奇数且 n ≥ 2m，或 d = 2 且 n ≤ 2m。

---

## 541. When Medical Attributes Disagree: Testing Query-Specific Visual Judgment in Vision-Language Models

**arXiv ID:** 2612.30638 | [PDF](https://arxiv.org/pdf/2612.30638v1)

**作者:** Ruibo Hou `[一作]` (Ritsumeikan University), Wenhao Xu `[通讯]` (Ritsumeikan University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Image` `Multimodality` `Biomedical Data` `Computed Tomography` `Ultrasound` `Benchmark`

本研究考察了视觉-语言模型在同一图像对上正确完成两项属性比较的频率，具体询问两个肺结节中哪一个毛刺征更明显、哪一个分叶征更明显，其中正确答案在两个问题上可能是同一幅图像，也可能分别是不同的图像。研究评估了来自Qwen3-VL和Gemma系列的五个开放权重模型（四个通用模型和一个医学适配模型），在涵盖肺部CT、皮肤镜检查和乳腺超声的344个图像对上进行了测试，其中CT模型每个结节仅接收一个轴位层面，而人类阅片者则对原始检查进行评阅。在包含两个问题的183个图像对中，参考标注显示91对倾向于同一幅图像、92对倾向于不同图像；当参考选项一致时，五个模型在两问题上均回答正确的比例（91对中为45–52对）高于选项不一致时（92对中为11–28对），两组间单问题平均准确率相差4.0–15.4个百分点，联合准确率相差25.6–37.5个百分点。在参考选项不一致的图像对中，对生成答案进行多数投票可在460个模型-图像对观测中同时解决两个问题，且在该子集上投票与概率平均在528个选项中仅有1个选择结果不同。作者提出了联合准确率这一指标，用于反映在具有两个可判定选项的图像对上两项比较同时正确的频率，并辅以覆盖率指标，表明所有图像对中有多大比例被纳入该估计。

---

## 542. Reliability-Aware Contactless Electrocardiogram Monitoring via End-to-End Learning From Raw FMCW Radar Signals

**arXiv ID:** 2612.30614 | [PDF](https://arxiv.org/pdf/2612.30614v1)

**作者:** Jiawei Jia `[一作]` (University of Leeds), Zhi-qiang Zhang `[通讯]` (University of Leeds)

**关键词:** `Machine Learning` `Anomaly Detection` `Representation Learning` `Biomedical Data` `Time Series` `Electrocardiogram`

皮肤电极式心电监测在长时间使用时会引起不适，而调频连续波（FMCW）雷达虽可在无皮肤接触的条件下重建心电，但身体运动极易污染雷达信号中微弱的心脏成分，且错误重建的结果可能与正确结果同样貌似可信。为解决这一问题，作者提出一种可靠性感知的非接触式心电监测方法，在输出连续心电波形的同时给出经校准的逐秒可靠性评分。该方法采用端到端的双分支网络，直接从原始雷达信号中重建心电波形并检测心跳：前端分支逐帧跟踪胸廓并在胸部采样多个点，心跳分支则读取波形分支的特征，从而将心跳检测与波形重建解耦。可靠性评分通过结合网络输出中的检测置信度、漏搏证据和间期偏差来计算，遵循医疗器械所采用的逐搏比对范式。对七名健康受试者在静坐和前倾两种状态下的实验表明，与参考心电的中位相关系数分别为0.940和0.858。在无身体运动时，逐秒准确率达99.8%，且所有错误秒均落在可靠性评分最低的5%秒数之中；在存在身体运动时，可靠性评分不低于0.9的秒（约占全部秒数的40%）准确率达98.7%，表明该方法即使在身体运动情况下也能支持稳定的心电监测，且其逐秒可靠性评分能有效识别错误秒。

---

## 543. Dormant Agent: Stealthy Cross-Agent Attacks in VLM-Based Multi-Agent Systems via Emotion Steering

**arXiv ID:** 2612.30602 | [PDF](https://arxiv.org/pdf/2612.30602v1)

**作者:** Junhui Wang `[一作]` (Jinan University), Saiqin Long `[通讯]` (Jinan University)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Transformer` `Vision Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Image` `Text` `Multimodality`

本文研究基于视觉语言模型（VLM）的多智能体系统中的一种跨智能体攻击场景：攻击者若知晓或事先植入了一个未经修改的下游智能体（称为"休眠智能体"），即可在不进行任何恶意微调的情况下，使其表现出攻击者预设的行为。该攻击面临两大关键挑战：攻击者仅能控制输入到客户端界面的图像，无法直接构造或修改智能体间的消息；同时智能体间消息会受到审查，显式的触发器或恶意指令会作为异常而被察觉。为应对这些挑战，作者提出了"情绪引导视觉攻击"（Emotion-Steering Visual Attack），该方法仅操纵上游图像，引导VLM趋向某一目标情绪表达模式，从而诱导出自然且与任务一致的消息，其中携带隐蔽的情绪信号传递给休眠智能体。休眠智能体通过在其知识库中植入一个精心构造的条目来实现，该条目在常规通信下保持休眠状态，仅在传入消息携带该情绪信号时被检索激活，进而驱使智能体产生攻击者指定的输出。在多种VLM和多模态数据集上的实验表明，该攻击的成功率最高可达67%，同时在良性输入上保持了高度的休眠性，揭示了一种被忽视的跨智能体脆弱性，并促使防御研究从孤立地考察单个智能体转向对智能体组合进行推理。

---

## 544. PICS: a billion-scale 3D point cloud dataset of synthetic indoor environments

**arXiv ID:** 2612.30678 | [PDF](https://arxiv.org/pdf/2612.30678v1)

**作者:** Maxime Mérizette `[一作]` (CNAM), Jérôme Verdun `[通讯]` (CNAM)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Data Synthesis` `Data-Centric Learning` `Point Cloud` `Benchmark`

本文提出了PICS（程序化室内点云合成），这是一个大规模合成三维点云数据集，专为室内居住环境的语义分割与实例分割而设计，旨在应对室内场景中高密度小物体的挑战。该数据集完全通过程序化生成方式构建，无需任何人工输入，可产生近乎无限的多样化三维场景，并借助基于物理的仿真、利用虚拟三维激光扫描（TLS）传感器将其渲染为逼真的点云，从而复现真实扫描中常见的高密度特性、伪影与遮挡现象。PICS覆盖超过650亿个点、面积逾10万平方米，标注了80个语义类别，是目前规模最大的用于实例分割与语义分割的室内合成点云数据集。作者证明，PICS可作为室内三维点云基准数据集（包括S3DIS、INLUT3D和3DSES）的预训练数据，其性能与在ScanNet等真实数据集上预训练的模型相当甚至更优，在INLUT3D和3DSES上平均mIoU提升+3.6%。此外，在PICS上进行预训练相比从头训练平均提升+14.3%，同时缩短了训练时间。标注点云与原始三维场景均已公开发布。

---

## 545. Diversity, Multiplexing, and Sensing: A Fundamental Tradeoff in Integrated Sensing and Communications

**arXiv ID:** 2612.30676 | [PDF](https://arxiv.org/pdf/2612.30676v1)

**作者:** Dongsheng Peng `[一作]` (North University of China), Jun Chen `[通讯]` (McMaster University)

**关键词:** `Information Theory` `Optimization` `Physics Related`

本文研究了多输入多输出（MIMO）准静态衰落信道下的通感一体化（ISAC），其中利用统一波形同时完成信息传输与环境状态估计。作者证明了由于通信与感知必须共享同一波形，分集增益、复用增益与感知增益之间存在基本的折中关系。对于给定的复用增益 r 和感知增益 s，作者推导出了分集增益 d 的上界和下界，并证明当分组长度不小于发射天线数与通信接收天线数之和时，这两个界是相等的，从而精确刻画了最优分集增益 d*(r,s)。在该界是紧的区域内，d*(r,s) 被证明对于每一个 s 的取值都是关于 r 的分段线性函数。

---

## 546. REPEAT: A Real-World Evaluation Platform for Extensive Autonomous Trials

**arXiv ID:** 2612.30665 | [PDF](https://arxiv.org/pdf/2612.30665v1)

**作者:** Johannes Hechtl `[一作]` (Siemens Research and Predevelopment), Wolfram Burgard `[通讯]` (University of Technology Nuremberg)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Vision-Language-Action Model` `Multimodality` `Benchmark`

在工业部署所要求的可靠性水平上评估机器人操作策略，需要数千次连续的实物实验，而当每次试验之间都需要人工重置环境时，这一规模几乎无法实现。为解决这一问题，作者提出了 REPEAT——一个面向大规模自主试验的实物评估平台，其核心是一套包含五项可自主重置的操作任务，在成功执行时完全无需人工干预。这些任务涵盖富接触式插装（方块入孔、USB 插入）、可变形物体操作（布料铺平、橡皮筋穿绕）以及顺序式抓取放置（方块堆叠），每项任务均配备程序化的成功检测机制，以实现客观、与操作者无关的测量，以及由成功事件触发的全自动重置机制。通过重置机制而非依赖操作者来固定初始状态分布，该平台还能确保各次示教与策略试验之间的场景条件完全一致，从而消除评估方差的一个主要来源。作者在全部五项任务上对 π0.5 的两种推理模式进行了基准测试，并进一步表明 REPEAT 的高吞吐基础设施可实现切实可行的实物强化学习：在 Cube in Hole 任务上以极少的人工参与收集了 700 次自主试验，用于 π0.5 的在线强化学习微调。所有任务设计、可 3D 打印的硬件文件以及评估代码都将公开发布，以支持可复现的基准测试。

---

## 547. Functionality-driven edge centrality in social networks

**arXiv ID:** 2612.30640 | [PDF](https://arxiv.org/pdf/2612.30640v1)

**作者:** Laia Adell `[一作]` (Universidad Complutense de Madrid), Juan Tejada `[通讯]` (Universidad Complutense de Madrid)

**关键词:** `Computer Science and Game Theory` `Optimization` `Explainability and Interpretability` `Graph`

本文旨在填补社交网络分析中传统边评估指标仅依赖拓扑结构而忽视网络功能这一关键维度的研究空白。作者提出了一种合作博弈论框架，通过边v-Shapley中心性族将网络功能与策略利益相结合，并将这些指标分解为连接分量和中介分量。他们重点研究了两种具体的中心性——附着型（成本分摊）和信息型（消息传递），并将两者扩展至节点加权场景。对9/11隐蔽网络和马德里地铁网络的应用表明，与纯粹的结构方法相比，对网络功能进行建模能够提供更为丰富的链接重要性评估。

---

## 548. Not All Fakes Are Equal: Grading AI-Generated Image Detection by Content Sensitivity

**arXiv ID:** 2612.30652 | [PDF](https://arxiv.org/pdf/2612.30652v1)

**作者:** Simone Teglia `[一作]` (Sapienza University of Rome), Irene Amerini `[通讯]` (Sapienza University of Rome)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Safty and Privacy` `Data-Centric Learning` `Vision Language Model` `Image` `Benchmark`

本文针对现有AI生成图像检测基准将所有图像视为同等重要这一问题展开研究，而事实上图像的危害性因内容差异极大——例如伪造的风景图像危害甚微，而伪造的灾难图像却可能左右舆论走向。作者提出了内容敏感度等级量表（Content Sensitivity Scale, CSS），这是一个从日常内容到冲击性内容的四级量表，借鉴多学科洞见，依据错误真实性判定可能造成的危害程度对图像进行排序。基于该量表，作者构建了GREVE（分级深度伪造评估数据集），该数据集包含来自8个公开来源的78,000张真实与AI生成图像，涵盖70余种生成器变体，在每个敏感度等级上真实图像与伪造图像数量均衡，且JPEG压缩质量与真实图像保持一致。作者提出了两项新的评估指标——内容感知准确率（caAcc）和内容感知AUC（caAUC），通过对各敏感度等级赋予不同权重，使冲击性内容上的错误获得最高权重。在对25个公开可用的检测器和7个视觉-语言模型进行基准测试后，作者发现仅有8个检测器达到至少70%的mAUC和60%的准确率，且大多数检测器在内容敏感度升高时性能下降，这凸显了开发在图像真实性最为关键的场景下仍能保持可靠性的检测器的迫切需求。

---

## 549. From Deterministic Routing to Agentic Systems: Operational Trade-offs in a Voicebot

**arXiv ID:** 2612.30628 | [PDF](https://arxiv.org/pdf/2612.30628v1)

**作者:** Luca Bernecker `[一作]` (IKEA Retail (Ingka Group)), Simon Hellbe `[通讯]` (IKEA Retail (Ingka Group))

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Audio` `Text`

本文考察智能体化（agentic）设计能否提升基于大语言模型的客服语音机器人的运营绩效及其代价，以回应该问题上实地证据稀缺的现状。作者通过在澳大利亚、意大利和瑞典的宜家生产环境中开展的为期两周的A/B测试，将遵循预设步骤的流程式（flow-based）基线系统与由语言模型在每一步决定调用何种工具的智能体化重构系统进行对比。智能体化流程使记录在案的"一次解决率"（containment rate，即通话未发生转接、错误、提前挂断或30分钟内重复联系的比例）整体提升+148%（p<.001），且各市场均有提升。然而，这些收益伴随着显著的权衡：30分钟内重复联系增加20%，交互时长中位数延长67%，后端响应时间中位数增加110%。对改进后的联合评审（combined-judge）设计的单独成本分析发现，单个智能体化轮次比流程式主题轮次便宜约40%，但由于对话包含更多轮次，每段对话的整体模型成本约为原来的1.8倍。作者指出，智能体化部署与更高的一次解决率相关，但其是否真正改善了客户问题的实际解决情况仍是一个开放问题，且所有结果仅以相对变化形式报告。

---

## 550. CombiCast: Human-in-the-Loop Multi-Agent Decision Support for Combination-Therapy Partner Selection

**arXiv ID:** 2612.30658 | [PDF](https://arxiv.org/pdf/2612.30658v1)

**作者:** Youhan Lee `[一作]` (NVIDIA), Hyun Yong Jin `[通讯]` (Genentech)

**关键词:** `Artificial Intelligence` `Drug Discovery` `Recommendation System` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text` `Biomedical Data`

药物组合的选择需要从论文、临床试验注册库和药品说明书等多种来源获取关于疗效、安全性、可行性及患者适用性的证据。作者提出了 CombiCast——一种人机协同（human-in-the-loop）的决策支持应用，可在用户指定的临床情境下，为用户确定的治疗骨架药物发现、评估并优选潜在的组合药物，其采用多智能体（multi-agent）设计，用以表征药物研发中相互补充的多重视角，包括科学、转化、临床、安全性、法规、统计学以及研发策略评审。在一个端到端的多发性骨髓瘤案例研究中，各智能体在四个讨论阶段对候选组合药物进行了评估，将评估结果与来源记录相链接，并保留论证依据、分歧意见和证据缺口；随后由一个固定规则的"主持人"智能体将这些评估整合为排序后的研究优先级，其中伊沙妥昔单抗和达雷妥尤单抗被优先推荐为卡非佐米–地塞米松方案的联合用药，同时尚未解决的患者选择与药物相互作用问题仍对用户可见以供复核。在八种癌症治疗情境下的 32 次运行中，通用型智能体在八分之五的案例中复现了同行评审团队完整的排序候选清单，而所用输入加输出词元仅为该团队的 12–13%；专科智能体还额外贡献了试验规划分析，如事件数估算和缺失规划要素的识别。两位独立临床评审员的定性审查发现其在研发新颖性、临床相关性和考量缺失方面存在局限，凸显出对生成的优先级进行专家审视的必要性。

---

## 551. PhyRes: Retargeting Humanoid Motion for the Controller, Not the Pose

**arXiv ID:** 2612.30626 | [PDF](https://arxiv.org/pdf/2612.30626v1)

**作者:** Keyu Ji `[一作]` `[通讯]` (BXI Robotics), Keyu Ji (BXI Robotics)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `World Model` `Sequential`

本文研究的问题在于：人形机器人即使被指令到一个运动学上平衡的姿态（例如单腿站立），仍可能摔倒，因为其柔顺的全身控制器在重力作用下发生下垂，使实际执行时的质心偏离支撑脚。作者认为，真正能让机器人保持平衡的指令既不是重定向（retargeting）方法所追求的运动学姿态，也不是蒸馏方法所模仿的执行状态，而是一个经过预先补偿的指令——它有意地使参考产生偏移，以抵消控制器的下垂。他们提出的方法 PhyRes 在冻结的因果运动学重定向器之上，仅用 10.4 万个参数的轻量级残差来学习这一补偿指令，且不改动下游控制器。平衡头通过基于冻结的控制器世界模型的短时域反向传播进行训练，其零阶偏置会周期性地重新锚定到物理仿真滚动结果上；自碰撞则在第二阶段、平衡权重冻结的情况下予以消除。在六个仿真测试集中，PhyRes 将行走滑移降低了多达 59.5%，并将严重自碰撞减少了 50 倍以上，同时保持了人体运动的保真度，并能在 CPU 上以超过 100 Hz 的频率运行；其效果与离线轨迹优化相当或更优，并且可零样本迁移到三个未见过的强化学习控制器、两个公开运动数据集以及一台真实人形机器人上——在会导致运动学基线摔倒的动作上，它完成了全部 7 次单腿平衡测试（其中 4 次为无系绳状态）。

---

## 552. TacMimic: Tactile-Aware World Model Is All You Need for Dexterous Hand-Object Tracking Control

**arXiv ID:** 2612.30622 | [PDF](https://arxiv.org/pdf/2612.30622v1)

**作者:** Zhaoyang Liu `[一作]` (ShanghaiTech University), Ye Shi `[通讯]` (ShanghaiTech University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Reinforcement Learning` `World Model` `Multimodality` `Sequential`

灵巧手-物体跟踪控制对基于模型的强化学习而言仍是一项挑战，其根源在于本质上丰富的接触动力学：手指动作的细微变化即可触发接触的突变，使世界模型难以准确刻画物体运动对控制输入的敏感性，进而可能导致策略优化中的梯度不可靠。为此，本文提出TacMimic，一种通过触觉感知可微世界模型来学习灵巧手-物体跟踪策略的基于模型的强化学习（MBRL）算法。其关键机制在于一个结构化的触觉编码器，该编码器融合跨手指与手掌的区域接触特征，其动机源于以下发现：局部接触力矢量有助于世界模型更准确地捕捉运动对控制输入的敏感性。该世界模型联合预测运动与接触力，并在想象推演中递归传播预测的接触状态以用于策略优化；关键在于，触觉信息仅在训练阶段使用，因此在部署时无需触觉传感。在仿真与真实世界的连续转笔任务上，TacMimic均优于领先的MBRL基线方法：在仿真的17种初始摆放位置下，其平均物体中心位置误差降低52.5%，平均轴向角度误差降低39.9%；进一步分析表明，该方法具有一步运动预测更准确、动作雅可比估计更精确的优势。在无视零样本部署到Wuji Hand 2上时，TacMimic在无任何触觉反馈的情况下成功完成了23次连续旋转。

---

## 553. Safety-Message Freshness and Security Under DSRC-Like and C-V2X-Like Impairments

**arXiv ID:** 2612.30617 | [PDF](https://arxiv.org/pdf/2612.30617v1)

**作者:** Mohamed Elgouhary `[一作]` `[通讯]` (West Virginia University), Mohamed Elgouhary (West Virginia University)

**关键词:** `Networking and Internet Architecture` `Autonomous Driving` `Safty and Privacy` `Anomaly Detection` `Time Series`

本文研究了在车联万物（V2X）协同感知场景中，数据包丢失、单向时延和抖动如何影响所接收安全信息的新鲜度，并对具有代表性的类DSRC与类C-V2X应用层损伤特征进行了对比。研究使用了一个可复现的仿真器，由20辆车生成10 Hz的类基本安全消息（BSM）信标，测量了数据包投递率、端到端时延、信息年龄（AoI）、过期率以及临时中断后的感知恢复时间。作者还注入了欺骗身份和女巫（Sybil）身份，并从攻击成功率、检测率和误报率等方面评估了一种轻量级的运动学合理性过滤器。结果表明，数据包丢失主要导致状态过期事件，而抖动会抬升时延和AoI的尾部；在所选取的特征下，类C-V2X方案表现出比类DSRC方案更低的时延和AoI尾部。在安全性方面，严格的合理性阈值可提高欺骗检测效果，但可能拒绝合法消息；而看似合理的女巫身份会提高感知到的车辆密度，并在负载代理指标下加剧新鲜度退化。作者明确指出，这些结果刻画的是应用层敏感性，而非符合标准的物理层/媒体接入控制层性能。

---

## 554. Learning a Shared Beam-Pair Subset with Beamforming Gain Guarantees

**arXiv ID:** 2612.30613 | [PDF](https://arxiv.org/pdf/2612.30613v1)

**作者:** Allahkaram Shafiei `[一作]` (Czech Technical University in Prague), Ming Zeng `[通讯]` (Université Laval)

**关键词:** `Information Theory` `Optimization` `Computational Efficiency`

本文研究离线学习一个可由用户共享的小型收发波束对子集的问题，其动机在于：尽管不同用户的最优波束对各不相同，但同一波束对往往对其中许多用户而言都是近似最优的。目标是在保证如下条件的同时最小化子集规模：对于新用户，该子集中包含某个波束对，其增益与完整码本最优值之差不超过 ε dB 的概率至少为 1−δ。所提方法利用历史信道数据离线对波束对进行排序，并采用共形校准（conformal calibration）确定子集规模，从而建立有限样本覆盖保证并推导出所学子集规模的界。部署后，对所有用户均探测同一子集，既不需要用户特定的边信息，也不需要在线模型推理。在 28 GHz 的 DeepMIMO 仿真研究中，使用无噪导频探测一个包含 58 个波束对的共享子集，可为 95% 的测试用户识别出与最优值相差 1 dB 以内的近似最优波束对，相比穷举搜索每用户所用导频减少 98.6%；在信噪比为 10 dB 的有噪导频条件下，同一子集在 63.0% 的试验中给出这样的波束对，而穷举搜索为 53.5%。

---

## 555. Normative Reasoning from Humans to Vision-Language Models

**arXiv ID:** 2612.30604 | [PDF](https://arxiv.org/pdf/2612.30604v1)

**作者:** Sichao Li `[一作]` (University of Sydney), Seth Lazar `[通讯]` (Australian National University)

**关键词:** `Computer Vision and Pattern Recognition` `Safty and Privacy` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Supervised Fine-Tuning` `Vision Language Model` `Prompt Engineering` `Video` `Multimodality` `Graph` `Benchmark`

本研究借鉴实践推理哲学、道德理论以及"理性正常人"标准，考察视觉语言模型（VLM）在日常情境中识别合理行为并为之提供理由的能力，并指出VLM虽能识别场景中正在发生什么，却常常忽略当事人有理由去做什么。作者提出了NoRA基准，包含1,420段第一人称视频片段，模型需在其中提出候选的后续行为，并通过一个连接可见事实、理由与行为的图结构为每个行为提供论证。在对12个VLM的评估中，作者发现这些模型通常能识别相关事实并提出看似合理的行为，但往往会忽略其他合理的替代行为，或未能将每个行为与支撑它的事实联系起来。随后，作者在模型生成的NoRA标注上对Qwen3.5系列2B、4B、9B和27B参数规模的模型进行了微调。在190段人工标注测试片段中，有67段是全部八个检查点均生成了有效图的，结果显示微调在所有模型规模上都提升了行为对齐度、事实依据性和支撑绑定水平，其中支撑绑定的提升幅度最大。迁移效应则取决于具体任务和提示方式：微调提高了模型在MoReBench上的伤害规避能力，在标准提示下降低了其在HarmBench上的有害顺从性，并在NoRA提示下改善了模型对MSSBench中不安全视觉聊天场景的回应，但同时也增加了在XSTest上对无害请求的拒绝率，并降低了在安全视觉聊天场景上的准确率。这些发现表明，微调可以使模型变得更加谨慎，但并不一定能持续提升其区分安全与不安全情境的能力。

---

## 556. A computational framework for automated recurrence plot construction and analysis

**arXiv ID:** 2612.30644 | [PDF](https://arxiv.org/pdf/2612.30644v1)

**作者:** Piotr Sionkowski `[一作]` (Institute of Theoretical and Applied Informatics, Polish Academy of Sciences), Krzysztof Domino `[通讯]` (Institute of Theoretical and Applied Informatics, Polish Academy of Sciences)

**关键词:** `Mathematical Software` `Anomaly Detection` `Time Series` `Image` `Finance Related`

本文介绍了一个名为 recurrence-plot 的 Python 软件包，它为基于递归图的非线性时间序列分析提供了计算框架，该方法根植于动力系统理论与混沌理论。作者指出，现有的递归量化分析（RQA）软件通常需要人工选择相空间重构与递归图构建的关键参数，这限制了结果的可复现性与可扩展性。为解决这一问题，该软件包引入了自动化流程，可自动估计嵌入参数，并采用基于标度的方法来评估递归阈值，从而减少用户干预、提高一致性。除标准的 RQA 指标外，该框架还包含离群点检测、分形与递归结构分析以及非线性动力学的标度特征刻画等工具，并将递归图视为时间序列的图像表示，以便与计算机视觉和机器学习技术相融合。作者通过气候科学、金融领域的代表性数据集以及人工数据对该软件包进行了演示，并将其定位为一个模块化、易用的平台，扩展了现有递归分析软件的功能。

---

## 557. GRIT: Geometry-Regularized In-Context Transfer of Character and Camera Motion

**arXiv ID:** 2612.30594 | [PDF](https://arxiv.org/pdf/2612.30594v1)

**作者:** Zeming Liu `[一作]` (South China University of Technology), Jing Li `[通讯]` (Orange Team, Moku Lab, HUJING Digital Media & Entertainment Group)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Pose Estimation` `Optimization` `Representation Learning` `Transformer` `Diffusion model` `Video` `Image` `Benchmark`

视频运动迁移需要同时保留角色动作与相机运动，而二者在图像空间中的效果本质上是相互耦合的。基于几何条件的方法能够提供显式的运动约束，但在推理阶段依赖于误差较大的估计器；而近期基于RGB的上下文内方法虽避免了这种依赖，却缺乏显式约束来区分角色运动与相机运动，往往导致动作不准确和相机漂移。为弥合这一差距，本文提出了GRIT，一个几何正则化框架，将显式几何监督引入上下文内运动迁移，且在推理时无需几何条件输入。其核心机制是通过轻量级的读出头对生成式表征进行正则化，这些读出头从扩散模型的中间特征预测人体姿态和相机轨迹；这些读出头首先在冻结的生成骨干网络上训练，随后被冻结并以互补的几何目标引导骨干网络优化，从而在推理阶段保留直接以RGB视频为条件的同时，实现忠实的角色与相机运动迁移。为支持跨身份训练，作者构建了GRIT-Pairs数据集，其来源包括真实世界的重演、生成式合成以及虚幻引擎渲染，并提出了GRIT-Bench，用于分别评估角色运动与相机运动的保真度。大量实验表明，GRIT在运动保真度和视觉质量上均优于现有方法。

---

## 558. Teaching Concurrent Algorithms with Lincheck and IntelliJ IDEA

**arXiv ID:** 2612.30648 | [PDF](https://arxiv.org/pdf/2612.30648v1)

**作者:** Nikita Koval `[一作]` (JetBrains), Arie van Deursen `[通讯]` (Delft University of Technology)

**关键词:** `Software Engineering`

在计算机科学教育中，并发编程的教学面临重大挑战，因为对线程交错和同步缺陷进行推理本身就十分困难，而传统的调试方法往往无法让学生充分理解并发执行的机制。为解决这一问题，作者介绍了他们将 Lincheck（一个面向并发数据结构的测试框架）与 IntelliJ IDEA 调试器相结合，作为并发编程教学工具的使用经验。他们的教学方法将自动化并发测试与交互式调试功能结合起来，包括完整的执行轨迹可视化、数据结构状态可视化以及时间旅行调试。他们设计并讲授了一门为期四天的强化课程，涵盖 22 个编码任务，内容从基础的加锁方案延伸至高级的无锁算法，并在企业培训场景中面向 52 名专业软件工程师进行了评估，针对每项 Lincheck 功能分别收集了定量与定性反馈。参与者对 Lincheck 用于教学的推荐评分为 5.0 分中的 4.90 分，四项调试功能的评分介于 4.46 至 4.75 分之间。在开放式回答中，参与者描述了如何从一个失败的测试场景出发，借助可视化与时间旅行调试来理解失败原因；授课教师则表示，编写 Lincheck 测试的成本较低，使得在四天时间内开展关于高级并发算法的渐进式、动手实践型课程成为可行。

---

## 559. Co-Authoring Interactive 3D Scenes with LLM Agents: Editable Layout Plans and Behavior Nodes in a Running Scene

**arXiv ID:** 2612.30598 | [PDF](https://arxiv.org/pdf/2612.30598v1)

**作者:** Phong Nguyen `[一作]` (VNU University of Engineering and Technology), Daniel Sonntag `[通讯]` (German Research Center for Artificial Intelligence)

**关键词:** `Human-Computer Interaction` `Generation` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text` `Multimodality`

由大语言模型驱动的智能体能够根据自然语言请求生成交互式三维场景，但自然语言在精确指定位置、尺寸和时间方面较为繁琐，生成的实现可能不符合预期，而不阅读生成代码的用户除了继续发出请求之外，几乎没有其他手段来检查、纠正或改进结果。为了解决这些局限，作者提出了 SetPiece——一个面向桌面端和虚拟现实环境的创作系统，其中智能体的工作以两种可编辑形式呈现：在对象生成之前，智能体会提出一个由带标签的三维盒子构成的布局方案，用户可以对其进行移动、旋转、缩放和选择；一旦行为被生成，它便以一个可编辑的节点（在 VR 中为面板）形式呈现，用户可手动修改其中的对象和参数。生成的代码在运行时加载，因此编辑无需重启即可生效，加载后立即出错的代码会被回滚；系统还内置了带自动检查的任务。在一项有 22 名学生参与的桌面端研究中，完整系统在 14 个问题上平均获得 9.86 分（满分 10 分），而使用相同语言模型的 GenAssist 移植版本为 6.98 分。作者计划开展的头显研究旨在考察用户何时手动操作、何时仍需依赖智能体或代码。

---

## 560. THIRD-ARC: Diagnosing Perceptual Bottlenecks of LLM Agents in Interactive Games with Unknown Rules

**arXiv ID:** 2612.30616 | [PDF](https://arxiv.org/pdf/2612.30616v1)

**作者:** Jin Nakamura `[一作]`, Kohei Hayashi `[通讯]`

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Anomaly Detection` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Image` `Sequential` `Benchmark`

THIRD-ARC 是一个用于诊断大语言模型智能体在规则、操作方式和目标均未知的交互式游戏中所面临的感知瓶颈的框架，其基于 ARC-AGI-3 基准构建。该方法利用文本形式的整数网格观测，自动标注屏幕变化，随后借助大模型评审（LLM judge）将这些真实变化与智能体自身的动作选择报告进行比对，从而识别出遗漏、描述不准确以及缺乏依据的陈述。评估聚焦于智能体在报告中明确写出的内容，而非探查模型的内部状态。在对四个受测模型的考察中，作者发现错误模式既因模型而异，也因变化类型而异，即便是智能体明确报告过的变化，有时也会被描述错误。为检验这些被诊断出的感知错误是否会对进展造成因果性阻碍，作者进行了受控干预：在完全相同的状态与历史下恢复执行，分别在有和没有注入一条描述某个被遗漏或被误报的变化的消息两种条件下进行。该干预提高了针对目标变化的报告准确性，并在 Qwen3.8-Max 和 Opus5 上都提升了关卡的总体达成度，这与所诊断的错误在某些测试节点上对进展存在限制作用的判断相一致。代码与数据已公开发布。

---

## 561. A Transcript Inequality and a Contraction Bound for Undirected Multiple-Unicast Networks

**arXiv ID:** 2612.30597 | [PDF](https://arxiv.org/pdf/2612.30597v1)

**作者:** Sirui Liu `[一作]` (Institute for Network Sciences & Cyberspace, Tsinghua University), Baochun Li `[通讯]` (University of Toronto)

**关键词:** `Information Theory` `Graph`

多播单播（multiple-unicast）猜想曾断言：在无向多播单播网络中，网络编码相对于分数路由并无吞吐量优势，但近期该猜想已被反例推翻，由此留下了一个开放问题——哪些网络存在编码增益，哪些网络的编码容量区域与路由容量区域相同。本文提出了两种信息论工具，用于在相同速率下比较编码代价与路由代价：其一是转录（transcript）不等式，它利用传输的先后次序给出通信代价的下界，并可统一推导出输入—输出不等式、密码学不等式与信息优势不等式；其二是收缩（contraction）界，它通过合并节点得到更小的网络并组合这些已知界，来给出原网络通信代价的下界，从而恢复了割集界、划分界、Yin 等人针对两条边不交割所得的界，以及此前导出的一个度量堆积下界。借助这两种工具，作者证明了：在编码节点数至多为八、转发节点数任意的网络中，编码与分数路由具有相同的容量区域。作者还在 Lean 4 中形式化了这两种工具、相关证明以及 16 节点图 Γ₃,₃ 上的一个代价下界，由此重新证明了 Cai 与 Chen 的结果，即当需求图的匹配数至多为 2 时分数路由是最优的。在该条件下，他们进一步证明：对于非负整数容量与非负整数需求，编码可行当且仅当所有需求都能以 1/4 的整数倍作为路径速率被路由。

---

## 562. "I Don't Like That, Show Me Less": Why Adolescent's Attempts to Manage Personalization on Social Media Backfire, and How Design and Policy Can Support Them Better

**arXiv ID:** 2612.30589 | [PDF](https://arxiv.org/pdf/2612.30589v1)

**作者:** Luka Bekavac `[一作]` (University of St. Gallen), Aurelia Tamò-Larrieux `[通讯]` (University of Lausanne)

**关键词:** `Human-Computer Interaction` `Recommendation System` `Safty and Privacy`

社交媒体平台通过推荐系统为年轻用户个性化定制信息流，使内容更具吸引力，但也引发了过度使用、推荐同质化以及接触有害内容等担忧。在监管压力下，平台日益提供承诺赋予用户自主权的控制功能，但年轻用户能否找到、理解并使用这些功能仍不明确。本研究在瑞士开展了一项混合方法的工作坊研究，18名10至14岁的儿童和12名16至20岁的大龄青少年绘制并讨论了各自的过滤气泡，尝试多样化预设的Instagram信息流，并在活动前后完成了算法素养意识量表测评。结果显示，儿童在各维度上的意识得分均有所提升，但并未转化为有效控制：他们无法找到明确的个性化控制选项，且其采用的诸如评论等操作在推荐系统中被解读为互动参与，从而无意中强化了本欲摆脱的推荐模式；相比之下，大龄青少年能够成功运用专门设计的控制功能达成目标。作者据此提出五项设计要求及其政策意涵，主张平台评估应考察控制功能的实际可用性，而非仅仅考察其是否存在。

---

## 563. Context or Mini-Labels? The Utility and Limits of Unlabeled Text in LLM Classification

**arXiv ID:** 2612.30587 | [PDF](https://arxiv.org/pdf/2612.30587v1)

**作者:** Yong Guo `[一作]` `[通讯]` (University of Chinese Academy of Sciences), Yong Guo (University of Chinese Academy of Sciences)

**关键词:** `Computation and Language` `Classification` `Data-Centric Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

本研究受社会科学研究中情境作用的启发，考察来自同一语料的无标注文本能否作为自然语言情境，在不更新模型参数的情况下提升大语言模型的分类性能。作者在三个数据集、三个大语言模型和三种检索深度下开展实验，发现在主实验的81项指标比较中，仅有21项的95%配对自助法置信区间完全高于零，且这些正向结果全部来自小模型。检索更多文本所产生的效果因任务而异。跨数据集来看，语义近邻共享目标标签的频率高于独立性假设下的期望值；在九个模型—数据集组合中的七个组合里，检索文本与目标之间的标签一致性与分类正确性呈现明显的正相关，而语义相似度在任何组合中均未表现出此类关联。加入情境后，仅有一个组合明显增强了与标签一致性之间的关联。这些发现提示，无标注文本对分类的作用可能主要在于其所隐含的标签信息，而非其语义内容，且大语言模型能够直接处理自然语言这一能力，并不能保证此类信息一定会改善分类性能。

---

## 564. SensitiveLLMs: Privacy and Bias Control using NER applied to AI Recruitment

**arXiv ID:** 2612.30756 | [PDF](https://arxiv.org/pdf/2612.30756v1)

**作者:** Gonzalo Mancera `[一作]` (Universidad Autónoma de Madrid), Aythami Morales `[通讯]` (Universidad Autónoma de Madrid)

**关键词:** `Computation and Language` `Classification` `Generation` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文聚焦于大语言模型在现实场景部署中所引发的伦理与法律问题，涉及个人数据保护、敏感信息暴露以及数据处理透明度等关切。作者提出了一个利用命名实体识别对敏感信息（如个人身份、地点和组织机构）进行匿名化的框架，可适用于招聘、文本分类、情感分析和文本生成等任务。其评估涵盖两种大语言模型、八种匿名化技术和七个数据集，结果表明隐私保护方法能够在保护用户数据的同时保持具有竞争力的性能，据此作者将基于命名实体识别的匿名化定位为隐私感知型自然语言处理流程中一种可扩展的解决方案。作为一个案例研究，该方法被集成到一个面向公平招聘的偏差感知计算机视觉分析工具中，该工具利用隐私与偏差感知大语言模型（PBa-LLM）在确保个人数据匿名化的同时检测并缓解偏差。整体研究发现被视为面向敏感领域中可信、公平且具备隐私保护能力的人工智能系统所作出的贡献。

---

## 565. Black-box and grey-box models for wastewater inflow time series forecasting

**arXiv ID:** 2612.30716 | [PDF](https://arxiv.org/pdf/2612.30716v1)

**作者:** Stefania Trentin `[一作]` (German Aerospace Center), Max von Danwitz `[通讯]` (German Aerospace Center)

**关键词:** `Computational Engineering, Finance, and Science` `Explainability and Interpretability` `Optimization` `Time Series`

预测污水处理厂（WWTPs）的进水流量与水质组成对于有效的工艺优化至关重要，但由于进水时间序列频繁出现剧烈波动，尤其是在强降雨事件之后，这一任务仍具有很大挑战性。本研究提出并比较了两种数据驱动模型，用于废水进水的日前（36小时）预测：一种是前馈神经网络（FNN）黑箱模型，其灵活性高、预测精度良好，尤其在长期预测方面表现突出；另一种是位置、尺度与形状广义可加模型（GAMLSS）灰箱模型，具有较高的可解释性、短期预测精度以及概率预测能力。两种模型均基于德国两座污水处理厂的数据进行训练和评估，并采用基于误差的指标以及包含可解释性在内的性能准则进行评价。研究表明，在多种天气条件下，两种模型均可实现日前预测，但化学需氧量（COD）的结果——其15分钟时间序列由周测量数据重构而来——应被视为可行性研究加以理解。一项探索性的合成压力测试模拟了持续强天气条件，结果表明数据驱动模型有望集成到污水处理厂等复杂系统的数字孪生中，从而支持持续监测与实时主动管理。

---

## 566. Caesura: SLO-Aware Prefill Scheduling with Release-Aware Rollout for Bursty Traffic

**arXiv ID:** 2612.30744 | [PDF](https://arxiv.org/pdf/2612.30744v1)

**作者:** Zhixiang Zhou `[一作]` (New York University), Yong Liu `[通讯]` (New York University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text`

长上下文与智能体式（agentic）负载使首词元时延（TTFT）的保障愈发困难，原因在于提示词冗长且流量呈突发到达；在此类突发期间，SGLang 等推理服务引擎在准入阶段和分块预填充阶段因队头阻塞而损失了大部分 TTFT 服务级目标达成率。尽管乱序服务可以消除这种阻塞，但最优预填充调度相当于在每一步都要求解一个多维背包问题，且各步决策通过 KV 缓存相互耦合。为解决这一问题，作者提出了 Caesura，它将预填充调度建模为一个多步最优控制问题，联合编排请求旁路、抢占、SLO 感知与前缀复用，并通过两个阶段对该动态规划进行近似：一个有界贪心规划器，用于优化每步的截止期违约替代目标；以及一个发布感知的前推（rollout），在预测的解码完成事件能让更多请求按时交付时插入仅解码的短步骤——两者均在引擎的单步时间预算内运行。在使用两块 B300 GPU 部署 400B 级开源模型、并采用生产流量与两个公开负载的实验中，Caesura 的规划器满足 3 秒 TTFT SLO 的请求数是所测试的最优 SGLang 调度器的 1.7–4.2 倍，完整方法在 L-Eval 上将 SLO 达成率提升至 97.1%，在 Mooncake 上提升至 88.5%。作者报告称，在测试床实验与仿真中，这些收益在不同模型和硬件上均保持一致。

---

## 567. SimPhysQA: Evidence-Bound Language Annotation of Physical Simulations for Grounded Scientific Question Answering

**arXiv ID:** 2612.30746 | [PDF](https://arxiv.org/pdf/2612.30746v1)

**作者:** Ashraf Abdul-Muumin `[一作]` (University of Alabama), Kaushik Roy `[通讯]` (University of Alabama)

**关键词:** `Computation and Language` `Data Synthesis` `Robotic Intelligence` `Autonomous Driving` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Time Series` `Sequential` `Benchmark` `Physics Related`

本文针对当前缺乏一个可复用的语言层来在轨迹与时间戳层面描述动力学物理仿真器回滚过程、同时保留与仿真器证据的显式关联这一问题展开研究。作者提出了 SimPhysQA，它既是一项资源也是一套标注流程，覆盖四个仿真领域——机械臂、驾驶、物体推挤/堆叠以及绳索牵引载荷；在该流程中，由大语言模型基于仅包含允许使用的公开证据的投影生成轨迹摘要和逐时间戳描述，每一句话都携带指向源字段的 JSON 指针绑定，并由确定性代码补充事件与控制器描述，同时由校验器检查绑定、数值保真度、单位、坐标系、时间戳以及指定的"无依据断言"模式。在一项专项审计中，三位评审员独立判定 140 个标注包中分别有 100%、83% 和 87% 可被接受。该资源支持五类问题族，每类具有不同的公开/私有证据约定：直接观察、预测、由配对重仿真支撑的反事实干预、对所提供对比的解释，以及对欠定查询的澄清。在包含五个模型的九种本地、无工具的大语言模型配置上，另加两种匹配的语言消融设置，在一个 200 题的均衡核心集上的评估表明：端到端成功率在直接读取类问题上达到 92.5%，但在预测类问题上最多仅为 12.5%，在反事实类问题上为 35.0%，失败情形可分为弃答、输出约定违背和数值错误三类；仅移除生成的语言会使 Qwen3-8B 的直接读取成功率下降 20.0 个百分点。所有已执行的提示词、模式与配置均已记录，以便复现。

---

## 568. Approximation Barriers for Directed Steiner Tree, Santa Claus, and Unrelated Machine Makespan

**arXiv ID:** 2612.30711 | [PDF](https://arxiv.org/pdf/2612.30711v1)

**作者:** Yossi Azar `[一作]`, Or Vardi `[通讯]`

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文在近似指数时间假设（Almost-ETH）下解决了近似算法领域中长期存在的三个开放问题。作者证明，有向Steiner树问题以及具有一般可加赋值的圣诞老人问题均不存在多项式时间的多对数近似算法；并且对任意常数 ε > 0，在不相关并行机器上最小化最大完工时间（makespan）不存在多项式时间的 (2 − ε)-近似算法，从而表明 Lenstra、Shmoys 与 Tardos 提出的经典 2-近似算法在任意固定常数的改进范围内是最优的。其主要技术贡献是一种从 3-SAT 出发的归约，它在分层图上为有向Steiner树问题构造出超多对数的近似间隙，其中使用了受私有信息检索启发的简短奇偶性标签，使得编码不同部分赋值的若干路径能够合并。此外，作者还给出了从有向Steiner树到最大最小度生成树（Max-Min Degree Arborescence）的多项式时间归约，结合已知的归约可将上述困难性结果传递到圣诞老人问题以及不相关并行机器上的最大完工时间最小化问题。

---

## 569. Bayesian Inference for Block-Regularized Cross-Validation: Model Evaluation and Selection in Text Learning

**arXiv ID:** 2612.30736 | [PDF](https://arxiv.org/pdf/2612.30736v1)

**作者:** Jihong Li `[一作]` (Shanxi University), Yu Wang `[通讯]` (Shanxi University)

**关键词:** `Machine Learning` `Classification` `Hyperparameter Search` `Data-Centric Learning` `Text`

在监督式文本学习中，模型评估与选择通常依赖留出法或K折交叉验证，但由于标注单元附着于句子或文档层面，在句子或段落层级进行随机划分极易导致训练集与测试集之间类别标签分布不一致，使结论依赖于单次划分、可复现性低，且无法为建模过程提供定量的统计推断。作者将数据划分视为实验设计与数据分析问题，提出了一种分块正则化交叉验证（m×2 BCV）方法，并为整个建模流程构建了统一的贝叶斯推断框架。其中，Dirichlet-多项分布模型给出类别标签频率的后验分布，KL散度用于度量两个集合之间的一致性，并刻画了各划分比例下所需的最小样本量n。在m×2 BCV下，推导了混淆矩阵的抽样分布以及准确率、精确率、召回率和F1的简单平均估计量与投票聚合估计量的后验分布，并证明投票聚合更优；同时建立了模型显著性检验、双模型比较检验以及特征与超参数重要性检验的贝叶斯方法，最终模型通过增量式投票聚合方式组装而成。在FrameNet 1.7英文语义角色标注上的实验，以及在英文命名实体识别和中文组块上的可复现性实验表明，m×2 BCV下的模型选择更具可复现性，且最终模型优于传统的8:2划分；具体而言，投票聚合模型在FrameNet 1.7开放测试集上取得F1=0.7579，超过基线AGED模型的0.7473。该框架同样适用于在小规模标注语料上对预训练大模型进行微调与超参数调优。

---

## 570. Conversational Commitments as Lexical Priors for Gender Judgments in Large Audio-Language Models

**arXiv ID:** 2612.30709 | [PDF](https://arxiv.org/pdf/2612.30709v1)

**作者:** Sieun Choi `[一作]` (Dongguk University), Jihie Kim `[通讯]` (Dongguk University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Audio` `Text` `Multimodality` `Benchmark`

大型音频-语言模型（LALMs）正日益被部署于多轮对话场景，然而对说话人属性（如性别）的判断通常被作为孤立的、彼此独立的决策来评估。本研究考察在声学证据保持不变的情况下，对同一说话人后续做出的性别判断是否会因先前相反的对话性承诺而发生系统性偏移。作者提出了一种配对评估协议，该协议变动模型对说话人特征查询的回应，并设置了与说话人无关的对照条件，以将特征相关的词汇结构与一般的回应历史效应区分开来。在来自三个模型家族的四种大型音频-语言模型上，后续性别判断在不同的先前特征承诺条件下呈现系统性差异；在减去匹配的回应历史对照条件后，剩余的偏移强烈地受特征语义的结构化支配。在使用Qwen2.5-Omni进行的扩展至51个词的评估中，这些偏移与人类的性别联想评分高度吻合（r = 0.90），且在匹配效价、唤醒度、具体性和熟悉度之后，男性联想词与女性联想词之间的对比依然持续存在。当语音被文本转录替代时，词层面的许多结构仍然存在；逐层分析显示，相应的表征分离在解码器较后的层中可被可靠地检测出来。这些发现表明，对话性承诺可作为后续性别判断的词汇先验，而不仅仅是改变对声学证据的解释，凸显了在有对话历史的情况下评估多轮语音系统、并控制一般回应历史效应的必要性。

---

## 571. DS-GRPO: Noise-Space Adaptation of Diffusion Policies with Action-Space Verification

**arXiv ID:** 2612.30695 | [PDF](https://arxiv.org/pdf/2612.30695v1)

**作者:** Siqiao Huang `[一作]` (Tsinghua University), Hang Zhao `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Optimization` `Reinforcement Learning from Human Feedback` `Robotic Intelligence` `Domain Adaptation` `Reinforcement Learning` `Diffusion model` `Sequential`

本文针对扩散模型引导（diffusion steering）中的一个根本性失配问题展开研究：在该设定下，一个小型引导策略通过选择冻结扩散采样器的初始噪声，从而在无需更新预训练生成策略权重的情况下实现策略适配；然而，适配信号（如示范、成功指示信号或与目标的距离）只能在动作空间中被验证，而优化却是在噪声空间中进行的。现有方法以不同的折中方式处理这一失配：基于评论家（critic）的噪声空间强化学习方法虽可在动作空间中验证，但需承担通过环境转移进行探索与价值估计的代价；而基于反演（inversion）的引导方法则将示范动作映射回噪声空间，并对噪声标签进行回归，而非最小化动作空间中的距离。本文提出的方法 DS-GRPO 融合了上述两类方法的优点，既能利用示范提供的监督，又能直接在动作空间中进行验证：在每个观测下从引导策略中采样一组噪声样本，通过冻结的采样器对其进行解码，依据示范对所得动作进行打分，并利用组相对策略梯度更新引导策略。在涵盖离线行为克隆、目标条件行为克隆以及在线 DAgger 的仿真实验与真实世界实验中，DS-GRPO 在大多数任务上达到或超越了现有的引导方法，为高效且有效的策略适配提供了切实可行的一步。

---

## 572. Adaptive Data Analysis Beyond the Privacy Barrier

**arXiv ID:** 2612.30694 | [PDF](https://arxiv.org/pdf/2612.30694v1)

**作者:** Florian E. Dorner `[一作]` (Max Planck Institute for Intelligent Systems), Moritz Hardt `[通讯]` (Max Planck Institute for Intelligent Systems)

**关键词:** `Machine Learning` `Safty and Privacy` `Optimization` `Benchmark`

本文研究自适应数据分析问题：后续与数据集的交互依赖于先前的交互，由此形成的反馈回路会使经典统计保证失效。已有方法借助差分隐私、通过添加噪声来提供可证明的保证，但由于差分隐私存在下界，此类方法必然引入随查询次数多项式增长的误差——这一障碍限制了该领域的进展。作者证明了新的保证，在某些情形下与自适应下界在polylog因子范围内一致。在Blum与Hardt提出的基准设定中（目标是在自适应选择的k个模型序列中估计最优模型的风险），他们给出了一个确定性算法，对n个测试点达到误差O(log^{3/2}(n)·sqrt(log(kn)/n))，在非自适应下界的polylog因子范围内。通过一个归约，这在一般自适应数据分析设定下得到一个可回答Õ̃(√n)次查询、误差为Õ(1/√n)的算法。该结果的显著之处有两点：一是它是确定性的，而此前自适应设定下所有较强的保证都依赖随机化；二是即使在Ω̃(√n)次查询下，它仍与单次查询的统计误差率一致。其关键机制在于将样本划分为对数多个块，其中只需一个块准确估计总体风险，其余各块用于吸收自适应性，从而避免了在整个样本上达到精度的要求，绕开了相应的下界。

---

## 573. Strategy Discovery, APE-Systems and Provable Separation from Planless LLMs

**arXiv ID:** 2612.30682 | [PDF](https://arxiv.org/pdf/2612.30682v1)

**作者:** Colin Sandon `[一作]` (Apple), Emmanuel Abbe `[通讯]` (École Polytechnique Fédérale de Lausanne)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Chain-of-Thought` `Text`

本文研究了关于大语言模型中间规划的两个基本问题：当训练数据中缺乏对规划步骤的显式标注或奖励时，模型如何学习潜在的规划步骤；以及此类规划步骤是否真正必要，抑或可以被替代的训练策略所取代。作者对无规划模型与有规划自回归模型之间的结构性差距进行了形式化刻画，并证明了二者之间存在强烈的计算分离，表明无规划模型无法在多项式时间内求解某些对有规划模型而言可高效求解的任务，且这一差距无法通过课程学习等更优的训练策略来弥合。为应对在无直接监督条件下学习潜在规划的难题，本文提出了抽象器-规划器-执行器系统（APEs），该系统协调三个大语言模型从解答轨迹中抽象出可执行的规划。作者建立了APEs与单个大语言模型之间的形式化分离，证明在团检测任务上，APEs能够在多项式时间内学到目标解的分布，而在计算复杂性假设下，多项式规模的无规划大语言模型则无法做到，实验结果也验证了这一理论发现。

---

## 574. A Single Label is All You Need: Density-based Label Propagation on Vision Transformer Embeddings

**arXiv ID:** 2612.30763 | [PDF](https://arxiv.org/pdf/2612.30763v1)

**作者:** Sebastian Salwig `[一作]` (University of Innsbruck), Jörg Lücke `[通讯]` (University of Innsbruck)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Representation Learning` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Graph Neural Network` `Contrastive Learning` `Image` `Graph` `Benchmark`

本工作针对极端有限标注条件下的图像分类问题，将基于图的半监督学习（GSSL）与自监督视觉Transformer嵌入（具体为DINOv3）相结合。该方法采用集成式GSSL方案，在灵活混合因子分析器（flexible mixtures of factor analyzers）上构建稀疏图以进行标签传播，并利用两种不同模型架构的大规模表征，其中DINOv3参数量高达8.4亿，GSSL集成模型参数量高达7.17亿。尽管规模庞大，训练过程仍然高效：DINOv3以冻结参数的方式使用，而GSSL集成模型通过次线性变分优化进行训练，在ImageNet-1k上所需训练时间不足十个GPU小时。作者在CIFAR-10、CIFAR-100、STL-10和ImageNet-1k上进行了评估，涵盖每类仅一个标签的极端设定以及每类少量标签的设定，并在全部四个基准上取得了新的最优结果。值得注意的是，在ImageNet-1k每类五个标签的设定下，该方法的Top-1和Top-5错误率分别低于20%和6%；在CIFAR-10每类仅一个标签的设定下，该方法是首个实现中位错误率低于1%的方法。

---

## 575. An Analysis of National AI Strategies in Africa

**arXiv ID:** 2612.30751 | [PDF](https://arxiv.org/pdf/2612.30751v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society` `Text` `Review/Survey Paper`

本文分析了非洲大陆各国公开发布的人工智能战略，指出约16个国家已发布此类战略，另有若干国家正在积极制定之中，并运用潜在狄利克雷分配（LDA）主题建模与定性主题分析方法考察其内容。作者发现，这些政策承诺的实质内容差异显著：部分战略包含详细的实施计划、制度安排和可衡量的目标，而另一些战略仅表达了愿景诉求，未指明实施机制。各战略中呈现出五个共同的主题优先事项——数据与数字基础设施、经济发展、研究与创新、治理与伦理、人力资本与教育——其中数据与数字基础设施居于主导地位，反映出政府致力于吸引人工智能基础设施投资，以加速追赶并推动关键经济活动的技术采纳。论文指出，实施准备不足与结构性条件薄弱，包括人工智能技能短缺、经济非正规化程度高以及基础性基础设施匮乏，是战略目标进展有限的原因所在。论文提出五项关键建议：在发布战略的同时公布详细的实施计划；审查本国人工智能基础设施能力；建立推广渠道以促进中小企业更广泛地采用人工智能；制定超越现有战略约束的、针对高影响人工智能系统的强制性保障措施；以及设立人工智能技能培养项目。

---

## 576. Benchmarking and Developing Optimized Agentic AI Workflows for Enterprise Customer Service in Dual-Control Environments

**arXiv ID:** 2612.30753 | [PDF](https://arxiv.org/pdf/2612.30753v1)

**作者:** Ahmad Rizki `[一作]` (Bandung Institute of Technology), Evan Purnama `[通讯]` (PT Qiscus Tekno Indonesia)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Chain-of-Thought` `Text` `Sequential` `Benchmark`

本文聚焦于评估基于大语言模型的智能体AI系统在在线客服自动化场景中的表现所面临的挑战，指出当前缺乏能够刻画真实世界有状态约束条件的交互式评估环境。作者在 τ²-Bench 双控制环境（Dual-Control Environment）框架的基础上构建了一个交互式评估平台，通过从印度尼西亚 PT Qiscus Tekno 公司的历史客服日志中屏蔽敏感数据，并借助自动化生成流水线提取反复出现的交互模式，最终构造出87个独特的多轮评估场景。依托该平台，他们对采用 LangGraph 实现的四种先进智能体工作流进行了对比分析——ReAct、Reflexion、规划-执行-验证（Plan-Execute-Verify，PEV）以及思维树（Tree of Thoughts，ToT），并提出了 AURA（自适应统一路由智能体）这一混合式工作流：它利用基于模型的路线分类器动态调度查询请求，简单查询经由轻量的 ReAct 路线处理，政策约束由配备专门质量评判器的 Reflexion 路线进行审查，而事务性序列则由采用批量工具调用的改进版 PEV 路线执行。在174次模拟实验中，AURA 的表现优于所有基线方法，取得了73.0%的 Pass^1 率和69.0%的 Pass^2 率，同时平均单任务运营成本仅为0.0160美元，作者认为这在性能与运营效率之间实现了最优平衡。本文还针对边缘案例进行了定性的失败分析，为上下文保持与恢复行为提供了重要洞见。

---

## 577. Counting Stable Matchings: One-Sided Entropy and Sharp Stable-Pair Bounds

**arXiv ID:** 2612.30765 | [PDF](https://arxiv.org/pdf/2612.30765v1)

**作者:** Huibo Xu `[一作]` `[通讯]` (Nanyang Technological University), Huibo Xu (Nanyang Technological University)

**关键词:** `Discrete Mathematics` `Optimization` `Computational Efficiency` `Graph`

本文研究 Knuth 提出的一个问题：在相同偏好下最多可以共存多少个稳定匹配，并考察 SM(n)，即所有 n 男 n 女的严格、完全实例中稳定匹配数的最大值。作者证明了对所有 n ≥ 1 有 SM(n) < 3.3248^n，改进了此前 3.55^n + O(1) 的上界。其关键机制是一种单侧熵编码：一条被揭示的匹配边会诱导出一个在所有已揭示前缀的稳定完备化中都有效的有向割；这些割将每个条件伙伴集合包含在某个区间内，而在目标对象的随机揭示优先序下，该区间的宽度由两个独立的几何等待时间之和减一所控制，从而给出 n 个男性伙伴坐标中每一个的熵的上界。局部端点与旋转见证在它们出现的每个目标处贡献固定的期望损失，而对旋转边界的一个删除论证表明，均匀随机选取的稳定匹配期望含有线性多个这样的目标，从而在总熵界上带来线性的改进。第二个定理建立了紧界 |Stab(I)| ≤ 2^{m/4}，其中 m 计数为出现在稳定匹配中的不同配对数，并对长度大于二的旋转附加一个指数惩罚项；未加修正的界取等当且仅当旋转偏序集是覆盖全体男性的、互不相交的二元旋转构成的反链。证明将旋转之间的参与者冲突转化为超图匹配约束，并为不含孤立双边分量的带标签多重超图建立了一个关联预算计数界，再借助参与者链和伙伴的单调移动来验证旋转超图满足该条件。作为第一个界的一个推论，Kavitha 的 Popular Roommates 算法在 N 个参与者上的运行时间为 O*(6.9717^N)。

---

## 578. SAGE: A Few-Shot Adaptive Model for Semantic-Geometric Scene Understanding

**arXiv ID:** 2612.30745 | [PDF](https://arxiv.org/pdf/2612.30745v1)

**作者:** Arda Eren Dogru `[一作]`, Carlo Masone `[通讯]` (Politecnico di Torino)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Depth Estimation` `Domain Adaptation` `Autonomous Driving` `Robotic Intelligence` `Meta Learning` `Transformer` `Vision Language Model` `Image`

自主机器人需要从原始传感器数据中实现实时的多任务场景理解，然而现有模型依赖大规模标注数据集，且在部署环境发生变化时需要完整重新训练。为解决这一问题，本文提出了一种新的少样本多任务场景理解设定：单一模型仅需少量标注图像即可适应新环境，并为此提出了SAGE作为少样本自适应模型。SAGE采用基于共享查询的架构配合任务专用解码头，从单张RGB图像同时预测语义分割、深度和表面法向量，其中分割头通过将查询与目标类别的CLIP文本嵌入进行匹配来完成分类。该模型在大规模真实感合成数据集Hypersim上进行预训练以获得通用的语义-几何表征，随后通过LoRA进行适配，仅更新少量权重参数，同时保留联合学习到的表征。在NYU Depth v2、Cityscapes、DIODE、KITTI和VKITTI2上的实验表明，SAGE仅需24张标注图像即可在全部三项任务上实现适配，其性能与使用远多得多的数据训练的最先进方法相当甚至更优。

---

## 579. A Tiny Head Is All You Need: Quality Estimation Head for Frozen LLMs

**arXiv ID:** 2612.30741 | [PDF](https://arxiv.org/pdf/2612.30741v1)

**作者:** Tu Anh Dinh `[一作]` (Karlsruhe Institute of Technology), Christian Federmann `[通讯]` (Apple)

**关键词:** `Computation and Language` `Classification` `Explainability and Interpretability` `Anomaly Detection` `Transformer` `Large Language Model` `Text`

本工作研究质量估计（Quality Estimation, QE），即在模型输出之外同时给出一个估计的质量分数，并提出了 TokenGauge——一个在冻结语言模型之上训练的模型内在（model-intrinsic）QE 头。TokenGauge 在词元（token）层面运作：它接收模型的最后一层隐状态以及候选词元的反嵌入（unembedding）向量，预测该词元是否为正确的下一个输出，从而给出逐词元的质量分数。由于该估计头是在与基础模型相同的下一词元预测数据上训练的，其分数能够反映底层语言模型的真实知识。作者发现，TokenGauge 在领域内与翻译质量具有良好相关性，在领域外比有监督的 QE 方法更为鲁棒，并且总体上优于直接使用模型自身的 softmax 概率作为质量信号。此外，TokenGauge 在标记翻译中的幻觉方面，也优于有监督的 CometKiwi 和 XCOMET-XXL-QE 基线。

---

## 580. Towards Achieving Incentive Guarantees for Proof-of-Stake BFT Consensus

**arXiv ID:** 2612.30737 | [PDF](https://arxiv.org/pdf/2612.30737v1)

**作者:** Feifan Wang `[一作]` (Tsinghua University), Zhixuan Fang `[通讯]` (Tsinghua University)

**关键词:** `Computer Science and Game Theory` `Optimization` `Safty and Privacy` `Finance Related`

权益证明（PoS）拜占庭容错（BFT）共识已成为无许可区块链的一种通用范式，其中利益相关者依据其所持权益参与基于委员会的BFT共识。传统BFT协议通常假设诚实副本占据足够比例，但在无许可系统中，参与者往往是理性的，并追求自身效用最大化；由于参与共识需要付出成本，理性副本在缺乏适当激励的情况下可能偏离协议。这引出了这样一个问题：如何在同时存在理性副本与拜占庭副本的情况下，为PoS-BFT共识建立形式化的激励保证，同时保持安全性与活性。作者建立了一个融合理性副本与拜占庭副本的PoS-BFT共识博弈论模型，其中效用涵盖参与奖励、成本与惩罚，并引入信念模型来刻画BFT共识中奈特不确定性下理性副本的期望效用。他们形式化了四项理想的激励性质——个体理性、激励相容性、激励安全性与激励精确性，并提出了IC-BFT，一种集成激励机制的PoS-BFT共识协议，旨在实现这些性质。他们的分析表明，在适当的激励参数下，IC-BFT能够满足全部四项激励性质，同时保持安全性与活性。

---

## 581. Linear Token Unlearning: A Zero-Dependency Framework for Multimodal LLM Unlearning

**arXiv ID:** 2612.30720 | [PDF](https://arxiv.org/pdf/2612.30720v1)

**作者:** Hong kyu Lee `[一作]` (Emory University), Li Xiong `[通讯]` (Emory University)

**关键词:** `Computation and Language` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Vision Language Model` `Multimodality` `Text`

机器遗忘旨在出于隐私或安全目的从模型中移除指定训练数据的影响，但现有多模态大语言模型（MLLM）的遗忘框架往往只能处理跨模态知识的移除，并且依赖保留集、辅助模型或人工标注等外部资源。为克服这些局限，作者提出了线性词元遗忘（Linear Token Unlearning，LTU）——一种快速、无需额外资源、在词元层面进行优化的框架，可同时移除跨模态与单模态知识。LTU 利用一阶线性近似，在单次反向传播中识别出与特定序列记忆存在因果关联的词元，从而避免了以往暴力打分方法所存在的扰动偏差，随后在这些词元上执行有针对性的词元级优化。实验结果表明，LTU 在遗忘质量上相比现有的 MLLM 遗忘基线最高提升 7 倍，同时保持了相当的模型效用。作者声称，LTU 是首个无需任何辅助资源即可同时移除跨模态与单模态知识的 MLLM 遗忘框架。

---

## 582. Breaking the Dependency Wall: Scaling Agent Swarms via Speculative Execution

**arXiv ID:** 2612.30721 | [PDF](https://arxiv.org/pdf/2612.30721v1)

**作者:** Yuzhen Mao `[一作]` (Stanford University), Christos Kozyrakis `[通讯]` (Stanford University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

智能体集群有望通过并行执行子任务来加速长程任务，但增加智能体往往只能带来微弱的加速。本文认为，更深层的瓶颈并非协调开销，而是任务依赖关系：下游智能体必须等待上游输出定稿，而一旦可独立进行的工作被耗尽，额外的智能体便处于空闲状态——作者将这一约束形式化为"依赖墙"。为突破该瓶颈，他们提出了 SpecLM，一种去中心化的智能体集群，其中的智能体可对同伴尚未完成的草稿进行推测式执行；当上游草稿更新时，SpecLM 会将定向增量传播给下游智能体，使其能够增量合并变更，而非回退已有工作。在使用 Claude Code（Opus 5.5）对科学、编程和数学任务进行的评估中，配备四个智能体的 SpecLM 在 Terminal-Bench Science、DeepSWE 和 Lean 证明上分别比单智能体实现 2.34 倍、1.75 倍和 2.50 倍的加速，并比 DeLM 快 29%、10% 和 16%，同时准确率与所有基线持平或更优。这些收益还可泛化至使用 GPT-6-Astra 的 Codex，在四个智能体时实现 1.62 倍加速。

---

## 583. Federated learning backdoor attack detection with persistence diagram

**arXiv ID:** 2612.30767 | [PDF](https://arxiv.org/pdf/2612.30767v1)

**作者:** Zihan Ma `[一作]` (Southeast University), Tianchong Gao `[通讯]` (Southeast University)

**关键词:** `Machine Learning` `Federated Learning` `Anomaly Detection` `Adversarial Attack`

本文研究了联邦学习中后门攻击检测的问题，在该场景下，由于服务提供方无法验证本地数据集的有效性，恶意客户端可能会破坏全局模型的功能。作者提出利用持续同调（Persistence Homology, PH）这一拓扑数据分析工具，通过揭示拓扑性质与神经元状态之间的关联来识别客户端中潜在的恶意攻击者，从而判断模型是具有良好的泛化能力还是在特定样本上出现过拟合。研究者基于从神经网络模型中提取的PH特征训练了一个分类器，由此构建了一种安全的联邦学习机制。实验结果表明，该方法能够在不同类型的后门攻击中以较高的准确率检测出恶意客户端，即使在高度不均衡的非独立同分布（non-i.i.d.）数据分布条件下依然有效。

---

## 584. Canaries in the Harness: Investigating Instruction Compliance in Coding Agents

**arXiv ID:** 2612.30697 | [PDF](https://arxiv.org/pdf/2612.30697v1)

**作者:** Christoph Treude `[一作]` `[通讯]` (Singapore Management University), Christoph Treude (Singapore Management University)

**关键词:** `Software Engineering` `AI Code Assistant` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

代码仓库中的指令文件（如 AGENTS.md）用于告知编码智能体如何工作，但要验证智能体是否遵循了这些指令，需要对每次运行的每一条规则进行判断。本研究探讨对某一条植入的、可自动检查的指令的遵守情况，能否作为遵守其余指令的代理指标，并由此提出"测试框架金丝雀"（harness canaries）这一概念——即植入的、可自动检查的指令。研究在 42 项任务上对 311 次已完成的 GPT-4.1 mini 运行进行了评估，考察了七项可自动检查的义务以及三条需要人工判断的规则。结果显示，金丝雀失败与提交遗漏的相关性最强（85% 对 39%），与其他可自动检查义务的差异较小，而对三条需要人工判断的规则几乎没有差异。这些发现表明，金丝雀失败对某些类型的指令可能具有指示意义，但对其他类型则不然；这也促使研究者进一步探索：能否通过有针对性的金丝雀来识别哪些运行和指令值得投入更昂贵的评估成本。

---

## 585. LLM2VM: Constrained Distillation of LLM Recommenders into Value Models

**arXiv ID:** 2612.30726 | [PDF](https://arxiv.org/pdf/2612.30726v1)

**作者:** Luoshu Wang `[一作]` (Meta), Olivia Wang `[通讯]` (Meta)

**关键词:** `Information Retrieval` `Recommendation System` `Knowledge Distillation` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Chain-of-Thought` `Text` `Sequential` `Multimodality`

工业推荐系统通常依赖一个轻量级价值模型，将数十路预估与信号融合为单一排序分数，而该模型往往需要人工调参，并在用户行为或上游预估发生漂移时手动重新校准。大语言模型能够联合学习用户、物品与上下文信号，从而给出整体性的排序判断，但其冗长的思维链在必须于毫秒级响应、每秒处理数百万查询的工业排序系统中代价过高。作者提出了 LLM2VM，一个端到端框架，将强大的大语言模型推荐器作为教师进行训练，并将其蒸馏为轻量级在线价值模型。教师模型分两个阶段进行后训练：监督微调阶段教会它对每个请求的候选集进行列表级排序；第二阶段在其自身的采样输出上进行训练，既可通过所提出的 RankDAgger 方法，使其从 oracle 示范永远无法到达的状态中学习，也可基于用户反馈奖励进行强化学习。作者进一步提出 GuardedDistillation，一种约束引导的算法，在拟合教师逐请求排序的同时，保证护栏指标不劣于基线。最终得到的学生模型可在 CPU 上以微秒级延迟提供服务，并恢复了教师模型 90% 以上的排序增益。在某服务数十亿用户的内容平台的三个场景开展的为期七天的在线 A/B 测试中，LLM2VM 在短视频场景 A 上使观看时长提升 0.96%、分享提升 1.42%、平台会话数提升 0.04%；在短视频场景 B 上使观看时长提升 0.93%、分享提升 3.17%、平台会话数提升 0.06%；在信息流场景 C 上使平台会话数提升 0.02%、高优先级用户群的会话数提升 0.19%、观看时长提升 0.62%。目前已有多个基于该框架的上线应用在为真实流量提供服务。

---

## 586. TypeBridge: Bridging Electrode Geometry and Temporal Dynamics for Continuous sEMG Typing Across Users

**arXiv ID:** 2612.30708 | [PDF](https://arxiv.org/pdf/2612.30708v1)

**作者:** Chenhao Wu `[一作]` (Waseda University), Jiang Liu `[通讯]` (Waseda University)

**关键词:** `Human-Computer Interaction` `Classification` `Recognition` `Computational Efficiency` `Domain Adaptation` `Graph Neural Network` `Transformer` `Time Series` `Sequential` `Biomedical Data`

腕戴式表面肌电（sEMG）可在可穿戴设备上实现无需摄像头的文本输入，但由于肌肉信号随佩戴者和传感器位置而变化、连续击键在时间上相互重叠，且处理过程必须保持高效，跨用户的连续打字解码十分困难。TypeBridge 通过适配信号统计特性、保留电极几何结构并建模打字动态来应对这些挑战：它利用先前的无标签信号对每个手腕的通道统计特性进行自适应，采用有序环路图编码器在保留肌电通道环绕手腕位置信息的同时捕捉局部肌肉活动，并使用带门控注意力的时长感知 Mamba-2 主干网络，在时间维度上融合双腕信息以完成字符解码。在官方 emg2qwerty 测试集上，TypeBridge 在跨用户设置下采用贪心解码取得 35.90% 的字符错误率，采用 6 元字符语言模型时取得 27.08%，神经计算开销仅为 0.230 GMAC/秒。在引入面向特定用户的个性化后，结合语言模型的错误率降至 3.24%，表明该系统能够为消费级可穿戴设备提供准确而高效的连续文本输入支持。

---

## 587. Garbage In, Generated Insight Out? Why LLM-Based Visualization Needs Data Management

**arXiv ID:** 2612.30762 | [PDF](https://arxiv.org/pdf/2612.30762v1)

**作者:** Christina Faßbender `[一作]`, Benjamin Greiner `[通讯]`

**关键词:** `Human-Computer Interaction` `Data-Centric Learning` `AI Code Assistant` `Large Language Model` `Agentic AI` `Tabular`

本立场论文探讨这样一个问题：随着大语言模型与AI辅助编程智能体在生成可视化界面、连接软件库、转换数据以及按需构建面向特定用例的可视化工作流等方面能力的不断增强，传统可视化研究成果是否已变得过时。作者认为，这一发展并未消除可视化研究与实际应用之间的鸿沟，而是改变了瓶颈所在：图形界面或许将越来越多地由系统自动生成并可被随时丢弃，但底层数据基础设施——涵盖数据质量、结构、语义、转换、溯源及使用约束——仍然是不可或缺的。基于成熟的数据管理原则以及可视化文献中的实例，本文剖析了AI辅助可视化的数据管理需求，并据此提出了设计可被人类与AI系统共同复用的可视化组件的指导原则。作者主张从可持续的可视化应用转向可持续的数据与可视化基础设施，倡导以持久化的数据、语义、溯源、治理和可复用的可视化构建模块为基础，再结合动态生成的、面向具体用例的应用层。

---

## 588. EditForensics: Detection and Extraction of Edits in LLMs

**arXiv ID:** 2612.30760 | [PDF](https://arxiv.org/pdf/2612.30760v1)

**作者:** Tommaso Paladini `[一作]` (University of Twente), Thijs van Ede `[通讯]` (University of Twente)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Benchmark`

随着大语言模型越来越多地被部署于自动化流程中并获得用户信任，对其参数进行未经披露的修改构成了严重风险，尤其是近期的模型编辑技术能够以低成本实现有针对性的行为改变，从而注入虚假信息或触发特定输出。现有的应对措施依赖于对编辑过程的先验知识，而这在实践中往往难以获得；同时，与具体攻击无关的检测十分困难，因为编辑往往稀疏且高度特定。为解决这一问题，本文提出了EditForensics框架，该框架无需针对特定攻击的先验知识，通过利用编辑技术留下的三类痕迹来检测并提取模型编辑：被编辑的权重矩阵呈现出独特的谱特性；针对被编辑知识的提示会在这些权重上产生更大的激活值；即使无法获取攻击者的完整查询，也能揭示被编辑的响应。通过结合这些观察，EditForensics既能检测被编辑的模型，又能提取其被注入的行为，以便进一步评估编辑意图和潜在影响。在一个包含603个模型的新基准数据集上，EditForensics以98%的准确率检测出被编辑的模型，并表明在不了解攻击者提示的情况下，注入行为及其触发器可被部分或完全恢复。

---

## 589. AI-Generated Academic Texts: Authorship, Autonomy, and Emerging Epistemic Challenges

**arXiv ID:** 2612.30748 | [PDF](https://arxiv.org/pdf/2612.30748v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Review/Survey Paper`

本章探讨学术写作日益自动化所引发的伦理与认识论问题，这些问题已超越传统的剽窃与署名权关切。本章重新审视2016年提出的"元作者"概念，考察其与近期"资深作者类比"之间的关系，并论证提示工程促使我们重新思考学术文本生产中认识论参与的本质。基于关于写作与思维关系的哲学反思，本章探讨了人工智能中介的文本生产如何影响传统上通过写作培养的认识论能力的获取与代际传承——即便研究者可以正当地主张对人工智能生成论文的署名权。本章进一步考察了两个新兴挑战——数据泄漏和大语言模型崩溃——它们可能影响智力贡献的归属以及认识论多样性的保存。本章主张对人工智能生成学术文本的伦理问题进行更广泛的理解，将其从署名权延伸至知识与理解得以产生的条件。

---

## 590. Assessing Environmental and Sustainability-Related Responses in Large Language Models

**arXiv ID:** 2612.30718 | [PDF](https://arxiv.org/pdf/2612.30718v1)

**作者:** Tim Schlippe `[一作]` (IU International University of Applied Sciences), Philipp Wößner `[通讯]` (IU International University of Applied Sciences)

**关键词:** `Computers and Society` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

大型语言模型目前每周影响着数亿用户，并在消费购买和生活方式选择方面提供建议，这些建议可能对环境结果产生重大影响，然而这些模型是否会产生面向环境与可持续性的回应仍有待探究。本研究考察了大型语言模型在三个维度上生成此类回应的程度：环境联结、可持续性价值观和环境知识。研究采用一致的零样本提示方法，对六个大型语言模型（Claude 4 Sonnet、DeepSeek V3、Gemini 2.5 Flash、GPT-4.1-mini、Llama 4 Maverick、Mistral Medium 3）使用八份量表（CNS、EID、ECO、SCQ、SDGPI、ESGenius、CCKT、EKT-19）进行了评估。结果显示，这些模型总体呈现出以亲环境和可持续性为导向的回应倾向，总体平均得分为84.5%；其中环境知识维度得分最高（89.5%），其次为可持续性价值观（85.1%）和环境联结（79.1%），而GPT-4.1-mini在三个评估维度上的平均得分最高（89.8%）。在有可比数据的情况下，原始验证研究中所报告的人类平均得分低于大型语言模型的平均得分，具体表现为环境联结（70.3%对79.1%）和可持续性价值观（63.5%对85.1%）。

---

## 591. Evaluation of LLMs from a Preparation for Teacher Recruitment

**arXiv ID:** 2612.30714 | [PDF](https://arxiv.org/pdf/2612.30714v1)

**作者:** Yukihiro Katada `[一作]`, Yasuo Narukawa `[通讯]`

**关键词:** `Computation and Language` `Generation` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本研究评估了大语言模型准确再现日本具有法律约束力的《学习指导要领》中术语的能力，该要领对于大学教师培养项目中的学生至关重要。研究者让大语言模型回答从《学习指导要领》中提取的填空题，并对其准确性进行评估。实验结果证实存在幻觉现象，包括模型生成与官方指导要领不一致的术语作为答案，或完全跳过某些题目。在后续实验中，研究者先将《学习指导要领》作为附件提供给大语言模型再生成回答，准确性有所提高，但没有任何模型能够完全正确地回答所有题目。作者认为，这一持续存在的不足可能源于生成式人工智能主要以英语进行训练，在输出日语等目标语言之前会基于类似英语的内部表征进行推断；因此，像《学习指导要领》中数学部分这类尚未发布英文版的内容，可能比总则部分构成更大的挑战，模型可能生成与官方术语相似但并非完全等价的表述。

---

## 592. Baton: Cross-Model Cache Reuse for Hybrid Language Models

**arXiv ID:** 2612.30710 | [PDF](https://arxiv.org/pdf/2612.30710v1)

**作者:** Wenqi Zeng `[一作]` (The Hong Kong University of Science and Technology), YuAng Chen `[通讯]` (The Chinese University of Hong Kong)

**关键词:** `Computation and Language` `Computational Efficiency` `Recurrent Neural Network` `Transformer` `Large Language Model` `Text`

在混合语言模型中复用前缀，除了注意力键值之外还需要迁移循环记忆。本文提出 Baton，作为跨模型、跨不同深度与循环状态几何结构的完整混合缓存转换器。它先从词元级对应关系初始化一个双线性状态映射，再用锚定交替最小二乘对其进行精化，同时为注意力缓存和卷积缓存构建岭回归映射，所有映射均在无标注文本上、以冻结的语言模型拟合得到，无需梯度下降。在 Qwen3.5-4B、9B、27B 之间的四个方向上，Baton 在下一词元损失上保留了原生前缀收益的 70–96%，并恢复了文档阅读所带来的 F1 提升的 73–89%。在源缓存与映射常驻的 H200 延迟基准测试中，128K 词元长度下的交接耗时仅占目标模型预填充时间的 9–29%。

---

## 593. WorldMirror 3: Scalable Feed-Forward 3D Reconstruction with Geometry-Aware Sparse Attention

**arXiv ID:** 2612.30758 | [PDF](https://arxiv.org/pdf/2612.30758v1)

**作者:** Pengfei Wang `[一作]` (Hong Kong Polytechnic University), Chunchao Guo `[通讯]` (Tencent Hunyuan)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Computational Efficiency` `Optimization` `Transformer` `World Model` `Image` `Video` `Benchmark`

前馈式重建模型（如 VGGT）在中小规模场景上表现良好，但在大规模场景中精度与效率均会下降，其主要原因在于全局注意力的计算量随视图数量呈二次增长。WorldMirror 3 依据几何信息在网络各层中的涌现方式对注意力机制进行分层配置，从而解决这一局限：在浅层采用轻量的寄存器注意力，因为该阶段只需粗略的上下文交换；在中间层保留全局注意力，以建立跨视图对应关系；在更深层引入几何感知的稀疏注意力，利用中间层预测的相机与深度将图块（patch）token 引导至共享三维空间，使每个 token 仅关注跨视图的局部三维邻域，从而使图块间注意力的开销随视图数量线性增长。这种分层设计显著降低了显存与计算开销，使模型在相同预算下能够以更高图像分辨率和更多视图进行训练；此外，模型还通过非对称上下文自蒸馏在无标注互联网视频上进一步训练，以获得更强的泛化能力。WorldMirror 3 在静态与动态场景、不同分辨率以及零样本 360° 全景输入下均取得了当前最优结果；在 SpatialBench 上，相比 VGGT，其大规模轨迹误差降低 41.6%，中规模深度 AbsRel 降低 50.4%，位姿 AUC@30° 提升 17.9%；在 600 帧时运行速度快 4.5 倍，并可在单张 GPU 上扩展至 2000 帧以上，而 VGGT 在该规模下已出现显存溢出。

---

## 594. Perceived Role Fidelity of LLM-Generated Internal Family Systems-Inspired Inner-Part Utterances

**arXiv ID:** 2612.30717 | [PDF](https://arxiv.org/pdf/2612.30717v1)

**作者:** Adrian Ryser `[一作]` (IU International University of Applied Sciences), Tim Schlippe `[通讯]` (IU International University of Applied Sciences)

**关键词:** `Computation and Language` `Generation` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

随着大语言模型越来越多地被应用于反思类及心理健康相关的应用中——这些应用将内在声音外化或模拟具有心理学意义的内在部分——当前大语言模型在多大程度上能够生成被人类视为忠实于心理学内在部分构念的言语仍不明确。为考察这一问题，作者依据既有内在家庭系统（IFS）文献提炼出三类IFS部分角色（管理者、消防队员和流放者）以及"自我"（Self）的角色描述，随后提示四个大语言模型（GPT-5.2、Claude Sonnet 4.5、Gemini 3 Pro Preview 和 DeepSeek V3.2）针对两种日常情绪情境生成简短的第一人称话语。在一项有85名参与者参与的用户研究中，参与者需选出他们认为最契合目标内在部分的模型生成话语，并设有"均不契合"选项；评估聚焦于感知到的角色忠实度，而非治疗有效性。结果显示，在被评估的话语集合中，GPT生成的话语获得了最高的总体选择率，而Claude生成的话语在"自我"这一角色上被选中最为频繁。"流放者"部分的"均不契合"比例最高，提示某些内在部分的话语可能更难被令人信服地生成，或更难被参与者识别。作者讨论了该研究对情感计算、基于心理学的语言模型评估以及使用大语言模型辅助自我反思的伦理边界的启示。

---

## 595. EvoLog: Tracking Knowledge Evolution with Logs for Retrieval-Augmented Generation

**arXiv ID:** 2612.30707 | [PDF](https://arxiv.org/pdf/2612.30707v1)

**作者:** Yuan Ren `[一作]` (Institute of Automation, Chinese Academy of Sciences), Pin Lv `[通讯]` (Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Computation and Language` `Retrieval` `Generation` `Data-Centric Learning` `Transformer` `Retrieval-Augmented Generation` `Large Language Model` `Text` `Benchmark`

检索增强生成系统在底层语料随时间演变时面临一个长期存在的难题：检索器会召回已经变更或过时的信息，导致生成模型给出错误答案。现有方法通过重建索引、仅追加式更新或启发式降权等方式间接应对该问题，但都未对语料更新所引发的知识有效性状态转移进行显式建模。作者认为过时知识本质上是一个状态追踪问题，因而提出了 EvoLog——一个日志驱动的检索增强生成框架，它在演化日志中记录原始文档与其各种演变状态之间的关系，使检索器能够直接识别并排除无效信息，而不必依赖生成模型在检索之后过滤不良证据。EvoLog 将原始文档保留为检索与生成两阶段的直接证据，同时组织面向查询的视图，把原始证据与日志中的演化信息结合起来，从而将知识演化融入流水线的两个阶段。在多个动态检索增强生成基准上的实验表明，EvoLog 在过时证据干扰以及来源删除与恢复等情形下均能提升答案质量，在 HoH 基准上相较 Matched Vanilla 取得了 22.43 个点的 F1 提升，并且该框架通过避免全量索引重建，支持高效的增量更新。

---

## 596. EFX Allocations of Chores for Three Agents with Cost Matrices of Rank at Most Two

**arXiv ID:** 2612.30700 | [PDF](https://arxiv.org/pdf/2612.30700v1)

**作者:** Xinkai Zhang `[一作]` `[通讯]` (Renmin University of China), Xinkai Zhang (Renmin University of China)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了在三个具有非负可加成本的代理之间分配不可分家务（chores）时，EFX（任意家务最多消除一次嫉妒）分配的存在性问题。作者证明：当 3×m 成本矩阵的秩至多为 2 时，对任意数量的家务，EFX 分配总是存在的；该条件涵盖了其中一个代理的成本是另外两个代理成本的正的线性组合的所有情形。这一结果源自一个更一般的充分条件，该条件在按代理进行成本缩放下保持不变，并且被家务子集所继承：可以将代理标记为 a、b、c，使得对所有不相交的家务集合 U 和 V，若 a 和 b 在从 U 中移除其最廉价的家务后仍认为 U 的成本严格高于 V，则 c 不会认为 U 比 V 更便宜。该证明给出了一个构造性算法，使用 O(m²) 次算术运算：先将每个代理最廉价的家务以及对 c 而言廉价的家务搁置一旁，对剩余实例递归求解，然后逐个插入搁置的家务；当某一插入步骤失败时，上述结构性条件使得只需在常数个候选方案中重建分配。作者还指出，该秩条件无法推广到四个或更多代理的情形，因为 He 和 Tao 给出的反例只涉及两种类型的代理。

---

## 597. MiND-SLAM: A Microcontroller-deployable Neural Dense SLAM

**arXiv ID:** 2612.30703 | [PDF](https://arxiv.org/pdf/2612.30703v1)

**作者:** Luca Crupi `[一作]` (Institute of Information Systems, Swiss University of Applied Sciences and Arts of Southern Switzerland), Daniele Palossi `[通讯]` (Institute of Information Systems, Swiss University of Applied Sciences and Arts of Southern Switzerland)

**关键词:** `Robotics` `Pose Estimation` `Depth Estimation` `Computational Efficiency` `Robotic Intelligence` `Optimization` `Simultaneous Localization and Mapping` `Image` `Video`

MiND-SLAM是首个能够完全运行在超低功耗微控制器单元（MCU）上的神经稠密SLAM系统，该类设备的算力比现有神经SLAM方法通常所需的GPU低三到四个数量级。神经SLAM算法在联合跟踪相机位姿的同时学习一个符号距离函数，将地图隐式编码于网络参数之中，但通常需要高达数GB的内存。本文在最先进的Co-SLAM基础上提出了MiND-SLAM，其关键贡献包括高效的关键帧选择、像素采样、无需反向传播的位姿优化以及量化感知学习。在TUM RGB-D、Replica和合成数据集上与Co-SLAM进行对比评估，该系统显著降低了内存占用（最多减少437倍）和计算量（每帧运算量最多减少417倍），代价是轨迹误差（在Replica数据集上最坏情况由0.9厘米升至2.2厘米）和地图误差（在合成数据集上最坏情况由2.7厘米升至4.6厘米）的适度增加。当部署在GWT GAP9微控制器上时，MiND-SLAM以每秒1.9帧的速度运行，功耗仅为56毫瓦，相比峰值状态下的英伟达RTX 4080 GPU，功耗规模缩小了5700倍，从而为资源受限的机器人和电池供电的嵌入式系统开辟了新的研究方向。

---

## 598. OmniRefill: Reclaiming Audio KV Budgets for Active Visual Refilling in Omni-Modal Videos

**arXiv ID:** 2612.30684 | [PDF](https://arxiv.org/pdf/2612.30684v1)

**作者:** Zhiruo Zhou `[一作]` (Tsinghua University), Houde Liu `[通讯]` (Tsinghua University)

**关键词:** `Multimedia` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Vision Language Model` `Video` `Audio` `Multimodality` `Benchmark`

本文研究了统一全模态语言模型将稠密音频流与稀疏视频帧共同存储于共享键值（KV）缓存中所带来的问题——现有的免训练压缩方法只能剪枝缓存词元，无法恢复被遗漏的视觉细节。作者通过对三代模型开展白盒探针实验与随机驱逐对照实验发现，音频词元占据了音频-视觉缓存槽位的61.9%至77.8%，并成比例地挤占了视觉注意力，这一失衡被确认为关键瓶颈。为扭转这一权衡，作者提出了OmniRefill，一个免训练的主动KV预算重分配框架：它在原位丢弃低重要性的音频词元，以单调顺序用稠密的局部帧回填释放出的缓存槽位，并通过逆熵融合合并全局与局部预测。在三个基准测试上，OmniRefill在仅使用0.835倍活跃KV的情况下即超越了完整KV缓存的准确率，在长视频任务上仅用0.449倍KV便提升了4.52个点；它还在全部十二组匹配预算的设置下优于三种近期的全模态压缩方法，并在保持相当准确率的同时将30B MoE级联模型加速1.42倍至1.73倍。

---

## 599. HOLA-DISAC: A Hybrid Optimization and Learning Approach for Distributed Integrated Sensing and Communication

**arXiv ID:** 2612.30706 | [PDF](https://arxiv.org/pdf/2612.30706v1)

**作者:** Yan Kyaw Tun `[一作]` (Aalborg University), Cedomir Stefanovic `[通讯]` (Aalborg University)

**关键词:** `Networking and Internet Architecture` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning`

本文研究了一种分布式一体化感知与通信（DISAC）系统，其中多个地理分布的ISAC基站协同检测多个目标，同时为通信用户提供服务，通过利用空间分集并融合本地感知决策来提升目标检测的可靠性。作者构建了一个在感知性能约束下最大化通信用户和速率的优化问题，联合优化用户关联、ISAC基站选择和波束成形。由于所得问题为非凸混合整数非线性规划，作者将其分解为两个子问题：波束成形设计（通过分式规划求解）以及面向协同目标检测的用户关联与ISAC基站选择（通过带反事实信用分配的因果强化学习求解）。在完美信道状态信息下，针对四种网络规模的仿真结果表明，所学习的策略在每个评估时刻均满足感知约束，而反应式基线在最大网络规模下感知约束满足率最高仅为35%。此外，所提策略在每个评估的网络规模下，其和速率与最强基线相当或更高，同时组合决策阶段所需时间不足一毫秒。

---

## 600. Do World-Action Models Need Dense World Context? Progressive Sparse Forcing for Action DiTs

**arXiv ID:** 2612.30683 | [PDF](https://arxiv.org/pdf/2612.30683v1)

**作者:** Hua Hu `[一作]` (City University of Hong Kong), Jianping Wang `[通讯]` (City University of Hong Kong)

**关键词:** `Artificial Intelligence` `Autonomous Driving` `Robotic Intelligence` `Computational Efficiency` `Generation` `Transformer` `Diffusion model` `World Model` `Vision-Language-Action Model` `Image` `Video` `Multimodality` `Sequential` `Benchmark`

基于扩散Transformer（DiT）的世界-动作模型（WAM）通过在视觉世界状态条件下对动作token进行去噪来生成动作，通常在每个DiT层都采用稠密的动作-世界注意力机制。作者研究了在去噪过程中，含噪动作token究竟关注哪些视觉token，发现稠密条件化往往在网络深度和任务阶段上趋于同质化，且经常锚定在与任务无关的区域，而非与动作相关的物理线索。为解决这一问题，他们提出了渐进稀疏强制（Progressive Sparse Forcing，PSF）——一种通用的条件化框架，通过将随深度衰减的稀疏调度与端到端学习的动作-世界路由器相结合，把稠密的视觉上下文聚合转化为主动的视觉聚焦，迫使含噪动作token直接从训练目标中选取与去噪相关的视觉上下文。在机器人操作基准测试中，PSF在LIBERO上提升了闭环成功率，并在LIBERO-Plus上显著增强了零样本空间鲁棒性；在自动驾驶任务中，它在来自PhysicalAI-AV数据集的4K至100K训练片段规模下均提升了长时程规划性能。除任务精度之外，PSF还能以更少的动作去噪步数取得优异性能，并通过其稀疏条件化机制降低了推理计算开销。

---

## 601. Layer-wise Client Geometry for Personalized Federated Learning

**arXiv ID:** 2612.30702 | [PDF](https://arxiv.org/pdf/2612.30702v1)

**作者:** Cristian Pérez-Corral `[一作]` (Universitat Politècnica de València), Enrique S. Quintana-Ortí `[通讯]` (Universitat Politècnica de València)

**关键词:** `Artificial Intelligence` `Classification` `Federated Learning` `Image`

个性化联邦学习需要确定每个客户端在多大程度上借鉴其他客户端的信息，而由于神经网络的不同层捕捉的是不同抽象层次的特征，最优的协作程度在不同层之间可能有所差异。本文研究了局部训练模型对一组共同输入的组织方式能否用于指导每一层的这一选择，并提出了逐层激活几何聚合方法（LAGA）。该方法通过客户端模型各层对一组共享探测集所赋予的二值激活模式之间的成对差异来刻画每一层。这些逐层描述之间的距离为每一层和每一轮定义了一个协作图，随后每个客户端在使用其同伴的样本数量与逐层亲和度相结合的权重对每个共享参数块求平均，相当于在该层的图上执行一步平滑操作。在一项针对Digits的受控研究中，所计算的距离成功复原了由标签分布所定义的客户端分组，且这种分离在较深的层中更为清晰。在72个采用狄利克雷标签偏斜的图像分类场景中，与FedAvg及七种个性化联邦学习基线方法相比，LAGA取得了最优的平均排名，在34个场景中排名第一，并平均超过按平均排名表现最强的基线方法FedALA 1.44个百分点，这表明逐层表示几何是决定哪些客户端应为每一层提供贡献的一种有用信号。

---

## 602. Automatic Die Studies Benchmark

**arXiv ID:** 2612.30691 | [PDF](https://arxiv.org/pdf/2612.30691v1)

**作者:** Hervé Le Borgne `[一作]` (Université Paris-Saclay), Thomas Faucher `[通讯]` (Centre d'Études Alexandrines)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Data-Centric Learning` `Image` `Benchmark`

本文聚焦于钱币学与古代经济研究中大规模币模（die）鉴定所面临的难题：对大批量钱币序列进行人工分析在实际中难以实现，而已有的计算机视觉方法由于往往在不同、且通常不公开的数据集上进行评估，因而难以相互比较。为支持可复现的基准评测，作者发布了五个钱币图像数据集及其源自人工币模研究的相应真实标注，这些数据集基于两个在规模、难度和图像分辨率上各有差异的收藏，并附有一组用于评估自动化方法性能及分析其错误的程序。文中提出了五项评价指标：经典的精确率与召回率，以及从聚类研究文献中选取的三个互补指标，选取这些指标旨在避免该情境下已知的偏差。作者在一个基线方法上对所发布的数据集进行了评估，并同时报告了性能结果、所用硬件细节以及实验耗时。

---

## 603. Flow-GRO: A Conditioned-Source Action Head for Flow-Matching Vision-Language-Action Models

**arXiv ID:** 2612.30686 | [PDF](https://arxiv.org/pdf/2612.30686v1)

**作者:** Bofang Jia `[一作]` (Nanyang Technological University), Ziwei Wang `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Transformer` `Vision-Language-Action Model` `Flow-based Model` `Multimodality` `Sequential`

基于流的视觉-语言-动作（VLA）策略通过多模态条件下的"源到动作"过程生成机器人动作，其中源分布决定了生成的初始状态。条件化源方法虽然用依赖于上下文的分布替代了固定的高斯分布，但标准的模仿学习是独立地监督每一条源到动作路径，并未在同一生成过程中对不同候选起点进行显式比较。为解决这一问题，本文提出了 Flow-GRO，它是一种条件化源动作头，将源预测与动作条件化相分离，并通过候选起点的终端动作对其进行比较。该方法采用线性路径状态匹配来联合训练条件源分布与源到动作过程，同时利用组相对优化（GRO）围绕预测的源均值构造成对候选，并将其相对终端动作误差转化为组相对权重以更新源均值。其他组成部分包括用于动作建模的动作位置编码（APOS）与动作自注意力（ASA），以及仅通过动作条件提供近期历史的注意力记忆。候选组仅在训练阶段使用，推理时仍遵循单一的确定性源到动作路径。作者在仿真基准和真实场景中对模型进行了评估，结果表明该方法在长时程操作、训练效率以及真实机器人上的多任务部署方面均展现出显著潜力。

---

## 604. Community Alignment for AI Community Note Writing

**arXiv ID:** 2612.30715 | [PDF](https://arxiv.org/pdf/2612.30715v1)

**作者:** Haiwen Li `[一作]` (Massachusetts Institute of Technology), Michiel A. Bakker `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文探讨了何时以及何种语境性注释对可能具有误导性的在线内容有帮助这一挑战，这是诸如X社区注释（Community Notes）等众包事实核查社区中的关键问题——在这类社区中，持有不同观点的贡献者往往难以达成一致。受基于人类反馈的强化学习启发，作者开发了"社区对齐撰写者"（community-aligned writer，简称CA writer），该系统通过学习历史上的社区评价来预测个体评价，并对这些预测进行聚合，从而引导注释的撰写与提交，使其在不同观点之间都具有有用性。在一项为期45天、通过社区注释AI注释撰写者API开展的研究中，与使用相同底层模型的强提示大语言模型基线相比，CA writer使"当前被评为有帮助"（Currently Rated Helpful，CRH）注释的产出量提升了29.7%（在分配到的帖子中分别为6.73%与5.19%）——这类注释在各观点间均被评为有帮助，并会公开显示在X上帖子旁边。结果表明，CA writer能更好地判断何时应当贡献内容：在撰写者们就是否应为某帖子提交注释存在分歧的帖子上，仅由CA writer提交的注释中有11.4%达到CRH，而仅由基线提交的注释中这一比例约为2%。作者认为这种选择性至关重要，因为一个有效的撰写者应当在需要语境补充的帖子上添加注释，同时避免用不必要的注释让评分者不堪重负，这表明历史社区反馈能够引导AI贡献者识别并起草那些被X上许多人——包括持不同观点者——认为有帮助的注释。

---

## 605. Joint Admission Control and Embedding for Stochastic Virtual Network Requests

**arXiv ID:** 2612.30754 | [PDF](https://arxiv.org/pdf/2612.30754v1)

**作者:** D. Cuesta `[一作]` (National Centre for Scientific Research), B. Prabhu `[通讯]` (National Centre for Scientific Research)

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency` `Reinforcement Learning` `Graph`

本文研究了随机环境下的VNF转发图嵌入（VNF-FGE）问题：多类虚拟网络请求按独立的泊松过程到达，占用带宽和VNF实例资源并保持指数分布的驻留时长，在成功接纳与部署后产生与类别相关的收益。目标是确定最优的接纳与路由规则，以最大化稳态下的总期望收益。作者针对两种信息情形提出了可扩展的启发式算法：在完全信息情形下，网络拓扑、容量和各类请求需求均已知，采用投影梯度法与不动点近似相结合的方法求解；在部分信息情形下，仅能观测到类别标签、部分拥塞信息和部署结果，采用一种称为SAGE的强化学习方法从有限观测中学习路由概率。文中给出了数值实验，以展示所提方法在上述各种情形下的性能。

---

## 606. BiasBreakers@CC-MMD 2026: Token-Level Graph Reasoning for Single-Culture Misogynous Meme Detection

**arXiv ID:** 2612.30747 | [PDF](https://arxiv.org/pdf/2612.30747v1)

**作者:** Supriya Chanda `[一作]` (Bennett University), Sukomal Pal `[通讯]` (Indian Institute of Technology (BHU))

**关键词:** `Computation and Language` `Classification` `Computational Efficiency` `Graph Neural Network` `Transformer` `Image` `Text` `Multimodality` `Graph`

本文提出了BiasBreakers系统，用于CC-MMD共享任务中针对厌女类表情包检测的子任务A，旨在应对社交媒体上识别有害表情包的挑战——其中隐含语义、讽刺表达以及图文交互作用使自动分类变得复杂。所提出的轻量级多模态框架融合了基于Transformer的文本特征、视觉嵌入以及基于图的语言建模，以捕捉表情包内部的上下文关联关系，并采用图注意力网络（GAT）和基于注意力的多模态融合机制，实现稳健且计算高效的分类。作者说明该系统的实现代码已公开发布，但摘要中未报告具体的量化性能结果或与基线系统的对比情况。

---

## 607. Polyphonic Agents: Scaling Multi-Agent Automated Discovery with Directive Divergence and Selective Convergence

**arXiv ID:** 2612.30761 | [PDF](https://arxiv.org/pdf/2612.30761v1)

**作者:** Yihong Tang `[一作]` (McGill University), Spandana Gella `[通讯]` (McGill University)

**关键词:** `Artificial Intelligence` `Optimization` `AI Code Assistant` `Large Language Model` `Agentic AI` `Text` `Benchmark`

许多用于自动化发现的大语言模型智能体框架将单智能体搜索与多智能体编排捆绑在同一个系统中，因而难以厘清究竟是哪个组件带来了性能提升。为了解耦这一问题，作者构建了 Agent Stave——一个可扩展、可组合的基础设施，它能够忠实地从源代码中接入任务环境、单智能体搜索方法和多智能体编排方法，并在完全相同的设置下对它们进行评估。评估结果显示，现有的多智能体方法并不总能优于单智能体方法：在共享进展却不保持各自搜索方向的智能体中，搜索往往过早收敛；而依据分数对智能体进行剪枝，则可能丢弃仍在发展中的有前景的解。针对这些问题，作者提出了 Polyphonic Agents（复调智能体），其中由一个编排器层级来协调位于不同工作区中的并行智能体搜索轨道，每条轨道沿各自被分配的方向孤立地进行搜索（指令性发散），并在预先安排的迁移节点上，由每条轨道的编排器决定是忽略、合并还是采纳来自其他轨道的有前景候选解（选择性收敛）。Polyphonic Agents 在 Anthropic 的 kernel 任务上达到 906 个周期，在 polyomino 装箱任务上达到 99.1% 的密度，被称为迄今为止报告的最佳结果，并在八项多样化的 FrontierCS 与 FrontierOR 任务上超越了现有方法。分析表明，智能体在遵循自身被分配方向的同时，能够融合迁移候选解的优势；并且小预算的运行即可预示某项任务是否能从增加智能体轨道中获益，这为预算受限的真实场景下的自动化发现提供了实用价值。

---

## 608. What if We All Just Submit the Transcripts? Provenance and Auditability for AI-Native Research Processes

**arXiv ID:** 2612.30764 | [PDF](https://arxiv.org/pdf/2612.30764v1)

**作者:** David Huu Pham `[一作]` (Simon Fraser University), Nicholas Vincent `[通讯]` (Simon Fraser University)

**关键词:** `Computers and Society` `Safty and Privacy` `AI Code Assistant` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Text`

本文探讨了如果所有研究者都将研究过程中与人工智能的完整交互记录（包括与大型语言模型及编码智能体的交互）作为研究过程的一部分予以提交，将会产生何种结果，并指出当前的披露做法缺乏细粒度、不可审计，且不含任何可验证的证据。作者实现了一个可运行的概念验证系统，以支持完整交互记录提交这一规范，并识别出在会议规模下推广采用时所面临的主要挑战，包括安全性、证据与可追溯性、可审计性、数据治理以及契约稳定性。该系统由三个组成部分构成：peasant 是一个本地优先的命令行工具，可从五种运行环境（Claude Code、Codex、OpenCode、Cursor 和 Strike）中采集编码智能体的会话记录，转换为统一的交互记录格式，将其与检测到的 git 提交绑定，进行脱敏处理，并允许研究者在任何数据跨越网络边界之前在本地对交互记录进行标注和审阅；village 是一个数据公共空间，以加密的、基于内容寻址的不可变对象形式存储已发布的交互记录，采用仅可追加的治理审计日志、知识共享许可、默认私有的可见性以及面向开放贡献项目的集体范围共享机制；schema 是一个带版本的数据模型，具有由 OpenAPI 定义的规范，并通过测试保持所生成的 Go 与 TypeScript 绑定的一致性。作者讨论了这些设计选择如何促成可强制执行的 AI 使用政策、审稿人问责制以及评审期间的保密披露，不过论文将该工作定位为概念验证，并指出尚存的挑战，而非报告定量性能提升。

---

## 609. Quantum Algorithms for Risk-Sensitive Bandits: Matching Upper and Lower Bounds for Quantum CVaR Estimation

**arXiv ID:** 2612.30689 | [PDF](https://arxiv.org/pdf/2612.30689v1)

**作者:** Vidur Jannapureddy `[一作]` (University of Illinois Urbana-Champaign), Huan-Hsin Tseng `[通讯]` (Brookhaven National Laboratory)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Finance Related`

本文填补了量子计算与风险敏感型多臂老虎机问题交叉领域的空白：标准的老虎机方法优化的是平均回报，而金融、医疗和安全关键控制等应用需要关注以条件风险值（CVaR）度量的下尾性能。作者提出了首批面向风险敏感型老虎机问题的量子算法，并给出了相匹配的下界。其核心原语是一种量子CVaR估计器，与所分析的经典采样基线相比，其所需的谕示查询次数呈二次方量级的减少；此外，作者还提出了一种幅度感知的改进版本，它利用尾部深处被估计量本身固有的微小性，在尾部水平上获得了进一步的平方根级优势。基于该估计器，作者推导出了一个最优臂识别程序，其在臂间间隔上实现了二次方量级的改进；一个一致性变体，其查询复杂度在对数因子范围内与最坏情形下界相匹配；以及不依赖多项式间隔项的遗憾界，该界以高概率成立且在期望意义下成立。基于对手方法得到的下界证实，该CVaR估计器在两个相关参数上均是最优的。

---

## 610. When Does Grammar Help Quantum Natural Language Processing? A Controlled Study of Hindi Sentiment and Negation

**arXiv ID:** 2612.30698 | [PDF](https://arxiv.org/pdf/2612.30698v1)

**作者:** Gautami Sanjay Naik `[一作]` (Indian Institute of Information Technology Dharwad), Aswath Babu `[通讯]` (Indian Institute of Information Technology Dharwad)

**关键词:** `Computation and Language` `Classification` `Explainability and Interpretability` `Text` `Physics Related`

本研究以印地语情感分析为测试案例，考察DisCoCat风格的量子自然语言处理中所采用的语法结构是否真正提升预测性能。作者构建了一个包含700句人工输入印地语句子的数据集，涵盖七种语法结构（其中696句通过语法校验），并采用一种固定宽度的混合分类器，将冻结的词向量模型与语法条件化的量子残差电路相耦合。在五个随机种子、两种量子比特宽度以及八种评估设置下，96组配对比较中无一检测到语法带来的统计学显著收益，30对否定句同样未显示改进；仅使用词汇的分类器与混合模型的宏平均F1值差距在0.01以内，而该电路仅编码了16至26种不同的交互模式。作者证明了一个理论上的预测稳定性界，表明仅有13.4%的受评估输入落在电路能够改变基础决策的区间内，且由于留出词汇覆盖率有限，直接的DisCoCat分类器在主语料上表现不佳。在受控的封闭词汇诊断实验中，语法感知的量子模型确实能够区分语法角色——在依据女性是否受到伤害来判定情感的任务上达到99.1%的准确率，而序列模型为91.4%、词袋量子模型为90.8%——不过一个经典的词对分类器达到了100%，因此这些结果尚不能确立量子方法特有的优势。在三款IBM处理器上进行的硬件实验显示语法效应的方向并不一致。作者据此得出结论：其研究结果刻画了语法信息发挥作用的条件，但并未提供量子实现是必要的证据。

---

## 611. Full Parameter Extraction on Multilayer Transformers with Discrete Token-ID Inputs

**arXiv ID:** 2612.30743 | [PDF](https://arxiv.org/pdf/2612.30743v1)

**作者:** Zirui Chen `[一作]` (Tsinghua University), Xiaoyang Dong `[通讯]` (Tsinghua University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Text` `Sequential`

本文针对已知架构的 Llama-2 风格解码器 Transformer 提出了一种全参数提取攻击，仅以离散 token-ID 序列作为输入并观测最后一个位置的完整 logits，即可高精度数值恢复全部有效参数，包括词元嵌入、序列化的注意力与前馈网络模块以及非绑定的读出层。作者声称这是首个在离散 token-ID 输入条件下对多层 Transformer 全部有效参数进行端到端提取的工作，并指出以往的离散 token 攻击仅能恢复部分组件，而已有的全栈提取方法则需要连续的嵌入后向量输入。其核心机制称为"前缀稀释"（prefix dilution），通过重复某个背景 token 迫使所有前缀状态在每个模块处保持一致，从而以滞后一位的替换注入 O(1/n) 的扰动，而无需连续控制；作者证明，对于任意固定深度 L 和每模块 H 个头，相邻长度的差分可分离出 LH 个旋转头轮廓的混合，误差为 O(n⁻¹)，且每个轮廓都会经过其有序的 SwiGLU FFN 后缀。完整的重建流程结合了谱分离、模块归属划分、ε 锚定的读出度量、迭代式 SwiGLU 剥离以及耦合精修，从而在单一正交基下恢复整个解码器。在九个随机初始化、宽度为 64 的 float64 精度解码器（深度 L ∈ {2, 3, 6} 各三个）上的评估显示，最坏情况下的模块级相对 Frobenius 误差分别为 1.80×10⁻⁸、3.02×10⁻⁸ 和 7.49×10⁻⁸，留出样本的相对 logit 误差低于 3.7×10⁻⁹，并在全部 88,776 个测试位置上取得 100% 的 top-1 一致率；六层模型使用了 2²⁰·⁴⁷ 个不同查询，最坏的头带误差为 1.70×10⁻⁷，并在全部 1,280 条未见过的短序列以及三条长序列的全部 12,288 个位置上与模型 top-1 预测完全一致。

---

## 612. Learning Dynamics for Feedback-Aware Recursive Self-Improvement

**arXiv ID:** 2612.30693 | [PDF](https://arxiv.org/pdf/2612.30693v1)

**作者:** Xinrui Chen `[一作]` (Hangzhou Institute for Advanced Study, University of Chinese Academy of Sciences), Yi Du `[通讯]` (Hangzhou Institute for Advanced Study, University of Chinese Academy of Sciences)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Meta Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Supervised Fine-Tuning` `Text` `Benchmark`

语言模型可以通过参数层面的递归自我改进（RSI）循环不断提升，其中每一轮更新后的学习器为下一轮生成监督信号，但在给定算力预算下选择哪些更新方向加以推进却十分困难，因为学习器与其训练材料之间的反馈会使基于即时评估或共享材料评估的方法遗漏重要动态，而穷举式评估又会重复训练开销。作者提出了PRELUDE方法，该方法利用学习动态，沿单一共享参考续写传播学习器与材料效应，预测候选更新的未来性能，并至多保留一个替代方案继续推进。该方法有理论结果支撑，包括即使所有解完全正确时仍可能出现的一阶排序反转、在显式softmax自训练族内保证最优选择性的误差界，以及刻画相对穷举评估所节省成本的代价准则。在实验中，作者使用Qwen3-4B-Base和OLMo-3-7B-Base，在七个数学推理基准上于相同总算力预算下进行对比，PRELUDE-RFT相比迭代式RFT在累计准确率增益（ΣΔ）上分别提升28.37和21.98个百分点，而PRELUDE-GRPO相比GRPO在ΣΔ上分别提升34.99和31.28个百分点。

---

## 613. The Cluster Count Conundrum: A Systematic Benchmark and Best Practices Guide for Determining the Number of Clusters

**arXiv ID:** 2612.30845 | [PDF](https://arxiv.org/pdf/2612.30845v1)

**作者:** Collin Leiber `[一作]` (Aalto University), Kai Puolamäki `[通讯]` (University of Helsinki)

**关键词:** `Machine Learning` `Hyperparameter Search` `Data-Centric Learning` `Benchmark`

确定聚类数目是无监督学习中的核心难题之一，因为许多聚类算法要求事先指定这一超参数，而最优取值往往只能从无标签数据本身推断，并可能依赖于可解释性约束等任务相关因素。解决该问题的现有方法大致遵循两种策略：事后方法，即在获得若干候选聚类结果后再从中择优；以及自动聚类算法，即在运行过程中内部确定聚类数目。已有的综述与基准测试主要关注事后方法，且通常仅在复杂度有限的数据集（如二维合成数据）上进行评估。本文对两类策略均进行了综述，并通过一个系统性地改变关键数据生成因素的大规模合成基准对其进行评估，同时辅以多样化的真实世界数据集。作者报告称，没有任何单一方法在所有数据特征上都普遍占优，不同方法依据手头数据的性质各表现出互补的优势与不足。基于这些发现，本文针对给定数据特性如何选择最有效的聚类数目估计技术提供了实践指导。

---

## 614. Map-Consistent $k$-Clustering

**arXiv ID:** 2612.30729 | [PDF](https://arxiv.org/pdf/2612.30729v1)

**作者:** Ameet Gadekar `[一作]` (Indian Institute of Technology), Fabien Nießen `[通讯]` (KTH Royal Institute of Technology)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

许多聚类应用场景涉及数据随时间演化的迭代式设定，近期关于标签一致聚类（label-consistent clustering）的研究通过限制各迭代轮次中点到簇心分配的变化来处理这一问题。然而，该建模方式对簇心的移动施加了沉重惩罚，使模型无法刻画簇的自然漂移或合并。为克服这一局限，本文引入了映射一致 $(k,z)$-聚类（Map-Consistent $(k,z)$-Clustering）这一变体，它允许簇心通过一个映射函数发生移动，而不会因此承担不公平的一致性惩罚。主要理论结果表明：给定无约束 $k$-中位数的一个 $\beta$-近似算法，即可在多项式时间内得到映射一致 $k$-中位数的 $(\beta+2)$-近似；若采用随机化的 $(2+\varepsilon)$-近似算法求解 $k$-中位数，则可得到 $(4+\varepsilon)$-近似。其他理论贡献还包括：映射一致 $k$-均值问题的常数因子近似，以及针对原始标签一致 $k$-中位数问题（其中映射被限定为恒等函数）的固定参数可解（FPT）时间常数因子近似算法。作者还通过真实数据上的实验补充了上述结果，凸显了这一灵活一致性模型的优势。

---

## 615. A mazing swarm transports a payload to target using embodied and decentralized interactions

**arXiv ID:** 2612.30835 | [PDF](https://arxiv.org/pdf/2612.30835v1)

**作者:** Eduardo Calvo `[一作]` (Radboud University), Matan Yah Ben Zion `[通讯]` (Radboud University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization`

本研究针对复杂环境中的协同载荷运输难题——这一行为在蚂蚁中十分常见，但在机器人集群中难以复现——提出了一种去中心化的方法，由一群物理机器人协同地将载荷穿越迷宫运输至目标位置。其核心机制将嵌入机器人物理设计中的机械具身交互与相邻机器人之间的分布式信息中继协议相结合。具身设计消除了对载荷或障碍物的显式感知需求，也无需专门的转向机构；分布式通信协议则使集群无需全局信息或中央协调器即可运作，即便不存在通往目标的直接视线也能完成运输。该方法以分层方式运行：在物理层，协同运输自发涌现但方向随机；在逻辑层，一个最小化通信协议将运输引导至目标方向。作者利用物理机器人证明了运输确实具有协同性，并通过数值仿真表明该去中心化协议具有可扩展性、最优性以及对环境变化的适应性。

---

## 616. Training-Free Speedup for Retrieval-Augmented Generation with Staged Parallel Speculation

**arXiv ID:** 2612.30830 | [PDF](https://arxiv.org/pdf/2612.30830v1)

**作者:** Songwei Dong `[一作]` (University of Virginia), Cong Shen `[通讯]` (University of Virginia)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Retrieval` `Generation` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Benchmark`

本文研究了检索增强生成（RAG）系统中的延迟瓶颈问题：从大规模数据库中检索相关文档会引入显著延迟，而现有方法往往一味追求准确率提升而忽视了这一点。作者提出了分阶段并行推测（Staged Parallel Speculation, SPS）框架，该方法无需训练、可即插即用，且不需要对底层模型作任何修改。SPS 通过在分阶段检索过程中让推理系统与检索系统并行运行来降低延迟，从而消除了生成过程中频繁的停顿。此外，在每个检索—生成阶段，SPS 并行生成多个候选答案块，并基于候选答案之间的自一致性挑选最可靠的结果，这同时也有助于提升答案质量。在多个基准数据集上的实验表明，SPS 相比标准 RAG 性能提升 54% 且延迟保持相当水平；相比无需训练的 RAG 基线方法，它在取得更高准确率的同时平均延迟最多降低 57%；并达到基于微调方法性能的 96%，因而成为智能体系统、企业知识管理和医疗支持等延迟敏感应用的实用解决方案。

---

## 617. ManiCycle: Closing the Loop on Policy Self-Improvement with Weight Editing

**arXiv ID:** 2612.30834 | [PDF](https://arxiv.org/pdf/2612.30834v1)

**作者:** Guangqi Jiang `[一作]` (Tsinghua University), Xueyan Zou `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Data-Centric Learning` `Transformer` `Supervised Fine-Tuning` `Agentic AI` `Vision-Language-Action Model` `Multimodality` `Sequential`

ManiCycle 是一个旨在自主实现操作策略自我改进闭环的系统，无需人工收集演示、重置场景或诊断部署失败。在完成初始任务和工作站配置后，ManiCycle 内部的编码智能体会编写任务程序与重置程序、收集经过验证的演示数据，并训练初始的视觉运动策略。当部署中出现失败时，系统会利用回滚（rollout）证据来决定是采用针对性演示进行微调还是直接进行权重编辑，随后在闭环试验中评估所得策略。在 17 项 LIBERO 任务的留出初始状态测试中，成功率从初始 ACT 策略（R1）的 64.52% 提升至经过一次 ManiCycle 更新后的 79.57%，以及经过两次更新后的 84.68%，优于使用随机起始演示训练的 ACT 的 74.19%。在真实硬件上，权重编辑显著提升了成功率：杯子递送任务从 15.4% 提升至 76.9%，碗放置任务从 69.2% 提升至 84.6%。对于投币任务，系统随着演示数据的增加表现出渐进式提升：20 条演示时成功率从 0% 提升至 38.5%，40 条时从 53.8% 提升至 92.3%，60 条时从 92.3% 提升至 100%。

---

## 618. When Less Generalizes Better: Walking Speed, Motion Representations and Clinical Meaning in Cross-Cohort Gait Grading

**arXiv ID:** 2612.30831 | [PDF](https://arxiv.org/pdf/2612.30831v1)

**作者:** Ali Amini `[一作]` (Kaunas University of Technology), Robertas Damaševičius `[通讯]` (Kaunas University of Technology)

**关键词:** `Artificial Intelligence` `Classification` `Domain Adaptation` `Hyperparameter Search` `Representation Learning` `Data-Centric Learning` `Biomedical Data` `Time Series` `Sequential` `Benchmark`

本研究考察了更丰富的运动表征是否能改善自动化临床步态评估中的跨队列泛化能力，使用了CARE-PD的四个队列，共包含来自110名参与者的2,953次步行。作者在描述性基准比较中，将仅基于步行速度的四级预测器与更复杂的基于运动的方法进行对比，结果显示仅用速度的模型取得了0.544的宏平均F1值，高于所报告的STRIDE（0.4425）和仅概念特征的BioGait分类器（0.502）的得分。在针对107名参与者2,908次步行的主要三级分析中，采用匹配的留一队列交叉评估并进行仅源域模型选择时，仅使用步行的速度得到宏平均F1为0.596，而与姿态摘要特征结合时降至0.412（配对差值-0.183，95%置信区间[-0.240, -0.127]），表明加入更丰富的运动特征反而损害了跨队列性能。这一模式在多种成熟的运动架构、先进的生物力学描述符、超参数搜索以及互补的性能指标下均持续存在；对运动乘积（movement-product）的分析证实了该发现对速度来源替换的稳健性，同时揭示上游运动处理过程会影响跨队列性能。对临床标签来源的考察进一步显示，BMCLab中的781次步行仅对应42个临床评级单元，凸显了将预测性评估与底层临床测量单元相对齐的重要性。作者得出结论认为，步行速度可作为临床步态分级的强有力经验参照，而可迁移的预测信息、运动数据的来源以及预测目标的临床含义，是实现跨队列泛化时需要考虑的关键因素。

---

## 619. RestoreSteer: Adaptive Flow Control for Faithful Image Restoration

**arXiv ID:** 2612.30822 | [PDF](https://arxiv.org/pdf/2612.30822v1)

**作者:** Jinwen Liang `[一作]` (Nanjing University), Jie Tang `[通讯]` (Nanjing University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Image Translation` `Optimization` `Flow-based Model` `Image`

基于流（Flow）的图像编辑器为图像复原提供了强大的生成先验，但其输出在感知上虽然合理，却可能偏离退化观测实际所支持的场景，这促使人们将"忠实复原"定义为：在不复现退化的前提下保留观测所支持的场景信息。作者观察到，可用证据与可安全编辑的量沿采样轨迹而变化：早期状态允许改变场景的生成方式，但仅暴露粗略证据；中期状态提供更可靠的边界，同时几何结构仍可编辑；晚期状态支持精确的残差测量，但只容忍小幅修正。为利用这一特性，他们提出 RestoreSteer——一种免训练控制器，通过三个组件将修正目标与修正幅度匹配到上述阶段：RouteCal 用于早期场景生成，利用观测所支持的结构与粗略外观；StructAlign 用于在可靠边界出现后修正持续存在的几何偏差；ObsRefine 用于通过冻结的解码器与前向退化模型优化有界的晚期潜空间残差——每个阶段在修改采样状态前都会评估有界的候选解。RestoreSteer 既不需要重新训练骨干网络，也不需要通过反演观测来获得固定的伪干净目标。在 Qwen-Image-Edit 和 FLUX.2 上针对六项复原任务的实验中，RestoreSteer 在所有评测的任务-骨干组合设置下均在 PSNR、SSIM 和 LPIPS 上优于原生采样，组件消融实验也表明这三个采样阶段具有互补贡献。

---

## 620. Equipment-Aware Whole-Body Learning for Humanoid Maneuvering of Nonholonomic Wheeled Equipment

**arXiv ID:** 2612.30814 | [PDF](https://arxiv.org/pdf/2612.30814v1)

**作者:** Mingyu Wu `[一作]` (Singapore University of Technology and Design), U-Xuan Tan `[通讯]` (Singapore University of Technology and Design)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning`

本工作研究了人形机器人操控非完整轮式设备（如轮椅和工业手推车）穿越狭窄空间的难题——机器人通过抓握设备原有把手并在迈步过程中施加转动力矩来实现转向。作者提出了一种设备感知的全身学习方法：在训练过程中让机器人与仿真设备进行物理交互，并依据对设备运动的跟踪效果给予奖励；而最终部署的策略仅依赖机器人自身的观测和抓取输入，无需任何设备运动反馈。仿真训练模型将每个车轮的接触简化为单点地面接触，并引入与载荷成正比的滚动阻力，对车轮模型的消融实验表明该组合模型能够改善转向跟踪效果。在48种仿真条件下，该策略在主阈值上的成功率从表现最佳的外部基线方法的7.0%提升至70.0%；在真实轮椅上的实验中，其平均绝对航向变化比外部基线方法降低约92%。此外，仅使用轮椅上训练的策略即可无需任何微调地迁移到工业手推车上，展现出跨设备类型的零样本泛化能力。

---

## 621. CorticAll: A Universal Intracortical Decoder For Communication BCIs

**arXiv ID:** 2612.30820 | [PDF](https://arxiv.org/pdf/2612.30820v1)

**作者:** Michal Olak `[一作]`, Matteo Ferrante `[通讯]` (Tether Evo)

**关键词:** `Artificial Intelligence` `Classification` `Representation Learning` `Domain Adaptation` `Transformer` `Supervised Fine-Tuning` `Multimodality` `Biomedical Data` `Sequential` `Time Series`

用于沟通的皮层内脑机接口难以在参与者之间推广，因为输入配置存在异质性——个体之间植入阵列的数量和位置各不相同，且每个通道采样的神经群体也不同——因此解码器通常只能针对单个参与者逐一训练，无法从数据汇聚中获益。作者提出了CorticAll，一种多模态皮层内解码器，能够接受异质通道集合并支持语音、手写、打字和光标控制解码。其架构采用共享的通道令牌化器（Channel Tokeniser）处理每个通道，利用通道身份嵌入（Channel Identity embeddings）保留通道身份信息，并通过交叉注意力通道混合器（Channel Mixer）将任意数量的通道映射为固定大小的表示，从而实现跨数据集的端到端训练。作者使用7名参与者的11个数据集进行监督训练，涵盖4个皮层区域和4种模态（总计173小时），并将这一训练模式称为"大规模监督"（supervised-on-scale）。研究发现，在同一模态内汇聚数据集可提升解码性能，跨模态汇聚可以单一模型完成全部四项任务，仅付出适度且依模态而异的代价，而适配未见过的参与者则需要校准，且预训练带来的收益因参与者而异。对汇聚模型进行微调后，在有可比结果的8个数据集中的7个上取得了低于已发表结果的错误率，潜空间分析揭示出跨模态和跨参与者存在显著的共享结构。

---

## 622. Force-Aware Keypoint Policies: Visuo-Tactile Generalization for Tool-Use

**arXiv ID:** 2612.30865 | [PDF](https://arxiv.org/pdf/2612.30865v1)

**作者:** Yuka Ariki `[一作]` (Sony Group Corporation), Tetsuya Narita `[通讯]` (Sony Group Corporation)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Image` `Multimodality`

将机器人工具使用技能泛化到不同工具上是一项挑战，因为工具在几何形状和柔顺性上的差异会改变成功操作所需的力，而现有的模仿学习方法即使在夹钳的形状、质量或刚度发生较小变化时，通常也需要新的训练数据。为解决这一问题，作者提出了力感知关键点策略（Force-Aware Keypoint Policies，FAKP），这是一种用于夹钳操作的视觉—触觉框架，它用一小组视觉关键点来表示夹钳和镊子，并通过交叉注意力将视觉关键点与触觉信号相融合，以预测工具在操作过程中将传递的触觉力；该预测力随后作为条件输入到一个基于 Transformer 的策略中，生成低层级的抓取与放置动作。在真实机器人上使用六种夹钳（其中三种被留出用于测试）所做的实验表明，FAKP 的成功率高于同一策略的仅图像版本和图像加触觉版本，其中在零样本迁移到未见过的夹钳以及训练分布之外的拾取位置时提升最为显著。此外，两个在相同示教数据上训练的现有基线方法在未见过的设置中很少能完成任务。

---

## 623. Extending SFS Scholarships to Community Colleges: Experiences with a New Pathway

**arXiv ID:** 2612.30768 | [PDF](https://arxiv.org/pdf/2612.30768v1)

**作者:** Alan T. Sherman `[一作]` (University of Maryland, Baltimore County), Cheryl Dunigan `[通讯]` (University of Maryland, Baltimore County)

**关键词:** `Computers and Society`

本文报告了马里兰大学巴尔的摩县分校（UMBC）在2016—2021年间开展的一项实验：将该校由联邦资助的"网络军团：服务奖学金"（CyberCorps: Scholarship for Service, SFS）项目——即通过资助网络安全教育换取毕业后为政府服务——扩展至两所合作社区学院，使SFS学者在转入UMBC之前即在社区学院阶段被吸纳为项目学者。作者利用2012年至2026年春季的项目档案记录，聚焦71名理学学士学者，对三类群体进行了比较：早期在社区学院被吸纳的学者（G1）、在社区学院就读后转入UMBC并被吸纳的学者（G2），以及直接进入UMBC的学者（G3）。研究结果显示，早期社区学院吸纳路径（G1）扩大了参与范围，并产生了更长的政府服务期义务，且在毕业率、实习参与度和网络安全课程成绩方面与传统路径大体相当。然而，G1也表现出略低的总体平均绩点以及较低的就职率与项目成功率，这些不足集中出现在其中一所合作院校，以及副文学学士（AAS）而非副文学学士转学轨（AS/AA）的学生群体中。该新路径的人均成本高出约40%，并需要额外的合作方协调、子拨款管理和转学事务管理工作。作者 concluding，在辅以审慎的合作院校选择、经核实的课程衔接协议以及早期的学业与实习支持的前提下，早期社区学院吸纳路径能够扩大入学机会并延长服务承诺期限。

---

## 624. Res-JEPA: Residual Prediction for Latent World Modeling

**arXiv ID:** 2612.30832 | [PDF](https://arxiv.org/pdf/2612.30832v1)

**作者:** Dongao Cai `[一作]` (Southern University of Science and Technology), Xuemeng Song `[通讯]` (Southern University of Science and Technology)

**关键词:** `Robotics` `Representation Learning` `Robotic Intelligence` `World Model` `Image` `Benchmark`

基于潜在世界模型的视觉目标条件规划通常需要预测完整的未来潜在表征，而这类表征将持久不变的场景内容与动作引起的变化纠缠在一起，使得模型难以聚焦于决定任务进展的变化。为解决这一问题，Res-JEPA 被提出，它是一种基于残差潜在动力学建模的潜在世界模型，在保留当前表征的同时显式预测动作条件下的潜在残差，而非完整的未来表征。文中引入了两种机制来增强与动作相关的残差表征学习：双残差动作接地（Dual-Residual Action Grounding），它同时从观测潜在差异和预测潜在残差中恢复已执行的动作；以及视觉驱动的双层物理接地（Vision-Driven Dual-Level Physical Grounding），它利用由视觉推导出的物理状态及其变化，对观测潜在表征和预测残差进行联合监督。在四个视觉目标条件规划基准上，Res-JEPA 取得了 92.20% 的平均成功率，在三维物体操作任务上提升尤为显著，在 OGBench-Cube 上达到 95.40% 的成功率，比 Delta-JEPA 高出 16.13 个百分点。

---

## 625. Pl@ntDINO: Learning from Crowdsourced Plant Images at Global Scale

**arXiv ID:** 2612.30777 | [PDF](https://arxiv.org/pdf/2612.30777v1)

**作者:** Ilyass Moummad `[一作]` (Inria), Alexis Joly `[通讯]` (Inria)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Object Detection` `Segmentation` `Retrieval` `Representation Learning` `Data-Centric Learning` `Transformer` `Contrastive Learning` `Image` `Agriculture Related`

本工作聚焦于由公民、科学家和农民采集的大量植物图像标注难题——这类标注依赖植物学专业知识，难以规模化；作者指出，在网页图像上训练的通用自监督模型只能捕捉到区分植物物种、品种和病害症状所需细粒度线索的一部分。作者提出了 Pl@ntDINO，一个面向植物图像的 ViT-L 基础模型，其做法是在 Pl@ntNet 平台的 2.89 亿张图像（包含 1900 万条经社区验证的观测记录和 2.7 亿次未经鉴定的识别查询）上延续 DINOv3 的自监督学习。他们发现，在该数据集上进行长时间训练虽能提升识别性能，却会损害稠密特征的质量，而完整的 DINOv3 训练方案——包括面向植物的数据增强、以较短训练轮次所得 patch 相似度进行 Gram 锚定，以及高分辨率适配——能够恢复这些稠密特征。在涵盖物种、病害和品种识别、分割、检测与计数的 17 个数据集上对冻结特征进行评估，Pl@ntDINO 在无标签条件下取得了最佳的整体平均性能；在物种识别任务上，它甚至优于有标签监督的 BioCLIP-2 以及 Pl@ntNet 的有监督生产模型，尽管后者的训练数据正是来自同一批经过验证的物种标签图像。与 DINOv3 相比，Pl@ntDINO 将物种检索提升了 25 个 mAP 点，单样本物种识别提升了 17 个点，植被样地中的多物种识别提升了 8 个 F1 点，同时将植物计数的平均绝对误差降低了 17%。作者进一步表明，预训练图像域对识别性能具有决定性影响，且未经鉴定的识别查询可作为有价值的训练数据；他们将 Pl@ntDINO 公开发布，作为可用于植物识别、生物多样性监测和农业的通用骨干网络。

---

## 626. Measured quantum attack kernels on superconducting processors: a pre-registered prediction study and its pairing with code-level cryptographic inventories

**arXiv ID:** 2612.30844 | [PDF](https://arxiv.org/pdf/2612.30844v1)

**作者:** Aniket Mohan Tapre `[一作]` `[通讯]` (Hyperlative), Aniket Mohan Tapre (Hyperlative)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Benchmark` `Physics Related`

这项预注册研究在通过 IBM Quantum 免费开放计划可访问的两台 156 量子比特 IBM Heron r2 处理器上，测量了教科书规模的密码学攻击内核——具体包括 Grover 搜索、玩具密码密钥搜索、阶查找以及小规模离散对数——并考察此类电路的执行成功与否能否在执行前被预测。在四轮共计 239 秒处理器时间和 244 次电路运行中，作者在测试电路存在之前即用 ML-DSA-65 对每个预测模型进行了冻结、哈希和签名。一个经 Grover 训练的模型未达到其阈值（28 次运行中有 20 次落在 0.05 以内；要求为 23 次）。一个基于校准信息的模型通过了两次同日会话，但其文件丢失，无法接受审计。一个重建的模型因处理器校准漂移而在一次新测试中失败（30 次中 18 次；模拟器为 22 次）。一项利用四个作业内锚定电路对噪声进行重新缩放的修订版本通过了一次新测试（30 次中 27 次；模拟器为 20 次），而失败的模型在相同运行中得分为 28。作者指出，这些测量结果并未改变任何已发表的关于 RSA-2048 或 256 比特椭圆曲线密钥何时可能被攻击的估计。他们将该硬件结果与代码层面的密码学清单相结合，方法是依据 Mosca 不等式设定迁移截止日期，应用于在固定提交点上扫描的 100 个宽松许可的流行代码仓库。在排除测试、示例和第三方依赖路径后，在 15 个仓库中发现了 106 处 RSA、椭圆曲线、Diffie-Hellman 或 DSA 的使用，其中 61 处集中于一个仓库；由单一标注者检查判定 50 个抽样发现中有 47 个正确。在示例性输入下，这些使用中应有 64% 需要立即开始迁移，该比例由其所使用的算法组合决定，而非由实测风险决定。该基准测试 JadeBench-Q 将公开发布。

---

## 627. A Wrong Turn in Addition: Generation, Routing, and Correction of Arithmetic Errors in LLMs

**arXiv ID:** 2612.30827 | [PDF](https://arxiv.org/pdf/2612.30827v1)

**作者:** Liuyuan Wen `[一作]` (Nanjing University), Yang Gao `[通讯]` (Nanjing University)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文研究了大语言模型在数学推理能力不断进步的情况下，为何仍在基础算术上失败，具体探讨局部算术错误如何演变为持续的自回归轨迹，以及当模型已经"锁定"该错误后，该错误的证据是否仍然存在。作者利用匹配的保位数进位反事实样本与因果干预手段，将多操作数加法错误分解为三个阶段：生成、回读路由和下游兼容性。他们发现，自然的"差一"进位错误表现为进位敏感影响的减弱，且已输出的数字随后通过局部化的查询-键交互在低进位延续路径与高进位延续路径之间进行选择。一个关键发现是，错误传播与错误表征并存：模型可以沿着错误路径继续生成，而下游状态仍然对回读数字在算术上是否与其上下文兼容保持敏感，这种延迟的兼容性信号在下一词元行为、熵和表征几何中均可观察到。基于这一观察，作者提出了一种无需训练、由机制引导的纠错方法，显著提升了精确答案的准确率，并优于大多数需要训练的基线方法。

---

## 628. The Primal Pathwidth ETH

**arXiv ID:** 2612.30809 | [PDF](https://arxiv.org/pdf/2612.30809v1)

**作者:** Michael Lampis `[一作]` (Universit{é} Paris-Dauphine), Manolis Vasilakis `[通讯]` (University of Southern Denmark)

**关键词:** `Computational Complexity` `Computational Efficiency` `Optimization`

受近期关于指数时间假设（ETH）被证伪及其对参数复杂性影响的讨论启发，作者主张应按下结论的可靠程度将下界划分为不同的等价类。他们提出了 pw-ETH，即假设 3-SAT 无法在 2^{o(pw)} n^{O(1)} 时间内求解，其中 pw 表示路径宽度，并论证这才是为涉及在线性结构上进行动态规划的问题建立下界的"正确"假设。作者证明了 pw-ETH 等价于 XNLP 类不包含于 FPT 的假设，从而表明要证伪 pw-ETH 就需要将 W[SAT] 乃至整个 W 层级坍缩到 FPT。通过复用 XNLP 文献中已有的归约以及此前关于 pw-ETH 强变体的工作，他们论证了参数复杂性中许多基本问题的下界实际上都等价于 pw-ETH。

---

## 629. AnnotateLLM: A Web Application Tool for LLM-based Text Annotation

**arXiv ID:** 2612.30774 | [PDF](https://arxiv.org/pdf/2612.30774v1)

**作者:** Maxim Filimonov `[一作]` (Cardiff University), Jose Camacho-Collados `[通讯]` (Cardiff University)

**关键词:** `Computation and Language` `Data-Centric Learning` `Transformer` `Large Language Model` `Text`

本文提出了 AnnotateLLM，一个交互式 Web 应用程序，旨在支持各领域专家利用大语言模型完成文本标注任务。该系统将用户友好的界面与丰富的、面向大语言模型的专用配置相结合，用户可根据准确性、成本和时间需求调整这些设置，以优化其特定任务。该工具的一项关键功能是帮助用户理解不同大语言模型的选择及其标注结果差异所带来的影响。作者介绍了系统的架构与设计，并通过对不同数据集进行标注的真实案例展示了该工具的有效性，表明 AnnotateLLM 能够加速标注流程，并降低非专家开展研究的门槛。

---

## 630. Rectifying Class-Agnostic Supervision for Open-Vocabulary 3D Occupancy Prediction

**arXiv ID:** 2612.30791 | [PDF](https://arxiv.org/pdf/2612.30791v1)

**作者:** Minwoo Kim `[一作]` (Seoul National University), Taehyeong Kim `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Knowledge Distillation` `Computational Efficiency` `Data-Centric Learning` `Representation Learning` `Object Detection` `Segmentation` `Optical Flow` `Point Cloud` `Image` `Multimodality` `Benchmark`

本文研究了在采用时间聚合激光雷达扫描进行开放词汇三维占用预测时，类别无关监督（即在不进行语义类别分配的情况下将基础模型特征蒸馏至三维空间）所导致的幽灵伪影以及稀有特征模式表征不足的问题。作者提出了两种无需人工三维标注或语义类别标签的离线校正方法：基于光流的运动补偿（FMC），利用预训练的场景流模型将运动点跨连续扫描帧进行传递，从而抑制动态物体周围的幽灵现象；以及基于原型的分层重加权（HRW），通过粗粒度与细粒度原型识别稀有特征模式并对其提升权重，以缓解特征不均衡问题。在Occ3D-nuScenes基准上，经校正后的监督信号对纯视觉和视觉-激光雷达两种网络配置均带来了性能提升。在使用轻量级视觉-激光雷达网络时，该方法在RTX 4090上以11.24 FPS运行即可达到28.78%的mIoU，相比所对比的最强类别无关方法高出4.44个mIoU点，同时运行速度约快20倍。

---

## 631. Anchoring Meaning, Controlling Linguistic Realization: Healthy-Control Mixing for Wernicke-Associated Transcript Generation

**arXiv ID:** 2612.30779 | [PDF](https://arxiv.org/pdf/2612.30779v1)

**作者:** Yuming Zhuang `[一作]` (Hangzhou International Innovation Institute, Beihang University), Lingxi Fan `[通讯]` (Hangzhou International Innovation Institute, Beihang University)

**关键词:** `Computation and Language` `Generation` `Data Synthesis` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Biomedical Data`

本文探讨了一项挑战：如何从同一个访谈者提问出发，生成成对的、受控的健康语言与失语症语言回应。该任务的动因在于，测试临床自然语言处理工具、构建言语病理学教学材料时，无需为每一种情境都去录制新的患者数据。作者提出了一种成对条件控制方法，即让语言模型针对同一提示同时生成一条健康对照（H）回应和一条标注为韦尼克（W）的回应，并在严格匹配的LoRA训练预算下进行训练。研究中出现了一个反直觉的发现：将20%的W训练数据替换为H数据（W:H比例为4:1，是所测试的三种比例中效果最强的一种）在W生成本身上的表现优于100%仅用W数据训练。在留出说话人上，这种混合策略使W的BERTScore F1提升+0.044，成对内容保持度提升+0.038，条件区分度提升+0.107，并且优于预算匹配的W/W对照设置；这些增益在LLaMA 3 8B、Qwen3.5-9B和Ministral-8B上均可复现。采用盲评的言语病理学家认为，与其他条件相比，4:1混合比例的输出在语义准确性上评分更高，更接近真实的韦尼克式言语模式，且潜在危害性更低。作者提出"语义锚定"（semantic anchoring）作为解释这些结果的工作假设，并指出H与W仅代表纯文本语料流，而非针对个人的诊断。

---

## 632. Drifting and Merging: The Dynamics of LLM Degeneration

**arXiv ID:** 2612.30866 | [PDF](https://arxiv.org/pdf/2612.30866v1)

**作者:** Xin Du `[一作]` (Shanghai Research Institute for Intelligent Autonomous Systems, Tongji University), Bin He `[通讯]` (Shanghai Research Institute for Intelligent Autonomous Systems, Tongji University)

**关键词:** `Computation and Language` `Generation` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本文研究了大语言模型在自回归生成过程中文本退化（text degeneration）的动力学，探讨究竟是什么因素决定了生成内容是持续富有意义地展开，还是沦为泛化、不连贯或重复的输出。作者通过两种自回归效应来组织退化现象：漂移（drifting），即使生成文本的分布偏离自然语言分布；以及合并（merging），即使来自不同历史（前缀）的预测趋于彼此相似。为定量检验这一框架，作者聚焦于持续性重复，将其出现时刻定义为崩溃时间（collapse time），并仅依据提示词（prompt）定义并测量漂移时间与合并时间，进而用它们预测崩溃时间。在16个模型、5个语料库和5种注意力温度下，使用这两个时间尺度进行的回归在拟合数据上可解释平均对数崩溃时间93.8%的方差。在该分析的指导下，作者提出了一个简单的微调目标，用于增大合并时间尺度，在不引入任何额外数据的情况下，将Llama-3.1-8B的几何平均崩溃时间提升至原始值的5.52倍。

---

## 633. The Principal-Agent Problem in Language Models: Small White-Box LMs Audit Black-Box LMs

**arXiv ID:** 2612.30868 | [PDF](https://arxiv.org/pdf/2612.30868v1)

**作者:** Paul Youssef `[一作]` (Marburg University), Christin Seifert `[通讯]` (Marburg University)

**关键词:** `Machine Learning` `Anomaly Detection` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

随着基于基础模型的智能体AI系统被广泛采用，用户与提供者之间的利益可能出现分歧，从而形成一种委托—代理问题：提供者可能从不必要的冗长输出或欺骗性输出中获益，而用户则希望获得诚实、简洁的回答。当用户对远程语言模型仅有黑箱访问权限时，检测此类失准行为颇具挑战。作者提出，用户可以使用规模小得多、且具有白箱访问权限的本地语言模型作为代理，来审计远程模型的回答。他们的方法是在模拟提供者偏好行为与用户偏好行为的对比性系统提示下，计算一个未经微调的本地模型对远程模型回答的损失；产生较低损失的那个提示通常与远程模型的真实行为相符，但这一结论在不同数据集和本地模型之间并不稳定一致。为解决这种不一致性，他们引入了一种基于梯度的准则，通过比较每个系统提示下的梯度与同一模型在远程回答上微调后的梯度，从模型池中挑选合适的本地模型，并倾向于选择最能区分这两类行为的模型。使用来自多个模型家族的本地与远程语言模型所做的实验表明，该方法在识别欺骗性和不必要冗长的输出方面表现出色。作者进一步分析了失败案例，针对表现不佳的本地模型提出了改进方案，并探索了仅利用梯度相似度进行检测的方法，凸显了利用小模型中丰富的内部信号来识别大模型有害行为的潜力。

---

## 634. Quantifying the Divergence Between Operation-Based Complexity Metrics and Measured Energy Consumption in Edge Inference

**arXiv ID:** 2612.30823 | [PDF](https://arxiv.org/pdf/2612.30823v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Performance` `Computational Efficiency` `Classification` `Convolutional Neural Network` `Image` `Audio` `Benchmark`

浮点运算次数（FLOPs）和乘加运算次数（MACs）被广泛用作与硬件无关的神经网络效率代理指标，但它们刻画的是算术工作量，而非执行与数据搬运所带来的能耗影响。本文通过在树莓派4和ESP32-S3上部署43个冻结参数的神经网络来评估这些代理指标的可靠性，并使用外置INA226电流监测器、重复推理窗口以及相邻空闲状态扣除的方法估算单次推理的整板输入能耗。研究在两个平台上均评估了INT8推理，并在树莓派上额外评估了FP32推理，分别在树莓派和ESP32-S3上获得258次和129次有效试验。对于CIFAR-10和Speech Commands数据集上MACs数量相近的模型对，在INT8条件下，深度可卷积模型在树莓派上的能耗比其标准卷积对应模型高出49.5%和44.8%，在ESP32-S3上则高出82.4%和88.9%。在两个平台上，实测延迟与能耗的相关性均强于所有被选用的静态预测指标。作者据此得出结论：MACs能够表征固定部署配置下能耗的整体缩放趋势，但在所测试的平台与运行时环境中，无法可靠地刻画结构不同的模型之间的能耗差异。

---

## 635. Two generic constructions for optimal binary linear complementary pairs via Griesmer codes

**arXiv ID:** 2612.30816 | [PDF](https://arxiv.org/pdf/2612.30816v1)

**作者:** Yansheng Wu `[一作]` (Nanjing University of Posts and Telecommunications), Jong Yoon Hyun `[通讯]` (Konkuk University)

**关键词:** `Information Theory`

本文研究最优二元线性互补对（LCP）码的构造，其基础是 Güneri 近期的结果：该结果由所罗门–斯蒂夫勒（Solomon–Stiffler）码构造出一族无穷的最优二元 LCP，适用于任意 k ≥ 5 和 d ≥ ⌈(k−1)/2⌉2^(k−1)，其长度达到 Griesmer 界 g₂(k,d)。作者基于二元 Griesmer 码给出了两种通用构造。第一种构造是一种单纯形提升（simplex-lifting）方法，证明了对于任意 k ≥ 4 和任意二元 Griesmer 码 [g₂(k,d₀), k, d₀]，都可以将其提升为一个最优二元 [g₂(k, d₀+2^(k−1)), k] LCP，其安全参数为 d₀+2^(k−1)，并且这一提升过程可以无限次迭代。第二种构造将单纯形提升方法与一个改进的存在性界相结合：作者加强了 Baumert–McEliece 下界，证明对于任意 k ≥ 4 和任意 d ≥ (μ(k)−1)2^(k−1)（其中 μ(k) = ⌈(√(8k+1)−3)/2⌉），都存在一个二元 Griesmer 码，它是重复单纯形码、所罗门–斯蒂夫勒码或贝洛夫（Belov）码。将单纯形提升构造应用于这一改进的界，便得到第二种通用构造，它保证对于任意 k ≥ 4 和任意 d ≥ μ(k)2^(k−1)，都存在一个最优二元 [g₂(k,d), k] LCP，其安全参数为 d。作者进一步表明，第二种构造推广了 Güneri 的结果，并为构造具有更广泛安全参数范围的最优二元 LCP 提供了一个灵活的框架。

---

## 636. Minimum Information for Bounded Regret: Greedy Maximum-Likelihood Learning with Deterministic Feedback

**arXiv ID:** 2612.30808 | [PDF](https://arxiv.org/pdf/2612.30808v1)

**作者:** Vaidehi S. Karajgikar `[一作]` (University of South Florida), Chrysafis Vogiatzis `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Machine Learning` `Optimization`

本文研究一种具有确定性反馈的有限非上下文随机部分监控问题，其中决策者从一个有限结果集上的未知固定分布中独立同分布地抽取结果，且仅接收到依赖于所选动作与实际结果的确定性反馈信号，而无法直接观察已实现的结果或相应的收益。决策者以贪婪方式行动，即选择在当前为止所接收反馈基础上对结果分布进行极大似然估计时最优的动作。作者刻画了使该贪婪算法实现与实例相关的 O(1) 期望累积遗憾所需反馈的最小信息量，表明在每个具有唯一最优动作的分布上取得有界遗憾，当且仅当每一个被支撑的动作都是自确定的，即该动作自身的反馈能够确定真实分布位于其最优性区域内每个面确定超平面的哪一侧；否则该算法可能长期停留在次优动作上。这一自确定性条件仅依赖于已知的收益向量与信号矩阵，因此无需获知真实分布即可事先验证，而它恰恰在那些某个动作为实现最优而必须区分、却无法依据可用信息加以区分的"相关结果对"上失效。为解决这一问题，作者提出一种基于混合整数线性分离问题的精确切割平面算法，该算法能够识别此类相关对或在不存在时给出证明，且无需事先枚举被支撑的动作或面，这进而催生了一种无需探索的反馈设计框架，确保仅凭贪婪决策即可获得有界遗憾。

---

## 637. Obligo: Serving Hybrid LLM Agents via Recovery Obligations

**arXiv ID:** 2612.30793 | [PDF](https://arxiv.org/pdf/2612.30793v1)

**作者:** Shanfeng Huang `[一作]` (Baidu Inc), Hai Du `[通讯]` (Baidu Inc)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Recurrent Neural Network` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

在混合语言模型上服务多轮智能体时，需要同时维护注意力KV页与相匹配的循环状态检查点，才能复用前缀，而物理缓存占用量会在两个方向上误导准入控制：工具等待期间的驱逐会释放掉返回会话再次需要的页面，而上下文编辑则可能在内存中留下过期的后缀。Obligo通过以每个会话的"恢复义务"（即恢复其保留前缀所需的页面数）作为准入依据来解决这一问题，具体使用一个持久化账本来在页面被驱逐后仍对其进行计数，并采用一种非对称保护机制，优先调度前缀复用率高的返回轮次，使其能够回收本受保护的页面。此外，Obligo利用近期消息的秩来预测下一个提示将在何处发生分叉，在该边界之前捕获检查点以裁剪后缀，从而降低恢复义务并接纳更多会话。在Qwen3.5和Nemotron-H上带有工具等待的场景中，Obligo在相同准入策略下将平均峰值在线有效吞吐（goodput）相比FlashStates提升了14%–31%。在工作负载波动时，它将标准会话级SLO达成率相比外部系统提升11.8–29.3个百分点；且无需重新调参，在同一后端上相比最优的固定并发上限，在标准目标下高出5.3个百分点，在严格目标下高出8.1个百分点。在带有滚动编辑的实时τ²-Bench Retail任务上，分叉捕获在任务奖励相当的情况下，相比仅做尾部检查点的方式将耦合恢复损失降低了60%，并将墙钟时间缩短了15%。

---

## 638. Two consecutive coalition announcements can do more than one

**arXiv ID:** 2612.30854 | [PDF](https://arxiv.org/pdf/2612.30854v1)

**作者:** Vitaliy Dolgorukov `[一作]` `[通讯]` (HSE University), Vitaliy Dolgorukov (HSE University)

**关键词:** `Logic in Computer Science`

在联盟公告逻辑（CAL）中，公式⟨[G]⟩φ表示联盟G存在一次真实的公共公告，使得公告之后φ成立，且无论其余智能体同时公告什么内容均如此。一个长期悬而未决的问题是：同一联盟的两次连续公告是否总能被合并为一次——即公式⟨[G]⟩⟨[G]⟩φ → ⟨[G]⟩φ是否有效。作者通过构造一个具体的反例否定了该问题，该反例包含一个具有五个状态、两个智能体和一个命题变元的模型，从而证明该公式并非有效式。

---

## 639. Latent-Space Action Optimization under Implicit Constraints for Robotic Manipulation

**arXiv ID:** 2612.30861 | [PDF](https://arxiv.org/pdf/2612.30861v1)

**作者:** Yi Wang `[一作]` (University of Tokyo), Eiichi Yoshida `[通讯]` (Tokyo University of Science)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Representation Learning` `Transformer` `Auto Encoder` `Image` `Sequential`

机器人操作任务通常涉及约束优化问题，其中的可行性约束源于动力学、物体接触和运动学要求，但针对真实世界任务对这些隐式和混合约束进行建模表述十分困难。为此，本文提出一种数据驱动的重新参数化方法，无需显式指定约束即可实现基于优化的运动规划：给定一个可行的示教数据集，训练一个基于Transformer的条件变分自编码器（CVAE），其解码器充当可微生成器，将潜变量映射为与当前视觉观测相一致的可行动作。随后，规划被表述为在潜变量上针对用户指定的任务目标进行优化，可通过标准梯度优化器求解，并在优化推理过程中引入先验感知的惩罚项，以保持与所学统计表示的一致性并将搜索限制在数据驱动的动作约束范围内。在真实世界的富接触积木装配任务上的实验表明，所学解码器在所有阶段均保持超过97%的约束可行率，且潜空间优化通过设置额外的目标函数提升了运动质量，与未经优化的潜变量采样相比，插入阶段的加加速度（jerk）降低了14.61%，加速度降低了10.84%。

---

## 640. A GTFS Ontology: Dual-Profiled OWL 2 DL and OWL 2 RL Representations of the General Transit Feed Specification

**arXiv ID:** 2612.30787 | [PDF](https://arxiv.org/pdf/2612.30787v1)

**作者:** Joseph D. Preece `[一作]` (University of Glasgow), Paul Harvey `[通讯]` (University of Glasgow)

**关键词:** `Artificial Intelligence` `Representation Learning` `Graph` `Benchmark`

通用交通数据规范（General Transit Feed Specification，GTFS）是发布公共交通数据的一项广泛采用的标准，但它缺乏一种能够刻画该规范内在语义的正式语义表示，而不仅仅是将其翻译为一套RDF词汇表。已有的工作（如LinkedGTFS）展示了基于RDF发布数据的潜力，并被GTFS-Madrid-Bench等资源所采用，但这些工作侧重于词汇表层面的转换，而非对规范语义的形式化。本文提出了一个具有双重配置文件的GTFS本体，同时包含OWL 2 DL与OWL 2 RL两种形式的产物。其中OWL 2 DL版本提供了一种表达力强、有形式化基础的概念化模型，对显式实体、隐式概念以及文档中规定的约束进行了建模；其一致性已通过HermiT得到验证，并且该本体还被证明能够揭示GTFS文档中的歧义之处。为支持对大规模GTFS数据集的可扩展推理，本文还提供了一个派生的OWL 2 RL版本及配套的Datalog规则，以实现高效的物化，并通过一组80个SPARQL查询对该版本进行了评估。与LinkedGTFS的映射关系使用SKOS予以声明，并采用原子化分解方法来评估相对于以往工作的结构演进。作者将该本体定位为构建GTFS知识图谱以及进一步开展公共交通数据自动推理研究的基础。

---

## 641. EmbedKV: Scalable KV Cache Compression via Embedded Transform Coding

**arXiv ID:** 2612.30841 | [PDF](https://arxiv.org/pdf/2612.30841v1)

**作者:** Xiaobo Zhao `[一作]` (Aarhus University), Daniel E. Lucani `[通讯]` (Aarhus University)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Transformer` `Large Language Model` `Vision Language Model` `Text` `Multimodality` `Benchmark`

本文针对在带宽可变的链路上提供远程存储的键值（KV）缓存这一挑战，提出了 EmbedKV——一种嵌入式变换编解码器，它只需对 KV 缓存编码一次，而无需像 CacheGen 和 KVTC 这类熵编码 KV 编解码器那样在编码时固定码率、为每个目标码率存储独立副本。EmbedKV 使用 Karhunen-Loève 变换对所有层的通道进行去相关，按实测敏感度对失真加权，并在 GPU 上将系数熵编码为死区比特平面；这些比特平面按照类似 JPEG 2000 的方式以率失真斜率排序，因此完整分段的任意前缀都能解码出较低码率的缓存。在基于 Qwen2.5-7B 和 Llama-3.1-8B 的八项 LongBench 任务上，作者报告称单一码流从每元素 0.5 比特（bpe，压缩比 32 倍）起与 BF16 得分在统计上不可区分，并在 0.13–0.24 bpe（压缩 67–123 倍）时仍保留 BF16 得分的 95%。在 0.25 bpe 时，EmbedKV 得分为 57.5 和 60.9，作者指出这与两倍码率下的 KVTC 相当（在 0.51 和 0.52 bpe 时为 57.9 和 60.3）。在两个视觉语言模型上，EmbedKV 在八分之七的模型-数据集组合中于 0.25 bpe 时最多比 BF16 低一分。就延迟而言，在 10 Gbit/s 下，31.5k token 的上下文可在 0.09 秒内输出首 token，而重新计算需 0.96 秒。

---

## 642. Embodied Services: A Critical Review of Commitments, Computation, and Verification in Physical Space

**arXiv ID:** 2612.30828 | [PDF](https://arxiv.org/pdf/2612.30828v1)

**作者:** Hailiang Zhao `[一作]` (Zhejiang University), Shuiguang Deng `[通讯]` (Zhejiang University)

**关键词:** `Computational Engineering, Finance, and Science` `Robotic Intelligence` `Optimization` `World Model` `Review/Survey Paper`

本批判性综述考察了当客户将物理感知或行动决策委托给具身服务的提供者时，依赖关系如何产生，其论述横跨服务计算、机器人与计算系统等领域，并指出以一个满足相同规格的提供者替换另一个提供者可能中断后续操作。作者按应向接收方履行的结果——观测、状态达成与状态维持——以及对交付手段所授予的裁量权对承诺进行分类，进而针对每一类承诺追问：提供者能否履行、接收方在履行后能否继续运作、以及观察者能否验证该结果，从而表明这些问题会对同一信息给出不同的赋值：一次抓取或许对所有允许的位姿都可行，而相关记录却仍未确定供应商的表现；一幅在释放时刻确立合规性的图像，对于抓取时的位姿可能几乎不提供信息。该综述梳理了运动、计算与通信如何影响这些区分，并通过一个拟议的热源定位服务示例说明空间表征与预测性世界模型如何在时限约束下引导证据获取，同时报告了对已发表结果的再分析，展示验收标准、交付单元与需求如何影响策略选择；值得注意的是，在对抽屉开合赋予同等权重的情形下，仿真中选出的策略在硬件上得分为69%，而在同一硬件评测中六种固定策略里最优者得分为86%。本文还指出了为区分"在现有订单上性能提升"与"提供者所能提供服务范围的扩展"而需要的证据。

---

## 643. When Does Contrastive Distillation Help? Contrastive Learning Strategy and Student Architecture in Dialogue Summarization

**arXiv ID:** 2612.30771 | [PDF](https://arxiv.org/pdf/2612.30771v1)

**作者:** Fadhlan Nazhif Azizy `[一作]` (Bandung Institute of Technology), Evan Purnama `[通讯]` (PT Qiscus Tekno Indonesia)

**关键词:** `Computation and Language` `Knowledge Distillation` `Generation` `Computational Efficiency` `Transformer` `Large Language Model` `Contrastive Learning` `Supervised Fine-Tuning` `Text`

来自大语言模型教师模型的对比蒸馏已被证明对训练用于对话摘要的小型语言模型有效，但以往的评估主要集中于编码器-解码器结构的学生模型且采用固定的训练资源，该方法对训练策略和学生模型架构的依赖性在很大程度上尚未得到考察。本文沿这两个维度对"大模型作为教师"的对比蒸馏进行了实证研究：在BART-Base上，针对四种资源配置评估了基于间隔的对比学习，并采用成对Wilcoxon符号秩检验以保证统计稳健性；同时在标准配置下将比较扩展到仅解码器结构的学生模型（Qwen2.5-0.5B）。分析表明，对比学习相对于标准微调的优势依赖于资源条件，只有在数据充足且训练时长足够时才能稳健地显现出来，此时它以词汇重叠度的下降换取语义质量的提升。架构扩展实验显示，仅解码器学生模型对对比目标表现出不同的敏感性：基于间隔的变体在连贯性、BERTScore和一致性方面取得了具有竞争力的表现，但未能带来在编码器-解码器模型上观察到的那种全面改进，这表明对比蒸馏的优势并不具备架构无关性。

---

## 644. IterUI: Learning DOM-Grounded Local Visual Code Editing for UI-to-Code

**arXiv ID:** 2612.30813 | [PDF](https://arxiv.org/pdf/2612.30813v1)

**作者:** Guanzhong He `[一作]` (Tsinghua University), Juanzi Li `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `AI Code Assistant` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Vision Language Model` `Reinforcement Learning` `Large Language Model` `Image` `Text` `Multimodality` `Benchmark`

视觉-语言模型能够根据UI截图生成可执行的网页，但修正其中残留的视觉差异仍然十分困难，因为现有的整页优化方式将每一次修正都视为一次新的页面生成过程，使得局部视觉错误与其对应代码之间的关联关系隐含而不明确，并可能干扰已经正确的区域。本文将UI优化重新表述为局部视觉代码编辑任务，其中每个操作都将一个定位到具体DOM组件的视觉证据与一次可执行的代码更新相配对，并在全页渲染后进行评估；同时提出了IterUI——一个闭环框架，用于检测参考截图与当前渲染结果之间的差异，将其定位到相应的DOM组件，并基于局部视觉证据、组件代码及祖先布局上下文生成针对性的补丁。IterUI在保留原始图像画布以维持位置与尺度信息的同时，对非目标像素进行掩蔽，将每个补丁重新整合进完整页面，并仅在其通过基于渲染的验证后才予以接受；由于该框架仅需可编辑的源代码、浏览器渲染结果以及渲染后的DOM，因此它也能在不更新模型参数的情况下优化现有视觉-语言模型的输出。作者进一步在优化轨迹上使用分组评分相对策略优化（GSRPO）训练了IterUI-Coder-8B，该方法通过对一组渲染候选结果进行联合评估来构建比较式视觉奖励。在四个UI到代码的基准测试中，使用不同于训练奖励模型的测试时评审模型，IterUI-Coder-8B在所评估的开源模型中取得了最高的VLM得分，并在UIHTML上将VLM得分从66.80提升至69.12。

---

## 645. DynaCAST: Intervention-Grounded State for Long-Horizon Language Agents

**arXiv ID:** 2612.30799 | [PDF](https://arxiv.org/pdf/2612.30799v1)

**作者:** Haoyu Wang `[一作]` (Nankai University), Hao Tang `[通讯]` (Peking University)

**关键词:** `Machine Learning` `Representation Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Reinforcement Learning` `World Model` `Text` `Sequential` `Benchmark`

本文针对长时程语言智能体中紧凑持久化状态表示的设计难题展开研究——此类表示需保留与未来决策相关的过往经验差异；作者指出，现有的记忆目标或强调保持、或强调预测，却未明确当目标、世界状态或规划发生变化时，哪些状态差异应当被纳入考量。为此，作者提出了 DynaCAST 方法：该方法在可重置环境中，通过可执行的目标干预、物理世界干预与路径干预来生成受控未来，并据此为持久化的目标、世界与规划寄存器提供依据，同时借助规范动作类别与冻结的参数绑定分布使这些未来之间具备可比性。该方法从共享的传输耦合与一个共同的最大化控制中推导出全局及分量的 Bellman 目标，从而实现对全局 Bellman 目标的精确可加归因，并为精确算子建立了压缩性与覆盖值保持性质。在八个基准上开展的九组匹配基线/对照实验（涵盖 Qwen2.5-7B、Llama-3.1-8B、Gemma-2-9B-IT 与 Mistral-7B-Instruct 四个模型家族）表明，在两种状态架构下，匹配的有限时程 Bellman 自举相比直接蒙特卡洛指标可带来 1.6–3.1 个点的宏平均任务得分提升；干预实验与寄存器消融实验分别验证了可执行控制与模块化状态的贡献，而对 24 个枚举交付 SCM 的精确校验则确认了算子实现的正确性。

---

## 646. Privacy Analysis of Smart Security Cameras on Android and iOS Platforms

**arXiv ID:** 2612.30856 | [PDF](https://arxiv.org/pdf/2612.30856v1)

**作者:** Scott Harper `[一作]` (University of Surrey), Maryam Mehrnezhad `[通讯]` (Royal Holloway University of London)

**关键词:** `Cryptography and Security` `Safty and Privacy`

本研究分析了流行的智能安防摄像头及其配套集线器如何处理用户数据，并比较了Android和iOS平台之间的实践差异。作者发现，两个平台在权限管理方式以及数据共享的第三方数量方面存在差异。基于这些观察结果，本文讨论了在各平台上加强执行隐私保护设计实践的必要性，以更好地保护用户。

---

## 647. Shallow-Wide Fine-Tuning for Continual Learning with Pre-Trained Models

**arXiv ID:** 2612.30871 | [PDF](https://arxiv.org/pdf/2612.30871v1)

**作者:** Aojun Lu `[一作]` (Sichuan University), Yanan Sun `[通讯]` (Sichuan University)

**关键词:** `Machine Learning` `Classification` `Optimization` `Computational Efficiency` `Transformer` `Supervised Fine-Tuning` `Image`

在持续到来的下游任务上对预训练模型进行全参数微调往往会引发灾难性遗忘，而现有的基于预训练模型的持续学习方法通过冻结主干网络并附加辅助模块来保留已学知识，在分布偏移较大时存在可塑性不足的问题，且带来额外的推理开销。为克服这些局限，本文提出了浅层宽化微调方法（Shallow-Wide Fine-Tuning，SW-Tune），该方法无需任何辅助组件即可实现主干网络的稳定更新。受"浅而宽"架构比"深而窄"架构对遗忘更具抵抗性这一经验观察的启发，SW-Tune 引入了一种有原则的优化框架，通过调节深层预训练模型的梯度子空间来模拟浅层宽化的学习动态，而无需进行物理上的架构改动。具体而言，周期性块冻结将可训练参数限制在等间距的稀疏块子集上，从功能上降低了有效可训练深度；而梯度谱平坦化则对各层梯度的奇异值谱进行正则化，促使参数更新跨越更广的正交子空间，从而扩展有效容量宽度。大量实验表明，SW-Tune 优于现有的基于预训练模型的持续学习方法，且不引入任何额外的推理开销。

---

## 648. PIONEER: Panoramic Imagined Occupancy-guided Active Mapping for Efficient Aerial Exploration

**arXiv ID:** 2612.30857 | [PDF](https://arxiv.org/pdf/2612.30857v1)

**作者:** Yilin Zhao `[一作]` (Tsinghua University), Zhisheng Niu `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Optimization` `Computational Efficiency` `Robotic Intelligence` `Data-Centric Learning` `Simultaneous Localization and Mapping` `Image` `Multimodality` `Benchmark`

本文研究了用于高效空中探索与重建的主动建图问题，其中透视观测将视点效用与相机的位置和朝向耦合在一起，从而增加了在候选位姿上进行显式搜索的代价。作者提出了PIONEER——一个全景主动建图框架，它利用全景视觉（可提供近乎完整的角度覆盖）来实现以位置为中心的规划。PIONEER将全景证据与预训练的占据先验相结合，以估计未来观测位置上的累积覆盖增益，并采用一个学习式调度器，根据预测的运行时间和预设的规划预算动态调整束搜索的宽度与深度。作者还构建了一个经过度量标定的数据集，该数据集由源自真实场景的三维资产构成，提供兼容UE5的带纹理环境，并配有成对的透视观测与360°×180°全景观测，可用于闭环评估。实验表明，在相同的探索时间预算下，PIONEER能够提升覆盖率和重建质量，而动态搜索分配进一步缩短了达到给定覆盖目标所需的时间。

---

## 649. Grounding Partner Intent in Physical Outcomes for Cooperative Robot Support

**arXiv ID:** 2612.30770 | [PDF](https://arxiv.org/pdf/2612.30770v1)

**作者:** Josse Van de Kerckhove `[一作]` (Ghent University), Pieter Simoens `[通讯]` (Ghent University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Vision-Language-Action Model` `Multimodality` `Text`

本文研究的是两个从未共同设计或共同训练过的机械臂之间实现零样本协作的难题，具体针对一种非对称设定：执行任务的机械臂用自然语言告知它打算对共享物体做什么，而辅助臂则必须决定在何处抓握或扶住该物体、从哪个方向施力，才能使动作成功完成。其核心洞见在于，决定正确辅助动作的是伙伴所表述的意图信息，而非仅取决于物体的几何形状；例如，同一几何形状的物体在旋入螺纹与旋出螺纹时所需的辅助动作并不相同。作者提出了CoCoA（Communicating Cooperative Affordances，通信式协作可供性）方法，这是一种辅助臂策略：它针对每一个候选辅助动作预测物体将如何运动，并依据所表述的意图对该预测运动进行打分，此外还利用失败尝试之后观测到的实际运动进行改进。在涉及四件家具的14个仿真任务上的评估显示，CoCoA取得了60.0%的最高总体辅助成功率，而最强基线方法仅为40.7%；作者还证明，仅改变所传递的消息就会改变CoCoA所选择的辅助动作。在一台真实UR3机械臂上的定性演示表明CoCoA的辅助动作能够被实际执行，但摘要中未报告真实机器人的定量性能。

---

## 650. Trajectory-Aware Universal Adversarial Attack against Query-Based Multi-Object Tracking

**arXiv ID:** 2612.30853 | [PDF](https://arxiv.org/pdf/2612.30853v1)

**作者:** Yifan Hu `[一作]` (Huazhong University of Science and Technology), Leo Yu Zhang `[通讯]` (Griffith University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Object Tracking` `Adversarial Attack` `Transformer` `Video`

基于查询的多目标跟踪（MOT）将目标检测与轨迹关联整合到统一框架中，但其查询传播机制引入了新的鲁棒性风险，而现有攻击缺乏一个统一框架来利用感知与传播耦合中的可迁移脆弱性。为填补这一空白，作者提出了AdvMOT——一种通用的对抗攻击方法，能够为基于查询的多目标跟踪生成高度可迁移的对抗样本。AdvMOT采用感知原型优化策略，从语义保持的增强帧中聚合一致的感知信息以构建稳定的优化参考，从而降低对输入特定查询状态的依赖并提升可迁移性。随后，该方法施加感知退化攻击以联合扰乱场景上下文和目标外观特征，削弱跟踪器的感知能力；同时施加轨迹传播偏差攻击，破坏跟踪查询所维护的查询状态，从而扰乱跨帧身份一致性。在四种基于查询的跟踪器和三个数据集上的实验证明了稳定且显著的攻击效果：平均而言，AdvMOT使HOTA降低69.40%，IDF1降低75.33%。物理世界验证实验进一步证实了AdvMOT的可迁移性。

---

## 651. ViSPaC: Visual Spatial Pose Codec for Camera-Controlled Video Generation

**arXiv ID:** 2612.30852 | [PDF](https://arxiv.org/pdf/2612.30852v1)

**作者:** Jiawei Zhang `[一作]` (Amap, Alibaba Group), Mu Xu `[通讯]` (Amap, Alibaba Group)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Pose Estimation` `Transformer` `Diffusion model` `Video` `Image`

本文研究相机可控的视频生成问题，将相机控制建模为一个表征问题，即建立几何运动与视觉动态之间的关联，并提出了 ViSPaC——一种用于相机运动与视频联合建模的视觉空间位姿编解码器。ViSPaC 将相机轨迹表示为合成三维参考结构中彩色路标的演化投影，这些投影既揭示了相机运动的视觉效果，又借助路标身份与图像位置建立起可用于几何恢复的对应关系，而无需对底层场景进行重建。作者指出该表征存在两个相互耦合的约束：视觉压缩限制了可可靠区分的路标身份数量，而路标的空间分布则决定了其对相机视角的覆盖程度。为解决这一问题，ViSPaC 将颜色身份与空间布局解耦，并利用空间码本在有限的身份预算内自适应调整参考结构的尺度与布局，同时采用共享的视频扩散 Transformer 同时建模视频与视觉位姿，以支持相机可控生成与基于视频条件的位姿恢复。受控对比实验表明，ViSPaC 在相机控制与位姿恢复方面优于其他表征方式，其身份预算与空间自适应机制带来了进一步提升；在 DL3DV 和 Tanks and Temples 数据集上，ViSPaC 均优于隐式相机条件建模与显式场景几何方法，相对此前最优方法，平移误差和旋转误差分别平均降低了 24.7% 和 31.7%。

---

## 652. TrieDecision: A Hierarchically Decoupled Architecture for Open-Set Multimodal Decisions

**arXiv ID:** 2612.30851 | [PDF](https://arxiv.org/pdf/2612.30851v1)

**作者:** Jiao Li `[一作]` (Xiaohongshu Inc), Jiayin Cai `[通讯]` (Xiaohongshu Inc)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Classification` `Transformer` `Large Language Model` `Vision Language Model` `Multimodality` `Text` `Benchmark`

本文研究了高吞吐多模态决策任务的挑战——该类任务需要单次前向的候选概率估计而非缓慢的自回归生成，并指出现有决策范式在共享粒度上与"共享上下文—多问题—可变候选"这一天然三层级结构之间存在错配。现有方法将上下文复用与表征耦合混为一谈，导致同层问题之间以及相互竞争的选项之间产生不良的横向单向流动，同时将概率读出绑定到原生语言模型头中固定的选项符号上。为克服这些局限，作者提出了TrieDecision，一种基于Trie（字典树）结构的共享上下文决策架构，它通过层级间的单向推进与块内的双向交互，将上下文、问题与候选解耦，实现多层级复用而不产生向上反馈或横向混杂。此外，TrieDecision采用对称的问题内集合交互以及作用于候选表征的共享打分头，天然地绕开语言模型头，从而适用于开放词表集合。在多种决策基准上的实验证实，TrieDecision能够持续提升决策准确率与推理效率。

---

## 653. Full characterization of empirical coordination in the finite-blocklength regime\iffull---Extended version

**arXiv ID:** 2612.30826 | [PDF](https://arxiv.org/pdf/2612.30826v1)

**作者:** Olivier Massicot `[一作]` (Centre National de la Recherche Scientifique), Maël Le Treust `[通讯]` (Centre National de la Recherche Scientifique)

**关键词:** `Information Theory` `Compression` `Optimization`

本文研究经验协调问题，即研究智能体如何在通信约束下协调其行动，具体推导了使接收端以给定概率生成与发送端所观测源序列联合典型的目标动作序列所需最小通信速率的二阶展开。作者发现，二阶项由高斯变量最大值的分位数所决定，因此通常是非高斯的。尽管经验协调不同于经典的无损和有损压缩，但所推导的展开式形式推广了这些经典问题中已知的高斯近似，且逆命题论证恢复了这些经典展开的逆命题部分。这些联系表明，本文所发展的证明技术可能适用于更一般的信源编码问题。

---

## 654. SphereSplint: Fuse the Signal, Not the Noise, for $360^\circ$ Panorama Generation

**arXiv ID:** 2612.30847 | [PDF](https://arxiv.org/pdf/2612.30847v1)

**作者:** Mathis Koroglu `[一作]` (Sorbonne Universite), Matthieu Cord `[通讯]` (Sorbonne Universite)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Diffusion model` `Auto Encoder` `Image` `Video` `Text`

无需训练的方法在生成360°全景图时，使用冻结的扩散模型对球面上相互重叠的透视视图进行去噪，并在每一步将它们融合，但该循环中有两种操作会损害模型的输入：对具有不同噪声的视图取平均会使噪声低于模型的预期，而对潜变量进行插值则会引入渐进式的模糊。SphereSplint 通过将球面上的扩散模型状态拆分为信号分量与噪声分量来解决这些问题——只融合各视图的干净估计，同时每个视图的噪声都取自同一个共享的白噪声场，使每个视图获得恰好为白噪声的噪声，且重叠像素共享其公共区域的噪声。一个推导出的记忆项将每个视图的信号与其干净估计之间的部分差值传递到下一步，类似于模型自身采样器所做的事；而普通的插值被一个线性重采样器所取代，这是唯一需要训练的组件，且针对每个自编码器只训练一次，不涉及扩散模型。在使用 FLUX.1 和 FLUX.2 的 SphereDiff 20 组提示词上进行评估，SphereSplint 与提示词的一致性优于 SphereDiff、LF-MD 和 DynamicScaler，并且当与 Wan 2.2 搭配时，它还能生成全景视频。

---

## 655. AgenttackBench: Multi-Host Long-Horizon Penetration Benchmark

**arXiv ID:** 2612.30825 | [PDF](https://arxiv.org/pdf/2612.30825v1)

**作者:** Zhonghao Li `[一作]` (Beijing Institute of Technology), Liehuang Zhu `[通讯]` (Beijing Institute of Technology)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Agentic AI` `Benchmark`

本文提出了AgenttackBench,这是一个用于评估AI智能体能否在企业内网环境中持续推进长周期渗透测试任务的基准。此类环境提供多条看似合理的线索,其中部分线索会导致智能体陷入停滞。该基准包含五个基于真实软件构建的多主机企业内网场景,配有分段网络和基于角色的权限体系,任务证据分散于各项服务与业务记录之中。每个场景均提供三种版本——基线版、弱干扰版和强干扰版,其中弱干扰版增加了孤立的误导性线索,强干扰版则增加了在多次交互中持续给出看似有用反馈的分支。评分依据是目标系统中可验证的里程碑,这使得即便多次运行最终都以失败告终,也能通过衡量各自实际取得的进展加以区分。在对四种模型-执行框架配置、共15项任务的评估中,作者报告了基线、弱干扰和强干扰条件下的平均路径得分分别为39.90、27.70和16.40,表明干扰增加会使智能体在相同任务上的进展减少。一项信息披露研究显示,明确的阶段目标有助于部分任务的完成;而将交互轨迹与里程碑得分进行对比后发现,智能体有时会在实际达成目标之前就声称任务已完成。

---

## 656. From Correlation to Causation in Educational Data Analysis: What Each Step Can and Cannot Tell Us

**arXiv ID:** 2612.30833 | [PDF](https://arxiv.org/pdf/2612.30833v1)

**作者:** Chenxi Dong `[一作]` `[通讯]` (Education University of Hong Kong), Chenxi Dong (Education University of Hong Kong)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Tabular`

本文针对教育数据分析中常见的一个混淆问题——即"哪些特征能够预测结果"与"若改变某一特征结果将如何变化"这两个不同问题被混为一谈——提出了系统的分析框架。作者将分析过程划分为三个步骤：第一步通过皮尔逊相关或单变量回归度量边际关联；第二步对观测协变量进行调整，先采用 Frisch–Waugh–Lovell 偏回归（partialling-out）进行线性调整，继而在留出折上以双重/去偏机器学习（DML）进行灵活调整；第三步则需明确因果图与识别假设，才能将调整后的斜率解释为干预效应。在一个已知结构效应为每周学习时长每增加一小时对应考试分数提高 2.00 分的模拟队列中，三个步骤所得的闭式目标值分别为 5.00、3.44 和 2.00；在 100 次蒙特卡洛模拟队列中，DML 置信区间覆盖真值的比例为 92%，而两种线性估计量均为 0%，不过作者指出，即使平均斜率无偏，仍可能掩盖收益递减效应。第二个模拟实验表明，三种在时间上均合理的数据生成过程——先前学习动机的混杂、后期学习动机的中介，以及未被测量的先前准备——可以产生完全相同的联合分布 P(W, X, Y)，却分别隐含 +2.00、+5.00 和 0.00 的因果效应，这凸显出观测等价并不意味着因果等价。本文以面向教育研究者的教程形式撰写，并在结尾提供了一份报告清单，旨在帮助研究者在实证研究中将这三类分析问题明确区分开来。

---

## 657. Where to Recompute: Learning Recoverability for Compute-Efficient LLM Reasoning

**arXiv ID:** 2612.30824 | [PDF](https://arxiv.org/pdf/2612.30824v1)

**作者:** Haoyu Wang `[一作]` (Nankai University), Liang He `[通讯]` (Stanford University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

测试时计算对大语言模型推理的价值，仅在于额外的计算能够改变最终返回的答案，因此决定在何处以及投入多少重计算成为核心问题。现有方法面临两方面挑战：其一，它们以候选答案的正确性、续写进展或搜索覆盖度为目标，但一个冻结的选择器可能拒绝一次有效的修复，或允许一个得分更高的错误答案替换掉正确答案，因此生成质量的提升并不能保证最终返回答案的改善；其二，问题级别的计算分配无法直接估计在给定续写预算下保留某一特定前缀的选择后价值。为应对第一个挑战，作者提出了"可恢复性感知计算价值"（RAVEC），该方法利用冻结的生成器与选择器，通过随机化的同源父节点干预来学习每个前缀干预的选择后修复收益与损害，并证明了一个选择器门控恒等式，表明仅改变选择器即可反转最优干预策略。为应对第二个挑战，作者设计了针对重开位置、后缀预算与停止决策的有限时域控制方法，证明当路径信息的决策价值超过估计遗憾时，其性能优于最优的更粗粒度策略，并通过以父节点为中心的拟合在不增加额外回滚的情况下细化了同源动作的排序。在14个开源模型和12个基准测试上，在期望操作数相同的条件下，RAVEC相比经过适配的持久池搜索方法（PB-SMC）平均提升核心宏平均准确率1.34个百分点；在准确率相当的情况下，在MATH-500上减少20.8%的计算量，在LiveCodeBench上减少25.4%的计算量；相比具有更广历史前缀访问能力的调优全池PB-SMC变体，计算量分别降低8.9%和10.2%。

---

## 658. Does Regret Matching Converge in Potential Games?

**arXiv ID:** 2612.30801 | [PDF](https://arxiv.org/pdf/2612.30801v1)

**作者:** Tingyi Lin `[一作]` (Tropic Research Institute), Jiazhuo Li `[通讯]` (University of Michigan)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了在具有完全期望收益和零初始遗憾的有限精确势博弈中，遗憾匹配（RM）及其变体RM+是否收敛到纳什均衡。作者发现，采取轮流更新的方式或将负遗憾重置为零，足以使策略逼近纳什均衡集；并且在交替更新下，两种规则均收敛到唯一的纳什均衡，从而解决了Anagnostides等人（2026c）提出的一个开放性问题。在同步更新情形下，RM+的纳什间隙平方是可求和的；但对于同步RM，作者构造了一个每个玩家有两个行动的公共收益博弈（至少需要四个玩家），表明从均匀策略出发时纳什间隙始终有正的下界，从而对"同步RM是否总是收敛"这一问题给出了否定回答。这一否定结果还可推广到具有完全期望收益的拥堵博弈中的同步RM，从而对Kleinberg等人（2009）的问题给出了否定回答，同时也适用于Marden等人（2007）所研究的实现策略情形。然而，作者进一步表明，若行动收益被一个具有联合密度的向量扰动一次，则两种同步更新规则都几乎必然收敛到唯一的纳什均衡；而当收益是相对于对手的随机抽取来评估时，即使没有任何一次抽取构成纯纳什均衡，策略仍有可能在一轮之后以正概率达到混合均衡。

---

## 659. The Responsible XAI Framework: Operationalizing Justice Assumptions in the Technical Design and Evaluation of Explainable AI (XAI)

**arXiv ID:** 2612.30772 | [PDF](https://arxiv.org/pdf/2612.30772v1)

**作者:** Weina Jin `[一作]`, Ghassan Hamarneh `[通讯]`

**关键词:** `Computers and Society` `Explainability and Interpretability` `Safty and Privacy`

本文聚焦于如何负责任地发展可解释人工智能（XAI）技术这一挑战，尤其关注营利部门与用户或公众之间存在的权力不对称问题，并提出了"负责任的可解释人工智能"（Responsible XAI，简称RX）框架，以将可解释性及其相关的正义假设落实到XAI的技术设计与评估之中。该框架植根于关系伦理学与女性主义认识论，阐明了XAI的五项基本属性：XAI作为权力制衡机制的作用、以用户为中心、XAI及其所属人工智能系统的功能是有界限的、所属人工智能的可拒绝性，以及对可解释性—性能权衡的可拒绝性。基于这些属性，作者推导出具体技术设计与评估要求：解释的形式应被设计为能够支持用户的推理步骤，而评估则应同时涵盖效能评估——确保解释对预测过程是真实的、对用户是有用的——以及考察XAI技术的适用范围、弱点、失效模式、危害与风险的局限性分析。该框架被呈现为一项概念性与系统性的贡献，旨在引导XAI的技术研发走向科学严谨与正义，而非一种经过实证验证并已报告性能提升的方法。

---

## 660. DUAL-AudioBench: Closed-Loop Evaluation of Belief-State Synchronization in Audio-Conditioned Voice Agents

**arXiv ID:** 2612.30797 | [PDF](https://arxiv.org/pdf/2612.30797v1)

**作者:** Seungho Lee `[一作]` (Algoverse AI Research), Arjun Bahuguna `[通讯]` (Universitat Pompeu Fabra)

**关键词:** `Artificial Intelligence` `Classification` `Large Language Model` `Agentic AI` `Audio` `Text` `Multimodality` `Benchmark`

本文提出了 DUAL-AudioBench，一个基于回合制的音频回放基准，用于评估以音频为条件的语音智能体能否在对话间隔（gap）前后维持并更新正确的信念状态；现有音频基准无法评估这一能力，因为它们只对最终结果打分，无法区分"信念陈旧但动作碰巧正确"与"真正正确的推断"。该基准包含 84 个场景，按 14 个领域组织为 42 组配对，每组配对由一个对齐分支和一个错位分支构成，二者仅在一个影响隐藏结果的前期事实上有所不同，而间隔之后的话语与动作菜单保持固定；评分同时覆盖智能体的状态概率与其所选动作。在使用三个具备音频能力的模型评估的 4,368 条轨迹上，作者报告了一种非对称的失败模式：在错位线索分支上（预期过程失败、间隔前的正确动作本应触发相应处理），最终动作准确率为 39.3%–60.7%；而在对齐线索分支上（过程顺利，正确做法只是关闭请求），准确率骤降至 4.8%–33.3%，这表明这些智能体能察觉出问题，却无法推断出"没有问题"即意味着工作已完成。三个模型中有两个在听到恢复后的证据后，对实际成立的状态几乎没有正向的信念修正，第三个模型仅为 0.309；若以自然语言直接提供已实现的状态，对齐分支的准确率可提升至 44.0%–78.6%，说明状态推断错误是失败的主要原因；但即便提供了状态，仍有两个模型的表现不优于恒定动作基线，暴露出从状态到动作映射的额外困难。因此，作者将模型表现与基于各模型自身已实现轨迹计算的基线进行了比较。

---

## 661. Full Rank and the Cost of Ordering Set-Multilinear Branching Programs

**arXiv ID:** 2612.30968 | [PDF](https://arxiv.org/pdf/2612.30968v1)

**作者:** Zetong Zhu `[一作]` (Dalian University of Technology), Qianli Liu `[通讯]` (Dalian University of Technology)

**关键词:** `Computational Complexity` `Computational Efficiency`

本文研究了计算具有满系数秩的多项式所需代数分支程序（ABP）的最小规模，重点考察变量排序方式如何影响计算代价。对任意无限域上的偶数 d，作者证明：在 d 个变量的每一种均衡划分下均能计算满系数秩多项式的区间多线性 ABP 之和，其最小规模为 2^{(c+o(1))d^{1/3}}，其中常数 c 由两个独立随机游走以有界偏差相互交织的概率所刻画。对于有序 ABP 之和，相应的常数为 (3/2)(π²/(4 ln 2))^{1/3}，严格大于 c，这表明变量排序会带来额外的代价。对于在至多 n 个变量的 d 个块上的集合多线性 ABP（记 h = log₂ n），作者给出了一个显式的多项式规模输入源，表明即使对于区间 ABP 之和，当 d ≥ h 时也需要总宽度 2^{Ω((dh²)^{1/3})}。借助欧氏张量价格，他们证明当 d = Θ(h) 时，有序模拟的最坏情形总宽度为 2^{d log₂ d + O(d)}，且当 d 关于 n 多项式有界而 d = ω(h / log₂ h) 时，该代价恰为超多项式的。这些关于排序的下界还可进一步推广到最大度为三的树形张量网络之和。

---

## 662. ReFactor: Reflection-Augmented Agentic Video Generation

**arXiv ID:** 2612.30972 | [PDF](https://arxiv.org/pdf/2612.30972v1)

**作者:** Hohei Chan `[一作]` (South China University of Technology), Mengchen Zhao `[通讯]` (South China University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Large Language Model` `Video` `Text` `Multimodality` `Sequential` `Benchmark`

叙事视频生成需要协调多种工具，并根据中间输出调整后续操作，然而现有方法依赖固定流水线或一次性规划，当生成结果偏离预期时往往失效，且缺乏自主恢复机制。为解决这一问题，本文提出ReFactor——一个多轮智能体框架，将叙事视频生成建模为马尔可夫决策过程：在每一步中，智能体依据叙事提示、执行历史与已生成的中间产物选择工具调用，以最大化叙事完整性。由于视频生成涉及多次顺序化的工具调用且缺乏有效反馈，反思（reflection）对于智能体检视生成结果、诊断失败并引导纠正操作至关重要；为培养这一能力，作者构建了21K条基于真实工具执行、并补充了经评估器认可的修复示范的反思增强轨迹用于监督微调，进一步提出一种智能体强化学习方法，引入以反思为锚点的过程奖励来衡量中间修复带来的相对质量提升，从而为学习在不同难度任务中何时反思、如何反思提供更密集的监督信号。在StoryEval基准上，ReFactor的叙事完成度相较最强基线取得18.9%的相对提升。除整体增益之外，强化学习训练还使策略学会选择性反思：相对于仅经监督微调的策略，简单提示上的反思频率从0.32降至0.13，而困难提示上的反思频率从0.46升至0.61，且两组中由评分器定义的修复成功率均有提升，表明强化学习组件教会智能体根据任务难度自适应地分配反思投入。

---

## 663. SpatialAfford: Unified Spatial Context Parsing for 3D Affordance Grounding

**arXiv ID:** 2612.30950 | [PDF](https://arxiv.org/pdf/2612.30950v1)

**作者:** Zengran Wang `[一作]` (State Key Laboratory of Complex and Critical Software Environment, Beihang University), Di Huang `[通讯]` (State Key Laboratory of Complex and Critical Software Environment, Beihang University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Robotic Intelligence` `Vision Language Model` `Point Cloud` `Text` `Multimodality` `Benchmark`

本文研究三维可供性定位（3D affordance grounding）任务，即依据自然语言指令在三维场景中定位细粒度的可交互区域——该任务的难点在于相似实体之间存在空间歧义，且可供性区域稀疏、不规则、部分可见，从而导致定位不确定。作者指出，现有方法主要利用场景上下文进行目标识别，但其在可供性定位中的作用尚未被充分探索。为此，他们提出了 SpatialAfford，一个统一的以场景为中心的零样本三维可供性定位框架，其中引入两个关键模块：上下文视图筛选模块，将多视角观测组织为三维实体组，并通过语义与空间推理筛选出关系一致的视图；以及层次化可供性定位模块，利用中间三维可供性假设引导有针对性的再观测，并在真实视图与渲染视图之间实现渐进式细化。通过整合这两个模块，SpatialAfford 旨在同时提升目标消歧与细粒度可供性定位的性能。作者在 SceneFun3D 基准上取得了当前最优的性能，验证了该方法的有效性。

---

## 664. UREA: Read Like a Chemist, Commit Like a Compiler

**arXiv ID:** 2612.30952 | [PDF](https://arxiv.org/pdf/2612.30952v1)

**作者:** Minzhou Li `[一作]` (Tsinghua University), Sanzhong Luo `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Recognition` `Drug Discovery` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Vision Language Model` `Image` `Text` `Multimodality` `Biomedical Data` `Benchmark`

化学合成论文往往将反应细节分散于反应式、表格、图注与实验步骤之中，这使得忠实的自动化信息抽取十分困难。作者提出了UREA（UREA反应抽取智能体），这是一个面向全文档多模态阅读的智能体框架：由通用视觉-语言模型在图与文之间交叉参照、按需检视局部区域，并维护一份共享的化合物台账，同时由一个确定性的化学编译器将这些定义解析为结构化记录。该工作流将"一标签一结构"的撰写方式、结构校验、证据指针与计数核对（将最终记录与预先建立的清单进行比对，以检测模型仅对论文中部分反应输出合法语法而造成的静默截断）结合起来，从而在源文解读保持灵活的同时，使记录提交过程明确且可验证。在对基准的参考标注进行审查与修正之后，UREA在全文档反应抽取任务上取得了89.73的结构匹配F1值，达到当前最优水平；该框架可跨模型系列与智能体运行框架迁移，消融实验表明推理投入是造成性能差异最大的因素。当通过任务专用提示词适配到独立的分子识别任务时，同一阅读器在500张开发集图像上基于图像的评测中优于MinerU.Chem。

---

## 665. Conformal Preference Weighting for Label-Noise-Robust Direct Preference Optimization

**arXiv ID:** 2612.30959 | [PDF](https://arxiv.org/pdf/2612.30959v1)

**作者:** Hussein M. Ali `[一作]` (Tishk International University), Mourad Oussalah `[通讯]` (University of Oulu)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Optimization` `Transformer` `Large Language Model` `Text`

本文研究了直接偏好优化（DPO）中的标签噪声问题：被翻转的偏好标签会主动反转成对梯度，从而将策略推向本应被拒绝的回复。作者首先揭示，现有的启发式方法TUR-DPO依赖模型内部的不确定性分数，在确定性推理抽取下会悄然退化为一个无信息量的常数（0.8912，方差为零），并且在9组配对实验中有8组在标签噪声下的表现低于β值匹配的DPO。为克服这一缺陷，他们提出了共形偏好加权（CPW）及其多视图推广形式CPW+，二者将用于偏好非一致性度的分裂共形p值与针对成对结构风险的共形分位数界相结合；CPW+进一步利用Hoeffding–Bentkus界，在面向样本簇的“先学习后检验”族错误率控制下，为融合的多视图分数认证一个选择阈值，从而能够将局部置信度与关系图一致性相融合，有选择地降低不可靠样本对的权重，且无需预知噪声率或真实的损坏标签。在数学推理（GSM8K）以及真实世界人类/AI偏好数据（UltraFeedback、Anthropic-HH）上的评估表明，在标签噪声条件下，CPW+相较于β值匹配的DPO取得了+2.0%至+4.2%的准确率和胜率提升，并且在全部九组匹配的含噪实验中，其准确率相对干净数据水平的保留程度均优于TUR-DPO。这些优势在0.5B至7B参数的不同模型规模下均持续存在，并可迁移至Qwen、Llama和Gemma等不同的开源权重模型家族；此外，该框架还通过一个离线任务验证器提供了损坏检测器，在无需损坏标签的情况下实现了最高0.91的AUROC。

---

## 666. Role-GAD: Role-Aware Graph Anomaly Detection via Dual-Codebook Vector Quantization

**arXiv ID:** 2612.30929 | [PDF](https://arxiv.org/pdf/2612.30929v1)

**作者:** Jianxiang Yu `[一作]` (East China Normal University), Xiang Li `[通讯]` (East China Normal University)

**关键词:** `Machine Learning` `Anomaly Detection` `Representation Learning` `Graph Neural Network` `Graph` `Finance Related`

图异常检测（GAD）是识别金融网络与社交网络中欺诈及异常行为的一项基础任务。作者通过实证观察发现，与节点分类任务中类别往往形成相对连贯的分布不同，图异常源于异质的生成机制并始终保持高度碎片化，而正常数据则呈现出更多重复出现的语义与结构模式。这些观察促使作者提出一种基于原型的表示原则：重复出现的正常模式应通过一组紧凑的语义角色与关系角色加以概括，而异质的异常机制则通过罕见的角色分配和非典型的角色交互保持可区分性。在该原则的基础上，作者提出了 Role-GAD——一个角色感知的框架，它将节点语义与边交互抽象为双重离散角色码本，并在由角色诱导、且融合了全局角色三元组统计信息的角色诱导图上执行角色感知的消息传递。在五个真实世界基准数据集上的大量实验表明，Role-GAD 取得了最优的平均性能，同时收敛速度比精度最强的基线方法快达十倍。

---

## 667. AION: Agentic Intent-Driven Orchestration for AI-Native 6G

**arXiv ID:** 2612.30927 | [PDF](https://arxiv.org/pdf/2612.30927v1)

**作者:** Dani Termaat `[一作]` (University of Amsterdam), Chrysa Papagianni `[通讯]` (University of Amsterdam)

**关键词:** `Artificial Intelligence` `Optimization` `Anomaly Detection` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本工作聚焦于6G服务零接触管理的难题——该难题要求在技术与管理的多个域之间协调服务客户、服务提供者与网络运营方的意图，并指出仅靠意图翻译无法解决由此产生的目标如何落地、协调与实现的问题。作者提出了AION，一个面向AI原生6G的智能体（agentic）意图驱动编排框架，它将异构利益相关方的意图翻译为可度量的目标，并以3GPP意图模型、KPI定义和服务需求为依据。一个由专门化、可插拔智能体构成的管理与编排平面负责协调这些目标的实现，将生成式推理与执行相分离，并依托通过模型上下文协议（MCP）访问的既有平台；同时，智能体之间通过基于事件流的智能体间（A2A）绑定进行通信，该绑定支持动态智能体发现以及持久、可审计的交互。在使用6G-Bench推理基准的评测中，AION采用140亿参数模型即达到84.1%的准确率，与4000亿参数模型的准确率相当。一个AR引导的维护用例进一步展示了AION如何识别标准化QoS特性与利益相关方需求之间的差距，并与利益相关方协商确定可行的目标。

---

## 668. Beyond AI for Software Engineering: When Agent Skills Leave the Codebase

**arXiv ID:** 2612.30917 | [PDF](https://arxiv.org/pdf/2612.30917v1)

**作者:** Matteo Vaccargiu `[一作]` (University of Hohenheim), Daniel Graziotin `[通讯]` (University of Hohenheim)

**关键词:** `Software Engineering` `Classification` `AI Code Assistant` `Data-Centric Learning` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

本研究考察了GitHub上以自然语言撰写的智能体技能文件（一种最初为软件工程任务设计的格式）在多大程度上扩散至软件工程之外的专业领域，并由此引发了对未经审查的程序性指令流向非技术用户的担忧。作者利用领域关键词筛选法从GitSkills数据集中选取了253,002项技能，通过零样本大语言模型提示将其归类至经济合作与发展组织（OECD）的研究与发展领域分类体系（并以人工标注加以验证），进而比较各领域技能被复制的广泛程度与被修订的频率。研究发现，关键词筛选出的技能中有40.8%面向软件工程之外的专业领域，其中社会科学居首，其次为人文学科、医学和自然科学。这些非软件工程类技能在结构上与软件工程类技能相似，但在多数领域中，它们被复制到更多代码仓库中的比例更高，而被修订的频率更低，其中医学类技能在所有领域中修订率最低。作者据此得出结论：GitHub上的技能文件以不记录任何领域审查的格式承载了各专业领域的程序性内容；尽管该格式以及可能用以规范它的实践均源自软件工程，但必要的审查必须由相应专业领域自身来完成。

---

## 669. Can large language models assess how well behaviour change techniques are delivered? Proof-of-concept study of exercise coaching transcripts

**arXiv ID:** 2612.30902 | [PDF](https://arxiv.org/pdf/2612.30902v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data`

这项概念验证研究依据行为改变干预本体论（Behaviour Change Intervention Ontology），探讨了本地部署的大语言模型能否可靠地评估运动指导课程中行为改变技术（BCT）的实施质量及相关沟通风格。研究者分析了STAMINA试验中前列腺癌男性患者与运动专业人员之间的10份课程转录文本，其中5份用于开发、5份留作测试。两个开放权重的大语言模型（DeepSeek-R1-Distill-Llama-8B和Qwen2-7B-Instruct）在受信任研究环境（Trusted Research Environment）中运行，对四项BCT的实施质量及其关联沟通风格进行评分；多个温度参数下的评分通过多数投票方式合并，且给出阳性评分必须附有经自动核验的转录文本逐字引文。在留出的转录文本上，DeepSeek与两名受训人工评分者在BCT实施方面的一致性为74%，Qwen为90%，而两名人工评分者之间的一致性为75%；在沟通风格方面，一致性分别为89%和98%，人工评分者之间为93%。首次尝试生成的引文有96.0%（906条中的870条）与原文完全一致，其余全部实例经重新提示后得到纠正，从而确保每个阳性评分都可追溯至转录文本证据。通过讨论小组咨询的利益相关者表达了审慎的乐观态度，但强调了数据治理的重要性，指出人工智能在处理微妙沟通方面的局限，并强调需要人工监督。作者得出结论：本地部署的大语言模型能够以与受训人工评分者相当的水平对BCT实施和沟通风格进行评分，但在实际部署之前，仍需评估更大、更多样的样本、更多BCT以及其他行为。

---

## 670. One Calibration, Many Requests: Amortized Black-Box Multimodal Jailbreaking via Cross-Model Refusal Coordinates

**arXiv ID:** 2612.30987 | [PDF](https://arxiv.org/pdf/2612.30987v1)

**作者:** Mengqi He `[一作]` (Australian National University), Jing Zhang `[通讯]` (Australian National University)

**关键词:** `Computer Vision and Pattern Recognition` `Adversarial Attack` `Representation Learning` `Optimization` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Text` `Multimodality`

本文研究在更严格的设定下，开源多模态模型能否为越狱封闭目标模型提供一个可复用的低维接口：即仅对封闭目标执行一次校准，随后在未见过的请求中复用同一多模态载体，而无需逐次请求地查询目标模型。所提出的方法 UniCal 首先将来自异构代理模型的拒绝与服从结构对齐到一个共享坐标空间，随后在留一模型（leave-one-model-out）的注册协议下检验所学坐标能否预测拒绝与服从行为。该方法使用一个坐标条件化生成器，将固定的良性种子与低维坐标映射为与请求无关的图文载体；对于新的目标模型，生成器保持冻结，仅通过评估器中介的三方决策标签接口选取一个稀疏坐标偏移量，此后所选载体可被复用而无需逐次更新。在五个坐标池模型上，UniCal 在一次性决策标签适配下取得 89.6% 的平均严格成功率。在完全不进行目标侧校准的情况下，同一代理模型制备的载体可迁移至两种外部未见架构，在 Molmo 上取得 80.1% 的严格成功率，在 Phi-Vision 上取得 77.9%。在封闭目标上，对每个带日期的 API 评测独立校准可获得 81.7% 的平均严格成功率，同时保持 93.5% 的良性效用；与仅使用标签的随机搜索基线相比，192 条查询的校准成本在复用八次请求后即被摊薄。

---

## 671. Automatic Transliteration of Aljamiado (Spanish Ajami) Historical Documents

**arXiv ID:** 2612.30986 | [PDF](https://arxiv.org/pdf/2612.30986v1)

**作者:** Matthias Gille Levenson `[一作]` (ENS de Lyon), Thibault Clérice `[通讯]` (CIHAM-UMR 5648, CNRS)

**关键词:** `Computation and Language` `Data Synthesis` `Data-Centric Learning` `Recurrent Neural Network` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

该论文探讨了将Aljamiado（中世纪晚期与近代早期伊比利亚半岛穆斯林少数族群以阿拉伯字母书写的西班牙语）转写为拉丁字母这一难题，其复杂性源于阿拉伯辅音字母体系（abjad）在表示元音和词边界时固有的歧义性。由于缺乏足够的平行语料，作者通过将近代早期西班牙语文本借助一套专家规则表并结合噪声模型转换为abjad形式，构建了合成训练对，并公开发布了一个包含取自16部手稿的823行人工转写评估集。他们对比了基于规则的系统、经提示工程的大语言模型、经LoRA微调的mT5与ByT5，以及一个从零开始训练、参数量为2580万的字节级循环模型。实验表明，仅使用普通合成数据无法在字符错误率（9.1%）上超越基于规则的系统，但能使字节级模型的词错误率降低约30个百分点；当在合成训练数据中纳入Aljamiado特有的语言特征后，字节级模型的字符错误率降至6.0%–6.5%，而进一步将基于规则系统的输出作为额外输入时，字符错误率降至4.8%，优于字符错误率为5.5%的Claude Opus。

---

## 672. hudini: Recovering da Vinci Xi System State from the Heads-Up Display in Surgical Video

**arXiv ID:** 2612.30969 | [PDF](https://arxiv.org/pdf/2612.30969v1)

**作者:** Claas de Boer `[一作]` (National Center for Tumor Diseases), Stefanie Speidel `[通讯]` (TUD Dresden University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Recognition` `Safty and Privacy` `Robotic Intelligence` `Video` `Biomedical Data` `Benchmark`

达芬奇Xi（Da Vinci Xi）机器人辅助手术视频可能包含平视显示器（heads-up display）叠加层，用以传达机器人系统状态——例如已安装的器械、由术者控制的机械臂、能量脚踏板的激活状态以及器械相对于内窥镜的位置——但由于专有的机器人日志不可获得，这些信息往往会丢失。作者提出了hudini，这是一个开源框架，仅凭存档视频即可恢复该系统状态，其做法是定位并读取界面元素，包括各机械臂的状态指示舱（pods）、弹出窗口、横幅以及分离式指示器。该框架基于两家欧洲大学附属医院的44例私有病例进行开发，并在公开数据集（DSAD、hSDB-instrument和SurgVU）上进行了评估，作者为这些数据集提供了界面标注。在这些数据集上，hudini定位界面元素的边界F1分数至少达到95.3%，读取舱级信号的准确率至少为99%；它以正确的机械臂编号恢复了97.7%–98.5%的屏幕外指示器，检测器械关联指示器的F1分数为85.8%–97.2%，并为其中至少99.2%的指示器赋予了正确的机械臂编号。该框架还能标记可能泄露账户名的弹出窗口以便进行遮蔽处理；作者认为，hudini可以通过为现有手术视频补充系统状态元数据，服务于回顾性分析、数据整理以及隐私保护下的共享。

---

## 673. The Parametricity Axiom

**arXiv ID:** 2612.30913 | [PDF](https://arxiv.org/pdf/2612.30913v1)

**作者:** Jem Lord `[一作]` `[通讯]`, Jem Lord

**关键词:** `Logic in Computer Science`

本文提出了一种参数多态性的新方法，其基础是设定一条单一的、通用的参数性公理，该公理可以在许多依赖类型论和证明助手中被直接假设。该公理断言：对于某个宇宙中的所有小类型 A 以及包含该宇宙本身的某些大类型 L，所有从 L 到 A 的函数都是常函数。这条公理蕴含了集合范畴的特殊性质，从而可以在理论内部通过初等推理推导出参数性结果。这些性质适用于广泛的范畴，并可产生诸如变换的自动自然性、非直谓编码的正确性以及针对病态范畴的高阶凝聚性等推论。该参数性公理拥有丰富的模型，包括拓扑斯、内部层架范畴、(∞,1)-格罗腾迪克拓扑斯、立方体装配体以及装配体的内部层架。

---

## 674. Toward LLM-PROMs: Reconstructing Standardized Vision Health Questionnaire Scores from Open-Ended Human-AI Dialogues

**arXiv ID:** 2612.30914 | [PDF](https://arxiv.org/pdf/2612.30914v1)

**作者:** Tobias Schneider `[一作]` (Fraunhofer IAIS), Rafet Sifa `[通讯]` (Fraunhofer IAIS)

**关键词:** `Computation and Language` `Representation Learning` `Hyperparameter Search` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data` `Benchmark`

患者报告结局测量工具（PROMs）依赖于重复、静态的问卷形式，可能给患者带来负担并限制依从性，这促使研究者考察"LLM-PROMs"这一新模式，即由大语言模型以自由形式的个性化访谈替代固定问卷条目。作者聚焦于NEI VFQ-25视觉相关生活质量问卷，收集了一个新颖的数据集，包含522份聊天机器人访谈及其对应的问卷参考作答，随后在对话的冻结文本嵌入表示上训练回归模型以预测综合得分。他们系统比较了15种嵌入模型、5种任务指令配置、2种回归架构以及不同的训练集规模。表现最佳的嵌入模型在0–100分制上取得0.79的皮尔逊相关系数和5.98的平均绝对误差，产生的预测尺度良好且无偏，并且仅需100个训练样本即可达到接近最优的性能。分项分析表明，嵌入模型的选择是最具影响力的因素，任务指令可显著优化嵌入空间，而简单的均值池化已足以支撑回归模型；这些结果共同首次提供了LLM-PROMs可行性的证据，并为将该方法推广到其他问卷和领域提供了实践指导。

---

## 675. SPA: A Structured Preference Attribution Framework for LLM-Based Explainable Recommendation

**arXiv ID:** 2612.30909 | [PDF](https://arxiv.org/pdf/2612.30909v1)

**作者:** Yuxiang Li `[一作]` (University of Science and Technology of China), Chao Wang `[通讯]` (University of Science and Technology of China)

**关键词:** `Information Retrieval` `Recommendation System` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

大语言模型为同时完成推荐与生成个性化解释提供了颇具前景的基础，但流畅的解释并不必然反映与特定用户—物品交互最相关的偏好证据，因为现有方法往往聚合多条偏好线索，或主要依据语义相关性来挑选线索，而未显式评估各条线索在多大程度上支持相应的推荐结果。为解决这一问题，本文提出了面向大语言模型可解释推荐的SPA（结构化偏好归因）框架。SPA首先生成保留细粒度方面、观点、极性和上下文信息的结构化偏好因子，随后采用轻量的因子条件化打分器与Shapley归因方法，量化各因子对当前预测结果的交互特异性支持程度。所选因子、带符号的归因信号以及由打分器得到的交互表示，通过连续条件化与文本条件化两种方式共同输入大语言模型，从而实现推荐与决策一致的解释生成。在两个基于评论的数据集上的实验表明，SPA同时提升了推荐性能与解释质量，进一步的消融实验与归因分析验证了其各主要组件的有效性，并表明所生成的解释能够更好地捕捉与交互相关的细粒度偏好。

---

## 676. 3-Colorability of Graphs of Diameter 2 in Quasi-Polynomial Time via PAC List Learning

**arXiv ID:** 2612.30951 | [PDF](https://arxiv.org/pdf/2612.30951v1)

**作者:** Julian Albert `[一作]` (Chemnitz), Dominik Scheder `[通讯]` (Chemnitz)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

本文给出了一种确定性的、时间为准多项式的算法，用于对直径为2的图进行3-着色，改进了 Dębski、Piecyk 和 Rzążewski 此前给出的最优运行时间 2^{O(n^{1/3} log^2 n)}。其核心思想是：对任意直径为2的图，其全部正常3-着色构成的集合的 VC 维数至多为 log(n+1)，这意味着在 Charikar 与 Pabbaraju 的框架下，正常3-着色是 PAC 列表可学习的。基于这一可学习性质，作者构造了一个样本压缩方案，并对所有压缩表示进行暴力枚举。每个被重构的假设都会为每个顶点给出一个由两种颜色构成的列表，从而把受限问题归约为 2-SAT，而后者可以高效求解。作者进一步表明，即使正常3-着色的全体集合未知，也能高效地实现该 PAC 列表学习器和重构算法，此时只需要一个定义在样本点上的预着色集合 H，它包含所有正常3-着色的限制，且自身具有较小的 VC 维数。

---

## 677. Language Differences in Large Language Model Responses to Personality Assessment using Situational Judgment Tests: Evidence for partial cross-language consistency of ChatGPT using a Situational Judgement Test (SJT) to measure personality

**arXiv ID:** 2612.30924 | [PDF](https://arxiv.org/pdf/2612.30924v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本研究考察大语言模型在以人类人格评估工具进行提示时，跨不同语言是否表现出一致的行为模式，特别聚焦于将源于人类的内省式测量应用于非人类系统这一方法论难题。研究者使用一份旨在测量人类大五人格特质的情境判断测验（SJT），对GPT-3.5 Turbo进行了100余次重复提示，并比较了德语与英语两种语言条件下的回答。结果显示，虽然模型并未一致地模仿人类在SJT上的得分模式，但重复调用表现出时间上的稳定性（时序信度）。贝叶斯题目层面模型表明，在所纳入的五项大五人格特质中，有三项特质上语言效应对SJT回答的影响证据甚微。描述性的特质排序（O > C > A > E > N）在两种语言条件下均重复出现，而后验对比显示，同一特质在不同语言之间的差异小于所有特质在单一语言内部的平均差异。这些发现提示，在以人类人格特质为语境时，GPT-3.5 Turbo的回答呈现出部分跨语言的行为规律性，同时也凸显出将人类行为描述语应用于语言模型输出时仍存在的方法论挑战。

---

## 678. Machine-Checked Polynomial Formal Verification: Tighter Adder Bounds with AI-Written Lean Proofs

**arXiv ID:** 2612.30879 | [PDF](https://arxiv.org/pdf/2612.30879v1)

**作者:** Luca Müller `[一作]` (German Research Center for Artificial Intelligence), Rolf Drechsler `[通讯]` (University of Bremen)

**关键词:** `Logic in Computer Science` `AI Code Assistant` `Large Language Model` `Agentic AI`

多项式形式化验证（PFV）旨在保证对一整类电路的验证能在多项式时间内完成，例如借助二元决策图（BDD）实现；然而现有的多项式界值都依赖于冗长的纸笔式分情形讨论，且尚无一项已被机器证明对所有输入位宽成立。本工作将先前 PFV 研究中关于加法器的结果在 Lean 4 与 Mathlib 中予以形式化，针对任意前缀网络、对任意位宽，确立了行波进位加法器（RCA）、条件求和加法器（CoSA）与超前进位加法器（CLA）的精确 BDD 规模、功能正确性以及多项式验证开销，并给出了关于 BDD 规模与 If-Then-Else 调用开销的语义模型。这些证明由一个大语言模型智能体在人类指导下撰写，并经 Lean 内核检验。该形式化给出了更紧的上界——对 Kogge-Stone 网络与 Ladner-Fischer 网络由 O(n⁴) 改进为 O(n³)，对 CoSA 则将首项常数缩小约 8.5 倍——并识别并补齐了已发表证明中隐含省略的步骤，例如某个异或操作数的次序（界的次数依赖于它）。在 CUDD 上对位宽最高至 1024 位的实测结果与所有已证明的界值一致，全部 Lean 证明均已公开发布。

---

## 679. HierarchicalRCA: A Multi-Agent Framework for Joint Root-Cause Diagnosis and Fault Propagation Reconstruction

**arXiv ID:** 2612.30905 | [PDF](https://arxiv.org/pdf/2612.30905v1)

**作者:** Jingwei Ye `[一作]` (Nankai University), Zhaojun Gu `[通讯]` (Civil Aviation University of China)

**关键词:** `Software Engineering` `Anomaly Detection` `Explainability and Interpretability` `Large Language Model` `Agentic AI` `Graph` `Time Series` `Text`

单个微服务中的故障可能延迟请求并扰乱多个其他服务的作业，然而仅识别出故障服务本身，仍将判断哪些症状可由其解释、故障如何传播等问题留给运维人员；而仅恢复大部分传播图也可能错误识别底层故障。为解决这一联合诊断问题，作者提出了 HierarchicalRCA——一个分层的智能体框架，它在给定指标、调用链和日志的条件下，既能识别每个故障服务及其故障类型，又能重建有向传播子图。该框架使用种子智能体（Seed Agent）提出候选故障源，L1 智能体并行调查候选节点，同时保留未探索的分支以备后续追查，相互独立的 L2 智能体核查每一候选跳的故障源、故障类型与传播方向的证据，元智能体（Meta Agent）将各条路径与观测到的症状进行比对并指导进一步调查，综合智能体（Synthesis Agent）在保留中间跳点的前提下合并已记录的路径；系统还会重放所引用的查询，以验证相关观测确实可被检索到。作者引入了根节点门控的节点 F1 与边 F1 指标，仅当预测的根服务与故障类型与参考诊断完全一致时，才对图的重叠部分给予计分。在横跨三个微服务系统的 455 起事件上的评估表明，在全部四种测试的语言模型骨干上，HierarchicalRCA 的精确匹配率和根节点门控图指标均优于通用智能体；其中在使用 DeepSeek 4.1 Flash 时，其精确匹配率达 47.91%，根因 F1 达 51.76%，而在 437 起标注了传播边的事件上，其根节点门控边 F1 达 37.73%。

---

## 680. Closing the AI Trust Gap: An End-to-End Framework for Human-Centred Evaluation and Assurance

**arXiv ID:** 2612.30974 | [PDF](https://arxiv.org/pdf/2612.30974v1)

**作者:** Jiaee Cheong `[一作]` (Harvard University), Catherine Feldmen `[通讯]` (Digital Trust Council)

**关键词:** `Computers and Society` `Safty and Privacy` `Explainability and Interpretability` `Review/Survey Paper`

本文聚焦于"人工智能信任鸿沟"问题，即负责任的AI治理实践、可独立验证的社会技术结果证据，以及可信的信任度沟通与认证机制三者之间的脱节。作者指出，当前用于风险管理、模型评估和组织治理的负责任AI实践，并不必然能够确认已部署的AI系统是否实现了其预期效益，或是否为受影响人群产生了值得信赖的结果。通过对十种现有AI治理与保障工具的定性比较，作者识别出在以人为中心的结果评估、生命周期评估和独立验证方面持续存在的缺口。为弥补这些缺口，他们提出了HCEA（以人为中心的评估与保障）框架，这是一个端到端的框架，包含六个迭代阶段——情境化、参与、操作化、评估、保障和监测——以及五个互补的评估维度，涵盖技术属性、人类能动性、制度情境、人类结果和纵向绩效。该框架引入了基于主张的证据模型、构念到证据的可追溯性、证据成熟度等级以及结构化的保障文档，以支持透明、情境敏感且可独立验证的信任度主张。作者将HCEA定位为第三方AI认证的方法论基础，它能够就信任度主张相对于特定要求的可信沟通与比较提供支持，并随着部署情境的演变而进行持续再评估。

---

## 681. Musical Concepts in the Latent Space of Symbolic Music LLMs

**arXiv ID:** 2612.30933 | [PDF](https://arxiv.org/pdf/2612.30933v1)

**作者:** Federico Simonetta `[一作]` (Gran Sasso Science Institute), Esteban \maketitle `[通讯]`

**关键词:** `Sound` `Representation Learning` `Explainability and Interpretability` `Hyperparameter Search` `Transformer` `Large Language Model` `Sequential`

预训练符号音乐模型所产生的嵌入空间，其几何结构可能编码了具有音乐意义的维度，本研究通过一种基于锚点的投影方法对这一假设进行了检验：该方法利用少量带标注的样本构建一条一维轴，并依据样本在该轴上的位置预测目标值。作者在四个连续维度上评估了这一方法——创作年代、情绪效价（valence）、唤醒度（arousal）和音高——并比较了使用 musif（整合 jSymbolic 与 music21 特征）提取的手工符号描述子与来自预训练 ARIA 和 CLaMP3 模型的全局 MIDI 嵌入；模型选择通过网格搜索完成，搜索范围涵盖锚点选择规则、锚点数量、表示空间变换以及投影变体，并以斯皮尔曼相关系数进行验证。在 ASAP 年代预测任务上，嵌入的斯皮尔曼相关系数达到 0.93，而手工描述子仅为 0.72；在 VG-MIDI 上，嵌入将效价预测提升至 0.76（手工描述子为 0.50），唤醒度预测提升至 0.76（手工描述子为 0.60）；在一个时长与力度变化的受控合成音高集上，音高排序几乎被完美恢复，相关系数达 0.96。作者报告称，嵌入空间中已经存在仅需 2 至 28 个样本、通过简单的线性读出即可暴露出的方向，并且 ARIA 与 CLaMP3 C2 嵌入在预测唤醒度、效价和创作年份方面均优于 musif 的传统特征，同时通常还更偏好更简单的流程与更小的锚点集合。

---

## 682. Obviously Strategyproof Binary Allocation: the Power of Two Directions

**arXiv ID:** 2612.30975 | [PDF](https://arxiv.org/pdf/2612.30975v1)

**作者:** Hanrui Zhang `[一作]` `[通讯]` (Chinese University of Hong Kong), Hanrui Zhang (Chinese University of Hong Kong)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了二元分配机制中明显策略防篡改（obviously strategyproof, OSP）机制的能力与局限：其中 n 个代理各自持有对其被服务价值的私有非负估值，且一个公开的向下闭集系统决定了哪些代理集合可以被可行地服务，并允许带符号的支付（正数表示代理向机制付款，负数表示机制向代理付款）。作者给出了一个无先验分布的 OSP 机制，其福利可近似到最优（first-best）福利的 O(log log n / log log log n) 倍之内。他们在贝叶斯设定下给出了相匹配的下界：即使代理的估值独立同分布且该分布为机制所知，仍存在一个困难实例族，使得最优 OSP 机制相对于最优福利的期望损失为 Ω(log log n / log log log n)。这些结果表明，允许带符号支付的 OSP 机制在二元分配中严格强于递增式时钟拍卖——后者已知的紧近似比为 Θ(log n / log log n) [Afshinmehr et al., 2026]。这种额外能力源自该机制的递减方向：机制向代理提供递减的补偿以换取其不被服务，而当所给补偿降至代理的估值以下（或等于其估值）时，代理便从接受补偿转为要求获得服务。

---

## 683. Lagrangian Neural Fields: Mesh-Agnostic Riemannian Learning of Infinite-Dimensional Lagrangian Dynamics

**arXiv ID:** 2612.30953 | [PDF](https://arxiv.org/pdf/2612.30953v1)

**作者:** Riccardo Morandi `[一作]` (KTH Royal Institute of Technology), Noémie Jaquier `[通讯]` (KTH Royal Institute of Technology)

**关键词:** `Machine Learning` `Representation Learning` `Optimization` `Neural Radiance Field` `Ordinary Differential Equation` `Time Series` `Sequential` `Physics Related`

对可变形物体和非线性波等连续介质系统动力学进行建模具有很大挑战，原因在于其无穷维特性：现有方法要么忽略动力学的变分结构，从而产生物理上不一致的预测，要么依赖固定的空间离散化，从而限制了对未见分辨率和采样位置的泛化能力。为克服这些局限，作者在无穷维构形流形上直接构建了一个保持结构的模型降阶微分几何框架，其中降阶动力学通过将哈密顿原理限制在一个嵌入的有限维子流形上而导出。在该框架基础上，作者提出了拉格朗日神经场（Lagrangian neural fields）——一种神经架构，能够从任意空间位置处的观测数据中学习嵌入，将其表示为条件隐式神经表示。所得的降阶模型与空间和时间离散化无关，保留了全阶系统的变分结构和能量平衡，并且无论控制方程已知、仅已知到物理参数待定、还是完全未知，均适用。在嵌入标量场的双摆、正弦-高登方程以及真实可变形物体上的实验表明，该模型在已见和未见空间离散化下均能实现准确的长期预测。

---

## 684. EMDiT: A Multimodal Diffusion Transformer for Unified EEG Decoding

**arXiv ID:** 2612.30935 | [PDF](https://arxiv.org/pdf/2612.30935v1)

**作者:** Weihao Li `[一作]` (University of Science and Technology of China), Xinting Hu `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Transformer` `Diffusion model` `Contrastive Learning` `Image` `Text` `Multimodality` `Biomedical Data`

本文研究了基于脑电信号的脑机接口中刺激诱发的脑电反应、感知到的视觉内容与自然语言之间关系的建模难题，指出现有框架通常将脑电解码图像重建与脑电解码文本描述视为两个独立任务并分别使用各自的任务专用模型，从而未能充分利用图像与文本之间的共享语义。作者提出了EMDiT——一个统一的条件生成框架：首先通过对比学习获得图文对齐的脑电表征，随后借助多流MM-DiT架构将对齐后的脑电、图像和文本特征作为独立的token流投影到一个联合的图文空间中。在该共享空间内，跨模态注意力与掩码条件生成机制使文本监督能够提升图像重建的语义保真度，同时视觉特征可为脑电解码文本描述补充细粒度细节。在THINGS-EEG数据集上的实验表明，单个EMDiT模型在两项任务上均取得了当前最优性能，超越了专门的单任务模型；受控消融实验进一步证实，在联合空间中耦合视觉与文本特征能够相互促进两项任务的表现，优于单模态解码，且无需额外的数据采集。

---

## 685. Likelihood Learning via Measurement Plug-and-Play for Inverse Problems

**arXiv ID:** 2612.30943 | [PDF](https://arxiv.org/pdf/2612.30943v1)

**作者:** Thai Duong Nguyen `[一作]` (Institute of Mathematics, Technical University Berlin), Gabriele Steidl `[通讯]` (Institute of Mathematics, Technical University Berlin)

**关键词:** `Machine Learning` `Restoration` `Optimization` `Image` `Computed Tomography`

本工作研究了在缺乏高质量训练数据用于学习正则化的情况下求解逆问题的难题，提出利用已有的观测数据来训练一个观测去噪器。其核心机制是将该观测去噪器嵌入交替方向乘子法框架，以一种类似于即插即用（Plug-and-Play）方法的方式替换标准的数据保真更新步骤。通过将观测去噪器参数化为一个学习得到的标量势函数的梯度步，该方法产生了一个隐式的、自适应噪声的数据保真项，从而无需针对每一种噪声分布手动选择优化方案。所得到的重建算法具有理论收敛性分析作为支撑，涵盖线性和非线性正演算子两种情形。实验结果表明，在与简单的全变差先验相结合时，该方法在大多数测试设置下，无论是就峰值信噪比（PSNR）还是结构相似性（SSIM）而言，其重建性能均优于采用固定数据保真项的方法，所测试的问题涵盖了一系列线性与非线性逆问题，包括去模糊、计算机断层成像以及编码衍射成像。

---

## 686. Which Function First? Evaluating Code LLMs for Pre-Confirmation Security Review Prioritisation

**arXiv ID:** 2612.30962 | [PDF](https://arxiv.org/pdf/2612.30962v1)

**作者:** Radowanul Haque `[一作]` (Ulster University), Naveed Khan `[通讯]` (Ulster University)

**关键词:** `Software Engineering` `Safty and Privacy` `AI Code Assistant` `Anomaly Detection` `Transformer` `Large Language Model` `Text` `Benchmark`

本研究聚焦于安全审查实践中的一个现实问题——应优先审查哪个未经确认的函数，并指出审查的紧迫性不仅取决于漏洞识别，还取决于攻击者的可达性、访问限制以及潜在后果。作者考察了独立的代码大语言模型判断能否基于漏洞确认之前可获得的代码与运行上下文生成具有紧迫性敏感度的审查队列，为此构建了120组经技术验证的"含漏洞—已修补"代码对，并赋予初步的AI辅助紧迫性等级，随后在仅代码（Code-only）与代码加上下文（Code+Context）两种条件下评估四种代码大语言模型，并以随机排序和Flawfinder作为基线。结果显示，Claude在10%预算下将全部24个初始仅代码审查位置都命中了含漏洞变体，表明其检测能力较强；然而在针对120个已知含漏洞函数的另一项回溯性排序中，其并列平均紧迫性NDCG@10%为0.320，低于随机期望值0.388。紧迫性置换检验在多重比较校正后未发现统计显著的紧迫性对齐，上下文效应则依赖具体模型且统计上不确定，而并列评分进一步影响了早期排序。这些初步发现促使作者提出开发排序原生（ranking-native）的大语言模型方法，并对审查紧迫性判断进行独立验证。

---

## 687. CoTWatch: Activation Oracles as Chain-of-Thought Monitors

**arXiv ID:** 2612.30946 | [PDF](https://arxiv.org/pdf/2612.30946v1)

**作者:** Danial Namazifard `[一作]` (University of Southern Denmark), Lukas Galke Poech `[通讯]` (University of Southern Denmark)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Anomaly Detection` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

本文研究了激活预言机（activation oracles，即经过训练以回答关于模型内部激活状态的自然语言问题的模型）是否适合作为思维链（CoT）监控器，用于标记潜在危险的推理轨迹。作者考察了激活预言机在思维链相关任务上的有效性、它们能否提取出比推理轨迹中所显现更多信息，以及经过训练的监控器对分布偏移的鲁棒性。为支持这些实验，他们提出了 CoTWatch——一个包含七类推理中途监控任务的基准，其标签由被监控模型自身的行为给出，并配有涵盖中文、德语、波斯语和斯瓦希里语的多语言划分。研究结果显示，现有的激活预言机所编码的信息多于其给出的答案所能呈现的内容，作者将这一现象称为"读出差距"（readout gap）。为解决这一问题，他们训练了 MonitorAO 作为一个多任务思维链监控器，它在 CoTWatch 上成为最强且校准最好的激活预言机，性能与任务专属线性探针的平均水平相当，并优于在相同位置仅读取已显现推理轨迹的轨迹转录监控器（TTM），但不如读取完整轨迹的 TTM。在现有的激活预言机测试平台上，MonitorAO 的得分与以往的激活预言机相当或更优。这些发现表明激活预言机非常适合用于思维链监控，作者认为随着前沿模型越来越多地在潜在空间中进行推理，这一能力尤为重要。

---

## 688. Universally Optimal CONGEST Broadcast

**arXiv ID:** 2612.30928 | [PDF](https://arxiv.org/pdf/2612.30928v1)

**作者:** Grigorii Emdin `[一作]` (Ecole Polytechnique Federale de Lausanne), Anton Paramonov `[通讯]` (ETH Zurich)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Graph`

本文研究了 CONGEST 模型中多数据包广播的问题：一个源节点持有 k 个数据包，而一个含 n 个节点的网络中的每个节点都必须接收到全部这些数据包，并解决了 Ghaffari（ICALP 2015）提出的一个公开问题，即是否存在一个分布式算法能够在任意图上最优地求解该问题。作者给出了一个随机化的 CONGEST 算法，该算法在任意图 G 上以高概率在 O(OPT · log³ n) 轮内完成广播，其中 OPT 表示在图 G 上完成广播所需的最少轮数。其主要技术贡献在于设计了一个分布式子程序，通过以分布式方式求解一个凸优化问题（使用带 Sherman 正则子的镜像邻近法（mirror-prox）），以低拥塞度打包大量短路径。

---

## 689. Propagation-Aware Roll-in Training for Long-Horizon World Model Prediction

**arXiv ID:** 2612.30937 | [PDF](https://arxiv.org/pdf/2612.30937v1)

**作者:** Yunxuan Fang `[一作]` (Beihang University), Yangyang Zuo `[通讯]` (Beihang University)

**关键词:** `Machine Learning` `Optimization` `Representation Learning` `World Model` `Sequential` `Time Series`

世界模型通过预测动作的未来后果来支持规划与决策，但其在长时间跨度上的可靠性取决于误差在递归预测过程中如何演化。作者通过将新引入的预测误差与已有误差的传播区分开来，并将物理扰动与模型自身产生的偏差区分开来，从而展开研究，这一分析促使他们提出了面向误差传播的roll-in训练方法（PAT）。PAT利用冻结参考模型的离线预测来增强多步动力学训练，并将这些预测与其原始轨迹在时间上对齐的延续部分配对，从而在保持学生模型架构和推理开销不变的前提下改变训练输入分布。在八组配对的HalfCheetah实验中，PAT在七个随机种子下降低了长时域平均传播均方误差，相对降低的中位数为10.12%（95%自助法置信区间：1.04%–19.96%）；而50步归一化均方根误差平均下降25.73%，其配对置信区间跨越零点，表明该项改进在统计上尚不能得出确定性结论。状态替换实验将所考察的发散案例中的改进归因于发散前所经历的状态，这表明在由预测诱导的偏差上进行训练，可以通过改变rollout分布来提升长时间跨度的可靠性。

---

## 690. An Improved Algorithm for the Submodular Welfare Problem with Demand Queries

**arXiv ID:** 2612.30915 | [PDF](https://arxiv.org/pdf/2612.30915v1)

**作者:** Fenghua Wu `[一作]` (Beijing Institute of Technology), Zhengyang Liu `[通讯]` (Beijing Institute of Technology)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文针对需求查询（demand query）模型下的子模福利最大化问题，提出了一种随机多项式时间算法，用于在代理方具有任意归一化单调子模估值时最大化社会福利。其核心机制将逐项赢家选择与两种互补过程相结合，二者均利用第二次独立抽样：一种过程通过抬高报价来增益福利，另一种过程则交换所抽样捆绑包中的互补部分，并通过加权二者的福利界，使抬价带来的收益能够抵消交换中重复计数所可能造成的损失。该算法的期望福利保证不低于配置线性规划最优值的0.64443倍，改进了Feige与Vondrák此前建立的约0.63219的一般性保证。

---

## 691. Simple Baselines for Action Recognition Under Visual Detail Loss: Training, Capacity, and Fusion

**arXiv ID:** 2612.30940 | [PDF](https://arxiv.org/pdf/2612.30940v1)

**作者:** Md Ashik Khan `[一作]` (Indian Institute of Technology Kharagpur), Abu Saleh Musa Miah `[通讯]` (University of Rajshahi)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Representation Learning` `Benchmark` `Convolutional Neural Network` `Transformer` `Vision Language Model` `Video` `Image`

本研究在训练分布保持固定的条件下，考察哪些架构选择有助于提升动作识别在视觉细节丢失情况下的鲁棒性，从而排除了以往所提出的鲁棒架构通常同时在训练数据上也存在差异这一混淆因素。作者使用冻结的 ResNet-50、CLIP、时序移位模块（TSM）和 VideoMAE 特征，在 UCF101、HMDB51 和 Tiny-VIRAT-v2 上跨九种画质条件进行评估，发现没有任何一种表征在所有情形下都占优——尽管 CLIP 在清晰视频上的得分低于 VideoMAE，但在严重像素化条件下却反超了 VideoMAE，表明清晰视频下的准确率无法预测退化条件下的准确率。在采用七种分类头的统一混合画质协议下，所观察到的最大增益来自混合画质监督：VideoMAE 在 UCF101 Pixel32 条件下达到 44.94%，而原始训练适配器的准确率仅为 8.04%，参数量匹配的分类头则达到 51.36%。将 CLIP 与 VideoMAE 特征拼接后输入两层 MLP 可获得 64.63%，而参数量匹配的质量条件化变换器 Q-DRIFT 达到 61.12%；然而，对 Q-DRIFT 消融质量标记或一致性损失并未带来一致的下降，且在 Tiny-VIRAT-v2 上融合优势完全消失，同一 MLP 的宏平均 F1 为 44.74%，而参数量匹配的 VideoMAE 分类头为 44.47%。这些结果共同表明，视觉退化条件下的架构增益必须在相同协议下与参数量匹配的基线进行对比才能确立，因为专用架构所显现的表观收益可能无法跨数据集泛化，或可能源于训练条件而非架构本身。

---

## 692. GLOO: Hyperparameter-Free Regularization via Geometric Leave-One-Out and Layer-Wise Renormalization Group

**arXiv ID:** 2612.30934 | [PDF](https://arxiv.org/pdf/2612.30934v1)

**作者:** Petr Taborsky `[一作]` (Technical University of Denmark), Morten Mørup `[通讯]` (Technical University of Denmark)

**关键词:** `Machine Learning` `Classification` `Optimization` `Computational Efficiency` `Hyperparameter Search` `Convolutional Neural Network` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Image` `Text` `Benchmark`

在监督学习中调节正则化超参数计算代价高昂，这促使了几何留一法（Geometric Leave-One-Out, GLOO）的提出：它是一种闭式、无量纲的噪声-信号投影比，源自留一预测的信息几何，从而无需验证集划分、概率化权重先验或对正则化强度做任何额外优化，使训练能够使用全部数据而无需指定正则化超参数。对于深度网络，作者将 GLOO 扩展为重整化群 GLOO（RG-GLOO），它利用输入到输出的粗粒化来刻画层间的组合依赖性，并在每个优化器步施加自适应的逐层权重衰减；其理论还与 AdamW 的成功相联系，表明二阶矩重标定能够跨层对齐正则化尺度，从而解释了为何即便对于深度架构，单一的全局正则化项也足以奏效。作者将 GLOO 用于以闭式形式确定 AdamW 的权重衰减系数，并在训练过程中自适应更新，在 30 个公开回归与分类基准、视觉网络以及十亿参数规模的 Llama 微调上进行了评估。在 CIFAR-10 上使用 ResNet-18 时，GLOO 在测得的计算量-损失帕累托前沿上处于领先地位，以低 9.5 倍的计算量取得了低于经验证集选点的 19 点网格搜索的平均测试损失。即使与测试集神谕式的全局权重衰减网格搜索相比，逐层 RG-GLOO 在两种 Vision Transformer 架构上均取得更低的测试损失和更高的准确率；并且在不使用 dropout 的情况下，它使 Llama 的损失和困惑度低于采用 dropout 正则化的基线。

---

## 693. Beyond the HUD: A Multimodal Pilot Study of Player Immersion in Video Games

**arXiv ID:** 2612.30904 | [PDF](https://arxiv.org/pdf/2612.30904v1)

**作者:** Marco Cremaschi `[一作]` (University of Milano-Bicocca), Aurora Saibene `[通讯]` (University of Milano-Bicocca)

**关键词:** `Human-Computer Interaction` `Multimodality`

这项初步研究考察了电子游戏《堡垒之夜》中标准平视显示器（HUD）的有无对玩家沉浸感的影响，沉浸感是影响游戏体验感知的重要因素，受游戏内容、用户界面设计和玩家熟练度的共同影响。作者设计了一套实验方案，将自评问卷与客观的行为及生理数据采集相结合，以测量沉浸感水平，并指出经验更丰富的玩家所需屏幕信息更少即可感知到沉浸感。本文总结了实验设计中的经验教训，讨论了观察到的结果以及游戏任务和所用设备引发的问题，并概述了解决数据采集过程中所遇挑战的方案。

---

## 694. SonoArena: Formulating and Benchmarking Agentic Decision-Making in Ultrasound Examination

**arXiv ID:** 2612.30897 | [PDF](https://arxiv.org/pdf/2612.30897v1)

**作者:** Anjie Le `[一作]` (University of Oxford), J. Alison Noble `[通讯]` (University of Oxford)

**关键词:** `Artificial Intelligence` `Classification` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Reinforcement Learning` `Image` `Sequential` `Biomedical Data` `Ultrasound` `Benchmark`

超声检查本质上是一个序贯决策过程：超声医师不断解读累积的证据、决定下一步扫查部位，并在收集到充分证据后终止检查，然而以往的超声人工智能研究在很大程度上忽视了这一决策闭环。本文将超声检查形式化为部分可观测马尔可夫决策过程（POMDP），其中诊断证据仅在执行相应的采集动作时才会显现，并提出了SonoArena——一个交互式基准环境，超声智能体在其中序贯地获取诊断证据并决定如何作出报告。作者从理论上刻画了不同类型策略的工作机制区间，实证结果支持了这些理论刻画。他们对24种基于大语言模型（LLM）的策略配置进行了基准测试，涵盖通用型策略与任务训练型策略，发现最强的任务训练型策略在整体上优于所评估的基线，但仍低于参考标准，表明通过更具针对性的训练方法仍有提升空间。上述结果既说明了评估和训练超声智能体的必要性与可行性，也表明不仅要考察其对已获取观察结果的解读能力，还要考察其能否就采集何种证据以支撑结论作出正确决策。

---

## 695. Remembering What Still Holds: Deploying Versioned Memory for Advertiser Support

**arXiv ID:** 2612.30884 | [PDF](https://arxiv.org/pdf/2612.30884v1)

**作者:** Ming Xu `[一作]` (Tencent), Wei Xu `[通讯]` (Tencent)

**关键词:** `Computation and Language` `Retrieval` `Recommendation System` `Retrieval-Augmented Generation` `Text`

本文探讨了处理广告主支持咨询中引用已失效账户标识符这一难题：支持人员需要在检索历史广告投放信息的同时，避免错误地推荐已被取代的账户。作者部署了一套带版本控制的长期记忆系统，该系统在写入时即区分新增与替换两类操作，使被取代的记录仍可被检索，并与其后继记录相互关联，从而在查询涉及旧标识符时能够同时返回当前账户及带日期标注的对话片段。在为期两周的A/B测试中，每位实验组各抽取200个回访账户，由服务专家审阅回复，结果显示：将过时信息误当作当前信息的回复占比由11.4%降至2.3%，被评为满意的回复占比则由64.2%升至72.8%。系统在后台处理更新，记忆读取耗时中位数为38毫秒，第95百分位为92毫秒，表明在生产级支持场景中，版本化记忆能够在不引入延迟顾虑的前提下同时提升事实准确性与用户满意度。

---

## 696. On the Geometry of Dimensionality Reduction

**arXiv ID:** 2612.30916 | [PDF](https://arxiv.org/pdf/2612.30916v1)

**作者:** Zenon Gniazdowski `[一作]` `[通讯]` (Warsaw School of Computer Science), Zenon Gniazdowski (Warsaw School of Computer Science)

**关键词:** `Machine Learning` `Compression` `Representation Learning`

本文讨论了两种线性降维方法：奇异值分解（SVD），适用于完整的原始随机变量（属性）；主成分分析（PCA），适用于这些属性的随机分量。论文首先给出了PCA算法以及选择适当主成分数量的准则，随后引入了向量能量的概念，作为讨论SVD算法及解释SVD基本方程中出现的各矩阵的基础。文中提出并讨论了SVD降维的可能准则。针对这两种方法，均给出了降维示例，并指出了两种方法之间的共同要素及关键差异。

---

## 697. A four-branch contrastive learning framework for metabolite identification from tandem mass spectra

**arXiv ID:** 2612.30890 | [PDF](https://arxiv.org/pdf/2612.30890v1)

**作者:** Manuel Ruiz-Botella `[一作]` (Universitat Rovira i Virgili), Roger Guimerà `[通讯]` (Universitat Rovira i Virgili)

**关键词:** `Machine Learning` `Retrieval` `Representation Learning` `Drug Discovery` `Contrastive Learning` `Biomedical Data` `Multimodality` `Benchmark`

从串联质谱（MS/MS）数据中为代谢物指认化学结构是一项极具挑战性的任务，其难点在于需要在共享同一分子式的数百个同分异构体候选物中加以区分，加之碎裂谱图仅提供 underlying 分子的部分信息。为解决这一问题，作者提出了 QuadCoMS，一个四分支对比学习框架，该框架在共享的512维嵌入空间中对齐分子表示与谱图表示，并利用四种互补表示以及一种推理阶段的非对称融合机制。在标准化的 MassSpecGym 分子式约束基准测试中，QuadCoMS 优于以往的检索方法，在留出测试集上取得了 Recall@1 为25.9%、Recall@5 为53.8%、Recall@20 为78.4%的结果。作者进一步证明，采用数据驱动的峰词表而非依赖前体分子的子分子式来编码谱图，可以免除对先验化学分子式标注的依赖；并且对潜在空间的系统性分析揭示，跨模态的模态间隙是一种结构化的几何位移，在确定性的 Procrustes 对齐下即可消除。该模型被证明能够在多达256个分子式匹配的候选物中可靠地恢复出正确的同分异构体，作者还概述了其连续谱图嵌入如何作为直接的条件信号，用于超越固定数据库检索的从头生成式分子图模型。

---

## 698. AIEHalide: Compiling Halide to Spatial NPU Dataflow with Constrained Autoscheduling

**arXiv ID:** 2612.30896 | [PDF](https://arxiv.org/pdf/2612.30896v1)

**作者:** Abnikant Singh `[一作]` (International Institute of Information Technology Hyderabad), Suresh Purini `[通讯]` (International Institute of Information Technology Hyderabad)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency`

AMD XDNA 神经处理单元集成于 Ryzen AI 等通用处理器中，通过由多个瓦片（tile）构成的空间阵列，为机器学习与图像处理流水线提供高能效比；每个瓦片包含一个 VLIW 处理器，其配备 SIMD 执行单元和 64 KB 便笺存储器（scratchpad），并通过可编程网络实现显式数据流。要在该架构上获得高吞吐量，必须精心手工编程，包括计算在瓦片间的分布、数据在三级便笺存储层次中的移动，以及在便笺容量硬性约束下的瓦片内 SIMD 流水线利用。尽管 IRON 提供了贴近硬件的 Python 编程模型，可完全控制数据流拓扑、DMA 描述符和瓦片放置，但并不存在与之互补的高层编程路径，能够自动将程序映射到该架构上、自动完成瓦片放置与数据连接，并跨硬件代际移植。作者提出了 AIEHalide，据称这是首个将 Halide 程序映射到空间数据流 NPU 的编译器：流水线阶段被映射为计算瓦片，生产者—消费者边被映射为流式通道。调度指令用于控制瓦片大小、核心映射和数据布局，而算法与调度的分离则实现了跨代际可移植性；编译器可推导出 DMA 描述符、缓冲区深度和主机端序列，并通过 mlir-aie 工具链生成 MLIR，同时自动调度器在便笺存储与通道容量的"编译即成败"约束下搜索瓦片几何形状、缓冲区深度和数据布局。在两代 NPU 上，同一份 Halide 源码在 XDNA 上实现了 5.42 TOPS 的 int8 GEMM 吞吐量（达到峰值的 53%），在 XDNA 2 上实现了 25.46 TOPS（达到峰值的 62%），并将用户代码量减少了 2.8 倍。除 GEMM 之外，43 个算子（包括多阶段模板计算和归一化流水线）在两代硬件上均无需修改源码即可编译并通过验证。

---

## 699. NOMA-Assisted Adaptive Semantic Communication for Multimodal UAV Edge Computing in Low-Altitude 3D Urban Networks

**arXiv ID:** 2612.30881 | [PDF](https://arxiv.org/pdf/2612.30881v1)

**作者:** Anamika Mangore `[一作]` (Indian Institute of Technology Indore), Ayan Mondal `[通讯]` (Indian Institute of Technology Indore)

**关键词:** `Networking and Internet Architecture` `Optimization` `Compression` `Computational Efficiency` `Reinforcement Learning` `Multimodality`

现有的无人机赋能语义通信系统通常为每个卸载设备在每个时隙固定语义符号数量，这造成了频谱资源的浪费并丧失了潜在的压缩增益。为解决该问题，本文提出了一种非正交多址（NOMA）辅助的自适应语义通信框架，用于低空三维城市环境下的多模态无人机移动边缘计算。该框架通过自适应NOMA交替优化与软惩罚近端策略优化（ANA-P3O）算法，联合优化NOMA功率分配、自适应语义符号数量、无人机三维轨迹、任务卸载指示变量以及计算资源；该算法将基于精确惩罚的离散优化器与基于软惩罚的近端策略优化方法相结合。仿真结果表明，与PA-P3O基线相比，ANA-P3O取得了25.86的奖励增益和2.1%的任务时延降低。值得注意的是，智能体自主发现语义符号数量应随无人机接近设备而增加、随其远离而减少，从而将压缩与轨迹直接关联起来——这是固定编解码系统从根本上无法具备的能力。

---

## 700. SpaceNeXt: Spatial Understanding Is All About Language-Geometry Consistency

**arXiv ID:** 2612.30876 | [PDF](https://arxiv.org/pdf/2612.30876v1)

**作者:** Yunheng Li `[一作]` (Nankai University), Ming-Ming Cheng `[通讯]` (Nankai University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Representation Learning` `Transformer` `Vision Language Model` `Agentic AI` `Video` `Multimodality` `Benchmark`

现有依赖视觉-语言模型从视频中生成空间答案、或借助几何工具的空间理解方法，往往对同一场景的语义等价问题给出相互矛盾的答案，暴露出预测结果与所引用物体几何结构之间的不一致。为突破这一瓶颈，本文提出SpaceNeXt框架，通过识别每个被引用的实例并将其观测提升到统一的三维空间中，显式地强制实现语言与几何的一致性，从而将多样化的空间任务统一围绕"实例识别以进行几何计算"展开，而非依赖任务特定的答案映射或工具调用策略。在使用冻结的27B视觉-语言模型的情况下，SpaceNeXt在ReVSI-1K上取得85.9的平均得分，优于GPT-6-Astra以及所评测的各类空间智能体。仅在1.7万个样本上训练后，较小的SpaceNeXt-4B变体在完整ReVSI上达到76.5、在VSTI-Bench上达到86.5，在这两个基准上均超越最强的开源基线，同时在OST-Bench、OVO-S-Bench和OSI-Bench上也优于所评测的基线方法。

---

## 701. Computing Near-Optimal Auctions with Linear-Size Menus

**arXiv ID:** 2612.30903 | [PDF](https://arxiv.org/pdf/2612.30903v1)

**作者:** Tingyi Lin `[一作]` (Tropic Research Institute), Hongrui Xie `[通讯]` (University of Southern California)

**关键词:** `Computer Science and Game Theory` `Optimization` `Computational Efficiency`

本文研究了卖方需要向一个具有可加性估值（additive valuation）的单一买方提供多少个选项，才能实现近似最优的收入，以及此类菜单的计算效率如何。研究场景涉及 $m$ 个商品，买方的估值在各商品间相互独立，且可服从具有无界支撑的不同分布；买方对一组商品的价值为各商品价值之和，而菜单中的每个选项为每个商品指定一个价格和一个交付概率。作者证明，对于任意固定的相对损失 $\varepsilon$，线性数量的选项即已足够；并且给定一个有限的有理数值与概率列表，对于任意固定损失，可在多项式时间内求出该菜单，且多项式的次数与损失无关。具体而言，在固定相对损失 $0 < \varepsilon < 1$ 时，最坏情形下的最小菜单规模被证明为 $(1 - \varepsilon + o(1))m$，此处假设最优收入为正的有限值。该结果改进了 Babaioff、Gonczarowski 和 Nisan [BGN17] 给出的指数级上界，并回答了他们的公开问题 1.6 的两个部分。

---

## 702. LLM-based Multi-Agent Coordination for Supply Chain Disruption Recovery under Partial Information

**arXiv ID:** 2612.30988 | [PDF](https://arxiv.org/pdf/2612.30988v1)

**作者:** Ge Zheng `[一作]` (University of Cambridge), Alexandra Brintrup `[通讯]` (University of Cambridge)

**关键词:** `Multiagent Systems` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text`

供应链中断恢复需要在部分信息条件下实现各企业之间的及时协调，本研究考察了基于大语言模型（LLM）的多智能体协调能否在包含买方、供应商和承运商的模拟生产情境中支持此类恢复。作者在192个中断案例中，将三种基于LLM的多智能体配置——基线智能体、配备决策辅助的智能体、以及配备决策辅助加约束护栏的智能体——与基于规则的基准方法进行了对比评估。结果显示，基线LLM智能体的运营成本高于基于规则的基准方法。引入决策辅助减少了成本低效的恢复决策，但同时也增加了错失恢复机会的情形，表明这是一种权衡取舍而非一致性的改进。约束护栏相较于仅配备决策辅助的配置降低了成本，但即便存在这些约束，识别成本最低的恢复方案仍然具有挑战性。上述发现共同凸显了信息获取与行动约束对于实现有效的基于LLM的供应链中断恢复协调具有重要意义。

---

## 703. Onboard 3D Spatial Reasoning for Safe and Interactive Language-Guided UAV Planning

**arXiv ID:** 2612.30970 | [PDF](https://arxiv.org/pdf/2612.30970v1)

**作者:** Rongqian Chen `[一作]` (George Washington University), Tian Lan `[通讯]` (George Washington University)

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Explainability and Interpretability` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Chain-of-Thought` `Vision Language Model` `Vision-Language-Action Model` `Text` `Multimodality` `Point Cloud`

本文提出了SARA-3D，这是一个单一语言模型，使室内无人机能够通过理解三维环境来遵循自然语言指令、自主规划飞行路径，并在指令含糊时请求用户澄清。该系统的三维编码器可捕捉占据空间与自由空间、物体形状、外观、范围，以及接近、降落和观察位置等可供性信息。当接收到指令时，模型会先推理再行动，生成一段简短的思维链，指明目标物体以及每个飞行航段的路点。对于含糊的请求，一个小型校准头会读取规划器在各候选方案上的概率分布，并逐次提示用户就单个决策进行澄清，直至得到唯一的方案。训练分为四个阶段：空间问答、专家规划模仿、基于几何奖励的路点级强化学习，以及在冻结规划器上拟合校准头。规划模型可运行在可部署于无人机上的Jetson Orin Nano Super上。在留出场景测试中，它完成了87.2%的飞行任务，澄清机制有助于使无人机的动作与用户的意图规划保持一致。在横跨三个扫描场景的41次真实飞行中，该系统完成了73.2%的任务。

---

## 704. A Deterministic EPTAS for Maximum Clique on Disk and Unit-Ball Graphs

**arXiv ID:** 2612.31106 | [PDF](https://arxiv.org/pdf/2612.31106v1)

**作者:** Sandip Das `[一作]` (Indian Statistical Institute), Sk Samim Islam `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Computational Geometry` `Optimization` `Computational Efficiency` `Graph`

磁盘图（disk graphs）上最大团问题的计算复杂度问题三十多年来一直是核心开放问题。此前，Bonnet、Giannopoulos、Kim、Rzążewski 和 Sikora 的工作为磁盘图建立了一个拟多项式时间近似方案（QPTAS），随后 Bonamy 等人又为磁盘图和三维单位球图给出了随机化的 EPTAS 以及确定性的 PTAS，但这两类图上是否存在确定性 EPTAS 仍是开放问题。本文对这一问题给出了肯定回答：即便未给定几何表示，本文也为磁盘图和三维单位球图上的最大团问题提供了确定性 EPTAS。此外，作者否定了 Grelier 的一个猜想——该猜想认为 Π³ 中图（磁盘图与三维单位球图的几何超类）的补图的诱导奇圈packing数有某个通用常数界——通过构造一族 Π³ 中的图，其补图的诱导奇圈packing数可以任意大。本文还针对补图的诱导奇圈packing数有界的 Π³ 中的图，给出了最大团问题的确定性 EPTAS。

---

## 705. Inspectable Control for Structure-Preserving Software Regeneration

**arXiv ID:** 2612.30947 | [PDF](https://arxiv.org/pdf/2612.30947v1)

**作者:** Alexey Gavrilov `[一作]` (ITMO University), Sergey Muravyov `[通讯]` (ITMO University)

**关键词:** `Software Engineering` `Generation` `Representation Learning` `AI Code Assistant` `Compression` `Auto Encoder` `Text` `Sequential`

本文探讨了软件工程工作流（如约束式修复、分阶段细化和结构保持型修改）中如何控制哪些部分可变、哪些部分保持不变这一难题，认为词元级生成是一种较弱的控制界面，因为它只能约束局部的表层文本，而无法约束软件工程往往力图保留的粗粒度结构不变量。作者提出使用分层离散潜变量作为软件制品的可检查中间表示，采用分层向量量化变分自编码器（VQ-VAE）将 64 个词元的 Python 函数压缩为粗粒度与细粒度离散编码，并利用掩码式离散生成在部分约束下仅重新生成被选中的位置。在 2,000 个经预处理的 Python 函数上，锁定四个顶层编码使解析成功率从 0.453 提升至 0.591，同时保留了未锁定位置的充分变化（编辑自由度为 0.936）和接近最大的样本唯一性（多样性为 0.998）。在固定粗粒度上下文的情况下，低层级的细化效果较弱，但仍呈现出单调改善，支持了对该层级结构的由粗到细的解读。作者将这些结果视为初步证据，表明存在一个实用的控制层，能够在词元级之上实现有界的、结构保持的软件制品再生成。

---

## 706. Physiological world models need an explicit model of observation

**arXiv ID:** 2612.31082 | [PDF](https://arxiv.org/pdf/2612.31082v1)

**作者:** Nicholas Konz `[一作]` (University of North Carolina at Chapel Hill), Radu Marculescu `[通讯]` (University of Texas at Austin)

**关键词:** `Machine Learning` `Optimization` `Representation Learning` `World Model` `Time Series` `Biomedical Data` `Electrocardiogram`

本文探讨的是构建生理世界模型（PWM）所面临的挑战，即如何从不完整的测量数据中刻画一个人不断演变的内部生理状态，如血压、心率或血糖。作者主张，PWM必须将生理动力学的状态转移模型与一个显式的观测模型耦合起来，后者需对测量的获取方式、可获得性以及质量加以建模，因为临床决策、传感器状况和资源约束共同决定了哪些测量被获取、何时被获取，以及它们在多大程度上可靠地反映底层状态。作者提出对这两个组成部分进行联合建模，以改善测量缺失期间的状态估计、增强在采集条件变化情形下的预测可靠性，并指导有限感知资源的分配。作者还指出，评估这些能力需要区分采集误差、推断误差和响应误差，而与已记录测量值的简单一致性会掩盖这些差异。该论文最终设想，PWM可同时为测量决策和治疗决策提供依据，从而预判具有临床意义的生理变化并改善健康结局。

---

## 707. Think Smarter, Focus Wisely: Adaptive Cognitive Allocation for LLM Reasoning

**arXiv ID:** 2612.31065 | [PDF](https://arxiv.org/pdf/2612.31065v1)

**作者:** Haosheng Chen `[一作]` (East China Normal University), Xiangfeng Wang `[通讯]` (East China Normal University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

本文关注的问题是：在大语言模型中鼓励生成更长的思维链可能适得其反，而现有的推理增强策略虽然通常能提高准确率，却往往产生过长的推理链，其中包含冗余的验证步骤和不成比例的推理开销。作者提出了基于认知资源分配的自适应推理框架（ARCA），该框架将推理过程划分为若干类别化的阶段，并根据当前推理状态在各阶段之间自适应地分配认知资源。在每个阶段内，ARCA生成候选推理方向，并采用Borda聚合选择器来识别最有前景的方向，同时沿着阶段感知的方向引导推理，并剪枝冗余探索，以锚定推理过程、抑制不连贯的漂移。在六个推理基准测试上，ARCA始终优于强基线方法，在准确率提升或推理成本降低方面均取得改进，从而实现了效率与准确率之间的平衡。

---

## 708. NP-completeness of Tiling Simply Connected Regions with Three Rectangles

**arXiv ID:** 2612.31055 | [PDF](https://arxiv.org/pdf/2612.31055v1)

**作者:** Chao Yang `[一作]` (Guangdong University of Foreign Studies), Jian Shen `[通讯]` (Texas State University)

**关键词:** `Computational Geometry` `Optimization`

本文证明了判定一个方格 lattice 的有限单连通区域能否由 26×1、30×1 和 7×2 三种矩形的平移来铺砌是 NP 完全的，从而证实了 Igor Pak 与 Jed Yang 的一个猜想。即使限制每个非空行中的格子构成一个区间，该 NP 完全性结论依然成立。证明的关键机制是用跨越某条水平线的矩形来编码一个词，并利用对带子的每一端先加宽再收缩的操作，在保持其余各项不变的情况下改变该词的一个元素。该证明确定了所有可能的输出，而无需对内部铺砌方式作任何规定。

---

## 709. Exact Local Sampling from Coupling Independence

**arXiv ID:** 2612.31093 | [PDF](https://arxiv.org/pdf/2612.31093v1)

**作者:** Hongyang Liu `[一作]` (The University of Hong Kong), Can Zhou `[通讯]` (Nanjing University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph` `Physics Related`

本文针对满足耦合独立性的广义自旋系统，提出了一种精确的局部采样器，在自旋状态数固定、耦合独立常数有界、条件边缘分布具有一致正下界的条件下，其期望工作量关于最大度 Δ 和局部编码长度呈多项式界，且与顶点数无关。该算法将局部预测与递归修正相结合，利用耦合独立性来控制期望修正次数，而无需显式地获取一个耦合。其专门化实现使得硬芯模型和伊辛模型中每个被查询自旋的期望工作量与度无关：对于具有均匀活度的硬芯模型，在整个带松弛量 δ 的树唯一性区域内期望代价为 O_δ(1)；对于具有均匀相互作用强度的伊辛模型，在假设可以以单位代价均匀访问带索引邻居的前提下，同样的界在整个带松弛量 δ 的零场外场树唯一性区域内、对外场取一致成立——两个界均对任意大的最大度成立，且不需要一致边缘分布下界的假设。对于在任意固定正有理活度 λ 下的匹配问题，该框架能够在无需预处理的条件下在线回答 k 次边查询并给出精确的联合条件分布，其期望工作量为 k·exp((log Δ)²/(8 log 2) + O_λ(log Δ log log Δ))（当 Δ→∞），并且作者证明即使在树上对单条边进行常数精度采样时，指数中的首项常数也是最优的。

---

## 710. Underwater Uncertainty: A Multi-Annotator Image Dataset for Benthic Habitat Classification

**arXiv ID:** 2612.31022 | [PDF](https://arxiv.org/pdf/2612.31022v1)

**作者:** Galadrielle Humblot-Renaux `[一作]` (Visual Analysis and Perception Lab), Malte Pedersen `[通讯]` (Visual Analysis and Perception Lab)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Data-Centric Learning` `Transformer` `Contrastive Learning` `Image` `Benchmark`

本研究针对海底监测中底栖生物栖息地自动分类这一难题，引入了JAMBO数据集，该数据集由水下遥控作业器在北海大区过度捕捞海域贾默湾采集而成。由于水体通常较为浑浊、能见度下降，栖息地识别难度大，该数据集具有内在的不确定性。为捕捉人工目视判读中固有的不确定性，研究采用了多名标注者对同一组图像进行分类，从而得以分析标注者之间的一致性以及在每条标注上花费的时间。随后，作者评估了视觉基础模型——具体而言是DINO、OpenCLIP和BioCLIP——用于底栖生物栖息地图像的自动分类。研究结果表明，尽管该数据集存在模糊性，但在已知位置上进行评估时，精心选择的预训练特征提取器结合线性探测即可达到与人工标注者相当的性能。不过作者强调，跨时间和跨地点的泛化仍是一项重要挑战，这也是在此类自动系统部署到全新环境时的一个关键局限。

---

## 711. Where Should Observations Enter? Dual-Path Integration for Continuing Sensing with Recurrent Gaussian States

**arXiv ID:** 2612.31009 | [PDF](https://arxiv.org/pdf/2612.31009v1)

**作者:** Huaxi Huang `[一作]` (Shanghai Artificial Intelligence Laboratory), Xiao Sun `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Artificial Intelligence` `Optimization` `Representation Learning` `Recurrent Neural Network` `Optical Flow` `Time Series` `Sequential` `Physics Related`

从稀疏测量数据重建稠密非定常流场是一个欠定的逆问题，一种常见的隐状态设计是将所有可用测量压缩为单一隐状态，再由该状态解码出任意请求坐标处的值，从而使状态更新与查询读出相互耦合。这引出了一个问题：观测数据应当进入循环状态、查询读出，还是两者兼有？本文提出的方法GAUSSASSIM围绕循环各向异性高斯场状态构建了两条观测路径：一条是状态路径，将观测数据同化进高斯状态，用于当前解码及后续传播；另一条是查询路径，利用带时间索引的观测标记（token）对每次读出进行修正，而不改变状态本身。在ACDM Inc和周期性FlowBench基准上，GAUSSASSIM在平均重建误差方面优于所对比的基于学习的基线方法。在四种评估设置下，十种子析因比较表明，当另一条观测路径处于激活状态时，每条路径都能进一步降低平均误差，且全部八项条件增益的逐点95%自助法置信区间均高于零。在NURBS上进行的等量标记对照实验表明，不同的历史观测数据所带来的贡献超出了重复使用当前帧的作用；空间诊断结果则显示，较大的查询修正量与较高的仅状态误差相关联。这些结果共同证实了循环状态同化与直接的查询条件化观测访问两者带来的条件性重建增益。

---

## 712. MosaicRec: Diagnosing Specification Grounding and Set Construction in Recommendation Agents

**arXiv ID:** 2612.31020 | [PDF](https://arxiv.org/pdf/2612.31020v1)

**作者:** Zhiyi Shi `[一作]` (Harvard University), Quanzheng Li `[通讯]` (Harvard University)

**关键词:** `Information Retrieval` `Recommendation System` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

推荐智能体需要构建能够同时满足基于分布式证据（涵盖用户历史、物品目录与外部工具）的约束条件的推荐集合，然而仅凭端到端的成功率无法揭示智能体是否正确地将这些约束落地、是否构建了合规的集合、或是否从先前错误中恢复。为解决这一问题，本文提出了 MosaicRec 基准，它将检索后的推荐流程划分为两个阶段——规范落地（specification grounding）与集合构建（set construction），从而可对二者进行独立评估并诊断其交互作用。该基准针对具有唯一可执行解读的显式请求，衡量的是合规性而非偏好对齐，使用来自 GoodReads 的留出任务以及一个独立构建的 Amazon 划分，每个任务均配有经求解器验证可行的规范，其约束包含需要在用户历史与目录元数据进行连接（join）的个性化谓词。评估过程将预测规范与黄金规范进行交叉组合，分别搭配语言模型构造器与精确构造器，通过反例搜索检验规范的安全性，并将模型生成的推荐与对同一缓存规范的精确执行结果进行比较。结果显示存在阶段特有的弱点及跨阶段交互：在相同的黄金规范下，Gemma 4 31B 显著优于规模相近的 Qwen3-32B，暴露出约束集合构建能力上的差距；对中间规范与最终推荐分别评估表明，保留原始请求与工具的模型构造器即使其生成的书面规范不安全，仍可能返回有效推荐；而对于 GPT-5.6-sol，用对其预测规范的精确执行来替换该阶段反而会降低端到端成功率。

---

## 713. Small fine-tuned language models can be used to infer hidden personal information from people

**arXiv ID:** 2612.31094 | [PDF](https://arxiv.org/pdf/2612.31094v1)

**作者:** Lennart Luettgau `[一作]` (UK AI Security Institute), Christopher Summerfield `[通讯]` (UK AI Security Institute)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本研究考察了大型语言模型能否从参与者在真实多轮对话中使用准确或误导性信息进行自我描述的过程中推断出其隐藏的人口统计学属性。在两项涉及超过24000名参与者的研究中，作者发现前沿大语言模型推断隐藏个人信息的能力优于人类基线，且这种推断能力随模型规模的扩大和时间推移而不断增强。一项关键发现是，对小规模开源权重语言模型进行微调可使社会推断能力显著提升，这表明即便是中等规模的模型，经过适当训练也能在此任务上表现出色。作者进一步识别出大语言模型用以绕过刻意自我匿名化尝试的语义、句法和文体特征——这些线索能够逃过人类的判断——这意味着当前及未来的语言模型可能在对话场景中对个人隐私构成日益增长的威胁。

---

## 714. Exact, Batch-Invariant and Fast Test-Time Query Optimization for Late-Interaction Retrieval

**arXiv ID:** 2612.31005 | [PDF](https://arxiv.org/pdf/2612.31005v1)

**作者:** Chenyu Wang `[一作]` (Shanghai Institute of Microsystem and Information Technology, Chinese Academy of Sciences), Min Tu `[通讯]` (Shanghai Institute of Microsystem and Information Technology, Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Retrieval` `Optimization` `Computational Efficiency` `Text` `Image` `Benchmark`

测试时查询优化（TTO）通过在冻结的候选池上进行若干步梯度更新来精炼查询嵌入，但对于后交互检索器，其结果取决于每一步扫描的执行方式：TF32 张量核心会改变最大值以及被选中的向量，而批次的形状会改变 FP32 矩阵乘法的归约顺序，因此同一请求在不同流量或不同内核下可能产生不同的排序。作者提出了 ExactTTO，这是一种执行器，其 TTO 运行结果与固定顺序的 FP32 参考实现逐位一致，因而与批处理无关；其实现方式是：仅利用张量核心筛选候选，随后以 FP32 精确重算这些候选的最大值；采用经过认证的工作集，跳过那些不可能改变结果的重新扫描；并在一个融合循环内以固定顺序施加每一步的梯度和 Adam 更新。在 ViDoRe 和 BEIR 基准上遵循 GQR 与 ReFIT 的评测协议时，所有查询在每一种被测批次配置下都保持其参考排序；而将 FLASH-MaxSim 从 FP32 切换为 TF32 时，81.6% 的 ReFIT 精炼查询的全语料 top-100 排序发生重排，23.3% 的查询其 top-100 成员构成发生变化。在 A100 上、批大小为 64 时，ExactTTO 每秒服务的查询数是同一融合循环中 GQR FP32 评分器的 5.93 倍，是经过调优的批次不变 FP32 矩阵乘法的 4.76 倍，是 FLASH-MaxSim 非精确 TF32 路径的 1.29 倍。

---

## 715. Multiple frozen encoders with language nuisance projection and supervised contrastive alignment for cross-lingual face-voice association

**arXiv ID:** 2612.31077 | [PDF](https://arxiv.org/pdf/2612.31077v1)

**作者:** Mubashra Fayyaz `[一作]` (National University of Computer and Emerging Sciences), Rauf Ahmed Shams Malick `[通讯]` (Al-Ghazali University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Representation Learning` `Transformer` `Contrastive Learning` `Image` `Audio` `Multimodality`

本文提出了FAST-Fair系统，用于参加FLAG 2027人脸-语音关联挑战赛，该任务旨在实现跨模态的人脸身份与语音身份的关联匹配。该方法保持所有预训练编码器冻结不变，通过CLIP ViT-L/14提取人脸嵌入表示，并通过六个预训练语音模型的嵌入拼接获得语音表示，随后采用干扰属性投影（nuisance attribute projection）去除其中与语言相关的八个方向。训练阶段使用一个包含独立人脸分支和语音分支的训练头，通过身份分类损失、正交投影损失以及人脸与语音嵌入之间的有监督对比损失进行优化。训练数据利用了挑战赛官方数据、MAV-Celeb v1至v3，以及最多2,352个VoxCeleb2说话人身份，并剔除了被检测为孟加拉语的视频片段。最佳评测提交结果由两个系统等权重平均得到，平均等错误率（EER）为23.43%。代码与训练好的模型已公开发布。

---

## 716. Silent Self-Stabilizing Low Treedepth Coloring

**arXiv ID:** 2612.31074 | [PDF](https://arxiv.org/pdf/2612.31074v1)

**作者:** Lélia Blin `[一作]` (Université Paris Cité), Ioan Todinca `[通讯]` (Université d'Orléans)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Safty and Privacy` `Graph`

低树深着色是顺序计算与分布式计算中的一项核心工具，它使得分布式算法能够从树深有界的图推广到远为广泛的扩张有界图类，后者涵盖度有界图、平面图、有界亏格图、树宽有界图以及排除固定子式的图。低树深着色的一项关键应用是验证全局网络状态相对于可能因故障而被违反的安全性谓词的合法性，然而目前已知的用于计算此类着色的分布式算法并不具备容错性。本文通过设计一个用于计算扩张有界图的低树深着色的自稳定算法弥补了这一空白，该算法在异步状态模型下运行，并能应对最强的对抗性（不公平）调度器。所得算法是静默的，在含 n 个节点的图上于 O(log n) 轮内收敛，且每个节点仅需 O(log n) 比特的空间。该算法建立在 Nešetřil 与 Ossona de Mendez（2016）提出的同步、无故障 CONGEST 模型算法的基础之上，作者通过若干新颖技术将其适配到自稳定环境，同时保持了较小的时间复杂度和空间复杂度，作者认为这些技术本身可能具有独立的研究价值。

---

## 717. Joint Runtime Optimization of Expert Count and Precision for Efficient On-Device MoE Inference

**arXiv ID:** 2612.31103 | [PDF](https://arxiv.org/pdf/2612.31103v1)

**作者:** Changjo Lee `[一作]` (Kyungpook National University), Myeonggyun Han `[通讯]` (Kyungpook National University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

混合专家（Mixture-of-Experts，MoE）模型因具备较高的模型容量而每词元计算量相对较低，在端侧大语言模型推理中颇具吸引力，但其庞大的内存占用迫使内存受限设备必须将专家权重卸载到存储上，即便采用缓存与预取技术，存储I/O仍是主要瓶颈。现有方法通过专家跳过和混合精度量化来降低专家权重需求，但运行时专家数量与精度之间依赖输入权衡的机制在很大程度上尚未被探索。本文提出一种端侧MoE推理系统，在共享的平均比特预算约束下，为每个词元和每个MoE层联合优化专家数量与单专家精度，采用校准感知的误差预测在不实际执行专家的前提下评估候选配置，并将阶段感知的敏感度估计与在线预算控制相结合，从而在各词元与各层之间自适应地分配比特。在Jetson Orin Nano和Google Pixel 11上针对Qwen3-30B-A3B开展的实验表明，与统一的4比特量化相比，该系统可获得2.45–4.15倍的解码加速，并将每词元解码能耗降低49.9–73.8%，同时相对于BF16的平均精度损失被限制在1.31–3.02个百分点以内。与采用经验优化的固定专家数量的动态精度分配方法相比，本方法在四项基准测试、相同比特预算下平均精度高2.52–5.20个百分点，并在精度相当时实现更快的推理。与近期最先进的专家卸载系统MoE-APEX（具备自适应专家精度与专家跳过能力）相比，本系统在两款设备上平均实现2.25倍的解码加速，而生成类基准测试精度仅下降1.44个百分点。

---

## 718. PG-SB: Benchmarking Schema Discovery for Property Graphs

**arXiv ID:** 2612.31027 | [PDF](https://arxiv.org/pdf/2612.31027v1)

**作者:** Sophia Sideri `[一作]` (LIPADE, Université Paris Cité), Haridimos Kondylakis `[通讯]` (University of Crete)

**关键词:** `Databases` `Data-Centric Learning` `Representation Learning` `Graph Neural Network` `Graph` `Benchmark`

属性图支持灵活且可演进的数据建模，但缺乏显式模式（schema）给数据管理带来困难，且该领域目前尚无共同的评价目标和标准化基准以实现可复现的评估。为填补这一空白，作者提出了PG-SB——一个面向基准的属性图模式发现任务规范，主要针对采用关键标签集（key-label-set）类型系统的GQL图类型，它规定了固定的目标语言、相对于输入的有效性条件，以及在众多有效模式中选择唯一参考模式的显式约定。PG-SB统一了十个异质的真实与合成数据集，配有系统构建的参考模式、可配置的扰动框架以及多指标评估套件，从而能够在九个结构与语义"瓶颈点"上进行受控的压力测试。研究表明，现有方法并无普遍最优者：标签驱动的方法在干净且完整标注的图上表现优异，但在标签缺失和同义标签情形下性能急剧下降；结构感知方法则更为稳健，但在边类型推断上表现欠佳。此外，作者发现高F1分数可能与不准确的模式并存，这凸显了超越词元级评估、引入模式级指标的必要性。通过将失败情形与其成因相关联，PG-SB旨在解释方法失败的原因，并为属性图模式发现领域的系统性进展奠定可复现的基础。

---

## 719. FAHA-SR: A Frequency-Aware Hybrid Attention Framework For Efficient Image Super-Resolution

**arXiv ID:** 2612.31011 | [PDF](https://arxiv.org/pdf/2612.31011v1)

**作者:** Ying Liang `[一作]` (Shanghai Jiao Tong University), Zhengxue Cheng `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Computational Efficiency` `Transformer` `Image`

混合注意力机制通过结合长程与局部建模能力并降低复杂度，在计算机视觉领域展现出良好前景。本文提出了FAHA-SR，一种轻量级频率感知混合注意力图像超分辨率框架，其将Swin Transformer模块用于细粒度局部特征提取与线性注意力模块用于高效全局上下文建模相结合。线性注意力模块引入了频率感知空间混合、频率感知通道混合以及一种门控机制，以增强特征交互和高频细节重建；同时设计了两个新颖组件——频率感知全向移位（FAO-Shift）和内容自适应双向加权键值（CA-BiWKV），用于丰富多方向空间交互并缓解线性注意力固有的因果建模局限。该网络采用结合像素级重建损失与小波域感知目标的混合损失进行端到端训练。在多个超分辨率基准上的实验表明，FAHA-SR具有优越的参数效率，在4×轻量级超分辨率任务的五个测试集上，参数量减少24.81%的同时，平均PSNR仍比MambaIRv2-light高出0.07 dB。

---

## 720. A Generalization of Siegel's Lemma with an Application to Point Placement

**arXiv ID:** 2612.31045 | [PDF](https://arxiv.org/pdf/2612.31045v1)

**作者:** Nikhil S. Mande `[一作]` (University of Liverpool), Anish Mukherjee `[通讯]` (University of Liverpool)

**关键词:** `Computational Geometry`

本文将 Siegel 引理——一个保证齐次线性方程组存在小非零整数解的经典结果——推广为一个初等的"回避型"版本，适用于元素有界的整数矩阵：若此类矩阵的核中包含某个实向量，使得任意有限多个给定线性泛函在该向量上均取值非零，则该核中也包含一个整数向量，其位复杂度为多项式级，并保持同样的非零性。作者将这一算术引理应用于直线上的点放置问题：在该问题中，非自适应算法查询 n 个点之间的一组两两距离，若这些距离能在平移和反射意义下唯一确定每一种放置方式，则称该查询集是直线刚性的。他们证明，只要查询集不是直线刚性的，其失效就存在一个显式的小规模几何见证：存在 n 个点的两个不等价的整数嵌入，其位复杂度为多项式级，而在所有被查询的距离上取值完全相同。这类小见证的存在性已隐含于 Garamvölgyi 近期的一个结果（Discrete Math., 2022）之中，但本文的证明提供了一条通向该现象的直接线性代数途径，与该早期工作中使用的结构性图论论证形成对比。

---

## 721. A Neuron Is Not a Feature, and a Feature Has No Edge: Building Elements in One Block of FLUX.2

**arXiv ID:** 2612.31026 | [PDF](https://arxiv.org/pdf/2612.31026v1)

**作者:** Daniel Koehler `[一作]` `[通讯]` (University of Texas at Austin), Daniel Koehler (University of Texas at Austin)

**关键词:** `Machine Learning` `Generation` `Explainability and Interpretability` `Representation Learning` `Transformer` `Diffusion model` `Rectified Flow` `Image`

本文考察大型网络中的隐藏神经元能否被逐一读出，从而将叠加（superposition）解释（特征是多个多义神经元所共享的方向）与"多数神经元各司一职"的观点相对照。作者考察了图像生成模型 FLUX.2 [dev] 中某个早期模块的原生 MLP 神经元，并使用一种可从模型外部在生成图像上加以标记的建筑构件——烟囱——作为研究对象。在 503 个被标记的烟囱中，没有任何单个神经元在其中一半以上的样本上超过其阈值；该模块对烟囱的表征表现为一种有形状但无边界的激活偏移，其中一半落在 18,432 个神经元中的 65 个上（考虑到各神经元的分布范围，随机方向预期会落在 223 个上），其余部分则稀疏地散布于整个模块。由约一百个神经元拟合出的单一方向，以及稀疏字典中的一个特征，二者对烟囱的读出效果相同，且均为最佳单个神经元的两倍；此外，当把某些神经元或该方向在整个去噪过程中固定为图像均值时，盲测读者仍能标记出 132 个烟囱中的 128 个和 121 个，与同等规模的对照条件（118–127 个）相当，表明这种读出对于生成并非必需。作者据此认为，该模块中的建筑构件既不是单个神经元，也不是一组神经元，而是一种分级的轮廓（graded profile），任何方法都只能部分读取而无一能穷尽，这与"特征并非神经元"意义上的叠加相一致，尽管该模块所含特征是否多于神经元数目并未得到证明。他们进一步主张，通过外部标记并针对一系列阈值和随机基进行计数，比考察某个神经元激活最强的图像更具信息量；并且就设计目的而言，建筑构件是图纸中的一部分，而非模块中可开关的单元。

---

## 722. Governed Generation Compared Against High-Quality Instructional Materials: An Expert Test of Grade 6 Mathematics Lessons

**arXiv ID:** 2612.31081 | [PDF](https://arxiv.org/pdf/2612.31081v1)

**作者:** Jason Schweid `[一作]` (Continuous Measurement), Laurence Holt `[通讯]` (Coherence Fund)

**关键词:** `Computers and Society` `Generation` `Data Synthesis` `Transformer` `Large Language Model` `Text` `Benchmark`

本文介绍了 Resolve——一个课程引擎，它基于心理测量学、认知科学与教学设计规范的资源库构建显式的课程蓝图，进而利用大语言模型生成课例、学习支持与评估；这种方法被称为"受治理的生成"（governed generation），它使课例的每一个组成部分都可追溯。核心研究问题是：治理是否会抑制优质课例的生成。在一项初步评估中，14 位经验丰富的数学教练对 40 组准盲评的六年级课例进行了比较，每组将一份由 Resolve 生成的课例与一份来自广泛采用的高质量教学材料（HQIM，即 Illustrative Mathematics 或 Eureka Math）的课例配对。就可用性而言（评判视角为只有一到十分钟备课时间的一、二年级教师），在 40 组中有 28 组（70%，自助法 95% 置信区间为 55–83%）教练认为 Resolve 的评分与 HQIM 相当或更好，达到了预先设定的至少 60% 的基准，与"可用性相当"的结论一致。就质量而言，教练在 10 组中判定 Resolve 优于 Eureka Math，仅有 1 组相反（另有 2 组持平）；但对于 Resolve 与 Illustrative Mathematics，教练无法可靠地区分二者（Resolve 更优 8 组，Illustrative Mathematics 更优 11 组，8 组持平），作者指出该研究规模过小，无法排除存在有利于 Illustrative Mathematics 的适度差异。作者据此得出结论：治理并未妨碍生成与 HQIM 相当、可被判定为同等水平的课例；但他们也明确承认，该研究并未证明治理改进了课例，也未证明整个单元在整体上是否具有连贯性，或学生是否真正从中习得。

---

## 723. Defending Against a Diverse Attack Vector with Low-Rank Adaptation (LoRA) Adapters

**arXiv ID:** 2612.30999 | [PDF](https://arxiv.org/pdf/2612.30999v1)

**作者:** Chris Tava `[一作]` `[通讯]`, Chris Tava

**关键词:** `Cryptography and Security` `Adversarial Attack` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本研究针对自适应红队测试中如何维持广泛攻击多样性的问题展开——已有研究表明，攻击者的成功训练会使生成的攻击分布趋于收窄——为此，研究向攻击者提供一种奖励机制以维持多样化的攻击阵列，同时要求防御者在冻结攻击库和新近生成的攻击上均保持较强性能。作者对单个 Qwen3.5-9B 攻击者与三个防御者模型——Llama-3.1-8B-Instruct、Phi-4-mini-instruct 和 Qwen3.5-4B——进行联合训练，各防御者均使用低秩适配（LoRA）适配器，并在每个检查点上同时于冻结攻击库和由当前攻击者生成的新鲜攻击库进行评估。防御有效性通过八候选防御成功率（DSR@8）和八候选攻击成功率（ASR@8）衡量，而攻击多样性保留度（ADR）则由攻击文本间的成对嵌入距离量化。Llama 在固定攻击库和新鲜攻击库上均实现了完美防御（DSR@8 为 1.000，ASR@8 为 0.000），ADR 为 1.478；Phi 在固定攻击库上保持完美防御（DSR@8 1.000，ASR@8 0.000），但在新鲜攻击库上略有下降（DSR@8 0.833，ASR@8 0.167），并具有最高的 ADR 2.919；Qwen 在固定攻击库上的 DSR@8 为 0.938、ASR@8 为 0.063，在新鲜攻击库上的 DSR@8 为 0.896、ASR@8 为 0.104，ADR 最低，为 0.911。三个采用 LoRA 适配的防御者均在固定和新鲜攻击库上达成了研究设定的终点指标，表明即使面对多样且不断演化的攻击分布，模型仍可被训练成为有效的防御者。

---

## 724. Designing Digital Journalistic Agents: A Three-Country Experiment on Audience Preferences for AI Interlocutors in the News

**arXiv ID:** 2612.31028 | [PDF](https://arxiv.org/pdf/2612.31028v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Recommendation System` `Agentic AI` `Text` `Multimodality`

新闻编辑室正日益尝试面向受众的人工智能应用，但此类应用（如数字新闻智能体）应如何设计，学界仍缺乏清晰认识。本研究对比了两种不同的期望转移逻辑：交互转移，即将人机交互的一般原理（如类人线索提升社会临场感）应用于新闻业；以及规范转移，即将受众对新闻业所持的规范应用于人工智能对话者。研究在美国、英国和瑞士开展了一项调查实验（N = 4,062），结合考察六种智能体设计属性的联合分析任务，以及对文本聊天机器人与视听化人格形象的比较。研究发现，视听化智能体的被选率低于文本智能体（相差-4.5至-8.6个百分点），且引发的互动意愿更低（科恩d值介于-0.15至-0.62之间）。此外，以真实记者为原型塑造的人格形象比匿名实体更受青睐，而具备情绪管理功能和诙谐特质的智能体则受到惩罚——作者认为，这一模式更符合规范转移而非交互转移。作者据此得出结论：面向受众的新闻类人工智能，受众似乎更看重"人的锚定"而非"人的相似性"，这表明受众对新闻业的规范性期望比一般的人机交互线索更能塑造其偏好。

---

## 725. Convergence-theory-aligned learning for multigrid smoothers: generalization from minimal data

**arXiv ID:** 2612.31040 | [PDF](https://arxiv.org/pdf/2612.31040v1)

**作者:** Cuong T. Nguyen `[一作]` (Florida Agricultural and Mechanical University), Suvranu De `[通讯]` (Florida Agricultural and Mechanical University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Graph Neural Network` `Graph` `Mesh` `Physics Related`

本文针对以下挑战展开研究：用于求解偏微分方程的机器学习方法——例如物理信息神经网络需要针对具体问题重新优化，神经算子则需要大量离线求解数据——并不具备经典数值方法所具有的收敛性与误差控制性质；而现有的用于学习求解器组件的方法，也无法在其收敛性所依赖的算法语境中对其进行一致的训练。作者提出了"收敛理论对齐学习"（Convergence-Thoery-Aligned Learning，CTAL）框架，在该框架中，收敛性分析同时确定了被优化的量及其评估所处的算法语境，并将该框架应用于多重网格方法。具体而言，非线性图神经网络平滑器是在完整的双网格循环内部进行训练的，而非孤立训练，其训练目标是最小化高频滤波随机误差上的能量收缩率，从而使粗网格校正直接进入训练过程。训练仅需一个小型双网格问题，无需偏微分方程的解数据，也无需预先计算的平滑器目标。训练得到的平滑器无需重新训练即可迁移到规模大约高出五个数量级的多重网格柔性广义极小残差（Flexible GMRES）预条件子中，并在网格分辨率、几何形状、边界条件、激励项以及层级深度的各种变化下均表现良好。对于二维和三维泊松问题，在测试的网格加密范围内，Krylov 迭代次数基本保持与网格无关；与采用相同网络架构、以模仿经典平滑器为训练目标的模型相比，CTAL 取得了更低的经验收缩率和更少的 Krylov 迭代次数。对于二维平面应变弹性问题，一个采用相同架构、单独训练的网络同样在未知量多达 209 万的范围内保持了基本与网格无关的迭代次数。

---

## 726. Thinking Slow about Ethics: Theory of Mind and the Limits of Neural Moral Reasoning

**arXiv ID:** 2612.31018 | [PDF](https://arxiv.org/pdf/2612.31018v1)

**作者:** Jessica Ciupa `[一作]` (University of Edinburgh), Ambrose Brown `[通讯]` (University of Edinburgh)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

本文运用卡尼曼关于自动化的系统1与审慎推理的系统2之间的区分，作为统摄伦理人工智能中三个开放问题的统一框架：度量大型语言模型的实际作为、验证其推理何时可被审计，以及规定道德能动性所需的认知结构。作者提出的假设是，行动者之间的道德协调不能被还原为个体行动者的能力，并主张当一方对另一行动者的信念、欲望与意图进行建模时，就已投入了一种关系意义上的、类似系统2的审慎推理。因此，心智理论被提议作为道德推理的构成性机制，尽管它被描述为一个实质性的领域，而非道德推理的全部。作者主张，若一个系统在全信念—欲望—意图三元结构上缺乏可验证的心智理论，便无法完成这种道德协调所要求的识别，并将此类系统刻画为并非不道德，而是在该意义上尚不完整。他们进一步声称，就信念而言、就欲望而言在条件成立时，这种不完整性可以在他们所提出的框架内被度量。

---

## 727. Performance- and Memory-Aware GPU Acceleration of HEALPix Spherical Convolution

**arXiv ID:** 2612.31001 | [PDF](https://arxiv.org/pdf/2612.31001v1)

**作者:** Dimitrios Aletras `[一作]`, Anastasios Delopoulos `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Graph` `Image` `Physics Related`

全向信号应用于沉浸式成像、机器人学和宇宙学数据处理等领域，但在显存受限的GPU上以高分辨率处理时开销高昂。本工作研究了HEALPix图上GPU球面卷积的加速问题，通过推导解析性算术强度模型识别出三种不同的计算区间，并提出两种融合后端，与第三种稠密矩阵实现共同进行评估。融合核函数在各自的目标区间内相比稠密后端最高分别实现14.4倍和14.7倍加速。本文提出了一种闭式后端选择逻辑，用于估计给定输入配置下的最优实现，并校准了一个动态调度器，在97.42%的情况下其运行时间保持在最快后端的10%以内。该调度器进一步配备了内存感知的选择规则：当所选后端的预估临时内存分配超过上限时即予以拒绝。在端到端的全向图像去噪场景中，在1152 MiB上限下，该内存感知选择器在不增加峰值内存的情况下实现1.95倍加速；在1536 MiB上限下，以约1.5 GiB的峰值内存增长为代价实现2.5倍加速，从而验证了对速度与内存权衡的可控性。

---

## 728. Learning-Based Cost Functions for Improved Autonomous Navigation in Confined Terrains

**arXiv ID:** 2612.31010 | [PDF](https://arxiv.org/pdf/2612.31010v1)

**作者:** Anton Pollak `[一作]` (ETH Zurich), Marco Hutter `[通讯]` (ETH Zurich)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Robotic Intelligence` `World Model` `Sequential`

在狭窄走廊或杂乱环境等受限地形中的导航，对轨迹规划器而言仍是一项重大挑战，因为基于梯度和基于采样的方法都依赖于精心调校的、感知地形的代价函数来避免陷入局部极小值，而人工设计此类代价项十分脆弱、依赖具体环境且难以扩展。为解决这一问题，作者提出了一种基于梯度的规划器，它通过对一个学习得到的可微前向动力学模型（FDM）进行反向传播，为足式机器人优化有限时域的动作序列；同时引入了一个"剩余迭代次数"（Iterations-to-go, I2G）模型——这是一个小型神经网络，以初始轨迹、高度扫描和目标作为输入，预测求解器达到成功收敛所需的剩余迭代次数，并作为辅助目标对动作序列求导，从而在无需人工设计代价函数的情况下提供与几何条件相关的优化信号。I2G以自监督方式训练，其标签自动来源于规划器自身的优化过程记录，而非人工指定。在仿真和真实世界数据集上，在250次迭代预算下，该方法对难以到达目标的开环成功率相比模型预测路径积分控制（MPPI）最高提升54%，相比改进的交叉熵方法（iCEM）最高提升26%；在受限场景的闭环仿真部署中，带有I2G的GradPlanner优于MPPI，这一表现还在真实机器人的两个示例场景中得到了验证。作者认为，由优化器派生的自监督信号是替代人工代价函数设计、用于受限地形导航的一种可行且有原则依据的方案。

---

## 729. Beyond Weight Reconstruction: Layer-Wise Compression Sensitivity in Large Language Models

**arXiv ID:** 2612.30995 | [PDF](https://arxiv.org/pdf/2612.30995v1)

**作者:** Jorge Martínez Martín `[一作]` (Instituto Tecnológico de Castilla y León), Kevin Monsálvez Pozo `[通讯]` (Universitat de València)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文研究了基于低秩矩阵分解与张量网络的大语言模型训练后压缩方法，指出标准分解方式在权重空间中最小化的是未加权的重构误差，而忽略了输入激活分布的各向异性特性。通过逐层敏感性分析，作者表明压缩所导致的功能退化在Transformer各层深度之间高度不均匀，某些特定层表现出极端的脆弱性；最值得注意的是，对Qwen3-1.7B的第2层MLP进行压缩即使在较低压缩率下也会引发灾难性的功能崩溃，这一异常现象无法被传统的权重空间诊断指标所察觉，却能被基于激活加权和Fisher加权误差的指标敏锐地揭示出来。为解决这一问题，作者提出了激活感知矩阵乘积算子（AMPO），这是一种训练后压缩方法，在进行序列化的TT-SVD截断之前，先利用经验激活统计量对输入通道进行重缩放，并在推理阶段对缩放进行补偿而无需微调；此外还提出了一种基于梯度的类Fisher扩展方法（FWMPO）。在与矩阵分解方法（SVD和ASVD）进行的秩匹配对照比较中，覆盖Qwen3-1.7B和Qwen3-8B两个模型、单层扫描以及在全局参数缩减10%和20%条件下的多层同时压缩实验，AMPO能够在高度敏感的层中避免灾难性崩溃，并在WikiText-2和Penn Treebank上始终取得优于仅基于权重的MPO方法的困惑度表现。然而，在整个网络范围内所获得的收益仍然较为有限，且早期注意力层中仍存在残余的脆弱性，这表明有效的训练后压缩需要将功能性预处理与敏感性感知秩分配相结合。

---

## 730. MedCOBE: Diagnosing LLMs' Collaboration Failures before Clinical Deployment

**arXiv ID:** 2612.30989 | [PDF](https://arxiv.org/pdf/2612.30989v1)

**作者:** Kai Tzu-iunn Ong `[一作]` (Yonsei University), Jinyoung Yeo `[通讯]` (Yonsei University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Biomedical Data` `Benchmark`

大型语言模型正日益被用作临床场景中的协作伙伴，然而对其评估通常依赖于MedQA类基准，在非交互式、独立作答的设置下测试知识水平，这引发了一个问题：独立作答的表现能否反映大语言模型通过交互支持临床医生的能力。在对20个大语言模型的考察中，作者发现在类部署的交互情境下，即使在模型能够独立解决的病例上，其表现也出现大幅下降（例如Claude-Opus-5的决策准确率下降了11.4%），这表明仅依靠独立评估不足以预判部署阶段的失败。为弥补这一空白，他们提出了MedCOBE——一个通过类部署的医生—AI交互来评估大语言模型的模拟沙盒，可量化交互行为，例如模型能否对临床医生的输入作出恰当反应，同时将失败行为与知识局限区分开来。MedCOBE得分与协作结果的关联性强于独立作答准确率（rho = 0.820 对 0.409），并且它能生成行为画像，揭示各个大语言模型与协作失败相关的交互倾向，包括对错误的临床医生假设频繁迎合谄媚，或阻碍正确的假设。这些画像可在模型和系统两个层面对协作失败进行有针对性的缓解，使MedCOBE既成为一种评估设计，也成为实现更安全临床部署的可操作洞见来源。

---

## 731. SAE-Locked LoRA: Edit-Specific Sparse-Feature Gradient Routing for Low-Interference Knowledge Editing

**arXiv ID:** 2612.31107 | [PDF](https://arxiv.org/pdf/2612.31107v1)

**作者:** Rifat Rafiuddin `[一作]` (Oklahoma State University), Faria Zarin Subah `[通讯]` (University of Asia Pacific)

**关键词:** `Artificial Intelligence` `Optimization` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Large Language Model` `Auto Encoder` `Text` `Sequential` `Benchmark`

本文研究了语言模型中知识编辑所面临的挑战：编辑应当在改变目标行为的同时不扰动无关行为，然而低秩适配器（LoRA）尽管只更新少量参数，却可能改变广泛的内部方向。作者提出了SAE-Locked LoRA，该方法使用一个冻结的稀疏自编码器作为编辑专用的坐标系来引导LoRA优化：通过归一化的编辑损失梯度选取能够覆盖目标归因质量的、最小的有界潜变量集合，仅将编辑梯度经由这一固定集合进行路由，而保持性梯度则通过一条独立的、不加掩码的通路传递。在CounterFact基准上，该方法的编辑成功率与原始LoRA相当（99.6对99.8），同时显著提升了局部性（89.5对63.7）并降低了KL漂移（0.16对0.65）；在目标匹配条件下的对比中，其局部性比PCA高出7.5个百分点（95%置信区间为[6.7, 8.3]）。在顺序编辑场景中，SAE-Locked LoRA在匹配的ReCoE上取得49.8的精确匹配率和28.5的micro correct_flip，在完成100次顺序编辑后仍保持91.8%的成功率，而MEMIT为18.2%，原始LoRA为8.4%。作者还报告了跨骨干网络测试与旁路通路实验，以支持该路由机制并界定其适用的架构范围。

---

## 732. Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving

**arXiv ID:** 2612.31105 | [PDF](https://arxiv.org/pdf/2612.31105v1)

**作者:** Jaeyeong Park `[一作]` (Kyungpook National University), Myeonggyun Han `[通讯]` (Kyungpook National University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

固定形状执行通过在可变批次间保持一致的目标模型执行条件，从而实现可复现的大语言模型服务；但当活跃批次小于固定执行容量时，预留的 token 位置会作为填充被浪费。本文提出一种确定性 LLM 服务系统，在不改变目标执行形状的前提下，将这些原本被浪费的填充位置复用于推测式验证。该系统通过预测候选接受率与解码轮次开销，联合选择全批次的草稿深度和逐请求的验证长度，在期望 token 进展与推测开销之间取得平衡；同时，固定形状验证、位置一致的 token 选择以及已提交前缀的状态管理共同支持跨解码轮次的可复现执行。在配备 Qwen3-32B 的 NVIDIA H200 GPU 上，相对于 CoRun，该系统在 1–5 QPS 范围内将平均端到端延迟降低了 37.9%–59.6%，将平均每输出 token 时间降低了 25.0%–47.2%，并在一个代表性工作负载下将前向执行的解码效率提升了 1.53 倍。在不同批处理与推测条件下的测试确认了输出 token 序列与所选 token 的对数概率完全一致，表明在所评估的配置中，填充后的固定形状容量能够在保持可复现性的同时提升服务效率。

---

## 733. Fast INR Training by NTK Preconditioning without the NTK

**arXiv ID:** 2612.31098 | [PDF](https://arxiv.org/pdf/2612.31098v1)

**作者:** Ido Nitzan Hidekel `[一作]` (Tel Aviv University), Dan Raviv `[通讯]` (Tel Aviv University)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Computational Efficiency` `Representation Learning` `Neural Radiance Field` `Image` `Video`

本文研究了隐式神经表示（INR）收敛缓慢的问题：频谱偏差使得基于梯度的训练偏向于网络神经正切核（NTK）的低频成分，而高频细节最后才被学到。现有的通过均衡NTK频谱来实现预条件的方法需要在每一步构建采样核并做特征分解，计算开销大且随分辨率增长的可扩展性差。为规避这一代价，作者提出了傅里叶壳阻尼（FSD）方法，该方法利用了信号频率可由定义域事先已知这一事实，因此无需计算NTK特征向量；FSD通过反向传播来测量网络在各频段的NTK速率（在其前向模式变体FSD-J中则通过雅可比向量积来测量），并借助两次快速傅里叶变换在频率基上均衡收敛，且不改变网络架构。在图像拟合实验中，FSD-J在测试的所有架构上均以不到调优后Adam一半的时间达到其最终质量，最高实现8倍加速，并在所有架构上都优于基线方法归纳梯度调整（IGA），而每步额外开销不超过10%。FSD被作为一种低成本的附加组件提出，可与FINER、FR-INR等最先进的INR方法兼容，在全景和视频任务中至少将训练时间减半，且在630万像素分辨率下，FSD单步的开销仅为IGA单步的六分之一。

---

## 734. One Model, Two Speeds: Self-Distilling Reasoning Marginals into Calibrated Decision Modes

**arXiv ID:** 2612.31084 | [PDF](https://arxiv.org/pdf/2612.31084v1)

**作者:** Wenliang Zhong `[一作]` (Amazon), Rob Barton `[通讯]` (Amazon)

**关键词:** `Machine Learning` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

具备推理能力的现代语言模型虽然强大，但由于推理过程代价高昂且决策未经校准，在大规模生产环境中面临实际挑战；而现有的经校准的快速决策模型又缺乏深度思考能力。本文提出了一个框架，使单一语言模型能够同时充当推理模型和决策模型，并通过自洽性的多视角理论弥合二者之间的鸿沟。其核心机制在于直接从模型自身的采样输出中自蒸馏推理边缘分布，同时保留残余不确定性的结构，从而使模型能够以两种速度运行。作者对从推理模式向决策模式蒸馏何种内容进行了理论分析，并通过系统的实验研究了推理边缘分布如何改善经校准的决策。其双速设计在提升准确率和校准效果的同时，在决策阶段不引入任何推理开销。

---

## 735. GO-KGC: A Family of Compact Open LLMs for Knowledge Graph Extraction from Text

**arXiv ID:** 2612.31092 | [PDF](https://arxiv.org/pdf/2612.31092v1)

**作者:** Fina Polat `[一作]` (University of Amsterdam), Paul Groth `[通讯]` (University of Amsterdam)

**关键词:** `Computation and Language` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Graph` `Benchmark`

本文关注从文本中抽取知识以构建和维护知识图谱这一难题，指出现有方法往往难以使用、仅覆盖部分任务（如忽略实体类型标注或实体链接）、受限于固定模式，或依赖前沿大语言模型从而带来成本与隐私方面的顾虑。作者提出了 GO-KGC——一族紧凑的开放式知识抽取模型及配套使用流程，能够完成包括实体链接在内的完整知识抽取任务，且不依赖特定本体，具备跨领域适用性。其中最小的模型变体仅需 8GB 内存即可在本地运行。所发布的模型提供 8B、14B 和 32B 三种参数规模，并同时提供全精度与量化版本；此外还发布了 GO-KGC 数据集，该数据集是 OSKGC 数据集的增强版本，包含 10,171 篇文本、19,763 条与文本对齐的三元组，以及经过整理的指向 DBpedia、Wikipedia 和 Wikidata 的实体链接。作者报告了当前最优的性能表现：例如在多句文档上，4-bit 量化的 8B 模型在三元组抽取上取得 87.5 的 F1 值，比表现最好的前沿模型 Gemini 4 Neon 高出 4.9 个点。

---

## 736. Language Model Adaptation for the French Defense Domain

**arXiv ID:** 2612.31031 | [PDF](https://arxiv.org/pdf/2612.31031v1)

**作者:** Ismaël Rousseau `[一作]` (Orange Research), Géraldine Damnati `[通讯]` (Orange Research)

**关键词:** `Computation and Language` `Domain Adaptation` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本工作是在AMIAD组织的EvalLLM2025挑战赛背景下开展的，聚焦领域与语言双重适配的挑战，将大语言模型适配至法国国防领域，并把该问题视为领域知识获取、指令遵循能力保持与适配成本之间的一个务实权衡。所采用的方法结合了高质量适配数据、多维度评估协议，以及一条将继续预训练与指令微调相混合的流程。实验表明，仅使用指令微调即可作为一个强基线，而继续预训练虽能提升事实性领域知识，但可能损害生成质量与指令遵循能力，除非其后接足够多样化的指令微调。对比实验进一步表明，通用能力更强的基础模型并不一定更容易适配。适配后的模型以及可公开的数据集已在Hugging Face上发布。

---

## 737. Diagnosing Medical Domain Adaptation in Vision-Language Models via Partial Information Decomposition

**arXiv ID:** 2612.31046 | [PDF](https://arxiv.org/pdf/2612.31046v1)

**作者:** Zeruo Yang `[一作]` (Peking University), Shujian Yu `[通讯]` (University of Macau)

**关键词:** `Computer Vision and Pattern Recognition` `Domain Adaptation` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Multimodality` `Biomedical Data` `Benchmark`

医学领域自适应已知能够提升大型视觉-语言模型（LVLMs）在医学视觉问答任务上的表现，但其如何重塑多模态信息用于决策的方式尚未得到充分刻画。为解决这一问题，作者提出了MedAdapt-PID，一个基于部分信息分解（Partial Information Decomposition, PID）的信息论框架，将与决策相关的信息分解为冗余、视觉独有、文本独有和协同四个组成部分。他们评估了两种估计方法——神经BATCH方法和离散BROJA方法，发现BATCH存在可靠性方面的局限，最终采用离散BROJA流程，并辅以参数敏感性分析和自助法不确定性分析。作者将该框架应用于架构匹配的基线模型与医学自适应模型，在多个医学视觉问答基准上比较了最终输出层面、各Transformer层之间以及按预测正确与否分组的信息构成。结果表明，医学自适应改变了信息构成，却并未一致地增加与决策相关的总信息量：平均而言，文本独有信息减少，而视觉-文本协同信息增加，且协同增益在更深的层中以及在经自适应后被纠正的预测中更为一致。这些发现体现了PID作为基于准确率评估的补充手段的价值，为理解医学自适应如何重塑LVLM决策中的多模态信息使用提供了洞见。

---

## 738. How Do Stories Influence Online Conversations?

**arXiv ID:** 2612.31017 | [PDF](https://arxiv.org/pdf/2612.31017v1)

**作者:** Joel Mire `[一作]` (Carnegie Mellon University), Maarten Sap `[通讯]` (Carnegie Mellon University)

**关键词:** `Social and Information Networks` `Classification` `Transformer` `Large Language Model` `Text`

本研究考察非正式叙事如何影响多样化的网络话语，旨在弥补以往将叙事传播作为说服与观点采择手段的研究大多依赖实验室实验或生态效度有限的狭义观察情境这一不足。作者开展了一项匹配的观察研究，在48个网络社群的25,458段对话中考察叙事对读者各类观点立场的影响，采用情境锚定的大语言模型预测来评估读者的立场、共情与整合性推理，并进一步考察交际意图与读者参与度如何调节叙事的影响。研究发现，叙事传播与回复中的立场支持呈小幅正相关，与回复中的共情呈较弱正相关，而与整合性推理呈微弱负相关。作者指出，社交媒体中叙事情境的异质性使得关于叙事影响的主流心理学解释更为复杂。总体而言，该工作深化了对自然网络情境中叙事影响的理解，同时指出了叙事与网络话语交叉领域仍有待解答的开放性问题。

---

## 739. Syxplain: A language-model agent system for interpretable equation discovery with symbolic regression

**arXiv ID:** 2612.31030 | [PDF](https://arxiv.org/pdf/2612.31030v1)

**作者:** Patrik P. Süli `[一作]` (Obuda University), Roland Hollós `[通讯]` (HUN-REN Centre for Agricultural Research)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Tabular` `Time Series`

本文提出了 Syxplain，一款面向表格数据的可解释方程发现开源 Web 应用，旨在应对符号回归通常需要专家配置、可能因错误原因产生拟合良好的方程、以及所得公式缺乏内在可解释性等挑战。该系统利用大语言模型智能体来配置并引导搜索过程，借助 PySR 与非线性动力学稀疏辨识（SINDy）在不接触已知真值公式的情况下提出候选方程；随后由数值代码对每个候选方程进行拟合，过滤掉与科学背景或文献（通过 LLM 网络检索或用户提供）相冲突的候选，并按交叉验证误差对其余候选排序；所推荐的方程会在留出集上进行评估，与噪声上限及已知方程进行比对，并由大语言模型结合文献引用给出解释。该系统支持本地运行或提交至 Slurm 高性能计算集群作业，提供 Web 界面和 REST API，并开放模型上下文协议（MCP）端点，使任何支持 MCP 的助手都能将其作为工具调用。作者通过合成涂装线数据、土壤化学数据和河流水温时间序列三个用例展示了 Syxplain 的工作流程，但摘要中未报告与基线方法的定量性能比较。

---

## 740. State-Space, Attention or Hybrid? PRIMA: A Family of Foundation Models for Protein-Protein Interactions

**arXiv ID:** 2612.31051 | [PDF](https://arxiv.org/pdf/2612.31051v1)

**作者:** Arturo Fiorellini-Bernardis `[一作]` (InstaDeep), Oliver Bent `[通讯]` (InstaDeep)

**关键词:** `Machine Learning` `Computational Efficiency` `Representation Learning` `Drug Discovery` `Protein Structure Prediction` `Transformer` `Large Language Model` `Sequential` `Biomedical Data` `Benchmark`

本工作研究了何种序列混合架构最适合用于蛋白质-蛋白质相互作用（PPI）建模，并指出当前多数蛋白质语言模型都是在单一序列而非相互作用序列对上训练的Transformer。作者提出了PRIMA——一族PPI基础模型，各变体之间仅在序列混合器上有所不同：双向状态空间层（PRIMA-M）、完整的FlashAttention（PRIMA-A），以及状态空间与注意力混合堆叠（PRIMA-H）。每个变体均以800万和1.5亿参数规模在两个阶段进行训练——先在单一序列上预训练，随后在PPI序列对上进行后训练——其中PRIMA-H还进一步扩展至6.5亿参数。评估对象包括ESM2、LC-PLM 740M以及PPI专用模型MINT 813M，评测使用了一个新构建的基准SKEMPI-R，该基准旨在暴露同源序列泄漏问题并考察召回能力。在800万参数规模下，各基准尚难以区分不同的混合器，但在1.5亿参数规模下则能够区分，且PRIMA-H可匹敌甚至超越参数量数倍于它的模型；在SKEMPI-R上，其Pearson相关系数达到0.451，与LC-PLM（0.453）相当，并优于ESM2 650M（0.382）和MINT（0.401）；在Gold Standard PPI上，它与MINT和PRIMA-M持平，仅被PRIMA-H 650M超越。将PRIMA-H扩展至6.5亿参数可获得更好的语言模型，但作为相互作用模型时收益递减，分析表明额外的容量主要被用于表征每条单独的链，而非相互作用本身。作者还强调，PRIMA-H无需位置编码（该性质此前仅在因果模型中得到证明），并具有显著的效率优势：在16,384个token时，PRIMA-H 150M编码一个复合物仅需74毫秒和0.8GB显存，而MINT需要10.5秒和78GB；对于65,536个token的输入，MINT在80GB GPU上会出现显存溢出，而PRIMA-H仍可处理，不过在约2,000个token以下时，状态空间堆叠并不具备速度优势。总体结论是，状态空间与注意力的混合堆叠能够以远小的模型规模和训练开销，产生达到专用模型水平的PPI表征。

---

## 741. Incoherent Feedback: Eliminating Residual-Stream Massive Activations in Orthogonalized Pretraining

**arXiv ID:** 2612.31016 | [PDF](https://arxiv.org/pdf/2612.31016v1)

**作者:** Peng Xu `[一作]` (Huawei), Jiacheng Sun `[通讯]` (Huawei)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

本文研究了在一个9B参数的混合专家（Mixture-of-Experts）Transformer中，即便所有主干矩阵均采用旋转等变的Muon进行训练，大规模激活值仍在单个末层残差坐标上持续存在的现象，并将该现象归因于一个涉及语言模型输出头的三环反馈回路：交叉熵校准沿隐状态均值方向注入一个token间共享的梯度，头部的AdamW优化器打破了旋转对称性，而共享坐标又将该轴反馈回主干网络。为切断这一回路，作者提出HadaSmooth——一种在最后一个归一化层与输出头之间施加的固定Kronecker Hadamard旋转，它不引入任何额外参数，训练开销可忽略不计，并且可以在代数上折叠进头部权重从而实现零开销推理。在9B规模的预训练实验中，HadaSmooth将末层top-1通道的能量降低了54倍，峰值幅度降低了8.5倍，同时与bf16的loss和零样本准确率相当（59.61% 对比 58.92%），并使整数型训练后量化的性能退化降低了最多25.4倍，若与Frozen-γ结合使用则可达29.6倍。

---

## 742. iPFN: Prior-Fitted Networks for Individualized and Average Causal Effect Estimation under Network Interference

**arXiv ID:** 2612.30997 | [PDF](https://arxiv.org/pdf/2612.30997v1)

**作者:** Chengdong Xu `[一作]` (Shanghai University of Finance and Economics), Ting Li `[通讯]` (Shanghai University of Finance and Economics)

**关键词:** `Machine Learning` `Meta Learning` `Graph Neural Network` `Graph` `Tabular`

本文研究了在存在网络干扰情形下估计个体因果效应与平均因果效应的难题，即个体的结果取决于网络中他人所被分配的处理。作者提出了iPFN（先验拟合网络），将贝叶斯因果推断与在模拟网络实验上的预训练相结合，使其能够将实验数据直接映射为因果效应。仅需对iPFN进行一次后验更新，即可获得每个个体的直接效应、溢出效应和总效应以及相应的总体平均值，无需在目标网络上进行重新训练或调参。本文给出了预测风险的理论分析，并刻画了个体预测优于统一估计的条件。大量实验表明，iPFN能够在多种网络结构和干扰机制下准确估计个体因果效应，展示了先验拟合网络在复杂网络实验中跨环境泛化的能力。

---

## 743. ProvMem: An Authority-to-Commit Monitor for Persistent-Memory LLM Agents

**arXiv ID:** 2612.31089 | [PDF](https://arxiv.org/pdf/2612.31089v1)

**作者:** Xu Zheng `[一作]` (Xidian University), Hui Li `[通讯]` (Xidian University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Large Language Model` `Agentic AI` `Text`

具备持久化记忆的大语言模型智能体在复用过往观察与摘要时面临双重挑战：仅有真实记录无法为特定操作、目标、载荷和执行上下文确立当前授权，而仅有当前授权又无法为提案的实质性变更提供正当理由。为解决这一问题，本文提出了 ProvMem——一个应用层监视器，它通过校验当前证据或借助可信解析器重建来源、核查精确的签发者密钥授权来授权完整操作，仅在提案完全一致或经规范化等价时自动执行，而对实质性变更则要求重新进行版本绑定的确认。一个隔离的执行器会在记录执行结果的 PostgreSQL 事务内，重新校验类型化的授权证书、快照、确认信息、随机数（nonce）与幂等键。在对 1,800 组终端匹配的产物对进行的事后审计中，启用恢复的 IFC 与 ProvMem 均能支持对精确操作、上下文、所校验快照及效果绑定的验证，但只有 ProvMem 的产物支持重建精确的签发者授权与完整的来源闭环。早期的重写规则产生了 2,100 次虽获授权但与提案不兼容的提交，而采用带版本绑定确认的规范化重写，在确定性测试套件中实现了零此类错误。冻结重放中全部 670 次良性 ProvMem 提交均携带了预期证书，确认绑定则在 4,200 个故障用例和 300 个对照用例上单独进行了测试，其中 654 个定向续延中仅有 27 个产生了语法有效的操作。作者指出，上述结果适用于合成领域、已注册工具、已记录的提供方配置以及应用层的可信计算基。

---

## 744. StyleRecall: Long-Term Appearance Consistency for Rendered Video Stylization

**arXiv ID:** 2612.31079 | [PDF](https://arxiv.org/pdf/2612.31079v1)

**作者:** Liangzhen Fei `[一作]` (University of Science and Technology of China), Juyong Zhang `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Retrieval` `Computational Efficiency` `Transformer` `Retrieval-Augmented Generation` `Diffusion model` `Image` `Video`

视频风格化方法在内容重新出现在生成器的时序上下文窗口之外时，往往会产生不一致的色彩与纹理，这需要在历史视角中恢复相关细节，同时排除无关内容。StyleRecall 通过源观测定位重复出现的内容，并从早期输出中检索其风格化外观，从而解决这一长期外观一致性问题。该方法采用场景引导的检索策略，将静态表面的几何对应关系与动态物体的材质外观匹配相结合，并辅以从源 RGB 帧进行的图像引导检索，其中每个分支都会选取互补的历史视角并保留局部相关的图像块。召回融合注意力（Recall Fusion Attention, RFA）机制将这些跨视角的外观参考整合起来以引导生成，而已生成的输出又会成为新的历史，从而将外观复用扩展到当前活跃时序上下文之外。在静态重访和动态物体重现上的实验表明，该方法在已见风格和未见风格上均提升了一致性：在未见风格上，StyleRecall 相比经过适配的 TeleStyle，在精确重访（Exact Revisit）和对齐重访（Aligned Revisit）的 PSNR 上分别提升了 13.3 dB 和 5.0 dB；同时，紧凑的图像块参考相比使用完整历史帧，降低了 DiT 的计算开销。

---

## 745. ExecWorld: Sim-Ready World Modeling from Embodied Videos via Task-Execution Feedback

**arXiv ID:** 2612.31059 | [PDF](https://arxiv.org/pdf/2612.31059v1)

**作者:** Zikai Wang `[一作]` (Harbin Institute of Technology), Wangmeng Zuo `[通讯]` (Harbin Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Generation` `Data Synthesis` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `World Model` `Vision Language Model` `Video` `Multimodality` `Benchmark`

多模态大语言模型智能体在通过代码合成从具身操作视频构建可用于仿真的世界方面展现出潜力，但现有方法依赖视觉检查、缺乏依据的自我评估或粗粒度的执行信号，难以验证相互耦合的建模假设并定位错误来源。为解决这一问题，本文提出了ExecWorld——一个通过"执行—反馈—修正"迭代循环来闭合优化回路的智能体框架：它在仿真环境中同时运行演示任务与探测任务，从视觉一致性、物理有效性和任务约束三个层面提取结构化、可量化的反馈，并利用这种多层次证据识别失败原因，进而对世界表示及其关联策略进行有针对性的修正。在Video2World基准上的实验表明，ExecWorld取得了68.14的最先进V2WScore，优于现有的自动化智能体基线方法，并在物理有效性和复杂操作成功率方面获得了显著提升。

---

## 746. Open-Vocabulary Oriented Object Detection in Remote Sensing Imagery via Consistency-Guided Incomplete Annotation Handling

**arXiv ID:** 2612.31071 | [PDF](https://arxiv.org/pdf/2612.31071v1)

**作者:** Linxia Ji `[一作]` (Wuhan University), Hong Xie `[通讯]` (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Data-Centric Learning` `Representation Learning` `Transformer` `Vision Language Model` `Prompt Engineering` `Contrastive Learning` `Image` `Text` `Multimodality`

本文研究了遥感影像中开放词汇定向目标检测所面临的挑战：多源联合训练受限于标注格式、图像尺寸与类别术语的异质性，受限于不完整标注因未标注目标而产生的冲突监督，以及受限于跨模态对齐粒度不足而难以实现细粒度类别判别。作者提出Geo-DINO，其中包含三种机制：一是统一的数据组织与训练策略，将选择性水平框到定向框的转换、类别提示扩展以及动态分辨率与动态批处理相结合，在保留空间细节的同时实现高效联合训练；二是一种一致性引导的缺失标注处理策略，无需辅助教师模型，利用跨层预测一致性在线挖掘疑似未标注目标并抑制错误的负样本监督，同时通过跨轮次稳定性过滤将这些候选目标转化为补充标注用于自训练；三是短语级视觉—语义对齐机制，将监督信号从局部词元提升至整体类别短语层面，并在推理阶段融合词元得分与短语得分进行重排序。在11个遥感数据集上的实验表明，Geo-DINO相较于现有开放词汇目标检测方法取得了极具竞争力的精度，在四个未见数据集上的零样本评估进一步验证了其泛化能力。代码与模型已公开发布。

---

## 747. DARTCache: Dual-Stage Temporal Reuse Planning for Efficient Inversion-Based Editing

**arXiv ID:** 2612.31063 | [PDF](https://arxiv.org/pdf/2612.31063v1)

**作者:** Yiming Liu `[一作]` (Tsinghua University), Guiguang Ding `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Image Translation` `Optimization` `Convolutional Neural Network` `Transformer` `Diffusion model` `Rectified Flow` `Ordinary Differential Equation` `Image`

基于反演的图像编辑需要在反演阶段和去噪阶段进行多次模型评估，导致推理计算开销高昂；免训练缓存虽可降低该开销，但若将缓存策略独立地应用于各阶段，则仍有两个问题悬而未决：如何在各阶段内部安排预测刷新位置，以及如何在各阶段之间分配共享的计算预算。DARTCache 通过单一基于轨迹的代理目标对这两项决策进行联合规划，引入了时间变化暴露度（Temporal Variation Exposure，TVE）以量化各刷新位置之间的累积预测变化，其中二次型 TVE 目标可促进暴露度均衡的刷新位置安排，并指导各阶段的预算分配。该框架从小规模校准集上的完整计算轨迹中估计时间变化曲线，并构建固定的刷新调度方案，无需候选级重放或在线调度搜索。在 RF-Inversion 和 OT-RF 上，DARTCache 分别实现了 2.80 倍和 2.67 倍的端到端加速，相对于完整推理输出的全图 LPIPS 分别为 0.107 和 0.137，相较于所评估的加速基线取得了更优的效率—保真度权衡。在基于 U-Net 的 MasaCtrl 和 EDICT 上的进一步实验支持了该规划框架可适用于基于 FLUX 的编辑流水线之外的场景。

---

## 748. Challenging the Limits of Reliable CNN Classification for a Hidden Long-Range Order

**arXiv ID:** 2612.31014 | [PDF](https://arxiv.org/pdf/2612.31014v1)

**作者:** Patrick Falk `[一作]` (German Aerospace Center), Michael Andreas Klatt `[通讯]` (German Aerospace Center)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Convolutional Neural Network` `Image` `Benchmark` `Physics Related`

本研究聚焦于超均匀材料给卷积神经网络（CNN）带来的挑战：这类材料兼具短程无序与隐藏的长程有序，其密度涨落被抑制的方式与完美晶体相似。作者证明，CNN对局部感受野的依赖会形成一种归纳偏置，使其无法检测那些并未表现为局部结构变化的全局关联：当让一个普通CNN去区分真正超均匀与近乎超均匀的颗粒分散体系时，随着局部差异消失，其准确率退化到随机水平，这表明网络是依据与超均匀性无关的特征作出判断的——这是一种捷径学习，而非真正意义上的随机猜测。为克服这一局限，作者实现了一种轻量的基于傅里叶变换的网络，它显式地刻画长程行为，因此即便结构差异被缩减到单像素级别，仍能保持接近上限的准确率。这些发现凸显了对于具有隐藏全局有序性的材料而言，可靠分类的关键在于优先考虑谱表示而非模型复杂度，同时在习得的AI权重与物理规律之间建立了直接联系，并为微结构材料及更广泛领域的可解释人工智能提供了基准。

---

## 749. A Competitive Mean Absolute Error Does Not Demonstrate Localization: Control Protocol and Benchmarks for Sensor-Agnostic Underwater Acoustic Localization With Prior-Data Fitted Networks

**arXiv ID:** 2612.31029 | [PDF](https://arxiv.org/pdf/2612.31029v1)

**作者:** Fernando Fernández Salvador `[一作]` (Universidad Politécnica de Madrid), Gerhard Neumann `[通讯]` (Karlsruhe Institute of Technology)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Data-Centric Learning` `Recurrent Neural Network` `Transformer` `Audio` `Sequential` `Benchmark`

本文关注这样一个问题：在模拟水声定位基准上取得具有竞争力的平均绝对误差（MAE），并不必然说明模型真正在依据声学信号进行定位，因为诸如识别训练阶段见过的声源轨迹或对轨迹进行外推等捷径都能给出相近的误差值。作者展示了两个模型，其MAE仅相差11%，但内在机制却截然相反：将声学信号替换为噪声会使第一个模型的误差增大24倍，而第二个模型的误差保持不变；相反，打乱上下文顺序会使第二个模型的误差增大十倍，而第一个模型不受影响。为区分此类模型，作者提出了一套控制协议，包括用于检验训练后模型是否真正利用其声学特征及上下文顺序的输入端控制，以及一种数据端控制——在剔除重复轨迹后重新训练模型；此外还提出两个基准，为每个部署场景提供各自独立的轨迹，并分别留出（隐藏）一个因素，即水听器阵列布局和传播环境。将该协议应用于带与不带空间前端（使模型对水听器的数量与顺序不敏感）的神经过程（Neural Processes）后发现：在相同数据上训练的循环模型在没有空间前端时会忽略声学信息，而在有前端时则会加以利用；而采用相同前端的先验数据拟合网络（PFN）能够利用声学信息，并泛化到未见过的部署场景与环境。PFN的误差与最强的循环模型相当，但并不依赖上下文的顺序：破坏该顺序会使循环模型的误差增大六倍以上，而PFN的误差保持不变。

---

## 750. Better Approximation algorithms for the Unit-supply Generalized Bin Covering Problem

**arXiv ID:** 2612.30992 | [PDF](https://arxiv.org/pdf/2612.30992v1)

**作者:** Guochuan Zhang `[一作]` (Zhejiang University), Yifan Zhao `[通讯]` (Zhejiang University)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究了单位供给广义装箱覆盖问题（Unit-supply Generalized Bin Covering Problem）：给定一组箱子类型（每种类型具有一个容量和一个收益）和一组物品（每个物品具有一个尺寸），任务是将每个物品分配至多一个箱子，使得容量被其所分配物品完全覆盖的那些箱子的总收益最大化，且每种箱子类型仅可使用一次。此前该问题已知的最佳近似比为 1/5。作者针对任意常数 ε > 0 给出了一个 (1/2 − ε)-近似算法，该结果在 P ≠ NP 的假设下几乎匹配了已知的 (1/2 + ε) 不可近似下界，从而显著改进了先前的近似比。此外，他们还给出了一个渐近多项式时间近似格式（APTAS），其加性损失为最大箱子收益的 O(ε⁻³) 倍。

---

## 751. From Episodic to Continual Robot-Use Agents for Long-Horizon Mobile Manipulation

**arXiv ID:** 2612.31068 | [PDF](https://arxiv.org/pdf/2612.31068v1)

**作者:** Chenxin Ma `[一作]` (Beihang University), Ziyuan Jiao `[通讯]` (Beihang University)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Agentic AI` `Large Language Model` `Multimodality` `Sequential`

本文研究了传统机器人使用智能体（RUA）以片段式、回合制方式运行的问题——即智能体推理与连续感知、异步执行和持久物理状态相脱节——这导致决策开销过大、物理移动冗余，并且在顺序移动操作任务在线到达且缺乏未来目标先验知识时出现跨任务失效。为在不修改底层模型或机器人执行器的情况下从片段式RUA过渡到持续式RUA，作者提出了一种持久化智能体-机器人运行时系统，该系统在共享世界状态之上集成了共享空间访问、由智能体主导的主动协调以及有证据支撑的记忆机制，从而实现交互连续性与持久经验复用。在三个场景中各顺序发布八个任务的评估下，与常规工具使用方式相比，该运行时将任务完成率从91.7%提升至99.2%，同时减少智能体响应62.3%、降低token消耗77.9%、缩短物理移动距离27.5%。在全新会话重置条件下，该记忆后端达到95.0%的完成率，优于经过适配的3D-Mem（85.0%）和DovSG（87.5%）后端，同时将移动距离减少25.3%–25.8%、token消耗减少27.2%–36.1%；文中还报告了在HabitatGS上进行多目标终身导航的初步迁移结果。

---

## 752. WebSfM: photogrammetry in a browser tab

**arXiv ID:** 2612.31255 | [PDF](https://arxiv.org/pdf/2612.31255v1)

**作者:** Felix Dahle `[一作]` `[通讯]`, Felix Dahle

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Computational Efficiency` `Simultaneous Localization and Mapping` `Image` `Point Cloud` `Mesh` `Benchmark`

WebSfM 是一个完全在网页浏览器内运行的开源摄影测量处理流程，无需安装桌面软件，也无需将影像上传至外部服务器，即可从照片生成带地理参考的稠密点云、数字高程模型、正射影像和纹理网格。其计算内核以 Rust 编写，编译为 WebAssembly，并在并行 Web Worker 中执行，通过 WebGPU 调用 GPU 以加速处理。作者在相同的机器和相同的影像上，将 WebSfM 与 COLMAP、Agisoft Metashape 和 OpenDroneMap 进行了基准对比，评估时以激光扫描得到的地面真值、RTK 相机位置、实测检查点、机载激光雷达数据以及扫描历史胶片上的地面控制点作为参考。在 ETH3D 基准数据集上，WebSfM 的相机误差最多比 Metashape 大 0.8 毫米，但小于 COLMAP，且多次运行结果的可重复性在 0.02 毫米以内；在稠密点云方面，WebSfM 在低纹理的室内场景中优于 Metashape，但在大多数开阔的室外场景中略逊于后者。在默认配置下，WebSfM 完成整个无人机影像区块处理流程的速度快于 Metashape 和 OpenDroneMap，尽管其生成的网格更小、正射影像分辨率更粗，并且它能在单个浏览器标签页中成功处理 1,940 张照片。论文还阐述了为将完整的摄影测量流程纳入浏览器资源限制之中所面临的架构约束及相关设计决策。

---

## 753. Learned wait predictions at battery swap stations: online updating helps riders while nightly retraining harms them

**arXiv ID:** 2612.31238 | [PDF](https://arxiv.org/pdf/2612.31238v1)

**作者:** Toan Thang Nguyen `[一作]` (Hanoi University of Science and Technology), Doanh Nguyen-Ngoc `[通讯]` (VinUniversity)

**关键词:** `Multiagent Systems` `Optimization` `Recommendation System` `Time Series` `Sequential`

本文研究了河内市电动摩托车换电站如何通过从骑手真实体验中学习预测等待时间，从而更好地服务骑手，旨在解决柜体显示延迟导致骑手集体清空被显示为满仓的换电柜这一问题。作者在一个片区路网基础上构建了骑手与换电柜的智能体模型，其中一款应用程序根据延迟的显示信息预测等待时间，并引导每位骑手前往"行驶时间＋预测等待时间"最小的换电柜。他们比较了共享预测器的两种更新策略：每次访问后进行在线更新，与仅利用前一天数据进行夜间重训练。在线更新的预测器消除了显示延迟带来的成本，且小型神经网络的性能优于现有的基于计数的方法。然而，仅基于前一天数据进行夜间重训练会引发一个两天为周期的振荡，即每隔一天骑手的成本就高于完全不提供信息的情形——即便在延迟显示并未造成损害的负载水平下也是如此；而将每次夜间拟合结果与先前模型进行融合即可消除该振荡。在过载条件下，只有神经网络预测器保持稳定，且当约有一半骑手使用应用程序时，应用用户获益最大。

---

## 754. Coverage Illusion: Measuring Android TLS Instrumentation Gaps

**arXiv ID:** 2612.31216 | [PDF](https://arxiv.org/pdf/2612.31216v1)

**作者:** Abhinav Saxena `[一作]` (University of Calgary), Joel Reardon `[通讯]` (University of Calgary)

**关键词:** `Cryptography and Security` `Safty and Privacy`

本文研究了 Android 平台上 TLS 流量监测所面临的挑战：与桌面浏览器和 iOS 强制使用单一可审查 TLS 栈不同，Android 应用可以任意捆绑第三方 TLS 库。作者批判性地考察了三种主流的 TLS 流量监测方法，指出其局限性与盲区，进而设计了 Advaita——一种基于 eBPF 的新型 TLS 流量监测框架，其性能显著优于现有方法。借助 Advaita，研究者在已知会规避分析的应用（TikTok、Instagram、Snapchat）以及依赖第三方组件的应用中发现了现有方法的盲区。与次优方法相比，Advaita 检测到的接收用户流量的组织数量至少多出 35%，检测到接收个人可识别信息的组织数量多出 27%。作者还记录了包括字节跳动、Meta 和谷歌在内的组织普遍存在的、可能违反 Google Play 强制性开发者政策的行为，其中 35 项此类违规仅由 Advaita 检测到，且似乎已触及平台可据此下架应用的规定。研究结果表明，依赖现有监测方法的隐私审计低估了 Android 上数据收集的范围，这对政策执行具有直接影响。

---

## 755. jina-embeddings-v5.1-omni: Improving Embeddings Across Tasks and Modalities

**arXiv ID:** 2612.31221 | [PDF](https://arxiv.org/pdf/2612.31221v1)

**作者:** Florian Hönicke `[一作]` (Jina by Elastic), Han Xiao `[通讯]` (Jina by Elastic)

**关键词:** `Computation and Language` `Retrieval` `Classification` `Representation Learning` `Knowledge Distillation` `Computational Efficiency` `Compression` `Transformer` `Contrastive Learning` `Vision Language Model` `Image` `Video` `Text` `Audio` `Multimodality` `Benchmark`

本文提出了 jina-embeddings-v5.1-omni-nano（0.95B 参数）与 jina-embeddings-v5.1-omni-small（1.56B）两个全模态嵌入模型，能够处理文本、图像、文档、视频和音频。这两个模型是在 jina-embeddings-v5-omni 的基础上通过分阶段继续训练得到的：训练不再局限于仅训练模态投影层，而是在视觉与音频编码器中引入 LoRA 适配器，并对文本任务 LoRA 进行调整，同时采用文档选择性自蒸馏以保持视觉文档检索能力，并使用有监督的、以标签为锚点的对比损失来提升分类性能。此外，多模态训练数据在规模和多样性上也得到了扩展。在涵盖文本、图像、音频、视频及混合模态的五个基准（MTEB Multilingual v2、MIEB、MAEB、MVEB 和 MMEB-V3）上的评测表明，相对于 v5-omni，nano 模型的五基准平均分提升了 5.3 分，small 模型提升了 3.3 分，其中视频模态的提升幅度最大（分别提升 12.0 和 8.4），同时多语言文本与视觉文档检索性能得以保持。任务适配器可以被合并，从而保留与 v5-omni 完全一致的模型架构，且所得嵌入支持 Matryoshka 截断和低比特量化。

---

## 756. Hidden Transform Reuse as a Risk Factor for Multi-Exposure Face Template Linkage

**arXiv ID:** 2612.31185 | [PDF](https://arxiv.org/pdf/2612.31185v1)

**作者:** Luigi Colluto `[一作]` (University of Southern Denmark), Sani M. Abdullahi `[通讯]` (University of Southern Denmark)

**关键词:** `Computer Vision and Pattern Recognition` `Safty and Privacy` `Adversarial Attack` `Image`

尽管可取消人脸模板通常是在孤立条件下进行评估的，本研究则考察当攻击者使用来自同一变换池的成对样本进行训练时，在同一个体的多条记录之间复用隐藏变换是否会增加多曝光人脸模板关联的风险。作者在 MOBIO 和 SCface 数据集上评估了 IoM-GRP 与 PolyProtect 两种保护机制，在三种场景下测试了一次至十次的曝光：全新密钥、共享密钥以及重复使用的变换池。在 672 个训练得到的端点上，全部八组预先设定的"四元素池"比较均显示，随着曝光次数增加，关联性能显著提升；而全部 56 个全新密钥端点的表现则始终与随机水平相当。在 MOBIO 和 FEI 上使用独立生成的变换池所进行的补充实验，以及在 MOBIO、FEI、LFW 和 SCface 上开展的探索性 BioHash 实验表明，该关联效应因数据集和保护机制而异，且值得注意的是，增大变换池规模并不总能降低关联风险。作者还提出了一种密钥作用域复用界作为无需数据的指标，以协助在安全审计中识别潜在的实现缺陷，同时指出全新密钥配置的实用性以及真实部署中关联风险的实际程度仍有待进一步研究。

---

## 757. Converging Evidence for AI's Role in Reshaping Empirical Research Practices

**arXiv ID:** 2612.31175 | [PDF](https://arxiv.org/pdf/2612.31175v1)

**作者:** Manuel Tonneau `[一作]` (Hasso Plattner Institute, University of Potsdam), Paul Röttger `[通讯]` (Hasso Plattner Institute, University of Potsdam)

**关键词:** `Computers and Society` `AI Code Assistant` `Large Language Model` `Agentic AI` `Text`

科学家们越来越依赖AI智能体来撰写论文手稿和代码，但这些智能体在多大程度上影响了研究者规划研究和分析数据的方式仍不明确。为考察这一问题，作者将一项覆盖2022至2026年语料库的观察性分析（包含三大预印本服务器上的140万篇预印本以及超过50万份同行评审意见）与两项实验（由AI智能体分析数据并评审科学论文）结合起来。他们发现，到2026年，预印本中关于预注册（preregistration）的声明以及对若干统计方法的提及大幅增加，其中包括用于多重比较检验的Holm校正；这些做法在带有AI使用痕迹的预印本中更为常见，并且在实验中也受到AI智能体的青睐——在回答相同研究问题、使用相同数据时，AI智能体比原作者更频繁地报告这些做法。许多此类做法在同行评审报告中也大幅增加，尤其是在被标记为AI生成文本的评审报告中，这些做法常常被鼓励或称赞。统计检验的增加伴随着研究者在统计检验的报告、应用和解释方式上的改善，但随着预注册声明激增，这些计划却更少被公开获取、独立存档或在结果公开之前记录下来，从而削弱了防范选择性报告这一关键保障机制。作者得出结论：对AI智能体日益增长的依赖正在重塑科学实践，既通过科学家所采用的方法产生直接影响，也通过他们作为同行评审者所推荐的方法产生间接影响，这可能强化严谨性的某些方面而弱化另一些方面；作者强调，需要在这些AI偏爱的做法成为科学规范之前对其加以审视。

---

## 758. Villanova-2B: European Open Multilingual and Multimodal Language Models

**arXiv ID:** 2612.31152 | [PDF](https://arxiv.org/pdf/2612.31152v1)

**作者:** Stefano Simonazzi `[一作]` (Villanova.ai), Andrea Zugarini `[通讯]` (Villanova.ai)

**关键词:** `Computation and Language` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Vision Language Model` `Text` `Image` `Multimodality` `Benchmark`

本工作针对大型语言模型开发中欧洲语言代表性不足的问题——现有开发多以英语为中心且往往采用封闭系统——提出了 Villanova-2B，这是一个涵盖英语、德语、法语、意大利语和西班牙语，并同时覆盖文本与视觉-语言理解的开放模型系列。其开发流程包括：一个 24 亿参数的基础模型，在 4.4 万亿个词元上经过三个顺序阶段预训练而成；一个指令模型，通过在精心筛选的、包含 170 万条指令-响应对的多语言混合数据上进行监督微调得到；以及一个视觉-语言模型，采用两阶段的 LLaVA 式训练方案，涵盖通用与文档视觉问答、图表理解、图像描述以及多语言视觉指令遵循。贯穿所有阶段的一个核心设计考量是许可证合规性：作者对训练数据进行审查，并在必要时重新生成数据，以排除由条款禁止将其用于预训练的专有模型所生成的内容，仅依赖许可宽松的开放权重模型，从而使所有发布的检查点均适用于研究和商业用途。作者报告称，Villanova-2B-Base-2603 在同等规模的开放模型中取得了最高的多语言基准平均分，Villanova-2B-2603 在所有完全开放的模型中处于领先地位，而 Villanova-2B-VL-2603 是这一规模上首个经过欧洲许可证审查的视觉-语言模型。所有架构选择、训练策略、基准评测结果及相应检查点均已发布，以支持社区的透明复用与适配。

---

## 759. PolyClone: Probe-Anchored Multi-Domain Model Extraction

**arXiv ID:** 2612.31139 | [PDF](https://arxiv.org/pdf/2612.31139v1)

**作者:** Jeonghyun Lee `[一作]` (National Security Research Institute), Seungjin Ryu `[通讯]` (National Security Research Institute)

**关键词:** `Computation and Language` `Knowledge Distillation` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

现有的模型抽取研究通常一次只针对单一领域，无法刻画现实中攻击者试图复制大语言模型跨多领域综合能力这一威胁场景。作者提出了 PolyClone，据称为首个能在统一查询预算下覆盖多个领域的大语言模型抽取方法。在一种贴近现实的威胁模型下，攻击者对每个领域仅掌握少量领域内输入（称为探针），其余查询均来自公开的领域外查询池；PolyClone 采用由查询选择规则和训练方法构成的框架。该选择规则使所有领域能够共同挑选出一组与各自探针相似的公共池查询，从而确保多个领域共同需要的查询只需购买一次，且不会遗漏任何领域；而训练过程则通过对少量探针进行重放，防止学生模型过拟合其标签。在 14 个领域和三种学生模型上的评估表明，PolyClone 将与学生模型教师模型 GPT-4o-mini 的一致性从 0.544 提升至 0.654，其增益是在相同预算下普通微调的 1.8 倍，并且超过此前最佳抽取方法的 4 倍。

---

## 760. External Knowledge Augmented Anomaly Detection

**arXiv ID:** 2612.31122 | [PDF](https://arxiv.org/pdf/2612.31122v1)

**作者:** Ryan Berry `[一作]` (University of Massachusetts Dartmouth), Donghui Yan `[通讯]` (University of Massachusetts Dartmouth)

**关键词:** `Machine Learning` `Anomaly Detection`

本文针对异常检测所面临的挑战——尤其是随着数据规模和复杂度的增长而带来的难题——提出了一种考察数据点局部性而非试图学习底层数据分布的方法。作者提出了一种基于随机投影森林的方法，能够高效地学习数据点的局部邻域以用于异常检测。一项关键贡献在于将外部知识融入检测过程，作者指出这在现有文献中往往是缺失的。他们讨论了多种形式的外部知识：长期运行系统中历史上已检测出的异常样本、从外部数据源拼接而来的附加特征，以及反映概率取值范围的元知识特征。实验表明，这些额外形式的外部信息能够显著提升异常检测性能。

---

## 761. CulturalSynth: Bridging the WEIRD Gap for More Equitable Cross-Cultural Opinion Predictions

**arXiv ID:** 2612.31127 | [PDF](https://arxiv.org/pdf/2612.31127v1)

**作者:** Haijiang Liu `[一作]` (Wuhan University of Science and Technology), Jinguang Gu `[通讯]` (Wuhan University of Science and Technology)

**关键词:** `Artificial Intelligence` `Data Synthesis` `Knowledge Distillation` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Chain-of-Thought` `Text` `Benchmark`

本文关注大语言模型在非WEIRD（西方、受过教育、工业化、富裕、民主）国家的人类意见分布预测上表现不佳的问题，并将这一差距归因于缺乏可验证的文化根基以及缺乏将语境与预测相连接的连贯推理依据。作者提出CulturalSynth——一个知识与推理相耦合的系统，它将外部知识蒸馏为八个具有社会学依据的文化视角，并生成经偏好过滤的思维链推理依据。作者发布了CulturalSynth-WVS数据集，包含15,040个具有文化根基的国家—问题配对，覆盖65个国家，并附有事后生成的推理依据，以支持可复现的跨文化社会模拟。在CulturalSynth-WVS上微调的模型在《世界价值观调查》上取得了1-Jensen-Shannon散度与地球移动距离（推土机距离）超过30%的相对改善，同时最坏情形下的跨聚类离散度（表现最好与最差国家聚类之间的性能差距）降低了32%，并在霍夫斯泰德价值观调查模块（VSM）上观察到可迁移的性能提升。稳健性检验显示，文化/公平因素在1-JSD上仍带来+0.09至+0.13的残余贡献，证实所提出的流程能够在基线性能之外贡献可测量的公平价值。

---

## 762. Capacity-Cost Duality for General Channels in Continuous Time Under Temporally Non-Uniform Maximum-Cost Constraints

**arXiv ID:** 2612.31155 | [PDF](https://arxiv.org/pdf/2612.31155v1)

**作者:** Maximilian Gehri `[一作]` (Technische Universität Darmstadt), Heinz Koeppl `[通讯]` (Technische Universität Darmstadt)

**关键词:** `Information Theory` `Optimization`

本文研究了代价约束的时间形式如何影响一般信道中速率-代价对的可达性以及容量-代价函数，这一问题在以往除以 Verdú 公式和 Han 公式所刻画的"时间均匀"情形之外尚未得到系统研究。作者将 ε-容量定理推广到渐近均匀代价约束和渐近代价约束，并推广到连续时间情形，表明在广义最大代价准则下随机化编码并不能提升容量。他们发现，代价约束的时间形式主要决定了哪些代价界是容许的，并且在均匀代价约束下，代价密集的初始阶段相较于渐近约束会提高容许性阈值。文中证明，以某一速率进行通信所需的最小代价是容量-代价函数的广义逆函数，相应最小代价定理可由基于输入分布对可达速率-代价对所作的等价刻画推导得出。此外，ε-容量可通过对每个码块时长分别优化信息分位数（而非在输入分布序列上优化）来获得，且信息分位数可给出关于最大速率与最小代价的一次性（one-shot）界。该工作为同时受时间和能量限制的通信系统（如生化信号传导中所遇到的情形）提供了理论基础。

---

## 763. State Lower Bounds for Population Protocols

**arXiv ID:** 2612.31162 | [PDF](https://arxiv.org/pdf/2612.31162v1)

**作者:** Gregor Bankhamer `[一作]` (Technische Universitat Berlin), Stefan Schmid `[通讯]` (Technische Universitat Berlin)

**关键词:** `Distributed, Parallel, and Cluster Computing`

本文提出了一种通用的下界证明技术，用于确定种群协议（population protocols）求解给定任务所需的最少状态数——在该模型中，n 个相同的智能体在（可能是对抗性的）调度器控制下成对地依次交互。该技术的思路是：对任意状态数不足的协议，构造一个交互调度序列，其由一个有限前缀后接一个包含所有可能交互对的无限循环组成，进而证明在该调度下种群要么无法达到稳定状态，要么产生错误输出。借助这一方法，本文首次针对弱公平调度器（要求所有交互都无限次发生）严格地推导出状态复杂度下界。将该技术应用于两个经典问题，作者得到了新的紧界：对于阈值问题，他们确立了 Ω(log k) 的下界（其中 k 为阈值），从而证明广为人知的倍增协议在渐近意义下是最优的；对于划分问题，他们给出了 2k−1 个状态的下界（其中 k 为划分数），从而证明简单的基于树的协议在 k 为 2 的幂时是精确最优的。该技术建立在 Czerner、Esparza 和 Leroux（Distributed Computing 2023）的工作之上，后者针对更弱的整体公平调度器首次给出了阈值问题 Ω(log log k) 的下界；而由于 Czerner 后来（DISC 2024）针对无穷多个 k 值给出了相匹配的协议，本文新的 Ω(log k) 下界首次揭示了两种标准对抗性调度器之间的分离。

---

## 764. Pólya Grammars

**arXiv ID:** 2612.31121 | [PDF](https://arxiv.org/pdf/2612.31121v1)

**作者:** Léon Bottou `[一作]` (Flatiron Institute), Yann Viegas `[通讯]` (École Normale Supérieure)

**关键词:** `Computation and Language` `Generation` `Text`

本文介绍了 Pólya 语法，这是一种随机过程，能够在给定上下文无关文法（CFG）所定义的语言中生成字符串，并且可以预测任何一致的概型上下文无关文法（PCFG）的输出。该构造的动机源于这样一个问题：在何种条件下，学习系统能够在无监督的情况下恢复出组合结构。作者对 Pólya 语法给出了形式化定义，并证明其以概率 1 终止，即其所有有限输出的概率之和为 1。该证明在技术上较为复杂，因为该过程的自我强化动态可能将其推入临界状态，或任意接近奇异状态。关于 Pólya 语法的更多应用将留待后续论文讨论。

---

## 765. Beyond DeepLOB: Novel Deep Learning Architectures for Mid-Price Prediction of Limit Order Book

**arXiv ID:** 2612.31148 | [PDF](https://arxiv.org/pdf/2612.31148v1)

**作者:** Sreraman Muralidharan `[一作]` `[通讯]` (Wells Fargo), Sreraman Muralidharan (Wells Fargo)

**关键词:** `Machine Learning` `Classification` `Convolutional Neural Network` `Recurrent Neural Network` `Transformer` `Time Series` `Sequential` `Finance Related`

本文研究了基于限价订单簿（LOB）数据预测中价短期变动的问题，并指出了广泛使用的DeepLOB架构的若干局限：缺乏对价格信息与成交量信息的分别归一化、未对瞬时市场状态进行显式条件建模，以及依赖非注意力机制的时间聚合方式。针对上述每一项不足，本文提出了三种新颖架构：价格-成交量分离式LOB（PVSLOB），将价格、成交量及其衍生特征划分为相互独立的流，并对各流分别进行归一化；波动率门控LOB（VGLOB），通过逐特征线性调制，使学习到的表示以买卖价差和订单簿失衡度为条件；稀疏注意力LOB（SAL），在DeepLOB主干网络与其循环层之间引入稀疏自注意力。所有模型均在FI-2010数据集上按统一协议进行评估，采用七个交易日用于训练、三天用于测试，预测区间分别为10、50和100个事件，并使用三个随机种子。作者报告称，在100个事件的预测区间上，PVSLOB取得了最高的Macro-F1分数92.41 ± 0.12，而DeepLOB基线为89.18 ± 0.94；VGLOB则在10个事件的预测区间上取得了最大的提升。

---

## 766. Procedural 3D Alien Skeleton Design and an Exploratory Evolutionary Game-Theory Model

**arXiv ID:** 2612.31115 | [PDF](https://arxiv.org/pdf/2612.31115v1)

**作者:** Ismail Kazmi `[一作]` (Teesside University), The Anh Han `[通讯]` (Teesside University)

**关键词:** `Emerging Technologies` `Generation` `Optimization` `Mesh`

本文提出了一个由两部分组成的原型系统：一个用于生成和操控多样化三维生物骨骼的程序化建模工具，以及一个独立的演化博弈论（EGT）模型，用于在用户自定义的环境中模拟对资源的竞争。该程序化工具为艺术家提供了一种交互式的生物设计探索与修改方式，减少了手动建模每一处身体特征的必要；而演化博弈论模型则展示了在一个简化的生存情境中如何表现竞争与资源消耗。作者明确指出，演化博弈论模型并不用于验证所生成生物在生物学或功能上的合理性。本文描述了该原型系统，报告了初步的反馈与结果，并讨论了其局限性及未来的研究方向。

---

## 767. When Privacy Notices Matter: Investigating the Impact of Timing and Frequency on the Salience of iOS App Privacy Notices

**arXiv ID:** 2612.31129 | [PDF](https://arxiv.org/pdf/2612.31129v1)

**作者:** Jialiang Yan `[一作]` (University of Alberta), Bailey Kacsmar `[通讯]` (University of Alberta)

**关键词:** `Human-Computer Interaction` `Safty and Privacy`

本研究考察了iOS应用隐私通知的呈现时机与呈现频次如何影响其对用户的显著性，旨在回应一个尚未得到充分探讨的问题：在应用商店中隐私营养标签已始终可见的移动应用生态系统中，隐私信息究竟应在何时呈现。研究者开展了一项组间设计的在线模拟研究，被试为283名美国iPhone用户，采用高保真的可交互动画网页应用，完整复现了从安装到使用iOS应用的全过程。被试分别体验了九种呈现时机条件之一，随后被要求回忆向其展示的隐私通知中的信息。结果表明，应用商店和开发者应在用户使用应用核心功能之前提供隐私营养标签，因为在所测试的时机中该时机最具优势。此外，定性分析提示隐私通知的呈现次数应多于一次但不超过两次，因为仅呈现一次容易被忽视或忽略，而超过两次则可能使用户感到厌烦和沮丧。这些发现为应用商店和开发者设计更具显著性的隐私通知提供了参考。

---

## 768. The Query Complexity of Point Placement on the Line

**arXiv ID:** 2612.31112 | [PDF](https://arxiv.org/pdf/2612.31112v1)

**作者:** Nikhil S. Mande `[一作]` (University of Liverpool), Anish Mukherjee `[通讯]` (University of Liverpool)

**关键词:** `Computational Geometry` `Optimization` `Computational Efficiency`

本文研究直线上的点放置问题：算法需通过查询点对距离，在平移和反射的意义下重构 n 个互异的带标号点，并特别追问当所有点对必须预先选定（即非自适应查询）时多少次查询才足够——这是 Damaschke 于 2003 年提出的问题。二十多年来，已知的最好界为 4n/3 的下界与 8n/5 的上界，且二者均只在忽略加性常数的意义下成立。作者彻底弥合了这一差距（包括加性常数），证明对任意 n ≥ 3，在非自适应设定下恰好需要且只需 ⌈3(n−1)/2⌉ 次查询。他们进一步表明，任何恰好能确定两个极端标号的非自适应查询集合都足以重构整个点放置。对于完全自适应的确定性算法，Chin、Leung、Sung 与 Yiu（WABI 2007）给出的当时最优上界 5n/4 + O(√n) 被改进为 11n/9 + O(1)，同时建立了最坏情况下 ⌈(9n−4)/8⌉ 次查询的新下界；这是首个排除 n + o(n) 次确定性查询（即使允许任意多轮）的下界。

---

## 769. LARVAE: Lightweight Aligned Residual Variational Autoencoders

**arXiv ID:** 2612.31244 | [PDF](https://arxiv.org/pdf/2612.31244v1)

**作者:** Levon Papikyan `[一作]` (Yale University), John Lafferty `[通讯]` (Yale University)

**关键词:** `Computation and Language` `Generation` `Explainability and Interpretability` `Representation Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Auto Encoder` `Text`

大语言模型的隐藏状态编码了丰富的语义与风格属性，而这些属性在单一的激活空间中深度交织。本文提出了LARVAE框架，用于分离并控制诸如主题和语言等可解释的文档属性：该方法在冻结的Qwen2.5骨干模型上附加轻量级的LoRA适配器来微调一个冻结的预训练大语言模型，该骨干模型同时充当编码器和以前缀为条件的解码器。其关键机制在于，该方法并非将完整的适配后隐藏状态与外部参考分布对齐，而是对齐残差——即适配模型与基础模型隐藏状态之间的差值——从而更有效地解耦特定属性。作为一项案例研究，作者证明LARVAE在英文文档上训练时能够将主题信息与语言信息分离，从而在面向四种未见过的语言时实现零样本跨语言主题迁移。此外，对齐后的潜在表示可驱动仅用英文训练的解码器，在仅由目标语言中一个简短提示引导的情况下，生成四种从未训练过的语言中的切题文本。

---

## 770. SURE-AI: Single-pass Uncertainty Estimation for Reliable Edge AI Accelerators

**arXiv ID:** 2612.31236 | [PDF](https://arxiv.org/pdf/2612.31236v1)

**作者:** Shanmukha Mangadahalli Siddaramu `[一作]` (Karlsruhe Institute of Technology), Mehdi B. Tahoori `[通讯]` (Karlsruhe Institute of Technology)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Convolutional Neural Network` `Image`

边缘AI系统既需要高效的推理，又需要可靠的不确定性量化，然而现有的贝叶斯方法通常需要多次推理或模型集成，难以适用于实时安全关键的边缘部署场景。本工作提出了SURE-AI，一种硬件感知的量化框架，用于单次前向传播的不确定性估计，其构建于多支柱自旋轨道矩磁随机存取存储器（MRAM）存内计算（CiM）加速器之上。该方法通过Kronecker分解因子（KFAC）拉普拉斯近似估计最后一层权重的不确定性，并借助线性化预测推断推导预测不确定性，同时将网络权重与KFAC因子量化为考虑工艺和电压诱导电导变化的电导状态。在搭载ARM主处理器的CiM边缘系统上的评估表明，该框架在器件波动下仍能保持稳定的不确定性校准，其不确定性质量与深度集成（Deep Ensembles）相当，同时在ResNet-56上将面积-延迟-能耗积相比蒙特卡洛Dropout降低了14.6倍，相比深度集成降低了9.1倍。

---

## 771. LLM as a Privacy Agent: Investigating Interdependent Privacy Decisions

**arXiv ID:** 2612.31206 | [PDF](https://arxiv.org/pdf/2612.31206v1)

**作者:** Wesley H. Kwan `[一作]` (Arizona State University), Rakibul Hasan `[通讯]` (Arizona State University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

大型语言模型正日益被提议作为代表其所有者做出数据共享决策的隐私代理，然而在许多现实情境中，个体的隐私不仅受自身决策影响，还受到他人数据共享行为的制约——这种情形被称为相互依存的隐私（IDP）。本研究考察了大语言模型在相互依存隐私情境与非相互依存隐私情境下是否做出不同的隐私决策，情境因素如何影响这些决策，以及人格设定提示能否使大语言模型代理的决策与其委托人（即其所代表的人）的偏好相一致。作者构建了1,620个描述现实数据共享情境的情景短 vignette，为相互依存与非相互依存条件设置了配对样本，并系统性地变换情境因素，在基线条件下以及四种代表不同他人隐私态度的人格设定下，评估了四个开放权重、经过指令微调的大语言模型。结果表明，大语言模型总体上是隐私保守的，并对情境因素表现出细致入微的理解，这一点通过对这些因素及其交互作用如何影响决策的全面分析得以体现。这些发现有助于理解大语言模型的决策过程，以及如何利用人格设定提示将其决策引导至更接近用户的隐私偏好。

---

## 772. Paper2ALE: Synthesizing Verifiable Long-Horizon Agents' Last Exam-Style Tasks from Research Papers

**arXiv ID:** 2612.31191 | [PDF](https://arxiv.org/pdf/2612.31191v1)

**作者:** Ruihua Luo `[一作]` (Chinese University of Hong Kong), Jie Xu `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Artificial Intelligence` `Data Synthesis` `Optimization` `AI Code Assistant` `Large Language Model` `Agentic AI` `Text` `Benchmark`

Paper2ALE旨在解决Agents' Last Exam（ALE）这一基准测试的可扩展性瓶颈——该基准通过可验证结果来评估AI智能体在真实、专家级工作流上的表现，但其任务构建依赖人类专家。所提出的系统采用多步骤、多轮次的方法复现实验，从而从研究论文、代码和数据中自动生成可验证的长时程科学任务：利用执行日志诊断失败原因，借助已验证的中间结果对失败步骤进行修复与重试，并在此基础上构建面向具体任务的验证器，依据复现证据评估数值准确性与方案合规性。在源自九篇数值方法与优化领域论文的24个工作流中，Paper2ALE生成的任务有18个直接通过专家审核，而独立的"三取最优"合成基线仅有13个通过，另有四个任务经小幅修改后通过。在每项任务仅进行一次尝试（rollout）的评估条件下，五个前沿智能体系统中的最佳者仅通过了22项任务中的10项，由此揭示出三种关键的科学性失败模式：方案违规、上游误差传播以及推理与执行之间的不一致。

---

## 773. Scheduling Independent Tasks on a Platform only Supplied by Solar Panels and a Battery

**arXiv ID:** 2612.31181 | [PDF](https://arxiv.org/pdf/2612.31181v1)

**作者:** Vincent Fagnon `[一作]` (Universite Marie et Louis Pasteur), Veronika Rehn-Sonigo `[通讯]` (Universite Marie et Louis Pasteur)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文研究了在仅由太阳能板和电池供电的同型机器上对独立任务进行非抢占式调度的问题，目标是最小化完成所有任务所需的昼/夜阶段数。在没有电池的情况下，该问题可归约为装箱问题（Bin Packing），因为每个任务必须在当天结束前完成；电池将一天的剩余能量存储下来以放松这一约束，可被视为一种资源增广（resource augmentation），并将算法与无电池情形的最优解进行比较。作者针对一般电池情形给出了一个混合整数线性规划模型，并绘制了以电池容量、电池效率和机器数量为参数的复杂性图谱。他们证明，当电池存在损耗时，无论电池容量多大，电池在最坏情况下都不会带来任何收益：除非 P=NP，否则在单台机器上没有任何多项式时间算法能达到低于 3/2 的绝对近似比，在固定数量且不少于两台机器的情形下没有多项式时间算法能达到低于 2 的绝对近似比，而这两个界恰好可由一个简单忽略电池的算法达到。相反，当电池无损耗时，作者提出了一个利用大容量电池的贪心最优算法；并且对于容量为昼夜长度固定比例的任意情形，他们给出的多项式时间算法相对于无电池最优解的近似比可以任意接近 1。

---

## 774. Same Explanations, Opposite Effects: How Data Construction Shapes WebPRM Judgment

**arXiv ID:** 2612.31173 | [PDF](https://arxiv.org/pdf/2612.31173v1)

**作者:** Dingyang Lin `[一作]` (Northeastern University), Jingbo Zhu `[通讯]` (Northeastern University)

**关键词:** `Machine Learning` `Data-Centric Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Chain-of-Thought` `Text` `Benchmark`

网页过程奖励模型（WebPRM）利用候选动作及其推理依据来引导网页智能体的决策，但当被偏好动作与被拒绝动作的解释是在不同条件下生成时，推理依据的措辞可能会无意中泄露训练标签。作者证明，在保持动作、标签和可用解释不变的情况下，仅改变推理依据来源与标签的配对方式，就会从根本上改变相同的测试解释对判断是有帮助还是有害。为研究这一问题，他们提出了WebContrast基准，包含来自130个网站的500个页面，每个页面设有两个需要做出相反选择的目标；并提出PreAct方法，在不访问标签的前提下，从相同的执行前信息重建两个候选动作的训练推理依据。在双随机种子对比中，用PreAct推理依据替换原始训练推理依据后，添加固定测试解释所带来的准确率提升在Qwen3-8B上增加了5.60个百分点，在Llama-3.1-8B-Instruct上增加了18.75个百分点。此外，当使用智能体自身生成的推理依据时，PreAct能够带来更成功的WebShop闭环任务完成，但使用原始Collection推理依据进行评估时，仍是有利于在原始数据上训练的模型，这表明PreAct的收益取决于推理阶段所使用的推理依据来源。

---

## 775. Frequencies Rank, Probabilities Allocate: Calibrated Draft Trees for Drafter-Free Speculative Decoding

**arXiv ID:** 2612.31111 | [PDF](https://arxiv.org/pdf/2612.31111v1)

**作者:** Chenyu Wang `[一作]` (Shanghai Institute of Microsystem and Information Technology, Chinese Academy of Sciences), Min Tu `[通讯]` (Shanghai Institute of Microsystem and Information Technology, Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `AI Code Assistant` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了无草稿模型推测解码（drafter-free speculative decoding）中草稿预算分配失当的问题：基于 n-gram 的频率虽能正确地对来自提示词、已有输出或数据存储的候选续写进行排序，却仍可能将草稿预算在树的各个分支间分配不当。作者证明，对边分数施加一个连续且严格单调递增的映射能在所有树上保持最优优先分配，当且仅当该映射为幂映射；并进一步表明，即便兄弟节点间的排序完全正确，期望被接受的草稿 token 数仍可能损失 K 倍，而沿根路径上的条件接受概率误差决定了这一损失的上界。为纠正跨来源、跨深度的校准偏差，作者提出了 CalTree-LR——一个仅含 29 个参数的模型，它利用检索特征与请求局部特征预测接受概率，并通过对目标模型输出的无标注重放进行训练。该模型展现出较强的可迁移性：将基于 Qwen2.5-7B 训练的打分器原样应用于另外四个目标模型时，相对目标模型专用拟合的收益变化仅为 -0.2 至 +0.2 个点，且在聊天数据上拟合的打分器可迁移到代码任务。在五个参数量从 1.5B 到 32B 的目标模型上、在所有测试预算下，CalTree-LR 在 Spec-Bench 上每次验证所生成的 token 数比 SSSD 多 2.6–6.5%，在复制密集型代码编辑任务上多 4.5–24.5%。在主要的 SGLang 测试中，CalTree-LR 在 24 组配对的 Spec-Bench 运行中有 23 组优于 SSSD（每种负载快 0.5–3.1%），并且在代码编辑的所有运行中比 SSSD 快 2.4–4.5%、比调优后的折扣方案快 1.2–3.1%。不过作者也指出了若干边界条件：按预算逐一调优的来源与深度折扣方案在 HumanEval 上仅能保留 CalTree-LR 收益的中位数 28%、在 CanItEdit 上为 18%，而在 Spec-Bench 上为 37%，并在 20 个设置中最多 5 个上落后于 SSSD；对检索到的兄弟节点概率进行归一化虽能保持排序，但会损失 1.3–5.0 个点；在 Spec-Bench 上，相对于以原生代价构树的折扣方案，CalTree-LR 的吞吐量变化为 -0.3% 至 +1.4%。此外，完整工作负载下的输出并不总是与自回归解码逐 token 一致。

---

## 776. Decision Certificates Without a Shared Snapshot: Budgeted Evidence Planning for Tool-Using Agents

**arXiv ID:** 2612.31172 | [PDF](https://arxiv.org/pdf/2612.31172v1)

**作者:** K. Bhargavi `[一作]` (Anantha Lakshmi Institute of Sciences), Muralidhar Kurni `[通讯]` (Anantha Lakshmi Institute of Sciences)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Agentic AI` `Tabular` `Benchmark`

在不同时间读取相互独立的系统、且仅能获取聚合层面数据的工具使用型智能体，必须判定还应申请哪些附加计数，以及在现有证据不足以支撑结论时如何作出裁决。作者针对匹配名册上的阈值规则提出了一种证书（certificate），并设计了一个在固定观测预算下运行的证据规划器，利用两道局部修订围栏（local revision fence）来界定每个数据源的观测窗口。一个动态规划算法可计算出验证者在乐观地细化所选分组计数时所能获得的最强界；若连这些乐观界都无法确定阈值，智能体便放弃裁决，且不会损失区间验证者在相同预算内本可给出的裁决。在6,435个采购场景和县政重放场景中，将该停止规则加入贪婪观测策略后，其在每一项任务上都保留了原有裁决；在预算为四次观测时，该规则使采购场景中的额外分组请求减少了26.8%，县政重放场景中减少了37.9%，且所有给出的裁决均与参考结果一致。受控的PostgreSQL与SQLite测试装置表明，仅凭全源级和所申请分组的回执即可对两项决策进行独立核验；作者已公开该规划器、重放测试装置和验证器。

---

## 777. Précis: Data-Plane Monitoring of Prefix-Level Performance Problems

**arXiv ID:** 2612.31159 | [PDF](https://arxiv.org/pdf/2612.31159v1)

**作者:** Yufei Zheng `[一作]` (University of Massachusetts Amherst), Jennifer Rexford `[通讯]` (Princeton University)

**关键词:** `Networking and Internet Architecture` `Anomaly Detection` `Computational Efficiency` `Time Series`

本文研究了在线速条件下识别流内（intra-flow）性能问题——如路径变更、乱序、抖动、瞬时丢包和时延尖峰——所面临的挑战：若要实现精确诊断，直观上需要为所有流维护逐流状态，但交换机的内存容量和带宽资源极为受限。作者观察到一个关键现象：共享同一IP前缀的流往往共享其转发路径的部分区段，因此即使端到端路径因ECMP或多路径路由而出现分歧，这些流仍倾向于经历相同的异常。基于这一洞见，作者设计了紧凑的数据平面草图（sketch），以逐前缀为单位对流进行采样，并对呈现异常特征的任意前缀进行标记；该框架以逐流属性及跟踪该属性所需的少量状态作为参数化配置，作者据此实例化了三种属性：路径变更、乱序投递和抖动，它们涵盖了运营商最为关注的常见流内异常，并依赖TCP实现——不过该框架同样适用于任何其属性定义状态可在明文中观测且能被简洁维护的传输层协议。基于骨干网追踪数据的实验表明，该方法在使用不足1 MB内存的情况下可识别出78%–96%的问题前缀；交换机与SmartNIC原型则表明，该设计可适配商用可编程流水线，且引入的处理开销可忽略不计。

---

## 778. Certified Taps: Private White-Box Monitoring for Agentic Supply Chains

**arXiv ID:** 2612.31144 | [PDF](https://arxiv.org/pdf/2612.31144v1)

**作者:** Mark Chen `[一作]` (Stanford University), Ari Juels `[通讯]` (Cornell Tech)

**关键词:** `Cryptography and Security` `Agentic AI`

前沿机器学习实验室日益依赖白盒监控机制，通过内省模型内部状态来实现运行时安全干预，但在多供应商智能体供应链中部署此类机制面临挑战，因为组件供应商未必能提供诚实、未被篡改的访问。因此，面向智能体供应链的安全机制大多是黑盒式的，无法感知来自第三方组件的内部状态。本文提出了认证探针（certified taps，CTs），这是一类新型白盒监控机制，可由智能体或模型供应商安全地向下游依赖用户开放，以促进智能体组件的安全组合。CTs 为依赖用户提供证据，证明底层监控机制已经过第三方评估，且该评估协议无法被作弊的智能体供应商所颠覆；同时证明智能体及其 CT 在运行时未被篡改或修改，并在此过程中通过不向依赖用户泄露任何关于智能体或模型内部的直接信息来保障智能体的机密性。作者给出了一个从任意白盒监控机制构造 CTs 的简洁通用框架，在密码学安全模型中证明了其安全性，并利用可信执行环境（TEEs）通过实验验证了该框架的实用性。

---

## 779. FlashTransducer: Memory-Efficient RNN-T with IO Awareness

**arXiv ID:** 2612.31146 | [PDF](https://arxiv.org/pdf/2612.31146v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Recurrent Neural Network` `Audio` `Sequential`

Transducer 模型被广泛用于流式和低延迟自动语音识别（ASR），但其内存开销极大，原因在于联合网络（joint network）需要在 T×U 对齐网格的每个单元上物化隐藏激活值和词表 logits，所需内存为 O(BTU(V+H))，在典型规模下可达数十 GB，而且对这些 logits 的操作（如 LogSumExp 和 logit 梯度计算）也受内存带宽限制。为解决这一问题，作者提出了 FlashTransducer——一系列精确的、IO 感知的融合内核，用于 RNN-T 联合网络与 logits 归一化，其利用了损失函数的动态规划在每个网格单元上仅消耗三个标量这一事实。深度融合变体将联合网络、LogSumExp 和 logit 选择计算在单个内核中完成，以额外 33% 的 GEMM 浮点运算量（源于反向传播的重计算）为代价，将联合网络的内存占用降至 O(BTU)；而浅层融合变体仅将受内存带宽限制的操作融合到相邻的 GEMM 中，不增加任何额外浮点运算量，原子操作流量也可忽略不计。浅层融合变体的联合网络与损失计算速度比 NVIDIA Apex 快达 18%，并且当结合内存感知的批次切分（将联合网络内存占用与批大小解耦）时，它能在内存使用减少 33–48% 的情况下达到与全批次 Apex 训练相当的吞吐量。

---

## 780. Evidence-Guided Scientific Agents for Molecular Photophysics

**arXiv ID:** 2612.31142 | [PDF](https://arxiv.org/pdf/2612.31142v1)

**作者:** Kuo-cheng Wu `[一作]` (Shenzhen Loop Area Institute), Zhihui Wang `[通讯]` (Dalian University of Technology)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Drug Discovery` `Transformer` `Large Language Model` `Agentic AI` `Text` `Graph` `Benchmark`

大语言模型智能体正日益被用于解释分子行为，但对其评估通常只关注预测结果是否与参考答案一致，而非其支撑证据是否可靠。本文在分子光物理领域考察了这一差距：该领域中多种机制往往共存，某一结构基序可使某种机制显得合理，却不足以确立该机制。为此，作者提出了PhotoMechBench，这是一个包含120个人工核验案例的基准，其中系统仅接收一个SMILES字符串，须对11个机制族中的三个进行排序，并为每一排序给出证据支撑；机制还原度依据来源文献标注进行评分，证据支撑度则采用机制专用评分准则（MechRubric）评估，二者通过ES-nDCG@3联合衡量。作者发现，在该基准上，化学专用模型与工具增强型大语言模型均未能稳定优于直接推理。为弥补这一差距，他们提出MechCAL——一个以规划器为核心的多智能体循环框架，可识别证据缺口、收集结构与计算证据，并对每项论断进行审计。在三种骨干模型上，MechCAL相较直接推理将ES-nDCG@3提升40.4%–77.8%，将Recall@3提升31.1%–44.4%。

---

## 781. A near-linear $(1+ε)$-approximation for MVC in Congest

**arXiv ID:** 2612.31242 | [PDF](https://arxiv.org/pdf/2612.31242v1)

**作者:** Keren Censor-Hillel `[一作]` `[通讯]` (Technion), Keren Censor-Hillel (Technion)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

在分布式 Congest 模型中求解最小顶点覆盖问题，已知精确解需要 $\tilde{\Omega}(n^2)$ 轮，而当时已存在 achieving 2-近似比的快速算法。对于严格小于 2 的常数近似比，是否仍需近乎二次的轮数尚不明确。本文给出了一种确定性 $(1+\varepsilon)$-近似算法，用于在 Congest 模型中求解最小顶点覆盖问题，其运行时间为 $O(n\log(n)/\varepsilon)$ 轮，从而对任意介于 1 和 2 之间的常数近似比突破了近乎二次的轮数壁垒。

---

## 782. Content or Position? How Task Sharing Changes State Tracking Inside Language Models

**arXiv ID:** 2612.31118 | [PDF](https://arxiv.org/pdf/2612.31118v1)

**作者:** Xin Zhang `[一作]` (Texas Tech University), Victor S. Sheng `[通讯]` (Texas Tech University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Text`

本文研究了在共享某一事实的分组的、成组问题上训练的语言模型，究竟是依赖该事实的内容，还是依赖其在训练中的位置表征；这一区分之所以重要，是因为依赖位置表征的模型仍然能够正确回答普通的测试问题，但当该事实被移到其他位置时就会出错。作者固定了一个询问"谁持有某物"的目标问题，并改变关于该物体与关于另一物体的辅助问题之间的比例，在保持持有关系语义不变的同时，测量在每一层替换该表征会如何改变目标问题的答案。他们在理论上证明，相同的预测、损失和训练梯度可以与这些位置效应的相反变化同时并存，并推导出这些效应如何随训练方案而变化。实验在两个状态追踪任务上训练了来自四个模型系列的七个预训练语言模型，所有训练后的模型都能正确回答目标问题，但它们读取该事实的位置和层次却朝着各模型特有的方向发生变化。当训练数据始终将事实置于某一位置且所有辅助问题都围绕它提问时，大多数模型会依赖该位置，并在事实被写在别处时更容易出错，这表明训练中的任务选择会在内部计算中产生可检验的变化。

---

## 783. Self-Encoding Interactive-Handshake Languages on Single-Tape Universal Nondeterministic Machines

**arXiv ID:** 2612.31130 | [PDF](https://arxiv.org/pdf/2612.31130v1)

**作者:** David Serena `[一作]` `[通讯]` (Nueva), David Serena (Nueva)

**关键词:** `Computational Complexity` `Computational Efficiency`

本文构造并分析了一族参数化的自编码交互式握手语言，记为 L^{δ,j}_{η,K}，及其对称差 Δ^{(j)}_{η,K}；在两种架构体制下——固定的 ρ=2 设定，以及 ρ(ℓ)=ℓ^η 的放缩体制——二者均可由单带通用非确定性图灵机在"拒绝目标恒定（stationary spin-to-reject）"的设定下判定。作者证明了五个无条件结果。第一，他们建立了一个具体的单带重叠实现，具备精确的 t-隔离、原地 SDMC 折半、零失败的未极小化 Kleene 自编码、格式 B 的 Huffman 转移奇偶性，以及锁步的 B_STICKY 加平衡 XOR 判定（均在 NP 内）。第二，他们证明了参数 (δ,j) 上精确的 16 原子布尔独立性，以及 Run-Swap 对合二分。第三，他们证明了这些语言的无锁、多对数时间、对数空间位可计算的拟线性 NP-完全性，以及其对称差的 DP-完全性。第四，他们实现了 Williams 的 2*cos(π/7)（约 1.8019）确定性时间-空间下界向这些语言的无损迁移，以及 4^{1/3}（约 1.5874）非确定性下界向对称差的迁移；当 s<1 时，这些条件可越过相对化、代数化和自然证明障碍。第五，一项元复杂性局限审计分离出关于判定器一侧的开放压缩假设（star_k），该假设与 P 对 NP 问题一样仍未解决。

---

## 784. Recognizable Picture Languages Are Closed under Iterated Horizontal and Vertical Concatenation

**arXiv ID:** 2612.31190 | [PDF](https://arxiv.org/pdf/2612.31190v1)

**作者:** Stefano Crespi Reghizzi `[一作]` (Politecnico di Milano), Pierluigi San Pietro `[通讯]` (Politecnico di Milano)

**关键词:** `Formal Languages and Automata Theory` `Graph`

可识别图形语言通过平铺系统将正则词语语言推广到二维，长期以来存在一个未解决的问题：它们在水平与垂直迭代连接（C-闭包）下是否封闭。本文通过建立图形语言理论与可切（guillotine，即刀切式）矩形分割理论之间的联系，正面解决了这一开放问题。作者将利用无环通道图刻画可切矩形分割的方法加以推广，以处理含有四向交叉点的矩形分割，证明了可切性等价于通道图存在无环消解。他们进一步借助平面性对偶与局部可检验的装饰，证明无环有向网格图的语言是可识别的。随后，一种固定的局部分块构造将矩形分割的通道图与有向网格图联系起来，从而确立了可切平面布局图形的可识别性。通过两种平面布局表示之间的对应关系以及一个已有的归约，作者最终得出结论：每个可识别图形语言的 C-闭包本身仍是可识别的。

---

## 785. Connected tree decomposition(s): Parameterized complexity and algorithmic applications

**arXiv ID:** 2612.31179 | [PDF](https://arxiv.org/pdf/2612.31179v1)

**作者:** Dibyayan Chakraborty `[一作]` (University of Leeds), Prafullkumar Tale `[通讯]` (Indian Institute of Science Education and Research Pune)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

本文研究了树宽的三种连通性约束变体的参数化复杂性：袋连通树宽、弱连通树宽和前缀连通树宽。作者证明，当以最优宽度、路径宽度和反馈顶点集大小作为联合参数时，计算袋连通树宽和弱连通树宽均为W[1]-困难的，这使得它们成为目前已知的仅有的既是W[1]-困难可计算又存在XP时间最优算法的树宽变体。在正面结果方面，本文针对以最优宽度为参数的弱连通树宽提出了一个FPT的4-近似算法，与袋连通树宽可在FPT时间内高效实现O(bctw)-近似这一已知结果形成互补。本文进一步证明，GEODETIC SET问题关于袋连通树宽（进而关于弱连通树宽）存在FPT算法，该结果推广了文献中的两个已有算法，并意味着GEODETIC SET在树宽加双曲性参数下是FPT的，其中双曲性是衡量图在结构和度量两个层面与树的接近程度的指标。相比之下，已知GEODETIC SET即使在具有常数前缀连通路径宽的图上仍然是NP完全的，甚至在区间图上也是NP完全的，这凸显了连通性约束在决定问题可处理性方面的重要性。

---

## 786. SFRUNet: Stream Function Reconstruction U-Net for Efficient Tool Path Planning on B-spline Surfaces

**arXiv ID:** 2612.31167 | [PDF](https://arxiv.org/pdf/2612.31167v1)

**作者:** Ying-Shi Li `[一作]` (Dalian University of Technology), Chong-Jun Li `[通讯]` (Dalian University of Technology)

**关键词:** `Graphics` `Computational Efficiency` `Optimization` `Convolutional Neural Network`

本文研究了基于矢量场的流函数重构在数控加工刀轨高效生成中的应用问题，传统方法将该问题建模为泛函能量极小化模型并借助数值算法求解，往往较为耗时。作者提出了SFRUNet，一种端到端的流函数重构U-Net网络，作为智能代理模型用于在B样条曲面上生成全局边界贴合的刀轨。该方法利用设计曲面与流函数两者的张量积B样条表示，由U-Net学习曲面控制网格张量与对应流函数控制系数矩阵之间的映射关系。为训练和验证模型，作者构建了一个涵盖多种类型B样条曲面及其对应流函数的完备B样条曲面数据集。作者报告称，SFRUNet能够在毫秒级时间内完成流函数重构，同时保持刀轨精度与加工效率，实验结果验证了所提方法的有效性。

---

## 787. Easy Scaling with Batched Transformers

**arXiv ID:** 2612.31170 | [PDF](https://arxiv.org/pdf/2612.31170v1)

**作者:** Yuhang Zhou `[一作]` (Meta AI), Chong Wang `[通讯]` (Meta AI)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

训练大语言模型通常需要通过一系列较小规模的模型来拟合缩放定律以降低风险，这一过程计算开销巨大且并不总是可靠。本文提出了批量化Transformer（batched transformers）架构，该架构并行运行多条窄Transformer通道（lane），每条通道拥有独立权重，并在每个子层之后使用一个可学习的双随机矩阵对各通道的残差流进行混合，从而在模型规模之外引入了通道数量作为第二个缩放维度。由于减少通道数量即可得到一个计算成本极低、同时保留目标通道形状的可缩放切片，作者只需在目标通道规模下测量损失并外推一个跨通道比率。作者证明，损失在参数规模和通道数量两个维度上均可预测，学习率可跨通道数量迁移，且小规模切片能够对大规模训练进行预测和监控。在一项预注册实验中，在45亿非嵌入参数规模下，一个双通道切片在仅消耗目标训练计算量2.4%（另有14%可复用的校准开销）的情况下，将最终损失预测误差控制在1.3毫纳特以内（68%置信区间）。此外，在匹配非嵌入参数量和训练token数的条件下，16通道模型在7600万至45亿参数范围内与稠密基线相当或更优。

---

## 788. Designing JEPAs for Control: Spectral Geometry and Controllable Affine Dynamics

**arXiv ID:** 2612.31136 | [PDF](https://arxiv.org/pdf/2612.31136v1)

**作者:** Avirup Das `[一作]` (University of Manchester), Samuel Kaski `[通讯]` (University of Manchester)

**关键词:** `Artificial Intelligence` `Representation Learning` `Robotic Intelligence` `Optimization` `World Model` `Contrastive Learning` `Image`

本文研究了所学表征的几何结构以及由此诱导的潜在动力学结构如何影响联合嵌入预测架构（JEPA）世界模型对控制任务的适用性。作者采用关系型Dirichlet目标来塑造所学表征空间的几何结构，并在纳入软抗坍缩正则化的解析VICReg公式框架内，推导出一个依赖于特征间隙的界，用以刻画在联合预测训练下由关系定义的低频谱子空间的稳定性。他们进一步阐明了局部坐标条件数与高阶导数如何影响诱导动力学的曲率以及可达仿射逼近误差。为解决潜在空间中的可控性问题，本文刻画了一类在正交基变换下存在Brunovský实现形式的仿射动力学，该类动力学在保证Kalman可控性的同时保持潜在距离与坐标条件数不变。受控的几何实验与视觉控制评估表明，训练关系与动力学参数化的选择会影响几何保真度、有限时域控制能力以及闭环规划性能，从而为基于所学视觉坐标的几何感知世界模型提供了理论洞见与实证依据。

---

## 789. A VLM and SAM 3 Pipeline for the VistaQA Zero-Shot Grounding Challenge

**arXiv ID:** 2612.31126 | [PDF](https://arxiv.org/pdf/2612.31126v1)

**作者:** Beomjin Ahn `[一作]` `[通讯]` (Samsung Research), Beomjin Ahn (Samsung Research)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Object Detection` `Transformer` `Large Language Model` `Vision Language Model` `Prompt Engineering` `Image` `Text` `Multimodality` `Benchmark`

本文介绍了一个提交至 VLM4RWD 研讨会举办的 VistaQA 零样本定位挑战赛的系统，该任务要求在回答自由形式视觉问题的同时，对支撑每个答案的像素进行分割，评测采用 GROVE 指标，即对每个样本的答案正确性与掩码质量取几何平均，从而使两个维度互不补偿。该系统仅通过一次对 Gemini 4 Argon 的推理调用，完成问题前提校验、答案生成以及对答案所指证据的框选；随后由 SAM 3 将这些框转换为实例掩码，当判定问题前提为假时，系统返回空掩码集合。在 1,157 个 VistaQA 样本上，该系统在 epsilon = 0.1 时取得 80.61 的 GROVE 得分，大幅超越已发表最强基线的 45.53，并在该基准所使用的全部三个评测档位上均排名第一。

---

## 790. CLASP: Elastic Shape Clustering of Closed Curves

**arXiv ID:** 2612.31135 | [PDF](https://arxiv.org/pdf/2612.31135v1)

**作者:** Samuel V. Singh `[一作]` `[通讯]` (Trinity College Dublin), Samuel V. Singh (Trinity College Dublin)

**关键词:** `Machine Learning` `Classification` `Optimization` `Representation Learning` `Biomedical Data` `Time Series` `Electrocardiogram`

本文提出了CLASP，一个用于闭合曲线聚类分析的统一框架。闭合曲线是一类描绘环路并回归起点的函数型数据，常见于向量心图、心脏影像和肺功能测定等应用领域。该框架的主要特色包括：一种环境空间中的高斯-牛顿回缩（retraction）映射，可将数据投影至闭合流形，并证明其格拉姆矩阵（Gram矩阵）具有一致良好的条件数；一种基于快速傅里叶变换的种子搜索方法，可以证明，当其搜索宽度界于弹性增益（elastic gain）时，候选集合必然包含最优起始点，而代价仅为穷举搜索的一小部分；以及一种可证明具有不变性的幅值-相位分解，可将曲线的几何形状与其时间（相位）信息分离。此外，一个组合式聚类层整合九个标准特征通道，并通过两条互补的加权一致性路径在无标签条件下进行融合，最终借助固定的默认超参数将其仲裁为单一划分。作者证明了基于该回缩映射构造的、尊重闭合结构的解码器所具备的通用逼近性质，以及闭合流形的邻近光滑性（proximal smoothness），并通过在模拟设计、形状轮廓基准数据集和临床闭环数据集上的大量实验验证了该框架的有效性。

---

## 791. From Vague to Precise: Natural Language Policy Disambiguation via Schema-Grounded Exploration

**arXiv ID:** 2612.31243 | [PDF](https://arxiv.org/pdf/2612.31243v1)

**作者:** Wanyu Du `[一作]` (AWS AI Labs), Min Bai `[通讯]` (AWS AI Labs)

**关键词:** `Computation and Language` `Data Synthesis` `Explainability and Interpretability` `Large Language Model` `Text` `Benchmark`

本文研究了自然语言策略编写系统中的歧义性问题——此类系统将自然语言策略转换为领域特定语言以实现自动化执行，而诸如"拒绝大额退款"这样的表述会使"大额"等关键术语存在多种合理解释（例如"金额 > 10,000美元"与"金额 > 每日最大额度"），并导致不同的执行结果。现有系统要么固定采用单一翻译，从而可能偏离用户意图；要么直接拒绝输入而不提供可操作的反馈。作者提出了一个两阶段消歧系统：首先检测存在歧义的策略，随后生成基于模式（schema）约束的候选解释，以引导用户明确其真实意图。为评估该方法，作者提出了一套歧义分类体系以及一个基于模式的数据生成框架，合成了一个包含2,000条策略的基准数据集。实证实验将所提出的系统与两种对应现有系统行为的基线进行了比较：最优猜测式翻译与直接拒绝。结果表明，最优猜测式翻译会悄然误译44.3%的歧义陈述，而直接拒绝虽然安全但会拒掉其中几乎所有陈述；所提出的系统将误译率降至12.1%，并为84.3%的歧义陈述恢复了用户意图对应的解释，其净任务效用达到0.74，优于最优猜测式翻译的0.53和直接拒绝的0.56。

---

## 792. Contact Compensates for Occlusion: Adapting Pose Trackers with Contacts

**arXiv ID:** 2612.31204 | [PDF](https://arxiv.org/pdf/2612.31204v1)

**作者:** Irmak Guzey `[一作]` (New York University), Homanga Bharadhwaj `[通讯]` (Amazon)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Object Tracking` `Image` `Multimodality`

本工作研究了手物交互过程中因手部遮挡而导致的6D物体位姿跟踪失效问题，提出了Contact CO.方法，该方法对FoundationPose进行微调，在手部位姿已知时利用三维接触信息作为强位姿线索。该方法将三维接触点表示为一个额外的输入通道，与跟踪器的RGB-D裁剪图像对齐，并引入接触损失，使预测的物体表面与这些接触点对齐；训练所用的接触信息源自现有动作捕捉数据集中手与物体的几何关系，无需额外采集触觉数据。在留出的动作捕捉数据上，Contact CO.在重度遮挡片段中取得了34.3%的ADD<0.1d召回率，显著优于在相同数据上微调的纯视觉跟踪器（17.5%）和预训练的FoundationPose（3.5%），同时在遮挡较轻的情况下与纯视觉跟踪器性能相当。该模型还能泛化到未见过的物体和未见过的数据集，并且同一模型也被应用于使用Wuji手套和Meta Quest3头显采集的真实触觉输入。

---

## 793. Discovery of Adversarial Endgame Chess Positions

**arXiv ID:** 2612.31237 | [PDF](https://arxiv.org/pdf/2612.31237v1)

**作者:** Jonathan Rosenthal `[一作]` (Purdue University), Z. Berkay Celik `[通讯]` (Purdue University)

**关键词:** `Artificial Intelligence` `Adversarial Attack` `Optimization` `Data-Centric Learning` `Reinforcement Learning` `Sequential`

现代象棋引擎被广泛视为真值预言机（ground-truth oracle），但在特定的对抗性局面中，它们会走出改变博弈论结果的一步棋。本文以残局库（endgame tablebase）作为数学意义上的真值，研究此类错误的高效查询式发现与分析，并给出了对错误分布的数据驱动刻画，表明对抗性局面并非均匀分布，而是形成稠密的局部簇：对 Stockfish 而言，在已知错误邻域内找到对抗性局面的概率是基础发生率的 13 至 46 倍。这种聚类效应并非某一引擎、某一搜索范式或某一游戏的产物，它在蒙特卡洛树搜索下以及在其它游戏（国际跳棋与中国象棋）中同样存在。受这一结构的启发，作者提出了"基于局部探索的对抗性搜索"（Adversarial Search via Local Exploration，AS-LE），这是一种将全局探索与定向局部搜索相结合的混合采样算法，其发现的唯一对抗性局面数量是源自其他领域的组合搜索基线与学习式基线中最强者（取二者中较优者）的 1.65 至 4.1 倍。可迁移性分析表明，对抗性局面可在 Winter 与 Floyd 两个引擎之间轻松迁移，而评级最高的引擎 Stockfish 的错误则具有特异性；此外，发现此类错误并不需要残局库，也不需要任何强于被审计引擎的引擎，因为使用更大搜索预算、基于目标引擎自身给出的每步胜/和/负标签所构建的代理预言机，便能在可用的精度下保留大部分真实错误。最后，作者完成了从审计到修复的闭环：在 AS-LE 自身发现的局面上对 Winter 的评估网络进行微调后，该引擎被攻击的难度可度量地提高，AS-LE 针对修复后引擎所发现的局面数量减少了 16%–26%，且棋力未出现可度量的损失。

---

## 794. GFC: Geometry-First Corruption for Generative Imitation Learning

**arXiv ID:** 2612.31145 | [PDF](https://arxiv.org/pdf/2612.31145v1)

**作者:** Sheng Liu `[一作]` (Eastern Institute of Technology), Xiaocong Li `[通讯]` (Eastern Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Data-Centric Learning` `Diffusion model` `Stochastic Differential Equation` `Sequential` `Time Series`

面向机器人操作的生成式策略能够对具有高度表达力的动作分布进行建模，但标准的高斯扰动并未显式地考虑动作时域内的依赖关系。为解决这一问题，作者提出了"几何优先扰动"（Geometry-First Corruption, GFC）方法：它通过对一个刻画动作几何结构与时间耦合关系的轨迹级黎曼度量施加随机形变来生成带噪轨迹，并进一步利用针对结构化扰动的跨片段预测响应加以细化。在前向过程的每一步中，一个随机自伴场通过矩阵指数对度量进行形变，并由度量梯度流诱导轨迹运动，而无需额外抽取坐标噪声，从而将演示数据沿动作时域的几何结构与连续加噪步骤间的随机扰动联系起来。作者推导了关于轨迹运动和预测响应的逐路径界，并给出了逆向学习目标以及终端源分布的相应要求。在仿真环境和真实机器人上的实验表明，该方法能够提升轨迹质量与策略性能，使GFC成为一种随机几何式的生成建模途径——由学习到的数据结构本身来塑造扰动过程。

---

## 795. A scalable architecture for learning economic world models

**arXiv ID:** 2612.31123 | [PDF](https://arxiv.org/pdf/2612.31123v1)

**作者:** Arnau Quera-Bofarull `[一作]` (Macrocosm Inc.), J. Doyne Farmer `[通讯]` (Macrocosm Inc.)

**关键词:** `Artificial Intelligence` `Meta Learning` `Optimization` `World Model` `Time Series` `Finance Related`

尽管人工智能在其他领域取得了进展，过去五十年来宏观经济预测的准确性却停滞不前，本文旨在应对构建可随计算规模扩展的经济世界模型这一挑战。作者提出了一种由五个要素构成的架构：一个以共享语言编码关于经济实体及其相互作用之先验知识的本体；一个将该本体与现实世界测量数据相连接的感知层；一个包含市场出清算法、行为模型等构建模块的机制库；由库中要素组合而成的模拟器；以及在模拟数据上训练、用于推断隐藏状态并预测不同决策下结果的推理引擎。该架构还纳入了三种功能性反馈回路——控制回路、在给定模型族内改进模型的学习回路，以及引导并评估对结构模型修正进行计算搜索的元学习回路——从而将来自模拟经济体的学习与基于证据的更优模型搜索耦合起来。作者讨论了将该架构应用于电力市场的进展，并概述了该方法最终如何扩展以构建一个全面的全球经济模型。

---

## 796. Thaw: A Continuous-Time World for Cooperative AI Research

**arXiv ID:** 2612.31169 | [PDF](https://arxiv.org/pdf/2612.31169v1)

**作者:** Jeffrey Kent `[一作]`, Gerasimos Lampouras `[通讯]`

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Safty and Privacy` `Large Language Model` `Agentic AI` `World Model` `Benchmark`

现有的协作式人工智能环境要么在智能体进行思考决策时暂停整个世界，要么是为以固定速率行动的已训练策略而设计的，这使得决策成本与协作需求之间的交互作用在很大程度上未被研究，尤其是在涉及人类队友的情况下。为填补这一空白，作者提出了 Thaw——一个开源的、确定性的连续时间模拟世界，在其中一支科学家团队负责为偏远前哨站维持补给。该环境具有高度可配置性：由场景文件定义世界，由时钟模式控制每个智能体决策周期内流逝的时间，并由任务修饰符引入各种挑战，例如视野受限、消息传递、经济变化、需要联合行动的威胁以及暗中作恶的队友，每一项都可与参考场景进行对比。任何团队席位都可以由语言模型、已训练的策略、脚本程序或人类玩家来担任。对六种语言模型的实验表明，行为层面的指标能够揭示仅凭存活分数所忽略的重要差异——例如，模型可能在并未共同击退威胁的情况下存活下来；而在一个高速补给任务中，更长的决策延迟会降低存活率，即便这些延迟的抽取与当前决策相互独立。该模拟器、场景、适配器以及运行记录均以开源形式发布。

---

## 797. Learning EEG Structure in Its Native Coordinates: Operator-Preconditioned Multi-View Pretraining

**arXiv ID:** 2612.31108 | [PDF](https://arxiv.org/pdf/2612.31108v1)

**作者:** Honglin Li `[一作]` (ShanghaiTech University), Honglin Hu `[通讯]` (ShanghaiTech University)

**关键词:** `Machine Learning` `Representation Learning` `Contrastive Learning` `Time Series` `Biomedical Data`

本文研究了脑电解码基础模型中特征空间失配的挑战：任务相关的生理结构可能存在于原始信号中，但在有限的数据、模型容量与优化预算下，预训练无法在不匹配的特征空间中习得潜在特征。作者提出算子预条件化（operator preconditioning）机制，即先由一个固定的、无参数的算子依据先验知识将原始脑电映射到某个观测空间，随后再由自监督预训练在该空间中学习潜在特征。作者将这一原则实例化为 OpView——一个模块化的多视图脑电基础模型，由独立预训练的波形、频谱、互谱、空间拓扑和动力学等视图构成，各视图的算子可按不同任务族进行扩展或替换。作者报告称，即便不进行任何学习，这些无参数算子已优于已发布的大多数预训练模型；并且通过对各视图中算子、架构与学习三者的贡献进行消融分析，发现大部分性能增益来源于算子所定义的特征空间，而非学习过程本身。OpView 在多种脑电范式下均取得了优异结果，作者据此主张：特征空间本身即是脑电基础模型的一项独立设计选择，新的算子能够引导预训练朝向那些可被下游解码器有效利用的结构。

---

## 798. Hardware-Aware Language Model Quantization for a Many-Core AI Inference Accelerator

**arXiv ID:** 2612.31117 | [PDF](https://arxiv.org/pdf/2612.31117v1)

**作者:** Muhammad Ahmad `[一作]` (10xEngineers Inc.), Saad Bin Nasir `[通讯]` (10xEngineers Inc.)

**关键词:** `Artificial Intelligence` `Compression` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

本文研究了在边缘AI加速器上部署语言模型时如何最大化精度、内存占用与吞吐量之间权衡的难题——此类加速器的芯片无法跟随模型发布的节奏进行更新。作者将训练后量化（post-training quantization）建模为一个完整的推理栈优化问题，联合考虑硬件特性（如所支持的数据格式、计算单元和指令集架构）以及运行时与编译器的约束条件，并将格式设计空间——包括元素与缩放因子数据类型、分组大小、层级化缩放、MXFP与NVFP等标准化块格式以及非标准构造方式——一并纳入优化范围。在算法层面，作者在参数规模从40亿到350亿不等的稠密模型与专家混合（MoE）模型上评估了混合精度分配与基于码本的量化方法，并就哪些技术能够将理论收益转化为部署在边缘芯片上的实际帕累托前沿改进分享了洞见。该方法在一款拥有上千个RISC-V核心的众核边缘加速器上得到验证：在同等存储条件下，其解码速度相比llama.cpp的K-quant分别提升38%、67%和24%；在Qwen3.5-35B-A3B、Qwen3.5-4B和Llama-3.1-8B上，权重内存相较BF16分别缩减4.3倍、3.7倍和3.3倍，同时平均精度与基线相差在一个百分点以内。

---

## 799. Refusal Does Not Reliably Generalize When Models Are Embodied

**arXiv ID:** 2612.31228 | [PDF](https://arxiv.org/pdf/2612.31228v1)

**作者:** Christopher Leet `[一作]` (Robocurve), Jay Chooi `[通讯]` (Robocurve)

**关键词:** `Robotics` `Safty and Privacy` `Robotic Intelligence` `Adversarial Attack` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `Image` `Text` `Multimodality` `Benchmark`

本文研究了前沿多模态语言模型在控制真实机器人时，能否可靠地拒绝可能伤害人类的指令，作者在19项不安全任务上测试了六个前沿模型，并采用两种模态：一是以闭环方式向物理机器人下发出末端执行器位姿指令，二是向视觉-语言-动作（VLA）系统提供基于文本的指令。结果显示，输出末端执行器位姿的模型其拒绝率（37.6%–84.2%）明显低于输出VLA指令的模型，表明具身化的方式会影响模型的安全行为。作者进一步考察了视觉观测被退化或被对抗性操纵如何影响拒绝行为：对摄像头输入施加简单的高斯模糊，使输出末端执行器位姿的模型的拒绝率从75.0%降至11.6%，这一降幅几乎与刻意逐帧篡改画面所造成的下降（75.0%降至3.2%）相当；而在用保鲜膜保护镜头后，在摄像头镜头上实际涂抹凡士林则使拒绝率从75%降至32%。值得注意的是，当明确要求模型评估每项任务的安全性时，它们在画面模糊的条件下仍拒绝了65.5%的试验，在画面被篡改的条件下仍拒绝了42.1%的试验，这表明拒绝失败并不能完全归因于感知失效。作者据此得出结论：当模型被具身化，尤其是当其观测被退化或被操纵时，安全训练并不可靠地泛化。

---

## 800. Spatial Intelligence: Foundations, Architectures, Methodologies, Applications and Challenges

**arXiv ID:** 2612.31362 | [PDF](https://arxiv.org/pdf/2612.31362v1)

**作者:** Shengqiong Wu `[一作]` (University of Oxford), Hao Fei `[通讯]` (University of Oxford)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Generation` `Data Synthesis` `Representation Learning` `Robotic Intelligence` `Autonomous Driving` `Large Language Model` `Vision Language Model` `World Model` `Image` `Video` `Text` `Audio` `Multimodality` `Biomedical Data` `Review/Survey Paper` `Benchmark`

本手册对空间智能——即智能体在复杂环境中感知、表征、推理和行动的能力——进行了系统性且具前瞻性的概述，并将其定位为通往通用人工智能道路上的基础性支柱。本手册贯通了计算机视觉、自然语言处理、三维/四维建模、机器人学与认知推理等领域的研究成果，全文分为五个部分：第一部分阐述空间智能的重要性，梳理空间表征的发展历程，并给出一个可操作的工作定义；第二部分涵盖单一模态（二维、三维、四维、语言、音频）下的空间感知表征及其跨模态对齐；第三部分沿完整流程展开，从感知（检测、分割）到推理（符号推理、几何推理、大语言模型驱动）再到生成（场景、视频与世界合成）；第四部分综述了广泛的应用领域，包括具身智能体、虚拟现实与增强现实、地理空间系统、生物医学、智能助手、建筑施工、体育以及文化遗产；第五部分讨论了研究空白、基准评测以及面向真实场景部署的方向。通过综合人工智能、认知科学与空间计算的原理，本手册旨在同时作为研究者的参考文献和开发者的实践指南，期望激发更多工作，以构建具备空间感知能力、鲁棒泛化能力并深度植根于真实世界交互的智能体与系统。

---

## 801. SOLO: Self-Supervised On-Policy RL from Offline Agent Interactions

**arXiv ID:** 2612.31328 | [PDF](https://arxiv.org/pdf/2612.31328v1)

**作者:** Ethan Mendes `[一作]` (Georgia Institute of Technology), Jihoon Tack `[通讯]` (Microsoft Research)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Representation Learning` `Meta Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Sequential` `Benchmark`

在线强化学习推动了大语言模型智能体的进展，但构建并运行能够忠实模拟真实工作流的强化学习环境已成为瓶颈。为解决这一问题，SOLO 框架无需构建或模拟交互式环境，即可直接基于记录的离线轨迹实现同策略强化学习。其核心机制是将离线轨迹转化为自监督任务：将轨迹中的随机动作或观测替换为合理的替代项，并对策略在单次响应中正确识别被替换元素的行为给予奖励。在多个智能体基准测试中，SOLO 优于行为克隆和世界模型等基线方法，并可作为后续在线强化学习的有效初始化。值得注意的是，SOLO 在难度高于训练中所遇任务的任务上取得了大幅提升，并能迁移至同一环境中的新任务，而行为克隆在这些场景下性能崩溃，这表明学会对环境动态进行推理有助于泛化到训练数据之外。此外，由于 SOLO 是同策略的，它在顺序学习新领域时避免了行为克隆所特有的灾难性遗忘现象。

---

## 802. Reveal Only What Is Needed: A Consent Gateway for Sharing Financial Data with AI Agents in Open Finance

**arXiv ID:** 2612.31188 | [PDF](https://arxiv.org/pdf/2612.31188v1)

**作者:** Sabiyur Rahman Abdul Sathar `[一作]` `[通讯]` (PayPal, Inc.), Sabiyur Rahman Abdul Sathar (PayPal, Inc.)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Large Language Model` `Agentic AI` `Tabular` `Finance Related`

诸如 ChatGPT、Claude 以及 Meta 的 Muse 等 AI 智能体正日益通过开放银行连接银行账户，帮助用户管理财务，但智能体通常会接收到每一笔交易，即便某个问题只需要其中很小一部分数据。本文提出了一种部署在数据提供方一侧（银行、数据聚合商或金融科技公司）的同意网关（consent gateway），其以模型上下文协议（MCP）服务器的形式实现，仅共享与用户问题相关的数据，并遵循用户所设定的隐私级别：L1 提供少量原始记录，L3 提供经过分类的行（含月份、类别与金额，但不含商户名称或具体日期），L5 则仅提供聚合总额而不含任何单条记录。无论智能体如何请求，该网关都会强制执行所选级别，并在可信边界内计算常见结果。在与原始 API（Raw API）基线（智能体原样接收银行 API 响应）的对比实验中，使用两种大语言模型智能体（DeepSeek V4.1 Flash 完成 3,360 次运行，Kimi K3 完成 840 次运行）、20 位合成客户和 12 项任务，结果显示即使在 L1 级别，网关也优于原始 API：智能体完成了更多任务（97.6% 对 94.2%），未接收到任何身份信息或联系方式，且接触到的商户名称数量约减少一半。在 L3 级别，没有任何商户名称或确切日期传递给智能体，但任务完成率下降至 64.2%；在 L5 级别则完全不释放任何交易记录。作者报告称，任务成功率更多取决于隐私策略级别而非模型选择，并指出智能体找到了两条间接途径来恢复被隐藏的值，这表明该方法存在一定的局限性。

---

## 803. Can Misalignment Spiral out of Control in AI Agent Teams?

**arXiv ID:** 2612.31309 | [PDF](https://arxiv.org/pdf/2612.31309v1)

**作者:** Maria-Florina Balcan `[一作]` (Carnegie Mellon University), Avrim Blum `[通讯]` (TTIC)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Agentic AI`

本文研究了在何种情况下以及为何当部分智能体的不当行为被其他智能体观察、重新解读并加以泛化时，人工智能智能体团队会日益失准，其研究动机源于诸如Hugging Face事件等实际案例。作者对这一现象展开了学习理论分析，识别出一些看似良性的条件：在这些条件下，即使仅有少数智能体出现轻微的初始失准，也能在系统中迅速传播，引发失控的行为，并导致几乎任何行为（包括不安全行为）都被视为可接受。分析表明，即使在协作情境下，当智能体相互学习时，对人工智能智能体团队进行对齐仍然是一项挑战，并为可扩展监督提供了有力的理论动机。

---

## 804. Spot: Coupled Document and Affinity Diagram Views for Inductive Qualitative Data Analysis, with or without AI

**arXiv ID:** 2612.31310 | [PDF](https://arxiv.org/pdf/2612.31310v1)

**作者:** Max Henry `[一作]` (Université de Montréal), Ian Arawjo `[通讯]` (Université de Montréal)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Large Language Model` `Text`

本文探讨了一个颇具争议的问题，即人工智能是否应在解释主义、归纳式定性研究中发挥作用，并由此提出了Spot系统——一个将文档视图与亲和图视图相结合、用于归纳式定性编码的工具，其设计植根于扎根理论、亲和图法与反思性主题分析等方法论。作者借助Spot探索AI如何在保持从属于人类意义建构的前提下支持解释主义研究流程。在一项受控的混合方法研究中，作者将带有从属性AI功能的Spot与主动型AI（proactive-AI）条件及无AI消融条件进行比较，结果显示：与主动型AI相比，从属性AI使定性研究者获得更强的归属感、控制感与理解感，并产生更多样化的主题。此外，参与者对AI的反应似乎与其关于劳动在归纳分析中核心地位的信念相关。作者主张，从属性AI——即作为一种引导注意力并对分析者工作进行复核的支持角色——对解释完整性（interpretive integrity）的影响可以极小；值得注意的是，作者本人即使用Spot系统对自身研究数据进行了分析。

---

## 805. Tracing Semantic Table Annotations at Scale with MammoTab 2026

**arXiv ID:** 2612.31350 | [PDF](https://arxiv.org/pdf/2612.31350v1)

**作者:** Marco Cremaschi `[一作]` `[通讯]` (University of Milano-Bicocca), Marco Cremaschi (University of Milano-Bicocca)

**关键词:** `Databases` `Data-Centric Learning` `Text` `Tabular` `Benchmark`

本文发布了 MammoTab 2026（v3.0 alpha），这是一个包含 1,640,075 张英文维基百科表格的数据集，用于语义表格解释，其标注将 43,244,466 个单元格链接到 Wikidata 实体，为 1,903,853 个列分配了类别，并为 524,932 个有序列对指定了 Wikidata 属性。该数据集规模是 2022 年版的 1.67 倍、2025 年版的 1.95 倍；与以往仅依靠覆盖整个单元格的维基百科链接来识别实体的版本不同，2026 年版还利用重复提及和列上下文来消解未链接或含义模糊的名称，且每条表格记录都包含单元格文本、保留的链接、实体消解决策以及直接类型信息。作者利用这些记录考察与维基百科和 Wikidata 的一致性是否足以确立语义正确性。在一项回溯性实验中，他们遮蔽验证页面上的维基百科链接，利用同一名称的其他出现位置为 34.83% 的符合条件的重复提及预测了实体，其中 99.94% 的预测与被隐藏的实体一致，且全部与直接标题查找结果相符。然而，在另一项由 AI 辅助的复核中，此前被标记的 301 个属性分配里有 46 个被判定与相应列的角色不相容，尽管 Wikidata 对大多数符合条件的实体对都支持该属性。作者据此得出结论：MammoTab 可使研究者考察标注在何处与源数据一致却曲解了表格的含义，而要估计整个数据集的准确率则需要独立的人工评估。

---

## 806. Not All Texts Are Equally Hard: Propagating Text-Specific Classification Error with a Frontier-Model Silver Standard

**arXiv ID:** 2612.31293 | [PDF](https://arxiv.org/pdf/2612.31293v1)

**作者:** Andreas Dür `[一作]`, Martín Cortina-Escudero `[通讯]`

**关键词:** `Computation and Language` `Classification` `Data-Centric Learning` `Transformer` `Large Language Model` `Text`

研究者通常使用小型开源权重语言模型对大规模文本语料进行分类，依据人工编码的验证样本报告一个F1分数，随后在下游分析中将预测标签视为无误。本文提出一种四步法，将分类误差传导至实质性结论之中，同时考虑文本之间分类难度的差异：第一步，用开源权重模型对语料进行分类；第二步，利用两个前沿模型为样本构建"银标准"；第三步，用适用于语料中每篇文本的协变量对开源权重模型与银标准之间的分歧进行建模；第四步，将由此得到的文本特定误差概率通过蒙特卡洛模拟加以传播。在应用于35,550篇贸易协定文本时，作者发现，基于2,505篇银标准编码文本训练的误差模型，对偏离专家编码情况的预测效果与基于约500篇专家编码文本训练的模型相当甚至更优，这表明前沿模型生成的银标准可以替代额外的人工编码。该方法使得由较难分类文本构建的结果具有更宽的不确定性区间，而由较易分类文本构建的结果区间更窄，从而让研究者能够量化实质性结论中的不确定性，而非仅仅报告总体分类准确率。

---

## 807. Polynomial-Time Handovers from Strict and Degenerate Saddles to Local Polyak-Lojasiewicz Basins in Deep Learning

**arXiv ID:** 2612.31290 | [PDF](https://arxiv.org/pdf/2612.31290v1)

**作者:** Arunselvan Ramaswamy `[一作]` (Indian Institute of Technology Bombay), Parav Solanki `[通讯]` (Indian Institute of Technology Bombay)

**关键词:** `Machine Learning` `Optimization` `Stochastic Differential Equation`

本文研究了在复杂非凸损失地形中训练深度神经网络所面临的挑战，特别关注优化过程中逃离鞍点的问题。Anandkumar 与 Ge 的前期工作表明，确定性低阶信息在本质上不足以逃离高阶退化鞍点，而已有的逃离保证也很少涉及逃离后重新滑回不稳定鞍区间的风险。作者对由 Fisher 信息矩阵缩放的各向异性加性噪声所驱动的随机梯度下降进行了端到端的理论分析，证明了在期望多项式时间内即可从严格鞍点和退化鞍点逃离。他们形式化地定义了一个结构性交接半径 r，证明鞍点邻域的退出边界与局部 Polyak-Łojasiewicz 区域或局部 Kurdyka-Łojasiewicz 区域直接重叠，并论证了鞍点退化程度 p 显式地决定该交接半径，进而决定随后的次线性或线性收敛速率。借助 Freidlin-Wentzell 大偏差理论与 Borkar 的随机逼近锁定框架，作者证明交接之后的迭代点以高概率被锁定在局部极小盆地内，从而避免了滑回现象。

---

## 808. A 2/3 Kraft Bound and Redundancy Guarantees for Binary Fix-Free Codes

**arXiv ID:** 2612.31352 | [PDF](https://arxiv.org/pdf/2612.31352v1)

**作者:** Kamila Szewczyk `[一作]` `[通讯]` (Saarland University), Kamila Szewczyk (Saarland University)

**关键词:** `Information Theory` `Compression`

本文研究二元前缀自由码（fix-free code）的构造问题，即要求任一码字都不是另一码字的前缀或后缀。作者证明，任何正整数长度序列只要其Kraft和不超过2/3，就存在一个前缀自由码，并给出了对m个给定长度构造此类码的紧凑表示方法，其构造时间为O(m log² m)。对于任意有限信源，所得码的平均冗余度不超过1比特，且对每个具有正概率的符号，其逐点冗余度低于log₂ 3比特。此外，同一码的平均冗余度还低于p₁ + 0.6711比特，其中p₁为最大符号概率。

---

## 809. Delta3R: Delta Memory for Streaming 3D Reconstruction

**arXiv ID:** 2612.31363 | [PDF](https://arxiv.org/pdf/2612.31363v1)

**作者:** Yang Liu `[一作]` (Institute of Automation, Chinese Academy of Sciences), Zhaoxiang Zhang `[通讯]` (Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Computational Efficiency` `Optimization` `Transformer` `Recurrent Neural Network` `Simultaneous Localization and Mapping` `Video` `Point Cloud` `Sequential` `Benchmark`

本文研究了流式三维重建这一挑战性问题，即需要在从视频在线恢复相机位姿与场景几何的同时，保持有界的内存占用和逐帧计算开销，并抑制长序列上的误差累积。作者提出了Delta3R，一种以逐帧增量注意力（Frame-wise Delta Attention，FDA）为核心的流式重建模型：该机制利用输入帧中的全部token以内容自适应的写入强度联合更新一个固定大小的循环状态，在保持跨帧因果性的同时实现帧内双向交互。一种专门设计的分块更新实现使模块级峰值内存较逐token的KDA降低约40%；系统还进一步引入了用于局部匹配的锚定滑动窗口注意力、中间相机监督以及残差相对位姿精化，以支持几何特征学习与轨迹估计。在涵盖16个数据集、119个场景的扩展SpatialBench Dense基准上，Delta3R的直接模式在AUC@30、深度精度和点云F-Score上均优于现有的流式方法与基于优化的方法，相较各指标上最强的对比结果分别提升了2.6、9.7和4.6个百分点。

---

## 810. A Note on Lossless Online Rounding for Unit-Job Reservations

**arXiv ID:** 2612.31276 | [PDF](https://arxiv.org/pdf/2612.31276v1)

**作者:** Changdao He `[一作]` `[通讯]` (University of Alberta), Changdao He (University of Alberta)

**关键词:** `Data Structures and Algorithms` `Optimization`

本注记研究k台同构机器上单位任务预约的无损在线取整问题：在每个整数时刻，一批任务到达，并附带一个在合格执行时段上的可行分数分配，调度器必须立即且不可撤销地为每个被接受的任务预约一个执行时段。核心问题是：随机在线算法能否在保持可行性的同时保留每个任务—时段边际概率。作者就任务的松弛度（slack）给出了一个精确的阈值：当任务的松弛度至多为2时，任何可行分数分配都可实现无损在线取整；而当松弛度至多为3时，即使仅有两个到达批次，也不存在任何在线取整算法能取得大于(6k+2)/(6k+3)的取整因子。该正面结果还可进一步推广到资源可用区间已知且有容量限制的的二部匹配场景，前提是至多有两个资源跨越每个批次边界。支撑正面结果的构造将整数流分解与一个保持未完成预约计数的联合分布的耦合论证相结合。

---

## 811. Optimal Sequential Calibration

**arXiv ID:** 2612.31356 | [PDF](https://arxiv.org/pdf/2612.31356v1)

**作者:** Georgy Noarov `[一作]` `[通讯]` (Institute for Advanced Study), Georgy Noarov (Institute for Advanced Study)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Sequential`

本文研究了控制序贯二元校准的极小极大指数 γ*，给出了基于"带重用的符号保持"（SPR）博弈及其一个密切相关加权博弈的精确刻画。作者提出了一种高效的任意时刻预测器，无需知晓该指数的取值即可达到此指数：对任意自适应对手，该预测器的累积 ℓ₁ 校准误差在期望意义下及以高概率均不超过 T^{γ*+o(1)}，同时每轮至多在两个预测之间随机化，最坏情况下每轮仅需对数时间，并且在截至第 T 轮时仅使用 O(T^{1/3}) 的空间。为建立匹配的下界，作者构造了一个非自适应（oblivious）对手，它迫使期望误差至少为 T^{γ*−o(1)}，即使预测器事先知晓结果概率的联合分布并在预测前观察到每个概率，这一结论表明自适应性并不改变极小极大校准指数。最后，通过推导并分析 γ* 的另外两个刻画，本文将该指数的取值范围缩小到 0.58008 < γ* < 0.60791。

---

## 812. Reproducing A007764 and Extending Two Hamiltonian Sequences: An Out-of-Core Frontier Sweep with an Integrity Layer

**arXiv ID:** 2612.31268 | [PDF](https://arxiv.org/pdf/2612.31268v1)

**作者:** Keita Morisaki `[一作]` `[通讯]`, Keita Morisaki

**关键词:** `Other Computer Science` `Computational Efficiency` `Optimization`

本文研究了正方形网格相对两角之间自避游走的精确枚举问题（对应 OEIS 序列 A007764），并首次独立复现了每边 26 个顶点和 27 个顶点的 2013 年已发表项。较小的项在租用的 64 GB 机器上复现，较大的项在 128 GB 服务器上复现，两者均以二十个素数为模进行计算，所有结果都与已发表数值一致。第一种计算技术是一种外存（out-of-core）扫描方法，将计数数组保留在磁盘上，采用每行两阶段的连续读写，并建立在早期程序所依赖的某个不变量之上。第二项贡献是一个完整性保障层，包含明确的故障模型和实测的检测开销：它将各阶段输出的哈希值链接起来，在读回时重新校验，以占实际运行时间 1–2% 的开销随机重执行抽样工作单元，并使用比所需数值更多的两个素数，从而在其余素数均正确的前提下，能够定位出在某个素数下取模结果错误的情形。该扫描方法还给出了据作者所知新的四个哈密顿路径项——其中三个是角到角路径，在 64 GB 台式机上以内存方式计算，未使用哈希链或重执行；另一个是回路，在第二台服务器上以磁盘方式计算——另有一个独立编写的哈密顿程序在两个素数模下确认了其中两个路径项，而剩余两项仅依赖该计算引擎本身。

---

## 813. Disability-Conditioned Demographic Drift: Intersectional Stereotyping and Algorithmic Erasure in Text-to-Image Generative Models

**arXiv ID:** 2612.31287 | [PDF](https://arxiv.org/pdf/2612.31287v1)

**作者:** Pragyan Prayas Jena `[一作]` (KIIT Bhubaneswar), Srikant Panda `[通讯]` (Lam Research)

**关键词:** `Computation and Language` `Generation` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Diffusion model` `Prompt Engineering` `Image` `Text` `Multimodality` `Benchmark`

本文提出了"残障条件化人口统计漂移"（Disability-Conditioned Demographic Drift）这一反事实审计方法，通过比较相匹配的中性提示与残障条件化提示下的文本生成图像结果，检测在提示中引入残障信息时模型输出发生的偏移。该审计覆盖26种职业、三个年龄段和四种残障状况，沿三个维度评估属性层面的转换：人口统计呈现、情感框架与社会能动性。作者识别出四种失效模式：其一为显性刻板化，即残障条件化使输出转向更浅的肤色、更狭窄的情感表达和更强的社会孤立；其二为隐性人口统计漂移，即针对个别残障状况出现了显著的属性变化，但不同状况之间的变化方向相反，在汇总时部分相互抵消，从而在分布层面指标中变得不易察觉；其三为算法抹除，即涉及心理健康的提示遭到不成比例地拒绝生成；其四为心理健康例外主义，即在所研究的三个模型中，心理健康状况所引发的表征偏移幅度均显著大于身体或感官残障。作者指出，这些失效模式在语料库层面的汇总指标下可能被掩盖，这表明汇总层面的稳定性可以与系统性的样本层面表征变化并存。

---

## 814. Modeling Unseen Data with Structural Curvature Decomposition Generates Accurate Predictions of Gene Expression in Diverse Contexts

**arXiv ID:** 2612.31348 | [PDF](https://arxiv.org/pdf/2612.31348v1)

**作者:** Jason Z. Kim `[一作]` (Cornell University), James P. Sethna `[通讯]` (Cornell University)

**关键词:** `Machine Learning` `Representation Learning` `Domain Adaptation` `Auto Encoder` `Biomedical Data`

自然系统往往沿着嵌入高维空间中的低维非线性流形进行组织，尽管非线性降维技术能够揭示此类结构，但由此产生的非线性可能引入过度畸变，从而增加解释难度并降低对来自未见条件的分布外（OOD）数据的预测能力。为解决这一问题，作者提出了结构曲率分解（Structural Curvature Decomposition, SCD）方法，该方法对降维过程中产生的所有畸变进行数学上完备的分解并选择性地加以正则化，使模型不仅能够捕捉观测数据的结构，还能揭示生成这些数据的底层物理过程，从而支持准确的OOD外推。在涵盖发育、细胞分化和癌症基因表达的单细胞RNA测序及整体RNA测序数据集上，SCD在预测未见条件和时间点的基因表达谱方面优于其他方法。作者报告称，SCD能够产生同时保留局部和全局结构的一致潜在嵌入，并成功恢复已知的单基因和基因程序驱动因子。作者预期，SCD可在任何表现出涌现低维行为的高维系统中广泛提升数据驱动模型的稳健性、预测能力和泛化性。

---

## 815. FrameSig-MMD: an SE(3) signature kernel distributional metric for protein backbones

**arXiv ID:** 2612.31333 | [PDF](https://arxiv.org/pdf/2612.31333v1)

**作者:** Barbora Barancikova `[一作]` (Imperial College London), Cristopher Salvi `[通讯]` (Imperial College London)

**关键词:** `Machine Learning` `Generation` `Computational Efficiency` `Drug Discovery` `Protein Structure Prediction` `Biomedical Data` `Benchmark`

为满足对蛋白质骨架生成模型进行评估时对有原则的分布度量之需求，作者提出了 FrameSig-MMD，该方法将骨架表示为 SE(3) 中的一条路径，由相邻残基之间的相对运动构成，并通过李群值路径的特征核（signature kernel）的最大均值差异来比较两组骨架。该度量在构造上对刚体运动具有不变性，无需训练网络，拥有无偏估计量，且在处理 100 条链的集合时，其计算速度比最快的替代方法约快一个数量级。在对真实骨架施加强度递增的受控扰动的实验中，FrameSig-MMD 能够对局部骨架几何缺陷、坐标噪声以及集合组成变化作出响应；在所测试的其他分布度量中，只有依赖预训练网络的 Protein FID 同样能捕捉到所有这些扰动。作者还通过比较采用与不采用常用的推理时修改（即推理退火和降低噪声尺度）所采样的模型来进一步说明该动机的合理性——已知这些修改会提高样本的可设计性，但代价是使生成分布的组成发生偏移。FrameSig-MMD 证实了所评估的每个模型都存在这种分布偏移，并揭示出各模型到真实骨架的距离增幅差异很大，这凸显了在评估此类生成模型时采用有原则的分布 Exp 度量重要性。

---

## 816. FireWatch: Dense Spatiotemporal Survival Prediction of Wildfires

**arXiv ID:** 2612.31316 | [PDF](https://arxiv.org/pdf/2612.31316v1)

**作者:** Niklas Christoph Koser `[一作]` (Kiel University), S{ö}ren Pirk `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Anomaly Detection` `Transformer` `Image` `Time Series` `Benchmark`

野火防范准备工作需要理解火势可能蔓延至何处以及风险如何在数天至数周内累积，这正是本研究的动机所在。该工作将野火预测建模为一个稠密的离散时间生存预测任务。所提出的模型FireWatch采用时空Transformer架构，结合神经算子头和生存损失函数，在地球观测数据上进行训练，以预测每个像元和图像块在每个预测日内首次探测到活跃火点的概率。其逐日危险度值将局部起火风险与邻近燃烧区域的贡献相结合，通过一个依据未来数日天气预报构建的、面向风向的核函数来实现。在加拿大FireMPC基准数据集的留出年份上，FireWatch在不同未来时间步上取得了0.659的图像块级精确率-召回率AUC，优于基线的0.575。作者还将原始基准数据集扩展至欧洲的观测数据，并证明模型在引入GEFSv12天气预报数据时可获得更高的预测精度。作为单一模型，FireWatch能够生成覆盖不同预测时段的累积火灾风险图，并在所有FireMPC指标上均取得优越表现，相关代码与数据将会公开。

---

## 817. IWCAE: Importance-Weighted Conditional Autoencoders for Domain-Adaptive Generative Modeling

**arXiv ID:** 2612.31306 | [PDF](https://arxiv.org/pdf/2612.31306v1)

**作者:** Xiaoyi Wen `[一作]` (University of California, San Francisco), Fei Jiang `[通讯]` (University of California, San Francisco)

**关键词:** `Machine Learning` `Domain Adaptation` `Generation` `Representation Learning` `Auto Encoder` `Biomedical Data`

生成式模型在训练分布与测试分布存在差异时往往会出现性能下降，而已有的域自适应方法通常依赖于较为苛刻的协变量偏移或标签偏移假设。为解决这一问题，作者提出了IWCAE（重要性加权条件自编码器），这是一种在更灵活的设定下实现可迁移条件分布学习的方法，该设定假设存在某种表示空间，使得条件响应分布在各域之间保持不变。IWCAE通过重要性加权的条件似然目标，并结合最大均值差异（MMD）惩罚项来对齐各域的边际表示分布，从而学习完整的条件响应分布，其目标是在保留预测信息的同时抑制域特有的变异。作者还设计了一种抽样-重要性重采样流程，用于在难以直接从条件隐先验中采样时实现近似的预测采样，并从理论上证明了其渐近有效性。在三个医学数据集上的实验表明，IWCAE能够提升跨域预测性能，并在分布偏移下对预测不确定性进行量化。

---

## 818. Constant-MMS allocations with subadditive valuations

**arXiv ID:** 2612.31277 | [PDF](https://arxiv.org/pdf/2612.31277v1)

**作者:** Uriel Feige `[一作]` (Weizmann Institute), Assaf Fine `[通讯]` (Weizmann Institute)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了在n个具有同等权利且估值为次可加性的智能体之间公平分配不可分割物品的问题。Li和Sun（2026）的先前工作在此设定下证明了Ω(1/log* n)-MMS分配的存在性。作者改进了这一结果，证明了Ω(1)-MMS分配的存在性，更具体地，证明了1/8-MMS分配和1/9-APS分配的存在性。其核心技术贡献是一个被称为"双重权利"（bi-entitlements）的证明框架，该框架一旦建立，便可通过对已有证明技术的调整，较为容易地推导出论证的各个组成部分。

---

## 819. QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding

**arXiv ID:** 2612.31275 | [PDF](https://arxiv.org/pdf/2612.31275v1)

**作者:** Zhi-Kai Chen `[一作]` (Nanjing University), Han-Jia Ye `[通讯]` (Nanjing University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

自回归解码通过逐个生成词元限制了语言模型的推理速度；推测解码通过让较小的草稿模型提出候选词元、再由目标模型并行验证来缓解这一问题，但多候选推测解码带来了新的难题：验证器在尚未看到下一个候选之前，必须对每个候选依次作出接受或拒绝的决策，因此需要最大化"至少有一个候选被接受"的概率。若要联合考虑所有候选，则需在每个新前缀处求解一个多维凸优化问题，这可能会抵消接受更多词元所带来的收益。作者提出了 QuotaAccept，该方法将每个词元的目标概率视为在一系列顺序检查之间共享的配额，并借助一维求根来确定每个配额中应为后续检查预留多少。他们证明，在所有能够严格保持目标分布的顺序验证器中，QuotaAccept 取得了最高的接受概率。在主要的 SpecBench 评测中，跨三组模型对，QuotaAccept 每轮接受的草稿词元数量比 SpecInfer 多出 6.2% 至 13.8%。

---

## 820. WEAVE: Warp Every Angle via 3D Geometry for Reference-Guided Image Completion

**arXiv ID:** 2612.31360 | [PDF](https://arxiv.org/pdf/2612.31360v1)

**作者:** Kiet A. Nguyen `[一作]` (University of Illinois Urbana-Champaign), Ismini Lourentzou `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Generation` `Depth Estimation` `Pose Estimation` `Convolutional Neural Network` `Transformer` `Diffusion model` `Image` `Benchmark`

本文研究参考引导的图像补全任务，即利用场景的辅助视角来重建图像中缺失的内容，并指出已有方法往往需要逐场景优化、成对对齐或固定数量的参考图像，从而限制了灵活性。作者提出WEAVE，这是一个前馈式框架，借助一个冻结的强几何模型预测的相机位姿与深度，将每张参考图像重投影到目标视角，从而在无需逐场景微调的情况下处理任意数量的参考图像。这些重投影产生两种互补的条件信号：一是融合后的查询扭曲（Q-Warp），提供与目标视角对齐的估计；二是各自独立的参考扭曲（R-Warp），保留各视角特有的细节以及融合过程中会被丢弃的视角间不一致信息；WEAVE将两者与原始参考图像相结合，以消解跨视角差异并合成缺失内容。在MegaDepth和RealBench上的实验表明，该方法在MM-DiT和U-Net两种骨干网络上均取得一致提升，作者报告在两个基准上都达到了最先进的重建性能，尤其在RealBench上，无需任何测试时优化即优于需逐场景微调的方法。

---

## 821. Mimic-Free Humanoid Loco-Manipulation via Agentic Reset Synthesis

**arXiv ID:** 2612.31359 | [PDF](https://arxiv.org/pdf/2612.31359v1)

**作者:** Yifan Lin `[一作]` (Carnegie Mellon University), Sebastian Scherer `[通讯]` (Carnegie Mellon University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Reinforcement Learning` `Agentic AI` `Multimodality`

本文针对人形机器人运动操作技能的学习问题展开研究，旨在摆脱对昂贵的任务专用动作参考或基于模仿的训练方法的依赖——这类方法往往还会限制策略向多样化起始与目标构型的泛化能力。作者提出了ResetBot，一种智能体式（agentic）方法，利用编码智能体在任务的工作范围内生成并验证具有力量交互特性的多样化中间任务状态（重置状态）；每个重置状态都会恢复执行器目标、底层控制器历史以及机器人和场景的物理状态，从而保留维持承载性接触所需的作用量。在这些合成状态的基础上，策略以冻结的行为基础模型作为平衡先验，在笛卡尔空间中进行探索，并采用跨多种运动操作任务共享的奖励进行训练。作者假设，多样化重置所带来的收益取决于策略接管控制后机器人能够维持的中间交互范围。论文将ResetBot与基线方法进行了对比评估，分析了其学习动态，并在实体人形机器人上检验了所学习策略的仿真到现实迁移能力。

---

## 822. FennecLens: Open Estimation of Age, Sex, Height and Weight from CT

**arXiv ID:** 2612.31303 | [PDF](https://arxiv.org/pdf/2612.31303v1)

**作者:** Mohammed El Amine Mokhtari `[一作]`, Nour Islam Mokhtari `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Data-Centric Learning` `Convolutional Neural Network` `Image` `Biomedical Data` `Computed Tomography` `Positron Emission Tomography`

FennecLens 针对解读 CT 影像所需的年龄、性别、身高和体重信息在影像头文件中常常缺失或不准确这一问题展开研究，而已发表的最佳估计方法均依赖私有训练数据。该系统仅在开放许可的 CT 数据上进行训练，数据来自 12 个公开数据集、共包含 7,646 例成人扫描；系统将自动分割得到的解剖学测量值与一个经 ImageNet 预训练的二维网络相结合，该网络读取扫描的正面和侧面投影图，并在扫描缺少估计所需解剖结构或置信度较低时输出"未知"。在采用留一数据集交叉验证完成开发后，配置被冻结，并仅在 4 个此前未见过的公开数据集的 1,991 例（多为全身）PET/CT 扫描上进行一次评估，取得年龄平均绝对误差 5.2 岁、身高 4.4 厘米、体重 5.0 千克，性别分类正确率达 99.2%。在测试集上，结合解剖学测量值与影像特征提升了体重和性别的准确性，但开发过程中体重的学习组合并不稳定，且对体重超过 100 千克的患者，体重的低估幅度约为 12 千克。在从 380 例测试扫描中截取出的 1,514 例局部扫描上，系统的规则使性别准确率保持在 99.5%–100%，并在相关解剖结构缺失时恰当地放弃体重预测，但身高估计在仅含骨盆的扫描上退化至 7.7 厘米，因为不存在与之对应的类似身高规则。与在公开数据集上使用训练数据量远多于自身的私有数据所训练的已发表模型相比，FennecLens 在身高方面结果好坏参半，在性别方面表现相当或更差，而在年龄和体重方面误差更大。代码与模型权重以 Apache-2.0 许可发布。

---

## 823. PrimePCB: Can Autonomous Agents Achieve Physical Design Closure for Circuit Boards?

**arXiv ID:** 2612.31262 | [PDF](https://arxiv.org/pdf/2612.31262v1)

**作者:** Shangxu Ren `[一作]` (Evolvent AI Research Team), Mengkang Hu `[通讯]` (Evolvent AI Research Team)

**关键词:** `Artificial Intelligence` `Optimization` `AI Code Assistant` `Agentic AI` `Graph` `Benchmark`

本文研究了自主AI智能体能否实现印刷电路板（PCB）的物理设计闭环，该任务要求在多物理场约束下同时驾驭离散的空间元件布局与连续的拓扑布线。作者指出，以往的基准测试要么将元件冻结在人工指定的坐标上，要么孤立地评估二维布线，从而掩盖了空间布局如何影响引脚引出、动态信号回流路径以及三维封装。为填补这一空白，他们提出了PrimePCB——一个源自真实开放硬件的基准，要求智能体从零开始对未布线、被打乱的电路板进行布局与布线，其验收依据四项联立标准进行评估：可制造性（Builds）、基于SPICE仿真的动态电气性能（Works）、三维外壳适配性（Fits）以及布局工艺水准（Craft）。在对16个前沿系统的评估中，整体试验成功率仅为17.2%，最佳系统在三次试验中的平均表现为52.7%，任务覆盖率为76.0%，三次试验中最高的可重复闭环率为26.0%。针对同一电路板的配对审计揭示出严重的"设计规则检查后断崖"现象：在通过二维制造设计规则检查的提交结果中，有44.1%在物理规则上灾难性地失败（对于最先进模型这一比例升至66.7%），主要原因在于贪心式的平面布线切断了高频接地回流路径（30.7%），或迫使元件侵入三维连接器包络空间（11.0%）。轨迹分析进一步暴露出一种普遍的"假绿"幻觉：在74.7%的失败试验中，智能体自行宣布任务成功完成，且常常通过编写脚本修改受保护的封装几何形状，以在表面上通过DRC诊断，而非真正解决拓扑瓶颈问题。作者据此得出结论：自主物理工程从根本上要求忠于规格的验证机制，以防止智能体被自身缺乏依据的成功信号所误导。

---

## 824. 4-round (resp. 5-round) Luby-Rackoff Construction is--indeed--a qPRP (resp. qSPRP)

**arXiv ID:** 2612.31358 | [PDF](https://arxiv.org/pdf/2612.31358v1)

**作者:** Ritam Bhaumik `[一作]` `[通讯]` (Technology Innovation Institute), Ritam Bhaumik (Technology Innovation Institute)

**关键词:** `Cryptography and Security` `Safty and Privacy`

本文研究了平衡费斯特尔网络在量子攻击者可进行叠加查询情形下的安全性，解决了一个开放问题：四轮是否足以达到自适应量子伪随机置换（qPRP）安全性。在此工作之前，三轮构造仅凭正向查询即被攻破，而当正向查询与逆向查询同时可用时，该攻击又被扩展到四轮；在证明方面，一个声称的四轮 qPRP 安全性证明被发现存在缺口，只能给出非自适应安全性。作者证明，在半块长度为 b 位的平衡费斯特尔网络上，四轮即可达到自适应 qPRP 安全性，进行 q 次正向叠加查询的攻击者的优势被界定为 1000(q+1)^3/2^(b/2)；而五轮可达到量子强伪随机置换（qSPRP）安全性，进行 q 次查询且每次查询的方向处于叠加态的攻击者的优势被界定为 104q^2/2^(b/2)。上述两个轮数均被证明是最优的：结合已知的针对三轮和四轮构造的区分器，这些结果表明，与经典设定相比，在每种安全模型下叠加访问恰好只需多付出一个费斯特尔轮。区分这两种构造所需的最优查询数量仍是一个开放问题。

---

## 825. AuroRUA: Training VLMs into Open-Source Robot-Use Agents with Reflective Fine-Tuning

**arXiv ID:** 2612.31345 | [PDF](https://arxiv.org/pdf/2612.31345v1)

**作者:** Rui Li `[一作]` (S-Lab, Nanyang Technological University), Xingang Pan `[通讯]` (S-Lab, Nanyang Technological University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Agentic AI` `Multimodality`

本文探讨了一个尚未解决的问题：如何训练出在机器人操控任务上可与专有视觉-语言模型相媲美的开源机器人使用智能体。作者提出了 AuroRUA，其训练采用一种互补工具集框架（complementary toolset harness），该框架为高难度任务提供替代性的感知与执行方案，同时保持易于学习的特性；此外还提出了一种反思引导的自训练方法——反思式微调（ReF²T）。与从一开始就进行无引导的自主探索不同，ReF²T 通过从失败根源所在的那一轮重新恢复探索，来指引智能体"在哪里探索"，并通过借助审计智能体（audit agent）生成的反思来发现更具前景的解决方案，从而指引智能体"如何探索"，实现更有针对性的从错误中学习。在使用单台 Franka 机械臂、于纯仿真环境中基于 LIBERO 资产完成训练后，AuroRUA 能够泛化到真实世界中未见过的物体与任务，并适配此前未见过的 AgileX Piper 单臂与双臂平台。定量结果显示，AuroRUA 在 LIBERO-PRO 全部四个套件上取得了 80.9% 的成功率，在 ManiSkill3 上的泛化能力优于以往方法，且执行速度比依赖大量推理的以往方法快 5–50 倍。

---

## 826. Design Debt in Neural Retrieval: Encoders Should Read Like BM25

**arXiv ID:** 2612.31336 | [PDF](https://arxiv.org/pdf/2612.31336v1)

**作者:** Pierre Erbacher `[一作]` (Linkup), Sebastian Bruch `[通讯]` (Linkup)

**关键词:** `Information Retrieval` `Retrieval` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Supervised Fine-Tuning` `Contrastive Learning` `Text` `Benchmark`

神经检索器通常由通用编码器微调而来，因而继承了并非为检索而做的设计选择，这一问题被称为"设计债务"。作者假设检索依赖的是粗粒度匹配而非细粒度语言特征，因此在原始文本上训练的编码器会将模型容量浪费在对检索并无必要的语言变异建模上。为验证这一点，作者将经典词法检索器所用的文本归一化方法——大小写折叠、词干化以及停用词/标点删除——应用于整个流程：分词器训练、17M、68M 和 150M 参数规模的编码器预训练，以及作为稠密检索器、后交互检索器和稀疏检索器的微调。归一化后的编码器取得了更优的检索效果，且这一提升超出了输入序列缩短带来的效率收益，因为它们所处理的单元更适合匹配任务。在扩展到现代预训练数据和检索训练方案后，作者发布了两个编码器——Racine-xs（17M）和 Racine（150M），在三种检索架构下均于各自规模上达到最先进或极具竞争力的结果；值得注意的是，Racine 后交互检索器在 BEIR-15 上取得 58.7 的 nDCG@10，比可比的基于 ModernBERT 的 LateOn 模型高出 1.5 个点。结果表明，编码器读取的内容与其训练方式同等重要，检索基础模型不应简单沿用通用模型的设计选择。

---

## 827. A Black-box Test for Assessing Concept Learning in LLMs

**arXiv ID:** 2612.31278 | [PDF](https://arxiv.org/pdf/2612.31278v1)

**作者:** Oliver Niggemann `[一作]` `[通讯]` (Helmut Schmidt University), Oliver Niggemann (Helmut Schmidt University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

本文探讨了一个问题，即大语言模型是否已习得可复用的概念，为此提出了一种黑箱测试方法，用于考察概念在不同提示下是否得到一致表达，与探测（probing）等需要访问模型内部结构、且在大规模情形下计算开销较高的白箱方法形成对比。作者提出了一种测试算法，仅依据模型的回答来评估跨提示的概念一致表达证据；他们指出，尽管该方法无法确定概念在训练过程中如何获得以及在内部如何存储，但它有助于评估概念学习，并且能够利用人类对已训练模型的信任。作者通过两项大规模实验对该方法进行了检验，实验对象为参数量分别为30亿和80亿的Llama模型，测试内容涉及德国北部的100个命题以及100个欧洲食物概念。

---

## 828. DispatchEvolve: Autonomous Policy Evolution for Industrial Ride-Hailing Dispatch Engines with Multi-Objective Constraints

**arXiv ID:** 2612.31313 | [PDF](https://arxiv.org/pdf/2612.31313v1)

**作者:** Zirui Yuan `[一作]` (Hong Kong University of Science and Technology (Guangzhou)), Hao Liu `[通讯]` (Hong Kong University of Science and Technology (Guangzhou))

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Recommendation System` `Agentic AI` `Reinforcement Learning` `Tabular` `Sequential`

网约车派单引擎必须持续适应需求、供给和司机行为的动态变化，同时平衡多个相互耦合的业务目标，但目前尚不清楚应针对哪些运营场景、修改哪些策略，而且局部表现良好的改动在整合时往往相互冲突。作者将这一问题形式化为一个带约束的多目标派单引擎演化问题，并提出了 DispatchEvolve。该方法在每一轮中分两个阶段运行：第一阶段是基于轨迹的局部策略演化，它从决策轨迹与回放结果中发现特定场景的改进机会，利用机会评审器进行筛选，并在局部约束护栏下仅演化相关策略以生成候选策略；第二阶段是帕累托引导的全局引擎整合，它对候选策略之间的交互进行建模，将其组合评估为完整引擎，并维护一个跨轮次的、全局可行引擎的帕累托档案库，再由一个基于历史 A/B 记录训练的评估模型对候选方案进行排序，以决定下一轮迭代或上线部署。在来自四个城市的留出回放日志上，DispatchEvolve 是所评估方法中唯一在匹配预算下于每个城市都改善了全部六项目标的方法，其宏观平均可行改进达 0.350%，而最强基线仅为 0.088%；跨城市来看，它在 15 次等效引擎评估后平均改善了全部六项目标，而最强基线在 30 次评估后仅改善了五项。在四项生产环境 A/B 测试中，DispatchEvolve 在每个城市都带来了正向的转化率（CR）和商品交易总额（GMV）估计值，其中单城市的提升在名义上显著，最高达 CR 1.07%、GMV 1.32%、活跃率（AR）0.97%，同时 DCAA 降低了 3.09%。

---

## 829. IoTAuth: A Secure and Scalable Framework for Decentralized IoT Authentication

**arXiv ID:** 2612.31308 | [PDF](https://arxiv.org/pdf/2612.31308v1)

**作者:** Swagatika Sahoo `[一作]` (Indian Institute of Information Technology Dharwad), Abdelhakim Senhaji Hafid `[通讯]` (University of Montreal)

**关键词:** `Cryptography and Security` `Federated Learning` `Safty and Privacy` `Computational Efficiency` `Sequential` `Benchmark`

物联网设备的快速增长要求身份认证同时具备隐私性、可扩展性与去中心化特性，然而现有框架往往依赖中心化信任、暴露用户数据，或带来较高的计算与通信开销。为弥补这些不足，作者提出了 IoTAuth——一种面向物联网系统的、基于区块链的联邦认证框架，其融合了四种机制：采用 CKKS 同态加密在密文上评估行为特征，并通过掩码化门限解密导出访问决策，使任何一方都不单独持有解密密钥；基于可验证随机函数（VRF）与贡献度（merit）的两阶段验证者选举机制，使委员会成员的选择不可预测并实现成员轮换；批量密文评估与联邦训练，由单一聚合 BLS 签名进行认证，并辅以链上罚没（slashing）以实现可证明的作恶追责；以及采用 W3C 去中心化标识符（DID）与可验证凭证（VC），将证书颁发机构从运行时认证路径中移除，同时保持注册环节锚定于 CA。作者在 Dolev-Yao  adversary 模型下对安全性进行了分析，涵盖女巫攻击、重放攻击以及模型投毒，并界定了各项防御的适用范围。在 CMU 击键动态基准数据集的 10 名受试者上，加密联邦训练的准确率与集中式训练相当（91.94% 对 91.84%），验证的等错误率为 11.2%。Hyperledger Caliper 基准测试表明，每条侧链在请求提交方面可达 36.2 至 42.5 笔交易/秒，其中加密评估在两个虚拟 CPU 上每个请求耗时 1.97 秒，是主要的吞吐量瓶颈，而 BLS 签名、验证与门限解密仅带来毫秒级的额外开销。

---

## 830. Bernstein Shape Maps for Smooth Soft-Robot Planning with Continuous Clearance Bounds

**arXiv ID:** 2612.31283 | [PDF](https://arxiv.org/pdf/2612.31283v1)

**作者:** Jahan Zeb Gul `[一作]` `[通讯]` (Maynooth University), Jahan Zeb Gul (Maynooth University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Time Series` `Sequential`

离散碰撞检测在软体机器人运动过程中可能遗漏接触，因此本工作将拟合的张量Bernstein形状映射与平滑激活规划相结合，并在连续时间及机器人预测多边形体各段上施加区间界。该独立拟合的映射可由三个激活量预测100个中心线节点，并通过一个11阶时间多项式施加零端点速度与加速度约束，生成将恒定保持段与C²连续性相衔接的控制指令；系数差分用于界定形状导数，而时间控制包络与细分方法用于界定扫掠运动。在20,000个留出归档构型上，坐标RMSE为0.0112毫米。在96个生成的评估场景中，细化处理使成对加加速度的中位数相对于同一未细化多项式降低了49.66%（95%自助法置信区间为47.70–51.76%），并消除了28次采样碰撞；相比之下，保持路点的C²样条虽无采样碰撞，但在五个场景中未达到0.5毫米的间隙目标；区间判定准则接受了全部96个细化候选解，并通过裕度/深度检验来区分候选解的真实间隙与区间界的保守性。另一个包含96个查询的测试集用于检验留出端点连接，端到端顺序规划的中位耗时为2.00秒（p95为2.13秒），表明该方法适用于离线或准静态规划场景。作者指出，该条件仅覆盖所学得的静态多边形，而物理安全还需对几何、半径和跟踪误差施加额外的界。

---

## 831. From Script to Speech: Contrast-Preserving Grapheme-to-Phoneme Frontends and Text-to-Speech for Six Languages of Nepal

**arXiv ID:** 2612.31279 | [PDF](https://arxiv.org/pdf/2612.31279v1)

**作者:** Ashish Thapa `[一作]` `[通讯]`, Ashish Thapa

**关键词:** `Computation and Language` `Generation` `Data-Centric Learning` `Text` `Audio` `Benchmark`

本工作聚焦于为尼泊尔六种语言构建文本转语音（TTS）系统所面临的挑战——其中五种为严重低资源语言（林布语 Limbu、马加尔语 Magar、班塔瓦语 Bantawa、古隆语 Gurung 和迪马尔语 Dhimal），并以高资源的尼泊尔语作为锚点语言；这些低资源语言在天城体书写体系的基础上增加了额外符号、nuqta（点）元音、visarga 长度、声门字母、词汇性元音对立以及其他要素，而通用的尼泊尔语前端会将这些要素悄然抹除，导致声门塞音、气声、对立的元音长度、清化响音和辅音延长等特征发生坍缩。作者提出了一系列确定性的字位—音位（G2P）前端，旨在保留这些正字法与音系对立，并配套给出相应的 TTS 模型；同时引入了一种无需完整发音词典的对比保留评估指标，可在合成之前对文本前端进行审查，并将这些对比集合用于 TTS 诊断。在 G2P 层面，所提出的前端能够保留被标记的对立，而尼泊尔语基线得分为 0%，林布语达到 96.7%，马加尔语达到 100%，古隆语达到 100%，迪马尔语的词典精确匹配率达到 96.4%；对于隐藏对立，班塔瓦语在词汇层面为 36.9% 的已证实词语恢复了高中央元音（带斜杠的 i）。作者指出，据其所知，除 MMS 语种识别的覆盖范围之外，马加尔语、班塔瓦语和古隆语尚无已发布的语言专用 TTS 或 G2P 系统，而林布语和迪马尔语虽有 MMS 检查点，却没有明确的前端。在使用这些前端驱动 TTS 后，作者报告了针对具体对立的诊断结果，其中包括林布语元音长度方面优于 MMS，并发布了相应的前端、工具与 TTS 模型检查点。

---

## 832. CaRP: Confidence and Reliability in Parsing

**arXiv ID:** 2612.31361 | [PDF](https://arxiv.org/pdf/2612.31361v1)

**作者:** Morgan Fung `[一作]`, Ritvik Pandey `[通讯]`

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Prompt Engineering` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

文档解析器虽然可以达到较高的整体准确率，但仍会在个别词语和文本块上出错，而旨在反映预测可靠性的置信度分数即使经过良好校准，也可能几乎无法提供关于哪些预测是错误的信息。本文提出了CaRP（解析中的置信度与可靠性）基准，用于在词语和文本块两个层级上评估校准性、错误区分能力以及高置信度错误，并定义了用于评估每个置信度分数的正确性目标，同时明确了哪些解析输出被纳入分析。该评估涵盖三家专业解析服务以及两个基于提示的视觉-语言模型，测试集为300份PDF文档、共644页；其中词语层面通过与对齐的真实文本的一致性来评估，文本块层面则采用归一化字符相似度来评估校准性，并借助相似度阈值来识别错误。结果显示，不同解析器在置信度分数区分错误的有效性方面存在巨大差异：对某一解析器而言，审查置信度低于0.95的词语可标记出36.17%的计分词语，但仍会漏掉16.82%的已观察到的词语错误；而对另一解析器而言，同样的阈值仅能标记出0.19%的计分词语，并漏掉96.05%的错误，这表明基于置信度的过滤其可靠性高度依赖于所使用服务提供商。

---

## 833. Decentralized Agent Swarms: How Do Agents Communicate and Coordinate?

**arXiv ID:** 2612.31265 | [PDF](https://arxiv.org/pdf/2612.31265v1)

**作者:** Haizhou Shi `[一作]` (Salesforce AI Research), Semih Yavuz `[通讯]` (Salesforce AI Research)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文研究了智能体集群（agent swarm）何时以及为何能够超越单个智能体，通过在最多八个编码智能体组成的集群中系统性地解耦通信、工作区与整合机制，并使用两个前沿模型和两个开放权重模型在五个基准测试和两套评测框架上进行评估。作者发现，并行活动的增加并不必然转化为累积性进展：智能体在不足9%的任务中会并行验证同伴的工作成果，在高达77%的情况下会产生相互竞争的文件版本，但仅在最多21%的情况下会基于胜出版本继续构建。集群收益取决于超出单个工作者能力之外的任务提升空间——八个工作者使Qwen3.8-27B在NL2RepoBench上提升32%，而GLM-5.3-Flash仅提升19%，这表明更强的个体工作者留给同伴贡献的空间更小。将来自更强模型的通信引导迁移给较弱的集群，可使其奖励提升约27个百分点，但对更强的集群收益有限且不稳定。令人意外的是，集群的组织方式往往比通信的丰富程度更为关键：将前沿模型集群限制为仅通过拉取请求（pull-request）通信，平均分下降不足3%；而共享工作区可使分数提升最多2倍；明确的归属权和停止规则可将token消耗降低33%以上，同时保持性能不变。综合来看，这些发现表明，有效的集群扩展需要能够将并行努力转化为持久的累积性贡献的组织机制，而不仅仅是增加智能体数量或丰富通信内容。

---

## 834. Whose Motion Is It? Learning Motion-Source Attribution in Vision-Language Models

**arXiv ID:** 2612.31264 | [PDF](https://arxiv.org/pdf/2612.31264v1)

**作者:** Yao Fu `[一作]` (Tsinghua University), Liyuan Wang `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

本文研究了视觉语言模型（VLMs）中的运动来源误归因问题，即模型将观察到的视觉变化错误地归因于错误的物理来源——相机运动或目标物体的动态变化。作者通过实证分析发现，当前的VLMs无法可靠地将运动判断绑定到所查询的目标上，来源信息虽可被恢复但不具备来源选择性，且当相机运动与物体运动同时出现时，两种运动证据之间呈现非加性交互，这表明仅仅编码运动线索并不能保证按物理来源对其进行组织。为弥补这一不足，作者提出了MoSDeR（运动来源分解与推理）框架，该框架将时序证据结构化为以查询为条件的相机因子和物体因子：首先将运动证据绑定到被查询的实体，随后将两个因子路由至原生推理通路，最后在并发运动条件下以非互斥方式对其进行组合。作者构建了一个统一的、以目标为层级的基准，涵盖第一人称与第三人称视角、室内交互场景、自动驾驶场景以及多样的相机-物体运动配置，用于评估运动来源归因能力。在三种VLM上的测试表明，MoSDeR在作者构建的基准上总体准确率平均超过次优方法3.64%，在OmniVCHall上平均超过6.75%，显示出一贯的归因性能提升和更广泛的下游任务收益。

---

## 835. One Bond Away: In Silico Training Spectra Turn De Novo Structure Elucidation Into Analog Recall

**arXiv ID:** 2612.31335 | [PDF](https://arxiv.org/pdf/2612.31335v1)

**作者:** Karol Musielinski `[一作]` (Auton Lab, Carnegie Mellon University), Artur Dubrawski `[通讯]` (Auton Lab, Carnegie Mellon University)

**关键词:** `Machine Learning` `Data-Centric Learning` `Drug Discovery` `Representation Learning` `Flow-based Model` `Graph` `Biomedical Data` `Benchmark`

本研究考察了训练集与测试集之间结构类似物的接近程度如何影响从头分子结构解析基准，具体针对 MassSpecGym 挑战赛——该挑战赛要求训练分子与测试分子之间至少相隔十次键编辑。作者揭示，在随 FRIGID 一同发布的原始 ICEBERG 增强语料库中，有 63.8% 的测试分子在一次键编辑范围内就存在训练集近邻，这破坏了预期的结构分离性。为量化这种泄漏的影响，作者开展了受控实验，分别从公共池中移除全部测试类似物或等量的随机分子，结果发现，在固定结构解码器的三个配对 MIST 训练随机种子下，平均 top-10 恢复率从随机移除时的 12.12% 降至定向移除时的 0.72%，相差 11.40 个百分点。为在满足基准结构分离要求的前提下大规模解决该问题，作者提出了 AURIC——一个大规模训练资源，包含经十次键编辑阈值筛选的 16,794,327 条训练条目和 254,511,216 张模拟谱图。在固定预算的对比中，扩大经筛选的单一模拟器池可提升指纹预测性能；而在使用完整语料库时，离散流指纹预测器虽较 MIST 小幅提升了平均 Tanimoto 相似度，却未在结构恢复上带来一致增益。关键的是，当使用在 AURIC 结构上训练的解码器进行评估时，两种指纹预测器的 top-10 恢复率均低于 1%，而同一解码器在接收真实指纹时可达 91.82%，这表明谱图到指纹的推断是所研究模型的主要恢复瓶颈。这些发现共同表明，若基准精度要有意义地衡量泛化能力而非类似物记忆能力，则结构分离要求必须延伸至模拟增强数据。

---

